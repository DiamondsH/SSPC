#!/usr/bin/env python3
"""Run SSPC inference from a trained checkpoint and export predictions."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import torch

from model import FCN_LP
from train import build_data, resolve_device
from train_cs_lp import combine_predictions
from train_llm_cs_lp_coupled import (
    UtilityGateCoupled,
    build_gate_features_coupled,
    compute_semantic_conflict,
    load_llm_signals,
)
from train_llm_cs_lp_learnable import LearnableLGR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SSPC checkpoint inference")
    parser.add_argument("--dataset", default="pheme", choices=["twitter", "weibo", "pheme"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--pseudo-label-file",
        default=None,
        help="Pseudo-label CSV filename under data-dir/dataset. Defaults to pseudo_labels.csv.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to SSPC checkpoint. Defaults to checkpoints/<dataset>/sspc_best.pt.",
    )
    parser.add_argument("--output", default=None, help="Prediction CSV path.")
    parser.add_argument("--split", choices=["test", "train", "all"], default="test")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def get_id_col(df: pd.DataFrame) -> str | None:
    for col in ("mid", "post_id", "image_id"):
        if col in df.columns:
            return col
    return None


def checkpoint_args(cli_args: argparse.Namespace, ckpt: dict) -> argparse.Namespace:
    saved = dict(ckpt.get("train_args", {}))
    saved.update(
        {
            "dataset": cli_args.dataset,
            "data_dir": cli_args.data_dir,
            "pseudo_label_file": cli_args.pseudo_label_file,
            "device": cli_args.device,
            "num_classes": int(saved.get("num_classes", 2)),
            "hidden": int(saved.get("hidden", 64)),
            "dropout": float(saved.get("dropout", 0.85)),
            "lpaiters": int(saved.get("lpaiters", 2)),
            "gcnnum": int(saved.get("gcnnum", 3)),
            "gate_hidden_dim": int(saved.get("gate_hidden_dim", 16)),
            "llm_conf_threshold": float(saved.get("llm_conf_threshold", 0.7)),
        }
    )
    return argparse.Namespace(**saved)


def prediction_rows(
    data,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    p_final: torch.Tensor,
    gate: torch.Tensor,
    split: str,
) -> list[dict]:
    n_train = len(train_df)
    frames = []
    if split in ("train", "all"):
        train = train_df.copy()
        train["_split"] = "train"
        train["_node_index"] = range(n_train)
        frames.append(train)
    if split in ("test", "all"):
        test = test_df.copy()
        test["_split"] = "test"
        test["_node_index"] = range(n_train, n_train + len(test_df))
        frames.append(test)

    df = pd.concat(frames, ignore_index=True)
    id_col = get_id_col(df)

    probs = p_final.detach().cpu()
    gates = gate.detach().cpu().squeeze(1)
    rows = []
    for _, row in df.iterrows():
        node_idx = int(row["_node_index"])
        prob_label_1 = float(probs[node_idx, 0])
        prob_label_0 = float(probs[node_idx, 1])
        pred_class = int(torch.argmax(probs[node_idx]).item())
        pred_label = 1 if pred_class == 0 else 0

        out = {
            "node_index": node_idx,
            "split": row["_split"],
            "gold_label": int(row["label"]) if "label" in row and pd.notna(row["label"]) else "",
            "pred_label": pred_label,
            "prob_label_1": prob_label_1,
            "prob_label_0": prob_label_0,
            "gate": float(gates[node_idx]),
        }
        if id_col is not None:
            out[id_col] = row[id_col]
        rows.append(out)
    return rows


def main() -> None:
    cli_args = parse_args()
    device = resolve_device(cli_args.device)
    ckpt_path = Path(cli_args.checkpoint or f"checkpoints/{cli_args.dataset}/sspc_best.pt")
    output_path = Path(cli_args.output or f"predictions_{cli_args.dataset}_{cli_args.split}.csv")

    ckpt = torch.load(ckpt_path, map_location=device)
    args = checkpoint_args(cli_args, ckpt)

    data, _, _, _ = build_data(args, device)
    dataset_root = Path(args.data_dir) / args.dataset
    train_df = pd.read_csv(dataset_root / "dataforGCN_train.csv")
    test_df = pd.read_csv(dataset_root / "dataforGCN_test.csv")
    llm_labels, llm_conf = load_llm_signals(args, device)

    model = FCN_LP(
        data.x.shape[1],
        args.hidden,
        args.num_classes,
        args.dropout,
        data.num_edges,
        args.lpaiters,
        args.gcnnum,
    ).to(device)
    gate = UtilityGateCoupled(input_dim=4, hidden_dim=args.gate_hidden_dim).to(device)
    learnable_lgr = LearnableLGR().to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    gate.load_state_dict(ckpt["gate_state_dict"], strict=False)
    learnable_lgr.load_state_dict(ckpt["learnable_lgr_state_dict"])

    model.eval()
    gate.eval()
    learnable_lgr.eval()

    with torch.no_grad():
        edge_attr_eval = learnable_lgr(
            data.edge_index,
            llm_labels,
            llm_conf,
            data.edge_attr,
            conf_threshold=args.llm_conf_threshold,
        )
        original_edge_attr = data.edge_attr
        data.edge_attr = edge_attr_eval
        p_base, p_lp, _ = model(data)
        data.edge_attr = original_edge_attr

        semantic_conflict = compute_semantic_conflict(
            llm_labels,
            llm_conf,
            p_lp,
            conf_threshold=args.llm_conf_threshold,
        )
        gate_features = build_gate_features_coupled(
            p_base,
            p_lp,
            data.edge_index,
            semantic_conflict=semantic_conflict,
        )
        gate_values = gate(gate_features)
        p_final = combine_predictions(p_base, p_lp, gate_values)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        prediction_rows(data, train_df, test_df, p_final, gate_values, cli_args.split)
    ).to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")


if __name__ == "__main__":
    main()
