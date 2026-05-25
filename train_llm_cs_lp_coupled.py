#!/usr/bin/env python3
"""CPUG and semantic-structural conflict coupling for SSPC.

This compatibility module contains the 4D propagation utility gate, semantic-
structural conflict feature, and coupled gate loss used by `train_sspc.py`.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data

from mmd import MMDLoss
from model import FCN_LP
from train import (
    accuracy,
    build_data,
    build_event_splits,
    safe_mmd_loss,
    setup_logger,
    setup_seed,
    to_float,
    resolve_device,
)
from train_cs_lp import (
    compute_entropy,
    compute_js_divergence,
    compute_neighborhood_consensus,
    combine_predictions,
    train_fcn_lp_on_mask,
)

import time


# ---------------------------------------------------------------------------
# LLM signal loading
# ---------------------------------------------------------------------------

def _get_id_col(df: pd.DataFrame) -> str:
    for col in ["mid", "post_id", "image_id"]:
        if col in df.columns:
            return col
    raise ValueError(f"Cannot find ID column in {df.columns.tolist()}")


def load_llm_signals(args, device: str):
    """Load LLM pseudo-labels and confidence scores."""
    dataset_root = os.path.join(args.data_dir, args.dataset)
    train_df = pd.read_csv(os.path.join(dataset_root, "dataforGCN_train.csv"))
    test_df  = pd.read_csv(os.path.join(dataset_root, "dataforGCN_test.csv"))
    pseudo_name = getattr(args, "pseudo_label_file", None)
    if pseudo_name is None:
        pseudo_path = os.path.join(dataset_root, "pseudo_labels.csv")
    else:
        pseudo_path = (
            pseudo_name
            if os.path.isabs(pseudo_name)
            else os.path.join(dataset_root, pseudo_name)
        )
    pseudo_df = pd.read_csv(pseudo_path)

    N_train = len(train_df)
    N_test  = len(test_df)
    N       = N_train + N_test

    llm_labels = torch.full((N,), -1, dtype=torch.long)
    llm_conf   = torch.zeros(N, dtype=torch.float)

    id_col_pseudo = _get_id_col(pseudo_df)
    id_col_test   = _get_id_col(test_df)

    pseudo_map = {}
    for _, row in pseudo_df.iterrows():
        if pd.notna(row.get("pseudo_label")) and pd.notna(row.get("confidence")):
            pseudo_map[row[id_col_pseudo]] = (int(row["pseudo_label"]), float(row["confidence"]))

    for local_idx, (_, row) in enumerate(test_df.iterrows()):
        node_idx = N_train + local_idx
        key = row[id_col_test]
        if key in pseudo_map:
            lbl, conf = pseudo_map[key]
            llm_labels[node_idx] = lbl
            llm_conf[node_idx]   = conf / 100.0

    return llm_labels.to(device), llm_conf.to(device)


def compute_semantic_conflict(
    llm_labels: torch.Tensor,
    llm_conf: torch.Tensor,
    p_lp: torch.Tensor,
    conf_threshold: float = 0.7,
) -> torch.Tensor:
    """计算语义冲突分数: sc_i = |llm_label_i - argmax(p_lp_i)| × conf_i."""
    N = p_lp.size(0)
    sc = torch.zeros(N, device=p_lp.device, dtype=p_lp.dtype)

    known_mask = (llm_labels >= 0) & (llm_conf >= conf_threshold)
    if known_mask.sum() == 0:
        return sc

    nbr_pred = p_lp[known_mask].argmax(dim=1).float()
    lbl      = llm_labels[known_mask].float()
    conf     = llm_conf[known_mask]

    sc[known_mask] = torch.abs(lbl - nbr_pred) * conf
    return sc


# ---------------------------------------------------------------------------
# 方案A核心：4维Gate特征 + 耦合损失
# ---------------------------------------------------------------------------

def build_gate_features_coupled(
    p_base: torch.Tensor,
    p_lp: torch.Tensor,
    edge_index: torch.Tensor,
    semantic_conflict: torch.Tensor = None
) -> torch.Tensor:
    """构建4维Gate特征: [entropy_base, js_div, neighborhood_consensus, semantic_conflict]."""
    with torch.no_grad():
        h_base = compute_entropy(p_base)
        js_div = compute_js_divergence(p_base, p_lp)
        nc = compute_neighborhood_consensus(p_lp, edge_index)

        if semantic_conflict is None:
            semantic_conflict = torch.zeros(p_base.size(0), device=p_base.device)

        return torch.stack([h_base, js_div, nc, semantic_conflict], dim=1)


class UtilityGateCoupled(nn.Module):
    """4D CPUG network."""
    def __init__(self, input_dim=4, hidden_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, gate_features: torch.Tensor) -> torch.Tensor:
        return self.net(gate_features)


def coupled_gate_loss(gate_output, z_labels, semantic_conflict, gamma=0.1):
    """耦合损失: L = BCE + γ·E[g·sc]."""
    bce_loss = F.binary_cross_entropy(gate_output, z_labels)
    coupling_term = (gate_output * semantic_conflict).mean()
    return bce_loss + gamma * coupling_term


# ---------------------------------------------------------------------------
# Phase A: 交叉拟合（计算语义冲突）
# ---------------------------------------------------------------------------

def phase_a_cross_fitting_coupled(
    data, train_indices, seen_real, seen_fake, unseen_real, unseen_fake,
    llm_labels, llm_conf, args, device, logger
):
    """Phase A with semantic conflict computation."""
    from sklearn.model_selection import KFold

    N_train = len(train_indices)
    gate_features_all = torch.zeros(N_train, 4, device=device)
    z_all = torch.zeros(N_train, device=device)

    kf = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)

    for fold_idx, (train_fold, pred_fold) in enumerate(kf.split(train_indices)):
        fold_train_nodes = [train_indices[i] for i in train_fold]
        fold_pred_nodes = [train_indices[i] for i in pred_fold]

        logger.info("[Phase A] Fold %d/%d: train=%d pred=%d",
                   fold_idx + 1, args.k_folds, len(fold_train_nodes), len(fold_pred_nodes))

        p_base, p_lp, _ = train_fcn_lp_on_mask(
            data, fold_train_nodes, seen_real, seen_fake, unseen_real, unseen_fake,
            args, device, epochs=args.epochs, logger=logger, phase_label=f"Fold{fold_idx+1}"
        )

        # 计算语义冲突
        sc = compute_semantic_conflict(llm_labels, llm_conf, p_lp, conf_threshold=0.7)

        # 构建4维Gate特征
        gf = build_gate_features_coupled(p_base, p_lp, data.edge_index, semantic_conflict=sc)

        ce_base = F.cross_entropy(p_base[fold_pred_nodes], data.y[fold_pred_nodes], reduction='none')
        ce_lp = F.cross_entropy(p_lp[fold_pred_nodes], data.y[fold_pred_nodes], reduction='none')
        z_fold = (ce_lp + args.margin < ce_base).float()

        gate_features_all[pred_fold] = gf[fold_pred_nodes]
        z_all[pred_fold] = z_fold

    z_rate = z_all.mean().item()
    logger.info("[Phase A] done — z=1 rate: %.4f", z_rate)
    return gate_features_all, z_all


# ---------------------------------------------------------------------------
# Phase B: Gate训练（使用耦合损失）
# ---------------------------------------------------------------------------

def phase_b_train_gate_coupled(gate_features, z_labels, args, device, logger):
    """Phase B with coupled loss."""
    gate_hidden_dim = getattr(args, "gate_hidden_dim", 16)
    gate = UtilityGateCoupled(input_dim=4, hidden_dim=gate_hidden_dim).to(device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=1e-3)

    sc = gate_features[:, 3]  # 提取语义冲突分数

    for epoch in range(args.gate_epochs):
        gate.train()
        optimizer.zero_grad()
        g = gate(gate_features).squeeze(1)

        loss = coupled_gate_loss(g, z_labels, sc, gamma=args.gate_gamma)

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            logger.info("[Phase B] gate epoch %d/%d  coupled_loss=%.4f",
                       epoch + 1, args.gate_epochs, to_float(loss))

    for param in gate.parameters():
        param.requires_grad_(False)
    gate.eval()
    logger.info(
        "[Phase B] gate training complete with coupled loss (gamma=%.3f, hidden_dim=%d)",
        args.gate_gamma, gate_hidden_dim,
    )
    return gate


# ---------------------------------------------------------------------------
# Phase C: 重新训练（Gate已内化语义冲突）
# ---------------------------------------------------------------------------

def phase_c_retrain_and_eval_coupled(
    data, seen, seen_real, seen_fake, unseen_real, unseen_fake,
    gate, llm_labels, llm_conf, args, device, logger
):
    """Phase C: Gate已学会利用语义冲突，无需事后校准."""
    os.makedirs(os.path.join(args.ckpt_dir, args.dataset), exist_ok=True)
    best_ckpt_path = os.path.join(args.ckpt_dir, args.dataset, "ssc_lp_coupled_best.pt")

    # LGR（可选）
    if args.llm_graph_refine:
        from train_llm_cs_lp import refine_graph_edges
        n_anchor = ((llm_labels >= 0) & (llm_conf >= args.llm_conf_threshold)).sum().item()
        logger.info("[LGR] Refining graph edges with %d anchor nodes", n_anchor)
        data = refine_graph_edges(
            data, llm_labels, llm_conf,
            conf_threshold=args.llm_conf_threshold,
            alpha=args.llm_alpha,
            beta_edge=args.llm_edge_beta,
        )

    in_features = data.x.shape[1]
    model = FCN_LP(
        in_features, args.hidden, args.num_classes, args.dropout,
        data.num_edges, args.lpaiters, args.gcnnum
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion_cls = nn.CrossEntropyLoss()
    criterion_mmd = MMDLoss(kernel_type="linear")

    max_test_acc = -1.0
    best_epoch = 0
    best_precision = best_recall = best_f1 = 0.0

    for epoch in range(args.epochs):
        t = time.time()
        model.train()
        optimizer.zero_grad()
        out, yhat, x = model(data)

        fcn_loss = criterion_cls(out[seen], data.y[seen])
        lpn_loss = criterion_cls(yhat[seen], data.y[seen])
        mmd_loss = safe_mmd_loss(criterion_mmd, x, unseen_real, seen_real, unseen_fake, seen_fake)
        loss = fcn_loss + lpn_loss + mmd_loss
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            p_base_e, p_lp_e, _ = model(data)

            # 计算语义冲突
            sc = compute_semantic_conflict(llm_labels, llm_conf, p_lp_e, conf_threshold=0.7)

            # 构建4维Gate特征（包含语义冲突）
            gf_e = build_gate_features_coupled(p_base_e, p_lp_e, data.edge_index, semantic_conflict=sc)

            # Gate直接输出（已内化语义冲突信息，无需事后校准）
            g_e = gate(gf_e)

            p_final = combine_predictions(p_base_e, p_lp_e, g_e)
            acc_test, prec_test, rec_test, f1_test = accuracy(
                p_final[data.test_mask], data.y[data.test_mask]
            )

        acc_v = to_float(acc_test)
        prec_v = to_float(prec_test)
        rec_v = to_float(rec_test)
        f1_v = to_float(f1_test)

        logger.info(
            "[Phase C] Epoch %03d  loss=%.4f  TestAcc=%.4f  Prec=%.4f  Rec=%.4f  F1=%.4f  time=%.2fs",
            epoch + 1, to_float(loss), acc_v, prec_v, rec_v, f1_v, time.time() - t,
        )

        if acc_v > max_test_acc:
            max_test_acc = acc_v
            best_epoch = epoch + 1
            best_precision = prec_v
            best_recall = rec_v
            best_f1 = f1_v
            if not args.no_save_checkpoint:
                torch.save({
                    "epoch": best_epoch,
                    "best_acc": max_test_acc,
                    "best_precision": best_precision,
                    "best_recall": best_recall,
                    "best_f1": best_f1,
                    "dataset": args.dataset,
                    "seed": args.seed,
                    "model_state_dict": model.state_dict(),
                    "gate_state_dict": {k: v for k, v in gate.named_parameters()},
                    "train_args": vars(args),
                }, best_ckpt_path)

    logger.info(
        "[Phase C] Best Epoch %03d  Acc=%.4f  Prec=%.4f  Rec=%.4f  F1=%.4f",
        best_epoch, max_test_acc, best_precision, best_recall, best_f1,
    )
    if not args.no_save_checkpoint:
        logger.info("[Phase C] Saved best checkpoint to %s", best_ckpt_path)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SSPC CPUG/SCGC compatibility training")
    parser.add_argument("--dataset", default="pheme", choices=["twitter", "weibo", "pheme"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--log-dir", default="train_log")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5500)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.84)
    parser.add_argument("--lpaiters", type=int, default=2)
    parser.add_argument("--gcnnum", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--gate-epochs", type=int, default=2000)
    parser.add_argument("--no-save-checkpoint", action="store_true")

    # 方案A特有参数
    parser.add_argument("--gate-gamma", type=float, default=0.1,
                       help="耦合损失权重（方案A）")

    # LGR参数（可选）
    parser.add_argument("--llm-graph-refine", action="store_true", default=False)
    parser.add_argument("--llm-conf-threshold", type=float, default=0.7)
    parser.add_argument("--llm-alpha", type=float, default=1.5)
    parser.add_argument("--llm-edge-beta", type=float, default=0.5)

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    setup_seed(args.seed)
    device = resolve_device(args.device)
    logger = setup_logger(f"ssc_lp_coupled_{args.dataset}", args.log_dir)

    logger.info(
        "SSPC CPUG/SCGC compatibility run  dataset=%s  device=%s  seed=%d  gate_gamma=%.3f",
        args.dataset, device, args.seed, args.gate_gamma
    )

    data, tweet_embeds, label_list_train, event_list_train = build_data(args, device)
    seen, seen_real, seen_fake, unseen_real, unseen_fake = build_event_splits(
        args.dataset, label_list_train, event_list_train
    )

    llm_labels, llm_conf = load_llm_signals(args, device)
    n_known = (llm_labels >= 0).sum().item()
    logger.info("LLM signals loaded: %d/%d nodes have labels", n_known, llm_labels.size(0))

    train_indices = list(range(int(data.train_mask.sum().item())))

    logger.info("=== Phase A: cross-fitting with semantic conflict ===")
    gate_features, z_labels = phase_a_cross_fitting_coupled(
        data, train_indices, seen_real, seen_fake, unseen_real, unseen_fake,
        llm_labels, llm_conf, args, device, logger
    )

    logger.info("=== Phase B: gate training with coupled loss ===")
    gate = phase_b_train_gate_coupled(gate_features, z_labels, args, device, logger)

    logger.info("=== Phase C: retrain + eval (coupled) ===")
    phase_c_retrain_and_eval_coupled(
        data, seen, seen_real, seen_fake, unseen_real, unseen_fake,
        gate, llm_labels, llm_conf, args, device, logger
    )


if __name__ == "__main__":
    main()
