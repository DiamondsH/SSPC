#!/usr/bin/env python3
"""LGR component for SSPC.

This compatibility module contains the learnable graph-refinement block used by
the public `train_sspc.py` entry point.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
    build_gate_features,
    combine_predictions,
    phase_a_cross_fitting,
    phase_b_train_gate,
    UtilityGate,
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
    """计算语义冲突分数."""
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
# 方案B核心：可学习的LGR模块
# ---------------------------------------------------------------------------

class LearnableLGR(nn.Module):
    """Learnable graph-refinement block used as LGR in the paper."""
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Softplus()  # 确保输出为正
        )

    def forward(self, edge_index, llm_labels, llm_conf, edge_attr, conf_threshold=0.8):
        """动态调整边权重.

        Args:
            edge_index: (2, E) 边索引
            llm_labels: (N,) LLM伪标签
            llm_conf: (N,) LLM置信度
            edge_attr: (E, D) 原始边属性
            conf_threshold: 锚节点置信度阈值

        Returns:
            edge_attr_refined: (E, D) 调整后的边属性
        """
        src, dst = edge_index[0], edge_index[1]
        anchor_mask = (llm_labels >= 0) & (llm_conf >= conf_threshold)

        both_anchor = anchor_mask[src] & anchor_mask[dst]

        if both_anchor.sum() == 0:
            return edge_attr

        # 构建边特征: [same_class, avg_conf]
        same_class = (llm_labels[src] == llm_labels[dst]).float()
        avg_conf = (llm_conf[src] + llm_conf[dst]) / 2

        edge_features = torch.stack([
            same_class[both_anchor],
            avg_conf[both_anchor]
        ], dim=1)

        # MLP输出乘数
        multipliers = self.mlp(edge_features).squeeze(1)

        # 应用到边属性
        edge_attr_refined = edge_attr.clone()
        edge_attr_refined[both_anchor] = edge_attr[both_anchor] * multipliers.unsqueeze(1)

        return edge_attr_refined


# ---------------------------------------------------------------------------
# Phase C: 使用可学习LGR的训练循环
# ---------------------------------------------------------------------------

def phase_c_retrain_and_eval_learnable(
    data, seen, seen_real, seen_fake, unseen_real, unseen_fake,
    gate, llm_labels, llm_conf, args, device, logger
):
    """Phase C with learnable LGR."""
    os.makedirs(os.path.join(args.ckpt_dir, args.dataset), exist_ok=True)
    best_ckpt_path = os.path.join(args.ckpt_dir, args.dataset, "ssc_lp_learnable_best.pt")

    in_features = data.x.shape[1]
    model = FCN_LP(
        in_features, args.hidden, args.num_classes, args.dropout,
        data.num_edges, args.lpaiters, args.gcnnum
    ).to(device)

    # 初始化可学习LGR
    learnable_lgr = LearnableLGR().to(device)

    # 联合优化器
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(learnable_lgr.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    criterion_cls = nn.CrossEntropyLoss()
    criterion_mmd = MMDLoss(kernel_type="linear")

    max_test_acc = -1.0
    best_epoch = 0
    best_precision = best_recall = best_f1 = 0.0

    for epoch in range(args.epochs):
        t = time.time()
        model.train()
        learnable_lgr.train()
        optimizer.zero_grad()

        # 动态调整边权重
        edge_attr_refined = learnable_lgr(
            data.edge_index, llm_labels, llm_conf, data.edge_attr,
            conf_threshold=args.llm_conf_threshold
        )

        # 使用调整后的边进行前向传播
        original_edge_attr = data.edge_attr
        data.edge_attr = edge_attr_refined
        out, yhat, x = model(data)
        data.edge_attr = original_edge_attr

        fcn_loss = criterion_cls(out[seen], data.y[seen])
        lpn_loss = criterion_cls(yhat[seen], data.y[seen])
        mmd_loss = safe_mmd_loss(criterion_mmd, x, unseen_real, seen_real, unseen_fake, seen_fake)

        loss = fcn_loss + lpn_loss + mmd_loss
        loss.backward()
        optimizer.step()

        # 评估
        model.eval()
        learnable_lgr.eval()
        with torch.no_grad():
            edge_attr_eval = learnable_lgr(
                data.edge_index, llm_labels, llm_conf, data.edge_attr,
                conf_threshold=args.llm_conf_threshold
            )
            original_edge_attr = data.edge_attr
            data.edge_attr = edge_attr_eval
            p_base_e, p_lp_e, _ = model(data)
            data.edge_attr = original_edge_attr

            # 应用SCGC（如果启用）
            if args.use_scgc:
                sc = compute_semantic_conflict(llm_labels, llm_conf, p_lp_e, conf_threshold=0.7)
                # 简单的乘法抑制
                gf_e = build_gate_features(p_base_e, p_lp_e, data.edge_index)
                g_e = gate(gf_e)
                suppression = (1.0 - args.llm_beta * sc).clamp(min=0.0, max=1.0).unsqueeze(1)
                g_e = g_e * suppression
            else:
                gf_e = build_gate_features(p_base_e, p_lp_e, data.edge_index)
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
                    "learnable_lgr_state_dict": learnable_lgr.state_dict(),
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
    parser = argparse.ArgumentParser(description="SSPC LGR compatibility training")
    parser.add_argument("--dataset", default="pheme", choices=["twitter", "weibo", "pheme"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--log-dir", default="train_log")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5000)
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

    # 方案B特有参数
    parser.add_argument("--llm-conf-threshold", type=float, default=0.7,
                       help="LLM置信度阈值（方案B）")
    parser.add_argument("--use-scgc", action="store_true", default=False,
                       help="是否启用独立的SCGC机制")
    parser.add_argument("--llm-beta", type=float, default=0.5,
                       help="SCGC抑制强度（仅当use_scgc=True时有效）")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    setup_seed(args.seed)
    device = resolve_device(args.device)
    logger = setup_logger(f"ssc_lp_learnable_{args.dataset}", args.log_dir)

    logger.info(
        "SSPC LGR compatibility run  dataset=%s  device=%s  seed=%d  use_scgc=%s",
        args.dataset, device, args.seed, args.use_scgc
    )

    data, tweet_embeds, label_list_train, event_list_train = build_data(args, device)
    seen, seen_real, seen_fake, unseen_real, unseen_fake = build_event_splits(
        args.dataset, label_list_train, event_list_train
    )

    llm_labels, llm_conf = load_llm_signals(args, device)
    n_known = (llm_labels >= 0).sum().item()
    logger.info("LLM signals loaded: %d/%d nodes have labels", n_known, llm_labels.size(0))

    train_indices = list(range(int(data.train_mask.sum().item())))

    logger.info("=== Phase A: cross-fitting ===")
    gate_features, z_labels = phase_a_cross_fitting(
        data, train_indices, seen_real, seen_fake, unseen_real, unseen_fake,
        args, device, logger
    )

    logger.info("=== Phase B: gate training ===")
    gate = phase_b_train_gate(gate_features, z_labels, args, device, logger)

    logger.info("=== Phase C: retrain + eval with learnable LGR ===")
    phase_c_retrain_and_eval_learnable(
        data, seen, seen_real, seen_fake, unseen_real, unseen_fake,
        gate, llm_labels, llm_conf, args, device, logger
    )


if __name__ == "__main__":
    main()
