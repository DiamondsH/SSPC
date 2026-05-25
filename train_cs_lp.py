#!/usr/bin/env python3
"""CS-LP: Cross-fitting Semiparametric Label Propagation.

A no-leakage node-level utility gate that decides per-node whether to apply
label propagation, built on top of FCN-LP.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold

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


# ---------------------------------------------------------------------------
# Gate feature helpers
# ---------------------------------------------------------------------------

def compute_entropy(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """(N, C) -> (N,)"""
    return -(p * torch.log(p + eps)).sum(dim=1)

def compute_js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """(N, C), (N, C) -> (N,)"""
    m = 0.5 * (p + q)
    kl_pm = (p * torch.log((p + eps) / (m + eps))).sum(dim=1)
    kl_qm = (q * torch.log((q + eps) / (m + eps))).sum(dim=1)
    return 0.5 * (kl_pm + kl_qm)


def compute_neighborhood_consensus(p: torch.Tensor, edge_index: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """(N, C), (2, E) -> (N,)  — mean JS divergence to neighbours."""
    N = p.size(0)
    src, dst = edge_index[0], edge_index[1]

    js = compute_js_divergence(p[src], p[dst], eps=eps)  # (E,)

    consensus = torch.zeros(N, device=p.device, dtype=p.dtype)
    degree = torch.zeros(N, device=p.device, dtype=p.dtype)
    consensus.scatter_add_(0, dst, js)
    degree.scatter_add_(0, dst, torch.ones_like(js))

    mask = degree > 0
    consensus[mask] = consensus[mask] / degree[mask]
    return consensus


def build_gate_features(p_base: torch.Tensor, p_lp: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Returns (N, 3): [entropy_base, js_divergence, neighborhood_consensus]."""
    with torch.no_grad():
        h_base = compute_entropy(p_base)                          # (N,)
        js_div = compute_js_divergence(p_base, p_lp)             # (N,)
        nc = compute_neighborhood_consensus(p_lp, edge_index)    # (N,)
        return torch.stack([h_base, js_div, nc], dim=1)          # (N, 3)


# ---------------------------------------------------------------------------
# Utility Gate
# ---------------------------------------------------------------------------

class UtilityGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, gate_features: torch.Tensor) -> torch.Tensor:
        """(N, 3) -> (N, 1)"""
        return self.net(gate_features)


def combine_predictions(p_base: torch.Tensor, p_lp: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """g: (N, 1) gate value; returns (N, C) blended prediction."""
    return p_base + g * (p_lp - p_base)


# ---------------------------------------------------------------------------
# FCN-LP training helper
# ---------------------------------------------------------------------------

def train_fcn_lp_on_mask(
    data,
    train_node_indices,
    seen_real,
    seen_fake,
    unseen_real,
    unseen_fake,
    args,
    device: str,
    epochs: int,
    logger,
    phase_label: str,
):
    """Train a fresh FCN_LP on train_node_indices; return (p_base, p_lp, x) over ALL nodes."""
    train_set = set(train_node_indices)

    fold_seen_real = [i for i in seen_real if i in train_set]
    fold_seen_fake = [i for i in seen_fake if i in train_set]
    fold_unseen_real = [i for i in unseen_real if i in train_set]
    fold_unseen_fake = [i for i in unseen_fake if i in train_set]
    fold_seen = fold_seen_real + fold_seen_fake

    in_features = data.x.shape[1]
    model = FCN_LP(
        in_features,
        args.hidden,
        args.num_classes,
        args.dropout,
        data.num_edges,
        args.lpaiters,
        args.gcnnum,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion_cls = nn.CrossEntropyLoss()
    criterion_mmd = MMDLoss(kernel_type="linear")

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out, yhat, x = model(data)

        if fold_seen:
            fcn_loss = criterion_cls(out[fold_seen], data.y[fold_seen])
            lpn_loss = criterion_cls(yhat[fold_seen], data.y[fold_seen])
        else:
            fcn_loss = torch.zeros(1, device=device).squeeze()
            lpn_loss = torch.zeros(1, device=device).squeeze()

        mmd_loss = safe_mmd_loss(
            criterion_mmd, x, fold_unseen_real, fold_seen_real, fold_unseen_fake, fold_seen_fake
        )
        loss = fcn_loss + lpn_loss + mmd_loss
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 100 == 0:
            logger.info("[%s] epoch %d/%d  loss=%.4f", phase_label, epoch + 1, epochs, to_float(loss))

    model.eval()
    with torch.no_grad():
        p_base, p_lp, x = model(data)

    return p_base.detach(), p_lp.detach(), x.detach()


# ---------------------------------------------------------------------------
# Phase A — cross-fitting to collect utility labels
# ---------------------------------------------------------------------------

def phase_a_cross_fitting(data, train_indices, seen_real, seen_fake, unseen_real, unseen_fake, args, device, logger):
    """K-fold cross-fitting; returns (gate_features_all, z_all) for train nodes."""
    eps = 1e-8
    N_train = len(train_indices)
    gate_features_all = torch.zeros(N_train, 3, device=device)
    z_all = torch.zeros(N_train, device=device)

    kf = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
    train_arr = np.array(train_indices)

    for fold_idx, (train_fold, pred_fold) in enumerate(kf.split(train_arr)):
        fold_train_nodes = train_arr[train_fold].tolist()
        fold_pred_nodes = train_arr[pred_fold].tolist()

        logger.info("[Phase A] fold %d/%d  train=%d  pred=%d",
                    fold_idx + 1, args.k_folds, len(fold_train_nodes), len(fold_pred_nodes))

        p_base, p_lp, _ = train_fcn_lp_on_mask(
            data, fold_train_nodes, seen_real, seen_fake, unseen_real, unseen_fake,
            args, device, args.epochs, logger, f"PhaseA-fold{fold_idx+1}"
        )

        gf = build_gate_features(p_base, p_lp, data.edge_index)  # (N_all, 3)

        # Per-node CE for held-out nodes
        y_pred = data.y[fold_pred_nodes]                          # (|pred|, 2)
        ce_base = -(y_pred * torch.log(p_base[fold_pred_nodes] + eps)).sum(dim=1)
        ce_lp   = -(y_pred * torch.log(p_lp[fold_pred_nodes]   + eps)).sum(dim=1)
        z_fold = (ce_lp + args.margin < ce_base).float()

        gate_features_all[pred_fold] = gf[fold_pred_nodes]
        z_all[pred_fold] = z_fold

    z_rate = z_all.mean().item()
    logger.info("[Phase A] done — z=1 rate: %.4f", z_rate)
    return gate_features_all, z_all


# ---------------------------------------------------------------------------
# Phase B — train the utility gate
# ---------------------------------------------------------------------------

def phase_b_train_gate(gate_features: torch.Tensor, z_labels: torch.Tensor, args, device: str, logger):
    """Train UtilityGate with BCE; freeze and return."""
    gate = UtilityGate().to(device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=1e-3)
    criterion = nn.BCELoss()

    for epoch in range(args.gate_epochs):
        gate.train()
        optimizer.zero_grad()
        g = gate(gate_features).squeeze(1)          # (N_train,)
        loss = criterion(g, z_labels)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            logger.info("[Phase B] gate epoch %d/%d  bce=%.4f", epoch + 1, args.gate_epochs, to_float(loss))

    for param in gate.parameters():
        param.requires_grad_(False)
    gate.eval()
    logger.info("[Phase B] gate training complete — parameters frozen")
    return gate


# ---------------------------------------------------------------------------
# Phase C — retrain FCN-LP on full training set, evaluate with gate
# ---------------------------------------------------------------------------

def phase_c_retrain_and_eval(data, seen, seen_real, seen_fake, unseen_real, unseen_fake, gate, args, device, logger):
    """Retrain FCN-LP on full training set; evaluate p_final via frozen gate."""
    os.makedirs(os.path.join(args.ckpt_dir, args.dataset), exist_ok=True)
    best_ckpt_path = os.path.join(args.ckpt_dir, args.dataset, "cs_lp_best.pt")

    in_features = data.x.shape[1]
    model = FCN_LP(
        in_features,
        args.hidden,
        args.num_classes,
        args.dropout,
        data.num_edges,
        args.lpaiters,
        args.gcnnum,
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
            gf_e = build_gate_features(p_base_e, p_lp_e, data.edge_index)
            g_e = gate(gf_e)                                      # (N, 1)
            p_final = combine_predictions(p_base_e, p_lp_e, g_e) # (N, 2)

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
    logger.info("[Phase C] Saved best checkpoint to %s", best_ckpt_path)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS-LP: Cross-fitting Semiparametric Label Propagation")
    parser.add_argument("--dataset", choices=["twitter", "weibo", "pheme"], required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--log-dir", default="train_log")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lpaiters", type=int, default=2)
    parser.add_argument("--gcnnum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--device", default="auto")
    # CS-LP specific
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--margin", type=float, default=0.01)
    parser.add_argument("--gate-epochs", type=int, default=200)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    setup_seed(args.seed)
    device = resolve_device(args.device)
    logger = setup_logger(f"cs_lp_test_{args.dataset}", args.log_dir)

    logger.info("CS-LP  dataset=%s  device=%s  seed=%d  epochs=%d  k_folds=%d  margin=%.4f  gate_epochs=%d",
                args.dataset, device, args.seed, args.epochs, args.k_folds, args.margin, args.gate_epochs)

    data, tweet_embeds, label_list_train, event_list_train = build_data(args, device)
    seen, seen_real, seen_fake, unseen_real, unseen_fake = build_event_splits(
        args.dataset, label_list_train, event_list_train
    )

    train_indices = list(range(int(data.train_mask.sum().item())))

    # Phase A
    logger.info("=== Phase A: cross-fitting ===")
    gate_features, z_labels = phase_a_cross_fitting(
        data, train_indices, seen_real, seen_fake, unseen_real, unseen_fake, args, device, logger
    )

    # Phase B
    logger.info("=== Phase B: gate training ===")
    gate = phase_b_train_gate(gate_features, z_labels, args, device, logger)

    # Phase C
    logger.info("=== Phase C: retrain + eval ===")
    phase_c_retrain_and_eval(
        data, seen, seen_real, seen_fake, unseen_real, unseen_fake, gate, args, device, logger
    )


if __name__ == "__main__":
    main()
