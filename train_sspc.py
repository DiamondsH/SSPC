#!/usr/bin/env python3
"""SSPC: Semantic-Structural Propagation Calibration.

Public training entry point matching the paper.  It combines:
  1. LGR: learnable graph refinement with high-confidence pseudo-label pairs.
  2. MGVP: the FCN-LP graph predictor producing base and propagated outputs.
  3. CPUG/SCGC: a 4D cross-fitted propagation utility gate with semantic-
     structural conflict coupling.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmd import MMDLoss
from model import FCN_LP
from train import (
    accuracy, build_data, build_event_splits, safe_mmd_loss,
    setup_logger, setup_seed, to_float, resolve_device,
)
from train_llm_cs_lp_coupled import (
    load_llm_signals, compute_semantic_conflict,
    build_gate_features_coupled, UtilityGateCoupled,
    coupled_gate_loss, phase_b_train_gate_coupled,
)
from train_llm_cs_lp_learnable import LearnableLGR
from train_cs_lp import combine_predictions

import time


def train_fcn_lp_with_learnable_lgr(
    data, train_node_indices, seen_real, seen_fake, unseen_real, unseen_fake,
    llm_labels, llm_conf, args, device, epochs, logger, phase_label
):
    """训练FCN_LP + 可学习LGR（用于Phase A的fold训练）."""
    train_set = set(train_node_indices)
    fold_seen_real = [i for i in seen_real if i in train_set]
    fold_seen_fake = [i for i in seen_fake if i in train_set]
    fold_unseen_real = [i for i in unseen_real if i in train_set]
    fold_unseen_fake = [i for i in unseen_fake if i in train_set]
    fold_seen = fold_seen_real + fold_seen_fake

    model = FCN_LP(
        data.x.shape[1], args.hidden, args.num_classes, args.dropout,
        data.num_edges, args.lpaiters, args.gcnnum
    ).to(device)

    learnable_lgr = LearnableLGR().to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(learnable_lgr.parameters()),
        lr=args.lr, weight_decay=args.weight_decay
    )

    criterion_cls = nn.CrossEntropyLoss()
    criterion_mmd = MMDLoss(kernel_type="linear")

    for epoch in range(epochs):
        model.train()
        learnable_lgr.train()
        optimizer.zero_grad()

        edge_attr_refined = learnable_lgr(
            data.edge_index, llm_labels, llm_conf, data.edge_attr,
            conf_threshold=args.llm_conf_threshold
        )

        original_edge_attr = data.edge_attr
        data.edge_attr = edge_attr_refined
        out, yhat, x = model(data)
        data.edge_attr = original_edge_attr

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
    learnable_lgr.eval()
    with torch.no_grad():
        edge_attr_eval = learnable_lgr(
            data.edge_index, llm_labels, llm_conf, data.edge_attr,
            conf_threshold=args.llm_conf_threshold
        )
        original_edge_attr = data.edge_attr
        data.edge_attr = edge_attr_eval
        p_base, p_lp, x = model(data)
        data.edge_attr = original_edge_attr

    return p_base, p_lp, x


def phase_a_cross_fitting_full(
    data, train_indices, seen_real, seen_fake, unseen_real, unseen_fake,
    llm_labels, llm_conf, args, device, logger
):
    """Phase A with learnable LGR in each fold."""
    N_train = len(train_indices)
    gate_features_all = torch.zeros(N_train, 4, device=device)
    z_all = torch.zeros(N_train, device=device)

    if args.k_folds == 1:
        logger.info("[Phase A] K=1 special case: single-fold cross-fitting on all train nodes")
        fold_train_nodes = list(train_indices)
        fold_pred_nodes = list(train_indices)

        p_base, p_lp, _ = train_fcn_lp_with_learnable_lgr(
            data, fold_train_nodes, seen_real, seen_fake, unseen_real, unseen_fake,
            llm_labels, llm_conf, args, device, epochs=args.epochs, logger=logger,
            phase_label="Fold1_K1"
        )

        sc = compute_semantic_conflict(
            llm_labels, llm_conf, p_lp, conf_threshold=args.llm_conf_threshold
        )
        gf = build_gate_features_coupled(p_base, p_lp, data.edge_index, semantic_conflict=sc)

        ce_base = F.cross_entropy(p_base[fold_pred_nodes], data.y[fold_pred_nodes], reduction='none')
        ce_lp = F.cross_entropy(p_lp[fold_pred_nodes], data.y[fold_pred_nodes], reduction='none')
        z_fold = (ce_lp + args.margin < ce_base).float()

        gate_features_all[:] = gf[fold_pred_nodes]
        z_all[:] = z_fold
    else:
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)

        for fold_idx, (train_fold, pred_fold) in enumerate(kf.split(train_indices)):
            fold_train_nodes = [train_indices[i] for i in train_fold]
            fold_pred_nodes = [train_indices[i] for i in pred_fold]

            logger.info("[Phase A] Fold %d/%d: train=%d pred=%d",
                       fold_idx + 1, args.k_folds, len(fold_train_nodes), len(fold_pred_nodes))

            p_base, p_lp, _ = train_fcn_lp_with_learnable_lgr(
                data, fold_train_nodes, seen_real, seen_fake, unseen_real, unseen_fake,
                llm_labels, llm_conf, args, device, epochs=args.epochs, logger=logger,
                phase_label=f"Fold{fold_idx+1}"
            )

            sc = compute_semantic_conflict(
                llm_labels, llm_conf, p_lp, conf_threshold=args.llm_conf_threshold
            )
            gf = build_gate_features_coupled(p_base, p_lp, data.edge_index, semantic_conflict=sc)

            ce_base = F.cross_entropy(p_base[fold_pred_nodes], data.y[fold_pred_nodes], reduction='none')
            ce_lp = F.cross_entropy(p_lp[fold_pred_nodes], data.y[fold_pred_nodes], reduction='none')
            z_fold = (ce_lp + args.margin < ce_base).float()

            gate_features_all[pred_fold] = gf[fold_pred_nodes]
            z_all[pred_fold] = z_fold

    z_rate = z_all.mean().item()
    logger.info("[Phase A] done — z=1 rate: %.4f", z_rate)
    return gate_features_all, z_all


def phase_c_sspc(
    data, seen, seen_real, seen_fake, unseen_real, unseen_fake,
    gate, llm_labels, llm_conf, args, device, logger
):
    """Phase C: 联合Gate + 可学习LGR."""
    os.makedirs(os.path.join(args.ckpt_dir, args.dataset), exist_ok=True)
    best_ckpt_path = os.path.join(args.ckpt_dir, args.dataset, "sspc_best.pt")

    model = FCN_LP(
        data.x.shape[1], args.hidden, args.num_classes, args.dropout,
        data.num_edges, args.lpaiters, args.gcnnum
    ).to(device)

    learnable_lgr = LearnableLGR().to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(learnable_lgr.parameters()),
        lr=args.lr, weight_decay=args.weight_decay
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

        edge_attr_refined = learnable_lgr(
            data.edge_index, llm_labels, llm_conf, data.edge_attr,
            conf_threshold=args.llm_conf_threshold
        )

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

            sc = compute_semantic_conflict(
                llm_labels, llm_conf, p_lp_e, conf_threshold=args.llm_conf_threshold
            )
            gf_e = build_gate_features_coupled(p_base_e, p_lp_e, data.edge_index, semantic_conflict=sc)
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


def parse_args():
    parser = argparse.ArgumentParser(description="SSPC training")
    parser.add_argument("--dataset", default="pheme", choices=["twitter", "weibo", "pheme"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--pseudo-label-file",
        default=None,
        help="Pseudo-label CSV filename under data-dir/dataset. Defaults to pseudo_labels.csv with legacy fallback.",
    )
    parser.add_argument("--log-dir", default="train_log")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5500)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.85)
    parser.add_argument("--lpaiters", type=int, default=2)
    parser.add_argument("--gcnnum", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--gate-epochs", type=int, default=2000)
    parser.add_argument("--gate-hidden-dim", type=int, default=16)
    parser.add_argument("--no-save-checkpoint", action="store_true")
    parser.add_argument("--gate-gamma", type=float, default=0.1)
    parser.add_argument("--llm-conf-threshold", type=float, default=0.7)
    args = parser.parse_args()
    if args.k_folds < 1:
        parser.error("--k-folds must be >= 1")
    if args.gate_hidden_dim < 1:
        parser.error("--gate-hidden-dim must be >= 1")
    return args


def main():
    args = parse_args()
    setup_seed(args.seed)
    device = resolve_device(args.device)
    logger = setup_logger(f"sspc_{args.dataset}", args.log_dir)

    logger.info(
        "SSPC: dataset=%s device=%s seed=%d k_folds=%d lpaiters=%d gate_hidden_dim=%d",
        args.dataset, device, args.seed, args.k_folds, args.lpaiters, args.gate_hidden_dim,
    )
    logger.info("SSPC uses learnable LGR in both Phase A and Phase C")

    data, tweet_embeds, label_list_train, event_list_train = build_data(args, device)
    seen, seen_real, seen_fake, unseen_real, unseen_fake = build_event_splits(
        args.dataset, label_list_train, event_list_train
    )

    llm_labels, llm_conf = load_llm_signals(args, device)
    train_indices = list(range(int(data.train_mask.sum().item())))

    logger.info("=== Phase A: cross-fitting with learnable LGR ===")
    gate_features, z_labels = phase_a_cross_fitting_full(
        data, train_indices, seen_real, seen_fake, unseen_real, unseen_fake,
        llm_labels, llm_conf, args, device, logger
    )

    logger.info("=== Phase B: gate training with coupled loss ===")
    gate = UtilityGateCoupled(input_dim=4, hidden_dim=args.gate_hidden_dim).to(device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=1e-3)
    sc = gate_features[:, 3]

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
        args.gate_gamma, args.gate_hidden_dim,
    )

    logger.info("=== Phase C: SSPC final training (CPUG + learnable LGR) ===")
    phase_c_sspc(
        data, seen, seen_real, seen_fake, unseen_real, unseen_fake,
        gate, llm_labels, llm_conf, args, device, logger
    )


if __name__ == "__main__":
    main()
