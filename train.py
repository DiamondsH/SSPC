#!/usr/bin/env python3
import argparse
import logging
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Data

from mmd import MMDLoss
from model import FCN_LP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FCN-LP with logging and checkpoints.")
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
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda/cuda:0...")
    return parser.parse_args()


def setup_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return device_arg


def setup_logger(dataset_name: str, log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{dataset_name}_training.log")
    logger_name = f"fcnlp_train_{dataset_name}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def build_event_splits(
    dataset_name: str,
    label_list_train: List[int],
    event_list_train: List[str],
) -> Tuple[List[int], List[int], List[int], List[int], List[int]]:
    def get_data_splits(
        selected_events: List[str], unselected_events: List[str]
    ) -> Tuple[List[int], List[int], List[int], List[int]]:
        event_map: Dict[str, Tuple[List[int], List[int]]] = {}
        for i, (label, event) in enumerate(zip(label_list_train, event_list_train)):
            if event not in event_map:
                event_map[event] = ([], [])
            if label == 1:
                event_map[event][0].append(i)
            else:
                event_map[event][1].append(i)

        seen_real: List[int] = []
        seen_fake: List[int] = []
        unseen_real: List[int] = []
        unseen_fake: List[int] = []
        for event in selected_events:
            if event in event_map:
                seen_real.extend(event_map[event][0])
                seen_fake.extend(event_map[event][1])
        for event in unselected_events:
            if event in event_map:
                unseen_real.extend(event_map[event][0])
                unseen_fake.extend(event_map[event][1])

        return seen_real, seen_fake, unseen_real, unseen_fake

    if dataset_name == "weibo":
        all_tweets = list(range(len(label_list_train)))
        unseen = set(random.sample(all_tweets, len(label_list_train) // 3))
        seen = [idx for idx in all_tweets if idx not in unseen]
        seen_real = [idx for idx in seen if label_list_train[idx] == 1]
        seen_fake = [idx for idx in seen if label_list_train[idx] == 0]
        unseen_real = [idx for idx in unseen if label_list_train[idx] == 1]
        unseen_fake = [idx for idx in unseen if label_list_train[idx] == 0]
    elif dataset_name == "twitter":
        selected_events = [
            "boston",
            "columbianChemicals",
            "nepal",
            "pigFish",
            "bringback",
            "sochi",
            "malaysia",
            "sandy",
            "passport",
            "underwater",
            "livr",
        ]
        unselected_events = ["elephant", "garissa", "eclipse", "samurai"]
        seen_real, seen_fake, unseen_real, unseen_fake = get_data_splits(
            selected_events, unselected_events
        )
        seen = seen_real + seen_fake
    elif dataset_name == "pheme":
        selected_events = ["Ottawa Shooting", "sydney siege", "Charlie Hebdo", "GermanwingsCrash"]
        unselected_events = ["Ferguson"]
        seen_real, seen_fake, unseen_real, unseen_fake = get_data_splits(
            selected_events, unselected_events
        )
        seen = seen_real + seen_fake
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return seen, seen_real, seen_fake, unseen_real, unseen_fake


def accuracy(output: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if output.ndim == 1:
        preds = torch.where(output >= 0.5, 1, 0)
        labels_idx = labels.long()
    else:
        preds = output.max(1)[1].type_as(labels)
        labels_idx = labels.max(1)[1]

    tp = torch.sum(preds * labels_idx)
    fp = torch.sum(preds * (1 - labels_idx))
    fn = torch.sum((1 - preds) * labels_idx)
    tn = torch.sum((1 - preds) * (1 - labels_idx))

    acc = (tp + tn) / (tp + tn + fp + fn + 1e-10)
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    return acc, precision, recall, f1


def build_data(args: argparse.Namespace, device: str):
    dataset_root = os.path.join(args.data_dir, args.dataset)
    train_data = pd.read_csv(os.path.join(dataset_root, "dataforGCN_train.csv"))
    test_data = pd.read_csv(os.path.join(dataset_root, "dataforGCN_test.csv"))
    tweet_embeds = torch.load(os.path.join(dataset_root, "TweetEmbeds.pt"), map_location=device)
    tweet_graph = torch.load(os.path.join(dataset_root, "TweetGraph.pt"), map_location=device)

    label_list_train = train_data["label"].tolist()
    event_list_train = train_data["event"].tolist()
    label_list_test = test_data["label"].tolist()

    labels: List[torch.Tensor] = []
    for label_list in [label_list_train, label_list_test]:
        labels_i = torch.zeros([len(label_list), args.num_classes], requires_grad=False)
        for j, label in enumerate(label_list):
            labels_i[j] = (
                torch.FloatTensor([1.0, 0.0])
                if label == 1
                else torch.FloatTensor([0.0, 1.0])
            )
        labels.append(labels_i)

    labels_tensor = torch.cat(labels, 0)
    data = Data(
        x=tweet_embeds.float(),
        edge_index=tweet_graph.coalesce().indices(),
        edge_attr=tweet_graph.coalesce().values().unsqueeze(-1),
        train_mask=torch.tensor(
            [True] * len(label_list_train) + [False] * (len(labels_tensor) - len(label_list_train))
        ).bool(),
        test_mask=torch.tensor(
            [False] * len(label_list_train) + [True] * (len(labels_tensor) - len(label_list_train))
        ).bool(),
        y=labels_tensor,
    ).to(device)
    return data, tweet_embeds, label_list_train, event_list_train


def safe_mmd_loss(
    criterion: MMDLoss,
    x: torch.Tensor,
    unseen_real: List[int],
    seen_real: List[int],
    unseen_fake: List[int],
    seen_fake: List[int],
) -> torch.Tensor:
    loss = torch.zeros(1, device=x.device, dtype=x.dtype).squeeze(0)
    if unseen_real and seen_real:
        loss = loss + criterion(x[unseen_real], x[seen_real])
    if unseen_fake and seen_fake:
        loss = loss + criterion(x[unseen_fake], x[seen_fake])
    return loss


def to_float(value: torch.Tensor) -> float:
    return float(value.item() if torch.is_tensor(value) else value)


def train_main(args: argparse.Namespace) -> None:
    setup_seed(args.seed)
    device = resolve_device(args.device)
    logger = setup_logger(args.dataset, args.log_dir)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    dataset_ckpt_dir = os.path.join(args.ckpt_dir, args.dataset)
    os.makedirs(dataset_ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(dataset_ckpt_dir, "best_acc.pt")
    last_ckpt_path = os.path.join(dataset_ckpt_dir, "last.pt")

    data, tweet_embeds, label_list_train, event_list_train = build_data(args, device)
    seen, seen_real, seen_fake, unseen_real, unseen_fake = build_event_splits(
        args.dataset, label_list_train, event_list_train
    )

    model = FCN_LP(
        tweet_embeds.shape[1],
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
    best_precision = 0.0
    best_recall = 0.0
    best_f1 = 0.0

    logger.info(
        "Start training: dataset=%s device=%s seed=%d epochs=%d lr=%g",
        args.dataset,
        device,
        args.seed,
        args.epochs,
        args.lr,
    )

    for epoch in range(args.epochs):
        t = time.time()
        model.train()
        optimizer.zero_grad()
        out, yhat, x = model(data)

        fcn_loss = criterion_cls(out[seen], data.y[seen])
        lpn_loss = criterion_cls(yhat[seen], data.y[seen])
        mmd_loss = safe_mmd_loss(
            criterion_mmd, x, unseen_real, seen_real, unseen_fake, seen_fake
        )
        loss_train = fcn_loss + lpn_loss + mmd_loss

        acc_train, _, _, _ = accuracy(yhat[data.train_mask], data.y[data.train_mask])
        loss_train.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, yhat_eval, _ = model(data)
            acc_test, precision_test, recall_test, f1_test = accuracy(
                yhat_eval[data.test_mask], data.y[data.test_mask]
            )

        loss_value = to_float(loss_train)
        acc_train_value = to_float(acc_train)
        acc_test_value = to_float(acc_test)
        precision_value = to_float(precision_test)
        recall_value = to_float(recall_test)
        f1_value = to_float(f1_test)

        logger.info(
            "Epoch: %03d, loss_train: %.4f, acc_train: %.4f, Test Acc: %.4f, Test Precision: %.4f, Test Recall: %.4f, Test F1: %.4f, time: %.4fs",
            epoch + 1,
            loss_value,
            acc_train_value,
            acc_test_value,
            precision_value,
            recall_value,
            f1_value,
            time.time() - t,
        )

        if acc_test_value > max_test_acc:
            max_test_acc = acc_test_value
            best_epoch = epoch + 1
            best_precision = precision_value
            best_recall = recall_value
            best_f1 = f1_value

            torch.save(
                {
                    "epoch": best_epoch,
                    "best_acc": max_test_acc,
                    "best_precision": best_precision,
                    "best_recall": best_recall,
                    "best_f1": best_f1,
                    "dataset": args.dataset,
                    "seed": args.seed,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_args": vars(args),
                },
                best_ckpt_path,
            )

    torch.save(
        {
            "epoch": args.epochs,
            "dataset": args.dataset,
            "seed": args.seed,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_args": vars(args),
            "best_epoch": best_epoch,
            "best_acc": max_test_acc,
            "best_precision": best_precision,
            "best_recall": best_recall,
            "best_f1": best_f1,
        },
        last_ckpt_path,
    )

    logger.info(
        "Best Epoch: %03d, Max Test Acc: %.4f, Precision: %.4f, Recall: %.4f, F1: %.4f",
        best_epoch,
        max_test_acc,
        best_precision,
        best_recall,
        best_f1,
    )
    logger.info("Saved best checkpoint to %s", best_ckpt_path)
    logger.info("Saved last checkpoint to %s", last_ckpt_path)


if __name__ == "__main__":
    train_main(parse_args())
