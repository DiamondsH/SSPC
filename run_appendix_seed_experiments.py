#!/usr/bin/env python3
"""Run multi-seed training experiments for SSPC.

The script is intentionally separate from the training entry point.  It reads
the best hyper-parameter row from `configs/best_hyperparams.csv`, runs fixed seeds
sequentially, and writes auditable per-seed artifacts under train_log_appendix/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASETS = ("pheme", "twitter", "weibo")
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
METRIC_FIELDS = ("best_acc", "best_precision", "best_recall", "best_f1")
BEST_LINE_RE = re.compile(
    r"\[Phase C\]\s+Best Epoch\s+(\d+)\s+"
    r"Acc=([0-9.]+)\s+Prec=([0-9.]+)\s+Rec=([0-9.]+)\s+F1=([0-9.]+)"
)


@dataclass(frozen=True)
class SearchConfig:
    dataset: str
    source_summary: str
    source_run_dir: str
    dropout: float
    margin: float
    llm_conf_threshold: float
    gate_gamma: float
    search_best_acc: float
    search_best_precision: float
    search_best_recall: float
    search_best_f1: float
    search_best_epoch: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run appendix seed experiments for train_sspc.py"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        choices=list(DEFAULT_DATASETS),
        help="Datasets to run, in the given order.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help="Random seeds to run for each dataset.",
    )
    parser.add_argument(
        "--conda-env",
        default="",
        help="Optional conda environment. Empty value uses the current Python interpreter.",
    )
    parser.add_argument("--output-dir", default="train_log_appendix")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--train-script", default="train_sspc.py")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running.")
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Alias for --dry-run, kept for quick command inspection.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun even if a completed result already exists for that seed.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue later seeds/datasets after a failed training command.",
    )
    return parser.parse_args()


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def as_epoch(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value in ("", None):
        return 10**12
    return int(float(value))


def summary_path_for(dataset: str) -> Path:
    base = ROOT / f"hypersearch_results_sspc_{dataset}"
    summary_ori = base / "summary_ori.csv"
    if summary_ori.exists():
        return summary_ori
    return base / "summary.csv"


def load_best_config(dataset: str) -> SearchConfig:
    config_path = ROOT / "configs" / "best_hyperparams.csv"
    if config_path.exists():
        with config_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            if row.get("dataset") == dataset:
                return SearchConfig(
                    dataset=dataset,
                    source_summary=str(config_path.relative_to(ROOT)),
                    source_run_dir="",
                    dropout=as_float(row, "dropout"),
                    margin=as_float(row, "margin"),
                    llm_conf_threshold=as_float(row, "llm_conf_threshold"),
                    gate_gamma=as_float(row, "gate_gamma"),
                    search_best_acc=as_float(row, "best_acc"),
                    search_best_precision=as_float(row, "best_precision"),
                    search_best_recall=as_float(row, "best_recall"),
                    search_best_f1=as_float(row, "best_f1"),
                    search_best_epoch=as_epoch(row, "best_epoch"),
                )
        raise ValueError(f"No row for dataset={dataset} in {config_path}")

    summary_path = summary_path_for(dataset)
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing hypersearch summary for {dataset}: {summary_path}")

    with summary_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    completed = [row for row in rows if row.get("status") == "completed"]
    if not completed:
        raise ValueError(f"No completed rows in {summary_path}")

    best = max(
        completed,
        key=lambda row: (
            as_float(row, "best_f1"),
            as_float(row, "best_acc"),
            -as_epoch(row, "best_epoch"),
        ),
    )
    return SearchConfig(
        dataset=dataset,
        source_summary=str(summary_path.relative_to(ROOT)),
        source_run_dir=best["run_dir"],
        dropout=as_float(best, "dropout"),
        margin=as_float(best, "margin"),
        llm_conf_threshold=as_float(best, "llm_conf_threshold"),
        gate_gamma=as_float(best, "gate_gamma"),
        search_best_acc=as_float(best, "best_acc"),
        search_best_precision=as_float(best, "best_precision"),
        search_best_recall=as_float(best, "best_recall"),
        search_best_f1=as_float(best, "best_f1"),
        search_best_epoch=as_epoch(best, "best_epoch"),
    )


def build_command(args: argparse.Namespace, cfg: SearchConfig, seed: int, seed_dir: Path) -> list[str]:
    runner = (
        ["conda", "run", "-n", args.conda_env, "python"]
        if args.conda_env
        else [sys.executable]
    )
    return runner + [
        args.train_script,
        "--dataset",
        cfg.dataset,
        "--data-dir",
        args.data_dir,
        "--seed",
        str(seed),
        "--dropout",
        f"{cfg.dropout:g}",
        "--margin",
        f"{cfg.margin:g}",
        "--llm-conf-threshold",
        f"{cfg.llm_conf_threshold:g}",
        "--gate-gamma",
        f"{cfg.gate_gamma:g}",
        "--log-dir",
        str((seed_dir / "logs").relative_to(ROOT)),
        "--ckpt-dir",
        str((seed_dir / "checkpoints").relative_to(ROOT)),
        "--no-save-checkpoint",
    ]


def parse_best_metrics(log_path: Path) -> dict[str, float | int]:
    if not log_path.exists():
        return {}
    match = None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        found = BEST_LINE_RE.search(line)
        if found:
            match = found
    if not match:
        return {}
    return {
        "best_epoch": int(match.group(1)),
        "best_acc": float(match.group(2)),
        "best_precision": float(match.group(3)),
        "best_recall": float(match.group(4)),
        "best_f1": float(match.group(5)),
    }


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def load_existing_result(seed_dir: Path) -> dict | None:
    result_path = seed_dir / "result.json"
    if not result_path.exists():
        return None
    with result_path.open(encoding="utf-8") as f:
        result = json.load(f)
    return result if result.get("status") == "completed" else None


def tail_text(path: Path, max_lines: int = 80) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def result_row(result: dict) -> dict:
    cfg = result["config"]
    metrics = result.get("metrics", {})
    return {
        "dataset": cfg["dataset"],
        "seed": result["seed"],
        "status": result["status"],
        "returncode": result.get("returncode", ""),
        "duration_sec": result.get("duration_sec", ""),
        "dropout": cfg["dropout"],
        "margin": cfg["margin"],
        "llm_conf_threshold": cfg["llm_conf_threshold"],
        "gate_gamma": cfg["gate_gamma"],
        "best_acc": metrics.get("best_acc", ""),
        "best_precision": metrics.get("best_precision", ""),
        "best_recall": metrics.get("best_recall", ""),
        "best_f1": metrics.get("best_f1", ""),
        "best_epoch": metrics.get("best_epoch", ""),
        "run_dir": result["run_dir"],
        "log_file": result.get("log_file", ""),
        "source_summary": cfg["source_summary"],
        "source_run_dir": cfg["source_run_dir"],
    }


def aggregate_rows(dataset: str, rows: list[dict]) -> list[dict]:
    completed = [row for row in rows if row.get("dataset") == dataset and row.get("status") == "completed"]
    if not completed:
        return []

    out = []
    for metric in METRIC_FIELDS:
        values = [float(row[metric]) for row in completed if row.get(metric) not in ("", None)]
        if not values:
            continue
        mean = sum(values) / len(values)
        std = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1)) if len(values) > 1 else 0.0
        out.append(
            {
                "dataset": dataset,
                "metric": metric,
                "n": len(values),
                "mean": f"{mean:.6f}",
                "std": f"{std:.6f}",
                "min": f"{min(values):.6f}",
                "max": f"{max(values):.6f}",
            }
        )
    return out


def refresh_summaries(output_dir: Path, datasets: Iterable[str]) -> None:
    all_results = []
    for result_path in sorted(output_dir.glob("*/seed_*/result.json")):
        with result_path.open(encoding="utf-8") as f:
            all_results.append(json.load(f))

    rows = [result_row(result) for result in all_results]
    row_fields = [
        "dataset",
        "seed",
        "status",
        "returncode",
        "duration_sec",
        "dropout",
        "margin",
        "llm_conf_threshold",
        "gate_gamma",
        "best_acc",
        "best_precision",
        "best_recall",
        "best_f1",
        "best_epoch",
        "run_dir",
        "log_file",
        "source_summary",
        "source_run_dir",
    ]

    for dataset in datasets:
        dataset_rows = [row for row in rows if row.get("dataset") == dataset]
        dataset_rows.sort(key=lambda row: int(row["seed"]))
        write_csv(output_dir / f"{dataset}_seed_summary.csv", dataset_rows, row_fields)
        write_csv(
            output_dir / f"{dataset}_seed_stats.csv",
            aggregate_rows(dataset, dataset_rows),
            ["dataset", "metric", "n", "mean", "std", "min", "max"],
        )

    rows.sort(key=lambda row: (row.get("dataset", ""), int(row.get("seed", 0))))
    write_csv(output_dir / "appendix_seed_summary.csv", rows, row_fields)
    stats = []
    for dataset in DEFAULT_DATASETS:
        stats.extend(aggregate_rows(dataset, rows))
    write_csv(
        output_dir / "appendix_seed_stats.csv",
        stats,
        ["dataset", "metric", "n", "mean", "std", "min", "max"],
    )


def run_one(args: argparse.Namespace, cfg: SearchConfig, seed: int, output_dir: Path) -> dict:
    seed_dir = output_dir / cfg.dataset / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "logs").mkdir(exist_ok=True)
    (seed_dir / "checkpoints").mkdir(exist_ok=True)

    existing = load_existing_result(seed_dir)
    if existing and not args.force:
        print(f"[skip] {cfg.dataset} seed {seed}: completed result already exists")
        return existing

    command = build_command(args, cfg, seed, seed_dir)
    config_payload = {
        "dataset": cfg.dataset,
        "seed": seed,
        "source_summary": cfg.source_summary,
        "source_run_dir": cfg.source_run_dir,
        "dropout": cfg.dropout,
        "margin": cfg.margin,
        "llm_conf_threshold": cfg.llm_conf_threshold,
        "gate_gamma": cfg.gate_gamma,
        "search_best_acc": cfg.search_best_acc,
        "search_best_precision": cfg.search_best_precision,
        "search_best_recall": cfg.search_best_recall,
        "search_best_f1": cfg.search_best_f1,
        "search_best_epoch": cfg.search_best_epoch,
    }
    write_json(seed_dir / "config.json", config_payload)
    (seed_dir / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")

    if args.dry_run or args.print_only:
        print(shlex.join(command))
        return {
            "dataset": cfg.dataset,
            "seed": seed,
            "status": "dry_run",
            "run_dir": str(seed_dir.relative_to(ROOT)),
            "config": config_payload,
            "command": command,
        }

    print(f"[run] {cfg.dataset} seed {seed}: {shlex.join(command)}")
    start = time.time()
    stdout_path = seed_dir / "stdout.log"
    stderr_path = seed_dir / "stderr.log"
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        proc = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, text=True)

    duration = round(time.time() - start, 1)
    log_path = seed_dir / "logs" / f"sspc_{cfg.dataset}_training.log"
    metrics = parse_best_metrics(log_path)
    status = "completed" if proc.returncode == 0 and metrics else "failed"
    result = {
        "dataset": cfg.dataset,
        "seed": seed,
        "status": status,
        "returncode": proc.returncode,
        "duration_sec": duration,
        "run_dir": str(seed_dir.relative_to(ROOT)),
        "log_file": str(log_path.relative_to(ROOT)),
        "stdout_file": str(stdout_path.relative_to(ROOT)),
        "stderr_file": str(stderr_path.relative_to(ROOT)),
        "config": config_payload,
        "command": command,
        "metrics": metrics,
    }
    if status != "completed":
        result["stdout_tail"] = tail_text(stdout_path)
        result["stderr_tail"] = tail_text(stderr_path)
        result["training_log_tail"] = tail_text(log_path)
    write_json(seed_dir / "result.json", result)
    print(f"[{status}] {cfg.dataset} seed {seed}: duration={duration}s metrics={metrics}")
    return result


def main() -> int:
    args = parse_args()
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    configs = {dataset: load_best_config(dataset) for dataset in args.datasets}
    for dataset in args.datasets:
        cfg = configs[dataset]
        print(
            f"[config] {dataset}: d={cfg.dropout:g} m={cfg.margin:g} "
            f"ct={cfg.llm_conf_threshold:g} gg={cfg.gate_gamma:g} "
            f"from {cfg.source_summary} ({cfg.source_run_dir})"
        )

    for dataset in args.datasets:
        cfg = configs[dataset]
        for seed in args.seeds:
            result = run_one(args, cfg, seed, output_dir)
            if not (args.dry_run or args.print_only):
                refresh_summaries(output_dir, DEFAULT_DATASETS)
            if result.get("status") == "failed" and not args.continue_on_error:
                print(f"[stop] failed at {dataset} seed {seed}")
                return 1

    if args.dry_run or args.print_only:
        print("[dry-run] no training commands were executed")
    else:
        refresh_summaries(output_dir, DEFAULT_DATASETS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
