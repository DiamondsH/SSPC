#!/usr/bin/env python3
"""Dedicated K/T/d_g hyperparameter search for SSPC training."""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


KTDG_PARAM_GRID = {
    "k_folds": [1, 3, 5, 7],
    "lpaiters": [1, 2, 3],
    "gate_hidden_dim": [4, 16, 32, 64, 128],
}

DEFAULT_BASE_PARAMS = {
    "dropout": 0.85,
    "margin": 0.15,
    "llm_conf_threshold": 0.6,
    "gate_gamma": 0.05,
}

SUMMARY_FIELDS = [
    "run_dir",
    "dataset",
    "seed",
    "status",
    "duration_sec",
    "k_folds",
    "lpaiters",
    "gate_hidden_dim",
    "dropout",
    "margin",
    "llm_conf_threshold",
    "gate_gamma",
    "best_acc",
    "best_precision",
    "best_recall",
    "best_f1",
    "best_epoch",
    "log_path",
]

csv_lock = threading.Lock()


def get_available_gpus() -> List[int]:
    """Detect available GPUs."""
    try:
        import torch

        if torch.cuda.is_available():
            return list(range(torch.cuda.device_count()))
    except ImportError:
        pass

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            return [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    except Exception:
        pass

    return []


def get_default_output_dir(dataset: str) -> str:
    return f"train_log_hypersearch_results/hypersearch_results_sspc_ktdg_{dataset}"


def get_run_log_path(run_dir: str, dataset: str) -> Path:
    return Path(run_dir) / "logs" / f"sspc_{dataset}_training.log"


def generate_run_name(index: int, config: Dict[str, object]) -> str:
    return (
        f"run_{index:03d}_"
        f"k{config['k_folds']}_"
        f"t{config['lpaiters']}_"
        f"dg{config['gate_hidden_dim']}"
    )


def parse_best_line(log_path: Path) -> Optional[Dict[str, float]]:
    if not log_path.exists():
        return None

    best_acc = 0.0
    best_precision = 0.0
    best_recall = 0.0
    best_f1 = 0.0
    best_epoch = 0

    with log_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if "[Phase C] Best Epoch" not in line or "Acc=" not in line:
                continue
            parts = line.split()
            for idx, part in enumerate(parts):
                if part == "Epoch" and idx + 1 < len(parts):
                    best_epoch = int(float(parts[idx + 1]))
                elif part.startswith("Acc="):
                    best_acc = float(part.split("=", 1)[1])
                elif part.startswith("Prec="):
                    best_precision = float(part.split("=", 1)[1])
                elif part.startswith("Rec="):
                    best_recall = float(part.split("=", 1)[1])
                elif part.startswith("F1="):
                    best_f1 = float(part.split("=", 1)[1])

    if best_epoch <= 0:
        return None

    return {
        "best_acc": best_acc,
        "best_precision": best_precision,
        "best_recall": best_recall,
        "best_f1": best_f1,
        "best_epoch": best_epoch,
    }


def check_experiment_completed(run_dir: str, dataset: str) -> bool:
    config_path = Path(run_dir) / "config.json"
    log_path = get_run_log_path(run_dir, dataset)
    return config_path.exists() and parse_best_line(log_path) is not None


def find_historical_summary(dataset: str, explicit_output_dir: Optional[str]) -> Optional[Path]:
    candidates = [
        Path(f"hypersearch_results_sspc_{dataset}/summary.csv"),
        Path(f"train_log_hypersearch_results/hypersearch_results_sspc_{dataset}/summary.csv"),
    ]
    if explicit_output_dir:
        candidates.append(Path(explicit_output_dir) / "summary.csv")

    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if candidate.exists():
            return candidate
    return None


def infer_base_params(dataset: str, explicit_output_dir: Optional[str]) -> Dict[str, float]:
    if dataset == "pheme":
        return dict(DEFAULT_BASE_PARAMS)

    summary_path = find_historical_summary(dataset, explicit_output_dir)
    if summary_path is None:
        return dict(DEFAULT_BASE_PARAMS)

    best_row = None
    best_acc = float("-inf")
    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                acc = float(row.get("best_acc", ""))
            except (TypeError, ValueError):
                continue
            if acc > best_acc:
                best_acc = acc
                best_row = row

    if best_row is None:
        return dict(DEFAULT_BASE_PARAMS)

    inferred = {}
    for key, default_value in DEFAULT_BASE_PARAMS.items():
        try:
            inferred[key] = float(best_row[key])
        except (KeyError, TypeError, ValueError):
            inferred[key] = default_value
    return inferred


def build_all_configs(base_params: Dict[str, float], seed: int) -> List[Tuple[int, Dict[str, object], str]]:
    param_names = list(KTDG_PARAM_GRID.keys())
    param_values = [KTDG_PARAM_GRID[name] for name in param_names]
    configs = []
    for index, values in enumerate(itertools.product(*param_values), start=1):
        config = dict(base_params)
        config.update(dict(zip(param_names, values)))
        config["seed"] = seed
        run_name = generate_run_name(index, config)
        configs.append((index, config, run_name))
    return configs


def extract_results(run_dir: str, dataset: str) -> Optional[Dict[str, float]]:
    return parse_best_line(get_run_log_path(run_dir, dataset))


def write_summary_rows(summary_path: Path, rows: List[Dict[str, object]]) -> None:
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def refresh_results_view(summary_path: Path, results_view_path: Path) -> None:
    if not summary_path.exists():
        return

    with summary_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    def sort_key(row: Dict[str, str]) -> Tuple[int, float, int]:
        status_rank = 1 if row.get("status") == "completed" else 0
        try:
            acc = float(row.get("best_acc", ""))
        except (TypeError, ValueError):
            acc = float("-inf")
        try:
            epoch = int(float(row.get("best_epoch", "")))
        except (TypeError, ValueError):
            epoch = -1
        return (status_rank, acc, epoch)

    rows.sort(key=sort_key, reverse=True)
    write_summary_rows(results_view_path, rows)


def append_or_replace_summary_row(
    summary_path: Path,
    results_view_path: Path,
    row: Dict[str, object],
) -> None:
    with csv_lock:
        rows: List[Dict[str, object]] = []
        if summary_path.exists():
            with summary_path.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        replaced = False
        for idx, existing in enumerate(rows):
            if existing.get("run_dir") == row["run_dir"]:
                rows[idx] = row
                replaced = True
                break
        if not replaced:
            rows.append(row)

        write_summary_rows(summary_path, rows)
        refresh_results_view(summary_path, results_view_path)


def build_summary_row(
    config: Dict[str, object],
    run_dir: str,
    dataset: str,
    duration: float,
    status: str,
) -> Dict[str, object]:
    log_path = get_run_log_path(run_dir, dataset)
    results = extract_results(run_dir, dataset) if status == "completed" else None

    row: Dict[str, object] = {
        "run_dir": run_dir,
        "dataset": dataset,
        "seed": config["seed"],
        "status": status,
        "duration_sec": f"{duration:.1f}",
        "k_folds": config["k_folds"],
        "lpaiters": config["lpaiters"],
        "gate_hidden_dim": config["gate_hidden_dim"],
        "dropout": config["dropout"],
        "margin": config["margin"],
        "llm_conf_threshold": config["llm_conf_threshold"],
        "gate_gamma": config["gate_gamma"],
        "log_path": str(log_path),
        "best_acc": "",
        "best_precision": "",
        "best_recall": "",
        "best_f1": "",
        "best_epoch": "",
    }
    if results:
        row.update(results)
    return row


def run_single_experiment(
    config: Dict[str, object],
    run_dir: str,
    dataset: str,
    index: int,
    total: int,
    gpu_id: Optional[int],
    extra_train_args: Optional[List[str]] = None,
) -> Tuple[Dict[str, object], str, float, str]:
    start_time = time.time()
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)

    with (run_path / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)

    cmd = [
        sys.executable,
        "train_sspc.py",
        "--dataset",
        dataset,
        "--seed",
        str(config["seed"]),
        "--dropout",
        str(config["dropout"]),
        "--margin",
        str(config["margin"]),
        "--llm-conf-threshold",
        str(config["llm_conf_threshold"]),
        "--gate-gamma",
        str(config["gate_gamma"]),
        "--k-folds",
        str(config["k_folds"]),
        "--lpaiters",
        str(config["lpaiters"]),
        "--gate-hidden-dim",
        str(config["gate_hidden_dim"]),
        "--log-dir",
        str(run_path / "logs"),
        "--ckpt-dir",
        str(run_path / "checkpoints"),
        "--no-save-checkpoint",
    ]
    if extra_train_args:
        cmd.extend(extra_train_args)

    if gpu_id is not None:
        cmd.extend(["--device", f"cuda:{gpu_id}"])
        device_label = f"GPU {gpu_id}"
    else:
        cmd.extend(["--device", "cpu"])
        device_label = "CPU"

    print(f"[{index}/{total}] Starting: {run_path.name} on {device_label}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            check=False,
        )
        duration = time.time() - start_time

        stdout_stderr_path = run_path / "stdout_stderr.txt"
        with stdout_stderr_path.open("w", encoding="utf-8") as handle:
            handle.write("COMMAND:\n")
            handle.write(" ".join(cmd))
            handle.write("\n\nSTDOUT:\n")
            handle.write(result.stdout)
            handle.write("\n\nSTDERR:\n")
            handle.write(result.stderr)

        completed = result.returncode == 0 and check_experiment_completed(run_dir, dataset)
        status = "completed" if completed else "failed"
        print(f"[{index}/{total}] {status.upper()}: {run_path.name} ({duration:.1f}s)")
        return config, run_dir, duration, status
    except Exception:
        duration = time.time() - start_time
        return config, run_dir, duration, "failed"


def log_search_header(
    log_path: Path,
    dataset: str,
    seed: int,
    output_dir: Path,
    base_params: Dict[str, float],
    available_gpus: List[int],
    parallel: int,
    experiments_to_run: int,
    total_experiments: int,
) -> None:
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n{'=' * 80}\n")
        handle.write(f"Search started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        handle.write(f"Dataset: {dataset}\n")
        handle.write(f"Seed: {seed}\n")
        handle.write(f"Output directory: {output_dir}\n")
        handle.write(f"Base params: {json.dumps(base_params, ensure_ascii=False)}\n")
        handle.write(f"K/T/d_g grid size: {total_experiments}\n")
        handle.write(f"Experiments to run: {experiments_to_run}\n")
        handle.write(f"Parallel workers: {parallel}\n")
        handle.write(f"GPUs: {available_gpus if available_gpus else 'CPU'}\n")
        handle.write(f"{'=' * 80}\n")


def log_search_footer(log_path: Path, completed: int, failed: int, total_time_sec: float) -> None:
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"Search completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        handle.write(f"Completed: {completed}\n")
        handle.write(f"Failed: {failed}\n")
        handle.write(f"Total time (sec): {total_time_sec:.1f}\n")
        handle.write(f"{'=' * 80}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="K/T/d_g hyperparameter search for SSPC"
    )
    parser.add_argument("--dataset", default="pheme", choices=["twitter", "weibo", "pheme"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--parallel", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--gpus", type=str, default=None)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument(
        "--train-arg",
        dest="train_args",
        action="append",
        default=[],
        help="Extra argument forwarded to the training script; repeatable, e.g. --train-arg=--epochs=5",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir or get_default_output_dir(args.dataset))
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.cpu_only:
        available_gpus: List[int] = []
        print("Running in CPU-only mode")
    elif args.gpus:
        available_gpus = [int(token.strip()) for token in args.gpus.split(",") if token.strip()]
        print(f"Using specified GPUs: {available_gpus}")
    else:
        available_gpus = get_available_gpus()
        print(f"Auto-detected GPUs: {available_gpus}" if available_gpus else "No GPUs detected, running on CPU")

    if args.parallel is None:
        args.parallel = len(available_gpus) if available_gpus else 2

    base_params = infer_base_params(args.dataset, args.output_dir)
    all_configs = []
    for index, config, run_name in build_all_configs(base_params, args.seed):
        run_dir = str(output_dir / run_name)
        all_configs.append((index, config, run_dir))

    total_experiments = len(all_configs)
    if total_experiments != 60:
        raise RuntimeError(f"Expected 60 configurations, got {total_experiments}")

    if args.resume:
        pending_configs = []
        for index, config, run_dir in all_configs:
            if check_experiment_completed(run_dir, args.dataset):
                print(f"Skipping completed: {Path(run_dir).name}")
                row = build_summary_row(config, run_dir, args.dataset, duration=0.0, status="completed")
                append_or_replace_summary_row(output_dir / "summary.csv", output_dir / "results_view.csv", row)
            else:
                pending_configs.append((index, config, run_dir))
        all_configs = pending_configs

    summary_path = output_dir / "summary.csv"
    results_view_path = output_dir / "results_view.csv"
    search_log_path = output_dir / "search_log.txt"

    print(f"\n{'=' * 80}")
    print("Hyperparameter Search Configuration")
    print(f"{'=' * 80}")
    print(f"Dataset: {args.dataset}")
    print(f"Seed: {args.seed}")
    print(f"Total configurations: {total_experiments}")
    print(f"Experiments to run: {len(all_configs)}")
    print(f"Parallel workers: {args.parallel}")
    print(f"Base params: {base_params}")
    print(f"Output directory: {output_dir}")
    print(f"{'=' * 80}\n")

    log_search_header(
        search_log_path,
        args.dataset,
        args.seed,
        output_dir,
        base_params,
        available_gpus,
        args.parallel,
        len(all_configs),
        total_experiments,
    )

    if not all_configs:
        refresh_results_view(summary_path, results_view_path)
        print("No experiments to run. All completed.")
        return

    start_time = time.time()
    completed = 0
    failed = 0

    with ProcessPoolExecutor(max_workers=args.parallel) as executor:
        future_to_config = {}
        for idx, (index, config, run_dir) in enumerate(all_configs):
            gpu_id = available_gpus[idx % len(available_gpus)] if available_gpus else None
            future = executor.submit(
                run_single_experiment,
                config,
                run_dir,
                args.dataset,
                index,
                total_experiments,
                gpu_id,
                args.train_args,
            )
            future_to_config[future] = (config, run_dir)

        for future in as_completed(future_to_config):
            config, run_dir = future_to_config[future]
            try:
                config_result, run_dir_result, duration, status = future.result()
            except Exception:
                config_result = config
                run_dir_result = run_dir
                duration = 0.0
                status = "failed"

            row = build_summary_row(config_result, run_dir_result, args.dataset, duration, status)
            append_or_replace_summary_row(summary_path, results_view_path, row)

            if status == "completed":
                completed += 1
            else:
                failed += 1

            total_done = completed + failed
            elapsed = time.time() - start_time
            avg_time = elapsed / total_done if total_done else 0.0
            remaining = len(all_configs) - total_done
            eta_sec = avg_time * remaining
            print(
                f"Progress: [{total_done}/{len(all_configs)}] "
                f"Completed: {completed} | Failed: {failed} | ETA: {eta_sec / 60:.1f}min"
            )

    total_time_sec = time.time() - start_time
    log_search_footer(search_log_path, completed, failed, total_time_sec)

    print(f"\n{'=' * 80}")
    print("Hyperparameter Search Completed")
    print(f"{'=' * 80}")
    print(f"Completed: {completed}")
    print(f"Failed: {failed}")
    print(f"Total time: {total_time_sec / 60:.1f} minutes")
    print(f"Summary CSV: {summary_path}")
    print(f"Results View CSV: {results_view_path}")
    print(f"Search Log: {search_log_path}")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
