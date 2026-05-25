#!/usr/bin/env python3
"""Hyperparameter search for SSPC.

Systematically explores different hyperparameter combinations and saves
results to independent directories for each run.

GPU Management:
- Automatically detects available GPUs
- Distributes experiments across GPUs evenly
- Each experiment uses a dedicated GPU to maximize utilization
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import csv
import threading

# Define hyperparameter search space
PARAM_GRID = {
    # 'dropout': [0.8, 0.84, 0.88],
    'dropout': [0.85],
    'margin': [0.1, 0.15, 0.2],
    'llm_conf_threshold': [0.5, 0.6,0.7, 0.8, 0.9],
    'gate_gamma': [0.01, 0.05, 0.1, 0.3, 0.5, 1.0]
}

# Lock for thread-safe CSV writing
csv_lock = threading.Lock()


def get_available_gpus() -> List[int]:
    """Detect available GPUs.

    Returns:
        List of GPU IDs (e.g., [0, 1, 2, 3])
    """
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            return list(range(gpu_count))
        else:
            return []
    except ImportError:
        # If torch not available in main process, try nvidia-smi
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                return [int(line.strip()) for line in result.stdout.strip().split('\n') if line.strip()]
        except Exception:
            pass
        return []


def generate_run_name(index: int, config: Dict) -> str:
    """Generate a descriptive run directory name."""
    param_str = (
        f"d{config['dropout']:.2f}_"
        f"m{config['margin']:.2f}_"
        f"ct{config['llm_conf_threshold']:.1f}_"
        f"gg{config['gate_gamma']:.2f}"
    )
    return f"run_{index:03d}_{param_str}"


def check_experiment_completed(run_dir: str, dataset: str) -> bool:
    """Check if an experiment has already been completed."""
    log_path = Path(run_dir) / "logs" / f"sspc_{dataset}_training.log"
    config_path = Path(run_dir) / "config.json"

    if not log_path.exists() or not config_path.exists():
        return False

    # Check if log contains the final best results line
    try:
        with open(log_path, 'r') as f:
            content = f.read()
            # Look for the completion marker
            return "[Phase C] Best Epoch" in content and "Acc=" in content
    except Exception:
        return False


def extract_results(run_dir: str, dataset: str) -> Optional[Dict]:
    """Extract results from training log file."""
    log_path = Path(run_dir) / "logs" / f"sspc_{dataset}_training.log"

    if not log_path.exists():
        return None

    try:
        # Parse log file to find best results
        best_acc = 0.0
        best_precision = 0.0
        best_recall = 0.0
        best_f1 = 0.0
        best_epoch = 0

        with open(log_path, 'r') as f:
            for line in f:
                # Look for the final best results line
                # Format: "[Phase C] Best Epoch 123  Acc=0.9234  Prec=0.9123  Rec=0.9345  F1=0.9234"
                if "[Phase C] Best Epoch" in line and "Acc=" in line:
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if part == "Epoch":
                            best_epoch = int(parts[i + 1])
                        elif part.startswith("Acc="):
                            best_acc = float(part.split("=")[1])
                        elif part.startswith("Prec="):
                            best_precision = float(part.split("=")[1])
                        elif part.startswith("Rec="):
                            best_recall = float(part.split("=")[1])
                        elif part.startswith("F1="):
                            best_f1 = float(part.split("=")[1])

        if best_epoch > 0:
            return {
                'best_acc': best_acc,
                'best_precision': best_precision,
                'best_recall': best_recall,
                'best_f1': best_f1,
                'best_epoch': best_epoch
            }
        return None

    except Exception as e:
        print(f"Error extracting results from {log_path}: {e}")
        return None


def run_single_experiment(
    config: Dict,
    run_dir: str,
    dataset: str,
    data_dir: str,
    index: int,
    total: int,
    gpu_id: Optional[int] = None
) -> Tuple[Dict, str, float, str]:
    """Run a single experiment with given hyperparameters.

    Args:
        config: Hyperparameter configuration
        run_dir: Output directory for this run
        dataset: Dataset name
        index: Experiment index
        total: Total number of experiments
        gpu_id: GPU ID to use (None for CPU)

    Returns:
        (config, run_dir, duration, status)
    """
    start_time = time.time()

    # Create run directory
    os.makedirs(run_dir, exist_ok=True)

    # Save config
    config_path = Path(run_dir) / "config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    # Build command
    cmd = [
        sys.executable,
        'train_sspc.py',
        '--dataset', dataset,
        '--data-dir', data_dir,
        '--dropout', str(config['dropout']),
        '--margin', str(config['margin']),
        '--llm-conf-threshold', str(config['llm_conf_threshold']),
        '--gate-gamma', str(config['gate_gamma']),
        '--log-dir', f'{run_dir}/logs',
        '--ckpt-dir', f'{run_dir}/checkpoints',
        '--no-save-checkpoint'
    ]

    # Add GPU device specification
    if gpu_id is not None:
        cmd.extend(['--device', f'cuda:{gpu_id}'])
        gpu_info = f" on GPU {gpu_id}"
    else:
        cmd.extend(['--device', 'cpu'])
        gpu_info = " on CPU"

    print(f"[{index}/{total}] Starting: {Path(run_dir).name}{gpu_info}")

    try:
        # Run training
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.abspath(__file__))
        )

        duration = time.time() - start_time

        if result.returncode == 0:
            print(f"[{index}/{total}] Completed: {Path(run_dir).name} ({duration:.1f}s)")
            return config, run_dir, duration, "completed"
        else:
            print(f"[{index}/{total}] Failed: {Path(run_dir).name}")
            print(f"Error: {result.stderr[:200]}")
            return config, run_dir, duration, "failed"

    except Exception as e:
        duration = time.time() - start_time
        print(f"[{index}/{total}] Exception: {Path(run_dir).name} - {str(e)}")
        return config, run_dir, duration, "failed"


def append_to_summary(
    summary_path: Path,
    config: Dict,
    run_dir: str,
    dataset: str,
    duration: float,
    status: str
):
    """Append results to summary CSV file (thread-safe)."""
    with csv_lock:
        # Check if file exists to determine if we need to write header
        file_exists = summary_path.exists()

        with open(summary_path, 'a', newline='') as f:
            fieldnames = [
                'run_dir', 'dataset', 'status', 'duration_sec',
                'dropout', 'margin', 'llm_conf_threshold', 'gate_gamma',
                'best_acc', 'best_precision', 'best_recall', 'best_f1', 'best_epoch'
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)

            if not file_exists:
                writer.writeheader()

            # Extract results if completed
            results = extract_results(run_dir, dataset) if status == "completed" else None

            row = {
                'run_dir': run_dir,
                'dataset': dataset,
                'status': status,
                'duration_sec': f"{duration:.1f}",
                **config
            }

            if results:
                row.update(results)
            else:
                row.update({
                    'best_acc': '',
                    'best_precision': '',
                    'best_recall': '',
                    'best_f1': '',
                    'best_epoch': ''
                })

            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Hyperparameter search for SSPC"
    )
    parser.add_argument(
        '--dataset',
        required=True,
        choices=['twitter', 'weibo', 'pheme'],
        help='Dataset to run experiments on'
    )
    parser.add_argument(
        '--data-dir',
        default='data',
        help='Root directory containing dataset folders'
    )
    parser.add_argument(
        '--parallel',
        type=int,
        default=None,
        help='Number of parallel experiments (default: auto-detect based on GPUs)'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from previous run, skip completed experiments'
    )
    parser.add_argument(
        '--output-dir',
        default=None,
        help='Output directory for all results (default: hypersearch_results_sspc_{dataset})'
    )
    parser.add_argument(
        '--gpus',
        type=str,
        default=None,
        help='Comma-separated GPU IDs to use (e.g., "0,1,2"). Default: auto-detect all GPUs'
    )
    parser.add_argument(
        '--cpu-only',
        action='store_true',
        help='Force CPU-only execution (ignore GPUs)'
    )

    args = parser.parse_args()

    # Set default output directory based on dataset
    if args.output_dir is None:
        args.output_dir = f'hypersearch_results_sspc_{args.dataset}'

    # Detect or parse GPU configuration
    if args.cpu_only:
        available_gpus = []
        print("Running in CPU-only mode")
    elif args.gpus:
        available_gpus = [int(g.strip()) for g in args.gpus.split(',')]
        print(f"Using specified GPUs: {available_gpus}")
    else:
        available_gpus = get_available_gpus()
        if available_gpus:
            print(f"Auto-detected GPUs: {available_gpus}")
        else:
            print("No GPUs detected, running on CPU")

    # Determine parallel workers
    if args.parallel is None:
        if available_gpus:
            # One worker per GPU for maximum GPU utilization
            args.parallel = len(available_gpus)
        else:
            # CPU-only: use 2 workers by default
            args.parallel = 2
        print(f"Auto-set parallel workers: {args.parallel}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    summary_path = output_dir / "summary.csv"
    log_path = output_dir / "search_log.txt"

    # Generate all configurations
    param_names = list(PARAM_GRID.keys())
    param_values = [PARAM_GRID[name] for name in param_names]
    all_configs = []

    for i, values in enumerate(itertools.product(*param_values), 1):
        config = dict(zip(param_names, values))
        run_name = generate_run_name(i, config)
        run_dir = str(output_dir / run_name)
        all_configs.append((i, config, run_dir))

    total_experiments = len(all_configs)

    # Filter out completed experiments if resuming
    if args.resume:
        pending_configs = []
        for i, config, run_dir in all_configs:
            if check_experiment_completed(run_dir, args.dataset):
                print(f"Skipping completed: {Path(run_dir).name}")
            else:
                pending_configs.append((i, config, run_dir))
        all_configs = pending_configs

    print(f"\n{'='*70}")
    print(f"SSPC Hyperparameter Search Configuration")
    print(f"{'='*70}")
    print(f"Dataset: {args.dataset}")
    print(f"Total configurations: {total_experiments}")
    print(f"Experiments to run: {len(all_configs)}")
    print(f"Parallel workers: {args.parallel}")
    if available_gpus:
        print(f"GPUs: {available_gpus} ({len(available_gpus)} GPUs)")
        print(f"GPU utilization: Each experiment uses a dedicated GPU")
    else:
        print(f"Device: CPU")
    print(f"Output directory: {output_dir}")
    print(f"{'='*70}\n")

    if len(all_configs) == 0:
        print("No experiments to run. All completed!")
        return

    # Log search start
    with open(log_path, 'a') as f:
        f.write(f"\n{'='*70}\n")
        f.write(f"Search started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Dataset: {args.dataset}, Parallel: {args.parallel}\n")
        f.write(f"GPUs: {available_gpus if available_gpus else 'CPU'}\n")
        f.write(f"Experiments to run: {len(all_configs)}/{total_experiments}\n")
        f.write(f"{'='*70}\n")

    # Run experiments in parallel with GPU assignment
    start_time = time.time()
    completed = 0
    failed = 0

    with ProcessPoolExecutor(max_workers=args.parallel) as executor:
        # Submit all jobs with GPU assignment
        future_to_config = {}
        for idx, (i, config, run_dir) in enumerate(all_configs):
            # Assign GPU in round-robin fashion
            if available_gpus:
                gpu_id = available_gpus[idx % len(available_gpus)]
            else:
                gpu_id = None

            future = executor.submit(
                run_single_experiment,
                config, run_dir, args.dataset, args.data_dir, i, total_experiments, gpu_id
            )
            future_to_config[future] = (i, config, run_dir)

        # Process completed jobs
        for future in as_completed(future_to_config):
            i, config, run_dir = future_to_config[future]

            try:
                config_result, run_dir_result, duration, status = future.result()

                # Update summary
                append_to_summary(
                    summary_path, config_result, run_dir_result,
                    args.dataset, duration, status
                )

                if status == "completed":
                    completed += 1
                else:
                    failed += 1

                # Print progress
                total_done = completed + failed
                elapsed = time.time() - start_time
                avg_time = elapsed / total_done if total_done > 0 else 0
                remaining = len(all_configs) - total_done
                eta = avg_time * remaining

                print(f"\nProgress: [{total_done}/{len(all_configs)}] "
                      f"Completed: {completed} | Failed: {failed} | "
                      f"ETA: {eta/60:.1f}min\n")

            except Exception as e:
                print(f"Error processing result for {run_dir}: {e}")
                failed += 1

    # Final summary
    total_time = time.time() - start_time

    print(f"\n{'='*70}")
    print(f"SSPC Hyperparameter Search Completed")
    print(f"{'='*70}")
    print(f"Total experiments: {len(all_configs)}")
    print(f"Completed: {completed}")
    print(f"Failed: {failed}")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Average time per experiment: {total_time/len(all_configs):.1f} seconds")
    if available_gpus:
        print(f"GPU utilization: {len(available_gpus)} GPUs used")
    print(f"\nResults saved to: {summary_path}")
    print(f"{'='*70}\n")

    # Log search end
    with open(log_path, 'a') as f:
        f.write(f"\nSearch completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Completed: {completed}, Failed: {failed}\n")
        f.write(f"Total time: {total_time/60:.1f} minutes\n")
        f.write(f"{'='*70}\n")


if __name__ == "__main__":
    main()
