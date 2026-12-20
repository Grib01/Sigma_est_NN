"""Runs the numerical study and writes one CSV file per (estimator, N, dimension, hyperparameters).

    python -m experiments.run --preset full --out experiments/runs/full

Every file holds one row per seed. A cell whose files already exist is skipped, so an interrupted run
can be restarted with the same command.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .coefficient import Coefficient
from .config import PRESETS, ExperimentConfig
from .nadaraya_watson import run_nadaraya_watson
from .projection import run_projection
from .stacked import build_data, train_stack

COLUMNS = [
    "estimator", "seed", "dimension", "N_train", "M", "width", "depth", "s_ratio", "level", "bandwidth",
    "n_eval_points", "n_parameters", "n_nonzero", "valid_error", "test_error", "best_step", "steps_run",
    "pd_violation_rate", "train_frac_in_Q", "test_frac_in_Q", "time_s", "device", "dtype", "torch_version",
]


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        # The simulation is in float64, which the MPS backend does not support.
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def nn_file(out: Path, estimator: str, n_train: int, d: int, width: int, ratio: float) -> Path:
    return out / estimator / f"Ntrain_{n_train}_dim_{d}_width_{width}_sratio_{ratio}_results.csv"


def projection_file(out: Path, n_train: int, d: int, level: int) -> Path:
    return out / "prewavelet" / f"Ntrain_{n_train}_dim_{d}_level_{level}_results.csv"


def nw_file(out: Path, n_train: int, d: int, bandwidth: float) -> Path:
    return out / "nadaraya_watson" / f"Ntrain_{n_train}_dim_{d}_bandwidth_{bandwidth}_results.csv"


def write_rows(path: Path, rows: list, device: torch.device) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {"device": str(device), "dtype": "float32 (simulation and truth in float64)", "torch_version": torch.__version__}
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **extra})


def missing_cells(cfg: ExperimentConfig, out: Path, d: int) -> bool:
    for n_train in cfg.n_train:
        for estimator in cfg.estimators:
            for width in cfg.widths:
                if not all(nn_file(out, estimator, n_train, d, width, r).exists() for r in cfg.sparsity_ratios):
                    return True
        if d in cfg.projection_dims and not all(projection_file(out, n_train, d, j).exists() for j in cfg.projection_levels):
            return True
        if d in cfg.nw_dims and not all(nw_file(out, n_train, d, h).exists() for h in cfg.nw_bandwidths):
            return True
    return False


def write_reference(out: Path, coef: Coefficient, data, d: int) -> None:
    """Risk of the constant predictor I_d on each test set: the level that an estimator must beat."""
    path = out / "reference" / f"dim_{d}_constant_predictor.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dimension", "seed", "identity_risk"])
        risks = []
        for seed in range(data.test_phi.shape[0]):
            gap = coef.a_from_phi(data.test_phi[seed].to(torch.float64)) - torch.eye(d, dtype=torch.float64, device=data.test_phi.device)
            risks.append(float((gap.pow(2).sum(dim=(-1, -2)) * data.test_in_q[seed]).sum() / data.test_phi.shape[1]))
            writer.writerow([d, seed, risks[-1]])
    print(f"[d={d}] risk of the constant predictor I: {np.mean(risks):.3e}", flush=True)


def write_metadata(cfg: ExperimentConfig, out: Path, device: torch.device, coefficients: dict) -> None:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    metadata = {
        "config": cfg.to_dict(),
        "depth_by_dimension": {str(d): cfg.depth(d) for d in cfg.dims},
        "coefficients": coefficients,
        "command": " ".join(sys.argv),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": commit,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    cfg = PRESETS[args.preset]
    device = resolve_device(args.device)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    coefficients = {
        str(d): Coefficient.from_config(cfg, d, torch.device("cpu")).describe()
        for d in cfg.dims
    }
    write_metadata(cfg, out, device, coefficients)
    print(f"preset={cfg.name} device={device} out={out}", flush=True)

    for d in cfg.dims:
        if not missing_cells(cfg, out, d):
            print(f"[d={d}] all cells done", flush=True)
            continue
        coef = Coefficient.from_config(cfg, d, device)
        start = time.perf_counter()
        data = build_data(cfg, coef, d, device)
        print(
            f"[d={d}] simulated {cfg.n_seeds} seeds in {time.perf_counter() - start:.1f}s, "
            f"test points in Q: {float(data.test_in_q.float().mean()):.3f}",
            flush=True,
        )
        write_reference(out, coef, data, d)
        for n_train in cfg.n_train:
            for estimator in cfg.estimators:
                for width in cfg.widths:
                    files = {r: nn_file(out, estimator, n_train, d, width, r) for r in cfg.sparsity_ratios}
                    if all(path.exists() for path in files.values()):
                        continue
                    rows = train_stack(cfg, coef, data, estimator, d, n_train, width, device)
                    for ratio, path in files.items():
                        write_rows(path, [row for row in rows if row["s_ratio"] == float(ratio)], device)
                    risk = np.mean([row["test_error"] for row in rows])
                    steps = np.mean([row["steps_run"] for row in rows])
                    print(
                        f"[d={d} N={n_train}] {estimator} width={width}: mean test risk {risk:.3e}, "
                        f"mean steps {steps:.0f}, {rows[0]['time_s']:.1f}s",
                        flush=True,
                    )
            if d in cfg.projection_dims:
                for level in cfg.projection_levels:
                    path = projection_file(out, n_train, d, level)
                    if path.exists():
                        continue
                    rows = run_projection(cfg, coef, data, d, n_train, level)
                    write_rows(path, rows, device)
                    print(
                        f"[d={d} N={n_train}] prewavelet level={level}: mean test risk "
                        f"{np.mean([row['test_error'] for row in rows]):.3e}, {sum(row['time_s'] for row in rows):.1f}s",
                        flush=True,
                    )
            if d in cfg.nw_dims:
                files = {h: nw_file(out, n_train, d, h) for h in cfg.nw_bandwidths}
                if not all(path.exists() for path in files.values()):
                    rows = run_nadaraya_watson(cfg, coef, data, d, n_train)
                    for bandwidth, path in files.items():
                        write_rows(path, [row for row in rows if row["bandwidth"] == bandwidth], device)
                    best = min(np.mean([row["test_error"] for row in rows if row["bandwidth"] == h]) for h in files)
                    seconds = sum(row["time_s"] for row in rows) / len(files)
                    print(f"[d={d} N={n_train}] nadaraya_watson: best mean test risk {best:.3e}, {seconds:.1f}s", flush=True)
        del data
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
