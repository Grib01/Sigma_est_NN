#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import TypeVar

import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hyperparameters.hyperparameters_search import (
    make_experiment_seed,
    mean,
    parse_float_grid,
    parse_int_grid,
    simulate_increment_dataset,
    write_row,
)
from src.metrics import compute_metrics
from src import kernel as kernel_method
from src.sde import DiffusionStudySpec


@dataclass(frozen=True)
class KernelPreparedData:
    x_train: np.ndarray
    label_train: np.ndarray
    x_select_valid: np.ndarray
    label_select_valid: np.ndarray
    true_select_valid: np.ndarray
    x_test: np.ndarray
    label_test: np.ndarray
    true_test: np.ndarray


KERNEL_CONFIG_FIELDNAMES = [
    "kernel",
    "c_diff",
]

KERNEL_SEARCH_RESULT_FIELDNAMES = [
    "d",
    "n_train_paths",
    "n_valid_paths",
    "n_test_paths",
    *KERNEL_CONFIG_FIELDNAMES,
    "n_success",
    "valid_true_mse_mean",
    "test_true_mse_mean",
    "valid_label_mse_mean",
    "test_label_mse_mean",
    "best_epoch_mean",
    "checkpoint_path",
]

KERNEL_SEED_RESULT_FIELDNAMES = [
    "d",
    "n_train_paths",
    "n_valid_paths",
    "n_test_paths",
    *KERNEL_CONFIG_FIELDNAMES,
    "seed_offset",
    "seed",
    "valid_true_mse",
    "valid_label_mse",
    "test_true_mse",
    "test_label_mse",
    "best_epoch",
]


def _normalize_float(value: float | str) -> str:
    return format(float(value), ".12g")


def _kernel_config_key(row: dict[str, float | int | str] | dict[str, str]) -> tuple[str, str]:
    return (str(row["kernel"]), _normalize_float(row["c_diff"]))


def _matches_required_fields(row: dict[str, str], required_fields: dict[str, str]) -> bool:
    return all(row.get(key) == value for key, value in required_fields.items())


def _merge_completed_rows(existing: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    existing_success = int(float(existing["n_success"]))
    new_success = int(float(new["n_success"]))
    if new_success > existing_success:
        preferred = dict(new)
        fallback = existing
    elif existing_success > new_success:
        preferred = dict(existing)
        fallback = new
    elif float(new["valid_true_mse_mean"]) < float(existing["valid_true_mse_mean"]):
        preferred = dict(new)
        fallback = existing
    else:
        preferred = dict(existing)
        fallback = new

    if not preferred.get("checkpoint_path") and fallback.get("checkpoint_path"):
        preferred["checkpoint_path"] = fallback["checkpoint_path"]
    return preferred


T = TypeVar("T")


def _expect_single_choice(values: list[T], *, name: str) -> T:
    if len(values) != 1:
        raise ValueError(f"{name} must contain exactly one value to stay paper-faithful.")
    return values[0]


def _load_completed_rows(
    csv_path: Path,
    *,
    expected_n_success: int,
    allowed_keys: set[tuple[str, str]],
    required_fields: dict[str, str],
) -> dict[tuple[str, str], dict[str, str]]:
    if not csv_path.exists():
        return {}

    completed_rows: dict[tuple[str, str], dict[str, str]] = {}
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                key = _kernel_config_key(row)
                n_success = int(float(row["n_success"]))
            except (KeyError, TypeError, ValueError):
                continue

            if key not in allowed_keys or n_success < expected_n_success or not _matches_required_fields(row, required_fields):
                continue
            if key in completed_rows:
                completed_rows[key] = _merge_completed_rows(completed_rows[key], dict(row))
            else:
                completed_rows[key] = dict(row)
    return completed_rows


def _default_seed_trace_state() -> dict[str, list[int] | list[float]]:
    return {
        "completed_seed_offsets": [],
        "valid_true_values": [],
        "valid_label_values": [],
        "test_true_values": [],
        "test_label_values": [],
        "best_epochs": [],
    }


def _load_seed_trace_state(
    seed_results_path: Path,
    *,
    config_key: tuple[str, str],
    required_fields: dict[str, str],
    expected_n_success: int,
) -> dict[str, list[int] | list[float]]:
    if not seed_results_path.exists():
        return _default_seed_trace_state()

    by_seed_offset: dict[int, dict[str, str]] = {}
    with seed_results_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                row_config_key = _kernel_config_key(row)
                seed_offset = int(float(row["seed_offset"]))
                float(row["valid_true_mse"])
                float(row["valid_label_mse"])
                float(row["test_true_mse"])
                float(row["test_label_mse"])
                float(row["best_epoch"])
            except (KeyError, TypeError, ValueError):
                continue

            if seed_offset < 0 or seed_offset >= expected_n_success:
                continue
            if row_config_key != config_key or not _matches_required_fields(row, required_fields):
                continue
            by_seed_offset[seed_offset] = dict(row)

    if not by_seed_offset:
        return _default_seed_trace_state()

    completed_seed_offsets = sorted(by_seed_offset)
    return {
        "completed_seed_offsets": completed_seed_offsets,
        "valid_true_values": [float(by_seed_offset[seed_offset]["valid_true_mse"]) for seed_offset in completed_seed_offsets],
        "valid_label_values": [float(by_seed_offset[seed_offset]["valid_label_mse"]) for seed_offset in completed_seed_offsets],
        "test_true_values": [float(by_seed_offset[seed_offset]["test_true_mse"]) for seed_offset in completed_seed_offsets],
        "test_label_values": [float(by_seed_offset[seed_offset]["test_label_mse"]) for seed_offset in completed_seed_offsets],
        "best_epochs": [float(by_seed_offset[seed_offset]["best_epoch"]) for seed_offset in completed_seed_offsets],
    }


def _write_best_rows_by_dimension(
    out_dir: Path,
    best_rows: dict[int, dict[int, dict[str, float | int | str]]],
) -> None:
    best_by_dimension_dir = out_dir / "best_by_dimension"
    best_by_dimension_dir.mkdir(parents=True, exist_ok=True)
    for d, rows_by_n in sorted(best_rows.items()):
        for csv_path in (
            best_by_dimension_dir / f"best_d_{d}.csv",
            out_dir / f"best_parameters_d_{d}.csv",
        ):
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=KERNEL_SEARCH_RESULT_FIELDNAMES)
                writer.writeheader()
                for n_train_paths in sorted(rows_by_n):
                    writer.writerow(rows_by_n[n_train_paths])


def kernel_row_fields(*, c_diff: float) -> dict[str, float | int | str]:
    return {
        "kernel": kernel_method.kernel_name(),
        "c_diff": float(c_diff),
    }


def prepare_kernel_search_data(
    *,
    study_spec: DiffusionStudySpec,
    n_train_paths: int,
    n_select_valid_paths: int,
    n_test_paths: int,
    horizon: float,
    n_steps: int,
    x0_dist: str,
    x0_scale: float,
    seed: int,
) -> KernelPreparedData:
    _, x_train, label_train, _, dt = simulate_increment_dataset(
        study_spec=study_spec,
        n_paths=n_train_paths,
        horizon=horizon,
        n_steps=n_steps,
        x0_dist=x0_dist,
        x0_scale=x0_scale,
        seed=seed,
        data_device=None,
    )
    _, x_select_valid, label_select_valid, true_select_valid, valid_dt = simulate_increment_dataset(
        study_spec=study_spec,
        n_paths=n_select_valid_paths,
        horizon=horizon,
        n_steps=n_steps,
        x0_dist=x0_dist,
        x0_scale=x0_scale,
        seed=seed + 1,
        data_device=None,
    )
    _, x_test, label_test, true_test, test_dt = simulate_increment_dataset(
        study_spec=study_spec,
        n_paths=n_test_paths,
        horizon=horizon,
        n_steps=n_steps,
        x0_dist=x0_dist,
        x0_scale=x0_scale,
        seed=seed + 2,
        data_device=None,
    )
    if not np.isclose(dt, valid_dt) or not np.isclose(dt, test_dt):
        raise ValueError("Inconsistent time steps across training, validation, and test datasets.")

    return KernelPreparedData(
        x_train=np.asarray(x_train, dtype=np.float64),
        label_train=np.asarray(label_train, dtype=np.float64),
        x_select_valid=np.asarray(x_select_valid, dtype=np.float64),
        label_select_valid=np.asarray(label_select_valid, dtype=np.float64),
        true_select_valid=np.asarray(true_select_valid, dtype=np.float64),
        x_test=np.asarray(x_test, dtype=np.float64),
        label_test=np.asarray(label_test, dtype=np.float64),
        true_test=np.asarray(true_test, dtype=np.float64),
    )


def evaluate_kernel_config(
    prepared_data,
    *,
    d: int,
    c_diff: float,
    eval_chunk_size: int,
) -> tuple[float, float, float, float]:
    x_train = prepared_data.x_train
    label_train = prepared_data.label_train
    x_valid = prepared_data.x_select_valid
    label_valid = prepared_data.label_select_valid
    true_valid = prepared_data.true_select_valid
    x_test = prepared_data.x_test
    label_test = prepared_data.label_test
    true_test = prepared_data.true_test

    bandwidth = kernel_method.mpra_global_bandwidth(n_train_queries=x_train.shape[0], d=d, c_diff=c_diff)
    pred_valid = kernel_method.estimate_nw_direct(
        query_points=x_valid,
        sample_points=x_train,
        sample_targets=label_train,
        bandwidth=bandwidth,
        eval_chunk_size=eval_chunk_size,
    )
    pred_test = kernel_method.estimate_nw_direct(
        query_points=x_test,
        sample_points=x_train,
        sample_targets=label_train,
        bandwidth=bandwidth,
        eval_chunk_size=eval_chunk_size,
    )
    valid_true_mse = float(compute_metrics(pred_valid, true_valid)["mse"])
    valid_label_mse = float(compute_metrics(pred_valid, label_valid)["mse"])
    test_true_mse = float(compute_metrics(pred_test, true_test)["mse"])
    test_label_mse = float(compute_metrics(pred_test, label_test)["mse"])
    return valid_true_mse, valid_label_mse, test_true_mse, test_label_mse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paper-aligned kernel runner with prescribed bandwidth, independent test evaluation, and CSV outputs compatible with convergence_risk.py."
    )
    parser.add_argument("--dims", type=str, default="1,2")
    parser.add_argument("--n_paths_grid", type=str, default="100,200,500,1000,2000")
    parser.add_argument("--drift_mode", type=str, default="one_minus_x", choices=["one_minus_x", "zero", "constant_one"])
    parser.add_argument("--c_diff_grid", type=str, default="1.0")
    parser.add_argument("--eval_chunk_size", type=int, default=256)
    parser.add_argument("--n_seeds", type=int, default=50)
    parser.add_argument("--base_seed", type=int, default=1)
    parser.add_argument("--horizon", type=float, default=1.0)
    parser.add_argument("--n_steps", type=int, default=100)
    parser.add_argument("--x0_dist", type=str, default="gaussian", choices=["zero", "gaussian", "uniform"])
    parser.add_argument("--x0_scale", type=float, default=1.0)
    parser.add_argument("--n_valid_paths", type=int, default=1000)
    parser.add_argument("--n_test_paths", type=int, default=1000)
    parser.add_argument("--stopping_valid_ratio", type=float, default=0.2)
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "results" / "kernel_independent_path_search"),
    )
    args = parser.parse_args()

    dims = parse_int_grid(args.dims)
    if any(d not in {1, 2} for d in dims):
        raise ValueError("kernel_hyperparameters_search.py currently supports only d in {1,2}.")
    n_paths_grid = parse_int_grid(args.n_paths_grid)
    c_diff_grid = parse_float_grid(args.c_diff_grid)
    c_diff = _expect_single_choice(c_diff_grid, name="c_diff_grid")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.n_seeds < 1:
        raise ValueError("n_seeds must be positive.")
    if args.eval_chunk_size < 1:
        raise ValueError("eval_chunk_size must be positive.")
    if args.n_valid_paths < 1 or args.n_test_paths < 1:
        raise ValueError("n_valid_paths and n_test_paths must be positive.")
    if not 0.0 < args.stopping_valid_ratio < 1.0:
        raise ValueError("stopping_valid_ratio must be in (0, 1).")

    fieldnames = list(KERNEL_SEARCH_RESULT_FIELDNAMES)
    best_rows: dict[int, dict[int, dict[str, float | int | str]]] = {d: {} for d in dims}

    for d in dims:
        study_spec = DiffusionStudySpec(d=d, drift_mode=args.drift_mode)
        for n_train_paths in n_paths_grid:
            csv_dir = out_dir / f"csv_d_{d}" / f"N_{n_train_paths}"
            csv_path = csv_dir / "search_results.csv"
            seed_results_path = csv_dir / "seed_results.csv"
            required_fields = {
                "d": str(d),
                "n_train_paths": str(n_train_paths),
                "n_valid_paths": str(args.n_valid_paths),
                "n_test_paths": str(args.n_test_paths),
            }
            prepared_by_seed: dict[int, object] = {}

            def get_prepared(seed: int):
                prepared = prepared_by_seed.get(seed)
                if prepared is None:
                    prepared = prepare_kernel_search_data(
                        study_spec=study_spec,
                        n_train_paths=n_train_paths,
                        n_select_valid_paths=args.n_valid_paths,
                        n_test_paths=args.n_test_paths,
                        horizon=args.horizon,
                        n_steps=args.n_steps,
                        x0_dist=args.x0_dist,
                        x0_scale=args.x0_scale,
                        seed=seed,
                    )
                    prepared_by_seed[seed] = prepared
                return prepared

            row_fields = kernel_row_fields(c_diff=c_diff)
            config_key = _kernel_config_key(row_fields)
            allowed_keys = {config_key}
            completed_rows = _load_completed_rows(
                csv_path,
                expected_n_success=args.n_seeds,
                allowed_keys=allowed_keys,
                required_fields=required_fields,
            )
            seed_trace_state = _load_seed_trace_state(
                seed_results_path,
                config_key=config_key,
                required_fields=required_fields,
                expected_n_success=args.n_seeds,
            )
            completed_seed_offsets = set(int(value) for value in seed_trace_state["completed_seed_offsets"])

            best_row_for_pair = None if not completed_rows else next(iter(completed_rows.values()))

            progress_bar = None if tqdm is None else tqdm(
                total=args.n_seeds,
                initial=args.n_seeds if config_key in completed_rows else len(completed_seed_offsets),
                desc=f"kernel d={d}, N={n_train_paths}",
            )
            if config_key not in completed_rows:
                valid_true_values = list(seed_trace_state["valid_true_values"])
                valid_label_values = list(seed_trace_state["valid_label_values"])
                test_true_values = list(seed_trace_state["test_true_values"])
                test_label_values = list(seed_trace_state["test_label_values"])
                best_epochs = list(seed_trace_state["best_epochs"])
                for seed_offset in range(args.n_seeds):
                    if seed_offset in completed_seed_offsets:
                        continue
                    seed = make_experiment_seed(args.base_seed, d, n_train_paths, seed_offset)
                    prepared = get_prepared(seed)
                    valid_true_mse, valid_label_mse, test_true_mse, test_label_mse = evaluate_kernel_config(
                        prepared,
                        d=d,
                        c_diff=c_diff,
                        eval_chunk_size=args.eval_chunk_size,
                    )
                    seed_row = {
                        "d": d,
                        "n_train_paths": n_train_paths,
                        "n_valid_paths": args.n_valid_paths,
                        "n_test_paths": args.n_test_paths,
                        **row_fields,
                        "seed_offset": seed_offset,
                        "seed": seed,
                        "valid_true_mse": valid_true_mse,
                        "valid_label_mse": valid_label_mse,
                        "test_true_mse": test_true_mse,
                        "test_label_mse": test_label_mse,
                        "best_epoch": 0.0,
                    }
                    write_row(seed_results_path, list(KERNEL_SEED_RESULT_FIELDNAMES), seed_row)
                    valid_true_values.append(valid_true_mse)
                    valid_label_values.append(valid_label_mse)
                    test_true_values.append(test_true_mse)
                    test_label_values.append(test_label_mse)
                    best_epochs.append(0.0)
                    if progress_bar is not None:
                        progress_bar.update(1)

                if len(valid_true_values) != args.n_seeds:
                    raise ValueError(
                        f"Expected {args.n_seeds} kernel seed results for d={d}, N={n_train_paths}; found {len(valid_true_values)} after resume."
                    )

                row = {
                    "d": d,
                    "n_train_paths": n_train_paths,
                    "n_valid_paths": args.n_valid_paths,
                    "n_test_paths": args.n_test_paths,
                    **row_fields,
                    "n_success": len(valid_true_values),
                    "valid_true_mse_mean": mean(valid_true_values),
                    "test_true_mse_mean": mean(test_true_values),
                    "valid_label_mse_mean": mean(valid_label_values),
                    "test_label_mse_mean": mean(test_label_values),
                    "best_epoch_mean": mean(best_epochs),
                    "checkpoint_path": "",
                }
                write_row(csv_path, fieldnames, row)
                completed_rows[config_key] = {key: str(value) for key, value in row.items()}
                best_row_for_pair = row

            if progress_bar is not None:
                progress_bar.close()
            if best_row_for_pair is None:
                raise ValueError(f"No kernel configuration completed for d={d}, N={n_train_paths}.")
            best_rows[d][n_train_paths] = best_row_for_pair

    _write_best_rows_by_dimension(out_dir, best_rows)
    best_parameters_path = out_dir / "best_parameters.json"
    best_parameters_path.write_text(
        json.dumps(
            {
                "mode": "kernel_hyperparameters_search",
                "drift_mode": args.drift_mode,
                "simulation_protocol": {
                    "type": "independent_path_search_like_nn",
                    "n_paths_grid": n_paths_grid,
                    "n_selection_valid_paths": args.n_valid_paths,
                    "training_paths_used": "full simulated training sample",
                    "n_test_paths": args.n_test_paths,
                    "horizon": args.horizon,
                    "n_steps": args.n_steps,
                    "x0_dist": args.x0_dist,
                    "x0_scale": args.x0_scale,
                    "n_seeds": args.n_seeds,
                    "base_seed": args.base_seed,
                },
                "selection_metric": {
                    "mode": "theoretical_bandwidth_prescription",
                    "label": "h = c_diff * (log m / m)^(1/(d+4))",
                    "c_diff": float(c_diff),
                },
                "reported_metric": {"split": "test", "label": "test_true_mse"},
                "config_fields": KERNEL_CONFIG_FIELDNAMES,
                "best_parameters": {
                    str(d): {str(n_train_paths): row for n_train_paths, row in sorted(rows_by_n.items())}
                    for d, rows_by_n in sorted(best_rows.items())
                },
            },
            indent=2,
        )
    )
    print(f"Best parameters saved to: {best_parameters_path.resolve()}")


if __name__ == "__main__":
    main()
