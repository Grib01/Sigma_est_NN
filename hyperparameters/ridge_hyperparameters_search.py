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
from src.ridge import AdaptiveSplineRidgeConfig, fit_adaptive_spline_ridge_1d
from src.sde import DiffusionStudySpec


@dataclass(frozen=True)
class RidgePreparedData:
    x_train: object
    label_train: object
    x_select_valid: object
    label_select_valid: object
    true_select_valid: object
    x_test: object
    label_test: object
    true_test: object


@dataclass(frozen=True)
class IntervalRadiusSpec:
    rule: str
    value: float | None = None


RIDGE_CONFIG_FIELDNAMES = [
    "interval_radius",
    "interval_radius_rule",
    "degree",
    "k_values",
    "penalty_kappa",
    "selection_variant",
]

RIDGE_SEARCH_RESULT_FIELDNAMES = [
    "d",
    "n_train_paths",
    "n_valid_paths",
    "n_test_paths",
    *RIDGE_CONFIG_FIELDNAMES,
    "n_success",
    "valid_true_mse_mean",
    "test_true_mse_mean",
    "valid_label_mse_mean",
    "test_label_mse_mean",
    "best_epoch_mean",
    "checkpoint_path",
]

RIDGE_SEED_RESULT_FIELDNAMES = [
    "d",
    "n_train_paths",
    "n_valid_paths",
    "n_test_paths",
    *RIDGE_CONFIG_FIELDNAMES,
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


def _ridge_config_key(row: dict[str, float | int | str] | dict[str, str]) -> tuple[str, str, str, str, str, str]:
    return (
        _normalize_float(row["interval_radius"]),
        str(row.get("interval_radius_rule", "fixed")),
        str(int(float(row["degree"]))),
        str(row["k_values"]),
        _normalize_float(row["penalty_kappa"]),
        str(row["selection_variant"]),
    )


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
    allowed_keys: set[tuple[str, str, str, str, str, str]],
    required_fields: dict[str, str],
) -> dict[tuple[str, str, str, str, str, str], dict[str, str]]:
    if not csv_path.exists():
        return {}

    completed_rows: dict[tuple[str, str, str, str, str, str], dict[str, str]] = {}
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                key = _ridge_config_key(row)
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
                writer = csv.DictWriter(handle, fieldnames=RIDGE_SEARCH_RESULT_FIELDNAMES)
                writer.writeheader()
                for n_train_paths in sorted(rows_by_n):
                    writer.writerow(rows_by_n[n_train_paths])


def parse_k_values_grid(raw: str) -> list[tuple[int, ...]]:
    grids: list[tuple[int, ...]] = []
    for chunk in raw.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        values = tuple(int(part.strip()) for part in chunk.split(",") if part.strip())
        if not values:
            continue
        grids.append(values)
    if not grids:
        raise ValueError("k_values_grid must contain at least one configuration.")
    return grids


def parse_interval_radius_grid(raw: str) -> list[IntervalRadiusSpec]:
    values: list[IntervalRadiusSpec] = []
    for chunk in raw.split(","):
        token = chunk.strip()
        if not token:
            continue
        if token in {"log_n_paths", "log_n_queries"}:
            values.append(IntervalRadiusSpec(rule=token))
            continue
        if token.startswith("fixed:"):
            token = token.split(":", 1)[1].strip()
        values.append(IntervalRadiusSpec(rule="fixed", value=float(token)))
    if not values:
        raise ValueError("interval_radius_grid must contain at least one radius specification.")
    return values


def resolve_interval_radius(
    spec: IntervalRadiusSpec,
    *,
    n_train_paths: int,
    n_steps: int,
) -> tuple[str, float]:
    if spec.rule == "fixed":
        if spec.value is None:
            raise ValueError("A fixed interval radius specification requires a value.")
        radius = float(spec.value)
    elif spec.rule == "log_n_paths":
        radius = float(max(np.log(max(int(n_train_paths), 2)), 1.0))
    elif spec.rule == "log_n_queries":
        radius = float(max(np.log(max(int(n_train_paths) * int(n_steps), 2)), 1.0))
    else:
        raise ValueError(f"Unknown interval radius rule: {spec.rule}")

    if radius <= 0.0:
        raise ValueError("Resolved interval radius must be positive.")
    return spec.rule, radius


def parse_selection_variant_grid(raw: str) -> list[str]:
    values = [part.strip() for part in raw.split(",") if part.strip()]
    allowed = {"repeated_compact", "single_path_compact", "repeated_noncompact"}
    if not values:
        raise ValueError("selection_variant_grid must contain at least one value.")
    if any(value not in allowed for value in values):
        raise ValueError(f"selection_variant_grid must be a subset of {sorted(allowed)}.")
    return values


def serialize_k_values(k_values: tuple[int, ...]) -> str:
    return "-".join(str(value) for value in k_values)


def ridge_row_fields(
    *,
    interval_radius: float,
    interval_radius_rule: str,
    degree: int,
    k_values: tuple[int, ...],
    penalty_kappa: float,
    selection_variant: str,
) -> dict[str, float | int | str]:
    return {
        "interval_radius": float(interval_radius),
        "interval_radius_rule": interval_radius_rule,
        "degree": int(degree),
        "k_values": serialize_k_values(k_values),
        "penalty_kappa": float(penalty_kappa),
        "selection_variant": selection_variant,
    }


def prepare_ridge_search_data(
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
) -> RidgePreparedData:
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

    return RidgePreparedData(
        x_train=x_train,
        label_train=label_train,
        x_select_valid=x_select_valid,
        label_select_valid=label_select_valid,
        true_select_valid=true_select_valid,
        x_test=x_test,
        label_test=label_test,
        true_test=true_test,
    )


def evaluate_ridge_config(
    prepared_data,
    *,
    n_train_paths: int,
    n_steps: int,
    ridge_config: AdaptiveSplineRidgeConfig,
) -> tuple[float, float, float, float]:
    x_train = prepared_data.x_train
    label_train = prepared_data.label_train
    x_valid = prepared_data.x_select_valid
    label_valid = prepared_data.label_select_valid
    true_valid = prepared_data.true_select_valid
    x_test = prepared_data.x_test
    label_test = prepared_data.label_test
    true_test = prepared_data.true_test

    fitted = fit_adaptive_spline_ridge_1d(
        x_train[:, 0],
        label_train[:, 0, 0],
        n_paths=n_train_paths,
        n_steps=n_steps,
        config=ridge_config,
    )

    pred_valid = fitted.predict(x_valid[:, 0])[:, None, None]
    pred_test = fitted.predict(x_test[:, 0])[:, None, None]
    valid_true_mse = float(compute_metrics(pred_valid, true_valid)["mse"])
    valid_label_mse = float(compute_metrics(pred_valid, label_valid)["mse"])
    test_true_mse = float(compute_metrics(pred_test, true_test)["mse"])
    test_label_mse = float(compute_metrics(pred_test, label_test)["mse"])
    return valid_true_mse, valid_label_mse, test_true_mse, test_label_mse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paper-aligned ridge baseline runner with fixed outer settings, internal penalized candidate selection, independent test evaluation, and CSV outputs compatible with convergence_risk.py."
    )
    parser.add_argument("--dims", type=str, default="1")
    parser.add_argument("--n_paths_grid", type=str, default="100,200,500,1000,2000,5000")
    parser.add_argument("--drift_mode", type=str, default="one_minus_x", choices=["one_minus_x", "zero", "constant_one"])
    parser.add_argument(
        "--interval_radius_grid",
        type=str,
        default="3.0",
        help="Comma-separated radius specs. Each value may be a float, fixed:<float>, log_n_paths, or log_n_queries.",
    )
    parser.add_argument("--degree_grid", type=str, default="3")
    parser.add_argument("--k_values_grid", type=str, default="1,2,4,8,16,32")
    parser.add_argument("--penalty_kappa_grid", type=str, default="4.0")
    parser.add_argument(
        "--selection_variant_grid",
        type=str,
        default="repeated_compact",
    )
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
        default=str(Path(__file__).resolve().parent / "results" / "ridge_independent_path_search"),
    )
    args = parser.parse_args()

    dims = parse_int_grid(args.dims)
    if dims != [1]:
        raise ValueError("ridge_hyperparameters_search.py currently supports only d=1.")
    n_paths_grid = parse_int_grid(args.n_paths_grid)
    interval_radius_grid = parse_interval_radius_grid(args.interval_radius_grid)
    degree_grid = parse_int_grid(args.degree_grid)
    k_values_grid = parse_k_values_grid(args.k_values_grid)
    penalty_kappa_grid = parse_float_grid(args.penalty_kappa_grid)
    selection_variant_grid = parse_selection_variant_grid(args.selection_variant_grid)
    interval_radius_spec = _expect_single_choice(interval_radius_grid, name="interval_radius_grid")
    degree = _expect_single_choice(degree_grid, name="degree_grid")
    k_values = _expect_single_choice(k_values_grid, name="k_values_grid")
    penalty_kappa = _expect_single_choice(penalty_kappa_grid, name="penalty_kappa_grid")
    selection_variant = _expect_single_choice(selection_variant_grid, name="selection_variant_grid")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.n_seeds < 1:
        raise ValueError("n_seeds must be positive.")
    if args.n_valid_paths < 1 or args.n_test_paths < 1:
        raise ValueError("n_valid_paths and n_test_paths must be positive.")
    if not 0.0 < args.stopping_valid_ratio < 1.0:
        raise ValueError("stopping_valid_ratio must be in (0, 1).")

    fieldnames = list(RIDGE_SEARCH_RESULT_FIELDNAMES)
    best_rows: dict[int, dict[int, dict[str, float | int | str]]] = {1: {}}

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
                    prepared = prepare_ridge_search_data(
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

            interval_radius_rule, interval_radius = resolve_interval_radius(
                interval_radius_spec,
                n_train_paths=n_train_paths,
                n_steps=args.n_steps,
            )
            row_fields = ridge_row_fields(
                interval_radius=interval_radius,
                interval_radius_rule=interval_radius_rule,
                degree=degree,
                k_values=k_values,
                penalty_kappa=penalty_kappa,
                selection_variant=selection_variant,
            )
            config_key = _ridge_config_key(row_fields)
            allowed_keys = {config_key}
            completed_rows = _load_completed_rows(
                csv_path,
                expected_n_success=args.n_seeds,
                allowed_keys=allowed_keys,
                required_fields=required_fields,
            )

            best_row_for_pair = None if not completed_rows else next(iter(completed_rows.values()))

            progress_bar = None if tqdm is None else tqdm(
                total=1,
                initial=len(completed_rows),
                desc=f"ridge d={d}, N={n_train_paths}",
            )
            if config_key not in completed_rows:
                ridge_config = AdaptiveSplineRidgeConfig(
                    interval_radius=interval_radius,
                    degree=degree,
                    k_values=k_values,
                    penalty_kappa=penalty_kappa,
                    selection_variant=selection_variant,
                )
                ridge_config.validate()

                valid_true_values: list[float] = []
                valid_label_values: list[float] = []
                test_true_values: list[float] = []
                test_label_values: list[float] = []
                for seed_offset in range(args.n_seeds):
                    seed = make_experiment_seed(args.base_seed, d, n_train_paths, seed_offset)
                    prepared = get_prepared(seed)
                    valid_true_mse, valid_label_mse, test_true_mse, test_label_mse = evaluate_ridge_config(
                        prepared,
                        n_train_paths=n_train_paths,
                        n_steps=args.n_steps,
                        ridge_config=ridge_config,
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
                    write_row(seed_results_path, list(RIDGE_SEED_RESULT_FIELDNAMES), seed_row)
                    valid_true_values.append(valid_true_mse)
                    valid_label_values.append(valid_label_mse)
                    test_true_values.append(test_true_mse)
                    test_label_values.append(test_label_mse)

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
                    "best_epoch_mean": 0.0,
                    "checkpoint_path": "",
                }
                write_row(csv_path, fieldnames, row)
                completed_rows[config_key] = {key: str(value) for key, value in row.items()}
                best_row_for_pair = row
                if progress_bar is not None:
                    progress_bar.update(1)

            if progress_bar is not None:
                progress_bar.close()
            if best_row_for_pair is None:
                raise ValueError(f"No ridge configuration completed for d={d}, N={n_train_paths}.")
            best_rows[d][n_train_paths] = best_row_for_pair

    _write_best_rows_by_dimension(out_dir, best_rows)
    best_parameters_path = out_dir / "best_parameters.json"
    best_parameters_path.write_text(
        json.dumps(
            {
                "mode": "ridge_hyperparameters_search",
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
                    "mode": "paper_penalized_internal_criterion",
                    "label": "contrast_plus_penalty",
                    "candidate_family": "k_values",
                },
                "reported_metric": {"split": "test", "label": "test_true_mse"},
                "config_fields": RIDGE_CONFIG_FIELDNAMES,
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
