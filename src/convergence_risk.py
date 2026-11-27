from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

if __package__ in {None, ""}:
    REPO_ROOT = Path(__file__).resolve().parents[1]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.dataset import build_increment_dataset, sample_initial_states, simulate_euler_paths
    from src.experiment import PreparedExperimentData
    from src.plotting import CORNELIAN_COLOR, DUSK_COLOR, FLAMINGO_COLOR, plot_risk_convergence
    from src.runtime import resolve_device
    from src.sde import DiffusionStudySpec
else:
    from .dataset import build_increment_dataset, sample_initial_states, simulate_euler_paths
    from .experiment import PreparedExperimentData
    from .plotting import CORNELIAN_COLOR, DUSK_COLOR, FLAMINGO_COLOR, plot_risk_convergence
    from .runtime import resolve_device
    from .sde import DiffusionStudySpec

Array = np.ndarray | torch.Tensor


OVERLAY_NN_COLOR = DUSK_COLOR
OVERLAY_RIDGE_COLOR = CORNELIAN_COLOR
OVERLAY_KERNEL_COLOR = FLAMINGO_COLOR

METHOD_SELECTION_FIELDS = {
    "nn": "valid_label_mse_mean",
    "ridge": "valid_true_mse_mean",
    "kernel": "valid_true_mse_mean",
}
METHOD_RESULT_DIRS = {
    "nn": "convergence_risk",
    "ridge": "convergence_ridge",
    "kernel": "convergence_kernel",
}
METHOD_FIGURE_STEMS = {
    "nn": "risk_convergence",
    "ridge": "ridge_convergence",
    "kernel": "kernel_convergence",
}
METHOD_MODE_NAMES = {
    "nn": "nn_convergence",
    "ridge": "ridge_convergence",
    "kernel": "kernel_convergence",
}
METHOD_CURVE_COLORS = {
    "nn": DUSK_COLOR,
    "ridge": CORNELIAN_COLOR,
    "kernel": FLAMINGO_COLOR,
}


def parse_int_grid(raw: str) -> list[int]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("Expected at least one integer value.")
    return values


def _simulate_increment_dataset(
    *,
    study_spec: DiffusionStudySpec,
    n_paths: int,
    horizon: float,
    n_steps: int,
    x0_dist: str,
    x0_scale: float,
    seed: int,
    data_device: str | torch.device | None = None,
) -> tuple[Array, Array, Array, Array, float]:
    resolved_device = None if data_device is None else resolve_device(str(data_device))
    x0 = sample_initial_states(
        n_paths=n_paths,
        d=study_spec.d,
        dist=x0_dist,
        scale=x0_scale,
        seed=seed,
        device=resolved_device,
    )
    paths, dt = simulate_euler_paths(
        b_func=study_spec.drift,
        sigma_func=study_spec.sigma,
        d=study_spec.d,
        x0=x0,
        horizon=horizon,
        n_steps=n_steps,
        n_paths=n_paths,
        seed=seed,
    )
    x_raw, label_raw = build_increment_dataset(paths, dt)
    true_raw = study_spec.diffusion_matrix(x_raw)
    return paths, x_raw, label_raw, true_raw, dt


def make_seed(base_seed: int, d: int, n_paths: int, repeat_index: int) -> int:
    return base_seed + 100_000 * repeat_index + 1_000 * d + n_paths


def prepare_convergence_data(
    *,
    study_spec: DiffusionStudySpec,
    n_train_paths: int,
    n_valid_paths: int,
    n_test_paths: int,
    horizon: float,
    n_steps: int,
    x0_dist: str,
    x0_scale: float,
    seed: int,
    data_device: str | torch.device | None = None,
) -> PreparedExperimentData:
    train_paths, x_train, label_train, true_train, train_dt = _simulate_increment_dataset(
        study_spec=study_spec,
        n_paths=n_train_paths,
        horizon=horizon,
        n_steps=n_steps,
        x0_dist=x0_dist,
        x0_scale=x0_scale,
        seed=seed,
        data_device=data_device,
    )
    _, x_valid, label_valid, true_valid, valid_dt = _simulate_increment_dataset(
        study_spec=study_spec,
        n_paths=n_valid_paths,
        horizon=horizon,
        n_steps=n_steps,
        x0_dist=x0_dist,
        x0_scale=x0_scale,
        seed=seed + 1,
        data_device=data_device,
    )
    _, x_test, label_test, true_test, test_dt = _simulate_increment_dataset(
        study_spec=study_spec,
        n_paths=n_test_paths,
        horizon=horizon,
        n_steps=n_steps,
        x0_dist=x0_dist,
        x0_scale=x0_scale,
        seed=seed + 2,
        data_device=data_device,
    )

    if not np.isclose(train_dt, valid_dt) or not np.isclose(train_dt, test_dt):
        raise ValueError("Inconsistent time steps across independent path sets.")

    return PreparedExperimentData(
        dt=train_dt,
        paths=train_paths,
        x_query_train=x_train,
        x_query_valid=x_valid,
        x_query_test=x_test,
        label_train=label_train,
        label_valid=label_valid,
        label_test=label_test,
        true_train=true_train,
        true_valid=true_valid,
        true_test=true_test,
    )


def two_sided_t_critical_95(df: int) -> float:
    if df < 1:
        raise ValueError("df must be positive")
    return T_CRITICAL_975.get(df, 1.96)


def summarize_risks(risks: list[float]) -> tuple[float, float, float, float]:
    risk_array = np.asarray(risks, dtype=np.float64)
    mean_risk = float(np.mean(risk_array))
    if risk_array.size == 1:
        return mean_risk, mean_risk, mean_risk, 0.0

    sample_std = float(np.std(risk_array, ddof=1))
    half_width = two_sided_t_critical_95(risk_array.size - 1) * sample_std / math.sqrt(risk_array.size)
    ci_lower = max(0.0, mean_risk - half_width)
    ci_upper = mean_risk + half_width
    return mean_risk, ci_lower, ci_upper, sample_std


def _rate_exponent(d: int, beta: float) -> float:
    _ = d, beta
    return 0.5


def _rate_label(exponent: float) -> str:
    if np.isclose(exponent, 2.0 / 3.0):
        exponent_str = "2/3"
    elif np.isclose(exponent, 1.0 / 2.0):
        exponent_str = "1/2"
    elif np.isclose(exponent, 1.0 / 3.0):
        exponent_str = "1/3"
    else:
        exponent_str = f"{exponent:.3f}"
    return rf"$C\,(\log N / N)^{{{exponent_str}}}$"


def _build_rate_reference(n_values: np.ndarray, mean_risks: np.ndarray, *, d: int, beta: float) -> dict[str, object]:
    exponent = _rate_exponent(d, beta)
    rate_shape = (np.log(n_values) / n_values) ** exponent
    constant = float(mean_risks[0] / rate_shape[0])
    return {
        "enabled": True,
        "mode": "rate_reference",
        "beta": float(beta),
        "dimension": int(d),
        "rate_exponent": float(exponent),
        "anchor": {
            "N0": float(n_values[0]),
            "mean_risk0": float(mean_risks[0]),
        },
        "constant": constant,
        "reference_values": (constant * rate_shape).tolist(),
        "label": _rate_label(exponent),
    }


def _resolve_output_paths(
    method: str,
    d: int,
    out_figure: str | None,
    out_summary: str | None,
) -> tuple[Path, Path, Path]:
    script_root = Path(__file__).resolve().parents[1]
    figure_stem = METHOD_FIGURE_STEMS[method]
    result_dir = METHOD_RESULT_DIRS[method]
    figure_path = script_root / "figures" / "cv_rate" / f"{figure_stem}_d{d}.png"
    summary_path = script_root / "results" / result_dir / f"d_{d}" / "summary.json"
    if out_figure is not None:
        figure_path = Path(out_figure)
    if out_summary is not None:
        summary_path = Path(out_summary)
    csv_path = summary_path.parent / "risk_curve.csv"
    return figure_path, summary_path, csv_path


def _resolve_overlay_output_paths(
    d: int,
    out_figure: str | None,
    out_summary: str | None,
) -> tuple[Path, Path]:
    script_root = Path(__file__).resolve().parents[1]
    if d == 1:
        figure_path = script_root / "figures" / "cv_rate" / "overlay_d1_nn_ridge_kernel.png"
        summary_path = script_root / "results" / "convergence_overlay" / "d_1_nn_ridge_kernel" / "summary.json"
    elif d == 2:
        figure_path = script_root / "figures" / "cv_rate" / "overlay_d2_nn_kernel.png"
        summary_path = script_root / "results" / "convergence_overlay" / "d_2_nn_kernel" / "summary.json"
    else:
        raise ValueError("The comparative overlay is currently implemented only for d=1 and d=2.")

    if out_figure is not None:
        figure_path = Path(out_figure)
    if out_summary is not None:
        summary_path = Path(out_summary)
    return figure_path, summary_path


def _resolve_overlay_curve_inputs(
    *,
    d: int,
    nn_summary_path: Path,
    kernel_summary_path: str | None,
    ridge_summary_path: str | None,
) -> tuple[list[Path], list[str], list[str]]:
    script_root = Path(__file__).resolve().parents[1]
    resolved_kernel_summary_path = (
        Path(kernel_summary_path)
        if kernel_summary_path is not None
        else script_root / "results" / "convergence_kernel" / f"d_{d}" / "summary.json"
    )

    summary_paths = [nn_summary_path]
    labels = ["NN"]
    colors = [OVERLAY_NN_COLOR]

    if d == 1:
        resolved_ridge_summary_path = (
            Path(ridge_summary_path)
            if ridge_summary_path is not None
            else script_root / "results" / "convergence_ridge" / "d_1" / "summary.json"
        )
        summary_paths.append(resolved_ridge_summary_path)
        labels.append("Ridge")
        colors.append(OVERLAY_RIDGE_COLOR)
    elif ridge_summary_path is not None:
        raise ValueError("--overlay_ridge_summary is only supported for d=1.")

    summary_paths.append(resolved_kernel_summary_path)
    labels.append("Kernel")
    colors.append(OVERLAY_KERNEL_COLOR)

    missing = [path.resolve() for path in summary_paths[1:] if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing baseline summary JSON(s) for the comparative overlay: "
            + ", ".join(str(path) for path in missing)
        )

    return summary_paths, labels, colors


def _write_overlay_outputs(
    *,
    d: int,
    nn_summary_path: Path,
    log_x: bool,
    log_y: bool,
    overlay_out_figure: str | None,
    overlay_out_summary: str | None,
    kernel_summary_path: str | None,
    ridge_summary_path: str | None,
) -> tuple[Path, Path]:
    summary_paths, labels, colors = _resolve_overlay_curve_inputs(
        d=d,
        nn_summary_path=nn_summary_path,
        kernel_summary_path=kernel_summary_path,
        ridge_summary_path=ridge_summary_path,
    )
    figure_path, summary_path = _resolve_overlay_output_paths(
        d,
        overlay_out_figure,
        overlay_out_summary,
    )

    if __package__ in {None, ""}:
        from src.plotting import load_curve_summaries, plot_overlay, write_overlay_summary
    else:
        from .plotting import load_curve_summaries, plot_overlay, write_overlay_summary

    curves, loaded_dimension, reference_payload = load_curve_summaries(
        summary_paths=summary_paths,
        labels=labels,
        colors=colors,
    )
    if loaded_dimension != d:
        raise ValueError(
            f"Overlay summaries must all have d={d}; received d={loaded_dimension}."
        )

    plotted_reference = plot_overlay(
        curves=curves,
        d=d,
        figure_path=figure_path,
        title=f"Risk convergence for d={d}",
        log_x=log_x,
        log_y=log_y,
        show_reference=False,
        reference_payload=reference_payload,
    )
    write_overlay_summary(
        curves=curves,
        d=d,
        figure_path=figure_path,
        summary_path=summary_path,
        title=f"Risk convergence for d={d}",
        log_x=log_x,
        log_y=log_y,
        reference_payload=plotted_reference,
    )
    return figure_path, summary_path


def _config_key(row: dict[str, str]) -> tuple[str, ...]:
    non_config_fields = {
        "d",
        "n_train_paths",
        "n_valid_paths",
        "n_test_paths",
        "n_success",
        "valid_true_mse_mean",
        "test_true_mse_mean",
        "valid_label_mse_mean",
        "test_label_mse_mean",
        "best_epoch_mean",
        "active_parameter_count",
        "total_parameter_count",
        "checkpoint_path",
        "seed_offset",
        "seed",
        "valid_true_mse",
        "valid_label_mse",
        "test_true_mse",
        "test_label_mse",
        "best_epoch",
    }
    return tuple(
        f"{key}={row.get(key, '')}"
        for key in sorted(key for key in row if key not in non_config_fields)
    )


def _config_field_values(row: dict[str, str]) -> dict[str, str]:
    non_config_fields = {
        "d",
        "n_train_paths",
        "n_valid_paths",
        "n_test_paths",
        "n_success",
        "valid_true_mse_mean",
        "test_true_mse_mean",
        "valid_label_mse_mean",
        "test_label_mse_mean",
        "best_epoch_mean",
        "active_parameter_count",
        "total_parameter_count",
        "checkpoint_path",
        "seed_offset",
        "seed",
        "valid_true_mse",
        "valid_label_mse",
        "test_true_mse",
        "test_label_mse",
        "best_epoch",
    }
    return {key: value for key, value in row.items() if key not in non_config_fields}


def _load_search_metadata(search_dir: Path) -> dict[str, object]:
    metadata_path = search_dir / "best_parameters.json"
    if not metadata_path.exists():
        return {}
    try:
        payload = json.loads(metadata_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _matches_required_fields(row: dict[str, str], required_fields: dict[str, str]) -> bool:
    return all(row.get(key) == value for key, value in required_fields.items())


def _seed_row_identifier(row: dict[str, str], fallback_index: int) -> int:
    for key in ("seed_offset", "seed"):
        raw_value = row.get(key)
        if raw_value in {None, ""}:
            continue
        try:
            return int(float(raw_value))
        except ValueError:
            continue
    return fallback_index


def _load_search_rows_by_config(
    csv_path: Path,
    *,
    required_fields: dict[str, str],
) -> dict[tuple[str, ...], dict[str, str]]:
    rows_by_config: dict[tuple[str, ...], dict[str, str]] = {}
    if not csv_path.exists():
        return rows_by_config

    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not _matches_required_fields(row, required_fields):
                continue
            rows_by_config[_config_key(row)] = dict(row)
    return rows_by_config


def _load_seed_rows_by_config(
    seed_results_path: Path,
    *,
    required_fields: dict[str, str],
) -> dict[tuple[str, ...], list[dict[str, str]]]:
    grouped_rows: dict[tuple[str, ...], dict[int, dict[str, str]]] = {}
    if not seed_results_path.exists():
        return {}

    with seed_results_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row_index, row in enumerate(reader):
            try:
                float(row["valid_true_mse"])
            except (KeyError, TypeError, ValueError):
                continue
            if not _matches_required_fields(row, required_fields):
                continue

            config_rows = grouped_rows.setdefault(_config_key(row), {})
            config_rows[_seed_row_identifier(row, row_index)] = dict(row)

    return {
        config_key: [rows_by_seed[seed_key] for seed_key in sorted(rows_by_seed)]
        for config_key, rows_by_seed in grouped_rows.items()
        if rows_by_seed
    }


def _summarize_seed_config_rows(
    rows: list[dict[str, str]],
    *,
    checkpoint_path: str,
) -> dict[str, str]:
    exemplar = rows[0]
    config_fields = _config_field_values(exemplar)
    valid_true_values = [float(row["valid_true_mse"]) for row in rows if row.get("valid_true_mse") not in {None, ""}]
    valid_label_values = [float(row["valid_label_mse"]) for row in rows if row.get("valid_label_mse") not in {None, ""}]
    test_true_values = [float(row["test_true_mse"]) for row in rows if row.get("test_true_mse") not in {None, ""}]
    test_label_values = [float(row["test_label_mse"]) for row in rows if row.get("test_label_mse") not in {None, ""}]
    best_epoch_values = [float(row["best_epoch"]) for row in rows if row.get("best_epoch") not in {None, ""}]

    return {
        "d": exemplar.get("d", ""),
        "n_train_paths": exemplar.get("n_train_paths", ""),
        "n_valid_paths": exemplar.get("n_valid_paths", ""),
        "n_test_paths": exemplar.get("n_test_paths", ""),
        **config_fields,
        "active_parameter_count": exemplar.get("active_parameter_count", ""),
        "total_parameter_count": exemplar.get("total_parameter_count", ""),
        "n_success": str(len(valid_true_values)),
        "valid_true_mse_mean": str(float(np.mean(np.asarray(valid_true_values, dtype=np.float64)))),
        "test_true_mse_mean": ""
        if not test_true_values
        else str(float(np.mean(np.asarray(test_true_values, dtype=np.float64)))),
        "valid_label_mse_mean": ""
        if not valid_label_values
        else str(float(np.mean(np.asarray(valid_label_values, dtype=np.float64)))),
        "test_label_mse_mean": ""
        if not test_label_values
        else str(float(np.mean(np.asarray(test_label_values, dtype=np.float64)))),
        "best_epoch_mean": ""
        if not best_epoch_values
        else str(float(np.mean(np.asarray(best_epoch_values, dtype=np.float64)))),
        "checkpoint_path": checkpoint_path,
    }


def _load_best_hyperparameters(
    search_dir: Path,
    *,
    method: str,
    d: int,
    n_paths_grid: list[int],
    n_valid_paths: int,
    n_test_paths: int,
) -> dict[str, dict[str, str]]:
    best_rows: dict[str, dict[str, str]] = {}
    selection_field = METHOD_SELECTION_FIELDS[method]
    for n_train_paths in n_paths_grid:
        required_fields = {
            "d": str(d),
            "n_train_paths": str(n_train_paths),
            "n_valid_paths": str(n_valid_paths),
            "n_test_paths": str(n_test_paths),
        }
        search_results_path = search_dir / f"csv_d_{d}" / f"N_{n_train_paths}" / "search_results.csv"
        seed_results_path = search_dir / f"csv_d_{d}" / f"N_{n_train_paths}" / "seed_results.csv"
        search_rows_by_config = _load_search_rows_by_config(search_results_path, required_fields=required_fields)
        seed_rows_by_config = _load_seed_rows_by_config(seed_results_path, required_fields=required_fields)

        if seed_rows_by_config:
            candidate_rows = [
                _summarize_seed_config_rows(
                    rows,
                    checkpoint_path=search_rows_by_config.get(config_key, {}).get("checkpoint_path", ""),
                )
                for config_key, rows in seed_rows_by_config.items()
            ]
            max_success = max(int(float(row["n_success"])) for row in candidate_rows)
            best_rows[str(n_train_paths)] = min(
                (row for row in candidate_rows if int(float(row["n_success"])) == max_success),
                key=lambda row: float(row.get(selection_field) or row["valid_true_mse_mean"]),
            )
            continue

        matching_rows = [row for row in search_rows_by_config.values() if row.get("n_success")]
        if not matching_rows:
            continue

        max_success = max(int(float(row["n_success"])) for row in matching_rows)
        best_rows[str(n_train_paths)] = min(
            (row for row in matching_rows if int(float(row["n_success"])) == max_success),
            key=lambda row: float(row.get(selection_field) or row["valid_true_mse_mean"]),
        )
    return best_rows


def _write_risk_curve_csv(rows: list[dict[str, object]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["N", "mean_risk", "ci_lower", "ci_upper", "sample_std", "n_repeats"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "N": row["N"],
                    "mean_risk": row["mean_risk"],
                    "ci_lower": row["ci_lower"],
                    "ci_upper": row["ci_upper"],
                    "sample_std": row["sample_std"],
                    "n_repeats": row["n_repeats"],
                }
            )


def _load_seed_curve_rows(
    *,
    d: int,
    best_rows: dict[str, dict[str, str]],
    search_dir: Path,
    n_paths_grid: list[int],
    n_steps: int,
    metric_split: str,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []

    for n_train_paths in n_paths_grid:
        best_row = best_rows.get(str(n_train_paths))
        if best_row is None:
            continue

        seed_results_path = search_dir / f"csv_d_{d}" / f"N_{n_train_paths}" / "seed_results.csv"
        if not seed_results_path.exists():
            continue

        target_fields = {
            **_config_field_values(best_row),
            "d": best_row["d"],
            "n_train_paths": best_row["n_train_paths"],
            "n_valid_paths": best_row["n_valid_paths"],
            "n_test_paths": best_row["n_test_paths"],
        }

        matching_seed_rows: dict[int, dict[str, str]] = {}

        with seed_results_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            for row_index, row in enumerate(reader):
                if any(row.get(key) != value for key, value in target_fields.items()):
                    continue
                valid_true_mse = row.get("valid_true_mse")
                if valid_true_mse is None or valid_true_mse == "":
                    continue
                matching_seed_rows[_seed_row_identifier(row, row_index)] = dict(row)

        if not matching_seed_rows:
            continue

        ordered_rows = [matching_seed_rows[seed_key] for seed_key in sorted(matching_seed_rows)]
        has_test_metrics = all(row.get("test_true_mse") not in {None, ""} for row in ordered_rows)
        if metric_split == "test":
            if not has_test_metrics:
                raise ValueError(
                    f"Requested test metrics for method rows at d={d}, N={n_train_paths}, "
                    "but test_true_mse is unavailable."
                )
            resolved_metric_split = "test"
        elif metric_split == "validation":
            resolved_metric_split = "validation"
        else:
            resolved_metric_split = "test" if has_test_metrics else "validation"
        metric_field = "test_true_mse" if resolved_metric_split == "test" else "valid_true_mse"
        risks = [float(row[metric_field]) for row in ordered_rows]
        seeds = [int(float(row.get("seed", seed_key))) for seed_key, row in zip(sorted(matching_seed_rows), ordered_rows)]
        best_epochs = [float(row.get("best_epoch", "nan")) for row in ordered_rows]

        mean_risk, ci_lower, ci_upper, sample_std = summarize_risks(risks)
        n_steps_int = int(n_steps)
        n_train_paths_int = int(best_row["n_train_paths"])
        n_valid_paths_int = int(best_row["n_valid_paths"])
        n_test_paths_int = int(best_row["n_test_paths"])
        train_queries = n_train_paths_int * n_steps_int
        valid_queries = n_valid_paths_int * n_steps_int
        test_queries = n_test_paths_int * n_steps_int

        results.append(
            {
                "N": int(n_train_paths),
                "mean_risk": mean_risk,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "sample_std": sample_std,
                "n_repeats": len(risks),
                "seeds": seeds,
                "risks": risks,
                "metric_split": resolved_metric_split,
                "mean_best_epoch": float(np.mean(np.asarray(best_epochs, dtype=np.float64))),
                "train_queries": train_queries,
                "valid_queries": valid_queries,
                "test_queries": test_queries,
                "best_hyperparameters": best_row,
            }
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate convergence risk from hyperparameter-search outputs.")
    parser.add_argument("--method", type=str, default="nn", choices=["nn", "ridge", "kernel"])
    parser.add_argument("--d", type=int, required=True)
    parser.add_argument("--search_dir", type=str, required=True)
    parser.add_argument("--n_paths_grid", type=str, default="100,200,500,1000,2000,5000")
    parser.add_argument("--n_valid_paths", type=int, default=1000)
    parser.add_argument("--n_test_paths", type=int, default=1000)
    parser.add_argument(
        "--metric_split",
        type=str,
        default="auto",
        choices=["validation", "test", "auto"],
        help="Choose the true-MSE split used for the plotted convergence curve.",
    )
    parser.add_argument("--base_seed", type=int, default=1)
    parser.add_argument("--drift_mode", type=str, default="one_minus_x", choices=["one_minus_x", "zero", "constant_one"])
    parser.add_argument("--show_theoretical_rate", action="store_true")
    parser.add_argument("--rate_beta", type=float, default=1.0)
    parser.add_argument("--log_x", action="store_true")
    parser.add_argument("--log_y", action="store_true")
    parser.add_argument("--out_figure", type=str, default=None)
    parser.add_argument("--out_summary", type=str, default=None)
    parser.add_argument(
        "--plot_overlay",
        action="store_true",
        help="Also plot the protocol-matched overlay: d=1 -> NN/Ridge/Kernel, d=2 -> NN/Kernel.",
    )
    parser.add_argument("--overlay_nw_summary", type=str, default=None)
    parser.add_argument("--overlay_kernel_summary", type=str, default=None)
    parser.add_argument("--overlay_ridge_summary", type=str, default=None)
    parser.add_argument("--overlay_out_figure", type=str, default=None)
    parser.add_argument("--overlay_out_summary", type=str, default=None)
    args = parser.parse_args()

    n_paths_grid = parse_int_grid(args.n_paths_grid)
    search_dir = Path(args.search_dir)
    figure_path, summary_path, csv_path = _resolve_output_paths(args.method, args.d, args.out_figure, args.out_summary)
    search_metadata = _load_search_metadata(search_dir)
    simulation_protocol = search_metadata.get("simulation_protocol") if isinstance(search_metadata.get("simulation_protocol"), dict) else {}
    n_steps = int(simulation_protocol.get("n_steps", 100))
    metadata_drift_mode = search_metadata.get("drift_mode")
    drift_mode = str(metadata_drift_mode) if isinstance(metadata_drift_mode, str) else args.drift_mode
    selection_field = METHOD_SELECTION_FIELDS[args.method]

    if args.plot_overlay and args.method != "nn":
        raise ValueError("--plot_overlay must currently be launched from --method nn, which anchors the comparative summary set.")

    best_rows = _load_best_hyperparameters(
        search_dir,
        method=args.method,
        d=args.d,
        n_paths_grid=n_paths_grid,
        n_valid_paths=args.n_valid_paths,
        n_test_paths=args.n_test_paths,
    )
    if not best_rows:
        raise FileNotFoundError(
            f"No completed search_results.csv entries found for d={args.d} in {search_dir.resolve()}."
        )

    rows = _load_seed_curve_rows(
        d=args.d,
        best_rows=best_rows,
        search_dir=search_dir,
        n_paths_grid=n_paths_grid,
        n_steps=n_steps,
        metric_split=args.metric_split,
    )
    if not rows:
        raise ValueError(f"No convergence-risk rows were produced for d={args.d}.")
    resolved_metric_splits = {str(row.get("metric_split", "validation")) for row in rows}
    if len(resolved_metric_splits) != 1:
        raise ValueError(
            "Convergence rows resolved to mixed metric splits. "
            "Pass --metric_split validation or --metric_split test explicitly."
        )

    n_values = np.asarray([int(row["N"]) for row in rows], dtype=np.float64)
    mean_risks = np.asarray([float(row["mean_risk"]) for row in rows], dtype=np.float64)
    ci_lower = np.asarray([float(row["ci_lower"]) for row in rows], dtype=np.float64)
    ci_upper = np.asarray([float(row["ci_upper"]) for row in rows], dtype=np.float64)
    metric_split = str(rows[0].get("metric_split", "validation"))
    metric_label = "test_true_mse" if metric_split == "test" else "valid_true_mse"
    y_label = "Independent test true MSE" if metric_split == "test" else "Validation true MSE"

    theoretical_reference = {"enabled": False}
    reference_values = None
    reference_label = None
    if args.show_theoretical_rate:
        theoretical_reference = _build_rate_reference(n_values, mean_risks, d=args.d, beta=args.rate_beta)
        reference_values = np.asarray(theoretical_reference["reference_values"], dtype=np.float64)
        reference_label = str(theoretical_reference["label"])

    plot_risk_convergence(
        n_values,
        mean_risks,
        ci_lower,
        ci_upper,
        figure_path,
        d=args.d,
        log_x=args.log_x,
        log_y=args.log_y,
        curve_color=METHOD_CURVE_COLORS[args.method],
        reference_values=reference_values,
        reference_label=reference_label,
        y_label=y_label,
    )
    _write_risk_curve_csv(rows, csv_path)

    summary_payload = {
        "method": args.method,
        "mode": METHOD_MODE_NAMES[args.method],
        "dimension": int(args.d),
        "drift_mode": drift_mode,
        "metric": {
            "split": metric_split,
            "target": "true",
            "name": "mse",
            "label": metric_label,
        },
        "confidence_interval": {
            "level": 0.95,
            "method": "two-sided Student-t interval over repeated seeds",
            "lower_bound_clipped_at_zero": True,
        },
        "best_hyperparameters_by_n": best_rows,
        "simulation_template": {
            "n_paths_grid": n_paths_grid,
            "n_repeats": "from_seed_results_csv",
            "base_seed": int(simulation_protocol.get("base_seed", args.base_seed)),
            "horizon": float(simulation_protocol.get("horizon", 1.0)),
            "n_steps": n_steps,
            "x0_dist": simulation_protocol.get("x0_dist", "gaussian"),
            "x0_scale": float(simulation_protocol.get("x0_scale", 1.0)),
            "train_paths_protocol": "use all simulated training paths without query cap",
            "valid_paths": int(args.n_valid_paths),
            "test_paths": int(args.n_test_paths),
        },
        "data_source": {
            "mode": "csv_only",
            "search_dir": str(search_dir.resolve()),
            "best_hyperparameters_source": f"seed_results.csv aggregated by config using {selection_field}; search_results.csv only used as checkpoint metadata fallback",
            "metric_source": f"seed_results.csv / {metric_label}",
            "retraining_performed": False,
        },
        "plot_options": {
            "log_x": bool(args.log_x),
            "log_y": bool(args.log_y),
        },
        "theoretical_reference": theoretical_reference,
        "figure_path": str(figure_path.resolve()),
        "csv_path": str(csv_path.resolve()),
        "results": rows,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary_payload, indent=2))

    overlay_paths: tuple[Path, Path] | None = None
    if args.plot_overlay:
        overlay_paths = _write_overlay_outputs(
            d=args.d,
            nn_summary_path=summary_path,
            log_x=args.log_x,
            log_y=args.log_y,
            overlay_out_figure=args.overlay_out_figure,
            overlay_out_summary=args.overlay_out_summary,
            kernel_summary_path=args.overlay_kernel_summary or args.overlay_nw_summary,
            ridge_summary_path=args.overlay_ridge_summary,
        )

    print(f"Saved figure to: {figure_path.resolve()}")
    print(f"Saved summary to: {summary_path.resolve()}")
    if overlay_paths is not None:
        overlay_figure_path, overlay_summary_path = overlay_paths
        print(f"Saved overlay figure to: {overlay_figure_path.resolve()}")
        print(f"Saved overlay summary to: {overlay_summary_path.resolve()}")


__all__ = [
    "make_seed",
    "prepare_convergence_data",
    "summarize_risks",
]


if __name__ == "__main__":
    main()
