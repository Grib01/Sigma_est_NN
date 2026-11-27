from __future__ import annotations

import argparse
import csv
import json
import shutil
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

Array = np.ndarray

warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SAPPHIRE_COLOR = "#5BA3E0"
DUSK_COLOR = "#AFC6E9"
FLAMINGO_COLOR = "#F26D85"
CORNELIAN_COLOR = "#C44536"
REFERENCE_COLOR = "#7C7F8A"
REFERENCE_BAND_COLOR = "#D9DEE8"

TRUE_COLOR = SAPPHIRE_COLOR
CYAN_BLUE = DUSK_COLOR
ACCENT_COLOR = CORNELIAN_COLOR
DRIFT_BLUE = FLAMINGO_COLOR
DRIFT_BAND = REFERENCE_BAND_COLOR
DRIFT_RED = REFERENCE_COLOR

CONVERGENCE_FIGSIZE = (5.15, 5.15)
OVERLAY_CONVERGENCE_FIGSIZE = (8.2, 6.8)
CONVERGENCE_X_TICKS = np.asarray([100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0], dtype=np.float64)
CONVERGENCE_X_LIMITS_LINEAR = (0.0, 5200.0)
CONVERGENCE_X_LIMITS_LOG = (85.0, 6500.0)
CONVERGENCE_Y_LIMITS_LINEAR = (0.0, 0.75)
CONVERGENCE_Y_LIMITS_LOG = (1.0e-3, 0.75)
PREDICTION_1D_FIGSIZE = (5.8, 5.5)
PREDICTION_1D_X_LIMITS = (-3.0, 3.0)
PREDICTION_1D_LINEWIDTH = 2.2
PREDICTION_2D_TICK_LABELSIZE = 22
PREDICTION_2D_LEGEND_FONTSIZE = 30
METHOD_LINESTYLES = {
    "nn": "--",
    "ridge": "-.",
    "kernel": ":",
    "generic": "--",
}
METHOD_MARKERS = {
    "nn": "o",
    "ridge": "^",
    "kernel": "s",
    "generic": "D",
}


def _uses_default_convergence_grid(n_array: Array) -> bool:
    return np.all(np.isin(np.asarray(n_array, dtype=np.float64), CONVERGENCE_X_TICKS))


def resolve_convergence_x_ticks(n_array: Array) -> Array:
    if _uses_default_convergence_grid(n_array):
        return CONVERGENCE_X_TICKS
    return np.unique(np.asarray(n_array, dtype=np.float64))


def _format_compact_count_tick(value: float) -> str:
    value_int = int(round(float(value)))
    if value_int >= 1000 and value_int % 1000 == 0:
        return f"{value_int // 1000}k"
    return str(value_int)


def resolve_convergence_x_limits(n_array: Array, *, log_x: bool) -> tuple[float, float]:
    n_array = np.asarray(n_array, dtype=np.float64)
    if _uses_default_convergence_grid(n_array):
        return CONVERGENCE_X_LIMITS_LOG if log_x else CONVERGENCE_X_LIMITS_LINEAR
    if n_array.size == 1:
        center = float(n_array[0])
        return (0.8 * center, 1.2 * center) if log_x else (0.0, 1.1 * center)
    if log_x:
        left_ratio = n_array[1] / n_array[0]
        right_ratio = n_array[-1] / n_array[-2]
        return (float(n_array[0] / np.sqrt(left_ratio)), float(n_array[-1] * np.sqrt(right_ratio)))
    span = float(n_array[-1] - n_array[0])
    margin = 0.05 * span if span > 0.0 else 1.0
    return (float(n_array[0] - margin), float(n_array[-1] + margin))


def resolve_convergence_y_limits(*, log_y: bool) -> tuple[float, float]:
    return CONVERGENCE_Y_LIMITS_LOG if log_y else CONVERGENCE_Y_LIMITS_LINEAR


def _resolve_prediction_method_key(label: str | None) -> str:
    if not label:
        return "generic"
    lowered = label.lower()
    if "nn" in lowered or "neural" in lowered:
        return "nn"
    if "ridge" in lowered:
        return "ridge"
    if "kernel" in lowered or "nw" in lowered:
        return "kernel"
    return "generic"


def _prediction_vertical_offset(method_key: str) -> float:
    _ = method_key
    return 0.0


def _prediction_curve_style(method_key: str) -> dict[str, object]:
    return {
        "linestyle": METHOD_LINESTYLES.get(method_key, METHOD_LINESTYLES["generic"]),
        "linewidth": PREDICTION_1D_LINEWIDTH,
        "alpha": 0.96,
        "zorder": 4,
        "marker": METHOD_MARKERS.get(method_key, METHOD_MARKERS["generic"]),
        "markersize": 4.6,
        "markevery": 40,
        "markerfacecolor": "white",
        "markeredgewidth": 1.1,
        "solid_capstyle": "round",
        "dash_capstyle": "round",
    }


def _style_prediction_axis_1d(ax, *, n_series: int) -> None:
    ax.margins(x=0.01)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper left",
        ncol=2 if n_series >= 4 else max(1, min(n_series, 2)),
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        edgecolor="#E5EAF3",
        borderpad=0.35,
        columnspacing=1.1,
        handlelength=2.4,
    )


def _style_prediction_axis_2d(
    ax,
    *,
    tick_labelsize: float = PREDICTION_2D_TICK_LABELSIZE,
    show_tick_labels: bool = True,
) -> None:
    ax.grid(False)
    ax.tick_params(axis="both", which="major", labelsize=tick_labelsize, pad=2)
    ax.tick_params(axis="z", which="major", labelsize=tick_labelsize, pad=2)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor((1.0, 1.0, 1.0, 0.0))
        axis.line.set_color("black")
        axis._axinfo["grid"]["linewidth"] = 0.0
        axis._axinfo["grid"]["color"] = (1.0, 1.0, 1.0, 0.0)
        if not show_tick_labels:
            for label in axis.get_ticklabels():
                label.set_visible(False)
            axis.offsetText.set_visible(False)


def _add_prediction_legend_2d(
    fig,
    legend_entries: list[tuple[str, str]],
    *,
    fontsize: float | None = None,
) -> None:
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=color, edgecolor="none", label=label) for label, color in legend_entries]
    legend_kwargs = {}
    if fontsize is not None:
        legend_kwargs["fontsize"] = fontsize
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=max(1, len(handles)),
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        edgecolor="#E5EAF3",
        borderpad=0.35,
        columnspacing=1.1,
        handlelength=1.6,
        bbox_to_anchor=(0.5, 0.985),
        **legend_kwargs,
    )


def ensure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.titleweight": "bold",
            "axes.labelsize": 16,
            "axes.labelweight": "medium",
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "legend.frameon": False,
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.alpha": 0.18,
            "grid.linestyle": "-",
            "lines.linewidth": 2.0,
        }
    )
    return plt


def save_figure(fig, save_path: Path) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)
        fig.savefig(save_path)
        if save_path.suffix.lower() != ".pdf":
            fig.savefig(save_path.with_suffix(".pdf"))


_save_figure = save_figure


def plot_prediction_1d(
    grid: Array,
    true_vals: Array,
    pred_vals: Array,
    save_path: Path,
    *,
    pred_color: str = CYAN_BLUE,
    pred_label: str = r"Predicted $\hat a_{11}(x)$",
    y_limits: tuple[float, float] | None = None,
    y_ticks: Array | None = None,
) -> None:
    plt = ensure_matplotlib()
    fig, ax = plt.subplots(1, 1, figsize=PREDICTION_1D_FIGSIZE, constrained_layout=True)
    ax.set_xlim(*PREDICTION_1D_X_LIMITS)

    method_key = _resolve_prediction_method_key(pred_label)
    pred_offset = _prediction_vertical_offset(method_key)

    ax.plot(
        grid[:, 0],
        true_vals[:, 0, 0],
        color=TRUE_COLOR,
        label="True $a_{11}(x)$",
        linewidth=PREDICTION_1D_LINEWIDTH,
        zorder=4,
        solid_capstyle="round",
    )
    ax.plot(
        grid[:, 0],
        pred_vals[:, 0, 0] + pred_offset,
        color=pred_color,
        label=pred_label,
        **_prediction_curve_style(method_key),
    )
    if y_limits is not None:
        ax.set_ylim(float(y_limits[0]), float(y_limits[1]) + pred_offset)
    if y_ticks is not None:
        ax.set_yticks(np.asarray(y_ticks, dtype=np.float64))
    _style_prediction_axis_1d(ax, n_series=2)

    _save_figure(fig, save_path)
    plt.close(fig)


def plot_prediction_2d(
    xx: Array,
    yy: Array,
    true_tensor: Array,
    pred_tensor: Array,
    save_path: Path,
    *,
    pred_color: str = CYAN_BLUE,
    pred_label: str = "Predicted",
) -> None:
    plt = ensure_matplotlib()

    fig = plt.figure(figsize=(14, 11), constrained_layout=True)
    entries = [(0, 0), (0, 1), (1, 0), (1, 1)]
    _add_prediction_legend_2d(fig, [("True", TRUE_COLOR), (pred_label, pred_color)])

    for col, (i, j) in enumerate(entries):
        true_surface = true_tensor[:, :, i, j]
        pred_surface = pred_tensor[:, :, i, j]

        ax = fig.add_subplot(2, 2, col + 1, projection="3d")
        ax.plot_surface(
            xx,
            yy,
            true_surface,
            color=TRUE_COLOR,
            alpha=0.96,
            linewidth=0,
            antialiased=True,
        )
        ax.plot_surface(
            xx,
            yy,
            pred_surface + 4.0,
            color=pred_color,
            alpha=0.72,
            linewidth=0,
            antialiased=True,
        )
        ax.view_init(elev=28, azim=-45)
        ax.grid(False)

    _save_figure(fig, save_path)
    plt.close(fig)


def plot_prediction_1d_multi(
    grid: Array,
    true_vals: Array,
    pred_vals_by_method: Mapping[str, Array],
    save_path: Path,
    *,
    method_colors: Mapping[str, str],
    method_labels: Mapping[str, str],
    y_limits: tuple[float, float] | None = None,
    y_ticks: Array | None = None,
) -> None:
    if not pred_vals_by_method:
        raise ValueError("pred_vals_by_method must contain at least one method.")

    plt = ensure_matplotlib()
    fig, ax = plt.subplots(1, 1, figsize=PREDICTION_1D_FIGSIZE, constrained_layout=True)
    ax.set_xlim(*PREDICTION_1D_X_LIMITS)

    ax.plot(
        grid[:, 0],
        true_vals[:, 0, 0],
        color=TRUE_COLOR,
        label="True $a_{11}(x)$",
        linewidth=PREDICTION_1D_LINEWIDTH,
        zorder=4,
        solid_capstyle="round",
    )
    max_offset = 0.0
    for method_name, pred_vals in pred_vals_by_method.items():
        method_key = _resolve_prediction_method_key(method_name)
        pred_offset = _prediction_vertical_offset(method_key)
        max_offset = max(max_offset, pred_offset)
        ax.plot(
            grid[:, 0],
            pred_vals[:, 0, 0] + pred_offset,
            color=method_colors[method_name],
            label=method_labels[method_name],
            **_prediction_curve_style(method_key),
        )

    if y_limits is not None:
        ax.set_ylim(float(y_limits[0]), float(y_limits[1]) + max_offset)
    if y_ticks is not None:
        ax.set_yticks(np.asarray(y_ticks, dtype=np.float64))
    _style_prediction_axis_1d(ax, n_series=len(pred_vals_by_method) + 1)

    _save_figure(fig, save_path)
    plt.close(fig)


def plot_prediction_2d_multi(
    xx: Array,
    yy: Array,
    true_tensor: Array,
    pred_tensors_by_method: Mapping[str, Array],
    save_path: Path,
    *,
    method_colors: Mapping[str, str],
    method_labels: Mapping[str, str],
    vertical_gap: float = 4.0,
) -> None:
    if not pred_tensors_by_method:
        raise ValueError("pred_tensors_by_method must contain at least one method.")

    plt = ensure_matplotlib()
    entries = [(0, 0)]
    method_names = list(pred_tensors_by_method)
    fig = plt.figure(figsize=(6.8 * len(method_names), 6.2), constrained_layout=True)
    n_columns = len(method_names)
    _add_prediction_legend_2d(
        fig,
        [("True", TRUE_COLOR)] + [(method_labels[method_name], method_colors[method_name]) for method_name in method_names],
        fontsize=PREDICTION_2D_LEGEND_FONTSIZE,
    )

    for method_index, method_name in enumerate(method_names):
        pred_tensor = pred_tensors_by_method[method_name]
        for entry_index, (i, j) in enumerate(entries):
            row_index = entry_index
            col_index = method_index
            axis_index = row_index * n_columns + col_index + 1
            ax = fig.add_subplot(len(entries), n_columns, axis_index, projection="3d")

            true_surface = true_tensor[:, :, i, j]
            pred_surface = pred_tensor[:, :, i, j]
            ax.plot_surface(
                xx,
                yy,
                true_surface,
                color=TRUE_COLOR,
                alpha=0.96,
                linewidth=0,
                antialiased=True,
            )
            ax.plot_surface(
                xx,
                yy,
                pred_surface + vertical_gap,
                color=method_colors[method_name],
                alpha=0.72,
                linewidth=0,
                antialiased=True,
            )
            ax.view_init(elev=28, azim=-45)
            _style_prediction_axis_2d(ax, show_tick_labels=False)

    _save_figure(fig, save_path)
    plt.close(fig)


def plot_hyperparameter_summary(best_rows: dict[int, dict[str, float | int | str]], save_path: Path) -> None:
    if not best_rows:
        return

    plt = ensure_matplotlib()
    dims = sorted(best_rows)
    valid = [float(best_rows[d]["valid_true_mse_mean"]) for d in dims]
    test_values: list[float] = []
    has_test_metrics = True
    for d in dims:
        raw_value = best_rows[d].get("test_true_mse_mean", "")
        try:
            test_values.append(float(raw_value))
        except (TypeError, ValueError):
            has_test_metrics = False
            break

    x = np.arange(len(dims))
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    if has_test_metrics:
        width = 0.36
        ax.bar(x - width / 2, valid, width=width, color=CYAN_BLUE, label="Validation true MSE")
        ax.bar(x + width / 2, test_values, width=width, color=ACCENT_COLOR, label="Test true MSE")
        ax.set_title("Best hyperparameter performance by dimension")
    else:
        width = 0.55
        ax.bar(x, valid, width=width, color=CYAN_BLUE, label="Validation true MSE")
        ax.set_title("Best validation performance by dimension")
    ax.set_xticks(x)
    ax.set_xticklabels([f"d={d}" for d in dims])
    ax.set_ylabel("MSE")
    ax.legend()

    _save_figure(fig, save_path)
    plt.close(fig)


def plot_risk_convergence(
    n_values: Array,
    mean_risks: Array,
    ci_lower: Array,
    ci_upper: Array,
    save_path: Path,
    *,
    d: int,
    log_x: bool = False,
    log_y: bool = False,
    y_limits: tuple[float, float] | None = None,
    curve_color: str = CYAN_BLUE,
    reference_values: Array | None = None,
    reference_label: str | None = None,
    y_label: str = "Validation true MSE",
) -> None:
    plt = ensure_matplotlib()
    from matplotlib.ticker import NullLocator

    n_array = np.asarray(n_values, dtype=np.float64)
    mean_array = np.asarray(mean_risks, dtype=np.float64)
    lower_array = np.asarray(ci_lower, dtype=np.float64)
    upper_array = np.asarray(ci_upper, dtype=np.float64)
    resolved_y_limits = y_limits if y_limits is not None else resolve_convergence_y_limits(log_y=log_y)
    if y_limits is None:
        finite_upper_values = upper_array[np.isfinite(upper_array)]
        if finite_upper_values.size > 0:
            finite_upper = float(np.max(finite_upper_values))
            if finite_upper >= float(resolved_y_limits[1]):
                if log_y:
                    candidate = 10.0 ** np.floor(np.log10(max(finite_upper, np.finfo(np.float64).tiny)))
                    for multiplier in (1.0, 2.0, 5.0, 10.0):
                        upper_limit = candidate * multiplier
                        if upper_limit > finite_upper:
                            break
                else:
                    upper_limit = 1.1 * finite_upper
                resolved_y_limits = (float(resolved_y_limits[0]), float(upper_limit))
    plot_lower_array = lower_array.copy()

    if log_y:
        positive_floor = np.finfo(np.float64).tiny
        positive_floor = max(positive_floor, float(resolved_y_limits[0]))
        plot_lower_array = np.maximum(plot_lower_array, positive_floor)

    fig, ax = plt.subplots(figsize=CONVERGENCE_FIGSIZE, constrained_layout=True)
    ax.plot(
        n_array,
        mean_array,
        color=curve_color,
        marker="o",
        markersize=5.0,
        label="Mean estimation risk",
        zorder=3,
    )
    ax.fill_between(
        n_array,
        plot_lower_array,
        upper_array,
        color=curve_color,
        alpha=0.18,
        label="95% CI",
        zorder=2,
    )
    if reference_values is not None:
        reference_array = np.asarray(reference_values, dtype=np.float64)
        if reference_array.shape != mean_array.shape:
            raise ValueError("reference_values must have the same shape as mean_risks.")
        ax.plot(
            n_array,
            reference_array,
            color=REFERENCE_COLOR,
            linewidth=1.0,
            label="Theoretical reference" if reference_label is None else reference_label,
            zorder=1,
        )

    ax.set_xlim(*resolve_convergence_x_limits(n_array, log_x=log_x))

    if log_x:
        ax.set_xscale("log")
        x_ticks = resolve_convergence_x_ticks(n_array)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(value)) for value in x_ticks])
        ax.xaxis.set_minor_locator(NullLocator())
    else:
        ax.set_xticks(resolve_convergence_x_ticks(n_array))
    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(*resolved_y_limits)
    ax.set_xlabel("$N$")
    ax.set_ylabel(y_label)
    ax.legend()

    _save_figure(fig, save_path)
    plt.close(fig)


CONVERGENCE_METHOD_STYLES: dict[str, tuple[str, object, str]] = {
    "paper": (SAPPHIRE_COLOR, "-", "o"),
    "identity": (CORNELIAN_COLOR, "--", "s"),
    "qv_average": ("#43936C", "-.", "^"),
    "nn": (DUSK_COLOR, "--", "o"),
    "ridge": ("#8E5EA2", (0, (5, 2, 1, 2)), "D"),
    "kernel": (FLAMINGO_COLOR, ":", "s"),
}


def _curve_style(method: str) -> tuple[str, object, str]:
    return CONVERGENCE_METHOD_STYLES.get(method, (REFERENCE_COLOR, "-", "o"))


REFERENCE_RATE_LABELS = {
    "log_over_sqrt_n": r"$C\log(N)/\sqrt{N}$",
    "sqrt_log_over_n": r"$C(\log(N)/N)^{1/2}$",
}


def _reference_rate_curve(
    n_values: Array,
    first_values: Sequence[float],
    *,
    mode: str,
) -> Array:
    n_array = np.asarray(n_values, dtype=np.float64)
    if mode == "log_over_sqrt_n":
        rate_shape = np.log(n_array) / np.sqrt(n_array)
    elif mode == "sqrt_log_over_n":
        rate_shape = np.sqrt(np.log(n_array) / n_array)
    else:
        raise ValueError(f"Unknown reference rate mode: {mode}")
    scale = float(np.median(np.asarray(first_values, dtype=np.float64)))
    scale /= float(rate_shape[0])
    return scale * rate_shape


def _reference_rate_label(mode: str, requested_label: str | None) -> str:
    return REFERENCE_RATE_LABELS.get(mode, mode) if requested_label is None else requested_label


def plot_convergence_points(
    curves: Mapping[str, Sequence[Mapping[str, object]]],
    save_path: Path,
    *,
    d: int,
    value_key: str,
    y_label: str | None,
    ci_lower_key: str | None = None,
    ci_upper_key: str | None = None,
    title: str | None = None,
    reference_label: str | None = None,
    reference_rate: str = "log_over_sqrt_n",
    show_reference: bool = True,
    show_axis_labels: bool = True,
    show_partial_markers: bool = True,
    figsize: tuple[float, float] = CONVERGENCE_FIGSIZE,
    tick_labelsize: float | None = None,
    legend_fontsize: float = 10,
    title_fontsize: float | None = None,
    axis_linewidth: float = 1.2,
    tick_length: float = 6.0,
    curve_linewidth: float | None = None,
    marker_size: float | None = None,
    show_grid: bool = False,
) -> None:
    plt = ensure_matplotlib()
    from matplotlib.ticker import NullLocator

    all_points = [point for points in curves.values() for point in points]
    if not all_points:
        raise ValueError("At least one convergence point is required.")

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    for method, points in sorted(curves.items()):
        if not points:
            continue
        color, linestyle, marker = _curve_style(method)
        ns = np.asarray([float(point["n"]) for point in points], dtype=np.float64)
        values = np.asarray([float(point[value_key]) for point in points], dtype=np.float64)
        label = str(points[0].get("label", method))
        ax.plot(
            ns,
            values,
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=curve_linewidth,
            label=label,
            markersize=marker_size if marker_size is not None else 5.3,
            markerfacecolor="white",
            markeredgewidth=max(1.2, axis_linewidth),
        )
        if ci_lower_key is not None and ci_upper_key is not None:
            ci_lower = np.asarray([float(point[ci_lower_key]) for point in points], dtype=np.float64)
            ci_upper = np.asarray([float(point[ci_upper_key]) for point in points], dtype=np.float64)
            positive_floor = np.finfo(np.float64).tiny
            ax.fill_between(
                ns,
                np.maximum(ci_lower, positive_floor),
                ci_upper,
                color=color,
                alpha=0.16,
                linewidth=0.0,
                zorder=1,
            )
        if show_partial_markers:
            partial = [point for point in points if bool(point.get("partial", False))]
            if partial:
                ax.scatter(
                    [float(point["n"]) for point in partial],
                    [float(point[value_key]) for point in partial],
                    color=color,
                    marker="o",
                    s=28,
                    zorder=6,
                )

    ref_n = np.asarray(sorted({float(point["n"]) for point in all_points}), dtype=np.float64)
    if show_reference:
        first_values = [float(point[value_key]) for point in all_points if float(point["n"]) == ref_n[0]]
        ax.plot(
            ref_n,
            _reference_rate_curve(ref_n, first_values, mode=reference_rate),
            color=REFERENCE_COLOR,
            linestyle=":",
            linewidth=2.1,
            label=_reference_rate_label(reference_rate, reference_label),
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*resolve_convergence_x_limits(ref_n, log_x=True))
    if show_grid:
        ax.set_axisbelow(True)
        ax.grid(True, which="major", color=REFERENCE_BAND_COLOR, linewidth=1.35, alpha=0.85)
    if show_axis_labels:
        ax.set_xlabel("Training paths $N$")
        if y_label is not None:
            ax.set_ylabel(y_label)
    ax.set_title(f"Dimension $d={d}$" if title is None else title, fontsize=title_fontsize)
    ax.set_xticks(resolve_convergence_x_ticks(ref_n))
    ax.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    if tick_labelsize is not None:
        ax.tick_params(axis="both", which="major", labelsize=tick_labelsize, length=tick_length, width=axis_linewidth)
    for spine in ax.spines.values():
        spine.set_linewidth(axis_linewidth)
    ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="#E5EAF3", fontsize=legend_fontsize)

    save_figure(fig, save_path)
    plt.close(fig)


def plot_convergence_grid(
    data_by_dimension: Mapping[int, Mapping[str, Sequence[Mapping[str, object]]]],
    save_path: Path,
    *,
    value_key: str,
    y_label: str | None,
    ci_lower_key: str | None = None,
    ci_upper_key: str | None = None,
    reference_label: str | None = None,
    reference_rate: str = "log_over_sqrt_n",
    show_reference: bool = True,
    show_axis_labels: bool = True,
    figsize_per_axis: tuple[float, float] = CONVERGENCE_FIGSIZE,
    tick_labelsize: float | None = None,
    legend_fontsize: float = 8,
    title_fontsize: float | None = None,
    axis_linewidth: float = 1.2,
    tick_length: float = 6.0,
    curve_linewidth: float | None = None,
    marker_size: float | None = None,
    show_grid: bool = False,
    legend_dimension: int | None = None,
) -> None:
    plt = ensure_matplotlib()
    from matplotlib.ticker import NullLocator

    if not data_by_dimension:
        raise ValueError("At least one dimension is required.")

    dimensions = sorted(data_by_dimension)
    legend_axis = None
    if len(dimensions) == 3:
        fig = plt.figure(
            figsize=(figsize_per_axis[0] * 2.2, figsize_per_axis[1] * 2.55),
            constrained_layout=True,
        )
        grid = fig.add_gridspec(4, 4, height_ratios=[1.0, 0.16, 1.0, 0.32])
        plot_axes = [
            fig.add_subplot(grid[0, 0:2]),
            fig.add_subplot(grid[0, 2:4]),
            fig.add_subplot(grid[2, 1:3]),
        ]
        if legend_dimension in dimensions:
            legend_axis = fig.add_subplot(grid[3, :])
            legend_axis.axis("off")
        unused_axes = []
    else:
        n_rows = int(np.ceil(len(dimensions) / 2.0))
        n_cols = 2 if len(dimensions) > 1 else 1
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(figsize_per_axis[0] * n_cols, figsize_per_axis[1] * n_rows),
            constrained_layout=True,
            squeeze=False,
        )
        plot_axes = list(axes.flat[: len(dimensions)])
        unused_axes = list(axes.flat[len(dimensions) :])
    legend_handles_by_label: dict[str, object] = {}

    for ax, d in zip(plot_axes, dimensions):
        curves = data_by_dimension[d]
        all_points = [point for points in curves.values() for point in points]
        if not all_points:
            continue
        for method, points in sorted(curves.items()):
            if not points:
                continue
            color, linestyle, marker = _curve_style(method)
            line = ax.plot(
                [float(point["n"]) for point in points],
                [float(point[value_key]) for point in points],
                color=color,
                linestyle=linestyle,
                marker=marker,
                linewidth=curve_linewidth,
                label=str(points[0].get("label", method)),
                markersize=marker_size if marker_size is not None else 4.5,
                markerfacecolor="white",
                markeredgewidth=max(1.0, axis_linewidth),
            )[0]
            label = str(points[0].get("label", method))
            legend_handles_by_label.setdefault(label, line)
            if ci_lower_key is not None and ci_upper_key is not None:
                ns = np.asarray([float(point["n"]) for point in points], dtype=np.float64)
                ci_lower = np.asarray([float(point[ci_lower_key]) for point in points], dtype=np.float64)
                ci_upper = np.asarray([float(point[ci_upper_key]) for point in points], dtype=np.float64)
                ax.fill_between(
                    ns,
                    np.maximum(ci_lower, np.finfo(np.float64).tiny),
                    ci_upper,
                    color=color,
                    alpha=0.16,
                    linewidth=0.0,
                    zorder=1,
                )
        ref_n = np.asarray(sorted({float(point["n"]) for point in all_points}), dtype=np.float64)
        if show_reference:
            first_values = [float(point[value_key]) for point in all_points if float(point["n"]) == ref_n[0]]
            reference_line = ax.plot(
                ref_n,
                _reference_rate_curve(ref_n, first_values, mode=reference_rate),
                color=REFERENCE_COLOR,
                linestyle=":",
                label=_reference_rate_label(reference_rate, reference_label),
            )[0]
            legend_handles_by_label.setdefault(_reference_rate_label(reference_rate, reference_label), reference_line)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*resolve_convergence_x_limits(ref_n, log_x=True))
        if show_grid:
            ax.set_axisbelow(True)
            ax.grid(True, which="major", color=REFERENCE_BAND_COLOR, linewidth=1.35, alpha=0.85)
        x_ticks = resolve_convergence_x_ticks(ref_n)
        ax.set_xticks(x_ticks)
        if tick_labelsize is not None and tick_labelsize >= 40:
            ax.set_xticklabels([_format_compact_count_tick(tick) for tick in x_ticks])
        else:
            ax.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_title(f"Dimension $d={d}$", fontsize=title_fontsize)
        if show_axis_labels:
            ax.set_xlabel("Training paths $N$")
            if y_label is not None:
                ax.set_ylabel(y_label)
        if tick_labelsize is not None:
            ax.tick_params(axis="both", which="major", labelsize=tick_labelsize, length=tick_length, width=axis_linewidth)
        for spine in ax.spines.values():
            spine.set_linewidth(axis_linewidth)
        if legend_dimension is None or d == legend_dimension:
            if legend_dimension is None:
                ax.legend(fontsize=legend_fontsize, loc="best")
            elif legend_axis is not None:
                legend_axis.legend(
                    list(legend_handles_by_label.values()),
                    list(legend_handles_by_label),
                    fontsize=legend_fontsize,
                    loc="center",
                    ncol=2,
                )
            else:
                ax.legend(
                    list(legend_handles_by_label.values()),
                    list(legend_handles_by_label),
                    fontsize=legend_fontsize,
                    loc="best",
                )

    for ax in unused_axes:
        ax.set_visible(False)

    save_figure(fig, save_path)
    plt.close(fig)


def plot_rate_reference_comparison(
    n_values: Array,
    series_values: Array,
    save_path: Path,
    *,
    series_label: str,
    reference_label: str,
    rate_exponent: float,
    ci_lower: Array | None = None,
    ci_upper: Array | None = None,
    y_limits: tuple[float, float] | None = None,
) -> tuple[float, Array]:
    plt = ensure_matplotlib()
    from matplotlib.ticker import NullLocator

    n_array = np.asarray(n_values, dtype=np.float64)
    series_array = np.asarray(series_values, dtype=np.float64)
    if n_array.ndim != 1 or series_array.ndim != 1 or n_array.size != series_array.size:
        raise ValueError("n_values and series_values must be one-dimensional arrays of the same length.")
    if n_array.size == 0:
        raise ValueError("At least one point is required to build the rate reference plot.")

    rate_array = (np.log(n_array) / n_array) ** rate_exponent
    reference_constant = float(series_array[0] / rate_array[0])
    reference_array = reference_constant * rate_array

    plot_lower_array = None
    plot_upper_array = None
    if ci_lower is not None and ci_upper is not None:
        plot_lower_array = np.asarray(ci_lower, dtype=np.float64)
        plot_upper_array = np.asarray(ci_upper, dtype=np.float64)
        if plot_lower_array.shape != series_array.shape or plot_upper_array.shape != series_array.shape:
            raise ValueError("Confidence interval arrays must have the same shape as series_values.")
        positive_floor = np.finfo(np.float64).tiny
        if y_limits is not None:
            positive_floor = max(positive_floor, float(y_limits[0]))
        plot_lower_array = np.maximum(plot_lower_array, positive_floor)

    fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    ax.plot(
        n_array,
        series_array,
        color=DRIFT_BLUE,
        marker="o",
        markersize=4.5,
        label=series_label,
        zorder=3,
    )
    if plot_lower_array is not None and plot_upper_array is not None:
        ax.fill_between(
            n_array,
            plot_lower_array,
            plot_upper_array,
            color=DRIFT_BAND,
            alpha=0.45,
            label="95% CI",
            zorder=2,
        )
    ax.plot(
        n_array,
        reference_array,
        color=DRIFT_RED,
        linewidth=1.0,
        label=reference_label,
        zorder=1,
    )

    if n_array.size >= 2:
        left_ratio = n_array[1] / n_array[0]
        right_ratio = n_array[-1] / n_array[-2]
        ax.set_xlim(n_array[0] / np.sqrt(left_ratio), n_array[-1] * np.sqrt(right_ratio))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n_array)
    ax.set_xticklabels([str(int(value)) for value in n_array])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    ax.set_xlabel("N")
    ax.set_ylabel("Validation true MSE")
    ax.legend()

    _save_figure(fig, save_path)
    plt.close(fig)
    return reference_constant, reference_array


# Consolidated plotting command-line entry points
from src.kernel import estimate_nw_direct, mpra_global_bandwidth

NN_SEARCH_SELECTION_FIELD = "valid_label_mse_mean"
NN_SEED_SELECTION_FIELD = "valid_label_mse"
CANONICAL_METHOD_ORDER = ("nn", "ridge", "kernel")
METHOD_LABELS = {
    "nn": "NN",
    "ridge": "Ridge",
    "kernel": "Kernel",
}
METHOD_COLORS = {
    "nn": DUSK_COLOR,
    "ridge": CORNELIAN_COLOR,
    "kernel": FLAMINGO_COLOR,
}
SEARCH_SELECTION_FIELDS = {
    "nn": NN_SEARCH_SELECTION_FIELD,
    "ridge": "valid_true_mse_mean",
    "kernel": "valid_true_mse_mean",
}
SEED_SELECTION_FIELDS = {
    "nn": NN_SEED_SELECTION_FIELD,
    "ridge": "valid_true_mse",
    "kernel": "valid_true_mse",
}
CONFIG_FIELDS = {
    "nn": ("hidden_dims", "activation", "weight_sparsity", "lr", "weight_decay", "batch_size", "zeta", "eps"),
    "ridge": (
        "interval_radius",
        "interval_radius_rule",
        "degree",
        "k_values",
        "penalty_kappa",
        "selection_variant",
    ),
    "kernel": ("kernel", "c_diff"),
}


@dataclass(frozen=True)
class SearchProtocol:
    drift_mode: str = "one_minus_x"
    horizon: float = 1.0
    n_steps: int = 100
    x0_dist: str = "gaussian"
    x0_scale: float = 1.0


@dataclass(frozen=True)
class NumpyDiffusionStudySpec:
    d: int
    drift_mode: str = "one_minus_x"
    alpha0: float = 1.0
    alpha: float = 3.0
    beta: float = 2.0
    nu: float = 1.0

    def diffusion_matrix(self, x: np.ndarray) -> np.ndarray:
        x_batch = np.asarray(x, dtype=np.float64)
        if x_batch.ndim == 1:
            x_batch = x_batch.reshape(1, self.d)
        summed_state = np.sum(x_batch, axis=1)
        profile_arg = self.nu * summed_state
        oscillatory = 2.0 * profile_arg * np.exp(-(profile_arg**2)) - 8.0 * profile_arg * np.exp(
            -2.0 * (profile_arg**2)
        )
        h = 0.5 * (1.0 + np.tanh(profile_arg + oscillatory))
        identity = np.eye(self.d, dtype=np.float64)
        ones = np.ones((self.d, self.d), dtype=np.float64)
        return (
            (self.alpha0 + (self.alpha - self.beta) * h)[:, None, None] * identity[None, :, :]
            + (self.beta * h)[:, None, None] * ones[None, :, :]
        )


@dataclass(frozen=True)
class MethodSelection:
    method: str
    search_dir: Path
    config_row: dict[str, str]
    seed_row: dict[str, str]
    protocol: SearchProtocol


def normalize_float(value: float | str) -> str:
    return format(float(value), ".12g")


def normalize_hidden_dims(value: str) -> str:
    return ",".join(part.strip() for part in str(value).split(",") if part.strip())


def normalize_activation_value(value: str) -> str:
    normalized = str(value).strip().lower()
    if normalized not in {"tanh", "relu"}:
        raise ValueError(f"Unsupported activation: {value}")
    return normalized


def parse_sparsity_value(value: float | str) -> float:
    token = str(value).strip()
    if token.endswith("%"):
        parsed = float(token[:-1].strip()) / 100.0
    else:
        parsed = float(token)
        if parsed > 1.0:
            parsed /= 100.0
    if parsed < 0.0 or parsed >= 1.0:
        raise ValueError(f"weight_sparsity must be in [0, 1), got {value!r}.")
    return parsed


def normalize_sparsity(value: float | str) -> str:
    return normalize_float(parse_sparsity_value(value))


def parse_methods(raw: str, *, d: int) -> list[str]:
    requested = []
    seen: set[str] = set()
    for token in raw.split(","):
        method = token.strip().lower()
        if not method:
            continue
        if method not in METHOD_LABELS:
            raise ValueError(f"Unknown method: {method}")
        if method not in seen:
            requested.append(method)
            seen.add(method)
    if not requested:
        raise ValueError("methods must contain at least one method.")

    methods = [method for method in CANONICAL_METHOD_ORDER if method in seen]
    allowed_combinations = {
        1: {("nn",), ("nn", "ridge"), ("nn", "ridge", "kernel")},
        2: {("nn", "kernel")},
    }
    if tuple(methods) not in allowed_combinations.get(d, set()):
        raise ValueError(f"Unsupported method combination for d={d}: {','.join(methods)}")
    return methods


def search_csv_path(search_dir: Path, *, d: int, n_train_paths: int) -> Path:
    return search_dir / f"csv_d_{d}" / f"N_{n_train_paths}" / "search_results.csv"


def seed_csv_path(search_dir: Path, *, d: int, n_train_paths: int) -> Path:
    return search_dir / f"csv_d_{d}" / f"N_{n_train_paths}" / "seed_results.csv"


def read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV file: {csv_path}")
    with csv_path.open(newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def method_config_key(method: str, row: dict[str, str]) -> tuple[str, ...]:
    if method == "nn":
        return (
            normalize_hidden_dims(row["hidden_dims"]),
            normalize_activation_value(row.get("activation") or "tanh"),
            normalize_sparsity(row.get("weight_sparsity") or 0.0),
            normalize_float(row["lr"]),
            normalize_float(row["weight_decay"]),
            str(int(float(row["batch_size"]))),
            normalize_float(row["zeta"]),
            normalize_float(row["eps"]),
        )
    if method == "ridge":
        return (
            normalize_float(row["interval_radius"]),
            str(row.get("interval_radius_rule", "fixed")),
            str(int(float(row["degree"]))),
            str(row["k_values"]),
            normalize_float(row["penalty_kappa"]),
            str(row["selection_variant"]),
        )
    if method == "kernel":
        return (str(row["kernel"]), normalize_float(row["c_diff"]))
    raise ValueError(f"Unsupported method: {method}")


def resolve_search_dir(method: str, *, d: int, n_train_paths: int, requested_dir: str | None) -> Path:
    if requested_dir is not None:
        candidate_dirs = [Path(requested_dir)]
    elif method == "nn":
        candidate_dirs = [
            REPO_ROOT / "hyper_results" / f"d{d}" / "paper",
            REPO_ROOT / "hyper_results" / "NN",
            REPO_ROOT / "hyper_results",
        ]
    elif method == "ridge":
        candidate_dirs = [
            REPO_ROOT / "hyper_results" / "Ridge",
            REPO_ROOT / "hyper_results" / "ridge_independent_path_search",
            REPO_ROOT / "hyper_results" / "ridge_d1",
        ]
    elif method == "kernel":
        candidate_dirs = [
            REPO_ROOT / "hyper_results" / "Kernel",
            REPO_ROOT / "hyper_results" / "kernel_independent_path_search",
            REPO_ROOT / "hyper_results" / f"kernel_d{d}",
        ]
    else:
        raise ValueError(f"Unsupported method: {method}")

    for candidate_dir in candidate_dirs:
        if search_csv_path(candidate_dir, d=d, n_train_paths=n_train_paths).exists():
            return candidate_dir

    searched = ", ".join(str(path) for path in candidate_dirs)
    raise FileNotFoundError(
        f"No search directory found for method={method}, d={d}, N={n_train_paths}. Searched: {searched}"
    )


def load_search_metadata(search_dir: Path) -> dict[str, Any]:
    metadata_path = search_dir / "best_parameters.json"
    if not metadata_path.exists():
        return {}
    try:
        payload = json.loads(metadata_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def resolve_search_protocol(search_dir: Path) -> SearchProtocol:
    metadata = load_search_metadata(search_dir)
    simulation_protocol = metadata.get("simulation_protocol")
    if not isinstance(simulation_protocol, dict):
        simulation_protocol = {}
    return SearchProtocol(
        drift_mode=str(metadata.get("drift_mode", "one_minus_x")),
        horizon=float(simulation_protocol.get("horizon", 1.0)),
        n_steps=int(simulation_protocol.get("n_steps", 100)),
        x0_dist=str(simulation_protocol.get("x0_dist", "gaussian")),
        x0_scale=float(simulation_protocol.get("x0_scale", 1.0)),
    )


def load_best_search_row(search_dir: Path, *, method: str, d: int, n_train_paths: int) -> dict[str, str]:
    rows = [
        row
        for row in read_csv_rows(search_csv_path(search_dir, d=d, n_train_paths=n_train_paths))
        if row.get("d") == str(d) and row.get("n_train_paths") == str(n_train_paths)
    ]
    if not rows:
        raise ValueError(f"No search rows found for method={method}, d={d}, N={n_train_paths}.")

    candidates = []
    for row in rows:
        try:
            n_success = int(float(row["n_success"]))
            metric = float(row[SEARCH_SELECTION_FIELDS[method]])
        except (KeyError, TypeError, ValueError):
            continue
        candidates.append((n_success, metric, row))
    if not candidates:
        raise ValueError(f"No valid completed search rows found for method={method}, d={d}, N={n_train_paths}.")

    max_success = max(n_success for n_success, _, _ in candidates)
    best_candidates = [row for n_success, _, row in candidates if n_success == max_success]
    return min(best_candidates, key=lambda row: float(row[SEARCH_SELECTION_FIELDS[method]]))


def load_best_seed_row(
    search_dir: Path,
    *,
    method: str,
    d: int,
    n_train_paths: int,
    config_row: dict[str, str],
) -> dict[str, str]:
    config_key = method_config_key(method, config_row)
    rows = []
    for row in read_csv_rows(seed_csv_path(search_dir, d=d, n_train_paths=n_train_paths)):
        if row.get("d") != str(d) or row.get("n_train_paths") != str(n_train_paths):
            continue
        try:
            row_key = method_config_key(method, row)
            float(row[SEED_SELECTION_FIELDS[method]])
        except (KeyError, TypeError, ValueError):
            continue
        if row_key == config_key:
            rows.append(row)
    if not rows:
        raise ValueError(f"No seed rows found for method={method}, d={d}, N={n_train_paths}.")
    return min(rows, key=lambda row: float(row[SEED_SELECTION_FIELDS[method]]))


def resolve_nn_checkpoint_path(raw_path: str, *, d: int, n_train_paths: int, search_dir: Path) -> Path:
    expected_name = f"best_model_d{d}_N{n_train_paths}.npz"
    candidate_names = [expected_name]
    if raw_path:
        candidate_names.insert(0, Path(raw_path).name)

    candidates: list[Path] = []
    if raw_path:
        raw_candidate = Path(raw_path)
        candidates.append(raw_candidate)
        if not raw_candidate.is_absolute():
            candidates.append(REPO_ROOT / raw_candidate)
    for candidate_name in candidate_names:
        candidates.extend(
            [
                search_dir / candidate_name,
                search_dir / "checkpoints" / candidate_name,
                REPO_ROOT / "hyper_results" / "checkpoints" / candidate_name,
            ]
        )

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists():
            return candidate.resolve()

    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Unable to resolve NN checkpoint. Tried: {searched}")


def study_spec_from_checkpoint(loaded_checkpoint) -> DiffusionStudySpec:
    from src.sde import DiffusionStudySpec

    metadata = loaded_checkpoint.metadata
    diffusion_spec = metadata.get("diffusion_spec")
    kwargs: dict[str, Any] = {
        "d": int(metadata.get("d", loaded_checkpoint.d)),
        "drift_mode": str(metadata.get("drift_mode", "one_minus_x")),
    }
    if isinstance(diffusion_spec, dict):
        for key in ("alpha0", "alpha", "beta", "nu"):
            if key in diffusion_spec:
                kwargs[key] = float(diffusion_spec[key])
    return DiffusionStudySpec(**kwargs)


def parse_k_values(raw: str) -> tuple[int, ...]:
    normalized = raw.replace("-", ",")
    values = tuple(int(part.strip()) for part in normalized.split(",") if part.strip())
    if not values:
        raise ValueError("k_values must contain at least one integer.")
    return values


def build_ridge_config(config_row: dict[str, str]) -> AdaptiveSplineRidgeConfig:
    from src.ridge import AdaptiveSplineRidgeConfig

    return AdaptiveSplineRidgeConfig(
        interval_radius=float(config_row["interval_radius"]),
        degree=int(float(config_row["degree"])),
        k_values=parse_k_values(config_row["k_values"]),
        penalty_kappa=float(config_row["penalty_kappa"]),
        selection_variant=str(config_row["selection_variant"]),
    )


def load_nn_prediction(
    selection: MethodSelection,
    *,
    d: int,
    n_train_paths: int,
    grid: np.ndarray,
    device: str,
) -> tuple[DiffusionStudySpec, np.ndarray]:
    checkpoint_path = resolve_nn_checkpoint_path(
        selection.config_row.get("checkpoint_path", ""),
        d=d,
        n_train_paths=n_train_paths,
        search_dir=selection.search_dir,
    )
    try:
        from src.train import load_model_checkpoint, predict_a_from_model
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        return load_nn_prediction_numpy(checkpoint_path, grid=grid)

    loaded_checkpoint = load_model_checkpoint(checkpoint_path, device=device)
    study_spec = study_spec_from_checkpoint(loaded_checkpoint)
    pred = predict_a_from_model(
        loaded_checkpoint.model,
        grid,
        loaded_checkpoint.x_mean,
        loaded_checkpoint.x_std,
        eval_batch_size=loaded_checkpoint.train_config.eval_batch_size,
    )
    return study_spec, np.asarray(pred, dtype=np.float64)


def softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def spec_kwargs_from_metadata(metadata: dict[str, Any], *, d: int) -> dict[str, Any]:
    diffusion_spec = metadata.get("diffusion_spec")
    kwargs: dict[str, Any] = {"d": d, "drift_mode": str(metadata.get("drift_mode", "one_minus_x"))}
    if isinstance(diffusion_spec, dict):
        for key in ("alpha0", "alpha", "beta", "nu"):
            if key in diffusion_spec:
                kwargs[key] = float(diffusion_spec[key])
    return kwargs


def load_nn_prediction_numpy(checkpoint_path: Path, *, grid: np.ndarray) -> tuple[NumpyDiffusionStudySpec, np.ndarray]:
    with np.load(checkpoint_path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload["__metadata__"].item()))
        d = int(metadata["d"])
        train_config = metadata["train_config"]
        zeta = float(train_config["zeta"])
        eps = float(train_config["eps"])
        activation = normalize_activation_value(train_config.get("activation") or "tanh")
        x_mean = np.asarray(payload["x_mean"], dtype=np.float64)
        x_std = np.asarray(payload["x_std"], dtype=np.float64)
        x = (np.asarray(grid, dtype=np.float64) - x_mean) / x_std

        param_names = list(metadata["param_names"])
        params = {
            name: np.asarray(payload[f"param_{index:04d}"], dtype=np.float64)
            for index, name in enumerate(param_names)
        }

    def linear(name: str, features: np.ndarray) -> np.ndarray:
        weight = params[f"{name}.weight"]
        mask = params.get(f"{name}.weight_mask")
        if mask is not None:
            weight = weight * mask
        return features @ weight.T + params[f"{name}.bias"]

    def activate(values: np.ndarray) -> np.ndarray:
        if activation == "tanh":
            return np.tanh(values)
        if activation == "relu":
            return np.maximum(values, 0.0)
        raise ValueError(f"Unsupported activation: {activation}")

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        features = x
        layer_index = 0
        while f"backbone.layers.{layer_index}.weight" in params:
            features = activate(linear(f"backbone.layers.{layer_index}", features))
            layer_index += 2

        batch_size = features.shape[0]
        v1 = softplus(linear("v_heads.0", features)).reshape(batch_size, 1, 1) + eps
        a = v1
        w = 1.0 / v1

        for size in range(2, d + 1):
            u_raw = linear(f"u_heads.{size - 2}", features).reshape(batch_size, size - 1, 1)
            v = softplus(linear(f"v_heads.{size - 1}", features)).reshape(batch_size, 1, 1) + eps
            wu_raw = np.matmul(w, u_raw)
            quad_raw = np.matmul(np.swapaxes(u_raw, 1, 2), wu_raw)
            quad_raw = np.maximum(quad_raw, 0.0)
            scale = 1.0 / np.sqrt(1.0 + quad_raw / zeta)
            u = u_raw * scale
            wu = wu_raw * scale
            quad = quad_raw * (scale**2)

            bottom_right = v + quad
            top = np.concatenate([a, u], axis=2)
            bottom = np.concatenate([np.swapaxes(u, 1, 2), bottom_right], axis=2)
            a = np.concatenate([top, bottom], axis=1)
            a = 0.5 * (a + np.swapaxes(a, 1, 2))

            if size < d:
                w_top_left = w + np.matmul(wu, np.swapaxes(wu, 1, 2)) / v
                w_top_right = -wu / v
                w_bottom_left = np.swapaxes(w_top_right, 1, 2)
                w_bottom_right = 1.0 / v
                w_top = np.concatenate([w_top_left, w_top_right], axis=2)
                w_bottom = np.concatenate([w_bottom_left, w_bottom_right], axis=2)
                w = np.concatenate([w_top, w_bottom], axis=1)
                w = 0.5 * (w + np.swapaxes(w, 1, 2))

    return NumpyDiffusionStudySpec(**spec_kwargs_from_metadata(metadata, d=d)), np.asarray(a, dtype=np.float64)


def load_ridge_prediction(
    selection: MethodSelection,
    *,
    d: int,
    n_train_paths: int,
    grid: np.ndarray,
) -> tuple[DiffusionStudySpec, np.ndarray]:
    from hyperparameters.ridge_hyperparameters_search import prepare_ridge_search_data
    from src.ridge import fit_adaptive_spline_ridge_1d
    from src.sde import DiffusionStudySpec

    if d != 1:
        raise ValueError("Ridge plotting is only supported for d=1.")

    study_spec = DiffusionStudySpec(d=d, drift_mode=selection.protocol.drift_mode)
    prepared = prepare_ridge_search_data(
        study_spec=study_spec,
        n_train_paths=n_train_paths,
        n_select_valid_paths=int(float(selection.config_row["n_valid_paths"])),
        n_test_paths=int(float(selection.config_row["n_test_paths"])),
        horizon=selection.protocol.horizon,
        n_steps=selection.protocol.n_steps,
        x0_dist=selection.protocol.x0_dist,
        x0_scale=selection.protocol.x0_scale,
        seed=int(float(selection.seed_row["seed"])),
    )
    ridge_config = build_ridge_config(selection.config_row)
    ridge_config.validate()
    fitted = fit_adaptive_spline_ridge_1d(
        prepared.x_train[:, 0],
        prepared.label_train[:, 0, 0],
        n_paths=n_train_paths,
        n_steps=selection.protocol.n_steps,
        config=ridge_config,
    )
    pred = fitted.predict(grid[:, 0])[:, None, None]
    return study_spec, np.asarray(pred, dtype=np.float64)


def load_kernel_prediction(
    selection: MethodSelection,
    *,
    d: int,
    n_train_paths: int,
    grid: np.ndarray,
    eval_chunk_size: int,
) -> tuple[NumpyDiffusionStudySpec, np.ndarray]:
    study_spec = NumpyDiffusionStudySpec(d=d, drift_mode=selection.protocol.drift_mode)
    x_train, label_train = simulate_increment_dataset_numpy(
        study_spec=study_spec,
        n_train_paths=n_train_paths,
        horizon=selection.protocol.horizon,
        n_steps=selection.protocol.n_steps,
        x0_dist=selection.protocol.x0_dist,
        x0_scale=selection.protocol.x0_scale,
        seed=int(float(selection.seed_row["seed"])),
    )
    c_diff = float(selection.config_row["c_diff"])
    bandwidth = mpra_global_bandwidth(n_train_queries=x_train.shape[0], d=d, c_diff=c_diff)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        pred = estimate_nw_direct(
            query_points=grid,
            sample_points=x_train,
            sample_targets=label_train,
            bandwidth=bandwidth,
            eval_chunk_size=eval_chunk_size,
        )
    return study_spec, np.asarray(pred, dtype=np.float64)


def sample_initial_states_numpy(n_paths: int, d: int, dist: str, scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if dist == "zero":
        return np.zeros((n_paths, d), dtype=np.float64)
    if dist == "gaussian":
        return scale * rng.normal(size=(n_paths, d))
    if dist == "uniform":
        return rng.uniform(-scale, scale, size=(n_paths, d))
    raise ValueError(f"Unknown x0_dist: {dist}")


def simulate_increment_dataset_numpy(
    *,
    study_spec: NumpyDiffusionStudySpec,
    n_train_paths: int,
    horizon: float,
    n_steps: int,
    x0_dist: str,
    x0_scale: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    d = study_spec.d
    dt = horizon / n_steps
    x0 = sample_initial_states_numpy(n_train_paths, d, x0_dist, x0_scale, seed)
    rng = np.random.default_rng(seed)
    paths = np.zeros((n_train_paths, n_steps + 1, d), dtype=np.float64)
    paths[:, 0, :] = x0
    sqrt_dt = np.sqrt(dt)
    for step in range(n_steps):
        xk = paths[:, step, :]
        if study_spec.drift_mode == "one_minus_x":
            drift = 1.0 - xk
        elif study_spec.drift_mode == "zero":
            drift = np.zeros_like(xk)
        elif study_spec.drift_mode == "constant_one":
            drift = np.ones_like(xk)
        else:
            raise ValueError(f"Unknown drift_mode: {study_spec.drift_mode}")
        sigma = np.linalg.cholesky(study_spec.diffusion_matrix(xk))
        dw = sqrt_dt * rng.normal(size=(n_train_paths, d))
        paths[:, step + 1, :] = xk + drift * dt + np.einsum("nij,nj->ni", sigma, dw)
    x = paths[:, :-1, :].reshape(-1, d)
    delta = (paths[:, 1:, :] - paths[:, :-1, :]).reshape(-1, d)
    labels = np.einsum("...i,...j->...ij", delta, delta) / dt
    return x, labels


def resolve_y_axis(
    *,
    y_min: float | None,
    y_max: float | None,
    y_tick_step: float,
) -> tuple[tuple[float, float] | None, np.ndarray | None]:
    if (y_min is None) != (y_max is None):
        raise ValueError("y_min and y_max must be provided together.")
    y_limits = None if y_min is None else (y_min, y_max)
    y_ticks = None
    if y_limits is not None and y_tick_step > 0.0:
        y_ticks = np.arange(y_limits[0], y_limits[1] + 0.5 * y_tick_step, y_tick_step, dtype=np.float64)
    return y_limits, y_ticks


def resolve_output_path(args: argparse.Namespace, methods: list[str]) -> Path:
    if args.out_figure is not None:
        return Path(args.out_figure)
    methods_slug = "_".join(methods)
    return (
        REPO_ROOT
        / "figures"
        / "plot_prediction"
        / f"d_{args.d}"
        / f"plot_prediction_d{args.d}_N{args.n_train_paths}_{methods_slug}.png"
    )


def build_grid(*, d: int, n_grid: int, grid_min: float, grid_max: float) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    if d == 1:
        return np.linspace(grid_min, grid_max, n_grid, dtype=np.float64).reshape(-1, 1), None, None
    if d == 2:
        axis = np.linspace(grid_min, grid_max, n_grid, dtype=np.float64)
        xx, yy = np.meshgrid(axis, axis, indexing="xy")
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        return grid, xx, yy
    raise ValueError(f"Unsupported dimension: {d}")


def parse_prediction_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot best NN/ridge/kernel estimators from hyperparameter search CSVs for a fixed (d, N)."
    )
    parser.add_argument("--d", type=int, required=True, choices=[1, 2])
    parser.add_argument("--n_train_paths", type=int, required=True)
    parser.add_argument("--methods", type=str, required=True)
    parser.add_argument("--nn_search_dir", type=str, default=None)
    parser.add_argument("--ridge_search_dir", type=str, default=None)
    parser.add_argument("--kernel_search_dir", type=str, default=None)
    parser.add_argument("--out_figure", type=str, default=None)
    parser.add_argument("--grid_min", type=float, default=-3.0)
    parser.add_argument("--grid_max", type=float, default=3.0)
    parser.add_argument("--n_grid", type=int, default=None)
    parser.add_argument("--y_min", type=float, default=None)
    parser.add_argument("--y_max", type=float, default=None)
    parser.add_argument("--y_tick_step", type=float, default=0.0)
    parser.add_argument("--vertical_gap", type=float, default=4.0)
    parser.add_argument("--eval_chunk_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def plot_prediction_main() -> None:
    args = parse_prediction_args()
    methods = parse_methods(args.methods, d=args.d)
    n_grid = args.n_grid if args.n_grid is not None else (401 if args.d == 1 else 45)
    if n_grid < 2:
        raise ValueError("n_grid must be at least 2.")
    if args.eval_chunk_size < 1:
        raise ValueError("eval_chunk_size must be positive.")

    search_dir_overrides = {
        "nn": args.nn_search_dir,
        "ridge": args.ridge_search_dir,
        "kernel": args.kernel_search_dir,
    }
    selections: list[MethodSelection] = []
    for method in methods:
        search_dir = resolve_search_dir(
            method,
            d=args.d,
            n_train_paths=args.n_train_paths,
            requested_dir=search_dir_overrides[method],
        )
        config_row = load_best_search_row(search_dir, method=method, d=args.d, n_train_paths=args.n_train_paths)
        seed_row = load_best_seed_row(
            search_dir,
            method=method,
            d=args.d,
            n_train_paths=args.n_train_paths,
            config_row=config_row,
        )
        selections.append(
            MethodSelection(
                method=method,
                search_dir=search_dir,
                config_row=config_row,
                seed_row=seed_row,
                protocol=resolve_search_protocol(search_dir),
            )
        )

    grid, xx, yy = build_grid(d=args.d, n_grid=n_grid, grid_min=args.grid_min, grid_max=args.grid_max)
    predictions_by_method: dict[str, np.ndarray] = {}
    common_study_spec: DiffusionStudySpec | None = None
    for selection in selections:
        if selection.method == "nn":
            study_spec, pred = load_nn_prediction(
                selection,
                d=args.d,
                n_train_paths=args.n_train_paths,
                grid=grid,
                device=args.device,
            )
        elif selection.method == "ridge":
            study_spec, pred = load_ridge_prediction(
                selection,
                d=args.d,
                n_train_paths=args.n_train_paths,
                grid=grid,
            )
        elif selection.method == "kernel":
            study_spec, pred = load_kernel_prediction(
                selection,
                d=args.d,
                n_train_paths=args.n_train_paths,
                grid=grid,
                eval_chunk_size=args.eval_chunk_size,
            )
        else:
            raise ValueError(f"Unsupported method: {selection.method}")

        if common_study_spec is None:
            common_study_spec = study_spec
        elif common_study_spec != study_spec:
            raise ValueError(
                f"Incompatible study specifications between methods: {common_study_spec} vs {study_spec}"
            )
        predictions_by_method[selection.method] = pred

    if common_study_spec is None:
        raise RuntimeError("No method predictions were produced.")

    output_path = resolve_output_path(args, methods)
    method_labels = {method: METHOD_LABELS[method] for method in methods}
    method_colors = {method: METHOD_COLORS[method] for method in methods}

    if args.d == 1:
        true_vals = np.asarray(common_study_spec.diffusion_matrix(grid), dtype=np.float64)
        y_limits, y_ticks = resolve_y_axis(y_min=args.y_min, y_max=args.y_max, y_tick_step=args.y_tick_step)
        if len(methods) == 1:
            plot_prediction_1d(
                grid,
                true_vals,
                predictions_by_method[methods[0]],
                output_path,
                pred_color=method_colors[methods[0]],
                pred_label=method_labels[methods[0]],
                y_limits=y_limits,
                y_ticks=y_ticks,
            )
        else:
            ordered_predictions = {method: predictions_by_method[method] for method in methods}
            plot_prediction_1d_multi(
                grid,
                true_vals,
                ordered_predictions,
                output_path,
                method_colors=method_colors,
                method_labels=method_labels,
                y_limits=y_limits,
                y_ticks=y_ticks,
            )
    else:
        assert xx is not None and yy is not None
        true_tensor = np.asarray(common_study_spec.diffusion_matrix(grid), dtype=np.float64).reshape(n_grid, n_grid, 2, 2)
        if len(methods) == 1:
            plot_prediction_2d(
                xx,
                yy,
                true_tensor,
                predictions_by_method[methods[0]].reshape(n_grid, n_grid, 2, 2),
                output_path,
                pred_color=method_colors[methods[0]],
                pred_label=method_labels[methods[0]],
            )
        else:
            ordered_predictions = {
                method: predictions_by_method[method].reshape(n_grid, n_grid, 2, 2) for method in methods
            }
            plot_prediction_2d_multi(
                xx,
                yy,
                true_tensor,
                ordered_predictions,
                output_path,
                method_colors=method_colors,
                method_labels=method_labels,
                vertical_gap=args.vertical_gap,
            )

    print(f"Saved figure to: {output_path.resolve()}")
    for selection in selections:
        print(
            f"{METHOD_LABELS[selection.method]}: search_dir={selection.search_dir}, "
            f"seed={selection.seed_row.get('seed', '')}, selection_metric={SEARCH_SELECTION_FIELDS[selection.method]}"
        )


DEFAULT_RUNS = ("d1", "d2", "d5", "d10")
DEFAULT_DIMS = (1, 2, 5, 10)
OVERLAY_METHOD_LABELS = {
    "paper": "Paper",
    "identity": "SPODNet identity",
    "qv_average": "SPODNet QV average",
    "ridge": "Ridge",
    "kernel": "Kernel",
}
OVERLAY_NON_CONFIG_FIELDS = {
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
    "checkpoint_path",
    "seed_offset",
    "seed",
    "valid_true_mse",
    "valid_label_mse",
    "test_true_mse",
    "test_label_mse",
    "best_epoch",
}
OVERLAY_COVERAGE_FIELDNAMES = [
    "run",
    "method",
    "label",
    "d",
    "n",
    "test_true_mse",
    "ci_lower",
    "ci_upper",
    "sample_std",
    "n_seeds",
    "n_configs",
    "partial",
]
OVERLAY_T_CRITICAL_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def default_results_root() -> Path:
    return REPO_ROOT


def as_float(row: Mapping[str, str], name: str) -> float:
    return float(row[name])


def selection_field(row: Mapping[str, str], *, mean: bool) -> str:
    label_field = "valid_label_mse_mean" if mean else "valid_label_mse"
    true_field = "valid_true_mse_mean" if mean else "valid_true_mse"
    if row.get(label_field) not in {None, ""}:
        return label_field
    return true_field


def config_key(row: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(f"{key}={row.get(key, '')}" for key in sorted(row) if key not in OVERLAY_NON_CONFIG_FIELDS)


def parse_overlay_int_grid(raw: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("Expected at least one dimension.")
    return values


def parse_method_grid(raw: str) -> tuple[str, ...]:
    methods = tuple(part.strip().lower() for part in raw.split(",") if part.strip())
    if not methods:
        raise ValueError("Expected at least one method.")
    unknown = [method for method in methods if method not in OVERLAY_METHOD_LABELS]
    if unknown:
        raise ValueError(f"Unknown method(s): {', '.join(unknown)}")
    return methods


def t_critical_95(df: int) -> float:
    if df < 1:
        raise ValueError("df must be positive.")
    return OVERLAY_T_CRITICAL_975.get(df, 1.96)


def summarize_seed_values(values: Sequence[float]) -> dict[str, float]:
    value_array = np.asarray(values, dtype=np.float64)
    if value_array.size == 0:
        raise ValueError("At least one seed value is required.")
    mean_value = float(np.mean(value_array))
    if value_array.size == 1:
        return {
            "test_true_mse": mean_value,
            "ci_lower": mean_value,
            "ci_upper": mean_value,
            "sample_std": 0.0,
        }
    sample_std = float(np.std(value_array, ddof=1))
    half_width = t_critical_95(value_array.size - 1) * sample_std / np.sqrt(value_array.size)
    return {
        "test_true_mse": mean_value,
        "ci_lower": max(0.0, mean_value - float(half_width)),
        "ci_upper": mean_value + float(half_width),
        "sample_std": sample_std,
    }


def selected_point(csv_dir: Path) -> dict[str, object] | None:
    """Select a configuration and summarize its test true MSE over seeds."""
    complete_path = csv_dir / "search_results.csv"
    seed_path = csv_dir / "seed_results.csv"
    if complete_path.exists():
        with complete_path.open(newline="") as handle:
            complete_rows = list(csv.DictReader(handle))
        candidates = []
        for row in complete_rows:
            try:
                field = selection_field(row, mean=True)
                as_float(row, "test_true_mse_mean")
                candidates.append((as_float(row, field), row))
            except (KeyError, TypeError, ValueError):
                continue
        if candidates:
            _, best = min(candidates, key=lambda item: item[0])
            if seed_path.exists():
                with seed_path.open(newline="") as handle:
                    seed_rows = list(csv.DictReader(handle))
                matching_rows = [
                    row
                    for row in seed_rows
                    if config_key(row) == config_key(best) and row.get("test_true_mse") not in {None, ""}
                ]
                if matching_rows:
                    summary = summarize_seed_values([as_float(row, "test_true_mse") for row in matching_rows])
                    summary.update(
                        {
                            "n_seeds": len(matching_rows),
                            "n_configs": len(complete_rows),
                            "partial": False,
                        }
                    )
                    return summary
            return {
                "test_true_mse": as_float(best, "test_true_mse_mean"),
                "ci_lower": as_float(best, "test_true_mse_mean"),
                "ci_upper": as_float(best, "test_true_mse_mean"),
                "sample_std": 0.0,
                "n_seeds": int(float(best["n_success"])),
                "n_configs": len(complete_rows),
                "partial": False,
            }

    if not seed_path.exists():
        return None
    with seed_path.open(newline="") as handle:
        seed_rows = list(csv.DictReader(handle))
    if not seed_rows:
        return None

    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in seed_rows:
        if row.get("test_true_mse") not in {None, ""}:
            grouped[config_key(row)].append(row)
    if not grouped:
        return None

    def group_selection_score(group: Sequence[Mapping[str, str]]) -> float:
        field = selection_field(group[0], mean=False)
        return float(np.mean([as_float(row, field) for row in group]))

    best_rows = min(grouped.values(), key=group_selection_score)
    summary = summarize_seed_values([as_float(row, "test_true_mse") for row in best_rows])
    summary.update(
        {
            "n_seeds": len(best_rows),
            "n_configs": len(grouped),
            "partial": True,
        }
    )
    return summary


def collect(
    *,
    results_root: Path,
    runs: Sequence[str],
) -> tuple[dict[int, dict[str, list[dict[str, object]]]], list[dict[str, object]]]:
    data: dict[int, dict[str, list[dict[str, object]]]] = defaultdict(lambda: defaultdict(list))
    coverage: list[dict[str, object]] = []
    hyper_root = results_root / "hyper_results"

    for run in runs:
        run_root = hyper_root / run
        if not run_root.exists():
            continue
        for method_dir in sorted(path for path in run_root.iterdir() if path.is_dir()):
            for csv_dir in sorted(method_dir.glob("csv_d_*/N_*")):
                try:
                    d = int(csv_dir.parent.name.removeprefix("csv_d_"))
                    n = int(csv_dir.name.removeprefix("N_"))
                except ValueError:
                    continue
                point = selected_point(csv_dir)
                if point is None:
                    continue
                method = method_dir.name.lower()
                label = OVERLAY_METHOD_LABELS.get(method, method_dir.name)
                record = {
                    "run": run,
                    "method": method,
                    "label": label,
                    "d": d,
                    "n": n,
                    **point,
                }
                data[d][method].append(record)
                coverage.append(record)

    for method_map in data.values():
        for records in method_map.values():
            records.sort(key=lambda item: int(item["n"]))
    return data, coverage


def collect_baselines(
    *,
    results_root: Path,
) -> tuple[dict[int, dict[str, list[dict[str, object]]]], list[dict[str, object]]]:
    data: dict[int, dict[str, list[dict[str, object]]]] = defaultdict(lambda: defaultdict(list))
    coverage: list[dict[str, object]] = []
    hyper_root = results_root / "hyper_results"
    for baseline_dir_name in ("Ridge", "Kernel"):
        baseline_root = hyper_root / baseline_dir_name
        if not baseline_root.exists():
            continue
        method = baseline_dir_name.lower()
        for csv_dir in sorted(baseline_root.glob("csv_d_*/N_*")):
            try:
                d = int(csv_dir.parent.name.removeprefix("csv_d_"))
                n = int(csv_dir.name.removeprefix("N_"))
            except ValueError:
                continue
            point = selected_point(csv_dir)
            if point is None:
                continue
            record = {
                "run": baseline_dir_name,
                "method": method,
                "label": OVERLAY_METHOD_LABELS[method],
                "d": d,
                "n": n,
                **point,
            }
            data[d][method].append(record)
            coverage.append(record)
    for method_map in data.values():
        for records in method_map.values():
            records.sort(key=lambda item: int(item["n"]))
    return data, coverage


def merge_data(
    *datasets: Mapping[int, Mapping[str, Sequence[dict[str, object]]]],
) -> dict[int, dict[str, list[dict[str, object]]]]:
    merged: dict[int, dict[str, list[dict[str, object]]]] = defaultdict(lambda: defaultdict(list))
    for dataset in datasets:
        for d, method_map in dataset.items():
            for method, records in method_map.items():
                merged[d][method].extend(dict(record) for record in records)
    for method_map in merged.values():
        for records in method_map.values():
            records.sort(key=lambda item: int(item["n"]))
    return merged


def write_outputs(
    *,
    out_dir: Path,
    data: Mapping[int, Mapping[str, Sequence[Mapping[str, object]]]],
    coverage: Sequence[Mapping[str, object]],
    runs: Sequence[str],
    show_reference: bool,
    reference_rate: str,
    show_axis_labels: bool,
    legend_dimension: int | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for d, curves in sorted(data.items()):
        plot_convergence_points(
            curves,
            out_dir / f"method_test_true_convergence_d{d}.png",
            d=d,
            value_key="test_true_mse",
            ci_lower_key="ci_lower",
            ci_upper_key="ci_upper",
            y_label=None,
            reference_rate=reference_rate,
            show_reference=show_reference,
            show_axis_labels=show_axis_labels,
            figsize=OVERLAY_CONVERGENCE_FIGSIZE,
            tick_labelsize=34,
            legend_fontsize=28,
            title_fontsize=38,
            axis_linewidth=2.3,
            tick_length=10.0,
            curve_linewidth=4.6,
            marker_size=11.0,
            show_grid=True,
        )
    plot_convergence_grid(
        data,
        out_dir / "method_test_true_convergence_all_dimensions.png",
        value_key="test_true_mse",
        ci_lower_key="ci_lower",
        ci_upper_key="ci_upper",
        y_label=None,
        reference_rate=reference_rate,
        show_reference=show_reference,
        show_axis_labels=show_axis_labels,
        figsize_per_axis=OVERLAY_CONVERGENCE_FIGSIZE,
        tick_labelsize=44,
        legend_fontsize=44,
        title_fontsize=56,
        axis_linewidth=3.0,
        tick_length=13.0,
        curve_linewidth=4.6,
        marker_size=10.6,
        show_grid=True,
        legend_dimension=legend_dimension,
    )

    with (out_dir / "method_test_true_convergence_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OVERLAY_COVERAGE_FIELDNAMES)
        writer.writeheader()
        writer.writerows(
            sorted(
                (dict(row) for row in coverage),
                key=lambda item: (int(item["d"]), str(item["method"]), int(item["n"])),
            )
        )
    (out_dir / "method_test_true_coverage.json").write_text(json.dumps(list(coverage), indent=2) + "\n")
    (out_dir / "README.txt").write_text(
        "Generated from method search outputs.\n"
        f"Runs: {', '.join(runs)}.\n"
        "Metric plotted: mean test_true_mse on the independent test dataset with 95% t intervals over seeds.\n"
        "For an in-progress N, seed_results.csv is grouped by configuration and the group with lowest "
        "mean validation selection metric is used.\n"
        f"Reference curve shown: {show_reference}; reference_rate={reference_rate}.\n"
    )


def parse_method_overlay_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build test-set convergence figures from hyperparameter-search outputs."
    )
    parser.add_argument("--results-root", type=str, default=str(default_results_root()))
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--runs", type=str, default=",".join(DEFAULT_RUNS))
    parser.add_argument("--dims", type=str, default=",".join(str(d) for d in DEFAULT_DIMS))
    parser.add_argument("--methods", type=str, default="paper,identity,qv_average,ridge,kernel")
    parser.add_argument("--include-baselines", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show-reference", action="store_true")
    parser.add_argument(
        "--reference-rate",
        choices=sorted(REFERENCE_RATE_LABELS),
        default="sqrt_log_over_n",
    )
    parser.add_argument("--show-axis-labels", action="store_true")
    parser.add_argument("--legend-dimension", type=int, default=10)
    parser.add_argument("--clean", action="store_true", help="Remove --out-dir before writing new figures.")
    return parser.parse_args()


def plot_method_convergence_overlay_main() -> None:
    args = parse_method_overlay_args()
    results_root = Path(args.results_root).expanduser().resolve()
    runs = tuple(part.strip() for part in args.runs.split(",") if part.strip())
    if not runs:
        raise ValueError("--runs must contain at least one run name.")
    dims = set(parse_overlay_int_grid(args.dims))
    methods = set(parse_method_grid(args.methods))
    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir is not None
        else results_root / "plots" / "method_test_convergence"
    )

    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)

    neural_data, neural_coverage = collect(results_root=results_root, runs=runs)
    baseline_data: dict[int, dict[str, list[dict[str, object]]]] = {}
    baseline_coverage: list[dict[str, object]] = []
    if args.include_baselines:
        baseline_data, baseline_coverage = collect_baselines(results_root=results_root)
    data = merge_data(neural_data, baseline_data)
    coverage = [*neural_coverage, *baseline_coverage]
    data = {d: curves for d, curves in data.items() if d in dims}
    data = {
        d: {method: records for method, records in curves.items() if method in methods}
        for d, curves in data.items()
    }
    data = {d: curves for d, curves in data.items() if curves}
    coverage = [row for row in coverage if int(row["d"]) in dims]
    coverage = [row for row in coverage if str(row["method"]) in methods]
    if not coverage:
        raise RuntimeError(f"No convergence points found under {results_root / 'hyper_results'}.")
    write_outputs(
        out_dir=out_dir,
        data=data,
        coverage=coverage,
        runs=runs,
        show_reference=args.show_reference,
        reference_rate=args.reference_rate,
        show_axis_labels=args.show_axis_labels,
        legend_dimension=args.legend_dimension,
    )
    print(f"Wrote {len(coverage)} curve points to {out_dir}")


DEFAULT_COLORS = [
    DUSK_COLOR,
    CORNELIAN_COLOR,
    FLAMINGO_COLOR,
    "#6C757D",
]
DEFAULT_MARKERS = ["o", "^", "s", "D"]
DEFAULT_LINESTYLES = ["--", "-.", ":", (0, (5, 2, 1, 2))]
METHOD_DEFAULT_COLORS = {
    "nn": DUSK_COLOR,
    "ridge": CORNELIAN_COLOR,
    "kernel": FLAMINGO_COLOR,
}
METHOD_DEFAULT_MARKERS = {
    "nn": "o",
    "ridge": "^",
    "kernel": "s",
}
METHOD_DEFAULT_LINESTYLES = {
    "nn": "--",
    "ridge": "-.",
    "kernel": ":",
}
def _resolve_bool_option(explicit_value: bool | None, payload: dict[str, object], key: str, default: bool) -> bool:
    if explicit_value is not None:
        return bool(explicit_value)
    plot_options = payload.get("plot_options")
    if isinstance(plot_options, dict) and key in plot_options:
        return bool(plot_options[key])
    return default


def _default_curve_label(summary_path: Path, payload: dict[str, object]) -> str:
    mode = payload.get("mode")
    if isinstance(mode, str) and mode:
        return mode.replace("_", " ")
    return summary_path.parent.name.replace("_", " ")


def _resolve_curve_method_key(label: str, summary_path: Path, payload: dict[str, object]) -> str | None:
    candidates = [
        label,
        str(payload.get("method", "")),
        str(payload.get("mode", "")),
        summary_path.stem,
        summary_path.parent.name,
    ]
    lowered = " ".join(value.lower() for value in candidates if value)
    if "ridge" in lowered:
        return "ridge"
    if "kernel" in lowered or "nw" in lowered:
        return "kernel"
    if "nn" in lowered or "neural" in lowered:
        return "nn"
    return None


def _resolve_color(index: int, requested_colors: list[str], label: str, summary_path: Path, payload: dict[str, object]) -> str:
    if index < len(requested_colors) and requested_colors[index]:
        return requested_colors[index]
    method_key = _resolve_curve_method_key(label, summary_path, payload)
    if method_key is not None:
        return METHOD_DEFAULT_COLORS[method_key]
    return DEFAULT_COLORS[index % len(DEFAULT_COLORS)]


def _resolve_marker(index: int, label: str, summary_path: Path, payload: dict[str, object]) -> str:
    method_key = _resolve_curve_method_key(label, summary_path, payload)
    if method_key is not None:
        return METHOD_DEFAULT_MARKERS[method_key]
    return DEFAULT_MARKERS[index % len(DEFAULT_MARKERS)]


def _resolve_linestyle(index: int, label: str, summary_path: Path, payload: dict[str, object]) -> object:
    method_key = _resolve_curve_method_key(label, summary_path, payload)
    if method_key is not None:
        return METHOD_DEFAULT_LINESTYLES[method_key]
    return DEFAULT_LINESTYLES[index % len(DEFAULT_LINESTYLES)]


def _resolve_label(index: int, requested_labels: list[str], summary_path: Path, payload: dict[str, object]) -> str:
    if index < len(requested_labels) and requested_labels[index]:
        return requested_labels[index]
    return _default_curve_label(summary_path, payload)


def _as_curve_arrays(payload: dict[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError("Expected a non-empty 'results' list in the summary JSON.")
    n_values = np.asarray([float(row["N"]) for row in results], dtype=np.float64)
    mean_risks = np.asarray([float(row["mean_risk"]) for row in results], dtype=np.float64)
    ci_lower = np.asarray([float(row["ci_lower"]) for row in results], dtype=np.float64)
    ci_upper = np.asarray([float(row["ci_upper"]) for row in results], dtype=np.float64)
    return n_values, mean_risks, ci_lower, ci_upper


def load_curve_summaries(
    *,
    summary_paths: list[Path],
    labels: list[str],
    colors: list[str],
) -> tuple[list[dict[str, object]], int, dict[str, object]]:
    curves: list[dict[str, object]] = []
    common_dimension: int | None = None
    reference_payload: dict[str, object] = {"enabled": False}

    for index, summary_path in enumerate(summary_paths):
        payload = json.loads(summary_path.read_text())
        if not isinstance(payload, dict):
            raise ValueError(f"Summary JSON must decode to an object: {summary_path}")

        dimension_raw = payload.get("dimension")
        if dimension_raw is None:
            raise ValueError(f"Missing 'dimension' field in {summary_path}")
        dimension = int(dimension_raw)
        if common_dimension is None:
            common_dimension = dimension
            theoretical_reference = payload.get("theoretical_reference")
            if isinstance(theoretical_reference, dict):
                reference_payload = theoretical_reference
        elif dimension != common_dimension:
            raise ValueError(
                f"All summaries must have the same dimension; got d={common_dimension} and d={dimension}."
            )

        resolved_label = _resolve_label(index, labels, summary_path, payload)
        n_values, mean_risks, ci_lower, ci_upper = _as_curve_arrays(payload)
        curves.append(
            {
                "label": resolved_label,
                "color": _resolve_color(index, colors, resolved_label, summary_path, payload),
                "marker": _resolve_marker(index, resolved_label, summary_path, payload),
                "linestyle": _resolve_linestyle(index, resolved_label, summary_path, payload),
                "summary_path": summary_path,
                "payload": payload,
                "metric": payload.get("metric", {}),
                "n_values": n_values,
                "mean_risks": mean_risks,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
            }
        )

    if common_dimension is None:
        raise ValueError("At least one summary JSON is required.")
    return curves, common_dimension, reference_payload


def plot_overlay(
    *,
    curves: list[dict[str, object]],
    d: int,
    figure_path: Path,
    title: str,
    log_x: bool,
    log_y: bool,
    show_reference: bool,
    reference_payload: dict[str, object],
) -> dict[str, object]:
    plt = ensure_matplotlib()
    from matplotlib.ticker import NullLocator

    _ = d, title
    metric_splits = {
        str(curve.get("metric", {}).get("split", "validation"))
        for curve in curves
    }
    if len(metric_splits) != 1:
        raise ValueError("Overlay summaries must all use the same metric split.")
    metric_split = next(iter(metric_splits))
    if metric_split not in {"validation", "test"}:
        raise ValueError(f"Unsupported metric split for overlay: {metric_split!r}.")
    all_n_values = np.unique(np.concatenate([curve["n_values"] for curve in curves])).astype(np.float64)
    resolved_y_limits = resolve_convergence_y_limits(log_y=log_y)
    positive_floor = max(np.finfo(np.float64).tiny, float(resolved_y_limits[0])) if log_y else np.finfo(np.float64).tiny

    fig, ax = plt.subplots(figsize=OVERLAY_CONVERGENCE_FIGSIZE, constrained_layout=True)
    for curve in curves:
        n_values = np.asarray(curve["n_values"], dtype=np.float64)
        mean_risks = np.asarray(curve["mean_risks"], dtype=np.float64)
        ci_lower = np.asarray(curve["ci_lower"], dtype=np.float64)
        ci_upper = np.asarray(curve["ci_upper"], dtype=np.float64)
        color = str(curve["color"])
        plot_lower = np.maximum(ci_lower, positive_floor) if log_y else ci_lower

        ax.plot(
            n_values,
            mean_risks,
            color=color,
            linestyle=curve["linestyle"],
            marker=str(curve["marker"]),
            linewidth=4.2,
            markersize=10.0,
            markerfacecolor="white",
            markeredgewidth=2.0,
            label=str(curve["label"]),
            zorder=3,
        )
        ax.fill_between(
            n_values,
            plot_lower,
            ci_upper,
            color=color,
            alpha=0.12,
            zorder=2,
        )

    plotted_reference: dict[str, object] = {"enabled": False}
    if show_reference and reference_payload.get("enabled"):
        reference_curve = curves[0]
        reference_values = np.asarray(reference_payload["reference_values"], dtype=np.float64)
        reference_n_values = np.asarray(reference_curve["n_values"], dtype=np.float64)
        if reference_values.shape != reference_n_values.shape:
            raise ValueError("Reference values must match the first curve's grid.")
        ax.plot(
            reference_n_values,
            reference_values,
            color=REFERENCE_COLOR,
            linewidth=1.0,
            label=str(reference_payload.get("label", "Theoretical reference")),
            zorder=1,
        )
        plotted_reference = reference_payload

    ax.set_xlim(*resolve_convergence_x_limits(all_n_values, log_x=log_x))
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="#D9DEE8", linewidth=1.35, alpha=0.85)

    x_ticks = resolve_convergence_x_ticks(all_n_values)
    if log_x:
        ax.set_xscale("log")
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(value)) for value in x_ticks])
        ax.xaxis.set_minor_locator(NullLocator())
    else:
        ax.set_xticks(x_ticks)

    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())

    ax.set_ylim(*resolved_y_limits)
    ax.tick_params(axis="both", which="major", labelsize=34, length=10.0, width=2.3)
    for spine in ax.spines.values():
        spine.set_linewidth(2.3)
    ax.legend(fontsize=28, frameon=True, facecolor="white", edgecolor="#E5EAF3")

    save_figure(fig, figure_path)
    plt.close(fig)
    return plotted_reference


def write_overlay_summary(
    *,
    curves: list[dict[str, object]],
    d: int,
    figure_path: Path,
    summary_path: Path,
    title: str,
    log_x: bool,
    log_y: bool,
    reference_payload: dict[str, object],
) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "convergence_overlay",
        "dimension": d,
        "figure_path": str(figure_path.resolve()),
        "plot_options": {
            "title": title,
            "log_x": log_x,
            "log_y": log_y,
        },
        "theoretical_reference": reference_payload,
        "curves": [
            {
                "label": curve["label"],
                "color": curve["color"],
                "marker": curve["marker"],
                "linestyle": curve["linestyle"],
                "summary_path": str(Path(curve["summary_path"]).resolve()),
                "metric": curve["metric"],
                "n_values": [int(value) for value in np.asarray(curve["n_values"], dtype=np.int64)],
            }
            for curve in curves
        ],
    }
    summary_path.write_text(json.dumps(payload, indent=2))


def parse_convergence_rate_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay convergence curves from one or more summary JSON files.")
    parser.add_argument(
        "--summary_json",
        action="append",
        default=[],
        help="Path to a convergence summary JSON. Repeat once per curve.",
    )
    parser.add_argument(
        "--curve_label",
        action="append",
        default=[],
        help="Optional curve label, in the same order as --summary_json.",
    )
    parser.add_argument(
        "--curve_color",
        action="append",
        default=[],
        help="Optional curve color, in the same order as --summary_json.",
    )
    parser.add_argument("--out_figure", type=str, required=True)
    parser.add_argument("--out_summary", type=str, default=None)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--log_x", dest="log_x", action="store_true", default=None)
    parser.add_argument("--linear_x", dest="log_x", action="store_false")
    parser.add_argument("--log_y", dest="log_y", action="store_true", default=None)
    parser.add_argument("--linear_y", dest="log_y", action="store_false")
    parser.add_argument("--show_reference", action="store_true")
    parser.add_argument("--hide_reference", action="store_true")
    return parser.parse_args()


def plot_convergence_rate_main() -> None:
    args = parse_convergence_rate_args()
    if not args.summary_json:
        raise ValueError("Provide at least one --summary_json path.")
    if len(args.curve_label) > len(args.summary_json):
        raise ValueError("Received more --curve_label values than --summary_json values.")
    if len(args.curve_color) > len(args.summary_json):
        raise ValueError("Received more --curve_color values than --summary_json values.")

    summary_paths = [Path(raw_path) for raw_path in args.summary_json]
    curves, d, reference_payload = load_curve_summaries(
        summary_paths=summary_paths,
        labels=args.curve_label,
        colors=args.curve_color,
    )

    first_payload = dict(curves[0]["payload"])
    log_x = _resolve_bool_option(args.log_x, first_payload, "log_x", True)
    log_y = _resolve_bool_option(args.log_y, first_payload, "log_y", True)
    title = args.title or ""
    figure_path = Path(args.out_figure)
    summary_path = Path(args.out_summary) if args.out_summary is not None else figure_path.with_suffix(".json")

    plotted_reference = plot_overlay(
        curves=curves,
        d=d,
        figure_path=figure_path,
        title=title,
        log_x=log_x,
        log_y=log_y,
        show_reference=args.show_reference and not args.hide_reference,
        reference_payload=reference_payload,
    )
    write_overlay_summary(
        curves=curves,
        d=d,
        figure_path=figure_path,
        summary_path=summary_path,
        title=title,
        log_x=log_x,
        log_y=log_y,
        reference_payload=plotted_reference,
    )

    print(f"Saved figure to: {figure_path.resolve()}")
    print(f"Saved summary to: {summary_path.resolve()}")



def plotting_main() -> None:
    parser = argparse.ArgumentParser(description="Consolidated plotting commands.")
    parser.add_argument(
        "command",
        choices=["prediction", "method-convergence-overlay", "convergence-rate"],
        help="Plotting command to run. Remaining arguments are forwarded to that command.",
    )
    args, rest = parser.parse_known_args()
    old_argv = sys.argv
    try:
        sys.argv = [f"{old_argv[0]} {args.command}", *rest]
        if args.command == "prediction":
            plot_prediction_main()
        elif args.command == "method-convergence-overlay":
            plot_method_convergence_overlay_main()
        elif args.command == "convergence-rate":
            plot_convergence_rate_main()
        else:
            raise ValueError(f"Unknown plotting command: {args.command}")
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    plotting_main()
