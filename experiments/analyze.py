"""Hyperparameter selection, summary tables and the convergence figure, from the CSV files of run.py.

    python -m experiments.analyze --runs experiments/runs/full --preset full

Writes, in the same directory: all_runs.csv, selected_hyperparameters.csv, summary.csv, slopes.csv and
figures/convergence.{pdf,png}.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import PRESETS, ExperimentConfig

LABELS = {
    "nn_spd": "neural network",
    "nn_free": "neural network without $\\mathcal{A}$",
    "prewavelet": "prewavelet projection",
    "nadaraya_watson": "Nadaraya-Watson",
}
MARKERS = {"nn_spd": "o", "nn_free": "s", "prewavelet": "^", "nadaraya_watson": "v"}
N_BOOTSTRAP = 2000


def student_t_quantile(probability: float, dof: int) -> float:
    """Quantile of the Student distribution, by bisection on a numerical integral of the density."""
    def cdf(x: float) -> float:
        grid = np.linspace(0.0, x, 20001)
        density = (1.0 + grid**2 / dof) ** (-(dof + 1) / 2.0)
        constant = math.gamma((dof + 1) / 2.0) / (math.sqrt(dof * math.pi) * math.gamma(dof / 2.0))
        return 0.5 + constant * float(np.sum((density[1:] + density[:-1]) * np.diff(grid)) / 2.0)

    low, high = 0.0, 1000.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if cdf(mid) < probability else (low, mid)
    return 0.5 * (low + high)


def load_runs(runs: Path) -> list:
    rows = []
    for path in sorted(runs.glob("*/Ntrain_*_results.csv")):
        with path.open() as handle:
            rows.extend(csv.DictReader(handle))
    for row in rows:
        for key in ("seed", "dimension", "N_train", "M"):
            row[key] = int(row[key])
        for key in ("valid_error", "test_error", "pd_violation_rate"):
            row[key] = float(row[key])
        if row["estimator"] == "prewavelet":
            row["config"] = f"level={row['level']}"
        elif row["estimator"] == "nadaraya_watson":
            row["config"] = f"bandwidth={row['bandwidth']}"
        else:
            row["config"] = f"width={row['width']},s_ratio={row['s_ratio']}"
    return rows


def write_csv(path: Path, rows: list) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def select(rows: list) -> dict:
    """For each (estimator, dimension, N), the configuration with the smallest mean validation error."""
    cells = defaultdict(lambda: defaultdict(list))
    for row in rows:
        cells[(row["estimator"], row["dimension"], row["N_train"])][row["config"]].append(row)
    selected = {}
    for cell, configs in cells.items():
        best = min(configs, key=lambda name: np.mean([r["valid_error"] for r in configs[name]]))
        selected[cell] = (best, sorted(configs[best], key=lambda r: r["seed"]), configs)
    return selected


def rate(n_train: np.ndarray, m_steps: int, exponent: float) -> np.ndarray:
    points = n_train * m_steps
    return (np.log(points) / points) ** exponent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    args = parser.parse_args()
    cfg: ExperimentConfig = PRESETS[args.preset]
    runs = args.runs

    rows = load_runs(runs)
    write_csv(runs / "all_runs.csv", rows)
    selected = select(rows)

    selection_rows, summary_rows = [], []
    for (estimator, d, n_train), (best, best_rows, configs) in sorted(selected.items()):
        for name, config_rows in sorted(configs.items()):
            selection_rows.append(
                {
                    "estimator": estimator, "dimension": d, "N_train": n_train, "config": name,
                    "selected": int(name == best), "n_seeds": len(config_rows),
                    "mean_valid_error": np.mean([r["valid_error"] for r in config_rows]),
                    "mean_test_error": np.mean([r["test_error"] for r in config_rows]),
                }
            )
        test = np.array([r["test_error"] for r in best_rows])
        n_seeds = len(test)
        # Same interval as Zhao, Liu and Hoffmann: mean +/- t_{0.975}(n - 1) * sd / sqrt(n).
        half = student_t_quantile(0.975, n_seeds - 1) * test.std(ddof=1) / math.sqrt(n_seeds) if n_seeds > 1 else float("nan")
        effective_delta = math.log(cfg.m_steps) / math.log(n_train)
        low, high = cfg.window(d)
        summary_rows.append(
            {
                "estimator": estimator, "dimension": d, "N_train": n_train, "M": cfg.m_steps, "config": best,
                "n_seeds": n_seeds, "mean_test_error": test.mean(), "sd_test_error": test.std(ddof=1) if n_seeds > 1 else float("nan"),
                "ci_low": test.mean() - half, "ci_high": test.mean() + half,
                "mean_valid_error": np.mean([r["valid_error"] for r in best_rows]),
                "mean_pd_violation_rate": np.mean([r["pd_violation_rate"] for r in best_rows]),
                "effective_delta": effective_delta, "in_window": int(low <= effective_delta < high),
            }
        )
    write_csv(runs / "selected_hyperparameters.csv", selection_rows)
    write_csv(runs / "summary.csv", summary_rows)

    # Empirical exponent: regression of log(mean risk) on log(NM / log(NM)), bootstrap over the seeds.
    exponent = cfg.rate_exponent()
    slope_rows = []
    rng = np.random.default_rng(0)
    series = defaultdict(dict)
    for (estimator, d, n_train), (_, best_rows, _) in selected.items():
        series[(estimator, d)][n_train] = np.array([r["test_error"] for r in best_rows])
    for (estimator, d), by_n in sorted(series.items()):
        sizes = np.array(sorted(by_n))
        if len(sizes) < 3:
            continue
        n_seeds = min(len(by_n[n]) for n in sizes)
        errors = np.stack([by_n[n][:n_seeds] for n in sizes])  # [n_sizes, n_seeds]
        abscissa = np.log(sizes * cfg.m_steps / np.log(sizes * cfg.m_steps))
        slope = np.polyfit(abscissa, np.log(errors.mean(axis=1)), 1)[0]
        draws = []
        for _ in range(N_BOOTSTRAP):
            sample = errors[:, rng.integers(0, n_seeds, size=n_seeds)].mean(axis=1)
            if np.all(sample > 0):
                draws.append(np.polyfit(abscissa, np.log(sample), 1)[0])
        slope_rows.append(
            {
                "estimator": estimator, "dimension": d, "n_sizes": len(sizes), "n_seeds": n_seeds,
                "slope": slope, "ci_low": np.percentile(draws, 2.5), "ci_high": np.percentile(draws, 97.5),
                "theoretical_slope": -exponent,
            }
        )
    write_csv(runs / "slopes.csv", slope_rows)

    # Figure: one panel per dimension, risk against N, with the rate of the theorem as a reference line.
    dims = sorted({d for (_, d, _) in selected})
    fig, axes = plt.subplots(1, len(dims), figsize=(4.6 * len(dims), 4.0), squeeze=False)
    for axis, d in zip(axes[0], dims):
        for estimator in LABELS:
            points = sorted((r for r in summary_rows if r["estimator"] == estimator and r["dimension"] == d), key=lambda r: r["N_train"])
            if not points:
                continue
            sizes = np.array([p["N_train"] for p in points], dtype=float)
            means = np.array([p["mean_test_error"] for p in points])
            lower = np.clip(means - np.array([p["ci_low"] for p in points]), 0.0, None)
            upper = np.clip(np.array([p["ci_high"] for p in points]) - means, 0.0, None)
            line = axis.errorbar(sizes, means, yerr=np.nan_to_num(np.stack([lower, upper])), marker=MARKERS[estimator], capsize=3, label=LABELS[estimator])
            if estimator == "nn_spd":
                outside = np.array([not p["in_window"] for p in points])
                if outside.any():
                    axis.plot(sizes[outside], means[outside], linestyle="none", marker="o", markerfacecolor="white", markeredgecolor=line[0].get_color(), zorder=5, label="outside the admissible window")
                reference = rate(sizes, cfg.m_steps, exponent)
                axis.plot(sizes, means[0] * reference / reference[0], "k--", label=f"rate, exponent {exponent:.2f}")
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xlabel("number of paths $N$")
        axis.set_ylabel("estimation risk")
        axis.set_title(f"$d = {d}$")
        axis.grid(True, which="both", alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    (runs / "figures").mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(runs / "figures" / f"convergence.{extension}", dpi=200)
    print(f"{len(rows)} runs, {len(summary_rows)} cells summarized in {runs}")
    for row in slope_rows:
        print(f"{row['estimator']} d={row['dimension']}: slope {row['slope']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}], theory {row['theoretical_slope']:.3f}")


if __name__ == "__main__":
    main()
