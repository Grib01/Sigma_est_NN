from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .plotting import CORNELIAN_COLOR, plot_prediction_1d
from .sde import DiffusionStudySpec

Array = np.ndarray


def _as_1d_array(x: Array) -> Array:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0]
    if arr.ndim != 1:
        raise ValueError("Expected a one-dimensional array or an (n, 1) array.")
    return arr


def _safe_log(value: int) -> float:
    return float(max(np.log(max(int(value), 2)), 1.0))


@dataclass(frozen=True)
class AdaptiveSplineRidgeConfig:
    """Configuration for the 1D spline ridge estimator of Ella-Mintsa (2024).

    The spline family matches the paper's adaptive cubic B-spline setup. The interval
    radius remains configurable so downstream runners can choose the benchmark domain,
    while the penalty formulas follow the paper's compact and non-compact variants.
    """

    interval_radius: float = 3.0
    degree: int = 3
    k_values: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    penalty_kappa: float = 4.0
    selection_variant: str = "repeated_compact"

    def validate(self) -> None:
        if self.interval_radius <= 0.0:
            raise ValueError("interval_radius must be positive.")
        if self.degree < 0:
            raise ValueError("degree must be non-negative.")
        if not self.k_values:
            raise ValueError("k_values must not be empty.")
        if any(k <= 0 for k in self.k_values):
            raise ValueError("All k_values must be strictly positive.")
        if self.penalty_kappa < 0.0:
            raise ValueError("penalty_kappa must be non-negative.")
        if self.selection_variant not in {"repeated_compact", "single_path_compact", "repeated_noncompact"}:
            raise ValueError(f"Unknown selection_variant: {self.selection_variant}")

    def model_dimension(self, n_intervals: int) -> int:
        return int(n_intervals + self.degree)

    def constraint_log_term(self, *, n_paths: int, n_steps: int, n_samples: int) -> float:
        if self.selection_variant == "repeated_compact":
            return _safe_log(n_paths)
        if self.selection_variant == "single_path_compact":
            return _safe_log(n_steps)
        return _safe_log(n_paths * n_steps if n_paths > 0 and n_steps > 0 else n_samples)

    def penalty(self, n_intervals: int, *, n_paths: int, n_steps: int, n_samples: int) -> float:
        m = self.model_dimension(n_intervals)
        _ = n_samples
        if self.selection_variant == "repeated_compact":
            return self.penalty_kappa * m * _safe_log(n_paths) / max(n_paths * n_steps, 1)
        if self.selection_variant == "single_path_compact":
            return self.penalty_kappa * m * _safe_log(n_steps) / max(n_steps, 1)
        return self.penalty_kappa * m * (_safe_log(n_paths) ** 2) / max(n_paths * n_steps, 1)


@dataclass(frozen=True)
class CandidateFitRecord:
    n_intervals: int
    model_dimension: int
    fit_sample_count: int
    contrast: float
    penalty: float
    criterion: float
    radius_sq: float
    ridge_lambda: float
    constraint_active: bool


@dataclass(frozen=True)
class SplineRidgeModel1D:
    interval_radius: float
    degree: int
    n_intervals: int
    knots: Array
    coefficients: Array
    ridge_lambda: float

    def design_matrix(self, x: Array) -> Array:
        return bspline_design_matrix(x, knots=self.knots, degree=self.degree)

    def predict(self, x: Array) -> Array:
        return self.design_matrix(x) @ self.coefficients


@dataclass(frozen=True)
class AdaptiveSplineRidgeFit:
    config: AdaptiveSplineRidgeConfig
    fit_sample_count: int
    candidate_records: tuple[CandidateFitRecord, ...]
    candidate_models: tuple[SplineRidgeModel1D, ...]
    selected_index: int

    @property
    def model(self) -> SplineRidgeModel1D:
        return self.candidate_models[self.selected_index]

    @property
    def selected_record(self) -> CandidateFitRecord:
        return self.candidate_records[self.selected_index]

    def predict(self, x: Array) -> Array:
        return self.model.predict(x)

    def select(self, index: int) -> "AdaptiveSplineRidgeFit":
        if not 0 <= index < len(self.candidate_records):
            raise IndexError("selected candidate index out of range")
        return AdaptiveSplineRidgeFit(
            config=self.config,
            fit_sample_count=self.fit_sample_count,
            candidate_records=self.candidate_records,
            candidate_models=self.candidate_models,
            selected_index=int(index),
        )


def build_bspline_knots(interval_radius: float, n_intervals: int, degree: int) -> Array:
    if interval_radius <= 0.0:
        raise ValueError("interval_radius must be positive.")
    if n_intervals <= 0:
        raise ValueError("n_intervals must be positive.")
    if degree < 0:
        raise ValueError("degree must be non-negative.")

    left = np.full(degree, -interval_radius, dtype=np.float64)
    interior = np.linspace(-interval_radius, interval_radius, n_intervals + 1, dtype=np.float64)
    right = np.full(degree, interval_radius, dtype=np.float64)
    return np.concatenate([left, interior, right])


def bspline_design_matrix(x: Array, *, knots: Array, degree: int) -> Array:
    values = _as_1d_array(x)
    knots_arr = np.asarray(knots, dtype=np.float64)
    if knots_arr.ndim != 1:
        raise ValueError("knots must be one-dimensional.")
    if degree < 0:
        raise ValueError("degree must be non-negative.")

    n_basis = knots_arr.size - degree - 1
    if n_basis <= 0:
        raise ValueError("Invalid knot vector for the requested degree.")

    basis = np.zeros((n_basis, values.size), dtype=np.float64)
    for index in range(n_basis):
        left = knots_arr[index]
        right = knots_arr[index + 1]
        mask = (values >= left) & (values < right)
        if index == n_basis - 1:
            mask = mask | np.isclose(values, knots_arr[-1])
        basis[index, mask] = 1.0

    for current_degree in range(1, degree + 1):
        updated = np.zeros_like(basis)
        for index in range(n_basis):
            left_denom = knots_arr[index + current_degree] - knots_arr[index]
            if left_denom > 0.0:
                updated[index] += ((values - knots_arr[index]) / left_denom) * basis[index]

            if index + 1 < n_basis:
                right_denom = knots_arr[index + current_degree + 1] - knots_arr[index + 1]
                if right_denom > 0.0:
                    updated[index] += ((knots_arr[index + current_degree + 1] - values) / right_denom) * basis[index + 1]

        basis = updated

    return basis.T


def solve_l2_constrained_least_squares(design: Array, target: Array, radius_sq: float) -> tuple[Array, float]:
    if radius_sq <= 0.0:
        raise ValueError("radius_sq must be positive.")

    design_arr = np.asarray(design, dtype=np.float64)
    target_arr = _as_1d_array(target)
    if design_arr.ndim != 2:
        raise ValueError("design must be two-dimensional.")
    if design_arr.shape[0] != target_arr.shape[0]:
        raise ValueError("design and target must have the same number of rows.")

    coefficients_ls, *_ = np.linalg.lstsq(design_arr, target_arr, rcond=None)
    if float(np.dot(coefficients_ls, coefficients_ls)) <= radius_sq + 1e-10:
        return coefficients_ls, 0.0

    gram = design_arr.T @ design_arr
    rhs = design_arr.T @ target_arr
    identity = np.eye(gram.shape[0], dtype=np.float64)

    def solve_for_lambda(ridge_lambda: float) -> Array:
        return np.linalg.solve(gram + ridge_lambda * identity, rhs)

    lambda_low = 0.0
    lambda_high = 1.0
    coefficients_high = solve_for_lambda(lambda_high)
    while float(np.dot(coefficients_high, coefficients_high)) > radius_sq:
        lambda_high *= 2.0
        if lambda_high > 1e12:
            break
        coefficients_high = solve_for_lambda(lambda_high)

    coefficients = coefficients_high
    for _ in range(80):
        ridge_lambda = 0.5 * (lambda_low + lambda_high)
        coefficients = solve_for_lambda(ridge_lambda)
        norm_sq = float(np.dot(coefficients, coefficients))
        if abs(norm_sq - radius_sq) <= 1e-10 * max(radius_sq, 1.0):
            return coefficients, ridge_lambda
        if norm_sq > radius_sq:
            lambda_low = ridge_lambda
        else:
            lambda_high = ridge_lambda

    return coefficients, lambda_high


def fit_adaptive_spline_ridge_1d(
    x_train: Array,
    target_train: Array,
    *,
    n_paths: int,
    n_steps: int,
    config: AdaptiveSplineRidgeConfig,
) -> AdaptiveSplineRidgeFit:
    config.validate()
    x_values = _as_1d_array(x_train)
    y_values = _as_1d_array(target_train)
    if x_values.shape[0] != y_values.shape[0]:
        raise ValueError("x_train and target_train must have the same number of rows.")
    if x_values.shape[0] == 0:
        raise ValueError("Training data must not be empty.")

    fit_mask = np.abs(x_values) <= config.interval_radius
    x_fit = x_values[fit_mask]
    y_fit = y_values[fit_mask]
    if x_fit.shape[0] == 0:
        raise ValueError("No training samples fall inside the spline estimation interval.")

    candidate_records: list[CandidateFitRecord] = []
    candidate_models: list[SplineRidgeModel1D] = []
    best_index = -1
    best_criterion = float("inf")
    n_samples = int(x_fit.shape[0])
    log_term = config.constraint_log_term(n_paths=n_paths, n_steps=n_steps, n_samples=n_samples)

    for n_intervals in config.k_values:
        knots = build_bspline_knots(config.interval_radius, n_intervals=n_intervals, degree=config.degree)
        design = bspline_design_matrix(x_fit, knots=knots, degree=config.degree)
        model_dimension = config.model_dimension(n_intervals)
        radius_sq = model_dimension * log_term
        coefficients, ridge_lambda = solve_l2_constrained_least_squares(design, y_fit, radius_sq=radius_sq)
        residuals = y_fit - design @ coefficients
        contrast = float(np.mean(residuals**2))
        penalty = float(config.penalty(n_intervals, n_paths=n_paths, n_steps=n_steps, n_samples=n_samples))
        criterion = contrast + penalty
        candidate_model = SplineRidgeModel1D(
            interval_radius=config.interval_radius,
            degree=config.degree,
            n_intervals=int(n_intervals),
            knots=knots,
            coefficients=coefficients,
            ridge_lambda=float(ridge_lambda),
        )
        candidate_records.append(
            CandidateFitRecord(
                n_intervals=int(n_intervals),
                model_dimension=model_dimension,
                fit_sample_count=n_samples,
                contrast=contrast,
                penalty=penalty,
                criterion=criterion,
                radius_sq=float(radius_sq),
                ridge_lambda=float(ridge_lambda),
                constraint_active=bool(ridge_lambda > 0.0),
            )
        )
        candidate_models.append(candidate_model)
        if criterion < best_criterion:
            best_criterion = criterion
            best_index = len(candidate_records) - 1

    if best_index < 0:
        raise RuntimeError("Failed to fit any spline ridge candidate.")

    return AdaptiveSplineRidgeFit(
        config=config,
        fit_sample_count=n_samples,
        candidate_records=tuple(candidate_records),
        candidate_models=tuple(candidate_models),
        selected_index=best_index,
    )


def predict_ridge_diffusion_matrix_1d(fitted: AdaptiveSplineRidgeFit, x: Array) -> Array:
    pred = fitted.predict(x)
    return pred[:, None, None]


def plot_ridge_prediction_1d(
    fitted: AdaptiveSplineRidgeFit,
    study_spec: DiffusionStudySpec,
    *,
    grid_min: float,
    grid_max: float,
    n_grid: int,
    save_path: Path,
    y_limits: tuple[float, float] | None = None,
    y_ticks: Array | None = None,
) -> None:
    if study_spec.d != 1:
        raise ValueError("plot_ridge_prediction_1d is only implemented for d=1.")
    if n_grid < 2:
        raise ValueError("n_grid must be at least 2.")

    grid = np.linspace(grid_min, grid_max, n_grid, dtype=np.float64).reshape(-1, 1)
    true_vals = study_spec.diffusion_matrix(grid)
    pred_vals = predict_ridge_diffusion_matrix_1d(fitted, grid)
    plot_prediction_1d(
        grid,
        true_vals,
        pred_vals,
        save_path,
        pred_color=CORNELIAN_COLOR,
        pred_label="Ridge",
        y_limits=y_limits,
        y_ticks=y_ticks,
    )
