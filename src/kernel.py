from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProductTriangularKernelConfig:
    c_diff: float = 1.0
    eval_chunk_size: int = 256

    def validate(self) -> None:
        if self.c_diff <= 0.0:
            raise ValueError("c_diff must be positive.")
        if self.eval_chunk_size < 1:
            raise ValueError("eval_chunk_size must be positive.")


@dataclass(frozen=True)
class RegularGridSpec:
    lower: np.ndarray
    step: float
    shape: tuple[int, ...]


def kernel_name() -> str:
    return "product_triangular_direct"


def mpra_global_bandwidth(*, n_train_queries: int, d: int, c_diff: float) -> float:
    if c_diff <= 0.0:
        raise ValueError("c_diff must be positive.")
    n_eff = max(int(n_train_queries), 2)
    return float(c_diff * (np.log(n_eff) / n_eff) ** (1.0 / (d + 4.0)))


def estimate_nw_direct(
    *,
    query_points: np.ndarray,
    sample_points: np.ndarray,
    sample_targets: np.ndarray,
    bandwidth: float,
    eval_chunk_size: int,
) -> np.ndarray:
    if bandwidth <= 0.0:
        raise ValueError("bandwidth must be positive.")
    if eval_chunk_size < 1:
        raise ValueError("eval_chunk_size must be positive.")

    flat_targets = sample_targets.reshape(sample_targets.shape[0], -1)
    estimates = np.empty((query_points.shape[0], flat_targets.shape[1]), dtype=np.float64)
    inv_bandwidth = 1.0 / float(bandwidth)
    sample_block_size = max(4096, eval_chunk_size)

    for start in range(0, query_points.shape[0], eval_chunk_size):
        stop = min(start + eval_chunk_size, query_points.shape[0])
        chunk = query_points[start:stop]
        numerator = np.zeros((chunk.shape[0], flat_targets.shape[1]), dtype=np.float64)
        normalizer = np.zeros(chunk.shape[0], dtype=np.float64)

        for sample_start in range(0, sample_points.shape[0], sample_block_size):
            sample_stop = min(sample_start + sample_block_size, sample_points.shape[0])
            sample_block = sample_points[sample_start:sample_stop]
            target_block = flat_targets[sample_start:sample_stop]
            scaled_abs = np.abs((chunk[:, None, :] - sample_block[None, :, :]) * inv_bandwidth)
            weights = np.prod(np.maximum(1.0 - scaled_abs, 0.0), axis=2)
            numerator += weights @ target_block
            normalizer += np.sum(weights, axis=1)

        estimates[start:stop] = numerator / np.maximum(normalizer, 1e-12)[:, None]

    d = sample_targets.shape[1]
    return estimates.reshape(query_points.shape[0], d, d)


def _triangular_kernel_weights(*, step: float, bandwidth: float) -> np.ndarray:
    if step <= 0.0:
        raise ValueError("step must be positive.")
    if bandwidth <= 0.0:
        raise ValueError("bandwidth must be positive.")
    radius = max(int(np.ceil(bandwidth / step)), 1)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.maximum(1.0 - np.abs(offsets * step) / bandwidth, 0.0)
    total = float(np.sum(weights))
    if total <= 0.0:
        raise ValueError("Kernel weights sum to zero.")
    return weights / total


def _build_regular_grid(
    *,
    sample_points: np.ndarray,
    query_points: np.ndarray,
    bandwidth: float,
    bins_per_bandwidth: int,
    max_grid_points_per_axis: int,
) -> RegularGridSpec:
    if bins_per_bandwidth < 1:
        raise ValueError("bins_per_bandwidth must be positive.")
    if max_grid_points_per_axis < 8:
        raise ValueError("max_grid_points_per_axis must be at least 8.")

    pooled = np.concatenate([sample_points, query_points], axis=0)
    lower = np.min(pooled, axis=0)
    upper = np.max(pooled, axis=0)
    step = max(bandwidth / float(bins_per_bandwidth), 1e-6)
    margin = bandwidth + step
    lower = lower - margin
    upper = upper + margin

    required_points = np.ceil((upper - lower) / step).astype(int) + 1
    if int(np.max(required_points)) > max_grid_points_per_axis:
        span = float(np.max(upper - lower))
        step = span / float(max_grid_points_per_axis - 1)
        step = max(step, 1e-6)

    shape = tuple(int(np.ceil((upper[axis] - lower[axis]) / step)) + 1 for axis in range(sample_points.shape[1]))
    return RegularGridSpec(lower=np.asarray(lower, dtype=np.float64), step=float(step), shape=shape)


def _deposit_linear_1d(points: np.ndarray, values: np.ndarray, grid: RegularGridSpec) -> tuple[np.ndarray, np.ndarray]:
    n_bins = grid.shape[0]
    positions = (points[:, 0] - grid.lower[0]) / grid.step
    left = np.floor(positions).astype(np.int64)
    frac = positions - left
    left = np.clip(left, 0, n_bins - 1)
    right = np.clip(left + 1, 0, n_bins - 1)

    weights_left = 1.0 - frac
    weights_right = frac
    counts = np.zeros(n_bins, dtype=np.float64)
    numerator = np.zeros((n_bins, values.shape[1]), dtype=np.float64)

    np.add.at(counts, left, weights_left)
    np.add.at(counts, right, weights_right)
    for component in range(values.shape[1]):
        component_values = values[:, component]
        np.add.at(numerator[:, component], left, weights_left * component_values)
        np.add.at(numerator[:, component], right, weights_right * component_values)
    return counts, numerator


def _deposit_bilinear_2d(points: np.ndarray, values: np.ndarray, grid: RegularGridSpec) -> tuple[np.ndarray, np.ndarray]:
    n_x, n_y = grid.shape
    positions = (points - grid.lower[None, :]) / grid.step
    left = np.floor(positions).astype(np.int64)
    frac = positions - left

    ix0 = np.clip(left[:, 0], 0, n_x - 1)
    iy0 = np.clip(left[:, 1], 0, n_y - 1)
    ix1 = np.clip(ix0 + 1, 0, n_x - 1)
    iy1 = np.clip(iy0 + 1, 0, n_y - 1)

    fx = frac[:, 0]
    fy = frac[:, 1]
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    counts = np.zeros((n_x, n_y), dtype=np.float64)
    numerator = np.zeros((n_x, n_y, values.shape[1]), dtype=np.float64)

    np.add.at(counts, (ix0, iy0), w00)
    np.add.at(counts, (ix1, iy0), w10)
    np.add.at(counts, (ix0, iy1), w01)
    np.add.at(counts, (ix1, iy1), w11)
    for component in range(values.shape[1]):
        component_values = values[:, component]
        np.add.at(numerator[:, :, component], (ix0, iy0), w00 * component_values)
        np.add.at(numerator[:, :, component], (ix1, iy0), w10 * component_values)
        np.add.at(numerator[:, :, component], (ix0, iy1), w01 * component_values)
        np.add.at(numerator[:, :, component], (ix1, iy1), w11 * component_values)
    return counts, numerator


def _convolve_1d_same(array: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    pad = len(kernel) // 2

    def convolve_line(line: np.ndarray) -> np.ndarray:
        padded = np.pad(line, (pad, pad), mode="constant")
        return np.convolve(padded, kernel, mode="valid")

    if array.ndim == 1:
        return convolve_line(array)
    output = np.empty_like(array)
    for component in range(array.shape[1]):
        output[:, component] = convolve_line(array[:, component])
    return output


def _convolve_2d_separable_same(array: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    pad = len(kernel) // 2

    def convolve_line(line: np.ndarray) -> np.ndarray:
        padded = np.pad(line, (pad, pad), mode="constant")
        return np.convolve(padded, kernel, mode="valid")

    if array.ndim == 2:
        temp = np.empty_like(array)
        for j in range(array.shape[1]):
            temp[:, j] = convolve_line(array[:, j])
        output = np.empty_like(array)
        for i in range(array.shape[0]):
            output[i, :] = convolve_line(temp[i, :])
        return output

    flat = array.reshape(array.shape[0], array.shape[1], -1)
    temp = np.empty_like(flat)
    for j in range(flat.shape[1]):
        for component in range(flat.shape[2]):
            temp[:, j, component] = convolve_line(flat[:, j, component])
    output = np.empty_like(flat)
    for i in range(flat.shape[0]):
        for component in range(flat.shape[2]):
            output[i, :, component] = convolve_line(temp[i, :, component])
    return output.reshape(array.shape)


def _interpolate_linear_1d(points: np.ndarray, grid_values: np.ndarray, grid: RegularGridSpec) -> np.ndarray:
    n_bins = grid.shape[0]
    positions = (points[:, 0] - grid.lower[0]) / grid.step
    left = np.floor(positions).astype(np.int64)
    frac = positions - left
    left = np.clip(left, 0, n_bins - 1)
    right = np.clip(left + 1, 0, n_bins - 1)
    left_values = grid_values[left]
    right_values = grid_values[right]
    if grid_values.ndim == 1:
        return (1.0 - frac) * left_values + frac * right_values
    return (1.0 - frac)[:, None] * left_values + frac[:, None] * right_values


def _interpolate_bilinear_2d(points: np.ndarray, grid_values: np.ndarray, grid: RegularGridSpec) -> np.ndarray:
    n_x, n_y = grid.shape
    positions = (points - grid.lower[None, :]) / grid.step
    left = np.floor(positions).astype(np.int64)
    frac = positions - left

    ix0 = np.clip(left[:, 0], 0, n_x - 1)
    iy0 = np.clip(left[:, 1], 0, n_y - 1)
    ix1 = np.clip(ix0 + 1, 0, n_x - 1)
    iy1 = np.clip(iy0 + 1, 0, n_y - 1)

    fx = frac[:, 0]
    fy = frac[:, 1]
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    v00 = grid_values[ix0, iy0]
    v10 = grid_values[ix1, iy0]
    v01 = grid_values[ix0, iy1]
    v11 = grid_values[ix1, iy1]
    if grid_values.ndim == 2:
        return w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11
    return w00[:, None] * v00 + w10[:, None] * v10 + w01[:, None] * v01 + w11[:, None] * v11


def estimate_nw_binned(
    *,
    query_points: np.ndarray,
    sample_points: np.ndarray,
    sample_targets: np.ndarray,
    bandwidth: float,
    bins_per_bandwidth: int,
    max_grid_points_per_axis: int,
) -> tuple[np.ndarray, dict[str, object]]:
    d = sample_points.shape[1]
    if d not in {1, 2}:
        raise ValueError("The NW convergence runner currently supports only d=1 and d=2.")

    flat_targets = sample_targets.reshape(sample_targets.shape[0], -1)
    grid = _build_regular_grid(
        sample_points=sample_points,
        query_points=query_points,
        bandwidth=bandwidth,
        bins_per_bandwidth=bins_per_bandwidth,
        max_grid_points_per_axis=max_grid_points_per_axis,
    )
    kernel = _triangular_kernel_weights(step=grid.step, bandwidth=bandwidth)

    if d == 1:
        counts_grid, numerator_grid = _deposit_linear_1d(sample_points, flat_targets, grid)
        smoothed_counts = _convolve_1d_same(counts_grid, kernel)
        smoothed_numerator = _convolve_1d_same(numerator_grid, kernel)
        denom_query = _interpolate_linear_1d(query_points, smoothed_counts, grid)
        numer_query = _interpolate_linear_1d(query_points, smoothed_numerator, grid)
    else:
        counts_grid, numerator_grid = _deposit_bilinear_2d(sample_points, flat_targets, grid)
        smoothed_counts = _convolve_2d_separable_same(counts_grid, kernel)
        smoothed_numerator = _convolve_2d_separable_same(numerator_grid, kernel)
        denom_query = _interpolate_bilinear_2d(query_points, smoothed_counts, grid)
        numer_query = _interpolate_bilinear_2d(query_points, smoothed_numerator, grid)

    estimates = numer_query / np.maximum(denom_query, 1e-12)[:, None]
    return estimates.reshape(query_points.shape[0], d, d), {
        "grid_lower": grid.lower.tolist(),
        "grid_step": float(grid.step),
        "grid_shape": [int(value) for value in grid.shape],
        "kernel_support_bins": int((len(kernel) - 1) // 2),
    }


def estimate_product_triangular_direct(
    *,
    query_points: np.ndarray,
    sample_points: np.ndarray,
    sample_targets: np.ndarray,
    d: int,
    c_diff: float,
    eval_chunk_size: int,
) -> np.ndarray:
    bandwidth = mpra_global_bandwidth(n_train_queries=sample_points.shape[0], d=d, c_diff=c_diff)
    return estimate_nw_direct(
        query_points=query_points,
        sample_points=sample_points,
        sample_targets=sample_targets,
        bandwidth=bandwidth,
        eval_chunk_size=eval_chunk_size,
    )
