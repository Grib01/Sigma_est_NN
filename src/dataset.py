from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

Array = np.ndarray | torch.Tensor


def _is_torch_array(x: Array) -> bool:
    return isinstance(x, torch.Tensor)


def _as_torch_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cpu")
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def _make_torch_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=str(device))
    generator.manual_seed(seed)
    return generator


def simulate_euler_paths(
    b_func: Callable[[Array], Array],
    sigma_func: Callable[[Array], Array],
    d: int,
    x0: Array,
    horizon: float,
    n_steps: int,
    n_paths: int,
    seed: int,
) -> tuple[Array, float]:
    if d < 1:
        raise ValueError("d must be positive.")
    if horizon <= 0.0:
        raise ValueError("horizon must be positive.")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1.")
    if n_paths < 1:
        raise ValueError("n_paths must be at least 1.")

    dt = horizon / n_steps

    if _is_torch_array(x0):
        x0_tensor = x0.to(dtype=torch.float32)
        device = x0_tensor.device
        generator = _make_torch_generator(device, seed)
        paths = torch.zeros((n_paths, n_steps + 1, d), device=device, dtype=x0_tensor.dtype)

        if x0_tensor.shape == (d,):
            paths[:, 0, :] = x0_tensor.reshape(1, d)
        elif x0_tensor.shape == (n_paths, d):
            paths[:, 0, :] = x0_tensor
        else:
            raise ValueError(f"x0 must have shape ({d},) or ({n_paths}, {d}).")

        sqrt_dt = math.sqrt(dt)
        for step in range(n_steps):
            xk = paths[:, step, :]
            drift = b_func(xk)
            sigma = sigma_func(xk)
            dw = sqrt_dt * torch.randn((n_paths, d), device=device, dtype=xk.dtype, generator=generator)
            diffusion = torch.einsum("nij,nj->ni", sigma, dw)
            paths[:, step + 1, :] = xk + drift * dt + diffusion

        return paths, dt

    rng = np.random.default_rng(seed)
    paths = np.zeros((n_paths, n_steps + 1, d), dtype=np.float64)

    x0_array = np.asarray(x0, dtype=np.float64)
    if x0_array.shape == (d,):
        paths[:, 0, :] = x0_array.reshape(1, d)
    elif x0_array.shape == (n_paths, d):
        paths[:, 0, :] = x0_array
    else:
        raise ValueError(f"x0 must have shape ({d},) or ({n_paths}, {d}).")

    for step in range(n_steps):
        xk = paths[:, step, :]
        drift = b_func(xk)
        sigma = sigma_func(xk)
        dw = np.sqrt(dt) * rng.normal(size=(n_paths, d))
        diffusion = np.einsum("nij,nj->ni", sigma, dw)
        paths[:, step + 1, :] = xk + drift * dt + diffusion

    return paths, dt


def build_increment_dataset(paths: Array, dt: float) -> tuple[Array, Array]:
    d = paths.shape[-1]
    x = paths[:, :-1, :].reshape(-1, d)
    delta = (paths[:, 1:, :] - paths[:, :-1, :]).reshape(-1, d)
    if _is_torch_array(paths):
        labels = torch.einsum("...i,...j->...ij", delta, delta) / dt
    else:
        labels = np.einsum("...i,...j->...ij", delta, delta) / dt
    return x, labels


def split_paths_train_test(paths: Array, train_ratio: float, seed: int) -> tuple[Array, Array]:
    n_paths = paths.shape[0]
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be in (0, 1).")

    n_train = int(train_ratio * n_paths)
    n_train = min(max(n_train, 1), n_paths - 1)
    if _is_torch_array(paths):
        generator = _make_torch_generator(paths.device, seed)
        indices = torch.randperm(n_paths, device=paths.device, generator=generator)
        return paths[indices[:n_train]], paths[indices[n_train:]]

    rng = np.random.default_rng(seed)
    indices = np.arange(n_paths)
    rng.shuffle(indices)
    return paths[indices[:n_train]], paths[indices[n_train:]]


def split_rows_train_valid(x: Array, y: Array, valid_ratio: float, seed: int) -> tuple[Array, Array, Array, Array]:
    if not 0.0 < valid_ratio < 1.0:
        raise ValueError("valid_ratio must be in (0, 1).")
    if x.shape[0] < 2:
        raise ValueError("Need at least 2 samples to create a validation split.")

    n_valid = int(valid_ratio * x.shape[0])
    n_valid = min(max(n_valid, 1), x.shape[0] - 1)
    if _is_torch_array(x):
        generator = _make_torch_generator(x.device, seed)
        indices = torch.randperm(x.shape[0], device=x.device, generator=generator)
        valid_idx = indices[:n_valid]
        train_idx = indices[n_valid:]
        return x[train_idx], y[train_idx], x[valid_idx], y[valid_idx]

    rng = np.random.default_rng(seed)
    indices = np.arange(x.shape[0])
    rng.shuffle(indices)
    valid_idx = indices[:n_valid]
    train_idx = indices[n_valid:]
    return x[train_idx], y[train_idx], x[valid_idx], y[valid_idx]


def sample_rows(x: Array, y: Array, n_keep: int, seed: int) -> tuple[Array, Array]:
    if n_keep < 1:
        raise ValueError("n_keep must be positive.")
    if n_keep >= x.shape[0]:
        return x, y

    if _is_torch_array(x):
        generator = _make_torch_generator(x.device, seed)
        indices = torch.randperm(x.shape[0], device=x.device, generator=generator)[:n_keep]
        return x[indices], y[indices]

    rng = np.random.default_rng(seed)
    indices = rng.choice(x.shape[0], size=n_keep, replace=False)
    return x[indices], y[indices]


def sample_initial_states(
    n_paths: int,
    d: int,
    dist: str,
    scale: float,
    seed: int,
    *,
    device: str | torch.device | None = None,
) -> Array:
    if scale < 0.0:
        raise ValueError("x0_scale must be non-negative.")

    if device is not None:
        torch_device = _as_torch_device(device)
        generator = _make_torch_generator(torch_device, seed)
        if dist == "zero":
            return torch.zeros((n_paths, d), device=torch_device, dtype=torch.float32)
        if dist == "gaussian":
            return scale * torch.randn((n_paths, d), device=torch_device, dtype=torch.float32, generator=generator)
        if dist == "uniform":
            return torch.empty((n_paths, d), device=torch_device, dtype=torch.float32).uniform_(  # type: ignore[call-arg]
                -scale,
                scale,
                generator=generator,
            )
        raise ValueError(f"Unknown x0_dist: {dist}")

    rng = np.random.default_rng(seed)
    if dist == "zero":
        return np.zeros((n_paths, d), dtype=np.float64)
    if dist == "gaussian":
        return scale * rng.normal(size=(n_paths, d))
    if dist == "uniform":
        return rng.uniform(-scale, scale, size=(n_paths, d))
    raise ValueError(f"Unknown x0_dist: {dist}")
