from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

Array = np.ndarray | torch.Tensor


def _is_torch_array(x: Array) -> bool:
    return isinstance(x, torch.Tensor)


def _as_batch(x: Array, d: int) -> Array:
    if _is_torch_array(x):
        arr = x.to(dtype=torch.float32)
        if arr.ndim == 1:
            return arr.reshape(1, d)
        return arr

    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, d)
    return arr


def diffusion_matrix_from_sigma(sigma_func, x: Array) -> Array:
    sigma = sigma_func(x)
    if _is_torch_array(sigma):
        return torch.einsum("nik,njk->nij", sigma, sigma)
    return np.einsum("nik,njk->nij", sigma, sigma)


def oscillatory_phi(u: Array) -> Array:
    if _is_torch_array(u):
        return 2.0 * u * torch.exp(-(u**2)) - 8.0 * u * torch.exp(-2.0 * (u**2))
    return 2.0 * u * np.exp(-(u**2)) - 8.0 * u * np.exp(-2.0 * (u**2))


@dataclass(frozen=True)
class DiffusionStudySpec:
    """Reference SDE specification used throughout the numerical study."""

    d: int
    drift_mode: str = "one_minus_x"
    alpha0: float = 1.0
    alpha: float = 3.0
    beta: float = 2.0
    nu: float = 1.0

    def drift(self, x: Array) -> Array:
        x_batch = _as_batch(x, self.d)
        if self.drift_mode == "one_minus_x":
            return 1.0 - x_batch
        if self.drift_mode == "zero":
            if _is_torch_array(x_batch):
                return torch.zeros_like(x_batch)
            return np.zeros_like(x_batch)
        if self.drift_mode == "constant_one":
            if _is_torch_array(x_batch):
                return torch.ones_like(x_batch)
            return np.ones_like(x_batch)
        raise ValueError(f"Unknown drift_mode: {self.drift_mode}")

    def profile(self, x: Array) -> Array:
        x_batch = _as_batch(x, self.d)
        if _is_torch_array(x_batch):
            summed_state = torch.sum(x_batch, dim=1)
            profile_arg = self.nu * summed_state
            return 0.5 * (1.0 + torch.tanh(profile_arg + oscillatory_phi(profile_arg)))

        summed_state = np.sum(x_batch, axis=1)
        profile_arg = self.nu * summed_state
        return 0.5 * (1.0 + np.tanh(profile_arg + oscillatory_phi(profile_arg)))

    def diffusion_matrix(self, x: Array) -> Array:
        x_batch = _as_batch(x, self.d)
        h = self.profile(x_batch)
        if _is_torch_array(x_batch):
            identity = torch.eye(self.d, device=x_batch.device, dtype=x_batch.dtype)
            ones = torch.ones((self.d, self.d), device=x_batch.device, dtype=x_batch.dtype)
            return (
                (self.alpha0 + (self.alpha - self.beta) * h)[:, None, None] * identity[None, :, :]
                + (self.beta * h)[:, None, None] * ones[None, :, :]
            )

        identity = np.eye(self.d, dtype=np.float64)
        ones = np.ones((self.d, self.d), dtype=np.float64)
        return (
            (self.alpha0 + (self.alpha - self.beta) * h)[:, None, None] * identity[None, :, :]
            + (self.beta * h)[:, None, None] * ones[None, :, :]
        )

    def sigma(self, x: Array) -> Array:
        diffusion = self.diffusion_matrix(x)
        if _is_torch_array(diffusion):
            return torch.linalg.cholesky(diffusion)
        return np.linalg.cholesky(diffusion)
