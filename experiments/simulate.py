"""Euler-Maruyama simulation of the paths, in float64, on a grid finer than the observation grid."""
from __future__ import annotations

import math
from typing import Callable

import torch


def euler_paths(
    x0: torch.Tensor,
    drift: Callable[[torch.Tensor], torch.Tensor],
    sigma: Callable[[torch.Tensor], torch.Tensor],
    horizon: float,
    m_steps: int,
    substeps: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Paths observed at t_n = n * horizon / m_steps, shape [n_paths, m_steps + 1, d], float32.

    `x0` is float64, shape [n_paths, d]. The scheme uses the step horizon / (m_steps * substeps).
    """
    if x0.dtype != torch.float64:
        raise ValueError("x0 must be float64.")
    n_paths, d = x0.shape
    dt = horizon / (m_steps * substeps)
    sqrt_dt = math.sqrt(dt)
    x = x0.clone()
    out = torch.empty((n_paths, m_steps + 1, d), dtype=torch.float32, device=x0.device)
    out[:, 0] = x.to(torch.float32)
    for n in range(m_steps):
        for _ in range(substeps):
            dw = sqrt_dt * torch.randn((n_paths, d), dtype=torch.float64, device=x0.device, generator=generator)
            x = x + drift(x) * dt + torch.einsum("nij,nj->ni", sigma(x), dw)
        out[:, n + 1] = x.to(torch.float32)
    return out
