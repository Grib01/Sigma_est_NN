"""The diffusion coefficient of the study: the identity plus a few localized rank-one bumps.

a(x) = I_d + sum_k c_k phi_k(x) u_k u_k^T, where phi_k is a product of cardinal B-splines of
degree m + 1 on the dyadic grid of Q, in one or two coordinates, with maximum 1.
"""
from __future__ import annotations

import math

import numpy as np
import torch

ACTIVE_COORDINATES = (1, 1, 1, 1, 2, 2)
LEVELS = (4, 5)
CENTER_RANGE = (-1.5, 2.0)


def cardinal_bspline(u: torch.Tensor, degree: int) -> torch.Tensor:
    """Cardinal B-spline of the given degree, supported on [0, degree + 1]. Use float64."""
    out = torch.zeros_like(u)
    for k in range(degree + 2):
        out = out + ((-1) ** k) * math.comb(degree + 1, k) * torch.clamp(u - k, min=0.0) ** degree
    out = out / math.factorial(degree)
    inside = (u > 0.0) & (u < degree + 1.0)
    return torch.where(inside, out, torch.zeros_like(out))


class Coefficient:
    def __init__(
        self,
        d: int,
        smoothness: int,
        q_half_width: float,
        seed: int,
        device: torch.device,
        amplitudes: tuple,
        random_signs: bool,
    ) -> None:
        if len(amplitudes) != len(ACTIVE_COORDINATES):
            raise ValueError(f"Expected {len(ACTIVE_COORDINATES)} amplitudes.")
        self.d = d
        self.degree = smoothness + 1
        self.q_half_width = q_half_width
        self.device = device
        rng = np.random.default_rng(seed)
        n_bumps = len(amplitudes)
        peak = cardinal_bspline(torch.tensor([(self.degree + 1) / 2.0], dtype=torch.float64), self.degree).item()

        signs = rng.choice([-1.0, 1.0], size=n_bumps)
        if not random_signs:
            signs = np.ones(n_bumps)
        directions = rng.normal(size=(n_bumps, d))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        self.bumps = []
        for k in range(n_bumps):
            level = int(rng.choice(LEVELS))
            n_active = min(ACTIVE_COORDINATES[k], d)
            coords = sorted(int(c) for c in rng.choice(d, size=n_active, replace=False))
            centers = rng.uniform(CENTER_RANGE[0], CENTER_RANGE[1], size=n_active)
            # Integer shifts keep the knots on the dyadic grid of level `level`.
            shifts = [
                int(round(2**level * (c + q_half_width) / (2.0 * q_half_width) - (self.degree + 1) / 2.0))
                for c in centers
            ]
            self.bumps.append({"level": level, "coords": coords, "shifts": shifts, "amplitude": float(signs[k] * amplitudes[k])})

        self.peak = peak
        self.directions = torch.tensor(directions, dtype=torch.float64, device=device)
        self.amplitudes = torch.tensor([b["amplitude"] for b in self.bumps], dtype=torch.float64, device=device)

    @classmethod
    def from_config(cls, cfg, d: int, device: torch.device) -> "Coefficient":
        return cls(d, cfg.smoothness, cfg.q_half_width, cfg.coefficient_seed, device, cfg.amplitudes, cfg.random_signs)

    @property
    def n_bumps(self) -> int:
        return len(self.bumps)

    def phi(self, x: torch.Tensor) -> torch.Tensor:
        """Bump profiles phi_k(x), shape [..., n_bumps], computed in float64."""
        t = (x.to(torch.float64) + self.q_half_width) / (2.0 * self.q_half_width)
        columns = []
        for bump in self.bumps:
            value = torch.ones(x.shape[:-1], dtype=torch.float64, device=x.device)
            for coord, shift in zip(bump["coords"], bump["shifts"]):
                value = value * cardinal_bspline(2 ** bump["level"] * t[..., coord] - shift, self.degree) / self.peak
            columns.append(value)
        return torch.stack(columns, dim=-1)

    def a_from_phi(self, phi: torch.Tensor) -> torch.Tensor:
        """a = I + U^T diag(c * phi) U, in the dtype of `phi`."""
        directions = self.directions.to(phi.dtype)
        weights = phi * self.amplitudes.to(phi.dtype)
        eye = torch.eye(self.d, dtype=phi.dtype, device=phi.device)
        return eye + torch.einsum("...k,ki,kj->...ij", weights, directions, directions)

    def a(self, x: torch.Tensor) -> torch.Tensor:
        return self.a_from_phi(self.phi(x))

    def sigma(self, x: torch.Tensor) -> torch.Tensor:
        """A square root of a. The law of the process depends on sigma only through a."""
        return torch.linalg.cholesky(self.a(x))

    @staticmethod
    def drift(x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(1.0 - x)

    def describe(self) -> dict:
        return {
            "d": self.d,
            "spline_degree": self.degree,
            "q_half_width": self.q_half_width,
            "bumps": self.bumps,
            "directions": self.directions.cpu().tolist(),
        }
