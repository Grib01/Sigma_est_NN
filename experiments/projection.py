"""Linear baseline: least-squares projection on the prewavelets of level at most J in every coordinate.

The prewavelets psi_{l,i} with |l|_infinity <= J span V_J x ... x V_J, where V_J is the space of splines
of degree m + 1 on [0, 1] with knots at 2^{-J} Z, because W_0 + ... + W_J = V_J. A least-squares
projection depends only on the space, so it is computed here in the B-spline basis of V_J, which has
2^J + m + 1 functions per coordinate.

The labels are centred by their mean and a small ridge penalty is added, so that the prediction falls
back to the mean label in the parts of Q that the training paths do not visit.
"""
from __future__ import annotations

import time

import torch

from .config import ExperimentConfig
from .coefficient import Coefficient, cardinal_bspline
from .stacked import DimensionData

CHUNK = 8192
RIDGE = 1e-3  # relative to the mean diagonal entry of the Gram matrix


def spline_basis(points: torch.Tensor, level: int, degree: int, q_half_width: float) -> torch.Tensor:
    """Tensor product B-spline basis of V_level on Q: [n, (2^level + degree)^d], float64."""
    t = (points.to(torch.float64) + q_half_width) / (2.0 * q_half_width)
    shifts = torch.arange(-degree, 2**level, dtype=torch.float64, device=points.device)
    basis = None
    for coord in range(points.shape[-1]):
        one_dim = cardinal_bspline(2**level * t[:, coord, None] - shifts[None, :], degree)
        basis = one_dim if basis is None else (basis[:, :, None] * one_dim[:, None, :]).reshape(points.shape[0], -1)
    return basis


def _fit(points: torch.Tensor, increments: torch.Tensor, level: int, cfg: ExperimentConfig) -> tuple:
    """Returns the coefficients of the centred fit and the mean label."""
    d = points.shape[-1]
    degree = cfg.smoothness + 1
    n_basis = (2**level + degree) ** d
    inside_all = (points.abs() <= cfg.q_half_width).all(dim=-1)
    inc_all = increments[inside_all].to(torch.float64)
    mean_label = (inc_all.T @ inc_all / cfg.delta / max(inc_all.shape[0], 1)).reshape(1, d * d)
    gram = torch.zeros((n_basis, n_basis), dtype=torch.float64, device=points.device)
    moment = torch.zeros((n_basis, d * d), dtype=torch.float64, device=points.device)
    for start in range(0, points.shape[0], CHUNK):
        x = points[start : start + CHUNK]
        inc = increments[start : start + CHUNK].to(torch.float64)
        inside = (x.abs() <= cfg.q_half_width).all(dim=-1)
        basis = spline_basis(x[inside], level, degree, cfg.q_half_width)
        labels = (inc[inside, :, None] * inc[inside, None, :] / cfg.delta).reshape(-1, d * d) - mean_label
        gram += basis.T @ basis
        moment += basis.T @ labels
    ridge = RIDGE * torch.trace(gram) / n_basis
    theta = torch.linalg.solve(gram + ridge * torch.eye(n_basis, dtype=torch.float64, device=points.device), moment)
    return theta, mean_label


def _risk(fit: tuple, coef: Coefficient, points, phi, in_q, level: int, cfg: ExperimentConfig) -> tuple:
    theta, mean_label = fit
    d = points.shape[-1]
    total, violations = 0.0, 0.0
    for start in range(0, points.shape[0], CHUNK):
        x = points[start : start + CHUNK]
        inside = in_q[start : start + CHUNK]
        basis = spline_basis(x[inside], level, cfg.smoothness + 1, cfg.q_half_width)
        prediction = (basis @ theta + mean_label).reshape(-1, d, d)
        prediction = 0.5 * (prediction + prediction.transpose(-1, -2))
        truth = coef.a_from_phi(phi[start : start + CHUNK][inside].to(torch.float64))
        total += float((prediction - truth).pow(2).sum())
        violations += float((torch.linalg.cholesky_ex(prediction).info > 0).sum())
    return total / points.shape[0], violations / max(int(in_q.sum()), 1)


@torch.no_grad()
def run_projection(cfg: ExperimentConfig, coef: Coefficient, data: DimensionData, d: int, n_train: int, level: int) -> list:
    rows = []
    for seed in range(cfg.n_seeds):
        start_time = time.perf_counter()
        paths = data.train[seed, :n_train]
        points = paths[:, :-1].reshape(-1, d)
        increments = (paths[:, 1:] - paths[:, :-1]).reshape(-1, d)
        fit = _fit(points, increments, level, cfg)
        valid, _ = _risk(fit, coef, data.valid_points[seed], data.valid_phi[seed], data.valid_in_q[seed], level, cfg)
        test, violation = _risk(fit, coef, data.test_points[seed], data.test_phi[seed], data.test_in_q[seed], level, cfg)
        rows.append(
            {
                "estimator": "prewavelet",
                "seed": seed,
                "dimension": d,
                "N_train": n_train,
                "M": cfg.m_steps,
                "level": level,
                "n_parameters": fit[0].numel(),
                "n_nonzero": fit[0].numel(),
                "valid_error": valid,
                "test_error": test,
                "pd_violation_rate": violation,
                "train_frac_in_Q": float((points.abs() <= cfg.q_half_width).all(dim=-1).float().mean()),
                "test_frac_in_Q": float(data.test_in_q[seed].float().mean()),
                "time_s": time.perf_counter() - start_time,
            }
        )
    return rows
