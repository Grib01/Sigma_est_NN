"""Kernel baseline: the Nadaraya-Watson estimator of the diffusion coefficient,

    a_hat(x) = sum_{i,n} K_h(X^i_{t_n} - x) Y^i_n / sum_{i,n} K_h(X^i_{t_n} - x),

with a Gaussian kernel of bandwidth h. It is a weighted mean of the labels, which are positive
semidefinite, so it is positive semidefinite by construction.

The exact estimator costs (number of evaluation points) x (number of training points). Its risk is
therefore estimated on a random subset of the validation and test points in Q, fixed for each seed.
All the bandwidths are evaluated together from one matrix of squared distances.
"""
from __future__ import annotations

import time

import torch

from .config import ExperimentConfig
from .coefficient import Coefficient
from .stacked import DimensionData, stable_seed

PAIRS_PER_CHUNK = 60_000_000  # entries of the distance matrix held at once


def nadaraya_watson(train_points: torch.Tensor, labels: torch.Tensor, eval_points: torch.Tensor, bandwidths: list) -> torch.Tensor:
    """Predictions for every bandwidth: [n_bandwidths, n_eval, labels.shape[1]], float32."""
    mean_label = labels.mean(dim=0, keepdim=True)
    train_norm = train_points.pow(2).sum(dim=1)
    chunk = max(1, PAIRS_PER_CHUNK // max(train_points.shape[0], 1))
    out = torch.empty((len(bandwidths), eval_points.shape[0], labels.shape[1]), dtype=torch.float32, device=eval_points.device)
    for start in range(0, eval_points.shape[0], chunk):
        x = eval_points[start : start + chunk]
        sq_dist = (x.pow(2).sum(dim=1)[:, None] + train_norm[None, :] - 2.0 * x @ train_points.T).clamp(min=0.0)
        for index, bandwidth in enumerate(bandwidths):
            weights = torch.exp(-sq_dist / (2.0 * bandwidth**2))
            total = weights.sum(dim=1, keepdim=True)
            prediction = weights @ labels / total.clamp(min=1e-30)
            # No training point within reach of the kernel: fall back to the mean label.
            out[index, start : start + chunk] = torch.where(total > 1e-30, prediction, mean_label)
    return out


def _subset(points: torch.Tensor, phi: torch.Tensor, in_q: torch.Tensor, n_keep: int, seed: int) -> tuple:
    inside = torch.nonzero(in_q, as_tuple=False)[:, 0]
    generator = torch.Generator().manual_seed(seed)
    chosen = inside[torch.randperm(inside.shape[0], generator=generator)[:n_keep].to(inside.device)]
    return points[chosen], phi[chosen], float(in_q.float().mean())


@torch.no_grad()
def run_nadaraya_watson(cfg: ExperimentConfig, coef: Coefficient, data: DimensionData, d: int, n_train: int) -> list:
    """One row per (seed, bandwidth)."""
    bandwidths = list(cfg.nw_bandwidths)
    rows = []
    for seed in range(cfg.n_seeds):
        start_time = time.perf_counter()
        paths = data.train[seed, :n_train]
        points = paths[:, :-1].reshape(-1, d)
        increments = (paths[:, 1:] - paths[:, :-1]).reshape(-1, d)
        inside = (points.abs() <= cfg.q_half_width).all(dim=-1)
        points, increments = points[inside], increments[inside]
        labels = (increments[:, :, None] * increments[:, None, :] / cfg.delta).reshape(-1, d * d)

        risks = {}
        for name, eval_points, phi, in_q in (
            ("valid", data.valid_points[seed], data.valid_phi[seed], data.valid_in_q[seed]),
            ("test", data.test_points[seed], data.test_phi[seed], data.test_in_q[seed]),
        ):
            x, phi_x, frac_in_q = _subset(eval_points, phi, in_q, cfg.nw_eval_points, stable_seed(d, seed, len(name)))
            prediction = nadaraya_watson(points, labels, x, bandwidths).reshape(len(bandwidths), -1, d, d)
            truth = coef.a_from_phi(phi_x)
            # The risk counts zero outside Q: (proportion of points in Q) x (mean error on the points in Q).
            risks[name] = frac_in_q * (prediction - truth).pow(2).sum(dim=(-1, -2)).mean(dim=1)
        elapsed = time.perf_counter() - start_time
        for index, bandwidth in enumerate(bandwidths):
            rows.append(
                {
                    "estimator": "nadaraya_watson",
                    "seed": seed,
                    "dimension": d,
                    "N_train": n_train,
                    "M": cfg.m_steps,
                    "bandwidth": bandwidth,
                    "n_eval_points": cfg.nw_eval_points,
                    "valid_error": float(risks["valid"][index]),
                    "test_error": float(risks["test"][index]),
                    "pd_violation_rate": 0.0,
                    "train_frac_in_Q": float(inside.float().mean()),
                    "test_frac_in_Q": float(data.test_in_q[seed].float().mean()),
                    "time_s": elapsed,
                }
            )
    return rows
