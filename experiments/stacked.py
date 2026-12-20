"""Training of many small networks at once.

For one cell (dimension, N, width, estimator), the networks of all the seeds and of all the sparsity
levels are stacked: weights of shape [K, fan_out, fan_in], batches of shape [K, B, d]. Each network sees
the data of its own seed. The loss is the sum of the K losses, so the gradients, the Adam statistics and
the updates of the networks are independent of one another.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from torch import nn

from .config import ExperimentConfig
from .coefficient import Coefficient
from .simulate import euler_paths
from .spd_operator import free_symmetric, output_size, spd_operator

ESTIMATOR_IDS = {"nn_spd": 1, "nn_free": 2}
# The estimator is offset + OUTPUT_SCALE * network(x). The offset makes the initial prediction close to
# the identity, where the operator A is well conditioned (with off-diagonal entries of order one, A(h)
# is numerically singular). A fixed scale, instead of small initial output weights, keeps the weights of
# all layers of the same order, which the magnitude-based sparsity projection needs.
OUTPUT_SCALE = 0.1


def stable_seed(*values: int) -> int:
    seed = 0
    for value in values:
        seed = (seed * 1_000_003 + int(value) + 12_345) % (2**31 - 1)
    return seed


# --------------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------------
@dataclass
class DimensionData:
    """Paths of every seed for one dimension. Validation and test sets are shared by all N."""

    train: torch.Tensor  # [S, N_max, M + 1, d], float32; the first N paths are the training set of size N
    valid_points: torch.Tensor  # [S, n_valid * M, d]
    valid_phi: torch.Tensor  # [S, n_valid * M, n_bumps], the bump profiles, from which a is rebuilt
    valid_in_q: torch.Tensor  # [S, n_valid * M], bool
    test_points: torch.Tensor
    test_phi: torch.Tensor
    test_in_q: torch.Tensor


def _phi_in_chunks(coef: Coefficient, points: torch.Tensor, chunk: int = 262_144) -> torch.Tensor:
    parts = [coef.phi(points[s : s + chunk]).to(torch.float32) for s in range(0, points.shape[0], chunk)]
    return torch.cat(parts, dim=0)


def build_data(cfg: ExperimentConfig, coef: Coefficient, d: int, device: torch.device) -> DimensionData:
    n_max = max(cfg.n_train)
    fields = {name: [] for name in ("train", "vp", "vphi", "vq", "tp", "tphi", "tq")}
    for seed in range(cfg.n_seeds):
        generator = torch.Generator(device=device).manual_seed(stable_seed(d, seed, 7))
        n_total = n_max + cfg.n_valid + cfg.n_test
        x0 = torch.randn((n_total, d), dtype=torch.float64, device=device, generator=generator)
        paths = euler_paths(x0, coef.drift, coef.sigma, cfg.horizon, cfg.m_steps, cfg.substeps, generator)
        fields["train"].append(paths[:n_max])
        for prefix, block in (("v", paths[n_max : n_max + cfg.n_valid]), ("t", paths[n_max + cfg.n_valid :])):
            # The risk is a sum over t_0, ..., t_{M-1}.
            points = block[:, :-1].reshape(-1, d)
            fields[prefix + "p"].append(points)
            fields[prefix + "phi"].append(_phi_in_chunks(coef, points))
            fields[prefix + "q"].append((points.abs() <= cfg.q_half_width).all(dim=-1))
    stacked = {name: torch.stack(values) for name, values in fields.items()}
    return DimensionData(
        train=stacked["train"],
        valid_points=stacked["vp"],
        valid_phi=stacked["vphi"],
        valid_in_q=stacked["vq"],
        test_points=stacked["tp"],
        test_phi=stacked["tphi"],
        test_in_q=stacked["tq"],
    )


# --------------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------------
class StackedMLP(nn.Module):
    """K independent tanh networks of constant width, evaluated together."""

    def __init__(self, d: int, width: int, depth: int, init_seeds: list) -> None:
        super().__init__()
        sizes = [d] + [width] * depth + [output_size(d)]
        shapes = list(zip(sizes[:-1], sizes[1:]))
        n_models = len(init_seeds)
        weights = [torch.empty(n_models, fan_out, fan_in) for fan_in, fan_out in shapes]
        for k, seed in enumerate(init_seeds):
            generator = torch.Generator().manual_seed(seed)
            for layer, (fan_in, fan_out) in enumerate(shapes):
                bound = math.sqrt(6.0 / (fan_in + fan_out))  # Xavier uniform
                weights[layer][k] = (2.0 * torch.rand((fan_out, fan_in), generator=generator) - 1.0) * bound
        biases = [torch.zeros(n_models, fan_out) for _, fan_out in shapes]
        self.weights = nn.ParameterList([nn.Parameter(w) for w in weights])
        self.biases = nn.ParameterList([nn.Parameter(b) for b in biases])
        self.n_models = n_models

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [K, B, d] -> [K, B, d(d+1)/2]."""
        h = x
        last = len(self.weights) - 1
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            h = torch.baddbmm(bias[:, None, :], h, weight.transpose(1, 2))
            if layer < last:
                h = torch.tanh(h)
        return h

    def parameters_per_model(self) -> int:
        return sum(p[0].numel() for p in self.parameters())


def output_offset(estimator: str, d: int, c_stab: float, device: torch.device) -> torch.Tensor:
    """The fixed vector h_0 whose image is the identity: A(h_0) = I_d, or the diagonal of ones."""
    offset = torch.zeros(output_size(d), device=device)
    if estimator == "nn_spd":
        offset[:d] = math.log(math.expm1(1.0 - c_stab))  # softplus^{-1}(1 - c_stab)
    else:
        offset[:d] = 1.0
    return offset


def predict(model: StackedMLP, x: torch.Tensor, estimator: str, d: int, cfg: ExperimentConfig) -> torch.Tensor:
    h = output_offset(estimator, d, cfg.c_stab, x.device) + OUTPUT_SCALE * model(x / cfg.q_half_width)
    if estimator == "nn_spd":
        return spd_operator(h, d, cfg.c_stab)
    if estimator == "nn_free":
        return free_symmetric(h, d)
    raise ValueError(f"Unknown estimator: {estimator}")


def _per_model(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return values.view(-1, *([1] * (like.dim() - 1)))


@torch.no_grad()
def project_sparsity(model: StackedMLP, keep: torch.Tensor) -> None:
    """For each network, keep the `keep[k]` parameters of largest modulus and set the others to zero."""
    params = list(model.parameters())
    n_params = model.parameters_per_model()
    if bool((keep >= n_params).all()):
        return
    flat = torch.cat([p.reshape(model.n_models, -1).abs() for p in params], dim=1)
    ordered = flat.sort(dim=1, descending=True).values
    threshold = ordered.gather(1, (keep - 1).clamp(min=0)[:, None])[:, 0]
    threshold = torch.where(keep >= n_params, torch.zeros_like(threshold), threshold)
    for p in params:
        p.mul_((p.abs() >= _per_model(threshold, p)).to(p.dtype))


@torch.no_grad()
def count_nonzero(model: StackedMLP) -> torch.Tensor:
    return sum((p.reshape(model.n_models, -1) != 0).sum(dim=1) for p in model.parameters())


def clip_grad_per_model(model: StackedMLP, max_norm: float) -> None:
    params = [p for p in model.parameters() if p.grad is not None]
    squared = sum(p.grad.reshape(model.n_models, -1).pow(2).sum(dim=1) for p in params)
    scale = (max_norm / (squared.sqrt() + 1e-12)).clamp(max=1.0)
    for p in params:
        p.grad.mul_(_per_model(scale, p))


# --------------------------------------------------------------------------------------------------
# Risk
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(
    model: StackedMLP,
    estimator: str,
    d: int,
    cfg: ExperimentConfig,
    coef: Coefficient,
    points: torch.Tensor,
    phi: torch.Tensor,
    in_q: torch.Tensor,
    seed_index: torch.Tensor,
    with_pd_check: bool = False,
) -> tuple:
    """Estimation risk against the true coefficient, as in the paper:
    (1 / (n_paths * M)) * sum over the points in Q of ||prediction - a||_F^2.

    Also returns the proportion of points in Q where the prediction is not positive definite.
    """
    n_models, n_points = seed_index.shape[0], points.shape[1]
    total = torch.zeros(n_models, dtype=torch.float64, device=points.device)
    violations = torch.zeros(n_models, dtype=torch.float64, device=points.device)
    for start in range(0, n_points, cfg.eval_chunk):
        stop = start + cfg.eval_chunk
        mask = in_q[seed_index, start:stop]
        prediction = predict(model, points[seed_index, start:stop], estimator, d, cfg)
        truth = coef.a_from_phi(phi[seed_index, start:stop])
        error = (prediction - truth).pow(2).sum(dim=(-1, -2))
        total += (error * mask).sum(dim=1).to(torch.float64)
        if with_pd_check:
            info = torch.linalg.cholesky_ex(prediction).info
            violations += ((info > 0) & mask).sum(dim=1).to(torch.float64)
    n_in_q = in_q[seed_index].sum(dim=1).clamp(min=1).to(torch.float64)
    return total / n_points, violations / n_in_q


# --------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------
def train_stack(
    cfg: ExperimentConfig,
    coef: Coefficient,
    data: DimensionData,
    estimator: str,
    d: int,
    n_train: int,
    width: int,
    device: torch.device,
) -> list:
    """Trains the networks of all seeds and sparsity levels for one cell. Returns one row per network."""
    ratios = list(cfg.sparsity_ratios)
    seed_index = torch.arange(cfg.n_seeds, device=device).repeat_interleave(len(ratios))
    ratio = torch.tensor(ratios, device=device).repeat(cfg.n_seeds)
    n_models = seed_index.shape[0]
    depth = cfg.depth(d)
    estimator_id = ESTIMATOR_IDS[estimator]

    init_seeds = [
        stable_seed(d, n_train, width, round(1000 * float(ratio[k])), estimator_id, int(seed_index[k]))
        for k in range(n_models)
    ]
    model = StackedMLP(d, width, depth, init_seeds).to(device)
    n_params = model.parameters_per_model()
    keep = torch.floor(ratio * n_params).to(torch.long)
    project_sparsity(model, keep)

    params = list(model.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.5 * (1.0 + math.cos(math.pi * min(step, cfg.max_steps) / cfg.max_steps))
    )
    generator = torch.Generator(device=device).manual_seed(stable_seed(d, n_train, width, estimator_id, 999))

    best = [p.detach().clone() for p in params]
    best_valid = torch.full((n_models,), float("inf"), dtype=torch.float64, device=device)
    best_step = torch.zeros(n_models, dtype=torch.long, device=device)
    since_improvement = torch.zeros(n_models, dtype=torch.long, device=device)
    steps_run = torch.full((n_models,), cfg.max_steps, dtype=torch.long, device=device)
    active = torch.ones(n_models, dtype=torch.bool, device=device)
    rows_of_seed = seed_index[:, None]
    start_time = time.perf_counter()

    for step in range(1, cfg.max_steps + 1):
        path = torch.randint(0, n_train, (n_models, cfg.batch_size), device=device, generator=generator)
        instant = torch.randint(0, cfg.m_steps, (n_models, cfg.batch_size), device=device, generator=generator)
        x = data.train[rows_of_seed, path, instant]
        increment = data.train[rows_of_seed, path, instant + 1] - x
        mask = (x.abs() <= cfg.q_half_width).all(dim=-1).to(torch.float32)

        g = predict(model, x, estimator, d, cfg)
        # ||g - dd^T/Delta||_F^2 = ||g||_F^2 - (2/Delta) d^T g d + |d|^4/Delta^2; the last term has no gradient.
        quadratic = torch.einsum("kbi,kbij,kbj->kb", increment, g, increment)
        per_point = g.pow(2).sum(dim=(-1, -2)) - 2.0 * quadratic / cfg.delta
        loss = ((per_point * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).sum()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_per_model(model, cfg.grad_clip)
        optimizer.step()
        scheduler.step()
        project_sparsity(model, keep)

        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            valid, _ = evaluate(
                model, estimator, d, cfg, coef, data.valid_points, data.valid_phi, data.valid_in_q, seed_index
            )
            improved = active & (valid < best_valid)
            best_valid = torch.where(improved, valid, best_valid)
            best_step = torch.where(improved, torch.full_like(best_step, step), best_step)
            for kept, p in zip(best, params):
                kept[improved] = p.detach()[improved]
            since_improvement = torch.where(improved, torch.zeros_like(since_improvement), since_improvement + 1)
            stopped = active & (since_improvement >= cfg.patience)
            steps_run = torch.where(stopped, torch.full_like(steps_run, step), steps_run)
            active = active & ~stopped
            if not bool(active.any()):
                break

    with torch.no_grad():
        for kept, p in zip(best, params):
            p.copy_(kept)
    test, violation = evaluate(
        model, estimator, d, cfg, coef, data.test_points, data.test_phi, data.test_in_q, seed_index, with_pd_check=True
    )
    nonzero = count_nonzero(model)
    elapsed = time.perf_counter() - start_time

    train_in_q = (data.train[:, :n_train, :-1].abs() <= cfg.q_half_width).all(dim=-1).float().mean(dim=(1, 2))
    test_in_q = data.test_in_q.float().mean(dim=1)
    rows = []
    for k in range(n_models):
        seed = int(seed_index[k])
        rows.append(
            {
                "estimator": estimator,
                "seed": seed,
                "dimension": d,
                "N_train": n_train,
                "M": cfg.m_steps,
                "width": width,
                "depth": depth,
                "s_ratio": float(ratio[k]),
                "n_parameters": n_params,
                "n_nonzero": int(nonzero[k]),
                "valid_error": float(best_valid[k]),
                "test_error": float(test[k]),
                "best_step": int(best_step[k]),
                "steps_run": int(steps_run[k]),
                "pd_violation_rate": float(violation[k]),
                "train_frac_in_Q": float(train_in_q[seed]),
                "test_frac_in_Q": float(test_in_q[seed]),
                "time_s": elapsed,
            }
        )
    return rows
