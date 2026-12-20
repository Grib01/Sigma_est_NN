"""Experimental protocol: every number of the numerical study is set here."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    # Model: Q = [-q_half_width, q_half_width]^d, X_0 ~ N(0, I_d), b(x) = tanh(1 - x).
    dims: tuple = (2, 5, 10)
    smoothness: int = 5  # m, the same in every dimension
    q_half_width: float = 3.0
    horizon: float = 1.0
    coefficient_seed: int = 0
    amplitudes: tuple = (1.5, 1.2, 0.9, 0.6, 0.5, 0.3)  # c_k; their sum is 5, so I <= a <= 6I
    random_signs: bool = False  # every c_k is positive
    # Observation scheme: M is fixed, Delta = horizon / M.
    n_train: tuple = (128, 256, 512, 1024, 2048)
    m_steps: int = 576
    substeps: int = 10  # Euler-Maruyama runs at the step Delta / substeps
    n_valid: int = 1000
    n_test: int = 1000
    n_seeds: int = 30
    # Estimators and hyperparameter grid.
    estimators: tuple = ("nn_spd",)  # "nn_free" (no operator A) is also implemented
    widths: tuple = (16, 32)
    sparsity_ratios: tuple = (0.5, 1.0)
    c_stab: float = 0.5  # half of the ellipticity constant
    # Optimization.
    batch_size: int = 4096
    max_steps: int = 20000
    eval_every: int = 200
    patience: int = 20  # evaluations without improvement of the validation error
    lr: float = 1e-3
    grad_clip: float = 1.0
    eval_chunk: int = 16384
    # Linear baselines.
    # Projection on the prewavelets of level <= J in every coordinate: (2^J + m + 1)^d functions.
    projection_dims: tuple = (2,)
    projection_levels: tuple = (0, 1, 2, 3, 4, 5)
    # Nadaraya-Watson with a Gaussian kernel; its risk is estimated on a subset of the points.
    nw_dims: tuple = (2, 5, 10)
    nw_bandwidths: tuple = (0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
    nw_eval_points: int = 20000

    @property
    def delta(self) -> float:
        return self.horizon / self.m_steps

    def depth(self, d: int) -> int:
        """Number of hidden layers required by the main theorem."""
        m = self.smoothness
        return math.ceil(math.log2(m + 1)) + math.ceil(math.log2(d)) + 4

    def rate_exponent(self) -> float:
        m = self.smoothness
        return 2.0 * m / (2.0 * m + 1.0)

    def window(self, d: int) -> tuple:
        """Admissible exponents delta of the main theorem: [m/(m+1), delta_star)."""
        m = self.smoothness
        return m / (m + 1.0), 4.0 * m * m / (2.0 * m * (d - 1) + d - 2)

    def to_dict(self) -> dict:
        return asdict(self)


FULL = ExperimentConfig(name="full")

# One dimension, three sample sizes, three seeds: measures the run time on the target machine.
PILOT = replace(FULL, name="pilot", dims=(2,), n_train=(128, 256, 512), n_seeds=3)

# Tiny sizes: checks that every code path runs, on a CPU, in about a minute.
SMOKE = replace(
    FULL,
    name="smoke",
    dims=(2, 5),
    n_train=(16, 32),
    m_steps=24,
    substeps=2,
    n_valid=40,
    n_test=40,
    n_seeds=3,
    widths=(16,),
    batch_size=256,
    max_steps=60,
    eval_every=20,
    patience=3,
    eval_chunk=4096,
    projection_levels=(0, 1),
    nw_dims=(2, 5),
    nw_bandwidths=(0.4, 1.6),
    nw_eval_points=300,
)

# The real observation scheme (M = 576) with few paths, seeds and steps: runs on a CPU in a few minutes
# and shows whether the estimator beats the constant predictor.
LOCAL = replace(
    FULL,
    name="local",
    dims=(2,),
    n_train=(128, 512),
    n_valid=200,
    n_test=200,
    n_seeds=2,
    max_steps=6000,
    eval_every=100,
    projection_levels=(0, 1, 2, 3),
    nw_dims=(2,),
    nw_eval_points=4000,
)

PRESETS = {"full": FULL, "pilot": PILOT, "local": LOCAL, "smoke": SMOKE}
