"""Checks to run before launching the study:  python -m experiments.tests.test_checks  (or pytest)."""
from __future__ import annotations

import math

import torch

from experiments.coefficient import Coefficient
from experiments.config import FULL
from experiments.nadaraya_watson import nadaraya_watson
from experiments.projection import spline_basis
from experiments.simulate import euler_paths
from experiments.spd_operator import free_symmetric, output_size, spd_operator, spd_operator_inverse, spd_operator_reference
from experiments.stacked import StackedMLP, count_nonzero, project_sparsity

C_STAB = FULL.c_stab


def random_vector(n: int, d: int) -> torch.Tensor:
    """Vectors h whose image A(h) is well conditioned.

    With off-diagonal entries of order one, A(h) is numerically singular as soon as d is moderate: the
    corner v_r + xi_r^T A_{r-1}^{-1} xi_r grows very fast with r. The coefficients of the study have
    off-diagonal entries below 0.15.
    """
    h = torch.randn(n, output_size(d), dtype=torch.float64)
    h[:, d:] *= 0.1
    return h


def test_operator_matches_definition():
    torch.manual_seed(0)
    for d in (1, 2, 5, 10):
        h = random_vector(200, d)
        fast, reference = spd_operator(h, d, C_STAB), spd_operator_reference(h, d, C_STAB)
        assert torch.allclose(fast, reference, atol=1e-9, rtol=1e-9), d
        assert torch.allclose(fast, fast.transpose(-1, -2))


def test_operator_schur_complements_exceed_c_stab():
    torch.manual_seed(1)
    d = 6
    a = spd_operator(random_vector(500, d), d, C_STAB)
    for r in range(1, d + 1):
        block = a[:, :r, :r]
        schur = torch.linalg.det(block) / (torch.linalg.det(block[:, : r - 1, : r - 1]) if r > 1 else 1.0)
        assert bool((schur > C_STAB).all()), r
    assert bool((torch.linalg.eigvalsh(a) > 0).all())


def test_operator_inverse():
    torch.manual_seed(2)
    for d in (2, 5, 10):
        h = random_vector(100, d)
        assert torch.allclose(spd_operator_inverse(spd_operator(h, d, C_STAB), C_STAB), h, atol=1e-7)


def test_free_symmetric_layout():
    d = 4
    h = torch.arange(float(output_size(d)))
    matrix = free_symmetric(h, d)
    assert torch.equal(matrix, matrix.T)
    assert torch.equal(torch.diagonal(matrix), h[:d])
    assert torch.equal(matrix[2, :2], h[d + 1 : d + 3])  # xi_3


def test_loss_identity():
    torch.manual_seed(3)
    d, delta = 5, 0.01
    g = spd_operator(torch.randn(64, output_size(d), dtype=torch.float64), d, C_STAB)
    inc = math.sqrt(delta) * torch.randn(64, d, dtype=torch.float64)
    label = inc[:, :, None] * inc[:, None, :] / delta
    direct = (g - label).pow(2).sum(dim=(-1, -2))
    expanded = g.pow(2).sum(dim=(-1, -2)) - 2.0 * torch.einsum("bi,bij,bj->b", inc, g, inc) / delta + inc.pow(2).sum(-1) ** 2 / delta**2
    assert torch.allclose(direct, expanded, rtol=1e-10)


def test_coefficient_is_elliptic_and_bumps_are_seen():
    for d in (2, 5, 10):
        coef = Coefficient.from_config(FULL, d, torch.device("cpu"))
        x = torch.rand(20000, d, dtype=torch.float64, generator=torch.Generator().manual_seed(d)) * 6.0 - 3.0
        a = coef.a(x)
        eigenvalues = torch.linalg.eigvalsh(a)
        assert torch.allclose(a, a.transpose(-1, -2))
        assert float(eigenvalues.min()) >= 1.0 - 1e-9 and float(eigenvalues.max()) <= 1.0 + sum(FULL.amplitudes) + 1e-9, d
        phi = coef.phi(x)
        # The alternating sum of the B-spline leaves a rounding error of order 1e-13.
        assert float(phi.min()) >= -1e-10 and float(phi.max()) <= 1.0 + 1e-10
        assert bool((phi.max(dim=0).values > 0.5).all()), "a bump is never visited"


def test_simulation_with_constant_coefficient():
    """With a = I and a constant drift beta, E[Y_n] = I + Delta * beta beta^T exactly."""
    d, m_steps, n_paths = 3, 25, 40000
    beta = torch.tensor([2.0, -1.0, 0.5], dtype=torch.float64)
    eye = torch.eye(d, dtype=torch.float64)
    generator = torch.Generator().manual_seed(0)
    paths = euler_paths(
        torch.zeros(n_paths, d, dtype=torch.float64),
        lambda x: beta.expand_as(x),
        lambda x: eye.expand(x.shape[0], d, d),
        1.0, m_steps, 1, generator,
    ).to(torch.float64)
    delta = 1.0 / m_steps
    inc = paths[:, 1:] - paths[:, :-1]
    mean_label = torch.einsum("nmi,nmj->ij", inc, inc) / (inc.shape[0] * inc.shape[1] * delta)
    expected = eye + delta * torch.outer(beta, beta)
    assert float((mean_label - expected).abs().max()) < 0.02
    # The bias of the labels is of order Delta: it is visible here.
    assert float((mean_label - eye).abs().max()) > 0.1


def test_stacked_network_equals_separate_networks():
    torch.manual_seed(4)
    d, width, depth = 3, 8, 4
    model = StackedMLP(d, width, depth, [11, 22, 33])
    x = torch.randn(3, 7, d)
    stacked = model(x)
    for k in range(3):
        h = x[k]
        for layer, (weight, bias) in enumerate(zip(model.weights, model.biases)):
            h = h @ weight[k].T + bias[k]
            if layer < depth:
                h = torch.tanh(h)
        assert torch.allclose(stacked[k], h, atol=1e-6)


def test_sparsity_projection_keeps_the_requested_number():
    model = StackedMLP(3, 8, 4, [1, 2, 3, 4])
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p))
    n_params = model.parameters_per_model()
    keep = torch.tensor([n_params, n_params // 2, 10, 1])
    project_sparsity(model, keep)
    assert count_nonzero(model).tolist() == keep.tolist()


def test_spline_basis_spans_v_level():
    """2^J + degree functions per coordinate, which sum to one on Q (partition of unity)."""
    degree = FULL.smoothness + 1
    x = torch.rand(500, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(5)) * 6.0 - 3.0
    for level in (0, 1, 3):
        basis = spline_basis(x, level, degree, FULL.q_half_width)
        assert basis.shape[1] == (2**level + degree) ** 2
        assert torch.allclose(basis.sum(dim=1), torch.ones(500, dtype=torch.float64), atol=1e-8)


def test_nadaraya_watson_matches_direct_formula():
    generator = torch.Generator().manual_seed(6)
    train = torch.randn(300, 3, generator=generator)
    labels = torch.randn(300, 9, generator=generator)
    points = torch.randn(20, 3, generator=generator)
    bandwidths = [0.5, 2.0]
    fast = nadaraya_watson(train, labels, points, bandwidths)
    for index, bandwidth in enumerate(bandwidths):
        weights = torch.exp(-(points[:, None, :] - train[None, :, :]).pow(2).sum(-1) / (2.0 * bandwidth**2))
        direct = weights @ labels / weights.sum(dim=1, keepdim=True)
        assert torch.allclose(fast[index], direct, atol=1e-4)
    # Far from every training point, the estimator falls back to the mean label.
    far = nadaraya_watson(train, labels, torch.full((1, 3), 1e4), [0.5])
    assert torch.allclose(far[0, 0], labels.mean(dim=0), atol=1e-6)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} checks passed")
