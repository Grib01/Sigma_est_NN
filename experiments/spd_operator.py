"""The operator A of the paper, which maps a vector of size d(d+1)/2 to a positive definite matrix.

For h = (alpha_1, ..., alpha_d, xi_2, ..., xi_d), with xi_r of size r - 1, set
v_r = c_stab + softplus(alpha_r), A_1 = (v_1) and
A_r = [[A_{r-1}, xi_r], [xi_r^T, v_r + xi_r^T A_{r-1}^{-1} xi_r]].
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def output_size(d: int) -> int:
    return d * (d + 1) // 2


def _xi_slice(d: int, r: int) -> slice:
    """Position of xi_r (r = 2, ..., d) in h."""
    start = d + (r - 1) * (r - 2) // 2
    return slice(start, start + r - 1)


def spd_operator(h: torch.Tensor, d: int, c_stab: float) -> torch.Tensor:
    """A(h), shape [..., d, d], through the Cholesky factor of A.

    If C_{r-1} is the Cholesky factor of A_{r-1} and C_{r-1} y = xi_r, then row r of the Cholesky
    factor of A_r is (y^T, sqrt(v_r)): no explicit inverse is needed.
    """
    sqrt_v = torch.sqrt(c_stab + F.softplus(h[..., :d]))
    chol = sqrt_v[..., :1, None]
    for r in range(2, d + 1):
        xi = h[..., _xi_slice(d, r)]
        y = torch.linalg.solve_triangular(chol, xi[..., None], upper=False)[..., 0]
        zeros = torch.zeros(chol.shape[:-1] + (1,), dtype=h.dtype, device=h.device)
        top = torch.cat([chol, zeros], dim=-1)
        bottom = torch.cat([y, sqrt_v[..., r - 1 : r]], dim=-1)[..., None, :]
        chol = torch.cat([top, bottom], dim=-2)
    return chol @ chol.transpose(-1, -2)


def spd_operator_reference(h: torch.Tensor, d: int, c_stab: float) -> torch.Tensor:
    """A(h) written exactly as in the definition, with explicit inverses. Used by the tests."""
    v = c_stab + F.softplus(h[..., :d])
    a = v[..., :1, None]
    for r in range(2, d + 1):
        xi = h[..., _xi_slice(d, r)][..., None]
        corner = v[..., r - 1 : r, None] + xi.transpose(-1, -2) @ torch.linalg.inv(a) @ xi
        a = torch.cat([torch.cat([a, xi], dim=-1), torch.cat([xi.transpose(-1, -2), corner], dim=-1)], dim=-2)
    return a


def spd_operator_inverse(a: torch.Tensor, c_stab: float) -> torch.Tensor:
    """The vector h such that A(h) = a, for a matrix whose successive Schur complements exceed c_stab."""
    d = a.shape[-1]
    alphas, xis = [], []
    for r in range(1, d + 1):
        if r == 1:
            schur = a[..., 0, 0]
        else:
            xi = a[..., r - 1, : r - 1]
            solved = torch.linalg.solve(a[..., : r - 1, : r - 1], xi[..., None])[..., 0]
            schur = a[..., r - 1, r - 1] - (xi * solved).sum(-1)
            xis.append(xi)
        # softplus^{-1}(s) = log(expm1(s))
        alphas.append(torch.log(torch.expm1(schur - c_stab)))
    return torch.cat([torch.stack(alphas, dim=-1)] + xis, dim=-1)


def free_symmetric(h: torch.Tensor, d: int) -> torch.Tensor:
    """Unconstrained symmetric matrix with the same layout: diagonal h[:d], row r below the diagonal xi_r."""
    out = torch.diag_embed(h[..., :d])
    rows, cols = torch.tril_indices(d, d, offset=-1, device=h.device)
    lower = torch.zeros(h.shape[:-1] + (d, d), dtype=h.dtype, device=h.device)
    lower[..., rows, cols] = h[..., d:]
    return out + lower + lower.transpose(-1, -2)
