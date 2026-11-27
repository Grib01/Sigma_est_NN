from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .architecture import (
    active_parameter_count as count_active_parameters,
    make_activation,
    make_linear,
    make_mask_generator,
    normalize_activation,
    total_parameter_count as count_total_parameters,
    validate_sparsity,
)


class LayerStack(nn.Module):
    def __init__(self, layers: list[nn.Module]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class SchurComplementDiffusionNet(nn.Module):
    """SpodNet-style network that guarantees SPD outputs by construction.

    ``d`` is the output matrix dimension. ``input_dim`` defaults to ``d`` so the
    original diffusion-estimation API remains unchanged, while downstream
    conditional-covariance tasks may use a richer context vector.
    """

    def __init__(
        self,
        d: int,
        hidden_dims: list[int],
        zeta: float | None = None,
        eps: float | None = None,
        *,
        input_dim: int | None = None,
        activation: str = "tanh",
        weight_sparsity: float = 0.0,
        mask_seed: int | None = None,
    ) -> None:
        super().__init__()
        if d < 1:
            raise ValueError("d must be positive.")
        if input_dim is not None and input_dim < 1:
            raise ValueError("input_dim must be positive when provided.")

        self.d = d
        self.input_dim = d if input_dim is None else input_dim
        self.zeta = (1.0 / d) if zeta is None else zeta
        self.eps = (1e-4 if d <= 10 else 5e-2) if eps is None else eps
        self.activation = normalize_activation(activation)
        self.weight_sparsity = validate_sparsity(weight_sparsity)
        self.mask_seed = mask_seed
        mask_generator = make_mask_generator(self.weight_sparsity, mask_seed)

        layers = []
        sizes = [self.input_dim] + hidden_dims
        for in_dim, out_dim in zip(sizes[:-1], sizes[1:]):
            layers.append(
                make_linear(
                    in_dim,
                    out_dim,
                    sparsity=self.weight_sparsity,
                    mask_generator=mask_generator,
                )
            )
            layers.append(make_activation(self.activation))
        self.backbone = LayerStack(layers)

        feature_dim = hidden_dims[-1] if hidden_dims else self.input_dim
        self.v_heads = nn.ModuleList(
            [
                make_linear(
                    feature_dim,
                    1,
                    sparsity=self.weight_sparsity,
                    mask_generator=mask_generator,
                )
                for _ in range(d)
            ]
        )
        self.u_heads = nn.ModuleList(
            [
                make_linear(
                    feature_dim,
                    k,
                    sparsity=self.weight_sparsity,
                    mask_generator=mask_generator,
                )
                for k in range(1, d)
            ]
        )

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.backbone.layers) == 0:
            return x
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type in {"cpu", "cuda"}:
            autocast_disabled = torch.autocast(device_type=x.device.type, enabled=False)
        else:
            autocast_disabled = nullcontext()

        with autocast_disabled:
            # Keep the full SPD construction in float32 for numerical stability.
            x = x.to(dtype=torch.float32)
            features = self._features(x)
            batch_size = x.shape[0]

            v1 = F.softplus(self.v_heads[0](features)).reshape(batch_size, 1, 1) + self.eps
            a = v1
            w = 1.0 / v1

            for size in range(2, self.d + 1):
                u_raw = self.u_heads[size - 2](features).unsqueeze(-1)
                v = F.softplus(self.v_heads[size - 1](features)).reshape(batch_size, 1, 1) + self.eps

                wu_raw = torch.bmm(w, u_raw)
                quad_raw = torch.bmm(u_raw.transpose(1, 2), wu_raw)
                quad_raw = torch.clamp(quad_raw, min=0.0)
                # Smoothly rescale the Schur update instead of hard clipping it.
                scale = torch.rsqrt(1.0 + quad_raw / self.zeta)

                u = u_raw * scale
                wu = wu_raw * scale
                quad = quad_raw * (scale**2)

                bottom_right = v + quad
                top = torch.cat([a, u], dim=2)
                bottom = torch.cat([u.transpose(1, 2), bottom_right], dim=2)
                a = torch.cat([top, bottom], dim=1)
                a = 0.5 * (a + a.transpose(1, 2))

                if size < self.d:
                    w_top_left = w + torch.bmm(wu, wu.transpose(1, 2)) / v
                    w_top_right = -wu / v
                    w_bottom_left = w_top_right.transpose(1, 2)
                    w_bottom_right = 1.0 / v

                    w_top = torch.cat([w_top_left, w_top_right], dim=2)
                    w_bottom = torch.cat([w_bottom_left, w_bottom_right], dim=2)
                    w = torch.cat([w_top, w_bottom], dim=1)
                    w = 0.5 * (w + w.transpose(1, 2))

        return a

    def active_parameter_count(self) -> int:
        return count_active_parameters(self)

    def total_parameter_count(self) -> int:
        return count_total_parameters(self)
