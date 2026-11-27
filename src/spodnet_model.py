from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn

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


class IdentitySpodNetDiffusionNet(nn.Module):
    """SpodNet map from state features to SPD matrices."""

    def __init__(
        self,
        d: int,
        hidden_dims: list[int],
        zeta: float | None = None,
        eps: float | None = None,
        n_layers: int = 1,
        init_matrix: str = "identity",
        initial_matrix: torch.Tensor | None = None,
        activation: str = "tanh",
        weight_sparsity: float = 0.0,
        mask_seed: int | None = None,
    ) -> None:
        super().__init__()
        if d < 1:
            raise ValueError("d must be at least 1.")
        if n_layers < 1:
            raise ValueError("n_layers must be at least 1.")

        self.d = d
        self.n_layers = n_layers
        self.zeta = (1.0 / d) if zeta is None else float(zeta)
        self.eps = (1e-4 if d <= 10 else 5e-2) if eps is None else float(eps)
        self.init_matrix = str(init_matrix)
        self.activation = normalize_activation(activation)
        self.weight_sparsity = validate_sparsity(weight_sparsity)
        self.mask_seed = mask_seed
        if self.zeta <= 0.0:
            raise ValueError("zeta must be positive.")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive.")
        if self.init_matrix not in {"identity", "bracket"}:
            raise ValueError("init_matrix must be either 'identity' or 'bracket'.")
        mask_generator = make_mask_generator(self.weight_sparsity, mask_seed)

        initial_theta = self._resolve_initial_matrix(d, initial_matrix)
        initial_theta_inv = torch.linalg.inv(initial_theta)
        self.register_buffer("initial_theta", initial_theta, persistent=True)
        self.register_buffer("initial_theta_inv", initial_theta_inv, persistent=True)

        layers = []
        sizes = [d] + hidden_dims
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

        feature_dim = hidden_dims[-1] if hidden_dims else d
        f_input_dim = feature_dim + d
        g_input_dim = feature_dim + 2
        f_output_dim = max(d - 1, 1)

        self.f_heads = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        make_linear(
                            f_input_dim,
                            f_output_dim,
                            sparsity=self.weight_sparsity,
                            mask_generator=mask_generator,
                        )
                        for _ in range(d)
                    ]
                )
                for _ in range(n_layers)
            ]
        )
        self.g_heads = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        self._make_g_head(
                            g_input_dim,
                            sparsity=self.weight_sparsity,
                            mask_generator=mask_generator,
                        )
                        for _ in range(d)
                    ]
                )
                for _ in range(n_layers)
            ]
        )

        for column_index in range(d):
            perm = [index for index in range(d) if index != column_index] + [column_index]
            inverse_perm = [0] * d
            for new_index, old_index in enumerate(perm):
                inverse_perm[old_index] = new_index
            self.register_buffer(
                f"_perm_{column_index}",
                torch.as_tensor(perm, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                f"_inverse_perm_{column_index}",
                torch.as_tensor(inverse_perm, dtype=torch.long),
                persistent=False,
            )

    @staticmethod
    def _make_g_head(
        input_dim: int,
        *,
        sparsity: float,
        mask_generator: torch.Generator | None,
    ) -> nn.Module:
        head = nn.Sequential(
            make_linear(input_dim, 3, sparsity=sparsity, mask_generator=mask_generator),
            nn.ReLU(),
            make_linear(3, 3, sparsity=sparsity, mask_generator=mask_generator),
            nn.ReLU(),
            make_linear(3, 1, sparsity=sparsity, mask_generator=mask_generator),
        )
        nn.init.constant_(head[-1].bias, 1.0)
        return head

    @staticmethod
    def _resolve_initial_matrix(d: int, initial_matrix: torch.Tensor | None) -> torch.Tensor:
        if initial_matrix is None:
            return torch.eye(d, dtype=torch.float32)

        initial_theta = torch.as_tensor(initial_matrix, dtype=torch.float32).detach().clone()
        if initial_theta.shape != (d, d):
            raise ValueError(f"initial_matrix must have shape ({d}, {d}).")
        if not torch.isfinite(initial_theta).all():
            raise ValueError("initial_matrix must contain only finite values.")
        initial_theta = 0.5 * (initial_theta + initial_theta.transpose(0, 1))
        try:
            torch.linalg.cholesky(initial_theta)
        except RuntimeError as exc:
            raise ValueError("initial_matrix must be symmetric positive definite.") from exc
        return initial_theta

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.backbone.layers) == 0:
            return x
        return self.backbone(x)

    def _perm(self, column_index: int) -> torch.Tensor:
        return getattr(self, f"_perm_{column_index}")

    def _inverse_perm(self, column_index: int) -> torch.Tensor:
        return getattr(self, f"_inverse_perm_{column_index}")

    def _spodnet_column_update(
        self,
        theta: torch.Tensor,
        theta_inv: torch.Tensor,
        features: torch.Tensor,
        *,
        layer_index: int,
        column_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = theta.shape[0]
        block_size = self.d - 1
        perm = self._perm(column_index)
        inverse_perm = self._inverse_perm(column_index)

        theta_perm = theta.index_select(1, perm).index_select(2, perm)
        theta_inv_perm = theta_inv.index_select(1, perm).index_select(2, perm)

        theta11 = theta_perm[:, :block_size, :block_size]
        theta12_current = theta_perm[:, :block_size, block_size]
        theta22_current = theta_perm[:, block_size, block_size : block_size + 1]

        if block_size == 0:
            u = theta.new_empty((batch_size, 0, 1))
            quad = theta.new_zeros((batch_size, 1, 1))
        else:
            w11 = theta_inv_perm[:, :block_size, :block_size]
            w12 = theta_inv_perm[:, :block_size, block_size : block_size + 1]
            w22 = theta_inv_perm[:, block_size : block_size + 1, block_size : block_size + 1]
            theta11_inv = w11 - torch.bmm(w12, w12.transpose(1, 2)) / w22.clamp_min(self.eps)

            f_input = torch.cat([features, theta12_current, theta22_current], dim=1)
            z = self.f_heads[layer_index][column_index](f_input)[:, :block_size].unsqueeze(-1)
            quad_raw = torch.bmm(z.transpose(1, 2), torch.bmm(theta11_inv, z)).clamp_min(0.0)
            scale = torch.minimum(
                torch.ones_like(quad_raw),
                torch.sqrt(torch.as_tensor(self.zeta, dtype=theta.dtype, device=theta.device) / (quad_raw + 1e-12)),
            )
            u = z * scale
            quad = torch.bmm(u.transpose(1, 2), torch.bmm(theta11_inv, u)).clamp_min(0.0)

        g_input = torch.cat([features, theta22_current, quad.reshape(batch_size, 1)], dim=1)
        v = torch.abs(self.g_heads[layer_index][column_index](g_input)).reshape(batch_size, 1, 1) + self.eps
        bottom_right = v + quad

        if block_size == 0:
            theta_updated_perm = bottom_right
            theta_inv_updated_perm = 1.0 / v
        else:
            top = torch.cat([theta11, u], dim=2)
            bottom = torch.cat([u.transpose(1, 2), bottom_right], dim=2)
            theta_updated_perm = torch.cat([top, bottom], dim=1)

            theta11_inv_u = torch.bmm(theta11_inv, u)
            w_top_left = theta11_inv + torch.bmm(theta11_inv_u, theta11_inv_u.transpose(1, 2)) / v
            w_top_right = -theta11_inv_u / v
            w_bottom_left = w_top_right.transpose(1, 2)
            w_bottom_right = 1.0 / v
            w_top = torch.cat([w_top_left, w_top_right], dim=2)
            w_bottom = torch.cat([w_bottom_left, w_bottom_right], dim=2)
            theta_inv_updated_perm = torch.cat([w_top, w_bottom], dim=1)

        theta_updated = theta_updated_perm.index_select(1, inverse_perm).index_select(2, inverse_perm)
        theta_inv_updated = theta_inv_updated_perm.index_select(1, inverse_perm).index_select(2, inverse_perm)
        theta_updated = 0.5 * (theta_updated + theta_updated.transpose(1, 2))
        theta_inv_updated = 0.5 * (theta_inv_updated + theta_inv_updated.transpose(1, 2))
        return theta_updated, theta_inv_updated

    def forward_with_inverse(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.device.type in {"cpu", "cuda"}:
            autocast_disabled = torch.autocast(device_type=x.device.type, enabled=False)
        else:
            autocast_disabled = nullcontext()

        with autocast_disabled:
            x = x.to(dtype=torch.float32)
            features = self._features(x)
            batch_size = x.shape[0]
            theta = self.initial_theta.to(dtype=torch.float32, device=x.device).expand(batch_size, -1, -1).clone()
            theta_inv = self.initial_theta_inv.to(dtype=torch.float32, device=x.device).expand(batch_size, -1, -1).clone()

            for layer_index in range(self.n_layers):
                for column_index in range(self.d):
                    theta, theta_inv = self._spodnet_column_update(
                        theta,
                        theta_inv,
                        features,
                        layer_index=layer_index,
                        column_index=column_index,
                    )

        return theta, theta_inv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        theta, _ = self.forward_with_inverse(x)
        return theta

    def active_parameter_count(self) -> int:
        return count_active_parameters(self)

    def total_parameter_count(self) -> int:
        return count_total_parameters(self)


SchurComplementDiffusionNet = IdentitySpodNetDiffusionNet
