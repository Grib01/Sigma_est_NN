from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


SUPPORTED_ACTIVATIONS = ("tanh", "relu")


class Tanh(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x)


def normalize_activation(activation: str) -> str:
    normalized = activation.strip().lower()
    if normalized not in SUPPORTED_ACTIVATIONS:
        raise ValueError(f"activation must be one of {SUPPORTED_ACTIVATIONS}, got {activation!r}.")
    return normalized


def make_activation(activation: str) -> nn.Module:
    normalized = normalize_activation(activation)
    if normalized == "tanh":
        return Tanh()
    if normalized == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation: {activation}")


def validate_sparsity(sparsity: float) -> float:
    rate = float(sparsity)
    if not math.isfinite(rate):
        raise ValueError("sparsity must be finite.")
    if rate < 0.0 or rate >= 1.0:
        raise ValueError("sparsity must be in [0, 1).")
    return 0.0 if abs(rate) < 1e-12 else rate


def make_mask_generator(sparsity: float, seed: int | None) -> torch.Generator | None:
    if validate_sparsity(sparsity) == 0.0:
        return None
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0 if seed is None else int(seed))
    return generator


def _make_weight_mask(shape: torch.Size, sparsity: float, generator: torch.Generator) -> torch.Tensor:
    numel = math.prod(shape)
    n_zero = int(round(validate_sparsity(sparsity) * numel))
    mask = torch.ones(numel, dtype=torch.float32)
    if n_zero > 0:
        zero_indices = torch.randperm(numel, generator=generator)[:n_zero]
        mask[zero_indices] = 0.0
    return mask.reshape(shape)


class MaskedLinear(nn.Linear):
    """Linear layer with a fixed zero-weight mask."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        sparsity: float,
        mask_generator: torch.Generator,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.sparsity = validate_sparsity(sparsity)
        self.register_buffer(
            "weight_mask",
            _make_weight_mask(self.weight.shape, self.sparsity, mask_generator),
            persistent=True,
        )
        self.apply_mask_()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        mask = self.weight_mask.to(device=self.weight.device, dtype=self.weight.dtype)
        return F.linear(input, self.weight * mask, self.bias)

    def apply_mask_(self) -> None:
        with torch.no_grad():
            self.weight.mul_(self.weight_mask.to(device=self.weight.device, dtype=self.weight.dtype))


def make_linear(
    in_features: int,
    out_features: int,
    *,
    sparsity: float,
    mask_generator: torch.Generator | None,
    bias: bool = True,
) -> nn.Linear:
    if validate_sparsity(sparsity) == 0.0:
        return nn.Linear(in_features, out_features, bias=bias)
    if mask_generator is None:
        raise ValueError("mask_generator is required when sparsity is positive.")
    return MaskedLinear(
        in_features,
        out_features,
        bias=bias,
        sparsity=sparsity,
        mask_generator=mask_generator,
    )


def apply_sparsity_masks(module: nn.Module) -> None:
    for submodule in module.modules():
        if isinstance(submodule, MaskedLinear):
            submodule.apply_mask_()


def active_parameter_count(module: nn.Module) -> int:
    count = 0
    masked_parameter_ids: set[int] = set()
    for submodule in module.modules():
        if isinstance(submodule, MaskedLinear):
            if submodule.weight.requires_grad:
                count += int(submodule.weight_mask.sum().item())
                masked_parameter_ids.add(id(submodule.weight))
            if submodule.bias is not None and submodule.bias.requires_grad:
                count += submodule.bias.numel()
                masked_parameter_ids.add(id(submodule.bias))

    for parameter in module.parameters():
        if id(parameter) not in masked_parameter_ids and parameter.requires_grad:
            count += parameter.numel()
    return int(count)


def total_parameter_count(module: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad))
