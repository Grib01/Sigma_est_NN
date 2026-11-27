from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but no CUDA device is available.")
    if resolved.type == "mps" and (
        not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available()
    ):
        raise ValueError("MPS was requested but no MPS device is available.")
    return resolved


def configure_torch_runtime(device: torch.device) -> None:
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def resolve_amp_dtype(device: torch.device, amp_dtype: str) -> torch.dtype | None:
    if amp_dtype == "none":
        return None

    if amp_dtype not in {"auto", "bf16"}:
        raise ValueError(f"Unsupported amp_dtype: {amp_dtype}")

    if device.type != "cuda":
        if amp_dtype == "bf16":
            raise ValueError("bf16 autocast is only supported on CUDA devices in this runner.")
        return None

    bf16_supported = hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
    if amp_dtype == "bf16" and not bf16_supported:
        raise ValueError("bf16 was requested but is not supported by the current CUDA device.")
    if amp_dtype == "auto" and not bf16_supported:
        return None
    return torch.bfloat16


def autocast_context(device: torch.device, amp_dtype: torch.dtype | None) -> Any:
    if amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def module_device(module: torch.nn.Module) -> torch.device:
    parameter = next(module.parameters(), None)
    if parameter is not None:
        return parameter.device

    buffer = next(module.buffers(), None)
    if buffer is not None:
        return buffer.device

    return torch.device("cpu")
