from __future__ import annotations

import copy
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .architecture import apply_sparsity_masks, active_parameter_count, total_parameter_count
from .spodnet_model import IdentitySpodNetDiffusionNet
from .runtime import (
    autocast_context,
    configure_torch_runtime,
    module_device,
    resolve_amp_dtype,
    resolve_device,
)

Array = np.ndarray | torch.Tensor
DEFAULT_EVAL_BATCH_SIZE = 8192


def _is_torch_array(x: Array) -> bool:
    return isinstance(x, torch.Tensor)


def _as_float32_numpy(x: Array) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.asarray(x, dtype=np.float32)


def _to_float32_tensor(x: Array, *, device: torch.device | None = None) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device if device is not None else x.device, dtype=torch.float32)
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=device, dtype=torch.float32)


def _maybe_compile_model(model: IdentitySpodNetDiffusionNet, *, enabled: bool, device: torch.device) -> torch.nn.Module:
    if not enabled or device.type != "cuda" or not hasattr(torch, "compile"):
        return model
    return torch.compile(model, dynamic=False)


def _iterate_tensor_batches(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    batch_size: int,
    shuffle: bool,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if shuffle:
        indices = torch.randperm(x.shape[0], device=x.device)
    else:
        indices = torch.arange(x.shape[0], device=x.device)

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, x.shape[0], batch_size):
        batch_idx = indices[start : start + batch_size]
        batches.append((x.index_select(0, batch_idx), y.index_select(0, batch_idx)))
    return batches


@dataclass(frozen=True)
class TrainConfig:
    hidden_dims: tuple[int, ...] = (64, 64)
    epochs: int = 150
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 20
    min_delta: float = 0.0
    zeta: float = 1.0
    eps: float = 1e-4
    init_matrix: str = "identity"
    activation: str = "tanh"
    weight_sparsity: float = 0.0
    mask_seed: int | None = None
    model_seed: int | None = None
    device: str = "auto"
    amp_dtype: str = "auto"
    compile_model: bool = True
    grad_clip_norm: float | None = 1.0
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE
    num_workers: int = 0
    pin_memory: bool = True


@dataclass
class TrainArtifacts:
    model: IdentitySpodNetDiffusionNet
    x_mean: Array
    x_std: Array
    train_label_mse: float
    valid_label_mse: float
    test_label_mse: float
    best_valid_label_mse: float
    best_valid_true_mse: float
    best_epoch: int
    history: list[dict[str, float]]
    active_parameter_count: int = 0
    total_parameter_count: int = 0


@dataclass(frozen=True)
class LoadedCheckpoint:
    model: IdentitySpodNetDiffusionNet
    x_mean: Array
    x_std: Array
    train_config: TrainConfig
    d: int
    metadata: dict[str, Any]


def train_config_to_dict(train_config: TrainConfig) -> dict[str, Any]:
    return {
        "hidden_dims": list(train_config.hidden_dims),
        "epochs": train_config.epochs,
        "batch_size": train_config.batch_size,
        "lr": train_config.lr,
        "weight_decay": train_config.weight_decay,
        "patience": train_config.patience,
        "min_delta": train_config.min_delta,
        "zeta": train_config.zeta,
        "eps": train_config.eps,
        "init_matrix": train_config.init_matrix,
        "activation": train_config.activation,
        "weight_sparsity": train_config.weight_sparsity,
        "mask_seed": train_config.mask_seed,
        "model_seed": train_config.model_seed,
        "device": train_config.device,
        "amp_dtype": train_config.amp_dtype,
        "compile_model": train_config.compile_model,
        "grad_clip_norm": train_config.grad_clip_norm,
        "eval_batch_size": train_config.eval_batch_size,
        "num_workers": train_config.num_workers,
        "pin_memory": train_config.pin_memory,
    }


def train_config_from_dict(payload: dict[str, Any]) -> TrainConfig:
    return TrainConfig(
        hidden_dims=tuple(int(value) for value in payload["hidden_dims"]),
        epochs=int(payload["epochs"]),
        batch_size=int(payload["batch_size"]),
        lr=float(payload["lr"]),
        weight_decay=float(payload["weight_decay"]),
        patience=int(payload["patience"]),
        min_delta=float(payload["min_delta"]),
        zeta=float(payload["zeta"]),
        eps=float(payload["eps"]),
        init_matrix=str(payload.get("init_matrix", "identity")),
        activation=str(payload.get("activation", "tanh")),
        weight_sparsity=float(payload.get("weight_sparsity", 0.0)),
        mask_seed=(None if payload.get("mask_seed") is None else int(payload["mask_seed"])),
        model_seed=(None if payload.get("model_seed") is None else int(payload["model_seed"])),
        device=str(payload.get("device", "auto")),
        amp_dtype=str(payload.get("amp_dtype", "auto")),
        compile_model=bool(payload.get("compile_model", True)),
        grad_clip_norm=(
            None if payload.get("grad_clip_norm") is None else float(payload["grad_clip_norm"])
        ),
        eval_batch_size=int(payload.get("eval_batch_size", DEFAULT_EVAL_BATCH_SIZE)),
        num_workers=int(payload.get("num_workers", 0)),
        pin_memory=bool(payload.get("pin_memory", True)),
    )


def save_model_checkpoint(
    checkpoint_path: Path,
    *,
    artifacts: TrainArtifacts,
    train_config: TrainConfig,
    d: int,
    metadata: dict[str, Any] | None = None,
) -> None:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    state_dict = artifacts.model.state_dict()
    payload: dict[str, np.ndarray] = {
        "x_mean": _as_float32_numpy(artifacts.x_mean),
        "x_std": _as_float32_numpy(artifacts.x_std),
    }
    param_names: list[str] = []
    for index, (name, value) in enumerate(state_dict.items()):
        payload[f"param_{index:04d}"] = value.detach().cpu().numpy()
        param_names.append(name)

    checkpoint_metadata = {
        "backend": "torch",
        "d": d,
        "train_config": train_config_to_dict(train_config),
        "param_names": param_names,
        "best_epoch": artifacts.best_epoch,
        "best_valid_label_mse": artifacts.best_valid_label_mse,
        "best_valid_true_mse": artifacts.best_valid_true_mse,
    }
    if metadata is not None:
        checkpoint_metadata.update(metadata)

    payload["__metadata__"] = np.array(json.dumps(checkpoint_metadata), dtype=np.str_)
    np.savez_compressed(checkpoint_path, **payload)


def load_model_checkpoint(checkpoint_path: Path, *, device: str = "cpu") -> LoadedCheckpoint:
    checkpoint_path = Path(checkpoint_path)
    with np.load(checkpoint_path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload["__metadata__"].item()))
        d = int(metadata["d"])
        train_config = train_config_from_dict(metadata["train_config"])

        model = IdentitySpodNetDiffusionNet(
            d=d,
            hidden_dims=list(train_config.hidden_dims),
            zeta=train_config.zeta,
            eps=train_config.eps,
            init_matrix=train_config.init_matrix,
            activation=train_config.activation,
            weight_sparsity=train_config.weight_sparsity,
            mask_seed=train_config.mask_seed if train_config.mask_seed is not None else train_config.model_seed,
        )

        ordered_state_dict: OrderedDict[str, torch.Tensor] = OrderedDict()
        for index, name in enumerate(metadata["param_names"]):
            ordered_state_dict[name] = torch.from_numpy(np.array(payload[f"param_{index:04d}"], copy=True))
        incompatible_keys = model.load_state_dict(ordered_state_dict, strict=False)
        allowed_missing = {"initial_theta", "initial_theta_inv"}
        unexpected_keys = list(incompatible_keys.unexpected_keys)
        missing_keys = [key for key in incompatible_keys.missing_keys if key not in allowed_missing]
        if unexpected_keys or missing_keys:
            raise RuntimeError(
                "Checkpoint is incompatible with IdentitySpodNetDiffusionNet: "
                f"missing={missing_keys}, unexpected={unexpected_keys}."
            )

        resolved_device = resolve_device(device)
        configure_torch_runtime(resolved_device)
        model = model.to(device=resolved_device, dtype=torch.float32)
        model.eval()

        return LoadedCheckpoint(
            model=model,
            x_mean=torch.from_numpy(np.asarray(payload["x_mean"], dtype=np.float32)).to(resolved_device),
            x_std=torch.from_numpy(np.asarray(payload["x_std"], dtype=np.float32)).to(resolved_device),
            train_config=train_config,
            d=d,
            metadata=metadata,
        )


def _predict_from_normalized_array(
    model: torch.nn.Module,
    x_norm: torch.Tensor,
    *,
    batch_size: int,
    amp_dtype: torch.dtype | None,
    return_torch: bool,
) -> Array:
    device = module_device(model)
    x_tensor = _to_float32_tensor(x_norm, device=device)
    was_training = model.training
    outputs: list[torch.Tensor] = []

    model.eval()
    with torch.no_grad():
        for start in range(0, x_tensor.shape[0], batch_size):
            xb = x_tensor[start : start + batch_size]
            with autocast_context(device, amp_dtype):
                pred = model(xb)
            outputs.append(pred.detach())
    if was_training:
        model.train()

    result = torch.cat(outputs, dim=0)
    if return_torch:
        return result
    return result.cpu().numpy()


def _batched_mse_from_normalized_arrays(
    model: torch.nn.Module,
    x_norm: torch.Tensor,
    y: Array,
    *,
    batch_size: int,
    amp_dtype: torch.dtype | None,
) -> float:
    device = module_device(model)
    x_tensor = _to_float32_tensor(x_norm, device=device)
    y_tensor = _to_float32_tensor(y, device=device)
    was_training = model.training

    total_squared_error = 0.0
    total_numel = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, x_tensor.shape[0], batch_size):
            xb = x_tensor[start : start + batch_size]
            yb = y_tensor[start : start + batch_size]
            with autocast_context(device, amp_dtype):
                pred = model(xb)
            total_squared_error += float(F.mse_loss(pred, yb, reduction="sum").item())
            total_numel += yb.numel()
    if was_training:
        model.train()
    return total_squared_error / max(total_numel, 1)


def predict_a_from_model(
    model: IdentitySpodNetDiffusionNet,
    x: Array,
    x_mean: Array,
    x_std: Array,
    *,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
) -> Array:
    device = module_device(model)
    x_tensor = _to_float32_tensor(x, device=device)
    x_mean_tensor = _to_float32_tensor(x_mean, device=device)
    x_std_tensor = _to_float32_tensor(x_std, device=device)
    x_norm = (x_tensor - x_mean_tensor) / x_std_tensor
    amp_dtype = resolve_amp_dtype(device, "auto")
    return _predict_from_normalized_array(
        model,
        x_norm,
        batch_size=int(eval_batch_size),
        amp_dtype=amp_dtype,
        return_torch=isinstance(x, torch.Tensor),
    )


def mse_against_target(
    model: IdentitySpodNetDiffusionNet,
    x: Array,
    y: Array,
    x_mean: Array,
    x_std: Array,
    *,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
) -> float:
    device = module_device(model)
    x_tensor = _to_float32_tensor(x, device=device)
    x_mean_tensor = _to_float32_tensor(x_mean, device=device)
    x_std_tensor = _to_float32_tensor(x_std, device=device)
    x_norm = (x_tensor - x_mean_tensor) / x_std_tensor
    amp_dtype = resolve_amp_dtype(device, "auto")
    return _batched_mse_from_normalized_arrays(
        model,
        x_norm,
        y,
        batch_size=int(eval_batch_size),
        amp_dtype=amp_dtype,
    )


def _spodnet_initial_matrix_from_labels(
    y_train: torch.Tensor,
    *,
    d: int,
    eps: float,
    init_matrix: str,
) -> torch.Tensor | None:
    if init_matrix == "identity":
        return None
    if init_matrix != "bracket":
        raise ValueError("init_matrix must be either 'identity' or 'bracket'.")

    bracket_matrix = torch.mean(y_train, dim=0).detach().to(dtype=torch.float32)
    bracket_matrix = 0.5 * (bracket_matrix + bracket_matrix.transpose(0, 1))
    identity = torch.eye(d, dtype=torch.float32, device=bracket_matrix.device)
    initial_matrix = bracket_matrix + float(eps) * identity

    min_eig = torch.linalg.eigvalsh(initial_matrix).min()
    if not torch.isfinite(min_eig):
        raise ValueError("Bracket initial matrix is not finite.")
    if min_eig <= 0.0:
        initial_matrix = initial_matrix + (float(eps) - min_eig) * identity
    return initial_matrix


def train_model(
    x_train: Array,
    y_train: Array,
    x_valid: Array,
    y_valid: Array,
    x_test: Array,
    y_test: Array,
    y_valid_true: Array,
    d: int,
    train_config: TrainConfig,
    *,
    search_light_mode: bool = False,
) -> TrainArtifacts:
    if train_config.epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if train_config.batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if train_config.patience < 1:
        raise ValueError("patience must be at least 1.")
    if train_config.eval_batch_size < 1:
        raise ValueError("eval_batch_size must be at least 1.")
    if train_config.num_workers < 0:
        raise ValueError("num_workers must be non-negative.")
    if train_config.grad_clip_norm is not None and train_config.grad_clip_norm <= 0.0:
        raise ValueError("grad_clip_norm must be positive when provided.")
    if train_config.model_seed is not None:
        seed = int(train_config.model_seed)
        np.random.seed(seed % (2**32 - 1))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    resolved_device = resolve_device(train_config.device)
    configure_torch_runtime(resolved_device)
    amp_dtype = resolve_amp_dtype(resolved_device, train_config.amp_dtype)

    x_train_tensor = _to_float32_tensor(x_train, device=resolved_device)
    y_train_tensor = _to_float32_tensor(y_train, device=resolved_device)
    x_valid_tensor = _to_float32_tensor(x_valid, device=resolved_device)
    y_valid_tensor = _to_float32_tensor(y_valid, device=resolved_device)
    x_test_tensor = _to_float32_tensor(x_test, device=resolved_device)
    y_test_tensor = _to_float32_tensor(y_test, device=resolved_device)
    y_valid_true_tensor = _to_float32_tensor(y_valid_true, device=resolved_device)

    x_mean = torch.mean(x_train_tensor, dim=0, keepdim=True)
    x_std = torch.std(x_train_tensor, dim=0, keepdim=True, correction=0) + 1e-8
    x_train_norm = (x_train_tensor - x_mean) / x_std
    x_valid_norm = (x_valid_tensor - x_mean) / x_std
    x_test_norm = (x_test_tensor - x_mean) / x_std

    base_model = IdentitySpodNetDiffusionNet(
        d=d,
        hidden_dims=list(train_config.hidden_dims),
        zeta=train_config.zeta,
        eps=train_config.eps,
        init_matrix=train_config.init_matrix,
        activation=train_config.activation,
        weight_sparsity=train_config.weight_sparsity,
        mask_seed=train_config.mask_seed if train_config.mask_seed is not None else train_config.model_seed,
        initial_matrix=_spodnet_initial_matrix_from_labels(
            y_train_tensor,
            d=d,
            eps=train_config.eps,
            init_matrix=train_config.init_matrix,
        ),
    ).to(device=resolved_device, dtype=torch.float32)
    model = _maybe_compile_model(base_model, enabled=train_config.compile_model, device=resolved_device)
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=train_config.lr, weight_decay=train_config.weight_decay)

    history: list[dict[str, float]] = []
    best_state = copy.deepcopy(base_model.state_dict())
    best_valid_label_mse = float("inf")
    best_valid_true_mse = float("inf")
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, train_config.epochs + 1):
        base_model.train()
        batch_losses: list[float] = []

        for xb, yb in _iterate_tensor_batches(
            x_train_norm,
            y_train_tensor,
            batch_size=train_config.batch_size,
            shuffle=True,
        ):
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(resolved_device, amp_dtype):
                pred = model(xb)
                loss = F.mse_loss(pred, yb, reduction="mean")
            loss.backward()

            if train_config.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), max_norm=train_config.grad_clip_norm)
            optimizer.step()
            apply_sparsity_masks(base_model)

            batch_losses.append(float(loss.detach().item()))

        valid_label_mse = _batched_mse_from_normalized_arrays(
            model,
            x_valid_norm,
            y_valid_tensor,
            batch_size=train_config.eval_batch_size,
            amp_dtype=amp_dtype,
        )
        valid_true_mse = _batched_mse_from_normalized_arrays(
            model,
            x_valid_norm,
            y_valid_true_tensor,
            batch_size=train_config.eval_batch_size,
            amp_dtype=amp_dtype,
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_label_mse": float(sum(batch_losses) / len(batch_losses)),
                "valid_label_mse": float(valid_label_mse),
                "valid_true_mse": float(valid_true_mse),
            }
        )

        if valid_label_mse < best_valid_label_mse - train_config.min_delta:
            best_valid_label_mse = float(valid_label_mse)
            best_valid_true_mse = float(valid_true_mse)
            best_state = copy.deepcopy(base_model.state_dict())
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= train_config.patience:
                break

    base_model.load_state_dict(best_state)
    base_model.eval()

    if search_light_mode:
        train_label_mse = float("nan")
        valid_label_mse = float("nan")
        test_label_mse = float("nan")
    else:
        train_label_mse = _batched_mse_from_normalized_arrays(
            base_model,
            x_train_norm,
            y_train_tensor,
            batch_size=train_config.eval_batch_size,
            amp_dtype=amp_dtype,
        )
        valid_label_mse = _batched_mse_from_normalized_arrays(
            base_model,
            x_valid_norm,
            y_valid_tensor,
            batch_size=train_config.eval_batch_size,
            amp_dtype=amp_dtype,
        )
        test_label_mse = _batched_mse_from_normalized_arrays(
            base_model,
            x_test_norm,
            y_test_tensor,
            batch_size=train_config.eval_batch_size,
            amp_dtype=amp_dtype,
        )

    return TrainArtifacts(
        model=base_model,
        x_mean=x_mean.detach(),
        x_std=x_std.detach(),
        train_label_mse=float(train_label_mse),
        valid_label_mse=float(valid_label_mse),
        test_label_mse=float(test_label_mse),
        best_valid_label_mse=float(best_valid_label_mse),
        best_valid_true_mse=float(best_valid_true_mse),
        best_epoch=best_epoch,
        history=history,
        active_parameter_count=active_parameter_count(base_model),
        total_parameter_count=total_parameter_count(base_model),
    )
