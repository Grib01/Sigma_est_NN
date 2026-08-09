from __future__ import annotations

import numpy as np
import torch

Array = np.ndarray | torch.Tensor


def _is_torch_array(x: Array) -> bool:
    return isinstance(x, torch.Tensor)


def _non_finite_metrics() -> dict[str, float]:
    return {
        "mse": float("inf"),
        "rmse": float("inf"),
        "rel_frob": float("inf"),
        "max_abs": float("inf"),
        "mean_min_eig": float("nan"),
        "spd_rate": 0.0,
    }


def compute_metrics(pred: Array, target: Array) -> dict[str, float]:
    if _is_torch_array(pred) or _is_torch_array(target):
        pred_tensor = pred if isinstance(pred, torch.Tensor) else torch.as_tensor(pred, dtype=torch.float32)
        target_tensor = target if isinstance(target, torch.Tensor) else torch.as_tensor(target, dtype=torch.float32)
        if not torch.isfinite(pred_tensor).all() or not torch.isfinite(target_tensor).all():
            return _non_finite_metrics()
        pred_sym = 0.5 * (pred_tensor + pred_tensor.transpose(1, 2))
        err = pred_tensor - target_tensor
        mse = float(torch.mean(err**2).item())
        rmse = float(torch.sqrt(torch.mean(err**2)).item())
        rel_frob = float(
            torch.mean(
                torch.sqrt(torch.sum(err**2, dim=(1, 2)))
                / (torch.sqrt(torch.sum(target_tensor**2, dim=(1, 2))) + 1e-12)
            ).item()
        )
        max_abs = float(torch.max(torch.abs(err)).item())
        if pred_sym.shape[-1] == 1:
            min_eigs = pred_sym[:, 0, 0]
        else:
            try:
                min_eigs = torch.linalg.eigvalsh(pred_sym)[:, 0]
            except RuntimeError:
                min_eigs = torch.linalg.eigvalsh(pred_sym.detach().cpu())[:, 0].to(pred_sym.device)
        mean_min_eig = float(torch.mean(min_eigs).item())
        spd_rate = float(torch.mean((min_eigs > 1e-10).to(dtype=pred_tensor.dtype)).item())
        return {
            "mse": mse,
            "rmse": rmse,
            "rel_frob": rel_frob,
            "max_abs": max_abs,
            "mean_min_eig": mean_min_eig,
            "spd_rate": spd_rate,
        }

    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        return _non_finite_metrics()
    pred_sym = 0.5 * (pred + np.swapaxes(pred, 1, 2))
    err = pred - target
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    rel_frob = float(
        np.mean(
            np.sqrt(np.sum(err**2, axis=(1, 2)))
            / (np.sqrt(np.sum(target**2, axis=(1, 2))) + 1e-12)
        )
    )
    max_abs = float(np.max(np.abs(err)))
    if pred_sym.shape[-1] == 1:
        min_eigs = pred_sym[:, 0, 0]
    else:
        min_eigs = np.linalg.eigvalsh(pred_sym)[:, 0]
    mean_min_eig = float(np.mean(min_eigs))
    spd_rate = float(np.mean(min_eigs > 1e-10))
    return {
        "mse": mse,
        "rmse": rmse,
        "rel_frob": rel_frob,
        "max_abs": max_abs,
        "mean_min_eig": mean_min_eig,
        "spd_rate": spd_rate,
    }


def summarize_metric_dicts(metrics_list: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    if not metrics_list:
        raise ValueError("metrics_list must not be empty.")

    summary: dict[str, tuple[float, float]] = {}
    for key in metrics_list[0]:
        values = np.array([metrics[key] for metrics in metrics_list], dtype=np.float64)
        summary[key] = (float(values.mean()), float(values.std(ddof=0)))
    return summary


def format_metrics(metrics: dict[str, float]) -> str:
    return (
        f"mse={metrics['mse']:.3e}, rmse={metrics['rmse']:.3e}, "
        f"rel_frob={metrics['rel_frob']:.3e}, max_abs={metrics['max_abs']:.3e}, "
        f"mean_min_eig={metrics['mean_min_eig']:.3e}, spd_rate={100.0 * metrics['spd_rate']:.1f}%"
    )
