#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import csv
from dataclasses import dataclass, replace as dataclass_replace
import hashlib
import importlib.metadata
import itertools
import json
import math
import multiprocessing as mp
import platform
from pathlib import Path
import time
import sys
from typing import Any

import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import build_increment_dataset, sample_initial_states, simulate_euler_paths
from src.dataset import split_rows_train_valid
from src.architecture import normalize_activation, validate_sparsity
from src.plotting import plot_hyperparameter_summary
from src.metrics import compute_metrics
from src.runtime import resolve_device
from src.sde import DiffusionStudySpec
from src.train import TrainArtifacts, TrainConfig, predict_a_from_model, save_model_checkpoint, train_model

from src import dataset as spodnet_dataset
from src import metrics as spodnet_metrics
from src import plotting as spodnet_plotting
from src import runtime as spodnet_runtime
from src.sde import DiffusionStudySpec as SpodnetDiffusionStudySpec
from src import spodnet_train


CANONICAL_METHODS = ("paper", "identity", "qv_average")
SPODNET_INIT_BY_METHOD = {
    "identity": "identity",
    "qv_average": "bracket",
}


SEARCH_RESULT_FIELDNAMES = [
    "d",
    "n_train_paths",
    "n_valid_paths",
    "n_test_paths",
    "hidden_dims",
    "activation",
    "weight_sparsity",
    "lr",
    "weight_decay",
    "batch_size",
    "zeta",
    "eps",
    "active_parameter_count",
    "total_parameter_count",
    "n_success",
    "valid_true_mse_mean",
    "test_true_mse_mean",
    "valid_label_mse_mean",
    "test_label_mse_mean",
    "best_epoch_mean",
    "checkpoint_path",
]

SEED_RESULT_FIELDNAMES = [
    "d",
    "n_train_paths",
    "n_valid_paths",
    "n_test_paths",
    "hidden_dims",
    "activation",
    "weight_sparsity",
    "lr",
    "weight_decay",
    "batch_size",
    "zeta",
    "eps",
    "active_parameter_count",
    "total_parameter_count",
    "seed_offset",
    "seed",
    "valid_true_mse",
    "valid_label_mse",
    "test_true_mse",
    "test_label_mse",
    "best_epoch",
]
LEGACY_SEED_RESULT_FIELDNAMES = [
    field
    for field in SEED_RESULT_FIELDNAMES
    if field not in {"test_true_mse", "test_label_mse"}
]

SEARCH_SELECTION_FIELD = "valid_label_mse_mean"
SEED_SELECTION_FIELD = "valid_label_mse"
ConfigKey = tuple[str, ...]


def seed_result_fieldnames(*, evaluate_test: bool) -> list[str]:
    return SEED_RESULT_FIELDNAMES if evaluate_test else LEGACY_SEED_RESULT_FIELDNAMES


def normalize_float(value: float | str) -> str:
    return format(float(value), ".12g")


def parse_sparsity_value(value: float | str) -> float:
    token = str(value).strip()
    if token.endswith("%"):
        parsed = float(token[:-1].strip()) / 100.0
    else:
        parsed = float(token)
        if parsed > 1.0:
            parsed /= 100.0
    return validate_sparsity(parsed)


def normalize_sparsity(value: float | str) -> str:
    return normalize_float(parse_sparsity_value(value))


def normalize_activation_value(value: str) -> str:
    return normalize_activation(str(value))


def serialize_hidden_dims(hidden_dims: tuple[int, ...] | str) -> str:
    if isinstance(hidden_dims, str):
        return ",".join(part.strip() for part in hidden_dims.split(",") if part.strip())
    return ",".join(str(value) for value in hidden_dims)


def make_config_key(
    *,
    hidden_dims: tuple[int, ...] | str,
    lr: float | str,
    weight_decay: float | str,
    batch_size: int | str,
    zeta: float | str,
    eps: float | str,
    activation: str = "tanh",
    weight_sparsity: float | str = 0.0,
) -> ConfigKey:
    return (
        serialize_hidden_dims(hidden_dims),
        normalize_activation_value(activation),
        normalize_sparsity(weight_sparsity),
        normalize_float(lr),
        normalize_float(weight_decay),
        str(int(batch_size)),
        normalize_float(zeta),
        normalize_float(eps),
    )


def merge_resume_rows(existing: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    existing_success = int(float(existing["n_success"]))
    new_success = int(float(new["n_success"]))
    if new_success > existing_success:
        preferred = dict(new)
        fallback = existing
    elif existing_success > new_success:
        preferred = dict(existing)
        fallback = new
    else:
        existing_metric = float(existing[SEARCH_SELECTION_FIELD])
        new_metric = float(new[SEARCH_SELECTION_FIELD])
        if new_metric < existing_metric:
            preferred = dict(new)
            fallback = existing
        else:
            preferred = dict(existing)
            fallback = new

    if not preferred.get("checkpoint_path") and fallback.get("checkpoint_path"):
        preferred["checkpoint_path"] = fallback["checkpoint_path"]
    for field in ("test_true_mse_mean", "test_label_mse_mean"):
        if not preferred.get(field) and fallback.get(field):
            preferred[field] = fallback[field]
    return preferred


def matches_required_fields(row: dict[str, str], required_fields: dict[str, str] | None) -> bool:
    if required_fields is None:
        return True
    for key, expected_value in required_fields.items():
        if row.get(key) != expected_value:
            return False
    return True


def load_completed_rows(
    csv_path: Path,
    *,
    expected_n_success: int,
    allowed_keys: set[ConfigKey] | None,
    required_fields: dict[str, str] | None = None,
    require_test_metrics: bool = False,
) -> tuple[dict[ConfigKey, dict[str, str]], int]:
    if not csv_path.exists():
        return {}, 0

    completed_rows: dict[ConfigKey, dict[str, str]] = {}
    duplicate_count = 0
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                key = make_config_key(
                    hidden_dims=row["hidden_dims"],
                    activation=row.get("activation") or "tanh",
                    weight_sparsity=row.get("weight_sparsity") or 0.0,
                    lr=row["lr"],
                    weight_decay=row["weight_decay"],
                    batch_size=row["batch_size"],
                    zeta=row["zeta"],
                    eps=row["eps"],
                )
                n_success = int(float(row["n_success"]))
            except (KeyError, TypeError, ValueError):
                continue

            if not matches_required_fields(row, required_fields):
                continue
            if (allowed_keys is not None and key not in allowed_keys) or n_success < expected_n_success:
                continue
            if require_test_metrics and (
                not row.get("test_true_mse_mean") or not row.get("test_label_mse_mean")
            ):
                continue

            if key in completed_rows:
                duplicate_count += 1
                completed_rows[key] = merge_resume_rows(completed_rows[key], row)
            else:
                completed_rows[key] = dict(row)

    return completed_rows, duplicate_count


def parse_int_grid(raw: str) -> list[int]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("Expected at least one integer value.")
    return values


def parse_float_grid(raw: str) -> list[float]:
    values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("Expected at least one float value.")
    return values


def parse_sparsity_grid(raw: str) -> list[float]:
    values = [parse_sparsity_value(part) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("weight_sparsity_grid must contain at least one value.")
    return values


def parse_activation_grid(raw: str) -> list[str]:
    values = [normalize_activation_value(part) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("activation_grid must contain at least one value.")
    deduped: list[str] = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    return deduped


def parse_hidden_dims_grid(raw: str) -> list[tuple[int, ...]]:
    configs: list[tuple[int, ...]] = []
    for chunk in raw.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        configs.append(tuple(int(part.strip()) for part in chunk.split(",") if part.strip()))
    if not configs:
        raise ValueError("hidden_dims_grid must contain at least one architecture.")
    return configs


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


@dataclass(frozen=True)
class SearchPreparedData:
    x_train: np.ndarray | torch.Tensor
    label_train: np.ndarray | torch.Tensor
    x_stop_valid: np.ndarray | torch.Tensor
    label_stop_valid: np.ndarray | torch.Tensor
    true_stop_valid: np.ndarray | torch.Tensor
    x_select_valid: np.ndarray | torch.Tensor
    label_select_valid: np.ndarray | torch.Tensor
    true_select_valid: np.ndarray | torch.Tensor
    x_test: np.ndarray | torch.Tensor | None
    label_test: np.ndarray | torch.Tensor | None
    true_test: np.ndarray | torch.Tensor | None


@dataclass(frozen=True)
class MethodRuntime:
    method: str
    output_name: str
    init_matrix: str | None
    build_increment_dataset: Any
    sample_initial_states: Any
    simulate_euler_paths: Any
    split_rows_train_valid: Any
    plot_hyperparameter_summary: Any
    compute_metrics: Any
    resolve_device: Any
    diffusion_study_spec: Any
    train_config: Any
    predict_a_from_model: Any
    save_model_checkpoint: Any
    train_model: Any

    @property
    def is_spodnet(self) -> bool:
        return self.init_matrix is not None


def get_method_runtime(method: str) -> MethodRuntime:
    if method == "paper":
        return MethodRuntime(
            method="paper",
            output_name="paper",
            init_matrix=None,
            build_increment_dataset=build_increment_dataset,
            sample_initial_states=sample_initial_states,
            simulate_euler_paths=simulate_euler_paths,
            split_rows_train_valid=split_rows_train_valid,
            plot_hyperparameter_summary=plot_hyperparameter_summary,
            compute_metrics=compute_metrics,
            resolve_device=resolve_device,
            diffusion_study_spec=DiffusionStudySpec,
            train_config=TrainConfig,
            predict_a_from_model=predict_a_from_model,
            save_model_checkpoint=save_model_checkpoint,
            train_model=train_model,
        )
    if method in SPODNET_INIT_BY_METHOD:
        return MethodRuntime(
            method=method,
            output_name=method,
            init_matrix=SPODNET_INIT_BY_METHOD[method],
            build_increment_dataset=spodnet_dataset.build_increment_dataset,
            sample_initial_states=spodnet_dataset.sample_initial_states,
            simulate_euler_paths=spodnet_dataset.simulate_euler_paths,
            split_rows_train_valid=spodnet_dataset.split_rows_train_valid,
            plot_hyperparameter_summary=spodnet_plotting.plot_hyperparameter_summary,
            compute_metrics=spodnet_metrics.compute_metrics,
            resolve_device=spodnet_runtime.resolve_device,
            diffusion_study_spec=SpodnetDiffusionStudySpec,
            train_config=spodnet_train.TrainConfig,
            predict_a_from_model=spodnet_train.predict_a_from_model,
            save_model_checkpoint=spodnet_train.save_model_checkpoint,
            train_model=spodnet_train.train_model,
        )
    raise ValueError(f"Unknown method: {method}")


def parse_methods(raw_methods: list[str] | None) -> list[str]:
    if not raw_methods:
        return list(CANONICAL_METHODS)

    methods: list[str] = []
    for method in raw_methods:
        if method not in CANONICAL_METHODS:
            raise ValueError(f"Unknown method: {method}")
        if method not in methods:
            methods.append(method)
    return methods


def make_state_path(state_dir: Path, config_key: ConfigKey) -> Path:
    digest = hashlib.sha1("|".join(config_key).encode("utf-8")).hexdigest()[:16]
    return state_dir / f"config_{digest}.json"


def default_partial_state() -> dict[str, Any]:
    return {
        "schema_version": 5,
        "evaluate_test": False,
        "completed_seed_offsets": [],
        "valid_true_values": [],
        "valid_label_values": [],
        "test_true_values": [],
        "test_label_values": [],
        "best_epochs": [],
        "best_seed": None,
        "best_seed_valid_label_mse": None,
        "best_seed_valid_true_mse": None,
        "active_parameter_count": None,
        "total_parameter_count": None,
    }


def load_partial_state(
    state_path: Path,
    *,
    config_key: ConfigKey,
    required_fields: dict[str, str],
    evaluate_test: bool,
) -> dict[str, Any]:
    if not state_path.exists():
        return default_partial_state()

    try:
        payload = json.loads(state_path.read_text())
    except (OSError, json.JSONDecodeError):
        return default_partial_state()

    if payload.get("schema_version") != 5:
        return default_partial_state()
    if bool(payload.get("evaluate_test", False)) != evaluate_test:
        return default_partial_state()
    if tuple(payload.get("config_key", ())) != config_key:
        return default_partial_state()
    if payload.get("required_fields") != required_fields:
        return default_partial_state()

    completed_seed_offsets = payload.get("completed_seed_offsets", [])
    valid_true_values = payload.get("valid_true_values", [])
    valid_label_values = payload.get("valid_label_values", [])
    test_true_values = payload.get("test_true_values", [])
    test_label_values = payload.get("test_label_values", [])
    best_epochs = payload.get("best_epochs", [])
    list_lengths = {
        len(completed_seed_offsets),
        len(valid_true_values),
        len(valid_label_values),
        len(test_true_values),
        len(test_label_values),
        len(best_epochs),
    }
    if len(list_lengths) != 1:
        return default_partial_state()

    return {
        "schema_version": 5,
        "evaluate_test": evaluate_test,
        "completed_seed_offsets": [int(value) for value in completed_seed_offsets],
        "valid_true_values": [float(value) for value in valid_true_values],
        "valid_label_values": [float(value) for value in valid_label_values],
        "test_true_values": [None if value is None else float(value) for value in test_true_values],
        "test_label_values": [None if value is None else float(value) for value in test_label_values],
        "best_epochs": [float(value) for value in best_epochs],
        "best_seed": None if payload.get("best_seed") is None else int(payload["best_seed"]),
        "best_seed_valid_label_mse": None
        if payload.get("best_seed_valid_label_mse") is None
        else float(payload["best_seed_valid_label_mse"]),
        "best_seed_valid_true_mse": None
        if payload.get("best_seed_valid_true_mse") is None
        else float(payload["best_seed_valid_true_mse"]),
        "active_parameter_count": None
        if payload.get("active_parameter_count") is None
        else int(float(payload["active_parameter_count"])),
        "total_parameter_count": None
        if payload.get("total_parameter_count") is None
        else int(float(payload["total_parameter_count"])),
    }


def load_seed_trace_state(
    seed_results_path: Path,
    *,
    config_key: ConfigKey,
    required_fields: dict[str, str],
    evaluate_test: bool,
) -> dict[str, Any]:
    if not seed_results_path.exists():
        return default_partial_state()

    by_seed_offset: dict[int, dict[str, str]] = {}
    with seed_results_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                row_config_key = make_config_key(
                    hidden_dims=row["hidden_dims"],
                    activation=row.get("activation") or "tanh",
                    weight_sparsity=row.get("weight_sparsity") or 0.0,
                    lr=row["lr"],
                    weight_decay=row["weight_decay"],
                    batch_size=row["batch_size"],
                    zeta=row["zeta"],
                    eps=row["eps"],
                )
                seed_offset = int(float(row["seed_offset"]))
                float(row["valid_true_mse"])
                float(row["valid_label_mse"])
                float(row["best_epoch"])
                if evaluate_test:
                    float(row["test_true_mse"])
                    float(row["test_label_mse"])
            except (KeyError, TypeError, ValueError):
                continue

            if row_config_key != config_key or not matches_required_fields(row, required_fields):
                continue
            by_seed_offset[seed_offset] = dict(row)

    if not by_seed_offset:
        return default_partial_state()

    completed_seed_offsets = sorted(by_seed_offset)
    valid_true_values = [float(by_seed_offset[seed_offset]["valid_true_mse"]) for seed_offset in completed_seed_offsets]
    valid_label_values = [float(by_seed_offset[seed_offset]["valid_label_mse"]) for seed_offset in completed_seed_offsets]
    test_true_values = [
        None if not by_seed_offset[seed_offset].get("test_true_mse") else float(by_seed_offset[seed_offset]["test_true_mse"])
        for seed_offset in completed_seed_offsets
    ]
    test_label_values = [
        None if not by_seed_offset[seed_offset].get("test_label_mse") else float(by_seed_offset[seed_offset]["test_label_mse"])
        for seed_offset in completed_seed_offsets
    ]
    best_epochs = [float(by_seed_offset[seed_offset]["best_epoch"]) for seed_offset in completed_seed_offsets]
    best_seed_offset = min(
        completed_seed_offsets,
        key=lambda seed_offset: float(by_seed_offset[seed_offset][SEED_SELECTION_FIELD]),
    )
    best_seed_row = by_seed_offset[best_seed_offset]
    active_parameter_count_value = None
    total_parameter_count_value = None
    for row in by_seed_offset.values():
        try:
            if row.get("active_parameter_count") not in {None, ""}:
                active_parameter_count_value = int(float(row["active_parameter_count"]))
            if row.get("total_parameter_count") not in {None, ""}:
                total_parameter_count_value = int(float(row["total_parameter_count"]))
        except (TypeError, ValueError):
            active_parameter_count_value = None
            total_parameter_count_value = None
        if active_parameter_count_value is not None and total_parameter_count_value is not None:
            break
    return {
        "schema_version": 5,
        "evaluate_test": evaluate_test,
        "completed_seed_offsets": completed_seed_offsets,
        "valid_true_values": valid_true_values,
        "valid_label_values": valid_label_values,
        "test_true_values": test_true_values,
        "test_label_values": test_label_values,
        "best_epochs": best_epochs,
        "best_seed": int(float(best_seed_row["seed"])),
        "best_seed_valid_label_mse": float(best_seed_row[SEED_SELECTION_FIELD]),
        "best_seed_valid_true_mse": float(best_seed_row["valid_true_mse"]),
        "active_parameter_count": active_parameter_count_value,
        "total_parameter_count": total_parameter_count_value,
    }


def save_partial_state(
    state_path: Path,
    *,
    config_key: ConfigKey,
    required_fields: dict[str, str],
    evaluate_test: bool,
    state: dict[str, Any],
) -> None:
    payload = {
        "schema_version": 5,
        "evaluate_test": evaluate_test,
        "config_key": list(config_key),
        "required_fields": required_fields,
        "completed_seed_offsets": state["completed_seed_offsets"],
        "valid_true_values": state["valid_true_values"],
        "valid_label_values": state["valid_label_values"],
        "test_true_values": state["test_true_values"],
        "test_label_values": state["test_label_values"],
        "best_epochs": state["best_epochs"],
        "best_seed": state["best_seed"],
        "best_seed_valid_label_mse": state["best_seed_valid_label_mse"],
        "best_seed_valid_true_mse": state["best_seed_valid_true_mse"],
        "active_parameter_count": state.get("active_parameter_count"),
        "total_parameter_count": state.get("total_parameter_count"),
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(payload, indent=2))


def simulate_increment_dataset(
    *,
    study_spec: DiffusionStudySpec,
    n_paths: int,
    horizon: float,
    n_steps: int,
    x0_dist: str,
    x0_scale: float,
    seed: int,
    data_device: str | torch.device | None,
    runtime: MethodRuntime | None = None,
) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, float]:
    runtime = runtime or get_method_runtime("paper")
    x0 = runtime.sample_initial_states(
        n_paths=n_paths,
        d=study_spec.d,
        dist=x0_dist,
        scale=x0_scale,
        seed=seed,
        device=data_device,
    )
    paths, dt = runtime.simulate_euler_paths(
        b_func=study_spec.drift,
        sigma_func=study_spec.sigma,
        d=study_spec.d,
        x0=x0,
        horizon=horizon,
        n_steps=n_steps,
        n_paths=n_paths,
        seed=seed,
    )
    x_raw, label_raw = runtime.build_increment_dataset(paths, dt)
    true_raw = study_spec.diffusion_matrix(x_raw)
    return paths, x_raw, label_raw, true_raw, dt


def prepare_search_data(
    *,
    study_spec: DiffusionStudySpec,
    n_train_paths: int,
    n_select_valid_paths: int,
    n_test_paths: int,
    stopping_valid_ratio: float,
    horizon: float,
    n_steps: int,
    x0_dist: str,
    x0_scale: float,
    seed: int,
    data_device: str | torch.device | None,
    evaluate_test: bool,
    runtime: MethodRuntime | None = None,
) -> SearchPreparedData:
    runtime = runtime or get_method_runtime("paper")
    _, x_train, label_train, _, dt = simulate_increment_dataset(
        study_spec=study_spec,
        n_paths=n_train_paths,
        horizon=horizon,
        n_steps=n_steps,
        x0_dist=x0_dist,
        x0_scale=x0_scale,
        seed=seed,
        data_device=data_device,
        runtime=runtime,
    )
    x_train_fit, label_train_fit, x_stop_valid, label_stop_valid = runtime.split_rows_train_valid(
        x_train,
        label_train,
        valid_ratio=stopping_valid_ratio,
        seed=seed + 1,
    )
    true_stop_valid = study_spec.diffusion_matrix(x_stop_valid)
    _, x_select_valid, label_select_valid, true_select_valid, valid_dt = simulate_increment_dataset(
        study_spec=study_spec,
        n_paths=n_select_valid_paths,
        horizon=horizon,
        n_steps=n_steps,
        x0_dist=x0_dist,
        x0_scale=x0_scale,
        seed=seed + 2,
        data_device=data_device,
        runtime=runtime,
    )
    x_test = label_test = true_test = None
    test_dt = dt
    if evaluate_test:
        _, x_test, label_test, true_test, test_dt = simulate_increment_dataset(
            study_spec=study_spec,
            n_paths=n_test_paths,
            horizon=horizon,
            n_steps=n_steps,
            x0_dist=x0_dist,
            x0_scale=x0_scale,
            seed=seed + 3,
            data_device=data_device,
            runtime=runtime,
        )
    if not np.isclose(dt, valid_dt) or not np.isclose(dt, test_dt):
        raise ValueError("Inconsistent time steps across train, selection-validation, and test datasets.")

    return SearchPreparedData(
        x_train=x_train_fit,
        label_train=label_train_fit,
        x_stop_valid=x_stop_valid,
        label_stop_valid=label_stop_valid,
        true_stop_valid=true_stop_valid,
        x_select_valid=x_select_valid,
        label_select_valid=label_select_valid,
        true_select_valid=true_select_valid,
        x_test=x_test,
        label_test=label_test,
        true_test=true_test,
    )


def make_experiment_seed(base_seed: int, d: int, n_train_paths: int, seed_offset: int) -> int:
    return base_seed + 1_000_000 * d + 10_000 * seed_offset + n_train_paths


def run_search_training_experiment(
    prepared_data: SearchPreparedData,
    *,
    d: int,
    train_config: TrainConfig,
    evaluate_test: bool,
    seed: int | None = None,
    runtime: MethodRuntime | None = None,
) -> tuple[TrainArtifacts, dict[str, dict[str, float]]]:
    runtime = runtime or get_method_runtime("paper")
    if seed is not None:
        train_config = make_seeded_train_config(train_config, seed)
    train_artifacts = runtime.train_model(
        x_train=prepared_data.x_train,
        y_train=prepared_data.label_train,
        x_valid=prepared_data.x_stop_valid,
        y_valid=prepared_data.label_stop_valid,
        x_test=prepared_data.x_stop_valid,
        y_test=prepared_data.label_stop_valid,
        y_valid_true=prepared_data.true_stop_valid,
        d=d,
        train_config=train_config,
        search_light_mode=True,
    )
    pred_select_valid = runtime.predict_a_from_model(
        train_artifacts.model,
        prepared_data.x_select_valid,
        train_artifacts.x_mean,
        train_artifacts.x_std,
        eval_batch_size=train_config.eval_batch_size,
    )
    selection_metrics = {
        "label": runtime.compute_metrics(pred_select_valid, prepared_data.label_select_valid),
        "true": runtime.compute_metrics(pred_select_valid, prepared_data.true_select_valid),
    }
    if evaluate_test:
        if prepared_data.x_test is None or prepared_data.label_test is None or prepared_data.true_test is None:
            raise ValueError("Independent test data is required when evaluate_test=True.")
        pred_test = runtime.predict_a_from_model(
            train_artifacts.model,
            prepared_data.x_test,
            train_artifacts.x_mean,
            train_artifacts.x_std,
            eval_batch_size=train_config.eval_batch_size,
        )
        selection_metrics["test_label"] = runtime.compute_metrics(pred_test, prepared_data.label_test)
        selection_metrics["test_true"] = runtime.compute_metrics(pred_test, prepared_data.true_test)
    return train_artifacts, selection_metrics


def make_seeded_train_config(train_config: TrainConfig, seed: int) -> TrainConfig:
    configured_mask_seed = getattr(train_config, "mask_seed", None)
    return dataclass_replace(
        train_config,
        model_seed=int(seed),
        mask_seed=configured_mask_seed if configured_mask_seed is not None else int(seed),
    )


def make_seed_worker_result(train_artifacts: TrainArtifacts, selection_metrics: dict[str, dict[str, float]]) -> dict[str, Any]:
    return {
        "selection_metrics": selection_metrics,
        "best_epoch": float(train_artifacts.best_epoch),
        "active_parameter_count": int(train_artifacts.active_parameter_count),
        "total_parameter_count": int(train_artifacts.total_parameter_count),
    }


def move_artifacts_to_cpu(train_artifacts: TrainArtifacts) -> TrainArtifacts:
    train_artifacts.model = train_artifacts.model.to(device="cpu", dtype=torch.float32)
    if isinstance(train_artifacts.x_mean, torch.Tensor):
        train_artifacts.x_mean = train_artifacts.x_mean.detach().cpu()
    else:
        train_artifacts.x_mean = np.asarray(train_artifacts.x_mean, dtype=np.float32)
    if isinstance(train_artifacts.x_std, torch.Tensor):
        train_artifacts.x_std = train_artifacts.x_std.detach().cpu()
    else:
        train_artifacts.x_std = np.asarray(train_artifacts.x_std, dtype=np.float32)
    return train_artifacts


def resolve_parallel_devices(
    requested_device: str,
    parallel_seed_workers: int,
    *,
    runtime: MethodRuntime | None = None,
) -> list[str]:
    if parallel_seed_workers < 1:
        raise ValueError("parallel_seed_workers must be at least 1.")

    runtime = runtime or get_method_runtime("paper")
    resolved_device = runtime.resolve_device(requested_device)
    if resolved_device.type != "cuda":
        return [str(resolved_device)] * parallel_seed_workers

    if requested_device not in {"auto", "cuda"}:
        return [str(resolved_device)] * parallel_seed_workers

    n_cuda_devices = torch.cuda.device_count()
    if n_cuda_devices < 1:
        return [str(resolved_device)] * parallel_seed_workers
    return [f"cuda:{index % n_cuda_devices}" for index in range(parallel_seed_workers)]


def run_search_seed_worker(
    *,
    method: str,
    d: int,
    drift_mode: str,
    n_train_paths: int,
    n_select_valid_paths: int,
    n_test_paths: int,
    stopping_valid_ratio: float,
    horizon: float,
    n_steps: int,
    x0_dist: str,
    x0_scale: float,
    seed: int,
    train_config: TrainConfig,
    data_device: str,
    evaluate_test: bool,
) -> dict[str, Any]:
    runtime = get_method_runtime(method)
    study_spec = runtime.diffusion_study_spec(d=d, drift_mode=drift_mode)
    prepared_data = prepare_search_data(
        study_spec=study_spec,
        n_train_paths=n_train_paths,
        n_select_valid_paths=n_select_valid_paths,
        n_test_paths=n_test_paths,
        stopping_valid_ratio=stopping_valid_ratio,
        horizon=horizon,
        n_steps=n_steps,
        x0_dist=x0_dist,
        x0_scale=x0_scale,
        seed=seed,
        data_device=data_device,
        evaluate_test=evaluate_test,
        runtime=runtime,
    )
    train_artifacts, selection_metrics = run_search_training_experiment(
        prepared_data,
        d=d,
        train_config=replace_train_config_device(train_config, data_device=data_device),
        evaluate_test=evaluate_test,
        seed=seed,
        runtime=runtime,
    )
    result = make_seed_worker_result(train_artifacts, selection_metrics)
    del train_artifacts
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def replace_train_config_device(train_config: TrainConfig, *, data_device: str) -> TrainConfig:
    return dataclass_replace(train_config, device=data_device)


def make_train_config(
    runtime: MethodRuntime,
    *,
    hidden_dims: tuple[int, ...],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    min_delta: float,
    zeta: float,
    eps: float,
    activation: str,
    weight_sparsity: float,
    device: str,
    amp_dtype: str,
    compile_model: bool,
    grad_clip_norm: float | None,
    eval_batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> Any:
    kwargs: dict[str, Any] = {
        "hidden_dims": hidden_dims,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "patience": patience,
        "min_delta": min_delta,
        "zeta": zeta,
        "eps": eps,
        "activation": activation,
        "weight_sparsity": weight_sparsity,
        "device": device,
        "amp_dtype": amp_dtype,
        "compile_model": compile_model,
        "grad_clip_norm": grad_clip_norm,
        "eval_batch_size": eval_batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if runtime.init_matrix is not None:
        kwargs["init_matrix"] = runtime.init_matrix
    return runtime.train_config(**kwargs)


def write_row(csv_path: Path, fieldnames: list[str], row: dict[str, float | int | str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    if csv_path.exists():
        with csv_path.open(newline="") as handle:
            existing_fieldnames = list(csv.DictReader(handle).fieldnames or [])
        if existing_fieldnames != fieldnames:
            raise ValueError(
                f"CSV schema mismatch for {csv_path}. Use a fresh --out_dir for the architecture sweep "
                "or migrate the file explicitly before appending new rows."
            )
    with csv_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_best_rows_by_dimension(out_dir: Path, best_rows: dict[int, dict[int, dict[str, float | int | str]]]) -> None:
    best_by_dimension_dir = out_dir / "best_by_dimension"
    best_by_dimension_dir.mkdir(parents=True, exist_ok=True)
    for d, rows_by_n in sorted(best_rows.items()):
        csv_path = best_by_dimension_dir / f"best_d_{d}.csv"
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SEARCH_RESULT_FIELDNAMES)
            writer.writeheader()
            for n_train_paths in sorted(rows_by_n):
                writer.writerow(rows_by_n[n_train_paths])

        flat_csv_path = out_dir / f"best_parameters_d_{d}.csv"
        with flat_csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SEARCH_RESULT_FIELDNAMES)
            writer.writeheader()
            for n_train_paths in sorted(rows_by_n):
                writer.writerow(rows_by_n[n_train_paths])


def estimate_budget_plan(
    *,
    total_hours: float,
    dims: list[int],
    n_paths_grid: list[int],
    hidden_dims_grid: list[tuple[int, ...]],
    activation_grid: list[str],
    weight_sparsity_grid: list[float],
    lr_grid: list[float],
    weight_decay_grid: list[float],
    batch_size_grid: list[int],
    zeta_grid: list[float],
    eps_grid: list[float],
    n_seeds: int,
    num_shards: int,
) -> dict[str, Any]:
    total_pairs = len(dims) * len(n_paths_grid)
    total_configs_per_pair = (
        len(hidden_dims_grid)
        * len(activation_grid)
        * len(weight_sparsity_grid)
        * len(lr_grid)
        * len(weight_decay_grid)
        * len(batch_size_grid)
        * len(zeta_grid)
        * len(eps_grid)
    )
    configs_per_pair_this_shard = math.ceil(total_configs_per_pair / num_shards)
    total_config_seed_runs_this_shard = total_pairs * configs_per_pair_this_shard * n_seeds
    total_seconds = total_hours * 3600.0
    return {
        "total_hours": total_hours,
        "total_pairs": total_pairs,
        "total_configs_per_pair": total_configs_per_pair,
        "configs_per_pair_this_shard": configs_per_pair_this_shard,
        "n_seeds": n_seeds,
        "total_config_seed_runs_this_shard": total_config_seed_runs_this_shard,
        "target_seconds_per_seed_run": total_seconds / max(total_config_seed_runs_this_shard, 1),
        "target_seconds_per_config": total_seconds / max(total_pairs * configs_per_pair_this_shard, 1),
    }


def aggregate_best_rows_from_csvs(
    out_dir: Path,
    *,
    dims: list[int],
    n_paths_grid: list[int],
    expected_n_success: int,
    allowed_keys: set[ConfigKey] | None,
    required_fields_builder,
    require_test_metrics: bool = False,
) -> dict[int, dict[int, dict[str, str]]]:
    aggregated: dict[int, dict[int, dict[str, str]]] = {}
    for d in dims:
        aggregated[d] = {}
        for n_train_paths in n_paths_grid:
            csv_path = out_dir / f"csv_d_{d}" / f"N_{n_train_paths}" / "search_results.csv"
            required_fields = required_fields_builder(d, n_train_paths)
            completed_rows, _ = load_completed_rows(
                csv_path,
                expected_n_success=expected_n_success,
                allowed_keys=allowed_keys,
                required_fields=required_fields,
                require_test_metrics=require_test_metrics,
            )
            if not completed_rows:
                continue
            aggregated[d][n_train_paths] = min(
                completed_rows.values(), key=lambda row: float(row[SEARCH_SELECTION_FIELD])
            )
    return aggregated


def summarize_existing_results(
    out_dir: Path,
    *,
    dims: list[int],
    n_paths_grid: list[int],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "completed_pairs": 0,
        "in_progress_pairs": 0,
        "missing_pairs": 0,
        "pairs": [],
    }
    for d in dims:
        for n_train_paths in n_paths_grid:
            csv_path = out_dir / f"csv_d_{d}" / f"N_{n_train_paths}" / "search_results.csv"
            state_dir = out_dir / f"csv_d_{d}" / f"N_{n_train_paths}" / "partial_states"
            pair_payload: dict[str, Any] = {
                "d": d,
                "N": n_train_paths,
                "status": "missing",
                "completed_configs": 0,
                "best_valid_label_mse": None,
            }
            if csv_path.exists():
                with csv_path.open(newline="") as handle:
                    rows = [dict(row) for row in csv.DictReader(handle)]
                completed_rows = [row for row in rows if row.get("n_success")]
                pair_payload["completed_configs"] = len(completed_rows)
                if completed_rows:
                    best_row = min(completed_rows, key=lambda row: float(row[SEARCH_SELECTION_FIELD]))
                    pair_payload["best_valid_label_mse"] = float(best_row[SEARCH_SELECTION_FIELD])
                if state_dir.exists() and any(state_dir.iterdir()):
                    pair_payload["status"] = "in_progress"
                    summary["in_progress_pairs"] += 1
                else:
                    pair_payload["status"] = "completed"
                    summary["completed_pairs"] += 1
            else:
                summary["missing_pairs"] += 1
            summary["pairs"].append(pair_payload)
    return summary


def package_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def cuda_inventory() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"available": False, "device_count": 0, "devices": []}

    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "index": index,
                "name": props.name,
                "total_memory_gb": props.total_memory / (1024**3),
                "major": props.major,
                "minor": props.minor,
                "multi_processor_count": props.multi_processor_count,
            }
        )
    return {"available": True, "device_count": len(devices), "devices": devices}


def write_run_context(
    out_dir: Path,
    *,
    args: argparse.Namespace,
    method: str,
    runtime: MethodRuntime,
    dims: list[int],
    n_paths_grid: list[int],
    hidden_dims_grid: list[tuple[int, ...]],
    activation_grid: list[str],
    weight_sparsity_grid: list[float],
    lr_grid: list[float],
    weight_decay_grid: list[float],
    batch_size_grid: list[int],
    zeta_grid: list[float],
    eps_grid: list[float],
) -> Path:
    try:
        resolved_device = str(runtime.resolve_device(args.device))
    except Exception as exc:
        resolved_device = f"unresolved: {exc}"

    payload = {
        "schema_version": 1,
        "method": method,
        "spodnet_init_matrix": runtime.init_matrix,
        "argv": list(sys.argv),
        "args": vars(args),
        "grids": {
            "dims": dims,
            "n_paths_grid": n_paths_grid,
            "hidden_dims_grid": [list(hidden_dims) for hidden_dims in hidden_dims_grid],
            "activation_grid": activation_grid,
            "weight_sparsity_grid": weight_sparsity_grid,
            "lr_grid": lr_grid,
            "weight_decay_grid": weight_decay_grid,
            "batch_size_grid": batch_size_grid,
            "zeta_grid": zeta_grid,
            "eps_grid": eps_grid,
        },
        "reproducibility": {
            "base_seed": args.base_seed,
            "n_seeds": args.n_seeds,
            "seed_formula": "base_seed + 1_000_000 * d + 10_000 * seed_offset + n_train_paths",
            "requested_device": args.device,
            "resolved_device": resolved_device,
            "amp_dtype": args.amp_dtype,
            "compile_model": args.compile_model,
        },
        "packages": {
            "python": platform.python_version(),
            "numpy": package_version("numpy"),
            "torch": package_version("torch"),
            "tqdm": package_version("tqdm"),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "cuda": cuda_inventory(),
        "paths": {
            "out_dir": str(out_dir.resolve()),
            "checkpoints_dir": str((out_dir / "checkpoints").resolve()),
            "best_parameters": str((out_dir / "best_parameters.json").resolve()),
            "run_summary": str((out_dir / "run_summary.json").resolve()),
        },
    }
    context_path = out_dir / "run_context.json"
    context_path.write_text(json.dumps(payload, indent=2))
    return context_path


def build_best_parameters_payload(
    *,
    args: argparse.Namespace,
    method: str,
    runtime: MethodRuntime,
    n_paths_grid: list[int],
    best_rows: dict[int, dict[int, dict[str, float | int | str]]],
) -> dict[str, Any]:
    return {
        "method": method,
        "spodnet_init_matrix": runtime.init_matrix,
        "drift_mode": args.drift_mode,
        "diffusion_spec": {
            "alpha0": 1.0,
            "alpha": 3.0,
            "beta": 2.0,
            "nu": 1.0,
        },
        "simulation_protocol": {
            "type": "independent_path_sets",
            "n_paths_grid": n_paths_grid,
            "n_selection_valid_paths": args.n_valid_paths,
            "stopping_valid_ratio": args.stopping_valid_ratio,
            "n_test_paths": args.n_test_paths,
            "test_seed_offset": 3,
            "horizon": args.horizon,
            "n_steps": args.n_steps,
            "x0_dist": args.x0_dist,
            "x0_scale": args.x0_scale,
        },
        "evaluation_protocol": {
            "n_valid_paths": args.n_valid_paths,
            "n_test_paths": args.n_test_paths,
            "evaluate_test": args.evaluate_test,
            "test_used_for_selection": False,
        },
        "training_metadata": {
            "epochs": args.epochs,
            "patience": args.patience,
            "min_delta": args.min_delta,
            "activation_grid": args.activation_grid,
            "weight_sparsity_grid": args.weight_sparsity_grid,
            "n_seeds": args.n_seeds,
            "device": args.device,
            "amp_dtype": args.amp_dtype,
            "compile_model": args.compile_model,
            "grad_clip_norm": args.grad_clip_norm,
            "eval_batch_size": args.eval_batch_size,
            "num_workers": args.num_workers,
            "pin_memory": args.pin_memory,
            "parallel_seed_workers": args.parallel_seed_workers,
        },
        "best_parameters": {
            str(d): {str(n_train_paths): row for n_train_paths, row in sorted(rows_by_n.items())}
            for d, rows_by_n in sorted(best_rows.items())
            if rows_by_n
        },
    }


def write_combined_run_summary(root_out_dir: Path, method_summaries: dict[str, dict[str, Any]]) -> Path:
    payload = {
        "schema_version": 1,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_dir": str(root_out_dir.resolve()),
        "methods": method_summaries,
    }
    combined_path = root_out_dir / "combined_run_summary.json"
    combined_path.write_text(json.dumps(payload, indent=2))
    return combined_path


def validate_args_and_grids(args: argparse.Namespace) -> dict[str, Any]:
    dims = parse_int_grid(args.dims)
    n_paths_grid = parse_int_grid(args.n_paths_grid)
    hidden_dims_grid = parse_hidden_dims_grid(args.hidden_dims_grid)
    activation_grid = parse_activation_grid(args.activation_grid)
    weight_sparsity_grid = parse_sparsity_grid(args.weight_sparsity_grid)
    lr_grid = parse_float_grid(args.lr_grid)
    weight_decay_grid = parse_float_grid(args.weight_decay_grid)
    batch_size_grid = parse_int_grid(args.batch_size_grid)
    zeta_grid = parse_float_grid(args.zeta_grid)
    eps_grid = parse_float_grid(args.eps_grid)

    if args.n_valid_paths < 1 or args.n_test_paths < 1:
        raise ValueError("n_valid_paths and n_test_paths must be positive.")
    if not 0.0 < args.stopping_valid_ratio < 1.0:
        raise ValueError("stopping_valid_ratio must be in (0, 1).")
    if args.num_shards < 1:
        raise ValueError("num_shards must be at least 1.")
    if args.parallel_seed_workers < 1:
        raise ValueError("parallel_seed_workers must be at least 1.")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard_index must be in [0, num_shards).")
    if args.target_total_hours is not None and args.target_total_hours <= 0.0:
        raise ValueError("target_total_hours must be positive.")

    return {
        "dims": dims,
        "n_paths_grid": n_paths_grid,
        "hidden_dims_grid": hidden_dims_grid,
        "activation_grid": activation_grid,
        "weight_sparsity_grid": weight_sparsity_grid,
        "lr_grid": lr_grid,
        "weight_decay_grid": weight_decay_grid,
        "batch_size_grid": batch_size_grid,
        "zeta_grid": zeta_grid,
        "eps_grid": eps_grid,
    }


def run_method_search(
    *,
    args: argparse.Namespace,
    method: str,
    root_out_dir: Path,
    parsed: dict[str, Any],
    run_started_at: float,
) -> dict[str, Any]:
    runtime = get_method_runtime(method)
    dims: list[int] = parsed["dims"]
    n_paths_grid: list[int] = parsed["n_paths_grid"]
    hidden_dims_grid: list[tuple[int, ...]] = parsed["hidden_dims_grid"]
    activation_grid: list[str] = parsed["activation_grid"]
    weight_sparsity_grid: list[float] = parsed["weight_sparsity_grid"]
    lr_grid: list[float] = parsed["lr_grid"]
    weight_decay_grid: list[float] = parsed["weight_decay_grid"]
    batch_size_grid: list[int] = parsed["batch_size_grid"]
    zeta_grid: list[float] = parsed["zeta_grid"]
    eps_grid: list[float] = parsed["eps_grid"]

    out_dir = root_out_dir / runtime.output_name
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = out_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    run_context_path = write_run_context(
        out_dir,
        args=args,
        method=method,
        runtime=runtime,
        dims=dims,
        n_paths_grid=n_paths_grid,
        hidden_dims_grid=hidden_dims_grid,
        activation_grid=activation_grid,
        weight_sparsity_grid=weight_sparsity_grid,
        lr_grid=lr_grid,
        weight_decay_grid=weight_decay_grid,
        batch_size_grid=batch_size_grid,
        zeta_grid=zeta_grid,
        eps_grid=eps_grid,
    )

    if args.target_total_hours is not None:
        budget_plan = estimate_budget_plan(
            total_hours=args.target_total_hours,
            dims=dims,
            n_paths_grid=n_paths_grid,
            hidden_dims_grid=hidden_dims_grid,
            activation_grid=activation_grid,
            weight_sparsity_grid=weight_sparsity_grid,
            lr_grid=lr_grid,
            weight_decay_grid=weight_decay_grid,
            batch_size_grid=batch_size_grid,
            zeta_grid=zeta_grid,
            eps_grid=eps_grid,
            n_seeds=args.n_seeds,
            num_shards=args.num_shards,
        )
        print(json.dumps({"method": method, "budget_plan": budget_plan}, indent=2))

    def required_fields_builder(d: int, n_train_paths: int) -> dict[str, str]:
        return {
            "d": str(d),
            "n_train_paths": str(n_train_paths),
            "n_valid_paths": str(args.n_valid_paths),
            "n_test_paths": str(args.n_test_paths),
        }

    full_search_space_keys = {
        make_config_key(
            hidden_dims=hidden_dims,
            activation=activation,
            weight_sparsity=weight_sparsity,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            zeta=zeta,
            eps=eps,
        )
        for hidden_dims, activation, weight_sparsity, lr, weight_decay, batch_size, zeta, eps in itertools.product(
            hidden_dims_grid,
            activation_grid,
            weight_sparsity_grid,
            lr_grid,
            weight_decay_grid,
            batch_size_grid,
            zeta_grid,
            eps_grid,
        )
    }

    if args.aggregate_only:
        best_rows = aggregate_best_rows_from_csvs(
            out_dir,
            dims=dims,
            n_paths_grid=n_paths_grid,
            expected_n_success=args.n_seeds,
            allowed_keys=full_search_space_keys,
            required_fields_builder=required_fields_builder,
            require_test_metrics=args.evaluate_test,
        )
        best_parameters_path = out_dir / "best_parameters.json"
        best_parameters_path.write_text(
            json.dumps(
                build_best_parameters_payload(
                    args=args,
                    method=method,
                    runtime=runtime,
                    n_paths_grid=n_paths_grid,
                    best_rows=best_rows,
                ),
                indent=2,
            )
        )
        write_best_rows_by_dimension(out_dir, best_rows)
        run_summary = summarize_existing_results(out_dir, dims=dims, n_paths_grid=n_paths_grid)
        run_summary_path = out_dir / "run_summary.json"
        run_summary_path.write_text(json.dumps(run_summary, indent=2))
        print(f"[{method}] Best parameters saved to: {best_parameters_path.resolve()}")
        print(f"[{method}] Run summary saved to: {run_summary_path.resolve()}")
        return {
            "method": method,
            "out_dir": str(out_dir.resolve()),
            "run_context_path": str(run_context_path.resolve()),
            "best_parameters_path": str(best_parameters_path.resolve()),
            "run_summary_path": str(run_summary_path.resolve()),
            "run_summary": run_summary,
            "budget_stopped": False,
        }

    if args.summary_only:
        run_summary = summarize_existing_results(out_dir, dims=dims, n_paths_grid=n_paths_grid)
        run_summary_path = out_dir / "run_summary.json"
        run_summary_path.write_text(json.dumps(run_summary, indent=2))
        best_rows = aggregate_best_rows_from_csvs(
            out_dir,
            dims=dims,
            n_paths_grid=n_paths_grid,
            expected_n_success=args.n_seeds,
            allowed_keys=full_search_space_keys,
            required_fields_builder=required_fields_builder,
            require_test_metrics=args.evaluate_test,
        )
        write_best_rows_by_dimension(out_dir, best_rows)
        print(f"[{method}] Run summary saved to: {run_summary_path.resolve()}")
        for pair in run_summary["pairs"]:
            print(pair)
        return {
            "method": method,
            "out_dir": str(out_dir.resolve()),
            "run_context_path": str(run_context_path.resolve()),
            "run_summary_path": str(run_summary_path.resolve()),
            "run_summary": run_summary,
            "budget_stopped": False,
        }

    fieldnames = list(SEARCH_RESULT_FIELDNAMES)
    best_rows: dict[int, dict[int, dict[str, float | int | str]]] = {}
    budget_stopped = False

    for d in dims:
        study_spec = runtime.diffusion_study_spec(d=d, drift_mode=args.drift_mode)
        best_rows[d] = {}

        for n_train_paths in n_paths_grid:
            csv_dir = out_dir / f"csv_d_{d}" / f"N_{n_train_paths}"
            csv_path = csv_dir / "search_results.csv"
            seed_results_path = csv_dir / "seed_results.csv"
            state_dir = csv_dir / "partial_states"
            prepared_by_seed: dict[int, SearchPreparedData] = {}
            required_fields = required_fields_builder(d, n_train_paths)

            def get_prepared(seed: int) -> SearchPreparedData:
                prepared = prepared_by_seed.get(seed)
                if prepared is None:
                    prepared = prepare_search_data(
                        study_spec=study_spec,
                        n_train_paths=n_train_paths,
                        n_select_valid_paths=args.n_valid_paths,
                        n_test_paths=args.n_test_paths,
                        stopping_valid_ratio=args.stopping_valid_ratio,
                        horizon=args.horizon,
                        n_steps=args.n_steps,
                        x0_dist=args.x0_dist,
                        x0_scale=args.x0_scale,
                        seed=seed,
                        data_device=runtime.resolve_device(args.device),
                        evaluate_test=args.evaluate_test,
                        runtime=runtime,
                    )
                    prepared_by_seed[seed] = prepared
                return prepared

            best_row_for_pair: dict[str, float | int | str] | None = None
            search_space = list(
                itertools.product(
                    hidden_dims_grid,
                    activation_grid,
                    weight_sparsity_grid,
                    lr_grid,
                    weight_decay_grid,
                    batch_size_grid,
                    zeta_grid,
                    eps_grid,
                )
            )
            shard_search_space = [
                config for index, config in enumerate(search_space) if index % args.num_shards == args.shard_index
            ]
            search_space_keys = {
                make_config_key(
                    hidden_dims=hidden_dims,
                    activation=activation,
                    weight_sparsity=weight_sparsity,
                    lr=lr,
                    weight_decay=weight_decay,
                    batch_size=batch_size,
                    zeta=zeta,
                    eps=eps,
                )
                for hidden_dims, activation, weight_sparsity, lr, weight_decay, batch_size, zeta, eps in shard_search_space
            }
            completed_rows, duplicate_count = load_completed_rows(
                csv_path,
                expected_n_success=args.n_seeds,
                allowed_keys=search_space_keys,
                required_fields=required_fields,
                require_test_metrics=args.evaluate_test,
            )
            if completed_rows:
                best_row_for_pair = min(completed_rows.values(), key=lambda row: float(row[SEARCH_SELECTION_FIELD]))
                print(
                    f"[{method}] d={d}, N={n_train_paths}: resuming from "
                    f"{len(completed_rows)}/{len(shard_search_space)} completed configurations on shard "
                    f"{args.shard_index + 1}/{args.num_shards}"
                )
                if duplicate_count > 0:
                    print(
                        f"[{method}] d={d}, N={n_train_paths}: ignoring {duplicate_count} "
                        f"duplicate completed rows in {csv_path.name}"
                    )
            progress_description = f"{method}: d={d}, N={n_train_paths}"
            progress_bar = None if tqdm is None else tqdm(
                total=len(shard_search_space),
                initial=len(completed_rows),
                desc=progress_description,
                unit="config",
            )
            if progress_bar is not None and best_row_for_pair is not None:
                progress_bar.set_postfix(best_valid_label_mse=f"{float(best_row_for_pair[SEARCH_SELECTION_FIELD]):.3e}")

            for hidden_dims, activation, weight_sparsity, lr, weight_decay, batch_size, zeta, eps in shard_search_space:
                if args.stop_when_budget_spent and args.target_total_hours is not None:
                    elapsed_seconds = time.perf_counter() - run_started_at
                    if elapsed_seconds >= args.target_total_hours * 3600.0:
                        budget_stopped = True
                        break
                config_key = make_config_key(
                    hidden_dims=hidden_dims,
                    activation=activation,
                    weight_sparsity=weight_sparsity,
                    lr=lr,
                    weight_decay=weight_decay,
                    batch_size=batch_size,
                    zeta=zeta,
                    eps=eps,
                )
                if config_key in completed_rows:
                    continue

                valid_true_values: list[float] = []
                valid_label_values: list[float] = []
                test_true_values: list[float | None] = []
                test_label_values: list[float | None] = []
                best_epochs: list[float] = []
                best_seed_result = None
                best_seed = None
                best_seed_valid_label_mse = float("inf")
                best_seed_valid_true_mse = float("inf")
                active_parameter_count_value: int | str = ""
                total_parameter_count_value: int | str = ""
                state_path = make_state_path(state_dir, config_key)
                partial_state = load_partial_state(
                    state_path,
                    config_key=config_key,
                    required_fields=required_fields,
                    evaluate_test=args.evaluate_test,
                )
                seed_trace_state = load_seed_trace_state(
                    seed_results_path,
                    config_key=config_key,
                    required_fields=required_fields,
                    evaluate_test=args.evaluate_test,
                )
                train_config = make_train_config(
                    runtime,
                    hidden_dims=hidden_dims,
                    epochs=args.epochs,
                    batch_size=batch_size,
                    lr=lr,
                    weight_decay=weight_decay,
                    patience=args.patience,
                    min_delta=args.min_delta,
                    zeta=zeta,
                    eps=eps,
                    activation=activation,
                    weight_sparsity=weight_sparsity,
                    device=args.device,
                    amp_dtype=args.amp_dtype,
                    compile_model=args.compile_model,
                    grad_clip_norm=args.grad_clip_norm,
                    eval_batch_size=args.eval_batch_size,
                    num_workers=args.num_workers,
                    pin_memory=args.pin_memory,
                )
                parallel_seed_workers = min(args.parallel_seed_workers, args.n_seeds)
                parallel_seed_devices = resolve_parallel_devices(
                    args.device,
                    parallel_seed_workers,
                    runtime=runtime,
                )
                restored_state = seed_trace_state
                if len(seed_trace_state["completed_seed_offsets"]) < len(partial_state["completed_seed_offsets"]):
                    restored_state = partial_state
                valid_true_values = list(restored_state["valid_true_values"])
                valid_label_values = list(restored_state["valid_label_values"])
                test_true_values = list(restored_state["test_true_values"])
                test_label_values = list(restored_state["test_label_values"])
                best_epochs = list(restored_state["best_epochs"])
                completed_seed_offsets = set(int(value) for value in restored_state["completed_seed_offsets"])
                best_seed = restored_state["best_seed"]
                if restored_state["best_seed_valid_label_mse"] is not None:
                    best_seed_valid_label_mse = float(restored_state["best_seed_valid_label_mse"])
                if restored_state["best_seed_valid_true_mse"] is not None:
                    best_seed_valid_true_mse = float(restored_state["best_seed_valid_true_mse"])
                if restored_state.get("active_parameter_count") is not None:
                    active_parameter_count_value = int(restored_state["active_parameter_count"])
                if restored_state.get("total_parameter_count") is not None:
                    total_parameter_count_value = int(restored_state["total_parameter_count"])

                pending_seed_offsets = [
                    seed_offset for seed_offset in range(args.n_seeds) if seed_offset not in completed_seed_offsets
                ]
                if parallel_seed_workers == 1:
                    for seed_offset in pending_seed_offsets:
                        seed = make_experiment_seed(args.base_seed, d, n_train_paths, seed_offset)
                        prepared = get_prepared(seed)
                        train_artifacts, selection_metrics = run_search_training_experiment(
                            prepared,
                            d=study_spec.d,
                            train_config=train_config,
                            evaluate_test=args.evaluate_test,
                            seed=seed,
                            runtime=runtime,
                        )
                        train_artifacts = move_artifacts_to_cpu(train_artifacts)
                        active_parameter_count_value = train_artifacts.active_parameter_count
                        total_parameter_count_value = train_artifacts.total_parameter_count
                        seed_row = {
                            "d": d,
                            "n_train_paths": n_train_paths,
                            "n_valid_paths": args.n_valid_paths,
                            "n_test_paths": args.n_test_paths,
                            "hidden_dims": ",".join(str(value) for value in hidden_dims),
                            "activation": activation,
                            "weight_sparsity": weight_sparsity,
                            "lr": lr,
                            "weight_decay": weight_decay,
                            "batch_size": batch_size,
                            "zeta": zeta,
                            "eps": eps,
                            "active_parameter_count": active_parameter_count_value,
                            "total_parameter_count": total_parameter_count_value,
                            "seed_offset": seed_offset,
                            "seed": seed,
                            "valid_true_mse": float(selection_metrics["true"]["mse"]),
                            "valid_label_mse": float(selection_metrics["label"]["mse"]),
                            "test_true_mse": (
                                float(selection_metrics["test_true"]["mse"]) if args.evaluate_test else ""
                            ),
                            "test_label_mse": (
                                float(selection_metrics["test_label"]["mse"]) if args.evaluate_test else ""
                            ),
                            "best_epoch": float(train_artifacts.best_epoch),
                        }
                        write_row(
                            seed_results_path,
                            seed_result_fieldnames(evaluate_test=args.evaluate_test),
                            seed_row,
                        )
                        valid_true_values.append(selection_metrics["true"]["mse"])
                        valid_label_values.append(selection_metrics["label"]["mse"])
                        test_true_values.append(
                            selection_metrics["test_true"]["mse"] if args.evaluate_test else None
                        )
                        test_label_values.append(
                            selection_metrics["test_label"]["mse"] if args.evaluate_test else None
                        )
                        best_epochs.append(float(train_artifacts.best_epoch))
                        current_valid_label_mse = float(selection_metrics["label"]["mse"])
                        if current_valid_label_mse < best_seed_valid_label_mse:
                            best_seed_valid_label_mse = current_valid_label_mse
                            best_seed_valid_true_mse = float(selection_metrics["true"]["mse"])
                            best_seed_result = train_artifacts
                            best_seed = seed
                        completed_seed_offsets.add(seed_offset)
                        save_partial_state(
                            state_path,
                            config_key=config_key,
                            required_fields=required_fields,
                            evaluate_test=args.evaluate_test,
                            state={
                                "completed_seed_offsets": sorted(completed_seed_offsets),
                                "valid_true_values": valid_true_values,
                                "valid_label_values": valid_label_values,
                                "test_true_values": test_true_values,
                                "test_label_values": test_label_values,
                                "best_epochs": best_epochs,
                                "best_seed": best_seed,
                                "best_seed_valid_label_mse": best_seed_valid_label_mse,
                                "best_seed_valid_true_mse": best_seed_valid_true_mse,
                                "active_parameter_count": active_parameter_count_value,
                                "total_parameter_count": total_parameter_count_value,
                            },
                        )
                else:
                    mp_context = mp.get_context("spawn")
                    with concurrent.futures.ProcessPoolExecutor(
                        max_workers=parallel_seed_workers,
                        mp_context=mp_context,
                    ) as executor:
                        future_to_seed_offset: dict[concurrent.futures.Future, tuple[int, int]] = {}
                        for task_index, seed_offset in enumerate(pending_seed_offsets):
                            seed = make_experiment_seed(args.base_seed, d, n_train_paths, seed_offset)
                            worker_device = parallel_seed_devices[task_index % len(parallel_seed_devices)]
                            future = executor.submit(
                                run_search_seed_worker,
                                method=method,
                                d=study_spec.d,
                                drift_mode=args.drift_mode,
                                n_train_paths=n_train_paths,
                                n_select_valid_paths=args.n_valid_paths,
                                n_test_paths=args.n_test_paths,
                                stopping_valid_ratio=args.stopping_valid_ratio,
                                horizon=args.horizon,
                                n_steps=args.n_steps,
                                x0_dist=args.x0_dist,
                                x0_scale=args.x0_scale,
                                seed=seed,
                                train_config=train_config,
                                data_device=worker_device,
                                evaluate_test=args.evaluate_test,
                            )
                            future_to_seed_offset[future] = (seed_offset, seed)

                        for future in concurrent.futures.as_completed(future_to_seed_offset):
                            seed_offset, seed = future_to_seed_offset[future]
                            seed_worker_result = future.result()
                            selection_metrics = seed_worker_result["selection_metrics"]
                            active_parameter_count_value = int(seed_worker_result["active_parameter_count"])
                            total_parameter_count_value = int(seed_worker_result["total_parameter_count"])
                            seed_row = {
                                "d": d,
                                "n_train_paths": n_train_paths,
                                "n_valid_paths": args.n_valid_paths,
                                "n_test_paths": args.n_test_paths,
                                "hidden_dims": ",".join(str(value) for value in hidden_dims),
                                "activation": activation,
                                "weight_sparsity": weight_sparsity,
                                "lr": lr,
                                "weight_decay": weight_decay,
                                "batch_size": batch_size,
                                "zeta": zeta,
                                "eps": eps,
                                "active_parameter_count": active_parameter_count_value,
                                "total_parameter_count": total_parameter_count_value,
                                "seed_offset": seed_offset,
                                "seed": seed,
                                "valid_true_mse": float(selection_metrics["true"]["mse"]),
                                "valid_label_mse": float(selection_metrics["label"]["mse"]),
                                "test_true_mse": (
                                    float(selection_metrics["test_true"]["mse"]) if args.evaluate_test else ""
                                ),
                                "test_label_mse": (
                                    float(selection_metrics["test_label"]["mse"]) if args.evaluate_test else ""
                                ),
                                "best_epoch": float(seed_worker_result["best_epoch"]),
                            }
                            write_row(
                                seed_results_path,
                                seed_result_fieldnames(evaluate_test=args.evaluate_test),
                                seed_row,
                            )
                            valid_true_values.append(selection_metrics["true"]["mse"])
                            valid_label_values.append(selection_metrics["label"]["mse"])
                            test_true_values.append(
                                selection_metrics["test_true"]["mse"] if args.evaluate_test else None
                            )
                            test_label_values.append(
                                selection_metrics["test_label"]["mse"] if args.evaluate_test else None
                            )
                            best_epochs.append(float(seed_worker_result["best_epoch"]))
                            current_valid_label_mse = float(selection_metrics["label"]["mse"])
                            if current_valid_label_mse < best_seed_valid_label_mse:
                                best_seed_valid_label_mse = current_valid_label_mse
                                best_seed_valid_true_mse = float(selection_metrics["true"]["mse"])
                                best_seed = seed
                            completed_seed_offsets.add(seed_offset)
                            save_partial_state(
                                state_path,
                                config_key=config_key,
                                required_fields=required_fields,
                                evaluate_test=args.evaluate_test,
                                state={
                                    "completed_seed_offsets": sorted(completed_seed_offsets),
                                    "valid_true_values": valid_true_values,
                                    "valid_label_values": valid_label_values,
                                    "test_true_values": test_true_values,
                                    "test_label_values": test_label_values,
                                    "best_epochs": best_epochs,
                                    "best_seed": best_seed,
                                    "best_seed_valid_label_mse": best_seed_valid_label_mse,
                                    "best_seed_valid_true_mse": best_seed_valid_true_mse,
                                    "active_parameter_count": active_parameter_count_value,
                                    "total_parameter_count": total_parameter_count_value,
                                },
                            )

                if not (
                    len(valid_true_values)
                    == len(valid_label_values)
                    == len(test_true_values)
                    == len(test_label_values)
                    == len(best_epochs)
                    == args.n_seeds
                ):
                    raise ValueError(
                        f"Expected {args.n_seeds} successful runs for method={method}, "
                        f"d={d}, N={n_train_paths}, config={config_key}, got {len(valid_true_values)}."
                    )

                row = {
                    "d": d,
                    "n_train_paths": n_train_paths,
                    "n_valid_paths": args.n_valid_paths,
                    "n_test_paths": args.n_test_paths,
                    "hidden_dims": ",".join(str(value) for value in hidden_dims),
                    "activation": activation,
                    "weight_sparsity": weight_sparsity,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "batch_size": batch_size,
                    "zeta": zeta,
                    "eps": eps,
                    "active_parameter_count": active_parameter_count_value,
                    "total_parameter_count": total_parameter_count_value,
                    "n_success": len(valid_true_values),
                    "valid_true_mse_mean": mean(valid_true_values),
                    "test_true_mse_mean": (
                        mean([float(value) for value in test_true_values if value is not None])
                        if args.evaluate_test
                        else ""
                    ),
                    "valid_label_mse_mean": mean(valid_label_values),
                    "test_label_mse_mean": (
                        mean([float(value) for value in test_label_values if value is not None])
                        if args.evaluate_test
                        else ""
                    ),
                    "best_epoch_mean": mean(best_epochs),
                    "checkpoint_path": "",
                }

                if best_row_for_pair is None or float(row[SEARCH_SELECTION_FIELD]) < float(best_row_for_pair[SEARCH_SELECTION_FIELD]):
                    assert best_seed is not None
                    if best_seed_result is None:
                        prepared = get_prepared(best_seed)
                        best_seed_result, _ = run_search_training_experiment(
                            prepared,
                            d=study_spec.d,
                            train_config=train_config,
                            evaluate_test=args.evaluate_test,
                            seed=best_seed,
                            runtime=runtime,
                        )
                        active_parameter_count_value = best_seed_result.active_parameter_count
                        total_parameter_count_value = best_seed_result.total_parameter_count
                    row["active_parameter_count"] = active_parameter_count_value
                    row["total_parameter_count"] = total_parameter_count_value
                    config_digest = hashlib.sha1("|".join(config_key).encode("utf-8")).hexdigest()[:16]
                    checkpoint_path = checkpoints_dir / f"best_model_{method}_d{d}_N{n_train_paths}_{config_digest}.npz"
                    metadata = {
                        "method": method,
                        "spodnet_init_matrix": runtime.init_matrix,
                        "architecture": {
                            "activation": activation,
                            "weight_sparsity": weight_sparsity,
                            "active_parameter_count": active_parameter_count_value,
                            "total_parameter_count": total_parameter_count_value,
                        },
                        "seed": best_seed,
                        "drift_mode": args.drift_mode,
                        "diffusion_spec": {
                            "alpha0": study_spec.alpha0,
                            "alpha": study_spec.alpha,
                            "beta": study_spec.beta,
                            "nu": study_spec.nu,
                        },
                        "simulation_protocol": {
                            "type": "independent_path_sets",
                            "n_train_paths": n_train_paths,
                            "n_selection_valid_paths": args.n_valid_paths,
                            "stopping_valid_ratio": args.stopping_valid_ratio,
                            "n_test_paths": args.n_test_paths,
                            "test_seed_offset": 3,
                            "horizon": args.horizon,
                            "n_steps": args.n_steps,
                            "x0_dist": args.x0_dist,
                            "x0_scale": args.x0_scale,
                        },
                        "checkpoint_role": "diagnostic_best_seed_checkpoint",
                        "selection_metric": SEARCH_SELECTION_FIELD,
                        "test_used_for_selection": False,
                        "checkpoint_seed_valid_label_mse": best_seed_valid_label_mse,
                        "checkpoint_seed_valid_true_mse": best_seed_valid_true_mse,
                    }
                    runtime.save_model_checkpoint(
                        checkpoint_path,
                        artifacts=best_seed_result,
                        train_config=make_seeded_train_config(train_config, int(best_seed)),
                        d=d,
                        metadata=metadata,
                    )
                    row["checkpoint_path"] = str(checkpoint_path.resolve())
                    best_row_for_pair = row

                write_row(csv_path, fieldnames, row)
                if state_path.exists():
                    state_path.unlink()
                if progress_bar is not None:
                    progress_bar.update(1)
                    if best_row_for_pair is not None:
                        progress_bar.set_postfix(
                            best_valid_label_mse=f"{float(best_row_for_pair[SEARCH_SELECTION_FIELD]):.3e}"
                        )

            if budget_stopped:
                if progress_bar is not None:
                    progress_bar.close()
                break

            if progress_bar is not None:
                progress_bar.close()

            if best_row_for_pair is None:
                raise ValueError(f"No hyperparameter run completed for method={method}, d={d}, N={n_train_paths}.")

            best_rows[d][n_train_paths] = best_row_for_pair

        if budget_stopped:
            break

    best_parameters_path = out_dir / "best_parameters.json"
    best_parameters_path.write_text(
        json.dumps(
            build_best_parameters_payload(
                args=args,
                method=method,
                runtime=runtime,
                n_paths_grid=n_paths_grid,
                best_rows=best_rows,
            ),
            indent=2,
        )
    )
    write_best_rows_by_dimension(out_dir, best_rows)

    run_summary = summarize_existing_results(out_dir, dims=dims, n_paths_grid=n_paths_grid)
    run_summary_path = out_dir / "run_summary.json"
    run_summary_path.write_text(json.dumps(run_summary, indent=2))

    figures_root = out_dir / "figures" / "hyperparameter_summary"
    for n_train_paths in n_paths_grid:
        rows_for_n = {
            d: best_rows[d][n_train_paths]
            for d in dims
            if d in best_rows and n_train_paths in best_rows[d]
        }
        if rows_for_n:
            runtime.plot_hyperparameter_summary(rows_for_n, figures_root / f"hyperparameter_summary_N_{n_train_paths}.png")

    print(f"[{method}] Best parameters saved to: {best_parameters_path.resolve()}")
    print(f"[{method}] Run summary saved to: {run_summary_path.resolve()}")
    for d in dims:
        for n_train_paths in n_paths_grid:
            if d in best_rows and n_train_paths in best_rows[d]:
                row = best_rows[d][n_train_paths]
                print(f"[{method}] d={d}, N={n_train_paths}: {row}")

    return {
        "method": method,
        "out_dir": str(out_dir.resolve()),
        "run_context_path": str(run_context_path.resolve()),
        "best_parameters_path": str(best_parameters_path.resolve()),
        "run_summary_path": str(run_summary_path.resolve()),
        "run_summary": run_summary,
        "budget_stopped": budget_stopped,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hyperparameter search for SPD diffusion-matrix estimation over pairs (N, d)."
    )
    parser.add_argument(
        "--method",
        action="append",
        choices=CANONICAL_METHODS,
        default=None,
        help="Repeatable method selector. Omit to run paper, identity, and qv_average.",
    )
    parser.add_argument("--dims", type=str, default="1,2")
    parser.add_argument("--n_paths_grid", type=str, default="100,200,500,1000,2000,5000")
    parser.add_argument("--drift_mode", type=str, default="one_minus_x", choices=["one_minus_x", "zero", "constant_one"])
    parser.add_argument("--hidden_dims_grid", type=str, default="16,16,16;16,33,16;32,32,32;32,64,32")
    parser.add_argument(
        "--activation_grid",
        type=str,
        default="tanh",
        help="Comma-separated backbone activations. Supported values: tanh,relu.",
    )
    parser.add_argument(
        "--weight_sparsity_grid",
        "--sparsity_grid",
        type=str,
        default="0.0",
        help="Comma-separated fixed zero-weight rates. Values may be fractions or percentages, e.g. 0,25,50%%,75%%.",
    )
    parser.add_argument("--lr_grid", type=str, default="1e-3,5e-4,2e-4")
    parser.add_argument("--weight_decay_grid", type=str, default="0.0")
    parser.add_argument("--batch_size_grid", type=str, default="256")
    parser.add_argument("--zeta_grid", type=str, default="1.0")
    parser.add_argument("--eps_grid", type=str, default="1e-3")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--n_seeds", type=int, default=2)
    parser.add_argument("--base_seed", type=int, default=123)
    parser.add_argument("--horizon", type=float, default=1.0)
    parser.add_argument("--n_steps", type=int, default=100)
    parser.add_argument("--x0_dist", type=str, default="gaussian", choices=["zero", "gaussian", "uniform"])
    parser.add_argument("--x0_scale", type=float, default=1.0)
    parser.add_argument("--n_valid_paths", type=int, default=1000)
    parser.add_argument("--n_test_paths", type=int, default=1000)
    parser.add_argument(
        "--evaluate_test",
        action="store_true",
        help="Evaluate an independent test set. Requires singleton hyperparameter grids.",
    )
    parser.add_argument("--stopping_valid_ratio", type=float, default=0.2)
    parser.add_argument("--target_total_hours", type=float, default=None)
    parser.add_argument("--stop_when_budget_spent", action="store_true")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--summary_only", action="store_true")
    parser.add_argument("--aggregate_only", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp_dtype", type=str, default="auto", choices=["auto", "bf16", "none"])
    parser.add_argument("--compile_model", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--eval_batch_size", type=int, default=8192)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--parallel_seed_workers", type=int, default=1)
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "results" / "independent_path_search"),
    )
    args = parser.parse_args()

    methods = parse_methods(args.method)
    parsed = validate_args_and_grids(args)
    root_out_dir = Path(args.out_dir)
    root_out_dir.mkdir(parents=True, exist_ok=True)

    run_started_at = time.perf_counter()
    method_summaries: dict[str, dict[str, Any]] = {}
    for method in methods:
        method_summary = run_method_search(
            args=args,
            method=method,
            root_out_dir=root_out_dir,
            parsed=parsed,
            run_started_at=run_started_at,
        )
        method_summaries[method] = method_summary
        if method_summary.get("budget_stopped"):
            break

    combined_path = write_combined_run_summary(root_out_dir, method_summaries)
    print(f"Combined run summary saved to: {combined_path.resolve()}")


if __name__ == "__main__":
    main()
