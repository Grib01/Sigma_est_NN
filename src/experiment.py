from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from .dataset import (
    build_increment_dataset,
    sample_initial_states,
    sample_rows,
    simulate_euler_paths,
    split_paths_train_test,
    split_rows_train_valid,
)
from .metrics import compute_metrics
from .runtime import module_device, resolve_device
from .sde import DiffusionStudySpec
from .train import LoadedCheckpoint, TrainArtifacts, TrainConfig, predict_a_from_model, train_model

Array = np.ndarray | torch.Tensor


def set_random_seed(seed: int) -> None:
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ModuleNotFoundError:
        pass


@dataclass(frozen=True)
class SimulationConfig:
    horizon: float = 1.0
    n_steps: int = 100
    n_paths: int = 600
    train_ratio: float = 0.8
    valid_ratio: float = 0.2
    x0_dist: str = "gaussian"
    x0_scale: float = 1.0
    n_train_queries: int = 4000
    n_test_queries: int = 1500


@dataclass(frozen=True)
class PreparedExperimentData:
    dt: float
    paths: Array
    x_query_train: Array
    x_query_valid: Array
    x_query_test: Array
    label_train: Array
    label_valid: Array
    label_test: Array
    true_train: Array
    true_valid: Array
    true_test: Array


@dataclass
class ExperimentResult:
    prepared_data: PreparedExperimentData
    train_artifacts: TrainArtifacts | None
    pred_train: Array
    pred_valid: Array
    pred_test: Array
    metrics: dict[str, dict[str, dict[str, float]]]
    checkpoint_path: str | None


def prepare_experiment_data(
    study_spec: DiffusionStudySpec,
    simulation_config: SimulationConfig,
    seed: int,
    *,
    data_device: str | torch.device | None = None,
) -> PreparedExperimentData:
    if simulation_config.n_paths < 2:
        raise ValueError("n_paths must be at least 2.")

    set_random_seed(seed)
    x0 = sample_initial_states(
        n_paths=simulation_config.n_paths,
        d=study_spec.d,
        dist=simulation_config.x0_dist,
        scale=simulation_config.x0_scale,
        seed=seed,
        device=None if data_device is None else resolve_device(str(data_device)),
    )
    paths, dt = simulate_euler_paths(
        b_func=study_spec.drift,
        sigma_func=study_spec.sigma,
        d=study_spec.d,
        x0=x0,
        horizon=simulation_config.horizon,
        n_steps=simulation_config.n_steps,
        n_paths=simulation_config.n_paths,
        seed=seed,
    )

    train_paths, test_paths = split_paths_train_test(paths, train_ratio=simulation_config.train_ratio, seed=seed)
    x_train_raw, label_train_raw = build_increment_dataset(train_paths, dt)
    x_test_raw, label_test_raw = build_increment_dataset(test_paths, dt)

    x_query_train_full, label_train_full = sample_rows(
        x_train_raw,
        label_train_raw,
        simulation_config.n_train_queries,
        seed + 1,
    )
    x_query_test, label_test = sample_rows(
        x_test_raw,
        label_test_raw,
        simulation_config.n_test_queries,
        seed + 2,
    )
    x_query_train, label_train, x_query_valid, label_valid = split_rows_train_valid(
        x_query_train_full,
        label_train_full,
        valid_ratio=simulation_config.valid_ratio,
        seed=seed + 3,
    )

    return PreparedExperimentData(
        dt=dt,
        paths=paths,
        x_query_train=x_query_train,
        x_query_valid=x_query_valid,
        x_query_test=x_query_test,
        label_train=label_train,
        label_valid=label_valid,
        label_test=label_test,
        true_train=study_spec.diffusion_matrix(x_query_train),
        true_valid=study_spec.diffusion_matrix(x_query_valid),
        true_test=study_spec.diffusion_matrix(x_query_test),
    )


def build_metrics_report(
    pred_train: Array,
    pred_valid: Array,
    pred_test: Array,
    prepared_data: PreparedExperimentData,
) -> dict[str, dict[str, dict[str, float]]]:
    return {
        "train": {
            "label": compute_metrics(pred_train, prepared_data.label_train),
            "true": compute_metrics(pred_train, prepared_data.true_train),
        },
        "valid": {
            "label": compute_metrics(pred_valid, prepared_data.label_valid),
            "true": compute_metrics(pred_valid, prepared_data.true_valid),
        },
        "test": {
            "label": compute_metrics(pred_test, prepared_data.label_test),
            "true": compute_metrics(pred_test, prepared_data.true_test),
        },
    }


def run_training_experiment_from_prepared_data(
    prepared_data: PreparedExperimentData,
    d: int,
    train_config: TrainConfig,
    seed: int | None = None,
    checkpoint_path: str | None = None,
) -> ExperimentResult:
    if seed is not None:
        set_random_seed(seed)

    train_artifacts = train_model(
        x_train=prepared_data.x_query_train,
        y_train=prepared_data.label_train,
        x_valid=prepared_data.x_query_valid,
        y_valid=prepared_data.label_valid,
        x_test=prepared_data.x_query_test,
        y_test=prepared_data.label_test,
        y_valid_true=prepared_data.true_valid,
        d=d,
        train_config=train_config,
    )

    pred_train = predict_a_from_model(
        train_artifacts.model,
        prepared_data.x_query_train,
        train_artifacts.x_mean,
        train_artifacts.x_std,
        eval_batch_size=train_config.eval_batch_size,
    )
    pred_valid = predict_a_from_model(
        train_artifacts.model,
        prepared_data.x_query_valid,
        train_artifacts.x_mean,
        train_artifacts.x_std,
        eval_batch_size=train_config.eval_batch_size,
    )
    pred_test = predict_a_from_model(
        train_artifacts.model,
        prepared_data.x_query_test,
        train_artifacts.x_mean,
        train_artifacts.x_std,
        eval_batch_size=train_config.eval_batch_size,
    )
    metrics = build_metrics_report(pred_train, pred_valid, pred_test, prepared_data)
    return ExperimentResult(
        prepared_data=prepared_data,
        train_artifacts=train_artifacts,
        pred_train=pred_train,
        pred_valid=pred_valid,
        pred_test=pred_test,
        metrics=metrics,
        checkpoint_path=checkpoint_path,
    )


def run_training_experiment(
    study_spec: DiffusionStudySpec,
    simulation_config: SimulationConfig,
    train_config: TrainConfig,
    seed: int,
    checkpoint_path: str | None = None,
) -> ExperimentResult:
    prepared_data = prepare_experiment_data(
        study_spec,
        simulation_config,
        seed,
        data_device=train_config.device,
    )
    return run_training_experiment_from_prepared_data(
        prepared_data=prepared_data,
        d=study_spec.d,
        train_config=train_config,
        seed=seed,
        checkpoint_path=checkpoint_path,
    )


def evaluate_loaded_checkpoint(
    loaded_checkpoint: LoadedCheckpoint,
    study_spec: DiffusionStudySpec,
    simulation_config: SimulationConfig,
    seed: int,
    checkpoint_path: str,
) -> ExperimentResult:
    prepared_data = prepare_experiment_data(
        study_spec,
        simulation_config,
        seed,
        data_device=module_device(loaded_checkpoint.model),
    )
    pred_train = predict_a_from_model(
        loaded_checkpoint.model,
        prepared_data.x_query_train,
        loaded_checkpoint.x_mean,
        loaded_checkpoint.x_std,
        eval_batch_size=loaded_checkpoint.train_config.eval_batch_size,
    )
    pred_valid = predict_a_from_model(
        loaded_checkpoint.model,
        prepared_data.x_query_valid,
        loaded_checkpoint.x_mean,
        loaded_checkpoint.x_std,
        eval_batch_size=loaded_checkpoint.train_config.eval_batch_size,
    )
    pred_test = predict_a_from_model(
        loaded_checkpoint.model,
        prepared_data.x_query_test,
        loaded_checkpoint.x_mean,
        loaded_checkpoint.x_std,
        eval_batch_size=loaded_checkpoint.train_config.eval_batch_size,
    )
    metrics = build_metrics_report(pred_train, pred_valid, pred_test, prepared_data)
    return ExperimentResult(
        prepared_data=prepared_data,
        train_artifacts=None,
        pred_train=pred_train,
        pred_valid=pred_valid,
        pred_test=pred_test,
        metrics=metrics,
        checkpoint_path=checkpoint_path,
    )


def result_to_summary(
    result: ExperimentResult,
    *,
    study_spec: DiffusionStudySpec,
    simulation_config: SimulationConfig,
    train_config: TrainConfig,
    seed: int,
    summary_path: str,
    figure_path: str | None,
    mode: str,
) -> dict[str, Any]:
    best_epoch = None if result.train_artifacts is None else result.train_artifacts.best_epoch
    best_valid_true_mse = None if result.train_artifacts is None else result.train_artifacts.best_valid_true_mse
    return {
        "mode": mode,
        "summary_path": summary_path,
        "checkpoint_path": result.checkpoint_path,
        "figure_path": figure_path,
        "dimension": study_spec.d,
        "drift_mode": study_spec.drift_mode,
        "diffusion_spec": {
            "alpha0": study_spec.alpha0,
            "alpha": study_spec.alpha,
            "beta": study_spec.beta,
            "nu": study_spec.nu,
        },
        "seed": seed,
        "simulation_config": asdict(simulation_config),
        "training_config": {
            "hidden_dims": list(train_config.hidden_dims),
            "epochs": train_config.epochs,
            "batch_size": train_config.batch_size,
            "lr": train_config.lr,
            "weight_decay": train_config.weight_decay,
            "patience": train_config.patience,
            "min_delta": train_config.min_delta,
            "zeta": train_config.zeta,
            "eps": train_config.eps,
            "activation": train_config.activation,
            "weight_sparsity": train_config.weight_sparsity,
            "mask_seed": train_config.mask_seed,
            "model_seed": train_config.model_seed,
            "active_parameter_count": (
                None if result.train_artifacts is None else result.train_artifacts.active_parameter_count
            ),
            "total_parameter_count": (
                None if result.train_artifacts is None else result.train_artifacts.total_parameter_count
            ),
            "device": train_config.device,
            "amp_dtype": train_config.amp_dtype,
            "compile_model": train_config.compile_model,
            "grad_clip_norm": train_config.grad_clip_norm,
            "eval_batch_size": train_config.eval_batch_size,
            "num_workers": train_config.num_workers,
            "pin_memory": train_config.pin_memory,
        },
        "dataset": {
            "dt": result.prepared_data.dt,
            "train_queries": int(result.prepared_data.x_query_train.shape[0]),
            "valid_queries": int(result.prepared_data.x_query_valid.shape[0]),
            "test_queries": int(result.prepared_data.x_query_test.shape[0]),
        },
        "selection_metric": {
            "name": "valid_true_mse",
            "value": best_valid_true_mse,
            "best_epoch": best_epoch,
        },
        "metrics": result.metrics,
    }
