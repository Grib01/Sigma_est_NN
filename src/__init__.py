"""Reusable modules for SPD diffusion-matrix estimation."""

__all__ = [
    "make_seed",
    "prepare_convergence_data",
    "summarize_risks",
    "DiffusionStudySpec",
    "ExperimentResult",
    "LoadedCheckpoint",
    "PreparedExperimentData",
    "SimulationConfig",
    "TrainArtifacts",
    "TrainConfig",
]


def __getattr__(name: str):
    if name in {"make_seed", "prepare_convergence_data", "summarize_risks"}:
        from . import convergence_risk

        return getattr(convergence_risk, name)
    if name in {"ExperimentResult", "PreparedExperimentData", "SimulationConfig"}:
        from . import experiment

        return getattr(experiment, name)
    if name == "DiffusionStudySpec":
        from .sde import DiffusionStudySpec

        return DiffusionStudySpec
    if name in {"LoadedCheckpoint", "TrainArtifacts", "TrainConfig"}:
        from . import train

        return getattr(train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
