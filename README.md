# Non-parametric estimation of the diffusion coefficient via Neural Networks

This repository contains the code for reproducing the diffusion coefficient estimation experiments reported in the article.

The code implements the estimators for state-dependent diffusion coefficients, including:
- the paper neural estimator,
- SPODNet variants with identity and quadratic-variation initialization,
- adaptive spline ridge baselines,
- Nadaraya-Watson kernel baselines.

## Repository Structure

src/
  dataset.py              Simulation and dataset construction
  sde.py                  Reference SDE and diffusion-matrix specification
  model.py                Neural SPD diffusion estimator
  spodnet_model.py        SPODNet diffusion estimator
  train.py                Neural training and checkpoint utilities
  spodnet_train.py        SPODNet training utilities
  ridge.py                Adaptive spline ridge baseline
  kernel.py               Kernel baseline
  metrics.py              Evaluation metrics
  plotting.py             Figure-generation commands
  convergence_risk.py     Convergence-risk evaluation

hyperparameters/
  hyperparameters_search.py          Paper/SPODNet experiment runner
  ridge_hyperparameters_search.py    Ridge baseline runner
  kernel_hyperparameters_search.py   Kernel baseline runner

hyper_results/
  Saved experiment outputs, CSV summaries, JSON metadata, and checkpoints

figures/
  Reproduced figures

## Installation

Create a fresh environment and install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code was written for Python 3.9+ and uses NumPy, PyTorch, pandas, Matplotlib, and Pillow.

## Reproducing Experiments

Run the neural network hyperparameter experiments:

```bash
python hyperparameters/hyperparameters_search.py \
  --dims 1,2 \
  --n_paths_grid 100,200,500,1000,2000,5000 \
  --evaluate_test \
  --out_dir results/neural
```

Run the ridge baseline:

```bash
python hyperparameters/ridge_hyperparameters_search.py \
  --dims 1 \
  --n_paths_grid 100,200,500,1000,2000,5000 \
  --out_dir results/ridge
```

Run the kernel baseline:

```bash
python hyperparameters/kernel_hyperparameters_search.py \
  --dims 1,2 \
  --n_paths_grid 100,200,500,1000,2000,5000 \
  --out_dir results/kernel
```

For GPU experiments, add for example:

```bash
--device cuda --amp_dtype auto
```

For CPU-only runs, use:

```bash
--device cpu --amp_dtype none --no-compile_model
```

## Using Saved Results

The repository includes saved outputs under `hyper_results/`. These can be used directly to regenerate figures without rerunning all experiments.

Example prediction plot:

```bash
python src/plotting.py prediction \
  --d 2 \
  --n_train_paths 5000 \
  --methods nn,kernel \
  --nn_search_dir hyper_results/d2/paper \
  --kernel_search_dir hyper_results/Kernel \
  --out_figure figures/plot_prediction_d2_N5000_nn_kernel.png
```

Example convergence overlay:

```bash
python src/plotting.py method-convergence-overlay \
  --results-root . \
  --out-dir figures/method_convergence \
  --runs d1,d2,d5,d10 \
  --dims 1,2,5,10
```
