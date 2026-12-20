# Numerical study: convergence of the neural network estimator

This folder holds the numerical experiment of the preprint. It is independent of `src/`.

The experiment checks that, for one fixed diffusion coefficient of the class, the estimation risk of the
neural network estimator `(A o H) 1_Q` decreases with the number `N` of paths at the rate of the main
theorem, in dimension 2, 5 and 10.

## Protocol

| Item | Value |
|---|---|
| Domain, horizon | `Q = [-3, 3]^d`, `T = 1` |
| Drift | `b(x) = tanh(1 - x)`, coordinatewise |
| Initial law | `N(0, I_d)` |
| Coefficient | `a(x) = I_d + sum_k c_k phi_k(x) u_k u_k^T`, six bumps with `c_k` = 1.5, 1.2, 0.9, 0.6, 0.5, 0.3, so `I <= a <= 6I` (see `coefficient.py`) |
| Smoothness | `m = 5` in every dimension, so the bumps are B-splines of degree 6 |
| Observations | `N` in {128, 256, 512, 1024, 2048}, `M = 576` fixed, `Delta = 1/576` |
| Simulation | Euler-Maruyama at the step `Delta / 10`, float64 |
| Sets | per seed: 2048 training paths (the first `N` are used), 1000 validation paths, 1000 test paths |
| Network | tanh, constant width, depth 8, 10, 11 for `d` = 2, 5, 10 (the depth of the theorem) |
| Output | the operator `A` of the paper with `c_stab = 0.5` (`nn_spd`) |
| Grid | width in {16, 32}, proportion of nonzero parameters in {0.5, 1} |
| Optimization | Adam, learning rate 1e-3 with cosine decay, batches of 4096, gradient clipping at 1, at most 20000 steps |
| Early stopping | validation every 200 steps, stop after 20 validations without improvement |
| Validation | against the true coefficient, on the validation paths |
| Risk | `(1 / (1000 M)) * sum over the test points in Q of ||prediction - a||_F^2` |
| Repetitions | 30 seeds; one seed fixes the data and the initialization |
| Prewavelet baseline | least-squares projection on the prewavelets of level at most `J` in every coordinate, `J` in {0, ..., 5}, `d = 2` only |
| Kernel baseline | Nadaraya-Watson, Gaussian kernel, bandwidth in {0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2}, every dimension |

All these numbers are in `config.py`.

The hyperparameters are selected as in Zhao, Liu and Hoffmann (2026): every configuration runs on every
seed, and for each `(estimator, d, N)` the configuration with the smallest mean validation error is kept.

## Commands

Run from the root of the repository.

```
python -m experiments.tests.test_checks                      # checks, a few seconds
python -m experiments.run --preset smoke --out /tmp/smoke    # every code path, about a minute on a CPU
python -m experiments.run --preset pilot --out experiments/runs/pilot
python -m experiments.run --preset full  --out experiments/runs/full
python -m experiments.analyze --runs experiments/runs/full --preset full
```

`run` skips the cells whose files exist, so an interrupted run restarts with the same command.

## Output files

`run` writes, in the output directory:

- `metadata.json`: the configuration, the bumps and directions of the coefficient in each dimension,
  the versions of Python, PyTorch and NumPy, the device and the git commit;
- `<estimator>/Ntrain_<N>_dim_<d>_width_<w>_sratio_<r>_results.csv`: one row per seed, with the
  validation error, the test error, the step of the best validation, the number of steps, the number of
  nonzero parameters, the proportion of test points where the prediction is not positive definite, the
  proportion of points in `Q`, and the run time of the stack;
- `prewavelet/Ntrain_<N>_dim_<d>_level_<J>_results.csv` and
  `nadaraya_watson/Ntrain_<N>_dim_<d>_bandwidth_<h>_results.csv`: the same for the two baselines;
- `reference/dim_<d>_constant_predictor.csv`: the risk of the constant predictor `I_d`.

`analyze` adds:

- `all_runs.csv`: all the rows;
- `selected_hyperparameters.csv`: the mean validation and test errors of every configuration, and the
  one that is selected;
- `summary.csv`: mean risk, standard deviation and 95% confidence interval per `(estimator, d, N)`;
- `slopes.csv`: slope of `log(risk)` against `log(NM / log(NM))`, with a bootstrap interval over the
  seeds, next to the theoretical value `-2m / (2m + 1)`;
- `figures/convergence.{pdf,png}`: one panel per dimension, with the rate of the theorem as a reference
  line through the first point.

## Files

| File | Content |
|---|---|
| `config.py` | the protocol and the presets `full`, `pilot`, `local`, `smoke` |
| `coefficient.py` | the coefficient `a`, its Cholesky factor, the drift |
| `simulate.py` | Euler-Maruyama |
| `spd_operator.py` | the operator `A`, its inverse, the free symmetric output |
| `stacked.py` | data of a dimension, stacked networks, sparsity projection, training, risk |
| `projection.py` | prewavelet projection baseline |
| `nadaraya_watson.py` | kernel baseline |
| `run.py`, `analyze.py` | entry points |
| `tests/test_checks.py` | checks of the operator, the loss, the coefficient, the simulation, the stacking, the baselines |

## Baselines

Both baselines are linear estimators, the kind that the paper expects not to attain the rate over the
class. Their tuning parameter is selected like the hyperparameters of the network.

The prewavelets with `|l|_infinity <= J` span the tensor product of the spline spaces `V_J`, because
`W_0 + ... + W_J = V_J`, and a least-squares projection depends only on the space. The projection is
therefore computed in the B-spline basis of `V_J`, which has `2^J + m + 1` functions per coordinate.
This is why it is restricted to dimension 2: the coarsest space already has `7^d` functions.

The exact Nadaraya-Watson estimator costs (evaluation points) x (training points). Its risk is estimated
on 20000 validation points and 20000 test points drawn in `Q`, fixed for each seed. It is positive
semidefinite by construction, as a weighted mean of the labels.

The variant `nn_free` of the network, without the operator `A`, is implemented but not run by default.

## Speed

The networks of all the seeds and sparsity levels of one cell are trained together, as one stacked
model with weights of shape `[K, fan_out, fan_in]`. The labels are never stored: the loss uses
`||g - dd^T/Delta||_F^2 = ||g||_F^2 - (2/Delta) d^T g d + |d|^4/Delta^2`, whose last term has no
gradient. The operator `A` is computed through its Cholesky factor.

## Differences with the theory

- `M` is fixed, so the scheme is not admissible in the asymptotic sense. `analyze` reports the effective
  exponent `log M / log N` and whether it lies in the window of the theorem; in dimension 10 it does not
  for `N` < 512.
- The estimator of the theorem minimizes the empirical loss exactly. Here the loss is minimized by
  gradient descent, and the stopping time and the configuration are chosen against the true coefficient.
- The bounds `B_H`, `F_S` and `L` of the paper and the sparsity level `S_NM` are not imposed.
- The coefficient has a finite expansion in the prewavelet basis.
- The estimator is `A(h_0 + 0.1 * H(x))`, where `h_0` is the fixed vector with `A(h_0) = I_d`, so that the
  initial prediction is close to the identity. With off-diagonal entries of order one, the matrix `A(h)`
  is numerically singular. This is a shift and a rescaling of the output layer, not another class.
