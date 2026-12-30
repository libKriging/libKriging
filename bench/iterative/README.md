# Method `"iterative(...)"` against exact and GPyTorch, n x d

Smooth noise-free function (`one.py: f`), tensor-product Matern 5/2, constant trend, one optimizer
start, float64, CPU, **1 thread per fit** (4 fits at a time on 4 cores), one design per (n, d),
120 s per fit and predict of 500 points. libKriging: BFGS. GPyTorch 1.16: 50 Adam steps
(lr 0.1), fixed noise 1e-6 or 1e-4, `chol` or `cg` (`max_cholesky_size(0)`), other settings at
their defaults.

    python3 study.py results_fit.csv --d 2 5 10 20                      # full fits
    python3 study.py results_rank.csv --n 500 1000 --d 2 5 10 \
        --methods "iterative(30,200)" "iterative(30,300,60)" --timeout 55   # interrupted: d = 10, n = 1000 missing
    python3 ablation.py 500 <d> out.csv                                # results_ablation.csv, fixed theta

`results_ablation.csv`: d = 2 is incomplete (stopped after 100 s); use d = 5 and 10.

## Results

Fit time (s) at d = 5 / relative RMSE (`-`: over 120 s, or not run after a smaller n failed):

| method | n=250 | 500 | 1000 | 2000 | 4000 |
|---|---|---|---|---|---|
| exact | 0.1 / 5e-4 | 0.6 / 1e-4 | 2.9 / 2e-5 | 15 / 1e-5 | 69 / 9e-6 |
| iterative | 1.1 / 5e-3 | 10 / 3e-3 | - | - | - |
| iterative(30,100) | 2.7 / 5e-3 | 36 / 3e-4 | - | - | - |
| gpytorch chol 1e-6 | 2.5 / 6e-3 | 5.7 / 2e-3 | 23 / 8e-4 | 112 / 5e-4 | - |
| gpytorch cg 1e-6 | 4.4 / 4e-2 | 19 / 4e-2 | 62 / 4e-2 | 74 / 5e-2 | - |

- No (n, d) of the grid has an iterative fit completed within the limit that is more accurate than
  the exact fit.
- `iterative(30,100)`, n=1000, d=2 **crashes** (SIGSEGV): the final objective is not finite, `fit`
  returns with an empty theta and `logLikelihood` reads it.
- `gpytorch-cg-1e-4`, n=4000, d=5 was killed for lack of memory (15 GB shared by 4 fits).

Error of the log-likelihood at a fixed theta, n=500, d = 5 and 10, theta = 0.1, 0.3, 1 x the
exact estimate (relative; median / worst of 6), one field changed at a time:

| spec | LL error | worst RMSE vs exact predictor |
|---|---|---|
| `iterative(30)` (default) | 55 % / 91 % | 3e+0 |
| m: `(100)` | 55 % / 91 % | 3e+0 |
| **precond_rank**: `(30,50)` / `(30,100)` / `(30,200)` | 13 / 4 / 1.4 % (median) | 1e-2 / 3e-4 / 2e-6 |
| lanczos_steps: `(30,0,60)` | 7 % / 24 % | 3e+0 |
| cg_max_iter_mult: `(30,0,20,10)` | 56 % / 95 % | 5e-4 |
| cg_tol: `(30,0,20,2,1e-8)` | 55 % / 91 % | 1e-1 |

Only the preconditioner rank improves both the likelihood and the predictor. It does not make the
fit safe: far in the long ranges the probe solves do not converge (30/30 at n=1000, d=2, rank 100),
the gradient is wrong by orders of magnitude and the likelihood is overestimated, so BFGS drifts.

## Limits

One seed, one smooth noise-free function (ill-conditioned R, the hardest case for CG), no GPU,
n <= 4000: nothing here says what happens at large n or with a noise term.
