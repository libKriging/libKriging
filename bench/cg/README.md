# Method `"cg(rank)"` against exact and GPyTorch, n x d

Smooth noise-free function (`one.py: f`), tensor-product Matern 5/2, constant trend, one optimizer
start, float64, CPU, **1 thread per fit** (4 fits at a time on 4 cores), one design per (n, d),
120 s per fit and predict of 500 points. libKriging: BFGS. GPyTorch 1.16: 50 Adam steps
(lr 0.1), fixed noise 1e-6 or 1e-4, `chol` or `cg` (`max_cholesky_size(0)`), other settings at
their defaults.

    python3 study.py results_fit.csv --d 2 5 10 20                      # full fits
    python3 study.py results_rank.csv --n 500 1000 --d 2 5 10 \
        --methods "iterative(30,200)" "iterative(30,300,60)" --timeout 55   # interrupted: d = 10, n = 1000 missing
    python3 ablation.py 500 <d> out.csv                                # results_ablation.csv, fixed theta

**Notation**: the method is now `"cg"` / `"cg(rank)"`, the rank its only argument (30 probes, 60 Lanczos steps, the rest fixed).
The tables and CSV files below use the former name and arguments, `iterative(probes,rank,lanczos_steps,...)`, 20 Lanczos steps
by default, refused today: run them again at commit 17937736 (`ablation.py`, removed since, is there too).
`iterative(30,200)` below is close to today's `"cg(200)"`. `rank_probes.cpp` still varies them all.

`results_ablation.csv`: d = 2 is incomplete (stopped after 100 s); use d = 5 and 10.

**GPU**: nothing below was run on a GPU. Protocol for machines that have one: [GPU-TODO.md](GPU-TODO.md).

## After the fixes (`results_fit_fixed.csv`)

The section "Before the fixes" led to these corrections: solves, log-determinant and gradient probes
in the coordinates of the preconditioner, automatic `precond_rank`, error instead of a model without
theta, upper bound of the ranges extended as in the exact fit, CG restarted when a convergence
check fails. Same grid up to n = 1000, 900 s per fit; exact and GPyTorch unchanged. Relative RMSE /
exact log-likelihood at the theta found:

| d | n | exact | iterative, before | iterative | iterative(30,200) | gpytorch chol 1e-6 | gpytorch cg 1e-6 |
|---|---|---|---|---|---|---|---|
| 2 | 250 | 7e-6 / 1898 | 1e-3 / 1415 | 2e-5 / 1898 | 3e-5 / 1898 | 2e-4 / 1807 | 2e-2 / 1730 |
| 2 | 500 | 4e-6 / 4411 | 3e-3 / 3804 | 4e-6 / 4411 | 5e-6 / 4411 | 1e-4 / 4369 | 1e-2 / 4238 |
| 2 | 1000 | 3e-6 / 9883 | 9e-4 / 6579 | 3e-6 / 9876 | 3e-6 / 9883 | 6e-5 / 9832 | 1e-2 / 9697 |
| 5 | 250 | 5e-4 / 921 | 5e-3 / 541 | 7e-4 / 921 | 7e-4 / 921 | 6e-3 / 558 | 4e-2 / 553 |
| 5 | 500 | 1e-4 / 2497 | 3e-3 / 1451 | 2e-4 / 2497 | 2e-4 / 2497 | 2e-3 / 1782 | 4e-2 / 1707 |
| 5 | 1000 | 2e-5 / 6164 | timeout | 6e-5 / 6164 | 7e-5 / 6164 | 8e-4 / 4831 | 4e-2 / 4758 |
| 10 | 250 | 1e-2 / 165 | 4e-2 / -1 | 1e-2 / 165 | 1e-2 / 165 | 7e-2 / -51 | 7e-2 / -53 |
| 10 | 500 | 4e-3 / 981 | 8e-3 / 590 | 3e-3 / 981 | 3e-3 / 981 | 2e-2 / 276 | 3e-2 / 270 |
| 10 | 1000 | 5e-4 / 3242 | timeout | 6e-4 / 3239 | 6e-4 / 3242 | 1e-2 / 1424 | 2e-2 / 1374 |
| 20 | 250 | 2e-1 / -348 | 4e-1 / -402 | 3e-1 / -351 | 2e-1 / -348 | 4e-1 / -390 | 4e-1 / -391 |
| 20 | 500 | 1e-1 / -429 | 1e-1 / -524 | 1e-1 / -432 | 1e-1 / -430 | 2e-1 / -576 | 2e-1 / -576 |
| 20 | 1000 | 2e-2 / 299 | 2e-1 / -1172 | 2e-2 / 148 | 2e-2 / 299 | 9e-2 / -639 | 9e-2 / -637 |

- Every fit completes. `iterative(30,200)` reaches the likelihood of the exact fit on the whole
  grid; `iterative` (rank 100) too, except d = 20, n = 1000 (148 against 299).
- Fit time, 1 thread, n = 1000: 15 to 287 s against 0.9 to 30 s for the exact fit. Rank 200 is
  faster than rank 100 at n = 1000.
- The 95 % intervals cover 57 to 99 % (exact: 83 to 100 %), too narrow mostly for d = 2 and 5.

## Rank and probes (`results_rank_probes_eval.csv`, `results_rank_probes_fit.csv`)

`rank_probes.cpp`: one evaluation at 0.3, 1 and 3 times the exact optimum, 22 data
sets (n 500-2000, d 2-20), 66 evaluations per row. Medians; 20 Lanczos steps.
`dLL` is CG - exact, the gradient error is on d(ll)/d(log theta). Runs
shared 4 cores: read the times as orders of magnitude.

| rank | abs(dLL), 30 probes | gradient error 5 / 10 / 30 / 100 probes | time (s) 5 / 10 / 30 / 100 probes | time / exact, 30 probes |
|---|---|---|---|---|
| 25 | 404 | 227 / 144 / 73 / 41 | 0.36 / 0.44 / 0.89 / 2.51 | 22 |
| 50 | 157 | 74 / 49 / 23 / 13 | 0.36 / 0.43 / 0.95 / 2.49 | 22 |
| 100 | 21 | 29 / 22 / 12 / 7.3 | 0.27 / 0.31 / 0.56 / 1.54 | 13 |
| 200 | 1.8 | 20 / 16 / 8.6 / 5.4 | 0.20 / 0.22 / 0.33 / 0.73 | 6.3 |
| 400 | 0.6 | 18 / 15 / 7.7 / 4.2 | 0.24 / 0.25 / 0.32 / 0.58 | 6.8 |

- The rank sets the bias of the log-likelihood; probes hardly move it. The rank
  needed grows with n: at the optimum, 30 probes, the median abs(dLL) of rank 200
  is 1.1 (n=500), 18 (n=1000), 460 (n=2000); of rank 400, 0.4, 3.0, 16.
- 60 Lanczos steps cut abs(dLL) at low rank (100: 21 to 2.9), little at rank 200
  in the median (1.8 to 1.6; max 651 to 150). They do not change the gradient.

Full fits, n 500 and 1000, d 2-20, one seed: exact log-likelihood lost at the
estimated theta (worst of 8 cases) and total fit time over the 8 cases.

| rank | 10 probes | 30 probes | 100 probes |
|---|---|---|---|
| 50 | 659, 331 s | 366, 743 s | 275, 2638 s |
| 100 | 193, 315 s | 151, 727 s | 164, 1692 s |
| 200 | 0.7, 256 s | 0.5, 411 s | 0.4, 768 s |
| 400 | 1.6, 200 s | 0.5, 262 s | 0.4, 485 s |

Two defects of `predict` shown by this grid, fixed since (below). At d <= 5, rank 400
has 5 to 8 times the RMSE of exact (rank 200: 1 to 2.7) and a 95% coverage of 45-80%:

- RMSE: the round-off floor of the CG tolerance (10 eps sqrt(n) mean |L^-T z|^2)
  grows as the preconditioner residual shrinks, and stops the solve too early,
  whatever `cg_tol`. With a floor 100 times lower and cg_tol 1e-8 the RMSE no
  longer depends on the rank (n=500, d 2, 5, 10).
- Coverage: `1 - quad` carries an error of 1e-10 to 1e-9, above the true relative
  variance (about 1e-10 here); negative values are raised to 4 eps, an interval
  of zero width. These points are 84-100% of the uncovered ones.

After the fix (refined solves, variance as a quadratic form, floor at the nugget;
automatic rank 200), `results_fit_rank200.csv`, n 500 and 1000, d 2-20, one seed:
RMSE and coverage no longer depend on the rank. `"iterative"` and `"iterative(30,400)"`
reach the exact log-likelihood within 0.5, a coverage of 92-100% (exact 83-100%)
and 0.8 to 2.7 times the RMSE of exact. The ratios above 1 (d = 5: 2 and 2.7)
do not depend on the rank or tolerance; the nugget 1e-10 of the solved system is the
likely cause (not checked). `predict` with stdev at 500 points takes longer than before:
up to 22 s at n = 1000, rank 200 (6 s at rank 400).

## Before the fixes (`results_fit.csv`, `results_rank.csv`, `results_ablation.csv`)

Fit time (s) at d = 5 / relative RMSE (`-`: over 120 s, or not run after a smaller n failed):

| method | n=250 | 500 | 1000 | 2000 | 4000 |
|---|---|---|---|---|---|
| exact | 0.1 / 5e-4 | 0.6 / 1e-4 | 2.9 / 2e-5 | 15 / 1e-5 | 69 / 9e-6 |
| iterative | 1.1 / 5e-3 | 10 / 3e-3 | - | - | - |
| iterative(30,100) | 2.7 / 5e-3 | 36 / 3e-4 | - | - | - |
| gpytorch chol 1e-6 | 2.5 / 6e-3 | 5.7 / 2e-3 | 23 / 8e-4 | 112 / 5e-4 | - |
| gpytorch cg 1e-6 | 4.4 / 4e-2 | 19 / 4e-2 | 62 / 4e-2 | 74 / 5e-2 | - |

- No (n, d) of the grid has a CG fit completed within the limit that is more accurate than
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
