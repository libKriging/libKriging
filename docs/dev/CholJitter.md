# Fixed Cholesky jitter

A fixed jitter on the diagonal of the correlation matrix of noise-free fits, on by default
(PR #415). Summary in [parallel.md](parallel.md) 8.6; this page keeps the decisions, the key
measurements and the jitter of every class and method. The study drivers are in
`bench/thread-budget/` (their CSV output is not kept in the repository: rerun them).

## Why

A single-start fit of a smooth kernel (gauss, matern5_2) on noise-free data depended on the
rounding (BLAS thread count, BLAS build, CPU): 7–75 % of the data sets ended at a different
optimum with 1, 10 or 20 BLAS threads, up to hundreds of log-likelihood units apart (matern3_2 and
exp: bit-identical). The optimizer enters the near-singular region of R, where `safe_chol_lower`
adds a stepwise nugget (`num_nugget` x 10^k when the Cholesky fails or rcond < 1e-18): the
objective is discontinuous there and the L-BFGS-B paths diverge. The thread budget only changed
which outcome a user got (default BLAS count 20 → 10). A fixed jitter makes the objective
continuous (`fit_repro_study.cpp`, table in parallel.md 8.6).

## Values per kernel

`LinearAlgebra::kernel_chol_jitter`: gauss 1e-9, matern5_2 1e-10, others 0 (they never reach the
near-singular region). J is added to the diagonal of the **correlation** matrix (R + J I, diagonal
1 + J; `LinearAlgebra::cholCov`), sigma2 being profiled apart: in covariance units the jitter is
sigma2 J, a relative nugget (noise-to-signal ratio J, alpha = 1 / (1 + J)), invariant to the scale
of y and to `normalize`. "Diagonal 1 + J" below means that matrix. `set_chol_jitter(x)` ([docs/Settings.md](../Settings.md)): x < 0 per kernel (default), 0 off,
x > 0 that value. Noise-free fits only (nugget and noise models keep their own diagonal).

gauss, 240 data sets (Branin 50, sin n 50–500 d 2–8, Hartmann6 60 / 300), with the starting points
and restart tolerance below (`jitter_scale_study.cpp`):

| J (gauss) | theta differs across budgets 10 / 100 / 200 % | median test RMSE, on / off |
|---|---|---|
| 0 | 18 % | 1 |
| 1e-8 | 2.1 % | 1.0–1.24, Branin x246 |
| **1e-9** (chosen) | 1.7 % | 1.0–1.06, Branin x3.8 |
| 1e-10 | 6.2 % | 1.00, Branin x3.8 |

The remaining divergences are iteration-limit paths on flat objectives (sin d 4); Branin (very
smooth) needs a conditioning that any jitter forbids.

## Search versus committed model

The jitter `J` is in the objective only (optimization, `logLikelihoodFun`, LOO, LMP, and the
approximate methods). Measured on 60 data sets per row (`jitter_split_study.cpp`), against a model
rebuilt at the same theta with jitter 0 (`on>0`), 1e-10 (`on>10`), or a last BFGS without jitter
(`on~0`): `on>0` keeps the reproducibility of the search (0 % divergence) and recovers about half
of its accuracy cost (gauss Branin 30: RMSE 0.059 → 0.037); `on~0` is as accurate as no jitter but
diverges again (up to 93 %).

- **Kriging: committed model exact** (`model_chol_jitter()` = 0; `num_nugget` only if the Cholesky
  fails). With 1e-10 the python-sdist check (n 10, gauss, R near singular) missed y by 1e-5; the
  error at the design points is J x |R^-1 (y - F beta)|.
- **Kriging, method `"cg"`**: the objective has the jitter J, at least `num_nugget`; the committed
  model and `predict` have `num_nugget` (`model_chol_jitter()` = 1e-10): CG has no factorization
  whose failure would tell when the nugget is needed.
- **WarpKriging / MLPKriging: committed model exact as Kriging's** (#428; it kept min(J, `num_nugget`)
  = 1e-10 before, #415). An exact model brings the training rows together in Phi where warps
  collapse (Kumaraswamy, saturated tanh MLP), so the predicted variance there is rounding, often
  negative. `predict` therefore floors the variance (below) instead of clamping it to 0.
- **Predicted variance floor** (`KrigingImpl::predict_impl`, all classes): the variance
  `1 - r'R^-1 r + ...` (units of sigma2) is floored at 4 eps instead of 0 (NaN too), so the stdev
  is never 0 (no NaN NLPD) and the stdev derivative is defined, 0, where the variance is at the
  floor (it was NaN, 0/0). At the design points of an exact Kriging model the stdev is then
  ~sigma x 3e-8 instead of 0 or ~1e-8 at random.
- `logLikelihood()` (and `leaveOneOut()`, `logMargPost()`) returns the objective at the committed
  parameters, on the search diagonal, in every class (#465, [one rule](#one-rule-for-every-class-465));
  both jitters are saved in the JSON (absent → former behaviour), so a later `set_chol_jitter`
  does not change a fitted model.
- `update_simulate` adds no jitter on the new observations, so that an update point on the
  simulation design is reproduced exactly.

## Starting points and restarts

With the jitter the long-range tail of the LL becomes a smooth plateau that traps random starts
(gauss sin n 200 d 2: 6 / 20 BFGS10 fits at theta ≈ 7–10, RMSE 0.6–0.9 instead of ~1e-4); the
erratic tail used to send them back through the restart criteria. Hence (#418):

- Kriging draws its starts **log-uniform** in the theta bounds (uniform for a non-positive lower
  bound): that case 0.63 → 2.0e-4.
- The restart criterion "no improvement" uses the optimizer's tolerance (`factr * epsmch`) instead
  of an exact comparison of two equal optima.
- WarpKriging draws from `Random` as Kriging (reset to its seed at each fit); log-uniform for
  per-variable warps (LL never worse on 20 sets x 4 configurations), uniform for the joint MLP
  (log-uniform lost 124 LL units, median, on a projected Branin d 5: `warp_start_study.cpp`).

Log-uniform against uniform on small designs (#533). The gallery case `six_hump_camel`, n 30
(LHS seed 1), `matern5_2`, LL: `"BFGS4"` and `"BFGS10"` end at LL -127.23, theta (0.316, 0.464),
test Q2 0.834, where the best optimum is LL -125.31, theta (2.55, 5.45), Q2 0.9975 (dense grid,
`"BFGS20"`); 1.2.2 reached it (-125.29, its jitter differs). Bisected (first parent) to #415,
the log-uniform draw: with the uniform draw on master the same random numbers give -125.31.
A map of the single-start basins (25 x 25 log-grid of starts) gives the probability that k
starts all miss the best optimum on this data set: log-uniform 35 % (k 4) / 7 % (k 10), uniform
18 % / 1.4 %; the rc3 fit is a 7 % event. Over 840 fits (the 21 gallery functions, n of the
gallery notebook or 10 d, 20 designs, gauss and matern5_2; a miss is LL more than 1 below the
best of every variant run, BFGS50 included) the log-uniform draw misses less:

| draw | BFGS4 miss % | BFGS10 miss % | BFGS50 miss % |
|---|---|---|---|
| log-uniform (2.0) | 9.4 | 4.5 | 1.3 |
| uniform (1.2.2) | 16.0 | 10.5 | 2.4 |
| alternate log-uniform / uniform | 11.0 | 4.5 | |
| log-uniform, Latin hypercube strata | 10.6 | 4.0 | |

(welch, d 20, n 200, has 27-31 of the BFGS10 misses; without it, BFGS10 1.4 / 7.1 / 1.0 /
0.8 %). Uniform is better on few functions (`robot_arm`), log-uniform on most (`branin` 1 / 15,
`gramacy_lee_2012` 0 / 17 BFGS10 misses out of 40). 1.2.2 itself on the same 840 fits (each
version against the best of its own BFGS / BFGS4 / BFGS10 / BFGS50): without welch, BFGS4 47 /
800 misses (master 48), BFGS10 11 (11), BFGS50 0 (1); on welch master misses more against its
own best but that best is far higher (mean LL 138 against -96, BFGS10 test Q2 0.9994 against
0.9924); six_hump_camel BFGS10 mean Q2 0.881 (1.2.2: 0.868). The gallery failure is the draw of
one data set, not a regression of the distribution. The Latin hypercube strata (which happen to
fix the #533 case with BFGS10, not with BFGS4) on the T7 base (`bench/fit-protocol`, n 100 every
noise / objective, n 200 noise-free LL and LOO, 30 sets; 1680 data sets): BFGS10 misses 27 / 1200
noise-free (35 / 1170 with strata) and 8 / 480 nugget (17 / 480), BFGS4 92 / 1200 (105 / 1170)
and 28 / 480 (28 / 480): worse. No change of the draw.

Why a start close to the optimum misses it: the theta bounds make the problem fully boxed, and
L-BFGS-B's first step is then the full projected-gradient step with a unit Hessian (`stp = 1`,
`lnsrlb`), of length |gradient| in log(theta) units, i.e. O(n): a start at (5.19, 4.11), next to
the optimum (2.55, 5.45), jumps to the corner (theta_lower_1, theta_upper_2) and ends at
(0.047, 4.30), LL -128.26. The basins are thus set by the corners the first step reaches, not by
the neighbourhood of the start. Scaling the objective by 1 / n (pgtol with it) keeps the first
step local (the same start then converges to the optimum, and the map's basins become
neighbourhoods), but on the 840 fits it is no better (BFGS1 23.7 % against 28.3 % misses,
BFGS4 10.5 % against 9.4 %, BFGS10 5.5 % against 4.5 %, mean Q2 lower): not changed; a lead for
the 2.x calibration of the optimizer settings.

A single start still misses the optimum often, with or without jitter (gauss 40 % vs 44 %,
matern5_2 10 % vs 12 % of 800 data sets: `jitter_multistart_study.cpp`); the jitter changes which
data sets miss. `unstableLLTest` checks the failover with the jitter off and, with it on, that
BFGS10 finds the maximum (theta 0.1506) and LL(BFGS10) >= LL(BFGS).

## Adam phase

Multi-seed study of the WarpKriging warps (gauss, n 400, d 4, reference BLAS; 3 functions — the
bench's sum sin(2 pi x), sum sin(2 pi x^2), a Gaussian bump plus a trend — x 5 data seeds, master
fcabe4c5 against this branch). The CI bench (one data set) showed the branch losing LL on mlp,
neural_mono and categorical; the study separates three causes:

- **Objective, not optimum.** `logLikelihood()` is the objective at the search jitter (1e-9),
  master's at num_nugget: above LL ≈ 1000 that alone costs 30–130 units. Both versions' models
  re-evaluated at 1e-9 (save, load, `logLikelihoodFun`): neural_mono f1 +22 to +44 for the
  branch (5 / 5), ordinal f1 +2 to +6, categorical f1 even.
- **First inner BFGS at a corner.** With the search jitter forced to 1e-10 the branch reproduces
  master exactly: the paths differ by the jitter only. On categorical / ordinal f2, seed 2, the
  gradient at the start theta = 1 points out of the box in every direction; L-BFGS-B steps to the
  upper corner (a KKT point, 1 iteration) and the warm-started runs of the later Adam steps never
  leave it (LL −329, sigma2 1e9). `AdamBFGS` now restarts that first run with the Kriging
  criteria (abnormal stop, <= 2 iterations, at the lower bound), theta contracted toward its
  lower bound as the joint BFGS does: −329 → 831, −287 → 588; the 73 other cases bit-identical.
- **Plateau of the Adam loop.** With a fixed step Adam oscillates around a ridge and the patience
  (20 steps) stops it there: mlp f1 1094 at 60 steps against 1365 at 138 at 1e-10. At the first
  plateau `AdamBFGS` now goes back to the best point with half the step, twice (`lr_decays`,
  `kAdamLrDecays = 2`), before stopping.

Against master (LL as returned, so the branch pays the jitter of the first point):

| warp | branch before | + restart | + restart + 2 decays | patience 60 instead | time, decays / restart |
|---|---|---|---|---|---|
| mlp | median −22, 7 better / 8 worse | same | **median +167, 13 / 2** | +73, 10 / 5 | x2.1 |
| categorical | −16, 1 / 10, one at −1117 | −12, 2 / 9 | 0, 4 / 7 | 0, 6 / 5 | x1.25 |
| ordinal | 0, 4 / 7, one at −863 | 0, 6 / 5 | 0, 6 / 5 | same | x1.3 |
| kumaraswamy | +0.4, 7 / 0 | same | same | same | x1.37 |
| neural_mono | −29, 3 / 8 | same | same (no plateau stop) | same | x1.0 |

Total fit time of the 75 fits: master 64 min, branch with restart 58 min, with the decays 81 min.
Decided 2026-10-24: decays for every warp optimised by Adam (the cost is bounded by
`max_iter_adam`); kumaraswamy and ordinal pay +30 % for no gain. Left: mlp f1, seed 3 (1136
against master's 1365), a local optimum of that path.

## Jitter growing with n (#426)

Measured 2026-10-25 (`jitter_n_study.cpp`, `run_jitter_n.sh`, `summarize_jitter_n.py`; gauss,
single-start BFGS, Branin, sin d 2 / 4 / 8, Hartmann6, n 50–2000: 20 sets up to n = 200, 10 at
500, 6 at 1000, 2 at 2000, 386 in all). Rules anchored at J(100) = 1e-9: `lin` 1e-9 n / 100
(J / lambda_max constant, lambda_max <= n), `sqrt` 1e-9 sqrt(n / 100), `quad` 1e-9 (n / 100)^2
(Cholesky backward error n eps cond, cond <= n / J), against the constants 0, 1e-10, 1e-9, 1e-8.
4-core machine: budgets 100 and 200 % gave the same BLAS thread count, so the divergence is
1 thread against 4. "Material" divergence: the LL differs by > 1 or the test RMSE by > 10 %
across the budgets; the other theta divergences (> 1e-3) end at equivalent points of a flat
objective (sin d 4, n 200: |dLL| < 0.2, same RMSE to 3 digits).

| rule | material divergence, n 50 / 100 / 200 / 500 / 1000 / 2000, all | fits > 3 x the best RMSE of the set, all |
|---|---|---|
| 0 | 0 / 6 / 5 / 2 / 3.3 / 17, **3.6 %** | 6.7 % |
| 1e-10 | 0 / 3 / 0 / 2 / 3.3 / 33, 1.8 % | 7.5 % |
| **1e-9** (current) | 0 / 1 / 0 / 2 / 3.3 / 33, **1.3 %** | 7.3 % |
| 1e-8 | 0 / 0 / 1 / 0 / 3.3 / 0, 0.5 % | 13.5 % |
| lin | 0 / 1 / 1 / 0 / 3.3 / 0, 0.8 % | 8.8 % |
| sqrt | 0 / 1 / 0 / 2 / 0 / 0, 0.5 % | 7.0 % |
| quad | 0 / 1 / 1 / 2 / 0 / 0, 0.8 % | 7.8 % |

Median per-set RMSE ratio to 1e-9 (pct 100), where the rules differ:

| data | n | lin | sqrt | quad | 1e-8 |
|---|---|---|---|---|---|
| Branin | 200 / 500 | 1.08 / 1.04 | 1.02 / 1.01 | 1.17 / 1.08 | 1.50 / 1.06 |
| sin d 2 | 500 / 1000 | 1.06 / 1.02 | 1.03 / 1.01 | 1.14 / 1.04 | 1.09 / 1.02 |
| sin d 4 | 500 | 1.12 | 1.01 | 1.24 | 1.18 |
| Hartmann6 | 2000 (2 sets) | 2.05 | 1.84 | 2.56 | 2.06 |

- **No rule J(n) is better than the constant.** The material divergence of 1e-9 is 1.3 % (5 sets
  of 386) against 0.5–0.8 % for the rules: 2 to 3 sets, within the sampling noise; at n = 2000 one
  set is 17 %. A growing J costs accuracy where n is large (Hartmann6 n 2000 x 2, sin d 4 n 500
  x 1.1–1.2), the opposite of the issue's constraint; Branin's cost does not grow with n (ratios
  <= 1.08 from n = 500).
- **The premise does not hold at the measured n.** lambda_max of R at the fitted theta grows as
  n^0.7 (Branin: 10^1.58 at n 50, 10^2.47 at n 1000), so cond(R + J I) <= lambda_max / J stays
  <= 1e12 with J = 1e-9 (sin d 4 n 1000: lambda_max 10^2.88), far from 1 / eps; R itself is numerically singular (lambda_min <=
  1e-12 lambda_max) at every n from 100 on for the smooth cases, and the jitter fixes the
  conditioning alone, whatever n.
- **The remaining failure at large n is a long-range local optimum, not the rounding.** sin d 4 n
  1000 / 2000 and Hartmann6 n 1000 / 2000: single-start fits end with a long-range theta (up to the
  upper bound 10; not a plateau, see the traces below),
  1000–7500 LL units below the optimum, RMSE x 1.7–270, at every J and not monotonically in J
  (which J escapes depends on the path); a larger J makes the long-range optima more attractive (Hartmann6
  n 2000: both sets on it from J = 1e-8, one of two at 4.5e-9, none at 1e-9 and below). sin d 4 n 2000 with 1e-9: 1 thread
  found LL 2209 (RMSE 0.017), 4 threads a long-range optimum (−2800, RMSE 0.52): the divergence counted at
  n = 2000 is that, and 1e-8 / lin remove it by putting both budgets on the same path, the long-range optimum for that set.
- **Multi-start removes both.** BFGS10, J 0 / 1e-9 / 1e-8, sin d 4 and Hartmann6, n 500 (10 sets)
  and 1000 (6): no divergence at all (theta), no long-range optimum, J without effect (median
  RMSE sin d 4 n 1000: 0.00471 / 0.00483 / 0.00494); single-start 1e-9 against BFGS10: sin d 4
  0.176 → 0.080 (n 500), 0.057 → 0.0048 (n 1000); time x 2.8–8.3.

### Plateau or local optimum: long-range restart

**Removed in 2.0** ([#466](https://github.com/libKriging/libKriging/issues/466),
`docs/dev/rationalization/long-range-restart-466.md`): on the T7 base, `"BFGS2"` has the miss rate
of the restarted single start on noise-free LL (13 % against 14 %, 960 sets) at 1/1.3-1/2.0 its wall
time, and on the default `"BFGS4"` the restart only acted on the noise-free warm start of the nugget
fits, for no measurable gain at x 1.15-1.31 their time. The diagnosis below (long-range local optima
of a single start, not plateaus) stands; the remedy is a multistart. Historical record:

The traces of the single-start fits (every objective evaluation printed by a temporary probe, not
kept, sin d 4 n 500 / 1000, Hartmann6 n 1000, J 1e-9, 22 fits) show no plateau:
the failed fits (LL 400–2150 below BFGS10) converge normally (gradient falling geometrically,
`REL_REDUCTION_OF_F`) to sharp local optima with a long-range component (theta_max / maxdX 3.6–10;
one fit stuck at the upper corner after the first iteration, already restarted by
`num_iters <= 2`, then back at the bound). A plateau criterion does not separate them: the span
in log theta of the evaluations with a gradient < 1 % (5 %) of the first one is 0–0.05 for 11 of
the 12 failed fits and up to 3.6 (6.2) for the good ones; pairs of successive evaluations with
|d log theta| > 0.3 and |df| < 10 occur in both. What separates them is the range:
max_j theta_j / maxdX_j >= 3.6 for 11 of the 12 failed fits, <= 1.3 for every good one.

Restart criterion, implemented then removed in 2.0 (#466) (`Optim::set_long_range_restart(c)` / `LK_LONG_RANGE_RESTART`,
default 2, 0 off; `Optim::set_max_long_range_restart` / `LK_MAX_LONG_RANGE_RESTART`, default 2):
one more condition of the existing restart test of a single-start (`BFGS`) noise-free LL fit,
max_j theta_j / maxdX_j > c, at most 2 times per start, same restart point (contracted toward the
lower bound), best kept (`tests/LongRangeRestartTest.cpp`). J 1e-9, budgets 10 / 100 / 200 %;
miss: LL > 10 below the best of the variants of the set:

| data | n (sets) | BFGS miss / RMSE / time | c = 2 | c = 3 | BFGS10 |
|---|---|---|---|---|---|
| sin d 4 | 200 (20) | 20 % / 0.546 / 0.33 s | 0 % / 0.521 / 0.46 s | 5 % / 0.521 / 0.40 s | |
| sin d 4 | 500 (10) | 50 % / 0.176 / 0.76 s | 20 % / 0.0797 / 1.5 s | 20 % / 0.0797 / 1.3 s | 0 % / 0.0797 / 4.1 s |
| sin d 4 | 1000 (6) | 67 % / 0.0566 / 2.3 s | 0 % / 0.00483 / 4.2 s | 0 % / 0.00483 / 4.0 s | 0 % / 0.00483 / 19 s |
| Hartmann6 | 200 (20) | 5 % / 0.488 / 0.24 s | 0 % / 0.476 / 0.37 s | | |
| Hartmann6 | 500 (10) | 10 % / 0.312 / 1.7 s | 0 % / 0.312 / 1.8 s | | 0 % / 0.317 / 4.7 s |
| Hartmann6 | 1000 (6) | 33 % / 0.198 / 5.8 s | 0 % / 0.187 / 7.7 s | 0 % / 0.187 / 6.7 s | 0 % / 0.187 / 19 s |
| Branin | 100 (20) / 500 (10) | 10 / 0 %, same RMSE | 0 / 0 %, x 1.1 time | | |
| sin d 2 / d 8 | 500 (10) | 0 % | 0 %, same RMSE, x 0.85 / 1.4 time | | |

No material divergence across budgets with the criterion (0 of 122 sets, BFGS 4). A maximum of
4 restarts instead of 2: identical results. The 2 misses left on sin d 4 n 500 are a short-range local
optimum (theta_min 0.07, LL −736 against −341) and a near tie (14 LL units): out of the
criterion's reach.

Inactive inputs (their theta is genuinely long range, so the criterion fires on nearly every fit):
`sinhalf` (sin on the first half of the inputs), Branin and Hartmann6 with 2 more inputs than
they use; c = 2 against 0, J 1e-9:

| data | d (active) | n (sets) | BFGS miss / RMSE / time | c = 2 | time c = 2 / BFGS | BFGS10 |
|---|---|---|---|---|---|---|
| sinhalf | 4 (2) | 200 (20) | 15 % / 0.00175 / 0.24 s | 5 % / 0.00175 / 0.69 s | 2.5 | 0 % / 0.00175 / 0.35 s |
| sinhalf | 4 (2) | 500 (10) | 10 % / 8.0e-5 / 0.40 s | 0 % / 6.4e-5 / 1.1 s | 3.2 | 0 % / 6.4e-5 / 1.9 s |
| sinhalf | 4 (2) | 1000 (6) | 0 % / 1.0e-5 / 1.5 s | 0 % / 1.0e-5 / 3.1 s | 2.5 | 0 % / 1.0e-5 / 11 s |
| sinhalf | 8 (4) | 200 (20) | 60 % / 0.727 / 0.22 s | 55 % / 0.685 / 0.64 s | 2.7 | 0 % / 0.522 / 0.40 s |
| sinhalf | 8 (4) | 500 (10) | 70 % / 0.401 / 0.76 s | 50 % / 0.380 / 1.5 s | 1.8 | 0 % / 0.0772 / 3.1 s |
| sinhalf | 8 (4) | 1000 (6) | 83 % / 0.617 / 3.3 s | 83 % / 0.617 / 3.4 s | 1.1 | 0 % / 0.122 / 19 s |
| Branin | 4 (2) | 200 (20) | 30 % / 4.7e-4 / 0.21 s | 10 % / 3.4e-4 / 0.44 s | 2.3 | 0 % / 3.1e-4 / 0.27 s |
| Branin | 4 (2) | 500 / 1000 | 0 % | 0 %, same RMSE | 3.1 / 2.8 | 0 % |
| Hartmann6 | 8 (6) | 200 (20) | 10 % / 0.489 / 0.26 s | 0 % / 0.485 / 0.63 s | 2.7 | 0 % / 0.485 / 0.41 s |
| Hartmann6 | 8 (6) | 500 (10) | 20 % / 0.333 / 0.97 s | 10 % / 0.318 / 1.7 s | 2.1 | 0 % / 0.318 / 3.2 s |
| Hartmann6 | 8 (6) | 1000 (6) | 0 % / 0.187 / 2.4 s | 0 % / 0.187 / 5.7 s | 2.6 | 0 % / 0.187 / 16 s |

- LL never lower (best kept), misses fewer or equal everywhere, no material divergence (BFGS: 4
  of 144 sets, c = 2: 1).
- The cost of an inactive input is the two restarts: x 1.8–3.2 the single-start time. At n = 200
  BFGS10 (its starts in parallel) is faster than the restarted single start and finds the
  optimum every time; from n = 500 on BFGS10 costs x 3–8.
- Not enough with 4 inactive inputs of 8 (sinhalf d 8): 50–83 % misses against 0 % for BFGS10.
  The restart point contracts every theta toward the lower bound, the inactive ones too, and the
  restarted runs end in the same basins; restarting from the solution with only the long-range
  active components contracted is not measured (an inactive and an active long-range component
  cannot be told apart from theta alone).

Measured since on 30 sets per configuration (T3, `docs/dev/rationalization/T3-default-multistart.md`):
matern5_2, nugget (the criterion acts through the noise-free warm start of the nugget fit), LOO /
LMP (off: bit-identical); the `Kriging` default is now `"BFGS4"`, the criterion is kept for a
single start. Not measured by the tables above: matern5_2; nugget / noise models; LOO / LMP objectives
(off); the R / Octave / Julia binding tests (not runnable on the machine of the measurements; the
C++ suite, 220 tests, and the Python tests pass with and without the criterion).

Decision: keep the constant per kernel. The robustness at large n belongs to the starts (#418):
the long-range restart above (c = 2, on by default for a single start; removed in 2.0, #466) gave BFGS10's optimum on
120 of 122 sets at 1.1–2 x the single-start time (BFGS10: 3–8 x), x 2–3 with inactive inputs; a
multistart remains the only reliable choice with many inactive inputs. Not measured: matern5_2,
n > 2000, more than 2 sets at n 2000, a machine with more cores (budgets 100 / 200 % distinct).

## One rule for every class (#465)

Rule, for `Kriging`, `WarpKriging` / `MLPKriging` and `NestedKriging` (its submodels): the
search and the objective accessors (`logLikelihood()`, `leaveOneOut()`, `logMargPost()`) use the
search diagonal 1 + `J`, the committed model is exact, and an accessor always equals its
objective function at the committed parameters (`logLikelihood() == logLikelihoodFun(theta())`):
after `fit`, `update` (with or without refit) and `load` (`tests/JitterRuleTest.cpp`). Kriging
and NestedKriging already followed it (T7 smoke profile, 400 fits: bit-identical); WarpKriging /
MLPKriging returned the committed exact model's log-likelihood after `update(refit = false)` and
for a file saved without `objective_ll`.

Two other rules were measured and not kept (`bench-fit-protocol --candidates 1`: the model of
each Kriging fit rebuilt at its theta with jitter 0 and J, checked against `logLikelihood()` and
`predict`; `bench/thread-budget/jitter_rule_study.cpp` for the other classes, with a temporary
study hook in the library, not committed):

- (i) **`logLikelihood()` of the committed exact model.** It is not the quantity the fit
  maximizes: theta is not its maximizer and it differs from the objective by up to 61 (LL, gauss,
  n 200), 180 (LOO fit), 487 (matern5_2, n 1000) and 668 (gauss Branin, n 1000) units. Where R is
  numerically singular it is rounding: the plain Cholesky fails on 30 of 120 gauss fits at
  n 500 and at n 1000 (R has negative eigenvalues in floating point, the value then comes from
  the stepwise `num_nugget` retry), and two exact evaluations (Cholesky, eigen-decomposition)
  differ by up to 0.2 (n 200), 0.4 (matern5_2, n 1000) and 2.9 (LOO fit, n 200) units. With
  warps that bring rows of Phi together it falls far below the objective: MLPKriging after
  `update(refit = false)`, gauss / matern5_2, n 100-200: up to 907 / 587 units.
- (ii) **Commit with the search jitter** (WarpKriging before #428). It costs the accuracy the
  exact commit recovers: test RMSE ratio to the exact model, p90 / max, gauss LL n 200 1.64 / 2.44,
  n 500 1.81 / 2.35, n 1000 2.37 / 2.69, LOO n 200 1.86 / 6.08; matern5_2 n 500 1.24 / 2.49;
  NLPD p90 +0.8 to +1.05 (gauss n 200-1000); the median is 1 (hartmann6, sinhalf8 unchanged; Branin
  and sin4 carry the cost: gauss Branin median ratio 1.69).

| kernel | objective | n | fits | LL exact − LL(J), median / max | exact Cholesky fails | LL exact, Cholesky vs eigen, max | RMSE (ii) / exact, median / p90 / max | NLPD (ii) − exact, p90 | coverage 95 %, exact / (ii) |
|---|---|---|---|---|---|---|---|---|---|
| gauss | LL | 100 | 120 | 5e-08 / 2 | 0 | 6.5e-06 | 1 / 1.023 / 1.182 | 0.0493 | 0.917 / 0.919 |
| gauss | LL | 200 | 120 | 3e-07 / 60.7 | 0 | 0.21 | 1 / 1.641 / 2.439 | 1.05 | 0.940 / 0.950 |
| gauss | LL | 500 | 120 | 0.000108 / 240 | 30 | 2.3e-05 | 1 / 1.808 / 2.351 | 0.806 | 0.968 / 0.969 |
| gauss | LL | 1000 | 120 | 0.00944 / 668 | 30 | 0.077 | 1 / 2.365 / 2.692 | 0.937 | 0.969 / 0.971 |
| gauss | LMP | 100 | 120 | 2.6e-08 / 2.1 | 0 | 4.6e-06 | 1 / 1.023 / 1.188 | 0.0505 | 0.900 / 0.900 |
| gauss | LMP | 200 | 120 | 4e-07 / 61.2 | 0 | 0.21 | 1 / 1.646 / 2.456 | 1.05 | 0.937 / 0.946 |
| gauss | LOO | 100 | 120 | 0 / 22.5 | 0 | 0.00056 | 1 / 1.126 / 1.568 | 0.195 | 0.893 / 0.899 |
| gauss | LOO | 200 | 120 | 5e-08 / 180 | 0 | 2.9 | 1 / 1.858 / 6.08 | 0.988 | 0.934 / 0.941 |
| matern5_2 | LL | 100 | 120 | 1e-07 / 3.26 | 0 | 1.1e-05 | 1 / 1.001 / 1.09 | 0.00794 | 0.949 / 0.949 |
| matern5_2 | LL | 200 | 120 | 0.0736 / 33.1 | 0 | 0.0039 | 1 / 1.105 / 1.334 | 0.235 | 0.976 / 0.977 |
| matern5_2 | LL | 500 | 120 | 50.3 / 153 | 0 | 0.12 | 1 / 1.24 / 2.494 | 0.325 | 0.987 / 0.987 |
| matern5_2 | LL | 1000 | 120 | 165 / 487 | 0 | 0.44 | 1 / 1 / 1.011 | 0.0121 | 0.987 / 0.987 |
| matern5_2 | LMP | 100 | 120 | 4e-07 / 4.24 | 0 | 3.5e-05 | 1 / 1.002 / 1.093 | 0.02 | 0.945 / 0.944 |
| matern5_2 | LMP | 200 | 120 | 1.24 / 33.9 | 0 | 0.0051 | 1 / 1.105 / 1.343 | 0.235 | 0.979 / 0.979 |
| matern5_2 | LOO | 100 | 120 | 8.8e-06 / 5.48 | 0 | 5.2e-05 | 1 / 1.056 / 1.204 | 0.0905 | 0.940 / 0.940 |
| matern5_2 | LOO | 200 | 120 | 0.48 / 73.5 | 0 | 0.014 | 1 / 1.227 / 1.585 | 0.403 | 0.978 / 0.979 |

T7 data (functions sin4, hartmann6, branin4, sinhalf8, 30 sets each), noise-free, `BFGS4`;
4-vCPU Intel Xeon VM @ 2.1 GHz, gcc 13.3, OpenBLAS 0.3.26 pthreads, Release (2026-11-12). With a nugget or a noise vector J = 0: the three rules coincide. The independent
reconstruction agrees with `logLikelihood()` to 1e-4 except on one fit of 120 (matern5_2, sin4,
n 1000, set 29): 123 units, the rcond test of the retry (below).

Other classes (`jitter_rule_study`: Kriging, WarpKriging with `"none"` and `"kumaraswamy"` warps,
MLPKriging({8}, 2, tanh), NestedKriging 4 groups; gauss, matern5_2, matern3_2; noise-free and a
known noise variance (0.05 sd(y))^2; the four T7 functions, n 100 and 200, 10 sets, `BFGS4`;
`update(refit = false)` with 10 points). "upd" is the value after that update; `llfun` is
`logLikelihoodFun(theta())`; "before #465" is the committed library's `logLikelihood()`:

| model | kernel | noise | fits | upd: abs(LL before #465 − llfun), median / max | (i) at fit: LL exact − objective, min / max | (i) upd: LL exact − objective, min / max | Kriging's objective − this one at the same theta, max |
|---|---|---|---|---|---|---|---|
| none | gauss | hetero | 80 | 0.0204 / 3.66 | -4.39e-05 / 3.19e-05 | -3.66 / -4.26e-05 | 4.4e-05 |
| none | gauss | none | 80 | 5e-07 / 73.7 | -0.493 / 59.8 | -0.807 / 73.7 | 0 |
| none | matern3_2 | hetero | 80 | 0.0284 / 1.07 | -8.89e-05 / 0.000603 | -1.07 / 0.347 | 0.0006 |
| none | matern3_2 | none | 80 | 6.02e-05 / 0.106 | 0 / 0.0916 | -1e-08 / 0.106 | 0.092 |
| none | matern5_2 | hetero | 80 | 0.0289 / 2.44 | -0.000195 / 0.000379 | -2.44 / 0.337 | 0.00038 |
| none | matern5_2 | none | 80 | 4.35e-05 / 39.6 | 0 / 33.1 | -3e-08 / 39.6 | 0 |
| kuma | gauss | hetero | 80 | 0.0172 / 8.75 | -0.0021 / 0.000933 | -8.75 / 0.0424 | — |
| kuma | gauss | none | 80 | 1.31e-06 / 66.1 | -55.6 / 40.3 | -66.1 / 41.6 | — |
| kuma | matern3_2 | hetero | 80 | 0.0235 / 7.64 | -8e-07 / 0.000619 | -7.64 / 0.435 | — |
| kuma | matern3_2 | none | 80 | 0.000205 / 0.172 | 0 / 0.145 | -1.2e-07 / 0.172 | — |
| kuma | matern5_2 | hetero | 80 | 0.0229 / 14.1 | -0.000172 / 0.000459 | -14.1 / 0.354 | — |
| kuma | matern5_2 | none | 80 | 0.000355 / 34.8 | 0 / 28.8 | -4.39 / 34.8 | — |
| mlp | gauss | none | 80 | 27.2 / 907 | -12.3 / 56.5 | -907 / 57.3 | — |
| mlp | matern3_2 | none | 80 | 0.0354 / 170 | -155 / 4.74 | -170 / 1.04 | — |
| mlp | matern5_2 | none | 80 | 98.9 / 812 | -90.6 / 4e-07 | -812 / 5 | — |

Rule (ii) on the same data (5 sets; theta identical in every pair: the search does not change):

| model | kernel | noise | pairs | RMSE (ii) / exact, median / p90 / max | NLPD (ii) − exact, p90 / max | coverage 95 %, exact / (ii) |
|---|---|---|---|---|---|---|
| none | gauss | hetero | 40 | 1 / 1 / 1 | 0 / 1e-07 | 0.935 / 0.935 |
| none | gauss | none | 40 | 1 / 1.158 / 2.439 | 0.32 / 1.2 | 0.937 / 0.941 |
| none | matern3_2 | hetero | 40 | 1 / 1 / 1 | 2e-07 / 4e-06 | 0.976 / 0.976 |
| none | matern3_2 | none | 40 | 1 / 1 / 1 | 0.0002 / 0.00106 | 0.980 / 0.980 |
| none | matern5_2 | hetero | 40 | 1 / 1 / 1 | 4e-08 / 1e-05 | 0.959 / 0.959 |
| none | matern5_2 | none | 40 | 1 / 1.062 / 1.334 | 0.127 / 0.482 | 0.972 / 0.972 |
| kuma | gauss | hetero | 40 | 1 / 1 / 1 | 0 / 1e-06 | 0.897 / 0.897 |
| kuma | gauss | none | 40 | 1 / 1.004 / 1.052 | 0 / 0.187 | 0.851 / 0.885 |
| kuma | matern3_2 | hetero | 40 | 1 / 1 / 1 | 2e-06 / 1e-05 | 0.971 / 0.971 |
| kuma | matern3_2 | none | 40 | 1 / 1 / 1.001 | 0.00025 / 0.00174 | 0.974 / 0.974 |
| kuma | matern5_2 | hetero | 40 | 1 / 1 / 1 | 0 / 1e-06 | 0.944 / 0.944 |
| kuma | matern5_2 | none | 40 | 1 / 1.006 / 1.045 | 0.0393 / 0.224 | 0.948 / 0.953 |
| mlp | gauss | none | 40 | 0.9965 / 1.017 / 1.354 | 0.0401 / 0.406 | 0.954 / 0.952 |
| mlp | matern3_2 | none | 40 | 1 / 1 / 1.029 | 0 / 0.00043 | 0.952 / 0.955 |
| mlp | matern5_2 | none | 40 | 1 / 1 / 1.046 | 0 / 0.0345 | 0.961 / 0.961 |
| nested | gauss | none | 40 | 1 / 1 / 1.006 | 2e-05 / 0.0113 | 0.628 / 0.628 |
| nested | matern3_2 | none | 40 | 1 / 1 / 1 | 0 / 0 | 0.823 / 0.823 |
| nested | matern5_2 | none | 40 | 1 / 1 / 1 | 3.1e-05 / 0.00011 | 0.746 / 0.746 |

- Before #465, WarpKriging / MLPKriging changed the meaning of `logLikelihood()` after
  `update(refit = false)`: MLPKriging gauss / matern5_2 then reported a value 27 / 99 units
  (median) and up to 907 / 812 units away from the objective; Kriging re-evaluated the objective.
- (i) moves the value of every class wherever J > 0 and R is near singular (Kriging gauss up to
  60, kumaraswamy gauss −56 to +40, MLP −155 to +57 at the fit) and makes it a function of the
  rounding (above).
- (ii) costs WarpKriging `"none"` what it costs Kriging (gauss: RMSE x 2.4 at worst, NLPD +1.2);
  kumaraswamy, MLP and NestedKriging lose little (RMSE <= x 1.35, NLPD <= +0.41): their stdev is
  dominated by the warps / the aggregation.
- The `N` floor of the WarpKriging search: Kriging's objective at the same theta differs by up to
  0.09 (matern3_2, noise-free) and 6e-4 (with noise); 0 for gauss / matern5_2 noise-free (same J).

### The num_nugget floor of the WarpKriging search: removal measured

Variant "no floor" (study hook `LK_JR=nofloor`, `jitter_rule_study`): WarpKriging searches with
Kriging's jitter, `kernel_chol_jitter` noise-free and 0 with a noise vector, instead of at least
`N`. It changes the search only where the floor acts: matern3_2 / exp (noise-free and noise),
gauss / matern5_2 with noise. Models: `"none"` warps, kumaraswamy, MLPKriging, `"none"` plus a
categorical(3,2) or ordinal(4) column (`cat`, `ord`), and `disc`: discrete inputs only,
categorical(4,2) x ordinal(5), 20 combinations for n 100-200, so duplicated rows and R exactly
singular at every theta (the case the floor was put for). The four T7 functions, n 100 and 200,
5 sets (gauss / matern5_2 with noise: 3), `BFGS4`, 4 threads; the same at 1 thread
(`LK_NUM_THREADS_PERCENT=25`) for matern3_2 / exp.

| model | kernel | noise | sets | theta identical | abs dLL median / max | RMSE no floor / floor, median / max | NLPD diff, max abs | coverage 95 %, floor / no floor |
|---|---|---|---|---|---|---|---|---|
| none | exp | hetero | 40 | 37 | 1e-07 / 8.2e-07 | 1 / 1 | -1e-07 | 0.987 / 0.987 |
| kuma | exp | hetero | 40 | 5 | 0.0014 / 0.936 | 1 / 1.025 | 0.0202 | 0.985 / 0.984 |
| cat | exp | hetero | 40 | 25 | 1e-07 / 1.71e-05 | 1 / 1 | 2.4e-05 | 0.986 / 0.986 |
| ord | exp | hetero | 40 | 22 | 1e-07 / 3.8e-06 | 1 / 1 | -0.00011 | 0.985 / 0.985 |
| disc | exp | hetero | 40 | 1 | 1.4e-05 / 0.187 | 1 / 1 | -0.00997 | 0.971 / 0.971 |
| none | matern3_2 | hetero | 40 | 17 | 2.1e-06 / 0.000603 | 1 / 1 | -1e-06 | 0.976 / 0.976 |
| kuma | matern3_2 | hetero | 40 | 3 | 0.00039 / 1.22 | 1 / 1.107 | 0.188 | 0.971 / 0.970 |
| cat | matern3_2 | hetero | 40 | 1 | 1.8e-05 / 0.00913 | 1 / 1.001 | 0.00132 | 0.974 / 0.974 |
| ord | matern3_2 | hetero | 40 | 6 | 3.4e-06 / 0.000711 | 1 / 1 | 0.00013 | 0.972 / 0.972 |
| disc | matern3_2 | hetero | 40 | 0 | 0.0019 / 0.247 | 0.9998 / 1.005 | -0.0115 | 0.954 / 0.954 |
| none | exp | none | 40 | 40 | 1e-07 / 1.15e-06 | 1 / 1 | 0 | 0.987 / 0.987 |
| kuma | exp | none | 40 | 13 | 0.0013 / 0.477 | 1 / 1.025 | -0.012 | 0.984 / 0.984 |
| mlp | exp | none | 40 | 0 | 13 / 58.9 | 0.9931 / 1.556 | 0.637 | 0.946 / 0.953 |
| cat | exp | none | 40 | 38 | 1e-07 / 9.91e-07 | 1 / 1 | 2e-08 | 0.986 / 0.986 |
| ord | exp | none | 40 | 38 | 1e-07 / 1e-06 | 1 / 1 | 0 | 0.985 / 0.985 |
| disc | exp | none | 40 | 40 | 0 / 0 | 1 / 1 | 0 | 1.000 / 1.000 |
| none | matern3_2 | none | 40 | 12 | 5.1e-05 / 0.0917 | 1 / 1 | -0.00041 | 0.980 / 0.980 |
| kuma | matern3_2 | none | 40 | 0 | 0.0023 / 0.508 | 1 / 1.002 | -0.0448 | 0.974 / 0.975 |
| mlp | matern3_2 | none | 40 | 0 | 14 / 167 | 0.9991 / 2.184 | -4.86 | 0.952 / 0.956 |
| cat | matern3_2 | none | 40 | 7 | 5.4e-05 / 0.0745 | 1 / 1.002 | 0.00037 | 0.977 / 0.977 |
| ord | matern3_2 | none | 40 | 12 | 5.3e-05 / 0.0756 | 1 / 1 | -0.00043 | 0.971 / 0.971 |
| disc | matern3_2 | none | 40 | 40 | 0 / 0 | 1 / 1 | 0 | 1.000 / 1.000 |
| none | gauss | hetero | 24 | 8 | 5.4e-07 / 3.19e-05 | 1 / 1 | 7e-05 | 0.935 / 0.935 |
| kuma | gauss | hetero | 24 | 0 | 0.0027 / 0.467 | 1 / 1.009 | -0.0412 | 0.896 / 0.897 |
| cat | gauss | hetero | 24 | 1 | 2.8e-06 / 0.00109 | 1 / 1 | 0.00112 | 0.914 / 0.914 |
| ord | gauss | hetero | 24 | 5 | 6.4e-06 / 16 | 1 / 1.17 | 0.217 | 0.909 / 0.910 |
| disc | gauss | hetero | 24 | 0 | 0.00029 / 0.00245 | 1 / 1.005 | 0.0104 | 0.930 / 0.930 |
| none | matern5_2 | hetero | 24 | 11 | 5.6e-06 / 0.00411 | 1 / 1.006 | 0.00473 | 0.964 / 0.964 |
| kuma | matern5_2 | hetero | 24 | 0 | 0.0018 / 1.15 | 1 / 1.012 | -0.0466 | 0.953 / 0.953 |
| cat | matern5_2 | hetero | 24 | 0 | 0.00011 / 0.122 | 1 / 1.003 | 0.00885 | 0.949 / 0.949 |
| ord | matern5_2 | hetero | 24 | 2 | 8.9e-06 / 0.000418 | 1 / 1 | 4e-05 | 0.957 / 0.957 |
| disc | matern5_2 | hetero | 24 | 0 | 0.00035 / 0.0766 | 1 / 1.081 | 0.0689 | 0.938 / 0.938 |

- `disc` noise-free: bit-identical. With duplicated rows and J = 0 the Cholesky fails at every
  evaluation and the retry adds `N` at its first level: the retry already acts as the floor.
- `"none"`, `cat`, `ord`, `disc` with noise: |dLL| <= 0.25 but one `ord` gauss fit (16, RMSE
  x 1.17); kumaraswamy: |dLL| <= 1.2, RMSE <= x 1.11.
- MLPKriging (noise-free, exp / matern3_2): median |dLL| 13-14, up to 167, RMSE median x 0.99-1.00,
  up to x 2.2, both ways (exp: 22 better, 18 worse; matern3_2: 11 better, 28 worse, median dLL
  -7.5): the Adam path changes with any perturbation; no systematic effect shown.
- 1 thread vs 4 threads: 0 divergence of 786 configurations with and without the floor (low power
  here: these kernels are well conditioned at n <= 200).
- Fit time: no systematic difference (runs measured under load, comparable to each other only).

No measured gain or loss from removing the floor, except MLPKriging, which moves both ways. Kept
for now (decision pending, #465); its only measured cost is the comparability of
`logLikelihood()` with Kriging (up to 0.09, above).

### The rcond test of the Cholesky retry (the anomaly above)

`safe_chol_lower` retries (`N`·10^k) when the Cholesky fails **or** when `rcond(L)^2 < 1e-18`
(`LinearAlgebra::min_rcond`). The second test uses a 1-norm estimate, pessimistic by about 4
orders of magnitude here. The fit of the anomaly (matern5_2, sin4, n 1000, set 29): R + J I has
rcond 1.25e-14 (548 eigenvalues below 10 J, the smallest J itself) and the plain Cholesky
succeeds, but the estimate is 1.11e-18. At the fitted theta the test fires, the retry adds 1e-10
and the objective drops by 123:

| theta x | 0.99 | 0.999 | 1.000 | 1.001 | 1.01 |
|---|---|---|---|---|---|
| objective | 3924.41 | 3925.09 | 3801.81 | 3801.63 | 3799.91 |

The optimizer stops on that jump. With the test off (`LinearAlgebra::check_chol_rcond(false)`:
retry only when the Cholesky fails) the same fit ends at a smooth interior maximum, 3926.28,
the objective continuous around it. So the fixed jitter does not remove the discontinuity when
lambda_max / J reaches ~1e13 (matern5_2, J 1e-10, n 1000): the rcond test brings it back, not a
failing Cholesky.

T7 base, noise-free LL, `BFGS4`, 30 sets x 4 functions, test on (current) vs off
(`bench-fit-protocol --rcond-check 0`):

| kernel | n | fits | theta identical | LL (no test) − LL (test), median / min / max | better > 1 / worse < −1 | RMSE ratio no test / test, median / min / max | > 1.1 / < 0.9 | wall median, test / no test (s) |
|---|---|---|---|---|---|---|---|---|
| gauss | 200 | 120 | 120 | 0 / 0 / 0 | 0 / 0 | 1 / 0.9226 / 1 | 0 / 0 | 0.213 / 0.273 |
| gauss | 500 | 120 | 120 | 0 / 0 / 0 | 0 / 0 | 1 / 1 / 1 | 0 / 0 | 1.27 / 1.46 |
| gauss | 1000 | 120 | 120 | 0 / 0 / 0 | 0 / 0 | 1 / 0.8007 / 1 | 0 / 1 | 6.97 / 7.31 |
| matern5_2 | 200 | 120 | 120 | 0 / 0 / 0 | 0 / 0 | 1 / 1 / 1 | 0 / 0 | 0.242 / 0.392 |
| matern5_2 | 500 | 120 | 120 | 0 / 0 / 0 | 0 / 0 | 1 / 0.3973 / 1 | 0 / 25 | 1.61 / 1.57 |
| matern5_2 | 1000 | 120 | 52 | 0 / -0.0138 / 124 | 13 / 0 | 0.9998 / 0.2338 / 1 | 0 / 60 | 7.68 / 5.45 |

- The test also hits the **committed model**, said to be exact (J = 0): where R has rcond
  ~1e-15 the Cholesky succeeds but the test adds a retry nugget. matern5_2 n 500: 26 fits of 120,
  RMSE median 0.00159 → 0.00103, NLPD −4.56 → −5.22 without the test, coverage unchanged; the
  library's prediction then matches an independent exact reconstruction to 8.6e-6 (0.022 with the
  test). n 1000: 69 fits move, RMSE median 0.000211 → 0.000108, NLPD −5.19 → −5.82; the LL is better
  by > 1 on 13 fits (up to 124), never worse than −0.014.
- gauss: almost nothing (3 fits at n 1000, 1 at n 200 where the coverage of the exact model is
  0.85 against 0.94): from n 500 the exact gauss Cholesky fails outright (30 of 120 fits) and the
  retry happens with or without the test.
- Not measured: the test on the other paths (matern3_2 / exp, `simulate`, WarpKriging,
  NestedKriging, the approximate methods). Decision pending (#465): retry only on a failing
  Cholesky, or a less pessimistic test (e.g. bounded by J).

#### Time cost of the test

The question "would a retry on a failing Cholesky only cost more time?" has its premise
inverted: a failing Cholesky is detected for free (`chol` returns false); the rcond test is the
added cost. `rcond_chol` takes `L` by value (a copy) and holds a global mutex
(`rcond_mutex`); `arma::rcond` detects the triangular `L` (LAPACK `dtrcon`, O(n²)).

Microbenchmark, one factorization, OpenBLAS 1 thread: rcond test / Cholesky = 1.1 (n 100),
1.9 (200), 1.3 (500), 0.9 (1000), 0.7 (2000); 4 concurrent workers (the multistart case):
1.7-2.9 (the mutex serializes); 4 BLAS threads: 0.3-1.5. So the test costs about as much as the
Cholesky it checks, but the Cholesky is a minor part of an evaluation (the gradient is O(d n³)).

End to end, `bench-fit-protocol`, T7, gauss / matern5_2, noise none / nugget, `BFGS` and
`BFGS4`, n 200 / 500 / 1000, 10 sets (n 1000: 8, the run stopped at its time limit), machine
idle, runs in the order on, off, on again (noise reference):

- fits ending at the same theta (761 of 893): off / on median 0.88-1.03 per configuration,
  pooled wall time off / mean(on, on again) 0.93. The two "on" runs differ by a median
  1.03-1.15, so the gain of removing the test is a few % and of the order of the noise.
- fits ending elsewhere: the trajectory changes, so the time is that of another fit.
  matern5_2 n 1000 noise-free: 49 fits, total wall 334 s → 172 s (median ratio 0.67), LL never
  worse than −0.01, better up to 119, RMSE median × 0.66.
- **nugget**: matern5_2 n 500, 33 fits move, LL median **−39** (−253 … +133), RMSE median
  **× 1.23** (0.66 … 2.23) without the test, deterministic (on / on again identical). n 1000:
  44 fits move, LL median 0, down to −133, RMSE median × 1.00 (up to × 1.33). Removing the test
  is not a gain on the nugget path: there the retry acts as a regularization of the search.

So no time argument either way (the test costs a few %); the decision is on the fitted models,
which move in opposite directions noise-free (better without the test) and with a nugget (worse
without it). A uniform "retry only on a failing Cholesky" is not supported by these numbers.

#### A test bounded by the diagonal (study mode)

Study code, kept on the branch `v2/rcond-study` and not merged:
`LinearAlgebra::set_chol_rcond_bound(mode)` (default 0, unchanged; `bench-fit-protocol
--rcond-bound`). `cholCov` skips the rcond test when the diagonal shift delta of
`factor * C + diag(d)` already bounds the 1-norm reciprocal condition number,
delta / (sqrt(n) (max d + factor (n − 1))) >= `min_rcond`. Mode 1: constant shift on a unit
correlation only (the search jitter J, WarpKriging's floor); mode 2: any shift (nugget
1 − alpha, heterogeneous noise). The other `safe_chol_lower` callers (block update,
`simulate`, NestedKriging) keep the test. With J 1e-10 the bound is 3e-15 at n 1000: the test is
always skipped in the noise-free search; the exact committed model (J = 0) has no bound and keeps
it.

Same protocol as above (`BFGS4`, 10 sets x 4 functions), against the current behaviour and the
test off:

| mode | kernel | noise | n | theta = current / = test off | LL − current: median / min / max | RMSE / current: median / max, > 1.1 / < 0.9 | NLPD median: current / mode / test off | wall total: current / mode / test off (s) |
|---|---|---|---|---|---|---|---|---|
| 1 | gauss | none | 200-1000 | 120 / 120 | 0 | 1 | identical | 276 / 295 / 266 |
| 1 | matern5_2 | none | 200, 500 | 80 / 80 | 0 | 1 | identical | 52.9 / 63.8 / 51.6 |
| 1 | matern5_2 | none | 1000 | 16 / **40** | 0 / −0.014 / +35.3 | 1 / 2.48, 8 / 0 | −4.81 / **−4.24** / −5.43 | 249 / 178 / 175 |
| 1 | gauss, matern5_2 | nugget | 200 | 24 / — | identical (J = 0 with a noise model) | | | |
| 2 | gauss | nugget | 200-1000 | 120 / 108 | 0 | 1 | identical | 405 / 394 / 390 |
| 2 | matern5_2 | nugget | 200, 500 | 79 / 64 | 0 / −0.44 / 0 | 1 | identical | 119 / 127 / 111 |
| 2 | matern5_2 | nugget | 1000 | 37 / 18 | 0 / −30.2 / +5.46 | 1 / 1.1, 0 / 0 | identical | 401 / 403 / 375 |

- Mode 1 makes the noise-free search that of the test off (theta identical on 160 of 160 fits)
  and removes its time cost (matern5_2 n 1000: 249 → 178 s). But the predictions get **worse**
  than now on 8 fits of 40 (RMSE up to × 2.48, NLPD median −4.81 → −4.24), never better: the
  committed model keeps the test, and the retry nugget (1e-10) it adds costs more at the
  longer-range theta now found. Against the test off, RMSE median × 1.34.
- Wall times: the mode runs came after the others, and on fits with an identical theta mode 1
  is 7-20 % slower than the current behaviour although it skips the test: run-to-run drift of
  the same order as the cost of the test, consistent with the timing section above.
- Mode 2 with a nugget: almost the current behaviour, not that of the test off (the degradation
  of the test off, above, does not appear): where the search went astray without the test,
  1 − alpha is too small for the bound, which keeps the test. Neither gain nor loss.
- Bounding the search alone is therefore not enough: the decision concerns the committed model
  too. The combination "bound J in the search, no rcond test on the exact noise-free committed
  model (retry on a failing Cholesky only), test kept with a noise model" is, noise-free, the
  "test off" row above (same search theta 160 / 160, same committed factorization), and with a
  noise model the current behaviour: measured gains noise-free (matern5_2 n 1000 RMSE median
  × 0.66, LL never worse than −0.014), no change with a nugget. Not measured: matern3_2 / exp,
  WarpKriging, NestedKriging, `simulate`, update.

#### Widened study: all kernels, classes, simulate and update

Modes 3 and 4 (branch `v2/rcond-study` as well) complete the study: mode 3 skips the test whenever the shift is noise-free
(flawed: a nugget alpha = 1 exactly gives the same exact matrix), mode 4 is mode 2 plus no test
on the noise-free committed model (`LinearAlgebra::CommittedCholScope`, opened by
`Kriging::make_committed_Model` and the committed cache of `WarpKriging::populate_Model`).
Driver `bench/thread-budget/rcond_study.cpp` (same branch) (`LK_RCOND=on|off|nf|J|diag|diagc`): `BFGS4`,
functions sin4, hartmann6, branin4, sinhalf8, kernels gauss, matern5_2, matern3_2, exp; per fit
LL, theta, RMSE / NLPD / cov95 on 1000 test points, interpolation error, `update` (10 points,
no refit) and, for Kriging, 200 `simulate` paths at 200 points. Fits changed against the
current behaviour (on):

| class | noise | n | sets x functions | fits | test off | mode 2 (diag) | mode 4 (diagc) |
|---|---|---|---|---|---|---|---|
| Kriging | none | 100-500 | 10 x 4 | 480 | RMSE < × 0.9 on 9 | identical | = test off |
| Kriging | none | 1000 | 5 x 4 | 80 | RMSE < × 0.9 on 10 (down to × 0.48), LL up to +32 | RMSE > × 1.1 on 4 (up to × 2.48) | = test off |
| Kriging | nugget | 100-500 | 10 x 4 | 480 | LL < −1 on 10, RMSE > × 1.1 on 10 | 1 theta moved | = mode 2 |
| Kriging | nugget | 1000 | 5 x 4 | 80 | 17 theta moved, LL −57 / +14 | 2 theta moved, LL −30 / +5 | = mode 2 |
| Kriging | hetero | 100-1000 | | 560 | identical | identical | identical |
| Warp none, kuma | none | 100-500 | 5 x 3, 3 x 4 | 336 | RMSE < × 0.9 on 3 | identical | = test off |
| Warp none, kuma | hetero | 100-500 | | 336 | identical | identical | identical |
| NestedKriging | none | 100-500 | | 168 | identical | identical | identical |
| MLPKriging | none | 100, 200 | 5 x 3 | 120 | **RMSE > × 1.1 on 6** (× 1.15 to × 1.97) | identical | = test off |

`simulate` and `update` (z-scores, RMSE after update) never differ beyond the fits above.

- Noise-free, the test fires only on gauss and matern5_2 (never matern3_2 / exp), and acts only
  on the committed model: theta and LL are those of the test off in the 480 fits n <= 500.
  Without it the committed model interpolates (max error 4.8e-3 → 1.9e-6) and predicts better
  on 22 fits (Kriging, Warp n 500).
- MLPKriging is the exception: the 6 fits (branin4, matern5_2, n 100 and 200) have the same
  theta and LL; with the test the committed model gets the retry nugget, interpolates worse
  (1e-2) and predicts better; without it the exact model interpolates to 1e-3 only. The matrix
  is genuinely ill-conditioned there (close points in the learned feature space): the test
  protects. No variant tested separates this case from the false alarm of Kriging matern5_2.
- With a nugget, the test off degrades the search (alpha reaching 1 gives an exact matrix);
  modes 2 and 4 keep the test there and stay at the current behaviour, up to 3 fits of 560
  moved both ways.
- Hence no rcond rule is changed here: mode 4 wins more often (22 fits against 6) but loses
  where the protection is real. A criterion for the committed model (e.g. a posteriori check of
  the interpolation residual) is left to #496.

#### Residual of the committed model (#496): the rule

Adopted as the default (2026-11), the study modes 1-4 removed (`set_chol_rcond_bound`,
`rcond_study` variants `J`, `diag`, `nf`, `diagc`, `res`; the "current behaviour" below is the
release before). The rule: in `cholCov` / `update_cholCov` the rcond test is skipped when the
diagonal bounds rcond (mode 2: search jitter, nugget, noise); the noise-free committed model is
factorized without it and kept if its interpolation residual is <= `chol_residual_tol` (1e-5,
`LinearAlgebra::set_chol_residual_tol`, C++ only), else factorized again with the test. The
residual is taken against the matrix factorized, R + delta I, delta the nugget the retry added
when the exact Cholesky failed: max |y − F b − (R + delta I) alpha| / sd(y), the round-off of the
factorization only. Against R it included delta alpha, the deliberate effect of that nugget,
and could sit at the tolerance: Kriging gauss, n 50 (`ConcurrentCallsTest`), 9.6e-6 against R,
1.1e-10 against R + delta I; with MKL on the CI runner the fallback then depended on the thread
count (sigma2 10 %, stdev × 6 apart). Same decisions as the study on the 90 fits re-run (Kriging
sin4 / branin4 n 200 / 500, MLPKriging branin4 / branin / sin_2 n 100 / 200, the 10 protected
MLPKriging fits included). A block update (`update(refit = false)`) keeps the rcond test on its
Schur complement and is not checked.

A Cholesky of the noise-free committed model that succeeds with its smallest pivot at the
rounding level, min L_ii² < 4 eps ‖R‖₁, counts as failing (retry nugget). Without the rcond
test, a numerically singular R otherwise gives the exact model or the retry-nugget one
depending on the rounding: Kriging gauss n 50 (`ConcurrentCallsTest`), λ_min / λ_max 8e-19,
succeeds on 9 of 50 perturbations of 1e-16 (MKL CI: sigma2 10 %, stdev × 6 apart between
threads); those successes have min L_ii² / ‖R‖₁ <= 5.4e-17, the rcond false alarms >= 1.7e-14
(matern5_2 / gauss, n 200-500). Re-run against the study: Kriging 144 of 144 fits unchanged
(n 100-1000, 5 / 3 sets), WarpKriging 47 of 48 (kumaraswamy gauss branin4 n 500 set 1 back to
the former model: one of the two coverage losses above), MLPKriging 2D: 6 of the 11 changed
fits back to the former model (numerically singular there, so not reproducible across BLAS),
one more within × 1.05. Net on MLPKriging: 6 of 156 fits change, 3 better by more than 10 %
(down to × 0.60), none worse by more than 5 %.
NestedKriging keeps its own group factorization with the rcond test for the NK aggregation.
Taking the submodel's exact committed factor instead (so that NK with one group is the
submodel) was measured and not kept: on 72 NestedKriging fits (gauss / matern5_2, plain /
`none` / kumaraswamy warps, n 120 / 300, 3 groups, 6 sets) RMSE never worse (down to × 0.72)
but coverage lower on 3 gauss n 120 fits (0.67 → 0.47, 0.75 → 0.47), and the NK interpolation
of the design with gauss and warps became fragile: the aggregation matrix `K_M` is near
singular at design points, and the same test (`NestedKrigingTest`, warped subsample) gave
4.5e-6 (MKL here), 4.5e-5 (OpenBLAS) and 1.1e-3 (oneMKL on the CI runner); three tests at
1e-3 failed on some BLAS. The retry nugget of the rcond test regularizes it. NK with one group
now differs from its exact submodel by that nugget (2.8e-4, gauss kumaraswamy n 60).

The measurements of the study mode follow.


Results and analysis scripts: `bench/thread-budget/results/rcond-residual-496.tar.gz`
(`<name>_on.csv` current behaviour, `_inf` mode 5 without fallback, `_res` tolerance 1e-5).

Mode 5 (`set_chol_rcond_bound(5)`, `rcond_study` variant `res`, tolerance `LK_RES_TOL`) is
mode 4 plus an a posteriori check: the noise-free committed model is first factorized without
the rcond test (a failing Cholesky still retries); its interpolation residual
max |y − F b − R alpha| / sd(y) (alpha = R^-1 (y − F b), b the GLS trend) is computed in
O(n²) (`KrigingImpl::interpolation_residual`); above `LinearAlgebra::chol_residual_tol`
(default 1e-5) the model is factorized again with the rcond test, i.e. the current behaviour.
The check is applied where mode 4 removes the test: `Kriging::make_committed_Model` and the
committed cache of `WarpKriging` / `MLPKriging` (`KrigingImpl::populate_committed`); with a
noise model the model does not interpolate and nothing changes.

`‖R alpha − y‖` and the interpolation error at the training points are the same quantity: the
proposal of #496 has one criterion, not two. It is still a conditioning indicator (backward
stable Cholesky: residual ~ n eps kappa ‖alpha‖), but weighted by `y` rather than estimated
on `L` alone.

Campaign (`BFGS4`, noise-free, gauss and matern5_2, functions sin4, hartmann6, branin4,
sinhalf8, plus branin (2D) and sin_2 for MLPKriging), first the exact model without fallback
(tolerance 1e300, = mode 4 plus the measured residual) against the current behaviour, then
the tolerance 1e-5 for MLPKriging:

| class | n | sets | fits | changed vs current | residual of the exact model where it changed | RMSE better / worse (±10 %) |
|---|---|---|---|---|---|---|
| Kriging | 100-500 | 10 x 4 | 240 | 11 (same theta) | 3.6e-9 … 1.25e-6 | 9 / 0 (× 0.40 … × 0.93) |
| Kriging | 1000 | 5 x 4 | 40 | 14 (theta moved on 13: mode 4 search) | 3.8e-9 … 5.6e-7 | 10 / 0 (× 0.48 … × 0.74) |
| Warp none, kuma | 100-500 | 3 x 3 | 108 | 9 | 1.5e-9 … 4.5e-7 | 3 / 0 |
| MLP, exact (no fallback) | 100, 200 | 5 x 4 | 80 | 6 (branin4 matern5_2) | 0.04 … 0.9 (max over the inner fits) | 0 / **6** (× 1.16 … × 1.97) |
| MLP, tol 1e-5 | 100, 200 | 5 x 4 | 80 | **0** (78 fallbacks) | | 0 / 0 |
| MLP, tol 1e-5 | 100, 200 | 5 x 2 (branin, sin_2) | 40 | 5 | 2e-8 … 3.5e-5 | 4 / 0 (× 0.22 … × 0.93) |
| MLP, tol 1e-5 | 500 | 3 x 6 | 36 | 6 (branin, sin_2, matern5_2) | 1.8e-9 … 2.5e-8 | 5 / 0 (× 0.60 … × 0.72) |

- The residual separates the two cases of #496: the false alarms of Kriging / Warp have an
  exact residual <= 1.25e-6 (all n up to 1000), the MLPKriging fits the test protects >= 2.5e-4
  (branin4, matern5_2: final model of n 100 set 0; the others >= 5.6e-3). With 1e-5 the 20 + 14
  false alarms keep the exact model and every protected MLPKriging fit falls back: no fit is
  worse in RMSE, NLPD better on the fits that changed (Kriging n 1000: −0.6 to −0.9).
- Margins: a factor 8 above the largest false-alarm residual; on the other side MLPKriging gauss
  branin / sin_2 sit at 2e-6 … 8e-6 (kept exact, no change of outcome) and one fit at 3.5e-5
  (fallback). Any tolerance in [1e-5, 2e-4] gives the same decisions on this campaign but for
  that fit (not measured above 1e-5).
- MLPKriging on d >= 4 (sin4, hartmann6, sinhalf8, n 500): residual ~1 with and without the
  fallback: the 2-feature MLP maps distinct inputs to near points and the GP does not
  interpolate at all; the fallback reproduces the current model there.
- Calibration is not covered: WarpKriging kuma gauss branin4 (n 200 set 2, n 500 set 1)
  keeps the exact model (residual 1.6e-8, 3.1e-8), RMSE unchanged, but NLPD 354 → 2261 and
  −4.78 → 6.06, coverage 0.888 → 0.624 and 0.956 → 0.908: the retry nugget of the current
  behaviour widened an overconfident gauss variance (#425). Same direction, smaller, Kriging
  gauss branin4 n 200 set 2 (coverage 0.942 → 0.854, NLPD better). The floor on the predicted
  variance (#428, 4 eps sigma², in the measured code) is a rounding floor, orders of magnitude
  below these variances: it does not cover this case. The cause is the overconfidence of gauss
  (#425), which the retry nugget happened to hide.
- Cost: one O(n²) product per committed model; a second factorization only on a fallback
  (MLPKriging d >= 4: every committed model).
- Caveats: the inner fits of MLPKriging (80 % of the points) also go through the check, and the
  `res_last` column of `rcond_study` is the last check, not always the final model; `update`
  (block Cholesky) and NestedKriging keep the rcond test; Kriging n 1000 with a noise model is
  that of mode 4 (= mode 2), measured in the previous section.


## Open items

- Done (#496): the rcond test of the Cholesky retry (`rcond(L)^2 < 1e-18`) broke the continuity the jitter
  gives (matern5_2, n 1000) and the exactness of the committed model (matern5_2, n >= 500):
  measured above: neither the test off, nor a test bounded by the diagonal, nor "no test on the
  noise-free committed model" dominates (MLPKriging needs the protection). Replaced (#496) by
  the residual check of the committed model, which separates the two cases on the measured
  campaign without a loss in RMSE; it does not protect the calibration of gauss (#425).
- The `N` floor of the WarpKriging / MLPKriging search: removal measured above, no gain or loss
  but MLPKriging moving both ways; kept, to be decided (#465).
- Calibration: gauss predictive sd is overconfident (sd / RMSE 0.25–0.43) with or without jitter;
  matern5_2 ≈ 1 (#425).
- A jitter growing with n (#426): measured, no gain over the constant (above); the large-n failures
  are long-range local optima of the single start, not plateaus; a multistart (`"BFGS2"` at the
  cost of the former long-range restart, the default `"BFGS4"`) fixes most of them; many inactive
  inputs still need a larger multistart (#418, #466).
- A fixed floor for the `simulate` conditional covariance instead of the retry (inconsistency 2,
  #427).
- A floor on the predicted variance, then an exact committed WarpKriging model (#428).
- Single-start robustness at large n (#418); bindings consistency checks (#419).
- Done: getters `chol_jitter()` / `model_chol_jitter()` of `Kriging`, `WarpKriging`,
  `MLPKriging` in the four bindings, kept by `save` / `load` (#424).

# Jitter of each class and method

State after the jitter rule of #465 and the rcond rule of #496 (2026-11).

Rule: the search and the objective accessors use the search diagonal 1 + `J`; the committed
model is exact; an approximate method keeps the diagonal of its objective. Measurements and the
candidates rejected: [One rule for every class](#one-rule-for-every-class-465) below.

## The three mechanisms

| name | value | where it is set | nature |
|---|---|---|---|
| search jitter `J` | `kernel_chol_jitter(kernel)`: gauss 1e-9, matern5_2 1e-10, others 0; `set_chol_jitter(x)`. WarpKriging / MLPKriging: at least `N` (below) | `Kriging::m_chol_jitter`, `WarpKriging::m_chol_jitter`, saved in the JSON | fixed, the same at every theta |
| `num_nugget` `N` | 1e-10 (`set_num_nugget`) | `LinearAlgebra::num_nugget` | fixed constant |
| retry | `N`·10^k, k = 0..10, added by `safe_chol_lower` when the Cholesky fails or rcond < 1e-18; the rcond test is skipped when the diagonal bounds rcond (search jitter, nugget, noise) and on the noise-free committed model, checked by its interpolation residual instead (#496) | `LinearAlgebra::safe_chol_lower_retry`, `KrigingImpl::populate_committed` | stepwise: depends on whether a Cholesky fails, so on rounding (the discontinuity the search jitter removes) |

Everything below adds the retry on top when the Cholesky still fails, except where `arma::chol` is
called directly (noted "no retry").

## Kriging, noise-free (`noise = none`)

| method | factorization | diagonal |
|---|---|---|
| fit, `LL` / `LOO` / `LMP` objective (exact method) | `populate_Model` | 1 + `J` |
| `logLikelihood()`, `logLikelihoodFun`, `leaveOneOut()`, `leaveOneOutFun/Vec`, `logMargPost(Fun)` | `make_Model` (objective) | 1 + `J` |
| committed model `m_T` (after BFGS, `optim = "none"`, warm restart) | `commit_model_chol_jitter` / `make_committed_Model` | 1 (exact, no rcond test); factorized again with the rcond test if its interpolation residual > 1e-5 sd(y) (#496) |
| `predict` (mean, stdev, cov, deriv) | `m_T` | 1 (exact): interpolates the data |
| `simulate` | `m_T`, then `safe_chol_lower` of the conditional covariance at `X_n` | 1 (exact); conditional covariance: 0 + retry |
| `update(refit = false)` | `update_cholCov` extends `m_T` | 1 (exact) |
| `update(refit = true)` (warm restart) | search on 1 + `J`, then commit | 1 + `J`, then 1 |
| `update_simulate` | `R_uu` exact, eigen-decomposition clamped at 0 | 1 (exact), consistent with `update` |
| `save` / `load` | `chol_jitter` (`J`) written when > 0; `m_T` saved as is | absent → 0 |

## Kriging, `method = "vecchia(m)"` / `"nystrom(k)"` (noise-free)

| method | diagonal |
|---|---|
| Vecchia LL (fit, `logLikelihood`), `predictVecchia`, `simulateVecchia` | neighbour blocks 1 + `J` + `N` |
| Vecchia `LOO` / `LMP` objectives (`build_vecchia_precision`) | neighbour blocks 1 + `J` + `N` |
| `update` (Vecchia, Nystrom) | the model's objective again (warm restart if `refit`), then the light commit (`commit_approx`): as the rows above |
| Nystrom LL, `predictNystrom`, `simulate` (Nystrom) | landmark block + `N` (no retry); residual `D0 + J`, `D0` floored at `N` |
| Nystrom `LOO` / `LMP` objectives (`build_nystrom_precision`) | landmark block + `N` (no retry); residual `D0 + J`, `D0` floored at `N` |
| `simulate` (Nystrom) conditional covariance | eigenvalues floored at max(`N`, sqrt(eps)·max eigenvalue), then `safe_chol_lower` |

The approximate methods keep the search diagonal in their committed state (it comes from the objective):
they do not interpolate exactly, which is in their nature anyway.

## Kriging with a noise model (`nugget`, `noise = vector`)

`J` = 0. The diagonal is that of the model: `alpha`·R + (1 - `alpha`)·I (nugget) or R + diag(noise / sigma2),
for the objective, the committed model, `predict`, `simulate`, `update` and `update_simulate` alike.

## WarpKriging, MLPKriging

`MLPKriging` is a facade over `WarpKriging(mlp_joint)`: same rules. Two values, as Kriging:
`m_chol_jitter` (search: `J` if > 0, else `N`, with or without observation noise) and
`m_model_chol_jitter` (committed model: 0, exact, since #428); `m_cache_jitter` is the one of the
current cache (the search's while optimizing). Observation noise adds to either.

| method | diagonal |
|---|---|
| fit / `update(refit = true)` objective, every start (the parallel clones too), `logLikelihoodFun` | 1 + `m_chol_jitter` |
| `logLikelihood()` | the objective at the committed parameters, `logLikelihoodFun(theta())` (sigma2 profiled, with noise too): kept from the search (`objective_ll` in the JSON), re-evaluated after `update(refit = false)` and for a file without it (#465; it was the committed exact model's LL there before) |
| committed model (`commit_model_chol_jitter`), `predict`, `simulate`, `update(refit = false)` | 1 (exact; noise-free: residual check as Kriging, #496); the predicted variance is floored (`predict_impl`) |
| `update_simulate` | `R_uu` exact (1, or 1 + noise / sigma2) |
| `simulate` conditional covariance | 0 + retry (`simulate_impl`, as Kriging) |
| `load` of a file without `model_chol_jitter` | `m_chol_jitter` (one jitter for both, as saved) |

The `N` floor of the search (kernels with `J` = 0, and with observation noise, where Kriging adds
nothing) is the one class difference left: Embedding / Ordinal / collapsing warps make rows of Phi
coincide, R singular at every theta. It makes `logLikelihood()` of a WarpKriging with `"none"`
warps differ from Kriging's at the same theta (measured below: up to 0.09 at n 100, matern3_2).

## NestedKriging

| step | diagonal |
|---|---|
| fit of the common prior | `Kriging` (or `WarpKriging` when warped) on the data: rules above |
| submodels (`optim = "none"`) | their committed model: 1 (exact), Kriging and WarpKriging; their `logLikelihood()` follows their class |
| `precompute_nk` group factors | the submodel's committed diagonal (`safe_chol_lower`, with the rcond test: not the submodel's exact factor, #496) |
| `predict`, PoE family (PoE, gPoE, BCM, rBCM) | each submodel's `predict` |
| `predict`, NK aggregation | group factors as above; aggregation matrix `K_M` + 1e-10 (`NestedKriging::jitter`, a constant, not `N`; `solve`, `pinv` fallback, no retry) |

No `simulate` / `update`, no `logLikelihood()` of the aggregate (the submodels' follow the rule).

## Inconsistencies left

1. **WarpKriging / MLPKriging** search with at least `N` (kernels with `J` = 0, observation
   noise), Kriging with `J` only (see above). Their committed model is exact since #428 and their
   `logLikelihood()` is the objective since #465, as Kriging's.
2. **`simulate` conditional covariance** (Kriging and WarpKriging, exact method) still relies on the
   stepwise retry: at points close to the design (or close to each other) the covariance is singular
   and the added nugget, `N`·10^k, could depend on which Cholesky fails, so on rounding. Measured
   (2026-10-22, `bench/thread-budget/sim_retry_probe.cpp`, 5 configurations x 10 data sets, budgets
   10 / 100 / 200 %, 50 simulations at 200 random points, optionally + design points / a 1e-7
   cluster): the retry fires in nearly every gauss case (the conditional covariance of 200 smooth
   points is numerically singular) and in matern5_2 only with design points or clusters, always
   at the first level (`N`), never at a different level across budgets; simulations differ by at
   most 4e-11 relative across budgets. In practice the retry acts as a fixed `N` here. A fixed floor
   (as `simulateNystrom`'s eigenvalue floor) would remove the residual risk: rcond values of 2e-18,
   next to the 1e-18 threshold of the rcond check, were seen (gauss n = 10). Not changed.
3. **NestedKriging NK aggregation** adds the constant 1e-10 to `K_M` regardless of the kernel (no `J`,
   not `N`: `set_num_nugget` does not change it; no retry, `pinv` fallback): fine for stability,
   noted for completeness.
