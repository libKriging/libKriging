# libKriging in the Rumsey et al. (2025) emulator benchmark

Runs rlibkriging through the protocol of

> Rumsey, K. N., Gibson, G. C., Francom, D., & Morris, R. (2025). *All emulators
> are wrong, many are useful, and some are more useful than others: A
> reproducible comparison of computer model surrogates.* arXiv:2512.09060.

and compares it with the 32 emulators whose results ship with the paper's R
package [`duqling`](https://github.com/knrumsey/duqling) (`sim_study_testfuncs`).

## Protocol (taken from duqling 2.1.0, not re-derived)

- 60 test functions: `duqling::get_paper_funcs()`, inputs on `[0,1]^d`, d = 1 … 100.
- Training design: maximin LHS, `n_train` ∈ {500, 1000} (5000 in the paper
  only for the faster methods; not run here).
- Noise: `NSR` ∈ {0, 0.1}; 10 replications; `n_test = 1000` (default).
- Seeds: `duqling::run_sim_study()` derives one seed per scenario (base seed 42),
  so the training/test sets are those of the paper. Checked by re-running the
  deterministic `baseline` method (`diagnostics/check_baseline.R`): RMSE and
  CRPS identical to the stored values.
- Metrics: RMSE, FVU, interval coverage / width / score, CRPS (computed by
  duqling from 1000 predictive draws per test point), time.

## Emulator (`emulator.R`)

`Kriging(y, X, kernel = "matern5_2", regmodel = "constant", normalize = TRUE,
optim = "BFGS4", objective = "LL", noise = "nugget")`, then 1000 Gaussian draws
from `predict()`'s mean and standard deviation. Method name `libkriging`;
`libkriging_lmp` is the same with `objective = "LMP"`.

The configuration mirrors the paper's `gp` (hetGP `mleHomGP`) and `rgasp`
(RobustGaSP, `nugget.est = TRUE`), which both always estimate a nugget: the
nugget is estimated in every scenario, since the emulator is not told the noise
level, and the predictive distribution is that of a noisy observation (process +
nugget variance, which is what `predict()` returns with `noise = "nugget"`). It
was fixed before looking at any result; all libKriging settings are the
defaults (no tuning on the benchmark).

## Running

```bash
# from the repository root (Ubuntu 24.04 or close; network: github.com, apt)
bash bench/duqling/setup.sh
export R_LIBS=$PWD/bench/duqling/.Rlib:$PWD/bindings/R/Rlibs

Rscript bench/duqling/run.R bench/duqling/results 500,1000                       # LL
Rscript bench/duqling/run.R bench/duqling/results 500 libkriging_lmp matern5_2 LMP
Rscript bench/duqling/analyze.R bench/duqling/results bench/duqling/report
```

`setup.sh` installs, into `bench/duqling/.Rlib`, duqling and RobustGaSP 0.6.8
at pinned commits (from GitHub), `tictoc` (or the minimal `tools/tictoc-shim`
when CRAN is unreachable), and builds rlibkriging from this checkout into
`bindings/R/Rlibs`. With CRAN access, `install.packages(c("lhs", "tictoc",
"RobustGaSP"))` and `remotes::install_github("knrumsey/duqling@<commit>")` do
the same.

`run.R` writes one `.rds` per (method, function, `n_train`) and skips the
existing ones, so an interrupted run resumes. `DUQ_FNAMES=f1,f2` restricts the
functions and `DUQ_SHARD=i/k` keeps every k-th one, so that k processes share a
run (libKriging threads per process: `LK_NUM_THREADS_PERCENT`).

`analyze.R` keeps the paper's results on the same scenarios only, ranks every
method present per scenario, and writes `summary.md`, TSV tables, rank plots
and heatmaps. With both `libkriging` and `libkriging_lmp` in the results
directory each shifts the other's ranks: to rank one variant alone, give
`analyze.R` a directory holding only its files (symbolic links will do).

## Results

`results/` holds the raw `run_sim_study()` output: `libkriging` at
`n_train` = 500 and 1000 and `libkriging_lmp` at 500, 60 functions × 2 NSR ×
10 replications each, no fit failure. CRPS mean rank among the 33 methods
(32 of the paper + libKriging), from `analyze.R`:

| n_train | NSR | rgasp | libkriging | next |
|---|---|---|---|---|
| 500 | 0 | 4.36 | **5.79** (2nd) | hetgp 7.66 |
| 500 | 0.1 | 4.27 | **5.60** (2nd) | gp 6.99 |
| 1000 | 0 | 4.23 | **5.38** (2nd) | hetgp 7.78 |
| 1000 | 0.1 | 3.92 | **5.27** (2nd) | gp 7.15 |

Ranked alone, `libkriging_lmp` is also second to `rgasp` at `n_train = 500`.
Paired scenario by scenario, the CRPS ratio LMP/LL has median 1.002 (NSR = 0)
and 1.000 (NSR = 0.1), within ±5 % on 51 of the 60 functions; LMP is much
better on `moon31` (0.04) and `onehundred` (0.20), see cause 1 below. LMP fits
are about 2.3× slower.

### Caveats

- Times in the `.rds` files are not comparable with the paper's (authors'
  hardware) nor with each other: the runs used two machines (4 cores, then 20
  cores with 5 concurrent processes of 4 threads). Same-machine timing against
  `rgasp`: `timing-rgasp.md` (rgasp/libKriging fit time ≈ 14 at n = 500, 21 at
  n = 1000, on 4 threads; 5.6 and 8.5 on 1 thread).
- Reproducibility across the two machines: `piston` identical, `ishigami`
  within 0.3 % (RMSE / CRPS).
- duqling 2.1.0 is assumed to be the version that produced the paper's
  results; the `baseline` check supports it for the data generation, not for
  every metric implementation.

## Gap to rgasp at NSR = 0 in high dimension

libKriging trails `rgasp` mostly on noise-free, high-dimensional functions.
Diagnostics (n = 500, NSR = 0, replication 1, the benchmark's data sets; rgasp
fits cached in `diagnostics/cache/`, git-ignored):

- `diagnostics/rgasp_optimum.R`: libKriging's log-likelihood and
  log-marginal-posterior at its optimum and at rgasp's (mapped as
  theta = 1 / beta, alpha = 1 / (1 + eta)), rgasp's hyperparameters plugged into
  libKriging, and a refit started from rgasp's optimum;
- `diagnostics/bound_maxit.R`: theta upper bound × BFGS iteration cap grid;
- `diagnostics/plateau.R`: the start-point plateau below;
- `diagnostics/thetaub.R`: theta at the bound (`LK_THETA_UPPER_FACTOR`).

Four distinct causes were found, after looking at the results: a benchmark
variant changing a setting because of them is a tuned variant, to be reported
apart; a libKriging fix is a new libKriging version.

1. **R ≈ I plateau of the multistart** (`onehundred` d = 100, `moon31` 31,
   `Gfunction40` 40). BFGS4's starts are drawn log-uniformly in
   [0.02, 10] × maxdX per dimension; with the product kernel in d ≥ 30 at least
   one short range cancels every correlation, R ≈ I and the log-likelihood is
   exactly constant (same value for any theta and nugget share: −1626.339 on
   `onehundred`). Its gradient is zero and every start, the noise-free seed fit
   included, stops where it began: the fit is the constant-mean predictor
   (FVU 0.8 to 1). Three isotropic starts (theta = 1, 3, 10 in every
   dimension), all else default, fix it: `moon31` FVU 0.988 → 0.0057 (rgasp
   0.0056), `onehundred` 0.81 → 0.015 (rgasp 0.20), `Gfunction40` 0.46 → 0.32
   (rgasp 0.34), likewise at NSR = 0.1.
2. **Theta upper bound** (`LK_THETA_UPPER_FACTOR = 10`; `friedman20`,
   `welch20`, `linear21*`, `wingweight`): inactive or linear inputs want very
   large ranges and the log-likelihood keeps increasing with them. On
   `friedman20` libKriging's own log-likelihood is 1042 at rgasp's optimum
   (ranges up to 197) and 34 at its bounded optimum (15 of 20 ranges at the
   bound); bound 10000 and 100 iterations: 1555, FVU 9e-8 (rgasp 1.6e-6).
3. **BFGS iteration cap** (`optim_set_max_iteration`, default 20): with a wide
   bound, 20 iterations stop short (`friedman20`, bound 1000: log-likelihood
   937 at 20 iterations, 1199 at 100). About 2× the fit time.
4. **The objective** (`oo15`): the log-likelihood optimum next to rgasp's point
   (BFGS from rgasp's theta, converged) predicts 6× worse than rgasp's point
   (FVU 1.8e-4 vs 3.1e-5). rgasp maximizes a marginal posterior (jointly
   robust prior by default), not the likelihood.

The noise-free fit of `friedman20` being much worse than the nugget fit
(nugget estimated at 0) is causes 1 and 3 for the single-start noise-free fit
(log-likelihood −1031 at its theta, 34 at the nugget fit's theta). At a
near-singular R the noise-free and the nugget (alpha = 1) log-likelihoods
differ slightly at the same theta (1335.00 vs 1339.86, `friedman20`, bound
1000), probably the Cholesky jitter.

## Files

| file | content |
|---|---|
| `emulator.R` | libKriging fit / predict functions for `run_sim_study()` |
| `run.R`, `analyze.R` | benchmark run, report |
| `timing_rgasp.R`, `timing-rgasp.md`, `timing/` | same-machine fit time, rgasp vs libKriging |
| `results/` | raw results (`run_sim_study()` output, one `.rds` per method, function, `n_train`) |
| `diagnostics/` | data check and gap analysis scripts |
| `setup.sh`, `tools/tictoc-shim/` | environment |
