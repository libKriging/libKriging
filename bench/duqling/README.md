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
run (libKriging threads per process: `DUQ_THREADS_PERCENT`, passed to
`parallel_set_num_threads_percent`).

`analyze.R` keeps the paper's results on the same scenarios only, ranks every
method present per scenario, and writes `summary.md`, TSV tables, rank plots
and heatmaps. With both `libkriging` and `libkriging_lmp` in the results
directory each shifts the other's ranks: to rank one variant alone, give
`analyze.R` a directory holding only its files (symbolic links will do).

## Results

**[RESULTS.md](RESULTS.md)**: the results presented as in the paper (CRPS rank
tables of the 33 methods, rank plots and per-function heatmaps for each `n_train` and
NSR), generated from `results/` and `results-rc2/` by `results_page.R`.

`results/` holds the raw `run_sim_study()` output of libKriging after #518,
#520 and #522 (master, 2026-12-06, the fitting code of 2.0.0-rc3): `libkriging` at
`n_train` = 500 and 1000
and `libkriging_lmp` at 500, 60 functions × 2 NSR × 10 replications each, no
fit failure. `results-rc2/` holds the same runs with 2.0.0-rc2, before these
fixes; the intermediate run after #518 and #520 only is in the git history of
this directory. CRPS mean rank among the 33 methods (32 of the paper +
`libkriging`), from `analyze.R` on a directory holding only the `libkriging`
files of each version:

| n_train | NSR | rgasp | libkriging 2.0.0-rc2 | libkriging (#518, #520) | libkriging (#518, #520, #522) | next |
|---|---|---|---|---|---|---|
| 500 | 0 | 4.67 | 5.79 (2nd) | 4.24 (1st) | **4.11** (1st) | hetgp 7.71 |
| 500 | 0.1 | 4.45 | 5.60 (2nd) | 4.41 (1st) | **4.35** (1st) | gp 7.01 |
| 1000 | 0 | 4.59 | 5.38 (2nd) | 3.86 (1st) | **3.68** (1st) | hetgp 7.83 |
| 1000 | 0.1 | 4.11 | 5.27 (2nd) | 3.83 (1st) | **3.82** (1st) | gp 7.19 |

The rgasp column is from the run with the latest results. Each method's rank
moves a little with the other methods' results: with 2.0.0-rc2, rgasp ranked
4.36, 4.27, 4.23 and 3.92.

Scenario by scenario, libKriging's CRPS is lower than rgasp's in 59 % of the
2400 scenarios (63 % at NSR = 0; 56 % after #518 and #520, 33 % with
2.0.0-rc2). There are 240 function × `n_train` × NSR cells. In 10 of them (20
after #518 and #520, 34 with 2.0.0-rc2), libKriging's median CRPS is more than
twice rgasp's. The largest gains are at NSR = 0:

| function | CRPS ratio to rgasp, 2.0.0-rc2 → now (n = 500 / 1000) |
|---|---|
| `linear21_s1` | 223 → 0.09 / 694 → 0.41 |
| `linear21` | 286 → 1.01 / 137 → 0.75 |
| `friedman20` | 11.9 → 0.40 / 15.7 → 0.22 |
| `welch20` | 11.2 → 0.31 / 15.3 → 0.22 |
| `moon31` | 33.4 → 1.01 / 27.0 → 0.99 |
| `oo15` | 4.3 → 1.11 / 6.3 → 1.22 |

#522 alone (against the run after #518 and #520) gains up to 8.5× on a cell
(`linear21`, n = 1000), about 3× on `oo15`, `quad4`, `dms_simple`,
`detpep_curve`, `lim_polynomial`. Three cells are more than 1.2× worse:
`forrester1` n = 500 (CRPS ratio to rgasp 1.42 → 2.83), `grlee1` n = 1000
(1.07 → 1.65), both d = 1 and noise-free (the lower bound on the nugget share,
"Fixes and remaining gap" below), and `multivalley` n = 1000, NSR = 0.1
(0.80 → 1.08). The total CPU time of the `libkriging` runs moved by −4 %.

Ranked alone, `libkriging_lmp` is first at `n_train = 500`: 4.29 against
rgasp's 4.48 at NSR = 0, 3.81 against 4.54 at NSR = 0.1. Paired scenario by
scenario, the CRPS ratio LMP/LL has median 1.002 (NSR = 0) and 1.000
(NSR = 0.1), within ±5 % on 59 of the 60 functions. The exception is
`onehundred` (1.16, LL better). LMP's former lead on `moon31` and `onehundred`
came from the plateau (cause 1 below). LMP fits take 1.36× the LL fit time
(median).

### Caveats

- The three fixes come from the analysis of this benchmark: they were designed
  and checked on its `n_train = 500`, replication 1 data sets. The new results
  are therefore not an independent test of them. The other 9 replications and
  `n_train = 1000` were not looked at while making the fixes.
- Times in the `.rds` files are not comparable with the paper's (authors'
  hardware), nor between the two versions' runs. The 2.0.0-rc2 runs used two
  machines (4 cores, then 20 cores with 5 concurrent processes of 4 threads).
  The new runs used 10 concurrent processes of 2 threads on the 20-core
  machine. Same-machine timing against `rgasp` is in `timing-rgasp.md`: rgasp's
  fit time over libKriging's is about 12 at n = 500 and 26 at n = 1000 on 4
  threads (6.2 and 13 on 1 thread). With 2.0.0-rc2 it was 14 and 21, measured
  in a container. #518 and #520 make the fits they change slower
  (`onehundred` 6 s → 37 s); those fits are much more accurate. That timing
  was measured after #518 and #520 and not repeated after #522, which moved
  the total CPU time of the benchmark runs by −4 %.
- Reproducibility across the two machines: `piston` identical, `ishigami`
  within 0.3 % (RMSE / CRPS).
- duqling 2.1.0 is assumed to be the version that produced the paper's
  results; the `baseline` check supports it for the data generation, not for
  every metric implementation.

## Gap to rgasp at NSR = 0 (analysis of 2.0.0-rc2)

With 2.0.0-rc2, libKriging trailed `rgasp` mostly on noise-free, high-dimensional functions.
Diagnostics (n = 500, NSR = 0, replication 1, the benchmark's data sets; rgasp
fits cached in `diagnostics/cache/`, git-ignored):

- `diagnostics/rgasp_optimum.R`: libKriging's log-likelihood and
  log-marginal-posterior at its optimum and at rgasp's (mapped as
  theta = 1 / beta, alpha = 1 / (1 + eta)), rgasp's hyperparameters plugged into
  libKriging, and a refit started from rgasp's optimum;
- `diagnostics/bound_maxit.R`: theta upper bound × BFGS iteration cap grid;
- `diagnostics/plateau.R`: the start-point plateau below;
- `diagnostics/thetaub.R`: theta at the bound (`optim_set_theta_upper_factor`).

With 2.0.0-rc2, four distinct causes were found after looking at the results.
All four are fixed in libKriging: #518 (issue #517) for cause 1, #520
(issue #519) for cause 2, and cause 3 for the fits concerned, #522 (issue #521)
for cause 4. These are new library defaults, not settings tuned for the
benchmark. The rest of this section describes the 2.0.0-rc2 behaviour; "Fixes
and remaining gap" below gives the state after the fixes.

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
2. **Theta upper bound** (`optim_set_theta_upper_factor`, default 10; `friedman20`,
   `welch20`, `linear21*`, `wingweight`): inactive or linear inputs want very
   large ranges and the log-likelihood keeps increasing with them. On
   `friedman20` libKriging's own log-likelihood is 1042 at rgasp's optimum
   (ranges up to 197) and 34 at its bounded optimum (15 of 20 ranges at the
   bound); bound 10000 and 100 iterations: 1555, FVU 9e-8 (rgasp 1.6e-6).
3. **BFGS iteration cap** (`optim_set_max_iteration`, default 20): with a wide
   bound, 20 iterations stop short (`friedman20`, bound 1000: log-likelihood
   937 at 20 iterations, 1199 at 100). About 2× the fit time.
4. **The nugget share** (`oo15`, and the smooth functions in d ≤ 4): the
   log-likelihood optimum next to rgasp's point (BFGS from rgasp's theta,
   converged) predicts 6× worse than rgasp's point (FVU 1.8e-4 vs 3.1e-5).
   This was first put down to the objective (rgasp maximizes a marginal
   posterior with the jointly robust prior), but it is not (#521):
   libKriging's `logMargPostFun` equals rgasp's log posterior at the same
   (theta, nugget) to 0.00 whenever nugget / sigma2 ≥ 1e-12, and rgasp's
   optimum is also better for libKriging's own LMP; `objective = "LMP"` only
   moved `oo15` from 3.5× to 2.4× rgasp's CRPS. rgasp's optimum sits at large
   ranges (60–137) with nugget / sigma2 ≈ 1e-14, where R is near singular.
   libKriging optimized the nugget share 1 − alpha on −log(1 + 1e-3 − alpha),
   linear below 1e-3, and BFGS stopped on alpha = 1 with ranges around 30.

The noise-free fit of `friedman20` being much worse than the nugget fit
(nugget estimated at 0) is causes 1 and 3 for the single-start noise-free fit
(log-likelihood −1031 at its theta, 34 at the nugget fit's theta). At a
near-singular R the noise-free and the nugget (alpha = 1) log-likelihoods
differ slightly at the same theta (1335.00 vs 1339.86, `friedman20`, bound
1000), probably the Cholesky jitter.

### Fixes and remaining gap

- **Cause 1, fixed by #518.** A random start whose mean nearest-neighbour
  correlation is below 1e-3 is moved along log(theta) towards the upper bound
  (`Optim::set_flat_start_correlation`).
- **Causes 2 and 3, fixed by #520 for the fits concerned.** When a BFGS run
  ends with ranges at their upper bound, their bound is multiplied by 10 and
  BFGS continues with a new iteration budget, up to 1000 × the input range
  (`Optim::set_theta_upper_limit_factor`).
- **Neither fix changes a fit it does not apply to.** The default bound and
  the default iteration cap are unchanged. A wider bound for every fit was
  tried and rejected: it changes the draw of the random starts, and 6 to 13
  fits that never reached the bound got more than 2× worse (#519).
- **Cause 4, fixed by #522.** The nugget share is optimized on
  −log(1 − alpha), bounded below by 3 n eps (3.3e-13 at n = 500). The bound
  stays clear of the rcond test of the Cholesky: below a share of about
  1e-18 √n n it adds a 1e-10 numerical nugget, and the log-likelihood drops by
  hundreds of units at a point that depends on the rounding. Starting points
  keep a share of at least 1e-3.

The remaining cells where libKriging's median CRPS is more than 1.5× rgasp's
are all noise-free smooth functions in d ≤ 4: `forrester1` (2.8 / 4.9 at
n = 500 / 1000), `dms_simple` (3.4 / 3.6), `lim_polynomial` (3.0 / 3.2),
`detpep_curve` (2.1 / 2.4), `dms_additive` (2.2 / 2.3), `banana`, `dms_radial`,
`quad4`, `grlee1` (1.5 to 2). Their FVU is 1e-12 to 1e-13 where rgasp
reaches 1e-13 to 1e-14 (both cover 100 %). The nugget fits end on the share
bound 3 n eps, where rgasp's nugget is about 1e-14. With a bound of 1e-15
these fits matched rgasp, but ended on the rcond cliff and were not
reproducible across platforms (#522). Going further needs a different rule for
the rcond test or the 1e-10 jitter of noise-free fits (#415); with both off, a
noise-free libKriging fit beats rgasp on `oo15` (FVU 2.4e-5 vs 3.5e-5).

## Files

| file | content |
|---|---|
| `emulator.R` | libKriging fit / predict functions for `run_sim_study()` |
| `run.R`, `analyze.R` | benchmark run, report |
| `timing_rgasp.R`, `timing-rgasp.md`, `timing-v2/`, `timing/`, `tools/timing_table.R` | same-machine fit time, rgasp vs libKriging (after #518 / #520, and 2.0.0-rc2) |
| `results/` | raw results (`run_sim_study()` output, one `.rds` per method, function, `n_train`), after #518 / #520 / #522 |
| `results-rc2/` | the same with 2.0.0-rc2 |
| `RESULTS.md`, `results-page/`, `results_page.R` | the results page (tables, rank plots, heatmaps, TSV) and the script that generates it |
| `diagnostics/` | data check and gap analysis scripts |
| `setup.sh`, `tools/tictoc-shim/` | environment |
