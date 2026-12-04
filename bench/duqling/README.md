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
  deterministic `baseline` method: RMSE and CRPS identical to the stored values.
- Metrics: RMSE, FVU, interval coverage / width / score, CRPS (computed by
  duqling from 1000 predictive draws per test point), time.

## Emulator (`emulator.R`)

`Kriging(y, X, kernel = "matern5_2", regmodel = "constant", normalize = TRUE,
optim = "BFGS4", objective = "LL", noise = "nugget")`, then 1000 Gaussian draws
from `predict()`'s mean and standard deviation.

The configuration mirrors the paper's `gp` (hetGP `mleHomGP`) and `rgasp`
(RobustGaSP, `nugget.est = TRUE`): the nugget is estimated in every scenario,
since the emulator is not told the noise level, and the predictive
distribution is that of a noisy observation (process + nugget variance, which is
what `predict()` returns with `noise = "nugget"`). It was fixed before looking at
any result; no tuning on the benchmark.

## Running

Requires R, `lhs`, `ggplot2`, `duqling` and rlibkriging (built from this
repository: `tools/r-linux-macos/build.sh`, or the CRAN package).

```bash
Rscript bench/duqling/run.R results 500,1000 libkriging matern5_2
Rscript bench/duqling/analyze.R results report
```

`run.R` writes one `.rds` per (function, n_train) and skips the existing ones,
so an interrupted run resumes where it stopped. `analyze.R` keeps the paper's
results on the same scenarios only, ranks all methods per scenario, and writes
`report/summary.md`, TSV tables, rank plots and heatmaps.

## Caveats

- Times are not comparable: the paper's methods were timed on the authors'
  hardware, libKriging on the machine running `run.R`.
- duqling 2.1.0 is assumed to be the version that produced the paper's results;
  the `baseline` check supports it for the data generation, not for every
  metric implementation.

## Results so far

`results/` holds the raw `run_sim_study()` output (one `.rds` per function and
`n_train`). `n_train = 500` is complete (60 functions × 2 NSR × 10
replications, no fit failure): see `summary-n500.md` and the rank plots
`rankplot-CRPS-n500-NSR*.png`. On CRPS mean rank among the 33 methods,
libKriging is second to `rgasp` (RobustGaSP) at both noise levels, ahead of
`hetgp`, `svecgp` and the paper's `gp` (hetGP homGP). `n_train = 1000` is
partial (7 of 60 functions); rerun `run.R` to complete it, then `analyze.R`.

### LL vs. LMP (`objective = "LMP"`, method `libkriging_lmp`)

Run on 51 of the 60 functions at `n_train = 500` (the 9 highest-dimensional
ones, d ≥ 20, not done): `summary-n500-LL-vs-LMP.md`, where both variants are
ranked with the 32 paper methods on these 51 functions. Paired, scenario by
scenario, the CRPS ratio LMP/LL has median 1.002 (NSR = 0) and 1.000
(NSR = 0.1), and stays within ±5 % on every function. LMP fits are about
2.5× slower. LMP does not close the NSR = 0 gap to `rgasp`.
