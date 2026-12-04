# Handoff: libKriging in the Rumsey et al. (2025) duqling benchmark

State of the work at the end of the first Claude Code session (2026-12-04),
branch `claude/youthful-darwin-ukxqfc`. Read `README.md` (protocol, emulator),
`summary-n500.md`, `summary-n500-LL-vs-LMP.md` and `timing-rgasp.md` (results)
first.

## Goal

Run rlibkriging through the benchmark of Rumsey, Gibson, Francom & Morris
(2025), arXiv:2512.09060, and compare with the 32 emulators whose results ship
with the R package `duqling` (`sim_study_testfuncs`).

## Facts established

- The protocol is `duqling::run_sim_study()` (duqling 2.1.0, commit pinned in
  `setup.sh`): `get_paper_funcs()` (60 functions), LHS, `n_train` 500 / 1000
  (5000 for fast methods only), `NSR` 0 / 0.1, 10 replications, `n_test = 1000`,
  seed 42. The paper text itself was not read (arxiv.org unreachable from the
  first session).
- The data sets are those of the paper: re-running the deterministic
  `baseline` method gives the stored RMSE / CRPS exactly.
- The paper's `gp` (hetGP `mleHomGP`) and `rgasp` (RobustGaSP,
  `nugget.est = TRUE`) always estimate a nugget; the libKriging emulator does
  the same (`noise = "nugget"`), fixed before any result.
- With `noise = "nugget"`, `predict()` returns the noisy-observation predictive
  law (sd includes the nugget), as the paper's `gp` does.
- `objective = "LMP"` works with `noise = "nugget"` on `Kriging` (the SKILL.md
  sentence "always fits with LL" is about `WarpKriging`).

## Results

| item | status |
|---|---|
| LL, n = 500 | complete (60 functions): CRPS mean rank 2nd of 33 behind `rgasp`, both NSR |
| LL, n = 1000 | partial: 7 of 60 functions (`results/*n1000.rds`) |
| LMP, n = 500 | 51 of 60 (missing: d ≥ 20 functions); paired CRPS ratio LMP/LL ≈ 1.00 |
| rgasp timing, same machine | 28 cases: rgasp/libKriging fit time ≈ 14 (n = 500) and 21 (n = 1000) on 4 threads, 5.6 and 8.5 on 1 thread |
| accuracy gap to rgasp, NSR = 0 | partly the range upper bound `LK_THETA_UPPER_FACTOR = 10` (theta stuck at the bound for inactive inputs); explains `friedman20`, `wingweight`, not `oo15`, `onehundred` |

## Next steps (in suggested order)

1. Complete LL n = 1000 (about 6 to 8 h on 4 cores; resumes):
   `Rscript bench/duqling/run.R bench/duqling/results 1000`
2. Complete LMP n = 500 (9 functions, about 30 min):
   `Rscript bench/duqling/run.R bench/duqling/results 500 libkriging_lmp matern5_2 LMP`
3. Report: `Rscript bench/duqling/analyze.R bench/duqling/results bench/duqling/report`
   (ranks every method present; with both `libkriging` and `libkriging_lmp`,
   each shifts the other's ranks: also run it on each variant alone).
4. Investigate the NSR = 0 high-d gap: `oo15` gets worse with a wider theta
   bound (local optimum?), `onehundred` unchanged (FVU 0.81 vs 0.21 for rgasp).
   Compare the fitted hyperparameters and log-likelihood of libKriging at
   rgasp's optimum. Oddity seen: on `friedman20`, the noise-free fit
   (`noise = NULL`) is much worse (FVU 5e-2, LL -1031) than the nugget fit
   whose nugget is estimated at 0 (FVU 2e-4, LL 34): not investigated.
5. Any benchmark variant with a changed `LK_THETA_UPPER_FACTOR` (or other
   setting chosen after seeing results) is a tuned variant: report it apart.
6. Optional: n = 5000 (paper: fast methods only), with `method = "vecchia"`
   or `NestedKriging`.

## Environment

`bash bench/duqling/setup.sh` rebuilds it on Ubuntu 24.04 (R from apt;
duqling, RobustGaSP pinned from GitHub because CRAN was unreachable; tictoc
replaced by `tools/tictoc-shim` when not installable; rlibkriging built from
this checkout). Then `export R_LIBS=bench/duqling/.Rlib:bindings/R/Rlibs`.
Reference BLAS; libKriging threads set with `LK_NUM_THREADS_PERCENT` or
`parallel_set_num_threads_percent()`.

Background jobs of the first session were capped at 2 h: long runs were cut;
`run.R` and `timing_rgasp.R` skip the cases already saved.
