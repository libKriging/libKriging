# libKriging 2.0 — release notes

**2.0.0** (2026-12-31) is the first major version since 1.0. It changes defaults, fitted results and APIs: read the breaking
changes below before upgrading from 1.2.2.

Its computing code is the one of the last release candidate, 2.0.0-rc7 (2026-12-29). What each candidate changed is in the
"Released versions" table of [CHANGELOG.md](../CHANGELOG.md).

The complete list of
changes is the `[2.0.0]` section of [CHANGELOG.md](../CHANGELOG.md); every breaking change has its
section in the migration guide, [docs/Migration-2.0.md](Migration-2.0.md) (§ below).

## Packages

| Package | Version | Where |
|---|---|---|
| C++ library | `libKriging.so.2.0.0` (SONAME `libKriging.so.2`), CMake package `2.0.0` | archives on the GitHub release `v2.0.0` |
| Python `pylibkriging` | `2.0.0` | `pip install pylibkriging` (PyPI); wheels and sdist also on the GitHub release |
| R `rlibkriging` | `2.0-0` | archives on the GitHub release |
| Octave / MATLAB `mLibKriging` | `2.0.0` (Octave: Linux, macOS, Windows; MATLAB: Linux x86-64 only) | archives on the GitHub release |
| Julia `JLibKriging` | `2.0.0` | `Pkg.add(url="https://github.com/libKriging/JLibKriging.jl", rev="v2.0.0")` (not in Julia's General registry) |

The macOS packages (Apple Silicon) work on macOS 11 and later.
Rebuild and reinstall anything built with a release candidate.

## Breaking changes

2.0 changes defaults, fitted results and APIs. The 28 items, numbered as the migration guide:

**Defaults and fitted results** — expect different numbers for the same call:

- §1 `Kriging` default optimizer `"BFGS4"` (was `"BFGS"`, #443). Back: `optim = "BFGS"`.
- §2 `MLPKriging` default `"BFGS4"` (1.2.2: `"BFGS+Adam"`, #489); only an approximate way back.
- §3 `WarpKriging` default `"BFGS"` (was `"BFGS+Adam"`, #382), and `"BFGS+Adam"` itself changed.
- §4 `MLPKriging` / `mlp_joint`: calibrated predictive variance, 5 folds (#407, #448, #489). Back:
  `calibration_folds = "0"`.
- §5–§8 jitter and Cholesky: search jitter of noise-free `gauss` / `matern5_2` fits (#415), one
  jitter rule for every class (#479), exact committed `WarpKriging` model and variance floor
  (#428), committed model checked by its interpolation residual (#498).
- §9–§10 restarts no longer cascade (#442) and other optimization-path changes, among them
  three found with the duqling benchmark: flat random starts moved (#517, back: `set_flat_start_correlation(0)`),
  ranges at the upper bound extended up to 1000 x the input range (#519, back:
  `set_theta_upper_limit_factor(0)`), nugget share 1 - alpha optimized on a log scale, bounded
  below by 3 n eps (#521, no way back). On the duqling benchmark they make noise-free fits up
  to 3 orders of magnitude more accurate in high dimension and on smooth functions; noisy fits
  barely move.
  Also, a start that L-BFGS-B stopped early on its relative reduction test is resumed
  (#534; `set_max_restart(0)` turns it off, with the restarts of §9).
- §11 `sigma2` / `nugget` exactly 0 when `y` lies in the span of the trend (#450).
- §12 thread budget, parallel multistart, budget 1 in forked children (#415, #446, #460).
- §28 `WarpKriging` `kumaraswamy` / `knots` / `boxcox` extended linearly beyond the
  training range instead of clamped onto the bound (#553): predictions, simulations and updates
  beyond the range change, nothing inside it.

**API** — code that may fail or change meaning:

- §13–§15 thread settings moved from `Optim` to `Parallel`, start delay 0 ms (#500); the `LK_*`
  environment variables are no longer read (#523): call the setters.
- §16 removed APIs (#499), §17 explicit `method = "exact" | "vecchia(m)" | "nystrom(k)"` (#375),
  §18 `normalize = true` accessors in the original scale (#379).
- §19–§22 Python 1-D outputs, `with_noise` takes variances, Python and C++ nugget `simulate`
  include the nugget, `logLikelihoodFun` without Hessian.
- §23 errors instead of silent results (incl. #292), §24 Python 3.10–3.14, §25 Octave / MATLAB
  `int32` results.
- §26 SONAME `libKriging.so.2` and CMake `SameMajorVersion`: rebuild everything that links
  libKriging; `find_package(libKriging 1.2)` does not accept 2.0.

### Removed with no released deprecation period

These were the documented 1.2.2 API and were deprecated only during the 2.0 cycle, so 1.2.x code
using them fails with 2.0 without having seen a warning:

- `objective = "LLVecchia(m)"` / `"LLNystrom(k)"` (use `objective = "LL"` with
  `method = "vecchia(m)"` / `"nystrom(k)"`) — §16;
- C++ `Kriging::set_vecchia_exact_commit` / `vecchia_exact_commit` — §16;
- R `simulate(..., with_nugget = )` (a silent alias of `with_noise` in 1.2.2) — §16;
- `Optim.set_thread_pool_size` / `get_thread_pool_size` and `set/get_thread_start_delay_ms`
  (C++, Python, Octave; R internal `optim_*`), now in `Parallel`, with a changed meaning of
  `pool_size <= 0` — §13.
- the `LK_*` environment variables (`LK_MAX_ITERATION`, `LK_REPARAMETRIZE`, ...), now ignored
  silently: call the setters — §15.

The Julia `get_*` / `is_normalize` aliases, also removed, did emit `Base.depwarn` in 1.2.2.

Saved models: files written by 1.2 load in 2.0 (see the guide); `saveRDS` objects of an older
rlibkriging do not.

## Main improvements

- **Convergence defaults**: multistart `"BFGS4"` for `Kriging` and `MLPKriging`, a single
  L-BFGS-B restart policy (T2), faster vectorized theta gradients (T1), measured on the T7
  statistical benchmark base (`docs/dev/rationalization/T7-benchmark-base.md`).
- **Accuracy on an external benchmark**: on the 60 functions of the emulator comparison of
  Rumsey et al. (2025) (`bench/duqling`, #516), `Kriging(noise = "nugget")` with default settings
  ranks first of 33 methods on CRPS at n = 500 and 1000, noise-free and noisy, ahead of
  RobustGaSP's `rgasp`. The three fixes behind it (#517, #519, #521) are general
  defaults, not settings tuned for the benchmark.
- **Numerical robustness**: one Cholesky-jitter rule for `Kriging`, `WarpKriging` / `MLPKriging`
  and `NestedKriging`, with `logLikelihood()` always the fit objective; the noise-free committed
  model is accepted only if its interpolation residual is small; `sigma2` / `nugget` exactly 0 on
  degenerate data. See `docs/dev/CholJitter.md`.
- **Reproducibility**: a `simulate(seed)` no longer changes the starting points of the fits run
  after it (#506, present since at least 0.9.3); on macOS, the same fit gives the same model from
  one call to the next (#510, triangular solves with few right-hand sides through BLAS `dtrsv`).
- **Threads and BLAS backends**: one thread budget (physical cores, cgroup quotas and affinity
  masks, Linux and Windows) shared by the multistart pool, the OpenMP loops and the BLAS;
  `Parallel` settings in every binding; per-thread control of MKL and of Accelerate (macOS 15+:
  multistart fits ×1.4–1.9 faster); OpenBLAS, MKL and Accelerate run in CI (`blas-backends.yml`);
  safe `fork()` with a budget of 1 in the child; the Python GIL released during fit / predict /
  simulate / update. See `docs/dev/parallel.md`.
- **Settings**: one table of the settings, the same setters in every binding, set by the setters
  only (`docs/Settings.md`).
- **Memory and thread checks in CI**: Valgrind Memcheck with a zero-error threshold, ASan / LSan,
  TSan with GCC and with Clang + Archer (OpenMP regions checked), coverage.
- **Packaging**: MATLAB package back in the releases (Linux x86-64, #497), Python sdist, CMake
  package for the C++ library, R models that survive `saveRDS()` / `readRDS()`, workspaces and PSOCK / `future` workers (stored as their JSON save file).

## Known limitations

- **`WarpKriging` with `mlp_joint` keeps `"BFGS"`** while `MLPKriging`, the same model, defaults to
  `"BFGS4"` (§27; maintainer decision of 2026-11-27, #464). Pass `optim = "BFGS4"` with
  `mlp_joint`, or use `MLPKriging`; since #503 (#504) this works in every binding, Python and R
  included (a single `mlp_joint` spec was recycled to one per column, failing since 1.2.2).
- **macOS (Apple M4, #472)**: the measurements of the 2.0 cycle were taken on battery (Low Power
  Mode on, then off), never on mains power; the decisions hold across both series. The GCD backend
  brought no gain on the default `BFGS4` fit and was not merged (#456); macOS builds without libomp
  keep `kOmpMinRows` = 800 (200 with libomp, #490). macOS < 15 still needs
  `VECLIB_MAXIMUM_THREADS=1` for fast multistart fits with Accelerate.
- **Windows (#473)**: measured with MSVC + `vcomp` and OpenBLAS only (i9-10900K). MinGW (Octave,
  R on Windows) was not measured and keeps `kOmpMinRows` = 800 and the default BLAS rule; MKL on
  Windows was not measured; the R binding on Windows was not run in that session. `fork()` tests do
  not exist on Windows.
- **OpenBLAS 0.3.20** (Ubuntu 22.04): on some recent Xeon CPUs (seen on 6973P-C) its Cooperlake
  kernels compute wrong matrix products, so fits fail or give wrong results whatever the binding
  (fixed in OpenBLAS 0.3.21, #429). Check with `linearalgebra_check()` (R; `LinearAlgebra::check()`
  in C++, docs/dev/FAQ.md) and, if it fails, set `OPENBLAS_CORETYPE=Haswell` or use a newer OpenBLAS.
- **MKL**: a fork child no longer hangs in its first fit (#509), but `fork()` while other threads run MKL still needs `MKL_DISABLE_FAST_MM=1` and is not guaranteed. FlexiBLAS and BLIS
  thread counts are not driven.
- **Deferred to 2.x**: the iterative (matrix-free) method and the GPU backends (#494, maintainer
  decision of 2026-11-27); calibration of the remaining heuristic constants, splitting
  `Kriging::fit_impl`, a periodic benchmark job (#421), MLP feature-map regularisation (#407), the
  gauss kernel stdev (#425).
- **Bindings**: `var_scale` of `MLPKriging` is not exposed in the bindings (#435); Python
  `MLPKriging` has no `optim()` accessor.
- **Very smooth noise-free functions**: the search jitter of `gauss` / `matern5_2` fits (§5, #415), which makes a fit
  independent of the BLAS and its threads, limits their accuracy. On Branin (`matern5_2`, same designs) the test RMSE is
  1.2 times the one of 1.2.2 at n = 50 and 2 times at n = 200, and the same at n = 1000; Q2 stays above 0.9999. The
  default `"BFGS4"` does not change this. If it matters more than reproducibility, call
  `LinearAlgebra.set_chol_jitter(0)` before the fit (R `linalg_set_chol_jitter(0)`, Julia `set_chol_jitter(0.0)`): the
  accuracy of 1.2.2 is back. A better rule is planned after 2.0.0 (#529).
- **`gauss` noise-free fits that miss the observations**: when a fit ends at long ranges, where the correlation matrix
  cannot be factorized, a numerical nugget is added and `predict` no longer interpolates. On 480 fits (12 functions, d 1
  to 4) this happens for 7 % of them with the default `"BFGS4"`, all on one function (Gramacy & Lee 2012), against 19 %
  with the default of 1.2.2 (`"BFGS"`), and for none with `optim = "BFGS10"`, which finds the better optimum.
- **`NestedKriging` with `rBCM`**: on very accurate models the predicted stdev can be too small. On `otl_circuit` (n = 1500,
  20 groups) the mean is better than with 1.2.2 (RMSE 0.0018 vs 0.0029), but the NLPD is 23 vs -2.6. Use the `NK`
  aggregation when the stdev matters (NLPD -3.2).
- **Several fits at the same time in separate processes** (`multiprocessing`, job arrays): each process uses every
  physical core by default, which can make all of them many times slower (1.2.2 too). Set `OMP_NUM_THREADS=1` in each
  one, or see docs/dev/FAQ.md.
- **Multistart optimum**: on some smooth functions `"BFGS10"` ends in a worse local optimum than
  1.2.2 found (six_hump_camel, n = 30, `matern5_2`: Q2 0.834 vs 0.998; #533, measured in #537, the
  fits are not changed in 2.0). More starts (`"BFGS50"`) reach it.

## Validation

On 2.0.0-rc7, whose computing code is the one of 2.0.0:
- **CI**: every workflow passes (Linux, macOS, Windows; sanitizers and Memcheck; BLAS backends; binding API; R compatibility
  with v0.9.3), and so do the six release workflows.
- **Notebooks**: the 72 notebooks of the repository run in Python, R, Octave and Julia; the 22 of the
  [gallery](https://libkriging.github.io/gallery/) pass their checks.
- **Benchmark against 1.2.2** (`bench/comparison`: 4 functions, n = 50 to 1000, 10 designs, `matern5_2`, noise-free; medians
  of the ratios to 1.2.2 on the same designs and machine):
  - test RMSE: 0.54 to 0.72 on Borehole, 0.37 on Hartmann6 at n = 1000, 1.2 and 1.9 on Branin at n = 50 and 200 (known
    limitation above), 1.00 on the six other cases;
  - fit time with `"BFGS"`: 0.06 to 0.5 on Branin (n >= 200) and the Hartmann functions, 0.9 on Branin at n = 50, 1.5 to 1.7
    on Borehole, whose ranges are now extended (#519);
  - fit time with the default `"BFGS4"` (4 starts, 4 cores) against the single start of 1.2.2: 0.2 to 2.5, and 6 to 7 on
    Borehole; same accuracy as `"BFGS"` on these cases;
  - prediction time: 0.9 to 1.1, except 1.3 and 1.6 on the Hartmann functions at n = 1000.
