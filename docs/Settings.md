# Settings

Process-wide settings of libKriging: the optimizer (`Optim`), the threads
(`Parallel`), the Cholesky factorizations and the CG method
(`LinearAlgebra`) and its GPU backends (`Gpu`) (#468). They are
changed by their setters only: the library reads no environment variable since
2.0 (#523).

## Rule

- **Every user setting has a setter and a getter**, with the same name and the
  same meaning in C++ and in every binding (table below), except
  `LinearAlgebra::set_chol_warning` (setter only). The binding API check
  (`.github/workflows/binding-api.yml`) fails when one of them is missing from a
  binding, and its smoke test sets and reads each one back
  (`tools/checks/binding_api/smoke_setters.tsv`).
- **No environment variable.** The `LK_*` variables of 1.2.2 and of the 2.0
  candidates up to 2.0.0-rc2 (last column of the table) are ignored, silently:
  call the setter, at the start of the program. Each setting starts at its
  built-in default in every process.
- The getter returns the value in effect; the setters of counts reject a
  negative value with an error.
- The settings are process-wide, configuration-before-use: set them before
  starting fits from several threads, not while calls run
  (`docs/dev/rationalization/T6-thread-safety.md`). A forked child
  (`fork()`, R's `parallel::mclapply`) inherits the values of its parent, except
  its thread budget (1 thread, see `docs/dev/parallel.md`).
- Each setting belongs to one class, by domain: the optimizer in `Optim`, the
  threads in `Parallel`, the Cholesky factorizations and the CPU side of the
  CG method in `LinearAlgebra`, its GPU backends in `Gpu`; no
  setting is duplicated in another class.

## Names in each binding

| C++ | Python | R | Julia | Octave / MATLAB |
|---|---|---|---|---|
| `Optim::set_x(v)` / `Optim::get_x()` | `pylibkriging.Optim.set_x(v)` | `optim_set_x(v)` | `JLibKriging.Optim.set_x(v)` | `Optim.set_x(v)` |
| `Parallel::set_x(v)` | `pylibkriging.Parallel.set_x(v)` | `parallel_set_x(v)` | `JLibKriging.Parallel.set_x(v)` | `Parallel.set_x(v)` |
| `Gpu::set_x(v)` | `pylibkriging.Gpu.set_x(v)` | `gpu_set_x(v)` | `JLibKriging.Gpu.set_x(v)` | `Gpu.set_x(v)` |
| `LinearAlgebra::set_x(v)` | `pylibkriging.LinearAlgebra.set_x(v)` | `linalg_set_x(v)` | `JLibKriging.set_x(v)` (exported) | `LinearAlgebra.set_x(v)` |

Julia: the module is `JLibKriging` when installed from
[JLibKriging.jl](https://github.com/libKriging/JLibKriging.jl), `jlibkriging` in a
build from this repository (`bindings/Julia/jlibkriging`); same API.

Moved in 2.0: the thread settings of `Optim` (`set_num_threads_percent`,
`get_num_threads_percent`, `get_num_threads`, `set_thread_pool_size`,
`get_thread_pool_size`, `set_thread_start_delay_ms`,
`get_thread_start_delay_ms`, `set_blas_threads_min_n`,
`get_blas_threads_min_n`) are in `Parallel` only, with the same names (R:
`optim_<name>` becomes `parallel_<name>`).

## Settings

Kind: **result** — the fitted model may change; **performance** — only the time
changes (up to the rounding of the BLAS); **output** — messages only.

| Setter / getter | Default | Kind | Effect | Former variable (ignored) |
|---|---|---|---|---|
| `Optim::set_max_restart` / `get_max_restart` | 10 | result | restarts of one optimizer start (Kriging, WarpKriging, MLPKriging) that converged to a bound or to a worse objective than the previous run, and resumes of a Kriging start stopped on the relative reduction of the objective with a large projected gradient (#534); 0: none. Setter and getter new in 2.0 (environment variable only in 1.2.2) | `LK_MAX_RESTART` |
| `Optim::set_max_iteration` / `get_max_iteration` | 20 | result | iterations of each optimizer run | `LK_MAX_ITERATION` |
| `Optim::set_gradient_tolerance` / `get_gradient_tolerance` | 0.001 | result | stopping tolerance on the projected gradient | `LK_GRADIENT_TOLERANCE` |
| `Optim::set_objective_rel_tolerance` / `get_objective_rel_tolerance` | 0.001 | result | stopping tolerance on the relative change of the objective | `LK_OBJECTIVE_REL_TOLERANCE` |
| `Optim::set_theta_lower_factor` / `get_theta_lower_factor` | 0.02 | result | lower bound of the range parameters, times the range of each input | `LK_THETA_LOWER_FACTOR` |
| `Optim::set_theta_upper_factor` / `get_theta_upper_factor` | 10 | result | upper bound of the range parameters, times the range of each input | `LK_THETA_UPPER_FACTOR` |
| `Optim::set_flat_start_correlation` / `get_flat_start_correlation` | 0.001 | result | a random start of a `Kriging` multistart (exact fits) whose mean nearest-neighbour correlation is below this value (R ≈ I, flat objective) is moved along log(theta) towards the upper bound until it reaches it; 0: off, the starts of 2.0.0-rc2; in [0, 1) (#517). New in 2.0 | `LK_FLAT_START_CORRELATION` |
| `Optim::use_variogram_bounds_heuristic` / `variogram_bounds_heuristic_used` | true | result | narrows the range bounds with the slope of the empirical variogram | `LK_VARIOGRAM_BOUNDS_HEURISTIC` |
| `Optim::set_theta_upper_limit_factor` / `get_theta_upper_limit_factor` | 1000 | result | when a BFGS run of a `Kriging` fit (exact or CG) ends with ranges at their upper bound, their bound is multiplied by 10 and BFGS continues, up to this factor times the range of each input; a value <= the theta upper factor: off, the fits of 2.0.0-rc2; finite, >= 0 (#519). New in 2.0 | `LK_THETA_UPPER_LIMIT_FACTOR` |
| `Optim::use_reparametrize` / `is_reparametrized` | true | result | optimize log(theta) instead of theta | `LK_REPARAMETRIZE` |
| `LinearAlgebra::set_chol_jitter` / `get_chol_jitter` | -1 (per kernel) | result | jitter on the correlation diagonal of noise-free fits: < 0 per kernel (gauss 1e-9, matern5_2 1e-10, others 0), 0 off, > 0 this value (`docs/dev/CholJitter.md`) | `LK_CHOL_JITTER` |
| `LinearAlgebra::set_num_nugget` / `get_num_nugget` | 1e-10 | result | nugget added to the diagonal when a Cholesky factorization fails (or fails the rcond test below), increased tenfold at each retry | — |
| `LinearAlgebra::check_chol_rcond` / `chol_rcond_checked` | true | result | also retry with the numerical nugget when the reciprocal condition number of the factor is too small (not on a matrix already conditioned by a jitter, nugget or noise; #465, #496) | — |
| `LinearAlgebra::set_chol_warning` (no getter) | false | output | warn when the fallback adds the numerical nugget | — |
| `Optim::set_log_level` / `get_log_level` | 0 | output | 0 none, 1 error, 2 warning, 3 info, 4 debug, 5 trace | `LK_LOG_LEVEL` |
| `Parallel::set_num_threads_percent` / `get_num_threads_percent` | 0 (100 %) | performance | thread budget: share of the physical cores, x <= 1 a ratio, x > 1 a percentage; `get_num_threads()` gives the resulting count (`docs/dev/parallel.md`) | `LK_NUM_THREADS_PERCENT` |
| `Parallel::set_thread_pool_size` / `get_thread_pool_size` | 0 (the budget) | performance | number of multistart workers (>= 0) | `LK_THREAD_POOL_SIZE` |
| `Parallel::set_thread_start_delay_ms` / `get_thread_start_delay_ms` | 0 (10 before 2.0) | performance | delay of the first start of worker k by k times this, in ms (WarpKriging, MLPKriging multistart; >= 0); the fits do not depend on it (`docs/dev/parallel.md`) | `LK_THREAD_START_DELAY_MS` |
| `Parallel::set_blas_threads_min_n` / `get_blas_threads_min_n` | -1 (automatic) | performance | OpenBLAS on 1 thread below this number of observations; 0 off (>= -1) | `LK_BLAS_THREADS_MIN_N` |
| `Parallel::set_omp_min_rows` / `get_omp_min_rows` | build value (200 on Linux / MSVC, 800 elsewhere) | performance | rows from which the covariance and gradient loops run on the OpenMP threads | `LK_OMP_MIN_ROWS` |

Method `"cg(rank)"` (`docs/math/CG.md`); the variables of the last
column were only read by its development versions, never by a release:

| Setter / getter | Default | Kind | Effect | Former variable (ignored) |
|---|---|---|---|---|
| `LinearAlgebra::set_cg_auto_precond` / `get_cg_auto_precond` | true | performance | automatic Nystrom preconditioner of the CG predictor | `LK_CG_AUTO_PRECOND` |
| `LinearAlgebra::set_cg_auto_precond_min_captured` / `get_cg_auto_precond_min_captured` | 0.5 | performance | this preconditioner is kept when it captures at least this fraction of the trace of the correlation matrix, in [0, 1] | `LK_CG_AUTO_PRECOND_MIN_CAPTURED` |
| `LinearAlgebra::set_cg_dense_max_mb` / `get_cg_dense_max_mb` | 6144 | performance | host-memory budget (MiB) of the dense correlation matrix, shared by the parallel starts of a fit; 0: matrix-free | `LK_ITERATIVE_DENSE_MAX_MB` |
| `LinearAlgebra::set_cg_warning` / `get_cg_warning` | true | output | warn when a conjugate-gradient solve stops before its tolerance: one message per `fit`, `update` or `predict` | — |
| `Gpu::set_enabled` / `get_enabled` | true | performance | use the GPU when a backend is compiled in and a device is available | `LK_ITERATIVE_GPU` |
| `Gpu::set_dense_max_mb` / `get_dense_max_mb` | 4096 | performance | device-memory budget (MiB) of the dense correlation matrix; 0: matrix-free | `LK_GPU_DENSE_MAX_MB` |
| `Gpu::set_mixed_precision` / `get_mixed_precision` | false | performance | single-precision products with a double-precision correction (CUDA) | `LK_GPU_MIXED_PRECISION` |
| `Gpu::set_verbose` / `get_verbose` | false | output | diagnostic of each GPU conjugate-gradient call | `LK_GPU_VERBOSE` |
| `Gpu::set_cublas_library` / `get_cublas_library` | `""` (default names) | — | name or path of the cuBLAS library the CUDA backend tries first; loaded once, at the first use of the backend: changing it afterwards raises an error | `LK_CUBLAS_LIBRARY` |

C++ only, for the developers' studies (`bench/thread-budget/rcond_study.cpp`):
`LinearAlgebra::set_chol_residual_tol` / `get_chol_residual_tol` (1e-5), the
largest interpolation residual max |y - F b - R alpha| / sd(y) of a noise-free
model factorized exactly before it is factorized again with the rcond test (#496).

Also removed during the 2.0 cycle, ignored:
- `LK_LONG_RANGE_RESTART`, `LK_MAX_LONG_RANGE_RESTART`, with the long-range
  restart of a single start (#466): pass `optim = "BFGS2"` instead;
- `LK_LINEARALGEBRA_CHECK_TRACE` (stderr trace of `LinearAlgebra.check()`) and
  `LK_ACCELERATE_POOL_SINGLE` (macOS: Accelerate kept multithreaded in the
  multistart workers), diagnostics of the developers with no setter (#468).

Read by some programs under `bench/`, not by the library: `LK_BENCH_WARMUP_MS`
and the other `LK_*` variables of the benchmarks and studies
(`bench-fit-protocol` maps the former names of the table to the setters); `LK_OMP_LOOPS`, `LK_TSAN_OPENMP` and
`kOmpMinRows` are compile-time macros / constants of the build, not variables of
the environment (`docs/dev/parallel.md`). The
variables of the BLAS and OpenMP runtimes (`OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, ...) are in `docs/dev/parallel.md`, section 9.

## Examples

```python
import pylibkriging as lk
lk.Optim.set_max_restart(0)
lk.Parallel.set_num_threads_percent(0.5)
lk.LinearAlgebra.set_chol_jitter(0.0)
```

```r
library(rlibkriging)
optim_set_max_restart(0)
parallel_set_num_threads_percent(0.5)
linalg_set_chol_jitter(0)
```

```julia
using JLibKriging   # jlibkriging in a build from this repository
JLibKriging.Optim.set_max_restart(0)
JLibKriging.Parallel.set_num_threads_percent(0.5)
set_chol_jitter(0.0)
```

```matlab
Optim.set_max_restart(0);
Parallel.set_num_threads_percent(0.5);
LinearAlgebra.set_chol_jitter(0);
```
