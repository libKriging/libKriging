# Parallelism in libKriging

How the library uses threads, how to control it, and what was measured. Measurements:
[bench/thread-budget/RESULTS.md](../../bench/thread-budget/RESULTS.md); fixed Cholesky jitter:
[CholJitter.md](CholJitter.md); open items: section 10.
Status: branch `perf/thread-budget` (PR #415, which includes #414), Linux measurements only; macOS in
#416, Windows in #417.

## 1. Three levels of parallelism

| Level | What | Code | Runs on |
|---|---|---|---|
| 1. Task pool | the starts of a multistart fit (`BFGS10`, ...) of `Kriging` (all noise models), `WarpKriging`, `MLPKriging`; WarpKriging calibration folds | `detail::run_task_pool`, `src/lib/TaskPool.cpp` | `std::thread` workers (not OpenMP) |
| 2. OpenMP loops | covariance matrices (`cholCov`, `update_cholCov`, `covMat_*`), `compute_dX`, log-likelihood gradient, predict / simulate cross-covariances `R_on`, Vecchia neighbour searches, NestedKriging pair loop | `LinearAlgebra.cpp`, `KrigingImpl.cpp`, `Kriging.cpp`, `NestedKriging.cpp` | OpenMP teams of the calling thread |
| 3. BLAS / LAPACK | Cholesky, triangular solves, products | linked BLAS (see section 5) | the BLAS's own threads |

BLAS calls and OpenMP loops of one thread run **one after the other**, never at
the same time: each may use the whole share of its thread. They do not split it.

## 2. The thread budget

One number, `budget`, bounds the threads of all three levels:

```
budget = round(share × physical cores)        at least 1
share  = Parallel::set_num_threads_percent(x)
         x <= 1: ratio (0.5), x > 1: percentage (50), 0 (default): 100 %
```

- **Physical cores**, not logical CPUs: on a hyperthreaded machine, BLAS / OpenMP
  teams on the logical CPUs are 1.3–2× slower (section 6). Counted from the cores
  of the CPUs in the affinity mask, capped by the cgroup CPU quota (Linux sysfs;
  cgroup v2 `cpu.max` or v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us`, the smallest
  quota of the process's cgroup and of its visible ancestors);
  `hw.physicalcpu` (macOS); `GetLogicalProcessorInformationEx` (Windows, cores of the
  process affinity mask when the process is in one processor group);
  `std::thread::hardware_concurrency()` if unreadable.
- Never more than the calling thread's OpenMP limit (`OMP_NUM_THREADS`,
  `omp_set_num_threads`).
- The OpenBLAS count it was loaded with (`OPENBLAS_NUM_THREADS`) bounds the BLAS
  only: below the budget it is kept as it is, and the pool and the OpenMP loops
  still get the whole budget.
- `Parallel::get_num_threads()` returns the resolved budget.

API: `Parallel` (C++ `libKriging/Parallel.hpp`; Python / Octave `Parallel.<same name>`,
R `parallel_<same name>`, Julia `jlibkriging.Parallel.<same name>`). Since 2.0 the thread
settings are there only (they were also in `Optim` before, #468; table in docs/Settings.md).

```cpp
// budget
Parallel::set_num_threads_percent(50);  // or 0.5: half of the physical cores
Parallel::get_num_threads_percent();    // the setting
Parallel::get_num_threads();            // resolved budget, e.g. 5 on 10 cores
// how it is distributed (no separate OpenMP / BLAS thread count: they would
// let the levels together exceed the budget)
Parallel::set_thread_pool_size(n);      // optional cap on the multistart workers
Parallel::set_blas_threads_min_n(n);    // small-problem BLAS rule (section 3.1): -1 auto, 0 off
Parallel::set_omp_min_rows(n);          // OpenMP threshold of the covariance / gradient loops
// read only, per level
Parallel::blas_backend();               // "mkl", "openblas", "accelerate" or "unknown"
Parallel::blas_num_threads();           // its current thread count (0: unknown)
Parallel::omp_enabled();                // OpenMP loops compiled in
```

## 3. Sharing the budget: multistart first

The starts of a multistart are independent: they get the budget first, the BLAS
and OpenMP of each start the rest.

```
workers = min(number of starts, thread_pool_size or budget)
share   = max(1, budget / workers)         per worker, for its BLAS and its OpenMP loops
```

| Budget | Starts | Workers × share |
|---|---|---|
| 10 | 1 (`BFGS`) | inline, 1 × 10 |
| 10 | 4 | 4 × 2 |
| 10 | 20 | 10 × 1 |
| 5 | 4 | 4 × 1 (the remainder is not redistributed) |

- OpenMP: every loop is `num_threads(detail::omp_threads())`, the worker's share
  (or the budget outside the pool). The library never changes the OpenMP ICV of a
  thread (except around `fork()`, see section 7).
- BLAS: the OpenBLAS count is process-global. Each public fit / predict /
  simulate / update, and each public objective evaluation (`logLikelihood()`,
  `leaveOneOut()`, `logMargPost()`, the `*Fun` and `leaveOneOutVec` of every
  method), sets it to the budget for the call, the pool to the share
  for its lifetime, and both restore it; an OpenBLAS loaded with fewer threads
  (`OPENBLAS_NUM_THREADS`) is left as it is. The MKL count is set per thread
  (`MKL_Set_Num_Threads_Local`): in the calling thread for the call, in each
  pool worker to its share, restored after; an MKL loaded with fewer threads
  (`MKL_NUM_THREADS`; its default is the physical cores) is left as it is.
- No nested pools: a pool started from a worker runs its tasks inline.
- No start stagger by default (#468). The first start of worker k waits
  k × `Parallel::get_thread_start_delay_ms()` (WarpKriging, MLPKriging; never
  for the Kriging multistart, where 10 ms cost 2× at n = 100 with 20 workers),
  0 ms since 2.0 (10 ms before). The stagger was meant to avoid races at
  start-up; with reentrant tasks and a deterministic choice of the best start
  the fits do not depend on it: `bench/thread-budget/start_delay_study.cpp`
  (Linux, 4 cores, OpenBLAS), WarpKriging kumaraswamy n 60 / 150, `BFGS8` and
  `BFGS4+Adam`, MLPKriging {8} n 80 `BFGS8`, delays 0 / 1 / 2 / 5 / 10 ms, 20
  fits each, pool of 4 and of 8 workers: 800 fits, all bit-identical to the
  sequential run (pool of 1). Cost of 10 ms against 0: WarpKriging n 60 BFGS8,
  42 against 26 ms per fit (pool 4), 81 against 28 ms (pool 8); within noise at
  n 150 and for MLPKriging. `MultistartDeterminismTest` checks on every CI
  platform that, at each pool size (1, automatic, 8), the fit does not depend on
  the delay (0, 2, 10 ms) nor on the run. The identity with the sequential run
  is a property of OpenBLAS, not a guarantee: the pool size sets the BLAS
  threads of each start (section 3; section 4), and with MKL the rounding depends on that
  count (oneMKL CI job, budget 2: WarpKriging log-likelihood 168.6582472041 with
  2 or 8 workers, 168.6582472862 with 1; the MLPKriging case then keeps another
  start).

Thresholds below which a loop stays serial: `kOmpMinRows` (covariance, gradient)
= 200 on Linux and with MSVC on Windows (#473), 800 elsewhere until measured
(macOS, MinGW: Octave / R on Windows; `src/lib/OmpLoops.hpp`), a
performance setting only once #441 is merged (section 4), set at run time by
`Parallel::set_omp_min_rows`; `n >= 200`
(`compute_dX`, `covMat_sym_*`); `n_o × n_n >= 40000` (predict / simulate `R_on`,
`covMat_rect`, Vecchia, NestedKriging).

### 3.1 Concurrent calls from user threads

Python: `fit`, `predict`, `simulate`, `update` and `update_simulate` of every model
class release the GIL during the libKriging call
(`bindings/Python/pylibkriging/src/_pylibkriging/call_guard.hpp`): calls on different
models from a `ThreadPoolExecutor` run at the same time (8 fits on 4 threads, Windows
10 cores: x3.5 at n = 150, x4.4 at n = 500, #473), and calls on the same model object
are serialized by a per-object mutex. Before, the GIL serialized every call.

Public calls (fit / predict / simulate / update / ...) may run at the same time
from several user threads (Python `ThreadPoolExecutor`, joblib threads,
`std::thread`), each on its own model object
([T6](rationalization/T6-thread-safety.md)):

- **Budget split between the calls**: a call's budget is the budget divided by
  the number of public calls running at that moment in user threads (nested
  calls of a thread counted once), at least 1. It is read when the call sizes
  its pool and at each OpenMP loop: a call started alone keeps the pool it
  sized, its later loops shrink. `Parallel::get_num_threads()` returns the
  undivided budget.
- **OpenBLAS count**: process-global, so one value for all the calls. The
  scopes of every thread (`BudgetScope`, the pool's `ScopedBlasThreads`) share
  one mutex-protected state: the count in effect is the **smallest** live
  request, the first scope saves the count it finds and the last one restores
  it, in whatever order the calls end. Concurrent calls thus run with their
  BLAS at the share of the most constrained one (never more than the budget;
  no oversubscription from one call restoring the count of another).
  Side effect of the small-problem rule (#436, section 3): a call on a small
  problem (`n < Parallel::get_blas_threads_min_n`, automatic threshold 500: without SMT
  headroom, and always with MSVC on Windows since #473) requests 1
  BLAS thread, so while it runs it also sets the process-wide OpenBLAS count to
  1 for the concurrent calls on big problems. Their results are unchanged (up
  to the rounding above); their BLAS throughput drops for that time. To avoid
  it, run small and big problems in separate phases, or disable the rule
  (`Parallel::set_blas_threads_min_n(0)`). MKL is not
  concerned (per-thread count, rule not applied).
- **Random engine**: `Random`'s engine and seed are per thread
  (`thread_local`): a multistart fit draws its starts and `simulate()` reseeds
  in the calling thread, without racing with the other calls. `reset_seed()`
  applies to the thread that calls it; a new thread starts from seed 123.
- **Settings** (`Optim::*`, `Parallel::*`, `LinearAlgebra::*`): configuration-before-use. Reads
  from concurrent calls are safe; setting one while calls run is a data race
  and a fit reads several settings at different times. Set them first.
- Results equal the sequential ones, up to the rounding of the BLAS count:
  bit-identical when every call runs at 1 BLAS thread; otherwise 4e-14 to
  7e-5 relative measured (machine-dependent, amplified by the optimizer's
  stopping point): `ConcurrentCallsTest`.
- Not covered: two threads using the **same** model object (not supported,
  as for any non-const object), Accelerate (single / multi mode only, no thread count, section 5);
  MKL: per-thread count since #445; `ConcurrentCallsTest` runs against oneMKL
  (GNU and INTEL threading layers) in `blas-backends.yml` (T9).

## 4. Reproducibility

- Results do not depend on the OpenMP thread count: each loop writes disjoint
  entries or sums per-row partial results in a fixed order (`BlasThreadsTest`).
  With the vectorized gradients (#441, T1) the sequential path (below
  `kOmpMinRows`, without OpenMP, under TSan) sums in the same order, so results
  do not depend on the threshold either, hence not on the OS; before #441 the
  gradient order switched at `kOmpMinRows` (fitted theta up to 4e-4 relative
  apart between thresholds 200 and 800:
  [T5 log](rationalization/T5-omp-threshold-blas.md)).
- They may depend on the BLAS thread count and build (FAQ), by rounding, and on
  the CPU: on an Intel Xeon Platinum 8573C CI runner, Ubuntu 22.04's OpenBLAS
  0.3.20 `DYNAMIC_ARCH` falls back to its `Prescott` (SSE3) kernels (reproduce
  with `OPENBLAS_CORETYPE=Prescott`). On an Intel Xeon 6973P-C runner the same
  OpenBLAS picks its `Cooperlake` kernels and gives **wrong** results: ~100 tests
  fail in the Octave Linux job, pure linear algebra included
  (`LinearAlgebra::woodbury_solve` against `arma::solve`), on #414 (d7d5ffc9)
  and #415 (26c68190); the Python job on the same CPU (reference BLAS) and the
  same OpenBLAS on other CPUs pass. Cause (#429): in 0.3.19 / 0.3.20
  `DYNAMIC_ARCH` builds the Cooperlake DGEMM kernel and packing come from
  SkylakeX (4x8) while `param.h` keeps the 16x2 unrolls for Cooperlake; fixed in
  0.3.21. `LinearAlgebra::check()` / `linearalgebra_check()` detects it (FAQ). On
  noise-free data with smooth kernels this rounding used to change the optimum
  itself; the fixed Cholesky jitter (8.6) keeps the optimum, theta then moving
  only within the optimizer tolerance (~1e-8 relative, not bit-identical:
  `CholJitterTest`).
- `BFGS20` matches the best of 20 `BFGS1` runs up to rounding: with MKL, BLAS
  calls from secondary threads may round differently (checked to 1e-3 relative in
  `KrigingTest`). The Kriging multistart was sequential before for that reason.

## 5. BLAS backends

The library drives **OpenBLAS** (`openblas_set_num_threads` /
`openblas_get_num_threads`, process-global) and **Intel MKL / oneMKL**
(`MKL_Get_Max_Threads` / `MKL_Set_Num_Threads_Local`, per thread: the C entry
points, the lower-case `mkl_set_num_threads_local` exported by `libmkl_rt` is the
Fortran one, by reference), weak symbols on ELF, `dlsym` on macOS,
`GetProcAddress` on Windows (`mkl_rt*.dll`). With any other BLAS only the OpenMP
and pool parts of the budget apply: each worker of a multistart keeps the BLAS's
own thread count (oversubscription when the BLAS is multithreaded; set its
environment variable, e.g. `FLEXIBLAS_NUM_THREADS=1`, for multistart fits). Apple
Accelerate is the exception: its mode is set per thread, and the workers of a multistart
call `BLASSetThreading(single)` for themselves (macOS 15+, below).
The MKL path is checked in CI (`.github/workflows/blas-backends.yml`: oneMKL
preloaded on an OpenBLAS build and linked, GNU and INTEL threading layers):
each multistart worker's LAPACK calls run at its share (`NThr:1` for BFGS4 on 4
cores), the caller's count is restored after every public method
([T9](rationalization/T9-blas-backends-ci.md)). MKL's results depend on its
thread count (rounding, ~1e-11–1e-9 relative on n = 900); OpenBLAS's did not on
the same test. Accelerate is run by the macOS arm64 job of the same workflow.

| BLAS | Where | Threads | Run-time control | Driven by libKriging |
|---|---|---|---|---|
| OpenBLAS pthreads | Linux distributions, R Linux binary (bundled), Windows (conda / bundled `openblas.dll`), macOS Intel (brew) | own pool, spins after each call and for ~100 ms after loading (6.2) | `openblas_set_num_threads` (global) | yes |
| OpenBLAS OpenMP | Linux (`libopenblas0-openmp`) | libgomp team of the caller | follows `OMP_NUM_THREADS` | yes |
| Intel MKL / oneMKL | Linux / Windows x86, MATLAB | Intel OpenMP / GNU OpenMP / TBB / sequential | `mkl_set_num_threads`, **`mkl_set_num_threads_local` (per thread)** | yes, per thread (#445; MATLAB's own MKL only if it exports the C entry points) |
| Apple Accelerate | macOS arm64 | GCD | `VECLIB_MAXIMUM_THREADS` at load (whole process); `BLASSetThreading` (macOS 15+, single / multi only, **per thread**) | partly: no thread count; each worker of a multistart pool (more than one worker, #491) and each thread created in a fork child (#487) calls `BLASSetThreading(single)` for itself; the calling thread and single-start fits keep the multithreaded default. Apple M4, build without OpenMP: BFGS4 fits take 0.53-0.64 of the time at n = 500-1500 (the time of `VECLIB_MAXIMUM_THREADS=1`), BFGS10 0.59-0.74, with 3-4x less CPU, same fits bit for bit. The earlier T9 measurement (x0.95-1.15, #416) only switched the calling thread, not the workers |
| FlexiBLAS | Fedora / RHEL / openSUSE; found first by Armadillo on Linux | the selected backend's | `flexiblas_set_num_threads` | no (`openblas_*` probably not visible through it) |
| BLIS / AMD AOCL | Linux, Windows | pthreads / OpenMP | `bli_thread_set_num_threads` | no |
| Reference (Netlib, R's Rblas) | fallback | sequential | — | nothing to drive |

Bindings: numpy / scipy and Julia load their own OpenBLAS (renamed / ILP64
symbols): a second OpenBLAS in the process, not driven by libKriging; MATLAB uses
its own MKL (`maxNumCompThreads`).

## 6. Measurements (Linux, i9-10900K 10 cores / 20 threads, OpenBLAS 0.3.26)

### 6.1 What the budget gives

Full fits (Kriging gauss, d = 4), no environment variable, 300 ms warm-up,
"before" = branch start (#414 head: sequential multistart, threshold 800, cap of
2 threads):

| n | optim | before | budget | gain |
|---|---|---|---|---|
| 100 | BFGS10 | 167 ms | 40 ms | 4.2 |
| 100 | BFGS20 | 445 ms | 103 ms | 4.3 |
| 500 | BFGS | 265 ms | 127 ms | 2.1 |
| 500 | BFGS10 | 10.0 s | 2.84 s | 3.5 |
| 500 | BFGS20 | 27.7 s | 3.38 s | 8.2 |
| 2000 | BFGS | 6.22 s | 3.64 s | 1.7 |

n = 100 with a single start (8 vs 58 ms) is not comparable: the BLAS thread count
changes the last bits of the objective, which turns the L-BFGS-B outcome from
`CONVERGENCE` into `ABNORMAL_TERMINATION_IN_LNSRCH` and triggers the restarts of
the fit; the slower run restarts 3 times and reaches a much better optimum
(RESULTS.md 10).

predict / simulate / update: ×1.5–3.8 (single-point predict and small updates
unchanged, not thread-bound). Multistart in the pool instead of sequential:
×2.4–7.3.

Why: with both BLAS and OpenMP at the physical cores, the OpenMP loops pay off
from n = 200 (×3 per evaluation at n = 200–500); with either at the logical CPUs,
they collapse (up to 27–38× slower) because the spinning OpenBLAS pthreads
threads and the OpenMP team share the hyperthreads. The lower threshold and the
removal of the former cap of 2 threads must ship **with** the budget.

### 6.2 OpenBLAS pthreads: start-up transient only

OpenBLAS pthreads creates its threads when it is loaded (`OPENBLAS_NUM_THREADS`,
else the logical CPUs: 20 here); they spin for `OPENBLAS_THREAD_TIMEOUT`
(~50–100 ms here) before sleeping. Work done in that window competes with them:
the first single-start fit of a fresh process at n = 500 takes ~215 ms instead
of ~125 ms. Afterwards, lowering the count at run time (what the library does) is
as fast as setting `OPENBLAS_NUM_THREADS` before loading (RESULTS.md, section 9):

| n | per evaluation, loaded with 20, set to 10 | set to 1 | `OPENBLAS_NUM_THREADS=10` |
|---|---|---|---|
| 200 | 1.2 ms | 1.6 ms | 1.2 ms |
| 500 | 8.2–9.2 ms | 11.5–13.7 ms | 8.2 ms |
| 1000 | 33 ms | 62 ms | 37 ms |

- Matters only for short programs (a benchmark, a script that fits right after
  loading the library); not for an R / Python session that loads the package
  first. `OPENBLAS_NUM_THREADS` = physical cores or `OPENBLAS_THREAD_TIMEOUT=4`
  removes it.
- The benchmarks busy-wait 300 ms before measuring (`LK_BENCH_WARMUP_MS`): runs
  made before this was found overstate the cost of BLAS at 20 threads for
  short measurements (n = 200–500), the steady-state conclusions of 6.1 hold.

## 7. Fork safety

`pthread_atfork` handlers (`Kriging.cpp`) set BLAS and OpenMP to 1 thread around
`fork()` and restore the parent's counts after (R `parallel::mclapply`, #325 /
#387). They also hold the library's mutexes across `fork()` (the OpenBLAS count
state of 3.1, the `rcond` mutex of `LinearAlgebra::rcond_chol` and the mutex of the
committed-residual counters, taken at the end of each noise-free fit, #547): a `fork()`
made while another thread fits no longer leaves one of them locked in the
child, which deadlocked at its first fit; the child also drops the count
requests of the parent's other threads. The prepare handler first initializes
the function-local statics every public call reads (cores, initial OpenBLAS /
MKL counts): a `fork()` during another thread's first call (MKL's first
`MKL_Get_Max_Threads` initializes MKL for milliseconds) left their guard taken
in the child, which blocked at its first call (T9). The child also sets MKL's
global count to 1, and caps the thread budget at 1 (a plain store, no call
into the OpenMP runtime: #455), so the multistart pool and the OpenMP loops of
a child run on 1 thread whatever the OpenMP runtime, also in builds without
OpenMP, where nothing else bounded them (#420); `Parallel::set_num_threads_percent`
called in the child lifts the cap. **MKL limitation**: a `fork()` while other threads run MKL
calls can leave MKL's fast memory manager locked in the child (deadlock in
`mkl_serv_allocate` / at thread exit); set `MKL_DISABLE_FAST_MM=1` in that case
(not needed when forking from a thread with no concurrent MKL work, e.g. R's
`mclapply`). The workaround covers the fast memory manager only: MKL takes other internal
locks too, e.g. `mkl_serv_lock` while it loads a CPU-specific kernel library at the first call of
a routine (`mkl_serv_load_dll`, seen once in 20 runs of the fork case with the INTEL layer, #508),
so a `fork()` concurrent with MKL work is not fork-safe in general (POSIX only guarantees
async-signal-safe calls in the child of a multithreaded process). **OpenBLAS limitation**
(#547): OpenBLAS builds without `USE_TLS` (Ubuntu's 0.3.20 and 0.3.26; `develop` alike) serialize
their buffer allocator, `blas_memory_alloc`, with a static `alloc_lock` that their own fork handler
(`blas_thread_shutdown_`) does not take. A `fork()` while another thread holds it leaves it locked
in the child, which hangs at its first BLAS call needing a buffer (3 hangs in 1986 forks of the fork
case, Ubuntu 0.3.26, all there; once in the v2.0.0-rc5 Octave Linux release job). The library can
neither take nor reset that lock and there is no runtime switch: fork from a thread with no
concurrent BLAS work in the process (R's `mclapply` does). The fork case reports such a hang as a
warning (the child's SIGALRM handler reads its stack, glibc Linux) and fails on any other. Since #508 a pool in a
fork child (budget capped at 1) runs its tasks on the calling thread, which removes the deadlock at
the exit of the pool worker (`mm_cleanup_thread_cbk`, the most frequent one: 2 of 10 runs of the
fork case without the workaround, GNU layer, MKL 2020.4; 0 of 20 after), not the others. The CI
runs the fork case with `MKL_DISABLE_FAST_MM=1` wherever the tests load MKL (`blas-backends.yml`,
and `tools/linux-macos/test.sh` for the Matlab Linux job). The R Linux binary bundles OpenBLAS pthreads for that reason (the OpenMP
build deadlocks in forked workers). With `mclapply`, give each worker one thread
(the default since #420; `OPENBLAS_NUM_THREADS=1` for other OpenBLAS users).

## 8. Decisions

1. ~~OpenBLAS loaded with more threads than the budget: leave it, run OpenMP
   and the multistart on 1 thread.~~ Dropped: the cost it addressed is the
   start-up transient of 6.2, and the rule was 2–4.7× slower elsewhere. A switch
   of OpenBLAS to 1 thread for small problems was also measured and dropped
   (slower at every size in steady state).
2. ~~OpenBLAS loaded with fewer threads than the budget capped the whole
   budget.~~ Fixed: it bounds the BLAS only (section 2).
3. **Pool workers stay on the physical cores** (decided 2026-10-19), although
   with one thread each they could use the logical CPUs:
   20 workers are 0–10 % faster than 10 for `BFGS20` (n = 100, 500), within 1 %
   for `BFGS10` (after the warm-up; the 6–15 % measured before included the
   start-up transient).
6. **Restarts of the fit** (`Kriging::fit_impl`): they are triggered by the
   L-BFGS-B outcome (`ABNORMAL_TERMINATION_IN_LNSRCH`), which flips on the last
   bits of the objective, so a single-start fit can end at a much better or
   worse optimum depending on the BLAS thread count (n = 100: f = 46.2 vs
   107.2). Independent of the budget; worked on in this branch after the merge
   of #414 into #415 (decided 2026-10-19).

   Study (2026-10-19; 100 data sets per case, y = Σ sin(2π x_j) without noise,
   single-start `BFGS`, the same data fitted with 1, 10 and 20 BLAS threads in
   one process via `set_num_threads_percent`):

   | kernel | n, d | result differs (> 1 log-likelihood unit) | max gap |
   |---|---|---|---|
   | gauss | 50–200, d = 2–4 | 7–61 % | 13–1450 |
   | gauss | d = 8 | 1–18 % | 2–27 |
   | matern5_2 | 100, 2 / 200, 4 | 52 % / 2 % | 152 / 89 |
   | matern3_2, exp | 100, 2 / 200, 4 | 0 % (bit-identical) | 0 |

   - In 47 of the 52 differing gauss cases (n = 100, d = 2) the first L-BFGS-B
     run already differs (the path diverges); in 5 only the termination flag
     (and so the restarts) differs.
   - Every one of these fits goes through `safe_chol_lower`'s fallback (a
     numerical nugget 1e-10 × 10^k added when the Cholesky fails or
     rcond < 1e-18): with smooth kernels and dense designs the optimizer enters
     the near-singular region, where the objective is numerically noisy and
     discontinuous (pass / fail of the Cholesky and of the rcond threshold flip on
     the last bits). Rough kernels never get there.
   - Not caused by the budget (it only changes the default BLAS thread count,
     hence which of the outcomes a user gets) and not specific to threads: any
     change of rounding (BLAS build, CPU kernels) gives the same effect; the open
     item of #414 (wrong gradients and failed Cholesky on an Intel Xeon 6973P
     runner only) may be the same phenomenon.

   Experiment A (2026-10-19): a fixed jitter added to the diagonal of the
   correlation matrix before every Cholesky of the fit (temporary hook, not
   kept), 40 data sets per case, prediction RMSE on 1000 test points
   (`bench/thread-budget/fit_repro_study.cpp`, `fit-repro-*.csv`):

   | kernel, n, d | jitter | results differing across 1 / 10 / 20 threads | median RMSE | median sd / RMSE |
   |---|---|---|---|---|
   | gauss, 100, 2 | 0 | 52 % | 1.0e-1 | 0.25 |
   | | 1e-10 | 52 % | 1.0e-1 | 0.25 |
   | | 1e-8 | 0 % | **4.9e-4** | 0.26 |
   | | 1e-6 | 0 % | 1.5e-3 | 0.42 |
   | gauss, 200, 4 | 0 | 75 % | 1.46e-1 | 0.39 |
   | | 1e-8 | 2 % | 1.53e-1 | 0.40 |
   | | 1e-6 | 0 % | 1.54e-1 | 0.43 |
   | matern5_2, 100, 2 | 0 | 42 % | 2.9e-4 | 0.83 |
   | | 1e-10 | 0 % | 5.7e-4 | 0.96 |
   | | 1e-8 | 0 % | 1.05e-3 | 1.03 |
   | | 1e-6 | 0 % | 2.9e-3 | 0.94 |
   | matern5_2, 200, 4 | 0 | 2 % | 1.5e-3 | 0.96 |
   | | 1e-10 | 0 % | 3.1e-3 | 1.09 |
   | | 1e-8 | 0 % | 6.8e-3 | 1.02 |
   | | 1e-6 | 0 % | 1.6e-2 | 1.01 |

   - A fixed jitter makes the fit a continuous function of theta: the stepwise
     numerical nugget is never triggered and the results become bit-identical
     across thread counts, from 1e-10 (matern5_2) or 1e-6–1e-8 (gauss).
   - Without it, the outcome is a lottery: on one gauss data set (n = 100,
     d = 2) the RMSE is 7.6e-5 with 20 threads and 0.075–0.105 with 1 or 10.
   - Accuracy trade-off on these noise-free data: gauss low-d gains a lot
     (median RMSE 0.10 → 4.9e-4 at 1e-8: most fits without jitter end at a poor
     optimum); gauss n = 200, d = 4 loses ~5 % (0.147 → 0.154 at 1e-6);
     matern5_2 loses ×2 at 1e-10 and more for larger jitters (the model no
     longer interpolates), in absolute terms 3e-4 → 6e-4 and 1.5e-3 → 3e-3.
   - matern5_2, n = 100: fit 100 ms → 8 ms with the jitter (the optimizer no
     longer wanders in the near-singular region).
   - gauss predictive sd is overconfident in every case (sd / RMSE 0.25–0.43);
     matern5_2 is calibrated (≈ 1).

   **Decided (2026-10-20): fixed jitter on by default** (details and studies:
   [CholJitter.md](CholJitter.md)):

   - Noise-free fits only (Nugget / Heterogeneous noise already keep R away from
     singular). Value per kernel, `LinearAlgebra::kernel_chol_jitter`: gauss
     1e-9, matern5_2 1e-10, matern3_2 / exp 0 (they never reach the
     near-singular region). `LinearAlgebra::set_chol_jitter(x)`: x < 0 per kernel (default), 0 off (former behaviour),
     x > 0 that value for every kernel.
   - Kriging: the objective (optimization, `logLikelihoodFun`, LOO, LMP, Vecchia,
     Nystrom) uses that jitter; the committed model (`predict`, `simulate`,
     `update`) is factorized exactly at the optimum (`num_nugget` added only if
     the Cholesky fails, as before), so it interpolates the observations. `logLikelihood()` stays the optimized
     objective. Both values are saved with the model (`chol_jitter`,
     `model_chol_jitter`; absent = 0, files saved before load as before) and a
     later `set_chol_jitter` does not change a fitted or reloaded model.
   - WarpKriging / MLPKriging: the same search jitter; the committed model keeps
     min(jitter, `num_nugget`) (exact lost the predictive variance where warps bring
     rows together). NestedKriging: each submodel's committed diagonal.
   - With it, the starting points matter more (the smooth long-range plateau of
     the LL traps starts that used to bounce off the erratic tail), hence:
     log-uniform starting points in the theta bounds (Kriging, per-variable
     warps; uniform for the joint MLP), WarpKriging starts from `Random` like
     Kriging, and the restart criterion "no improvement" within the optimizer
     tolerance (#418).
   - Measured, 240 data sets (gauss, Branin / sin d 2–8 / Hartmann6, n 50–500),
     theta differing (> 1e-3 relative) across thread budgets 10 / 100 / 200 %:
     18 % without the jitter, 1.7 % with 1e-9 (1e-8: 2.1 %, 1e-10: 6.2 %);
     median test RMSE within 6 % of the no-jitter fits, except Branin n = 50
     (very smooth: 5e-4 → 0.058 median). The remaining divergences are
     iteration-limit paths on flat objectives (sin d = 4).
4. **Bindings do not set `OPENBLAS_NUM_THREADS`** (decided 2026-10-19): it would
   only remove the start-up transient of 6.2; documented instead
   (`OPENBLAS_NUM_THREADS` = physical cores or `OPENBLAS_THREAD_TIMEOUT=4` for short
   programs).
5. **Other BLAS**: MKL driven per thread since #445 (`mkl_set_num_threads_local`
   gives a real per-worker share); Accelerate (no thread count, only
   single / multi per thread from macOS 15: the multistart workers set it for
   themselves, #491), FlexiBLAS, BLIS — not driven, documented (FAQ).

## 9. Environment variables

The library reads no `LK_*` variable since 2.0 (#523): its settings are set by
their setters ([docs/Settings.md](../Settings.md)). This section lists the
variables of the runtimes (OpenMP, BLAS) and of the benchmarks.

| Variable | Read by | Effect |
|---|---|---|
| `LK_BENCH_WARMUP_MS` | benchmarks | busy-wait before measuring (300 ms, see 6.2) |
| `OMP_NUM_THREADS` | OpenMP runtime | caps the budget |
| `OPENBLAS_NUM_THREADS` | OpenBLAS at load | size of its thread pool; below the budget, kept by libKriging |
| `OPENBLAS_THREAD_TIMEOUT` | OpenBLAS at load | spin time of its idle threads |
| `MKL_NUM_THREADS` | MKL at load | its global count; below the budget, kept by libKriging |
| `VECLIB_MAXIMUM_THREADS` | Accelerate at load | its thread count for the whole process; not needed for multistart fits since macOS 15 (the workers set single-threaded mode themselves), still the way on macOS < 15 |
| `BLIS_NUM_THREADS`, `FLEXIBLAS_NUM_THREADS` | other BLAS | their own thread counts (not driven by libKriging) |
| `GOMP_SPINCOUNT`, `KMP_BLOCKTIME` | libgomp / libomp | spin of idle OpenMP threads |

## 10. Open items

- TSan sees the OpenMP loops only in the Clang + Archer job (`LK_TSAN_OPENMP`);
  the GCC / libgomp TSan job compiles them out (`LK_OMP_LOOPS`) (#420).
- Optional CI job running `bench-threads.sh` on a small grid, no threshold
  (runners are too noisy for pass / fail on timings) (#421).
- Other BLAS (FlexiBLAS, BLIS): sections 5 and 8, not driven (#422, closed: no
  measurement, no request). MKL driven since #445, checked in CI since T9;
  Accelerate: workers single-threaded since #491 (section 5).
- `kOmpMinRows` is 200 on Linux, MSVC on Windows (#476, measurements of #473 in
  `docs/dev/rationalization/Windows-results.md` on the `windows-session-1`
  branch) and Apple (#490, M4 measurements of #472); MinGW on Windows (Octave,
  R) keeps 800 until measured, and MKL on Windows is not measured (#511).
- Concurrent calls (3.1): Armadillo's RNG (WarpKriging warp initialization,
  subset-of-data selection) is global where Armadillo disables `thread_local`
  (MinGW, GCC on macOS); Accelerate's count not driven
  ([T6](rationalization/T6-thread-safety.md)).
- MKL after `fork()` with concurrent MKL work: `MKL_DISABLE_FAST_MM=1` (section 7, T9).
- OpenBLAS (builds without `USE_TLS`) after `fork()` with concurrent BLAS work: the child can
  hang in OpenBLAS's allocator lock, no workaround (section 7, #547).
- Linux CI on Xeon 6973P (OpenBLAS 0.3.20 `Cooperlake`, section 4): the Octave,
  R (`main.yml`) and coverage (`analysis.yml`) jobs failed the same way; every
  Linux job of these workflows now sets `OPENBLAS_CORETYPE=Haswell`; drop it with
  a newer OpenBLAS (#429). Faulty BLAS configurations and `linearalgebra_check`: FAQ.
