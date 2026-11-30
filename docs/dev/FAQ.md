This page collects questions about libKriging development

# Armadillo uses `-fpic` in Rcpp and `-fPIC` in C++ code, is it important ?

 Options `-fpic` and `-fPIC` are about shared libraries, to generate position independent code. 
 Whether to use -fPIC or -fpic to generate position independent code is target-dependent. 
 The -fPIC choice always works, but may produce larger code than -fpic 
 (mnenomic to remember this is that PIC is in a larger case, so it may produce larger amounts of code). 
 Using -fpic option usually generates smaller and faster code, but will have platform-dependent limitations, 
 such as the number of globally visible symbols or the size of the code. 
 The linker will tell you whether it fits when you create the shared library. 
 When in doubt, choose -fPIC, because it always works.
 
 More info: http://tldp.org/HOWTO/Program-Library-HOWTO/shared-libraries.html

 
 
 
# How many threads does libKriging use?

 One setting, the thread budget, bounds all of them: by default the physical cores of the
 machine (in the process's CPU affinity, within a container's CPU quota). The starts of a
 multistart fit (`"BFGS10"`, ...) get it first, one start per thread; what remains goes to the
 BLAS and the OpenMP loops of each start. Change it with `Parallel::set_num_threads_percent(x)` or
 the environment variable `LK_NUM_THREADS_PERCENT=x` (x <= 1: a ratio, x > 1: a percentage of
 the cores, 0: 100 %); `Parallel::get_num_threads()` returns the resulting number of threads.

 | | set | read |
 |---|---|---|
 | C++ | `Parallel::set_num_threads_percent(50)` | `Parallel::get_num_threads()` |
 | Python | `lk.Parallel.set_num_threads_percent(50)` | `lk.Parallel.get_num_threads()` |
 | R | `parallel_set_num_threads_percent(50)` | `parallel_get_num_threads()` |
 | Octave | `Parallel.set_num_threads_percent(50)` | `Parallel.get_num_threads()` |
 | Julia | `jlibkriging.Parallel.set_num_threads_percent(50)` | `jlibkriging.Parallel.get_num_threads()` |

 (Before 2.0 these settings were also in `Optim`, R `optim_*`: moved to `Parallel`, #468.)
 `Parallel` also tells which BLAS is used and with how many threads
 (`blas_backend()`, `blas_num_threads()`), and sets the small-problem BLAS rule and the
 OpenMP threshold (`set_blas_threads_min_n`, `set_omp_min_rows`).

 An explicit limit is never exceeded: `OMP_NUM_THREADS` (or `omp_set_num_threads` in the calling
 thread) caps the whole budget, `OPENBLAS_NUM_THREADS` (or `MKL_NUM_THREADS`) the BLAS only.
 The BLAS thread count is driven for OpenBLAS (process-wide) and Intel MKL / oneMKL (per thread,
 `mkl_set_num_threads_local`): each start of a multistart then uses its share of the budget for
 its BLAS calls. Apple Accelerate has no thread count, only single / multi, per thread (macOS 15+):
 the workers of a multistart run it single-threaded by themselves (nothing to set; the caller's
 thread and single-start fits keep its threads; on
 macOS < 15, which has no such call, set `VECLIB_MAXIMUM_THREADS=1` before loading the library for
 multistart fits). FlexiBLAS and BLIS are not driven: with them each start of a multistart keeps the
 BLAS's own thread count (oversubscription when the BLAS is multithreaded); set
 `FLEXIBLAS_NUM_THREADS=1` or `BLIS_NUM_THREADS=1` before loading the library for multistart
 fits. If you run several fits at
 once yourself (Python `multiprocessing`, R PSOCK / `future` workers, MPI, a job array on one
 node), each process uses the whole machine by default: give each one its part, e.g.
 `set_num_threads_percent(1 / k)` for k concurrent processes, or `OPENBLAS_NUM_THREADS=1
 OMP_NUM_THREADS=1` for many. Children of a `fork()` (R `parallel::mclapply`) already start
 with 1 thread. Details and measurements: [parallel.md](parallel.md).

 Fits / predictions from several threads of one process (Python `ThreadPoolExecutor`, joblib
 threads, `std::thread`), each on its own model object, are supported: the running calls share
 the budget (each gets budget / number of running calls) and the BLAS thread count is restored
 when the last one ends. Set the `Optim` / `LinearAlgebra` settings before starting them, not
 while they run. Their results equal those of the same calls run one after the other, up to the
 rounding of the BLAS thread count (next question). `Random::reset_seed` applies to the
 calling thread only.

# Is a fit reproducible with a fixed seed?

 With a fixed seed (`Random::reset_seed`, 123 by default) the multistart starting points are
 always the same, and two fits on the same machine, with the same BLAS library and the same
 BLAS thread count, give bit-identical results. The `seed` of `simulate` / `update_simulate` does
 not change it: it reseeds the draws of the simulation only (up to 1.2.2 it also set the seed
 of the later fits, #471).

 This assumes a BLAS whose results do not change between two identical calls. Apple
 Accelerate's `dtrsm` does change on some chips (GitHub's Apple M2 Pro runners: another kernel,
 hence another rounding, from one call to the next, even single-threaded); since #507 the
 triangular solves with up to 8 right-hand sides use `dtrsv` on macOS, which did not change
 there. A wider solve, or another routine of the same BLAS that changes the same way, would
 break the guarantee again on such a machine.

 The result may change with the BLAS thread count (`OPENBLAS_NUM_THREADS`, the number of cores),
 the BLAS library or its version, or the CPU (OpenBLAS selects AVX2 / AVX-512 kernels at run
 time): a multithreaded BLAS splits its sums by thread, so the rounding of the objective and of
 its gradient changes, by ~1e-15 relative. The OpenMP thread count has no effect: the
 OpenMP loops (covariance matrix, log-likelihood gradient) write independent entries or sum in
 a fixed order. Note that OpenBLAS also reads `OMP_NUM_THREADS` when `OPENBLAS_NUM_THREADS` is
 not set, so that this variable may still change the BLAS thread count. The parallel and
 sequential paths of the gradient sum in the same order, so a build without OpenMP, a
 ThreadSanitizer build and every OS (whatever its threshold of parallel loops) give the same
 result for the same BLAS (with the vectorized gradients of #441; before, the order changed at
 n = 200 on Linux, 800 elsewhere and without OpenMP).

 These rounding differences stay at that level on a well-conditioned covariance matrix, but
 are amplified by its condition number: on noise-free, smooth data the optimum often lies
 at large `theta`, where `cond(R)` reaches 1e14 or more, the objective is then only known to
 ~1e-2 and L-BFGS-B may follow a different path and end at another local optimum, which is
 not necessarily as good: n = 40, d = 2, `"gauss"`, `"BFGS"` (cond(R) ~ 1e15 to 1e18) ends at
 log-likelihood 34.5 or 172.8 depending only on the summation order of the gradient.
 E.g. n = 500, d = 4, `y = sum(sin(3 x))`, `"BFGS20"`: log-likelihood 3376.32 with 1 BLAS thread,
 3375.68 with 2, 3375.63 with 4.

 Since the fixed Cholesky jitter (noise-free `gauss` and `matern5_2` fits), this mostly no longer
 changes the optimum: a small constant (1e-9 for `gauss`, 1e-10 for `matern5_2`) is added to the
 diagonal of the correlation matrix during the optimization, which keeps the objective smooth
 where `cond(R)` explodes; the model at the optimum is then factorized exactly and still
 interpolates. Across BLAS thread counts `theta` then differs only within the optimizer
 tolerance (~1e-8 relative, not bit-identical); on 240 noise-free test cases a different optimum
 was reached in 1.7 % of fits instead of 18 %. `LinearAlgebra::set_chol_jitter(0)` (or the
 environment variable `LK_CHOL_JITTER=0`) restores the former, exact objective; a fitted or
 saved model keeps the jitter it was fitted with. See [parallel.md](parallel.md) 8.6.

 To get the same result on several machines, set the same BLAS thread count everywhere (e.g.
 `OPENBLAS_NUM_THREADS=1`, at the cost of speed) and use the same BLAS build; a nugget or noise
 model, or tighter `theta` bounds, also reduce the sensitivity.

# Are my BLAS / LAPACK results correct? (`linearalgebra_check`)

 Some BLAS builds give wrong results on some CPUs, without any error message: fits then fail
 with "Exceed max numerical nugget", or return NaN or nonsense. `LinearAlgebra::check()` (C++),
 `linearalgebra_check()` in every binding (Python `pylibkriging.linearalgebra_check()` dict, R
 `linearalgebra_check()` list, Octave / MATLAB `[ok, backend, report] = linearalgebra_check()`,
 Julia `linearalgebra_check()` named tuple) calls, in a fraction of a second, the `LinearAlgebra` routines libKriging relies on
 (`crossprod`, `diagABA`, `safe_chol_lower`, `chol_upper`, `solve_lower` / `solve_upper` /
 `rsolve_upper`, `solve`, `inv_sympd`, `rcond_chol`, `qr_econ`, `woodbury_solve`, `eig_sym`) and
 compares each result with an oracle computed in long double without the BLAS, so that it works
 the same with any BLAS: OpenBLAS, MKL, Apple Accelerate, BLIS, FlexiBLAS, the reference BLAS.
 The backend is detected, not chosen. It runs once from the calling thread, then from
 concurrent threads as the multistart fits do (`eig_sym`, used by `simulate` only, from one
 thread). It returns `ok`, the backend identification (the library libKriging's `dgemm` is bound to, plus OpenBLAS configuration and kernels, MKL
 version and threading layer, FlexiBLAS backend when available) and a report, with the
 workaround of a known faulty BLAS.

 Known faulty configurations ([#429](https://github.com/libKriging/libKriging/issues/429)),
 all fixed by an environment variable set **before** the process starts (it is read when the
 BLAS is loaded) or by another BLAS:

 | BLAS | Faulty | Workaround |
 |---|---|---|
 | OpenBLAS 0.3.20 `DYNAMIC_ARCH` (Ubuntu 22.04) | `Cooperlake` kernels: Intel Sapphire Rapids, Granite Rapids (Xeon 6), Cooper Lake; any CPU with avx512_bf16 when `OPENBLAS_CORETYPE` holds a value 0.3.20 does not know | `OPENBLAS_CORETYPE=SkylakeX`, or OpenBLAS >= 0.3.21 |
 | OpenBLAS 0.3.19 `DYNAMIC_ARCH` | `Cooperlake` and `SkylakeX` kernels | `OPENBLAS_CORETYPE=Haswell`, or OpenBLAS >= 0.3.21 |
 | MKL 2020 (Ubuntu 22.04 `intel-mkl`) | default Intel threading layer next to the GNU OpenMP runtime of libKriging: NaN or crashes | `MKL_THREADING_LAYER=GNU` (or `SEQUENTIAL`), or a recent MKL |

 Correct in the same tests: OpenBLAS 0.3.18, 0.3.21, 0.3.26, 0.3.34, the reference BLAS,
 BLIS 0.8 / 0.9, MKL 2026. Note that the bundled Armadillo picks its BLAS when libKriging is
 configured (FlexiBLAS, then MKL, then OpenBLAS, then `libblas`): installing MKL before building
 libKriging makes it use MKL.
