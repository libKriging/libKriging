#' Global settings of the optimizer
#'
#' Process-wide settings of libKriging's hyperparameter optimizer, the same as
#' the \code{Optim} static methods of the Python, Octave / MATLAB and Julia
#' bindings (\code{optim_<name>} in R for \code{Optim.<name>}). Set them before
#' fitting: changing one while a fit runs in another thread is a data race.
#' They start at their built-in defaults and are changed by the setters only:
#' the \code{LK_*} environment variables are ignored since 2.0
#' (docs/Settings.md). The thread settings are \code{parallel_*} (moved
#' from \code{optim_*} in 2.0).
#'
#' @name optim_settings
#' @param reparametrize \code{TRUE} to optimize the ranges on the
#'   reparametrized (log) scale.
#' @param theta_lower_factor Factor of the data-driven lower bound of the
#'   ranges.
#' @param theta_upper_factor Factor of the data-driven upper bound of the
#'   ranges.
#' @param flat_start_correlation Mean nearest-neighbour correlation below
#'   which a random start (flat objective) is moved along \code{log(theta)}
#'   towards the upper bound; \code{0} off.
#' @param variogram_bounds_heuristic \code{TRUE} to use the variogram-slope
#'   heuristic for the range bounds.
#' @param theta_upper_limit_factor Limit, as a factor of
#'   \code{theta_upper_factor}'s bound, up to which a range stuck at its upper
#'   bound gets that bound extended; a value \code{<= theta_upper_factor} is
#'   off.
#' @param l Log level of the optimizer (\code{0} none to \code{5} trace).
#' @param max_restart Restarts of one optimizer start converging to a bound or
#'   to a worse objective, and resumes of a start stopped with a large
#'   gradient; \code{0} no restart.
#' @param max_iteration Maximum number of iterations of the optimizer.
#' @param gradient_tolerance Convergence tolerance on the gradient.
#' @param objective_rel_tolerance Convergence tolerance on the relative change
#'   of the objective.
#' @return The getters return the current value; the setters return
#'   \code{NULL} invisibly.
#' @examples
#' optim_set_max_restart(5)
#' optim_get_max_restart()
#' optim_set_max_restart(10)
NULL

#' Global settings of the Cholesky factorizations
#'
#' Process-wide settings of libKriging's Cholesky factorizations, the same as
#' the \code{LinearAlgebra} static methods of the Python, Octave / MATLAB and
#' Julia bindings (\code{linalg_<name>} in R for \code{LinearAlgebra.<name>}).
#' \code{linalg_set_chol_jitter}: fixed jitter of noise-free fits, \code{< 0}
#' automatic per kernel (default), \code{0} disabled, \code{> 0} this value.
#' \code{linalg_set_num_nugget}: numerical nugget of the fallback factorization.
#' \code{linalg_set_chol_warning}: warn when the fallback adds that nugget.
#' \code{linalg_check_chol_rcond}: check the reciprocal condition number of the
#' factorizations.
#' Iterative method (\code{method = "iterative(rank)"}):
#' \code{linalg_set_cg_warning}: warn when a conjugate-gradient solve stops
#' before its tolerance; \code{linalg_set_cg_auto_precond}: automatic Nystrom
#' preconditioner of the iterative predictor (default \code{TRUE}), kept when it
#' captures at least the fraction \code{linalg_set_cg_auto_precond_min_captured}
#' of the trace of the correlation matrix (in [0, 1], default 0.5);
#' \code{linalg_set_iterative_dense_max_mb}: host-memory budget (MiB) of the
#' dense correlation matrix, \code{0} matrix-free (default 6144).
#'
#' @name linalg_settings
#' @param nugget Numerical nugget added by the fallback factorization.
#' @param jitter Fixed jitter of noise-free fits: \code{< 0} automatic per
#'   kernel, \code{0} disabled, \code{> 0} this value.
#' @param cr \code{TRUE} to check the reciprocal condition number of the
#'   factorizations.
#' @param warn \code{TRUE} to warn when the fallback adds the numerical nugget
#'   (\code{linalg_set_chol_warning}) or when a conjugate-gradient solve stops
#'   before its tolerance (\code{linalg_set_cg_warning}).
#' @param on \code{TRUE} to use the automatic preconditioner.
#' @param fraction Fraction of the trace, in [0, 1].
#' @param mb Host-memory budget in MiB, \code{0} matrix-free.
#' @return The getters return the current value; the setters return
#'   \code{NULL} invisibly.
#' @examples
#' linalg_get_chol_jitter()
NULL

#' Thread budget of the library and its distribution
#'
#' Process-wide thread settings of libKriging, the same as the \code{Parallel}
#' static methods of the Python, Octave / MATLAB and Julia bindings
#' (\code{parallel_<name>} in R for \code{Parallel.<name>}); see
#' docs/dev/parallel.md. One budget bounds the multistart workers, the OpenMP
#' loops and the BLAS threads together; the other settings only shape how it is
#' distributed (these settings were also \code{optim_*} before 2.0). Set
#' them before the calls.
#'
#' \code{parallel_set_num_threads_percent(x)}: share of the physical cores,
#' \code{x <= 1} a ratio, \code{x > 1} a percentage, \code{0} automatic
#' (100 \%); \code{parallel_get_num_threads()} the resulting number of threads.
#' \code{parallel_set_thread_pool_size}: multistart workers (0 automatic).
#' \code{parallel_set_blas_threads_min_n}: small-problem BLAS rule (-1
#' automatic, 0 off, n > 0 threshold). \code{parallel_set_omp_min_rows}: rows
#' from which the covariance / gradient loops run on OpenMP threads.
#' \code{parallel_blas_backend()}, \code{parallel_blas_num_threads()},
#' \code{parallel_omp_enabled()}: read only, the state of each level.
#' Socket workers (\code{parallel::makeCluster(type = "PSOCK")},
#' \code{future::multisession}) each use the whole budget: give k workers
#' \code{1 / k} each. Forked children (\code{parallel::mclapply}) start with
#' one thread.
#'
#' @name parallel_settings
#' @param percent Share of the physical cores: \code{<= 1} a ratio,
#'   \code{> 1} a percentage, \code{0} automatic.
#' @param pool_size Number of multistart workers, \code{0} automatic.
#' @param delay_ms Stagger of the multistart workers: the first start of
#'   worker k waits k times this, in milliseconds (\code{>= 0}).
#' @param min_n Small-problem BLAS rule: \code{-1} automatic, \code{0} off,
#'   \code{n > 0} threshold.
#' @param n Number of rows from which the covariance / gradient loops run on
#'   OpenMP threads.
#' @return The getters return the current value; the setters return
#'   \code{NULL} invisibly.
#' @examples
#' parallel_set_num_threads_percent(0.5)
#' parallel_get_num_threads()
#' parallel_blas_backend()
#' parallel_set_num_threads_percent(0)
NULL

#' GPU backend of the iterative method
#'
#' Process-wide settings of the GPU acceleration of \code{method =
#' "iterative(rank)"}, the same as the \code{Gpu} static methods of the Python,
#' Octave / MATLAB and Julia bindings (\code{gpu_<name>} in R for
#' \code{Gpu.<name>}). The default (CRAN) package is CPU only: no backend is
#' compiled in and the settings have no effect; the "-gpu" source package is
#' built with the backends found on the installing machine.
#'
#' \code{gpu_compiled_backends()}, \code{gpu_available()},
#' \code{gpu_active_backend()}: read only (\code{"none"} on the CPU path).
#' \code{gpu_set_enabled}: use the GPU when available (default \code{TRUE}).
#' \code{gpu_set_dense_max_mb}:
#' device-memory budget (MiB) of the dense correlation matrix, \code{0}
#' matrix-free. \code{gpu_set_mixed_precision}: TF32 / fp32 products (CUDA).
#' \code{gpu_set_verbose}: diagnostic of each GPU CG call.
#' \code{gpu_set_cublas_library}: name or path of the cuBLAS library loaded by the
#' CUDA backend, tried before the default names (default \code{""}); to call before
#' any other use of the backend, which loads it once.
#'
#' @name gpu_settings
#' @param enabled \code{TRUE} to use the GPU when available.
#' @param mb Device-memory budget in MiB, \code{0} matrix-free.
#' @param on \code{TRUE} to turn the option on.
#' @param library Name or path of the cuBLAS library, \code{""} default names.
#' @return The getters return the current value; the setters return
#'   \code{NULL} invisibly.
#' @examples
#' gpu_compiled_backends()
#' gpu_active_backend()
NULL
