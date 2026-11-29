#ifndef LIBKRIGING_SRC_LIB_BLASTHREADS_HPP
#define LIBKRIGING_SRC_LIB_BLASTHREADS_HPP

// Private (not installed): OpenBLAS / MKL / OpenMP thread-count access, defined
// in Kriging.cpp (fork handlers, ThreadBudget.cpp).

#include <mutex>

namespace libKriging {
namespace detail {

/// OpenBLAS and OpenMP thread counts; 0 for a backend whose count cannot be
/// read (no openblas_get_num_threads, no OpenMP).
struct BlasThreadState {
  int blas = 0;
  int omp = 0;
};

/// Current OpenBLAS and OpenMP thread counts. Defined in Kriging.cpp.
BlasThreadState get_blas_threads();

/// Set the OpenBLAS and OpenMP thread counts (no-op for a backend without
/// openblas_set_num_threads). Defined in Kriging.cpp.
void set_blas_threads(unsigned int n);

/// Restore counts read by get_blas_threads() (0 entries are left untouched).
/// Defined in Kriging.cpp.
void restore_blas_threads(const BlasThreadState& s);

/// OpenBLAS thread count only (0 / no-op without openblas_*_num_threads); the
/// OpenMP ICV is left untouched. Defined in Kriging.cpp.
int get_openblas_threads();
void set_openblas_threads(int n);

/// Intel MKL / oneMKL thread count of the calling thread (MKL_Get_Max_Threads:
/// its thread-local count if set, else the global one, MKL_NUM_THREADS or the
/// physical cores), 0 without MKL. Defined in Kriging.cpp.
int get_mkl_threads();

/// Set the MKL thread count of the calling thread only
/// (MKL_Set_Num_Threads_Local; 0 = back to the global count) and return the
/// previous thread-local count (0: none was set); -1 without MKL. Thread-local:
/// each pool worker sets its own, without touching the other threads.
/// Defined in Kriging.cpp.
int set_mkl_threads_local(int n);

/// Set the global MKL thread count (MKL_Set_Num_Threads; threads without a
/// thread-local count), no-op without MKL or for n <= 0. For the fork child
/// handler (T6 / T9). Defined in Kriging.cpp.
void set_mkl_threads_global(int n);

/// Resolve the MKL entry points once (function-local statics on macOS /
/// Windows), so that a fork prepare handler never forks while another thread
/// initializes them (T6 / T9). Defined in Kriging.cpp.
void touch_mkl_entry_points();

/// Applies BLASSetThreading(single-threaded) to the calling thread on macOS 15+ (no-op elsewhere):
/// - in a fork() child, whatever the argument: the child handler sets it for the forking thread only
///   (Accelerate's mode is per thread), so each thread created later in the child (the multistart pool
///   workers) calls this first: in Accelerate's default mode its large BLAS / LAPACK calls use
///   libdispatch, which does not survive fork() without exec;
/// - for a worker of a pool with several workers (`pool_with_several_workers`): the workers already use
///   the cores, and Accelerate's own threads on top of them oversubscribe (Apple M4: multistart fits
///   ×1.5-1.9 faster, 3.5-4x less CPU, same optimum as VECLIB_MAXIMUM_THREADS=1; single-start fits
///   keep Accelerate's threads).
/// The calling thread only: the thread that called run_task_pool keeps its own mode. Defined in
/// Kriging.cpp.
void accelerate_single_thread_here(bool pool_with_several_workers = false);

/// Accelerate's mode of the calling thread for the duration of a top-level public call (#507):
/// accelerate_caller_single_enter() switches the calling thread to BLASSetThreading(single) and
/// returns a token, accelerate_caller_restore(token) puts back the mode it had. Token 0: nothing
/// was changed (no Accelerate threading API, or the thread was already single-threaded). Defined
/// in Kriging.cpp.
int accelerate_caller_single_enter();
void accelerate_caller_restore(int token);

/// Serializes arma::rcond (LinearAlgebra::rcond_chol). Also held by the fork
/// handlers, so that the child of a fork() made while another thread is in
/// rcond_chol does not inherit it locked. Defined in LinearAlgebra.cpp.
std::mutex& rcond_mutex();

}  // namespace detail
}  // namespace libKriging

#endif  // LIBKRIGING_SRC_LIB_BLASTHREADS_HPP
