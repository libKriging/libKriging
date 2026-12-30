#ifndef LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_GPU_HPP
#define LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_GPU_HPP

#include <string>

#include "libKriging/libKriging_exports.h"

// GPU acceleration of the iterative method (method "iterative(rank)": CG
// solves, SLQ log-determinant, Hutchinson gradient of fit / predict / update).
// Always compiled: in a build without a GPU backend (the default, CPU-only
// packages) the queries report "" / "none" / false and the settings have no
// effect, so every binding exposes the same calls whatever the build.
//
// Backends, in the dispatch order: CUDA > HIP > SYCL > Metal. A backend is
// available when it is compiled in and finds a usable device at run time
// (CUDA: and a loadable cuBLAS).
//
// Process-wide, configuration-before-use as Parallel's settings
// (Parallel.hpp): set them before the calls, not while calls run in other
// threads. No environment variable is read (docs/Settings.md).
class Gpu {
 public:
  // --- read only
  /// Comma-separated GPU backends compiled into this build ("cuda", "hip",
  /// "sycl", "metal"), "" when none.
  LIBKRIGING_EXPORT static std::string compiled_backends();
  /// True when a compiled-in backend found a usable device.
  LIBKRIGING_EXPORT static bool available();
  /// Backend the iterative method dispatches to ("cuda", "hip", "sycl",
  /// "metal"), "none" for the CPU path.
  LIBKRIGING_EXPORT static std::string active_backend();

  // --- settings
  /// Use the GPU when available (default true). Enabling without a usable
  /// device keeps the CPU path: a call never fails because of a missing GPU.
  LIBKRIGING_EXPORT static void set_enabled(bool enabled);
  LIBKRIGING_EXPORT static bool get_enabled();
  /// Device-memory budget, in MiB, of the dense correlation matrix kept on the
  /// device (one matrix product per CG iteration instead of a covariance
  /// evaluation per pair); 0 forces the matrix-free kernels. Default 4096.
  LIBKRIGING_EXPORT static void set_dense_max_mb(int mb);
  LIBKRIGING_EXPORT static int get_dense_max_mb();
  /// Mixed precision (TF32 / fp32 products, fp64 correction) of the dense CG
  /// products, CUDA only. Default false.
  LIBKRIGING_EXPORT static void set_mixed_precision(bool on);
  LIBKRIGING_EXPORT static bool get_mixed_precision();
  /// Diagnostic of each GPU CG call (iterations used, columns not converged)
  /// on stderr. Default false.
  LIBKRIGING_EXPORT static void set_verbose(bool on);
  LIBKRIGING_EXPORT static bool get_verbose();
  /// cuBLAS library loaded by the CUDA backend: full path or file name, tried
  /// before the default names. Default "" (default names only). cuBLAS is loaded
  /// once, at the first query or use of the backend (available(),
  /// active_backend(), an iterative fit...): changing it afterwards throws.
  LIBKRIGING_EXPORT static void set_cublas_library(const std::string& library);
  LIBKRIGING_EXPORT static std::string get_cublas_library();
};

namespace libKriging {
namespace gpu {
// Initial on / off state of a backend whose device availability is
// `device_available`: Gpu::get_enabled() && device_available. Used by the
// backends (src/lib/cuda, hip, sycl, metal) on their first call.
LIBKRIGING_EXPORT bool default_enabled(bool device_available);
// Gpu::get_cublas_library(), frozen from this call on: used by the CUDA backend
// when it loads cuBLAS.
std::string cublas_library_to_load();
}  // namespace gpu
}  // namespace libKriging

#endif  // LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_GPU_HPP
