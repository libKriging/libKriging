#include "libKriging/Gpu.hpp"

#include "cuda/CudaLinearAlgebra.cuh"    // no-op unless built with -DENABLE_CUDA_ITERATIVE=ON
#include "hip/HipLinearAlgebra.hpp"      // no-op unless built with -DENABLE_HIP_ITERATIVE=ON
#include "metal/MetalLinearAlgebra.hpp"  // no-op unless built with -DENABLE_METAL_ITERATIVE=ON
#include "sycl/SyclLinearAlgebra.hpp"    // no-op unless built with -DENABLE_SYCL_ITERATIVE=ON

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {
// Settings: relaxed atomics, configuration-before-use, as Parallel's settings.
std::atomic<bool> g_enabled{true};
std::atomic<int> g_dense_max_mb{4096};
std::atomic<bool> g_mixed_precision{false};
std::atomic<bool> g_verbose{false};
// Name or path of the cuBLAS library, "": default names. Frozen once the CUDA
// backend has tried to load it (done once per process).
std::mutex g_cublas_mutex;
std::string g_cublas_library;
bool g_cublas_requested = false;
}  // namespace

LIBKRIGING_EXPORT std::string Gpu::compiled_backends() {
  std::string out;
  auto add = [&out](const char* name) {
    if (!out.empty())
      out += ",";
    out += name;
  };
#ifdef LIBKRIGING_USE_CUDA_ITERATIVE
  add("cuda");
#endif
#ifdef LIBKRIGING_USE_HIP_ITERATIVE
  add("hip");
#endif
#ifdef LIBKRIGING_USE_SYCL_ITERATIVE
  add("sycl");
#endif
#ifdef LIBKRIGING_USE_METAL_ITERATIVE
  add("metal");
#endif
  (void)add;
  return out;
}

LIBKRIGING_EXPORT bool Gpu::available() {
#ifdef LIBKRIGING_USE_CUDA_ITERATIVE
  if (LinearAlgebraCuda::available())
    return true;
#endif
#ifdef LIBKRIGING_USE_HIP_ITERATIVE
  if (LinearAlgebraHip::available())
    return true;
#endif
#ifdef LIBKRIGING_USE_SYCL_ITERATIVE
  if (LinearAlgebraSycl::available())
    return true;
#endif
#ifdef LIBKRIGING_USE_METAL_ITERATIVE
  if (LinearAlgebraMetal::available())
    return true;
#endif
  return false;
}

LIBKRIGING_EXPORT std::string Gpu::active_backend() {
#ifdef LIBKRIGING_USE_CUDA_ITERATIVE
  if (LinearAlgebraCuda::enabled())
    return "cuda";
#endif
#ifdef LIBKRIGING_USE_HIP_ITERATIVE
  if (LinearAlgebraHip::enabled())
    return "hip";
#endif
#ifdef LIBKRIGING_USE_SYCL_ITERATIVE
  if (LinearAlgebraSycl::enabled())
    return "sycl";
#endif
#ifdef LIBKRIGING_USE_METAL_ITERATIVE
  if (LinearAlgebraMetal::enabled())
    return "metal";
#endif
  return "none";
}

LIBKRIGING_EXPORT void Gpu::set_enabled(bool enabled) {
  g_enabled.store(enabled, std::memory_order_relaxed);
#ifdef LIBKRIGING_USE_CUDA_ITERATIVE
  LinearAlgebraCuda::set_enabled(enabled && LinearAlgebraCuda::available());
#endif
#ifdef LIBKRIGING_USE_HIP_ITERATIVE
  LinearAlgebraHip::set_enabled(enabled && LinearAlgebraHip::available());
#endif
#ifdef LIBKRIGING_USE_SYCL_ITERATIVE
  LinearAlgebraSycl::set_enabled(enabled && LinearAlgebraSycl::available());
#endif
#ifdef LIBKRIGING_USE_METAL_ITERATIVE
  LinearAlgebraMetal::set_enabled(enabled && LinearAlgebraMetal::available());
#endif
}

LIBKRIGING_EXPORT bool Gpu::get_enabled() {
  return g_enabled.load(std::memory_order_relaxed);
}

LIBKRIGING_EXPORT void Gpu::set_dense_max_mb(int mb) {
  if (mb < 0)
    throw std::invalid_argument("Gpu::set_dense_max_mb: expected mb >= 0");
  g_dense_max_mb.store(mb, std::memory_order_relaxed);
}

LIBKRIGING_EXPORT int Gpu::get_dense_max_mb() {
  return g_dense_max_mb.load(std::memory_order_relaxed);
}

LIBKRIGING_EXPORT void Gpu::set_mixed_precision(bool on) {
  g_mixed_precision.store(on, std::memory_order_relaxed);
}

LIBKRIGING_EXPORT bool Gpu::get_mixed_precision() {
  return g_mixed_precision.load(std::memory_order_relaxed);
}

LIBKRIGING_EXPORT void Gpu::set_verbose(bool on) {
  g_verbose.store(on, std::memory_order_relaxed);
}

LIBKRIGING_EXPORT bool Gpu::get_verbose() {
  return g_verbose.load(std::memory_order_relaxed);
}

LIBKRIGING_EXPORT void Gpu::set_cublas_library(const std::string& library) {
  std::lock_guard<std::mutex> lock(g_cublas_mutex);
  if (g_cublas_requested && library != g_cublas_library)
    throw std::runtime_error(
        "Gpu::set_cublas_library: cuBLAS is loaded once per process and its loading was already attempted; set the "
        "library before any other use of the GPU backend");
  g_cublas_library = library;
}

LIBKRIGING_EXPORT std::string Gpu::get_cublas_library() {
  std::lock_guard<std::mutex> lock(g_cublas_mutex);
  return g_cublas_library;
}

namespace libKriging {
namespace gpu {
std::string cublas_library_to_load() {
  std::lock_guard<std::mutex> lock(g_cublas_mutex);
  g_cublas_requested = true;
  return g_cublas_library;
}

LIBKRIGING_EXPORT bool default_enabled(bool device_available) {
  return device_available && Gpu::get_enabled();
}
}  // namespace gpu
}  // namespace libKriging
