#ifndef LIBKRIGING_SRC_LIB_CGINTERNALS_HPP
#define LIBKRIGING_SRC_LIB_CGINTERNALS_HPP
// Private (not installed): state shared by the callers of the CG method.

#include <mutex>
#include <string>

namespace libKriging {
namespace detail {

/// Number of CGWarningSilence alive in this thread (LinearAlgebra.cpp)
int& cg_warning_silence();

/// No non-convergence message from the CG solves of this thread in its scope:
/// fit and predict run many solves and report them in one message.
struct CGWarningSilence {
  CGWarningSilence() { ++cg_warning_silence(); }
  ~CGWarningSilence() { --cg_warning_silence(); }
  CGWarningSilence(const CGWarningSilence&) = delete;
  CGWarningSilence& operator=(const CGWarningSilence&) = delete;
};

/// Held by a likelihood evaluation or a predict during its use of a GPU
/// backend. The backends are not reentrant (one cached R, one queue), and two
/// evaluations interleaved at different theta would rebuild R at each product.
std::mutex& gpu_backend_mutex();

/// True when the CG method runs on a GPU for this kernel (KrigingImpl.cpp)
bool cg_on_gpu(const std::string& covType, bool preconditioned);

}  // namespace detail
}  // namespace libKriging

#endif  // LIBKRIGING_SRC_LIB_CGINTERNALS_HPP
