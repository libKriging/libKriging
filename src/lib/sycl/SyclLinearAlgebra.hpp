// UNVERIFIED SYCL / Intel oneAPI port of src/lib/cuda/CudaLinearAlgebra.cuh
// -- see the CUDA header for the design rationale and
// src/lib/hip/HipLinearAlgebra.hpp for the 'this was never compiled or
// run' caveat that applies here too (no oneAPI toolchain / Intel GPU).
// Same public API as LinearAlgebraCuda / LinearAlgebraHip.
#ifndef LIBKRIGING_SRC_LIB_SYCL_SYCLLINEARALGEBRA_HPP
#define LIBKRIGING_SRC_LIB_SYCL_SYCLLINEARALGEBRA_HPP

// Only compiled/declared when the project is configured with
// -DENABLE_SYCL_CG=ON (see root CMakeLists.txt). Kept behind this
// macro so a default (non-CUDA) build never sees CUDA types/symbols, and
// LIBKRIGING_USE_SYCL_CG is only ever defined by CMake, never
// auto-detected at configure time.
#ifdef LIBKRIGING_USE_SYCL_CG

#include "libKriging/utils/lk_armadillo.hpp"

#include <string>

#include "libKriging/libKriging_exports.h"

// GPU counterpart of LinearAlgebra::conjugateGradient, scoped to the
// matrix-free R*v matvec used by the CG method (Kriging::_logLikelihoodCG)
// and predictCG (KrigingImpl::predictCG_impl). R is never
// materialized on the GPU either -- see SyclLinearAlgebraKernel.cpp's rmul kernel --
// matching the CPU path's O(n) memory invariant. Covers the SLQ
// log-determinant matvec, the dR/dtheta trace matvec, and the optional
// Nystrom/Woodbury CG preconditioner; callers fall back to
// LinearAlgebra::conjugateGradient only for an unsupported covType.
namespace LinearAlgebraSycl {

// True iff a SYCL GPU was found at runtime (lazy-initialized, cached).
// Independent of the compile-time flag: a build compiled with SYCL support
// can still run on a machine with no GPU, in which case this is false and
// callers must fall back to the CPU path.
LIBKRIGING_EXPORT bool available();

// Runtime on/off switch, defaulting to available(). Exists so the same
// binary can compare CPU vs GPU (e.g. in a benchmark) without recompiling.
LIBKRIGING_EXPORT bool enabled();
LIBKRIGING_EXPORT void set_enabled(bool value);

// Covariance kernels with a device-side implementation (see
// CudaLinearAlgebra.cu): "gauss", "exp", "matern3_2", "matern5_2".
LIBKRIGING_EXPORT bool supports(const std::string& covType);

// Matrix-free CG solve of R(Xt,theta)*Y = B (R = correlation matrix implied
// by Xt (d x n, one point per column), theta and covType). Solves every
// column of B in lockstep -- one batched matvec + a couple of batched
// reductions per iteration cover all columns at once (see
// CudaLinearAlgebraKernel.cu), rather than looping one column at a time --
// with the whole CG loop running on the GPU (single upload of Xt/theta/B,
// single download of the result, no host<->device round trip per
// iteration beyond the small per-column scalars CG's convergence check
// needs). A column that converges before others is frozen (its
// contribution to further updates zeroed) rather than dropped, since a
// batched launch can't cheaply shrink its own column count mid-loop. Same
// convergence contract as LinearAlgebra::conjugateGradient (relative
// residual < tol or max_iter iterations, periodic exact-residual restart).
// When precU is non-empty, runs PRECONDITIONED CG with the Nystrom/Woodbury
// preconditioner z = precDinv .* (r - precU M^-1 precU^T (precDinv .* r)),
// M = precMcholLower precMcholLower^T -- pass the factors straight from a
// LinearAlgebra::WoodburyFactorization (U(), Dinv(), McholLower()) so the
// GPU apply is bit-for-bit the same preconditioner as the CPU path.
// The solved operator is R + diag I (rmulBatched is R alone).
// n_unconverged_out, when non-null, receives how many of B's columns were
// still active when the loop hit max_iter -- see
// CudaLinearAlgebra.cuh's matching parameter.
//
// X0 exists for signature parity with LinearAlgebraCuda::conjugateGradient
// (so the shared LK_CG_GPU_BIND macro in Kriging.cpp compiles against
// whichever GPU backend is enabled) but is NOT YET honored here -- accepted
// and ignored, same effective behavior as x0=0 always. No SYCL hardware was
// available to validate a real port of CudaLinearAlgebra.cpp's warm-start
// preamble when this parameter was added; that CUDA implementation is the
// reference to port.
LIBKRIGING_EXPORT arma::mat conjugateGradient(const arma::mat& Xt,
                                              const arma::vec& theta,
                                              const std::string& covType,
                                              const arma::mat& B,
                                              arma::uword max_iter,
                                              double tol = 1e-8,
                                              const arma::mat& precU = arma::mat(),
                                              const arma::vec& precDinv = arma::vec(),
                                              const arma::mat& precMcholLower = arma::mat(),
                                              arma::uword* n_unconverged_out = nullptr,
                                              const arma::mat* X0 = nullptr,
                                              double diag = 0.0);

// Batched matrix-free matvec: returns R(Xt,theta) * V (V is n x ncols,
// column-major; result n x ncols) in ONE device launch covering every
// column, R never materialized -- the same lk_cuda_rmul_batched kernel the
// CG loop uses, exposed for callers that need R*V outside a CG solve
// (Stochastic Lanczos Quadrature log-determinant, Hutchinson trace). Xt is
// uploaded once per call; the O(n*ncols) result is the only download.
// Falls back to the caller's CPU path when covType is unsupported (same
// contract as conjugateGradient) -- callers must check supports() first.
LIBKRIGING_EXPORT arma::mat rmulBatched(const arma::mat& Xt,
                                        const arma::vec& theta,
                                        const std::string& covType,
                                        const arma::mat& V);

// Batched d(R)/d(theta) . V for the Hutchinson gradient trace: returns an
// n x (dimX * V.n_cols) matrix whose column-c block [c*dimX, (c+1)*dimX)
// is d(R)/d(theta) . V[:,c] (n x dimX), matching
// Kriging::_logLikelihoodCG's CPU dRmul_all. Requires dimX <= 32 and
// a device-supported covType (callers check supports() / dimX first).
LIBKRIGING_EXPORT arma::mat dRmulBatched(const arma::mat& Xt,
                                         const arma::vec& theta,
                                         const std::string& covType,
                                         const arma::mat& V);

// Largest ARD dimension dRmulBatched supports (mirrors LK_CUDA_MAX_DIMX in
// the kernel TU).
constexpr int kMaxDimX = 32;

}  // namespace LinearAlgebraSycl

#endif  // LIBKRIGING_USE_SYCL_CG

#endif  // LIBKRIGING_SRC_LIB_SYCL_SYCLLINEARALGEBRA_HPP
