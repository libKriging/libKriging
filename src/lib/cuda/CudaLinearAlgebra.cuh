#ifndef LIBKRIGING_SRC_LIB_CUDA_CUDALINEARALGEBRA_CUH
#define LIBKRIGING_SRC_LIB_CUDA_CUDALINEARALGEBRA_CUH

// Only compiled/declared when the project is configured with
// -DENABLE_CUDA_CG=ON (see root CMakeLists.txt). Kept behind this
// macro so a default (non-CUDA) build never sees CUDA types/symbols, and
// LIBKRIGING_USE_CUDA_CG is only ever defined by CMake, never
// auto-detected at configure time.
#ifdef LIBKRIGING_USE_CUDA_CG

#include "libKriging/utils/lk_armadillo.hpp"

#include <string>

#include "libKriging/libKriging_exports.h"

// GPU counterpart of LinearAlgebra::conjugateGradient, scoped to the
// matrix-free R*v matvec used by the CG method (Kriging::_logLikelihoodCG)
// and predictCG (KrigingImpl::predictCG_impl). R is never
// materialized on the GPU either -- see CudaLinearAlgebra.cu's rmul_kernel --
// matching the CPU path's O(n) memory invariant. Covers the SLQ
// log-determinant matvec, the dR/dtheta trace matvec, and the optional
// Nystrom/Woodbury CG preconditioner; callers fall back to
// LinearAlgebra::conjugateGradient only for an unsupported covType.
namespace LinearAlgebraCuda {

// True iff a CUDA device was found at runtime (lazy-initialized, cached).
// Independent of the compile-time flag: a build compiled with CUDA support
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
// still active (hadn't reached tol) when the loop hit max_iter -- read back
// from the per-column d_active device array kept for the "any active?"
// poll, same convergence contract/reporting as
// LinearAlgebra::conjugateGradientBatched (see cgNonConvergenceWarning).
//
// tol is PER-COLUMN (length B.n_cols): each column freezes independently
// once it reaches ITS OWN tol[c], letting a caller fuse right-hand-side
// groups that need different tolerances (e.g. Kriging.cpp's mBCG fusion of
// [F|y|probes] -- F/y want the tighter cg_tol, probes want the looser
// probes_cg_tol) into ONE Krylov pass instead of a separate call per group.
//
// X0, when non-null, seeds every column's initial iterate instead of the
// default x0=0 (must be n x B.n_cols) -- GPU counterpart of
// LinearAlgebra::conjugateGradientBatched's X0; see that one's doc comment
// for the rationale and Kriging::updateCG for the caller.
LIBKRIGING_EXPORT arma::mat conjugateGradient(const arma::mat& Xt,
                                              const arma::vec& theta,
                                              const std::string& covType,
                                              const arma::mat& B,
                                              arma::uword max_iter,
                                              const arma::vec& tol,
                                              const arma::mat& precU = arma::mat(),
                                              const arma::vec& precDinv = arma::vec(),
                                              const arma::mat& precMcholLower = arma::mat(),
                                              arma::uword* n_unconverged_out = nullptr,
                                              const arma::mat* X0 = nullptr,
                                              double diag = 0.0);

// Scalar-tol convenience overload for the common case (every column shares
// one tolerance) -- broadcasts into the per-column vector above.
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

// Stochastic Lanczos Quadrature log-determinant estimate for R(Xt,theta),
// device-resident: unlike calling LinearAlgebra::stochasticLogDetBatched
// with rmulBatched as its AmulBatched callback (every Lanczos step then
// uploads that step's probe vectors, computes R*V, and downloads the
// result so the host can do the next step's reorthogonalization/dot
// products in Armadillo before uploading again), this keeps EVERY probe's
// entire Krylov history resident on the device for the whole recurrence --
// the matvec, the dot products, the full reorthogonalization (as two
// cublasDgemmStridedBatched calls against that history) and the per-step
// bookkeeping all run without leaving the GPU. Only nprobe*lanczos_steps
// scalars (alpha/beta) come back to the host, once, after the last step,
// for the final small tridiagonal eigendecompositions (still done on host
// via arma::eig_sym -- O(nprobe*lanczos_steps^2), not worth porting).
// Same estimator, same fixed-seed probes, same full-reorthogonalization
// numerics as the CPU/ping-pong version -- this is a performance-only
// rewrite, not an algorithm change (see tests/KrigingCGTest.cpp for
// the cross-check against the ping-pong path).
//
// UNPRECONDITIONED ONLY: does not accept a Woodbury-whitened operator.
// Kriging.cpp falls back to the CPU-orchestrated
// LinearAlgebra::stochasticLogDetBatched (with this namespace's rmulBatched
// as AmulBatched, whitened by WoodburyFactorization::whitenL/whitenLt on
// the host in between) when a Nystrom preconditioner is active -- which
// defaults to off (m_cg_precond_rank = 0), so this covers the
// common case; porting the preconditioned path is future work if the
// default ever changes.
LIBKRIGING_EXPORT double stochasticLogDetBatched(const arma::mat& Xt,
                                                  const arma::vec& theta,
                                                  const std::string& covType,
                                                  arma::uword lanczos_steps,
                                                  const arma::mat& probes,
                                                  double diag = 0.0);

}  // namespace LinearAlgebraCuda

#endif  // LIBKRIGING_USE_CUDA_CG

#endif  // LIBKRIGING_SRC_LIB_CUDA_CUDALINEARALGEBRA_CUH
