#ifndef LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_LINEARALGEBRA_HPP
#define LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_LINEARALGEBRA_HPP

#include <functional>
#include <string>
#include <vector>
#include "libKriging/utils/lk_armadillo.hpp"

#include "libKriging/libKriging_exports.h"

// Settings (num_nugget, chol_jitter, ...): process-wide, configuration-before-use
// as Optim's (Optim.hpp).
class LinearAlgebra {
 public:
  static arma::solve_opts::opts default_solve_opts;

  static double num_nugget;
  LIBKRIGING_EXPORT static void set_num_nugget(double nugget);
  LIBKRIGING_EXPORT static double get_num_nugget();

  // Fixed jitter added to the diagonal of the training correlation matrix of a
  // noise-free Kriging fit, before every Cholesky of the optimization. It keeps
  // the objective a continuous function of theta in the near-singular region of smooth kernels,
  // where the stepwise num_nugget fallback of safe_chol_lower otherwise makes the
  // fit depend on the rounding (BLAS thread count, BLAS build, CPU):
  // docs/dev/parallel.md 8.6.
  //   x < 0: automatic (default): kernel_chol_jitter(kernel)
  //   x = 0: disabled (former behaviour)
  //   x > 0: this value for every kernel
  static double chol_jitter;
  LIBKRIGING_EXPORT static void set_chol_jitter(double x);
  LIBKRIGING_EXPORT static double get_chol_jitter();
  /// Jitter used for `kernel`: 1e-9 for gauss, 1e-10 for matern5_2, 0 otherwise
  /// (automatic mode), or the value set by set_chol_jitter.
  LIBKRIGING_EXPORT static double kernel_chol_jitter(const std::string& kernel);
  /// Jitter of the committed model, once theta is chosen: 0, an exact
  /// factorization, so the model interpolates the observations (num_nugget is
  /// still added if the Cholesky fails, as for any noise-free model).
  LIBKRIGING_EXPORT static double model_chol_jitter(const std::string& kernel);
  /// Same, from the search jitter `kernel_jitter` a model was fitted with.
  LIBKRIGING_EXPORT static double model_chol_jitter(double kernel_jitter);

  static bool warn_chol;
  LIBKRIGING_EXPORT static void set_chol_warning(bool warn);

  // Whether conjugateGradient(Batched) prints a [WARNING] when a solve hits
  // max_iter without every column reaching tol (see cgNonConvergenceWarning).
  // Defaults to true (unlike warn_chol): a non-converged iterative solve is
  // a silent-by-default correctness issue -- log-likelihood, gradient and
  // predictions all become quietly wrong -- not a routine numerical detail,
  // so this stays on unless a caller deliberately opts out (e.g. a
  // benchmark exploring a known-non-converging regime on purpose).
  LIBKRIGING_EXPORT static bool warn_cg;
  LIBKRIGING_EXPORT static void set_cg_warning(bool warn);

  // Automatic Nystrom preconditioning of predict method "iterative"'s CG solves when the
  // caller did not request it explicitly (use_nystrom_precond=false). The
  // rank-k Nystrom factor is built (O(n*k^2), cheaper than a handful of
  // O(n^2) matvecs) and KEPT only if it captures at least
  // cg_auto_precond_min_captured of trace(R) = n -- i.e. only when R's spectrum
  // decays fast (the ill-conditioned regime where it pays off); otherwise it
  // is discarded and plain CG runs. Default on, 0.5;
  // set_cg_auto_precond(false): opt-in only.
  LIBKRIGING_EXPORT static bool cg_auto_precond;
  LIBKRIGING_EXPORT static double cg_auto_precond_min_captured;
  LIBKRIGING_EXPORT static void set_cg_auto_precond(bool on);
  LIBKRIGING_EXPORT static bool get_cg_auto_precond();
  // fraction in [0, 1] (0: always kept)
  LIBKRIGING_EXPORT static void set_cg_auto_precond_min_captured(double fraction);
  LIBKRIGING_EXPORT static double get_cg_auto_precond_min_captured();

  // Host-memory budget, in MiB, of the dense fast path of the iterative
  // method on the CPU: below it, the n x n correlation matrix (and its d
  // theta-derivatives for a gradient) is built once per evaluation and every
  // CG / Lanczos product is a BLAS-3 R*V; above it (or 0), the products are
  // matrix-free (O(n) memory, covariance evaluated per pair and per product).
  // Default 6144. The GPU budget is
  // Gpu::set_dense_max_mb.
  LIBKRIGING_EXPORT static void set_iterative_dense_max_mb(int mb);
  LIBKRIGING_EXPORT static int get_iterative_dense_max_mb();

  // Shared by every conjugateGradient(Batched) implementation -- CPU and
  // every GPU backend (CUDA/HIP/SYCL/Metal) -- so the same message/format
  // is used everywhere a CG solve can silently under-converge. Prints
  // nothing when n_unconverged == 0 or warn_cg is false.
  LIBKRIGING_EXPORT static void cgNonConvergenceWarning(arma::uword n_unconverged,
                                                        arma::uword ncols,
                                                        arma::uword n,
                                                        arma::uword max_iter);

  static bool chol_rcond_check;
  LIBKRIGING_EXPORT static void check_chol_rcond(bool c);
  LIBKRIGING_EXPORT static bool chol_rcond_checked();
  // rcond test of the Cholesky retry (#465, #496): safe_chol_lower retries
  // when the Cholesky fails or rcond(L)^2 < min_rcond, except when the
  // conditioning is already bounded from the diagonal of the matrix built by
  // cholCov (search jitter, nugget, noise), and on the noise-free committed
  // model (built inside a CommittedCholScope), which is factorized exactly and
  // checked by its interpolation residual instead (KrigingImpl::populate_committed).
  struct LIBKRIGING_EXPORT CommittedCholScope {
    CommittedCholScope();
    ~CommittedCholScope();
    CommittedCholScope(const CommittedCholScope&) = delete;
    CommittedCholScope& operator=(const CommittedCholScope&) = delete;

   private:
    bool m_previous;
  };
  // The noise-free committed model is kept exact only if its interpolation
  // residual max |y - F b - R alpha| / sd(y) is <= chol_residual_tol (1e-5);
  // otherwise it is factorized again with the rcond test (#496). Checks and
  // fallbacks counted since the last reset_chol_retry_counts, with the residual
  // of the last check.
  static double chol_residual_tol;
  LIBKRIGING_EXPORT static void set_chol_residual_tol(double tol);
  LIBKRIGING_EXPORT static double get_chol_residual_tol();
  static void record_committed_residual(double residual, bool fallback);
  // Last full factorization of a noise-free committed model on this thread:
  // false if none since reset_committed_factor; `nugget` added by the retry
  // on a failing Cholesky (the residual is checked against R + nugget I).
  static void reset_committed_factor();
  static bool committed_factor(double& nugget);
  LIBKRIGING_EXPORT static void committed_residual_stats(double& last_residual,
                                                         unsigned long long& checks,
                                                         unsigned long long& fallbacks);
  // Retries of the Cholesky (num_nugget added) since the last reset, by
  // trigger: a failing Cholesky, or the rcond test (rcond_study, #465).
  LIBKRIGING_EXPORT static void chol_retry_counts(unsigned long long& on_failure, unsigned long long& on_rcond);
  LIBKRIGING_EXPORT static void reset_chol_retry_counts();

  static int max_inc_choldiag;
  LIBKRIGING_EXPORT static arma::mat safe_chol_lower(arma::mat X);
  static arma::mat safe_chol_lower_retry(arma::mat X, int warn, double rcond_lower_bound = 0.0);

  static double min_rcond;
  LIBKRIGING_EXPORT static double rcond_chol(arma::mat chol);
  static double min_rcond_approx;
  LIBKRIGING_EXPORT static double rcond_approx_chol(arma::mat chol);

  LIBKRIGING_EXPORT static arma::mat cholCov(arma::mat* R,
                                             const arma::mat& _dX,
                                             const arma::vec& _theta,
                                             std::function<double(const arma::vec&, const arma::vec&)> _Cov,
                                             const double factor,
                                             const arma::vec diag);
  LIBKRIGING_EXPORT static arma::mat update_cholCov(arma::mat* R,
                                                    const arma::mat& _dX,
                                                    const arma::vec& _theta,
                                                    std::function<double(const arma::vec&, const arma::vec&)> _Cov,
                                                    const double factor,
                                                    const arma::vec diag,
                                                    const arma::mat& T_old,
                                                    const arma::mat& R_old);

  LIBKRIGING_EXPORT static arma::mat chol_block(const arma::mat C, const arma::mat Loo, double rcond_lower_bound = 0.0);

  // Nystrom / partial-pivoted-Cholesky low-rank approximation of a covariance
  // matrix R (n x n, built lazily from X/_theta/_Cov), never materialized in
  // full and without ever building an O(n^2) pairwise-difference cube either
  // (unlike cholCov's _dX): R ~= U * U.t() + diag(*diag_resid), with U
  // (n x k_eff), k_eff <= k. X is (n x d), rows = observations (the m_X
  // convention, not cholCov's transposed _dX layout). Greedy pivoting
  // selects, at each step, the point with the largest residual variance
  // (Harbrecht et al. 2012); stops early if the max residual diagonal falls
  // below `tol` (k_eff < k). `landmarks_out`, if given, receives the selected
  // pivot row-indices (into the n points) in selection order. `diag` follows
  // cholCov's convention: empty = ones(n), else used verbatim.
  LIBKRIGING_EXPORT static arma::mat nystromFactor(arma::vec* diag_resid,
                                                   const arma::mat& X,
                                                   const arma::vec& _theta,
                                                   std::function<double(const arma::vec&, const arma::vec&)> _Cov,
                                                   double factor,
                                                   const arma::vec& diag,
                                                   arma::uword k,
                                                   double tol = 1e-12,
                                                   arma::uvec* landmarks_out = nullptr);

  // Solve (D + U*U.t()) * X = B via the Woodbury identity, without ever
  // materializing the n x n matrix D + U*U.t(). U is n x k (as returned by
  // nystromFactor), D is the strictly-positive diagonal (n). Cost O(n*k^2 + k^3)
  // instead of O(n^3) for a dense solve. Caller must ensure D > 0 (e.g. add a
  // jitter floor to nystromFactor's diag_resid beforehand).
  LIBKRIGING_EXPORT static arma::mat woodbury_solve(const arma::mat& U, const arma::vec& D, const arma::mat& B);

  // log|D + U*U.t()| via the matrix determinant lemma: log|D| + log|I_k + U.t() D^-1 U|.
  // Same complexity/preconditions as woodbury_solve.
  LIBKRIGING_EXPORT static double woodbury_logdet(const arma::mat& U, const arma::vec& D);

  // One-time O(n*k^2 + k^3) factorization of D + U*U.t() (Woodbury), reused
  // afterward for many O(n*k + k^2) solves via solve(). Exists specifically
  // for the CG-preconditioner use case (Kriging::_logLikelihoodIterative,
  // KrigingImpl::predictIterative_impl): those call the preconditioner's
  // apply once PER CG ITERATION, so building a fresh woodbury_solve() call
  // each time -- which redoes the full O(n*k^2+k^3) factorization on every
  // single apply -- makes each "cheap" preconditioner application cost as
  // much as (or more than) the O(n^2) matvec it's meant to make cheaper to
  // skip, silently erasing any iteration-count benefit from preconditioning
  // (found by profiling: a 79s unpreconditioned predict method "iterative" solve
  // became 137s "preconditioned" at n=500, k=50, despite genuinely
  // converging in fewer iterations -- see git history). Build ONE of these
  // per CG solve (not per iteration) and call solve() from the Pinv
  // closure instead.
  class WoodburyFactorization {
   public:
    LIBKRIGING_EXPORT WoodburyFactorization(const arma::mat& U, const arma::vec& D);
    LIBKRIGING_EXPORT arma::mat solve(const arma::mat& B) const;

    // L^{-1} * B  (whitenL) and L^{-T} * B  (whitenLt) for a square factor L
    // of P = D + U*U.t() with L*L.t() == P (L is not symmetric or
    // triangular). Each applies in O(n*k) after a shared O(n*k^2 + k^3)
    // one-time setup (built lazily) -- a thin-QR + k x k eigendecomposition
    // of the low-rank structure, never an n x n factor. Lets
    // Kriging::_logLikelihoodIterative run its SLQ log-determinant on the
    // symmetric whitened operator Rtilde = L^{-1} R L^{-T}, whose SLQ
    // estimate is log|R| - log|P| (log|P| added back via woodbury_logdet) --
    // so the Nystrom preconditioner tightens the log-determinant, not just
    // the CG solves.
    LIBKRIGING_EXPORT arma::mat whitenL(const arma::mat& B) const;
    LIBKRIGING_EXPORT arma::mat whitenLt(const arma::mat& B) const;
    // L^T * B, inverse of whitenLt (warm start of a solve in whitened coordinates)
    LIBKRIGING_EXPORT arma::mat unwhitenLt(const arma::mat& B) const;

    // Read-only access to the factors, so a matching preconditioner apply
    // can be run elsewhere (e.g. on the GPU, in LinearAlgebraCuda's
    // preconditioned CG) without re-deriving safe_chol_lower(M) and risking
    // a subtly different jittering.
    LIBKRIGING_EXPORT const arma::mat& U() const { return m_U; }
    LIBKRIGING_EXPORT const arma::vec& Dinv() const { return m_Dinv; }
    LIBKRIGING_EXPORT const arma::mat& McholLower() const { return m_M_chol_lower; }

   private:
    void ensure_whiten_factors() const;  // lazily builds the whitenL/whitenLt factors

    arma::mat m_U;  // the n x k Nystrom factor, kept for U()/GPU apply
    arma::vec m_Dinv;
    arma::mat m_Ut;  // U.t(), kept separately from m_DinvU: solve()'s rhs needs U.t()*DinvB, not DinvU.t()*DinvB
    arma::mat m_DinvU;
    arma::mat m_M_chol_lower;
    // whitenL()/whitenLt()'s lazily-built low-rank factors: K^{-1/2} acts as
    // I + Q*m_whiten_core*Q', then scaled by D^{-1/2} (mutable: a pure
    // cache, the accessors stay logically const).
    mutable arma::vec m_whiten_Dinvhalf;
    mutable arma::mat m_whiten_Q;
    mutable arma::mat m_whiten_core;
    mutable arma::mat m_unwhiten_core;
  };

  LIBKRIGING_EXPORT static arma::mat solve(const arma::mat& A, const arma::mat& B);

  LIBKRIGING_EXPORT static arma::mat rsolve(const arma::mat& A, const arma::mat& B);

  LIBKRIGING_EXPORT static arma::mat crossprod(const arma::mat& A);

  LIBKRIGING_EXPORT static arma::mat tcrossprod(const arma::mat& A);

  LIBKRIGING_EXPORT static arma::mat diagcrossprod(const arma::mat& A);

  LIBKRIGING_EXPORT static arma::colvec diagABA(const arma::mat& A, const arma::mat& B);

  // Fast pointer-based computation of pairwise differences
  // Computes dX where dX.col(i*n+j) = X.row(i) - X.row(j) for all i,j
  // Result is a (d x n*n) matrix where d = X.n_cols and n = X.n_rows
  LIBKRIGING_EXPORT static arma::mat compute_dX(const arma::mat& X);

  // Compute symmetric covariance matrix R from pre-computed differences dX
  // R[i,j] = R[j,i] = factor * Cov(dX.col(i*n+j), theta) for i < j
  // diag is set after factor multiplication
  LIBKRIGING_EXPORT static void covMat_sym_dX(arma::mat* R,
                                              const arma::mat& dX,
                                              const arma::vec& theta,
                                              std::function<double(const arma::vec&, const arma::vec&)> Cov,
                                              double factor = 1.0,
                                              const arma::vec& diag = arma::vec());

  // Compute symmetric covariance matrix R directly from X
  // R[i,j] = R[j,i] = factor * Cov(X.col(i) - X.col(j), theta) for i < j
  // X is assumed to be (d x n) with observations in columns
  LIBKRIGING_EXPORT static void covMat_sym_X(arma::mat* R,
                                             const arma::mat& X,
                                             const arma::vec& theta,
                                             std::function<double(const arma::vec&, const arma::vec&)> Cov,
                                             double factor = 1.0,
                                             const arma::vec& diag = arma::vec());

  // Compute rectangular covariance matrix R between X1 and X2
  // R[i,j] = factor * Cov(X1.col(i) - X2.col(j), theta)
  // X1 is (d x n1), X2 is (d x n2) with observations in columns
  LIBKRIGING_EXPORT static void covMat_rect(arma::mat* R,
                                            const arma::mat& X1,
                                            const arma::mat& X2,
                                            const arma::vec& theta,
                                            std::function<double(const arma::vec&, const arma::vec&)> Cov,
                                            double factor = 1.0);

  // Matrix-free conjugate gradient solve of A*X = B, where the SPD matrix A
  // is applied only through the caller-supplied matrix-vector product
  // `Amul` -- A itself is never materialized (O(n) memory instead of
  // O(n^2)). Solves each column of B independently (no block-CG sharing of
  // Krylov subspaces across columns). Stops per-column when the relative
  // residual norm(A*x-b)/norm(b) drops below `tol`, or after `max_iter`
  // iterations (in exact arithmetic, CG converges in at most n iterations;
  // `max_iter` is typically set to n or a smaller early-stopping budget).
  // Trades O(n^2) storage for O(n^2 * iters) compute per column, vs a single
  // O(n^2) dense triangular solve from a precomputed Cholesky factor -- only
  // worthwhile when that factor either doesn't exist or isn't kept in memory.
  // Optional `Pinv` applies an approximate inverse of a preconditioner M
  // (M^-1 * v) to accelerate convergence on ill-conditioned A -- e.g.
  // LinearAlgebra::woodbury_solve bound to a Nystrom factor of A itself.
  // Left empty (default), this reduces to plain CG. Standard
  // preconditioned-CG recurrence (z = Pinv(r) replaces r in the
  // Fletcher-Reeves ratio and search direction); the same periodic
  // true-residual confirmation / stagnation rules as plain CG apply here too.
  LIBKRIGING_EXPORT static arma::mat conjugateGradient(const std::function<arma::vec(const arma::vec&)>& Amul,
                                                       const arma::mat& B,
                                                       arma::uword max_iter,
                                                       double tol = 1e-8,
                                                       const std::function<arma::vec(const arma::vec&)>& Pinv
                                                       = std::function<arma::vec(const arma::vec&)>());

  // Block CG with a SHARED matvec: same per-column convergence contract as
  // conjugateGradient (each column an independent Krylov solve, no block-CG
  // subspace sharing), but every active column is advanced in lockstep so
  // `AmulBatched` / `PinvBatched` are called once per iteration on the whole
  // n x ncols block -- one covariance sweep instead of ncols for iterative's
  // matrix-free R*V. Used for iterative's [F|y] and probe solves.
  // n_unconverged_out, when non-null, receives the number of B's columns
  // that still hadn't reached tol when the loop hit max_iter (0 = every
  // column converged). A [WARNING] is also printed via
  // cgNonConvergenceWarning whenever that count is > 0 (see warn_cg).
  // tol is PER-COLUMN (length B.n_cols): each column freezes independently
  // once it reaches ITS OWN tol(c), letting a caller fuse right-hand-side
  // groups that need different tolerances (e.g. Kriging.cpp's mBCG fusion
  // of [F|y|probes]) into ONE Krylov pass instead of a separate call per
  // group. See LinearAlgebraCuda::conjugateGradient's matching overload.
  //
  // X0, when non-null, seeds every column's initial iterate instead of the
  // default x0=0 (must be n x B.n_cols). Mathematically inert -- CG from any
  // x0 converges to the same solution, warm start only changes the ITERATION
  // COUNT -- but a good x0 (e.g. the previous solve's answer, zero-padded for
  // newly appended rows/columns after an incremental update) can cut it
  // substantially: measured docs/math prototype on a 1D toy update, CG
  // iterations to the same tol dropped 76% for a single-point append and
  // ~32% cumulatively over 30 sequential small updates, tapering to ~0 once
  // the appended block is comparable in size to what was already there. See
  // Kriging::updateIterative, the one caller that passes X0 today.
  LIBKRIGING_EXPORT static arma::mat conjugateGradientBatched(
      const std::function<arma::mat(const arma::mat&)>& AmulBatched,
      const arma::mat& B,
      arma::uword max_iter,
      const arma::vec& tol,
      const std::function<arma::mat(const arma::mat&)>& PinvBatched = std::function<arma::mat(const arma::mat&)>(),
      arma::uword* n_unconverged_out = nullptr,
      const arma::mat* X0 = nullptr);

  // Scalar-tol convenience overload (every column shares one tolerance) --
  // broadcasts into the per-column vector above.
  LIBKRIGING_EXPORT static arma::mat conjugateGradientBatched(
      const std::function<arma::mat(const arma::mat&)>& AmulBatched,
      const arma::mat& B,
      arma::uword max_iter,
      double tol = 1e-8,
      const std::function<arma::mat(const arma::mat&)>& PinvBatched = std::function<arma::mat(const arma::mat&)>(),
      arma::uword* n_unconverged_out = nullptr,
      const arma::mat* X0 = nullptr);

  // Stochastic Lanczos Quadrature (SLQ) estimate of log|A| for an SPD matrix
  // A of size n, given only as a matrix-vector product `Amul` -- A itself is
  // never materialized (Ubaru, Chen & Saad 2017). For `nprobe` independent
  // Rademacher probe vectors z_i (entries +-1, so z_i.t()*z_i = n exactly),
  // an `lanczos_steps`-step Lanczos tridiagonalization of A starting from
  // z_i (full reorthogonalization against all prior Lanczos vectors, since
  // `lanczos_steps` is meant to stay modest relative to n) gives a small
  // tridiagonal T_i whose eigendecomposition V*diag(lambda)*V.t() yields
  // z_i.t()*log(A)*z_i ~= n * sum_j V(0,j)^2 * log(lambda_j); averaging
  // over probes and using trace(log(A)) = log|A| gives the estimate. Cost
  // O(nprobe * lanczos_steps * n^2) (matvec-dominated) instead of O(n^3)
  // for an exact Cholesky-based log-determinant -- the same idea GPyTorch's
  // BBMM uses for its own log-determinant term. `seed` makes repeated calls
  // with the same probes reproducible (needed for a smooth objective across
  // nearby theta evaluations during optimization).
  LIBKRIGING_EXPORT static double stochasticLogDet(const std::function<arma::vec(const arma::vec&)>& Amul,
                                                   arma::uword n,
                                                   arma::uword nprobe,
                                                   arma::uword lanczos_steps,
                                                   const arma::mat& probes);

  // Same estimator, every probe's Lanczos advanced in lockstep so the
  // caller's `AmulBatched` is invoked once per Lanczos step on the whole
  // n x nprobe block instead of nprobe times on single vectors -- lets the
  // matvec (and hence the SLQ log-determinant) run batched on the GPU. See
  // LinearAlgebra.cpp and docs/math/Iterative.md.
  LIBKRIGING_EXPORT static double stochasticLogDetBatched(const std::function<arma::mat(const arma::mat&)>& AmulBatched,
                                                          arma::uword n,
                                                          arma::uword nprobe,
                                                          arma::uword lanczos_steps,
                                                          const arma::mat& probes);

  // Generates `nprobe` Rademacher (+-1 entries) probe vectors of length n,
  // as columns of an n x nprobe matrix -- meant to be generated ONCE (fixed
  // seed) and reused across every theta evaluation of an iterative
  // objective, exactly like LLNystrom's fixed landmarks: re-drawing fresh
  // probes at every evaluation would make the objective noisy/non-smooth
  // between optimizer iterations.
  LIBKRIGING_EXPORT static arma::mat rademacherProbes(arma::uword n, arma::uword nprobe, unsigned seed);

  // Efficient computation of trace(A * B) = sum_i sum_j A(i,j) * B(j,i)
  // Avoids explicit matrix multiplication
  LIBKRIGING_EXPORT static double trace_prod(const arma::mat& A, const arma::mat& B);

  LIBKRIGING_EXPORT static arma::mat solve_lower(const arma::mat& L, const arma::mat& B);
  LIBKRIGING_EXPORT static arma::mat solve_upper(const arma::mat& U, const arma::mat& B);
  LIBKRIGING_EXPORT static arma::mat rsolve_upper(const arma::mat& U, const arma::mat& B);
  LIBKRIGING_EXPORT static arma::mat inv_sympd(const arma::mat& L);
  LIBKRIGING_EXPORT static arma::mat chol_upper(const arma::mat& A);
  LIBKRIGING_EXPORT static void qr_econ(arma::mat& Q, arma::mat& R, const arma::mat& A);
  /// Symmetric eigen decomposition (arma::eig_sym, LAPACK dsyevd); false on failure.
  LIBKRIGING_EXPORT static bool eig_sym(arma::vec& eigval, arma::mat& eigvec, const arma::mat& A);

  /// Outcome of check().
  struct CheckResult {
    bool ok = false;      ///< every result within its rounding bound
    std::string backend;  ///< BLAS / LAPACK vendor (OpenBLAS config and core, MKL version and threading layer, BLIS,
                          ///< FlexiBLAS backend, Accelerate) and the library libKriging's dgemm is bound to
    std::string report;   ///< one line per check, then advice for a BLAS known to be faulty
  };
  /// Quick self-test of the BLAS / LAPACK backend (detected, not chosen) behind the LinearAlgebra routines
  /// libKriging relies on (crossprod, diagABA, safe_chol_lower, chol_upper,
  /// solve_lower / solve_upper / rsolve_upper, solve, inv_sympd, rcond_chol,
  /// qr_econ, woodbury_solve, eig_sym), each call compared with an oracle
  /// computed in long double without the BLAS, whatever the BLAS (OpenBLAS,
  /// MKL, Accelerate, BLIS, FlexiBLAS, reference):
  /// once from the calling thread, then from n_threads concurrent threads
  /// (0: hardware concurrency, at least 2), all but the eigen decomposition,
  /// which libKriging does not call from its thread pool. Takes a fraction
  /// of a second.
  /// Detects e.g. OpenBLAS 0.3.19 / 0.3.20 DYNAMIC_ARCH on CPUs with
  /// avx512_bf16 and MKL 2020 with concurrent callers (#429).
  LIBKRIGING_EXPORT static CheckResult check(int n_threads = 0);
};

#endif  // LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_LINEARALGEBRA_HPP
