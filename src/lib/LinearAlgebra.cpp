// clang-format off
// MUST BE at the beginning before any other <cmath> include (e.g. in armadillo's headers)
#define _USE_MATH_DEFINES // required for Visual Studio
#include <cmath>
#include <algorithm>
// clang-format on

#include "libKriging/LinearAlgebra.hpp"

#include <atomic>

#include <thread>
#ifdef _OPENMP
#include <omp.h>

#endif

#include "libKriging/Bench.hpp"
#include "libKriging/Covariance.hpp"
#include "libKriging/utils/lk_armadillo.hpp"

#include "BlasThreads.hpp"
#include "CGInternals.hpp"
#include "OmpLoops.hpp"
#include "ParallelFor.hpp"
#include "ThreadBudget.hpp"

#include <atomic>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>

arma::solve_opts::opts LinearAlgebra::default_solve_opts = arma::solve_opts::fast + arma::solve_opts::no_approx;

double LinearAlgebra::num_nugget = 1E-10;

LIBKRIGING_EXPORT void LinearAlgebra::set_num_nugget(double nugget) {
  LinearAlgebra::num_nugget = nugget;
};

LIBKRIGING_EXPORT double LinearAlgebra::get_num_nugget() {
  return LinearAlgebra::num_nugget;
};

// < 0: per kernel (default)
double LinearAlgebra::chol_jitter = -1.0;

LIBKRIGING_EXPORT void LinearAlgebra::set_chol_jitter(double x) {
  LinearAlgebra::chol_jitter = x;
}

LIBKRIGING_EXPORT double LinearAlgebra::get_chol_jitter() {
  return LinearAlgebra::chol_jitter;
}

LIBKRIGING_EXPORT double LinearAlgebra::kernel_chol_jitter(const std::string& kernel) {
  if (LinearAlgebra::chol_jitter >= 0.0)
    return LinearAlgebra::chol_jitter;
  // Smallest values that keep single-start fits in the same optimum across
  // BLAS thread counts on noise-free data (theta equal to the optimizer
  // tolerance, rounding still moves it by ~1e-8: tests/CholJitterTest.cpp,
  // bench/thread-budget/fit_repro_study.cpp, jitter_scale_study.cpp);
  // matern3_2 and exp never reach the near-singular region there. gauss: 1e-9
  // is as reproducible as 1e-8 with the log-uniform starts and far less
  // biased on very smooth functions (docs/dev/CholJitter.md, values per kernel).
  if (kernel == "gauss")
    return 1e-9;
  if (kernel == "matern5_2")
    return 1e-10;
  return 0.0;
}

LIBKRIGING_EXPORT double LinearAlgebra::model_chol_jitter(const std::string& kernel) {
  return LinearAlgebra::model_chol_jitter(LinearAlgebra::kernel_chol_jitter(kernel));
}

LIBKRIGING_EXPORT double LinearAlgebra::model_chol_jitter(double /*kernel_jitter*/) {
  // Exact factorization: the committed model interpolates the observations
  // (with num_nugget = 1e-10 on the diagonal it misses them by
  // 1e-10 * |R^-1 (y - F beta)|, 1e-5 for gauss n = 10 at theta ~ 1..10).
  // safe_chol_lower still adds num_nugget when the Cholesky fails.
  return 0.0;
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::safe_chol_lower(arma::mat X) {
  return LinearAlgebra::safe_chol_lower_retry(X, 0);
}

LIBKRIGING_EXPORT bool LinearAlgebra::warn_chol = false;

LIBKRIGING_EXPORT void LinearAlgebra::set_chol_warning(bool warn) {
  LinearAlgebra::warn_chol = warn;
};

LIBKRIGING_EXPORT bool LinearAlgebra::warn_cg = true;

LIBKRIGING_EXPORT bool LinearAlgebra::cg_auto_precond = true;
LIBKRIGING_EXPORT double LinearAlgebra::cg_auto_precond_min_captured = 0.5;

LIBKRIGING_EXPORT void LinearAlgebra::set_cg_auto_precond(bool on) {
  LinearAlgebra::cg_auto_precond = on;
}

LIBKRIGING_EXPORT bool LinearAlgebra::get_cg_auto_precond() {
  return LinearAlgebra::cg_auto_precond;
}

LIBKRIGING_EXPORT void LinearAlgebra::set_cg_auto_precond_min_captured(double fraction) {
  if (!(fraction >= 0.0 && fraction <= 1.0))
    throw std::invalid_argument("set_cg_auto_precond_min_captured: expected a fraction in [0, 1]");
  LinearAlgebra::cg_auto_precond_min_captured = fraction;
}

LIBKRIGING_EXPORT double LinearAlgebra::get_cg_auto_precond_min_captured() {
  return LinearAlgebra::cg_auto_precond_min_captured;
}

namespace {
std::atomic<int> g_cg_dense_max_mb{6144};
}  // namespace

LIBKRIGING_EXPORT void LinearAlgebra::set_cg_dense_max_mb(int mb) {
  if (mb < 0)
    throw std::invalid_argument("set_cg_dense_max_mb: expected mb >= 0");
  g_cg_dense_max_mb.store(mb, std::memory_order_relaxed);
}

LIBKRIGING_EXPORT int LinearAlgebra::get_cg_dense_max_mb() {
  return g_cg_dense_max_mb.load(std::memory_order_relaxed);
}

LIBKRIGING_EXPORT void LinearAlgebra::set_cg_warning(bool warn) {
  LinearAlgebra::warn_cg = warn;
}

LIBKRIGING_EXPORT bool LinearAlgebra::get_cg_warning() {
  return LinearAlgebra::warn_cg;
}

int& libKriging::detail::cg_warning_silence() {
  static thread_local int depth = 0;
  return depth;
}

LIBKRIGING_EXPORT void LinearAlgebra::cgNonConvergenceWarning(arma::uword n_unconverged,
                                                              arma::uword ncols,
                                                              arma::uword n,
                                                              arma::uword max_iter) {
  if (n_unconverged == 0 || !LinearAlgebra::warn_cg || libKriging::detail::cg_warning_silence() > 0)
    return;
  arma::cout << "[WARNING] CG did not converge for " << n_unconverged << "/" << ncols
             << " column(s) within max_iter=" << max_iter << " at n=" << n
             << " -- the log-likelihood, gradient and/or prediction using this solve may be "
                "inaccurate. Consider a higher preconditioner rank (method \"cg(rank)\"), or disable this warning "
                "with LinearAlgebra::set_cg_warning(false) if this is expected."
             << arma::endl;
}

LIBKRIGING_EXPORT bool LinearAlgebra::chol_rcond_check = true;

LIBKRIGING_EXPORT void LinearAlgebra::check_chol_rcond(bool c) {
  LinearAlgebra::chol_rcond_check = c;
};

LIBKRIGING_EXPORT bool LinearAlgebra::chol_rcond_checked() {
  return LinearAlgebra::chol_rcond_check;
};

namespace {
// Retries of safe_chol_lower_retry, by trigger (rcond_study, #465 / #496)
std::atomic<unsigned long long> chol_retry_fail{0}, chol_retry_rcond{0};

bool& committed_chol() {
  thread_local bool committed = false;
  return committed;
}

// The last full factorization of a noise-free committed model on this thread
// (rcond test skipped, bound +inf): whether there was one since the last
// reset, and the nugget the retry added to it on a failing Cholesky
struct CommittedFactor {
  bool full = false;
  double nugget = 0.0;
};
CommittedFactor& committed_factor_state() {
  thread_local CommittedFactor f;
  return f;
}

// Lower bound of the 1-norm reciprocal condition number of factor * C + diag(d),
// C a correlation matrix (unit diagonal, |C_ij| <= 1): lambda_min >= delta =
// min(d) - factor, ||A||_1 <= max(d) + factor (n - 1), ||A^-1||_1 <= sqrt(n) /
// delta. safe_chol_lower_retry skips its rcond test when this bound is already
// >= min_rcond (the search jitter J, a nugget 1 - alpha, a noise variance).
// +inf for the noise-free committed model (factor 1, constant diagonal,
// inside a CommittedCholScope): no rcond test there, a retry on a failing
// Cholesky only; KrigingImpl::populate_committed checks its interpolation
// residual instead (#496).
double diag_rcond_lower_bound(arma::uword n, double factor, const arma::vec& diag) {
  if (n == 0)
    return 0.0;
  const double dmin = (diag.n_elem == 0) ? 1.0 : diag.min();
  const double dmax = (diag.n_elem == 0) ? 1.0 : diag.max();
  const bool noise_free = (factor == 1.0) && (dmin == dmax);
  if (noise_free && committed_chol())
    return arma::datum::inf;
  const double delta = dmin - factor;
  return delta > 0.0 ? delta / (std::sqrt(static_cast<double>(n)) * (dmax + factor * (n - 1))) : 0.0;
}

double committed_residual_last = 0.0;
unsigned long long committed_residual_checks = 0, committed_residual_fallbacks = 0;
}  // namespace

// Guards the committed-residual counters. Also held by the fork handlers
// (Kriging.cpp): every fit of a noise-free model records its residual here.
std::mutex& libKriging::detail::residual_mutex() {
  static std::mutex m;
  return m;
}

LIBKRIGING_EXPORT LinearAlgebra::CommittedCholScope::CommittedCholScope() : m_previous(committed_chol()) {
  committed_chol() = true;
}

LIBKRIGING_EXPORT LinearAlgebra::CommittedCholScope::~CommittedCholScope() {
  committed_chol() = m_previous;
}

void LinearAlgebra::reset_committed_factor() {
  committed_factor_state() = CommittedFactor{};
}

bool LinearAlgebra::committed_factor(double& nugget) {
  nugget = committed_factor_state().nugget;
  return committed_factor_state().full;
}

LIBKRIGING_EXPORT void LinearAlgebra::chol_retry_counts(unsigned long long& on_failure, unsigned long long& on_rcond) {
  on_failure = chol_retry_fail.load();
  on_rcond = chol_retry_rcond.load();
}

double LinearAlgebra::chol_residual_tol = 1e-5;

LIBKRIGING_EXPORT void LinearAlgebra::set_chol_residual_tol(double tol) {
  LinearAlgebra::chol_residual_tol = tol;
}

LIBKRIGING_EXPORT double LinearAlgebra::get_chol_residual_tol() {
  return LinearAlgebra::chol_residual_tol;
}

void LinearAlgebra::record_committed_residual(double residual, bool fallback) {
  std::lock_guard<std::mutex> lock(libKriging::detail::residual_mutex());
  ++committed_residual_checks;
  if (fallback)
    ++committed_residual_fallbacks;
  committed_residual_last = residual;
}

LIBKRIGING_EXPORT void LinearAlgebra::committed_residual_stats(double& last_residual,
                                                               unsigned long long& checks,
                                                               unsigned long long& fallbacks) {
  std::lock_guard<std::mutex> lock(libKriging::detail::residual_mutex());
  last_residual = committed_residual_last;
  checks = committed_residual_checks;
  fallbacks = committed_residual_fallbacks;
}

LIBKRIGING_EXPORT void LinearAlgebra::reset_chol_retry_counts() {
  chol_retry_fail = 0;
  chol_retry_rcond = 0;
  std::lock_guard<std::mutex> lock(libKriging::detail::residual_mutex());
  committed_residual_last = 0.0;
  committed_residual_checks = 0;
  committed_residual_fallbacks = 0;
}

int LinearAlgebra::max_inc_choldiag = 10;

// Recursive turn-around for ill-condition of correlation matrix. Used in *Kriging::fit & *Kriging::simulate
//' @ref: Andrianakis, I. and Challenor, P. G. (2012). The effect of the nugget on Gaussian pro-cess emulators of
// computer models. Comput. Stat. Data Anal., 56(12):4215–4228.
arma::mat LinearAlgebra::safe_chol_lower_retry(arma::mat X, int inc_cond, double rcond_lower_bound) {
  arma::mat L = arma::mat(X.n_rows, X.n_cols, arma::fill::none);
  // auto t0 = Bench::tic();
  bool ok = arma::chol(L, X, "lower");
  // t0 = Bench::toc(nullptr, "        arma::chol" ,t0);
  // Noise-free committed model (no rcond test): a Cholesky that succeeds with
  // its smallest pivot at the rounding level of the matrix, min L_ii^2 <
  // 4 eps ||X||_1, is treated as failing. Such a matrix is numerically
  // singular: whether the factorization succeeds depends on the rounding (BLAS,
  // threads), and the model would jump between exact and retry-nugget (#496:
  // gauss n 50, lambda_min / lambda_max 8e-19, success on 9 of 50 perturbations
  // of 1e-16, those with min L_ii^2 / ||X||_1 <= 5.4e-17; the false alarms of the
  // rcond test have >= 1.7e-14).
  if (ok && rcond_lower_bound == arma::datum::inf && X.n_rows > 0
      && arma::min(arma::square(L.diag())) < 4.0 * arma::datum::eps * arma::norm(X, 1))
    ok = false;
  // the test is redundant when the conditioning is already bounded from the
  // diagonal (diag_rcond_lower_bound, given by cholCov / update_cholCov)
  bool wrong_rcond = LinearAlgebra::chol_rcond_check && !(rcond_lower_bound >= LinearAlgebra::min_rcond);
  if (ok) {
    // wrong_rcond = wrong_rcond && (LinearAlgebra::rcond_approx_chol(L) < LinearAlgebra::min_rcond_approx);
    ////t0 = Bench::toc(nullptr, "        rcond_approx" ,t0);
    wrong_rcond = wrong_rcond && (LinearAlgebra::rcond_chol(L) < LinearAlgebra::min_rcond);
    // t0 = Bench::toc(nullptr, "        rcond" ,t0);
  }
  if (!ok || wrong_rcond) {
    if (!ok)
      ++chol_retry_fail;
    else
      ++chol_retry_rcond;
    if (inc_cond > max_inc_choldiag) {
      throw std::runtime_error("[ERROR] Exceed max numerical nugget (" + std::to_string(inc_cond) + " x 1e"
                               + std::to_string(log10(LinearAlgebra::num_nugget)) + ") added to force chol matrix");
    } else if (LinearAlgebra::num_nugget <= 0.0) {
      throw std::runtime_error("[ERROR] Cannot add numerical nugget which is not strictly positive: "
                               + std::to_string(LinearAlgebra::num_nugget));
    } else {
      X.diag() += LinearAlgebra::num_nugget * std::pow(10, inc_cond);
      return LinearAlgebra::safe_chol_lower_retry(X, inc_cond + 1, rcond_lower_bound);
    }
    // t0 = Bench::toc(nullptr, "        inc_cond" ,t0);
  } else {
    if (rcond_lower_bound == arma::datum::inf) {  // the noise-free committed model (CommittedCholScope)
      double nugget = 0.0;
      for (int k = 0; k < inc_cond; ++k)
        nugget += LinearAlgebra::num_nugget * std::pow(10, k);
      committed_factor_state() = CommittedFactor{true, nugget};
    }
    if (warn_chol && (inc_cond > 0)) {
      arma::cout << "[WARNING] Added " << LinearAlgebra::num_nugget << " * 10^" << inc_cond
                 << " numerical nugget to force Cholesky decomposition" << arma::endl;
    }
    return L;
  }
}

double LinearAlgebra::min_rcond = 1e-18;

// MKL's dgecon (called by arma::rcond) is not thread-safe when invoked from
// multiple std::threads concurrently. Serialize all rcond calls with a mutex
// (also held by the fork handlers, Kriging.cpp).
std::mutex& libKriging::detail::rcond_mutex() {
  static std::mutex m;
  return m;
}

LIBKRIGING_EXPORT double LinearAlgebra::rcond_chol(arma::mat chol) {
  std::lock_guard<std::mutex> lock(libKriging::detail::rcond_mutex());
  double rcond = arma::rcond(chol);
  rcond *= rcond;
  if (warn_chol)
    if (rcond < (chol.n_rows * min_rcond)) {
      arma::cout << "[WARNING] rcond " << rcond << " is below minimal value." << arma::endl;
    }
  return rcond;
}

double LinearAlgebra::min_rcond_approx = 1e-10;
// Proxy to arma::rcond
// @ref: N. J. Higham, "A survey of condition number estimation for triangular matrices," SIAM Review, vol. 29, no. 4,
// pp. 575–596, Dec. 1987.
LIBKRIGING_EXPORT double LinearAlgebra::rcond_approx_chol(arma::mat chol) {
  double m = chol.at(0, 0);
  double M = chol.at(0, 0);
  if (chol.n_rows > 1)
    for (arma::uword i = 1; i < chol.n_rows; i++) {
      double cii = chol.at(i, i);
      if (cii < m) {
        m = cii;
      } else if (cii > M) {
        M = cii;
      }
    }
  double rcond = m / M;
  rcond = rcond * rcond;
  if (warn_chol)
    if (rcond < (chol.n_rows * min_rcond_approx)) {
      arma::cout << "[WARNING] rcond_approx " << rcond << " is below minimal value." << arma::endl;
    }
  return rcond;
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::cholCov(arma::mat* R,
                                                   const arma::mat& _dX,
                                                   const arma::vec& _theta,
                                                   std::function<double(const arma::vec&, const arma::vec&)> _Cov,
                                                   const double factor,
                                                   const arma::vec diag) {
  arma::uword n = (*R).n_rows;

  // Rows are independent: each entry is written once, so the result does not
  // depend on the number of threads. dynamic scheduling balances the
  // triangular loop, from n = omp_min_rows() on (OmpLoops.hpp). The OpenMP thread
  // count of the calling thread is the budget (a parallel multistart worker
  // gets its share, see WarpKriging.cpp).
  libKriging::detail::parallel_for(
      0,
      static_cast<long>(n),
      8,
      libKriging::detail::omp_threads(),
      n >= libKriging::detail::omp_min_rows(),
      [&](long lo, long hi) {
        for (arma::uword i = static_cast<arma::uword>(lo); i < static_cast<arma::uword>(hi); i++) {
          for (arma::uword j = 0; j < i; j++) {
            (*R).at(i, j) = (*R).at(j, i) = _Cov(_dX.col(i * n + j), _theta);
          }
        }
      });
  (*R) *= factor;  // !!! requires that diag is setup after

  if (diag.n_elem == 0) {
    (*R).diag().ones();  //(*R).diag() = arma::vec(n, arma::fill::ones);
  } else {
    (*R).diag() = diag;
  }
  // t0 = Bench::toc(nullptr, "    _Cov: diag",t0);

  // Cholesky decompostion of covariance matrix

  const double rcond_lower_bound = diag_rcond_lower_bound(n, factor, diag);
  arma::mat L = LinearAlgebra::safe_chol_lower_retry(
      *R, 0, rcond_lower_bound);  // Do NOT trimatl T (slower because copy): trimatl(chol(R, "lower"));
  // t0 = Bench::toc(nullptr, "    Chol",t0);

  return L;
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::update_cholCov(
    arma::mat* R,
    const arma::mat& _dX,
    const arma::vec& _theta,
    std::function<double(const arma::vec&, const arma::vec&)> _Cov,
    const double factor,
    const arma::vec diag,
    const arma::mat& T_old,
    const arma::mat& R_old) {
  arma::uword n_old = T_old.n_rows;
  arma::uword n = (*R).n_rows;

  // auto t0 = Bench::tic();
  (*R).submat(0, 0, n_old - 1, n_old - 1)
      = R_old;  // T_old * T_old.t();// hope that does not cost too much... (we dont save previous R)
  // t0 = Bench::toc(nullptr, "    _Cov: restore old",t0);
  // New rows only, independent as in cholCov
  // parallel from the same amount of work as the full matrix at n = omp_min_rows()
  const unsigned long long min_rows = libKriging::detail::omp_min_rows();
  const bool parallel_rows = static_cast<unsigned long long>(n - n_old) * n >= min_rows * min_rows / 2;
  libKriging::detail::parallel_for(
      static_cast<long>(n_old),
      static_cast<long>(n),
      8,
      libKriging::detail::omp_threads(),
      parallel_rows,
      [&](long lo, long hi) {
        for (arma::uword i = static_cast<arma::uword>(lo); i < static_cast<arma::uword>(hi); i++) {
          for (arma::uword j = 0; j < i; j++) {
            (*R).at(i, j) = (*R).at(j, i) = _Cov(_dX.col(i * n + j), _theta);
          }
        }
      });
  //(*R).submat(n_old, n_old, n-1, n-1) *= factor; // !!! requires that diag is setup after
  (*R).submat(n_old, 0, n - 1, n_old - 1) *= factor;
  (*R).submat(0, n_old, n - 1, n - 1) *= factor;
  // t0 = Bench::toc(nullptr, "    _Cov: " + std::to_string(n) + "/" + std::to_string(n),t0);

  if (diag.n_elem == 0) {
    (*R).diag().ones();  //(*R).diag() = arma::vec(n, arma::fill::ones);
  } else {
    (*R).diag() = diag;
  }
  // t0 = Bench::toc(nullptr, "    _Cov: diag",t0);

  arma::mat L = LinearAlgebra::chol_block(*R, T_old, diag_rcond_lower_bound(n, factor, diag));
  // t0 = Bench::toc(nullptr, "    Chol Block",t0);

  return L;
}

// We want to compute the cholesky root of C, knowing the cholesky root of a block of C: Co,o.
// We use the notation of the doc "libKriging" update by Yves Deville (o=old, u=new):
// C = | Co,o Co,u | = | Lo,o   0  | | Lo,o^T Lu,o^T | = | Lo,o*Lo,o^T          Lo,o*Lu,o^T        |
//     | Cu,o Cu,u |   | Lu,o Lu,u | |   0    Lu,u^T |   | Lu,o*Lo,o^T   Lu,o*Lu,o^T + Lu,u*Lu,u^T |
// so, by id.:
//   Lo,o is the cholesky root of Co,o (known)
//   Lu,o = Cu,o Lo,o^-T
//   Lu,u is the cholesky root of Cu,u - Lu,o Lu,o^T
LIBKRIGING_EXPORT arma::mat LinearAlgebra::chol_block(const arma::mat C,
                                                      const arma::mat Loo,
                                                      double rcond_lower_bound) {
  arma::uword n = C.n_rows;
  arma::uword no = Loo.n_rows;  // old size. n-1 if we just add one observation.

  // auto t0 = Bench::tic();
  // arma::mat Cuo = C.submat(no, 0,  n-1, no-1);
  ////t0 = Bench::toc(nullptr, "        >Cuo",t0);
  arma::mat Cou = C.submat(0, no, no - 1, n - 1);
  // t0 = Bench::toc(nullptr, "        >Cou",t0);
  arma::mat Cuu = C.submat(no, no, n - 1, n - 1);
  // t0 = Bench::toc(nullptr, "        >Cuu",t0);

  arma::mat L = arma::mat(n, n, arma::fill::none);
  L.submat(0, 0, no - 1, no - 1) = Loo;
  // t0 = Bench::toc(nullptr, "        <Loo",t0);
  // arma::mat Luo = Cuo * arma::solve( Loo, arma::eye<arma::mat>(no, no) ).t(); // Lu,o = Cu,o Lo,o^-T
  ////t0 = Bench::toc(nullptr, "        Luo = Cuo / Loo.t()",t0);
  arma::mat Lou = LinearAlgebra::solve(Loo, Cou);
  // t0 = Bench::toc(nullptr, "        Lou = Loo \\ Cou ",t0);
  L.submat(no, 0, n - 1, no - 1) = Lou.t();  // Luo;
  // t0 = Bench::toc(nullptr, "        <Luo",t0);
  // Lu,u = chol( Cu,u - Lu,o Lu,o^T ). Forming this Schur complement
  // explicitly can lose positive-definiteness through catastrophic
  // cancellation when the new points are (numerically) almost perfectly
  // predictable from the old ones -- i.e. their conditional variance
  // given the old block is genuinely tiny -- even though the full matrix
  // C is still safely factorizable directly (a monolithic Cholesky
  // propagates rounding error more gracefully than this two-step
  // block/Schur-complement computation). If the block update still fails
  // after safe_chol_lower's own nugget-retry budget is exhausted, fall
  // back to a full from-scratch factorization of C instead of throwing.
  try {
    // the Schur complement keeps the rcond test (also for the committed
    // model: the interpolation residual is checked on full factorizations only)
    L.submat(no, no, n - 1, n - 1) = LinearAlgebra::safe_chol_lower(Cuu - LinearAlgebra::crossprod(Lou));
    // t0 = Bench::toc(nullptr, "        <Luu = chol( Cuu - Luo * Luo.t() )",t0);
  } catch (const std::exception&) {
    if (warn_chol)
      arma::cout << "[WARNING] Cholesky block update failed (near-singular conditional block); "
                 << "falling back to a full Cholesky factorization" << arma::endl;
    return arma::trimatl(LinearAlgebra::safe_chol_lower_retry(C, 0, rcond_lower_bound));
  }

  arma::mat lowL = arma::trimatl(L);
  // t0 = Bench::toc(nullptr, "        trimatl L",t0);

  return lowL;
}

// Greedy partial-pivoted Cholesky (Harbrecht, Peters & Schneider 2012), a.k.a.
// the Nystrom approximation used e.g. as GPyTorch's pivoted-Cholesky
// preconditioner. At each step, picks the point with the largest residual
// (uncaptured) diagonal variance as the next pivot/landmark, appends a column
// to U so that U*U.t() matches R exactly on the pivot's row/column, and
// deflates the residual diagonal accordingly. Never touches an off-diagonal
// entry of R that isn't on a pivot column, and never materializes an n x n
// matrix or an O(n^2) pairwise-difference cube (unlike cholCov's _dX):
// covariance values are computed on demand, row by row, straight from X. Cost
// O(n*k) covariance evaluations and O(n*k^2) flops total for rank k, vs O(n^2)
// to build R and O(n^3) to factorize it exactly.
LIBKRIGING_EXPORT arma::mat LinearAlgebra::nystromFactor(arma::vec* diag_resid,
                                                         const arma::mat& X,
                                                         const arma::vec& _theta,
                                                         std::function<double(const arma::vec&, const arma::vec&)> _Cov,
                                                         const double factor,
                                                         const arma::vec& diag,
                                                         arma::uword k,
                                                         const double tol,
                                                         arma::uvec* landmarks_out) {
  const arma::uword n = X.n_rows;
  k = std::min(k, n);
  const arma::vec diag0 = (diag.n_elem == 0) ? arma::vec(n, arma::fill::ones) : diag;

  arma::vec d = diag0;  // current residual (uncaptured) diagonal
  arma::mat U(n, k, arma::fill::none);
  arma::uvec landmarks(k, arma::fill::zeros);

  arma::uword k_eff = 0;
  for (arma::uword t = 0; t < k; ++t) {
    const arma::uword piv = d.index_max();
    const double dpiv = d(piv);
    if (dpiv < tol)
      break;
    landmarks(t) = piv;

    arma::vec col(n, arma::fill::none);
    for (arma::uword i = 0; i < n; ++i)
      col(i) = (i == piv) ? diag0(piv) : factor * _Cov(arma::trans(X.row(i) - X.row(piv)), _theta);

    if (t > 0)
      col -= U.cols(0, t - 1) * U.row(piv).cols(0, t - 1).t();

    const double s = std::sqrt(std::max(dpiv, tol));
    U.col(t) = col / s;

    d -= arma::square(U.col(t));
    d(piv) = 0.0;
    d.transform([](double v) { return v < 0 ? 0.0 : v; });

    ++k_eff;
  }

  if (k_eff < k)
    U = (k_eff == 0) ? arma::mat(n, 0) : arma::mat(U.cols(0, k_eff - 1));

  if (landmarks_out)
    *landmarks_out = landmarks.head(k_eff);

  const arma::vec captured = (k_eff == 0) ? arma::vec(n, arma::fill::zeros) : arma::sum(arma::square(U), 1);
  *diag_resid = arma::clamp(diag0 - captured, 0.0, arma::datum::inf);

  return U;
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::woodbury_solve(const arma::mat& U, const arma::vec& D, const arma::mat& B) {
  const arma::vec Dinv = 1.0 / D;
  const arma::mat DinvU = U.each_col() % Dinv;                             // diag(Dinv) * U        (n x k)
  const arma::mat DinvB = B.each_col() % Dinv;                             // diag(Dinv) * B        (n x m)
  arma::mat M = arma::eye<arma::mat>(U.n_cols, U.n_cols) + U.t() * DinvU;  // I_k + U' Dinv U (k x k)
  return DinvB - DinvU * arma::solve(M, U.t() * DinvB, LinearAlgebra::default_solve_opts);
}

LIBKRIGING_EXPORT LinearAlgebra::WoodburyFactorization::WoodburyFactorization(const arma::mat& U, const arma::vec& D)
    : m_U(U), m_Dinv(1.0 / D), m_Ut(U.t()), m_DinvU(U.each_col() % m_Dinv) {
  const arma::mat M = arma::eye<arma::mat>(U.n_cols, U.n_cols) + m_Ut * m_DinvU;  // I_k + U' Dinv U (k x k)
  m_M_chol_lower = LinearAlgebra::safe_chol_lower(M);
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::WoodburyFactorization::solve(const arma::mat& B) const {
  const arma::mat DinvB = B.each_col() % m_Dinv;  // diag(Dinv) * B        (n x m)
  const arma::mat y = LinearAlgebra::solve_lower(m_M_chol_lower, m_Ut * DinvB);
  const arma::mat z = LinearAlgebra::solve_upper(m_M_chol_lower.t(), y);
  return DinvB - m_DinvU * z;
}

void LinearAlgebra::WoodburyFactorization::ensure_whiten_factors() const {
  // O(n*k^2 + k^3) setup for a square factor L of P = D + U U' (L L' = P,
  // L NOT symmetric) whose inverse applies in O(n*k), never forming an
  // n x n factor. Write P = D^{1/2} K D^{1/2} with K = I + W W',
  // W = D^{-1/2} U (n x k). K has a low-rank SYMMETRIC square root (I
  // commutes, unlike D^{1/2}): thin-QR W = Q S, k x k eig S S' = G Lam G',
  // then with Phi = Q G (orthonormal columns)
  //   K^{+-1/2} = I + Phi ( (1+Lam)^{+-1/2} - I ) Phi'.
  // Take L = D^{1/2} K^{1/2}: L L' = D^{1/2} K D^{1/2} = P exactly. Hence
  //   L^{-1}  B = K^{-1/2} (D^{-1/2} B)       (whitenL)
  //   L^{-T} B = D^{-1/2} (K^{-1/2} B)        (whitenLt)
  // and Rtilde = L^{-1} R L^{-T} is symmetric with
  //   log det Rtilde = log det R - log det P.
  if (!m_whiten_Q.is_empty())
    return;
  const arma::vec Dinvhalf = arma::sqrt(m_Dinv);  // D^{-1/2}
  const arma::mat W = m_U.each_col() % Dinvhalf;  // D^{-1/2} U
  arma::mat Q, S;
  arma::qr_econ(Q, S, W);
  arma::vec Lam;
  arma::mat G;
  arma::eig_sym(Lam, G, S * S.t());  // eigenvalues of S S' (>= 0)
  Lam = arma::clamp(Lam, 0.0, arma::datum::inf);
  m_whiten_Dinvhalf = Dinvhalf;
  m_whiten_Q = Q;
  // K^{-1/2} = I + Q [ G diag(1/sqrt(1+Lam) - 1) G' ] Q'
  m_whiten_core = G * arma::diagmat(1.0 / arma::sqrt(1.0 + Lam) - 1.0) * G.t();  // k x k
  // K^{1/2} = I + Q [ G diag(sqrt(1+Lam) - 1) G' ] Q'
  m_unwhiten_core = G * arma::diagmat(arma::sqrt(1.0 + Lam) - 1.0) * G.t();  // k x k
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::WoodburyFactorization::whitenL(const arma::mat& B) const {
  ensure_whiten_factors();
  arma::mat t = B.each_col() % m_whiten_Dinvhalf;            // D^{-1/2} B
  t += m_whiten_Q * (m_whiten_core * (m_whiten_Q.t() * t));  // K^{-1/2} (...)
  return t;
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::WoodburyFactorization::whitenLt(const arma::mat& B) const {
  ensure_whiten_factors();
  arma::mat t = B;
  t += m_whiten_Q * (m_whiten_core * (m_whiten_Q.t() * t));  // K^{-1/2} B
  t.each_col() %= m_whiten_Dinvhalf;                         // D^{-1/2} (...)
  return t;
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::WoodburyFactorization::unwhitenLt(const arma::mat& B) const {
  ensure_whiten_factors();
  arma::mat t = B.each_col() / m_whiten_Dinvhalf;              // D^{1/2} B
  t += m_whiten_Q * (m_unwhiten_core * (m_whiten_Q.t() * t));  // K^{1/2} (...)
  return t;
}

LIBKRIGING_EXPORT double LinearAlgebra::woodbury_logdet(const arma::mat& U, const arma::vec& D) {
  const arma::vec Dinv = 1.0 / D;
  const arma::mat DinvU = U.each_col() % Dinv;
  const arma::mat M = arma::eye<arma::mat>(U.n_cols, U.n_cols) + U.t() * DinvU;
  double val;
  double sign;
  arma::log_det(val, sign, M);
  return arma::sum(arma::log(D)) + val;
}

// Solve A*X=B : X = A \ B
LIBKRIGING_EXPORT arma::mat LinearAlgebra::solve(const arma::mat& A, const arma::mat& B) {
  return arma::solve(A, B, LinearAlgebra::default_solve_opts);
}

// Round-off floor detection (shared by conjugateGradient / conjugateGradientBatched):
// a column stops, unconverged, when a true-residual confirmation is not at
// least 1/cg_stall_factor better than the previous one.
static constexpr double cg_stall_factor = 0.9;

LIBKRIGING_EXPORT arma::mat LinearAlgebra::conjugateGradient(const std::function<arma::vec(const arma::vec&)>& Amul,
                                                             const arma::mat& B,
                                                             arma::uword max_iter,
                                                             double tol,
                                                             const std::function<arma::vec(const arma::vec&)>& Pinv) {
  const bool preconditioned = static_cast<bool>(Pinv);
  const arma::uword n = B.n_rows;
  arma::mat X(n, B.n_cols, arma::fill::zeros);

  // One column's CG solve, factored out so it can be driven from either the
  // parallel-across-columns loop below or a plain serial loop.
  auto solve_one_column = [&](arma::uword c) {
    const arma::vec b = B.col(c);
    const double bnorm = arma::norm(b);
    if (bnorm == 0.0)
      return;  // x=0 already solves A*x=0

    arma::vec x(n, arma::fill::zeros);
    arma::vec r = b;  // b - A*x0, x0 = 0
    arma::vec z = preconditioned ? Pinv(r) : r;
    arma::vec p = z;
    double rz_old = arma::dot(r, z);

    // No periodic restart: resetting the search direction (p = z) every k
    // iterations throws away the Krylov conjugacy and turns CG into a
    // steepest-descent-like method on ill-conditioned GP covariances (measured:
    // n=60, cond(R)=4.5e3, the restarted variant plateaued at a 5e-5 relative
    // residual after 2n iterations where plain CG reached 2e-9; n=160,
    // cond(R)=1.5e8, it stalled at a 0.67 relative error after 5000 iterations
    // where plain CG reached 3e-10). Round-off drift of the recursive residual
    // is handled instead by (1) confirming convergence on the TRUE residual
    // b - A*x before stopping (one extra matvec, only when the recursive one
    // says "converged") and, if it does not confirm, restarting from the true
    // residual (at that point only, close to the solution), and
    // (2) stopping when successive true-residual confirmations stop
    // improving (round-off floor). No window-based stagnation test on the
    // recursive residual: on ill-conditioned GP covariances CG routinely
    // plateaus for hundreds of iterations before converging superlinearly
    // (measured: n=160, cond(R)~1e8, a 200-iteration window stopped the
    // solves at ~1000-1500 iterations, 1e-3 away from the converged ll).
    double last_true_rel = arma::datum::inf;

    for (arma::uword it = 0; it < max_iter; ++it) {
      const arma::vec Ap = Amul(p);
      const double pAp = arma::dot(p, Ap);
      if (!(pAp > 0.0))
        break;  // breakdown guard: shouldn't happen for a genuinely SPD A
      const double alpha = rz_old / pAp;
      x += alpha * p;
      r -= alpha * Ap;
      double rel = arma::norm(r) / bnorm;
      if (rel < tol) {
        r = b - Amul(x);  // confirm on the true residual
        rel = arma::norm(r) / bnorm;
        if (rel < tol)
          break;
        if (rel >= cg_stall_factor * last_true_rel)
          break;  // true residual no longer improving: round-off floor reached
        last_true_rel = rel;
        // restart from the true residual: with the previous direction kept, r is
        // no longer orthogonal to it and the recurrence can diverge
        z = preconditioned ? Pinv(r) : r;
        p = z;
        rz_old = arma::dot(r, z);
        if (!(rz_old > 0.0))
          break;
        continue;
      }
      if (!std::isfinite(rel))
        break;
      z = preconditioned ? Pinv(r) : r;
      const double rz_new = arma::dot(r, z);
      if (!(rz_new > 0.0))
        break;
      p = z + (rz_new / rz_old) * p;
      rz_old = rz_new;
    }
    X.col(c) = x;
  };

  // Each column of B is an independent solve against the same A (accessed
  // only through Amul / Pinv): the columns run in parallel under the thread
  // budget (one column per chunk, disjoint outputs). A matvec called from
  // inside this loop runs its own loops serially (nested OpenMP region).
  libKriging::detail::parallel_for(
      0, static_cast<long>(B.n_cols), 1, libKriging::detail::omp_threads(), B.n_cols >= 4, [&](long lo, long hi) {
        for (long c = lo; c < hi; ++c)
          solve_one_column(static_cast<arma::uword>(c));
      });
  return X;
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::rademacherProbes(arma::uword n, arma::uword nprobe, unsigned seed) {
  // local generator: no side effect on Armadillo's global RNG state
  std::mt19937 gen(seed);
  std::bernoulli_distribution coin(0.5);
  arma::mat probes(n, nprobe, arma::fill::none);
  for (arma::uword c = 0; c < nprobe; ++c)
    for (arma::uword r = 0; r < n; ++r)
      probes.at(r, c) = coin(gen) ? 1.0 : -1.0;
  return probes;
}

LIBKRIGING_EXPORT double LinearAlgebra::stochasticLogDet(const std::function<arma::vec(const arma::vec&)>& Amul,
                                                         arma::uword n,
                                                         arma::uword nprobe,
                                                         arma::uword lanczos_steps,
                                                         const arma::mat& probes) {
  lanczos_steps = std::min(lanczos_steps, n);
  double total = 0.0;
  for (arma::uword p = 0; p < nprobe; ++p) {
    const double znorm = arma::norm(probes.col(p));
    if (znorm == 0.0)
      continue;

    // m-step Lanczos tridiagonalization of A, starting from probes.col(p)/znorm,
    // with full reorthogonalization (lanczos_steps stays modest relative to
    // n, so the extra O(m^2*n) cost is cheap next to the O(m*n^2) matvecs).
    arma::mat V(n, lanczos_steps, arma::fill::none);
    arma::vec alpha(lanczos_steps, arma::fill::zeros);
    arma::vec beta(lanczos_steps, arma::fill::zeros);  // beta(j) links v_{j+1} and v_j, beta(0) unused

    V.col(0) = probes.col(p) / znorm;
    arma::vec v_prev(n, arma::fill::zeros);
    double beta_prev = 0.0;
    arma::uword m_eff = lanczos_steps;
    for (arma::uword j = 0; j < lanczos_steps; ++j) {
      arma::vec w = Amul(V.col(j)) - beta_prev * v_prev;
      alpha(j) = arma::dot(w, V.col(j));
      w -= alpha(j) * V.col(j);
      // full reorthogonalization against all previous Lanczos vectors
      for (arma::uword i = 0; i <= j; ++i)
        w -= arma::dot(w, V.col(i)) * V.col(i);
      const double bj = arma::norm(w);
      if (j + 1 == lanczos_steps)
        break;
      if (bj < 1e-12) {
        m_eff = j + 1;  // invariant subspace found: A*V(:,0:j) stays within span(V(:,0:j))
        break;
      }
      beta(j) = bj;
      V.col(j + 1) = w / bj;
      v_prev = V.col(j);
      beta_prev = bj;
    }

    arma::mat T(m_eff, m_eff, arma::fill::zeros);
    for (arma::uword j = 0; j < m_eff; ++j)
      T(j, j) = alpha(j);
    for (arma::uword j = 0; j + 1 < m_eff; ++j) {
      T(j, j + 1) = beta(j);
      T(j + 1, j) = beta(j);
    }

    arma::vec eigval;
    arma::mat eigvec;
    arma::eig_sym(eigval, eigvec, T);

    double quad = 0.0;
    for (arma::uword j = 0; j < m_eff; ++j) {
      const double lambda = std::max(eigval(j), LinearAlgebra::num_nugget);
      quad += eigvec(0, j) * eigvec(0, j) * std::log(lambda);
    }
    total += quad;  // the leading znorm^2 == n for exact Rademacher entries is folded into the (n/nprobe) below
  }
  return (static_cast<double>(n) / static_cast<double>(nprobe)) * total;
}

LIBKRIGING_EXPORT double LinearAlgebra::stochasticLogDetBatched(
    const std::function<arma::mat(const arma::mat&)>& AmulBatched,
    arma::uword n,
    arma::uword nprobe,
    arma::uword lanczos_steps,
    const arma::mat& probes) {
  // Same estimator as stochasticLogDet above, but every probe's Lanczos
  // recurrence is advanced IN LOCKSTEP: one batched R*[v_1|...|v_nprobe]
  // matvec per step instead of nprobe separate ones. The point is the same
  // as conjugateGradient's column batching -- one device launch (+ one
  // upload) per step instead of nprobe, so kernel-launch/host-sync overhead
  // is amortized -- and it lets the SLQ log-determinant run on the GPU at
  // all (the scalar Amul above only ever ran on the CPU). Bit-for-bit
  // identical to the scalar version up to the matvec backend's own
  // rounding.
  lanczos_steps = std::min(lanczos_steps, n);

  std::vector<arma::mat> V(nprobe);
  arma::mat alpha(lanczos_steps, nprobe, arma::fill::zeros);
  arma::mat beta(lanczos_steps, nprobe, arma::fill::zeros);
  arma::mat v_prev(n, nprobe, arma::fill::zeros);
  arma::vec beta_prev(nprobe, arma::fill::zeros);
  arma::vec znorm(nprobe, arma::fill::zeros);
  arma::uvec m_eff(nprobe);
  m_eff.fill(lanczos_steps);
  // iterating(p): still advancing probe p's Lanczos (false once znorm==0 or
  // an invariant subspace is hit). A non-iterating, non-zero-norm probe is
  // still accumulated below with its m_eff(p).
  std::vector<char> iterating(nprobe, 1);

  for (arma::uword p = 0; p < nprobe; ++p) {
    znorm(p) = arma::norm(probes.col(p));
    if (znorm(p) == 0.0) {
      iterating[p] = 0;
      continue;
    }
    V[p].set_size(n, lanczos_steps);
    V[p].col(0) = probes.col(p) / znorm(p);
  }

  for (arma::uword j = 0; j < lanczos_steps; ++j) {
    arma::mat Vj(n, nprobe, arma::fill::zeros);
    bool any = false;
    for (arma::uword p = 0; p < nprobe; ++p)
      if (iterating[p]) {
        Vj.col(p) = V[p].col(j);
        any = true;
      }
    if (!any)
      break;

    const arma::mat W = AmulBatched(Vj);  // R * Vj, all probes in one launch

    for (arma::uword p = 0; p < nprobe; ++p) {
      if (!iterating[p])
        continue;
      arma::vec w = W.col(p) - beta_prev(p) * v_prev.col(p);
      alpha(j, p) = arma::dot(w, V[p].col(j));
      w -= alpha(j, p) * V[p].col(j);
      for (arma::uword i = 0; i <= j; ++i)
        w -= arma::dot(w, V[p].col(i)) * V[p].col(i);  // full reorthogonalization
      const double bj = arma::norm(w);
      if (j + 1 == lanczos_steps)
        continue;  // last step: alpha(j) computed, no further recurrence
      if (bj < 1e-12) {
        m_eff(p) = j + 1;  // invariant subspace
        iterating[p] = 0;
        continue;
      }
      beta(j, p) = bj;
      V[p].col(j + 1) = w / bj;
      v_prev.col(p) = V[p].col(j);
      beta_prev(p) = bj;
    }
  }

  double total = 0.0;
  for (arma::uword p = 0; p < nprobe; ++p) {
    if (znorm(p) == 0.0)
      continue;
    const arma::uword me = m_eff(p);
    arma::mat T(me, me, arma::fill::zeros);
    for (arma::uword j = 0; j < me; ++j)
      T(j, j) = alpha(j, p);
    for (arma::uword j = 0; j + 1 < me; ++j) {
      T(j, j + 1) = beta(j, p);
      T(j + 1, j) = beta(j, p);
    }
    arma::vec eigval;
    arma::mat eigvec;
    arma::eig_sym(eigval, eigvec, T);
    double quad = 0.0;
    for (arma::uword j = 0; j < me; ++j) {
      const double lambda = std::max(eigval(j), LinearAlgebra::num_nugget);
      quad += eigvec(0, j) * eigvec(0, j) * std::log(lambda);
    }
    total += quad;
  }
  return (static_cast<double>(n) / static_cast<double>(nprobe)) * total;
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::conjugateGradientBatched(
    const std::function<arma::mat(const arma::mat&)>& AmulBatched,
    const arma::mat& B,
    arma::uword max_iter,
    const arma::vec& tol,
    const std::function<arma::mat(const arma::mat&)>& PinvBatched,
    arma::uword* n_unconverged_out,
    const arma::mat* X0) {
  if (tol.n_elem != B.n_cols)
    throw std::invalid_argument("LinearAlgebra::conjugateGradientBatched: tol has " + std::to_string(tol.n_elem)
                                + " entries, expected " + std::to_string(B.n_cols) + " (one per column of B)");
  if (X0 != nullptr && (X0->n_rows != B.n_rows || X0->n_cols != B.n_cols))
    throw std::invalid_argument("LinearAlgebra::conjugateGradientBatched: X0 is " + std::to_string(X0->n_rows) + "x"
                                + std::to_string(X0->n_cols) + ", expected " + std::to_string(B.n_rows) + "x"
                                + std::to_string(B.n_cols) + " (same shape as B)");
  // Block conjugate gradient with a SHARED matvec: every right-hand side
  // (column of B) is still an independent Krylov solve -- no block-CG
  // subspace sharing -- but all still-active columns are advanced in lockstep
  // so AmulBatched / PinvBatched are each invoked ONCE per iteration on the
  // whole n x ncols block instead of once per column. For method cg's
  // matrix-free R*V (which recomputes every transcendental-heavy R_ij on the
  // fly) that turns ncols redundant covariance sweeps per iteration into one.
  // Convergence contract matches LinearAlgebra::conjugateGradient: per
  // column, stop once norm(A*x-b)/norm(b) < tol or after max_iter iterations;
  // same true-residual confirmation and stagnation detection.
  const bool preconditioned = static_cast<bool>(PinvBatched);
  const arma::uword n = B.n_rows;
  const arma::uword ncols = B.n_cols;
  if (ncols == 0)
    return arma::mat(n, ncols, arma::fill::zeros);

  // x0 defaults to 0 (X0 == nullptr): R = B - A*0 = B, same as before this
  // parameter existed. A caller-supplied X0 only changes the STARTING POINT
  // of each column's Krylov iteration, never what it converges to -- see the
  // header comment for why that's still worth having.
  arma::mat Xc = (X0 != nullptr) ? *X0 : arma::mat(n, ncols, arma::fill::zeros);
  arma::mat R = (X0 != nullptr) ? arma::mat(B - AmulBatched(Xc)) : B;
  arma::mat Z = preconditioned ? PinvBatched(R) : R;  // z = M^-1 r
  arma::mat P = Z;
  const arma::rowvec bnorm = arma::sqrt(arma::sum(arma::square(B), 0));
  arma::rowvec rz_old(ncols, arma::fill::zeros);
  for (arma::uword c = 0; c < ncols; ++c)
    rz_old(c) = arma::dot(R.col(c), Z.col(c));

  std::vector<char> active(ncols, 1);
  for (arma::uword c = 0; c < ncols; ++c) {
    if (bnorm(c) == 0.0)
      active[c] = 0;  // x = 0 already solves A*x = 0
    else if (arma::norm(R.col(c)) / bnorm(c) < tol(c))
      active[c] = 0;  // X0 already meets tol for this column (e.g. an unchanged warm-started column)
  }

  // No periodic restart (see LinearAlgebra::conjugateGradient for the
  // measurements): true-residual confirmation, restart from the true residual
  // when it fails; a column stops unconverged when successive
  // confirmations stop improving (round-off floor).
  arma::rowvec alpha_it(ncols, arma::fill::zeros);  // this iteration's step lengths, pass 1 -> pass 2
  arma::rowvec last_true_rel(ncols, arma::fill::value(arma::datum::inf));
  std::vector<char> converged(ncols, 0);
  std::vector<char> restart(ncols, 0);
  for (arma::uword c = 0; c < ncols; ++c) {
    if (!active[c])
      converged[c] = 1;  // zero RHS, or X0 already meets tol
  }

  for (arma::uword it = 0; it < max_iter; ++it) {
    bool any_active = false;
    for (arma::uword c = 0; c < ncols; ++c)
      any_active = any_active || active[c];
    if (!any_active)
      break;

    const arma::mat AP = AmulBatched(P);  // one shared matvec for all columns

    std::vector<arma::uword> to_confirm;
    for (arma::uword c = 0; c < ncols; ++c) {
      if (!active[c])
        continue;
      const double pAp = arma::dot(P.col(c), AP.col(c));
      if (!(pAp > 0.0)) {  // SPD breakdown guard: shouldn't happen for genuinely SPD A
        active[c] = 0;
        continue;
      }
      alpha_it(c) = rz_old(c) / pAp;
      Xc.col(c) += alpha_it(c) * P.col(c);
      R.col(c) -= alpha_it(c) * AP.col(c);
      if (arma::norm(R.col(c)) / bnorm(c) < tol(c))
        to_confirm.push_back(c);
    }

    // Confirm "converged" columns on the TRUE residual, in one shared matvec.
    if (!to_confirm.empty()) {
      const arma::uvec idx = arma::conv_to<arma::uvec>::from(to_confirm);
      const arma::mat AX = AmulBatched(Xc.cols(idx));
      for (arma::uword q = 0; q < idx.n_elem; ++q) {
        const arma::uword c = idx(q);
        R.col(c) = B.col(c) - AX.col(q);
        const double rel = arma::norm(R.col(c)) / bnorm(c);
        if (rel < tol(c)) {
          active[c] = 0;
          converged[c] = 1;
        } else if (rel >= cg_stall_factor * last_true_rel(c)) {
          active[c] = 0;  // round-off floor reached: not converged
        } else {
          last_true_rel(c) = rel;
          restart[c] = 1;  // from the true residual (see LinearAlgebra::conjugateGradient)
        }
      }
    }

    for (arma::uword c = 0; c < ncols; ++c) {
      if (!active[c])
        continue;
      const double rel = arma::norm(R.col(c)) / bnorm(c);
      if (!std::isfinite(rel))
        active[c] = 0;
    }

    if (preconditioned)
      Z = PinvBatched(R);
    for (arma::uword c = 0; c < ncols; ++c) {
      if (!active[c])
        continue;
      const arma::vec z_c = preconditioned ? Z.col(c) : R.col(c);
      const double rz_new = arma::dot(R.col(c), z_c);
      if (!(rz_new > 0.0)) {
        active[c] = 0;
        continue;
      }
      if (restart[c]) {
        P.col(c) = z_c;
        restart[c] = 0;
      } else
        P.col(c) = z_c + (rz_new / rz_old(c)) * P.col(c);
      rz_old(c) = rz_new;
    }
  }

  // A column that never met tol on its TRUE residual (exhausted max_iter,
  // stagnated on the round-off floor, or broke down) is reported as
  // unconverged -- its entry in Xc is the last iterate, not a converged solve.
  arma::uword n_unconverged = 0;
  for (arma::uword c = 0; c < ncols; ++c)
    if (!converged[c])
      ++n_unconverged;  // hit max_iter, stagnated, or broke down without meeting tol
  if (n_unconverged_out != nullptr)
    *n_unconverged_out = n_unconverged;
  LinearAlgebra::cgNonConvergenceWarning(n_unconverged, ncols, n, max_iter);

  return Xc;
}

// Scalar-tol convenience overload (every column shares one tolerance) --
// broadcasts into the per-column vector above.
LIBKRIGING_EXPORT arma::mat LinearAlgebra::conjugateGradientBatched(
    const std::function<arma::mat(const arma::mat&)>& AmulBatched,
    const arma::mat& B,
    arma::uword max_iter,
    double tol,
    const std::function<arma::mat(const arma::mat&)>& PinvBatched,
    arma::uword* n_unconverged_out,
    const arma::mat* X0) {
  return conjugateGradientBatched(
      AmulBatched, B, max_iter, arma::vec(B.n_cols, arma::fill::value(tol)), PinvBatched, n_unconverged_out, X0);
}

// Solve X*A=B : X = B / A

// Solve X*A=B : X = B / A
LIBKRIGING_EXPORT arma::mat LinearAlgebra::rsolve(const arma::mat& A, const arma::mat& B) {
  // Force evaluation of ALL transposes to avoid LAPACK dimension mismatch (MKL ERROR Parameter 7)
  // Explicitly allocate and copy to ensure contiguous memory with correct leading dimensions
  // CRITICAL: MKL's DGELS requires proper matrix layout; views/templates cause Parameter 7 errors

  // Pre-allocate with correct dimensions and copy transposed data
  arma::mat At(A.n_cols, A.n_rows);
  At = A.t();  // Force copy, not view

  arma::mat Bt(B.n_cols, B.n_rows);
  Bt = B.t();  // Force copy, not view

  // Solve and store result
  arma::mat temp = arma::solve(At, Bt, LinearAlgebra::default_solve_opts);

  // Transpose result with explicit allocation
  arma::mat result(temp.n_cols, temp.n_rows);
  result = temp.t();  // Force copy, not view

  return result;
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::crossprod(const arma::mat& A) {
  // Use BLAS GEMM via Armadillo for A^T * A
  // This is faster than manual loops as it uses optimized BLAS library
  return arma::trans(A) * A;
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::tcrossprod(const arma::mat& A) {
  // Use BLAS GEMM via Armadillo for A * A^T
  // This is faster than manual loops as it uses optimized BLAS library
  return A * arma::trans(A);
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::diagcrossprod(const arma::mat& A) {
  return arma::diagmat(arma::sum(arma::square(A), 1));
}

LIBKRIGING_EXPORT arma::colvec LinearAlgebra::diagABA(const arma::mat& A, const arma::mat& B) {
  arma::mat D = trimatu(2 * B);
  D.diag() = B.diag();
  D = (A * D) % A;
  return sum(D, 1);
}

// Fast pointer-based computation of pairwise differences
// Benchmarked to be ~10x faster than the original implementation
// Original: uses division/modulo and armadillo indexing (expensive)
// This version: uses direct pointer access with manual indexing (cache-friendly)
// Now with OpenMP parallelization for large n
LIBKRIGING_EXPORT arma::mat LinearAlgebra::compute_dX(const arma::mat& X) {
  arma::uword n = X.n_rows;
  arma::uword d = X.n_cols;
  arma::mat dX(d, n * n, arma::fill::zeros);

  const double* X_mem = X.memptr();
  double* dX_mem = dX.memptr();

  libKriging::detail::parallel_for(
      0, static_cast<long>(n), 8, libKriging::detail::omp_threads(), n >= 200, [&](long lo, long hi) {
        for (arma::uword i = static_cast<arma::uword>(lo); i < static_cast<arma::uword>(hi); i++) {
          for (arma::uword j = i + 1; j < n; j++) {
            arma::uword ij = i * n + j;
            arma::uword ji = j * n + i;
            for (arma::uword k = 0; k < d; k++) {
              // X is column-major: X(row, col) = X_mem[row + col * n_rows]
              double diff = X_mem[i + k * n] - X_mem[j + k * n];
              // dX is column-major: dX(row, col) = dX_mem[row + col * n_rows]
              dX_mem[k + ij * d] = diff;
              dX_mem[k + ji * d] = diff;
            }
          }
        }
      });

  return dX;
}

LIBKRIGING_EXPORT void LinearAlgebra::covMat_sym_dX(arma::mat* R,
                                                    const arma::mat& dX,
                                                    const arma::vec& theta,
                                                    std::function<double(const arma::vec&, const arma::vec&)> Cov,
                                                    double factor,
                                                    const arma::vec& diag) {
  arma::uword n = (*R).n_rows;

  // First compute off-diagonal elements with OpenMP parallelization
  // Use dynamic scheduling for load balancing (lower triangle has uneven work)
  libKriging::detail::parallel_for(
      0, static_cast<long>(n), 8, libKriging::detail::omp_threads(), n >= 200, [&](long lo, long hi) {
        for (arma::uword i = static_cast<arma::uword>(lo); i < static_cast<arma::uword>(hi); i++) {
          for (arma::uword j = 0; j < i; j++) {
            double cov_val = Cov(dX.col(i * n + j), theta) * factor;
            (*R).at(i, j) = (*R).at(j, i) = cov_val;
          }
        }
      });

  // Then set diagonal
  if (diag.n_elem == 0) {
    for (arma::uword i = 0; i < n; i++) {
      (*R).at(i, i) = factor;  // factor * 1
    }
  } else {
    (*R).diag() = diag;
  }
}

LIBKRIGING_EXPORT void LinearAlgebra::covMat_sym_X(arma::mat* R,
                                                   const arma::mat& X,
                                                   const arma::vec& theta,
                                                   std::function<double(const arma::vec&, const arma::vec&)> Cov,
                                                   double factor,
                                                   const arma::vec& diag) {
  arma::uword n = (*R).n_rows;
  arma::uword d = X.n_rows;

  // Use pointer-based access for better performance
  const double* X_mem = X.memptr();

  // Block size for cache optimization (64 elements fit well in L1 cache)
  const arma::uword BLOCK_SIZE = 64;

  // First compute off-diagonal elements with block-based OpenMP parallelization
  // Use dynamic scheduling because lower triangle has uneven work distribution
  libKriging::detail::parallel_for(
      0,
      static_cast<long>(n),
      static_cast<long>(BLOCK_SIZE),
      libKriging::detail::omp_threads(),
      n >= 200,
      [&](long lo, long hi) {
        // diff: one vector per range (thread-local)
        arma::vec diff(d);
        double* diff_mem = diff.memptr();
        for (arma::uword i = static_cast<arma::uword>(lo); i < static_cast<arma::uword>(hi); i++) {
          for (arma::uword j = 0; j < i; j++) {
            for (arma::uword k = 0; k < d; k++) {
              diff_mem[k] = X_mem[k + i * d] - X_mem[k + j * d];
            }
            double cov_val = Cov(diff, theta) * factor;
            (*R).at(i, j) = (*R).at(j, i) = cov_val;
          }
        }
      });

  // Then set diagonal
  if (diag.n_elem == 0) {
    for (arma::uword i = 0; i < n; i++) {
      (*R).at(i, i) = factor;  // factor * 1
    }
  } else {
    (*R).diag() = diag;
  }
}

LIBKRIGING_EXPORT void LinearAlgebra::covMat_rect(arma::mat* R,
                                                  const arma::mat& X1,
                                                  const arma::mat& X2,
                                                  const arma::vec& theta,
                                                  std::function<double(const arma::vec&, const arma::vec&)> Cov,
                                                  double factor) {
  arma::uword n1 = X1.n_cols;
  arma::uword n2 = X2.n_cols;
  arma::uword d = X1.n_rows;

  // Use pointer-based access for better performance
  const double* X1_mem = X1.memptr();
  const double* X2_mem = X2.memptr();

  // Block size for cache optimization
  const arma::uword BLOCK_SIZE = 64;

  // Block-based parallelization for better cache locality
  // Rectangular matrices have uniform work distribution, use static scheduling
  // the grid of BLOCK_SIZE x BLOCK_SIZE blocks, flattened (was collapse(2)); each
  // range allocates its own diff vector
  const arma::uword total_work = n1 * n2;
  const arma::uword nbj = (n2 + BLOCK_SIZE - 1) / BLOCK_SIZE;
  const arma::uword nblocks = ((n1 + BLOCK_SIZE - 1) / BLOCK_SIZE) * nbj;
  libKriging::detail::parallel_for(
      0, static_cast<long>(nblocks), 1, libKriging::detail::omp_threads(), total_work >= 40000, [&](long lo, long hi) {
        arma::vec diff(d);
        double* diff_mem = diff.memptr();
        for (arma::uword b = static_cast<arma::uword>(lo); b < static_cast<arma::uword>(hi); b++) {
          const arma::uword bi = (b / nbj) * BLOCK_SIZE, bj = (b % nbj) * BLOCK_SIZE;
          const arma::uword block_end_i = std::min(bi + BLOCK_SIZE, n1);
          const arma::uword block_end_j = std::min(bj + BLOCK_SIZE, n2);
          for (arma::uword i = bi; i < block_end_i; i++) {
            for (arma::uword j = bj; j < block_end_j; j++) {
              for (arma::uword k = 0; k < d; k++) {
                diff_mem[k] = X1_mem[k + i * d] - X2_mem[k + j * d];
              }
              (*R).at(i, j) = Cov(diff, theta) * factor;
            }
          }
        }
      });
}

// Efficient computation of trace(A * B) = sum_i sum_j A(i,j) * B(j,i)
// This avoids the explicit matrix multiplication A * B
LIBKRIGING_EXPORT double LinearAlgebra::trace_prod(const arma::mat& A, const arma::mat& B) {
  arma::uword n = A.n_rows;
  arma::uword m = A.n_cols;

  if (B.n_rows != m || B.n_cols != n) {
    throw std::invalid_argument("trace_prod: incompatible matrix dimensions");
  }

  double sum = 0.0;
  const double* A_mem = A.memptr();
  const double* B_mem = B.memptr();

  // A is stored column-major: A(i,j) = A_mem[i + j*n]
  // B is stored column-major: B(i,j) = B_mem[i + j*m]
  // We need: sum_i sum_j A(i,j) * B(j,i)
  //        = sum_i sum_j A_mem[i + j*n] * B_mem[j + i*m]

  for (arma::uword j = 0; j < m; j++) {
    for (arma::uword i = 0; i < n; i++) {
      sum += A_mem[i + j * n] * B_mem[j + i * m];
    }
  }

  return sum;
}
#if defined(__APPLE__)
// BLAS dtrsv, declared here: Armadillo wraps no Level-2 triangular solve. The
// Fortran entry point Armadillo's own LAPACK calls use (Accelerate's legacy one;
// OpenBLAS's in an ALLOW_OPENBLAS_MACOS build), with Armadillo's integer type and,
// as Armadillo, the hidden lengths of the character arguments.
extern "C" void dtrsv_(const char* uplo,
                       const char* trans,
                       const char* diag,
                       const arma::blas_int* n,
                       const double* a,
                       const arma::blas_int* lda,
                       double* x,
                       const arma::blas_int* incx
#if defined(ARMA_USE_FORTRAN_HIDDEN_ARGS)
                       ,
                       arma::blas_len uplo_len,
                       arma::blas_len trans_len,
                       arma::blas_len diag_len
#endif
);

namespace {
// Few right-hand sides: BLAS dtrsv on each column instead of arma::solve(trimat),
// i.e. LAPACK dtrtrs, i.e. dtrsm. Accelerate's dtrsm is not reproducible on
// Apple M2 Pro (GitHub macos-latest 5-vCPU runners, macOS 26): with 1, 3 or 5
// columns it changes kernel from one call to the next, after a few calls in a
// process and then by periods, and the rounding differs, so the same fit gave
// a different model at each call (#507: 4 to 10 distinct models out of 10,
// even single-threaded). dtrsv (all variants), dpotrf, dgemm, dgemv, dsyrk, ddot
// and dtrsm with 2, 4, 7, 8 and 80 columns gave bit-identical results there; no
// such switch on M1 runners or on an M4. Up to kTrsvMaxCols columns (an O(n^2)
// cost each, beside the O(n^3) factorization), dtrsm above it.
// Same decision as arma::solve: its condition estimate (dtrcon, 1-norm), and
// below machine epsilon (or NaN) the arma::solve path itself, approximate
// solution included. False: use arma::solve.
constexpr arma::uword kTrsvMaxCols = 8;

bool trsv_solve(const arma::mat& T, const arma::mat& B, char uplo, arma::mat& out) {
  if (B.n_cols == 0 || B.n_cols > kTrsvMaxCols || T.n_rows != T.n_cols || T.n_rows != B.n_rows || T.n_rows == 0
      || T.n_rows > static_cast<arma::uword>(std::numeric_limits<arma::blas_int>::max()))
    return false;
  arma::blas_int n = static_cast<arma::blas_int>(T.n_rows), info = 0;
  char norm = '1', diag = 'N', trans = 'N';
  double rcond = 0.0;
  arma::vec work(3 * T.n_rows);
  arma::Col<arma::blas_int> iwork(T.n_rows);
  arma::lapack::trcon(
      &norm, &uplo, &diag, &n, const_cast<double*>(T.memptr()), &n, &rcond, work.memptr(), iwork.memptr(), &info);
  if (info != 0 || !(rcond >= std::numeric_limits<double>::epsilon()))
    return false;
  out = B;
  const arma::blas_int one = 1;
  for (arma::uword j = 0; j < out.n_cols; ++j)
    dtrsv_(&uplo,
           &trans,
           &diag,
           &n,
           T.memptr(),
           &n,
           out.colptr(j),
           &one
#if defined(ARMA_USE_FORTRAN_HIDDEN_ARGS)
           ,
           1,
           1,
           1
#endif
    );
  return true;
}
}  // namespace
#endif

LIBKRIGING_EXPORT arma::mat LinearAlgebra::solve_lower(const arma::mat& L, const arma::mat& B) {
#if defined(__APPLE__)
  arma::mat x;
  if (trsv_solve(L, B, 'L', x))
    return x;
#endif
  return arma::solve(arma::trimatl(L), B);
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::solve_upper(const arma::mat& U, const arma::mat& B) {
#if defined(__APPLE__)
  arma::mat x;
  if (trsv_solve(U, B, 'U', x))
    return x;
#endif
  return arma::solve(arma::trimatu(U), B);
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::rsolve_upper(const arma::mat& U, const arma::mat& B) {
  // X*U = B → U'*X' = B' → X = solve_lower(U', B')'
  return LinearAlgebra::solve_lower(U.t(), B.t()).t();
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::inv_sympd(const arma::mat& L) {
  // (L L')^-1 from the Cholesky factor with LAPACK *potri: 2n^3/3 flops,
  // against 2n^3 for the two triangular solves on the identity (kept as the
  // fallback, e.g. for a zero on the diagonal of L).
  arma::mat Rinv = L;
  char uplo = 'L';
  arma::blas_int n = static_cast<arma::blas_int>(L.n_rows);
  arma::blas_int info = 0;
  if (n > 0)
    arma::lapack::potri(&uplo, &n, Rinv.memptr(), &n, &info);
  if (info == 0 && n > 0) {
    Rinv = arma::symmatl(Rinv);
    // O(n^2) check of the potri result against two triangular solves with the
    // same L, on a fixed vector. A correct potri agrees to 3e-13 (measured up
    // to n = 1500, cond(R) = 4e15); Accelerate's potri intermittently returned
    // a wrong inverse on 5-core macOS runners (gauss n = 750: LL gradient 2.7e10
    // against 3.4e3, LL unchanged; docs/dev/rationalization/T9-blas-backends-ci.md,
    // #452). Then the solves are used instead.
    arma::vec v(L.n_rows);
    for (arma::uword i = 0; i < v.n_elem; ++i)
      v.at(i) = std::fmod(0.5 + static_cast<double>(i + 1) * 0.6180339887498949, 1.0) - 0.5;
    // two LAPACK *trtrs on the vector (O(n^2), no copy of L, no condition
    // estimate as arma::solve does: those cost 35 to 100 % of potri itself)
    arma::vec w = v;
    char lo = 'L', no = 'N', tr = 'T', nonunit = 'N';
    arma::blas_int one = 1, info_w = 0, info_wt = 0;
    arma::lapack::trtrs(&lo, &no, &nonunit, &n, &one, const_cast<double*>(L.memptr()), &n, w.memptr(), &n, &info_w);
    arma::lapack::trtrs(&lo, &tr, &nonunit, &n, &one, const_cast<double*>(L.memptr()), &n, w.memptr(), &n, &info_wt);
    if (info_w != 0 || info_wt != 0 || !(arma::norm(Rinv * v - w, "inf") <= 1e-8 * arma::norm(w, "inf")))
      info = -1;
  }
  if (info != 0)
    return arma::solve(arma::trimatu(L.t()), arma::solve(arma::trimatl(L), arma::eye(L.n_rows, L.n_rows)));
  return Rinv;
}

LIBKRIGING_EXPORT arma::mat LinearAlgebra::chol_upper(const arma::mat& A) {
  return arma::chol(A);
}

LIBKRIGING_EXPORT void LinearAlgebra::qr_econ(arma::mat& Q, arma::mat& R, const arma::mat& A) {
  arma::qr_econ(Q, R, A);
}

LIBKRIGING_EXPORT bool LinearAlgebra::eig_sym(arma::vec& eigval, arma::mat& eigvec, const arma::mat& A) {
  return arma::eig_sym(eigval, eigvec, A);
}
