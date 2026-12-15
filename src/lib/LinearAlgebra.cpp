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
#include "OmpLoops.hpp"
#include "ParallelFor.hpp"
#include "ThreadBudget.hpp"

#include <cstdlib>
#include <limits>
#include <mutex>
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
      arma::cout << "[WARNING] Added " << LinearAlgebra::num_nugget << " * 10^" << inc_cond << " numerical nugget to force Cholesky decomposition" << arma::endl;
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
