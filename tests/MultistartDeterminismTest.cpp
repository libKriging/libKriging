// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/Kriging.hpp"
#include "libKriging/MLPKriging.hpp"
#include "libKriging/Parallel.hpp"
#include "libKriging/Trend.hpp"
#include "libKriging/WarpKriging.hpp"
#include <cstdlib>
#include <string>
#include <vector>
// clang-format on

// The multistart fits of WarpKriging and MLPKriging do not depend on the start
// delay of the workers: at a given pool size, bit-identical whatever the delay
// and from one run to the next. This is what allows a default start delay of
// 0 ms (#468, docs/dev/parallel.md; bench/thread-budget/start_delay_study.cpp
// for the measurement). Run on every CI platform (BLAS backends, sanitizers).
// The pool size is not compared across: it sets the BLAS threads of each start
// (the budget for a pool of 1, a share of it for several workers), and with
// MKL the rounding depends on the BLAS thread count (oneMKL CI job: pool 1 and
// pool 2 differ at 1e-10 on the log-likelihood, then the best start can differ).

using namespace libKriging;

namespace {
struct Fit {
  double ll;
  arma::vec theta;
  arma::vec pred;
};

struct Restore {
  int pool = Parallel::get_thread_pool_size();
  int delay = Parallel::get_thread_start_delay_ms();
  ~Restore() {
    Parallel::set_thread_pool_size(pool);
    Parallel::set_thread_start_delay_ms(delay);
  }
};

void data(arma::mat& X, arma::vec& y, arma::mat& Xn, arma::uword n, arma::uword d) {
  arma::arma_rng::set_seed(7);
  X = arma::randu<arma::mat>(n, d);
  y = arma::sin(6 * X.col(0)) % arma::exp(X.col(d - 1)) + arma::square(X.col(0) - 0.3);
  Xn = arma::randu<arma::mat>(20, d);
}

Fit warp_fit(const arma::mat& X, const arma::vec& y, const arma::mat& Xn) {
  arma::arma_rng::set_seed(123);
  WarpKriging m(std::vector<std::string>(X.n_cols, "kumaraswamy"), "matern5_2");
  m.fit(y, X, Trend::RegressionModel::Constant, true, "BFGS8", "LL");
  return {m.logLikelihood(), m.theta(), std::get<0>(m.predict(Xn, false, false, false))};
}

Fit mlp_fit(const arma::mat& X, const arma::vec& y, const arma::mat& Xn) {
  arma::arma_rng::set_seed(123);
  MLPKriging m(std::vector<arma::uword>{8}, 2, "selu", "matern5_2");
  m.fit(y, X, Trend::RegressionModel::Constant, true, "BFGS4", "LL");
  return {m.logLikelihood(), m.theta(), std::get<0>(m.predict(Xn, false, false, false))};
}

void check_same(const Fit& a, const Fit& ref) {
  CHECK(a.ll == ref.ll);
  CHECK(arma::approx_equal(a.theta, ref.theta, "absdiff", 0.0));
  CHECK(arma::approx_equal(a.pred, ref.pred, "absdiff", 0.0));
}

template <class F>
void check_start_delay(F fit) {
  Restore restore;
  // pool sizes: sequential, automatic (the thread budget), more workers than cores
  for (const int pool : {1, 0, 8}) {
    Parallel::set_thread_pool_size(pool);
    Parallel::set_thread_start_delay_ms(0);
    const Fit ref = fit();
    for (const int delay : {0, 0, 2, 10}) {
      INFO("pool " << pool << ", start delay " << delay << " ms against 0 ms");
      Parallel::set_thread_start_delay_ms(delay);
      check_same(fit(), ref);
    }
  }
}
}  // namespace

TEST_CASE("Start delay default is 0 ms", "[multistart]") {
  if (std::getenv("LK_THREAD_START_DELAY_MS") == nullptr)
    CHECK(Parallel::get_thread_start_delay_ms() == 0);
}

TEST_CASE("WarpKriging multistart: same fit whatever the start delay", "[multistart]") {
  arma::mat X, Xn;
  arma::vec y;
  data(X, y, Xn, 60, 2);
  check_start_delay([&] { return warp_fit(X, y, Xn); });
}

TEST_CASE("MLPKriging multistart: same fit whatever the start delay", "[multistart]") {
  arma::mat X, Xn;
  arma::vec y;
  data(X, y, Xn, 40, 2);
  check_start_delay([&] { return mlp_fit(X, y, Xn); });
}

// The multistart starting points are drawn from the seed of the fits (123, or
// Random::reset_seed): a simulate(seed) run before must not change them. It
// did up to 1.2.2 (simulate reseeded with Random::reset_seed), so that a
// fit depended on the simulations run before it in the thread (#471: the
// sklearn check_estimator of MLPKrigingRegressor failed only after
// KrigingRegressor.sample_y(random_state=42)).
TEST_CASE("Multistart fits do not depend on an earlier simulate(seed)", "[multistart]") {
  arma::mat X, Xn;
  arma::vec y;
  data(X, y, Xn, 40, 2);
  Kriging k("matern5_2");
  k.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS4", "LL");

  auto kriging_fit = [&] {
    Kriging m("matern5_2");
    m.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS4", "LL");
    return Fit{m.logLikelihood(), m.theta(), std::get<0>(m.predict(Xn, false, false, false))};
  };
  arma::arma_rng::set_seed(11);
  const arma::mat X_u = arma::randu<arma::mat>(3, 2);  // new points (neither in X nor in Xn)
  const arma::vec y_u = arma::sin(6 * X_u.col(0));
  const Fit kriging_ref = kriging_fit();
  const Fit mlp_ref = mlp_fit(X, y, Xn);
  for (const int seed : {42, 0, 7}) {
    INFO("after simulate(seed = " << seed << ")");
    k.simulate(5, seed, Xn);
    check_same(kriging_fit(), kriging_ref);
    k.simulate(5, seed, Xn, true);
    k.update_simulate(y_u, X_u);
    check_same(mlp_fit(X, y, Xn), mlp_ref);
  }
}

// Two fits of the same data in one process are bit-identical (docs/dev/FAQ.md),
// on the data of sklearn's check_fit_idempotent (X ~ N(100, 1), y pure noise,
// gauss, no normalization): on such data the optimum moves with any rounding
// difference (under valgrind the log-likelihood moves by 4e-2), so this checks
// that nothing in a fit depends on the run (thread timing, BLAS work split).
// MLPKrigingRegressor failed check_fit_idempotent on the macOS arm64 job
// (Accelerate) of #506 and nowhere else; registered a second time on macOS with
// VECLIB_MAXIMUM_THREADS=1 (Accelerate single-threaded in the whole process).
TEST_CASE("MLPKriging: two fits of the same noisy data are bit-identical", "[multistart][idempotent]") {
  arma::arma_rng::set_seed(0);
  const arma::mat X = 100.0 + arma::randn<arma::mat>(80, 2);
  const arma::vec y = arma::randn<arma::vec>(80);
  const arma::mat Xn = 100.0 + arma::randn<arma::mat>(20, 2);
  auto fit = [&] {
    MLPKriging m(std::vector<arma::uword>{8}, 2, "selu", "gauss");
    m.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS4", "LL");
    return Fit{m.logLikelihood(), m.theta(), std::get<0>(m.predict(Xn, false, false, false))};
  };
  // One refit, as check_fit_idempotent: each fit costs ~5 min under valgrind
  // (Memcheck job, 180 min limit).
  const Fit ref = fit();
  const Fit f = fit();
  INFO("refit: LL " << f.ll << " vs " << ref.ll << ", theta " << f.theta.t() << " vs " << ref.theta.t());
  check_same(f, ref);
}
