// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/Kriging.hpp"
#include "libKriging/Optim.hpp"
#include <cmath>
// clang-format on

/**
 * @file ThetaUpperExtensionTest.cpp
 * @brief Extension of the theta upper bound of the Kriging fit (#519).
 *
 * An input with no or a linear effect wants a range far above the data scale:
 * the log-likelihood keeps improving with it, and with the upper bound of
 * Optim::theta_upper_factor (10 x the input range) the BFGS runs end on the
 * bound (bench/duqling: friedman20, welch20, linear21: up to 21 of the ranges).
 * Optim::set_theta_upper_limit_factor (default 1000) multiplies the bound of
 * such ranges by 10 and continues BFGS from there, up to that factor; a value
 * <= theta_upper_factor restores the former fits.
 */

namespace {

struct RestoreLimit {
  double value = Optim::get_theta_upper_limit_factor();
  ~RestoreLimit() { Optim::set_theta_upper_limit_factor(value); }
};

struct FitResult {
  double ll;
  double q2;
  arma::vec theta;
};

FitResult fit(const arma::mat& X,
              const arma::vec& y,
              const arma::mat& Xt,
              const arma::vec& yt,
              Kriging::NoiseModel noise,
              double limit) {
  Optim::set_theta_upper_limit_factor(limit);
  Kriging k("matern5_2", noise);
  k.fit(y, X, Trend::RegressionModel::Constant, true, "BFGS4", "LL", Kriging::Parameters{});
  const arma::vec m = std::get<0>(k.predict(Xt, false, false, false));
  const double q2 = 1.0 - arma::accu(arma::square(m - yt)) / arma::accu(arma::square(yt - arma::mean(yt)));
  return {k.logLikelihood(), q2, k.theta()};
}

// y = sin(2 pi x1) + x2 + x3: x2, x3 linear, x4..x6 inactive
arma::vec lin_fun(const arma::mat& X) {
  return arma::sin(2 * arma::datum::pi * X.col(0)) + X.col(1) + X.col(2);
}

}  // namespace

TEST_CASE("theta upper bound: the ranges at the bound are extended", "[thetaupper]") {
  RestoreLimit restore;
  arma::arma_rng::set_seed(519);
  const arma::mat X = arma::randu(150, 6), Xt = arma::randu(200, 6);
  const arma::vec y = lin_fun(X), yt = lin_fun(Xt);
  const arma::vec range = (arma::max(X, 0) - arma::min(X, 0)).t();
  for (auto noise : {Kriging::NoiseModel::None, Kriging::NoiseModel::Nugget}) {
    const FitResult before = fit(X, y, Xt, yt, noise, 0.0);    // fits of 2.0.0-rc2
    const FitResult after = fit(X, y, Xt, yt, noise, 1000.0);  // default
    const arma::vec r_before = before.theta / range, r_after = after.theta / range;
    INFO("noise model " << static_cast<int>(noise) << ": LL " << before.ll << " -> " << after.ll << ", Q2 " << before.q2
                        << " -> " << after.q2 << "\ntheta / range before " << r_before.t() << "theta / range after "
                        << r_after.t());
    CHECK(arma::max(r_before) <= 10.0 * (1 + 1e-9));
    CHECK(arma::accu(r_before > 9.99) >= 2);  // ranges stopped by the bound (the defect)
    CHECK(arma::max(r_after) > 10.0);
    CHECK(arma::max(r_after) <= 1000.0 * (1 + 1e-9));
    CHECK(after.ll > before.ll);
    CHECK(after.q2 >= before.q2 - 1e-3);
  }
}

TEST_CASE("theta upper bound: no range at the bound, same fit", "[thetaupper]") {
  // every input active at a short range: no BFGS run ends on the upper
  // bound, so the fit is the former one exactly
  RestoreLimit restore;
  arma::arma_rng::set_seed(42);
  const arma::mat X = arma::randu(100, 2);
  const arma::vec y = arma::sin(6 * arma::datum::pi * X.col(0)) % arma::cos(5 * arma::datum::pi * X.col(1));
  const FitResult before = fit(X, y, X, y, Kriging::NoiseModel::None, 0.0);
  const FitResult after = fit(X, y, X, y, Kriging::NoiseModel::None, 1000.0);
  CHECK(arma::approx_equal(before.theta, after.theta, "absdiff", 0.0));
  CHECK(before.ll == after.ll);
}

TEST_CASE("theta upper bound: extended for the iterative fit too", "[thetaupper][iterative]") {
  RestoreLimit restore;
  arma::arma_rng::set_seed(519);
  const arma::mat X = arma::randu(120, 4);
  const arma::vec y = lin_fun(X);  // x2, x3 linear, x4 inactive
  const arma::vec range = (arma::max(X, 0) - arma::min(X, 0)).t();
  const arma::mat start = 0.5 * arma::ones(1, 4);
  auto run = [&](double limit) {
    Optim::set_theta_upper_limit_factor(limit);
    Kriging::Parameters p;
    p.theta = start;
    Kriging k("matern5_2");
    k.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS", "LL", p, "iterative");
    return std::make_pair(arma::vec(k.theta() / range), std::get<0>(k.logLikelihoodFun(k.theta(), false, false)));
  };
  const auto before = run(0.0);
  const auto after = run(1000.0);
  INFO("LL (exact) " << before.second << " -> " << after.second << "\ntheta / range before " << before.first.t()
                     << "theta / range after " << after.first.t());
  CHECK(arma::max(before.first) <= 10.0 * (1 + 1e-9));
  CHECK(arma::max(before.first) > 9.99);
  CHECK(arma::max(after.first) > 10.0);
  CHECK(arma::max(after.first) <= 1000.0 * (1 + 1e-9));
  CHECK(after.second > before.second);
}
