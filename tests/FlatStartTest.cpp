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
 * @file FlatStartTest.cpp
 * @brief Flat starting points of the Kriging multistart (#517).
 *
 * With a product kernel, a start with a short range in a few of the d inputs
 * has every off-diagonal correlation ~ 0: R ~ I and the log-likelihood is the
 * same for any theta, so its gradient is zero and BFGS stops at the start.
 * For log-uniform random starts this is the rule in d >= 30, and the fit was
 * the constant predictor (bench/duqling: moon31, Gfunction40, onehundred).
 * Optim::set_flat_start_correlation (default 1e-3) moves such starts towards
 * the upper bound; 0 restores the former starts.
 */

namespace {

struct RestoreFlat {
  double value = Optim::get_flat_start_correlation();
  ~RestoreFlat() { Optim::set_flat_start_correlation(value); }
};

// y = sum over the first `active` inputs of sin(2 pi f_j x_j), frequencies f_j in [0.5, 1.5]
arma::vec sin_fun(const arma::mat& X, const arma::rowvec& f, arma::uword active) {
  arma::vec y(X.n_rows, arma::fill::zeros);
  for (arma::uword j = 0; j < active; ++j)
    y += arma::sin(2 * arma::datum::pi * f(j) * X.col(j));
  return y;
}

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
              double flat) {
  Optim::set_flat_start_correlation(flat);
  Kriging k("matern5_2", noise);
  k.fit(y, X, Trend::RegressionModel::Constant, true, "BFGS4", "LL", Kriging::Parameters{});
  const arma::vec m = std::get<0>(k.predict(Xt, false, false, false));
  const double q2 = 1.0 - arma::accu(arma::square(m - yt)) / arma::accu(arma::square(yt - arma::mean(yt)));
  return {k.logLikelihood(), q2, k.theta()};
}

}  // namespace

TEST_CASE("flat starts: d = 40, the fit is no longer the constant predictor", "[flatstart]") {
  RestoreFlat restore;
  arma::arma_rng::set_seed(517);
  const arma::mat X = arma::randu(200, 40), Xt = arma::randu(200, 40);
  const arma::rowvec f = 0.5 + arma::randu<arma::rowvec>(40);
  const arma::vec y = sin_fun(X, f, 4), yt = sin_fun(Xt, f, 4);
  for (auto noise : {Kriging::NoiseModel::None, Kriging::NoiseModel::Nugget}) {
    const FitResult before = fit(X, y, Xt, yt, noise, 0.0);  // starts of 2.0.0-rc2
    const FitResult after = fit(X, y, Xt, yt, noise, 1e-3);  // default
    INFO("noise model " << static_cast<int>(noise) << ": LL " << before.ll << " -> " << after.ll << ", Q2 " << before.q2
                        << " -> " << after.q2);
    CHECK(before.q2 < 0.1);  // the constant predictor (the defect)
    CHECK(after.q2 > 0.5);
    CHECK(after.ll > before.ll + 50.0);
  }
}

TEST_CASE("flat starts: no start moved in low dimension, same fit", "[flatstart]") {
  // d = 3: no random start is flat (mean nearest-neighbour correlation of
  // the starts >= 0.5 on such designs), so the fit is the former one exactly
  RestoreFlat restore;
  arma::arma_rng::set_seed(42);
  const arma::mat X = arma::randu(100, 3);
  const arma::vec y = sin_fun(X, 0.5 + arma::randu<arma::rowvec>(3), 3);
  const FitResult before = fit(X, y, X, y, Kriging::NoiseModel::None, 0.0);
  const FitResult after = fit(X, y, X, y, Kriging::NoiseModel::None, 1e-3);
  CHECK(arma::approx_equal(before.theta, after.theta, "absdiff", 0.0));
  CHECK(before.ll == after.ll);
}
