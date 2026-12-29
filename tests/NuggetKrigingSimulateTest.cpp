// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/Kriging.hpp"
// clang-format on

TEST_CASE("NuggetKrigingSimulateTest - Check predict is consistent with simulate", "[simulate][nuggetkriging]") {
  arma::arma_rng::set_seed(123);

  // Generate test data with nugget
  const arma::uword n = 25;
  const arma::uword d = 2;
  arma::mat X(n, d, arma::fill::randu);
  arma::colvec y(n);

  // Use a simple function with noise
  for (arma::uword i = 0; i < n; ++i) {
    double x1 = X(i, 0);
    double x2 = X(i, 1);
    y(i) = std::sin(3.0 * x1) + std::cos(5.0 * x2) + 0.1 * arma::randn();
  }

  // Fit NuggetKriging model
  Kriging nk("gauss", Kriging::NoiseModel::Nugget);
  Kriging::Parameters params{std::nullopt, true, std::nullopt, true, std::nullopt, true, std::nullopt, true};
  nk.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS", "LL", params);

  // Test points for prediction/simulation
  const arma::uword n_test = 10;
  arma::mat X_test(n_test, d, arma::fill::randu);

  SECTION("Empirical mean from simulations matches prediction mean") {
    // Get analytical prediction
    auto [mean_pred, stdev_pred, cov, md, sd] = nk.predict(X_test, true, false, false);

    // Run many simulations
    const int n_sim = 1000;
    arma::mat sims = nk.simulate(
        n_sim, 456, X_test, /*with_nugget=*/false, /*will_update=*/false);  // without nugget for comparison

    // Compute empirical mean
    arma::vec mean_sim = arma::mean(sims, 1);

    const double tol = 0.2;

    for (arma::uword i = 0; i < n_test; ++i) {
      double diff = std::abs(mean_pred(i) - mean_sim(i));

      INFO("Point " << i);
      INFO("Predicted mean: " << mean_pred(i));
      INFO("Simulated mean: " << mean_sim(i));
      INFO("Absolute error: " << diff);

      CHECK(diff < tol);
    }
  }

  SECTION("Empirical stdev from simulations matches prediction stdev") {
    // Get analytical prediction
    auto [mean_pred, stdev_pred, cov, md, sd] = nk.predict(X_test, true, false, false);

    // Run many simulations WITHOUT nugget to compare with process stdev
    const int n_sim = 1000;
    arma::mat sims = nk.simulate(n_sim, 789, X_test, /*with_nugget=*/false, /*will_update=*/false);  // without nugget

    // Compute empirical standard deviation
    arma::vec stdev_sim = arma::stddev(sims, 0, 1);

    // Note: stdev_pred includes nugget, but simulations are without nugget
    // So we should compare with process stdev (excluding nugget)
    // The nugget adds variance: stdev_total^2 = stdev_process^2 + nugget
    double nugget_val = nk.nugget();
    arma::vec stdev_process = arma::sqrt(arma::square(stdev_pred) - nugget_val);

    const double tol = 0.15;

    for (arma::uword i = 0; i < n_test; ++i) {
      double diff = std::abs(stdev_process(i) - stdev_sim(i));

      INFO("Point " << i);
      INFO("Predicted total stdev: " << stdev_pred(i));
      INFO("Predicted process stdev: " << stdev_process(i));
      INFO("Simulated stdev (no nugget): " << stdev_sim(i));
      INFO("Nugget: " << nugget_val);
      INFO("Absolute error: " << diff);

      CHECK(diff < tol);
    }
  }

  SECTION("Simulations do NOT reproduce training data exactly (nugget effect)") {
    // Unlike standard Kriging, nugget kriging simulations at training points
    // should not exactly match training data (due to nugget/noise)
    const int n_sim = 500;
    arma::mat sims = nk.simulate(n_sim, 111, X, /*with_nugget=*/false, /*will_update=*/false);  // without nugget

    // Mean should be reasonably close but not exact
    arma::vec mean_sim = arma::mean(sims, 1);

    // Check that at least some points have non-trivial difference
    int n_different = 0;
    for (arma::uword i = 0; i < n; ++i) {
      double diff = std::abs(y(i) - mean_sim(i));
      if (diff > 0.05) {  // Threshold for "different"
        n_different++;
      }
    }

    INFO("Number of training points with |y - sim_mean| > 0.05: " << n_different);
    INFO("Nugget value: " << nk.nugget());

    // At least some points should show the nugget effect
    CHECK(n_different > 0);
  }
}

TEST_CASE("NuggetKrigingSimulateTest - default of simulate without with_nugget", "[simulate][nuggetkriging]") {
  // Without with_nugget, a nugget model simulates the noisy response (with_nugget=true), as
  // the R / Python / Julia bindings, with every method (simulateVecchia / simulateNystrom too). Up to
  // 2.0.0-rc5 the C++ default was the latent process.
  arma::arma_rng::set_seed(7);
  const arma::uword n = 30;
  arma::mat X(n, 2, arma::fill::randu);
  arma::vec y = arma::sin(3.0 * X.col(0)) + arma::cos(5.0 * X.col(1)) + 0.1 * arma::randn(n);
  arma::mat Xt(8, 2, arma::fill::randu);
  arma::mat X_u(2, 2, arma::fill::randu);
  arma::vec y_u = arma::sin(3.0 * X_u.col(0)) + arma::cos(5.0 * X_u.col(1));

  Kriging k("matern5_2", Kriging::NoiseModel::Nugget);
  k.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS", "LL");
  REQUIRE(k.nugget() > 0);

  const arma::mat with = k.simulate(5, 11, Xt, /*with_nugget=*/true, /*will_update=*/false);
  const arma::mat without = k.simulate(5, 11, Xt, /*with_nugget=*/false, /*will_update=*/false);
  CHECK(arma::approx_equal(k.simulate(5, 11, Xt), with, "absdiff", 0.0));
  CHECK(arma::approx_equal(k.simulate(5, 11, Xt, "exact"), with, "absdiff", 0.0));
  CHECK_FALSE(arma::approx_equal(with, without, "absdiff", 1e-12));
  CHECK(arma::approx_equal(k.simulate(5, 11, Xt, "vecchia"), k.simulateVecchia(5, 11, Xt, 0, true), "absdiff", 0.0));

  // will_update=true without with_nugget: update_simulate re-adds the nugget, as with_nugget=true
  k.simulate(5, 11, Xt, /*will_update=*/true);
  const arma::mat up_default = k.update_simulate(y_u, X_u);
  k.simulate(5, 11, Xt, /*with_nugget=*/true, /*will_update=*/true);
  CHECK(arma::approx_equal(k.update_simulate(y_u, X_u), up_default, "absdiff", 0.0));

  Kriging kn("matern5_2", Kriging::NoiseModel::Nugget);
  kn.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS", "LL", {}, "nystrom(20)");
  CHECK(arma::approx_equal(kn.simulate(5, 11, Xt, "nystrom"), kn.simulateNystrom(5, 11, Xt), "absdiff", 0.0));
  // simulateVecchia / simulateNystrom default to with_nugget=true, as simulate()
  CHECK(arma::approx_equal(k.simulateVecchia(5, 11, Xt), k.simulateVecchia(5, 11, Xt, 0, true), "absdiff", 0.0));
  CHECK(arma::approx_equal(kn.simulateNystrom(5, 11, Xt), kn.simulateNystrom(5, 11, Xt, true), "absdiff", 0.0));
  CHECK(arma::approx_equal(
      kn.simulate(5, 11, Xt, false, false, "nystrom"), kn.simulateNystrom(5, 11, Xt, false), "absdiff", 0.0));
  CHECK_FALSE(
      arma::approx_equal(kn.simulateNystrom(5, 11, Xt), kn.simulateNystrom(5, 11, Xt, false), "absdiff", 1e-12));
}
