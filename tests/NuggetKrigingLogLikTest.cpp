// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/Kriging.hpp"
#include <cmath>
#include <string>
#include <utility>

// clang-format on

TEST_CASE("NuggetKriging gradient verification with fixed parameters", "[gradient][loglik][nugget]") {
  // Create a simple test case
  arma::mat X = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}, {0.5, 0.5}, {0.3, 0.7}};

  arma::vec y = {0.0, 1.0, 1.0, 2.0, 1.0, 0.8};

  // Fit the model WITHOUT optimization - use fixed parameters
  Kriging nk("gauss", Kriging::NoiseModel::Nugget);
  Kriging::Parameters parameters;
  parameters.theta = arma::mat{{0.5, 0.5}};  // Fixed theta
  parameters.is_theta_estim = false;         // Don't optimize theta
  parameters.is_beta_estim = true;
  parameters.sigma2 = 0.5;  // Fixed sigma2
  parameters.is_sigma2_estim = false;
  parameters.nugget = 0.1;             // Fixed nugget
  parameters.is_nugget_estim = false;  // Don't optimize nugget

  nk.fit(y, X, Trend::RegressionModel::Constant, false, "none", "LL", parameters);

  arma::vec theta_fitted = nk.theta();
  INFO("Fitted (fixed) theta: " << theta_fitted.t());
  INFO("NuggetKriging summary:\n" << nk.summary());
  CHECK(arma::approx_equal(theta_fitted, arma::vec{0.5, 0.5}, "absdiff", 1e-10));

  SECTION("Gradient at a different theta_alpha value") {
    // Test gradient at a different (theta, alpha) value
    // For NuggetKriging, logLikelihoodFun takes [theta, alpha] as a single vector
    arma::vec theta_alpha_test = {0.4, 0.6, 0.45};  // [theta0, theta1, alpha]

    // Get analytical gradient
    auto result = nk.logLikelihoodFun(theta_alpha_test, true, false);
    double ll = std::get<0>(result);
    arma::vec grad_analytical = std::get<1>(result);

    INFO("Test theta_alpha: " << theta_alpha_test.t());
    INFO("Log-likelihood: " << ll);
    INFO("Analytical gradient: " << grad_analytical.t());

    // Compute numerical gradient using finite differences
    double eps = 1e-7;
    arma::vec grad_numerical(theta_alpha_test.n_elem);

    for (arma::uword i = 0; i < theta_alpha_test.n_elem; i++) {
      arma::vec theta_alpha_plus = theta_alpha_test;
      arma::vec theta_alpha_minus = theta_alpha_test;

      theta_alpha_plus(i) += eps;
      theta_alpha_minus(i) -= eps;

      double ll_plus = std::get<0>(nk.logLikelihoodFun(theta_alpha_plus, false, false));
      double ll_minus = std::get<0>(nk.logLikelihoodFun(theta_alpha_minus, false, false));

      grad_numerical(i) = (ll_plus - ll_minus) / (2.0 * eps);
    }

    INFO("Numerical gradient: " << grad_numerical.t());

    // Check each component
    for (arma::uword i = 0; i < theta_alpha_test.n_elem; i++) {
      double abs_diff = std::abs(grad_analytical(i) - grad_numerical(i));
      double rel_error = abs_diff / (std::abs(grad_analytical(i)) + 1e-10);

      INFO("Component " << i << ": analytical=" << grad_analytical(i) << ", numerical=" << grad_numerical(i)
                        << ", abs_diff=" << abs_diff << ", rel_error=" << rel_error);

      // Gradient should match within 0.1% relative error
      CHECK(rel_error < 1e-3);
    }
  }

  SECTION("Gradient at fitted parameters") {
    // Build theta_alpha from fitted values
    int d = theta_fitted.n_elem;
    arma::vec theta_alpha_fitted(d + 1);
    theta_alpha_fitted.head(d) = theta_fitted;
    double sigma2 = nk.sigma2();
    double nugget = nk.nugget();
    theta_alpha_fitted(d) = sigma2 / (sigma2 + nugget);  // alpha

    auto result = nk.logLikelihoodFun(theta_alpha_fitted, true, false);
    double ll = std::get<0>(result);
    arma::vec grad_analytical = std::get<1>(result);

    INFO("Fitted theta_alpha: " << theta_alpha_fitted.t());
    INFO("Log-likelihood at fitted parameters: " << ll);
    INFO("Analytical gradient: " << grad_analytical.t());

    // Numerical gradient
    double eps = 1e-7;
    arma::vec grad_numerical(theta_alpha_fitted.n_elem);

    for (arma::uword i = 0; i < theta_alpha_fitted.n_elem; i++) {
      arma::vec theta_alpha_plus = theta_alpha_fitted;
      arma::vec theta_alpha_minus = theta_alpha_fitted;

      theta_alpha_plus(i) += eps;
      theta_alpha_minus(i) -= eps;

      double ll_plus = std::get<0>(nk.logLikelihoodFun(theta_alpha_plus, false, false));
      double ll_minus = std::get<0>(nk.logLikelihoodFun(theta_alpha_minus, false, false));

      grad_numerical(i) = (ll_plus - ll_minus) / (2.0 * eps);
    }

    INFO("Numerical gradient: " << grad_numerical.t());

    for (arma::uword i = 0; i < theta_alpha_fitted.n_elem; i++) {
      double abs_diff = std::abs(grad_analytical(i) - grad_numerical(i));
      double rel_error = abs_diff / (std::abs(grad_analytical(i)) + 1e-10);

      INFO("Component " << i << ": rel_error=" << rel_error);
      CHECK(rel_error < 1e-3);
    }
  }
}

TEST_CASE("NuggetKriging gradient verification 1D case", "[gradient][loglik][nugget][1d]") {
  // Simple 1D case for easier debugging
  arma::mat X(5, 1);
  X(0, 0) = 0.0;
  X(1, 0) = 0.25;
  X(2, 0) = 0.5;
  X(3, 0) = 0.75;
  X(4, 0) = 1.0;

  arma::vec y = {0.0, 0.5, 1.0, 0.5, 0.0};

  Kriging nk("gauss", Kriging::NoiseModel::Nugget);
  Kriging::Parameters parameters;
  arma::mat theta_init(1, 1);
  theta_init(0, 0) = 0.5;
  parameters.theta = theta_init;  // Fixed theta
  parameters.is_theta_estim = false;
  parameters.is_beta_estim = true;
  parameters.sigma2 = 0.3;  // Fixed sigma2
  parameters.is_sigma2_estim = false;
  parameters.nugget = 0.05;  // Fixed nugget
  parameters.is_nugget_estim = false;

  nk.fit(y, X, Trend::RegressionModel::Constant, false, "none", "LL", parameters);

  // Test at a specific theta_alpha
  arma::vec theta_alpha_test = {0.6, 0.35};  // [theta, alpha]

  auto result = nk.logLikelihoodFun(theta_alpha_test, true, false);
  double ll = std::get<0>(result);
  arma::vec grad_analytical = std::get<1>(result);

  INFO("Test theta_alpha (1D): " << theta_alpha_test.t());
  INFO("Log-likelihood: " << ll);
  INFO("Analytical gradient: " << grad_analytical.t());

  // Numerical gradient
  double eps = 1e-7;
  arma::vec grad_numerical(2);

  for (int i = 0; i < 2; i++) {
    arma::vec theta_alpha_plus = theta_alpha_test;
    arma::vec theta_alpha_minus = theta_alpha_test;

    theta_alpha_plus(i) += eps;
    theta_alpha_minus(i) -= eps;

    double ll_plus = std::get<0>(nk.logLikelihoodFun(theta_alpha_plus, false, false));
    double ll_minus = std::get<0>(nk.logLikelihoodFun(theta_alpha_minus, false, false));

    grad_numerical(i) = (ll_plus - ll_minus) / (2.0 * eps);
  }

  INFO("Numerical gradient: " << grad_numerical.t());

  for (int i = 0; i < 2; i++) {
    double abs_diff = std::abs(grad_analytical(i) - grad_numerical(i));
    double rel_error = abs_diff / (std::abs(grad_analytical(i)) + 1e-10);

    INFO("Component " << i << " (0=theta, 1=alpha): analytical=" << grad_analytical(i) << ", numerical="
                      << grad_numerical(i) << ", abs_diff=" << abs_diff << ", rel_error=" << rel_error);

    CHECK(rel_error < 1e-3);
  }
}

namespace {

// Deterministic, well-conditioned design: 24 points (golden-ratio lattice), smooth function + pseudo-noise
struct Design {
  arma::mat X = arma::mat(24, 2);
  arma::vec y = arma::vec(24);
  Design() {
    for (arma::uword i = 0; i < X.n_rows; i++) {
      X(i, 0) = (i + 0.5) / X.n_rows;
      X(i, 1) = std::fmod(0.5 + 0.6180339887498949 * i, 1.0);
      y(i) = std::sin(4 * X(i, 0)) + X(i, 1) * X(i, 1) + 0.3 * std::sin(37.0 * i * i);
    }
  }
};

// theta fixed, sigma2 / nugget fixed or estimated from the given values
Kriging::Parameters fixed_theta_parameters(double sigma2, bool sigma2_estim, double nugget, bool nugget_estim) {
  Kriging::Parameters parameters;
  parameters.theta = arma::mat{{0.5, 0.7}};
  parameters.is_theta_estim = false;
  parameters.sigma2 = sigma2;
  parameters.is_sigma2_estim = sigma2_estim;
  parameters.nugget = nugget;
  parameters.is_nugget_estim = nugget_estim;
  return parameters;
}

// Nugget of the largest LL over alpha at the fitted theta and the fixed sigma2:
// grid on log(1 - alpha), then golden section (values only, no gradient)
std::pair<double, double> direct_search(Kriging& k) {
  const arma::vec theta = k.theta();
  auto ll_at = [&](double log_share) {
    return std::get<0>(k.logLikelihoodFun(arma::join_cols(theta, arma::vec{1 - std::exp(log_share)}), false, false));
  };
  const double lo = std::log(1e-6), hi = std::log(0.999), step = (hi - lo) / 100;
  double best = lo;
  for (int i = 1; i <= 100; i++)
    if (ll_at(lo + i * step) > ll_at(best))
      best = lo + i * step;
  double a = best - step, b = std::min(best + step, hi);
  const double g = 0.6180339887498949;
  while (b - a > 1e-6) {
    const double c = b - g * (b - a), e = a + g * (b - a);
    if (ll_at(c) > ll_at(e))
      b = e;
    else
      a = c;
  }
  const double share = std::exp(0.5 * (a + b));
  return {k.sigma2() * share / (1 - share), ll_at(0.5 * (a + b))};
}

}  // namespace

TEST_CASE("NuggetKriging LL gradient, sigma2 / nugget fixed or estimated", "[gradient][loglik][nugget]") {
  const Design D;
  const std::string covType = GENERATE("gauss", "exp", "matern3_2", "matern5_2");
  const bool sigma2_estim = GENERATE(false, true);
  const bool nugget_estim = GENERATE(false, true);
  const bool normalize = GENERATE(false, true);
  INFO(covType << ", sigma2 estimated " << sigma2_estim << ", nugget estimated " << nugget_estim << ", normalize "
               << normalize);

  Kriging k(covType, Kriging::NoiseModel::Nugget);
  k.fit(D.y,
        D.X,
        Trend::RegressionModel::Constant,
        normalize,
        "none",
        "LL",
        fixed_theta_parameters(0.4, sigma2_estim, 0.03, nugget_estim));

  // measured relative difference (OpenBLAS): at most 2e-9
  const arma::vec gamma = {0.45, 0.6, 0.8};  // theta, alpha
  const arma::vec grad = std::get<1>(k.logLikelihoodFun(gamma, true, false));
  const double h = 1e-5;
  for (arma::uword i = 0; i < gamma.n_elem; i++) {
    arma::vec up = gamma, down = gamma;
    up(i) += h;
    down(i) -= h;
    const double fd
        = (std::get<0>(k.logLikelihoodFun(up, false, false)) - std::get<0>(k.logLikelihoodFun(down, false, false)))
          / (2 * h);
    INFO("component " << i << ": analytical " << grad(i) << ", finite differences " << fd);
    CHECK(std::abs(grad(i) - fd) < 1e-5 * (1 + std::abs(fd)));
  }
  // the LL depends on alpha unless both variances are fixed
  if (sigma2_estim || nugget_estim)
    CHECK(std::abs(grad(2)) > 1);
  else
    CHECK(grad(2) == 0);
}

TEST_CASE("NuggetKriging nugget estimated with a fixed sigma2 is the LL maximum", "[fit][loglik][nugget]") {
  const Design D;
  const std::string covType = GENERATE("gauss", "matern3_2", "matern5_2");
  const bool normalize = GENERATE(false, true);
  const double nugget_start = GENERATE(0.001, 0.4);  // either side of the maximum
  INFO(covType << ", normalize " << normalize << ", starting nugget " << nugget_start);

  Kriging k(covType, Kriging::NoiseModel::Nugget);
  auto check = [&]() {
    const auto [nugget, ll] = direct_search(k);
    INFO("nugget " << k.nugget() << " (LL " << k.logLikelihood() << "), direct search " << nugget << " (LL " << ll
                   << ")");
    // measured (OpenBLAS): at most 3e-4 on the nugget (BFGS stopping tolerance), below 1e-5 on the LL;
    // without the alpha derivative the nugget stays at nugget_start and the LL is at least 4 units lower
    CHECK(k.sigma2() == Approx(0.4));
    CHECK(k.nugget() == Approx(nugget).epsilon(0.02));
    CHECK(k.logLikelihood() == Approx(ll).margin(1e-3));
  };

  const arma::uword n0 = 18;
  k.fit(D.y.head(n0),
        D.X.head_rows(n0),
        Trend::RegressionModel::Constant,
        normalize,
        "BFGS",
        "LL",
        fixed_theta_parameters(0.4, false, nugget_start, true));
  check();
  k.update(D.y.tail(D.y.n_elem - n0), D.X.tail_rows(D.X.n_rows - n0), true);
  check();
}
