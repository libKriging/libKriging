// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/Kriging.hpp"
#include <cmath>
#include <cstdio>
#include <string>
// clang-format on

/**
 * @file HeteroSigma2Test.cpp
 * @brief Heterogeneous noise, sigma2 estimated at a given theta (optim = "none") or kept (update without refit).
 *
 * sigma2() was SSE / n, computed with the starting sigma2, and the model kept the starting one.
 * Tolerances: measured with OpenBLAS.
 */

namespace {

const auto Constant = Trend::RegressionModel::Constant;

// Deterministic design: 24 points (golden-ratio lattice), smooth function + pseudo-noise
struct Design {
  arma::mat X = arma::mat(24, 2);
  arma::vec y = arma::vec(24);
  arma::vec noise;
  arma::mat X_n = {{0.3, 0.4}, {0.8, 0.1}};
  Design() {
    for (arma::uword i = 0; i < X.n_rows; i++) {
      X(i, 0) = (i + 0.5) / X.n_rows;
      X(i, 1) = std::fmod(0.5 + 0.6180339887498949 * i, 1.0);
      y(i) = std::sin(4 * X(i, 0)) + X(i, 1) * X(i, 1) + 0.3 * std::sin(37.0 * i * i);
    }
    noise = 0.05 + 0.03 * X.col(1);
  }

  // theta fixed; sigma2 <= 0: not given
  Kriging fit(const std::string& method,
              const std::string& optim,
              double sigma2,
              bool sigma2_estim,
              bool normalize = false,
              arma::uword n = 24) const {
    Kriging::Parameters p;
    p.theta = arma::mat{{0.5, 0.7}};
    p.is_theta_estim = false;
    if (sigma2 > 0)
      p.sigma2 = sigma2;
    p.is_sigma2_estim = sigma2_estim;
    Kriging k("matern5_2", Kriging::NoiseModel::Heterogeneous);
    k.fit(y.head(n), noise.head(n), X.head_rows(n), Constant, normalize, optim, "LL", p, method);
    return k;
  }

  // mean, stdev and simulations
  arma::vec outputs(Kriging& k, const std::string& method) const {
    const std::string name = method.substr(0, method.find('('));
    const auto p = k.predict(X_n, true, false, false, name);
    return arma::join_cols(std::get<0>(p), std::get<1>(p), arma::vectorise(k.simulate(5, 123, X_n, name)));
  }
};

}  // namespace

TEST_CASE("Heterogeneous noise, optim none: sigma2 maximizes the likelihood", "[fit][noise]") {
  const Design D;
  const std::string method = GENERATE("exact", "vecchia(23)", "nystrom(24)");
  const bool normalize = GENERATE(false, true);
  const double given = GENERATE(-1.0, 0.1, 10.0);
  INFO(method << ", normalize " << normalize << ", given sigma2 " << given);
  Kriging k = D.fit(method, "none", given, true, normalize);

  // direct check on the values of the exact likelihood: maximum at 0.6437
  auto ll = [&](double sigma2) { return D.fit("exact", "none", sigma2, false).logLikelihood(); };
  const double best = ll(k.sigma2());
  CHECK(best > ll(k.sigma2() * 1.01));
  CHECK(best > ll(k.sigma2() / 1.01));
  // does not depend on the given value nor on the method (measured 3e-8), same as BFGS (measured 2e-4, its tolerance)
  CHECK(k.sigma2() == Approx(D.fit("exact", "none", 1.0, true).sigma2()).epsilon(1e-6));
  CHECK(k.sigma2() == Approx(D.fit("exact", "BFGS", 1.0, true).sigma2()).epsilon(1e-2));

  // the model is the one of the returned sigma2
  Kriging fixed = D.fit(method, "none", k.sigma2(), false, normalize);
  CHECK(arma::approx_equal(D.outputs(k, method), D.outputs(fixed, method), "absdiff", 1e-8));
  CHECK(arma::approx_equal(k.beta(), fixed.beta(), "absdiff", 1e-8));
  const std::string file = "HeteroSigma2Test-" + method.substr(0, 5) + (normalize ? "1" : "0") + ".json";
  k.save(file);
  Kriging loaded = Kriging::load(file);
  std::remove(file.c_str());
  CHECK(loaded.sigma2() == k.sigma2());
  CHECK(arma::approx_equal(D.outputs(k, method), D.outputs(loaded, method), "absdiff", 1e-12));
}

TEST_CASE("Heterogeneous noise, update without refit keeps theta and sigma2", "[update][noise]") {
  const Design D;
  const std::string method = GENERATE("exact", "vecchia(23)");
  const std::string optim = GENERATE("none", "BFGS");
  const bool sigma2_estim = GENERATE(false, true);
  const bool normalize = GENERATE(false, true);
  INFO(method << ", " << optim << ", sigma2 estimated " << sigma2_estim << ", normalize " << normalize);
  Kriging k = D.fit(method, optim, 0.4, sigma2_estim, normalize, 20);
  const double sigma2 = k.sigma2();
  k.update(D.y.tail(4), D.noise.tail(4), D.X.tail_rows(4), false);
  CHECK(k.sigma2() == Approx(sigma2).epsilon(1e-12));
  CHECK(k.is_sigma2_estim() == sigma2_estim);
  Kriging fixed = D.fit(method, "none", sigma2, false);
  CHECK(arma::approx_equal(D.outputs(k, method), D.outputs(fixed, method), "absdiff", 1e-8));
}

TEST_CASE("Heterogeneous noise, update with refit after an update without", "[update][noise]") {
  const Design D;
  const std::string method = GENERATE("exact", "vecchia(23)");
  INFO(method);
  Kriging::Parameters p;
  p.theta = arma::mat{{0.5, 0.7}};
  p.sigma2 = 0.4;
  Kriging k("matern5_2", Kriging::NoiseModel::Heterogeneous);
  k.fit(D.y.head(20), D.noise.head(20), D.X.head_rows(20), Constant, false, "BFGS", "LL", p, method);
  k.update(D.y.subvec(20, 21), D.noise.subvec(20, 21), D.X.rows(20, 21), false);
  CHECK(k.optim() == "BFGS");
  CHECK(k.is_theta_estim());
  k.update(D.y.tail(2), D.noise.tail(2), D.X.tail_rows(2), true);
  Kriging all("matern5_2", Kriging::NoiseModel::Heterogeneous);
  all.fit(D.y, D.noise, D.X, Constant, false, "BFGS", "LL", p, method);
  const std::string name = method.substr(0, method.find('('));
  CHECK(k.logLikelihood(name) == Approx(all.logLikelihood(name)).margin(1e-4));
}

TEST_CASE("Heterogeneous noise, optim none: likelihood with two maxima in sigma2", "[fit][noise]") {
  // strong noise and long ranges: maxima at sigma2 = 9.5 and, 17 units higher, near 7400
  const Design D;
  arma::vec y = D.y;
  for (arma::uword i = 0; i < y.n_elem; i++)
    y(i) += 2.7 * std::sin(37.0 * i * i);
  auto fit = [&](double sigma2, bool estim) {
    Kriging::Parameters p;
    p.theta = arma::mat{{3.0, 3.0}};
    p.sigma2 = sigma2;
    p.is_sigma2_estim = estim;
    Kriging k("matern3_2", Kriging::NoiseModel::Heterogeneous);
    k.fit(y, 10 * D.noise, D.X, Constant, false, "none", "LL", p);
    return k.logLikelihood();
  };
  CHECK(fit(1.0, true) >= fit(7400, false) - 1e-6);
  CHECK(fit(1.0, true) > fit(9.5, false) + 10);
}
