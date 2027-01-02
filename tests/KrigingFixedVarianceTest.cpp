// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/Kriging.hpp"
#include <cmath>
#include <cstdio>
#include <string>
#include <tuple>
// clang-format on

/**
 * @file KrigingFixedVarianceTest.cpp
 * @brief sigma2 and / or nugget fixed: log-marginal posterior (docs/math/LMP.md) and committed variances.
 *
 * The LMP with a fixed sigma2 did not depend on y, its alpha derivative was 0 and, with a fixed nugget and an
 * estimated sigma2, value and gradient used a sigma2 that did not follow alpha. Tolerances: measured with OpenBLAS.
 */

namespace {

using NoiseModel = Kriging::NoiseModel;
using Regression = Trend::RegressionModel;

constexpr double fixed_sigma2 = 0.4;

// Deterministic design: 24 points (golden-ratio lattice), smooth function + pseudo-noise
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

Kriging::Parameters parameters(bool sigma2_estim, double nugget, bool nugget_estim, bool theta_estim = false) {
  Kriging::Parameters p;
  p.theta = arma::mat{{0.5, 0.7}};
  p.is_theta_estim = theta_estim;
  p.sigma2 = fixed_sigma2;
  p.is_sigma2_estim = sigma2_estim;
  if (nugget > 0) {
    p.nugget = nugget;
    p.is_nugget_estim = nugget_estim;
  }
  return p;
}

// Independent evaluation at theta = k.theta(): Gaussian density of y with beta
// integrated out (flat prior), jointly robust prior, and the constant of LMP.md
double direct_lmp(Kriging& k,
                  const Design& D,
                  const arma::mat& F,
                  double sigma2,
                  double nugget,
                  const arma::vec& noise = arma::vec(24, arma::fill::zeros)) {
  const double n = D.X.n_rows, p = F.n_cols, d = D.X.n_cols;
  arma::mat C = k.covMat(D.X, D.X) * (sigma2 / k.sigma2());
  C.diag().fill(sigma2 + nugget);
  C.diag() += noise;
  const arma::mat Ci = arma::inv_sympd(C);
  const arma::mat A = F.t() * Ci * F;
  const arma::vec e = D.y - F * arma::solve(A, F.t() * Ci * D.y);
  const double log_density = -0.5
                             * ((n - p) * std::log(2 * arma::datum::pi) + std::log(arma::det(C))
                                + std::log(arma::det(A)) + arma::dot(e, Ci * e));
  const double a = 0.2, b = (a + d) / std::pow(n, 1 / d);
  const arma::vec CL = arma::trans(arma::max(D.X, 0) - arma::min(D.X, 0)) / std::pow(n, 1 / d);
  const double t = arma::accu(CL / k.theta()) + nugget / sigma2;
  return log_density + a * std::log(t) - b * t + 0.5 * (n - p) * (std::log(2 * arma::datum::pi) + 1 - std::log(n - p));
}

template <class F>
void check_gradient(const F& f, const arma::vec& gamma) {
  const arma::vec grad = std::get<1>(f(gamma, true));
  const double h = 1e-5;
  for (arma::uword i = 0; i < gamma.n_elem; i++) {
    arma::vec up = gamma, down = gamma;
    up(i) += h;
    down(i) -= h;
    const double fd = (std::get<0>(f(up, false)) - std::get<0>(f(down, false))) / (2 * h);
    INFO("component " << i << ": analytical " << grad(i) << ", finite differences " << fd);
    CHECK(std::abs(grad(i) - fd) < 1e-5 * (1 + std::abs(fd)));
  }
}

}  // namespace

TEST_CASE("LMP with a fixed variance: value and gradient", "[lmp][gradient][nugget]") {
  const Design D;
  const std::string covType = GENERATE("gauss", "matern5_2");
  const bool sigma2_estim = GENERATE(false, true);
  const bool nugget_estim = GENERATE(false, true);
  const bool normalize = GENERATE(false, true);
  const auto trend = GENERATE(Regression::Constant, Regression::Linear);
  INFO(covType << ", sigma2 estimated " << sigma2_estim << ", nugget estimated " << nugget_estim << ", normalize "
               << normalize << ", trend " << static_cast<int>(trend));

  const double nugget = 0.05;
  Kriging k(covType, NoiseModel::Nugget);
  k.fit(D.y, D.X, trend, normalize, "none", "LMP", parameters(sigma2_estim, nugget, nugget_estim));
  auto lmp = [&](const arma::vec& gamma, bool grad) { return k.logMargPostFun(gamma, grad, false); };
  check_gradient(lmp, {0.45, 0.6, 0.8});  // measured: at most 1e-8

  if (sigma2_estim && nugget_estim)
    return;  // sigma2 integrated out: not a density at a known variance
  const double alpha = 0.8;
  const double s2 = sigma2_estim ? nugget * alpha / (1 - alpha) : fixed_sigma2;
  const double nu = nugget_estim ? fixed_sigma2 * (1 - alpha) / alpha : nugget;
  const arma::mat F
      = (trend == Regression::Constant) ? arma::mat(24, 1, arma::fill::ones) : arma::join_rows(arma::ones(24), D.X);
  CHECK(std::get<0>(lmp({0.5, 0.7, alpha}, false)) == Approx(direct_lmp(k, D, F, s2, nu)).epsilon(1e-6));
}

TEST_CASE("LMP fit with one variance fixed is the LMP maximum", "[lmp][fit][nugget]") {
  const Design D;
  const bool sigma2_estim = GENERATE(false, true);  // the other one is fixed
  const bool normalize = GENERATE(false, true);
  const double nugget = sigma2_estim ? 0.05 : GENERATE(0.001, 0.4);  // fixed, or start on either side of the maximum
  INFO("sigma2 estimated " << sigma2_estim << ", normalize " << normalize << ", given nugget " << nugget);

  Kriging k("matern5_2", NoiseModel::Nugget);
  k.fit(D.y, D.X, Regression::Constant, normalize, "BFGS", "LMP", parameters(sigma2_estim, nugget, !sigma2_estim));

  // theta is fixed: direct search on log(1 - alpha), values only
  auto lmp_at = [&](double log_share) {
    return std::get<0>(k.logMargPostFun({0.5, 0.7, 1 - std::exp(log_share)}, false, false));
  };
  double best = std::log(1e-6), step = 0.1;
  for (double s = best; s < -0.01; s += step)
    if (lmp_at(s) > lmp_at(best))
      best = s;
  double a = best - step, b = best + step;
  while (b - a > 1e-6) {
    const double c = b - 0.6180339887498949 * (b - a), e = a + 0.6180339887498949 * (b - a);
    (lmp_at(c) > lmp_at(e) ? b : a) = lmp_at(c) > lmp_at(e) ? e : c;
  }
  const double share = std::exp(0.5 * (a + b));
  const double fitted = k.nugget() / (k.sigma2() + k.nugget());
  INFO("nugget share " << fitted << ", direct search " << share);
  // measured: 4e-5 on the share
  CHECK((sigma2_estim ? k.nugget() : k.sigma2()) == Approx(sigma2_estim ? nugget : fixed_sigma2));
  CHECK(fitted == Approx(share).epsilon(0.02));
  CHECK(k.logMargPost() == Approx(lmp_at(0.5 * (a + b))).margin(1e-3));
}

TEST_CASE("Noise-free LMP with a fixed sigma2, exact and approximate", "[lmp][fit][vecchia][nystrom]") {
  const Design D;
  auto fit = [&](const std::string& method) {
    Kriging k("matern5_2", NoiseModel::None);
    k.fit(D.y, D.X, Regression::Constant, false, "BFGS", "LMP", parameters(false, 0, false, true), method);
    return k;
  };
  Kriging exact = fit("exact"), vecchia = fit("vecchia(23)"), nystrom = fit("nystrom(24)");
  const arma::vec theta = {0.45, 0.6};
  auto f = [&](const arma::vec& t, bool g) { return exact.logMargPostFun(t, g, false); };
  auto fv = [&](const arma::vec& t, bool g) { return vecchia.logMargPostVecchiaFun(t, g); };
  auto fn = [&](const arma::vec& t, bool g) { return nystrom.logMargPostNystromFun(t, g); };
  check_gradient(f, theta);
  check_gradient(fv, theta);
  check_gradient(fn, theta);
  // complete conditioning / rank: same criterion (measured 5e-9)
  CHECK(std::get<0>(fv(theta, false)) == Approx(std::get<0>(f(theta, false))).epsilon(1e-6));
  CHECK(std::get<0>(fn(theta, false)) == Approx(std::get<0>(f(theta, false))).epsilon(1e-6));
  // interior maximum (theta went to its upper bound), reached by the three methods (measured 6e-7)
  INFO("theta " << exact.theta().t() << vecchia.theta().t() << nystrom.theta().t());
  CHECK(exact.sigma2() == fixed_sigma2);
  for (arma::uword i = 0; i < 2; i++) {
    for (const double factor : {0.8, 1.25}) {
      arma::vec t = exact.theta();
      t(i) *= factor;
      CHECK(std::get<0>(f(t, false)) < exact.logMargPost());
    }
    CHECK(vecchia.theta()(i) == Approx(exact.theta()(i)).epsilon(0.01));
    CHECK(nystrom.theta()(i) == Approx(exact.theta()(i)).epsilon(0.01));
  }
}

TEST_CASE("optim none, sigma2 fixed, nugget estimated: the nugget is the one of alpha", "[fit][nugget]") {
  const Design D;
  const std::string method = GENERATE("exact", "vecchia(23)", "nystrom(24)");
  const bool normalize = GENERATE(false, true);
  INFO(method << ", normalize " << normalize);
  Kriging k("matern5_2", NoiseModel::Nugget);
  k.fit(D.y, D.X, Regression::Constant, normalize, "none", "LL", parameters(false, 0.05, true), method);
  CHECK(k.sigma2() == Approx(fixed_sigma2));
  CHECK(k.nugget() == Approx(0.05));

  const std::string file = "KrigingFixedVarianceTest-" + method.substr(0, 5) + (normalize ? "1" : "0") + ".json";
  k.save(file);
  Kriging loaded = Kriging::load(file);
  std::remove(file.c_str());
  CHECK(loaded.nugget() == Approx(0.05));
  const std::string name = method.substr(0, method.find('('));
  CHECK(loaded.logLikelihood(name) == Approx(k.logLikelihood(name)));
}

TEST_CASE("sigma2 and nugget fixed: a small nugget is the one of the committed model", "[fit][nugget]") {
  const Design D;
  const std::string objective = GENERATE("LL", "LMP");
  INFO(objective);
  const arma::mat X_n = {{0.3, 0.4}, {0.8, 0.1}};
  auto predict = [&](const std::string& optim) {  // nugget share 2.5e-5, below the 1e-3 of the BFGS start
    Kriging k("matern5_2", NoiseModel::Nugget);
    k.fit(D.y, D.X, Regression::Constant, false, optim, objective, parameters(false, 1e-5, false));
    auto p = k.predict(X_n, true, false, false);
    return arma::vec(arma::join_cols(std::get<0>(p), std::get<1>(p)));
  };
  const arma::vec none = predict("none"), bfgs = predict("BFGS");
  INFO(none.t() << bfgs.t());
  CHECK(arma::approx_equal(none, bfgs, "reldiff", 1e-6));
}

TEST_CASE("LMP variance factor (n-p)/(n-p-2) only when sigma2 is integrated out", "[lmp][predict]") {
  const Design D;
  const arma::mat X_n = {{0.3, 0.4}, {0.8, 0.1}};
  const std::string method = GENERATE("exact", "vecchia(23)", "nystrom(24)");
  auto stdev = [&](const std::string& objective, NoiseModel noise, const Kriging::Parameters& p) {
    Kriging k("matern5_2", noise);
    k.fit(D.y, D.X, Regression::Constant, false, "none", objective, p, method);
    if (method == "exact")
      return arma::vec(std::get<1>(k.predict(X_n, true, false, false)));
    return std::get<1>(method[0] == 'v' ? k.predictVecchia(X_n, true) : k.predictNystrom(X_n, true));
  };
  INFO(method);
  const auto fixed = parameters(false, 0, false), estimated = parameters(true, 0, false);
  CHECK(arma::approx_equal(
      stdev("LMP", NoiseModel::None, fixed), stdev("LL", NoiseModel::None, fixed), "reldiff", 1e-10));
  CHECK(arma::approx_equal(stdev("LMP", NoiseModel::None, estimated),
                           stdev("LL", NoiseModel::None, estimated) * std::sqrt(23.0 / 21.0),
                           "reldiff",
                           1e-10));
  if (method == "exact")  // approximate LMP fits are noise-free
    for (const bool sigma2_estim : {false, true}) {
      const auto p = parameters(sigma2_estim, 0.05, !sigma2_estim);
      CHECK(arma::approx_equal(
          stdev("LMP", NoiseModel::Nugget, p), stdev("LL", NoiseModel::Nugget, p), "reldiff", 1e-10));
    }
}

TEST_CASE("optim none, sigma2 estimated, nugget fixed: the model is the one of both variances", "[fit][nugget]") {
  const Design D;
  const arma::mat X_n = {{0.3, 0.4}, {0.8, 0.1}};
  const std::string method = GENERATE("exact", "vecchia(23)", "nystrom(24)");
  const bool normalize = GENERATE(false, true);
  const bool sigma2_given = GENERATE(false, true);
  INFO(method << ", normalize " << normalize << ", sigma2 given " << sigma2_given);
  auto fit = [&](const Kriging::Parameters& p) {
    Kriging k("matern5_2", NoiseModel::Nugget);
    k.fit(D.y, D.X, Regression::Constant, normalize, "none", "LL", p, method);
    return k;
  };
  auto p = parameters(true, 0.05, false);
  if (!sigma2_given)
    p.sigma2.reset();
  Kriging k = fit(p);
  CHECK(k.nugget() == Approx(0.05));
  // same model with the two returned variances fixed
  p.sigma2 = k.sigma2();
  p.is_sigma2_estim = false;
  Kriging both = fit(p);
  const std::string name = method.substr(0, method.find('('));
  CHECK(k.logLikelihood(name) == Approx(both.logLikelihood(name)).epsilon(1e-8));
  auto stdev = [&](Kriging& m) {
    if (name == "exact")
      return arma::vec(std::get<1>(m.predict(X_n, true, false, false)));
    return std::get<1>(name == "vecchia" ? m.predictVecchia(X_n, true) : m.predictNystrom(X_n, true));
  };
  CHECK(arma::approx_equal(stdev(k), stdev(both), "reldiff", 1e-8));
}

TEST_CASE("LMP of a heterogeneous-noise model: value and gradient", "[lmp][gradient][noise]") {
  const Design D;
  const arma::vec noise = 0.05 + 0.03 * D.X.col(1);
  const bool sigma2_estim = GENERATE(false, true);
  const bool normalize = GENERATE(false, true);
  INFO("sigma2 estimated " << sigma2_estim << ", normalize " << normalize);
  Kriging k("matern5_2", NoiseModel::Heterogeneous);
  k.fit(D.y, noise, D.X, Regression::Constant, normalize, "BFGS", "LL", parameters(sigma2_estim, 0, false));
  // the nugget of direct_lmp is 0 in the prior: add the noise to the diagonal of the density only
  CHECK(k.logMargPost() == Approx(direct_lmp(k, D, arma::ones(24), k.sigma2(), 0, noise)).epsilon(1e-6));
  check_gradient([&](const arma::vec& g, bool grad) { return k.logMargPostFun(g, grad, false); }, {0.45, 0.6});
  check_gradient([&](const arma::vec& g, bool grad) { return k.logMargPostFun(g, grad, false); }, {0.45, 0.6, 0.5});
}

TEST_CASE("LMP fit, sigma2 and nugget estimated: the variance factor is applied once", "[lmp][fit][predict][nugget]") {
  const Design D;
  const arma::mat X_n = {{0.3, 0.4}, {0.8, 0.1}};
  const bool normalize = GENERATE(false, true);
  const auto trend = GENERATE(Regression::Constant, Regression::Linear);
  INFO("normalize " << normalize << ", trend " << static_cast<int>(trend));
  const double n = 24, p = (trend == Regression::Constant) ? 1 : 3;
  Kriging lmp("matern5_2", NoiseModel::Nugget);
  lmp.fit(D.y, D.X, trend, normalize, "BFGS", "LMP", parameters(true, 0.05, true));
  // LL model at the same theta and alpha: sigma2 + nugget = S2 / n, no factor in predict
  auto param = parameters(true, lmp.nugget(), true);
  param.sigma2 = lmp.sigma2();
  Kriging ll("matern5_2", NoiseModel::Nugget);
  ll.fit(D.y, D.X, trend, normalize, "none", "LL", param);
  CHECK(lmp.sigma2() == Approx(ll.sigma2() * n / (n - p)).epsilon(1e-8));
  CHECK(lmp.nugget() == Approx(ll.nugget() * n / (n - p)).epsilon(1e-8));
  CHECK(arma::approx_equal(arma::vec(std::get<1>(lmp.predict(X_n, true, false, false))),
                           arma::vec(std::get<1>(ll.predict(X_n, true, false, false)) * std::sqrt(n / (n - p - 2))),
                           "reldiff",
                           1e-8));
}

TEST_CASE("update without refit of a nugget model with sigma2 estimated keeps alpha", "[update][nugget]") {
  const Design D;
  const arma::mat X_n = {{0.3, 0.4}, {0.8, 0.1}};
  const bool nugget_estim = GENERATE(false, true);
  const bool normalize = GENERATE(false, true);
  const std::string optim = GENERATE("none", "BFGS");
  const std::string objective = GENERATE("LL", "LMP");
  INFO("nugget estimated " << nugget_estim << ", normalize " << normalize << ", " << optim << ", " << objective);
  auto updated = [&](const std::string& method) {
    Kriging k("matern5_2", NoiseModel::Nugget);
    k.fit(D.y.head(20),
          D.X.head_rows(20),
          Regression::Constant,
          normalize,
          optim,
          objective,
          parameters(true, 0.05, nugget_estim),
          method);
    const double alpha = k.alpha(), sigma2 = k.sigma2();
    k.update(D.y.tail(4), D.X.tail_rows(4), false);
    CHECK(k.alpha() == alpha);
    CHECK(k.sigma2() / (k.sigma2() + k.nugget()) == Approx(alpha).epsilon(1e-10));
    if (!nugget_estim) {
      CHECK(k.sigma2() == Approx(sigma2));
      CHECK(k.nugget() == Approx(0.05));
    }
    return k;
  };
  Kriging k = updated("exact");

  // the 24 points at the same theta and alpha: variances, then predictions of the model with both fixed
  auto param = parameters(true, k.nugget(), true);
  param.sigma2 = k.sigma2();
  Kriging same_alpha("matern5_2", NoiseModel::Nugget);
  same_alpha.fit(D.y, D.X, Regression::Constant, false, "none", "LL", param);
  const bool integrated = objective == "LMP" && nugget_estim;  // sigma2 integrated out
  if (nugget_estim)
    CHECK(k.sigma2() == Approx(same_alpha.sigma2() * (integrated && optim != "none" ? 24.0 / 23.0 : 1)).epsilon(1e-8));
  param.is_sigma2_estim = param.is_nugget_estim = false;
  Kriging both("matern5_2", NoiseModel::Nugget);
  both.fit(D.y, D.X, Regression::Constant, false, "none", "LL", param);
  const arma::vec sd = std::get<1>(k.predict(X_n, true, false, false));
  const arma::vec sd_both = std::get<1>(both.predict(X_n, true, false, false));
  CHECK(arma::approx_equal(sd, sd_both * std::sqrt(integrated ? 23.0 / 21.0 : 1), "reldiff", 1e-8));

  // complete conditioning: same update as the approximate method (approximate LMP fits are noise-free)
  if (objective == "LL" && optim == "none") {
    Kriging vecchia = updated("vecchia(23)");
    CHECK(vecchia.sigma2() == Approx(k.sigma2()).epsilon(1e-8));
    CHECK(vecchia.nugget() == Approx(k.nugget()).epsilon(1e-8));
  }
}
