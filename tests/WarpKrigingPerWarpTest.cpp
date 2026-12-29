// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/WarpKriging.hpp"
#include "ks_test.hpp"
#include <cmath>
#include <sstream>
#include <string>
#include <vector>
// clang-format on

/**
 * @file WarpKrigingPerWarpTest.cpp
 * @brief Per-warping regression tests on 1D data for WarpKriging.
 *
 * Three test kinds are exercised for each continuous warping type
 * (none, affine, boxcox, kumaraswamy, knots(3), neural_mono, mlp):
 *
 *  1. predict vs simulate
 *     Empirical mean and standard deviation from N=1000 conditional
 *     simulations must be close to the analytical predict() values.
 *
 *  2. predict derivative vs finite differences
 *     mean_deriv and stdev_deriv returned by predict(..., return_deriv=true)
 *     must match central finite differences to within a mixed
 *     absolute/relative tolerance.
 *
 *  3. update+simulate vs update_simulate
 *     simulate(will_update=true) followed by update_simulate(y_u, X_u)
 *     must produce a distribution statistically indistinguishable (KS test)
 *     from update(y_u, X_u) followed by simulate() on the same seed.
 */

using namespace libKriging;

// ---------------------------------------------------------------------------
//  Shared 1-D test function
// ---------------------------------------------------------------------------
static double f1d(double x) {
  return std::sin(6.0 * x) + 0.5 * x;
}

// ---------------------------------------------------------------------------
//  Warp types under test (continuous only)
// ---------------------------------------------------------------------------
static const std::vector<std::string> WARP_SPECS = {
    "none",
    "affine",
    "boxcox",
    "kumaraswamy",
    "knots(3)",
    "neural_mono",
    "mlp(8,1,tanh)",
};

// ---------------------------------------------------------------------------
//  Helper: build a fitted 1-D WarpKriging model
// ---------------------------------------------------------------------------
static WarpKriging make_model(const std::string& warp_spec, arma::uword n = 15, int seed = 42) {
  arma::arma_rng::set_seed(static_cast<arma::arma_rng::seed_type>(seed));
  arma::vec x = arma::linspace(0.05, 0.95, n);
  arma::mat X(n, 1);
  X.col(0) = x;
  arma::vec y(n);
  for (arma::uword i = 0; i < n; ++i)
    y(i) = f1d(x(i));

  WarpKriging wk({warp_spec}, "matern5_2");
  wk.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS+Adam", "LL", {{"max_iter_adam", "200"}});
  return wk;
}

// ==========================================================================
//  Test 1: predict vs simulate
// ==========================================================================

/// At each of m test points, empirical {mean, stdev} from `nsim` simulations
/// must lie within `n_sigma` standard-error units of the analytical predict.
static void check_predict_vs_simulate(const std::string& warp_spec) {
  auto wk = make_model(warp_spec);

  // Test grid inside training range
  arma::uword m = 6;
  arma::mat X_test(m, 1);
  X_test.col(0) = arma::linspace(0.1, 0.9, m);

  auto [pred_mean, pred_stdev, _cov, _md, _sd] = wk.predict(X_test, true, false);

  const int nsim = 2000;
  arma::mat sims = wk.simulate(nsim, /*seed=*/7, X_test);

  REQUIRE(sims.n_rows == m);
  REQUIRE(sims.n_cols == static_cast<arma::uword>(nsim));
  REQUIRE(sims.is_finite());

  // Tolerance: 4 standard errors for mean, 25 % relative for stdev
  const double n_sigma_mean = 4.0;
  const double rel_stdev_tol = 0.25;

  int mean_failures = 0;
  int stdev_failures = 0;
  std::stringstream details;

  for (arma::uword i = 0; i < m; ++i) {
    arma::rowvec s = sims.row(i);
    double emp_mean = arma::mean(s);
    double emp_stdev = arma::stddev(s);

    double se_mean = pred_stdev(i) / std::sqrt(static_cast<double>(nsim));
    double mean_tol = n_sigma_mean * se_mean;
    double stdev_tol = rel_stdev_tol * pred_stdev(i);

    double mean_err = std::abs(emp_mean - pred_mean(i));
    double stdev_err = std::abs(emp_stdev - pred_stdev(i));

    if (mean_err > mean_tol) {
      details << "\n  point " << i << ": emp_mean=" << emp_mean << " pred_mean=" << pred_mean(i) << " err=" << mean_err
              << " tol=" << mean_tol;
      ++mean_failures;
    }
    if (stdev_err > stdev_tol) {
      details << "\n  point " << i << ": emp_stdev=" << emp_stdev << " pred_stdev=" << pred_stdev(i)
              << " err=" << stdev_err << " tol=" << stdev_tol;
      ++stdev_failures;
    }
  }

  INFO("warp=" << warp_spec << " mean_failures=" << mean_failures << details.str());
  CHECK(mean_failures == 0);

  INFO("warp=" << warp_spec << " stdev_failures=" << stdev_failures << details.str());
  CHECK(stdev_failures == 0);
}

TEST_CASE("WarpKrigingPerWarpTest - predict vs simulate (1D)", "[predict][simulate][warpkriging]") {
  const int idx = GENERATE_COPY(range(0, static_cast<int>(WARP_SPECS.size())));
  const std::string& warp = WARP_SPECS[static_cast<std::size_t>(idx)];
  INFO("warp=" << warp);
  check_predict_vs_simulate(warp);
}

// ==========================================================================
//  Test 2: predict derivative vs finite differences
// ==========================================================================

static void check_predict_deriv_vs_fd(const std::string& warp_spec) {
  auto wk = make_model(warp_spec);

  arma::uword m = 5;
  arma::mat X_test(m, 1);
  X_test.col(0) = arma::linspace(0.15, 0.85, m);

  auto [mean, stdev, _cov, mean_deriv, stdev_deriv] = wk.predict(X_test, true, false, true);

  REQUIRE(mean_deriv.n_rows == m);
  REQUIRE(mean_deriv.n_cols == 1u);
  REQUIRE(stdev_deriv.n_rows == m);
  REQUIRE(stdev_deriv.n_cols == 1u);
  REQUIRE(mean_deriv.is_finite());
  REQUIRE(stdev_deriv.is_finite());

  const double h = 1e-5;
  // Mixed tolerance: max(abs_floor, rel * |value|)
  const double abs_floor = 0.02;
  const double rel_tol = 0.10;

  int mean_failures = 0, stdev_failures = 0;
  std::stringstream details;

  for (arma::uword i = 0; i < m; ++i) {
    arma::mat Xp = X_test, Xm = X_test;
    Xp(i, 0) += h;
    Xm(i, 0) -= h;

    auto [mp, sp, cp, dp, dsp] = wk.predict(Xp, true, false, false);
    auto [mm, sm, cm, dm, dsm] = wk.predict(Xm, true, false, false);

    double fd_mean = (mp(i) - mm(i)) / (2.0 * h);
    double fd_stdev = (sp(i) - sm(i)) / (2.0 * h);

    double tol_mean = std::max(abs_floor, rel_tol * std::max(std::abs(fd_mean), std::abs(mean_deriv(i, 0))));
    double tol_stdev = std::max(abs_floor, rel_tol * std::max(std::abs(fd_stdev), std::abs(stdev_deriv(i, 0))));

    double err_mean = std::abs(mean_deriv(i, 0) - fd_mean);
    double err_stdev = std::abs(stdev_deriv(i, 0) - fd_stdev);

    if (err_mean > tol_mean) {
      details << "\n  point " << i << " mean_deriv=" << mean_deriv(i, 0) << " fd=" << fd_mean << " err=" << err_mean
              << " tol=" << tol_mean;
      ++mean_failures;
    }
    if (err_stdev > tol_stdev) {
      details << "\n  point " << i << " stdev_deriv=" << stdev_deriv(i, 0) << " fd=" << fd_stdev << " err=" << err_stdev
              << " tol=" << tol_stdev;
      ++stdev_failures;
    }
  }

  INFO("warp=" << warp_spec << " mean_deriv failures=" << mean_failures << details.str());
  CHECK(mean_failures == 0);

  INFO("warp=" << warp_spec << " stdev_deriv failures=" << stdev_failures << details.str());
  CHECK(stdev_failures == 0);
}

TEST_CASE("WarpKrigingPerWarpTest - predict derivative vs FD (1D)", "[predict][derivative][fd][warpkriging]") {
  const int idx = GENERATE_COPY(range(0, static_cast<int>(WARP_SPECS.size())));
  const std::string& warp = WARP_SPECS[static_cast<std::size_t>(idx)];
  INFO("warp=" << warp);
  check_predict_deriv_vs_fd(warp);
}

// ==========================================================================
//  Test 3: update+simulate vs update_simulate
// ==========================================================================

static void check_update_simulate(const std::string& warp_spec) {
  arma::arma_rng::set_seed(99);

  const arma::uword n_old = 12;
  const arma::uword n_new = 3;

  arma::vec x_old = arma::linspace(0.05, 0.95, n_old);
  arma::mat X_old(n_old, 1);
  X_old.col(0) = x_old;
  arma::vec y_old(n_old);
  for (arma::uword i = 0; i < n_old; ++i)
    y_old(i) = f1d(x_old(i));

  arma::vec x_new = {0.2, 0.5, 0.8};
  arma::mat X_new(n_new, 1);
  X_new.col(0) = x_new;
  arma::vec y_new(n_new);
  for (arma::uword i = 0; i < n_new; ++i)
    y_new(i) = f1d(x_new(i));

  // Simulation points (different from training)
  arma::uword m = 8;
  arma::mat X_sim(m, 1);
  X_sim.col(0) = arma::linspace(0.1, 0.9, m);

  const int nsim = 1000;
  const int seed = 314;

  // --- Method A: simulate with will_update=true, then update_simulate ---
  WarpKriging wk_a({warp_spec}, "matern5_2");
  wk_a.fit(y_old, X_old, Trend::RegressionModel::Constant, false, "BFGS+Adam", "LL", {{"max_iter_adam", "200"}});
  wk_a.simulate(nsim, seed, X_sim, /*will_update=*/true);
  arma::mat sims_a = wk_a.update_simulate(y_new, X_new);

  // --- Method B: update WITHOUT refit (same hyperparams as A), then simulate ---
  WarpKriging wk_b({warp_spec}, "matern5_2");
  wk_b.fit(y_old, X_old, Trend::RegressionModel::Constant, false, "BFGS+Adam", "LL", {{"max_iter_adam", "200"}});
  wk_b.update(y_new, X_new, /*refit=*/false);
  arma::mat sims_b = wk_b.simulate(nsim, seed, X_sim);

  REQUIRE(sims_a.n_rows == m);
  REQUIRE(sims_a.n_cols == static_cast<arma::uword>(nsim));
  REQUIRE(sims_a.is_finite());

  // KS test at each simulation point
  int ks_failures = 0;
  std::stringstream details;
  for (arma::uword i = 0; i < m; ++i) {
    arma::rowvec sa = sims_a.row(i);
    arma::rowvec sb = sims_b.row(i);
    auto [passed, pvalue] = KSTest::ks_test_with_pvalue(sa, sb, /*alpha=*/1e-6);
    if (!passed) {
      details << "\n  point " << i << " p-value=" << pvalue;
      ++ks_failures;
    }
  }

  INFO("warp=" << warp_spec << " KS failures=" << ks_failures << "/" << m << details.str());
  // Allow at most 1 marginal failure out of m (random seed sensitivity)
  CHECK(ks_failures <= 1);
}

TEST_CASE("WarpKrigingPerWarpTest - update+simulate vs update_simulate (1D)",
          "[update][simulate][update_simulate][warpkriging]") {
  const int idx = GENERATE_COPY(range(0, static_cast<int>(WARP_SPECS.size())));
  const std::string& warp = WARP_SPECS[static_cast<std::size_t>(idx)];
  INFO("warp=" << warp);
  check_update_simulate(warp);
}

// ==========================================================================
//  Test 4: log-likelihood gradient vs finite differences
// ==========================================================================

/// After fitting, evaluate logLikelihoodFun at a perturbed theta and verify
/// that the analytical gradient matches central finite differences for every
/// component of log(theta).
static void check_loglik_grad_vs_fd(const std::string& warp_spec) {
  auto wk = make_model(warp_spec);

  // Use the fitted theta as the evaluation point (gradient is non-trivial there)
  arma::vec theta0 = wk.theta();
  REQUIRE(theta0.n_elem >= 1);
  REQUIRE(theta0.is_finite());

  // Compute analytical gradient
  auto [ll0, grad] = wk.logLikelihoodFun(theta0, /*return_grad=*/true);
  REQUIRE(grad.n_elem == theta0.n_elem);
  REQUIRE(grad.is_finite());

  const double h = 1e-5;
  // Mixed tolerance: max(abs_floor, rel * |value|)
  const double abs_floor = 1e-3;
  const double rel_tol = 0.01;  // 1 % relative

  int failures = 0;
  std::stringstream details;

  for (arma::uword k = 0; k < theta0.n_elem; ++k) {
    arma::vec tp = theta0, tm = theta0;
    tp(k) += h;
    tm(k) -= h;

    double llp = std::get<0>(wk.logLikelihoodFun(tp, false));
    double llm = std::get<0>(wk.logLikelihoodFun(tm, false));
    double fd = (llp - llm) / (2.0 * h);

    double tol = std::max(abs_floor, rel_tol * std::max(std::abs(fd), std::abs(grad(k))));
    double err = std::abs(grad(k) - fd);

    if (err > tol) {
      details << "\n  theta[" << k << "]=" << theta0(k) << " analytic=" << grad(k) << " fd=" << fd << " err=" << err
              << " tol=" << tol;
      ++failures;
    }
  }

  INFO("warp=" << warp_spec << " loglik_grad failures=" << failures << details.str());
  CHECK(failures == 0);
}

TEST_CASE("WarpKrigingPerWarpTest - loglik gradient vs FD (1D)", "[loglik][gradient][fd][warpkriging]") {
  const int idx = GENERATE_COPY(range(0, static_cast<int>(WARP_SPECS.size())));
  const std::string& warp = WARP_SPECS[static_cast<std::size_t>(idx)];
  INFO("warp=" << warp);
  check_loglik_grad_vs_fd(warp);
}

// ==========================================================================
//  Test 4: warp-parameter gradient vs finite differences
//
//  check_loglik_grad_vs_fd() (above) only validates dLL/d(theta) via the
//  public logLikelihoodFun() API, which holds the warp parameters fixed.
//  Nothing else in the test suite checks WarpKriging::warp_gradient()
//  (dLL/d(warp params), used by the BFGS+Adam / joint-BFGS optimisers)
//  against a finite difference of the true concentrated log-likelihood.
//  This was the actual coverage gap that let a real bug in
//  WarpKriging::dK_dPhi() go unnoticed for every continuous warp type
//  (wrong sigma2 scaling, plus a sign error from misusing the
//  non-antisymmetric LinearAlgebra::compute_dX() cache for i>j pairs --
//  see WarpKriging.cpp dK_dPhi() history/comments for details): the
//  analytical warp gradient used to be wrong by several orders of
//  magnitude, which silently prevented the optimiser from ever finding a
//  non-trivial (informative) warp.
// ==========================================================================
// Declared inside namespace libKriging (rather than at file/global scope)
// so that it matches the `friend` declaration in WarpKriging.hpp exactly:
// an unqualified friend declaration written inside a class nested in
// namespace libKriging is only ever found via ordinary/ADL lookup as
// `libKriging::check_warp_param_grad_vs_fd` -- a free function with the
// same name declared at global scope (or reached via a
// `#define private public` include trick) is a *different* entity to the
// compiler and, on MSVC specifically, would be compiled with a different
// decorated (mangled) symbol name than the one the library actually
// exports for these private members (MSVC encodes the access specifier in
// the mangled name), causing LNK2019 unresolved-external errors on
// Windows only (GCC/Clang do not encode access in the mangled name, which
// is why the previous `#define private public` trick used to work on
// Linux/macOS but silently broke Windows CI).
namespace libKriging {
void check_warp_param_grad_vs_fd(const std::string& warp_spec) {
  auto wk = make_model(warp_spec);

  arma::vec base_wp = wk.pack_warp_params();
  if (base_wp.n_elem == 0)
    return;  // warp has no free parameters (e.g. "none")

  // Evaluate away from the optimum (where the true gradient should be
  // non-trivial) by perturbing the fitted warp params.
  arma::arma_rng::set_seed(2024);
  arma::vec wp0 = base_wp + 0.3 * arma::randn(base_wp.n_elem);
  wk.unpack_warp_params(wp0);
  // the differentiated objective is the search's (fixed jitter); the committed model is exact
  wk.m_cache_jitter = wk.m_chol_jitter;
  wk.refresh_cache();

  arma::vec grad_analytic = wk.warp_gradient();
  REQUIRE(grad_analytic.n_elem == wp0.n_elem);
  REQUIRE(grad_analytic.is_finite());

  // Step: the fitted warp can make R nearly singular (rcond ~ 1e-12 for
  // mlp(8,1,tanh) since the Adam phase actually moves the warp), where LL
  // round-off swamps a central difference with h = 1e-5. A larger step with
  // Richardson extrapolation keeps the truncation error O(h^4) instead
  // (max |err| / tol <= 0.11 over WARP_SPECS with h = 4e-3).
  const double h = 4e-3;
  const double abs_floor = 1e-2;
  const double rel_tol = 0.02;  // 2 %

  auto ll_at = [&wk](const arma::vec& wp) {
    wk.unpack_warp_params(wp);
    wk.refresh_cache();
    return wk.concentrated_ll();
  };
  auto central = [&](arma::uword k, double step) {
    arma::vec pp = wp0, pm = wp0;
    pp(k) += step;
    pm(k) -= step;
    return (ll_at(pp) - ll_at(pm)) / (2.0 * step);
  };

  int failures = 0;
  std::stringstream details;
  for (arma::uword k = 0; k < wp0.n_elem; ++k) {
    double fd = (4.0 * central(k, h / 2.0) - central(k, h)) / 3.0;
    double tol = std::max(abs_floor, rel_tol * std::max(std::abs(fd), std::abs(grad_analytic(k))));
    double err = std::abs(grad_analytic(k) - fd);
    if (err > tol) {
      details << "\n  warp_param[" << k << "]=" << wp0(k) << " analytic=" << grad_analytic(k) << " fd=" << fd
              << " err=" << err << " tol=" << tol;
      ++failures;
    }
  }
  wk.unpack_warp_params(wp0);
  wk.refresh_cache();

  INFO("warp=" << warp_spec << " warp_grad failures=" << failures << details.str());
  CHECK(failures == 0);
}
}  // namespace libKriging

TEST_CASE("WarpKrigingPerWarpTest - warp-parameter gradient vs FD (1D)",
          "[loglik][gradient][fd][warpkriging][warpparams]") {
  const int idx = GENERATE_COPY(range(0, static_cast<int>(WARP_SPECS.size())));
  const std::string& warp = WARP_SPECS[static_cast<std::size_t>(idx)];
  INFO("warp=" << warp);
  check_warp_param_grad_vs_fd(warp);
}

// ==========================================================================
//  Bounded warps beyond the training range
//
//  kumaraswamy, knots and boxcox map their inputs from the training range
//  onto a reference interval. They clamped inputs beyond it onto the bound,
//  so distinct inputs coincided in the warped space: update(refit=false) or
//  predict at two such points made the covariance singular. They now extend
//  linearly: strictly increasing, continuous at the bounds, with analytical
//  input / parameter derivatives matching finite differences.
// ==========================================================================
TEST_CASE("WarpKrigingPerWarpTest - bounded warps extend beyond the training range", "[warpkriging][extrapolation]") {
  struct Case {
    std::string name;
    std::unique_ptr<IWarp> warp;
    arma::vec params;
  };
  std::vector<Case> cases;
  cases.push_back({"kumaraswamy", std::make_unique<WarpKumaraswamy>(), {0.7, -0.6}});
  cases.push_back({"kumaraswamy b>1", std::make_unique<WarpKumaraswamy>(), {-0.5, 0.9}});
  cases.push_back({"knots(3)", std::make_unique<WarpKnots>(3), {0.4, -0.3, 0.8, -0.9}});
  cases.push_back({"boxcox l>0", std::make_unique<WarpBoxCox>(), {0.4}});
  cases.push_back({"boxcox l<0", std::make_unique<WarpBoxCox>(), {-0.5}});

  const double lo = 0.01, hi = 0.79;
  const arma::vec x = {-1.0, -0.2, 0.0, lo, 0.3, hi, 0.8, 0.85, 0.92, 2.0};
  const std::vector<double> outside = {-1.0, -0.2, 0.0, 0.8, 0.85, 0.92, 2.0};

  for (auto& c : cases) {
    INFO("warp=" << c.name);
    c.warp->set_params(c.params);
    c.warp->set_input_range(lo, hi);
    const arma::vec phi = c.warp->forward(x).col(0);
    REQUIRE(phi.is_finite());
    // strictly increasing: inputs beyond the range stay distinct
    for (arma::uword i = 0; i + 1 < x.n_elem; ++i)
      CHECK(phi(i + 1) > phi(i));
    // continuous where the extension starts (below lo, above hi); inside,
    // Box-Cox / Kumaraswamy may be steep near the bounds by construction
    const arma::vec pl = c.warp->forward(arma::vec{lo - 1e-9, lo}).col(0);
    const arma::vec ph = c.warp->forward(arma::vec{hi, hi + 1e-9}).col(0);
    CHECK(std::abs(pl(0) - pl(1)) <= 1e-6 * std::max(1.0, std::abs(pl(1))));
    CHECK(std::abs(ph(1) - ph(0)) <= 1e-6 * std::max(1.0, std::abs(ph(0))));
    // input derivative vs finite differences, beyond the range
    for (double xo : outside) {
      const double h = 1e-6;
      const arma::vec xp = {xo + h}, xm = {xo - h};
      const double fd = (c.warp->forward(xp)(0, 0) - c.warp->forward(xm)(0, 0)) / (2 * h);
      const double an = c.warp->deriv_input(xo)(0);
      INFO("x=" << xo << " deriv analytic=" << an << " fd=" << fd);
      CHECK(an > 0.0);
      CHECK(std::abs(an - fd) <= 1e-5 * std::max(1.0, std::abs(fd)));
    }
    // parameter gradient vs finite differences, beyond the range
    const arma::vec xo(outside);
    const arma::vec grad = c.warp->backward(xo, arma::ones<arma::mat>(xo.n_elem, 1));
    for (arma::uword k = 0; k < c.params.n_elem; ++k) {
      const double h = 1e-6;
      arma::vec pp = c.params, pm = c.params;
      pp(k) += h;
      pm(k) -= h;
      c.warp->set_params(pp);
      const double fp = arma::accu(c.warp->forward(xo));
      c.warp->set_params(pm);
      const double fm = arma::accu(c.warp->forward(xo));
      c.warp->set_params(c.params);
      const double fd = (fp - fm) / (2 * h);
      INFO("param " << k << " grad analytic=" << grad(k) << " fd=" << fd);
      CHECK(std::abs(grad(k) - fd) <= 1e-5 * std::max(1.0, std::abs(fd)));
    }
  }
}

TEST_CASE("WarpKrigingPerWarpTest - update(refit=false) and predict beyond the training range",
          "[warpkriging][extrapolation][update]") {
  const auto f = [](const arma::vec& v) {
    return arma::vec(1.0 - 0.5 * (arma::sin(12.0 * v) / (1.0 + v) + 2.0 * arma::cos(7.0 * v) % arma::pow(v, 5) + 0.7));
  };
  const std::string warp = GENERATE(std::string("kumaraswamy"), std::string("knots(2)"), std::string("boxcox"));
  INFO("warp=" << warp);
  arma::mat X(8, 1);
  X.col(0) = arma::linspace(0.01, 0.79, 8);
  const arma::vec y = f(X.col(0));
  WarpKriging wk({warp}, "gauss");
  wk.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS", "LL");
  const double s0 = wk.sigma2();

  // beyond the range, a prediction is no longer the one at the bound (a
  // training point, stdev ~ 0): the uncertainty grows away from the data
  arma::mat Xn(7, 1);
  Xn.col(0) = arma::vec{-0.3, -0.1, 0.01, 0.5, 0.79, 0.85, 0.92};
  auto [m, s, c_, md, sd] = wk.predict(Xn, true, false, false);
  INFO("mean=" << m.t() << "stdev=" << s.t());
  CHECK(m.is_finite());
  CHECK(s.is_finite());
  CHECK(m(1) != m(2));
  CHECK(m(5) != m(4));
  CHECK(s(1) > s(2) + 1e-3 * std::sqrt(s0));
  CHECK(s(5) > s(4) + 1e-3 * std::sqrt(s0));
  CHECK(s(0) >= s(1) * (1 - 1e-12));
  CHECK(s(6) >= s(5) * (1 - 1e-12));

  // update without refit by two points beyond the range: they used to
  // coincide in the warped space (singular covariance, sigma2 ~ 1e12)
  arma::mat Xu(2, 1);
  Xu.col(0) = arma::vec{0.85, 0.92};
  wk.update(f(Xu.col(0)), Xu, false);
  INFO("sigma2 fit=" << s0 << " after update=" << wk.sigma2());
  CHECK(std::isfinite(wk.sigma2()));
  CHECK(wk.sigma2() < 100.0 * s0);
  CHECK(std::isfinite(wk.logLikelihood()));
  auto [mu, su, cu, mdu, sdu] = wk.predict(Xu, true, false, false);
  CHECK(arma::approx_equal(mu, f(Xu.col(0)), "absdiff", 1e-6));  // interpolates the new points
}
