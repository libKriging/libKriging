// assert() is the check of this test: keep it in Release builds
#undef NDEBUG
#define _USE_MATH_DEFINES  // required for Visual Studio
/**
 * @file MLPKrigingTest.cpp
 * @brief Tests for the MLPKriging class (joint-MLP Deep Kernel Learning).
 */

#include "libKriging/KrigingLoader.hpp"
#include "libKriging/MLPKriging.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace libKriging;

static double f1d(double x) {
  return 1.0 - 0.5 * (std::sin(12.0 * x) / (1.0 + x) + 2.0 * std::cos(7.0 * x) * std::pow(x, 5) + 0.7);
}

static double f2(double x1, double x2) {
  return std::sin(3.0 * x1) + std::cos(4.0 * x2) + 0.5 * x1 * x2;
}

// ==========================================================================
//  Test 1: 1D + 2D fit/predict/simulate/update
// ==========================================================================
static void test_mlp_kriging_basic() {
  std::cout << "=== Test 1: MLPKriging (Deep Kernel Learning) ===" << std::endl;

  // --- 1a: 1D function ---
  {
    arma::vec X_train = arma::linspace(0.01, 0.99, 10);
    arma::mat X_mat(X_train.n_elem, 1);
    X_mat.col(0) = X_train;
    arma::vec y(X_train.n_elem);
    for (arma::uword i = 0; i < X_train.n_elem; ++i)
      y(i) = f1d(X_train(i));

    MLPKriging model({16, 8}, 2, "selu", "gauss");
    model.fit(y, X_mat, Trend::RegressionModel::Constant, true, "Adam", "LL", {{"max_iter_adam", "300"}});

    std::cout << model.summary();

    auto [mean_train, stdev_train, _c1b, _md1b, _sd1b] = model.predict(X_mat, true, false);
    double max_err = arma::max(arma::abs(mean_train - y));
    std::cout << "  [1D] Max train interp error:  " << max_err << std::endl;

    arma::vec x_pred = arma::linspace(0.01, 0.99, 50);
    arma::mat xp(50, 1);
    xp.col(0) = x_pred;
    auto [mean, stdev, _c2b, _md2b, _sd2b] = model.predict(xp, true, false);
    arma::vec ytrue(50);
    for (arma::uword i = 0; i < 50; ++i)
      ytrue(i) = f1d(x_pred(i));
    double rmse = std::sqrt(arma::mean(arma::square(mean - ytrue)));
    std::cout << "  [1D] RMSE on dense grid:      " << rmse << std::endl;
  }

  // --- 1b: Branin 2D ---
  {
    auto branin = [](double x1, double x2) -> double {
      double a = 1.0, b = 5.1 / (4.0 * M_PI * M_PI);
      double c = 5.0 / M_PI, r = 6.0, s = 10.0, t = 1.0 / (8.0 * M_PI);
      return a * std::pow(x2 - b * x1 * x1 + c * x1 - r, 2) + s * (1.0 - t) * std::cos(x1) + s;
    };

    arma::uword n = 20;
    arma::arma_rng::set_seed(77);
    arma::mat X = arma::randu<arma::mat>(n, 2);
    arma::vec y(n);
    for (arma::uword i = 0; i < n; ++i)
      y(i) = branin(X(i, 0) * 15.0 - 5.0, X(i, 1) * 15.0);

    MLPKriging model({16, 8}, 2, "selu", "gauss");
    model.fit(y, X, Trend::RegressionModel::Constant, true, "Adam", "LL", {{"max_iter_adam", "300"}});

    std::cout << model.summary();

    arma::mat X_test = arma::randu<arma::mat>(10, 2);
    auto [mean, stdev, _c3b, _md3b, _sd3b] = model.predict(X_test, true, false);
    assert(mean.n_elem == 10);
    assert(stdev.n_elem == 10);
    assert(mean.is_finite());
    assert(stdev.is_finite());

    std::cout << "  [2D] Predicted mean range:  [" << arma::min(mean) << ", " << arma::max(mean) << "]" << std::endl;
    std::cout << "  [2D] Predicted stdev range: [" << arma::min(stdev) << ", " << arma::max(stdev) << "]" << std::endl;

    arma::mat sims = model.simulate(20, 42, X_test);
    assert(sims.n_rows == 10 && sims.n_cols == 20);
    assert(sims.is_finite());

    arma::mat X_new = arma::randu<arma::mat>(3, 2);
    arma::vec y_new(3);
    for (arma::uword i = 0; i < 3; ++i)
      y_new(i) = branin(X_new(i, 0) * 15.0 - 5.0, X_new(i, 1) * 15.0);
    model.update(y_new, X_new, false);
    std::cout << "  [2D] n after update: " << model.y().n_elem << std::endl;
    assert(model.y().n_elem == n + 3);
  }

  std::cout << "  PASSED\n" << std::endl;
}

// ==========================================================================
//  Test 2: Derivative check vs finite differences
// ==========================================================================
static void check_deriv_vs_fd(const MLPKriging& model,
                              const arma::mat& X_new,
                              const std::vector<arma::uword>& check_dims,
                              const std::string& label,
                              double h = 1e-4,
                              double rel_tol = 0.15,
                              double abs_tol = 0.1) {
  auto [mean, stdev, cov, mean_deriv, stdev_deriv] = model.predict(X_new, true, false, true);

  const arma::uword n_n = X_new.n_rows;
  for (arma::uword i = 0; i < n_n; ++i) {
    for (arma::uword dim : check_dims) {
      // Use single-point predictions to avoid numerical noise from multi-point
      // triangular solves on ill-conditioned correlation matrices.
      arma::mat Xp(1, X_new.n_cols);
      arma::mat Xm(1, X_new.n_cols);
      Xp.row(0) = X_new.row(i);
      Xm.row(0) = X_new.row(i);
      Xp(0, dim) += h;
      Xm(0, dim) -= h;
      auto [mp, sp, _cp, _mdp, _sdp] = model.predict(Xp, true, false);
      auto [mm, sm, _cm, _mdm, _sdm] = model.predict(Xm, true, false);

      double dmean_num = (mp(0) - mm(0)) / (2.0 * h);
      double dstdev_num = (sp(0) - sm(0)) / (2.0 * h);
      double dmean_ana = mean_deriv(i, dim);
      double dstdev_ana = stdev_deriv(i, dim);

      double mean_err = std::abs(dmean_num - dmean_ana) / (std::abs(dmean_num) + abs_tol);
      double stdev_err = std::abs(dstdev_num - dstdev_ana) / (std::abs(dstdev_num) + abs_tol);

      if (mean_err > rel_tol) {
        std::cerr << "  [" << label << "] mean deriv mismatch at i=" << i << " dim=" << dim << ": num=" << dmean_num
                  << " ana=" << dmean_ana << " err=" << mean_err << std::endl;
        assert(false);
      }
      if (stdev_err > rel_tol) {
        std::cerr << "  [" << label << "] stdev deriv mismatch at i=" << i << " dim=" << dim << ": num=" << dstdev_num
                  << " ana=" << dstdev_ana << " err=" << stdev_err << std::endl;
        assert(false);
      }
    }
  }
  std::cout << "  [" << label << "] derivative check PASSED" << std::endl;
}

// ==========================================================================
//  predict(..., method "iterative(...)") matches the exact predict
//  (matrix-free CG on the warped inputs vs Cholesky)
// ==========================================================================
static void test_predict_iterative() {
  std::cout << "=== MLPKriging: predict method iterative matches predict() ===" << std::endl;

  arma::vec X_train = arma::linspace(0.01, 0.99, 10);
  arma::mat X_mat(X_train.n_elem, 1);
  X_mat.col(0) = X_train;
  arma::vec y(X_train.n_elem);
  for (arma::uword i = 0; i < X_train.n_elem; ++i)
    y(i) = f1d(X_train(i));

  // theta seeded at a moderate value: a free fit on this small noise-free
  // data drifts toward a large theta (near-singular R), unrelated to CG
  MLPKriging model({16, 8}, 2, "selu", "gauss");
  MLPKriging::Parameters params;
  params.theta = arma::vec{0.3, 0.3};  // size d_out=2
  model.fit(y, X_mat, Trend::RegressionModel::Constant, true, "Adam", "LL", params);

  arma::vec x_pred = arma::linspace(0.01, 0.99, 20);
  arma::mat xp(20, 1);
  xp.col(0) = x_pred;

  auto [mean_ex, stdev_ex, _cov, _md, _sd] = model.predict(xp, true, false);
  // converged CG (200 n iterations, tol 1e-12): the formulas, not the default budget, are checked
  auto [mean_cg, stdev_cg, _c2, _m2, _s2] = model.predict(xp, true, false, false, "iterative(30,0,20,200,1e-12)");

  double mean_err = arma::abs(mean_cg - mean_ex).max();
  double stdev_err = arma::abs(stdev_cg - stdev_ex).max();
  // The iterative stdev solves run at sqrt(tol) (predictIterative_impl), so the
  // VARIANCE is what is accurate to that level: near a training point the
  // variance is close to 0 and its square root amplifies an error d into
  // sqrt(d) (stdev diff 6e-5 on macOS arm64, 1.2e-6 on Linux). The variance
  // error is of order stdev_tol * cond(R) = 1e-6 * cond(R): compared on the
  // variances, relative to the largest one, at 1e-3 (a wrong variance or GLS
  // formula gives an O(1) error; the mean, solved at tol, is checked tightly).
  double var_err = arma::abs(arma::square(stdev_cg) - arma::square(stdev_ex)).max();
  double var_max = arma::square(stdev_ex).max();
  std::cout << "  max |mean diff|  = " << mean_err << std::endl;
  std::cout << "  max |stdev diff| = " << stdev_err << std::endl;
  std::cout << "  max |var diff| / max var = " << var_err / var_max << std::endl;
  assert(mean_err < 1e-4 * arma::stddev(y));
  assert(var_err < 1e-3 * var_max);

  bool threw = false;
  try {
    model.predict(xp, true, true, false, "iterative");  // return_cov: exact only
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);

  std::cout << "  PASSED\n" << std::endl;
}

static void test_predict_derivative() {
  std::cout << "=== Test 2: MLPKriging predict derivative vs finite differences ===" << std::endl;

  arma::arma_rng::set_seed(88);
  const arma::uword n = 20;
  arma::mat X = arma::randu<arma::mat>(n, 2);
  arma::vec y(n);
  for (arma::uword i = 0; i < n; ++i)
    y(i) = f2(X(i, 0), X(i, 1));

  MLPKriging model({16, 8}, 2, "selu", "gauss");
  model.fit(y, X, Trend::RegressionModel::Constant, false, "Adam", "LL", {{"max_iter_adam", "100"}});

  arma::mat X_new = arma::randu<arma::mat>(5, 2);
  check_deriv_vs_fd(model, X_new, {0, 1}, "MLPKriging 2D gauss");

  std::cout << "  PASSED\n" << std::endl;
}

static void test_save_load_dispatch() {
  std::cout << "=== Test 3: MLPKriging save/load dispatch ===" << std::endl;

  arma::vec X_train = arma::linspace(0.01, 0.99, 8);
  arma::mat X_mat(X_train.n_elem, 1);
  X_mat.col(0) = X_train;
  arma::vec y(X_train.n_elem);
  for (arma::uword i = 0; i < X_train.n_elem; ++i)
    y(i) = f1d(X_train(i));

  MLPKriging model({8, 4}, 2, "selu", "gauss");
  model.fit(y, X_mat, Trend::RegressionModel::Constant, false, "Adam", "LL", {{"max_iter_adam", "50"}});

  const std::string filename = "mlp_dispatch_test.json";
  model.save(filename);
  assert(KrigingLoader::describe(filename) == KrigingLoader::KrigingType::MLPKriging);

  MLPKriging loaded = MLPKriging::load(filename);
  auto [mean, _stdev, _cov, _mean_deriv, _stdev_deriv] = loaded.predict(X_mat, true, false);
  assert(mean.n_elem == X_mat.n_rows);
  assert(mean.is_finite());

  std::remove(filename.c_str());
  std::cout << "  PASSED\n" << std::endl;
}

// ==========================================================================
//  Test: save/load of an unfitted MLPKriging (issue #543)
//
//  The joint MLP is built at fit time from the input dimension of X: an
//  unfitted model has no network and no warp parameters. load() used to build
//  a 0-input network and read its parameters out of an empty vector (segfault).
// ==========================================================================
static void test_save_load_unfitted() {
  std::cout << "=== Test: save/load of an unfitted MLPKriging (issue #543) ===" << std::endl;

  MLPKriging model({8, 4}, 2, "selu", "gauss");
  const std::string filename = "mlp_unfitted_test.json";
  model.save(filename);
  assert(KrigingLoader::describe(filename) == KrigingLoader::KrigingType::MLPKriging);

  MLPKriging loaded = MLPKriging::load(filename);
  std::remove(filename.c_str());
  if (loaded.is_fitted())
    throw std::runtime_error("unfitted MLPKriging reloaded as fitted");

  // The reloaded model fits and predicts like a new one.
  arma::vec X_train = arma::linspace(0.01, 0.99, 8);
  arma::mat X_mat(X_train.n_elem, 1);
  X_mat.col(0) = X_train;
  arma::vec y(X_train.n_elem);
  for (arma::uword i = 0; i < X_train.n_elem; ++i)
    y(i) = f1d(X_train(i));
  loaded.fit(y, X_mat, Trend::RegressionModel::Constant, false, "Adam", "LL", {{"max_iter_adam", "50"}});
  auto [mean, _stdev, _cov, _mean_deriv, _stdev_deriv] = loaded.predict(X_mat, true, false);
  if (!(mean.n_elem == X_mat.n_rows && mean.is_finite()))
    throw std::runtime_error("reloaded unfitted MLPKriging: bad prediction after fit");

  std::cout << "  PASSED\n" << std::endl;
}

static void test_explicit_parameters() {
  std::cout << "=== Test: explicit theta / mlp_params (Parameters + tuning) ===" << std::endl;

  arma::mat X(8, 2);
  X.col(0) = arma::linspace(0.01, 0.99, 8);
  X.col(1) = arma::linspace(0.9, 0.1, 8);
  arma::vec y = arma::sin(3 * X.col(0)) + arma::square(X.col(1));

  MLPKriging model({3}, 2, "tanh", "gauss");
  model.fit(y, X, Trend::RegressionModel::Constant, false, "none", "LL");
  const arma::uword n_w = model.mlp_params().n_elem;
  if (n_w != 17)  // 2*3+3 + 3*2+2
    throw std::runtime_error("unexpected number of MLP weights");
  arma::vec w(n_w);
  for (arma::uword k = 0; k < n_w; ++k)
    w(k) = static_cast<double>(static_cast<int>(((k + 1) * 7) % 11) - 5) / 10;

  MLPKriging::Parameters p;
  p.theta = arma::vec{0.3, 0.4};
  p.mlp_params = w;
  model.fit(y, X, Trend::RegressionModel::Constant, false, "none", "LL", p, {{"max_iter_adam", "3"}});
  if (arma::any(model.theta() != arma::vec{0.3, 0.4}) || arma::any(model.mlp_params() != w))
    throw std::runtime_error("explicit theta / mlp_params not kept with optim none");

  // deprecated name: the 1.2 aggregate {theta, weights} sets warp_params, still honoured
  MLPKriging::Parameters p_old{arma::vec{0.5, 0.6}, arma::vec(-w)};
  model.fit(y, X, Trend::RegressionModel::Constant, false, "none", "LL", p_old);
  if (arma::any(model.theta() != arma::vec{0.5, 0.6}) || arma::any(model.mlp_params() != -w))
    throw std::runtime_error("deprecated warp_params seed not honoured");

  // both names, or a seed given as a string tuning option: refused
  MLPKriging::Parameters p_both = p;
  p_both.warp_params = w;
  bool refused = false;
  try {
    model.fit(y, X, Trend::RegressionModel::Constant, false, "none", "LL", p_both);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  if (!refused)
    throw std::runtime_error("mlp_params and warp_params together not refused");
  for (const char* key : {"theta", "mlp_params", "warp_params"}) {
    refused = false;
    try {
      model.fit(y, X, Trend::RegressionModel::Constant, false, "none", "LL", {{key, "0.1 0.2"}});
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    if (!refused)
      throw std::runtime_error(std::string("string seed not refused: ") + key);
  }

  std::cout << "  PASSED\n" << std::endl;
}

static void test_copy() {
  std::cout << "=== Test: copy is the same model, not a refit ===" << std::endl;

  arma::mat X(10, 2);
  X.col(0) = arma::linspace(0.01, 0.99, 10);
  X.col(1) = arma::linspace(0.9, 0.1, 10);
  X(3, 1) = 0.2;
  arma::vec y = arma::sin(3 * X.col(0)) + arma::square(X.col(1));
  arma::mat Xn = {{0.05, 0.95}, {0.5, 0.5}, {0.77, 0.21}};

  // an Adam-only fit: a refit with the default options (BFGS4) would give other values
  MLPKriging model({3}, 2, "tanh", "gauss");
  model.fit(y, X, Trend::RegressionModel::Linear, true, "Adam", "LL", {{"max_iter_adam", "20"}});
  MLPKriging c(model, ExplicitCopySpecifier{});
  if (arma::any(c.theta() != model.theta()) || arma::any(c.mlp_params() != model.mlp_params())
      || c.sigma2() != model.sigma2() || c.optim() != model.optim() || c.objective() != model.objective()
      || c.normalize() != model.normalize() || c.regmodel() != model.regmodel()
      || c.hidden_dims() != model.hidden_dims() || c.activation() != model.activation()
      || c.var_scale() != model.var_scale())
    throw std::runtime_error("copy: different parameters or settings");
  auto [m0, s0, _c0, _d0, _e0] = model.predict(Xn, true, false);
  auto [m1, s1, _c1, _d1, _e1] = c.predict(Xn, true, false);
  if (arma::any(m0 != m1) || arma::any(s0 != s1))
    throw std::runtime_error("copy: different predictions");
  if (arma::any(arma::vectorise(model.simulate(3, 7, Xn) != c.simulate(3, 7, Xn))))
    throw std::runtime_error("copy: different simulations");

  // independent: updating the copy leaves the original unchanged
  c.update(arma::vec{0.4}, arma::mat{{0.3, 0.3}}, false);
  if (c.y().n_elem != 11 || model.y().n_elem != 10)
    throw std::runtime_error("copy: not independent of the original");

  // an unfitted model copies as unfitted
  MLPKriging u({3}, 2, "tanh", "gauss");
  MLPKriging uc(u, ExplicitCopySpecifier{});
  if (uc.is_fitted())
    throw std::runtime_error("copy of an unfitted model is fitted");

  std::cout << "  PASSED\n" << std::endl;
}

// ==========================================================================
//  Test: default single-start optimiser actually optimises (issue #382)
//
//  The default fit used to stop after a few ms at a poor optimum: the joint
//  L-BFGS-B was capped at Optim::max_iteration (20) for ~40 parameters, and
//  the former "BFGS+Adam" default moved the MLP weights by at most ~0.01.
// ==========================================================================
static void test_default_optim_branin() {
  std::cout << "=== Test: default optim on Branin 2D (issue #382) ===" << std::endl;

  auto branin = [](const arma::mat& U) -> arma::vec {
    arma::vec x1 = 15.0 * U.col(0) - 5.0, x2 = 15.0 * U.col(1);
    return arma::square(x2 - 5.1 / (4.0 * M_PI * M_PI) * arma::square(x1) + 5.0 / M_PI * x1 - 6.0)
           + 10.0 * (1.0 - 1.0 / (8.0 * M_PI)) * arma::cos(x1) + 10.0;
  };

  arma::arma_rng::set_seed(3);
  const arma::uword n = 30;
  arma::mat X(n, 2);
  for (arma::uword j = 0; j < 2; ++j)  // Latin hypercube
    X.col(j) = (arma::conv_to<arma::vec>::from(arma::randperm(n)) + arma::randu<arma::vec>(n)) / n;
  arma::vec y = branin(X);
  arma::mat Xt = arma::randu<arma::mat>(500, 2);
  arma::vec yt = branin(Xt);

  auto q2 = [&](const MLPKriging& m) {
    arma::vec pred = std::get<0>(m.predict(Xt, false, false, false));
    return 1.0 - arma::accu(arma::square(yt - pred)) / arma::accu(arma::square(yt - arma::mean(yt)));
  };

  MLPKriging m_default({8}, 2, "tanh", "matern5_2");
  m_default.fit(y, X);
  MLPKriging m_multi({8}, 2, "tanh", "matern5_2");
  m_multi.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS3");
  MLPKriging m_single({8}, 2, "tanh", "matern5_2");
  m_single.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS");

  const double q2_default = q2(m_default);
  const double q2_multi = q2(m_multi);
  const double q2_single = q2(m_single);
  std::cout << "  default optim=" << m_default.optim() << "  Q2=" << q2_default << "  LL=" << m_default.logLikelihood()
            << std::endl;
  std::cout << "  BFGS3             Q2=" << q2_multi << "  LL=" << m_multi.logLikelihood() << std::endl;
  std::cout << "  BFGS              Q2=" << q2_single << "  LL=" << m_single.logLikelihood() << std::endl;

  // "BFGS4" since 2.0 (#467); "BFGS" (single start) up to 1.x.
  if (m_default.optim() != "BFGS4")
    throw std::runtime_error("MLPKriging default optim should be \"BFGS4\", got \"" + m_default.optim() + "\"");
  if (!(q2_default > 0.95))
    throw std::runtime_error("MLPKriging default fit on Branin: Q2 = " + std::to_string(q2_default) + " <= 0.95");
  if (!(q2_single > 0.95))
    throw std::runtime_error("MLPKriging BFGS fit on Branin: Q2 = " + std::to_string(q2_single) + " <= 0.95");
  // No LL ordering between a multistart and the single start: the first multistart
  // start begins from the same point, but runs on a clone in a worker thread
  // and, over hundreds of iterations of a non-convex problem, round-off differences
  // (BLAS kernels, buffer alignment) can lead it to another local optimum
  // (seen on CI: single -79.4, BFGS3 -80.9; locally both -81.1).
  if (!(q2_multi > 0.95))
    throw std::runtime_error("MLPKriging BFGS3 fit on Branin: Q2 = " + std::to_string(q2_multi) + " <= 0.95");
}

// ==========================================================================
//  main
// ==========================================================================
int main() {
  try {
    test_mlp_kriging_basic();
    test_predict_iterative();
    test_predict_derivative();
    test_save_load_dispatch();
    test_save_load_unfitted();
    test_explicit_parameters();
    test_copy();
    test_default_optim_branin();

    std::cout << "============================================\n"
              << "  ALL MLPKriging TESTS PASSED\n"
              << "============================================" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "\n*** TEST FAILED: " << e.what() << " ***" << std::endl;
    return 1;
  }
  return 0;
}
