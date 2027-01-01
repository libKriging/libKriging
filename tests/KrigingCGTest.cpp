// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/Gpu.hpp"
#include "libKriging/Kriging.hpp"
#include "libKriging/LinearAlgebra.hpp"
#include "libKriging/Optim.hpp"
#include "libKriging/Parallel.hpp"
#include "CGTestAccess.hpp"
// clang-format on

#ifdef _OPENMP
#include <omp.h>
#endif

// Cross-platform environment variable functions (mirrors the same helper in
// NuggetKrigingTest.cpp/NoiseKrigingTest.cpp).
#ifdef _WIN32
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
inline int setenv_portable(const char* name, const char* value, int overwrite) {
  if (!overwrite && std::getenv(name) != nullptr) {
    return 0;
  }
  return _putenv_s(name, value);
}
inline int unsetenv_portable(const char* name) {
  return _putenv_s(name, "");
}
#else
inline int setenv_portable(const char* name, const char* value, int overwrite) {
  return setenv(name, value, overwrite);
}
inline int unsetenv_portable(const char* name) {
  return unsetenv(name);
}
#endif

static double f2d(double x1, double x2) {
  return std::sin(3.0 * x1) + std::cos(5.0 * x2) + x1 * x2;
}

static void make_data(arma::uword n, arma::mat& X, arma::vec& y, unsigned seed = 123) {
  arma::arma_rng::set_seed(seed);
  X = arma::mat(n, 2, arma::fill::randu);
  y = arma::vec(n);
  for (arma::uword i = 0; i < n; ++i)
    y(i) = f2d(X(i, 0), X(i, 1));
}

// A CG solve over `nprobe` right-hand sides (each up to max_iter=2n Krylov
// iterations, each an O(n^2) matvec) is the expensive part of every
// CG gradient evaluation. Free BFGS optimization on top of that
// multiplies it by however many iterations BFGS needs, which explodes fast.
// Every test below therefore fits with optim="none" and a fixed theta
// (isolating the objective/gradient's own correctness from Optim.cpp's
// convergence behaviour) and keeps n/nprobe small, except the one dedicated
// smoke test that deliberately exercises a real free BFGS fit.
static Kriging make_fixed_theta_cg(const arma::vec& y,
                                   const arma::mat& X,
                                   const std::string& method,
                                   double theta_val = 0.3) {
  Kriging::Parameters params;
  params.theta = arma::mat(1, X.n_cols, arma::fill::value(theta_val));
  params.is_theta_estim = false;
  return Kriging(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "none", "LL", params, method);
}

// Same, with settings that the method string does not give
static Kriging make_fixed_theta_cg(const arma::vec& y,
                                   const arma::mat& X,
                                   const Kriging::CGSpec& spec,
                                   double theta_val = 0.3) {
  Kriging k = make_fixed_theta_cg(y, X, Kriging::cg_method_string(spec), theta_val);
  CGTestAccess::set(k, spec);
  return k;
}

template <class... Args>
static Kriging::CGSpec spec(Args... args) {
  return CGTestAccess::spec(args...);
}

// -----------------------------------------------------------------------------

TEST_CASE("CG objective spec parsing and validation", "[cg][kriging]") {
  arma::mat X;
  arma::vec y;
  make_data(25, X, y);

  // the rank is the only argument
  for (const std::string good : {"cg", "cg(8)", "cg(0)", "cg(1000)"})
    CHECK_NOTHROW(make_fixed_theta_cg(y, X, good));
  for (const std::string bad :
       {"cg()", "cg(x)", "cg(-3)", "cg(10", "cg(8x)", "cg(8.5)", "cg(8,)", "cg(30,8)", "cg(30,8,20,2,1e-4,1e-4)"})
    CHECK_THROWS_AS(make_fixed_theta_cg(y, X, bad), std::invalid_argument);
  CHECK_THROWS_WITH(make_fixed_theta_cg(y, X, "cg(30,8)"), Catch::Contains("a single argument, the rank"));
  CHECK_THROWS_WITH(make_fixed_theta_cg(y, X, "exact").predict(X, false, false, false, "cg(30,8)"),
                    Catch::Contains("a single argument, the rank"));

  // former name (never released), and near misses: refused, the error names "cg(rank)"
  Kriging k_exact = make_fixed_theta_cg(y, X, "exact");
  for (const std::string bad : {"iterative", "iterative(8)", "cg8", "cgs"}) {
    CHECK_THROWS_WITH(make_fixed_theta_cg(y, X, bad), Catch::Contains("\"cg(rank)\""));
    CHECK_THROWS_WITH(k_exact.predict(X, false, false, false, bad), Catch::Contains("\"cg(rank)\""));
  }

  // defaults: 30 probes, rank min(n, 200) at fit, min(n / 2, 200) at predict
  const Kriging::CGSpec def = Kriging::parse_cg_method("cg");
  CHECK(def.nprobe == 30);
  CHECK(def.fit_rank(1000) == 200);
  CHECK(def.fit_rank(150) == 150);
  CHECK(def.predict_rank(1000) == 200);
  CHECK(def.predict_rank(150) == 75);
  CHECK(Kriging::parse_cg_method("cg(0)").fit_rank(1000) == 0);
  CHECK(Kriging::parse_cg_method("cg(0)").predict_rank(1000) == 0);
  CHECK(Kriging::parse_cg_method("cg(400)").predict_rank(1000) == 400);

  // method "cg": noise model None and objective "LL" only, explicit errors
  Kriging knug("matern5_2", Kriging::NoiseModel::Nugget);
  CHECK_THROWS_AS(knug.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS", "LL", {}, "cg(8)"),
                  std::invalid_argument);
  Kriging kloo("matern5_2");
  CHECK_THROWS_AS(kloo.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS", "LOO", {}, "cg(8)"),
                  std::invalid_argument);
  CHECK_THROWS_AS(kloo.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS", "LMP", {}, "cg(8)"),
                  std::invalid_argument);

  // canonical method string
  CHECK(make_fixed_theta_cg(y, X, "cg").method() == "cg");
  CHECK(make_fixed_theta_cg(y, X, "cg( 8 )").method() == "cg(8)");
}

TEST_CASE("CG: a looser CG tolerance costs no accuracy", "[cg][kriging]") {
  // The default CG tolerance is 1e-4, not 1e-8, because the log-determinant
  // it is paired with is a stochastic SLQ estimate whose bias dominates: the
  // linear solves are NOT the accuracy-limiting step, so tightening them
  // only buys iterations. Guard that property -- if a future change makes
  // the log-det exact enough that cg_tol starts to matter, this test is
  // where that shows up.
  arma::mat X;
  arma::vec y;
  make_data(120, X, y);
  const arma::vec theta{0.3, 0.3};

  const double ll_tight
      = std::get<0>(make_fixed_theta_cg(y, X, spec(24, 0, 60, 2, 1e-10)).logLikelihoodCGFun(theta, false));
  const double ll_default = std::get<0>(make_fixed_theta_cg(y, X, spec(24, 0, 60)).logLikelihoodCGFun(theta, false));

  INFO("ll(cg_tol=1e-10) = " << ll_tight << ", ll(default cg_tol) = " << ll_default);
  CHECK(std::abs(ll_default - ll_tight) <= 1e-3 * std::abs(ll_tight) + 1e-6);
}

TEST_CASE("CG: the CG tolerance of the probes defaults to cg_tol and can be loosened on its own", "[cg][kriging]") {
  // probes_cg_tol only governs the gradient's Hutchinson-probe
  // CG solve (W = R^-1*probes); the [F|y] solve always uses cg_tol. Two properties to guard:
  //  1. the default (0) must behave EXACTLY as probes_cg_tol == cg_tol;
  //  2. loosening ONLY probes_cg_tol (keeping cg_tol tight) must cost no
  //     meaningful accuracy -- same "buys iterations, not accuracy"
  //     argument as cg_tol itself (docs/math/CG.md), since the probe
  //     solve only feeds a stochastic Hutchinson trace estimate.
  arma::mat X;
  arma::vec y;
  make_data(120, X, y);
  const arma::vec theta{0.3, 0.3};

  const auto [ll_omitted, g_omitted]
      = make_fixed_theta_cg(y, X, spec(24, 0, 60, 2, 1e-6)).logLikelihoodCGFun(theta, true);
  const auto [ll_explicit_same, g_explicit_same]
      = make_fixed_theta_cg(y, X, spec(24, 0, 60, 2, 1e-6, 1e-6)).logLikelihoodCGFun(theta, true);

  INFO("ll(default probes_cg_tol, cg_tol=1e-6) = " << ll_omitted
                                                   << ", ll(probes_cg_tol=cg_tol=1e-6) = " << ll_explicit_same);
  CHECK(ll_omitted == ll_explicit_same);  // same probe seed, same tol -> bit-identical CG trajectory
  CHECK(arma::approx_equal(g_omitted, g_explicit_same, "absdiff", 0.0));

  // probes_cg_tol only feeds W = R^-1*probes, used solely by the gradient's
  // Hutchinson trace term -- it does NOT touch the log-likelihood VALUE at
  // all (beta/sigma2/SSE/logdetR all come from the [F|y] solve and the SLQ
  // matvec, never from W). Guard that invariant, then check the gradient
  // itself degrades negligibly when only probes_cg_tol is loosened.
  const auto [ll_tight_probes, g_tight_probes]
      = make_fixed_theta_cg(y, X, spec(24, 0, 60, 2, 1e-6, 1e-6)).logLikelihoodCGFun(theta, true);
  const auto [ll_loose_probes, g_loose_probes]
      = make_fixed_theta_cg(y, X, spec(24, 0, 60, 2, 1e-6, 1e-2)).logLikelihoodCGFun(theta, true);

  INFO("ll(probes_cg_tol=1e-6) = " << ll_tight_probes << ", ll(probes_cg_tol=1e-2) = " << ll_loose_probes);
  CHECK(ll_tight_probes == ll_loose_probes);  // value is independent of probes_cg_tol by construction

  const double g_err = arma::norm(g_loose_probes - g_tight_probes);
  const double g_norm = arma::norm(g_tight_probes);
  INFO("grad(probes_cg_tol=1e-6) = " << g_tight_probes.t() << "grad(probes_cg_tol=1e-2) = " << g_loose_probes.t());
  CHECK(g_err <= 1e-3 * g_norm + 1e-6);
}

TEST_CASE("CG: more SLQ Lanczos steps tighten the log-det estimate", "[cg][kriging]") {
  // On an ill-conditioned R, without preconditioner, a 20-step Lanczos quadrature
  // under-resolves the spectrum and the concentrated log-likelihood is
  // biased; raising lanczos_steps must move it toward the exact value
  // (Lanczos quadrature -> exact as steps -> n). Fixed probe seed, fixed
  // theta => fully deterministic.
  arma::mat X;
  arma::vec y;
  make_data(120, X, y);
  const arma::vec theta{0.3, 0.3};

  const double ll_exact = std::get<0>(make_fixed_theta_cg(y, X, spec(24)).logLikelihoodFun(theta, false, false));
  const double err_20
      = std::abs(std::get<0>(make_fixed_theta_cg(y, X, spec(24, 0, 20)).logLikelihoodCGFun(theta, false)) - ll_exact);
  const double err_more
      = std::abs(std::get<0>(make_fixed_theta_cg(y, X, spec(24, 0, 120)).logLikelihoodCGFun(theta, false)) - ll_exact);

  INFO("|ll_iter - ll_exact|: 20 steps = " << err_20 << ", 120 steps = " << err_more);
  CHECK(err_more <= err_20 + 1e-6);  // more Lanczos steps are never meaningfully worse
  if (err_20 > 0.02 * std::abs(ll_exact) + 1.0)
    CHECK(err_more < 0.75 * err_20);  // and materially better when 20 steps are biased
}

TEST_CASE("CG approximates the exact concentrated log-likelihood", "[cg][kriging]") {
  // A moderate probe count keeps the SLQ/Hutchinson estimators' inherent
  // stochastic error small enough for a meaningful (not exact -- there is
  // no finite-m exact limit here, unlike LLNystrom's k=n case) comparison.
  // Probes are drawn with a FIXED seed (make_cg_probes), so this is
  // fully reproducible run to run, not flaky.
  arma::mat X;
  arma::vec y;
  make_data(40, X, y);

  Kriging k = make_fixed_theta_cg(y, X, spec(40));

  for (const arma::vec& theta : {arma::vec{0.2, 0.2}, arma::vec{0.4, 0.3}}) {
    auto [ll_it, gv] = k.logLikelihoodCGFun(theta, false);
    auto [ll, gl] = k.logLikelihoodFun(theta, false, false);
    INFO("theta=" << theta.t() << ": 40 probes: " << ll_it << " vs exact LL = " << ll);
    CHECK(std::abs(ll_it - ll) < 0.15 * std::abs(ll) + 1.0);
  }
}

TEST_CASE("CG analytic gradient points in an ascending direction", "[cg][kriging]") {
  arma::mat X;
  arma::vec y;
  make_data(30, X, y);

  Kriging k = make_fixed_theta_cg(y, X, spec(20));

  for (const arma::vec& theta : {arma::vec{0.2, 0.3}, arma::vec{0.5, 0.15}, arma::vec{0.3, 0.3}}) {
    auto [ll0, grad] = k.logLikelihoodCGFun(theta, true);
    REQUIRE(grad.n_elem == theta.n_elem);
    REQUIRE(arma::norm(grad) > 0.0);
    const arma::vec dir = arma::normalise(grad);
    const double step = 1e-3;
    const double ll_up = std::get<0>(k.logLikelihoodCGFun(theta + step * dir, false));
    INFO("theta=" << theta.t() << ": ll0=" << ll0 << " ll_up=" << ll_up);
    CHECK(ll_up > ll0);
  }
}

TEST_CASE("CG analytic gradient approximately matches finite differences", "[cg][kriging]") {
  // Unlike LLNystrom's exact Woodbury identities, the analytic gradient here
  // is an *independent* stochastic estimator from the log-det it accompanies:
  // stochasticLogDet approximates z^T log(A) z via a *truncated* Lanczos
  // quadrature, while the analytic gradient's trace term is a plain
  // Hutchinson estimate of z^T A^-1 dA/dtheta z using the exact (CG-solved)
  // A^-1. Both are unbiased estimators of the same true quantities in
  // expectation, but for one FIXED set of probes their FD relationship is
  // only approximate, not exact -- so this checks order-of-magnitude and
  // sign agreement, not a tight numerical match.
  arma::mat X;
  arma::vec y;
  make_data(35, X, y);

  Kriging k = make_fixed_theta_cg(y, X, spec(60));

  const double h = 1e-3;
  const arma::vec theta{0.4, 0.4};
  auto [ll0, grad] = k.logLikelihoodCGFun(theta, true);
  REQUIRE(grad.n_elem == 2);

  for (arma::uword kk = 0; kk < 2; ++kk) {
    arma::vec theta_p = theta;
    arma::vec theta_m = theta;
    theta_p(kk) += h;
    theta_m(kk) -= h;
    const double ll_p = std::get<0>(k.logLikelihoodCGFun(theta_p, false));
    const double ll_m = std::get<0>(k.logLikelihoodCGFun(theta_m, false));
    const double fd = (ll_p - ll_m) / (2 * h);
    INFO("dim=" << kk << " analytic=" << grad(kk) << " fd=" << fd);
    CHECK(grad(kk) * fd > 0.0);  // same sign
    CHECK(std::abs(grad(kk) - fd) < 0.5 * (std::abs(grad(kk)) + std::abs(fd)) + 3.0);
  }
}

TEST_CASE("cg(rank) Nystrom-preconditioned CG matches the unpreconditioned objective/gradient", "[cg][kriging]") {
  // The preconditioner changes both stochastic estimators: the log-determinant
  // is logdetP_pc + SLQ(Rtilde) instead of SLQ(R), and the trace of the gradient
  // is estimated on probes drawn in the whitened coordinates. Same expectations,
  // different values for one probe realization: ll only agrees in an
  // order-of-magnitude sense, the gradients are compared with the exact one.
  //
  // Force single-threaded execution for this comparison specifically: both
  // Rmul's row-parallel matvec (Kriging.cpp) and conjugateGradient's
  // column-parallel per-probe solve (LinearAlgebra.cpp) are internally
  // multi-threaded, and although each is individually deterministic for a
  // FIXED thread count, that count itself varies across machines/CI
  // runners -- producing a rounding-order difference tight enough to
  // occasionally cross this test's tolerance (observed failing on CI, never
  // locally, with two separate runs landing on two slightly different
  // near-miss values). Setting both env vars AND calling
  // omp_set_num_threads(1) directly, since libgomp/MSVC OpenMP read
  // OMP_NUM_THREADS once at first use and don't hot-reload later setenv
  // calls -- the explicit API call is what actually guarantees it here.
  const char* old_openblas = std::getenv("OPENBLAS_NUM_THREADS");
  const char* old_omp = std::getenv("OMP_NUM_THREADS");
  setenv_portable("OPENBLAS_NUM_THREADS", "1", 1);
  setenv_portable("OMP_NUM_THREADS", "1", 1);
#ifdef _OPENMP
  const int old_omp_max_threads = omp_get_max_threads();
  omp_set_num_threads(1);
#endif

  arma::mat X;
  arma::vec y;
  make_data(35, X, y);

  Kriging k_plain = make_fixed_theta_cg(y, X, spec(30, 0, 20, 2, 1e-10));
  Kriging k_pc = make_fixed_theta_cg(y, X, spec(30, 15, 20, 2, 1e-10));

  const arma::vec theta{0.35, 0.3};
  auto [ll_plain, grad_plain] = k_plain.logLikelihoodCGFun(theta, true);
  auto [ll_pc, grad_pc] = k_pc.logLikelihoodCGFun(theta, true);

#ifdef _OPENMP
  omp_set_num_threads(old_omp_max_threads);
#endif
  if (old_omp) {
    setenv_portable("OMP_NUM_THREADS", old_omp, 1);
  } else {
    unsetenv_portable("OMP_NUM_THREADS");
  }
  if (old_openblas) {
    setenv_portable("OPENBLAS_NUM_THREADS", old_openblas, 1);
  } else {
    unsetenv_portable("OPENBLAS_NUM_THREADS");
  }

  INFO("ll_plain=" << ll_plain << " ll_pc=" << ll_pc << " grad_plain=" << grad_plain.t() << " grad_pc=" << grad_pc.t());
  // Order-of-magnitude only, per the comment above -- ll is dominated by
  // whichever SLQ estimator ran, not by the (tightly-converged either way)
  // CG solves.
  CHECK(std::abs(ll_plain - ll_pc) < 0.5 * (std::abs(ll_plain) + std::abs(ll_pc)) + 1.0);
  // The gradient's trace term is estimated on different vectors too (probes drawn
  // in the preconditioner's coordinates): both are compared with the exact
  // gradient, and the preconditioned estimate is the accurate one.
  const arma::vec grad_exact = std::get<1>(k_pc.logLikelihoodFun(theta, true, false));
  const double err_plain = arma::norm(grad_plain - grad_exact) / arma::norm(grad_exact);
  const double err_pc = arma::norm(grad_pc - grad_exact) / arma::norm(grad_exact);
  INFO("grad_exact=" << grad_exact.t() << " err_plain=" << err_plain << " err_pc=" << err_pc);
  CHECK(err_plain < 0.5);
  CHECK(err_pc < 0.15);
  CHECK(err_pc < err_plain);
  // no bias: the error vanishes with the number of probes
  const arma::vec grad_many
      = std::get<1>(make_fixed_theta_cg(y, X, spec(3000, 15, 35, 2, 1e-10)).logLikelihoodCGFun(theta, true));
  CHECK(arma::norm(grad_many - grad_exact) < 0.02 * arma::norm(grad_exact));
}

TEST_CASE("cg(rank): the Nystrom preconditioner is applied to the SLQ log-determinant", "[cg][kriging]") {
  // With method "cg(rank)" the SLQ Lanczos runs on the
  // whitened Rtilde = L^-1 R L^-T (L L' = P = D + U U', LinearAlgebra::
  // WoodburyFactorization::whitenL/whitenLt), and log|P| is added back
  // exactly (LinearAlgebra::woodbury_logdet). The identity
  //   log|R| = log|P| + log|P^-1 R|
  // must hold, so the preconditioned concentrated log-likelihood tracks the
  // exact one at least as closely as the unpreconditioned SLQ estimate at
  // the same Lanczos-step budget -- it is never made worse by preconditioning
  // (and on a well-approximated R it is markedly better; see
  // docs/math/CG.md).
  arma::mat X;
  arma::vec y;
  make_data(150, X, y);
  const double th = 0.2;
  const arma::vec theta{th, th};

  const double ll_exact = std::get<0>(make_fixed_theta_cg(y, X, spec(24), th).logLikelihoodFun(theta, false, false));
  const double err_plain = std::abs(
      std::get<0>(make_fixed_theta_cg(y, X, spec(24, 0, 16), th).logLikelihoodCGFun(theta, false)) - ll_exact);
  const double err_pc = std::abs(
      std::get<0>(make_fixed_theta_cg(y, X, spec(24, 80, 16), th).logLikelihoodCGFun(theta, false)) - ll_exact);

  INFO("|ll_iter - ll_exact|: unpreconditioned = " << err_plain << ", preconditioned = " << err_pc);
  CHECK(err_pc <= err_plain + 0.02 * std::abs(ll_exact) + 1.0);  // never materially worse
}

TEST_CASE("CG: the dense fast path matches the matrix-free path", "[cg][kriging][intensive]") {
  // For a separable kernel and small enough n, _logLikelihoodCG
  // materializes R (and the dR/dtheta_k blocks) once and runs every matvec
  // as a BLAS-3 R*V. LinearAlgebra::set_cg_dense_max_mb(0) forces the strictly
  // matrix-free per-pair path instead. Same probes, same theta => the two
  // must agree on both the concentrated log-likelihood and its gradient to
  // well within the SLQ/Hutchinson stochastic-estimator noise (the only
  // difference is BLAS vs pair-loop summation order).
  //
  // cg_tol is pinned at 1e-10 rather than left at the default so that the
  // comparison stays about summation order even if that default moves: an
  // under-converged solve stops at an iterate, not at a solution, and two
  // iterates sharing a residual norm need not share any digits beyond it.
  //
  // The unpreconditioned system here is ill-conditioned (cond(R) ~ 1e8 at
  // n=160, theta={0.25,0.3}): plain CG needs thousands of iterations, far
  // more than the default 2n budget, so cg_max_iter_mult is raised to 40
  // (6400 iterations). The former "roundoff plateau" failure of this test was
  // an artefact of the CG's periodic full restart (p = r every 50
  // iterations), which destroyed conjugacy; without it both paths converge
  // and agree to ~1e-8 on ll and ~1e-7 on the gradient.
  arma::mat X;
  arma::vec y;
  make_data(160, X, y);
  const arma::vec theta{0.25, 0.3};

  const int old_dense_mb = LinearAlgebra::get_cg_dense_max_mb();

  LinearAlgebra::set_cg_dense_max_mb(0);  // force matrix-free
  auto [ll_mf, g_mf] = make_fixed_theta_cg(y, X, spec(30, 0, 24, 40, 1e-10)).logLikelihoodCGFun(theta, true);

  LinearAlgebra::set_cg_dense_max_mb(4096);  // allow dense
  auto [ll_de, g_de] = make_fixed_theta_cg(y, X, spec(30, 0, 24, 40, 1e-10)).logLikelihoodCGFun(theta, true);

  LinearAlgebra::set_cg_dense_max_mb(old_dense_mb);

  INFO("ll matrix-free = " << ll_mf << ", ll dense = " << ll_de);
  CHECK(std::abs(ll_mf - ll_de) < 1e-6 * std::abs(ll_mf) + 1e-6);
  CHECK(arma::abs(g_mf - g_de).max() < 1e-5 * arma::abs(g_mf).max() + 1e-5);

  // and the preconditioned path (whitened SLQ + separate probe solve) too
  LinearAlgebra::set_cg_dense_max_mb(0);
  const double llp_mf
      = std::get<0>(make_fixed_theta_cg(y, X, spec(30, 40, 24, 50, 1e-10)).logLikelihoodCGFun(theta, false));
  LinearAlgebra::set_cg_dense_max_mb(4096);
  const double llp_de
      = std::get<0>(make_fixed_theta_cg(y, X, spec(30, 40, 24, 50, 1e-10)).logLikelihoodCGFun(theta, false));
  LinearAlgebra::set_cg_dense_max_mb(old_dense_mb);
  CHECK(std::abs(llp_mf - llp_de) < 1e-6 * std::abs(llp_mf) + 1e-6);
}

// The "light fit" flag (and everything gated behind it: predict method "cg" routing,
// blocking simulate/update/save) is set on BOTH the multistart-BFGS commit
// path and the optim="none" fixed-theta commit path -- exactly like
// m_nystrom_light (method cg has no exact-commit toggle, unlike
// m_vecchia_light, so it is unconditional either way; see
// "CG honors optim=none/BFGS identically" below for the dedicated
// cross-optim regression test). This test specifically exercises the real
// BFGS path. n and nprobe are kept deliberately tiny (each gradient
// evaluation does a CG solve over `nprobe` right-hand sides, and BFGS calls
// it many times) to keep runtime bounded.
TEST_CASE("CG fit is a permanent light fit: no exact factorization", "[cg][kriging]") {
  arma::mat X;
  arma::vec y;
  make_data(15, X, y);

  Kriging k(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS", "LL", {}, "cg(6)");
  CHECK(k.cg_nprobe() == 30);
  CHECK(k.is_cg_light());
  CHECK(k.method() == "cg(6)");

  arma::mat Xt;
  arma::vec yt;
  make_data(8, Xt, yt, 456);

  // explicit method: no implicit switch from the exact predictor
  CHECK_THROWS_AS(k.predict(Xt, true, false, false), std::runtime_error);
  auto [m_cg, s_cg, c_cg, dm_cg, ds_cg] = k.predict(Xt, true, false, false, "cg");
  CHECK(m_cg.is_finite());
  CHECK(s_cg.is_finite());
  // the fitted spec string is accepted as is
  auto [m_cg2, s_cg2, c_cg2, dm_cg2, ds_cg2] = k.predict(Xt, true, false, false, k.method());
  CHECK(arma::approx_equal(m_cg, m_cg2, "absdiff", 1e-12));

  CHECK_THROWS_AS(k.predict(Xt, true, true, false, "cg"), std::invalid_argument);  // return_cov
  CHECK_THROWS_AS(k.predict(Xt, true, false, true, "cg"), std::invalid_argument);  // return_deriv
}

TEST_CASE("CG fit: simulate / update_simulate / LOO / LMP raise, save / load round trip", "[cg][kriging]") {
  arma::mat X;
  arma::vec y;
  make_data(15, X, y);

  Kriging k = make_fixed_theta_cg(y, X, "cg(4)");
  REQUIRE(k.is_cg_light());

  CHECK_THROWS_AS(k.simulate(5, 123, X), std::runtime_error);
  CHECK_THROWS_AS(k.simulate(5, 123, X, "cg"), std::invalid_argument);
  CHECK_THROWS_AS(k.update_simulate(y.head(2), X.head_rows(2)), std::runtime_error);
  CHECK_THROWS_AS(k.leaveOneOut("cg"), std::invalid_argument);
  CHECK_THROWS_AS(k.logMargPost("cg"), std::invalid_argument);

  // the method spec is stored: probes and preconditioner landmarks are rebuilt identically
  const std::string file = "KrigingCGTest_save.json";
  k.save(file);
  Kriging kl = Kriging::load(file);
  std::remove(file.c_str());
  CHECK(kl.is_cg_light());
  CHECK(kl.method() == k.method());
  CHECK(kl.logLikelihood("cg") == Approx(k.logLikelihood("cg")).epsilon(1e-10));
  arma::mat Xt;
  arma::vec yt;
  make_data(8, Xt, yt, 456);
  auto [m1, s1, c1, d1, e1] = k.predict(Xt, true, false, false, "cg");
  auto [m2, s2, c2, d2, e2] = kl.predict(Xt, true, false, false, "cg");
  CHECK(arma::approx_equal(m1, m2, "absdiff", 1e-6));
  CHECK(arma::approx_equal(s1, s2, "absdiff", 1e-6));
}

TEST_CASE("predict method cg on an exact fit matches the exact predictor", "[cg][kriging]") {
  arma::mat X;
  arma::vec y;
  make_data(30, X, y);
  Kriging k = make_fixed_theta_cg(y, X, "exact");
  arma::mat Xt;
  arma::vec yt;
  make_data(8, Xt, yt, 456);
  auto [m_ex, s_ex, c_ex, dm_ex, ds_ex] = k.predict(Xt, true, false, false);
  auto [m_it, s_it, c_it, dm_it, ds_it] = k.predict(Xt, true, false, false, "cg");
  CHECK(arma::abs(m_it - m_ex).max() < 1e-5 * arma::stddev(y));
  CHECK(arma::abs(s_it - s_ex).max() < 1e-3 * arma::stddev(y));
}

// update() has its own incremental path (updateCG): unlike
// simulate/update_simulate/save, it does NOT require ever materializing an
// n x n matrix -- it just extends m_X/m_y/m_F, redraws the (n-sized) probes,
// and re-profiles beta/sigma2 (optionally after a warm-restart single BFGS)
// via the same matrix-free CG machinery as the original fit. Mirrors
// update_nystrom's test pattern in KrigingNystromTest.cpp.
TEST_CASE("CG update() extends the fit without a full re-fit", "[cg][kriging]") {
  // Small n on purpose -- this is the one test in this file that exercises a
  // real free BFGS fit (every other CG test uses optim="none" and a
  // fixed theta specifically to avoid this cost, see the file-level comment
  // above make_fixed_theta_cg). Catch2 SECTIONs re-run the shared
  // TEST_CASE body from scratch for each leaf section, so this free-BFGS
  // constructor call runs 3x; at n0=20 that measured ~19s natively, comfortably
  // past ctest's 1500s timeout under Valgrind's ~50-100x memcheck overhead.
  arma::mat X;
  arma::vec y;
  make_data(10, X, y);

  Kriging k(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS", "LL", {}, "cg(8)");
  REQUIRE(k.is_cg_light());
  const arma::uword n0 = k.X().n_rows;

  arma::mat Xu;
  arma::vec yu;
  make_data(3, Xu, yu, 789);

  SECTION("refit=false: re-profiles beta/sigma2 at the current theta") {
    const arma::vec theta_before = k.theta();
    k.update(yu, Xu, false);

    CHECK(k.is_cg_light());
    CHECK(k.X().n_rows == n0 + 3);
    CHECK(k.y().n_elem == n0 + 3);
    CHECK(arma::approx_equal(k.theta(), theta_before, "absdiff", 1e-12));  // theta untouched

    // predict method "cg" should still give finite, sane predictions after the update.
    arma::mat Xt;
    arma::vec yt;
    make_data(6, Xt, yt, 321);
    auto [m_pred, s_pred, m_pred_cov, m_pred_dm, m_pred_ds] = k.predict(Xt, true, false, false, "cg");
    CHECK(m_pred.n_elem == 6);
    CHECK(m_pred.is_finite());
    CHECK(s_pred.is_finite());
  }

  SECTION("refit=true: warm-restarts theta from its current value") {
    k.update(yu, Xu, true);

    CHECK(k.is_cg_light());
    CHECK(k.X().n_rows == n0 + 3);

    arma::mat Xt;
    arma::vec yt;
    make_data(6, Xt, yt, 321);
    auto [m_pred, s_pred, m_pred_cov, m_pred_dm, m_pred_ds] = k.predict(Xt, true, false, false, "cg");
    CHECK(m_pred.n_elem == 6);
    CHECK(m_pred.is_finite());
    CHECK(s_pred.is_finite());
  }

  SECTION("still blocks simulate/update_simulate after update()") {
    k.update(yu, Xu, false);
    CHECK(k.is_cg_light());
    CHECK_THROWS_AS(k.simulate(5, 123, k.X()), std::runtime_error);
    CHECK_THROWS_AS(k.update_simulate(yu, Xu), std::runtime_error);
  }
}

// The final CG solve inside updateCG is warm-started from the
// PREVIOUS commit's R^-1*[F|y] (see m_cg_RinvFY_cache), zero-padded
// for the newly appended rows -- a pure iteration-count optimization
// It must never change WHAT update() converges to: several
// updates chained in a row (each one reusing the cache the previous one
// left behind) should land on the same beta/sigma2 -- to CG tolerance -- as
// a single fresh fit on the fully combined data.
TEST_CASE("CG update() warm start does not change the converged answer", "[cg][kriging]") {
  arma::mat X0, X1, X2, X3;
  arma::vec y0, y1, y2, y3;
  make_data(15, X0, y0, 111);
  make_data(4, X1, y1, 222);
  make_data(3, X2, y2, 333);
  make_data(5, X3, y3, 444);

  Kriging k_seq = make_fixed_theta_cg(y0, X0, spec(10, 0, 20, 4, 1e-8));
  k_seq.update(y1, X1, false);  // 1st update: cache is empty -> cold start
  k_seq.update(y2, X2, false);  // 2nd update: warm-started from the 1st update's cache
  k_seq.update(y3, X3, false);  // 3rd update: warm-started from the 2nd update's cache

  const arma::mat X_all = arma::join_cols(arma::join_cols(arma::join_cols(X0, X1), X2), X3);
  const arma::vec y_all = arma::join_cols(arma::join_cols(arma::join_cols(y0, y1), y2), y3);
  Kriging k_direct = make_fixed_theta_cg(y_all, X_all, spec(10, 0, 20, 4, 1e-8));

  CHECK(k_seq.X().n_rows == k_direct.X().n_rows);
  CHECK(arma::approx_equal(k_seq.beta(), k_direct.beta(), "absdiff", 1e-4));
  CHECK(std::abs(k_seq.sigma2() - k_direct.sigma2()) < 1e-4 * k_direct.sigma2());

  // predict method "cg" from the warm-started sequential model should also
  // agree with the directly-fitted one at a handful of query points.
  arma::mat Xt;
  arma::vec yt;
  make_data(5, Xt, yt, 555);
  auto [m_seq, s_seq, m_seq_cov, m_seq_dm, m_seq_ds] = k_seq.predict(Xt, true, false, false, "cg");
  auto [m_direct, s_direct, m_direct_cov, m_direct_dm, m_direct_ds] = k_direct.predict(Xt, true, false, false, "cg");
  CHECK(arma::approx_equal(m_seq, m_direct, "absdiff", 1e-3));
}

TEST_CASE("CG at a fixed theta: predict method cg is broadly consistent with the exact MLE", "[cg][kriging]") {
  // Fixed theta, optim="none" (which now also sets the light flag -- see the
  // cross-optim regression test below -- so k.predict() would work here too;
  // predict method "cg" is called directly anyway to isolate the CG-based
  // beta/sigma2 estimation + predict method "cg"'s own accuracy, already covered
  // in isolation by KrigingPredictCGTest, from Optim.cpp's free-fit
  // convergence behaviour, which on this deterministic test function is
  // prone to the well-documented GP-MLE degeneracy (see docs/math/Nystrom.md's
  // limitations section).
  // grad_out is null on this path (theta fixed => no optimizer gradient
  // calls), so this stays cheap even at n=80.
  arma::mat X;
  arma::vec y;
  make_data(80, X, y);

  Kriging k = make_fixed_theta_cg(y, X, spec(80));
  Kriging k_exact = make_fixed_theta_cg(y, X, "exact");

  arma::mat Xt;
  arma::vec yt;
  make_data(20, Xt, yt, 789);

  auto [m_it, s_it, m_it_cov, m_it_dm, m_it_ds] = k.predict(Xt, true, false, false, "cg");
  auto [m_ex, s_ex, c2, d3, d4] = k_exact.predict(Xt, true, false, false);

  INFO("max |mean diff| = " << arma::abs(m_it - m_ex).max());
  INFO("max |stdev diff| = " << arma::abs(s_it - s_ex).max());
  CHECK(arma::abs(m_it - m_ex).max() < 0.02 * arma::stddev(y));
  CHECK(arma::abs(s_it - s_ex).max() < 0.02 * arma::stddev(y));
}

// Regression test for a real bug: optim="none" used to silently fall through
// to a plain exact factorization for method cg, ignoring the objective
// requested at construction (fixed alongside the identical LLVecchia bug --
// see "LLVecchia honors optim=none identically to LLNystrom/CG" in
// KrigingVecchiaTest.cpp). The contract under test: whatever objective is
// given at fit time is what predict()/etc actually use afterwards, for EVERY
// supported value of optim, not just the free-fit "BFGS" path exercised by
// the "permanent light fit" test above.
TEST_CASE("CG honors optim=none identically to optim=BFGS", "[cg][kriging]") {
  arma::mat X;
  arma::vec y;
  make_data(15, X, y);
  arma::mat Xt;
  arma::vec yt;
  make_data(8, Xt, yt, 456);

  const std::string optim = GENERATE(as<std::string>{}, "none", "BFGS(1)");
  CAPTURE(optim);

  Kriging::Parameters params;
  params.theta = arma::mat(1, X.n_cols, arma::fill::value(0.3));
  params.is_theta_estim = (optim != "none");  // optim="none" requires a fixed theta

  Kriging k(y, X, "matern5_2", Trend::RegressionModel::Constant, false, optim, "LL", params, "cg(6)");
  CHECK(k.is_cg_light());

  // no exact factorization, however the fit was reached
  CHECK_THROWS_AS(k.predict(Xt, true, false, false), std::runtime_error);
  auto [m_cg, s_cg, m_cg_cov, m_cg_dm, m_cg_ds] = k.predict(Xt, true, false, false, "cg");
  CHECK(m_cg.is_finite());
  CHECK(s_cg.is_finite());
  CHECK_THROWS_AS(k.simulate(3, 123, Xt.rows(0, 2), false), std::runtime_error);
}

TEST_CASE("Gpu settings: CPU-only build reports no backend, settings validated", "[cg][gpu]") {
  // the default build compiles no GPU backend (ENABLE_*_CG=OFF)
  if (Gpu::compiled_backends().empty()) {
    CHECK_FALSE(Gpu::available());
    CHECK(Gpu::active_backend() == "none");
    Gpu::set_enabled(true);  // no device: stays on the CPU path, no failure
    CHECK(Gpu::active_backend() == "none");
  }
  const bool enabled = Gpu::get_enabled();
  Gpu::set_enabled(false);
  CHECK_FALSE(Gpu::get_enabled());
  CHECK(Gpu::active_backend() == "none");
  Gpu::set_enabled(enabled);

  const int mb = Gpu::get_dense_max_mb();
  Gpu::set_dense_max_mb(0);
  CHECK(Gpu::get_dense_max_mb() == 0);
  CHECK_THROWS_AS(Gpu::set_dense_max_mb(-1), std::invalid_argument);
  Gpu::set_dense_max_mb(mb);

  const bool mp = Gpu::get_mixed_precision();
  Gpu::set_mixed_precision(!mp);
  CHECK(Gpu::get_mixed_precision() == !mp);
  Gpu::set_mixed_precision(mp);

  const int host_mb = LinearAlgebra::get_cg_dense_max_mb();
  CHECK_THROWS_AS(LinearAlgebra::set_cg_dense_max_mb(-1), std::invalid_argument);
  CHECK(LinearAlgebra::get_cg_dense_max_mb() == host_mb);
}

TEST_CASE("CG: the default gradient follows the exact one on ill-conditioned covariances", "[cg][kriging]") {
  // cond(R) from 1e9 to 1/eps: an estimate on z' R^-1 dR z is off by orders of
  // magnitude there (variance growing with cond(R), CG not converging)
  LinearAlgebra::set_cg_warning(false);
  auto worst = [](arma::uword n, arma::uword d, const std::vector<double>& ranges, const std::string& method) {
    arma::arma_rng::set_seed(1);
    const arma::mat X(n, d, arma::fill::randu);
    const arma::vec w = arma::linspace(6, 1, d);
    arma::vec y = 2 * X.col(0) % X.col(1);
    for (arma::uword k = 0; k < d; ++k)
      y += arma::sin(w(k) * X.col(k) + static_cast<double>(k));
    double e = 0;
    for (double t : ranges) {
      const arma::vec theta(d, arma::fill::value(t));
      Kriging::Parameters p;
      p.theta = theta.t();
      p.is_theta_estim = false;
      Kriging k(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "none", "LL", p, method);
      const arma::vec exact = std::get<1>(k.logLikelihoodFun(theta, true, false));
      const arma::vec g = std::get<1>(k.logLikelihoodCGFun(theta, true));
      const double err = arma::norm(g - exact) / arma::norm(exact);
      UNSCOPED_INFO("n=" << n << " d=" << d << " theta=" << t << " relative error " << err);
      e = std::max(e, err);
    }
    return e;
  };
  CHECK(worst(200, 2, {0.2, 0.5, 1.0, 2.0, 5.0, 9.9}, "cg") < 0.15);
  CHECK(worst(500, 5, {9.9}, "cg") < 0.15);
  // CG at the round-off floor: a residual replacement that kept the search
  // direction made it diverge (relative error 1e10 here)
  CHECK(worst(400, 2, {2.0}, "cg(100)") < 0.15);
  LinearAlgebra::set_cg_warning(true);
}

TEST_CASE("CG: the objective has the jitter of the exact one", "[cg][kriging]") {
  arma::mat X;
  arma::vec y;
  make_data(60, X, y);
  const double former = LinearAlgebra::get_chol_jitter();
  Kriging::Parameters p;
  p.theta = arma::mat(1, X.n_cols, arma::fill::value(0.5));
  p.is_theta_estim = false;
  const double floor = LinearAlgebra::get_num_nugget();
  // -1: that of the kernel, 1e-9 for gauss; 0: CG keeps num_nugget
  for (const double jitter : {-1.0, 0.0, 1e-6}) {
    LinearAlgebra::set_chol_jitter(jitter);
    const double expected = jitter < 0 ? 1e-9 : std::max(jitter, floor);
    Kriging k(y, X, "gauss", Trend::RegressionModel::Constant, false, "none", "LL", p, "cg");
    // the exact log-likelihood with the same diagonal
    LinearAlgebra::set_chol_jitter(expected);
    Kriging k_exact(y, X, "gauss", Trend::RegressionModel::Constant, false, "none", "LL", p, "exact");
    LinearAlgebra::set_chol_jitter(former);
    INFO("jitter " << jitter);
    CHECK(k.chol_jitter() == expected);
    CHECK(k.model_chol_jitter() == floor);
    CHECK(k.logLikelihood("cg") == Approx(k_exact.logLikelihood()).epsilon(0.01));
  }
}

TEST_CASE("CG: an updated model has the same log-likelihood once saved and loaded", "[cg][kriging][update]") {
  arma::mat X;
  arma::vec y;
  make_data(90, X, y);
  Kriging::Parameters p;
  p.theta = arma::mat(1, X.n_cols, arma::fill::value(0.4));
  p.is_theta_estim = false;
  for (const std::string method : {"cg", "cg(20)", "cg(0)"}) {
    INFO(method);
    Kriging k(
        y.head(60), X.head_rows(60), "matern3_2", Trend::RegressionModel::Constant, false, "none", "LL", p, method);
    k.update(y.tail(30), X.tail_rows(30), false);
    const double ll = k.logLikelihood("cg");
    const std::string file = "cg_update_reload.json";
    k.save(file);
    Kriging loaded = Kriging::load(file);
    std::remove(file.c_str());
    CHECK(loaded.logLikelihood("cg") == Approx(ll).epsilon(1e-10));
    // and that of a fit on all the data
    Kriging all(y, X, "matern3_2", Trend::RegressionModel::Constant, false, "none", "LL", p, method);
    CHECK(all.logLikelihood("cg") == Approx(ll).epsilon(1e-10));
  }
}

TEST_CASE("CG: one warning per fit, and a multistart bounded by the memory budget", "[cg][kriging]") {
  arma::mat X;
  arma::vec y;
  // smooth response: ill-conditioned R
  auto data = [&](arma::uword n) {
    make_data(n, X, y);
    y = arma::sin(5 * X.col(0)) + arma::square(X.col(1));
  };
  data(60);
  // a few iterations are enough, and keep the test short under valgrind
  const int max_iteration = Optim::get_max_iteration();
  const int max_restart = Optim::get_max_restart();
  Optim::set_max_iteration(2);
  Optim::set_max_restart(0);
  const int budget = LinearAlgebra::get_cg_dense_max_mb();
  const int pool = Parallel::get_thread_pool_size();
  std::ostringstream out;
  auto fit = [&](const std::string& method) {
    std::streambuf* former = std::cout.rdbuf(out.rdbuf());
    Kriging k(y, X, "gauss", Trend::RegressionModel::Constant, false, "BFGS2", "LL", {}, method);
    std::cout.rdbuf(former);
    return k.theta();
  };
  // without preconditioner these solves do not converge
  fit("cg(0)");
  const std::string text = out.str();
  std::size_t warnings = 0;
  for (std::size_t at = text.find("[WARNING]"); at != std::string::npos; at = text.find("[WARNING]", at + 1))
    ++warnings;
  INFO(text);
  CHECK(warnings == 1);

  data(150);
  Parallel::set_thread_pool_size(2);
  const arma::vec theta = fit("cg");
  LinearAlgebra::set_cg_dense_max_mb(1);  // a start needs 0.51 MiB: one worker for both
  const arma::vec theta_budget = fit("cg");
  LinearAlgebra::set_cg_dense_max_mb(budget);
  Parallel::set_thread_pool_size(pool);
  Optim::set_max_iteration(max_iteration);
  Optim::set_max_restart(max_restart);
  // the number of BLAS threads changes with that of the workers: round-off of
  // 1e-15 on y already moves theta by up to 3e-5 on such a case
  CHECK(arma::approx_equal(theta, theta_budget, "reldiff", 1e-2));
}

TEST_CASE("CG: a start does not depend on the one run before by the same worker", "[cg][kriging]") {
#ifdef __APPLE__
  // the results of multithreaded Accelerate may change from one call to the next
  const char* veclib = std::getenv("VECLIB_MAXIMUM_THREADS");
  if (veclib == nullptr || std::string(veclib) != "1") {
    WARN("needs VECLIB_MAXIMUM_THREADS=1: not checked");
    return;
  }
#endif
  arma::mat X;
  arma::vec y;
  make_data(60, X, y);
  y = arma::sin(5 * X.col(0)) + arma::square(X.col(1));
  const int max_iteration = Optim::get_max_iteration();
  const int max_restart = Optim::get_max_restart();
  const int pool = Parallel::get_thread_pool_size();
  Optim::set_max_iteration(3);
  Optim::set_max_restart(0);
  Parallel::set_thread_pool_size(1);
  LinearAlgebra::set_cg_warning(false);
  auto fit = [&](const arma::mat& starts, const std::string& method) {
    Kriging::Parameters p;
    p.theta = starts;
    p.is_theta_estim = true;
    const std::string optim = "BFGS" + std::to_string(starts.n_rows);
    return arma::vec(Kriging(y, X, "gauss", Trend::RegressionModel::Constant, false, optim, "LL", p, method).theta());
  };
  const arma::mat poor{{0.05, 0.05}}, good{{0.3, 0.5}};
  // not "cg(0)": its solves do not converge here, the objective may be NaN (seen under valgrind)
  for (const std::string method : {"cg", "cg(10)"}) {
    INFO(method);
    const arma::vec alone = fit(good, method);
    // Bit for bit: the effect has the size of that of round-off. Only with a BLAS
    // that gives the same bits at each call
    if (!arma::all(alone == fit(good, method))) {
      WARN("BLAS results change from one call to the next: not checked");
      continue;
    }
    const arma::vec second = fit(arma::join_cols(poor, good), method);
    CHECK(arma::all(second == alone));
  }
  LinearAlgebra::set_cg_warning(true);
  Optim::set_max_iteration(max_iteration);
  Optim::set_max_restart(max_restart);
  Parallel::set_thread_pool_size(pool);
}

TEST_CASE("fit raises when the objective is not finite, instead of leaving theta empty", "[cg][kriging]") {
  arma::mat X;
  arma::vec y;
  make_data(30, X, y);
  y *= 1e160;  // y'y overflows
  for (const std::string method : {"exact", "cg"}) {
    INFO(method);
    CHECK_THROWS(Kriging(
        y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS", "LL", Kriging::Parameters{}, method));
  }
}
