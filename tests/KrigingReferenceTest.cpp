// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "consistency_utils.hpp"
#include "libKriging/NestedKriging.hpp"
#include "libKriging/WarpKriging.hpp"
#include "consistency_known_defects.hpp"
#include "references/consistency/values.hpp"
// clang-format on

/**
 * @file KrigingReferenceTest.cpp
 * @brief The dense formulas of consistency_utils.hpp, on which KrigingConsistencyTest relies, and the library, against
 * DiceKriging and RobustGaSP (frozen values: references/consistency/generate.R, versions in values.hpp).
 */

using namespace consistency;

namespace {

// "reference": dense formulas against the other package (same formulas, hence rounding). "library": its jitter included
constexpr double tol_reference = 1e-8;
constexpr double tol_library = 1e-6;
constexpr double tol_mode = 1e-4;  // criterion at two optima found by different optimizers

double relative(const arma::vec& a, const arma::vec& b) {
  return max_abs(a - b) / (1 + max_abs(b));
}

/// Covariance parameters all given, constant trend
dense::Gp given_gp(const Case& c, const Data& D) {
  dense::Gp g;
  g.X = D.X;
  g.y = D.y;
  g.cov = c.cov;
  g.theta = given_theta();
  g.sigma2 = given_sigma2;
  g.d = c.hetero() ? D.noise : arma::vec(D.y.n_elem, arma::fill::value(c.nugget() ? given_nugget : 0.0));
  g.compute();
  return g;
}

struct DiceFixed {
  const char* cov;
  Noise noise;
  const arma::vec &mean, &sd, *loo_mean, *loo_sd, &ll_grad;
};

double normal_cdf(double x) {
  return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

}  // namespace

TEST_CASE("Reference: DiceKriging, kriging, leave-one-out and likelihood at given parameters", "[consistency]") {
  Report report("6. DiceKriging at given parameters");
  const Data D(n_fit);
  const arma::mat X_new = D.X_new.head_rows(2);
  using namespace reference;
  const std::vector<DiceFixed> all = {
      {"matern3_2",
       Noise::None,
       dice_matern3_2_none_mean,
       dice_matern3_2_none_sd,
       &dice_matern3_2_none_loo_mean,
       &dice_matern3_2_none_loo_sd,
       dice_matern3_2_none_ll_grad},
      {"matern3_2",
       Noise::Nugget,
       dice_matern3_2_nugget_mean,
       dice_matern3_2_nugget_sd,
       &dice_matern3_2_nugget_loo_mean,
       &dice_matern3_2_nugget_loo_sd,
       dice_matern3_2_nugget_ll_grad},
      {"matern3_2",
       Noise::Heterogeneous,
       dice_matern3_2_noise_mean,
       dice_matern3_2_noise_sd,
       nullptr,
       nullptr,
       dice_matern3_2_noise_ll_grad},
      {"matern5_2",
       Noise::None,
       dice_matern5_2_none_mean,
       dice_matern5_2_none_sd,
       &dice_matern5_2_none_loo_mean,
       &dice_matern5_2_none_loo_sd,
       dice_matern5_2_none_ll_grad},
      {"matern5_2",
       Noise::Nugget,
       dice_matern5_2_nugget_mean,
       dice_matern5_2_nugget_sd,
       &dice_matern5_2_nugget_loo_mean,
       &dice_matern5_2_nugget_loo_sd,
       dice_matern5_2_nugget_ll_grad},
      {"matern5_2",
       Noise::Heterogeneous,
       dice_matern5_2_noise_mean,
       dice_matern5_2_noise_sd,
       nullptr,
       nullptr,
       dice_matern5_2_noise_ll_grad},
  };
  for (const DiceFixed& r : all) {
    Case c;
    c.cov = r.cov;
    c.noise = r.noise;
    c.sigma2_estim = c.nugget_estim = false;
    report.next_case();
    const dense::Gp g = given_gp(c, D);
    const auto p = g.predict(X_new, given_nugget, c.nugget(), /*beta_known=*/false);
    report.check(c, "dense: mean", relative(p.mean, r.mean), tol_reference);
    report.check(c, "dense: stdev", relative(arma::sqrt(p.cov.diag()), r.sd), tol_reference);
    Kriging k = build(c);
    const auto q = predict(k, c, X_new);
    report.check(c, "library: mean", relative(q.first, r.mean), tol_library);
    report.check(c, "library: stdev", relative(q.second, r.sd), tol_library);
    if (r.loo_mean != nullptr) {
      const arma::mat loo = g.leave_one_out();
      report.check(c, "dense: LOO mean", relative(loo.col(0), *r.loo_mean), tol_reference);
      report.check(c, "dense: LOO stdev", relative(arma::sqrt(loo.col(1)), *r.loo_sd), tol_reference);
      const auto l = k.leaveOneOutVec(given_theta(), "exact");
      report.check(c, "library: LOO mean", relative(std::get<0>(l), *r.loo_mean), tol_library);
      report.check(c, "LOO stdev", relative(std::get<1>(l), *r.loo_sd), tol_library);
    }

    // log-likelihood with sigma2 (and nugget) estimated: theta, then alpha / sigma2
    Case e = c;
    e.sigma2_estim = e.nugget_estim = true;
    arma::vec gamma = {0.45, 2.0};
    if (c.noise != Noise::None)
      gamma = arma::join_cols(gamma, arma::vec{c.nugget() ? 0.8 : 4.0});
    const double ll = model_at(e, D, "LL", gamma.head(2), c.noise == Noise::None ? 1.0 : gamma(2), false).log_density();
    report.check(e, "dense: LL", std::abs(ll - r.ll_grad(0)), tol_reference);
    e.optim = "BFGS";  // not the defects of optim "none" and a heterogeneous noise
    const auto fg = build(e).logLikelihoodFun(gamma, true, false);
    report.check(e, "library: LL", std::abs(std::get<0>(fg) - r.ll_grad(0)), tol_library);
    report.check(
        e, "library: LL gradient", relative(std::get<1>(fg), r.ll_grad.tail(r.ll_grad.n_elem - 1)), tol_library);
  }
}

TEST_CASE("Reference: DiceKriging, maximum likelihood", "[consistency]") {
  Report report("7. DiceKriging, maximum of the likelihood (best of 20 starts)");
  const Data D(n_fit);
  for (const Noise noise : {Noise::None, Noise::Nugget, Noise::Heterogeneous}) {
    Case c;
    c.noise = noise;
    c.optim = "BFGS8";
    report.next_case();
    Kriging k = build(c);
    const double ll = criterion(c, D, "LL", k.theta(), c.hetero() ? k.sigma2() : k.alpha());
    const double expected = noise == Noise::None     ? reference::dice_mle_none_loglik(0)
                            : noise == Noise::Nugget ? reference::dice_mle_nugget_loglik(0)
                                                     : reference::dice_mle_noise_loglik(0);
    report.check(c, "LL", std::abs(ll - expected), tol_mode);
  }
}

TEST_CASE("Reference: RobustGaSP, marginal posterior and Student prediction", "[consistency]") {
  Report report("8. RobustGaSP");
  const Data D(n_fit);
  const arma::mat X_new = D.X_new.head_rows(2);
  const double nu = n_fit - 1.0;
  Case c;
  c.objective = "LMP";
  const arma::mat thetas = {{0.5, 3.0}, {0.45, 2.0}, {0.3, 4.0}};

  // criterion, up to a constant
  for (const Noise noise : {Noise::None, Noise::Nugget}) {
    c.noise = noise;
    report.next_case();
    Kriging k = build(c);
    const arma::vec alphas = {given_sigma2 / (given_sigma2 + given_nugget), 0.8, 0.95};
    arma::vec direct(3), library(3);
    for (arma::uword i = 0; i < 3; i++) {
      arma::vec gamma = thetas.row(i).t();
      const dense::Gp g = model_at(c, D, "LMP", gamma, c.nugget() ? alphas(i) : 1.0, false);
      direct(i) = g.log_restricted_density() + log_prior(g, c.nugget() ? g.d(0) / g.sigma2 : 0.0);
      if (c.nugget())
        gamma = arma::join_cols(gamma, arma::vec{alphas(i)});
      library(i) = std::get<0>(k.logMargPostFun(gamma, false, false));
    }
    const arma::vec expected = c.nugget() ? reference::rgasp_nugget_lmp : reference::rgasp_none_lmp;
    report.check(c, "dense: LMP", relative(direct - direct(0), expected - expected(0)), tol_reference);
    report.check(c, "library: LMP", relative(library - library(0), expected - expected(0)), tol_library);
  }

  // prediction at the given theta and nugget / sigma2 ratio, sigma2 integrated out
  for (const Noise noise : {Noise::None, Noise::Nugget}) {
    c.noise = noise;
    report.next_case();
    using namespace reference;
    const arma::vec& mean = c.nugget() ? rgasp_nugget_mean : rgasp_none_mean;
    const arma::vec& sd = c.nugget() ? rgasp_nugget_sd : rgasp_none_sd;
    const arma::vec& upper95 = c.nugget() ? rgasp_nugget_upper95 : rgasp_none_upper95;
    const double sigma2_hat = (c.nugget() ? rgasp_nugget_sigma2 : rgasp_none_sigma2)(0);
    const double alpha = c.nugget() ? given_sigma2 / (given_sigma2 + given_nugget) : 1.0;
    const dense::Gp g = model_at(c, D, "LMP", given_theta(), alpha, false);
    report.check(c, "dense: sigma2", std::abs(g.sigma2 / sigma2_hat - 1), tol_reference);

    // law of y_new given y, by quadrature over sigma2 = r sigma2_hat (prior 1 / sigma2: flat in log r). The restricted
    // density of y at r is proportional to r^(-nu / 2) exp(-quad / (2 r))
    const auto p0 = g.predict(X_new, g.d(0), c.nugget(), /*beta_known=*/false);
    double total = 0;
    arma::vec variance(2, arma::fill::zeros), cdf(2, arma::fill::zeros);
    for (int i = 0; i <= 800; i++) {
      const double r = std::exp(-3.0 + 7.0 * i / 800);
      const double w = std::exp(-0.5 * (nu * std::log(r) + g.quad * (1 / r - 1)));
      total += w;
      for (arma::uword j = 0; j < 2; j++) {
        const double v = r * p0.cov(j, j);
        variance(j) += w * v;
        cdf(j) += w * normal_cdf((upper95(j) - p0.mean(j)) / std::sqrt(v));
      }
    }
    variance /= total;
    cdf /= total;
    report.check(c, "quadrature: P(y < upper95) - 0.975", max_abs(cdf - 0.975), tol_library);
    report.check(c, "quadrature: stdev", relative(arma::sqrt(variance), sd), tol_library);

    if (!c.nugget()) {  // an optimizer that keeps theta: the ratio of a nugget model cannot be given
      Case f = c;
      f.optim = "BFGS";
      f.theta_estim = false;
      Kriging k = build(f);
      const auto p = predict(k, f, X_new);
      report.check(c, "library: sigma2", std::abs(k.sigma2() / sigma2_hat - 1), tol_library);
      report.check(c, "library: mean", relative(p.first, mean), tol_library);
      report.check(c, "library: stdev", relative(p.second, sd), tol_library);
    }
  }

  // posterior mode: at least as high for the library
  for (const Noise noise : {Noise::None, Noise::Nugget}) {
    c.noise = noise;
    Case f = c;
    f.optim = "BFGS8";
    report.next_case();
    Kriging k = build(f);
    const arma::vec& mode = c.nugget() ? reference::rgasp_mode_nugget : reference::rgasp_mode_none;
    const double fitted = criterion(f, D, "LMP", k.theta(), k.alpha());
    const double other = criterion(f, D, "LMP", mode.head(2), c.nugget() ? 1 / (1 + mode(2)) : 1.0);
    INFO("theta " << k.theta().t() << "RobustGaSP " << mode.t());
    report.check(f, "LMP at the mode of RobustGaSP - at the fit", std::max(0.0, other - fitted), tol_mode);
  }
}

TEST_CASE("Reference: simulations follow the dense conditional law", "[consistency]") {
  // mean and covariance of 1e5 draws, in units of their standard error
  Report report("9. Law of the simulations (gaps in standard errors, 1e5 draws)");
  const Data D(n_fit);
  const int nsim = 100000;
  for (const Noise noise : {Noise::None, Noise::Nugget, Noise::Heterogeneous})
    for (const char* method : {"exact", "vecchia", "nystrom"}) {
      Case c;
      c.noise = noise;
      c.method = method;
      c.sigma2_estim = c.nugget_estim = false;
      report.next_case();
      Kriging k = build(c);
      const arma::mat X_new = D.X_new.head_rows(2);
      const arma::mat draws = k.simulate(nsim, 42, X_new, c.method);
      const auto law = given_gp(c, D).predict(X_new, given_nugget, c.nugget(), c.method != "exact");
      const arma::vec v = law.cov.diag();
      const arma::vec mean = arma::mean(draws, 1);
      const arma::mat cov = arma::cov(draws.t());
      const arma::mat se = arma::sqrt((arma::square(law.cov) + v * v.t()) / nsim);
      report.check(c, "mean", max_abs((mean - law.mean) / arma::sqrt(v / nsim)), 5);
      report.check(c, "covariance", max_abs((cov - law.cov) / se), 5);
    }
}

TEST_CASE("Reference: WarpKriging without warping, NestedKriging with one group", "[consistency]") {
  // The dense formulas at the returned parameters, without noise. Their other options are not covered here
  Report report("10. WarpKriging (none), NestedKriging (1 group) at their returned parameters");
  const Data D(n_fit), all(n_fit + n_update);
  const arma::mat& X_new = D.X_new;
  Case c;
  c.cov = "matern3_2";  // no fixed jitter
  c.optim = "BFGS";
  for (const bool normalize : {false, true})
    for (const Path path : {Path::Fit, Path::UpdateNoRefit, Path::UpdateRefit}) {
      c.normalize = normalize;
      c.path = path;
      report.next_case();
      libKriging::WarpKriging w(D.y, D.X, {"none", "none"}, c.cov, c.reg, normalize);
      if (path != Path::Fit)
        w.update(all.y.tail(n_update), all.X.tail_rows(n_update), path == Path::UpdateRefit);
      // theta in the space of the normalized inputs
      const dense::Gp g = model_at(c, data_of(c), "LL", w.theta() % w.scaleX().t(), 1.0);
      const auto expected = g.predict(X_new, 0, false, /*beta_known=*/false);
      const auto p = w.predict(X_new, true, true, false);
      const double sd = std::sqrt(g.sigma2);
      report.check(c, "warp: sigma2", std::abs(w.sigma2() * w.scaleY() * w.scaleY() / g.sigma2 - 1), tol_library);
      report.check(c, "warp: mean", max_abs(std::get<0>(p) - expected.mean) / sd, tol_library);
      report.check(c, "warp: covariance", max_abs(std::get<2>(p) - expected.cov) / g.sigma2, tol_library);
      // of the normalized y, unlike Kriging
      const double ll = w.logLikelihood() - g.n() * std::log(w.scaleY());
      report.check(c, "warp: logLikelihood", std::abs(ll - g.log_density()), tol_library);
    }
  c.normalize = false;
  c.path = Path::Fit;
  NestedKriging k(D.y, D.X, c.cov, 1);
  dense::Gp g = model_at(c, D, "LL", k.theta(), 1.0);
  const auto expected = g.predict(X_new, 0, false, /*beta_known=*/true);
  const auto p = k.predict(X_new, true);
  report.check(c, "nested: sigma2", std::abs(k.sigma2() / g.sigma2 - 1), tol_library);
  report.check(c, "nested: mean", max_abs(std::get<0>(p) - expected.mean) / std::sqrt(g.sigma2), tol_library);
  report.check(
      c, "nested: variance", max_abs(arma::square(std::get<1>(p)) - expected.cov.diag()) / g.sigma2, tol_library);
}
