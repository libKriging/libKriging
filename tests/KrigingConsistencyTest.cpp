// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/LinearAlgebra.hpp"
#include "consistency_utils.hpp"
#include "consistency_known_defects.hpp"
#include <cstdio>
#include <stdexcept>
// clang-format on

/**
 * @file KrigingConsistencyTest.cpp
 * @brief Same model whatever the path that built it: noise x fixed / estimated variances x objective x method x optim x
 * normalize x update, compared with a model rebuilt from the returned parameters and with dense formulas.
 *
 * tests/README.md, "Consistency tests". LK_CONSISTENCY=full runs every combination (consistency.yml), the default is a
 * subset short enough for valgrind.
 */

using namespace consistency;

namespace {

// Tolerances: the largest gaps measured (OpenBLAS 0.3.26 and oneMKL 2024.2) are given next to each of them
constexpr double tol_value = 1e-6;     // 7e-8, noise-free with theta = 7 times the range of X; else 2e-11
constexpr double tol_gradient = 1e-5;  // 2e-7, error of the finite differences
constexpr double tol_optimum = 1e-4;   // 6e-11, criterion at the fitted parameters against a direct search

/// The approximate methods add num_nugget (1e-10) to the diagonal blocks that they factorize, which moves a noise-free
/// log-likelihood by up to 1e-2 (theta = 7 times the range of X). Made negligible here, where they use every point and
/// are compared with the exact formulas; the jitter of docs/dev/CholJitter.md keeps its default and is part of them.
const bool small_num_nugget = []() {
  LinearAlgebra::set_num_nugget(1e-14);
  return true;
}();

/// Every supported case of the matrix; `keep` selects the subset
template <class F>
void for_each_case(const F& f) {
  for (const Noise noise : {Noise::None, Noise::Nugget, Noise::Heterogeneous})
    for (const bool sigma2_estim : {true, false})
      for (const bool nugget_estim : {true, false})
        for (const char* objective : {"LL", "LOO", "LMP"})
          for (const char* method : {"exact", "vecchia", "nystrom"})
            for (const char* optim : {"none", "BFGS"})
              for (const bool theta_estim : {true, false})
                for (const bool normalize : {false, true})
                  for (const Path path : {Path::Fit, Path::UpdateNoRefit, Path::UpdateRefit})
                    for (const bool start_given : {true, false}) {
                      Case c;
                      c.noise = noise;
                      c.sigma2_estim = sigma2_estim;
                      c.nugget_estim = nugget_estim;
                      c.objective = objective;
                      c.method = method;
                      c.optim = optim;
                      c.theta_estim = theta_estim;
                      c.normalize = normalize;
                      c.path = path;
                      c.start_given = start_given;
                      if (noise != Noise::Nugget && !nugget_estim)
                        continue;  // no nugget
                      if (!c.supported())
                        continue;  // checked below to raise
                      if (c.optim == std::string("none") && !theta_estim)
                        continue;  // optim "none" keeps theta: same case
                      if (!start_given && !c.any_variance_estimated())
                        continue;
                      f(c);
                    }
}

/// 1 case out of 11 (coprime with every dimension of the matrix) outside consistency.yml
bool in_subset(std::size_t i) {
  return full() || i % 11 == 0;
}

double relative(const arma::vec& a, const arma::vec& b) {
  return max_abs(a / b - 1);
}

struct State {
  arma::vec mean, variance;
  arma::mat simulations;
  double log_likelihood;
  arma::vec parameters;
};

State state_of(Kriging& k, const Case& c, const arma::mat& X_new) {
  State s;
  const auto p = predict(k, c, X_new);
  s.mean = p.first;
  s.variance = arma::square(p.second);
  s.simulations = k.simulate(5, 123, X_new.head_rows(2), c.method);
  s.log_likelihood = k.logLikelihood(c.method);
  s.parameters = arma::join_cols(k.theta(), k.beta(), arma::vec{k.sigma2(), k.nugget()});
  return s;
}

double gap(const State& a, const State& b, double scale) {
  return std::max({max_abs(a.mean - b.mean) / std::sqrt(scale),
                   max_abs(a.variance - b.variance) / scale,
                   max_abs(a.simulations - b.simulations) / std::sqrt(scale),
                   max_abs(a.parameters - b.parameters) / (1 + max_abs(b.parameters)),
                   std::abs(a.log_likelihood - b.log_likelihood)});
}

/// (n-p)/(n-p-2), docs/math/LMP.md: variance of the Student law when sigma2 is integrated out, in predict only
double student_factor(const Case& c, double nu) {
  return c.objective == "LMP" && c.sigma2_profiled() ? nu / (nu - 2) : 1.0;
}

void check_model(Report& report, const Case& c) {
  report.next_case();
  const Data D = data_of(c);
  const double n = D.y.n_elem;
  std::optional<Kriging> before;
  Kriging k = build(c, &before);
  const arma::vec theta = k.theta();
  const double sigma2 = k.sigma2(), nugget = k.nugget(), alpha = k.alpha();
  const double extra = c.hetero() ? sigma2 : alpha;

  // -- returned variances against each other, the given values and alpha
  double gap_variances = 0;
  auto same = [&](double value, double expected) {
    gap_variances = std::max(gap_variances, std::isfinite(value) ? std::abs(value / expected - 1) : arma::datum::inf);
  };
  if (c.nugget())
    same(alpha, sigma2 / (sigma2 + nugget));
  if (!c.sigma2_estim)
    same(sigma2, given_sigma2);
  if (c.nugget() && !c.nugget_estim)
    same(nugget, c.nugget_value);
  if (!c.optimized() || !c.theta_estim)
    same(theta(0), before->theta()(0));
  if (!c.optimized() && c.path != Path::Fit && c.nugget())
    same(alpha, before->alpha());  // kept by update(refit=false), docs/math/Update.md
  if (c.path == Path::Fit && c.optim == "none") {
    same(theta(0), given_theta()(0));
    same(theta(1), given_theta()(1));
    if (c.nugget() && c.start_given && c.nugget_estim == c.sigma2_estim)
      same(alpha, given_sigma2 / (given_sigma2 + c.nugget_value));
  }
  report.check(c, "variances", gap_variances, tol_value);

  // -- concentrated sigma2: S2 / n, or S2 / (n - p) for a LMP fit (docs/math/LMP.md: with the factor of predict, the
  // variance of the Student law), refit or not by update; S2 / n for any objective with optim "none". With a fixed
  // nugget or a heterogeneous noise an estimated sigma2 has no closed form: "Optimum" below
  if (c.sigma2_profiled()) {
    const std::string divisor = (c.objective == "LMP" && c.optim != "none") ? "LMP" : "LL";
    const dense::Gp at = model_at(c, D, divisor, theta, extra, /*criterion=*/false);
    report.check(c, "sigma2 = S2/dof", std::abs(sigma2 / at.sigma2 - 1), tol_value);
  }

  // -- the model of the returned parameters, in dense algebra
  dense::Gp g = model_at(c, D, "LL", theta, extra);
  const double ll_concentrated = g.log_density();
  g.sigma2 = sigma2;
  g.d = c.hetero() ? D.noise : diagonal(c, D.y.n_elem, sigma2, nugget, /*criterion=*/true);
  g.compute();
  const double ll_returned = g.log_density();
  if (!c.hetero()) {
    g.d = diagonal(c, D.y.n_elem, sigma2, nugget, /*criterion=*/false);
    g.compute();
  }
  const double scale = sigma2 + nugget, factor = student_factor(c, n - g.p());
  const arma::mat& X_new = D.X_new;
  const State s = state_of(k, c, X_new);
  report.check(c, "beta", max_abs(k.beta() - g.beta) / std::sqrt(scale), tol_value);
  // vecchia / nystrom: simple-kriging variance (docs/math/Vecchia.md, Nystrom.md)
  const auto expected = g.predict(X_new, nugget, c.nugget(), /*beta_known=*/c.method != "exact");
  report.check(c, "mean", max_abs(s.mean - expected.mean) / std::sqrt(scale), tol_value);
  report.check(c, "variance", max_abs(s.variance - factor * expected.cov.diag()) / scale, tol_value);
  if (c.method == "exact") {
    const arma::mat cov = std::get<2>(k.predict(X_new, true, true, false));
    report.check(c, "covariance", max_abs(cov - factor * expected.cov) / scale, tol_value);
  }
  // an estimated sigma2 is concentrated in logLikelihood(), also after a LMP fit
  report.check(c, "logLikelihood", std::abs(s.log_likelihood - ll_concentrated), tol_value);

  // -- the model rebuilt by the library, every returned parameter fixed. Not for an updated Nystrom model, whose
  // landmarks a new fit would choose again: dense comparison only
  if (c.landmarks() == 0) {
    Case rebuilt = c;
    rebuilt.sigma2_estim = rebuilt.nugget_estim = false;
    rebuilt.objective = "LL";
    rebuilt.optim = "none";
    Kriging::Parameters p;
    p.theta = arma::mat(theta.t());
    p.sigma2 = sigma2;
    p.is_sigma2_estim = false;
    if (c.nugget()) {
      p.nugget = nugget;
      p.is_nugget_estim = false;
    }
    Kriging r(c.cov, c.noise);
    fit(r, rebuilt, D, p);
    State s_r = state_of(r, c, X_new);
    report.check(c, "rebuilt: simulate", max_abs(s.simulations - s_r.simulations) / std::sqrt(scale), tol_value);
    s_r.simulations = s.simulations;
    s_r.variance *= factor;
    s_r.log_likelihood += ll_concentrated - ll_returned;  // 0, but for the sigma2 = S2 / (n - p) of a LMP fit
    report.check(c, "rebuilt: others", gap(s, s_r, scale), tol_value);
  }

  // -- save / load, and the same update of both models
  const std::string file = "KrigingConsistencyTest-" + std::to_string(std::hash<std::string>{}(c.label())) + ".json";
  k.save(file);
  Kriging loaded = Kriging::load(file);
  std::remove(file.c_str());
  double gap_load = std::max(gap(state_of(loaded, c, X_new), s, scale), std::abs(loaded.alpha() - alpha));
  report.check(c, "save / load", gap_load, 1e-10);
  const arma::vec y_u = {12.0};
  const arma::mat X_u = {{0.15, 6.1}};
  for (Kriging* m : {&k, &loaded}) {
    if (c.hetero())
      m->update(y_u, arma::vec{0.5}, X_u, false);
    else
      m->update(y_u, X_u, false);
  }
  report.check(c, "load, then update", gap(state_of(loaded, c, X_new), state_of(k, c, X_new), scale), 1e-10);
}

/// An exception is a failure of its case, not the end of the matrix
template <class F>
void guarded(Report& report, const Case& c, const F& f) {
  double raised = 0;
  try {
    f();
  } catch (const std::exception& e) {
    UNSCOPED_INFO("exception: " << e.what());
    raised = arma::datum::inf;
  }
  report.check(c, "no exception", raised, 0);
}

}  // namespace

// ------------------------------------------------------------------ 1. consistency of the model

TEST_CASE("Consistency: the model is the one of its returned parameters", "[consistency]") {
  Report report("1. The model is the one of its returned parameters");
  std::size_t i = 0;
  for_each_case([&](const Case& c) {
    if (in_subset(i++))
      guarded(report, c, [&]() { check_model(report, c); });
  });
}

TEST_CASE("Consistency: both variances fixed, small nugget", "[consistency]") {
  // below the smallest nugget share (1e-3) that the optimizers start from
  Report report("1b. Both variances fixed, nugget share 1e-5");
  for (const char* objective : {"LL", "LMP"})
    for (const char* method : {"exact", "vecchia", "nystrom"})
      for (const char* optim : {"none", "BFGS"})
        for (const Path path : {Path::Fit, Path::UpdateNoRefit, Path::UpdateRefit}) {
          Case c;
          c.noise = Noise::Nugget;
          c.sigma2_estim = c.nugget_estim = false;
          c.nugget_value = 1e-5 * given_sigma2;
          c.objective = objective;
          c.method = method;
          c.optim = optim;
          c.path = path;
          if (c.supported() && (full() || path == Path::Fit))
            guarded(report, c, [&]() { check_model(report, c); });
        }
}

// ------------------------------------------------------------------ 2. objectives: value and gradient

TEST_CASE("Consistency: objectives against dense formulas, gradients against finite differences", "[consistency]") {
  Report report("2. Objectives: value and gradient at given parameters");
  const Data D(n_fit);
  const std::vector<const char*> covs = full() ? std::vector<const char*>{"gauss", "exp", "matern3_2", "matern5_2"}
                                               : std::vector<const char*>{"matern5_2"};
  std::size_t i = 0;
  for_each_case([&](const Case& c0) {
    if (c0.optim != "none" || c0.path != Path::Fit || !c0.start_given)
      return;
    for (const char* cov : covs)
      for (const Regression reg : {Regression::Constant, Regression::Linear}) {
        if (!full() && i++ % 3 != 0)
          continue;
        Case c = c0;
        c.cov = cov;
        c.reg = reg;
        guarded(report, c, [&]() {
          report.next_case();
          Kriging k = build(c);
          const bool extended = c.noise != Noise::None && c.objective != "LOO";
          for (const arma::vec& g3 : {arma::vec{0.45, 2.0, 0.8}, arma::vec{0.3, 4.0, 0.95}}) {
            arma::vec gamma = extended ? g3 : arma::vec(g3.head(2));
            if (extended && c.hetero())
              gamma(2) *= 5;  // sigma2
            const auto f
                = [&](const arma::vec& g, bool grad) { return objective_fun(k, c.objective, c.method, g, grad); };
            const auto fg = f(gamma, true);
            const double extra = extended ? gamma(2) : k.alpha();
            const double direct = criterion(c, D, c.objective, gamma.head(2), extra);
            report.check(c, "value", std::abs(std::get<0>(fg) - direct) / (1 + std::abs(direct)), tol_value);
            REQUIRE(std::get<1>(fg).n_elem == gamma.n_elem);
            for (arma::uword j = 0; j < gamma.n_elem; j++) {
              auto fd = [&](double h) {
                arma::vec up = gamma, down = gamma;
                up(j) += h;
                down(j) -= h;
                return (std::get<0>(f(up, false)) - std::get<0>(f(down, false))) / (2 * h);
              };
              const double h = 1e-3 * (j < 2 ? gamma(j) : std::min(gamma(j), std::abs(1 - gamma(j))));
              const double expected = (4 * fd(h) - fd(2 * h)) / 3;  // Richardson: error in h^4
              report.check(c,
                           j < 2        ? "d/dtheta"
                           : c.nugget() ? "d/dalpha"
                                        : "d/dsigma2",
                           std::abs(std::get<1>(fg)(j) - expected) / (1 + std::abs(expected)),
                           tol_gradient);
            }
          }
        });
      }
  });
}

TEST_CASE("Consistency: objectives of a noise model that are not fit criteria", "[consistency]") {
  // leaveOneOut* with a noise and logMargPost* with a heterogeneous one: evaluated, but refused by fit
  Report report("2b. Evaluation-only objectives, leave-one-out predictions");
  const Data D(n_fit);
  for (const Noise noise : {Noise::None, Noise::Nugget, Noise::Heterogeneous})
    for (const bool sigma2_estim : {true, false})
      for (const bool nugget_estim : {true, false})
        for (const char* method : {"exact", "vecchia", "nystrom"})
          for (const bool normalize : {false, true}) {
            Case c;
            c.noise = noise;
            c.sigma2_estim = sigma2_estim;
            c.nugget_estim = nugget_estim;
            c.method = method;
            c.normalize = normalize;
            if ((noise != Noise::Nugget && !nugget_estim) || (noise != Noise::None && c.method != "exact"))
              continue;
            guarded(report, c, [&]() {
              report.next_case();
              Kriging k = build(c);
              const double extra = c.hetero() ? k.sigma2() : k.alpha();
              for (const char* objective : {"LOO", "LMP"}) {
                const double direct = criterion(c, D, objective, k.theta(), extra);
                report.check(c,
                             std::string(objective) + " value",
                             std::abs(objective_value(k, objective, method) - direct) / (1 + std::abs(direct)),
                             tol_value);
              }
              dense::Gp g = model_at(c, D, "LL", k.theta(), extra);
              const arma::mat expected = g.leave_one_out();  // the law of y_i, noise included
              const auto loo = k.leaveOneOutVec(k.theta(), method);
              report.check(c, "LOO mean", max_abs(std::get<0>(loo) - expected.col(0)) / std::sqrt(g.sigma2), tol_value);
              report.check(c, "LOO stdev", relative(std::get<1>(loo), arma::sqrt(expected.col(1))), tol_value);
              const arma::vec theta = {0.45, 2.0};
              const arma::vec grad = std::get<1>(objective_fun(k, "LOO", method, theta, true));
              for (arma::uword j = 0; j < 2; j++) {
                auto fd = [&](double h) {
                  arma::vec up = theta, down = theta;
                  up(j) += h;
                  down(j) -= h;
                  return (std::get<0>(objective_fun(k, "LOO", method, up, false))
                          - std::get<0>(objective_fun(k, "LOO", method, down, false)))
                         / (2 * h);
                };
                const double h = 1e-3 * theta(j), e = (4 * fd(h) - fd(2 * h)) / 3;
                report.check(c, "LOO d/dtheta", std::abs(grad(j) - e) / (1 + std::abs(e)), tol_gradient);
              }
            });
          }
}

// ------------------------------------------------------------------ 3. optimum

TEST_CASE("Consistency: a BFGS fit reaches the maximum of its criterion", "[consistency]") {
  // fit: 8 starts, against a grid of the whole domain. update(refit=true) restarts one BFGS from the current parameters
  // (docs/math/Update.md): against a search around the returned ones, which a local maximum passes
  Report report("3. BFGS fit against a direct search on the dense criterion");
  std::size_t i = 0;
  for_each_case([&](const Case& c0) {
    if (c0.optim != "BFGS" || c0.path == Path::UpdateNoRefit || !c0.start_given)
      return;
    Case c = c0;
    c.optim = "BFGS8";
    if (!full() && i++ % 9 != 0)
      return;
    guarded(report, c, [&]() {
      report.next_case();
      const Data D = data_of(c);
      Kriging k = build(c);
      const double sign = c.objective == "LOO" ? -1 : 1;
      auto value
          = [&](const arma::vec& theta, double extra) { return sign * criterion(c, D, c.objective, theta, extra); };
      const double extra = c.hetero() ? k.sigma2() : k.alpha();
      const double fitted = value(k.theta(), extra);
      const double unit = c.objective == "LOO" ? arma::var(D.y) : 1;

      // direct search: log grid, then a compass search from its best point (bounds: inside those of the fit)
      const bool extra_free = c.nugget() ? (c.sigma2_estim || c.nugget_estim) : (c.hetero() && c.sigma2_estim);
      // free coordinates: log theta, and log(1 - alpha) or log sigma2
      const arma::vec lo = {std::log(0.05), std::log(0.25), c.nugget() ? std::log(1e-6) : std::log(0.2)};
      const arma::vec up = {std::log(5.0), std::log(25.0), c.nugget() ? std::log(0.99) : std::log(50.0)};
      auto at = [&](const arma::vec& z) {
        return value(c.theta_estim ? arma::vec(arma::exp(z.head(2))) : given_theta(),
                     !extra_free  ? extra
                     : c.nugget() ? 1 - std::exp(z(2))
                                  : std::exp(z(2)));
      };
      arma::vec best = (lo + up) / 2;
      if (c.path != Path::Fit) {
        best.head(2) = arma::log(k.theta());
        if (extra_free)
          best(2) = std::log(c.nugget() ? 1 - extra : extra);
        best = arma::max(lo, arma::min(up, best));
      }
      double f_best = at(best);
      auto consider = [&](const arma::vec& z) {
        if (arma::any(z < lo) || arma::any(z > up))
          return false;
        const double f = at(z);
        if (!(f > f_best))
          return false;
        f_best = f;
        best = z;
        return true;
      };
      const int nt = c.theta_estim ? (full() ? 8 : 5) : 1, ne = extra_free ? (full() ? 8 : 5) : 1;
      for (int a = 0; a < nt && c.path == Path::Fit; a++)
        for (int b = 0; b < nt; b++)
          for (int e = 0; e < ne; e++)
            consider(lo + (up - lo) % arma::vec{(a + 0.5) / nt, (b + 0.5) / nt, (e + 0.5) / ne});
      for (double step = 0.25; step > 1e-3; step /= 2)
        for (bool improved = true; improved;) {
          improved = false;
          for (arma::uword j = 0; j < 3; j++)
            for (const double s : {step, -step}) {
              arma::vec z = best;
              z(j) += s;
              improved = consider(z) || improved;
            }
        }
      INFO("fitted " << k.theta().t() << " extra " << extra << ", direct search " << arma::exp(best.t()));
      report.check(c, "best direct value - fitted value", std::max(0.0, f_best - fitted) / unit, tol_optimum);
    });
  });
}

TEST_CASE("Consistency: criteria and fits depend on y", "[consistency]") {
  Report report("3b. Dependence on y");
  Data D(n_fit);
  const Data D0 = D;
  // not an affine transform of y, under which theta would not change
  for (arma::uword i = 0; i < n_fit; i++)
    D.y(i) = 10 + 3 * (std::cos(9 * D.X(i, 0)) + 0.2 * std::sin(3 * D.X(i, 1)) + 0.1 * std::sin(37.0 * i * i));
  std::size_t i = 0;
  for_each_case([&](const Case& c) {
    if (c.path != Path::Fit || !c.start_given || !c.theta_estim || (!full() && i++ % 5 != 0))
      return;
    guarded(report, c, [&]() {
      report.next_case();
      Kriging a(c.cov, c.noise), b(c.cov, c.noise);
      fit(a, c, D0, parameters(c));
      fit(b, c, D, parameters(c));
      if (c.optim == "none") {
        const double va = objective_value(a, c.objective, c.method), vb = objective_value(b, c.objective, c.method);
        report.check(c, "1e-2 / change of the criterion", 1e-2 / (std::abs(va - vb) / (1 + std::abs(va))), 1);
      } else
        report.check(c, "1e-2 / change of theta", 1e-2 / max_abs(a.theta() / b.theta() - 1), 1);
    });
  });
}

// ------------------------------------------------------------------ 4. methods

TEST_CASE("Consistency: vecchia(n-1) and nystrom(n) are the exact method", "[consistency]") {
  Report report("4. vecchia(n-1) and nystrom(n) against the exact method");
  const Data D(n_fit);
  std::size_t i = 0;
  for_each_case([&](const Case& c) {
    if (c.method == "exact" || c.path != Path::Fit || !c.start_given || (!full() && i++ % 5 != 0))
      return;
    guarded(report, c, [&]() {
      report.next_case();
      const std::string spec = c.method + "(" + std::to_string(c.method == "vecchia" ? n_fit - 1 : n_fit) + ")";
      Case e = c;
      e.method = "exact";
      Kriging exact = build(e), k(c.cov, c.noise);
      if (c.hetero())
        k.fit(D.y, D.noise, D.X, c.reg, c.normalize, c.optim, c.objective, parameters(c), spec);
      else
        k.fit(D.y, D.X, c.reg, c.normalize, c.optim, c.objective, parameters(c), spec);
      arma::vec gamma = {0.45, 2.0};
      if (c.noise != Noise::None)
        gamma = arma::join_cols(gamma, arma::vec{c.hetero() ? 4.0 : 0.8});
      const auto fe = objective_fun(exact, c.objective, "exact", gamma, true);
      const auto fk = objective_fun(k, c.objective, c.method, gamma, true);
      const double unit = 1 + std::abs(std::get<0>(fe));
      report.check(c, "value", std::abs(std::get<0>(fe) - std::get<0>(fk)) / unit, tol_value);
      report.check(
          c, "gradient", max_abs(std::get<1>(fe) - std::get<1>(fk)) / (1 + max_abs(std::get<1>(fe))), tol_value);
      // fits: same optimum up to the tolerance of the optimizer; optim "none": same model
      const double tol = c.optim == "none" ? tol_value : 1e-2;
      const arma::vec pe = arma::join_cols(exact.theta(), arma::vec{exact.sigma2(), 1 + exact.nugget()});
      const arma::vec pk = arma::join_cols(k.theta(), arma::vec{k.sigma2(), 1 + k.nugget()});
      const std::string stage = c.optim == "none" ? " (none)" : " (BFGS)";
      report.check(c, "parameters" + stage, relative(pk, pe), tol);
      const double scale = exact.sigma2() + exact.nugget();
      const arma::vec mean_e = predict(exact, e, D.X_new).first;
      const arma::vec mean_k = c.method == "vecchia" ? std::get<0>(k.predictVecchia(D.X_new, true, n_fit))
                                                     : std::get<0>(k.predictNystrom(D.X_new, true));
      report.check(c, "mean" + stage, max_abs(mean_e - mean_k) / std::sqrt(scale), tol);
    });
  });
}

// ------------------------------------------------------------------ 5. unsupported combinations

namespace {

/// f raises an error whose message contains `expected`, and the model (of `c`) still gives the same results
template <class F>
void refused(Report& report, const Case& c, const std::string& what, const std::string& expected, const F& f) {
  report.next_case();
  const arma::mat X_new = Data(n_fit).X_new;
  Kriging k = build(c);
  const State before = state_of(k, c, X_new);
  std::string message = "(no exception)";
  double failure = arma::datum::inf;
  try {
    f(k);
  } catch (const std::exception& e) {
    message = e.what();
    try {
      if (message.find(expected) != std::string::npos)
        failure = gap(state_of(k, c, X_new), before, 1);
    } catch (const std::exception& after) {
      message += "; then the model raises: " + std::string(after.what());
    }
  }
  UNSCOPED_INFO(what << ", message: " << message);
  report.check(c, what, failure, 0);
}

}  // namespace

TEST_CASE("Consistency: unsupported combinations raise an explicit error", "[consistency]") {
  Report report("5. Unsupported combinations (0: explicit error, model unchanged)");
  const Data D(n_fit);
  for (const Noise noise : {Noise::None, Noise::Nugget, Noise::Heterogeneous})
    for (const char* objective : {"LL", "LOO", "LMP"})
      for (const char* method : {"exact", "vecchia", "nystrom"}) {
        Case c;
        c.noise = noise;
        c.objective = objective;
        c.method = method;
        if (c.supported())
          continue;
        Case ll = c;
        ll.objective = "LL";
        for (const char* optim : {"none", "BFGS"}) {
          c.optim = optim;
          refused(report, ll, std::string("fit ") + objective + " " + optim, objective, [&](Kriging& m) {
            fit(m, c, D, parameters(c));
          });
        }
        // evaluation at given parameters with an approximate method
        if (c.method != "exact") {
          refused(report, ll, std::string("value ") + objective, objective, [&](Kriging& m) {
            objective_value(m, objective, method);
          });
          refused(report, ll, std::string("function ") + objective, objective, [&](Kriging& m) {
            objective_fun(m, objective, method, given_theta(), true);
          });
        }
      }
}

TEST_CASE("Consistency: invalid arguments raise an explicit error", "[consistency]") {
  Report report("5b. Invalid arguments (0: explicit error, model unchanged)");
  const Data D(n_fit);
  for (const Noise noise : {Noise::None, Noise::Nugget, Noise::Heterogeneous}) {
    Case c;
    c.noise = noise;
    c.sigma2_estim = false;  // the defects of an estimated sigma2 are not the subject
    const Kriging::Parameters p = parameters(c);
    Case bad = c;
    bad.objective = "XX";
    refused(report, c, "unknown objective", "objective", [&](Kriging& m) { fit(m, bad, D, p); });
    bad = c;
    bad.optim = "XX";
    refused(report, c, "unknown optim", "Unsupported optim", [&](Kriging& m) { fit(m, bad, D, p); });
    bad = c;
    bad.method = "XX";
    refused(report, c, "unknown method", "unknown method", [&](Kriging& m) { fit(m, bad, D, p); });
    Kriging::Parameters no_theta = p;
    no_theta.theta = std::nullopt;
    refused(
        report, c, "optim none without theta", "Theta should be given", [&](Kriging& m) { fit(m, c, D, no_theta); });
    Data shorter = D;
    shorter.y = D.y.head(n_fit - 1);
    shorter.noise = D.noise.head(n_fit - 1);
    refused(report, c, "length of y", "Dimension", [&](Kriging& m) { fit(m, c, shorter, p); });
    refused(report, c, "columns of X_u", "Dimension", [&](Kriging& m) {
      const arma::mat X_u(1, 1, arma::fill::ones);
      if (c.hetero())
        m.update(arma::vec{1.0}, arma::vec{0.1}, X_u, false);
      else
        m.update(arma::vec{1.0}, X_u, false);
    });
    if (c.hetero()) {
      refused(report, c, "first fit without noise", "noise", [&](Kriging&) {
        Kriging(c.cov, c.noise).fit(D.y, D.X, c.reg, false, "none", "LL", p);
      });
      refused(report, c, "update without noise", "noise_u", [&](Kriging& m) {
        m.update(D.y.tail(2), D.X_new.head_rows(2), false);
      });
      refused(report, c, "length of the noise", "same length as y", [&](Kriging& m) {
        m.fit(D.y, shorter.noise, D.X, c.reg, false, "none", "LL", p);
      });
      arma::vec negative = D.noise;
      negative(2) = -0.1;
      refused(report, c, "negative noise", "non-negative", [&](Kriging& m) {
        m.fit(D.y, negative, D.X, c.reg, false, "none", "LL", p);
      });
    } else
      refused(report, c, "noise, other model", "requires NoiseModel::Heterogeneous", [&](Kriging& m) {
        m.fit(D.y, D.noise, D.X, c.reg, false, "none", "LL", p);
      });
    for (const char* method : {"vecchia", "nystrom"}) {
      const std::string other = "not fitted with method";
      refused(report, c, std::string(method) + " value", other, [&](Kriging& m) { m.logLikelihood(method); });
      Case a = c;
      a.method = method;
      const std::string exact = "no exact factorization";
      refused(report, a, "exact predict", exact, [&](Kriging& m) { m.predict(D.X_new, true, false, false); });
      refused(report, a, "exact simulate", exact, [&](Kriging& m) { m.simulate(2, 1, D.X_new); });
      refused(report, a, "size of gamma", "expected", [&](Kriging& m) {
        objective_fun(m, "LL", method, arma::vec{0.5, 1.0, 1.0, 1.0}, false);
      });
    }
  }
}
