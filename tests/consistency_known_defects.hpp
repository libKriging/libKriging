#ifndef LIBKRIGING_TESTS_CONSISTENCY_KNOWN_DEFECTS_HPP
#define LIBKRIGING_TESTS_CONSISTENCY_KNOWN_DEFECTS_HPP

#include "consistency_utils.hpp"

namespace consistency {

/// Exact scope of each defect: a case outside it has to pass, a case inside it has to fail.
/// To remove with the fix (tests/README.md, "Known defects").
inline const std::vector<KnownDefect>& known_defects() {
  using C = Case;
  using S = std::string;
  static const auto in = [](const S& check, std::initializer_list<const char*> checks) {
    return std::find(checks.begin(), checks.end(), check) != checks.end();
  };
  // sigma2 estimated, heterogeneous noise, optim "none", no value given: nothing to start from
  static const auto no_sigma2 = [](const C& c) {
    return c.hetero() && c.sigma2_estim && c.method == "exact" && c.optim == "none" && !c.start_given;
  };
  // noise-free LMP fit by an approximate method, sigma2 estimated
  static const auto approximate_lmp = [](const C& c) {
    return c.noise == Noise::None && c.sigma2_estim && c.objective == "LMP" && c.method != "exact" && c.optim != "none";
  };
  static const std::vector<KnownDefect> list = {
      {"PR #574",
       "no noise, sigma2 fixed, vecchia / nystrom: the log-likelihood ignores the fixed value",
       [](const C& c, const S& check) {
         if (c.noise != Noise::None || c.method == "exact")
           return false;
         if (approximate_lmp(c))  // model rebuilt with its sigma2 fixed
           return check == "rebuilt: others" && (c.path == Path::Fit || (c.path == Path::UpdateRefit && c.theta_estim));
         if (c.sigma2_estim)
           return false;
         if (c.objective == "LL" && c.optim != "none" && c.theta_estim
             && in(check, {"best direct value - fitted value", "parameters (BFGS)", "mean (BFGS)"}))
           return true;
         return check == "logLikelihood" || (c.objective == "LL" && in(check, {"value", "gradient"}));
       }},
      {"PR #575, LMP",
       "nugget, LMP, sigma2 and nugget estimated: variances S2 / (n - p - 2), and the factor again in predict",
       [](const C& c, const S& check) {
         return c.nugget() && c.sigma2_profiled() && c.objective == "LMP" && c.optimized()
                && check == "sigma2 = S2/dof";
       }},
      {"PR #575, update",
       "nugget, sigma2 estimated, exact, update without optimization: variances kept, model of other variances",
       [](const C& c, const S& check) {
         return c.nugget() && c.sigma2_estim && c.method == "exact" && c.path != Path::Fit && !c.optimized()
                && (in(check,
                       {"variances", "beta", "mean", "variance", "covariance", "rebuilt: simulate", "rebuilt: others"})
                    || (c.nugget_estim && check == "sigma2 = S2/dof"));
       }},
      {"heterogeneous noise, sigma2 estimated without optimization",
       "optim none or update(refit=false): sigma2 recomputed after the factorization, model of another sigma2",
       [](const C& c, const S& check) {
         return c.hetero() && c.sigma2_estim && !c.optimized() && !no_sigma2(c)
                && (in(check, {"beta", "mean", "covariance", "rebuilt: simulate", "rebuilt: others"})
                    || (check == "variance" && c.method != "vecchia")
                    || (check == "mean (none)" && c.method == "vecchia"));
       }},
      {"heterogeneous noise, sigma2 estimated, optim none, no sigma2 given",
       "exact: exception \"solve(): solution not found\"",
       [](const C& c, const S& check) { return no_sigma2(c) && check == "no exception"; }},
      {"no noise, LMP, update(refit=false)",
       "sigma2 becomes S2 / n instead of the S2 / (n - p) of the fit",
       [](const C& c, const S& check) {
         return c.noise == Noise::None && c.sigma2_estim && c.objective == "LMP" && c.optim != "none"
                && c.path == Path::UpdateNoRefit && check == "sigma2 = S2/dof";
       }},
      {"leaveOneOutVec, nugget",
       "standard deviations scaled by sigma2 instead of sigma2 + nugget",
       [](const C& c, const S& check) { return c.nugget() && check == "LOO stdev"; }},
      {"vecchia, theta fixed, update(refit=true)",
       "no optimization: nugget share kept, noise-free LMP sigma2 = S2 / n",
       [](const C& c, const S& check) {
         if (c.method != "vecchia" || c.theta_estim || c.path != Path::UpdateRefit || !c.optimized())
           return false;
         return (c.nugget() && c.any_variance_estimated() && check == "best direct value - fitted value")
                || (approximate_lmp(c) && check == "sigma2 = S2/dof");
       }},
      {"fit, length of y not checked",
       "internal Armadillo error, and the model is left with the new y and the old X",
       [](const C&, const S& check) { return check == "length of y"; }},
      {"heterogeneous noise, update, columns of X_u not checked",
       "internal Armadillo error",
       [](const C& c, const S& check) { return c.hetero() && check == "columns of X_u"; }},
      {"heterogeneous noise, first fit without noise",
       "accepted with noise 0 (optim none), or internal Armadillo error",
       [](const C&, const S& check) { return check == "first fit without noise"; }},
      {"heterogeneous noise, rejected LMP fit",
       "the error comes after the objective is stored: the model then predicts with the LMP variance factor",
       [](const C& c, const S& check) {
         return c.hetero() && c.method == "exact" && in(check, {"fit LMP none", "fit LMP BFGS"});
       }},
  };
  return list;
}

}  // namespace consistency

#endif
