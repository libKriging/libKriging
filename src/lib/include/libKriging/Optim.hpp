#ifndef LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_OPTIM_HPP
#define LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_OPTIM_HPP

#include "libKriging/utils/lk_armadillo.hpp"

#include "libKriging/libKriging_exports.h"

// Process-wide settings, configuration-before-use: set them before starting
// fits from several threads, not while calls run. Reads from concurrent calls
// are safe; a set concurrent with a running call is a data race, and a fit
// reads several of them at different times, so it could mix two
// configurations (docs/dev/rationalization/T6-thread-safety.md).
class Optim {
 public:
  static bool reparametrize;
  LIBKRIGING_EXPORT static void use_reparametrize(bool do_reparametrize);
  LIBKRIGING_EXPORT static bool is_reparametrized();
  static std::function<double(const double&)> reparam_to_;
  static std::function<arma::vec(const arma::vec&)> reparam_to;
  static std::function<double(const double&)> reparam_from_;
  static std::function<arma::vec(const arma::vec&)> reparam_from;
  static std::function<double(const double&, const double&)> reparam_from_deriv_;
  static std::function<arma::vec(const arma::vec&, const arma::vec&)> reparam_from_deriv;

  // Parse an optimizer method string of the form "<prefix><N>[<suffix>]".
  // Returns {base_method_without_N, multistart_count}.
  //   parse_method("BFGS")         -> {"BFGS", 1}
  //   parse_method("BFGS10")       -> {"BFGS", 10}
  //   parse_method("BFGS5+Adam")   -> {"BFGS+Adam", 5}
  //   parse_method("Newton3")      -> {"Newton", 3}   (with prefix="Newton")
  LIBKRIGING_EXPORT static std::pair<std::string, int> parse_method(const std::string& method,
                                                                    const std::string& prefix = "BFGS");

  // Data-driven θ bounds with optional variogram-slope heuristic (gated by
  // Optim::variogram_bounds_heuristic). The dX matrix holds pairwise input
  // (or feature) differences laid out as d × n² with column (i*n+j) = x_i − x_j.
  LIBKRIGING_EXPORT static std::pair<arma::vec, arma::vec> theta_bounds(const arma::vec& maxdX,
                                                                        const arma::mat& dX,
                                                                        const arma::vec& y,
                                                                        arma::uword n);

  static double theta_lower_factor;
  LIBKRIGING_EXPORT static void set_theta_lower_factor(double _theta_lower_factor);
  LIBKRIGING_EXPORT static double get_theta_lower_factor();

  static double theta_upper_factor;
  LIBKRIGING_EXPORT static void set_theta_upper_factor(double _theta_upper_factor);
  LIBKRIGING_EXPORT static double get_theta_upper_factor();

  // Flat starting points of the multistart (#517): a random start whose mean
  // nearest-neighbour correlation is below this value (R ~ I: the objective
  // is flat there, its gradient ~ 0, and the optimizer does not move) is moved
  // along log(theta) towards the upper bound until it reaches it. 0: off
  // (the starts of 2.0.0-rc2 and before). Default 1e-3.
  // Exact (non Vecchia / Nystrom) Kriging fits.
  static double flat_start_correlation;
  LIBKRIGING_EXPORT static void set_flat_start_correlation(double _flat_start_correlation);
  LIBKRIGING_EXPORT static double get_flat_start_correlation();

  static bool variogram_bounds_heuristic;
  LIBKRIGING_EXPORT static void use_variogram_bounds_heuristic(bool _variogram_bounds_heuristic);
  LIBKRIGING_EXPORT static bool variogram_bounds_heuristic_used();

  // Extension of the theta upper bound (#519): when a BFGS run of an exact
  // Kriging fit ends with ranges at their upper bound (inactive or linear
  // inputs: the objective keeps improving with the range), their bound is
  // multiplied by 10 and BFGS continues from that point, until no range is at
  // its bound or the bound reaches this factor times the one of
  // theta_upper_factor's. A fit with no range at the bound is unchanged.
  // A value <= theta_upper_factor: off (the fits of 2.0.0-rc2 and before).
  // Default 1000.
  static double theta_upper_limit_factor;
  LIBKRIGING_EXPORT static void set_theta_upper_limit_factor(double _theta_upper_limit_factor);
  LIBKRIGING_EXPORT static double get_theta_upper_limit_factor();

  // Log levels
  static constexpr int log_none = 0;
  static constexpr int log_error = 1;
  static constexpr int log_warning = 2;
  static constexpr int log_info = 3;
  static constexpr int log_debug = 4;
  static constexpr int log_trace = 5;

  static int log_level;
  LIBKRIGING_EXPORT static void set_log_level(int t);
  LIBKRIGING_EXPORT static int get_log_level();

  // Restarts of one optimizer start (Kriging, WarpKriging) when it converges to
  // a bound or to a worse objective than the previous run, at most this many
  // times (default 10); 0 = no restart. Also the maximum number of resumes of
  // a Kriging start that stopped on the relative reduction of the objective
  // with a projected gradient still large (#534).
  static int max_restart;
  LIBKRIGING_EXPORT static void set_max_restart(int max_restart_val);
  LIBKRIGING_EXPORT static int get_max_restart();

  static int max_iteration;
  LIBKRIGING_EXPORT static void set_max_iteration(int max_iteration_val);
  LIBKRIGING_EXPORT static int get_max_iteration();

  static double gradient_tolerance;
  LIBKRIGING_EXPORT static void set_gradient_tolerance(double gradient_tolerance_val);
  LIBKRIGING_EXPORT static double get_gradient_tolerance();

  static double objective_rel_tolerance;
  LIBKRIGING_EXPORT static void set_objective_rel_tolerance(double objective_rel_tolerance_val);
  LIBKRIGING_EXPORT static double get_objective_rel_tolerance();

  // The thread settings (budget, multistart pool, start delay, small-problem
  // BLAS rule) are in Parallel (Parallel.hpp) since 2.0 (#468).
};

#endif  // LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_LINLIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_OPTIM_HPPEARALGEBRA_HPP
