#ifndef LIBKRIGING_MLP_KRIGING_HPP
#define LIBKRIGING_MLP_KRIGING_HPP

/**
 * @file MLPKriging.hpp
 * @brief Kriging with a joint MLP feature map (≡ Deep Kernel Learning / NeuralKernelKriging).
 *
 * Thin facade over WarpKriging({"mlp_joint(…)"}, kernel).
 * All GP state, optimisation, and simulation live in the WarpKriging impl.
 * See docs/math/Warping-MLPJoint.md for the math description, worked
 * example and references.
 */

#include "libKriging/Trend.hpp"
#include "libKriging/WarpKriging.hpp"
#include "libKriging/libKriging_exports.h"
#include "libKriging/utils/lk_armadillo.hpp"

#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace libKriging {

// =========================================================================
//  MLPKriging fit parameters (seed values)
// =========================================================================
struct MLPKrigingParameters {
  std::optional<arma::vec> theta;  ///< θ seed (size d_out)
  /// Deprecated name of mlp_params (kept for the 1.2 aggregate `{theta, weights}`); give one of
  /// the two, not both.
  std::optional<arma::vec> warp_params;
  std::optional<arma::vec> mlp_params;  ///< network weights and biases seed (flat vec, see mlp_params())
};

/**
 * @brief Kriging with a joint MLP feature map.
 *
 * Model:
 *     y(x) = f(Φ(x))^T β  +  ζ(x)
 *     Φ(x) = MLP(x ; W)          // joint, cross-variable
 *     Cov[ζ(x), ζ(x')] = σ² · k_base(Φ(x), Φ(x') ; θ)
 *
 * All parameters (W, θ, β, σ²) are optimised jointly by maximising the
 * concentrated marginal log-likelihood.  σ² and β are profiled out.
 */
class MLPKriging {
 public:
  using Parameters = MLPKrigingParameters;

  // -----------------------------------------------------------------------
  //  Construction
  // -----------------------------------------------------------------------

  LIBKRIGING_EXPORT MLPKriging(const std::vector<arma::uword>& hidden_dims,
                               arma::uword d_out = 2,
                               const std::string& activation = "selu",
                               const std::string& kernel = "gauss");

  MLPKriging(MLPKriging&&) noexcept = default;
  MLPKriging& operator=(MLPKriging&&) noexcept = default;
  MLPKriging(const MLPKriging&) = delete;
  MLPKriging& operator=(const MLPKriging&) = delete;
  /// Deep copy: the same model (data, fitted network, theta, sigma2, settings), fitted or not.
  LIBKRIGING_EXPORT MLPKriging(const MLPKriging& other, ExplicitCopySpecifier);

  LIBKRIGING_EXPORT MLPKriging(const arma::vec& y,
                               const arma::mat& X,
                               const std::vector<arma::uword>& hidden_dims,
                               arma::uword d_out,
                               const std::string& activation,
                               const std::string& kernel,
                               const Trend::RegressionModel& regmodel = Trend::RegressionModel::Constant,
                               bool normalize = false,
                               const std::string& optim = "BFGS4",
                               const std::string& objective = "LL",
                               const std::map<std::string, std::string>& parameters = {},
                               const std::string& method = "exact");

  // -----------------------------------------------------------------------
  //  Fitting
  // -----------------------------------------------------------------------

  LIBKRIGING_EXPORT void fit(const arma::vec& y,
                             const arma::mat& X,
                             const Trend::RegressionModel& regmodel = Trend::RegressionModel::Constant,
                             bool normalize = false,
                             const std::string& optim = "BFGS4",
                             const std::string& objective = "LL",
                             const std::map<std::string, std::string>& parameters = {},
                             const std::string& method = "exact");

  LIBKRIGING_EXPORT void fit(const arma::vec& y,
                             const arma::mat& X,
                             const Trend::RegressionModel& regmodel,
                             bool normalize,
                             const std::string& optim,
                             const std::string& objective,
                             const Parameters& parameters,
                             const std::string& method = "exact");

  /// Typed seeds (theta, mlp_params) together with the string optimiser
  /// knobs ("adam_lr", "max_iter_adam", "max_iter_bfgs",
  /// "calibration_folds"), as WarpKriging::fit: what the bindings call when
  /// their `parameters` mix both.
  LIBKRIGING_EXPORT void fit(const arma::vec& y,
                             const arma::mat& X,
                             const Trend::RegressionModel& regmodel,
                             bool normalize,
                             const std::string& optim,
                             const std::string& objective,
                             const Parameters& parameters,
                             const std::map<std::string, std::string>& tuning,
                             const std::string& method = "exact");

  // -----------------------------------------------------------------------
  //  Prediction / simulation / update
  // -----------------------------------------------------------------------

  LIBKRIGING_EXPORT std::tuple<arma::vec, arma::vec, arma::mat, arma::mat, arma::mat> predict(const arma::mat& X_n,
                                                                                              bool return_stdev = true,
                                                                                              bool return_cov = false,
                                                                                              bool return_deriv
                                                                                              = false) const;

  /// Prediction with an explicit method: "exact" or "iterative(rank)" (see WarpKriging::predict)
  LIBKRIGING_EXPORT std::tuple<arma::vec, arma::vec, arma::mat, arma::mat, arma::mat>
  predict(const arma::mat& X_n, bool return_stdev, bool return_cov, bool return_deriv, const std::string& method) const;

  /** Conditional simulations at X_n (forwards to WarpKriging::simulate).
   * @param with_noise optional observation-noise VARIANCES in raw y-space
   *        (empty, a scalar or one per row of X_n; as Kriging / WarpKriging
   *        simulate): N(0, with_noise) noise is added to the simulated latent
   *        process; negative/NaN values raise std::invalid_argument. With
   *        will_update=true, update_simulate adds fresh draws again. */
  LIBKRIGING_EXPORT arma::mat simulate(int nsim,
                                       int seed,
                                       const arma::mat& X_n,
                                       bool will_update = false,
                                       const arma::vec& with_noise = {});

  LIBKRIGING_EXPORT arma::mat update_simulate(const arma::vec& y_u, const arma::mat& X_u);

  LIBKRIGING_EXPORT void update(const arma::vec& y_u, const arma::mat& X_u, const bool refit = true);

  // -----------------------------------------------------------------------
  //  Log-likelihood
  // -----------------------------------------------------------------------

  LIBKRIGING_EXPORT double logLikelihood() const;

  LIBKRIGING_EXPORT std::tuple<double, arma::vec> logLikelihoodFun(const arma::vec& theta,
                                                                   bool return_grad = true) const;

  // -----------------------------------------------------------------------
  //  Accessors
  // -----------------------------------------------------------------------

  LIBKRIGING_EXPORT std::string summary() const;

  const arma::mat& X() const { return m_impl.X(); }
  const arma::rowvec& centerX() const { return m_impl.centerX(); }
  const arma::rowvec& scaleX() const { return m_impl.scaleX(); }
  const arma::vec& y() const { return m_impl.y(); }
  const double& centerY() const { return m_impl.centerY(); }
  const double& scaleY() const { return m_impl.scaleY(); }
  const bool& normalize() const { return m_impl.normalize(); }
  const Trend::RegressionModel& regmodel() const { return m_impl.regmodel(); }
  const arma::mat& F() const { return m_impl.F(); }
  const arma::mat& T() const { return m_impl.T(); }
  const arma::mat& M() const { return m_impl.M(); }
  const arma::vec& z() const { return m_impl.z(); }
  const arma::vec& beta() const { return m_impl.beta(); }
  std::string kernel() const { return m_impl.kernel(); }
  const std::string& optim() const { return m_impl.optim(); }
  const std::string& objective() const { return m_impl.objective(); }
  const std::string& method() const { return m_impl.method(); }
  double chol_jitter() const { return m_impl.chol_jitter(); }
  double model_chol_jitter() const { return m_impl.model_chol_jitter(); }
  arma::vec theta() const { return m_impl.theta(); }
  /// Packed network weights and biases (the `mlp_params` of a fit's Parameters).
  arma::vec mlp_params() const { return m_impl.warp_params(); }
  double sigma2() const { return m_impl.sigma2(); }
  /// Calibration factor of the predictive variance (see WarpKriging::var_scale).
  double var_scale() const { return m_impl.var_scale(); }
  bool is_fitted() const { return m_impl.is_fitted(); }
  arma::uword feature_dim() const { return m_d_out; }

  const WarpMLPJoint& warp() const { return *m_impl.joint_warp(); }

  const std::vector<arma::uword>& hidden_dims() const { return m_hidden_dims; }
  arma::uword d_out() const { return m_d_out; }
  const std::string& activation() const { return m_activation; }

  LIBKRIGING_EXPORT void save(const std::string filename) const;
  LIBKRIGING_EXPORT static MLPKriging load(const std::string filename);

 private:
  WarpKriging m_impl;
  std::vector<arma::uword> m_hidden_dims;
  arma::uword m_d_out = 2;
  std::string m_activation = "selu";

  static std::string make_warp_spec(const std::vector<arma::uword>& hidden_dims,
                                    arma::uword d_out,
                                    const std::string& activation);
};

}  // namespace libKriging

#endif  // LIBKRIGING_MLP_KRIGING_HPP
