#ifndef LIBKRIGING_WARP_KRIGING_HPP
#define LIBKRIGING_WARP_KRIGING_HPP

/**
 * @file WarpKriging.hpp
 * @brief Kriging with per-variable input warping for libKriging.
 *
 * Each input dimension can be independently warped before the GP kernel
 * is evaluated.  This supports (see docs/math/Warping-*.md for the full
 * math description, worked example and references of each):
 *
 *   Continuous variables:
 *     - None       : identity  (no warping)
 *     - Affine     : w(x) = a·x + b                     [2 params]                (docs/math/Warping-Affine.md)
 *     - BoxCox     : w(x) = (x^λ − 1)/λ   (λ ≠ 0)      [1 param]                 (docs/math/Warping-BoxCox.md)
 *     - Kumaraswamy: w(x) = 1−(1−x^a)^b   on [0,1]      [2 params]                (docs/math/Warping-Kumaraswamy.md)
 *     - NeuralMono : small monotone network               [≥ 6 params]           (docs/math/Warping-NeuralMono.md)
 *     - Knots      : piecewise-linear monotone warp       [K+1 params]           (docs/math/Warping-Knots.md)
 *     - MLP        : unconstrained per-variable network                          (docs/math/Warping-MLP.md)
 *
 *   Discrete / categorical variables:
 *     - Embedding  : each level l → learned e_l ∈ ℝ^q    [L·q params]            (docs/math/Warping-Categorical.md)
 *
 *   Ordinal variables:
 *     - Ordinal    : ordered positions z_1 < z_2 < … < z_L  [L−1 params]         (docs/math/Warping-Ordinal.md)
 *
 *   Joint (all inputs at once, used by MLPKriging):
 *     - MLPJoint   : Φ(x) = MLP(x_1, …, x_d) ∈ ℝ^{d_out}                        (docs/math/Warping-MLPJoint.md)
 *
 * The warped representation Φ(x) is the concatenation of all per-variable
 * outputs.  The GP kernel then operates in this warped space:
 *
 *     k(x, x') = σ² · k_base(Φ(x), Φ(x') ; θ)
 *
 * All warping parameters are optimised jointly with the GP
 * hyper-parameters (σ², θ, β) by maximising the marginal log-likelihood.
 *
 * The public API mirrors libKriging::Kriging:
 *     fit(), predict(), simulate(), update(), summary(),
 *     logLikelihood(), logLikelihoodFun()
 *
 * Reference:
 *   Garrido-Merchán & Hernández-Lobato (2020), "Dealing with categorical
 *   and integer-valued variables in Bayesian Optimization with GP".
 *   Saves et al. (2023), "SMT 2.0: surrogate modeling toolbox with mixed
 *   variables support".
 */

#include "libKriging/utils/lk_armadillo.hpp"

#include "libKriging/KrigingImpl.hpp"
#include "libKriging/Trend.hpp"
#include "libKriging/libKriging_exports.h"
#include "libKriging/utils/ExplicitCopySpecifier.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

class NestedKriging;  // friend of WarpKriging (save/load of warped submodels)

namespace libKriging {

// =========================================================================
//  WarpKriging fit parameters (seed values + freeze flags)
// =========================================================================
struct WarpKrigingParameters {
  /// Optional θ seed for the L-BFGS start point. When set, replaces the
  /// default θ₀ = 1 initial guess and is used as the first multistart seed.
  std::optional<arma::vec> theta;
  /// Optional packed warp-params seed. When set, it is unpacked into the
  /// warp objects before optimisation starts (first multistart seed).
  std::optional<arma::vec> warp_params;
  /// Optional per-observation noise variances (length n). When set, the
  /// model uses the NoiseKriging likelihood: diag(C) = σ² + noise_i.
  /// When absent or an empty vector, the standard concentrated profile
  /// likelihood is used.
  std::optional<arma::vec> noise;
};

// =========================================================================
//  Per-variable warping specification
// =========================================================================

/// Warping type identifiers
enum class WarpType {
  // --- continuous ---
  None,         ///< identity (no transformation)
  Affine,       ///< w(x) = a·x + b
  BoxCox,       ///< w(x) = (x^λ - 1)/λ
  Kumaraswamy,  ///< w(x) = 1 - (1-x^a)^b   on [0,1]
  NeuralMono,   ///< small monotone neural network
  MLP,          ///< unconstrained multi-layer perceptron (multi-dim output)
  Knots,        ///< piecewise-linear monotone (Xiong et al. 2007)

  // --- discrete / categorical ---
  Embedding,  ///< learned embedding vector per level

  // --- ordinal ---
  Ordinal,  ///< learned ordered positions on ℝ

  // --- joint (multi-input) ---
  MLPJoint  ///< MLP taking ALL inputs jointly (≡ NeuralKernelKriging)
};

/**
 * @brief Specification for a single input variable's warping.
 *
 * Can be constructed programmatically or parsed from a string via
 * \c from_string().  The string format mirrors the trend/kernel style
 * of libKriging:
 *
 *   "none"                   — identity (no warping)
 *   "affine"                 — w(x) = a·x + b               [2 params]
 *   "boxcox"                 — Box-Cox transform              [1 param]
 *   "kumaraswamy"            — Kumaraswamy CDF on [0,1]       [2 params]
 *   "neural_mono(H)"         — monotone network, H hidden     [3H+1 params]
 *   "mlp(h1:h2,q,act)"       — MLP with layers h1→h2→q, activation act
 *   "categorical(L,q)"       — L levels embedded in ℝ^q
 *   'categorical(["a","b","c"],q)' — named levels embedded in ℝ^q
 *   "ordinal(L)"             — L ordered levels               [L−1 params]
 *   'ordinal(["low","med","high"])' — named ordered levels
 *
 * Defaults when arguments are omitted:
 *   "neural_mono"   ⟹  "neural_mono(8)"
 *   "mlp"           ⟹  "mlp(16:8,2,selu)"
 *   "categorical(5)"⟹  "categorical(5,2)"
 *
 * Usage in C++:
 *   WarpKriging model(y, X, {"kumaraswamy", "categorical(5,2)"}, "gauss");
 */
struct WarpSpec {
  WarpType type = WarpType::None;
  arma::uword n_levels = 0;   ///< number of levels (categorical/ordinal)
  arma::uword embed_dim = 1;  ///< embedding dimension (categorical only)
  arma::uword n_hidden = 8;   ///< hidden units (NeuralMono only)

  // MLP-specific fields
  std::vector<arma::uword> hidden_dims = {};  ///< hidden layer sizes
  arma::uword d_out = 1;                      ///< output dim (MLP only)
  std::string activation = "selu";            ///< activation function (MLP only)

  /// Optional level names for categorical/ordinal variables.
  /// When non-empty, level_names[i] is the label for integer code i.
  /// n_levels is inferred from level_names.size().
  std::vector<std::string> level_names = {};

  // Knots-specific fields (Xiong et al. 2007)
  arma::uword n_knots = 3;                  ///< number of interior knots
  std::vector<double> knot_positions = {};  ///< explicit knot positions in (0,1); empty → uniform

  // ---- String parsing / serialisation ------------------------------------

  /**
   * @brief Parse a warp specification from a string.
   *
   * Format:  "type"  or  "type(arg1,arg2,...)"
   * For MLP hidden layers use ':' separator: "mlp(16:8,3,selu)"
   *
   * @throws std::invalid_argument if the string cannot be parsed
   */
  LIBKRIGING_EXPORT static WarpSpec from_string(const std::string& str);

  /**
   * @brief Convert back to the canonical string form.
   */
  LIBKRIGING_EXPORT std::string to_string() const;

  // ---- Convenience factories (kept for programmatic use) -----------------
  static WarpSpec none();
  static WarpSpec affine();
  static WarpSpec boxcox();
  static WarpSpec kumaraswamy();
  static WarpSpec neural_mono(arma::uword n_hidden = 8);
  static WarpSpec categorical(arma::uword n_levels, arma::uword embed_dim = 2);
  static WarpSpec ordinal(arma::uword n_levels);
  static WarpSpec mlp(const std::vector<arma::uword>& hidden_dims,
                      arma::uword d_out = 2,
                      const std::string& activation = "selu");

  /**
   * @brief Piecewise-linear monotone warping with K interior knots.
   *
   * String format:  "knots"                  → 3 uniform interior knots
   *                 "knots(K)"               → K uniform interior knots
   *                 "knots(t1:t2:…:tK)"      → explicit knot positions in (0,1)
   *
   * Each interval carries one learnable log-slope parameter.  With K knots
   * there are K+1 intervals and K+1 parameters.
   *
   * Reference: Xiong, Y., Chen, W., Apley, D. & Ding, X. (2007).
   * "A non-stationary covariance-based Kriging method for metamodelling
   * in engineering design." Int. J. Numer. Meth. Engng, 71(6), 733–756.
   * (Also implemented in DiceKriging via the `knots` argument.)
   */
  static WarpSpec knots(arma::uword n_knots = 3, const std::vector<double>& knot_positions = {});

  /**
   * @brief Joint MLP warping: takes ALL input dimensions together.
   *
   * String format:  "mlp_joint(h1:h2,d_out,act)"
   *   or            "mlp_joint(h1:h2)"  (d_out=2, act=selu by default)
   *
   * This subsumes NeuralKernelKriging: a single MLP φ(x) ∈ ℝ^{d_out}
   * maps the entire input vector x ∈ ℝ^d jointly (cross-variable interactions).
   *
   * When used, warping must be exactly {"mlp_joint(…)"} — one entry.
   */
  static WarpSpec mlp_joint(const std::vector<arma::uword>& hidden_dims,
                            arma::uword d_out = 2,
                            const std::string& activation = "selu");
};

// =========================================================================
//  Single-variable warping function (polymorphic via variant)
// =========================================================================

/**
 * @brief Abstract interface for a single-variable warping function.
 *
 * Each warp maps a scalar (or integer level) to a vector in ℝ^{d_out}.
 */
class LIBKRIGING_EXPORT IWarp {
 public:
  virtual ~IWarp() = default;

  /// Output dimensionality of this warp
  virtual arma::uword output_dim() const = 0;

  /// Number of learnable parameters
  virtual arma::uword n_params() const = 0;

  /// Get parameters as a flat vector
  virtual arma::vec get_params() const = 0;

  /// Set parameters from a flat vector
  virtual void set_params(const arma::vec& p) = 0;

  /// Forward:  warp a column of n scalar values → (n × d_out) matrix
  virtual arma::mat forward(const arma::vec& x) const = 0;

  /// Analytical derivative ∂φ/∂x at a single scalar input value → (d_out)-vector.
  /// For discrete warps (Embedding, Ordinal) returns zeros.
  virtual arma::vec deriv_input(double x_val) const = 0;

  /// Gradient of the output w.r.t. the parameters (for a batch)
  /// Given dL/dΦ (n × d_out), returns dL/d(params)
  virtual arma::vec backward(const arma::vec& x, const arma::mat& dL_dPhi) const = 0;

  /// Human-readable description
  virtual std::string describe() const = 0;

  /// Deep copy
  virtual std::unique_ptr<IWarp> clone() const = 0;

  /// Inform the warp of the training-input range [lo, hi] of its variable.
  /// Warps whose parametrisation is tied to a fixed reference domain
  /// (currently only Knots, defined on [0, 1]) override this to map inputs
  /// into that domain before warping; all other warps ignore it.
  /// Called by WarpKriging at fit / refit / load time.
  virtual void set_input_range(double /*lo*/, double /*hi*/) {}

  /// Box constraints on the learnable parameters, in the same layout as
  /// get_params(): lo(i) <= p(i) <= hi(i), ±infinity meaning unbounded.
  /// Applied by the fit optimisers (L-BFGS-B bounds, projected Adam steps).
  /// Default: all parameters unbounded.
  virtual void param_bounds(arma::vec& lo, arma::vec& hi) const {
    lo.set_size(n_params());
    hi.set_size(n_params());
    lo.fill(-arma::datum::inf);
    hi.fill(arma::datum::inf);
  }

  /// Whether the fit guards this warp against collapsing its training inputs
  /// (see WarpKriging::collapse_penalty). Meant for monotone 1D warps of a
  /// continuous variable, whose parameters can squeeze a whole sub-range of
  /// the training inputs onto (numerically) a single point. Default: false.
  virtual bool collapse_guard() const { return false; }
};

// --- Concrete warp implementations ----------------------------------------

class LIBKRIGING_EXPORT WarpNone final : public IWarp {
 public:
  arma::uword output_dim() const override { return 1; }
  arma::uword n_params() const override { return 0; }
  arma::vec get_params() const override { return {}; }
  void set_params(const arma::vec&) override {}
  arma::mat forward(const arma::vec& x) const override;
  arma::vec deriv_input(double x_val) const override;
  arma::vec backward(const arma::vec& x, const arma::mat& dL_dPhi) const override;
  std::string describe() const override { return "None (identity)"; }
  std::unique_ptr<IWarp> clone() const override { return std::make_unique<WarpNone>(); }
};

class LIBKRIGING_EXPORT WarpAffine final : public IWarp {
 public:
  WarpAffine();
  arma::uword output_dim() const override { return 1; }
  arma::uword n_params() const override { return 2; }
  arma::vec get_params() const override;
  void set_params(const arma::vec& p) override;
  arma::mat forward(const arma::vec& x) const override;
  arma::vec deriv_input(double x_val) const override;
  arma::vec backward(const arma::vec& x, const arma::mat& dL_dPhi) const override;
  std::string describe() const override;
  std::unique_ptr<IWarp> clone() const override;

 private:
  double m_a = 1.0, m_b = 0.0;
};

class LIBKRIGING_EXPORT WarpBoxCox final : public IWarp {
 public:
  WarpBoxCox();
  arma::uword output_dim() const override { return 1; }
  arma::uword n_params() const override { return 1; }
  arma::vec get_params() const override;
  void set_params(const arma::vec& p) override;
  arma::mat forward(const arma::vec& x) const override;
  arma::vec deriv_input(double x_val) const override;
  arma::vec backward(const arma::vec& x, const arma::mat& dL_dPhi) const override;
  std::string describe() const override;
  std::unique_ptr<IWarp> clone() const override;
  bool collapse_guard() const override { return true; }

  /// Affinely map inputs from [lo, hi] onto (0, 1] before the Box-Cox
  /// transform, which requires x > 0. The default range [0, 1] reproduces the
  /// historical  u = max(x, 1e-10)  exactly; any other input scale — negatives
  /// included — now lands in that same well-posed interval instead of
  /// collapsing onto the positivity floor. Below lo the warp extends linearly
  /// from its value at the floor with its mean slope over [lo, hi].
  void set_input_range(double lo, double hi) override;

 private:
  double m_lambda = 1.0;  ///< stored as unconstrained (real line)
  double m_xlo = 0.0;     ///< lower end of the variable's training range
  double m_xhi = 1.0;     ///< upper end of the variable's training range
  double to_pos(double x) const;
};

class LIBKRIGING_EXPORT WarpKumaraswamy final : public IWarp {
 public:
  WarpKumaraswamy();
  arma::uword output_dim() const override { return 1; }
  arma::uword n_params() const override { return 2; }
  arma::vec get_params() const override;
  void set_params(const arma::vec& p) override;
  arma::mat forward(const arma::vec& x) const override;
  arma::vec deriv_input(double x_val) const override;
  arma::vec backward(const arma::vec& x, const arma::mat& dL_dPhi) const override;
  std::string describe() const override;
  std::unique_ptr<IWarp> clone() const override;
  bool collapse_guard() const override { return true; }

  /// Map inputs from [lo, hi] onto (0, 1) before the Kumaraswamy CDF, which is
  /// a distribution on the unit interval; without this, inputs on any other
  /// scale are all clamped to the (0, 1) boundary. Default: identity on [0, 1].
  /// Beyond [lo, hi] the warp extends linearly with slope 1 in u (its mean
  /// slope), so inputs outside the training range stay distinct.
  void set_input_range(double lo, double hi) override;

  /// log a, log b in [-log(kMaxShape), log(kMaxShape)]: beyond that the CDF
  /// squeezes most of the unit interval onto a single point, a degenerate
  /// maximum of the likelihood (inputs collapsed together, see #406).
  void param_bounds(arma::vec& lo, arma::vec& hi) const override;
  static constexpr double kMaxShape = 3.0;

 private:
  double m_log_a = 0.0, m_log_b = 0.0;  ///< a,b > 0 via exp()
  double m_xlo = 0.0;                   ///< lower end of the variable's training range
  double m_xhi = 1.0;                   ///< upper end of the variable's training range
  double to_unit(double x) const;
};

class LIBKRIGING_EXPORT WarpNeuralMono final : public IWarp {
 public:
  explicit WarpNeuralMono(arma::uword n_hidden = 8, uint64_t seed = 42);
  arma::uword output_dim() const override { return 1; }
  arma::uword n_params() const override;
  arma::vec get_params() const override;
  void set_params(const arma::vec& p) override;
  arma::mat forward(const arma::vec& x) const override;
  arma::vec deriv_input(double x_val) const override;
  arma::vec backward(const arma::vec& x, const arma::mat& dL_dPhi) const override;
  std::string describe() const override;
  std::unique_ptr<IWarp> clone() const override;
  bool collapse_guard() const override { return true; }

  /// Affinely map inputs from [lo, hi] onto [0, 1] before the network. The
  /// weight init and softplus assume O(1) inputs; on a wider scale the fit
  /// diverges or the Cholesky fails. Default: identity on [0, 1]. No clamp,
  /// so predictions extrapolate smoothly outside the training range.
  void set_input_range(double lo, double hi) override;

 private:
  arma::uword m_H;
  // Architecture:  x → |W1| x + b1 → softplus → |W2| h + b2
  // Positive weights enforced via exp(raw_W)
  arma::vec m_raw_W1;  ///< (H)   weights layer 1 (unconstrained)
  arma::vec m_b1;      ///< (H)   bias layer 1
  arma::vec m_raw_W2;  ///< (H)   weights layer 2 (unconstrained)
  double m_b2 = 0.0;   ///< scalar bias layer 2
  double m_xlo = 0.0;  ///< lower end of the variable's training range
  double m_xhi = 1.0;  ///< upper end of the variable's training range
  double to_scaled(double x) const;
};

/**
 * @brief MLP warping: unconstrained multi-layer perceptron.
 *
 * Maps a scalar x ∈ ℝ to a vector φ(x) ∈ ℝ^{d_out} via:
 *
 *     x → [Linear → activation]×L → Linear → φ(x)
 *
 * Unlike NeuralMono:
 *   - NOT constrained to be monotone (free weights)
 *   - Supports multi-dimensional output (d_out > 1)
 *   - Configurable depth and activation
 *
 * This is the most expressive warping and subsumes all continuous
 * warps (Affine, BoxCox, Kumaraswamy, NeuralMono) as special cases.
 * Use when you have enough data to afford the extra parameters.
 */
class LIBKRIGING_EXPORT WarpMLP final : public IWarp {
 public:
  /// Supported activation functions
  enum class Act { ReLU, SELU, Tanh, Sigmoid, ELU };

  /**
   * @param hidden_dims  sizes of hidden layers, e.g. {16, 8}
   * @param d_out        output dimensionality
   * @param activation   activation function for hidden layers
   * @param seed         random seed for weight initialisation
   */
  WarpMLP(const std::vector<arma::uword>& hidden_dims,
          arma::uword d_out = 2,
          Act activation = Act::SELU,
          uint64_t seed = 42);

  arma::uword output_dim() const override { return m_d_out; }
  arma::uword n_params() const override { return m_n_params; }
  arma::vec get_params() const override;
  void set_params(const arma::vec& p) override;
  arma::mat forward(const arma::vec& x) const override;
  arma::vec deriv_input(double x_val) const override;
  arma::vec backward(const arma::vec& x, const arma::mat& dL_dPhi) const override;
  std::string describe() const override;
  std::unique_ptr<IWarp> clone() const override;

  /// Affinely map inputs from [lo, hi] onto [0, 1] before the network (the
  /// weight init and activations assume O(1) inputs). Default: identity on
  /// [0, 1]. No clamp, so predictions extrapolate smoothly.
  void set_input_range(double lo, double hi) override;

  /// Parse activation name from string
  static Act parse_act(const std::string& s);

  /// Activation functions (public for use by WarpMLPJoint)
  static arma::mat apply_act(const arma::mat& Z, Act act);
  static arma::mat act_deriv(const arma::mat& Z, Act act);

 private:
  arma::uword m_d_out;
  arma::uword m_n_params = 0;
  Act m_act;

  std::vector<arma::mat> m_W;
  std::vector<arma::vec> m_b;
  double m_xlo = 0.0;  ///< lower end of the variable's training range
  double m_xhi = 1.0;  ///< upper end of the variable's training range

  void count_params();
  double to_scaled(double x) const;
};

/**
 * @brief Joint MLP: takes the FULL input vector x ∈ ℝ^d and maps to ℝ^{d_out}.
 *
 * This is NOT an IWarp (which is per-variable). It is used when the
 * warping spec is "mlp_joint(…)", replacing all per-variable warps.
 *
 * Subsumes NeuralKernelKriging: the entire input space is transformed
 * jointly, allowing the network to learn cross-variable interactions.
 *
 *     Φ(x) = MLP(x₁, x₂, …, xₐ) ∈ ℝ^{d_out}
 */
class LIBKRIGING_EXPORT WarpMLPJoint {
 public:
  using Act = WarpMLP::Act;

  WarpMLPJoint(arma::uword d_in,
               const std::vector<arma::uword>& hidden_dims,
               arma::uword d_out = 2,
               Act activation = Act::SELU,
               uint64_t seed = 42);

  arma::uword input_dim() const { return m_d_in; }
  arma::uword output_dim() const { return m_d_out; }
  arma::uword n_params() const { return m_n_params; }

  arma::vec get_params() const;
  void set_params(const arma::vec& p);

  /// Forward: X (n × d_in) → Φ (n × d_out)
  arma::mat forward(const arma::mat& X) const;

  /// Backward: given dL/dΦ (n × d_out), compute dL/d(params)
  arma::vec backward(const arma::mat& X, const arma::mat& dL_dPhi) const;

  /// Analytical Jacobian ∂Φ/∂x for a single input row → (d_out × d_in)
  arma::mat jacobian_input(const arma::rowvec& x) const;

  std::string describe() const;

  /// Deep copy
  std::unique_ptr<WarpMLPJoint> clone() const;

  /// Affinely map each input column from [lo_j, hi_j] onto [0, 1] before the
  /// network (Kaiming/Glorot init + activations assume O(1) inputs). lo/hi are
  /// (1 × d_in) row vectors. Default: identity on [0, 1]. No clamp, so
  /// predictions extrapolate smoothly.
  void set_input_ranges(const arma::rowvec& lo, const arma::rowvec& hi);

 private:
  arma::uword m_d_in, m_d_out, m_n_params = 0;
  Act m_act;
  std::vector<arma::mat> m_W;
  std::vector<arma::vec> m_b;
  arma::rowvec m_xlo;  ///< (1 × d_in) lower end of each variable's training range
  arma::rowvec m_xhi;  ///< (1 × d_in) upper end of each variable's training range
  void count_params();
  arma::mat to_scaled(const arma::mat& X) const;
};

class LIBKRIGING_EXPORT WarpEmbedding final : public IWarp {
 public:
  WarpEmbedding(arma::uword n_levels, arma::uword embed_dim, uint64_t seed = 42);
  arma::uword output_dim() const override { return m_embed_dim; }
  arma::uword n_params() const override;
  arma::vec get_params() const override;
  void set_params(const arma::vec& p) override;
  arma::mat forward(const arma::vec& x) const override;
  arma::vec deriv_input(double x_val) const override;
  arma::vec backward(const arma::vec& x, const arma::mat& dL_dPhi) const override;
  std::string describe() const override;
  std::unique_ptr<IWarp> clone() const override;

 private:
  arma::uword m_n_levels;
  arma::uword m_embed_dim;
  arma::mat m_E;  ///< embedding matrix (n_levels × embed_dim)
};

class LIBKRIGING_EXPORT WarpOrdinal final : public IWarp {
 public:
  explicit WarpOrdinal(arma::uword n_levels, uint64_t seed = 42);
  arma::uword output_dim() const override { return 1; }
  arma::uword n_params() const override;
  arma::vec get_params() const override;
  void set_params(const arma::vec& p) override;
  arma::mat forward(const arma::vec& x) const override;
  arma::vec deriv_input(double x_val) const override;
  arma::vec backward(const arma::vec& x, const arma::mat& dL_dPhi) const override;
  std::string describe() const override;
  std::unique_ptr<IWarp> clone() const override;

 private:
  arma::uword m_n_levels;
  arma::vec m_raw_gaps;  ///< (L-1) unconstrained; actual gaps = exp(raw)
};

/**
 * @brief Piecewise-linear monotone warping with K interior knots (Xiong et al. 2007).
 *
 * The input domain (after normalization to [0,1]) is partitioned by breakpoints
 *   0 = t₀ < t₁ < … < t_K < t_{K+1} = 1
 * into K+1 intervals.  Each interval carries a positive slope sₖ = exp(rₖ),
 * where rₖ is the unconstrained learnable parameter.  The warp is:
 *
 *   w(x) = Σ_{j<k} sⱼ·(t_{j+1}−tⱼ)  +  sₖ·(x−tₖ),   for x ∈ [tₖ, t_{k+1})
 *
 * Initialization: rₖ = 0 for all k, so all slopes = 1 (identity-like).
 *
 * n_params() = K+1  (log-slopes).
 *
 * Reference:
 *   Xiong, Y., Chen, W., Apley, D. & Ding, X. (2007).
 *   "A non-stationary covariance-based Kriging method for metamodelling
 *   in engineering design." Int. J. Numer. Meth. Engng, 71(6), 733–756.
 *   (Also implemented in DiceKriging via the `knots` argument.)
 */
class LIBKRIGING_EXPORT WarpKnots final : public IWarp {
 public:
  /**
   * @param n_knots        number of interior knots K  (K ≥ 1)
   * @param knot_positions optional explicit positions in (0,1); must have n_knots elements
   *                       and be strictly increasing.  Empty → uniform spacing.
   */
  explicit WarpKnots(arma::uword n_knots = 3, const std::vector<double>& knot_positions = {});

  arma::uword output_dim() const override { return 1; }
  arma::uword n_params() const override { return m_K + 1; }
  arma::vec get_params() const override;
  void set_params(const arma::vec& p) override;
  arma::mat forward(const arma::vec& x) const override;
  arma::vec deriv_input(double x_val) const override;
  arma::vec backward(const arma::vec& x, const arma::mat& dL_dPhi) const override;
  std::string describe() const override;
  std::unique_ptr<IWarp> clone() const override;
  bool collapse_guard() const override { return true; }

  /// Map inputs from [lo, hi] onto the reference domain [0, 1] before warping.
  /// Xiong et al. (2007) define the piecewise-linear warp on the unit
  /// interval; without this, inputs on their native scale are all clamped to
  /// the [0, 1] boundary and the warp collapses. Defaults to the identity
  /// map (lo = 0, hi = 1) so models fit on [0, 1] inputs are unaffected.
  /// Beyond [lo, hi] the first / last interval extends linearly with its slope.
  void set_input_range(double lo, double hi) override;

 private:
  arma::uword m_K;               ///< number of interior knots
  std::vector<double> m_breaks;  ///< K+2 breakpoints (including 0 and 1)
  arma::vec m_log_slopes;        ///< K+1 unconstrained log-slopes
  double m_xlo = 0.0;            ///< lower end of the variable's training range
  double m_xhi = 1.0;            ///< upper end of the variable's training range

  /// Affinely map a raw input value into the reference domain [0, 1] (not clamped).
  double to_unit(double x) const;

  /// Find the interval index k such that m_breaks[k] <= x < m_breaks[k+1]
  arma::uword find_interval(double x) const;
};

// =========================================================================
//  Supported base kernels
// =========================================================================

enum class WarpBaseKernel { Gauss, Matern32, Matern52, Exp };

// =========================================================================
//  WarpKriging  —  main class
// =========================================================================

/**
 * @brief Kriging model with per-variable input warping.
 *
 * Model:
 *    y(x) = f(x)^T β  +  ζ(x)
 *
 * where ζ is a zero-mean GP with covariance
 *    Cov[ζ(x), ζ(x')] = σ² · k_base(Φ(x), Φ(x') ; θ)
 *
 * Φ(x) = [ w_1(x_1) , w_2(x_2) , … , w_d(x_d) ] is the concatenation
 * of per-variable warpings.
 *
 * Public interface mirrors libKriging::Kriging.
 */
class WarpKriging : protected KrigingImpl {
 public:
  using Parameters = WarpKrigingParameters;

  // -----------------------------------------------------------------------
  //  Construction
  // -----------------------------------------------------------------------

  /**
   * @brief Construct with warping specification per variable (strings).
   * @param warping   vector of warp spec strings, one per input dimension
   *                  e.g. {"kumaraswamy", "categorical(5,2)", "none"}
   * @param kernel    base kernel: "gauss", "matern3_2", "matern5_2", "exp"
   */
  LIBKRIGING_EXPORT WarpKriging(const std::vector<std::string>& warping, const std::string& kernel = "gauss");

  WarpKriging(WarpKriging&&) noexcept = default;
  WarpKriging& operator=(WarpKriging&&) noexcept = default;
  WarpKriging(const WarpKriging&) = delete;
  WarpKriging& operator=(const WarpKriging&) = delete;
  /// Deep copy: the same model (data, warps and their parameters, theta, sigma2, settings,
  /// fitted state), unlike clone_for_thread() which keeps only what a fit needs.
  LIBKRIGING_EXPORT WarpKriging(const WarpKriging& other, ExplicitCopySpecifier);

  /**
   * @brief Full constructor with string warping and immediate fitting.
   */
  LIBKRIGING_EXPORT WarpKriging(const arma::vec& y,
                                const arma::mat& X,
                                const std::vector<std::string>& warping,
                                const std::string& kernel,
                                const Trend::RegressionModel& regmodel = Trend::RegressionModel::Constant,
                                bool normalize = false,
                                const std::string& optim = "BFGS",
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
                             const std::string& optim = "BFGS",
                             const std::string& objective = "LL",
                             const std::map<std::string, std::string>& parameters = {},
                             const std::string& method = "exact");

  /// Typed-parameters overload: lets callers seed θ / warp params / noise.
  /// @param tuning optional string knobs ("adam_lr", "max_iter_adam",
  ///        "max_iter_bfgs", "calibration_folds"), applied before
  ///        optimisation. This lets a caller
  ///        pass both typed seeds and optimiser knobs in a single fit() call.
  /// @param method covariance evaluation: only "exact" is implemented for
  ///        WarpKriging (the API matches Kriging::fit); others raise.
  LIBKRIGING_EXPORT void fit(const arma::vec& y,
                             const arma::mat& X,
                             const Trend::RegressionModel& regmodel,
                             bool normalize,
                             const std::string& optim,
                             const std::string& objective,
                             const Parameters& parameters,
                             const std::map<std::string, std::string>& tuning = {},
                             const std::string& method = "exact");

  // -----------------------------------------------------------------------
  //  Prediction
  // -----------------------------------------------------------------------

  LIBKRIGING_EXPORT std::tuple<arma::vec, arma::vec, arma::mat, arma::mat, arma::mat> predict(const arma::mat& X_n,
                                                                                              bool return_stdev = true,
                                                                                              bool return_cov = false,
                                                                                              bool return_deriv
                                                                                              = false) const;

  /** Prediction with an explicit method: "exact" (predict above) or
   * "iterative" / "iterative(rank)" (matrix-free conjugate gradient on the
   * warped inputs, no use of the stored factorization; CG budget,
   * preconditioner rank and cg_tol from the spec, as Kriging::predict). The
   * iterative method returns mean / stdev only (return_cov / return_deriv
   * raise) and needs a model without per-point noise. */
  LIBKRIGING_EXPORT std::tuple<arma::vec, arma::vec, arma::mat, arma::mat, arma::mat>
  predict(const arma::mat& X_n, bool return_stdev, bool return_cov, bool return_deriv, const std::string& method) const;

  // -----------------------------------------------------------------------
  //  Simulation
  // -----------------------------------------------------------------------

  /** Draw observed trajectories of kriging at given points X_n.
   * @param with_noise   optional per-point observation noise VARIANCE in raw
   *                     y-space (like fit's Parameters::noise and update's
   *                     noise_u): length n_n, or length 1 for a common noise,
   *                     or empty for noiseless sampling. Independent of
   *                     m_noise. N(0, with_noise) noise is added to the
   *                     simulated latent process (as Kriging::simulate);
   *                     negative/NaN values raise std::invalid_argument. With
   *                     will_update=true, update_simulate adds fresh
   *                     N(0, with_noise) draws to its result again.
   */
  LIBKRIGING_EXPORT arma::mat simulate(int nsim,
                                       int seed,
                                       const arma::mat& X_n,
                                       bool will_update = false,
                                       const arma::vec& with_noise = {});

  /** Temporary assimilate new conditional data points to already conditioned (X,y), then re-simulate to previous X_n
   * @param y_u is n length column vector of new output
   * @param X_u is n*d matrix of new input
   * @param noise_u optional per-point noise variance at update points (length
   *                n_u). Required when the model was fit with noise (empty:
   *                std::invalid_argument, before any change); otherwise
   *                must be empty (treated as zero). Influences how the update
   *                points condition the GP.
   * @return matrix of simulated output (for X_n given previously)
   * fit() and update() drop the last simulate(..., will_update=true): this
   * then raises std::runtime_error ("No previous simulation data available").
   */
  LIBKRIGING_EXPORT arma::mat update_simulate(const arma::vec& y_u,
                                              const arma::mat& X_u,
                                              const arma::vec& noise_u = {});

  // -----------------------------------------------------------------------
  //  Update
  // -----------------------------------------------------------------------

  /** Add new conditional data points to previous (X, y).
   * @param noise_u optional per-point noise variance for update points (length
   *                n_u). Required when the model was fit with noise (empty:
   *                std::invalid_argument, before any change).
   */
  LIBKRIGING_EXPORT void update(const arma::vec& y_u,
                                const arma::mat& X_u,
                                const bool refit = true,
                                const arma::vec& noise_u = {});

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

  const arma::mat& X() const { return m_X_raw; }
  const arma::rowvec& centerX() const { return m_centerX; }
  const arma::rowvec& scaleX() const { return m_scaleX; }
  const arma::vec& y() const { return m_y; }
  const double& centerY() const { return m_centerY; }
  const double& scaleY() const { return m_scaleY; }
  const bool& normalize() const { return m_normalize; }
  const Trend::RegressionModel& regmodel() const { return m_regmodel; }
  const arma::mat& F() const { return m_F; }
  const arma::mat& T() const { return m_T; }
  const arma::mat& M() const { return m_M; }
  const arma::vec& z() const { return m_z; }
  const arma::vec& beta() const { return m_beta; }
  std::string kernel() const { return m_covType; }
  arma::vec theta() const { return m_theta; }
  double sigma2() const { return m_sigma2; }
  /// Calibration factor of the predictive variance (1 when not calibrated):
  /// predict/simulate use σ² · var_scale(), while sigma2() stays the maximum
  /// likelihood estimate (see the "calibration_folds" tuning knob, #407).
  double var_scale() const { return m_var_scale; }
  const arma::vec& noise() const { return m_noise; }
  bool is_fitted() const { return m_fitted; }
  arma::uword feature_dim() const { return m_feature_dim; }
  const std::vector<WarpSpec>& warping() const { return m_warp_specs; }

  // Re-expose the fit-configuration getters from the (protected) base so that
  // WarpKriging carries the same accessor surface as Kriging.
  using KrigingImpl::method;
  using KrigingImpl::objective;
  using KrigingImpl::optim;
  /// Diagonal jitter of the search (fit, logLikelihood) and of the committed
  /// model (predict / simulate / update), as Kriging (docs/dev/CholJitter.md)
  using KrigingImpl::chol_jitter;
  double model_chol_jitter() const { return m_model_chol_jitter; }

  /// Get warping specs as a vector of strings
  std::vector<std::string> warping_strings() const {
    std::vector<std::string> result;
    for (const auto& s : m_warp_specs)
      result.push_back(s.to_string());
    return result;
  }

  /// Access a specific warp function (e.g. to inspect embeddings)
  const IWarp& warp(arma::uword dim) const { return *m_warps[dim]; }

  /// Access the joint MLP warp (only valid when constructed with mlp_joint spec).
  const WarpMLPJoint* joint_warp() const { return m_joint_warp.get(); }

  /// Packed warp parameters (optimiser layout, see pack_warp_params).
  LIBKRIGING_EXPORT arma::vec warp_params() const;

  /** Covariance matrix sigma2 * k(Phi(x), Phi(x')) between two sets of raw
   * input points. Applies the same normalization and warping as predict.
   * Mirrors KrigingImpl::covMat for the warped-kernel case. */
  LIBKRIGING_EXPORT arma::mat covMat(const arma::mat& X1, const arma::mat& X2) const;

  /** Dump current WarpKriging object into a file */
  LIBKRIGING_EXPORT void save(const std::string filename) const;

  /** Load a new WarpKriging object from a file */
  LIBKRIGING_EXPORT static WarpKriging load(const std::string filename);

  /// Deep copy — preserves all fitted parameters (theta, sigma2, beta, warp params)
  LIBKRIGING_EXPORT WarpKriging clone_for_thread() const;

  /// Re-tie the (domain-bounded / neural) warps to the per-column range of an
  /// external reference design and rebuild the GP cache at the fixed
  /// hyper-parameters. NestedKriging calls this so all warped submodels, which
  /// already share (theta, warp_params), also share one input-range
  /// calibration and thus one Φ map. No-op on an unfitted model.
  LIBKRIGING_EXPORT void recalibrate_warps(const arma::mat& X_ref);

 private:
  // ---- data ---------------------------------------------------------------
  // m_y, m_X (Φ-space), m_dX (pairwise diffs), m_centerX/Y, m_scaleX/Y,
  // m_normalize, m_regmodel, m_F, m_beta, m_theta, m_sigma2 are all inherited
  // from KrigingImpl. Under Option A, m_X holds the warped Φ(X_normalized)
  // and m_dX holds the per-feature pairwise differences in Φ-space.
  arma::mat m_X_raw;  ///< original (un-warped, un-normalized) design

  // ---- warping ------------------------------------------------------------
  std::vector<WarpSpec> m_warp_specs;
  std::vector<std::unique_ptr<IWarp>> m_warps;  ///< per-variable (empty for joint)
  arma::uword m_feature_dim = 0;
  bool m_is_joint = false;                     ///< true when warping = mlp_joint(...)
  std::unique_ptr<WarpMLPJoint> m_joint_warp;  ///< instantiated at fit() time (needs d_in)

  // ---- normalisation ------------------------------------------------------
  // Per-variable normalisation (only continuous variables)
  std::vector<bool> m_is_continuous;

  // ---- kernel + hyper-params -----------------------------------------------
  // m_covType, _Cov, _DlnCovDtheta, _DlnCovDx inherited from KrigingImpl.
  WarpBaseKernel m_base_kernel = WarpBaseKernel::Gauss;
  void make_Cov(const std::string& kernel);
  // m_noise inherited from KrigingImpl (empty when no per-point noise).

  // ---- WKModel (alias for KrigingImpl::KModel) ----------------------------
 public:
  using WKModel = KrigingImpl::KModel;
  WKModel make_Model(const arma::vec& theta, double sigma2 = 1.0) const;
  void populate_Model(WKModel& m, const arma::vec& theta, double sigma2 = 1.0) const;

 private:
  // ---- GP cache -----------------------------------------------------------
  // m_R, m_T, m_M, m_circ, m_z, m_Rinv inherited from KrigingImpl.

  // ---- Simulation cached data (WarpKriging-specific) -----------------------
  // All standard lastsim_*/lastsimup_* caches live in the KrigingImpl base.
  // WarpKriging only needs the two fields below that the base does not carry.
  arma::vec lastsim_with_noise;  ///< per-point sampling noise variance cached from simulate()
  arma::vec lastsimup_noise_u;   ///< normalized per-point noise at update points (for cache check)
  /// KrigingImpl::clear_simulate_state plus the two members above (fit/update)
  void clear_simulate_state();

  // MLPKriging is a thin facade that needs access to private members for save/load.
  friend class MLPKriging;
  // NestedKriging embeds its warped submodels in its own save file.
  friend class ::NestedKriging;

  // WarpKrigingPerWarpTest's "warp-parameter gradient vs FD" regression test
  // needs to drive the cache directly (pack/unpack_warp_params, refresh_cache,
  // concentrated_ll, warp_gradient). A `friend` declaration is used here
  // (rather than a `#define private public` include trick) because MSVC
  // encodes the access specifier (public/protected/private) in a member
  // function's decorated (mangled) name: a TU that sees these members as
  // "public" (via the macro trick) emits calls to a different decorated
  // name than the one actually exported by the library (compiled with the
  // real, private, header), causing LNK2019 unresolved-external errors on
  // Windows only (GCC/Clang on Linux/macOS do not encode access in the
  // mangled name, so the macro trick happened to work there).
  friend void check_warp_param_grad_vs_fd(const std::string& warp_spec);

  // Helpers used by save()/load() and delegated to by MLPKriging::save()/load().
  void dump_to_json(nlohmann::json& j) const;
  void load_from_json(const nlohmann::json& j);

  double m_logdet = 0.0;

  // Diagonal jitter (docs/dev/CholJitter.md): m_chol_jitter (base) is
  // the search's; m_model_chol_jitter the committed model's, 0: exact
  // (committed_chol_jitter);
  // m_cache_jitter the one of the current cache (m_T, m_sigma2, m_logdet):
  // the search's while optimizing, the committed one otherwise.
  double m_model_chol_jitter = 0.0;
  double m_cache_jitter = 0.0;
  // Optimized objective (search jitter) at the committed parameters, what
  // logLikelihood() returns; NaN: not kept (update(refit = false)),
  // logLikelihood() re-evaluates it (logLikelihoodFun(theta())).
  double m_objective_ll = arma::datum::nan;
  /// m_model_chol_jitter from the warpings (fit / load)
  double committed_chol_jitter() const;
  /// After an optimization (cache at the search jitter): keep the objective
  /// for logLikelihood(), then rebuild the cache with m_model_chol_jitter.
  void commit_model_chol_jitter();

  bool m_fitted = false;

  // ---- optimiser ----------------------------------------------------------
  // 0 = automatic: 100 for the inner θ L-BFGS of "BFGS+Adam", and for the
  // joint "BFGS" a budget growing with the number of per-variable warp
  // parameters, or Optim::max_iteration per call for a joint MLP (see
  // joint_bfgs_max_iter()). A positive value is used as-is for both.
  arma::uword m_max_iter_bfgs = 0;
  // Adam phase of "BFGS+Adam": with bias correction each step moves a warp
  // parameter by about adam_lr, so max_iter_adam * adam_lr bounds how far the
  // warp can travel (the former 10 x 1e-3 left it at its initialisation).
  // The loop stops early once the likelihood stalls (see run_adam_bfgs).
  arma::uword m_max_iter_adam = 200;
  double m_adam_lr = 3e-2;
  // K-fold calibration of the predictive variance of a joint MLP warp (#407):
  // number of folds (0 disables, other warpings are never calibrated), and
  // the resulting factor applied to σ² by predict/simulate.
  arma::uword m_calibration_folds = 5;  // #467 (T8 D4 revised: 3, back to 5 with the BFGS4 default)
  double m_var_scale = 1.0;
  // Starting point (θ, warp params) of the optimiser start that gave the fit:
  // the calibration refits each fold from there.
  arma::vec m_start_theta;
  arma::vec m_start_warp_params;

  // ---- private helpers ----------------------------------------------------
  static WarpBaseKernel parse_kernel(const std::string& name);
  std::unique_ptr<IWarp> make_warp(const WarpSpec& spec) const;
  void build_warps();
  /// Push the per-variable training-input range into each warp (see
  /// IWarp::set_input_range). Called after normalise_data() at fit / refit
  /// time and at the end of load_from_json(). The overload calibrates from an
  /// explicit (already-normalised) design instead of m_X_raw.
  void calibrate_warps();
  void calibrate_warps(const arma::mat& Xn);

  /// Validate that discrete (categorical/ordinal) columns of X contain only
  /// non-negative integers in [0, n_levels).  Called from fit/predict/simulate/update.
  void validate_discrete_columns(const arma::mat& X, const std::string& caller) const;

  arma::mat build_trend_matrix(const arma::mat& X) const;
  arma::mat apply_warping(const arma::mat& X) const;

  /// Instantiate m_joint_warp for the given input dimension (no-op if already set).
  void ensure_joint_warp(arma::uword d_in);
  // Iteration budget of the joint (warp params + θ) L-BFGS-B.
  unsigned int joint_bfgs_max_iter(arma::uword n_total) const;
  // K-fold cross-validated calibration of the predictive variance (sets
  // m_var_scale); only for a joint MLP warp fitted without noise.
  void calibrate_variance();
  // Freshly drawn warp parameters (MLP weights re-initialised with `seed`,
  // other warps kept at their current values), used as multistart seeds.
  arma::vec random_warp_params(uint64_t seed) const;

  // ---- Correlation matrix (σ²=1) -----------------------------------------
  /// Build cross-correlation  r(Φ_new, Φ_train)  →  (m × n)
  arma::mat build_Rcross(const arma::mat& Phi_new, const arma::mat& Phi_train) const;

  // ---- Concentrated profile log-likelihood --------------------------------
  //
  //  σ̂² and β̂ are computed analytically from R(θ) and y:
  //    β̂ = (F^T R⁻¹ F)⁻¹ F^T R⁻¹ y
  //    σ̂² = (y - Fβ̂)^T R⁻¹ (y - Fβ̂) / n
  //    LL_conc(θ) = -n/2 [1 + log(2π) + log(σ̂²)] - ½ log|R|
  //

  /// Refresh all cached quantities (Φ, R, Cholesky, β̂, σ̂², α) from
  /// the current warp params and θ.
  /// Exported (despite being private) so that WarpKrigingPerWarpTest's
  /// "warp-parameter gradient vs FD" regression test can drive the cache
  /// directly -- see the `friend` declaration above and that test for
  /// rationale.
  LIBKRIGING_EXPORT void refresh_cache();
  /// Like refresh_cache but skips recomputing Φ (use when only θ changed).
  LIBKRIGING_EXPORT void refresh_cache_theta_only();
  void normalise_data();

  /// Compute concentrated LL from current cache
  LIBKRIGING_EXPORT double concentrated_ll() const;

  // ---- Analytical gradient ∂LL/∂θ ----------------------------------------
  /// Build matrix ∂R/∂θ_k  (n×n)  for the k-th range parameter
  arma::mat build_dR_dtheta_k(const arma::mat& Phi, arma::uword k) const;

  /// Compute concentrated LL and its gradient w.r.t. log(θ)
  std::pair<double, arma::vec> concentrated_ll_and_grad_theta() const;

  // ---- Gradient ∂LL/∂(warp params) via backprop through kernel ------------
  LIBKRIGING_EXPORT arma::mat dK_dPhi(const arma::mat& Phi, const arma::mat& dL_dR) const;
  LIBKRIGING_EXPORT arma::vec warp_gradient() const;

  // ---- Warp param packing (θ is NOT in here — optimised separately) ------
  arma::uword total_warp_params() const;
  LIBKRIGING_EXPORT arma::vec pack_warp_params() const;
  LIBKRIGING_EXPORT void unpack_warp_params(const arma::vec& w);
  /// Packed box constraints of the warp params (IWarp::param_bounds).
  void warp_param_bounds(arma::vec& lo, arma::vec& hi) const;
  /// Penalty (≥ 0, to subtract from the LL in the fit objective) against
  /// warps collapsing their training inputs, and its gradient w.r.t. the
  /// packed warp params. Uses the cached training features m_X.
  LIBKRIGING_EXPORT std::pair<double, arma::vec> collapse_penalty() const;

  // ---- Optimisation -------------------------------------------------------
  //
  //  Bi-level strategy:
  //    Outer loop: Adam on warp params
  //      Inner loop: L-BFGS on log(θ) with analytical gradient
  //        σ̂² and β̂ concentrated out (computed analytically)
  //

  /// Joint optimisation (bi-level Adam+BFGS or joint L-BFGS-B)
  void optimise_joint(const std::string& method);

  /// Internal: initialise from pre-parsed WarpSpecs
  void init_from_specs(const std::vector<WarpSpec>& specs, const std::string& kernel);
};

}  // namespace libKriging

#endif  // LIBKRIGING_WARP_KRIGING_HPP
