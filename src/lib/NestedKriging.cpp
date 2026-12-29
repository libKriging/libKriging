#include "libKriging/NestedKriging.hpp"

#include "libKriging/LinearAlgebra.hpp"

#include "libKriging/utils/jsonutils.hpp"
#include "libKriging/utils/nlohmann/json.hpp"
#include "libKriging/utils/utils.hpp"

#include "OmpLoops.hpp"
#include "ParallelFor.hpp"
#include "ThreadBudget.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

// =============================================================================
// static helpers
// =============================================================================

NestedKriging::Aggregation NestedKriging::aggregationFromString(const std::string& s) {
  if (s == "PoE")
    return Aggregation::PoE;
  if (s == "gPoE")
    return Aggregation::gPoE;
  if (s == "BCM")
    return Aggregation::BCM;
  if (s == "rBCM")
    return Aggregation::rBCM;
  if (s == "NK")
    return Aggregation::NK;
  throw std::invalid_argument("Unknown aggregation: " + s + " (expected PoE, gPoE, BCM, rBCM or NK)");
}

std::string NestedKriging::aggregationToString(NestedKriging::Aggregation a) {
  switch (a) {
    case Aggregation::PoE:
      return "PoE";
    case Aggregation::gPoE:
      return "gPoE";
    case Aggregation::BCM:
      return "BCM";
    case Aggregation::rBCM:
      return "rBCM";
    case Aggregation::NK:
      return "NK";
  }
  return "?";
}

// =============================================================================
// construction
// =============================================================================

NestedKriging::NestedKriging(const std::string& covType) : m_covType(covType) {
  m_corr = Covariance::resolve(covType).Cov;
}

NestedKriging::NestedKriging(const arma::vec& y,
                             const arma::mat& X,
                             const std::string& covType,
                             arma::uword nb_groups,
                             Aggregation aggregation,
                             Partition partition,
                             int seed,
                             const Trend::RegressionModel& regmodel,
                             const std::string& optim,
                             const std::string& objective,
                             const Kriging::Parameters& parameters,
                             const std::vector<std::string>& warping,
                             const std::string& method)
    : NestedKriging(covType) {
  m_aggregation = aggregation;
  m_partition_method = partition;
  m_seed = seed;
  fit(y, X, nb_groups, regmodel, optim, objective, parameters, warping, method);
}

// =============================================================================
// submodel accessors
// =============================================================================

const Kriging& NestedKriging::submodel(arma::uword i) const {
  if (warped())
    throw std::runtime_error("submodel(): model uses WarpKriging submodels, use wsubmodel()");
  return *m_submodels.at(i);
}

const libKriging::WarpKriging& NestedKriging::wsubmodel(arma::uword i) const {
  if (!warped())
    throw std::runtime_error("wsubmodel(): model uses Kriging submodels, use submodel()");
  return *m_wsubmodels.at(i);
}

// =============================================================================
// correlation helper (common prior)
// =============================================================================

arma::mat NestedKriging::corrMat(const arma::mat& X1, const arma::mat& X2) const {
  if (warped()) {
    // warped prior: k(Phi(x), Phi(x')) via any submodel's public covMat
    // (they all share (theta, warp) seeded from the reference subsample fit)
    const libKriging::WarpKriging& ref = *m_wsubmodels[0];
    return ref.covMat(X1, X2) / ref.sigma2();
  }
  arma::mat R(X1.n_rows, X2.n_rows);
  for (arma::uword i = 0; i < X1.n_rows; ++i) {
    const arma::rowvec x1 = X1.row(i);
    for (arma::uword j = 0; j < X2.n_rows; ++j) {
      R(i, j) = m_corr((x1 - X2.row(j)).t(), m_theta);
    }
  }
  return R;
}

// =============================================================================
// partition
// =============================================================================

void NestedKriging::make_partition(arma::uword nb_groups) {
  const arma::uword n = m_X.n_rows;
  const arma::uword d = m_X.n_cols;
  const arma::uword min_group_size = d + 2;  // enough points to identify theta

  arma::arma_rng::set_seed(static_cast<arma::arma_rng::seed_type>(m_seed));

  arma::uvec assignment(n);
  bool kmeans_ok = false;

  if (m_partition_method == Partition::KMeans && nb_groups > 1) {
    arma::mat centroids;
    // arma::kmeans expects d x n data
    kmeans_ok = arma::kmeans(centroids, m_X.t(), nb_groups, arma::random_subset, 10, false);
    if (kmeans_ok) {
      for (arma::uword i = 0; i < n; ++i) {
        arma::vec dist2(nb_groups);
        for (arma::uword g = 0; g < nb_groups; ++g)
          dist2(g) = arma::accu(arma::square(m_X.row(i).t() - centroids.col(g)));
        assignment(i) = dist2.index_min();
      }
      // check group sizes; degenerate k-means (empty/tiny clusters) => fallback
      for (arma::uword g = 0; g < nb_groups; ++g) {
        if (arma::accu(assignment == g) < min_group_size) {
          kmeans_ok = false;
          break;
        }
      }
    }
  }

  if (!kmeans_ok) {  // Partition::Random, or k-means fallback: balanced random split
    arma::uvec perm = arma::randperm(n);
    for (arma::uword i = 0; i < n; ++i)
      assignment(perm(i)) = i % nb_groups;
  }

  m_groups.clear();
  m_groups.reserve(nb_groups);
  for (arma::uword g = 0; g < nb_groups; ++g)
    m_groups.push_back(arma::find(assignment == g));
}

// =============================================================================
// fit
// =============================================================================

void NestedKriging::fit(const arma::vec& y,
                        const arma::mat& X,
                        arma::uword nb_groups,
                        const Trend::RegressionModel& regmodel,
                        const std::string& optim,
                        const std::string& objective_in,
                        const Kriging::Parameters& parameters,
                        const std::vector<std::string>& warping,
                        const std::string& method_in) {
  libKriging::detail::BudgetScope budget_scope;  // BLAS at the thread budget for the call
  if (y.n_elem != X.n_rows)
    throw std::invalid_argument("y and X should have the same number of rows");
  if (nb_groups < 1 || nb_groups > X.n_rows / (X.n_cols + 2))
    throw std::invalid_argument("nb_groups should be in [1, n/(d+2)]");
  if (m_aggregation == Aggregation::NK && regmodel != Trend::RegressionModel::Constant)
    throw std::invalid_argument("NK aggregation requires a Constant trend; use PoE/gPoE/BCM/rBCM otherwise");
  // canonical (objective, method); "LLVecchia(m)" (removed in 2.0) raises
  const auto objective_method = Kriging::fit_objective_method(objective_in, method_in);
  const std::string& objective = objective_method.first;
  const std::string& method = objective_method.second;
  const bool approx_unified = method != "exact";
  if (approx_unified && !warping.empty())
    throw std::invalid_argument("method \"" + method + "\" is not supported with warping in NestedKriging");
  m_objective = objective;
  m_method = method;

  m_X = X;
  m_y = y;
  m_regmodel = regmodel;
  m_warping = warping;

  make_partition(nb_groups);
  const arma::uword p = m_groups.size();

  // --- 1. independent submodel fits ------------------------------------------
  // NOTE: kept sequential for now; Kriging::fit thread-safety (optimizer &
  // arma RNG state) must be audited before adding `#pragma omp parallel for`.
  m_submodels.clear();
  m_wsubmodels.clear();
  if (warped()) {
    // --- warped path: hyperparameters from ONE reference fit on a global
    // subsample (min(n, m_warp_subsample) points), instead of one expensive
    // warp training per group. The subsample is drawn uniformly (seeded by
    // make_partition), so the whole pipeline stays reproducible.
    const arma::uword n_all = m_X.n_rows;
    const arma::uword m_sub = std::min<arma::uword>(m_warp_subsample, n_all);
    const arma::uvec idx_sub = arma::sort(arma::randperm(n_all).head(m_sub));

    libKriging::WarpKriging ref(m_warping, m_covType);
    ref.fit(m_y(idx_sub),
            m_X.rows(idx_sub),
            regmodel,
            /*normalize=*/false,
            optim,
            objective,
            libKriging::WarpKriging::Parameters{});

    libKriging::WarpKriging::Parameters fixed;
    fixed.theta = ref.theta();
    fixed.warp_params = ref.warp_params();

    // submodel fits are now closed-form: optim="none" keeps the seeded
    // (theta, warp); sigma2 and beta stay profiled per group
    m_wsubmodels.reserve(p);
    for (arma::uword g = 0; g < p; ++g) {
      const arma::uvec& idx = m_groups[g];
      auto wk = std::make_unique<libKriging::WarpKriging>(m_warping, m_covType);
      wk->fit(m_y(idx), m_X.rows(idx), regmodel, /*normalize=*/false, "none", objective, fixed);
      // The submodels share (theta, warp_params); they must also share one
      // input-range calibration so Φ(x) is a single function across groups
      // (otherwise the aggregate no longer interpolates the design). Tie every
      // warp to the full-design range and rebuild the cache at the fixed prior.
      wk->recalibrate_warps(m_X);
      m_wsubmodels.push_back(std::move(wk));
    }
  } else if (approx_unified) {
    // --- approximate-prior path: ONE global Vecchia (O(n m^3)) or Nystrom
    // (O(n k^2)) fit estimates the common prior (theta, sigma2, beta) using
    // cross-group information, then every submodel is fitted in closed form
    // on the seeded prior. Statistically preferable to averaging p per-group
    // estimates, and cheaper: one optimization instead of p.
    Kriging ref(m_covType);
    ref.fit(m_y, m_X, regmodel, /*normalize=*/false, optim, objective, parameters, method);

    m_theta = ref.theta();
    m_sigma2 = ref.sigma2();
    if (m_regmodel == Trend::RegressionModel::Constant)
      m_beta0 = ref.beta()(0);

    Kriging::Parameters fixed;
    fixed.theta = arma::mat(m_theta.t());  // 1 x d
    fixed.is_theta_estim = false;
    fixed.sigma2 = m_sigma2;
    fixed.is_sigma2_estim = false;
    fixed.beta = ref.beta();
    fixed.is_beta_estim = false;
    m_submodels.reserve(p);
    for (arma::uword g = 0; g < p; ++g) {
      const arma::uvec& idx = m_groups[g];
      auto km = std::make_unique<Kriging>(m_covType);
      km->fit(m_y(idx), m_X.rows(idx), regmodel, /*normalize=*/false, "none", "LL", fixed);
      m_submodels.push_back(std::move(km));
    }
  } else {
    m_submodels.reserve(p);
    for (arma::uword g = 0; g < p; ++g) {
      const arma::uvec& idx = m_groups[g];
      auto km = std::make_unique<Kriging>(m_covType);
      km->fit(m_y(idx), m_X.rows(idx), regmodel, /*normalize=*/false, optim, objective, parameters);
      m_submodels.push_back(std::move(km));
    }
  }

  // --- 2. unify hyperparameters (common prior) ------------------------------
  // (already done by the global reference fit on the approximate-prior path)
  if (!approx_unified || warped())
    unify_hyperparameters(objective);

  // --- 3. NK precomputations -------------------------------------------------
  if (m_aggregation == Aggregation::NK)
    precompute_nk();

  m_is_fitted = true;
}

void NestedKriging::unify_hyperparameters(const std::string& objective) {
  const arma::uword p = m_groups.size();
  const arma::uword d = m_X.n_cols;
  const double n = static_cast<double>(m_X.n_rows);

  if (warped()) {
    // --- warped path: submodels were already fitted on the common seeded
    // prior (see fit()); only collect the weighted variance/trend statistics
    m_theta = m_wsubmodels[0]->theta();
    m_sigma2 = 0;
    m_beta0 = 0;
    for (arma::uword g = 0; g < p; ++g) {
      const double w = static_cast<double>(m_groups[g].n_elem) / n;
      m_sigma2 += w * m_wsubmodels[g]->sigma2();
      if (m_regmodel == Trend::RegressionModel::Constant)
        m_beta0 += w * m_wsubmodels[g]->beta()(0);
    }
    return;
  }

  // --- plain path: weighted geometric mean of thetas --------------------------
  arma::vec log_theta(d, arma::fill::zeros);
  double sigma2 = 0;
  double beta0 = 0;
  for (arma::uword g = 0; g < p; ++g) {
    const double w = static_cast<double>(m_groups[g].n_elem) / n;
    log_theta += w * arma::log(m_submodels[g]->theta());
    sigma2 += w * m_submodels[g]->sigma2();
    if (m_regmodel == Trend::RegressionModel::Constant)
      beta0 += w * m_submodels[g]->beta()(0);
  }
  m_theta = arma::exp(log_theta);
  m_sigma2 = sigma2;
  m_beta0 = beta0;

  // refit each submodel with the common (fixed) hyperparameters
  Kriging::Parameters fixed;
  fixed.theta = arma::mat(m_theta.t());  // 1 x d
  fixed.is_theta_estim = false;
  fixed.sigma2 = m_sigma2;
  fixed.is_sigma2_estim = false;
  if (m_regmodel == Trend::RegressionModel::Constant) {
    fixed.beta = arma::vec{m_beta0};
    fixed.is_beta_estim = false;
  }
  for (arma::uword g = 0; g < p; ++g) {
    const arma::uvec& idx = m_groups[g];
    m_submodels[g]->fit(m_y(idx), m_X.rows(idx), m_regmodel, false, "none", objective, fixed);
  }
}

void NestedKriging::precompute_nk() {
  const arma::uword p = m_groups.size();
  m_L.assign(p, arma::mat());
  m_alpha.assign(p, arma::vec());
  for (arma::uword g = 0; g < p; ++g) {
    const arma::uvec& idx = m_groups[g];
    // Same factorization as the submodel, with the Cholesky jitter it was
    // fitted (or loaded) with, not the current LinearAlgebra setting: its
    // committed one (Kriging::model_chol_jitter(), WarpKriging's
    // m_model_chol_jitter; 0: exact, num_nugget added only if the Cholesky
    // fails, as safe_chol_lower does for the submodel).
    const double group_jitter = warped() ? m_wsubmodels[g]->m_model_chol_jitter : m_submodels[g]->model_chol_jitter();
    arma::mat R = corrMat(m_X.rows(idx), m_X.rows(idx));
    R.diag() += group_jitter;
    m_L[g] = LinearAlgebra::safe_chol_lower(R);
    const arma::vec r = m_y(idx) - m_beta0;
    m_alpha[g] = LinearAlgebra::solve_upper(m_L[g].t(), LinearAlgebra::solve_lower(m_L[g], r));
  }
}

// =============================================================================
// predict
// =============================================================================

std::tuple<arma::vec, arma::vec> NestedKriging::predict(const arma::mat& X_n, bool return_stdev) {
  libKriging::detail::BudgetScope budget_scope;  // BLAS at the thread budget for the call
  if (!m_is_fitted)
    throw std::runtime_error("NestedKriging is not fitted");
  if (X_n.n_cols != m_X.n_cols)
    throw std::invalid_argument("X_n should have the same number of columns as X");

  if (m_aggregation == Aggregation::NK)
    return predict_nk(X_n, return_stdev);
  return predict_poe_family(X_n, return_stdev);
}

std::tuple<arma::vec, arma::vec> NestedKriging::predict_poe_family(const arma::mat& X_n, bool return_stdev) const {
  const arma::uword q = X_n.n_rows;
  const arma::uword p = m_groups.size();
  const double prior_var = m_sigma2;
  constexpr double tiny = 1e-12;

  arma::mat mus(q, p);
  arma::mat vars(q, p);
  for (arma::uword g = 0; g < p; ++g) {
    if (warped()) {
      auto [mu, sd, cov, dmu, dsd] = m_wsubmodels[g]->predict(X_n, true, false, false);
      mus.col(g) = mu;
      vars.col(g) = arma::square(sd) + tiny;
    } else {
      auto [mu, sd, cov, dmu, dsd] = m_submodels[g]->predict(X_n, true, false, false);
      mus.col(g) = mu;
      vars.col(g) = arma::square(sd) + tiny;
    }
  }

  arma::vec mean(q);
  arma::vec var(q);
  switch (m_aggregation) {
    case Aggregation::PoE: {
      const arma::vec prec = arma::sum(1.0 / vars, 1);
      mean = arma::sum(mus / vars, 1) / prec;
      var = 1.0 / prec;
    } break;
    case Aggregation::gPoE: {  // beta_g = 1/p : calibrated PoE
      const arma::vec prec = arma::sum(1.0 / vars, 1) / static_cast<double>(p);
      mean = (arma::sum(mus / vars, 1) / static_cast<double>(p)) / prec;
      var = 1.0 / prec;
    } break;
    case Aggregation::BCM: {
      arma::vec prec = arma::sum(1.0 / vars, 1) - (static_cast<double>(p) - 1.0) / prior_var;
      prec = arma::clamp(prec, tiny, arma::datum::inf);
      mean = arma::sum(mus / vars, 1) / prec;
      var = 1.0 / prec;
    } break;
    case Aggregation::rBCM: {
      const arma::mat beta = 0.5 * (std::log(prior_var) - arma::log(vars));
      arma::vec prec = arma::sum(beta / vars, 1) + (1.0 - arma::sum(beta, 1)) / prior_var;
      prec = arma::clamp(prec, tiny, arma::datum::inf);
      mean = arma::sum(beta % mus / vars, 1) / prec;
      var = 1.0 / prec;
    } break;
    default:
      throw std::logic_error("unreachable");
  }

  if (!return_stdev)
    return {mean, arma::vec()};
  return {mean, arma::sqrt(arma::clamp(var, 0.0, arma::datum::inf))};
}

/* NK optimal aggregation (Rullière et al. 2018), simple kriging on the
 * submodel predictors, per prediction point x:
 *   M_g(x)            = beta0 + r_g(x)' R_g^{-1} (y_g - beta0)
 *   cov(M_i, M_j)/s2  = (R_i^{-1} r_i)' R_ij (R_j^{-1} r_j)  (i != j)
 *   cov(Y, M_g)/s2    = cov(M_g, M_g)/s2 = r_g' R_g^{-1} r_g = k_g
 *   =>  K_M (p x p), k_M = diag(K_M)
 *   mean = beta0 + k_M' K_M^{-1} (M - beta0)
 *   var  = s2 * (1 - k_M' K_M^{-1} k_M)
 * K_M is near singular where the submodels agree: `jitter` is added to its
 * diagonal to solve it, not to k_M, which is a covariance with Y(x). In k_M it
 * lowered the variance by about jitter * s2, down to 0 or below. Without it,
 * var >= the variance without jitter, up to rounding (hence the floor).
 * All correlations come from corrMat (plain or warped common prior).
 * Whitened weights per chunk: U_g = L_g \ C_g, W_g = L_g' \ U_g,
 * so k_g = colsum(U_g^2) and cross(i,j) = colsum(W_i % (R_ij W_j)). */
std::tuple<arma::vec, arma::vec> NestedKriging::predict_nk(const arma::mat& X_n, bool return_stdev) const {
  const arma::uword q = X_n.n_rows;
  const arma::uword p = m_groups.size();

  arma::vec mean(q);
  arma::vec var(return_stdev ? q : 0);
  // floor of the predicted variance (units of sigma2), as in Kriging::predict: rounding of 1 - w'k_M
  const double predict_var_floor = 4.0 * arma::datum::eps;

  for (arma::uword start = 0; start < q; start += m_chunk) {
    const arma::uword stop = std::min(start + m_chunk, q) - 1;
    const arma::mat Xc = X_n.rows(start, stop);
    const arma::uword qc = Xc.n_rows;

    // per-group whitened correlation vectors
    std::vector<arma::mat> C(p), W(p);
    arma::mat M(p, qc);      // submodel means
    arma::mat Kdiag(p, qc);  // k_g(x)
    for (arma::uword g = 0; g < p; ++g) {
      C[g] = corrMat(m_X.rows(m_groups[g]), Xc);  // n_g x qc
      const arma::mat U = LinearAlgebra::solve_lower(m_L[g], C[g]);
      W[g] = LinearAlgebra::solve_upper(m_L[g].t(), U);
      M.row(g) = m_beta0 + (C[g].t() * m_alpha[g]).t();
      Kdiag.row(g) = arma::sum(U % U, 0);
    }

    // cross-covariances between submodel predictors, parallel over pairs
    arma::cube cross(p, p, qc, arma::fill::zeros);
    const arma::sword npairs = static_cast<arma::sword>(p * (p - 1) / 2);
    const arma::uword pair_work = (p > 1) ? (m_X.n_rows * m_X.n_rows) / p * qc : 0;
    libKriging::detail::parallel_for(
        0, npairs, 1, libKriging::detail::omp_threads(), npairs > 1 && pair_work >= 40000, [&](long lo_, long hi_) {
          for (arma::sword k = static_cast<arma::sword>(lo_); k < static_cast<arma::sword>(hi_); ++k) {
            // unrank pair index k -> (i, j), i < j
            arma::uword i = 0, j = 0, c = static_cast<arma::uword>(k);
            for (i = 0; i < p; ++i) {
              const arma::uword row_len = p - 1 - i;
              if (c < row_len) {
                j = i + 1 + c;
                break;
              }
              c -= row_len;
            }
            const arma::mat Rij = corrMat(m_X.rows(m_groups[i]), m_X.rows(m_groups[j]));  // n_i x n_j
            const arma::rowvec cij = arma::sum(W[i] % (Rij * W[j]), 0);                   // 1 x qc
            for (arma::uword t = 0; t < qc; ++t) {
              cross(i, j, t) = cij(t);
              cross(j, i, t) = cij(t);
            }
          }
        });

    // aggregate per point
    for (arma::uword t = 0; t < qc; ++t) {
      arma::mat KM = cross.slice(t);
      const arma::vec kM = Kdiag.col(t);  // without jitter
      KM.diag() = kM + jitter;
      arma::vec w;
      if (!arma::solve(w, arma::symmatu(KM), kM, arma::solve_opts::likely_sympd))
        w = arma::pinv(arma::symmatu(KM)) * kM;  // graceful degradation
      mean(start + t) = m_beta0 + arma::dot(w, M.col(t) - m_beta0);
      if (return_stdev)
        var(start + t) = m_sigma2 * std::max(predict_var_floor, 1.0 - arma::dot(w, kM));
    }
  }

  if (!return_stdev)
    return {mean, arma::vec()};
  return {mean, arma::sqrt(var)};
}

// =============================================================================
// summary
// =============================================================================

std::string NestedKriging::summary() const {
  std::ostringstream oss;
  if (!m_is_fitted) {
    oss << "* covariance: " << m_covType << " (not fitted)";
    return oss.str();
  }
  oss << "* data: " << m_X.n_rows << " x " << m_X.n_cols << " -> " << m_y.n_elem << "\n";
  oss << "* groups: " << m_groups.size() << " (";
  for (arma::uword g = 0; g < m_groups.size(); ++g)
    oss << (g ? "," : "") << m_groups[g].n_elem;
  oss << ")\n";
  oss << "* aggregation: " << aggregationToString(m_aggregation) << "\n";
  if (warped()) {
    oss << "* warping:";
    for (const auto& w : m_warping)
      oss << " " << w;
    oss << "\n";
  }
  oss << "* trend (constant): " << m_beta0 << "\n";
  oss << "* variance: " << m_sigma2 << "\n";
  oss << "* covariance: " << m_covType << ", range: " << m_theta.t();
  return oss.str();
}

// =============================================================================
// save / load
// =============================================================================

void NestedKriging::save(const std::string filename) const {
  if (!m_is_fitted)
    throw std::runtime_error("NestedKriging::save: model is not fitted");
  nlohmann::json j;
  j["version"] = 3;
  j["content"] = "NestedKriging";
  j["covType"] = m_covType;
  j["aggregation"] = aggregationToString(m_aggregation);
  j["partition"] = (m_partition_method == Partition::KMeans) ? "kmeans" : "random";
  j["seed"] = m_seed;
  j["predict_chunk"] = m_chunk;
  j["warp_subsample"] = m_warp_subsample;
  j["regmodel"] = Trend::toString(m_regmodel);
  j["warping"] = m_warping;
  j["objective"] = m_objective;
  j["method"] = m_method;
  j["X"] = to_json(m_X);
  j["y"] = to_json(m_y);
  nlohmann::json groups = nlohmann::json::array();
  for (const arma::uvec& g : m_groups)
    groups.push_back(std::vector<arma::uword>(g.begin(), g.end()));
  j["groups"] = groups;
  j["theta"] = to_json(m_theta);
  j["sigma2"] = m_sigma2;
  j["beta0"] = m_beta0;
  // submodels are stored with their own (Kriging / WarpKriging) schema
  nlohmann::json subs = nlohmann::json::array();
  if (warped()) {
    for (const auto& wk : m_wsubmodels) {
      nlohmann::json js;
      js["version"] = 3;
      js["content"] = "WarpKriging";
      wk->dump_to_json(js);
      subs.push_back(js);
    }
  } else {
    for (const auto& km : m_submodels) {
      nlohmann::json js;
      km->dump_to_json(js);
      subs.push_back(js);
    }
  }
  j["submodels"] = subs;

  std::ofstream f(filename);
  f << std::setw(4) << j;
}

NestedKriging NestedKriging::load(const std::string filename) {
  std::ifstream f(filename);
  nlohmann::json j = nlohmann::json::parse(f);

  const uint32_t version = j["version"].template get<uint32_t>();
  if (version != 3)
    throw std::runtime_error(asString("Bad version to load from '", filename, "'; found ", version, ", requires 3"));
  const std::string content = j["content"].template get<std::string>();
  if (content != "NestedKriging")
    throw std::runtime_error(
        asString("Bad content to load from '", filename, "'; found '", content, "', requires 'NestedKriging'"));

  NestedKriging nk(j["covType"].template get<std::string>());
  nk.m_aggregation = aggregationFromString(j["aggregation"].template get<std::string>());
  nk.m_partition_method
      = (j["partition"].template get<std::string>() == "kmeans") ? Partition::KMeans : Partition::Random;
  nk.m_seed = j["seed"].template get<int>();
  nk.m_chunk = j["predict_chunk"].template get<arma::uword>();
  nk.m_warp_subsample = j["warp_subsample"].template get<arma::uword>();
  nk.m_regmodel = Trend::fromString(j["regmodel"].template get<std::string>());
  nk.m_warping = j["warping"].template get<std::vector<std::string>>();
  if (j.contains("objective"))
    nk.m_objective = j["objective"].template get<std::string>();
  if (j.contains("method"))
    nk.m_method = j["method"].template get<std::string>();
  nk.m_X = mat_from_json(j["X"]);
  nk.m_y = colvec_from_json(j["y"]);
  for (const auto& g : j["groups"])
    nk.m_groups.emplace_back(g.template get<std::vector<arma::uword>>());
  nk.m_theta = colvec_from_json(j["theta"]);
  nk.m_sigma2 = j["sigma2"].template get<double>();
  nk.m_beta0 = j["beta0"].template get<double>();

  const auto& subs = j["submodels"];
  if (subs.size() != nk.m_groups.size())
    throw std::runtime_error(asString("Bad content to load from '",
                                      filename,
                                      "'; found ",
                                      subs.size(),
                                      " submodels for ",
                                      nk.m_groups.size(),
                                      " groups"));
  for (const auto& js : subs) {
    if (nk.warped()) {
      auto wk = std::make_unique<libKriging::WarpKriging>(nk.m_warping, nk.m_covType);
      wk->load_from_json(js);
      // load_from_json() calibrates the warps on the submodel's own design;
      // restore the full-design calibration shared by all groups (see fit())
      wk->recalibrate_warps(nk.m_X);
      nk.m_wsubmodels.push_back(std::move(wk));
    } else {
      nk.m_submodels.push_back(std::make_unique<Kriging>(Kriging::load_from_json(js, filename)));
    }
  }

  // NK precomputations are not stored: rebuilt from the common prior, exactly
  // as at the end of fit()
  if (nk.m_aggregation == Aggregation::NK)
    nk.precompute_nk();
  nk.m_is_fitted = true;
  return nk;
}
