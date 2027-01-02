#ifndef LIBKRIGING_TESTS_CONSISTENCY_UTILS_HPP
#define LIBKRIGING_TESTS_CONSISTENCY_UTILS_HPP

// Tools of KrigingConsistencyTest and KrigingReferenceTest (tests/README.md, "Consistency tests"):
//  - Data: the design;
//  - namespace dense: textbook formulas in dense algebra on the covariance matrix. They use Armadillo only, never the
//    library, which would otherwise be compared with itself;
//  - Case: one combination of options, and how the model is built from it;
//  - Report: largest gap per row and check, the known defects, and the Markdown table of the CI job summary.

#include "libKriging/utils/lk_armadillo.hpp"

#include <algorithm>
#include <catch2/catch.hpp>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>
#include "libKriging/Kriging.hpp"

namespace consistency {

using Noise = Kriging::NoiseModel;
using Regression = Trend::RegressionModel;

/// Whole matrix (consistency.yml) or the short subset of every other CI job
inline bool full() {
  const char* v = std::getenv("LK_CONSISTENCY");
  return v != nullptr && std::string(v) == "full";
}

// ------------------------------------------------------------------ data

constexpr arma::uword n_fit = 24;     // observations of the fit
constexpr arma::uword n_update = 4;   // observations added by update
constexpr double given_sigma2 = 3.0;  // variances given to the fits (starting or fixed values)
constexpr double given_nugget = 0.4;
inline arma::vec given_theta() {
  return {0.5, 3.0};
}

/// Space-filling for every n (R2 sequence), inputs and output of different scales so that `normalize` matters
struct Data {
  arma::mat X;
  arma::vec y;
  arma::vec noise;
  arma::mat X_new;
  explicit Data(arma::uword n) : X(n, 2), y(n), noise(n) {
    for (arma::uword i = 0; i < n; i++) {
      const double a = std::fmod(0.5 + 0.7548776662466927 * i, 1.0), b = std::fmod(0.5 + 0.5698402909980532 * i, 1.0);
      X(i, 0) = a;
      X(i, 1) = 2 + 5 * b;
      // noisier new points: the optimum moves, which a refit has to follow
      y(i) = 10 + 3 * (std::sin(4 * a) + b * b + (i < n_fit ? 0.3 : 0.6) * std::sin(37.0 * i * i));
      noise(i) = 0.3 + 0.4 * b;
    }
    // inside the design, outside (the trend matters), and an observed point (a nugget model returns its observation)
    X_new = {{0.3, 4.0}, {1.3, 8.5}, {X(3, 0), X(3, 1)}};
  }
};

// ------------------------------------------------------------------ dense formulas

namespace dense {

inline double correlation(const std::string& cov, const arma::rowvec& dx, const arma::vec& theta) {
  double r = 1;
  for (arma::uword k = 0; k < theta.n_elem; k++) {
    const double u = std::abs(dx(k)) / theta(k);
    if (cov == "gauss")
      r *= std::exp(-u * u / 2);
    else if (cov == "exp")
      r *= std::exp(-u);
    else if (cov == "matern3_2")
      r *= (1 + std::sqrt(3.0) * u) * std::exp(-std::sqrt(3.0) * u);
    else
      r *= (1 + std::sqrt(5.0) * u + 5 * u * u / 3) * std::exp(-std::sqrt(5.0) * u);
  }
  return r;
}

inline arma::mat correlations(const std::string& cov, const arma::mat& A, const arma::mat& B, const arma::vec& theta) {
  arma::mat K(A.n_rows, B.n_rows);
  for (arma::uword i = 0; i < A.n_rows; i++)
    for (arma::uword j = 0; j < B.n_rows; j++)
      K(i, j) = correlation(cov, A.row(i) - B.row(j), theta);
  return K;
}

inline arma::mat trend(Regression r, const arma::mat& X) {
  return r == Regression::Linear ? arma::mat(arma::join_rows(arma::ones(X.n_rows), X))
                                 : arma::mat(X.n_rows, 1, arma::fill::ones);
}

/// y ~ N(F beta, C), C = sigma2 * correlation + diag(d)
struct Gp {
  arma::mat X, F;
  arma::vec y;
  std::string cov;
  Regression reg = Regression::Constant;
  arma::vec theta;
  double sigma2 = 1;
  arma::vec d;  // nugget or noise variances
  /// 0, or number of leading points used as Nystrom landmarks: the correlation matrix of the observations is then
  /// K_ns K_ss^-1 K_sn with its diagonal set to 1 (docs/math/Nystrom.md)
  arma::uword landmarks = 0;

  // computed
  arma::mat C, Ci, A, Ai;
  arma::vec beta, e;
  double logdet_C = 0, logdet_A = 0, quad = 0;

  void compute() {
    arma::mat K = correlations(cov, X, X, theta);
    if (landmarks > 0 && landmarks < X.n_rows) {
      const arma::mat Ks = K.head_cols(landmarks);
      K = Ks * arma::inv_sympd(arma::symmatu(K.submat(0, 0, landmarks - 1, landmarks - 1))) * Ks.t();
      K.diag().ones();
    }
    C = arma::symmatu(sigma2 * K);
    C.diag() += d;
    Ci = arma::inv_sympd(C);
    F = trend(reg, X);
    A = arma::symmatu(F.t() * Ci * F);
    Ai = arma::inv_sympd(A);
    beta = Ai * F.t() * Ci * y;
    e = y - F * beta;
    quad = arma::dot(e, Ci * e);
    double sign = 0;
    arma::log_det(logdet_C, sign, C);
    arma::log_det(logdet_A, sign, A);
  }
  double n() const { return X.n_rows; }
  double p() const { return F.n_cols; }

  double log_density() const { return -0.5 * (n() * std::log(2 * arma::datum::pi) + logdet_C + quad); }
  /// beta integrated out (flat prior)
  double log_restricted_density() const {
    return -0.5 * ((n() - p()) * std::log(2 * arma::datum::pi) + logdet_C + logdet_A + quad);
  }

  struct Prediction {
    arma::vec mean;
    arma::mat cov;
  };
  /// Kriging at X_new. `observation`: of a noisy observation (nugget model; a point of the design returns the
  /// observation itself), else of the process. `beta_known`: no variance for the trend estimate.
  Prediction predict(const arma::mat& X_new, double nugget, bool observation, bool beta_known) const {
    arma::mat c = sigma2 * correlations(cov, X, X_new, theta);
    arma::mat c0 = sigma2 * correlations(cov, X_new, X_new, theta);
    if (observation) {
      c0.diag() += nugget;
      for (arma::uword i = 0; i < X.n_rows; i++)
        for (arma::uword j = 0; j < X_new.n_rows; j++)
          if (arma::abs(X.row(i) - X_new.row(j)).max() == 0)
            c(i, j) += nugget;
    }
    const arma::mat f = trend(reg, X_new);
    Prediction out;
    out.mean = f * beta + c.t() * Ci * e;
    out.cov = c0 - c.t() * Ci * c;
    if (!beta_known) {
      const arma::mat u = f - c.t() * Ci * F;
      out.cov += u * Ai * u.t();
    }
    return out;
  }

  /// Each observation predicted from the n - 1 others, by n separate fits of the trend: columns mean, variance
  arma::mat leave_one_out() const {
    arma::mat out(X.n_rows, 2);
    for (arma::uword i = 0; i < X.n_rows; i++) {
      arma::uvec others = arma::regspace<arma::uvec>(0, X.n_rows - 1);
      others.shed_row(i);
      const arma::uvec ii = {i};
      const arma::mat Coi = C.submat(others, ii);
      const arma::mat Cinv = arma::inv_sympd(arma::symmatu(C.submat(others, others)));
      const arma::mat Fo = F.rows(others);
      const arma::vec yo = y(others);
      const arma::mat Bi = arma::inv_sympd(arma::symmatu(Fo.t() * Cinv * Fo));
      const arma::vec b = Bi * Fo.t() * Cinv * yo;
      const arma::mat u = F.row(i) - Coi.t() * Cinv * Fo;
      out(i, 0) = arma::as_scalar(F.row(i) * b + Coi.t() * Cinv * (yo - Fo * b));
      out(i, 1) = arma::as_scalar(C.submat(ii, ii) - Coi.t() * Cinv * Coi + u * Bi * u.t());
    }
    return out;
  }
};

}  // namespace dense

// ------------------------------------------------------------------ cases

enum class Path { Fit, UpdateNoRefit, UpdateRefit };

struct Case {
  Noise noise = Noise::None;
  bool sigma2_estim = true;
  bool nugget_estim = true;  // nugget model only
  std::string objective = "LL";
  std::string method = "exact";  // "exact", "vecchia", "nystrom": every neighbor / landmark, hence exact
  std::string optim = "none";
  bool theta_estim = true;
  bool normalize = false;
  Path path = Path::Fit;
  bool start_given = true;  // values given for the estimated variances
  double nugget_value = given_nugget;
  std::string cov = "matern5_2";
  Regression reg = Regression::Constant;

  bool nugget() const { return noise == Noise::Nugget; }
  bool hetero() const { return noise == Noise::Heterogeneous; }
  /// sigma2 integrated out / concentrated: estimated, with no other variance fixed
  bool sigma2_profiled() const { return sigma2_estim && !hetero() && !(nugget() && !nugget_estim); }
  bool any_variance_estimated() const { return sigma2_estim || (nugget() && nugget_estim); }
  /// (objective, method, noise) combinations accepted by fit, docs/math/Kriging.md
  bool supported() const {
    if (noise == Noise::None || objective == "LL")
      return true;
    return nugget() && objective == "LMP" && method == "exact";
  }
  /// The model was last built by an optimizer: a fixed theta still leaves the variances to optimize
  bool optimized() const { return optim != "none" && path != Path::UpdateNoRefit; }

  std::string row() const {  // row of the summary table
    std::string s = nugget() ? "nugget" : hetero() ? "heterogeneous" : "none";
    s += sigma2_estim ? " | estimated" : " | fixed";
    s += nugget() ? (nugget_estim ? " | estimated" : " | fixed") : " | -";
    return s + " | " + objective + " | " + method;
  }
  std::string label() const {
    const char* paths[] = {"fit", "update(refit=false)", "update(refit=true)"};
    return row() + " | " + cov + " | " + (reg == Regression::Linear ? "linear" : "constant") + " | " + optim
           + " | theta " + (theta_estim ? "estimated" : "fixed") + " | normalize " + (normalize ? "1" : "0") + " | "
           + paths[static_cast<int>(path)] + " | variances " + (start_given ? "given" : "not given")
           + (nugget_value == given_nugget ? "" : " | small nugget");
  }
  /// Fixed diagonal term of a noise-free correlation matrix (docs/dev/CholJitter.md): in every criterion and in the
  /// approximate methods, not in the committed exact model
  double jitter(bool criterion) const {
    if (noise != Noise::None || (method == "exact" && !criterion))
      return 0;
    return cov == "gauss" ? 1e-9 : cov == "matern5_2" ? 1e-10 : 0;
  }
  /// Argument `method` of fit: more neighbors / landmarks than observations, also after update
  std::string method_arg() const { return method == "exact" ? method : method + "(40)"; }
  /// Landmarks of an updated Nystrom model: those of the fit, except with a heterogeneous noise (update calls fit)
  arma::uword landmarks() const { return (method == "nystrom" && path != Path::Fit && !hetero()) ? n_fit : 0; }
};

inline void fit(Kriging& k, const Case& c, const Data& D, const Kriging::Parameters& p) {
  if (c.hetero())
    k.fit(D.y, D.noise, D.X, c.reg, c.normalize, c.optim, c.objective, p, c.method_arg());
  else
    k.fit(D.y, D.X, c.reg, c.normalize, c.optim, c.objective, p, c.method_arg());
}

inline Kriging::Parameters parameters(const Case& c) {
  Kriging::Parameters p;
  p.theta = arma::mat(given_theta().t());
  p.is_theta_estim = c.theta_estim;
  p.is_sigma2_estim = c.sigma2_estim;
  if (!c.sigma2_estim || c.start_given)
    p.sigma2 = given_sigma2;
  if (c.nugget()) {
    p.is_nugget_estim = c.nugget_estim;
    if (!c.nugget_estim || c.start_given)
      p.nugget = c.nugget_value;
  }
  return p;
}

inline void update(Kriging& k, const Case& c, const Data& all, bool refit) {
  const arma::vec y = all.y.tail(n_update), noise = all.noise.tail(n_update);
  const arma::mat X = all.X.tail_rows(n_update);
  if (c.hetero())
    k.update(y, noise, X, refit);
  else
    k.update(y, X, refit);
}

/// Observations of the final model of a case
inline Data data_of(const Case& c) {
  return Data(c.path == Path::Fit ? n_fit : n_fit + n_update);
}

/// Model of the case: fit on n_fit points, then update if the path asks for it.
/// `before`: the model before its update.
inline Kriging build(const Case& c, std::optional<Kriging>* before = nullptr) {
  Kriging k(c.cov, c.noise);
  fit(k, c, Data(n_fit), parameters(c));
  if (before != nullptr)
    before->emplace(k, ExplicitCopySpecifier{});
  if (c.path != Path::Fit)
    update(k, c, data_of(c), c.path == Path::UpdateRefit);
  return k;
}

// Fitted quantities through the method of the model

inline std::pair<arma::vec, arma::vec> predict(Kriging& k, const Case& c, const arma::mat& X_new) {
  if (c.method == "exact") {
    auto p = k.predict(X_new, true, false, false);
    return {std::get<0>(p), std::get<1>(p)};
  }
  // m = 0: all neighbors, as 40 > n
  auto p = c.method == "vecchia" ? k.predictVecchia(X_new, true) : k.predictNystrom(X_new, true);
  return {std::get<0>(p), std::get<1>(p)};
}

inline std::tuple<double, arma::vec> objective_fun(Kriging& k,
                                                   const std::string& objective,
                                                   const std::string& method,
                                                   const arma::vec& gamma,
                                                   bool grad) {
  if (objective == "LL")
    return method == "exact"     ? k.logLikelihoodFun(gamma, grad, false)
           : method == "vecchia" ? k.logLikelihoodVecchiaFun(gamma, grad)
                                 : k.logLikelihoodNystromFun(gamma, grad);
  if (objective == "LOO")
    return method == "exact"     ? k.leaveOneOutFun(gamma, grad, false)
           : method == "vecchia" ? k.leaveOneOutVecchiaFun(gamma, grad)
                                 : k.leaveOneOutNystromFun(gamma, grad);
  return method == "exact"     ? k.logMargPostFun(gamma, grad, false)
         : method == "vecchia" ? k.logMargPostVecchiaFun(gamma, grad)
                               : k.logMargPostNystromFun(gamma, grad);
}

inline double objective_value(Kriging& k, const std::string& objective, const std::string& method) {
  return objective == "LL"    ? k.logLikelihood(method)
         : objective == "LOO" ? k.leaveOneOut(method)
                              : k.logMargPost(method);
}

// ------------------------------------------------------------------ expected values (documented relations)

/// Diagonal variances of a model without noise or with a nugget
inline arma::vec diagonal(const Case& c, arma::uword n, double sigma2, double nugget, bool criterion) {
  return arma::vec(n, arma::fill::value(nugget + sigma2 * c.jitter(criterion)));
}

/// Model at theta and extra = alpha (nugget) or sigma2 (heterogeneous), with the variances that the criterion uses
/// there (docs/math/Kriging.md, LMP.md, Noise.md):
///  - sigma2 estimated and no other fixed variance: total variance S2 / n (LL, LOO) or S2 / (n - p) (LMP);
///  - nugget model with one fixed variance: the other one follows from alpha; both fixed: alpha is forced;
///  - heterogeneous noise: sigma2 is a parameter of the likelihood (never concentrated).
/// `criterion`: with the jitter of the criteria, else of the committed model.
inline dense::Gp model_at(const Case& c,
                          const Data& D,
                          const std::string& objective,
                          arma::vec theta,
                          double extra,
                          bool criterion = true) {
  dense::Gp g;
  g.X = D.X;
  g.y = D.y;
  g.cov = c.cov;
  g.reg = c.reg;
  g.theta = std::move(theta);
  g.landmarks = c.landmarks();
  const arma::uword n = D.X.n_rows;
  if (c.hetero()) {
    g.sigma2 = c.sigma2_estim ? extra : given_sigma2;
    g.d = D.noise;
  } else {
    double alpha = c.nugget() ? extra : 1.0, total = 1.0;
    if (c.nugget() && !c.sigma2_estim && !c.nugget_estim)
      alpha = given_sigma2 / (given_sigma2 + c.nugget_value);
    if (!c.sigma2_estim)
      total = given_sigma2 / alpha;
    else if (c.nugget() && !c.nugget_estim)
      total = c.nugget_value / (1 - alpha);
    else {
      g.sigma2 = alpha;
      g.d = diagonal(c, n, alpha, 1 - alpha, criterion);
      g.compute();
      total = g.quad / (g.n() - (objective == "LMP" ? g.p() : 0));
    }
    g.sigma2 = total * alpha;
    g.d = diagonal(c, n, total * alpha, total * (1 - alpha), criterion);
  }
  g.compute();
  return g;
}

/// Jointly robust prior of docs/math/LMP.md
inline double log_prior(const dense::Gp& g, double nugget_ratio) {
  const double n = g.n(), dim = g.X.n_cols, a = 0.2, b = (a + dim) / std::pow(n, 1 / dim);
  const arma::vec CL = (arma::max(g.X, 0) - arma::min(g.X, 0)).t() / std::pow(n, 1 / dim);
  const double t = arma::accu(CL / g.theta) + nugget_ratio;
  return a * std::log(t) - b * t;
}

inline double criterion(const Case& c,
                        const Data& D,
                        const std::string& objective,
                        const arma::vec& theta,
                        double extra) {
  const dense::Gp g = model_at(c, D, objective, theta, extra);
  if (objective == "LL")
    return g.log_density();
  if (objective == "LOO")
    return arma::mean(arma::square(D.y - g.leave_one_out().col(0)));
  const double np = g.n() - g.p();
  // the constant of docs/math/LMP.md
  return g.log_restricted_density() + 0.5 * np * (std::log(2 * arma::datum::pi) + 1 - std::log(np))
         + log_prior(g, c.nugget() ? g.d(0) / g.sigma2 : 0.0);
}

// ------------------------------------------------------------------ known defects

/// Defects of the library found by these tests and not fixed yet. An entry does not hide its cases: each of them must
/// still show the defect, so the entry has to be removed with the fix. Keep the list short, with a reference.
struct KnownDefect {
  const char* reference;
  const char* summary;
  bool (*applies)(const Case&, const std::string& check);
};

inline const std::vector<KnownDefect>& known_defects();

/// Labels listed per check in the report
#ifdef CONSISTENCY_ALL_LABELS
constexpr std::size_t max_labels = 100000;
#else
constexpr std::size_t max_labels = 10;
#endif

/// The case at which a gap was measured, and the largest gap per row and check
class Report {
  struct Cell {
    double gap = 0;
    double tol = 0;
    bool defect = false;
  };
  std::string m_name;
  std::vector<std::string> m_rows, m_checks;
  std::map<std::pair<std::string, std::string>, Cell> m_cells;
  std::map<std::string, std::pair<std::string, int>> m_defects;
  std::map<std::string, std::vector<std::string>> m_failures;  // per check, the first labels
  std::size_t m_cases = 0, m_compared = 0;

  static std::string number(double x) {
    std::ostringstream s;
    s.precision(1);
    s << std::scientific << x;
    return s.str();
  }

 public:
  explicit Report(std::string name) : m_name(std::move(name)) {}
  Report(const Report&) = delete;
  Report& operator=(const Report&) = delete;

  void next_case() { m_cases++; }

  /// gap <= tol, or still > tol for a known defect
  void check(const Case& c, const std::string& what, double gap, double tol) {
    m_compared++;
    const std::string row = c.row();
    if (std::find(m_rows.begin(), m_rows.end(), row) == m_rows.end())
      m_rows.push_back(row);
    if (std::find(m_checks.begin(), m_checks.end(), what) == m_checks.end())
      m_checks.push_back(what);
    const bool ok = std::isfinite(gap) && gap <= tol;
    const KnownDefect* defect = nullptr;
    for (const KnownDefect& k : known_defects())
      if (k.applies(c, what))
        defect = &k;
    Cell& cell = m_cells[{row, what}];
    if (defect != nullptr) {
      cell.defect = true;
      auto& entry = m_defects[defect->reference];
      entry.first = defect->summary;
      entry.second++;
      INFO(c.label() << "\n  " << what << ": gap " << gap << ", tolerance " << tol);
      INFO("known defect (" << defect->reference << ") no longer seen: remove it from known_defects()");
      CHECK_FALSE(ok);
      return;
    }
    if (!std::isfinite(gap) || gap > cell.gap)
      cell.gap = gap;
    cell.tol = std::max(cell.tol, tol);
    if (!ok)
      m_failures[what].push_back(number(gap) + ": " + c.label());
    INFO(c.label());
    INFO(what << ": gap " << gap << ", tolerance " << tol);
    CHECK(ok);
  }

  ~Report() {
    std::ostringstream out;
    out << "### " << m_name << "\n\n"
        << m_cases << " cases, " << m_compared << " comparisons" << (full() ? "" : " (short subset)")
        << ". Largest gap over the cases of each row; **bold**: above its tolerance.\n\n";
    out << "| noise | sigma2 | nugget | objective | method |";
    for (const auto& c : m_checks)
      out << " " << c << " |";
    out << "\n|---|---|---|---|---|";
    for (std::size_t i = 0; i < m_checks.size(); i++)
      out << "---|";
    out << "\n";
    for (const auto& r : m_rows) {
      out << "| " << r << " |";
      for (const auto& c : m_checks) {
        const auto it = m_cells.find({r, c});
        if (it == m_cells.end()) {
          out << " |";
          continue;
        }
        const Cell& cell = it->second;
        const bool bad = !(cell.gap <= cell.tol);
        out << " " << (bad ? "**" : "") << number(cell.gap) << (bad ? "**" : "") << (cell.defect ? " (known)" : "")
            << " |";
      }
      out << "\n";
    }
    out << "\n";
    if (!m_defects.empty()) {
      out << "Known defects, not in the gaps above (`(known)` cells):\n\n";
      for (const auto& d : m_defects)
        out << "- " << d.first << ": " << d.second.first << " (" << d.second.second << " comparisons)\n";
      out << "\n";
    }
    for (const auto& f : m_failures) {
      out << "Above tolerance, " << f.first << " (" << f.second.size() << "):\n\n";
      for (std::size_t i = 0; i < std::min<std::size_t>(f.second.size(), max_labels); i++) {
        std::string label = f.second[i];
        std::replace(label.begin(), label.end(), '|', ',');
        out << "- " << label << "\n";
      }
      out << "\n";
    }
    if (const char* dir = std::getenv("LK_CONSISTENCY_REPORT")) {
      std::string file = m_name;
      for (char& ch : file)
        if (!std::isalnum(static_cast<unsigned char>(ch)))
          ch = '-';
      std::ofstream(std::string(dir) + "/" + file + ".md") << out.str();
    }
  }
};

inline double max_abs(const arma::mat& m) {
  return m.is_finite() ? arma::abs(m).max() : arma::datum::inf;
}

}  // namespace consistency

#endif
