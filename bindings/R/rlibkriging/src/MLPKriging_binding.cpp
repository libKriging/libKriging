// clang-format off
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
// clang-format on

#include "libKriging/MLPKriging.hpp"

#include "handle.hpp"
#include "libKriging/Trend.hpp"

#include <iomanip>
#include <sstream>

using namespace libKriging;

typedef Rcpp::XPtr<MLPKriging> MLPKrigingPtr;

namespace {

// Split an R `parameters` list into the typed seeds (numeric `theta` /
// `mlp_params`) and the string optimiser knobs (numbers stringified), as
// WarpKriging does.
std::pair<MLPKriging::Parameters, std::map<std::string, std::string>> mlp_split_parameters(
    const Rcpp::Nullable<Rcpp::List>& parameters) {
  MLPKriging::Parameters mp;
  std::map<std::string, std::string> tuning;
  if (parameters.isNull())
    return {mp, tuning};
  Rcpp::List plist(parameters);
  Rcpp::CharacterVector names = plist.names();
  for (int i = 0; i < plist.size(); ++i) {
    const std::string key = Rcpp::as<std::string>(names[i]);
    SEXP v = plist[i];
    if (key == "theta") {
      mp.theta = Rcpp::as<arma::vec>(v);
    } else if (key == "mlp_params") {
      mp.mlp_params = Rcpp::as<arma::vec>(v);
    } else if (key == "warp_params") {
      tuning[key] = "";  // the WarpKriging name, refused by MLPKriging::fit with a pointer to mlp_params
    } else if (Rf_length(v) != 1) {
      Rcpp::stop("MLPKriging: parameter '" + key + "' must be a single value (a tuning option)");
    } else if (TYPEOF(v) == STRSXP) {
      tuning[key] = Rcpp::as<std::string>(v);
    } else {
      std::ostringstream os;
      os << std::setprecision(17) << Rcpp::as<double>(v);
      tuning[key] = os.str();
    }
  }
  return {mp, tuning};
}

}  // namespace

// ---------------------------------------------------------------------------
//  Constructor
// ---------------------------------------------------------------------------

// [[Rcpp::export]]
SEXP mlpKriging_new(const arma::vec& y,
                    const arma::mat& X,
                    Rcpp::IntegerVector hidden_dims,
                    int d_out = 2,
                    std::string activation = "selu",
                    std::string kernel = "gauss",
                    std::string regmodel = "constant",
                    bool normalize = false,
                    std::string optim = "BFGS4",
                    std::string objective = "LL",
                    Rcpp::Nullable<Rcpp::List> parameters = R_NilValue,
                    std::string method = "exact") {
  std::vector<arma::uword> hd;
  for (int i = 0; i < hidden_dims.size(); ++i)
    hd.push_back(static_cast<arma::uword>(hidden_dims[i]));

  auto [mparams, tuning] = mlp_split_parameters(parameters);

  MLPKriging* model = new MLPKriging(hd, static_cast<arma::uword>(d_out), activation, kernel);
  model->fit(y, X, Trend::fromString(regmodel), normalize, optim, objective, mparams, tuning, method);

  return lk_wrap(MLPKrigingPtr(model, true), "MLPKriging");
}

// ---------------------------------------------------------------------------
//  fit
// ---------------------------------------------------------------------------

// [[Rcpp::export]]
void mlpKriging_fit(SEXP model_ptr,
                    const arma::vec& y,
                    const arma::mat& X,
                    std::string regmodel = "constant",
                    bool normalize = false,
                    std::string optim = "BFGS4",
                    std::string objective = "LL",
                    Rcpp::Nullable<Rcpp::List> parameters = R_NilValue,
                    std::string method = "exact") {
  MLPKrigingPtr model(lk_xptr(model_ptr));

  auto [mparams, tuning] = mlp_split_parameters(parameters);

  model->fit(y, X, Trend::fromString(regmodel), normalize, optim, objective, mparams, tuning, method);
}

// ---------------------------------------------------------------------------
//  predict
// ---------------------------------------------------------------------------

// [[Rcpp::export]]
Rcpp::List mlpKriging_predict(SEXP model_ptr,
                              const arma::mat& x_new,
                              bool withStd = true,
                              bool withCov = false,
                              bool withDeriv = false,
                              const std::string& method = "exact") {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  auto [mean, stdev, cov, mean_deriv, stdev_deriv] = model->predict(x_new, withStd, withCov, withDeriv, method);

  Rcpp::List result;
  result["mean"] = mean;
  if (withStd)
    result["stdev"] = stdev;
  if (withCov)
    result["cov"] = cov;
  if (withDeriv) {
    result["mean_deriv"] = mean_deriv;
    result["stdev_deriv"] = stdev_deriv;
  }
  return result;
}

// ---------------------------------------------------------------------------
//  simulate
// ---------------------------------------------------------------------------

// with_noise: NULL (no noise) or observation-noise VARIANCES (raw y scale,
// like fit's noise), a scalar or one per row of x_new; negative / NaN values
// raise (std::invalid_argument -> R error)
// [[Rcpp::export]]
arma::mat mlpKriging_simulate(SEXP model_ptr,
                              int nsim,
                              int seed,
                              const arma::mat& x_new,
                              bool will_update = false,
                              Rcpp::Nullable<Rcpp::NumericVector> with_noise = R_NilValue) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  arma::vec noise_var;
  if (with_noise.isNotNull())
    noise_var = Rcpp::as<arma::vec>(with_noise.get());
  return model->simulate(nsim, seed, x_new, will_update, noise_var);
}

// ---------------------------------------------------------------------------
//  update_simulate
// ---------------------------------------------------------------------------

// [[Rcpp::export]]
arma::mat mlpKriging_update_simulate(SEXP model_ptr, const arma::vec& y_u, const arma::mat& X_u) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->update_simulate(y_u, X_u);
}

// ---------------------------------------------------------------------------
//  update
// ---------------------------------------------------------------------------

// [[Rcpp::export]]
void mlpKriging_update(SEXP model_ptr, const arma::vec& y_u, const arma::mat& X_u, bool refit = true) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  model->update(y_u, X_u, refit);
}

// ---------------------------------------------------------------------------
//  logLikelihood
// ---------------------------------------------------------------------------

// [[Rcpp::export]]
double mlpKriging_logLikelihood(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->logLikelihood();
}

// [[Rcpp::export]]
Rcpp::List mlpKriging_logLikelihoodFun(SEXP model_ptr, const arma::vec& theta_gp, bool withGrad = true) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  auto [ll, grad] = model->logLikelihoodFun(theta_gp, withGrad);

  Rcpp::List result;
  result["logLikelihood"] = ll;
  if (withGrad)
    result["gradient"] = grad;
  return result;
}

// ---------------------------------------------------------------------------
//  Accessors
// ---------------------------------------------------------------------------

// [[Rcpp::export]]
std::string mlpKriging_summary(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->summary();
}

// [[Rcpp::export]]
arma::vec mlpKriging_theta(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->theta();
}

// [[Rcpp::export]]
arma::vec mlpKriging_mlpParams(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->mlp_params();
}

// [[Rcpp::export]]
double mlpKriging_sigma2(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->sigma2();
}

// [[Rcpp::export]]
std::string mlpKriging_objective(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->objective();
}

// [[Rcpp::export]]
double mlpKriging_chol_jitter(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->chol_jitter();
}

// [[Rcpp::export]]
double mlpKriging_model_chol_jitter(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->model_chol_jitter();
}

// [[Rcpp::export]]
std::string mlpKriging_method(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->method();
}

// [[Rcpp::export]]
std::string mlpKriging_kernel(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->kernel();
}

// [[Rcpp::export]]
int mlpKriging_featureDim(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return static_cast<int>(model->feature_dim());
}

// [[Rcpp::export]]
Rcpp::IntegerVector mlpKriging_hiddenDims(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  const auto& hd = model->hidden_dims();
  Rcpp::IntegerVector out(hd.size());
  for (size_t i = 0; i < hd.size(); ++i)
    out[i] = static_cast<int>(hd[i]);
  return out;
}

// [[Rcpp::export]]
std::string mlpKriging_activation(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->activation();
}

// [[Rcpp::export]]
bool mlpKriging_isFitted(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->is_fitted();
}

// [[Rcpp::export]]
arma::mat mlpKriging_X(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->X();
}

// [[Rcpp::export]]
arma::vec mlpKriging_centerX(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return arma::vec(model->centerX().t());
}

// [[Rcpp::export]]
arma::vec mlpKriging_scaleX(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return arma::vec(model->scaleX().t());
}

// [[Rcpp::export]]
arma::vec mlpKriging_y(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->y();
}

// [[Rcpp::export]]
double mlpKriging_centerY(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->centerY();
}

// [[Rcpp::export]]
double mlpKriging_scaleY(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->scaleY();
}

// [[Rcpp::export]]
bool mlpKriging_normalize(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->normalize();
}

// [[Rcpp::export]]
std::string mlpKriging_regmodel(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return Trend::toString(model->regmodel());
}

// [[Rcpp::export]]
arma::mat mlpKriging_F(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->F();
}

// [[Rcpp::export]]
arma::mat mlpKriging_T(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->T();
}

// [[Rcpp::export]]
arma::mat mlpKriging_M(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->M();
}

// [[Rcpp::export]]
arma::vec mlpKriging_z(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->z();
}

// [[Rcpp::export]]
arma::vec mlpKriging_beta(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  return model->beta();
}

// [[Rcpp::export]]
SEXP mlpKriging_copy(SEXP model_ptr) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  auto* clone = new MLPKriging(*model, ExplicitCopySpecifier{});  // deep copy, no refit
  Rcpp::XPtr<MLPKriging> clone_ptr(clone);
  return lk_wrap(clone_ptr, "MLPKriging");
}

// [[Rcpp::export]]
void mlpKriging_save(SEXP model_ptr, std::string filename) {
  MLPKrigingPtr model(lk_xptr(model_ptr));
  model->save(filename);
}
