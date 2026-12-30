#include "MLPKriging_binding.hpp"

#include "libKriging/MLPKriging.hpp"
#include "libKriging/Trend.hpp"

#include <map>
#include <memory>
#include <string>
#include "common_binding.hpp"
#include "tools/MxMapper.hpp"
#include "tools/ObjectAccessor.hpp"

using libKriging::MLPKriging;

// Convert a MATLAB struct to std::map<std::string, std::string>
static std::map<std::string, std::string> structToStringMap(const mxArray* s) {
  std::map<std::string, std::string> result;
  if (s == nullptr || mxIsEmpty(s))
    return result;
  if (!mxIsStruct(s)) {
    throw MxException(LOCATION(), "mLibKriging:badType", "parameters must be a struct");
  }
  int nfields = mxGetNumberOfFields(s);
  for (int i = 0; i < nfields; ++i) {
    const char* fname = mxGetFieldNameByNumber(s, i);
    mxArray* val = mxGetFieldByNumber(s, 0, i);
    if (val == nullptr)
      continue;
    char* str = mxStringOrCharToString(val);
    if (str == nullptr) {
      if (mxIsNumeric(val) && mxGetNumberOfElements(val) == 1) {
        double dval = mxGetScalar(val);
        result[fname] = std::to_string(dval);
      } else {
        throw MxException(
            LOCATION(), "mLibKriging:badType", "parameter value for '", fname, "' must be a string or scalar");
      }
    } else {
      result[fname] = std::string(str);
      mxFree(str);
    }
  }
  return result;
}

// Split a MATLAB parameters struct into typed MLPKriging parameters (theta, mlp_params as numeric
// vectors) and string tuning options (max_iter_adam, lr, ...).
static void splitParameters(const mxArray* s,
                            MLPKriging::Parameters& mparams,
                            std::map<std::string, std::string>& tuning) {
  if (s == nullptr || mxIsEmpty(s))
    return;
  if (!mxIsStruct(s)) {
    throw MxException(LOCATION(), "mLibKriging:badType", "parameters must be a struct");
  }
  int nfields = mxGetNumberOfFields(s);
  for (int i = 0; i < nfields; ++i) {
    const char* fname = mxGetFieldNameByNumber(s, i);
    mxArray* val = mxGetFieldByNumber(s, 0, i);
    if (val == nullptr)
      continue;
    const std::string key{fname};
    if (key == "theta" || key == "mlp_params") {
      if (!mxIsDouble(val) || mxIsComplex(val))
        throw MxException(LOCATION(), "mLibKriging:badType", "parameter '", fname, "' must be a real double vector");
      if (mxIsEmpty(val))
        continue;
      const double* p = mxGetPr(val);
      arma::vec v(p, mxGetNumberOfElements(val));
      if (key == "theta")
        mparams.theta = v;
      else
        mparams.mlp_params = v;
      continue;
    }
    if (key == "warp_params") {  // the WarpKriging name, refused by MLPKriging::fit with a pointer to mlp_params
      tuning[key] = "";
      continue;
    }
    std::map<std::string, std::string> one;
    mxArray* sub = mxCreateStructMatrix(1, 1, 0, nullptr);
    mxAddField(sub, fname);
    mxSetField(sub, 0, fname, mxDuplicateArray(val));
    one = structToStringMap(sub);
    mxDestroyArray(sub);
    tuning.insert(one.begin(), one.end());
  }
}

// Convert an arma::rowvec of doubles (as given by the user) to std::vector<arma::uword>
static std::vector<arma::uword> toUwordVec(const arma::rowvec& v) {
  std::vector<arma::uword> out;
  out.reserve(v.n_elem);
  for (arma::uword i = 0; i < v.n_elem; ++i) {
    out.push_back(static_cast<arma::uword>(v(i)));
  }
  return out;
}

static mxArray* uwordVecToMat(const std::vector<arma::uword>& v) {
  mxArray* a = mxCreateDoubleMatrix(1, v.size(), mxREAL);
  double* p = mxGetPr(a);
  for (size_t i = 0; i < v.size(); ++i)
    p[i] = static_cast<double>(v[i]);
  return a;
}

namespace MLPKrigingBinding {

void build(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  // args: y, X, hidden_dims, d_out, activation, kernel, [regmodel], [normalize], [optim], [objective],
  // [parameters_struct], [method] (only "exact" is implemented for MLPKriging)
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Range{3, 12}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto y_vec = input.get<arma::vec>(0, "y vector");
  auto X_mat = input.get<arma::mat>(1, "X matrix");
  auto hidden_dims = toUwordVec(input.get<arma::rowvec>(2, "hidden_dims vector"));
  auto d_out = static_cast<arma::uword>(input.getOptional<double>(3, "d_out").value_or(2.0));
  auto activation = input.getOptional<std::string>(4, "activation").value_or("selu");
  auto kernel = input.getOptional<std::string>(5, "kernel").value_or("gauss");
  auto regmodel = input.getOptional<std::string>(6, "regression model").value_or("constant");
  auto normalize = input.getOptional<bool>(7, "normalize").value_or(false);
  auto optim = input.getOptional<std::string>(8, "optim").value_or("BFGS4");
  auto objective = input.getOptional<std::string>(9, "objective").value_or("LL");
  MLPKriging::Parameters mparams;
  std::map<std::string, std::string> tuning;
  if (nrhs > 10)
    splitParameters(prhs[10], mparams, tuning);
  auto method = input.getOptional<std::string>(11, "method").value_or("exact");
  auto mk = std::make_unique<MLPKriging>(hidden_dims, d_out, activation, kernel);
  mk->fit(y_vec, X_mat, Trend::fromString(regmodel), normalize, optim, objective, mparams, tuning, method);
  output.set(0, ObjectCollector::registerObject(mk.release()), "new object reference");
}

void destroy(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  destroyObject(input.get<uint64_t>(0, "object reference"));
  output.set(0, EmptyObject{}, "deleted object reference");
}

void fit(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Range{3, 9}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{0}};
  auto regmodel = input.getOptional<std::string>(3, "regression model").value_or("constant");
  auto normalize = input.getOptional<bool>(4, "normalize").value_or(false);
  auto optim = input.getOptional<std::string>(5, "optim").value_or("BFGS4");
  auto objective = input.getOptional<std::string>(6, "objective").value_or("LL");
  MLPKriging::Parameters mparams;
  std::map<std::string, std::string> tuning;
  if (nrhs > 7)
    splitParameters(prhs[7], mparams, tuning);
  auto method = input.getOptional<std::string>(8, "method").value_or("exact");
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  mk->fit(input.get<arma::vec>(1, "y vector"),
          input.get<arma::mat>(2, "X matrix"),
          Trend::fromString(regmodel),
          normalize,
          optim,
          objective,
          mparams,
          tuning,
          method);
}

void predict(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Range{2, 6}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Range{1, 5}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");

  const bool return_stdev = flag_output_compliance(input, 2, "return_stdev", output, 1);
  const bool return_cov = flag_output_compliance(input, 3, "return_cov", output, 2);
  const bool return_deriv = flag_output_compliance(input, 4, "return_deriv", output, 3);
  // method: "exact" (default), "iterative" or "iterative(rank)"
  const auto method = input.getOptional<std::string>(5, "method").value_or("exact");

  auto [y_pred, stdev_pred, cov_pred, mean_deriv, stdev_deriv]
      = mk->predict(input.get<arma::mat>(1, "X_n matrix"), return_stdev, return_cov, return_deriv, method);
  output.set(0, y_pred, "predicted y");
  output.setOptional(1, stdev_pred, "predicted stdev");
  output.setOptional(2, cov_pred, "predicted cov");
  output.setOptional(3, mean_deriv, "predicted mean derivative");
  output.setOptional(4, stdev_deriv, "predicted stdev derivative");
}

void simulate(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Range{4, 6}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  auto nsim = input.get<int32_t>(1, "nsim");
  auto seed = input.get<int32_t>(2, "seed");
  bool will_update = input.getOptional<bool>(4, "will_update").value_or(false);
  // simulate(ref, nsim, seed, X_n [, will_update [, with_noise]]): with_noise
  // holds observation-noise VARIANCES (raw y scale, like the fit's noise), a
  // scalar or one per row of X_n; empty / omitted: no noise. Negative / NaN
  // values raise (std::invalid_argument)
  auto with_noise = input.getOptional<arma::vec>(5, "with_noise").value_or(arma::vec{});
  auto result = mk->simulate(nsim, seed, input.get<arma::mat>(3, "X_n matrix"), will_update, with_noise);
  output.set(0, result, "simulated values");
}

void update_simulate(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{3}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  auto result = mk->update_simulate(input.get<arma::vec>(1, "y_u"), input.get<arma::mat>(2, "X_u"));
  output.set(0, result, "updated simulated values");
}

void update(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Range{3, 4}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{0}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  bool refit = input.getOptional<bool>(3, "refit").value_or(true);
  mk->update(input.get<arma::vec>(1, "y vector"), input.get<arma::mat>(2, "X matrix"), refit);
}

void summary(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Range{0, 1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  auto desc = mk->summary();
  if (output.count() == 0) {
    mexPrintf("%s\n", desc.c_str());
  } else {
    output.set(0, desc, "summary string");
  }
}

void logLikelihoodFun(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Range{2, 3}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Range{1, 2}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");

  const bool return_grad = flag_output_compliance(input, 2, "return_grad", output, 1);

  auto [ll, grad] = mk->logLikelihoodFun(input.get<arma::vec>(1, "theta vector"), return_grad);
  output.set(0, ll, "log-likelihood value");
  output.setOptional(1, grad, "log-likelihood gradient");
}

void logLikelihood(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->logLikelihood(), "log-likelihood value");
}

void kernel(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->kernel(), "kernel name");
}

void method(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->method(), "method name");
}

void X(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->X(), "X matrix");
}

void y(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->y(), "y vector");
}

void centerX(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->centerX(), "centerX");
}

void scaleX(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->scaleX(), "scaleX");
}

void centerY(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->centerY(), "centerY");
}

void scaleY(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->scaleY(), "scaleY");
}

void normalize(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->normalize(), "normalize");
}

void regmodel(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, Trend::toString(mk->regmodel()), "regmodel");
}

void F(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->F(), "F");
}

void T(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->T(), "T");
}

void M(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->M(), "M");
}

void z(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->z(), "z");
}

void beta(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->beta(), "beta");
}

void mlp_params(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->mlp_params(), "mlp_params vector");
}

void theta(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->theta(), "theta vector");
}

void sigma2(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->sigma2(), "sigma2 value");
}

void is_fitted(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->is_fitted(), "is_fitted flag");
}

void feature_dim(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, static_cast<double>(mk->feature_dim()), "feature dimension");
}

void hidden_dims(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  if (nlhs < 1) {
    throw MxException(LOCATION(), "mLibKriging:badOutput", "hidden_dims requires at least one output");
  }
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  plhs[0] = uwordVecToMat(mk->hidden_dims());
}

void activation(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->activation(), "activation name");
}

void objective(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->objective(), "objective");
}

void chol_jitter(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->chol_jitter(), "chol_jitter");
}

void model_chol_jitter(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  output.set(0, mk->model_chol_jitter(), "model_chol_jitter");
}

void copy(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  const auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  auto mk_copy = buildObject<MLPKriging>(*mk, ExplicitCopySpecifier{});  // deep copy, no refit
  output.set(0, mk_copy, "copied object reference");
}

void save(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{2}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{0}};
  auto* mk = input.getObjectFromRef<MLPKriging>(0, "MLPKriging reference");
  const auto filename = input.get<std::string>(1, "filename");
  mk->save(filename);
}

void load(int nlhs, mxArray** plhs, int nrhs, const mxArray** prhs) {
  MxMapper input{"Input",
                 nrhs,
                 const_cast<mxArray**>(prhs),  // NOLINT(cppcoreguidelines-pro-type-const-cast)
                 RequiresArg::Exactly{1}};
  MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
  const auto filename = input.get<std::string>(0, "filename");
  auto mk = buildObject<MLPKriging>(MLPKriging::load(filename));
  output.set(0, mk, "new object reference");
}

}  // namespace MLPKrigingBinding
