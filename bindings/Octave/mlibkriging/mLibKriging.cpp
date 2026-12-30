#include "Kriging_binding.hpp"
#include "MLPKriging_binding.hpp"
#include "MultiOutputKriging_binding.hpp"
#include "NestedKriging_binding.hpp"
#include "Optim_binding.hpp"
#include "Params_binding.hpp"
#include "WarpKriging_binding.hpp"
#include "libKriging/Kriging.hpp"
#include "libKriging/KrigingLoader.hpp"
#include "mex.h"  // cf https://fr.mathworks.com/help/
#include "tools/MxException.hpp"
#include "tools/MxMapper.hpp"
#include "tools/string_hash.hpp"

void help_page() {
  mexPrintf(R"(
mLibKriging help page
  the Octave/Matlab interface for libKriging

  see https://github.com/libKriging/libKriging
  
)");
}

/*
 clear all
 y = randn (20,1);
 X = randn (20,1);
 X2 = randn (20,1);
 load "y.mat"
 load "X.mat"
 */
void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) try {
  const char* nm = mexFunctionName();
#ifdef MEX_DEBUG
  mexPrintf("  You called MEX function: %s\n", nm);
  mexPrintf("  with %d inputs and %d outputs\n", nrhs, nlhs);
  // mexCallMATLAB(0, NULL, 1, (mxArray**)&prhs[0], "disp");
#endif
  if (std::strcmp(nm, "mLibKriging") != 0) {
    throw MxException(LOCATION(), "mLibKriging:badMexFunction", "you call mLibKriging with an illegal name");
  }

  if (nrhs < 1)
    return help_page();

  MxMapper input{"Input", std::min(1, nrhs), const_cast<mxArray**>(prhs)};
  std::string command = input.get<std::string>(0, "command");

#ifdef MEX_DEBUG
  mexPrintf("  with command: %s\n", command.c_str());
#endif

  switch (fnv_hash(command)) {
    case "help"_hash:
      return help_page();

    case "class_saved"_hash: {
      MxMapper input{"Input", nrhs - 1, const_cast<mxArray**>(prhs + 1), RequiresArg::Exactly{1}};
      MxMapper output{"Output", nlhs, plhs, RequiresArg::Exactly{1}};
      (void)output;
      const auto filename = input.get<std::string>(0, "filename");
      std::string klass;
      switch (KrigingLoader::describe(filename)) {
        case KrigingLoader::KrigingType::Kriging:
        case KrigingLoader::KrigingType::NuggetKriging:  // Kriging(noise="nugget")
        case KrigingLoader::KrigingType::NoiseKriging:   // Kriging(noise=noise_vector)
          klass = "Kriging";
          break;
        case KrigingLoader::KrigingType::WarpKriging:
          klass = "WarpKriging";
          break;
        case KrigingLoader::KrigingType::MLPKriging:
          klass = "MLPKriging";
          break;
        case KrigingLoader::KrigingType::NestedKriging:
          klass = "NestedKriging";
          break;
        case KrigingLoader::KrigingType::MultiOutputKriging:
          klass = "MultiOutputKriging";
          break;
        case KrigingLoader::KrigingType::Unknown:
          mexErrMsgIdAndTxt("mLibKriging:class_saved", "Unknown Kriging type in file");
      }
      plhs[0] = mxCreateString(klass.c_str());
      return;
    }

    case "Params::new"_hash:
      return ParamsBinding::build(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Params::delete"_hash:
      return ParamsBinding::destroy(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Params::display"_hash:
      return ParamsBinding::display(nlhs, plhs, nrhs - 1, prhs + 1);

    case "Kriging::new"_hash:
      return KrigingBinding::build(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::copy"_hash:
      return KrigingBinding::copy(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::delete"_hash:
      return KrigingBinding::destroy(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::fit"_hash:
      return KrigingBinding::fit(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::predict"_hash:
      return KrigingBinding::predict(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::subsetOfData"_hash:
      return KrigingBinding::subsetOfData(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::simulate"_hash:
      return KrigingBinding::simulate(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::update"_hash:
      return KrigingBinding::update(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::update_simulate"_hash:
      return KrigingBinding::update_simulate(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::summary"_hash:
      return KrigingBinding::summary(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::save"_hash:
      return KrigingBinding::save(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::load"_hash:
      return KrigingBinding::load(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::leaveOneOutFun"_hash:
      return KrigingBinding::leaveOneOutFun(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::leaveOneOutVec"_hash:
      return KrigingBinding::leaveOneOutVec(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::logLikelihoodFun"_hash:
      return KrigingBinding::logLikelihoodFun(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::logMargPostFun"_hash:
      return KrigingBinding::logMargPostFun(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::leaveOneOut"_hash:
      return KrigingBinding::leaveOneOut(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::logLikelihood"_hash:
      return KrigingBinding::logLikelihood(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::logMargPost"_hash:
      return KrigingBinding::logMargPost(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::covMat"_hash:
      return KrigingBinding::covMat(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::model"_hash:
      return KrigingBinding::model(nlhs, plhs, nrhs - 1, prhs + 1);

    case "Kriging::kernel"_hash:
      return KrigingBinding::kernel(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::optim"_hash:
      return KrigingBinding::optim(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::objective"_hash:
      return KrigingBinding::objective(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::chol_jitter"_hash:
      return KrigingBinding::chol_jitter(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::model_chol_jitter"_hash:
      return KrigingBinding::model_chol_jitter(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::nystrom_rank"_hash:
      return KrigingBinding::nystrom_rank(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::vecchia_neighbors"_hash:
      return KrigingBinding::vecchia_neighbors(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::method"_hash:
      return KrigingBinding::method(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::X"_hash:
      return KrigingBinding::X(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::centerX"_hash:
      return KrigingBinding::centerX(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::scaleX"_hash:
      return KrigingBinding::scaleX(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::y"_hash:
      return KrigingBinding::y(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::centerY"_hash:
      return KrigingBinding::centerY(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::scaleY"_hash:
      return KrigingBinding::scaleY(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::normalize"_hash:
      return KrigingBinding::normalize(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::regmodel"_hash:
      return KrigingBinding::regmodel(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::F"_hash:
      return KrigingBinding::F(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::T"_hash:
      return KrigingBinding::T(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::M"_hash:
      return KrigingBinding::M(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::z"_hash:
      return KrigingBinding::z(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::beta"_hash:
      return KrigingBinding::beta(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::is_beta_estim"_hash:
      return KrigingBinding::is_beta_estim(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::theta"_hash:
      return KrigingBinding::theta(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::is_theta_estim"_hash:
      return KrigingBinding::is_theta_estim(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::sigma2"_hash:
      return KrigingBinding::sigma2(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::is_sigma2_estim "_hash:
      return KrigingBinding::is_sigma2_estim(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::noise_model"_hash:
      return KrigingBinding::noise_model(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::nugget"_hash:
      return KrigingBinding::nugget(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::is_nugget_estim"_hash:
      return KrigingBinding::is_nugget_estim(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Kriging::noise"_hash:
      return KrigingBinding::noise(nlhs, plhs, nrhs - 1, prhs + 1);

    case "MultiOutputKriging::new"_hash:
      return MultiOutputKrigingBinding::build(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::new_empty"_hash:
      return MultiOutputKrigingBinding::build_empty(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::delete"_hash:
      return MultiOutputKrigingBinding::destroy(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::fit"_hash:
      return MultiOutputKrigingBinding::fit(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::set_output_coordinates"_hash:
      return MultiOutputKrigingBinding::set_output_coordinates(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::predict"_hash:
      return MultiOutputKrigingBinding::predict(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::simulate"_hash:
      return MultiOutputKrigingBinding::simulate(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::update_simulate"_hash:
      return MultiOutputKrigingBinding::update_simulate(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::update"_hash:
      return MultiOutputKrigingBinding::update(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::leaveOneOutMat"_hash:
      return MultiOutputKrigingBinding::leaveOneOutMat(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::leaveOneOut"_hash:
      return MultiOutputKrigingBinding::leaveOneOut(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::logLikelihood"_hash:
      return MultiOutputKrigingBinding::logLikelihood(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::logLikelihoodFun"_hash:
      return MultiOutputKrigingBinding::logLikelihoodFun(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::leaveOneOutFun"_hash:
      return MultiOutputKrigingBinding::leaveOneOutFun(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::predictCovFactors"_hash:
      return MultiOutputKrigingBinding::predictCovFactors(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::component"_hash:
      return MultiOutputKrigingBinding::component(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::summary"_hash:
      return MultiOutputKrigingBinding::summary(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::kernel"_hash:
      return MultiOutputKrigingBinding::kernel(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::output_model"_hash:
      return MultiOutputKrigingBinding::output_model(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::nb_outputs"_hash:
      return MultiOutputKrigingBinding::nb_outputs(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::X"_hash:
      return MultiOutputKrigingBinding::X(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::Y"_hash:
      return MultiOutputKrigingBinding::Y(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::output_coordinates"_hash:
      return MultiOutputKrigingBinding::output_coordinates(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::regmodel"_hash:
      return MultiOutputKrigingBinding::regmodel(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::normalize"_hash:
      return MultiOutputKrigingBinding::normalize(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::optim"_hash:
      return MultiOutputKrigingBinding::optim(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::objective"_hash:
      return MultiOutputKrigingBinding::objective(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::centerY"_hash:
      return MultiOutputKrigingBinding::centerY(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::scaleY"_hash:
      return MultiOutputKrigingBinding::scaleY(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::theta"_hash:
      return MultiOutputKrigingBinding::theta(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::sigma2"_hash:
      return MultiOutputKrigingBinding::sigma2(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::beta"_hash:
      return MultiOutputKrigingBinding::beta(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::output_cov"_hash:
      return MultiOutputKrigingBinding::output_cov(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::nb_components"_hash:
      return MultiOutputKrigingBinding::nb_components(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::pca_basis"_hash:
      return MultiOutputKrigingBinding::pca_basis(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::pca_explained"_hash:
      return MultiOutputKrigingBinding::pca_explained(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::pca_residual"_hash:
      return MultiOutputKrigingBinding::pca_residual(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::output_theta"_hash:
      return MultiOutputKrigingBinding::output_theta(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::save"_hash:
      return MultiOutputKrigingBinding::save(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MultiOutputKriging::load"_hash:
      return MultiOutputKrigingBinding::load(nlhs, plhs, nrhs - 1, prhs + 1);

    case "NestedKriging::new"_hash:
      return NestedKrigingBinding::build(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::delete"_hash:
      return NestedKrigingBinding::destroy(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::fit"_hash:
      return NestedKrigingBinding::fit(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::predict"_hash:
      return NestedKrigingBinding::predict(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::summary"_hash:
      return NestedKrigingBinding::summary(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::kernel"_hash:
      return NestedKrigingBinding::kernel(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::objective"_hash:
      return NestedKrigingBinding::objective(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::method"_hash:
      return NestedKrigingBinding::method(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::aggregation"_hash:
      return NestedKrigingBinding::aggregation(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::nb_groups"_hash:
      return NestedKrigingBinding::nb_groups(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::theta"_hash:
      return NestedKrigingBinding::theta(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::sigma2"_hash:
      return NestedKrigingBinding::sigma2(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::beta0"_hash:
      return NestedKrigingBinding::beta0(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::X"_hash:
      return NestedKrigingBinding::X(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::y"_hash:
      return NestedKrigingBinding::y(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::groups"_hash:
      return NestedKrigingBinding::groups(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::warping"_hash:
      return NestedKrigingBinding::warping(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::set_predict_chunk"_hash:
      return NestedKrigingBinding::set_predict_chunk(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::set_warp_subsample"_hash:
      return NestedKrigingBinding::set_warp_subsample(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::save"_hash:
      return NestedKrigingBinding::save(nlhs, plhs, nrhs - 1, prhs + 1);
    case "NestedKriging::load"_hash:
      return NestedKrigingBinding::load(nlhs, plhs, nrhs - 1, prhs + 1);

    case "WarpKriging::new"_hash:
      return WarpKrigingBinding::build(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::copy"_hash:
      return WarpKrigingBinding::copy(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::delete"_hash:
      return WarpKrigingBinding::destroy(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::fit"_hash:
      return WarpKrigingBinding::fit(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::predict"_hash:
      return WarpKrigingBinding::predict(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::simulate"_hash:
      return WarpKrigingBinding::simulate(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::update_simulate"_hash:
      return WarpKrigingBinding::update_simulate(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::update"_hash:
      return WarpKrigingBinding::update(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::summary"_hash:
      return WarpKrigingBinding::summary(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::logLikelihoodFun"_hash:
      return WarpKrigingBinding::logLikelihoodFun(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::logLikelihood"_hash:
      return WarpKrigingBinding::logLikelihood(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::kernel"_hash:
      return WarpKrigingBinding::kernel(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::X"_hash:
      return WarpKrigingBinding::X(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::y"_hash:
      return WarpKrigingBinding::y(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::centerX"_hash:
      return WarpKrigingBinding::centerX(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::scaleX"_hash:
      return WarpKrigingBinding::scaleX(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::centerY"_hash:
      return WarpKrigingBinding::centerY(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::scaleY"_hash:
      return WarpKrigingBinding::scaleY(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::normalize"_hash:
      return WarpKrigingBinding::normalize(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::regmodel"_hash:
      return WarpKrigingBinding::regmodel(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::F"_hash:
      return WarpKrigingBinding::F(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::T"_hash:
      return WarpKrigingBinding::T(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::M"_hash:
      return WarpKrigingBinding::M(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::z"_hash:
      return WarpKrigingBinding::z(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::beta"_hash:
      return WarpKrigingBinding::beta(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::noise"_hash:
      return WarpKrigingBinding::noise(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::warp_params"_hash:
      return WarpKrigingBinding::warp_params(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::optim"_hash:
      return WarpKrigingBinding::optim(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::objective"_hash:
      return WarpKrigingBinding::objective(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::chol_jitter"_hash:
      return WarpKrigingBinding::chol_jitter(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::model_chol_jitter"_hash:
      return WarpKrigingBinding::model_chol_jitter(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::method"_hash:
      return WarpKrigingBinding::method(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::covMat"_hash:
      return WarpKrigingBinding::covMat(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::theta"_hash:
      return WarpKrigingBinding::theta(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::sigma2"_hash:
      return WarpKrigingBinding::sigma2(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::is_fitted"_hash:
      return WarpKrigingBinding::is_fitted(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::feature_dim"_hash:
      return WarpKrigingBinding::feature_dim(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::warping"_hash:
      return WarpKrigingBinding::warping(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::save"_hash:
      return WarpKrigingBinding::save(nlhs, plhs, nrhs - 1, prhs + 1);
    case "WarpKriging::load"_hash:
      return WarpKrigingBinding::load(nlhs, plhs, nrhs - 1, prhs + 1);

    case "MLPKriging::new"_hash:
      return MLPKrigingBinding::build(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::delete"_hash:
      return MLPKrigingBinding::destroy(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::fit"_hash:
      return MLPKrigingBinding::fit(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::predict"_hash:
      return MLPKrigingBinding::predict(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::simulate"_hash:
      return MLPKrigingBinding::simulate(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::update_simulate"_hash:
      return MLPKrigingBinding::update_simulate(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::update"_hash:
      return MLPKrigingBinding::update(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::summary"_hash:
      return MLPKrigingBinding::summary(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::logLikelihoodFun"_hash:
      return MLPKrigingBinding::logLikelihoodFun(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::logLikelihood"_hash:
      return MLPKrigingBinding::logLikelihood(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::kernel"_hash:
      return MLPKrigingBinding::kernel(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::method"_hash:
      return MLPKrigingBinding::method(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::X"_hash:
      return MLPKrigingBinding::X(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::y"_hash:
      return MLPKrigingBinding::y(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::centerX"_hash:
      return MLPKrigingBinding::centerX(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::scaleX"_hash:
      return MLPKrigingBinding::scaleX(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::centerY"_hash:
      return MLPKrigingBinding::centerY(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::scaleY"_hash:
      return MLPKrigingBinding::scaleY(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::normalize"_hash:
      return MLPKrigingBinding::normalize(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::regmodel"_hash:
      return MLPKrigingBinding::regmodel(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::F"_hash:
      return MLPKrigingBinding::F(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::T"_hash:
      return MLPKrigingBinding::T(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::M"_hash:
      return MLPKrigingBinding::M(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::z"_hash:
      return MLPKrigingBinding::z(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::beta"_hash:
      return MLPKrigingBinding::beta(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::mlp_params"_hash:
      return MLPKrigingBinding::mlp_params(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::theta"_hash:
      return MLPKrigingBinding::theta(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::sigma2"_hash:
      return MLPKrigingBinding::sigma2(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::is_fitted"_hash:
      return MLPKrigingBinding::is_fitted(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::feature_dim"_hash:
      return MLPKrigingBinding::feature_dim(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::hidden_dims"_hash:
      return MLPKrigingBinding::hidden_dims(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::activation"_hash:
      return MLPKrigingBinding::activation(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::objective"_hash:
      return MLPKrigingBinding::objective(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::chol_jitter"_hash:
      return MLPKrigingBinding::chol_jitter(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::model_chol_jitter"_hash:
      return MLPKrigingBinding::model_chol_jitter(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::copy"_hash:
      return MLPKrigingBinding::copy(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::save"_hash:
      return MLPKrigingBinding::save(nlhs, plhs, nrhs - 1, prhs + 1);
    case "MLPKriging::load"_hash:
      return MLPKrigingBinding::load(nlhs, plhs, nrhs - 1, prhs + 1);

    case "Optim::is_reparametrized"_hash:
      return OptimBinding::is_reparametrized(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::use_reparametrize"_hash:
      return OptimBinding::use_reparametrize(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::get_theta_lower_factor"_hash:
      return OptimBinding::get_theta_lower_factor(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::set_theta_lower_factor"_hash:
      return OptimBinding::set_theta_lower_factor(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::get_theta_upper_factor"_hash:
      return OptimBinding::get_theta_upper_factor(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::set_theta_upper_factor"_hash:
      return OptimBinding::set_theta_upper_factor(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::get_flat_start_correlation"_hash:
      return OptimBinding::get_flat_start_correlation(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::set_flat_start_correlation"_hash:
      return OptimBinding::set_flat_start_correlation(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::variogram_bounds_heuristic_used"_hash:
      return OptimBinding::variogram_bounds_heuristic_used(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::use_variogram_bounds_heuristic"_hash:
      return OptimBinding::use_variogram_bounds_heuristic(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::get_theta_upper_limit_factor"_hash:
      return OptimBinding::get_theta_upper_limit_factor(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::set_theta_upper_limit_factor"_hash:
      return OptimBinding::set_theta_upper_limit_factor(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::get_log_level"_hash:
      return OptimBinding::get_log_level(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::set_log_level"_hash:
      return OptimBinding::set_log_level(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::get_max_iteration"_hash:
      return OptimBinding::get_max_iteration(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::set_max_iteration"_hash:
      return OptimBinding::set_max_iteration(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::get_max_restart"_hash:
      return OptimBinding::get_max_restart(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::set_max_restart"_hash:
      return OptimBinding::set_max_restart(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::get_gradient_tolerance"_hash:
      return OptimBinding::get_gradient_tolerance(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::set_gradient_tolerance"_hash:
      return OptimBinding::set_gradient_tolerance(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::get_objective_rel_tolerance"_hash:
      return OptimBinding::get_objective_rel_tolerance(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Optim::set_objective_rel_tolerance"_hash:
      return OptimBinding::set_objective_rel_tolerance(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::get_num_threads_percent"_hash:
      return ParallelBinding::get_num_threads_percent(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::set_num_threads_percent"_hash:
      return ParallelBinding::set_num_threads_percent(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::get_num_threads"_hash:
      return ParallelBinding::get_num_threads(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::get_thread_pool_size"_hash:
      return ParallelBinding::get_thread_pool_size(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::set_thread_pool_size"_hash:
      return ParallelBinding::set_thread_pool_size(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::get_thread_start_delay_ms"_hash:
      return ParallelBinding::get_thread_start_delay_ms(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::set_thread_start_delay_ms"_hash:
      return ParallelBinding::set_thread_start_delay_ms(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::get_blas_threads_min_n"_hash:
      return ParallelBinding::get_blas_threads_min_n(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::set_blas_threads_min_n"_hash:
      return ParallelBinding::set_blas_threads_min_n(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::get_omp_min_rows"_hash:
      return ParallelBinding::get_omp_min_rows(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::set_omp_min_rows"_hash:
      return ParallelBinding::set_omp_min_rows(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::blas_backend"_hash:
      return ParallelBinding::blas_backend(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::blas_num_threads"_hash:
      return ParallelBinding::blas_num_threads(nlhs, plhs, nrhs - 1, prhs + 1);
    case "Parallel::omp_enabled"_hash:
      return ParallelBinding::omp_enabled(nlhs, plhs, nrhs - 1, prhs + 1);
    case "LinearAlgebra::get_chol_jitter"_hash:
      return LinearAlgebraBinding::get_chol_jitter(nlhs, plhs, nrhs - 1, prhs + 1);
    case "LinearAlgebra::set_chol_jitter"_hash:
      return LinearAlgebraBinding::set_chol_jitter(nlhs, plhs, nrhs - 1, prhs + 1);
    case "LinearAlgebra::get_num_nugget"_hash:
      return LinearAlgebraBinding::get_num_nugget(nlhs, plhs, nrhs - 1, prhs + 1);
    case "LinearAlgebra::set_num_nugget"_hash:
      return LinearAlgebraBinding::set_num_nugget(nlhs, plhs, nrhs - 1, prhs + 1);
    case "LinearAlgebra::set_chol_warning"_hash:
      return LinearAlgebraBinding::set_chol_warning(nlhs, plhs, nrhs - 1, prhs + 1);
    case "LinearAlgebra::check_chol_rcond"_hash:
      return LinearAlgebraBinding::check_chol_rcond(nlhs, plhs, nrhs - 1, prhs + 1);
    case "LinearAlgebra::chol_rcond_checked"_hash:
      return LinearAlgebraBinding::chol_rcond_checked(nlhs, plhs, nrhs - 1, prhs + 1);
    case "LinearAlgebra::check"_hash:
      return LinearAlgebraBinding::check(nlhs, plhs, nrhs - 1, prhs + 1);

    default:
      throw MxException(LOCATION(), "mLibKriging:noRoute", "No route to such command [", command, "]");
  }
} catch (MxException& e) {
  mexErrMsgIdAndTxt(e.id, e.msg.c_str());
} catch (std::exception& e) {
  mexErrMsgIdAndTxt("mLibKriging:kernelException", e.what());
} catch (...) {  // catch everything even end-of-scope event
  mexErrMsgIdAndTxt("mLibKriging:exception", "unexpected exception");
}
