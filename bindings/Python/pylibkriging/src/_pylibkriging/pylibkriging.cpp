#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // required to use std::nullopt as default value

#include "libKriging/utils/lk_armadillo.hpp"

#include <carma>
#include <cstdlib>
#include <iostream>
#include <libKriging/KrigingLoader.hpp>
#include <libKriging/LinearAlgebra.hpp>
#include <libKriging/Optim.hpp>
#include <libKriging/Parallel.hpp>
#include <mutex>
#include <unordered_set>
#include <vector>

// Should be included Only in Debug build
#include "ArrayBindingTest.hpp"
#include "DictTest.hpp"

#include "Kriging_binding.hpp"
#include "MLPKriging_binding.hpp"
#include "MultiOutputKriging_binding.hpp"
#include "NestedKriging_binding.hpp"
#include "RandomGenerator.hpp"
#include "WarpKriging_binding.hpp"

// Windows Debug builds link the debug CRT (ucrtbased.dll), whose default
// error-reporting mode pops a blocking modal MessageBox on heap-corruption
// detection (see issue #354). In headless CI that dialog can never be
// dismissed, turning a real bug into a silent multi-hour timeout instead of
// a fast, diagnosable failure. Redirect CRT reports to stderr so any such
// issue fails loudly and immediately instead of hanging.
#if defined(_MSC_VER) && defined(_DEBUG)
#include <crtdbg.h>
namespace {
struct Debug354ReportModeInit {
  Debug354ReportModeInit() {
    _CrtSetReportMode(_CRT_WARN, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_WARN, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
  }
} debug354_report_mode_init;
}  // namespace
#endif

// To compare string at compile time (before latest C++)
constexpr bool strings_equal(char const* a, char const* b) {
  return *a == *b && (*a == '\0' || strings_equal(a + 1, b + 1));
}

namespace py = pybind11;

// Allocator handed to libKriging (lkalloc), hence used by every Armadillo
// allocation of the library and of this module.
//
// numpy's PyDataMem_NEW/FREE (cnalloc::npy_malloc/npy_free) report to
// tracemalloc, which takes the GIL. libKriging also allocates from worker
// threads (OpenMP regions, multistart std::threads) while the calling Python
// thread still holds the GIL and waits for them: routing those allocations to
// numpy deadlocks (e.g. NestedKriging NK predict, WarpKriging "BFGS<k>").
//
// So numpy is only used from a thread holding the GIL; other threads use
// std::malloc/std::free. A pointer is always released by the C runtime that
// allocated it (they can differ on Windows, e.g. a debug module next to a
// release numpy): blocks from std::malloc are registered, and a numpy block
// released without the GIL is queued, then freed at the next call made with
// the GIL.
namespace {
std::mutex g_alloc_mutex;
std::unordered_set<void*> g_raw_blocks;  // from std::malloc, without the GIL
std::vector<void*> g_deferred_npy_free;  // numpy blocks released without the GIL

void flush_deferred_npy_free() {  // GIL held
  std::vector<void*> todo;
  {
    std::lock_guard<std::mutex> lock(g_alloc_mutex);
    if (g_deferred_npy_free.empty())
      return;
    todo.swap(g_deferred_npy_free);
  }
  for (void* ptr : todo)
    cnalloc::npy_free(ptr);
}

void* gil_aware_malloc(size_t n_bytes) {
  if (PyGILState_Check()) {
    flush_deferred_npy_free();
    return cnalloc::npy_malloc(n_bytes);
  }
  void* ptr = std::malloc(n_bytes);
  if (ptr != nullptr) {
    std::lock_guard<std::mutex> lock(g_alloc_mutex);
    g_raw_blocks.insert(ptr);
  }
  return ptr;
}

void gil_aware_free(void* ptr) {
  if (ptr == nullptr)
    return;
  {
    std::lock_guard<std::mutex> lock(g_alloc_mutex);
    auto it = g_raw_blocks.find(ptr);
    if (it != g_raw_blocks.end()) {
      g_raw_blocks.erase(it);
      std::free(ptr);
      return;
    }
    if (!PyGILState_Check()) {
      g_deferred_npy_free.push_back(ptr);
      return;
    }
  }
  cnalloc::npy_free(ptr);
  flush_deferred_npy_free();
}
}  // namespace

static py::object load_any(const std::string& filename) {
  auto ktype = KrigingLoader::describe(filename);
  switch (ktype) {
    case KrigingLoader::KrigingType::Kriging:
    case KrigingLoader::KrigingType::NuggetKriging:  // Kriging(noise="nugget")
    case KrigingLoader::KrigingType::NoiseKriging:   // Kriging(noise=noise_vector)
      return py::cast(PyKriging::load(filename));
    case KrigingLoader::KrigingType::WarpKriging:
      return py::cast(PyWarpKriging::load(filename));
    case KrigingLoader::KrigingType::MLPKriging:
      return py::cast(PyMLPKriging::load(filename));
    case KrigingLoader::KrigingType::NestedKriging:
      return py::cast(PyNestedKriging::load(filename));
    case KrigingLoader::KrigingType::MultiOutputKriging:
      return py::cast(PyMultiOutputKriging::load(filename));
    default:
      throw std::runtime_error("Unknown Kriging type in file: " + filename);
  }
}

PYBIND11_MODULE(_pylibkriging, m) {
  // to avoid mixing allocators from default libKriging and Python
  lkalloc::set_allocation_functions(gil_aware_malloc, gil_aware_free);

  m.doc() = R"pbdoc(
        pylibkriging example plugin
        -----------------------

        .. currentmodule:: pylibkriging

        .. autosummary::
           :toctree: _generate

           add
           subtract
    )pbdoc";

  if constexpr (strings_equal(BUILD_TYPE, "Debug")) {
    m.def("direct_binding", &direct_binding, R"pbdoc(
        Pure Numpy debugging demo

    )pbdoc");

    m.def("one_side_carma_binding", &one_side_carma_binding, R"pbdoc(
        Arma debugging demo

    )pbdoc");

    m.def("two_side_carma_binding", &two_side_carma_binding, R"pbdoc(
            libkriging link debugging demo
    
    )pbdoc");

    m.def("check_dict_entry", &check_dict_entry, R"pbdoc(libkriging dict debugging demo)pbdoc");
  }

  m.attr("__version__") = KRIGING_VERSION_INFO;
  m.attr("__build_type__") = BUILD_TYPE;

  m.def("load", &load_any, py::arg("filename"), "Load any Kriging model from file, auto-detecting its class.");

  // Basic tools
  py::class_<RandomGenerator>(m, "RandomGenerator")
      .def(py::init<unsigned int>())
      .def("uniform", &RandomGenerator::uniform);

  py::enum_<Trend::RegressionModel>(m, "RegressionModel")
      .value("None", Trend::RegressionModel::None)
      .value("Constant", Trend::RegressionModel::Constant)
      .value("Linear", Trend::RegressionModel::Linear)
      .value("Interactive", Trend::RegressionModel::Interactive)
      .value("Quadratic", Trend::RegressionModel::Quadratic)
      .export_values();

  const std::string default_regmodel = "constant";

  const bool default_normalize = false;
  const std::string default_optim = "BFGS";  // NestedKriging
  const std::string default_kriging_optim = "BFGS4";
  const std::string default_objective = "LL";

  py::class_<Kriging::Parameters>(m, "KrigingParameters")
      .def(py::init<>())
      .def(py::init<std::optional<double>,
                    bool,
                    std::optional<arma::mat>,
                    bool,
                    std::optional<arma::vec>,
                    bool,
                    std::optional<double>,
                    bool>(),
           py::arg("sigma2") = std::nullopt,
           py::arg("is_sigma2_estim") = true,
           py::arg("theta") = std::nullopt,
           py::arg("is_theta_estim") = true,
           py::arg("beta") = std::nullopt,
           py::arg("is_beta_estim") = true,
           py::arg("nugget") = std::nullopt,
           py::arg("is_nugget_estim") = true);

  // Unified Kriging wrapper supporting None/Nugget/Heterogeneous noise modes
  py::class_<PyKriging>(m, "WrappedPyKriging")
      .def(py::init<const std::string&>(), py::arg("kernel"))
      .def(py::init<const std::string&, const std::string&>(), py::arg("kernel"), py::arg("noise_model"))
      .def(py::init<const py::array_t<double>&,
                    const py::array_t<double>&,
                    const std::string&,
                    const std::string&,
                    bool,
                    const std::string&,
                    const std::string&,
                    const py::dict&,
                    const py::object&,
                    const std::string&>(),
           py::arg("y"),
           py::arg("X"),
           py::arg("kernel"),
           py::arg("regmodel") = default_regmodel,
           py::arg("normalize") = default_normalize,
           py::arg("optim") = default_kriging_optim,
           py::arg("objective") = default_objective,
           py::arg("parameters") = py::dict{},
           py::arg("noise") = py::none(),
           py::arg("method") = "exact")
      .def(py::init<const PyKriging&>())
      .def("copy", &PyKriging::copy)
      .def("fit",
           &PyKriging::fit,
           py::arg("y"),
           py::arg("X"),
           py::arg("regmodel") = default_regmodel,
           py::arg("normalize") = default_normalize,
           py::arg("optim") = default_kriging_optim,
           py::arg("objective") = default_objective,
           py::arg("parameters") = py::dict{},
           py::arg("noise") = py::none(),
           py::arg("method") = "exact",
           R"pbdoc(Fit on (X, y). fit method: "exact" (default), "vecchia" / "vecchia(m)" (Vecchia approximation, m
neighbors, default 30) or "nystrom" / "nystrom(k)" (rank-k Nystrom, default 50). An approximate
fit keeps no exact factorization: predict / simulate / logLikelihood / leaveOneOut / logMargPost then take
the same method. Objectives "LL", "LOO" and "LMP" all have approximate versions; with objective "LL" both
methods also support noise ("nugget" or a heterogeneous noise vector), "LOO" / "LMP" with an approximate
method are noise-free only. objective="LLVecchia(m)" / "LLNystrom(k)" (aliases removed in 2.0) raise
ValueError: use objective="LL" with method="vecchia(m)" / "nystrom(k)".)pbdoc")
      .def("predict",
           &PyKriging::predict,
           py::arg("X"),
           py::arg("return_stdev") = true,
           py::arg("return_cov") = false,
           py::arg("return_deriv") = false,
           py::arg("method") = "exact",
           R"pbdoc(Prediction at X. method: "exact" (default, needs a method="exact" fit),
"vecchia" / "vecchia(m)" (local Vecchia predictor, usable after any fit) or "nystrom" (needs a
method="nystrom" fit); the approximate methods return mean / stdev only. Nothing is chosen
implicitly: on a Vecchia or Nystrom fit, "exact" raises.)pbdoc")
      .def_static("subsetOfData",
                  &PyKriging::subsetOfData,
                  py::arg("X"),
                  py::arg("n_max"),
                  py::arg("method") = "kmeans",
                  py::arg("seed") = 123,
                  R"pbdoc(Subset-of-data pre-fit reduction: select n_max rows of X (k-means
centroids snapped to the nearest real point, or a uniform random subsample),
returned as 0-based row-indices into X. Meant as a cheap pre-fit reduction
for large designs: fit on X[idx], y[idx] instead of the full data. Unlike
the vecchia / nystrom methods (which still use every point), this
discards n - n_max points outright.)pbdoc")
      .def("simulate",
           &PyKriging::simulate,
           py::arg("nsim") = 1,
           py::arg("seed") = 123,
           py::arg("X"),
           py::arg("will_update") = false,
           py::arg("with_noise") = py::none(),
           py::arg("method") = "exact",
           R"pbdoc(Conditional simulations at X. method: "exact" (default), "vecchia" /
"vecchia(m)" or "nystrom" (see predict); will_update needs "exact", with_noise
(True / False: with / without the nugget, default True for a nugget model as in
R / Julia / C++, with every method; array or scalar: observation-noise
VARIANCES, like fit's noise).)pbdoc")
      .def("update",
           &PyKriging::update,
           py::arg("y_u"),
           py::arg("X_u"),
           py::arg("refit") = true,
           py::arg("noise_u") = py::none(),
           "Add (y_u, X_u) to the data (refit: re-estimate the parameters). A heterogeneous noise model needs "
           "noise_u (noise variances of the new points): without it, raises ValueError.")
      .def("update_simulate",
           &PyKriging::update_simulate,
           py::arg("y_u"),
           py::arg("X_u"),
           py::arg("noise_u") = py::none(),
           "Condition the paths of the last simulate(..., will_update=True) on (y_u, X_u). A heterogeneous noise "
           "model needs noise_u (noise variances of the new points): without it, raises ValueError. fit / update "
           "drop the last simulate: call simulate(..., will_update=True) again (otherwise raises RuntimeError).")
      .def("summary", &PyKriging::summary)
      .def("save", &PyKriging::save)
      .def_static("load", &PyKriging::load)
      .def("leaveOneOutFun",
           &PyKriging::leaveOneOutFun,
           py::arg("theta"),
           py::arg("return_grad") = false,
           py::arg("bench") = false)
      .def("leaveOneOutVec",
           &PyKriging::leaveOneOutVec,
           py::arg("theta"),
           py::arg("method") = "exact",
           "Leave-one-out (mean, stdev) at theta; method: \"exact\" (default), \"vecchia\" or \"nystrom\" "
           "(LOO under the approximate joint law, requires a fit with that method).")
      .def("logLikelihoodFun",
           &PyKriging::logLikelihoodFun,
           py::arg("theta"),
           py::arg("return_grad") = false,
           py::arg("bench") = false,
           "Log-likelihood at theta: (value, gradient if return_grad); bench prints the timings of the steps.")
      .def("logMargPostFun",
           &PyKriging::logMargPostFun,
           py::arg("theta"),
           py::arg("return_grad") = false,
           py::arg("bench") = false)
      .def("logLikelihood",
           &PyKriging::logLikelihood,
           py::arg("method") = "exact",
           "Log-likelihood at the fitted parameters; method: \"exact\" (default), \"vecchia\" "
           "(requires a method=\"vecchia\" fit) or \"nystrom\" (requires a method=\"nystrom\" fit).")
      .def("logMargPost",
           &PyKriging::logMargPost,
           py::arg("method") = "exact",
           "Log-marginal posterior at the fitted parameters; method: \"exact\" (default), \"vecchia\" "
           "(requires a method=\"vecchia\" fit) or \"nystrom\" (requires a method=\"nystrom\" fit).")
      .def("leaveOneOut",
           &PyKriging::leaveOneOut,
           py::arg("method") = "exact",
           "Leave-one-out criterion at the fitted parameters; method: \"exact\" (default), \"vecchia\" "
           "(requires a method=\"vecchia\" fit) or \"nystrom\" (requires a method=\"nystrom\" fit).")
      .def("covMat", &PyKriging::covMat)
      .def("model", &PyKriging::model)

      .def("kernel", &PyKriging::kernel)
      .def("optim", &PyKriging::optim)
      .def("objective", &PyKriging::objective)
      .def("chol_jitter", &PyKriging::chol_jitter, "Diagonal jitter of the fit (logLikelihood).")
      .def("model_chol_jitter",
           &PyKriging::model_chol_jitter,
           "Diagonal jitter of the committed model (predict / simulate / update).")
      .def("method", &PyKriging::method, "Fit method: \"exact\", \"vecchia(m)\" or \"nystrom(k)\".")
      .def("nystrom_rank", &PyKriging::nystrom_rank)
      .def("vecchia_neighbors", &PyKriging::vecchia_neighbors)
      .def("X", &PyKriging::X)
      .def("centerX", &PyKriging::centerX)
      .def("scaleX", &PyKriging::scaleX)
      .def("y", &PyKriging::y)
      .def("centerY", &PyKriging::centerY)
      .def("scaleY", &PyKriging::scaleY)
      .def("normalize", &PyKriging::normalize)
      .def("regmodel", &PyKriging::regmodel)
      .def("F", &PyKriging::F)
      .def("T", &PyKriging::T)
      .def("M", &PyKriging::M)
      .def("z", &PyKriging::z)
      .def("beta", &PyKriging::beta)
      .def("is_beta_estim", &PyKriging::is_beta_estim)
      .def("theta", &PyKriging::theta)
      .def("is_theta_estim", &PyKriging::is_theta_estim)
      .def("sigma2", &PyKriging::sigma2)
      .def("is_sigma2_estim", &PyKriging::is_sigma2_estim)
      .def("noise_model", &PyKriging::noise_model)
      .def("nugget", &PyKriging::nugget)
      .def("is_nugget_estim", &PyKriging::is_nugget_estim)
      .def("noise", &PyKriging::noise);

  const std::string default_warp_optim = "BFGS";
  const std::string default_mlp_optim = "BFGS4";  // #467

  /* --- NestedKriging --- */
  py::class_<PyNestedKriging>(m,
                              "WrappedPyNestedKriging",
                              R"pbdoc(
        Divide-and-conquer Kriging for large designs (exposed as pylibkriging.NestedKriging).

        The design is partitioned into nb_groups groups (k-means or random), one Kriging
        submodel is fitted per group on a common prior, and predictions are aggregated:
        aggregation="NK" (optimal nested-kriging aggregation, interpolating, default) or
        "PoE"/"gPoE"/"BCM"/"rBCM". method="vecchia(m)" / "nystrom(k)" estimates the common prior
        with one global Vecchia / Nystrom fit; warping=[...] switches to WarpKriging submodels.
    )pbdoc")
      .def(py::init<const std::string&>(), py::arg("kernel"))
      .def(py::init<const py::array_t<double>&,
                    const py::array_t<double>&,
                    const std::string&,
                    unsigned long,
                    const std::string&,
                    const std::string&,
                    int,
                    const std::string&,
                    const std::string&,
                    const std::string&,
                    const py::dict&,
                    const std::vector<std::string>&,
                    const std::string&>(),
           py::arg("y"),
           py::arg("X"),
           py::arg("kernel"),
           py::arg("nb_groups"),
           py::arg("aggregation") = "NK",
           py::arg("partition") = "kmeans",
           py::arg("seed") = 123,
           py::arg("regmodel") = default_regmodel,
           py::arg("optim") = default_optim,
           py::arg("objective") = default_objective,
           py::arg("parameters") = py::dict{},
           py::arg("warping") = std::vector<std::string>{},
           py::arg("method") = "exact")
      .def("fit",
           &PyNestedKriging::fit,
           py::arg("y"),
           py::arg("X"),
           py::arg("nb_groups"),
           py::arg("regmodel") = default_regmodel,
           py::arg("optim") = default_optim,
           py::arg("objective") = default_objective,
           py::arg("parameters") = py::dict{},
           py::arg("warping") = std::vector<std::string>{},
           py::arg("method") = "exact")
      .def("predict", &PyNestedKriging::predict, py::arg("X"), py::arg("return_stdev") = true)
      .def("summary", &PyNestedKriging::summary)
      .def("kernel", &PyNestedKriging::kernel)
      .def("warping", &PyNestedKriging::warping)
      .def("objective", &PyNestedKriging::objective)
      .def("method", &PyNestedKriging::method)
      .def("aggregation", &PyNestedKriging::aggregation)
      .def("nb_groups", &PyNestedKriging::nb_groups)
      .def("groups", &PyNestedKriging::groups)
      .def("theta", &PyNestedKriging::theta)
      .def("sigma2", &PyNestedKriging::sigma2)
      .def("beta0", &PyNestedKriging::beta0)
      .def("X", &PyNestedKriging::X)
      .def("y", &PyNestedKriging::y)
      .def("set_predict_chunk", &PyNestedKriging::set_predict_chunk, py::arg("chunk"))
      .def("set_warp_subsample", &PyNestedKriging::set_warp_subsample, py::arg("m"))
      .def("save", &PyNestedKriging::save, py::arg("filename"))
      .def_static("load", &PyNestedKriging::load, py::arg("filename"))
      .def("__repr__", [](const PyNestedKriging& k) { return k.summary(); });

  /* --- MultiOutputKriging --- */
  py::class_<PyMultiOutputKriging>(m,
                                   "WrappedPyMultiOutputKriging",
                                   R"pbdoc(
        Multi-output Kriging for isotopic designs (exposed as pylibkriging.MultiOutputKriging).

        Y is n x q (rows = observations, like X). output_model="pca(K)" / "pca(v)" / "pca":
        Karhunen-Loeve reduction of Y, one Kriging per principal score, truncation residual
        added to the prediction variance. "shared": one theta, independent outputs.
        "separable": Kronecker model with a free q x q output covariance. "separable(<kernel>)":
        output covariance sigma2 R_t(phi) over output_coordinates (required). predict returns (mean m x q, stdev m x q, cov mq x mq over
        vec(Y_n), mean derivative m x d x q); simulate returns an m x q x nsim array.
    )pbdoc")
      .def(py::init<const std::string&, const std::string&>(), py::arg("kernel"), py::arg("output_model") = "pca")
      .def(py::init<const py::array_t<double>&,
                    const py::array_t<double>&,
                    const std::string&,
                    const std::string&,
                    const std::string&,
                    bool,
                    const std::string&,
                    const std::string&,
                    const py::dict&,
                    const py::object&>(),
           py::arg("Y"),
           py::arg("X"),
           py::arg("kernel"),
           py::arg("output_model") = "pca",
           py::arg("regmodel") = default_regmodel,
           py::arg("normalize") = default_normalize,
           py::arg("optim") = default_kriging_optim,
           py::arg("objective") = default_objective,
           py::arg("parameters") = py::dict{},
           py::arg("output_coordinates") = py::none())
      .def("fit",
           &PyMultiOutputKriging::fit,
           py::arg("Y"),
           py::arg("X"),
           py::arg("regmodel") = default_regmodel,
           py::arg("normalize") = default_normalize,
           py::arg("optim") = default_kriging_optim,
           py::arg("objective") = default_objective,
           py::arg("parameters") = py::dict{})
      .def("set_output_coordinates", &PyMultiOutputKriging::set_output_coordinates, py::arg("t"))
      .def("predict",
           &PyMultiOutputKriging::predict,
           py::arg("X"),
           py::arg("return_stdev") = true,
           py::arg("return_cov") = false,
           py::arg("return_deriv") = false)
      .def("simulate",
           &PyMultiOutputKriging::simulate,
           py::arg("nsim") = 1,
           py::arg("seed") = 123,
           py::arg("X"),
           py::arg("will_update") = false)
      .def("update_simulate", &PyMultiOutputKriging::update_simulate, py::arg("Y_u"), py::arg("X_u"))
      .def("update", &PyMultiOutputKriging::update, py::arg("Y_u"), py::arg("X_u"), py::arg("refit") = true)
      .def("leaveOneOut", &PyMultiOutputKriging::leaveOneOut)
      .def("leaveOneOutMat", &PyMultiOutputKriging::leaveOneOutMat)
      .def("summary", &PyMultiOutputKriging::summary)
      .def("kernel", &PyMultiOutputKriging::kernel)
      .def("output_model", &PyMultiOutputKriging::output_model)
      .def("nb_outputs", &PyMultiOutputKriging::nb_outputs)
      .def("X", &PyMultiOutputKriging::X)
      .def("Y", &PyMultiOutputKriging::Y)
      .def("output_coordinates", &PyMultiOutputKriging::output_coordinates)
      .def("regmodel", &PyMultiOutputKriging::regmodel)
      .def("normalize", &PyMultiOutputKriging::normalize)
      .def("optim", &PyMultiOutputKriging::optim)
      .def("objective", &PyMultiOutputKriging::objective)
      .def("centerY", &PyMultiOutputKriging::centerY)
      .def("scaleY", &PyMultiOutputKriging::scaleY)
      .def("nb_components", &PyMultiOutputKriging::nb_components)
      .def("pca_basis", &PyMultiOutputKriging::pca_basis)
      .def("pca_explained", &PyMultiOutputKriging::pca_explained)
      .def("pca_residual", &PyMultiOutputKriging::pca_residual)
      .def("component", &PyMultiOutputKriging::component, py::arg("k"))
      .def("theta", &PyMultiOutputKriging::theta)
      .def("sigma2", &PyMultiOutputKriging::sigma2)
      .def("beta", &PyMultiOutputKriging::beta)
      .def("output_cov", &PyMultiOutputKriging::output_cov)
      .def("output_theta", &PyMultiOutputKriging::output_theta)
      .def("predictCovFactors", &PyMultiOutputKriging::predictCovFactors, py::arg("X"))
      .def("logLikelihood", &PyMultiOutputKriging::logLikelihood)
      .def(
          "logLikelihoodFun", &PyMultiOutputKriging::logLikelihoodFun, py::arg("theta"), py::arg("return_grad") = false)
      .def("leaveOneOutFun", &PyMultiOutputKriging::leaveOneOutFun, py::arg("theta"), py::arg("return_grad") = false)
      .def("save", &PyMultiOutputKriging::save, py::arg("filename"))
      .def_static("load", &PyMultiOutputKriging::load, py::arg("filename"))
      .def("__repr__", [](const PyMultiOutputKriging& k) { return k.summary(); });

  py::class_<PyWarpKriging>(m, "WrappedPyWarpKriging")
      .def(py::init<const std::vector<std::string>&, const std::string&>(),
           py::arg("warping"),
           py::arg("kernel") = "gauss")
      .def(py::init<const py::array_t<double>&,
                    const py::array_t<double>&,
                    const std::vector<std::string>&,
                    const std::string&,
                    const std::string&,
                    bool,
                    const std::string&,
                    const std::string&,
                    const py::dict&,
                    py::object,
                    const std::string&>(),
           py::arg("y"),
           py::arg("X"),
           py::arg("warping"),
           py::arg("kernel") = "gauss",
           py::arg("regmodel") = default_regmodel,
           py::arg("normalize") = default_normalize,
           py::arg("optim") = default_warp_optim,
           py::arg("objective") = default_objective,
           py::arg("parameters") = py::dict{},
           py::arg("noise") = py::none(),
           py::arg("method") = "exact")
      .def("copy", &PyWarpKriging::copy)
      .def("save", &PyWarpKriging::save)
      .def_static("load", &PyWarpKriging::load)
      .def("fit",
           &PyWarpKriging::fit,
           py::arg("y"),
           py::arg("X"),
           py::arg("regmodel") = default_regmodel,
           py::arg("normalize") = default_normalize,
           py::arg("optim") = default_warp_optim,
           py::arg("objective") = default_objective,
           py::arg("parameters") = py::dict{},
           py::arg("noise") = py::none(),
           py::arg("method") = "exact")
      .def("predict",
           &PyWarpKriging::predict,
           py::arg("X"),
           py::arg("return_stdev") = true,
           py::arg("return_cov") = false,
           py::arg("return_deriv") = false)
      .def("simulate",
           &PyWarpKriging::simulate,
           py::arg("nsim") = 1,
           py::arg("seed") = 123,
           py::arg("X"),
           py::arg("will_update") = false,
           py::arg("with_noise") = py::none(),
           R"pbdoc(Conditional simulations at X. with_noise (default None: no noise): observation-noise
VARIANCES (raw y scale, like fit's noise), a scalar or one per row of X; N(0, with_noise) draws are added to
the simulated latent process (and again by update_simulate when will_update=True). Negative or NaN values
raise ValueError. There is no fitted-nugget shortcut: with_noise=True raises.)pbdoc")
      .def("update_simulate",
           &PyWarpKriging::update_simulate,
           py::arg("y_u"),
           py::arg("X_u"),
           py::arg("noise_u") = py::none())
      .def("update",
           &PyWarpKriging::update,
           py::arg("y_u"),
           py::arg("X_u"),
           py::arg("refit") = true,
           py::arg("noise_u") = py::none())
      .def("covMat", &PyWarpKriging::covMat, py::arg("X1"), py::arg("X2"))
      .def("summary", &PyWarpKriging::summary)
      .def("logLikelihood", &PyWarpKriging::logLikelihood)
      .def("logLikelihoodFun", &PyWarpKriging::logLikelihoodFun, py::arg("theta"), py::arg("return_grad") = false)
      .def("kernel", &PyWarpKriging::kernel)
      .def("optim", &PyWarpKriging::optim)
      .def("objective", &PyWarpKriging::objective)
      .def("chol_jitter", &PyWarpKriging::chol_jitter, "Diagonal jitter of the fit (logLikelihood).")
      .def("model_chol_jitter",
           &PyWarpKriging::model_chol_jitter,
           "Diagonal jitter of the committed model (predict / simulate / update).")
      .def("method", &PyWarpKriging::method)
      .def("noise", &PyWarpKriging::noise)
      .def("warp_params", &PyWarpKriging::warp_params)
      .def("X", &PyWarpKriging::X)
      .def("centerX", &PyWarpKriging::centerX)
      .def("scaleX", &PyWarpKriging::scaleX)
      .def("y", &PyWarpKriging::y)
      .def("centerY", &PyWarpKriging::centerY)
      .def("scaleY", &PyWarpKriging::scaleY)
      .def("normalize", &PyWarpKriging::normalize)
      .def("regmodel", &PyWarpKriging::regmodel)
      .def("F", &PyWarpKriging::F)
      .def("T", &PyWarpKriging::T)
      .def("M", &PyWarpKriging::M)
      .def("z", &PyWarpKriging::z)
      .def("beta", &PyWarpKriging::beta)
      .def("theta", &PyWarpKriging::theta)
      .def("sigma2", &PyWarpKriging::sigma2)
      .def("is_fitted", &PyWarpKriging::is_fitted)
      .def("feature_dim", &PyWarpKriging::feature_dim)
      .def("warping", &PyWarpKriging::warping);

  py::class_<PyMLPKriging>(m, "WrappedPyMLPKriging")
      .def(py::init<const std::vector<std::size_t>&, std::size_t, const std::string&, const std::string&>(),
           py::arg("hidden_dims"),
           py::arg("d_out") = 2,
           py::arg("activation") = "selu",
           py::arg("kernel") = "gauss")
      .def(py::init<const py::array_t<double>&,
                    const py::array_t<double>&,
                    const std::vector<std::size_t>&,
                    std::size_t,
                    const std::string&,
                    const std::string&,
                    const std::string&,
                    bool,
                    const std::string&,
                    const std::string&,
                    const py::dict&,
                    const std::string&>(),
           py::arg("y"),
           py::arg("X"),
           py::arg("hidden_dims"),
           py::arg("d_out") = 2,
           py::arg("activation") = "selu",
           py::arg("kernel") = "gauss",
           py::arg("regmodel") = default_regmodel,
           py::arg("normalize") = default_normalize,
           py::arg("optim") = default_mlp_optim,
           py::arg("objective") = default_objective,
           py::arg("parameters") = py::dict{},
           py::arg("method") = "exact")
      .def("fit",
           &PyMLPKriging::fit,
           py::arg("y"),
           py::arg("X"),
           py::arg("regmodel") = default_regmodel,
           py::arg("normalize") = default_normalize,
           py::arg("optim") = default_mlp_optim,
           py::arg("objective") = default_objective,
           py::arg("parameters") = py::dict{},
           py::arg("method") = "exact")
      .def("predict",
           &PyMLPKriging::predict,
           py::arg("X"),
           py::arg("return_stdev") = true,
           py::arg("return_cov") = false,
           py::arg("return_deriv") = false)
      .def("simulate",
           &PyMLPKriging::simulate,
           py::arg("nsim") = 1,
           py::arg("seed") = 123,
           py::arg("X"),
           py::arg("will_update") = false,
           py::arg("with_noise") = py::none(),
           R"pbdoc(Conditional simulations at X. with_noise (default None: no noise): observation-noise
VARIANCES (raw y scale, like fit's noise), a scalar or one per row of X; N(0, with_noise) draws are added to
the simulated latent process (and again by update_simulate when will_update=True). Negative or NaN values
raise ValueError. There is no fitted-nugget shortcut: with_noise=True raises.)pbdoc")
      .def("update_simulate", &PyMLPKriging::update_simulate, py::arg("y_u"), py::arg("X_u"))
      .def("update", &PyMLPKriging::update, py::arg("y_u"), py::arg("X_u"), py::arg("refit") = true)
      .def("summary", &PyMLPKriging::summary)
      .def("logLikelihood", &PyMLPKriging::logLikelihood)
      .def("logLikelihoodFun", &PyMLPKriging::logLikelihoodFun, py::arg("theta"), py::arg("return_grad") = false)
      .def("kernel", &PyMLPKriging::kernel)
      .def("objective", &PyMLPKriging::objective)
      .def("chol_jitter", &PyMLPKriging::chol_jitter, "Diagonal jitter of the fit (logLikelihood).")
      .def("model_chol_jitter",
           &PyMLPKriging::model_chol_jitter,
           "Diagonal jitter of the committed model (predict / simulate / update).")
      .def("method", &PyMLPKriging::method)
      .def("X", &PyMLPKriging::X)
      .def("centerX", &PyMLPKriging::centerX)
      .def("scaleX", &PyMLPKriging::scaleX)
      .def("y", &PyMLPKriging::y)
      .def("centerY", &PyMLPKriging::centerY)
      .def("scaleY", &PyMLPKriging::scaleY)
      .def("normalize", &PyMLPKriging::normalize)
      .def("regmodel", &PyMLPKriging::regmodel)
      .def("F", &PyMLPKriging::F)
      .def("T", &PyMLPKriging::T)
      .def("M", &PyMLPKriging::M)
      .def("z", &PyMLPKriging::z)
      .def("beta", &PyMLPKriging::beta)
      .def("theta", &PyMLPKriging::theta)
      .def("mlp_params", &PyMLPKriging::mlp_params)
      .def("sigma2", &PyMLPKriging::sigma2)
      .def("is_fitted", &PyMLPKriging::is_fitted)
      .def("feature_dim", &PyMLPKriging::feature_dim)
      .def("hidden_dims", &PyMLPKriging::hidden_dims)
      .def("activation", &PyMLPKriging::activation)
      .def("copy", &PyMLPKriging::copy)
      .def("save", &PyMLPKriging::save)
      .def_static("load", &PyMLPKriging::load);

  // Optim class - static methods for optimization settings
  py::class_<Optim>(m, "Optim")
      .def(py::init<>())
      .def_static("is_reparametrized", &Optim::is_reparametrized)
      .def_static("use_reparametrize", &Optim::use_reparametrize)
      .def_static("get_theta_lower_factor", &Optim::get_theta_lower_factor)
      .def_static("set_theta_lower_factor", &Optim::set_theta_lower_factor)
      .def_static("get_theta_upper_factor", &Optim::get_theta_upper_factor)
      .def_static("set_theta_upper_factor", &Optim::set_theta_upper_factor)
      .def_static("get_flat_start_correlation", &Optim::get_flat_start_correlation)
      .def_static("set_flat_start_correlation", &Optim::set_flat_start_correlation)
      .def_static("variogram_bounds_heuristic_used", &Optim::variogram_bounds_heuristic_used)
      .def_static("use_variogram_bounds_heuristic", &Optim::use_variogram_bounds_heuristic)
      .def_static("get_theta_upper_limit_factor", &Optim::get_theta_upper_limit_factor)
      .def_static("set_theta_upper_limit_factor", &Optim::set_theta_upper_limit_factor)
      .def_static("get_log_level", &Optim::get_log_level)
      .def_static("set_log_level", &Optim::set_log_level)
      .def_static("get_max_iteration", &Optim::get_max_iteration)
      .def_static("set_max_iteration", &Optim::set_max_iteration)
      .def_static("get_max_restart", &Optim::get_max_restart)
      .def_static("set_max_restart", &Optim::set_max_restart, py::arg("max_restart"))
      .def_static("get_gradient_tolerance", &Optim::get_gradient_tolerance)
      .def_static("set_gradient_tolerance", &Optim::set_gradient_tolerance)
      .def_static("get_objective_rel_tolerance", &Optim::get_objective_rel_tolerance)
      .def_static("set_objective_rel_tolerance", &Optim::set_objective_rel_tolerance);

  // Parallel class - thread budget of the library and how it is distributed
  // between its levels (multistart workers, OpenMP loops, BLAS threads):
  // docs/dev/parallel.md (only there since 2.0, #468).
  py::class_<Parallel>(m, "Parallel")
      .def_static("get_num_threads_percent", &Parallel::get_num_threads_percent)
      .def_static("set_num_threads_percent", &Parallel::set_num_threads_percent, py::arg("percent"))
      .def_static("get_num_threads", &Parallel::get_num_threads)
      .def_static("get_thread_pool_size", &Parallel::get_thread_pool_size)
      .def_static("set_thread_pool_size", &Parallel::set_thread_pool_size, py::arg("pool_size"))
      .def_static("get_thread_start_delay_ms", &Parallel::get_thread_start_delay_ms)
      .def_static("set_thread_start_delay_ms", &Parallel::set_thread_start_delay_ms, py::arg("delay_ms"))
      .def_static("get_blas_threads_min_n", &Parallel::get_blas_threads_min_n)
      .def_static("set_blas_threads_min_n", &Parallel::set_blas_threads_min_n, py::arg("min_n"))
      .def_static("get_omp_min_rows", &Parallel::get_omp_min_rows)
      .def_static("set_omp_min_rows", &Parallel::set_omp_min_rows, py::arg("n"))
      .def_static("blas_backend", &Parallel::blas_backend)
      .def_static("blas_num_threads", &Parallel::blas_num_threads)
      .def_static("omp_enabled", &Parallel::omp_enabled);

  // LinearAlgebra class - static settings of the Cholesky factorizations
  // (fixed jitter of noise-free fits: < 0 automatic per kernel, 0 disabled,
  // > 0 this value; numerical nugget of the fallback and committed models)
  py::class_<LinearAlgebra>(m, "LinearAlgebra")
      .def_static("get_chol_jitter", &LinearAlgebra::get_chol_jitter)
      .def_static("set_chol_jitter", &LinearAlgebra::set_chol_jitter, py::arg("jitter"))
      .def_static("get_num_nugget", &LinearAlgebra::get_num_nugget)
      .def_static("set_num_nugget", &LinearAlgebra::set_num_nugget, py::arg("nugget"))
      // warning when the fallback adds a numerical nugget; check of the
      // reciprocal condition number of the factorizations
      .def_static("set_chol_warning", &LinearAlgebra::set_chol_warning, py::arg("warn"))
      .def_static("check_chol_rcond", &LinearAlgebra::check_chol_rcond, py::arg("check"))
      .def_static("chol_rcond_checked", &LinearAlgebra::chol_rcond_checked);

  // Self-test of the detected BLAS / LAPACK backend through LinearAlgebra calls
  // and an oracle: single thread, then n_threads concurrent threads (0: hardware
  // concurrency); dict ok / backend / report (#429)
  m.def(
      "linearalgebra_check",
      [](int n_threads) {
        LinearAlgebra::CheckResult c;
        {
          py::gil_scoped_release release;
          c = LinearAlgebra::check(n_threads);
        }
        py::dict d;
        d["ok"] = c.ok;
        d["backend"] = c.backend;
        d["report"] = c.report;
        return d;
      },
      py::arg("n_threads") = 0);
}