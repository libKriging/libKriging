#ifndef LIBKRIGING_BINDINGS_PYTHON_SRC_MLPKRIGING_BINDING_HPP
#define LIBKRIGING_BINDINGS_PYTHON_SRC_MLPKRIGING_BINDING_HPP

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <libKriging/MLPKriging.hpp>

#include <string>
#include <tuple>
#include <vector>

#include "call_guard.hpp"

namespace py = pybind11;

class PyMLPKriging {
 private:
  PyMLPKriging(std::unique_ptr<libKriging::MLPKriging>&& internal) : m_internal(std::move(internal)) {}

 public:
  PyMLPKriging(const std::vector<std::size_t>& hidden_dims,
               std::size_t d_out,
               const std::string& activation,
               const std::string& kernel);

  PyMLPKriging(const py::array_t<double>& y,
               const py::array_t<double>& X,
               const std::vector<std::size_t>& hidden_dims,
               std::size_t d_out,
               const std::string& activation,
               const std::string& kernel,
               const std::string& regmodel,
               bool normalize,
               const std::string& optim,
               const std::string& objective,
               const py::dict& parameters,
               const std::string& method);
  ~PyMLPKriging();
  PyMLPKriging(PyMLPKriging&&) = default;

  void fit(const py::array_t<double>& y,
           const py::array_t<double>& X,
           const std::string& regmodel,
           bool normalize,
           const std::string& optim,
           const std::string& objective,
           const py::dict& parameters,
           const std::string& method);

  std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>>
  predict(const py::array_t<double>& X_n,
          bool return_stdev,
          bool return_cov,
          bool return_deriv = false,
          const std::string& method = "exact");

  py::array_t<double> simulate(const int nsim,
                               const int seed,
                               const py::array_t<double>& X_n,
                               const bool will_update = false,
                               const py::object& with_noise = py::none());

  py::array_t<double> update_simulate(const py::array_t<double>& y_u, const py::array_t<double>& X_u);

  void update(const py::array_t<double>& y_u, const py::array_t<double>& X_u, const bool refit = true);

  std::string summary() const;

  double logLikelihood();

  std::tuple<double, py::array_t<double>> logLikelihoodFun(const py::array_t<double>& theta, const bool return_grad);

  std::string kernel();
  std::string objective();
  double chol_jitter();
  double model_chol_jitter();
  std::string method();
  py::array_t<double> X();
  py::array_t<double> centerX();
  py::array_t<double> scaleX();
  py::array_t<double> y();
  double centerY();
  double scaleY();
  bool normalize();
  std::string regmodel();
  py::array_t<double> F();
  py::array_t<double> T();
  py::array_t<double> M();
  py::array_t<double> z();
  py::array_t<double> beta();
  py::array_t<double> theta();
  py::array_t<double> mlp_params();
  double sigma2();
  bool is_fitted();
  int feature_dim();
  std::vector<std::size_t> hidden_dims();
  std::string activation();

  [[nodiscard]] PyMLPKriging copy() const;

  void save(const std::string filename) const;
  static PyMLPKriging load(const std::string filename);

 private:
  std::unique_ptr<libKriging::MLPKriging> m_internal;
  mutable CallMutex m_call;  // serializes the calls on this object (call_guard.hpp)
};

#endif  // LIBKRIGING_BINDINGS_PYTHON_SRC_MLPKRIGING_BINDING_HPP
