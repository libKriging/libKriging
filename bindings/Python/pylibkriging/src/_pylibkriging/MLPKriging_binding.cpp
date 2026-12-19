#include "MLPKriging_binding.hpp"
#include "WarpKriging_binding.hpp"  // with_noise_variances

#include "libKriging/utils/lk_armadillo.hpp"

#include <carma>
#include "vec_to_arr.hpp"

#include <libKriging/MLPKriging.hpp>
#include <libKriging/Trend.hpp>

namespace lk = libKriging;

// Split a `parameters` dict into the typed seeds (numeric `theta` /
// `warp_params`) and the string optimiser knobs, as WarpKriging does.
static std::pair<lk::MLPKriging::Parameters, std::map<std::string, std::string>> split_mlp_parameters(
    const py::dict& dict) {
  lk::MLPKriging::Parameters mp;
  std::map<std::string, std::string> tuning;
  for (auto item : dict) {
    const std::string key = py::str(item.first);
    if (key == "theta" || key == "warp_params") {
      auto arr = py::cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(item.second);
      arma::vec v(carma::arr_to_col_view<double>(arr));  // owned copy
      (key == "theta" ? mp.theta : mp.warp_params) = v;
    } else {
      tuning[key] = py::str(item.second);
    }
  }
  return {mp, tuning};
}

static std::vector<arma::uword> to_arma_uwords(const std::vector<std::size_t>& v) {
  std::vector<arma::uword> out;
  out.reserve(v.size());
  for (auto x : v)
    out.push_back(static_cast<arma::uword>(x));
  return out;
}

PyMLPKriging::PyMLPKriging(const std::vector<std::size_t>& hidden_dims,
                           std::size_t d_out,
                           const std::string& activation,
                           const std::string& kernel)
    : m_internal{std::make_unique<lk::MLPKriging>(to_arma_uwords(hidden_dims),
                                                  static_cast<arma::uword>(d_out),
                                                  activation,
                                                  kernel)} {}

PyMLPKriging PyMLPKriging::copy() const {
  // MLPKriging is not copyable (contains unique_ptr members),
  // so we re-fit from the stored data.
  auto clone = std::make_unique<lk::MLPKriging>(
      m_internal->hidden_dims(), m_internal->d_out(), m_internal->activation(), m_internal->kernel());
  if (m_internal->is_fitted()) {
    clone->fit(m_internal->y(), m_internal->X());
  }
  return PyMLPKriging(std::move(clone));
}

PyMLPKriging::PyMLPKriging(const py::array_t<double>& y,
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
                           const std::string& method) {
  arma::colvec mat_y = carma::arr_to_col_view<double>(y);
  arma::mat mat_X = carma::arr_to_mat_view<double>(X);
  m_internal = std::make_unique<lk::MLPKriging>(
      to_arma_uwords(hidden_dims), static_cast<arma::uword>(d_out), activation, kernel);
  auto [mparams, tuning] = split_mlp_parameters(parameters);
  without_gil(m_call, [&] {
    m_internal->fit(mat_y, mat_X, Trend::fromString(regmodel), normalize, optim, objective, mparams, tuning, method);
  });
}

PyMLPKriging::~PyMLPKriging() {}

void PyMLPKriging::fit(const py::array_t<double>& y,
                       const py::array_t<double>& X,
                       const std::string& regmodel,
                       bool normalize,
                       const std::string& optim,
                       const std::string& objective,
                       const py::dict& parameters,
                       const std::string& method) {
  arma::colvec mat_y = carma::arr_to_col_view<double>(y);
  arma::mat mat_X = carma::arr_to_mat_view<double>(X);
  auto [mparams, tuning] = split_mlp_parameters(parameters);
  without_gil(m_call, [&] {
    m_internal->fit(mat_y, mat_X, Trend::fromString(regmodel), normalize, optim, objective, mparams, tuning, method);
  });
}

std::tuple<py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>>
PyMLPKriging::predict(const py::array_t<double>& X_n, bool return_stdev, bool return_cov, bool return_deriv) {
  arma::mat mat_X = carma::arr_to_mat_view<double>(X_n);
  auto [mean, stdev, cov, mean_deriv, stdev_deriv]
      = without_gil(m_call, [&] { return m_internal->predict(mat_X, return_stdev, return_cov, return_deriv); });
  return std::make_tuple(vec_to_arr(mean),
                         vec_to_arr(stdev),
                         carma::mat_to_arr(cov, true),
                         carma::mat_to_arr(mean_deriv, true),
                         carma::mat_to_arr(stdev_deriv, true));
}

py::array_t<double> PyMLPKriging::simulate(const int nsim,
                                           const int seed,
                                           const py::array_t<double>& X_n,
                                           const bool will_update,
                                           const py::object& with_noise) {
  arma::mat mat_X = carma::arr_to_mat_view<double>(X_n);
  const arma::vec noise_variances = with_noise_variances(with_noise);
  auto result
      = without_gil(m_call, [&] { return m_internal->simulate(nsim, seed, mat_X, will_update, noise_variances); });
  return carma::mat_to_arr(result, true);
}

py::array_t<double> PyMLPKriging::update_simulate(const py::array_t<double>& y_u, const py::array_t<double>& X_u) {
  arma::colvec mat_y = carma::arr_to_col<double>(y_u);
  arma::mat mat_X = carma::arr_to_mat<double>(X_u);
  auto result = without_gil(m_call, [&] { return m_internal->update_simulate(mat_y, mat_X); });
  return carma::mat_to_arr(result, true);
}

void PyMLPKriging::update(const py::array_t<double>& y_u, const py::array_t<double>& X_u, const bool refit) {
  arma::colvec mat_y = carma::arr_to_col<double>(y_u);
  arma::mat mat_X = carma::arr_to_mat<double>(X_u);
  without_gil(m_call, [&] { m_internal->update(mat_y, mat_X, refit); });
}

std::string PyMLPKriging::summary() const {
  return m_internal->summary();
}

double PyMLPKriging::logLikelihood() {
  return m_internal->logLikelihood();
}

std::tuple<double, py::array_t<double>> PyMLPKriging::logLikelihoodFun(const py::array_t<double>& theta,
                                                                       const bool return_grad) {
  arma::vec vec_theta = carma::arr_to_col<double>(theta);
  auto [ll, grad] = m_internal->logLikelihoodFun(vec_theta, return_grad);
  return {ll, vec_to_arr(grad)};
}

std::string PyMLPKriging::objective() {
  return m_internal->objective();
}

double PyMLPKriging::chol_jitter() {
  return m_internal->chol_jitter();
}

double PyMLPKriging::model_chol_jitter() {
  return m_internal->model_chol_jitter();
}

std::string PyMLPKriging::method() {
  return m_internal->method();
}

std::string PyMLPKriging::kernel() {
  return m_internal->kernel();
}

py::array_t<double> PyMLPKriging::X() {
  return carma::mat_to_arr(m_internal->X());
}

py::array_t<double> PyMLPKriging::centerX() {
  return vec_to_arr(m_internal->centerX());
}

py::array_t<double> PyMLPKriging::scaleX() {
  return vec_to_arr(m_internal->scaleX());
}

py::array_t<double> PyMLPKriging::y() {
  return vec_to_arr(m_internal->y());
}

double PyMLPKriging::centerY() {
  return m_internal->centerY();
}

double PyMLPKriging::scaleY() {
  return m_internal->scaleY();
}

bool PyMLPKriging::normalize() {
  return m_internal->normalize();
}

std::string PyMLPKriging::regmodel() {
  return Trend::toString(m_internal->regmodel());
}

py::array_t<double> PyMLPKriging::F() {
  return carma::mat_to_arr(m_internal->F());
}

py::array_t<double> PyMLPKriging::T() {
  return carma::mat_to_arr(m_internal->T());
}

py::array_t<double> PyMLPKriging::M() {
  return carma::mat_to_arr(m_internal->M());
}

py::array_t<double> PyMLPKriging::z() {
  return vec_to_arr(m_internal->z());
}

py::array_t<double> PyMLPKriging::beta() {
  return vec_to_arr(m_internal->beta());
}

py::array_t<double> PyMLPKriging::theta() {
  return vec_to_arr(m_internal->theta());
}

py::array_t<double> PyMLPKriging::warp_params() {
  return vec_to_arr(m_internal->warp_params());
}

double PyMLPKriging::sigma2() {
  return m_internal->sigma2();
}

bool PyMLPKriging::is_fitted() {
  return m_internal->is_fitted();
}

int PyMLPKriging::feature_dim() {
  return static_cast<int>(m_internal->feature_dim());
}

std::vector<std::size_t> PyMLPKriging::hidden_dims() {
  const auto& hd = m_internal->hidden_dims();
  std::vector<std::size_t> out;
  out.reserve(hd.size());
  for (auto x : hd)
    out.push_back(static_cast<std::size_t>(x));
  return out;
}

std::string PyMLPKriging::activation() {
  return m_internal->activation();
}

void PyMLPKriging::save(const std::string filename) const {
  return m_internal->save(filename);
}

PyMLPKriging PyMLPKriging::load(const std::string filename) {
  return PyMLPKriging(std::make_unique<lk::MLPKriging>(lk::MLPKriging::load(filename)));
}
