// clang-format off
// Must before any other include
#include "libKriging/utils/lkalloc.hpp"

#include <RcppArmadillo.h>
// clang-format on

#include "libKriging/Optim.hpp"

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
bool optim_is_reparametrized() {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  return impl_ptr->is_reparametrized();
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
void optim_use_reparametrize(bool reparametrize) {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  impl_ptr->use_reparametrize(reparametrize);
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
double optim_get_theta_lower_factor() {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  return impl_ptr->get_theta_lower_factor();
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
void optim_set_theta_lower_factor(double theta_lower_factor) {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  impl_ptr->set_theta_lower_factor(theta_lower_factor);
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
double optim_get_theta_upper_factor() {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  return impl_ptr->get_theta_upper_factor();
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
void optim_set_theta_upper_factor(double theta_upper_factor) {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  impl_ptr->set_theta_upper_factor(theta_upper_factor);
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
double optim_get_flat_start_correlation() {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  return impl_ptr->get_flat_start_correlation();
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
void optim_set_flat_start_correlation(double flat_start_correlation) {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  impl_ptr->set_flat_start_correlation(flat_start_correlation);
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
bool optim_variogram_bounds_heuristic_used() {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  return impl_ptr->variogram_bounds_heuristic_used();
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
void optim_use_variogram_bounds_heuristic(bool variogram_bounds_heuristic) {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  impl_ptr->use_variogram_bounds_heuristic(variogram_bounds_heuristic);
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
double optim_get_theta_upper_limit_factor() {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  return impl_ptr->get_theta_upper_limit_factor();
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
void optim_set_theta_upper_limit_factor(double theta_upper_limit_factor) {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  impl_ptr->set_theta_upper_limit_factor(theta_upper_limit_factor);
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
void optim_set_log_level(int l) {
  Optim::set_log_level(l);
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
int optim_get_log_level() {
  return Optim::get_log_level();
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
int optim_get_max_restart() {
  return Optim::get_max_restart();
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
void optim_set_max_restart(int max_restart) {
  Optim::set_max_restart(max_restart);
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
int optim_get_max_iteration() {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  return impl_ptr->get_max_iteration();
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
void optim_set_max_iteration(int max_iteration) {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  impl_ptr->set_max_iteration(max_iteration);
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
double optim_get_gradient_tolerance() {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  return impl_ptr->get_gradient_tolerance();
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
void optim_set_gradient_tolerance(double gradient_tolerance) {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  impl_ptr->set_gradient_tolerance(gradient_tolerance);
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
double optim_get_objective_rel_tolerance() {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  return impl_ptr->get_objective_rel_tolerance();
}

//' @rdname optim_settings
//' @export
// [[Rcpp::export]]
void optim_set_objective_rel_tolerance(double objective_rel_tolerance) {
  Optim* la = new Optim();
  Rcpp::XPtr<Optim> impl_ptr(la);
  impl_ptr->set_objective_rel_tolerance(objective_rel_tolerance);
}
