// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/LinearAlgebra.hpp"
#include "libKriging/Optim.hpp"
#include "libKriging/Parallel.hpp"
#include <stdexcept>
// clang-format on

// The settings of docs/Settings.md (#468): each user setting has a setter and a
// getter. No environment variable since 2.0 (#523): an LK_* variable left set
// does not change the defaults.

namespace {
struct Restore {
  bool reparam = Optim::is_reparametrized();
  double lower = Optim::get_theta_lower_factor();
  double upper = Optim::get_theta_upper_factor();
  double flat = Optim::get_flat_start_correlation();
  bool variogram = Optim::variogram_bounds_heuristic_used();
  double upper_limit = Optim::get_theta_upper_limit_factor();
  int log_level = Optim::get_log_level();
  int max_restart = Optim::get_max_restart();
  int max_iteration = Optim::get_max_iteration();
  double gtol = Optim::get_gradient_tolerance();
  double ftol = Optim::get_objective_rel_tolerance();
  double percent = Parallel::get_num_threads_percent();
  int pool = Parallel::get_thread_pool_size();
  int delay = Parallel::get_thread_start_delay_ms();
  int blas_min_n = Parallel::get_blas_threads_min_n();
  int omp_min_rows = Parallel::get_omp_min_rows();
  double jitter = LinearAlgebra::get_chol_jitter();
  ~Restore() {
    Optim::use_reparametrize(reparam);
    Optim::set_theta_lower_factor(lower);
    Optim::set_theta_upper_factor(upper);
    Optim::set_flat_start_correlation(flat);
    Optim::use_variogram_bounds_heuristic(variogram);
    Optim::set_theta_upper_limit_factor(upper_limit);
    Optim::set_log_level(log_level);
    Optim::set_max_restart(max_restart);
    Optim::set_max_iteration(max_iteration);
    Optim::set_gradient_tolerance(gtol);
    Optim::set_objective_rel_tolerance(ftol);
    Parallel::set_num_threads_percent(percent);
    Parallel::set_thread_pool_size(pool);
    Parallel::set_thread_start_delay_ms(delay);
    Parallel::set_blas_threads_min_n(blas_min_n);
    Parallel::set_omp_min_rows(omp_min_rows);
    LinearAlgebra::set_chol_jitter(jitter);
  }
};
}  // namespace

namespace {
// The built-in defaults of docs/Settings.md, whatever the environment.
void check_defaults() {
  CHECK(Optim::is_reparametrized());
  CHECK(Optim::get_theta_lower_factor() == 0.02);
  CHECK(Optim::get_theta_upper_factor() == 10.0);
  CHECK(Optim::get_flat_start_correlation() == 1e-3);
  CHECK(Optim::variogram_bounds_heuristic_used());
  CHECK(Optim::get_theta_upper_limit_factor() == 1000.0);
  CHECK(Optim::get_log_level() == 0);
  CHECK(Optim::get_max_restart() == 10);
  CHECK(Optim::get_max_iteration() == 20);
  CHECK(Optim::get_gradient_tolerance() == 0.001);
  CHECK(Optim::get_objective_rel_tolerance() == 0.001);
  CHECK(Parallel::get_num_threads_percent() == 0.0);
  CHECK(Parallel::get_thread_pool_size() == 0);
  CHECK(Parallel::get_thread_start_delay_ms() == 0);
  CHECK(Parallel::get_blas_threads_min_n() == -1);
  CHECK(Parallel::get_omp_min_rows() != 456);
  CHECK(LinearAlgebra::get_chol_jitter() < 0.0);
}
}  // namespace

TEST_CASE("Settings: documented defaults", "[settings]") {
  check_defaults();
}

TEST_CASE("Settings: set / get round trip of every user setting", "[settings]") {
  Restore restore;

  Optim::use_reparametrize(false);
  CHECK_FALSE(Optim::is_reparametrized());
  Optim::set_theta_lower_factor(0.25);
  CHECK(Optim::get_theta_lower_factor() == 0.25);
  Optim::set_theta_upper_factor(4.5);
  CHECK(Optim::get_theta_upper_factor() == 4.5);
  Optim::set_flat_start_correlation(0.05);
  CHECK(Optim::get_flat_start_correlation() == 0.05);
  Optim::set_flat_start_correlation(0.0);
  CHECK(Optim::get_flat_start_correlation() == 0.0);
  CHECK_THROWS_AS(Optim::set_flat_start_correlation(-0.1), std::invalid_argument);
  CHECK_THROWS_AS(Optim::set_flat_start_correlation(1.0), std::invalid_argument);
  CHECK(Optim::get_flat_start_correlation() == 0.0);
  Optim::use_variogram_bounds_heuristic(false);
  CHECK_FALSE(Optim::variogram_bounds_heuristic_used());
  Optim::set_theta_upper_limit_factor(250.0);
  CHECK(Optim::get_theta_upper_limit_factor() == 250.0);
  Optim::set_theta_upper_limit_factor(0.0);
  CHECK(Optim::get_theta_upper_limit_factor() == 0.0);
  CHECK_THROWS_AS(Optim::set_theta_upper_limit_factor(-1.0), std::invalid_argument);
  CHECK_THROWS_AS(Optim::set_theta_upper_limit_factor(arma::datum::inf), std::invalid_argument);
  CHECK(Optim::get_theta_upper_limit_factor() == 0.0);
  Optim::set_log_level(Optim::log_warning);
  CHECK(Optim::get_log_level() == Optim::log_warning);
  Optim::set_max_restart(3);
  CHECK(Optim::get_max_restart() == 3);
  Optim::set_max_restart(0);
  CHECK(Optim::get_max_restart() == 0);
  CHECK_THROWS_AS(Optim::set_max_restart(-1), std::invalid_argument);
  CHECK(Optim::get_max_restart() == 0);
  Optim::set_max_iteration(57);
  CHECK(Optim::get_max_iteration() == 57);
  Optim::set_gradient_tolerance(0.0125);
  CHECK(Optim::get_gradient_tolerance() == 0.0125);
  Optim::set_objective_rel_tolerance(0.0025);
  CHECK(Optim::get_objective_rel_tolerance() == 0.0025);
  Parallel::set_num_threads_percent(0.5);
  CHECK(Parallel::get_num_threads_percent() == 0.5);
  Parallel::set_thread_pool_size(2);
  CHECK(Parallel::get_thread_pool_size() == 2);
  Parallel::set_thread_start_delay_ms(7);
  CHECK(Parallel::get_thread_start_delay_ms() == 7);
  Parallel::set_blas_threads_min_n(250);
  CHECK(Parallel::get_blas_threads_min_n() == 250);
  Parallel::set_omp_min_rows(300);
  CHECK(Parallel::get_omp_min_rows() == 300);
  LinearAlgebra::set_chol_jitter(1e-7);
  CHECK(LinearAlgebra::get_chol_jitter() == 1e-7);
}

// Hidden case, run by ctest with every former LK_* variable set
// (tests/CMakeLists.txt, SettingsTest/LK_environment_ignored): the library reads
// no environment variable since 2.0 (#523), the defaults are unchanged.
TEST_CASE("Settings: LK_* environment variables are ignored", "[.env]") {
  check_defaults();
}
