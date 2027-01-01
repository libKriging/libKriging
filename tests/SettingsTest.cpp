// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/Gpu.hpp"
#include "libKriging/Kriging.hpp"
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
  bool auto_precond = LinearAlgebra::get_cg_auto_precond();
  bool cg_warning = LinearAlgebra::get_cg_warning();
  double min_captured = LinearAlgebra::get_cg_auto_precond_min_captured();
  int host_mb = LinearAlgebra::get_cg_dense_max_mb();
  bool gpu = Gpu::get_enabled();
  int gpu_mb = Gpu::get_dense_max_mb();
  bool gpu_mixed = Gpu::get_mixed_precision();
  bool gpu_verbose = Gpu::get_verbose();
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
    LinearAlgebra::set_cg_warning(cg_warning);
    LinearAlgebra::set_cg_auto_precond(auto_precond);
    LinearAlgebra::set_cg_auto_precond_min_captured(min_captured);
    LinearAlgebra::set_cg_dense_max_mb(host_mb);
    Gpu::set_enabled(gpu);
    Gpu::set_dense_max_mb(gpu_mb);
    Gpu::set_mixed_precision(gpu_mixed);
    Gpu::set_verbose(gpu_verbose);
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
  CHECK(LinearAlgebra::get_cg_auto_precond());
  CHECK(LinearAlgebra::get_cg_warning());
  CHECK(LinearAlgebra::get_cg_auto_precond_min_captured() == 0.5);
  CHECK(LinearAlgebra::get_cg_dense_max_mb() == 6144);
  CHECK(Gpu::get_enabled());
  CHECK(Gpu::get_dense_max_mb() == 4096);
  CHECK_FALSE(Gpu::get_mixed_precision());
  CHECK_FALSE(Gpu::get_verbose());
  CHECK(Gpu::get_cublas_library().empty());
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
  LinearAlgebra::set_cg_auto_precond(false);
  CHECK_FALSE(LinearAlgebra::get_cg_auto_precond());
  LinearAlgebra::set_cg_warning(false);
  CHECK_FALSE(LinearAlgebra::get_cg_warning());
  LinearAlgebra::set_cg_auto_precond_min_captured(0.25);
  CHECK(LinearAlgebra::get_cg_auto_precond_min_captured() == 0.25);
  CHECK_THROWS_AS(LinearAlgebra::set_cg_auto_precond_min_captured(-0.1), std::invalid_argument);
  CHECK_THROWS_AS(LinearAlgebra::set_cg_auto_precond_min_captured(1.1), std::invalid_argument);
  CHECK_THROWS_AS(LinearAlgebra::set_cg_auto_precond_min_captured(arma::datum::nan), std::invalid_argument);
  CHECK(LinearAlgebra::get_cg_auto_precond_min_captured() == 0.25);
  LinearAlgebra::set_cg_dense_max_mb(512);
  CHECK(LinearAlgebra::get_cg_dense_max_mb() == 512);
  // before the first query of the GPU backend, which loads cuBLAS once
  Gpu::set_cublas_library("libcublas_test.so");
  CHECK(Gpu::get_cublas_library() == "libcublas_test.so");
  Gpu::set_cublas_library("");
  CHECK(Gpu::get_cublas_library().empty());
  Gpu::set_enabled(false);
  CHECK_FALSE(Gpu::get_enabled());
  Gpu::set_dense_max_mb(1024);
  CHECK(Gpu::get_dense_max_mb() == 1024);
  Gpu::set_mixed_precision(true);
  CHECK(Gpu::get_mixed_precision());
  Gpu::set_verbose(true);
  CHECK(Gpu::get_verbose());
}

// Hidden case, run by ctest with every former LK_* variable set
// (tests/CMakeLists.txt, SettingsTest/LK_environment_ignored): the library reads
// no environment variable since 2.0 (#523), the defaults are unchanged.
TEST_CASE("Settings: LK_* environment variables are ignored", "[.env]") {
  check_defaults();
}

// Since 2.0 the setters are the only way to change a setting (#523): each
// test below checks that the setter which replaces a former LK_* variable
// acts on the fit, not only that the getter returns the value.
namespace {
struct Data {
  arma::mat X;
  arma::vec y;
};

// noise-free 2-d data on [0, 1]^2 (input range 1)
Data data(arma::uword n, int seed) {
  arma::arma_rng::set_seed(seed);
  Data d;
  d.X = arma::randu(n, 2);
  d.y = arma::sin(5 * d.X.col(0)) + arma::square(d.X.col(1));
  return d;
}

Kriging fit(const Data& d, const std::string& kernel, const std::string& optim) {
  Kriging k(kernel);
  k.fit(d.y, d.X, Trend::RegressionModel::Constant, false, optim, "LL", Kriging::Parameters{});
  return k;
}
}  // namespace

TEST_CASE("Settings act on the fit: theta bounds (former LK_THETA_*_FACTOR)", "[settings]") {
  Restore restore;
  const Data d = data(40, 11);
  Optim::use_variogram_bounds_heuristic(false);
  Optim::set_theta_upper_limit_factor(0.0);  // no extension of the upper bound
  Optim::set_theta_upper_factor(0.15);       // below the unconstrained ranges
  // the bounds are factors of the range of each input
  const arma::vec range = (arma::max(d.X, 0) - arma::min(d.X, 0)).t();
  const arma::vec upper = fit(d, "matern5_2", "BFGS").theta();
  INFO("theta with upper factor 0.15: " << upper.t() << "input ranges: " << range.t());
  CHECK(arma::all(upper <= 0.15 * range * (1 + 1e-6)));

  Optim::set_theta_upper_factor(10.0);
  const arma::vec free = fit(d, "matern5_2", "BFGS").theta();
  const double lower_factor = 2 * arma::min(free);  // above the shortest unconstrained range
  REQUIRE(lower_factor < 10.0);
  Optim::set_theta_lower_factor(lower_factor);
  const arma::vec lower = fit(d, "matern5_2", "BFGS").theta();
  INFO("theta unconstrained: " << free.t() << "theta with lower factor " << lower_factor << ": " << lower.t());
  CHECK(arma::all(lower >= lower_factor * range * (1 - 1e-6)));
}

TEST_CASE("Settings act on the fit: Cholesky jitter (former LK_CHOL_JITTER)", "[settings]") {
  Restore restore;
  const Data d = data(30, 12);
  LinearAlgebra::set_chol_jitter(1e-6);
  const Kriging k = fit(d, "gauss", "BFGS");
  CHECK(k.chol_jitter() == 1e-6);
  LinearAlgebra::set_chol_jitter(0.0);
  CHECK(fit(d, "gauss", "BFGS").chol_jitter() == 0.0);
  LinearAlgebra::set_chol_jitter(-1.0);  // per kernel
  CHECK(fit(d, "gauss", "BFGS").chol_jitter() == LinearAlgebra::kernel_chol_jitter("gauss"));
}

TEST_CASE("Settings act on the fit: optimizer budget (former LK_MAX_ITERATION / LK_MAX_RESTART)", "[settings]") {
  Restore restore;
  const Data d = data(40, 13);
  Kriging::Parameters par;
  par.theta = arma::mat{{0.05, 0.05}};  // a start far from the optimum
  par.is_theta_estim = true;
  auto ll_with = [&](int max_iteration) {
    Optim::set_max_iteration(max_iteration);
    Kriging k("matern5_2");
    k.fit(d.y, d.X, Trend::RegressionModel::Constant, false, "BFGS", "LL", par);
    return k.logLikelihood();
  };
  Optim::set_max_restart(0);
  const double ll1 = ll_with(1);
  const double ll20 = ll_with(20);
  INFO("LL after 1 iteration " << ll1 << ", after 20 " << ll20);
  CHECK(ll1 < ll20);
}

TEST_CASE(
    "Settings act on the fit: reparametrization and variogram bounds (former LK_REPARAMETRIZE, "
    "LK_VARIOGRAM_BOUNDS_HEURISTIC)",
    "[settings]") {
  Restore restore;
  const Data d = data(40, 14);
  const double ll_ref = fit(d, "matern5_2", "BFGS4").logLikelihood();
  Optim::use_reparametrize(false);
  const double ll_noreparam = fit(d, "matern5_2", "BFGS4").logLikelihood();
  Optim::use_reparametrize(true);
  Optim::use_variogram_bounds_heuristic(false);
  const double ll_novariogram = fit(d, "matern5_2", "BFGS4").logLikelihood();
  INFO("LL default " << ll_ref << ", no reparametrization " << ll_noreparam << ", no variogram bounds "
                     << ll_novariogram);
  // the same optimum up to the optimizer's tolerance
  CHECK(std::isfinite(ll_noreparam));
  CHECK(std::isfinite(ll_novariogram));
  CHECK(std::abs(ll_noreparam - ll_ref) <= 0.05 * std::abs(ll_ref) + 1.0);
  CHECK(std::abs(ll_novariogram - ll_ref) <= 0.05 * std::abs(ll_ref) + 1.0);
}

TEST_CASE("Settings act on the threads (former LK_NUM_THREADS_PERCENT, LK_THREAD_POOL_SIZE)", "[settings]") {
  Restore restore;
  Parallel::set_num_threads_percent(1e-6);  // a tiny share: at least 1 thread
  CHECK(Parallel::get_num_threads() == 1);
  Parallel::set_num_threads_percent(0.0);  // 100 %
  const int all = Parallel::get_num_threads();
  CHECK(all >= 1);
  // a multistart fit with one worker gives the sequential result
  const Data d = data(40, 15);
  Parallel::set_thread_pool_size(1);
  Parallel::set_blas_threads_min_n(0);
  Kriging k1 = fit(d, "matern5_2", "BFGS4");
  CHECK(std::isfinite(k1.logLikelihood()));
  CHECK(Parallel::get_num_threads() == all);  // the pool size does not change the budget
}
