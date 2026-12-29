// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/Kriging.hpp"
#include "libKriging/Optim.hpp"
#include "libKriging/Parallel.hpp"
#include "libKriging/WarpKriging.hpp"
#include "blas_counts.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <string>
#include <thread>
// clang-format on

#ifdef _OPENMP
#include <omp.h>
#endif

#if !defined(_WIN32) && defined(_POSIX_VERSION)
#include <sys/wait.h>
#include <unistd.h>
#include "test_fork_exit.hpp"
#define LK_TEST_FORK 1
#endif

// A fit must leave the caller's BLAS / OpenMP thread counts as it found them:
// a multistart that resets them to 1 thread makes every later predict,
// simulate or update single-threaded. A fork() quiesces them to 1 thread in
// the child only; the parent gets its counts back once fork() returns.

#if !defined(_MSC_VER) && (!defined(__APPLE__) || !defined(__arm64__))
extern "C" {
void openblas_set_num_threads(int num_threads) __attribute__((weak));
int openblas_get_num_threads() __attribute__((weak));
}
#define LK_TEST_OPENBLAS 1
#endif

#if defined(__ELF__)
// Intel MKL / oneMKL, C entry points (absent without MKL)
extern "C" {
int MKL_Get_Max_Threads() __attribute__((weak));
}
#define LK_TEST_MKL 1
#endif

namespace {

struct Threads {
  int blas = 0;
  int omp = 0;
};

Threads get_threads() {
  Threads t;
#ifdef LK_TEST_OPENBLAS
  if (openblas_get_num_threads)
    t.blas = openblas_get_num_threads();
#endif
#ifdef _OPENMP
  t.omp = omp_get_max_threads();
#endif
  return t;
}

void set_threads(int n) {
#ifdef LK_TEST_OPENBLAS
  if (openblas_set_num_threads)
    openblas_set_num_threads(n);
#endif
#ifdef _OPENMP
  omp_set_num_threads(n);
#endif
}

// Sets 3 threads (read back: OpenBLAS may cap it) for the test scope.
struct ThreeThreads {
  Threads initial = get_threads();
  Threads set;
  ThreeThreads() {
    set_threads(3);
    set = get_threads();
  }
  ~ThreeThreads() { set_threads(initial.omp > 0 ? initial.omp : (initial.blas > 0 ? initial.blas : 1)); }
};

bool readable(const Threads& t) {
  return t.blas > 0 || t.omp > 0;
}

void data(arma::vec& y, arma::mat& X, arma::uword n = 40) {
  arma::arma_rng::set_seed(123);
  X = arma::randu(n, 2);
  y = arma::sum(arma::sin(3 * X), 1);
}

// Largest OpenBLAS thread count seen by a monitoring thread while `run` runs
// (0 when OpenBLAS is absent): the library sets it to the budget for a call,
// to each worker's share in a multistart pool.
template <typename F>
int max_blas_threads_during(F run) {
#ifdef LK_TEST_OPENBLAS
  if (!openblas_get_num_threads)
    return (run(), 0);
  std::atomic<bool> done{false};
  std::atomic<int> seen{0};
  std::thread monitor([&] {
    while (!done.load()) {
      const int b = openblas_get_num_threads();
      if (b > seen.load())
        seen.store(b);
      std::this_thread::yield();
    }
  });
  run();
  done.store(true);
  monitor.join();
  return seen.load();
#else
  return (run(), 0);
#endif
}

// Smallest OpenBLAS thread count seen while `run` runs (0 without OpenBLAS).
template <typename F>
int min_blas_threads_during(F run) {
#ifdef LK_TEST_OPENBLAS
  if (!openblas_get_num_threads)
    return (run(), 0);
  std::atomic<bool> done{false};
  std::atomic<bool> started{false};
  std::atomic<int> seen{openblas_get_num_threads()};
  std::thread monitor([&] {
    started.store(true);
    while (!done.load()) {
      const int b = openblas_get_num_threads();
      if (b < seen.load())
        seen.store(b);
      std::this_thread::yield();
    }
  });
  // `run` can take a few milliseconds only: start it once the monitor samples, or a fit
  // can set and restore the count before the monitor thread is first scheduled
  while (!started.load())
    std::this_thread::yield();
  run();
  done.store(true);
  monitor.join();
  return seen.load();
#else
  return (run(), 0);
#endif
}

// Restores the thread budget setting at the end of a test.
struct BudgetGuard {
  double saved = Parallel::get_num_threads_percent();
  ~BudgetGuard() { Parallel::set_num_threads_percent(saved); }
};

}  // namespace

TEST_CASE("Kriging multistart fit restores the BLAS / OpenMP thread counts", "[threads]") {
  ThreeThreads guard;
  if (!readable(guard.set)) {
    WARN("no readable BLAS / OpenMP thread count in this build");
    return;
  }
  arma::vec y;
  arma::mat X;
  data(y, X);
  Kriging k(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS4");
  const Threads after = get_threads();
  CHECK(after.blas == guard.set.blas);
  CHECK(after.omp == guard.set.omp);
}

TEST_CASE("WarpKriging parallel multistart fit restores the BLAS / OpenMP thread counts", "[threads]") {
  ThreeThreads guard;
  if (!readable(guard.set)) {
    WARN("no readable BLAS / OpenMP thread count in this build");
    return;
  }
  const int pool_size = Parallel::get_thread_pool_size();
  Parallel::set_thread_pool_size(2);
  arma::vec y;
  arma::mat X;
  data(y, X, 20);
  libKriging::WarpKriging w(y, X, {"affine", "affine"}, "gauss", Trend::RegressionModel::Constant, false, "BFGS4");
  Parallel::set_thread_pool_size(pool_size);
  const Threads after = get_threads();
  CHECK(after.blas == guard.set.blas);
  CHECK(after.omp == guard.set.omp);
}

// Apple only: the bug is Accelerate's, and fits in forked children do not belong in the Linux sanitizer jobs
#if defined(LK_TEST_FORK) && defined(__APPLE__)
// Accelerate's threading mode is per thread (BLASSetThreading): the child handler makes the forking
// thread single-threaded, and the threads that the multistart pool creates afterwards in the child
// have to do the same. Before, the children of a parent that had already used Accelerate's thread
// pool were killed by SIGSEGV in their first BFGS4 fit on macOS 15 (R mclapply; Linux: no effect).
TEST_CASE("fork(): multistart fits in the children of a warmed-up parent", "[threads]") {
  arma::vec y;
  arma::mat X;
  data(y, X, 500);
  {  // parent: large multistart fit, Accelerate / OpenMP / OpenBLAS thread pools alive
    Kriging warm(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS4");
  }
  const int n_children = 3;
  pid_t pids[n_children];
  for (int c = 0; c < n_children; ++c) {
    pids[c] = fork();
    if (pids[c] == 0) {
      int code = 0;
      try {
        arma::vec yc;
        arma::mat Xc;
        data(yc, Xc, 120);
        Kriging k(yc, Xc, "gauss", Trend::RegressionModel::Constant, false, "BFGS4");  // pool threads in the child
        if (!std::isfinite(k.logLikelihood()))
          code = 2;
      } catch (...) {
        code = 3;
      }
      lk_test_fork_child_exit(code);
    }
    REQUIRE(pids[c] > 0);
  }
  for (int c = 0; c < n_children; ++c) {
    int status = 0;
    REQUIRE(waitpid(pids[c], &status, 0) == pids[c]);
    INFO("child " << c << (WIFSIGNALED(status) ? " killed by signal " + std::to_string(WTERMSIG(status)) : ""));
    CHECK(WIFEXITED(status));
    CHECK(WEXITSTATUS(status) == 0);
  }
}
#endif

#ifdef LK_TEST_FORK
TEST_CASE("fork() quiesces the child only and restores the parent's thread counts", "[threads]") {
  ThreeThreads guard;
  if (!readable(guard.set)) {
    WARN("no readable BLAS / OpenMP thread count in this build");
    return;
  }
#ifdef LK_TEST_MKL
  const int mkl_before = MKL_Get_Max_Threads ? MKL_Get_Max_Threads() : 0;
#endif
  const pid_t pid = fork();
  if (pid == 0) {
    const Threads c = get_threads();
    // The thread budget (multistart pool, OpenMP loops) is 1 in the child
    // whatever the OpenMP runtime, also without OpenMP, before and after a fit
    // made in the child (#420).
    bool ok = c.blas <= 1 && c.omp <= 1 && Parallel::get_num_threads() == 1;
    {
      arma::vec y;
      arma::mat X;
      data(y, X);
      Kriging k(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS4");
      ok = ok && k.theta().is_finite() && get_threads().blas <= 1 && Parallel::get_num_threads() == 1;
    }
#ifdef LK_TEST_MKL
    // MKL's global count is set to 1 in the child too (needed without OpenMP,
    // where nothing else lowers it: T9 log)
    if (MKL_Get_Max_Threads)
      ok = ok && MKL_Get_Max_Threads() <= 1;
#endif
    lk_test_fork_child_exit(ok ? 0 : 1);
  }
  REQUIRE(pid > 0);
  int status = 0;
  REQUIRE(waitpid(pid, &status, 0) == pid);
  CHECK(WIFEXITED(status));
  CHECK(WEXITSTATUS(status) == 0);
  const Threads after = get_threads();
  CHECK(after.blas == guard.set.blas);
  CHECK(after.omp == guard.set.omp);
#ifdef LK_TEST_MKL
  if (MKL_Get_Max_Threads)
    CHECK(MKL_Get_Max_Threads() == mkl_before);
#endif
}
#endif

#ifdef _OPENMP
// The OpenMP loops (covariance matrix, log-likelihood gradient) write
// independent entries or reduce in a fixed order: the objective, its gradient
// and an updated model do not depend on the OpenMP thread count.
TEST_CASE("Objective, gradient and update do not depend on the OpenMP thread count", "[threads]") {
  const int initial = omp_get_max_threads();
  arma::vec y;
  arma::mat X;
  data(y, X, 1200);
  const arma::vec theta{0.3, 0.5};
  Kriging::Parameters par;
  par.theta = arma::mat(theta.t());
  par.is_theta_estim = false;

  auto run = [&](int threads) {
    omp_set_num_threads(threads);
    Kriging k(y.head(900), X.head_rows(900), "matern5_2", Trend::RegressionModel::Constant, false, "none", "LL", par);
    auto [ll, grad] = k.logLikelihoodFun(theta, true, false);
    k.update(y.tail(300), X.tail_rows(300), false);
    return std::make_tuple(ll, arma::vec(grad), k.logLikelihood());
  };
  // The budget follows the OpenMP limit, and so does the BLAS count the library
  // sets for every public call, the objective functions included
  // (blas_threads_for / mkl_threads_for). The BLAS may round differently with
  // its count: MKL (n = 900, relative: ll 1.5e-11, gradient 1.1e-9, updated ll
  // 3.7e-10; T9 log), OpenBLAS 0.3.33 on Windows (ll 2.7e-10, updated ll
  // 6.3e-10; #473). With a BLAS loaded with more than 1 thread only the rounding
  // is compared, bit-identity is required by BlasThreadsTest/BLAS_NUM_THREADS=1
  // (MKL and OpenBLAS loaded with 1 thread: the BLAS count cannot change).
  // Multithreaded Accelerate may round differently from one call to the next
  // (failed intermittently on the macOS Debug job, gradient): bit-identity on
  // macOS with VECLIB_MAXIMUM_THREADS=1 (same ctest variant).
  const bool blas_count_changes = lk_test::blas_count_can_change() || lk_test::accelerate_multithreaded();
  const auto [ll1, grad1, llu1] = run(1);
  const auto [ll4, grad4, llu4] = run(4);
  omp_set_num_threads(initial);

  if (blas_count_changes) {
    WARN("BLAS on several threads: its results may depend on its count or the run, compared to 1e-8");
    CHECK(std::abs(ll1 - ll4) <= 1e-8 * std::abs(ll4));
    CHECK(arma::norm(grad1 - grad4, "inf") <= 1e-8 * arma::norm(grad4, "inf"));
    CHECK(std::abs(llu1 - llu4) <= 1e-8 * std::abs(llu4));
  } else {
    CHECK(ll1 == ll4);
    CHECK(arma::all(grad1 == grad4));
    CHECK(llu1 == llu4);
  }
}
#endif

TEST_CASE("The BLAS thread count never exceeds the thread budget during a fit", "[threads]") {
#ifdef LK_TEST_OPENBLAS
  if (!openblas_get_num_threads || !openblas_set_num_threads) {
    WARN("no OpenBLAS in this build");
    return;
  }
  BudgetGuard guard;
  // a budget of 2 threads, below the count OpenBLAS was loaded with (by
  // default the logical CPUs)
  Parallel::set_num_threads_percent(100);
  const int full = Parallel::get_num_threads();
  if (full < 2 || openblas_get_num_threads() <= 2) {
    WARN("fewer than 2 physical cores or OpenBLAS loaded with <= 2 threads: nothing to bound");
    return;
  }
  Parallel::set_num_threads_percent(2.0 / full);
  const int budget = Parallel::get_num_threads();
  REQUIRE(budget == 2);
  arma::vec y;
  arma::mat X;
  data(y, X, 60);
  // the library reads the count OpenBLAS was loaded with at its first use:
  // use it once before changing the caller's count
  Kriging(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS");
  // the caller's own count at 1: any larger value seen comes from the library
  const int initial = openblas_get_num_threads();
  openblas_set_num_threads(1);
  const int kriging_max = max_blas_threads_during(
      [&] { Kriging k(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS4"); });
  const int warp_max = max_blas_threads_during([&] {
    libKriging::WarpKriging w(y, X, {"affine", "affine"}, "gauss", Trend::RegressionModel::Constant, false, "BFGS4");
  });
  // single start: run inline with the whole budget (also shows that the
  // monitor sees the count set by the library)
  arma::vec y2;
  arma::mat X2;
  data(y2, X2, 300);
  const int single_max = max_blas_threads_during(
      [&] { Kriging k(y2, X2, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS"); });
  const int after = openblas_get_num_threads();
  openblas_set_num_threads(initial);
  INFO("budget " << budget << ", OpenBLAS max seen: Kriging BFGS4 " << kriging_max << ", WarpKriging BFGS4 " << warp_max
                 << ", Kriging BFGS " << single_max);
  CHECK(kriging_max <= budget);
  CHECK(warp_max <= budget);
  CHECK(single_max == budget);
  CHECK(after == 1);
#else
  WARN("no OpenBLAS in this build");
#endif
}

TEST_CASE("Below Parallel::get_blas_threads_min_n observations a fit runs OpenBLAS on 1 thread", "[threads]") {
#ifdef LK_TEST_OPENBLAS
  if (!openblas_get_num_threads || !openblas_set_num_threads) {
    WARN("no OpenBLAS in this build");
    return;
  }
  BudgetGuard guard;
  Parallel::set_num_threads_percent(100);
  const int budget = Parallel::get_num_threads();
  const int min_n = Parallel::get_blas_threads_min_n();
  arma::vec y;
  arma::mat X;
  data(y, X, 120);
  // first use: the library reads the count OpenBLAS was loaded with
  Kriging(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS");
  const int initial = openblas_get_num_threads();
  const int expected_large = std::min(budget, initial);
  if (expected_large < 2) {
    WARN("fewer than 2 threads: nothing to lower");
    return;
  }
  Parallel::set_blas_threads_min_n(100);
  // the small fit takes milliseconds: repeat it so that the sampling monitor sees the
  // 1-thread phase on a loaded runner too (a rule that never applies still gives the initial count)
  const int small_min = min_blas_threads_during([&] {
    for (int rep = 0; rep < 20; ++rep) {
      Kriging k(y.head(60), X.head_rows(60), "matern5_2", Trend::RegressionModel::Constant, false, "BFGS");
      k.predict(X, true, false, false);
    }
  });
  const int after = openblas_get_num_threads();
  const int large_min
      = min_blas_threads_during([&] { Kriging k(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS"); });
  Parallel::set_blas_threads_min_n(min_n);
  INFO("budget " << budget << ", initial " << initial << ", OpenBLAS min seen: n = 60 " << small_min << ", n = 120 "
                 << large_min);
  CHECK(small_min == 1);
  CHECK(after == initial);
  CHECK(large_min == expected_large);
#else
  WARN("no OpenBLAS in this build");
#endif
}

#ifdef _OPENMP
TEST_CASE("An explicit OpenMP limit of the calling thread caps the thread budget", "[threads]") {
  BudgetGuard guard;
  const int initial = omp_get_max_threads();
  Parallel::set_num_threads_percent(200);
  omp_set_num_threads(2);
  CHECK(Parallel::get_num_threads() <= 2);
  omp_set_num_threads(1);
  CHECK(Parallel::get_num_threads() == 1);
  omp_set_num_threads(initial);
}
#endif

TEST_CASE("predict, simulate and update leave the caller's BLAS / OpenMP thread counts", "[threads]") {
  ThreeThreads guard;
  if (!readable(guard.set)) {
    WARN("no readable BLAS / OpenMP thread count in this build");
    return;
  }
  arma::vec y;
  arma::mat X;
  data(y, X, 60);
  Kriging k(y.head(50), X.head_rows(50), "matern5_2", Trend::RegressionModel::Constant, false, "BFGS");
  const arma::mat Xn = arma::randu(30, 2);
  k.predict(Xn, true, true, false);
  k.simulate(10, 123, Xn, false);
  k.update(y.tail(10), X.tail_rows(10), false);
  const Threads after = get_threads();
  CHECK(after.blas == guard.set.blas);
  CHECK(after.omp == guard.set.omp);
}

// The budget changes only how many threads run the computations: the
// objective, its gradient and an updated model agree to rounding for budgets
// of 1 to 2x the cores. The BLAS count follows the budget, and a BLAS may split
// its sums by thread (MKL; OpenBLAS 0.3.33 on Windows: 2.8e-10 relative on ll,
// #473): 1e-12 relative when its count cannot change, 1e-8 otherwise.
TEST_CASE("Objective, gradient and update do not depend on the thread budget", "[threads]") {
  BudgetGuard guard;
  arma::vec y;
  arma::mat X;
  data(y, X, 1200);
  const arma::vec theta{0.3, 0.5};
  Kriging::Parameters par;
  par.theta = arma::mat(theta.t());
  par.is_theta_estim = false;

  auto run = [&](double percent) {
    Parallel::set_num_threads_percent(percent);
    Kriging k(y.head(900), X.head_rows(900), "matern5_2", Trend::RegressionModel::Constant, false, "none", "LL", par);
    auto [ll, grad] = k.logLikelihoodFun(theta, true, false);
    k.update(y.tail(300), X.tail_rows(300), false);
    return std::make_tuple(ll, arma::vec(grad), k.logLikelihood());
  };
  const double tol = lk_test::blas_count_can_change() ? 1e-8 : 1e-12;
  const auto [ll0, grad0, llu0] = run(1e-6);  // 1 thread
  for (const double percent : {20.0, 50.0, 100.0, 200.0}) {
    const auto [ll, grad, llu] = run(percent);
    INFO("budget " << Parallel::get_num_threads() << " threads, tolerance " << tol);
    CHECK(std::abs(ll - ll0) <= tol * std::abs(ll0));
    CHECK(arma::norm(grad - grad0) <= tol * arma::norm(grad0));
    CHECK(std::abs(llu - llu0) <= tol * std::abs(llu0));
  }
}

// With MKL, the library lowers the MKL count of the calling thread to the
// budget for a call and of each pool worker to its share (thread-local,
// MKL_Set_Num_Threads_Local); the caller's count is restored after.
TEST_CASE("A fit leaves the caller's MKL thread count unchanged", "[threads]") {
#ifdef LK_TEST_MKL
  if (!MKL_Get_Max_Threads) {
    WARN("no MKL in this process");
    return;
  }
  BudgetGuard guard;
  Parallel::set_num_threads_percent(1e-6);  // budget 1: below MKL's count when it has more than 1
  const int before = MKL_Get_Max_Threads();
  arma::vec y;
  arma::mat X;
  data(y, X, 60);
  Kriging k(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS4");
  CHECK(MKL_Get_Max_Threads() == before);
#else
  WARN("no MKL weak symbols on this platform");
#endif
}

// Hidden: run by the BlasThreadsTest/OPENBLAS_NUM_THREADS test with
// OPENBLAS_NUM_THREADS=1 in its environment (tests/CMakeLists.txt): an OpenBLAS
// loaded with fewer threads than the budget is kept as it is, the budget
// itself (pool, OpenMP) is not reduced.
TEST_CASE("An OpenBLAS loaded with fewer threads than the budget keeps its count", "[.openblas_env]") {
  const char* v = std::getenv("OPENBLAS_NUM_THREADS");
  REQUIRE(v != nullptr);
  const int loaded = std::stoi(v);
  BudgetGuard guard;
  Parallel::set_num_threads_percent(100);
  arma::vec y;
  arma::mat X;
  data(y, X, 60);
  const int seen = max_blas_threads_during(
      [&] { Kriging k(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "BFGS4"); });
  INFO("OPENBLAS_NUM_THREADS " << loaded << ", budget " << Parallel::get_num_threads() << ", OpenBLAS max seen "
                               << seen);
  CHECK(seen <= loaded);
#ifndef _OPENMP
  CHECK(Parallel::get_num_threads() >= 1);
#endif
}
