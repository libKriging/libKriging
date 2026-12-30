// Precision and time of ONE evaluation (log-likelihood + gradient) of the
// iterative method against the exact one, by preconditioner rank, number of
// probes and Lanczos steps: rank_probes <n> <d> <seed>  -> CSV lines.
// Same function as one.py; theta = {0.3, 1, 3} x the exact optimum. Gradient
// errors in d(ll)/d(log theta), i.e. in log-likelihood units.
// Not part of the CMake build: link with libKriging.a, OMP_NUM_THREADS=1.
#include "libKriging/utils/lk_armadillo.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include "../../tests/IterativeTestAccess.hpp"
#include "libKriging/Kriging.hpp"
#include "libKriging/LinearAlgebra.hpp"

template <class F>
static double seconds(F&& f) {
  const auto t0 = std::chrono::steady_clock::now();
  f();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main(int, char** v) {
  const int n = std::atoi(v[1]), d = std::atoi(v[2]), seed = std::atoi(v[3]);
  arma::arma_rng::set_seed(1000 * seed + d);
  LinearAlgebra::set_cg_warning(false);
  const arma::mat X(n, d, arma::fill::randu);
  arma::vec y = 2 * X.col(0) % X.col(1);
  for (int k = 0; k < d; ++k)
    y += arma::sin((1.0 + 5.0 * (d - 1 - k) / std::max(d - 1, 1)) * X.col(k) + k);
  const auto trend = Trend::RegressionModel::Constant;
  const Kriging ref(y, X, "matern5_2", trend, false, "BFGS", "LL", {}, "exact");
  const arma::vec opt = ref.theta();
  for (double c : {0.3, 1.0, 3.0}) {
    const arma::vec theta = c * opt;
    Kriging::Parameters p;
    p.theta = theta.t();
    p.is_theta_estim = false;
    Kriging e(y, X, "matern5_2", trend, false, "none", "LL", p, "exact");
    double le;
    arma::vec ge;
    const double te = seconds([&] { std::tie(le, ge) = e.logLikelihoodFun(theta, true, false); });
    std::printf("CSV:%d,%d,%d,%g,0,0,0,%.4f,%.2f,0,0,0\n", n, d, seed, c, te, le);
    for (int steps : {20, 60})
      for (int rank : {25, 50, 100, 200, 400})
        for (int m : {5, 10, 30, 100}) {
          if (steps == 60 && m != 30)
            continue;
          Kriging k(y, X, "matern5_2", trend, false, "none", "LL", p, "iterative(" + std::to_string(rank) + ")");
          IterativeTestAccess::set(k, IterativeTestAccess::spec(m, rank, steps));
          double l;
          arma::vec g;
          const double t = seconds([&] { std::tie(l, g) = k.logLikelihoodIterativeFun(theta, true); });
          std::printf("CSV:%d,%d,%d,%g,%d,%d,%d,%.4f,%.2f,%.3f,%.3f,%d\n",
                      n,
                      d,
                      seed,
                      c,
                      rank,
                      m,
                      steps,
                      t,
                      le,
                      l - le,
                      arma::norm((g - ge) % theta),
                      static_cast<int>(k.iterative_cg_n_unconverged()));
          std::fflush(stdout);
        }
  }
}
