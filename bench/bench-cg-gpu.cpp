// CPU / GPU benchmark of method "cg" (protocol: bench/cg/GPU-TODO.md, driver: bench/cg/gpu_bench.py).
//
//   bench-cg-gpu info
//   bench-cg-gpu check [quick]                          CPU and GPU agree (exit 1 if not)
//   bench-cg-gpu <what> <mode> <cov> <n> <d> <seed> <reps>
//
// <what> = eval: median time of <reps> log-likelihoods, without then with gradient, at a fixed theta;
//          predict: mean and standard deviation at 100 points, same theta;
//          fit: BFGS fit, then the same predict.
//
// <mode> = <cpu|gpu>:<method>[:free][:mixed], e.g. cpu:exact, gpu:cg, gpu:cg(0):free
// (free: matrix-free; mixed: Gpu::set_mixed_precision). Results: lines "ROW:key=value;...".
#include "libKriging/utils/lk_armadillo.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "libKriging/Gpu.hpp"
#include "libKriging/Kriging.hpp"
#include "libKriging/LinearAlgebra.hpp"
#include "libKriging/Parallel.hpp"

namespace {

template <class F>
double seconds(F&& f) {
  const auto t0 = std::chrono::steady_clock::now();
  f();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Same function as bench/cg/one.py: smooth, noise-free
arma::vec test_function(const arma::mat& X) {
  const int d = static_cast<int>(X.n_cols);
  arma::vec y = 2 * X.col(0) % X.col(1);
  for (int k = 0; k < d; ++k)
    y += arma::sin((1.0 + 5.0 * (d - 1 - k) / std::max(d - 1, 1)) * X.col(k) + k);
  return y;
}

// Applies a mode, returns the fit method
std::string configure(const std::string& mode) {
  static const int gpu_mb = Gpu::get_dense_max_mb();
  static const int cpu_mb = LinearAlgebra::get_cg_dense_max_mb();
  std::vector<std::string> part;
  std::stringstream ss(mode);
  for (std::string s; std::getline(ss, s, ':');)
    part.push_back(s);
  if (part.size() < 2 || (part[0] != "cpu" && part[0] != "gpu"))
    throw std::invalid_argument("unknown mode " + mode);
  bool free = false, mixed = false;
  for (std::size_t i = 2; i < part.size(); ++i) {
    free = free || part[i] == "free";
    mixed = mixed || part[i] == "mixed";
    if (part[i] != "free" && part[i] != "mixed")
      throw std::invalid_argument("unknown option in mode " + mode);
  }
  Gpu::set_enabled(part[0] == "gpu");
  if (part[0] == "gpu" && Gpu::active_backend() == "none")
    throw std::runtime_error("mode " + mode + ": no active GPU backend");
  Gpu::set_dense_max_mb(free ? 0 : gpu_mb);
  LinearAlgebra::set_cg_dense_max_mb(free ? 0 : cpu_mb);
  Gpu::set_mixed_precision(mixed);
  return part[1];
}

std::string family(const std::string& method) {
  return method.substr(0, method.find('('));
}

Kriging at_theta(const arma::vec& y,
                 const arma::mat& X,
                 const std::string& cov,
                 const arma::vec& theta,
                 const std::string& method) {
  Kriging::Parameters p;
  p.theta = theta.t();
  p.is_theta_estim = false;
  return Kriging(y, X, cov, Trend::RegressionModel::Constant, false, "none", "LL", p, method);
}

std::tuple<double, arma::vec> evaluate(Kriging& k, const std::string& method, const arma::vec& theta, bool grad) {
  return family(method) == "cg" ? k.logLikelihoodCGFun(theta, grad) : k.logLikelihoodFun(theta, grad, false);
}

int info() {
  Gpu::set_enabled(true);
  std::cout << "ROW:compiled_backends=" << Gpu::compiled_backends() << ";active_backend=" << Gpu::active_backend()
            << ";gpu_dense_max_mb=" << Gpu::get_dense_max_mb()
            << ";cpu_dense_max_mb=" << LinearAlgebra::get_cg_dense_max_mb()
            << ";threads=" << Parallel::get_num_threads() << std::endl;
  return 0;
}

// Prints one "ROW:" line per completed step: a run stopped by a timeout keeps the previous ones
int run(const std::string& what,
        const std::string& mode,
        const std::string& cov,
        arma::uword n,
        arma::uword d,
        int seed,
        int reps) {
  const std::string method = configure(mode);
  std::cout << "BACKEND:" << Gpu::active_backend() << std::endl;
  arma::arma_rng::set_seed(1000 * seed + static_cast<int>(d));
  const arma::mat Xt(100, d, arma::fill::randu);
  const arma::mat X(n, d, arma::fill::randu);
  const arma::vec y = test_function(X), yt = test_function(Xt);

  std::unique_ptr<Kriging> k;
  arma::vec theta(d, arma::fill::value(0.5 * std::sqrt(static_cast<double>(d))));
  if (what == "fit") {
    const double t = seconds([&] {
      k = std::make_unique<Kriging>(
          y, X, cov, Trend::RegressionModel::Constant, false, "BFGS", "LL", Kriging::Parameters{}, method);
    });
    theta = k->theta();
    std::printf("ROW:t_fit=%.6g;theta=", t);
    for (const double v : theta)
      std::printf("%.5g ", v);
    std::printf("\n");
  } else {  // device initialization included
    const double t = seconds([&] { k = std::make_unique<Kriging>(at_theta(y, X, cov, theta, method)); });
    std::printf("ROW:t_fit=%.6g\n", t);
  }
  std::fflush(stdout);

  if (what == "eval")
    for (const bool grad : {false, true}) {
      arma::vec t(reps), g;
      for (int r = 0; r < reps; ++r) {
        // theta moves: no cache keyed on theta is hit
        const arma::vec th = theta * (1 + 1e-3 * (r + 1 + (grad ? reps : 0)));
        t(r) = seconds([&] { g = std::get<1>(evaluate(*k, method, th, grad)); });
      }
      std::printf("ROW:%s=%.6g", grad ? "t_grad" : "t_ll", arma::median(t));
      if (grad)
        std::printf(";grad_norm=%.8g", arma::norm(g));
      std::printf("\n");
      std::fflush(stdout);
    }
  if (what != "predict") {
    std::printf("ROW:ll=%.10g", std::get<0>(evaluate(*k, method, theta, false)));
    if (n <= 8000) {  // exact log-likelihood at the same theta: the common yardstick
      const bool enabled = Gpu::get_enabled();
      Gpu::set_enabled(false);
      std::printf(";ll_exact=%.10g", at_theta(y, X, cov, theta, "exact").logLikelihood());
      Gpu::set_enabled(enabled);
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  if (what != "eval") {
    arma::vec mean, sd;
    const double t = seconds([&] {
      auto p = k->predict(Xt, true, false, false, family(method));
      mean = std::get<0>(p);
      sd = std::get<1>(p);
    });
    std::printf("ROW:t_predict=%.6g;rmse_rel=%.4g;cover95=%.3f\n",
                t,
                std::sqrt(arma::mean(arma::square(mean - yt))) / arma::stddev(yt),
                arma::mean(arma::conv_to<arma::vec>::from(arma::abs(mean - yt) <= 1.96 * sd)));
  }
  return 0;
}

// Same probes on both sides: the differences are those of the solves
int check(bool quick) {
  int bad = 0;
  const double num_nugget = LinearAlgebra::get_num_nugget();
  const std::vector<std::pair<int, int>> sizes
      = quick ? std::vector<std::pair<int, int>>{{300, 2}} : std::vector<std::pair<int, int>>{{300, 2}, {1000, 5}};
  for (const std::string cov : {"gauss", "matern5_2", "matern3_2", "exp"})
    for (const auto& [n, d] : sizes) {
      arma::arma_rng::set_seed(1);
      const arma::mat X(n, d, arma::fill::randu), Xt(50, d, arma::fill::randu);
      const arma::vec y = test_function(X), theta(d, arma::fill::value(0.3));
      const double sy = arma::stddev(y);
      for (const std::string method : {"cg", "cg(0)"})
        for (const std::string opt : {"", ":free"}) {
          // without preconditioner the solves do not converge on these matrices,
          // whatever the device: a larger nugget, which also checks the shift of
          // the diagonal on the device
          LinearAlgebra::set_num_nugget(method == "cg(0)" ? 1e-3 : num_nugget);
          auto side = [&](const std::string& device) {
            configure(device + ":" + method + opt);
            Kriging k = at_theta(y, X, cov, theta, method);
            auto [ll, g] = k.logLikelihoodCGFun(theta, true);
            auto p = k.predict(Xt, true, false, false, "cg");
            return std::make_tuple(ll, g, arma::vec(std::get<0>(p)), arma::vec(std::get<1>(p)));
          };
          const auto [l0, g0, m0, s0] = side("cpu");
          const auto [l1, g1, m1, s1] = side("gpu");
          const double el = std::abs(l1 - l0) / std::max(std::abs(l0), static_cast<double>(n));
          const double eg = arma::norm(g1 - g0) / arma::norm(g0);
          const double em = arma::abs(m1 - m0).max() / sy, es = arma::abs(s1 - s0).max() / sy;
          const bool ok = el < 1e-3 && eg < 1e-2 && em < 1e-4 && es < 1e-4;  // false on NaN
          bad += !ok;
          std::printf("%-4s %s %-9s n=%d d=%d %-5s %-5s ll %.1e grad %.1e mean %.1e sd %.1e\n",
                      ok ? "ok" : "FAIL",
                      Gpu::active_backend().c_str(),
                      cov.c_str(),
                      n,
                      d,
                      method.c_str(),
                      opt.empty() ? "dense" : "free",
                      el,
                      eg,
                      em,
                      es);
          std::fflush(stdout);
        }
    }
  LinearAlgebra::set_num_nugget(num_nugget);
  std::printf("%d failure(s)\n", bad);
  return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> a(argv + 1, argv + argc);
  try {
    if (a.size() == 1 && a[0] == "info")
      return info();
    if (!a.empty() && a[0] == "check")
      return check(a.size() > 1 && a[1] == "quick");
    if (a.size() == 7 && (a[0] == "eval" || a[0] == "predict" || a[0] == "fit"))
      return run(a[0], a[1], a[2], std::stoul(a[3]), std::stoul(a[4]), std::stoi(a[5]), std::stoi(a[6]));
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 2;
  }
  std::cerr << "usage: bench-cg-gpu info | check [quick] | eval|predict|fit <mode> <cov> <n> <d> <seed> <reps>"
            << std::endl;
  return 2;
}
