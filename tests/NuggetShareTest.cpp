// clang-format off
// Must be first
#define CATCH_CONFIG_MAIN
#include "libKriging/utils/lk_armadillo.hpp"

#include <catch2/catch.hpp>
#include "libKriging/Kriging.hpp"
#include "libKriging/Optim.hpp"
#include <cmath>
// clang-format on

/**
 * @file NuggetShareTest.cpp
 * @brief Nugget share 1 - alpha of the Kriging nugget fits optimized on a log scale.
 *
 * On noise-free data the LL of a nugget fit keeps increasing as the nugget
 * share 1 - alpha decreases, down to where R is near singular. The former
 * reparametrization -log(1 + 1e-3 - alpha) was linear in alpha below
 * 1 - alpha ~ 1e-3: BFGS stopped on alpha = 1 with short ranges, up to 2
 * orders of magnitude less accurate (bench/duqling: dms_simple, linear21,
 * oo15). On -log(1 - alpha) it reaches the optimizer's floor 3 n eps; noisy
 * data keep their nugget.
 */

namespace {

struct FitResult {
  double ll;
  double fvu;
  double share;        // nugget / (sigma2 + nugget)
  double nugget;       // in y units
  double ll_share_up;  // LL with the nugget share x 10 (1e-14 if it is 0)
};

FitResult fit(const arma::mat& X,
              const arma::vec& y,
              const arma::mat& Xt,
              const arma::vec& yt,
              Kriging::NoiseModel noise) {
  Kriging k("matern5_2", noise);
  k.fit(y, X, Trend::RegressionModel::Constant, true, "BFGS4", "LL", Kriging::Parameters{});
  const arma::vec m = std::get<0>(k.predict(Xt, false, false, false));
  const double fvu = arma::accu(arma::square(m - yt)) / arma::accu(arma::square(yt - arma::mean(yt)));
  if (noise != Kriging::NoiseModel::Nugget)
    return {k.logLikelihood(), fvu, 0.0, 0.0, 0.0};
  const double share = k.nugget() / (k.sigma2() + k.nugget());
  auto ll_at = [&k](double s) {
    arma::vec gamma = arma::join_cols(k.theta(), arma::vec{1.0 - s});
    return std::get<0>(k.logLikelihoodFun(gamma, false, false));
  };
  const double up = (share > 0) ? 10 * share : 1e-14;
  return {k.logLikelihood(), fvu, share, k.nugget(), ll_at(up)};
}

// smooth, noise-free
arma::vec smooth_fun(const arma::mat& X) {
  return arma::sin(2 * X.col(0)) + arma::square(X.col(1)) + X.col(0) % X.col(1);
}

}  // namespace

TEST_CASE("nugget share: noise-free data, the nugget fit is as accurate as the noise-free fit", "[nuggetshare]") {
  arma::arma_rng::set_seed(1234);
  const arma::mat X = arma::randu(100, 2), Xt = arma::randu(500, 2);
  const arma::vec y = smooth_fun(X), yt = smooth_fun(Xt);
  const FitResult none = fit(X, y, Xt, yt, Kriging::NoiseModel::None);
  const FitResult nugget = fit(X, y, Xt, yt, Kriging::NoiseModel::Nugget);
  INFO("noise-free fit: LL " << none.ll << ", FVU " << none.fvu << "\nnugget fit: LL " << nugget.ll << ", FVU "
                             << nugget.fvu << ", nugget share " << nugget.share);
  INFO("LL with the nugget share x 10: " << nugget.ll_share_up);
  // the share reaches the optimizer's floor 3 n eps (the LL keeps increasing on
  // noise-free data); the former fit stopped on share 0 at shorter ranges
  // (LL 780.7, FVU 9.8e-12; now LL 795.6, FVU 1.1e-11)
  const double floor = 3.0 * static_cast<double>(X.n_rows) * arma::datum::eps;
  CHECK(nugget.share == Approx(floor).epsilon(0.02));
  CHECK(nugget.ll >= nugget.ll_share_up);
  CHECK(nugget.ll > none.ll);
  CHECK(nugget.fvu < 10.0 * none.fvu);
}

TEST_CASE("nugget share: noisy data keep their nugget", "[nuggetshare]") {
  arma::arma_rng::set_seed(4321);
  const arma::mat X = arma::randu(200, 2), Xt = arma::randu(500, 2);
  const arma::vec f = smooth_fun(X);
  const double noise_sd = 0.1 * arma::stddev(f);
  const arma::vec y = f + noise_sd * arma::randn(200);
  const FitResult nugget = fit(X, y, Xt, smooth_fun(Xt), Kriging::NoiseModel::Nugget);
  const double noise_var = noise_sd * noise_sd;
  INFO("nugget " << nugget.nugget << ", noise variance " << noise_var << ", nugget share " << nugget.share);
  CHECK(nugget.nugget > noise_var / 2);
  CHECK(nugget.nugget < noise_var * 2);
}
