// Values of the C++ API on a fixed problem, the reference of
// compare_values.py: the scenario of values_python.py (keep them together),
// same output format. Build it against an installed libKriging
// (CMakeLists.txt of this directory).
// Usage: values_cpp <output file>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "libKriging/Kriging.hpp"
#include "libKriging/MLPKriging.hpp"
#include "libKriging/Trend.hpp"
#include "libKriging/WarpKriging.hpp"

using libKriging::MLPKriging;
using libKriging::WarpKriging;

namespace {

std::vector<std::string> out;

void put(const std::string& key, const arma::mat& value) {
  std::string line = key + "\t";
  char buf[64];
  for (arma::uword j = 0; j < value.n_elem; ++j) {  // column-major, as the bindings
    std::snprintf(buf, sizeof(buf), "%.17g", value(j));
    line += (j ? "," : "") + std::string(buf);
  }
  out.push_back(line);
}

void put(const std::string& key, double value) {
  put(key, arma::mat{value});
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: values_cpp <output file>\n");
    return 2;
  }
  arma::mat X(12, 2);
  arma::vec y(12);
  for (int i = 0; i < 12; ++i) {
    X(i, 0) = std::fmod(0.13 + 0.37 * i, 1.0);
    X(i, 1) = std::fmod(0.29 + 0.61 * i, 1.0);
    y(i) = std::sin(3 * X(i, 0)) + X(i, 1) * X(i, 1);
  }
  const arma::mat Xn{{0.05, 0.95}, {0.5, 0.5}, {0.77, 0.21}};
  const arma::mat theta{{0.3, 0.4}};
  Kriging::Parameters fixed;
  fixed.theta = theta;
  fixed.is_theta_estim = false;
  Kriging::Parameters fixed_sigma2 = fixed;
  fixed_sigma2.sigma2 = 1.0;
  fixed_sigma2.is_sigma2_estim = false;
  Kriging::Parameters fixed_nugget = fixed_sigma2;
  fixed_nugget.nugget = 0.01;
  fixed_nugget.is_nugget_estim = false;
  const arma::vec noise(12, arma::fill::value(0.01));
  const arma::vec with_noise(3, arma::fill::value(0.02));
  const auto constant = Trend::RegressionModel::Constant;

  auto fitted = [&](Kriging::NoiseModel model, const Kriging::Parameters& p, const std::string& method) {
    Kriging k("gauss", model);
    if (model == Kriging::NoiseModel::Heterogeneous)
      k.fit(y, noise, X, constant, false, "none", "LL", p, method);
    else
      k.fit(y, X, constant, false, "none", "LL", p, method);
    return k;
  };

  Kriging k0 = fitted(Kriging::NoiseModel::None, fixed, "exact");
  put("k0.sigma2", k0.sigma2());
  put("k0.beta", arma::mat(k0.beta()));
  auto p = k0.predict(Xn, true, false, false);
  put("k0.predict.mean", arma::mat(std::get<0>(p)));
  put("k0.predict.stdev", arma::mat(std::get<1>(p)));
  put("k0.logLikelihoodFun", std::get<0>(k0.logLikelihoodFun(theta.t(), false, false)));
  put("k0.simulate", k0.simulate(2, 123, Xn));
  put("k0.simulate.vecchia", k0.simulate(2, 123, Xn, std::string("vecchia(4)")));

  Kriging kn = fitted(Kriging::NoiseModel::Nugget, fixed_nugget, "exact");
  p = kn.predict(Xn, true, false, false);
  put("kn.predict.mean", arma::mat(std::get<0>(p)));
  put("kn.predict.stdev", arma::mat(std::get<1>(p)));
  put("kn.logLikelihoodFun.theta", std::get<0>(kn.logLikelihoodFun(theta.t(), false, false)));
  put("kn.simulate", kn.simulate(2, 123, Xn));  // the default: the noisy response
  put("kn.simulate.latent", kn.simulate(2, 123, Xn, false, false));
  put("kn.simulate.vecchia", kn.simulate(2, 123, Xn, std::string("vecchia(4)")));

  Kriging kh = fitted(Kriging::NoiseModel::Heterogeneous, fixed_sigma2, "exact");
  p = kh.predict(Xn, true, false, false);
  put("kh.predict.mean", arma::mat(std::get<0>(p)));
  put("kh.predict.stdev", arma::mat(std::get<1>(p)));
  put("kh.simulate", kh.simulate(2, 123, Xn));
  put("kh.simulate.noise", kh.simulate(2, 123, Xn, with_noise, false));

  Kriging kv = fitted(Kriging::NoiseModel::None, fixed, "vecchia(4)");
  p = kv.predict(Xn, true, false, false, "vecchia");
  put("kv.predict.mean", arma::mat(std::get<0>(p)));
  put("kv.predict.stdev", arma::mat(std::get<1>(p)));
  put("kv.simulate", kv.simulate(2, 123, Xn, std::string("vecchia")));
  Kriging kny = fitted(Kriging::NoiseModel::Nugget, fixed_nugget, "nystrom(6)");
  p = kny.predict(Xn, true, false, false, "nystrom");
  put("kny.predict.mean", arma::mat(std::get<0>(p)));
  put("kny.predict.stdev", arma::mat(std::get<1>(p)));
  put("kny.simulate", kny.simulate(2, 123, Xn, std::string("nystrom")));
  put("kny.simulate.latent", kny.simulate(2, 123, Xn, false, false, "nystrom"));

  // WarpKriging: default warp parameters, theta fixed (optim "none")
  const std::vector<std::string> warping{"kumaraswamy", "boxcox"};
  auto warp = [&](const std::optional<arma::vec>& wnoise) {
    WarpKriging::Parameters wp;
    wp.theta = arma::vec(theta.t());
    wp.noise = wnoise;
    WarpKriging wk(warping, "gauss");
    wk.fit(y, X, constant, false, "none", "LL", wp);
    return wk;
  };
  WarpKriging wk = warp(std::nullopt);
  auto pw = wk.predict(Xn, true, false, false);
  put("wk.predict.mean", arma::mat(std::get<0>(pw)));
  put("wk.predict.stdev", arma::mat(std::get<1>(pw)));
  put("wk.simulate", wk.simulate(2, 123, Xn));
  put("wk.simulate.noise", wk.simulate(2, 123, Xn, false, with_noise));
  WarpKriging wkh = warp(noise);
  pw = wkh.predict(Xn, true, false, false);
  put("wkh.predict.mean", arma::mat(std::get<0>(pw)));
  put("wkh.predict.stdev", arma::mat(std::get<1>(pw)));
  // an empty noise vector is no noise (#551)
  put("wk.empty_noise.predict.mean", arma::mat(std::get<0>(warp(arma::vec{}).predict(Xn, false, false, false))));

  // MLPKriging: optim "none" keeps the initial network (fixed seed) and theta
  MLPKriging mk(y, X, {3}, 2, "tanh", "gauss", constant, false, "none", "LL");
  auto pm = mk.predict(Xn, true, false, false);
  put("mk.predict.mean", arma::mat(std::get<0>(pm)));
  put("mk.predict.stdev", arma::mat(std::get<1>(pm)));
  put("mk.simulate", mk.simulate(2, 123, Xn));
  put("mk.simulate.noise", mk.simulate(2, 123, Xn, false, with_noise));

  // MLPKriging with explicit theta and network weights (17 weights for d=2, hidden [3], d_out 2)
  arma::vec w(17);
  for (arma::uword k = 1; k <= 17; ++k)
    w(k - 1) = static_cast<double>(static_cast<int>((k * 7) % 11) - 5) / 10;
  MLPKriging::Parameters mkp;
  mkp.theta = arma::vec{0.3, 0.4};
  mkp.mlp_params = w;
  MLPKriging mke({3}, 2, "tanh", "gauss");
  mke.fit(y, X, constant, false, "none", "LL", mkp);
  put("mke.theta", arma::mat(mke.theta()));
  put("mke.mlp_params", arma::mat(mke.mlp_params()));
  auto pe = mke.predict(Xn, true, false, false);
  put("mke.predict.mean", arma::mat(std::get<0>(pe)));
  put("mke.predict.stdev", arma::mat(std::get<1>(pe)));
  put("mke.simulate", mke.simulate(2, 123, Xn));
  MLPKriging::Parameters mkp2;
  mkp2.theta = arma::vec{0.5, 0.6};
  mkp2.mlp_params = arma::vec(-w);
  mke.fit(y, X, constant, false, "none", "LL", mkp2);
  put("mke.fit.theta", arma::mat(mke.theta()));
  put("mke.fit.predict.mean", arma::mat(std::get<0>(mke.predict(Xn, false, false, false))));

  // C++ has no "nothing" value of its own: the omitted noise is the reference
  put("k0.empty_noise.predict.mean", arma::mat(std::get<0>(k0.predict(Xn, false, false, false))));

  std::ofstream f(argv[1]);
  for (const auto& line : out)
    f << line << "\n";
  return f ? 0 : 1;
}
