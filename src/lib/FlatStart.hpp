#ifndef LIBKRIGING_SRC_LIB_FLATSTART_HPP
#define LIBKRIGING_SRC_LIB_FLATSTART_HPP

// Private (not installed) helper shared by Kriging.cpp and MultiOutputKriging.cpp.

#include "libKriging/utils/lk_armadillo.hpp"

#include <algorithm>
#include <functional>

namespace libKriging {
namespace detail {

// Flat starting points of the multistart (#517). With the product kernels, a
// start with a short range in a few dimensions has every off-diagonal
// correlation ~ 0: R ~ I, the objective is flat (the same value for any
// theta), its gradient ~ 0, and the optimizer stops where it started. This
// is the rule, not the exception, for log-uniform random starts in d >= 30.

// Mean, over (at most 200 evenly spaced) points, of the correlation with
// their nearest other point: max_j C(x_i - x_j; theta), coinciding points
// excluded. Deterministic (no draw from the random engine).
inline double mean_nearest_correlation(const arma::mat& X,
                                       const arma::vec& theta,
                                       const std::function<double(const arma::vec&, const arma::vec&)>& cov) {
  const arma::uword n = X.n_rows;
  if (n < 2)
    return 1.0;
  const arma::uword m = std::min<arma::uword>(n, 200);
  double sum = 0.0;
  arma::vec dx(X.n_cols);
  for (arma::uword a = 0; a < m; ++a) {
    const arma::uword i = (a * n) / m;
    double best = 0.0;
    for (arma::uword j = 0; j < n; ++j) {
      if (j == i)
        continue;
      for (arma::uword k = 0; k < X.n_cols; ++k)
        dx.at(k) = X.at(i, k) - X.at(j, k);
      if (dx.is_zero(0.0))
        continue;
      best = std::max(best, cov(dx, theta));
    }
    sum += best;
  }
  return sum / static_cast<double>(m);
}

// A start whose mean nearest-neighbour correlation is below `threshold` is
// moved along log(theta) towards `theta_upper` (theta(t) = theta^(1-t)
// theta_upper^t; the correlations increase with t), to the smallest t whose
// correlation reaches the threshold (bisection; t = 1 if none does). Returns
// true if the start was moved.
inline bool lift_flat_start(arma::vec& theta,
                            const arma::vec& theta_upper,
                            const arma::mat& X,
                            const std::function<double(const arma::vec&, const arma::vec&)>& cov,
                            double threshold) {
  if (threshold <= 0.0 || mean_nearest_correlation(X, theta, cov) >= threshold)
    return false;
  const arma::vec log0 = arma::log(theta);
  const arma::vec log1 = arma::log(arma::max(theta, theta_upper));
  auto at = [&](double t) -> arma::vec { return arma::exp((1.0 - t) * log0 + t * log1); };
  double lo = 0.0, hi = 1.0;
  if (mean_nearest_correlation(X, at(hi), cov) >= threshold) {
    for (int it = 0; it < 16; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (mean_nearest_correlation(X, at(mid), cov) >= threshold)
        hi = mid;
      else
        lo = mid;
    }
  }
  theta = at(hi);
  return true;
}

}  // namespace detail
}  // namespace libKriging

#endif  // LIBKRIGING_SRC_LIB_FLATSTART_HPP
