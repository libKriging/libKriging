#ifndef LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_RANDOM_HPP
#define LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_RANDOM_HPP

#include <random>

#include "libKriging/utils/lk_armadillo.hpp"

#include "libKriging/libKriging_exports.h"

// The engine and its seed are per thread: concurrent calls from user threads
// (a multistart fit draws its starts, simulate() reseeds then draws) do not
// race on them and give the results of the same calls run one after the
// other. reset_seed() applies to the calls of the thread that made it; a new
// thread starts from seed 123.
//
// `seed` is the seed of the fits (multistart starting points, init()):
// only reset_seed() changes it. simulate(seed) / update_simulate() draw from
// their own seed with seed_engine(), which reseeds the engine and leaves
// `seed` unchanged: a fit gives the same result whatever the simulations
// run before it in the thread (#471).
class Random {
 public:
  static thread_local std::mt19937 engine;  // Mersenne twister random number engine

  static thread_local unsigned int seed;

 public:
  LIBKRIGING_EXPORT static void reset_seed(unsigned int seed);

  // Reseeds the engine only (draws of simulate / update_simulate), not the seed of the fits.
  static void seed_engine(unsigned int engine_seed);

  static void init();

  LIBKRIGING_EXPORT static std::function<double()> randu;

  LIBKRIGING_EXPORT static std::function<arma::vec(const int)> randu_vec;

  LIBKRIGING_EXPORT static std::function<arma::mat(const int, const int)> randu_mat;

  LIBKRIGING_EXPORT static std::function<arma::mat(const int, const int)> randn_mat;
};

#endif  // LIBKRIGING_SRC_LIB_INCLUDE_LIBKRIGING_RANDOM_HPP
