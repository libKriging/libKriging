#ifndef LIBKRIGING_TESTS_ITERATIVETESTACCESS_HPP
#define LIBKRIGING_TESTS_ITERATIVETESTACCESS_HPP

#include "libKriging/Kriging.hpp"

#include <tuple>

// Settings of method "iterative" that the method string does not give (friend of Kriging)
struct IterativeTestAccess {
  // rank < 0: automatic
  static Kriging::IterativeSpec spec(arma::uword nprobe,
                                     int rank = -1,
                                     arma::uword lanczos_steps = Kriging::IterativeSpec{}.lanczos_steps,
                                     arma::uword cg_max_iter_mult = 2,
                                     double cg_tol = 1e-4,
                                     double probes_cg_tol = 0.0) {
    Kriging::IterativeSpec s;
    s.nprobe = nprobe;
    s.auto_rank = rank < 0;
    s.precond_rank = rank < 0 ? 0 : static_cast<arma::uword>(rank);
    s.lanczos_steps = lanczos_steps;
    s.cg_max_iter_mult = cg_max_iter_mult;
    s.cg_tol = cg_tol;
    s.probes_cg_tol = probes_cg_tol;
    return s;
  }

  // beta / sigma2 of an iterative fit, with these settings
  static void set(Kriging& k, const Kriging::IterativeSpec& spec) {
    k.set_iterative_spec(spec);
    k.commit_iterative();
  }

  static std::tuple<arma::vec, arma::vec> predict(const Kriging& k,
                                                  const arma::mat& X_n,
                                                  bool return_stdev,
                                                  const Kriging::IterativeSpec& spec) {
    return k.predictIterative(X_n, return_stdev, spec);
  }
};

#endif  // LIBKRIGING_TESTS_ITERATIVETESTACCESS_HPP
