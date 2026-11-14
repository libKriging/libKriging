// clang-format off
// MUST BE at the beginning before any other <cmath> include (e.g. in armadillo's headers)
#define _USE_MATH_DEFINES // required for Visual Studio
#include <cmath>
// clang-format on

#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

#include "libKriging/Covariance.hpp"
#include "libKriging/LinearAlgebra.hpp"

#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

// Helper function to create a positive definite matrix
arma::mat make_pd_matrix(arma::uword n, unsigned int seed) {
  arma::arma_rng::set_seed(seed);
  arma::mat A = arma::randn<arma::mat>(n, n);
  arma::mat PD = A * A.t() + n * arma::eye<arma::mat>(n, n);
  return PD;
}

// Test safe_chol_lower with threading
TEST_CASE("LinearAlgebra::safe_chol_lower - single thread", "[LinearAlgebra]") {
  arma::mat M = make_pd_matrix(10, 42);
  arma::mat L = LinearAlgebra::safe_chol_lower(M);
  
  REQUIRE(L.n_rows == 10);
  REQUIRE(L.n_cols == 10);
  
  // Check that L*L' = M
  arma::mat reconstructed = L * L.t();
  REQUIRE(arma::approx_equal(reconstructed, M, "absdiff", 1e-10));
}

TEST_CASE("LinearAlgebra::safe_chol_lower - concurrent access", "[LinearAlgebra][threading]") {
  const int n_threads = 20;
  const int n_size = 50;
  
  std::vector<std::thread> threads;
  std::vector<int> results(n_threads, 0);
  std::vector<arma::mat> inputs(n_threads);
  
  // Create different matrices for each thread
  for (int i = 0; i < n_threads; i++) {
    inputs[i] = make_pd_matrix(n_size, 100 + i);
  }
  
  // Launch threads
  for (int i = 0; i < n_threads; i++) {
    threads.emplace_back([i, &inputs, &results]() {
      try {
        arma::mat L = LinearAlgebra::safe_chol_lower(inputs[i]);
        arma::mat reconstructed = L * L.t();
        results[i] = arma::approx_equal(reconstructed, inputs[i], "absdiff", 1e-8);
      } catch (...) {
        results[i] = 0;
      }
    });
  }
  
  // Wait for all threads
  for (auto& t : threads) {
    t.join();
  }
  
  // Check all succeeded
  for (int i = 0; i < n_threads; i++) {
    REQUIRE(results[i]);
  }
}

TEST_CASE("LinearAlgebra::safe_chol_lower - varying sizes", "[LinearAlgebra][threading]") {
  const int n_threads = 20;
  std::vector<int> sizes = {5, 10, 20, 30, 50, 100};
  
  for (auto size : sizes) {
    std::vector<std::thread> threads;
    std::vector<int> results(n_threads, 0);
    std::vector<arma::mat> inputs(n_threads);
    
    for (int i = 0; i < n_threads; i++) {
      inputs[i] = make_pd_matrix(size, 200 + i * n_threads + size);
    }
    
    for (int i = 0; i < n_threads; i++) {
      threads.emplace_back([i, &inputs, &results]() {
        try {
          arma::mat L = LinearAlgebra::safe_chol_lower(inputs[i]);
          arma::mat reconstructed = L * L.t();
          results[i] = arma::approx_equal(reconstructed, inputs[i], "absdiff", 1e-8);
        } catch (...) {
          results[i] = 0;
        }
      });
    }
    
    for (auto& t : threads) {
      t.join();
    }
    
    for (int i = 0; i < n_threads; i++) {
      REQUIRE(results[i]);
    }
  }
}

TEST_CASE("LinearAlgebra::solve - concurrent access", "[LinearAlgebra][threading]") {
  const int n_threads = 20;
  const int n_size = 50;
  
  std::vector<std::thread> threads;
  std::vector<int> results(n_threads, 0);
  std::vector<arma::mat> A_matrices(n_threads);
  std::vector<arma::mat> B_matrices(n_threads);
  
  for (int i = 0; i < n_threads; i++) {
    A_matrices[i] = make_pd_matrix(n_size, 300 + i);
    arma::arma_rng::set_seed(400 + i);
    B_matrices[i] = arma::randn<arma::mat>(n_size, 5);
  }
  
  for (int i = 0; i < n_threads; i++) {
    threads.emplace_back([i, &A_matrices, &B_matrices, &results]() {
      try {
        arma::mat X = LinearAlgebra::solve(A_matrices[i], B_matrices[i]);
        arma::mat reconstructed = A_matrices[i] * X;
        results[i] = arma::approx_equal(reconstructed, B_matrices[i], "absdiff", 1e-8);
      } catch (...) {
        results[i] = 0;
      }
    });
  }
  
  for (auto& t : threads) {
    t.join();
  }
  
  for (int i = 0; i < n_threads; i++) {
    REQUIRE(results[i]);
  }
}

TEST_CASE("LinearAlgebra::rsolve - concurrent access", "[LinearAlgebra][threading]") {
  const int n_threads = 20;
  const int n_size = 50;
  
  std::vector<std::thread> threads;
  std::vector<int> results(n_threads, 0);
  std::vector<arma::mat> A_matrices(n_threads);
  std::vector<arma::mat> B_matrices(n_threads);
  
  for (int i = 0; i < n_threads; i++) {
    A_matrices[i] = make_pd_matrix(n_size, 500 + i);
    arma::arma_rng::set_seed(600 + i);
    B_matrices[i] = arma::randn<arma::mat>(5, n_size);
  }
  
  for (int i = 0; i < n_threads; i++) {
    threads.emplace_back([i, &A_matrices, &B_matrices, &results]() {
      try {
        arma::mat X = LinearAlgebra::rsolve(A_matrices[i], B_matrices[i]);
        arma::mat reconstructed = X * A_matrices[i];
        results[i] = arma::approx_equal(reconstructed, B_matrices[i], "absdiff", 1e-8);
      } catch (...) {
        results[i] = 0;
      }
    });
  }
  
  for (auto& t : threads) {
    t.join();
  }
  
  for (int i = 0; i < n_threads; i++) {
    REQUIRE(results[i]);
  }
}

TEST_CASE("LinearAlgebra::crossprod - concurrent access", "[LinearAlgebra][threading]") {
  const int n_threads = 20;
  const int n_rows = 100;
  const int n_cols = 50;
  
  std::vector<std::thread> threads;
  std::vector<int> results(n_threads, 0);
  std::vector<arma::mat> matrices(n_threads);
  
  for (int i = 0; i < n_threads; i++) {
    arma::arma_rng::set_seed(700 + i);
    matrices[i] = arma::randn<arma::mat>(n_rows, n_cols);
  }
  
  for (int i = 0; i < n_threads; i++) {
    threads.emplace_back([i, &matrices, &results]() {
      try {
        arma::mat result = LinearAlgebra::crossprod(matrices[i]);
        arma::mat expected = matrices[i].t() * matrices[i];
        results[i] = arma::approx_equal(result, expected, "absdiff", 1e-10);
      } catch (...) {
        results[i] = 0;
      }
    });
  }
  
  for (auto& t : threads) {
    t.join();
  }
  
  for (int i = 0; i < n_threads; i++) {
    REQUIRE(results[i]);
  }
}

TEST_CASE("LinearAlgebra::tcrossprod - concurrent access", "[LinearAlgebra][threading]") {
  const int n_threads = 20;
  const int n_rows = 50;
  const int n_cols = 100;
  
  std::vector<std::thread> threads;
  std::vector<int> results(n_threads, 0);
  std::vector<arma::mat> matrices(n_threads);
  
  for (int i = 0; i < n_threads; i++) {
    arma::arma_rng::set_seed(800 + i);
    matrices[i] = arma::randn<arma::mat>(n_rows, n_cols);
  }
  
  for (int i = 0; i < n_threads; i++) {
    threads.emplace_back([i, &matrices, &results]() {
      try {
        arma::mat result = LinearAlgebra::tcrossprod(matrices[i]);
        arma::mat expected = matrices[i] * matrices[i].t();
        results[i] = arma::approx_equal(result, expected, "absdiff", 1e-10);
      } catch (...) {
        results[i] = 0;
      }
    });
  }
  
  for (auto& t : threads) {
    t.join();
  }
  
  for (int i = 0; i < n_threads; i++) {
    REQUIRE(results[i]);
  }
}

TEST_CASE("LinearAlgebra::diagABA - concurrent access", "[LinearAlgebra][threading]") {
  const int n_threads = 20;
  const int n_size = 50;
  
  std::vector<std::thread> threads;
  std::vector<int> results(n_threads, 0);
  std::vector<arma::mat> A_matrices(n_threads);
  std::vector<arma::mat> B_matrices(n_threads);
  
  for (int i = 0; i < n_threads; i++) {
    arma::arma_rng::set_seed(900 + i);
    A_matrices[i] = arma::randn<arma::mat>(n_size, n_size);
    B_matrices[i] = make_pd_matrix(n_size, 1000 + i);
  }
  
  for (int i = 0; i < n_threads; i++) {
    threads.emplace_back([i, &A_matrices, &B_matrices, &results]() {
      try {
        arma::colvec result = LinearAlgebra::diagABA(A_matrices[i], B_matrices[i]);
        arma::mat ABA = A_matrices[i] * B_matrices[i] * A_matrices[i].t();
        arma::colvec expected = ABA.diag();
        results[i] = arma::approx_equal(result, expected, "absdiff", 1e-10);
      } catch (...) {
        results[i] = 0;
      }
    });
  }
  
  for (auto& t : threads) {
    t.join();
  }
  
  for (int i = 0; i < n_threads; i++) {
    REQUIRE(results[i]);
  }
}

TEST_CASE("LinearAlgebra::chol_block - concurrent access", "[LinearAlgebra][threading]") {
  const int n_threads = 20;
  const int n_old = 30;
  const int n_new = 20;
  const int n_total = n_old + n_new;
  
  std::vector<std::thread> threads;
  std::vector<int> results(n_threads, 0);
  std::vector<arma::mat> C_matrices(n_threads);
  std::vector<arma::mat> Loo_matrices(n_threads);
  
  for (int i = 0; i < n_threads; i++) {
    C_matrices[i] = make_pd_matrix(n_total, 1100 + i);
    arma::mat C_old = C_matrices[i].submat(0, 0, n_old - 1, n_old - 1);
    Loo_matrices[i] = arma::chol(C_old, "lower");
  }
  
  for (int i = 0; i < n_threads; i++) {
    threads.emplace_back([i, n_old, &C_matrices, &Loo_matrices, &results]() {
      try {
        arma::mat L = LinearAlgebra::chol_block(C_matrices[i], Loo_matrices[i]);
        arma::mat reconstructed = L * L.t();
        results[i] = arma::approx_equal(reconstructed, C_matrices[i], "absdiff", 1e-8);
      } catch (...) {
        results[i] = 0;
      }
    });
  }
  
  for (auto& t : threads) {
    t.join();
  }
  
  for (int i = 0; i < n_threads; i++) {
    REQUIRE(results[i]);
  }
}

TEST_CASE("LinearAlgebra - stress test with mixed operations", "[LinearAlgebra][threading][stress]") {
  const int n_threads = 40;
  const int n_iterations = 10;

  // Pre-generate all random inputs before launching threads.
  // arma::arma_rng::set_seed and arma::randn are NOT thread-safe.
  struct ThreadInputs {
    std::vector<arma::mat> M_list;
    std::vector<arma::mat> B_list;
    std::vector<arma::mat> A_list;
  };
  std::vector<ThreadInputs> inputs(n_threads);
  for (int i = 0; i < n_threads; i++) {
    inputs[i].M_list.resize(n_iterations);
    inputs[i].B_list.resize(n_iterations);
    inputs[i].A_list.resize(n_iterations);
    for (int iter = 0; iter < n_iterations; iter++) {
      int size = 20 + (i * n_iterations + iter) % 30;
      inputs[i].M_list[iter] = make_pd_matrix(size, 1200 + i * n_iterations + iter);
      arma::arma_rng::set_seed(1300 + i * n_iterations + iter);
      inputs[i].B_list[iter] = arma::randn<arma::mat>(size, 5);
      arma::arma_rng::set_seed(1400 + i * n_iterations + iter);
      inputs[i].A_list[iter] = arma::randn<arma::mat>(size * 2, size);
    }
  }

  std::vector<std::thread> threads;
  std::vector<int> results(n_threads, 0);

  for (int i = 0; i < n_threads; i++) {
    threads.emplace_back([i, n_iterations, &inputs, &results]() {
      try {
        bool all_ok = true;
        for (int iter = 0; iter < n_iterations; iter++) {
          const arma::mat& M = inputs[i].M_list[iter];
          const arma::mat& B = inputs[i].B_list[iter];
          const arma::mat& A = inputs[i].A_list[iter];

          arma::mat L = LinearAlgebra::safe_chol_lower(M);
          arma::mat reconstructed = L * L.t();
          if (!arma::approx_equal(reconstructed, M, "absdiff", 1e-8)) {
            all_ok = false;
            break;
          }

          arma::mat X = LinearAlgebra::solve(M, B);
          arma::mat check = M * X;
          if (!arma::approx_equal(check, B, "absdiff", 1e-8)) {
            all_ok = false;
            break;
          }

          arma::mat cp = LinearAlgebra::crossprod(A);
          arma::mat expected_cp = A.t() * A;
          if (!arma::approx_equal(cp, expected_cp, "absdiff", 1e-10)) {
            all_ok = false;
            break;
          }
        }
        results[i] = all_ok;
      } catch (...) {
        results[i] = 0;
      }
    });
  }

  for (auto& t : threads) {
    t.join();
  }

  for (int i = 0; i < n_threads; i++) {
    REQUIRE(results[i]);
  }
}

TEST_CASE("LinearAlgebra - rapid fire varying sizes", "[LinearAlgebra][threading][stress]") {
  const int n_threads = 50;
  std::vector<int> sizes = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};

  // Pre-generate all random inputs before launching threads.
  // arma::arma_rng::set_seed and arma::randn are NOT thread-safe.
  struct ThreadInput {
    arma::mat M;
    arma::mat A;
    arma::mat B;
  };
  std::vector<ThreadInput> inputs(n_threads);
  for (int i = 0; i < n_threads; i++) {
    int size = sizes[i % sizes.size()];
    inputs[i].M = make_pd_matrix(size, 1500 + i);
    arma::arma_rng::set_seed(1600 + i);
    inputs[i].A = arma::randn<arma::mat>(size * 2, size);
    inputs[i].B = arma::randn<arma::mat>(size, 3);
  }

  std::vector<std::thread> threads;
  std::vector<int> results(n_threads, 0);

  for (int i = 0; i < n_threads; i++) {
    threads.emplace_back([i, &inputs, &results]() {
      try {
        const arma::mat& M = inputs[i].M;
        const arma::mat& A = inputs[i].A;
        const arma::mat& B = inputs[i].B;

        arma::mat L = LinearAlgebra::safe_chol_lower(M);
        arma::mat cp = LinearAlgebra::crossprod(A);
        arma::mat tcp = LinearAlgebra::tcrossprod(A.t());
        arma::mat X = LinearAlgebra::solve(M, B);

        arma::mat reconstructed = L * L.t();
        arma::mat check_solve = M * X;
        arma::mat expected_cp = A.t() * A;
        arma::mat expected_tcp = A.t() * A;

        results[i] = arma::approx_equal(reconstructed, M, "absdiff", 1e-8) &&
                     arma::approx_equal(check_solve, B, "absdiff", 1e-8) &&
                     arma::approx_equal(cp, expected_cp, "absdiff", 1e-10) &&
                     arma::approx_equal(tcp, expected_tcp, "absdiff", 1e-10);
      } catch (...) {
        results[i] = 0;
      }
    });
  }

  for (auto& t : threads) {
    t.join();
  }

  for (int i = 0; i < n_threads; i++) {
    REQUIRE(results[i]);
  }
}

TEST_CASE("LinearAlgebra::safe_chol_lower - nearly singular matrix", "[LinearAlgebra][chol][edge]") {
  // Create a matrix that is nearly singular (very small eigenvalue)
  arma::mat M = make_pd_matrix(10, 42);
  
  // Make it nearly singular by reducing one eigenvalue
  arma::vec eigval;
  arma::mat eigvec;
  arma::eig_sym(eigval, eigvec, M);
  
  // Set the smallest eigenvalue to a very small value
  eigval(0) = 1e-12;
  
  // Reconstruct the matrix
  M = eigvec * arma::diagmat(eigval) * eigvec.t();
  
  // This should trigger the numerical nugget addition
  arma::mat L = LinearAlgebra::safe_chol_lower(M);
  
  REQUIRE(L.n_rows == 10);
  REQUIRE(L.n_cols == 10);
  
  // The Cholesky decomposition should succeed (with added nugget)
  arma::mat reconstructed = L * L.t();
  // Due to nugget addition, this won't be exact but should be close
  REQUIRE(arma::approx_equal(reconstructed.diag(), M.diag(), "reldiff", 1e-6));
}

TEST_CASE("LinearAlgebra::safe_chol_lower - matrix with small negative eigenvalue", "[LinearAlgebra][chol][edge]") {
  // Create a matrix that should be PD but has a tiny negative eigenvalue due to numerical errors
  arma::mat M = make_pd_matrix(8, 123);
  
  arma::vec eigval;
  arma::mat eigvec;
  arma::eig_sym(eigval, eigvec, M);
  
  // Make one eigenvalue slightly negative (simulating numerical error)
  eigval(0) = -1e-14;
  
  // Reconstruct
  M = eigvec * arma::diagmat(eigval) * eigvec.t();
  
  // Should handle this gracefully with numerical nugget
  REQUIRE_NOTHROW([&]() {
    arma::mat L = LinearAlgebra::safe_chol_lower(M);
    REQUIRE(L.n_rows == 8);
  }());
}

TEST_CASE("LinearAlgebra::safe_chol_lower - ill-conditioned matrix", "[LinearAlgebra][chol][edge]") {
  // Create an ill-conditioned matrix (large condition number)
  arma::mat M = make_pd_matrix(10, 456);
  
  arma::vec eigval;
  arma::mat eigvec;
  arma::eig_sym(eigval, eigvec, M);
  
  // Create large condition number: max/min eigenvalue ratio ~ 1e15
  eigval = arma::linspace<arma::vec>(1e-14, 1.0, 10);
  
  // Reconstruct
  M = eigvec * arma::diagmat(eigval) * eigvec.t();
  
  // Should handle with numerical nugget
  arma::mat L = LinearAlgebra::safe_chol_lower(M);
  
  REQUIRE(L.n_rows == 10);
  REQUIRE(L.n_cols == 10);
}

TEST_CASE("LinearAlgebra::safe_chol_lower - rank deficient approximation", "[LinearAlgebra][chol][edge]") {
  // Create a nearly rank-deficient matrix
  arma::mat A = arma::randn<arma::mat>(10, 3);
  arma::mat M = A * A.t();  // Rank 3 matrix
  
  // Add small diagonal to make it "almost" full rank
  M.diag() += 1e-13;
  
  // This should require multiple nugget additions
  arma::mat L = LinearAlgebra::safe_chol_lower(M);
  
  REQUIRE(L.n_rows == 10);
  REQUIRE(L.n_cols == 10);
}

TEST_CASE("LinearAlgebra::safe_chol_lower - correlation-like matrix near singular", "[LinearAlgebra][chol][edge]") {
  // Create a correlation-like matrix that's nearly singular (almost collinear data)
  const int n = 5;
  arma::mat M = arma::mat(n, n, arma::fill::ones);
  
  // Set diagonal to 1 (correlation matrix)
  M.diag().ones();
  
  // Make off-diagonal elements very close to 1 (almost collinear)
  M.fill(1.0-1e-20);
  M.diag().ones();

  // Enable warnings for nugget addition
  bool prev_warn_chol = LinearAlgebra::warn_chol;
  LinearAlgebra::warn_chol = true;
  // print rcond
  double rcond = LinearAlgebra::rcond_chol(M);
  arma::cout << "[INFO] rcond: " << rcond << arma::endl;

  // This should require nugget addition
  LinearAlgebra::chol_rcond_check = true;
  arma::mat L = LinearAlgebra::safe_chol_lower(M);

  // reset warnings for nugget addition
  LinearAlgebra::warn_chol = prev_warn_chol;

  REQUIRE(L.n_rows == n);
  REQUIRE(L.n_cols == n);
}

TEST_CASE("LinearAlgebra::safe_chol_lower - near-singular concurrent", "[LinearAlgebra][chol][edge][threading]") {
  const int n_threads = 10;
  const int n_size = 15;
  
  std::vector<std::thread> threads;
  std::vector<int> results(n_threads, 0);
  std::vector<arma::mat> inputs(n_threads);
  
  // Create different near-singular matrices for each thread
  for (int i = 0; i < n_threads; i++) {
    arma::mat M = make_pd_matrix(n_size, 2000 + i);
    
    // Make it near-singular
    arma::vec eigval;
    arma::mat eigvec;
    arma::eig_sym(eigval, eigvec, M);
    
    // Set smallest eigenvalues to very small values
    eigval(0) = 1e-13;
    eigval(1) = 1e-12;
    
    inputs[i] = eigvec * arma::diagmat(eigval) * eigvec.t();
  }
  
  // Launch threads
  for (int i = 0; i < n_threads; i++) {
    threads.emplace_back([i, &inputs, &results]() {
      try {
        arma::mat L = LinearAlgebra::safe_chol_lower(inputs[i]);
        results[i] = (L.n_rows == inputs[i].n_rows);
      } catch (...) {
        results[i] = 0;
      }
    });
  }
  
  // Wait for all threads
  for (auto& t : threads) {
    t.join();
  }
  
  // Check all succeeded
  for (int i = 0; i < n_threads; i++) {
    REQUIRE(results[i]);
  }
}

TEST_CASE("LinearAlgebra::safe_chol_lower - extremely small eigenvalues", "[LinearAlgebra][chol][edge]") {
  // Test with eigenvalues spanning many orders of magnitude
  const int n = 10;
  arma::arma_rng::set_seed(789);
  arma::mat eigvec = arma::orth(arma::randn<arma::mat>(n, n));
  
  // Eigenvalues from 1e-16 to 1
  arma::vec eigval = arma::vec(n);
  for (int i = 0; i < n; i++) {
    eigval(i) = std::pow(10.0, -16.0 + i * 1.6);  // 1e-16 to 1
  }
  
  arma::mat M = eigvec * arma::diagmat(eigval) * eigvec.t();
  
  // Should handle with multiple nugget additions
  arma::mat L;
  REQUIRE_NOTHROW([&]() {
    L = LinearAlgebra::safe_chol_lower(M);
  }());
  
  REQUIRE(L.n_rows == n);
}

TEST_CASE("LinearAlgebra::safe_chol_lower - asymmetric numerical errors", "[LinearAlgebra][chol][edge]") {
  // Create a matrix that should be symmetric but has small asymmetric errors
  arma::mat M = make_pd_matrix(8, 999);
  
  // Add small asymmetric perturbation
  arma::arma_rng::set_seed(1111);
  arma::mat noise = arma::randn<arma::mat>(8, 8) * 1e-14;
  M += noise;
  
  // Symmetrize it (as would happen in practice)
  M = (M + M.t()) / 2.0;
  
  // Should still work
  arma::mat L = LinearAlgebra::safe_chol_lower(M);

  REQUIRE(L.n_rows == 8);
  REQUIRE(L.n_cols == 8);
}

// -----------------------------------------------------------------------------
// LinearAlgebra::nystromFactor
// -----------------------------------------------------------------------------

namespace {
// Builds R (n x n) and a matern5_2 covariance functor for a random 2D design,
// reused across the nystromFactor tests below. nystromFactor itself only ever
// sees X (n x d, rows = observations) -- no O(n^2) pairwise-difference cube is
// built anywhere in this fixture or in nystromFactor; R is built here only as
// an independent oracle to check the approximation against.
struct NystromFixture {
  arma::mat X;
  arma::vec theta{0.3, 0.3};
  Covariance::CovFunctions cov = Covariance::resolve("matern5_2");
  arma::mat R;

  explicit NystromFixture(arma::uword n, unsigned seed = 42) {
    arma::arma_rng::set_seed(seed);
    X = arma::mat(n, 2, arma::fill::randu);
    arma::mat dX = LinearAlgebra::compute_dX(X);
    R = arma::mat(n, n, arma::fill::none);
    LinearAlgebra::covMat_sym_dX(&R, dX, theta, cov.Cov, 1.0, arma::vec());
  }

  arma::mat reconstruct(const arma::mat& U, const arma::vec& diag_resid) const {
    arma::mat Rhat = U * U.t();
    Rhat.diag() += diag_resid;
    return Rhat;
  }
};
}  // namespace

TEST_CASE("LinearAlgebra::nystromFactor - shape and non-negative residual", "[LinearAlgebra][nystrom]") {
  NystromFixture fx(25);
  arma::vec diag_resid;
  arma::uvec landmarks;
  arma::mat U
      = LinearAlgebra::nystromFactor(&diag_resid, fx.X, fx.theta, fx.cov.Cov, 1.0, arma::vec(), 8, 1e-12, &landmarks);

  REQUIRE(U.n_rows == 25);
  REQUIRE(U.n_cols == 8);
  REQUIRE(diag_resid.n_elem == 25);
  REQUIRE(diag_resid.min() >= 0.0);
  REQUIRE(landmarks.n_elem == 8);
  // pivots are distinct row indices into X
  arma::uvec unique_landmarks = arma::unique(landmarks);
  REQUIRE(unique_landmarks.n_elem == 8);
}

TEST_CASE("LinearAlgebra::nystromFactor - reconstruction error decreases with k", "[LinearAlgebra][nystrom]") {
  NystromFixture fx(30);

  double prev_err = arma::datum::inf;
  for (arma::uword k : {2u, 5u, 10u, 20u}) {
    arma::vec diag_resid;
    arma::mat U = LinearAlgebra::nystromFactor(&diag_resid, fx.X, fx.theta, fx.cov.Cov, 1.0, arma::vec(), k);
    arma::mat Rhat = fx.reconstruct(U, diag_resid);
    double err = arma::norm(Rhat - fx.R, "fro");
    INFO("k=" << k << " frobenius err=" << err << " (prev=" << prev_err << ")");
    CHECK(err <= prev_err + 1e-8);
    prev_err = err;
  }
}

TEST_CASE("LinearAlgebra::nystromFactor - exact reconstruction at full rank", "[LinearAlgebra][nystrom]") {
  const arma::uword n = 20;
  NystromFixture fx(n);

  arma::vec diag_resid;
  arma::mat U = LinearAlgebra::nystromFactor(&diag_resid, fx.X, fx.theta, fx.cov.Cov, 1.0, arma::vec(), n);
  arma::mat Rhat = fx.reconstruct(U, diag_resid);

  REQUIRE(arma::approx_equal(Rhat, fx.R, "absdiff", 1e-8));
  REQUIRE(diag_resid.max() < 1e-8);  // full rank captures the whole diagonal
}

TEST_CASE("LinearAlgebra::nystromFactor - k clamped to n when k > n", "[LinearAlgebra][nystrom]") {
  const arma::uword n = 10;
  NystromFixture fx(n);

  arma::vec diag_resid;
  arma::mat U = LinearAlgebra::nystromFactor(&diag_resid, fx.X, fx.theta, fx.cov.Cov, 1.0, arma::vec(), 1000);
  REQUIRE(U.n_cols <= n);
}

// -----------------------------------------------------------------------------
// LinearAlgebra::woodbury_solve / woodbury_logdet
// -----------------------------------------------------------------------------

TEST_CASE("LinearAlgebra::woodbury_solve matches dense solve on D + U*U.t()", "[LinearAlgebra][nystrom][woodbury]") {
  const arma::uword n = 40;
  const arma::uword k = 6;
  arma::arma_rng::set_seed(11);
  arma::mat U = arma::randn<arma::mat>(n, k);
  arma::vec D = arma::randu<arma::vec>(n) + 0.5;  // strictly positive
  arma::mat R = U * U.t();
  R.diag() += D;

  arma::mat B = arma::randn<arma::mat>(n, 3);

  arma::mat X_dense = arma::solve(R, B);
  arma::mat X_wood = LinearAlgebra::woodbury_solve(U, D, B);

  REQUIRE(arma::approx_equal(X_wood, X_dense, "reldiff", 1e-8));
  // sanity: also check the linear system is actually satisfied
  REQUIRE(arma::approx_equal(R * X_wood, B, "absdiff", 1e-6));
}

TEST_CASE("LinearAlgebra::woodbury_logdet matches dense log_det on D + U*U.t()", "[LinearAlgebra][nystrom][woodbury]") {
  const arma::uword n = 35;
  const arma::uword k = 5;
  arma::arma_rng::set_seed(22);
  arma::mat U = arma::randn<arma::mat>(n, k);
  arma::vec D = arma::randu<arma::vec>(n) + 0.5;
  arma::mat R = U * U.t();
  R.diag() += D;

  double val_dense, sign_dense;
  arma::log_det(val_dense, sign_dense, R);
  REQUIRE(sign_dense > 0);

  double val_wood = LinearAlgebra::woodbury_logdet(U, D);

  INFO("dense=" << val_dense << " woodbury=" << val_wood);
  REQUIRE(std::abs(val_wood - val_dense) < 1e-6 * std::max(1.0, std::abs(val_dense)));
}

TEST_CASE("LinearAlgebra::woodbury_solve/logdet compose end-to-end with nystromFactor",
          "[LinearAlgebra][nystrom][woodbury]") {
  // Full pipeline: build R via a real covariance kernel, get a Nystrom
  // low-rank + diagonal approximation, add a jitter floor to the residual
  // diagonal (as a real caller must, since diag_resid can hit exactly 0 at
  // captured pivots), then check Woodbury solve/logdet against the DENSE
  // solve/logdet of the *reconstructed* approximate matrix Rhat = U*U.t() +
  // diag(D) -- not the original R (Woodbury is exact for Rhat by construction,
  // it does not by itself bound the Nystrom approximation error).
  const arma::uword n = 30;
  NystromFixture fx(n);

  arma::vec diag_resid;
  arma::mat U = LinearAlgebra::nystromFactor(&diag_resid, fx.X, fx.theta, fx.cov.Cov, 1.0, arma::vec(), 12);
  arma::vec D = diag_resid + 1e-8;  // jitter floor so D > 0 strictly

  arma::mat Rhat = U * U.t();
  Rhat.diag() += D;

  arma::mat B = arma::randn<arma::mat>(n, 2);
  arma::mat X_dense = arma::solve(Rhat, B);
  arma::mat X_wood = LinearAlgebra::woodbury_solve(U, D, B);
  REQUIRE(arma::approx_equal(X_wood, X_dense, "reldiff", 1e-6));

  double val_dense, sign_dense;
  arma::log_det(val_dense, sign_dense, Rhat);
  double val_wood = LinearAlgebra::woodbury_logdet(U, D);
  REQUIRE(std::abs(val_wood - val_dense) < 1e-6 * std::max(1.0, std::abs(val_dense)));
}

TEST_CASE("LinearAlgebra::check passes, reports the backend and keeps the RNG state", "[LinearAlgebra][check]") {
  arma::arma_rng::set_seed(123);
  const double expected = arma::randu();
  arma::arma_rng::set_seed(123);

  const LinearAlgebra::CheckResult c = LinearAlgebra::check(3);
  std::cout << c.report;  // backend identification and results in the CI logs of each platform
  INFO(c.report);
  CHECK(c.ok);
  CHECK(!c.backend.empty());
  CHECK(c.report.find("backend: ") == 0);
  CHECK(c.report.find("single thread:") != std::string::npos);
  CHECK(c.report.find("3 concurrent threads") != std::string::npos);
  CHECK(c.report.find("safe_chol_lower (dpotrf)") != std::string::npos);
  CHECK(c.report.find("eig_sym (dsyevd)") != std::string::npos);

  // the checks use their own generator
  CHECK(arma::randu() == expected);
}

// #507: the triangular solves are bit-identical from one call to the next. On
// Apple M2 Pro runners Accelerate's dtrsm with 1, 3 or 5 right-hand sides
// changed kernel (and rounding) between calls; up to 8 columns they now use
// dtrsv on macOS. The 1-norm condition decision of arma::solve is kept: same
// solution (to rounding) as arma::solve, a singular system still goes to its
// approximate solution.
TEST_CASE("LinearAlgebra::solve_lower / solve_upper - repeated calls are bit-identical (#507)", "[LinearAlgebra]") {
  const arma::uword n = 80;
  arma::arma_rng::set_seed(507);
  arma::mat X = 100.0 + arma::randn<arma::mat>(n, 2);
  arma::mat R(n, n);
  for (arma::uword i = 0; i < n; ++i)
    for (arma::uword j = 0; j < n; ++j)
      R(i, j) = std::exp(-0.5 * arma::accu(arma::square((X.row(i) - X.row(j)) / 0.5)));
  R.diag() += 1e-8;
  const arma::mat L = arma::chol(R, "lower");
  const arma::mat U = L.t();
  for (arma::uword k : {1, 2, 3, 5, 8, 9, 20}) {
    const arma::mat B = arma::randn<arma::mat>(n, k);
    const arma::mat x0 = LinearAlgebra::solve_lower(L, B);
    const arma::mat y0 = LinearAlgebra::solve_upper(U, B);
    const arma::mat r0 = LinearAlgebra::rsolve_upper(U, B.t());
    CHECK(arma::approx_equal(x0, arma::mat(arma::solve(arma::trimatl(L), B)), "reldiff", 1e-10));
    CHECK(arma::approx_equal(y0, arma::mat(arma::solve(arma::trimatu(U), B)), "reldiff", 1e-10));
    int differ = 0;
    for (int rep = 0; rep < 100; ++rep) {
      const arma::mat x = LinearAlgebra::solve_lower(L, B);
      const arma::mat y = LinearAlgebra::solve_upper(U, B);
      const arma::mat r = LinearAlgebra::rsolve_upper(U, B.t());
      if (std::memcmp(x.memptr(), x0.memptr(), x0.n_elem * sizeof(double)) != 0
          || std::memcmp(y.memptr(), y0.memptr(), y0.n_elem * sizeof(double)) != 0
          || std::memcmp(r.memptr(), r0.memptr(), r0.n_elem * sizeof(double)) != 0)
        ++differ;
    }
    INFO("columns " << k);
    CHECK(differ == 0);
  }
}

TEST_CASE("LinearAlgebra::solve_lower - singular system: approximate solution as arma::solve (#507)",
          "[LinearAlgebra]") {
  arma::mat L = arma::trimatl(arma::randu<arma::mat>(10, 10) + arma::eye(10, 10));
  L(4, 4) = 0.0;  // singular: arma::solve's rcond test sends it to its approximate solution
  const arma::vec b = arma::ones<arma::vec>(10);
  arma::mat expected;
  const bool ok = arma::solve(expected, arma::trimatl(L), b);
  const arma::mat x = LinearAlgebra::solve_lower(L, b);
  REQUIRE(ok);
  CHECK(arma::approx_equal(x, expected, "absdiff", 1e-12));
}

TEST_CASE("LinearAlgebra::WoodburyFactorization::whitenL/whitenLt give a factor L with L*L.t() == P",
          "[LinearAlgebra][nystrom][woodbury]") {
  // whitenL(B) = L^-1 B, whitenLt(B) = L^-T B for a square (non-symmetric)
  // factor L of P = D + U U' with L L' == P. Two consequences must hold:
  //   whitenLt(whitenL(B)) == P^-1 B  (== WoodburyFactorization::solve(B))
  //   Rtilde = L^-1 R L^-T is symmetric with logdet(Rtilde) = logdet(R) - logdet(P)
  // -- the identity Kriging::_logLikelihoodIterative relies on to run its SLQ
  // log-determinant on the well-conditioned whitened operator.
  const arma::uword n = 45;
  const arma::uword k = 7;
  arma::arma_rng::set_seed(303);
  const arma::mat U = arma::randn<arma::mat>(n, k);
  const arma::vec D = arma::randu<arma::vec>(n) + 0.3;  // strictly positive
  arma::mat P = U * U.t();
  P.diag() += D;

  LinearAlgebra::WoodburyFactorization wf(U, D);

  const arma::mat B = arma::randn<arma::mat>(n, 4);
  REQUIRE(arma::approx_equal(wf.whitenLt(wf.whitenL(B)), arma::solve(P, B), "reldiff", 1e-8));

  // Rtilde on a random SPD R
  arma::mat A = arma::randn<arma::mat>(n, n);
  arma::mat R = A * A.t();
  R.diag() += 1.0;
  const arma::mat Rtilde = wf.whitenL(R * wf.whitenLt(arma::eye<arma::mat>(n, n)));
  REQUIRE(arma::approx_equal(Rtilde, Rtilde.t(), "absdiff", 1e-7));  // symmetric

  double lR, lP, lRt, s;
  arma::log_det(lR, s, R);
  arma::log_det(lP, s, P);
  arma::log_det(lRt, s, Rtilde);
  INFO("logdet(Rtilde)=" << lRt << " vs logdet(R)-logdet(P)=" << (lR - lP));
  REQUIRE(std::abs(lRt - (lR - lP)) < 1e-6 * std::max(1.0, std::abs(lR - lP)));
}

TEST_CASE("LinearAlgebra::conjugateGradientBatched matches the scalar conjugateGradient", "[LinearAlgebra][cg]") {
  // Same solve, different matvec batching: conjugateGradientBatched shares one
  // AmulBatched call across all columns, conjugateGradient calls a per-vector
  // Amul. On a well-conditioned SPD system both must converge to the same X.
  const arma::uword n = 60;
  arma::arma_rng::set_seed(404);
  arma::mat A = arma::randn<arma::mat>(n, n);
  A = A * A.t();
  A.diag() += n;  // comfortably SPD / well-conditioned

  const arma::mat B = arma::randn<arma::mat>(n, 5);
  const arma::mat X_dense = arma::solve(A, B);

  auto amul = [&](const arma::vec& v) -> arma::vec { return A * v; };
  auto amul_batched = [&](const arma::mat& V) -> arma::mat { return A * V; };

  const arma::mat X_scalar = LinearAlgebra::conjugateGradient(amul, B, 2 * n, 1e-10);
  const arma::mat X_batched = LinearAlgebra::conjugateGradientBatched(amul_batched, B, 2 * n, 1e-10);

  REQUIRE(arma::approx_equal(X_scalar, X_dense, "absdiff", 1e-6));
  REQUIRE(arma::approx_equal(X_batched, X_dense, "absdiff", 1e-6));

  // With an (arbitrary SPD) preconditioner the batched solve still converges
  // to the same X -- the preconditioner only changes the iteration count.
  // Here P = diag(A) (Jacobi), applied column-wise.
  const arma::vec dinv = 1.0 / A.diag();
  auto pinv_batched = [&](const arma::mat& V) -> arma::mat { return V.each_col() % dinv; };
  const arma::mat X_pc = LinearAlgebra::conjugateGradientBatched(amul_batched, B, 2 * n, 1e-10, pinv_batched);
  REQUIRE(arma::approx_equal(X_pc, X_dense, "absdiff", 1e-6));
}

TEST_CASE("LinearAlgebra::conjugateGradientBatched with X0 converges to the same solution, in fewer iterations",
          "[LinearAlgebra][cg]") {
  // X0 only changes the STARTING point of each column's Krylov iteration,
  // never what it converges to -- and a good starting point (here: the exact
  // answer to a nearby, slightly perturbed system) should let a tight
  // max_iter budget converge where a cold start (x0=0) cannot.
  const arma::uword n = 80;
  arma::arma_rng::set_seed(2024);
  arma::mat A = arma::randn<arma::mat>(n, n);
  A = A * A.t();
  A.diag() += n;  // comfortably SPD

  const arma::mat B = arma::randn<arma::mat>(n, 4);
  const arma::mat X_dense = arma::solve(A, B);
  auto amul_batched = [&](const arma::mat& V) -> arma::mat { return A * V; };

  const double tol = 1e-10;
  const arma::uword tight_max_iter = 5;  // far too little from a cold start on a dense random SPD system

  arma::uword n_unconv_cold = 0;
  const arma::mat X_cold = LinearAlgebra::conjugateGradientBatched(
      amul_batched, B, tight_max_iter, tol, std::function<arma::mat(const arma::mat&)>(), &n_unconv_cold);
  REQUIRE(n_unconv_cold == B.n_cols);  // cold start: none of the 4 columns converge in 5 iterations

  // X0 = the exact solution itself: the best possible warm start, residual
  // already ~0 -- must converge immediately (0 further iterations needed).
  arma::uword n_unconv_exact = 0;
  const arma::mat X_warm_exact = LinearAlgebra::conjugateGradientBatched(
      amul_batched, B, tight_max_iter, tol, std::function<arma::mat(const arma::mat&)>(), &n_unconv_exact, &X_dense);
  REQUIRE(n_unconv_exact == 0);
  REQUIRE(arma::approx_equal(X_warm_exact, X_dense, "absdiff", 1e-8));

  // X0 = a genuinely APPROXIMATE warm start (exact solution to a perturbed
  // system) still converges to the SAME X_dense once given enough iterations
  // -- warm start changes iteration count, never the answer.
  arma::mat A_pert = A;
  A_pert.diag() += 0.01 * n;
  const arma::mat X0_approx = arma::solve(A_pert, B);
  const arma::mat X_warm_approx = LinearAlgebra::conjugateGradientBatched(
      amul_batched, B, 2 * n, tol, std::function<arma::mat(const arma::mat&)>(), nullptr, &X0_approx);
  REQUIRE(arma::approx_equal(X_warm_approx, X_dense, "absdiff", 1e-6));

  // X0 with the wrong shape is rejected rather than silently misused.
  const arma::mat X0_wrong_shape(n + 1, B.n_cols, arma::fill::zeros);
  REQUIRE_THROWS_AS(
      LinearAlgebra::conjugateGradientBatched(
          amul_batched, B, 2 * n, tol, std::function<arma::mat(const arma::mat&)>(), nullptr, &X0_wrong_shape),
      std::invalid_argument);
}
