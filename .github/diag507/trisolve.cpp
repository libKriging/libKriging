// #507: is arma::solve(trimatl(L), b) bitwise reproducible with Accelerate? L is the
// Cholesky factor of a gauss correlation matrix of 80 points ~ N(100, 1)^2, from
// well conditioned (short range) to numerically singular (long range, as the
// fits of #507 on M2 Pro runners). Each variant is run `reps` times on fresh
// copies (fresh heap addresses), the distinct results counted.
#define ARMA_DONT_USE_WRAPPER
#define ARMA_WARN_LEVEL 0
#include <armadillo>
#include <cstdio>
#include <map>
#include <string>

extern "C" {
void dtrsv_(const char*, const char*, const char*, const int*, const double*, const int*, double*, const int*);
}

static unsigned long long h(const double* p, size_t n) {
  unsigned long long r = 1469598103934665603ull;
  const unsigned char* c = reinterpret_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n * sizeof(double); i++) r = (r ^ c[i]) * 1099511628211ull;
  return r;
}

int main(int argc, char** argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 100;
  const int n = 80;
  arma::arma_rng::set_seed(1);
  arma::mat X = 100.0 + arma::randn<arma::mat>(n, 2);
  arma::vec y = arma::randn<arma::vec>(n);
  // argv[2]: a directory with L.bin, y.bin, F.bin dumped by a fit (LK_DIAG_DUMP): those first
  arma::mat Ld, Fd;
  arma::vec yd;
  const bool dumped = argc > 2 && Ld.load(std::string(argv[2]) + "/L.bin") && yd.load(std::string(argv[2]) + "/y.bin")
                      && Fd.load(std::string(argv[2]) + "/F.bin");
  std::vector<double> thetas = {0.05, 0.5, 5.0, 20.0, 40.0};
  if (dumped) thetas.insert(thetas.begin(), -1.0);
  for (double theta : thetas) {
    arma::mat R(n, n);
    arma::mat L;
    if (theta < 0) {
      L = Ld;
      y = yd;
    } else {
      for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
          R(i, j) = std::exp(-0.5 * arma::accu(arma::square((X.row(i) - X.row(j)) / theta)));
      R.diag() += 1e-10;
      if (!arma::chol(L, R, "lower")) {
        R.diag() += 1e-8;
        arma::chol(L, R, "lower");
      }
    }
    std::map<std::string, std::map<unsigned long long, std::vector<int>>> seen;
    std::vector<arma::mat> keep;  // vary the heap state between repetitions
    for (int r = 0; r < reps; r++) {
      keep.emplace_back(1 + (r * 37) % 300, 1);
      arma::mat Lc = L;
      arma::vec yc = y;
      {
        arma::vec c0 = yc;
        char lo0 = 'L', nt0 = 'N';
        arma::blas_int nn0 = n, ione0 = 1, binfo0 = 0;
        arma::lapack::trtrs(&lo0, &nt0, &nt0, &nn0, &ione0, Lc.memptr(), &nn0, c0.memptr(), &nn0, &binfo0);
        seen["dtrtrs before"][h(c0.memptr(), n)].push_back(r);
      }
      arma::vec a = arma::solve(arma::trimatl(Lc), yc);
      seen["arma::solve"][h(a.memptr(), n)].push_back(r);
      arma::vec b = arma::solve(arma::trimatl(Lc), yc, arma::solve_opts::fast);
      seen["arma::solve fast"][h(b.memptr(), n)].push_back(r);
      arma::vec c = yc;
      int one = 1, info = 0;
      char lo = 'L', nt = 'N', o1 = '1';
      arma::blas_int nn = n, ione = 1, binfo = 0;
      arma::lapack::trtrs(&lo, &nt, &nt, &nn, &ione, Lc.memptr(), &nn, c.memptr(), &nn, &binfo);
      seen["dtrtrs"][h(c.memptr(), n)].push_back(r);
      double rc = 0;
      arma::vec work(3 * n);
      arma::Col<arma::blas_int> iwork(n);
      arma::lapack::trcon(&o1, &lo, &nt, &nn, Lc.memptr(), &nn, &rc, work.memptr(), iwork.memptr(), &binfo);
      (void)info;
      seen["dtrcon"][h(&rc, 1)].push_back(r);
      arma::vec d = yc;
      dtrsv_("L", "N", "N", &n, Lc.memptr(), &n, d.memptr(), &one);
      seen["dtrsv"][h(d.memptr(), n)].push_back(r);
      if (theta < 0) {
        arma::mat Fs = arma::solve(arma::trimatl(Lc), Fd);
        seen["arma::solve F"][h(Fs.memptr(), Fs.n_elem)].push_back(r);
      }
    }
    double rc = arma::rcond(arma::trimatl(L));
    printf(theta < 0 ? "fit's L     (rcond(L) %.2e):" : "theta %5.2f (rcond(L) %.2e):", theta < 0 ? rc : theta, rc);
    for (auto& [k, m] : seen) printf("  %s %zu", k.c_str(), m.size());
    printf("   (distinct results over %d)\n", reps);
    for (auto& [k, m] : seen) {
      if (m.size() < 2) continue;
      for (auto& [hh, its] : m) {
        if (its.size() > reps / 2) continue;
        printf("      %s: minority result at iterations", k.c_str());
        for (size_t q = 0; q < its.size() && q < 20; q++) printf(" %d", its[q]);
        printf(" (%zu)\n", its.size());
      }
    }
  }
}
