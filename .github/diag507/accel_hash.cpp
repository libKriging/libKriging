// #507: hash of the results of small BLAS/LAPACK kernels (sizes of the MLPKriging fit,
// n = 80), computed `reps` times on the current thread. Run under different QoS
// clamps (taskpolicy) to see whether Accelerate's results depend on the core type.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <dlfcn.h>
#include <map>
#include <random>
#include <string>
#include <vector>

extern "C" {
void dpotrf_(const char*, const int*, double*, const int*, int*);
void dgemm_(const char*, const char*, const int*, const int*, const int*, const double*, const double*, const int*,
            const double*, const int*, const double*, double*, const int*);
void dgemv_(const char*, const int*, const int*, const double*, const double*, const int*, const double*, const int*,
            const double*, double*, const int*);
void dtrsm_(const char*, const char*, const char*, const char*, const int*, const int*, const double*, const double*,
            const int*, double*, const int*);
void dtrsv_(const char*, const char*, const char*, const int*, const double*, const int*, double*, const int*);
double ddot_(const int*, const double*, const int*, const double*, const int*);
}

static uint64_t fnv(const std::vector<double>& v) {
  uint64_t h = 1469598103934665603ull;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
  for (size_t i = 0; i < v.size() * sizeof(double); i++) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

int main(int argc, char** argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 50;
  const int n = 80, d = 2, h = 8, one_i = 1;
  const double one = 1.0, zero = 0.0;
  std::mt19937 g(1);
  std::normal_distribution<double> N(0.0, 1.0);
  std::vector<double> X(n * d), W(d * h), R(n * n), y(n);
  for (auto& x : X) x = 100.0 + N(g);
  for (auto& w : W) w = N(g);
  for (auto& v : y) v = N(g);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      double s = 0;
      for (int k = 0; k < d; k++) {
        double t = (X[i + k * n] - X[j + k * n]) / 0.5;
        s += t * t;
      }
      R[i + j * n] = std::exp(-0.5 * s) + (i == j ? 1e-8 : 0.0);
    }
  std::map<std::string, std::map<uint64_t, int>> seen;
  for (int r = 0; r < reps; r++) {
    std::vector<double> P(n * h);  // features: X W (n x d times d x h)
    dgemm_("N", "N", &n, &h, &d, &one, X.data(), &n, W.data(), &d, &zero, P.data(), &n);
    seen["dgemm 80x2x8"][fnv(P)]++;
    std::vector<double> L(R);
    int info = 0;
    dpotrf_("L", &n, L.data(), &n, &info);
    seen["dpotrf 80"][fnv(L)]++;
    std::vector<double> z(y);
    dtrsv_("L", "N", "N", &n, L.data(), &n, z.data(), &one_i);
    seen["dtrsv 80"][fnv(z)]++;
    std::vector<double> B(R);
    dtrsm_("L", "L", "N", "N", &n, &n, &one, L.data(), &n, B.data(), &n);
    seen["dtrsm 80x80"][fnv(B)]++;
    std::vector<double> v(n, 0.0);
    dgemv_("N", &n, &n, &one, R.data(), &n, y.data(), &one_i, &zero, v.data(), &one_i);
    seen["dgemv 80"][fnv(v)]++;
    std::vector<double> dd(1, ddot_(&n, z.data(), &one_i, z.data(), &one_i));
    seen["ddot 80"][fnv(dd)]++;
    std::vector<double> C(n * n);
    dgemm_("N", "T", &n, &n, &h, &one, P.data(), &n, P.data(), &n, &zero, C.data(), &n);
    seen["dgemm 80x8x80"][fnv(C)]++;
  }
  for (auto& [op, m] : seen) {
    printf("%-14s:", op.c_str());
    for (auto& [hh, c] : m) printf(" %016llx x%d", (unsigned long long)hh, c);
    printf("\n");
  }
}
