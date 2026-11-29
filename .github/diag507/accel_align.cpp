// #507: do Accelerate's results depend on the alignment of the operands? Same
// values, copied at byte offsets 0, 8, 16, ..., 120 from a 128-byte boundary.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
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
void dtrsv_(const char*, const char*, const char*, const int*, const double*, const int*, double*, const int*);
double ddot_(const int*, const double*, const int*, const double*, const int*);
}

static uint64_t fnv(const double* v, size_t n) {
  uint64_t h = 1469598103934665603ull;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(v);
  for (size_t i = 0; i < n * sizeof(double); i++) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

// a copy of `src` at `off` bytes past a 128-byte boundary (kept alive in `pool`)
static double* at(const std::vector<double>& src, int off, std::vector<void*>& pool) {
  void* base = nullptr;
  if (posix_memalign(&base, 128, src.size() * sizeof(double) + 256)) abort();
  pool.push_back(base);
  double* p = reinterpret_cast<double*>(static_cast<char*>(base) + off);
  std::memcpy(p, src.data(), src.size() * sizeof(double));
  return p;
}

int main() {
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
  std::map<std::string, std::map<uint64_t, std::string>> seen;
  for (int off = 0; off < 128; off += 8) {
    std::vector<void*> pool;
    const std::string o = std::to_string(off);
    double* x = at(X, off, pool);
    double* w = at(W, off, pool);
    double* r = at(R, off, pool);
    double* yy = at(y, off, pool);
    std::vector<double> zeros_nh(n * h, 0.0), zeros_n(n, 0.0), zeros_nn(n * n, 0.0);
    double* P = at(zeros_nh, off, pool);
    dgemm_("N", "N", &n, &h, &d, &one, x, &n, w, &d, &zero, P, &n);
    seen["dgemm 80x2x8"][fnv(P, n * h)] += o + " ";
    double* C = at(zeros_nn, off, pool);
    dgemm_("N", "T", &n, &n, &h, &one, P, &n, P, &n, &zero, C, &n);
    seen["dgemm 80x8x80"][fnv(C, n * n)] += o + " ";
    double* v = at(zeros_n, off, pool);
    dgemv_("N", &n, &n, &one, r, &n, yy, &one_i, &zero, v, &one_i);
    seen["dgemv 80"][fnv(v, n)] += o + " ";
    double dd = ddot_(&n, yy, &one_i, v, &one_i);
    seen["ddot 80"][fnv(&dd, 1)] += o + " ";
    double* L = at(R, off, pool);
    int info = 0;
    dpotrf_("L", &n, L, &n, &info);
    seen["dpotrf 80"][fnv(L, n * n)] += o + " ";
    double* z = at(y, off, pool);
    dtrsv_("L", "N", "N", &n, L, &n, z, &one_i);
    seen["dtrsv 80"][fnv(z, n)] += o + " ";
    for (void* p : pool) free(p);
  }
  for (auto& [op, m] : seen) {
    printf("%-14s: %zu distinct result(s)%s\n", op.c_str(), m.size(), m.size() > 1 ? ", by offset:" : "");
    if (m.size() > 1)
      for (auto& [hh, offs] : m) printf("    %016llx at offsets %s\n", (unsigned long long)hh, offs.c_str());
  }
}
