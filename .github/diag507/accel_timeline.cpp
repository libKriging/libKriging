// #507: which Accelerate routines give run-to-run different results, and when.
// Every iteration calls each routine on the same inputs (fresh copies); the
// result is compared with the one of iteration 0. Printed per routine: the number
// of distinct results and a timeline (one char per iteration: '.' = as iteration
// 0, a letter = another result). Run in Accelerate's single- then multi-threaded mode.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

extern "C" {
void dpotrf_(const char*, const int*, double*, const int*, int*);
void dtrtrs_(const char*, const char*, const char*, const int*, const int*, const double*, const int*, double*,
             const int*, int*);
void dtrsm_(const char*, const char*, const char*, const char*, const int*, const int*, const double*, const double*,
            const int*, double*, const int*);
void dtrsv_(const char*, const char*, const char*, const int*, const double*, const int*, double*, const int*);
void dgemv_(const char*, const int*, const int*, const double*, const double*, const int*, const double*, const int*,
            const double*, double*, const int*);
void dgemm_(const char*, const char*, const int*, const int*, const int*, const double*, const double*, const int*,
            const double*, const int*, const double*, double*, const int*);
void dsyrk_(const char*, const char*, const int*, const int*, const double*, const double*, const int*, const double*,
            double*, const int*);
double ddot_(const int*, const double*, const int*, const double*, const int*);
}

static unsigned long long h(const std::vector<double>& v) {
  unsigned long long r = 1469598103934665603ull;
  const unsigned char* c = reinterpret_cast<const unsigned char*>(v.data());
  for (size_t i = 0; i < v.size() * sizeof(double); i++) r = (r ^ c[i]) * 1099511628211ull;
  return r;
}

int main(int argc, char** argv) {
  const int iters = argc > 1 ? atoi(argv[1]) : 300;
  const int n = 80, d = 2;
  std::mt19937 g(1);
  std::normal_distribution<double> N(0.0, 1.0);
  std::vector<double> X(n * d), y(n), R(n * n), B8(n * 8);
  for (auto& x : X) x = 100.0 + N(g);
  for (auto& v : y) v = N(g);
  for (auto& v : B8) v = N(g);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      double s = 0;
      for (int k = 0; k < d; k++) {
        double t = (X[i + k * n] - X[j + k * n]) / 0.5;
        s += t * t;
      }
      R[i + j * n] = std::exp(-0.5 * s) + (i == j ? 1e-10 : 0.0);
    }
  std::vector<double> L(R);
  int info = 0;
  dpotrf_("L", &n, L.data(), &n, &info);
  for (int i = 0; i < n; i++)
    for (int j = i + 1; j < n; j++) L[i + j * n] = 0.0;

  std::vector<double> U(n * n, 0.0);  // L^T
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) U[j + i * n] = L[i + j * n];
  auto set = reinterpret_cast<int (*)(int)>(dlsym(RTLD_DEFAULT, "BLASSetThreading"));
  for (int mode : {1 /*single*/, 0 /*multi*/}) {
    std::map<std::string, std::vector<unsigned long long>> res;
    std::thread t([&] {
      if (set) set(mode);
      const int one = 1, eight = 8;
      const double done = 1.0, dzero = 0.0;
      for (int it = 0; it < iters; it++) {
        { std::vector<double> z(y); dtrsv_("L", "N", "N", &n, L.data(), &n, z.data(), &one); res["dtrsv"].push_back(h(z)); }
        { std::vector<double> z(y); dtrsm_("L", "L", "N", "N", &n, &one, &done, L.data(), &n, z.data(), &n); res["dtrsm nrhs=1"].push_back(h(z)); }
        { std::vector<double> z(B8); dtrsm_("L", "L", "N", "N", &n, &eight, &done, L.data(), &n, z.data(), &n); res["dtrsm nrhs=8"].push_back(h(z)); }
        { std::vector<double> z(R); dtrsm_("L", "L", "N", "N", &n, &n, &done, L.data(), &n, z.data(), &n); res["dtrsm nrhs=80"].push_back(h(z)); }
        { std::vector<double> z(y); int inf = 0; dtrtrs_("L", "N", "N", &n, &one, L.data(), &n, z.data(), &n, &inf); res["dtrtrs nrhs=1"].push_back(h(z)); }
        for (int k : {2, 3, 4, 5, 7}) { std::vector<double> z(B8.begin(), B8.begin() + n * k); dtrsm_("L", "L", "N", "N", &n, &k, &done, L.data(), &n, z.data(), &n); res["dtrsm nrhs=" + std::to_string(k)].push_back(h(z)); }
        { std::vector<double> z(y); dtrsm_("L", "U", "N", "N", &n, &one, &done, U.data(), &n, z.data(), &n); res["dtrsm U nrhs=1"].push_back(h(z)); }
        { std::vector<double> z(y); dtrsm_("L", "L", "T", "N", &n, &one, &done, L.data(), &n, z.data(), &n); res["dtrsm LT nrhs=1"].push_back(h(z)); }
        { std::vector<double> z(y); dtrsv_("U", "N", "N", &n, U.data(), &n, z.data(), &one); res["dtrsv U"].push_back(h(z)); }
        { std::vector<double> z(y); dtrsv_("L", "T", "N", &n, L.data(), &n, z.data(), &one); res["dtrsv LT"].push_back(h(z)); }
        { std::vector<double> z(n, 0.0); dgemv_("T", &n, &n, &done, R.data(), &n, y.data(), &one, &dzero, z.data(), &one); res["dgemv T"].push_back(h(z)); }
        { std::vector<double> z(R); int inf = 0; dpotrf_("L", &n, z.data(), &n, &inf); res["dpotrf"].push_back(h(z)); }
        { std::vector<double> z(n, 0.0); dgemv_("N", &n, &n, &done, R.data(), &n, y.data(), &one, &dzero, z.data(), &one); res["dgemv"].push_back(h(z)); }
        { std::vector<double> z(n * n, 0.0); dgemm_("N", "N", &n, &n, &n, &done, L.data(), &n, R.data(), &n, &dzero, z.data(), &n); res["dgemm 80^3"].push_back(h(z)); }
        { std::vector<double> z(n * n, 0.0); dsyrk_("L", "N", &n, &n, &done, L.data(), &n, &dzero, z.data(), &n); res["dsyrk"].push_back(h(z)); }
        { std::vector<double> z(1, ddot_(&n, y.data(), &one, L.data(), &one)); res["ddot"].push_back(h(z)); }
      }
    });
    t.join();
    printf("--- Accelerate %s-threaded, %d iterations\n", mode ? "single" : "multi", iters);
    for (auto& [op, v] : res) {
      std::map<unsigned long long, char> code;
      std::string line;
      for (auto x : v) {
        if (!code.count(x)) code[x] = code.empty() ? '.' : char('a' + code.size() - 1);
        line += code[x];
      }
      printf("%-14s %2zu  %s\n", op.c_str(), code.size(), code.size() > 1 ? line.substr(0, 120).c_str() : "");
    }
  }
}
