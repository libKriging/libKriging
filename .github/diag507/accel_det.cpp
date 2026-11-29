// #507: are Accelerate's BLAS/LAPACK results bitwise reproducible from one call
// to the next in its multithreaded mode (default) vs BLASSetThreading(single)?
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <dlfcn.h>
#include <random>
#include <thread>
#include <vector>

extern "C" {
void dpotrf_(const char*, const int*, double*, const int*, int*);
void dgemm_(const char*, const char*, const int*, const int*, const int*, const double*, const double*, const int*,
            const double*, const int*, const double*, double*, const int*);
void dsyrk_(const char*, const char*, const int*, const int*, const double*, const double*, const int*, const double*,
            double*, const int*);
}

static std::vector<double> corr(int n, int d, double theta, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<double> N(100.0, 1.0);
  std::vector<double> X(n * d);
  for (auto& x : X) x = N(g);
  std::vector<double> R(n * n);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      double s = 0;
      for (int k = 0; k < d; k++) {
        double h = (X[i * d + k] - X[j * d + k]) / theta;
        s += h * h;
      }
      R[i + j * n] = std::exp(-0.5 * s) + (i == j ? 1e-6 : 0.0);
    }
  return R;
}

// one "fit-like" step: R*R (gemm), syrk, Cholesky; returns a checksum of the bits
static std::vector<double> step(const std::vector<double>& R, int n) {
  std::vector<double> A(R), C(n * n, 0.0), S(n * n, 0.0);
  const double one = 1.0, zero = 0.0;
  dgemm_("N", "N", &n, &n, &n, &one, R.data(), &n, R.data(), &n, &zero, C.data(), &n);
  dsyrk_("L", "N", &n, &n, &one, R.data(), &n, &zero, S.data(), &n);
  int info = 0;
  dpotrf_("L", &n, A.data(), &n, &info);
  std::vector<double> out;
  out.insert(out.end(), C.begin(), C.end());
  out.insert(out.end(), S.begin(), S.end());
  out.insert(out.end(), A.begin(), A.end());
  out.push_back(info);
  return out;
}

int main(int argc, char** argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 200;
  auto set = reinterpret_cast<int (*)(int)>(dlsym(RTLD_DEFAULT, "BLASSetThreading"));
  printf("BLASSetThreading %s\n", set ? "found" : "absent");
  for (int n : {80, 200, 500, 1000}) {
    auto R = corr(n, 2, 3.0, 1);
    for (int mode : {1 /*multi*/, 0 /*single*/}) {
      std::vector<double> ref;
      int diff = 0;
      std::thread t([&] {
        if (set) set(mode == 1 ? 0 /*BLAS_THREADING_MULTI_THREADED*/ : 1 /*SINGLE*/);
        for (int r = 0; r < reps; r++) {
          auto o = step(R, n);
          if (r == 0) ref = o;
          else if (std::memcmp(o.data(), ref.data(), o.size() * sizeof(double))) diff++;
        }
      });
      t.join();
      printf("n=%4d %-6s: %d/%d calls differ bitwise from the first\n", n, mode ? "multi" : "single", diff, reps - 1);
    }
  }
  // As a multistart pool: 4 threads at once, each single-threaded (as the workers) or multi,
  // every result compared with one computed alone, single-threaded, beforehand.
  for (int n : {80, 200}) {
    auto R = corr(n, 2, 3.0, 1);
    for (int mode : {0 /*single*/, 1 /*multi*/}) {
      std::vector<double> ref;
      std::thread t0([&] {
        if (set) set(1);
        ref = step(R, n);
      });
      t0.join();
      std::vector<int> diff(4, 0);
      std::vector<std::thread> pool;
      for (int w = 0; w < 4; w++)
        pool.emplace_back([&, w] {
          if (set) set(mode == 1 ? 0 : 1);
          for (int r = 0; r < reps; r++) {
            auto o = step(R, n);
            if (std::memcmp(o.data(), ref.data(), o.size() * sizeof(double))) diff[w]++;
          }
        });
      for (auto& t : pool) t.join();
      printf("n=%4d pool of 4, %-6s: calls differing from the single-threaded reference: %d %d %d %d (of %d each)\n",
             n, mode ? "multi" : "single", diff[0], diff[1], diff[2], diff[3], reps);
    }
  }
}
