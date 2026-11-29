// #507: which shapes of Accelerate's routines give run-to-run different results.
// For each routine and shape, `iters` calls on the same inputs (fresh copies),
// Accelerate single-threaded on this thread; prints the shapes with more than
// one distinct result (and how many calls deviated from the first result).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

extern "C" {
void dpotrf_(const char*, const int*, double*, const int*, int*);
void dtrsm_(const char*, const char*, const char*, const char*, const int*, const int*, const double*, const double*,
            const int*, double*, const int*);
void dtrsv_(const char*, const char*, const char*, const int*, const double*, const int*, double*, const int*);
void dgemm_(const char*, const char*, const int*, const int*, const int*, const double*, const double*, const int*,
            const double*, const int*, const double*, double*, const int*);
void dgemv_(const char*, const int*, const int*, const double*, const double*, const int*, const double*, const int*,
            const double*, double*, const int*);
}

static unsigned long long h(const std::vector<double>& v) {
  unsigned long long r = 1469598103934665603ull;
  const unsigned char* c = reinterpret_cast<const unsigned char*>(v.data());
  for (size_t i = 0; i < v.size() * sizeof(double); i++) r = (r ^ c[i]) * 1099511628211ull;
  return r;
}

static int unstable = 0, tested = 0;
static void check(const std::string& name, int iters, const std::function<std::vector<double>()>& f) {
  std::set<unsigned long long> s;
  unsigned long long first = 0;
  int dev = 0;
  for (int i = 0; i < iters; i++) {
    const auto x = h(f());
    if (i == 0) first = x;
    else if (x != first) dev++;
    s.insert(x);
  }
  tested++;
  if (s.size() > 1) {
    unstable++;
    printf("UNSTABLE %-34s %zu distinct, %d/%d calls differ from the first\n", name.c_str(), s.size(), dev, iters);
  }
}

int main(int argc, char** argv) {
  const int iters = argc > 1 ? atoi(argv[1]) : 200;
  auto set = reinterpret_cast<int (*)(int)>(dlsym(RTLD_DEFAULT, "BLASSetThreading"));
  if (set) set(1);  // single-threaded, as the multistart workers
  std::mt19937 g(1);
  std::normal_distribution<double> N(0.0, 1.0);
  const double one = 1.0, zero = 0.0;
  const int ione = 1;
  for (int n : {20, 80, 200}) {
    std::vector<double> X(n * 2), R(n * n);
    for (auto& x : X) x = 100.0 + N(g);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) {
        double t0 = (X[i] - X[j]) / 0.5, t1 = (X[i + n] - X[j + n]) / 0.5;
        R[i + j * n] = std::exp(-0.5 * (t0 * t0 + t1 * t1)) + (i == j ? 1e-8 : 0.0);
      }
    std::vector<double> L(R);
    int info = 0;
    dpotrf_("L", &n, L.data(), &n, &info);
    for (int i = 0; i < n; i++)
      for (int j = i + 1; j < n; j++) L[i + j * n] = 0.0;
    std::vector<double> B(n * 300);
    for (auto& b : B) b = N(g);
    const std::string sn = "n=" + std::to_string(n);
    check("dpotrf " + sn, iters, [&] { std::vector<double> z(R); int inf; dpotrf_("L", &n, z.data(), &n, &inf); return z; });
    for (const char* up : {"L"}) for (const char* tr : {"N", "T"}) {
      check(std::string("dtrsv ") + up + tr + " " + sn, iters, [&] {
        std::vector<double> z(B.begin(), B.begin() + n); dtrsv_(up, tr, "N", &n, L.data(), &n, z.data(), &ione); return z; });
    }
    std::vector<int> nrhs_list;
    for (int k = 1; k <= 16; k++) nrhs_list.push_back(k);
    for (int k : {17, 24, 31, 32, 33, 63, 64, 65, 80, 100, 127, 128, 200, 300}) nrhs_list.push_back(k);
    for (int k : nrhs_list) {
      for (const char* tr : {"N", "T"}) {
        check(std::string("dtrsm L") + tr + " " + sn + " nrhs=" + std::to_string(k), iters, [&] {
          std::vector<double> z(B.begin(), B.begin() + n * k);
          dtrsm_("L", "L", tr, "N", &n, &k, &one, L.data(), &n, z.data(), &n);
          return z;
        });
      }
    }
    for (int k : {1, 2, 3, 5, 8, 80}) {
      check("dgemm n x n x " + std::to_string(k) + " " + sn, iters, [&] {
        std::vector<double> z(n * k, 0.0);
        dgemm_("N", "N", &n, &k, &n, &one, R.data(), &n, B.data(), &n, &zero, z.data(), &n);
        return z;
      });
    }
    check("dgemv " + sn, iters, [&] {
      std::vector<double> z(n, 0.0);
      dgemv_("N", &n, &n, &one, R.data(), &n, B.data(), &ione, &zero, z.data(), &ione);
      return z;
    });
  }
  printf("%d of %d routine/shape cases unstable\n", unstable, tested);
}
