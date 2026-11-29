#include "ThreadBudget.hpp"

#include "libKriging/Parallel.hpp"

#include "BlasThreads.hpp"
#include "EnvSettings.hpp"
#include "OmpLoops.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <mutex>
#include <set>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <sched.h>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <vector>
#endif

namespace libKriging {
namespace detail {

namespace {

int logical_cpus() {
  const unsigned int n = std::thread::hardware_concurrency();
  return n > 0 ? static_cast<int>(n) : 1;
}

#if defined(__linux__)
// Integer in a sysfs / procfs file, -1 if unreadable.
long read_long(const std::string& path) {
  std::ifstream f(path);
  long v = -1;
  if (!(f >> v))
    return -1;
  return v;
}

bool has_token(const std::string& list, const std::string& token) {
  std::istringstream in(list);
  std::string t;
  while (std::getline(in, t, ','))
    if (t == token)
      return true;
  return false;
}

// CPUs allowed by the quota of one cgroup directory, 0 when unlimited or
// unreadable. v2: cpu.max "<quota> <period>" ("max <period>": unlimited);
// v1: cpu.cfs_quota_us (-1: unlimited) / cpu.cfs_period_us.
int cgroup_dir_limit(const std::string& dir) {
  {
    std::ifstream f(dir + "/cpu.max");
    std::string quota;
    long period = 0;
    if (f >> quota >> period) {
      if (quota == "max" || period <= 0)
        return 0;
      const double q = std::stod(quota);
      return std::max(1, static_cast<int>(std::ceil(q / static_cast<double>(period))));
    }
  }
  const long quota = read_long(dir + "/cpu.cfs_quota_us");
  const long period = read_long(dir + "/cpu.cfs_period_us");
  if (quota <= 0 || period <= 0)
    return 0;
  return std::max(1, static_cast<int>(std::ceil(static_cast<double>(quota) / static_cast<double>(period))));
}

// Root (within the hierarchy) and mount point of the cgroup v2 hierarchy
// (v2 = true) or of the v1 hierarchy holding the cpu controller
// (/proc/self/mountinfo); false if not mounted or unreadable.
bool cgroup_mount(bool v2, std::string& root, std::string& point) {
  std::ifstream f("/proc/self/mountinfo");
  std::string line;
  while (std::getline(f, line)) {
    const std::size_t sep = line.find(" - ");
    if (sep == std::string::npos)
      continue;
    std::istringstream pre(line.substr(0, sep)), post(line.substr(sep + 3));
    std::string id, parent, dev, r, p, fstype, source, opts;
    if (!(pre >> id >> parent >> dev >> r >> p) || !(post >> fstype >> source >> opts))
      continue;
    if (v2 ? fstype != "cgroup2" : (fstype != "cgroup" || !has_token(opts, "cpu")))
      continue;
    root = r;
    point = p;
    return true;
  }
  return false;
}

// CPUs allowed by the cgroup CPU quotas of the process, 0 when unlimited or
// unreadable: the smallest quota of its cgroup and of the ancestors visible
// under the mount point, in the v2 hierarchy and in the v1 hierarchy of the
// cpu controller (both are read: a hybrid system has both mounted).
int cgroup_cpu_limit() {
  int limit = 0;
  std::ifstream f("/proc/self/cgroup");
  std::string line;
  while (std::getline(f, line)) {  // "<id>:<controllers>:<path>"
    const std::size_t a = line.find(':');
    const std::size_t b = a == std::string::npos ? a : line.find(':', a + 1);
    if (b == std::string::npos)
      continue;
    const std::string controllers = line.substr(a + 1, b - a - 1);
    std::string rel = line.substr(b + 1);
    const bool v2 = line.compare(0, a, "0") == 0 && controllers.empty();
    if (!v2 && !has_token(controllers, "cpu"))
      continue;
    std::string root = "/", point = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/cpu";
    cgroup_mount(v2, root, point);
    if (root != "/") {
      // path relative to the mount's root; a cgroup outside it is not visible
      // (another namespace): read the mount point only
      rel = rel.compare(0, root.size(), root) == 0 ? rel.substr(root.size()) : std::string();
    }
    if (rel == "/")
      rel.clear();
    for (std::string dir = point + rel;; dir.erase(dir.rfind('/'))) {
      const int q = cgroup_dir_limit(dir);
      if (q > 0 && (limit == 0 || q < limit))
        limit = q;
      if (dir.size() <= point.size() || dir.rfind('/') == std::string::npos)
        break;
    }
  }
  return limit;
}

int physical_cores_os() {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (sched_getaffinity(0, sizeof(mask), &mask) != 0)
    return 0;
  // one entry per (package, core) among the allowed CPUs
  std::set<std::pair<long, long>> cores;
  int allowed = 0;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (!CPU_ISSET(cpu, &mask))
      continue;
    ++allowed;
    const std::string topo = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
    const long core = read_long(topo + "core_id");
    const long pkg = read_long(topo + "physical_package_id");
    if (core < 0)
      return 0;  // no topology (some containers / VMs): fall back
    cores.insert({pkg, core});
  }
  int n = static_cast<int>(cores.size());
  if (n == 0)
    return 0;
  // a CPU quota of q CPUs is at most q cores' worth of time
  const int quota = cgroup_cpu_limit();
  if (quota > 0)
    n = std::min(n, quota);
  (void)allowed;
  return n;
}
#elif defined(__APPLE__)
int physical_cores_os() {
  int n = 0;
  size_t size = sizeof(n);
  if (sysctlbyname("hw.physicalcpu", &n, &size, nullptr, 0) != 0)
    return 0;
  return n;
}
#elif defined(_WIN32)
// Cores with at least one logical CPU in the process affinity mask (start
// /affinity, job objects, SetProcessAffinityMask), as sched_getaffinity on
// Linux. A process spread over several processor groups (> 64 logical CPUs,
// Windows 11 / Server 2022 default) has no single mask: every core counts.
int physical_cores_os() {
  DWORD_PTR process_mask = 0, system_mask = 0;
  USHORT group = 0, group_count = 1;
  const bool masked = GetProcessGroupAffinity(GetCurrentProcess(), &group_count, &group) && group_count == 1
                      && GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) && process_mask != 0;
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  if (len == 0)
    return 0;
  std::vector<char> buf(len);
  auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
  if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len))
    return 0;
  int n = 0;
  for (DWORD off = 0; off < len;) {
    auto* p = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
    if (p->Relationship == RelationProcessorCore) {
      bool allowed = !masked;
      for (WORD g = 0; !allowed && g < p->Processor.GroupCount; ++g)
        allowed = p->Processor.GroupMask[g].Group == group && (p->Processor.GroupMask[g].Mask & process_mask) != 0;
      if (allowed)
        ++n;
    }
    off += p->Size;
  }
  return n;
}
#else
int physical_cores_os() {
  return 0;
}
#endif

// OpenBLAS count when the library was first used (OPENBLAS_NUM_THREADS or
// OpenBLAS's default, the logical CPUs), 0 without OpenBLAS.
int initial_blas_threads() {
  static const int n = get_openblas_threads();
  return n;
}

// MKL count of the first thread that used the library (MKL_NUM_THREADS or
// MKL's default, the physical cores), 0 without MKL.
int initial_mkl_threads() {
  static const int n = std::max(0, get_mkl_threads());
  return n;
}

// Count for a backend loaded with b0 threads (0: absent) in a call with
// `share` threads, 0 = leave it as it is.
int threads_for(int b0, int share) {
  if (b0 <= 0 || share <= 0)
    return 0;  // no such BLAS: nothing to set
  if (b0 <= share)
    return 0;  // the count it was loaded with (OPENBLAS_NUM_THREADS / MKL_NUM_THREADS) fits: left as it is
  return share;
}

thread_local int tl_share = 0;  // 0: not in a pool worker
thread_local bool tl_in_pool = false;
thread_local int tl_call_depth = 0;  // BudgetScopes open in this (non-pool) thread

// Process-global state of the OpenBLAS count, shared by the scopes of every
// thread (docs/dev/rationalization/T6-thread-safety.md). The count is the
// smallest one requested by the live ScopedBlasThreads; the first scope saves
// the count it finds, the last one restores it. Never destroyed (scopes may
// close during static destruction).
struct BlasCountState {
  std::mutex m;
  std::multiset<int> requests;  // counts requested by the live scopes
  int saved = 0;                // count before the first live scope, 0: no OpenBLAS
  int applied = 0;              // count currently set
  int calls = 0;                // concurrent top-level calls (BudgetScope)
  unsigned generation = 0;      // bumped in a fork child: drops the parent's scopes
};

BlasCountState& blas_state() {
  static BlasCountState* s = new BlasCountState;
  return *s;
}

// Lock-free copy of BlasCountState::calls for budget_total().
std::atomic<int> g_calls{0};

// Sets the count to the smallest live request, or back to the saved count.
void apply_locked(BlasCountState& s) {
  if (s.saved <= 0)
    return;  // no OpenBLAS
  const int target = s.requests.empty() ? s.saved : *s.requests.begin();
  if (target != s.applied) {
    set_openblas_threads(target);
    s.applied = target;
  }
}

}  // namespace

namespace {
// OpenMP threshold in effect: kOmpMinRows (build), LK_OMP_MIN_ROWS (environment,
// read at load), Parallel::set_omp_min_rows. Relaxed: a performance setting,
// configuration-before-use as the other settings.
std::atomic<unsigned long long> g_omp_min_rows{
    static_cast<unsigned long long>(env_int("LK_OMP_MIN_ROWS", static_cast<int>(kOmpMinRows), 0))};
}  // namespace

unsigned long long omp_min_rows() {
  return g_omp_min_rows.load(std::memory_order_relaxed);
}

void set_omp_min_rows(unsigned long long n) {
  g_omp_min_rows.store(n, std::memory_order_relaxed);
}

int physical_cores() {
  static const int n = [] {
    const int os = physical_cores_os();
    return os > 0 ? std::min(os, logical_cpus()) : logical_cpus();
  }();
  return n;
}

// Set in a forked child only (async-signal-safe store from the atfork child
// handler, Kriging.cpp), cleared by Parallel::set_num_threads_percent.
static volatile std::sig_atomic_t forked_child = 0;

void set_forked_child() {
  forked_child = 1;
}

void clear_forked_child() {
  forked_child = 0;
}

int budget_full() {
  if (forked_child)
    return 1;
  double share = Parallel::get_num_threads_percent();
  if (!(share > 0.0))
    share = 1.0;
  else if (share > 1.0)
    share /= 100.0;
  int total = static_cast<int>(std::lround(share * physical_cores()));
  total = std::min(total, logical_cpus());
#ifdef _OPENMP
  const int omp_limit = omp_get_max_threads();
  if (omp_limit > 0 && !tl_in_pool)  // pool workers: their share is set below
    total = std::min(total, omp_limit);
#endif
  // The OpenBLAS count (OPENBLAS_NUM_THREADS) bounds the BLAS only, not the
  // pool and the OpenMP loops: see blas_threads_for().
  return std::max(1, total);
}

int budget_total() {
  const int full = budget_full();
  const int calls = tl_in_pool ? 1 : g_calls.load(std::memory_order_relaxed);
  return calls > 1 ? std::max(1, full / calls) : full;
}

int concurrent_calls() {
  return g_calls.load(std::memory_order_relaxed);
}

int blas_threads_for(int share) {
  // Loaded with more threads than the share (its default: the logical CPUs):
  // lowering the count at run time is as fast as OPENBLAS_NUM_THREADS once
  // the threads created at load have gone to sleep (~100 ms after loading:
  // bench/thread-budget/RESULTS.md, section 9).
  return threads_for(initial_blas_threads(), share);
}

int mkl_threads_for(int share) {
  return threads_for(initial_mkl_threads(), share);
}

int omp_threads() {
  return tl_share > 0 ? tl_share : budget_total();
}

bool in_pool_worker() {
  return tl_in_pool;
}

ScopedShare::ScopedShare(int omp)
    : saved_share(tl_share), saved_in_pool(tl_in_pool), mkl(mkl_threads_for(std::max(1, omp))) {
  tl_share = std::max(1, omp);
  tl_in_pool = true;
}

ScopedShare::~ScopedShare() {
  tl_share = saved_share;
  tl_in_pool = saved_in_pool;
}

ScopedMklThreads::ScopedMklThreads(int n) {
  if (n <= 0 || get_mkl_threads() == n)
    return;
  const int previous = set_mkl_threads_local(n);
  if (previous >= 0) {
    saved = previous;
    set = true;
  }
}

ScopedMklThreads::~ScopedMklThreads() {
  if (set)
    set_mkl_threads_local(saved);
}

ScopedBlasThreads::ScopedBlasThreads(int n) {
  if (n <= 0)
    return;
  BlasCountState& s = blas_state();
  std::lock_guard<std::mutex> lock(s.m);
  if (s.requests.empty()) {
    s.saved = get_openblas_threads();
    s.applied = s.saved;
  }
  s.requests.insert(n);
  requested = n;
  generation = s.generation;
  apply_locked(s);
}

ScopedBlasThreads::~ScopedBlasThreads() {
  if (requested <= 0)
    return;
  BlasCountState& s = blas_state();
  std::lock_guard<std::mutex> lock(s.m);
  if (generation != s.generation)
    return;  // opened before a fork, in the parent
  const auto it = s.requests.find(requested);
  if (it != s.requests.end())
    s.requests.erase(it);
  apply_locked(s);
  if (s.requests.empty())
    s.saved = s.applied = 0;
}

CallCount::CallCount() : counted(!tl_in_pool) {
  if (!counted)
    return;
  if (tl_call_depth++ > 0)
    return;  // nested call of the same thread: counted once
  BlasCountState& s = blas_state();
  std::lock_guard<std::mutex> lock(s.m);
  ++s.calls;
  g_calls.store(s.calls, std::memory_order_relaxed);
  generation = s.generation;
  outermost = true;
}

CallCount::~CallCount() {
  if (!counted)
    return;
  --tl_call_depth;
  if (!outermost)
    return;
  BlasCountState& s = blas_state();
  std::lock_guard<std::mutex> lock(s.m);
  if (generation != s.generation)
    return;
  --s.calls;
  g_calls.store(s.calls, std::memory_order_relaxed);
}

namespace {
// Threshold of the automatic small-problem rule (REPORT-blas-threads.md):
// below it, on a 4-core VM, one BLAS thread next to the OpenMP team is
// 1.7-3.6x faster per fit than both teams at the budget; above it, the BLAS
// threads pay off again.
constexpr unsigned long long kAutoBlasMinN = 500;

int scope_blas_threads(unsigned long long n) {
  if (in_pool_worker())
    return 0;
  const int budget = budget_total();
  const int target = blas_threads_for(budget);
  unsigned long long min_n = 0;
  const int setting_min_n = Parallel::get_blas_threads_min_n();
  if (setting_min_n > 0) {
    min_n = static_cast<unsigned long long>(setting_min_n);
  } else if (setting_min_n < 0) {
    // automatic: only when the BLAS threads and the OpenMP team (both at the
    // budget) outnumber the logical CPUs, i.e. without SMT headroom (VMs, CI
    // runners, SMT off). With SMT (budget = physical cores, half the logical
    // CPUs) the BLAS at the budget is faster at every size
    // (bench/thread-budget/RESULTS.md, section 9).
    // the count OpenBLAS was loaded with when the call leaves it as is: not
    // the current count, which another thread's scope may have lowered for
    // its own call (T6 shared count state); the decision of a call must not
    // depend on the other calls running (T9 log, section 0)
    const int blas = target > 0 ? target : initial_blas_threads();
#if defined(_MSC_VER)
    // Windows / MSVC (vcomp, OpenBLAS's Win32 thread server): one BLAS thread
    // is faster below the threshold even with SMT headroom (i9-10900K, 10
    // cores / 20 threads, OpenBLAS 0.3.33: full fits x1.21-1.59 BFGS, x1.08-1.10
    // BFGS4 at n = 200-400, same optimum, less CPU; #473)
    if (blas > 1)
      min_n = kAutoBlasMinN;
#else
    if (blas > 1 && blas + budget > logical_cpus())
      min_n = kAutoBlasMinN;
#endif
  }
  // A request like any other: it goes through the shared count state of the
  // ScopedBlasThreads (smallest live request in effect, the last scope restores
  // the count), so concurrent calls run their OpenBLAS at 1 thread as long as a
  // small-problem call is running (the count is process-global).
  if (min_n > 0 && n > 0 && n < min_n)
    return 1;
  return target;
}
}  // namespace

// The small-problem rule applies to OpenBLAS only (#436 measured OpenBLAS): the
// calling thread's MKL count stays at the budget (MKL lowers its own count for
// small problems, MKL_DYNAMIC).
BudgetScope::AccelerateCallerSingle::AccelerateCallerSingle()
    : token((!tl_in_pool && tl_call_depth == 1) ? accelerate_caller_single_enter() : 0) {}

BudgetScope::AccelerateCallerSingle::~AccelerateCallerSingle() {
  accelerate_caller_restore(token);
}

BudgetScope::BudgetScope(unsigned long long n)
    : blas(scope_blas_threads(n)), mkl(in_pool_worker() ? 0 : mkl_threads_for(budget_total())) {}

void blas_count_fork_prepare() {
  // Function-local statics read on entry to every public call: a fork() made
  // while another thread is initializing one leaves its guard taken in the
  // child, whose first call then blocks forever in __cxa_guard_acquire
  // (observed with MKL, whose first count query initializes MKL for
  // milliseconds: T9 log, section 2.1). Initialize them here, before fork(),
  // waiting for an initialization in progress elsewhere to complete. None of
  // them takes a lock of the library, so this cannot deadlock with the locks
  // below. The MKL ones need T5 (MKL count) and T6 (fork handlers): T9.
  physical_cores();
  initial_blas_threads();
  initial_mkl_threads();
  touch_mkl_entry_points();
  blas_state().m.lock();
}

void blas_count_fork_parent() {
  blas_state().m.unlock();
}

void blas_count_fork_child() {
  // Only the forking thread survives: the scopes of the others never close.
  BlasCountState& s = blas_state();
  s.requests.clear();
  s.saved = s.applied = 0;
  s.calls = 0;
  g_calls.store(0, std::memory_order_relaxed);
  ++s.generation;
  s.m.unlock();
}

}  // namespace detail
}  // namespace libKriging
