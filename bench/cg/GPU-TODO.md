# TODO: benchmark of `method="cg"` on machines with a GPU

For one Claude Code session per machine, run **on that machine** (not in a cloud
container without GPU). Self-contained: no other conversation is needed.
Starting prompt:

> Follow bench/cg/GPU-TODO.md of libKriging, branch GPU, on this machine. Label: `<label>`.

`<label>`: GPU model and backend, e.g. `a100-cuda`, `mi210-hip`, `m2max-metal`. No host,
user or organization name: the results are public.

## Why

No GPU kernel is compiled or run by the CI of the project. The GPU figures of
[CGPerformance.md](../../docs/dev/CGPerformance.md) predate the changes to the default path
(preconditioner always on, whitened solves), so they do not describe today's `"cg"`.

Questions to answer, in this order:

1. Does the GPU give the numbers of the CPU?
2. Is `gpu:cg` (the default) faster than `cpu:cg`, and from which n?
3. Is it faster than `cpu:exact`, and from which n? Otherwise, up to which n does `cpu:exact` fit in memory?
4. Does `gpu:cg(0)`, which keeps all its iterations on the device, beat `gpu:cg`? At what loss of accuracy?

What the code does today, to read the results:

| Mode | On the GPU | On the host |
|---|---|---|
| `cg`, `cg(rank)`, rank > 0 | products R·V and dR·V | preconditioner, CG and Lanczos recurrences: one host-device round trip per iteration |
| `cg(0)` | whole CG solves; whole Lanczos (not SYCL) | assembly of the result |
| `cg`, Metal | nothing: single precision is excluded with a preconditioner, the **CPU** runs although the backend column says `metal` | everything |

## Rules

- Work on a new branch `gpu-bench/<label>` from `origin/GPU`. Commit results there. Ask the user
  before the first push. Never push to `GPU`, `master` or `main`, never force-push, no pull request.
- `AGENTS.md` applies. Do not change `src/` to make a benchmark pass: a defect is a result, to report
  with its command and output. Minimal fixes to *build* go in a separate commit.
- Ask before installing drivers, toolkits or system packages, and before stopping any process.
- Nothing else running on the CPU or the GPU during the measures; laptop on mains power.
- Report what was not run, and why. No extrapolated figure.

## 1. Machine and build

- [ ] `nvidia-smi` / `rocm-smi` / `sycl-ls` / `system_profiler SPDisplaysDataType`: GPU seen, idle, free memory noted
- [ ] Clone and build, with the backend forced (`AUTO` would silently fall back to the CPU):

```bash
git clone --recurse-submodules --branch GPU https://github.com/libKriging/libKriging.git && cd libKriging
git checkout -b gpu-bench/<label>
# one of ENABLE_CUDA_CG, ENABLE_HIP_CG, ENABLE_SYCL_CG, ENABLE_METAL_CG
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA_CG=ON \
  -DENABLE_PYTHON_BINDING=OFF -DENABLE_OCTAVE_BINDING=OFF -DENABLE_JULIA_BINDING=OFF
cmake --build build-gpu --parallel 8
```

  Requirements and compiler options (`CMAKE_CUDA_HOST_COMPILER`, `CMAKE_HIP_ARCHITECTURES`,
  `-DCMAKE_CXX_COMPILER=icpx`, `METAL_CPP_DIR`): [AllCMakeOptions.md](../../docs/dev/AllCMakeOptions.md#gpu-backends).
  SYCL has never been built by the project: a failure to compile is an expected and useful result.
- [ ] The host BLAS is a fast one (OpenBLAS, MKL, Accelerate), not the reference BLAS: see the
  CMake output. Otherwise `cpu:exact` is meaningless.
- [ ] `BIN=build-gpu/bench/bench-cg-gpu; R=bench/cg/gpu/<label>; mkdir -p $R`
- [ ] `python3 bench/cg/gpu_bench.py info --bin $BIN > $R/info.json`: `active_backend` is the one
  expected. `none`: stop here and find out why. No serial number or user name in the file.

## 2. Validity (before any timing)

- [ ] `ctest --test-dir build-gpu -R 'CG|cg|LinearAlgebra|Settings' --output-on-failure` (GPU active by default)
- [ ] `$BIN check quick`, then `$BIN check | tee $R/check.txt`: CPU and GPU with the same probes, 4 kernels,
  `cg` and `cg(0)`, dense and matrix-free. Thresholds: log-likelihood 1e-3 and gradient 1e-2
  (relative; the solves stop at 1e-4), predicted mean and standard deviation 1e-4 (in units of sd(y)).

Known before starting, to confirm or refute:

- CPU and GPU solve the same system, R + J I (J: `LinearAlgebra::set_chol_jitter`). Checked with the HIP host code and a
  CPU emulation of its kernels (CUDA compiled only, SYCL and Metal not built): the kernels themselves were never run since.
- `check` runs `cg(0)` with a nugget of 1e-3: with the default one it does not converge on these matrices,
  on the CPU either, and CPU and GPU then differ by more than the thresholds.
- `ll - ll_exact` is the error of the log-likelihood at the same theta and the same jitter (`gauss` 1e-9, `matern5_2`
  1e-10; `matern3_2` and `exp`: 1e-10 for `cg`, 0 for the exact method).
- Metal (single precision) is unlikely to meet the thresholds of `predict` (solved to 1e-8).

A `FAIL` with `cg` (preconditioned): timings of that backend are worthless until explained. Report it first.

## 3. Measures

Each run is a process; `n` grows until a mode reaches the timeout. An interrupted sweep resumes with
the same command. Start with the small grid, read it, then launch the full one.

- [ ] Small grid: `python3 bench/cg/gpu_bench.py eval $R/small.csv --bin $BIN --n 1000 4000 --d 5 --timeout 120`
- [ ] Evaluation (the cost of each BFGS step):
  `python3 bench/cg/gpu_bench.py eval $R/eval.csv --bin $BIN --timeout 300`
- [ ] Prediction: `python3 bench/cg/gpu_bench.py predict $R/predict.csv --bin $BIN --timeout 300`
- [ ] Full fit: `python3 bench/cg/gpu_bench.py fit $R/fit.csv --bin $BIN --timeout 900`
- [ ] Dense against matrix-free, one d:
  `python3 bench/cg/gpu_bench.py eval $R/free.csv --bin $BIN --d 5 --modes gpu:cg gpu:cg:free "gpu:cg(0)" "gpu:cg(0):free" --timeout 300`
- [ ] CUDA only, mixed precision:
  `python3 bench/cg/gpu_bench.py eval $R/mixed.csv --bin $BIN --d 5 --modes gpu:cg gpu:cg:mixed "gpu:cg(0)" "gpu:cg(0):mixed" --timeout 300`
- [ ] If a GPU mode is the fastest at the largest n reached: the other kernels at that n and the one before
  (`--cov gauss matern3_2 exp`), and a second seed (`--seed 2`)

Metal: use `"gpu:cg(0)"` only, `gpu:cg` runs on the CPU.

Memory: the dense R takes 8n² bytes (n = 16000: 2.0 GB, n = 32000: 8.2 GB), plus d blocks of that size for
the gradient. Beyond 4096 MiB (GPU) or 6144 MiB (CPU) the library goes matrix-free, much slower:
a jump in the curves at these sizes is the budget, not the hardware. CPU and GPU do not have the same budget.

Reading the columns: `t_fit` of `eval` and `predict` includes the start of the GPU; `t_ll`, `t_grad` are medians of 3;
`warnings` counts the messages of non-convergence (one per fit or prediction, one per evaluation outside a fit); `ll - ll_exact` is the error of the
log-likelihood at the same theta; `gpu_mem_mb`, `gpu_util` (NVIDIA only) are those of the whole machine.
A low `gpu_util` with `gpu:cg` points to the host part and the round trips.

## 4. Concurrency

`BFGS10` runs its starts in parallel threads on the CPU. With a GPU the library runs them one after the other, and a lock
covers the evaluations and predictions of concurrent user threads (one cache of R per backend). To confirm on a real device.

- [ ] Write a small program from `bench/bench-cg-gpu.cpp` (not committed in `bench/CMakeLists.txt`): `Gpu` on,
  n = 1000, d = 2, `"cg(0)"`, then `"cg"`, optim `"BFGS8"`, 5 times each; compare `theta` and the log-likelihood with
  `Parallel::set_thread_pool_size(1)`; then 4 user threads (`std::thread`), each fitting its own model with `"BFGS"`. Report crashes, different results, and the output of `nvidia-smi` or `dmesg`.
- [ ] Peak GPU memory during this run against a single start.

## 5. Report

- [ ] `$R/README.md`, one page: machine (GPU, memory, CPU, cores, BLAS, driver), commit, then the four answers, each
  with its figures; one table `n × mode` of `t_grad` at d = 5 and one of `t_fit`; failures of section 2;
  section 4; what was not run.
- [ ] State separately what is measured and what is supposed. A GPU slower than the CPU is a valid answer.
- [ ] Commit `$R/` (info.json, check.txt, CSV, README.md) with `git add -f $R`: `.gitignore` excludes `*.csv`. Nothing from `build-gpu/`. Ask the user before pushing the branch.

## Machines

One line per machine, to fill when the results are merged.

| Label | Backend | Status |
|---|---|---|
| | CUDA | to do |
| | HIP | to do |
| | SYCL | to do |
| | Metal | to do |
