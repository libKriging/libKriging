# `method="iterative"`: implementation and performance notes

Companion of [Iterative.md](../math/Iterative.md), which describes the method.
These notes keep the measurements behind the fixed settings and the CPU / GPU
execution paths. GPU build options: [AllCMakeOptions.md](AllCMakeOptions.md#gpu-backends).
Rank, probes and Lanczos steps: [bench/iterative/README.md](../../bench/iterative/README.md).

## Fixed settings

- **CG tolerance**: the relative-residual tolerance of the solves of the
  likelihood is `1e-4`. It is deliberately loose, and it is loose for the same reason GPyTorch's
  `cg_tolerance` is: the log-determinant it sits next to is a *stochastic*
  SLQ estimate carrying a percent-level bias, so the linear solves are not
  the accuracy-limiting step. Measured at `n = 4000`, `d = 4`,
  `matern5_2`, θ = 0.15 (H100, CUDA backend):

  | `cg_tol` | CG iterations (30 probes) | evaluation | `|ll−ll_exact|/|ll_exact|` |
  |---|--:|--:|--:|
  | `1e-8` | 6550 | 0.94 s | 6.6e-03 |
  | `1e-6` | — | 0.66 s | 6.6e-03 |
  | `1e-4` (used) | ~100 | 0.40 s | 6.6e-03 |
  | `1e-2` | — | 0.22 s | 4.2e-03 |

  i.e. eight orders of magnitude of extra residual accuracy buy nothing at
  all in the returned log-likelihood, and cost 2.3x in time.
- **Cost of the probe solve**: the `[F|y]` solve and the gradient's
  Hutchinson-probe solve (`W = R⁻¹·probes`) share this tolerance but not
  their iteration counts:
  CG iterations-to-tolerance depend on the right-hand side's
  spectral content, not just `cond(R)`. `F`/`y` are smooth and project
  mostly onto `R`'s dominant eigenmodes; the isotropic Rademacher probes
  don't, and this gap widens as `R` gets more ill-conditioned (fixed θ,
  growing `n` in a fixed-volume domain). Measured on an H100, `d=4`,
  `matern5_2`, θ=0.15, `cg_tol=1e-4`:

  | `n` | `[F\|y]` CG iterations | probe-solve CG iterations |
  |--:|--:|--:|
  | 2000 | 180 | 900 |
  | 4000 | 400 (×2.2) | 2270 (×2.5) |
  | 8000 | 1100 (×2.75) | 13470 (×5.9) |

  so at `n=8000` the probe solve alone dominates the evaluation's wall
  time without a preconditioner.
- **Why Lanczos runs apart from the CG**: the quadrature could be read off the
  CG coefficients (mBCG), without extra products. Not done: the periodic
  restarts of the CG break the reconstruction. See
  [MBCGLogDet.md](../math/MBCGLogDet.md).

## Execution paths

- **Dense fast path (CPU)**: strictly matrix-free (R never stored) is the
  fallback, not the only mode. For a *separable* kernel — `gauss`, `exp`,
  `matern3_2`, `matern5_2`, i.e. `Cov(dx,θ) = exp(-Σₖ sₖ(|dxₖ|/θₖ))` — and
  an `n` whose dense `n×n` `R` (plus the `d` `∂R/∂θₖ` blocks when a
  gradient is wanted) fits a memory budget (`LinearAlgebra::set_iterative_dense_max_mb`,
  default 6144; `0` forces matrix-free), `_logLikelihoodIterative`
  materializes `R` **once** with an inlined, OpenMP-parallel symmetric
  build and then runs every CG iteration / Lanczos step as a BLAS-3
  `R·V`. The dozens-to-hundreds of transcendental covariance sweeps a
  single objective+gradient evaluation would otherwise do collapse to
  one; results are unchanged to the SLQ/Hutchinson noise floor (only the
  matvec summation order differs). This is the regime the iterative path
  targets anyway — `n` large enough that a *resident* Cholesky factor is
  the problem, not `O(n²)` scratch that a dense fit would also allocate.
  Non-separable kernels and `n` past the budget stay on the matrix-free
  loops.
- **Dense fast path (CUDA)**: the same idea, independently, on the device
  side. `LinearAlgebraCuda::conjugateGradient`/`rmulBatched`/`dRmulBatched`
  materialize `R` (or the `dR/dtheta_k` blocks) ONCE per call with a
  dedicated `build_cov_kernel` — one CUDA thread per `(i,j)` pair, no
  symmetry trick needed since GPU parallelism is cheap — then every matvec
  is a single `cublasDgemm` against it, instead of the hand-written
  `rmul_batched_kernel`/`drmul_batched_kernel` recomputing every
  transcendental on every CG iteration / Lanczos step. Governed by its own
  memory budget, `Gpu::set_dense_max_mb` (default 4096 MiB,
  independent of the CPU path's host-RAM budget). This is what actually
  makes the GPU faster than the CPU dense path at moderate-to-large `n` --
  before it, `libKriging-Iterative-CUDA` was *slower* than
  `libKriging-Iterative-OpenMP` (dense) at every `n` in `bench/gpu`'s
  sweep, because the hand-written CUDA kernel paid the same
  recompute-every-iteration cost the CPU path used to. Measured ~25x
  faster at `n=2000`, ~114x at `n=4000` (results unchanged to the SLQ
  noise floor); `dRmulBatched`'s per-`k` `cublasDgemm` writes straight
  into its interleaved output slot via a `ldc = dimX*n` leading dimension,
  no extra scatter kernel. The `cublasDgemm` call is fp64 throughout, same
  as everything else here by default — the dominant matvec is also where
  a **TF32/fp32 matvec + fp64 residual correction** (mixed-precision CG,
  using the existing 50-iteration exact-residual restart as the
  correction step) can help further, at the cost of actually changing
  the numerics rather than just how they're computed (unlike every fast
  path above, which is bit-identical-to-noise-floor by construction).
  Implemented as an **opt-in** setting, `Gpu::set_mixed_precision`
  (default off, nothing above changes unless it's
  set): ~5x faster on an L40S (fp64-throttled relative to TF32), only
  ~1.1x on an H100 (fp64 there isn't nearly as throttled), at the
  CG tolerance of the fit (`1e-4`) — but
  it degrades much faster than plain fp64 at a tight tolerance (`1e-6`
  and below), a real accuracy floor from TF32's reduced mantissa that
  the periodic restart correction can't fully compensate for. See
  `CHANGELOG.md` for the measurements.
- **Column compaction in the batched CG**: a column that has already
  converged still rode along in every subsequent iteration's matvec
  until this was fixed — it now drops out at the next periodic restart
  instead (same `restart_every=50` checkpoint), gathering the survivors
  to the front of their buffers and scattering finished columns' values
  into the output. ~7.4x on the matrix-free path (large `n`, many
  right-hand-side columns converging at different rates — the probe
  solve above, or `predict(..., method="iterative")`'s hundreds of test points); no
  effect on the dense fast path (its matvec is memory-bandwidth-bound
  on `R` itself, not on the column count). See `CHANGELOG.md`.
- **CUDA batched CG scalar/vector kernels stay hand-written, not cuBLAS**:
  `lk_cuda_batched_dot/axpy/update_p_launch` are custom kernels, not
  `cublasDdot`/`cublasDaxpy` — tried once before (see the git history this
  project's own `CMakeLists.txt` comment references) and reverted, because
  looping ncols separate per-column cuBLAS calls paid ncols launches for
  BLAS-1-sized work. With the dense fast path's `dgemm` now the dominant
  O(n²·ncols) cost per iteration, these three are O(n·ncols) — well under
  1% of an iteration at the `n` this sweep covers — so there is no case
  for revisiting that decision.
