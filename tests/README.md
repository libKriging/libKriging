# libKriging test suite

All tests live in `tests/`. Build targets follow the same name as the source file
(minus `.cpp`). Most use [Catch2 v2](https://github.com/catchorg/Catch2/tree/v2.x);
a few older ones use plain assertions.

## Building tests

```bash
# Build the library and ALL test binaries
cmake --build build --target all_test_binaries

# Or build a single test binary
cmake --build build --target <TestName>
```

## Running tests

```bash
# Run all registered tests via CTest (from the build directory)
cd build && ctest --output-on-failure

# Run a specific test binary directly (verbose)
export LD_LIBRARY_PATH=build/installed/lib:$LD_LIBRARY_PATH
build/tests/<TestName>

# Filter by Catch2 tag
build/tests/<TestName> [<tag>]

# List test cases without running
build/tests/<TestName> --list-tests
```

Tests tagged `[intensive]` are skipped in CI (`GITHUB_ACTIONS=true`) because they
take too long. Run them locally by omitting the tag filter.

---

## Writing a test

**A test of a fit checks a value, not only a sign or a dimension.** `CHECK(k.nugget() >= 0)` or
`CHECK(grad.n_elem == 3)` pass whatever the fit returns. Compare with something that does not come from the code under
test: a direct formula, finite differences, a direct search of the optimum, a value of another package. A new option of
`Kriging` (noise, fixed parameter, objective, method, `update`) is added to the matrix of `KrigingConsistencyTest`.

---

## Consistency tests

`KrigingConsistencyTest` runs the combinations of noise (none, nugget, heterogeneous), `sigma2` and nugget estimated or
fixed, objective (LL, LOO, LMP), method (`exact`, `vecchia`, `nystrom`, the last two with every point), `optim`, `theta`
estimated or fixed, `normalize`, and fit / `update(refit = false)` / `update(refit = true)`:

1. the model is the one of its returned parameters: predict, simulate, `logLikelihood`, save / load, against dense
   formulas and against a model rebuilt with these parameters fixed;
2. values of LL, LOO and LMP against dense formulas, gradients (alpha or sigma2 included) against finite differences;
3. a BFGS fit is as good as a direct search of the dense criterion, and depends on `y`;
4. `vecchia(n-1)` and `nystrom(n)` give the exact method;
5. unsupported combinations and invalid arguments raise an explicit error and leave the model unchanged.

Expected relations, from `docs/math/`:

| Case | Relation |
|------|----------|
| `sigma2` estimated, no fixed nugget | `sigma2 + nugget` = S²/n; S²/(n-p) after a LMP fit (`optim` other than `"none"`) |
| `sigma2` estimated, nugget fixed | `sigma2 = nugget * alpha / (1 - alpha)` |
| `sigma2` fixed, nugget estimated | `nugget = sigma2 * (1 - alpha) / alpha` |
| both fixed | `alpha = sigma2 / (sigma2 + nugget)` |
| heterogeneous noise | `sigma2` is a parameter of the likelihood, never S²/n |
| variance of `predict` | universal kriging (`exact`), simple kriging (`vecchia`, `nystrom`) |
| LMP, `sigma2` estimated, no fixed nugget | variance of `predict` times (n-p)/(n-p-2) (Student); not `simulate` |
| `update(refit = false)` | `theta` and `alpha` kept, `sigma2` estimated again as above |

`ctest` runs a subset (1 to 2 s, for the Debug, Windows, macOS and valgrind jobs). The whole matrix (20 000 comparisons)
runs in the workflow `consistency.yml`, with a table of the largest gaps in the job summary. Locally:

```bash
ctest -L consistency                                        # subset
mkdir report
LK_CONSISTENCY=full LK_CONSISTENCY_REPORT=report build/tests/KrigingConsistencyTest
```

**Known defects.** `known_defects()` lists the defects that these tests found and that are not fixed. Its cases have to
fail: the pull request that fixes a defect removes its entry, otherwise the test fails with "no longer seen". It is not a
place for a tolerance problem. Tolerances are set from the measured gaps, given next to them, never from a failure.

**Not covered**: `simulate` with `will_update` and `update_simulate`, derivatives of `predict`, `subsetOfData`, `beta`
fixed, approximate methods with fewer points than n, `WarpKriging` and `NestedKriging` beyond a noise-free model
equivalent to a plain one, `MLPKriging`.

---

## Test files

### Infrastructure

| File | Description |
|------|-------------|
| `catch2_unit_test.cpp` | Sanity-check that the Catch2 framework itself works |
| `KSTestValidation.cpp` | Validates the KS-test helper used in simulate tests |
| `ks_test.hpp` | Two-sample Kolmogorov–Smirnov test utility (header-only) |
| `GetVersion.cpp` | Checks that the compiled version string is retrievable |

### LinearAlgebra

| File | Description |
|------|-------------|
| `LinearAlgebraTest.cpp` | Unit tests for `LinearAlgebra` helpers (solve, chol, inv, …) |

### Kriging (standard, no nugget/noise)

| File | Tags | Description |
|------|------|-------------|
| `KrigingTest.cpp` | — | Basic fit / predict smoke test |
| `KrigingFitTest.cpp` | `[fit]` | Correctness of log-likelihood and parameter bounds |
| `KrigingLogLikTest.cpp` | `[loglik]` | Gradient correctness (vs finite differences) |
| `KrigingPredictTest.cpp` | `[predict]` | Mean and variance against reference values |
| `KrigingSimulateTest.cpp` | `[simulate]` | Simulate output statistics vs predict |
| `KrigingUpdateTest.cpp` | `[update]` | Update data point by point |
| `KrigingUpdateSimulateTest.cpp` | `[update_simulate]` | `update_simulate` ≡ update-then-simulate |
| `KrigingWarmRestartTest.cpp` | `[warm_restart]` | Warm restart (re-use previous optimum) |
| `KrigingLeaveOneOutTest.cpp` | `[loo]` | Leave-one-out cross-validation |
| `unstableLLTest.cpp` | — | Numerical stability of log-likelihood near singularity |

### Kriging, consistency between options

| File | Tags | Description |
|------|------|-------------|
| `KrigingConsistencyTest.cpp` | `[consistency]` | Same model, criterion and optimum whatever the combination of options (see below) |
| `KrigingReferenceTest.cpp` | `[consistency]` | The dense formulas of these tests, and the library, against DiceKriging and RobustGaSP |
| `consistency_utils.hpp` | | Design, dense formulas, cases, report (header-only) |
| `consistency_known_defects.hpp` | | Defects found by these tests and not fixed yet |
| `references/consistency/` | | Frozen values, the R script that computes them, versions of the packages |

### NuggetKriging

| File | Tags | Description |
|------|------|-------------|
| `NuggetKrigingTest.cpp` | — | Smoke tests |
| `NuggetKrigingFitTest.cpp` | `[fit]` | Log-likelihood and gradient |
| `NuggetKrigingLogLikTest.cpp` | `[loglik]` | Gradient vs FD |
| `NuggetKrigingPredictTest.cpp` | `[predict]` | Predict correctness |
| `NuggetKrigingSimulateTest.cpp` | `[simulate]` | Simulate distribution |
| `NuggetKrigingUpdateTest.cpp` | `[update]` | Data update |
| `NuggetKrigingUpdateSimulateTest.cpp` | `[update_simulate]` | `update_simulate` correctness |

### NoiseKriging

| File | Tags | Description |
|------|------|-------------|
| `NoiseKrigingTest.cpp` | — | Smoke tests |
| `NoiseKrigingFitTest.cpp` | `[fit]` | Fit correctness |
| `NoiseKrigingLogLikTest.cpp` | `[loglik]` | Gradient vs FD |
| `NoiseKrigingPredictTest.cpp` | `[predict]` | Predict correctness |
| `NoiseKrigingSimulateTest.cpp` | `[simulate]` | Simulate distribution |
| `NoiseKrigingUpdateTest.cpp` | `[update]` | Data update |
| `NoiseKrigingUpdateSimulateTest.cpp` | `[update_simulate]` | `update_simulate` correctness |

### WarpKriging

| File | Tags | Description |
|------|------|-------------|
| `WarpKrigingTest.cpp` | — | Smoke tests (fit, predict, simulate, update) for all warp types |
| `WarpKrigingUpdateSimulateTest.cpp` | `[update_simulate][warpkriging]` | `update_simulate` vs update-then-simulate for `none` and `affine` warpings |
| `WarpKrigingPerWarpTest.cpp` | `[predict][simulate][derivative][fd][loglik][gradient][update][update_simulate][warpkriging]` | Per-warping 1-D correctness tests (see below) |

#### WarpKrigingPerWarpTest

Exercises **7 warp types** (`none`, `affine`, `boxcox`, `kumaraswamy`, `knots(3)`,
`neural_mono`, `mlp(8,1,selu)`) on a 1-D sin function with 15 equispaced training
points. Four test cases are run for every warp type:

1. **predict vs simulate** `[predict][simulate]`  
   Fits the model and draws 2 000 conditional simulations. Checks that the empirical
   mean and standard deviation at 6 test points match the analytical `predict()`
   values to within 4 standard errors (mean) and 25 % relative tolerance (stdev).

2. **predict derivative vs finite differences** `[predict][derivative][fd]`  
   Verifies `predict(..., return_deriv=true)` mean and stdev gradients against
   central finite differences (h = 1 × 10⁻⁵) at 5 test points, using a mixed
   tolerance of `max(0.02, 0.10 × |value|)`.

3. **update+simulate vs update_simulate** `[update][simulate][update_simulate]`  
   Compares two code paths that must produce statistically identical results:
   - **Path A**: `fit` → `simulate(will_update=true)` → `update_simulate(y_new, X_new)`
   - **Path B**: `fit` → `update(y_new, X_new, refit=false)` → `simulate(same seed)`  
   A two-sample KS test is applied at each of 8 simulation points (α = 10⁻⁶).
   At most 1 marginal failure out of 8 is allowed.

4. **log-likelihood gradient vs finite differences** `[loglik][gradient][fd]`  
   Evaluates `logLikelihoodFun(theta, return_grad=true)` at the fitted theta and
   checks every component of the analytical gradient against central finite
   differences (h = 1 × 10⁻⁵), using a mixed tolerance of
   `max(0.001, 0.01 × |value|)` (1 % relative).

### MLPKriging

| File | Tags | Description |
|------|------|-------------|
| `MLPKrigingTest.cpp` | — | Smoke tests for MLP-kernel Kriging |
| `MLPKrigingUpdateSimulateTest.cpp` | `[update_simulate]` | `update_simulate` correctness |
