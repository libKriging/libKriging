---
description: Fit a libKriging Gaussian-process model to data, choosing the class, kernel, trend, objective and optimizer.
argument-hint: "[data file / description] [language: cpp|python|r|julia|octave|matlab]"
---

Fit a libKriging model. Context / arguments: $ARGUMENTS

1. Read `skills/libkriging/SKILL.md` (bundled with this plugin). Use its §1
   decision tree to pick the class:
   - noise-free or noisy scalar response → `Kriging` (pass `noise="nugget"`
     or a per-observation variance vector if noisy — never `NuggetKriging`
     / `NoiseKriging`).
   - categorical / ordinal / non-linearly-scaled inputs, or a wanted input
     transform → `WarpKriging` (one warp spec per column, §4).
   - single deep joint feature map over all inputs → `MLPKriging`.
   - several outputs per run (scalars, or a curve sampled at q points), all
     observed at the same design points → `MultiOutputKriging` with `Y`
     `n × q` (§1.7): `"pca"` for many correlated outputs / curves,
     `"shared"` for one θ across outputs, `"separable"` for a few outputs
     whose joint covariance matters.
   - n ≳ few thousand → keep `Kriging` (noise-free, nugget or per-observation
     noise, `objective="LL"`: `LOO` / `LMP` with an approximate method need a
     noise-free model; `WarpKriging` / `MLPKriging` only implement
     `method="exact"`) with
     `method="vecchia(m)"` (d ≲ 5, local structure) or `method="nystrom(k)"`
     (higher d) — not `objective="LLVecchia(m)"` / `"LLNystrom(k)"`
     (removed in 2.0, they raise); n ~ 10⁴–10⁶ and partitionable → `NestedKriging`
     (optionally `method="vecchia(m)"` / `"nystrom(k)"` for its common prior).
     An approximate fit keeps no exact factorization: later
     `predict` / `simulate` / `logLikelihood` calls pass the same method.

2. Pick options from §2: `kernel="matern5_2"` and `regmodel="constant"` and
   `objective="LL"` and the class's default `optim` (`"BFGS4"` for
   `Kriging` / `MLPKriging` / `MultiOutputKriging`, `"BFGS"` for `WarpKriging` / `NestedKriging`;
   pass `"BFGS4"` explicitly for a `WarpKriging` with `mlp_joint`); deviate
   only with a stated reason (e.g. `"BFGS10"` for an unstable fit, `"LMP"` for very few
   points, `normalize=True` for very different input scales).

3. Determine the target language from $ARGUMENTS or the surrounding code;
   ask only if there is no signal. Open the matching
   `skills/libkriging/references/<language>.md` for exact call syntax.

4. Check data layout before writing the call: `X` is `n × d` (rows =
   observations), `y` is a plain length-`n` vector (float64 / `Vector{Float64}`
   / `as.numeric(...)`), integer args passed with the language's integer type.
   For `MultiOutputKriging`, `Y` is an `n × q` matrix with the same rows as `X`.

5. Emit the fit call. If the data is available and the binding is built,
   run it and report: chosen class + options (with rationale), fitted
   hyperparameters (`theta`, `sigma2`, `beta`, nugget/noise), the method
   (`method()`), and the objective value (`logLikelihood()` /
   `leaveOneOut()` / `logMargPost()`; `logLikelihood(method=...)` after a
   Vecchia / Nystrom fit).
   State plainly if anything failed or was skipped.
