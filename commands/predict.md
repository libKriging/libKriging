---
description: Predict mean and uncertainty from a fitted libKriging model at new input points.
argument-hint: "[model var] [new-points source] [need: stdev|cov|deriv]"
---

Predict with a fitted libKriging model. Context / arguments: $ARGUMENTS

1. Identify the fitted model object and the new inputs `Xnew`. `Xnew` must
   be `n × d` with the **same `d`** (and same column meaning) as the
   training `X` — never a `d × n` layout.

2. Open the matching `skills/libkriging/references/<language>.md` for the
   exact `predict` signature. Choose what to compute:
   - pointwise mean + `stdev` → the default (`return_stdev=True`).
   - joint predictive covariance across `Xnew` (e.g. for consistent
     multi-point uncertainty or downstream sampling) → also `return_cov=True`.
     Do not request the full covariance for large `Xnew` unless it is needed.
   - gradient of mean / stdev w.r.t. inputs (sensitivity, gradient-based
     optimization) → `return_deriv=True`.
   - `Kriging` method, always explicit (never inferred from the fit):
     `method="exact"` (default) needs an exact fit; after a
     `method="nystrom(k)"` fit pass `method="nystrom"`, after a
     `method="vecchia(m)"` fit `method="vecchia"` (or pass `model.method()`
     as is) — `"exact"` raises there. If the joint covariance or derivatives
     are needed after an approximate fit, refit exactly with `optim="none"`
     at the fitted `theta`. `"vecchia"` / `"vecchia(m)"` (local predictor, any fit)
     also suits very many prediction points. The approximate methods give
     mean / stdev only (no `return_cov` / `return_deriv`).

3. Mind the return shape: in Python `predict()` of `Kriging` / `WarpKriging` /
   `MLPKriging` always returns the fixed 5-tuple
   `(mean, stdev, cov, mean_deriv, stdev_deriv)` — the flags only decide which
   entries are filled, not the arity — with 1-D `mean` / `stdev` of shape
   `(n,)`; `NestedKriging.predict()` returns `(mean, stdev)`. R/Julia/Octave-MATLAB
   return the analogous named fields per their reference file.
   `MultiOutputKriging` returns `(mean, stdev, cov, mean_deriv)` with `mean`
   and `stdev` `npred × q`, `cov` `(npred·q) × (npred·q)` over `vec(Y)` and
   `mean_deriv` `npred × d × q`.

4. Report mean ± stdev (and cov/deriv if requested). Flag any `Xnew` rows
   outside the training design's per-column range: Kriging reverts toward
   the trend with inflating variance there — the prediction is valid but
   an extrapolation, call it out.
