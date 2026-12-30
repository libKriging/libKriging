---
description: Draw conditional sample paths from a fitted libKriging model at new input points.
argument-hint: "[model var] [new-points source] [nsim] [seed]"
---

Simulate sample paths from a fitted libKriging model. Context / arguments: $ARGUMENTS

1. Identify the fitted model, the points `Xnew` (`n × d`, same `d` as
   training `X`), and `nsim` / `seed`. Simulation is **conditional on the
   training data by default** — the paths interpolate the observed points
   (exactly for noise-free `Kriging`, up to the noise/nugget otherwise).

2. Open `skills/libkriging/references/<language>.md` for the exact
   `simulate` signature. Pass `nsim` and `seed` as integers: in
   Octave/MATLAB `int32(...)` or a plain double holding an integer value
   (`10`, not `10.5`; releases before 2.0.0-rc5 accepted `int32(...)` only,
   so keep it for code that must run on them); in Julia an `Int` (a `Float64`
   such as `10.0` raises a `MethodError`). For a `Kriging` with
   `noise="nugget"`, the paths are those of the noisy response by default,
   with every method; pass `with_noise=False` (R `FALSE`, Julia `false`) for
   the latent process (Octave: `with_nugget`, the argument after `X`). For `Kriging`,
   the method is explicit: `method="exact"` (default); after a
   `method="nystrom(k)"` fit pass `method="nystrom"`, after a
   `method="vecchia(m)"` fit `method="vecchia"`
   (`"vecchia(m)"`, sequential local conditioning, also usable after any
   fit for many points) — no `will_update` with the approximate methods.

3. Result is `npred × nsim` in every binding (one row per point of `Xnew`,
   one column per path); `MultiOutputKriging` returns an `npred × q × nsim`
   array (one slice per joint draw of all outputs). For a smooth path picture, use a dense ordered `Xnew`.

4. Report the result shape and a summary (per-point mean and an empirical
   band across paths). If the user then wants to condition on further
   points, point them at `/libkriging:update` rather than re-fitting.
