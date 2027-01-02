# The `objective="LMP"` fitting criterion (log-marginal-posterior)

## Idea

Maximizing the plain concentrated likelihood (`objective="LL"`, see
[Kriging.md](Kriging.md)) can occasionally drive θ into
numerically-degenerate regions — a length-scale θₖ → 0 (the
correlation matrix collapses towards the identity, effectively
treating every point as unrelated noise) or θₖ → ∞ (the correlation
matrix collapses towards an all-ones matrix, effectively fitting a
pure linear trend) — especially with few observations, where the
likelihood surface can be nearly flat in those directions. `"LMP"`
(RobustGaSP's default; Gu, Wang & Berger, 2018) fixes this by
maximizing a *log-marginal-posterior* instead: the ordinary marginal
likelihood plus a "jointly robust" reference prior on θ that penalizes
both degenerate extremes, without requiring the user to supply any
prior hyperparameters — the ones used are set automatically from `n`
and `d`.

```r
k <- Kriging(y, X, kernel = "matern5_2", objective = "LMP")
```

## Mathematical description

### Marginal likelihood (β integrated out, not just plugged in)

Unlike `"LL"`, which *profiles* β (plugs in its GLS estimate β̂(θ) into
the likelihood), `"LMP"` uses the proper Bayesian marginal likelihood
with a flat (improper, non-informative) prior on β integrated out
analytically — the same quantity used in REML. With `R(θ)=LLᵀ` and
`X_Rinv_X = Xᵀ R⁻¹ X = L_X L_Xᵀ`:

  S² = yᵀR⁻¹y − yᵀR⁻¹X (XᵀR⁻¹X)⁻¹ XᵀR⁻¹y
  log p(y | θ) = −Σ log(diag L) − Σ log(diag L_X) − (n−p)/2 · log(S²/(n−p))

The extra `−Σ log(diag L_X)` term (absent from the plain `"LL"`
objective) is the log-determinant of the Fisher information for β —
it is what makes this a genuine marginal likelihood (β's own
uncertainty is accounted for) rather than a profile likelihood.

### Jointly robust reference prior

θ is reparametrized through a per-dimension characteristic length
`CLₖ = (max(Xₖ) − min(Xₖ)) / n^{1/d}` (the typical inter-point spacing
along dimension k, for a space-filling design), and

  t(θ) = Σₖ CLₖ/θₖ  (+ nugget_ratio, if `noise_model="nugget"` — see below)
  log p_prior(θ) = a·log(t) − b·t,   with defaults a = 0.2,  b = (a+d) / n^{1/d}

This is the "jointly robust prior" of Gu, Wang & Berger (2018): it
behaves like `t^a·e^{−bt}` — a Gamma-shaped density in `t = Σ CLₖ/θₖ`
— which vanishes both as `t→0` (θ→∞, over-smooth/degenerate towards a
pure trend) and as `t→∞` (θ→0, degenerate towards treating all points
as uncorrelated), with `a`, `b` chosen automatically from `n` and `d`
so no user tuning is required.

### Combined objective and nugget coupling

  LMP(θ) = log p(y | θ) + log p_prior(θ)

optimized exactly like `"LL"` (L-BFGS-B on θ, analytic gradient). With `noise_model="nugget"` (see
[Noise.md](Noise.md)), the nugget ratio `(1−α)/α` (α =
σ²/(σ²+nugget)) is folded additively into `t`, so the same reference
prior simultaneously discourages a degenerate θ *and* a degenerate
nugget-to-signal ratio — one prior term regularizes both.

### σ² or nugget fixed

`S²/(n−p)` comes from σ² being integrated out with the prior 1/σ².
When a variance is fixed, the scale V of `R` is known given α: V = σ²
(no nugget), σ²/α (σ² fixed), τ²/(1−α) (nugget τ² fixed) or σ²+τ² (both
fixed, α = σ²/(σ²+τ²) is then not a parameter). Only β is integrated out:

  log p(y | θ, α) = −Σ log(diag L) − Σ log(diag L_X) − (n−p)/2 · log V − S²/(2V) + const

This is the Gaussian restricted likelihood (Harville, 1977). RobustGaSP
has no such option. The constant, (n−p)/2 · (1 − log(n−p)), makes it equal
to the formula above at V = S²/(n−p), its maximum in V; it has no effect on
the fit. The prior on (θ, nugget ratio) is unchanged: conditioning
p_prior/σ² on either σ² or τ² = ratio·σ² gives p_prior again, up to a
constant.

`predict` multiplies the variance by (n−p)/(n−p−2), the variance of the
Student distribution obtained by integrating σ² out, only when σ² is
estimated without a fixed nugget. `sigma2()` and `nugget()` do not include
this factor: their sum is S²/(n−p).

With a heterogeneous noise, LMP is not a fit objective, but `logMargPost`
can be evaluated: R depends on σ², so V = σ² is a parameter there too
(`logMargPostFun` at `[theta]` or `[theta, sigma2]`).

### Approximate versions (`method="vecchia(m)"` / `"nystrom(k)"`)

With an approximate fit method (noise-free models only: on a nugget /
heterogeneous-noise model, the fit and every approximate evaluation —
`leaveOneOut("vecchia")`, `logMargPostNystromFun`, … — raise), the same
formula is evaluated with the approximate correlation matrix R̃ and its
precision P = R̃⁻¹:

  LMP(θ) = −½ log det R̃ − ½ log det(FᵀPF) − (n−p)/2 · log(S²) + log p_prior(θ)
  S² = (y − Fβ̂)ᵀ P (y − Fβ̂),  β̂ = (FᵀPF)⁻¹FᵀPy

(with σ² fixed, the last-but-one term is −(n−p)/2 · log σ² − S²/(2σ²) + const,
as in the exact objective).

- **Vecchia**: P = BᵀD⁻¹B (B unit lower triangular, D = diag(vᵢ) the
  conditional variances, see [Vecchia.md](Vecchia.md)), so
  log det R̃ = Σᵢ log vᵢ, and every product by P costs O(n m).
- **Nystrom**: R̃ = UUᵀ + diag(D); P and log det R̃ through the block
  Cholesky factorization of [Nystrom.md](Nystrom.md#numerical-factorization)
  (landmark rows first), O(n k²).

The gradient is analytic (FD-verified in
`tests/KrigingApproxObjectivesTest.cpp`): with r = y − Fβ̂, A = FᵀPF and
∂ₖP the derivative of P along θₖ,

  ∂LMP/∂θₖ = −½ ∂ₖ log det R̃ − ½ tr(A⁻¹ Fᵀ∂ₖP F) − (n−p)/2 · rᵀ∂ₖP r / S² + ∂ₖ log p_prior

(with σ² fixed, (n−p)/S² becomes 1/σ²; β̂'s own dependence on θ drops out: S² is minimal in β at β̂), where
∂ₖ log det R̃ = Σᵢ ∂vᵢ/vᵢ (Vecchia) or tr(P ∂R̂) (Nystrom), and the
bilinear forms in ∂ₖP are those of the approximate LOO gradient
(see [LOO.md](LOO.md)). The committed σ² is S²/(n−p) (as for the exact
LMP fit) and β = β̂. `logMargPost(method)` (C++ `logMargPostVecchiaFun` /
`logMargPostNystromFun` at a given θ) evaluates this criterion. As for
LL, the Vecchia version depends on the maxmin ordering and the Nystrom
version smooths R (the short-range correlation not captured by the k
landmarks is moved to the diagonal D); both are exact for m = n − 1 and
k = n. With `normalize=true`, θ, the value (log-density of the original y)
and the gradient are in the original scale, as for `logMargPostFun`.

## Simple example

```python
import numpy as np
import pylibkriging as lk

rng = np.random.default_rng(0)
n = 6  # deliberately few points: LL alone can be unstable here
X = rng.uniform(size=(n, 1))
y = np.sin(3 * X[:, 0]) + rng.normal(scale=0.02, size=n)

k_ll = lk.Kriging(y, X, "matern5_2", objective="LL")
k_lmp = lk.Kriging(y, X, "matern5_2", objective="LMP")
print(k_ll.theta(), k_lmp.theta())
# with few points, LL can drift to a very large or very small theta;
# LMP's reference prior keeps it in a well-conditioned range
```

## References

- Gu, M., Wang, X., & Berger, J. O. (2018). *Robust Gaussian stochastic
  process emulation*. The Annals of Statistics, 46(6A), 3038–3066
  (the jointly robust reference prior and `objective="LMP"`, as
  implemented in RobustGaSP).
- Berger, J. O., De Oliveira, V., & Sansó, B. (2001). *Objective
  Bayesian analysis of spatially correlated data*. Journal of the
  American Statistical Association, 96(456), 1361–1374 (reference
  priors for GP correlation parameters, the framework `LMP`'s prior
  builds on).
- Harville, D. A. (1977). *Maximum likelihood approaches to variance
  component estimation and to related problems*. Journal of the
  American Statistical Association, 72(358), 320–338 (restricted
  maximum likelihood / REML — the marginal-likelihood-with-β-
  integrated-out idea `LMP` also relies on).
