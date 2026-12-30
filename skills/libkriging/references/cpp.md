# libKriging — C++

Headers: `libKriging/Kriging.hpp`, `WarpKriging.hpp`, `MLPKriging.hpp`,
`NestedKriging.hpp`, `MultiOutputKriging.hpp`, `Trend.hpp` (regression models), `Covariance.hpp`
(kernels), `Optim.hpp`.

See `SKILL.md` in this directory for *which* class/options to pick; this
file gives the exact call syntax.

## Kriging (noise-free or noisy)

```cpp
#include "libKriging/Kriging.hpp"

// Constructor fits immediately.
Kriging model(y, X, "matern5_2",
              Trend::RegressionModel::Constant,  // regmodel
              /*normalize=*/false,
              "BFGS4",                             // optim (default: 4 parallel starts; "BFGS" = single start, the default up to 1.2)
              "LL",                                // objective
              /*parameters=*/{},
              "exact");                            // method (default)

// Or default-construct, then fit (equivalent):
Kriging model2("matern5_2");
model2.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS4", "LL", {});

// Heterogeneous known noise: separate fit() overload taking `noise` before X.
arma::vec noise_var = ...; // one variance per observation
model.fit(y, noise_var, X, Trend::RegressionModel::Constant, false, "BFGS4", "LL", {});
// For an unknown, homogeneous nugget instead, construct/fit with:
Kriging nugget_model("matern5_2", Kriging::NoiseModel::Nugget);
nugget_model.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS4", "LL", {});
```

`Trend::RegressionModel` is an enum: `None, Constant, Linear, Interactive,
Quadratic` (`Trend::fromString("constant")` also works if you have a
string).

```cpp
auto [mean, stdev, cov, mean_deriv, stdev_deriv]
    = model.predict(Xnew, /*return_stdev=*/true, /*return_cov=*/false, /*return_deriv=*/false);
arma::mat sims = model.simulate(/*nsim=*/10, /*seed=*/123, Xnew, /*will_update=*/true);  // Xnew.n_rows x nsim
// exact by default; explicit method overloads: predict(X, stdev, cov, deriv, method),
// simulate(nsim, seed, X, method, will_update), logLikelihood(method),
// method = "exact" | "vecchia" | "vecchia(m)" | "nystrom" | "nystrom(k)" (the fitted k)
arma::mat sims_u = model.update_simulate(y_new, X_new);  // condition those paths on new observations
// (Heterogeneous model: update_simulate(y_new, noise_new, X_new); fit / update
// drop the last simulate: call simulate(..., will_update=true) again)
model.update(y_new, X_new, /*refit=*/true);

model.save("k.json");                        // JSON
Kriging model_loaded = Kriging::load("k.json");

double ll  = model.logLikelihood();
auto [ll2, grad] = model.logLikelihoodFun(theta, /*return_grad=*/true, /*bench=*/false);
```

Vecchia approximation: same class, `objective="LL"`, trailing `method`:
```cpp
model.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS", "LL", {}, "vecchia(30)");
model.method();   // "vecchia(30)"; objective() is "LL"
// no exact factorization is kept: the method is explicit at each step,
// "exact" (the default) raises; same as predictVecchia(Xnew, true)
auto [m_v, s_v, c_v, dm_v, ds_v] = model.predict(Xnew, true, false, false, "vecchia");
auto [mean, stdev] = model.predictVecchia(Xnew, /*return_stdev=*/true);
// sequential conditional simulation on m nearest (observed or already simulated) points
arma::mat sims = model.simulateVecchia(/*nsim=*/10, /*seed=*/123, Xnew /*, m=0 -> vecchia_neighbors() or 30 */);
double ll_v = model.logLikelihood(model.method());   // = logLikelihood("vecchia")
```

Nystrom approximation: same class, `objective="LL"`, trailing `method`:
```cpp
model.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS", "LL", {}, "nystrom(50)");
auto [mean, stdev] = model.predictNystrom(Xnew, /*return_stdev=*/true);   // = predict(..., "nystrom")
arma::mat sims = model.simulateNystrom(/*nsim=*/10, /*seed=*/123, Xnew /*, with_nugget=true, with_noise={} */);  // = simulate(..., "nystrom")
// no exact factorization after a Nystrom fit: predict(Xnew, ...) (method "exact") raises
double ll_nys = model.logLikelihood("nystrom");
// noise models work with "nystrom(k)" (not "vecchia(m)"): same fit calls as the exact ones
Kriging knug("matern5_2", Kriging::NoiseModel::Nugget);
knug.fit(y, X, Trend::RegressionModel::Constant, false, "BFGS", "LL", {}, "nystrom(50)");
Kriging khet("matern5_2", Kriging::NoiseModel::Heterogeneous);
khet.fit(y, noise, X, Trend::RegressionModel::Constant, false, "BFGS", "LL", {}, "nystrom(50)");
```

Exact model at the Vecchia / Nystrom estimate (separate exact fit, θ fixed):
```cpp
Kriging::Parameters params;
params.theta = arma::mat(model.theta().t());
params.is_theta_estim = false;
Kriging exact(y, X, "matern5_2", Trend::RegressionModel::Constant, false, "none", "LL", params);
```
Approximate methods: any objective (`"LL"`, `"LOO"`, `"LMP"`) with
`NoiseModel::None`; with `objective="LL"` both `"vecchia(m)"` (response
Vecchia) and `"nystrom(k)"` also support the Nugget / Heterogeneous
`NoiseModel`; other
combinations raise `std::invalid_argument`. `leaveOneOut(method)`,
`leaveOneOutVec(theta, method)`, `logMargPost(method)` evaluate the approximate
criteria (C++ also `leaveOneOutVecchiaFun` / `logMargPostNystromFun` etc. at a
given theta, with analytic gradient); `update` keeps the method (a
Heterogeneous model needs `update(y_u, noise_u, X_u, refit)`), `save` /
`load` too. Noise-model Vecchia simulation: `simulate(nsim, seed, X_n,
with_nugget, will_update, "vecchia")` (Nugget) /
`simulate(nsim, seed, X_n, with_noise, will_update, "vecchia")`
(Heterogeneous), or `simulateVecchia(nsim, seed, X_n, m, with_nugget,
with_noise)` / `simulateNystrom(nsim, seed, X_n, with_nugget, with_noise)`
(same with `"nystrom"`). `with_noise` holds noise VARIANCES, like the `noise`
of `fit` / `update`. On a Nugget model, `simulate(nsim, seed, X_n,
will_update)`, the `method` overload (any method), `simulateVecchia` and
`simulateNystrom` draw the noisy response by default (`with_nugget=true`), as
the bindings; pass `simulate(nsim, seed, X_n, /*with_nugget=*/false,
will_update)` (or `with_nugget=false` to `simulateVecchia` / `simulateNystrom`)
for the latent process (up to 2.0.0-rc5 the C++ default was the latent
process; beware: the 4th bool of the 4-argument overload is `will_update`). LOO / LMP with an
approximate method (`leaveOneOut("vecchia")`, `logMargPostNystromFun`, …)
raise `std::invalid_argument` on a Nugget / Heterogeneous model.
`Kriging::fit_objective_method(objective, method)` returns the canonical
(objective, method) pair. Objectives `"LLVecchia(m)"` / `"LLNystrom(k)"`
(1.2 spelling, removed in 2.0) throw `std::invalid_argument`: use `"LL"` +
`"vecchia(m)"` / `"nystrom(k)"`.

Pre-fit reduction and accessors:
```cpp
// n_max representative rows (k-means centroids snapped to real observations);
// returns sorted 0-based row indices.
arma::uvec idx = Kriging::subsetOfData(X, /*n_max=*/2000, /*method=*/"kmeans", /*seed=*/123);
Kriging small(y.elem(idx), X.rows(idx), "matern5_2");

model.method();         // "exact", "vecchia(m)" or "nystrom(k)"
model.nystrom_rank();   // rank k of a Nystrom fit, 0 otherwise
model.vecchia_neighbors();   // m of a Vecchia fit, 0 otherwise
model.is_vecchia_light(); model.is_nystrom_light();   // C++ only: no exact factorization held
// a Vecchia fit is always light (set_vecchia_exact_commit removed in 2.0):
// for the exact model, a separate fit with method="exact", optim="none".
```

## WarpKriging

```cpp
#include "libKriging/WarpKriging.hpp"

// WarpKriging and MLPKriging live in namespace libKriging
libKriging::WarpKriging model(y, X, {"kumaraswamy", "categorical(5,2)", "none"}, "gauss");  // builds and fits
model.fit(y, X);  // refit on new data (warpings fixed at construction)
auto [mean, stdev, cov, mean_deriv, stdev_deriv] = model.predict(Xnew, true, false, false);
```
One spec string per column of `X`, in column order (see `SKILL.md` §4 for
the spec vocabulary). `WarpKriging::fit` ignores its `objective` argument
(always `"LL"`), takes a trailing `method` of which only `"exact"` is
implemented (same for `MLPKriging`), and its noise is a per-observation variance vector (there is
no nugget mode). `simulate(nsim, seed, X_n, will_update, with_noise)` (`WarpKriging` and
`MLPKriging`) adds N(0, `with_noise`) observation noise: `with_noise` holds noise VARIANCES
(scalar or one per row of `X_n`, like `Kriging`; negative/NaN raise `std::invalid_argument`),
re-added by `update_simulate` after a `will_update=true` simulate.

## MLPKriging

```cpp
#include "libKriging/MLPKriging.hpp"
// Facade over WarpKriging({"mlp_joint(...)"} , kernel); construct/fit the
// same way as Kriging/WarpKriging — see MLPKriging.hpp for the exact
// Parameters struct (theta / mlp_params seeds) if you need to warm-start:
// MLPKriging::Parameters p; p.theta = theta0; p.mlp_params = w0;
// mk.fit(y, X, regmodel, normalize, optim, objective, p [, tuning map]);
// optim "none" keeps them as is. mk.mlp_params(): flat weights.
// MLPKriging c(mk, ExplicitCopySpecifier{}): deep copy (no refit).
// Default optim "BFGS4" (4 parallel starts, since 2.0; 1.2.2: "BFGS+Adam";
// "BFGS" = one joint start). Known inconsistency (docs/Migration-2.0.md §27):
// WarpKriging keeps "BFGS" for every warping, mlp_joint included, although it is
// the same model: pass "BFGS4" explicitly, e.g.
// libKriging::WarpKriging w(y, X, {"mlp_joint(16:8,2,selu)"}, "gauss",
//                           Trend::RegressionModel::Constant, false, "BFGS4");
```

## NestedKriging

```cpp
#include "libKriging/NestedKriging.hpp"

NestedKriging model(y, X, "matern5_2", nb_groups,
                    NestedKriging::Aggregation::NK,
                    NestedKriging::Partition::KMeans,
                    /*seed=*/123,
                    Trend::RegressionModel::Constant);
// trailing args: optim, objective, parameters, warping, method ("exact" default;
// "vecchia(m)" / "nystrom(k)" = common prior from one global approximate fit)
auto [mean, stdev] = model.predict(Xnew, /*return_stdev=*/true);
model.method();   // and model.objective()
```
`Aggregation` is `PoE, gPoE, BCM, rBCM, NK` — see `SKILL.md` §3. Remember:
`NK` requires `Trend::RegressionModel::Constant`; no `normalize`, no
noise/nugget channel. `nk.save(file)` / `NestedKriging::load(file)`
round-trip the fitted model (`KrigingLoader::describe` reports
`KrigingType::NestedKriging`).

## MultiOutputKriging

```cpp
#include "libKriging/MultiOutputKriging.hpp"

// Y is n x q (one column per output), X is n x d, same rows
MultiOutputKriging model(Y, X, "matern5_2", "pca(0.999)",   // or "shared", "separable", "separable(matern5_2)"
                         Trend::RegressionModel::Constant,
                         /*normalize=*/false, "BFGS4", "LL");
auto [mean, stdev, cov, mean_deriv] = model.predict(Xnew, true, false, false);  // mean, stdev: m x q
arma::cube sims = model.simulate(nsim, seed, Xnew, /*will_update=*/true);       // m x q x nsim
arma::cube upd = model.update_simulate(Y_u, X_u);
model.update(Y_u, X_u, /*refit=*/false);
model.save("mo.json");
MultiOutputKriging loaded = MultiOutputKriging::load("mo.json");  // simulate again before update_simulate

// curves: Σ = σ² R_t(φ), a kernel over the output coordinates t (q × d_t, required)
MultiOutputKriging sk("matern5_2", "separable(matern5_2)");
sk.set_output_coordinates(t);
sk.fit(Y, X);
arma::vec phi = sk.output_theta();  // logLikelihoodFun(join_cols(theta, phi)) takes both
```
`MultiOutputKriging::Parameters` has only `theta` (rows = starting points),
`is_theta_estim` and `output_theta` (φ, `"separable(<kernel>)"` only). `cov` is over `vec(Y_n)` (the m points of output 1, then
output 2, …). `"shared"`/`"separable"` take `objective` `"LL"` or `"LOO"`,
`"separable(<kernel>)"` only `"LL"`;
`"pca"` forwards it to each latent `Kriging` (`component(k)`, 0-based).
`predictCovFactors(Xnew)` gives the Kronecker factors `(C_x, Σ)` without the
dense `mq × mq` matrix. No noise/nugget yet. See `SKILL.md` §1.7.

## Common pitfalls to flag in review

- Passing a `NuggetKriging`/`NoiseKriging` construction pattern from an old
  example — merged into `Kriging`'s `noise` argument, see `SKILL.md` §1.2.
- Using `NestedKriging` with `Aggregation::NK` and a non-`Constant` trend —
  will fail at runtime, not compile time.
- Calling `fit`/`predict` with `X` laid out as observations-in-columns
  instead of features-in-columns — libKriging matrices are `n × d`
  (row = observation), consistent across all bindings.

## See also

There is no C++-specific comparison notebook (comparing against another
C++ Kriging library), but every worked example under `docs/comparisons/`
(`libKriging_vs_DiceKriging.ipynb`, `_RobustGaSP`, `_SMT`, `_OpenTURNS`,
`_GPy`, `_sklearn`, `_GPflow`, `_GaussianProcessesJL`) exercises this same
core C++ API through its R/Python/Julia bindings — read them for
end-to-end usage patterns (fit → predict → simulate → save/load) even
when writing pure C++ code.
