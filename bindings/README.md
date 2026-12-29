# libKriging Bindings — Method Reference

This document lists all methods exposed by each language binding for accessing the underlying C++ library.
For the changes of API and defaults between 1.x and 2.0, see [docs/Migration-2.0.md](../docs/Migration-2.0.md).

The workflow `.github/workflows/binding-api.yml` (Linux, one job per binding)
lists the methods each built binding exposes and compares them across
bindings, names being matched up to each language's convention
(`leaveOneOut` / `leave_one_out`, `fit` / `fit!`): a method missing from
some bindings fails the job. The arguments of the methods (Python, R, Julia; the
Octave methods take `varargin`) are compared as warnings only: argument missing
from some bindings, required in some and optional in others. The log and the
job summary end with a synthesis table of all the compared methods. R lists only what
the package exports (a `load.<Class>()` or a setting reached through `rlibkriging:::` only
is missing).

The names say nothing of the results: each binding, and C++ (a program built against the
installed library with `find_package(libKriging)`), also computes the same values on a fixed
problem, `tools/checks/binding_api/values_*` (noise-free, nugget and heterogeneous models
with fixed hyperparameters, `vecchia` / `nystrom` fits, a `WarpKriging` with and without noise, an `MLPKriging` (fitted, and with explicit `theta` and network weights), the default of `simulate`,
`logLikelihoodFun` with `theta` alone, an optional argument given the "nothing" value of the
language: `None`, `NULL`, `[]`, `nothing`), and `compare_values.py` fails on any difference
with C++ beyond the rounding (rtol 1e-6). A scenario added to one `values_*` script is added to
all of them. To compare locally after
building, e.g. Python against Julia:

```
PYTHONPATH=build/bindings/Python/pylibkriging:bindings/Python/pylibkriging/src \
  python3 tools/checks/binding_api/dump_python.py python.txt
JLIBKRIGING_LIB_PATH=build/bindings/Julia/jlibkriging/libkriging_c.so \
  julia --project=bindings/Julia/jlibkriging tools/checks/binding_api/dump_julia.jl julia.txt
python3 tools/checks/binding_api/compare.py python.txt julia.txt
# values, against C++
cmake -S tools/checks/binding_api/values_cpp -B build/values_cpp -DCMAKE_PREFIX_PATH=$PWD/build/installed
cmake --build build/values_cpp && LD_LIBRARY_PATH=$PWD/build/installed/lib build/values_cpp/values_cpp values_cpp.txt
PYTHONPATH=build/bindings/Python/pylibkriging:bindings/Python/pylibkriging/src \
  python3 tools/checks/binding_api/values_python.py values_python.txt
python3 tools/checks/binding_api/compare_values.py values_cpp.txt values_python.txt
```

## Classes

| Class | Description | R | Python | Octave/Matlab | Julia |
|---|---|:---:|:---:|:---:|:---:|
| `Kriging` | Unified Kriging; all bindings support `noise_model`: `none`, `nugget`, `heterogeneous` | ✅ | ✅ | ✅ | ✅ |
| `WarpKriging` | Kriging with input warping | ✅ | ✅ | ✅ | ✅ |
| `MLPKriging` | Kriging with MLP feature mapping | ✅ | ✅ | ✅ | ✅ |
| `NestedKriging` | Divide-and-conquer Kriging for large designs (see [docs/math/Nested.md](../docs/math/Nested.md)) | ✅ | ✅ | ✅ | ✅ |
| `MultiOutputKriging` | Several outputs on the same design, `Y` is n × q (see [docs/math/MultiOutput.md](../docs/math/MultiOutput.md)) | ✅ | ✅ | ✅ | ✅ |

> **Note on noise models**: `NoiseKriging` (heterogeneous noise) and `NuggetKriging` (nugget/homoscedastic noise) have been removed from all bindings — use `Kriging` with `noise_model="heterogeneous"` or `noise_model="nugget"`.

---

## Kriging

| Method | R (C++ fn) | R (object method) | Python | Octave/Matlab | Julia |
|---|---|---|---|---|---|
| Constructor | `new_Kriging(kernel)` | — | `Kriging(kernel)` / `Kriging(kernel, noise_model)` | `Kriging(kernel)` / `Kriging(kernel, noise_model)` / `Kriging(y,X,kernel,…)` | `Kriging(kernel)` / `Kriging(y,X,kernel;…)` |
| Fit | `kriging_fit(obj,y,X,…)` | `obj$fit(y,X,…)` | `obj.fit(y,X,…)` | `fit(obj,y,X,…)` | `fit!(obj,y,X;…)` |
| Copy | `kriging_copy(obj)` | `obj$copy()` | `obj.copy()` | `copy(obj)` | `copy(obj)` |
| Predict | `kriging_predict(obj,x,…,method)` | `obj$predict(x,…,method=)` | `obj.predict(x,…,method=)` | `predict(obj,x,stdev,cov,deriv[,method])` | `predict(obj,X;…,method=)` |
| Simulate | `kriging_simulate(obj,nsim,seed,x,…,method)` | `obj$simulate(nsim,seed,x,…,method=)` | `obj.simulate(nsim,seed,x,…,method=)` | `simulate(obj,nsim,seed,x,will_update[,method])` | `simulate(obj,nsim,seed,X;…,method=)` / `simulate(obj,X;nsim=1,seed=123,…)` |
| Update | `kriging_update(obj,y_u,X_u,…)` | `obj$update(y_u,X_u,…)` | `obj.update(y_u,X_u,…)` | `update(obj,y_u,X_u,…)` | `update!(obj,y_u,X_u;…)` |
| Update simulate | `kriging_update_simulate(obj,y_u,noise_u,X_u)` | `obj$update_simulate(y_u,X_u)` / `obj$update_simulate(y_u,noise_u,X_u)` | `obj.update_simulate(y_u,X_u,noise_u=)` | `update_simulate(obj,y_u,X_u)` / `update_simulate(obj,y_u,noise_u,X_u)` | `update_simulate(obj,y_u,X_u;noise_u=)` |
| Save | `kriging_save(obj,file)` | `obj$save(file)` | `obj.save(file)` | `save(obj,file)` | `save(obj,file)` |
| Load | `kriging_load(file)` | `load.Kriging(file)` / `load(file)` | `Kriging.load(file)` / `pylibkriging.load(file)` | `Kriging.load(file)` / `load_kriging(file)` | `load_kriging(file)` / `load(file)` |
| Summary | `kriging_summary(obj)` | `print(obj)` / `summary(obj)` | `obj.summary()` | `summary(obj)` | `summary(obj)` |
| Covariance matrix | `kriging_covMat(obj,x1,x2)` | `obj$covMat(x1,x2)` | `obj.covMat(x1,x2)` | `covMat(obj,x1,x2)` | `cov_mat(obj,X1,X2)` |
| Log-likelihood | `kriging_logLikelihood(obj,method)` | `obj$logLikelihood(method=)` | `obj.logLikelihood(method=)` | `logLikelihood(obj[,method])` | `log_likelihood(obj;method=)` |
| Log-likelihood function | `kriging_logLikelihoodFun(obj,theta,…)` | `obj$logLikelihoodFun(theta,…)` | `obj.logLikelihoodFun(theta,…)` | `logLikelihoodFun(obj,theta,…)` | `log_likelihood_fun(obj,theta;…)` |
| Leave-one-out | `kriging_leaveOneOut(obj,method)` | `obj$leaveOneOut(method=)` | `obj.leaveOneOut(method=)` | `leaveOneOut(obj[,method])` | `leave_one_out(obj;method=)` |
| Leave-one-out function | `kriging_leaveOneOutFun(obj,theta,…)` | `obj$leaveOneOutFun(theta,…)` | `obj.leaveOneOutFun(theta,…)` | `leaveOneOutFun(obj,theta,…)` | `leave_one_out_fun(obj,theta;…)` |
| Leave-one-out vec | `kriging_leaveOneOutVec(obj,theta,method)` | `obj$leaveOneOutVec(theta,method=)` | `obj.leaveOneOutVec(theta,method=)` | `leaveOneOutVec(obj,theta[,method])` | `leave_one_out_vec(obj,theta;method=)` |
| Log-marginal-post | `kriging_logMargPost(obj,method)` | `obj$logMargPost(method=)` | `obj.logMargPost(method=)` | `logMargPost(obj[,method])` | `log_marg_post(obj;method=)` |
| Log-marginal-post function | `kriging_logMargPostFun(obj,theta,…)` | `obj$logMargPostFun(theta,…)` | `obj.logMargPostFun(theta,…)` | `logMargPostFun(obj,theta,…)` | `log_marg_post_fun(obj,theta;…)` |
| Model info | `kriging_model(obj)` | `obj$kernel()`, `obj$theta()`, … | `obj.model()` | `model(obj)` | `model(obj)` (`Dict`) |
| **Parameters** | | | | | |
| `kernel` | `kriging_kernel(obj)` | `obj$kernel()` | `obj.kernel()` | `kernel(obj)` | `kernel(obj)` |
| `optim` | `kriging_optim(obj)` | `obj$optim()` | `obj.optim()` | `optim(obj)` | `optim(obj)` |
| `objective` | `kriging_objective(obj)` | `obj$objective()` | `obj.objective()` | `objective(obj)` | `objective(obj)` |
| `chol_jitter` / `model_chol_jitter` (fit / committed model) | `kriging_chol_jitter(obj)` / `kriging_model_chol_jitter(obj)` | `obj$chol_jitter()` / `obj$model_chol_jitter()` | `obj.chol_jitter()` / `obj.model_chol_jitter()` | `chol_jitter(obj)` / `model_chol_jitter(obj)` | `chol_jitter(obj)` / `model_chol_jitter(obj)` |
| `X` | `kriging_X(obj)` | `obj$X()` | `obj.X()` | `X(obj)` | `X(obj)` |
| `centerX` / `scaleX` | `kriging_centerX(obj)` / `kriging_scaleX(obj)` | `obj$centerX()` / `obj$scaleX()` | `obj.centerX()` / `obj.scaleX()` | `centerX(obj)` / `scaleX(obj)` | `centerX(obj)` / `scaleX(obj)` |
| `y` | `kriging_y(obj)` | `obj$y()` | `obj.y()` | `y(obj)` | `y(obj)` |
| `centerY` / `scaleY` | `kriging_centerY(obj)` / `kriging_scaleY(obj)` | `obj$centerY()` / `obj$scaleY()` | `obj.centerY()` / `obj.scaleY()` | `centerY(obj)` / `scaleY(obj)` | `centerY(obj)` / `scaleY(obj)` |
| `normalize` | `kriging_normalize(obj)` | `obj$normalize()` | `obj.normalize()` | `normalize(obj)` | `normalize(obj)` |
| `regmodel` | `kriging_regmodel(obj)` | `obj$regmodel()` | `obj.regmodel()` | `regmodel(obj)` | `regmodel(obj)` |
| `F`, `T`, `M`, `z` | `kriging_F(obj)`, … | `obj$F()`, … | `obj.F()`, … | `F(obj)`, `T(obj)`, `M(obj)`, `z(obj)` | `F(obj)`, `T(obj)`, `M(obj)`, `z(obj)` |
| `beta` / `is_beta_estim` | `kriging_beta(obj)` / `kriging_is_beta_estim(obj)` | `obj$beta()` / `obj$is_beta_estim()` | `obj.beta()` / `obj.is_beta_estim()` | `beta(obj)` / `is_beta_estim(obj)` | `beta(obj)` / `is_beta_estim(obj)` |
| `theta` / `is_theta_estim` | `kriging_theta(obj)` / `kriging_is_theta_estim(obj)` | `obj$theta()` / `obj$is_theta_estim()` | `obj.theta()` / `obj.is_theta_estim()` | `theta(obj)` / `is_theta_estim(obj)` | `theta(obj)` / `is_theta_estim(obj)` |
| `sigma2` / `is_sigma2_estim` | `kriging_sigma2(obj)` / `kriging_is_sigma2_estim(obj)` | `obj$sigma2()` / `obj$is_sigma2_estim()` | `obj.sigma2()` / `obj.is_sigma2_estim()` | `sigma2(obj)` / `is_sigma2_estim(obj)` | `sigma2(obj)` / `is_sigma2_estim(obj)` |
| `noise_model` | `kriging_noise_model(obj)` | `obj$noise_model()` | `obj.noise_model()` | `noise_model(obj)` | `noise_model(obj)` |
| `nugget` / `is_nugget_estim` | `kriging_nugget(obj)` / `kriging_is_nugget_estim(obj)` | `obj$nugget()` / `obj$is_nugget_estim()` | `obj.nugget()` / `obj.is_nugget_estim()` | `nugget(obj)` / `is_nugget_estim(obj)` | `nugget(obj)` / `is_nugget_estim(obj)` |
| `noise` | `kriging_noise(obj)` | `obj$noise()` | `obj.noise()` | `noise(obj)` | `noise(obj)` |
| `nystrom_rank` | `kriging_nystrom_rank(obj)` | `obj$nystrom_rank()` | `obj.nystrom_rank()` | `nystrom_rank(obj)` | `nystrom_rank(obj)` |
| `vecchia_neighbors` | `kriging_vecchia_neighbors(obj)` | `obj$vecchia_neighbors()` | `obj.vecchia_neighbors()` | `vecchia_neighbors(obj)` | `vecchia_neighbors(obj)` |
| `method` | `kriging_method(obj)` | `obj$method()` | `obj.method()` | `method(obj)` | `method(obj)` |
| **Pre-fit data reduction** | | | | | |
| `subsetOfData` | `kriging_subsetOfData(X,n_max,method,seed)` | `subsetOfData(X,n_max,method,seed)` (plain function) | `Kriging.subsetOfData(X,n_max,method,seed)` (static) | `Kriging.subsetOfData(X,int32(n_max),method,int32(seed))` (static) | `subsetOfData(X,n_max;method,seed)` |

With `normalize=true`, `Kriging`'s parameter accessors (`theta`, `sigma2`, `nugget`, `noise`, `beta`), `covMat` and
the objective functions (`logLikelihoodFun`, `leaveOneOutFun`, `logMargPostFun`, `leaveOneOutVec`, their Vecchia /
Nystrom variants: `theta` argument, value and gradient) are all in the original scale of `X` and `y`, like the
`parameters` given to `fit`: they round-trip, and agree with a `normalize=false` model on the same data. `X`, `y`,
`F`, `T`, `M`, `z` are the internal (normalized) data and factorization, with `centerX`/`scaleX`/`centerY`/`scaleY`.
(`WarpKriging` / `MLPKriging` keep their parameters in the warped feature space.)

`subsetOfData` picks `n_max` representative rows of `X` (`method="kmeans"`, default: k-means centroids snapped to the
nearest real observation; or `"random"`) to fit on a reduced design; see [docs/math/SubsetOfData.md](../docs/math/SubsetOfData.md).
It returns row indices into `X`, **0-based in Python and Julia, 1-based in R and Octave/Matlab**; the Python result is a
1-D integer array of length `n_max` (so `X[idx]` / `y[idx]` index directly). Keep the matching `y` entries.

### Fit objectives

`Kriging` accepts `objective` = `"LL"` (default), `"LOO"`, `"LMP"` (the criterion), and a separate `method` (how the
covariance is evaluated, for the fit and for what the model keeps afterwards): `"exact"` (default, dense O(n³)
Cholesky), `"vecchia"` / `"vecchia(m)"` (Vecchia, m conditioning neighbors, default 30, O(n·m³), see
[docs/math/Vecchia.md](../docs/math/Vecchia.md)) or `"nystrom"` / `"nystrom(k)"` (rank-k Nystrom, default 50, O(n·k²),
see [docs/math/Nystrom.md](../docs/math/Nystrom.md)). Every objective has approximate versions (`"LOO"`: leave-one-out
of the approximate joint law, `"LMP"`: approximate log det R and R⁻¹, see [docs/math/LOO.md](../docs/math/LOO.md) and
[docs/math/LMP.md](../docs/math/LMP.md)) with the noise-free model (`noise_model` `none`); with `objective="LL"` both
approximate methods also support the noise models (`noise="nugget"` and a heterogeneous `noise` vector), other
combinations raise. `method()` returns the canonical string with its size (`"exact"`, `"vecchia(30)"`, `"nystrom(50)"`),
`objective()` returns the criterion (`"LL"`, `"LOO"` or `"LMP"`);
`nystrom_rank()` returns the rank `k` of a Nystrom fit (0 otherwise), `vecchia_neighbors()` the number `m` of
conditioning neighbors of a Vecchia fit (0 otherwise). `WarpKriging` and `MLPKriging` take `method` too, but only
`"exact"` is implemented.

> **Removed in 2.0**: `objective="LLVecchia(m)"` / `objective="LLNystrom(k)"` (the 1.2 spelling) raise an error
> (Python `ValueError`, C++ `std::invalid_argument`, R / Julia / Octave / Matlab error) naming the replacement
> `objective="LL", method="vecchia(m)"` / `objective="LL", method="nystrom(k)"`; they are never reinterpreted.
> `"VLL"` / `"VLL(m)"`, the pre-1.2 spelling of the Vecchia objective, is not accepted either.

**Exact / Vecchia / Nystrom methods — always explicit.** The method is passed at each step, never inferred from the
fit:

| Step | exact | Vecchia | Nystrom |
|---|---|---|---|
| fit (`method=`) | `"exact"` (default), any `objective`, any `noise` | `"vecchia(m)"`, any `objective`: Vecchia estimation, no exact factorization is kept; `noise` (none, `"nugget"`, known variances: response Vecchia) with `objective="LL"` only | `"nystrom(k)"`, any `objective`: no exact factorization is kept; `noise` (none, `"nugget"`, known variances) with `objective="LL"` only |
| `predict(…, method=)` | `"exact"` (default): after an exact fit | `"vecchia"` / `"vecchia(m)"`: after any fit (m = fitted m, or 30) | `"nystrom"` / fitted `"nystrom(k)"`: after a Nystrom fit |
| `simulate(…, method=)` | `"exact"` (default); `will_update`, `with_noise` / nugget | `"vecchia"` / `"vecchia(m)"`: after any fit; `with_noise` / nugget | `"nystrom"`: after a Nystrom fit; `with_noise` / nugget |
| `logLikelihood(method=)` | `"exact"` (default; after an approximate fit, recomputed in O(n³) at the fitted θ) | `"vecchia"`: after a Vecchia fit | `"nystrom"`: after a Nystrom fit |
| `leaveOneOut(method=)`, `leaveOneOutVec(θ, method=)`, `logMargPost(method=)` | `"exact"` (default; O(n³), on any fit) | `"vecchia"`: after a Vecchia fit, noise model none only (raises otherwise) | `"nystrom"`: after a Nystrom fit, noise model none only (raises otherwise) |
| `update` | exact refit (heterogeneous noise: `update` needs the new `noise`, raises without it) | Vecchia refit (still no exact factorization) | Nystrom update (same landmarks; with heterogeneous noise, `update` with `noise` refits on the joined data) |
| `update_simulate` | yes (heterogeneous noise: needs `noise_u`, raises without it; `fit` / `update` drop the last `simulate(…, will_update=true)`) | — | — |
| `save` / `load` | yes | yes (`"method"` saved) | yes (`"method"` saved) |

On a Vecchia or Nystrom fit, `predict` / `simulate` with `method="exact"` (the default) raise an error naming the method to use; the approximate
methods return mean / stdev only (`return_cov` / `return_deriv` / `will_update` raise). The string returned by
`method()` can be passed back as is. To get the exact model at the Vecchia (or Nystrom) estimate, make a separate exact
fit with `optim="none"` and the fitted `theta` (`is_theta_estim` false), e.g. in Python
`lk.Kriging(y, X, kernel, optim="none", parameters={"theta": np.atleast_2d(k.theta()), "is_theta_estim": False})`.
Old save files (libKriging ≤ 1.2) with objective `"LLVecchia(m)"` load as `method="vecchia(m)"`, keeping their stored
exact factorization until the next `update`. Argument names: Python / R `method="…"` keyword, Julia `method="…"`
keyword, Octave/Matlab trailing positional argument (constructor 11th argument
`Kriging(y, X, kernel, regmodel, normalize, optim, objective, parameters, noise_model, noise, method)`, `fit` 8th
argument, `predict(X, stdev, cov, deriv, "vecchia")`, `simulate(nsim, seed, X, will_update, "vecchia")` -- for a
noise model `simulate(nsim, seed, X, with_nugget, will_update, "vecchia")` /
`simulate(nsim, seed, X, with_noise, will_update, "vecchia")` --, `logLikelihood("vecchia")`). With a noise model
the Vecchia / Nystrom predictors and simulators follow the exact noise-model conventions (nugget: noisy-observation prediction,
simulation of the noisy response unless `with_noise=FALSE` / `with_nugget=false`, explicit `with_nugget` in
Octave/Matlab -- see the note below; heterogeneous: latent process, `with_noise` -- noise variances, like `noise`
-- adds N(0, `with_noise`) noise);
response Vecchia loses accuracy when the noise is large relative to the signal (see
[docs/math/Vecchia.md](../docs/math/Vecchia.md)).

> **Nugget model, `simulate` without a noise argument: the noisy response.** C++, R, Python and Julia include the
> nugget, with every `method` (C++ `simulateVecchia` / `simulateNystrom` too); for the latent process pass
> `with_noise=FALSE` (R, Python), `with_nugget=false` (Julia), `simulate(nsim, seed, X_n, false, will_update)` (C++;
> in the 4-argument `simulate(nsim, seed, X_n, b)` the bool is `will_update`). Octave/Matlab has no default: `with_nugget` is the 4th
> argument of `simulate(nsim, seed, X, with_nugget, will_update)` for a noise model. C++ up to 2.0.0-rc5 drew the
> latent process: see [docs/Migration-2.0.md](../docs/Migration-2.0.md) §21.

> **C++ only**: `predictVecchia`, `predictNystrom`, `simulateVecchia`, `simulateNystrom` (the methods behind
> `method=`), `logLikelihoodVecchiaFun` and `logLikelihoodNystromFun` (at a given θ).

> **Python output shapes**: every vector-valued output (`predict` mean / stdev, `theta`, `beta`, `y`, `centerX`, …) is a
> 1-D array of shape `(n,)`; matrices (`X`, `F`, `T`, `M`, covariances, derivatives, `simulate` results of shape
> `(n_points, nsim)`) are 2-D. All four Python classes can be pickled (through their JSON save/load).

---

## WarpKriging

| Method | R (C++ fn) | R (object method) | Python | Octave/Matlab | Julia |
|---|---|---|---|---|---|
| Constructor | `warpKriging_new(warping,kernel)` | — | `WarpKriging(warping,kernel)` | `WarpKriging(y,X,warping,kernel,…)` | `WarpKriging(warping,kernel)` / `WarpKriging(y,X,…)` |
| Fit | `warpKriging_fit(obj,y,X,…)` | `obj$fit(y,X,…)` | `obj.fit(y,X,…)` | `fit(obj,y,X,…)` | `fit!(obj,y,X;…)` |
| Copy | `warpKriging_copy(obj)` | `obj$copy()` | `obj.copy()` | `copy(obj)` | `copy(obj)` |
| Predict | `warpKriging_predict(obj,x,…)` | `obj$predict(x,…)` | `obj.predict(x,…)` | `predict(obj,x,…)` | `predict(obj,X;…)` |
| Simulate | `warpKriging_simulate(obj,nsim,seed,x,will_update,with_noise)` | `obj$simulate(nsim,seed,x,will_update,with_noise)` | `obj.simulate(nsim,seed,x,will_update,with_noise)` | `simulate(obj,nsim,seed,x[,will_update[,with_noise]])` | `simulate(obj,nsim,seed,X;will_update,with_noise)` / `simulate(obj,X;nsim=1,seed=123,…)` |
| Update | `warpKriging_update(obj,y_u,X_u,…)` | `obj$update(y_u,X_u,…)` | `obj.update(y_u,X_u,…)` | `update(obj,y_u,X_u,…)` | `update!(obj,y_u,X_u)` |
| Update simulate | `warpKriging_update_simulate(obj,y_u,X_u)` | `obj$update_simulate(y_u,X_u)` | `obj.update_simulate(y_u,X_u)` | `update_simulate(obj,y_u,X_u)` | `update_simulate(obj,y_u,X_u)` |
| Save | `warpKriging_save(obj,file)` | `obj$save(file)` | `obj.save(file)` | `save(obj,file)` | `save(obj,file)` |
| Load | `warpkriging_load(file)` | `load.WarpKriging(file)` / `load(file)` | `WarpKriging.load(file)` / `pylibkriging.load(file)` | `WarpKriging.load(file)` / `load_kriging(file)` | `load_warp_kriging(file)` / `load(file)` |
| Summary | `warpKriging_summary(obj)` | `print(obj)` / `summary(obj)` | `obj.summary()` | `summary(obj)` | `summary(obj)` |
| Log-likelihood | `warpKriging_logLikelihood(obj)` | `obj$logLikelihood()` | `obj.logLikelihood()` | `logLikelihood(obj)` | `log_likelihood(obj)` |
| Log-likelihood function | `warpKriging_logLikelihoodFun(obj,theta,…)` | `obj$logLikelihoodFun(theta,…)` | `obj.logLikelihoodFun(theta,…)` | `logLikelihoodFun(obj,theta,…)` | `log_likelihood_fun(obj,theta;…)` |
| `kernel` | `warpKriging_kernel(obj)` | `obj$kernel()` | `obj.kernel()` | `kernel(obj)` | `kernel(obj)` |
| `warping` | `warpKriging_warping(obj)` | `obj$warping()` | `obj.warping()` | `warping(obj)` | `warping(obj)` |
| `feature_dim` | `warpKriging_featureDim(obj)` | `obj$feature_dim()` | `obj.feature_dim()` | `feature_dim(obj)` | `feature_dim(obj)` |
| `is_fitted` | `warpKriging_isFitted(obj)` | `obj$is_fitted()` | `obj.is_fitted()` | `is_fitted(obj)` | `is_fitted(obj)` |
| `optim` / `objective` | `warpKriging_optim(obj)` / `warpKriging_objective(obj)` | `obj$optim()` / `obj$objective()` | `obj.optim()` / `obj.objective()` | `optim(obj)` / `objective(obj)` | `optim(obj)` / `objective(obj)` |
| `chol_jitter` / `model_chol_jitter` (fit / committed model) | `warpKriging_chol_jitter(obj)` / `warpKriging_model_chol_jitter(obj)` | `obj$chol_jitter()` / `obj$model_chol_jitter()` | `obj.chol_jitter()` / `obj.model_chol_jitter()` | `chol_jitter(obj)` / `model_chol_jitter(obj)` | `chol_jitter(obj)` / `model_chol_jitter(obj)` |
| `noise` | `warpKriging_noise(obj)` | `obj$noise()` | `obj.noise()` | `noise(obj)` | `noise(obj)` |
| `warp_params` | `warpKriging_warpParams(obj)` | `obj$warp_params()` | `obj.warp_params()` | `warp_params(obj)` | `warp_params(obj)` |
| Covariance matrix | `warpKriging_covMat(obj,X1,X2)` | `obj$covMat(X1,X2)` | `obj.covMat(X1,X2)` | `covMat(obj,X1,X2)` | `cov_mat(obj,X1,X2)` |
| `X` / `y` | `warpKriging_X(obj)` / `warpKriging_y(obj)` | `obj$X()` / `obj$y()` | `obj.X()` / `obj.y()` | `X(obj)` / `y(obj)` | `X(obj)` / `y(obj)` |
| `centerX` / `scaleX` | `warpKriging_centerX(obj)` / `warpKriging_scaleX(obj)` | `obj$centerX()` / `obj$scaleX()` | `obj.centerX()` / `obj.scaleX()` | `centerX(obj)` / `scaleX(obj)` | `centerX(obj)` / `scaleX(obj)` |
| `centerY` / `scaleY` | `warpKriging_centerY(obj)` / `warpKriging_scaleY(obj)` | `obj$centerY()` / `obj$scaleY()` | `obj.centerY()` / `obj.scaleY()` | `centerY(obj)` / `scaleY(obj)` | `centerY(obj)` / `scaleY(obj)` |
| `normalize` | `warpKriging_normalize(obj)` | `obj$normalize()` | `obj.normalize()` | `normalize(obj)` | `normalize(obj)` |
| `regmodel` | `warpKriging_regmodel(obj)` | `obj$regmodel()` | `obj.regmodel()` | `regmodel(obj)` | `regmodel(obj)` |
| `F`, `T`, `M`, `z` | `warpKriging_F(obj)`, … | `obj$F()`, … | `obj.F()`, … | `F(obj)`, `T(obj)`, `M(obj)`, `z(obj)` | `F(obj)`, `T(obj)`, `M(obj)`, `z(obj)` |
| `beta`, `theta`, `sigma2` | `warpKriging_beta(obj)`, … | `obj$beta()`, … | `obj.beta()`, … | `beta(obj)`, `theta(obj)`, `sigma2(obj)` | `beta(obj)`, `theta(obj)`, `sigma2(obj)` |

> `WarpKriging` constructor / `fit` accept `noise=` as a per-observation variance vector (there is no `"nugget"` mode),
> and `parameters=` with numeric `theta`, `warp_params` and `noise` seeds; with `optim="none"` they freeze the
> hyper-parameters. `update` and `update_simulate` accept `noise_u=` (variances of the new points) when the model was
> fitted with noise, and require it then (without it: Python `ValueError`, an error elsewhere). `simulate(nsim, seed, X, will_update, with_noise)` (`WarpKriging` and `MLPKriging`, every
> binding) draws the latent process by default; `with_noise` (Python `None`, R `NULL`, Julia `nothing`, Octave `[]`
> or omitted: no noise) holds observation-noise VARIANCES (like `noise` / `noise_u`, as `Kriging`), a scalar or one
> per row of `X`, added as independent N(0, `with_noise`) draws (and again by `update_simulate` after a
> `will_update=true` simulate); negative / NaN values raise (Python `ValueError`). Unlike `Kriging`, there is no
> "fitted nugget" shortcut: a logical `TRUE` / `True` raises. `WarpKriging` always fits with `objective="LL"`.
> Default `optim`: `"BFGS4"` for `MLPKriging` (2.0; 1.2.2: `"BFGS+Adam"`), `"BFGS"` for `WarpKriging` (1.2.2:
> `"BFGS+Adam"`), **`mlp_joint` included**: a known inconsistency of 2.0 (documented, not changed), since
> `WarpKriging(y, X, ["mlp_joint(...)"], kernel)` is the `MLPKriging` model. Pass `optim="BFGS4"` with `mlp_joint`,
> in every binding, or use `MLPKriging`. A single `mlp_joint` spec is passed unchanged for any number of columns of
> `X` (Python and R since 2.0, #503: 1.x recycled it per column and failed for d > 1); a single per-variable spec is
> recycled to every column in Python and R. See [docs/Migration-2.0.md](../docs/Migration-2.0.md) §27.
> `WarpKriging` and `MLPKriging` accept `method=` for API consistency, but only `"exact"` is implemented.

---

## MLPKriging

| Method | R (C++ fn) | R (object method) | Python | Octave/Matlab | Julia |
|---|---|---|---|---|---|
| Constructor | `mlpKriging_new(hidden,d_out,kernel,warping)` | — | `MLPKriging(hidden,d_out,kernel,warping)` | `MLPKriging(y,X,hidden,…)` | `MLPKriging(hidden,d_out;…)` / `MLPKriging(y,X,…)` |
| Fit | `mlpKriging_fit(obj,y,X,…)` | `obj$fit(y,X,…)` | `obj.fit(y,X,…)` | `fit(obj,y,X,…)` | `fit!(obj,y,X;…)` |
| Copy | `mlpKriging_copy(obj)` | `obj$copy()` | `obj.copy()` | `copy(obj)` | `copy(obj)` |
| Predict | `mlpKriging_predict(obj,x,…)` | `obj$predict(x,…)` | `obj.predict(x,…)` | `predict(obj,x,…)` | `predict(obj,X;…)` |
| Simulate | `mlpKriging_simulate(obj,nsim,seed,x,will_update,with_noise)` | `obj$simulate(nsim,seed,x,will_update,with_noise)` | `obj.simulate(nsim,seed,x,will_update,with_noise)` | `simulate(obj,nsim,seed,x[,will_update[,with_noise]])` | `simulate(obj,nsim,seed,X;will_update,with_noise)` / `simulate(obj,X;nsim=1,seed=123,…)` |
| Update | `mlpKriging_update(obj,y_u,X_u,…)` | `obj$update(y_u,X_u,…)` | `obj.update(y_u,X_u,…)` | `update(obj,y_u,X_u,…)` | `update!(obj,y_u,X_u)` |
| Update simulate | `mlpKriging_update_simulate(obj,y_u,X_u)` | `obj$update_simulate(y_u,X_u)` | `obj.update_simulate(y_u,X_u)` | `update_simulate(obj,y_u,X_u)` | `update_simulate(obj,y_u,X_u)` |
| Save | `mlpKriging_save(obj,file)` | `obj$save(file)` | `obj.save(file)` | `save(obj,file)` | `save(obj,file)` |
| Load | `mlpkriging_load(file)` | `load.MLPKriging(file)` / `load(file)` | `MLPKriging.load(file)` / `pylibkriging.load(file)` | `MLPKriging.load(file)` / `load_kriging(file)` | `load_mlp_kriging(file)` / `load(file)` |
| Summary | `mlpKriging_summary(obj)` | `print(obj)` / `summary(obj)` | `obj.summary()` | `summary(obj)` | `summary(obj)` |
| Log-likelihood | `mlpKriging_logLikelihood(obj)` | `obj$logLikelihood()` | `obj.logLikelihood()` | `logLikelihood(obj)` | `log_likelihood(obj)` |
| Log-likelihood function | `mlpKriging_logLikelihoodFun(obj,theta,…)` | `obj$logLikelihoodFun(theta,…)` | `obj.logLikelihoodFun(theta,…)` | `logLikelihoodFun(obj,theta,…)` | `log_likelihood_fun(obj,theta;…)` |
| `kernel` | `mlpKriging_kernel(obj)` | `obj$kernel()` | `obj.kernel()` | `kernel(obj)` | `kernel(obj)` |
| `feature_dim` | `mlpKriging_featureDim(obj)` | `obj$feature_dim()` | `obj.feature_dim()` | `feature_dim(obj)` | `feature_dim(obj)` |
| `hidden_dims` | `mlpKriging_hiddenDims(obj)` | `obj$hidden_dims()` | `obj.hidden_dims()` | `hidden_dims(obj)` | `hidden_dims(obj)` |
| `activation` | `mlpKriging_activation(obj)` | `obj$activation()` | `obj.activation()` | `activation(obj)` | `activation(obj)` |
| `objective` | `mlpKriging_objective(obj)` | `obj$objective()` | `obj.objective()` | `objective(obj)` | `objective(obj)` |
| `chol_jitter` / `model_chol_jitter` (fit / committed model) | `mlpKriging_chol_jitter(obj)` / `mlpKriging_model_chol_jitter(obj)` | `obj$chol_jitter()` / `obj$model_chol_jitter()` | `obj.chol_jitter()` / `obj.model_chol_jitter()` | `chol_jitter(obj)` / `model_chol_jitter(obj)` | `chol_jitter(obj)` / `model_chol_jitter(obj)` |
| `is_fitted` | `mlpKriging_isFitted(obj)` | `obj$is_fitted()` | `obj.is_fitted()` | `is_fitted(obj)` | `is_fitted(obj)` |
| `X` / `y` | `mlpKriging_X(obj)` / `mlpKriging_y(obj)` | `obj$X()` / `obj$y()` | `obj.X()` / `obj.y()` | `X(obj)` / `y(obj)` | `X(obj)` / `y(obj)` |
| `centerX` / `scaleX` | `mlpKriging_centerX(obj)` / `mlpKriging_scaleX(obj)` | `obj$centerX()` / `obj$scaleX()` | `obj.centerX()` / `obj.scaleX()` | `centerX(obj)` / `scaleX(obj)` | `centerX(obj)` / `scaleX(obj)` |
| `centerY` / `scaleY` | `mlpKriging_centerY(obj)` / `mlpKriging_scaleY(obj)` | `obj$centerY()` / `obj$scaleY()` | `obj.centerY()` / `obj.scaleY()` | `centerY(obj)` / `scaleY(obj)` | `centerY(obj)` / `scaleY(obj)` |
| `normalize` | `mlpKriging_normalize(obj)` | `obj$normalize()` | `obj.normalize()` | `normalize(obj)` | `normalize(obj)` |
| `regmodel` | `mlpKriging_regmodel(obj)` | `obj$regmodel()` | `obj.regmodel()` | `regmodel(obj)` | `regmodel(obj)` |
| `F`, `T`, `M`, `z` | `mlpKriging_F(obj)`, … | `obj$F()`, … | `obj.F()`, … | `F(obj)`, `T(obj)`, `M(obj)`, `z(obj)` | `F(obj)`, `T(obj)`, `M(obj)`, `z(obj)` |
| `beta`, `theta`, `sigma2` | `mlpKriging_beta(obj)`, … | `obj$beta()`, … | `obj.beta()`, … | `beta(obj)`, `theta(obj)`, `sigma2(obj)` | `beta(obj)`, `theta(obj)`, `sigma2(obj)` |
| `mlp_params` (flat network weights) | `mlpKriging_mlpParams(obj)` | `mlp_params(obj)` | `obj.mlp_params()` | `mlp_params(obj)` | `mlp_params(obj)` |

Explicit kernel ranges and network weights (used as is with `optim = "none"`, as starting values
otherwise), in the constructor and in `fit`: entries `theta` / `mlp_params` (numeric vectors) of
`parameters` in Python (dict), R (list) and Octave/MATLAB (struct), the other entries being tuning
options; keywords `theta=` / `mlp_params=` in Julia. (`warp_params` is the name of the WarpKriging
parameters; for MLPKriging it raises.) `copy()` is a deep copy of the model as it is, not a refit.

---

## NestedKriging

| Method | R (C++ fn) | R (object method) | Python | Octave/Matlab | Julia |
|---|---|---|---|---|---|
| Constructor + fit | `new_NestedKrigingFit(y,X,kernel,nb_groups,…)` | — | `NestedKriging(y,X,kernel,nb_groups=…,…)` | `NestedKriging(y,X,kernel,nb_groups,…)` | `NestedKriging(y,X,kernel,nb_groups;…)` |
| Fit (refit) | `nestedkriging_fit(obj,y,X,nb_groups,…)` | `obj$fit(y,X,nb_groups,…)` | `obj.fit(y,X,nb_groups,…)` | `obj.fit(y,X,nb_groups,…)` | `fit!(obj,y,X,nb_groups;…)` |
| Predict | `nestedkriging_predict(obj,x,…)` | `obj$predict(x,…)` | `obj.predict(x,…)` | `predict(obj,x,…)` | `predict(obj,X;…)` |
| Summary | `nestedkriging_summary(obj)` | `print(obj)` / `summary(obj)` | `obj.summary()` | `summary(obj)` | `summary(obj)` |
| Save / Load | `nestedkriging_save(obj,f)` / `nestedkriging_load(f)` | `save(obj,f)` / `load(f)` | `obj.save(f)` / `NestedKriging.load(f)` | `obj.save(f)` / `NestedKriging.load(f)` | `save(obj,f)` / `load_nested_kriging(f)` |
| `kernel` | `nestedkriging_kernel(obj)` | `obj$kernel()` | `obj.kernel()` | `kernel(obj)` | `kernel(obj)` |
| `aggregation` | `nestedkriging_aggregation(obj)` | `obj$aggregation()` | `obj.aggregation()` | `aggregation(obj)` | `aggregation(obj)` |
| `nb_groups` | `nestedkriging_nb_groups(obj)` | `obj$nb_groups()` | `obj.nb_groups()` | `nb_groups(obj)` | `nb_groups(obj)` |
| `groups` | `nestedkriging_groups(obj)` | `obj$groups()` (1-based) | `obj.groups()` (0-based) | `groups(obj)` (cell, 1-based) | `groups(obj)` (1-based) |
| `theta` | `nestedkriging_theta(obj)` | `obj$theta()` | `obj.theta()` | `theta(obj)` | `theta(obj)` |
| `sigma2` | `nestedkriging_sigma2(obj)` | `obj$sigma2()` | `obj.sigma2()` | `sigma2(obj)` | `sigma2(obj)` |
| `beta0` | `nestedkriging_beta0(obj)` | `obj$beta0()` | `obj.beta0()` | `beta0(obj)` | `beta0(obj)` |
| `objective` / `method` | `nestedkriging_objective(obj)` / `nestedkriging_method(obj)` | `obj$objective()` / `obj$method()` | `obj.objective()` / `obj.method()` | `objective(obj)` / `method(obj)` | `objective(obj)` / `method(obj)` |
| `warping` | `nestedkriging_warping(obj)` | `obj$warping()` | `obj.warping()` | `warping(obj)` | `warping(obj)` |
| `X` / `y` | `nestedkriging_X(obj)` / `nestedkriging_y(obj)` | `obj$X()` / `obj$y()` | `obj.X()` / `obj.y()` | `X(obj)` / `y(obj)` | `X(obj)` / `y(obj)` |
| `set_predict_chunk` | `nestedkriging_set_predict_chunk(obj,chunk)` | `obj$set_predict_chunk(chunk)` | `obj.set_predict_chunk(chunk)` | `set_predict_chunk(obj,chunk)` | `set_predict_chunk!(obj,chunk)` |
| `set_warp_subsample` | `nestedkriging_set_warp_subsample(obj,m)` | `obj$set_warp_subsample(m)` | `obj.set_warp_subsample(m)` | `set_warp_subsample(obj,m)` | `set_warp_subsample!(obj,m)` |

> `method` (after `warping`; Octave/Matlab 13th constructor / 9th `fit` argument): `"exact"` (default, per-group
> fits), or `"vecchia(m)"` / `"nystrom(k)"`: the common prior is estimated by one global Vecchia / Nystrom fit
> (with the given `objective`, no warping), then exact submodels are fitted.

> No `noise=`, no `normalize=` on `NestedKriging` — see [docs/math/Nested.md](../docs/math/Nested.md) for current limitations.

---

## MultiOutputKriging

`Y` is `n × q` (one column per output) and `X` is `n × d`, with the same rows. `output_model` is `"pca"`, `"pca(K)"`,
`"pca(v)"`, `"shared"`, `"separable"` or `"separable(<kernel>)"` (e.g. `"separable(matern5_2)"`, which needs the
output coordinates). Shapes are the same in every binding: `mean` and `stdev` are `m × q`, `cov` is
`mq × mq` over `vec(Y)` (the `m` points of output 1, then output 2, …), `mean_deriv` is `m × d × q` and `simulate` /
`update_simulate` return `m × q × nsim`.

| Method | R (object method) | Python | Octave/Matlab | Julia |
|---|---|---|---|---|
| Constructor + fit | `MultiOutputKriging(Y,X,kernel,output_model=…,…)` | `MultiOutputKriging(Y,X,kernel,output_model=…,…)` | `MultiOutputKriging(Y,X,kernel,output_model,…)` | `MultiOutputKriging(Y,X,kernel;output_model=…,…)` |
| Constructor (not fitted) | `MultiOutputKriging(kernel=…,output_model=…)` | `MultiOutputKriging(kernel,output_model)` | `MultiOutputKriging(kernel,output_model)` | `MultiOutputKriging(kernel;output_model=…)` |
| Fit | `fit(obj,Y,X,…)` | `obj.fit(Y,X,…)` | `fit(obj,Y,X,…)` | `fit!(obj,Y,X;…)` |
| Output coordinates | `obj$set_output_coordinates(t)` | `obj.set_output_coordinates(t)` | `set_output_coordinates(obj,t)` | `set_output_coordinates!(obj,t)` |
| Predict | `predict(obj,x,…)` → `list(mean,stdev,cov,mean_deriv)` | `obj.predict(X,…)` → `(mean,stdev,cov,mean_deriv)` | `[mean,stdev,cov,mean_deriv] = predict(obj,X,…)` | `predict(obj,X;…)` → `(mean,stdev,cov,mean_deriv)` |
| Simulate | `simulate(obj,nsim,seed,x,will_update)` | `obj.simulate(nsim,seed,X,will_update)` | `simulate(obj,int32(nsim),int32(seed),X,will_update)` | `simulate(obj,nsim,seed,X;will_update)` |
| Update simulate | `update_simulate(obj,Y_u,X_u)` | `obj.update_simulate(Y_u,X_u)` | `update_simulate(obj,Y_u,X_u)` | `update_simulate(obj,Y_u,X_u)` |
| Update | `update(obj,Y_u,X_u,refit)` | `obj.update(Y_u,X_u,refit)` | `update(obj,Y_u,X_u,refit)` | `update!(obj,Y_u,X_u;refit)` |
| Leave-one-out | `leaveOneOut(obj)`, `obj$leaveOneOutMat()` | `obj.leaveOneOut()`, `obj.leaveOneOutMat()` | `leaveOneOut(obj)`, `leaveOneOutMat(obj)` | `leave_one_out(obj)`, `leave_one_out_mat(obj)` |
| Leave-one-out function | `leaveOneOutFun(obj,theta,…)` | `obj.leaveOneOutFun(theta,…)` | `leaveOneOutFun(obj,theta,…)` | `leave_one_out_fun(obj,theta;…)` |
| Log-likelihood | `logLikelihood(obj)` | `obj.logLikelihood()` | `logLikelihood(obj)` | `log_likelihood(obj)` |
| Log-likelihood function | `logLikelihoodFun(obj,theta,…)` | `obj.logLikelihoodFun(theta,…)` | `logLikelihoodFun(obj,theta,…)` | `log_likelihood_fun(obj,theta;…)` |
| Covariance factors | `obj$predictCovFactors(x)` → `list(Cx,Sigma)` | `obj.predictCovFactors(X)` → `(Cx,Sigma)` | `[Cx,Sigma] = predictCovFactors(obj,X)` | `predict_cov_factors(obj,X)` → `(Cx,Sigma)` |
| Latent `Kriging` (`"pca"`) | `obj$component(k)` (1-based) | `obj.component(k)` (0-based) | `component(obj,k)` (1-based) | `component(obj,k)` (1-based) |
| Summary | `print(obj)` / `summary(obj)` | `obj.summary()` | `summary(obj)` | `summary(obj)` |
| Save | `save(obj,filename)` | `obj.save(filename)` | `save(obj,filename)` | `save(obj,filename)` |
| Load | `load(filename)`, `load.MultiOutputKriging(filename)` | `pylibkriging.load(filename)`, `MultiOutputKriging.load(filename)` | `load_kriging(filename)`, `MultiOutputKriging.load(filename)` | `load(filename)`, `load_multi_output_kriging(filename)` |
| **Accessors** | `obj$kernel()`, … | `obj.kernel()`, … | `kernel(obj)`, … | `kernel(obj)`, … |
| configuration | `kernel`, `output_model`, `regmodel`, `normalize`, `optim`, `objective` | same | same | same |
| data | `X`, `Y`, `nb_outputs`, `centerY`, `scaleY`, `output_coordinates` | same | same | same |
| `"shared"` / `"separable"` / `"separable(<kernel>)"` | `theta`, `sigma2`, `beta`, `output_cov` | same | same | same |
| `"separable(<kernel>)"` | `output_theta` | same | same | same |
| `"pca"` | `nb_components`, `pca_basis`, `pca_explained`, `pca_residual` | same | same | same |

> `parameters` only takes `theta` (one row per starting point), `is_theta_estim` and, for `"separable(<kernel>)"`,
> `output_theta` (Julia: the `theta=`, `is_theta_estim=` and `output_theta=` keywords; Octave/Matlab:
> `Params("theta", …, "output_theta", …)`). `"shared"` and `"separable"` accept `objective="LL"` or `"LOO"`,
> `"separable(<kernel>)"` only `"LL"`; `"pca"` forwards `objective` (`"LL"`, `"LOO"`, `"LMP"`) to each latent `Kriging`,
> fitted with `method="exact"`. As on `Kriging`, `theta`, `sigma2`, `beta`, `output_cov` and the `*Fun(theta)` functions are
> on the original scale of `X` and `Y` with `normalize=true` too (`leaveOneOutFun`: squared errors of each output divided by
> its `scaleY²`). With
> `"separable(<kernel>)"`, `logLikelihoodFun` takes θ followed by φ. A loaded model does not keep the last `simulate`:
> simulate again before `update_simulate`. No `noise=` yet.

---

## Python: scikit-learn estimators

`pylibkriging.sklearn` (`pip install pylibkriging[sklearn]`) wraps each class as a scikit-learn regressor implementing
`fit` / `predict`, `get_params` / `set_params` and `clone`, so it works in `Pipeline`, `GridSearchCV` and
`cross_val_score`:

| Estimator | Wraps |
|---|---|
| `KrigingRegressor` | `Kriging` |
| `WarpKrigingRegressor` | `WarpKriging` |
| `MLPKrigingRegressor` | `MLPKriging` |
| `NestedKrigingRegressor` | `NestedKriging` |
| `MultiOutputKrigingRegressor` | `MultiOutputKriging` (`y` of shape `(n, q)`) |

See [bindings/Python/README.md](Python/README.md#scikit-learn-compatible-estimators) for an example.

---

## Cross-language Load / Class detection

| Function | R | Python | Octave/Matlab | Julia |
|---|---|---|---|---|
| Detect saved class | `class_saved(file)` → `"Kriging"`, `"WarpKriging"`, `"MLPKriging"`, `"NestedKriging"`, `"MultiOutputKriging"` | — | `class_saved(file)` | — |
| Generic load | `load(file)` | `load(file)` | `load_kriging(file)` | `load(file)` |
| Load Kriging | `load.Kriging(file)` | `Kriging.load(file)` | `Kriging.load(file)` | `load_kriging(file)` |
| Load WarpKriging | `load.WarpKriging(file)` | `WarpKriging.load(file)` | `WarpKriging.load(file)` | `load_warp_kriging(file)` |
| Load MLPKriging | `load.MLPKriging(file)` | `MLPKriging.load(file)` | `MLPKriging.load(file)` | `load_mlp_kriging(file)` |
| Load NestedKriging | `load.NestedKriging(file)` | `NestedKriging.load(file)` | `NestedKriging.load(file)` | `load_nested_kriging(file)` |
| Load MultiOutputKriging | `load.MultiOutputKriging(file)` | `MultiOutputKriging.load(file)` | `MultiOutputKriging.load(file)` | `load_multi_output_kriging(file)` |

---

## Global settings

Static settings of the library, same names as in C++ (`Optim::`, `Parallel::`, `LinearAlgebra::`). The full list and their defaults: [docs/Settings.md](../docs/Settings.md). No environment variable since 2.0: the former `LK_*` variables are ignored.

| Settings | R | Python | Octave/Matlab | Julia |
|---|---|---|---|---|
| Optimizer (`set_max_iteration`, `set_max_restart`, tolerances, `set_log_level`, theta bounds…) | `optim_<name>(…)` | `Optim.<name>(…)` | `Optim.<name>(…)` | `JLibKriging.Optim.<name>(…)` |
| Threads (`set_num_threads_percent`, `set_thread_pool_size`, `set_blas_threads_min_n`, `set_omp_min_rows`…; in `Optim` before 2.0) | `parallel_<name>(…)` | `Parallel.<name>(…)` | `Parallel.<name>(…)` | `JLibKriging.Parallel.<name>(…)` |
| Cholesky (`set_chol_jitter`, `set_num_nugget`, `set_chol_warning`, `check_chol_rcond`…) | `linalg_<name>(…)` | `LinearAlgebra.<name>(…)` | `LinearAlgebra.<name>(…)` | `<name>(…)` |

`JLibKriging.Optim` is not exported, not to clash with the Optim.jl package. Julia module: `JLibKriging` when installed from JLibKriging.jl, `jlibkriging` in a build from this repository (same API).

---

## Worked notebooks

Each notebook fits the Branin 2D function with one class or option, in each language (the `MultiOutputKriging` one fits a curve-valued function instead).

| Example | Python | R | Julia | Octave |
|---|---|---|---|---|
| `Kriging` | [Python](Python/kriging_branin2d_py.ipynb) | [R](R/kriging_branin2d_r.ipynb) | [Julia](Julia/kriging_branin2d_julia.ipynb) | [Octave](Octave/kriging_branin2d_octave.ipynb) |
| `Kriging` with `method="vecchia(m)"` | [Python](Python/kriging_vecchia_branin2d_py.ipynb) | [R](R/kriging_vecchia_branin2d_r.ipynb) | [Julia](Julia/kriging_vecchia_branin2d_julia.ipynb) | [Octave](Octave/kriging_vecchia_branin2d_octave.ipynb) |
| `NestedKriging` | [Python](Python/nestedkriging_branin2d_py.ipynb) | [R](R/nestedkriging_branin2d_r.ipynb) | [Julia](Julia/nestedkriging_branin2d_julia.ipynb) | [Octave](Octave/nestedkriging_branin2d_octave.ipynb) |
| `Kriging` with an estimated nugget (`noise="nugget"`) | [Python](Python/nuggetkriging_branin2d_py.ipynb) | [R](R/nuggetkriging_branin2d_r.ipynb) | [Julia](Julia/nuggetkriging_branin2d_julia.ipynb) | — |
| `Kriging` with known noise variances (`noise=` vector) | [Python](Python/noisekriging_branin2d_py.ipynb) | [R](R/noisekriging_branin2d_r.ipynb) | [Julia](Julia/noisekriging_branin2d_julia.ipynb) | — |
| `MLPKriging` | [Python](Python/mlpkriging_branin2d_py.ipynb) | [R](R/mlpkriging_branin2d_r.ipynb) | [Julia](Julia/mlpkriging_branin2d_julia.ipynb) | [Octave](Octave/mlpkriging_branin2d_octave.ipynb) |
| `WarpKriging`, `none` warping | [Python](Python/warpkriging_none_branin2d_py.ipynb) | [R](R/warpkriging_none_branin2d_r.ipynb) | [Julia](Julia/warpkriging_none_branin2d_julia.ipynb) | [Octave](Octave/warpkriging_none_branin2d_octave.ipynb) |
| `WarpKriging`, `affine` warping | [Python](Python/warpkriging_affine_branin2d_py.ipynb) | [R](R/warpkriging_affine_branin2d_r.ipynb) | [Julia](Julia/warpkriging_affine_branin2d_julia.ipynb) | [Octave](Octave/warpkriging_affine_branin2d_octave.ipynb) |
| `WarpKriging`, `boxcox` warping | [Python](Python/warpkriging_boxcox_branin2d_py.ipynb) | [R](R/warpkriging_boxcox_branin2d_r.ipynb) | [Julia](Julia/warpkriging_boxcox_branin2d_julia.ipynb) | [Octave](Octave/warpkriging_boxcox_branin2d_octave.ipynb) |
| `WarpKriging`, `kumaraswamy` warping | [Python](Python/warpkriging_kumaraswamy_branin2d_py.ipynb) | [R](R/warpkriging_kumaraswamy_branin2d_r.ipynb) | [Julia](Julia/warpkriging_kumaraswamy_branin2d_julia.ipynb) | [Octave](Octave/warpkriging_kumaraswamy_branin2d_octave.ipynb) |
| `WarpKriging`, `neural_mono` warping | [Python](Python/warpkriging_neural_mono_branin2d_py.ipynb) | [R](R/warpkriging_neural_mono_branin2d_r.ipynb) | [Julia](Julia/warpkriging_neural_mono_branin2d_julia.ipynb) | [Octave](Octave/warpkriging_neural_mono_branin2d_octave.ipynb) |
| `WarpKriging`, `knots` warping | [Python](Python/warpkriging_knots_branin2d_py.ipynb) | [R](R/warpkriging_knots_branin2d_r.ipynb) | [Julia](Julia/warpkriging_knots_branin2d_julia.ipynb) | [Octave](Octave/warpkriging_knots_branin2d_octave.ipynb) |
| `WarpKriging`, `mlp` warping | [Python](Python/warpkriging_mlp_branin2d_py.ipynb) | [R](R/warpkriging_mlp_branin2d_r.ipynb) | [Julia](Julia/warpkriging_mlp_branin2d_julia.ipynb) | [Octave](Octave/warpkriging_mlp_branin2d_octave.ipynb) |
| `WarpKriging`, `categorical` warping | [Python](Python/warpkriging_categorical_branin2d_py.ipynb) | [R](R/warpkriging_categorical_branin2d_r.ipynb) | [Julia](Julia/warpkriging_categorical_branin2d_julia.ipynb) | [Octave](Octave/warpkriging_categorical_branin2d_octave.ipynb) |
| `WarpKriging`, `ordinal` warping | [Python](Python/warpkriging_ordinal_branin2d_py.ipynb) | [R](R/warpkriging_ordinal_branin2d_r.ipynb) | [Julia](Julia/warpkriging_ordinal_branin2d_julia.ipynb) | [Octave](Octave/warpkriging_ordinal_branin2d_octave.ipynb) |
| `MultiOutputKriging` (`"pca"`, `"shared"`, `"separable"`, `"separable(matern5_2)"`, save/load) on a damped-oscillation curve | [Python](Python/multioutputkriging_py.ipynb) | [R](R/multioutputkriging_r.ipynb) | [Julia](Julia/multioutputkriging_julia.ipynb) | [Octave](Octave/multioutputkriging_octave.ipynb) |

The `nuggetkriging_*` and `noisekriging_*` notebooks keep the names of the classes that were merged into `Kriging`; they
use `Kriging` with `noise=`. Other notebooks: [docs/math](../docs/math) (large-design methods against exact Cholesky) and
[docs/comparisons](../docs/comparisons) (other packages).
