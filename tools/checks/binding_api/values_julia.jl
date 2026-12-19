# Values of jlibkriging on a fixed problem, for compare_values.py: the
# scenario of values_python.py (keep them together), same output format.
# Usage: julia --project=bindings/Julia/jlibkriging values_julia.jl <output file>
using Printf
using jlibkriging

# a Vector, not the range 0:11: arithmetic on a range is computed in extended
# precision (TwicePrecision), so 0.37 .* (0:11) differs from the other
# languages by an ulp, enough to reorder the Vecchia neighbors of this grid
i = collect(0.0:11.0)
X = hcat(mod.(0.13 .+ 0.37 .* i, 1.0), mod.(0.29 .+ 0.61 .* i, 1.0))
y = sin.(3 .* X[:, 1]) .+ X[:, 2] .^ 2
Xn = [0.05 0.95; 0.5 0.5; 0.77 0.21]
theta = [0.3, 0.4]
fixed = (theta=theta, is_theta_estim=false)
fixed_sigma2 = (fixed..., sigma2=1.0, is_sigma2_estim=false)
fixed_nugget = (fixed_sigma2..., nugget=0.01, is_nugget_estim=false)
noise = fill(0.01, 12)
with_noise = fill(0.02, 3)

out = String[]
put(key, value) = push!(out, key * "\t" * join([@sprintf("%.17g", v) for v in vec(collect(Float64, value))], ","))
kriging(; kw...) = Kriging(y, X, "gauss"; regmodel="constant", normalize=false, optim="none", objective="LL", kw...)

k0 = kriging(; fixed...)
put("k0.sigma2", jlibkriging.sigma2(k0))
put("k0.beta", jlibkriging.beta(k0))
p = predict(k0, Xn; return_stdev=true)
put("k0.predict.mean", p.mean)
put("k0.predict.stdev", p.stdev)
put("k0.logLikelihoodFun", log_likelihood_fun(k0, theta).ll)
put("k0.simulate", simulate(k0, 2, 123, Xn))
put("k0.simulate.vecchia", simulate(k0, 2, 123, Xn; method="vecchia(4)"))

kn = kriging(; fixed_nugget..., noise="nugget")
p = predict(kn, Xn; return_stdev=true)
put("kn.predict.mean", p.mean)
put("kn.predict.stdev", p.stdev)
put("kn.logLikelihoodFun.theta", log_likelihood_fun(kn, theta).ll)
put("kn.simulate", simulate(kn, 2, 123, Xn))
put("kn.simulate.latent", simulate(kn, 2, 123, Xn; with_noise=false))
put("kn.simulate.vecchia", simulate(kn, 2, 123, Xn; method="vecchia(4)"))

kh = kriging(; fixed_sigma2..., noise=noise)
p = predict(kh, Xn; return_stdev=true)
put("kh.predict.mean", p.mean)
put("kh.predict.stdev", p.stdev)
put("kh.simulate", simulate(kh, 2, 123, Xn))
put("kh.simulate.noise", simulate(kh, 2, 123, Xn; with_noise=with_noise))

kv = kriging(; fixed..., method="vecchia(4)")
p = predict(kv, Xn; return_stdev=true, method="vecchia")
put("kv.predict.mean", p.mean)
put("kv.predict.stdev", p.stdev)
put("kv.simulate", simulate(kv, 2, 123, Xn; method="vecchia"))
kny = kriging(; fixed_nugget..., noise="nugget", method="nystrom(6)")
p = predict(kny, Xn; return_stdev=true, method="nystrom")
put("kny.predict.mean", p.mean)
put("kny.predict.stdev", p.stdev)
put("kny.simulate", simulate(kny, 2, 123, Xn; method="nystrom"))
put("kny.simulate.latent", simulate(kny, 2, 123, Xn; with_noise=false, method="nystrom"))

warping = ["kumaraswamy", "boxcox"]
warp(; kw...) = WarpKriging(y, X, warping, "gauss"; regmodel="constant", normalize=false, optim="none", objective="LL", kw...)
wk = warp(; theta=theta)
p = predict(wk, Xn; return_stdev=true)
put("wk.predict.mean", p.mean)
put("wk.predict.stdev", p.stdev)
put("wk.simulate", simulate(wk, 2, 123, Xn))
put("wk.simulate.noise", simulate(wk, 2, 123, Xn; with_noise=with_noise))
wkh = warp(; theta=theta, noise=noise)
p = predict(wkh, Xn; return_stdev=true)
put("wkh.predict.mean", p.mean)
put("wkh.predict.stdev", p.stdev)
put("wk.empty_noise.predict.mean", predict(warp(; theta=theta, noise=nothing), Xn; return_stdev=false).mean)

mk = MLPKriging(y, X, [3], 2; activation="tanh", kernel="gauss", regmodel="constant", normalize=false,
                optim="none", objective="LL")
p = predict(mk, Xn; return_stdev=true)
put("mk.predict.mean", p.mean)
put("mk.predict.stdev", p.stdev)
put("mk.simulate", simulate(mk, 2, 123, Xn))
put("mk.simulate.noise", simulate(mk, 2, 123, Xn; with_noise=with_noise))

# MLPKriging with explicit theta and network weights (17 weights for d=2, hidden [3], d_out 2)
w = [((k * 7) % 11 - 5) / 10 for k in 1:17]
mke = MLPKriging(y, X, [3], 2; activation="tanh", kernel="gauss", regmodel="constant", normalize=false,
                 optim="none", objective="LL", theta=[0.3, 0.4], warp_params=w)
put("mke.theta", jlibkriging.theta(mke))
put("mke.warp_params", warp_params(mke))
p = predict(mke, Xn; return_stdev=true)
put("mke.predict.mean", p.mean)
put("mke.predict.stdev", p.stdev)
put("mke.simulate", simulate(mke, 2, 123, Xn))
fit!(mke, y, X; regmodel="constant", normalize=false, optim="none", objective="LL",
     theta=[0.5, 0.6], warp_params=-w)
put("mke.fit.theta", jlibkriging.theta(mke))
put("mke.fit.predict.mean", predict(mke, Xn; return_stdev=false).mean)

# nothing is the "nothing" value of Julia
put("k0.empty_noise.predict.mean", predict(kriging(; fixed..., noise=nothing), Xn; return_stdev=false).mean)

open(ARGS[1], "w") do f
    write(f, join(out, "\n") * "\n")
end
