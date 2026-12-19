# Values of pylibkriging on a fixed problem, for compare_values.py, which
# compares them with the other bindings and with C++ (values_cpp.cpp).
# Every model is built with optim="none" and fixed hyperparameters, so the
# values do not depend on an optimizer; the simulations use the seed of the
# C++ generator, hence the same draws in every binding. The scenario is the
# same in every values_* script: change them together.
# Writes one "<key>\t<v1,v2,...>" line per value (%.17g, matrices column-major).
# Usage: python3 values_python.py <output file>
import sys

import numpy as np
import pylibkriging as lk

i = np.arange(12)
X = np.column_stack([np.mod(0.13 + 0.37 * i, 1.0), np.mod(0.29 + 0.61 * i, 1.0)])
y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
Xn = np.array([[0.05, 0.95], [0.5, 0.5], [0.77, 0.21]])
theta = np.array([[0.3, 0.4]])
fixed = {"theta": theta, "is_theta_estim": False}
fixed_nugget = dict(fixed, sigma2=1.0, is_sigma2_estim=False, nugget=0.01, is_nugget_estim=False)
noise = np.full(12, 0.01)
with_noise = np.full(3, 0.02)

out = []


def put(key, value):
    v = np.asarray(value, dtype=float).flatten(order="F")
    out.append("%s\t%s" % (key, ",".join("%.17g" % x for x in v)))


def kriging(**kw):
    return lk.Kriging(y, X, "gauss", "constant", False, "none", "LL", **kw)


# noise-free, exact
k0 = kriging(parameters=fixed)
put("k0.sigma2", k0.sigma2())
put("k0.beta", k0.beta())
p = k0.predict(Xn, True, False, False)
put("k0.predict.mean", p[0])
put("k0.predict.stdev", p[1])
put("k0.logLikelihoodFun", k0.logLikelihoodFun(theta.ravel(), False)[0])
put("k0.simulate", k0.simulate(2, 123, Xn))
put("k0.simulate.vecchia", k0.simulate(2, 123, Xn, method="vecchia(4)"))

# nugget model: noisy response by default, latent process with with_noise=False
kn = kriging(parameters=fixed_nugget, noise="nugget")
p = kn.predict(Xn, True, False, False)
put("kn.predict.mean", p[0])
put("kn.predict.stdev", p[1])
put("kn.logLikelihoodFun.theta", kn.logLikelihoodFun(theta.ravel(), False)[0])
put("kn.simulate", kn.simulate(2, 123, Xn))
put("kn.simulate.latent", kn.simulate(2, 123, Xn, with_noise=False))
put("kn.simulate.vecchia", kn.simulate(2, 123, Xn, method="vecchia(4)"))

# heterogeneous noise: latent process by default, with_noise in variances
kh = kriging(parameters=dict(fixed, sigma2=1.0, is_sigma2_estim=False), noise=noise)
p = kh.predict(Xn, True, False, False)
put("kh.predict.mean", p[0])
put("kh.predict.stdev", p[1])
put("kh.simulate", kh.simulate(2, 123, Xn))
put("kh.simulate.noise", kh.simulate(2, 123, Xn, with_noise=with_noise))

# approximate fits, the method passed again afterwards
kv = kriging(parameters=fixed, method="vecchia(4)")
p = kv.predict(Xn, True, False, False, method="vecchia")
put("kv.predict.mean", p[0])
put("kv.predict.stdev", p[1])
put("kv.simulate", kv.simulate(2, 123, Xn, method="vecchia"))
kny = kriging(parameters=fixed_nugget, noise="nugget", method="nystrom(6)")
p = kny.predict(Xn, True, False, False, method="nystrom")
put("kny.predict.mean", p[0])
put("kny.predict.stdev", p[1])
put("kny.simulate", kny.simulate(2, 123, Xn, method="nystrom"))
put("kny.simulate.latent", kny.simulate(2, 123, Xn, with_noise=False, method="nystrom"))

# WarpKriging: default warp parameters, theta fixed (optim "none"), with and
# without per-observation noise; simulate with_noise in variances
warping = ["kumaraswamy", "boxcox"]


def warp(**kw):
    return lk.WarpKriging(y, X, warping, "gauss", "constant", False, "none", "LL", **kw)


wk = warp(parameters={"theta": theta.ravel()})
p = wk.predict(Xn, True, False, False)
put("wk.predict.mean", p[0])
put("wk.predict.stdev", p[1])
put("wk.simulate", wk.simulate(2, 123, Xn))
put("wk.simulate.noise", wk.simulate(2, 123, Xn, with_noise=with_noise))
wkh = warp(parameters={"theta": theta.ravel()}, noise=noise)
p = wkh.predict(Xn, True, False, False)
put("wkh.predict.mean", p[0])
put("wkh.predict.stdev", p[1])
put("wk.empty_noise.predict.mean", warp(parameters={"theta": theta.ravel()}, noise=None).predict(Xn, False, False, False)[0])

# MLPKriging: optim "none" keeps the initial network (weights drawn by C++
# with a fixed seed) and theta; the bindings cannot fix them otherwise
mk = lk.MLPKriging(y, X, [3], 2, "tanh", "gauss", "constant", False, "none", "LL")
p = mk.predict(Xn, True, False, False)
put("mk.predict.mean", p[0])
put("mk.predict.stdev", p[1])
put("mk.simulate", mk.simulate(2, 123, Xn))
put("mk.simulate.noise", mk.simulate(2, 123, Xn, with_noise=with_noise))

# MLPKriging with explicit theta and network weights (17 weights for d=2, hidden [3], d_out 2)
w = np.array([((k * 7) % 11 - 5) / 10 for k in range(1, 18)])
mke = lk.MLPKriging(y, X, [3], 2, "tanh", "gauss", "constant", False, "none", "LL",
                    {"theta": np.array([0.3, 0.4]), "warp_params": w})
put("mke.theta", mke.theta())
put("mke.warp_params", mke.warp_params())
p = mke.predict(Xn, True, False, False)
put("mke.predict.mean", p[0])
put("mke.predict.stdev", p[1])
put("mke.simulate", mke.simulate(2, 123, Xn))
mke.fit(y, X, "constant", False, "none", "LL", {"theta": np.array([0.5, 0.6]), "warp_params": -w})
put("mke.fit.theta", mke.theta())
put("mke.fit.predict.mean", mke.predict(Xn, False, False, False)[0])

# the "nothing" value of the language for an optional argument: as if omitted
put("k0.empty_noise.predict.mean", kriging(parameters=fixed, noise=None).predict(Xn, False, False, False)[0])

with open(sys.argv[1], "w") as f:
    f.write("\n".join(out) + "\n")
