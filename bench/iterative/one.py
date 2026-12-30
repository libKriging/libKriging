#!/usr/bin/env python3
"""One fit + predict of the iterative study: one.py <method> <n> <d> <seed>

Prints one CSV line. Methods: any libKriging fit method ("exact",
"iterative", "iterative(30,100)"...), or gpytorch-<chol|cg>-<noise>.
Same tensor-product Matern 5/2 kernel, constant trend, one optimizer start,
float64, one thread (set OMP_NUM_THREADS=1).
"""
import math
import sys
import time

import numpy as np

HEADER = "method,n,d,seed,t_fit,t_pred,rmse_rel,cover95,ll_est,ll_exact,theta"


def f(X):
    d = X.shape[1]
    w = 1.0 + 5.0 * np.arange(d)[::-1] / max(d - 1, 1)  # from 6 (active) to 1 (almost linear)
    return np.sin(w * X + np.arange(d)).sum(1) + 2.0 * X[:, 0] * X[:, 1]


def fit_libkriging(method, X, y, T):
    import pylibkriging as lk
    pm = "exact" if method == "exact" else "iterative"
    t0 = time.time()
    k = lk.Kriging(y, X, "matern5_2", optim="BFGS", method=method)
    t1 = time.time()
    p = k.predict(T, method=pm)
    t2 = time.time()
    return k.theta().ravel(), k.logLikelihood(method=pm), np.ravel(p[0]), np.ravel(p[1]), t1 - t0, t2 - t1


def fit_gpytorch(spec, X, y, T, iters=50):
    import gpytorch
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    _, solver, noise = spec.split("-", 2)

    class ProductMatern52(gpytorch.kernels.Kernel):
        has_lengthscale = True

        def forward(self, a, b, diag=False, **kw):
            a, b = a / self.lengthscale, b / self.lengthscale
            u = (a - b).abs() if diag else (a.unsqueeze(-2) - b.unsqueeze(-3)).abs()
            u = math.sqrt(5.0) * u
            return ((1 + u + u * u / 3).log() - u).sum(-1).exp()

    class GP(gpytorch.models.ExactGP):
        def __init__(self, tx, ty, lik):
            super().__init__(tx, ty, lik)
            self.mean_module = gpytorch.means.ConstantMean()
            self.covar_module = gpytorch.kernels.ScaleKernel(ProductMatern52(ard_num_dims=tx.shape[1]))

        def forward(self, x):
            return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

    m, s = y.mean(), y.std()
    tx, ty, tt = torch.tensor(X), torch.tensor((y - m) / s), torch.tensor(T)
    lik = gpytorch.likelihoods.GaussianLikelihood(noise_constraint=gpytorch.constraints.GreaterThan(0.0))
    lik.noise = float(noise)
    lik.noise_covar.raw_noise.requires_grad_(False)
    model = GP(tx, ty, lik)
    chol = 10**9 if solver == "chol" else 0
    with gpytorch.settings.max_cholesky_size(chol):  # every other setting at its default
        t0 = time.time()
        model.train(), lik.train()
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.1)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, model)
        for _ in range(iters):
            opt.zero_grad()
            loss = -mll(model(tx), ty)
            loss.backward()
            opt.step()
        t1 = time.time()
        model.eval(), lik.eval()
        with torch.no_grad():
            p = model(tt)
            mean, var = p.mean.numpy(), p.variance.clamp_min(0).numpy()
        t2 = time.time()
    n = len(y)
    theta = model.covar_module.base_kernel.lengthscale.detach().numpy().ravel()
    return theta, -loss.item() * n - n * math.log(s), mean * s + m, np.sqrt(var) * s, t1 - t0, t2 - t1


def ll_exact(theta, X, y):
    """Exact concentrated log-likelihood at theta: the common yardstick of the estimated theta."""
    import pylibkriging as lk
    k = lk.Kriging(y, X, "matern5_2", optim="none",
                   parameters={"theta": theta.reshape(1, -1), "is_theta_estim": False})
    return k.logLikelihood()


def main():
    method, n, d, seed = sys.argv[1], *map(int, sys.argv[2:5])
    rng = np.random.default_rng(1000 * seed + d)
    T = rng.random((500, d))
    X = rng.random((n, d))
    y, yt = f(X), f(T)
    run = fit_gpytorch if method.startswith("gpytorch") else fit_libkriging
    theta, ll, mean, sd, tf, tp = run(method, X, y, T)
    rmse = np.sqrt(np.mean((mean - yt) ** 2)) / yt.std()
    cover = np.mean(np.abs(mean - yt) <= 1.96 * sd)
    print('CSV:"%s",%d,%d,%d,%.3f,%.3f,%.3e,%.3f,%.1f,%.1f,"%s"' % (
        method, n, d, seed, tf, tp, rmse, cover, ll, ll_exact(theta, X, y),
        " ".join("%.3g" % v for v in theta)), flush=True)


if __name__ == "__main__":
    main()
