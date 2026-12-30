"""Benchmark pylibkriging against GPy, scikit-learn, GPyTorch, SMT and
OpenTURNS on the shared datasets produced by make_datasets.py.

Common modelling choices (as close as each API allows):
  * Matern 5/2 anisotropic (ARD) kernel
  * constant trend / mean, estimated
  * interpolation (no nugget beyond numerical jitter)
  * hyperparameters by maximum likelihood

pylibkriging/DiceKriging/RobustGaSP derive their correlation-length search
range from the actual data (either internally, or because their default
optimizer bounds are computed from the input range), so they cope with
both normalized ([0,1]^d) and raw-physical-unit domains (e.g. `borehole`,
whose 8 dimensions span 5+ orders of magnitude) out of the box. GPy,
scikit-learn, OpenTURNS and GPyTorch don't: left at their literal defaults
(length_scale/theta0 = 1 in the *raw* input units, single-start
optimization), they silently converge to a near-constant predictor
whenever the data isn't already O(1)-scaled or has short correlation
lengths relative to that. `_length_scale_init` derives a data-range-aware
initial guess/bounds for these four so the comparison reflects each
package's actual fitting quality rather than a scale mismatch; sklearn,
GPy and GPyTorch also get a few optimizer restarts (`n_restarts_optimizer=0`,
sklearn's own default, is a well-known trap for multimodal likelihoods).

Each fit runs in a subprocess with a wall-clock budget (--budget, default
300 s); failures and timeouts are recorded, never fatal. After
--max-timeouts (default 2) consecutive timeouts of a package on a
(function, n), its remaining repetitions are not run and are recorded as
"skipped": SMT timed out on all 10 repetitions of borehole and hartmann6
at n = 1000, 100 of its ~250 minutes. What a package prints (SMT prints
the eigenvalues of every correlation matrix whose Cholesky fails, ~800k
lines per CI job) is discarded; tracebacks (stderr) are kept. Rows are
written to the CSV as they come, so that a job cut short keeps them.

Output: results/python.csv with columns
  func,d,n,rep,package,fit_time,pred_time,rmse,q2,nlpd,status
"""
import argparse
import contextlib
import glob
import multiprocessing as mp
import os
import time
import traceback

import numpy as np

JITTER = 1e-10
N_RESTARTS = 5


def _length_scale_init(X):
    """Per-dimension (init, lower, upper) for an ARD length-scale, derived
    from the actual column range so a length_scale=1 default doesn't
    silently degenerate on non-O(1)-scaled or short-correlation-length
    domains (see module docstring)."""
    rng = X.max(axis=0) - X.min(axis=0)
    rng = np.where(rng > 0, rng, 1.0)
    return rng * 0.1, rng * 1e-4, rng * 1e2


# ----------------------------------------------------------------- adapters
def fit_pylibkriging(X, y):
    import pylibkriging as lk
    t0 = time.perf_counter()
    m = lk.Kriging(y, X, "matern5_2", "constant", False, "BFGS", "LL")
    return m, time.perf_counter() - t0


def fit_pylibkriging_default(X, y):
    import pylibkriging as lk
    t0 = time.perf_counter()
    m = lk.Kriging(y, X, "matern5_2")  # optim: "BFGS4" since 2.0, "BFGS" before
    return m, time.perf_counter() - t0


def pred_pylibkriging(m, Xt):
    p = m.predict(Xt, True, False, False)
    return np.asarray(p[0]).ravel(), np.asarray(p[1]).ravel()


def fit_sklearn(X, y):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern
    init, lo, hi = _length_scale_init(X)
    k = ConstantKernel(1.0, (1e-5, 1e7)) * Matern(
        length_scale=init,
        length_scale_bounds=list(zip(lo, hi)), nu=2.5)
    t0 = time.perf_counter()
    m = GaussianProcessRegressor(kernel=k, alpha=JITTER, normalize_y=True,
                                 n_restarts_optimizer=N_RESTARTS).fit(X, y)
    return m, time.perf_counter() - t0


def pred_sklearn(m, Xt):
    mu, sd = m.predict(Xt, return_std=True)
    return mu.ravel(), sd.ravel()


def fit_gpy(X, y):
    import GPy
    init, lo, hi = _length_scale_init(X)
    k = GPy.kern.Matern52(input_dim=X.shape[1], ARD=True, lengthscale=init)
    for i in range(X.shape[1]):
        k.lengthscale[i:i + 1].constrain_bounded(lo[i], hi[i], warning=False)
    t0 = time.perf_counter()
    m = GPy.models.GPRegression(X, y.reshape(-1, 1), k)
    m.Gaussian_noise.variance = JITTER
    m.Gaussian_noise.variance.fix()
    m.optimize_restarts(num_restarts=N_RESTARTS, verbose=False,
                         robust=True)
    return m, time.perf_counter() - t0


def pred_gpy(m, Xt):
    mu, var = m.predict(Xt, include_likelihood=False)
    return mu.ravel(), np.sqrt(np.maximum(var.ravel(), 0))


def fit_smt(X, y):
    from smt.surrogate_models import KRG
    t0 = time.perf_counter()
    m = KRG(corr="matern52", theta0=[1e-2] * X.shape[1],
            print_global=False)
    m.set_training_values(X, y)
    m.train()
    return m, time.perf_counter() - t0


def pred_smt(m, Xt):
    mu = m.predict_values(Xt).ravel()
    var = m.predict_variances(Xt).ravel()
    return mu, np.sqrt(np.maximum(var, 0))


def fit_openturns(X, y):
    import openturns as ot
    d = X.shape[1]
    init, lo, hi = _length_scale_init(X)
    t0 = time.perf_counter()
    cov = ot.MaternModel(list(init), [1.0], 2.5)
    basis = ot.ConstantBasisFactory(d).build()
    algo = ot.KrigingAlgorithm(ot.Sample(X), ot.Sample(y.reshape(-1, 1)),
                               cov, basis)
    try:
        algo.setOptimizationBounds(ot.Interval(list(lo), list(hi)))
    except Exception:
        pass  # OT version optimizes a different parameter count; keep the
              # corrected initial scale, which is the dominant fix.
    algo.run()
    return algo.getResult(), time.perf_counter() - t0


def pred_openturns(res, Xt):
    import openturns as ot
    meta = res.getMetaModel()
    mu = np.asarray(meta(ot.Sample(Xt))).ravel()
    var = np.asarray(
        res.getConditionalMarginalVariance(ot.Sample(Xt))).ravel()
    return mu, np.sqrt(np.maximum(var, 0))


def fit_gpytorch(X, y):
    import torch
    import gpytorch

    init, lo, hi = _length_scale_init(X)
    train_x = torch.tensor(X, dtype=torch.float64)
    # standardized like sklearn's normalize_y=True: the outputscale starts at 1
    # and Adam's 100 steps cannot reach the scale of raw outputs (branin: variance ~ 1e4)
    y_mean, y_std = float(np.mean(y)), float(np.std(y)) or 1.0
    train_y = torch.tensor((y - y_mean) / y_std, dtype=torch.float64)

    class ExactGPModel(gpytorch.models.ExactGP):
        def __init__(self, train_x, train_y, likelihood):
            super().__init__(train_x, train_y, likelihood)
            self.mean_module = gpytorch.means.ConstantMean()
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.MaternKernel(
                    nu=2.5, ard_num_dims=train_x.shape[1]))

        def forward(self, x):
            return gpytorch.distributions.MultivariateNormal(
                self.mean_module(x), self.covar_module(x))

    # GaussianLikelihood's default noise constraint is GreaterThan(1e-4): setting
    # the JITTER (1e-10) noise below it raised a RuntimeError, so every GPyTorch
    # fit ended in "error". Lower the bound to 0 to fix the noise at JITTER.
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(0.0))
    likelihood.noise = JITTER
    likelihood.noise_covar.raw_noise.requires_grad_(False)
    model = ExactGPModel(train_x, train_y, likelihood)
    # the data are float64: the modules' parameters default to float32
    model.double()
    likelihood.double()
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    t0 = time.perf_counter()
    model.train()
    likelihood.train()
    best_loss, best_state = float("inf"), None
    for restart in range(N_RESTARTS):
        # Same data-range-aware init as sklearn/GPy/OpenTURNS (see module
        # docstring); random within (lo, hi) on restarts > 0.
        start = init if restart == 0 else lo + np.random.rand(len(init)) * (hi - lo)
        with torch.no_grad():
            model.covar_module.base_kernel.lengthscale = torch.tensor(
                start, dtype=torch.float64)
            model.covar_module.outputscale = torch.tensor(1.0, dtype=torch.float64)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        loss = None
        for _ in range(100):
            optimizer.zero_grad()
            loss = -mll(model(train_x), train_y)
            loss.backward()
            optimizer.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return (model, likelihood, y_mean, y_std), time.perf_counter() - t0


def pred_gpytorch(m, Xt):
    import torch
    import gpytorch
    model, likelihood, y_mean, y_std = m
    model.eval()
    likelihood.eval()
    test_x = torch.tensor(Xt, dtype=torch.float64)
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred = likelihood(model(test_x))
    return (pred.mean.numpy() * y_std + y_mean,
            pred.stddev.numpy() * y_std)


PACKAGES = {
    "pylibkriging": (fit_pylibkriging, pred_pylibkriging),
    # the same adapter for other builds of the package, each installed in its own
    # environment by bench-comparison.yml: the wheel of the last GitHub release,
    # and the checked-out commit
    "pylibkriging-rc": (fit_pylibkriging, pred_pylibkriging),
    "pylibkriging-ref": (fit_pylibkriging, pred_pylibkriging),
    # the checked-out commit with the default optimizer
    "pylibkriging-ref-default": (fit_pylibkriging_default, pred_pylibkriging),
    "sklearn": (fit_sklearn, pred_sklearn),
    "GPy": (fit_gpy, pred_gpy),
    "SMT": (fit_smt, pred_smt),
    "OpenTURNS": (fit_openturns, pred_openturns),
    "GPyTorch": (fit_gpytorch, pred_gpytorch),
}


# ----------------------------------------------------------------- harness
def metrics(y, mu, sd):
    rmse = float(np.sqrt(np.mean((y - mu) ** 2)))
    q2 = float(1 - np.sum((y - mu) ** 2) / np.sum((y - np.mean(y)) ** 2))
    s2 = np.maximum(sd, 1e-12) ** 2
    nlpd = float(np.mean(0.5 * np.log(2 * np.pi * s2)
                         + 0.5 * (y - mu) ** 2 / s2))
    return rmse, q2, nlpd


def one_task(pkg, paths, queue):
    try:
        X = np.loadtxt(paths["X_train"], delimiter=",", ndmin=2)
        y = np.loadtxt(paths["y_train"], delimiter=",")
        Xt = np.loadtxt(paths["X_test"], delimiter=",", ndmin=2)
        yt = np.loadtxt(paths["y_test"], delimiter=",")
        fit, pred = PACKAGES[pkg]
        with open(os.devnull, "w") as devnull, \
                contextlib.redirect_stdout(devnull):
            model, fit_time = fit(X, y)
            t0 = time.perf_counter()
            mu, sd = pred(model, Xt)
            pred_time = time.perf_counter() - t0
        rmse, q2, nlpd = metrics(yt, mu, sd)
        queue.put((fit_time, pred_time, rmse, q2, nlpd, "ok"))
    except Exception:
        traceback.print_exc()
        queue.put((np.nan,) * 5 + ("error",))


def run_with_budget(pkg, paths, budget):
    queue = mp.Queue()
    p = mp.Process(target=one_task, args=(pkg, paths, queue))
    p.start()
    p.join(budget)
    if p.is_alive():
        p.terminate()
        p.join()
        return (np.nan,) * 5 + ("timeout",)
    return queue.get() if not queue.empty() else (np.nan,) * 5 + ("crash",)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/python.csv")
    ap.add_argument("--budget", type=float, default=300.0)
    ap.add_argument("--max-timeouts", type=int, default=2,
                    help="consecutive timeouts of a package on a (func, n) "
                         "after which its other repetitions are skipped "
                         "(0: never skip)")
    ap.add_argument("--packages", default=",".join(k for k in PACKAGES if not k.startswith("pylibkriging-")))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out = open(args.out, "w")
    out.write("func,d,n,rep,package,fit_time,pred_time,rmse,q2,nlpd,status\n")
    timeouts = {}  # (func, n, pkg) -> consecutive timeouts
    for xtr in sorted(glob.glob(
            os.path.join(args.data, "*", "n*", "rep*", "X_train.csv"))):
        rdir = os.path.dirname(xtr)
        ndir = os.path.dirname(rdir)
        fdir = os.path.dirname(ndir)
        func = os.path.basename(fdir)
        n = int(os.path.basename(ndir)[1:])
        rep = int(os.path.basename(rdir)[3:])
        paths = {"X_train": xtr,
                 "y_train": os.path.join(rdir, "y_train.csv"),
                 "X_test": os.path.join(fdir, "X_test.csv"),
                 "y_test": os.path.join(fdir, "y_test.csv")}
        d = np.loadtxt(xtr, delimiter=",", ndmin=2).shape[1]
        for pkg in args.packages.split(","):
            key = (func, n, pkg)
            if 0 < args.max_timeouts <= timeouts.get(key, 0):
                res = (np.nan,) * 5 + ("skipped",)
            else:
                res = run_with_budget(pkg, paths, args.budget)
                timeouts[key] = timeouts.get(key, 0) + 1 \
                    if res[-1] == "timeout" else 0
            row = f"{func},{d},{n},{rep},{pkg}," + ",".join(str(v) for v in res)
            out.write(row + "\n")
            out.flush()
            print(row, flush=True)
    out.close()


if __name__ == "__main__":
    main()
