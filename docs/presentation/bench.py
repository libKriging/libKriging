"""Timing / accuracy data for libKriging-ioslides.Rmd (written to data/*.csv).

Usage: python bench.py [large|update|sklearn|moon ...]   (default: all)
Requires pylibkriging >= 2.0, numpy, scikit-learn. Run on an otherwise idle machine.
"""
import csv, os, sys, time, warnings
import numpy as np
import pylibkriging as lk

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", name, flush=True)


def h3(X):
    return np.sin(2 * np.pi * X[:, 0]) + X[:, 1] ** 2 + 0.5 * X[:, 2]


def borehole(U):
    lo = np.array([0.05, 100, 63070, 990, 63.1, 700, 1120, 9855])
    hi = np.array([0.15, 50000, 115600, 1110, 116, 820, 1680, 12045])
    rw, r, Tu, Hu, Tl, Hl, L, Kw = (lo + U * (hi - lo)).T
    lr = np.log(r / rw)
    return 2 * np.pi * Tu * (Hu - Hl) / (lr * (1 + 2 * L * Tu / (lr * rw**2 * Kw) + Tu / Tl))


def bench_large(sizes=(500, 1000, 2000, 4000)):
    rng = np.random.default_rng(1)
    Xt = rng.uniform(size=(2000, 3)); yt = h3(Xt); rows = []
    for n in sizes:
        Xn = rng.uniform(size=(n, 3)); yn = h3(Xn)
        fits = {"exact": (lambda: lk.Kriging(yn, Xn, "matern5_2"), None),
                "vecchia(30)": (lambda: lk.Kriging(yn, Xn, "matern5_2", method="vecchia(30)"), "vecchia"),
                "nystrom(50)": (lambda: lk.Kriging(yn, Xn, "matern5_2", method="nystrom(50)"), "nystrom"),
                "NestedKriging": (lambda: lk.NestedKriging(yn, Xn, "matern5_2", nb_groups=n // 250), None)}
        for name, (fit, meth) in fits.items():
            t0 = time.time(); mk = fit(); tf = time.time() - t0
            kw = {"method": meth} if meth else {}
            p = mk.predict(Xt, return_stdev=False, **kw)[0]
            rows.append((name, n, tf, np.sqrt(np.mean((p - yt) ** 2))))
            print(rows[-1], flush=True)
    write("large_n.csv", ["method", "n", "fit_s", "rmse"], rows)


def bench_update(sizes=(250, 500, 1000, 2000, 4000), n_us=(10, 100), nsim=1000, q=500, reps=3):
    rng = np.random.default_rng(0)
    Xn = rng.uniform(size=(q, 3)); rows = []
    for n in sizes:
        X = rng.uniform(size=(n, 3)); y = h3(X)
        k = lk.Kriging(y, X, "matern5_2")
        par = {"theta": np.atleast_2d(k.theta()), "is_theta_estim": False,
               "sigma2": k.sigma2(), "is_sigma2_estim": False}
        for n_u in n_us:
          for rep in range(reps):
              Xu = rng.uniform(size=(n_u, 3)); yu = h3(Xu)
              Xa, ya = np.r_[X, Xu], np.r_[y, yu]
              k1 = k.copy(); t0 = time.time(); k1.update(yu, Xu, refit=False); t_upd = time.time() - t0
              t0 = time.time(); k2 = lk.Kriging(ya, Xa, "matern5_2", optim="none", parameters=par); t_new = time.time() - t0
              k3 = k.copy(); k3.simulate(nsim=nsim, seed=rep, X=Xn, will_update=True)
              t0 = time.time(); k3.update_simulate(yu, Xu); t_usim = time.time() - t0
              t0 = time.time(); k2.simulate(nsim=nsim, seed=rep, X=Xn); t_sim = time.time() - t0
              rows.append((n, n_u, rep, t_upd, t_new, t_usim, t_sim))
              print(rows[-1], flush=True)
    write("update.csv", ["n", "n_u", "rep", "update_s", "refactorize_s", "update_simulate_s", "simulate_s"], rows)


def bench_sklearn(sizes=(50, 100, 200, 400, 800, 1600), reps=3):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern
    rng = np.random.default_rng(0)
    Xt = rng.uniform(size=(2000, 8)); yt = borehole(Xt); rows = []
    for n in sizes:
        for rep in range(reps):
            X = rng.uniform(size=(n, 8)); y = borehole(X)
            t0 = time.time(); k = lk.Kriging(y, X, "matern5_2"); t1 = time.time() - t0
            e1 = np.sqrt(np.mean((k.predict(Xt, return_stdev=False)[0] - yt) ** 2))
            gp = GaussianProcessRegressor(ConstantKernel(1.0, (1e-3, 1e6)) * Matern([0.5] * 8, (1e-3, 1e3), nu=2.5),
                                          normalize_y=True, n_restarts_optimizer=3, random_state=rep)
            t0 = time.time(); gp.fit(X, y); t2 = time.time() - t0
            e2 = np.sqrt(np.mean((gp.predict(Xt) - yt) ** 2))
            rows.append((n, rep, t1, e1, t2, e2))
            print(rows[-1], flush=True)
    write("sklearn_borehole.csv", ["n", "rep", "lk_fit_s", "lk_rmse", "sk_fit_s", "sk_rmse"], rows)


def moon(X):
    r = lambda c: np.hypot(X[:, 0] - c, X[:, 1] - c)
    return np.tanh(20 * np.maximum(r(0.5 - 0.05 / 2**.5) - 0.38, 0.30 - r(0.5 + 0.15 / 2**.5)))


GRID = np.stack(np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 60)), -1).reshape(-1, 2)


def moon_case(job):
    n, seed = job
    X = np.random.default_rng(seed).uniform(size=(n, 2)); y = moon(X); t = moon(GRID); out = []
    mlpk = lambda a: lambda: lk.MLPKriging(y, X, hidden_dims=[16, 8], d_out=2, activation=a, kernel="matern5_2")
    fits = {"Kriging": lambda: lk.Kriging(y, X, "matern5_2"),
            "mlp per column": lambda: lk.WarpKriging(y, X, ["mlp(8:4,2,tanh)"] * 2, "matern5_2", optim="BFGS4"),
            "MLPKriging selu": mlpk("selu"), "MLPKriging tanh": mlpk("tanh")}
    for name, fit in fits.items():
        t0 = time.time(); m, s, *_ = fit().predict(GRID, return_stdev=True); dt = time.time() - t0
        m, s = np.ravel(m), np.ravel(s)
        out.append(((name, n, seed, np.sqrt(np.mean((m - t) ** 2)), np.mean(np.abs(m - t) <= 1.96 * s), dt), m))
    return out


def bench_moon(sizes=(200, 100, 50), seeds=range(20), n_map=100, workers=4):
    """Oblique moon in 2D: one thread per fit, `workers` fits in parallel.

    A network fit is deterministic for a given thread count, but a rounding-level change can lead it to another
    local optimum (seen on one design: RMSE 0.13 to 0.67). Hence many designs, and maps taken from this very run:
    the design whose four RMSE are jointly closest to the medians.
    """
    import multiprocessing as mp
    os.environ["OMP_NUM_THREADS"] = "1"  # read by the spawned workers
    with mp.get_context("spawn").Pool(workers) as pool:
        res = [c for case in pool.imap(moon_case, [(n, s) for n in sizes for s in seeds], chunksize=1) for c in case]
    rows = sorted((r for r, _ in res), key=lambda r: (r[1], r[2]))
    write("moon.csv", ["method", "n", "seed", "rmse", "coverage", "fit_predict_s"], rows)
    names = list(dict.fromkeys(r[0] for r in rows))
    e = np.array([[next(r[3] for r in rows if r[:3] == (m, n_map, s)) for m in names] for s in seeds])
    best = list(seeds)[int(np.argmin(np.abs(np.log(e / np.median(e, 0))).sum(1)))]
    maps = [next(m for r, m in res if r[:3] == (name, n_map, best)) for name in names]
    write("moon_maps.csv", ["seed"] + names, [(best, *(f"{v:.4f}" for v in row)) for row in zip(*maps)])


if __name__ == "__main__":
    todo = sys.argv[1:] or ["large", "update", "sklearn", "moon"]
    for t in todo:
        {"large": bench_large, "update": bench_update, "sklearn": bench_sklearn, "moon": bench_moon}[t]()
