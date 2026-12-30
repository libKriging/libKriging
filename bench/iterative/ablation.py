#!/usr/bin/env python3
"""Effect of each field of "iterative(...)" at a FIXED theta (no optimizer): ablation.py <n> <d> <out.csv>

theta: exact fit, times each factor of FACTORS. One field changed at a time
from the default (30,0,20,2,1e-4,1e-4). Errors against the exact values.
"""
import sys
import time

import numpy as np
import pylibkriging as lk
from one import f

SPECS = ["iterative(30)", "iterative(100)", "iterative(30,50)", "iterative(30,100)", "iterative(30,200)",
         "iterative(30,0,60)", "iterative(30,0,20,10)", "iterative(30,0,20,2,1e-8)",
         "iterative(30,100,60)", "iterative(30,100,20,10)", "iterative(30,100,20,10,1e-8)"]
FACTORS = [0.1, 0.3, 1.0]

n, d, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(1000 + d)
T = rng.random((200, d))
X = rng.random((n, d))
y = f(X)
theta1 = lk.Kriging(y, X, "matern5_2", optim="BFGS").theta().ravel()
with open(out, "w") as o:
    o.write("n,d,factor,spec,t_eval,ll,ll_exact,rmse_vs_exact\n")
    for c in FACTORS:
        par = {"theta": (c * theta1).reshape(1, -1), "is_theta_estim": False}
        ex = lk.Kriging(y, X, "matern5_2", optim="none", parameters=par)
        le, me = ex.logLikelihood(), np.ravel(ex.predict(T)[0])
        for s in SPECS:
            t0 = time.time()
            k = lk.Kriging(y, X, "matern5_2", optim="none", parameters=par, method=s)
            t = time.time() - t0
            m = np.ravel(k.predict(T, True, False, False, method="iterative")[0])
            line = '%d,%d,%g,"%s",%.3f,%.1f,%.1f,%.2e' % (
                n, d, c, s, t, k.logLikelihood(method="iterative"), le, np.sqrt(np.mean((m - me) ** 2)) / y.std())
            o.write(line + "\n")
            o.flush()
            print("CSV:" + line, flush=True)
