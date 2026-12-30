#!/usr/bin/env python3
"""Grid n x d of one.py: study.py <out.csv> [--n ..] [--d ..] [--seeds ..] [--methods ..] [--jobs 4] [--timeout 120]

Each fit is its own single-thread process. For a (method, d, seed), n increases
and stops at the first timeout. warnings = number of "CG did not converge"
messages (libKriging and GPyTorch).
"""
import argparse
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import one

METHODS = ["exact", "iterative", "iterative(30,100)", "iterative(30,100,20,10)",
           "gpytorch-chol-1e-6", "gpytorch-cg-1e-6", "gpytorch-cg-1e-4"]
p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--n", type=int, nargs="+", default=[250, 500, 1000, 2000, 4000])
p.add_argument("--d", type=int, nargs="+", default=[2, 5, 10])
p.add_argument("--seeds", type=int, nargs="+", default=[1])
p.add_argument("--methods", nargs="+", default=METHODS)
p.add_argument("--jobs", type=int, default=4)
p.add_argument("--timeout", type=float, default=120)
a = p.parse_args()
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
lock = threading.Lock()
out = open(a.out, "w")
out.write(one.HEADER + ",warnings\n")


def chain(key):
    m, d, seed = key
    for n in sorted(a.n):
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "one.py"), m, str(n), str(d), str(seed)]
        status = "timeout"
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout)
            txt = r.stdout + r.stderr
            nw = txt.count("CG did not converge") + txt.count("CG terminated in")
            line = [s[4:] for s in r.stdout.splitlines() if s.startswith("CSV:")]
            if line:
                status = None
                res = "%s,%d" % (line[0], nw)
            else:
                status = "error"
                sys.stderr.write(txt[-600:] + "\n")
        except subprocess.TimeoutExpired:
            pass
        if status:
            res = '"%s",%d,%d,%d,%s,,,,,,,' % (m, n, d, seed, status)
        with lock:
            out.write(res + "\n")
            out.flush()
            print(res, flush=True)
        if status:
            break


with ThreadPoolExecutor(a.jobs) as ex:
    list(ex.map(chain, [(m, d, s) for d in a.d for s in a.seeds for m in a.methods]))
