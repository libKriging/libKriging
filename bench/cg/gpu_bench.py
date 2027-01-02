#!/usr/bin/env python3
"""Runs bench-cg-gpu over a grid (protocol: GPU-TODO.md). Standard library only.

  gpu_bench.py info  --bin PATH              hardware, drivers, build: JSON on stdout
  gpu_bench.py eval out.csv --bin PATH ...   log-likelihood and gradient at a fixed theta
  gpu_bench.py predict out.csv --bin PATH .. predict of 100 points, same theta
  gpu_bench.py fit  out.csv --bin PATH ...   full fit (BFGS) + predict

Modes: see bench/bench-cg-gpu.cpp. Each run is its own process. n increases and a
mode stops at its first timeout or error (the steps completed before are kept). The CSV is completed, not replaced: a
run already in it is skipped, so an interrupted sweep can be started again.
Nothing else must run on the machine meanwhile.
"""
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import threading

KEY = ["what", "mode", "cov", "n", "d", "seed"]
FIELDS = KEY + ["status", "backend", "t_fit", "t_ll", "t_grad", "t_predict", "ll", "ll_exact", "grad_norm", "rmse_rel",
                "cover95", "warnings", "gpu_mem_mb", "gpu_util", "theta"]


def sh(*cmd):
    if not shutil.which(cmd[0]):
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def rows(text):
    """Merges the "ROW:key=value;..." lines."""
    return dict(kv.split("=", 1) for s in text.splitlines() if s.startswith("ROW:") for kv in s[4:].split(";"))


class GpuSampler(threading.Thread):
    """Peak memory and mean utilization of the busiest GPU (NVIDIA only; nothing elsewhere)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            out = sh("nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits")
            try:
                mem, util = zip(*(map(float, line.split(",")) for line in (out or "").splitlines()))
            except ValueError:  # no nvidia-smi, or "[N/A]"
                return
            self.samples.append((max(mem), max(util)))
            self.stop.wait(0.5)


def launch(a, mode, cov, n, d):
    row = dict(what=a.what, mode=mode, cov=cov, n=n, d=d, seed=a.seed)
    sampler = GpuSampler()
    sampler.start()
    try:
        r = subprocess.run([a.bin, a.what, mode, cov, str(n), str(d), str(a.seed), str(a.reps)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=a.timeout)
        row["status"], out = "ok" if r.returncode == 0 else "error %d" % r.returncode, r.stdout
    except subprocess.TimeoutExpired as e:
        row["status"], out = "timeout", e.stdout or b""
    out = out.decode(errors="replace")
    row.update(rows(out[:out.rfind("\n") + 1]))  # complete lines only
    row["backend"] = next((s[8:] for s in out.splitlines() if s.startswith("BACKEND:")), "")
    row["warnings"] = out.count("CG did not converge")
    if row["status"].startswith("error"):
        sys.stderr.write(out[-1500:] + "\n")
    sampler.stop.set()
    sampler.join()
    if sampler.samples:
        row["gpu_mem_mb"] = max(m for m, _ in sampler.samples)
        row["gpu_util"] = round(sum(u for _, u in sampler.samples) / len(sampler.samples), 1)
    return row


def sweep(a):
    done = {}
    if os.path.exists(a.out):
        with open(a.out, newline="") as fh:
            done = {tuple(r[k] for k in KEY): r["status"] for r in csv.DictReader(fh)}
    with open(a.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, restval="", lineterminator="\n")
        if fh.tell() == 0:
            w.writeheader()
        for cov in a.cov:
            for d in a.d:
                for mode in a.modes:
                    for n in sorted(a.n):
                        status = done.get((a.what, mode, cov, str(n), str(d), str(a.seed)))
                        if status is None:
                            row = launch(a, mode, cov, n, d)
                            status = row["status"]
                            w.writerow(row)
                            fh.flush()
                            print(" ".join("%s=%s" % (k, row.get(k, "")) for k in FIELDS[1:13] if k != "seed"), flush=True)
                        if status != "ok":
                            break


def info(a):
    here = os.path.dirname(os.path.abspath(__file__))
    cpu = sh("sysctl", "-n", "machdep.cpu.brand_string")
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as fh:
            cpu = next((s.split(":", 1)[1].strip() for s in fh if s.startswith("model name")), cpu)
    nv = "name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max,power.limit"
    print(json.dumps(dict(
        commit=sh("git", "-C", here, "rev-parse", "HEAD"),
        modified=bool(sh("git", "-C", here, "status", "--porcelain", "-uno")),
        os=platform.platform(), cpu=cpu, logical_cores=os.cpu_count(),
        threads_env={k: v for k, v in os.environ.items() if k.endswith("_NUM_THREADS")},
        library=rows(sh(a.bin, "info") or ""),
        nvidia=sh("nvidia-smi", "--query-gpu=" + nv, "--format=csv"), nvcc=sh("nvcc", "--version"),
        rocm=sh("rocm-smi", "--showproductname", "--showdriverversion", "--showmeminfo", "vram"),
        hip=sh("hipconfig", "--version"), sycl=sh("sycl-ls"), metal=sh("system_profiler", "SPDisplaysDataType")), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="what", required=True)
    s.add_parser("info").add_argument("--bin", required=True, type=os.path.abspath)
    for name, ns, modes in (
            ("eval", [1000, 2000, 4000, 8000, 16000, 32000], ["cpu:exact", "cpu:cg", "gpu:cg", "cpu:cg(0)", "gpu:cg(0)"]),
            ("predict", [1000, 2000, 4000, 8000], ["cpu:exact", "cpu:cg", "gpu:cg", "cpu:cg(0)", "gpu:cg(0)"]),
            ("fit", [1000, 2000, 4000, 8000, 16000], ["cpu:exact", "cpu:cg", "gpu:cg"])):
        q = s.add_parser(name)
        q.add_argument("out")
        q.add_argument("--bin", required=True, type=os.path.abspath)
        q.add_argument("--n", type=int, nargs="+", default=ns)
        q.add_argument("--d", type=int, nargs="+", default=[2, 5, 10])
        q.add_argument("--cov", nargs="+", default=["matern5_2"])
        q.add_argument("--modes", nargs="+", default=modes)
        q.add_argument("--seed", type=int, default=1)
        q.add_argument("--reps", type=int, default=3)
        q.add_argument("--timeout", type=float, default=900)
    a = p.parse_args()
    return info(a) if a.what == "info" else sweep(a)


if __name__ == "__main__":
    sys.exit(main())
