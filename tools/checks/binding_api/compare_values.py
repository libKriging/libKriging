#!/usr/bin/env python3
"""Compares the values computed by the bindings and by C++ on the same fixed
problem (values_<binding>.* and values_cpp.cpp of this directory).

  compare_values.py [--expect NAMES] [--markdown FILE] [--rtol R] [--atol A] DUMP...

A dump is a text file of "<key>\\t<v1,v2,...>" lines, the binding being given
by its file name (values_cpp.txt, values_python.txt...). The reference is the
C++ dump when given, else Python, R, Octave, Julia, in this order. Every key of the reference must be
in every dump, with as many values, each equal up to rtol / atol; a key that
the reference lacks is an error too. SAME_AS lists keys that must also equal
another key of the same dump (an optional argument given its "nothing" value
behaves as if omitted). --expect (e.g. cpp,python,r,octave,julia) lists the
dumps that must be given: a missing one (its job failed) is an error too.
Any difference is an error (exit status 1, a GitHub
error annotation when run in Actions).

The models are built with optim="none" and fixed hyperparameters and the
simulations use the seeded C++ generator, so the values differ only by the
rounding of each language (its sin / mod, the order of its operations):
the default tolerances, rtol 1e-6 and atol 1e-9, leave room for it and
nothing else.
"""

import argparse
import math
import os
import sys

# key -> key of the same dump it must equal
SAME_AS = {
    "k0.empty_noise.predict.mean": "k0.predict.mean",
    "wk.empty_noise.predict.mean": "wk.predict.mean",
}


def read(path):
    values = {}
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            key, _, data = line.partition("\t")
            values[key] = [float(v) for v in data.split(",")] if data else []
    return values


def name_of(path):
    base = os.path.basename(path)
    return base[len("values_"):-len(".txt")] if base.startswith("values_") and base.endswith(".txt") else base


def close(a, b, rtol, atol):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def differ(ref, other, rtol, atol):
    """-> None if equal, else a short description"""
    if len(ref) != len(other):
        return "%d values instead of %d" % (len(other), len(ref))
    for j, (a, b) in enumerate(zip(ref, other)):
        if not close(a, b, rtol, atol):
            return "value %d: %.10g instead of %.10g" % (j + 1, b, a)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dumps", nargs="+")
    parser.add_argument("--markdown", help="file to append the synthesis to (e.g. $GITHUB_STEP_SUMMARY)")
    parser.add_argument("--expect", default="", help="comma-separated dumps that must be given")
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--atol", type=float, default=1e-9)
    args = parser.parse_args()

    dumps = {name_of(p): read(p) for p in args.dumps}
    order = ["cpp", "python", "r", "octave", "julia"]
    names = sorted(dumps, key=lambda n: (order.index(n) if n in order else len(order), n))
    ref_name = names[0]
    ref = dumps[ref_name]
    errors = ["%s: no dump of values (did its job fail?)" % n
              for n in args.expect.split(",") if n and n not in dumps]
    rows = []
    for key in sorted(set().union(*[d.keys() for d in dumps.values()])):
        cells = []
        for n in names:
            d = dumps[n]
            if key not in d:
                problem = "missing"
            elif key not in ref:
                problem = "not in %s" % ref_name
            else:
                problem = differ(ref[key], d[key], args.rtol, args.atol) if n != ref_name else None
            if problem is None and key in SAME_AS and key in d:
                other = SAME_AS[key]
                if other not in d:
                    problem = "%s missing" % other
                else:
                    p = differ(d[other], d[key], args.rtol, args.atol)
                    problem = None if p is None else "not as %s: %s" % (other, p)
            if problem:
                errors.append("%s: %s: %s" % (n, key, problem))
            cells.append("ok" if problem is None else "**differs**")
        rows.append((key, cells))

    in_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    for e in errors:
        print(("::error::" if in_actions else "") + e)
    print("%d key(s) compared across %s (reference %s, rtol %g, atol %g): %d difference(s)"
          % (len(rows), ", ".join(names), ref_name, args.rtol, args.atol, len(errors)))
    if args.markdown:
        with open(args.markdown, "a") as f:
            f.write("\n## Values of the bindings (reference: %s)\n\n" % ref_name)
            f.write("| key | %s |\n|---|%s\n" % (" | ".join(names), "---|" * len(names)))
            for key, cells in rows:
                f.write("| `%s` | %s |\n" % (key, " | ".join(cells)))
            f.write("\n%d difference(s)\n" % len(errors))
            for e in errors:
                f.write("- %s\n" % e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
