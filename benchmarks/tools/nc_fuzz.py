#!/usr/bin/env python3
"""Random small nonconvex quadratic models (LP format) solved by popso (spatial branch-and-bound) and SCIP, every answer
judged in exact fractions (quad_judge.py: what counts as wrong).

    .venv/bin/python benchmarks/tools/nc_fuzz.py [--kind random,above,...] [--n 200] [--seed 1] [--popso build/popso]
                                                [--popso-args "--gap 1e-6"] [--arm "NAME=VALUE ..."]... [--tol 1e-4]
                                                [--open-bounds] [--time-limit 60] [--out DIR] [--cases] [--records FILE]

The default mix draws in turn from
  random    2-6 bounded columns (continuous / integer / binary), a linear objective with indefinite quadratic terms in
            two thirds of the cases, 0-3 quadratic rows with random terms and sides (<=, >=, both, equality), 0-3 linear
            rows; --open-bounds: some columns with one bound or none
  above, eqprod, switched, open
            quad_families.py: a variable above a quadratic form, equations between products, cones switched by a
            binary beside products, columns without bounds
--kind random gives the models that a seed gave before the other kinds were there (T-1334). --arm, more than once,
solves every model with each set of environment variables ("" for none). Exit status 1 on any wrong answer; answers in
the tolerance band do not count. --cases prints a line per case, so that two runs compare model by model.
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import quad_families  # noqa: E402
import quad_judge  # noqa: E402
from quad_judge import point_miss, point_objective, read_sol  # noqa: E402,F401  (for tests/cli)


def anon_model(popso, path):
    """A model file as lib/mps.py reads it, from popso's MPS copy in the original order, and the map from original names
    to the copy's (columns and rows alike)."""
    from lib.mps import read_mps

    mps, amap = path + ".anon.mps", path + ".anon.map"
    subprocess.run([popso, path, "--write-anon", mps, "--anon-keep-order", "--anon-map", amap], capture_output=True)
    names = {}
    with open(amap) as f:
        lines = f.read().splitlines()
    for line in lines:
        tok = line.split()
        if len(tok) == 2 and not line.startswith("#"):
            names[tok[1]] = tok[0]
    return read_mps(mps), names


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    quad_judge.add_arguments(ap, ["random", *quad_families.KINDS], n=200, tol=1e-4)
    ap.add_argument("--open-bounds", action="store_true", help="kind random: some columns with one bound or none")
    return ap.parse_args(argv)


def kinds(args):
    """{name: k -> (LP text, truth, variant)}; `random` is one stream, to be drawn in order."""
    rng = random.Random(args.seed)
    truth = None if args.open_bounds else quad_families.BOUNDED
    return {"random": lambda k: (quad_families.random_products(rng, k, args.open_bounds), truth, "random"),
            **quad_families.kinds("nc", args.seed)}


def main(argv=None):
    args = parse(argv)
    return quad_judge.run(args, "nc", kinds(args))


if __name__ == "__main__":
    sys.exit(main())
