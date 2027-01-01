#!/usr/bin/env python3
"""Random small convex mixed-integer QCQPs and SOCPs (quadratic rows, LP format), alone and beside products, solved by
popso and SCIP, every answer judged in exact fractions (quad_judge.py: what counts as wrong).

    .venv/bin/python benchmarks/tools/qc_fuzz.py [--kind qcqp,soc,above,...] [--n 150] [--seed 1] [--popso build/popso]
                                                [--popso-args "--gap 1e-6"] [--arm "NAME=VALUE ..."]... [--tol 1e-5]
                                                [--time-limit 60] [--out DIR] [--cases] [--records FILE]

The default mix draws in turn from
  qcqp      3-9 columns (continuous / integer / binary), 1-3 convex quadratic rows (sums of squares of integer linear
            forms), a convex quadratic objective in a quarter of the cases
  soc       second-order cones written as quadratic rows (x'x - t^2 <= 0 with t >= 0, the same as t^2 - x'x >= 0,
            rotated x'x <= c u v), with shifts and constants, mixed with linear rows and integers
  above, eqprod, switched, open
            quad_families.py: a variable above a quadratic form, equations between products, cones switched by a binary
            beside products, columns without bounds
--kind qcqp and --kind soc give the models that a seed gave before the other kinds were there (T-1334). --arm, more than
once, solves every model with each set of environment variables ("" for none). Exit status 1 on any wrong answer. At a
cone's apex SCIP's 1e-6 tolerance on the squared form lets a column reach about 1e-3: such a point is no better one.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import quad_families  # noqa: E402
import quad_judge  # noqa: E402
from quad_families import bracket, term  # noqa: E402


def gen_qcqp(rng, k):
    n = rng.randint(3, 9)
    names = [f"x{j}" for j in range(n)]
    kind = [rng.choice("CIB") for _ in range(n)]
    obj = [rng.randint(-5, 5) for _ in range(n)]
    lines = ["Minimize", " obj:" + "".join(term(c, names[j]) for j, c in enumerate(obj))]
    if k % 4 == 3:  # a convex quadratic objective too
        F = [[rng.choice([0, 0, rng.randint(-2, 2)]) for _ in range(n)] for _ in range(2)]
        S = {}
        for row in F:
            for a in range(n):
                for b in range(a, n):
                    v = row[a] * row[b] * (1 if a == b else 2)
                    if v:
                        S[(a, b)] = S.get((a, b), 0) + v
        if S:
            lines[1] += " + [" + bracket("".join(term(2 * v, names[a], names[b]) for (a, b), v in S.items())) + " ] / 2"
    lines.append("Subject To")
    for r in range(rng.randint(1, 3)):
        F = [[rng.choice([0, rng.randint(-3, 3)]) for _ in range(n)] for _ in range(rng.randint(1, 3))]
        S = {}
        for row in F:
            for a in range(n):
                for b in range(a, n):
                    v = row[a] * row[b] * (1 if a == b else 2)
                    if v:
                        S[(a, b)] = S.get((a, b), 0) + v
        if not S:
            continue
        lin = "".join(term(rng.randint(-3, 3), names[j]) for j in range(n) if rng.random() < 0.4)
        quad = " + [" + bracket("".join(term(v, names[a], names[b]) for (a, b), v in S.items())) + " ]"
        lines.append(f" q{r}: 0 x0{lin}{quad} <= {rng.randint(5, 60)}")
    for r in range(rng.randint(0, 3)):
        lines.append(f" l{r}: " + "".join(term(rng.randint(-4, 4), names[j]) for j in range(n)) + f" <= {rng.randint(0, 20)}")
    lines.append("Bounds")
    for j in range(n):
        if kind[j] == "B":
            continue
        lo, hi = (-5, 5) if kind[j] == "I" else (-10, 10)
        lines.append(f" {lo} <= {names[j]} <= {hi}")
    ints = [names[j] for j in range(n) if kind[j] == "I"]
    bins = [names[j] for j in range(n) if kind[j] == "B"]
    if ints:
        lines += ["General", " " + " ".join(ints)]
    if bins:
        lines += ["Binary", " " + " ".join(bins)]
    lines.append("End")
    return "\n".join(lines) + "\n"


def gen_soc(rng, k):
    n = rng.randint(3, 8)
    names = [f"x{j}" for j in range(n)]
    kind = [rng.choice("CCIB") for _ in range(n)]
    cones = rng.randint(1, 3)
    tnames = [f"t{i}" for i in range(cones)] + [f"v{i}" for i in range(cones)]
    obj = {nm: rng.randint(-5, 5) for nm in names}
    rows, bounds = [], {}
    for i in range(cones):
        S = rng.sample(range(n), rng.randint(1, min(4, n)))
        quad, lin, H = [], [], 0.0
        for j in S:
            c = rng.choice([1, 1, 2, 3])
            d = rng.choice([0, 0, rng.randint(-3, 3)])
            quad.append(term(c, names[j], names[j]))
            if d: lin.append(term(2 * c * d, names[j]))
            H -= c * d * d
        gamma = rng.choice([0, 0, rng.randint(1, 4)])
        H -= gamma
        form = rng.choice(["std", "std", "ge", "rot"])
        t, v = f"t{i}", f"v{i}"
        obj[t] = rng.randint(1, 4)
        bounds[t] = (0, 100)
        if form == "rot":
            obj[v] = rng.randint(1, 4)
            bounds[v] = (0, 100)
            quad.append(term(-rng.choice([1, 2, 4]), t, v))
            rows.append(f" c{i}: 0 {names[0]}{''.join(lin)} + [" + bracket("".join(quad)) + f" ] <= {H:g}")
        elif form == "ge":  # negated: c t^2 - sum ... >= -H
            ct = rng.choice([1, 2])
            neg = [term(ct, t, t)] + [q.replace(" + ", " - ", 1) if q.startswith(" + ") else q.replace(" - ", " + ", 1) for q in quad]
            nlin = [q.replace(" + ", " - ", 1) if q.startswith(" + ") else q.replace(" - ", " + ", 1) for q in lin]
            rows.append(f" c{i}: 0 {names[0]}{''.join(nlin)} + [" + bracket("".join(neg)) + f" ] >= {-H:g}")
        else:
            quad.append(term(-rng.choice([1, 2]), t, t))
            rows.append(f" c{i}: 0 {names[0]}{''.join(lin)} + [" + bracket("".join(quad)) + f" ] <= {H:g}")
    for r in range(rng.randint(1, 3)):
        rows.append(f" l{r}: " + "".join(term(rng.randint(-4, 4), nm) for nm in names) + f" >= {rng.randint(-10, 6)}")
    allv = names + [nm for nm in tnames if nm in bounds]
    lines = ["Minimize", " obj:" + "".join(term(obj.get(nm, 0), nm) for nm in allv), "Subject To"] + rows + ["Bounds"]
    for j, nm in enumerate(names):
        if kind[j] == "B":
            continue
        lo, hi = (-5, 5) if kind[j] == "I" else (-10, 10)
        lines.append(f" {lo} <= {nm} <= {hi}")
    for nm, (lo, hi) in bounds.items():
        lines.append(f" {lo} <= {nm} <= {hi}")
    ints = [names[j] for j in range(n) if kind[j] == "I"]
    bins = [names[j] for j in range(n) if kind[j] == "B"]
    if ints:
        lines += ["General", " " + " ".join(ints)]
    if bins:
        lines += ["Binary", " " + " ".join(bins)]
    lines.append("End")
    return "\n".join(lines) + "\n"


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    quad_judge.add_arguments(ap, ["qcqp", "soc", *quad_families.KINDS], n=150, tol=1e-5)
    return ap.parse_args(argv)


def kinds(args):
    """{name: k -> (LP text, truth, variant)}; `qcqp` and `soc` are one stream each, to be drawn in order."""
    def old(gen, name):
        rng = random.Random(args.seed)
        return lambda k: (gen(rng, k), quad_families.BOUNDED, name)
    return {"qcqp": old(gen_qcqp, "qcqp"), "soc": old(gen_soc, "soc"), **quad_families.kinds("qc", args.seed)}


def main(argv=None):
    args = parse(argv)
    return quad_judge.run(args, "qc", kinds(args))


if __name__ == "__main__":
    sys.exit(main())
