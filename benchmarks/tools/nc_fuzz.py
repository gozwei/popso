#!/usr/bin/env python3
"""Random small nonconvex quadratic models (LP format) solved by popso (spatial branch-and-bound) and SCIP; their
statuses and objectives must agree (relative 1e-4 by default, popso run with --gap 1e-6).

    .venv/bin/python benchmarks/tools/nc_fuzz.py [--n 200] [--seed 1] [--popso build/popso]
                                                [--popso-args "--gap 1e-6"] [--tol 1e-4] [--open-bounds] [--out DIR]
                                                [--cases]

2-6 bounded columns (continuous / integer / binary), a linear objective with indefinite quadratic terms in two
thirds of the cases, 0-3 quadratic rows with random terms and sides (<=, >=, both, equality), 0-3 linear rows. A
case counts as a mismatch when one solver proves optimality and the other reports another optimum or infeasibility;
cases SCIP does not finish in its time limit are skipped. An OPTIMAL answer that misses is counted 'band' instead
(a line "  band <model>: ...") when it is in the project's tolerance band (T-0882): its own point, read from popso's
.sol as doubles, holds every row and bound within 1e-6 absolute with exact products (integers exact), the .sol's
objective is its point's, and it lies between SCIP's optimum and SCIP's dual bound of the model with rows and finite
continuous bounds relaxed by 1e-6 (feasibility tolerance 1e-9, gap 1e-9). With a square in a row the 1e-6 moves a
column by about 1e-3 (seed 83834 #26). A mismatch line ends with the reason the band check gave. Exit status 1 on any
mismatch; band cases do not count. --cases prints a line per
case, "case <k> popso <status> <objective> scip <status> <objective>" ("case <k> scip rejects" when SCIP cannot read
the model, which popso then does not solve), so that two runs compare model by model.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import localcap  # noqa: E402
from qc_fuzz import bracket, popso_result, term  # noqa: E402


def gen(rng, k, open_bounds=False):
    n = rng.randint(2, 6)
    names = [f"x{j}" for j in range(n)]
    kind = [rng.choice("CCCIB") for _ in range(n)]

    def quad_terms(count):
        S = {}
        for _ in range(count):
            a, b = rng.randrange(n), rng.randrange(n)
            a, b = min(a, b), max(a, b)
            S[(a, b)] = S.get((a, b), 0) + rng.choice([-3, -2, -1, 1, 2, 3])
        return {key: v for key, v in S.items() if v}

    lines = [rng.choice(["Minimize", "Maximize"]), " obj:" + "".join(term(rng.randint(-5, 5), nm) for nm in names)]
    if k % 3:
        S = quad_terms(rng.randint(1, 4))
        if S:
            lines[1] += " + [" + bracket("".join(term(2 * v, names[a], names[b]) for (a, b), v in S.items())) + " ] / 2"
    lines.append("Subject To")
    for r in range(rng.randint(0, 3)):
        S = quad_terms(rng.randint(1, 4))
        if not S:
            continue
        lin = "".join(term(rng.randint(-3, 3), nm) for nm in names if rng.random() < 0.4)
        quad = " + [" + bracket("".join(term(v, names[a], names[b]) for (a, b), v in S.items())) + " ]"
        rhs = rng.randint(-10, 30)
        op = rng.choice(["<=", "<=", ">=", ">=", "="])
        lines.append(f" q{r}: 0 {names[0]}{lin}{quad} {op} {rhs}")
    for r in range(rng.randint(0, 3)):
        lines.append(f" l{r}: " + "".join(term(rng.randint(-4, 4), nm) for nm in names) + f" <= {rng.randint(0, 20)}")
    lines.append("Bounds")
    for j in range(n):
        if kind[j] == "B":
            continue
        lo = rng.choice([-5, -3, 0, 0, 1])
        hi = lo + rng.choice([1, 2, 4, 6, 10])
        u = rng.random()
        if open_bounds and u < 0.08:
            lines.append(f" {names[j]} free")
        elif open_bounds and u < 0.25:
            lines.append(f" {names[j]} >= {lo}")
        else:
            lines.append(f" {lo} <= {names[j]} <= {hi}")
    ints = [names[j] for j in range(n) if kind[j] == "I"]
    bins = [names[j] for j in range(n) if kind[j] == "B"]
    if ints:
        lines += ["General", " " + " ".join(ints)]
    if bins:
        lines += ["Binary", " " + " ".join(bins)]
    lines.append("End")
    return "\n".join(lines) + "\n"


# The project's tolerance band (roles/project.md): an answer whose own point holds every row and bound within 1e-6
# (absolute; integers exact) and whose objective lies between the exact optimum and the optimum of the model with rows
# and bounds relaxed by 1e-6 is no wrong answer. With a square in a row, the 1e-6 moves a column by about 1e-3 and the
# objective by as much (T-0882: seed 83834 #26, 2.999577 against 2.999977; the band reaches 2.99929).
BAND = 1e-6


def read_sol(path):
    """popso's .sol: (the objective of its header line or None, {column: value}), values read as the doubles."""
    obj, vals = None, {}
    with open(path) as f:
        lines = f.read().splitlines()
    for line in lines:
        if line.startswith("#"):
            if "Objective value" in line and "=" in line:
                try:
                    obj = float(line.split("=", 1)[1])
                except ValueError:
                    pass
            continue
        tok = line.split()
        if len(tok) == 2:
            vals[tok[0]] = float(tok[1])
    return obj, vals


def anon_model(popso, path):
    """The model of an LP file as lib/mps.py reads it, from popso's MPS copy in the original order, and the map from
    original names to the copy's (columns and rows alike)."""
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


def point_miss(model, x):
    """The largest absolute miss of a row or a bound by the point x (a list of doubles in the model's column order),
    with exact products and sums, and where it is: (miss, "row <name>" / "bound <name>"). An integer column off an
    integer value gives (inf, "integer <name>")."""
    X = [Fraction(v) for v in x]
    worst, where = Fraction(0), ""
    for j, v in enumerate(X):
        if model.is_int[j] and v.denominator != 1:
            return math.inf, f"integer {model.col_names[j]}"
        for miss in ((Fraction(model.lb[j]) - v) if math.isfinite(model.lb[j]) else None,
                     (v - Fraction(model.ub[j])) if math.isfinite(model.ub[j]) else None):
            if miss is not None and miss > worst:
                worst, where = miss, f"bound {model.col_names[j]}"
    for i, name in enumerate(model.row_names):
        act = sum((Fraction(c) * X[j] for j, c in zip(model.row_cols[i], model.row_vals[i])), Fraction(0))
        act += sum((Fraction(c) * X[a] * X[b] for (a, b), c in model.qrows.get(i, {}).items()), Fraction(0))
        lo, hi = model.row_lo[i], model.row_hi[i]
        for miss in ((Fraction(lo) - act) if math.isfinite(lo) else None,
                     (act - Fraction(hi)) if math.isfinite(hi) else None):
            if miss is not None and miss > worst:
                worst, where = miss, f"row {name}"
    return float(worst), where


def point_objective(model, x):
    """The objective of the point x, exact (a Fraction)."""
    X = [Fraction(v) for v in x]
    lin = sum((Fraction(c) * X[j] for j, c in enumerate(model.obj) if c), Fraction(0))
    quad = sum((Fraction(v) * X[i] * X[j] * (Fraction(1, 2) if i == j else 1) for (i, j), v in model.quad.items()),
               Fraction(0))
    return Fraction(model.obj_const) + lin + quad


def relaxed_bound(path, rows, timelimit=30):
    """SCIP on the LP file with every row named in `rows` and every finite bound of a continuous column relaxed by
    BAND (integer columns keep theirs), at its feasibility tolerance 1e-9 and gap 1e-9: (SCIP's status, its dual bound,
    a lower bound of the relaxed optimum when minimizing, an upper one when maximizing)."""
    import pyscipopt

    m = pyscipopt.Model()
    m.hideOutput()
    m.readProblem(path)
    for c in m.getConss():
        if c.name not in rows:  # the objective's own row and column (quadobj, quadobjvar) stay as they are
            continue
        lhs, rhs = m.getLhs(c), m.getRhs(c)
        if lhs > -m.infinity():
            m.chgLhs(c, lhs - BAND)
        if rhs < m.infinity():
            m.chgRhs(c, rhs + BAND)
    for v in m.getVars():
        if v.vtype() != "CONTINUOUS" or v.name.startswith("quadobj"):
            continue
        lb, ub = v.getLbOriginal(), v.getUbOriginal()
        if lb > -m.infinity():
            m.chgVarLb(v, lb - BAND)
        if ub < m.infinity():
            m.chgVarUb(v, ub + BAND)
    m.setParam("limits/time", timelimit)
    m.setParam("limits/gap", 1e-9)
    m.setParam("limits/absgap", 0)
    m.setParam("numerics/feastol", 1e-9)
    try:
        m.optimize()
    except Exception as e:  # SCIP gives up (numerical troubles in an LP): the band is not decided
        return f"error ({e})", None
    return m.getStatus(), m.getDualbound()


def band_verdict(sense, value, ref, miss, where, point_obj, bound_status, bound):
    """Whether popso's OPTIMAL answer `value` (the .sol's objective) is in the tolerance band, and why (pure: the
    measured parts come in). sense 1 minimizes, -1 maximizes; ref is the exact optimum (None when SCIP proves the model
    infeasible); miss and where come from point_miss, point_obj from point_objective; bound_status and bound from
    relaxed_bound. In band: the point holds within BAND, the objective is its point's (relative 1e-9), the answer is
    no worse than ref and no better than the relaxed model's bound."""
    if value is None:
        return False, "no objective"
    if not miss <= BAND:
        return False, f"the point misses {where} by {miss:.3g}"
    if abs(float(point_obj) - value) > 1e-9 * max(1.0, abs(value)):
        return False, f"the objective is not its point's ({float(point_obj)!r})"
    if ref is not None and sense * (value - ref) > 0:
        return False, "worse than the optimum"
    if bound_status != "optimal":
        return False, f"band not decided (SCIP on the relaxed model: {bound_status})"
    if sense * (value - bound) < -1e-9 * max(1.0, abs(bound)):
        return False, f"beyond the band (the relaxed model's bound {bound!r})"
    return True, (f"in band: the point misses {where or 'nothing'} by {miss:.3g}, the optimum with rows and bounds "
                  f"relaxed by 1e-6 is {bound!r}")


def judge_band(popso, path, sol, sense, ref):
    """band_verdict for popso's answer in the .sol file `sol` of the LP file `path`."""
    value, vals = read_sol(sol)
    model, names = anon_model(popso, path)
    orig = {a: o for o, a in names.items()}
    x = [None] * len(model.col_names)
    for name, v in vals.items():
        j = model.col_index.get(names.get(name))
        if j is None:
            return False, f"the .sol names an unknown column {name}"
        x[j] = v
    if None in x:
        return False, "the .sol leaves columns out"
    miss, where = point_miss(model, x)
    if where:
        kind, name = where.split(" ", 1)
        where = f"{kind} {orig.get(name, name)}"
    status, bound = "not run", None
    if miss <= BAND:
        status, bound = relaxed_bound(path, {orig[r] for r in model.row_names if r in orig})
    return band_verdict(sense, value, ref, miss, where, point_objective(model, x), status, bound)


def main(argv=None):
    import pyscipopt

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--popso", default=str(BENCH.parent / "build" / "popso"))
    ap.add_argument("--popso-args", default="--gap 1e-6")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--open-bounds", action="store_true", help="some columns with one bound or none")
    ap.add_argument("--out", help="directory for the models (default: a temporary one)")
    ap.add_argument("--cases", action="store_true", help="a line per case: popso's and SCIP's status and objective")
    args = ap.parse_args(argv)
    localcap.keep(2)  # (popso_result: 2 threads)
    out = args.out or tempfile.mkdtemp(prefix="nc_fuzz_")
    os.makedirs(out, exist_ok=True)
    rng = random.Random(args.seed)
    bad = skipped = band = 0
    tally = {}
    for k in range(args.n):
        path = os.path.join(out, f"nc{k}.lp")
        open(path, "w").write(gen(rng, k, args.open_bounds))
        m = pyscipopt.Model()
        m.hideOutput()
        m.readProblem(path)
        m.setParam("limits/time", 30)
        m.setParam("limits/gap", 1e-7)
        try:
            m.optimize()
        except Exception:  # SCIP rejects the model (e.g. "error in input data" on an unbounded product)
            skipped += 1
            if args.cases:
                print(f"case {k} scip rejects", flush=True)
            continue
        st = m.getStatus()
        sol = os.path.join(out, f"nc{k}.sol")
        pst, pob = popso_result(args.popso, args.popso_args.split() + ["--sol", sol], path)
        tally[pst] = tally.get(pst, 0) + 1
        if args.cases:
            sob = m.getObjVal() if m.getNSols() > 0 else None
            print(f"case {k} popso {pst} {pob} scip {st} {sob}", flush=True)
        if st == "optimal" and abs(m.getObjVal()) >= 1e9:
            # SCIP's "optimal" at its infinity (1e20), or at the 1e10 it gives a free column of a nonlinear row
            # (the generated coefficients are single digits: such a value means an unbounded model).
            st = "unbounded"
        ref = m.getObjVal() if st == "optimal" else None
        if st not in ("optimal", "infeasible"):
            # SCIP at a limit, unbounded or undecided: its incumbent still tells a wrong claim by popso (INFEASIBLE
            # although SCIP has a point; OPTIMAL at a value worse than SCIP's point).
            skipped += 1
            if st != "unbounded" and m.getNSols() > 0 and abs(m.getObjVal()) < 1e19:
                inc = m.getObjVal()
                sense = -1 if "Maximize" in open(path).read() else 1
                if pst == "INFEASIBLE" or (pst == "OPTIMAL" and pob is not None and
                                           sense * (pob - inc) > args.tol * max(1, abs(inc))):
                    bad += 1
                    print(f"MISMATCH {path}: popso {pst} {pob}, SCIP {st} with the point {inc}")
            continue
        ok = (st == "infeasible" and pst == "INFEASIBLE") or (
            ref is not None and pst == "OPTIMAL" and pob is not None and abs(pob - ref) <= args.tol * max(1, abs(ref)))
        # A limit on popso's side is not a wrong answer, as long as its incumbent is not better than the optimum.
        if not ok and pst in ("TIME_LIMIT", "NUMERIC") and (pob is None or ref is None or True):
            sense = -1 if "Maximize" in open(path).read() else 1
            if pob is None or ref is None or sense * (pob - ref) >= -args.tol * max(1, abs(ref)):
                print(f"  note {path}: popso {pst} {pob}, SCIP {st} {ref}")
                continue
        why = ""
        if not ok and pst == "OPTIMAL" and os.path.exists(sol):
            with open(path) as f:
                sense = -1 if "Maximize" in f.read() else 1
            in_band, why = judge_band(args.popso, path, sol, sense, ref)
            if in_band:
                band += 1
                print(f"  band {path}: popso {pst} {pob}, SCIP {st} {ref}; {why}")
                continue
            why = f"; {why}"
        if not ok:
            bad += 1
            print(f"MISMATCH {path}: popso {pst} {pob}, SCIP {st} {ref}{why}")
    print(f"{args.n} cases, {skipped} skipped (SCIP limit), {bad} mismatches, {band} in band; popso statuses {tally}; "
          f"models in {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
