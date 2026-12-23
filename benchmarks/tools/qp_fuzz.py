#!/usr/bin/env python3
"""Random small convex QPs and MIQPs (quadratic objective, linear constraints) solved by
popso and a reference: HiGHS for continuous QPs, SCIP for MIQPs (and for QPs where HiGHS and
popso disagree); an "unbounded" answer of popso that the references do not share is checked with
an LP certificate (feasible point + recession direction with Q d = 0, c'd < 0). Statuses and objectives must agree (relative 1e-6) and popso's solutions must pass
lib/mps.py verification (which recomputes the quadratic objective).

The reference is not always right, and the summary line counts and names apart the models where it is of no use:
  reference undecided  it ended without an answer (its time limit, mostly); popso's point is still verified
  reference failed     it raised an error (SCIP: "error in LP solver"); the same, and the run goes on. Counted also
                       where a certificate then confirms popso's "unbounded"
  reference wrong      its answer differs from popso's, and an enumeration of the integer points (enumerate_optimum,
                       where the model is small enough) confirms popso's
None of them is a mismatch. Test: benchmarks/tools/qp_fuzz_selftest.py.

    .venv/bin/python benchmarks/tools/qp_fuzz.py [--n 200] [--seed 1] [--build build]
                                                [--format mps|lp] [--mip-frac 0.5] [--popso-args "..."]

Models: Q = G G^T with integer G of random rank (columns without curvature, singular Q),
free / one-sided / boxed / fixed columns, equality, ranged and one-sided rows (feasible at a
random point, sometimes made infeasible), occasional unbounded directions, maximization with
a concave objective. Runs one solver process at a time; exit status 1 on any mismatch (the
offending model is kept in --out, default: a temporary directory).
"""

from __future__ import annotations

import argparse
import itertools
import math
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[1]
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))

from lib import localcap, mps, refsolvers, solfile  # noqa: E402
from lib.modeler import Model, lin  # noqa: E402

INF = float("inf")


def random_model(rng, k, mip_frac):
    m = Model(f"qpfuzz{k}")
    n = int(rng.integers(3, 13))
    mip = rng.random() < mip_frac
    x0 = rng.integers(-3, 4, n).astype(float)
    xs = []
    for j in range(n):
        kind = rng.choice(["box", "lower", "upper", "free", "fixed"], p=[0.45, 0.2, 0.1, 0.2, 0.05])
        integer = mip and rng.random() < 0.6
        lo, up = -INF, INF
        if kind == "box":
            lo, up = x0[j] - float(rng.integers(0, 4)), x0[j] + float(rng.integers(1, 4))
        elif kind == "lower":
            lo = x0[j] - float(rng.integers(0, 3))
        elif kind == "upper":
            up = x0[j] + float(rng.integers(0, 3))
        elif kind == "fixed":
            lo = up = x0[j]
        if integer and (lo == -INF or up == INF):
            lo, up = (x0[j] - 3 if lo == -INF else lo), (x0[j] + 3 if up == INF else up)
        xs.append(m.add_var(lb=lo, ub=up, vtype="I" if integer else "C", obj=float(rng.integers(-5, 6)),
                            name=f"x{j}"))
    # Curvature: Q = G G^T (rank r); columns outside the support of G are linear.
    r = int(rng.integers(1, n + 1))
    support = [j for j in range(n) if rng.random() < 0.8] or [0]
    G = np.zeros((n, r))
    for j in support:
        G[j] = rng.integers(-2, 3, r)
    Q = G @ G.T
    # Unbounded directions are possible (free linear columns); keep most models bounded by giving
    # free columns curvature.
    for j in range(n):
        if xs[j].lb == -INF and xs[j].ub == INF and Q[j, j] == 0 and rng.random() < 0.8:
            Q[j, j] = 1.0
    for i in range(int(rng.integers(0, 7))):
        idx = [j for j in range(n) if rng.random() < 0.5] or [int(rng.integers(n))]
        a = rng.integers(-4, 5, len(idx)).astype(float)
        a[a == 0] = 1.0
        act = float(a @ x0[idx])
        e = lin(a, [xs[j] for j in idx])
        t = rng.random()
        slack = float(rng.integers(0, 4))
        if rng.random() < 0.05:
            slack = -float(rng.integers(1, 4))  # infeasible at x0 (may be infeasible)
        if t < 0.2:
            m.add_constr(e == act, f"r{i}")
        elif t < 0.6:
            m.add_constr(e <= act + slack, f"r{i}")
        else:
            m.add_constr(e >= act - slack, f"r{i}")
    sign = 1.0
    if rng.random() < 0.3:
        m.sense = "max"
        sign = -1.0
        for v in xs:
            v.obj = -v.obj
    for i in range(n):
        if Q[i, i] != 0:
            m.add_quad(xs[i], xs[i], sign * 0.5 * Q[i, i])
        for j in range(i):
            if Q[i, j] != 0:
                m.add_quad(xs[i], xs[j], sign * Q[i, j])
    return m, mip


def dense(m):
    """The model as a minimization in dense arrays: c, Q (the objective is c'x + x'Qx / 2), A."""
    n = m.num_vars
    c = np.array(m.obj, dtype=float) * m.sense
    Q = np.zeros((n, n))
    for (i, j), v in m.quad.items():
        Q[i, j] += v * m.sense
        if i != j:
            Q[j, i] += v * m.sense
    A = np.zeros((m.num_cons, n))
    for i in range(m.num_cons):
        for j, v in zip(m.row_cols[i], m.row_vals[i]):
            A[i, j] += v
    return c, Q, A


def solve_lp(cost, lb, ub, M, rlo, rhi):
    """(HiGHS's status, x) of min cost'x, lb <= x <= ub, rlo <= M x <= rhi."""
    import highspy

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = len(cost), M.shape[0]
    big = highspy.kHighsInf
    lp.col_cost_ = [float(v) for v in cost]
    lp.col_lower_ = [max(-big, v) for v in lb]
    lp.col_upper_ = [min(big, v) for v in ub]
    lp.row_lower_ = [max(-big, v) for v in rlo]
    lp.row_upper_ = [min(big, v) for v in rhi]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    starts, idx, val = [0], [], []
    for j in range(len(cost)):
        for i in np.nonzero(M[:, j])[0]:
            idx.append(int(i))
            val.append(float(M[i, j]))
        starts.append(len(idx))
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = starts, idx, val
    h.passModel(lp)
    h.run()
    return h.modelStatusToString(h.getModelStatus()), np.array(h.getSolution().col_value)


def recession(m):
    """(HiGHS's status, d) of min c'd over the recession directions of the continuous relaxation with Q d = 0 and
    |d| <= 1: a convex objective is bounded below on a feasible relaxation exactly when the minimum is 0."""
    c, Q, A = dense(m)
    n = m.num_vars
    dl = [0.0 if np.isfinite(v) else -1.0 for v in m.lb]
    du = [0.0 if np.isfinite(v) else 1.0 for v in m.ub]
    rlo = [0.0 if np.isfinite(v) else -np.inf for v in m.row_lo] + [0.0] * n
    rhi = [0.0 if np.isfinite(v) else np.inf for v in m.row_hi] + [0.0] * n
    return solve_lp(c, dl, du, np.vstack([A, Q]) if n else A, rlo, rhi)


def unbounded_certificate(path):
    """Independent proof that a continuous relaxation is unbounded (or None if there is none): a
    feasible point of the rows and bounds and a recession direction d with Q d = 0 and c'd < 0, both
    from HiGHS's LP solver (|d| <= 1), checked again in floating point here."""
    m = mps.read_mps(path)
    c, Q, A = dense(m)
    st, _ = solve_lp(np.zeros(m.num_vars), m.lb, m.ub, A, m.row_lo, m.row_hi)
    if st != "Optimal":
        return None
    st, d = recession(m)
    if st != "Optimal" or not (c @ d < -1e-6) or np.abs(Q @ d).max(initial=0.0) > 1e-9:
        return None
    return float(c @ d)


def components(Q, A):
    """The columns in groups that share no row and no quadratic term: [(columns, rows)]."""
    n = Q.shape[0]
    link = (Q != 0) | ((A != 0).T.astype(int) @ (A != 0).astype(int) > 0)
    left, out = set(range(n)), []
    while left:
        group, stack = set(), [min(left)]
        while stack:
            j = stack.pop()
            if j not in group:
                group.add(j)
                stack += [int(i) for i in np.nonzero(link[j])[0] if int(i) not in group]
        left -= group
        cols = sorted(group)
        out.append((cols, [i for i in range(A.shape[0]) if np.any(A[i, cols] != 0)]))
    return out


def component_minimum(c, Q, A, lo, hi, lb, ub, is_int, max_work, max_sets=20_000, tol=1e-7):
    """The minimum of one component (inf: no feasible point), or None when it takes more than max_sets active sets or
    max_work (integer points times active sets): a few seconds at most. At an integer point the rest is a convex QP. If it has an optimum, it has one with a largest
    set of active bounds and rows, and that one is found by solving the equations of a linearly independent part of
    that set: the smallest value of all active sets' feasible points is the minimum. This needs the objective bounded
    below (recession)."""
    discrete = [j for j in range(len(c)) if is_int[j] or lb[j] == ub[j]]
    cont = [j for j in range(len(c)) if j not in discrete]
    grids, points = [], 1
    for j in discrete:
        if not (math.isfinite(lb[j]) and math.isfinite(ub[j])):
            return None
        grids.append(np.arange(math.ceil(lb[j] - 1e-9), math.floor(ub[j] + 1e-9) + 1.0) if is_int[j]
                     else np.array([lb[j]]))
        points *= len(grids[-1])
        if points > max_work:
            return None
    if points == 0:
        return INF
    nc = len(cont)
    # The bounds and rows on the continuous columns: g'z in [l, h - (their integer part)].
    cons = [(np.eye(nc)[k], None, lb[j], ub[j]) for k, j in enumerate(cont)]
    cons += [(A[i, cont], i, lo[i], hi[i]) for i in range(A.shape[0])]
    sides = []  # (constraint, side) that can be active
    for k, (g, _, l, h) in enumerate(cons):
        if np.any(g != 0):
            sides += [(k, v) for v in sorted({l, h}) if math.isfinite(v)]
    sets = sum(math.comb(len(sides), r) for r in range(nc + 1))
    if sets > max_sets or sets * points > max_work:
        return None
    Y = np.array(list(itertools.product(*grids))).reshape(points, len(discrete)).T
    AY = A[:, discrete] @ Y
    keep = np.ones(points, dtype=bool)
    for i in range(A.shape[0]):  # rows of integer columns only
        if not np.any(A[i, cont] != 0):
            keep &= (AY[i] >= lo[i] - tol) & (AY[i] <= hi[i] + tol)
    Y, AY = Y[:, keep], AY[:, keep]
    if Y.shape[1] == 0:
        return INF
    base = c[discrete] @ Y + 0.5 * np.einsum("ij,ij->j", Y, Q[np.ix_(discrete, discrete)] @ Y)
    if nc == 0:
        return float(base.min())
    grad = c[cont][:, None] + Q[np.ix_(cont, discrete)] @ Y
    Qc = Q[np.ix_(cont, cont)]
    best = INF
    for r in range(nc + 1):
        for active in itertools.combinations(sides, r):
            if len({k for k, _ in active}) < r:
                continue  # both sides of one constraint
            G = np.array([cons[k][0] for k, _ in active]).reshape(r, nc)
            K = np.block([[Qc, G.T], [G, np.zeros((r, r))]])
            at = [v - (AY[cons[k][1]] if cons[k][1] is not None else 0.0 * base) for k, v in active]
            Z = (np.linalg.pinv(K, rcond=1e-11) @ np.vstack([-grad] + at))[:nc]
            ok = np.ones(Z.shape[1], dtype=bool)
            for g, i, l, h in cons:
                act = g @ Z + (AY[i] if i is not None else 0.0)
                ok &= (act >= l - tol) & (act <= h + tol)
            if ok.any():
                val = base + np.einsum("ij,ij->j", Z, grad + 0.5 * (Qc @ Z))
                best = min(best, float(val[ok].min()))
    return best


def enumerate_optimum(path, max_work=2_000_000):
    """("optimal", objective) or ("infeasible", None) of a convex (MI)QP by enumeration, without a solver but for the
    LP that shows it is bounded; None where it is too large, unbounded or that LP fails. Columns that share no row and
    no quadratic term are enumerated apart."""
    m = mps.read_mps(path)
    c, Q, A = dense(m)
    lo, hi, lb, ub = (np.array(v, dtype=float) for v in (m.row_lo, m.row_hi, m.lb, m.ub))
    if any(not np.any(A[i] != 0) and not lo[i] <= 0.0 <= hi[i] for i in range(m.num_cons)):
        return "infeasible", None
    total, unknown = 0.0, False
    for cols, rows in components(Q, A):
        v = component_minimum(c[cols], Q[np.ix_(cols, cols)], A[np.ix_(rows, cols)], lo[rows], hi[rows], lb[cols],
                              ub[cols], [m.is_int[j] for j in cols], max_work)
        if v == INF:
            return "infeasible", None
        unknown |= v is None
        total += v or 0.0
    if unknown:
        return None
    st, d = recession(m)
    if st != "Optimal" or c @ d < -1e-9:
        return None
    return "optimal", m.sense * total + m.obj_const


def reference(solve, name, path, label):
    """(status, objective) of a reference solver; ("failed", None) when it raises an error."""
    try:
        r = solve(str(path), 30, 1)
    except Exception as e:  # noqa: BLE001  (pyscipopt raises plain Exceptions)
        print(f"  {label}: {name} failed: {type(e).__name__}: {e}")
        return "failed", None
    return r["status"], r["objective"]


def same_answer(st, obj, rst, robj):
    """Does popso's (st, obj) agree with the decided answer (rst, robj)?"""
    if rst == "optimal" and st == "optimal":
        return obj is not None and robj is not None and abs(obj - robj) <= 1e-6 * max(1.0, abs(robj))
    return st == rst or (rst == "inf_or_unbd" and st in ("infeasible", "unbounded")) or \
        (st == "inf_or_unbd" and rst in ("infeasible", "unbounded"))


def run_popso(popso, path, sol, extra):
    out = subprocess.run([str(popso), str(path), "--threads", "1", "--time-limit", "30", "--gap", "1e-9",
                          "--mem-limit", "500", "--sol", str(sol)] + extra, capture_output=True, text=True,
                         timeout=120)
    st = re.search(r"^Status: (\S+)", out.stdout, re.M)
    ob = re.search(r"^Objective: (\S+)", out.stdout, re.M)
    if out.returncode != 0 or not st:
        return "ERROR " + (out.stderr or out.stdout)[-300:], None
    return st.group(1).lower(), (float(ob.group(1)) if ob and ob.group(1) != "-" else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--build", default=str(ROOT / "build"))
    ap.add_argument("--format", choices=["mps", "lp"], default="mps")
    ap.add_argument("--mip-frac", type=float, default=0.5, help="fraction of models with integer columns")
    ap.add_argument("--popso-args", default="", help="extra popso arguments")
    ap.add_argument("--out", help="directory for the models (default: temporary)")
    args = ap.parse_args()
    localcap.keep(1)
    popso = Path(args.build) / "popso"
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="qp_fuzz_"))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    extra = shlex.split(args.popso_args)
    bad = 0
    counts = {}
    apart = {"undecided": [], "failed": [], "wrong": []}  # models where the reference is of no use
    for k in range(args.n):
        m, mip = random_model(rng, k, args.mip_frac)
        name = f"qpfuzz{k}"
        path = out / f"{name}.{args.format}"
        m.write(path)
        mps_path = out / f"{name}.mps"
        if args.format != "mps":
            m.write(mps_path)
        ref_name = "scip" if mip else "highs"
        rst, robj = reference(refsolvers.solve_scip if mip else refsolvers.solve_highs, ref_name, mps_path, name)
        if not mip and rst not in ("optimal", "infeasible", "unbounded"):
            ref_name = "scip"
            rst, robj = reference(refsolvers.solve_scip, ref_name, mps_path, name)
        st, obj = run_popso(popso, path, out / "fuzz.sol", extra)
        if ref_name == "highs" and not (st == rst and same_answer(st, obj, rst, robj)):
            # HiGHS's QP solver has been seen to misreport maximization and unbounded QPs: SCIP decides.
            hst, hobj = rst, robj
            ref_name = "scip"
            rst, robj = reference(refsolvers.solve_scip, ref_name, mps_path, name)
            print(f"  {name}: HiGHS {hst} {hobj} vs popso {st} {obj}; SCIP {rst} {robj}")
        if rst == "failed":
            apart["failed"].append(name)
        if st == "unbounded" and rst != "unbounded" and unbounded_certificate(mps_path) is not None:
            # The references are unreliable on unbounded QPs (HiGHS reports finite "optima", SCIP
            # runs into its time limit); an LP certificate decides.
            print(f"  {name}: {ref_name} {rst} {robj}, popso unbounded: certified by a recession direction")
            ref_name, rst, robj = "certificate", "unbounded", None
        if rst not in ("optimal", "infeasible", "unbounded", "inf_or_unbd"):
            # No reference: popso's own point is still verified below.
            if rst != "failed":
                rst = "undecided"
                apart["undecided"].append(name)
            ok = not (st.startswith("ERROR") or (st in ("optimal", "unbounded") and obj is None))
        else:
            ok = same_answer(st, obj, rst, robj)
            if not ok and st in ("optimal", "infeasible"):
                found = enumerate_optimum(mps_path)
                if found is None:
                    print(f"  {name}: too large to enumerate, or not shown to be bounded")
                elif st == found[0] and same_answer(st, obj, *found):
                    print(f"  {name}: {ref_name} {rst} {robj} is wrong: enumeration confirms popso's {st} {obj}")
                    apart["wrong"].append(name)
                    ok = True
                    ref_name, (rst, robj) = "enumeration", found
                else:
                    print(f"  {name}: enumeration gives {found[0]} {found[1]}")
        if ok and obj is not None and st == "optimal":
            sol = solfile.read_sol(out / "fuzz.sol")
            v = mps.verify(mps.read_mps(mps_path), sol.values)
            ok = v.feasible and abs(v.objective - obj) <= 1e-7 * max(1.0, abs(obj))
            if not ok:
                print(f"  {name}: popso solution fails verification: {v.worst} (objective {v.objective})")
        if rst not in ("undecided", "failed"):
            key = f"{'miqp' if mip else 'qp'} {rst}"
            counts[key] = counts.get(key, 0) + 1
        if not ok:
            bad += 1
            print(f"BAD {name}: popso {st} {obj}, {ref_name} {rst} {robj}  ({path})")
        else:
            path.unlink()
            if mps_path.exists():
                mps_path.unlink()
    tail = "".join(f"; reference {kind} {len(names)}" + (f" ({', '.join(names)})" if names else "")
                   for kind, names in apart.items())
    print(f"{args.n} models ({', '.join(f'{k} {v}' for k, v in sorted(counts.items()))}): "
          f"{bad} mismatch(es){tail}" + (f"; kept in {out}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
