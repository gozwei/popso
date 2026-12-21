#!/usr/bin/env python3
"""Self-test of qp_fuzz.py: the enumeration, and how a run counts a reference that fails, is undecided or is wrong. The
solvers are stand-ins (no SCIP, no popso; HiGHS solves the enumeration's small LPs); a few seconds.

    .venv/bin/python benchmarks/tools/qp_fuzz_selftest.py

Exit 0 when every check passed.
"""

import contextlib
import io
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qp_fuzz  # noqa: E402
from lib.modeler import Model  # noqa: E402

failures = []


def check(ok, what, detail=""):
    print(("  ok    " if ok else "  FAIL  ") + what + (f" ({detail})" if detail and not ok else ""), flush=True)
    if not ok:
        failures.append(what)


def fuzz_model(seed, k, tmp):
    """The path of model k of a seed, as qp_fuzz.py --seed draws it."""
    rng = np.random.default_rng(seed)
    for i in range(k + 1):
        m, _ = qp_fuzz.random_model(rng, i, 0.5)
    path = tmp / f"s{seed}-{k}.mps"
    m.write(path)
    return path


def small(tmp, name, build):
    m = Model(name)
    build(m)
    path = tmp / f"{name}.mps"
    m.write(path)
    return path


def enumeration(tmp):
    # T-0786: SCIP called the first unbounded and gave -11846 for the second.
    for k, want in ((78, 24.0625), (147, -0.125)):
        got = qp_fuzz.enumerate_optimum(fuzz_model(78614, k, tmp))
        check(got is not None and got[0] == "optimal" and abs(got[1] - want) < 1e-9,
              f"seed 78614 qpfuzz{k}: enumeration gives {want}", got)

    def rows(m):  # min (x - 2.5)^2 - 6.25 + (y - 2)^2 - 4, x integer, x + y <= 3: x = 2, y = 1 or x = 1, y = 2
        x, y = m.add_var(lb=0, ub=5, vtype="I", obj=-5, name="x"), m.add_var(lb=-qp_fuzz.INF, obj=-4, name="y")
        m.add_quad(x, x, 1.0)
        m.add_quad(y, y, 1.0)
        m.add_constr(x + y <= 3, "r")

    def no_point(m):  # 2 x = 3 with x integer
        x = m.add_var(lb=0, ub=5, vtype="I", name="x")
        m.add_constr(2 * x == 3, "r")

    def unbounded(m):
        x, y = m.add_var(lb=0, obj=-1, name="x"), m.add_var(lb=0, ub=1, obj=1, name="y")
        m.add_quad(y, y, 1.0)
        m.add_constr(x - y >= 0, "r")

    def large(m):
        for j in range(8):
            m.add_var(lb=0, ub=99, vtype="I", obj=-1, name=f"x{j}")
        m.add_constr(qp_fuzz.lin([1.0] * 8, m.vars) <= 50, "r")

    got = qp_fuzz.enumerate_optimum(small(tmp, "rows", rows))
    check(got is not None and got[0] == "optimal" and abs(got[1] + 9.0) < 1e-9, "a row across both kinds: -9", got)
    check(qp_fuzz.enumerate_optimum(small(tmp, "no_point", no_point)) == ("infeasible", None), "no integer point")
    check(qp_fuzz.enumerate_optimum(small(tmp, "unbounded", unbounded)) is None, "unbounded: no answer")
    check(qp_fuzz.enumerate_optimum(small(tmp, "large", large)) is None, "too large: no answer")


def run(scip, popso):
    """(exit status, output) of qp_fuzz.py on two MIQPs, with stand-ins for SCIP and popso (functions of the path)."""
    saved = qp_fuzz.refsolvers.solve_scip, qp_fuzz.run_popso, sys.argv
    text = io.StringIO()
    qp_fuzz.refsolvers.solve_scip = lambda path, *a: scip(path)
    qp_fuzz.run_popso = lambda binary, path, sol, extra: popso(path, sol)
    try:
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(text):
            sys.argv = ["qp_fuzz.py", "--n", "2", "--seed", "1", "--mip-frac", "1", "--out", out]
            code = qp_fuzz.main()
    finally:
        qp_fuzz.refsolvers.solve_scip, qp_fuzz.run_popso, sys.argv = saved
    return code, text.getvalue()


def counting():
    def right(path, sol=None):
        return qp_fuzz.enumerate_optimum(path)

    def off(path, sol=None):
        st, obj = right(path)
        return ("infeasible", None) if st == "optimal" else ("optimal", 1.0)

    def as_ref(answer):
        return lambda path: dict(zip(("status", "objective"), answer(path)))

    def raises(path):
        raise Exception("SCIP: error in LP solver!")

    def summary(text):
        return text.strip().splitlines()[-1]

    both = r"2 \(qpfuzz0, qpfuzz1\)"
    none = "reference undecided 0; reference failed 0; reference wrong 0"
    answered = {}
    verify, read_sol = qp_fuzz.mps.verify, qp_fuzz.solfile.read_sol
    # The stand-in popso writes no point: the verification is not what is tested here.
    qp_fuzz.solfile.read_sol = lambda path: type("Sol", (), {"values": {}})
    qp_fuzz.mps.verify = lambda m, values: type("V", (), {"feasible": True, "objective": answered["obj"], "worst": ""})

    def popso(answer):
        def f(path, sol):
            st, obj = answer(path)
            answered["obj"] = obj
            return st, obj
        return f

    try:
        code, text = run(as_ref(right), popso(right))
        check(code == 0 and ": 0 mismatch(es); " + none in summary(text), "reference and popso agree", text)
        code, text = run(raises, popso(right))
        check(code == 0 and re.search("0 mismatch.*undecided 0; reference failed " + both, summary(text))
              and text.count("scip failed: Exception: SCIP: error in LP solver!") == 2,
              "a reference that raises is counted as failed, named, and the run goes on", text)
        certificate, qp_fuzz.unbounded_certificate = qp_fuzz.unbounded_certificate, lambda path: -1.0
        try:
            code, text = run(raises, lambda path, sol: ("unbounded", None))
        finally:
            qp_fuzz.unbounded_certificate = certificate
        check(code == 0 and re.search(r"\(miqp unbounded 2\): 0 mismatch.*undecided 0; reference failed " + both,
                                      summary(text)), "it is counted as failed where a certificate decides too", text)
        code, text = run(lambda path: {"status": "timelimit", "objective": 1.0}, popso(right))
        check(code == 0 and re.search("0 mismatch.*undecided " + both + "; reference failed 0", summary(text)),
              "a reference without an answer is undecided", text)
        code, text = run(as_ref(off), popso(right))
        check(code == 0 and re.search("0 mismatch.*failed 0; reference wrong " + both, summary(text)),
              "a wrong reference, popso confirmed by enumeration", text)
        code, text = run(as_ref(right), popso(off))
        check(code == 1 and "2 mismatch(es); " + none in summary(text) and text.count("BAD") == 2,
              "a wrong popso stays a mismatch", text)
        code, text = run(raises, lambda path, sol: ("ERROR x", None))
        check(code == 1 and re.search("2 mismatch.*reference failed " + both, summary(text)),
              "popso's error is a mismatch without a reference too", text)
    finally:
        qp_fuzz.mps.verify, qp_fuzz.solfile.read_sol = verify, read_sol


def main():
    with tempfile.TemporaryDirectory() as tmp:
        enumeration(Path(tmp))
    counting()
    print(f"{len(failures)} check(s) failed" if failures else "all checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
