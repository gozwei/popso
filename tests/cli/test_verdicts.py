"""Tests of the benchmark tools' verdicts (ctest "verdicts"): right, in band and WRONG (benchmarks/lib/verdict.py),
for a .sol (run.py --judge, the path of every run), for a reference solver's stored result (load_references, the
public table) and in the summaries of ab.py. Standard library only; no solver is run.

usage: python3 test_verdicts.py <source dir>
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = None
run = mps = verdict = ab = None  # benchmarks/ modules, imported in main()

# max 1000 y - z, s.t. y <= x + 0 (row link), x <= 0 (row cap), 1e6 b - w <= 0 (row big), z >= 0; y in [0, 1] continuous,
# b binary, w <= 0.5. The optimum is 0; rows relaxed by 1e-6 allow y = 2e-6 (objective 0.002).
MODEL = """NAME toy
OBJSENSE
    MAX
ROWS
 N  obj
 L  link
 L  cap
 L  big
COLUMNS
    y  obj  1000  link  1
    x  link  -1  cap  1
    M1  'MARKER'  'INTORG'
    b  obj  1  big  1000000
    M2  'MARKER'  'INTEND'
    w  big  -1
RHS
    r  link  0
BOUNDS
 UP bnd  y  1
 FR bnd  x
 UP bnd  b  1
 UP bnd  w  0.5
ENDATA
"""


def sol(status, obj, **x):
    return (f"# Solution for model toy\n# Status = {status}\n"
            + (f"# Objective value = {obj!r}\n" if obj is not None else "")
            + "".join(f"{k} {v!r}\n" for k, v in x.items()))


class Verdicts(unittest.TestCase):
    """One .sol per verdict, through run.py --judge."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        (self.d / "toy.mps").write_text(MODEL)

    def judge(self, text, status="optimal", objective=0.0, bound=0.0):
        (self.d / "toy.sol").write_text(text)
        (self.d / "ref.json").write_text(json.dumps({"instances": {"toy": {
            "status": status, "objective": objective, "bound": bound, "sense": "max", "solvers": {}}}}))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = run.main(["--judge", str(self.d / "toy.sol"), str(self.d / "toy.mps"), "--reference",
                           str(self.d / "ref.json"), "--miplib-solu", str(self.d / "none.json")])
        return rc, out.getvalue()

    def check(self, text, rc, *words, **ref):
        got, out = self.judge(text, **ref)
        for w in words:
            self.assertIn(w, out)
        self.assertEqual(got, rc, out)

    def test_right(self):
        self.check(sol("OPTIMAL", 0.0, y=0, x=0, b=0, w=0), 0, "class ok, verdict right, why -")

    def test_in_band(self):
        self.check(sol("OPTIMAL", 1.8e-3, y=1.8e-6, x=0.9e-6, b=0, w=0), 0,
                   "class ok, verdict in band, why tolerance-point")

    def test_in_band_at_a_limit(self):
        self.check(sol("TIME_LIMIT", 1.8e-3, y=1.8e-6, x=0.9e-6, b=0, w=0), 0,
                   "class unsolved, verdict in band, why tolerance-point")

    def test_in_band_beyond_a_bound(self):
        self.check(sol("OPTIMAL", 1.8e-3, y=1.8e-6, x=0.9e-6, b=0, w=0), 0, "class noref, verdict in band",
                   status="timelimit", objective=-1.0)

    def test_lost(self):
        self.check(sol("OPTIMAL", 0.0, y=0, x=0, b=0, w=0), 1, "class WRONG, verdict WRONG, why lost",
                   objective=5.0, bound=5.0)

    def test_lost_infeasible(self):
        self.check(sol("INFEASIBLE", None), 1, "class WRONG, verdict WRONG, why lost")

    def test_infeasible_point(self):
        self.check(sol("OPTIMAL", 4e-3, y=4e-6, x=0.9e-6, b=0, w=0), 1,
                   "class WRONG, verdict WRONG, why infeasible-point")

    def test_misprint(self):
        self.check(sol("OPTIMAL", 1.0, y=0, x=0, b=0, w=0), 1, "verdict WRONG, why misprint")

    def test_integer_slack_is_not_in_band(self):
        # b = 4e-7 passes the verifier (within 1e-6 of 0, 1e6 b <= w); with b exact the rest is in band, so the
        # answer is only as good as that point: 1.8e-3 is
        self.check(sol("OPTIMAL", 1.8e-3, y=1.8e-6, x=0.9e-6, b=4e-7, w=0.4), 0, "verdict in band")

    def test_rejects_claim_resting_on_integer_slack(self):
        m = mps.read_mps(self.d / "toy.mps")
        b = verdict.band_check(m, {"y": 0.0, "x": 0.0, "b": 0.0, "w": 0.0})
        self.assertTrue(b["ok"])
        self.assertFalse(verdict.in_band(-1, 1.8e-3, 0.0, 1e-6, b))  # the rounded point gives 0, the answer says more


class Band(unittest.TestCase):
    """band_check is absolute where the verifier is relative to a row's side."""

    def model(self, side):
        m = mps.Model(col_names=["x"], obj=[-1.0], lb=[0.0], ub=[float("inf")], is_int=[False], semi=[False],
                      row_names=["r"], row_lo=[float("-inf")], row_hi=[side], row_cols=[[0]], row_vals=[[1.0]])
        return m

    def test_relative_miss_is_beyond(self):
        m, x = self.model(1000.0), {"x": 1000.0005}
        self.assertTrue(mps.verify(m, x).feasible)
        self.assertFalse(verdict.band_check(m, x)["ok"])
        self.assertTrue(verdict.band_check(m, {"x": 1000.0000009})["ok"])

    def test_rounding_at_the_rows_size(self):
        m = self.model(1e12)  # an ulp of 1e12 is 1.2e-4
        self.assertTrue(verdict.band_check(m, {"x": 1e12 + 1e-4})["ok"])
        self.assertFalse(verdict.band_check(m, {"x": 1e12 + 1.0})["ok"])

    def test_stored_result_without_a_check(self):
        self.assertFalse(verdict.in_band(1, -2.0, -1.0, 1e-6, None))


class References(unittest.TestCase):
    """HiGHS's and SCIP's rows: load_references (the tables' times) by the same rule."""

    def status(self, objective, band, sense="min"):
        with tempfile.TemporaryDirectory() as td:
            ref, solu = Path(td) / "ref.json", Path(td) / "solu.json"
            ver = {"feasible": True, "objective": objective, **({"band": band} if band else {})}
            ref.write_text(json.dumps({"instances": {"toy": {
                "status": "optimal", "objective": objective, "bound": objective, "sense": sense,
                "solvers": {"scip": {"status": "optimal", "objective": objective, "time": 3.0, "verify": ver}}}}}))
            solu.write_text(json.dumps({"instances": {"toy": {"status": "optimal", "objective": 100.0}}}))
            r = run.load_references(ref, solu)["toy"]
            return r["times"]["scip"][1], r.get("in_band", []), r["objective"]

    def test_rows(self):
        ok = {"ok": True, "objective": 99.0, "why": ""}
        self.assertEqual(self.status(100.0, None), ("optimal", [], 100.0))
        self.assertEqual(self.status(99.0, ok), ("optimal", ["scip"], 100.0))
        self.assertEqual(self.status(99.0, None), ("wrong", [], 100.0))
        self.assertEqual(self.status(99.0, {**ok, "ok": False}), ("wrong", [], 100.0))
        self.assertEqual(self.status(101.0, {**ok, "objective": 101.0}), ("wrong", [], 100.0))  # lost
        self.assertEqual(self.status(101.0, {**ok, "objective": 101.0}, "max"), ("optimal", ["scip"], 100.0))


class Summaries(unittest.TestCase):
    def test_pool(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "j.json"
            f.write_text(json.dumps({
                "seeds": [0], "per_instance": {"a": [1.0, 1.0], "b": [2.0, 2.0]}, "solved": {"A": 2, "B": 2},
                "wrong": {"A": [], "B": []}, "in_band": {"A": [], "B": [["a", 0, "in band: verified"]]},
                "ratio": 1.0, "ci90": [1.0, 1.0]}))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = ab.pool_jobs([str(f)])
        self.assertEqual(rc, 0)
        self.assertIn("wrong A 0  B 0, in band A 0  B 1  CRASH A 0  B 0  ratio", out.getvalue())
        self.assertIn("B: solved 2/2  wrong 0, in band 1  CRASH 0", out.getvalue())
        self.assertIn("in band B a seed 0: verified", out.getvalue())
        self.assertNotIn("NOT A PASS", out.getvalue())


def main():
    global SOURCE, run, mps, verdict, ab
    SOURCE = os.path.abspath(sys.argv.pop(1))
    sys.path.insert(0, os.path.join(SOURCE, "benchmarks"))
    import ab as ab_
    import run as run_
    from lib import mps as mps_, verdict as verdict_
    run, mps, verdict, ab = run_, mps_, verdict_, ab_
    unittest.main()


if __name__ == "__main__":
    main()
