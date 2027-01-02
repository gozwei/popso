"""Tests of the benchmark tools' verdicts (ctest "verdicts"): right, in band and WRONG (benchmarks/lib/verdict.py),
for a .sol (run.py --judge, the path of every run), for a reference solver's stored result (load_references, the
public table) and in the summaries of ab.py; and whether tools/lp_resolve.py's solvers agree. Standard library only; no
solver is run.

usage: python3 test_verdicts.py <source dir>
"""
import contextlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SOURCE = None
run = mps = verdict = ab = lp_resolve = None  # benchmarks/ modules, imported in main()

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


class Judged(unittest.TestCase):
    """A .sol of toy.mps through run.py --judge."""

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


class Verdicts(Judged):
    """One .sol per verdict."""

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


class RoundedProducts(Judged):
    """T-0685 (the outside review's case C): min Z, s.t. 12 (10.00000000093... X - 10737427841 Y) - Z <= 0 with X and Y
    fixed. Every product rounds to the same double, so Z = 0 looks feasible; exactly it misses the row by 1.07e-5."""

    def setUp(self):
        super().setUp()
        col = "".join(f" X{i} R 10.000000000931322574615478515625\n Y{i} R -10737427841\n" for i in range(12))
        fix = "".join(f" FX b X{i} 1073742784\n FX b Y{i} 1\n" for i in range(12))
        (self.d / "toy.mps").write_text(
            "NAME dot\nROWS\n N OBJ\n L R\nCOLUMNS\n M0 'MARKER' 'INTORG'\n" + col
            + " Z R -1 OBJ 1\n M1 'MARKER' 'INTEND'\nRHS\n b R 0\nBOUNDS\n" + fix + " BV b Z\nENDATA\n")

    def point(self, z):
        return {**{f"X{i}": 1073742784 for i in range(12)}, **{f"Y{i}": 1 for i in range(12)}, "Z": z}

    def test_wrong_point(self):
        self.check(sol("OPTIMAL", 0.0, **self.point(0)), 1, "class WRONG, verdict WRONG, why infeasible-point",
                   "row R misses", objective=1.0, bound=1.0)
        self.assertFalse(verdict.band_check(mps.read_mps(self.d / "toy.mps"), self.point(0))["ok"])
        m = mps.read_mps(self.d / "toy.mps")
        x = [float(self.point(0)[n]) for n in m.col_names]
        ulp4 = 4 * 2.0**-19  # of the largest term, 1.07e10
        self.assertAlmostEqual(verdict._miss(m.row_cols[0], m.row_vals[0], {}, m.row_lo[0], m.row_hi[0], x) + ulp4,
                               1.0728836e-5, delta=1e-12)

    def test_reference_point(self):
        self.check(sol("OPTIMAL", 1.0, **self.point(1)), 0, "class ok, verdict right, why -", objective=1.0, bound=1.0)
        self.assertTrue(verdict.band_check(mps.read_mps(self.d / "toy.mps"), self.point(1))["ok"])


class MpsForms(unittest.TestCase):
    """benchmarks/lib/mps.py takes '$' comments and LAZYCONS as the solver's reader does (T-1207, T-1208; the lines
    of tests/test_mps.cpp)."""

    def read(self, text):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.mps"
            path.write_text(text)
            return mps.read_mps(path)

    def rows(self, m):
        return {n: (m.row_lo[i], m.row_hi[i], {m.col_names[j]: v for j, v in zip(m.row_cols[i], m.row_vals[i])})
                for i, n in enumerate(m.row_names)}

    def columns(self, m):
        return {n: (m.obj[j], m.lb[j], m.ub[j], m.is_int[j]) for j, n in enumerate(m.col_names)}

    def same(self, a, b):
        self.assertEqual(self.rows(a), self.rows(b))
        self.assertEqual(self.columns(a), self.columns(b))
        self.assertEqual((a.quad, a.sos, a.indicators, a.obj_const), (b.quad, b.sos, b.indicators, b.obj_const))

    def test_comments(self):
        plain = ("NAME t\nROWS\n N obj\n E r1\n L r2\n G r3\nCOLUMNS\n x obj 1 r1 1\n x r2 2\n y r1 1\n y obj 0\n"
                 " z r3 1\n w r3 1\nRHS\n RHS r1 4 r2 5\n RHS r3 1\nRANGES\n RNG r2 2\nBOUNDS\n UP BND x 4\n"
                 " FR BND y\n LO BND z 1\n BV BND w\nENDATA\n")
        noted = ("NAME t\nROWS\n N obj  $ the cost\n E  r1        $t5                  0\n L r2 $\n"
                 " G r3 $ a b c d e f g h i j\nCOLUMNS\n x obj 1 r1 1 $ both\n x r2 2 $note\n y r1 1 $ r2 7\n"
                 " y obj 0   $ empty column\n z r3 1 $ a b c d e f g h\n w r3 1 $r9 5\nRHS\n RHS r1 4 r2 5 $ c\n"
                 " RHS r3 1 $ c d\nRANGES\n RNG r2 2 $ c\nBOUNDS\n UP BND x 4 $ c\n FR BND y $ c d e\n"
                 " LO BND z 1 $c\n BV BND w $c\nENDATA\n")
        self.same(self.read(plain), self.read(noted))
        unnamed = ("RHS\n r1 4 $ c\n r2 5 r3 1 $c\nRANGES\n r2 2 $c\nBOUNDS\n UP x 4 $c\n FR y $c\n"
                   " LO z 1 $ c\n BV w $ c d\nENDATA\n")
        self.same(self.read(plain), self.read(plain[:plain.index("RHS\n")] + unnamed))

    def test_comments_in_other_sections(self):
        text = ("NAME t\nROWS\n N obj 2 1 0 0{0}\n L r\n L i\nCOLUMNS\n M 'MARKER' 'INTORG'{0}\n x r 1\n x i 1\n"
                " y i 1\nRHS\n RHS r 1\nBOUNDS\n UP BND x 1\n UP BND y 1\nQUADOBJ\n x x 2{0}\nSOS\n"
                " S1 SOS s 1{0}\n x 1{0}\n y 2\nINDICATORS\n IF i x 1{0}\nENDATA\n")
        self.same(self.read(text.format("")), self.read(text.format(" $ c d")))

    def test_dollar_names(self):
        m = self.read("NAME t\nROWS\n N $obj\n L $r $ c\n G s\nCOLUMNS\n $x $obj 1 $r 2\n $x s 1 $ $r 5\n"
                      " $y s 1 $r 3 $ c\n z s 1 $r 4\nRHS\n $RHS s 1 $r 8\nRANGES\n $RNG s 1 $r 2 $ c\n"
                      "BOUNDS\n UP $B $x 4 $ c\n FR $B $y\n MI $B z $ c\nENDATA\n")
        rows, columns = self.rows(m), self.columns(m)
        self.assertEqual(rows["$r"], (6.0, 8.0, {"$x": 2.0, "$y": 3.0, "z": 4.0}))
        self.assertEqual(columns["$x"], (1.0, 0.0, 4.0, False))
        self.assertEqual(columns["$y"][1], -math.inf)
        self.assertEqual(columns["z"][1], -math.inf)

    def test_lazycons(self):
        tail = "COLUMNS\n x obj 1 a 1\n x b 1 c 1\nRHS\n RHS a 2 b 3\nENDATA\n"
        rows = self.read("NAME t\nROWS\n N obj\n L a\n L b\n G c\n" + tail)
        lazy = self.read("NAME t\nROWS\n N obj\n L a\nLAZYCONS\n L b $ c\n G  c\n" + tail)
        self.same(rows, lazy)
        self.assertEqual(self.rows(lazy)["b"][1], 3.0)
        with self.assertRaisesRegex(mps.MPSError, "lazy constraint cannot be"):
            self.read("NAME t\nROWS\n N obj\nLAZYCONS\n N f\nENDATA\n")

    def test_two_bound_lines(self):
        """The 13 cases of tests/test_mps.cpp (mps_two_bound_lines): the solver's reading (MILP_MPS_BV_KEEP)."""
        for first, second, lb, ub in (
                ("FX BND x 0", "BV BND x", 0, 0), ("UP BND x 0", "BV BND x", 0, 0), ("FX BND x 1", "BV BND x", 1, 1),
                ("LO BND x 1", "BV BND x", 1, 1), ("FX BND x 3", "BV BND x", 3, 1), ("UP BND x -1", "BV BND x", 0, -1),
                ("UP BND x 5", "BV BND x", 0, 1), ("BV BND x", "FX BND x 0", 0, 0), ("BV BND x", "UP BND x 0", 0, 0),
                ("BV BND x", "UP BND x 5", 0, 5), ("UP BND x 3", "UP BND x 5", 0, 5), ("UP BND x 5", "UP BND x 3", 0, 3),
                ("FX BND x 0", "UP BND x 4", 0, 4)):
            with self.subTest(first=first, second=second):
                m = self.read(f"NAME t\nROWS\n N obj\n L r\nCOLUMNS\n x obj 1 r 1\n y obj 1 r 1\nRHS\n RHS r 9\n"
                              f"BOUNDS\n {first}\n {second}\nENDATA\n")
                self.assertEqual(self.columns(m), {"x": (1.0, lb, ub, "BV" in first + second),
                                                   "y": (1.0, 0.0, math.inf, False)})
                # The judge takes the points within the bounds, and no point where the lines leave no value.
                for x in (-1, 0, 1, 3):
                    ok = lb <= x <= ub
                    self.assertEqual(mps.verify(m, {"x": x, "y": 0}).feasible, ok, x)
                    self.assertEqual(verdict.band_check(m, {"x": x, "y": 0})["ok"], ok, x)

    def test_second_bound_set(self):
        """Only the first named set counts, as for the solver's reader (tests/test_mps.cpp, mps_second_bound_set)."""
        head = "NAME t\nROWS\n N obj\nCOLUMNS\n"
        cols = " x obj 1\n y obj 1\n z obj 1\n M 'MARKER' 'INTORG'\n i obj 1\n M 'MARKER' 'INTEND'\nBOUNDS\n"
        first = " LO x 1\n UP BND x 4\n BV BND y\n SC BND z 5\n"
        others = " FX OTHER x 0\n FR OTHER y\n SC OTHER z 9\n BV THIRD z\n UP OTHER i 7\n MI OTHER nocolumn\n"
        m, plain = self.read(head + cols + first + others + "ENDATA\n"), self.read(head + cols + first + "ENDATA\n")
        self.same(m, plain)
        self.assertEqual(m.semi, plain.semi)
        self.assertEqual(self.columns(m), {"x": (1.0, 1, 4, False), "y": (1.0, 0, 1, True), "z": (1.0, 0, 5, False),
                                           "i": (1.0, 0, 1, True)})
        self.assertEqual((len(m.warnings), len(plain.warnings)), (1, 0))
        self.assertIn("multiple BOUNDS sets", m.warnings[0])


# min 2 x + 3 y + 100, s.t. x + y >= 4, x, y in [0, 1e9]: the optimum is 108. MAX: max -2 x - 3 y - 100, the optimum
# -108.
OFFSET = """NAME toy
OBJSENSE
    {sense}
ROWS
 N  obj
 G  need
COLUMNS
    x  obj  {x}  need  1
    y  obj  {y}  need  1
RHS
    r  obj  {const}  need  4
BOUNDS
 UP bnd  x  1e9
 UP bnd  y  1e9
ENDATA
"""


class Negative(Judged):
    """T-0686 (the outside review, section 4): what the judge let pass. Each is judged through a whole run.py run of a
    stand-in solver that prints the summary lines given and leaves the .sol given."""

    def model(self, sense="MIN"):
        c = 1 if sense == "MIN" else -1
        (self.d / "toy.mps").write_text(OFFSET.format(sense=sense, x=2 * c, y=3 * c, const=-100 * c))

    def solve(self, text, log="", status="optimal", objective=108.0, bound=None, ref=True, opts=()):
        """The record of a run whose solver writes the .sol `text` (None: no file) and prints `log`."""
        (self.d / "answer.sol").write_text(text or "")
        (self.d / "stub.py").write_text(
            "import shutil, sys\n" + f"print({log!r})\n"
            + (f"shutil.copyfile({str(self.d / 'answer.sol')!r}, sys.argv[sys.argv.index('--sol') + 1])\n"
               if text is not None else ""))
        (self.d / "ref.json").write_text(json.dumps({"instances": {"toy": {
            "status": status, "objective": objective, "bound": objective if bound is None else bound,
            "solvers": {}}} if ref else {}}))
        res = self.d / "res"
        shutil.rmtree(res, ignore_errors=True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            run.main(["--solver", f'"{Path(sys.executable).as_posix()}" "{(self.d / "stub.py").as_posix()}"',
                      str(self.d / "toy.mps"), "--out-dir", str(res), "--reference", str(self.d / "ref.json"),
                      "--miplib-solu", str(self.d / "none.json"), "-t", "20",
                      # the tag finds this process's folders for the clean-up below
                      "--tag", f"verdicts-{os.getpid()}", *opts])
        for kept in (run.BENCH / "results" / "tmp").glob(f"*_verdicts-{os.getpid()}"):  # a failing run's logs
            shutil.rmtree(kept)
        (f,) = res.glob("*.json")
        d = json.loads(f.read_text())
        self.out, self.summary = out.getvalue(), d["summary"]
        (rec,) = d["results"]
        return rec

    def verdict(self, rec, cls, why=None):
        self.assertEqual((rec["class"], rec.get("why")), (cls, why), rec["message"])
        self.assertEqual(rec.get("verdict"), {"ok": "right", "noref": "right", "WRONG": "WRONG"}.get(cls))

    # 1. violations are absolute

    def test_violation_is_not_scaled_by_the_side(self):
        """The review's case: min 0, x <= 1e9, x = 1000000001."""
        for rows, bound in (("", " UP bnd  x  1e9\n"), (" L  cap\n", " FR bnd  x\n")):
            with self.subTest("row" if rows else "bound"):
                (self.d / "toy.mps").write_text(
                    f"NAME toy\nROWS\n N  obj\n G  any\n{rows}COLUMNS\n    x  any  1" + ("  cap  1" if rows else "")
                    + "\nRHS\n    r  any  0" + ("  cap  1e9" if rows else "") + f"\nBOUNDS\n{bound}ENDATA\n")
                rec = self.solve(sol("OPTIMAL", 0.0, x=1000000001), objective=0.0)
                self.verdict(rec, "WRONG", "infeasible-point")
                self.assertEqual(rec["abs_viol"], 1.0)
                self.assertLess(rec["max_viol"], 1e-6)  # the old measure, relative to the side, is kept beside it
                self.assertTrue(rec["feasible_rel"])
                self.assertFalse(rec["band"]["ok"])
                self.verdict(self.solve(sol("OPTIMAL", 0.0, x=1000000000), objective=0.0), "ok")

    def test_violation_at_the_tolerance(self):
        """A bound or row missed by the solver's own 1e-6 is no violation, whatever the last bit says."""
        for side in (3.0, 1000.0, 123456.0):
            m = mps.Model(col_names=["x"], obj=[0.0], lb=[0.0], ub=[side], is_int=[False], semi=[False],
                          row_names=["r"], row_lo=[float("-inf")], row_hi=[side], row_cols=[[0]], row_vals=[[1.0]])
            self.assertTrue(mps.verify(m, {"x": side + 1e-6}).feasible, side)
            self.assertFalse(mps.verify(m, {"x": side + 1.1e-6}).feasible, side)

    # 2. values that are no numbers

    def test_non_finite_values_are_errors(self):
        self.model()
        for name, text in (("objective nan", sol("OPTIMAL", float("nan"), x=4, y=0)),
                           ("objective inf", sol("OPTIMAL", float("inf"), x=4, y=0)),
                           ("no objective line", sol("OPTIMAL", None, x=4, y=0)),
                           ("a value nan", sol("OPTIMAL", 108.0, x=4, y=float("nan"))),
                           ("a value inf", sol("TIME_LIMIT", 108.0, x=4, y=float("inf")))):
            with self.subTest(name):
                self.verdict(self.solve(text), "error")

    def test_non_finite_recomputed_objective_is_an_error(self):
        (self.d / "toy.mps").write_text("NAME toy\nROWS\n N  obj\n G  any\nCOLUMNS\n    x  obj  1e200  any  1\n"
                                        "    y  obj  -1e200  any  1\nRHS\n    r  any  0\nENDATA\n")
        for y in (0, 1e200):  # inf, and inf - inf
            rec = self.solve(sol("OPTIMAL", 0.0, x=1e200, y=y), objective=0.0)
            self.verdict(rec, "error")
            self.assertIn("finite", rec["message"])

    def test_bound_nan_is_an_error(self):
        self.model()
        rec = self.solve(sol("TIME_LIMIT", 108.0, x=4, y=0), "Bound: nan")
        self.verdict(rec, "error")
        self.assertIsNone(rec["bound"])

    # 3. the reported bound

    def test_bound_beyond_the_point(self):
        """A lower bound above the verified point's objective is refuted by the point: at a limit too, in both senses,
        the objective's constant counted in."""
        for sense, s in (("MIN", 1), ("MAX", -1)):
            self.model(sense)
            for status, cls in (("TIME_LIMIT", "unsolved"), ("OPTIMAL", "ok")):
                with self.subTest(sense=sense, status=status):
                    text = sol(status, s * 108.0, x=4, y=0)
                    ref = dict(objective=s * 108.0)
                    self.verdict(self.solve(text, f"Bound: {s * 108.01:.10g}", **ref), "WRONG", "bound")
                    self.verdict(self.solve(text, f"Bound: {'inf' if s > 0 else '-inf'}", **ref), "WRONG", "bound")
                    for b in (108.0, 108.00001):  # within 1e-6 relative
                        self.verdict(self.solve(text, f"Bound: {s * b:.10g}", **ref), cls)
            # without the constant the bound 50 would be above the objective 8
            rec = self.solve(sol("TIME_LIMIT", s * 108.0, x=4, y=0), f"Bound: {s * 50}", objective=s * 108.0)
            self.verdict(rec, "unsolved")
            self.assertEqual(rec["bound"], s * 50)

    def test_bound_beyond_the_reference(self):
        """The same of a solution somebody else found: the run says that there is none as good."""
        self.model()
        for status in ("optimal", "timelimit"):  # proven, best known
            rec = self.solve(sol("TIME_LIMIT", 120.0, x=10, y=0), "Bound: 110", status=status, bound=100.0)
            self.verdict(rec, "WRONG", "bound")
        self.verdict(self.solve(sol("TIME_LIMIT", None), "Bound: 110"), "WRONG", "bound")
        self.verdict(self.solve(sol("TIME_LIMIT", None), "Bound: 107"), "unsolved")

    def test_optimal_with_the_gap_open(self):
        """OPTIMAL says that the requested gap (--gap) is closed: an open one is WRONG where nothing else proves the
        answer, and right but named where the reference does (binkar10_1: postsolve's re-solve)."""
        self.model()
        text = sol("OPTIMAL", 108.0, x=4, y=0)
        self.verdict(self.solve(text, "Bound: 107.9", ref=False), "WRONG", "gap")
        self.verdict(self.solve(text, "Bound: 107.9", status="timelimit", bound=100.0), "WRONG", "gap")
        rec = self.solve(text, "Bound: 107.9")
        self.verdict(rec, "ok")
        self.assertAlmostEqual(rec["gap_open"], 0.1 / 108)
        self.assertIn("gap open", rec["message"])
        self.assertNotIn("gap_open", self.solve(text, "Bound: 108"))
        for ref in (True, False):
            self.verdict(self.solve(text, "Bound: -inf", ref=ref), "WRONG", "gap")
            self.verdict(self.solve(text, "Bound: 107.9", ref=ref, opts=["--gap", "1e-3"]), "ok" if ref else "noref")
            self.verdict(self.solve(text, "Bound: 107.99995", ref=ref), "ok" if ref else "noref")
        # several objectives: the first one's distance to its bound is the room the later ones used
        self.verdict(self.solve(text, "Objective 0 (a, priority 2): 108\nObjective 1 (b, priority 1): 3\nBound: 107.9"),
                     "ok")

    def test_gap_open_is_counted(self):
        """The summary line and the file say how many, also when there are none, and keep the fields before it."""
        self.model()
        text = sol("OPTIMAL", 108.0, x=4, y=0)
        line = "instances 1  solved 1  unsolved 0  memlimit 0  errors 0  WRONG 0, in band 0  CRASH 0  gap open "
        for bound, n in ((107.9, 1), (108, 0)):
            self.solve(text, f"Bound: {bound}")
            self.assertIn(f"{line}{n}  numeric point off 0\n", self.out)
            self.assertEqual(self.summary["gap_open"], n)
        self.solve(text, "Bound: 107.9", ref=False)  # WRONG: counted there
        self.assertIn("WRONG 1, in band 0  CRASH 0  gap open 0  numeric point off 0\n", self.out)

    # 4. statuses by name

    def test_statuses_by_name(self):
        self.model()
        names = {"TIME_LIMIT": "timelimit", "ITERATION_LIMIT": "iterlimit", "NODE_LIMIT": "nodelimit",
                 "INTERRUPTED": "interrupted", "NUMERIC": "numeric", "NONCONVEX": "nonconvex", "UNKNOWN": "unknown"}
        for raw, status in names.items():
            for ref in (True, False):
                with self.subTest(raw, ref=ref):
                    rec = self.solve(sol(raw, 108.0, x=4, y=0), ref=ref)
                    self.assertEqual((rec["class"], rec["status"]), ("unsolved", status))
        for ref in (True, False):
            self.assertEqual(self.solve(sol("MEMORY_LIMIT", None), ref=ref)["class"], "memlimit")

    def test_a_status_without_a_claim_does_not_excuse_the_point(self):
        """The row needs 4: the point gives 4 - 2e-6, within 1e-6 of the side only. NUMERIC alone is apart (T-0710)."""
        self.model()
        for raw in ("OPTIMAL", "TIME_LIMIT", "ITERATION_LIMIT", "NODE_LIMIT", "MEMORY_LIMIT", "INTERRUPTED",
                    "NONCONVEX", "UNKNOWN"):
            with self.subTest(raw):
                rec = self.solve(sol(raw, 107.999996, x=3.999998, y=0))
                self.verdict(rec, "WRONG", "infeasible-point")
                self.assertNotIn("numeric_point_off", rec)
                self.assertIn("WRONG 1, in band 0  CRASH 0  gap open 0  numeric point off 0\n", self.out)

    # 5. NUMERIC vouches for no answer (T-0710)

    def test_numeric_point_off(self):
        """Not WRONG and not solved, with and without a reference, whatever the point's objective; named and counted."""
        self.model()
        line = ("instances 1  solved 0  unsolved 1  memlimit 0  errors 0  WRONG 0, in band 0  CRASH 0  gap open 0  "
                "numeric point off ")
        for ref in (dict(), dict(ref=False), dict(status="timelimit", bound=100.0),
                    dict(status="infeasible", objective=None)):
            for x, z in ((3.999998, 107.999996), (1.0, 102.0)):  # off by 2e-6; by 3, and better than the optimum
                with self.subTest(ref=ref, x=x):
                    rec = self.solve(sol("NUMERIC", z, x=x, y=0), opts=["--save-sols", str(self.d / "starts")], **ref)
                    self.verdict(rec, "unsolved")
                    off = rec["numeric_point_off"]
                    self.assertAlmostEqual(off["miss"], 4 - x)
                    self.assertAlmostEqual(off["objective"], z)
                    self.assertIn("row need", off["where"])
                    self.assertIn("numeric point off: row need", rec["message"])
                    self.assertIsNone(rec["objective"])  # no answer to measure a gap with, nor a start file
                    self.assertNotIn("objective_recomputed", rec)
                    self.assertFalse((self.d / "starts" / "toy.sol").exists())
                    self.assertIn(f"{line}1\n", self.out)
                    self.assertEqual(self.summary["numeric_point_off"], 1)
        for text in (sol("NUMERIC", 108.0, x=4, y=0), sol("NUMERIC", None)):  # a point that holds, and none
            rec = self.solve(text)
            self.verdict(rec, "unsolved")
            self.assertNotIn("numeric_point_off", rec)
            self.assertIn(f"{line}0\n", self.out)
            self.assertEqual(self.summary["numeric_point_off"], 0)

    def test_numeric_point_off_keeps_the_bound_judged(self):
        """Against the reference's solution; not against the point, which is none."""
        self.model()
        off = sol("NUMERIC", 102.0, x=1, y=0)
        rec = self.solve(off, "Bound: 110")
        self.verdict(rec, "WRONG", "bound")
        self.assertNotIn("numeric_point_off", rec)  # counted as WRONG, not twice
        self.verdict(self.solve(off, "Bound: 107"), "unsolved")
        self.verdict(self.solve(off, "Bound: nan"), "error")

    def test_numeric_point_that_holds_is_judged(self):
        """Better than the proven optimum: WRONG beyond the band, named in band within it. A misprint is WRONG."""
        (self.d / "toy.mps").write_text("NAME toy\nROWS\n N  obj\n G  any\nCOLUMNS\n M1 'MARKER' 'INTORG'\n"
                                        "    b  obj  1000  any  1\n M2 'MARKER' 'INTEND'\nRHS\n    r  any  -1\n"
                                        "BOUNDS\n LO bnd  b  -1\n UP bnd  b  1\nENDATA\n")
        # within the verifier's 1e-6 of the integer 0, worth 9e-4; with b exact the point gives 0
        self.verdict(self.solve(sol("NUMERIC", -9e-4, b=-9e-7), objective=0.0), "WRONG", "beyond-band")
        rec = self.solve(sol("NUMERIC", -1000.0, b=-1), objective=0.0)
        self.assertEqual((rec["class"], rec["verdict"], rec["why"]), ("unsolved", "in band", "tolerance-point"))
        self.verdict(self.solve(sol("NUMERIC", 5.0, b=0), objective=0.0), "WRONG", "misprint")

    def test_no_status_is_an_error(self):
        self.model()
        for text in (sol("OPTIMUM", 108.0, x=4, y=0), "# Objective value = 108\nx 4\ny 0\n", ""):
            self.verdict(self.solve(text), "error")

    def test_files_on_another_drive(self):
        """Windows: no relative path leads from drive D: (the repository) to C: (the files), os.path.relpath raises
        (T-0793, the public CI). The paths are then absolute, in the messages and in the record."""
        self.model()
        other = ValueError("path is on mount 'C:', start on mount 'D:'")
        with mock.patch("os.path.relpath", side_effect=other):
            rec = self.solve(sol("OPTIMAL", 108.0, x=4, y=0))
            self.assertEqual(run.repo_rel(run.BENCH / "run.py"), "benchmarks/run.py")
            self.assertTrue(os.path.isabs(run._shown(self.d / "toy.mps")))
        self.verdict(rec, "ok")
        self.assertEqual(rec["file"], os.path.abspath(self.d / "toy.mps"))

    def test_quoted_solver_on_windows(self):
        """Windows: the words of --solver lose the quotes around them and keep their backslashes (T-0793, the public
        CI: no program is named "python.exe" with the quotes). Elsewhere a shell's rules, as ever."""
        exe = self.d / "a b" / "popso.exe"  # it exists: no other name is tried
        exe.parent.mkdir()
        exe.touch()
        for q in "\"'":
            spec = f"{q}{exe}{q} {q}C:\\x y\\stub.py{q} --seed 1 C:\\it's"
            with self.subTest(q), mock.patch("os.name", "nt"):
                self.assertEqual(run.resolve_solver(spec), [str(exe), "C:\\x y\\stub.py", "--seed", "1", "C:\\it's"])
        with mock.patch("os.name", "posix"):
            self.assertEqual(run.resolve_solver(f'"{exe.as_posix()}" "x y" --seed 1'),
                             [exe.as_posix(), "x y", "--seed", "1"])


class SameSecond(Judged):
    """T-0990: two runs of one model and commit started in the same second shared their results files and their
    scratch folder, and one of two run side by side exited 1."""

    def test_two_runs_in_one_second(self):
        (self.d / "answer.sol").write_text(sol("OPTIMAL", 0.0, y=0, x=0, b=0, w=0))
        (self.d / "stub.py").write_text(
            "import os, shutil, sys\n"
            "out = sys.argv[sys.argv.index('--sol') + 1]\n"
            f"open({str(self.d / 'folders')!r}, 'a').write(os.path.dirname(out) + '\\n')\n"
            f"shutil.copyfile({str(self.d / 'answer.sol')!r}, out)\n")
        (self.d / "ref.json").write_text(json.dumps({"instances": {"toy": {
            "status": "optimal", "objective": 0.0, "bound": 0.0, "sense": "max", "solvers": {}}}}))
        # run.py in a process of its own, as two callers have it, with the clock stopped
        stopped = ("import datetime, sys, types\n"
                   f"sys.path.insert(0, {os.path.join(SOURCE, 'benchmarks')!r})\n"
                   "import run\n"
                   "class Stopped(datetime.datetime):\n"
                   "    now = classmethod(lambda cls: cls(2026, 1, 1))\n"
                   "run.dt = types.SimpleNamespace(datetime=Stopped)\n"
                   "sys.exit(run.main(sys.argv[1:]))\n")
        cmd = [sys.executable, "-c", stopped,
               "--solver", f'"{Path(sys.executable).as_posix()}" "{(self.d / "stub.py").as_posix()}"',
               str(self.d / "toy.mps"), "--out-dir", str(self.d / "res"), "--reference", str(self.d / "ref.json"),
               "--miplib-solu", str(self.d / "none.json"), "-t", "20"]
        for _ in range(2):
            p = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        first, second = (self.d / "folders").read_text().splitlines()
        self.assertNotEqual(first, second)
        self.assertEqual(len(list((self.d / "res").glob("*.json"))), 2)


class Arms(unittest.TestCase):
    """T-0686: ab.py's report on finished runs (ab.run_plan replaced: no solver is run)."""

    @staticmethod
    def rec(name, time=1.0, cls="ok", **kw):
        return {"instance": name, "file": name, "class": cls, "status": "optimal", "time": time, "objective": 1.0,
                "returncode": 0, "message": "", **kw}

    def ab(self, a, b, *opts):
        """(exit code, output, --out file) of a comparison of one seed with the arms' records a and b."""
        with tempfile.TemporaryDirectory() as td:
            f, out = Path(td) / "out.json", io.StringIO()
            with mock.patch.object(ab, "run_plan", lambda plan, args: [{"results": {"A": a, "B": b}[side[0]]}
                                                                       for _, side in plan]), \
                    mock.patch.object(sys, "argv", ["ab.py", "--a", "a", "--b", "b", "--seeds", "1", "--out", str(f),
                                                    "-t", "100", *opts]), \
                    contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as e:
                ab.main()
            return e.exception.code, out.getvalue(), json.loads(f.read_text())

    def good(self):
        return [self.rec(n, t) for n, t in (("p", 3.0), ("q", 7.0))]

    def test_no_fault(self):
        rc, out, d = self.ab(self.good() + [self.rec("w")], self.good() + [self.rec("w")])
        self.assertEqual((rc, d["ratio"]), (0, 1.0))
        self.assertNotIn("!!!", out)

    def test_wrong_in_a_only(self):
        """A is fast and wrong, or slow and wrong: either way no pass, and no credit in the ratio."""
        for side, other in ("AB", "BA"):
            for opts in ((), ("--det",), ("--bounds",)):
                with self.subTest(side, opts=opts):
                    arms = {side: self.good() + [self.rec("w", 1.0, "WRONG", message="claimed optimal 5")],
                            other: self.good() + [self.rec("w", 40.0)]}
                    rc, out, d = self.ab(arms["A"], arms["B"], *opts)
                    self.assertEqual(rc, 1)
                    self.assertIn(f"!!! WRONG {side} w seed 1: claimed optimal 5", out)
                    self.assertIn(f"NOT A PASS: 1 wrong in {side}", out)
                    self.assertEqual(len(d["wrong"][side]), 1)
                    self.assertEqual(d["ratio"], 1.0)
                    self.assertIn("1 pair without a verdict on speed", out)

    def test_invalid_pair(self):
        """A run without a judged answer (the verifier failed, no .sol, killed past its limit, a lost queue unit), or an
        instance that one arm did not run: the pair is invalid."""
        bad = [self.rec("w", 1.0, "error", status=None, message=m) for m in (
            "verifier: killed above 100 MB", "no .sol file written (exit code 0)", "killed after 70.0s (time limit not "
            "respected)", "queue unit failed (exit 1)")]
        for side, other in ("AB", "BA"):
            for r in bad + [None]:
                with self.subTest(side, message=r and r["message"]):
                    arms = {side: self.good() + ([r] if r else []), other: self.good() + [self.rec("w", 40.0)]}
                    rc, out, d = self.ab(arms["A"], arms["B"])
                    self.assertEqual(rc, 1)
                    self.assertIn(f"!!! INVALID {side} w seed 1: {r['message'] if r else 'no record'}", out)
                    self.assertIn("NOT A PASS: 1 INVALID", out)
                    self.assertEqual(len(d["invalid"][side]), 1)
                    self.assertEqual(d["ratio"], 1.0)

    def test_gap_open_is_counted(self):
        """Per arm on the summary lines, also when there are none, and by name in the --out file; no failure."""
        rc, out, d = self.ab(self.good() + [self.rec("w", gap_open=6e-5), self.rec("x", gap_open=2e-6)],
                             self.good() + [self.rec("w"), self.rec("x")])
        self.assertEqual(rc, 0)
        for side, n in (("A", 2), ("B", 0)):
            self.assertIn(f"  {side}: solved 4/4  wrong 0, in band 0  CRASH 0  INVALID 0  gap open {n}  "
                          "numeric point off 0  shifted geomean", out)
        self.assertEqual(d["gap_open"], {"A": [["w", 1, 6e-5], ["x", 1, 2e-6]], "B": []})

    def test_numeric_point_off_is_counted(self):
        """T-0710: the same; unsolved, so at the time limit, and neither wrong nor invalid."""
        off = self.rec("w", cls="unsolved", status="numeric", objective=None, ref_objective=1.0,
                       numeric_point_off={"miss": 2e-6, "where": "row r", "objective": 1.0})
        for opts in ((), ("--det",), ("--bounds",)):
            with self.subTest(opts=opts):
                rc, out, d = self.ab(self.good() + [self.rec("w")], self.good() + [off], *opts)
                self.assertEqual(rc, 0)
                self.assertIn("  A: solved 3/3  wrong 0, in band 0  CRASH 0  INVALID 0  gap open 0  "
                              "numeric point off 0  shifted geomean", out)
                self.assertIn("  B: solved 2/3  wrong 0, in band 0  CRASH 0  INVALID 0  gap open 0  "
                              "numeric point off 1  shifted geomean", out)
                self.assertEqual(d["numeric_point_off"], {"A": [], "B": [["w", 1, 2e-6]]})
                self.assertEqual(d["void"], [])
                self.assertAlmostEqual(d["per_instance"]["w"][1], 100.0)

    def test_pool(self):
        """--pool keeps both: the finished comparisons' wrong answers in A and their invalid runs."""
        with tempfile.TemporaryDirectory() as td:
            d = {"seeds": [0], "per_instance": {"a": [1.0, 1.0], "b": [2.0, 2.0]}, "solved": {"A": 2, "B": 2},
                 "wrong": {"A": [], "B": []}, "ratio": 1.0, "ci90": [1.0, 1.0]}
            for key, line in (("wrong", "NOT A PASS: 1 wrong in A"), ("invalid", "NOT A PASS: 1 INVALID (A 1, B 0)")):
                f, out = Path(td) / f"{key}.json", io.StringIO()
                f.write_text(json.dumps({**d, key: {"A": [["a", 0, "why"]], "B": []}}))
                with contextlib.redirect_stdout(out):
                    rc = ab.pool_jobs([str(f)])
                self.assertEqual(rc, 1, out.getvalue())
                self.assertIn(line, out.getvalue())


class Band(unittest.TestCase):
    """band_check is absolute, as the verifier is since T-0686 (before, it was relative to a row's side)."""

    def model(self, side):
        m = mps.Model(col_names=["x"], obj=[-1.0], lb=[0.0], ub=[float("inf")], is_int=[False], semi=[False],
                      row_names=["r"], row_lo=[float("-inf")], row_hi=[side], row_cols=[[0]], row_vals=[[1.0]])
        return m

    def test_relative_miss_is_beyond(self):
        m, x = self.model(1000.0), {"x": 1000.0005}
        self.assertFalse(mps.verify(m, x).feasible)
        self.assertTrue(mps.verify(m, x).feasible_rel)
        self.assertFalse(verdict.band_check(m, x)["ok"])
        self.assertTrue(verdict.band_check(m, {"x": 1000.0000009})["ok"])

    def test_rounding_at_the_rows_size(self):
        m = self.model(1e12)  # an ulp of 1e12 is 1.2e-4
        self.assertTrue(verdict.band_check(m, {"x": 1e12 + 1e-4})["ok"])
        self.assertFalse(verdict.band_check(m, {"x": 1e12 + 1.0})["ok"])

    def row(self, cols, vals, x, side=0.0):
        return verdict._miss(cols, vals, {}, float("-inf"), side, x)

    def test_edge(self):
        m = self.model(0.0)
        self.assertTrue(verdict.band_check(m, {"x": 1.0e-6})["ok"])
        self.assertFalse(verdict.band_check(m, {"x": 1.1e-6})["ok"])

    def test_edge_hidden_by_rounded_products(self):
        # n pairs (1 + 2^-26) (2^27 + 1) - (2^27 + 3): 2^-26 exactly, 0 in doubles (a tie, rounded to even). The row's
        # 4 ulp allowance is 2^-23 = 1.19e-7.
        a, x, b = 1 + 2.0**-26, 2.0**27 + 1, 2.0**27 + 3
        self.assertEqual(a * x - b, 0.0)
        for n, inside in ((67, True), (80, False)):  # 9.98e-7 and 1.19e-6
            miss = self.row([0, 1] * n, [a, -b] * n, [x, 1.0])
            self.assertEqual(miss, n * 2.0**-26 - 2.0**-23)
            self.assertEqual(miss <= verdict.BAND, inside)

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


def finished(seeds, models=("a",), settings=None, setup=None, **kw):
    """A finished comparison's --out file with everything on record that --pool compares."""
    return {"a": "build/popso", "b": "build/popso", "a_args": "", "b_args": "", "seeds": list(seeds),
            "setup": {"a_env": "", "b_env": "X=1 Y=2", "set": ["s"], "a_commit": "a" * 12, "b_commit": "b" * 12,
                      "settings": {"time_limit": [120.0], "work_limit": [None], "threads": [4], "mem_limit_mb": [8192],
                                   "gap": [1e-6], "judge": ["T-1"], "machine": ["Linux x86_64, 24 CPUs"],
                                   "processor": ["cpu S"], **(settings or {})}, **(setup or {})},
            "per_instance": {n: [2.0, 1.0] for n in models}, "solved": {"A": len(models) * len(seeds), "B": 0},
            "wrong": {"A": [], "B": []}, "ratio": 1.0, "ci90": [1.0, 1.0], **kw}


class Pool(unittest.TestCase):
    """--pool takes only one comparison on other seeds (T-0815)."""

    def pool(self, *jobs):
        """(exit code, output, the refusal) of --pool on files with these contents, named scr, scr2, scr3."""
        with tempfile.TemporaryDirectory() as td:
            files = [Path(td) / f"{n}.json" for n in ("scr", "scr2", "scr3")[:len(jobs)]]
            for f, d in zip(files, jobs):
                f.write_text(json.dumps(d))
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = ab.pool_jobs(list(map(str, files)))
            return rc, out.getvalue(), err.getvalue()

    def refused(self, first, second, *lines):
        rc, out, err = self.pool(first, second)
        self.assertEqual((rc, out), (2, ""))
        self.assertEqual(err.splitlines(), ["[ab] --pool: refused, not one comparison on other seeds:"]
                         + ["  " + ln for ln in lines])

    def test_valid_repeat(self):
        same = {"b_env": "Y=2  X=1"}  # the words in another order
        rc, out, err = self.pool(finished([1, 2, 3], "ab"), finished([4, 5, 6], "ba", setup=same), finished([7], "ab"))
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("pooled: instances 2 x seeds 7", out)
        self.assertIn("  A: solved 14/14  ", out)

    def test_reused_seeds(self):
        self.refused(finished([1, 2, 3]), finished([3, 4, 2]),
                     "seeds: 2,3 in scr and in scr2: a seed run again is no new evidence")

    def test_missing_metadata(self):
        gone = finished([4])
        del gone["setup"]
        self.refused(finished([1]), gone, "scr2: not on record: arm A's revision, arm A's environment, arm B's revision, "
                     "arm B's environment, time_limit, threads, mem_limit_mb, gap, judge, machine")
        self.refused(finished([1]), finished([4], settings={"judge": [None]}), "scr2: not on record: judge")
        # a run among them without it
        self.refused(finished([1], settings={"judge": [None, "T-1"]}), finished([4]), "scr: not on record: judge")
        # a name may have moved from one job to the next
        self.refused(finished([1], setup={"b_commit": "HEAD"}), finished([4], setup={"b_commit": "HEAD"}),
                     "scr: not on record: arm B's revision", "scr2: not on record: arm B's revision")

    def test_mismatched(self):
        """The audit's pair: a release comparison on 240 models with a switch's screen on 102 of them."""
        rel = finished([1, 2, 3], [f"m{i:03d}" for i in range(240)], setup={"b_env": ""})
        scr = finished([4, 5, 6], [f"m{i:03d}" for i in range(102)], setup={"a_commit": "c" * 12, "b_commit": "c" * 12},
                       settings={"judge": [None]})
        self.refused(rel, scr, "scr2: not on record: judge",
                     "arm A's revision: aaaaaaaaaaaa build/popso in scr, cccccccccccc build/popso in scr2",
                     "arm B's revision: bbbbbbbbbbbb build/popso in scr, cccccccccccc build/popso in scr2",
                     "arm B's environment: none in scr, X=1 Y=2 in scr2",
                     "models: 240 in scr, 102 in scr2: 138 only in scr (m102, m103, m104, ...)")

    def test_each_setting(self):
        one = finished([1])
        for what, d in (("arm A's arguments: none in scr, --x in scr2", finished([4], a_args="--x")),
                        ("arm B's revision: bbbbbbbbbbbb build/popso in scr, bbbbbbbbbbbb build-t/popso in scr2",
                         finished([4], b="build-t/popso")),
                        ("mode: timed in scr, --det in scr2", finished([4], det={"classes": {}})),
                        ("warm starts: none in scr, dir None in scr2", finished([4], setup={"starts": ["dir", None]})),
                        ("time_limit: 120 in scr, 60 in scr2", finished([4], settings={"time_limit": [60.0]})),
                        ("work_limit: none in scr, 1234567 in scr2", finished([4], settings={"work_limit": [1234567.0]})),
                        ("threads: 4 in scr, 1 in scr2", finished([4], settings={"threads": [1]})),
                        ("mem_limit_mb: 8192 in scr, 3000 in scr2", finished([4], settings={"mem_limit_mb": [3000]})),
                        ("gap: 1e-06 in scr, 0.0001 in scr2", finished([4], settings={"gap": [1e-4]})),
                        ("judge: T-1 in scr, T-2 in scr2", finished([4], settings={"judge": ["T-2"]})),
                        ("models: 1 in scr, 1 in scr2: 1 only in scr (a); 1 only in scr2 (b)", finished([4], "b"))):
            with self.subTest(what):
                self.refused(one, d, what)
        self.refused(one, finished([4], settings={"judge": ["T-1", "T-2"]}),
                     "scr2: its own runs differ: judge T-1 and T-2 (mixed)", "judge: T-1 in scr, T-1 and T-2 (mixed) in scr2")
        self.refused(finished([1], settings={"work_limit": [1234567.0]}), finished([4], settings={"work_limit": [1234568.0]}),
                     "work_limit: 1234567 in scr, 1234568 in scr2")  # every digit counts
        self.refused(finished([1], det={"more_seeds": [2, 3]}), finished([4], det={"more_seeds": []}),
                     "scr: seeds 2,3 ran on some of its models only (--more-seeds)")

    def test_machines(self):
        """Times pool on one kind of machine only, counts from any (T-0827)."""
        def on(machine, cpu, seed, **kw):
            return finished([seed], settings={"machine": [machine], "processor": [cpu]}, **kw)
        server, mac = "Linux x86_64, 24 CPUs", "macOS arm64, 12 CPUs"
        self.refused(on(server, "cpu S", 1), on(mac, "cpu M", 4), f"machine: {server} in scr, {mac} in scr2",
                     "processor: cpu S in scr, cpu M in scr2")
        self.refused(on(mac, "cpu N", 1), on(mac, "cpu M", 4), "processor: cpu N in scr, cpu M in scr2")  # node, Mac
        self.refused(on(server, "cpu S", 1), on(None, None, 4), "scr2: not on record: machine")
        self.refused(on(server, "cpu S", 1), finished([4], settings={"machine": [mac, server]}),
                     f"scr2: its own runs differ: machine {mac} and {server} (mixed)",
                     f"machine: {server} in scr, {mac} and {server} (mixed) in scr2")
        self.assertEqual(self.pool(on(mac, "cpu N", 1), on(mac, "cpu N", 4))[0], 0)  # two nodes
        self.assertEqual(self.pool(on(server, None, 1), on(server, "cpu S", 4))[0], 0)  # runs from before "cpu"
        det = {"det": {"classes": {}}}
        self.assertEqual(self.pool(on(server, "cpu S", 1, **det), on(mac, "cpu M", 4, **det), on(None, None, 5, **det))[0], 0)

    def test_machine_kind(self):
        linux = {"platform": "Linux-7.0.0-42-generic-x86_64-with-glibc2.43", "machine": "x86_64", "cpu_count": 24}
        mac = {"platform": "macOS-27.2.1-arm64-arm-64bit", "machine": "arm64", "cpu_count": 12}
        self.assertEqual([ab.machine_kind(m) for m in (linux, {**linux, "platform": "Linux-8.1-x86_64"}, mac,
                                                       {**mac, "cpu": "cpu M"}, {"cpu": "cpu M"}, {})],
                         ["Linux x86_64, 24 CPUs"] * 2 + [None, "macOS arm64, 12 CPUs", None, None])
        self.assertIsInstance(run.cpu_model(), (str, type(None)))

    def test_settings_from_the_units(self):
        """A queue job's file from before the settings were in it: they are read from its saved units."""
        meta = {"time_limit": 120.0, "work_limit": None, "threads": 4, "mem_limit_mb": 8192, "gap": 1e-6, "judge": "T-1",
                "platform": "Linux-7.0", "machine": "x86_64", "cpu_count": 24}
        for judges, want in ((("T-1", "T-1"), ""), (("T-1", None), "j2: not on record: judge")):
            with self.subTest(judges), tempfile.TemporaryDirectory() as td:
                files = []
                for job, seed in (("j1", 1), ("j2", 4)):
                    d = finished([seed])
                    if job == "j2" and not want:  # written between T-0815 and T-0827: all but the machine
                        del d["setup"]["settings"]["machine"], d["setup"]["settings"]["processor"]
                    else:
                        del d["setup"]["settings"]
                    files.append(Path(td) / "clients" / job / f"{job}.json")
                    files[-1].parent.mkdir(parents=True)
                    files[-1].write_text(json.dumps(d))
                    for arm, judge in zip("AB", judges if job == "j2" else ("T-1", "T-1")):
                        u = Path(td) / "jobs" / job / "u0" / "out" / arm
                        u.mkdir(parents=True)
                        (u / "x.json").write_text(json.dumps({"meta": {**meta, "judge": judge}, "results": [{}]}))
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = ab.pool_jobs(list(map(str, files)))
                self.assertEqual(rc, 2 if want else 0, err.getvalue())
                self.assertIn(want, err.getvalue())

    def test_binary_id(self):
        """The program run.py would run: a path with backslashes, and Windows' .exe and Release directory."""
        with tempfile.TemporaryDirectory() as td:
            one = Path(td) / "Users\\runner" / "popso"  # on Windows two directories
            one.parent.mkdir(parents=True)
            one.write_text("x")
            for exe in ("build/popso.exe", "build-t/Release/popso.exe"):
                (Path(td) / exe).parent.mkdir(parents=True)
                (Path(td) / exe).write_text("x")
            want = ab.binary_id(str(one))
            self.assertRegex(want, "^[0-9a-f]{16}$")
            here = os.getcwd()
            os.chdir(td)
            try:
                self.assertEqual([ab.binary_id(f) for f in ("build/popso", "build-t/popso --x 1", "popso", "")],
                                 [want, want + " --x 1", None, None])
            finally:
                os.chdir(here)  # Windows does not delete the current directory

    def test_out_file_is_complete(self):
        """What a comparison writes pools with its repeat, and not with one of another program."""
        meta = {"time_limit": 100.0, "work_limit": None, "threads": 4, "mem_limit_mb": 1500, "gap": 1e-6, "judge": "T-1",
                "platform": "macOS-27.2", "machine": "arm64", "cpu_count": 12, "cpu": "cpu M"}
        rec = {"instance": "p", "file": "p", "class": "ok", "status": "optimal", "time": 1.0, "objective": 1.0,
               "returncode": 0, "message": ""}
        with tempfile.TemporaryDirectory() as td:
            files = []
            for seed, b in ((1, "new"), (2, "new"), (3, "newer")):
                for arm, text in (("a", "old"), ("b", b)):
                    (Path(td) / arm).write_text(text)
                files.append(str(Path(td) / f"s{seed}.json"))
                with mock.patch.object(ab, "run_plan", lambda plan, args: [{"meta": meta, "results": [rec]} for _ in plan]), \
                        mock.patch.object(sys, "argv", ["ab.py", "--a", f"{td}/a", "--b", f"{td}/b", "--seeds", str(seed),
                                                        "--out", files[-1]]), \
                        contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                    ab.main()
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(ab.pool_jobs(files[:2]), 0, err.getvalue())
                self.assertEqual(ab.pool_jobs(files), 2)
            self.assertRegex(err.getvalue(), r"\n  arm B's revision: [0-9a-f]{16} in s1, [0-9a-f]{16} in s3\n$")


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

    def test_pool_gap_open(self):
        """Counted over the jobs; a file from before T-0686 has none."""
        with tempfile.TemporaryDirectory() as td:
            old = finished([0])
            files = []
            for i, gaps in enumerate((None, {"A": [], "B": [["a", 1, 2e-6]]}, {"A": [], "B": [["a", 2, 6e-5]]})):
                f = Path(td) / f"j{i}.json"
                f.write_text(json.dumps({**old, "seeds": [i], **({"gap_open": gaps} if gaps else {})}))
                files.append(str(f))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = ab.pool_jobs(files)
        self.assertEqual(rc, 0)
        lines = out.getvalue().splitlines()
        self.assertEqual([ln.endswith("  gap open A 0  B 1") for ln in lines[:3]], [False, True, True])
        self.assertIn("CRASH 0  INVALID 0  gap open 0  numeric point off 0  shifted geomean", out.getvalue())
        self.assertIn("CRASH 0  INVALID 0  gap open 2  numeric point off 0  shifted geomean", out.getvalue())

    def test_pool_numeric_point_off(self):
        """Counted over the jobs, no failure; a file from before T-0710 has none."""
        with tempfile.TemporaryDirectory() as td:
            old = finished([0])
            files = []
            for i, offs in enumerate((None, {"A": [], "B": [["a", 1, 2e-6]]}, {"A": [], "B": [["a", 2, 3.0]]})):
                f = Path(td) / f"j{i}.json"
                f.write_text(json.dumps({**old, "seeds": [i], **({"numeric_point_off": offs} if offs else {})}))
                files.append(str(f))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = ab.pool_jobs(files)
        self.assertEqual(rc, 0)
        lines = out.getvalue().splitlines()
        self.assertEqual([ln.endswith("  numeric point off A 0  B 1") for ln in lines[:3]], [False, True, True])
        for n in (0, 2):
            self.assertIn(f"INVALID 0  gap open 0  numeric point off {n}  shifted geomean", out.getvalue())


class ResolveAgreement(unittest.TestCase):
    """compare() of benchmarks/tools/lp_resolve.py (T-1347): after every change all runs of all solvers say optimal,
    with one objective."""
    LABELS = ["first", "capacities", "demand"]
    PLACES = [(s, r, k) for s in ("python", "c", "loaded", "highs") for r in range(2) for k in range(3)]

    def compared(self, *changed):
        """compare() of two runs of each solver, in which `changed` ((solver, run, solve), field, value) differ."""
        results = {s: [{"size": [3, 4, 5], "version": "1.15.1" if s == "highs" else "0.27.0",
                        "solves": [{"label": x, "status": "Optimal" if s == "highs" else "OPTIMAL", "objective": z}
                                   for x, z in zip(self.LABELS, (100.0, -250.0, 0.0))]} for _ in range(2)]
                   for s in lp_resolve.SOLVERS}
        for (s, r, k), field, value in changed:
            results[s][r]["solves"][k][field] = value
        return lp_resolve.compare(results, self.LABELS)

    def test_agree(self):
        self.assertEqual(self.compared(), ([], 0.0))
        faults, largest = self.compared((("c", 1, 1), "objective", -250.0 * (1 + 5e-8)))
        self.assertEqual(faults, [])
        self.assertAlmostEqual(largest, 5e-8, delta=1e-12)

    def test_no_objective(self):
        """Wherever it stands: max() and min() skip a NaN that is not the first value."""
        for bad in (math.nan, math.inf, -math.inf):
            for place in self.PLACES:
                with self.subTest(bad=bad, place=place):
                    faults, _ = self.compared((place, "objective", bad))
                    self.assertEqual(len(faults), 1)
                    self.assertIn(f"no finite objective: {lp_resolve.SOLVERS[place[0]]} {bad}", faults[0])
            for solvers in (("python",), ("c",), ("loaded",), ("highs",), tuple(lp_resolve.SOLVERS)):
                with self.subTest(bad=bad, solvers=solvers):
                    faults, _ = self.compared(*((p, "objective", bad) for p in self.PLACES if p[0] in solvers))
                    self.assertEqual(len(faults), 3)

    def test_other_answer(self):
        for place in self.PLACES:
            for field, value, says in (("objective", 100.0 * (1 + 2e-7) if place[2] == 0 else 7.0, "objectives differ"),
                                       ("status", "TIME_LIMIT", "says TIME_LIMIT")):
                with self.subTest(place=place, field=field):
                    faults, _ = self.compared((place, field, value))
                    self.assertEqual(len(faults), 1)
                    self.assertIn(says, faults[0])

    def test_other_solves(self):
        faults, largest = self.compared((("highs", 1, 2), "label", "capacities"))
        self.assertEqual(faults, ["HiGHS has not solved what the others have"])
        self.assertTrue(math.isnan(largest))


def main():
    global SOURCE, run, mps, verdict, ab, lp_resolve
    SOURCE = os.path.abspath(sys.argv.pop(1))
    sys.path.insert(0, os.path.join(SOURCE, "benchmarks"))
    import ab as ab_
    import run as run_
    from lib import mps as mps_, verdict as verdict_
    sys.path.append(os.path.join(SOURCE, "benchmarks", "tools"))
    import lp_resolve as lp_resolve_
    run, mps, verdict, ab, lp_resolve = run_, mps_, verdict_, ab_, lp_resolve_
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # gate_order.py; PYTHONSAFEPATH=1 leaves it out (T-0913)
    import gate_order
    unittest.main(**gate_order.options())


if __name__ == "__main__":
    main()
