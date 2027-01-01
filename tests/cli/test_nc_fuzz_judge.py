"""Tests of the judge of the random quadratic testers nc_fuzz.py and qc_fuzz.py (benchmarks/tools/quad_judge.py, ctest
"nc_fuzz_judge"; T-0882, T-1334). An answer is held against a known optimum or against points checked in exact
fractions; one whose own point holds every row and bound within 1e-6 and is better than the optimum by what such a miss
is worth is counted 'band', not wrong. The band's positive case is seed 83834 #26 of nc_fuzz.py's kind random
(tests/data/regression/t0882_nc26.lp); the negative ones are planted answers beside it. The model reader of the judge is
compared with popso's on every kind of model. The parts that need SCIP run only where pyscipopt can be imported, and are
skipped otherwise.

usage: python3 test_nc_fuzz_judge.py <popso executable> <source dir>
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from fractions import Fraction

POPSO = SOURCE = None
nc = qc = qj = None  # nc_fuzz.py, qc_fuzz.py and quad_judge.py in benchmarks/tools, imported in main()

# popso's answer on t0882_nc26.lp (v0.17.x, --gap 1e-6): 2.999577136 against SCIP's 2.999977489349299. The row
# q1: -3 x0 + 3 x0^2 - 2 x3^2 >= 6 is missed by 2 x3^2 = 3.58e-7 at x0 = 2.
POINT = {"x0": 2.0, "x1": -2.0, "x2": 0.5004228639671146, "x3": -0.0004228639671144849, "x4": -1.0}
VALUE = 2.9995771360328849
OPTIMUM = 2.999977489349299

try:
    import pyscipopt  # noqa: F401
    HAVE_SCIP = True
except ImportError:
    HAVE_SCIP = False


class Judge(unittest.TestCase):
    """popso's planted answers on t0882_nc26.lp, judged without a solver: SCIP's answers are planted too."""

    def setUp(self):
        with open(os.path.join(SOURCE, "tests", "data", "regression", "t0882_nc26.lp")) as f:
            self.model = qj.read_lp(f.read())
        self.scip = qj.Answer("optimal", OPTIMUM, OPTIMUM)

    def point(self, who="popso", **changes):
        return qj.make_point(who, self.model, {**POINT, **changes})

    def verdict(self, status, point=None, value=None, bound=None, truth=None, scip=None, points=(), again=None):
        """The judge's verdict on an answer; again: SCIP's planted answers by the solve's options (a function)."""
        if value is None and point is not None:
            value = point.objective
        answer = qj.Answer(status, value, bound, point)
        case = qj.Case(1, truth, scip or self.scip, [p for p in (point, *points) if p],
                       again or (lambda **how: qj.Answer("timelimit")))
        return qj.judge(case, answer)

    def test_nc26_point_misses_its_square_row_by_3_6e_7(self):
        x = [POINT[name] for name in self.model.col_names]
        miss, where = nc.point_miss(self.model, x)
        self.assertEqual(where, "row q1")
        self.assertAlmostEqual(miss, 2 * POINT["x3"] ** 2, delta=1e-15)
        self.assertAlmostEqual(float(nc.point_objective(self.model, x)), VALUE, delta=1e-12)

    def test_nc26_is_in_band(self):
        verdict, why = self.verdict("OPTIMAL", self.point(), VALUE)
        self.assertEqual(verdict, "band", why)
        self.assertIn("misses row q1 by 3.58e-07", why)
        verdict, why = self.verdict("OPTIMAL", self.point(), VALUE, truth=("optimum", Fraction(OPTIMUM)))
        self.assertEqual(verdict, "band", why)

    def test_point_just_outside_the_band_is_wrong(self):
        # 2 x3^2 = 1.0e-6 + 2.5e-9: the row q1 missed by more than the band; x2 moves with x3 as in popso's point.
        # (The row's largest term is 12: a rule relative to it would let the point pass.)
        verdict, why = self.verdict("OPTIMAL", self.point(x3=-0.000708, x2=0.500708))
        self.assertEqual(verdict, "WRONG")
        self.assertIn("its point misses row q1", why)

    def test_bound_and_integer_misses_count(self):
        verdict, why = self.verdict("OPTIMAL", self.point(x1=-2.0 - 2e-6))
        self.assertEqual(verdict, "WRONG", why)
        whole = qj.read_lp("Minimize\n obj: + 1 x\nSubject To\n c0: + 1 x >= 1\nBounds\n x >= 0\nGeneral\n x\nEnd\n")
        self.assertEqual(qj.make_point("popso", whole, {"x": 1 - 1e-9}).miss, 0.0)  # taken as the integer it stands for
        self.assertFalse(qj.make_point("popso", whole, {"x": 1.5}).holds)
        self.assertFalse(qj.make_point("popso", whole, {}).holds)

    def test_misprinted_objective_is_wrong(self):
        verdict, why = self.verdict("OPTIMAL", self.point(), VALUE - 1e-6)
        self.assertEqual(verdict, "WRONG")
        self.assertIn("not its point's", why)

    def test_worse_than_the_known_optimum_is_wrong(self):
        verdict, why = self.verdict("OPTIMAL", self.point(), truth=("optimum", Fraction(VALUE) - Fraction(1, 1000)))
        self.assertEqual(verdict, "WRONG")
        self.assertIn("worse than the optimum", why)

    def test_worse_than_a_point_is_wrong_whoever_has_it(self):
        better = self.point("SCIP", x2=0.5, x3=0.0)
        self.assertEqual((better.miss, better.objective), (0.0, 3.0))
        # An "optimal" of SCIP with a worse value does not protect the answer from the better point.
        verdict, why = self.verdict("OPTIMAL", qj.Point("popso", 3.25, 0.0, "", 0.0, 3.0),
                                    scip=qj.Answer("optimal", 3.25, 3.25), points=[better])
        self.assertEqual(verdict, "WRONG")
        self.assertIn("worse than a point of SCIP", why)

    def test_a_point_better_by_its_miss_only_does_not_refute(self):
        exact = self.point(x2=0.5, x3=0.0)
        loose = self.point("SCIP")
        answers = {1e-9: qj.Answer("optimal", exact.objective, exact.objective, exact)}
        self.assertGreater(exact.objective, loose.objective + 3.5e-4)
        verdict, why = self.verdict("OPTIMAL", exact, scip=qj.Answer("optimal", VALUE, VALUE, loose), points=[loose],
                                    again=lambda feastol=None, box=None: answers[feastol])
        self.assertEqual(verdict, "band", why)
        # Where SCIP does not solve the model at the sharper tolerance, nothing is decided.
        verdict, why = self.verdict("OPTIMAL", exact, scip=qj.Answer("optimal", VALUE, VALUE, loose), points=[loose])
        self.assertEqual(verdict, "open", why)

    def test_scip_better_without_a_point_is_not_believed(self):
        exact = self.point(x2=0.5, x3=0.0)
        verdict, why = self.verdict("OPTIMAL", exact, scip=qj.Answer("infeasible"))
        self.assertEqual(verdict, "right", why)
        self.assertIn("SCIP is wrong (infeasible)", why)

    def test_infeasible_is_refuted_by_a_point(self):
        exact = self.point("SCIP", x2=0.5, x3=0.0)
        self.assertEqual(self.verdict("INFEASIBLE", points=[exact])[0], "WRONG")
        self.assertEqual(self.verdict("INFEASIBLE", truth=("optimum", Fraction(3)))[0], "WRONG")
        self.assertEqual(self.verdict("INFEASIBLE", scip=qj.Answer("infeasible"))[0], "right")
        self.assertEqual(self.verdict("INFEASIBLE", scip=qj.Answer("timelimit"))[0], "open")

    def test_infeasible_is_refuted_by_a_point_in_a_box(self):
        """SCIP says "unbounded" or "infeasible or unbounded" without a point: it looks for one in the box of 1e3."""
        sharp, loose = self.point("SCIP", x2=0.5, x3=0.0), self.point("SCIP")
        self.assertGreater(loose.miss, qj.SHARP)
        for status in ("unbounded", "inforunbd"):
            for boxed, fine, expected in ((sharp, None, "WRONG"), (loose, sharp, "WRONG"), (loose, None, "band"),
                                          (None, None, "open")):
                def again(feastol=None, box=None):
                    self.assertEqual(box, 1e3)
                    return qj.Answer("optimal", point=fine if feastol else boxed)
                verdict, why = self.verdict("INFEASIBLE", scip=qj.Answer(status), again=again)
                self.assertEqual(verdict, expected, f"{status}: {why}")

    def test_unbounded_needs_a_model_that_falls_with_the_box(self):
        self.assertEqual(self.verdict("UNBOUNDED", truth=("bounded", None))[0], "WRONG")
        self.assertEqual(self.verdict("UNBOUNDED", truth=("unbounded", None))[0], "right")
        self.assertEqual(self.verdict("UNBOUNDED", scip=qj.Answer("infeasible"))[0], "open")

        def boxed(values):
            return lambda feastol=None, box=None: qj.Answer(
                "optimal", values[box], values[box], qj.Point("SCIP", values[box], 0.0, "", 0.0, 1.0))
        self.assertEqual(self.verdict("UNBOUNDED", again=boxed({1e3: -7.0, 1e5: -7.0}))[0], "WRONG")
        self.assertEqual(self.verdict("UNBOUNDED", again=boxed({1e3: -1e3, 1e5: -1e5}))[0], "right")

    def test_bound_beyond_the_optimum_is_wrong(self):
        verdict, why = self.verdict("TIME_LIMIT", bound=3.1, truth=("optimum", Fraction(3)))
        self.assertEqual(verdict, "WRONG")
        self.assertIn("the bound", why)
        self.assertEqual(self.verdict("TIME_LIMIT", bound=2.9, truth=("optimum", Fraction(3)))[0], "limit")


class Models(unittest.TestCase):
    def test_reader_agrees_with_popsos(self):
        """The judge's own reader and popso's (its MPS copy) on models of every kind of both testers."""
        with tempfile.TemporaryDirectory() as tmp:
            for tag, tester in (("nc", nc), ("qc", qc)):
                kinds = tester.kinds(tester.parse(["--seed", "7"]))
                for kind, draw in kinds.items():
                    for k in range(4):
                        with self.subTest(tester=tag, kind=kind, k=k):
                            self.compare(os.path.join(tmp, f"{tag}-{kind}-{k}.lp"), draw(k)[0])

    def compare(self, path, text):
        with open(path, "w") as f:
            f.write(text)
        mine = qj.read_lp(text)
        copy, names = nc.anon_model(POPSO, path)
        back = {new: old for old, new in names.items()}
        cols = [back[name] for name in copy.col_names]
        self.assertEqual(sorted(cols), sorted(mine.col_names))
        self.assertEqual(copy.sense, mine.sense)
        for j, name in enumerate(cols):
            i = mine.col_index[name]
            for field in ("lb", "ub", "is_int", "obj"):
                self.assertEqual(getattr(copy, field)[j], getattr(mine, field)[i], f"{field} of {name}")

        def named(quad, columns):
            return {tuple(sorted((columns[a], columns[b]))): v for (a, b), v in quad.items() if v}
        self.assertEqual(named(copy.quad, cols), named(mine.quad, mine.col_names))

        def row(model, i, columns):
            linear = {columns[j]: v for j, v in zip(model.row_cols[i], model.row_vals[i]) if v}
            return model.row_lo[i], model.row_hi[i], linear, named(model.qrows.get(i, {}), columns)
        self.assertEqual(len(copy.row_names), len(mine.row_names))
        for i, anon in enumerate(copy.row_names):
            self.assertEqual(row(copy, i, cols), row(mine, mine.row_index[back[anon]], mine.col_names), back[anon])

    def test_a_seed_gives_its_models_again(self):
        for tester in (nc, qc):
            one, two = (tester.kinds(tester.parse(["--seed", "11"])) for _ in range(2))
            for kind in one:
                self.assertEqual([one[kind](k) for k in range(5)], [two[kind](k) for k in range(5)], kind)


@unittest.skipUnless(HAVE_SCIP, "pyscipopt not importable")
class Runs(unittest.TestCase):
    def run_tester(self, tester, *args):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out):
            records = os.path.join(tmp, "records.jsonl")
            rc = tester.main(["--popso", POPSO, "--out", tmp, "--records", records, *args])
            with open(records) as f:
                return rc, out.getvalue(), [json.loads(line) for line in f]

    def test_nc_fuzz_seed_83834_counts_nc26_in_band(self):
        rc, text, records = self.run_tester(nc, "--kind", "random", "--n", "27", "--seed", "83834")
        self.assertEqual(rc, 0, text)
        self.assertIn("all: 27 models, 0 wrong, 1 in band", text)
        self.assertIn("nc26.lp", [line for line in text.splitlines() if line.startswith("  band ")][0])
        self.assertEqual(len(records), 27)

    def test_a_wrong_answer_sets_the_exit_status(self):
        """A "popso" that calls every model infeasible: wrong wherever the family knows an optimum."""
        with tempfile.TemporaryDirectory() as tmp:
            fake = os.path.join(tmp, "liar.py")
            with open(fake, "w") as f:
                f.write(f"#!{sys.executable}\nprint('Status: INFEASIBLE')\n")
            os.chmod(fake, 0o755)
            rc, text, records = self.run_tester(qc, "--kind", "eqprod,switched", "--n", "8", "--popso", fake,
                                                 "--time-limit", "5")
        self.assertEqual(rc, 1, text)
        self.assertIn("WRONG", text)
        self.assertNotIn("FORMULA", text)
        for r in records:
            self.assertEqual(r["arms"][0][4], "right" if r["truth"][0] == "infeasible" else "WRONG", r)


def main():
    global POPSO, SOURCE, nc, qc, qj
    POPSO, SOURCE = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    sys.path.insert(0, os.path.join(SOURCE, "benchmarks", "tools"))
    import nc_fuzz
    import qc_fuzz
    import quad_judge
    nc, qc, qj = nc_fuzz, qc_fuzz, quad_judge
    unittest.main(argv=sys.argv[:1], verbosity=2)


if __name__ == "__main__":
    main()
