"""Tests of benchmarks/tools/nc_fuzz.py's tolerance band (ctest "nc_fuzz_judge", T-0882): an OPTIMAL answer that
differs from SCIP's optimum is counted 'band', not as a mismatch, when its own point holds every row and bound within
1e-6 (exact products) and its objective lies between the exact optimum and the optimum with rows and bounds relaxed
by 1e-6. The positive case is seed 83834 #26 (tests/data/regression/t0882_nc26.lp); the negative ones are planted
answers just outside the band. The parts that need SCIP (the relaxed model's bound, a whole nc_fuzz run) run only
where pyscipopt can be imported, and are skipped otherwise.

usage: python3 test_nc_fuzz_judge.py <popso executable> <source dir>
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest

POPSO = SOURCE = None
nc = None  # benchmarks/tools/nc_fuzz.py, imported in main()

# popso's answer on t0882_nc26.lp (v0.17.x, --gap 1e-6): 2.999577136 against SCIP's 2.999977489349299. The row
# q1: -3 x0 + 3 x0^2 - 2 x3^2 >= 6 is missed by 2 x3^2 = 3.58e-7 at x0 = 2.
POINT = {"x0": 2.0, "x1": -2.0, "x2": 0.5004228639671146, "x3": -0.0004228639671144849, "x4": -1.0}
VALUE = 2.9995771360328849
OPTIMUM = 2.999977489349299
RELAXED = 2.9977424055436868  # SCIP on the model with rows and bounds relaxed by 1e-6 (feasibility tolerance 1e-9)

try:
    import pyscipopt  # noqa: F401
    HAVE_SCIP = True
except ImportError:
    HAVE_SCIP = False


def write_sol(path, value, point):
    with open(path, "w") as f:
        f.write(f"# Solution for model \n# Status = OPTIMAL\n# Objective value = {value!r}\n")
        for name, v in point.items():
            f.write(f"{name} {v!r}\n")


class NcFuzzBand(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lp = os.path.join(self.tmp.name, "nc26.lp")
        shutil.copy(os.path.join(SOURCE, "tests", "data", "regression", "t0882_nc26.lp"), self.lp)
        self.model, names = nc.anon_model(POPSO, self.lp)
        self.names = names

    def tearDown(self):
        self.tmp.cleanup()

    def x(self, point):
        x = [None] * len(self.model.col_names)
        for name, v in point.items():
            x[self.model.col_index[self.names[name]]] = v
        return x

    def verdict(self, point, value=None, ref=OPTIMUM, bound=RELAXED, status="optimal"):
        x = self.x(point)
        miss, where = nc.point_miss(self.model, x)
        obj = nc.point_objective(self.model, x)
        return nc.band_verdict(1, float(obj) if value is None else value, ref, miss, where, obj, status, bound)

    def test_nc26_point_misses_its_square_row_by_3_6e_7(self):
        miss, where = nc.point_miss(self.model, self.x(POINT))
        self.assertEqual(where, "row " + self.names["q1"])
        self.assertAlmostEqual(miss, 2 * POINT["x3"] ** 2, delta=1e-15)
        self.assertAlmostEqual(float(nc.point_objective(self.model, self.x(POINT))), VALUE, delta=1e-12)

    def test_nc26_is_in_band(self):
        ok, why = self.verdict(POINT, VALUE)
        self.assertTrue(ok, why)

    def test_point_just_outside_the_band_is_a_mismatch(self):
        # 2 x3^2 = 1.0e-6 + 4e-9: the row q1 missed by more than the band; x2 moves with x3 as in popso's point.
        p = dict(POINT, x3=-0.000708, x2=0.500708)
        ok, why = self.verdict(p)
        self.assertFalse(ok)
        self.assertIn("misses row", why)

    def test_objective_beyond_the_relaxed_optimum_is_a_mismatch(self):
        # A point in band whose answer claims 1e-6 below what the relaxed model allows.
        ok, why = self.verdict(POINT, bound=VALUE + 1e-6)
        self.assertFalse(ok)
        self.assertIn("beyond the band", why)

    def test_misprinted_objective_is_a_mismatch(self):
        ok, why = self.verdict(POINT, value=VALUE - 1e-6)
        self.assertFalse(ok)
        self.assertIn("not its point's", why)

    def test_worse_than_the_optimum_is_a_mismatch(self):
        ok, why = self.verdict(POINT, ref=VALUE - 1e-3)
        self.assertFalse(ok)
        self.assertIn("worse than the optimum", why)

    def test_relaxed_model_not_solved_is_not_band(self):
        ok, why = self.verdict(POINT, status="timelimit")
        self.assertFalse(ok)
        self.assertIn("not decided", why)

    def test_bound_miss_counts(self):
        p = dict(POINT, x0=2.0 + 2e-6)
        miss, where = nc.point_miss(self.model, self.x(p))
        self.assertGreater(miss, 1e-6)

    @unittest.skipUnless(HAVE_SCIP, "pyscipopt not importable")
    def test_judge_band_with_scip(self):
        sol = os.path.join(self.tmp.name, "nc26.sol")
        write_sol(sol, VALUE, POINT)
        ok, why = nc.judge_band(POPSO, self.lp, sol, 1, OPTIMUM)
        self.assertTrue(ok, why)
        status, bound = nc.relaxed_bound(self.lp, {"q0", "q1", "l0", "l1"})
        self.assertEqual(status, "optimal")
        self.assertAlmostEqual(bound, RELAXED, delta=1e-6)
        write_sol(sol, VALUE, dict(POINT, x3=-0.000708, x2=0.500708))
        ok, why = nc.judge_band(POPSO, self.lp, sol, 1, OPTIMUM)
        self.assertFalse(ok)

    @unittest.skipUnless(HAVE_SCIP, "pyscipopt not importable")
    def test_nc_fuzz_seed_83834_counts_nc26_in_band(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = nc.main(["--n", "27", "--seed", "83834", "--popso", POPSO, "--out", self.tmp.name])
        text = out.getvalue()
        self.assertEqual(rc, 0, text)
        self.assertIn("0 mismatches, 1 in band", text)
        self.assertIn("nc26.lp", [line for line in text.splitlines() if line.startswith("  band ")][0])


def main():
    global POPSO, SOURCE, nc
    POPSO, SOURCE = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    sys.path.insert(0, os.path.join(SOURCE, "benchmarks", "tools"))
    import nc_fuzz
    nc = nc_fuzz
    unittest.main(argv=sys.argv[:1], verbosity=2)


if __name__ == "__main__":
    main()
