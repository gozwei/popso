"""Tests of popso.cvxpy_solver, the adapter for CVXPY (standard library unittest). They need CVXPY.

Run from the repository root after building, with CVXPY 1.10.0:  python tests/cvxpy/cvxpy_adapter.py

Without CVXPY this file fails, it does not skip. ctest and the gate do not run it: the public CI does, in a job that has
CVXPY (linux-cvxpy). Run it by hand after a change to the adapter, the Python package or the dual values.
The tests that need no CVXPY are in python/tests/test_cvxpy_solver.py; CVXPY's own solver tests are in cvxpy_suite.py.
"""

import math
import os
import random
import subprocess
import sys
import unittest
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))

import cvxpy as cp
import numpy as np

from popso.cvxpy_solver import POPSO


class CvxpySolverTest(unittest.TestCase):
    def solve(self, problem, status=cp.OPTIMAL, **options):
        """Solve with popso; the problem's value."""
        value = problem.solve(solver=POPSO(), **dict({"threads": 1}, **options))
        self.assertEqual(problem.status, status)
        return value

    def near(self, a, b, tolerance=1e-5):
        np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=0, atol=tolerance)

    def hard(self):
        """100 + the misses of three equations in 30 binaries, which have a solution without a miss. Finding that takes
        about 100,000 nodes, a first solution one."""
        r = random.Random(1)
        x = cp.Variable(30, boolean=True)
        miss = cp.Variable((3, 2), nonneg=True)
        a = np.array([[r.randrange(100) for _ in range(30)] for _ in range(3)], dtype=float)
        best = np.array([r.randrange(2) for _ in range(30)])
        return cp.Problem(cp.Minimize(100 + cp.sum(miss)), [a @ x - miss[:, 0] + miss[:, 1] == a @ best])


class LinearTest(CvxpySolverTest):
    def test_minimum_with_dual_values(self):
        # min 2x + 3y, x + y == 4, x - y <= 2, y <= 10: x = 3, y = 1. With multipliers u, v, w >= 0 of the constraints as
        # CVXPY writes them (x + y - 4, x - y - 2, y - 10): 2 + u + v = 0, 3 + u - v + w = 0, w = 0.
        x, y = cp.Variable(), cp.Variable()
        c = [x + y == 4, x - y <= 2, y <= 10]
        p = cp.Problem(cp.Minimize(2 * x + 3 * y), c)
        self.assertAlmostEqual(self.solve(p), 9)
        self.near([x.value, y.value], [3, 1])
        self.near([k.dual_value for k in c], [-2.5, 0.5, 0])

    def test_maximum_with_dual_values(self):
        # max 3x + 2y + 7, x + y <= 8, x <= 4, x - y >= -3. An inequality's dual value is not negative, whatever the sense.
        x, y = cp.Variable(), cp.Variable()
        c = [x + y <= 8, x <= 4, x - y >= -3]
        p = cp.Problem(cp.Maximize(3 * x + 2 * y + 7), c)
        self.assertAlmostEqual(self.solve(p), 27)
        self.near([x.value, y.value], [4, 4])
        self.near([k.dual_value for k in c], [2, 1, 0])

    def test_dual_values_keep_the_shape_of_the_constraint(self):
        # min sum(a x), x >= b: the dual value is a, entry by entry.
        a, b = np.arange(1.0, 7.0).reshape(2, 3), np.array([[1.0, -2.0, 3.0], [0.0, 5.0, -6.0]])
        x = cp.Variable((2, 3))
        c = [x >= b]
        self.assertAlmostEqual(self.solve(cp.Problem(cp.Minimize(cp.sum(cp.multiply(a, x))), c)), np.sum(a * b))
        self.near(x.value, b)
        self.near(c[0].dual_value, a)

    def test_bounds_of_the_variables(self):
        x = cp.Variable(3, bounds=[np.array([-5.0, -np.inf, 1.0]), np.array([5.0, 2.0, np.inf])])
        self.assertAlmostEqual(self.solve(cp.Problem(cp.Minimize(x[0] - x[1] + x[2]))), -6)
        self.near(x.value, [-5, 2, 1])

    def test_integer_and_boolean_variables(self):
        # A knapsack, 5a + 4b + 3c <= 7 (b and c), and 2n <= 7 with n <= 2.5.
        x, n = cp.Variable(3, boolean=True), cp.Variable(integer=True)
        c = [np.array([5, 4, 3]) @ x <= 7, 2 * n <= 7, n <= 2.5]
        self.assertAlmostEqual(self.solve(cp.Problem(cp.Maximize(np.array([6, 5, 4]) @ x + n), c)), 11)
        self.near(x.value, [0, 1, 1])
        self.near(n.value, 2)
        self.assertIsNone(c[0].dual_value)

    def test_dual_values_with_the_integers_fixed(self):
        # min 3n + 2y, n + y >= 2.5, y <= 0.75, n integer: n = 2, y = 0.5; with n fixed one unit more costs 2.
        n, y = cp.Variable(integer=True), cp.Variable(nonneg=True)
        c = [n + y >= 2.5, y <= 0.75]
        p = cp.Problem(cp.Minimize(3 * n + 2 * y), c)
        self.assertAlmostEqual(self.solve(p, duals=2), 7)
        self.near([k.dual_value for k in c], [2, 0])

    def test_no_constraints(self):
        x = cp.Variable(2, nonneg=True)
        self.assertAlmostEqual(self.solve(cp.Problem(cp.Minimize(cp.sum(x) + 3))), 3)

    def test_a_second_solve_with_another_parameter(self):
        x, right = cp.Variable(2, nonneg=True), cp.Parameter(value=4.0)
        c = [x[0] + 2 * x[1] >= right]
        p = cp.Problem(cp.Minimize(3 * x[0] + 2 * x[1]), c)
        self.assertAlmostEqual(self.solve(p), 4)
        right.value = 10.0
        self.assertAlmostEqual(self.solve(p, warm_start=True), 10)
        self.near(c[0].dual_value, 1)


class ConeTest(CvxpySolverTest):
    def test_cone_with_dual_values(self):
        # min -x - y, |(x, y)| <= 2: x = y = sqrt(2). The dual value of the cone (t, x) is (sqrt(2), -1, -1): the point's
        # own direction, turned, and its first entry the gain per unit of the radius.
        x = cp.Variable(2)
        c = [cp.SOC(cp.Constant(2.0), x)]
        self.assertAlmostEqual(self.solve(cp.Problem(cp.Minimize(-cp.sum(x)), c)), -2 * math.sqrt(2), 5)
        self.near(x.value, [math.sqrt(2)] * 2)
        self.near(np.ravel(c[0].dual_value[0]), [math.sqrt(2)])
        self.near(np.ravel(c[0].dual_value[1]), [-1, -1])

    def test_norm_and_linear_rows_with_dual_values(self):
        # max x + 2y, |(x, y)| <= 5, x <= 3: x = 3, y = 4. (1, 2) = v (3, 4) / 5 + w (1, 0): v = 2.5, w = -0.5 is no
        # multiplier; with x >= 3 it is: w = 0.5.
        x, y = cp.Variable(), cp.Variable()
        c = [cp.norm(cp.hstack([x, y])) <= 5, x >= 3]
        self.assertAlmostEqual(self.solve(cp.Problem(cp.Maximize(x + 2 * y), c)), 11, 5)
        self.near([x.value, y.value], [3, 4])
        self.near([k.dual_value for k in c], [2.5, 0.5])

    def test_dual_values_at_the_apex(self):
        # min 2t + x + y, |(x, y)| <= t: the optimum is the apex, where the quadratic row has no multiplier; the cone's
        # dual value is the objective's vector (2, 1, 1), the only one there is.
        t, x = cp.Variable(), cp.Variable(2)
        c = [cp.SOC(t, x)]
        self.assertAlmostEqual(self.solve(cp.Problem(cp.Minimize(2 * t + cp.sum(x)), c)), 0, 5)
        self.near(np.ravel(c[0].dual_value[0]), [2])
        self.near(np.ravel(c[0].dual_value[1]), [1, 1])

    def test_several_cones_in_one_constraint(self):
        # The columns of X in balls of radius 1, 2 and 3 around the origin; a cone of two entries is |x| <= t.
        a = np.array([[3.0, 0.0, -1.0], [4.0, 1.0, 0.0]])
        x, z = cp.Variable((2, 3)), cp.Variable(1)
        c = [cp.SOC(np.array([1.0, 2.0, 3.0]), x, axis=0), cp.SOC(cp.Constant(4.0), z)]
        self.assertAlmostEqual(self.solve(cp.Problem(cp.Minimize(cp.sum(cp.multiply(a, x)) + z[0]), c)), -14, 5)
        self.near(x.value, -a / np.linalg.norm(a, axis=0) * [1, 2, 3], 1e-4)
        self.near(np.ravel(c[0].dual_value[0]), [5, 1, 1])
        self.near(c[0].dual_value[1], a)
        self.near(np.ravel(c[1].dual_value[0]), [1])
        self.near(np.ravel(c[1].dual_value[1]), [1])

    def test_quadratic_objective(self):
        # The point of x + y == 1 nearest to (2, 0): (1.5, -0.5). A second solve through quad_form.
        x = cp.Variable(2)
        c = [cp.sum(x) == 1]
        far = np.array([2.0, 0.0])
        self.assertAlmostEqual(self.solve(cp.Problem(cp.Minimize(cp.sum_squares(x - far)), c)), 0.5, 5)
        self.near(x.value, [1.5, -0.5], 1e-4)
        self.near(c[0].dual_value, 1, 1e-4)
        q = np.array([[2.0, 1.0], [1.0, 2.0]])
        self.assertAlmostEqual(self.solve(cp.Problem(cp.Minimize(cp.quad_form(x, q)), c)), 1.5, 5)

    def test_integer_cone(self):
        # The integer point of the ball around (0.4, 0.4) with radius 2.2 that is farthest along (2, 1): (2, 1), the
        # continuous one is at 1.2 + 2.2 sqrt(5) = 6.1.
        x = cp.Variable(2, integer=True)
        c = [cp.norm(x - 0.4) <= 2.2]
        self.assertAlmostEqual(self.solve(cp.Problem(cp.Maximize(2 * x[0] + x[1]), c)), 5, 5)
        self.near(x.value, [2, 1])
        self.assertIsNone(c[0].dual_value)

    def test_random_problems_against_clarabel(self):
        # Objective and dual values (one solution almost surely) of problems with equations, inequalities and three cones.
        for seed in range(20):
            r = np.random.default_rng(seed)
            n = 6
            x = cp.Variable(n)
            inside = r.standard_normal(n)
            a, g = r.standard_normal((2, n)), r.standard_normal((4, n))
            c = [a @ x == a @ inside, g @ x <= g @ inside + r.random(4)]
            for size in (2, 3, 5):
                f, e = r.standard_normal((size, n)), r.standard_normal(n)
                c.append(cp.norm(f @ x) <= e @ x + np.linalg.norm(f @ inside) - e @ inside + r.random())
            c.append(cp.norm(x) <= 10)
            p = cp.Problem(cp.Minimize(r.standard_normal(n) @ x), c)
            with self.subTest(seed=seed):
                expected = p.solve(solver=cp.CLARABEL)
                duals = [np.ravel(k.dual_value) for k in c]
                self.near(self.solve(p), expected, 1e-5 * max(1, abs(expected)))
                for k, d in zip(c, duals):
                    self.near(np.ravel(k.dual_value), d, 1e-3)


class StatusTest(CvxpySolverTest):
    def test_infeasible(self):
        x, k, z = cp.Variable(2), cp.Variable(integer=True), cp.Variable(2)
        for c in ([x >= 1, cp.sum(x) <= 1], [k >= 0.2, k <= 0.8], [cp.norm(z) <= 1, cp.sum(z) >= 2]):
            p = cp.Problem(cp.Minimize(cp.sum(c[0].variables()[0])), c)
            self.assertEqual(self.solve(p, cp.INFEASIBLE), math.inf)
            self.assertIsNone(c[0].variables()[0].value)
            self.assertEqual(self.solve(cp.Problem(cp.Maximize(p.objective.args[0]), c), cp.INFEASIBLE), -math.inf)

    def test_unbounded(self):
        x = cp.Variable(2)
        self.assertEqual(self.solve(cp.Problem(cp.Maximize(cp.sum(x)), [x[0] <= 1]), cp.UNBOUNDED), math.inf)
        self.assertIsNone(x.value)

    def test_every_status(self):
        # What the solver says is turned into CVXPY's word, with or without a point.
        class Fixed(POPSO):
            status, point = None, True

            def solve_via_data(self, *args, **kwargs):
                result = super().solve_via_data(*args, **kwargs)
                result.status = self.status
                if not self.point:
                    result.x = result.objective = result.duals = None
                return result

        x = cp.Variable()
        limits = ["TIME_LIMIT", "NODE_LIMIT", "ITERATION_LIMIT", "MEMORY_LIMIT", "INTERRUPTED"]
        for status, point, expected in (
                [("OPTIMAL", True, cp.OPTIMAL), ("INFEASIBLE", False, cp.INFEASIBLE),
                 ("UNBOUNDED", False, cp.UNBOUNDED), ("UNBOUNDED", True, cp.UNBOUNDED),
                 ("INF_OR_UNBD", False, cp.settings.INFEASIBLE_OR_UNBOUNDED), ("OPTIMAL", False, None)]
                + [(limit, True, cp.USER_LIMIT) for limit in limits] + [(limit, False, None) for limit in limits]
                + [(status, point, None) for status in ("NUMERICAL_ERROR", "NONCONVEX", "UNKNOWN", "a new one")
                   for point in (True, False)]):
            solver = Fixed()
            solver.status, solver.point = status, point
            p = cp.Problem(cp.Minimize(x), [x >= 1])
            with self.subTest(status=status, point=point), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if expected is None:
                    with self.assertRaises(cp.SolverError):
                        p.solve(solver=solver)
                else:
                    p.solve(solver=solver)
                    self.assertEqual(p.status, expected)
                self.assertEqual(p.solver_stats.extra_stats.status, status)

    def test_limit_with_a_solution(self):
        p = self.hard()
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            value = self.solve(p, cp.USER_LIMIT, node_limit=1)
        self.assertTrue(any("inaccurate" in str(w.message) for w in said))
        self.assertGreater(value, 100.5)
        self.assertLess(np.max(p.constraints[0].violation()), 1e-5)
        stats = p.solver_stats
        self.assertEqual((stats.solver_name, stats.extra_stats.status), ("POPSO", "NODE_LIMIT"))
        self.assertAlmostEqual(stats.extra_stats.objective, value)
        self.assertGreaterEqual(stats.extra_stats.bound, 100 - 1e-6)  # with the objective's constant
        self.assertGreater(stats.solve_time, 0)

    def test_limit_without_a_solution(self):
        p = self.hard()
        with self.assertRaises(cp.SolverError):
            p.solve(solver=POPSO(), time_limit=0)
        self.assertEqual(p.solver_stats.extra_stats.status, "TIME_LIMIT")


class OptionsTest(CvxpySolverTest):
    def test_the_gap_counts_the_constant(self):
        # 100 + misses: within 90 % of its bound the first solution will do.
        p = self.hard()
        value = self.solve(p, mip_gap=0.9)
        self.assertGreater(value, 100.5)
        self.assertLess(p.solver_stats.extra_stats.gap, 0.9)

    def test_unknown_option(self):
        x = cp.Variable()
        with self.assertRaisesRegex(TypeError, "unknown parameter 'timelimit'"):
            cp.Problem(cp.Minimize(x), [x >= 1]).solve(solver=POPSO(), timelimit=3)

    def test_options_are_left_alone(self):
        x, options = cp.Variable(), {"time_limit": 10, "verbosity": 0}
        solver = POPSO()
        data, _, _ = cp.Problem(cp.Minimize(x), [x >= 1]).get_problem_data(solver)
        self.assertEqual(solver.solve_via_data(data, False, True, options).status, "OPTIMAL")
        self.assertEqual(options, {"time_limit": 10, "verbosity": 0})

    def test_verbose(self):
        code = ("import cvxpy as cp; from popso.cvxpy_solver import POPSO; x = cp.Variable(); "
                "cp.Problem(cp.Minimize(x), [x >= 1]).solve(solver=POPSO(), verbose=%s)")
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"))
        out = [subprocess.run([sys.executable, "-c", code % verbose], env=env, stdout=subprocess.PIPE, check=True,
                              universal_newlines=True).stdout for verbose in (False, True)]
        self.assertEqual(out[0], "")
        self.assertIn("Presolve: 1 rows", out[1])

    def test_cones_it_does_not_have(self):
        x = cp.Variable()
        with self.assertRaisesRegex(cp.SolverError, "POPSO cannot solve this problem"):
            cp.Problem(cp.Minimize(cp.exp(x)), [x >= 1]).solve(solver=POPSO())


if __name__ == "__main__":
    unittest.main()
