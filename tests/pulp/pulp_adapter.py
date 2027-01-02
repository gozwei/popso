"""Tests of popso.pulp_solver, the adapter for PuLP (standard library unittest). They need PuLP 4.

Run from the repository root after building:  python tests/pulp/pulp_adapter.py

Without PuLP this file fails, it does not skip. ctest and the gate do not run it: the public CI does, in a job that
has PuLP (linux-pulp). Run it by hand after a change to the adapter, the command's options or its solution files.
The tests that need no PuLP are in python/tests/test_pulp_solver.py; PuLP's own solver tests are in pulp_suite.py.
"""

import contextlib
import io
import os
import random
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))

import pulp
from pulp.constants import LpSolveStatus

from popso import pulp_solver

# The command beside the library that POPSO_LIBRARY names (as ctest does), else the adapter's own choice.
COMMAND = os.path.join(os.path.dirname(os.environ.get("POPSO_LIBRARY", "")),
                       "popso.exe" if os.name == "nt" else "popso")
if not os.path.isabs(COMMAND) or not os.path.isfile(COMMAND):
    COMMAND = None


class PulpSolverTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = directory.name

    def solver(self, **options):
        return pulp_solver.POPSO_CMD(**dict(dict(path=COMMAND, msg=False, threads=1), **options))

    def lp(self, sense, capacity=8.0, cat="Continuous"):
        """max 3x + 2y + 7 or min -3x - 2y + 7, x <= 4, x + y <= capacity: x = 4, y = capacity - 4."""
        p = pulp.LpProblem("lp", sense)
        x, y = p.add_variable("x", 0, 4, cat), p.add_variable("y", 0, 10, cat)
        sign = 1 if sense == pulp.LpMaximize else -1
        p += sign * (3 * x + 2 * y) + 7
        p += x + y <= capacity, "capacity"
        p += x - y >= -3, "difference"
        return p

    def hard(self):
        """100 + the misses of three equations in 30 binaries, which have a solution without a miss (returned too).
        Finding that takes about 100,000 nodes, a first solution one."""
        r = random.Random(1)
        p = pulp.LpProblem("hard", pulp.LpMinimize)
        x = [p.add_variable("x%d" % i, cat=pulp.LpBinary) for i in range(30)]
        best = {v.name: r.randrange(2) for v in x}
        one = p.add_variable("one", 1, 1)
        misses = []
        for k in range(3):
            a = [r.randrange(100) for _ in x]
            over, under = p.add_variable("over%d" % k, 0), p.add_variable("under%d" % k, 0)
            misses += [over, under]
            p += (pulp.lpSum(c * v for c, v in zip(a, x)) - over + under
                  == sum(c * best[v.name] for c, v in zip(a, x)), "row%d" % k)
        p += 100 * one + pulp.lpSum(misses)
        return p, best

    def values(self, p):
        return {v.name: v.varValue for v in p.variables()}

    def log(self, p, **options):
        """Solve p; its result and popso's log."""
        path = os.path.join(self.dir, "popso.log")
        stats = p.solve(self.solver(logPath=path, **options))
        with open(path, encoding="utf-8") as f:
            return stats, f.read()

    # The solver in PuLP's list

    def test_registered(self):
        self.assertIsInstance(pulp.getSolver("POPSO_CMD", msg=False), pulp_solver.POPSO_CMD)
        self.assertIn("POPSO_CMD", pulp.listSolvers())
        self.assertTrue(self.solver().available())

    def test_no_command(self):
        solver = self.solver(path=os.path.join(self.dir, "popso"))
        self.assertFalse(solver.available())
        with self.assertRaisesRegex(pulp.PulpSolverError, "cannot execute"):
            self.lp(pulp.LpMaximize).solve(solver)

    def test_copy_and_dict(self):
        solver = self.solver(timeLimit=5, gapRel=0.5, options=["--seed", "3"])
        for other in (solver.copy(), pulp.getSolverFromDict(solver.toDict())):
            self.assertEqual(other.timeLimit, 5)
            self.assertEqual(other.options, ["--seed", "3"])
            self.assertEqual(other.optionsDict, solver.optionsDict)

    # Statuses

    def test_infeasible(self):
        p = pulp.LpProblem("p", pulp.LpMinimize)
        x, y = p.add_variable("x", 0, 4, pulp.LpInteger), p.add_variable("y", 0, 4, pulp.LpInteger)
        p += x
        p += 2 * x + 2 * y == 5
        stats = p.solve(self.solver())
        self.assertEqual((stats.status, stats.has_solution), (LpSolveStatus.Infeasible, False))
        self.assertIsNone(stats.objective)
        self.assertIsNone(stats.best_bound)

    def test_unbounded(self):
        p = pulp.LpProblem("p", pulp.LpMaximize)
        x, y = p.add_variable("x", 0), p.add_variable("y", 0)
        p += x
        p += x - y <= 5
        self.assertEqual(p.solve(self.solver()).status, LpSolveStatus.Unbounded)

    def test_status_words(self):
        # popso's words (src/milp/solver) for the stops that a small model does not reach
        path = os.path.join(self.dir, "words.sol")
        for word, status in (("OPTIMAL", LpSolveStatus.Optimal), ("INFEASIBLE", LpSolveStatus.Infeasible),
                             ("UNBOUNDED", LpSolveStatus.Unbounded), ("INF_OR_UNBD", LpSolveStatus.Undefined),
                             ("TIME_LIMIT", LpSolveStatus.TimeLimit), ("NODE_LIMIT", LpSolveStatus.NodeLimit),
                             ("MEMORY_LIMIT", LpSolveStatus.MemoryLimit), ("UNKNOWN", LpSolveStatus.Undefined),
                             ("ITERATION_LIMIT", LpSolveStatus.IterationLimit),
                             ("INTERRUPTED", LpSolveStatus.Interrupted), ("NUMERIC", LpSolveStatus.NumericalError)):
            with open(path, "w") as f:
                f.write("# Solution for model MODEL\n# Status = %s\n" % word)
            self.assertEqual(pulp_solver._read_solution(path), (status, False, {}))
            with open(path, "a") as f:
                f.write("# Objective value = 1.5\nX0000000 0.75\n")
            self.assertEqual(pulp_solver._read_solution(path), (status, True, {"X0000000": 0.75}))

    @unittest.skipIf(os.name == "nt", "needs a script that runs as a command")
    def test_numerical_error(self):
        # A NUMERIC point is a solution only if it meets the problem to popso's tolerance.
        command = os.path.join(self.dir, "command")
        p = pulp.LpProblem("p", pulp.LpMinimize)
        x = p.add_variable("x", 0, 4)
        p += x
        p += 2 * x >= 3, "row"
        for value, has_solution in ((1.5, True), (1.49, False)):
            with open(command, "w") as f:
                f.write("#!/bin/sh\nprintf '# Status = NUMERIC\\n# Objective value = 0\\nX0000000 %g\\n' > \"$3\"\n"
                        ": > \"$5\"\n" % value)
            os.chmod(command, 0o755)
            stats = p.solve(self.solver(path=command))
            self.assertEqual((stats.status, stats.has_solution), (LpSolveStatus.NumericalError, has_solution))
            self.assertEqual(x.varValue, value)

    # The objective's sense, its constant, dual values

    def test_senses(self):
        for sense, sign in ((pulp.LpMaximize, 1), (pulp.LpMinimize, -1)):
            p = self.lp(sense)
            stats = p.solve(self.solver())
            self.assertEqual((stats.status, stats.has_solution), (LpSolveStatus.Optimal, True))
            self.assertEqual(self.values(p), {"x": 4, "y": 4})
            self.assertAlmostEqual(stats.objective, 7 + sign * 20)
            self.assertAlmostEqual(stats.best_bound, 7 + sign * 20)
            capacity, difference = (p.get_constraint_by_name(name) for name in ("capacity", "difference"))
            self.assertAlmostEqual(capacity.pi, sign * 2)
            self.assertAlmostEqual(difference.pi, 0)
            self.assertAlmostEqual(capacity.slack, 0)
            self.assertAlmostEqual(difference.slack, 3)
            x, y = p.variables()
            self.assertAlmostEqual(x.dj, sign * 1)
            self.assertAlmostEqual(y.dj, 0)
            # pi is what one more unit of the right-hand side changes in the objective
            more = self.lp(sense, capacity=8.5).solve(self.solver()).objective
            self.assertAlmostEqual(more - stats.objective, 0.5 * capacity.pi)

    def test_mip(self):
        p = self.lp(pulp.LpMaximize, capacity=7.5, cat=pulp.LpInteger)
        self.assertEqual(p.solve(self.solver()).objective, 7 + 18)
        self.assertEqual(self.values(p), {"x": 4, "y": 3})
        self.assertIsNone(p.get_constraint_by_name("capacity").pi)
        self.assertAlmostEqual(p.get_constraint_by_name("capacity").slack, 0.5)
        # mip=False: the relaxation, which has dual values
        self.assertAlmostEqual(p.solve(self.solver(mip=False)).objective, 7 + 19)
        self.assertAlmostEqual(p.get_constraint_by_name("capacity").pi, 2)

    # Options

    def test_time_limit(self):
        stats = self.hard()[0].solve(self.solver(timeLimit=0))
        self.assertEqual((stats.status, stats.has_solution), (LpSolveStatus.TimeLimit, False))

    def test_node_limit(self):
        stats, log = self.log(self.hard()[0], maxNodes=5)
        self.assertEqual((stats.status, stats.has_solution), (LpSolveStatus.NodeLimit, True))
        self.assertIn("\nNodes: 5\n", log)
        self.assertAlmostEqual(stats.best_bound, 100)
        self.assertGreater(stats.objective, stats.best_bound)

    def test_gaps(self):
        for options in ({"gapRel": 0.6}, {"gapAbs": 150}):
            stats = self.hard()[0].solve(self.solver(timeLimit=60, **options))
            self.assertEqual(stats.status, LpSolveStatus.Optimal)
            self.assertGreater(stats.gap_rel, 1e-3)  # above popso's own 1e-4: it stopped early

    def test_threads(self):
        for threads in (1, 2):
            # The line with the number of threads is not in the default log, --verbosity 2 prints it.
            log = self.log(self.hard()[0], maxNodes=5, threads=threads, options=["--verbosity", "2"])[1]
            self.assertIn("\nBranch-and-bound with %d threads\n" % threads, log)

    def test_warm_start(self):
        for warm in (False, True):
            p, best = self.hard()
            for v in p.variables():
                if v.name in best:  # the seven continuous variables get no value
                    v.setInitialValue(best[v.name])
            stats, log = self.log(p, maxNodes=0, warmStart=warm)
            self.assertEqual("Start solution: partial (30 of 37 values)" in log, warm)
        self.assertAlmostEqual(stats.objective, 100)
        # No value at all: a solve without a start
        self.assertNotIn("Start solution", self.log(self.hard()[0], maxNodes=0, warmStart=True)[1])

    def test_log(self):
        for msg in (False, True):
            screen = io.StringIO()
            with contextlib.redirect_stdout(screen):
                log = self.log(self.lp(pulp.LpMaximize), msg=msg)[1]
            self.assertIn("\nStatus: OPTIMAL\n", log)
            self.assertEqual(screen.getvalue(), log if msg else "")

    def test_options(self):
        with self.assertRaisesRegex(pulp.PulpSolverError, "exit code 2:\npopso: unknown option --no-such-option\n$"):
            self.lp(pulp.LpMaximize).solve(self.solver(options=["--no-such-option"]))
        self.assertIn("\nNodes: 5\n", self.log(self.hard()[0], options=["--node-limit", 5])[1])

    def test_files(self):
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        os.chdir(self.dir)
        solver = self.solver()
        solver.tmpDir = self.dir
        self.lp(pulp.LpMaximize).solve(solver)
        solver.options = ["--no-such-option"]
        with self.assertRaises(pulp.PulpSolverError):
            self.lp(pulp.LpMaximize).solve(solver)
        self.assertEqual(os.listdir(self.dir), [])
        self.lp(pulp.LpMaximize).solve(self.solver(keepFiles=True))
        self.assertEqual(sorted(os.listdir(self.dir)), ["lp-pulp.duals", "lp-pulp.mps", "lp-pulp.sol"])

    # What an MPS file of PuLP does not say

    def test_names(self):
        # Names that no MPS file could hold, an unused variable, a constraint without a variable
        p = pulp.LpProblem("p", pulp.LpMaximize)
        x, y = p.add_variable("RHS", 0, 4), p.add_variable("\u00e9" + "y" * 300, 0, 10)
        p.add_variable("unused", 0, 1)
        p += 3 * x + 2 * y
        p += 0 * x <= 4, "OBJ"
        p += x + y <= 8, "ENDATA"
        self.assertEqual(p.solve(self.solver()).objective, 20)
        self.assertEqual((x.varValue, y.varValue), (4, 4))
        self.assertAlmostEqual(p.get_constraint_by_name("ENDATA").pi, 2)
        self.assertAlmostEqual(p.get_constraint_by_name("OBJ").slack, 4)

    def test_repeated_names(self):
        p = pulp.LpProblem("p", pulp.LpMaximize)
        p += p.add_variable("x", 0, 4) + p.add_variable("x", 0, 5)
        with self.assertRaises(pulp.PulpError):
            p.solve(self.solver())

    def test_bounds(self):
        for low, up, status, value in ((None, -2, LpSolveStatus.Optimal, -2), (-7, None, LpSolveStatus.Optimal, 9),
                                       (0, None, LpSolveStatus.Optimal, 9), (0, -1, LpSolveStatus.Infeasible, None),
                                       (5, 4, LpSolveStatus.Infeasible, None), (3, 3, LpSolveStatus.Optimal, 3)):
            for cat in (pulp.LpContinuous, pulp.LpInteger):
                p = pulp.LpProblem("p", pulp.LpMaximize)
                x = p.add_variable("x", low, up, cat)
                p += x
                p += x <= 9
                self.assertEqual((p.solve(self.solver()).status, x.varValue), (status, value), (low, up, cat))

    def test_ordered_sets_are_refused(self):
        p = self.lp(pulp.LpMaximize)
        p.add_sos_group(pulp._rustcore.SosKind.Sos1, "set", {v: i + 1 for i, v in enumerate(p.variables())})
        with self.assertRaisesRegex(pulp.PulpSolverError, "ordered sets"):
            p.solve(self.solver())


if __name__ == "__main__":
    unittest.main()
