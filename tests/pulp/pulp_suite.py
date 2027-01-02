"""PuLP's own solver tests (pulp.tests.solver_common, part of the PuLP package) on popso.pulp_solver.

Run from the repository root after building, with PuLP 4.4.0:  python tests/pulp/pulp_suite.py

Our own tests of the adapter are in pulp_adapter.py. PuLP's cases may change with its version: the public CI runs
them in a job of their own with PuLP pinned (linux-pulp).

Of the 34 cases of PuLP 4.4.0, seven are skipped for a new solver that runs as a command. Five of them PuLP turns
off until a solver asks for them, and this file does:

- test_longname_lp: names of 90 characters; "COIN_CMD only", because other solvers get the names in an LP file
- test_dual_variables_reduced_costs: not every solver gives dual values, reduced costs and slacks
- test_sequential_solve: several objectives, one after the other
- test_logPath: not every solver writes a log file
- test_options_parsing_SCIP_HIGHS: takes options of the solver's own, which setup_... below gives

Two stay skipped, as they are for solvers in the same process (LpSolver_API) and popso runs as a command:

- test_api_steps
- test_api_steps_need_a_built_model
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))

from pulp.tests.solver_common import BaseSolverTest, PulpTestConfig

from popso.pulp_solver import POPSO_CMD

SKIPPED = {"test_api_steps", "test_api_steps_need_a_built_model"}


class PopsoCmdTest(BaseSolverTest.PuLPTest):
    solveInst = POPSO_CMD
    pulp_test_overrides = {
        "test_longname_lp": PulpTestConfig(skip=False),
        "test_dual_variables_reduced_costs": PulpTestConfig(skip=False),
        "test_sequential_solve": PulpTestConfig(skip=False),
        "test_logPath": PulpTestConfig(skip=False, check_log_path=True),
        "test_options_parsing_SCIP_HIGHS": PulpTestConfig(skip=False),
        "test_initial_value": PulpTestConfig(warm_start=True),
    }

    def setup_test_options_parsing_SCIP_HIGHS(self, prob):
        self.solver.options = ["--time-limit", 20]


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PopsoCmdTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    # PuLP skips every case when it finds no solver: that is a failure here.
    skipped = {case._testMethodName for case, _ in result.skipped}
    if skipped != SKIPPED:
        print("skipped: %s, expected: %s" % (sorted(skipped), sorted(SKIPPED)))
    sys.exit(not result.wasSuccessful() or skipped != SKIPPED)
