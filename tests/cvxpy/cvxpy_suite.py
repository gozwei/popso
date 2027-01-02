"""CVXPY's standard solver tests (cvxpy.tests.solver_test_helpers, part of the CVXPY package) on popso.cvxpy_solver.

Run from the repository root after building, with CVXPY 1.10.0:  python tests/cvxpy/cvxpy_suite.py

Our own tests of the adapter are in cvxpy_adapter.py. CVXPY's cases may change with its version: the public CI runs them
in a job of their own with CVXPY pinned (linux-cvxpy).

The 28 cases are those for linear problems (16), quadratic ones (3) and second-order cones (9), with integer variables
among them, and with their dual values where CVXPY checks some. Three may fail, for the reason given in ALLOWED and for
no other; for each of them this file then checks the answer itself:

- test_lp_7 imports the package of another solver (sdpap) before it solves
- test_qp_bound_attr looks into the data for a key that only CVXPY's interfaces for quadratic problems have
- test_mi_socp_1 wants four decimals of an integer problem, where popso stops within its gap of 1e-4
"""

import inspect
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))

from cvxpy.tests import solver_test_helpers as helpers

from popso.cvxpy_solver import POPSO

CASES = 28


def answer(problem):
    """The case's problem solved, its objective and the variables' values checked to four decimals."""
    problem.solve(POPSO())
    problem.verify_objective(places=4)
    if all(value is not None for value in problem.expect_prim_vars):
        problem.verify_primal_values(places=4)


# The error a case may end with, a part of its text, and the check of the answer in its place.
ALLOWED = {
    "test_lp_7": (ModuleNotFoundError, "sdpap", lambda: answer(helpers.lp_7())),
    "test_qp_bound_attr": (KeyError, "n_ineq", lambda: answer(helpers.qp_bound_attr())),
    "test_mi_socp_1": (AssertionError, "within 4 places",
                       lambda: helpers.StandardTestSOCPs.test_mi_socp_1(POPSO(), places=3)),
}


def run(name, case):
    """Runs one case. Returns whether it went as it should, and what to say of it."""
    duals = {"duals": True} if "duals" in inspect.signature(case).parameters else {}
    try:
        case(solver=POPSO(), **duals)
        return True, "ok"
    except Exception as e:
        kind, text, check = ALLOWED.get(name, (None, None, None))
        if kind is None or not isinstance(e, kind) or text not in str(e):
            traceback.print_exc()
            return False, "FAILED"
        reason = "%s: %s" % (type(e).__name__, str(e).strip().splitlines()[0])
    try:
        check()
    except Exception:
        traceback.print_exc()
        return False, "FAILED (allowed: %s; but its answer is wrong too)" % reason
    return True, "allowed failure, answer right (%s)" % reason


def main():
    cases = [(name, getattr(group, name))
             for group in (helpers.StandardTestLPs, helpers.StandardTestQPs, helpers.StandardTestSOCPs)
             for name in sorted(vars(group)) if name.startswith("test_")]
    said = []
    good = True
    for name, case in cases:
        right, word = run(name, case)
        print("%s ... %s" % (name, word), flush=True)
        said.append(word)
        good = good and right
    print("%d cases: %d pass, %d allowed failures, %d failures"
          % (len(cases), said.count("ok"), sum(w.startswith("allowed") for w in said),
             sum(w.startswith("FAILED") for w in said)))
    if len(cases) != CASES:
        print("expected %d cases: another version of CVXPY?" % CASES)
        good = False
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
