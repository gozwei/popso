"""popso as a solver of CVXPY, the Python modelling package (``import popso`` alone does not need CVXPY).

The adapter is one of CVXPY's custom solvers, which are given to ``solve`` as an object:

    import cvxpy as cp
    from popso.cvxpy_solver import POPSO

    problem.solve(solver=POPSO(), time_limit=60)

It solves linear problems and problems with second-order cones, both also with integer and boolean variables: what
CVXPY hands over as equations, inequalities and cones |x| <= t. That covers norms, sums of squares, quadratic forms and
the powers that CVXPY itself writes with such cones. Exponential, semidefinite and power cones are not covered; CVXPY
then says that the solver cannot solve the problem.

Options are popso's parameters by their names in Python (``popso.PARAMS``: ``time_limit``, ``mip_gap``, ``threads``, ...).
``verbose=True`` shows popso's log.

``problem.status`` after the solve:

- ``optimal``, ``infeasible``, ``unbounded``, ``infeasible_or_unbounded``;
- ``user_limit``: popso stopped at a limit or was interrupted, and the variables have its best solution;
- anything else is a ``cvxpy.SolverError``: a limit without a solution, or numerical trouble.

``problem.solver_stats.extra_stats`` is popso's own result (``popso.Result``), with popso's ``status``, ``bound``,
``gap`` and ``nodes``; after an error too, from CVXPY 1.10 on. It is about the problem that CVXPY hands over: always a
minimization, so the bound of a maximization has the opposite sign.

Dual values: a problem without integer variables that is solved to optimality has them for its constraints
(``constraint.dual_value``), with CVXPY's signs. With integer variables there are none, except in a linear problem with
the option ``duals=2``: the dual values of the problem with the integer variables fixed at the solution. Where popso
gives none, the constraints keep the values that they had before.

What it does not do:

- Warm starts: ``warm_start=True``, CVXPY's default, has no effect. Each solve starts anew.
- Quadratic objectives as they are: CVXPY turns them into a linear objective and cones, although popso has a method for
  convex quadratic objectives of its own.
- Certificates of infeasibility: an infeasible problem gets no dual values.
"""

import re

try:
    import cvxpy
except ModuleNotFoundError as e:
    if e.name != "cvxpy":  # a package that CVXPY itself needs
        raise
    raise ImportError("popso.cvxpy_solver needs CVXPY 1.7 or later: pip install 'cvxpy>=1.7'") from e

if tuple(int(n) for n in re.findall(r"\d+", cvxpy.__version__)[:2]) < (1, 7):
    raise ImportError("popso.cvxpy_solver needs CVXPY 1.7 or later, and this is CVXPY %s: pip install 'cvxpy>=1.7'"
                      % cvxpy.__version__)

import ctypes

import cvxpy.settings as s
import numpy as np
import scipy.sparse as sp
from cvxpy.constraints import SOC
from cvxpy.reductions.solution import Solution, failure_solution
from cvxpy.reductions.solvers import utilities
from cvxpy.reductions.solvers.conic_solvers.conic_solver import ConicSolver

from ._lib import lib
from .model import BINARY, CONTINUOUS, INF, INTEGER, Model

__all__ = ["POPSO"]

# popso's status to CVXPY's; any other is an error.
_STATUS = {
    "OPTIMAL": s.OPTIMAL,
    "INFEASIBLE": s.INFEASIBLE,
    "UNBOUNDED": s.UNBOUNDED,
    "INF_OR_UNBD": s.INFEASIBLE_OR_UNBOUNDED,
    "TIME_LIMIT": s.USER_LIMIT,
    "NODE_LIMIT": s.USER_LIMIT,
    "ITERATION_LIMIT": s.USER_LIMIT,
    "MEMORY_LIMIT": s.USER_LIMIT,
    "INTERRUPTED": s.USER_LIMIT,
}


class POPSO(ConicSolver):
    """The popso solver, for ``problem.solve(solver=POPSO())``."""

    MIP_CAPABLE = True
    BOUNDED_VARIABLES = True
    SUPPORTED_CONSTRAINTS = ConicSolver.SUPPORTED_CONSTRAINTS + [SOC]
    MI_SUPPORTED_CONSTRAINTS = SUPPORTED_CONSTRAINTS

    def name(self):
        """The name of the solver."""
        return "POPSO"

    def import_solver(self):
        """Imports the solver: this module has."""

    def cite(self, data):
        """Citation of the solver."""
        return "popso, https://github.com/gozwei/popso"

    def apply(self, problem):
        """The problem's data for solve_via_data, and what invert needs."""
        data, inverse_data = super().apply(problem)
        data[s.BOOL_IDX] = [int(t[0]) for t in problem.x.boolean_idx]
        data[s.INT_IDX] = [int(t[0]) for t in problem.x.integer_idx]
        data[s.OFFSET] = inverse_data[s.OFFSET]
        return data, inverse_data

    def solve_via_data(self, data, warm_start, verbose, solver_opts, solver_cache=None):
        """Solve min c'x + offset, b - Ax in the cones, the bounds and integrality of x. Returns popso's result."""
        model = _build(data[s.C], data[s.OFFSET], data[s.A], data[s.B], data[s.DIMS], data[s.LOWER_BOUNDS],
                       data[s.UPPER_BOUNDS], data[s.BOOL_IDX], data[s.INT_IDX])
        return model.solve(**dict({"verbosity": 1 if verbose else 0}, **solver_opts))

    def invert(self, result, inverse_data):
        """CVXPY's solution from popso's result."""
        status = _STATUS.get(result.status, s.SOLVER_ERROR)
        attr = {s.SOLVE_TIME: result.time, s.NUM_ITERS: result.lp_iterations, s.EXTRA_STATS: result}
        if status in s.SOLUTION_PRESENT and result.x is None:
            status = s.SOLVER_ERROR
        if status not in s.SOLUTION_PRESENT:
            return failure_solution(status, attr)
        dual_vars = None
        if result.duals is not None:
            # popso's are the objective's change per unit of b, CVXPY's the multipliers of Ax - b. The quadratic rows
            # come last, and get_dual_values does not reach them.
            dual_vars = utilities.get_dual_values(-np.array(result.duals), utilities.extract_dual_value,
                                                  inverse_data[self.EQ_CONSTR] + inverse_data[self.NEQ_CONSTR])
        # The auxiliary variables come last too, and CVXPY takes its own by their offsets.
        return Solution(status, result.objective, {inverse_data[self.VAR_ID]: np.array(result.x)}, dual_vars, attr)


def _build(c, offset, A, b, dims, lower, upper, booleans, integers):
    """The popso model. Its rows are those of A in their order (equations, inequalities, cones), then the quadratic
    ones. The entries of the cones get a variable each, v = b - Ax, so that a cone is v[0] >= 0 and the quadratic row
    |v[1:]|^2 - v[0]^2 <= 0, and its dual values are those of the rows of A."""
    n, rows, linear = len(c), len(b), dims.zero + dims.nonneg
    in_cones = rows - linear
    lb, ub = np.full(n + in_cones, -INF), np.full(n + in_cones, INF)
    if lower is not None:
        lb[:n] = lower
    if upper is not None:
        ub[:n] = upper
    vtype = np.full(n + in_cones, CONTINUOUS, dtype=np.intc)
    vtype[integers] = INTEGER
    vtype[booleans] = BINARY  # popso cuts its bounds to [0, 1]
    sizes = np.array(dims.soc, dtype=int)
    heads = n + np.cumsum(sizes) - sizes
    lb[heads] = 0.0

    model = Model("cvxpy")
    model._check(lib.popso_add_vars(model._h, n + in_cones, _doubles(lb), _doubles(ub),
                                    _doubles(np.concatenate([c, np.zeros(in_cones)])), _ints(vtype), None))
    model._check(lib.popso_set_objective_constant(model._h, float(offset)))

    slack = sp.csr_matrix((np.ones(in_cones), (np.arange(linear, rows), np.arange(in_cones))), shape=(rows, in_cones))
    matrix = sp.hstack([A, slack], format="csr")
    row_lb = np.array(b, dtype=float)
    row_lb[dims.zero:linear] = -INF
    model._check(lib.popso_add_rows(model._h, rows, _ints(matrix.indptr), _ints(matrix.indices), _doubles(matrix.data),
                                    _doubles(row_lb), _doubles(b), None))

    row = ctypes.c_int()
    for head, size in zip(heads, sizes):
        if size > 1:
            v = _ints(np.arange(head, head + size))
            model._check(lib.popso_add_row(model._h, 0, None, None, -INF, 0.0, None, ctypes.byref(row)))
            model._check(lib.popso_add_qrow_terms(model._h, row.value, int(size), v, v,
                                                  _doubles(np.concatenate([[-1.0], np.ones(size - 1)]))))
    return model


def _doubles(values):
    """A pointer to the values as C doubles, which keeps them alive."""
    return np.ascontiguousarray(values, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ints(values):
    """A pointer to the values as C ints, which keeps them alive."""
    return np.ascontiguousarray(values, dtype=np.intc).ctypes.data_as(ctypes.POINTER(ctypes.c_int))
