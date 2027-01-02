"""popso as a solver of PuLP, the Python modelling package (PuLP 4; ``import popso`` alone does not need PuLP).

Importing this module adds the solver to PuLP's list under the name ``POPSO_CMD``:

    import popso.pulp_solver
    import pulp

    problem.solve(pulp.getSolver("POPSO_CMD", timeLimit=60))      # or popso.pulp_solver.POPSO_CMD(timeLimit=60)

The adapter writes the problem to an MPS file, runs the ``popso`` command on it and reads the files it writes.
It gives the variables' values, the constraints' slacks, for an LP (or with ``mip=False``) the dual values
``constraint.pi`` and the reduced costs ``variable.dj``, and in the result of ``solve`` the status and the bound.
Dual values and reduced costs are in the problem's own sense: ``pi`` is the change of the objective per unit of
the right-hand side, also when maximizing.

What it does not give:

- Dual values of a problem with integer variables, or of one not solved to optimality. ``pi`` and ``dj`` then
  keep the values they had before, as the variables do after a solve that found no solution.
- Special ordered sets: PuLP leaves them out of an MPS file, so a problem that has some is refused with an error.
- Numbers with more than 13 significant digits: PuLP writes no more into an MPS file.
- The node count and the other statistics PuLP reads out of a solver's log: it does not know popso's log.
- Callbacks.
- A solve that goes on from the last one: ``resolve`` starts anew (see ``warmStart``).

popso's own interface (``popso.Model``) has all of these but the last.
"""

import collections
import math
import os
import shutil
import subprocess
import sys
import sysconfig

try:
    import pulp
except ModuleNotFoundError as e:
    if e.name != "pulp":  # a package that PuLP itself needs
        raise
    raise ImportError("popso.pulp_solver needs PuLP 4 or later: pip install 'pulp>=4'") from e

if int(pulp.__version__.split(".")[0]) < 4:
    raise ImportError("popso.pulp_solver needs PuLP 4 or later, and this is PuLP %s: pip install 'pulp>=4'"
                      % pulp.__version__)

from pulp.apis import LpSolver_CMD, PulpSolverError, addSolver
from pulp.apis.core import clocks
from pulp.constants import LpConstraintLE, LpSolveStatus

__all__ = ["POPSO_CMD"]

# The word after "# Status = " in popso's solution file. UNKNOWN, INF_OR_UNBD and any other word are Undefined.
_STATUS = {
    "OPTIMAL": LpSolveStatus.Optimal,
    "INFEASIBLE": LpSolveStatus.Infeasible,
    "UNBOUNDED": LpSolveStatus.Unbounded,
    "TIME_LIMIT": LpSolveStatus.TimeLimit,
    "NODE_LIMIT": LpSolveStatus.NodeLimit,
    "MEMORY_LIMIT": LpSolveStatus.MemoryLimit,
    "ITERATION_LIMIT": LpSolveStatus.IterationLimit,
    "INTERRUPTED": LpSolveStatus.Interrupted,
    "NUMERIC": LpSolveStatus.NumericalError,
}

_TOLERANCE = 1e-6  # popso's feasibility tolerance


class POPSO_CMD(LpSolver_CMD):
    """The popso solver, run as a command."""

    name = "POPSO_CMD"

    def __init__(self, path=None, keepFiles=False, mip=True, msg=True, options=None, timeLimit=None, gapRel=None,
                 gapAbs=None, maxNodes=None, threads=None, logPath=None, warmStart=False):
        """
        :param str path: the popso command (default: the one installed with this package, else the one on the PATH)
        :param bool keepFiles: if True, the files stay in the current directory, named after the problem
        :param bool mip: if False, the integer variables are taken as continuous
        :param bool msg: if False, popso's log is not shown
        :param list options: more options for the command, such as ``["--seed", "3"]`` (``popso --help`` lists them)
        :param float timeLimit: time limit in seconds
        :param float gapRel: relative gap at which popso stops (its default is 1e-4)
        :param float gapAbs: absolute gap at which popso stops (its default is 1e-10)
        :param int maxNodes: limit on the branch-and-bound nodes
        :param int threads: number of threads (0: all cores)
        :param str logPath: file for popso's log, with ``msg=True`` as well as with ``msg=False``
        :param bool warmStart: if True, popso starts from the variables' current values; some may have none
        """
        LpSolver_CMD.__init__(self, path=path, keepFiles=keepFiles, mip=mip, msg=msg, options=options,
                              timeLimit=timeLimit, gapRel=gapRel, gapAbs=gapAbs, maxNodes=maxNodes,
                              threads=threads, logPath=logPath, warmStart=warmStart)

    def copy(self):
        """Make a copy of self"""
        other = LpSolver_CMD.copy(self)
        other.timeLimit = self.timeLimit
        other.optionsDict = dict(self.optionsDict)
        return other

    def defaultPath(self):
        """The command that belongs to this package, else the name alone, to be found on the PATH."""
        name = self.executableExtension("popso")
        # A source checkout (python/popso/ -> <repo>/build[/Release], as for the library), then this Python's
        # scripts, which are not on the PATH when its environment is not activated.
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        for place in (os.path.join(repo, "build"), os.path.join(repo, "build", "Release"),
                      sysconfig.get_path("scripts")):
            if os.path.isfile(os.path.join(place, name)):
                return os.path.join(place, name)
        return name

    def available(self):
        """True if the solver is available"""
        return shutil.which(self.path) is not None

    def actualSolve(self, lp, **kwargs):
        """Solve a well formulated lp problem."""
        start = clocks()
        if not self.available():
            raise PulpSolverError("PuLP: cannot execute " + self.path)
        lp.checkDuplicateVars()
        lp.checkDuplicateConstraints()
        if lp.has_sos():
            raise PulpSolverError("POPSO_CMD: PuLP leaves special ordered sets out of the MPS file, so this "
                                  "problem cannot be solved through it")
        variables = lp.exported_variables()
        for v in variables:
            # PuLP writes 0 <= v <= -1 as an upper bound alone, which means -inf <= v <= -1 in an MPS file.
            if v.lowBound == 0 and v.upBound is not None and v.upBound < 0:
                return self.buildStats(lp, LpSolveStatus.Infeasible, False, start=start)

        files = list(self.create_tmp_files(lp.name, "mps", "sol", "duals", "start"))
        mps, sol, duals, first = files
        try:
            # The file has names of its own (X0000000, C0000000): popso then reads any name PuLP allows.
            columns, rows, _, _ = lp.writeMPS(mps, rename=True, mip=self.mip, with_objsense=True)
            command = [self.path, mps, "--sol", sol]
            continuous = not (self.mip and lp.isMIP())
            if continuous:  # the duals of a MIP would keep popso from some of its methods
                command += ["--duals", duals]
            if self.optionsDict.get("warmStart"):
                values = [(name, v.varValue) for name, v in zip(columns, variables) if v.varValue is not None]
                if values:
                    with open(first, "w") as f:
                        f.writelines("%s %.17g\n" % value for value in values)
                    command += ["--start", first]
            if self.timeLimit is not None:
                command += ["--time-limit", str(self.timeLimit)]
            for key, option in (("gapRel", "--gap"), ("gapAbs", "--abs-gap"), ("maxNodes", "--node-limit"),
                                ("threads", "--threads")):
                if key in self.optionsDict:
                    command += [option, str(self.optionsDict[key])]
            bound = self._run(command + [str(option) for option in self.options])

            status, has_solution, values = _read_solution(sol)
            if has_solution:
                lp.assignVarsVals({v.name: values[name] for name, v in zip(columns, variables)})
                constraints = lp.constraints()
                for c in constraints:
                    c.slack = -c.value() if c.sense == LpConstraintLE else c.value()
                if status == LpSolveStatus.NumericalError:  # popso may have found that its point misses a constraint
                    has_solution = (all(v.valid(_TOLERANCE) for v in variables)
                                    and all(c.valid(_TOLERANCE) for c in constraints))
            if continuous:
                pi, dj = _read_duals(duals)
                if pi or dj:
                    lp.assignConsPi({c.name: pi[name] for name, c in zip(rows, lp.constraints())})
                    lp.assignVarsDj({v.name: dj[name] for name, v in zip(columns, variables)})
        finally:
            self.delete_tmp_files(*files)
        if bound is not None:
            bound += lp.objective.constant  # which an MPS file of PuLP leaves out
        return self.buildStats(lp, status, has_solution, start=start, best_bound=bound)

    def _run(self, command):
        """Run popso, with its log to the screen (msg) and to logPath as it comes. Returns the bound it prints."""
        bound = None
        errors, last = [], collections.deque(maxlen=10)
        log_path = self.optionsDict.get("logPath")
        log = open(log_path, "w", encoding="utf-8") if log_path else None
        try:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                                  errors="replace") as process:
                try:
                    for line in process.stdout:
                        last.append(line)
                        if self.msg:
                            sys.stdout.write(line)
                        if log:
                            log.write(line)
                        if line.startswith("Bound: "):
                            bound = float(line.split()[1])
                        elif line.startswith(("popso: ", "milp: ")):  # how the command's own errors begin
                            errors.append(line)
                except BaseException:  # Ctrl-C among them
                    process.kill()
                    raise
        finally:
            if log:
                log.close()
        if process.returncode != 0:
            raise PulpSolverError("PuLP: popso ended with exit code %d:\n%s"
                                  % (process.returncode, "".join(errors or last)))
        return bound if bound is not None and math.isfinite(bound) else None


def _read_solution(path):
    """Status, whether there is a solution, and its values by the names in the file."""
    status, has_solution, values = LpSolveStatus.Undefined, False, {}
    with open(path) as f:
        for line in f:
            if line.startswith("# Status = "):
                status = _STATUS.get(line.split()[-1], LpSolveStatus.Undefined)
            elif line.startswith("# Objective value"):  # only there with a solution
                has_solution = True
            elif not line.startswith("#"):
                name, value = line.split()
                values[name] = float(value)
    return status, has_solution, values


def _read_duals(path):
    """Row duals and reduced costs by the names in the file, both empty where popso has none."""
    found = {"row": {}, "col": {}}
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                kind, name, value = line.split()
                found[kind][name] = float(value)
    return found["row"], found["col"]


addSolver(POPSO_CMD)
