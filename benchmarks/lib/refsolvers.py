"""Thin wrappers around the reference solvers (HiGHS, SCIP).

Each `solve_<name>(path, time_limit, threads, want_solution, mem_mb, rel_gap, abs_gap)` returns a dict:
  status      one of lib.solfile statuses (optimal/infeasible/unbounded/
              inf_or_unbd/timelimit/unknown)
  objective   primal objective (None if no solution)
  bound       dual bound (None if unavailable)
  gap         the relative gap the solver reports at its end (MIP only; None if unavailable)
  time        wall-clock seconds of the solve call (excl. reading)
  cpu_time    processor seconds of all threads of this process during that call: cpu_time / time is the
              number of cores the solve used
  thread_options  the solver's thread options as it reports them after the solve (THREAD_OPTIONS)
  solution    {name: value} if want_solution and a solution exists

`settings(name, ...)` gives the options a solve sets (reference.py writes them into its result files).
"""

from __future__ import annotations

import math
import os
import time

from lib.solfile import INF_OR_UNBD, INFEASIBLE, OPTIMAL, TIMELIMIT, UNBOUNDED, UNKNOWN

# Reference solves aim at proven optimality: tight gaps. POPSO_REF_GAP overrides both (a comparison run under the
# settings popso is run with, e.g. 1e-6 for spatial branch-and-bound, where 1e-9 is out of reach for any solver).
REL_GAP = float(os.environ.get("POPSO_REF_GAP", 1e-9))
ABS_GAP = float(os.environ.get("POPSO_REF_GAP", 1e-9))

# The options read back from the solver after a solve (a result's thread_options).
THREAD_OPTIONS = {"highs": ("threads", "parallel"), "scip": ("lp/threads",)}
# Solvers whose search has one thread whatever number is asked for (settings() does not pass it on).
SINGLE_THREADED = ("scip",)


def scip_quadratic_feastol():
    """SCIP's numerics/feastol on models with a quadratic part, as text ("default": SCIP's own); see solve_scip."""
    return os.environ.get("POPSO_REF_SCIP_FEASTOL", "1e-9")


def settings(solver, time_limit, threads=1, mem_mb=None, rel_gap=None, abs_gap=None):
    """The options solve_<solver> sets, by the solver's own names (gaps: REL_GAP / ABS_GAP when None). SCIP also
    gets numerics/feastol on a model with a quadratic part (scip_quadratic_feastol), not listed here."""
    rel_gap = REL_GAP if rel_gap is None else float(rel_gap)
    abs_gap = ABS_GAP if abs_gap is None else float(abs_gap)
    if solver == "highs":
        s = {"output_flag": False, "time_limit": float(time_limit), "mip_rel_gap": rel_gap,
             "mip_abs_gap": abs_gap, "threads": int(threads)}
        if int(threads) > 1:
            # `threads` alone is not enough: with parallel at its default "choose", HiGHS 1.15.1 searches the tree
            # with one worker (T-1331)
            s["parallel"] = "on"
        return s
    if solver == "scip":
        # SCIP's branch-and-bound is single-threaded: threads is not passed
        s = {"limits/time": float(time_limit), "limits/gap": rel_gap, "limits/absgap": abs_gap,
             "randomization/randomseedshift": 0}
        if mem_mb:
            s["limits/memory"] = float(mem_mb) * 0.8
        return s
    raise ValueError(f"unknown solver {solver!r}")


def scip_version(model):
    """SCIP's version from its three numbers: PySCIPOpt's version() is a float, 10.0 for 10.0.2 and 10.01 for
    10.1.1."""
    return f"{model.getMajorVersion()}.{model.getMinorVersion()}.{model.getTechVersion()}"


def _highs_thread_options(h):
    return {k: h.getOptionValue(k)[1] for k in THREAD_OPTIONS["highs"]}


def _num(v):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and abs(v) < 1e29 else None


def has_quadratic_objective(path):
    """True if an MPS file has a QUADOBJ / QMATRIX / QSECTION / QCMATRIX section (an LP file a '['): a quadratic
    objective or quadratic constraints."""
    import gzip

    path = str(path)
    opener = gzip.open if path.endswith(".gz") else open
    lp = path.lower().endswith(".lp")
    with opener(path, "rb") as f:
        for line in f:
            if lp:
                if b"[" in line:
                    return True
            elif line[:1] in (b"Q", b"q") and line.split()[0].upper() in (b"QUADOBJ", b"QMATRIX", b"QSECTION", b"QCMATRIX"):
                return True
    return False


def solve_highs(path, time_limit, threads=1, want_solution=False, mem_mb=None, rel_gap=None, abs_gap=None):
    import highspy

    h = highspy.Highs()
    opts = settings("highs", time_limit, threads, mem_mb, rel_gap, abs_gap)
    for k, v in opts.items():
        if h.setOptionValue(k, v) == highspy.HighsStatus.kError:
            raise RuntimeError(f"HiGHS refused the option {k} = {v!r}")
    st = h.readModel(str(path))
    if st == highspy.HighsStatus.kError:
        raise RuntimeError("HiGHS failed to read model")
    model = h.getModel()
    if model.hessian_.dim_ > 0 and any(t != highspy.HighsVarType.kContinuous for t in (model.lp_.integrality_ or [])):
        return _highs_miqp(h, model, time_limit, want_solution, opts["mip_rel_gap"])
    t0, c0 = time.perf_counter(), time.process_time()
    h.run()
    elapsed, cpu = time.perf_counter() - t0, time.process_time() - c0
    ms = h.getModelStatus()
    MS = highspy.HighsModelStatus
    if ms == MS.kUnboundedOrInfeasible:
        # disambiguate without presolve
        h.setOptionValue("presolve", "off")
        h.clearSolver()
        t1, c1 = time.perf_counter(), time.process_time()
        h.run()
        elapsed, cpu = elapsed + time.perf_counter() - t1, cpu + time.process_time() - c1
        ms = h.getModelStatus()
    status = {
        MS.kOptimal: OPTIMAL,
        MS.kInfeasible: INFEASIBLE,
        MS.kUnbounded: UNBOUNDED,
        MS.kUnboundedOrInfeasible: INF_OR_UNBD,
        MS.kTimeLimit: TIMELIMIT,
    }.get(ms, UNKNOWN)
    info = h.getInfo()
    has_sol = info.primal_solution_status == 2  # kSolutionStatusFeasible
    lp = h.getLp()
    is_mip = any(t != highspy.HighsVarType.kContinuous for t in (lp.integrality_ or []))
    obj = _num(info.objective_function_value) if has_sol else None
    if status in (INFEASIBLE, UNBOUNDED, INF_OR_UNBD):
        obj = None
    if is_mip:
        bound = _num(info.mip_dual_bound)
    else:
        bound = obj if status == OPTIMAL else None
    res = {"status": status, "objective": obj, "bound": bound, "time": elapsed, "cpu_time": cpu,
           "raw_status": h.modelStatusToString(ms), "thread_options": _highs_thread_options(h)}
    if is_mip:
        res["nodes"] = int(info.mip_node_count)
        res["gap"] = _num(info.mip_gap)
    if want_solution and has_sol and obj is not None:
        sol = h.getSolution()
        names = [h.getColName(j)[1] for j in range(lp.num_col_)]
        res["solution"] = dict(zip(names, sol.col_value))
    return res


def _highs_miqp(h, model, time_limit, want_solution, rel_gap):
    """HiGHS has no MIQP solver: a plain branch-and-bound in Python on HiGHS's QP solver (depth-first,
    most fractional branching, pruning with the relative tolerance rel_gap, 1e-9 by default). Small models
    only; an independent second opinion next to SCIP, whose nonlinear handling of the objective is slow on
    some MIQPs."""
    import highspy

    lp = model.lp_
    n = lp.num_col_
    ints = [j for j in range(n) if lp.integrality_[j] != highspy.HighsVarType.kContinuous]
    lp.integrality_ = [highspy.HighsVarType.kContinuous] * n
    sense = 1 if lp.sense_ == highspy.ObjSense.kMinimize else -1
    t0, c0 = time.perf_counter(), time.process_time()
    best, best_x, nodes, complete, failed = math.inf, None, 0, True, False
    stack = [(list(lp.col_lower_), list(lp.col_upper_))]
    while stack:
        if time.perf_counter() - t0 > time_limit:
            complete = False
            break
        lb, ub = stack.pop()
        nodes += 1
        lp.col_lower_, lp.col_upper_ = lb, ub
        h.passModel(model)
        h.run()
        ms = h.getModelStatus()
        if ms == highspy.HighsModelStatus.kInfeasible:
            continue
        if ms != highspy.HighsModelStatus.kOptimal:
            failed = True  # unbounded or unsolved relaxation: no reference
            break
        obj = sense * h.getInfo().objective_function_value
        if obj >= best - rel_gap * max(1.0, abs(best)):
            continue
        x = list(h.getSolution().col_value)
        frac = [(abs(x[j] - round(x[j])), j) for j in ints if abs(x[j] - round(x[j])) > 1e-7]
        if not frac:
            best, best_x = obj, x
            continue
        _, j = max(frac)
        lo, hi = (list(lb), list(ub)), (list(lb), list(ub))
        lo[1][j] = math.floor(x[j])
        hi[0][j] = math.ceil(x[j])
        stack += [hi, lo] if x[j] - math.floor(x[j]) < 0.5 else [lo, hi]
    elapsed, cpu = time.perf_counter() - t0, time.process_time() - c0
    if failed:
        status = UNKNOWN
    elif complete:
        status = OPTIMAL if best_x is not None else INFEASIBLE
    else:
        status = TIMELIMIT
    obj = sense * best if best_x is not None and status != INFEASIBLE else None
    res = {"status": status, "objective": obj, "bound": obj if status == OPTIMAL else None, "time": elapsed,
           "cpu_time": cpu, "raw_status": "python-bnb", "nodes": nodes, "thread_options": _highs_thread_options(h)}
    if want_solution and best_x is not None:
        res["solution"] = {h.getColName(j)[1]: best_x[j] for j in range(n)}
    return res


def solve_scip(path, time_limit, threads=1, want_solution=False, mem_mb=None, rel_gap=None, abs_gap=None):
    import pyscipopt

    m = pyscipopt.Model()
    m.hideOutput()
    m.readProblem(str(path))
    for k, v in settings("scip", time_limit, threads, mem_mb, rel_gap, abs_gap).items():
        m.setParam(k, v)
    if has_quadratic_objective(path):
        # The quadratic objective becomes a nonlinear constraint on an auxiliary variable: with the
        # default feasibility tolerance 1e-6 SCIP's "optimum" undercuts the true one by ~1e-7. Quadratic
        # constraints likewise, and much more at a cone's apex (x^2 <= t^2 at t = 0 lets x reach 1e-3).
        # POPSO_REF_SCIP_FEASTOL overrides it ("default": SCIP's own 1e-6): on nonconvex models 1e-9 made SCIP
        # report 4 QPLIB instances infeasible whose published points are feasible to 1e-9.
        ft = scip_quadratic_feastol()
        if ft != "default":
            m.setParam("numerics/feastol", float(ft))
    t0, c0 = time.perf_counter(), time.process_time()
    m.optimize()
    elapsed, cpu = time.perf_counter() - t0, time.process_time() - c0
    raw = m.getStatus()
    status = {
        "optimal": OPTIMAL,
        "gaplimit": OPTIMAL,
        "infeasible": INFEASIBLE,
        "unbounded": UNBOUNDED,
        "inforunbd": INF_OR_UNBD,
        "timelimit": TIMELIMIT,
        "memlimit": "memlimit",
    }.get(raw, UNKNOWN)
    obj = None
    if m.getNSols() > 0 and status not in (INFEASIBLE, UNBOUNDED, INF_OR_UNBD):
        obj = _num(m.getObjVal())
    bound = None
    if status in (OPTIMAL, TIMELIMIT):
        bound = _num(m.getDualbound())
    res = {"status": status, "objective": obj, "bound": bound, "time": elapsed, "cpu_time": cpu,
           "raw_status": raw, "nodes": int(m.getNNodes()),
           "thread_options": {k: m.getParam(k) for k in THREAD_OPTIONS["scip"]}}
    if status in (OPTIMAL, TIMELIMIT) and obj is not None:
        try:
            res["gap"] = _num(m.getGap())  # "gaplimit": SCIP stopped at limits/gap or limits/absgap
        except Exception:  # noqa: BLE001
            res["gap"] = None
    if want_solution and obj is not None:
        best = m.getBestSol()
        res["solution"] = {v.name: m.getSolVal(best, v) for v in m.getVars(transformed=False)}
    return res


SOLVERS = {"highs": solve_highs, "scip": solve_scip}


def available_solvers():
    out = []
    try:
        import highspy  # noqa: F401
        out.append("highs")
    except ImportError:
        pass
    try:
        import pyscipopt  # noqa: F401
        out.append("scip")
    except ImportError:
        pass
    return out
