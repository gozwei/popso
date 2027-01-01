"""The judge and the driver of the random testers qc_fuzz.py and nc_fuzz.py (T-1334). It trusts no solver's word: a
claim is held against what is known of the model without a solver (quad_families.py: an optimum by enumeration or a
formula) and against points, each checked in exact fractions on the model as written (rows, bounds, integrality).

Verdicts of an answer of popso:
  right   it agrees with the known optimum or status, or no point is better and SCIP agrees
  WRONG   OPTIMAL with a point that does not hold, with an objective that is not its point's, or worse than the known
          optimum or than a point that holds; INFEASIBLE where a point holds; UNBOUNDED where an optimum exists; a bound
          beyond the optimum or a point that holds; no answer (a crash)
  band    the project's tolerance band (T-0882): the point holds and is better than the optimum by what its miss is
          worth, or only a point with such a miss is better than the answer. With a square in a row the 1e-6 moves a
          column by about 1e-3 (seed 83834 #26 of nc_fuzz.py --kind random)
  limit   no claim: a time or node limit, NUMERIC
  open    nothing decides it (SCIP at its limit, or SCIP's word alone against popso's): read it by hand

"Holds" is lib/verdict.py's rule: the integers exact, every bound and row within 1e-6, absolute, whatever the size of
the side (a row 4 ulp of its largest term more). A point with a miss m refutes an answer only where it is better by more
than the tolerance and 10 sqrt(m), what a miss of m may be worth at the apex of a cone; where it is better by less, SCIP
solves the model again at the feasibility tolerance 1e-9, and that point decides.
Where SCIP finds a model unbounded ("infeasible or unbounded" too), or popso does and no truth is known, SCIP solves it
in boxes of 1e3 and 1e5 (against INFEASIBLE: 1e3): a point in a box is a point of the model. UNBOUNDED where no truth is
known is WRONG if the optimum is the same in both boxes.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))

from lib import localcap  # noqa: E402
from lib.mps import Model  # noqa: E402
from lib.verdict import BAND, ULPS  # noqa: E402

RIGHT, WRONG, IN_BAND, LIMIT, OPEN = "right", "WRONG", "band", "limit", "open"
SHARP = 1e-8  # a point whose miss is no larger stands for an exact one (SCIP at a tolerance of 1e-9 gives such points)
LIMITS = ("TIME_LIMIT", "NODE_LIMIT", "ITERATION_LIMIT", "MEMORY_LIMIT", "NUMERIC")
NO_OPTIMUM = ("unbounded", "inforunbd")  # SCIP's words for a model without an optimum: it may have points


# -- the model, read without popso's reader ----------------------------------------------------------------------------


def _expression(text):
    """The terms of a linear part or of the inside of a bracket: [(coefficient, (columns))]."""
    out, sign, coef, cols = [], 1.0, None, []
    for tok in re.findall(r"\^ ?2|[-+*]|[\w.]+", text) + ["+"]:
        if tok in "+-":
            if cols:
                out.append((sign * (1.0 if coef is None else coef), tuple(cols)))
            elif coef is not None:
                raise ValueError(f"a constant in {text!r}")
            sign, coef, cols = -1.0 if tok == "-" else 1.0, None, []
        elif tok[0] == "^":
            cols.append(cols[-1])
        elif tok[0].isdigit():
            coef = float(tok)
        elif tok != "*":
            cols.append(tok)
    return out


def _parts(text):
    """'linear + [ quadratic ] / 2' as one list of terms."""
    m = re.fullmatch(r"([^\[]*?)\+?\s*(?:\[(.*)\]\s*(/ 2)?)?\s*", text)
    inside = [(c * (0.5 if m[3] else 1.0), v) for c, v in _expression(m[2])] if m[2] else []
    return _expression(m[1]) + inside


def read_lp(text):
    """The LP files that the testers write (a row a line, no constants) as lib/mps.py's Model."""
    model, section, bounds, ints, bins = Model(), "", {}, [], []

    def split(terms):
        linear, quad = {}, {}
        for c, cols in terms:
            for v in cols:
                if v not in model.col_index:
                    model.col_index[v] = len(model.col_names)
                    model.col_names.append(v)
            j = sorted((model.col_index[v] for v in cols), reverse=True)
            to, key = (linear, j[0]) if len(j) == 1 else (quad, tuple(j))
            to[key] = to.get(key, 0.0) + c
        return linear, quad

    objective = {}
    for line in text.splitlines():
        line = line.split("\\")[0].strip()
        if line in ("Minimize", "Maximize", "Subject To", "Bounds", "General", "Generals", "Binary", "Binaries", "End"):
            section = line
            model.sense = -1 if line == "Maximize" else model.sense
        elif not line:
            continue
        elif section in ("Minimize", "Maximize"):
            objective, quad = split(_parts(line.split(":", 1)[1]))
            model.quad = {(i, j): c * (2 if i == j else 1) for (i, j), c in quad.items()}
        elif section == "Subject To":
            name, rest = line.split(":", 1)
            left, sense, side = re.fullmatch(r"(.*?)(<=|>=|=)\s*(-?[\d.]+)", rest).groups()
            linear, quad = split(_parts(left))
            if quad:
                model.qrows[len(model.row_names)] = quad
            model.row_index[name] = len(model.row_names)
            model.row_names.append(name)
            model.row_type.append({"<=": "L", ">=": "G", "=": "E"}[sense])
            model.row_lo.append(-math.inf if sense == "<=" else float(side))
            model.row_hi.append(math.inf if sense == ">=" else float(side))
            model.row_cols.append(list(linear))
            model.row_vals.append(list(linear.values()))
        elif section == "Bounds":
            tok = line.split()
            if tok[1:] == ["free"]:
                bounds[tok[0]] = (-math.inf, math.inf)
            elif len(tok) == 3 and tok[1] == ">=":
                bounds[tok[0]] = (float(tok[2]), math.inf)
            elif len(tok) == 5 and tok[1] == tok[3] == "<=":
                bounds[tok[2]] = (float(tok[0]), float(tok[4]))
            else:
                raise ValueError(f"a bound that is not understood: {line!r}")
        else:
            (bins if section.startswith("Binar") else ints).extend(line.split())
    bounds.update((v, (0.0, 1.0)) for v in bins)
    split([(0.0, (v,)) for v in [*bounds, *ints]])
    model.obj = [objective.get(j, 0.0) for j in range(len(model.col_names))]
    model.lb, model.ub = map(list, zip(*(bounds.get(v, (0.0, math.inf)) for v in model.col_names)))
    whole = {*ints, *bins}
    model.is_int = [v in whole for v in model.col_names]
    model.semi = [False] * len(model.col_names)
    return model


# -- points ------------------------------------------------------------------------------------------------------------


def _misses(model, x):
    """The misses of the point x (fractions, integers exact), one by one: (miss, the size of the terms, where)."""
    for j, v in enumerate(x):
        for side, sign in ((model.lb[j], 1), (model.ub[j], -1)):
            if math.isfinite(side):
                yield sign * (Fraction(side) - v), max(1, abs(side)), f"bound {model.col_names[j]}"
    for i, name in enumerate(model.row_names):
        terms = [Fraction(c) * x[j] for j, c in zip(model.row_cols[i], model.row_vals[i])]
        terms += [Fraction(c) * x[a] * x[b] for (a, b), c in model.qrows.get(i, {}).items()]
        act, size = sum(terms, Fraction(0)), max(1, *map(abs, terms)) if terms else 1
        for side, sign in ((model.row_lo[i], 1), (model.row_hi[i], -1)):
            if math.isfinite(side):
                yield sign * (Fraction(side) - act), max(size, abs(side)), f"row {name}"


def point_miss(model, x):
    """The largest absolute miss of a row or a bound by the point x (a list of doubles in the model's column order),
    with exact products and sums, and where it is: (miss, "row <name>" / "bound <name>"). An integer column off an
    integer value gives (inf, "integer <name>")."""
    x = [Fraction(v) for v in x]
    for j, v in enumerate(x):
        if model.is_int[j] and v.denominator != 1:
            return math.inf, f"integer {model.col_names[j]}"
    miss, _, where = max(((m, 0, w) for m, _, w in _misses(model, x) if m > 0), default=(0, 0, ""), key=lambda t: t[0])
    return float(miss), where


def _objective_terms(model, x):
    terms = [Fraction(c) * x[j] for j, c in enumerate(model.obj) if c]
    return terms + [Fraction(v) * x[i] * x[j] / (2 if i == j else 1) for (i, j), v in model.quad.items()]


def point_objective(model, x):
    """The objective of the point x, exact (a Fraction)."""
    return Fraction(model.obj_const) + sum(_objective_terms(model, [Fraction(v) for v in x]), Fraction(0))


@dataclass
class Point:
    """A solver's point, checked. miss: the largest miss of a row or bound (exact; a row's less 4 ulp of its largest
    term), where: its row or bound, relative: the largest miss over its row's largest term. objective: the point's
    own."""
    who: str
    objective: float
    miss: float
    where: str
    relative: float
    size: float  # the objective's largest term

    @property
    def holds(self):
        return self.miss <= BAND


def make_point(who, model, values, clip=False):
    """The point {column: value} with the integers rounded (they may be off by 1e-6; more is a miss of 1 or so). clip: a
    value that is off its bound by up to 1e-6 is put on it (points of SCIP: they are candidates, not answers)."""
    x = []
    for j, name in enumerate(model.col_names):
        v = values.get(name)
        if v is None or not math.isfinite(v):
            return Point(who, math.nan, math.inf, f"column {name} ({v})", math.inf, 1.0)
        v = Fraction(v)
        if model.is_int[j]:
            if abs(v - round(v)) > BAND:
                return Point(who, math.nan, math.inf, f"integer {name} ({float(v)!r})", math.inf, 1.0)
            v = Fraction(round(v))
        elif clip:
            v = next((Fraction(b) for b in (model.lb[j], model.ub[j]) if math.isfinite(b) and abs(v - b) <= BAND), v)
        x.append(v)
    miss, where, relative = Fraction(0), "", Fraction(0)
    for m, size, at in _misses(model, x):
        relative = max(relative, m / Fraction(size))
        if at.startswith("row"):
            m -= ULPS * Fraction(math.ulp(float(size)))
        if m > miss:
            miss, where = m, at
    terms = _objective_terms(model, x)
    return Point(who, float(Fraction(model.obj_const) + sum(terms, Fraction(0))), float(miss), where, float(relative),
                 float(max(map(abs, terms), default=0)))


# -- the solvers -------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def _quiet():
    """The process's own output to nowhere: SCIP's LP solver writes a line for every small tolerance it cannot take."""
    sys.stdout.flush()
    with open(os.devnull, "w") as nowhere:
        kept = os.dup(1), os.dup(2)
        try:
            os.dup2(nowhere.fileno(), 1)
            os.dup2(nowhere.fileno(), 2)
            yield
        finally:
            os.dup2(kept[0], 1)
            os.dup2(kept[1], 2)
            os.close(kept[0])
            os.close(kept[1])


@dataclass
class Answer:
    status: str
    value: float | None = None  # as the solver states it
    bound: float | None = None
    point: Point | None = None


def read_sol(path):
    """popso's .sol: (the objective of its header line or None, {column: value}), values read as the doubles."""
    obj, vals = None, {}
    with open(path) as f:
        lines = f.read().splitlines()
    for line in lines:
        if line.startswith("#"):
            if "Objective value" in line and "=" in line:
                try:
                    obj = float(line.split("=", 1)[1])
                except ValueError:
                    pass
            continue
        tok = line.split()
        if len(tok) == 2:
            vals[tok[0]] = float(tok[1])
    return obj, vals


def popso_answer(popso, args, env, path, model, time_limit):
    sol = path + ".sol"
    Path(sol).unlink(missing_ok=True)
    command = [popso, "--threads", "2", "--time-limit", f"{time_limit:g}", "--mem-limit", "3000", *args, "--sol", sol]
    try:
        p = subprocess.run([*command, path], capture_output=True, text=True, env={**os.environ, **env},
                           timeout=4 * time_limit + 60)
    except subprocess.TimeoutExpired:
        return Answer("no answer: still running long after its time limit")
    said = dict(re.findall(r"^(Status|Objective|Bound): *(\S+)", p.stdout, re.M))
    if "Status" not in said:
        return Answer(f"no answer: exit {p.returncode}, {(p.stderr.strip().splitlines() or ['no message'])[-1]}")

    def number(name):
        try:
            return float(said.get(name, "-"))
        except ValueError:
            return None
    value, values = read_sol(sol) if os.path.exists(sol) else (None, {})
    point = make_point("popso", model, values) if values else None
    return Answer(said["Status"], number("Objective") if value is None else value, number("Bound"), point)


def scip_answer(path, model, time_limit, feastol=None, box=None):
    """SCIP on the LP file (gap 1e-7; feastol: its feasibility tolerance, 1e-6 by default; box: columns without a bound
    get this one). An objective of 1e9 or more is no optimum here (the coefficients are small) but SCIP's infinity, or
    the 1e10 it gives a free column of a nonlinear row: "unbounded", without the point."""
    import pyscipopt

    m = pyscipopt.Model()
    m.hideOutput()
    m.readProblem(path)
    m.setParam("limits/time", time_limit)
    m.setParam("limits/gap", 1e-7)
    m.setParam("limits/memory", 3000)
    if feastol:
        m.setParam("numerics/feastol", feastol)
    if box is not None:
        for v in m.getVars():
            if v.name in model.col_index:
                if v.getLbOriginal() <= -m.infinity():
                    m.chgVarLb(v, -box)
                if v.getUbOriginal() >= m.infinity():
                    m.chgVarUb(v, box)
    try:
        with _quiet():
            m.optimize()
    except Exception as e:  # SCIP rejects the model ("error in input data" on an unbounded product), or gives up
        return Answer(f"error ({e})")
    status = "optimal" if m.getStatus() == "gaplimit" else m.getStatus()  # the gap of 1e-7 is reached
    if m.getNSols() == 0:
        return Answer(status)
    value, best = m.getObjVal(), m.getBestSol()
    if abs(value) >= 1e9:
        return Answer("unbounded")
    values = {v.name: m.getSolVal(best, v) for v in m.getVars() if v.name in model.col_index}
    return Answer(status, value, m.getDualbound(), make_point("SCIP", model, values, clip=True))


# -- the verdict -------------------------------------------------------------------------------------------------------


@dataclass
class Case:
    """What an answer is judged against. truth: quad_families.py's; scip: SCIP's answer; points: every point known, of
    all the solvers; again(**how): SCIP at another feasibility tolerance or in a box (scip_answer)."""
    sense: int
    truth: tuple | None
    scip: Answer
    points: list
    again: object
    tol: float = 1e-4

    def allowance(self, value):
        return self.tol * max(1.0, abs(value))

    def better(self, point, value):
        """By how much the point is better than the value."""
        return self.sense * (value - point.objective)

    def refutes(self, point, value):
        return point is not None and point.holds and \
            self.better(point, value) > self.allowance(value) + 10 * math.sqrt(point.miss)

    def refuted(self, value):
        """(the point that shows that `value` is not the optimum, or None; else what is left of a point that is better
        within its miss: IN_BAND when SCIP's best at a tolerance of 1e-9 does not refute it either, else OPEN)"""
        for p in self.points:
            if self.refutes(p, value):
                return p, None
        if not any(p.holds and self.better(p, value) > self.allowance(value) for p in self.points):
            return None, None
        p = self.again(feastol=1e-9).point
        if self.refutes(p, value):
            return p, None
        return None, IN_BAND if p is not None and p.miss <= SHARP else OPEN


def _judge_optimal(case, answer):
    v, p = answer.value, answer.point
    kind, best = case.truth or (None, None)
    if p is None or v is None:
        return WRONG, "OPTIMAL without a point"
    if kind in ("unbounded", "infeasible"):
        return WRONG, f"the model is {kind}"
    miss = f"its point misses {p.where} by {p.miss:.3g}"
    if kind == "optimum":
        worse = case.sense * (v - float(best))
        if worse > case.allowance(float(best)):
            return WRONG, f"worse than the optimum {float(best):.10g} (known)"
        if worse < -case.allowance(float(best)):
            return IN_BAND, f"better than the optimum {float(best):.10g} (known); {miss}"
        return RIGHT, ""
    q, left = case.refuted(v)
    if q:
        return WRONG, f"worse than a point of {q.who} with {q.objective:.10g}, whose largest miss is {q.miss:.2g}"
    if left:
        return left, "a better point " + ("holds within 1e-6 only" if left == IN_BAND else "may exist: not settled")
    st, value = case.scip.status, case.scip.value
    if st == "infeasible" or (st == "optimal" and case.sense * (value - v) > case.allowance(v)):
        said = "infeasible" if st == "infeasible" else f"{value:.10g}"
        worth = math.inf if st == "infeasible" else case.sense * (value - v)
        if p.miss > SHARP or worth <= 10 * math.sqrt(p.miss):
            return IN_BAND, f"SCIP {said}; {miss}"
        return RIGHT, f"SCIP is wrong ({said}): " + (miss if p.miss else "popso's point misses nothing")
    bound = case.scip.bound
    endless = st in NO_OPTIMUM
    if st == "optimal" or (not endless and bound is not None and case.sense * (v - bound) <= case.allowance(v)):
        return RIGHT, ""
    if endless:
        for size in (1e3, 1e5):
            q = case.again(box=size).point
            if case.refutes(q, v):
                return WRONG, f"SCIP has a better point in the box of {size:g}: {q.objective:.10g}"
    return OPEN, f"SCIP {st}; no better point is known"


def _judge_infeasible(case):
    kind = case.truth[0] if case.truth else None
    if kind == "infeasible":
        return RIGHT, ""
    if kind in ("optimum", "unbounded"):
        return WRONG, f"the model has points (known: {kind})"
    points, box = [p for p in case.points if p.holds], {}
    if not points and case.scip.status in NO_OPTIMUM:
        box = {"box": 1e3}
        points = [p for p in (case.again(**box).point,) if p and p.holds]
    if points and min(p.miss for p in points) > SHARP:
        points += [p for p in (case.again(feastol=1e-9, **box).point,) if p and p.holds]
    if points:
        p = min(points, key=lambda p: p.miss)
        what = f"a point of {p.who} with {p.objective:.10g} exists, whose largest miss is {p.miss:.2g}"
        return (WRONG if p.miss <= SHARP else IN_BAND), what
    return (RIGHT, "") if case.scip.status == "infeasible" else (OPEN, f"SCIP {case.scip.status} without a point")


def _judge_unbounded(case):
    kind, best = case.truth or (None, None)
    if kind == "unbounded":
        return RIGHT, ""
    if kind:
        return WRONG, f"the model is {kind} (known)" if best is None else f"the optimum is {float(best):.10g} (known)"
    if case.scip.status == "infeasible":
        return OPEN, "SCIP finds no point"
    small, large = case.again(box=1e3), case.again(box=1e5)
    if small.point and large.point and small.point.holds and large.point.relative <= BAND:
        if case.better(large.point, small.point.objective) > 1:
            return RIGHT, ""
        if small.status == large.status == "optimal":
            return WRONG, f"the optimum in a box of 1e3 and of 1e5 is {large.point.objective:.10g}"
    return OPEN, f"SCIP {case.scip.status}, in the boxes {small.status} and {large.status}"


def _judge_bound(case, answer):
    """The reported bound against the optimum and the points: (WRONG, why) or None."""
    bound = answer.bound
    if bound is None or math.isnan(bound) or answer.status in ("INFEASIBLE", "UNBOUNDED", "INF_OR_UNBD"):
        return None
    beyond = math.inf if math.isinf(bound) else None
    if beyond and case.sense * bound < 0:
        return None
    known = [(float(case.truth[1]), 0.0, "the optimum")] if case.truth and case.truth[0] == "optimum" else \
        [(p.objective, p.miss, f"a point of {p.who} with") for p in case.points if p.holds]
    for value, miss, what in known:
        if (beyond or case.sense * (bound - value)) > case.allowance(value) + 10 * math.sqrt(miss):
            return WRONG, f"the bound {bound:.10g} is beyond {what} {value:.10g}"
    return None


def judge(case, answer):
    """(verdict, why) of popso's answer."""
    st, p = answer.status, answer.point
    if st not in ("OPTIMAL", "INFEASIBLE", "UNBOUNDED", "INF_OR_UNBD", *LIMITS):
        return WRONG, st
    if p is not None and st != "NUMERIC":  # NUMERIC vouches for nothing
        if not p.holds:
            return WRONG, f"its point misses {p.where} by {p.miss:.4g}"
        if answer.value is not None and abs(p.objective - answer.value) > 1e-9 * max(1.0, p.size):
            return WRONG, f"its objective is not its point's ({p.objective!r})"
    if st == "OPTIMAL":
        verdict = _judge_optimal(case, answer)
    elif st == "INFEASIBLE":
        verdict = _judge_infeasible(case)
    elif st == "UNBOUNDED" or (st == "INF_OR_UNBD" and not (case.truth or (None,))[0] == "infeasible"
                               and case.scip.status != "infeasible"):
        verdict = _judge_unbounded(case)
    else:
        verdict = (RIGHT, "") if st == "INF_OR_UNBD" else (LIMIT, "")
    return verdict if verdict[0] == WRONG else (_judge_bound(case, answer) or verdict)


# -- the driver --------------------------------------------------------------------------------------------------------


def add_arguments(ap, kinds, n, tol):
    ap.add_argument("--kind", default="mix", help=f"the kinds to draw in turn, with commas: {', '.join(kinds)} "
                    "(default: mix, all of them)")
    ap.add_argument("--n", type=int, default=n)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--popso", default=str(BENCH.parent / "build" / "popso"))
    ap.add_argument("--popso-args", default="--gap 1e-6")
    ap.add_argument("--arm", action="append", metavar="'NAME=VALUE ...'",
                    help="environment variables for popso; given more than once, every model is solved with each set "
                    "('': none) and SCIP solves it once")
    ap.add_argument("--time-limit", type=float, default=60, help="of a solve, popso's and SCIP's (s, default 60)")
    ap.add_argument("--tol", type=float, default=tol)
    ap.add_argument("--out", help="directory for the models (default: a temporary one)")
    ap.add_argument("--cases", action="store_true", help="a line per case: popso's and SCIP's status and objective")
    ap.add_argument("--records", metavar="FILE", help="a JSON line per case: the truth, the answers, the verdicts")


def run(args, tag, kinds):
    """Draws args.n models from kinds ({name: k -> (LP text, truth, variant)}, k the kind's own count), solves them and
    judges every answer. Returns 1 if one is wrong, else 0."""
    import pyscipopt  # noqa: F401  (missing: say so at once)

    names = list(kinds) if args.kind == "mix" else args.kind.split(",")
    unknown = [name for name in names if name not in kinds]
    if unknown:
        sys.exit(f"no kind {', '.join(unknown)}: there are {', '.join(kinds)}")
    localcap.keep(2)  # (popso_answer: 2 threads)
    out = args.out or tempfile.mkdtemp(prefix=f"{tag}_fuzz_")
    os.makedirs(out, exist_ok=True)
    arms = [(arm.strip(), dict(a.split("=", 1) for a in arm.split())) for arm in args.arm or [""]]
    count = Counter()
    records = open(args.records, "w") if args.records else None
    for k in range(args.n):
        name = names[k % len(names)]
        text, truth, variant = kinds[name](k // len(names))
        path = os.path.join(out, f"{tag}{k}.lp")
        with open(path, "w") as f:
            f.write(text)
        model = read_lp(text)
        again = lru_cache(None)(lambda **how: scip_answer(path, model, args.time_limit, **how))
        # An unbounded model known as such needs no second solver, and SCIP may take its whole limit there.
        scip = Answer("not run") if truth and truth[0] == "unbounded" else again()
        answers = [popso_answer(args.popso, args.popso_args.split(), env, path, model, args.time_limit)
                   for _, env in arms]
        points = [a.point for a in [scip, *answers] if a.point]
        case = Case(model.sense, truth, scip, points, again, args.tol)
        refuted = None
        if truth and truth[0] == "optimum":
            refuted, _ = case.refuted(float(truth[1]))
        elif truth and truth[0] == "infeasible":
            refuted = next((p for p in points if p.holds), None)
        if refuted:  # the tester's own fault, not popso's
            count["", "", "formula"] += 1
            print(f"FORMULA {path} ({name}, {variant}): {truth[0]} {truth[1]} is refuted by a point of {refuted.who} "
                  f"with {refuted.objective!r}, whose largest miss is {refuted.miss:.2g}", flush=True)
        record = dict(case=k, kind=name, variant=variant, truth=truth and [v if v is None else str(v) for v in truth],
                      scip=[scip.status, scip.value], arms=[])
        for (arm, _), answer in zip(arms, answers):
            verdict, why = judge(case, answer)
            count[arm, name, verdict] += 1
            record["arms"].append([arm, answer.status, answer.value, answer.bound, verdict, why])
            told = f" [{arm or 'plain'}]" if len(arms) > 1 else ""
            if args.cases:
                print(f"case {k}{told} popso {answer.status} {answer.value} scip {scip.status} {scip.value}",
                      flush=True)
            if verdict != RIGHT or why:
                print(f"{verdict if verdict == WRONG else '  ' + verdict} {path} ({name}, {variant}){told}: popso "
                      f"{answer.status} {answer.value}, SCIP {scip.status} {scip.value}; {why}", flush=True)
        if records:
            print(json.dumps(record), file=records, flush=True)
    if records:
        records.close()
    for arm, _ in arms:
        for name in [None] + (names if len(names) > 1 else []):
            c = Counter()
            for (a, n, verdict), number in count.items():
                if a == arm and n and name in (None, n):
                    c[verdict] += number
            head = f"  {name}" if name else "all" + (f" [{arm or 'plain'}]" if len(arms) > 1 else "")
            print(f"{head}: {sum(c.values())} models, {c[WRONG]} wrong, {c[IN_BAND]} in band, {c[LIMIT]} at a limit, "
                  f"{c[OPEN]} not decided")
    if count["", "", "formula"]:
        print(f"{count['', '', 'formula']} known optima refuted: a fault of the tester")
    print(f"models in {out}")
    return 1 if any(verdict in (WRONG, "formula") for (_, _, verdict) in count) else 0
