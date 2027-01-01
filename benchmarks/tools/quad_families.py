"""Families of small quadratic models for the random testers qc_fuzz.py and nc_fuzz.py: plain models as people write
them, of the kinds on which v0.26.0 gave wrong answers that the testers' older kinds did not find (T-1334).

  above     the objective is one variable above a small quadratic form (min z, z >= form), alone or in linear rows too:
            least squares over integers (enumerated), a convex form beside rows on products of two columns
  eqprod    equations between products: a small portfolio with w1 w2 = c w3 w4, a product equal to a product or to a
            number, whole-numbered ones (enumerated)
  switched  cones switched by a binary (x^2 <= k t b), most of them beside products; bounded ones with their optimum by
            a formula, unbounded and infeasible ones too; one in five without the switches (x^2 <= k t)
  open      columns without bounds: factors without an upper bound, free columns

KINDS maps each name to a function (rng, k) -> (LP text, truth, variant). truth is what is known without a solver:
("optimum", the value as a fraction), ("unbounded", None), ("infeasible", None), ("bounded", None) where an optimum or
infeasibility is all that is possible, or None. Every coefficient is a short decimal, so a model reads as it is meant.
"""

from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction as F

BOUNDED, UNBOUNDED, INFEASIBLE = ("bounded", None), ("unbounded", None), ("infeasible", None)


def term(c, a, b=None):
    s = "+" if c >= 0 else "-"
    c = abs(c)
    if b is None:
        return f" {s} {c:.6g} {a}"
    if a == b:
        return f" {s} {c:.6g} {a}^2"
    return f" {s} {c:.6g} {a} * {b}"


def bracket(t):
    t = t.strip()
    return " " + (t[2:] if t.startswith("+ ") else t)


def random_products(rng, k, open_bounds=False):
    """nc_fuzz.py's first kind (`random`): few columns, random products and squares, coefficients of one digit."""
    n = rng.randint(2, 6)
    names = [f"x{j}" for j in range(n)]
    kind = [rng.choice("CCCIB") for _ in range(n)]

    def quad_terms(count):
        S = {}
        for _ in range(count):
            a, b = rng.randrange(n), rng.randrange(n)
            a, b = min(a, b), max(a, b)
            S[(a, b)] = S.get((a, b), 0) + rng.choice([-3, -2, -1, 1, 2, 3])
        return {key: v for key, v in S.items() if v}

    lines = [rng.choice(["Minimize", "Maximize"]), " obj:" + "".join(term(rng.randint(-5, 5), nm) for nm in names)]
    if k % 3:
        S = quad_terms(rng.randint(1, 4))
        if S:
            lines[1] += " + [" + bracket("".join(term(2 * v, names[a], names[b]) for (a, b), v in S.items())) + " ] / 2"
    lines.append("Subject To")
    for r in range(rng.randint(0, 3)):
        S = quad_terms(rng.randint(1, 4))
        if not S:
            continue
        lin = "".join(term(rng.randint(-3, 3), nm) for nm in names if rng.random() < 0.4)
        quad = " + [" + bracket("".join(term(v, names[a], names[b]) for (a, b), v in S.items())) + " ]"
        rhs = rng.randint(-10, 30)
        op = rng.choice(["<=", "<=", ">=", ">=", "="])
        lines.append(f" q{r}: 0 {names[0]}{lin}{quad} {op} {rhs}")
    for r in range(rng.randint(0, 3)):
        lines.append(f" l{r}: " + "".join(term(rng.randint(-4, 4), nm) for nm in names) + f" <= {rng.randint(0, 20)}")
    lines.append("Bounds")
    for j in range(n):
        if kind[j] == "B":
            continue
        lo = rng.choice([-5, -3, 0, 0, 1])
        hi = lo + rng.choice([1, 2, 4, 6, 10])
        u = rng.random()
        if open_bounds and u < 0.08:
            lines.append(f" {names[j]} free")
        elif open_bounds and u < 0.25:
            lines.append(f" {names[j]} >= {lo}")
        else:
            lines.append(f" {lo} <= {names[j]} <= {hi}")
    ints = [names[j] for j in range(n) if kind[j] == "I"]
    bins = [names[j] for j in range(n) if kind[j] == "B"]
    if ints:
        lines += ["General", " " + " ".join(ints)]
    if bins:
        lines += ["Binary", " " + " ".join(bins)]
    lines.append("End")
    return "\n".join(lines) + "\n"


def num(v):
    """A fraction as the exact decimal it is."""
    s = f"{float(v):.10f}".rstrip("0").rstrip(".")
    if F(s) != v:
        raise ValueError(f"{v} is no short decimal")
    return "0" if s == "-0" else s


def _terms(terms):
    out = " ".join(f"{'-' if c < 0 else '+'} {num(abs(c))} {name}" for name, c in terms if c)
    return out[2:] if out.startswith("+ ") else out


def _squares(quad, scale=1):  # {(u, v): c} as terms
    return [(f"{u} ^2" if u == v else f"{u} * {v}", c * scale) for (u, v), c in quad.items()]


class Lp:
    """An LP file in the making. Linear parts are lists of (column, coefficient), quadratic ones {(u, v): c}: c u v."""

    def __init__(self):
        self.cost, self.quad, self.rows, self.bounds, self.ints, self.bins = [], {}, [], [], [], []

    def row(self, linear, quad, sense, side):
        parts = [_terms(linear)] + ([f"[ {_terms(_squares(quad))} ]"] if quad else [])
        self.rows.append(f" r{len(self.rows)}: {' + '.join(p for p in parts if p)} {sense} {num(side)}")

    def box(self, name, lo, hi):  # None: no bound on that side
        if lo is None and hi is None:
            self.bounds.append(f" {name} free")
        elif hi is None:
            self.bounds.append(f" {name} >= {num(lo)}")
        else:
            self.bounds.append(f" {'-inf' if lo is None else num(lo)} <= {name} <= {num(hi)}")

    def text(self):
        parts = [_terms(self.cost)] + ([f"[ {_terms(_squares(self.quad, 2))} ] / 2"] if self.quad else [])
        lines = ["Minimize", " obj: " + " + ".join(p for p in parts if p), "Subject To", *self.rows, "Bounds",
                 *self.bounds]
        for title, names in (("Generals", self.ints), ("Binaries", self.bins)):
            if names:
                lines += [title, " " + " ".join(names)]
        return "\n".join(lines + ["End", ""])


def _pick(rng, table):  # ((weight, function), ...)
    return rng.choices([f for _, f in table], [w for w, _ in table])[0]


def _convex(rng, names):
    """A positive definite form with plain coefficients."""
    quad = {(v, v): F(rng.choice([5, 10, 15, 20, 25, 30, 50, 100, 200]), 100) for v in names}
    if len(names) > 1 and rng.random() < .3:
        u, v = sorted(rng.sample(names, 2))
        quad[u, v] = min(quad[u, u], quad[v, v]) * rng.choice([-1, 1])  # c^2 <= a b < 4 a b
    return quad


# -- above: one variable above a quadratic form ------------------------------------------------------------------------


def _square_sum(rng, x, at):
    """A sum of squares (a x - b)^2 as (quadratic, linear, constant); at: a point where it is 0, or None."""
    quad, linear, const = {}, {v: F(0) for v in x}, F(0)
    for _ in range(rng.randint(len(x), len(x) + 3)):
        a = [rng.randint(-3, 3) for _ in x]
        b = F(rng.choice([rng.randint(-60, 60) * 5, rng.randint(-60, 60) * 10, rng.randint(-24, 24) * 25]), 100)
        while at:  # a in halves, b whole: tangents at whole points are whole, the values there are quarters
            a = [F(rng.randint(-6, 6), 2) for _ in x]
            b = sum(i * j for i, j in zip(a, at))
            if b.denominator == 1:
                break
        for i, j in itertools.combinations_with_replacement(range(len(x)), 2):
            quad[x[i], x[j]] = quad.get((x[i], x[j]), 0) + a[i] * a[j] * (1 if i == j else 2)
        for i, v in enumerate(x):
            linear[v] -= 2 * a[i] * b
        const += b * b
    scale = 1 if at else rng.choice([1, 1, F(1, 2), F(1, 10)])  # the row in other units
    return {k: v * scale for k, v in quad.items()}, {k: v * scale for k, v in linear.items()}, const * scale


def _value(part, point):
    quad, linear, const = part
    return const + sum(c * point[u] * point[v] for (u, v), c in quad.items()) \
        + sum(c * point[v] for v, c in linear.items())


def _least_squares(rng, k):
    """Least squares over 2 to 4 integers: one row, two rows (the larger counts), or one row and z in a linear row."""
    way = rng.choice(["one", "two", "side", "side", "over"])
    n = rng.choice([2, 3, 4, 4])
    x = [f"x{j}" for j in range(n)]
    lo, hi = rng.choice([(-2, 3), (0, 4), (-3, 3), (-1, 2)])
    # Half of them have a real point of value 0 inside the box: the tangent there is z >= 0.
    at = [lo + F(rng.randint(1, 4 * (hi - lo) - 1), 4) for _ in x] if rng.random() < .5 else None
    parts = [_square_sum(rng, x, at) for _ in range(2 if way == "two" else 1)]
    m = Lp()
    for quad, linear, const in parts:
        m.row([("z", F(-1))] + list(linear.items()), quad, "<=", -const)
    for v in x:
        m.box(v, lo, hi)
    if rng.random() < .4:
        m.box("z", None, None)
    m.ints += x
    step = side = bonus = 0
    m.cost = [("z", 1)]
    if way == "side":  # z >= step i - side, i an integer with a bonus
        step, side = rng.choice([1, 2, 3]), rng.randint(0, 12)
        bonus = max(0, step + rng.choice([-1, 0, 0, 1]))
        m.row([("z", 1), ("i", -step)], {}, ">=", -side)
        m.box("i", 0, 4)
        m.ints.append("i")
        m.cost.append(("i", -bonus))
    if way == "over":  # t >= z, and t is what costs
        m.row([("t", 1), ("z", -1)], {}, ">=", 0)
        m.cost = [("t", 1)]
        if rng.random() < .5:
            m.box("t", None, None)
    best = None
    for point in itertools.product(range(lo, hi + 1), repeat=n):
        z = max(_value(p, dict(zip(x, point))) for p in parts)  # squares: z's default bound 0 never binds
        if way == "side":
            z = min(max(z, step * i - side) - bonus * i for i in range(5))
        best = z if best is None else min(best, z)
    return m.text(), ("optimum", best), f"lsq-{way}"


def _form_beside_products(rng, k):
    """z above a convex form of 2 to 4 columns, 1 or 2 rows on a product of two of them; z in a linear row at times."""
    n = rng.choice([2, 2, 3, 4])
    x = [f"x{j}" for j in range(n)]
    hi = rng.choice([2, 3, 3, 5, 10])
    m = Lp()
    linear = [(rng.choice(x), F(rng.choice([-10, 10, 20, 30]), 100))] if rng.random() < .33 else []
    form, objective = _convex(rng, x), rng.random() < .25
    if objective:  # the form in the objective itself
        m.cost, m.quad = linear, form
    else:
        m.cost = [("z", rng.choice([1, 1, 1, 2]))]
        m.row([("z", -1)] + linear, form, "<=", 0)
        if rng.random() < .4:
            m.box("z", None, None)
        if rng.random() < .3:
            step = rng.choice([1, 2])
            m.row([("z", 1), ("i", -step)], {}, ">=", -rng.randint(0, 4))
            m.box("i", 0, 4)
            m.ints.append("i")
            m.cost.append(("i", -F(rng.choice([1, 2, 4]), 4)))
    for _ in range(rng.choice([1, 1, 2]) if n > 2 else 1):
        u, v = sorted(rng.sample(x, 2))
        m.row([], {(u, v): 1}, rng.choice(["<=", "<=", ">="]), F(rng.choice([25, 50, 75, 100, 150, 200]), 100))
    m.row([(v, 1) for v in x], {}, ">=", F(rng.choice([10, 15, 20, 25, 30]), 10))
    if rng.random() < .3:
        u, v = rng.sample(x, 2)
        m.row([(u, 1), (v, -1)], {}, "<=", F(rng.choice([0, 5, 10]), 10))
    for v in x:
        m.box(v, 0, hi)
    return m.text(), BOUNDED, "form-objective" if objective else "form"


def above(rng, k):
    return _pick(rng, ((2, _least_squares), (3, _form_beside_products)))(rng, k)


# -- eqprod: equations between products --------------------------------------------------------------------------------


def _portfolio(rng, k):
    """The least risk of a portfolio of few names, with one equation between two products of shares."""
    n = rng.choice([4, 4, 5, 6])
    w, y = [f"w{j}" for j in range(n)], [f"y{j}" for j in range(n)]
    f = [[rng.randint(-10, 20) for _ in range(2)] for _ in w]
    risk = {}
    for i, j in itertools.combinations_with_replacement(range(n), 2):
        c = F(sum(a * b for a, b in zip(f[i], f[j])), 100)
        risk[w[i], w[j]] = c + F(rng.randint(5, 200), 100) if i == j else 2 * c
    m = Lp()
    objective = rng.random() < .3
    if objective:
        m.quad = risk
    else:
        m.cost = [("v", 1)]
        m.row([("v", -1)], risk, "<=", 0)
    a, b, c, d = rng.sample(w, 4)
    m.row([], {tuple(sorted((a, b))): 1, tuple(sorted((c, d))): -rng.choice([1, 1, 2])}, "=", 0)
    m.row([(v, 1) for v in w], {}, "=", 1)
    m.row([(v, 1) for v in y], {}, "<=", rng.choice([2, 3, 3, 4]))
    for share, name in zip(w, y):
        m.row([(share, 1), (name, -1)], {}, "<=", 0)
    if rng.random() < .6:
        gain = [rng.randint(1, 12) for _ in w]
        m.row(list(zip(w, gain)), {}, ">=", F(rng.randint(10, max(gain) * 8), 10))
    if rng.random() < .3:
        for share, name in zip(w, y):
            m.row([(share, 1), (name, F(-1, 10))], {}, ">=", 0)
    for v in w:
        m.box(v, 0, 1)
    m.bins += y
    return m.text(), BOUNDED, "portfolio"


def _split(rng, k):
    """u v = c p q (or u v + p q = r) in continuous columns, with a linear cost and rows on sums."""
    x = ["u", "v", "p", "q"]
    m = Lp()
    if rng.random() < .6:
        m.row([], {("u", "v"): 1, ("p", "q"): -rng.choice([1, 2, 3])}, "=", F(rng.choice([0, 0, 0, 5, 10, 25]), 10))
    else:
        m.row([], {("u", "v"): 1, ("p", "q"): 1}, "=", F(rng.choice([15, 25, 35, 50, 75]), 10))
    m.cost = [(v, rng.choice([1, 1, 2, 3])) for v in x]
    for a, b in (("u", "p"), ("v", "q")):
        m.row([(a, 1), (b, rng.choice([1, 1, -1]))], {}, ">=", F(rng.choice([5, 10, 15, 20, 25]), 10))
    if rng.random() < .5:  # one factor near an integer count
        m.row([("u", 1), ("i", -rng.choice([1, 2]))], {}, ">=", rng.choice([-2, -1, 0, 1]))
        m.row([("i", 1), ("q", 1)], {}, ">=", rng.choice([1, 2, 3]))
        m.box("i", 0, 5)
        m.ints.append("i")
        m.cost.append(("i", rng.choice([0, 1])))
    for v in x:
        m.box(v, 0, rng.choice([None, None, 3, 5, 10]))
    return m.text(), BOUNDED, "split"


def _whole(rng, k):
    """a b = c d + r in integers of a small box, z above a convex form of them (enumerated)."""
    x = ["a", "b", "c", "d"]
    lo, hi = rng.choice([(0, 4), (1, 5), (0, 5)])
    times, rest, least = rng.choice([1, 1, 2]), rng.choice([0, 0, 0, 1, 2]), rng.randint(2, 3 * hi)
    form = _convex(rng, x)
    linear = {v: F(rng.choice([-3, -2, -1, 0, 0, 1, 2]), 4) for v in x}
    m = Lp()
    m.cost = [("z", 1)]
    m.row([("z", -1)] + list(linear.items()), form, "<=", 0)
    m.row([], {("a", "b"): 1, ("c", "d"): -times}, "=", rest)
    m.row([(v, 1) for v in x], {}, ">=", least)
    m.box("z", None, None)
    for v in x:
        m.box(v, lo, hi)
    m.ints += x
    best = None
    for point in itertools.product(range(lo, hi + 1), repeat=4):
        a, b, c, d = point
        if a * b == times * c * d + rest and sum(point) >= least:
            z = _value((form, linear, 0), dict(zip(x, point)))
            best = z if best is None else min(best, z)
    return m.text(), INFEASIBLE if best is None else ("optimum", best), "whole"


def eqprod(rng, k):
    return _pick(rng, ((3, _portfolio), (1, _split), (1, _whole)))(rng, k)


# -- switched: cones switched by a binary ------------------------------------------------------------------------------
# A model is a sum of blocks that share only the binaries, so for each choice of them the optimum is a sum of formulas:
#   cone     sum a x^2 <= k t b, cost q t - c x + f b: at b = 1 per x the minimum of (q a / k) x^2 - c x over x's bounds
#            (free, one-sided or integer), -k c^2 / (4 q a) where it is free; at b = 0 nothing
#   product  u v <= r (or r + s b) in a box, cost -(d u + e v): convex along u v = r, so at an end of it (u integer:
#            enumerated); or the product in the cost, g u v + d u + e v: at a corner of the box
#   trap     u y <= r, 1 <= u <= 2, y >= 0 without an upper bound, cost -y: -r (without the product no end)
# Unbounded by one more block: line (two columns up a linear row), curve (a cone whose t is free of cost), up (t itself
# pays), zero (cost -y with u y <= r: at u = 0), rise (z <= u y, cost -z: at u > 0), step (integer columns).
# Infeasible: u v >= r beside u + v <= s < 2 sqrt(r).


def _cone(rng, m, i, switched, cost=None):
    """Adds cone i to the model; its least cost at b = 1 without the fixed cost (None: falls without end). cost: t's
    cost where it is not a positive one."""
    k = F(rng.choice([1, 2, 5, 10, 20, 50, 100]))
    q = F(rng.choice([1, 1, 1, 2, 4])) / rng.choice([1, 1, 2]) if cost is None else cost
    quad, best = {}, F(0)
    for j in range(rng.choice([1, 1, 2, 3])):
        x, a = f"x{i}_{j}", F(rng.choice([1, 1, 2, 4]))
        c = F(rng.choice([1, 2, 3, 4, 6, 8]), 4) * rng.choice([1, -1])
        kind = "free" if cost == 0 and j == 0 else rng.choice(["free", "free", "free", "up", "down", "int"])
        lo = F(rng.choice([0, -5])) if kind == "up" else None
        hi = F(rng.choice([0, 5])) if kind == "down" else None
        quad[x, x] = a
        m.cost.append((x, -c))
        m.box(x, lo, hi)
        if kind == "int":
            m.ints.append(x)
        if q > 0:
            s = q * a / k
            at = c / (2 * s)
            if lo is not None:
                at = max(at, lo)
            if hi is not None:
                at = min(at, hi)
            best += min(s * v * v - c * v for v in ((F(math.floor(at)), F(math.ceil(at))) if kind == "int" else (at,)))
    m.cost.append((f"t{i}", q))
    m.box(f"t{i}", 0, None)
    if switched:
        quad[f"t{i}", f"b{i}"] = -k
        m.row([], quad, "<=", 0)
        m.bins.append(f"b{i}")
    else:
        m.row([(f"t{i}", -k)], quad, "<=", 0)
    return best if q > 0 else None


def _product(rng, m, j, binaries):
    """Adds product j to the model; its least cost as a function of the binaries."""
    U, V = F(rng.choice([1, 2, 5])), F(rng.choice([1, 1, 3]))
    u, v = f"u{j}", f"v{j}"
    m.box(u, 0, U)
    m.box(v, 0, V)
    d, e = F(rng.randint(1, 8), 4), F(rng.randint(1, 8), 4)
    whole = U > 1 and rng.random() < .3
    if whole:
        m.ints.append(u)
    if rng.random() < .3:
        g = F(rng.choice([-3, -2, -1, 1, 2, 3]))
        d, e = d * rng.choice([1, -1]), e * rng.choice([1, -1])
        m.cost += [(u, d), (v, e)]
        m.quad[u, v] = g
        best = min(d * a + e * b + g * a * b for a in (F(0), U) for b in (F(0), V))
        return lambda bs: best
    side = U * V * F(rng.choice([1, 2, 3]), 4)
    m.cost += [(u, -d), (v, -e)]
    b, more = None, F(0)
    if binaries and rng.random() < .4:
        b, more = rng.randrange(binaries), side * F(rng.choice([1, 2]), 4)
    m.row([(f"b{b}", -more)] if more else [], {(u, v): 1}, "<=", side)

    def least(bs):
        r = side + (more if more and bs[b] else 0)
        if whole:
            return min(-(d * a + e * min(V, r / a if a else V)) for a in map(F, range(int(U) + 1)))
        return min(-(d * U + e * min(V, r / U)), -(d * min(U, r / V) + e * V))
    return least


def _add_way(rng, m, way, cones, switched):
    """Adds the block that makes the model what `way` says; what it adds to the optimum."""
    if way == "trap":
        r = F(rng.randint(2, 20))
        m.cost.append(("y", -1))
        m.box("u", 1, 2)
        m.box("y", 0, None)
        m.row([], {("u", "y"): 1}, "<=", r)
        return -r
    if way in ("line", "step"):
        whole = way == "step"
        m.cost += [("y", -1), ("z", F(1, 4 if whole else 2))]
        m.box("y", 0, None)
        m.box("z", 0, None)
        if whole:
            m.ints += ["y", "z"]
        rise = (rng.choice([2, 3]), -rng.choice([1, 2])) if whole else (1, -1)
        m.row(list(zip("yz", rise)), {}, "<=", rng.randint(0, 9))
    if way == "curve":
        _cone(rng, m, cones, switched, F(0))
    if way == "up":
        _cone(rng, m, cones, switched, F(-1, rng.choice([1, 2, 4])))
    if way in ("zero", "rise"):
        m.box("u", 0, rng.choice([1, 2]))
        m.box("y", 0, None)
        if way == "zero":
            m.cost.append(("y", -1))
            m.row([], {("u", "y"): 1}, "<=", rng.randint(1, 9))
        else:
            m.cost.append(("z", -1))
            m.box("z", 0, None)
            m.row([("z", 1)], {("u", "y"): -1}, "<=", 0)
    if way == "cross":
        s = F(rng.choice([2, 4, 6]))
        m.cost.append(("u", 1))
        m.box("u", 0, s)
        m.box("y", 0, s)
        m.row([("u", 1), ("y", 1)], {}, "<=", s)
        m.row([], {("u", "y"): 1}, ">=", s * s / 4 * F(rng.choice([11, 12, 15]), 10))
    return F(0)


def switched(rng, k):
    way = rng.choices(["", "trap", "line", "curve", "up", "zero", "rise", "step", "cross"],
                      [15, 3, 1, 2, 1, 1, 1, 1, 3])[0]
    on = rng.random() < .8
    m = Lp()
    cones = rng.choice([1, 1, 2, 3, 4])
    gains = [_cone(rng, m, i, on) for i in range(cones)]
    # Fixed costs near the gain, on either side of it, so that the switches are a choice.
    fixed = [F(round(4 * float(-g) * rng.choice([.2, .5, .8, 1.2, 2]) + rng.randint(0, 4)), 4) if on else F(0)
             for g in gains]
    m.cost += [(f"b{i}", f) for i, f in enumerate(fixed) if f]
    most = cones
    if on and cones > 1 and rng.random() < .5:
        most = rng.randint(1, cones - 1)
        m.row([(f"b{i}", 1) for i in range(cones)], {}, "<=", most)
    products = rng.choice([0, 1, 1, 1, 2, 3])
    parts = [_product(rng, m, j, cones if on else 0) for j in range(products)]
    extra = _add_way(rng, m, way, cones, on)
    alone = not products and way not in ("trap", "zero", "rise", "cross")  # no product beside the cones
    variant = f"{'switched' if on else 'plain'}-{way or 'cone'}{'-alone' if alone else ''}"
    if way == "cross":
        return m.text(), INFEASIBLE, variant
    if way not in ("", "trap"):
        return m.text(), UNBOUNDED, variant
    best = min(extra + sum(g + f for g, f, b in zip(gains, fixed, bs) if b) + sum(p(bs) for p in parts)
               for bs in (itertools.product((0, 1), repeat=cones) if on else [(1,) * cones]) if sum(bs) <= most)
    return m.text(), ("optimum", best), variant


# -- open: columns without bounds --------------------------------------------------------------------------------------


def _open_factors(rng, k):
    """Whole costs on factors most of which have no upper bound, product rows, integers in linear rows with them."""
    n = rng.choice([2, 2, 3])
    x, i = [f"x{j}" for j in range(n)], [f"i{j}" for j in range(n)]
    m = Lp()
    for u, v in zip(x, x[1:]):
        m.row([], {(u, v): 1}, rng.choice(["=", "=", ">="]), F(rng.choice([5, 15, 25, 35, 50, 75, 110]), 10))
    for u, v in zip(x, i):
        m.row([(u, 1), (v, rng.choice([-1, 1, -2]))], {}, ">=", rng.choice([-4, -3, -2, -2, -1, -1, 0, 0, 1, 2]))
    if rng.random() < .4:
        m.row([(v, 1) for v in i], {}, ">=", rng.randint(1, 4))
    m.cost = [(v, rng.choice([1, 1, 2, 3])) for v in x] + [(v, rng.choice([0, 1])) for v in i]
    for v in x:
        if rng.random() < .3:
            m.box(v, 0, rng.choice([10, 20]))
    for v in i:
        m.box(v, 0, 5)
    m.ints += i
    return m.text(), BOUNDED, "factors"


def _open_objective(rng, k):
    """Products of columns without upper bounds in the objective, a cover row, rows on differences."""
    n = rng.randint(3, 6)
    x = [f"x{j}" for j in range(n)]
    m = Lp()
    m.quad = {p: rng.randint(1, 3) for p in rng.sample(list(itertools.combinations(x, 2)), rng.randint(1, 3))}
    m.row([(v, 1) for v in x], {}, ">=", F(rng.randint(2, 9), 4))
    for u, v in itertools.permutations(x, 2):
        if rng.random() < .8:
            m.row([(u, rng.choice([1, 2])), (v, -1)], {}, "<=", F(rng.randint(0, 5), 4))
    return m.text(), BOUNDED, "objective"


def _open_random(rng, k):
    """The random kind with some columns free or without an upper bound."""
    return random_products(rng, k, True), None, "random"


def open_columns(rng, k):
    return _pick(rng, ((5, _open_factors), (1, _open_objective), (4, _open_random)))(rng, k)


KINDS = {"above": above, "eqprod": eqprod, "switched": switched, "open": open_columns}


def kinds(tag, seed):
    """KINDS as {name: k -> (LP text, truth, variant)}, each model with a random stream of its own."""
    return {name: lambda k, name=name: KINDS[name](random.Random(f"{tag}-{seed}-{name}-{k}"), k) for name in KINDS}
