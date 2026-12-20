"""The verdict on an answer against its reference, one rule for every solver (popso's runs in run.py, HiGHS's and SCIP's
in reference.py and the tables made from them):

  right     agrees with the reference (or there is none, and the point is verified)
  in band   better than the reference beyond the tolerance asked, with a point that is feasible in the model whose rows
            and bounds are relaxed by 1e-6, the integers exact (why = tolerance-point). Such a point says that the model
            is sensitive to the feasibility tolerance (or that the reference is not optimal), not that the solver lost
            a solution: no WRONG, but never silent (the summaries name it).
  WRONG     everything else. why: lost (a claim worse than the reference, or no solution where one is known),
            infeasible-point (the point fails the verifier), misprint (the printed objective is not the point's own),
            beyond-band (better than the reference, and the point passes the verifier but not the band's check: the
            verifier takes integers within 1e-6), not-infeasible (a verified point where the reference says
            infeasible), no-point (OPTIMAL without a solution), bound (the reported bound is beyond a known solution:
            bound_beyond), gap (OPTIMAL with the requested gap open, gap_open, and no reference that
            proves the answer: where one does, the answer is right and the record's gap_open names the open gap).

A NUMERIC run whose point fails the verifier has no verdict, as one without a point: the status vouches for no answer, so
the point is a hint (run.py's record names its miss, numeric_point_off, and the summaries count it; T-0710). At every
other status, the limits' too, the run does vouch for its point: WRONG. So is a NUMERIC run whose point holds but is
beyond the band, or whose reported bound is beyond a known solution.

A run that left nothing to judge is an error, not a verdict: no .sol, one without a status of the contract, a value, an
objective or a bound that is not finite, a verifier that failed (run.py; a pair with one is invalid, ab.py).

A point's violations are kept three ways (run.py's records). The verdict is the absolute one's (abs_viol, since T-0686):
each bound and each linear row to the 1e-6 that popso states, whatever the size of its side. The relative one (max_viol,
feasible_rel: the miss over max(1, |side|), what decided before) still decides for HiGHS's and SCIP's points in
reference.py. The band's (band) is as strict as the absolute one with the integers rounded first, so the rows must
hold with them exact (an integer 1e-6 off times a big coefficient is no tolerance point). A row may miss the 1e-6 by
4 ulp of its largest term more (rounding at the row's size). A row's miss is taken in exact arithmetic wherever the
rounding of its products in doubles could decide (since T-0685).

Both arms of a comparison are judged by one version of these rules (JUDGE, in the results' meta): a stored arm judged
by an older one is judged again, or run again.
"""
import math
from fractions import Fraction

RIGHT = "right"
IN_BAND = "in band"
TOLERANCE_POINT = "tolerance-point"

JUDGE = "T-0710"  # the last change of the rules

BAND = 1e-6
ULPS = 4
PRINTED = 5e-10  # popso prints its bound with ten digits (%.10g): at most this off, relative


def _miss(cols, vals, quad, lo, hi, x, tol=BAND):
    """How far a row's activity is outside [lo, hi] beyond its rounding allowance (<= 0: inside), to be compared with
    tol. In doubles only where they prove the row within tol, else exactly: fsum adds without error, but the products it
    adds are rounded (T-0685: 24 products of 1e10, each off by less than an ulp, hid a miss of 1.07e-5)."""
    terms = [(v, x[j]) for j, v in zip(cols, vals)] + [(c * x[a], x[b]) for (a, b), c in quad.items()]
    prods = [a * b for a, b in terms]
    try:
        act = math.fsum(prods)
    except (OverflowError, ValueError):  # beyond the doubles, or inf - inf
        return math.inf
    miss = max(lo - act, act - hi)
    # A product is off by at most 2^-53 of its size (a quadratic one by twice that), the sum by 2^-53 of its own;
    # 2^-51 of the sizes' sum covers them and the rounding of this bound.
    if miss + 2.0**-51 * sum(map(abs, prods)) < tol:
        return miss
    if not math.isfinite(miss):
        return miss
    exact = sum((Fraction(v) * Fraction(x[j]) for j, v in zip(cols, vals)), Fraction(0))
    exact += sum((Fraction(c) * Fraction(x[a]) * Fraction(x[b]) for (a, b), c in quad.items()), Fraction(0))
    miss = max(([Fraction(lo) - exact] if math.isfinite(lo) else [])
               + ([exact - Fraction(hi)] if math.isfinite(hi) else []))
    return float(miss - ULPS * Fraction(math.ulp(max(map(abs, prods), default=0.0))))


def band_check(m, values):
    """Is the point {name: value} in the band of model m (lib/mps.py)? {"ok", "objective" (with the integers rounded),
    "why" (the first miss, "" when ok)}."""
    from . import mps  # here: mps is not needed to read stored verdicts

    x = [float(values.get(n, 0.0)) for n in m.col_names]
    if not all(map(math.isfinite, x)):
        return {"ok": False, "objective": None, "why": "a value is not finite"}
    for j, is_int in enumerate(m.is_int):
        if is_int:
            if abs(x[j] - round(x[j])) > BAND:
                return {"ok": False, "objective": None, "why": f"{m.col_names[j]} = {x[j]} is not integral"}
            x[j] = float(round(x[j]))
    z = mps.objective(m, x)

    def no(why):
        return {"ok": False, "objective": z, "why": why + " (integers exact)"}
    for j, v in enumerate(x):
        if m.semi[j] and abs(v) <= BAND:
            continue
        tol = 0.0 if m.is_int[j] else Fraction(BAND)
        lo, hi = m.lb[j], m.ub[j]
        if (math.isfinite(lo) and Fraction(lo) - Fraction(v) > tol) or \
                (math.isfinite(hi) and Fraction(v) - Fraction(hi) > tol):
            return no(f"{m.col_names[j]} = {v} misses its bounds [{lo}, {hi}] by more than {float(tol):g}")
    for i, name in enumerate(m.row_names):
        d = _miss(m.row_cols[i], m.row_vals[i], m.qrows.get(i, {}), m.row_lo[i], m.row_hi[i], x)
        if d > BAND:
            return no(f"row {name} misses by {d:.4g}")
    for name, b, val, lo, hi, cols, vals in m.indicators:
        if abs(x[b] - val) < 0.5 and _miss(cols, vals, {}, lo, hi, x) > BAND:
            return no(f"indicator {name} misses by more than {BAND:g}")
    for name, t, cols, weights in m.sos:
        nz = [k for k, (_, j) in enumerate(sorted(zip(weights, cols))) if abs(x[j]) > BAND]
        if nz and (len(nz) > t or nz[-1] - nz[0] >= t):
            return no(f"SOS{t} {name} is not met")
    return {"ok": True, "objective": z, "why": ""}


def better(sense, a, b, tol):
    """True if objective a is strictly better than b beyond relative tol (sense 1: minimize, -1: maximize)."""
    return sense * (b - a) > tol * max(1.0, abs(b))


def bound_beyond(sense, bound, z, tol):
    """Is a reported bound refuted by a solution of objective z: no solution is better than the bound, so in the
    minimization's sense it is at most z. The allowance is tol relative (as for objectives), and what printing the bound
    takes away. An infinite bound on the far side says that there is no solution; one on the near side says nothing."""
    if math.isinf(bound):
        return sense * bound > 0
    return sense * (bound - z) > tol * max(1.0, abs(z)) + PRINTED * abs(bound)


def gap_open(bound, z, gap):
    """Is the gap that an OPTIMAL claims closed still open: |z - bound| beyond the relative gap asked (absolute below an
    objective of 1, as every tolerance here) and what printing the bound takes away."""
    return math.isinf(bound) or abs(z - bound) > gap * max(1.0, abs(z)) + PRINTED * abs(bound)


def in_band(sense, obj, ref, tol, band):
    """Is an answer with objective obj, better than the reference ref beyond tol, in band? `band`: its point's
    band_check (None: not checked, e.g. a stored result from before it). The point with its integers rounded must be
    as good as the answer says."""
    return bool(band and band["ok"] and better(sense, obj, ref, tol)
                and not better(sense, obj, band["objective"], tol))
