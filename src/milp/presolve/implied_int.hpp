#pragma once
// Implied-integer detection (continuous columns whose integrality comes for free).
//
// Rules, iterated to a fixed point (columns are added one at a time, each justified by integer
// columns, integrally fixed columns and columns found before it):
//   - primal: an equation sum a_k x_k = b in which x_j is the only column that is neither integer nor
//     implied integer, with every a_k / a_j and b / a_j integral: x_j is integral whenever the others are.
//   - dual (optional): x_j has integral (or infinite) bounds and, in every row of x_j, the other columns
//     are (implied) integer with integral a_k / a_j and the finite sides integral multiples of a_j. For
//     fixed values of the others, x_j's feasible set is then an interval with integral end points, so any
//     feasible point can move x_j to an integral end point without worsening the (linear) objective.
// Because a dual column's rows contain only columns found before it, the rules compose: some optimal
// solution has every implied integer integral (SCIP's / HiGHS's implied integer detection).

#include <limits>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct ImpliedIntStats {
  Index primal = 0, dual = 0;  // newly detected columns by rule
  Index far = 0;               // of those, left unflagged by mark_implied_integers: distance beyond max_frac
  Index row_far = 0;           // flags dropped by mark_implied_integers: rounding them moves a row beyond row_tol
};

// MILP_NO_IMPLINT=1 (off by default; an ablation, T-0968): the detection finds nothing, in presolve, for the objective
// in the search, in sub-MIPs and restarts, and input flags are dropped too: every continuous column is treated as
// continuous everywhere. (MILP_PRESOLVE_OFF=implint leaves out presolve's detection only; the search then detects for
// the objective.) Read on every call.
bool implied_int_off();

// MILP_IMPLINT_QUAD (T-1328; on by default since T-1389, 0: off): the dual rules leave out the columns of
// nonlinear_columns. Those rules say "x_j's rows leave an interval with integral ends", and read p.A for it. A quadratic
// row is in p.quad_rows and a product in p.bilinear, with only the solver's own valid rows for them (tangents, McCormick
// rows) in p.A:
//   min z, z >= 0.1 u^2 + 0.15 v^2, u v <= 0.5, u + v >= 1.5: z's one row in p.A is the tangent at 0, z >= 0, so z was
//   "integral", the search closed every node that could not improve by a whole unit, and 0.3375 was OPTIMAL for 0.1375;
//   min x + y, x y = 2.5 (a product column in p.A, x and y in rows with integers): 3.5 for 3.1623;
//   min x y, linear rows, no upper bounds: the product column's one McCormick row is w >= 0;
//   min (a - b)^2 / 100, a and b sums of binaries, by the outer approximation (MILP_MIQP_OA=1, and at defaults the MIQP
//   race with two threads or more): the objective is a quadratic row then, whose column has cost 1 and tangents only.
// The other columns keep the rule: moving such a column onto an integer moves no quadratic row and no product. The primal
// rule stays for all: an equation of p.A holds at every feasible point, whatever else the point has to satisfy. The
// switch only takes flags away; without one a column is continuous, as it is in the model. Read on every call.
bool implied_int_quad();
// Per column, 1 where it stands in a quadratic row (its linear part too) or in a product, as the product or a factor.
// Empty for a problem without either (MipProblem::nonlinear).
std::vector<char> nonlinear_columns(const MipProblem& p);

// What the detection did in this process, sub-MIPs and restarts included (statistics; solve() prints one solve's
// share): the calls that found a column and the columns they found (one column counts once a call; before
// mark_implied_integers drops any), and the cuts built with an implied integer column's integrality: Gomory cuts (a
// nonbasic column, or a logical that is integral through one) and c-MIR cuts (tableau and mcf ones included). With
// no column found, MILP_NO_IMPLINT=1 leaves the solve as it is.
struct ImpliedIntCounts {
  long long calls = 0, cols = 0, gomory = 0, mir = 0;
};
ImpliedIntCounts implied_int_counts();
void count_implied_int_gomory();
void count_implied_int_mir();

// Flags per column (1 = implied integer; integer columns are 0). Columns already flagged in
// p.implied_int count as implied integers. bound_tol: a finite bound within this distance of an
// integer counts as integral for the dual rule (the caller snaps it). The dual rule is skipped
// when `dual` is false, for quadratic objectives and with logical implications, and, unless MILP_IMPLINT_QUAD=0 (above),
// for the columns of quadratic rows and products.
// one_sided (1: on, 0: off, -1: MILP_IMPLINT_ONESIDED, default off): the one-sided dual rule. x_j with cost >= 0
// and an integral (or no) lower bound, such that every row side bounding it from below has only integer-like
// other columns, integral a_k / a_j and an integral side / a_j: any feasible point can lower x_j to its bound or
// to the first such side, an integer, without leaving a row or worsening the objective; the sides bounding it
// from above put no condition (net12: z >= b1 + b2 + b3 - 1 with z in capacity rows next to other z).
// Likewise upwards for cost <= 0.
// fracs (optional): per column, a bound on its distance from an integer at the point the rules put it, given
// integral integers: 0 for integer and integrally fixed columns; for a flagged column the fractions the
// detection lets through (sides / a_j; each ratio's fraction times its column's range; each integral ratio times
// an earlier implied integer's own bound; a bound's fraction for the dual rules); an input flag's
// p.implied_frac; infinite for the other columns. Flagged columns' costs times these bound the objective's
// distance from an integer.
std::vector<char> detect_implied_integers(const MipProblem& p, bool dual = true, double bound_tol = 1e-9,
                                          ImpliedIntStats* stats = nullptr, int one_sided = -1,
                                          std::vector<double>* fracs = nullptr);

// Detects implied integers of p (keeping its existing flags), rounds their finite bounds to integers
// (snapping bounds within 1e-6 of an integer; a flag whose rounded bounds would cross is dropped)
// and stores the flags in p.implied_int and their distance bounds (fracs above) in p.implied_frac.
// A newly detected column whose distance bound exceeds max_frac is not flagged (T-0138; infinite: as before).
// row_tol (T-0375; infinite: off, the default): a flag whose column, put on its integer, can move one of its rows
// by more than row_tol is dropped. Row i moves by at most the sum over its flagged columns of |a_ij| times their
// distance bound (fracs above); every flag with a nonzero distance in a row whose sum exceeds row_tol is dropped,
// input flags as well (see the definition).
// Returns the number of flagged columns.
Index mark_implied_integers(MipProblem& p, bool dual = true, ImpliedIntStats* stats = nullptr,
                            double max_frac = 1e-9, double row_tol = std::numeric_limits<double>::infinity());

}  // namespace milp
