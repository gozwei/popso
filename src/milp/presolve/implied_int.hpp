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

// Flags per column (1 = implied integer; integer columns are 0). Columns already flagged in
// p.implied_int count as implied integers. bound_tol: a finite bound within this distance of an
// integer counts as integral for the dual rule (the caller snaps it). The dual rule is skipped
// when `dual` is false, for quadratic objectives and with logical implications.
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
