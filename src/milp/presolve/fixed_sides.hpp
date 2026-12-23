#pragma once
// MILP_FIXED_SIDE_EXACT (T-0683; read per solve; 2 by default since T-0830, 0 the old behaviour): what fixed columns
// contribute to a row's side, with its rounding error known.
//
// A column with lb = ub = v moves the sides of its rows by a v. Summed in plain doubles, each product and each
// difference is rounded at the size of the terms, and where the terms cancel that rounding is all that is left:
// 12 pairs (10 + 2^-30) X - 10737427841 Y with X = 1073742784 and Y = 1 sum to 1.0729e-5 exactly and to 0 in doubles,
// so "sum - Z <= 0" was -Z <= 0 to the solver and a binary Z = 0 its answer, where the row holds with Z = 1 only
// (case C of the review of 2026-12-18; wrong since v0.7.1 or earlier, with and without presolve).
//
// Two places, both with the switch on only:
// - fold_fixed_columns, once per solve, on the problem built from the user's model, before presolve and the search:
//   the rows that the fixed columns' rounding can reach lose those columns' entries, and their sides move by the exact
//   sum. Everything after it (the LPs, propagation, the heuristics, the checks of a point, a user's start) then reads a
//   row without the large terms, with or without presolve. The sides moved by a v, and the LP may return such a column
//   within the bound tolerance of v only; the row with its entries back reads that value. So the answer gets v again
//   (restore_values); one that then misses a row is compared with a solve without the fold, and so is INFEASIBLE: the
//   row with its entries may hold within the tolerance where the folded one does not (solve_plain).
// - PresolveWork::fix_col, for the columns that presolve fixes, in every presolve (a restart's, the sub-MIPs'): the
//   exact side is followed from fixing to fixing, and the stored side goes to it when they are more than
//   kFixedSideError apart. A row whose fixed columns round like that loses them before a step judges its activity
//   (fix_rounding_columns). The tolerance the row carries for those fixings (2 eps of the largest number, each) is
//   replaced by the error that is left once it exceeds kFixedSideCarry. For a continuous column 2 eps |a v| of it stays:
//   its value v is a bound that a row gave, rounded itself, and the exact side at v is not the row's at the true value
//   (substitution 1077001 #621: feasible with 1.2e-10 of room in a column at 6.6e7, and INFEASIBLE without it). For the
//   same reason a side goes in only by what exceeds that part.
//
// "Exact" reads every coefficient, side and value as the double it is. The nearest double to the exact side is stored;
// an inequality's side goes to the double outside it where the nearest one is more than kFixedSideError inside, so no
// point of the exact row is cut off by more than that. An equation keeps one side. Where nothing is large enough to
// round by kFixedSideError the problem is the same, bit for bit, as with the switch off.
//
// MILP_FIXED_SIDE_EXACT=2 (T-0724): the same, with kFixedSideError times the least |a| of the row's unfixed columns in
// its place where that is less (fixed_side_error). An error e of the side moves a column of coefficient a by e / a. Fixed
// terms near 5e6 left an equation 9.4e-10 off, under 1e-9, so value 1 lets it stand; a column of coefficient -5.7e-6 took
// that as 1.6e-4: OPTIMAL -16.9972 for -17, on a model of 2 rows and 6 columns (T-0720's sub-14376), and INFEASIBLE
// on others. A row may qualify once its fixed terms are about 1e7 times that coefficient (the rounding of one is 1.1e-16
// of it).
// The limit on the terms' size (FixedPart::rounds) is scaled alike, so a row whose fixed terms are 4.5e8 times that
// coefficient qualifies whether or not their own sum rounds: presolve takes them from the side one by one, which is
// another sum. Four terms of up to 5.8e7, whose own sum is exact, left an equation 7.5e-9 off that way; fix_col's record
// excused it as a continuous column's rounded value (FixedSides::own), and a column of coefficient 7.6e-6 made it
// -50.9993 for -51 (t0724_sub10434). The carried rounding that settle_fixed_sides replaces is not scaled: up to
// kFixedSideCarry it cuts no point off and lets a row be missed by less than the tolerance.
//
// Not covered: the terms of columns that are not fixed, columns that the tree fixes, and the quadratic routes.

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_FIXED_SIDE_EXACT: 0 (off), 1, or 2 (and more): the error scaled by the row's coefficients. Not set: 2 (the
// default since T-0830).
int fixed_side_exact_level();
inline bool fixed_side_exact_enabled() { return fixed_side_exact_level() > 0; }

constexpr double kFixedSideError = 1e-9;  // a side this near its exact value stays: a thousandth of the tolerance
constexpr double kFixedSideCarry = 1e-7;  // a row's carried rounding worth replacing: a tenth of the tolerance

// Value 2's error of a side: `least` is the least |a| of the row's unfixed columns (kInf: it has none).
inline double fixed_side_error(double least) { return kFixedSideError * std::min(1.0, least); }

// The fixed columns' terms of one row: their sum by Dot2 (exact_dot.hpp), and what the plain sum loses.
struct FixedPart {
  double hi = 0.0, lo = 0.0;
  double abs_sum = 0.0;   // sum |a v|
  double rounding = 0.0;  // the magnitudes of the products' and the additions' rounding errors, summed
  Index count = 0;

  void add(double a, double v) {
    const double p = a * v;
    const double s = hi + p;
    rounding += std::abs(std::fma(a, v, -p)) + std::abs(exact::two_sum_err(hi, p, s));
    exact::dot2_add(hi, lo, a, v);
    abs_sum += std::abs(p);
    ++count;
  }
  // Whether they round by more than `error` in all (`total`: with the sides' own), or are so large that a sum with the
  // row's other terms, or one in another order, may: kFixedSideCarry, scaled as `error` is to kFixedSideError. (A sum
  // that overflowed compares false in both.)
  bool rounds(double total, double error) const {
    return total > error ||
           std::numeric_limits<double>::epsilon() * abs_sum > kFixedSideCarry * (error / kFixedSideError);
  }
};

// The double to store for an inequality's side whose exact value is s + r, r known to within `slack`: the nearest one,
// or the next one outward (down for a lower side) if that is more than `error` inside the exact side.
inline double stored_side(double s, double r, double slack, bool lower, double error) {
  if (slack > 0.1 * error) r += lower ? -slack : slack;  // else far below what is looked at
  const double t = s + r;
  const double miss = exact::two_sum_err(s, r, t);  // s + r - t
  if (lower ? miss < -error : miss > error) return std::nextafter(t, lower ? -kInf : kInf);
  return t;
}

// Whether a side that moves from `from` to `to` counts as changed by more than 1e-9 of it (the counters below).
inline bool side_changed_rel(double from, double to) { return std::abs(to - from) > 1e-9 * std::max(1.0, std::abs(to)); }

// Rows the switch changed, over the whole process: those folded and those of every presolve, the sub-MIPs' and a
// restart's included. All of them zero over a solve: the switch changed nothing in it. Counts only.
struct FixedSideCounts {
  long long folded = 0, folded_rel = 0;  // rows folded; of them with a side more than 1e-9 relative from the plain one
  long long moved = 0, moved_rel = 0;    // rows with a side moved after a fixing (once per presolve); the same
  long long carries = 0;                 // rows whose carried rounding was replaced (once per presolve)
  long long early = 0;                   // rows whose columns were fixed before a step read them (once per presolve)
  long long scaled = 0;  // value 2: rows of these that value 1 leaves, or gives other sides (a fold, or once per
                         // presolve). Zero over a solve: the solve is value 1's
};
FixedSideCounts fixed_side_counts();
void add_fixed_side_counts(const FixedSideCounts& c);

// What fold_fixed_columns did to a problem.
struct FixedColumnFold {
  struct RowSides {
    Index i;
    double lb, ub;  // before
  };
  std::vector<RowSides> rows;  // the rows folded; empty: the problem did not change
  std::vector<Index> cols;     // the fixed columns that lost an entry

  bool active() const { return !rows.empty(); }
  // p as it was before: A is its matrix then.
  void undo(MipProblem& p, const SparseMatrix& A) const;
  // x, a point of the folded problem, for p as it was before: `cols` at their values, unless x misses p by more (exact
  // sums) with them there. Whether x changed. An LP left a column fixed at -3 at -3.0000003, and its term in a folded
  // row, of coefficient -6.0e5, put that row 0.18 off (scaled_random 6832003 #5164).
  bool restore_values(const MipProblem& p, std::vector<double>& x) const;
  // Reduced costs d of the folded problem p, whose rows have the duals y, made those of its rows with the matrix A:
  // the terms of the entries that were folded.
  void complete_reduced_costs(const MipProblem& p, const SparseMatrix& A, const std::vector<double>& y,
                              std::vector<double>& d) const;
};

// Folds p's fixed columns into the sides of the rows where their terms round by more than kFixedSideError in all, or
// are so large (eps sum |a v| > kFixedSideCarry) that a sum with the row's other terms may. Those rows lose the fixed
// columns' entries; the columns stay. Whether or not the switch is on; at its value 2 with fixed_side_error in place of
// kFixedSideError and kFixedSideCarry scaled alike. count = false: neither counted nor logged.
FixedColumnFold fold_fixed_columns(MipProblem& p, const Logger& log, bool count = true);
// Whether fold_fixed_columns would fold a row of p.
bool fixed_columns_round(const MipProblem& p);

}  // namespace milp
