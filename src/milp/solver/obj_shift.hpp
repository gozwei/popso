#pragma once
// MILP_OBJ_SHIFT (T-0450; on since T-0455, 0: off; read per solve): columns whose objective terms cancel against the
// objective's constant are moved next to 0, so that presolve and the search compute the objective at its own size.
//
// Example (scaled fuzz, tight_row 1077002 #1422): x in [-176597181.59, -176597180.59] costs 28015 a unit and the
// constant is +4.9e12; the optimum is 242.3038. In doubles one ulp of 4.9e12 is 1e-3, so every objective and bound of
// the search is a multiple of about that. With x = -176597181 + x' the constant is 251 and x' is in [-0.59, 0.41].
//
// The step is done once, on the problem built from the user's model, before presolve, so a solve without presolve has
// it as well. Points and starts cross between the two problems' columns in ObjectiveShift::to_shifted / to_model.
// Sub-MIPs and restarts work on the shifted problem and make no shift of their own: a linear model has its one chance
// at the top. The solves nested in the quadratic routes and the stages of several objectives are solves of their own
// and have theirs. MILP_DEBUG_OBJ_SHIFT=1 prints a line for each chance, the nested solves' too.
//
// Which columns: cost c != 0; bounds [l, u] narrow against m, the bound nearer 0 (u - l <= 1e-3 |m|), so that c x is
// c m to three digits at every point; |c m| at least 1e10, where an ulp of it passes the 1e-6 of the tolerances. All
// of them or none: the constant with their terms added has to be at most 1e-3 of the largest of the numbers added.
//
// What keeps it safe (the warning is T-0137: a column moved by 4.5e7, and the reduced model had no point that meets its
// rows exactly, by 1.5e-8). s is an integer near m, so an integer column stays one and the new bounds are exact. A
// row's side moved by a s is computed error-free and rounded once, and s is the integer nearest m (up to 500 away) with
// which no side is rounded by more than 1e-9; without one there is no shift. Neither is there with a row in which the
// columns' own spacing at s adds up to more than 5e-7, as x = s + x' rounds to it. The caller checks the returned point
// against the original rows as well and solves again without the shift if it fails there.

#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_OBJ_SHIFT.
bool objective_shift_enabled();

struct ObjectiveShift {
  std::vector<std::pair<Index, double>> cols;  // (j, s): x_j = s + x'_j; empty: nothing was shifted

  bool active() const { return !cols.empty(); }
  // x of the model's columns into the shifted problem's. NaN ("not given" in a start) stays NaN.
  void to_shifted(std::vector<double>& x) const;
  // And back. x = s + x' rounds, and half an ulp of each column at once can cost the objective more than an ulp of its
  // largest term (tight_row 1077003 #4284: 3.4e-5 in two columns, against an ulp of 3.1e-5). So some columns go to the
  // double on the other side of the exact value, while that brings the objective nearer the shifted point's.
  // `nearest`: none do.
  void to_model(std::vector<double>& x, bool nearest = false) const;
  // p as it was before the shift.
  void undo(MipProblem& p) const;

  struct ColBounds {
    Index j;
    double lb, ub, cost;
  };
  struct RowSides {
    Index i;
    double lb, ub;
  };
  std::vector<ColBounds> col_bounds;  // before the shift, of the shifted columns (as in cols)
  std::vector<RowSides> row_sides;    // and of the rows they are in
  double offset = 0.0;
};

// Shifts p's columns by the rule above (whether or not the switch is on). p.A and p.cost do not change.
ObjectiveShift shift_objective(MipProblem& p, const Logger& log);

}  // namespace milp
