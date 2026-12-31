#pragma once
// MILP_COL_UNIT (T-0762; 3 by default since T-0938, 0: off; read per solve): a continuous column whose entries are all
// tiny is brought to ordinary units before presolve, by an exact power of two. 2 (T-0768) takes in two classes that 1
// leaves alone, and 3 (T-0782) the columns that one just above 2's limit keeps from it; both below. Quadratic models have
// a switch of their own, MILP_COL_UNIT_QUAD (T-0770), at the end.
//
// Example (T-0759's m131): x in [0, 5.8e17] with entries and cost of about 2^-56. An amount in grams where the rows
// count in thousands of tons looks like this. The numbers are exact, but the column then meets one absolute tolerance
// after the other: its cost is below the dual tolerance (the column is never priced), its entries are below the ratio
// test's 1e-9, presolve leaves it in a row of its own for an entry below 1e-7, and flagged as an implied integer it
// enters a cut whose rounding forgets its fraction. Answers were wrong with the status OPTIMAL. With x = 2^56 x' the
// column is an ordinary one, and none of these places needs to know.
//
// Which columns: continuous, every entry below 2^-20 of its row's largest, the largest below 1; it is brought to [1, 2).
// The threshold is relative because a model that is small throughout has no tiny column: an absolute one (1e-7) would
// enlarge its continuous columns and so make its integers the tiny ones. It also cures half as many of T-0694's lost
// optima (T-0762: of 58 models not right, 6 against 12). Left alone: a quadratic or nonlinear problem, whole, and the
// caller's list (columns of indicators, SOS sets, semi-continuous types and products).
//
// 2 takes in as well
// - rows that hold only tiny columns. 2^-45 s1 - 2^-45 s2 >= 48 says nothing about the unit of s1 and s2: each is as
//   large as the other, and by the rule above each keeps the other from being scaled. Such a row (every entry below
//   2^-20) has no say if all its columns are candidates; their other rows decide. One ordinary column of that size in it
//   (an integer, or one that another row calls ordinary) keeps all of them. Columns that only meet in such rows are
//   scaled if one of them is tiny in a row of another kind, or if such a row has a side of 1 or more: 48 above takes a
//   start of 2^50. So a model with every column in a tiny unit is scaled as well (transport_medium_1 at 2^-45: OPTIMAL
//   720536 for 219809 without it). With sides below 1 only, nothing says that the unit is not the model's own.
// - the columns of indicator constraints and SOS sets and semi-continuous ones. The model is scaled before its
//   reformulation (reformulate.hpp), which then derives its big-M values and auxiliary rows in ordinary units. Scaled
//   after it, as 1 would have to, the column would have left its unit in them: indsched_tiny_1 with s1 and s2 in units
//   of 2^-45 has no bound below the reformulation's limit, so each constraint gets a slack and an implication, and the
//   node LPs meet the entries 2.8e-14 as they are: the ratio test finds no entering column (below 1e-9), the ray's
//   check calls their part of it noise (below 1e-13), and the node with the optimum is closed as infeasible. An
//   indicator constraint's row counts as one with an entry of 1, its slack's. The weights of a set only order it and
//   stay.
//
// 3 is 2 with two limits for its two questions. Which columns may be scaled, and which rows are tiny: below 2^-10.
// What says that a unit is foreign: an entry below 2^-20 of its row's largest, or a row below 2^-20 with a side of 1
// or more, as before. With 2^-20 for both, a column at 2^-19.7 of one row is an ordinary one, and through the tiny
// rows that it is in it keeps columns at 2^-28 to 2^-49 from being scaled: limit20 (tests/data/regression/t0782_*,
// 2 columns, 2 rows, no integer) answers OPTIMAL -11.846 for -12.027 at 0, 1 and 2. Of 16,300 random models of
// T-0768's review ten were wrong and two NUMERIC at 2 for this reason (T-0774), and none at 3. The evidence does not
// move: where no entry is below 2^-20 of its row's largest and no row below 2^-20 asks for values beyond 2^20, nothing
// is scaled. 2^-15 for the first limit was as safe, and cured half as many of the random models with entries in all
// ratios. 3 does not scale every column that 2 does: one at 2^-11 of a tiny row is not of the row's size at 3, so the
// row's side and its other columns are no evidence for it (3 of 40,000 such models, right at both).
//
// The rows are not scaled: their tolerance is the user's, 1e-6 in the units of the row.
//
// The step is done once, on the problem built from the user's model (after MILP_OBJ_SHIFT, which judges the columns in
// the user's units; with 2 and logical constraints on that model itself), so a solve without presolve has it as well.
// Points and starts cross in to_scaled / to_model. Sub-MIPs and restarts work on the scaled problem and make no scaling
// of their own.
//
// What keeps it safe. Entries, cost and bounds are multiplied or divided by a power of two, and a column where one of
// them would not stay exact is left as it is: the scaled problem is the same one. Its tolerance is not: 1e-6 on x' is
// 2^56 times that on x. So a point's x' within the tolerance of its bound is put on the bound, and the caller checks
// the point in the user's units, rows included, and solves again without the scaling if it fails there. With 2 it first
// takes the LP's point for the same integers, which does not use the tolerances up: the unscaled problem is the one
// whose answers are wrong (of 2000 small schedules 22 came to this, and 17 of them ended INFEASIBLE). For the same reason
// an answer of the solve without the scaling claims no better bound than the scaled search proved (T-0783). And a column
// is only scaled if its box stays at least 1 wide, so that the tolerances on x' are small against what x can do.
//
// MILP_COL_UNIT_QUAD (T-0770; 2 by default since T-1304, 1 from T-1016 on, 0: off; read per solve) does the same for models
// with a quadratic objective or quadratic constraints, which MILP_COL_UNIT leaves alone, whole. The default needs that of
// MILP_QP_SUBST beside it (quad_subst.hpp, T-1013). Without that the convex QPLIB_8515, OPTIMAL at node 0 in 0.05 s with
// the switch at 0, has no solution at the time limit, so T-1012 took back the default that T-0798 had made (it was in no
// release). Its objective is convex only on the rows: 8001 columns have a cross term and no square. In their small unit the
// convexity test takes the cross terms for rounding errors, in an ordinary one it sees them, and the model goes to the
// spatial search. MILP_COL_UNIT and MILP_COL_UNIT_QUAD are independent: the second does not touch a model without
// quadratic terms, and the MILPs that a quadratic route builds from its model are MILP_COL_UNIT's. Q_ij goes with s_i s_j,
// exact as well. lsq_small_1 with 73 columns in units of 2^-30: OPTIMAL 328.82 for 20.61 without it. The conic method
// equilibrates the columns, and the entry 1 of a column's bound row is the largest that a tiny column has: it is taken for
// an ordinary one, its reduced cost stays under the dual tolerance, and the method ends where the column happens to be. The
// MIQP search, the barrier and the outer approximation have fixed tolerances of their own. The model is scaled once, before
// any of these routes.
// The rule is that of MILP_COL_UNIT=2, but for
// - squares. v x^2 counts as an entry sqrt|v|, which is what it scales like: in its row for a constraint, in one further
//   row for the objective. So a column with tiny entries and an ordinary square is an ordinary column. If all squares of
//   the objective are tiny, it has no say, like a row of tiny columns, and it is evidence of a tiny unit if a square is
//   small beside the cost of its column.
// - a further evidence of a tiny unit, for any column: its largest entry is worth 1 or more at one of its bounds. With 2
//   it takes a side of 1 or more. A column left tiny beside scaled ones is worse here than a model left as it is: the
//   spatial search called such a nonconvex model infeasible.
// - products of two columns. Both stay if their product would get larger than 2^12 and than 2^12 times the terms beside
//   it: it is in the model's own unit then. This is for nonconvex models: in a convex one the squares bound the products.
// - columns that have only a cost or products, as the qualities in a pooling model (2 leaves a column without entries to
//   presolve, which the nonconvex route does not have). The size is the largest of these, the other column of a product
//   in its new unit, and the column is tiny if that is below 2^-12 and it is worth 1 at a bound.
// - the threshold, 2^-12 for 2^-20. These routes go wrong earlier: of about 580 random convex QPs with columns in units
//   of 2^-15 to 2^-19, 120 are not right without scaling, 118 with 2^-20, 45 with 2^-16 and none with 2^-12 or 2^-8.
// - the step, which is smaller where the box would get less than 1 wide or the cost larger than the model's largest (and
//   than 1). 2 leaves the column out for the box and does not look at the cost. The conic method measures every reduced
//   cost by the largest cost, so one enlarged cost would take the accuracy of all others.
// - a point that fails in the user's units: the model is solved again without the scaling at once, and that answer keeps
//   its own bound. Where that solve is refused (logical constraints whose big-M is finite only in the scaled columns: 14 of
//   957 random models with SOS sets, indicators or semi-continuous columns), ends NUMERIC or has no point, the scaled answer
//   stands as far as it is proven (T-0785): the choices of its point are kept, the rest is solved once more with exact
//   zeros, and a point that holds in the user's units is returned with the scaled search's bound.
//
// MILP_COL_UNIT_QUAD=2 (T-1010; the default) changes one size in that rule. At 1 a product v x y counts as an entry
// sqrt|v| of its row, as a square does. That is its size if x and y share a unit. If y is an ordinary column (an integer,
// or one that its own entries call ordinary) and x is not, v x y is worth to x what a linear term v x is, and at 2 it
// counts as |v| (where that is less). Example, x in units of 2^-21 beside an integer y: the objective's product 2^-21 x y
// counted as 2^-10.5, above the threshold, so the objective was an ordinary row, x (2^-20.2 by its square) one of its
// columns, and x stayed in its unit. There the convexity test (check_convexity), whose tolerances are relative to the
// matrix's largest entry, takes the terms -2^-42 x^2 and -2^-19 x y of a nonconvex row for rounding errors beside 2 y^2,
// though they are worth 25 and 100 at the bounds, and tangents of the "convex" row cut off the optimum (nonconvex fuzz
// 555107-640: OPTIMAL -14.5456 for the maximum -14.5335). The test's tolerances stay as they are: QPLIB_8515 needs them.

#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_COL_UNIT: 0, 1, 2 or 3 (unset or a larger number too).
int column_units_mode();
bool column_units_enabled();  // not 0
int quadratic_units_level();     // MILP_COL_UNIT_QUAD: 0, 1 (any other number too) or 2 (unset too)
bool quadratic_units_enabled();  // not 0

struct ColumnUnits {
  struct Col {
    Index j;
    double s;             // a power of two: x_j = s x'_j
    double lb, ub, cost;  // before the scaling
    bool semi = false;    // semi-continuous: 0 is a value of its own, whatever the bounds
  };
  std::vector<Col> cols;  // empty: nothing was scaled

  bool active() const { return !cols.empty(); }
  // x of the model's columns into those of the scaled problem p, and back. Exact but for a value beyond its bound by no
  // more than the tolerance (1e-6 of x'): it goes to the bound. NaN ("not given" in a start) stays NaN. Without p: the
  // bounds are those of `cols`.
  void to_scaled(std::vector<double>& x, const MipProblem& p) const;
  void to_scaled(std::vector<double>& x) const;
  void to_model(std::vector<double>& x) const;
  // Reduced costs of the scaled problem into the model's.
  void costs_to_model(std::vector<double>& d) const;
  // p with the scaling, and as it was before. p may have other bounds than when the scales were chosen (undo() of the
  // objective shift in between).
  void apply(MipProblem& p) const;
  void undo(MipProblem& p) const;
};

// Scales p's columns by the rule above (whether or not the switch is on). keep: columns to leave alone (1); empty: none;
// those beyond its size are left alone. mode: the value of MILP_COL_UNIT whose rule it is, 1 to 3.
ColumnUnits scale_tiny_columns(MipProblem& p, const std::vector<char>& keep, const Logger& log, int mode = 1);

// The same for a model with logical constraints, before its reformulation (mode 2 or 3). Writes the scaled model to
// *scaled if a column is scaled. A model with quadratic terms is left alone.
ColumnUnits scale_tiny_columns(const Model& m, Model* scaled, const Logger& log, int mode = 2);

// The same by the rule of MILP_COL_UNIT_QUAD, for a model with quadratic terms; one without is left alone.
ColumnUnits scale_quadratic_columns(const Model& m, Model* scaled, const Logger& log);

// Over every solve of the process: problems with a scaled column, their scaled columns, and the points that held in the
// scaled problem but not in the user's units (solved again without the scaling). quadratic: those of MILP_COL_UNIT_QUAD,
// else those of MILP_COL_UNIT.
struct ColumnUnitCounts {
  long long problems = 0, columns = 0, again = 0;
};
ColumnUnitCounts column_unit_counts(bool quadratic = false);
void count_column_unit_again(bool quadratic = false);

}  // namespace milp
