#pragma once
// Row sums in which the continuous columns cancel (MILP_CANCEL_AGG; T-0978, on by default since T-0993): source rows for
// the c-MIR and the cover cuts (cuts/mir.cpp, "cagg"), never rows of the LP. In pg5_34 100 rows sum_k a_ik x_ik >= L_i z_i and 25
// rows sum_i a_ik x_ik <= c_k share 2500 continuous x; their sum is a knapsack over the 100 binaries,
// sum_i L_i z_i <= sum_k c_k, whose covers are most of what the root bound misses. The c-MIR's paths add up a few rows.
//
// Rows are joined where a continuous column lies in exactly two of them, and the column has to cancel: that fixes the
// ratio of the two rows' multipliers, so in a connected set all of them up to one factor. A column that closes a
// cycle with another ratio does not cancel and is left over. Rows whose continuous parts are proportional (the least
// and the largest load of one item) are one node: the multiplier's sign decides which of their sides is used, so the
// sum is always one of rows a x <= ub with a positive multiplier and rows a x >= lb with a negative one. It is valid
// for every point that meets the rows; no integrality is used. Rows of one continuous and one integer column
// (x <= u y) are not joined: they are the variable bounds that a left-over column is replaced by.
//
// The multipliers are exact: the ratio of two coefficients is taken only as the small rational that they stand for
// (2399/100 for 23.99 and 1), so every multiplier is an integer times one power of two. A cancelled column's sum is
// computed exactly; what the rounding of the data in the file leaves of it moves to the right side at the column's
// bound on the valid side, or the sum is not taken. Fixed columns are constants, not continuous columns.

#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// One sum of rows, sum_k val_k x_k <= rhs.
struct CancelAggRow {
  struct Term {
    Index row;
    double mult;  // > 0: row a x <= ub times mult, < 0: a x >= lb times mult
  };
  // How a left-over continuous column was replaced in the reduced row: val x >= val (constant + coef x_y) (y = -1:
  // its own bound, constant).
  struct Subst {
    Index col, y;
    double val, constant, coef;
  };
  std::vector<Term> rows;
  // The columns left (integer ones and continuous ones that did not cancel), ascending, and per column its largest
  // term, the scale of the sum's rounding.
  std::vector<Index> idx;
  std::vector<double> val, scale;
  // The rows' sides times their multipliers, plus shift: the part of residues of the model's data (a column whose terms
  // cancel but for their rounding in the file), replaced by v x >= v (the column's bound).
  double rhs = 0.0, shift = 0.0;
  Index cancelled = 0;  // continuous columns whose terms cancel, exactly or but for a residue
  // The same row over the integer columns only: each left-over continuous column replaced by its bound, or its variable
  // upper bound where it needs one and has it. This is the row that the test for a redundant sum reads.
  std::vector<Subst> subst;
  std::vector<Index> red_idx;
  std::vector<double> red_val;
  double red_rhs = 0.0;
};

struct CancelAggRows {
  std::vector<CancelAggRow> rows;
  Index components = 0;  // connected sets of two or more nodes
  Index joined = 0;      // columns that cancel by the multipliers' choice
  Index clashes = 0;     // columns in two nodes that do not cancel (a cycle with another ratio)
  Index inexact = 0;     // columns in two nodes whose ratio is no small rational: not joined
  // Sums not taken: a side that no row has, a left-over column without the bound it needs, multipliers too far apart or
  // not exact, more nonzeros than the limit, fewer than two integer columns or nothing cancelled, redundant.
  Index no_side = 0, no_bound = 0, bad_mult = 0, too_long = 0, too_few = 0, redundant = 0;
  long long work = 0;  // matrix entries touched
};

// The source rows of the problem; at most max_nnz nonzeros each.
CancelAggRows detect_cancel_agg(const MipProblem& p, Index max_nnz = 10000);

// Unless MILP_CANCEL_AGG=0; set_cancel_agg(mode): a test's override, 0 or 1, -1 the environment.
bool cancel_agg_enabled();
void set_cancel_agg(int mode);

// What the switch did (statistics of the whole process, every cut loop and thread, sub-MIPs included): the detections
// and those with a source row; over these the connected sets, the source rows, the rows added up in them and the
// columns cancelled; the cuts made from them, those in a cut loop's last LP; the work of the detections and of the
// separation, and the separators stopped after rounds without a cut. solve() prints what one solve added. Without a source row the
// search is the one without the switch.
struct CancelAggCounts {
  long long calls = 0, fired = 0, components = 0, sources = 0, rows = 0, cancelled = 0;
  long long cuts = 0, kept = 0, detect_work = 0, sepa_work = 0, stopped = 0;
};
CancelAggCounts cancel_agg_counts();
void add_cancel_agg_counts(const CancelAggCounts& c);

}  // namespace milp
