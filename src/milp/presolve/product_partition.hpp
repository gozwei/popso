#pragma once
// MILP_PRODUCT_PARTITION (T-1050; 0: off; 1: the group rows; 2: the pair rows too; 3, the default since T-1317: only the
// equations of exact groups): rows that hold at every integral point of the model and that its LP misses, where a model has
// the products of one column with all members of an exactly-one row.
//
// A partition is a row  sum_i z_i = 1  over binaries (any common coefficient equal to the side). A column y is linked to
// the base x >= 0 by z where rows of the model prove
//   (low)   z = 1  ->  y >= x        c x - c y + M z <= M, y >= 0
//   (zero)  z = 0  ->  y  = 0        a y + sum_j a_j v_j <= M z, a > 0, y >= 0, a_j > 0, v_j >= 0
//   (up)    y <= x, or z = 1 -> y <= x: a y + sum_j a_j v_j <= M x with M <= a; or c y - c x + M z <= M
// With all three, y is the product x z at every integral point. A group is a base and a partition with a link (low) for
// EVERY member. Then:
//   all three for every member   sum_i y_i  = x   (the member with z = 1 has y = x, the others are 0)
//   (low) alone for some         sum_i y_i >= x   (the member with z = 1 has y >= x, the others are at least 0; not at 3)
//   pair (level 2)               y + y' <= z      for exact products y = x z and y' = x' z, and a row  x + x' <= 1
// No bound x <= 1 is asked for: the proofs do not use one, and neos-4300652-rahue has it only by its other rows.
// The second form is what a model has that writes only the side of a product that its cost asks for, as
// linearize_binary_products (solver.cpp) does.
// Level 3 (T-1299) adds the first form only. The one-sided rows cost two quadratic models 1.4 times the Work (T-1050); the
// equations alone end neos-4300652-rahue. A model without a (zero) row is left before its links are made.
//
// The rows are added and nothing is taken away: every row, bound, cost and integrality of the model stays, and with them
// every other use of its columns. So the points of the model are the points of the result, and no postsolve is needed.
// Coefficients and sides are compared to the bit; an at-most-one row (no member may be chosen), a row within 1e-9 of a
// partition and a group with a member short are no groups. A partition written as two rows (sum_i z_i <= 1 and >= 1) is
// not read as one: groups are missed there, none is wrong.
//
// The tolerance: a point that a solver takes as feasible has z = 1 - 1e-6 and rows missed by 1e-6, and the group row cuts
// off what that allows beside the products.
//   (low)   y = x - 1e-6 (M + 1) / c. Links are read only up to M / c = max_ratio and from c = min_coef on, so this is at
//           most 2e-3 away.
//   (zero)  y = 1e-6 (M + 1) / a at z = 1e-6. Levels 1 and 2 have no limit on M / a or a: with M / a = 1e6 a member
//           that is not chosen may have y = 1, and the equation takes it away. No integral point is lost, but one within the
//           tolerance may have had a better objective: with and without the rows a solver may report different optima.
//           Level 3 reads the side under the limits of the links (M / a <= max_ratio, a >= min_coef): at most 2e-3 away.
//   (up)    y = x + 1e-6 / a from a row a y <= M x. Level 3 asks for a >= min_coef here too: at most 1e-3 away.
//
// solver.cpp asks for it in the first presolve of a solve (Presolver::run), before any reduction: a presolve substitutes
// and merges products away.

#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct ProductPartitionOptions {
  bool pairs = false;         // level 2
  bool exact_only = false;    // level 3: the equations of exact groups only (pairs is then left off)
  double min_coef = 1e-3;     // the smallest coefficient of a link or a partition; exact_only: and of (zero) and (up)
  double max_ratio = 1e3;     // the largest M / c of a link; exact_only: and M / a of (zero)
  // Entries added: at most max(min_fill, max_fill * nnz); over it nothing is added, so that no order of the input decides
  // which groups get their row. The products' own rows have at least three entries a product, and it is in one group row
  // for each partition of its factors.
  long long min_fill = 1000;
  double max_fill = 1.0;
  // Pairs (link, partition of its member) looked at: at most max(min_pairs, pairs_factor * nnz), else nothing is done.
  long long min_pairs = 1LL << 20;
  long long pairs_factor = 4;
  // MILP_DEBUG_PRODUCT_PARTITION, for the control of the exact tests only (tests/test_product_partition.cpp): a step of
  // the proof left out. 1: an at-most-one row counts as a partition; 2: a group may be one member short; 3: every group
  // gets the equation (exact_only: every group that is left); 4: a pair needs no row x + x' <= 1, only one over both bases.
  int broken = 0;
};

struct ProductPartitionResult {
  // Shape: nonlinear, or implications kept out of the rows. Rows: no partition, or no row that could be a link.
  enum class Reject : char { None, Shape, Rows } reject = Reject::None;
  Index partitions = 0;
  long long links = 0;        // (base, member, product) with the side (low)
  long long scaled = 0;       // rows that would be links but for min_coef and max_ratio
  long long groups = 0;       // complete: a link for every member
  long long partial = 0;      // (base, partition) with links for some members only
  long long exact = 0;        // of the groups, those of exact products
  long long present = 0;      // rows that the model has already (or that another group gives)
  long long equations = 0, lower = 0, pairs = 0;  // rows added
  long long entries = 0;                          // entries added
  bool budget = false;        // over a limit: nothing added
  bool added = false;         // `problem` is the model with the rows, after its own
  MipProblem problem;
  long long work = 0;         // rows, columns and entries read (core/work.hpp's unit; the caller adds it)
  long long scratch = 0;      // bytes allocated at most at one time, the new model left out
  double scan_time = 0.0, action_time = 0.0;  // seconds to find the groups, and to build the new model
};

ProductPartitionResult product_partition(const MipProblem& p, const ProductPartitionOptions& opt = {});

int product_partition_broken();  // MILP_DEBUG_PRODUCT_PARTITION (ProductPartitionOptions::broken), 0 when unset

// Over every pass of the process so far (a solve reports the difference). The first seven are the counters of
// tools/regress_report.md.
struct ProductPartitionCounts {
  long long attempts = 0;
  long long early_rejects = 0;     // ended by ProductPartitionResult::reject
  long long recognized = 0;        // a group found
  long long constructed = 0;       // the rows built
  long long budget_exhausted = 0;  // ProductPartitionResult::budget
  long long accepted = 0;          // and solved with them
  long long fallbacks = 0;         // past the early tests, nothing added
  long long groups = 0, exact = 0, partial = 0, scaled = 0, present = 0;
  long long equations = 0, lower = 0, pairs = 0, entries = 0;
  double scan_time = 0.0, action_time = 0.0;
  long long work = 0;
  long long scratch = 0;  // the largest of any pass so far, not a sum
};
ProductPartitionCounts product_partition_counts();
void product_partition_count(const ProductPartitionResult& r);

}  // namespace milp
