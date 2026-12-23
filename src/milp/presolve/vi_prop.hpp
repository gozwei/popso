#pragma once
// Row propagation with variable implications (T-0967; after Chen et al., arXiv:2607.04313, section 4).
//
// Plain activity propagation adds the least value of each term of a row  sum a_j x_j <= b.  Where another row bounds a
// column y at one value of a binary x ("x = v, so y >= L": a row of y and binaries alone, read at x = v with the other
// binaries at their most lenient), the terms of x and y do not reach their least values together. From these variable
// implications (VIs) a row learns more:
//
//   the least activity at x = v is at least
//       w(x = v) = sum of the least terms + |a_x| if v is x's costly value + sum over the VIs of x = v of |a_y| times
//                  how far the implied bound of y lies inside its own;
//     w(x = v) > b refutes x = v, also for a binary x that is not in the row;
//   the terms can be put in groups, a binary x of the row with columns y that its cheap value moves: a group's least
//     value is the least over x in {0, 1}, so the row's least activity rises by the sum over the groups of
//     min(|a_x|, what the VIs add at x's cheap value). Each y counts in one group. The raised activity bounds the row's
//     other integer columns, the binaries among them, and proves infeasibility.
//
// Level 2 also reads the objective as a row, below a cutoff and above a known bound: what it finds holds for the points
// between the two only. Level 3 also takes pairs of literals: with both true a column y keeps the larger of the two
// implied bounds; an activity beyond b gives a conflict, "not both".
//
// Probing on x = v finds what a single w(x = v) finds and more, where its work limit reaches x; the groups and the
// objective row it does not see. Bounds of continuous columns are left alone: only integer columns get new bounds, so
// that no allowance has to be carried on. A VI keeps the tolerance of the row it comes from.

#include <utility>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct ViPropOptions {
  int level = 1;             // 1: the rows; 2: the objective row as well; 3: conflicts from pairs of literals as well
  long long work_limit = 0;  // entries touched (0: 2e7 + 100 nnz)
  const std::vector<double>* carry = nullptr;  // per row: the allowance that presolve's steps carried into its sides
  // Level 2, internal objective values with p's offset: only points with an objective in [obj_lower, obj_upper] count.
  double obj_lower = -kInf, obj_upper = kInf;
  // Level 3: pairs of literals (2 j + v: column j at the value v; the smaller first, sorted) that the caller knows of.
  const std::vector<std::pair<Index, Index>>* known = nullptr;
};

struct ViPropResult {
  bool infeasible = false;
  std::vector<double> lb, ub;  // the tightened bounds (all columns of the problem)
  long long vis = 0;           // variable implications read
  // Bounds that the row's plain activity does not give: binaries fixed and bounds of other integer columns, and those of
  // them that the objective row gave.
  long long fixed = 0, tightened = 0, by_objective = 0;
  long long joint_rows = 0;  // row sides whose least activity the groups raised
  // Level 3: pairs a < b of literals that are not both true, neither known nor in one clique of a row.
  std::vector<std::pair<Index, Index>> conflicts;
  long long work = 0;
  bool stopped = false;  // the work limit ended it: what was found until then
};

ViPropResult vi_propagate(const MipProblem& p, const ViPropOptions& opt = {});

// MILP_DEBUG_VI, a test control (read at each call): bit 1 makes a merged row too strong (vi_agg.hpp), bit 2 what a VI
// adds to a row's activity too large. The checks that compare the answers with the switches on and off have to fail
// with it.
int vi_debug_broken();

}  // namespace milp
