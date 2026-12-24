#pragma once
// Variable bounds of one column merged over a clique (T-0967; after Chen et al., arXiv:2607.04313, section 3).
//
// A row of two entries, a column y that is no binary and a binary x, bounds y at each value of x:  y >= L(1) at x = 1
// and y >= L(0) at x = 0. Where one of the two beats y's own lower bound c it is an implication, "literal t is true, so
// y >= L", t being x or 1 - x. Let t_1 .. t_k be such literals of y of which at most one can be true (a clique). Then
//
//     y >= c + sum_i (L_i - c) t_i
//
// holds in every feasible point: the sum has at most one term, and with t_i true it says y >= L_i, else y >= c. It
// implies each row it comes from whose other value L(1 - t_i) is not above c: at t in [0, 1] the row asks for
// L(0) + (L(1) - L(0)) t, a line that starts at or below c and ends at L_i, and the new row for at least the line from c
// to L_i. So one row replaces k, and the LP relaxation can only get tighter (y >= sum L_i t_i against y >= max L_i t_i).
// Upper bounds are the same with y mirrored.
//
// Units: the new row has the largest |coefficient of y| of the rows it replaces, so a point that meets it within the
// feasibility tolerance meets each of them within the tolerance as well (rows are judged by their absolute violation).
// Equations are left to the aggregations.
//
// The cliques are those of literal_cliques.hpp: what single rows show, and the pairs that the caller knows of (probing).
// The greedy cover takes a column's implications by L_i - c, largest first, for each the clique with most of the column's
// implications that are left.
// Only rows change, so postsolve has nothing to undo.

#include <utility>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct ViAggOptions {
  long long work_limit = 0;  // entries touched (0: 2e7 + 100 nnz)
  // Pairs of literals (2 j + v: column j at the value v) that cannot both be true.
  const std::vector<std::pair<Index, Index>>* conflicts = nullptr;
  const std::vector<double>* carry = nullptr;  // per row: the allowance that presolve's steps carried into its sides
  // A clique of the table takes further implications that conflict with all its members. For a y that is no binary it
  // merged nothing on the 240 set that the table's cliques do not (1.7 s against 0.007 s on neos-4763324-toguru).
  bool grow = false;
  // The rows of two binaries instead of those with one: y is a binary (x_i <= y, x_i + y <= 1), each row read for both of
  // its columns and used once.
  bool binary_targets = false;
  // T-1046: the work that one row less is worth (0: every merge is taken, whatever it cost to find). Before any clique is
  // looked for, the rows of two entries say how many rows could go at best; the scan ends at that many times row_worth,
  // and does not start where a pass over the entries is above it. A merge that would add entries is not made, and the
  // merges found are dropped where the rows they save are worth less than the scan was. So a scan that reaches this
  // ceiling merges nothing (no merges save more than the best case): only one that work_limit ends sooner can keep some.
  long long row_worth = 0;
};

// The row  scale y + sum terms >= side  (lower) or  <= side  in place of a side of each of `rows`.
struct ViMerge {
  Index col = -1;
  bool lower = true;
  double scale = 1.0;
  std::vector<std::pair<Index, double>> terms;
  double side = 0.0;
  double carry = 0.0;    // the largest of the replaced rows' allowances, in this row's units
  double stretch = 1.0;  // the largest factor by which a replaced row was multiplied
  double round = 0.0;    // this row's own rounding
  // The rows, the implication with the largest term first. The replaced side is y's lower one: a row's lower side where
  // y's coefficient is positive, else its upper side (`lower` false: the other way round).
  std::vector<Index> rows;
  Index gone = 0;  // of them, rows with no other side: they go (at least two)
};

struct ViAggResult {
  std::vector<ViMerge> merges;
  Index bound_rows = 0;                 // rows of two entries that are a variable bound
  Index sides = 0;                      // column sides with two or more implications
  Index merged_lower = 0, merged_upper = 0;  // column sides with a merge
  long long replaced = 0, gone = 0;     // row sides replaced; rows that go (each merge puts one back)
  Index largest = 0;                    // implications in the largest merge
  long long cliques = 0;
  long long work = 0;
  bool stopped = false;                 // the work limit ended it: the merges so far, or none of them (row_worth)
  long long entries = 0;                // entries fewer by the merges
  // With row_worth alone:
  Index best_rows = 0;                  // rows fewer at best, by the rows of two entries
  bool too_dear = false;                // no scan: that is worth less than a pass over the entries
  Index adding = 0;                     // merges not made: more entries than before
  Index unpaid = 0;                     // merges dropped: the scan was worth more than their rows
};

ViAggResult find_vi_merges(const MipProblem& p, const ViAggOptions& opt = {});

}  // namespace milp
