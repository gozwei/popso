#pragma once
// MILP_MERGE_ITEMS (T-0962; 1: on, the default since T-0993; 0: off): interchangeable items merged into integer counts, exactly.
//
// An item is a row  lo <= sum_j s_j x_j <= up  with s_j = +-1 over integer columns with integral bounds and integral
// sides (or infinite ones). Items r_1..r_k are interchangeable where their columns match one to one: the same sign in
// their own row, the same cost and bounds, and the same entries in every other row. (Six trucks of one kind, each with
// its own "drive one tour" row over its own copies of the tours.) Such a class is replaced by one row over the sums
// X_j = sum_i x_ij, with the sides k lo and k up, the bounds k l_j and k u_j, and x_j's cost and entries elsewhere.
//
// Why this is exact, both ways:
//  - every point of the model gives a point of the merged one: sum the items. The other rows and the objective see an
//    item's columns only through the sums, for their entries are the same in each item.
//  - every integral point X of the merged model comes from one of the model. Needed is an integral matrix (y_ij),
//    y_ij = s_j x_ij, with the column sums Y_j = s_j X_j, every row sum in [lo, up] and every entry within its bounds.
//    Take the entries floor(Y_j / k) or one more, the Y_j mod k items that get one more following each other cyclically
//    from column to column. An entry is then the floor or the ceiling of Y_j / k, which lies within the integral bounds;
//    and the row sums, the extra ones being dealt out in turn, are the floor or the ceiling of (sum_j Y_j) / k, which
//    lies within the integral sides. split() builds this matrix.
// Integrality of the bounds and the sides, and the entries +-1, are what the argument stands on: a side of 1/2, a
// coefficient of 2 or a continuous column makes the row no item. Everything is compared to the bit; no tolerance.
//
// Classes are taken by the columns that they save, the largest first, and a row that shares a column with a row already
// taken is left out. Classes without a common column cannot touch: were the row r of one class an "other row" of a
// column x of a second one, x would be a column of r, and so of both classes. So all merges are made at once.
//
// The pass runs at two places of the first presolve (presolve.cpp, Presolver::run): on the model as read, where a
// presolve would break the copies apart (neos-957323), and on the presolved model, where only a presolve shows them
// (brazil3). At either place nothing is done unless it saves min_share of the integer columns there.

#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct MergeItemsOptions {
  double min_share = 0.05;         // columns saved, as a share of the integer columns, below which nothing is merged
  double max_magnitude = 0x1p31;   // a class whose merged sides or bounds would pass this is left
  // Matrix entries read while rows with equal hashes are compared: at most max(min_compare, compare_factor * nnz). A
  // long column in many items is read once for each of them, so that this is not linear by itself.
  long long min_compare = 1LL << 22;
  long long compare_factor = 16;
  // MILP_DEBUG_MERGE_ITEMS, for the control of the exact tests only (tests/test_merge_items.cpp, tools/adversary.sh
  // items): a step of the proof left out. 1: the entries outside the own row are not compared; 2: the merged row gets
  // (k - 1) times the upper side.
  int broken = 0;
};

// One class of items. Column j of item i, j running over matching columns, is ItemMerge::columns[first + i * cols + j];
// what is the same in every item (ItemMerge::sign, lb, ub, target) is at [at + j].
struct ItemClass {
  Index items = 0, cols = 0;
  size_t first = 0, at = 0;
  Index row = -1;                 // the first item's row; it becomes the merged one
  double lo = -kInf, up = kInf;   // the sides of one item
};

// The maps between the points of a model and of its merged model.
class ItemMerge {
 public:
  bool empty() const { return classes.empty(); }
  Index num_merged() const { return static_cast<Index>(kept.size()); }

  // The merged point: the items' sums.
  std::vector<double> sum(const std::vector<double>& x) const;
  // A point of the model for a merged one (the matrix above). A value that is integral only within a tolerance keeps its
  // distance from the integer, on one item with room for it, so that the other rows and the objective see the value
  // itself. A class whose values are not integral (or whose rounded values miss its sides) gets X_j / k in each item: it
  // holds every row and bound that X holds.
  std::vector<double> split(const std::vector<double>& x) const;

  std::vector<ItemClass> classes;
  std::vector<Index> columns;     // of the model
  std::vector<signed char> sign;  // the entry in the own row
  std::vector<double> lb, ub;     // the bounds of one item's column
  std::vector<Index> target;      // the merged column
  std::vector<Index> kept;        // by merged column: the model's column (a sum: the first item's)
  Index model_cols = 0;
};

struct MergeItemsResult {
  // Shape: nonlinear, implications kept out of the rows, or no integer column. Rows: fewer than two rows that could be
  // items. None: rows were compared (or their hashes were).
  enum class Reject : char { None, Shape, Rows } reject = Reject::None;
  Index candidates = 0;          // rows that could be items
  Index integers = 0;            // integer columns before
  Index classes = 0, items = 0;  // recognised (also below min_share)
  Index saved = 0;               // the integer columns (and saved_rows the rows) that they save
  Index saved_rows = 0;
  bool budget = false;           // the comparison ended at its limit
  bool merged = false;           // saved >= min_share: `map` and `problem` are filled
  ItemMerge map;
  MipProblem problem;
  long long work = 0;            // rows, columns and entries read (core/work.hpp's unit; the caller adds it)
  long long scratch = 0;         // bytes allocated at most at one time, the merged model left out
  double scan_time = 0.0, action_time = 0.0;  // seconds to find the classes, and to build the merged model
};

MergeItemsResult merge_items(const MipProblem& p, const MergeItemsOptions& opt = {});

int merge_items_broken();  // MILP_DEBUG_MERGE_ITEMS (MergeItemsOptions::broken), 0 when unset; read at each call

// Over every pass of the process so far (a solve reports the difference). The first seven are the counters of
// tools/regress_report.md, by pass: a solve makes one on the model as read and one on the presolved model.
enum class MergePlace : char { Read, Presolved };
struct MergeItemsCounts {
  long long attempts = 0;
  long long early_rejects = 0;     // ended by MergeItemsResult::reject
  long long recognized = 0;        // a class found
  long long constructed = 0;       // the merged model built
  long long budget_exhausted = 0;  // MergeItemsResult::budget
  long long accepted = 0;          // and solved in place of the model
  long long fallbacks = 0;         // past the early tests, nothing merged
  struct At {                      // by MergePlace, of the merges made
    long long classes = 0, items = 0, before = 0, after = 0;  // before, after: integer columns
  } at[2];
  double scan_time = 0.0, action_time = 0.0;
  long long work = 0;
  long long scratch = 0;  // the largest of any pass so far, not a sum
};
MergeItemsCounts merge_items_counts();
void merge_items_count(const MergeItemsResult& r, MergePlace where);

}  // namespace milp
