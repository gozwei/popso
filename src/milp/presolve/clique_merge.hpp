#pragma once
// Clique merging: replaces set-packing rows (sum of binaries <= 1) by fewer,
// larger clique rows covering them, e.g. the pairwise conflicts
// x_a + x_b <= 1 of a pigeonhole model become one row per hole. Only rows
// change, so no postsolve is needed.
//
// Clique extension: a conflict graph on the binaries (x_u = x_v = 1 infeasible) is collected from every row
// (for a side sum a_j x_j <= b: the binaries with the largest positive coefficients whose pairs exceed the
// slack b - minact form a clique), plus conflicts given by the caller (probing). Each set-packing row is
// extended greedily by binaries adjacent to all of its members; packing rows contained in another (extended)
// one are dropped. A binary adjacent to every member of a set-partitioning row (sum = 1) is fixed to 0. Rows
// and bounds only, no postsolve.

#include <utility>
#include <vector>

#include "milp/core/step_stop.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// What merge_cliques did to the pair rows x_u + x_v <= 1 (all 0 where it changed nothing).
struct CliqueMergeStats {
  Index lost = 0;  // removed with no clique row added that contains the pair (none with keep_uncovered)
  Index open = 0;  // of these: no set-packing row left contains the pair either (of those the merge reads, up to 64
                   // entries), so the problem may be a relaxation of the one before
  Index kept = 0;  // keep_uncovered: cliques not added in which one pair row was left, which stayed
};

// Returns the number of set-packing rows removed (dominated by new cliques).
// A grown clique becomes a row only if it replaces at least two pair rows that no clique before it took. Where one is
// left, that row is removed all the same, and nothing implies it any more unless another row does: the search then finds
// points that the original rows refuse (T-1358's find). keep_uncovered (T-1380; PresolveOptions::clique_merge_keep): a
// pair row is removed only together with the addition of a clique row that contains its two columns. That row's other
// terms are binaries with coefficient 1, so it implies x_u + x_v <= 1, for fractional points too; and it holds at every
// feasible point, since each two of its columns share a set-packing row of p. So no point is gained or lost.
Index merge_cliques(MipProblem& p, Index max_new_rows = 10000, bool keep_uncovered = false,
                    CliqueMergeStats* stats = nullptr);

struct CliqueExtendStats {
  Index cliques = 0;        // cliques collected from the rows
  Index extended = 0;       // packing rows that gained columns
  long long added = 0;      // entries added to them
  Index dominated = 0;      // packing rows dropped (contained in another clique row)
  Index fixed = 0;          // binaries fixed to 0 (adjacent to a whole partitioning row)
  long long work = 0;
  Index skipped = 0;        // packing rows not tried: over the work limit
  // What was really walked, in units of core/work.hpp (`work` charges a row the whole count that it may end early), and
  // whether `stop` ended the search.
  long long walked = 0;
  bool stopped = false;
};

struct CliqueExtension {
  std::vector<Index> fixed;                                 // binaries to fix to 0
  std::vector<std::pair<Index, std::vector<Index>>> ext;   // packing row -> columns to add (coefficient 1)
  std::vector<Index> removed;                               // dominated packing rows
  CliqueExtendStats stats;
};

// Finds the reductions without applying them. edges: further conflicts x_u + x_v <= 1 (e.g. from probing),
// used where both columns are binaries.
// stop (step_stop.hpp; by default it never does) is asked with stats.walked. Where it ends the search, the result holds
// what was found by then, each reduction by itself valid, as at the work limit: nothing if the cliques were still being
// collected; else the binaries fixed and the rows extended so far (the row at hand is left out, or keeps the columns
// it was given: each of those is adjacent to all of its members and to the columns before it) and of the dominated rows
// those found so far, whose containing rows stay.
CliqueExtension find_clique_extensions(const MipProblem& p, long long work_limit,
                                       const std::vector<std::pair<Index, Index>>* edges = nullptr,
                                       StepStop stop = {});

// Applies find_clique_extensions to p. Returns false if nothing changed. work_limit: rough number of elementary operations.
bool extend_cliques(MipProblem& p, long long work_limit, CliqueExtendStats* stats, StepStop stop = {});

}  // namespace milp
