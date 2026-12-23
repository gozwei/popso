#pragma once
// MILP_EXACT_COVER (T-0732; 1 by default since T-0802, 0: off; read once per solve): small dense set partitions solved
// by enumeration, in place of the branch-and-bound search. Such a model has few rows and many columns: fixing one
// column to 0 changes next to nothing, so a tree that branches on columns grows chains hundreds of levels deep and pays
// an LP on each (eil33-2). Choosing the column that covers one row decides many rows at once, for a few word
// operations.
//
// The model, as read (before presolve, shifts or any other transformation): minimize c x, no constant, over binary
// columns x with finite costs c_j >= 0, each in one row or more; every row is the equation "the sum of some columns is 1",
// every entry exactly 1, every side exactly 1. Nothing is compared within a tolerance.
//
// The enumeration. A state is a set of chosen columns that cover no row twice, with R, the rows they leave uncovered, and
// L, the columns disjoint from all of them. Every completion of the state chooses exactly one column of L for each row of
// R. So: take the row of R with the fewest columns in L (ties: the first); one child for each of those columns, with R
// less the column's rows and L less every column that meets it. The children's completions are all the state's, each in
// one child. A row without a column in L: the state has no completion. R empty: a cover.
//
// The bound. A completion costs at least what the state has paid, as costs are not negative; a child whose paid cost is
// not below the best cover's holds no better one. The columns are in the order of their costs, so the first such child
// ends the state's loop.
//
// The costs are integers. Every cost read is m 2^e exactly, so with the least such exponent for a unit all of them are
// integers; they are summed and compared as 64-bit integers, refused where the rows' number times the largest could pass
// 2^63. No rounding, no tolerance: two covers whose costs differ by less than 1e-9 are told apart.
//
// What may be said: OPTIMAL or INFEASIBLE only at the end of the whole enumeration. A cap or a limit leaves at most a
// cover, and nothing about the bound. Every cover is checked on the model itself before it is the best one
// (exact_cover_point: the entries and costs as read, not the tables below).
//   0: nothing, not even the look at the model.
//   1: the attempt. The caps (ExactCoverLimits) reached, the ordinary solve goes on with what is left of the time and of
//      the work, and otherwise as without the attempt: it is not told of the best cover, which is kept aside and returned
//      if the solve ends with no better point (exact_cover_keep). As its start the cover did harm: a cover found by going
//      through the cheapest columns first is a poor one, and the searches that began with it ended worse in 12 of 32 runs
//      and better in 1 (four generated models of 48 rows and 2,500 columns, eight seeds, the same work).
//
// Scope: the caller's own linear solve with one objective; no restart, sub-MIP or stage of several objectives.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/types.hpp"

namespace milp {

struct SolveResult;

// The switch: 0 or 1 (unset or empty: 1; larger values as 1).
int exact_cover_mode();
// MILP_DEBUG_EXACT_COVER, for the control of the exact tests only (tests/test_exact_cover.cpp, tools/adversary.sh cover):
// breaks one step of the proof on purpose, so that the checks can be seen to fail. 1: the bound also asks for the cheapest
// column's cost where no row may be left; 2: the costs rounded to multiples of 1/1000; 3: the loop ends at the first column
// too dear although the columns are in the model's order; 4: a cap reached is taken for the end of the enumeration.
int exact_cover_break();
// MILP_DEBUG_EXACT_COVER_STATES=n, for the same tests: the cap on partial covers (0: the default).
long long exact_cover_debug_states();

// A set partition in the form that the enumeration reads.
struct ExactCoverInstance {
  static constexpr Index kMaxRows = 63;
  Index rows = 0;
  std::vector<uint64_t> cover;  // per column, its rows: bit i for row i
  std::vector<uint64_t> cost;   // per column, in units of 2^exponent
  int exponent = 0;
  Index cols() const { return static_cast<Index>(cover.size()); }
};

// What the solver tries (a guard for speed, not a condition of the proof). Columns of one or two rows are edges: a set
// partition of those is a matching, which the LP with its cuts settles at once and the enumeration does not.
inline constexpr Index kExactCoverMaxCols = 6400;

// The model's instance. False, with the reason, for a model of another form, for one outside the guard (guard = true), and
// for costs that have no common unit in 64 bits. *looked: the rows, columns and entries looked at; the sizes come first,
// then the rows, the columns and the entries, with no memory taken before the entries.
bool exact_cover_read(const Model& model, bool guard, ExactCoverInstance* out, const char** reason, long long* looked,
                      int broken = 0);

// The costs as integers in units of 2^*exponent, the largest times `rows` below 2^63. Null, or why there are none.
const char* exact_cover_costs(const std::vector<double>& c, Index rows, std::vector<uint64_t>* cost, int* exponent);

// total units of 2^exponent as a double, rounded down.
double exact_cover_lower(uint64_t total, int exponent);

struct ExactCoverLimits {
  long long states = 1000000;      // partial covers opened
  long long words = 2000000000LL;  // word operations on the bitsets, the set-up's included: 0.5 s at 4 a ns (an M4)
  long long bytes = 64LL << 20;    // tables and stacks together; asked before any is allocated
};

struct ExactCoverOptions {
  ExactCoverLimits limits;
  // Asked in the set-up, every kPoll partial covers and after each cover found; true ends the enumeration.
  std::function<bool()> stop;
  // Each cover better than the best so far, its columns in increasing order; it becomes the best one if this returns true.
  // False ends the enumeration (ExactCoverEnd::Refused).
  std::function<bool(const std::vector<Index>& columns, uint64_t cost)> accept;
  // A cover known beforehand (empty: none), with its cost: only a better one is looked for.
  std::vector<Index> start;
  uint64_t start_cost = 0;
  // A known cover for debugging (empty: none): ExactCoverResult::lost names the first step that drops it while it is
  // better than the best cover.
  std::vector<Index> witness;
  int broken = 0;
  static constexpr long long kPoll = 256;
};

enum class ExactCoverEnd {
  Complete,  // the whole enumeration: the best cover is optimal, or there is none
  States,    // a cap of ExactCoverLimits
  Words,
  Memory,    // nothing was allocated
  Stopped,   // ExactCoverOptions::stop
  Refused,   // ExactCoverOptions::accept
};

struct ExactCoverResult {
  ExactCoverEnd end = ExactCoverEnd::Complete;
  bool has_cover = false;
  uint64_t cost = 0;           // of the best cover, where there is one
  std::vector<Index> columns;  // in increasing order
  long long states = 0, words = 0, bytes = 0;
  const char* lost = nullptr;  // ExactCoverOptions::witness
};

// The enumeration. Its work is added to this thread's count (core/work.hpp) as it goes.
ExactCoverResult exact_cover_search(const ExactCoverInstance& in, const ExactCoverOptions& options);

// A cover as a point of the model, judged on the model as read: every row has one entry among the columns, that entry
// and the sides are 1, and the costs read add up to `total` units exactly. reason: null when it holds.
struct ExactCoverPoint {
  const char* reason = nullptr;
  std::vector<double> x;
  double objective = kInf;  // Model::objective_value
  double lower = -kInf;     // exact_cover_lower
};
ExactCoverPoint exact_cover_point(const Model& model, const std::vector<Index>& columns, uint64_t total, int exponent,
                                  int broken = 0);

// After a cap: r, the answer of the ordinary solve, beside the best cover `known` (x empty: none), which that solve was not
// told of. A point of r that is as good stays, and r with it. Otherwise the cover is r's point, and r's bound is at most its
// objective. A verdict that the cover refutes, "no solution" or a bound above it by more than 1e-6 (relative above 1), is
// none: NumericalError, without a bound. Returns what it did, null for nothing.
const char* exact_cover_keep(SolveResult& r, const ExactCoverPoint& known);

// The columns of a point whose values are all within 1e-6 of 0 or 1 and whose ones cover every row exactly once; empty for
// any other point.
std::vector<Index> exact_cover_columns(const ExactCoverInstance& in, const std::vector<double>& x);

// Counts of this process so far, every solve and thread (nothing with the switch off). looked: solves that read the model;
// tried: those that started an enumeration; the others, how it ended (one each): a proof, a cap, a limit or an interrupt
// of the solve, a cover that the model refused.
struct ExactCoverCounts {
  long long looked = 0, tried = 0, optimal = 0, infeasible = 0, capped = 0, stopped = 0, refused = 0;
};
ExactCoverCounts exact_cover_counts();
void exact_cover_count(const ExactCoverCounts& more);

// What one solve of the caller did, for its line "Detector MILP_EXACT_COVER=1 (whole solve): ..." (the fields and their
// meaning: tools/regress_report.md). recognized: a set partition inside the guard; constructed: at least one cover, or the
// proof that there is none; accepted: the answer is the enumeration's proof, so not a cover at a cap or a limit;
// peak_scratch_bytes: the tables of the enumeration and the model in its form.
struct ExactCoverRecord {
  int attempts = 0, early_rejects = 0, recognized = 0, constructed = 0, budget_exhausted = 0, accepted = 0, fallbacks = 0;
  double scan_s = 0.0, action_s = 0.0;
  long long work = 0, peak_scratch_bytes = 0;
};

}  // namespace milp
