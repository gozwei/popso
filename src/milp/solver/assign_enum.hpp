#pragma once
// MILP_ASSIGN_ENUM (T-0740; 1 by default since T-0802, 0: off; read once per solve): small quadratic assignments,
// written as a binary linear model with a column for every product, solved by going through the permutations in place
// of the tree search. The linear relaxation of such a model is large, degenerate and weak (qap10: 4,150 columns for 10!
// permutations), while the cost of a permutation is a few dozen integer additions.
//
// The model, as read (before presolve, shifts or any other transformation), for an n from 3 to 10: minimize c x, no
// constant, over binary columns with integer costs c >= 0:
//   n^2 base columns, in 2n equations "the sum of n base columns is 1". The equations are two classes of n; each base
//   column is in one equation of each class, and every two equations of different classes share exactly one. So the base
//   columns are the pairs (a, b), and the 0-1 solutions of these equations the permutations b(a).
//   n^2 (n-1)^2 / 2 product columns, one for every two base columns x, z that a permutation can choose together.
//   2n^2 (n-1) equations "the sum of n-1 product columns is x": for each base column x and each equation R of the first
//   kind without x, the products of x with the base columns of R that can be chosen together with x.
// Nothing else: every row, column and entry is one of these, every entry exactly 1 or -1 and every side exactly 0 or 1.
// Nothing is compared within a tolerance, and nothing is concluded from a name, from the sizes or from counts of entries.
//
// Why the permutations are all solutions. A product is in two equations of each of its two base columns. Where one of
// those is 0 the product is 0, as no term of the equation is negative. Where x is 1, R has exactly one chosen column z;
// every other product of the equation for (x, R) has a base column that is 0, so the product of x and z is 1. So each
// solution is a permutation with exactly the products of its chosen pairs, and each of those is a solution.
//
// The enumeration. The first class's a in order, each with every b still free. The costs: every permutation has exactly
// one base column of each a, and one product of each two a, a'; the least cost of each of these groups is taken out of
// its members and paid at the beginning. What a partial choice has paid is then at most the cost of each of its
// completions, as no cost left is negative: a partial choice that has paid the best permutation's cost holds no better
// one. (Without that step a model whose costs are all equal would go through all permutations.)
//
// The costs are integers with a worst sum of at most 2^53 - 1, checked beforehand: sums and comparisons are exact, as
// 64-bit integers and as doubles.
//
// What may be said: OPTIMAL only at the end of the whole enumeration. Every permutation that becomes the best one is
// first checked on the model itself, its rows without any miss and its cost against the integer sum. A cap or a limit leaves
// at most such a point, and nothing about the bound.
//   0: nothing, not even the look at the model.
//   1: the attempt. After a cap the ordinary solve goes on with what is left of the limits, and the best point as its start.
//
// Scope: the caller's own linear solve with one objective; no restart, sub-MIP or stage of several objectives.

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/types.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

// The switch: 0 or 1 (unset or empty: 1; larger values as 1).
int assign_enum_mode();
// MILP_DEBUG_ASSIGN_ENUM, for the control of the exact tests only (tests/test_assign_enum.cpp, tools/adversary.sh assign):
// breaks one step of the proof on purpose, so that the checks can be seen to fail. 1: the bound is one too high; 2: which
// products an equation sums is not looked at, only how many, and the points' rows are not checked; 3: costs that are no
// integers are rounded, and the points' costs are not checked; 4: a cap reached is taken for the end of the enumeration.
int assign_enum_break();
// MILP_DEBUG_ASSIGN_ENUM_STATES=n, for the same tests: the cap on partial permutations (0: the default).
long long assign_enum_debug_states();

// The model in the form that the enumeration reads. A base column (a, b) is the cell a n + b.
struct AssignInstance {
  static constexpr Index kMinSize = 3, kMaxSize = 10;
  Index n = 0;
  std::vector<Index> base;          // per cell, its column
  std::vector<Index> product;       // per two cells p, q at p n^2 + q, their column (-1: not possible together)
  std::vector<uint64_t> base_cost;  // the same for the costs (0 where there is no column)
  std::vector<uint64_t> product_cost;
  size_t cells() const { return static_cast<size_t>(n) * static_cast<size_t>(n); }
  long long bytes() const;
};

// The model's instance. False, with the reason, for any other model. *looked: the rows, columns and entries looked at. The
// numbers of rows, columns and entries come first; a model with others costs no more than that.
bool assign_enum_read(const Model& model, AssignInstance* out, const char** reason, long long* looked, int broken = 0);

// The full point of a permutation: choice[a] = b. And the permutation of a point whose values are all within 1e-6 of 0 or
// 1 and which is such a point; empty for any other.
std::vector<double> assign_enum_point(const AssignInstance& in, const std::vector<Index>& choice);
std::vector<Index> assign_enum_choice(const AssignInstance& in, const std::vector<double>& x);

// All partial permutations of 10, the empty one included: no model inside kMaxSize has more, so the cap ends no
// enumeration as shipped. At n = 11 there would be 108,505,112.
inline constexpr long long kAssignEnumStates = 9864101;

struct AssignEnumOptions {
  long long states = kAssignEnumStates;
  // Asked at the start, every kPoll partial permutations and after each better one found; true ends the enumeration.
  std::function<bool()> stop;
  // Each permutation better than the best so far; it becomes the best one if this returns true. False ends the enumeration.
  std::function<bool(const std::vector<Index>& choice, uint64_t cost)> accept;
  // A known permutation for debugging (empty: none): AssignEnumResult::lost names the first step that drops it while it is
  // better than the best one.
  std::vector<Index> witness;
  int broken = 0;
  static constexpr long long kPoll = 4096;
};

enum class AssignEnumEnd {
  Complete,  // the whole enumeration: the best permutation is optimal
  States,    // the cap
  Stopped,   // AssignEnumOptions::stop
  Refused,   // AssignEnumOptions::accept
};

struct AssignEnumResult {
  AssignEnumEnd end = AssignEnumEnd::Complete;
  bool has_point = false;
  uint64_t cost = 0;          // of the best permutation, where there is one
  std::vector<Index> choice;
  long long states = 0;       // partial permutations priced, the empty one included
  long long additions = 0;    // product costs added up for them
  const char* lost = nullptr;  // AssignEnumOptions::witness
};

// The enumeration. Its work is added to this thread's count (core/work.hpp) as it goes.
AssignEnumResult assign_enum_search(const AssignInstance& in, const AssignEnumOptions& options);

// What one solve of the caller did, for its line "Detector MILP_ASSIGN_ENUM=1 (whole solve): ..." (the fields and their
// meaning: tools/regress_report.md). accepted: the answer is the enumeration's proof, so not a point at a cap or a limit.
struct AssignEnumRecord {
  int attempts = 0, early_rejects = 0, recognized = 0, constructed = 0, budget_exhausted = 0, accepted = 0, fallbacks = 0;
  double scan_s = 0.0, action_s = 0.0;
  long long work = 0, peak_scratch_bytes = 0;
};

// Counts of this process so far, every solve and thread (nothing with the switch off), for the tests. looked: solves that
// read the model; tried: those that started an enumeration; and how it ended, one each: a proof, the cap, a limit or an
// interrupt of the solve, a point that the model refused.
struct AssignEnumCounts {
  long long looked = 0, tried = 0, proven = 0, capped = 0, stopped = 0, refused = 0;
};
AssignEnumCounts assign_enum_counts();

// The attempt of one solve. The solve is over with an answer; without one the ordinary solve goes on, on rest of the work
// limit (as given where nothing was enumerated) and with `point` as its start (empty: none).
struct AssignEnumAttempt {
  std::optional<SolveResult> answer;
  double work_limit = -1.0;
  std::vector<double> point;
};
// found: each better point, as it is found, with its objective.
AssignEnumAttempt assign_enum_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                    const Timer& timer, const Logger& log,
                                    const std::function<void(const std::vector<double>&, double)>& found,
                                    AssignEnumRecord* record);

}  // namespace milp
