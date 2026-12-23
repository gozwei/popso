#pragma once
// MILP_ITEMSET_ENUM (T-0963; 2 by default since T-0993, 0: off): weighted transactions over few items (the best
// rule of a data mining model), solved by going through the items' sets in place of the tree search. The model has a
// binary for each of thousands of transactions and its costs lie on these, but they are all decided by a few dozen
// items: a transaction counts exactly when none of the items that it lacks is chosen. The linear relaxation says next
// to nothing there (a fraction of each item keeps every good transaction and none of the bad ones).
//
// The model, as read (before presolve, shifts or any other transformation). What is recognized:
//   The transactions T_t: at least 100 columns, integer with bounds 0 or 1 each, that carry all costs: directly, or as
//   the other columns of an equation a z + sum b_t T_t = r whose z is the model's one column with a cost.
//   A row in which exactly one column is a transaction, the others, 1 to 512, integer with bounds 0 or 1 and entries of
//   one sign, may be read as one of two implications (in either direction of the row, written here as <=):
//     forward, x T_t + sum b_i y_i <= u with b_i > 0:  T_t = 1 excludes every y_i = 1, as u - x < min b_i;
//     reverse, x T_t + sum b_i y_i <= u with b_i < 0:  y = 0 forces T_t = 1, as u < 0;
//   each with a margin (kMargin) that a point within the tolerances cannot use up, and only where the row says no more
//   than that (forward: T_t = 0 allows every y; reverse: T_t = 1 does, and any one y_i = 1).
//   Several forward rows of a transaction (the split form, T_t + y_i <= 1 for each i) are one with the union of the sets.
//   At least 90 % of the transactions are paired: a reverse row's set is that of a forward row or of their union. The
//   columns of the pairs' sets are the items: at most 512 of them, and at most a fifth of the paired transactions.
// Everything else (rows that tie items to each other or to the transactions, further columns, integrality of z, its
// bounds) is left out of the search, and counted in the log.
//
// Why the search's bound holds. Maximize f = c0 + sum_t w_t T_t (the objective, its sign turned for a minimization). Let
// I be the items chosen in some point of the model. For w_t > 0, T_t <= [I misses the forward set of t], or 1 without
// one; for w_t < 0, T_t >= [I misses the reverse set of t], or 0 without one. So f <= U(I), where U(I) is c0, plus the
// positive weights without a forward set, plus the weight W_S of each set S that I misses (W_S: the sum of the weights
// that were given S). Rows left out only take points away. So max_I U(I), over all sets I with the items that are fixed
// at 1 and without those fixed at 0, bounds the model from above, whatever the other rows say. A transaction with only
// one of the two rows counts with its weight only where that is no less than what it can add.
//
// The search. A state is the family of sets S (with W_S != 0) that the items chosen so far miss, a bit set. Children add
// an item later in one fixed order. An item that hits no set of the state's hits none of any later state's either: it is
// skipped. No state below one has more than the sum of the positive W_S of its family: one whose sum is not above the
// best state's value is not entered. The weights are 64-bit integers, multiples of one power of two (at most 2^-59 of
// the sum of |w_t|), rounded up where a weight is no such multiple or its product with the equation's entries is not
// exact; integers and short binary fractions are carried as they are. Sums and comparisons are exact, so the bound can
// only be too high, by the roundings, never too low.
//
// The point. The best set of items need not fit the rows left out (hypothyroid-k1: closure rows want more items chosen).
// So the transactions are fixed at the values that U(I) counts, and everything else, the items included, is completed
// by a small sub-MIP on the whole model; what it returns has the value U(I) and is checked on the model. Where it finds
// none, the best sets after the first are tried, kCovers in all; then, if some transaction is not paired, the first once
// more with the unpaired ones free.
//
// What may be said: OPTIMAL only with the whole search done, a point checked on the model and its value the bound's.
//   0: nothing, not even the look at the model.
//   1: the point alone: the ordinary solve goes on with it as its start, on what is left of the limits.
//   2: the proof as well. Where the point does not close the gap the ordinary solve goes on with the point it has and
//      with the bound: as a bound of z, or as a row over the transactions, on a copy of the model.
// A cap on the search's work gives up the bound; the best set so far is still completed. A limit or an interrupt of the
// solve ends it at once. That the model has no point is never concluded.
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

// The switch: 0 to 2 (unset or empty: 0; larger values as 2).
int itemset_enum_mode();
// MILP_DEBUG_ITEMSET_ENUM, for the control of the exact tests only (tests/test_itemset_enum.cpp, tools/adversary.sh
// itemset): breaks one step of the proof on purpose, so that the checks can be seen to fail. 1: a state's bound is the
// plain sum of its weights, the negative ones included; 2: the point is the item set as it stands, neither completed
// nor checked; 3: a transaction with one of the two rows is taken as if it had both; 4: a cap reached is taken for the
// end of the search.
int itemset_enum_break();
// MILP_DEBUG_ITEMSET_ENUM_WORK=n, for the same tests: the cap on the search's work (0: the default).
long long itemset_enum_debug_work();

// The model in the form that the search reads.
struct ItemsetInstance {
  static constexpr Index kMinTransactions = 100, kMaxItems = 512;
  static constexpr double kPaired = 0.9;     // of the transactions, at least
  static constexpr double kItemShare = 0.2;  // items to paired transactions, at most
  // What breaking an implication takes: this times 1 + the sum of the row's |entries|, at least. A point's values within
  // 1e-6 of integers and its rows within 1e-6 leave at most a tenth of that.
  static constexpr double kMargin = 1e-5;

  // The items: their columns (ascending), and per item -1, or 0 or 1 where it is fixed.
  std::vector<Index> item;
  std::vector<int8_t> fixed;
  // The sets, all different and none empty: items set_item[set_start[s] .. set_start[s + 1]), ascending. set_weight:
  // W_S; constant: the weights that every point is given. All in units of 2^unit.
  std::vector<Index> set_start{0}, set_item;
  std::vector<int64_t> set_weight;
  int64_t constant = 0;
  int unit = 0;
  // The transactions: the column, the set that U counts it by (T_t = 1 while no item of it is chosen; -1: none, then
  // T_t = `counted` always), and whether it is paired. entry: b_t in z's equation, or the cost.
  struct Transaction {
    Index col = -1, set = -1;
    int8_t counted = 0;
    bool paired = false;
    double entry = 0.0;
  };
  std::vector<Transaction> transaction;
  Index paired = 0;
  // The objective: f = base + 2^unit U, f the model's objective times sign (base: rounded up where it is not exact).
  double sign = 1.0, base = 0.0;
  Index objective_col = -1, objective_row = -1;  // z and its equation, or -1
  double objective_entry = 0.0;                  // a, z's entry there
  Index left_rows = 0, left_cols = 0;            // rows and columns that the search does not see

  Index sets() const { return static_cast<Index>(set_weight.size()); }
  // f's bound for a value of U, rounded up. In the model's own sense: sign times that.
  double value(int64_t u) const;
  // U of the items chosen (one flag per item; the caller's flags hold for fixed items too).
  int64_t total(const std::vector<char>& chosen) const;
  long long bytes() const;
};

// The model's instance. False, with the reason, for any other model. *looked: the columns, rows and entries looked at.
// The costs come first; a model whose costs do not lie as above is refused before an entry of the matrix is looked at.
// *scratch: the memory that the attempt would hold, against budget bytes (over it the reason is kItemsetMemory, one
// object with one address in every file).
inline constexpr char kItemsetMemory[] = "not enough memory";
bool itemset_enum_read(const Model& model, ItemsetInstance* out, const char** reason, long long* looked,
                       long long* scratch, long long budget, int broken = 0);

// The search's cap, in words of bit sets looked at (a second or two; the three models of the benchmark set need less
// than a hundredth), and the item sets that are completed at most.
inline constexpr long long kItemsetWork = 2000000000;
inline constexpr int kItemsetCovers = 8;

struct ItemsetOptions {
  long long work = kItemsetWork;
  int keep = 1;  // the best states kept, no two with the same family of sets; the bound is held to the last of them
  // Asked at the start and every kPoll words of work; true ends the search.
  std::function<bool()> stop;
  int broken = 0;
  static constexpr long long kPoll = 1 << 20;
};

enum class ItemsetEnd {
  Complete,  // the whole search: best[0].value is max U
  Capped,    // the cap on the work
  Stopped,   // ItemsetOptions::stop
};

struct ItemsetState {
  int64_t value = 0;         // U
  std::vector<char> chosen;  // per item
};

struct ItemsetResult {
  ItemsetEnd end = ItemsetEnd::Complete;
  std::vector<ItemsetState> best;  // the best first; after Complete these are the `keep` best families there are
  long long states = 0;   // entered, the first included
  long long priced = 0;   // children looked at
  long long work = 0;     // words looked at
};

// The search. Its work is added to this thread's count (core/work.hpp) as it goes.
ItemsetResult itemset_search(const ItemsetInstance& in, const ItemsetOptions& options);

// What one solve of the caller did, for its line "Detector MILP_ITEMSET_ENUM=m (whole solve): ..." (the fields and their
// meaning: tools/regress_report.md). constructed: a point completed and checked; accepted: the answer is the search's
// proof.
struct ItemsetRecord {
  int attempts = 0, early_rejects = 0, recognized = 0, constructed = 0, budget_exhausted = 0, accepted = 0, fallbacks = 0;
  double scan_s = 0.0, action_s = 0.0;
  long long work = 0, peak_scratch_bytes = 0;
};

// Counts of this process so far, every solve and thread (nothing with the switch off), for the tests. looked: solves
// that read the model; recognized; and how the attempts ended, one each: a proof; a point passed on to the ordinary
// solve; no point; a limit or an interrupt of the solve. capped: searches at their cap; raised: bounds passed on;
// completions: sub-MIPs run for a point.
struct ItemsetCounts {
  long long looked = 0, recognized = 0, proven = 0, passed = 0, no_point = 0, stopped = 0, capped = 0, raised = 0,
            completions = 0;
};
ItemsetCounts itemset_enum_counts();

// The attempt of one solve. The solve is over with an answer; without one the ordinary solve goes on, on the rest of the
// work limit (as given where nothing was searched), with point as its start when it is not empty, and on `raised` in
// place of the model when that is set (the same columns, the bound added).
struct ItemsetAttempt {
  std::optional<SolveResult> answer;
  double work_limit = -1.0;
  std::vector<double> point;
  std::optional<Model> raised;
};
// found: the point of the proof, with its objective, before it is the answer.
ItemsetAttempt itemset_enum_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                  const Timer& timer, const Logger& log,
                                  const std::function<void(const std::vector<double>&, double)>& found,
                                  ItemsetRecord* record);

}  // namespace milp
