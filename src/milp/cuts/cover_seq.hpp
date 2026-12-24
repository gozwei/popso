#pragma once
// Sequential lifting of a minimal knapsack cover (MILP_COVER_SEQ, T-1070; off by default).
//
// The cover separator (cover.cpp) lifts a cover C of a knapsack sum_j w_j z_j <= B with the prefix sums of its weights,
// all other items at once. Here they are lifted one after the other, each against the capacity that is left beside it.
// With r = |C| - 1 the inequality sum_C z_j <= r holds. Let sum_S c_j z_j <= r be the inequality so far, over the
// items S lifted before (C included, c = 1 there), and k the next item, w_k <= B. If z_k = 0, nothing changes. If
// z_k = 1, the items of S have the capacity B - w_k left (the remaining items weigh something or nothing, never less),
// where they reach at most q = max { sum_S c_j z_j : sum_S w_j z_j <= B - w_k }. So c_k = r - q keeps the inequality
// valid: by induction, for the items in this order. q comes from a table of the least weight for each value of the
// left-hand side; an item enters it with its coefficient before the next one is lifted.
//
// Everything is in integers: the row's coefficients and side are integral, the capacity is rebuilt from them. The
// coefficients of the two liftings are never mixed: each cut stands for one lifting.

#include <cstdint>
#include <functional>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/cuts/cut.hpp"

namespace milp {

// MILP_COVER_SEQ (read once per process; 0 by default): 1 lifts the covers a second time, in the root cut loop of the
// main search's first root (no restart, no sub-MIP, no later stage), in rounds 2 to 4 when the cover separator's cuts
// of round 1 were violated and the round calls it anyway. set_cover_seq(mode): a test's override, 0 or 1, -1 the
// environment.
bool cover_seq_enabled();
void set_cover_seq(int mode);

constexpr size_t kCoverSeqItems = 64;             // the longest row side taken
constexpr int kCoverSeqLifted = 16;               // items lifted per cover
constexpr long long kCoverSeqTransitions = 100000;  // table entries set or read per call of the separator
constexpr int kCoverSeqFirstRound = 2, kCoverSeqLastRound = 4;
constexpr const char* kCoverSeqOrigin = "coverseq";  // Cut::origin (compare as strings)

// The tests' controls, each leaving out one step of the proof: Capacity lifts against a capacity one smaller than the
// row's, StaleTable does not enter a lifted item in the table, Complement leaves a complemented item's coefficient as it
// is when the item goes back to its column. set_cover_seq_break(None) is the separator.
enum class CoverSeqBreak : int { None = 0, Capacity = 1, StaleTable = 2, Complement = 3 };
void set_cover_seq_break(CoverSeqBreak b);
// For the tests: the separator's k-th look at the interrupt flags sees an interrupt (0: off; it looks before every
// cover, before every item and before it hands its cuts over).
void set_cover_seq_interrupt(long long k);

// The knapsack sum_k w_k z_k <= cap of the row side sum_k a_k x_k <= b over distinct binaries, z_k = 1 - x_k where
// a_k < 0. False unless every number is an integer below 2^53 in magnitude, no coefficient is 0 and no sum overflows.
bool cover_seq_knapsack(const std::vector<double>& a, double b, std::vector<std::int64_t>& w, std::int64_t& cap);

enum class CoverLift {
  Done,
  NoCover,  // the members marked are no minimal cover of two items or more
  Budget,   // the transitions ran out
  Stopped,  // stop() said so
};
// Lifts the cover {k : in[k]} over the other items in their order, at most max_lifted of them (items heavier than the
// capacity are passed over and not counted). Done: sum_k coef[k] z_k <= rhs holds at every binary point of the
// knapsack; otherwise coef says nothing. left: the transitions left, reduced by those used.
CoverLift cover_seq_lift(const std::vector<std::int64_t>& w, std::int64_t cap, const std::vector<char>& in,
                         std::vector<std::int64_t>& coef, std::int64_t& rhs, long long& left,
                         int max_lifted = kCoverSeqLifted, const std::function<bool()>& stop = {},
                         CoverSeqBreak brk = CoverSeqBreak::None);

// Statistics of the whole process. solve() prints what one solve added, while the switch is on.
struct CoverSeqCounts {
  long long loops = 0;        // cut loops where round 1 switched it on
  long long rounds = 0;       // rounds with the second lifting
  long long sides = 0;        // row sides on at most 64 binaries whose cover it was offered
  long long exact = 0;        // of them, with integral data
  long long covers = 0;       // of them, with a minimal cover of two items or more in integers
  long long hopeless = 0;     // covers that no lifting can bring above the side at this point (not lifted)
  long long lifted = 0;       // covers lifted to the end
  long long positive = 0;     // lifted coefficients above 0
  long long raised = 0;       // of them, above the prefix lifting's
  long long weaker = 0;       // lifted cuts nowhere above the prefix lifting's (not made)
  long long weaker_violated = 0;  // of them, below it somewhere and violated: then the ordinary cut is, by more
  long long violated = 0;     // cuts given to the pool
  long long budget = 0;       // calls that ran out of transitions
  long long stopped = 0;      // calls dropped for an interrupt
  long long transitions = 0, work = 0;
  // At the pool, after its cleaning.
  long long admitted = 0;     // cuts the pool took
  long long unique = 0;       // of them, equal to no other cut there (up to a factor)
  long long same_cover = 0, same_clique = 0, same_hull = 0, same_aggregated = 0, same_other = 0;  // the others: equal to
                              // a cut of this origin (the first that applies; aggregated: aggcover, cagg), or to
  long long same_self = 0;    // an earlier one of its own
  long long selected = 0;     // cuts added to the LP
  long long displaced = 0;    // cuts of the other origins that the selection takes without them, and does not with them
  long long binding = 0;      // after the round's re-solve
  long long in_final_lp = 0;  // in the LP the loop returns
};
CoverSeqCounts cover_seq_counts();
void add_cover_seq_counts(const CoverSeqCounts& c);

// What the loop sees of a round's pool: admitted, unique, same_* of `c` for the cuts that this round's separation put
// there (Cut::pool_id < 0; compared with all cuts in `pool`).
void count_cover_seq_pool(const std::vector<Cut>& pool, CoverSeqCounts& c);
bool is_cover_seq(const Cut& c);

// One call of the separator. offer() takes a cover as the prefix lifting has it; finish() lifts the covers offered, those
// with the least slack at the LP point first (ties: in the order offered), and appends the violated cuts.
class CoverSeqLifter {
 public:
  struct Item {
    Index j;
    double a;    // the row side's coefficient
    double z;    // LP value of z
    bool in;     // cover member
    double prefix;  // the prefix lifting's coefficient
  };
  void begin();
  // items: the row side sum a_j x_j <= b over binaries, all of them, in the order in which they are to be lifted.
  void offer(const std::vector<Item>& items, double b, bool exact);
  void finish(std::vector<Cut>& out);
  long long work() const { return work_; }  // of the last begin() to finish()

 private:
  struct Cover {
    size_t first, count;    // in items_, w_, in_
    std::int64_t cap;
    double slack;           // |C| - 1 - sum_C z
  };
  bool look();  // at the interrupt flags
  std::vector<Item> items_;
  std::vector<std::int64_t> w_;
  std::vector<Cover> covers_;
  CoverSeqCounts n_;
  long long work_ = 0;
  bool stopped_ = false;
};

}  // namespace milp
