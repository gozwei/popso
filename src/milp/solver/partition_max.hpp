#pragma once
// MILP_PARTITION_MAX (T-0747; 1 by default since T-0898, 0: off; read once per solve): items put into bins of given sizes,
// where every item also has a load row whose highest load over the bins is paid, solved by going through the partitions in
// place of the tree search. The linear relaxation spreads every item evenly and sees the average load only, and the bins
// are interchangeable.
//
// The model, as read (before presolve, shifts or any other transformation), for n items (4 to 32) and q bins (2 or more):
// minimize the sum of z_1 .. z_n, no constant, over binaries x_jt without cost and continuous z_i in [0, U], with
//   n equations "the sum of x_jt over the bins t is 1", one for each item j;
//   q equations "the sum of x_jt over the items j is s_t", every s_t >= 2, their sum n, all equal but for at most one,
//   which is larger;
//   n q rows "z_i >= sum over j of W_ij x_jt - d", one for each i and each bin t, written either way round.
// W, d and U are integers >= 0, the same for every bin: the entries that are not there are compared too. Each row i of W has
// one largest entry, and these are in n different columns: that column is the item that the row i belongs to, and from here
// on has its number. Nothing else: every row, column and entry is one of these. Nothing is compared within a tolerance, and
// nothing is concluded from a name, from the order or from counts of entries.
//
// The cost of a partition. load_i(B) is the sum of W_ij over j in B. With the x given, the least z_i is the largest of 0 and
// load_i(B_t) - d over the bins, and the partition is a solution if none of these is above U. The search carries the largest
// of d and the loads, so a cost is the sum of these less n d, and U is a limit d + U on them.
//
// The bound. Let M_i be the largest of d and the loads of the bins already filled, S the items left, R_i the sum of W_ij
// over S, and r >= 1 the bins left. The loads of these bins add up to R_i, so one of them is at least ceil(R_i / r), and
// M'_i = max(M_i, ceil(R_i / r)) is at most what any completion pays for i. While a bin is being filled, holds P and takes k
// more items of S, its load is at least load_i(P) plus the k least W_ij left. (No W_ij is negative.)
//
// Equal bins. They can be exchanged without a change of the cost, so the larger bin, if there is one, is filled first, and
// each bin after it (or each bin) is the one that holds the least item left.
//
// Equal items. j and k are twins if exchanging columns j and k and rows j and k of W leaves all of W as it is: the diagonal
// entries, the two entries between them, and the rows and columns of both at every other item, are equal. All z have one
// cost, one U and one d, so exchanging twins in a partition only exchanges what is paid for the rows j and k. Being twins is
// an equivalence (the exchange of j and l is that of j and k, then k and l, then j and k). The rule: a bin takes of each
// class the first ones left.
//
// Both rules together lose no cost. Take any partition, and let the bins before the next one obey the rules already; S is
// what they leave. The next bin B is the larger one, or the one with the least item a of S. Exchange twins inside S so that
// B has as many of each class as before, but the first ones of S. No item outside S moves, so the bins before stay as they
// are, and the cost does. a is the first one of its class in S, and B had one of this class at least: so B still holds a,
// and is still the next bin. Repeat for the bins after it.
//
// What may be said: OPTIMAL only at the end of the whole enumeration, INFEASIBLE only there without any partition found (U
// too small). Every partition that becomes the best one is first checked on the model itself, its rows without any miss and
// its cost against the integer sum. A cap or a limit leaves at most such a point, and nothing about the bound.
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
int partition_max_mode();
// MILP_DEBUG_PARTITION_MAX, for the control of the exact tests only (tests/test_partition_max.cpp, tools/adversary.sh
// partition): breaks one step of the proof on purpose, so that the checks can be seen to fail. 1: the bound is one too high;
// 2: the loads of the first bin are taken for those of every bin, and the points' rows are not checked; 3: twins need equal
// columns only, their rows are not compared; 4: a cap reached is taken for the end of the enumeration; 5: U is left out, and
// the points' rows are not checked.
int partition_max_break();
// MILP_DEBUG_PARTITION_MAX_TRIALS=n, for the same tests: the cap on the sets priced (0: the default).
long long partition_max_debug_trials();

// The model in the form that the enumeration reads. Bin 0 is the larger one, if there is one.
struct PartitionInstance {
  static constexpr Index kMinItems = 4, kMaxItems = 32;
  Index items = 0, bins = 0;
  Index first = 0, size = 0;     // the size of bin 0, and of every other bin
  uint32_t offset = 0;           // d
  uint32_t highest = 0;          // the highest load allowed: d + U, or the largest row sum of W where that is less
  std::vector<uint16_t> weight;  // W_ij at i n + j
  std::vector<Index> cell;       // the column of x_jt at j q + t
  std::vector<Index> excess;     // the column of z_i
  size_t n() const { return static_cast<size_t>(items); }
  size_t q() const { return static_cast<size_t>(bins); }
  Index bin_size(size_t t) const { return t == 0 ? first : size; }
};

// The model's instance. False, with the reason, for any other model. *looked: the rows, columns and entries looked at. The
// numbers of rows, columns and entries come first; a model with others costs no more than that.
bool partition_max_read(const Model& model, PartitionInstance* out, const char** reason, long long* looked, int broken = 0);

// A partition: per item its bin. Its cost (nothing where a load is above the highest allowed), its full point, and the
// partition of a point whose x are all within 1e-6 of 0 or 1 and which is one; empty for any other.
std::optional<uint64_t> partition_max_cost(const PartitionInstance& in, const std::vector<Index>& bin);
std::vector<double> partition_max_point(const PartitionInstance& in, const std::vector<Index>& bin);
std::vector<Index> partition_max_bins(const PartitionInstance& in, const std::vector<double>& x);

// The caps. A set priced takes a few ns: all of kPartitionTrials some seconds, and the sixteenth part of them, after which a
// hopeless enumeration is given up (PartitionOptions::kProbe), some tenths of a second.
inline constexpr long long kPartitionTrials = 800'000'000;
inline constexpr long long kPartitionFirst = 1 << 20;  // choices of the first bin (8 bytes each), counted beforehand
inline constexpr long long kPartitionTrialWork = 7;

struct PartitionOptions {
  long long trials = kPartitionTrials;
  long long first = kPartitionFirst;
  // The estimate that ends a hopeless enumeration early: once 1/kProbe of the cap is used, the sets priced per choice of the
  // first bin so far, times the choices still to come, may not pass kOver times the cap. The choices come by rising bound, so
  // the later ones cost less than the earlier ones on the whole: kOver leaves room for that.
  static constexpr long long kProbe = 16, kOver = 4;
  bool estimate = true;
  // Asked at the start, every kPoll sets priced and after each better partition; true ends the enumeration.
  std::function<bool()> stop;
  // Each partition better than the best so far; it becomes the best one if this returns true. False ends the enumeration.
  std::function<bool(const std::vector<Index>& bin, uint64_t cost)> accept;
  // A known partition for debugging (empty: none): PartitionResult::lost names the first step that drops all partitions that
  // are the same up to the two rules, while it is better than the best one.
  std::vector<Index> witness;
  int broken = 0;
  // For tests and comparisons: each rule and the bound can be left out. look: every set priced, with the bins so far as sets
  // of items (the last one still open or just filled) and the bound, or no bound where a load is above the highest allowed.
  bool equal_bins = true, equal_items = true, bound = true;
  std::function<void(const std::vector<uint32_t>& bins, bool open, std::optional<uint64_t> bound)> look;
  static constexpr long long kPoll = 4096;
};

enum class PartitionEnd {
  Complete,  // the whole enumeration: the best partition is optimal, or there is none
  First,     // too many choices of the first bin: nothing was enumerated
  Trials,    // the cap
  Estimate,  // the cap would be passed by far
  Stopped,   // PartitionOptions::stop
  Refused,   // PartitionOptions::accept
};

struct PartitionResult {
  PartitionEnd end = PartitionEnd::Complete;
  bool has_point = false;
  uint64_t cost = 0;  // of the best partition, where there is one
  std::vector<Index> bin;
  long long trials = 0;         // sets priced, those of a bin still open included
  long long partials = 0;       // partial partitions: bins filled whose rest was enumerated
  long long first = 0;          // choices of the first bin, and those gone through
  long long first_done = 0;
  long long bytes = 0;          // of the list of these choices
  int classes = 0;              // of two or more twins
  const char* lost = nullptr;   // PartitionOptions::witness
};

// The enumeration. Its work is added to this thread's count (core/work.hpp) as it goes.
PartitionResult partition_max_search(const PartitionInstance& in, const PartitionOptions& options);

// What one solve of the caller did, for its line "Detector MILP_PARTITION_MAX=1 (whole solve): ..." (the fields and their
// meaning: tools/regress_report.md). accepted: the answer is the enumeration's proof, so not a point at a cap or a limit.
struct PartitionRecord {
  int attempts = 0, early_rejects = 0, recognized = 0, constructed = 0, budget_exhausted = 0, accepted = 0, fallbacks = 0;
  double scan_s = 0.0, action_s = 0.0;
  long long work = 0, peak_scratch_bytes = 0;
};

// Counts of this process so far, every solve and thread (nothing with the switch off), for the tests. looked: solves that
// read the model; tried: those that started an enumeration; and how it ended, one each: a proof, a cap or the estimate, a
// limit or an interrupt of the solve, a point that the model refused.
struct PartitionCounts {
  long long looked = 0, tried = 0, proven = 0, capped = 0, stopped = 0, refused = 0;
};
PartitionCounts partition_max_counts();

// The attempt of one solve. The solve is over with an answer; without one the ordinary solve goes on, on rest of the work
// limit (as given where nothing was enumerated) and with `point` as its start (empty: none).
struct PartitionAttempt {
  std::optional<SolveResult> answer;
  double work_limit = -1.0;
  std::vector<double> point;
};
// found: each better point, as it is found, with its objective.
PartitionAttempt partition_max_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                     const Timer& timer, const Logger& log,
                                     const std::function<void(const std::vector<double>&, double)>& found,
                                     PartitionRecord* record);

}  // namespace milp
