#pragma once
// MILP_BALANCE_SPLIT (T-0745; 3 by default since T-0993; 0: nothing is read or scanned): items that each choose one of K
// bins, counts of categories of items in every bin, and one paid binary per category that allows its counts to miss a common target.
//
//   min sum_g A_g,  sum_k x_ik = 1 for every item i,  F_gk - sum_{i in g} x_ik = 0 for every category g and bin k,
//   F_gk - A_g <= t_g  and  F_gk + A_g >= t_g  (|F_gk - t_g| <= A_g) for every category with an indicator A_g,
//   x and A binary, F integer within bounds of its own.
//
// Categories without an indicator (the bins' totals, say) have their counts' bounds only. Every item has one choice in every
// bin; which choices share a bin is read from the count rows (the choices that one count row adds up are in one bin), not
// from names or the order of the columns.
//
// The proof (modes 1 and 3). sum_k F_gk = sum_{i in g} sum_k x_ik = |g| at every point of the model, since each count row of
// g holds each member's choice of its bin once and each item takes exactly one choice. A_g = 0 asks F_gk = t_g in every bin,
// so |g| = K t_g and t_g within the bounds of every F_gk. Where either fails, A_g = 1 at every point: its lower bound is
// set to 1 before presolve. Equal sizes prove nothing (overlapping categories may still keep a count off its target).
//
// The point (modes 2 and 3). The proven indicators at 1 and every other at 0, taken as targets only: per category a common
// interval of counts per bin. The bins are halved again and again; the items of a node are split between its halves so that
// every category's count on the left side lies where both sides can still meet their intervals, by random swaps across the
// split that lower the distance to those ranges. A point is a guess for the search (SearchOptions::candidate), checked against
// every bound and row of the model in integers before it is offered; that none was found says nothing about the model.

#include <cstdint>
#include <functional>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/heuristics/pack_repair.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// 1: the proof alone. 2: the point alone (its targets from the proof, nothing fixed). 3: both. Read once per process.
int balance_split_mode();
// Tests: mode >= 0 overrides the environment for the whole process; -1 goes back to it.
void set_balance_split_mode(int mode);

// MILP_DEBUG_BALANCE_SPLIT, for the control of the exact tests only (tests/test_balance_split.cpp, tools/adversary.sh
// balance): the proof with one step broken. 1: an indicator whose category's sizes agree fixed to 0 (equality taken for
// perfect balance); 2: a member missing from one bin's count row not looked for; 3: a target at a count's bound taken
// for outside it; 4: a count with one side of its deviation only accepted; 5: an item's choices summed to at most 1 accepted.
int balance_split_break();
void set_balance_split_break(int step);  // as set_balance_split_mode

struct BalanceSplitLimits {
  static constexpr Index kMaxCategories = 64;  // with the ones without an indicator (one bit each in a 64-bit mask)
  static constexpr Index kMaxBins = 64;
  static constexpr long long kMaxSide = 1LL << 40;  // of the targets and the counts' bounds
  Index max_items = 1 << 20;
  Index max_cols = 1 << 24;
  Index max_rows = 1 << 22;
  Index max_nnz = 1 << 25;
  long long max_scratch_bytes = 512LL << 20;  // of balance_split_scratch_bound, before anything is allocated
  // The construction: swaps tried per split (each pair sampled counts), a split ends without improvement after
  // `stagnation` of them, and at most `attempts` shuffles per split; `budget`: sampled pairs and moves of the whole call.
  long long split_iterations = 10000;
  long long stagnation = 4000;
  int attempts = 3;
  long long budget = 20000000;
  int pairs = 100;   // sampled per step
  int retries = 4;   // per endpoint, for one outside the category
  double uphill = 0.11;  // the chance to take a step that adds 1 or 2
  // The solve's limits: asked with the work of this call so far, true to give up.
  std::function<bool(long long work)> stop;
};

// The recognised model.
struct BalanceSplitInstance {
  Index items = 0, bins = 0;
  std::vector<Index> choice;  // items x bins: the column of item i in bin k
  // Categories: those with an indicator first (paid), then the others.
  Index paid = 0;
  std::vector<Index> indicator;              // per paid category: A_g
  std::vector<long long> target;             // per paid category: t_g
  std::vector<Index> size;                   // per category: |g|
  std::vector<Index> count;                  // categories x bins: F_gk
  std::vector<long long> count_lb, count_ub;  // categories x bins: F_gk's bounds within [0, kMaxSide]
  std::vector<std::uint64_t> member;         // per item: its categories
  Index categories() const { return static_cast<Index>(size.size()); }
};

// What the reading and the construction can take at most (the tables that BalanceSplitReport::scratch_bytes counts), from
// p's sizes alone: models above limits.max_scratch_bytes are refused before anything is allocated.
long long balance_split_scratch_bound(const MipProblem& p);

// Null if p has this form, else what does not fit; *early: refused before anything was allocated. *work: entries looked at.
const char* balance_split_read(const MipProblem& p, const BalanceSplitLimits& limits, BalanceSplitInstance* out,
                               long long* work, bool* early, long long* scratch_bytes = nullptr);

// Per paid category: 0 nothing proven, 1 |g| != K t_g, 2 t_g outside some F_gk's bounds (only where 1 does not hold).
std::vector<int> balance_split_prove(const BalanceSplitInstance& in, int broken = 0);

// The construction on the targets: per item its bin (empty: none found).
struct BalanceSplitPlacement {
  std::vector<Index> bin;
  long long splits = 0, iterations = 0, moves = 0, work = 0;
  int shuffles = 0;
  bool capped = false;  // the budget or the solve's limits ended it
  const char* reason = nullptr;
};
// lo, hi: per category, the interval of counts per bin.
BalanceSplitPlacement balance_split_place(const BalanceSplitInstance& in, const std::vector<long long>& lo,
                                          const std::vector<long long>& hi, std::uint64_t seed,
                                          const BalanceSplitLimits& limits);

struct BalanceSplitReport {
  bool early = false, recognised = false;
  const char* reason = nullptr;  // what does not fit (not recognised), or why there is no point
  Index items = 0, bins = 0, paid = 0, others = 0;
  // The proof: indicators proven 1, by their witness; of them, already at 1 in the model; fixed here.
  Index by_size = 0, by_bounds = 0, already = 0, fixed = 0;
  bool tried_point = false;
  BalanceSplitPlacement placed;  // without its bins
  bool invalid = false;          // the point failed the check against the model
  std::vector<Index> fixed_cols;   // the indicators whose lower bound went to 1 here
  std::vector<Index> zeroed_cols;  // MILP_DEBUG_BALANCE_SPLIT=1 only: those whose upper bound went to 0 (wrong)
  std::vector<double> x;          // the point in the model's columns (empty: none)
  double objective = kInf;
  long long scan_work = 0, work = 0;
  double scan_seconds = 0.0, seconds = 0.0;
  long long scratch_bytes = 0;
};

// All of it on p: the proof in modes 1 and 3 (the indicators' lower bounds in p set to 1), the point in modes 2 and 3 if
// `point`. The caller adds scan_work and work to the thread's count.
BalanceSplitReport balance_split(MipProblem& p, int mode, bool point, std::uint64_t seed,
                                 const BalanceSplitLimits& limits = {});

// Counts over the process (solve() prints the difference over a solve).
struct BalanceSplitCounts {
  long long scans = 0, early = 0, recognised = 0;
  long long proofs = 0;     // models with an indicator fixed here
  long long fixed = 0, already = 0;  // indicators
  long long tried = 0;      // constructions
  long long points = 0;     // points handed to a search
  long long misses = 0;     // constructions without a point (a split that found no swap)
  long long capped = 0;     // ended by a budget or the solve's limits
  long long invalid = 0;
  long long used = 0;       // models with a fixing or a point taken
  long long lost = 0, refused = 0, accepted = 0;  // of the points, as in PackRepairCounts
  long long scan_work = 0, work = 0;
  long long scan_ns = 0, ns = 0;
  long long scratch_bytes = 0;  // summed over the scans (a solve makes one at most)
};
BalanceSplitCounts balance_split_counts();
void count_balance_split(const BalanceSplitReport& r);
extern const CandidateOrigin kBalanceSplitOrigin;  // its points in the search's log and counts

// Tests: called with the point in the model's columns before the check against the model. Not thread-safe; empty in every
// other run.
struct BalanceSplitHooks {
  std::function<void(std::vector<double>&)> constructed;
};
BalanceSplitHooks& balance_split_hooks();

}  // namespace milp
