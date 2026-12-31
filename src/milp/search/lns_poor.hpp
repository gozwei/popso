#pragma once
// MILP_LNS_POOR=<share> (T-1294 for T-1291's count; default 0: off): more work for the tree's sub-MIPs while the
// incumbent is poor (search/branch_and_bound.cpp: run_sub_mips, run_lns_more).
//
// Poor: more than kLnsPoorGap from the global bound, relative to the larger of the two, once the tree has done
// kLnsPoorStart units of work (core/work.hpp). From then on the sub-MIPs are paced by work alone, no longer by nodes and
// LP iterations: together they may use `share` of the work of the tree and themselves. A call goes on with further
// neighbourhoods until that share is used, each a RINS of the best point it knows and its node's LP point, and RINS may
// fix as little as kLnsPoorFloor of the integers after sub-MIPs that were searched completely (0.5 otherwise). The share
// is not strict in the default mode: a call's work is added at its end, and two calls that run at once (three threads or
// more, LnsState::boost) both get the whole remainder.
//
// The end of the poor phase does not give back the search without the switch (a tree restart starts afresh):
// - A call that is running goes on until its share is used: run_lns_more tests the work, not the gap.
// - The lowered cap on RINS's fixings (LnsState::rins_max) stays. A call that is not poor asks for 0.3 of the integers
//   fixed (SubMipLimits::min_fixed_fraction), so below that nearly every RINS is refused, and a refused one does not
//   adapt the cap. Each takes a turn of the sub-MIPs (T-1294's review, a constructed model: 37 in a row).
// - The LP iterations of the poor phase stay in the count that the usual pacing limits, so the next call can wait until
//   the tree has caught up (read in the code, not measured).
// T-1294's count was made with all of this; undoing it is another variant, with a count of its own.
//
// Why a call goes on: it starts only when a node ends. On rail01 (T-1291) calls of one neighbourhood each got 1.9 % of
// the work where 25 % was allowed, and 30 of 33 RINS sub-MIPs were empty at the old lowest rate.
//
// Optional search effort only: no fixing, bound or pruning follows from it, and a point enters as any sub-MIP's does.

#include <algorithm>
#include <cmath>

#include "milp/core/types.hpp"

namespace milp {

inline constexpr double kLnsPoorGap = 0.1, kLnsPoorStart = 1e10, kLnsPoorFloor = 0.1;

// The share from the switch's value: at most 0.9, 0 (off) where it is not positive.
inline double lns_poor_share(double value) { return value > 0.0 ? std::min(value, 0.9) : 0.0; }

// Whether the incumbent is poor. inc, bound: with the objective's offset; tree_work: the tree's without its sub-MIPs';
// start: kLnsPoorStart but for tests.
inline bool lns_poor(double inc, double bound, double tree_work, double start = kLnsPoorStart) {
  if (!is_finite(inc) || tree_work < start) return false;
  if (!is_finite(bound)) return bound < 0.0;
  return inc - bound > kLnsPoorGap * std::max({std::abs(inc), std::abs(bound), 1e-9});
}

// The work a call may use now, so that the sub-MIPs (sub_work so far) have `share` of tree_work + sub_work at its end
// (<= 0: none).
inline double lns_poor_left(double share, double tree_work, double sub_work) {
  return share / (1.0 - share) * tree_work - sub_work;
}

}  // namespace milp
