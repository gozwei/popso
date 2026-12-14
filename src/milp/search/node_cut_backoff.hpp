#pragma once
// MILP_NC_ZERO_BACKOFF=1 (T-0025): a worker backs off node cut blocks after a streak of blocks that
// closed none of the gap.
//
// A node's cut block is its pool cut rounds with their fresh separation (below the root, at any depth).
// T-0013 measured 57% of the block time at nodes whose rounds closed no gap and pruned nothing; it sits
// on instances where 94-100% of the blocks gain nothing (neos-1171737, supportcase18, turia), and none of
// the other controls reads the bound's movement (pool_interval reads prunes, sep_interval a shared
// window, MILP_MIR_NODE_YIELD selected c-MIR cuts).
//
// The rule, per worker and by counts only (deterministic mode keeps its results):
//  - a block is zero when it closed < 0.1% of the node's gap (cutoff - LP bound before the block) and
//    did not prune; without a finite cutoff (or with no gap left), when the bound moved by < 1e-6
//    relative;
//  - it pays when it pruned or closed >= 1% of the gap (without a cutoff: any movement beyond the zero
//    test); blocks in between change nothing;
//  - after kStreak zero blocks in a row (counting only those) the worker skips its next s blocks, s = 2
//    and twice as long after every further zero block, at most 64; a block that pays resets the streak
//    and s.

#include <algorithm>
#include <cmath>

namespace milp {

enum class CutBlockGain { Zero, Small, Paid };

// before: the node's LP bound when its block started; after: the LP bound after the block (its last
// optimal re-solve); cutoff: the cutoff when the block started (+inf without an incumbent).
inline CutBlockGain classify_cut_block(double before, double after, double cutoff, bool pruned) {
  if (pruned) return CutBlockGain::Paid;
  const double moved = after - before, scale = std::max(1.0, std::abs(before));
  const double gap = cutoff - before;
  if (std::isfinite(gap) && gap > 1e-9 * scale) {
    if (moved < 1e-3 * gap) return CutBlockGain::Zero;
    return moved >= 1e-2 * gap ? CutBlockGain::Paid : CutBlockGain::Small;
  }
  return moved < 1e-6 * scale ? CutBlockGain::Zero : CutBlockGain::Paid;
}

struct NodeCutBackoff {
  static constexpr int kStreak = 8, kFirst = 2, kMax = 64;
  int streak = 0;  // zero blocks since the last block that paid
  int skip = 0;    // the current back-off length s (0: none since the last block that paid)
  int left = 0;    // blocks still to skip

  // A node whose cut block is due: true if the block is skipped instead.
  bool skip_block() {
    if (left == 0) return false;
    --left;
    return true;
  }

  // What record() did, for the statistics.
  enum class Event { None, Started, Longer, Reset };

  Event record(CutBlockGain g) {
    if (g == CutBlockGain::Paid) {
      const bool was = skip > 0;
      streak = skip = left = 0;
      return was ? Event::Reset : Event::None;
    }
    if (g != CutBlockGain::Zero) return Event::None;
    streak = std::min(streak + 1, kStreak);
    if (streak < kStreak) return Event::None;
    const bool first = skip == 0;
    skip = first ? kFirst : std::min(kMax, 2 * skip);
    left = skip;
    return first ? Event::Started : Event::Longer;
  }
};

}  // namespace milp
