#pragma once
// Strong branching's zero-gain ties decided by the two child LP points (MILP_SB_CHILD_TIE, off; T-1077).
//
// Where the LP is dual degenerate, both children of the best candidate can keep the node's objective, and so can those of
// other candidates: every score is then the floor's (branch_score.hpp) and the pass keeps the first of them. The probes
// have seen more than the gains: how many of the node's fractional columns each child's point leaves fractional. Among the
// candidates measured at the floor on both sides, the one whose worse child leaves the fewest is branched on; the winner
// of the pass stays when none leaves fewer.
//
// The counts choose a column and nothing else: no LP is added, and no count proves a bound, a fixing or integrality (a
// child's point can be fractional in columns the node's was integral in).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/branch_score.hpp"

namespace milp {

// The switch: 0 off, 1 on, 2 count only (the branchings where 1 would take another column; the tree stays the one of 0).
enum : int { kSbChildTieUse = 1, kSbChildTieCount = 2 };

// What one probe's LP point says; -1: not counted.
struct SbChildCount {
  int left = -1;  // the node's fractional columns that are fractional in the child's point too
  int full = -1;  // every fractional column of the child's point (count only: the check of the shorter count)
};

// What became of one branching.
enum class SbTie : unsigned char {
  None,         // no tie: the winner, or every other candidate, is not measured at the floor on both sides
  Even,         // a tie, every worse child leaves as many
  Kept,         // a tie the counts tell apart, the winner among those that leave the fewest
  Changed,      // a tie, another candidate leaves fewer and takes the winner's place
  Long,         // a tie, bypassed: the node has more than kMaxList fractional columns
  Interrupted,  // a tie, bypassed: a probe of the node failed or was stopped by the clock
  Rules,        // a tie, bypassed: another scoring or probing option acts at the node
  Symmetry,     // a tie, bypassed: symmetry reductions act at the node
};
inline constexpr int kSbTieKinds = 8;

// The candidates of one pass measured at the floor, in the pass's order, and the choice at its end.
class SbChildTie {
 public:
  static constexpr double kFloor = BranchScoreRule::kEps;
  static constexpr size_t kMaxList = 512;

  struct Choice {
    SbTie what = SbTie::None;
    size_t pos = 0;         // the candidate to branch on
    bool reversed = false;  // Changed, and the full counts put the winner's worse child below the new one's
  };

  // Whether a probe's gain is a measurement at the floor: its LP was solved to optimality and the gain counts as eps.
  static bool at_floor(double gain, bool exact) { return exact && gain >= 0.0 && gain <= kFloor; }

  void clear() { ties_.clear(), void_ = false; }
  // The candidate at pos was probed on both sides.
  void add(size_t pos, double dn, double up, bool ex_dn, bool ex_up, const SbChildCount& down, const SbChildCount& high) {
    if (!at_floor(dn, ex_dn) || !at_floor(up, ex_up)) return;
    ties_.push_back({pos, worse(down.left, high.left), worse(down.full, high.full)});
  }
  void interrupted() { void_ = true; }  // a probe gave no gain at all

  // The choice for the pass's winner at win.
  Choice choose(size_t win) const {
    const Tie* w = nullptr;
    for (const Tie& t : ties_) {
      if (t.pos == win) w = &t;
    }
    if (!w || ties_.size() < 2) return {SbTie::None, win};
    if (void_) return {SbTie::Interrupted, win};
    const Tie* best = w;
    bool even = true;
    for (const Tie& t : ties_) {
      if (t.left < 0) return {SbTie::Long, win};
      even = even && t.left == w->left;
      if (t.left < best->left) best = &t;  // the first of equal counts, and never one equal to the winner's
    }
    if (best == w) return {even ? SbTie::Even : SbTie::Kept, win};
    return {SbTie::Changed, best->pos, w->full >= 0 && best->full > w->full};
  }

  size_t ties() const { return ties_.size(); }

 private:
  struct Tie {
    size_t pos;
    int left, full;  // of the worse child; -1: not counted
  };
  static int worse(int a, int b) { return a < 0 || b < 0 ? -1 : std::max(a, b); }

  std::vector<Tie> ties_;
  bool void_ = false;
};

// Every search of this process with the switch on so far (tests).
struct SbChildTieTotals {
  std::atomic<long long> what[kSbTieKinds] = {};
  long long of(SbTie k) const { return what[static_cast<int>(k)].load(); }
};
inline SbChildTieTotals& sb_child_tie_totals() {
  static SbChildTieTotals t;
  return t;
}

}  // namespace milp
