#pragma once
// Strong branching's unprobed winner held against the candidates measured at the node (MILP_SB_LOCAL_WIN, off; T-1069).
//
// The candidate loop (Search::select_branch) probes a few unreliable candidates and takes the largest score. A candidate
// it did not reach keeps its pseudocost prediction, often the average of other columns, and can win with a gain no probe
// of this node came near. Such a winner is held against the node's own measurements: each side of its prediction counts
// at most kFactor times the median gain of that side over the fully measured pairs (both children solved to optimality),
// and where the product then falls strictly below the best measured product, that measured candidate is branched on.
//
// The rule chooses a column and nothing else: no probe is made or left out, no pseudocost, bound or cutoff changes, and
// a prediction never becomes a bound. A reliable winner is left alone, its prediction being its own history.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/branch_score.hpp"

namespace milp {

// The switch: 0 off, 1 on, 2 count only (the branchings where 1 would take another column; the tree stays the one of 0).
enum : int { kSbLocalWinUse = 1, kSbLocalWinCount = 2 };

// What became of one branching.
enum class SbWin : unsigned char {
  Shut,         // the gate is shut: the winner was probed, every unreliable candidate was, or under two measured pairs
  Reliable,     // open, the winner reliable: left
  Kept,         // open, the winner holds against the measured pairs
  Changed,      // open, the best measured pair takes its place
  Numbers,      // open, bypassed: a gain, cap or product that is not finite
  Interrupted,  // open, bypassed: a probe of the node failed or was stopped by the clock
  Rules,        // open, bypassed: another scoring or probing option acts at the node
  Symmetry,     // open, bypassed: symmetry reductions act at the node
};
inline constexpr int kSbWinKinds = 8;

// The probes of one pass over a node's candidates, and the choice at its end. Positions are the candidates' places in the
// pass's order.
class SbLocalWin {
 public:
  static constexpr double kFactor = 4.0;
  static constexpr double kEps = BranchScoreRule::kEps;
  static constexpr size_t kMinPairs = 2;

  struct Choice {
    SbWin what = SbWin::Shut;
    size_t pos = 0;  // the candidate to branch on
  };

  void clear() { probed_.clear(), pairs_.clear(), void_ = false; }
  // The candidate at pos was probed with child gains dn / up. exact: both children were solved to optimality (a gain at
  // the iteration limit is a probe but no measurement).
  void add(size_t pos, double dn, double up, bool exact) {
    probed_.push_back(pos);
    if (exact) pairs_.push_back({pos, dn, up});
  }
  void interrupted() { void_ = true; }  // a probe gave no gain at all

  // Whether the pass's winner is a candidate to hold against the pairs. unreliable: the unreliable candidates of the pass.
  bool open(size_t win, size_t unreliable) const {
    return pairs_.size() >= kMinPairs && unreliable > probed_.size() &&
           std::find(probed_.begin(), probed_.end(), win) == probed_.end();
  }

  // The choice for the winner at win with the predicted gains dn / up it was scored with.
  Choice choose(size_t win, bool reliable, double dn, double up, size_t unreliable) {
    if (!open(win, unreliable)) return {SbWin::Shut, win};
    if (reliable) return {SbWin::Reliable, win};
    if (void_) return {SbWin::Interrupted, win};
    double best = -1.0;
    size_t at = win;
    for (const Pair& p : pairs_) {
      const double s = floored(p.dn) * floored(p.up);
      if (!std::isfinite(p.dn) || !std::isfinite(p.up) || !std::isfinite(s)) return {SbWin::Numbers, win};
      if (s > best) best = s, at = p.pos;  // the first of equal products
    }
    const double cd = cap(&Pair::dn), cu = cap(&Pair::up);
    if (!std::isfinite(dn) || !std::isfinite(up) || !std::isfinite(cd) || !std::isfinite(cu)) return {SbWin::Numbers, win};
    const double s = floored(std::min(dn, cd)) * floored(std::min(up, cu));
    if (!std::isfinite(s)) return {SbWin::Numbers, win};
    return s < best ? Choice{SbWin::Changed, at} : Choice{SbWin::Kept, win};
  }

  size_t probes() const { return probed_.size(); }
  size_t pairs() const { return pairs_.size(); }

 private:
  struct Pair {
    size_t pos;
    double dn, up;
  };
  static double floored(double g) { return std::max(g, kEps); }
  // kFactor times the median gain of one side over the pairs, plus the floor.
  double cap(double Pair::*side) {
    vals_.clear();
    for (const Pair& p : pairs_) vals_.push_back(p.*side);
    std::sort(vals_.begin(), vals_.end());
    const size_t h = vals_.size() / 2;
    const double median = vals_.size() % 2 != 0 ? vals_[h] : 0.5 * (vals_[h - 1] + vals_[h]);
    return kFactor * median + kEps;
  }

  std::vector<size_t> probed_;
  std::vector<Pair> pairs_;
  std::vector<double> vals_;
  bool void_ = false;
};

// Every search of this process with the switch on so far (tests).
struct SbLocalWinTotals {
  std::atomic<long long> what[kSbWinKinds] = {};
  long long of(SbWin k) const { return what[static_cast<int>(k)].load(); }
};
inline SbLocalWinTotals& sb_local_win_totals() {
  static SbLocalWinTotals t;
  return t;
}

}  // namespace milp
