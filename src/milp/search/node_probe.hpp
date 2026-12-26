#pragma once
// What a probe by propagation alone would find at tree nodes (MILP_NODE_PROBE_STATS, off; statistics only; T-1160).
//
// At sampled nodes that are about to be branched on, each of the most fractional binaries is set to 0 and to 1 on a copy
// of the node's bounds and propagated by the rows, without an LP. A side that fails fixes the binary at the node; a bound
// of another column that both sides tighten holds at the node too. Counted beside that: the sides the LP probes of
// branching close at the same node, and the Work of the probes against the Work of the node's own LP. Nothing found is
// used, and no Work is charged: the tree and its Work stay those of the switch off.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/propagation.hpp"

namespace milp {

// The nodes looked at: every stride-th that is branched on at one of these depths, up to `most` of a tree (200 in all).
struct NodeProbeDepth {
  int depth, stride, most;
};
inline constexpr std::array<NodeProbeDepth, 3> kNodeProbeDepths{{{5, 1, 40}, {10, 4, 80}, {20, 4, 80}}};

// One sampled node.
struct NodeProbeNode {
  int depth = 0;
  long long id = -1;
  int binaries = 0;    // probed
  int failing = 0;     // of these, with a side that fails
  int sides = 0;       // the sides that fail
  int lp_sides = 0;    // of these, closed by an LP probe of the node too
  int bounds = 0;      // bounds of other columns that both sides of a binary tighten (neither side fails), each once
  int int_bounds = 0;  // of these, of integer columns
  bool closed = false;     // a binary fails on both sides, or the bounds the children start from do
  bool lp_closed = false;  // the LP probes closed the node
  long long work = 0;      // of the probes
  long long lp_work = 0;   // of the node's LP

  // Something the LP probes did not give (a node they closed needs nothing more).
  bool gives() const { return !lp_closed && (sides > lp_sides || bounds > 0); }
  // ... at under a tenth of the node LP's Work.
  bool counts() const { return gives() && 10 * work < lp_work; }
};

// A worker's counter: its propagator and its copy of the bounds.
class NodeProbe {
 public:
  static constexpr size_t kBinaries = 20;

  explicit NodeProbe(const MipProblem& p, std::shared_ptr<const SparseMatrix> rows = nullptr)
      : p_(p), prop_(p, std::move(rows)) {}

  // Whether to look at this node of the tree; workers: how many share the tree's samples. The answer depends on this
  // worker's own nodes only, so a deterministic search takes the same ones every time.
  bool take(int depth, int workers) {
    for (size_t k = 0; k < kNodeProbeDepths.size(); ++k) {
      const NodeProbeDepth& d = kNodeProbeDepths[k];
      if (d.depth != depth) continue;
      if (seen_[k]++ % d.stride != 0 || taken_[k] >= std::max(1, d.most / std::max(1, workers))) return false;
      ++taken_[k];
      return true;
    }
    return false;
  }

  // Probes with the settings of `like`, the node's propagator, on copies of its bounds lb, ub. fracs: the fractional
  // columns of its LP point with their fractions. fixed: the columns whose bounds changed after the node's propagation
  // (by reduced costs): the children propagate these today, so the probes start from what that gives.
  void run(const DomainPropagator& like, double cutoff, const std::vector<double>& lb, const std::vector<double>& ub,
           const std::vector<std::pair<Index, double>>& fracs, const std::vector<Index>& fixed) {
    node_ = {};
    probed_.clear();
    prop_.continuous = like.continuous;
    prop_.robust = like.robust;
    prop_.objective = like.objective;
    prop_.work_limit = like.work_limit;
    if (like.row_ub().size() > static_cast<size_t>(p_.num_rows())) prop_.enable_objective();
    prop_.set_objective_cutoff(cutoff);
    lb_ = lb, ub_ = ub;
    pick(fracs);
    // The binaries' own rows as well: what they give at the node's bounds is no find of a probe.
    seeds_ = fixed;
    for (const Side& s : probed_) seeds_.push_back(s.col);
    touched_.clear();
    const bool open = prop_.propagate(lb_, ub_, seeds_, touched_);
    base_lb_ = lb_, base_ub_ = ub_;
    if (!open) {
      node_.closed = true;
      probed_.clear();
      return;
    }
    const size_t n = lb_.size();
    if (stamp_.size() != n) stamp_.assign(n, 0), low_.resize(n), found_.assign(n, 0);
    for (Side& s : probed_) {
      if (base_lb_[s.col] == base_ub_[s.col]) continue;  // fixed by what the children propagate anyway
      ++node_.binaries;
      ++tick_;
      s.fails[0] = !side(s.col, 0.0);
      if (!s.fails[0]) {
        for (Index k : touched_) stamp_[k] = tick_, low_[k] = {lb_[k], ub_[k]};
      }
      undo(s.col);
      s.fails[1] = !side(s.col, 1.0);
      if (!s.fails[0] && !s.fails[1]) {
        for (Index k : touched_) both(s.col, k);
      }
      undo(s.col);
      node_.failing += s.fails[0] || s.fails[1];
      node_.sides += s.fails[0] + s.fails[1];
      node_.closed = node_.closed || (s.fails[0] && s.fails[1]);
    }
    for (Index k : marked_) found_[k] = 0;
    marked_.clear();
  }

  // An LP probe pair of branching at the same node: whether it closed the sides of column j.
  void lp_pair(Index j, bool down, bool up) {
    for (Side& s : probed_) {
      if (s.col == j) s.lp[0] = s.lp[0] || down, s.lp[1] = s.lp[1] || up;
    }
  }

  // The node's counts, once branching has made its LP probes.
  NodeProbeNode finish(int depth, long long id, bool lp_closed, long long lp_work) {
    node_.depth = depth, node_.id = id, node_.lp_closed = lp_closed, node_.lp_work = lp_work;
    for (const Side& s : probed_) node_.lp_sides += (s.fails[0] && s.lp[0]) + (s.fails[1] && s.lp[1]);
    return node_;
  }

  // The copy as the last run left it, and the bounds its probes started from (tests: equal after every run).
  const std::vector<double>& copy_lb() const { return lb_; }
  const std::vector<double>& copy_ub() const { return ub_; }
  const std::vector<double>& base_lb() const { return base_lb_; }
  const std::vector<double>& base_ub() const { return base_ub_; }

 private:
  struct Side {
    Index col;
    bool fails[2] = {false, false};  // at 0, at 1
    bool lp[2] = {false, false};     // closed by an LP probe
  };

  // The most fractional binaries of the node, ties by column.
  void pick(const std::vector<std::pair<Index, double>>& fracs) {
    order_.clear();
    for (const auto& [j, f] : fracs) {
      if (p_.is_int[j] && lb_[j] == 0.0 && ub_[j] == 1.0) order_.emplace_back(-std::min(f, 1.0 - f), j);
    }
    std::sort(order_.begin(), order_.end());
    if (order_.size() > kBinaries) order_.resize(kBinaries);
    for (const auto& o : order_) {
      Side s;
      s.col = o.second;
      probed_.push_back(s);
    }
  }

  // False: column j at v fails. The copy keeps the side's bounds until undo(j).
  bool side(Index j, double v) {
    lb_[j] = ub_[j] = v;
    seeds_.assign(1, j);
    touched_.clear();
    const bool open = prop_.propagate(lb_, ub_, seeds_, touched_);
    node_.work += prop_.last_work;
    return open;
  }
  void undo(Index j) {
    lb_[j] = base_lb_[j], ub_[j] = base_ub_[j];
    for (Index k : touched_) lb_[k] = base_lb_[k], ub_[k] = base_ub_[k];
  }

  // Column k after binary j's up side; its down side is in low_ when it touched k as well.
  void both(Index j, Index k) {
    if (k == j || stamp_[k] != tick_) return;
    const bool lower = std::min(low_[k].first, lb_[k]) > base_lb_[k], upper = std::max(low_[k].second, ub_[k]) < base_ub_[k];
    const int now = (lower ? 1 : 0) | (upper ? 2 : 0), add = now & ~found_[k];
    if (add == 0) return;
    if (found_[k] == 0) marked_.push_back(k);
    found_[k] = static_cast<unsigned char>(found_[k] | add);
    const int fresh = (add & 1) + (add >> 1);
    node_.bounds += fresh;
    if (p_.is_int[k]) node_.int_bounds += fresh;
  }

  const MipProblem& p_;
  DomainPropagator prop_;
  std::array<long long, kNodeProbeDepths.size()> seen_{};
  std::array<int, kNodeProbeDepths.size()> taken_{};
  NodeProbeNode node_;
  std::vector<Side> probed_;
  std::vector<std::pair<double, Index>> order_;
  std::vector<double> lb_, ub_, base_lb_, base_ub_;
  std::vector<Index> seeds_, touched_, marked_;
  std::vector<long long> stamp_;                // the binary whose down side touched the column last (tick_)
  std::vector<std::pair<double, double>> low_;  // and the column's bounds there
  std::vector<unsigned char> found_;            // bounds of the column counted at this node: 1 lower, 2 upper
  long long tick_ = 0;
};

// The sampled nodes of every search of this process (tests).
struct NodeProbeTotals {
  std::atomic<long long> nodes{0}, sides{0}, lp_sides{0}, bounds{0};
};
inline NodeProbeTotals& node_probe_totals() {
  static NodeProbeTotals t;
  return t;
}

}  // namespace milp
