#pragma once
// Branching scores, the strong-branching stopping rule and the reuse of probe LP points (SbReuse).
//
// Score corrections after P. Shah, S. S. Dey, "Improving Full Strong Branching Decisions by
// Incorporating Additional Information", arXiv:2507.09455 (2025):
//  - efficacious gains: a child's objective gain counts at most the primal-dual gap G of the node
//    (cutoff - node LP objective): a gain beyond G prunes the child, more does not help; an
//    infeasible child counts G;
//  - min/max exponents: q_min^0.3 q_max^0.7 instead of the product q_min q_max;
//  - last-assignment asymmetry: with a = (n_dn - n_up) / (n_dn + n_up) over the leaves whose last
//    branching went down / up, the score gets a factor q_up^(eta a) if a > 0, else q_dn^(-eta a)
//    (eta = 0.15); the leaves counted are the infeasible or integral ones, or all leaves while
//    those are under 5% of all (the paper's PA-LA rule).
//
// Probabilistic lookahead after G. Mexi, S. Shamsi, M. Besancon, P. Le Bodic, "Probabilistic
// Lookahead Strong Branching via a Stochastic Abstract Branching Model", CPAIOR 2024
// (arXiv:2312.07041): the geometric-mean gains g of the candidates probed at a node are a sample of
// a distribution with a point mass p0 at zero and a fitted continuous part (exponential or Pareto,
// maximum likelihood); a candidate with gain g closes the gap G with a single-variable tree of depth
// d = ceil(G / g), 2^(d+1) - 1 nodes, and each strong-branching call costs 2 nodes. Probing one more
// candidate is worth it iff the expected tree size afterwards (best depth min(d*, D) of the new
// sample D, plus its 2 nodes) is below the current one: sum_{d < d*} P(D = d) (2^d* - 2^d) > 1.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "milp/core/types.hpp"

namespace milp {

struct BranchScoreRule {
  bool cap = false;     // gains capped at gap (efficacious gains)
  bool minmax = false;  // q_min^0.3 q_max^0.7 instead of the product
  double gap = kInf;    // cutoff - node objective (kInf: no incumbent, nothing is capped)
  double a_dn = 0.0, a_up = 0.0;  // asymmetry exponents (at most one positive)
  static constexpr double kEps = 1e-6;
  bool plain() const { return !cap && !minmax && a_dn == 0.0 && a_up == 0.0; }
};

// Score of a candidate with (estimated or probed) child gains dn, up >= 0 (kInf: child pruned).
// The plain rule is the product max(dn, eps) max(up, eps).
inline double branch_score(double dn, double up, const BranchScoreRule& r) {
  constexpr double eps = BranchScoreRule::kEps;
  double qd = std::max(dn, eps), qu = std::max(up, eps);
  if (r.plain()) return qd * qu;
  if (r.cap) {
    const double cap = std::max(r.gap, eps);
    qd = std::min(qd, cap), qu = std::min(qu, cap);
  }
  double s = r.minmax ? std::pow(std::min(qd, qu), 0.3) * std::pow(std::max(qd, qu), 0.7) : qd * qu;
  if (r.a_dn > 0.0) s *= std::pow(qd, r.a_dn);
  if (r.a_up > 0.0) s *= std::pow(qu, r.a_up);
  return s;
}

// Last-assignment exponents from the leaf counts by the direction of their last branching:
// inf_* = infeasible or integral leaves, all_* = all leaves (pruned by bound too). PA-LA: the
// infeasible / integral leaves decide once there are at least min_leaves of them and they make up
// at least 5% of all leaves; else all leaves (rebalancing), if there are min_leaves of those.
inline void asymmetry_exponents(double inf_dn, double inf_up, double all_dn, double all_up, double eta,
                                double min_leaves, double* a_dn, double* a_up) {
  *a_dn = *a_up = 0.0;
  const double ni = inf_dn + inf_up, na = all_dn + all_up;
  double dn, up;
  if (ni >= min_leaves && ni >= 0.05 * na) dn = inf_dn, up = inf_up;
  else if (na >= min_leaves) dn = all_dn, up = all_up;
  else return;
  const double a = (dn - up) / (dn + up);
  if (a > 0.0) *a_up = eta * a;
  else *a_dn = -eta * a;
}

// Strong-branching probe pair of one candidate. probe(dir) (dir -1 down, +1 up) solves that child's LP and returns its
// gain (kInf: infeasible or cut off). Default: down, then up. With pair_stop (MILP_SB_PAIRSTOP=1) the side with fewer
// pseudocost observations n_dn / n_up goes first (ties: down), and when its gain is infinite the other side is not
// probed: a candidate with a cut-off child is branched on at once, whatever the other side gives, so that probe
// would only be discarded (the other child solves the same LP). The skipped side's gain stays 0 (finite), so the
// caller takes the one-side-cut-off path; when that child is infeasible too, its own LP prunes it.
struct ProbePair {
  double dn = 0.0, up = 0.0;
  int skipped = 0;  // the direction not probed (-1 down, +1 up); 0: both probed
};

template <class Probe>
ProbePair probe_pair(bool pair_stop, int n_dn, int n_up, Probe&& probe) {
  ProbePair r;
  if (pair_stop && n_up < n_dn) {
    r.up = probe(1);
    if (is_finite(r.up)) r.dn = probe(-1);
    else r.skipped = -1;
  } else {
    r.dn = probe(-1);
    if (pair_stop && !is_finite(r.dn)) r.skipped = 1;
    else r.up = probe(1);
  }
  return r;
}

// The bound a strong-branching child gets from its probe's gain over the parent's LP objective obj (the root's
// root_sb_bound_, its children, MILP_SB_BOUNDS): obj + gain, the gain max(z - obj, 0) with z the probe's safe bound,
// valid with obj confirmed by the parent's safe bound. lazy (MILP_CUT_ROWTOL=128, T-0262): obj is the tight LP's
// objective, D (the carried cut rows' charge) above the parent's bound, so a gain of 0 proves no more than that bound:
// -inf, no lift. A positive gain is z's own (z > obj), valid as it stands.
// The sum is not z: the gain is rounded at the size of obj, and so is the sum. Where |obj| is much larger than z, obj +
// gain can lie above z by up to an ulp of obj and cut the child's optimum off (T-0684: obj = -2^48, z = -2^-8, the sum
// 0). MILP_SB_ABS_BOUND (the default) hands on z itself, next to the gain, which then only ranks the candidates; this
// form is its value 0, and the one the counter holds against z.
inline double sb_child_bound(double obj, double gain, bool lazy) {
  if (lazy && !(gain > 0.0)) return -kInf;
  return obj + gain;
}

// Whether a child's bound rebuilt as parent plus gain differs from the bound by the probe's own LP bound by more than
// 1e-9, relative where that is above 1 (the counter of MILP_SB_ABS_BOUND, sb_abs_counts).
inline bool sb_bounds_differ(double by_gain, double by_abs) {
  if (by_gain == by_abs) return false;
  return !is_finite(by_gain) || !is_finite(by_abs) ||
         std::abs(by_gain - by_abs) > 1e-9 * std::max(1.0, std::abs(by_abs));
}

// Reliability threshold of the strong-branching candidates (select_branch, MILP_SB_DYN 2) from a worker's probe
// iterations sb against its budget: rel while sb is at most half the budget, falling linearly to min_rel at the
// budget; beyond it min_rel (default: a candidate without an observation is probed for ever), or 0 with stop
// (MILP_SB_STOP, T-0306): no candidate is probed, the choice rests on the pseudocosts (the average pseudocost of
// the direction for a candidate without observations), as SCIP's relpscost and HiGHS do.
inline int sb_reliability(double sb, double budget, int rel, int min_rel, bool stop) {
  if (sb > budget) return stop ? 0 : min_rel;
  if (sb > 0.5 * budget) return min_rel + static_cast<int>(std::lround((rel - min_rel) * (budget - sb) / (0.5 * budget)));
  return rel;
}

// The probe iteration budget SCIP (branch_relpscost.c: sbiterquot 0.5, sbiterofs 100000, both times
// sbiterquotrestart 0.25 while at most sbiterrestarts 2 restarts happened) and HiGHS (HighsSearch.cpp: 100000 +
// iterations / 2, divided by 4 while restarts <= 2) share: 0.125 x node LP iterations + 25000, after more than two
// restarts 0.5 x + 100000; root probes are not charged. popso's budget is per worker (deterministic mode stays
// reproducible): one worker's share of `workers` is the budget of its own node LP iterations plus an equal part of
// the root LP's (node_iters below the root, root_iters the root LP's initial solve and cut loop), with an equal
// part of the offset, so that the workers' budgets add up to the shared one.
inline double sb_budget_shared(double node_iters, double root_iters, int restarts, int workers) {
  const double quot = restarts <= 2 ? 0.125 : 0.5, ofs = restarts <= 2 ? 25000.0 : 100000.0;
  const double n = static_cast<double>(std::max(1, workers));
  return quot * (node_iters + root_iters / n) + ofs / n;
}

// Probabilistic lookahead: the gains of the candidates probed at one node.
class LookaheadSample {
 public:
  void clear() { k_ = zeros_ = 0, sum_ = sum_log_ = 0.0, min_ = kInf; }
  // Geometric-mean gain of a probed candidate (both children finite).
  void add(double g) {
    if (!(g > 1e-9)) {
      ++zeros_;
      return;
    }
    ++k_;
    sum_ += g;
    sum_log_ += std::log(g);
    min_ = std::min(min_, g);
  }
  int nonzero() const { return k_; }
  int size() const { return k_ + zeros_; }

  // P(g >= x) under the fitted distribution (dist 0: exponential, 1: Pareto).
  double survival(double x, int dist) const {
    const int n = k_ + zeros_;
    if (n == 0 || k_ == 0) return 0.0;
    const double nz = static_cast<double>(k_) / n;
    if (x <= 0.0) return nz;
    if (dist == 0) return nz * std::exp(-x * k_ / sum_);
    if (x <= min_) return nz;
    // MLE: x_m = min, alpha = k / sum ln(g / x_m); all gains equal: a point mass at x_m.
    const double s = sum_log_ - k_ * std::log(min_);
    if (s <= 1e-12) return 0.0;
    const double alpha = k_ / s;
    return nz * std::exp(-alpha * std::log(x / min_));
  }

  // Whether probing one more candidate is expected to shrink the tree (see the file comment), for
  // the gap G and the best geometric-mean gain best_g found so far.
  bool worth_more(double G, double best_g, int dist) const {
    if (!(G > 0.0) || !std::isfinite(G)) return true;  // no incumbent: no model
    if (best_g >= G) return false;                      // the best candidate closes the gap
    if (!(best_g > 0.0)) return survival(0.0, dist) > 0.0 || size() == 0;
    const double ds = std::ceil(G / best_g);
    if (ds > 1000.0) return survival(G / (ds - 1.0), dist) > 0.0;
    const int dstar = static_cast<int>(ds);
    if (dstar <= 1) return false;
    // V = sum_{d < d*} P(D = d) (1 - 2^(d - d*)), P(D <= d) = P(g >= G / d).
    const double p_less = survival(G / (dstar - 1), dist);
    double near = 0.0;
    for (int d = std::max(1, dstar - 60); d < dstar; ++d) {
      const double pd = survival(G / d, dist) - (d > 1 ? survival(G / (d - 1), dist) : 0.0);
      near += std::max(pd, 0.0) * std::ldexp(1.0, d - dstar);
    }
    return p_less - near > std::ldexp(1.0, -dstar);
  }

 private:
  int k_ = 0, zeros_ = 0;
  double sum_ = 0.0, sum_log_ = 0.0, min_ = kInf;
};

// Strong-branching reuse (MILP_SB_REUSE, off), HiGHS's two rules (HiGHS 1.16 dev, mip/HighsSearch.cpp):
//  (a) A probe LP solved to optimality with objective gain g over the node LP: a candidate that is integral at its
//      floor in that LP point has a down child whose LP contains the point (a probe changes one column's bounds), so
//      its down gain is at most g; at its ceiling, likewise its up gain (analyzeSolution, :417-536). A gain within
//      the tolerance also counts as an observation of that direction, which then needs no probe at the node.
//  (b) A side whose known gain is at most m = max(tol, 1e-3 x the largest min(down, up) gain of the reliable and
//      probed candidates) needs no probe, and the candidate scores with both gains at most m (:344-393).
// A candidate is not probed when neither side needs a probe, or when both its gains are known (caps, the pseudocost
// of a side reliable by its observations) and its score with them is at most the best score (HiGHS probes only the
// candidate of the best score, an unknown side counting as infinite).
//
// SbReuse holds the caps of one node's candidates, by their position in the node's loop; nothing outlives the node.
class SbReuse {
 public:
  // The node's candidates by their values at the node, in the loop's order.
  void reset(const std::vector<double>& node_vals) {
    v_ = node_vals;
    const size_t n = v_.size();
    cap_dn_.assign(n, kInf), cap_up_.assign(n, kInf);
    zero_dn_.assign(n, 0), zero_up_.assign(n, 0);
  }
  // Caps and zero-gain marks from earlier LP points no longer hold (the node's bounds changed); the observations
  // already made stay with the pseudocosts.
  void clear_caps() {
    std::fill(cap_dn_.begin(), cap_dn_.end(), kInf), std::fill(cap_up_.begin(), cap_up_.end(), kInf);
    std::fill(zero_dn_.begin(), zero_dn_.end(), 0), std::fill(zero_up_.begin(), zero_up_.end(), 0);
  }
  size_t size() const { return v_.size(); }
  // A probe LP point with objective gain `gain`: xs[i] is candidate i's value at the point. Caps the candidates from
  // position `from` on: integral at the floor (within itol) caps the down gain, at the ceiling the up gain; a gain
  // within gtol marks the side (once per node) and calls obs(i, dir, gain). Returns the number of sides capped.
  template <class Obs>
  int add_point(size_t from, const double* xs, double gain, double itol, double gtol, Obs&& obs) {
    int capped = 0;
    for (size_t i = from; i < v_.size(); ++i) {
      if (xs[i] <= std::floor(v_[i]) + itol) {
        cap_dn_[i] = std::min(cap_dn_[i], gain), ++capped;
        if (gain <= gtol && !zero_dn_[i]) zero_dn_[i] = 1, obs(i, -1, gain);
      } else if (xs[i] >= std::ceil(v_[i]) - itol) {
        cap_up_[i] = std::min(cap_up_[i], gain), ++capped;
        if (gain <= gtol && !zero_up_[i]) zero_up_[i] = 1, obs(i, 1, gain);
      }
    }
    return capped;
  }
  double cap_dn(size_t i) const { return cap_dn_[i]; }
  double cap_up(size_t i) const { return cap_up_[i]; }
  bool zero_dn(size_t i) const { return zero_dn_[i] != 0; }
  bool zero_up(size_t i) const { return zero_up_[i] != 0; }

 private:
  std::vector<double> v_, cap_dn_, cap_up_;
  std::vector<char> zero_dn_, zero_up_;
};

// Whether a candidate the loop would probe can do without. kd / ku: its known gains (kInf: unknown); rel_dn / rel_up:
// sides that need no probe (reliable pseudocost, zero-gain observation); m: rule (b)'s threshold (negative: rule (b)
// off); best: the best score so far, the reliable candidates' included; score(dn, up): the candidate's score.
struct SbAnswer {
  bool probe = true;    // false: not probed, scored with dn / up
  bool rule_b = false;  // not probed only by rule (b)
  double dn = kInf, up = kInf;
};
template <class Score>
SbAnswer sb_answer(double kd, double ku, bool rel_dn, bool rel_up, double m, double best, Score&& score) {
  auto settled = [&](double d, double u, bool rd, bool ru) {
    return is_finite(d) && is_finite(u) && ((rd && ru) || score(d, u) <= best);
  };
  const bool clamp = m >= 0.0 && (kd <= m || ku <= m);
  const bool by_a = settled(kd, ku, rel_dn, rel_up);
  SbAnswer a;
  a.dn = clamp ? std::min(kd, m) : kd;
  a.up = clamp ? std::min(ku, m) : ku;
  const bool by_b = clamp && settled(a.dn, a.up, rel_dn || kd <= m, rel_up || ku <= m);
  a.probe = !by_a && !by_b;
  a.rule_b = by_b && !by_a;
  return a;
}

}  // namespace milp
