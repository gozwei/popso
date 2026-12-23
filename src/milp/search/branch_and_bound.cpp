#include "milp/conic/infeasible.hpp"
#include "milp/conic/relaxation.hpp"
#include "milp/conic/socp.hpp"
#include "milp/search/branch_and_bound.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "milp/cuts/cut.hpp"
#include "milp/core/debug_crash.hpp"
#include "milp/core/exact_sum.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/core/heap_count.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/work.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/heuristics/diving.hpp"
#include "milp/heuristics/feaspump.hpp"
#include "milp/heuristics/fj.hpp"
#include "milp/heuristics/cdsearch.hpp"
#include "milp/heuristics/fpr.hpp"
#include "milp/heuristics/lattice.hpp"
#include "milp/heuristics/lmip.hpp"
#include "milp/heuristics/localsearch.hpp"
#include "milp/heuristics/pack_repair.hpp"
#include "milp/heuristics/rounding.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/lp/crossover.hpp"
#include "milp/lp/lp_fold.hpp"
#include "milp/lp/recession.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/implied_int.hpp"
#include "milp/search/band_ray.hpp"
#include "milp/search/branch_score.hpp"
#include "milp/search/conflict.hpp"
#include "milp/search/exact_repair.hpp"
#include "milp/search/lexred.hpp"
#include "milp/search/orbitope.hpp"
#include "milp/search/propagation.hpp"
#include "milp/search/impl_store.hpp"
#include "milp/search/symmetry.hpp"
#include "milp/search/genres.hpp"
#include "milp/search/node_store.hpp"
#include "milp/search/node_cut_backoff.hpp"
#include "milp/search/obj_cliques.hpp"
#include "milp/search/pool_arena.hpp"
#include "milp/search/quad_fold.hpp"
#include "milp/search/root_dive_budget.hpp"

namespace milp {

namespace {

// orbital_fixing_counts (branch_and_bound.hpp): every search adds its counters when it ends.
struct OrbitalFixingTotals {
  std::atomic<long long> root{0}, closure{0}, node{0}, probe{0}, pruned{0};
};
OrbitalFixingTotals& orbital_fixing_totals() {
  static OrbitalFixingTotals t;
  return t;
}

// accept_exact_counts (branch_and_bound.hpp): [site][0] refused, [site][1] taken by MILP_ACCEPT_EXACT's measure.
std::atomic<long long> g_accept_exact[3][2];
// MILP_ACCEPT_EXACT (T-0663): the points of x_in or the rounded point this thread's exact measure refused where the
// rounding allowance takes them (integral_point_closes tells such a refusal of a node's LP point by it), and the
// nodes given up on one (exact_refused_close; AcceptExactCounts::nodes) or split within the budget
// (exact_refused_gives_up; AcceptExactCounts::splits).
thread_local long long t_exact_refused = 0;
std::atomic<long long> g_accept_exact_nodes{0}, g_accept_exact_splits{0};
// MILP_ACCEPT_EXACT_FIXED: solve_fixed_reduced's Infeasible verdicts the rounding allowance would have withheld.
std::atomic<long long> g_accept_exact_verdicts{0};

// MILP_INT_SLACK_MARGIN: the points verified_point judged by it, and those it replaced by their rounded point.
std::atomic<long long> g_slack_margin_points{0}, g_slack_margin_rounded{0};

// round_miss_counts (branch_and_bound.hpp): MILP_ROUND_MISS's branchings and node LPs solved again.
std::atomic<long long> g_round_miss_branches{0}, g_round_miss_resolves{0};

// node_band_ray_counts (branch_and_bound.hpp).
std::atomic<long long> g_node_band_nodes{0}, g_node_band_failed{0}, g_node_band_sub{0}, g_node_band_asked{0};
std::atomic<long long> g_node_band_rays{0}, g_node_band_stops{0}, g_node_band_work{0};

// fixed_lp_safe_counts (branch_and_bound.hpp).
std::atomic<long long> g_fixed_safe_leaves{0}, g_fixed_safe_second{0}, g_fixed_safe_refused{0};
std::atomic<long long> g_fixed_safe_repaired{0}, g_fixed_safe_repaired_open{0};
std::atomic<long long> g_fixed_safe_point{0}, g_fixed_safe_refined{0};

// contobj_counts (branch_and_bound.hpp).
std::atomic<long long> g_contobj_points{0}, g_contobj_splits{0}, g_contobj_leaves{0};

// contradict_counts (branch_and_bound.hpp).
std::atomic<long long> g_contra_searches{0}, g_contra_root{0}, g_contra_tree{0}, g_contra_infeasible{0};
std::atomic<long long> g_contra_within{0}, g_contra_optimal{0};
// MILP_ROOT_CONTRADICT: the answers it changed (contradict_counts).
std::atomic<long long> g_contra_unbounded{0}, g_contra_unb_inc{0}, g_contra_numeric{0}, g_contra_numeric_opt{0};

// polish_pool_counts (branch_and_bound.hpp), MILP_POLISH_POOL.
std::atomic<long long> g_polish_pool_answers{0}, g_polish_pool_restarts{0}, g_polish_pool_kept{0};

// sb_abs_counts (branch_and_bound.hpp), MILP_SB_ABS_BOUND.
std::atomic<long long> g_sb_abs_children{0}, g_sb_abs_moved{0}, g_sb_abs_differ{0}, g_sb_abs_above{0}, g_sb_abs_root{0};

// root_lns_counts (branch_and_bound.hpp), MILP_ROOT_LNS_SKIP_GAP, MILP_ROOT_RENS_SKIP_GAP, MILP_ROOT_LNS_FIRST.
std::atomic<long long> g_rlns_inside{0}, g_rlns_inside_won{0}, g_rlns_outside{0};
std::atomic<long long> g_rrens_inside{0}, g_rrens_inside_found{0}, g_rrens_outside{0};
std::atomic<long long> g_rlns_first{0}, g_rlns_first_won{0}, g_rlns_first_closed{0};
constexpr double kRootSkipGap = 5e-3;  // the skip of the root LNS rounds and of RENS after the loop before T-0950
constexpr const char* kGroupLnsSource = "group LNS";  // MILP_GROUP_LNS: a point's source, compared as a pointer
// A child's bound in its two forms.
void count_sb_child(double by_gain, double by_abs) {
  ++g_sb_abs_children;
  if (by_gain == by_abs) return;
  ++g_sb_abs_moved;
  if (!sb_bounds_differ(by_gain, by_abs)) return;
  ++g_sb_abs_differ;
  if (by_gain > by_abs) ++g_sb_abs_above;
}

// MILP_NODE_LP_CAP (Search::node_solve, node_capped), all searches of the process (sub-MIPs included): node LPs stopped
// at the relative cap, at a task's share of the work left to the deterministic limit; nodes requeued, branched without
// their LP after a second stop.
std::atomic<long long> g_cap_rel{0}, g_cap_det{0}, g_cap_requeued{0}, g_cap_unsolved{0};
// set_node_lp_cap (branch_and_bound.hpp): MILP_NODE_LP_CAP and MILP_NODE_LP_CAP_MIN for the process (< 0: the
// environment's).
std::atomic<double> g_cap_rel_override{-1.0}, g_cap_min_override{-1.0};

// MILP_NODE_LP_CAP in a deterministic tree task: the work count (work::now()) at which the repair LPs stop
// (solve_fixed_ints, solve_fixed_reduced: the fixed-integer LPs that check or repair a point; -1: none), and the count
// of those stopped so. process() sets it to the task's share (Worker::det_stop_at): verified_point runs up to five such
// LPs from scratch per point, bounded by an iteration limit only (in deterministic mode no 5 s cap), and an integral
// node point that misses the model by its tolerance has it run twice (try_incumbent, integral_point_closes). On dano3_5
// with T-0512's MILP_LP_PRIMAL2_TOTAL=500 one such node took 24 s and 3.6e10 of work past its task's share (the search
// ended at 1.2 times the limit). A repair stopped so is a repair that failed, as at its iteration limit: the point is
// not taken (or taken unrepaired where verified_point takes such points), and a node whose point it is is not closed on
// it but branched (integral_point_closes is false). Lifted where such an LP's verdict closes or drops a node
// (unsolved_branch with every integer fixed). MILP_FINAL_POLISH_WORK sets it for the final polish's LP (final_polish).
thread_local long long t_repair_stop = -1;
std::atomic<long long> g_cap_repair{0};
// The repair LPs this thread saw stopped at t_repair_stop (below_bound_resolve tells its re-solve's stop by it), and
// the points below the proven bound it refused for such a stop (integral_point_closes tells a refused node point by
// it); g_cap_below: those refusals in the process (NodeLpCapCounts::below).
thread_local long long t_repair_capped = 0, t_below_capped = 0;
std::atomic<long long> g_cap_below{0};
std::atomic<long long> g_cap_polish{0};  // final polishes stopped (MILP_FINAL_POLISH_WORK; NodeLpCapCounts::polish)

// A repair LP stopped at t_repair_stop: counted.
void note_repair_capped() {
  ++g_cap_repair;
  ++t_repair_capped;
}

// Sets t_repair_stop for the object's lifetime: to `at` (at < 0: the enclosing one; an enclosing one that comes earlier
// is kept), or lifted (-1).
class RepairStop {
 public:
  RepairStop(long long at, bool lift) : saved_(t_repair_stop) {
    if (lift) t_repair_stop = -1;
    else if (at >= 0 && (t_repair_stop < 0 || at < t_repair_stop)) t_repair_stop = at;
  }
  ~RepairStop() { t_repair_stop = saved_; }
  RepairStop(const RepairStop&) = delete;
  RepairStop& operator=(const RepairStop&) = delete;

 private:
  long long saved_;
};

// A repair LP's cap at t_repair_stop (none without one).
void repair_cap(DualSimplex& lp) {
  if (t_repair_stop >= 0) lp.set_node_cap(lp.work() + std::max(0LL, t_repair_stop - work::now()), false);
}

// Search parameter override from the environment (tuning experiments; defaults unchanged).
double knob(const char* name, double def) {
  const char* v = std::getenv(name);
  return v ? std::atof(v) : def;
}

// MILP_DET_NO_CLOCK (default 1; 0: the clock caps as before): deterministic mode's decisions without the clock where
// they still had it (T-0055): the one-thread tree (Search::det1_), the sub-MIPs' own heuristics
// (SubMipLimits::deterministic) and the completion of a start point (start.cpp). With the solver's clock four times
// slower (MILP_DEBUG_CLOCK_SCALE=4, or a slow machine) dano3_5 at one thread gave other counts.
bool det_no_clock() {
  static const bool on = knob("MILP_DET_NO_CLOCK", 1) > 0;
  return on;
}

// MILP_POOLROW_W (default 0, off): at a jump (a node's stored basis installed), the basic pool logicals take a weight
// instead of one exact solve each at the next LP solve: 1 the weight stored with the node's basis (exact for it), else
// the one the row had in the worker's LP before the jump (a nearby basis), else the solve; 2 stored weights only;
// 3 kept weights only.
enum { kPoolRowWStored = 1, kPoolRowWKept = 2 };
int poolrow_w() {
  static const int mode = [] {
    const int v = static_cast<int>(knob("MILP_POOLROW_W", 0));
    return v == 1 ? kPoolRowWStored | kPoolRowWKept : v == 2 ? kPoolRowWStored : v == 3 ? kPoolRowWKept : 0;
  }();
  return mode;
}

long long now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(clock_now().time_since_epoch()).count();
}

// The largest violation of p's linear rows at x, each activity summed error-free to twice the precision
// (Ogita-Rump-Oishi Dot2: TwoProduct, TwoSum) and the side subtracted inside the compensated sum (MILP_REDUCED_POINT:
// a point is taken only if it holds the rows within the tolerance exactly, not only by its rounded activities).
// Rows only: the caller checks the bounds, integrality and other row kinds (MipProblem::max_violation).
double exact_row_violation(const MipProblem& p, const std::vector<double>& x) {
  const size_t m = static_cast<size_t>(p.num_rows());
  std::vector<double> s(m, 0.0), c(m, 0.0);
  auto two_sum = [](double a, double b, double& t, double& e) {
    t = a + b;
    const double z = t - a;
    e = (a - (t - z)) + (b - z);
  };
  for (Index j = 0; j < p.num_cols(); ++j) {
    for (Index q = p.A.begin(j); q < p.A.end(j); ++q) {
      const size_t i = static_cast<size_t>(p.A.index[q]);
      const double pr = p.A.value[q] * x[j], ep = std::fma(p.A.value[q], x[j], -pr);
      double t, e;
      two_sum(s[i], pr, t, e);
      s[i] = t, c[i] += ep + e;
    }
  }
  double viol = 0.0;
  for (size_t i = 0; i < m; ++i) {
    double t, e;
    if (std::isfinite(p.row_lb[i])) {  // row_lb - activity
      two_sum(p.row_lb[i], -s[i], t, e);
      const double v = t + (e - c[i]);
      viol = v <= viol ? viol : std::isnan(v) ? kInf : v;
    }
    if (std::isfinite(p.row_ub[i])) {  // activity - row_ub
      two_sum(s[i], -p.row_ub[i], t, e);
      const double v = t + (e + c[i]);
      viol = v <= viol ? viol : std::isnan(v) ? kInf : v;
    }
  }
  return viol;
}

// Open-node storage (bound paths, stored bases, Node, NodePool): search/node_store.hpp.
using bnb::BasisOwner;
using bnb::BasisRef;
using bnb::BoundChange;
using bnb::Node;
using bnb::NodePool;
using bnb::PackedBasis;
using bnb::PathRef;
using bnb::PathSeg;
using bnb::TreeWeight;

class Pseudocosts {
 public:
  explicit Pseudocosts(Index n)
      : sum_(2 * static_cast<size_t>(n), 0.0), cnt_(2 * static_cast<size_t>(n), 0),
        inf_sum_(2 * static_cast<size_t>(n), 0.0), inf_cnt_(2 * static_cast<size_t>(n), 0) {}

  // Inference history: bounds propagated after branching on j in direction dir.
  void update_inference(Index j, int dir, double inferences) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t k = 2 * static_cast<size_t>(j) + (dir > 0);
    inf_sum_[k] += inferences;
    ++inf_cnt_[k];
    inf_tot_sum_ += inferences;
    ++inf_tot_cnt_;
  }

  void update(Index j, int dir, double gain_per_unit) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t k = 2 * static_cast<size_t>(j) + (dir > 0);
    sum_[k] += gain_per_unit;
    ++cnt_[k];
    tot_sum_[dir > 0] += gain_per_unit;
    ++tot_cnt_[dir > 0];
  }

  // Observations of j's down / up gains (the reliability counts).
  void counts(Index j, int* n_dn, int* n_up) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t k = 2 * static_cast<size_t>(j);
    *n_dn = cnt_[k], *n_up = cnt_[k + 1];
  }

  void unit_costs(Index j, double* pd, double* pu) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t k = 2 * static_cast<size_t>(j);
    *pd = unit(k, avg(0));
    *pu = unit(k + 1, avg(1));
  }
  void inference(Index j, double* id, double* iu) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t k = 2 * static_cast<size_t>(j);
    *id = inf_cnt_[k] ? inf_sum_[k] / inf_cnt_[k] : 0.0;
    *iu = inf_cnt_[k + 1] ? inf_sum_[k + 1] / inf_cnt_[k + 1] : 0.0;
  }

  struct Scored {
    Index j;
    double f, score;
    bool reliable;
    double dn, up;  // pseudocost estimates of the children's objective increase
    double bonus;   // hybrid score part beyond the pseudocost product
  };
  // Conflict score (VSIDS-like, per branching direction as SCIP's): key 2 j + (dir > 0) for each
  // literal of a learned conflict -- an upper bound x_j <= v counts for the down direction, a lower
  // bound for the up direction; recent conflicts weigh more (increment / 0.98 per conflict).
  void bump_conflict(const std::vector<Index>& keys) {
    std::lock_guard<std::mutex> lk(mu_);
    if (conf_.empty()) conf_.assign(cnt_.size(), 0.0);
    for (Index k : keys) conf_[static_cast<size_t>(k)] += conf_inc_;
    conf_inc_ /= 0.98;
    if (conf_inc_ > 1e100) {
      for (double& v : conf_) v *= 1e-100;
      conf_inc_ *= 1e-100;
    }
  }
  // Cutoff history: whether a child created by branching on j in direction dir was pruned.
  void update_cutoff(Index j, int dir, bool cut) {
    std::lock_guard<std::mutex> lk(mu_);
    if (cut_sum_.empty()) cut_sum_.assign(cnt_.size(), 0.0), cut_cnt_.assign(cnt_.size(), 0);
    const size_t k = 2 * static_cast<size_t>(j) + (dir > 0);
    cut_sum_[k] += cut ? 1.0 : 0.0;
    ++cut_cnt_[k];
    cut_tot_sum_ += cut ? 1.0 : 0.0;
    ++cut_tot_cnt_;
  }
  // Ancestral pseudocosts (SCIP 10, MILP_APS = discount factor gamma, 0 off): the objective gain of a
  // grandchild over its parent per unit of the grandparent's branching distance, credited to the
  // grandparent's branching variable and direction (PS_1). Candidates score with PS_0 + gamma PS_1
  // at nodes where every candidate is reliable in both.
  void update_anc(Index j, int dir, double gain_per_unit) {
    std::lock_guard<std::mutex> lk(mu_);
    if (anc_sum_.empty()) anc_sum_.assign(cnt_.size(), 0.0), anc_cnt_.assign(cnt_.size(), 0);
    const size_t k = 2 * static_cast<size_t>(j) + (dir > 0);
    anc_sum_[k] += gain_per_unit;
    ++anc_cnt_[k];
  }
  static double aps_gamma() {
    static const double g = knob("MILP_APS", 0.0);
    return g;
  }
  // Leaves by the direction of their last branching (Shah-Dey last-assignment asymmetry, MILP_SD bit
  // 4): pruned as infeasible or integral (inf) or in any way.
  void update_leaf(int dir, bool inf) {
    std::lock_guard<std::mutex> lk(mu_);
    leaf_[2 + (dir > 0)] += 1.0;
    if (inf) leaf_[dir > 0] += 1.0;
  }
  // Score rule of a node with primal-dual gap `gap` (cutoff - LP objective; kInf without incumbent).
  // MILP_SD bits: 1 gains capped at the gap, 2 q_min^0.3 q_max^0.7, 4 last-assignment asymmetry.
  static int sd_mode() {
    static const int mode = static_cast<int>(knob("MILP_SD", 0));
    return mode;
  }
  BranchScoreRule score_rule(double gap) {
    BranchScoreRule r;
    const int mode = sd_mode();
    if (mode == 0) return r;
    r.cap = (mode & 1) != 0;
    r.minmax = (mode & 2) != 0;
    r.gap = gap;
    if (mode & 4) {
      static const double eta = knob("MILP_SD_ETA", 0.15), min_leaves = knob("MILP_SD_LEAVES", 10);
      std::lock_guard<std::mutex> lk(mu_);
      asymmetry_exponents(leaf_[0], leaf_[1], leaf_[2], leaf_[3], eta, min_leaves, &r.a_dn, &r.a_up);
    }
    return r;
  }

  // Pseudocost product scores for all candidates (index, fractional part).
  // est_sum: sum over the candidates of the smaller child increase (for best-estimate search).
  // ps_scale: average product score when a hybrid score is used (score = ps_part(product, ps_scale) + bonus),
  // 0 otherwise (raw products).
  // degen: SCIP's degeneracy factor (>= 1): with a hybrid score the pseudocost part is divided by it and
  // the other parts are multiplied by it.
  void scores(const std::vector<std::pair<Index, double>>& cands, int reliability, std::vector<Scored>& out,
              double* est_sum, double* ps_scale, double degen = 1.0, const BranchScoreRule& rule = {},
              bool* used_aps = nullptr, bool* used_flat = nullptr) {
    std::lock_guard<std::mutex> lk(mu_);
    const double avg_dn = avg(0), avg_up = avg(1);
    const double avg_inf = inf_tot_cnt_ ? inf_tot_sum_ / inf_tot_cnt_ : 1.0;
    out.clear();
    double ps_total = 0.0, inf_total = 0.0, conf_total = 0.0, cut_total = 0.0;
    const double avg_cut = cut_tot_cnt_ ? cut_tot_sum_ / static_cast<double>(cut_tot_cnt_) : 0.0;
    conf_scratch_.clear();
    cut_scratch_.clear();
    *est_sum = 0.0;
    *ps_scale = 0.0;  // 0: no hybrid score (raw products)
    inf_scratch_.clear();
    const double gamma = aps_gamma();
    bool aps = gamma > 0.0 && !anc_sum_.empty();
    for (size_t c = 0; c < cands.size() && aps; ++c) {
      const size_t k = 2 * static_cast<size_t>(cands[c].first);
      // At least one observation of each kind: a threshold of 0 (MILP_SB_STOP, MILP_REL_MIN=0) would divide by zero.
      aps = std::min({cnt_[k], cnt_[k + 1], anc_cnt_[k], anc_cnt_[k + 1]}) >= std::max(reliability, 1);
    }
    if (used_aps) *used_aps = aps;
    for (auto [j, f] : cands) {
      const size_t k = 2 * static_cast<size_t>(j);
      const double pd = unit(k, avg_dn), pu = unit(k + 1, avg_up);
      const double score = aps ? branch_score((pd + gamma * anc_sum_[k] / anc_cnt_[k]) * f,
                                              (pu + gamma * anc_sum_[k + 1] / anc_cnt_[k + 1]) * (1.0 - f), rule)
                               : branch_score(pd * f, pu * (1.0 - f), rule);
      const double id = inf_cnt_[k] ? inf_sum_[k] / inf_cnt_[k] : avg_inf;
      const double iu = inf_cnt_[k + 1] ? inf_sum_[k + 1] / inf_cnt_[k + 1] : avg_inf;
      const double inf = std::max(id, 0.1) * std::max(iu, 0.1);
      out.push_back({j, f, score, std::min(cnt_[k], cnt_[k + 1]) >= reliability, pd * f, pu * (1.0 - f), 0.0});
      if (!conf_.empty()) {
        // Product of the directional scores (normalized by the current increment), as SCIP.
        const double cs = std::max(conf_[k] / conf_inc_, 1e-6) * std::max(conf_[k + 1] / conf_inc_, 1e-6);
        conf_scratch_.push_back(cs);
        conf_total += cs;
      }
      if (!cut_sum_.empty()) {
        const double cd = cut_cnt_[k] ? cut_sum_[k] / cut_cnt_[k] : avg_cut;
        const double cu = cut_cnt_[k + 1] ? cut_sum_[k + 1] / cut_cnt_[k + 1] : avg_cut;
        const double ks = std::max(cd, 1e-6) * std::max(cu, 1e-6);
        cut_scratch_.push_back(ks);
        cut_total += ks;
      }
      *est_sum += std::min(pd * f, pu * (1.0 - f));
      inf_scratch_.push_back(inf);
      ps_total += score;
      inf_total += inf;
    }
    // Hybrid score: normalized pseudocost score plus weighted inference / conflict scores. Opt-in
    // (MILP_INF_WEIGHT, MILP_CONF_WEIGHT); probed candidates are scored on the same scale in select_branch.
    static const double w_inf0 = knob("MILP_INF_WEIGHT", 0.0), w_conf0 = knob("MILP_CONF_WEIGHT", 0.0);
    static const double w_cut0 = knob("MILP_CUT_WEIGHT", 0.0);
    double w_inf = w_inf0, w_conf = w_conf0, w_cut = w_cut0;
    // Flat objective (sct2, csched008: every candidate's pseudocost score at the floor of zero gains in
    // both directions): the order would be the column order. Then the conflict and inference scores
    // decide (SCIP's hybrid weights relative to each other: conflict 1, inference and cutoff 0.01), in
    // the bounded form. flat_hybrid (set by the search): by default on zero-objective problems, where
    // every node is flat (fhnw-binpack4-4 with SST rows, 4 threads: infeasibility proof in 3.4-5.9 s
    // over 4 seeds, 41-83k nodes at depth ~20; without it TL at 120 s, 2.8M nodes at depth ~50; with
    // inference scores only 20.6 s); MILP_FLAT_HYBRID=1 on all problems (sct2 / csched008 probes,
    // 120 s: it scores 5-10% of the branchings, both bounds unchanged at -231.0636 / 171), 0 off.
    const double floor = branch_score(0.0, 0.0, rule);
    bool flat = flat_hybrid && !out.empty();
    for (size_t i = 0; i < out.size() && flat; ++i) flat = out[i].score <= floor * (1.0 + 1e-9);
    if (flat) {
      w_conf = std::max(w_conf, 1.0), w_inf = std::max(w_inf, 0.01);
      if (w_cut0 > 0.0) w_cut = std::max(w_cut, 0.01);
    }
    if (used_flat) *used_flat = flat;
    const bool use_inf = w_inf > 0.0 && inf_total > 0.0, use_conf = w_conf > 0.0 && conf_total > 0.0;
    const bool use_cut = w_cut > 0.0 && cut_total > 0.0;
    if ((use_inf || use_conf || use_cut) && ps_total > 0.0) {
      const double n = static_cast<double>(out.size());
      *ps_scale = ps_total / n;
      // MILP_HYBRID=1: SCIP's bounded form, each part v / (v + average) in [0, 1) times its weight.
      const bool bounded = hybrid_mode() == 1 || flat;
      auto part = [&](double v, double avg) { return bounded ? v / (v + avg) : v / avg; };
      for (size_t i = 0; i < out.size(); ++i) {
        Scored& o = out[i];
        o.bonus = (use_inf ? w_inf * part(inf_scratch_[i], inf_total / n) : 0.0) +
                  (use_conf ? w_conf * part(conf_scratch_[i], std::max(conf_total / n, 1e-300)) : 0.0) +
                  (use_cut ? w_cut * part(cut_scratch_[i], std::max(cut_total / n, 1e-300)) : 0.0);
        o.bonus *= degen;
        o.score = ps_part(o.score, *ps_scale) / degen + o.bonus;
      }
    }
  }
  static int hybrid_mode() {
    static const int mode = static_cast<int>(knob("MILP_HYBRID", 0));
    return mode;
  }
  bool flat_hybrid = false;  // conflict / inference scores decide at flat nodes (set by the search)
  // Pseudocost part of the hybrid score (product score sc, average product avg).
  static double ps_part(double sc, double avg) {
    if (avg <= 0.0) return sc;
    return hybrid_mode() == 1 ? sc / (sc + avg) : sc / avg;
  }

  // Deterministic mode: workers branch on a snapshot of the global pseudocosts.
  void copy_from(Pseudocosts& o) {
    std::lock_guard<std::mutex> lk(o.mu_);
    sum_ = o.sum_;
    cnt_ = o.cnt_;
    tot_sum_[0] = o.tot_sum_[0], tot_sum_[1] = o.tot_sum_[1];
    tot_cnt_[0] = o.tot_cnt_[0], tot_cnt_[1] = o.tot_cnt_[1];
    inf_sum_ = o.inf_sum_;
    inf_cnt_ = o.inf_cnt_;
    inf_tot_sum_ = o.inf_tot_sum_;
    inf_tot_cnt_ = o.inf_tot_cnt_;
    conf_ = o.conf_;
    conf_inc_ = o.conf_inc_;
    cut_sum_ = o.cut_sum_;
    cut_cnt_ = o.cut_cnt_;
    cut_tot_sum_ = o.cut_tot_sum_;
    cut_tot_cnt_ = o.cut_tot_cnt_;
    std::copy(o.leaf_, o.leaf_ + 4, leaf_);
    flat_hybrid = o.flat_hybrid;
    anc_sum_ = o.anc_sum_;
    anc_cnt_ = o.anc_cnt_;
    prior_ = o.prior_;
    prior_avg_[0] = o.prior_avg_[0], prior_avg_[1] = o.prior_avg_[1];
  }

  // Restarts: the per-column history as a snapshot, and a snapshot (same number of columns) as the
  // initial state of a new search's pseudocosts; the totals (averages for columns without history)
  // are those of the loaded entries.
  PseudocostSnapshot snapshot() {
    std::lock_guard<std::mutex> lk(mu_);
    PseudocostSnapshot s;
    s.sum = sum_, s.cnt = cnt_, s.inf_sum = inf_sum_, s.inf_cnt = inf_cnt_;
    return s;
  }
  // prior_only: the snapshot's averages serve as the estimates of columns (and the default for columns)
  // without observations of this search, and count for nothing else (reliability, totals); else its
  // entries are this search's history.
  void load(const PseudocostSnapshot& s, bool prior_only) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t n = cnt_.size();
    if (s.cnt.size() != n || s.sum.size() != n || s.inf_cnt.size() != n || s.inf_sum.size() != n) return;
    inf_sum_ = s.inf_sum, inf_cnt_ = s.inf_cnt;
    inf_tot_sum_ = 0.0;
    inf_tot_cnt_ = 0;
    for (size_t k = 0; k < n; ++k) inf_tot_sum_ += inf_sum_[k], inf_tot_cnt_ += inf_cnt_[k];
    double tsum[2] = {0.0, 0.0};
    long long tcnt[2] = {0, 0};
    for (size_t k = 0; k < n; ++k) tsum[k & 1] += s.sum[k], tcnt[k & 1] += s.cnt[k];
    if (prior_only) {
      prior_.assign(n, -1.0);
      for (size_t k = 0; k < n; ++k) {
        if (s.cnt[k] > 0) prior_[k] = s.sum[k] / s.cnt[k];
      }
      for (int d = 0; d < 2; ++d) prior_avg_[d] = tcnt[d] ? tsum[d] / static_cast<double>(tcnt[d]) : -1.0;
      return;
    }
    sum_ = s.sum, cnt_ = s.cnt;
    for (int d = 0; d < 2; ++d) tot_sum_[d] = tsum[d], tot_cnt_[d] = tcnt[d];
  }

  // Picks the candidate (index, fractional part) with the best product score.
  Index select(const std::vector<std::pair<Index, double>>& cands) {
    std::lock_guard<std::mutex> lk(mu_);
    const double avg_dn = avg(0), avg_up = avg(1);
    Index best = -1;
    double best_score = -1.0;
    for (auto [j, f] : cands) {
      const size_t k = 2 * static_cast<size_t>(j);
      const double pd = unit(k, avg_dn), pu = unit(k + 1, avg_up);
      const double score = std::max(pd * f, 1e-6) * std::max(pu * (1.0 - f), 1e-6);
      if (score > best_score) best_score = score, best = j;
    }
    return best;
  }

 private:
  std::mutex mu_;
  std::vector<double> sum_;
  std::vector<int> cnt_;
  double tot_sum_[2] = {0.0, 0.0};
  long long tot_cnt_[2] = {0, 0};
  std::vector<double> inf_sum_;
  std::vector<int> inf_cnt_;
  double inf_tot_sum_ = 0.0;
  long long inf_tot_cnt_ = 0;
  std::vector<double> inf_scratch_;
  std::vector<double> conf_;  // per (column, direction)
  double conf_inc_ = 1.0;
  std::vector<double> conf_scratch_, cut_scratch_;
  std::vector<double> cut_sum_;
  std::vector<int> cut_cnt_;
  double cut_tot_sum_ = 0.0;
  long long cut_tot_cnt_ = 0;
  double leaf_[4] = {0.0, 0.0, 0.0, 0.0};  // infeasible / integral leaves down, up; all leaves down, up
  std::vector<double> anc_sum_;  // ancestral pseudocosts (MILP_APS), per (column, direction)
  std::vector<int> anc_cnt_;
  // Restart priors (load with prior_only): average gain per (column, direction), -1 none; the
  // average over all of them per direction (-1 none).
  std::vector<double> prior_;
  double prior_avg_[2] = {-1.0, -1.0};
  // Unit gain estimate of key k (mu_ held): own history, else the restart prior, else `fallback`.
  double unit(size_t k, double fallback) const {
    if (cnt_[k]) return sum_[k] / cnt_[k];
    if (!prior_.empty() && prior_[k] >= 0.0) return prior_[k];
    return fallback;
  }
  double avg(int d) const {
    if (tot_cnt_[d]) return tot_sum_[d] / static_cast<double>(tot_cnt_[d]);
    return prior_avg_[d] >= 0.0 ? prior_avg_[d] : 1.0;
  }
};

// Sub-MIP (large neighbourhood) heuristics chosen adaptively by success. Proximity search and the
// graph-induced mutation run only with the adaptive selection (MILP_ALNS, run_sub_mips).
enum { kLnsRins, kLnsMutation, kLnsLocalBranching, kLnsRens, kLnsCrossover, kLnsProximity, kLnsGraph, kLns };
struct LnsState {
  long long last_node = 0;  // node count at the last call
  long long last_iters = 0;  // search LP iterations at the last call
  long long iters = 0;      // LP iterations used by sub-MIPs
  double calls[kLns] = {}, wins[kLns] = {};
  double recent_calls = 0.0, recent_wins = 0.0;  // exponentially decayed (factor 0.9 per call)
  double mut_fix = 0.7;  // mutation: fraction of the integers fixed
  double rins_fix = 0.0;  // RINS: fixes at least this fraction (more after limit hits)
  double rins_max = 1.0;  // RINS: fixes at most this fraction (less after cheap exhausted calls)
  int lb_k = 10;  // local branching neighbourhood size
  double lb_inc = kInf;          // incumbent at the last local branching run
  unsigned seq = 0;
  long long rounds = 0;  // calls with an incumbent available (RINS on every other one)
  int cx_parents = 3;    // crossover: solutions combined (incumbent + others from the pool)
  long long cx_version = -1;  // solution pool version at the last crossover
  int cx_parents_used = 0;
  // Adaptive selection (MILP_ALNS): discounted reward sums and counts per neighbourhood (bandit arms),
  // the LP iterations of an average call (effort scale), step sizes of the fixing rates of mutation and
  // graph mutation (shrinking with each adjustment, as SCIP's ALNS), proximity search's required
  // improvement as a fraction of the gap, and the incumbent it last proved (nearly) optimal.
  double rsum[kLns] = {}, rcost[kLns] = {}, rcnt[kLns] = {};
  double iter_ref = 0.0;
  double graph_fix = 0.7;
  double mut_step = 0.1, graph_step = 0.1;
  double prox_imp = 0.02;
  double prox_inc = kInf;
  // Fingerprints of the last 64 fixing neighbourhoods searched completely without a better point: not
  // solved again (glass4: the same crossover sub-MIP, 3793 iterations, 3-4 times in 60 s).
  std::vector<std::uint64_t> searched;
  // Primal-limited searches (the bound stalls while a gap remains) get a larger share: the
  // global bound is compared each time the node count doubles.
  long long ref_nodes = 0;
  double ref_bound = -kInf;
  int boost = 0;
  // Back-off (MILP_LNS_BACKOFF, run_sub_mips): per neighbourhood, the calls in a row that ran a sub-MIP and did not
  // improve the incumbent, and the turns still to skip.
  int bo_fails[kLns] = {};
  long long bo_skip[kLns] = {};
  bool pending = false;  // deterministic mode: a sub-MIP job of this worker has not entered yet
  bool may_start = true;  // deterministic mode: this worker may decide a sub-MIP job this round
};

// Adaptive LNS (MILP_ALNS=1; Hendel, "Adaptive large neighborhood search for mixed integer programming",
// MPC 14 (2022) 185-221, SCIP's heur_alns). A call's value is ALNS's success reward, 0.8 for a better point
// plus 0.2 x the share of the gap (to the root bound) it closed, 0 without one; its cost is a fixed 0.25 for
// the call plus its LP iterations over those of an average call. A neighbourhood scores its discounted value
// per unit of cost (discount MILP_ALNS_DECAY per call) plus a UCB term (UCB had the best primal integral in
// the paper). Not ALNS's per-call reward 0.5 (1 - effort) for failures: here a sub-MIP that fails in presolve
// (tree RENS on glass4, 0 iterations, again and again) would score 0.5 and beat a neighbourhood that improves
// on 20% of its calls at average cost (0.2 x 0.78 + 0.8 x 0.25 = 0.36), while popso budgets sub-MIPs by LP
// iterations. Deterministic for a deterministic history: LP iterations and objective values only.
//
// Measured (benchmarks/sets/miplib_primal.txt without var-smallemery-m6j6: 79 instances, 120 s, 2 threads,
// mean primal gap knob off -> on, 90% bootstrap CI of the difference): the default (UCB term
// 0.3 sqrt(ln n / n_k), discount 0.95: scores of ~0.05-0.15 against a term of ~0.3, so the choice stays
// nearly uniform over the 7 neighbourhoods) 0.316 -> 0.305 over 4 runs per side, [-0.029, +0.005], better on
// 37, worse on 26 (first 2 seeds 0.321 -> 0.287, [-0.061, -0.008], tbfp-network solved on both; again
// 0.307 -> 0.318, [-0.008, +0.032]: runs ending without any solution, A 11 / B 14, decide the mean; where
// every run has one, -0.004). A term scaled by the pooled value per cost, c = 1 (MILP_ALNS_UCB_SCALE=1),
// discount 0.99 and the re-pick (MILP_ALNS_REPICK=1): 0.301 -> 0.314, [-0.010, +0.035], better on 23 of
// the 69 with a solution in every run, worse on 30: the cheap neighbourhoods took over (crossover 367 of 661
// calls on mad, graph mutation 141 of 211 on glass4) and proximity search, whose rare successes were the big
// steps, ran rarely. As in the paper, where Exp.3, spreading the calls over several neighbourhoods, did best
// in the full solver. miplib_wide_core (4 seeds): time ratio on / off 1.016-1.024 in three A/Bs (CIs
// include 1), solved -2 / 0 / 0 of 252.
void alns_reward(LnsState& st, int pick, double value, double iterations, double weight = 1.0) {
  static const double gamma = knob("MILP_ALNS_DECAY", 0.95);
  if (st.iter_ref <= 0.0) st.iter_ref = std::max(1000.0, iterations);
  const double cost = 0.25 + iterations / st.iter_ref;
  st.iter_ref = 0.9 * st.iter_ref + 0.1 * std::max(100.0, iterations);
  for (int k = 0; k < kLns; ++k) st.rsum[k] *= gamma, st.rcost[k] *= gamma, st.rcnt[k] *= gamma;
  st.rsum[pick] += weight * value;
  st.rcost[pick] += weight * cost;
  st.rcnt[pick] += weight;
}

// Proximity search's smallest required improvement (fraction of the gap) for a fractional objective.
constexpr double kProxMin = 1e-3;

// The available neighbourhood with the best score; untried ones first, in enum order (RINS first). UCB term
// c sqrt(ln n / n_k), c = MILP_ALNS_UCB (0.3); MILP_ALNS_UCB_SCALE=1: times the pooled value per cost of all
// neighbourhoods (at least 0.02), which exploits more (see alns_reward).
int alns_select(const LnsState& st, const bool* avail) {
  static const double c = knob("MILP_ALNS_UCB", 0.3);
  static const bool scaled = knob("MILP_ALNS_UCB_SCALE", 0) > 0;
  double n = 0.0, value = 0.0, cost = 0.0;
  for (int k = 0; k < kLns; ++k) {
    if (avail[k]) n += st.rcnt[k], value += st.rsum[k], cost += st.rcost[k];
  }
  const double scale = scaled ? std::max(0.02, value / std::max(1e-9, cost)) : 1.0;
  int pick = -1;
  double best = -kInf;
  for (int k = 0; k < kLns; ++k) {
    if (!avail[k]) continue;
    if (st.rcnt[k] <= 0.0) return k;
    const double score =
        st.rsum[k] / std::max(1e-9, st.rcost[k]) + c * scale * std::sqrt(std::log(1.0 + n) / st.rcnt[k]);
    if (score > best) best = score, pick = k;
  }
  return pick;
}

// One LNS call (run_lns): inputs fixed when it is decided. Deterministic mode runs it as a job beside
// the tree search (see run_deterministic) on a copy of the worker's LnsState.
struct SubMipJob {
  int pick = 0, origin = 0;
  bool det = false, has_inc = false;
  double inc_now = kInf;
  long long iteration_limit = -1;
  std::vector<double> inc, xnode, dnode;
  std::vector<std::vector<double>> pool;  // crossover parents
  LnsState st;
  // Execution state and results.
  std::atomic<long long> progress{0};  // LP iterations so far (incl. root LPs and cut loops)
  std::atomic<long long> heap{0};      // its counted heap bytes (core/heap_count.hpp), added when it enters
  std::atomic<bool> stop{false}, done{false};
  bool started = false;
  std::vector<std::pair<std::vector<double>, const char*>> sols;  // job mode: improving solutions
  long long id = 0;     // publication order
  double credit = 0.0;  // tree work done beside it (per thread doing tree work) since its publication
  double seconds = 0.0;  // statistics only
  long long work = 0;    // its work count (core/work.hpp), added to the search's when it enters
};

class Search : public BasisOwner {
 public:
  Search(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
         const SearchOptions& opts)
      : p_(p), params_(params), log_(log), timer_(timer), opts_(opts), rounding_(p), zi_rounding_(p), pc_(p.num_cols()) {
    threads_ = params.threads > 0 ? params.threads : static_cast<int>(std::thread::hardware_concurrency());
    threads_ = std::max(1, threads_);
    if (quad_int_slack_ && p.nonlinear()) {
      auto f = std::make_unique<const QuadFold>(p_);
      if (!f->empty()) fold_ = std::move(f);
    }
    below_ints_ = std::any_of(p.is_int.begin(), p.is_int.end(), [](char c) { return c != 0; });
    // Objective is integral if only integer (or implied integer) variables with integer costs contribute.
    // An implied integer is only near an integer (implied_int.hpp: fracs), and the prune threshold and the gap
    // test below trust the objective's integrality to 1e-6: the costs times those distances must stay there
    // (T-0109's objint4 and the pre-review's objint7: x = 0.9999999995 y with cost 1e6 closed the gap at 1
    // against the optimum 0.9995; since v0.5.0, default settings).
    obj_integral_ = true;
    std::vector<Index> cont_costs, flagged;
    for (Index j = 0; j < p.num_cols() && obj_integral_; ++j) {
      if (p.cost[j] == 0.0) continue;
      obj_integral_ = p.cost[j] == std::round(p.cost[j]);
      if (!p.is_int[j]) (p.is_implied_int(j) ? flagged : cont_costs).push_back(j);
    }
    double obj_dist = 0.0;
    for (Index j : flagged) obj_dist += std::abs(p.cost[j]) * p.implied_frac_of(j);
    if (obj_integral_ && !cont_costs.empty()) {
      // Not flagged by presolve (e.g. --no-presolve): detect here (presolve/implied_int.hpp).
      std::vector<double> fracs;
      const std::vector<char> impl = detect_implied_integers(p, true, 1e-9, nullptr, -1, &fracs);
      for (Index j : cont_costs) obj_integral_ = obj_integral_ && impl[j];
      for (Index j : cont_costs) obj_dist += std::abs(p.cost[j]) * fracs[j];
    }
    if (obj_integral_ && !(obj_dist <= 1e-6)) {
      obj_integral_ = false;
      log_.log(2, "Objective not taken as integral: costs times implied integers' distance reach %.3g\n", obj_dist);
    }
    zero_obj_ = true;
    for (Index j = 0; j < p.num_cols() && zero_obj_; ++j) zero_obj_ = p.cost[j] == 0.0;
    {
      // MILP_FLAT_HYBRID: 1 all problems, 0 none, unset: zero-objective ones (see Pseudocosts::scores).
      const double fh = knob("MILP_FLAT_HYBRID", -1);
      pc_.flat_hybrid = fh > 0 || (fh < 0 && zero_obj_);
    }
    conf_gate_ = knob("MILP_CONF_GATE", 0) > 0 && !pc_.flat_hybrid && !(knob("MILP_CONF_WEIGHT", 0.0) > 0.0);
    conf_global_empty_ = knob("MILP_CONF_GLOBAL_EMPTY", 1) > 0;  // on by default since T-0530
    // Proximity search needs binaries (at least 10, and 10% of the integers: as heuristics/localsearch.cpp).
    {
      Index bins = 0, ints = 0;
      for (Index j = 0; j < p.num_cols(); ++j) {
        ints += p.is_int[j];
        bins += p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0;
      }
      prox_ok_ = bins >= 10 && 10 * bins >= ints;
    }
    // Implications (logical constraints kept out of the LP) fix bounds outside the propagation trail.
    if (!p.implications.empty()) conflicts_ = false;
    // Products (spatial branching): a node's LP holds rows that are valid only under the node's bounds.
    if (!p.bilinear.empty()) conflicts_ = false;
    static const bool trivial = knob("MILP_TRIVIAL_BOUND", 1) > 0;
    if (trivial) {
      double b = 0.0;
      for (Index j = 0; j < p.num_cols() && b > -kInf; ++j) {
        const double c = p.cost[j];
        if (c != 0.0) b += c > 0.0 ? c * p.col_lb[j] : c * p.col_ub[j];
      }
      trivial_lb_ = b;
    }
    // MILP_INC_FINITE: whether a column's open bound leaves the objective unbounded below (whatever
    // MILP_TRIVIAL_BOUND says).
    for (Index j = 0; j < p.num_cols() && !obj_open_; ++j) {
      const double c = p.cost[j];
      obj_open_ = (c > 0.0 && !(p.col_lb[j] > -kInf)) || (c < 0.0 && !(p.col_ub[j] < kInf));
    }
    // MILP_SPATIAL_RAY: products, the main search, and a column that is no product or epigraph with an open bound.
    if (spatial_ray_check() && !p.bilinear.empty() && p.implications.empty() && !p.quadratic() &&
        opts_.sub_mip_heuristics) {
      ray_derived_.assign(static_cast<size_t>(p.num_cols()), 0);
      for (const Bilinear& b : p.bilinear) ray_derived_[b.w] = 1;
      for (const QuadRow& q : p.quad_rows) {
        if (q.epigraph >= 0) ray_derived_[q.epigraph] = 1;
      }
      for (Index j = 0; j < p.num_cols() && !ray_on_; ++j) {
        ray_on_ = !ray_derived_[j] && !(p.col_lb[j] > -kInf && p.col_ub[j] < kInf);
      }
    }
  }
  MipResult run();
  // below_bound_point_holds (branch_and_bound.hpp): x, obj and bound without the offset.
  bool point_holds_below(std::vector<double>& x, double& obj, double bound) {
    below_note_bound(bound);
    if (!below_bound_resolve(x, obj, "start", nullptr)) return false;  // refused (no repair stop here)
    return below_taken_.load() == 0;
  }
  void load_debug_solution() {
    if (!opts_.debug_point.empty()) {
      debug_sol_ = opts_.debug_point;
    } else {
      const char* f = std::getenv("MILP_DEBUG_SOL");
      if (!f) return;
      std::FILE* fp = std::fopen(f, "r");
      if (!fp) return;
      double v;
      while (std::fscanf(fp, "%lf", &v) == 1) debug_sol_.push_back(v);
      std::fclose(fp);
    }
    if (static_cast<Index>(debug_sol_.size()) != p_.num_cols()) debug_sol_.clear();
    for (Index j = 0; j < static_cast<Index>(debug_sol_.size()); ++j) {
      // Sub-MIPs restrict bounds: a point outside them carries no information.
      if (debug_sol_[j] < p_.col_lb[j] - 1e-6 || debug_sol_[j] > p_.col_ub[j] + 1e-6) {
        if (!opts_.debug_point.empty()) log_.log(0, "DEBUG-SOL: the debug point is outside the column bounds (col %d)\n", j);
        debug_sol_.clear();
        return;
      }
    }
    if (!debug_sol_.empty() && p_.max_violation(debug_sol_) > 1e-6) {  // sub-MIP rows
      if (debug_root_) {
        double iv = 0.0, lv = 0.0;
        const double v = p_.max_violation(debug_sol_, &iv, &lv);
        log_.log(0, "DEBUG-SOL: the point violates the problem by %.3g (integrality %.3g, linear %.3g)\n", v, iv, lv);
        std::vector<double> act(static_cast<size_t>(p_.num_rows()), 0.0);
        for (Index j = 0; j < p_.num_cols(); ++j)
          for (Index k = p_.A.begin(j); k < p_.A.end(j); ++k) act[p_.A.index[k]] += p_.A.value[k] * debug_sol_[j];
        for (Index i = 0; i < p_.num_rows(); ++i) {
          const double vi = std::max(p_.row_lb[i] - act[i], act[i] - p_.row_ub[i]);
          if (vi > 1e-6) log_.log(0, "DEBUG-SOL:   row %d of %d: activity %.10g, bounds [%.10g, %.10g]\n", i, p_.num_rows(), act[i], p_.row_lb[i], p_.row_ub[i]);
        }
      }
      debug_sol_.clear();
    }
    log_.log(0, "DEBUG-SOL: loaded %zu values\n", debug_sol_.size());
  }

 private:
  // Where the tree's node time goes (thread time of the nodes below the root; statistics only).
  enum { kPhSetup, kPhProp, kPhLpSetup, kPhLp, kPhCuts, kPhAfterLp, kPhDive, kPhSub, kPhBranch, kPhChildren, kPhTree,
         kPhWait, kPhases };
  // MILP_ORBITOPE_FULL: the matrix rows each orbitope's fixing uses at a node (Search::orb_rows).
  struct OrbRows {
    std::vector<std::vector<Index>> order;  // per orbitope: its packing rows, then the other rows in path order
    std::vector<std::vector<char>> in;      // per orbitope and matrix row: in order (the other rows)
    std::vector<char> frozen;               // per orbitope: no more rows on this path
    std::vector<const PathSeg*> segs;       // scratch
  };
  // MILP_INC_BELOW_BOUND (below_bound_resolve): a re-solve's verdict on the integer assignment it fixed.
  struct BelowVerdict {
    std::vector<double> ints;  // the integer columns' rounded values, in column order
    bool feasible = false;     // re-solved feasible (y, oy); else infeasible over its integers
    std::vector<double> y, yd;  // the re-solved point and its LP's row duals
    double oy = 0.0;
    double viol = 0.0;         // y's violation
  };
  struct Worker {
    long long ph_ns[kPhases] = {};
    long long ph_t0 = 0;
    int ph = -1;
    bool ph_on = false;
    // The time since the last call goes to the phase set then; k < 0 stops the clock.
    // Returns its clock reading (also with the accounting off), for callers that time the same instant.
    long long phase(int k) {
      const long long t = now_ns();
      if (!ph_on) return t;
      if (ph >= 0) ph_ns[ph] += t - ph_t0;
      ph = k, ph_t0 = t;
      return t;
    }
    DualSimplex lp;
    std::vector<Index> changed;
    long long last_node = -1;
    std::vector<double> sol;
    std::vector<std::pair<Index, double>> fracs;
    std::vector<Pseudocosts::Scored> scored;
    double est_sum = 0.0;
    std::vector<double> xnode;
    std::vector<double> dnode;  // with a debug point: the reduced costs at xnode
    std::vector<const PathSeg*> segs;  // node path segments, newest first
    std::vector<uint8_t> seg;          // segment encoding scratch
    std::vector<std::pair<int, VarStatus>> nb;  // nonbasic pool rows of a stored basis
    std::vector<float> wts;                     // steepest-edge weights of the node's basis (MILP_NODE_WEIGHTS)
    bool wts_ok = false;
    // MILP_POOLROW_W: weights of the node's basic pool logicals (pool id, weight; ids ascending), stored with wts;
    // at a jump, those of the LP before it; per pool row scratch.
    std::vector<std::pair<int, float>> pwts, pkept;
    std::vector<float> roww;
    Basis unpacked;
    std::unique_ptr<DomainPropagator> prop;
    std::vector<double> lb, ub;  // local bounds (root bounds + path + propagation)
    std::vector<Index> seeds, tightened;
    std::vector<Index> orbit;
    std::vector<char> orbit_mark;
    GroupScratch gscratch;
    // MILP_ORB_FIX: the orbits of the node's group (cached by its serial; orbs_cmp for MILP_ORB_FIX_CMP), the
    // group of the node in select_branch, an orbital down probe's other columns and their LP bounds.
    OrbitPartition orbs, orbs_cmp;
    const PermGroup* node_sym = nullptr;
    std::vector<Index> probe_extra, orb_tight;
    std::vector<std::pair<double, double>> probe_saved;
    // MILP_ORBITOPE_FULL: the node's rows (orb) and a child's (orb_c); with MILP_DEBUG_SOL, the debug point sorted
    // by them (dbg, dbg_c; dbg_moved: dbg is the node's). See orb_point.
    OrbRows orb, orb_c;
    std::vector<char> orb_scratch;
    std::vector<double> dbg, dbg_c;
    bool dbg_moved = false;
    DualSimplex::State state;  // node LP state for cheap returns after probes/dives
    // The state is saved when the first probe or dive of the node is about to move the LP (most nodes have
    // neither: the copy of the factorization, the values and the weights at every node was 1-2.5% of the
    // thread time on models with very cheap nodes).
    bool state_saved = true;
    unsigned scan_tick = 0;  // pool scans of this worker, for the sampled time statistic
    void ensure_state() {
      if (state_saved) return;
      lp.save_state(state), state_saved = true;
#ifdef MILP_STATE_CHECK
      // The late save must equal the one taken right after the node LP (nothing moved the LP in between).
      if (state.status != state_chk.status || state.basic != state_chk.basic || state.dse != state_chk.dse ||
          state.dse_ok != state_chk.dse_ok || state.has_factor != state_chk.has_factor ||
          state.has_values != state_chk.has_values || (state.has_values && (state.x != state_chk.x || state.d != state_chk.d))) {
        std::fprintf(stderr, "MILP_STATE_CHECK: the late node state differs from the early one\n");
        std::abort();
      }
#endif
    }
#ifdef MILP_STATE_CHECK
    DualSimplex::State state_chk;
#endif
    void restore_node_state() {
      ensure_state();
      lp.restore_state(state);
    }
    int nodes_since_dive = 0;
    int next_rule = 0;
    // Solution hunting (MILP_HUNT): nodes since this worker's last node pump, its pumps' LP iterations (part of the
    // deterministic round clock: a separate LP), and the problem the pumps run on (the node's column bounds).
    long long hunt_since = 0, hunt_iters = 0;
    std::unique_ptr<MipProblem> hunt_p;
    TreeDiveHistory dives;  // this worker's tree dives (MILP_DIVE_ADAPT)
    // Shared-state views. In deterministic mode a worker sees a snapshot taken
    // at the start of each round plus its own findings; results are merged at
    // the round barrier in worker order.
    bool det = false;
    int tid = 0;
    Pseudocosts* pc = nullptr;
    std::unique_ptr<Pseudocosts> own_pc;
    double cutoff = kInf, incumbent = kInf;
    std::vector<double> inc_x;
    long long inc_version = -1;   // deterministic mode: global incumbent version inc_x is a copy of
    long long nodes = 0;         // nodes processed by this worker
    LnsState lns;  // deterministic mode: this worker's sub-MIP heuristic state
    long long iters_base = 0, dive_base = 0, dive_iters = 0;  // round snapshot of global counters
    long long next_seq = 0;
    struct Found {
      double obj;
      std::vector<double> x;
      const char* source;
      bool own = false;  // obj is own_objective(x): merged with it
    };
    std::vector<Found> found;
    // Deterministic mode, MILP_INC_BELOW_BOUND: the verdicts of this round's re-solves, and how many re-solves the
    // worker started (below_bound_resolve reads the shared ones as they stood at the round's start; merged into
    // them at the round's end, in worker order). Mutable: below_bound_resolve gets its node as const.
    mutable std::vector<BelowVerdict> below_new;
    mutable long long below_polished = 0;
    std::vector<std::tuple<Index, int, double>> pc_log;
    std::vector<std::tuple<Index, int, double>> inf_log;
    std::vector<std::tuple<Index, int, bool>> cut_log;
    std::vector<std::pair<int, bool>> leaf_log;  // deterministic mode: update_leaf calls of this round
    std::vector<std::tuple<Index, int, double>> anc_log;  // deterministic mode: update_anc calls
    LookaheadSample la;                          // probabilistic lookahead: gains probed at this node
    int node_depth = 0;  // depth of the node being branched on (select_branch)
    long long node_id = -1;  // and its id (MILP_CUT_ROWTOL=64's log lines)
    std::vector<std::vector<Index>> conf_bumps;
    std::vector<Node> pushed;
    std::vector<double> glb, gub;  // private copy of the global bounds
    size_t gfix_seen = 0;
    std::vector<BoundChange> rcfix;  // node reduced-cost fixings (inherited by children)
    size_t gcuts_applied = 0;
    // Dynamic cut pool: LP rows m_base.. are pool cuts (local rows, added when violated, removed
    // after aging). pool is this worker's view of the global pool (append-only, by id).
    Index m_base = -1;
    // Rows this node appended to its own LP after all others (tangents in deterministic mode, McCormick rows of
    // the node's bounds: valid in its subtree only); process() removes them when the node ends.
    int local_rows = 0;
    std::vector<int> prow, prow_age;  // per pool row of the LP: pool id, rounds inactive
    long long prow_entries = 0;       // nonzeros of the pool rows in the LP (statistics)
    std::vector<char> prow_bind;      // per pool row: binding after some node LP since it was added (statistics)
    std::vector<int> pool_pos;        // per pool id: its pool row index, or -1
    std::vector<std::shared_ptr<const Cut>> pool;
    std::vector<double> pool_norm;
    std::vector<char> pool_need;
    std::vector<std::pair<double, int>> pool_cand;
    std::vector<std::vector<std::pair<int, double>>> par_occ;  // pool_separate's parallelism filter
    std::vector<Index> par_cols;
    std::vector<double> par_dot;
    long long pool_iters = 0, node_iters = 0, pool_scan = 0;  // budget: LP iterations, pool nonzeros scanned
    std::vector<int> pool_used;  // ids added to the LP since the last flush
    size_t pool_del_seen = 0;    // position in the global deletion log
    std::vector<char> pool_dead;
    PoolArena parena;  // MILP_POOL_ARENA (pool_arena.hpp): pool_separate's copy of the rows, synced there
    // Deterministic mode: per-worker adaptive frequencies and prune evidence (see sep_interval_).
    int sep_interval = 1, pool_interval = 1, ev_bad = 0;
    // MILP_MIR_NODE_YIELD=1 (see separate_node): fresh rounds in a row without a selected path c-MIR cut, the
    // current pause length, and the fresh rounds left in the pause.
    int mir_fail = 0, mir_skip = 0, mir_wait = 0;
    NodeCutBackoff nc_backoff;  // MILP_NC_ZERO_BACKOFF=1: zero-gain streak of the node cut blocks (node_cut_backoff.hpp)
    long long sep_tries = 0, sep_wins = 0, ev_tries = 0, ev_needed = 0, ev_share = 0;
    long long tmir_turns = 0;  // fresh separation rounds of this worker (see tmir_interval_)
    long long tm_node0 = 0;  // the work count (core/work.hpp) at the start of the node in process() (tm_node_work_)
    // Pool evidence: the node LP with the base rows only (problem and root cuts), see pool_evidence.
    std::unique_ptr<DualSimplex> base_lp;
    long long base_iters = 0;
    std::vector<std::unique_ptr<Separator>> seps;  // globally valid separators (no Gomory)
    std::vector<Cut> new_cuts;  // deterministic mode: cuts found this round
    std::vector<std::shared_ptr<SubMipJob>> new_jobs;  // deterministic mode: sub-MIP jobs decided this round
    std::unique_ptr<ConflictPool> conf;
    size_t conf_seen = 0;  // absolute position in the global conflict log
    std::vector<std::shared_ptr<const Conflict>> conf_new;  // pull_conflicts: entries copied out of the log
    std::vector<Index> ctight;
    std::vector<double> mult;
    std::vector<std::shared_ptr<const Conflict>> new_conflicts;  // deterministic mode: found this round
    BoundTrail trail;  // bound changes of the current node with reasons (propagation conflict analysis)
    // Conflict propagation may use work proportional to the LP work of the worker.
    long long conf_work = 0, lp_work = 0, conf_calls = 0, conf_prunes = 0;
    bool learn_node = true;  // this node learns conflicts (conf_learn_turn)
    long long conf_useful = 0, conf_skip = 0;  // nodes where conflicts pruned or tightened; learning turns skipped
    // MILP_CONF_GATE (conf_gate_step): the current window's first node, its pool propagations (calls), the
    // conflicts that tightened or failed in them (uses) and the conflicts this worker learned; whether the gate is
    // closed, the node count at which it opens again, and the closes in a row (each doubles the next pause).
    long long cg_start = 0, cg_calls = 0, cg_uses = 0, cg_learned = 0, cg_until = 0;
    int cg_row = 0;
    bool cg_closed = false;
    // The propagation budgets' last shares (propagate_node_impl) and the LP and row propagation work at the close:
    // the budgets do not grow while the gate is closed.
    double cg_share = 0.0, cg_cshare = 0.0;
    long long cg_lp0 = 0, cg_prop0 = 0;
    long long units_base = 0;  // lp.work() when the worker took its copy of the root LP
    // Deterministic mode: the work count (core/work.hpp) of its tasks since the last barrier, added there.
    long long round_work = 0;
    // MILP_NODE_LP_CAP (T-0513): cap_node while process() works on a tree node (node_solve caps the node's LPs);
    // det_stop_at: in a deterministic tree task, the work count (work::now()) at which the task has used its share of
    // the work left to the limit at the round's start (-1: none).
    bool cap_node = false;
    long long det_stop_at = -1;
    long long clause_work = 0, clause_calls = 0, clause_hits = 0, prop_work = 0;  // clause propagation budget
    double cont_calls = 0.0, cont_useful = 0.0;  // node propagations with continuous bounds / useful ones (decayed)
    double obj_calls = 0.0, obj_useful = 0.0;    // the same for the objective cutoff row
    // MILP_IMPL_PROP (impl_): per store binary the node (impl_call) whose propagation applied its implications,
    // and whether they were applied to this worker's global bounds; scratch lists of the implication step.
    std::vector<uint32_t> impl_stamp;
    std::vector<char> impl_gdone;
    uint32_t impl_call = 0;
    bool impl_fired = false;  // the node's propagation applied an implication
    std::vector<Index> impl_cands, impl_out, impl_rows, impl_gnew;
    double t_dive = 0.0, t_sub = 0.0;  // wall time in tree dives / sub-MIPs (statistics only)
    long long sub_runs = 0;            // sub-MIP heuristic calls that ran
    long long exact_splits = 0;        // MILP_ACCEPT_EXACT: refused LP points split (exact_refused_gives_up)
    long long exact_split_id = -1;     // the node of the last one (its unsolved_branch counts it no more)
    long long zi_calls = 0, zi_found = 0;  // ZI rounding calls / feasible points (its stop rule, per worker)
    // Strong branching budget (per worker, so deterministic mode stays reproducible): LP iterations
    // of the node solves (incl. cut rounds) and of the strong branching probes; probe_limit is the
    // iteration limit of the current node's probes.
    long long tree_iters = 0, tree_lps = 0, sb_iters = 0, probe_limit = 100;
    // Strong branching result of the selected candidate: objective gains of LPs solved to optimality
    // (-inf when the probe stopped early), valid as the children's bounds.
    Index sb_var = -1;
    double sb_dn = -kInf, sb_up = -kInf;
    double sb_zdn = -kInf, sb_zup = -kInf;  // the bounds themselves, as the LPs gave them (MILP_SB_ABS_BOUND)
    // The node LP's objective is not confirmed by its safe bound (lp_bound): gains relative to it are no
    // bounds (root strong branching's bound, MILP_SB_BOUNDS).
    bool lp_unsafe = false;
    bool lp_no_bound = false;  // the node's LP is optimal and has no proven bound (DualSimplex::no_bound): band_ray_node
    // Node LP solved again inside select_branch after strong-branching fixings (MILP_SB_FIX >= 2): the new
    // objective, safe bound and basis for the children.
    bool sbr = false;
    double sbr_obj = 0.0, sbr_bnd = 0.0;
    std::shared_ptr<const Basis> sbr_basis;
    std::vector<std::pair<Index, double>> sbr_fracs;
    std::vector<Index> sbr_seeds;
  };

  double cutoff(const Worker& w) const { return w.det ? w.cutoff : cutoff_.load(); }
  double incumbent(const Worker& w) const { return w.det ? w.incumbent : incumbent_.load(); }
  void incumbent_x_global(std::vector<double>& out) {
    std::lock_guard<std::mutex> lk(inc_mu_);
    out = inc_x_;
  }
  void incumbent_x(const Worker& w, std::vector<double>& out) {
    if (w.det) out = w.inc_x;
    else incumbent_x_global(out);
  }
  void pc_update(Worker& w, Index j, int dir, double gain) {
    w.pc->update(j, dir, gain);
    if (w.det) w.pc_log.emplace_back(j, dir, gain);
  }
  // The pseudocost (and MILP_APS ancestor) update of a branching child from its LP objective obj.
  void pc_update_child(Worker& w, const Node& node, double obj) {
    if (node.branch_var < 0 || !(node.branch_dist > 0)) return;
    const double pobj = is_finite(node.parent_obj) ? node.parent_obj : node.bound;
    pc_update(w, node.branch_var, node.branch_dir, std::max(obj - pobj, 0.0) / node.branch_dist);
    if (node.anc_var >= 0 && node.anc_dist != 0.0f && Pseudocosts::aps_gamma() > 0.0) {
      const double g = std::max(obj - pobj, 0.0) / std::abs(static_cast<double>(node.anc_dist));
      w.pc->update_anc(node.anc_var, node.anc_dist > 0.0f ? 1 : -1, g);
      if (w.det) w.anc_log.emplace_back(node.anc_var, node.anc_dist > 0.0f ? 1 : -1, g);
    }
  }
  long long next_node_id(Worker& w) { return w.det ? (++w.next_seq) * det_workers_ + w.tid + 1 : next_id_++; }
  int det_workers_ = 1;  // deterministic mode: number of (virtual) workers
  void run_deterministic();

  void run_dives(Worker& w);
  // Root start heuristics (dives, then feasibility pump and RENS) on up to nthreads (0: threads_)
  // threads; results enter in task order (deterministic). t_root: the root's time (< 0: until now).
  // part: 0 everything; 1 all but the closing LNS rounds; 2 those rounds only (MILP_ROOT_LNS_ASYNC).
  void root_heuristics(Worker& w, int nthreads = 0, double t_root = -1.0, int part = 0);
  // MILP_GROUP_LNS (T-0748): SearchOptions::group_lns's sub-MIP inside the root RENS's allowance `rens`, below `cut`.
  // `rens` keeps what is left of it. True with a point: it goes to x and its objective to `cut`.
  bool root_group_lns(SubMipLimits& rens, double& cut, std::vector<double>& x);
  std::atomic<bool> group_lns_tried_{false};  // once per search
  int async_lns_threads() const;
  int heur_threads_ = 0, heur_part_ = 0;  // of the heuristics beside the tree (set with heur_w_)
  // MILP_ROOT_HEUR_ASYNC = k (opt-in; 0: off): opportunistic mode with at least k threads runs the root
  // heuristics beside the tree instead of before it, on async_heur_threads() of the threads (the tree starts on
  // the others, which the heuristic threads join when done). heur_w_: the root LP and point they start from.
  std::unique_ptr<Worker> heur_w_;
  // LP work (DualSimplex::work()) of the root and of the finished tree workers (SearchOptions::work_limit).
  long long root_units_ = 0;
  std::atomic<long long> lp_units_{0};
  double heur_t_root_ = 0.0;
  bool prompt_restart_check_ = false;  // restart_check_due_ honoured (set with heur_w_)
  // Deterministic mode on one thread, where the tree is the plain one (the deterministic tree needs two threads), its
  // decisions without the clock as in the deterministic tree (set at the tree's start; T-0055): the LNS sub-MIPs
  // capped by LP work instead of seconds (run_lns), the tree restart at any share of the time limit
  // (check_tree_restart). A slow machine (taskpolicy -b, MILP_DEBUG_CLOCK_SCALE=4) gave other counts: dano3_5's
  // first tree RINS hit its 10 s cap in its initial LP. MILP_DET_NO_CLOCK=0: the clock rules as before.
  bool det1_ = false;
  // No clock caps on the heuristics and fixed-integer re-solves: a deterministic search, or a sub-MIP of one
  // (SearchOptions::no_clock_caps).
  bool clock_free() const { return params_.deterministic || opts_.no_clock_caps; }
  // No shares of the time left either (T-0072; MILP_DET_NO_CLOCK): the root cut loop's 20% (root_cut_loop
  // time_share), the cut loop after root strong branching's 10%, folding's crossover's 15% of the time limit. Each
  // loop is then bounded by its own rounds and work rules, as without a time limit, and the time limit only
  // stops it, so that the counts are the same on a slower machine and at any time limit the run does not reach.
  bool no_time_shares() const { return clock_free() && det_no_clock(); }
  // The limits of a sub-MIP of this search: marked deterministic in a deterministic search (its own heuristics
  // then have no clock caps either; MILP_DET_NO_CLOCK).
  SubMipLimits sub_limits() const {
    SubMipLimits l;
    l.deterministic = clock_free() && det_no_clock();
    return l;
  }
  std::atomic<bool> heur_stop_{false};  // the tree has ended: stops the heuristics (LocalStopScope)
  int async_heur_threads() const;
  // MILP_ROOT_HEUR_RULE: the root heuristics beside the tree by a rule (0: before it); w the root worker, t_root
  // the root's time so far.
  int rule_heur_threads(const Worker& w, double t_root);
  bool root_lns_ran_ = false, root_lns_improved_ = false;  // root LNS rounds (reported for restarts)
  double t_start_ = 0.0;                                   // timer at the start of run()
  double inc_start_ = kInf;  // objective (without offset) of the start point (MipResult::improved)
  void run_sub_mips(Worker& w);
  int run_lns(SubMipJob& job, LnsState& st, Worker* w, std::unique_lock<std::mutex>* lk);
  bool async_jobs_ = false;  // deterministic mode: sub-MIPs run as jobs beside the tree search
  // Feasibility Jump on a side thread from the start of the solve. Opportunistic
  // mode publishes its solutions directly. Deterministic mode lets it pause
  // once it has used the effort released so far; fj_sync (called at
  // deterministic points) waits for that pause, takes its solutions and
  // releases more effort in proportion to the search's LP work.
  void fj_start();
  // lag: take only the solutions FJ found before the effort released at the previous sync (FJ keeps
  // running during the round, so the search rarely waits for it); otherwise wait for all released effort.
  void fj_sync(long long release, bool lag = false);
  void fj_finish();
  // SearchOptions::work_stop (deterministic mode): the work count of `count` (the search's own thread: its
  // count; a tree thread passes the search's count at the tree start plus its own since) has reached it. Sets
  // the stop (status IterationLimit).
  bool work_stop_check(long long count);
  // The same stop inside the root (T-0315): run() sets SearchOptions::work_stop as this thread's work stop
  // (work::StopScope) for the root, where the simplex's limit check, the cut loop's rounds, the root heuristics
  // and root strong branching poll it. True once this thread's count has reached it (this search's thread in
  // its root; never in opportunistic mode, in a sub-MIP's search or without SearchOptions::work_stop).
  bool work_stopped() const { return params_.deterministic && opts_.work_stop >= 0 && work::stop_reached(); }
  // The status of an LP stopped at its limit (LpStatus::TimeLimit): IterationLimit at the work stop
  // (work_stopped), else TimeLimit. Under stop_mu_.
  Status lp_limit_status();
  // The FJ / local-MIP helper's share of the work stop (deterministic mode with SearchOptions::work_stop; -1:
  // none): the stop less the search's count at fj_start. Once the helper's work as fj_sync counts it reaches
  // this, the sync that takes it puts the search's count past the stop; its sub-MIPs, which have no
  // checkpoints (the syncs wait for their end), stop there.
  long long fj_work_budget_ = -1;
  // The work left to the caller's work stop when a one-thread opportunistic tree starts (work::stop_left; -1:
  // none). A sub-MIP's tree (a root heuristic task's RENS, the FJ helper's repair) runs on its own thread while the
  // caller waits, so its work stop is the caller's (T-0315); set nowhere without SolverParams::work_limit.
  long long tree_stop_left_ = -1;
  long long tree_work0_ = 0;  // the search thread's work count when the tree threads started (opportunistic tree)
  std::vector<long long> tree_work_;  // their work (worker_loop, by thread), added after the join
  // Threads for the root cut loop's separation (SepaContext::threads): the search's, less the FJ / local-MIP
  // helper's while it runs (opportunistic mode; deterministic FJ waits for its next release then).
  int root_sep_threads();
  // Fix-propagate-repair (heuristics/fpr.hpp): the LP-free portfolio on the FJ thread before FJ,
  // and the LP-guided one among the root heuristics while there is no incumbent.
  bool fpr_run_lp_free(const std::function<void(const std::vector<double>&, const char*)>& publish, double deadline,
                       std::vector<double>& point);
  bool fpr_run_lp(const std::vector<double>& lp_x, std::vector<double>& sol);
  // MILP_CUTLOOP_HEUR=1 (default 0; default mode, the main search): heuristics on the LP point of every root cut
  // round (the initial LP's too), where the root so far ran nothing LP-based until the loop was over: simple
  // rounding and ZI rounding on the root thread, and on up to two otherwise idle threads (the search's less the
  // root's and the FJ helper's) one task each: a dive on a copy of the LP, RENS around the point, and with an
  // incumbent RINS between it and the point. By yield: a heuristic that did not improve the incumbent k times in
  // a row waits 2^k rounds; the root thread's own part (rounding, the LP copies) stays below 5% of the root's
  // time; a task may take half the root's time so far (0.2 to 5 s) and is told to end when the loop does (the
  // root does not wait for it: a sub-MIP notices at its next node, which took up to 3 s on neos-3216931-puriri;
  // the tasks are joined when the search ends). Every point goes through try_incumbent (the full check); the
  // cut loop reads the new cutoff at its next round.
  enum { kClhRound, kClhZi, kClhDive, kClhRens, kClhRins, kClhKinds };
  struct ClhKind {
    int fails = 0, next = 0, calls = 0, found = 0, wins = 0;
    bool running = false;
    double secs = 0.0;
  };
  struct ClhSlot {
    std::thread th;
    std::atomic<int> state{0};  // 0 idle, 1 running, 2 done (to be joined)
  };
  bool clh_on_ = false, clh_logged_ = false;
  ClhKind clh_kind_[kClhKinds];  // guarded by clh_mu_
  ClhSlot clh_slot_[2];
  std::mutex clh_mu_;
  std::atomic<bool> clh_stop_{false};
  std::atomic<int> clh_round_{0};
  int clh_dive_rule_ = 0;
  double clh_inline_ = 0.0, clh_join_ = 0.0;
  // MILP_CUTLOOP_HEUR=2: the root heuristics after the loop take the loop's record into account instead of
  // running on top of it (60 roots, switch off -> 1: RENS after the loop 41 -> 29 improvements in 121 -> 168
  // thread-seconds, the four dives 36 -> 18 in 180 -> 179, root time 406 -> 448 s). With an incumbent:
  //  - RENS: no retry with fewer fixings after a sub-MIP that searched (SubMipLimits::retry_empty_only: the
  //    retries ran to the time limit under a tight cutoff); not at all when the incumbent is within 0.5% of the
  //    root bound (the rule of the LNS rounds) or when the loop's RENS is not due by its yield and its last call
  //    ended with a finished sub-MIP (a larger budget on nearly the same LP point finds the same);
  //  - no guided dive when the loop's last dive was guided, is not due and did not end at its limit (the same
  //    dive from nearly the same LP point). The other dives stay: dropping the fractional and vector-length
  //    dives (4 of the 18 improvements, 82 of the 179 thread-seconds) lost neos-933966's root optimum, which
  //    only they find;
  //  - the LNS rounds start without RINS when the loop's RINS is not due.
  // The loop's RENS retries the same way.
  int clh_level_ = 0;
  bool clh_rec_ = false;                      // the loop's record below is set (level 2, at the loop's end)
  bool clh_rec_due_[kClhKinds] = {};          // the kind would be due at the next LP point
  bool clh_rens_exhausted_ = false;           // the last loop RENS call ended with a finished sub-MIP (clh_mu_)
  bool clh_dive_guided_ = false, clh_dive_limit_ = false;  // the last loop dive: guided / ended at its limit (clh_mu_)
  std::atomic<int> clh_skip_rens_{0}, clh_skip_dives_{0}, clh_skip_rins_{0};  // statistics: skipped after the loop
  // The root heuristics after the cut loop by kind (statistics, verbosity 2): runs, with a point, improved the
  // incumbent, seconds (thread time); and the wall time of their two phases (dives / RENS / pump, LNS rounds).
  enum { kRhPump, kRhRens, kRhLpRens, kRhRins, kRhMutation, kRhFpr, kRhDive, kRhLattice = kRhDive + 4, kRhKinds };  // a dive per DiveRule
  struct RhAcct {
    int runs = 0, found = 0, wins = 0;
    double secs = 0.0;
  };
  RhAcct rh_acct_[kRhKinds];  // guarded by rh_mu_
  std::mutex rh_mu_;
  double rh_wall_tasks_ = 0.0, rh_wall_lns_ = 0.0;
  // MILP_ROOT_HEUR_RULE_BUDGET (rule_heur_threads): the wait for a restart within reach, in seconds (0: no budget,
  // the root heuristics before the tree run to their end), and the threads of what it leaves to run beside the tree.
  double rule_wait_ = 0.0;
  int rule_wait_h_ = 0;
  // In root_heuristics: rh_deadline_, the timer's value at which the wait ends (kInf: none): no task and no LNS round
  // starts after it, and the dives' and RENS's clock caps (the tasks of a root with an incumbent) and the LNS rounds'
  // end are clipped at it. rh_started_: the kinds (a bit per kRh kind) of the tasks that ran in the wait, to their own
  // end or to its; rh_tasks_left_: a task did not start; rh_lns_left_: the LNS rounds did not start or were cut short.
  // rh_runs_ / rh_runs_lns_: what a call runs (everything, but the call beside the tree after a cut wait: the kinds
  // not started, and the LNS rounds if they were left).
  double rh_deadline_ = kInf;
  std::atomic<unsigned> rh_started_{0};
  std::atomic<bool> rh_tasks_left_{false};
  bool rh_lns_left_ = false;
  unsigned rh_runs_ = ~0u;
  bool rh_runs_lns_ = true;
  bool rh_runs(int kind) const { return (rh_runs_ >> kind) & 1u; }
  // MILP_ROOT_RENS_ASYNC=1 (T-0921; default 0: off): the root RENS sub-MIP runs on a thread of its own, which its task
  // waits for. Once every other task of the batch has ended, an incumbent exists and no LNS rounds follow, the task
  // returns without it: the root goes on, the tree starts on one thread less, and the thread offers its point itself
  // (root_heuristics, run()). Opportunistic mode, the root heuristics before the tree only (rens_side_ok_, set around
  // that call in process_node). RensSide: what the task and the thread share (owned by both: the thread may outlive
  // root_heuristics).
  struct RensSide {
    std::mutex mu;
    std::condition_variable cv;
    int left = 0;           // tasks of the running batch not ended yet, the RENS task's own included (run_tasks)
    bool done = false;      // the sub-MIP has ended and its result is below: the task takes it
    bool released = false;  // the task has returned: the thread offers its point itself
    bool ok = false;
    std::vector<double> sol;
    SubMipStats ss;
    long long work = 0;  // the thread's work count (work::Collect), added by the task that takes the result
  };
  bool rens_side_ok_ = false;
  std::thread rens_side_th_;       // the RENS sub-MIP's thread, joinable until the tree's helper or rens_side_join joins it
  void rens_side_join(bool stop);  // stop: tell the sub-MIP to end (heur_stop_) before the join
  // MILP_LATTICE_PAIR (T-0579; lattice.hpp): the pairs of p_, found once at the start of run() (main search only), and
  // the step's counts over this search's roots (the "Lattice step" line at the end).
  LatticePairs lattice_;
  std::atomic<int> lattice_calls_{0}, lattice_found_{0}, lattice_tried_{0};
  std::atomic<long long> lattice_nodes_{0};
  void clh_point(const DualSimplex& lp);
  void clh_result(int kind, bool found, bool win, double secs);
  void clh_end();
  void clh_finish();
  std::thread fj_thread_;
  std::atomic<bool> fj_stop_{false};
  bool fj_sync_ = false;
  std::mutex fj_mu_;
  std::condition_variable fj_cv_;
  long long fj_allowed_ = 0, fj_effort_ = 0, fj_iters_mark_ = 0, fj_prev_allowed_ = 0;
  // Work count of the helper (fj_sync): its effort and work units already counted; with fj_effort_ (at each
  // checkpoint) the discount of its effort's 3 units (the conflict search's effort, early sub-MIPs) and the helper
  // thread's own work units (core/work.hpp: its sub-MIPs); at its end the same totals.
  long long fj_counted_ = 0, fj_counted_work_ = 0;
  long long fj_discount_ = 0, fj_unit_work_ = 0;
  long long fj_final_effort_ = 0, fj_final_discount_ = 0, fj_final_units_ = 0;
  long long root_fj_syncs_ = 0;  // deterministic FJ syncs during the initial root LP (MILP_DET_ROOT_SYNC)
  long long root_progress_ = 0;  // root LP iterations already added to opts_.progress
  double root_fj_wait_ = 0.0;     // their wall-clock wait (statistics only)
  long long fj_post_stamp_ = -1;  // effort stamp of solutions found after the FJ runs (repair, polish)
  bool fj_done_ = false;
  struct FjFound {
    long long stamp;  // FJ effort at the last checkpoint before the solution (deterministic)
    std::vector<double> x;
    const char* source;
  };
  std::vector<FjFound> fj_found_;
  std::mutex lns_mu_;   // opportunistic mode: guards lns_ and sub_active_
  int sub_active_ = 0;  // sub-MIPs running now (2 at a time when the search is primal-limited)
  // MILP_LNS_END_STOP (default 1 since T-0583, the root-time bundle; 0: off, as before; T-0301): opportunistic mode,
  // the tree's sub-MIPs (and their retries) and
  // dives stop with the search (stop_) instead of running to their own limits once it has ended. Before it, a
  // sub-MIP running when the gap closed kept the solve waiting for it: snp-02-004-104, gap closed at 27.5-31.3 s,
  // the run ended when the RINS sub-MIP returned at 34.9-37.1 s, or its cheap_fail retry at 42.5-48.6 s. While a
  // tree sub-MIP runs (end_subs_ > 0) the gap is also tested at every node and after every new incumbent, so the
  // search ends when the gap closes even if the sub-MIP's node is the last one open. Deterministic mode: never
  // (its sub-MIP jobs stop at deterministic points).
  bool lns_end_stop() const {
    static const bool on = knob("MILP_LNS_END_STOP", 1) > 0;
    return on && !params_.deterministic;
  }
  std::atomic<int> end_subs_{0};  // with lns_end_stop(): opportunistic tree sub-MIPs running now
  // Tree sub-MIP calls that returned after the search had ended (stopped by it, or ended meanwhile), and the time
  // the first returned (written once, by the first increment; read after the join; statistics only).
  std::atomic<long long> end_stopped_{0};
  double end_stopped_at_ = 0.0;
  void end_gap_check() {
    if (end_subs_.load() > 0 && pool_ && !stop_.load() && gap_closed(pool_->lower_bound())) stop_ = true;
  }
  std::atomic<bool> root_done_{false};  // the root node has been processed (ends the early LNS)
  // MILP_ROOT_HEUR_RULE: the early LNS goes on past the root while the root heuristics run beside the tree.
  std::atomic<bool> early_lns_open_{false};
  std::atomic<long long> lns_last_node_{0}, sub_iters_{0};
  std::atomic<long long> lns_last_iters_{0};  // search LP iterations at the last tree sub-MIP
  LnsState lns_;  // opportunistic mode; guarded by lns_mu_

  // Reliability branching. Returns the branching variable, or -1 if strong
  // branching proved the node infeasible.
  Index select_branch(Worker& w, double obj, const Basis& basis);
  // Strong-branching probe: LP gain of bounds [lb, ub] on j (kInf if infeasible). bound: the gain of an
  // optimal probe is used as a bound (root strong branching, MILP_SB_BOUNDS), so it comes from the probe's
  // safe bound (lp_bound); otherwise only a cutoff verdict is checked that way. pt (MILP_SB_REUSE): the LP point's
  // values of the node's candidates (w.scored) and its objective gain, when the probe ends optimal below the cutoff.
  // extra (MILP_ORB_FIX, an orbital down probe): further columns whose upper bound is ub too.
  // child_bound (with bound; MILP_SB_ABS_BOUND): the safe bound itself of a probe that ends optimal below the cutoff,
  // in the LP's objective; -kInf of any other probe (stopped early: no bound; infeasible or cut off: the gain says it).
  struct ProbePoint {
    std::vector<double> x;
    double gain = 0.0;
    bool ok = false, limit = false;  // a point; ended at the iteration limit
  };
  double probe(Worker& w, Index j, double lb, double ub, double obj, const Basis& basis, bool* exact,
               bool bound = false, ProbePoint* pt = nullptr, const std::vector<Index>* extra = nullptr,
               double* child_bound = nullptr);
  // Root strong branching rounds (see the definition): 0 = continue with branching, 1 = global
  // fixings applied (the root is processed again), 2 = the root is infeasible / cut off.
  int root_strong_branching(Worker& w, double obj, const Basis& basis);
  void root_tighten(Worker& w, Index j, double l, double u);
  long long root_sb_budget_ = -1;  // root strong branching LP iterations left (-1: not set yet)
  long long root_sb_base_ = 0;     // root LP iterations (initial solve + cut loop) before the first pass
  int root_sb_passes_ = 0;
  long long root_sb_fixed_ = 0, root_sb_probes_ = 0, root_sb_iters_ = 0;
  int root_sb_aborted_ = 0;  // passes ended by MILP_ROOT_SB_ABORT
  double root_sb_bound_ = -kInf;  // max over probed candidates of the smaller child bound (valid globally)
  // Its two forms, rebuilt from the gains and the probes' own bounds: MILP_SB_ABS_BOUND says which one it is.
  double root_sb_gain_bound_ = -kInf, root_sb_abs_bound_ = -kInf;
  Index root_sb_var_ = -1;        // branching candidate of the last pass (and its exact child gains)
  double root_sb_dn_ = -kInf, root_sb_up_ = -kInf;
  double root_sb_zdn_ = -kInf, root_sb_zup_ = -kInf;  // its children's own bounds
  bool root_redo_ = false, root_heur_done_ = false;
  std::vector<Index> root_seeds_;  // columns fixed by root strong branching (propagated on the next pass)
  // Root restart rule (root_restart_decision) for the current global fixings and the root's cost
  // (root_work: LP iterations x (rows + columns) of the root worker's LP; root_elapsed: seconds since the
  // restart before this search, else since its start). restart_allowed: a root restart is possible at all.
  bool restart_allowed() const;
  RestartDecision restart_check(double root_work, double root_time, Index* ints, Index* newly_fixed);
  static double root_work(const DualSimplex& lp) {
    return static_cast<double>(lp.iterations()) * (lp.num_rows() + lp.num_cols());
  }
  double root_elapsed() const { return timer_.elapsed() - (opts_.restart_t0 >= 0.0 ? opts_.restart_t0 : t_start_); }
  // Root strong branching skipped because the root restarts anyway (MILP_RESTART_SKIP_SB=1): the restart
  // decision taken then stands at the end of the root.
  bool root_sb_skipped_ = false;

  int process(Worker& w, Node& node, Node* children);
  int process_impl(Worker& w, Node& node, Node* children);
  // process()'s result for a node whose LP stopped at its cap (MILP_NODE_LP_CAP): not closed, no children; the
  // caller puts it back in the queue (node_capped). Its other results: 0 closed, 2 two children.
  static constexpr int kRequeued = 3;
  // MILP_NODE_LP_CAP = r (T-0513; 1, the default since T-0591; 0: off). Every LP solved for a tree node (its first
  // solve, the cut rounds' re-solves, the recovery ladder, the carry re-solve, the fresh LP of a node branched without
  // its own; inside each, the clean-up, the retries and the Farkas re-solves) stops at a work cap: node_cap_, r times
  // the root LP's work (at least MILP_NODE_LP_CAP_MIN, 5e9 by default, as the root's cut re-solves'
  // MILP_SLOW_ROOT_CUT), and in a deterministic tree task its share of the work left to the limit at the round's start
  // (with --work-limit; a one-thread deterministic tree has the limit as its LPs' work stop already); there the repair
  // LPs stop too (t_repair_stop). Before, a node LP had no cap at all but
  // the clock: irish-electricity's clean-ups (T-0494), turama's (T-0531) and momentum1's Farkas retry (T-0558) ran a
  // deterministic search 3 to 5 times past --work-limit, the limit being tested only at the round barriers. The node's
  // LPs also read the clock after each refactorization and stop on the search's external stop flag (a sub-MIP's: a
  // job's stop at the end of a deterministic search, which waits for its started jobs).
  // set_node_lp_cap overrides both (tests).
  static double node_lp_cap_rel();
  static double node_lp_cap_min();
  LpStatus node_solve(Worker& w, DualSimplex& lp, const LpOptions& opt);
  int node_capped(Worker& w, Node& node, Node* children);
  // Recovery ladder for a node LP that failed (numerical error, iteration limit, unbounded below the
  // root): the same basis with a fresh factorization, then a slack basis, without and with cost
  // perturbation. Returns the last status.
  LpStatus recover_lp(Worker& w, const LpOptions& opt, long long node_id);
  // Bound from an LP solved to optimality: its objective, or its safe dual bound when that is lower
  // (DualSimplex::safe_objective: a dual infeasibility hidden by row scaling or the tolerances; *below
  // set). Counted for the statistics; node_id < 0: a strong branching probe.
  double lp_bound(const DualSimplex& lp, bool* below, long long node_id);
  // root_lp_lb_ from a root LP solved to optimality: its safe dual bound, as lp_bound (the final bound's floor).
  // The LP's objective alone is no bound: on T-0107's scaled W3 model the root LP stopped at -0.70 with a reduced
  // cost of -2.9e-8 (within the dual tolerance) on a column with a range of 3.1e8, its safe bound -9.606; the
  // floor -0.70 hid a subtree dropped at -9.606 and the incumbent -0.75 came back OPTIMAL (optimum -9.6065).
  void note_root_lp_bound(const DualSimplex& lp);
  std::atomic<long long> safe_checks_{0}, safe_below_{0}, safe_ns_{0};
  // DualSimplex::check_counts at the start of run() (Farkas proof checks, unscaled dual feasibility): process-wide
  // counts, so the summary shows the difference (it includes heuristics' LPs and sub-MIPs, and concurrent
  // searches if any).
  DualSimplex::CheckCounts checks0_;
  SepaCounts gmi0_;  // gmi_reagg_process_counts at the start of run() (MILP_GMI_REAGG's "GMIREAGG all" line)
  // Verbosity 2: the primal clean-ups after the perturbation's removal since checks0_ (all, those that began with
  // at least MILP_UNPERTURB_MIN dual infeasibilities, those that reached their cap) and the returns to the dual
  // simplex (MILP_UNPERTURB_DUAL: made, declined); printed after the root and at the end (benchmarks/run.py reads
  // both, T-0045).
  void log_unperturb_counts(const char* what) {
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    log_.log(2, "%s: %lld clean-ups (%lld pivots), %lld began with many dual infeasibilities (%lld pivots), %lld reached"
             " their cap; %lld returns to the dual simplex (%lld dual iterations after them), %lld declined\n", what,
             ck.cleanup_all - checks0_.cleanup_all, ck.cleanup_all_iterations - checks0_.cleanup_all_iterations,
             ck.cleanup_big - checks0_.cleanup_big, ck.cleanup_big_iterations - checks0_.cleanup_big_iterations,
             ck.cleanup_capped - checks0_.cleanup_capped, ck.unpert_returns - checks0_.unpert_returns,
             ck.unpert_iterations - checks0_.unpert_iterations, ck.unpert_declined - checks0_.unpert_declined);
  }
  // Testing: every k-th node LP (by id, not the root) fails and cannot be recovered (MILP_DEBUG_LP_FAIL=k).
  const long long debug_lp_fail_ = static_cast<long long>(knob("MILP_DEBUG_LP_FAIL", 0));
  bool debug_fail(long long id) const { return debug_lp_fail_ > 0 && id != 0 && id % debug_lp_fail_ == 0; }
  // Testing: points to verify have their first continuous column at a bound moved outside it by this much
  // (MILP_DEBUG_POINT_SLACK=v, v <= kPolishTol), as LP points within the LP's own tolerance can be.
  const double debug_point_slack_ = knob("MILP_DEBUG_POINT_SLACK", 0.0);
  // MILP_INT_SLACK=1 (T-0141; 0 restores the old acceptance; read per search, so tests can set it):
  // a point whose integers are integral only within the integrality tolerance, and whose rounded integers break the
  // model (the offsets, times coefficients of 1e4 to 1e9, carry slack the rows need: "trickle flow" through a big-M),
  // is not a solution.
  // verified_point refuses such a point when the repair fails (the rounded integers fixed, the rest re-solved: at
  // the tight tolerances, then with the rows relaxed by just under the model check's tolerance, which a solution
  // may use), instead of taking it unrounded; an integral node LP point refused so is branched on rounding_column
  // (both children exclude its value), not closed. T-0124's lift_round case 1077001/6170: lb1 = 1 - 3.5e-9 with a
  // coefficient of 4e8 gave 1.4 units of slack on r3, the root closed at 6.921 (exact optimum 16.8108). The best
  // refused point goes to the caller (MipResult::refused_x): a presolved problem's rows can be stricter than the
  // original ones, and solver.cpp then re-solves without presolve (refused_point_holds).
  // MILP_INT_SLACK=2 (T-0164, the default until T-0172): the same, but a row counts as broken only by more than the
  // larger of the tolerance and the rounding error its computed activity may carry, k (nnz + 1) eps sum_j |a_ij x_j|
  // (MipProblem::row_allowance, k = MILP_INT_SLACK_K, 2): the refusal (the rounded point, or a repair LP's point,
  // within that is no reason to refuse: x_in is taken, as with the switch off) and solve_fixed_reduced's verdict on
  // rows of fixed integers alone. =1 kept the absolute 1e-6 there and refused the optimum on rows whose activities
  // reach 1e10 to 1e12, where one ulp is 2e-6 to 1e-4: the scaled near_integral fuzz failed about 100 cases per seed
  // (b4fb23a: 1 to 3), with answers 1.0 worse or INFEASIBLE. T-0164's table: the optima refused there need k median
  // 0.07, 99% 4.7 (the largest that k = 2 takes, 1.94); the lift bed's points below the exact optimum need k 7.7 and
  // more, the scaled timewindow 1430001 #8935's 3.4. The larger, not the sum (1e-6 + k r): see row_allowance.
  // MILP_INT_SLACK=3 (T-0172, the default): as =2, and the point itself (x_in, before rounding) is judged by the same
  // allowance, not by 1e-6 absolute (see verified_point). Against =2: 240 set deterministic, no pair changed; the
  // search fuzz identical; T-0123's r7 -1 on x86-64 as on arm64 (=2: 0).
  const int int_slack_ = static_cast<int>(knob("MILP_INT_SLACK", 3));
  const double slack_k_ = knob("MILP_INT_SLACK_K", 2.0);
  // MILP_ACCEPT_EXACT (T-0547, after T-0544; 0, the default: off; read per search): verified_point's three judgements
  // by the rows' rounding allowance (x_in, in_ok; the rounded point, rv; a repair LP's point, within) measure each
  // row's miss error-free instead (MipProblem::max_violation_exact) and allow it =1: 1e-6 + 4 ulp of the row's largest
  // term |a_ij x_j| (the project's point rule, T-0448); =3 (and any other value but 4): 1e-6 alone (the band's). The
  // allowance max(1e-6, 2 (nnz + 1) eps sum |a x|) took scaled near_parallel 5300003 #2101 without presolve: its
  // rounded point misses r2 by 2.82e-5 (allowance 1.16e-4, 4 ulp 3.15e-5), and the answer 244.6993965 is 5.0 below
  // the optimum 249.700225087 (WRONG by the band: planner, 2026-12-12). =1 takes it too; =3 refuses it (NUMERIC, the
  // optimum as incumbent). acceptance_violation counts the points the two measures judge differently; the main
  // search's log prints the counts (a line only with the switch on), MILP_DEBUG_INT_SLACK=1 each point (ACCEPT-EXACT).
  // =4 (T-0892): the point judged on its rounded integers (MipProblem::max_row_miss): 1e-6, and the rounding allowance
  // over the row's continuous terms alone, since a rounded integer carries no error. The allowance over all terms took
  // adversary intabs 8761 #27: x0 = 1.9999999999999984 on 805306368 x0 <= 1610612735.9999988, broken by 1.2e-6 at
  // x0 = 2, answered -12 for -7; =1 takes it too (4 ulp of 1.6e9 is 9.5e-7), and =3 refuses points on rows with large
  // continuous terms, whose LP values no arithmetic resolves to 1e-6 (T-0547: 683 right answers of near_parallel lost).
  // Unlike =1 and =3 it also judges the points the plain sums take (point_violation), but the point as found (x_in, site
  // 0) by the plain rule: that one is refused for what its rounded point breaks, and branched on (broken_row_column).
  // The leaves' verdicts follow the same measure (MILP_ACCEPT_EXACT_FIXED is on with it), and so does postsolve.
  const int accept_exact_ = static_cast<int>(knob("MILP_ACCEPT_EXACT", 0));
  const bool accept_rounded_ = accept_exact_ == 4 && int_slack_ >= 2;
  // The measure verified_point compares with kFeasTol: max_violation_resolved, or with MILP_ACCEPT_EXACT the exact
  // miss (site: 0 x_in, 1 the rounded point, 2 a repair LP's point; for the counts).
  double acceptance_violation(const std::vector<double>& y, int site) const;
  // MILP_ACCEPT_EXACT_FIXED=1 (T-0855; 0, the default: off, but on with MILP_ACCEPT_EXACT=4; read per search; acts only
  // with MILP_ACCEPT_EXACT and MILP_INT_SLACK >= 2): solve_fixed_reduced judges infeasibility by the measure that accepts points. It withheld
  // its verdict where a row misses by less than the rounding allowance max(1e-6, 2 (nnz + 1) eps sum |a x|), since a
  // point there would be taken; MILP_ACCEPT_EXACT refuses that point, and the leaf had neither a point nor a verdict:
  // dropped, its bound lost, NUMERIC. Scaled divisor 8220002 #591: r5 (terms 2e9) misses by 2.40e-6 with the integers
  // rounded (allowance 3.65e-6, 1e-6 + 4 ulp 1.95e-6), and the search ended NUMERIC with the optimum as its incumbent.
  // With the switch the integers' activity is summed error-free and each row allowed what max_violation_exact allows
  // it: =1 4 ulp of its largest term beyond the tolerance, =3 nothing, =4 its continuous terms' rounding. So a verdict is given only where no point of the
  // box would be accepted (a continuous term counts by its column's finite bounds, as in the allowance; =3 needs none).
  // The node LPs' own Infeasible verdicts are as without the switch.
  const bool accept_exact_fixed_ =
      accept_exact_ != 0 && int_slack_ >= 2 && knob("MILP_ACCEPT_EXACT_FIXED", accept_rounded_ ? 1 : 0) > 0;
  long long accept_exact_verdicts0_ = 0;  // g_accept_exact_verdicts when this search started
  long long accept_exact0_[3][2] = {};  // the process's counts (g_accept_exact) when this search started
  long long accept_exact_nodes0_ = 0, accept_exact_splits0_ = 0;  // g_accept_exact_nodes, _splits then (T-0663)
  // MILP_QUAD_INT_SLACK (T-0864; the default since T-0993, 0: off; read per search; needs MILP_INT_SLACK >= 2):
  // MILP_INT_SLACK's rule for quadratic rows and rows with products, each judged with the rounded integers folded into
  // it (quad_fold.hpp).
  // Without it two classes of points pass that hold only through their integers' offsets:
  //   - a quadratic row alone broken by the rounding keeps the point unrounded when the repair fails (quad_only in
  //     verified_point): a binary at 2.5e-9 times 1e8 opened a convex row by 0.25, OPTIMAL -39.47 for -28.48 (T-0839's
  //     review, qc-3-45);
  //   - a row with products carries a rounding allowance for terms that cancel (nc_fuzz --open-bounds 85602 #141: 1e15,
  //     the row missed by 4, the incumbent -2.25e15 for 3).
  // With it: such points are repaired over the rows with the integers folded in (solve_fixed_folded) or refused, a
  // refused node point is branched on as MILP_INT_SLACK's are, and solve_fixed_ints solves the folded problem.
  const bool quad_int_slack_ = int_slack_ >= 2 && quad_int_slack_enabled();
  // Null: off, or no such row with an integer column. Made in the constructor's body (p_ is initialized after it).
  std::unique_ptr<const QuadFold> fold_;
  // p_.max_violation, with the switch the folded measure, and with an exact epigraph row (MILP_OA_EXACT) at f(x): every
  // point the search takes has its eta set there, and an LP's, the tangents' value, is as far below as settle_tol
  // allows in the objective (qc-6-341 of T-0839's review: 2.4e-6 at -574, the leaf's only point refused for it).
  // MILP_ACCEPT_EXACT=4: and the rows' miss with the integers rounded, if that is larger.
  double point_violation(const std::vector<double>& x) const {
    const double v = plain_violation(x);
    return accept_rounded_ ? std::max(v, p_.max_row_miss(x, slack_k_, kFeasTol)) : v;
  }
  double plain_violation(const std::vector<double>& x) const {
    if (!fold_) return p_.max_violation(x);
    if (p_.quad_rows.empty() || !p_.exact_epigraph()) return fold_->violation(x, 0.0, kFeasTol);
    std::vector<double> y = x;
    p_.set_epigraph(y);
    return fold_->violation(y, 0.0, kFeasTol);
  }
  mutable std::atomic<long long> fold_solves_{0}, fold_infeasible_{0};  // solve_fixed_folded's, and those it refuted
  mutable std::atomic<long long> fold_refused_{0};  // points refused that the old rule takes
  long long fold_start_dropped_ = 0;  // starts that the folded rows refuse, whose objective is then no cutoff (run)
  std::atomic<long long> fold_leaves_{0};  // unsolved_branch: nodes not split on a factor (folded_leaf)
  std::atomic<long long> fold_leaf_splits_{0};  // all-integers-fixed leaves no LP settled, split on a factor instead
  // MILP_REPAIR_MARGIN (T-0329; 1, the default since T-0337; 0, the old margin; read per search): verified_point's
  // by_repair (x_in taken because a repair LP's point with its integers rounded reaches x_in's objective; x_in's
  // objective is then below the repair point's by what its integers' offsets bought) allows the repair point no
  // more than
  //   max(r, min(1e-6 max(1, min(|c^T x|, |c^T x + offset|)), claimed_tol)),
  // and never more than before (1e-6 max(1, |c^T x|)). r is the objective's rounding error, k (terms + 1) eps
  // (|offset| + sum_j |c_j x_j|) over both points (k = MILP_INT_SLACK_K, as in row_allowance); the 1e-6 is relative
  // to T-0111's scale (prune_threshold), which counts the objective's constant, as the benchmarks' judge does (a
  // point better than the optimum by more than 1e-6 of it is WRONG there); claimed_tol is what OPTIMAL claims at
  // x_in's objective (the gaps and the pruning margin: at gap 0 the pruning margin's 1e-9 of the same scale).
  // 0 allows 1e-6 relative to c^T x alone, which leaves out the constant: the scaled fuzz's implint_round 1410002
  // #5706 has columns near 1e9 (c^T x = 6.745e10) cancelled by a constant of -6.745e10, an objective of 6.44, and x_in
  // (ix1_1 = 1.97e-8, under a coefficient of 8.1e6) was taken against a repair point 0.555 worse: OPTIMAL 6.4402, the
  // exact optimum 6.99490. Its 1410001 #4046 (unscaled) takes a point 26.0 better than its repair (1.07e-7 of the
  // objective -2.4e8): -241889741.8 at gap 0, the exact optimum -241889715.802; with the switch, the claim at gap 0
  // refuses it; at the default gap (1e-4) it is taken (within 1e-6 of the objective and within the claim).
  // MILP_DEBUG_REPAIR_MARGIN=1 prints each point the two margins judge differently (REPAIR-MARGIN, stderr) with the
  // switch on or off; the search's log counts them either way.
  const int repair_margin_ = static_cast<int>(knob("MILP_REPAIR_MARGIN", 1));
  const bool debug_repair_margin_ = knob("MILP_DEBUG_REPAIR_MARGIN", 0) > 0;
  mutable std::atomic<long long> repair_margin_diff_{0};  // points by_repair takes by the old margin, not the new
  // MILP_INT_SLACK_MARGIN (T-0821, after T-0796; on by default since T-0938, 0: off; read per search): verified_point's
  // other reason to take x_in, the rounded point within the rows' rounding allowance (rv), had no objective margin: x_in
  // was stored with what its integers' offsets bought. Scaled near_parallel 7500002 #7534: an integer column at 87 + 9.5e-7, cost
  // -2.85, OPTIMAL -0.4752458961 for the exact optimum -0.4752431813, better than any integral point. With the switch
  // the rounded point, which holds, is stored where x_in's objective is better by more than
  //   max(r, 1e-6 max(1, min(|c^T x|, |c^T x + offset|))),
  // r the objective's rounding error over both points, as MILP_REPAIR_MARGIN has it; and it is reported as a repaired
  // one (in_only 1), so integral_point_closes does not close the node on it: split on the offset integer, or closed
  // with every integer fixed. No claimed_tol here: at gap 0 an offset worth 1e-8 then keeps the tree open to the node
  // limit (T-0796: 271 right answers lost on eight near_parallel seeds, none with 1e-6).
  const bool slack_margin_ = knob("MILP_INT_SLACK_MARGIN", 1) > 0;
  long long slack_margin_points0_ = 0, slack_margin_rounded0_ = 0;  // the process's counts when this search started
  // MILP_ROUND_MISS (T-0890; 0, the default: off; read per search): a node with fractional candidates is branched
  // first on an integer that sits inside the integrality tolerance but whose rounding breaks a model row by more than
  // kFeasTol (round_miss_column), before the branching rule looks at the fractional ones. Such an integer is never a
  // candidate, and where another block of the model stays fractional at every node, the node never reaches
  // integral_point_closes, which would refuse its point and split that integer (MILP_INT_SLACK). Scaled
  // near_parallel 8730001 #10687 (since MILP_AGG_PIVOT=2): t3 = 1 - 9.66e-10 holds r1 (terms 8440) exactly, t3 = 1
  // misses it by 8.15e-6; the other block's lattice integers (up to 2.2e8) stayed fractional, the bound at -8.286
  // with the incumbent -7.743, and the tree branched them one unit per level to its limit. Not at the root (its
  // strong branching and fixings stay as they were). Children as split_children's (no pseudocost update).
  // An integer past its node bound by up to the integrality tolerance counts too, rounded to that bound; where it is
  // the one charged with the broken row, it cannot be split, and the node's LP is solved again as an unsolvable one
  // (unsolved_branch: cold, over the model rows, the integer starting at its bound). #10687 in the default mode at 4
  // threads: the child t3 >= 1 kept its parent's point, t3 basic at 1 - 9.66e-10 inside the LP's tolerance, r1 held
  // and the bound unmoved, and the tree ground on in that subtree (all 6 runs at the node limit). Solved again, the
  // child is infeasible, as its warm-started LP found it in the deterministic mode, and the tree ends in 7 to 13 nodes;
  // in about 4 runs of 10 that LP's ray does not verify (r1's miss is inside its tolerance), and the child's subtree
  // is split without its LP down block 2's domains until propagation closes it (150 to 555 nodes in 90 runs).
  const bool round_miss_ = round_miss_enabled();
  // MILP_OBJ_MARGIN (T-0333; 1, the default since T-0337; 0, the old margins; read per search): the other
  // comparisons of an objective with 1e-6 max(1, |v + offset|), relative to the objective with its constant, judged
  // as MILP_REPAIR_MARGIN judges by_repair (objective_margin): integral_point_closes' "attained" (a node closes on its
  // integral LP point, the point verified or repaired up to that much above the LP's objective), integral_lp_closes'
  // "below" (MILP_INT_CLOSE: the same tolerance on the other side, rule (1)'s symmetry) and refused_holds_original
  // (MILP_INT_SLACK_ORIG: a refused point taken if the problem before presolve holds it, rounded, up to that much
  // above its objective).
  // T-0330 (flavour B): with a constant K, a model whose c^T x is small closes a node 1e-6 |K| short of its bound
  // (1e6 at K = 1e12): within the default gap (1e-4 of the same |v + K|), beyond the claim at --gap below 1e-6
  // (claimed_tol). With the switch on, each test runs only where the old margin takes (closes), so it can only
  // refuse: the old margin, and within it the larger of the rounding and the smaller of 1e-6 relative to T-0111's
  // scale (min(|v|, |v + offset|)) and what OPTIMAL claims at v. In the two closures the point's objective is c^T x
  // summed without the offset (cost_value), compared with the LP's (also without it), and the rounding is the two
  // sums' (objective_noise without the offset): through the constant (p_.objective less the offset) the value is
  // quantized to ulps of |K| (1.2e-4 at 1e12; T-0330's lost point), and so would the margin be.
  // refused_holds_original compares two objectives that both carry the constant (the check's answer is the problem
  // before presolve's): there the rounding counts it. Postsolve's margins of the same kind (postsolve_result,
  // round_postsolved, refused_point_holds) follow the same switch, read there per call (postsolve.cpp).
  // MILP_DEBUG_OBJ_MARGIN=1 prints each comparison the two margins judge differently (OBJ-MARGIN, stderr) with the
  // switch on or off; the search's log counts them per site either way.
  const int obj_margin_ = static_cast<int>(knob("MILP_OBJ_MARGIN", 1));
  const bool debug_obj_margin_ = knob("MILP_DEBUG_OBJ_MARGIN", 0) > 0;
  const bool obj_margin_on_ = obj_margin_ > 0 || debug_obj_margin_;
  // per site: integral_point_closes, integral_lp_closes, refused_holds_original
  mutable std::atomic<long long> obj_margin_diff_[3] = {};
  // MILP_OBJ_MARGIN's margin for an objective v (without the offset) compared with another, rounding the error the
  // two values as computed may carry: min(old, max(rounding, min(1e-6 max(1, min(|v|, |v + offset|)),
  // claimed_tol(v)))), old = 1e-6 max(1, |v + offset|).
  double objective_margin(double v, double rounding) const {
    const double old_margin = 1e-6 * std::max(1.0, std::abs(v + p_.offset));
    const double scale = std::min(std::abs(v), std::abs(v + p_.offset));
    return std::min(old_margin, std::max(rounding, std::min(1e-6 * std::max(1.0, scale), claimed_tol(v))));
  }
  // MILP_OBJ_MARGIN: a comparison the old margin passes and the new one does not, at site (obj_margin_diff_'s
  // index): counted, and printed with MILP_DEBUG_OBJ_MARGIN; a and b the values compared (without the offset).
  void note_obj_margin(int site, double a, double b, double old_margin, double new_margin, double rounding) const;
  // c^T x (and the quadratic objective's part), summed without the offset: p_.objective(x) - p_.offset computed
  // from zero.
  double cost_value(const std::vector<double>& x) const;
  // MILP_REDUCED_TOL=1 (T-0295; the default since T-0304, 0 as before; read per search): solve_fixed_reduced's Infeasible
  // verdict only where the model's tolerance supports it. The LP scales a row by its entries, so a row that keeps
  // only tiny continuous entries once the integers' activity is in its sides is held to a tolerance far below the
  // model's (absolute) one, and a miss of 1e-11 there became an exact Farkas proof: search fuzz conflict 1580003
  // MILP_LMIP=0 #1650 closed a node holding the optimum (-13 against -16). See solve_fixed_reduced.
  const int reduced_tol_ = static_cast<int>(knob("MILP_REDUCED_TOL", 1));
  // MILP_REDUCED_POINT=1 (T-0366; the default since T-0382, 0 as before; read per search; acts only with
  // MILP_REDUCED_TOL=1, on its no-verdict path): before solve_fixed_reduced gives up, the reduced LP once more with each row of a single
  // continuous column as bounds on that column, the point returned only if the model check takes it. The LP holds a
  // row of tiny entries far tighter than the model does: scaled presolve fuzz sparsify 3370003 #11559 closed the
  // node holding the optimum (32 against 36.75) on a row -0.0041 c1 = rhs' that c1's upper bound misses by 4.3e-8.
  const int reduced_point_ = static_cast<int>(knob("MILP_REDUCED_POINT", 1));
  // MILP_OA_PROOF=1 (T-0839; the default since T-0993; read per search): with quadratic rows, an assignment of the integers is closed
  // only on a proof. The LP with the integers fixed that failed numerically is solved again over the continuous columns
  // (solve_fixed_reduced, with its tangent rounds), as for a linear model, and "primal infeasible" of the conic method
  // counts only if its certificate holds on the model's data (conic_infeasible_proven). Without it that word closed the
  // leaf: T-0831's models with rows x + 1e9 z <= 1e9, where the conic method calls feasible assignments infeasible
  // (INFEASIBLE for an optimum of -1.183).
  const bool oa_proof_ = knob("MILP_OA_PROOF", 1) > 0;
  // MILP_INC_FINITE (T-0203, branch_and_bound.hpp): no incumbent beyond kIncumbentLimit or not finite, from any
  // source (the workers' try_incumbent, accept_incumbent); the points so refused that would have been taken, those
  // of them that were node LP points, and the least objective of the latter: such a point still closes its node
  // (integral_point_closes and the all-integers-fixed re-solves), so the subtree's bound lives on there (finish,
  // the bound reported to on_incumbent). A refused heuristic point closes nothing.
  const bool inc_finite_ = incumbent_finite_check();
  // MILP_INC_BELOW_BOUND=1 (T-0399; the default since T-0574, 0 as before; read per search): see
  // below_bound_resolve.
  const bool below_bound_ = knob("MILP_INC_BELOW_BOUND", 1) > 0;
  bool below_ints_ = false;  // the problem has an integer column (an LP has no search that could find such a point)
  // below_bound_: re-solves of points below the proven bound tried; points replaced by their re-solved point not
  // below the bound; points and re-solved points taken with the bound or the re-solve in doubt; points taken as they
  // were, the re-solve undecided (statistics; below_polished_ also counts against kBelowPolishes); points refused, the
  // re-solve stopped at a deterministic tree task's share of the work left (MILP_NODE_LP_CAP's repair stop).
  std::atomic<long long> below_polished_{0}, below_taken_{0}, below_doubt_{0}, below_kept_{0}, below_capped_{0};
  // below_bound_: the re-solves' verdicts by the integers they fixed (BelowVerdict; at most kBelowPolishes, in
  // deterministic mode at most that many by the round's start and each worker's own since; a point with the same
  // integers takes its verdict without a re-solve), and how many points did.
  static constexpr long long kBelowPolishes = 20;
  std::mutex below_mu_;
  std::vector<BelowVerdict> below_seen_;
  std::atomic<long long> below_same_{0};
  // below_bound_: the least proven bound at which a node closed on a node LP point that was replaced (its subtree's
  // bound lives on there), and what of it counts against the incumbent inc (without the offset): kInf where inc's
  // pruning threshold does not reach above it (the tree prunes such a subtree too).
  std::atomic<double> below_lp_bound_{kInf};
  double below_lp_lost(double inc) const {
    const double b = below_lp_bound_.load();
    return is_finite(inc) && b >= prune_threshold(inc) ? kInf : b;
  }
  // node: the worker whose node offers the point (nullptr off the tree).
  // false: the point refused (its re-solve stopped at MILP_NODE_LP_CAP's repair stop), x and obj as they were.
  bool below_bound_resolve(std::vector<double>& x, double& obj, const char* source, const Worker* node);
  // Deterministic mode: a worker's verdicts of the round (Worker::below_new) into the shared ones, at the merge.
  void below_merge(Worker& w);
  // below_bound_, the main search only (sub-MIPs and their callers keep their incumbents as they are).
  bool below_on() const { return below_bound_ && below_ints_ && opts_.sub_mip_heuristics; }
  // The bound the search has proved (below_bound_resolve): the trivial bound and below_note_bound's (the root LP's
  // safe bound, the root bound, and the tree's bound once its workers ended; set under inc_mu_, only rises).
  std::atomic<double> below_lb_{-kInf};
  double below_proven() const { return std::max(trivial_lb_, below_lb_.load()); }
  void below_note_bound(double b, bool free = false);
  bool below_reduced_ = false;  // the root LP's column bounds were once tighter than the problem's (note_root_lp_bound)
  // below_bound_recheck: incumbents dropped (replaced by their re-solved point).
  std::atomic<long long> below_demoted_{0};
  // The incumbent and cutoff the drop left (its points offered again): the deterministic root cut loop's values in
  // place of those at its start.
  std::atomic<double> below_after_inc_{kInf}, below_after_cutoff_{kInf};
  // v below the bound b by more than the claimed tolerance at either end; by more than the re-solve's tolerance.
  bool below_by_margin(double v, double b) const { return b - v > std::max(claimed_tol(v), claimed_tol(b)); }
  bool below_slightly(double v, double b) const { return b - v > 1e-9 * std::max(1.0, std::abs(b + p_.offset)); }
  void below_bound_recheck();
  // Incumbents against a proven verdict (ContradictCounts, T-0589; counting only). root_infeasible_: the root LP over
  // the problem's own column bounds was proven infeasible (2: on a ray within the primal tolerance only).
  // tree_bound_on_: the root has ended, so the pool's bound holds for every point below the cutoff. contra_tree_: the
  // points taken below it.
  bool contra_on() const { return below_ints_ && opts_.sub_mip_heuristics; }
  std::atomic<int> root_infeasible_{0};
  std::atomic<bool> tree_bound_on_{false};
  std::atomic<long long> contra_tree_{0};
  // v below the bound b by more than the gap tolerances at either end (1e-9 relative at least). Not below_by_margin:
  // with an integral objective its tolerance is nearly 1, and its thresholds count in a statistic (prune_threshold).
  bool contradicts(double v, double b) const {
    const double m = std::max({1.0, std::abs(v + p_.offset), is_finite(b) ? std::abs(b + p_.offset) : 0.0});
    return b - v > std::max(params_.mip_abs_gap, std::max(params_.mip_rel_gap, 1e-9) * m);
  }
  void note_root_infeasible(const DualSimplex& lp);
  // MILP_SOFT_GRID (T-0734; solver/soft_grid.hpp). soft_grid_closes: at a check that ends the whole search, the gap
  // still open: whether the certificate closes it and may (mode 2). It takes the pool's, stop_mu_'s and inc_mu_'s locks
  // in turn. soft_grid_raise: the bound b (without the offset) raised, both as bounds on the model's objective, rounded
  // down; value = -kInf where nothing was raised. soft_grid_stop_: the search ended on it.
  struct SoftGridBound {
    double lower = -kInf, value = -kInf, k0 = 0.0;
  };
  SoftGridBound soft_grid_raise(double b) const;
  bool soft_grid_closes();
  std::atomic<bool> soft_grid_stop_{false};
  std::mutex soft_grid_mu_;  // the last incumbent checked in the model's columns, by its inc_version_
  long long soft_grid_version_ = -1;
  SoftGridPoint soft_grid_point_;
  double contra_tree_bound();  // -kInf: nothing proven (takes the pool's lock: not under inc_mu_)
  void count_contradictions(const MipResult& res, double inc);
  // MILP_ROOT_CONTRADICT (T-0589, on since T-0659; branch_and_bound.hpp: root_contradict_enabled): an OPTIMAL answer that one
  // of the contradictions above holds (a bound one only by contradicts_far) is not given. contra_tree_far_: the
  // points taken below the tree's bound by that margin. contra_decide: 0 no contradiction; 1 a proven ray
  // (root_unbounded_ set: UNBOUNDED with the incumbent); 2 NUMERIC, nothing proven; 3 NUMERIC, the re-solve Optimal.
  const bool contra_fix_ = root_contradict_enabled();
  std::atomic<long long> contra_tree_far_{0};
  // The margin is 1e-5 of the objective's magnitude at the point x (v's): the objective with the offset, and the
  // values compared without it and the terms that sum to them (|offset| + sum |c_j x_j|), at which v and b are
  // rounded. An offset of 4.9e12 that leaves an objective of 6.3 puts their ulp at 1e-3 (the search fuzz's margin
  // family: an incumbent one ulp below the root LP's bound is no contradiction).
  double contra_terms(const std::vector<double>& x) const {
    double t = std::abs(p_.offset);
    if (static_cast<Index>(x.size()) == p_.num_cols()) {
      for (Index j = 0; j < p_.num_cols(); ++j) t += std::abs(p_.cost[j] * x[j]);
    }
    return t;
  }
  bool contradicts_far(double v, double b, double terms) const {
    const double m = std::max({1.0, std::abs(v + p_.offset), is_finite(b) ? std::abs(b + p_.offset) : 0.0});
    const double t = std::max({m, std::abs(v), is_finite(b) ? std::abs(b) : 0.0, terms});
    return b - v > std::max(params_.mip_abs_gap, std::max(params_.mip_rel_gap, 1e-9) * m) + 1e-5 * t;
  }
  int contra_decide(double inc);
  LpStatus contra_resolve(std::vector<double>& d);
  std::atomic<long long> inc_refused_{0};
  std::atomic<long long> inc_refused_lp_{0};
  std::atomic<double> refused_lp_bound_{kInf};
  bool obj_open_ = false;  // a cost on a column whose bound is open in the improving direction (the constructor)
  // Refuses (and counts) the point if the switch is on and it is beyond the limits; obj is p_'s without the offset.
  bool refuse_beyond_limits(const std::vector<double>& x, double obj, const char* source) {
    if (!inc_finite_ || !beyond_incumbent_limits(x, obj, obj_open_)) return false;
    ++inc_refused_;
    if (source && std::strcmp(source, "LP") == 0) {
      ++inc_refused_lp_;
      const double b = std::isnan(obj) ? -kInf : obj;
      double cur = refused_lp_bound_.load();
      while (b < cur && !refused_lp_bound_.compare_exchange_weak(cur, b)) {
      }
    }
    return true;
  }
  // MILP_SPATIAL_RAY (T-0204, branch_and_bound.hpp: improving_ray): an incumbent that moved along open columns, or
  // improved by half the previous objective's magnitude, is tested for an improving ray from it (spatial_ray_test,
  // in accept_incumbent before it replaces the previous one, under inc_mu_); one found ends the search as an
  // unbounded root LP does (root_unbounded_: UNBOUNDED with the incumbent). ray_on_: the constructor.
  bool ray_on_ = false;
  bool ray_found_ = false;  // under inc_mu_: no incumbent after it
  std::vector<char> ray_derived_;  // product (Bilinear::w) and epigraph columns: improving_ray computes them
  long long ray_tests_ = 0, ray_dirs_ = 0;  // incumbents tested, directions tried (under inc_mu_)
  // prev: the previous point (nullptr: inc_x_); force: test whatever the move (MILP_ROOT_CONTRADICT); why: the log's.
  void spatial_ray_test(const std::vector<double>& x, double obj, double prev_obj,
                        const std::vector<double>* prev = nullptr, bool force = false,
                        const char* why = "MILP_SPATIAL_RAY");
  mutable std::atomic<long long> slack_resolved_{0};  // MILP_INT_SLACK=2: points taken within the rows' rounding error
  mutable std::atomic<long long> slack_refused_{0};  // MILP_INT_SLACK: points refused (verified_point)
  std::atomic<long long> slack_branches_{0};          // MILP_INT_SLACK: branchings on such a point's column
  mutable std::atomic<long long> slack_relaxed_{0};  // MILP_INT_SLACK: points repaired with the rows relaxed
  // MILP_ROOT_REPAIR_CAP: points with a repair deadline that needed the fixed-integer re-solves; of their re-solves,
  // those the deadline shortened (stopped at it) or skipped (due past it).
  mutable std::atomic<long long> repair_dl_points_{0}, repair_dl_cut_{0}, repair_dl_skipped_{0};
  // MILP_INT_SLACK_ORIG (SearchOptions::refused_check): points about to be refused that were offered to the check,
  // and those taken because a point of the problem before presolve made from them holds at their objective.
  mutable std::atomic<long long> slack_orig_tried_{0};
  mutable std::atomic<long long> slack_orig_taken_{0};
  // MILP_INT_SLACK_ORIG (T-0253): such points not checked because, taken, they come out no better than the caller's
  // bound (verified_point's check_below).
  mutable std::atomic<long long> slack_orig_skipped_{0};
  // Whether opts_.refused_check takes x_in (see there): the objective it answers is within 1e-6 (relative) of
  // x_in's own (internal, incl. the offset). A worse one says the offsets bought objective: refused as before.
  bool refused_holds_original(const std::vector<double>& x_in) const {
    if (!opts_.refused_check) return false;
    ++slack_orig_tried_;
    const double o = p_.objective(x_in);
    const double v = opts_.refused_check(x_in);
    const double old_margin = 1e-6 * std::max(1.0, std::abs(o));
    if (!(v <= o + old_margin)) return false;
    if (obj_margin_on_) {
      // MILP_OBJ_MARGIN (see there): both values carry the constant, so their rounding counts it.
      const double rounding = objective_noise(x_in, x_in);
      const double margin = objective_margin(o - p_.offset, rounding);
      if (!(v <= o + margin)) {
        note_obj_margin(2, v - p_.offset, o - p_.offset, old_margin, margin, rounding);
        if (obj_margin_ > 0) return false;
      }
    }
    ++slack_orig_taken_;
    return true;
  }
  mutable std::atomic<long long> slack_reduced_{0};  // MILP_INT_SLACK: fixed-integer LPs re-solved without the integers
  mutable std::atomic<long long> slack_reduced_failed_{0};  // ... whose re-solve failed too (no verdict, no point)
  // MILP_REDUCED_TOL: rows of solve_fixed_reduced judged by their continuous part's range (infeasible, dropped,
  // widened by the tolerance), and the LP's Infeasible verdicts whose ray proves nothing at the model's tolerance.
  mutable std::atomic<long long> reduced_tol_infeasible_{0}, reduced_tol_dropped_{0}, reduced_tol_widened_{0};
  mutable std::atomic<long long> reduced_tol_unproven_{0};
  // MILP_REDUCED_POINT: no-verdict reduced LPs re-solved with their singleton rows as column bounds, and those whose
  // point the model check took.
  mutable std::atomic<long long> reduced_point_tried_{0}, reduced_point_found_{0};
  // MILP_INT_SLACK: the refused point of least objective (ties: the lexicographically smaller), for
  // MipResult::refused_x.
  mutable std::mutex refused_mu_;
  mutable std::vector<double> refused_x_;
  mutable double refused_obj_ = kInf;
  // Testing (T-0164): MILP_DEBUG_INT_SLACK=1 prints, for every point MILP_INT_SLACK refuses, one line per row its
  // rounded integers break (INTSLACK-ROW: the violation, sum |a x|, the row's largest |a| and norm, the integers'
  // offsets), and a line at the start of each search (INTSLACK-SEARCH), to stderr.
  const bool debug_int_slack_ = knob("MILP_DEBUG_INT_SLACK", 0) > 0;
  void debug_refusal(const std::vector<double>& x_in, const std::vector<double>& x) const;
  // MILP_INT_SLACK=3: whether the rounded point x breaks, by more than its allowance, a row that x_in itself meets
  // only within its allowance (past 1e-6 absolute); see verified_point.
  bool breaks_allowance_row(const std::vector<double>& x_in, const std::vector<double>& x) const;
  // Two children of node splitting column j at the non-integral value v (j <= floor(v), j >= ceil(v)), each with
  // the given bound and no stored basis or pseudocost update; returns 2.
  int split_children(Worker& w, Node& node, Node* children, Index j, double v, double bound);
  // Last resort when the node LP cannot be solved: solve the node's bounds over the model rows alone
  // in a fresh LP and branch on its point, or split the domain of an unfixed integer column, so the
  // subtree stays in the search (bound: the node's). Returns the number of children (0: pruned or,
  // if nothing can be branched on, dropped with its bound recorded as lost).
  int unsolved_branch(Worker& w, Node& node, Node* children);
  // SearchOptions::answer_exact (MILP_ANSWER_RETRY, T-0765). made_exact: whether x may be an incumbent; a point that does
  // not hold exactly is replaced by the repaired one (*repaired; *obj without the offset) or refused.
  // exact_leaf: ends a node with every integer column fixed by exact_repair from x: its point is offered, and the
  // node is closed if it has none, if its proven bound reaches the cutoff or if the point attains that bound; else it
  // is dropped with that bound as lost.
  bool all_integers_fixed(const Worker& w) const;
  bool made_exact(std::vector<double>& x, double* obj, bool* repaired) const;
  void exact_leaf(Worker& w, const Node& node, const std::vector<double>& x, double bound);
  // An integral node LP point (objective lp_obj) closes its node: it is offered as an incumbent, and the node
  // closes if its LP bound then reaches the cutoff, or if the point is feasible at the LP's objective (within
  // 1e-6 relative): the subtree's optimum. A point feasible only after repairing what the LP's tolerance
  // allowed, at a clearly worse objective, does not: the LP gained by the tolerance and better points may
  // remain below (a node LP gaining by its tolerance, e.g. through big-M rows; found reviewing the path of the
  // drayage-25-23 wrong answer, which had another cause).
  // *feasible: false if the point is not feasible even after the repair.
  // A point whose integers, once rounded, violate the model (feasible only with integers off by up to the
  // integrality tolerance) and whose repair (the rounded integers fixed, the rest re-solved) succeeds closes only
  // if the repaired point attains the LP's objective, or if every integer column is fixed in the node (then the
  // repaired point is the subtree's optimum); else *moved (if given) is set: the rounding moved the value, and the
  // node is branched on rounding_column. If the repair fails, the point is judged unrounded, as before (the
  // incumbent keeps it too). MILP_INT_CLOSE_EXACT=0: such a point always closes at its unrounded objective, the
  // rule before v0.15.2. T-0107's scaled fuzz: a binary at 5.5e-7 with a coefficient of 6.1e6 bought 3.4 of
  // slack on a row with a side of 2e9; the node closed at the LP's value, its repair was 92 worse, and the
  // optimum (that binary at 1) was lost.
  // *refused (MILP_INT_SLACK): the point was refused because its rounded integers break the model and the repair
  // failed; the node is then branched on rounding_column.
  // *capped (MILP_NODE_LP_CAP, T-0591): the point lies below the proven bound and its re-solve stopped at the work
  // left (below_bound_resolve refused it): no verdict, so the node does not close on it and is branched without it.
  // *exact_refused (MILP_ACCEPT_EXACT, T-0663): the point was refused (not *refused) after the exact measure refused
  // it, or its rounded point, where the rounding allowance takes them: the caller gives the node up
  // (exact_refused_close).
  bool integral_point_closes(Worker& w, const std::vector<double>& sol, double lp_obj, bool* feasible = nullptr,
                             bool* moved = nullptr, bool* refused = nullptr, bool* capped = nullptr,
                             bool* exact_refused = nullptr);
  // MILP_ACCEPT_EXACT (T-0663; with the switch only): a node whose integral LP point the exact measure refuses and
  // the rounding allowance takes (integral_point_closes' *exact_refused) is given up as unsolved_branch gives up a
  // leaf it cannot decide: no children, its bound kept as lost (lost_bound_; no OPTIMAL above it, no INFEASIBLE).
  // Without this, the node went to unsolved_branch, whose fresh LP gave the same point, refused again, and then to a
  // domain split whose half holding the point had the same LP bound: scaled near_parallel 6550002 #5953 (T-0662)
  // refused 54722 points in 20 s with 27357 open nodes at the root's bound, the LP admitting the point for 1.3e8
  // values of p. Returns 0 (the number of children).
  int exact_refused_close(const Node& node, double bound);
  // Whether such a node is given up (exact_refused_close) or decided as without the switch (unsolved_branch's
  // split): each worker splits its first MILP_ACCEPT_EXACT_SPLITS (100 when unset; 0 gives every such node up) and
  // gives up the rest. The split finds the exact point within some hundred nodes on most fuzz models where the
  // measure refuses one (presolve fuzz, seeds 6630001-3 and near_parallel 6550002/6550006: giving up every node lost
  // 226 cases that the split decides, 146 of them NUMERIC with the right answer, a given-up bound 3e-8 below it), and
  // never on the lattice pair, whose storm the budget ends. Per worker, so deterministic mode stays reproducible; a
  // node counts once (its point refused at the node, then in unsolved_branch).
  bool exact_refused_gives_up(Worker& w, const Node& node);
  // MILP_FIXED_LP_SAFE (fixed_lp_safe_enabled, branch_and_bound.hpp; per search, so a test can set it): T-0694's M3.
  // A pure LP whose optimum its duals do not prove went through unsolved_branch's fresh LP to its re-solve with every
  // integer fixed, the same LP once more, and closed there on "Optimal": a one-row LP (T-0693's ratio family, #275)
  // ended OPTIMAL at 3.7e-9 beside its own safe bound -687104, which is the optimum. It cures no such LP (the dual
  // simplex stopped above the optimum: the mechanisms are its own), it takes the claim away.
  // =2 (T-0848): the same rule where integral_point_closes ends a node with every integer fixed on its repaired point.
  // That point is the optimum of a cold LP over the model's column bounds, taken for the subtree's optimum unproven:
  // prod 7300 #5813 without presolve, 4 threads: the node's LP reached the optimum -19 (proven), its point one ulp of
  // 2.6e13 off a row; the repair LP stopped at -13 with no bound, the node closed on it, and the answer was OPTIMAL at
  // the incumbent -17. Not closed there, the node goes on to unsolved_branch, whose leaf decides by the rule above.
  const bool fixed_lp_safe_ = fixed_lp_safe_enabled();
  const bool fixed_lp_safe_repaired_ = fixed_lp_safe_level() >= 2;
  const bool fixed_lp_point_ = fixed_lp_point_enabled();  // MILP_FIXED_LP_POINT (branch_and_bound.hpp)
  // Whether a leaf with every integer fixed closes on a point of objective z when its LPs and its node prove the bound
  // `proven` (kInf: the LP's optimum is confirmed): no point below the cutoff, or none better than z by more than
  // OPTIMAL claims.
  bool fixed_lp_proves(const Worker& w, double z, double proven) const {
    return proven >= cutoff(w) || proven >= z - claimed_tol(z);
  }
  // MILP_INT_CLOSE (T-0211; 1 on, the default since T-0286; 0 off, the old search): an integral node whose LP
  // optimum is the incumbent, and that only rounding noise kept open, closes as pruned instead of going to
  // unsolved_branch's domain split. T-0197: the split then bisects a general integer whose cost is tiny until its
  // offsets' cost exceeds the noise (~2.3e7 leaves on t0162_tight_row683 with MILP_IMPLBD_MARGIN=1; on main 15 of 12000 scaled tight_row cases of seed
  // 1970001 end at the node limit). Two kinds of noise, two rules:
  // (1) The objectives compared (integral_point_closes' "attained"): the verified point's objective may exceed the
  // LP's by the rounding error of the two sums as computed (objective_noise: (n + 2) eps sum_j |c_j x_j| each, the
  // offset's ulp on top) besides the 1e-6 relative to |c^T x + offset| it had. Scaled tight_row 1970001 #506, #1030,
  // #1565: an offset of 1e13 to 3e14 cancels c^T x down to 400-25000; the node LP's point, integral and exactly
  // feasible (viol 0), is the LP optimum, yet its objective by p_.objective came out one or two ulps of c^T x
  // (0.002 to 0.06) above lp.objective(), more than 1e-6 of the displayed value: "worse than the LP bound once
  // exactly feasible" at every node. The point the noise allows is the LP's optimum to within the rounding of the
  // sums; a point the repair moved by more than that still does not close.
  // (2) The safe bound (lp_bound, integral_lp_closes): an Optimal LP (the node LP, or unsolved_branch's fresh one)
  // whose point has every integer within the integrality tolerance, whose objective reaches the cutoff and whose
  // safe bound does not. t0162_tight_row683 with the margin: the fresh LP of such a node is the incumbent
  // (-235.0705033, cutoff -235.0705036), its safe bound -235.2111 lower by its rounding term alone (charge 0, term
  // 0.158: a column at 7.2e8, |y b| up to 1e14).
  // The safe bound is there because the LP's objective is not always a bound at these magnitudes: T-0148 and
  // T-0151's dual simplex stops above the optimum along a long column with a reduced cost inside the dual
  // tolerance. Rule (1) keeps the safe bound's verdict (the callers still require it). Rule (2) trusts the LP's
  // optimum only on this evidence, all of it:
  //   - the LP's objective and the Lagrangian of its own duals as computed (the safe bound before its error term)
  //     are both at or above the cutoff: the primal and the dual side of the LP each prune the node;
  //   - that Lagrangian has no charge: no reduced cost or row dual of the wrong sign toward an infinite bound, not
  //     even inside the dual tolerance (T-0148 and T-0151's class is excluded); the safe bound falls short only by
  //     its worst-case bound on the rounding of the Lagrangian's own sums, which branching does not shrink (the
  //     children's LPs have the same terms);
  //   - the solve's range repair was not rejected (a rejection says the objective is above what its duals prove);
  //   - the point, its integers rounded (or repaired), passes the model check (verified_point) with an objective
  //     at or above the cutoff: the LP's optimum is a solution no better than the incumbent;
  //   - that objective is the LP's to within rule (1)'s allowance on both sides, not only "not worse" (attained):
  //     the LP's optimum is this solution. A verified point below the LP's objective beyond the sums' rounding is a
  //     point of the node's region better than what the LP calls its optimum (or one the repair took out of the
  //     node's bounds): the LP stopped above its optimum, and its objective and duals prove nothing about the
  //     subtree. Scaled tight_row 2110005 #100 (row scaled, link rows): the root's LP objective -0.6245678, its
  //     integral point verified at -0.6262357 (1.7e-3 lower, the incumbent), the Lagrangian 422 with a rounding
  //     term of 1.7e5; a child's LP then reaches -0.6267652. Without this check the root closed (the answer the
  //     exact optimum, -0.6262357, but on no evidence);
  //   - a linear model (no quadratic rows or products).
  // That is the trust the search places in the LP already where it ends this path: with every integer fixed,
  // unsolved_branch closes a leaf on solve_fixed_ints' Optimal point without a safe bound (unless MILP_FIXED_LP_SAFE
  // is on, the default since T-0723); the split only repeats the same claim at every leaf below. Under either rule the
  // node counts as pruned:
  // neither its safe bound nor its LP objective floors the final bound (a floor 0.14 below the incumbent at gap 0 is NUMERIC, or OPTIMAL with
  // a gap above its tolerance; under rule (1) the floor would be the noise itself), so the answer's claim rests on
  // these LPs to within their rounding, as at the leaves. The search fuzz's planted optima check it: the closure is
  // reported as any node closure (DEBUG-SOL "containing the optimum closed").
  const bool int_close_ = knob("MILP_INT_CLOSE", 1) > 0;  // per search, so a test can set it
  std::atomic<long long> int_closed_{0};                  // nodes closed by rule (2) (statistics)
  std::atomic<double> int_close_gap_{0.0};                // the largest LP objective minus safe bound it closed
  std::atomic<long long> int_close_below_{0};             // rule (2) refused: the point below the LP's objective
  std::atomic<long long> int_noise_closed_{0};            // points attained by rule (1) only
  std::atomic<double> int_noise_gap_{0.0};                // the largest objective difference rule (1) allowed
  // range_rejected: lp's solve's range-repair verdict (lp.range_rejected() right after it: a later solve of the same
  // DualSimplex, as polish_integral_lp's, resets it and restore_state does not put it back).
  bool integral_lp_closes(Worker& w, const DualSimplex& lp, bool range_rejected, const std::vector<double>& sol,
                          long long node_id);
  // Rule (1)'s allowance: a bound on how far the objectives of x and y as computed (c^T x by the LP, p_.objective
  // less the offset) may lie apart where their exact values are equal; (n + 2) eps (sum_j |c_j| max(|x_j|, |y_j|)
  // + |offset|) over the n nonzero costs, eps = 2u (each n-term sum within gamma_n ~ n u of its exact value; the
  // offset added and taken off again, half an ulp of the larger of the two each). with_offset false (MILP_OBJ_MARGIN,
  // the sums computed without the offset, cost_value): |offset| left out.
  double objective_noise(const std::vector<double>& x, const std::vector<double>& y, bool with_offset = true) const;
  // The integer column of x (strictly inside its node bounds and not exactly integral) whose rounding moves the
  // most: the largest distance to the nearest integer times the column's largest coefficient (objective or
  // rows). -1 if none. Both children of a branching on it exclude its value in x.
  Index rounding_column(const Worker& w, const std::vector<double>& x) const;
  // MILP_ACCEPT_EXACT=4 (-1 without it): the same for a point refused because its rounded integers break a row
  // (MipProblem::max_row_miss): the column whose rounding moves such a row the most, however close to its integer
  // (rounding_column leaves out a value within 4 ulp: 1.9999999999999984 times 8e8 is 1.3e-6).
  Index broken_row_column(const Worker& w, const std::vector<double>& x) const;
  // MILP_QUAD_INT_SLACK: where no column's rounding moves anything (the integers are exact, and a folded row is missed):
  // the unfixed integer column that weighs most in a row x misses, -1 if none, and where to split it (half a unit beside
  // its value in x, inside its node bounds).
  Index fold_split(const Worker& w, const std::vector<double>& x) const {
    return fold_ ? fold_->missed_column(x, w.lb, w.ub, kFeasTol) : -1;
  }
  // MILP_QUAD_INT_SLACK: a product with an integer factor fixed in the worker's bounds is linear there. Its McCormick rows
  // hold it but for the LP's tolerance (which, beside a factor of 1e13, lets the product off by 1e4), and a split of the
  // other factor tightens nothing: the folded judgement and the all-integers-fixed leaf settle such nodes instead.
  bool int_factor_fixed(const Worker& w, const Bilinear& b) const {
    return (b.x_int && w.ub[b.x] - w.lb[b.x] < 0.5) || (b.y_int && w.ub[b.y] - w.lb[b.y] < 0.5);
  }
  // MILP_QUAD_INT_SLACK: the node LP lacks the McCormick rows of a product with a factor without both ends, and every such
  // product has an integer factor fixed (at least one). An LP without a point there (unbounded, or no verdict) is not
  // helped by a split of the other products' factors, which have their rows already: the unfixed integers are split and
  // the leaf solved folded (as where every product has an integer factor fixed). nc_fuzz --open-bounds 86421 #380:
  // x1 = 1 beside x2 in [-8.5, inf) in x1 x2, the bounded factors of x4^2 and x0 x3 halved for ever towards a corner (2.7
  // million nodes in 20 s); x5 in [-5, -1], unfixed, settles it (INFEASIBLE).
  bool rowless_products_fixed(const Worker& w) const {
    bool some = false;
    for (const Bilinear& b : p_.bilinear) {
      if (is_finite(w.lb[b.x]) && is_finite(w.ub[b.x]) && is_finite(w.lb[b.y]) && is_finite(w.ub[b.y])) continue;
      if (!int_factor_fixed(w, b)) return false;
      some = true;
    }
    return some;
  }
  static double split_at(const Worker& w, Index j, const std::vector<double>& x) {
    const size_t s = static_cast<size_t>(j);
    const double v = std::round(x[s]);
    return v < w.ub[s] ? v + 0.5 : v - 0.5;
  }
  // MILP_ROUND_MISS (T-0890): the integer column of x inside the integrality tolerance but not exactly integral
  // (strictly inside its node bounds, more than rounding_column's few ulps off) whose rounding breaks a model row
  // most, -1 if none. The integers within the tolerance are rounded together, as the incumbent check rounds them;
  // a row counts when that moves it by more than kFeasTol and leaves it missing its side by more than kFeasTol; the
  // row is charged to its column whose rounding moves it most, and of those the largest move is returned.
  Index round_miss_column(const Worker& w, const double* x) const;
  // Implications: an unfixed z whose implication the point x violates (-1 if none), and the
  // branching on it (children z = 0 / z = 1 with the given bound).
  Index violated_implication(const Worker& w, const double* x) const;
  // An implication with z unfixed and its column not fixed at 0 (-1 if none).
  Index open_implication(const Worker& w) const;
  // A node whose LP is Unbounded: an open implication or a product's factor is branched on; the root, or (with
  // MILP_LP_RAY_VERIFY) a node below a root without an LP bound, ends the search as unbounded. Returns the number of
  // children, -1 when the ray decides nothing here.
  int unbounded_lp(Worker& w, Node& node, Node* children);
  // Node with an unbounded LP and all implications decided: unbounded if feasible (sub-MIP with zero objective).
  int unbounded_leaf(Worker& w, Node& node);
  // MILP_ROOT_UNBD_FEAS (T-0170): the root LP is unbounded and no feasible point is known yet: look for one (sub-MIP
  // with zero objective) so that the status is UNBOUNDED rather than INF_OR_UNBD whatever the helpers' timing.
  void root_unbounded_point(Worker& w);
  // Its sub-MIP: a point of the problem within lb and ub in x, if one is found (why: the log line's).
  bool point_for_ray(const std::vector<double>& lb, const std::vector<double>& ub, std::vector<double>& x, const char* why);
  // MILP_NODE_BAND_RAY (T-0984; node_band_ray_enabled). An open column whose reduced cost lies inside the dual tolerance
  // leaves an optimal LP without a proven bound (MILP_LP_REFUSED_BOUND). On a ray that gains less than the tolerance this
  // holds in every node: an integer column on the ray is split at the LP's point, and the child beyond it contains the
  // ray again, so the search ran to its limit with no bound. On some of these rays the node's LP fails instead, and the
  // node is branched without it (unsolved_branch): the same without end. band_ray_node counts a node branched with children
  // without a bound, for either reason, whatever the switch; true: the search has ended with a ray, no children.
  // band_ray_judge: the switch; the main search of a linear problem asks once whether the problem has a ray of any gain
  // (search/band_ray.hpp). With one: UNBOUNDED at a feasible point (the data is rational, so some multiple of the ray
  // moves every integer column by whole steps), INF_OR_UNBD without a point. With none proven the search goes on, as it
  // may still end by itself, and ends NUMERIC only where the branching itself is endless (endless_split), and after
  // kBandNodes nodes whose LP ended in the band. Many such nodes alone say nothing: a tree over binaries beside the ray
  // ends by itself. Nor do nodes whose LP failed: their children's LPs may well be solved, and the search end OPTIMAL. No
  // bound rests on the ray. Called with nodes open, where the search is serial, or opportunistic: at the root and at
  // deterministic mode's round barrier, else from the node.
  bool band_ray_node(Worker& w, const Node& node, const Node* children);
  void band_ray_judge();
  // The child c of w's node lies beyond a split on the open side of an integer column, the path to it has split the column
  // there kBandNodes times (or a multiple: asked again then), and the node's LP relaxation still has a point kBandAhead
  // times as far on as these splits have come. Without that point the column ends within reach, and so may the search.
  bool endless_split(Worker& w, const Node& c);
  static constexpr long long kBandNodes = 100;
  static constexpr double kBandAhead = 1e4;
  const bool band_ray_on_ = node_band_ray_enabled();
  std::atomic<long long> band_nodes_{0};  // band_ray_node's
  std::atomic<long long> band_open_{0};   // those of them with an optimal LP without a proven bound
  std::atomic<bool> band_deep_{false};    // one of these had an endless_split
  std::atomic<int> band_asked_{0};        // band_ray_judge: 1 asked, 2 answered, no ray
  std::atomic<bool> band_stop_{false};    // it ended the search at kBandNodes
  bool band_claim_ = false;               // it ended the search with a ray (set before root_unbounded_)
  // MILP_LP_RAY_CONE (T-0795; lp/recession.hpp): every claim of an unbounded root LP was refused; true: the LP over the
  // recession cone has a proven ray. False: the search goes on as without the switch, also when the cone's LP finds that
  // there is none (within its tolerances: no verdict on the model, and no bound either).
  bool root_cone_ray(Worker& w);
  int implication_branch(Worker& w, Node& node, Node* children, Index z, double bound);
  // Products (MipProblem::bilinear, spatial branching). spatial_rows: the McCormick rows of the worker's current
  // bounds (secant and tangent for a square) that x violates, for the products x violates; their number.
  // spatial_branch: two children splitting the domain of a column of the product x violates most (any = true: of
  // the widest column in any product, for a node without an LP point); 0 if no such column can be split.
  // by_objective (MILP_SPATIAL_GAP): the product that moves the objective most when recomputed from its factors,
  // |cost(w)| |w - x y|, instead of the most violated one.
  int spatial_rows(const Worker& w, const double* x, std::vector<Cut>& cuts) const;
  // Bounds of the products from their factors' bounds (interval arithmetic) on the worker's bounds; the changed
  // columns go to w.changed. False if a product's interval misses its column's bounds: the node is infeasible.
  bool propagate_products(Worker& w) const;
  // fixed_too (MILP_QUAD_INT_SLACK): the products with an integer factor fixed are split too (the leaf's fallback).
  int spatial_branch(Worker& w, Node& node, Node* children, const double* x, double bound, bool any,
                     double min_viol = kFeasTol, bool by_objective = false, bool fixed_too = false);
  // An incumbent candidate with exact products: the factors fixed at x's values (within the worker's bounds),
  // every product column at its factors' product, the other columns by an LP. True if it became the incumbent.
  bool spatial_complete(Worker& w, const double* x);
  bool debug_root_ = true;  // false inside sub-MIPs (debug dumps only from the top-level search)
  std::vector<double> debug_sol_;  // MILP_DEBUG_SOL: known optimal point, one value per line
  void worker_loop(int tid);
  // repair_deadline: verified_point's (a root heuristic task's own deadline, MILP_ROOT_REPAIR_CAP). node: the worker
  // whose node offers the point, for below_bound_resolve (try_incumbent(Worker&) outside deterministic mode). again:
  // a point offered again after its incumbent was dropped (below_bound_recheck), counted already (solution_limit).
  bool try_incumbent(const std::vector<double>& x, const char* source, double repair_deadline = kInf,
                     const Worker* node = nullptr, bool again = false, bool own = false);
  bool accept_incumbent(std::vector<double>& x, double obj, const char* source, bool again = false);  // under inc_mu_
  // own (MILP_FIXED_LP_POINT, linear models): the point's value is own_objective, not p_.objective, whose rounding can
  // exceed what OPTIMAL claims. The incumbent itself, offered again so, takes the lower value (no new solution).
  bool try_incumbent(Worker& w, const std::vector<double>& x, const char* source, bool own = false);
  double own_objective(const std::vector<double>& x) const;  // c^T x without rounding error, the offset left out
  // Verifies x (rounding integers if that keeps it feasible); returns false if infeasible.
  // Rounds the integers of x_in; if that violates the model, re-solves the continuous part with the
  // rounded integers fixed (solve_fixed_ints) when x_in itself passes the check and its objective is
  // below `repair_below` (else keeps x_in), or when x_in misses the check by at most kPolishTol (LP
  // points within the LP's tolerance) and its objective is below `polish_below` (else rejects it).
  // *in_only (if given): 0 unless x_in passed the check and its rounding did not; then 1 if the repair
  // succeeded, or the rounded point was taken for its objective (MILP_INT_SLACK_MARGIN): x has exact integers;
  // 2 if x is x_in with its integers not rounded (no repair tried or none succeeded), 3 if x_in was refused for that (MILP_INT_SLACK; returns false).
  // repair_deadline (opportunistic mode; MILP_ROOT_REPAIR_CAP): the fixed-integer re-solves end by that time of
  // timer_ (each still at most 5 s and the time left); one due at or past it is not started.
  // check_below (MILP_INT_SLACK_ORIG, T-0253): the caller takes no point whose objective comes out at or above it
  // (try_incumbent: the incumbent and the external cutoff). A point about to be refused that would come out there if
  // taken (finish_point) is rejected without opts_.refused_check (a cold LP on the problem before presolve, about
  // 7 s a call on dano3_5) and without a refusal recorded: the caller's answer is the same whatever the check says.
  // proven (MILP_FIXED_LP_SAFE=2): where *in_only is 1, what the LP that repaired the point proved, as
  // solve_fixed_ints gives it (kInf: its optimum is confirmed, or a quadratic model).
  bool verified_point(const std::vector<double>& x_in, std::vector<double>& x, double* obj,
                      double repair_below = -kInf, double polish_below = kInf, int* in_only = nullptr,
                      double repair_deadline = kInf, double check_below = kInf, double* proven = nullptr) const;
  // The last steps of verified_point for a point it takes: one_opt (MILP_NO_ONEOPT), then continuous columns a
  // rounding error from the bound their cost prefers onto it (MILP_INC_SNAP). Returns x's objective without the
  // offset.
  double finish_point(std::vector<double>& x) const;
  // The LP over the continuous columns with the integer columns fixed at round(x_int) (others within
  // [lb, ub]), cold, unperturbed, at primal tolerance primal_tol; on Optimal, out is its point with
  // exact integers.
  // time_cap >= 0: that many seconds (opportunistic mode), also past the time limit; else min(5 s, time left).
  // row_slack > 0: the rows' finite sides relaxed by that much (MILP_INT_SLACK).
  // The continuous part by the conic method with the integers fixed at x_int's (rounded) values, within lb / ub:
  // 1 with a point that satisfies the rows (out); -1 when the assignment is infeasible, with the cuts of the
  // infeasibility certificate (cert); 0 otherwise (no conic form, not converged).
  int solve_fixed_conic(const double* x_int, const std::vector<double>& lb, const std::vector<double>& ub,
                        std::vector<double>& out, std::vector<Cut>& cert) const;
  // row_duals (linear models): on Optimal, the LP's duals of the model's rows (else cleared).
  // refine: the LP's basic values refined at its optimality verdict (LpOptions::refine; the final polish's re-solve
  // under MILP_FINAL_POLISH_REFINE).
  // proven (MILP_FIXED_LP_SAFE; one btran and one pass over the matrix): on Optimal of a linear model, what the LP
  // proved: kInf where safe_objective confirms its optimum, else the safe bound (a bound for the LP, the objective's
  // offset left out); -kInf for a point that comes from no LP's optimum. kInf on any other model (nothing is judged).
  // refined (MILP_FIXED_LP_POINT; read with proven only): where *proven is the safe bound, the LP's refined_bound;
  // else -kInf. Also -kInf from solve_fixed_reduced: its row sides are rounded, times the duals as much as it refines.
  LpStatus solve_fixed_ints(const std::vector<double>& x_int, const std::vector<double>& lb,
                            const std::vector<double>& ub, double primal_tol, double cutoff,
                            std::vector<double>& out, double time_cap = -1.0, double row_slack = 0.0,
                            std::vector<double>* row_duals = nullptr, bool refine = false,
                            double* proven = nullptr, double* refined = nullptr) const;
  // solve_fixed_ints' LP over the continuous columns alone (MILP_INT_SLACK; see there): lb, ub with the integers fixed.
  LpStatus solve_fixed_reduced(const std::vector<double>& lb, const std::vector<double>& ub, LpOptions o,
                               double row_slack, std::vector<double>& out,
                               std::vector<double>* row_duals = nullptr, double* proven = nullptr) const;
  // solve_fixed_ints over the rows with the integers folded in (MILP_QUAD_INT_SLACK): lb, ub with the integers fixed.
  LpStatus solve_fixed_folded(const std::vector<double>& lb, const std::vector<double>& ub, LpOptions o,
                              double row_slack, std::vector<double>& out) const;
  // The rounds of tangents that solve_fixed_ints and solve_fixed_reduced give the quadratic rows.
  int oa_fix_rounds() const;
  // MILP_OA_PROOF: the continuous part by the conic method with the integers fixed (lb = ub there), their activity in the
  // sides and the rows of the epigraph column left out. Optimal: a point (out) within the tolerance; Infeasible: proven;
  // NumericalError: neither.
  LpStatus solve_fixed_conic_proven(const std::vector<double>& lb, const std::vector<double>& ub, double tol,
                                    double time_limit, std::vector<double>& out) const;
  // What x's violations of the rows and of the continuous columns' bounds are worth to the objective by the duals y of
  // the fixed-integer LP whose optimum is z (solve_fixed_ints), with their rounding (see final_polish). -1 without
  // duals (y not one per row). *beyond (if given): x's largest violation of a row or a column's bound in units of
  // 1e-9 + rel times its magnitude (sum |a_ik x_k|, |x_j|); at most 1: within the rounding of x's activities.
  double violation_worth(const std::vector<double>& x, const std::vector<double>& z, const std::vector<double>& y,
                         double rel = 0.0, double* beyond = nullptr) const;
  // The final incumbent re-solved in its continuous part (see the definition), after res.status is set; inc and lb:
  // the incumbent's objective and the final bound, without the offset. Returns the objective of res.x (inc unless
  // the polished point was taken). *worth_taken (if given): the polished point's gap to lb where OPTIMAL takes it
  // beyond claimed_tol on the worth of the incumbent's violations (the final check allows it), else 0.
  double final_polish(MipResult& res, double inc, double lb, double* worth_taken = nullptr) const;
  // MILP_POLISH_POOL: the best earlier incumbent that is better than the polished point y (objective y_obj, offset
  // included) and as feasible, null if there is none; obj: its objective, kept: it is exact_x_, not a pool point.
  const std::vector<double>* polish_pool_point(const std::vector<double>& y, double y_obj, double& obj, bool& kept) const;
  // An integral node LP point (w.sol) whose rounded point violates the model by more than 1e-9: the
  // node LP warm with the integer columns fixed at their rounded values, at primal tolerance 1e-9;
  // replaces w.sol when that point violates less. The LP's state and bounds are restored.
  void polish_integral_lp(Worker& w, const LpOptions& opt);
  static constexpr double kFeasTol = 1e-6;   // model check of accepted points (absolute, presolved model)
  static constexpr double kPolishTol = 1e-5;  // points up to this violation get the fixed-integer re-solve
  static constexpr double kPolished = 1e-9;   // a result within this violation is exact: the final polish leaves it
  // Integral objective: the incumbent's value rounded to the integer it represents. An incumbent
  // within the feasibility tolerances can be off by more than 1e-6 (cvrp_large_1: 437.99997 for
  // 438); inc - 1 + 1e-6 then pruned nodes whose LP bound was exactly the optimum 437.
  // tol: how far from r inc may lie (1e-4 as before; with MILP_OBJINT_MARGIN at least the rule's margin).
  static double integral_value(double inc, double tol = 1e-4) {
    const double r = std::round(inc);
    return std::abs(inc - r) <= tol ? r : std::ceil(inc);
  }
  // The integral rule's margin at the value v (without the offset): a bound above integral_value(inc) - 1 by more
  // than it holds no point of value integral_value(inc) - 1. 0: no integral rule at this scale (the continuous one).
  // Off (MILP_OBJINT_MARGIN=0): 1e-6, as before. It was lost to rounding from |v| ~ 3e10 (ulp 3.8e-6) on: inc - 1 +
  // 1e-6 rounded to inc - 1, and a node whose bound was exactly that optimum was pruned (gap_small_1 plus a column
  // with cost 1 fixed at 1e12 and the constant -1e12: OPTIMAL 1388, optimum 1387; T-0330, T-0331). On (the default
  // since T-0337): also kObjIntRel |v|, where |v| (c^T x without the constant) is the scale of the LP bounds'
  // rounding, as in prune_threshold's continuous rule; 1e-13 is 450 to 900 ulps of v, what 1e-6 was at |v| = 1e7, so
  // nothing changes below that. Beyond kObjIntMax (|v| > 5e12) the rule would gain little over the continuous one and
  // its margin would be a guess: 0.
  // scaled: the switch's margin (objint_margin_ in the search; the other only for the statistics below).
  static constexpr double kObjIntRel = 1e-13, kObjIntMax = 0.5;
  static double objint_margin(double v, bool scaled) {
    if (!scaled) return 1e-6;
    const double m = std::max(1e-6, kObjIntRel * std::abs(v));
    return m <= kObjIntMax ? m : 0.0;
  }
  double objint_margin(double v) const { return objint_margin(v, objint_margin_); }
  // MILP_SAFE_CONTOBJ (T-0776, on by default since T-0896): the continuous objective's margin (simplex.hpp) is on.
  // Linear models only (T-0896, A-0097): an LP of the outer approximation is not closed within the margin by its
  // leaves. t0788_5521_151 (c^T x -169, its constant +169, so the objective shown is about 0; without FMA): the margin
  // is the absolute gap 1e-6 where the old trust is 1e-6 x 169, the tangent LPs stood 3e-6 to 8e-6 above their safe
  // bound with nothing to repair, so integral nodes were branched down to all integers fixed, where the tangents stop
  // 1.5e-6 below the objective at the point (attained() asks 1e-6) and the leaf is dropped: NUMERIC at every gap.
  // A linear leaf closes as before (count_only in branch()). No cure of the switch was measured on quadratic models.
  // The test is on the problem searched, so the linear MIPs a nonconvex model is solved through (spatial
  // branch-and-bound's lifted and fixed-cover models) keep the margin (A-0099: on T-0863's 511 no verdict moved, 18
  // of 1022 runs at gap 1e-6 took another path, none at 1e-4).
  bool contobj() const {
    return !obj_integral_ && !p_.nonlinear() && !p_.quadratic() && DualSimplex::safe_contobj_enabled();
  }
  // MILP_SAFE_OBJINT (T-0458, on since T-0490): the rule's margin for an LP whose objective or bound closes nodes.
  // MILP_SAFE_CONTOBJ: what OPTIMAL claims (claimed_tol) at this search's own gap, but at least 1e-6, as the integral
  // rule's: a tenth of it is trusted, never less than that absolute gap (T-0896; so none for |z| <= 1). A sub-MIP's gap
  // is 1e-3, so its boxes close as without the switch; it proves nothing for the search that asks it.
  void set_closing_margin(DualSimplex& lp) const {
    if (contobj()) return lp.set_closing_gap(std::max(1e-6, params_.mip_abs_gap), params_.mip_rel_gap, kPruneRel);
    if (!obj_integral_ || !DualSimplex::safe_objint_enabled()) return;
    lp.set_closing_margin(1e-6, objint_margin_ ? kObjIntRel : 0.0, objint_margin_ ? kObjIntMax : kInf);
  }
  // The integral rule's threshold at inc (prune_threshold, gap_closed_at); -kInf when the rule does not apply.
  double objint_threshold(double inc, bool scaled) const {
    if (!obj_integral_) return -kInf;
    const double m = objint_margin(inc, scaled);
    if (!(m > 0.0)) return -kInf;
    return integral_value(inc, std::max(1e-4, m)) - 1.0 + m;
  }
  double objint_threshold(double inc) const { return objint_threshold(inc, objint_margin_); }
  // A finite lower bound lb rounded up to the integer it proves, at the margin of the scale s (the incumbent's value
  // when there is one, as gap_closed_at's): lb itself where the integral rule does not apply.
  double objint_ceil(double lb, double s) const {
    if (!obj_integral_ || !is_finite(lb)) return lb;
    const double m = objint_margin(is_finite(s) ? s : lb);
    return m > 0.0 ? std::ceil(lb - m) : lb;
  }
  // Nodes with a bound at or above this are pruned (inc without the offset, as every bound in the search).
  // Integral objective: objint_threshold, where it applies. Otherwise the margin is 1e-9 relative (1e-9 absolute at
  // least) to the smaller of |inc| (c^T x, the scale of the LP bounds' rounding) and |inc + offset| (the objective
  // the gap is measured on). Relative to |inc| alone, a large constant made it large: columns shifted by 1e8 to 1e9
  // and an offset of 8.6e10 cancelling them, the true objective 14.7, a margin of 86 pruned the root (bound -65.5)
  // against the incumbent 14.68 (optimum 2.598; T-0107's search_prunemargin1, T-0111).
  static constexpr double kPruneRel = 1e-9;
  double prune_threshold(double inc, bool scaled) const {
    if (!is_finite(inc)) return kInf;
    if (const double t = objint_threshold(inc, scaled); t > -kInf) return t;
    const double mag = std::min(std::abs(inc), std::abs(inc + p_.offset));
    return inc - std::max(1e-9, kPruneRel * mag);
  }
  // With an integral objective, also counts the thresholds the other setting of MILP_OBJINT_MARGIN would give
  // otherwise (statistics only, logged at the end of run: which models the switch touches).
  double prune_threshold(double inc) const {
    const double t = prune_threshold(inc, objint_margin_);
    if (obj_integral_ && is_finite(inc)) {
      objint_thr_.fetch_add(1, std::memory_order_relaxed);
      if (prune_threshold(inc, !objint_margin_) != t) {
        objint_diff_.fetch_add(1, std::memory_order_relaxed);
        double a = objint_diff_mag_.load(std::memory_order_relaxed);
        while (std::abs(inc) > a &&
               !objint_diff_mag_.compare_exchange_weak(a, std::abs(inc), std::memory_order_relaxed)) {
        }
      }
    }
    return t;
  }
  bool gap_closed(double lb) const { return gap_closed_at(lb, incumbent_.load()); }
  bool gap_closed_at(double lb, double inc) const {
    if (!is_finite(inc)) return false;
    if (const double t = objint_threshold(inc); t > -kInf && lb > t) return true;
    const double gap = inc - lb;
    return gap <= params_.mip_abs_gap || gap <= params_.mip_rel_gap * std::max(std::abs(inc + p_.offset), 1e-10);
  }
  // What OPTIMAL claims at the objective v (without the offset): no solution better than v by more than this, the
  // gap tolerances (gap_closed_at) or the pruning margin (prune_threshold: nodes within it are not searched).
  double claimed_tol(double v) const {
    const double gap = std::max(params_.mip_abs_gap, params_.mip_rel_gap * std::max(std::abs(v + p_.offset), 1e-10));
    return std::max(gap, v - prune_threshold(v));
  }
  // MILP_OA_EXACT: quad_oa_cuts' `settle` at a point x the search would take, -1 without an exact epigraph row. A
  // quarter of the gap OPTIMAL may claim at its objective (an optimum of 0 with the tangents 3.6e-9 below the point is
  // an open gap), at most rel of the objective. That can be finer than the LP's own tolerance, so the loop also ends
  // (kInf) after a round that left the point where it was (the same tangent again: nodes repeated it 200 times), and,
  // once the point is within rel of |eta|, after five rounds that brought it no nearer (tangent rounds are not
  // monotone). s: the caller's loop so far.
  struct Settling {
    double best = kInf, last = kInf;  // the distance between a round's point and its tangents: the smallest, the last
    int idle = 0;                     // rounds since the smallest shrank by a tenth
  };
  double settle_tol(const std::vector<double>& x, double rel, Settling& s) const {
    const QuadRow* q = p_.quad_rows.empty() ? nullptr : p_.exact_epigraph();
    if (!q) return -1.0;
    const double missing = q->activity(x.data()) - q->hi;
    const bool same = missing == s.last;
    s.last = missing;
    if (same) return kInf;
    if (missing < 0.9 * s.best) {
      s.best = missing;
      s.idle = 0;
    } else if (missing <= rel * std::max(1.0, q->magnitude(x.data())) && ++s.idle >= 5) {
      return kInf;
    }
    const double obj = p_.objective(x);
    return std::min(rel * std::max(1.0, std::abs(obj)), 0.25 * claimed_tol(obj - p_.offset));
  }
  void maybe_log(bool force, double now = -1.0);
  // Symmetry handling (orbital branching): when a node branches on x_j, the
  // generators active at the node (a subgroup of the node's stabilizer) map
  // every solution with x_k >= ceil(v) for some k in the orbit of j onto one
  // with x_j >= ceil(v), so the down child may require x_k <= floor(v) on the
  // whole orbit. The down child keeps the node's group (the orbit constraints
  // are invariant), the up child gets (a subgroup of) the stabilizer of j:
  // the generators fixing j plus random Schreier generators. Other reductions
  // (cutoff, reduced-cost fixing, conflicts, propagation) only remove points
  // that are infeasible or not improving, a set invariant under the group.
  Symmetry sym_;
  std::atomic<long long> sym_fixed_{0}, sym_branches_{0}, sym_stabs_{0};
  void detect_symmetry_root();
  // Orbital fixing (MILP_ORB_FIX; the validity argument is at orbital_fixing). The down child shares its parent's
  // group; the up child on j keeps a subgroup fixing j: with MILP_ORB_FIX=1 a filtered form of the root's group
  // (PermGroup::filter: the root's generators that fix every column branched up), with MILP_ORB_FIX=2 stabilizer()'s
  // 12 + 12, as without the switch. Counters: columns fixed at the root (global), at nodes and in orbital down
  // probes; nodes pruned; down probes whose infeasibility was not used as a fixing (branched on instead); the up
  // children's groups (none left, and with MILP_ORB_FIX=1 and MILP_ORB_FIX_CMP=1 the reach of their orbits against
  // that of stabilizer()'s on the same group: larger, smaller, equal).
  // MILP_ORB_FIX (default 0) and MILP_ORB_FIX_CMP, read per search (the tests switch them between solves).
  const int orb_fix_ = std::max(0, std::min(2, static_cast<int>(knob("MILP_ORB_FIX", 0))));
  const bool orb_fix_cmp_ = knob("MILP_ORB_FIX_CMP", 0) > 0;
  // The root group's orbits (MILP_ORB_FIX), set before the root is processed: root_rc_fixing closes the global
  // bounds under them (an orbit with a binary fixed globally is fixed whole), under gfix_mu_. ofix_closure_: the
  // binaries it fixed so (also in ofix_root_).
  OrbitPartition root_orbs_;
  std::atomic<long long> ofix_root_{0}, ofix_node_{0}, ofix_probe_{0}, ofix_pruned_{0}, ofix_probe_branch_{0};
  std::atomic<long long> ofix_closure_{0};
  std::atomic<long long> ofix_groups_{0}, ofix_empty_{0}, ofix_larger_{0}, ofix_smaller_{0}, ofix_equal_{0};
  std::atomic<uint64_t> ofix_serial_{0};
  // 1: done; 0: the node is infeasible (*bad: a column whose fixing failed, for the debug line, or -1).
  bool orbital_fixing(Worker& w, const PermGroup& g, bool trail_on, long long* fixed, Index* bad);
  const OrbitPartition& node_orbits(Worker& w, const PermGroup& g);
  std::shared_ptr<const PermGroup> make_filtered(PermGroup&& g) {
    g.serial = ++ofix_serial_;
    return std::make_shared<const PermGroup>(std::move(g));
  }
  // Root LP by barrier + crossover (SolverParams::lp_method): leaves an optimal basis in lp.
  bool use_barrier_root() const;
  void barrier_root(DualSimplex& lp);
  // Auto for large pure LPs (and large MIP roots, MILP_CONCURRENT_MIP_NNZ): dual simplex and barrier run at
  // the same time, the first to finish wins (opportunistic mode only: the winner depends on timing).
  bool use_concurrent_root() const;
  void concurrent_root(DualSimplex& lp);
  bool folded_root(DualSimplex& lp);
  // MILP_BARRIER_DSE (default 1; 0: off): the crossover basis gets exact dual steepest-edge weights for the
  // re-solves after it (set_basis: computed at the next solve, one unit btran per row). The weights the
  // crossover's primal cleanup leaves made the root cut rounds slow: uccase9, 23217 cleanup iterations, its
  // first cut round re-solve took 16159 iterations and ran into the cut loop's time limit (no round), 4672
  // with exact weights (3 rounds as from the simplex's own root, bound 10819.58 -> 10880.85).
  static void barrier_basis_weights(DualSimplex& lp) {
    static const bool on = knob("MILP_BARRIER_DSE", 1) > 0;
    if (on) lp.set_basis(lp.get_basis());
  }
  // MILP_BARRIER_EQUIV (default 1; 0: off): a root LP solved by the barrier counts as the dual simplex
  // iterations it stands for (root_lp_equiv_iters_) in the budgets relative to the root LP's effort (cut
  // loop, root dives).
  static bool barrier_equiv() {
    static const bool on = knob("MILP_BARRIER_EQUIV", 1) > 0;
    return on;
  }
  // Adds the LP iterations since the last report to opts_.progress (sub-MIP jobs, see SubMipJob).
  std::atomic<long long> progress_reported_{0};
  std::atomic<long long> prop_work_total_{0}, lp_work_total_{0};  // statistics (opportunistic workers)
  std::atomic<long long> obj_prop_calls_{0}, obj_prop_useful_{0}, obj_prop_skipped_{0};  // statistics
  void report_progress() {
    if (!opts_.progress) return;
    const long long now = lp_iters_.load();
    opts_.progress->fetch_add(now - progress_reported_.exchange(now));
  }
  // Racing: stop on the external flag and import better shared incumbents.
  void poll_race() {
    if ((opts_.stop_flag && opts_.stop_flag->load()) || interrupted()) {
      std::lock_guard<std::mutex> lk(stop_mu_);
      if (stop_reason_ == Status::Unknown) stop_reason_ = Status::Interrupted;
      stop_ = true;
    }
    if (opts_.shared && opts_.shared->value.load() < incumbent_.load() + p_.offset - 1e-9) {
      std::vector<double> x;
      {
        std::lock_guard<std::mutex> lk(opts_.shared->mu);
        x = opts_.shared->x;
      }
      if (!x.empty()) try_incumbent(x, "racing");
    }
  }

  const MipProblem& p_;
  const SolverParams& params_;
  const Logger& log_;
  const Timer& timer_;
  SearchOptions opts_;
  double external_cutoff_ = kInf;  // opts_.cutoff without offset
  SimpleRounding rounding_;
  ZiRounding zi_rounding_;
  Pseudocosts pc_;
  int threads_ = 1;
  bool obj_integral_ = false;
  // objint_margin's scaled margin (T-0331; on, the default since T-0337); MILP_OBJINT_MARGIN=0: 1e-6
  const bool objint_margin_ = knob("MILP_OBJINT_MARGIN", 1) > 0;
  // prune_threshold's statistics: thresholds of an integral objective, those the other setting would move, and the
  // largest |inc| among them.
  mutable std::atomic<long long> objint_thr_{0}, objint_diff_{0};
  mutable std::atomic<double> objint_diff_mag_{0.0};
  bool prox_ok_ = false;  // enough binaries for proximity search (MILP_ALNS)
  const bool alns_ = knob("MILP_ALNS", 0) > 0;  // adaptive LNS selection (alns_select); off: as before
  const bool alns_repick_ = alns_ && knob("MILP_ALNS_REPICK", 0) > 0;  // see run_sub_mips
  std::atomic<long long> arm_calls_[kLns] = {}, arm_found_[kLns] = {}, arm_iters_[kLns] = {};  // MILP_ALNS statistics
  const bool lns_backoff_ = knob("MILP_LNS_BACKOFF", 0) > 0;  // per-neighbourhood back-off (run_sub_mips); off
  std::atomic<long long> bo_skipped_[kLns] = {};  // its statistics: turns skipped per neighbourhood
  DualSimplex root_lp_;
  // MILP_ROOT_ROWS_POOL (opt-in): the workers' LP without the root's cut rows, which went to the cut pool
  // (root_rows_to_pool); root_lp_ keeps them (restarts pass them on).
  DualSimplex tree_lp_;
  bool tree_lp_on_ = false;
  size_t root_rows_moved_ = 0;
  const DualSimplex& worker_lp() const { return tree_lp_on_ ? tree_lp_ : root_lp_; }
  void root_rows_to_pool(Node* children, int nc);

  // Global bounds: root bounds tightened by root reduced-cost fixing. Workers
  // keep private copies and replay gfix_log_ entries they have not seen yet.
  std::vector<double> glb_, gub_;
  std::mutex gfix_mu_;
  // The log with its length published as an atomic: a worker checks at every node whether there is anything it
  // has not seen, and takes gfix_mu_ only then (four workers at 15,000 nodes per second each queued on the lock
  // for a check that almost always found nothing).
  struct GfixLog {
    std::vector<BoundChange> v;
    std::atomic<size_t> n{0};
    void push_back(const BoundChange& g) { v.push_back(g), n.store(v.size(), std::memory_order_release); }
    size_t size() const { return v.size(); }
    const BoundChange& operator[](size_t i) const { return v[i]; }
    size_t published() const { return n.load(std::memory_order_acquire); }
  } gfix_log_;
  std::vector<double> root_d_;
  std::vector<int8_t> root_at_;  // 1 at lower bound, 2 at upper bound in the root LP
  double root_z_ = kInf;
  // Reduced-cost fixing from every root cut-loop LP optimum (HiGHS' "lurking" bounds): an integer
  // column can be fixed at its lower (upper) bound once the cutoff is below lurk_lo_ (lurk_up_).
  // Degenerate roots (drayage) have many alternative optima whose reduced costs fix different columns.
  std::vector<double> lurk_lo_, lurk_up_;
  std::vector<double> root_x_;  // root LP solution (child selection)
  // Memory limit (--mem-limit L, a cap on the search's memory that it tries to keep searching
  // under). Tree memory is accounted exactly where it is allocated: bound-path segments
  // (path_bytes_), stored warm-start bases (basis_bytes_) and the queue (NodePool::bytes: what
  // the open nodes use; alloc_bytes: what the queue holds, incl. free slots and spare capacity).
  // used = tree memory + the resident size when the tree search started (opportunistic mode).
  // States (mem_state_): 0 normal; 1 from 60% of L: new nodes get no warm-start basis, cut-off
  // nodes are purged from the queue when the cutoff improves, the queue compacts below half
  // occupancy; 2 (drain) from 75% of L or 85% allocated or resident: queued nodes lose their bases
  // (shallowest first) down to 65%, pops alternate k deepest : 1 best bound (NodePool; k adapts so
  // that the open-node count falls slowly) and workers always plunge, so the bound keeps moving
  // while the tree shrinks; it ends below 70% (allocated below 80%, resident below 75%). The search stops
  // only at 95% of L (allocated or resident). Deterministic mode decides on the tree memory alone,
  // at round barriers (det_tree_bytes_), so the outcome does not depend on timing; rounds are
  // sized to stay below these thresholds (run_deterministic, project).
  std::atomic<double> rss_checked_{-1.0};
  std::atomic<long long> rss_bytes_{0};
  std::atomic<long long> path_bytes_{0}, basis_bytes_{0};
  long long base_rss_ = 0;
  long long det_tree_bytes_ = 0;
  std::atomic<int> mem_state_{0};
  std::atomic<long long> mem_stripped_{0}, mem_drains_{0}, mem_peak_{0};
  std::atomic<double> mem_relief_t_{-1e9}, mem_strip_t_{-1e9};
  std::mutex mem_mu_;
  // Drain phases (statistics, MipResult): exits, the bound at the last entry, the bound rise over
  // the finished phases. Queued nodes purged at an improved cutoff.
  long long mem_drain_exits_ = 0, mem_purged_ = 0;
  double drain_entry_lb_ = -kInf, drain_rise_ = 0.0;
  std::atomic<double> purge_cutoff_{kInf}, purge_t_{-1e9};
  long long mem_limit_bytes() const {
    return opts_.mem_limit_bytes > 0 ? opts_.mem_limit_bytes : static_cast<long long>(params_.mem_limit_mb) << 20;
  }
  long long tree_bytes() const { return pool_->bytes() + path_bytes_.load() + basis_bytes_.load() + 12 * ncp_held_nnz_.load(); }
  long long tree_bytes(const Worker& w) const { return w.det ? det_tree_bytes_ : tree_bytes(); }
  long long tree_alloc_bytes() const {
    return pool_->alloc_bytes() + path_bytes_.load() + basis_bytes_.load() + 12 * ncp_held_nnz_.load();
  }
  // now >= 0: the caller's reading of timer_ (the tree loop reads the clock once per node for its checks).
  long long checked_rss(double now = -1.0) {
    if (!opts_.check_resident) return 0;
    if (now < 0.0) now = timer_.elapsed();
    const double last = rss_checked_.load();
    if (now - last >= 0.05) {
      rss_checked_ = now;
      rss_bytes_ = resident_bytes();
    }
    return rss_bytes_.load();
  }
  void memory_control(bool det, double now = -1.0);
  // Deterministic mode with the counted heap (memcount_, SearchOptions::heap_base, MILP_DET_MEM_COUNT; T-0063): the
  // stop at 95% of the limit is decided on the counted heap bytes since the solve began (core/heap_count.hpp: what
  // the program holds, not what the machine keeps resident), tested at the round barriers (one thread: at every
  // node), so it lands at the same point on every machine. Sub-MIP jobs beside the rounds count in their own
  // counters, added when they enter (det_jobs_heap_); the FJ helper's are not counted (fj_heap_). Safety net: the
  // resident size above 1.2 times the limit stops too (mem_net_, its own log line: not reproducible; below the 1.25
  // times at which benchmarks/run.py kills a run).
  bool memcount_ = false;
  bool mem_net_ = false;
  long long det_jobs_heap_ = 0;
  std::atomic<long long> fj_heap_{0};
  long long counted_heap() const { return heap::counted() - opts_.heap_base + det_jobs_heap_; }
  bool memory_exceeded(bool det, double now = -1.0) {
    const long long limit = mem_limit_bytes();
    if (memcount_) {
      if (tree_alloc_bytes() > limit / 20 * 19 || counted_heap() > limit / 20 * 19) return true;
      // The safety net (on a fresh reading at the barriers; on one thread the reading of at most 50 ms ago).
      const long long rss = det ? resident_bytes() : checked_rss(now);
      if (rss > limit / 5 * 6) {
        rss_bytes_ = rss;
        mem_net_ = true;
        return true;
      }
      return false;
    }
    if (tree_alloc_bytes() + (det ? 0 : base_rss_) > limit / 20 * 19) return true;
    return checked_rss(now) > limit / 20 * 19;
  }
  // The log line of a memory-limit stop (called once, under the stop).
  void log_memory_stop() {
    const double mb = 1.0 / 1048576.0;
    if (mem_net_) {
      log_.log(1, "Memory limit by resident size (not reproducible): %.0f MB resident above 1.2 x the limit of %.0f MB"
                  " (%.0f MB counted, %.0f MB of tree memory)\n",
               rss_bytes_.load() * mb, mem_limit_bytes() * mb, counted_heap() * mb, tree_bytes() * mb);
    } else if (memcount_) {
      log_.log(1, "Memory limit reached (%.0f MB counted, %.0f MB of tree memory, %.0f MB resident)\n",
               counted_heap() * mb, tree_bytes() * mb, resident_bytes() * mb);
    } else {
      log_.log(1, "Memory limit reached (%.0f MB of tree memory, %.0f MB resident)\n", tree_bytes() * mb,
               rss_bytes_.load() * mb);
    }
  }
  // Memory budget of a sub-MIP started now: a quarter of what is left (16..256 MB).
  int sub_mip_mem_mb(const Worker* w) const {
    const long long left = mem_limit_bytes() - (w ? tree_bytes(*w) : tree_bytes()) - (w && w->det ? 0 : base_rss_);
    return static_cast<int>(std::clamp<long long>((left / 4) >> 20, 16, 256));
  }
  // Warm-start bases: the reference of the sparse form (set before the workers start, never
  // changed afterwards), storing a basis (accounting, pool holds) and its release (BasisOwner).
  std::shared_ptr<const std::vector<VarStatus>> ref_basis_;
  BasisRef store_basis(const Basis& b, Index size, const std::vector<std::pair<int, VarStatus>>* pool_nb,
                       const std::vector<float>* weights = nullptr,
                       const std::vector<std::pair<int, float>>* pool_w = nullptr,
                       const std::vector<std::shared_ptr<const Cut>>* own = nullptr);
  void basis_released(const PackedBasis& b) override;
  // Bound paths (Node): the segment a branching node's children share (its own change, then its
  // reduced-cost fixings if with_rcfix; its path itself when there is neither), and a child's own
  // change (inline, or a segment of its own with the extra changes in extra).
  PathRef branch_segment(Worker& w, const Node& node, bool with_rcfix);
  void set_child_change(Node& c, const PathRef& base, const BoundChange& bc, const std::vector<uint8_t>* extra);
  std::atomic<bool> root_rc_ready_{false};  // set once root_d_/root_at_ are final (FJ thread reads it)
  void root_rc_fixing(double cutoff);
  // Global objective-cutoff propagation (in root_rc_fixing, under gfix_mu_): the propagator of the
  // global bounds and the columns with a nonzero cost (its seeds).
  std::unique_ptr<DomainPropagator> gprop_;
  std::vector<Index> obj_cols_;
  // Objective propagation with clique implications (search/obj_cliques.hpp) on bounds that hold for improving
  // points: in root_rc_fixing and between the root cut rounds. Built at the first call (under gfix_mu_; null
  // when the rows give no conflicts). MILP_OBJ_CLIQUES=0: off.
  std::unique_ptr<ObjectiveCliques> ocl_;
  bool ocl_built_ = false;
  long long ocl_calls_ = 0, ocl_fixed_ = 0;
  double ocl_time_ = 0.0;
  double ocl_cut_cutoff_ = kInf;  // the cutoff of the last call between the root cut rounds
  Index obj_clique_fix(double cutoff, std::vector<double>& lb, std::vector<double>& ub, std::vector<Index>& changed);
  std::vector<Index> ocl_new_;  // columns root_rc_fixing fixed by it since the root's last check (ocl_root_redo)
  int ocl_redos_ = 0;
  bool ocl_root_redo(Worker& w);
  void record_lurking(const DualSimplex& lp);
  void dbg_global(const char* what);  // debug: report global bounds excluding the debug point
  // In-tree restart: once enough integer columns are fixed globally during the tree (root
  // reduced-cost fixing with a better incumbent, conflict propagation), stop the tree and hand the
  // problem with these fixings, the root cut rows and the most recently used pool cuts back for a
  // fresh presolve and root (SCIP's restarts). Checked by worker 0 every 128 nodes, or at the round
  // barriers in deterministic mode (from deterministic data only), and once the root heuristics beside
  // the tree are done (MILP_ROOT_HEUR_ASYNC; under tree_restart_mu_).
  // Estimation-driven restart (v0.6 R2, opt-in MILP_EST_RESTART=1): also when the tree-size estimate says
  // the tree is huge and it fixed at least a few columns (est_restart_vote).
  void check_tree_restart(bool det);
  // One vote of the tree-size estimator (HiGHS's rule, as in the 2026-11-03 design): over the window
  // since the last check that did not find the tree huge, the tree weight W (TreeWeight) went from
  // W_ref to W in N - N_ref nodes, so the secant estimate of the nodes for W = 1 is N^ = N_ref +
  // (N - N_ref)(1 - W) / (W - W_ref). Huge: N^ >= MILP_EST_FACTOR (20) x r x N while the gap shrank
  // by less than 5% / r in the window (r = (1 - share of the integer columns fixed)^2). Returns the
  // consecutive huge votes, 0 after a reset.
  int est_restart_vote(Index fixed, Index free_ints);
  void fill_restart(MipResult& res, bool with_pool);
  Index count_global_fixed();
  std::atomic<bool> tree_restart_{false};
  std::mutex tree_restart_mu_;
  // Set by root reduced-cost fixing; with MILP_ROOT_HEUR_ASYNC the next worker to finish a node checks for
  // an in-tree restart (not only worker 0 every 128 of its nodes: mc11's nodes are slow, ~4 s).
  std::atomic<bool> restart_check_due_{false};
  bool est_restart_ = false;  // the tree restart came from the estimate
  Index tree_fixed0_ = 0;  // integer columns fixed globally (not by the problem) when the tree started
  TreeWeight tw_;          // leaves closed so far (worker loops, det task loop, pool drops)
  // Estimator window (worker 0 / the barrier thread only).
  long long est_n_ref_ = -1, est_last_ = -1;
  double est_w_ref_ = 0.0, est_gap_ref_ = kInf, est_nhat_ = kInf;
  int est_votes_ = 0;

  // Global cut pool: globally valid cuts separated at tree nodes. Workers
  // append the entries they have not applied yet to their LPs.
  std::mutex gcut_mu_;
  std::vector<Cut> gcuts_;
  std::atomic<bool> node_cuts_enabled_{true};
  // Pool mode, adaptive frequencies. Fresh separation happens at every sep_interval-th node of a
  // worker: the interval doubles (up to 64) while fewer than 20% of the separation rounds pay off
  // (prune the node or close >= 5% of its gap to the cutoff) and halves at >= 40%. Pool cut rounds
  // (re-adding pool cuts, fresh separation) below kNodeCutDepth happen at every pool_interval-th node,
  // driven by prune evidence (pool_evidence). Opportunistic mode shares the statistics;
  // deterministic mode keeps them per worker (shared counters would depend on thread timing).
  std::atomic<long long> sep_tries_{0}, sep_wins_{0};
  std::atomic<int> sep_interval_{1};
  std::atomic<long long> ev_tries_{0}, ev_needed_{0}, ev_share_{0};
  std::atomic<int> pool_interval_{1}, ev_bad_{0};
  // MILP_POOL_EV_STRICT=1: the base LPs of pool_evidence within their iteration share (pool_evidence_limit).
  // Read per search (tests switch it). Statistics (verbosity 2): base LP solves, their iterations (the largest
  // single solve), time, solves stopped by the iteration limit or failing otherwise, calls refused by the budget.
  const bool ev_strict_ = knob("MILP_POOL_EV_STRICT", 0) > 0;
  std::atomic<long long> ev_lp_solves_{0}, ev_lp_it_{0}, ev_lp_max_it_{0}, ev_lp_ns_{0}, ev_lp_limited_{0},
      ev_lp_failed_{0}, ev_lp_skips_{0};
  int sep_interval(const Worker& w) const { return w.det ? w.sep_interval : sep_interval_.load(); }
  // Tableau c-MIR cuts in fresh node separation (MILP_NO_TMIR=1: never): at every tmir_interval-th
  // fresh round of a worker. They win a round when it prunes the node or closes >= 20% of its gap to
  // the cutoff (a stricter test than sep_result's 5%: they are dense, and on cflp_large they mostly
  // gave small gains for more expensive node LPs, while on kasai two thirds of the rounds pass); per
  // window of 20 rounds the interval doubles below 20% wins (at most 64) and halves at >= 40%; from
  // kTmirOff on, pool rounds stop re-adding tableau cuts as well. Opportunistic mode only (shared
  // statistics); deterministic mode keeps them at every fresh round.
  std::atomic<long long> tmir_tries_{0}, tmir_wins_{0}, tmir_rounds_{0}, tmir_won_{0};
  std::atomic<int> tmir_interval_{1};
  static constexpr int kTmirOff = 8;  // from this interval on, pool rounds skip tableau cuts too
  bool tmir_turn(Worker& w);
  void tmir_result(bool win);
  // MILP_TMIR_DENSE = f (T-0945; default 0, off; f > 0, e.g. 2.5): at nodes the tableau c-MIR separator skips a
  // tableau row with more than f times the node pool's max_nnz (max(50, n/4 + 20)) structural entries, before it
  // makes cuts of it (SepaContext::tableau_max_struct). Most such rows' cuts are as dense, and the pool (clean_cut)
  // refuses those: fast0507 (21% of the node time at 4 threads, 0 of 42 rounds won) and trento1 (7%) had not one
  // node tableau cut the pool took, all their rows at 1.9-3.6 times the limit; a cut is made by a search over the
  // divisors that evaluates the row's terms for each one, 0.8M units a row on fast0507, so the separator's time went
  // into cuts thrown away. Rows above 2.5 times the limit (2 threads, one run each): 96-100% of the separator's work
  // on fast0507 and trento1; on cflp_medium_1 and cflp_large_1 55% and 89% of it, and not one of their 2223 and
  // 5904 cuts the pool took (at 2 times it would have lost 62 and 48); none on gap_medium_1 and kasai; on neos-662469
  // 99% of it and 6 of its 117 cuts the pool took.
  // It is not free elsewhere: a cut can be far sparser than its row (the terms' cut coefficients are 0), and the pool
  // takes such cuts. At 2.5 (1 thread, one or two seeds) the skip loses 14 of 25 and 13 of 16 of the pool's tableau
  // cuts on dano3_5 (rows at 3.36 times the limit, the cuts at 0.01-0.05), 17 of 191 on neos-4413714-turia (rows at
  // 3.2-3.3) and 1 of 80 on supportcase33 (row at 2.99; the tree went from 47529 to 89497 nodes). No f separates
  // these rows from trento1's at 1.9-3.2 and fast0507's at 3.45-3.6: a default needs a second condition (such as no
  // cut of a dense row taken so far).
  // The skip decides on the row's own count, so deterministic mode keeps its results.
  // Root rounds are not changed (the root cut loop's rows have their own pool and limits).
  // Statistics (verbosity 2, MipResult::tmir_*): the tableau calls' work (the separator's count) against the tree
  // nodes' work (also with the switch off) and the rows skipped. The knob is read per search.
  const double tm_dense_ = knob("MILP_TMIR_DENSE", 0.0);
  std::atomic<long long> tm_calls_{0}, tm_work_{0}, tm_node_work_{0}, tm_dense_rows_{0};
  int pool_interval(const Worker& w) const { return w.det ? w.pool_interval : pool_interval_.load(); }
  void sep_result(Worker& w, bool win);
  void pool_evidence(Worker& w, int depth);
  void pool_evidence_result(Worker& w, bool needed, long long share);
  LpStatus pool_strip(Worker& w, const LpOptions& opt);
  CutData cut_data_;
  void apply_global_cuts(Worker& w);
  int separate_node(Worker& w, bool tmir = false);

  // Dynamic node cut pool (HiGHS-like): root cuts dropped for slack plus cuts separated at nodes.
  // Ids are positions and never reused; a full pool deletes its least recently used quarter. Every
  // node re-adds pool cuts violated by its LP point as local rows (Worker::prow) that are removed
  // again after staying inactive. Deterministic mode publishes cuts and use times at round barriers.
  bool use_pool_ = std::getenv("MILP_NO_CUTPOOL") == nullptr;
  std::mutex ncp_mu_;
  std::vector<std::shared_ptr<const Cut>> ncp_;  // null: deleted
  std::vector<long long> ncp_used_;              // per id: node count when last added to an LP
  std::vector<int> ncp_deleted_;                 // log of deleted ids (workers replay it)
  std::vector<int> ncp_refs_;                    // per id: stored bases holding the cut (pool_hold)
  std::vector<std::shared_ptr<const Cut>> ncp_held_;  // deleted cuts still held by stored bases
  std::atomic<long long> ncp_held_nnz_{0};
  // Statistics (verbosity 2): held copies taken from the storing worker's LP (pool_hold), warm starts that found
  // no cut for a pool row of their basis and started cold (pool_prepare; none since T-0192).
  std::atomic<long long> ncp_reheld_{0}, ncp_held_miss_{0};
  // own: the storing worker's cuts by id (Worker::pool), which hold every row of its LP; null at the root.
  void pool_hold(const PackedBasis& b, int delta, const std::vector<std::shared_ptr<const Cut>>* own = nullptr);
  std::shared_ptr<const Cut> pool_held_cut(int id);
  long long ncp_nnz_ = 0, ncp_max_nnz_ = 0;
  size_t ncp_max_ = 0, ncp_live_ = 0;
  std::atomic<long long> ncp_added_{0}, ncp_rounds_{0}, ncp_removed_{0}, ncp_purged_{0}, ncp_stripped_{0};
  std::atomic<long long> ncp_never_bind_{0}, ncp_flat_rounds_{0};  // statistics (verbosity 2)
  // Basic pool logicals at jumps (MILP_POOLROW_W): weights given with the node's basis, kept from the LP before,
  // left to one solve each (statistics, verbosity 2).
  std::atomic<long long> poolw_stored_{0}, poolw_kept_{0}, poolw_solves_{0};
  // MILP_POOL_DEDUP=1: live pool cuts by coefficient hash; a published cut with the coefficients of a
  // live one and no smaller right-hand side maps to that cut's id instead of a new entry.
  std::unordered_map<uint64_t, int> ncp_by_hash_;
  std::vector<uint64_t> ncp_hash_;  // per id (dedup only)
  long long ncp_dups_ = 0;
  void pool_publish(std::vector<Cut>& cuts, std::vector<int>* ids);
  void pool_purge();  // ncp_mu_ held
  void pool_pull(Worker& w);
  void pool_flush_used(Worker& w);  // ncp_mu_ held
  void pool_add_rows(Worker& w, const std::vector<int>& ids);
  void pool_remove_rows(Worker& w, const std::vector<char>& del);
  void pool_prepare(Worker& w, const Node& node);
  // MILP_POOLROW_W: the weights of the LP's basic pool logicals by pool id, ids ascending (empty if the weights at
  // hand are not the basis's).
  void pool_row_weights(Worker& w, std::vector<std::pair<int, float>>& out);
  int pool_separate(Worker& w);
  void pool_age(Worker& w);

  // Conflict analysis: dual proofs of pruned nodes, shared through an
  // append-only log (bounded; workers that fall behind skip old entries).
  std::mutex conf_mu_;
  std::vector<std::shared_ptr<const Conflict>> conf_log_;
  size_t conf_base_ = 0;  // absolute index of conf_log_[0]
  std::atomic<size_t> conf_end_{0};  // conf_base_ + conf_log_.size(), readable without conf_mu_
  bool conflicts_ = std::getenv("MILP_NO_CONFLICT") == nullptr;
  size_t conf_capacity_ = 0;
  Index conf_max_nnz_ = 0;
  std::atomic<long long> conf_learned_{0}, conf_pruned_{0}, prop_conf_learned_{0}, prop_conf_lits_{0};
  // MILP_CONF_GLOBAL_EMPTY (T-0529, on by default since T-0530; 0 off): a published conflict that the global bounds
  // cannot meet (its propagation on them fails in publish_conflict) ends the search. The conflict holds for every
  // point better than its cutoff, the global bounds for every point better than the current cutoff, and the cutoff
  // only falls: no point better than the current cutoff is left anywhere. Every later node but the root closes at
  // once (process_impl; gdead_closed_ counts them), and the answer is the incumbent, OPTIMAL with the bound at it, or
  // INFEASIBLE without one, unless a limit (or the solution limit) had stopped the search before (gdead_final_
  // false: that status stays).
  // Off: the failure only returns (as before), and the node propagation, seeded by the columns a node changes,
  // need never meet that conflict (near_parallel 1430004 #10011: 630k nodes in 10 s to the time limit, T-0525).
  bool conf_global_empty_ = false;
  std::atomic<bool> gdead_{false};
  bool gdead_final_ = false;  // under stop_mu_: the event came before any limit stopped the search
  double gdead_lost_ = kInf;  // under stop_mu_: lost_bound_ at the event (what dropped subtrees limit then)
  std::atomic<long long> gdead_closed_{0};
  void global_empty(const Conflict& c, double minact);
  // T-0185 (not with MILP_CONFLICT_FREEDROP=0): LP proofs in which the rule kept a tiny term on a column with an
  // infinite bound, and
  // those of them accepted (the rest are lost: clean_cut rejected them, or they no longer prove the node).
  std::atomic<long long> conf_free_kept_{0}, conf_free_kept_ok_{0};
  bool prop_conflicts_ = std::getenv("MILP_NO_PROPCONF") == nullptr;
  // MILP_CONF_GATE (T-0338, off): a worker whose conflict pool stopped paying stops learning, pulling and
  // propagating conflicts for a while (conf_gate_step). Never with conflict scores in the branching (the flat
  // hybrid score, MILP_CONF_WEIGHT): the conflicts learned feed those whether they fire or not. Statistics: closes,
  // re-tests (the gate opened again after a pause), nodes processed with the gate closed.
  bool conf_gate_ = false;
  std::atomic<long long> cg_closes_{0}, cg_opens_{0}, cg_closed_nodes_{0};
  std::atomic<long long> trail_mismatch_{0};
  // Cut-based conflict analysis (genres.hpp), MILP_GENRES: 0 off, 1 with the clauses (default), 2 clauses
  // only when resolution fails. Statistics: calls, learned (by outcome), steps, reductions, MIR, nonzeros.
  int genres_ = static_cast<int>(knob("MILP_GENRES", 1));
  std::atomic<long long> gr_calls_{0}, gr_learned_{0}, gr_uip_{0}, gr_partial_{0}, gr_steps_{0}, gr_reduced_{0},
      gr_mir_{0}, gr_nnz_{0}, gr_ns_{0}, gr_fail_[9] = {};
  std::atomic<long long> sb_probes_{0}, sb_iters_{0};  // strong branching statistics
  std::atomic<long long> sb_pl_stops_{0};               // probabilistic lookahead stops (MILP_PL)
  // MILP_SB_PAIRSTOP=1 (off): probe pairs end at a cut-off first side (probe_pair in branch_score.hpp); the probes
  // skipped. Read per search, so tests can switch it.
  const bool sb_pairstop_ = knob("MILP_SB_PAIRSTOP", 0) > 0;
  std::atomic<long long> sb_pair_skips_{0};
  const bool sb_abs_ = sb_abs_bound_enabled();  // MILP_SB_ABS_BOUND (branch_and_bound.hpp), read per search
  // MILP_SB_STOP (T-0306; 0 off, 1 popso's budget, 2 SCIP's and HiGHS's): no probes beyond the strong-branching
  // iteration budget (select_branch); the branching decisions made without probes for it. Read per search.
  const int sb_stop_ = static_cast<int>(knob("MILP_SB_STOP", 0));
  std::atomic<long long> sb_stop_nodes_{0};
  const double sb_budget_ = knob("MILP_SB_BUDGET", 1.0);  // select_branch; read per search, so tests can switch it
  // MILP_SB_REUSE (off): bit 1 a probe's LP point caps the gains of the candidates integral in it (rule (a)), bit 2
  // sides below 1e-3 of the best need no probe (rule (b)); SbReuse in branch_score.hpp. Read per search. Counts: probe
  // pairs not made by rule (a) / only by rule (b); tree probes made with the switch on, those that left an LP point,
  // those at the iteration limit (no point); sides capped; zero-gain observations.
  const int sb_reuse_ = static_cast<int>(knob("MILP_SB_REUSE", 0));
  std::atomic<long long> sbr_skip_a_{0}, sbr_skip_b_{0}, sbr_probes_{0}, sbr_points_{0}, sbr_limit_{0}, sbr_caps_{0},
      sbr_zero_{0};
  std::atomic<long long> sb_aps_nodes_{0};              // branchings scored with ancestral pseudocosts
  std::atomic<long long> sb_flat_nodes_{0};             // branchings scored without pseudocost gains (flat objective)
  std::atomic<long long> sb_calls_{0};  // branching decisions (select_branch calls)
  // Solution hunting (MILP_HUNT, T-0294). The condition, tracked for the statistics also with the switch off (it
  // reads the global bound where the search reads it anyway and changes nothing): the global bound still stands at
  // its value at the tree start -- rounded up to the objective's integer step, or within the gap tolerance with
  // continuous costs -- after hunt_nodes_ tree nodes, the gap open (no incumbent, or one step or more above). A
  // run cannot know that the bound is the optimum, only that it has not moved: the mode ends for good when the
  // bound moves past that step. With MILP_HUNT=1 the tree meanwhile branches without strong branching, selects by
  // best estimate, dives and runs sub-MIPs more often, and without an incumbent pumps from node LP points.
  // Opportunistic mode: updated every 16 nodes (gap test); deterministic mode: at the round barriers (det_lb_).
  const int hunt_mode_ = static_cast<int>(knob("MILP_HUNT", 0));
  const long long hunt_nodes_ = static_cast<long long>(knob("MILP_HUNT_NODES", 1000));
  std::mutex hunt_mu_;  // the condition's state below
  double hunt_ref_ = -kInf, hunt_tol_ = 0.0;  // the bound at the tree start (integral: rounded up), the tolerance
  long long hunt_nodes0_ = 0;                  // nodes_ at the tree start
  int hunt_state_ = 0;                         // 0 waiting, 1 the condition holds, 2 ended (the bound moved)
  std::atomic<bool> hunt_on_{false};           // MILP_HUNT=1 and the condition holds: the mode acts
  long long hunt_at_[2] = {-1, -1};            // tree nodes at which the bound still stood after 200 / 1000
  double hunt_at_t_[2] = {0.0, 0.0};
  bool hunt_at_inc_[2] = {false, false};       // an incumbent then
  long long hunt_moved_ = -1, hunt_entered_ = -1;  // tree nodes when the bound moved / the condition held
  double hunt_moved_t_ = 0.0, hunt_moved_lb_ = 0.0, hunt_entered_t_ = 0.0;
  std::atomic<long long> hunt_branchings_{0}, hunt_pumps_{0}, hunt_pump_iters_{0}, hunt_pump_found_{0},
      hunt_pump_wins_{0};
  std::atomic<long long> hunt_pump_used_{0};  // opportunistic mode: the pumps' LP iterations (their budget)
  void hunt_start();
  void hunt_update(double lb, double tnow);
  void hunt_pump(Worker& w);
  void hunt_log();
  std::atomic<long long> sb_fixed_{0};  // strong branching domain reductions
  std::atomic<long long> sb_prop_tightened_{0};
  std::atomic<long long> sb_resolves_{0}, sb_resolve_prunes_{0};  // node LPs solved again after them, nodes closed by that
  std::atomic<long long> sb_degen_skips_{0};  // branchings without strong branching (dual degenerate LP)
  void learn_conflict(Worker& w, LpStatus st, bool use_trail = true);
  void learn_prop_conflict(Worker& w, const char* what);
  void add_conflict(Worker& w, Conflict&& c, const char* what);
  void publish_conflict(const std::shared_ptr<const Conflict>& c);
  void pull_conflicts(Worker& w);
  void conf_gate_step(Worker& w);
  bool conf_learn_turn(Worker& w);
  bool propagate_node(Worker& w);
  // Orbitopal fixing (packing orbitopes, see orbitope.hpp) and lexicographic reduction (involutions alone in their
  // component, MILP_LEXRED: see lexred.hpp) alternating with row propagation. *lex_fail: the lexicographic reduction
  // found the node infeasible.
  bool orbitope_pass(Worker& w, bool trail_on, bool* lex_fail);
  std::vector<Orbitope> orbs_;
  // MILP_ORBITOPE_FULL, an orbitope with rows that are not packing rows: per column, the orbitope whose swaps move
  // it (-1: none) and its matrix row there (-1: no matrix entry).
  bool orb_dyn_ = false;
  std::vector<int> orb_of_;
  std::vector<Index> orb_row_;
  std::atomic<long long> orb_lex_fixed_{0}, orb_lex_pruned_{0};  // by the rows in path order (orbitope_propagate_lex)
  void orb_rows(const PathSeg* path, const BoundChange& change, OrbRows& r) const;
  // The debug point for a node with the rows r (MILP_DEBUG_SOL): see orb_rows. moved: it is y, not debug_sol_.
  void orb_point(const OrbRows& r, std::vector<double>& y, bool* moved) const;
  // The debug point of the node the worker processes (orb_point), and of a child c of it.
  const std::vector<double>& dbg_point(const Worker& w) const {
    return w.dbg_moved && !debug_sol_.empty() ? w.dbg : debug_sol_;
  }
  const std::vector<double>& dbg_child_point(Worker& w, const Node& c) const {
    if (!orb_dyn_ || debug_sol_.empty()) return debug_sol_;
    orb_rows(c.path.get(), c.change, w.orb_c);
    bool moved = false;
    orb_point(w.orb_c, w.dbg_c, &moved);
    return moved ? w.dbg_c : debug_sol_;
  }
  std::vector<LexInvolution> lex_;
  std::atomic<long long> lex_fixed_{0}, lex_pruned_{0};
  // Node propagation problem: the model rows plus, opt-in (MILP_CUTPROP=1), the root cut rows
  // (globally valid), built after the root. Neutral on kasai (60 s, 1 thread), so off by default.
  std::unique_ptr<MipProblem> prop_p_;
  const MipProblem& prop_problem() const { return prop_p_ ? *prop_p_ : p_; }
  // One row copy for all propagators of prop_problem() (the workers' and the global one): each held its own
  // before (square47: 100 MB per worker). Rebuilt if the problem changes (MILP_CUTPROP).
  std::mutex prop_rows_mu_;
  std::shared_ptr<const SparseMatrix> prop_rows_;
  const MipProblem* prop_rows_for_ = nullptr;
  std::shared_ptr<const SparseMatrix> prop_rows() {
    std::lock_guard<std::mutex> lk(prop_rows_mu_);
    const MipProblem* pp = &prop_problem();
    if (!prop_rows_ || prop_rows_for_ != pp) prop_rows_ = DomainPropagator::shared_rows(*pp), prop_rows_for_ = pp;
    return prop_rows_;
  }
  std::atomic<long long> orb_fixed_{0}, orb_pruned_{0};
  // Statistics (verbosity 2): node LP iterations at plunge starts / within plunges, pool rows in the
  // node LPs, and how nodes end (see kOutcomeNames).
  std::atomic<long long> prow_sum_{0}, prow_nnz_{0};
  std::atomic<long long> node_it_total_{0}, pool_it_total_{0}, popped_it_{0}, popped_n_{0}, plunged_n_{0};
  // Node cut time (ns, pool mode): fresh separation, pool scans, cut-round re-solves, first node LP solves;
  // node LP rows summed over the pool-mode nodes. MILP_POOL_TRACE=1 logs them per progress line.
  std::atomic<long long> sep_ns_{0}, scan_ns_{0}, cutlp_ns_{0}, nodelp_ns_{0}, lprows_sum_{0};
  std::atomic<long long> phase_ns_[kPhases] = {};
  void flush_phases(Worker& w) {
    w.phase(-1);
    for (int k = 0; k < kPhases; ++k) phase_ns_[k] += w.ph_ns[k], w.ph_ns[k] = 0;
  }
  static constexpr size_t kSepStats = 5;  // separate_node: cover, c-MIR, clique, implied bound, tableau c-MIR
  std::atomic<long long> sep_k_ns_[kSepStats] = {};
  std::atomic<long long> sep_calls_{0};
  // Path c-MIR separator in fresh node separation: runs, runs with a cut of its own among the selected ones,
  // rounds it was paused (MILP_MIR_NODE_YIELD=1).
  std::atomic<long long> mir_runs_{0}, mir_hits_{0}, mir_paused_{0};
  // MILP_NC_ZERO_BACKOFF=1: node cut blocks measured (zero / paid), back-offs started, back-offs ended by a
  // block that paid, blocks skipped.
  std::atomic<long long> ncz_blocks_{0}, ncz_zero_{0}, ncz_paid_{0}, ncz_started_{0}, ncz_reset_{0}, ncz_skipped_{0};
  void nc_backoff_record(Worker& w, CutBlockGain g) {
    ++ncz_blocks_;
    if (g == CutBlockGain::Zero) ++ncz_zero_;
    if (g == CutBlockGain::Paid) ++ncz_paid_;
    const NodeCutBackoff::Event e = w.nc_backoff.record(g);
    if (e == NodeCutBackoff::Event::Started) ++ncz_started_;
    if (e == NodeCutBackoff::Event::Reset) ++ncz_reset_;
  }
  struct TraceSnap {
    long long n = 0, prow = 0, rows = 0, it = 0, cit = 0, add = 0, rem = 0, sep = 0, scan = 0, cutlp = 0, nodelp = 0;
  } trace_last_;
  static constexpr int kOutcomes = 11;
  std::atomic<long long> outcome_[kOutcomes] = {};
  std::atomic<long long> outcome_depth_[kOutcomes] = {};
  static thread_local int last_outcome_;
  std::atomic<long long> dh_br_[64] = {}, dh_cut_[64] = {};  // per depth: nodes branched / closed (verbosity 3)
  void count_outcome(int k, int depth) {
    if (k == 8) ++dh_br_[std::min(depth, 63)];
    else if (k != 7) ++dh_cut_[std::min(depth, 63)];
    last_outcome_ = k;
    outcome_[k].fetch_add(1, std::memory_order_relaxed);
    outcome_depth_[k].fetch_add(depth, std::memory_order_relaxed);
  }
  // MILP_CUT_ROWTOL=64 (T-0258, counting only): at each closing decision of a node LP or a strong-branching child,
  // the charge D = sum |y_c| d_c of the LP's carried cut rows (DualSimplex::carried_charge, from the row duals or the
  // verified ray) against the decision's margin: the lazy form of MILP_CUT_ROWTOL=1 (tight cuts in the LP, the
  // tolerance carried in the bound) keeps a decision whose margin is above D. Reads the LP only: no work units, no
  // state, no path change. The kinds: the LP optimal with its safe bound at or above the cutoff, stopped at the
  // cutoff (the Lagrangian that confirmed the stop minus the solve's cutoff), infeasible by a verified ray (its
  // farkas_bound); node LPs (and the node's re-solve after strong-branching fixings) and strong-branching probes;
  // a node closed by its integral LP point (its safe bound minus the cutoff after the point).
  enum CarryKind : int {
    kCarryNodeBound, kCarryNodeStop, kCarryNodeProof, kCarrySbBound, kCarrySbStop, kCarrySbProof, kCarryIntegral,
    kCarryKinds
  };
  struct CarryCharge {
    Index rows = 0;     // rows with a carry (d_c > 0) in the LP
    double d = 0.0;     // D
    bool known = true;  // false: an infeasible result without its ray (counted as needing the relaxed LP)
    bool opt = false;   // the LP's box contains the debug solution (MILP_DEBUG_SOL)
  };
  bool carry_on_ = false;  // cut_row_carry() in a main search (set in run())
  CarryCharge carry_charge(const DualSimplex& lp, LpStatus st) const;
  // co: the decision's cutoff (a closure of a box with the debug solution is wrong if that solution is below it).
  void count_carry(const CarryCharge& c, int kind, double margin, double co, long long node_id, int depth);
  // With a debug solution in the box: a bound above its objective (children inherit it) is logged with D (the lazy
  // form keeps the box only if D covers the excess), and which rows the solution is on the wrong side of (as the
  // duals weigh them: DualSimplex::wrong_side). Not counted. lp: Optimal.
  void carry_bound_check(const DualSimplex& lp, const CarryCharge& c, double bound, const char* what,
                         long long node_id, int depth);
  // A decision taken on lp's last solve (st Optimal: bnd its safe bound; co the solve's cutoff); kind: the
  // Optimal kind of its group (kCarryNodeBound or kCarrySbBound).
  void carry_decision(const DualSimplex& lp, LpStatus st, int kind, double bnd, double co, long long node_id, int depth) {
    if (!carry_on_) return;
    const double margin = st == LpStatus::Infeasible      ? lp.farkas_margin()
                          : st == LpStatus::CutoffReached ? lp.cutoff_lagrangian() - co
                                                          : bnd - co;
    count_carry(carry_charge(lp, st), kind + (st == LpStatus::Infeasible ? 2 : st == LpStatus::CutoffReached ? 1 : 0),
                margin, co, node_id, depth);
  }
  std::atomic<long long> carry_dec_[kCarryKinds] = {}, carry_with_[kCarryKinds] = {}, carry_need_[kCarryKinds] = {};
  std::atomic<long long> carry_unknown_{0}, carry_opt_{0}, carry_opt_with_{0}, carry_opt_need_{0};
  std::atomic<long long> carry_bad_{0}, carry_bad_need_{0};  // wrong closures of a box with the debug solution
  std::atomic<long long> carry_cuts_{0}, carry_cuts_tol_{0}, carry_restart_rows_{0};
  std::mutex carry_mu_;
  double carry_max_d_ = 0.0, carry_max_margin_ = 0.0, carry_max_tol_ = 0.0;  // under carry_mu_
  void carry_count_cuts(const Cut* c, size_t count) {
    if (!carry_on_) return;
    double mx = 0.0;
    long long k = 0;
    for (size_t q = 0; q < count; ++q) {
      if (c[q].tol > 0.0) ++k, mx = std::max(mx, c[q].tol);
    }
    carry_cuts_ += static_cast<long long>(count);
    carry_cuts_tol_ += k;
    std::lock_guard<std::mutex> lk(carry_mu_);
    carry_max_tol_ = std::max(carry_max_tol_, mx);
  }
  void carry_root_cuts(const CutLoopStats& cs) {
    if (!carry_on_) return;
    carry_cuts_ += cs.cuts_added;
    carry_cuts_tol_ += cs.cuts_carried;
    std::lock_guard<std::mutex> lk(carry_mu_);
    carry_max_tol_ = std::max(carry_max_tol_, cs.max_carry);
  }
  // MILP_CUT_ROWTOL=128 (T-0262, the lazy form; cut.hpp): the LPs charge the carried cut rows' d_c in their safe bound
  // and cutoff stop (DualSimplex::safe_objective, safe_carry). A node whose LP bound would close it without the
  // carry but not with it, or whose LP point is integral with a carry charged, is solved again with its carried rows
  // widened (carry_resolve); the node's next LP starts with them tight again. Counted: those re-solves and their
  // iterations, and how they ended (closed: infeasible, at the cutoff, or by their bound).
  bool carry_lazy_ = false;  // cut_row_lazy() (set in run())
  std::atomic<long long> carry_resolves_{0}, carry_resolve_its_{0}, carry_resolve_closed_{0};
  // The re-solve: the carried rows widened, the LP solved with the cutoff (failures through recover_lp). Returns -1
  // when it ended optimal (the node goes on with that LP), else process_impl's result for the node: 0 when it closed
  // (infeasible, at the cutoff) or the time ran out, else unsolved_branch's.
  int carry_resolve(Worker& w, Node& node, Node* children, LpOptions& opt);
  bool propagate_node_impl(Worker& w, BoundTrail* trail);
  // MILP_IMPL_PROP=1 (2: continuous bounds too; off by default): probing's implications of the 0-1 literals
  // (search/impl_store.hpp), built at the start of the tree from the global bounds, applied in node propagation
  // to the binaries the node fixes and to the worker's global bounds for the binaries fixed globally.
  std::unique_ptr<ImplStore> impl_;
  std::atomic<long long> impl_applied_{0}, impl_nodes_{0}, impl_pruned_{0}, impl_global_{0};  // statistics
  void build_impl_store_now();
  bool impl_apply(Worker& w, BoundTrail* trail);
  bool impl_rounds(Worker& w, BoundTrail* trail);
  void impl_global(Worker& w);

  std::unique_ptr<NodePool> pool_;
  std::atomic<double> incumbent_{kInf};  // without offset
  long long inc_version_ = 0;            // incremented with every new incumbent (under inc_mu_)
  std::atomic<double> cutoff_{kInf};
  std::mutex inc_mu_;
  std::vector<double> inc_x_;
  // The last incumbents (best first; guarded by inc_mu_) for crossover sub-MIPs. In
  // deterministic mode it only changes between rounds (merges run in worker order).
  static constexpr size_t kSolPool = 10;
  std::vector<std::pair<double, std::vector<double>>> sol_pool_;
  // MILP_POLISH_POOL (T-0804; read per search): the last incumbent pushed out of the pool that breaks no row or bound
  // by more than kPolished, so the best of those (guarded by inc_mu_; read by the final polish only).
  const bool polish_pool_ = polish_pool_enabled();
  std::vector<double> exact_x_;
  long long sol_pool_version_ = 0;
  std::atomic<long long> nodes_{0}, lp_iters_{0}, dive_iters_{0}, next_id_{1};
  // Primal heuristic statistics (the "Heuristics" line): tree dives (calls, points found, new
  // incumbents, LP iterations), the root feasibility pump's LP iterations, and the tree's sub-MIPs
  // (calls, new incumbents, LP iterations, of them in the sub-MIPs' dives and pumps).
  std::atomic<long long> tdive_calls_{0}, tdive_found_{0}, tdive_wins_{0}, tdive_limit_{0}, tdive_iters_{0}, fp_iters_{0};
  std::atomic<long long> hsub_calls_{0}, hsub_wins_{0}, hsub_iters_{0}, hsub_dive_iters_{0}, hsub_fp_iters_{0};
  std::atomic<long long> hsub_dive_wins_{0}, hsub_fp_runs_{0}, hsub_fp_wins_{0};
  std::atomic<long long> zi_calls_{0}, zi_found_{0}, zi_wins_{0};  // ZI rounding at nodes (statistics)
  // New incumbents of this search from dives / the feasibility pump, and pumps run (MipResult).
  std::atomic<int> dive_wins_{0}, fp_runs_{0}, fp_wins_{0};
  void count_win(const char* source) {
    if (!source) return;
    if (std::strstr(source, "diving")) ++dive_wins_;
    else if (std::strncmp(source, "feasibility pump", 16) == 0) ++fp_wins_;
  }
  std::atomic<bool> stop_{false};
  Status stop_reason_ = Status::Unknown;
  std::mutex stop_mu_;
  // SearchOptions::solution_limit: incumbents accepted so far (guarded by inc_mu_), and the limit was hit.
  int solutions_ = 0;
  std::atomic<bool> sol_limit_hit_{false};
  // Trivial objective bound: sum over the columns of min(c_j lb_j, c_j ub_j) (without the offset; -inf
  // if a column with a nonzero cost is unbounded in its improving direction; 0 for a zero objective),
  // the search's initial global dual bound. An incumbent that meets it (gap test) solves the problem:
  // trivial_solved ends the search, and its status is Optimal whatever stopped it meanwhile (an LP that
  // returned at the interrupt, a time limit). MILP_TRIVIAL_BOUND=0: off (-inf).
  double trivial_lb_ = -kInf;
  bool zero_obj_ = false;  // every cost is zero (a feasibility problem): node LP bounds never move
  std::atomic<bool> solved_{false};
  // The search's interrupt flag (core/interrupt.hpp, SearchStopScope), opportunistic mode only:
  // trivial_solved sets it to stop the LPs, cut loop and heuristics running for the search at once
  // (ns1116954: local MIP finds an optimal point of its zero objective at 3 s, the 131k-row root LP
  // then ran for 50 s). Deterministic mode accepts incumbents at deterministic points only, so stop_
  // and solved_ are set there; the flag would cut concurrent work (sub-MIP jobs, FJ) at
  // timing-dependent points.
  std::atomic<bool> solved_stop_{false};
  // Under inc_mu_. root: the incumbent meets the root LP bound instead (opportunistic mode, MILP_ROOT_GAP_STOP).
  void trivial_solved(double obj, bool root = false);
  std::atomic<bool> root_unbounded_{false}, numerical_{false};
  std::atomic<bool> refused_root_ray_{false};  // SearchOptions::stop_refused_ray ended the search
  std::atomic<long long> lp_failed_{0}, lp_recovered_{0}, lp_unsolved_{0}, fixed_recovered_{0};
  // MILP_FARKAS_TOL_VERIFY_EXACT=2 (T-0575): leaves given to the band LP, and those it closed.
  std::atomic<long long> band_leaves_{0}, band_closed_{0};
  // MILP_NODE_LP_CAP (node_solve, node_capped): the cap of one node LP's work (-1: off; set at the tree's start) and
  // the nodes put back in the queue once after a stop at it (by id). Their counts: g_cap_* (the process's).
  long long node_cap_ = -1;
  // node_lp_cap_counts() at the start of run(): the summary line shows this search's (sub-MIPs and concurrent
  // searches included), not the process's since its start (T-0591).
  NodeLpCapCounts cap0_;
  std::mutex cap_mu_;
  std::unordered_set<long long> cap_stopped_;
  std::atomic<long long> impl_branches_{0};  // branchings on violated implications
  std::atomic<long long> spatial_branches_{0}, spatial_rows_{0}, spatial_rounds_{0};  // products
  // verified_point's fixed-integer re-solves: tried, succeeded, total LP iterations (statistics)
  mutable std::atomic<long long> polish_tried_{0}, polish_ok_{0}, polish_iters_{0};
  // Quadratic rows: verified_point's fixed-integer repairs remembered, so a repeated candidate costs nothing:
  // portqc_hard_1 in deterministic mode (no node outer approximation) repaired the same points node after node, each
  // with conic solves (~1 s per node; TL at 60 s, 2.2 s with the caches). Successes by integer assignment (the repaired
  // point is feasible for it whatever started the repair); failures by the whole point (the repair's tangents start
  // from its continuous part, and another start may succeed: a failure kept by assignment made an all-integers-fixed
  // node be dropped).
  struct Repair {
    std::vector<double> key, x;  // the assignment (successes) or the whole point (failures); the repaired point
  };
  mutable std::mutex repair_mu_;
  mutable std::unordered_map<uint64_t, Repair> repair_cache_, repair_failed_;
  mutable std::atomic<long long> repair_hits_{0};
  std::atomic<long long> oa_rounds_{0}, oa_cuts_{0};  // outer approximation of quadratic rows at nodes
  mutable std::atomic<long long> oa_unproven_{0};  // MILP_OA_PROOF: conic "primal infeasible" without a proof
  mutable std::atomic<long long> oa_nlp_solves_{0}, oa_nlp_feasible_{0}, oa_nlp_infeasible_{0};  // conic subproblems at integral node points
  std::atomic<long long> lp_polished_{0};  // integral node LP points re-solved warm (polish_integral_lp)
  double lost_bound_ = kInf;  // min bound of subtrees dropped for numerical reasons
  std::atomic<double> root_bound_{-kInf};  // also read by try_incumbent (incumbent callback) on other threads
  double root_cs_before_ = -kInf;  // root LP bound before cuts (ROOTSTAT line)
  // Best bound of the root cut loop's optimal LPs (a global bound): their safe dual bound (note_root_lp_bound).
  double root_lp_lb_ = -kInf;
  bool root_lp_below_logged_ = false;
  long long root_lp0_iters_ = -1;  // LP iterations of the root LP's first solve (before cuts; -1: not recorded)
  // Root LP solved by the barrier: dual simplex iterations that stand for its effort (w.lp.iterations() then
  // counts the crossover cleanup and the cut loop only); 0 otherwise.
  long long root_lp_equiv_iters_ = 0;
  // Concurrent root won by the dual simplex: its iterations, for the cut loop (its warm initial solve takes none).
  long long root_lp_race_iters_ = 0;
  double root_barrier_time_ = 0.0;  // seconds of a root LP solved by the barrier (0: the simplex solved it)
  int root_cs_rounds_ = 0, root_cs_cuts_ = 0;
  SepaCounts root_sepa_;  // the root cut loops' separator counts (MILP_GMI_REAGG's line after ROOTSTAT)
  // Root time split ("Root time" line; wall clock, statistics only): the cut loops' first LP solves, separation,
  // re-solves and whole duration, the root heuristics and root strong branching.
  double rt_sym_ = 0.0, rt_pre_lp_ = 0.0;  // symmetry detection; the root LP solved before the cut loop (barrier, race)
  double rt_lp_ = 0.0, rt_sep_ = 0.0, rt_resolve_ = 0.0, rt_loop_ = 0.0, rt_heur_ = 0.0, rt_sb_ = 0.0;
  double det_lb_ = -kInf;  // deterministic mode: global bound after the last round's merge
  std::atomic<bool> det_running_{false};  // run_deterministic() runs (try_incumbent is then called by its thread only)
  std::mutex log_mu_;
  std::atomic<double> last_log_{0.0};  // written under log_mu_
  double last_mem_log_ = 0.0;
  void log_memory();
};

LpStatus Search::solve_fixed_ints(const std::vector<double>& x_int, const std::vector<double>& lb_in,
                                  const std::vector<double>& ub_in, double primal_tol, double cutoff,
                                  std::vector<double>& out, double time_cap, double row_slack,
                                  std::vector<double>* row_duals, bool refine, double* proven, double* refined) const {
  if (row_duals) row_duals->clear();
  if (proven) *proven = kInf;
  if (refined) *refined = -kInf;
  std::vector<double> lb = lb_in, ub = ub_in;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (p_.is_int[j]) lb[j] = ub[j] = std::round(x_int[j]);
  }
  if (!p_.implications.empty() && !p_.apply_implications(lb, ub)) return LpStatus::Infeasible;
  DualSimplex lp;
  if (row_slack > 0.0) {
    std::vector<double> rlb = p_.row_lb, rub = p_.row_ub;
    for (double& v : rlb) v -= row_slack;  // -inf stays -inf
    for (double& v : rub) v += row_slack;
    lp.load(p_.A, p_.cost, lb, ub, rlb, rub);
  } else {
    lp.load(p_.A, p_.cost, lb, ub, p_.row_lb, p_.row_ub);
  }
  lp.set_safe_strict(!p_.bilinear.empty());
  lp.set_integer_columns(p_.is_int);  // the rounded integers stay exact (MILP_FARKAS_TOL)
  lp.set_objective_offset(p_.offset);
  if (contobj()) set_closing_margin(lp);  // MILP_SAFE_CONTOBJ: the same margin (for an integral objective: none)
  LpOptions o;
  o.tol = params_.tol;
  o.tol.primal_feas = primal_tol;
  o.perturb = false;
  o.refine = refine;
  o.objective_cutoff = cutoff;
  o.iteration_limit = 20000 + 2 * static_cast<long long>(p_.num_rows() + p_.num_cols());
  static const bool kDetDeadline = knob("MILP_DET_DEADLINE", 1) > 0;
  if (!clock_free()) {
    o.time_limit = time_cap >= 0.0 ? time_cap : std::max(0.0, std::min(5.0, params_.time_limit - timer_.elapsed()));
  } else if (kDetDeadline) {
    // Deterministic mode (and its sub-MIPs, SearchOptions::no_clock_caps): the iteration limit bounds the solve, and
    // the run's deadline stops it (only a run that reaches its time limit sees the stop, so no count of a run that
    // ends in time moves). Without it, dano3_5
    // (60 s, 4 threads) ran capped re-solves of ~10 s each past the limit and ended at 86.5 s. The final polish
    // (time_cap, after the search, perhaps past the limit already) keeps at least its cap, as in default mode.
    o.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());
    if (time_cap >= 0.0) o.time_limit = std::max(o.time_limit, time_cap);
  }
  if (fold_) return solve_fixed_folded(lb, ub, o, row_slack, out);
  repair_cap(lp);  // MILP_NODE_LP_CAP: a deterministic tree task's share (t_repair_stop)
  LpStatus st = lp.solve(o);
  polish_iters_ += lp.iterations();
  if (lp.capped()) {
    note_repair_capped();
    return st;  // stopped at the task's share: a failed repair (no reduced LP, no conic solve in its place)
  }
  // MILP_INT_SLACK: an LP that failed numerically, once more over the continuous columns alone, the integers' activity
  // moved into the row sides. A fixed column with a large coefficient alone can make the dual simplex fail (T-0149's
  // class: search fuzz intclose 1410002 #1711, a binary fixed at 0 with 2e9 in its row, "unverified infeasibility
  // proof"). With the switch, a point whose repair fails is refused, so the failure lost exactly feasible points:
  // conflict 1410001 #845 ended at -1 against the optimum -7. Linear models only.
  // (MILP_OA_PROOF: those with quadratic rows below, after the tangent rounds.)
  if (st == LpStatus::NumericalError && int_slack_ > 0 && p_.quad_rows.empty() && p_.bilinear.empty()) {
    ++slack_reduced_;
    // Failing again: no verdict and no point, as before the fallback (verified_point refuses the point, the all-fixed
    // node is dropped).
    const LpStatus rs = solve_fixed_reduced(lb, ub, o, row_slack, out, row_duals, proven);
    if (rs != LpStatus::Optimal && rs != LpStatus::Infeasible && rs != LpStatus::CutoffReached) ++slack_reduced_failed_;
    return rs;
  }
  if (proven && st == LpStatus::Optimal && p_.quad_rows.empty() && p_.bilinear.empty()) {
    bool below = false;
    const double sb = lp.safe_objective(params_.tol.dual_feas, &below);
    if (below) *proven = sb;
    if (below && refined) *refined = lp.refined_bound();
  }
  if (row_duals && st == LpStatus::Optimal && p_.quad_rows.empty() && p_.bilinear.empty() && !lp.row_duals(*row_duals))
    row_duals->clear();
  // Quadratic rows: the outer approximation of the continuous part (gradient cuts at the point as rows, re-solved).
  // MILP_OA_EXACT: four times as many (200, as at an integral node point). At --gap 1e-9 the tangents of one or two flat
  // directions take 60 to 150 rounds; stopped short, the leaf's point stays above its tangents and the leaf is dropped.
  const int fix_rounds = oa_fix_rounds();
  const double oa_end = timer_.elapsed() + o.time_limit;  // the rounds share the first solve's time limit
  Settling settling;
  for (int round = 0; st == LpStatus::Optimal && !p_.quad_rows.empty() && round < fix_rounds; ++round) {
    std::vector<Cut> cuts;
    if (quad_oa_cuts(p_, lp.x(), 1e-8, cuts, settle_tol(lp.col_values(), 1e-8, settling)) == 0) break;
    std::vector<Index> start{0}, index;
    std::vector<double> value, rlb, rub;
    for (const Cut& c : cuts) {
      index.insert(index.end(), c.idx.begin(), c.idx.end());
      value.insert(value.end(), c.val.begin(), c.val.end());
      start.push_back(static_cast<Index>(index.size()));
      rlb.push_back(-kInf);
      rub.push_back(c.rhs);
    }
    lp.add_rows(static_cast<Index>(rlb.size()), start, index, value, rlb, rub);
    if (is_finite(o.time_limit)) {
      o.time_limit = oa_end - timer_.elapsed();
      if (o.time_limit <= 0.0) {
        st = LpStatus::TimeLimit;
        break;
      }
    }
    const long long it0 = lp.iterations();
    st = lp.solve(o);
    polish_iters_ += lp.iterations() - it0;
    if (lp.capped()) {
      note_repair_capped();
      return st;  // as after the first solve
    }
  }
  if (st == LpStatus::Optimal) {
    out = lp.col_values();
    for (Index j = 0; j < p_.num_cols(); ++j) {
      if (p_.is_int[j]) out[j] = lb[j];  // exact integers
    }
  }
  // MILP_OA_PROOF: the LP failed, at first or with tangents, or its point misses a linear row or bound (x - 1e9 z <= 0 is
  // held to its scaled tolerance, so z = 0 lets x reach 3e-5): once more over the continuous columns, where no integer's
  // coefficient is left, with the same rounds of tangents.
  if (oa_proof_ && int_slack_ > 0 && !p_.quad_rows.empty() && p_.bilinear.empty() &&
      (st == LpStatus::NumericalError || st == LpStatus::Optimal)) {
    double viol = kInf, lin = kInf;
    if (st == LpStatus::Optimal) viol = p_.max_violation(out, nullptr, &lin);
    if (lin > 0.1 * kFeasTol) {
      ++slack_reduced_;
      std::vector<double> y;
      const LpStatus rs = solve_fixed_reduced(lb, ub, o, row_slack, y);
      if (rs == LpStatus::Infeasible || rs == LpStatus::CutoffReached) return rs;
      if (rs != LpStatus::Optimal) {
        ++slack_reduced_failed_;
      } else if (st != LpStatus::Optimal || p_.max_violation(y) < viol) {
        out = std::move(y);
        st = rs;
      }
    }
  }
  // The rounds can stop short of the quadratic rows' tolerance (a cone's apex, where the norm form is judged and
  // tangents converge slowly: estein4_A's all-integers-fixed nodes were dropped as failed LPs, the result NUMERIC):
  // then the continuous part by the conic method, exactly (its infeasibility certificate settles the subproblem too).
  if (!p_.quad_rows.empty() && (st != LpStatus::Optimal || p_.max_violation(out) > 0.1 * kFeasTol) &&
      st != LpStatus::Infeasible && st != LpStatus::CutoffReached) {
    // (With products solve_fixed_conic_proven gives up. MILP_CONIC_INFEAS then asks its own proof below, which leaves them
    // out: the rest of q is a relaxation.)
    if (oa_proof_ && (p_.bilinear.empty() || !conic_infeas_enabled())) {
      const double left = clock_free() && kDetDeadline ? std::max(0.1, params_.time_limit - timer_.elapsed())
                          : is_finite(o.time_limit)             ? std::max(0.1, o.time_limit)
                                                                : kInf;
      std::vector<double> y;
      const LpStatus cs = solve_fixed_conic_proven(lb, ub, primal_tol, left, y);
      if (cs == LpStatus::Infeasible) return cs;
      if (cs == LpStatus::Optimal && (st != LpStatus::Optimal || p_.max_violation(y) < p_.max_violation(out))) {
        out = std::move(y);
        st = LpStatus::Optimal;
      }
      return st;
    }
    MipProblem q = p_;
    q.col_lb = lb;
    q.col_ub = ub;
    ConicProblem cp;
    ConicMap cmap;
    if (conic_relaxation(q, cp, nullptr, &cmap)) {
      ConicOptions co;
      co.time_limit = clock_free() && kDetDeadline ? std::max(0.1, params_.time_limit - timer_.elapsed())
                      : is_finite(o.time_limit)             ? std::max(0.1, o.time_limit)
                                                            : kInf;
      const double conic_start = timer_.elapsed();
      const ConicResult cr = solve_conic(cp, co);
      if (cr.status == ConicStatus::Optimal) {
        std::vector<double> y(cr.x.begin(), cr.x.begin() + p_.num_cols());
        for (Index j = 0; j < p_.num_cols(); ++j) {
          if (p_.is_int[j]) y[j] = lb[j];
        }
        // Within the feasibility tolerance and better than the tangents' point (a reduced-accuracy exit can miss 1e-7:
        // portqc_hard_1's all-integers-fixed node 1927, deterministic mode, kept the tangents' 2.5e-4 and was dropped).
        if (p_.max_violation(y) <= kFeasTol && (st != LpStatus::Optimal || p_.max_violation(y) < p_.max_violation(out))) {
          out = std::move(y);
          st = LpStatus::Optimal;
        }
      } else if (cr.status == ConicStatus::PrimalInfeasible &&
                 (conic_infeas_enabled()
                      ? prove_infeasible(q, cp, cmap, cr.z, co.time_limit - (timer_.elapsed() - conic_start), 1e-9)
                                .verdict == InfeasProof::Proven
                      : !cmap.sparse || conic_infeasible_proven(q, cp, cmap, cr, primal_tol))) {
        // (MILP_CONIC_INFEAS: a claim that q's rows do not prove leaves the subproblem as its tangents left it. At 1e-9:
        // pruned, the subtree needs no point, not none within the tolerance; prove_infeasible. Without it a claim on a row
        // factored on its nonzeros, MILP_CONIC_SPARSE, still asks for conic_infeasible_proven.)
        st = LpStatus::Infeasible;
      }
    }
  }
  return st;
}

LpStatus Search::solve_fixed_folded(const std::vector<double>& lb, const std::vector<double>& ub, LpOptions o,
                                    double row_slack, std::vector<double>& out) const {
  ++fold_solves_;
  const double primal_tol = o.tol.primal_feas;
  MipProblem q;
  double rounded = 0.0;
  if (!fold_->fold(lb, ub, row_slack, q, &rounded)) {
    ++fold_infeasible_;
    return LpStatus::Infeasible;
  }
  // A point of q in p_'s columns: exact integers, the products with one from their factors.
  auto point = [&](std::vector<double> y) {
    for (Index j = 0; j < p_.num_cols(); ++j) {
      if (p_.is_int[j]) y[j] = lb[j];
    }
    fold_->unfold(y);
    return y;
  };
  DualSimplex lp;
  lp.load(q.A, q.cost, q.col_lb, q.col_ub, q.row_lb, q.row_ub);
  lp.set_safe_strict(!p_.bilinear.empty());
  lp.set_integer_columns(p_.is_int);
  lp.set_objective_offset(p_.offset);
  repair_cap(lp);
  LpStatus st = lp.solve(o);
  polish_iters_ += lp.iterations();
  if (lp.capped()) {
    note_repair_capped();
    return st;
  }
  // The rest as in solve_fixed_ints: the tangents of q's quadratic rows, then the conic method where they stop short.
  const int fix_rounds = oa_fix_rounds();
  const double oa_end = timer_.elapsed() + o.time_limit;
  Settling settling;
  for (int round = 0; st == LpStatus::Optimal && !q.quad_rows.empty() && round < fix_rounds; ++round) {
    std::vector<Cut> cuts;
    if (quad_oa_cuts(q, lp.x(), 1e-8, cuts, settle_tol(point(lp.col_values()), 1e-8, settling)) == 0) break;
    std::vector<Index> start{0}, index;
    std::vector<double> value, rlb, rub;
    for (const Cut& c : cuts) {
      index.insert(index.end(), c.idx.begin(), c.idx.end());
      value.insert(value.end(), c.val.begin(), c.val.end());
      start.push_back(static_cast<Index>(index.size()));
      rlb.push_back(-kInf);
      rub.push_back(c.rhs);
    }
    lp.add_rows(static_cast<Index>(rlb.size()), start, index, value, rlb, rub);
    if (is_finite(o.time_limit)) {
      o.time_limit = oa_end - timer_.elapsed();
      if (o.time_limit <= 0.0) {
        st = LpStatus::TimeLimit;
        break;
      }
    }
    const long long it0 = lp.iterations();
    st = lp.solve(o);
    polish_iters_ += lp.iterations() - it0;
    if (lp.capped()) {
      note_repair_capped();
      return st;
    }
  }
  if (st == LpStatus::Optimal) out = point(lp.col_values());
  // MILP_CONIC_INFEAS: also where every quadratic row lost its columns to the integers, as the leaf without the fold is asked.
  if ((!q.quad_rows.empty() || (!p_.quad_rows.empty() && conic_infeas_enabled())) &&
      st != LpStatus::Infeasible && st != LpStatus::CutoffReached &&
      (st != LpStatus::Optimal || fold_->violation(out, 0.0, kFeasTol) > 0.1 * kFeasTol)) {
    // Its "primal infeasible" counts only with a proof on q's rows, as with MILP_OA_PROOF (solve_fixed_conic_proven): the
    // bare word closed leaves that hold a point. The rows of the epigraph column, which the conic form holds at 0, left out.
    for (const QuadRow& r : p_.quad_rows) {
      for (Index k = r.epigraph >= 0 ? q.A.begin(r.epigraph) : 0; r.epigraph >= 0 && k < q.A.end(r.epigraph); ++k) {
        const size_t i = static_cast<size_t>(q.A.index[k]);
        q.row_lb[i] = -kInf, q.row_ub[i] = kInf;
      }
    }
    ConicProblem cp;
    ConicMap map;
    if (conic_relaxation(q, cp, nullptr, &map)) {
      static const bool kDetDeadline = knob("MILP_DET_DEADLINE", 1) > 0;
      ConicOptions co;
      co.time_limit = clock_free() && kDetDeadline ? std::max(0.1, params_.time_limit - timer_.elapsed())
                      : is_finite(o.time_limit)             ? std::max(0.1, o.time_limit)
                                                            : kInf;
      const double conic_start = timer_.elapsed();
      const ConicResult cr = solve_conic(cp, co);
      if (cr.status == ConicStatus::Optimal) {
        std::vector<double> y = point({cr.x.begin(), cr.x.begin() + p_.num_cols()});
        // The conic form has the epigraph in its objective and its column fixed at 0: raised to the row's value.
        for (const QuadRow& r : p_.quad_rows) {
          if (r.epigraph >= 0 && !r.cone) y[static_cast<size_t>(r.epigraph)] += r.activity(y.data()) - r.hi;
        }
        const double v = point_violation(y);
        if (v <= kFeasTol && (st != LpStatus::Optimal || v < fold_->violation(out, 0.0, kFeasTol))) {
          out = std::move(y);
          st = LpStatus::Optimal;
        }
      } else if (cr.status == ConicStatus::PrimalInfeasible) {
        if (conic_claim_proven(q, cp, map, cr, primal_tol + rounded, co.time_limit - (timer_.elapsed() - conic_start),
                               1e-9 + rounded))
          return LpStatus::Infeasible;
        ++oa_unproven_;
      }
    }
  }
  return st;
}

int Search::oa_fix_rounds() const {
  static const int kOaFixRounds = static_cast<int>(knob("MILP_OA_FIX_ROUNDS", 50));
  return !p_.quad_rows.empty() && p_.exact_epigraph() ? 4 * kOaFixRounds : kOaFixRounds;
}

LpStatus Search::solve_fixed_conic_proven(const std::vector<double>& lb, const std::vector<double>& ub, double tol,
                                          double time_limit, std::vector<double>& out) const {
  if (!p_.bilinear.empty()) return LpStatus::NumericalError;  // the conic form does not know the products
  const Index n = p_.num_cols(), m = p_.num_rows();
  MipProblem q = p_;
  q.col_lb = lb;
  q.col_ub = ub;
  // The integers' activity into the sides, error-free: 1e9 z beside 1e9 leaves x <= 0 or a row without an entry.
  std::vector<ExactSum> lo, hi;
  lo.reserve(static_cast<size_t>(m)), hi.reserve(static_cast<size_t>(m));
  for (Index i = 0; i < m; ++i) lo.emplace_back(p_.row_lb[i]), hi.emplace_back(p_.row_ub[i]);
  std::vector<char> off(static_cast<size_t>(m), 0);
  std::vector<char> epi(static_cast<size_t>(n), 0);
  for (const QuadRow& r : p_.quad_rows) {
    if (r.epigraph >= 0) epi[static_cast<size_t>(r.epigraph)] = 1;
  }
  SparseMatrix a;
  a.num_minor = m;
  for (Index j = 0; j < n; ++j) {
    const Index b = p_.A.begin(j), e = p_.A.end(j);
    if (!p_.is_int[j]) {
      a.append(p_.A.index.data() + b, p_.A.value.data() + b, e - b);
      // The conic form holds the epigraph column at 0 and the quadratic objective in P, so a tangent row -eta + g'x <= r
      // would read g'x <= r there: no row of the model. Leaving rows out only relaxes.
      if (epi[static_cast<size_t>(j)]) {
        for (Index k = b; k < e; ++k) off[static_cast<size_t>(p_.A.index[k])] = 1;
      }
      continue;
    }
    a.append(nullptr, nullptr, 0);
    if (lb[j] == 0.0) continue;
    for (Index k = b; k < e; ++k) {
      const size_t s = static_cast<size_t>(p_.A.index[k]);
      if (is_finite(p_.row_lb[s])) lo[s].add_product(-p_.A.value[k], lb[j]);
      if (is_finite(p_.row_ub[s])) hi[s].add_product(-p_.A.value[k], lb[j]);
    }
  }
  q.A = std::move(a);
  double rounded = 0.0;  // the most that a side lost when it became a double: the proof below allows it on every row
  for (Index i = 0; i < m; ++i) {
    const size_t s = static_cast<size_t>(i);
    q.row_lb[s] = off[s] || !is_finite(p_.row_lb[s]) ? -kInf : lo[s].value();
    q.row_ub[s] = off[s] || !is_finite(p_.row_ub[s]) ? kInf : hi[s].value();
    if (is_finite(q.row_lb[s])) rounded = std::max(rounded, std::abs(lo[s].value_error()));
    if (is_finite(q.row_ub[s])) rounded = std::max(rounded, std::abs(hi[s].value_error()));
  }
  ConicProblem cp;
  ConicMap map;
  if (!conic_relaxation(q, cp, nullptr, &map)) return LpStatus::NumericalError;
  ConicOptions co;
  co.time_limit = time_limit;
  const double conic_start = timer_.elapsed();
  const ConicResult cr = solve_conic(cp, co);
  if (cr.status == ConicStatus::Optimal) {
    std::vector<double> y(cr.x.begin(), cr.x.begin() + n);
    for (Index j = 0; j < n; ++j) {
      if (p_.is_int[j]) y[j] = lb[j];
    }
    p_.set_epigraph(y);
    if (!(p_.max_violation(y) <= kFeasTol)) return LpStatus::NumericalError;
    out = std::move(y);
    return LpStatus::Optimal;
  }
  if (cr.status == ConicStatus::PrimalInfeasible) {
    // (At 1e-9, as solve_fixed_ints asks it: a pruned node needs no point, not none within the tolerance.)
    if (conic_claim_proven(q, cp, map, cr, tol + rounded, time_limit - (timer_.elapsed() - conic_start), 1e-9 + rounded))
      return LpStatus::Infeasible;
    ++oa_unproven_;
  }
  return LpStatus::NumericalError;
}

LpStatus Search::solve_fixed_reduced(const std::vector<double>& lb, const std::vector<double>& ub, LpOptions o,
                                     double row_slack, std::vector<double>& out,
                                     std::vector<double>* row_duals, double* proven) const {
  if (row_duals) row_duals->clear();
  if (proven) *proven = kInf;
  const Index n = p_.num_cols(), m = p_.num_rows();
  std::vector<double> act(static_cast<size_t>(m), 0.0), cost, clb, cub;
  std::vector<double> sabs(static_cast<size_t>(m), 0.0);  // MILP_INT_SLACK=2: sum |a x| of the integers' terms
  std::vector<Index> cnt(static_cast<size_t>(m), 0);      // ... and their number
  // MILP_ACCEPT_EXACT_FIXED: the integers' activity without its rounding error (ahi + alo, exact_dot.hpp's Dot2) and the
  // row's largest term. act stays the plain sum, by the same expression as without the switch: clang contracts
  // act += a * v into a fused multiply-add on arm64 (gcc has -ffp-contract=off, CMakeLists.txt), so Dot2's high part,
  // whose product is rounded first, is not that sum there. Scaled sparsify 8220003 #4504 (no presolve): with act as
  // Dot2's high part, row 3's sides moved by 2.4e-10 (-47990045.915526628 for ...867), the reduced LP failed where the
  // plain one solved, and the leaf was dropped (NUMERIC).
  const bool xfix = accept_exact_fixed_;
  const size_t mx = xfix ? static_cast<size_t>(m) : 0;
  std::vector<double> ahi(mx, 0.0), alo(mx, 0.0), top(mx, 0.0);
  std::vector<char> has(static_cast<size_t>(m), 0);  // the row has a continuous column
  std::vector<Index> keep;                            // the continuous columns
  double fixed_cost = 0.0;
  SparseMatrix a;
  a.num_minor = m;
  for (Index j = 0; j < n; ++j) {
    const Index b = p_.A.begin(j), e = p_.A.end(j);
    if (p_.is_int[j]) {
      const double v = lb[j];
      fixed_cost += p_.cost[j] * v;
      for (Index k = b; k < e; ++k) {
        const size_t s = static_cast<size_t>(p_.A.index[k]);
        act[s] += p_.A.value[k] * v;
        if (xfix) {
          exact::dot2_add(ahi[s], alo[s], p_.A.value[k], v);
          top[s] = std::max(top[s], std::abs(p_.A.value[k] * v));
        }
        sabs[s] += std::abs(p_.A.value[k] * v);
        ++cnt[s];
      }
      continue;
    }
    keep.push_back(j);
    a.append(p_.A.index.data() + b, p_.A.value.data() + b, e - b);
    for (Index k = b; k < e; ++k) has[static_cast<size_t>(p_.A.index[k])] = 1;
    cost.push_back(p_.cost[j]);
    clb.push_back(lb[j]);
    cub.push_back(ub[j]);
  }
  // MILP_REDUCED_TOL (T-0295): the model's tolerance, not the LP's, decides whether the subproblem is infeasible.
  // The LP scales a row by 2^-round(log2 sqrt(max |a| min |a|)) and holds it to its primal tolerance there, which is
  // ptol / scale in the row's own units: a row whose continuous entries are tiny is held far tighter than the model
  // check's absolute tolerance. Search fuzz conflict 1580003 MILP_LMIP=0 #1650 (T-0149): with every integer fixed at
  // node 24, the knapsack row kept only f's entry e (1.9e-15 to 4.1e-13), its reduced side 0 or 8.59e-9; e f passed
  // the side by 7.6e-12 to 5.6e-10, which the LP, holding the row to about 1e-6 e, proved infeasible exactly (beyond
  // the MILP_FARKAS_TOL budget, which is in the LP's units too). The node holding the optimum closed: -13 against -16.
  // So, per row with a continuous column: cmin, cmax, the continuous part's activity range over the box. A row that
  // range moves by at most the tolerance is judged here, as the rows of integers alone below: infeasible if even its
  // best end misses a side by more than the tolerance (and the activity's rounding allowance under MILP_INT_SLACK=2,
  // with the continuous terms' magnitude over the box's finite bounds), left out of the LP if every point of the box
  // is within the tolerance, else kept with its sides widened by the tolerance (the LP's own tolerance cannot then
  // refuse a point the model check takes). The LP's Infeasible verdict on the rest is checked after its solve.
  const bool rtol = reduced_tol_ > 0;
  std::vector<double> cmin, cmax, cabs, wid;  // wid: what the row's sides were widened by (a dropped row: 0)
  std::vector<Index> ccnt;
  if (rtol) {
    cmin.assign(static_cast<size_t>(m), 0.0), cmax.assign(static_cast<size_t>(m), 0.0);
    cabs.assign(static_cast<size_t>(m), 0.0), ccnt.assign(static_cast<size_t>(m), 0);
    wid.assign(static_cast<size_t>(m), 0.0);
    for (const Index j : keep) {
      for (Index k = p_.A.begin(j); k < p_.A.end(j); ++k) {
        const double aq = p_.A.value[k];
        if (aq == 0.0) continue;  // 0 inf would be a NaN
        const size_t s = static_cast<size_t>(p_.A.index[k]);
        const double t1 = aq * lb[j], t2 = aq * ub[j];
        cmin[s] += std::min(t1, t2), cmax[s] += std::max(t1, t2);  // -inf / +inf only: no NaN
        const double bmag = std::max(std::isfinite(lb[j]) ? std::abs(lb[j]) : 0.0, std::isfinite(ub[j]) ? std::abs(ub[j]) : 0.0);
        cabs[s] += std::abs(aq) * bmag;
        ++ccnt[s];
        if (xfix) top[s] = std::max(top[s], std::abs(aq) * bmag);
      }
    }
  }
  // MILP_ACCEPT_EXACT_FIXED: what max_violation_exact allows row s beyond the tolerance, and a side less the integers'
  // activity without its rounding error.
  auto exact_extra = [&](size_t s) {
    if (accept_rounded_) {  // max_row_miss's (without MILP_REDUCED_TOL only rows of integers alone come here)
      return rtol ? MipProblem::row_allowance(cabs[s], ccnt[s], slack_k_, o.tol.primal_feas) : 0.0;
    }
    const double b = top[s];
    return accept_exact_ == 1 && b > 0.0 && std::isfinite(b) ? 4.0 * (std::nextafter(b, kInf) - b) : 0.0;
  };
  auto exact_side = [&](double c, size_t s) {
    if (!std::isfinite(c)) return c;
    double rh = 0.0, rl = 0.0;
    exact::dot2_finish(c, ahi[s], alo[s], 0.0, 0.0, rh, rl);
    return std::isfinite(rh) ? rh : c - act[s];
  };
  // The model's tolerance on row s: o.tol.primal_feas, or the activity's rounding allowance if that is larger
  // (MILP_INT_SLACK=2, as for the rows of integers alone below).
  auto allowance_tol = [&](size_t s) {
    const double t = o.tol.primal_feas;
    return t + (int_slack_ >= 2 ? MipProblem::row_allowance(sabs[s] + cabs[s], cnt[s] + ccnt[s], slack_k_, t) : 0.0);
  };
  auto model_tol = [&](size_t s) { return xfix ? o.tol.primal_feas + exact_extra(s) : allowance_tol(s); };
  std::vector<double> rlb(static_cast<size_t>(m), -kInf), rub(static_cast<size_t>(m), kInf);
  // MILP_ACCEPT_EXACT_FIXED: the verdicts take the sides without the activity's rounding error (lo, hi), the LP keeps
  // the plain ones (plo, phi), so the switch changes no LP; shift: how far apart they are, which the Farkas budget below
  // adds. Scaled substitution 8550003 #6903 (no presolve): row 1's side 1.7e-11 off made the reduced LP fail where the
  // plain one solved, and the leaf was dropped (NUMERIC).
  std::vector<double> shift(xfix ? static_cast<size_t>(m) : 0, 0.0);
  for (Index i = 0; i < m; ++i) {
    const size_t s = static_cast<size_t>(i);
    const double plo = p_.row_lb[s] - row_slack - act[s], phi = p_.row_ub[s] + row_slack - act[s];  // infinities stay
    const double lo = xfix ? exact_side(p_.row_lb[s], s) - row_slack : plo;
    const double hi = xfix ? exact_side(p_.row_ub[s], s) + row_slack : phi;
    if (xfix) shift[s] = std::max(std::isfinite(plo) ? std::abs(lo - plo) : 0.0, std::isfinite(phi) ? std::abs(hi - phi) : 0.0);
    if (has[s]) {
      rlb[s] = plo, rub[s] = phi;
      const double ttol = o.tol.primal_feas;
      if (rtol && std::isfinite(cmin[s]) && std::isfinite(cmax[s]) && cmax[s] - cmin[s] <= ttol) {
        const double itol = model_tol(s);
        const bool infeasible = cmax[s] < lo - itol || cmin[s] > hi + itol;
        const char* what = "infeasible";
        if (infeasible) {
          ++reduced_tol_infeasible_;
          if (const double at = allowance_tol(s); xfix && !(cmax[s] < plo - at || cmin[s] > phi + at)) ++g_accept_exact_verdicts;
        } else if (cmin[s] >= plo - ttol && cmax[s] <= phi + ttol) {
          ++reduced_tol_dropped_;
          rlb[s] = -kInf, rub[s] = kInf;
          what = "dropped";
        } else {
          ++reduced_tol_widened_;
          rlb[s] = plo - ttol, rub[s] = phi + ttol;  // infinities stay
          wid[s] = ttol;
          what = "widened";
        }
        if (debug_int_slack_) {
          std::lock_guard<std::mutex> lk(refused_mu_);
          std::fprintf(stderr, "REDUCED-TOL row %lld %s: continuous part [%.6g, %.6g] sides [%.17g, %.17g] tol %.3g\n",
                       static_cast<long long>(i), what, cmin[s], cmax[s], lo, hi, itol);
        }
        if (infeasible) return LpStatus::Infeasible;
      }
      continue;
    }
    // The integers alone break the row: infeasible. MILP_INT_SLACK=2 (T-0164): not by less than the rounding error
    // of the row's activity where that exceeds the LP's tolerance, which the row cannot tell from feasible (no verdict
    // from this row; a point, if any, still has to pass the model check). The scaled near_integral fuzz (seed 1430001
    // #2443): leaves were pruned as infeasible over 1.4e-6 on sum |a x| = 2.3e11, one ulp there 2.5e-5; the optimum
    // was lost.
    const double atol = o.tol.primal_feas + (int_slack_ >= 2 ? MipProblem::row_allowance(sabs[s], cnt[s], slack_k_,
                                                                                          o.tol.primal_feas)
                                                              : 0.0);
    const double tol = xfix ? model_tol(s) : atol;
    if (lo > tol || hi < -tol) {
      if (xfix && !(plo > atol || phi < -atol)) ++g_accept_exact_verdicts;
      if (debug_int_slack_) {
        // The violation computed error-free (Dot2, as debug_refusal).
        double ds = 0.0, dc = 0.0;
        auto add = [&](double pr, double ep) {
          const double t = ds + pr, z = t - ds;
          dc += ep + ((ds - (t - z)) + (pr - z));
          ds = t;
        };
        for (Index j = 0; j < n; ++j) {
          for (Index k = p_.A.begin(j); k < p_.A.end(j); ++k) {
            if (p_.A.index[k] != i) continue;
            const double pr = p_.A.value[k] * lb[j];
            add(pr, std::fma(p_.A.value[k], lb[j], -pr));
          }
        }
        const bool low = lo > tol;
        add(-(low ? p_.row_lb[s] - row_slack : p_.row_ub[s] + row_slack), 0.0);
        const double vx = (low ? -1.0 : 1.0) * (ds + dc);
        std::lock_guard<std::mutex> lk(refused_mu_);
        std::fprintf(stderr, "INTSLACK-REDUCED row %lld tol %.3g viol %.6g sabs %.6g nnz %lld vexact %.6g\n",
                     static_cast<long long>(i), o.tol.primal_feas, std::max(lo, -hi), sabs[s],
                     static_cast<long long>(cnt[s]), vx);
      }
      return LpStatus::Infeasible;
    }
  }
  out.assign(lb.begin(), lb.end());  // the integers exact
  if (keep.empty()) return o.objective_cutoff < fixed_cost ? LpStatus::CutoffReached : LpStatus::Optimal;
  DualSimplex lp;
  lp.load(a, cost, clb, cub, rlb, rub);
  lp.set_objective_offset(p_.offset + fixed_cost);
  if (contobj()) set_closing_margin(lp);  // MILP_SAFE_CONTOBJ: as solve_fixed_ints' LP
  o.objective_cutoff -= fixed_cost;  // the LP's objective leaves the integers' part out (kInf stays)
  repair_cap(lp);  // MILP_NODE_LP_CAP: as solve_fixed_ints' LP
  LpStatus st = lp.solve(o);
  polish_iters_ += lp.iterations();
  if (lp.capped()) {
    note_repair_capped();
    return st;  // a failed repair
  }
  // MILP_OA_PROOF: the quadratic rows' tangents as in solve_fixed_ints, the integers' part of each in its side (summed
  // error-free and rounded up, so the row stays valid). tan: their entries over the kept columns.
  std::vector<std::vector<std::pair<size_t, double>>> tan;
  if (!p_.quad_rows.empty()) {
    std::vector<size_t> at(static_cast<size_t>(n), 0);
    for (size_t k = 0; k < keep.size(); ++k) at[static_cast<size_t>(keep[k])] = k;
    const double oa_end = timer_.elapsed() + o.time_limit;  // the rounds share the first solve's time limit
    const int rounds = oa_fix_rounds();
    Settling settling;
    for (int round = 0; st == LpStatus::Optimal && round < rounds; ++round) {
      const std::vector<double> xk = lp.col_values();
      for (size_t k = 0; k < keep.size(); ++k) out[static_cast<size_t>(keep[k])] = xk[k];
      std::vector<Cut> cuts;
      if (quad_oa_cuts(p_, out.data(), 1e-8, cuts, settle_tol(out, 1e-8, settling)) == 0) break;
      std::vector<Index> start{0}, index;
      std::vector<double> value, tlb, tub;
      for (const Cut& c : cuts) {
        ExactSum side(c.rhs);
        std::vector<std::pair<size_t, double>> row;
        for (size_t t = 0; t < c.idx.size(); ++t) {
          const Index j = c.idx[t];
          if (p_.is_int[j]) side.add_product(-c.val[t], lb[j]);
          else if (c.val[t] != 0.0) row.emplace_back(at[static_cast<size_t>(j)], c.val[t]);
        }
        for (const auto& [k, v] : row) index.push_back(static_cast<Index>(k)), value.push_back(v);
        start.push_back(static_cast<Index>(index.size()));
        tlb.push_back(-kInf);
        tub.push_back(std::nextafter(side.value(), kInf));
        tan.push_back(std::move(row));
      }
      lp.add_rows(static_cast<Index>(tlb.size()), start, index, value, tlb, tub);
      if (is_finite(o.time_limit)) {
        o.time_limit = oa_end - timer_.elapsed();
        if (o.time_limit <= 0.0) return LpStatus::TimeLimit;
      }
      const long long it0 = lp.iterations();
      st = lp.solve(o);
      polish_iters_ += lp.iterations() - it0;
      if (lp.capped()) {
        note_repair_capped();
        return st;  // as after the first solve
      }
    }
  }
  // MILP_REDUCED_POINT (T-0366): where MILP_REDUCED_TOL gives no verdict on the LP's Infeasible (below), a point the
  // model takes, if the rows of a single continuous column hide one. Not where the LP failed (NumericalError): on the
  // scaled tight_row 1077003 #789 (infeasible at 1e-6, T-0150) that re-solved 159966 reduced LPs, every point 1.4e-6
  // to 1.7e-6 off, for 13% more work. Such a row is a bound on its column: lo <= a x_j
  // <= hi gives x_j in [lo / a, hi / a] (a < 0: [hi / a, lo / a]), intersected with x_j's box, and the row leaves the
  // LP, so the LP's row scaling cannot hold it tighter than the model does. sparsify 3370003 #11559: r1 kept only
  // -0.0041 c1 = rhs' with every integer fixed; the exact c1 is 1.06e-5 above c1's upper bound, 4.3e-8 in r1's units,
  // and the LP, holding the row about 250x tighter after scaling it, proved the LP infeasible. An intersection that is
  // empty (the rows' interval misses the box, or two rows each other) fixes x_j at the point nearest to both, inside
  // the box, if every such row then misses its side by no more than the model's tolerance; else no point. Nothing
  // else is widened (no objective is bought with the tolerance), there is no cutoff (an emptied column is not a
  // relaxation, so no verdict either), and the point is returned only if the model check takes it: the rows within
  // kFeasTol both as MipProblem::max_violation rounds them and error-free (exact_row_violation). No row duals (a row
  // that left the LP has none): the callers that read them (the final polish) then keep their incumbent.
  auto singleton_point = [&]() -> bool {
    if (!(reduced_point_ > 0) || !p_.quad_rows.empty()) return false;  // its LP has no tangents
    ++reduced_point_tried_;
    const size_t nk = keep.size();
    std::vector<Index> nz(static_cast<size_t>(m), 0), col(static_cast<size_t>(m), -1);
    std::vector<double> coef(static_cast<size_t>(m), 0.0);
    for (size_t k = 0; k < nk; ++k) {
      for (Index q = a.begin(static_cast<Index>(k)); q < a.end(static_cast<Index>(k)); ++q) {
        if (a.value[q] == 0.0) continue;
        const size_t s = static_cast<size_t>(a.index[q]);
        ++nz[s], col[s] = static_cast<Index>(k), coef[s] = a.value[q];
      }
    }
    std::vector<double> blo = clb, bhi = cub, rlb2 = rlb, rub2 = rub;
    std::vector<char> single(static_cast<size_t>(m), 0);
    bool any = false;
    for (size_t s = 0; s < static_cast<size_t>(m); ++s) {
      if (nz[s] != 1 || (!std::isfinite(rlb[s]) && !std::isfinite(rub[s]))) continue;
      const size_t k = static_cast<size_t>(col[s]);
      const double av = coef[s];
      const double lo = av > 0.0 ? rlb[s] / av : rub[s] / av, hi = av > 0.0 ? rub[s] / av : rlb[s] / av;  // inf stays
      blo[k] = std::max(blo[k], lo), bhi[k] = std::min(bhi[k], hi);
      rlb2[s] = -kInf, rub2[s] = kInf;
      single[s] = 1, any = true;
    }
    if (!any) return false;
    std::vector<char> emptied(nk, 0);
    for (size_t k = 0; k < nk; ++k) {
      if (blo[k] <= bhi[k]) continue;
      // Both ends finite here (a row's interval is never empty, a box neither): the point between them, in the box.
      const double v = std::min(cub[k], std::max(clb[k], 0.5 * (blo[k] + bhi[k])));
      if (!std::isfinite(v)) return false;
      blo[k] = bhi[k] = v;
      emptied[k] = 1;
    }
    for (size_t s = 0; s < static_cast<size_t>(m); ++s) {
      if (!single[s] || !emptied[static_cast<size_t>(col[s])]) continue;
      const double r = coef[s] * blo[static_cast<size_t>(col[s])];
      if (std::max(rlb[s] - r, r - rub[s]) > model_tol(s)) return false;  // beyond the tolerance: no point
    }
    DualSimplex lp2;
    lp2.load(a, cost, blo, bhi, rlb2, rub2);
    lp2.set_objective_offset(p_.offset + fixed_cost);
    if (contobj()) set_closing_margin(lp2);
    LpOptions o2 = o;
    o2.objective_cutoff = kInf;
    repair_cap(lp2);  // MILP_NODE_LP_CAP: as solve_fixed_ints' LP
    const LpStatus st2 = lp2.solve(o2);
    polish_iters_ += lp2.iterations();
    if (lp2.capped()) note_repair_capped();
    if (st2 != LpStatus::Optimal) return false;
    const std::vector<double> xr = lp2.col_values();
    for (size_t k = 0; k < nk; ++k) out[static_cast<size_t>(keep[k])] = xr[k];
    const double v1 = p_.max_violation(out), v2 = exact_row_violation(p_, out);
    if (debug_int_slack_) {
      std::lock_guard<std::mutex> lk(refused_mu_);
      std::fprintf(stderr, "REDUCED-POINT: singleton rows as bounds, LP optimal, violation %.3g (rows exactly %.3g): %s\n",
                   v1, v2, v1 <= kFeasTol && v2 <= kFeasTol ? "taken" : "refused");
    }
    if (v1 <= kFeasTol && v2 <= kFeasTol) {
      ++reduced_point_found_;
      return true;
    }
    for (size_t k = 0; k < nk; ++k) out[static_cast<size_t>(keep[k])] = lb[static_cast<size_t>(keep[k])];
    return false;
  };
  // MILP_REDUCED_TOL: the LP's ray proves the LP infeasible in the LP's units. The verdict is taken only if the ray
  // also proves it with every row widened by the model's tolerance (less what the row was widened by above) and
  // every column by o.tol.primal_feas: its Farkas bound (the LP's, with its rounding terms) above
  // sum_i |y_i| t_i + sum_j |(A^T y)_j| t, y in the rows' own units (DualSimplex::farkas_tol_verdict's budget, with
  // t_i absolute instead of the LP's ptol / scale). Else no verdict, as an LP that failed: no point and no
  // infeasibility (unsolved_branch then drops its node with the bound lost: NUMERIC, not a wrong answer). Without a
  // ray (MILP_FARKAS_CHECK=0 only) the same.
  if (rtol && st == LpStatus::Infeasible) {
    std::vector<double> y;
    double margin = -kInf, budget = kInf;
    double abudget = kInf;  // MILP_ACCEPT_EXACT_FIXED: the budget by the rounding allowance (for the count)
    if (lp.farkas_proof(y) && y.size() == static_cast<size_t>(m) + tan.size()) {
      double big = 0.0;
      for (const double v : y) big = std::max(big, std::abs(v));
      if (big > 0.0) {
        margin = lp.farkas_bound(y, 1e-9 * big);  // the sign of y is not normalized: the side that proves
        if (!(margin > 0.0)) {
          for (double& v : y) v = -v;
          margin = lp.farkas_bound(y, 1e-9 * big);
        }
        // MILP_FARKAS_RECHECK, MILP_LP_SAFE_EXACT=1: the error-free margin of the ray, where the LP's plain check
        // refused it (farkas_bound is error-free at 1 only too).
        if (lp.ray_rechecked()) margin = std::max(margin, lp.farkas_margin());
        const double t = o.tol.primal_feas;
        budget = 0.0;
        abudget = 0.0;
        for (Index i = 0; i < m; ++i) {
          const size_t s = static_cast<size_t>(i);
          if (y[s] == 0.0 || !has[s]) continue;  // a row without a continuous column is free in the LP
          // MILP_ACCEPT_EXACT_FIXED: the ray's margin is the LP's, on the plain sides; on the exact ones it is
          // smaller by at most sum |y_i| shift_i.
          budget += std::abs(y[s]) * (std::max(0.0, model_tol(s) - wid[s]) + (xfix ? shift[s] : 0.0));
          if (xfix) abudget += std::abs(y[s]) * std::max(0.0, allowance_tol(s) - wid[s]);
        }
        std::vector<double> rt(tan.empty() ? 0 : keep.size(), 0.0);  // the tangents' part of y'A
        for (size_t i = 0; i < tan.size(); ++i) {
          const double v = y[static_cast<size_t>(m) + i];
          if (v == 0.0) continue;
          budget += std::abs(v) * t;
          if (xfix) abudget += std::abs(v) * t;
          for (const auto& [k, c] : tan[i]) rt[k] += v * c;
        }
        for (Index k = 0; k < a.num_major; ++k) {
          double r = rt.empty() ? 0.0 : rt[static_cast<size_t>(k)];
          for (Index q = a.begin(k); q < a.end(k); ++q) r += a.value[q] * y[static_cast<size_t>(a.index[q])];
          budget += std::abs(r) * t;
          if (xfix) abudget += std::abs(r) * t;
        }
        if (!xfix) abudget = budget;
      }
    }
    if (xfix && margin > budget && !(margin > abudget)) ++g_accept_exact_verdicts;
    if (!(margin > budget)) {
      ++reduced_tol_unproven_;
      if (debug_int_slack_) {
        std::lock_guard<std::mutex> lk(refused_mu_);
        std::fprintf(stderr, "REDUCED-TOL ray: Farkas bound %.6g within the model's tolerance (budget %.6g): no verdict\n",
                     margin, budget);
      }
      if (singleton_point()) {
        if (proven) *proven = -kInf;
        return LpStatus::Optimal;
      }
      return LpStatus::NumericalError;
    }
  }
  if (st != LpStatus::Optimal) return st;
  if (proven && p_.quad_rows.empty()) {
    // The LP's rows are the model's or wider (the integers' activity moved to their sides): its bound holds here.
    bool below = false;
    const double sb = lp.safe_objective(params_.tol.dual_feas, &below);
    if (below) *proven = sb + fixed_cost;
    if (below && fixed_lp_point_ && std::isfinite(sb)) {
      // The point's error-free objective is held against this bound: the integers' costs without the sum's rounding.
      ExactSum s(sb);
      for (Index j = 0; j < n; ++j) {
        if (p_.is_int[j]) s.add_product(p_.cost[j], lb[j]);
      }
      *proven = std::min(*proven, s.value());
    }
  }
  const std::vector<double> xr = lp.col_values();
  for (size_t k = 0; k < keep.size(); ++k) out[static_cast<size_t>(keep[k])] = xr[k];
  // The same m rows (a row without a continuous column is free: 0).
  if (row_duals && p_.quad_rows.empty() && !lp.row_duals(*row_duals)) row_duals->clear();
  return st;
}

double Search::violation_worth(const std::vector<double>& x, const std::vector<double>& z, const std::vector<double>& y,
                               double rel, double* beyond) const {
  // For any y, with d = c - A^T y and the same integers in x and z: c^T z - c^T x = sum_i y_i (A(z - x))_i +
  // sum_j d_j (z_j - x_j). For the LP's optimal y and d (z on the side its dual is active on, x beyond it by its
  // violation v at most), each term is at most |y_i| v_i (|d_j| w_j for a continuous column's bound): the loss of the
  // polished point z against the incumbent x is what x's violations are worth. Plus their rounding: a violation and
  // z's offset from the side are each known to one rounding of the activity, eps sum_k |a_ik x_k| (scaled fuzz,
  // tight_row 1430003 #8452: a row's activity 4.4e8, x 5.96e-8 beyond it in double, 8.45e-8 exactly, z 2.9e-8 inside,
  // |y| 1.4e4: the loss 1.58e-3 against 8.3e-4 without them), and the objectives' own rounding. An integer column's
  // term (z rounds x's integers) is not counted: where it carries the loss, the worth is short and the incumbent kept.
  const Index n = p_.num_cols(), m = p_.num_rows();
  if (beyond) *beyond = 0.0;
  if (static_cast<Index>(y.size()) != m) return -1.0;
  constexpr double eps = std::numeric_limits<double>::epsilon();
  const size_t ms = static_cast<size_t>(m);
  std::vector<double> act(ms, 0.0), mag(ms, 0.0), magx(ms, 0.0);
  double worth = 0.0, far = 0.0;
  for (Index j = 0; j < n; ++j) {
    const double xm = std::max(std::abs(x[j]), std::abs(z[j]));
    double d = p_.cost[j];
    for (Index k = p_.A.begin(j); k < p_.A.end(j); ++k) {
      const size_t i = static_cast<size_t>(p_.A.index[k]);
      act[i] += p_.A.value[k] * x[j];
      mag[i] += std::abs(p_.A.value[k]) * xm;
      magx[i] += std::abs(p_.A.value[k] * x[j]);
      d -= p_.A.value[k] * y[i];
    }
    worth += 2.0 * eps * std::abs(p_.cost[j]) * xm;
    const double w = std::max({0.0, p_.col_lb[j] - x[j], x[j] - p_.col_ub[j]});
    far = std::max(far, w / (1e-9 + rel * std::abs(x[j])));
    if (!p_.is_int[j]) worth += std::abs(d) * (w + 2.0 * eps * xm);
  }
  for (Index i = 0; i < m; ++i) {
    const size_t s = static_cast<size_t>(i);
    const double v = std::max({0.0, p_.row_lb[s] - act[s], act[s] - p_.row_ub[s]});
    far = std::max(far, v / (1e-9 + rel * magx[s]));
    worth += std::abs(y[s]) * (v + 2.0 * eps * mag[s]);
  }
  if (beyond) *beyond = far;
  return std::isfinite(worth) ? worth : -1.0;
}

int Search::solve_fixed_conic(const double* x_int, const std::vector<double>& lb_in, const std::vector<double>& ub_in,
                              std::vector<double>& out, std::vector<Cut>& cert) const {
  MipProblem q = p_;
  q.col_lb = lb_in;
  q.col_ub = ub_in;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (p_.is_int[j]) q.col_lb[j] = q.col_ub[j] = std::round(x_int[j]);
  }
  if (!p_.implications.empty() && !p_.apply_implications(q.col_lb, q.col_ub)) return 0;
  if (!flatten_fixed_cones(q)) return 0;  // a flat cone with a nonzero member: infeasible, left to the tangents
  ConicProblem cp;
  ConicMap map;
  if (!conic_relaxation(q, cp, nullptr, &map)) return 0;
  ConicOptions co;
  // (Deterministic mode and its sub-MIPs: no cap of its own, the method's iteration limit bounds it.)
  const double left = std::max(0.1, params_.time_limit - timer_.elapsed());
  co.time_limit = clock_free() ? left : std::min(5.0, left);
  const ConicResult cr = solve_conic(cp, co);
  static const bool oa_debug = std::getenv("MILP_OA_DEBUG") != nullptr;
  if (cr.status == ConicStatus::Optimal) {
    out.assign(cr.x.begin(), cr.x.begin() + p_.num_cols());
    for (Index j = 0; j < p_.num_cols(); ++j) {
      if (p_.is_int[j]) out[j] = q.col_lb[j];
    }
    if (oa_debug) {
      log_.log(0, "  conic subproblem: optimal%s, %d iterations, violation %.3g, %.2fs\n", cr.reduced_accuracy ? " (reduced)" : "",
               cr.iterations, p_.max_violation(out), cr.time);
    }
    return p_.max_violation(out) <= kFeasTol ? 1 : 0;
  }
  if (oa_debug) log_.log(0, "  conic subproblem: %s, %d iterations, %.2fs\n", to_string(cr.status), cr.iterations, cr.time);
  if (cr.status != ConicStatus::PrimalInfeasible || cp.n != p_.num_cols()) return 0;
  // The cuts below take F'F for S. Of a row factored on its nonzeros (MILP_CONIC_SPARSE) that error is paid for, over the
  // search's own bounds: q's are the integers' values.
  ConicMap wide;
  if (map.sparse) {
    ConicProblem whole;
    if (!conic_relaxation(p_, whole, nullptr, &wide) || wide.cone_quad != map.cone_quad) return 0;
  }
  // The certificate's cone parts as cuts: the slack s_k = h_k - G_k x of cone k lies in the cone for every point
  // of the rows, and so does z_k (the cone is self-dual), hence z_k' (h_k - G_k x) >= 0. With the linear rows and
  // the bounds these inequalities are the proof that the integer assignment is infeasible. Valid for any z_k in
  // the cone, whatever the method's accuracy: z_k's head is raised to its tail's norm where it falls short.
  const Index m = cp.G.num_minor;
  if (static_cast<Index>(cr.z.size()) != m) return 0;
  std::vector<Index> cone_of(static_cast<size_t>(m), -1);
  std::vector<double> z = cr.z;
  std::vector<double> rhs(cp.cones.size(), 0.0), norm(cp.cones.size(), 0.0);
  double zmax = 0.0;
  for (size_t k = 0, row = static_cast<size_t>(cp.l); k < cp.cones.size(); row += static_cast<size_t>(cp.cones[k]), ++k) {
    double tail = 0.0;
    for (Index i = 1; i < cp.cones[k]; ++i) tail += z[row + i] * z[row + i];
    tail = std::sqrt(tail);
    if (!(z[row] >= tail)) z[row] = tail;
    norm[k] = z[row];
    zmax = std::max(zmax, norm[k]);
    for (Index i = 0; i < cp.cones[k]; ++i) {
      cone_of[row + i] = static_cast<Index>(k);
      rhs[k] += z[row + i] * cp.h[row + i];
    }
    if (wide.sparse && cp.cones[k] > 1) {
      if (wide.cone_gap[k] > 0.0) rhs[k] += wide.cone_gap[k] * 0.5 * (z[row] + z[row + 1]);
      rhs[k] += 1e-15 * (std::abs(cp.h[row]) + std::abs(cp.h[row + 1])) * z[row];
    }
  }
  if (!(zmax > 0.0) || !std::isfinite(zmax)) return 0;
  std::vector<std::vector<std::pair<Index, double>>> coef(cp.cones.size());
  for (Index j = 0; j < cp.n; ++j) {
    for (Index t = cp.G.begin(j); t < cp.G.end(j); ++t) {
      const Index k = cone_of[cp.G.index[t]];
      if (k < 0 || !(norm[k] > 1e-9 * zmax)) continue;
      const double v = z[cp.G.index[t]] * cp.G.value[t];
      if (v == 0.0) continue;
      if (!coef[k].empty() && coef[k].back().first == j) coef[k].back().second += v;
      else coef[k].emplace_back(j, v);
    }
  }
  for (size_t k = 0; k < coef.size(); ++k) {
    double big = 0.0;
    for (const auto& [j, v] : coef[k]) big = std::max(big, std::abs(v));
    if (!(big > 0.0) || !std::isfinite(big) || !std::isfinite(rhs[k])) continue;
    Cut c;
    c.origin = "quad";
    for (const auto& [j, v] : coef[k]) c.idx.push_back(j), c.val.push_back(v / big);
    c.rhs = rhs[k] / big;
    cert.push_back(std::move(c));
  }
  return cert.empty() ? 0 : -1;
}

double Search::final_polish(MipResult& res, double inc, double lb, double* worth_taken) const {
  // The incumbent may use the feasibility tolerance (rows up to 1e-6 beyond their sides: LP points and sub-MIP
  // solutions are accepted within it), and its objective may profit from it: map16715-04 (2 threads, seed 1)
  // ended at -111.00075 with 257 rows exactly 1e-6 beyond their sides (optimum -111; the fixed-integer LP gives
  // -111), fastxgemm-n2r6s0t2 at 229.9997 (optimum 230). The search's own result (not in sub-MIPs): its continuous
  // part re-solved with the integers fixed at a 1e-9 primal tolerance, taken if it violates less; its objective
  // may be a little worse, the honest one. Once, under a short time cap that may pass the time limit (at most
  // max(0.5 s, 1% of it), 2 s; deterministic mode: the LP's iteration limit, and the cap or the time left if
  // longer, MILP_DET_DEADLINE). MILP_FINAL_POLISH=0: off.
  // An OPTIMAL result keeps its claim: the polished point is taken only if its objective is within the claimed
  // tolerance of the final bound lb (claimed_tol); otherwise the incumbent stays, feasible within the tolerance it
  // was accepted at and within the claim. T-0107's scaled W4 model: 1.2e-7 beyond a row with a side of 8.1e8, the
  // integers fixed, the 1e-9 re-solve lost 6% (-26.3165 -> -24.7777, the optimum -26.3165 by the unscaled model)
  // and the result was OPTIMAL -24.7777 with a bound of -26.3165. Other statuses claim no gap, and a search that
  // hands over to a restart (res.restart) gives no answer: any polish, as before.
  // The polished point is taken with OPTIMAL also when its loss against the incumbent is at most twice what the
  // incumbent's violations are worth by the fixed-integer LP's duals (violation_worth; *worth_taken: the gap to lb,
  // which the final check allows): the loss is what the tolerance bought, not a gap, and the exact point is the
  // answer (T-0153, scaled fuzz: 33 answers inside the tolerance band where the exact point is the optimum, losses
  // 1e-7 to 0.04 at worth/loss 0.5 to 1.4 without the rounding, at least 1 with it). The worth of T-0122's cases was 0
  // to 3e-9 against losses of 1 to 35 (a re-solve whose optimum its duals do not prove, the incumbent the optimum:
  // search_polish1 exactly -26.3165205739): kept. MILP_FINAL_POLISH_CLAIM=1: the claim's tolerance only (kept);
  // 0: any polish also for OPTIMAL (the final check then reports NUMERIC).
  // Only if the incumbent's violations are within the rounding of its activities: each row and bound to 1e-9 + 1e-13
  // of its magnitude (sum |a_ik x_k|, |x_j|; the scaled fuzz's exactness, presolve's rounding safety; the 33 were
  // cured at most 0.74 of it beyond, on rows of activity 1e6 to 1e9). The worth bounds the loss for the incumbent's
  // integers only, and where the search took points beyond rounding, the exact optimum may lie between the bound and
  // the polished point with other integers (search fuzz, margin 1430001 #372: the incumbent 9.7e-8 beyond a row of
  // magnitude 16, 97 times that, the polished point 3.865326 at a loss equal to the worth, the optimum 3.864754 with
  // other integers: 1.5e-4 relative against the gap of 1e-4; the incumbent 3.864483). MILP_FINAL_POLISH_EXACT: that
  // relative part (default 1e-13; 0: no such condition).
  // MILP_FINAL_POLISH_REFINE=1 (T-0174, off by default): the answer's re-solve (not a restart's) refines its basic
  // values at the LP's optimality verdict (MILP_LP_REFINE's step for this LP only). The re-solve's values come from
  // the dual simplex's updates, which carry the rounding of the starting point's activities, and the LP's residual
  // test is relative to the row's terms, so the polished point can stop inside a row by up to half an ulp of its
  // activity: scaled fuzz, tight_row 1077002 #8221 with presolve, r0 az1 + av1 <= 389998108.3260671 with az1 at its
  // lower bound, one dual step from av1 at its upper bound 0.00525 left av1 2.58e-8 short of rhs - lb (one rounding of
  // the sum at 3.9e8, half an ulp 2.98e-8; av1's cost -1352): -3.47461447 against -3.47464932, the exact optimum of
  // its integers in double (the dual-feasible basis's point). Output only: the search is as without it. Read at every
  // polish (once per search; tests set it).
  // MILP_FINAL_POLISH_WORK=<share> (T-0637, off by default): under a work limit (deterministic mode only: work_stop is
  // set nowhere else) the re-solve's LPs stop at the work limit or at this share of it past the polish's start,
  // whichever comes later (0.01: the default mode's 1% of the time limit). The root's work stop has ended here and no
  // task's share is set, so without it only the iteration limit and the clock bound them: buildingenergy (2 threads,
  // --work-limit 2e11) ended its root on the limit and its polish 7.7e10 past it, at 1.386 times the limit, for a
  // violation of 1.8e-8. A stopped re-solve is not Optimal: the incumbent stays, as after any failed one. Not
  // bounded: the conic method where quadratic rows need it. Read at every polish (tests set it).
  // Returns the objective of res.x without the offset (inc unless polished).
  static const bool on = knob("MILP_FINAL_POLISH", 1) > 0;
  static const double claim = knob("MILP_FINAL_POLISH_CLAIM", 2);
  static const double exact_rel = knob("MILP_FINAL_POLISH_EXACT", 1e-13);
  const bool refine = knob("MILP_FINAL_POLISH_REFINE", 0) > 0;
  if (worth_taken) *worth_taken = 0.0;
  if (!on || !opts_.sub_mip_heuristics || res.x.empty()) return inc;
  bool cont = false;
  for (Index j = 0; j < p_.num_cols() && !cont; ++j) cont = !p_.is_int[j];
  const double v0 = p_.max_violation(res.x);
  if (!cont || v0 <= kPolished) return inc;
  const double cap = std::min(2.0, std::max(0.5, 0.01 * (is_finite(params_.time_limit) ? params_.time_limit : 200.0)));
  // The decision on a re-solved point z (the LP's duals zd): take 0, the incumbent stays; 1, z is the answer (within
  // the claim, or no claim to keep); 2, z is the answer with OPTIMAL on the worth of the incumbent's violations.
  // claim_test: the claim's test ran (worth -1 without duals or under MILP_FINAL_POLISH_CLAIM=1).
  struct Verdict {
    int take = 0;
    bool claim_test = false;
    double v1 = 0.0, obj_off = 0.0, obj = 0.0, worth = -1.0, beyond = 0.0;
  };
  auto decide = [&](const std::vector<double>& z, const std::vector<double>& zd) {
    Verdict d;
    d.v1 = p_.max_violation(z);
    if (!(d.v1 < v0) || d.v1 > kFeasTol || ((fold_ || accept_rounded_) && point_violation(z) > kFeasTol)) return d;
    if (opts_.answer_exact && !holds_exactly(p_, z)) return d;  // the incumbent does
    d.obj_off = p_.objective(z);
    d.obj = d.obj_off - p_.offset;  // as the incumbent's (accept_incumbent)
    if (claim > 0.0 && res.status == Status::Optimal && !res.restart && !(d.obj - lb <= claimed_tol(d.obj))) {
      d.claim_test = true;
      d.worth = claim >= 2.0 ? violation_worth(res.x, z, zd, exact_rel, &d.beyond) : -1.0;
      const bool rounding = exact_rel <= 0.0 || d.beyond <= 1.0;
      d.take = d.worth >= 0.0 && rounding && d.obj - inc <= 2.0 * d.worth ? 2 : 0;
    } else {
      d.take = 1;
    }
    return d;
  };
  const bool refine_this = refine && !res.restart;
  const double work_share = knob("MILP_FINAL_POLISH_WORK", 0.0);
  long long polish_stop = -1;  // none
  if (work_share > 0.0 && params_.deterministic && opts_.work_stop >= 0) {
    const double share = std::min(work_share, 1.0) * std::min(std::max(0.0, params_.work_limit), 4e18);
    polish_stop = std::max(opts_.work_stop, work::now() + static_cast<long long>(share));
  }
  const RepairStop polish_work_stop(polish_stop, false);
  const long long capped0 = t_repair_capped;
  std::vector<double> y, yd;
  const LpStatus st = solve_fixed_ints(res.x, p_.col_lb, p_.col_ub, 1e-9, kInf, y, cap, 0.0, &yd, refine_this);
  // MILP_DEBUG_POLISH_REFINE (development, T-0174): with the switch, the re-solve also without the refinement, and a
  // line POLISHREFINE on stderr where the two differ (status or point): each one's objective, violation and decision,
  // and the answer each gives (the polished point if taken, else the incumbent).
  static const bool debug_refine = std::getenv("MILP_DEBUG_POLISH_REFINE") != nullptr;
  if (debug_refine && refine_this) {
    std::vector<double> y0, yd0;
    const LpStatus st0 = solve_fixed_ints(res.x, p_.col_lb, p_.col_ub, 1e-9, kInf, y0, cap, 0.0, &yd0, false);
    if (st0 != st || (st == LpStatus::Optimal && y0 != y)) {
      const Verdict d0 = st0 == LpStatus::Optimal ? decide(y0, yd0) : Verdict{};
      const Verdict d1 = st == LpStatus::Optimal ? decide(y, yd) : Verdict{};
      const double s = p_.display_sense;
      std::fprintf(stderr, "POLISHREFINE plain %s %.17g v %.3g take %d, refined %s %.17g v %.3g take %d; answer %.17g -> "
                   "%.17g (incumbent %.17g v %.3g)\n", to_string(st0), s * d0.obj_off, d0.v1, d0.take, to_string(st),
                   s * d1.obj_off, d1.v1, d1.take, s * (d0.take ? d0.obj_off : res.objective),
                   s * (d1.take ? d1.obj_off : res.objective), s * res.objective, v0);
    }
  }
  if (st != LpStatus::Optimal) {
    if (polish_stop >= 0 && t_repair_capped != capped0) {
      ++g_cap_polish;
      log_.log(2, "  final polish: stopped at its work allowance (MILP_FINAL_POLISH_WORK), the solution is kept"
               " (violation %.3g)\n", v0);
    }
    return inc;
  }
  p_.set_epigraph(y);  // MILP_OA_EXACT: the LP's eta is the tangents' value, below the point's objective
  const Verdict d = decide(y, yd);
  if (d.claim_test && d.worth >= 0.0) {
    log_.log(2, "  final polish: a loss of %.6g against the incumbent, its violations worth %.6g by the duals, at most"
             " %.3g times their rounding\n", d.obj - inc, d.worth, d.beyond);
  }
  if (d.take == 0) {
    if (d.claim_test) {
      log_.log(1, "Final polish: violation %.3g -> %.3g, objective %.12g -> %.12g, beyond the tolerance of OPTIMAL from"
               " the bound %.12g; the solution is kept\n", v0, d.v1, p_.display_sense * res.objective,
               p_.display_sense * d.obj_off, p_.display_sense * (lb + p_.offset));
      // Refused because the incumbent's violations are beyond their rounding: the exact optimum may lie between the
      // bound and the polished point with other integers. MipResult::polish_refused for the caller (T-0358: on a
      // presolved search, MILP_POLISH_RESOLVE re-solves without presolve from the polished point, kept only with the
      // switch; read per refusal, tests set it). Output only.
      if (d.worth >= 0.0 && exact_rel > 0.0 && d.beyond > 1.0) {
        res.polish_refused = d.beyond;
        if (knob("MILP_POLISH_RESOLVE", 0) > 0) res.polish_x = std::move(y);
      }
    }
    return inc;
  }
  if (d.take == 2) {
    log_.log(1, "Final polish: violation %.3g -> %.3g, objective %.12g -> %.12g, a loss of %.3g within the worth %.3g"
             " of the violations by the duals; OPTIMAL with the polished point\n", v0, d.v1,
             p_.display_sense * res.objective, p_.display_sense * d.obj_off, d.obj - inc, d.worth);
    if (worth_taken) *worth_taken = d.obj - lb;
  } else {
    log_.log(2, "  final polish: violation %.3g -> %.3g, objective %.12g -> %.12g\n", v0, d.v1,
             p_.display_sense * res.objective, p_.display_sense * d.obj_off);
  }
  // MILP_POLISH_POOL=1 (T-0804, on since T-0938): not a point worse than one the search already had. The incumbent may
  // have replaced an exact point of other integers for a gain smaller than its violations bought; polished it is worse
  // than that point (presolve fuzz tight_row 7360001 #4657, gap 0: the optimum 3.92886093274 held, an LP point 1e-7
  // better and 9e-7 beyond a row in its place, polished to 3.93000900416 and OPTIMAL; T-0789). Whenever the polished
  // point is taken, an earlier incumbent that is better and as feasible is taken instead: also within the claim (a
  // better answer with the same claim), at a limit, and as a restart's start (which MILP_RESTART_KEEP_INC can return).
  // Not the incumbent that stays (take 0), which is better than every earlier one.
  if (polish_pool_) {
    double obj_off = 0.0;
    bool kept = false;
    if (const std::vector<double>* z = polish_pool_point(y, d.obj_off, obj_off, kept)) {
      ++(res.restart ? g_polish_pool_restarts : g_polish_pool_answers);
      if (kept) ++g_polish_pool_kept;
      log_.log(1, "Final polish: an earlier incumbent is as feasible as the polished point and better: objective %.12g"
               " -> %.12g (MILP_POLISH_POOL)\n", p_.display_sense * d.obj_off, p_.display_sense * obj_off);
      res.x = *z;
      res.objective = obj_off;
      const double obj = obj_off - p_.offset;
      if (worth_taken && d.take == 2) *worth_taken = std::max(0.0, obj - lb);
      return obj;
    }
  }
  res.x = std::move(y);
  res.objective = d.obj_off;
  return d.obj;
}

const std::vector<double>* Search::polish_pool_point(const std::vector<double>& y, double y_obj, double& obj,
                                                     bool& kept) const {
  // Better: by more than the pruning margin (prune_threshold's continuous rule): the search itself looks for no point
  // that gains less, and the last digits of an answer do not change for it.
  // As feasible, in the double sums and without their rounding: no more violation than the polished point's; for a
  // point of other integers also any within kPolished, what the polish leaves alone as exact (an exact vertex has the
  // rounding of its sums where the polished point may have 0). Not at the polished point's own integers: it is the
  // LP's optimum there, and a point below it within kPolished gains by its violation alone, so the polish was undone
  // (search fuzz 8041001, 57 answers of 46360 moved by up to 2e-9 relative, e.g. fullorb #3792: -28.750000000101 for
  // -28.75). No allowance for the rows' magnitude: with one (4 ulps of a row's largest term) the same happened 8.9e-8
  // beyond a row (tight_row, seed 8040001: -115.929058 for -115.885835). The double sums alone pass a point up to 3e-8
  // beyond a row whose terms are near 1e9, the exact sums alone one that the later checks, in double, see beyond it.
  const double worth = std::max(1e-9, 1e-9 * std::min(std::abs(y_obj), std::abs(y_obj - p_.offset)));
  const double v = p_.max_violation(y), e = p_.max_violation_exact(y, 0.0);
  auto better = [&](const std::vector<double>& x) {
    obj = p_.objective(x);
    if (!(obj < y_obj - worth)) return false;
    bool same = true;
    for (Index j = 0; j < p_.num_cols() && same; ++j) same = !p_.is_int[j] || std::round(x[j]) == std::round(y[j]);
    const double exact = same ? 0.0 : kPolished;
    return p_.max_violation(x) <= std::max(v, exact) && p_.max_violation_exact(x, 0.0) <= std::max(e, exact);
  };
  kept = false;
  for (const auto& s : sol_pool_) {  // best first
    if (better(s.second)) return &s.second;
  }
  kept = !exact_x_.empty() && better(exact_x_);
  return kept ? &exact_x_ : nullptr;
}

void Search::polish_integral_lp(Worker& w, const LpOptions& opt) {
  // The node LP's point is integral and feasible within its primal tolerance (1e-6), which postsolve
  // can amplify past the model check (dano3_5: 2.7e-6 after undoing substitutions). The checks that
  // repair such points re-solve the fixed-integer LP cold, ~30k iterations on dano3_5's 13.9k
  // columns: verified_point's ran into its 5 s cap twice, postsolve's into the end of the time limit,
  // and the solve was repeated without presolve and ended with no solution. Warm from the node LP's
  // basis the same re-solve takes a few iterations.
  std::vector<double> r = w.sol;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (p_.is_int[j]) r[j] = std::round(r[j]);
  }
  const double v0 = p_.max_violation(r);
  if (v0 <= 1e-9) return;
  DualSimplex& lp = w.lp;
  DualSimplex::State st;
  lp.save_state(st);
  std::vector<std::pair<Index, std::pair<double, double>>> saved;
  bool ok = true;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (!p_.is_int[j]) continue;
    const double lo = lp.col_lower(j), hi = lp.col_upper(j);
    if (r[j] < lo - 1e-9 || r[j] > hi + 1e-9) ok = false;
    if (lo == r[j] && hi == r[j]) continue;
    saved.push_back({j, {lo, hi}});
    lp.set_col_bounds(j, r[j], r[j]);
  }
  if (ok) {
    LpOptions o = opt;
    o.tol.primal_feas = 1e-9;
    o.objective_cutoff = kInf;
    o.iteration_limit = 1000 + static_cast<long long>(p_.num_rows());
    if (lp.solve(o) == LpStatus::Optimal) {
      std::vector<double> y = lp.col_values();
      y.resize(p_.num_cols());
      for (Index j = 0; j < p_.num_cols(); ++j) {
        if (p_.is_int[j]) y[j] = r[j];
      }
      if (p_.max_violation(y) < v0) {
        w.sol = std::move(y);
        ++lp_polished_;
      }
    }
  }
  for (const auto& [j, b] : saved) lp.set_col_bounds(j, b.first, b.second);
  lp.restore_state(st);
}

// MILP_INC_BELOW_BOUND=1 (T-0399; the default since T-0574). A point that would become the incumbent with an
// objective below the bound the search has proved, by more than the claimed tolerance, is only tolerance-feasible if
// the bound is right. Taken,
// it ends the run with Objective = Bound beyond the optimum (the final bound takes min(bound, incumbent)).
// tight_row 2240003 #2802 (T-0398): the postsolve check's re-solve closes its root at -0.1090030747, then LMIP's
// late -0.10910258 (row r0 off by 9.6e-8 on a right-hand side of 1.09e8; feasibility jump's -0.1090929474 under
// MILP_LMIP=0) becomes the incumbent and the bound, every default-mode run; exact -0.108995712409. Such a point is
// re-solved over its integers at primal tolerance 1e-9 (the search's stop lifted: after the root's gap stop every LP
// of the search is interrupted), and the re-solve decides which of the two is in doubt. (However small its
// violation: #2802's points show 0 in doubles down to -0.1090040, half an ulp of the side being 7.5e-9, and one of
// #3871's, off by 9.7e-10, stands 5.4e-6 below the optimum.)
// - its point feasible, not below the bound, and no worse than the point by more than twice what the point's violations
//   are worth by the re-solve's duals (violation_worth, the final polish's test): the point was tolerance-feasible
//   only; the re-solved point is taken in its place (#2802: -0.1090008147, a loss of 1e-4 against a worth of 2e-4);
// - its point worse by more than that: the violations do not explain the loss, so the re-solve's optimum is in doubt,
//   and with it the bound, an LP optimum of the same engine (its dual simplex can stop above the optimum at large
//   magnitudes, T-0151): the point is taken and lowers the bound as before. Scaled presolve fuzz slack without
//   presolve: 3990011 #4800 (LMIP's 21.1245, the optimum, violation 2.2e-8 worth 8.6e-12, re-solved to the root's
//   460.16) and 3990006 #1063 (LMIP's -3.410743659, the optimum, violation 0, against the root's -3.403588649);
//   d4766c3e took the re-solved points;
// - its point feasible and still below the bound: the integers hold a point below the bound at the tight tolerance, so
//   the bound is in doubt too; the re-solved point is taken and lowers it (the scaled presolve fuzz has wrong presolved
//   models whose root LP lies above the optimum: lift_round 3990002 #6965), or the point itself where that is better
//   and no less feasible (tight_row 2240003 #1004: -126.8697172, violation 0, against -126.869066);
// - anything else (the integers infeasible at 1e-9, the LP stopped or failed, the point not feasible, past
//   kBelowPolishes re-solves): the point taken as before. A point of infeasible integers was refused once (d4766c3e):
//   wrong where the bound was (random 3990003 #8136, sparsify 3990001 #10532), and a problem feasible only within the
//   tolerance ended INFEASIBLE (an LP of the scaled fuzz's judge, clique 3990002 #1109: violation 8.5e-7).
// - the re-solve stopped at MILP_NODE_LP_CAP's repair stop (a deterministic tree task's share of the work left,
//   T-0591): the point refused (false), as no verdict at all; taken, it lowered the bound as before the switch.
// A point with the integers of an earlier re-solve takes that re-solve's verdict without one.
// The proven bound: the trivial bound, the root LP's safe bound, the root bound, and the tree's bound once its
// workers ended, as the final bound reads them (below_note_bound: capped by the incumbent of their time once that has
// reduced the problem). Node LP points ("LP") too (slack 1077002 #3871 without
// presolve, T-0400: node 2's integral LP point with row s2 off by 1e-6, -0.00558 against the root's -2.2e-6, became
// the incumbent and the bound; exact 0): their node closes on the point whatever happens to it here, so they are
// replaced only where that costs no OPTIMAL, the subtree's bound living on (below_lp_bound_: as MILP_INC_FINITE's
// refused node points, but only where the final incumbent's pruning threshold lies above it, as the tree prunes;
// below_lp_lost).
// A point taken before the root LP's bound is checked when that comes (below_bound_recheck).
// A heuristic's point below the bound by 1e-9 to the claimed tolerance is re-solved too: LMIP's points 1.09e-6 apart
// along #2802's band lowered the bound by up to the gap tolerance in deterministic mode at the default gap
// (-0.1090030734 to -0.109013153). A node LP's is taken as it is: its node closes on the point, and a re-solved one
// above the bound by more than the gap would leave the run short of OPTIMAL.
// x and obj become the re-solved point when that is taken.
bool Search::below_bound_resolve(std::vector<double>& x, double& obj, const char* source, const Worker* node) {
  if (!below_on()) return true;
  const double proven = below_proven();
  const bool lp = source && std::strcmp(source, "LP") == 0;
  // The margin at both ends: a tree that closed proves its incumbent's value only down to its pruning threshold.
  const bool beyond = below_by_margin(obj, proven);
  if (!is_finite(proven) || !(beyond || (!lp && below_slightly(obj, proven)))) return true;
  auto below = [&](double v) { return beyond ? below_by_margin(v, proven) : below_slightly(v, proven); };
  const char* src = source ? source : "?";
  const double shown = p_.display_sense * (obj + p_.offset), shown_proven = p_.display_sense * (proven + p_.offset);
  const double v0 = p_.max_violation(x);
  // A point with the integers of an earlier re-solve takes its verdict (feasibility jump walks along a row's
  // tolerance band with its integers unchanged: #3871 under MILP_LMIP=0 in deterministic mode offered some 600 such
  // points, -2.7e-6 to -0.000558, each re-solved to 0; past the cap the rest were taken and lowered the bound).
  std::vector<double> ints;
  for (Index k = 0; k < p_.num_cols(); ++k) {
    if (p_.is_int[k]) ints.push_back(std::round(x[k]));
  }
  // Deterministic mode (a worker's node): the shared verdicts and count as they stood at the round's start (they move
  // only at the merge, below_merge) and the worker's own since, so what a point meets does not depend on the order in
  // which the workers of a round reach it. Read across the workers, a verdict or the last re-solve under the cap went
  // to whichever worker came first (T-0399's review).
  const bool det = node != nullptr && node->det;
  BelowVerdict verdict;
  bool same = false;
  {
    std::lock_guard<std::mutex> g(below_mu_);
    for (const BelowVerdict& b : below_seen_) {
      if (b.ints == ints) {
        verdict = b;
        same = true;
        break;
      }
    }
  }
  for (std::size_t k = 0; det && !same && k < node->below_new.size(); ++k) {
    if (node->below_new[k].ints == ints) verdict = node->below_new[k], same = true;
  }
  double v1 = 0.0;
  if (same) {
    ++below_same_;
  } else {
    // The re-solve runs with the search's stop lifted, but not past the run's time limit (T-0399's review): a point
    // that comes after it is taken as before, without a re-solve or a count against the cap.
    const double left = is_finite(params_.time_limit) ? params_.time_limit - timer_.elapsed() : kInf;
    if (!(left > 0.0)) {
      ++below_kept_;
      log_.log(3, "  incumbent %.10g (%s) below the proven bound %.10g: past the time limit, taken\n", shown, src,
               shown_proven);
      return true;
    }
    // At most kBelowPolishes re-solves per search (verdicts on as many integer assignments), the last half of them
    // for points beyond the claimed tolerance; later points taken.
    const bool past = det ? (!beyond && below_polished_.load() + node->below_polished >= kBelowPolishes / 2) ||
                                below_polished_.load() + node->below_polished++ >= kBelowPolishes
                          : (!beyond && below_polished_.load() >= kBelowPolishes / 2) ||
                                below_polished_.fetch_add(1) >= kBelowPolishes;
    if (past) {
      ++below_kept_;
      log_.log(3, "  incumbent %.10g (%s) below the proven bound %.10g: past %lld re-solves, taken\n", shown, src,
               shown_proven, beyond ? kBelowPolishes : kBelowPolishes / 2);
      return true;
    }
    LpStatus st;
    const long long capped0 = t_repair_capped;
    {
      SearchStopLift lift;
      // Default mode: 0.5 to 2 s, and no more than the time left. Deterministic mode (clock_free): the iteration limit
      // and the run's deadline only (solve_fixed_ints without a cap, MILP_DET_DEADLINE; with one it ran at least the
      // cap past the deadline), so the counts of a run that ends in time do not depend on the clock.
      const double share = 0.01 * (is_finite(params_.time_limit) ? params_.time_limit : 200.0);
      const double cap = clock_free() ? -1.0 : std::min(left, std::min(2.0, std::max(0.5, share)));
      st = solve_fixed_ints(x, p_.col_lb, p_.col_ub, 1e-9, kInf, verdict.y, cap, 0.0, &verdict.yd);
    }
    if (t_repair_capped != capped0) {
      // MILP_NODE_LP_CAP: the re-solve stopped at a deterministic tree task's share of the work left (t_repair_stop,
      // which SearchStopLift does not lift). No verdict, and the point is refused rather than taken undecided, which
      // gave the bound up to it as before T-0574. A node whose LP point it is is branched, not closed on it
      // (integral_point_closes). Lifting the stop instead would run the re-solve past the task's share.
      // Its count is given back (T-0598): kBelowPolishes of such stops would have the later points taken unchecked.
      // No loop: a refused node LP point's node is branched, with every integer fixed decided without the stop, and
      // a heuristic's point is offered once.
      if (det) --node->below_polished;
      else --below_polished_;
      ++below_capped_;
      ++g_cap_below;
      ++t_below_capped;
      log_.log(2, "  incumbent %.10g (%s) below the proven bound %.10g, violation %.3g: re-solve stopped at the work "
               "left (MILP_NODE_LP_CAP), refused\n", shown, src, shown_proven, v0);
      return false;
    }
    // MILP_OA_EXACT: the LP's eta is the tangents' value. Judged by it, a point whose own objective is the worse one
    // replaced the incumbent (qp_fuzz 78801 #37: -0.9999999986 by -0.9999997675, the gap left open at 1e-9).
    if (st == LpStatus::Optimal) p_.set_epigraph(verdict.y);
    v1 = st == LpStatus::Optimal ? point_violation(verdict.y) : kInf;
    if (v1 <= kFeasTol) {
      verdict.feasible = true;
      verdict.oy = p_.objective(verdict.y) - p_.offset;
      verdict.viol = v1;
    } else if (st != LpStatus::Infeasible) {
      // Undecided (the LP stopped or failed, or its point not feasible): not kept, the next such point tries again.
      ++below_kept_;
      log_.log(2, "  incumbent %.10g (%s) below the proven bound %.10g, violation %.3g: re-solve %s (violation "
               "%.3g), taken\n", shown, src, shown_proven, v0, to_string(st), v1);
      return true;
    } else {
      verdict.y.clear();
    }
    verdict.ints = std::move(ints);
    if (det) {
      node->below_new.push_back(verdict);
    } else {
      std::lock_guard<std::mutex> g(below_mu_);
      below_seen_.push_back(verdict);
    }
  }
  // The re-solved point's violation: verdict.viol (v1 is 0 for a verdict taken from an earlier re-solve).
  const int level = same ? 3 : 2;
  const char* again = same ? " (the integers of an earlier re-solve)" : "";
  if (!verdict.feasible) {
    ++below_kept_;
    log_.log(level, "  incumbent %.10g (%s) below the proven bound %.10g, violation %.3g: its integers infeasible%s, "
             "taken\n", shown, src, shown_proven, v0, again);
    return true;
  }
  const double shown_y = p_.display_sense * (verdict.oy + p_.offset), loss = verdict.oy - obj;
  const double worth = loss > 0.0 ? violation_worth(x, verdict.y, verdict.yd, 0.0, nullptr) : 0.0;
  const bool doubt = below(verdict.oy);
  if ((loss > 0.0 && !(worth >= 0.0 && loss <= 2.0 * worth)) || (doubt && loss >= 0.0 && v0 <= verdict.viol)) {
    ++below_doubt_;
    log_.log(level, "  incumbent %.10g (%s) below the proven bound %.10g, violation %.3g: re-solved to %.10g "
             "(violation %.3g)%s, a loss of %.6g, its violations worth %.6g by the duals: the bound in doubt, the "
             "point taken\n", shown, src, shown_proven, v0, shown_y, verdict.viol, again, loss, worth);
    return true;
  }
  // A node LP's point closes its node. With every integer column fixed there, the re-solve over the point's integers
  // is the subtree's optimum (#3871: root reduced-cost fixing fixed both integers): taken, it loses nothing. Else the
  // subtree may hold better points down to its bound (the proven one; the node LP's value where that is in doubt): the
  // re-solved point is taken only where the run still ends OPTIMAL with the subtree open there, and that bound then
  // counts against the incumbent (below_lp_lost). Taken anywhere, it ended runs NUMERIC that end OPTIMAL without the
  // switch (79c4754e, scaled presolve fuzz: 7910 of 103 x 12000 cases against 2948).
  if (lp) {
    bool all_fixed = node != nullptr;
    for (Index k = 0; k < p_.num_cols() && all_fixed; ++k) all_fixed = !p_.is_int[k] || node->lb[k] == node->ub[k];
    const double left = doubt ? obj : proven;
    const double inc = std::min({verdict.oy, incumbent_.load(), node && node->det ? node->incumbent : kInf});
    if (!all_fixed && !gap_closed_at(left, inc) && left < prune_threshold(inc)) {
      ++below_kept_;
      log_.log(level, "  incumbent %.10g (%s) below the proven bound %.10g, violation %.3g: re-solved to %.10g "
               "(violation %.3g)%s, which leaves its node's subtree open: the point taken\n", shown, src, shown_proven,
               v0, shown_y, verdict.viol, again);
      return true;
    }
    for (double cur = below_lp_bound_.load();
         !all_fixed && left < cur && !below_lp_bound_.compare_exchange_weak(cur, left);) {
    }
  }
  ++(doubt ? below_doubt_ : below_taken_);
  log_.log(level, "  incumbent %.10g (%s) below the proven bound %.10g, violation %.3g: re-solved to %.10g "
           "(violation %.3g)%s%s, taken\n", shown, src, shown_proven, v0, shown_y, verdict.viol, again,
           doubt ? ", still below (the bound in doubt)" : "");
  x = std::move(verdict.y);
  obj = verdict.oy;
  return true;
}

// MILP_INC_BELOW_BOUND, deterministic mode: at the round's merge (in worker order, before the worker's points enter),
// its re-solves count against the cap and its verdicts join the shared ones, an assignment that another worker of the
// round re-solved too kept once (the verdicts are the same: the re-solve reads the integers only).
void Search::below_merge(Worker& w) {
  if (w.below_polished == 0 && w.below_new.empty()) return;
  below_polished_ += w.below_polished;
  w.below_polished = 0;
  std::lock_guard<std::mutex> g(below_mu_);
  for (BelowVerdict& v : w.below_new) {
    if (std::none_of(below_seen_.begin(), below_seen_.end(), [&](const BelowVerdict& b) { return b.ints == v.ints; })) {
      below_seen_.push_back(std::move(v));
    }
  }
  w.below_new.clear();
}

// MILP_INC_BELOW_BOUND: b (without the offset) proved. A bound found after reductions made against an incumbent's
// cutoff (reduced-cost fixings, probes and propagation of the objective, the restart's presolve) says only that no
// point lies below both it and that cutoff: it enters capped by the incumbent, as in the final bound. Uncapped, it
// condemned the incumbent whose own cutoff had raised it (search fuzz zerohalf 3990008 #1972: the optimum -2.0034
// pruned the root's probes until the root's LP stood at -2; the optimum, violation 1.1e-9, its integers infeasible at
// 1e-9, was dropped and -2 answered). free: no such reduction yet (note_root_lp_bound: a root LP over the problem's
// own column bounds, cuts only), so b holds whatever the incumbent is and checks the one held (below_bound_recheck).
void Search::below_note_bound(double b, bool free) {
  if (!below_on()) return;
  {
    std::lock_guard<std::mutex> g(inc_mu_);
    b = std::min(b, external_cutoff_);
    if (!free) b = std::min(b, incumbent_.load());
    if (!(b > below_lb_.load())) return;
    below_lb_ = b;
  }
  if (free) below_bound_recheck();
}

// MILP_INC_BELOW_BOUND: the incumbent checked when the root LP's bound rises (below_note_bound, free). A point taken
// before the bound was proven was below nothing when it came: a user's start, or LMIP's or feasibility jump's point on
// the helper thread while the root LP ran. slack 1077002 #3871 without presolve at 4 threads, Linux (gcc's build): the
// band point -0.00558 (row s2 off by 1e-6) came before the root LP's bound -2.2e-6 (its first cut round's) and the
// root closed on it ("Incumbent meets the root LP bound: optimal"); given as --start, the same in every mode.
// Checked as a new point would be (below_bound_resolve). Replaced by its re-solved point, the incumbent is dropped (the
// cutoff back to the external one; no reduction has used the incumbent's yet) and that point and the solution pool's
// are offered again, best first (try_incumbent checks each against the bound; the pool is emptied and keeps those
// taken).
void Search::below_bound_recheck() {
  std::vector<double> x;
  double obj;
  {
    std::lock_guard<std::mutex> g(inc_mu_);
    obj = incumbent_.load();
    const double b = below_proven();
    if (inc_x_.empty() || !(below_by_margin(obj, b) || below_slightly(obj, b))) return;
    x = inc_x_;
  }
  const double before = obj;
  // Within the tolerance of the bound, or kept below it (refused at a repair stop: none off the tree's tasks).
  if (!below_bound_resolve(x, obj, "incumbent", nullptr) || obj == before) return;
  std::vector<std::pair<std::vector<double>, const char*>> offer;
  {
    std::lock_guard<std::mutex> g(inc_mu_);
    if (incumbent_.load() != before) return;  // a better point came meanwhile (checked when it came)
    incumbent_.store(kInf);
    ++inc_version_;
    cutoff_.store(prune_threshold(external_cutoff_));
    inc_x_.clear();
    offer.emplace_back(std::move(x), "re-solved incumbent");
    for (auto& e : sol_pool_) {
      if (e.first != before) offer.emplace_back(std::move(e.second), "solution pool");
    }
    sol_pool_.clear();
    ++sol_pool_version_;
  }
  log_.log(2, "  incumbent %.10g replaced by its re-solved point; %zu points offered again\n",
           p_.display_sense * (before + p_.offset), offer.size());
  // Not counted again against the solution limit (again). on_incumbent reports the one taken, which can be worse than
  // the dropped one reported before; the solve's reporter (IncumbentReporter) passes the user's callback strictly
  // improving points only, and the solution returned last (T-0399's review).
  for (const auto& [px, src] : offer) try_incumbent(px, src, kInf, nullptr, true);
  below_after_inc_ = incumbent_.load();
  below_after_cutoff_ = cutoff_.load();
  ++below_demoted_;  // after the values above (the deterministic cut loop reads them once this is set)
}

void Search::debug_refusal(const std::vector<double>& x_in, const std::vector<double>& x) const {
  const Index m = p_.num_rows();
  std::vector<double> act(m, 0.0), act_in(m, 0.0), sabs(m, 0.0), amax(m, 0.0), a2(m, 0.0), off(m, 0.0), offa(m, 0.0),
      xint(m, 0.0);
  std::vector<int> nint(m, 0), nnz(m, 0);
  // The rounded point's activities error-free to twice the precision (Ogita-Rump-Oishi Dot2: TwoProduct, TwoSum).
  std::vector<double> ds(m, 0.0), dc(m, 0.0);
  auto two_sum = [](double a, double b, double& s, double& e) {
    s = a + b;
    const double z = s - a;
    e = (a - (s - z)) + (b - z);
  };
  for (Index j = 0; j < p_.num_cols(); ++j) {
    const double d = std::abs(x_in[j] - x[j]);
    for (Index q = p_.A.begin(j); q < p_.A.end(j); ++q) {
      const Index i = p_.A.index[q];
      const double a = p_.A.value[q];
      {
        const double pr = a * x[j], ep = std::fma(a, x[j], -pr);
        double s, es;
        two_sum(ds[i], pr, s, es);
        ds[i] = s, dc[i] += ep + es;
      }
      act[i] += a * x[j];
      act_in[i] += a * x_in[j];
      sabs[i] += std::abs(a * x[j]);
      amax[i] = std::max(amax[i], std::abs(a));
      a2[i] += a * a;
      ++nnz[i];
      if (p_.is_int[j] && d > 0.0) {
        off[i] = std::max(off[i], d);
        offa[i] += std::abs(a) * d;
        xint[i] = std::max(xint[i], std::abs(x[j]));
        ++nint[i];
      }
    }
  }
  std::lock_guard<std::mutex> lk(refused_mu_);
  std::fprintf(stderr, "INTSLACK-REFUSAL rows %lld cols %lld obj %.17g viol %.6g viol_in %.6g\n",
               static_cast<long long>(m), static_cast<long long>(p_.num_cols()), p_.objective(x_in),
               p_.max_violation(x), p_.max_violation(x_in));
  for (Index i = 0; i < m; ++i) {
    const double lo = p_.row_lb[i] - act[i], hi = act[i] - p_.row_ub[i];
    const double v = std::max(lo, hi);
    if (!(v > kFeasTol)) continue;
    const bool low = lo >= hi;
    const double vin = low ? p_.row_lb[i] - act_in[i] : act_in[i] - p_.row_ub[i];
    double s, e;
    two_sum(ds[i], -(low ? p_.row_lb[i] : p_.row_ub[i]), s, e);
    const double vx = (low ? -1.0 : 1.0) * (s + (dc[i] + e));  // the violation, computed error-free
    std::fprintf(stderr,
                 "INTSLACK-ROW %lld side %c viol %.6g viol_in %.6g sabs %.6g amax %.6g anorm %.6g rhs %.6g off %.6g "
                 "offa %.6g xint %.6g nint %d nnz %d vexact %.6g\n",
                 static_cast<long long>(i), low ? 'L' : 'U', v, vin, sabs[i], amax[i], std::sqrt(a2[i]),
                 std::abs(low ? p_.row_lb[i] : p_.row_ub[i]), off[i], offa[i], xint[i], nint[i], nnz[i], vx);
  }
}

bool Search::breaks_allowance_row(const std::vector<double>& x_in, const std::vector<double>& x) const {
  const Index m = p_.num_rows();
  std::vector<double> miss;  // MILP_ACCEPT_EXACT=4: each row's, by the measure that refused x
  if (accept_rounded_) p_.max_row_miss(x, slack_k_, kFeasTol, &miss);
  std::vector<double> act(m, 0.0), act_in(m, 0.0), sabs(m, 0.0);
  std::vector<Index> nnz(m, 0);
  for (Index j = 0; j < p_.num_cols(); ++j) {
    for (Index q = p_.A.begin(j); q < p_.A.end(j); ++q) {
      const Index i = p_.A.index[q];
      const double a = p_.A.value[q];
      act[i] += a * x[j];
      act_in[i] += a * x_in[j];
      sabs[i] += std::abs(a * x[j]);
      ++nnz[i];
    }
  }
  for (const MipProblem::LiftedRow& lr : p_.lifted_rows) {  // as MipProblem::max_violation_resolved
    double e = 0.0, e_in = 0.0;
    for (const auto& [t, c] : lr.terms) {
      const Bilinear& b = p_.bilinear[t];
      const double xy = x[b.x] * x[b.y], w = x[b.w];
      e += c * (xy - w);
      e_in += c * (x_in[b.x] * x_in[b.y] - x_in[b.w]);
      sabs[lr.row] += std::abs(c) * (std::abs(xy) + std::abs(w));
      nnz[lr.row] += 2;
    }
    act[lr.row] += e;
    act_in[lr.row] += e_in;
  }
  for (size_t s = 0; fold_ && s < p_.lifted_rows.size(); ++s) {  // MILP_QUAD_INT_SLACK: the folded miss
    const Index i = p_.lifted_rows[s].row;
    const double v_in = std::max(p_.row_lb[i] - act_in[i], act_in[i] - p_.row_ub[i]);
    if (!(v_in <= kFeasTol) && fold_->lifted_miss(s, x, slack_k_, kFeasTol) > kFeasTol) return true;
  }
  for (Index i = 0; i < m; ++i) {
    const double v = std::max(p_.row_lb[i] - act[i], act[i] - p_.row_ub[i]);
    const double v_in = std::max(p_.row_lb[i] - act_in[i], act_in[i] - p_.row_ub[i]);
    if (v_in > kFeasTol && v - MipProblem::row_allowance(sabs[i], nnz[i], slack_k_, kFeasTol) > kFeasTol) return true;
    if (accept_rounded_ && v_in > kFeasTol && miss[static_cast<size_t>(i)] > kFeasTol) return true;
  }
  return false;
}

double Search::acceptance_violation(const std::vector<double>& y, int site) const {
  // MILP_QUAD_INT_SLACK: a point with its integers rounded (not site 0) by the folded rows.
  const double folded = fold_ && site > 0 ? fold_->violation(y, slack_k_, kFeasTol) : 0.0;
  const double resolved = std::max(p_.max_violation_resolved(y, slack_k_, kFeasTol), folded);
  if (accept_exact_ == 0 || (accept_rounded_ && site == 0)) return resolved;
  const double exact = accept_rounded_ ? std::max(resolved, p_.max_row_miss(y, slack_k_, kFeasTol))
                                       : p_.max_violation_exact(y, accept_exact_ == 1 ? 4.0 : 0.0);
  const bool takes = exact <= kFeasTol;
  if (takes != (resolved <= kFeasTol)) {
    ++g_accept_exact[site][takes ? 1 : 0];
    if (!takes && site < 2) ++t_exact_refused;
    if (debug_int_slack_) {
      static const char* const kSite[3] = {"x_in", "rounded", "repair"};
      std::lock_guard<std::mutex> lk(refused_mu_);
      std::fprintf(stderr, "ACCEPT-EXACT %s %s obj %.17g resolved %.6g exact %.6g (MILP_ACCEPT_EXACT=%d)\n",
                   takes ? "takes" : "refuses", kSite[site], p_.objective(y), resolved, exact, accept_exact_);
    }
  }
  return std::max(exact, folded);
}

bool Search::verified_point(const std::vector<double>& x_arg, std::vector<double>& x, double* obj,
                            double repair_below, double polish_below, int* in_only, double repair_deadline,
                            double check_below, double* proven) const {
  if (in_only) *in_only = 0;
  if (proven) *proven = kInf;
  std::vector<double> noisy;
  if (debug_point_slack_ > 0.0) {
    noisy = x_arg;
    for (Index j = 0; j < p_.num_cols(); ++j) {
      if (p_.is_int[j]) continue;
      if (std::abs(noisy[j] - p_.col_lb[j]) <= 1e-9) noisy[j] = p_.col_lb[j] - debug_point_slack_;
      else if (std::abs(noisy[j] - p_.col_ub[j]) <= 1e-9) noisy[j] = p_.col_ub[j] + debug_point_slack_;
      else continue;
      break;
    }
  }
  const std::vector<double>& x_in = debug_point_slack_ > 0.0 ? noisy : x_arg;
  x = x_in;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (p_.is_int[j]) x[j] = std::round(x[j]);
  }
  // The objective's epigraph row (outer approximation of a quadratic objective): eta raised to f(x), exactly feasible
  // at the point's true objective (MILP_OA_EXACT: set to f(x), without rounding error).
  if (!p_.set_epigraph(x)) {
    for (const QuadRow& q : p_.quad_rows) {
      if (q.epigraph < 0) continue;
      const double a = q.activity(x.data());
      if (a > q.hi) x[q.epigraph] += a - q.hi;
    }
  }
  p_.set_products(x);  // MILP_SPATIAL_GAP: the point at its true objective (MipProblem::exact_products)
  // SearchOptions::answer_exact: a point that holds the rows exactly is taken although a row's plain sum, rounded at a
  // term of 1e12, misses by more than 1e-6; without the steps of finish_point, which judge by the plain sums.
  // MILP_QUAD_INT_SLACK: the folded measure (point_violation), and the exact check does not overrule the rows it judges
  // folded (max_violation_exact adds a lifted row's products and the quadratic rows plainly).
  const bool plain_misses = point_violation(x) > kFeasTol;
  if (opts_.answer_exact && plain_misses && p_.max_violation_exact(x, 0.0) <= kFeasTol &&
      !(fold_ && fold_->folded_miss(x, 0.0, kFeasTol) > kFeasTol)) {
    *obj = p_.objective(x) - p_.offset;
    return true;
  }
  if (plain_misses) {
    // Rounding hurt, or the point itself is only feasible within the LP's tolerance. The LP guarantees
    // row and bound violations up to its primal tolerance (1e-6, the same as this check), so a node LP
    // point can miss the check by rounding noise (timtab1: basic row activities exactly 1e-6 beyond
    // their side; the node was then branched on without an LP down to all integers fixed and dropped),
    // and with integers fractional within the tolerance, big-M rows let the continuous part profit
    // from it (jobshop_medium_1: node LP points 610.99833 for the optimum 611). Re-solve the continuous
    // part with the rounded integers fixed at a tightened primal tolerance.
    std::vector<double> fixed;
    double lin = 0.0;
    const double v_in = p_.max_violation(x_in), obj_in = p_.objective(x_in) - p_.offset;
    // MILP_INT_SLACK=2: the least objective of a repair LP's point with the rounded integers that breaks the rows by
    // no more than their rounding error (the absolute check refuses it). Only the LPs on the rows as they are: those
    // with the rows relaxed by just under 1e-6 put their points at that edge, and the rounding error on top of it is
    // what such rows sell objective for (lift bed 1077003/10332: 1.028e-6 exactly, on sum |a x| = 2.6e8, gave
    // -1.758 for the exact optimum 1.026, also with the rows relaxed by 1e-6).
    double within_obj = kInf;
    std::vector<double> within_x;  // MILP_ACCEPT_EXACT=4: that point, taken instead of x_in
    bool take_within = false;
    // MILP_REPAIR_MARGIN: |offset| + sum_j |c_j y_j|, the magnitude of the computed objective's terms (the largest
    // over the points within_obj saw), and their number (the offset and each nonzero cost).
    const bool margin_on = repair_margin_ > 0 || debug_repair_margin_;
    double within_mag = 0.0;
    Index obj_terms = 1;
    auto obj_mag = [&](const std::vector<double>& y) {
      double s = std::abs(p_.offset);
      obj_terms = 1;
      for (Index j = 0; j < p_.num_cols(); ++j) {
        if (p_.cost[j] == 0.0) continue;
        s += std::abs(p_.cost[j] * y[j]);
        ++obj_terms;
      }
      return s;
    };
    auto within = [&](LpStatus fs, const std::vector<double>& y) {
      if (fs == LpStatus::Optimal && int_slack_ >= 2 && acceptance_violation(y, 2) <= kFeasTol) {
        const double o = p_.objective(y) - p_.offset;
        if (accept_rounded_ && o < within_obj) within_x = y;
        within_obj = std::min(within_obj, o);
        if (margin_on) within_mag = std::max(within_mag, obj_mag(y));
      }
    };
    // Quadratic rows: a point that only violates them (its linear rows, bounds and integers within tolerance once
    // rounded) gets its continuous part from the fixed-integer outer approximation (solve_fixed_ints).
    const bool quad_only =
        !p_.quad_rows.empty() &&
        (fold_ ? fold_->violation(x, 0.0, kFeasTol, &lin) : p_.max_violation(x, nullptr, &lin), lin <= kFeasTol);
    // Such a point is kept unrounded where the repair fails; with MILP_QUAD_INT_SLACK it is refused as any other.
    const bool quad_exempt = quad_only && !fold_;
    // MILP_INT_SLACK=3 (T-0172): x_in by the same measure as its rounded point, each row within the larger of 1e-6
    // and its rounding error; =2 judged x_in at 1e-6 absolute. On a row whose terms reach 1e13 (one ulp of the sum
    // 0.0078) that verdict is noise: T-0123's r7 on x86, the y = 1 node LP points (integers 4e-9 off, rows 1 to 2
    // ulp past e, allowance 0.1) were dropped as violating the model, not refused, so no branching excluded their
    // integers' values, and the search ended at 0 with a y = 0 point taken within e's rounding error (-1 by =2's
    // own measure). A point within the allowance only (in_abs false) is then repaired as one within kPolishTol is
    // (polish_below), then taken as x_in that passes the absolute check is; else refused only where its rounding
    // breaks, beyond the allowance, a row x_in itself needs the allowance for (breaks_allowance_row: r7, e broken by
    // 3.9 where x_in is 0.0039 past it), and otherwise rejected as by =2 (in_only 0, no refusal). Refusing such a
    // point for a break elsewhere lost the optimum: scaled near_parallel 1430002 #4290 presolved, x_in 4.7e-4 past
    // row 0 (sum |a x| 8.8e12) and a binary 6e-7 short of 1 breaking row 4 (sum 7422) by 1.8e-6 once rounded; the
    // presolved model has the optimum -20.299 only with that offset, both children of the refusal's split closed,
    // and a RENS point at -19.268 was the answer (no fallback in the presolved solve; =2: no answer by 2000 nodes).
    const bool in_abs = v_in <= kFeasTol;
    const bool in_ok = in_abs || (int_slack_ >= 3 && !quad_only && acceptance_violation(x_in, 0) <= kFeasTol);
    if (in_abs ? obj_in < repair_below : (in_ok || v_in <= kPolishTol || quad_only) && obj_in < polish_below) {
      std::vector<double> ints;
      uint64_t key = 0, xkey = 0;
      bool cached = false;
      auto mix = [](uint64_t h, uint64_t v) { return (h ^ (v + 0x9e3779b97f4a7c15ULL)) * 0x100000001b3ULL; };
      if (quad_only) {
        for (Index j = 0; j < p_.num_cols(); ++j) {
          uint64_t bits;
          std::memcpy(&bits, &x[j], sizeof bits);
          xkey = mix(xkey, bits);
          if (!p_.is_int[j]) continue;
          ints.push_back(x[j]);
          key = mix(key, bits);
        }
        std::lock_guard<std::mutex> lk(repair_mu_);
        if (const auto it = repair_cache_.find(key); it != repair_cache_.end() && it->second.key == ints) {
          fixed = it->second.x;
          cached = true;
        } else if (const auto jt = repair_failed_.find(xkey); jt != repair_failed_.end() && jt->second.key == x) {
          cached = true;
        }
        if (cached) ++repair_hits_;
      }
      if (!cached) {
        ++polish_tried_;
        // MILP_ROOT_REPAIR_CAP: each re-solve gets at most what is left to repair_deadline (and, as without it,
        // at most 5 s and the time left); one due at or past the deadline is not started (TimeLimit).
        const bool dl_on = is_finite(repair_deadline) && !clock_free();
        if (dl_on) ++repair_dl_points_;
        auto solve_fixed = [&](double tol, double row_slack) {
          double cap = -1.0;  // solve_fixed_ints' own: min(5 s, time left)
          if (dl_on) {
            const double now = timer_.elapsed();
            if (repair_deadline <= now) {
              ++repair_dl_skipped_;
              return LpStatus::TimeLimit;
            }
            if (repair_deadline - now < std::min(5.0, params_.time_limit - now)) cap = repair_deadline - now;
          }
          // *proven: the last LP's, the one whose point `fixed` holds at the end (the loops below stop at it).
          const LpStatus fs =
              solve_fixed_ints(x, p_.col_lb, p_.col_ub, tol, kInf, fixed, cap, row_slack, nullptr, false, proven);
          if (cap >= 0.0 && fs == LpStatus::TimeLimit) ++repair_dl_cut_;
          return fs;
        };
        for (const double tol : {1e-9, 1e-7}) {
          const LpStatus fs = solve_fixed(tol, 0.0);
          if (fs == LpStatus::Optimal && point_violation(fixed) <= kFeasTol) break;
          within(fs, fixed);
          fixed.clear();
        }
        if (fixed.empty() && in_ok && int_slack_ > 0 && !quad_exempt) {
          // MILP_INT_SLACK: before x_in is refused, the rounded integers with the rows relaxed by just under the
          // model check's tolerance (the configuration may need up to that much: it is a solution by the check;
          // without this, models feasible only so ended INFEASIBLE or NUMERIC: T-0107's lift_round 1077001/4920);
          // less where the LP's own tolerance takes its point past the check (lift_round 1077001/6170: 1.07e-6
          // with the rows relaxed by 0.999e-6).
          for (const double share : {0.999, 0.99, 0.9}) {
            const LpStatus fs = solve_fixed(1e-9, share * kFeasTol);
            if (fs == LpStatus::Optimal && point_violation(fixed) <= kFeasTol) {
              ++slack_relaxed_;
              break;
            }
            fixed.clear();
            if (fs != LpStatus::Optimal) break;  // infeasible (or failed) with the rows relaxed: less will not help
          }
        }
        if (quad_only) {
          std::lock_guard<std::mutex> lk(repair_mu_);
          if (repair_cache_.size() + repair_failed_.size() >= 20000) repair_cache_.clear(), repair_failed_.clear();
          if (!fixed.empty()) repair_cache_[key] = Repair{std::move(ints), fixed};
          else repair_failed_[xkey] = Repair{x, {}};
        }
      }
    }
    if (in_only && in_ok) *in_only = fixed.empty() ? 2 : 1;
    if (!fixed.empty()) {
      ++polish_ok_;
      x = std::move(fixed);
    } else if (in_ok) {
      // MILP_INT_SLACK: x_in holds only through its integers' offsets (the rounded point breaks the linear rows or
      // bounds, which x_in meets): not a solution. Quadratic rows alone (quad_only) keep the old rule. =2: unless
      // the rounded point breaks them by no more than their rounding error, or a repair LP's point does at x_in's
      // objective (within 1e-6 of it; a worse one says the offsets bought objective); then x_in is taken. =3: x_in
      // meets the rows within their allowance only (in_abs false): taken so too; refused only for a row it needs the
      // allowance for (see above).
      const double rv = int_slack_ >= 2 && !quad_exempt ? acceptance_violation(x, 1) : kInf;
      const double old_margin = 1e-6 * std::max(1.0, std::abs(obj_in));
      bool by_repair = within_obj <= obj_in + old_margin;
      if (margin_on && by_repair && int_slack_ >= 2 && !quad_exempt && rv > kFeasTol) {
        // MILP_REPAIR_MARGIN (see there): the objective's rounding error, or the smaller of 1e-6 relative on T-0111's
        // scale and OPTIMAL's claim at x_in's objective, whichever is larger; within the old margin (this test runs
        // only on points that one takes).
        const double mag = std::max(obj_mag(x_in), within_mag);
        const double rounding =
            slack_k_ * static_cast<double>(obj_terms + 1) * std::numeric_limits<double>::epsilon() * mag;
        const double scale = std::min(std::abs(obj_in), std::abs(obj_in + p_.offset));
        const double margin = std::max(rounding, std::min(1e-6 * std::max(1.0, scale), claimed_tol(obj_in)));
        if (!(within_obj <= obj_in + margin)) {
          ++repair_margin_diff_;
          if (debug_repair_margin_) {
            std::lock_guard<std::mutex> lk(refused_mu_);
            std::fprintf(stderr,
                         "REPAIR-MARGIN %s obj %.17g repair %.17g diff %.6g old %.6g new %.6g (rounding %.3g) "
                         "offset %.17g viol %.6g\n",
                         repair_margin_ > 0 ? "refused" : "taken", obj_in + p_.offset, within_obj + p_.offset,
                         within_obj - obj_in, old_margin, margin, rounding, p_.offset, p_.max_violation(x));
          }
          if (repair_margin_ > 0) by_repair = false;
        }
      }
      if (debug_int_slack_ && int_slack_ >= 2 && !quad_exempt && (rv <= kFeasTol || within_obj < kInf)) {
        std::lock_guard<std::mutex> lk(refused_mu_);
        std::fprintf(stderr, "INTSLACK-WITHIN rounded %d repair %d obj_in %.17g obj_repair %.17g viol %.6g viol_in %.6g\n",
                     rv <= kFeasTol, by_repair, obj_in, within_obj, p_.max_violation(x), v_in);
      }
      if (int_slack_ >= 2 && !quad_exempt && (rv <= kFeasTol || by_repair)) {
        ++slack_resolved_;
        // MILP_ACCEPT_EXACT=4: x_in's rounded point breaks a row, the repair LP's does not.
        take_within = accept_rounded_ && rv > kFeasTol;
        if (slack_margin_ && rv <= kFeasTol) {
          // MILP_INT_SLACK_MARGIN (see there): the rounded point holds; taken where the offsets bought objective.
          ++g_slack_margin_points;
          const double gain = p_.objective(x) - p_.offset - obj_in;
          const double mag = std::max(obj_mag(x_in), obj_mag(x));
          const double rounding =
              slack_k_ * static_cast<double>(obj_terms + 1) * std::numeric_limits<double>::epsilon() * mag;
          const double scale = std::max(1.0, std::min(std::abs(obj_in), std::abs(obj_in + p_.offset)));
          if (gain > std::max(rounding, 1e-6 * scale)) {
            ++g_slack_margin_rounded;
            if (in_only) *in_only = 1;
            *obj = finish_point(x);
            return true;
          }
        }
      } else if (!in_abs && !breaks_allowance_row(x_in, x)) {
        if (in_only) *in_only = 0;
        return false;
      } else if (int_slack_ > 0 && !quad_exempt && opts_.refused_check && check_below < kInf &&
                 [&] { std::vector<double> y = x_in; return finish_point(y) >= check_below; }()) {
        // MILP_INT_SLACK_ORIG (T-0253): taken, x_in would come out at or above check_below, where the caller rejects
        // it whatever the check answers. No check (a cold LP over the problem before presolve), no refusal recorded:
        // the point is no better than the caller's incumbent or cutoff, so it cannot beat the search's answer.
        ++slack_orig_skipped_;
        return false;
      } else if (int_slack_ > 0 && !quad_exempt && refused_holds_original(x_in)) {
        // MILP_INT_SLACK_ORIG (T-0161): the rows before presolve hold the point with its integers rounded, at its
        // objective: the presolved rows lost it (an equation's tolerance substituted away). Taken as x_in, as with
        // MILP_INT_SLACK off. Postsolved, postsolve_result repairs it if it misses the original rows, and the
        // outermost solve_presolved rounds its integers (round_postsolved).
      } else if (int_slack_ > 0 && !quad_exempt) {
        ++slack_refused_;
        if (fold_ && (quad_only || p_.max_violation_resolved(x, slack_k_, kFeasTol) <= kFeasTol)) ++fold_refused_;
        if (debug_int_slack_) debug_refusal(x_in, x);
        {
          const double o = p_.objective(x_in);
          std::lock_guard<std::mutex> lk(refused_mu_);
          if (o < refused_obj_ || (o == refused_obj_ && x_in < refused_x_)) refused_obj_ = o, refused_x_ = x_in;
        }
        if (in_only) *in_only = 3;
        return false;
      }
      x = take_within ? std::move(within_x) : x_in;
      if (take_within && in_only) *in_only = 1;
    } else {
      return false;
    }
  } else if (!p_.implications.empty()) {
    // Implications held only within the tolerance (a column a hair from 0): re-solve the continuous
    // part with them enforced exactly, so that the tolerance does not buy objective.
    bool loose = false;
    for (const Implication& im : p_.implications) {
      loose = loose || (std::abs(x[im.z] - im.zval) < 0.5 && x[im.col] != 0.0);
    }
    std::vector<double> fixed;
    if (loose && solve_fixed_ints(x, p_.col_lb, p_.col_ub, 1e-9, kInf, fixed) == LpStatus::Optimal &&
        point_violation(fixed) <= kFeasTol) {
      x = std::move(fixed);
    }
  }
  std::vector<double> unfinished;
  if (opts_.answer_exact) unfinished = x;
  *obj = finish_point(x);
  if (opts_.answer_exact) {
    if (!holds_exactly(p_, x) && holds_exactly(p_, unfinished)) {  // finish_point's steps broke it
      x = std::move(unfinished);
      *obj = p_.objective(x) - p_.offset;
    }
    bool repaired = false;
    if (!made_exact(x, obj, &repaired)) {
      ++t_exact_refused;
      if (in_only) *in_only = 0;
      return false;
    }
    if (repaired && in_only) *in_only = 1;
  }
  return true;
}

bool Search::all_integers_fixed(const Worker& w) const {
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (p_.is_int[j] && w.lb[j] != w.ub[j]) return false;
  }
  return true;
}

bool Search::made_exact(std::vector<double>& x, double* obj, bool* repaired) const {
  if (holds_exactly(p_, x)) return true;
  std::vector<double> y = x;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (p_.is_int[j]) y[j] = std::round(y[j]);
  }
  if (holds_exactly(p_, y)) {  // only its integers were off
    x = std::move(y);
    *obj = p_.objective(x) - p_.offset;
    if (repaired) *repaired = true;
    return true;
  }
  AnswerRetryCounts n;
  n.points = 1;
  ExactRepairLimits lim;
  if (!clock_free()) lim.time_limit = params_.time_limit - timer_.elapsed();
  ExactRepair r = exact_repair(p_, x, p_.col_lb, p_.col_ub, lim);
  n.points_repaired = r.holds;
  count_answer_retry(n);
  log_.log(3, "  point %.10g does not hold in exact arithmetic (MILP_ANSWER_RETRY): %s%.10g\n",
           p_.display_sense * (*obj + p_.offset), r.holds ? "repaired to " : "not repaired; at best ",
           p_.display_sense * (r.holds ? r.objective : r.bound));
  if (!r.holds) return false;
  x = std::move(r.x);
  *obj = r.objective - p_.offset;
  if (repaired) *repaired = true;
  return true;
}

void Search::exact_leaf(Worker& w, const Node& node, const std::vector<double>& x, double bound) {
  ExactRepairLimits lim;
  if (!clock_free()) lim.time_limit = params_.time_limit - timer_.elapsed();
  const ExactRepair r = exact_repair(p_, x, w.lb, w.ub, lim);
  AnswerRetryCounts n;
  n.leaves = 1;
  const double held = std::max(bound, r.bound - p_.offset);  // of every point of the node
  bool closed = r.infeasible || held >= cutoff(w);
  if (!closed && r.holds) {
    try_incumbent(w, r.x, "LP");
    const double z = r.objective - p_.offset, tol = 1e-6 * std::max(1.0, std::abs(r.objective));
    closed = held >= cutoff(w) || (z <= held + tol && cutoff(w) <= z + tol);  // it is the incumbent, or one as good
  }
  if (closed) {
    count_answer_retry(n);
    return;
  }
  numerical_ = true;
  {
    std::lock_guard<std::mutex> lk(stop_mu_);
    lost_bound_ = std::min(lost_bound_, held);
  }
  log_.log(2, "  node %lld: no point with these integers is shown to attain their bound %.10g; dropped at it "
           "(MILP_ANSWER_RETRY)\n", node.id, p_.display_sense * (held + p_.offset));
}

double Search::finish_point(std::vector<double>& x) const {
  static const bool no_oneopt = std::getenv("MILP_NO_ONEOPT") || std::getenv("MILP_NO_LOCALSEARCH");
  // MILP_OA_EXACT: eta is f(x) here and after every step below. one_opt knows the epigraph row by its tangents only
  // and lowers eta onto them, up to 1e-6 of |eta| below f(x): the incumbent was then better than its own point
  // (T-0788: 0.4999965 for 0.5000135 at the gap 1e-6), and the search closed on it.
  // MILP_SPATIAL_GAP: the products likewise (MipProblem::exact_products).
  const bool products = p_.set_products(x);
  const bool exact = p_.set_epigraph(x) || products;
  if (!no_oneopt) {
    std::vector<double> y = x;
    if (one_opt(p_, y)) {
      p_.set_epigraph(y);
      p_.set_products(y);
      if (point_violation(y) <= 1e-6 && (!exact || p_.objective(y) < p_.objective(x))) x = std::move(y);
    }
  }
  // A continuous column a rounding error away from the bound its cost prefers goes onto that bound, if the
  // point stays feasible (MILP_INC_SNAP=0: off; one_opt above does not move it: an equation holds it). cbs-cta: the
  // first good point had the objective 1.1e-8, from five columns between 4e-16 and 2e-11 with costs up to 928,
  // against a bound of exactly 0, and the search went on for seconds until a point with an exact zero came.
  static const bool snap = knob("MILP_INC_SNAP", 1) > 0;
  if (snap) {
    std::vector<double> y;
    for (Index j = 0; j < p_.num_cols(); ++j) {
      const double c = p_.cost[j];
      if (c == 0.0 || p_.is_int[j]) continue;
      const double b = c > 0.0 ? p_.col_lb[j] : p_.col_ub[j];
      if (x[j] == b || !is_finite(b) || std::abs(x[j] - b) > 1e-9 * std::max(1.0, std::abs(b))) continue;
      if (y.empty()) y = x;
      y[j] = b;
    }
    if (!y.empty()) p_.set_epigraph(y), p_.set_products(y);
    if (!y.empty() && point_violation(y) <= std::max(1e-9, point_violation(x))) x = std::move(y);
  }
  return p_.objective(x) - p_.offset;
}

double Search::own_objective(const std::vector<double>& x) const {
  ExactSum s(0.0);
  for (Index j = 0; j < p_.num_cols(); ++j) s.add_product(p_.cost[j], x[static_cast<size_t>(j)]);
  return s.value();
}

bool Search::try_incumbent(Worker& w, const std::vector<double>& x_in, const char* source, bool own) {
  if (!w.det) return try_incumbent(x_in, source, kInf, &w, own, own);
  std::vector<double> x;
  double obj;
  const double below = std::min(w.incumbent, external_cutoff_);
  if (!verified_point(x_in, x, &obj, below, below, nullptr, kInf, below)) return false;
  if (own) obj = own_objective(x);
  if (obj >= w.incumbent || obj >= external_cutoff_) return false;
  if (!below_bound_resolve(x, obj, source, &w)) return false;  // refused at the repair stop
  if (opts_.answer_exact && !made_exact(x, &obj, nullptr)) return false;  // it may have replaced x
  if (obj >= w.incumbent || obj >= external_cutoff_) return false;
  if (refuse_beyond_limits(x, obj, source)) return false;
  w.incumbent = obj;
  w.cutoff = std::min(w.cutoff, prune_threshold(obj));
  w.inc_x = x;
  w.inc_version = -1;  // differs from the global incumbent until the next round
  w.found.push_back({obj, std::move(x), source, own});
  count_win(source);
  return true;
}

bool Search::try_incumbent(const std::vector<double>& x_in, const char* source, double repair_deadline,
                           const Worker* node, bool again, bool own) {
  std::vector<double> x;
  double obj;
  const double below = std::min(incumbent_.load(), external_cutoff_);
  if (!verified_point(x_in, x, &obj, below, below, nullptr, repair_deadline, below)) return false;
  if (own) obj = own_objective(x);
  std::vector<double> reported;
  const double tree_lb = obj < incumbent_.load() ? contra_tree_bound() : -kInf;  // before the point is taken
  const double terms = contra_fix_ && is_finite(tree_lb) ? contra_terms(x) : 0.0;  // x moves into inc_x_ below
  for (;;) {
    // MILP_INC_BELOW_BOUND: checked against the proven bound, and again when that rose before the point was taken
    // (the root's LP on the main thread; both under inc_mu_): its cutoff reaches no reduction unchecked.
    const double proven = below_bound_ ? below_proven() : -kInf;
    if (below_bound_ && obj < incumbent_.load()) {
      if (!below_bound_resolve(x, obj, source, node)) return false;
      if (opts_.answer_exact && !made_exact(x, &obj, nullptr)) return false;  // it may have replaced x
    }
    std::lock_guard<std::mutex> lk(inc_mu_);
    if (below_bound_ && below_proven() > proven) continue;
    if (!accept_incumbent(x, obj, source, again)) return false;
    if (opts_.on_incumbent) reported = inc_x_;
    break;
  }
  if (contradicts(obj, tree_lb)) {
    log_.log(++contra_tree_ <= 5 ? 1 : 2, "Incumbent %.12g (%s) beyond the tree's proven bound %.12g by %.3g\n",
             p_.display_sense * (obj + p_.offset), source, p_.display_sense * (tree_lb + p_.offset), tree_lb - obj);
    if (contra_fix_ && contradicts_far(obj, tree_lb, terms)) ++contra_tree_far_;  // MILP_ROOT_CONTRADICT: count only
  }
  if (opts_.on_incumbent) {
    // Lower bound: the open nodes' (the root bound before the tree exists or while it is empty).
    // Deterministic mode: the bound after the last merge; the pool alone misses the nodes of the
    // round being merged (taken out of the pool, their children not pushed yet).
    // Subtrees dropped for numerical reasons still limit it.
    double plb = det_running_.load() ? det_lb_ : pool_ ? pool_->lower_bound() : kInf;
    {
      std::lock_guard<std::mutex> lk(stop_mu_);
      plb = std::min(plb, lost_bound_);
    }
    plb = std::min(plb, refused_lp_bound_.load());  // nodes closed by a refused point (MILP_INC_FINITE)
    const double rb = root_bound_.load();
    const double lb = std::max(is_finite(plb) ? std::max(plb, rb) : rb, trivial_lb_);
    opts_.on_incumbent(reported, std::min(lb, obj) + p_.offset);
    if (lns_end_stop()) end_gap_check();
    return true;
  }
  if (lns_end_stop()) end_gap_check();  // outside inc_mu_ (the pool's lock, as in the branch above)
  return true;
}

// The root LP ended infeasible. Counts as a verdict on the problem only where the LP has the problem's own column
// bounds: after reductions made against an incumbent's cutoff (note_root_lp_bound) it says that no better point exists.
void Search::note_root_infeasible(const DualSimplex& lp) {
  if (!contra_on() || root_infeasible_.load() != 0 || opts_.restarts_done + opts_.tree_restarts_done > 0) return;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (lp.col_lower(j) > p_.col_lb[j] || lp.col_upper(j) < p_.col_ub[j]) return;
  }
  root_infeasible_ = lp.farkas_within_tol() ? 2 : 1;
  log_.log(2, "  root LP infeasible over the problem's own bounds%s\n",
           lp.farkas_within_tol() ? " (only within the primal tolerance)" : "");
}

// The value no point can be below by what the tree has proved: the least bound of the open nodes and of the subtrees
// given up, and the cutoff (a pruned node may hold points above it). The bound is read first: the cutoff only falls,
// so one read later is at or below every cutoff the closed nodes were pruned with. A root proven infeasible closes the
// tree by itself; its incumbents count as that (count_contradictions), not here.
double Search::contra_tree_bound() {
  if (!contra_on() || !tree_bound_on_.load() || root_infeasible_.load() != 0 || !pool_) return -kInf;
  double b = det_running_.load() ? det_lb_ : pool_->lower_bound();
  {
    std::lock_guard<std::mutex> lk(stop_mu_);
    b = std::min(b, lost_bound_);
  }
  b = std::min({b, refused_lp_bound_.load(), below_lp_bound_.load(), cutoff_.load(), external_cutoff_});
  return is_finite(b) ? b : -kInf;
}

Search::SoftGridBound Search::soft_grid_raise(double b) const {
  SoftGridBound g;
  if (!is_finite(b)) return g;
  g.lower = std::nextafter(b + p_.offset, -kInf);
  const double cut = cutoff_.load();
  const double scale = std::max({std::abs(b), std::abs(g.lower), is_finite(cut) ? std::abs(cut) : 0.0});
  const SoftGridCertificate::Raise r = opts_.soft_grid.use->cert->raise(g.lower, SoftGridCertificate::trust(scale));
  if (r.ok && r.value > g.lower) g.value = r.value, g.k0 = r.k0;
  return g;
}

// The bound is contra_tree_bound's: the open nodes (queued, held by a worker, deferred to a merge), every subtree given
// up or closed on a refused or replaced point, and the cutoff the others were pruned with. No certificate after a node
// LP failed numerically, after an incumbent was dropped (its lower cutoff may have pruned) or on a ray.
bool Search::soft_grid_closes() {
  if (!opts_.soft_grid || stop_.load() || solved_.load() || gdead_.load()) return false;
  const double inc = incumbent_.load();
  if (!is_finite(inc)) return false;
  SoftGridUse& use = *opts_.soft_grid.use;
  const auto t0 = std::chrono::steady_clock::now();
  ++use.calls;
  auto done = [&](std::atomic<long long>& count, bool closes = false) {
    ++count;
    use.ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return closes;
  };
  if (numerical_.load() || below_demoted_.load() > 0 || root_unbounded_.load()) return done(use.no_bound);
  const SoftGridBound g = soft_grid_raise(contra_tree_bound());
  if (g.lower == -kInf) return done(use.no_bound);
  const double obj = inc + p_.offset;
  if (g.value > obj) return done(use.contradicts);
  // Also by the search's own rule, which run() applies to the answer (there the bound is without the offset).
  if (!soft_grid_gap_closed(obj, g.value, params_.mip_abs_gap, params_.mip_rel_gap) ||
      !gap_closed_at(std::nextafter(g.value - p_.offset, -kInf), inc)) {
    return done(use.below);
  }
  // The incumbent, once for each: the same point as inc or a better one that came since.
  SoftGridPoint pt;
  {
    std::lock_guard<std::mutex> lk(soft_grid_mu_);
    std::vector<double> x;
    bool changed = false;
    {
      std::lock_guard<std::mutex> ilk(inc_mu_);
      changed = soft_grid_version_ != inc_version_;
      if (changed) x = inc_x_, soft_grid_version_ = inc_version_;
    }
    if (changed) {
      ++use.points;
      soft_grid_point_ = x.empty() ? SoftGridPoint{} : opts_.soft_grid.check(x);
    }
    pt = soft_grid_point_;
  }
  if (!pt.ok) return done(use.point_refused);
  if (g.value > pt.objective) return done(use.contradicts);
  if (!soft_grid_gap_closed(pt.objective, g.value, params_.mip_abs_gap, params_.mip_rel_gap)) return done(use.below);
  {
    std::lock_guard<std::mutex> lk(use.mu);
    if (!use.first) {
      use.first = true;
      use.first_nodes = nodes_.load();
      use.first_lower = g.lower, use.first_value = g.value, use.first_k0 = g.k0, use.first_objective = pt.objective;
      log_.log(1, "Soft grid: the bound %.12g is %.12g by the certificate (k0 %.0f, E %.4g), the gap to the checked point "
               "%.12g closed at %lld nodes, %.2fs (MILP_SOFT_GRID=%d: the search %s)\n", g.lower, g.value, g.k0,
               use.cert->allowance(), pt.objective, static_cast<long long>(nodes_.load()), timer_.elapsed(), use.mode,
               use.mode >= 2 ? "ends" : "goes on");
    }
  }
  if (use.mode < 2) return done(use.closes);
  soft_grid_stop_ = true;
  return done(use.closes, true);
}

// At the end of a main search: its incumbent (inc, without the offset) against what the search proved. The incumbent
// is at its lowest and the proven bound at its highest here, so one test covers every closure before.
void Search::count_contradictions(const MipResult& res, double inc) {
  if (!contra_on()) return;
  ++g_contra_searches;
  if (!res.has_solution) return;
  const bool infeasible = root_infeasible_.load() != 0, tree = contra_tree_.load() > 0;
  const double lb = below_on() ? below_proven() : -kInf;
  const bool root = contradicts(inc, lb);
  if (!infeasible && !tree && !root) return;
  g_contra_root += root;
  g_contra_tree += tree;
  g_contra_infeasible += infeasible;
  g_contra_within += root_infeasible_.load() == 2;
  const bool optimal = res.status == Status::Optimal && !res.restart;
  g_contra_optimal += optimal;
  if (root) {
    log_.log(1, "Incumbent %.12g beyond the proven bound %.12g by %.3g (the search ends %s)\n",
             p_.display_sense * (inc + p_.offset), p_.display_sense * (lb + p_.offset), lb - inc,
             res.restart ? "in a restart" : to_string(res.status));
  }
  if (infeasible) {
    log_.log(1, "Incumbent %.12g although the root LP was proven infeasible%s (the search ends %s)\n",
             p_.display_sense * (inc + p_.offset),
             root_infeasible_.load() == 2 ? " (only within the primal tolerance)" : "", to_string(res.status));
  }
}

// MILP_ROOT_CONTRADICT (T-0589, on since T-0659): at the end of a main search that would answer OPTIMAL with the incumbent inc
// (without the offset). A contradiction: the root LP over the problem's own bounds was proven infeasible, or the
// incumbent is below the bound proven for the whole problem, or a point was taken below the tree's bound, by more
// than contradicts_far's margin. Then no OPTIMAL: first the rays between the incumbents (from each of the pool's
// three newest earlier points to the incumbent, whatever the move: spatial_ray_test), then the root LP re-solved by
// the primal simplex from the incumbent (contra_resolve), its ray tried from the incumbent. Every ray is proven by
// improving_ray against the problem's own rows and bounds; without one the answer is NUMERIC with the incumbent.
int Search::contra_decide(double inc) {
  const Index n = p_.num_cols();
  const bool infeasible = root_infeasible_.load() != 0;
  const double lb = below_on() ? below_proven() : -kInf;
  const bool bound = contradicts_far(inc, lb, contra_terms(inc_x_)), tree = contra_tree_far_.load() > 0;
  if ((!infeasible && !bound && !tree) || static_cast<Index>(inc_x_.size()) != n) return 0;
  log_.log(1, "Incumbent %.12g although %s (MILP_ROOT_CONTRADICT): no OPTIMAL; testing for an improving ray\n",
           p_.display_sense * (inc + p_.offset),
           infeasible ? "the root LP was proven infeasible"
           : bound    ? "the bound proven for the problem is beyond it"
                      : "a point was taken beyond the tree's bound");
  if (static_cast<Index>(ray_derived_.size()) != n) {
    ray_derived_.assign(static_cast<size_t>(n), 0);
    for (const Bilinear& b : p_.bilinear) ray_derived_[b.w] = 1;
    for (const QuadRow& q : p_.quad_rows) {
      if (q.epigraph >= 0) ray_derived_[q.epigraph] = 1;
    }
  }
  int tested = 0;
  for (const auto& e : sol_pool_) {
    if (!(e.first > inc)) continue;  // the incumbent itself
    if (++tested > 3) break;
    spatial_ray_test(inc_x_, inc, e.first, &e.second, true, "MILP_ROOT_CONTRADICT");
    if (root_unbounded_.load()) {
      ++g_contra_unb_inc;
      return 1;
    }
  }
  std::vector<double> d;
  const LpStatus st = contra_resolve(d);
  if (st == LpStatus::Unbounded && !d.empty() && improving_ray(p_, inc_x_, d)) {
    Index cols = 0;
    for (const double v : d) cols += v != 0.0;
    log_.log(1, "Improving ray from the incumbent %.10g along %d column%s of the re-solved root LP "
             "(MILP_ROOT_CONTRADICT): unbounded (%.2fs)\n", p_.display_sense * (inc + p_.offset),
             static_cast<int>(cols), cols == 1 ? "" : "s", timer_.elapsed());
    ray_found_ = true;
    root_unbounded_ = true;
    return 1;
  }
  log_.log(1, "The root LP re-solved from the incumbent (MILP_ROOT_CONTRADICT): %s%s; status NUMERIC\n",
           to_string(st), st != LpStatus::Unbounded ? "" : d.empty() ? " (no integral ray)" : " (its ray not proven)");
  return st == LpStatus::Optimal ? 3 : 2;
}

// The root LP (the problem's rows and column bounds, the integers continuous) from a basis at the incumbent
// (crossover, no duals), by the primal simplex first (LpOptions::primal_first). The sides are widened by twice the
// incumbent's largest violation of a row or bound, so that the point is feasible there: a ray does not depend on the
// sides, and improving_ray proves it against the problem's own. Unbounded: d is the LP's ray (primal_ray), scaled so
// that its integer columns are integral (empty if no multiple k / min |d_int| with k <= 12 makes them so).
LpStatus Search::contra_resolve(std::vector<double>& d) {
  d.clear();
  const Index n = p_.num_cols(), m = p_.num_rows();
  const std::vector<double>& x = inc_x_;
  std::vector<double> act(static_cast<size_t>(m), 0.0);
  for (Index j = 0; j < n; ++j) {
    for (Index k = p_.A.begin(j); k < p_.A.end(j); ++k) act[p_.A.index[k]] += p_.A.value[k] * x[j];
  }
  double viol = 0.0;
  for (Index i = 0; i < m; ++i) viol = std::max({viol, p_.row_lb[i] - act[i], act[i] - p_.row_ub[i]});
  for (Index j = 0; j < n; ++j) viol = std::max({viol, p_.col_lb[j] - x[j], x[j] - p_.col_ub[j]});
  std::vector<double> clb = p_.col_lb, cub = p_.col_ub, rlb = p_.row_lb, rub = p_.row_ub;
  if (viol > 0.0) {
    for (double& v : clb) v -= 2.0 * viol;  // infinite sides stay infinite
    for (double& v : cub) v += 2.0 * viol;
    for (double& v : rlb) v -= 2.0 * viol;
    for (double& v : rub) v += 2.0 * viol;
  }
  const double left = std::max(0.0, params_.time_limit - timer_.elapsed());
  const double cap = clock_free() ? left : std::min(left, 10.0);
  DeadlineScope deadline(cap);
  const Basis b = crossover(p_.A, p_.cost, clb, cub, rlb, rub, x, {}, nullptr, nullptr);
  if (b.empty() || interrupted_or_expired()) return LpStatus::TimeLimit;
  DualSimplex lp;
  lp.load(p_.A, p_.cost, clb, cub, rlb, rub);
  lp.set_objective_offset(p_.offset);
  lp.set_basis(b);
  LpOptions o;
  o.tol = params_.tol;
  o.perturb = false;
  o.primal_first = true;
  o.iteration_limit = 20000 + 2 * static_cast<long long>(m + n);
  o.time_limit = cap;
  const LpStatus st = lp.solve(o);
  if (st != LpStatus::Unbounded || !lp.primal_ray(d)) {
    d.clear();
    return st;
  }
  double dmin = kInf;
  for (Index j = 0; j < n; ++j) {
    if (p_.is_int[j] && d[j] != 0.0) dmin = std::min(dmin, std::abs(d[j]));
  }
  if (!is_finite(dmin)) return st;  // no integer column moves
  for (int k = 1; k <= 12; ++k) {
    const double s = k / dmin;
    bool ok = true;
    for (Index j = 0; j < n && ok; ++j) {
      const double v = d[j] * s;
      ok = !p_.is_int[j] || std::abs(v - std::round(v)) <= 1e-9 * std::max(1.0, std::abs(v));
    }
    if (!ok) continue;
    for (Index j = 0; j < n; ++j) d[j] = p_.is_int[j] ? std::round(d[j] * s) : d[j] * s;
    return st;
  }
  d.clear();
  return st;
}

bool Search::accept_incumbent(std::vector<double>& x, double obj, const char* source, bool again) {
  if (ray_found_) return false;  // the ray's start stays the answer (deterministic mode merges a round's points)
  if (obj >= incumbent_.load() || obj >= external_cutoff_) return false;
  if (refuse_beyond_limits(x, obj, source)) return false;
  const double prev_obj = incumbent_.load();
  incumbent_.store(obj);
  ++inc_version_;
  cutoff_.store(prune_threshold(obj));
  if (root_rc_ready_) root_rc_fixing(cutoff_.load());
  if (opts_.shared) {
    std::lock_guard<std::mutex> slk(opts_.shared->mu);
    if (obj + p_.offset < opts_.shared->value.load()) {
      opts_.shared->value.store(obj + p_.offset);
      opts_.shared->x = x;  // the new point (inc_x_ still holds the previous one here)
    }
  }
  sol_pool_.emplace(sol_pool_.begin(), obj, x);
  if (sol_pool_.size() > kSolPool) {
    if (polish_pool_ && opts_.sub_mip_heuristics) {  // the searches that polish
      std::vector<double>& out = sol_pool_.back().second;
      if (p_.max_violation(out) <= kPolished && p_.max_violation_exact(out, 0.0) <= kPolished) exact_x_ = std::move(out);
    }
    sol_pool_.pop_back();
  }
  ++sol_pool_version_;
  if (ray_on_) spatial_ray_test(x, obj, prev_obj);
  inc_x_ = std::move(x);
  count_win(source);
  log_.log(2, "  new incumbent %.10g (%s) at %.2fs\n", p_.display_sense * (obj + p_.offset), source, timer_.elapsed());
  if (debug_root_ && !debug_sol_.empty()) {
    // How far the new point is from the debug point: integer columns that differ (what a local-branching
    // ball around it would need), and those among them that differ by more than 1.
    Index diff = 0, far = 0;
    for (Index j = 0; j < p_.num_cols(); ++j) {
      if (!p_.is_int[j]) continue;
      const double d = std::abs(inc_x_[j] - debug_sol_[j]);
      diff += d > 0.5;
      far += d > 1.5;
    }
    log_.log(0, "DEBUG-SOL: incumbent %.10g (%s) at %.2fs differs from the optimum in %d integer columns (%d by more than 1)\n",
             p_.display_sense * (obj + p_.offset), source, timer_.elapsed(), diff, far);
  }
  if (opts_.on_trace) opts_.on_trace(p_.display_sense * (obj + p_.offset), source, timer_.elapsed());
  // MILP_ROOT_GAP_STOP (default 1; 0: off): opportunistic mode, an incumbent at the root LP bound ends the search
  // at once, also while root heuristics still run (triptim1: after the vector-length dive found the optimum, the
  // coefficient dive ran on for 3.3 s to its 25 s cap). Deterministic mode: the root node's own test.
  static const bool root_gap_stop = knob("MILP_ROOT_GAP_STOP", 1) > 0;
  if (gap_closed_at(trivial_lb_, obj)) trivial_solved(obj);
  else if (root_gap_stop && !params_.deterministic && gap_closed_at(root_bound_.load(), obj)) trivial_solved(obj, true);
  // A point offered again after a drop (again): the dropped incumbent or an earlier one, counted when it came.
  if (!again && opts_.solution_limit > 0 && ++solutions_ >= opts_.solution_limit) {
    sol_limit_hit_ = true;  // reported as Interrupted (search())
    stop_ = true;
  }
  return true;
}

void Search::trivial_solved(double obj, bool root) {
  if (solved_.exchange(true)) return;
  const double bound = root ? root_bound_.load() : trivial_lb_;
  log_.log(1, "Incumbent %.10g meets the %s %.10g: optimal (%.2fs)\n", p_.display_sense * (obj + p_.offset),
           root ? "root LP bound" : "trivial objective bound", p_.display_sense * (bound + p_.offset), timer_.elapsed());
  stop_ = true;
  if (!params_.deterministic) {
    fj_stop_ = true;
    solved_stop_ = true;
  }
}

void Search::spatial_ray_test(const std::vector<double>& x, double obj, double prev_obj,
                              const std::vector<double>* prev, bool force, const char* why) {
  const Index n = p_.num_cols();
  const std::vector<double>& px = prev ? *prev : inc_x_;
  if (root_unbounded_.load() || !is_finite(prev_obj) || static_cast<Index>(px.size()) != n ||
      static_cast<Index>(x.size()) != n || static_cast<Index>(ray_derived_.size()) != n) {
    return;
  }
  // The columns that moved from the previous incumbent in a direction their bounds leave open (integers by their
  // rounded values), and how far relative to their previous value.
  std::vector<double> delta(static_cast<size_t>(n), 0.0);
  std::vector<std::pair<double, Index>> moved;
  double dmax = 0.0;
  for (Index j = 0; j < n; ++j) {
    if (ray_derived_[j]) continue;
    const double dj = p_.is_int[j] ? std::round(x[j]) - std::round(px[j]) : x[j] - px[j];
    if (!std::isfinite(dj) || dj == 0.0 || (dj > 0.0 ? p_.col_ub[j] < kInf : p_.col_lb[j] > -kInf)) continue;
    delta[j] = dj;
    dmax = std::max(dmax, std::abs(dj));
    moved.emplace_back(std::abs(dj) / std::max(1.0, std::abs(px[j])), j);
  }
  if (moved.empty()) return;
  std::sort(moved.begin(), moved.end(),
            [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
  const bool big = obj < prev_obj - 0.5 * std::max(1.0, std::abs(prev_obj));
  if (!force && !big && !(moved[0].first >= 0.5)) return;
  ++ray_tests_;
  // Directions: the move on those columns (values below 1e-9 of the largest dropped; scaled to 1 at most unless an
  // integer moved), then each of the (at most 3) columns that moved most on its own.
  std::vector<std::vector<double>> dirs;
  Index single = -1;
  {
    std::vector<double> d(static_cast<size_t>(n), 0.0);
    bool ints = false;
    Index nz = 0;
    for (Index j = 0; j < n; ++j) {
      if (delta[j] == 0.0 || (!p_.is_int[j] && std::abs(delta[j]) < 1e-9 * dmax)) continue;
      d[j] = delta[j];
      ints = ints || p_.is_int[j];
      single = nz++ == 0 ? j : -1;
    }
    if (!ints) {
      for (double& v : d) v /= dmax;
    }
    dirs.push_back(std::move(d));
  }
  for (size_t k = 0; k < moved.size() && k < 3 && moved[k].first >= 1e-6; ++k) {
    const Index j = moved[k].second;
    if (j == single) continue;
    std::vector<double> d(static_cast<size_t>(n), 0.0);
    d[j] = delta[j] > 0.0 ? 1.0 : -1.0;
    dirs.push_back(std::move(d));
  }
  for (const std::vector<double>& d : dirs) {
    ++ray_dirs_;
    if (!improving_ray(p_, x, d)) continue;
    Index cols = 0;
    for (const double v : d) cols += v != 0.0;
    log_.log(1, "Improving ray from the incumbent %.10g along %d column%s (%s): unbounded (%.2fs)\n",
             p_.display_sense * (obj + p_.offset), static_cast<int>(cols), cols == 1 ? "" : "s", why,
             timer_.elapsed());
    ray_found_ = true;
    root_unbounded_ = true;
    stop_ = true;
    return;
  }
}

void Search::maybe_log(bool force, double now) {
  if (log_.verbosity() < 1) return;
  // Not due yet (nearly every call: each worker asks after each node): no lock.
  const double t = now >= 0.0 ? now : timer_.elapsed();
  if (!force && t - last_log_.load(std::memory_order_relaxed) < 2.0) return;
  std::lock_guard<std::mutex> lk(log_mu_);
  if (!force && t - last_log_.load(std::memory_order_relaxed) < 2.0) return;
  last_log_ = t;
  double lb = std::max(std::min(pool_->lower_bound(), incumbent_.load()), trivial_lb_);
  lb = objint_ceil(lb, incumbent_.load());
  const double inc = incumbent_.load();
  const double gap = is_finite(inc) ? std::abs(inc - lb) / std::max(std::abs(inc + p_.offset), 1e-10) * 100.0 : kInf;
  log_.log(1, "%10lld nodes %8zu open  bound %14.8g  best %14.8g  gap %7.3f%%  %7.1fs\n", nodes_.load(),
           pool_->size(), p_.display_sense * (lb + p_.offset), p_.display_sense * (inc + p_.offset), gap, t);
  static const bool trace = knob("MILP_POOL_TRACE", 0.0) > 0.0;
  if (trace && use_pool_) {
    // Since the last line, per pool-mode node: LP rows (pool rows), first-solve and cut-round LP iterations,
    // pool rows added / removed, and the node time split (ms per node).
    TraceSnap s{popped_n_.load() + plunged_n_.load(), prow_sum_.load(), lprows_sum_.load(), node_it_total_.load(),
                pool_it_total_.load(), ncp_added_.load(), ncp_removed_.load(), sep_ns_.load(), scan_ns_.load(),
                cutlp_ns_.load(), nodelp_ns_.load()};
    const TraceSnap& o = trace_last_;
    const double k = static_cast<double>(std::max(1LL, s.n - o.n));
    size_t live = 0;
    {
      std::lock_guard<std::mutex> lk2(ncp_mu_);
      live = ncp_live_;
    }
    log_.log(2, "  pool trace: %lld nodes, %.0f LP rows (%.0f pool), %.1f + %.1f LP it/node, +%.1f -%.1f pool rows/node,"
             " ms/node: LP %.3f, cut LPs %.3f, separation %.3f, pool scan %.3f; pool %zu cuts\n",
             s.n - o.n, (s.rows - o.rows) / k, (s.prow - o.prow) / k, (s.it - o.it) / k, (s.cit - o.cit) / k,
             (s.add - o.add) / k, (s.rem - o.rem) / k, 1e-6 * (s.nodelp - o.nodelp) / k, 1e-6 * (s.cutlp - o.cutlp) / k,
             1e-6 * (s.sep - o.sep) / k, 1e-6 * (s.scan - o.scan) / k, live);
    trace_last_ = s;
  }
  if (log_.verbosity() >= 2 && (force || t - last_mem_log_ >= 10.0)) {
    last_mem_log_ = t;
    log_memory();
  }
}

// Verbosity 2: where the search memory goes (resident size vs. the open-node estimate, what the
// queued nodes hold, the node cut pool and the conflict log).
void Search::log_memory() {
  const NodePool::Breakdown b = pool_->breakdown();
  long long cut_live = 0, cut_nnz = 0;
  {
    std::lock_guard<std::mutex> lk(ncp_mu_);
    cut_live = static_cast<long long>(ncp_live_);
    cut_nnz = ncp_nnz_;
  }
  size_t conf = 0;
  {
    std::lock_guard<std::mutex> lk(conf_mu_);
    conf = conf_log_.size();
  }
  const double mb = 1.0 / 1048576.0;
  const double per = b.nodes ? 1.0 / static_cast<double>(b.nodes) : 0.0;
  log_.log(2, "  memory: resident %.0f MB (at tree start %.0f), tree %.0f MB (state %d, allocated %.0f MB) = queue %.0f"
              " (allocated %.0f) + bases %.0f + paths %.0f + held cuts %.0f; open %zu (depth %.0f, %.0f B per node: queue %.0f,"
              " bases %.0f, paths %.0f): %lld with a basis (%lld sparse, %.1f pool rows), %lld with groups (%.0f MB);"
              " drain k %d; pool %lld cuts / %lld nnz; conflict log %zu; %d integers fixed globally\n",
           resident_bytes() * mb, base_rss_ * mb, tree_bytes() * mb, mem_state_.load(), tree_alloc_bytes() * mb,
           pool_->bytes() * mb, pool_->alloc_bytes() * mb, basis_bytes_.load() * mb, path_bytes_.load() * mb,
           12.0 * ncp_held_nnz_.load() * mb, b.nodes, b.depth, tree_bytes() * per, pool_->bytes() * per,
           basis_bytes_.load() * per, path_bytes_.load() * per, b.with_basis, b.sparse_bases,
           b.with_basis ? static_cast<double>(b.pool_rows) / b.with_basis : 0.0, b.groups, b.group_bytes * mb,
           pool_->drain_ratio(), cut_live, cut_nnz, conf, static_cast<int>(count_global_fixed()));
  if (memcount_) {
    log_.log(2, "  memory: counted heap %.0f MB (sub-MIP jobs entered %.0f MB), resident %.0f MB\n",
             counted_heap() * mb, det_jobs_heap_ * mb, resident_bytes() * mb);
  }
}

void Search::memory_control(bool det, double now_in) {
  const long long limit = mem_limit_bytes();
  const long long base = det ? 0 : base_rss_;
  const double now = det ? 0.0 : now_in >= 0.0 ? now_in : timer_.elapsed();
  long long rss = det ? 0 : checked_rss(now);
  // The allocator keeps freed memory (old slot / key arrays, freed bases) resident for reuse; hand
  // it back to the OS before it counts against the limit (at most every 2 s), and after the queue
  // compacted under memory pressure.
  const bool compacted = pool_->take_compacted();
  if (compacted || (!det && rss >= limit / 20 * 16 && now - mem_relief_t_.load() >= 2.0)) {
    if (!det) mem_relief_t_ = now;
    release_free_memory();
    if (!det) {
      rss_checked_ = -1.0;
      rss = checked_rss();
    }
  }
  int state = mem_state_.load();
  // Under memory pressure (and in a large queue) drop the queued nodes the cutoff has pruned since
  // the last purge (at most every 2 s; deterministic mode: at the barriers, in memory states only).
  const double co = cutoff_.load();
  if (co < purge_cutoff_.load() && (state >= 1 || (!det && pool_->approx_size() > 1000000)) &&
      (det || now - purge_t_.load() >= 2.0)) {
    std::unique_lock<std::mutex> lk(mem_mu_, std::try_to_lock);
    if (lk.owns_lock() && co < purge_cutoff_.load()) {
      purge_cutoff_ = co;
      purge_t_ = now;
      const size_t before = pool_->approx_size();
      const long long removed = pool_->purge(co);
      mem_purged_ += removed;
      if (removed > 0) {
        log_.log(2, "  memory: purged %lld of %zu queued nodes at the cutoff %.10g (%.1fs)\n", removed, before,
                 p_.display_sense * (co + p_.offset), timer_.elapsed());
      }
    }
  }
  // used: what the open nodes use; alloc: incl. the queue's free slots and spare capacity (the
  // hard stop applies to it), which counts like the resident size: drain from 85%, exit below 80%.
  long long used = tree_bytes() + base;
  const long long alloc = tree_alloc_bytes() + base;
  if (alloc - base > mem_peak_.load()) mem_peak_ = alloc - base;  // statistics (racy maximum)
  const long long big = std::max(alloc, rss);
  int want = used >= limit / 20 * 15 || big >= limit / 20 * 17 ? 2 : used >= limit / 20 * 12 ? 1 : 0;
  if (state == 2 && want < 2) {
    // Leaving drain mode brings the estimate heap back: exit only if that stays below 70% / 80%.
    const long long grow = pool_->exit_growth();
    if (used + grow >= limit / 20 * 14 || alloc + grow >= limit / 20 * 16 || rss >= limit / 20 * 15) want = 2;
  }
  // Bytes to free: down to 65% of the limit used, 75% allocated / resident.
  const long long excess = std::max(used >= limit / 20 * 15 ? used - limit / 20 * 13 : 0,
                                    big >= limit / 20 * 17 ? big - limit / 20 * 15 : 0);
  const bool strip = want == 2 && excess > 0 && basis_bytes_.load() > limit / 100 && (det || now - mem_strip_t_.load() >= 1.0);
  // Close to the hard stop (85% used, 90% allocated or resident): drain pops all deepest.
  const bool deep_only = want == 2 && (used >= limit / 20 * 17 || big >= limit / 20 * 18);
  if (want == state && !strip && deep_only == pool_->deep_only()) {
    if (det) det_tree_bytes_ = tree_bytes();
    return;
  }
  std::lock_guard<std::mutex> lk(mem_mu_);
  if (deep_only != pool_->deep_only()) pool_->set_deep_only(deep_only);
  if (strip) {
    // Free warm-start bases of queued nodes (shallowest first).
    mem_strip_t_ = now;
    const long long target = tree_bytes() - excess;
    const long long dropped = pool_->strip_bases([&] { return tree_bytes() <= target; });
    mem_stripped_ += dropped;
    const long long after = tree_bytes() + base;
    log_.log(2, "  memory: %.0f MB used (resident %.0f MB) of %.0f MB at %.1fs: dropped %lld stored bases -> %.0f MB\n",
             used / 1048576.0, rss / 1048576.0, limit / 1048576.0, timer_.elapsed(), dropped, after / 1048576.0);
    used = after;
  }
  state = mem_state_.load();
  if (want != state) {
    const double lb = pool_->lower_bound();
    if (want == 2) {
      ++mem_drains_;
      drain_entry_lb_ = lb;
    } else if (state == 2) {
      ++mem_drain_exits_;
      drain_rise_ += std::max(0.0, lb - drain_entry_lb_);
    }
    pool_->set_drain(want == 2);
    pool_->set_pressure(want >= 1);
    log_.log(2, "  memory: %.0f MB used (resident %.0f MB) of %.0f MB at %.1fs, %zu open, bound %.10g: %s\n",
             used / 1048576.0, rss / 1048576.0, limit / 1048576.0, timer_.elapsed(), pool_->approx_size(),
             p_.display_sense * (lb + p_.offset),
             want == 2 ? "drain mode (k deepest : 1 best bound, no stored bases)" : want == 1 ? "no new stored bases" : "normal");
    mem_state_ = want;
  }
  if (det) det_tree_bytes_ = tree_bytes();
}

void Search::apply_global_cuts(Worker& w) {
  std::vector<Index> start{0}, index;
  std::vector<double> value, lb, ub, carry;
  {
    std::lock_guard<std::mutex> lk(gcut_mu_);
    for (; w.gcuts_applied < gcuts_.size(); ++w.gcuts_applied) {
      const Cut& c = gcuts_[w.gcuts_applied];
      index.insert(index.end(), c.idx.begin(), c.idx.end());
      value.insert(value.end(), c.val.begin(), c.val.end());
      start.push_back(static_cast<Index>(index.size()));
      lb.push_back(-kInf);
      ub.push_back(c.rhs);
      carry.push_back(c.tol);
    }
  }
  if (lb.empty()) return;
  const Index first = w.lp.num_rows();
  w.lp.add_rows(static_cast<Index>(lb.size()), start, index, value, lb, ub);
  for (size_t k = 0; k < carry.size(); ++k) {
    if (carry[k] > 0.0) w.lp.set_row_carry(first + static_cast<Index>(k), carry[k]);  // MILP_CUT_ROWTOL=64
  }
}

int Search::separate_node(Worker& w, bool tmir) {
  static const bool disabled = std::getenv("MILP_NO_NODECUTS") != nullptr;
  if (disabled) return 0;
  // The pool may at most double the row count (cut rows slow every node LP). MILP_GCUT_MAX (default
  // 500) and MILP_NODECUT_DEPTH (6) are opt-in knobs: more node cuts helped kasai in some runs only.
  static const Index max_gcuts = static_cast<Index>(knob("MILP_GCUT_MAX", 500));
  if (!use_pool_) {
    std::lock_guard<std::mutex> lk(gcut_mu_);
    if (gcuts_.size() >= static_cast<size_t>(std::clamp<Index>(2 * p_.num_rows(), 20, max_gcuts))) return 0;
  }
  if (w.seps.empty()) {
    w.seps.push_back(make_cover_separator());
    // Flow covers at nodes: cflp_medium_1 1.4x slower over 6 seeds (more, weaker node cuts); root only
    // unless MILP_NODE_FLOWCOVER=1.
    static const bool node_fc = knob("MILP_NODE_FLOWCOVER", 0.0) > 0.0;
    w.seps.push_back(make_mir_separator(node_fc));
    w.seps.push_back(make_clique_separator());
    w.seps.push_back(make_implied_bound_separator());
    if (use_pool_) w.seps.push_back(make_tableau_mir_separator());  // last; only when tmir is set
  }
  const double* x = w.lp.x();
  bool fractional = false;
  for (Index j = 0; j < p_.num_cols() && !fractional; ++j) {
    fractional = p_.is_int[j] && std::abs(x[j] - std::round(x[j])) > params_.tol.integrality;
  }
  if (!fractional) return 0;
  SepaContext ctx{p_, w.lp, x, p_.num_rows(), cut_data_, 0};
  // MILP_NODE_SEP_WORK = f: the c-MIR path aggregation's work budget per call at nodes is f times the
  // root's (4000 max(nnz(A), 20000)); node separation on tr12-30 took 5-18 ms per node, more than its LP.
  static const double kNodeSepWork = knob("MILP_NODE_SEP_WORK", 1.0);
  ctx.work_scale = kNodeSepWork;
  const Index max_nnz = std::max<Index>(50, p_.num_cols() / 4 + 20);  // the pool's limit (popt below)
  long long dense_rows = 0;
  if (tm_dense_ > 0.0) {  // MILP_TMIR_DENSE (T-0945, at tm_dense_)
    ctx.tableau_max_struct = static_cast<Index>(std::min(tm_dense_ * static_cast<double>(max_nnz), 2e9));
    ctx.tableau_dense_rows = &dense_rows;
  }
  std::vector<Cut> cand;
  // The separators poll interrupted_or_expired(): the search's time limit is their deadline here.
  DeadlineScope sep_deadline(params_.time_limit - timer_.elapsed());
  // MILP_MIR_NODE_YIELD=1: the path c-MIR separator (the most expensive one at nodes: a call walks the
  // aggregation paths of all rows) pauses on a worker after 3 fresh rounds in a row in which none of its cuts
  // was selected: for 2 fresh rounds, then twice as long after every further round without one (at most 64),
  // and back to every round once a cut of its is selected. Per worker and by counts only, so deterministic
  // mode keeps its results.
  static const bool mir_yield = knob("MILP_MIR_NODE_YIELD", 0.0) > 0.0;
  bool mir_ran = false;
  auto mir_account = [&](const std::vector<Cut>* sel) {
    if (!mir_ran) return;
    bool hit = false;
    for (size_t q = 0; sel && q < sel->size() && !hit; ++q) {
      const char* o = (*sel)[q].origin;
      hit = o && (!std::strcmp(o, "mir") || !std::strcmp(o, "aggcover") || !std::strcmp(o, "flowcover"));
    }
    ++mir_runs_;
    if (hit) {
      ++mir_hits_;
      w.mir_fail = w.mir_skip = 0;
    } else if (++w.mir_fail >= 3) {
      w.mir_skip = std::min(64, std::max(2, 2 * w.mir_skip));
      w.mir_wait = mir_yield ? w.mir_skip : 0;
    }
  };
  for (size_t k = 0; k < w.seps.size(); ++k) {
    if (use_pool_ && k + 1 == w.seps.size() && !tmir) continue;  // the tableau c-MIR separator
    if (k == 1) {
      if (w.mir_wait > 0) {
        --w.mir_wait;
        ++mir_paused_;
        continue;
      }
      mir_ran = true;
    }
    const long long ns = now_ns();
    w.seps[k]->separate(ctx, cand);
    work::add(w.seps[k]->work());
    if (k < kSepStats) sep_k_ns_[k] += now_ns() - ns;
    if (use_pool_ && k + 1 == w.seps.size()) {  // the tableau call (statistics, T-0945)
      ++tm_calls_;
      tm_work_ += w.seps[k]->work();
      if (dense_rows > 0) tm_dense_rows_ += dense_rows;
    }
    if (interrupted_or_expired()) return 0;  // the node is abandoned: no further separator, no re-solve
  }
  if (cand.empty()) {
    mir_account(nullptr);
    return 0;
  }
  CutPoolOptions popt;
  popt.max_cuts = 20;
  popt.max_nnz = max_nnz;
  popt.set_dense(p_, false);
  CutPool pool(p_, popt);
  for (Cut& c : cand) pool.add(std::move(c), x);
  std::vector<Cut> sel = pool.select();
  mir_account(&sel);
  if (sel.empty()) return 0;
  carry_count_cuts(sel.data(), sel.size());
  for (const Cut& c : sel) {
    if (debug_sol_.empty()) break;
    const double viol = c.activity(debug_sol_.data()) - c.rhs;
    // MILP_CUT_ROWTOL=128: the cut is valid at rhs + d_c (carried wherever a decision rests on it).
    if (viol > (carry_lazy_ ? c.tol : 0.0) + 1e-6 * std::max(1.0, std::abs(c.rhs))) {
      log_.log(0, "DEBUG-SOL: node %s cut violated by the debug solution (%g)\n", c.origin, viol);
      if (carry_on_)
        log_.log(0, "CARRY-SOL: node %s cut violated by the debug solution (%g): carried d_c %g%s\n", c.origin, viol,
                 c.tol, c.tol >= viol ? ", covered" : ", not covered");
    }
  }
  const int added = static_cast<int>(sel.size());
  if (w.det) {
    for (Cut& c : sel) w.new_cuts.push_back(std::move(c));
    return 0;  // applied by everyone after the round barrier
  }
  if (use_pool_ && w.m_base >= 0) {
    std::vector<int> ids;
    pool_publish(sel, &ids);
    pool_pull(w);
    // (With MILP_POOL_DEDUP a cut may map to a live pool cut, possibly one this round re-added already.)
    ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int id) { return id < 0 || w.pool_pos[id] >= 0; }),
              ids.end());
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    pool_add_rows(w, ids);
    return static_cast<int>(ids.size());
  }
  {
    std::lock_guard<std::mutex> lk(gcut_mu_);
    for (Cut& c : sel) gcuts_.push_back(std::move(c));
  }
  apply_global_cuts(w);
  return added;
}

void Search::pool_publish(std::vector<Cut>& cuts, std::vector<int>* ids) {
  static const bool dedup = knob("MILP_POOL_DEDUP", 0.0) > 0.0;
  std::lock_guard<std::mutex> lk(ncp_mu_);
  const long long epoch = nodes_.load();
  for (Cut& c : cuts) {
    const long long nnz = static_cast<long long>(c.idx.size());
    if (c.idx.empty()) {
      if (ids) ids->push_back(-1);
      continue;
    }
    uint64_t h = 0;
    if (dedup) {
      // Exact duplicates: fresh node separation runs on the LP point at which the round's pool cuts were
      // chosen, and the root's dropped list holds cuts that were separated again.
      h = 1469598103934665603ULL;
      for (size_t k = 0; k < c.idx.size(); ++k) {
        uint64_t b;
        std::memcpy(&b, &c.val[k], sizeof b);
        h = (h ^ static_cast<uint64_t>(c.idx[k])) * 1099511628211ULL;
        h = (h ^ b) * 1099511628211ULL;
      }
      const auto it = ncp_by_hash_.find(h);
      if (it != ncp_by_hash_.end() && ncp_[it->second]) {
        const Cut& o = *ncp_[it->second];
        if (o.idx == c.idx && o.val == c.val && c.rhs >= o.rhs) {
          if (ids) ids->push_back(it->second);
          ++ncp_dups_;
          continue;
        }
      }
    }
    if (ncp_live_ >= ncp_max_ || ncp_nnz_ + nnz > ncp_max_nnz_) pool_purge();
    if (ncp_live_ >= ncp_max_ || ncp_nnz_ + nnz > ncp_max_nnz_) {
      if (ids) ids->push_back(-1);
      continue;
    }
    if (ids) ids->push_back(static_cast<int>(ncp_.size()));
    if (dedup) {
      ncp_by_hash_[h] = static_cast<int>(ncp_.size());
      ncp_hash_.resize(ncp_.size() + 1);
      ncp_hash_.back() = h;
    }
    ncp_nnz_ += nnz;
    ++ncp_live_;
    c.pool_id = -1;
    ncp_.push_back(std::make_shared<const Cut>(std::move(c)));
    ncp_used_.push_back(epoch);
    ncp_refs_.push_back(0);
    ncp_held_.emplace_back();
  }
}

// A full pool deletes its least recently used quarter (by the node count at the last use; ties by
// id). Deterministic mode calls this only at round barriers, with use times merged there.
void Search::pool_purge() {
  std::vector<std::pair<long long, int>> order;
  for (size_t id = 0; id < ncp_.size(); ++id) {
    if (ncp_[id]) order.emplace_back(ncp_used_[id], static_cast<int>(id));
  }
  if (order.size() < 8) return;
  const size_t del = order.size() / 4;
  std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(del), order.end());
  for (size_t q = 0; q < del; ++q) {
    const int id = order[q].second;
    if (static_cast<size_t>(id) < ncp_hash_.size()) {
      const auto it = ncp_by_hash_.find(ncp_hash_[id]);
      if (it != ncp_by_hash_.end() && it->second == id) ncp_by_hash_.erase(it);
    }
    ncp_nnz_ -= static_cast<long long>(ncp_[id]->idx.size());
    if (ncp_refs_[id] > 0) {  // stored bases still need it
      ncp_held_nnz_ += static_cast<long long>(ncp_[id]->idx.size());
      ncp_held_[id] = std::move(ncp_[id]);
    }
    ncp_[id].reset();
    --ncp_live_;
    ncp_deleted_.push_back(id);
  }
  ncp_purged_ += static_cast<long long>(del);
}

// Stored bases hold their nonbasic pool cuts: a cut deleted from the pool while held moves to
// ncp_held_ and is freed when the last basis referring to it goes.
// A basis stored with a cut that is neither in the pool nor held (deleted with no basis referring to it, or its
// held copy freed when the last one went, maybe earlier in the same round: the storing worker's LP still has the
// row) holds the worker's own copy (T-0192). Without it, the warm start of that basis found no cut and started
// cold, and in deterministic mode whether the copy was still there depended on the order in which two threads
// stored and released bases within a round.
void Search::pool_hold(const PackedBasis& b, int delta, const std::vector<std::shared_ptr<const Cut>>* own) {
  std::lock_guard<std::mutex> lk(ncp_mu_);
  b.for_each_pool([&](int id, VarStatus) {
    ncp_refs_[id] += delta;
    if (delta > 0 && own && !ncp_[id] && !ncp_held_[id] && static_cast<size_t>(id) < own->size() && (*own)[id]) {
      ncp_held_[id] = (*own)[id];
      ncp_held_nnz_ += static_cast<long long>(ncp_held_[id]->idx.size());
      ++ncp_reheld_;
    }
    if (ncp_refs_[id] == 0 && ncp_held_[id]) {
      ncp_held_nnz_ -= static_cast<long long>(ncp_held_[id]->idx.size());
      ncp_held_[id].reset();
    }
  });
}

std::shared_ptr<const Cut> Search::pool_held_cut(int id) {
  std::lock_guard<std::mutex> lk(ncp_mu_);
  return ncp_[id] ? ncp_[id] : ncp_held_[id];
}

BasisRef Search::store_basis(const Basis& b, Index size, const std::vector<std::pair<int, VarStatus>>* pool_nb,
                             const std::vector<float>* weights, const std::vector<std::pair<int, float>>* pool_w,
                             const std::vector<std::shared_ptr<const Cut>>* own) {
  PackedBasis* pb = PackedBasis::make(b, size, ref_basis_.get(), pool_nb, weights, pool_w);
  basis_bytes_ += pb->bytes();
  if (pb->npool() > 0) pool_hold(*pb, 1, own);
  return BasisRef(pb, this);
}

void Search::basis_released(const PackedBasis& b) {
  if (b.npool() > 0) pool_hold(b, -1);
  basis_bytes_ -= b.bytes();
}

PathRef Search::branch_segment(Worker& w, const Node& node, bool with_rcfix) {
  const bool rc = with_rcfix && !w.rcfix.empty();
  if (node.change.col < 0 && !rc) return node.path;
  w.seg.clear();
  if (node.change.col >= 0) {
    const Index j = node.change.col;
    PathSeg::encode(node.change, p_.col_lb[j], p_.col_ub[j], w.seg);
  }
  if (rc) {
    for (const BoundChange& f : w.rcfix) PathSeg::encode(f, p_.col_lb[f.col], p_.col_ub[f.col], w.seg);
  }
  return PathRef(PathSeg::make(node.path.get(), w.seg, &path_bytes_));
}

void Search::set_child_change(Node& c, const PathRef& base, const BoundChange& bc, const std::vector<uint8_t>* extra) {
  if (extra) {
    c.path = PathRef(PathSeg::make(base.get(), *extra, &path_bytes_));
    c.change = BoundChange{-1, -kInf, kInf};
    return;
  }
  c.path = base;
  // As PathSeg::for_each decodes it: sides at the original bound (or infinite) are infinite.
  const Index j = bc.col;
  c.change = BoundChange{j, bc.lb != p_.col_lb[j] && bc.lb > -kInf ? PathSeg::canonical(bc.lb) : -kInf,
                         bc.ub != p_.col_ub[j] && bc.ub < kInf ? PathSeg::canonical(bc.ub) : kInf};
}

void Search::pool_flush_used(Worker& w) {
  const long long epoch = nodes_.load();
  for (int id : w.pool_used) ncp_used_[id] = epoch;
  w.pool_used.clear();
}

void Search::pool_pull(Worker& w) {
  std::lock_guard<std::mutex> lk(ncp_mu_);
  if (!w.det) pool_flush_used(w);
  for (size_t k = w.pool.size(); k < ncp_.size(); ++k) {
    double nrm = 0.0;
    if (ncp_[k]) {
      for (double v : ncp_[k]->val) nrm += v * v;
    }
    w.pool.push_back(ncp_[k]);
    w.pool_norm.push_back(std::sqrt(nrm));
    w.pool_pos.push_back(-1);
    w.pool_dead.push_back(ncp_[k] ? 0 : 1);
  }
  for (; w.pool_del_seen < ncp_deleted_.size(); ++w.pool_del_seen) {
    const int id = ncp_deleted_[w.pool_del_seen];
    w.pool_dead[id] = 1;
    if (w.pool_pos[id] < 0) w.pool[id].reset();  // rows in the LP keep their cut until removed
  }
}

void Search::pool_add_rows(Worker& w, const std::vector<int>& ids) {
  if (ids.empty()) return;
  std::vector<Index> start{0}, index;
  std::vector<double> value, lb, ub;
  for (int id : ids) {
    const Cut& c = *w.pool[id];
    index.insert(index.end(), c.idx.begin(), c.idx.end());
    value.insert(value.end(), c.val.begin(), c.val.end());
    start.push_back(static_cast<Index>(index.size()));
    lb.push_back(-kInf);
    ub.push_back(c.rhs);
    w.pool_pos[id] = static_cast<int>(w.prow.size());
    w.prow_entries += static_cast<long long>(c.idx.size());
    w.prow.push_back(id);
    w.prow_age.push_back(0);
    w.prow_bind.push_back(0);
  }
  const Index first = w.lp.num_rows();
  w.lp.add_rows(static_cast<Index>(ids.size()), start, index, value, lb, ub);
  for (size_t k = 0; k < ids.size(); ++k) {
    const double t = w.pool[ids[k]]->tol;
    if (t > 0.0) w.lp.set_row_carry(first + static_cast<Index>(k), t);  // MILP_CUT_ROWTOL=64 (counting only)
  }
}

// Removes the pool rows k with del[k] (their logicals must be basic to keep the basis).
void Search::pool_remove_rows(Worker& w, const std::vector<char>& del) {
  std::vector<Index> rows;
  size_t keep = 0;
  long long never = 0;
  for (size_t k = 0; k < w.prow.size(); ++k) {
    if (del[k]) {
      never += !w.prow_bind[k];
      rows.push_back(w.m_base + static_cast<Index>(k));
      w.prow_entries -= static_cast<long long>(w.pool[w.prow[k]]->idx.size());
      w.pool_pos[w.prow[k]] = -1;
      if (w.pool_dead[w.prow[k]]) w.pool[w.prow[k]].reset();
      continue;
    }
    w.prow[keep] = w.prow[k];
    w.prow_age[keep] = w.prow_age[k];
    w.prow_bind[keep] = w.prow_bind[k];
    w.pool_pos[w.prow[keep]] = static_cast<int>(keep);
    ++keep;
  }
  if (rows.empty()) return;
  w.prow.resize(keep);
  w.prow_age.resize(keep);
  w.prow_bind.resize(keep);
  w.lp.remove_rows(rows);
  ncp_removed_ += static_cast<long long>(rows.size());
  ncp_never_bind_ += never;
}

void Search::pool_row_weights(Worker& w, std::vector<std::pair<int, float>>& out) {
  out.clear();
  if (w.m_base < 0 || w.prow.empty() || !w.lp.row_weights(w.m_base, w.roww)) return;
  const size_t np = std::min(w.prow.size(), w.roww.size());
  for (size_t k = 0; k < np; ++k) {
    if (w.roww[k] > 0.0f) out.emplace_back(w.prow[k], w.roww[k]);
  }
  std::sort(out.begin(), out.end());
}

// Before a node's LP solve: drop aged pool rows and install the node's warm-start basis, adding
// the pool rows that were nonbasic in the parent's final LP.
void Search::pool_prepare(Worker& w, const Node& node) {
  DualSimplex& lp = w.lp;
  const Index n = p_.num_cols();
  const bool warm = node.basis && node.parent != w.last_node;
  if (warm && node.basis->size() != n + w.m_base) {  // cannot happen: base rows are fixed in pool mode
    lp.reset_basis();
    return;
  }
  const size_t np = w.prow.size();
  // MILP_POOLROW_W: the weights the pool rows' basic logicals have now, before rows leave or come.
  const int prw = warm ? poolrow_w() : 0;
  if (prw & kPoolRowWKept) pool_row_weights(w, w.pkept);
  if (warm) {
    w.nb.clear();
    node.basis->for_each_pool([&](int id, VarStatus st) { w.nb.emplace_back(id, st); });
    for (const auto& [id, st] : w.nb) {
      if (id < 0 || static_cast<size_t>(id) >= w.pool.size()) {  // cannot happen: ids come from the pool
        lp.reset_basis();
        return;
      }
    }
    // A cut deleted from the pool meanwhile comes back from the pool's hold list (pool_hold: kept
    // while stored bases refer to it); it stays dead: never separated, released when its row leaves.
    for (const auto& [id, st] : w.nb) {
      if (w.pool_pos[id] >= 0 || w.pool[id]) continue;
      w.pool[id] = pool_held_cut(id);
      if (!w.pool[id]) {  // cannot happen (since T-0192: the node's own basis holds the cut)
        ++ncp_held_miss_;
        lp.reset_basis();
        return;
      }
    }
  }
  w.pool_need.assign(w.pool.size(), 0);
  if (warm) {
    for (const auto& [id, st] : w.nb) w.pool_need[id] = 1;
  } else {
    for (size_t k = 0; k < np; ++k) {
      if (!lp.row_is_basic(w.m_base + static_cast<Index>(k))) w.pool_need[w.prow[k]] = 1;
    }
  }
  // Aging: rows inactive for kAge node LPs leave; beyond the row cap the oldest leave first. Rows that
  // were never binding since they entered leave after kAgeNew (MILP_POOL_AGE_NEW, default kAge): on
  // tr12-30 almost half of the rows that aged out had never been binding (added together with
  // stronger cuts of the same round).
  static const int kAge = static_cast<int>(knob("MILP_POOL_AGE", 10));
  static const int kAgeNew = static_cast<int>(knob("MILP_POOL_AGE_NEW", kAge));
  // The root's cut rows moved to the pool (MILP_ROOT_ROWS_POOL) come on top: the cap was made for the tree's
  // cuts beside them (neos-911970: 161 root rows against a cap of 107, 577 -> 7858 nodes).
  const size_t cap = static_cast<size_t>(std::clamp<Index>(p_.num_rows(), 100, 1000)) + root_rows_moved_;
  std::vector<char> del(np, 0);
  size_t ndel = 0;
  for (size_t k = 0; k < np; ++k) {
    if (!w.pool_need[w.prow[k]] && w.prow_age[k] >= (w.prow_bind[k] ? kAge : kAgeNew)) del[k] = 1, ++ndel;
  }
  if (np - ndel > cap) {
    std::vector<std::pair<int, size_t>> order;
    for (size_t k = 0; k < np; ++k) {
      if (!del[k] && !w.pool_need[w.prow[k]]) order.emplace_back(-w.prow_age[k], k);
    }
    std::sort(order.begin(), order.end());
    for (size_t q = 0; q < order.size() && np - ndel > cap; ++q) del[order[q].second] = 1, ++ndel;
  }
  // Removing rows invalidates the factorization: do it only once enough rows have aged (or with a
  // warm start, which refactors anyway).
  if (ndel > 0 && (warm || ndel >= 10 || np - ndel > cap || 4 * ndel >= np)) pool_remove_rows(w, del);
  if (!warm) return;
  std::vector<int> missing;
  for (const auto& [id, st] : w.nb) {
    if (w.pool_pos[id] < 0) missing.push_back(id);
  }
  pool_add_rows(w, missing);
  node.basis->unpack(w.unpacked, ref_basis_.get());
  w.unpacked.status.resize(static_cast<size_t>(n + lp.num_rows()), VarStatus::Basic);
  for (const auto& [id, st] : w.nb) {
    w.unpacked.status[static_cast<size_t>(n + w.m_base + w.pool_pos[id])] = st;
  }
  lp.set_basis(w.unpacked);
  if (node.basis->has_weights() && node.basis->size() == n + w.m_base && node.basis->weights(w.wts) &&
      lp.set_basic_weights(n + w.m_base, w.wts.data(), static_cast<Index>(w.wts.size()))) {
    // The basic pool logicals are left to one exact solve each at the next LP solve. MILP_POOLROW_W: the weight
    // stored with the node's basis first (exact: the rows with nonbasic logicals and the basic structurals are the
    // node's), then the one the row had before the jump.
    const size_t npr = w.prow.size();
    if ((prw & kPoolRowWStored) && node.basis->has_pool_weights()) {
      w.roww.assign(npr, 0.0f);
      node.basis->for_each_pool_weight([&](int id, float wt) {
        if (id >= 0 && static_cast<size_t>(id) < w.pool_pos.size() && w.pool_pos[id] >= 0) w.roww[w.pool_pos[id]] = wt;
      });
      poolw_stored_ += lp.set_row_weights(w.m_base, w.roww.data(), static_cast<Index>(npr));
    }
    if ((prw & kPoolRowWKept) && !w.pkept.empty()) {
      w.roww.assign(npr, 0.0f);
      for (const auto& [id, wt] : w.pkept) {
        if (static_cast<size_t>(id) < w.pool_pos.size() && w.pool_pos[id] >= 0) w.roww[w.pool_pos[id]] = wt;
      }
      poolw_kept_ += lp.set_row_weights(w.m_base, w.roww.data(), static_cast<Index>(npr));
    }
    poolw_solves_ += lp.pending_row_weights();
  }
}

namespace {

// MILP_POOL_ARENA=2: the arena's row of a live pool cut against the Cut (entries, rhs and tableau flag bit for
// bit) and the two activities at x; aborts on the first difference.
void check_pool_arena_row(const Cut& c, const PoolArena& a, size_t id, const double* x) {
  const PoolArena::Row r = a.row(id);
  bool same = !a.dead(id) && r.n == c.idx.size() && r.n == c.val.size() && a.tableau(id) == (c.origin[0] == 't') &&
              std::memcmp(&r.rhs, &c.rhs, sizeof(double)) == 0;
  for (size_t k = 0; same && k < r.n; ++k) {
    same = r.idx[k] == c.idx[k] && std::memcmp(r.val + k, c.val.data() + k, sizeof(double)) == 0;
  }
  double s0 = 0.0, s1 = 0.0;
  if (same) {
    s0 = c.activity(x);
    s1 = row_activity(r.idx, r.val, r.n, x);
    same = std::memcmp(&s0, &s1, sizeof(double)) == 0;
  }
  if (!same) {
    std::fprintf(stderr,
                 "MILP_POOL_ARENA: the arena row of pool cut %zu differs from the cut (%zu / %zu entries, dead %d, "
                 "activity %.17g / %.17g)\n",
                 id, r.n, c.idx.size(), a.dead(id) ? 1 : 0, s1, s0);
    std::abort();
  }
}

}  // namespace

// Adds pool cuts violated by the current LP point as rows; returns how many.
int Search::pool_separate(Worker& w) {
  const double* x = w.lp.x();
  const bool tmir_off = !w.det && tmir_interval_.load() >= kTmirOff;
  // MILP_POOL_SPARSE=1: rank by violation / (active entries x norm over the active entries), as HiGHS's
  // pool does (entries whose column is not at the bound that the coefficient's sign prefers): sparse cuts
  // first. Default: efficacy.
  static const bool sparse_score = knob("MILP_POOL_SPARSE", 0.0) > 0.0;
  // MILP_POOL_ARENA (T-0389, pool_arena.hpp): 1 reads the rows from the worker's CSR arena instead of the
  // shared Cut objects (the same entries in the same order, so the same sums and decisions); 2 also checks
  // every row the scan meets, and its activity, against the Cut's and aborts on the first difference.
  static const int kArena = static_cast<int>(knob("MILP_POOL_ARENA", 0));
  w.pool_cand.clear();
  // The violation and efficacy tests; a cut that passes is a candidate.
  auto consider = [&](size_t id, const Index* idx, const double* val, size_t n, double rhs, double activity) {
    const double viol = activity - rhs;
    if (viol <= 1e-6 * std::max(1.0, std::abs(rhs))) return;
    const double eff = viol / std::max(w.pool_norm[id], 1e-12);
    if (eff < 1e-4) return;
    double score = eff;
    if (sparse_score) {
      double nrm = 0.0;
      int act = 0;
      for (size_t k = 0; k < n; ++k) {
        const Index j = idx[k];
        const bool at = val[k] > 0 ? x[j] <= w.lp.col_lower(j) + 1e-6 : x[j] >= w.lp.col_upper(j) - 1e-6;
        if (at) continue;
        ++act;
        nrm += val[k] * val[k];
      }
      score = viol / (std::max(act, 1) * std::sqrt(std::max(nrm, 1e-24)));
    }
    w.pool_cand.emplace_back(-score, static_cast<int>(id));
  };
  if (kArena > 0) {
    PoolArena& a = w.parena;
    if (a.size() > w.pool.size()) a = PoolArena();  // cannot happen: the view only grows
    for (size_t id = a.size(); id < w.pool.size(); ++id) a.append(w.pool_dead[id] ? nullptr : w.pool[id].get());
    for (size_t id = 0; id < w.pool.size(); ++id) {
      if (w.pool_pos[id] >= 0 || w.pool_dead[id]) {
        if (w.pool_dead[id]) a.kill(id);  // deleted: never scanned again
        continue;
      }
      if (kArena >= 2) check_pool_arena_row(*w.pool[id], a, id, x);
      if (tmir_off && a.tableau(id)) continue;  // tableau cuts ("tmir", "tcover") judged unprofitable
      const PoolArena::Row r = a.row(id);
      w.pool_scan += static_cast<long long>(r.n);
      work::add(static_cast<long long>(r.n));
      consider(id, r.idx, r.val, r.n, r.rhs, row_activity(r.idx, r.val, r.n, x));
    }
    a.maybe_compact();
  } else {
    for (size_t id = 0; id < w.pool.size(); ++id) {
      if (w.pool_pos[id] >= 0 || w.pool_dead[id]) continue;
      const Cut& c = *w.pool[id];
      if (tmir_off && c.origin[0] == 't') continue;  // tableau cuts ("tmir", "tcover") judged unprofitable
      w.pool_scan += static_cast<long long>(c.idx.size());
      work::add(static_cast<long long>(c.idx.size()));
      consider(id, c.idx.data(), c.val.data(), c.idx.size(), c.rhs, c.activity(x));
    }
  }
  if (w.pool_cand.empty()) return 0;
  static const int kMaxAdd = static_cast<int>(knob("MILP_POOL_ADD", 50));
  // MILP_POOL_PAR = p < 1: by decreasing efficacy, a cut is taken only if it is at most p parallel to
  // the cuts taken before it (as the root's selection; 1: the most efficacious kMaxAdd).
  static const double kPar = knob("MILP_POOL_PAR", 1.0);
  std::vector<int> ids;
  if (kPar < 1.0) {
    std::sort(w.pool_cand.begin(), w.pool_cand.end());
    if (w.par_occ.size() < static_cast<size_t>(p_.num_cols())) w.par_occ.resize(p_.num_cols());
    for (const auto& [neg_eff, id] : w.pool_cand) {
      if (static_cast<int>(ids.size()) >= kMaxAdd) break;
      const Cut& c = *w.pool[id];
      w.par_dot.assign(ids.size(), 0.0);
      for (size_t k = 0; k < c.idx.size(); ++k) {
        for (const auto& [s, v] : w.par_occ[c.idx[k]]) w.par_dot[s] += v * c.val[k];
      }
      bool ok = true;
      for (size_t s = 0; s < ids.size() && ok; ++s) {
        ok = std::abs(w.par_dot[s]) <= kPar * w.pool_norm[id] * w.pool_norm[ids[s]];
      }
      if (!ok) continue;
      const int sid = static_cast<int>(ids.size());
      for (size_t k = 0; k < c.idx.size(); ++k) {
        if (w.par_occ[c.idx[k]].empty()) w.par_cols.push_back(c.idx[k]);
        w.par_occ[c.idx[k]].emplace_back(sid, c.val[k]);
      }
      ids.push_back(id);
    }
    for (Index j : w.par_cols) w.par_occ[j].clear();
    w.par_cols.clear();
  } else {
    const size_t take = std::min<size_t>(w.pool_cand.size(), static_cast<size_t>(kMaxAdd));
    std::partial_sort(w.pool_cand.begin(), w.pool_cand.begin() + static_cast<std::ptrdiff_t>(take), w.pool_cand.end());
    for (size_t q = 0; q < take; ++q) ids.push_back(w.pool_cand[q].second);
  }
  std::sort(ids.begin(), ids.end());  // deterministic row order
  pool_add_rows(w, ids);
  w.pool_used.insert(w.pool_used.end(), ids.begin(), ids.end());
  ncp_added_ += static_cast<long long>(ids.size());
  return static_cast<int>(ids.size());
}

// After a node's final LP solve: rows with a basic, slack logical age; binding rows are reset.
void Search::pool_age(Worker& w) {
  const Index n = p_.num_cols();
  for (size_t k = 0; k < w.prow.size(); ++k) {
    const Index i = w.m_base + static_cast<Index>(k);
    bool slack = w.lp.row_is_basic(i);
    if (slack) {
      const double act = -w.lp.var_value(n + i), ub = -w.lp.var_lower(n + i);
      slack = ub - act > 1e-6 * std::max(1.0, std::abs(ub));
    }
    w.prow_age[k] = slack ? w.prow_age[k] + 1 : 0;
    if (!slack) w.prow_bind[k] = 1;
  }
}

void Search::sep_result(Worker& w, bool win) {
  auto next = [](int k, long long tries, long long wins) {
    return wins * 5 < tries ? std::min(64, 2 * k) : wins * 5 >= 2 * tries ? std::max(1, k / 2) : k;
  };
  int k, nk;
  long long tries, wins;
  if (w.det) {
    tries = ++w.sep_tries;
    wins = w.sep_wins += win;
    if (tries < 50) return;
    k = w.sep_interval;
    nk = w.sep_interval = next(k, tries, wins);
    w.sep_tries = w.sep_wins = 0;
  } else {
    tries = ++sep_tries_;
    wins = win ? ++sep_wins_ : sep_wins_.load();
    if (tries != 50) return;
    k = sep_interval_.load();
    nk = next(k, tries, wins);
    sep_tries_ = 0;
    sep_wins_ = 0;
    sep_interval_ = nk;
  }
  if (nk != k) log_.log(2, "  node separation every %d nodes (%lld/%lld successful)\n", nk, wins, tries);
}

bool Search::tmir_turn(Worker& w) {
  static const bool disabled = std::getenv("MILP_NO_TMIR") != nullptr;
  if (disabled || !use_pool_) return false;
  return w.det || w.tmir_turns++ % tmir_interval_.load() == 0;
}

void Search::tmir_result(bool win) {
  ++tmir_rounds_;
  if (win) ++tmir_won_;
  auto next = [](int k, long long tries, long long wins) {
    return wins * 5 < tries ? std::min(64, 2 * k) : wins * 5 >= 2 * tries ? std::max(1, k / 2) : k;
  };
  constexpr long long kWindow = 20;
  const long long tries = ++tmir_tries_;
  const long long wins = win ? ++tmir_wins_ : tmir_wins_.load();
  if (tries != kWindow) return;
  const int k = tmir_interval_.load();
  const int nk = next(k, tries, wins);
  tmir_tries_ = 0;
  tmir_wins_ = 0;
  tmir_interval_ = nk;
  if (nk != k) log_.log(2, "  tableau cuts in every %d-th separation round (%lld/%lld successful)\n", nk, wins, tries);
}

// Prune evidence for the node cut pool. Pool rows cost LP work at every node they are in (more rows,
// more simplex iterations, and binding rows ride along in the warm-start bases of whole subtrees),
// so they have to pay for themselves by pruning. At a bound prune (LP value >= cutoff) of a node
// below kNodeCutDepth whose LP holds pool rows, the node is re-solved with the base rows only
// (problem and root cuts): the prune needed the pool if that LP stays below the cutoff. Over a
// window of kWindow such prunes, the share that needed the pool must reach kCost times the pool
// rows' average share of the LP rows (at most kCap of the prunes). Below half of it, pool cut rounds
// below kNodeCutDepth stop (every 1024th node, which keeps collecting evidence) and, from the
// second such window in a row on, pool_strip removes the remaining pool rows; below it they become kStep times rarer; at >= 1.5 times it
// kStep times more frequent, and at >= 2 times it they are back at every node. Infeasible LPs are
// not counted (mostly branching, not cuts). The base LP solves may use 5% of the node LP iterations
// (pool_evidence_limit). Default: plus 5000, checked before each solve only; single warm-started solves of
// big LPs then cost far more than 5% of the node time (T-0013: dano3_3 det 12 of 18 node s).
// MILP_POOL_EV_STRICT=1: plus 200, and each solve gets the rest of the budget as its iteration limit (at
// least 100); a solve stopped by it gives no evidence.
void Search::pool_evidence(Worker& w, int depth) {
  static const bool disabled = std::getenv("MILP_NO_POOL_EVIDENCE") != nullptr;
  static const int kNodeCutDepth = static_cast<int>(knob("MILP_NODECUT_DEPTH", 6));
  static const bool no_infeasible_ev = std::getenv("MILP_NO_POOL_EV_INFEAS") != nullptr;
  if (disabled || depth <= kNodeCutDepth || !use_pool_ || w.m_base < 0 || w.prow.empty() ||
      (no_infeasible_ev && !is_finite(cutoff(w)))) {
    return;
  }
  const long long limit = pool_evidence_limit(w.base_iters, w.node_iters, ev_strict_);
  if (limit == -2) {
    ++ev_lp_skips_;
    return;
  }
  if (!w.base_lp) w.base_lp = std::make_unique<DualSimplex>(worker_lp());
  DualSimplex& lp0 = *w.base_lp;
  for (Index j = 0; j < p_.num_cols(); ++j) lp0.set_col_bounds(j, w.lp.col_lower(j), w.lp.col_upper(j));
  LpOptions opt;
  opt.tol = params_.tol;
  opt.objective_cutoff = cutoff(w);
  opt.time_limit = params_.time_limit - timer_.elapsed();
  opt.iteration_limit = limit;
  const long long it0 = lp0.iterations();
  const long long ns0 = now_ns();  // statistics only
  const LpStatus st = lp0.solve(opt);
  const long long its = lp0.iterations() - it0;
  w.base_iters += its;
  ++ev_lp_solves_;
  ev_lp_it_ += its;
  ev_lp_ns_ += now_ns() - ns0;
  for (long long m = ev_lp_max_it_.load(); its > m && !ev_lp_max_it_.compare_exchange_weak(m, its);) {
  }
  const int outcome = pool_evidence_outcome(st, st == LpStatus::Optimal ? lp0.objective() : kInf, cutoff(w));
  if (outcome < 0) {
    ++(st == LpStatus::IterationLimit ? ev_lp_limited_ : ev_lp_failed_);
    return;
  }
  const long long share =
      static_cast<long long>(1000.0 * static_cast<double>(w.prow.size()) / static_cast<double>(w.lp.num_rows()));
  pool_evidence_result(w, outcome > 0, share);
}

void Search::pool_evidence_result(Worker& w, bool needed, long long share) {
  static const int kWindow = static_cast<int>(knob("MILP_POOL_EV_WINDOW", 10));
  static const int kStep = static_cast<int>(knob("MILP_POOL_EV_STEP", 4));
  static const double kCost = knob("MILP_POOL_EV_COST", 2.0);
  static const double kCap = knob("MILP_POOL_EV_CAP", 0.5);
  auto next = [](int k, long long tries, long long nd, long long sh, int& bad) {
    // Required share of prunes (per mille, summed over the window). bad counts the windows in a row
    // below half of it; pool_strip runs from the second one on (one bad window may be early noise).
    const double need = std::min(kCost * static_cast<double>(sh), 1000.0 * kCap * static_cast<double>(tries));
    const double got = 1000.0 * static_cast<double>(nd);
    bad = got < 0.5 * need ? bad + 1 : 0;
    if (bad > 0) return 1024;
    if (got >= 2.0 * need) return 1;
    return got < need ? std::min(1024, kStep * k) : got >= 1.5 * need ? std::max(1, k / kStep) : k;
  };
  int k, nk;
  long long tries, nd, sh;
  if (w.det) {
    tries = ++w.ev_tries;
    nd = w.ev_needed += needed;
    sh = w.ev_share += share;
    if (tries < kWindow) return;
    k = w.pool_interval;
    nk = w.pool_interval = next(k, tries, nd, sh, w.ev_bad);
    w.ev_tries = w.ev_needed = w.ev_share = 0;
  } else {
    tries = ++ev_tries_;
    nd = needed ? ++ev_needed_ : ev_needed_.load();
    sh = ev_share_ += share;
    if (tries != kWindow) return;
    k = pool_interval_.load();
    int bad = ev_bad_.load();
    nk = next(k, tries, nd, sh, bad);
    ev_bad_ = bad;
    ev_tries_ = 0;
    ev_needed_ = 0;
    ev_share_ = 0;
    pool_interval_ = nk;
  }
  if (nk != k) {
    log_.log(2, "  pool cut rounds every %d nodes (%lld/%lld prunes needed pool rows, %.0f%% of the LP rows)\n", nk,
             nd, tries, 0.1 * static_cast<double>(sh) / static_cast<double>(tries));
  }
}

// With pool cut rounds (nearly) off, the pool rows still in the LP are pivoted out of the basis and
// removed, and the LP is re-solved: otherwise binding rows from earlier rounds would ride along in
// the warm-start bases of whole subtrees.
LpStatus Search::pool_strip(Worker& w, const LpOptions& opt) {
  std::vector<Index> rows;
  for (size_t k = 0; k < w.prow.size(); ++k) rows.push_back(w.m_base + static_cast<Index>(k));
  w.lp.pivot_out_rows(rows);
  std::vector<char> del(w.prow.size(), 0);
  for (size_t k = 0; k < w.prow.size(); ++k) del[k] = w.lp.row_is_basic(w.m_base + static_cast<Index>(k));
  pool_remove_rows(w, del);
  const long long it0 = w.lp.iterations();
  const LpStatus st = node_solve(w, w.lp, opt);
  lp_iters_ += w.lp.iterations() - it0;
  ncp_stripped_ += 1;
  return st;
}

void Search::record_lurking(const DualSimplex& lp) {
  double z = lp.objective();
  if (!is_finite(z)) return;
  bool unsafe = false;
  lp_bound(lp, &unsafe, 0);
  // z + d is no bound if the LP's safe bound does not confirm z (MILP_SAFE_OBJINT, rounding only: that bound + d is
  // one). In plain arithmetic, as d is (MILP_LP_SAFE_EXACT).
  const DualSimplex::SafeVerdict& rc = lp.safe_plain();
  if (rc.below && !rc.rounding_only) {
    if (!unsafe) DualSimplex::count_exact_unfixed();
    return;
  }
  if (rc.below || rc.carry > 0.0) z = rc.value;  // MILP_CUT_ROWTOL=128: from z - D
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (!p_.is_int[j]) continue;
    const VarStatus vs = lp.status(j);
    const double d = lp.reduced_cost(j);
    // Fixing at the bound holds when slack / |d| < 1 (cf. root_rc_fixing: floor(slack / d + 1e-9) == 0).
    if (vs == VarStatus::AtLower && d > 1e-7 && lp.col_lower(j) == p_.col_lb[j]) {
      lurk_lo_[j] = std::max(lurk_lo_[j], z + d * (1.0 - 1e-9));
    } else if (vs == VarStatus::AtUpper && d < -1e-7 && lp.col_upper(j) == p_.col_ub[j]) {
      lurk_up_[j] = std::max(lurk_up_[j], z - d * (1.0 - 1e-9));
    }
  }
}

void Search::root_rc_fixing(double cutoff) {
  static const bool disabled = std::getenv("MILP_NO_RCFIX") != nullptr;
  const double slack = cutoff - root_z_;
  if (disabled || !(slack >= 0.0) || !is_finite(slack)) return;
  std::lock_guard<std::mutex> lk(gfix_mu_);
  Index fixed = 0;
  const bool lurk = !lurk_lo_.empty();
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (!p_.is_int[j]) continue;
    if (lurk) {
      if (cutoff < lurk_lo_[j] && gub_[j] > p_.col_lb[j] && glb_[j] <= p_.col_lb[j]) {
        gub_[j] = p_.col_lb[j];
        gfix_log_.push_back({j, glb_[j], gub_[j]});
        ++fixed;
        continue;
      }
      if (cutoff < lurk_up_[j] && glb_[j] < p_.col_ub[j] && gub_[j] >= p_.col_ub[j]) {
        glb_[j] = p_.col_ub[j];
        gfix_log_.push_back({j, glb_[j], gub_[j]});
        ++fixed;
        continue;
      }
    }
    const double d = root_d_[j];
    if (root_at_[j] == 1 && d > 1e-7) {
      const double nu = p_.col_lb[j] + std::floor(slack / d + 1e-9);
      if (nu < gub_[j] - 0.5) {
        gub_[j] = std::max(nu, glb_[j]);
        gfix_log_.push_back({j, glb_[j], gub_[j]});
        ++fixed;
      }
    } else if (root_at_[j] == 2 && d < -1e-7) {
      const double nl = p_.col_ub[j] - std::floor(slack / -d + 1e-9);
      if (nl > glb_[j] + 0.5) {
        glb_[j] = std::min(nl, gub_[j]);
        gfix_log_.push_back({j, glb_[j], gub_[j]});
        ++fixed;
      }
    }
  }
  // Objective cutoff propagation on the global bounds: c x <= cutoff and the rows (continuous bounds
  // only as intermediate steps), integer bounds become global like the reduced-cost fixings above
  // (valid for improving points). neos-4413714-turia (min z, z >= d_ik x_ik per customer): z <=
  // cutoff fixes every assignment with d_ik above it, 95.7% of the 190k binaries at the first
  // incumbent 49.73; node propagation found them per node only, and the root restart counted 195
  // reduced-cost fixings (19020 needed). HiGHS restarts there with 96.5% of the columns inactive.
  // With it: restart at 44 s to 8478 columns, two more restarts, optimal 45.3702 at 91 s (Mac, 4
  // threads; before TL at 120 s, incumbent 46.64). MILP_GLOBAL_OBJPROP=0: off.
  static const bool objprop = knob("MILP_GLOBAL_OBJPROP", 1) > 0 && std::getenv("MILP_NO_OBJPROP") == nullptr;
  Index oprop = 0;
  if (objprop && is_finite(cutoff)) {
    if (!gprop_) {
      for (Index j = 0; j < p_.num_cols(); ++j) {
        if (p_.cost[j] != 0.0) obj_cols_.push_back(j);
      }
      gprop_ = std::make_unique<DomainPropagator>(prop_problem(), prop_rows());
      gprop_->enable_objective();
      gprop_->continuous = true;
      gprop_->robust = prop_robust_enabled();
      // Once per new incumbent: a tenth of the node propagation's budget (turia needs ~0.25 nnz).
      gprop_->work_limit = 2 * static_cast<long long>(p_.A.nnz()) + 10000;
    }
    if (!obj_cols_.empty()) {
      gprop_->set_objective_cutoff(cutoff);
      std::vector<double> lb = glb_, ub = gub_;
      std::vector<Index> t;
      if (gprop_->propagate(lb, ub, obj_cols_, t)) {
        for (Index j : t) {
          if (!p_.is_int[j] || (lb[j] <= glb_[j] && ub[j] >= gub_[j])) continue;
          glb_[j] = std::max(glb_[j], lb[j]);
          gub_[j] = std::max(glb_[j], std::min(gub_[j], ub[j]));
          gfix_log_.push_back({j, glb_[j], gub_[j]});
          ++oprop;
        }
      }
    }
  }
  // Objective propagation with clique implications: a literal whose objective increase, with the literals it
  // forces to 0, exceeds the cutoff's room over the pseudo objective is fixed to 0 (search/obj_cliques.hpp).
  Index ocl = 0;
  if (is_finite(cutoff)) {
    std::vector<double> lb = glb_, ub = gub_;
    std::vector<Index> t;
    if (obj_clique_fix(cutoff, lb, ub, t) > 0) {
      for (Index j : t) {
        if (lb[j] <= glb_[j] && ub[j] >= gub_[j]) continue;
        glb_[j] = std::max(glb_[j], lb[j]);
        gub_[j] = std::max(glb_[j], std::min(gub_[j], ub[j]));
        gfix_log_.push_back({j, glb_[j], gub_[j]});
        ocl_new_.push_back(j);
        ++ocl;
      }
    }
  }
  if (fixed + oprop + ocl > 0) {
    log_.log(2, "  root reduced-cost fixing: %d bounds tightened, %d by objective propagation, %d by objective cliques\n",
             fixed, oprop, ocl);
    restart_check_due_ = true;
  }
  dbg_global("root reduced-cost fixing");
  // MILP_ORB_FIX: the global bounds closed under the root group's orbits. Every global bound (these fixings, the
  // root's propagation and strong branching, conflicts, whose orbital bounds are decisions) holds for every
  // improving point the search keeps (the root's S of orbital_fixing: representatives of the packing orbitopes, of
  // MILP_ORBITOPE_FULL's over the root's rows, which every node's rows extend, and of the lexicographic reduction),
  // and the root group maps that set onto itself: it fixes every column those representatives are defined on
  // (orbital_fixing). So a binary fixed globally fixes its orbit. The root pass in process_impl only sees the bounds
  // the group was detected on, invariant ones; these are the first that are not (the LP's reduced costs). An orbit
  // with a 0 and a 1 means no improving point is left: it is left to the tree.
  const Index no = root_orbs_.num_orbits();
  Index orb = 0;
  for (Index o = 0; o < no; ++o) {
    const Index* b = root_orbs_.cols.data() + root_orbs_.start[o];
    const Index* e = root_orbs_.cols.data() + root_orbs_.start[o + 1];
    if (!p_.is_int[*b] || p_.col_lb[*b] != 0.0 || p_.col_ub[*b] != 1.0) continue;
    bool zero = false, one = false;
    for (const Index* q = b; q < e; ++q) {
      if (gub_[*q] < 0.5) zero = true;
      if (glb_[*q] > 0.5) one = true;
    }
    if (zero == one) continue;
    for (const Index* q = b; q < e; ++q) {
      const Index k = *q;
      if (zero ? gub_[k] < 0.5 : glb_[k] > 0.5) continue;
      if (zero) gub_[k] = 0.0;
      else glb_[k] = 1.0;
      gfix_log_.push_back({k, glb_[k], gub_[k]});
      ++orb;
    }
  }
  if (orb > 0) {
    ofix_root_ += orb;
    ofix_closure_ += orb;
    log_.log(2, "  root orbital fixing: %d binaries fixed with their orbits\n", orb);
    restart_check_due_ = true;
    dbg_global("root orbital fixing");
  }
}

Index Search::obj_clique_fix(double cutoff, std::vector<double>& lb, std::vector<double>& ub,
                             std::vector<Index>& changed) {
  static const bool on = knob("MILP_OBJ_CLIQUES", 1) > 0;
  if (!on || !is_finite(cutoff)) return 0;
  const auto t0 = clock_now();
  const long long nnz = static_cast<long long>(p_.A.nnz());
  if (!ocl_built_) {
    ocl_built_ = true;
    // At most 3e6 list entries (~100 MB with the scratch arrays; a list entry is a row nonzero).
    auto oc = std::make_unique<ObjectiveCliques>(p_, 3000000);
    log_.log(2, "  objective cliques: %d conflict lists, %lld entries%s, %.3fs\n", oc->lists(), oc->entries(),
             oc->truncated() ? " (truncated)" : "",
             std::chrono::duration<double>(clock_now() - t0).count());
    if (oc->lists() > 0) ocl_ = std::move(oc);
  }
  if (!ocl_) return 0;
  // Exact unions of a literal's partners up to about two passes over the matrix per call.
  const Index k = ocl_->propagate(cutoff, lb, ub, changed, 2 * nnz + 100000);
  ++ocl_calls_;
  ocl_fixed_ += k;
  ocl_time_ += std::chrono::duration<double>(clock_now() - t0).count();
  return k;
}

// Objective-clique fixings since the root LP that cut off its solution (the incumbent arrived after the root cut
// loop: deterministic mode syncs the FJ / local MIP points there, or a root heuristic found it): the root is
// processed again with the global bounds (propagation, LP, a few cut rounds; as after root strong branching
// fixings) instead of heuristics and strong branching on the weaker LP. At most 3 times per search.
// hypothyroid-k1, deterministic: 68 fixings at the root node; without this, root strong branching (40 s) and its
// cut rounds came first (67.8 s in all).
bool Search::ocl_root_redo(Worker& w) {
  std::vector<Index> cols;
  std::lock_guard<std::mutex> lk(gfix_mu_);
  cols.swap(ocl_new_);
  if (cols.empty() || ocl_redos_ >= 3 || w.xnode.size() != static_cast<size_t>(p_.num_cols())) return false;
  bool cut = false;
  for (Index j : cols) cut = cut || w.xnode[j] < glb_[j] - 1e-6 || w.xnode[j] > gub_[j] + 1e-6;
  if (!cut) return false;
  ++ocl_redos_;
  log_.log(2, "  root again: %zu columns fixed by objective cliques cut off the root LP solution\n", cols.size());
  for (; w.gfix_seen < gfix_log_.size(); ++w.gfix_seen) {
    const BoundChange& g = gfix_log_[w.gfix_seen];
    w.glb[g.col] = std::max(w.glb[g.col], g.lb);
    w.gub[g.col] = std::min(w.gub[g.col], g.ub);
    w.changed.push_back(g.col);
  }
  root_seeds_.insert(root_seeds_.end(), cols.begin(), cols.end());  // propagated on the next pass
  return true;
}

// Conflict learning by yield (MILP_CONF_YIELD, opt-in): once a worker's conflicts were propagated at 2000 nodes and
// paid off at fewer than one in 500 of them, it learns at every 16th node only, and keeps no trail at the others (mas76: 410k conflicts learned,
// 29 nodes pruned, ~15% of the node time in learning and propagating them). 1: paid off = pruned the node or
// tightened a bound; 2: pruned the node.
bool Search::conf_learn_turn(Worker& w) {
  static const int yield = static_cast<int>(knob("MILP_CONF_YIELD", 0));
  if (yield == 0 || w.conf_calls < 2000) return true;
  if (500 * (yield == 2 ? w.conf_prunes : w.conf_useful) >= w.conf_calls) return true;
  return ++w.conf_skip % 16 == 0;
}

// Conflict gate (MILP_CONF_GATE=1, opt-in; T-0338). On pk1 the pools never fired (250k conflicts learned, one at
// almost every node), on mas76 at 36 conflict uses per 1000 propagations (315k learned, 307 nodes pruned), while
// the learning, its trail, the pools' additions and evictions and their propagation took 13% and 29% of the node
// time (deterministic, 4 threads; MILP_NO_CONFLICT gave the same tree on pk1 and 2% fewer nodes on mas76). Where
// the pool pays it fires at 500 to 20000 uses per 1000 propagations (T-0316). Per worker, in windows of
// MILP_CONF_GATE_WINDOW nodes (default 1000) with the gate open: when the worker learned at least a quarter as
// many conflicts as the window has nodes, and its pool's conflicts tightened a bound or failed fewer than
// MILP_CONF_GATE_RATE times (default 50) per 1000 propagations of the pool, the gate closes: no learning (no
// trail), no conflicts pulled from the other workers, no propagation of the pool, for MILP_CONF_GATE_PAUSE windows'
// worth of nodes (default 4), twice as long with each close in a row (up to 16 times). Then it opens for a window
// again, the re-test: it pulls what the others published meanwhile and learns again; a window that pays resets
// the doubling. MILP_CONF_GATE_TRACE=1 logs each window.
void Search::conf_gate_step(Worker& w) {
  if (!conf_gate_ || !conflicts_ || !w.conf) return;
  static const long long window = std::max(1LL, static_cast<long long>(knob("MILP_CONF_GATE_WINDOW", 1000)));
  static const double rate = knob("MILP_CONF_GATE_RATE", 50);
  static const double pause = std::max(0.0, knob("MILP_CONF_GATE_PAUSE", 4));
  static const bool trace = knob("MILP_CONF_GATE_TRACE", 0) > 0;
  if (w.cg_closed) {
    if (w.nodes < w.cg_until) {
      ++cg_closed_nodes_;
      return;
    }
    w.cg_closed = false;
    ++cg_opens_;
    // The pool's budgets (shares of the LP and row propagation work since the start) take up where they stood
    // at the close: otherwise the work of the pause would buy the re-test a propagation the default never makes.
    w.conf_work += static_cast<long long>(w.cg_share * static_cast<double>(w.lp_work - w.cg_lp0));
    w.clause_work +=
        static_cast<long long>(w.cg_cshare * static_cast<double>(w.lp_work + w.prop_work - w.cg_lp0 - w.cg_prop0));
    w.cg_start = w.nodes, w.cg_calls = w.cg_uses = w.cg_learned = 0;
    return;
  }
  if (w.nodes - w.cg_start < window) return;
  const bool idle = 4 * w.cg_learned >= window && w.cg_calls > 0 &&
                    1000.0 * static_cast<double>(w.cg_uses) < rate * static_cast<double>(w.cg_calls);
  if (trace) {
    log_.log(0, "CONFGATE worker %d nodes %lld calls %lld uses %lld learned %lld pool %zu%s\n", w.tid, w.nodes,
             w.cg_calls, w.cg_uses, w.cg_learned, w.conf->size(), idle ? " close" : "");
  }
  if (idle) {
    w.cg_closed = true;
    w.cg_until = w.nodes + (static_cast<long long>(pause * static_cast<double>(window)) << std::min(w.cg_row, 4));
    w.cg_lp0 = w.lp_work, w.cg_prop0 = w.prop_work;
    ++w.cg_row;
    ++cg_closes_;
    ++cg_closed_nodes_;
  } else {
    w.cg_row = 0;
  }
  w.cg_start = w.nodes, w.cg_calls = w.cg_uses = w.cg_learned = 0;
}

void Search::learn_conflict(Worker& w, LpStatus st, bool use_trail) {
  if (!conflicts_ || !w.conf || !w.learn_node) return;
  // MILP_FARKAS_RECHECK (T-0495), MILP_LP_SAFE_EXACT: the aggregation below is in plain arithmetic, which refused this
  // ray: the node is closed, but nothing is learned from it.
  if (st == LpStatus::Infeasible && w.lp.ray_rechecked()) {
    DualSimplex::count_recheck_unlearned();
    return;
  }
  ConflictOptions o;
  o.max_nnz = conf_max_nnz_;
  // T-0185 (on by default; MILP_CONFLICT_FREEDROP=0 restores the old drop): drop a tiny term on a column with an
  // infinite bound only when it is a cancellation residue (ConflictOptions::free_drop_residue).
  static const bool free_drop_residue = knob("MILP_CONFLICT_FREEDROP", 1) > 0;
  o.free_drop_residue = free_drop_residue;
  int free_kept = 0;  // terms the rule kept in this proof (counted only with the rule on)
  if (free_drop_residue) o.free_kept = &free_kept;
  Conflict c;
  const double co = cutoff(w);
  bool ok = false;
  if (st == LpStatus::Infeasible) {
    if (!w.lp.farkas_proof(w.mult)) return;
    ok = infeasibility_conflict(w.lp, w.mult, p_.cost, p_.is_int, w.glb, w.gub, o, c);
    if (ok) c.cutoff = co;  // global bounds may stem from reduced-cost fixing (valid below the cutoff only)
  } else {
    // c x <= cutoff plus the rows weighted by -y: (c - A^T y) x <= cutoff - y^T b.
    if (!is_finite(co)) return;
    w.mult = w.lp.row_duals();
    for (double& v : w.mult) v = -v;
    ok = derive_conflict(w.lp, w.mult, 1.0, p_.cost, co, p_.is_int, w.glb, w.gub, o, c);
  }
  if (free_kept > 0) {
    ++conf_free_kept_;
    if (ok) ++conf_free_kept_ok_;
  }
  if (!ok) return;
  if (use_trail && prop_conflicts_ && !w.trail.last.empty() && !w.trail.overflow) {
    // The proof's infeasibility, explained through the node's propagation
    // back to the branching decisions, gives a (usually short) clause.
    bool consistent = true;  // the trail must describe the LP's bounds
    for (Index j : c.idx) {
      const int kl = w.trail.last[2 * static_cast<size_t>(j)], ku = w.trail.last[2 * static_cast<size_t>(j) + 1];
      const double l = kl >= 0 ? w.trail.e[kl].val : w.glb[j], u = ku >= 0 ? w.trail.e[ku].val : w.gub[j];
      if (l != w.lp.col_lower(j) || u != w.lp.col_upper(j)) consistent = false;
    }
    if (consistent) {
      w.trail.fail_conflict(&c);
      learn_prop_conflict(w, "LP clause");  // the proof itself is kept too (it prunes more)
      w.trail.fail = BoundTrail::kNone;
    } else {
      ++trail_mismatch_;
    }
  }
  add_conflict(w, std::move(c), st == LpStatus::Infeasible ? "infeasible" : "cutoff");
}

void Search::learn_prop_conflict(Worker& w, const char* what) {
  if (!conflicts_ || !prop_conflicts_ || !w.conf) return;
  static const int max_clauses = static_cast<int>(knob("MILP_PROPCONF_CLAUSES", 2));
  if (genres_ > 0 && w.trail.usable()) {
    GenresOptions go;
    go.max_nnz = conf_max_nnz_;
    Conflict g;
    GenresInfo info;
    ++gr_calls_;
    const auto t0 = clock_now();
    const bool ok = analyze_genres(w.trail, w.prop->rows(), w.prop->row_lb(), w.prop->row_ub(), p_.is_int, w.glb,
                                   w.gub, go, g, &info);
    gr_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(clock_now() - t0).count();
    gr_steps_ += info.steps, gr_reduced_ += info.reduced, gr_mir_ += info.mir;
    if (ok) {
      ++gr_learned_;
      if (info.outcome == GenresInfo::kUip) ++gr_uip_;
      if (info.outcome == GenresInfo::kPartial) ++gr_partial_;
      gr_nnz_ += static_cast<long long>(g.idx.size());
      g.cutoff = std::min(g.cutoff, cutoff(w));  // rows (objective) and global bounds rely on it
      add_conflict(w, std::move(g), "genres");
      if (genres_ == 2) return;
    } else {
      ++gr_fail_[std::min<int>(info.reason, 8)];
    }
  }
  std::vector<Conflict> out;
  analyze_propagation_conflict(w.trail, w.prop->rows(), w.prop->row_lb(), w.prop->row_ub(), p_.is_int, w.glb, w.gub, conf_max_nnz_,
                               max_clauses, out);
  for (Conflict& c : out) {
    c.cutoff = std::min(c.cutoff, cutoff(w));  // global bounds may stem from reduced-cost fixing
    ++prop_conf_learned_, prop_conf_lits_ += static_cast<long long>(c.idx.size());
    add_conflict(w, std::move(c), what);
  }
}

void Search::add_conflict(Worker& w, Conflict&& c, const char* what) {
  if (!debug_sol_.empty()) {
    double obj = 0.0;
    for (Index j = 0; j < p_.num_cols(); ++j) obj += p_.cost[j] * debug_sol_[j];
    if (obj < c.cutoff && c.violated_by(debug_sol_)) {
      log_.log(0, "DEBUG-SOL: conflict (%s, %zu nnz) violated by the optimum (cutoff %.10g)\n", what, c.idx.size(),
               c.cutoff);
    }
  }
  c.owner = w.tid;
  ++conf_learned_;
  ++w.cg_learned;
  static const bool conf_weight = knob("MILP_CONF_WEIGHT", 0.0) > 0.0;
  if (conf_weight || pc_.flat_hybrid) {  // the flat hybrid score uses them too
    // Literals of a clause; of a linear proof the local bounds it relies on (tightened below the
    // root): a positive coefficient uses the lower bound (up direction), a negative one the upper.
    std::vector<Index> cols;
    for (size_t k = 0; k < c.idx.size(); ++k) {
      const Index j = c.idx[k];
      if (!p_.is_int[j]) continue;
      if (c.is_clause()) {
        cols.push_back(2 * j + (c.upper[k] ? 0 : 1));
      } else if (c.val[k] > 0 && w.lb[j] > w.glb[j]) {
        cols.push_back(2 * j + 1);
      } else if (c.val[k] < 0 && w.ub[j] < w.gub[j]) {
        cols.push_back(2 * j);
      }
    }
    w.pc->bump_conflict(cols);
    if (w.det) w.conf_bumps.push_back(std::move(cols));
  }
  auto sp = std::make_shared<const Conflict>(std::move(c));
  w.conf->add(sp, w.nodes);
  if (w.det) w.new_conflicts.push_back(std::move(sp));
  else publish_conflict(sp);
}

void Search::publish_conflict(const std::shared_ptr<const Conflict>& c) {
  std::vector<std::shared_ptr<const Conflict>> dead;  // dropped entries are released after the lock
  {
    std::lock_guard<std::mutex> lk(conf_mu_);
    conf_log_.push_back(c);
    if (conf_log_.size() > 2 * conf_capacity_) {
      const size_t drop = conf_log_.size() / 2;
      const auto mid = conf_log_.begin() + static_cast<std::ptrdiff_t>(drop);
      dead.assign(std::make_move_iterator(conf_log_.begin()), std::make_move_iterator(mid));
      conf_log_.erase(conf_log_.begin(), mid);
      conf_base_ += drop;
    }
    conf_end_.store(conf_base_ + conf_log_.size(), std::memory_order_release);
  }
  // Implications under the global bounds become global bound changes.
  double minact = 0.0;  // MILP_CONF_GLOBAL_EMPTY: a linear conflict's activity at the global bounds before propagation
  {
    std::lock_guard<std::mutex> lk(gfix_mu_);
    if (glb_.empty()) return;
    if (conf_global_empty_ && !c->is_clause()) {
      for (size_t k = 0; k < c->idx.size(); ++k) minact += c->val[k] * (c->val[k] > 0 ? glb_[c->idx[k]] : gub_[c->idx[k]]);
    }
    std::vector<Index> t;
    if (propagate_conflict(*c, p_.is_int, glb_, gub_, &t, nullptr)) {
      for (Index j : t) gfix_log_.push_back({j, glb_[j], gub_[j]});
      dbg_global("global conflict propagation");
      return;
    }
    // No improving solution left. Off (the default): nothing more.
    if (!conf_global_empty_) return;
  }
  global_empty(*c, minact);
}

void Search::global_empty(const Conflict& c, double minact) {
  {
    std::lock_guard<std::mutex> lk(stop_mu_);
    if (gdead_.load()) return;
    // A limit that stopped the search before keeps its status (the search's end); else the answer is final now.
    gdead_final_ = stop_reason_ == Status::Unknown && !sol_limit_hit_.load();
    gdead_lost_ = lost_bound_;
    gdead_.store(true);
  }
  const double inc = incumbent_.load();
  char what[192], at[96];
  if (c.is_clause()) {
    std::snprintf(what, sizeof(what), "a clause of %zu literals, each held by the global bounds", c.idx.size());
  } else {
    // A failed linear conflict has no infinite bound in its activity (one alone tightens nothing to fail with).
    std::snprintf(what, sizeof(what), "%zu nonzeros, activity at the global bounds %.17g above the rhs %.17g by %.3g",
                  c.idx.size(), minact, c.rhs, minact - c.rhs);
  }
  if (is_finite(c.cutoff)) {
    std::snprintf(at, sizeof(at), "its cutoff %.12g, incumbent ", p_.display_sense * (c.cutoff + p_.offset));
  } else {
    std::snprintf(at, sizeof(at), "no cutoff in it, incumbent ");
  }
  if (is_finite(inc)) {
    std::snprintf(at + std::strlen(at), sizeof(at) - std::strlen(at), "%.12g", p_.display_sense * (inc + p_.offset));
  } else {
    std::snprintf(at + std::strlen(at), sizeof(at) - std::strlen(at), "none");
  }
  log_.log(1, "Learned conflict empties the global domain (MILP_CONF_GLOBAL_EMPTY): %s; %s: %s (%.2fs)\n", what, at,
           !gdead_final_ ? "after a limit, whose status stays"
           : is_finite(inc) ? "no better point is left, the search ends" : "no point is left, infeasible",
           timer_.elapsed());
}

void Search::dbg_global(const char* what) {
  if (debug_sol_.empty() || glb_.empty() || !(p_.objective(debug_sol_) - p_.offset < cutoff_.load() - 1e-9)) return;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (debug_sol_[j] < glb_[j] - 1e-6 || debug_sol_[j] > gub_[j] + 1e-6) {
      // With the incumbent the fixing was made under (without the offset, as the "closed" line's): in
      // accept_incumbent, root_rc_fixing runs before the new incumbent's own DEBUG-SOL line.
      log_.log(0, "DEBUG-SOL: %s excludes the optimum globally (col %d = %g, [%g, %g]) inc %.10g\n", what, j,
               debug_sol_[j], glb_[j], gub_[j], incumbent_.load());
      return;
    }
  }
}

void Search::pull_conflicts(Worker& w) {
  // Nothing new since this worker's last look (the common case): no lock. Otherwise the new entries are copied
  // out under the lock and added to the worker's pool after it: the adds (occurrence lists, evictions) were the
  // long part of the critical section, and every worker's every node and every published conflict queued behind
  // them (mas76, pk1 at 4 threads: 5-8% of worker time waiting for this lock).
  if (w.conf_seen == conf_end_.load(std::memory_order_acquire)) return;
  w.conf_new.clear();
  {
    std::lock_guard<std::mutex> lk(conf_mu_);
    w.conf_seen = std::max(w.conf_seen, conf_base_);
    for (; w.conf_seen < conf_base_ + conf_log_.size(); ++w.conf_seen) {
      const auto& c = conf_log_[w.conf_seen - conf_base_];
      if (c->owner != w.tid) w.conf_new.push_back(c);
    }
  }
  for (auto& c : w.conf_new) w.conf->add(std::move(c), w.nodes);
  w.conf_new.clear();
}

const OrbitPartition& Search::node_orbits(Worker& w, const PermGroup& g) {
  if (g.serial == 0 || w.orbs.key != g.serial) {
    g.orbits(p_.num_cols(), w.orbs);
    w.orbs.key = g.serial;
    long long support = 0;
    for (int k = 0; k < g.num_gens(); ++k) support += static_cast<long long>(g.gen(k).size());
    work::add(2 * support);
  }
  return w.orbs;
}

// Orbital fixing (MILP_ORB_FIX): within an orbit of the node's group H, a binary fixed to 0 (or 1) fixes the
// whole orbit to 0 (1), then the rows propagate again, until nothing changes. When this is valid (Ostrowski,
// Linderoth, Rossi and Smriglio, "Orbital branching", Math. Prog. 2011; Margot, "Symmetry in integer linear
// programming", 2010; the task's notes, T-0273):
//  - S = the model's points in the node's branching region (its branching bounds and the orbital branching's
//    down bounds) with an objective below the cutoff that satisfy the orbitopes' constraints (packing orbitopes:
//    columns lexicographically decreasing over the packing rows; MILP_ORBITOPE_FULL: non-increasing over the node's
//    rows, orb_rows, an order that depends on the node's path only, not on the point) and those of the
//    lexicographic reduction (MILP_LEXRED: x >=lex gamma(x) for its involutions). Each of these constraints reads
//    the columns of one generator component only, and its component's generators are all marked used
//    (detect_packing_orbitopes, packing and full orbitopes alike; detect_lex_involutions). A component holds the
//    whole support of each of its generators, so the root's group (the generators not used) moves none of those
//    columns: it fixes every column that an orbitope or the lexicographic reduction reads.
//    S is invariant under H: H preserves the model, the costs and the bounds, and h x agrees with x on every column
//    those constraints read, so x satisfies them if and only if h x does; a down child bounds a whole orbit of its
//    parent's group, which it keeps;
//    an up child on j keeps a subgroup that fixes j (the generators of its parent's that fix j, MILP_ORB_FIX=1, or
//    stabilizer()'s Schreier generators, MILP_ORB_FIX=2), and a subgroup never breaks an orbit bound.
//    Since those columns are alone in their orbits, these fixings never bound one of them: they add no row to
//    orb_rows and leave the orbitopes' and the lexicographic reduction's representatives where they are.
//  - Every bound the node holds removes no point of S: the path, propagation, reduced-cost fixing, conflicts (their
//    literals are bounds; these fixings go on the trail as decisions), global fixings, orbitopal fixing and the
//    lexicographic reduction's propagation (valid on their sets), strong branching's node fixings from plain probes.
//  - Then x_k <= u on S gives x_h(k) <= u on S for h in H (h^-1 x is in S for x in S), so no point of S is lost, and
//    an orbit with a 0 and a 1 means S is empty. Orbital branching keeps an image of every point of S in a child.
//    The debug check reads the node's own point (dbg_point: with MILP_ORBITOPE_FULL the optimum sorted by the node's
//    rows), which is in S unless an earlier judged line fired.
// Not carried: bounds that hold only for representatives (another symmetry method's, unless its group is kept out
// of H, as the orbitopes' and the lexicographic reduction's are), bounds under a group that does not preserve the region (the root's group below an
// up branch; the node's group in an up probe), and the infeasibility of an orbital down probe, which proves no
// point of S has x_O <= floor(v), not x_j >= ceil(v) (select_branch branches on j instead of fixing it). Binaries
// only (general integer and continuous orbits are not handled).
bool Search::orbital_fixing(Worker& w, const PermGroup& g, bool trail_on, long long* fixed, Index* bad) {
  *bad = -1;
  const OrbitPartition& op = node_orbits(w, g);
  const Index no = op.num_orbits();
  std::vector<Index>& tight = w.orb_tight;
  for (int round = 0; round < 16; ++round) {
    tight.clear();
    for (Index o = 0; o < no; ++o) {
      const Index* b = op.cols.data() + op.start[o];
      const Index* e = op.cols.data() + op.start[o + 1];
      // The generators preserve types and model bounds: an orbit is all binaries or none.
      if (!p_.is_int[*b] || p_.col_lb[*b] != 0.0 || p_.col_ub[*b] != 1.0) continue;
      Index zero = -1, one = -1;
      for (const Index* q = b; q < e; ++q) {
        if (w.ub[*q] < 0.5) zero = *q;
        if (w.lb[*q] > 0.5) one = *q;
      }
      if (zero >= 0 && one >= 0) {
        *bad = one;
        for (Index k : tight) w.changed.push_back(k);  // reset with the node's other changes
        return false;
      }
      if (zero < 0 && one < 0) continue;
      for (const Index* q = b; q < e; ++q) {
        const Index k = *q;
        if (zero >= 0 && w.ub[k] > 0.5) {
          w.ub[k] = 0.0;
          if (trail_on) w.trail.push(k, true, 0.0, BoundTrail::kDecision);
          tight.push_back(k);
        } else if (one >= 0 && w.lb[k] < 0.5) {
          w.lb[k] = 1.0;
          if (trail_on) w.trail.push(k, false, 1.0, BoundTrail::kDecision);
          tight.push_back(k);
        }
      }
    }
    if (tight.empty()) return true;
    *fixed += static_cast<long long>(tight.size());
    for (Index k : tight) w.changed.push_back(k);
    w.prop->trail = trail_on ? &w.trail : nullptr;
    w.tightened.clear();
    const bool ok = w.prop->propagate(w.lb, w.ub, tight, w.tightened);
    w.prop->trail = nullptr;
    w.prop_work += w.prop->last_work;
    work::add(w.prop->last_work);
    for (Index j : w.tightened) w.changed.push_back(j);
    if (!ok) {
      if (trail_on) learn_prop_conflict(w, "propagation");
      return false;
    }
    if (w.tightened.empty()) return true;
  }
  return true;
}

bool Search::propagate_node(Worker& w) {
  BoundTrail* trail = w.trail.last.empty() || !w.learn_node ? nullptr : &w.trail;
  w.prop->trail = trail;
  if (impl_) {
    w.impl_fired = false;
    if (w.impl_stamp.size() != impl_->bins.size()) w.impl_stamp.assign(impl_->bins.size(), 0), w.impl_call = 0;
    if (w.impl_gdone.size() != impl_->bins.size()) w.impl_gdone.assign(impl_->bins.size(), 0);
    if (++w.impl_call == 0) std::fill(w.impl_stamp.begin(), w.impl_stamp.end(), 0u), w.impl_call = 1;
  }
  const bool ok = propagate_node_impl(w, trail);
  w.prop->trail = nullptr;
  if (impl_ && w.impl_fired) {
    ++impl_nodes_;
    if (!ok) ++impl_pruned_;
  }
  return ok;
}

// MILP_IMPL_PROP: the stored implications of the binaries in w.impl_cands that the node has fixed (each once per
// node; the binaries they fix in turn too): bounds tightened in w.lb / w.ub with kImpl trail entries, the columns
// appended to w.impl_out and w.changed. False: a bound crossed (the node is infeasible; the trail's failure is the
// crossing). Continuous bounds as the row propagator takes them: crossing beyond the feasibility tolerance,
// meaningful changes only.
bool Search::impl_apply(Worker& w, BoundTrail* trail) {
  const ImplStore& s = *impl_;
  static const double ce = [] { const char* v = std::getenv("MILP_PROP_CONT_EPS"); return v ? std::atof(v) : 1e-3; }();
  long long work = 0, applied = 0;
  bool ok = true;
  for (size_t q = 0; q < w.impl_cands.size() && ok; ++q) {
    const Index j = w.impl_cands[q];
    ++work;
    const Index b = s.bin_of[j];
    if (b < 0 || w.impl_stamp[b] == w.impl_call || w.lb[j] != w.ub[j]) continue;
    w.impl_stamp[b] = w.impl_call;
    if (w.impl_gdone[b] && w.glb[j] == w.gub[j]) continue;  // applied to the global bounds already
    const int v = w.lb[j] > 0.5 ? 1 : 0;
    const int lvl = trail ? trail->bound_level(j, v == 0) : 0;
    for (const ImplStore::Entry* e = s.begin(j, v); e != s.end(j, v); ++e) {
      ++work;
      const Index c = e->col;
      const double ol = w.lb[c], ou = w.ub[c];
      double l = ol, u = ou;
      if (e->upper) {
        if (!(e->bound < ou)) continue;
        u = e->bound;
      } else {
        if (!(e->bound > ol)) continue;
        l = e->bound;
      }
      const bool is_int = p_.is_int[c];
      const bool cross = l > u + (is_int ? 0.0 : kFeasTol * (1.0 + std::abs(l)));
      if (!cross && !is_int) {
        const bool finite = std::abs(ol) <= 1e12 && std::abs(ou) <= 1e12;
        const double eps = finite ? ce * std::max(ou - ol, 1e-3) : ce * (1.0 + std::abs(e->bound));
        if (e->upper ? u > ou - eps : l < ol + eps) continue;
        if (l > u) continue;  // crossing within the tolerance: left as it is
      }
      if (trail) trail->push(c, e->upper, e->bound, BoundTrail::kImpl, 2 * j + v, nullptr, lvl);
      ++applied;
      if (cross) {
        if (trail) trail->fail_crossing(c);
        ok = false;
        break;
      }
      w.lb[c] = l, w.ub[c] = u;
      w.changed.push_back(c);
      w.impl_out.push_back(c);
      if (l == u && s.bin_of[c] >= 0) w.impl_cands.push_back(c);
    }
  }
  work::add(work);
  if (applied > 0) impl_applied_ += applied, w.impl_fired = true;
  return ok;
}

// MILP_IMPL_PROP: after a pass of the rows (or of the conflicts and the rows), the implications of the binaries
// among w.impl_cands, then the rows from the bounds they tightened, and again while the rows fix binaries. The
// columns tightened are appended to w.tightened (the conflicts' seeds). False: the node is infeasible.
bool Search::impl_rounds(Worker& w, BoundTrail* trail) {
  for (;;) {
    w.impl_out.clear();
    const bool ok = impl_apply(w, trail);
    w.impl_cands.clear();
    if (!ok) return false;
    if (w.impl_out.empty()) return true;
    w.tightened.insert(w.tightened.end(), w.impl_out.begin(), w.impl_out.end());
    w.impl_rows.clear();
    const bool rows_ok = w.prop->propagate(w.lb, w.ub, w.impl_out, w.impl_rows);
    w.prop_work += w.prop->last_work;
    work::add(w.prop->last_work);
    for (Index c : w.impl_rows) w.changed.push_back(c);
    w.tightened.insert(w.tightened.end(), w.impl_rows.begin(), w.impl_rows.end());
    if (!rows_ok) return false;
    w.impl_cands.swap(w.impl_rows);
  }
}

// MILP_IMPL_PROP: the binaries among the global bound changes just picked up (w.impl_gnew) that are now fixed
// globally: their implications hold for every point the search has to find, so they tighten this worker's global
// bounds (and the binaries they fix in turn theirs). A bound that would cross is left (no improving point is left;
// the nodes find that themselves). The columns go to w.changed (reset to the global bounds before the next node).
void Search::impl_global(Worker& w) {
  const ImplStore& s = *impl_;
  if (w.impl_gdone.size() != s.bins.size()) w.impl_gdone.assign(s.bins.size(), 0);
  static const double ce = [] { const char* v = std::getenv("MILP_PROP_CONT_EPS"); return v ? std::atof(v) : 1e-3; }();
  const bool dbg = !debug_sol_.empty() && p_.objective(debug_sol_) - p_.offset < cutoff(w) - 1e-9;
  long long work = 0, applied = 0;
  for (size_t q = 0; q < w.impl_gnew.size(); ++q) {
    const Index j = w.impl_gnew[q];
    ++work;
    const Index b = s.bin_of[j];
    if (b < 0 || w.impl_gdone[b] || w.glb[j] != w.gub[j]) continue;
    w.impl_gdone[b] = 1;
    const int v = w.glb[j] > 0.5 ? 1 : 0;
    for (const ImplStore::Entry* e = s.begin(j, v); e != s.end(j, v); ++e) {
      ++work;
      const Index c = e->col;
      const double ol = w.glb[c], ou = w.gub[c];
      double l = ol, u = ou;
      if (e->upper) {
        if (!(e->bound < ou)) continue;
        u = e->bound;
      } else {
        if (!(e->bound > ol)) continue;
        l = e->bound;
      }
      if (l > u) continue;
      if (!p_.is_int[c]) {
        const bool finite = std::abs(ol) <= 1e12 && std::abs(ou) <= 1e12;
        const double eps = finite ? ce * std::max(ou - ol, 1e-3) : ce * (1.0 + std::abs(e->bound));
        if (e->upper ? u > ou - eps : l < ol + eps) continue;
      }
      if (dbg && std::abs(debug_sol_[j] - v) < 0.5 && (debug_sol_[c] < l - 1e-6 || debug_sol_[c] > u + 1e-6)) {
        log_.log(0, "DEBUG-SOL: implication store (col %d = %d, global) excludes the optimum globally (col %d = %g, [%g, %g]) inc %.10g\n",
                 j, v, c, debug_sol_[c], l, u, incumbent_.load());
      }
      ++applied;
      w.glb[c] = l, w.gub[c] = u;
      w.changed.push_back(c);
      if (l == u && s.bin_of[c] >= 0) w.impl_gnew.push_back(c);
    }
  }
  w.impl_gnew.clear();
  work::add(work);
  if (applied > 0) impl_global_ += applied;
}

// MILP_IMPL_PROP=1 (2: continuous bounds too): the implication store, built at the start of the tree (main search
// only) from the global bounds, within presolve probing's work limit (min(5e8, 5e7 + 2000 nnz)) and a size cap of
// MILP_IMPL_PROP_MAXMB megabytes (default 64, 4M implications: the probing stops there, and the literals not
// probed by then get none). Integer columns only at 1: on continuous ones the store grew largest (T-0264:
// neos-4722843-widden 4.9M of 20M), and the measured gains were fixings and closed nodes; the probes still use the
// continuous bounds to find integer ones. A literal whose probe fails fixes its binary globally to the other value.
void Search::build_impl_store_now() {
  static const int level = static_cast<int>(knob("MILP_IMPL_PROP", 0));
  if (level <= 0 || !opts_.sub_mip_heuristics || p_.num_cols() == 0) return;
  std::vector<double> lb, ub;
  {
    std::lock_guard<std::mutex> lk(gfix_mu_);
    if (glb_.empty()) return;
    lb = glb_, ub = gub_;
  }
  ImplStoreOptions o;
  o.work_limit = static_cast<long long>(std::min(5e8, 5e7 + 2000.0 * static_cast<double>(p_.A.nnz())));
  static const double max_mb = knob("MILP_IMPL_PROP_MAXMB", 64.0);
  o.max_entries = static_cast<size_t>(std::max(0.0, max_mb) * 1048576.0 / sizeof(ImplStore::Entry));
  o.keep_continuous = level >= 2;
  auto s = std::make_unique<ImplStore>(build_impl_store(prop_problem(), prop_rows(), lb, ub, o, [this] {
    return stop_.load() || timer_.elapsed() > params_.time_limit;
  }));
  work::add(s->work);
  log_.log(1, "Implication store: %zu binaries, %lld of %lld literals probed, %zu infeasible, %zu kept (%lld binary, "
           "%lld integer, %lld continuous; %lld contrapositives), %lld by one row, %lld continuous dropped, %.1f MB%s, "
           "work %lld, %.2fs\n", s->bins.size(), s->probed, s->literals, s->infeasible_lits.size(), s->size(), s->kept_bin,
           s->kept_int, s->kept_cont, s->kept_contra, s->direct, s->dropped_cont, static_cast<double>(s->bytes()) / 1048576.0,
           s->truncated_size ? ", size cap reached" : s->truncated_work ? ", work limit reached" : "", s->work, s->seconds);
  // DEBUG-SOL: the implications of the optimum's literals must hold at it (while it is better than the cutoff).
  if (!debug_sol_.empty() && p_.objective(debug_sol_) - p_.offset < cutoff_.load() - 1e-9) {
    bool inside = true;
    for (Index j = 0; j < p_.num_cols() && inside; ++j) inside = debug_sol_[j] >= lb[j] - 1e-6 && debug_sol_[j] <= ub[j] + 1e-6;
    for (size_t b = 0; b < s->bins.size() && inside; ++b) {
      const Index j = s->bins[b];
      const int v = debug_sol_[j] > 0.5 ? 1 : 0;
      for (const ImplStore::Entry* e = s->begin(j, v); e != s->end(j, v); ++e) {
        const double x = debug_sol_[e->col];
        if (e->upper ? x > e->bound + 1e-6 : x < e->bound - 1e-6) {
          log_.log(0, "DEBUG-SOL: implication store (col %d = %d) excludes the optimum globally (col %d = %g, [%s %g]) inc %.10g\n",
                   j, v, e->col, x, e->upper ? "<=" : ">=", e->bound, incumbent_.load());
          inside = false;
          break;
        }
      }
    }
    for (size_t L : s->infeasible_lits) {
      const Index j = s->bins[L / 2];
      if (inside && std::abs(debug_sol_[j] - static_cast<double>(L % 2)) < 0.5) {
        log_.log(0, "DEBUG-SOL: implication store: probing col %d = %d failed, excludes the optimum globally (col %d = %g, "
                 "[%g, %g]) inc %.10g\n", j, static_cast<int>(L % 2), j, debug_sol_[j], 1.0 - static_cast<double>(L % 2),
                 1.0 - static_cast<double>(L % 2), incumbent_.load());
        break;
      }
    }
  }
  // Infeasible literals: global fixings (not when both literals of a binary failed: no improving point is left
  // there, which the tree finds itself).
  if (!s->infeasible_lits.empty()) {
    std::lock_guard<std::mutex> lk(gfix_mu_);
    const std::vector<size_t>& inf = s->infeasible_lits;  // ascending
    for (size_t k = 0; k < inf.size(); ++k) {
      const size_t L = inf[k];
      const bool both = (L % 2 == 0 && k + 1 < inf.size() && inf[k + 1] == L + 1) || (L % 2 == 1 && k > 0 && inf[k - 1] == L - 1);
      if (both) continue;
      const Index j = s->bins[L / 2];
      const double x = 1.0 - static_cast<double>(L % 2);
      if (glb_[j] == x && gub_[j] == x) continue;
      glb_[j] = gub_[j] = x;
      gfix_log_.push_back({j, x, x});
    }
    dbg_global("implication store (infeasible literals)");
  }
  if (s->size() > 0) impl_ = std::move(s);
}

bool Search::propagate_node_impl(Worker& w, BoundTrail* trail) {
  // Rows and conflicts alternately, each seeded with what the other tightened.
  w.tightened.clear();
  const bool rows_ok0 = w.prop->propagate(w.lb, w.ub, w.seeds, w.tightened);
  w.prop_work += w.prop->last_work;
  work::add(w.prop->last_work);
  if (!rows_ok0) {
    for (Index j : w.tightened) w.changed.push_back(j);
    return false;
  }
  for (Index j : w.tightened) w.changed.push_back(j);
  if (impl_) {
    // The binaries the path and the rows fixed.
    w.impl_cands.assign(w.seeds.begin(), w.seeds.end());
    w.impl_cands.insert(w.impl_cands.end(), w.tightened.begin(), w.tightened.end());
    if (!impl_rounds(w, trail)) return false;
  }
  if (!conflicts_ || w.conf->size() == 0 || w.cg_closed) return true;
  // Budget: a share of the worker's LP work (iterations x LP size) so far,
  // from 20% up to 200% as the conflicts prune more of the nodes they are tried on.
  const double hit_rate = static_cast<double>(w.conf_prunes + 1) / static_cast<double>(w.conf_calls + 50);
  // MILP_CONF_YIELD: the floors drop to 2% (they were the cost where conflicts never pay: mas76 ~8% of node time).
  static const double floor_scale = knob("MILP_CONF_YIELD", 0) != 0 ? 0.1 : 1.0;
  const double share = std::min(2.0, 0.2 * floor_scale + 20.0 * hit_rate);
  const long long budget = static_cast<long long>(share * static_cast<double>(w.lp_work)) + 1000 - w.conf_work;
  w.conf->work_limit = budget <= 0 ? -1 : std::min<long long>(budget, 200000);
  // Clauses (watched literals) are cheaper per useful implication: a separate
  // budget relative to LP and row propagation work, from 10% up to 200% as
  // they imply bounds or prune at more of the nodes.
  const double clause_rate = static_cast<double>(w.clause_hits + 1) / static_cast<double>(w.clause_calls + 50);
  const double clause_share = std::min(2.0, 0.1 * floor_scale + 20.0 * clause_rate);
  const long long cbudget =
      static_cast<long long>(clause_share * static_cast<double>(w.lp_work + w.prop_work)) + 1000 - w.clause_work;
  w.conf->clause_work_limit = cbudget <= 0 ? -1 : std::min<long long>(cbudget, 200000);
  if (budget > 0) ++w.conf_calls;
  if (cbudget > 0) ++w.clause_calls;
  if (budget > 0 || cbudget > 0) ++w.cg_calls;
  w.cg_share = share, w.cg_cshare = clause_share;
  bool clause_hit = false, useful = false;
  std::vector<Index> seeds = w.seeds;
  seeds.insert(seeds.end(), w.tightened.begin(), w.tightened.end());
  for (int pass = 0; pass < 4 && !seeds.empty(); ++pass) {
    w.ctight.clear();
    const bool ok = w.conf->propagate(p_.is_int, w.glb, w.gub, w.lb, w.ub, seeds, w.ctight, w.nodes, trail);
    w.conf_work += w.conf->last_work();
    w.clause_work += w.conf->last_clause_work();
    w.cg_uses += w.conf->last_hits();
    work::add(w.conf->last_work() + w.conf->last_clause_work());
    if (w.conf->last_clause_hits() > 0 && !clause_hit) clause_hit = true, ++w.clause_hits;
    for (Index j : w.ctight) w.changed.push_back(j);
    if ((!ok || !w.ctight.empty()) && !useful) useful = true, ++w.conf_useful;
    if (!ok) {
      ++conf_pruned_;
      ++w.conf_prunes;
      return false;
    }
    if (w.ctight.empty()) break;
    w.tightened.clear();
    const bool rows_ok = w.prop->propagate(w.lb, w.ub, w.ctight, w.tightened);
    w.prop_work += w.prop->last_work;
    work::add(w.prop->last_work);
    for (Index j : w.tightened) w.changed.push_back(j);
    if (!rows_ok) {
      ++conf_pruned_;
      ++w.conf_prunes;
      return false;
    }
    if (impl_) {
      // The binaries the conflicts and the rows fixed.
      w.impl_cands.assign(w.ctight.begin(), w.ctight.end());
      w.impl_cands.insert(w.impl_cands.end(), w.tightened.begin(), w.tightened.end());
      if (!impl_rounds(w, trail)) {
        ++conf_pruned_;
        ++w.conf_prunes;
        return false;
      }
    }
    seeds = w.tightened;
  }
  return true;
}

double Search::probe(Worker& w, Index j, double lb, double ub, double obj, const Basis& basis, bool* exact,
                     bool bound, ProbePoint* pt, const std::vector<Index>* extra, double* child_bound) {
  DualSimplex& lp = w.lp;
  w.ensure_state();
  const double old_lb = lp.col_lower(j), old_ub = lp.col_upper(j);
  lp.set_col_bounds(j, lb, ub);
  if (extra) {
    w.probe_saved.clear();
    for (Index k : *extra) {
      w.probe_saved.emplace_back(lp.col_lower(k), lp.col_upper(k));
      lp.set_col_bounds(k, lp.col_lower(k), ub);
    }
  }
  lp.restore_state(w.state);
  LpOptions opt;
  opt.tol = params_.tol;
  opt.iteration_limit = w.probe_limit;
  opt.objective_cutoff = cutoff(w);
  opt.time_limit = params_.time_limit - timer_.elapsed();
  const long long it0 = lp.iterations();
  const LpStatus st = lp.solve(opt);
  lp_iters_ += lp.iterations() - it0;
  w.sb_iters += lp.iterations() - it0;
  sb_iters_ += lp.iterations() - it0;
  ++sb_probes_;
  double gain;
  if (child_bound) *child_bound = -kInf;
  if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) {
    carry_decision(lp, st, kCarrySbBound, 0.0, opt.objective_cutoff, w.node_id, w.node_depth + 1);
    if (st == LpStatus::Infeasible && lp.farkas_within_tol()) DualSimplex::count_farkas_tol_child();
    gain = kInf;
  } else if (st == LpStatus::Optimal || st == LpStatus::IterationLimit) {
    double z = lp.objective();
    // An optimal probe at or above the cutoff prunes its child, and its gain may become a bound: both only as
    // far as the probe's safe bound confirms its objective.
    bool below = false;
    if (st == LpStatus::Optimal && (bound || z >= cutoff(w))) z = lp_bound(lp, &below, -1);
    gain = st == LpStatus::Optimal && z >= cutoff(w) ? kInf : std::max(z - obj, 0.0);
    if (child_bound && bound && st == LpStatus::Optimal && is_finite(gain)) *child_bound = z;
    if (gain == kInf) carry_decision(lp, st, kCarrySbBound, z, cutoff(w), w.node_id, w.node_depth + 1);
    else if (carry_on_ && !debug_sol_.empty() && st == LpStatus::Optimal)
      carry_bound_check(lp, carry_charge(lp, st), z, "strong-branching child", w.node_id, w.node_depth + 1);
  } else {
    gain = 0.0;
  }
  *exact = st == LpStatus::Optimal;
  if (pt) {
    pt->ok = st == LpStatus::Optimal && is_finite(gain);
    pt->limit = st == LpStatus::IterationLimit;
    if (pt->ok) {
      // The point's own objective (a gain from the safe bound may lie below it).
      pt->gain = std::max(lp.objective() - obj, 0.0);
      const double* x = lp.x();
      pt->x.resize(w.scored.size());
      for (size_t i = 0; i < w.scored.size(); ++i) pt->x[i] = x[w.scored[i].j];
    }
  }
  // Opt-in (MILP_SB_CONFLICT=1): dual proof of the pruned child (its bound change is not on the
  // trail: no clause). Like MILP_SB_BOUNDS, neutral on miplib_dev / dev set and no help on the targets.
  static const bool sb_conf = std::getenv("MILP_SB_CONFLICT") != nullptr;
  if (sb_conf && (st == LpStatus::Infeasible || st == LpStatus::CutoffReached)) learn_conflict(w, st, false);
  static const bool check_lp = std::getenv("MILP_CHECK_LP") != nullptr;
  if (check_lp && !is_finite(gain)) {
    // Debug: verify the probe's infeasibility/cutoff claim with a fresh LP (all rows incl. cuts).
    std::vector<double> clb(p_.num_cols()), cub(p_.num_cols());
    for (Index k = 0; k < p_.num_cols(); ++k) clb[k] = lp.col_lower(k), cub[k] = lp.col_upper(k);
    const SparseMatrix R = lp.unscaled_rows();
    std::vector<double> rlb(lp.num_rows()), rub(lp.num_rows());
    for (Index i = 0; i < lp.num_rows(); ++i) rlb[i] = -lp.var_upper(lp.num_cols() + i), rub[i] = -lp.var_lower(lp.num_cols() + i);
    DualSimplex fresh;
    fresh.load(R.transpose(), p_.cost, clb, cub, rlb, rub);
    fresh.set_safe_strict(!p_.bilinear.empty());
    fresh.set_integer_columns(p_.is_int);
    LpOptions o2;
    o2.perturb = false;
    const LpStatus st2 = fresh.solve(o2);
    if (st2 == LpStatus::Optimal && fresh.objective() < cutoff(w) - 1e-6) {
      log_.log(0, "PROBE MISMATCH var %d [%g,%g]: probe %s, fresh optimal %.10g < cutoff %.10g\n", j, lb, ub,
               to_string(st), fresh.objective(), cutoff(w));
      static std::atomic<bool> dumped{false};
      const char* dump = std::getenv("MILP_DUMP_LP");
      if (dump && !dumped.exchange(true)) {
        // n m / cost / col bounds / row bounds / CSR rows / start basis / options
        std::FILE* f = std::fopen(dump, "w");
        const Index n = p_.num_cols(), m = lp.num_rows();
        std::fprintf(f, "%d %d\n", n, m);
        for (Index k = 0; k < n; ++k) std::fprintf(f, "%.17g %.17g %.17g\n", p_.cost[k], clb[k], cub[k]);
        for (Index i = 0; i < m; ++i) std::fprintf(f, "%.17g %.17g\n", rlb[i], rub[i]);
        std::fprintf(f, "%d\n", R.nnz());
        for (Index i = 0; i < m; ++i)
          for (Index k = R.begin(i); k < R.end(i); ++k) std::fprintf(f, "%d %d %.17g\n", i, R.index[k], R.value[k]);
        const Basis& b0 = w.state.status.empty() ? basis : Basis{w.state.status};
        for (VarStatus v : b0.status) std::fprintf(f, "%d ", static_cast<int>(v));
        std::fprintf(f, "\n%.17g %lld\n", cutoff(w), opt.iteration_limit);
        std::fclose(f);
        log_.log(0, "  dumped LP to %s\n", dump);
      }
    }
  }
  lp.set_col_bounds(j, old_lb, old_ub);
  if (extra) {
    for (size_t k = 0; k < extra->size(); ++k) lp.set_col_bounds((*extra)[k], w.probe_saved[k].first, w.probe_saved[k].second);
  }
  return gain;
}

Index Search::select_branch(Worker& w, double obj, const Basis& basis) {
  static const bool no_sb = std::getenv("MILP_NO_SB") != nullptr;
  static const int sb_dyn = static_cast<int>(knob("MILP_SB_DYN", 2));
  static const int kReliability = static_cast<int>(knob("MILP_REL", 4));
  static const int kMaxProbes = no_sb ? 0 : static_cast<int>(knob("MILP_MAXPROBES", 8));
  static const int kLookahead = static_cast<int>(knob("MILP_LOOKAHEAD", 4));
  // Dynamic strong branching effort (SCIP-like), opt-in MILP_SB_DYN=1: probe iteration limit twice
  // the worker's average node LP (at least MILP_PROBE_ITERS, at most 500), reliability between
  // kMinRel and kReliability by the share of strong branching iterations in the worker's LP work
  // (full while below half of the node LP iterations + 10000, kMinRel above all of them). Not the
  // default: piperout-08 / rmatr100-p10 / mc11 1.2-1.8x slower at 60 s / 2 threads (longer probes on
  // expensive LPs); with MILP_REL=8 drayage-25-23 0/3 solved (degenerate probes), kasai's bound at
  // 60 s better (gap 0.03-0.06% vs 0.07%) but still unsolved. MILP_SB_DYN=2 (default): the reliability
  // part only (miplib_wide_core, 120 s, 4 threads, seeds 1-2: solved 109 -> 114 of 126, shifted
  // geomean 0.975x); 3: the iteration limit only; 0: off.
  static const long long kProbeIters = static_cast<long long>(knob("MILP_PROBE_ITERS", 100));
  static const int kMinRel = static_cast<int>(knob("MILP_REL_MIN", 1));
  int reliability = kReliability;
  w.probe_limit = kProbeIters;
  if (sb_dyn == 1 || sb_dyn == 3) {
    const double avg = w.tree_lps > 0 ? static_cast<double>(w.tree_iters) / static_cast<double>(w.tree_lps) : 0.0;
    w.probe_limit = std::clamp<long long>(static_cast<long long>(2.0 * avg), kProbeIters, std::max<long long>(kProbeIters, 500));
  }
  if (sb_dyn == 1 || sb_dyn == 2) {
    // MILP_SB_BUDGET = b (default 1): the strong branching iterations allowed per tree LP iteration. Probes are 21%
    // of the time below the root on the 240 set (node LPs 34%), over 25% on 74 instances.
    const double sb = static_cast<double>(w.sb_iters);
    double tree = sb_budget_ * (static_cast<double>(w.tree_iters) + 10000.0);
    // MILP_SB_STOP (T-0306, 0 off): beyond the budget the threshold is 0 (no probes, sb_reliability). 1: popso's
    // budget above; 2: the one SCIP and HiGHS share (sb_budget_shared), this worker's part of it. Root probes are not
    // charged: the root runs in its own worker (the tree's workers start from zero), and the root itself is never
    // stopped (its worker's counts are the root's).
    const bool stop = sb_stop_ > 0 && w.node_depth > 0;
    if (stop && sb_stop_ == 2) {
      tree = sb_budget_shared(static_cast<double>(w.tree_iters), static_cast<double>(root_sb_base_),
                              opts_.restarts_done + opts_.tree_restarts_done, w.det ? det_workers_ : threads_);
    }
    reliability = sb_reliability(sb, tree, kReliability, kMinRel, stop);
    if (stop && sb > tree) ++sb_stop_nodes_;
  }
  ++sb_calls_;
  // Solution hunting (MILP_HUNT): no probes; the unreliable candidates keep the pseudocost scores they have.
  const bool hunt = hunt_on_.load(std::memory_order_relaxed);
  if (hunt) ++hunt_branchings_;
  // Dual degeneracy (SCIP's degeneracy-aware hybrid branching, below the root): degeneracy d = share of
  // the nonbasic variables (structurals and logicals, fixed ones excluded) with a zero reduced cost,
  // ratio = (basic + zero-reduced-cost nonbasic variables) / rows (size of the optimal face). Factor
  // 10^(10 (d - 0.7)) for d >= 0.8, times 10 ratio for ratio >= 2; from factor 10 on the node's probes
  // would mostly measure other vertices of the same optimal face (zero gains): no strong branching.
  // Opt-in (MILP_DEGEN_SB=1): miplib_dev 0.91 but timtab1 1.7-1.9x the nodes on 2 of 3 seeds.
  static const bool degen_sb = knob("MILP_DEGEN_SB", 0) > 0;
  int max_probes = hunt ? 0 : kMaxProbes;
  double degen_factor = 1.0;
  if (degen_sb && w.node_depth > 0 && max_probes > 0) {
    const Index n = w.lp.num_cols(), m = w.lp.num_rows();
    long long nonbasic = 0, zero = 0;
    for (Index k = 0; k < n + m; ++k) {
      const VarStatus vs = w.lp.status(k);
      if (vs == VarStatus::Basic || w.lp.var_lower(k) == w.lp.var_upper(k)) continue;
      ++nonbasic;
      if (std::abs(w.lp.reduced_cost(k)) <= 1e-9) ++zero;
    }
    const double degeneracy = nonbasic > 0 ? static_cast<double>(zero) / static_cast<double>(nonbasic) : 0.0;
    const double ratio = m > 0 ? static_cast<double>(m + zero) / static_cast<double>(m) : 1.0;
    double factor = 1.0;
    if (degeneracy >= 0.8) factor = std::pow(10.0, 10.0 * (degeneracy - 0.7));
    if (ratio >= 2.0) factor *= 10.0 * ratio;
    if (factor >= 10.0) {
      max_probes = 0;
      ++sb_degen_skips_;
    }
    degen_factor = factor;
  }
  // MILP_SB_FIX: 0 (default) a candidate with a cut-off child is branched on at once; 1 its other side becomes a
  // bound at this node and probing goes on; 2 as 1, and when a pass fixed something the node LP is solved again
  // and the selection starts over on the new point (as SCIP's "reduced domain" result), up to
  // MILP_SB_FIX_PASSES times per node; 3 as 2, with the pass ending at its first fixing.
  static const int sb_fix_mode = static_cast<int>(knob("MILP_SB_FIX", 0));
  static const int sb_fix_passes = static_cast<int>(knob("MILP_SB_FIX_PASSES", sb_fix_mode >= 3 ? 8 : 3));
  // MILP_SB_FIX_SHARE=1 (trial): the passes of a node share one probe budget (each pass had its own:
  // ns1208400 8.1k -> 25.9k probes under mode 3 with half the nodes).
  static const bool sb_fix_share = knob("MILP_SB_FIX_SHARE", 0) > 0;
  int probes_carry = 0;
  int sbr_pass = 0;
  const Basis* bp = &basis;
sbr_again:
  int pass_fixed = 0;  // fixings of this pass (mode 3 ends the pass at the first: 3 or 5 per pass were no better)
  double ps_scale = 1.0;
  const double gap = cutoff(w) - obj;
  const BranchScoreRule rule = w.pc->score_rule(gap);
  bool used_aps = false;
  bool used_flat = false;
  w.pc->scores(w.fracs, reliability, w.scored, &w.est_sum, &ps_scale, degen_factor, rule, &used_aps, &used_flat);
  if (used_aps) ++sb_aps_nodes_;
  if (used_flat) ++sb_flat_nodes_;
  static const int tie_rule = static_cast<int>(knob("MILP_TIE", 0));
  if (tie_rule == 0) {
    std::sort(w.scored.begin(), w.scored.end(),
              [](const Pseudocosts::Scored& a, const Pseudocosts::Scored& b) { return a.score > b.score; });
  } else if (tie_rule == 1) {
    std::stable_sort(w.scored.begin(), w.scored.end(),
                     [](const Pseudocosts::Scored& a, const Pseudocosts::Scored& b) { return a.score > b.score; });
  } else {
    // Exact ties (e.g. all products at the 1e-12 floor) broken by fractionality, then column order.
    std::stable_sort(w.scored.begin(), w.scored.end(), [](const Pseudocosts::Scored& a, const Pseudocosts::Scored& b) {
      return std::min(a.f, 1.0 - a.f) > std::min(b.f, 1.0 - b.f);
    });
    std::stable_sort(w.scored.begin(), w.scored.end(),
                     [](const Pseudocosts::Scored& a, const Pseudocosts::Scored& b) { return a.score > b.score; });
  }
  Index best = w.scored.front().j;
  double best_score = -1.0;
  int probes = sb_fix_share ? probes_carry : 0, no_improve = 0;
  bool probed = false;
  // Probabilistic lookahead (MILP_PL=1 exponential, 2 Pareto; off by default): once the best candidate
  // has not changed for MILP_PL_PHI x the lookahead probes, probing stops when one more probe is not
  // expected to shrink the tree (see branch_score.hpp); needs a finite gap and MILP_PL_MIN nonzero gains.
  static const int pl = static_cast<int>(knob("MILP_PL", 0));
  static const double pl_phi = knob("MILP_PL_PHI", 0.6);
  static const int pl_min = static_cast<int>(knob("MILP_PL_MIN", 3));
  const int pl_after = static_cast<int>(std::ceil(pl_phi * kLookahead));
  bool pl_stop = false;
  double best_g = 0.0;  // geometric-mean gain of the best candidate
  if (pl > 0) w.la.clear();
  static const bool sb_bounds = std::getenv("MILP_SB_BOUNDS") != nullptr;  // opt-in, see below
  // Opt-in MILP_SB_FIX=1 (strong branching domain reductions, below): A/B vs 6504b88 at 60 s / 2 threads
  // miplib_dev 1.049 [0.96, 1.15], dev medium 1.011 [0.97, 1.08] (gap 0.82, lotsize 1.56): no gain.
  static const bool sb_fix = knob("MILP_SB_FIX", 0) > 0;
  // MILP_SB_PAIRSTOP=1: where a cut-off child makes the candidate the branching at once (below), its partner is not
  // probed (probe_pair). Not under MILP_SB_FIX without MILP_SB_BOUNDS: there the partner's gain is used (its
  // pseudocost, the both-infeasible prune) and probing goes on. Under MILP_SB_BOUNDS the skipped child gets no bound.
  const bool pair_stop = sb_pairstop_ && (!sb_fix || sb_bounds);
  Index first_fixed = -1;
  w.sb_var = -1;
  double cand_dn = -kInf, cand_up = -kInf;  // exact gains of the current best candidate
  // MILP_SB_REUSE (off; SbReuse and sb_answer in branch_score.hpp). rz: caps on the gains of the candidates this pass
  // has not reached, from its probes' LP points (bit 1). A candidate the loop would probe is not probed when sb_answer
  // says so; it does not count as a probe (the probe limit and the lookahead count the probes made).
  const int reuse = max_probes > 0 ? sb_reuse_ : 0;
  SbReuse rz;
  ProbePoint rpt;
  double rel_best = -1.0, rel_min = 0.0, probed_min = 0.0;  // reliable: best score, largest min side; probed: the same
  bool rel_dirty = true;
  // A candidate's score with gains d / u, as a probed candidate's below.
  auto sc = [&](const Pseudocosts::Scored& c, double d, double u) {
    return Pseudocosts::ps_part(branch_score(d, u, rule), ps_scale) / (ps_scale > 0.0 ? degen_factor : 1.0) + c.bonus;
  };
  // A candidate that is not probed: its estimates, a side capped where its cap is lower (rule (a)).
  auto capped_score = [&](size_t i) {
    const auto& c = w.scored[i];
    const double d = std::min(c.dn, rz.cap_dn(i)), u = std::min(c.up, rz.cap_up(i));
    return d < c.dn || u < c.up ? sc(c, d, u) : c.score;
  };
  if (reuse) {
    std::vector<double> vals(w.scored.size());
    for (size_t i = 0; i < w.scored.size(); ++i) vals[i] = w.xnode[w.scored[i].j];
    rz.reset(vals);
  }
  const double reuse_itol = params_.tol.integrality, reuse_gtol = params_.tol.primal_feas;
  for (const auto& c : w.scored) {
    const size_t pos = static_cast<size_t>(&c - w.scored.data());
    cand_dn = cand_up = -kInf;
    double z_dn = -kInf, z_up = -kInf;  // the children's own bounds (with sb_bounds; MILP_SB_ABS_BOUND)
    double score = reuse & 1 ? capped_score(pos) : c.score;
    bool answered = false;
    if (reuse && !c.reliable && probes < max_probes && no_improve < kLookahead && !pl_stop) {
      if (rel_dirty) {
        rel_best = -1.0, rel_min = 0.0;
        for (size_t i = 0; i < w.scored.size(); ++i) {
          const auto& r = w.scored[i];
          if (!r.reliable) continue;
          rel_best = std::max(rel_best, capped_score(i));
          rel_min = std::max(rel_min, std::min({r.dn, r.up, rz.cap_dn(i), rz.cap_up(i)}));
        }
        rel_dirty = false;
      }
      int nd = 0, nu = 0;
      w.pc->counts(c.j, &nd, &nu);
      const double kd = std::min(rz.cap_dn(pos), nd >= reliability ? c.dn : kInf);
      const double ku = std::min(rz.cap_up(pos), nu >= reliability ? c.up : kInf);
      const double m = reuse & 2 ? std::max(reuse_gtol, 1e-3 * std::max(rel_min, probed_min)) : -1.0;
      const SbAnswer a = sb_answer(kd, ku, nd >= reliability || rz.zero_dn(pos), nu >= reliability || rz.zero_up(pos),
                                   m, std::max(best_score, rel_best), [&](double d, double u) { return sc(c, d, u); });
      if (!a.probe) {
        answered = true;
        score = sc(c, a.dn, a.up);
        ++(a.rule_b ? sbr_skip_b_ : sbr_skip_a_);
      }
    }
    if (!answered && !c.reliable && probes < max_probes && no_improve < kLookahead && !pl_stop) {
      const double v = w.xnode[c.j];
      bool ex_dn = false, ex_up = false;
      int n_dn = 0, n_up = 0;
      if (pair_stop) w.pc->counts(c.j, &n_dn, &n_up);
      // MILP_ORB_FIX: a binary's down probe is its orbital down child (the rest of its orbit under the node's group
      // at 0 too, as the branching makes it). Its infeasibility proves no improving point of the node has the
      // orbit at 0, not that x_j = 1 (see orbital_fixing): it is branched on, never fixed. The up probe keeps j
      // alone (the node's group does not fix j).
      const std::vector<Index>* dn_extra = nullptr;
      if (w.node_sym && p_.col_lb[c.j] == 0.0 && p_.col_ub[c.j] == 1.0) {
        const OrbitPartition& op = node_orbits(w, *w.node_sym);
        const Index o = op.of[c.j];
        bool o_one = false;
        w.probe_extra.clear();
        if (o >= 0) {
          for (Index q = op.start[o]; q < op.start[o + 1]; ++q) {
            const Index k = op.cols[q];
            if (k != c.j && w.ub[k] > std::floor(v)) w.probe_extra.push_back(k);
            if (w.lb[k] > std::floor(v)) o_one = true;
          }
        }
        // (A member at 1: the plain probe, a relaxation of the orbital child; the node pass fixes such orbits.)
        if (!w.probe_extra.empty() && !o_one) dn_extra = &w.probe_extra;
      }
      // MILP_SB_REUSE with MILP_ORB_FIX: every probe's point lies in the node's region, so it still caps a plain
      // child's gain; another candidate's orbital down child may lie above its cap. That only moves a score or a
      // pseudocost (a cap never becomes a bound).
      ProbePoint* const pt = reuse & 1 ? &rpt : nullptr;
      const ProbePair pp = probe_pair(pair_stop, n_dn, n_up, [&](int dir) {
        if (dir < 0 && dn_extra) ofix_probe_ += static_cast<long long>(dn_extra->size());
        const double g = dir < 0 ? probe(w, c.j, w.lp.col_lower(c.j), std::floor(v), obj, *bp, &ex_dn, sb_bounds, pt,
                                         dn_extra, &z_dn)
                                 : probe(w, c.j, std::ceil(v), w.lp.col_upper(c.j), obj, *bp, &ex_up, sb_bounds, pt,
                                         nullptr, &z_up);
        if (pt) {
          // Rule (a): the point caps the candidates not reached yet; zero gains are observations.
          ++sbr_probes_;
          if (pt->limit) ++sbr_limit_;
          if (pt->ok) {
            ++sbr_points_;
            const int capped = rz.add_point(pos + 1, pt->x.data(), pt->gain, reuse_itol, reuse_gtol,
                                            [&](size_t i, int d, double gn) {
                                              const auto& o = w.scored[i];
                                              pc_update(w, o.j, d, gn / (d < 0 ? o.f : 1.0 - o.f));
                                              ++sbr_zero_;
                                            });
            if (capped > 0) sbr_caps_ += capped, rel_dirty = true;
          }
        }
        return g;
      });
      const double dn = pp.dn, up = pp.up;  // a skipped side: 0 and not exact (no bound, no pseudocost)
      if (pp.skipped != 0) ++sb_pair_skips_;
      probed = true;
      ++probes;
      if (!is_finite(dn) && !is_finite(up)) {
        w.restore_node_state();
        return -1;
      }
      // Infeasible / cutoff probes are proofs; finite gains count only from LPs solved to optimality.
      cand_dn = !is_finite(dn) || ex_dn ? dn : -kInf;
      cand_up = !is_finite(up) || ex_up ? up : -kInf;
      if (!is_finite(dn) || !is_finite(up)) {
        const bool orb_dn = dn_extra && !is_finite(dn);  // an infeasible orbital down probe: no fixing
        if (orb_dn && sb_fix && !sb_bounds) ++ofix_probe_branch_;
        if (!sb_fix || sb_bounds || orb_dn) {
          best = c.j;  // one child is infeasible: the other is all that remains
          if (sb_bounds) w.sb_var = c.j, w.sb_dn = cand_dn, w.sb_up = cand_up, w.sb_zdn = z_dn, w.sb_zup = z_up;
          break;
        }
        // Strong branching domain reduction (as SCIP): the infeasible side is cut off at this node --
        // the remaining side's bound is applied to the LP (later probes see it) and enters both
        // children's paths with the reduced-cost fixings; probing continues with the other candidates.
        const double nl = is_finite(dn) ? w.lp.col_lower(c.j) : std::ceil(v);
        const double nu = is_finite(dn) ? std::floor(v) : w.lp.col_upper(c.j);
        w.lp.set_col_bounds(c.j, nl, nu);
        w.lb[c.j] = nl;
        w.ub[c.j] = nu;
        w.changed.push_back(c.j);
        w.rcfix.push_back({c.j, nl, nu});
        ++sb_fixed_;
        ++pass_fixed;
        if (first_fixed < 0) first_fixed = c.j;
        if (is_finite(dn)) pc_update(w, c.j, -1, dn / c.f);
        else pc_update(w, c.j, 1, up / (1.0 - c.f));
        if (sb_fix_mode >= 3 && sbr_pass < sb_fix_passes) break;
        if (reuse & 1) rz.clear_caps(), rel_dirty = true;  // the earlier points may violate the new bound
        continue;
      }
      pc_update(w, c.j, -1, dn / c.f);
      pc_update(w, c.j, 1, up / (1.0 - c.f));
      if (ex_dn && ex_up) probed_min = std::max(probed_min, std::min(dn, up));
      score = Pseudocosts::ps_part(branch_score(dn, up, rule), ps_scale) / (ps_scale > 0.0 ? degen_factor : 1.0) +
              c.bonus;
      if (score > best_score) {
        no_improve = 0;
      } else {
        ++no_improve;
      }
      if (pl > 0) {
        const double g = std::sqrt((dn + 1e-6) * (up + 1e-6)) - 1e-6;
        w.la.add(g);
        if (score > best_score) best_g = g;
        if (no_improve >= pl_after && w.la.nonzero() >= pl_min && !w.la.worth_more(gap, best_g, pl - 1)) {
          pl_stop = true;
          ++sb_pl_stops_;
        }
      }
    } else if (pl > 0 && score > best_score) {
      best_g = std::sqrt((c.dn + 1e-6) * (c.up + 1e-6)) - 1e-6;
    }
    if (score > best_score) {
      best_score = score, best = c.j;
      if (sb_bounds) w.sb_var = c.j, w.sb_dn = cand_dn, w.sb_up = cand_up, w.sb_zdn = z_dn, w.sb_zup = z_up;
    }
  }
  if (sb_fix_mode >= 2 && first_fixed >= 0 && sbr_pass < sb_fix_passes && !stop_.load()) {
    ++sbr_pass;
    DualSimplex& lp = w.lp;
    // MILP_SB_FIX_PROP=1 (trial): the pass's fixings are propagated through the rows before the re-solve
    // (the children would find the same bounds from their paths; the node's own LP and probes do not).
    static const bool sb_fix_prop = knob("MILP_SB_FIX_PROP", 0) > 0;
    if (sb_fix_prop) {
      w.sbr_seeds.clear();
      for (size_t k = w.rcfix.size(); k-- > 0 && static_cast<int>(w.sbr_seeds.size()) < pass_fixed;)
        w.sbr_seeds.push_back(w.rcfix[k].col);
      w.tightened.clear();
      w.prop->set_objective_cutoff(cutoff(w));
      const bool ok = w.prop->propagate(w.lb, w.ub, w.sbr_seeds, w.tightened);
      w.prop_work += w.prop->last_work;
      work::add(w.prop->last_work);
      for (Index j : w.tightened) w.changed.push_back(j);
      if (!ok) {
        ++sb_resolve_prunes_;
        lp.restore_state(w.state);
        return -1;
      }
      for (Index j : w.tightened) lp.set_col_bounds(j, w.lb[j], w.ub[j]);
      sb_prop_tightened_ += static_cast<long long>(w.tightened.size());
    }
    lp.restore_state(w.state);
    LpOptions o;
    o.tol = params_.tol;
    o.objective_cutoff = cutoff(w);
    o.time_limit = params_.time_limit - timer_.elapsed();
    const long long it0 = lp.iterations();
    const LpStatus st = node_solve(w, lp, o);  // capped: not adopted (MILP_NODE_LP_CAP)
    lp_iters_ += lp.iterations() - it0;
    w.sb_iters += lp.iterations() - it0;
    sb_iters_ += lp.iterations() - it0;
    ++sb_resolves_;
    bool below = false;
    const double nbnd = st == LpStatus::Optimal ? lp_bound(lp, &below, -1) : -kInf;
    if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached || nbnd >= cutoff(w)) {
      carry_decision(lp, st, kCarryNodeBound, nbnd, o.objective_cutoff, w.node_id, w.node_depth);
      if (st == LpStatus::Infeasible && lp.farkas_within_tol()) DualSimplex::count_farkas_tol_node();
      ++sb_resolve_prunes_;
      lp.restore_state(w.state);
      return -1;
    }
    bool adopt = st == LpStatus::Optimal && !below;
    if (adopt) {
      const double* x = lp.x();
      const double itol = params_.tol.integrality;
      w.sbr_fracs.clear();
      for (Index k = 0; k < p_.num_cols(); ++k) {
        if (!p_.is_int[k]) continue;
        const double fk = x[k] - std::floor(x[k]);
        if (fk > itol && fk < 1.0 - itol) w.sbr_fracs.emplace_back(k, fk);
      }
      // An integral point is left to the children (the branching on the first fixed column, as without the
      // re-solve): this function only chooses a column.
      adopt = !w.sbr_fracs.empty();
      if (adopt) {
        w.fracs.swap(w.sbr_fracs);
        w.xnode.assign(x, x + p_.num_cols());
        obj = lp.objective();
        w.sbr = true;
        w.sbr_obj = obj;
        w.sbr_bnd = nbnd;
        w.sbr_basis = std::make_shared<const Basis>(lp.get_basis());
        if (w.wts_ok)
          w.wts_ok = lp.basic_weights(p_.num_cols() + (use_pool_ && w.m_base >= 0 ? w.m_base : lp.num_rows()), w.wts);
        if (w.wts_ok && use_pool_ && (poolrow_w() & kPoolRowWStored)) pool_row_weights(w, w.pwts);
        lp.save_state(w.state);
        bp = w.sbr_basis.get();
        probes_carry = probes;
        goto sbr_again;
      }
    }
    lp.restore_state(w.state);
  }
  if (probed) w.restore_node_state();
  // Every scored candidate was fixed by strong branching (or the best one was): branch on the first
  // fixed one -- its cut-off child contradicts the fixing in its path and closes without an LP.
  if (first_fixed >= 0 && (best_score < 0.0 || w.lp.col_lower(best) == w.lp.col_upper(best) ||
                           w.xnode[best] < w.lp.col_lower(best) || w.xnode[best] > w.lp.col_upper(best))) {
    best = first_fixed;
  }
  return best;
}

// Global bound change at the root (strong branching fixings, their propagation): global bounds,
// the root worker's bounds and LP; workers pick it up from gfix_log_.
void Search::root_tighten(Worker& w, Index j, double l, double u) {
  l = std::max(l, w.glb[j]);
  u = std::min(u, w.gub[j]);
  if (l <= w.glb[j] && u >= w.gub[j]) return;
  {
    std::lock_guard<std::mutex> lk(gfix_mu_);
    if (!glb_.empty()) {
      glb_[j] = std::max(glb_[j], l);
      gub_[j] = std::min(gub_[j], u);
    }
    gfix_log_.push_back({j, l, u});
  }
  w.glb[j] = l, w.gub[j] = u;
  w.lb[j] = std::max(w.lb[j], l), w.ub[j] = std::min(w.ub[j], u);
  w.lp.set_col_bounds(j, w.lb[j], std::max(w.lb[j], w.ub[j]));
  w.changed.push_back(j);
}

// Root strong branching (after the root cut loop and heuristics), as SCIP's root branching: probes
// the fractional candidates in pseudocost-score order (dual simplex warm starts from the root basis,
// an iteration limit per child) within a work budget relative to the root LP work, and uses them:
//  - a candidate with one infeasible / cut-off child is fixed to the other side globally; then the
//    root is processed again (propagation, LP, a few cut rounds, another pass) while passes fix;
//  - the probes initialise the pseudocosts;
//  - max over the candidates of the smaller child bound (both children solved to optimality) is a
//    valid global bound (every feasible point lies in one child).
// Returns 0 (branch: root_sb_var_ is the best probed candidate or -1), 1 (fixings: redo the root),
// 2 (both children of a candidate pruned: the root is infeasible / cut off).
// MILP_ROOT_SB=0 off; MILP_ROOT_SB_CANDS candidates per pass, MILP_ROOT_SB_WORK x the root LP iterations
// + MILP_ROOT_SB_OFS as the total budget, MILP_ROOT_SB_ITERS per child (0: auto), MILP_ROOT_SB_PASSES.
int Search::root_strong_branching(Worker& w, double obj, const Basis& basis) {
  // Read per call (once per root): tests switch it off for searches that must branch.
  const bool on = knob("MILP_ROOT_SB", 1) > 0 && std::getenv("MILP_NO_SB") == nullptr;
  static const int kCands = static_cast<int>(knob("MILP_ROOT_SB_CANDS", 100));
  static const double kWork = knob("MILP_ROOT_SB_WORK", 0.5);
  static const double kOfs = knob("MILP_ROOT_SB_OFS", 5000);
  // Read per call too: tests stop probes early.
  const long long kIters = static_cast<long long>(knob("MILP_ROOT_SB_ITERS", 0));
  static const int kPasses = static_cast<int>(knob("MILP_ROOT_SB_PASSES", 10));
  static const int kLook = static_cast<int>(knob("MILP_ROOT_SB_LOOKAHEAD", 8));
  // Not in sub-MIP heuristics (MILP_ROOT_SB_SUBMIP=1: there too): their short searches pay the probes
  // at every sub-MIP root. Read per call: tests probe a search without heuristics.
  const bool in_sub = knob("MILP_ROOT_SB_SUBMIP", 0) > 0;
  // MILP_ROOT_SB_ABORT = k (default 4, 0: off): a pass ends after k probes in a row that learn nothing (a
  // child at the iteration limit, so no bound; no fixing). dano3_5: 23 of 30 children at the limit, 14k
  // iterations; dano3_3: 3 passes, 26k iterations, 44 of 62 children at the limit.
  static const int kAbort = static_cast<int>(knob("MILP_ROOT_SB_ABORT", 4));
  // MILP_ROOT_SB_FIXBONUS = b (opt-in; 0: off): each fixing (a child infeasible or cut off) extends the root's
  // probe budget by b probes at the per-child limit, so passes go on while they keep fixing columns
  // (app1-1, 4 threads: 16 fixings in 22 probes, then the budget of 0.5 x the root's iterations was gone;
  // with 20 x it, 135 fixings in 161 probes over 2 passes and the root closed the gap: 20.7 -> 14.2 s,
  // 434 nodes -> 1; SCIP's root reaches its bound the same way, 78 probes in run 1).
  static const double kFixBonus = knob("MILP_ROOT_SB_FIXBONUS", 0.0);
  root_sb_var_ = -1;
  if (!on || w.fracs.empty() || (!opts_.sub_mip_heuristics && !in_sub) || work_stopped()) return 0;
  // A root whose restart is already due (reduced-cost fixing, the fixings of earlier passes): no probes
  // here, the restarted root probes the reduced problem (MILP_RESTART_SKIP_SB, default 1, 0: off; read per
  // call). The rule is the restart's own (root_restart_decision), with this root's cost so far; a refused
  // restart (the last presolve removed too little, the budget) keeps the probes. Only on roots whose LP work
  // so far is at least MILP_RESTART_SKIP_SB_WORK (2e7; work units in both modes): on quick roots the probes
  // cost little and may settle the root (exp-1-500-5-5: 3 passes, 42 fixings, solved at the root in 0.6 s;
  // skipped, 4 restarts and 2.2 s), while a restart costs a new root with its heuristics.
  if (knob("MILP_RESTART_SKIP_SB", 1) > 0 && root_work(w.lp) >= knob("MILP_RESTART_SKIP_SB_WORK", 2e7) &&
      restart_allowed() && !stop_.load()) {
    Index ints = 0, newly_fixed = 0;
    const RestartDecision d = restart_check(root_work(w.lp), root_elapsed(), &ints, &newly_fixed);
    if (d.outcome == RestartDecision::Restart) {
      root_sb_skipped_ = true;
      log_.log(1, "Root strong branching skipped: %d of %d integer variables fixed at the root, restart due\n",
               newly_fixed, ints);
      return 0;
    }
  }
  if (root_sb_budget_ < 0) root_sb_budget_ = static_cast<long long>(kWork * static_cast<double>(root_sb_base_) + kOfs);
  if (root_sb_budget_ <= 0 || root_sb_passes_ >= kPasses) return 0;
  ++root_sb_passes_;
  const long long it_start = w.sb_iters;
  const long long saved_limit = w.probe_limit;
  const long long limit = kIters > 0 ? kIters : std::clamp<long long>(root_sb_base_ / 10, 100, 500);
  // Slow roots (default; MILP_SLOW_ROOT=0 switches it off): when a child at its iteration limit is expected to cost
  // MILP_SLOW_ROOT_SB (default 5e8) simplex work units or more (the limit x this LP's work per iteration so
  // far; about 1 ns per unit), the pass ends after the first probe that learns nothing instead of the
  // MILP_ROOT_SB_ABORT-th in a row. supportcase22, square47: 4 probes, all 8 children at the limit, 10-33 s.
  static const double kSlowChild = knob("MILP_SLOW_ROOT", 1) > 0 ? knob("MILP_SLOW_ROOT_SB", 5e8) : 0.0;
  int abort_after = kAbort;
  if (kSlowChild > 0.0 && kAbort > 0 && w.lp.iterations() > 0) {
    const double child = static_cast<double>(limit) * static_cast<double>(w.lp.work()) / static_cast<double>(w.lp.iterations());
    if (child >= kSlowChild) abort_after = 1;
    log_.log(2, "  slow root: a child at the limit costs about %.3g work units%s\n", child,
             abort_after == 1 ? ": the pass ends at the first probe that learns nothing" : "");
  }
  w.probe_limit = limit;
  double est_sum = 0.0, ps_scale = 1.0;
  // Restarted roots with carried pseudocosts (opt-in MILP_RESTART_SB_REL = k > 0): candidates with at
  // least k carried observations in both directions are not probed again; they compete with their
  // pseudocost score.
  static const int kSkipRel = static_cast<int>(knob("MILP_RESTART_SB_REL", 0));
  const int skip_rel = kSkipRel > 0 && !opts_.pc_init.empty() ? kSkipRel : std::numeric_limits<int>::max();
  w.pc->scores(w.fracs, skip_rel, w.scored, &est_sum, &ps_scale);
  std::stable_sort(w.scored.begin(), w.scored.end(),
                   [](const Pseudocosts::Scored& a, const Pseudocosts::Scored& b) { return a.score > b.score; });
  int probes = 0, fixed = 0, no_improve = 0, inexact = 0, idle_run = 0;
  double best_score = -1.0, maxmin = -kInf;
  double maxmin_abs = -kInf;  // the same over the children's own bounds (MILP_SB_ABS_BOUND)
  bool pruned = false, aborted = false;
  root_seeds_.clear();
  const double gap = cutoff(w) - obj;
  const BranchScoreRule rule = w.pc->score_rule(gap);
  // Probabilistic lookahead as in select_branch (MILP_PL), from MILP_PL_PHI x the root lookahead on.
  static const int pl = static_cast<int>(knob("MILP_PL", 0));
  static const double pl_phi = knob("MILP_PL_PHI", 0.6);
  static const int pl_min = static_cast<int>(knob("MILP_PL_MIN", 3));
  const int pl_after = static_cast<int>(std::ceil(pl_phi * kLook));
  double best_g = 0.0;
  w.la.clear();
  for (const auto& c : w.scored) {
    if (probes >= kCands || w.sb_iters - it_start >= root_sb_budget_ || (kLook > 0 && no_improve >= kLook)) break;
    if (pl > 0 && no_improve >= pl_after && w.la.nonzero() >= pl_min && !w.la.worth_more(gap, best_g, pl - 1)) {
      ++sb_pl_stops_;
      break;
    }
    if (stop_.load() || timer_.elapsed() >= params_.time_limit || work_stopped()) break;
    if (c.reliable) {
      const double score = branch_score(c.dn, c.up, rule);
      if (score > best_score) {
        best_score = score, no_improve = 0;
        root_sb_var_ = c.j;
        root_sb_dn_ = root_sb_up_ = -kInf;
        root_sb_zdn_ = root_sb_zup_ = -kInf;
      }
      continue;
    }
    const double v = w.xnode[c.j];
    bool ex_dn = false, ex_up = false;
    double z_dn = -kInf, z_up = -kInf;  // the children's own bounds
    const double dn =
        probe(w, c.j, w.lp.col_lower(c.j), std::floor(v), obj, basis, &ex_dn, true, nullptr, nullptr, &z_dn);
    const double up =
        probe(w, c.j, std::ceil(v), w.lp.col_upper(c.j), obj, basis, &ex_up, true, nullptr, nullptr, &z_up);
    ++probes;
    inexact += (is_finite(dn) && !ex_dn) + (is_finite(up) && !ex_up);
    log_.log(3, "    root probe %d col %d: down %.6g%s, up %.6g%s\n", probes, c.j, dn, is_finite(dn) && !ex_dn ? " (limit)" : "",
             up, is_finite(up) && !ex_up ? " (limit)" : "");
    if (!is_finite(dn) && !is_finite(up)) {
      pruned = true;
      break;
    }
    if (!is_finite(dn) || !is_finite(up)) {
      if (is_finite(dn)) root_tighten(w, c.j, w.lb[c.j], std::floor(v));
      else root_tighten(w, c.j, std::ceil(v), w.ub[c.j]);
      root_seeds_.push_back(c.j);
      ++fixed;
      no_improve = 0;
      idle_run = 0;
      root_sb_budget_ += static_cast<long long>(kFixBonus * 2.0 * static_cast<double>(limit));
      if (is_finite(dn)) pc_update(w, c.j, -1, dn / c.f);
      else pc_update(w, c.j, 1, up / (1.0 - c.f));
      continue;
    }
    pc_update(w, c.j, -1, dn / c.f);
    pc_update(w, c.j, 1, up / (1.0 - c.f));
    if (ex_dn && ex_up) {
      maxmin = std::max(maxmin, std::min(dn, up));
      maxmin_abs = std::max(maxmin_abs, std::min(z_dn, z_up));
    }
    const double score = branch_score(dn, up, rule);
    const double g = std::sqrt((dn + 1e-6) * (up + 1e-6)) - 1e-6;
    w.la.add(g);
    if (score > best_score) {
      best_score = score, no_improve = 0;
      best_g = g;
      root_sb_var_ = c.j;
      root_sb_dn_ = ex_dn ? dn : -kInf;
      root_sb_up_ = ex_up ? up : -kInf;
      root_sb_zdn_ = z_dn, root_sb_zup_ = z_up;
    } else {
      ++no_improve;
    }
    idle_run = ex_dn && ex_up ? 0 : idle_run + 1;
    if (abort_after > 0 && idle_run >= abort_after) {
      aborted = true;
      ++root_sb_aborted_;
      break;
    }
  }
  w.restore_node_state();
  w.probe_limit = saved_limit;
  const long long used = w.sb_iters - it_start;
  root_sb_budget_ = std::max(0LL, root_sb_budget_ - used);
  root_sb_probes_ += probes;
  root_sb_iters_ += used;
  root_sb_fixed_ += fixed;
  // MILP_CUT_ROWTOL=128: obj is the tight LP's objective; a gain of 0 lifts nothing (sb_child_bound).
  // MILP_SB_ABS_BOUND: the children's own bounds instead (under the same conditions).
  if (is_finite(maxmin) && !w.lp_unsafe) {
    root_sb_gain_bound_ = std::max(root_sb_gain_bound_, sb_child_bound(obj, maxmin, carry_lazy_));
    root_sb_abs_bound_ = std::max(root_sb_abs_bound_, maxmin_abs);
    root_sb_bound_ = sb_abs_ ? root_sb_abs_bound_ : root_sb_gain_bound_;
  }
  log_.log(2, "  root strong branching pass %d: %d probes, %lld LP iterations (limit %lld per child, %d children at the "
           "limit%s), %d fixings, bound %.10g\n", root_sb_passes_, probes, used, limit, inexact,
           aborted ? ", pass aborted" : "", fixed, p_.display_sense * (std::max(obj, root_sb_bound_) + p_.offset));
  if (pruned) return 2;
  if (fixed > 0) {
    root_sb_var_ = -1;
    return 1;
  }
  return 0;
}

void Search::run_dives(Worker& w) {
  static const bool disabled = std::getenv("MILP_NO_DIVE") != nullptr;
  // Propagating dives only at the root (MILP_TREE_DIVE_PROP=1 for tree dives too): in the
  // tree they cost timtab1 its late RINS successes (0/3 vs 2/3 seeds at the optimum).
  static const bool prop = std::getenv("MILP_TREE_DIVE_PROP") != nullptr;
  if (disabled) return;
  constexpr DiveRule kRules[] = {DiveRule::Fractional, DiveRule::Coefficient, DiveRule::Guided,
                                 DiveRule::VectorLength};
  // Solution hunting (MILP_HUNT): every MILP_HUNT_DIVE_GAP (25) nodes, up to MILP_HUNT_DIVE_SHARE (0.25) of the
  // search's LP iterations.
  const bool hunt = hunt_on_.load(std::memory_order_relaxed);
  static const int hunt_gap = static_cast<int>(knob("MILP_HUNT_DIVE_GAP", 25));
  static const double hunt_share = knob("MILP_HUNT_DIVE_SHARE", 0.25);
  if (++w.nodes_since_dive < (hunt ? hunt_gap : 100)) return;
  // Diving may use up to ~10% of the search's LP iterations (plus a base budget).
  const long long iters = w.det ? w.iters_base : lp_iters_.load();
  const long long dived = w.det ? w.dive_base + w.dive_iters : dive_iters_.load();
  // MILP_DIVE_ADAPT (default 1; 0: the 10% above): the share follows this worker's dive successes, as SCIP's
  // diving heuristics, 5% x (1 + 10 (new incumbents + 1) / (dives + 1)), at most MILP_DIVE_ADAPT_MAX
  // (0.1): 10% for the first 10 dives, 5.5% after 100 without a new incumbent. And a dive starts only once
  // the budget left covers a whole dive (tree_dive_budget; a dive cut off by the budget finds nothing:
  // pg5_34 13 of 42, swath3 12 of 29 tree dives; one that never finishes is retried with a doubled budget
  // each time); until then the next nodes ask again.
  static const bool adapt = knob("MILP_DIVE_ADAPT", 1) > 0;
  static const double adapt_max = knob("MILP_DIVE_ADAPT_MAX", 0.1);
  bool wait = false;
  // At least MILP_HUNT_DIVE_MIN (0.1) when the dives keep failing.
  static const double hunt_min = knob("MILP_HUNT_DIVE_MIN", 0.1);
  const long long budget =
      hunt ? tree_dive_budget(w.dives, iters, dived, adapt, hunt_share, &wait, hunt_min)
           : tree_dive_budget(w.dives, iters, dived, adapt, adapt_max, &wait);
  if (wait) return;
  w.nodes_since_dive = 0;
  if (budget <= 0) return;
  const DiveRule rule = kRules[w.next_rule++ % 4];
  std::vector<double> inc;
  incumbent_x(w, inc);
  DiveLimits lim;
  lim.cutoff = cutoff(w);
  lim.iteration_budget = budget;
  lim.time_limit = params_.time_limit - timer_.elapsed();
  if (lns_end_stop()) lim.stop = &stop_;  // ends with the search (opportunistic mode, MILP_LNS_END_STOP)
  long long its = 0;
  DiveOutcome out;
  ++tdive_calls_;
  w.ensure_state();
  const bool found = dive(p_, w.lp, rule, rounding_, inc.empty() ? nullptr : &inc, lim, w.sol, &its,
                          prop ? w.prop.get() : nullptr, &out);
  bool win = false;
  if (found) {
    ++tdive_found_;
    win = try_incumbent(w, w.sol, to_string(rule));
    tdive_wins_ += win;
  }
  tdive_limit_ += out.limit_hit;
  w.dives.record(its, win, out.limit_hit);
  static const bool debug = std::getenv("MILP_DIVE_DEBUG") != nullptr;
  if (debug && opts_.sub_mip_heuristics) {
    log_.log(0, "  tree %s: %s, %d steps, %lld of %lld iters, node LP mean %.0f, %.2fs\n", to_string(rule),
             win ? "improved" : found ? "found" : out.limit_hit ? "limit" : "failed", out.steps, its, budget,
             w.tree_lps > 0 ? static_cast<double>(w.tree_iters) / static_cast<double>(w.tree_lps) : 0.0,
             timer_.elapsed());
  }
  lp_iters_ += its;
  dive_iters_ += its;
  tdive_iters_ += its;
  w.dive_iters += its;
  w.restore_node_state();
}

void Search::hunt_start() {
  std::lock_guard<std::mutex> lk(hunt_mu_);
  const double lb = std::max(pool_->lower_bound(), trivial_lb_);
  hunt_state_ = 0;
  hunt_on_ = false;
  hunt_nodes0_ = nodes_.load();
  hunt_at_[0] = hunt_at_[1] = hunt_moved_ = hunt_entered_ = -1;
  hunt_ref_ = -kInf;
  if (!is_finite(lb)) return;
  if (obj_integral_) {
    hunt_ref_ = std::ceil(lb - 1e-6);
    hunt_tol_ = 0.0;
  } else {
    hunt_ref_ = lb;
    hunt_tol_ = std::max(params_.mip_abs_gap, params_.mip_rel_gap * std::max(std::abs(lb + p_.offset), 1e-10));
  }
}

void Search::hunt_update(double lb, double tnow) {
  std::lock_guard<std::mutex> lk(hunt_mu_);
  if (hunt_state_ == 2 || !is_finite(hunt_ref_)) return;
  const long long k = nodes_.load() - hunt_nodes0_;
  const bool stands = !is_finite(lb) || (obj_integral_ ? std::ceil(lb - 1e-6) <= hunt_ref_ : lb <= hunt_ref_ + hunt_tol_);
  if (!stands) {
    hunt_state_ = 2;
    hunt_moved_ = k, hunt_moved_t_ = tnow, hunt_moved_lb_ = lb;
    hunt_on_ = false;
    return;
  }
  if (gap_closed_at(lb, incumbent_.load())) return;
  constexpr long long kAt[2] = {200, 1000};
  for (int i = 0; i < 2; ++i) {
    if (hunt_at_[i] < 0 && k >= kAt[i]) hunt_at_[i] = k, hunt_at_t_[i] = tnow, hunt_at_inc_[i] = is_finite(incumbent_.load());
  }
  if (hunt_state_ == 0 && k >= hunt_nodes_) {
    hunt_state_ = 1;
    hunt_entered_ = k, hunt_entered_t_ = tnow;
    if (hunt_mode_ > 0) {
      hunt_on_ = true;
      log_.log(2, "  solution hunting from node %lld (%.2fs): the bound stands at %.10g, %s\n", k, tnow,
               p_.display_sense * (hunt_ref_ + p_.offset), is_finite(incumbent_.load()) ? "incumbent above" : "no incumbent");
    }
  }
}

void Search::hunt_log() {
  std::lock_guard<std::mutex> lk(hunt_mu_);
  if (!is_finite(hunt_ref_)) return;
  char at[2][64];
  for (int i = 0; i < 2; ++i) {
    if (hunt_at_[i] < 0) std::snprintf(at[i], sizeof at[i], "-");
    else std::snprintf(at[i], sizeof at[i], "node %lld (%.2fs, %s)", hunt_at_[i], hunt_at_t_[i], hunt_at_inc_[i] ? "inc" : "no inc");
  }
  char moved[96];
  if (hunt_moved_ < 0) std::snprintf(moved, sizeof moved, "never");
  else std::snprintf(moved, sizeof moved, "at node %lld (%.2fs) to %.10g", hunt_moved_, hunt_moved_t_,
                     p_.display_sense * (hunt_moved_lb_ + p_.offset));
  log_.log(2, "Hunt condition: bound %.10g%s; standing after 200 nodes %s, after 1000 %s; moved %s\n",
           p_.display_sense * (hunt_ref_ + p_.offset), obj_integral_ ? " (integral)" : "", at[0], at[1], moved);
  if (hunt_mode_ > 0 && hunt_entered_ >= 0) {
    log_.log(1, "Solution hunting: from node %lld (%.2fs)%s, %lld branchings without probes, %lld node pumps "
             "(%lld found, %lld improved), %lld LP iterations\n",
             hunt_entered_, hunt_entered_t_, hunt_moved_ >= 0 ? ", ended when the bound moved" : "",
             hunt_branchings_.load(), hunt_pumps_.load(), hunt_pump_found_.load(), hunt_pump_wins_.load(),
             hunt_pump_iters_.load());
  }
}

// Solution hunting without an incumbent (MILP_HUNT): every MILP_HUNT_FP_GAP (100) nodes of a worker, the
// feasibility pump from the node's LP point on the node's column bounds, the pumps' LP iterations up to
// MILP_HUNT_FP_SHARE (0.1) of the search's (plus 2000), at least 1000 per pump.
void Search::hunt_pump(Worker& w) {
  static const long long gap = static_cast<long long>(knob("MILP_HUNT_FP_GAP", 100));
  static const double share = knob("MILP_HUNT_FP_SHARE", 0.1);
  if (gap <= 0 || is_finite(incumbent(w))) return;
  if (++w.hunt_since < gap || std::getenv("MILP_NO_FP") != nullptr) return;  // the environment read once per gap
  const long long iters = w.det ? w.iters_base / std::max(1, det_workers_) : lp_iters_.load();
  const long long used = w.det ? w.hunt_iters : hunt_pump_used_.load();
  const long long budget = 2000 + static_cast<long long>(share * static_cast<double>(iters)) - used;
  if (budget < 1000) return;
  w.hunt_since = 0;
  const Index n = p_.num_cols();
  if (!w.hunt_p) w.hunt_p = std::make_unique<MipProblem>(p_);
  MipProblem& q = *w.hunt_p;
  for (Index j = 0; j < n; ++j) q.col_lb[j] = w.lp.col_lower(j), q.col_ub[j] = w.lp.col_upper(j);
  FeasPumpLimits lim;
  lim.iteration_budget = budget;
  lim.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());
  if (!params_.deterministic) lim.time_limit = std::min(lim.time_limit, 10.0);
  lim.seed = params_.seed + static_cast<unsigned>(w.nodes);
  static const int stall = static_cast<int>(knob("MILP_HUNT_FP_STALL", 10));
  lim.stall_rounds = stall;
  long long its = 0;
  ++hunt_pumps_;
  const bool ok = feasibility_pump(q, w.lp, lim, w.sol, &its, nullptr);
  hunt_pump_iters_ += its;
  hunt_pump_used_ += its;
  w.hunt_iters += its;
  lp_iters_ += its;
  if (ok) {
    ++hunt_pump_found_;
    if (try_incumbent(w, w.sol, "hunt pump")) ++hunt_pump_wins_;
  }
}

int Search::async_heur_threads() const {
  // MILP_ROOT_HEUR_ASYNC = k: with at least k threads (0: off); MILP_ROOT_HEUR_SHARE: the heuristics' share of
  // the threads (default 1/4: 1 of 4, 3 of 12). The first root only: a restarted root is smaller, its
  // heuristics are capped at about its own time, and their incumbent decides the next restart at once (mc11,
  // 4 threads: three root restarts in a row, 23.6 s; with the restarted roots' heuristics beside the tree 27.5 s).
  static const int min_threads = static_cast<int>(knob("MILP_ROOT_HEUR_ASYNC", 0));
  static const double share = knob("MILP_ROOT_HEUR_SHARE", 0.25);
  if (min_threads <= 0 || params_.deterministic || threads_ < std::max(2, min_threads)) return 0;
  if (opts_.restarts_done > 0 || opts_.tree_restarts_done > 0) return 0;
  return std::clamp(static_cast<int>(std::lround(share * threads_)), 1, threads_ - 1);
}

int Search::async_lns_threads() const {
  // MILP_ROOT_LNS_ASYNC = k (opt-in; 0: off): opportunistic mode with at least k threads runs the root's dives and
  // sub-MIPs before the tree as usual (their incumbent decides the root restart at once: irp, beasleyC3 and mc11
  // lost with everything beside the tree) and only the closing LNS rounds beside it, on MILP_ROOT_HEUR_SHARE of
  // the threads. The first root only, like MILP_ROOT_HEUR_ASYNC.
  static const int min_threads = static_cast<int>(knob("MILP_ROOT_LNS_ASYNC", 0));
  static const double share = knob("MILP_ROOT_HEUR_SHARE", 0.25);
  if (min_threads <= 0 || params_.deterministic || threads_ < std::max(2, min_threads)) return 0;
  if (opts_.restarts_done > 0 || opts_.tree_restarts_done > 0) return 0;
  return std::clamp(static_cast<int>(std::lround(share * threads_)), 1, threads_ - 1);
}

int Search::rule_heur_threads(const Worker& w, double t_root) {
  // MILP_ROOT_HEUR_RULE = k (default 4 since T-0583, the root-time bundle; 0: off, as before; T-0277):
  // opportunistic mode with at least k threads runs the first
  // root's heuristics beside the tree (as MILP_ROOT_HEUR_ASYNC, on MILP_ROOT_HEUR_SHARE of the threads) unless
  // their incumbent is likely to lead the search, or there is nothing to gain, which the rule sees in four cases:
  // - no incumbent yet: the tree would start without a cutoff, and the first incumbent often fixes enough at
  //   the root for a restart (air05: RENS's 26439 fixes 29.7% of the columns, the root restarts at once);
  // - a restart within reach: an incumbent MILP_ROOT_HEUR_RULE_REACH (default 2.5) times closer to the root LP
  //   bound than the present one would fix, by the root's reduced costs, the share of the integer columns a
  //   root restart needs, or that slack is a large share of the root bound (MILP_ROOT_HEUR_RULE_REL below);
  // - a small gap (MILP_ROOT_HEUR_RULE_SMALL below): only the dives would run;
  // - a stalled bound (MILP_ROOT_HEUR_RULE_STALL below): the cut loop did not move the root bound.
  // Otherwise the tree starts at once (n5-3 waited 5 s for RENS and RINS on every seed, beasleyC3 3.6 s, mc11
  // 1.2-2.3 s, with incumbents from the cut loop and nothing near a restart), and the helper thread's early LNS
  // goes on while the heuristics run (early_lns_open_). The defaults of the terms are the measured rule (T-0277's
  // six-model table, its "rule3" arm); REACH 4 with REL, SMALL and STALL 0 is its first version.
  static const int min_threads = static_cast<int>(knob("MILP_ROOT_HEUR_RULE", 4));
  static const double share = knob("MILP_ROOT_HEUR_SHARE", 0.25);
  static const double reach = knob("MILP_ROOT_HEUR_RULE_REACH", 2.5);
  if (min_threads <= 0 || params_.deterministic || w.det || threads_ < std::max(2, min_threads)) return 0;
  if (opts_.restarts_done > 0 || opts_.tree_restarts_done > 0) return 0;
  const int h = std::clamp(static_cast<int>(std::lround(share * threads_)), 1, threads_ - 1);
  const double cut = cutoff_.load();
  if (!is_finite(incumbent_.load()) || !is_finite(cut) || !is_finite(root_z_)) {
    log_.log(2, "  root heuristics rule: before the tree (no incumbent), root %.2fs\n", t_root);
    return 0;
  }
  // The slack at which each integer column nonbasic at a root bound would be fixed (its reduced cost, or a
  // larger one from the cut loop's LPs: lurk_lo_ / lurk_up_), the columns fixed so far, and the restart's need.
  const double slack = std::max(0.0, cut - root_z_);
  const bool lurk = !lurk_lo_.empty();
  std::vector<double> g;
  Index ints = 0, fixed = 0;
  {
    std::lock_guard<std::mutex> lk(gfix_mu_);
    for (Index j = 0; j < p_.num_cols(); ++j) {
      if (!p_.is_int[j]) continue;
      ++ints;
      if (p_.col_lb[j] == p_.col_ub[j]) continue;
      if (glb_[j] == gub_[j]) {
        ++fixed;
        continue;
      }
      const double d = root_d_[j];
      double gj = root_at_[j] == 1 && d > 1e-7 ? d : root_at_[j] == 2 && d < -1e-7 ? -d : 0.0;
      if (lurk) gj = std::max({gj, lurk_lo_[j] - root_z_, lurk_up_[j] - root_z_});
      if (gj > 0.0) g.push_back(gj);
    }
  }
  const Index need = root_restart_decision(opts_, false, ints, 0, 0.0, 0.0).need;
  const Index more = need - fixed;
  double g_need = 0.0;  // the slack at which the restart's need is met (0: not by reduced costs)
  if (more <= 0) {
    g_need = kInf;
  } else if (static_cast<Index>(g.size()) >= more) {
    std::nth_element(g.begin(), g.begin() + (more - 1), g.end(), std::greater<double>());
    g_need = g[static_cast<size_t>(more - 1)];
  }
  // MILP_ROOT_HEUR_RULE_REL = r (default 0.02; 0: off): a restart is also within reach when its slack is at least
  // r x the root bound (air05 2.5%: its optimum lies inside it, while a local-MIP incumbent 36% above the bound is
  // 14x out; mc11 1.6%, n5-3 1.0-1.2%, beasleyC3 0.8%, unitcal_7 0.07% stay out).
  static const double rel = knob("MILP_ROOT_HEUR_RULE_REL", 0.02);
  const double scale = std::max(1.0, std::abs(root_z_ + p_.offset));
  const bool in_reach = restart_allowed() && (slack <= reach * g_need || (rel > 0.0 && g_need >= rel * scale));
  // MILP_ROOT_HEUR_RULE_SMALL (default 1; 0: off): an incumbent within 0.5% of the root bound keeps them before
  // the tree: RENS and the LNS skip at that gap (MILP_CUTLOOP_HEUR's record) and only the dives run (unitcal_7
  // seeds 1-2: 0.35 s).
  static const bool small_before = knob("MILP_ROOT_HEUR_RULE_SMALL", 1) > 0;
  const double inc = incumbent_.load();
  const bool small = small_before && inc - root_bound_ <= 5e-3 * std::max(1.0, std::abs(inc + p_.offset));
  // MILP_ROOT_HEUR_RULE_STALL = s (default 0.001; 0: off): a cut loop that closed at most s of the gap from the LP
  // bound before it to the cutoff keeps them before the tree: the tree's branching will not move the bound either,
  // and the search is for the incumbent (neos-960392: -238 -> -238 in 4 rounds, the root bound is the optimum; beside
  // the tree the first tree nodes ran from -230, and their RINS, which finds -238 at the third node from the
  // helper's -237 after the root heuristics, no longer did: seed 1 12.8 s -> 20.5 s. The other five closed 1.4%
  // (air05 seed 2, a local-MIP incumbent 36% above the bound) to 95% of that gap).
  static const double stall = knob("MILP_ROOT_HEUR_RULE_STALL", 1e-3);
  const double moved = root_cs_rounds_ > 0 && is_finite(root_cs_before_) ? root_z_ - root_cs_before_ : kInf;
  const double span = std::max(0.0, cut - root_cs_before_);
  const bool no_move = stall > 0.0 && is_finite(moved) && moved <= stall * span;
  // MILP_ROOT_HEUR_RULE_STALL_GAP = g (default 0: off, any slack; T-0636): a stalled bound counts only when the
  // slack is at most g x the root bound, that is when the incumbent is close and the search is for the point
  // (neos-960392 4%, neos-1171448 1%, neos-2978193-inde 9%). dano3_5 (59%) waited 10 s of its 35 s for them.
  static const double stall_gap = knob("MILP_ROOT_HEUR_RULE_STALL_GAP", 0.0);
  const bool stalled = no_move && (stall_gap <= 0.0 || slack <= stall_gap * scale);
  // MILP_ROOT_HEUR_RULE_BUDGET = f (default 0: off; T-0955): when a restart within reach is the only reason to keep
  // them before the tree (not a small gap, not a stalled bound), the tree waits for them at most
  // max(MILP_ROOT_HEUR_RULE_BUDGET_MIN (1 s), f x the root's time so far): no task and no LNS round starts after
  // that, and each task's clock cap and the LNS rounds' end are clipped at it. Unless their incumbent then restarts
  // the root, the tasks that did not start and the LNS rounds that were left run beside the tree, as with this rule's
  // "beside the tree" (on h threads, from a copy of the root LP and point). A task cut short does not run again: it
  // had the wait (rococoC10-001000: its RENS once more for 2 s on one of 4 threads found nothing).
  // The wait cost the core set's 23 models within reach about 7% (T-0920: both terms off, 0.931 over six seeds): the
  // first root's RENS and RINS before the tree, neos-1445765 4.70 s after a 1.61 s root, swath3's RENS 1.78 s after
  // 0.20 s, n2seq36q's 4.31 s after 2.02 s; with both terms off neos-1582420 (0.46 s of heuristics after 0.23 s)
  // lost 1.57, an in-tree restart that main never takes, which the floor keeps out.
  static const double wait_budget = knob("MILP_ROOT_HEUR_RULE_BUDGET", 0.0);
  static const double wait_min = knob("MILP_ROOT_HEUR_RULE_BUDGET_MIN", 1.0);
  rule_wait_ = 0.0;
  if (wait_budget > 0.0 && in_reach && !small && !stalled) {
    rule_wait_ = std::max(wait_min, wait_budget * t_root);
    rule_wait_h_ = h;
  }
  log_.log(2, "  root heuristics rule: %s (slack %.6g, a restart at %.6g: %d more of %d integer columns, %d fixed;"
           " root bound %.10g, the cut loop moved it %.6g of %.6g), root %.2fs\n",
           in_reach ? "before the tree (a restart within reach)" : small ? "before the tree (a small gap)"
           : stalled ? "before the tree (the cut loop did not move the bound)"
           : no_move ? "beside the tree (the cut loop did not move the bound, a large slack)" : "beside the tree",
           slack, g_need, static_cast<int>(std::max<Index>(more, 0)), static_cast<int>(ints), static_cast<int>(fixed),
           root_z_ + p_.offset, moved, span, t_root);
  return in_reach || small || stalled ? 0 : h;
}

bool Search::root_group_lns(SubMipLimits& rens, double& cut, std::vector<double>& x) {
  static const double share = std::clamp(knob("MILP_GROUP_LNS_SHARE", 0.5), 0.0, 0.9);
  static const double least = knob("MILP_GROUP_LNS_MIN", 1.0);
  const bool by_work = rens.work_limit >= 0;  // the deterministic allowance; else seconds
  // RENS is the usual source of the first good point, and that point can take all of a short budget: with any split
  // of such a budget both can end with nothing (T-0748: 4817 without the step, 8729 with half for each). So the step
  // is left out when a work stop comes before the end of RENS's allowance (least: in allowances), or when its part of
  // the clock's allowance, a tenth of the time left at most, is too short for a root.
  const long long stop_left = work::stop_left();
  const double allowance = by_work ? static_cast<double>(rens.work_limit) : rens.time_limit;
  const double part = share * allowance;
  if (by_work ? stop_left >= 0 && static_cast<double>(stop_left) < least * allowance : part < 0.25) {
    count_group_lns_short();
    log_.log(2, "  root group LNS: left out, the budget is short\n");
    return false;
  }
  SubMipLimits lim = rens;
  SubMipStats ss;
  lim.stats = &ss;
  lim.node_limit = 500;
  if (by_work) lim.work_limit = static_cast<long long>(part);
  else lim.time_limit = part;
  if (group_lns_mode() == 3) {  // the control: RENS without this part of its allowance
    if (by_work) rens.work_limit -= lim.work_limit;
    else rens.time_limit -= lim.time_limit;
    return false;
  }
  std::vector<double> lb, ub, sol;
  const Index closed = group_lns_bounds(p_, opts_.group_lns, lb, ub);
  const double t0 = timer_.elapsed();
  bool ok = false;
  {
    // The limit counts LP work, a work stop all work (presolve, cuts, propagation): the step ends where the rest of
    // RENS's allowance has to begin.
    const double own = std::max(part, static_cast<double>(stop_left) - (allowance - part));
    const work::StopScope end(stop_left >= 0 ? work::now() + static_cast<long long>(own) : -1);
    ok = solve_sub_mip(p_, lb, ub, cut, lim, sol);
  }
  const double secs = timer_.elapsed() - t0;
  count_group_lns_attempt(!ss.exhausted, ok, ss.nodes, ss.lp_work, secs);
  if (ok) cut = p_.objective(sol), x = std::move(sol);
  log_.log(2, "  root group LNS: %s %.10g, %d first choices closed, %d of %d integers fixed, %lld nodes, %lld iters, LP "
              "work %lld of %lld, %.2fs\n",
           ok ? "found" : "nothing below", p_.display_sense * cut, closed, ss.fixed, ss.ints, ss.nodes, ss.lp_iterations,
           ss.lp_work, lim.work_limit, secs);
  // What it took is RENS's; at least a tenth of the allowance stays (a sub-MIP can end a little past its limit).
  if (by_work) rens.work_limit = std::max(rens.work_limit / 10, rens.work_limit - ss.lp_work);
  else rens.time_limit = std::max(0.1 * rens.time_limit, rens.time_limit - secs);
  // The work limit is each RENS sub-MIP's own. Below this point a sub-MIP that ends at it is the usual end, and the
  // retries with fewer fixings would take the allowance twice more.
  if (ok) rens.retry_empty_only = true;
  return ok;
}

void Search::root_heuristics(Worker& w, int nthreads, double t_root_in, int part) {
  // Time this search spent until the end of the root LP with cuts (after a restart: of the
  // restarted root only).
  const double t_root = t_root_in >= 0.0 ? t_root_in : timer_.elapsed() - t_start_;
  const int nthr = nthreads > 0 ? nthreads : threads_;
  // MILP_SUBHEUR_DEBUG: the root heuristic lines of the sub-MIPs too (their log is silent).
  static const bool sub_debug = std::getenv("MILP_SUBHEUR_DEBUG") != nullptr;
  const int hlog = sub_debug && !opts_.sub_mip_heuristics ? 0 : 3;
  log_.log(hlog, "  root heuristics: root %lld LP iterations (initial LP %lld, barrier root as %lld), %.2fs, %d rows, %d"
           " cols, cutoff %s, time left %.2fs, resident %lld MB\n", w.lp.iterations(), root_lp0_iters_, root_lp_equiv_iters_, t_root,
           p_.num_rows(), p_.num_cols(), is_finite(cutoff(w)) ? "yes" : "no", params_.time_limit - timer_.elapsed(),
           resident_bytes() >> 20);
  // MILP_HEUR_MOVES = k (default 0: off; the main search only): the root heuristics that start from the root LP
  // point get a copy of the root LP moved inside its optimal face towards the rounding of the point
  // (DualSimplex::degenerate_moves: fewer fractional integer columns at the same objective). Bit 1: the dives,
  // RENS, the LP sub-MIP, the feasibility pump and one more simple rounding; bit 2: the root RINS as well. The
  // LP the cut loop left and the tree continues from is not touched. Up to three passes while the count falls
  // by a tenth; a pass that raises it is undone; at most 4 x the root LP's first iterations (at least 1000)
  // pivots and 1e9 units of LP work (about a second).
  static const int heur_moves = static_cast<int>(knob("MILP_HEUR_MOVES", 0));
  std::unique_ptr<DualSimplex> moved_lp;
  std::vector<double> moved_x;
  if ((heur_moves & 3) && opts_.sub_mip_heuristics && (part != 2 || (heur_moves & 2)) && !solved_.load()) {
    const double itol = params_.tol.integrality;
    const Index n = p_.num_cols();
    auto count_frac = [&](const double* x) {
      Index k = 0;
      for (Index j = 0; j < n; ++j) k += p_.is_int[j] && std::abs(x[j] - std::round(x[j])) > itol;
      return k;
    };
    const Index first = count_frac(w.lp.x());
    if (first > 0) {
      const double t0 = timer_.elapsed();
      auto lp = std::make_unique<DualSimplex>(w.lp);
      lp->set_weight_threads(1);
      LpOptions lo;
      lo.tol = params_.tol;
      const double z0 = lp->objective();
      const long long pivot_budget = std::max<long long>(1000, 4 * std::max<long long>(root_lp0_iters_, 0));
      const long long work_budget = 1000000000LL;
      long long pivots = 0, work = 0;
      Index before = first;
      bool ok = true;
      for (int pass = 0; pass < 3 && pivots < pivot_budget && work < work_budget; ++pass) {
        const Basis keep = lp->get_basis();
        lo.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());
        const long long cap = std::min(pivot_budget - pivots, std::max<long long>(200, 10LL * before));
        const long long w0 = lp->work();
        const long long piv = lp->degenerate_moves(p_.is_int, lo, cap, work_budget - work);
        work += lp->work() - w0;
        pivots += piv;
        const LpStatus st = lp->solve(lo);
        const Index now = st == LpStatus::Optimal ? count_frac(lp->x()) : before + 1;
        if (st != LpStatus::Optimal || std::abs(lp->objective() - z0) > 1e-7 * std::max(1.0, std::abs(z0)) || now > before) {
          lp->set_basis(keep);
          ok = lp->solve(lo) == LpStatus::Optimal;
          break;
        }
        const bool go_on = piv > 0 && now * 10 <= before * 9;
        before = now;
        if (!go_on) break;
      }
      const Index last = ok ? count_frac(lp->x()) : first;
      log_.log(2, "  root heuristics: LP point moved inside the optimal face, %d -> %d fractional integer columns, %lld "
               "pivots, %.2fs\n", static_cast<int>(first), static_cast<int>(last), pivots, timer_.elapsed() - t0);
      if (ok && last < first) {
        moved_x.assign(lp->x(), lp->x() + n);
        moved_lp = std::move(lp);
        if ((heur_moves & 1) && part != 2 && rounding_.run(moved_x.data(), w.sol)) try_incumbent(w, w.sol, "rounding");
      }
    }
  }
  // Bit 4: a feasibility pump inside the optimal face of the root LP. Each round moves the LP point towards the
  // rounding of the last one by degenerate moves (the objective stays at the root bound); a rounding that
  // repeats gets 10-30 of its entries with the largest distance flipped. An integral point is a solution at the
  // root bound, so the search ends with it. Only where every integer column is binary-like or already integral;
  // at most 50 rounds and 2e9 units of LP work (about two seconds).
  if ((heur_moves & 4) && opts_.sub_mip_heuristics && part != 2 && !solved_.load()) {
    const double itol = params_.tol.integrality;
    const Index n = p_.num_cols();
    const double t0 = timer_.elapsed();
    DualSimplex lp = moved_lp ? *moved_lp : w.lp;
    lp.set_weight_threads(1);
    LpOptions lo;
    lo.tol = params_.tol;
    const double z0 = lp.objective();
    std::mt19937 rng(params_.seed * 7919u + 4409u);
    std::vector<double> tgt(n, 0.0), last, best_x;
    std::vector<std::pair<double, Index>> far;
    const long long work_budget = 2000000000LL;
    long long work = 0, pivots = 0;
    int rounds = 0, flips = 0;
    Index best = n + 1;
    bool found = false;
    for (; rounds < 50 && work < work_budget && !solved_.load(); ++rounds) {
      const double* x = lp.x();
      Index frac = 0;
      bool general = false;
      far.clear();
      for (Index j = 0; j < n; ++j) {
        tgt[j] = x[j];
        if (!p_.is_int[j]) continue;
        const double r = std::round(x[j]);
        const bool fr = std::abs(x[j] - r) > itol;
        frac += fr;
        if (p_.col_ub[j] - p_.col_lb[j] == 1.0) {
          tgt[j] = r;
          if (fr) far.push_back({std::abs(x[j] - r), j});
        } else if (fr) {
          general = true;
        }
      }
      if (frac < best) best = frac, best_x.assign(x, x + n);
      if (frac == 0) {
        std::vector<double> sol(x, x + n);
        found = try_incumbent(w, sol, "face pump");
        break;
      }
      if (general && far.empty()) break;  // only general integers are fractional: nothing to push
      if (tgt == last) {
        // The same rounding again: flip the entries the point is farthest from.
        std::sort(far.begin(), far.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        const size_t k = std::min(far.size(), static_cast<size_t>(10 + rng() % 21));
        for (size_t t = 0; t < k; ++t) {
          const Index j = far[t].second;
          tgt[j] = tgt[j] == p_.col_lb[j] ? p_.col_ub[j] : p_.col_lb[j];
        }
        ++flips;
      }
      last = tgt;
      lo.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());
      const long long w0 = lp.work();
      pivots += lp.degenerate_moves(p_.is_int, lo, std::max<long long>(500, 20LL * frac), work_budget - work, tgt.data());
      const LpStatus st = lp.solve(lo);
      work += lp.work() - w0;
      if (st != LpStatus::Optimal || std::abs(lp.objective() - z0) > 1e-7 * std::max(1.0, std::abs(z0))) break;
    }
    log_.log(2, "  root face pump: %s, %d rounds (%d with flips), best %d fractional integer columns, %lld pivots, %.2fs\n",
             found ? "found" : "failed", rounds, flips, static_cast<int>(best), pivots, timer_.elapsed() - t0);
    // RENS around the pump's most integral point (the integer columns integral there are fixed).
    static const bool no_submip_fp = std::getenv("MILP_NO_SUBMIP") != nullptr;
    if (!found && !best_x.empty() && !no_submip_fp && !solved_.load()) {
      SubMipLimits sl = sub_limits();
      sl.node_limit = 500;
      sl.work_limit = params_.deterministic ? 2000000000LL : -1;
      sl.time_limit = params_.deterministic ? std::max(0.0, params_.time_limit - timer_.elapsed())
                                            : std::min(std::max(0.0, params_.time_limit - timer_.elapsed()), 3.0);
      SubMipStats ss;
      sl.stats = &ss;
      std::vector<double> sol;
      const double t1 = timer_.elapsed();
      const bool ok = rens(p_, best_x.data(), incumbent(w) + p_.offset, sl, sol);
      if (ok) try_incumbent(w, sol, "face pump + RENS");
      log_.log(2, "  root face pump + RENS: %s, %lld nodes, %lld iters, %.2fs\n", ok ? "found" : "failed", ss.nodes,
               ss.lp_iterations, timer_.elapsed() - t1);
    }
  }
  const bool use_moved = moved_lp && (heur_moves & 1);
  const DualSimplex& hlp = use_moved ? *moved_lp : w.lp;          // the LP the dives, the pump and the LP sub-MIP copy
  const std::vector<double>& hx = use_moved ? moved_x : w.xnode;  // the point RENS rounds around
  const std::vector<double>& rins_x = moved_lp && (heur_moves & 2) ? moved_x : w.xnode;
  struct Result {
    std::vector<double> x;
    const char* source = nullptr;
    long long iters = 0, dive_iters = 0;
    int kind = -1;  // kRh..., for the statistics
    double cap = -1.0;  // the task's wall-clock cap in seconds (opportunistic root dives; < 0: none)
  };
  // MILP_ROOT_HEUR_RULE_BUDGET (rh_deadline_; kInf: none): a task's clock cap tl, at most what is left of the wait.
  auto wait_clip = [&](double tl) {
    return rh_deadline_ < kInf ? std::min(tl, std::max(0.05, rh_deadline_ - timer_.elapsed())) : tl;
  };
  using Task = std::function<void(Result&)>;
  // Opt-in MILP_ROOT_HEUR_SKIP=1 (opportunistic mode): a heuristic task that would start once the root
  // restart is due (fixings from an incumbent found by an earlier task) is skipped; the restarted
  // root runs its heuristics on the reduced problem. neos-4413714-turia: the first incumbent at 32 s
  // fixes 95.6% of the columns, the tasks after it ran another ~12 s on the full 190k columns (optimal
  // in 79.7 -> 69.4 s, Mac, 4 threads, 1 run each; not A/B tested, hence opt-in).
  static const bool skip_on_restart = knob("MILP_ROOT_HEUR_SKIP", 0) > 0;
  auto restart_due = [&] {
    if (!skip_on_restart || params_.deterministic || !restart_allowed()) return false;
    Index ints = 0, fixed = 0;
    return restart_check(root_work(w.lp), root_elapsed(), &ints, &fixed).outcome == RestartDecision::Restart;
  };
  std::shared_ptr<RensSide> rens_side;  // MILP_ROOT_RENS_ASYNC (set with the RENS task below; null: off)
  auto run_tasks = [&](const std::vector<Task>& tasks) {
    if (rens_side) {
      std::lock_guard<std::mutex> lk(rens_side->mu);
      rens_side->left = static_cast<int>(tasks.size());
    }
    std::vector<Result> res(tasks.size());
    std::atomic<size_t> next{0};
    std::atomic<int> early_wins{0};
    // Opportunistic mode: publish each point as soon as its task ends (a quick RENS no longer waits for
    // the slower dives and the pump: blp-ic98 4 s). Deterministic mode: in task order after the join.
    static const bool no_early = std::getenv("MILP_NO_EARLY_PUBLISH") != nullptr;
    const bool early = !w.det && !params_.deterministic && !no_early;
    // MILP_ROOT_REPAIR_CAP = f (default 1 since T-0583, the root-time bundle; 0: off, as before; T-0265):
    // opportunistic mode, the fixed-integer re-solves that verify a
    // capped task's point (verified_point's repair, 5 s each, up to five) end by the task's start + f x its cap, so
    // that with f = 1 the task's cap holds for the task and its point together. dano3_5 (4 threads, 120 s): the
    // fractional and the coefficient dive end in 1.1-1.5 s with a 5.7 s cap, then their points, integral only within
    // the tolerance, take three re-solves at their 5 s limit each (1e-9, 1e-7 and the rows relaxed by 0.999e-6) and
    // are refused; the root waited 15 s for each, about 8 s of its 24 s.
    static const double root_repair_cap = knob("MILP_ROOT_REPAIR_CAP", 1.0);
    // The thread's work stop (the deterministic root's, work_stopped, or a sub-MIP's caller's; T-0315): past it,
    // no tasks. Before it (task_budget: what is left), the tasks run in lanes: thread t runs tasks t, t + nt, ...
    // in order instead of the next free one, and its lane stops once the lane's work reaches its share of it (one
    // work stop over the lane, relative to its start: a lane's work does not depend on the timing). Each task with
    // its own budget (the first version) let 2 threads' four dives reach 1.98x --work-limit on neos-631710 and
    // 2.29x on bab2.
    // MILP_ROOT_LANE_SPLIT=1 (T-0533; default since T-0598): the share is task_budget / lanes, so the join ends
    // within the stop (plus the last tasks' overrun). A lane can stop at its share while the others leave work over:
    // a run that would have ended under the limit can change too. 0: each lane has all of task_budget, and the join
    // ends up to nt x task_budget from where the tasks began. neos-631710 (det, 2 threads, --work-limit 1e11): Work
    // 1.7768e11 with 0, 1.0000e11 with 1, same objective and bound. Without a work stop (no --work-limit) unread.
    static const bool lane_split = knob("MILP_ROOT_LANE_SPLIT", 1) > 0;
    if (work::stop_reached()) return 0;
    const long long task_budget = work::stop_left();
    int lanes = 1;  // nt, set below
    auto run_one = [&](size_t k) {
      if (restart_due()) return;
      if (timer_.elapsed() >= rh_deadline_) {  // MILP_ROOT_HEUR_RULE_BUDGET: past the wait, left for beside the tree
        rh_tasks_left_ = true;
        log_.log(2, "  root heuristic task %zu of %zu left for beside the tree (the wait's budget), %.2fs\n", k + 1,
                 tasks.size(), timer_.elapsed());
        return;
      }
      log_.log(hlog, "  root heuristic task %zu of %zu starts, %.2fs, resident %lld MB\n", k + 1, tasks.size(), timer_.elapsed(),
               resident_bytes() >> 20);
      const double t_task = timer_.elapsed();
      tasks[k](res[k]);
      if (rh_deadline_ < kInf && res[k].kind >= 0) rh_started_.fetch_or(1u << res[k].kind);
      log_.log(hlog, "  root heuristic task %zu of %zu done, %.2fs, resident %lld MB\n", k + 1, tasks.size(), timer_.elapsed(),
               resident_bytes() >> 20);
      const bool found = !res[k].x.empty();
      bool win = false;
      if (early && found) {
        const double deadline = root_repair_cap > 0.0 && res[k].cap >= 0.0 ? t_task + root_repair_cap * res[k].cap : kInf;
        win = try_incumbent(res[k].x, res[k].source, deadline);
        early_wins += win;
        if (res[k].source == kGroupLnsSource) count_group_lns_point(win ? GroupLnsPoint::Accepted : GroupLnsPoint::Refused);
        res[k].x.clear();
      }
      if (res[k].kind >= 0) {
        std::lock_guard<std::mutex> lk(rh_mu_);
        RhAcct& a = rh_acct_[res[k].kind];
        ++a.runs, a.found += found, a.wins += win, a.secs += timer_.elapsed() - t_task;
      }
    };
    // MILP_ROOT_RENS_ASYNC: a task's end (its point published) wakes the RENS task, which waits for the others.
    auto run_task = [&](size_t k) {
      run_one(k);
      if (rens_side) {
        std::lock_guard<std::mutex> lk(rens_side->mu);
        --rens_side->left;
        rens_side->cv.notify_all();
      }
    };
    auto loop = [&](int t) {
      if (task_budget < 0) {
        for (size_t k; (k = next++) < tasks.size();) run_task(k);
        return;
      }
      work::StopScope lane_stop(work::now() + (lane_split ? task_budget / lanes : task_budget));
      for (size_t k = static_cast<size_t>(t); k < tasks.size() && !work::stop_reached(); k += static_cast<size_t>(lanes)) {
        run_task(k);
      }
    };
    std::vector<std::thread> pool;
    int nt = std::min(nthr, static_cast<int>(tasks.size()));
    // Memory: each task works on its own copy of the root LP or of the problem (a sub-MIP). As many at a time
    // as fit in what the limit leaves (neos-3402454-bohle, 2.9M rows, 8 GB limit: 5.4 GB at the start of the
    // root heuristics, past 10 GB five seconds after four tasks started). The estimate, twice 16 bytes per
    // nonzero and 200 per row and column, is far below what is left on anything of ordinary size.
    if (!params_.deterministic && opts_.check_resident && nt > 1) {
      const long long est = 2 * (16LL * p_.A.nnz() + 200LL * (static_cast<long long>(p_.num_rows()) + p_.num_cols()));
      const long long left = mem_limit_bytes() / 10 * 9 - resident_bytes();
      const int fit = static_cast<int>(std::clamp<long long>(left / std::max<long long>(est, 1), 1, nt));
      if (fit < nt) {
        log_.log(2, "  root heuristics: %d of %d tasks at a time (memory: %lld MB resident, ~%lld MB per task)\n", fit, nt,
                 resident_bytes() >> 20, est >> 20);
        nt = fit;
      }
    }
    // Work count: the helpers' tasks are added here after the join (this thread's own count has the rest).
    std::vector<long long> helper_work(static_cast<size_t>(std::max(nt, 1)), 0);
    lanes = std::max(nt, 1);
    for (int t = 1; t < nt; ++t) {
      pool.emplace_back(inherit_interrupt([&loop, &helper_work, t] {
        work::Collect wc(&helper_work[static_cast<size_t>(t)]);
        if (t == 1) debug_crash("root_heur");  // MILP_DEBUG_CRASH (with MILP_CRASH_TRACE=1 only): the report's test
        loop(t);
      }));
    }
    {
      // This thread's tasks too, so that inside them the work stop is its lane's (task_budget, from the lane's
      // start); the count after the join is the same.
      work::Collect wc(&helper_work[0]);
      loop(0);
    }
    for (auto& th : pool) th.join();
    for (long long hw : helper_work) work::add(hw);
    int wins = early_wins.load();
    for (Result& r : res) {
      lp_iters_ += r.iters;
      dive_iters_ += r.dive_iters;
      if (r.x.empty()) continue;
      const bool win = try_incumbent(w, r.x, r.source);
      wins += win;
      if (r.source == kGroupLnsSource) count_group_lns_point(win ? GroupLnsPoint::Accepted : GroupLnsPoint::Refused);
      if (win && r.kind >= 0) ++rh_acct_[r.kind].wins;
    }
    return wins;
  };
  auto remaining = [&] { return std::max(0.0, params_.time_limit - timer_.elapsed()); };
  // Wall-clock caps of the heuristics below. None in deterministic mode, where a binding cap would
  // make the result timing dependent (their iteration and node limits bound them there), nor in its sub-MIPs
  // (SearchOptions::no_clock_caps: the pump and dives of a sub-MIP run here).
  auto capped = [&](double cap) { return clock_free() ? remaining() : std::min(cap, remaining()); };
  // Deterministic mode: caps in LP work (DualSimplex::work() units, ~1 ns each on the calibration set, within
  // a factor ~1.4) where opportunistic mode has seconds: det_secs(t) is the work that stands for t seconds, and
  // the root's own LP work stands for the root's time (the work clock; the caps used to be LP iterations of
  // this problem's size, 2-11 s for the same floor: n5-3's RENS 5.6 s against 2.0 s, two LNS rounds of 7 s
  // against one of 3 s). MILP_DET_SUB_FACTOR (default 3): the sub-MIPs' multiple of the root's work, as
  // opportunistic mode's 3x the root's time.
  static const double det_sub_factor = knob("MILP_DET_SUB_FACTOR", 3.0);
  auto det_secs = [](double secs) { return static_cast<long long>(1e9 * secs); };
  const long long root_units = w.lp.work();
  const long long det_sub_work =
      !params_.deterministic ? -1
      : std::min(det_secs(10.0), opts_.start.empty()
                                     ? std::max(det_secs(2.0), static_cast<long long>(det_sub_factor * static_cast<double>(root_units)))
                                     : std::max(det_secs(1.0), root_units));

  static const bool no_submip = std::getenv("MILP_NO_SUBMIP") != nullptr;
  // Phase 3: improve the incumbent around the root LP point after the cuts (HiGHS finds most
  // of its early incumbents this way): rounds of RINS plus mutation sub-MIPs (one per
  // thread), repeated while a round improves.
  static const bool no_root_lns = std::getenv("MILP_NO_ROOT_LNS") != nullptr;
  // MILP_ROOT_LNS_SKIP_GAP (root_lns_skip_gap, default kRootSkipGap): the rounds' skip near the root bound.
  const double lns_skip_gap = root_lns_skip_gap();
  // MILP_ROOT_LNS_FIRST=2 (T-0950): the rounds' state from the round before the dives to the rounds after them, as if
  // the dives and the sub-MIPs ran between the first round and the next. next: the next round's index (0: no round
  // ran before the dives); stopped: that round failed where the rounds stop (after a restart).
  struct LnsCarry {
    int next = 0;
    double fix = 0.7;
    bool rins_ok = true, stopped = false;
    double inc = kInf;  // the incumbent after the round
  };
  // carry: the state to continue from and to keep (nullptr: the rounds as before T-0950); round_cap: at most this
  // many rounds (0: the usual limit).
  auto lns_phase_body = [&](LnsCarry* carry, int round_cap) {
    // Only after a root of some size (>= 2000 LP iterations incl. the cut loop, a barrier root as the iterations
    // it stands for): on quick roots the sub-MIP setup costs more than the tree's LNS would.
    const long long root_iters = w.lp.iterations() + (barrier_equiv() ? root_lp_equiv_iters_ : 0);
    if (no_submip || no_root_lns || !opts_.sub_mip_heuristics || !opts_.root_heuristics || root_iters < 2000) return;
    if (restart_due()) return;
    // After a restart only if the rounds before it improved the incumbent (neos-1445765: ~2.5 s
    // for a round that never succeeds).
    if (!opts_.root_lns) return;
    // After the round before the dives: nothing when it stopped the rounds and the dives found nothing better.
    const bool carried = carry && carry->next > 0;
    const bool new_inc = carried && incumbent(w) < carry->inc;
    if (carried && carry->stopped && !new_inc) return;
    root_lns_ran_ = true;
    // Budget: about the time spent until the end of the root LP with cuts (at most 10% of the
    // time limit, 20 s), so easy instances pay little. Not the time so far: the dives and RENS
    // above may take 10 s on their own (neos-1445765), which doubled the LNS time for nothing.
    // Deterministic mode: an LP-iteration budget instead of the clock.
    // A poor incumbent (> 1% above the root bound) gets at least kPoorLnsSecs (deterministic: 4x the
    // LP iterations): on quick roots the rounds otherwise end after one round (tr12-30: 0.45 s root,
    // incumbent 3.5% above the bound).
    // MILP_ROOT_HEUR_FLOOR = f (default 1) scales this floor and RENS' 2 s floor: together about 5 s on roots
    // that take under a second (core set, roots only: heuristics are 156 of 311 s, around 5 s on kasai, n5-3,
    // seymour1, rococoC10, n2seq36q, air05).
    static const double kPoorLnsSecs = knob("MILP_ROOT_LNS_POOR", 3.0) * knob("MILP_ROOT_HEUR_FLOOR", 1.0);
    const bool poor = is_finite(incumbent(w)) &&
                      incumbent(w) - root_bound_ > 1e-2 * std::max(1.0, std::abs(incumbent(w) + p_.offset));
    const double lns_secs = poor ? std::max(t_root, kPoorLnsSecs) : t_root;
    double lns_end = timer_.elapsed() + std::min({20.0, 0.1 * remaining(), lns_secs});
    // MILP_ROOT_HEUR_RULE_BUDGET: the rounds end with the wait; cut so, they are left for beside the tree (from
    // their start there, with their own budget).
    const bool lns_clipped = !params_.deterministic && lns_end > rh_deadline_;
    if (lns_clipped) {
      // The rounds' own skip near the root bound (MILP_ROOT_LNS_SKIP_GAP), as below.
      const double now_inc = incumbent(w), scale = std::max(1.0, std::abs(now_inc + p_.offset));
      const bool would_run = is_finite(now_inc) && now_inc - root_bound_ > lns_skip_gap * scale &&
                             (lns_skip_gap == kRootSkipGap || !gap_closed_at(root_bound_, now_inc));
      if (would_run && timer_.elapsed() >= rh_deadline_ - 0.01) {
        rh_lns_left_ = true;
        log_.log(2, "  root LNS rounds left for beside the tree (the wait's budget), %.2fs\n", timer_.elapsed());
        return;
      }
      lns_end = rh_deadline_;
    }
    // MILP_ROOT_LNS_ADAPT = f (default 0: off; gozwei/popso#4 item 2): while a round improves the incumbent and
    // it is still poor (> 1% above the root bound), the budget grows by another round, up to f x the time left
    // at the start and MILP_ROOT_LNS_ADAPT_MAX (10) x the budget above (deterministic: x the iteration budget),
    // and the round limit is 200 instead of 12. The fixed budget cut off rounds that still improved (a
    // warm-started scheduling model: 40 improvements in 10 s, then a tree that could not close the gap).
    static const double lns_adapt = knob("MILP_ROOT_LNS_ADAPT", 0.0);
    static const double lns_adapt_max = knob("MILP_ROOT_LNS_ADAPT_MAX", 10.0);
    const double lns_hard_end =
        timer_.elapsed() + std::min(lns_adapt * remaining(), lns_adapt_max * (lns_end - timer_.elapsed()));
    const int max_rounds = lns_adapt > 0.0 ? 200 : 12;
    // MILP_DET_LNS_FACTOR (default 1): factor on that deterministic budget (see MILP_DET_SUB_FACTOR above).
    static const double det_lns_factor = knob("MILP_DET_LNS_FACTOR", 1.0);
    // In LP work (see det_secs above): the root's work, with a poor incumbent at least kPoorLnsSecs' worth, at
    // most 20 s' worth.
    long long lns_iters = std::min(det_secs(20.0), static_cast<long long>(det_lns_factor * static_cast<double>(std::max(
                                                       root_units, poor ? det_secs(kPoorLnsSecs) : 0LL))));
    const long long lns_iters0 = lns_iters;
    long long lns_used = 0;
    double fix = 0.7;
    bool rins_ok = true;
    // A failed round stops the rounds from the second round of this call on (one retry with adapted fixing).
    // Carried from the round before the dives: the round after them is that retry, unless the dives improved the
    // incumbent (a new start, as the rounds without the round before them would have had).
    int round0 = 0, retry_from = 0;
    if (carried) {
      round0 = carry->next;
      fix = carry->fix;
      rins_ok = carry->rins_ok || new_inc;  // a new incumbent gives RINS a new neighbourhood
      retry_from = new_inc ? round0 : 0;
    } else if (clh_rec_ && !clh_rec_due_[kClhRins]) {
      rins_ok = false, ++clh_skip_rins_;  // the loop's RINS just failed
    }
    const int round_end = round_cap > 0 ? std::min(max_rounds, round0 + round_cap) : max_rounds;
    for (int round = round0; round < round_end && is_finite(incumbent(w)) && !solved_.load() && !work_stopped();
         ++round) {
      const double t_round = timer_.elapsed();
      // Skip when the incumbent is already within 0.5% of the root bound (MILP_ROOT_LNS_SKIP_GAP: within its gap,
      // or the gap closed).
      const double now_inc = incumbent(w), scale = std::max(1.0, std::abs(now_inc + p_.offset));
      const bool within = now_inc - root_bound_ <= kRootSkipGap * scale;
      const bool skip = lns_skip_gap == kRootSkipGap ? within
                                                     : now_inc - root_bound_ <= lns_skip_gap * scale ||
                                                           gap_closed_at(root_bound_, now_inc);
      if (skip) {
        if (!within) ++g_rlns_outside;
        break;
      }
      if (params_.deterministic ? lns_used >= lns_iters : timer_.elapsed() >= lns_end) break;
      if (within) ++g_rlns_inside;
      std::vector<double> inc;
      incumbent_x(w, inc);
      const double before = incumbent(w), cut = before + p_.offset;
      std::vector<SubMipStats> stats(static_cast<size_t>(std::max(nthr, 2)));
      std::vector<Task> lns;
      auto limits = [&](SubMipStats* st) {
        SubMipLimits lim = sub_limits();
        lim.time_limit = params_.deterministic ? remaining() : std::max(0.1, std::min(5.0, lns_end - timer_.elapsed()));
        lim.node_limit = 500;
        lim.work_limit = params_.deterministic ? std::clamp(lns_iters - lns_used, det_secs(0.1), det_secs(5.0)) : -1;
        lim.stats = st;
        return lim;
      };
      const bool with_rins = rins_ok;
      if (with_rins) {
        lns.push_back([&, cut](Result& r) {
          r.kind = kRhRins;
          std::vector<double> sol;
          if (rins(p_, rins_x.data(), inc, cut, limits(&stats[0]), sol)) r.x = std::move(sol), r.source = "root RINS";
        });
      }
      for (int t = static_cast<int>(lns.size()), k = 0; t < std::max(nthr, 2); ++t, ++k) {
        const double f = std::min(0.95, fix + 0.1 * k);
        const unsigned seed = params_.seed * 7919u + 15485863u + static_cast<unsigned>(round * 64 + t);
        lns.push_back([&, cut, f, seed, t](Result& r) {
          r.kind = kRhMutation;
          std::vector<double> sol;
          if (mutation(p_, inc, f, seed, cut, limits(&stats[t]), sol)) r.x = std::move(sol), r.source = "root mutation";
        });
      }
      // Own successes only (the FJ thread's mutation sub-MIPs may improve the incumbent meanwhile).
      root_lns_improved_ = run_tasks(lns) > 0 || root_lns_improved_;
      const bool improved = incumbent(w) < before;
      if (within && improved) ++g_rlns_inside_won;
      log_.log(3, "  root LNS round %d: %s, incumbent %.10g, %.2fs\n", round, improved ? "improved" : "no",
               p_.display_sense * (incumbent(w) + p_.offset), timer_.elapsed());
      for (const SubMipStats& ss : stats) lns_used += ss.lp_work;
      bool any_exhausted = false, any_limit = false;
      for (size_t t = with_rins ? 1 : 0; t < lns.size(); ++t) {
        if (stats[t].solves == 0) continue;
        (stats[t].exhausted ? any_exhausted : any_limit) = true;
      }
      if (improved) {
        rins_ok = true;  // a new incumbent gives RINS a new neighbourhood
        if (lns_adapt > 0.0 && incumbent(w) - root_bound_ > 1e-2 * std::max(1.0, std::abs(incumbent(w) + p_.offset))) {
          // Room for one more round like this one (0.5-5 s; deterministic: half the first budget).
          const double now = timer_.elapsed();
          lns_end = std::max(lns_end, std::min(lns_hard_end, now + std::min(5.0, std::max(0.5, now - t_round))));
          lns_iters = std::max(lns_iters, std::min(static_cast<long long>(lns_adapt_max * static_cast<double>(lns_iters0)),
                                                   lns_used + lns_iters0 / 2));
        }
      } else {
        rins_ok = false;
        if (any_exhausted && !any_limit) fix = std::max(0.2, fix - 0.1);
        else if (any_limit) fix = std::min(0.9, fix + 0.05);
        // One retry (with adapted fixing) when the first round fails, unless this is the root
        // after a restart (the first search ran these rounds already).
        const bool stop = round >= retry_from + 1 || !opts_.start.empty();
        if (carry) *carry = LnsCarry{round + 1, fix, rins_ok, stop, incumbent(w)};
        if (stop) break;
      }
      if (carry) *carry = LnsCarry{round + 1, fix, rins_ok, false, incumbent(w)};
    }
    if (lns_clipped && !solved_.load() && timer_.elapsed() >= rh_deadline_ - 0.01) {
      rh_lns_left_ = true;
      log_.log(2, "  root LNS rounds cut short at the wait's budget, %.2fs: left for beside the tree\n", timer_.elapsed());
    }
  };
  auto lns_phase = [&](LnsCarry* carry = nullptr, int round_cap = 0) {
    if (!rh_runs_lns_) return;  // beside the tree after a cut wait: the rounds ended within it
    const double t0 = timer_.elapsed();
    lns_phase_body(carry, round_cap);
    rh_wall_lns_ += timer_.elapsed() - t0;
  };
  if (part == 2) {
    lns_phase();
    return;
  }
  // MILP_ROOT_LNS_FIRST (root_lns_first_mode, branch_and_bound.hpp): 1 the rounds before the dives, 2 one round.
  const int lns_first = root_lns_first_mode();
  bool lns_first_ran = false;
  double lns_first_inc = kInf;
  if (lns_first == 1 && is_finite(incumbent(w))) {
    lns_phase();
    lns_first_ran = true;
    lns_first_inc = incumbent(w);
  }
  LnsCarry lns_carry;
  if (lns_first == 2 && is_finite(incumbent(w))) {
    const double before = incumbent(w);
    lns_phase(&lns_carry, 1);
    if (lns_carry.next > 0) {
      ++g_rlns_first;
      if (incumbent(w) < before) ++g_rlns_first_won;
      // The gap closed: the root heuristics end here (opportunistic: the search ends at the incumbent,
      // MILP_ROOT_GAP_STOP; deterministic: at the root node's own test).
      if (solved_.load() || gap_closed_at(root_bound_, incumbent(w))) {
        ++g_rlns_first_closed;
        log_.log(3, "  root LNS before the dives closed the gap, %.2fs\n", timer_.elapsed());
        return;
      }
    }
  }

  // Phase 1: one dive per rule, each on its own copy of the root LP. Restarted roots from the second
  // restart on skip the dives, RENS and the root LNS unless the search before the restart improved the
  // incumbent (SearchOptions::root_heuristics).
  const bool no_dive = std::getenv("MILP_NO_DIVE") != nullptr || !opts_.root_heuristics;
  static const bool no_dive_prop = std::getenv("MILP_NO_DIVE_PROP") != nullptr;
  // Without an incumbent the dives run beside the sub-MIP heuristics of phase 2 (queued after them)
  // instead of before them.
  static const bool no_merge = std::getenv("MILP_NO_ROOT_MERGE") != nullptr;
  // MILP_ROOT_MERGE_INC (default 1; 0: off): also with an incumbent, so RENS gets the incumbent before the
  // dives as its cutoff (h80x6320d: local MIP's early point; the dives then find the optimum and RENS, with
  // that as its cutoff, cannot improve it and runs to its 10 s cap).
  static const bool merge_inc = knob("MILP_ROOT_MERGE_INC", 1) > 0;
  const bool merge_phases = !no_merge && (merge_inc || !is_finite(incumbent(w)));
  std::vector<Task> dive_tasks;
  if (!no_dive) {
    constexpr DiveRule kRules[] = {DiveRule::Fractional, DiveRule::Coefficient, DiveRule::Guided,
                                   DiveRule::VectorLength};
    auto inc_p = std::make_shared<std::vector<double>>();
    incumbent_x(w, *inc_p);
    // Each dive may use about twice the root LP effort (the dives run in parallel). A barrier root counts as
    // the dual simplex iterations it stands for: w.lp's own are the crossover cleanup and the cut loop only
    // (triptim1: 995, so 5000 per dive, which ended all three dives at their limit).
    const long long equiv = barrier_equiv() ? root_lp_equiv_iters_ : 0;
    long long budget = std::max<long long>(5000, 2 * (w.lp.iterations() + equiv));
    // MILP_ROOT_DIVE_REL = r (default 2 since T-0583, the root-time bundle; 0: off, as before, whatever the
    // floors): at most max(MILP_ROOT_DIVE_MIN (15000; 50000 before T-0583), r x the initial root
    // LP's iterations), the cut loop's not counted. --deterministic has no time cap on the dives, and after a
    // long cut loop the 2x above is large: puriri at 600 s 48 rounds, 182400 iterations, so 364800 per dive
    // and ~490 s of dives (2 threads); opportunistic mode caps each at 5% of the time left (puriri ~11 s,
    // ~15k iterations). The floor of 50000 kept the dives of the core set as they were (largest 51376 on qap10,
    // initial LP 25398; successful dives use up to 39x a small initial LP: pg, h80x6320d); T-0175's root count
    // found 15000 with the vector-length dive's own 30000 no root solution poorer and less work (T-0288).
    static const double dive_rel = knob("MILP_ROOT_DIVE_REL", 2.0);
    static const double dive_min = knob("MILP_ROOT_DIVE_MIN", 15000);
    // MILP_ROOT_DIVE_VL_MIN (default: the larger of 30000 and MILP_ROOT_DIVE_MIN; before T-0583 MILP_ROOT_DIVE_MIN
    // alone): the floor of the vector-length dive alone (T-0175).
    static const double dive_vl_min = knob("MILP_ROOT_DIVE_VL_MIN", std::max(30000.0, dive_min));
    const long long lp0 = (root_lp0_iters_ >= 0 ? root_lp0_iters_ : w.lp.iterations()) + equiv;
    const long long budget_vl = root_dive_budget(budget, dive_rel, dive_vl_min, lp0);
    budget = root_dive_budget(budget, dive_rel, dive_min, lp0);
    // Opportunistic mode caps each dive at 5% of the time left. After a barrier root the vector-length dive
    // (see MILP_BARRIER_VL_FIRST below) gets at least the root LP's own time (MILP_BARRIER_DIVE_TL = f x it,
    // default 1; 0: off): its dual simplex equivalent is in the budget above, and the 5% cut every dive of
    // triptim1 at 120 s (4 s, 6-10k iterations); with 25 s, the vector-length dive found the optimum after a
    // 30 s root LP (155 steps, 45353 iterations, 20 s). Not the other dives: all three at the barrier's time
    // (uccase9, 21 s, 2 threads, 70 s limit) took the root heuristics to the time limit before the tree.
    static const double barrier_dive_tl = knob("MILP_BARRIER_DIVE_TL", 1.0);
    const double tl = capped(std::max(2.0, 0.05 * remaining()));
    const double tl_vl = barrier_equiv() ? capped(std::max(tl, barrier_dive_tl * root_barrier_time_)) : tl;
    const double cut = cutoff(w);
    // MILP_DIVE_DEDUP (default 1; 0: off): no guided dive without an incumbent, where it is the fractional dive
    // again (same LP, same choices: puriri deterministic 21691 iterations each; in the sub-MIPs, which
    // start without an incumbent, every time).
    static const bool dedup = knob("MILP_DIVE_DEDUP", 1) > 0;
    std::vector<Task> tasks;
    // The cut loop's record (MILP_CUTLOOP_HEUR=2, see clh_level_).
    bool rec_no_guided = false;
    if (clh_rec_ && !inc_p->empty()) {
      std::lock_guard<std::mutex> lk(clh_mu_);
      rec_no_guided = !clh_rec_due_[kClhDive] && clh_dive_guided_ && !clh_dive_limit_;
    }
    // MILP_ROOT_DIVE_ONE = k (default 0: off; T-0986): the main search with fewer than k threads (2: one thread only;
    // 3: one and two) runs the vector-length dive alone. With few threads the dives run one after another before the
    // tree: 78 of the 145 s of root heuristics on 54 short core models at one thread, 13 improvements in 258 dives
    // (T-0952); without the vector-length dive decomp2, neos-950242 and drayage-25-23 lose their point. The search's
    // own thread count, not nthr: the heuristics beside the tree (MILP_ROOT_HEUR_RULE) have nthr = 1 at 4 threads.
    static const int root_dive_one = static_cast<int>(knob("MILP_ROOT_DIVE_ONE", 0));
    const bool one_dive = opts_.sub_mip_heuristics && threads_ < root_dive_one;
    if (one_dive) {  // one line for each root where it acts (restarted roots too)
      log_.log(1, "Root dives: the vector-length dive alone at %d thread%s (MILP_ROOT_DIVE_ONE=%d)\n", threads_,
               threads_ == 1 ? "" : "s", root_dive_one);
    }
    for (DiveRule rule : kRules) {
      if (one_dive && rule != DiveRule::VectorLength) continue;
      if (dedup && rule == DiveRule::Guided && inc_p->empty()) continue;
      if (rec_no_guided && rule == DiveRule::Guided) {
        ++clh_skip_dives_;
        continue;
      }
      if (!rh_runs(kRhDive + static_cast<int>(rule))) continue;  // ran in the wait (MILP_ROOT_HEUR_RULE_BUDGET)
      const double cap = rule == DiveRule::VectorLength ? tl_vl : tl;
      const long long rule_budget = rule == DiveRule::VectorLength ? budget_vl : budget;
      tasks.push_back([&, rule, inc_p, budget = rule_budget, cap, cut](Result& r) {
        r.kind = kRhDive + static_cast<int>(rule);
        const std::vector<double>& inc = *inc_p;
        DualSimplex lp = hlp;
        lp.set_weight_threads(1);  // the dives run side by side
        std::unique_ptr<DomainPropagator> prop;
        // The row copy shared with the other propagators of p_ (12 bytes per nonzero for each dive otherwise).
        if (!no_dive_prop) prop = std::make_unique<DomainPropagator>(p_, &prop_problem() == &p_ ? prop_rows() : nullptr);
        DiveLimits lim;
        lim.cutoff = cut;
        lim.iteration_budget = budget;
        // At most the time left when the dive starts: cap is set before the tasks queue up (--deterministic:
        // the whole time left, so with more dives than threads a queued dive ran that long again;
        // ns1116954 2 threads ended 109 s past its limit).
        lim.time_limit = wait_clip(std::min(cap, remaining()));
        if (!clock_free()) r.cap = lim.time_limit;  // MILP_ROOT_REPAIR_CAP
        std::vector<double> sol;
        const double t0 = timer_.elapsed();
        DiveOutcome out;
        const bool ok = dive(p_, lp, rule, rounding_, inc.empty() ? nullptr : &inc, lim, sol, &r.iters, prop.get(), &out);
        r.dive_iters = r.iters;
        if (ok) r.x = std::move(sol), r.source = to_string(rule);
        log_.log(hlog, "  root %s: %s, %d steps, %lld iters (budget %lld), %.2fs (cap %.2fs)\n", to_string(rule),
                 ok ? "found" : out.limit_hit ? "failed at its limit" : "failed", out.steps, r.iters, budget,
                 timer_.elapsed() - t0, lim.time_limit);
      });
    }
    if (merge_phases) dive_tasks = std::move(tasks);
    else run_tasks(tasks);
  }

  // Phase 2: feasibility pump (+ RENS around its closest point) if nothing was
  // found yet, and RENS around the root LP point.
  std::vector<Task> tasks;
  // MILP_SUB_FP (default 0; 1: as before): no pump in an improvement sub-MIP (a search with a cutoff and no
  // sub-MIPs of its own: RINS, mutation, crossover, RENS with an incumbent). The pump does not know the
  // cutoff, and its points are rarely below it (opportunistic, 13 core instances: 6 new sub-MIP
  // incumbents from 94 pumps, 26-47% of the sub-MIPs' LP iterations on pg5_34 / pg / nu25-pr12).
  static const bool sub_fp = knob("MILP_SUB_FP", 0) > 0;
  const bool improvement_sub = !opts_.sub_mip_heuristics && is_finite(external_cutoff_);
  if (!is_finite(incumbent(w)) && std::getenv("MILP_NO_FP") == nullptr && (sub_fp || !improvement_sub)) {
    tasks.push_back([&](Result& r) {
      r.kind = kRhPump;
      FeasPumpLimits lim;
      lim.time_limit = capped(std::min(10.0, 0.1 * remaining()));
      lim.iteration_budget = std::max<long long>(20000, 20 * lp_iters_.load());
      lim.seed = params_.seed;
      static const int fp_stall = static_cast<int>(knob("MILP_FP_STALL", 20));
      lim.stall_rounds = fp_stall;
      std::vector<double> closest, sol;
      const double t0 = timer_.elapsed();
      const bool ok = feasibility_pump(p_, hlp, lim, sol, &r.iters, &closest);
      fp_iters_ += r.iters;
      ++fp_runs_;
      log_.log(hlog, "  root feasibility pump: %s, %lld iters, %.2fs\n", ok ? "found" : "failed", r.iters,
               timer_.elapsed() - t0);
      if (ok) {
        r.x = std::move(sol), r.source = "feasibility pump";
      } else if (!closest.empty() && opts_.sub_mip_heuristics) {
        // Stage 3: RENS around the LP point closest to integrality.
        SubMipLimits sl = sub_limits();
        sl.node_limit = 2000;
        sl.work_limit = params_.deterministic ? det_secs(10.0) : -1;
        sl.time_limit = capped(std::min(10.0, 0.1 * remaining()));
        const double t1 = timer_.elapsed();
        const bool ok3 = rens(p_, closest.data(), kInf, sl, sol);
        if (ok3) r.x = std::move(sol), r.source = "feasibility pump + RENS";
        log_.log(3, "  root FP + RENS: %s, %.2fs\n", ok3 ? "found" : "failed", timer_.elapsed() - t1);
      }
    });
  }
  static const bool fpr_lp = knob("MILP_FPR_LP", 0.0) != 0.0;  // opt-in until the end-to-end A/B
  if (fpr_lp && !is_finite(incumbent(w))) {
    tasks.push_back([&](Result& r) {  // LP-guided fix-propagate-repair (reads w.xnode only)
      r.kind = kRhFpr;
      std::vector<double> sol;
      if (fpr_run_lp(w.xnode, sol)) r.x = std::move(sol), r.source = "fix-propagate-repair (LP)";
    });
  }
  // The cut loop's record (MILP_CUTLOOP_HEUR=2, see clh_level_).
  const bool rens_rec = clh_rec_ && is_finite(incumbent(w));
  bool rens_skip = false;
  bool rens_inside = false;  // RENS runs inside the 0.5% skip (MILP_ROOT_RENS_SKIP_GAP)
  if (rens_rec) {
    std::lock_guard<std::mutex> lk(clh_mu_);
    // Skipped within 0.5% of the root bound (MILP_ROOT_RENS_SKIP_GAP: within its gap, or the gap closed).
    static const double rens_skip_gap = root_rens_skip_gap();
    const double now_inc = incumbent(w), scale = std::max(1.0, std::abs(now_inc + p_.offset));
    const bool within = now_inc - root_bound_ <= kRootSkipGap * scale;
    const bool near = rens_skip_gap == kRootSkipGap
                          ? within
                          : now_inc - root_bound_ <= rens_skip_gap * scale || gap_closed_at(root_bound_, now_inc);
    const bool spent = !clh_rec_due_[kClhRens] && clh_rens_exhausted_;
    rens_skip = near || spent;
    if (rens_skip) ++clh_skip_rens_;
    if (near && !within && !spent) ++g_rrens_outside;
    rens_inside = within && !near && !spent;
  }
  // MILP_ROOT_RENS_ASYNC=1 (T-0921; default 0: off; RensSide): the RENS task may leave its sub-MIP beside the tree.
  // Opportunistic mode with two threads or more, before the tree (rens_side_ok_), without a work stop (the tasks then
  // run in lanes). lns_off: the LNS rounds after the tasks will not run whatever the incumbent (lns_phase_body's own
  // conditions); with them to come the task waits as before (n5-3, seymour1: RENS ends the first phase, LNS follows).
  static const bool rens_async = knob("MILP_ROOT_RENS_ASYNC", 0) > 0;
  bool lns_off = false;
  auto lns_idle = [&] {  // no LNS round after the tasks (an incumbent within 0.5% of the root bound skips them)
    return lns_off || incumbent(w) - root_bound_ <= 5e-3 * std::max(1.0, std::abs(incumbent(w) + p_.offset));
  };
  if (rens_async && rens_side_ok_ && part == 0 && threads_ > 1 && nthr > 1 && !w.det && !clock_free() &&
      !no_submip && opts_.sub_mip_heuristics && opts_.root_heuristics && !rens_skip && work::stop_left() < 0 &&
      !rens_side_th_.joinable()) {
    rens_side = std::make_shared<RensSide>();
    const long long root_iters = w.lp.iterations() + (barrier_equiv() ? root_lp_equiv_iters_ : 0);
    lns_off = no_root_lns || root_iters < 2000 || !opts_.root_lns;
  }
  // MILP_ROOT_HEUR_RULE_BUDGET: the wait has an incumbent, so of the tasks here it runs RENS only (and the dives);
  // beside the tree after it, RENS only if it did not start in the wait.
  if (!no_submip && opts_.sub_mip_heuristics && opts_.root_heuristics && !rens_skip && rh_runs(kRhRens)) {
    const double below = incumbent(w) + p_.offset;
    if (rens_inside) ++g_rrens_inside;
    // Only FP reads the root LP concurrently.
    tasks.push_back([&, below, rens_inside, d = hlp.reduced_costs()](Result& r) {
      r.kind = kRhRens;
      SubMipLimits lim = sub_limits();
      lim.time_limit = capped(std::min(10.0, 0.1 * remaining()));
      // At most ~3x the root's time (>= 2 s): the 1000-node limit is out of reach when nodes are
      // slow, and the 10 s cap then went to a sub-MIP the tree search would put to better use
      // (rmatr100-p10: 10 s RENS after a 0.1 s root; neos-1445765: 10 s twice, failing after the restart).
      // Not in deterministic mode, where a binding time limit would make the result timing dependent.
      // After a restart (the first root ran RENS already, and its incumbent is the start point) at
      // most about the restarted root's time (h80x6320d: 10 s failing RENS after a 3.4 s root, then
      // a 3 s tree).
      if (!params_.deterministic) {
        static const double floor_scale = knob("MILP_ROOT_HEUR_FLOOR", 1.0);
        lim.time_limit = std::min(lim.time_limit, opts_.start.empty() ? std::max(2.0 * floor_scale, 3.0 * t_root)
                                                                      : std::max(1.0 * floor_scale, t_root));
        lim.time_limit = wait_clip(lim.time_limit);
      }
      lim.node_limit = 1000;
      lim.work_limit = det_sub_work;
      lim.retry_empty_only = rens_rec;
      double cut = below;
      SubMipStats ss;
      lim.stats = &ss;
      // MILP_GROUP_LNS: the plan's sub-MIP takes a part of this allowance; RENS gets the rest, below its point.
      if (!opts_.group_lns.empty() && !group_lns_tried_.exchange(true) && root_group_lns(lim, cut, r.x)) {
        r.source = kGroupLnsSource;
      }
      std::vector<double> sol;
      const double t0 = timer_.elapsed();
      bool ok = false;
      if (!rens_side) {
        ok = rens(p_, hx.data(), cut, lim, sol, &d);
      } else {
        // MILP_ROOT_RENS_ASYNC: the sub-MIP on its own thread (copies of the point and the reduced costs, its stop
        // heur_stop_ as the root heuristics' beside the tree), this task waiting for it as it would for its own.
        RensSide& js = *rens_side;
        lim.stats = &js.ss;
        rens_side_th_ = std::thread(inherit_interrupt([this, job = rens_side, lim, x = hx, d, cut, t0] {
          bool found = false;
          std::vector<double> pt;
          {
            work::Collect wc(&job->work);
            LocalStopScope scope(&heur_stop_);
            found = rens(p_, x.data(), cut, lim, pt, &d);
          }
          {
            std::lock_guard<std::mutex> lk(job->mu);
            if (!job->released) {
              job->ok = found;
              job->sol = std::move(pt);
              job->done = true;
              job->cv.notify_all();
              return;
            }
          }
          // The task has returned: the point is offered here (as run_tasks' early publish would have).
          const bool win = found && try_incumbent(pt, "RENS");
          log_.log(2, "  root RENS beside the tree: %s, %lld nodes, %lld iters, %.2fs, ended at %.2fs\n",
                   win ? "improved" : found ? "found" : "failed", job->ss.nodes, job->ss.lp_iterations,
                   timer_.elapsed() - t0, timer_.elapsed());
          std::lock_guard<std::mutex> lk(rh_mu_);
          RhAcct& a = rh_acct_[kRhRens];
          ++a.runs, a.found += found, a.wins += win, a.secs += timer_.elapsed() - t0;
        }));
        bool released = false;
        {
          // Released once it is the batch's last task, an incumbent exists and no LNS round follows; the 20 ms
          // wake-ups see incumbents found elsewhere (the FJ helper).
          std::unique_lock<std::mutex> lk(js.mu);
          while (!js.done) {
            if (js.left <= 1 && is_finite(incumbent(w)) && lns_idle()) {
              js.released = released = true;
              break;
            }
            js.cv.wait_for(lk, std::chrono::milliseconds(20));
          }
        }
        if (released) {
          r.kind = -1;  // counted by the thread when it ends
          if (rh_deadline_ < kInf) rh_started_.fetch_or(1u << kRhRens);  // MILP_ROOT_HEUR_RULE_BUDGET: not again
          log_.log(2, "  root RENS goes on beside the tree (the last root heuristic, incumbent %.10g) after %.2fs, at %.2fs\n",
                   p_.display_sense * (incumbent(w) + p_.offset), timer_.elapsed() - t0, timer_.elapsed());
          return;
        }
        rens_side_th_.join();
        work::add(js.work);
        ok = js.ok;
        sol = std::move(js.sol);
        ss = js.ss;
      }
      if (ok && r.source) count_group_lns_point(GroupLnsPoint::Beaten);
      if (ok) r.x = std::move(sol), r.source = "RENS";
      if (ok && rens_inside) ++g_rrens_inside_found;
      log_.log(3, "  root RENS: %s, %lld nodes, %lld iters, %.2fs\n", ok ? "found" : "failed", ss.nodes, ss.lp_iterations,
               timer_.elapsed() - t0);
    });
  }
  // MILP_LATTICE_PAIR (T-0579; lattice.hpp): the near-parallel lattice step around the root LP point, at a root
  // without an incumbent in a problem with a pair (lattice_, found at the start of run()). A problem without one
  // gets no task, so its root runs as with the switch off. Its place here is fixed (after RENS, before the LP
  // sub-MIP, as T-0578 measured it); its limits are 200 nodes per sub-MIP, at most 6 sub-MIPs, and 1e9 units of LP
  // work for them all (det_secs(1.0), in both modes), the clock (2 s, a tenth of the time left) only where
  // capped() has one: a deterministic root gets the same point at any thread count.
  if (lattice_pair_mode() > 0 && !lattice_.empty() && !no_submip && opts_.sub_mip_heuristics &&
      !is_finite(incumbent(w))) {
    const double cut = incumbent(w) + p_.offset;
    tasks.push_back([&, cut](Result& r) {
      r.kind = kRhLattice;
      SubMipLimits lim = sub_limits();
      lim.time_limit = capped(std::min(2.0, 0.1 * remaining()));
      lim.node_limit = 200;
      lim.min_fixed_fraction = 0.0;
      lim.work_limit = det_secs(1.0);
      std::vector<double> sol;
      LatticeStats ls;
      const double t0 = timer_.elapsed();
      const bool ok = lattice_pair_step(p_, lattice_, hx.data(), cut, lim, 6, sol, &ls);
      // The point is handed over as every task's: try_incumbent after the join (in opportunistic mode as soon as
      // the task ends), so the ordinary acceptance judges it against p_, and the solve's ordinary final check
      // against the original model. The error-free fold of the pair's terms was for the sub-MIP's rows only;
      // nothing here vouches for the point.
      if (ok) r.x = std::move(sol), r.source = "lattice pair";
      ++lattice_calls_;
      lattice_found_ += ok;
      lattice_tried_ += ls.tried;
      lattice_nodes_ += ls.nodes;
      log_.log(3, "  root lattice pair: %s, %d pairs, %d candidates, %d sub-MIPs, %lld nodes, %lld work, %.2fs\n",
               ok ? "found" : "failed", static_cast<int>(lattice_.pairs.size()), ls.candidates, ls.tried, ls.nodes,
               ls.lp_work, timer_.elapsed() - t0);
    });
  }
  static const bool lp_rens_on = std::getenv("MILP_NO_LP_RENS") == nullptr;
  if (lp_rens_on && !no_submip && opts_.sub_mip_heuristics && !is_finite(incumbent(w))) {
    const double cut = incumbent(w) + p_.offset;
    // MILP_LP_RENS_REL = r (default 1; 0: the old caps): a budget relative to the root's own cost instead of
    // the 2 s / 2x floors (the root waits for this task; enlight_hard: 1.06 s after a 0.3 s root where every
    // other task failed in 0.01 s): at most max(0.5 s, r x the root's time), deterministic max(5e7, 3 r x
    // the root LP work) work units (as det_sub_iters: 3x the LP work ~ the root's time); and no retry after
    // a first sub-MIP proved infeasible (lp_rens stop_blind).
    static const double lp_rens_rel = knob("MILP_LP_RENS_REL", 1.0);
    tasks.push_back([&, cut](Result& r) {
      r.kind = kRhLpRens;
      SubMipLimits lim = sub_limits();
      lim.time_limit = capped(std::min(std::max(2.0, t_root), 0.1 * remaining()));
      lim.node_limit = 1000;
      if (params_.deterministic) lim.work_limit = std::max(det_secs(2.0), root_units);
      if (lp_rens_rel > 0.0) {
        lim.time_limit = std::min(lim.time_limit, capped(std::max(0.5, lp_rens_rel * t_root)));
        if (params_.deterministic) {
          lim.work_limit = std::min(lim.work_limit, std::max(det_secs(0.5), static_cast<long long>(lp_rens_rel * static_cast<double>(root_units))));
        }
      }
      SubMipStats ss;
      lim.stats = &ss;
      if (&prop_problem() == &p_) lim.prop_rows = prop_rows();
      LpRensStats ls;
      std::vector<double> sol;
      const double t0 = timer_.elapsed();
      static const double target = knob("MILP_LP_RENS_TARGET", 0.7);
      static const int attempts = static_cast<int>(knob("MILP_LP_RENS_ATTEMPTS", 4));
      const bool ok = lp_rens(p_, hlp, cut, lim, sol, target, attempts, &ls, lp_rens_rel > 0.0);
      r.iters = ls.dive_iterations;
      if (ok) r.x = std::move(sol), r.source = "root LP sub-MIP";
      log_.log(3, "  root LP sub-MIP: %s, %d sub-MIPs, rate %.2f, %lld nodes, %lld iters, %.2fs\n", ok ? "found" : "failed",
               ls.attempts, ls.last_rate, ss.nodes, ss.lp_iterations, timer_.elapsed() - t0);
    });
  }
  // MILP_BARRIER_VL_FIRST (default 1; 0: off): after a barrier root the vector-length dive (the last of
  // dive_tasks) goes first. Its LP re-solves are as expensive as the root LP is large, and it needs the fewest:
  // triptim1 76-155 steps (3-20 s) to the optimum, coefficient 367-434 and fractional 1500-3250 failing; with
  // 2 threads it was queued behind the sub-MIPs and two dives that failed, and started 42 s after the root
  // (solved at 83 s; first: 47 s).
  static const bool vl_first = knob("MILP_BARRIER_VL_FIRST", 1) > 0;
  if (vl_first && barrier_equiv() && root_barrier_time_ > 0.0 && !dive_tasks.empty()) {
    tasks.insert(tasks.begin(), std::move(dive_tasks.back()));
    dive_tasks.pop_back();
  }
  for (Task& t : dive_tasks) tasks.push_back(std::move(t));
  const double t_tasks = timer_.elapsed();
  run_tasks(tasks);
  rh_wall_tasks_ += timer_.elapsed() - t_tasks;

  // MILP_ROOT_LNS_FIRST (default 0: off; gozwei/popso#4 item 1): with an incumbent at the start of the root
  // heuristics (a user start, a point found before the root LP ended, the incumbent carried over a restart),
  // the rounds ran before the dives and the sub-MIPs above (see lns_first there); they run again here only if
  // those improved the incumbent since. MILP_ROOT_LNS_FIRST=2: the rounds go on from the one before the dives.
  if (lns_first_ran && !(incumbent(w) < lns_first_inc)) return;
  if (part == 1) return;
  lns_phase(lns_carry.next > 0 ? &lns_carry : nullptr);
}

// The rows each orbitope's fixing uses at the node with this path and change (MILP_ORBITOPE_FULL): its packing rows
// in their static order, then every other matrix row when the path first bounds one of its entries (the path's
// segments oldest first, then the change), until the path bounds a column the orbitope's swaps move that is no
// matrix entry (a small orbit of integers or continuous columns, a larger orbit): the rows stay as they are from
// there on ("frozen").
//
// Why the search keeps a representative of every solution x below the cutoff. The order is the one of van Doornmalen
// and Hojny, "A unified framework for symmetry handling" (arXiv 2211.01295, section 3, Example 4 "Specialized for
// orbitopal fixing", which satisfies their Theorem 1's conditions C1-C4: a row joins the order when a branching first
// bounds one of its entries, the order is inherited otherwise; with the columns not permuted, the dynamic variant
// of Bendotti, Fouilhoux and Rottner); the fixing for a given order is the latter's full-orbitope fixing (Math.
// Program. 186, 2021). Here the order also takes the rows the path's reduced-cost fixings touch, keeps the packing
// rows first, and freezes on a bound of a moved column outside the matrix (the paper's matrix is all the problem's
// variables). The argument, directly: let R(n) be a node n's rows and Lex(R) the points whose matrix columns are
// lexicographically non-increasing over R. The root holds a point y of x's orbit in Lex(R(root)), R(root) the packing
// rows (the static orbitope's argument). Claim: if a node n holds a point y_n of the orbit in Lex(R(n)), one of its
// children c holds one in Lex(R(c)).
//  - n's children share the segment with n's own change and reduced-cost fixings and then bound the same column j
//    (the down child's orbital fixings, in a segment of its own, bound columns outside every orbitope: orbital
//    branching uses the generators of the other components). So R(c) is the same for every child: R(n) followed
//    by the rows that segment and j add (E), or R(n) if n is frozen.
//  - y' = y_n with the blocks that are equal on R(n) sorted stably by E, descending, through the verified swaps:
//    y' is in the orbit and in Lex(R(c)), and equal to y_n on the entries of R(n)'s rows and on the columns the
//    swaps do not move (frozen: y' = y_n).
//  - n's path bounds no other columns (a bound on another moved column freezes the rows, one on another matrix row
//    adds that row), so y' is inside n's path. It is in Lex(R(n)), as R(n) is a prefix of R(c): n's propagation,
//    orbitopal fixing and reduced-cost fixings hold for every point of n's domain below the cutoff, so they keep
//    y' as they keep y_n; and n's branching splits the domain, so a child holds y'.
// R(c) depends on the path only, which a node carries to whatever thread processes it. The packing rows' own rule
// (orbitope_propagate) is the static orbitope's: it holds on Lex(packing rows), which contains Lex(R) for every R
// that starts with them. The debug point follows the same chain: debug_sol_ is canonical for the packing rows, and
// sorting it stably by R(n) is y_n for every n on its path (orb_point).
void Search::orb_rows(const PathSeg* path, const BoundChange& change, OrbRows& r) const {
  const size_t no = orbs_.size();
  if (r.order.size() != no) {
    r.order.assign(no, {});
    r.in.assign(no, {});
    r.frozen.assign(no, 0);
    for (size_t k = 0; k < no; ++k) {
      r.order[k].resize(static_cast<size_t>(orbs_[k].rows));
      std::iota(r.order[k].begin(), r.order[k].end(), Index{0});
      r.in[k].assign(static_cast<size_t>(orbs_[k].rows + orbs_[k].extra), 0);
    }
  }
  for (size_t k = 0; k < no; ++k) {
    std::vector<Index>& ord = r.order[k];
    for (size_t q = static_cast<size_t>(orbs_[k].rows); q < ord.size(); ++q) r.in[k][static_cast<size_t>(ord[q])] = 0;
    ord.resize(static_cast<size_t>(orbs_[k].rows));
    r.frozen[k] = 0;
  }
  auto see = [&](const BoundChange& bc) {
    const int k = orb_of_[static_cast<size_t>(bc.col)];
    if (k < 0 || r.frozen[static_cast<size_t>(k)]) return;
    const Index i = orb_row_[static_cast<size_t>(bc.col)];
    if (i < 0) {
      r.frozen[static_cast<size_t>(k)] = 1;
      return;
    }
    if (i < orbs_[static_cast<size_t>(k)].rows || r.in[static_cast<size_t>(k)][static_cast<size_t>(i)]) return;
    r.in[static_cast<size_t>(k)][static_cast<size_t>(i)] = 1;
    r.order[static_cast<size_t>(k)].push_back(i);
  };
  r.segs.clear();
  for (const PathSeg* sg = path; sg; sg = sg->parent()) r.segs.push_back(sg);
  for (auto it = r.segs.rbegin(); it != r.segs.rend(); ++it) (*it)->for_each(see);
  if (change.col >= 0) see(change);
}

void Search::orb_point(const OrbRows& r, std::vector<double>& y, bool* moved) const {
  *moved = false;
  for (size_t k = 0; k < orbs_.size(); ++k) {
    if (r.order[k].size() <= static_cast<size_t>(orbs_[k].rows)) continue;
    if (!*moved) y = debug_sol_, *moved = true;
    orbitope_canonicalize(orbs_[k], y, &r.order[k]);
  }
}

bool Search::orbitope_pass(Worker& w, bool trail_on, bool* lex_fail) {
  std::vector<Index> tight;
  std::vector<char> ones;
  std::vector<LexFix> lex;
  for (int round = 0; round < 8; ++round) {
    tight.clear();
    ones.clear();
    for (size_t k = 0; k < orbs_.size(); ++k) {
      const Orbitope& o = orbs_[k];
      bool ok = o.rows == 0 || orbitope_propagate(o, w.lb, w.ub, tight, ones);
      if (ok && orb_dyn_ && w.orb.order[k].size() > static_cast<size_t>(o.rows)) {
        const size_t t0 = tight.size();
        ok = orbitope_propagate_lex(o, w.orb.order[k], w.lb, w.ub, tight, ones, w.orb_scratch);
        orb_lex_fixed_ += static_cast<long long>(tight.size() - t0);
        if (!ok) ++orb_lex_pruned_;
      }
      if (!ok) {
        // Bounds tightened before the failure are reset with the node's other changes.
        for (Index j : tight) w.changed.push_back(j);
        return false;
      }
    }
    // The orbitopes' changes are tight[0, n_orb), the lexicographic reduction's (lex) follow.
    const size_t n_orb = tight.size();
    if (!lex_.empty()) {
      lex.clear();
      bool ok = true;
      for (const LexInvolution& g : lex_) {
        if (!lexred_propagate(g, w.lb, w.ub, lex)) {
          ok = false;
          break;
        }
      }
      for (const LexFix& f : lex) tight.push_back(f.col);
      if (!ok) {
        for (Index j : tight) w.changed.push_back(j);
        *lex_fail = true;
        return false;
      }
    }
    if (tight.empty()) return true;
    orb_fixed_ += static_cast<long long>(n_orb);
    if (tight.size() > n_orb) lex_fixed_ += static_cast<long long>(tight.size() - n_orb);
    for (size_t k = 0; k < tight.size(); ++k) {
      const Index j = tight[k];
      // Recorded as decisions: valid literals of learned clauses on the representatives.
      if (trail_on) {
        if (k < n_orb) w.trail.push(j, ones[k] == 0, ones[k] ? 1.0 : 0.0, BoundTrail::kDecision);
        else w.trail.push(j, lex[k - n_orb].upper, lex[k - n_orb].val, BoundTrail::kDecision);
      }
      w.changed.push_back(j);
    }
    w.prop->trail = trail_on ? &w.trail : nullptr;
    w.tightened.clear();
    const bool ok = w.prop->propagate(w.lb, w.ub, tight, w.tightened);
    w.prop->trail = nullptr;
    w.prop_work += w.prop->last_work;
    work::add(w.prop->last_work);
    for (Index j : w.tightened) w.changed.push_back(j);
    if (!ok) {
      if (trail_on) learn_prop_conflict(w, "propagation");
      return false;
    }
    if (w.tightened.empty()) return true;
  }
  return true;
}

int Search::process_impl(Worker& w, Node& node, Node* children) {
  DualSimplex& lp = w.lp;
  w.node_sym = orb_fix_ ? node.sym.get() : nullptr;
  if (w.lb.empty()) {
    w.glb = p_.col_lb;
    w.gub = p_.col_ub;
    w.lb = p_.col_lb;
    w.ub = p_.col_ub;
    w.prop = std::make_unique<DomainPropagator>(prop_problem(), prop_rows());
    static const bool no_objprop = std::getenv("MILP_NO_OBJPROP") != nullptr;
    if (!no_objprop) w.prop->enable_objective();
    w.prop->robust = prop_robust_enabled();
    // Continuous bounds too (big-M models: jobshop_large 42 -> 18 s, cvrp_large 4.0 -> 1.6 s; rocI-4-11
    // prunes by infeasibility through continuous chains). MILP_PROP_CONT=0: integers only as before.
    w.conf = std::make_unique<ConflictPool>(p_.num_cols(), conf_capacity_);
    if (conflicts_ && prop_conflicts_) {
      // At most ~20 MB of trail per worker; a node with a longer trail is not analysed.
      w.trail.init(p_.num_cols(), std::min<size_t>(2 * static_cast<size_t>(p_.num_cols()) + 20000, 500000));
    }
  }
  if (node.id != 0 && gdead_.load(std::memory_order_relaxed)) {
    // MILP_CONF_GLOBAL_EMPTY: no point better than the cutoff is left anywhere (global_empty). Not counted as a
    // node: nothing is done at it.
    ++gdead_closed_;
    count_outcome(1, node.depth);
    return 0;
  }
  conf_gate_step(w);
  if (!w.cg_closed) pull_conflicts(w);
  if (w.gfix_seen < gfix_log_.published()) {
    // Pick up global bound tightenings found since the last node.
    std::lock_guard<std::mutex> lk(gfix_mu_);
    for (; w.gfix_seen < gfix_log_.size(); ++w.gfix_seen) {
      const BoundChange& g = gfix_log_[w.gfix_seen];
      w.glb[g.col] = std::max(w.glb[g.col], g.lb);
      w.gub[g.col] = std::min(w.gub[g.col], g.ub);
      w.changed.push_back(g.col);
      if (impl_) w.impl_gnew.push_back(g.col);
    }
  }
  if (impl_ && !w.impl_gnew.empty()) impl_global(w);
  // Reset bounds changed by the previous node, then apply this node's.
  for (Index j : w.changed) {
    lp.set_col_bounds(j, w.glb[j], w.gub[j]);
    w.lb[j] = w.glb[j];
    w.ub[j] = w.gub[j];
  }
  w.changed.clear();
  // The path is newest-first; apply oldest-first so later changes win.
  w.segs.clear();
  for (const PathSeg* sg = node.path.get(); sg; sg = sg->parent()) w.segs.push_back(sg);
  w.seeds.clear();
  static const bool no_prop = std::getenv("MILP_NO_PROP") != nullptr;
  // With a trail (conflict analysis), each path change is a decision whose
  // level is its depth on the path; implied bounds get the highest level among
  // the bounds they were derived from.
  w.learn_node = conf_learn_turn(w) && !w.cg_closed;
  const bool use_trail = !w.trail.last.empty() && !no_prop && w.learn_node;
  if (use_trail) w.trail.clear();
  else if (!w.trail.last.empty()) w.trail.clear(), w.trail.overflow = true;  // not maintained at this node
  bool path_infeasible = false;
  auto apply = [&](const BoundChange& bc) {
    const Index j = bc.col;
    const double l = std::max(bc.lb, w.glb[j]), u = std::min(bc.ub, w.gub[j]);
    if (use_trail) {
      ++w.trail.level;
      if (l > w.lb[j]) w.trail.push(j, false, l, BoundTrail::kDecision);
      if (u < w.ub[j]) w.trail.push(j, true, u, BoundTrail::kDecision);
    }
    w.lb[j] = std::max(w.lb[j], l);  // later changes on the path are tighter
    w.ub[j] = std::min(w.ub[j], u);
    if (w.lb[j] > w.ub[j]) path_infeasible = true;
    w.changed.push_back(j);
    w.seeds.push_back(j);
  };
  for (auto it = w.segs.rbegin(); it != w.segs.rend(); ++it) (*it)->for_each(apply);
  if (node.change.col >= 0) apply(node.change);  // the node's own branching bound comes last
  if (orb_dyn_) {
    orb_rows(node.path.get(), node.change, w.orb);
    if (!debug_sol_.empty()) orb_point(w.orb, w.dbg, &w.dbg_moved);
  }
  // Root strong branching fixings of the previous pass (already global bounds): propagate them.
  const bool root_prop = node.id == 0 && !root_seeds_.empty();
  if (root_prop) w.seeds.insert(w.seeds.end(), root_seeds_.begin(), root_seeds_.end());
  if (path_infeasible) {  // global fixings contradict this node's branching
    for (Index j : w.changed) lp.set_col_bounds(j, w.lb[j], std::max(w.lb[j], w.ub[j]));
    ++nodes_;
    ++w.nodes;
    count_outcome(0, node.depth);
    return 0;
  }
  // Debug: which reduction excludes the known optimum from a node that contains it (with MILP_ORBITOPE_FULL, the
  // node's own symmetric copy of it: orb_point).
  const std::vector<double>& dsol = dbg_point(w);
  auto dbg_out = [&](const char* step) {
    if (dsol.empty()) return false;
    for (Index j = 0; j < p_.num_cols(); ++j) {
      if (dsol[j] < w.lb[j] - 1e-6 || dsol[j] > w.ub[j] + 1e-6) {
        if (step) log_.log(0, "DEBUG-SOL: node %lld: %s excludes the optimum (col %d = %g, bounds [%g, %g])\n", node.id, step, j, dsol[j], w.lb[j], w.ub[j]);
        return true;
      }
    }
    return false;
  };
  // Only while the debug point is better than the cutoff (reductions may drop points that are not).
  const bool dbg_in = !dsol.empty() && p_.objective(dsol) - p_.offset < cutoff(w) - 1e-9 && !dbg_out(nullptr);
  // Domain propagation: implied bounds or infeasibility without an LP solve.
  w.phase(kPhProp);
  if (!no_prop && !w.seeds.empty()) {
    w.prop->set_objective_cutoff(cutoff(w));
    // Continuous bounds too, while that pays off (big-M models: jobshop_large 53 -> 14 s, 194k -> 19k
    // nodes; cvrp_large 4.0 -> 1.6 s; rocI-4-11 prunes through continuous chains). On other models it
    // only costs (neos-2978193-inde: propagation became the top hotspot, nodes 2x slower): a node's
    // continuous propagation is useful if a row failed or tightened an integer with a continuous bound
    // tightened in the same call. Below one useful node in 20 (decayed counts), only every 16th node
    // propagates continuous bounds (to keep measuring). MILP_PROP_CONT=0: integers only as before;
    // 2: always.
    static const int prop_cont = static_cast<int>(knob("MILP_PROP_CONT", 1));
    const bool cont_on = prop_cont == 2 || (prop_cont == 1 && (w.cont_calls < 50.0 || w.cont_useful >= 0.05 * w.cont_calls ||
                                                             w.nodes % 16 == 0));
    w.prop->continuous = cont_on;
    // The objective cutoff row likewise (it is dense on many models: eil33-2, 4.5k columns, spent more
    // time in propagation than in node LPs, 20% of the run): useful when it failed or tightened a bound;
    // below one useful node in 20 only every 16th node uses it. Needs a finite cutoff to do anything.
    const bool obj_cut = is_finite(cutoff(w));
    const bool obj_on = !obj_cut || w.obj_calls < 50.0 || w.obj_useful >= 0.05 * w.obj_calls || w.nodes % 16 == 0;
    w.prop->objective = obj_on;
    w.prop->last_obj_useful = false;
    const size_t changed_before = w.changed.size();
    // MILP_PROP_ROBUST_DD's rechecks test the point themselves (propagation.hpp, debug_point).
    w.prop->debug_point = dbg_in ? dsol.data() : nullptr;
    w.prop->dd_debug_col = -1;
    const bool ok = propagate_node(w);
    w.prop->debug_point = nullptr;
    if (w.prop->dd_debug_col >= 0) {
      const Index j = w.prop->dd_debug_col;
      log_.log(0, "DEBUG-SOL: node %lld: MILP_PROP_ROBUST_DD's recheck of row %d excludes the optimum (col %d = %g, bounds "
               "[%g, %g])\n", node.id, w.prop->dd_debug_row, j, dsol[j], w.prop->dd_debug_lb, w.prop->dd_debug_ub);
    }
    if (cont_on) {
      w.cont_calls = 0.999 * w.cont_calls + 1.0;
      w.cont_useful = 0.999 * w.cont_useful + (w.prop->last_cont_useful > 0 ? 1.0 : 0.0);
    }
    if (obj_cut) ++(obj_on ? obj_prop_calls_ : obj_prop_skipped_);
    if (obj_on && obj_cut && w.prop->last_obj_useful) ++obj_prop_useful_;
    if (obj_on && obj_cut) {
      w.obj_calls = 0.999 * w.obj_calls + 1.0;
      w.obj_useful = 0.999 * w.obj_useful + (w.prop->last_obj_useful ? 1.0 : 0.0);
    }
    if (node.branch_var >= 0) {
      // A child proven infeasible by propagation counts as many inferences. The node propagates its
      // whole path, so the bounds it tightened are mostly those of the ancestors' branchings (the count
      // grew with the depth: on fhnw-binpack4-4 the inference score favoured columns branched on deep
      // in the tree). With a trail, only the bounds at the last decision level count: those that
      // depend on this node's own branching (SCIP's inference history; fhnw-binpack4-4 with the flat
      // hybrid score: 63k nodes / 5.9 s, all path bounds 103k / 6.9 s). MILP_INFER_PATH=1: all.
      static const bool infer_path = knob("MILP_INFER_PATH", 0) > 0;
      double inferences = ok ? static_cast<double>(w.changed.size() - changed_before) : 10.0;
      if (ok && use_trail && !w.trail.overflow && !infer_path) {
        long long own = 0;
        for (const BoundTrail::Entry& e : w.trail.e) own += e.kind != BoundTrail::kDecision && e.level == w.trail.level;
        inferences = static_cast<double>(own);
      }
      w.pc->update_inference(node.branch_var, node.branch_dir, inferences);
      if (w.det) w.inf_log.emplace_back(node.branch_var, node.branch_dir, inferences);
    }
    if (ok && root_prop) {
      // Root propagation of global fixings: globally valid (incl. the objective cutoff row). Integer
      // columns only become global bounds (continuous ones stay in the root LP: on dano3_3 they were
      // ~26k entries of the global bound log for every worker to replay).
      const size_t nchg = w.changed.size();
      for (size_t k = changed_before; k < nchg; ++k) {
        const Index j = w.changed[k];
        if (p_.is_int[j] && (w.lb[j] > w.glb[j] || w.ub[j] < w.gub[j])) root_tighten(w, j, w.lb[j], w.ub[j]);
      }
    }
    if (!ok) {
      // MILP_IMPL_PROP: a node with the optimum that propagation closed with the help of stored implications.
      if (dbg_in && impl_ && w.impl_fired && !dbg_out("propagation (with stored implications)")) {
        log_.log(0, "DEBUG-SOL: node %lld: propagation (with stored implications) failed, excludes the optimum (col -1)\n",
                 node.id);
      }
      if (use_trail) learn_prop_conflict(w, "propagation");
      for (Index j : w.changed) lp.set_col_bounds(j, w.lb[j], std::max(w.lb[j], w.ub[j]));
      ++nodes_;
      ++w.nodes;
      count_outcome(1, node.depth);
      return 0;
    }
  } else if (!w.trail.last.empty()) {
    w.trail.clear();  // no propagation: the trail is not maintained
    w.trail.overflow = true;
  }
  if (dbg_in) dbg_out(impl_ && w.impl_fired ? "propagation (with stored implications)" : "propagation");
  const bool dbg_in2 = dbg_in && !dbg_out(nullptr);
  // Orbital fixing (MILP_ORB_FIX; when it is valid: orbital_fixing), before the orbitope pass: at the root the
  // bounds so far hold for every improving point (global bounds and their propagation), so its fixings and their
  // propagation become global bounds there, as the root propagation's.
  if (w.node_sym && !no_prop) {
    const size_t from = w.changed.size();
    long long fixed = 0;
    Index bad = -1;
    const bool ok = orbital_fixing(w, *w.node_sym, use_trail && !w.trail.overflow, &fixed, &bad);
    (node.id == 0 ? ofix_root_ : ofix_node_) += fixed;
    if (!ok) {
      if (dbg_in2 && !dbg_out("orbital fixing") && bad >= 0) {
        log_.log(0, "DEBUG-SOL: node %lld: orbital fixing excludes the optimum (col %d = %g, bounds [%g, %g]: its orbit "
                 "has a 0 too)\n", node.id, bad, dsol[bad], w.lb[bad], w.ub[bad]);
      }
      for (Index j : w.changed) lp.set_col_bounds(j, w.lb[j], std::max(w.lb[j], w.ub[j]));
      ++ofix_pruned_;
      ++nodes_;
      ++w.nodes;
      count_outcome(1, node.depth);
      return 0;
    }
    if (node.id == 0 && fixed > 0) {
      const size_t nchg = w.changed.size();
      for (size_t k = from; k < nchg; ++k) {
        const Index j = w.changed[k];
        if (p_.is_int[j] && (w.lb[j] > w.glb[j] || w.ub[j] < w.gub[j])) root_tighten(w, j, w.lb[j], w.ub[j]);
      }
      dbg_global("root orbital fixing");
    }
    if (dbg_in2) dbg_out("orbital fixing");
  }
  bool lex_fail = false;
  if ((!orbs_.empty() || !lex_.empty()) && !no_prop && !orbitope_pass(w, use_trail && !w.trail.overflow, &lex_fail)) {
    if (dbg_in2) {
      log_.log(0, "DEBUG-SOL: node %lld: orbitope pass failed%s on a node containing the optimum\n", node.id,
               lex_fail ? " (lexicographic reduction)" : "");
    }
    for (Index j : w.changed) lp.set_col_bounds(j, w.lb[j], std::max(w.lb[j], w.ub[j]));
    ++(lex_fail ? lex_pruned_ : orb_pruned_);
    ++nodes_;
    ++w.nodes;
    count_outcome(2, node.depth);
    return 0;
  }
  if (dbg_in2) dbg_out(lex_.empty() ? "orbitope pass" : "orbitope pass (with the lexicographic reduction)");
  if (!p_.implications.empty() && !p_.apply_implications(w.lb, w.ub, &w.changed)) {
    for (Index j : w.changed) lp.set_col_bounds(j, w.lb[j], std::max(w.lb[j], w.ub[j]));
    ++nodes_;
    ++w.nodes;
    count_outcome(1, node.depth);
    return 0;
  }
  if (!p_.bilinear.empty() && !propagate_products(w)) {
    for (Index j : w.changed) lp.set_col_bounds(j, w.lb[j], std::max(w.lb[j], w.ub[j]));
    ++nodes_;
    ++w.nodes;
    count_outcome(1, node.depth);
    return 0;
  }
  w.phase(kPhLpSetup);
  for (Index j : w.changed) lp.set_col_bounds(j, w.lb[j], w.ub[j]);
  if (lp.carry_widened()) lp.tighten_carried_rows();  // MILP_CUT_ROWTOL=128: widened for an earlier node only
  apply_global_cuts(w);
  const bool pool_on = use_pool_ && node.id != 0 && w.m_base >= 0;
  if (pool_on) {
    pool_pull(w);
    pool_prepare(w, node);
  } else if (node.basis && node.parent != w.last_node) {
    node.basis->unpack(w.unpacked, ref_basis_.get());
    // Cut rows added after the basis was stored enter with basic logicals.
    const size_t need = static_cast<size_t>(lp.num_cols() + lp.num_rows());
    if (w.unpacked.status.size() < need) w.unpacked.status.resize(need, VarStatus::Basic);
    lp.set_basis(w.unpacked);
    if (node.basis->has_weights() && node.basis->weights(w.wts)) {
      lp.set_basic_weights(node.basis->size(), w.wts.data(), static_cast<Index>(w.wts.size()));
    }
  }

  LpOptions opt;
  opt.tol = params_.tol;
  opt.objective_cutoff = cutoff(w);
  opt.time_limit = params_.time_limit - timer_.elapsed();
  const long long it0 = lp.iterations();
  static const char* dump_numeric = std::getenv("MILP_DUMP_NUMERIC");
  Basis start_basis;
  if (dump_numeric) start_basis = lp.get_basis();
  // Debug: dump a node LP that failed numerically, with the basis it started from.
  auto dump_failed = [&](const char* where, LpStatus status) {
    if (!dump_numeric || status != LpStatus::NumericalError || !debug_root_) return;
    static std::atomic<bool> dumped{false};
    if (dumped.exchange(true)) return;
    const Index n = p_.num_cols(), m = lp.num_rows();
    const SparseMatrix R = lp.unscaled_rows();
    std::FILE* f = std::fopen(dump_numeric, "w");
    std::fprintf(f, "%d %d\n", n, m);
    for (Index k = 0; k < n; ++k) std::fprintf(f, "%.17g %.17g %.17g\n", p_.cost[k], lp.col_lower(k), lp.col_upper(k));
    for (Index i = 0; i < m; ++i) std::fprintf(f, "%.17g %.17g\n", -lp.var_upper(n + i), -lp.var_lower(n + i));
    std::fprintf(f, "%d\n", R.nnz());
    for (Index i = 0; i < m; ++i)
      for (Index k = R.begin(i); k < R.end(i); ++k) std::fprintf(f, "%d %d %.17g\n", i, R.index[k], R.value[k]);
    start_basis.status.resize(static_cast<size_t>(n + m), VarStatus::Basic);
    for (VarStatus v : start_basis.status) std::fprintf(f, "%d ", static_cast<int>(v));
    std::fprintf(f, "\n%.17g %lld\n", opt.objective_cutoff, opt.iteration_limit);
    std::fclose(f);
    log_.log(0, "  dumped numerically failing node LP (%s) to %s\n", where, dump_numeric);
  };
  const long long ns0 = w.phase(kPhLp);
  LpStatus st = node_solve(w, lp, opt);
  const long long lp_ns = w.phase(kPhCuts) - ns0;
  if (debug_fail(node.id)) st = LpStatus::NumericalError;
  bool recovery_tried = false;
  dump_failed("node solve", st);
  lp_iters_ += lp.iterations() - it0;
  w.lp_work += (lp.iterations() - it0 + 1) * (lp.num_rows() + lp.num_cols());
  // A node that does not continue this worker's plunge (its parent was not the previous node).
  const bool plunge_start = node.parent != w.last_node;
  w.last_node = node.id;
  ++nodes_;
  ++w.nodes;

  static const bool check_lp = std::getenv("MILP_CHECK_LP") != nullptr;
  if (check_lp && (st == LpStatus::Infeasible || st == LpStatus::CutoffReached || st == LpStatus::Optimal)) {
    // Debug: re-solve this node LP from scratch and compare.
    std::vector<double> lb(p_.num_cols()), ub(p_.num_cols());
    for (Index j = 0; j < p_.num_cols(); ++j) lb[j] = lp.col_lower(j), ub[j] = lp.col_upper(j);
    DualSimplex fresh;
    fresh.load(p_.A, p_.cost, lb, ub, p_.row_lb, p_.row_ub);
    fresh.set_safe_strict(!p_.bilinear.empty());
    fresh.set_integer_columns(p_.is_int);
    LpOptions o2;
    o2.perturb = false;
    const LpStatus st2 = fresh.solve(o2);
    bool bad;
    if (st == LpStatus::Infeasible) bad = st2 != LpStatus::Infeasible;
    else if (st == LpStatus::CutoffReached) bad = st2 == LpStatus::Optimal && fresh.objective() < opt.objective_cutoff - 1e-6;
    else bad = st2 != LpStatus::Optimal || std::abs(fresh.objective() - lp.objective()) > 1e-6 * (1 + std::abs(lp.objective()));
    if (bad && st == LpStatus::Optimal) {
      log_.log(0, "LP MISMATCH optimal: warm obj %.10g fresh %s %.10g\n", lp.objective(), to_string(st2), fresh.objective());
    }
    if (bad) {
      log_.log(0, "LP MISMATCH node %lld depth %d: warm %s, fresh %s obj %.10g cutoff %.10g\n", node.id, node.depth,
               to_string(st), to_string(st2), fresh.objective(), opt.objective_cutoff);
    }
  }
  if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) {
    carry_decision(lp, st, kCarryNodeBound, 0.0, opt.objective_cutoff, node.id, node.depth);
    if (st == LpStatus::Infeasible && node.id == 0) note_root_infeasible(lp);
    // MILP_CUTOFF_INC: the every-iteration test stops most solves that would have ended optimal at or above the
    // cutoff (late cutoffs, which update the pseudocost below); the stop updates it in their place, from the
    // objective at the stop (a dual objective: below the optimum). Without it the gains of those children are lost
    // (neos-2978193-inde: twice the nodes).
    if (st == LpStatus::CutoffReached && lp.cutoff_inc()) pc_update_child(w, node, lp.objective());
    if (node.id != 0) {
      if (st == LpStatus::CutoffReached || !is_finite(cutoff(w))) pool_evidence(w, node.depth);
      learn_conflict(w, st);
    }
    if (st == LpStatus::Infeasible && lp.farkas_within_tol()) DualSimplex::count_farkas_tol_node();
    count_outcome(st == LpStatus::Infeasible ? 3 : 4, node.depth);
    return 0;
  }
  if (st == LpStatus::TimeLimit && w.cap_node && lp.capped()) return node_capped(w, node, children);
  if (st == LpStatus::TimeLimit) {
    std::lock_guard<std::mutex> lk(stop_mu_);
    stop_reason_ = lp_limit_status();
    stop_ = true;
    lost_bound_ = std::min(lost_bound_, node.bound);  // the unsolved node still limits the bound
    return 0;
  }
  if (st == LpStatus::Unbounded) {
    const int nc = unbounded_lp(w, node, children);
    if (nc >= 0) return nc;
  }
  if (st != LpStatus::Optimal && st != LpStatus::Infeasible && st != LpStatus::CutoffReached) {
    // MILP_LP_OPEN_RAY (T-0588): a node LP below the root that its open-column check proved unbounded (statistics), or at
    // =2 its check of the rows (T-0844).
    if (st == LpStatus::Unbounded && lp.open_ray_hit()) DualSimplex::count_open_ray_node(lp.open_row_hit());
    // Unexpected result (a bounded LP cannot become unbounded below the root): recovery ladder.
    const bool refused = st == LpStatus::NumericalError && lp.ray_refused();
    st = recover_lp(w, opt, node.id);
    recovery_tried = true;
    if (opts_.stop_refused_ray && node.id == 0 && st == LpStatus::NumericalError && (refused || lp.ray_refused()) &&
        DualSimplex::ray_verify_enabled()) {
      std::lock_guard<std::mutex> lk(stop_mu_);
      lost_bound_ = std::min(lost_bound_, node.bound);
      refused_root_ray_ = numerical_ = true;
      log_.log(1, "  node 0: no ray of the unbounded root LP holds on the model's data; the search ends\n");
      return 0;
    }
    if (node.id == 0 && st == LpStatus::NumericalError && (refused || lp.ray_refused()) && root_cone_ray(w)) [[unlikely]]
      st = LpStatus::Unbounded;
    // MILP_LP_RAY_VERIFY: the first solve's claim was refused, and a step of the ladder proved one (T-0736).
    if (st == LpStatus::Unbounded && DualSimplex::ray_verify_enabled()) {
      const int nc = unbounded_lp(w, node, children);
      if (nc >= 0) return nc;
    }
    if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) {
      carry_decision(lp, st, kCarryNodeBound, 0.0, opt.objective_cutoff, node.id, node.depth);
      if (st == LpStatus::Infeasible && node.id == 0) note_root_infeasible(lp);
      if (node.id != 0) learn_conflict(w, st);
      if (st == LpStatus::Infeasible && lp.farkas_within_tol()) DualSimplex::count_farkas_tol_node();
      count_outcome(st == LpStatus::Infeasible ? 3 : 4, node.depth);
      return 0;
    }
  }
  static const int kNodeCutDepth = static_cast<int>(knob("MILP_NODECUT_DEPTH", 6));
  if (pool_on && st == LpStatus::Optimal) {
    w.node_iters += lp.iterations() - it0;
    node_it_total_ += lp.iterations() - it0;
    nodelp_ns_ += lp_ns;
    lprows_sum_ += static_cast<long long>(lp.num_rows());
    if (plunge_start) popped_it_ += lp.iterations() - it0, ++popped_n_; else ++plunged_n_;
    // (The entries are counted as rows come and go: a pass over the rows' cuts here, one cache miss each,
    // was 4% of swath3's tree time, for a line of the statistics.)
    prow_sum_ += static_cast<long long>(w.prow.size()), prow_nnz_ += w.prow_entries;
    // Cut pool rounds: re-add violated pool cuts (and, near the root, separate new ones into the
    // pool) while the LP bound moves. Budget: resolves may cost about as much as the node LPs.
    static const int kPoolRounds = static_cast<int>(knob("MILP_POOL_ROUNDS", 3));
    static const double kPoolWork = knob("MILP_POOL_WORK", 1.0);
    bool rounds = node.depth <= kNodeCutDepth || w.nodes % pool_interval(w) == 0;
    // MILP_NC_ZERO_BACKOFF=1 (node_cut_backoff.hpp): after a streak of blocks that closed none of the gap the
    // worker skips its next blocks (a skipped node is one without rounds, as with pool_interval).
    static const bool kZeroBackoff = knob("MILP_NC_ZERO_BACKOFF", 0) > 0;
    if (kZeroBackoff && rounds && w.nc_backoff.skip_block()) {
      rounds = false;
      ++ncz_skipped_;
    }
    const double block_before = kZeroBackoff ? lp.objective() : 0.0, block_cutoff = kZeroBackoff ? cutoff(w) : kInf;
    bool block_ran = false;  // a round got past the budgets (the block did some work)
    for (int round = 0; rounds && round < kPoolRounds; ++round) {
      if (w.pool_iters > kPoolWork * static_cast<double>(w.node_iters) + 2000) break;
      // Scanning the pool costs O(pool nonzeros): keep it below the node LP work.
      if (static_cast<double>(w.pool_scan) > kPoolWork * static_cast<double>(w.lp_work) + 1e6) break;
      block_ran = true;
      const double before = lp.objective();
      // The scan's time statistic is sampled (every 8th scan of a worker, counted 8 times): a scan of a small
      // pool is shorter than the two clock readings around it.
      const bool timed = (w.scan_tick++ & 7) == 0;
      long long ns1 = timed ? now_ns() : 0;
      int added = pool_separate(w);
      if (timed) scan_ns_ += 8 * (now_ns() - ns1);
      // Fresh separation (into the pool) down to depth kNodeCutDepth at every sep_interval-th node
      // of a worker; deeper only at every kDeepEvery-th of those (0: never). Deep separation at
      // every node helped kasai a lot but cost 15-90% on cflp/lotsize/gap (LP work of the cuts).
      static const int kDeepEvery = static_cast<int>(knob("MILP_POOL_DEEP_EVERY", 16));
      const long long every = static_cast<long long>(sep_interval(w)) *
                              (node.depth <= kNodeCutDepth ? 1 : std::max(kDeepEvery, 1));
      const bool fresh = round == 0 && (node.depth <= kNodeCutDepth || kDeepEvery > 0) &&
                         node_cuts_enabled_.load() && w.nodes % every == 0;
      const bool tmir = fresh && tmir_turn(w);
      if (fresh) {
        ns1 = now_ns();
        added += separate_node(w, tmir);
        sep_ns_ += now_ns() - ns1;
        ++sep_calls_;
      }
      if (added == 0) break;
      ncp_rounds_ += 1;
      const long long it2 = lp.iterations();
      if (dump_numeric) start_basis = lp.get_basis();
      // The node's opt.time_limit was the time left at its start: each re-solve gets what is left now.
      opt.time_limit = params_.time_limit - timer_.elapsed();
      if (opt.time_limit <= 0.0) {
        st = LpStatus::TimeLimit;
        break;
      }
      ns1 = now_ns();
      st = node_solve(w, lp, opt);
      cutlp_ns_ += now_ns() - ns1;
      dump_failed("after pool cuts", st);
      lp_iters_ += lp.iterations() - it2;
      w.pool_iters += lp.iterations() - it2;
      pool_it_total_ += lp.iterations() - it2;
      const bool pruned = st == LpStatus::Infeasible || st == LpStatus::CutoffReached;
      const double gap = cutoff(w) - before;
      const bool gained = st == LpStatus::Optimal && is_finite(gap) && lp.objective() - before >= 0.05 * gap;
      if (fresh) sep_result(w, pruned || gained);  // adaptive frequency instead of switching off
      // (Deterministic mode applies fresh cuts only at the round barrier: no signal, tableau cuts stay on.)
      if (tmir && !w.det && is_finite(gap)) {
        tmir_result(pruned || (st == LpStatus::Optimal && lp.objective() - before >= 0.2 * gap));
      }
      if (pruned) {
        carry_decision(lp, st, kCarryNodeBound, 0.0, opt.objective_cutoff, node.id, node.depth);
        if (kZeroBackoff) nc_backoff_record(w, CutBlockGain::Paid);
        if (st == LpStatus::CutoffReached || !is_finite(cutoff(w))) pool_evidence(w, node.depth);
        learn_conflict(w, st);
        if (st == LpStatus::Infeasible && lp.farkas_within_tol()) DualSimplex::count_farkas_tol_node();
        count_outcome(5, node.depth);
        return 0;
      }
      if (st != LpStatus::Optimal) break;
      if (lp.objective() - before <= 1e-6 * std::max(1.0, std::abs(before))) {
        ++ncp_flat_rounds_;
        break;
      }
    }
    if (kZeroBackoff && block_ran && st == LpStatus::Optimal) {
      nc_backoff_record(w, classify_cut_block(block_before, lp.objective(), block_cutoff, false));
    }
    if (st == LpStatus::Optimal) pool_age(w);
    // Zero objective (fhnw-binpack4-4): pool rows cannot raise a node's bound, they only help by making
    // its LP infeasible. The evidence above samples pruned nodes only, and nearly all of them close by
    // propagation there, so the pool stayed at every node (40k rounds re-added 1M cuts in 30 s, 166
    // prunes; 90% of the search time). A node that went through pool rounds and stays open is evidence
    // of rows not needed (fhnw-binpack4-4 proof 5.9 s / 63k nodes, without this 49.7 s / 154k nodes).
    // MILP_ZERO_OBJ_POOL_EV=0: off.
    static const bool zero_ev = knob("MILP_ZERO_OBJ_POOL_EV", 1) > 0;
    if (zero_ev && zero_obj_ && rounds && st == LpStatus::Optimal && node.depth > kNodeCutDepth && !w.prow.empty()) {
      const long long share =
          static_cast<long long>(1000.0 * static_cast<double>(w.prow.size()) / static_cast<double>(lp.num_rows()));
      pool_evidence_result(w, false, share);
    }
    const int bad = w.det ? w.ev_bad : ev_bad_.load();
    if (st == LpStatus::Optimal && !rounds && !w.prow.empty() && bad >= 2) {
      opt.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());
      st = pool_strip(w, opt);
      if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) {
        carry_decision(lp, st, kCarryNodeBound, 0.0, opt.objective_cutoff, node.id, node.depth);
        learn_conflict(w, st);
        if (st == LpStatus::Infeasible && lp.farkas_within_tol()) DualSimplex::count_farkas_tol_node();
        count_outcome(5, node.depth);
        return 0;
      }
    }
  } else if (st == LpStatus::Optimal && node.id != 0 && node.depth <= kNodeCutDepth && node_cuts_enabled_.load()) {
    const double before = lp.objective();
    if (separate_node(w) > 0) {
      const long long it2 = lp.iterations();
      if (dump_numeric) start_basis = lp.get_basis();
      opt.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());
      st = node_solve(w, lp, opt);
      dump_failed("after node cuts", st);
      lp_iters_ += lp.iterations() - it2;
      // Adaptive: keep separating only while it pays off (prunes the node or
      // closes >= 5% of its gap to the cutoff in at least 20% of the attempts).
      const double gap = cutoff(w) - before;
      const bool pruned = st == LpStatus::Infeasible || st == LpStatus::CutoffReached;
      const bool gained = st == LpStatus::Optimal && is_finite(gap) && lp.objective() - before >= 0.05 * gap;
      const long long tries = ++sep_tries_, wins = (pruned || gained) ? ++sep_wins_ : sep_wins_.load();
      if (tries >= 50 && wins * 5 < tries) {
        if (node_cuts_enabled_.exchange(false)) log_.log(2, "  node cuts disabled (%lld/%lld successful)\n", wins, tries);
      }
      if (pruned) {
        carry_decision(lp, st, kCarryNodeBound, 0.0, opt.objective_cutoff, node.id, node.depth);
        learn_conflict(w, st);
        if (st == LpStatus::Infeasible && lp.farkas_within_tol()) DualSimplex::count_farkas_tol_node();
        count_outcome(5, node.depth);
        return 0;
      }
    }
  }
  // Convex quadratic rows (MipProblem::quad_rows, kept out of the LP): while the LP point violates them, gradient cuts
  // (outer approximation) through the cut pool (sub-MIPs: the global cuts) and a re-solve. Deterministic mode applies
  // pool cuts only at its round barriers: there the cuts are rows of the node's own LP meanwhile (det_local below).
  if (p_.nonlinear() && st == LpStatus::Optimal) {
    // An integral LP point cannot be branched on: there the outer approximation goes on (MILP_OA_INT_ROUNDS) until the
    // point satisfies the rows (its node then closes or branches as usual). A fractional point is branched on after
    // MILP_OA_NODE_ROUNDS rounds, or once its relative violations are below MILP_OA_NODE_TOL (1e-4: CBLIB A/B, 30 s,
    // against 1e-7: solved 96 -> 102 of 157, sgm 0.851 [0.80, 0.90]; sssd-strong-20-8 37.9 -> 4.3 s: at 1e-7 about 13
    // rounds per node; on the server 1e-4 / 1e-3 102 -> 110 / 101 -> 112 at 120 s; QPLIB QCQP + portqc / qcrand
    // neutral, with the best bounds on the hard qcrand instances. Rounds 3 vs 20: neutral).
    static const int kOaRounds = static_cast<int>(knob("MILP_OA_NODE_ROUNDS", 20));
    static const int kOaIntRounds = static_cast<int>(knob("MILP_OA_INT_ROUNDS", 200));
    static const double kOaNodeTol = knob("MILP_OA_NODE_TOL", 1e-4);
    static const int kOaIntNlp = static_cast<int>(knob("MILP_OA_INT_NLP", 1));
    static const int kOaNlpSolves = static_cast<int>(knob("MILP_OA_INT_NLP_MAX", 5));
    // Deterministic mode (MILP_OA_DET_LOCAL, default 1; 0: one round of cuts for the barrier, as before v0.9): the
    // pool takes new cuts only at the round barriers, so the node's tangents are rows of this worker's LP while
    // the node is processed (after the pool rows; process() removes them) and go to the pool at the barrier.
    // Without them an integral point that violated the rows was branched on as an unsolved node, and a
    // fractional one with one round of tangents less than a node of the default mode.
    static const bool kOaDetLocal = knob("MILP_OA_DET_LOCAL", 1) > 0;
    const bool det_local = w.det && kOaDetLocal && use_pool_ && w.m_base >= 0;
    int nlp_solves = 0;
    Settling settling;
    for (int round = 0;; ++round) {
      bool integral = true;
      const double* lx = lp.x();  // copies the whole point: once, not per column
      for (Index j = 0; j < p_.num_cols() && integral; ++j) {
        integral = !p_.is_int[j] || std::abs(lx[j] - std::round(lx[j])) <= params_.tol.integrality;
      }
      if (round >= (integral ? kOaIntRounds : kOaRounds)) break;
      // An integral point that violates an implication is branched on its binary (below), not cut.
      if (integral && !p_.implications.empty() && violated_implication(w, lp.x()) >= 0) break;
      std::vector<Cut> cuts;
      // Products: once the point is integral and satisfies the quadratic rows, the McCormick rows of this node's
      // bounds that it violates become rows of the node's LP (valid in its subtree only). A point they do not
      // cut off is branched on below (spatial_branch).
      bool spatial = false;
      const size_t nq = static_cast<size_t>(
          quad_oa_cuts(p_, lp.x(), integral || (w.det && !det_local) ? 1e-7 : kOaNodeTol, cuts,
                       integral ? settle_tol(lp.col_values(), 1e-7, settling) : -1.0));
      if (integral && !p_.bilinear.empty()) {
        if (round == 0) {
          // The point with every product recomputed from its factors: feasible where the products only enter
          // rows with slack (or the objective).
          std::vector<double> y(lp.x(), lp.x() + p_.num_cols());
          for (const Bilinear& b : p_.bilinear) {
            y[b.w] = (b.x_int ? std::round(y[b.x]) : y[b.x]) * (b.y_int ? std::round(y[b.y]) : y[b.y]);
          }
          if (try_incumbent(w, y, "products")) opt.objective_cutoff = std::min(opt.objective_cutoff, cutoff(w));
        }
        // With the tangents of the same round: a quadratic row that stays violated must not keep the node's
        // McCormick rows out (factors fixed by branching, the product forced elsewhere by a linear row: the node
        // is infeasible, and only these rows say so).
        const int ns = spatial_rows(w, lp.x(), cuts);
        if (ns > 0) {
          spatial = true;
          ++spatial_rounds_;
          spatial_rows_ += ns;
        }
      }
      if (cuts.empty()) break;
      // MILP_OA_INT_NLP = k (default 1; 0: off): an integral point that still violates the rows after k rounds
      // has its continuous part solved by the conic method with the integers fixed (at most kOaNlpSolves times
      // per node: the LP may move to another integral point). A feasible point is an incumbent candidate, and
      // the tangents at it join this round's cuts: over them the LP's value at this integer assignment is the
      // subproblem's optimum, so the node is cut off or the LP leaves the assignment (the LP / NLP-based
      // branch-and-bound of Quesada and Grossmann, 1992). Tangents at the LP's own points alone converge
      // slowly there: CBLIB achtziger_stolpe06-6.2flowc spent 150 rounds of ~1500 LP iterations on one node.
      if (nq > 0 && p_.bilinear.empty() && integral && kOaIntNlp > 0 && round >= kOaIntNlp && nlp_solves < kOaNlpSolves) {
        ++nlp_solves;
        std::vector<double> y;
        std::vector<Cut> cert;
        const int verdict = solve_fixed_conic(lp.x(), w.lb, w.ub, y, cert);
        if (verdict < 0) {
          ++oa_nlp_infeasible_;
          for (Cut& c : cert) cuts.push_back(std::move(c));
        } else if (verdict > 0) {
          ++oa_nlp_feasible_;
          std::vector<double> grad(static_cast<size_t>(p_.num_cols()), 0.0);
          std::vector<std::pair<Index, double>> g;
          for (const QuadRow& q : p_.quad_rows) {
            double rhs = 0.0;
            // Rows active at the point (the others' tangents do not bound the subproblem's value).
            if (q.violation(y.data()) < -1e-4 || !q.linearize(y.data(), grad, g, rhs)) continue;
            Cut c;
            c.origin = "quad";
            for (const auto& [j, v] : g) c.idx.push_back(j), c.val.push_back(v);
            c.rhs = rhs;
            cuts.push_back(std::move(c));
          }
          try_incumbent(w, y, "conic subproblem");
          opt.objective_cutoff = std::min(opt.objective_cutoff, cutoff(w));
        }
        ++oa_nlp_solves_;
      }
      if (nq > 0) {
        ++oa_rounds_;
        oa_cuts_ += static_cast<long long>(nq);
      }
      // (Models with products: always. A tangent the pool takes for a copy of one it has would not reach this LP,
      // the row would stay violated, and the node would be split without its LP point.)
      if (w.det || spatial || w.local_rows > 0 || !p_.bilinear.empty()) {
        // Rows of this node's LP. Tangents (the first nq cuts) are valid everywhere: they also go to the pool
        // (deterministic mode: at the barrier), and the node keeps its own copy, since its LP takes no pool rows
        // behind local ones.
        if (nq > 0) {
          if (w.det) {
            for (size_t k = 0; k < nq; ++k) w.new_cuts.push_back(cuts[k]);
            if (!det_local && !spatial && w.local_rows == 0 && p_.bilinear.empty()) break;
          } else if (use_pool_ && w.m_base >= 0) {
            std::vector<Cut> copy(cuts.begin(), cuts.begin() + static_cast<std::ptrdiff_t>(nq));
            pool_publish(copy, nullptr);
          }
        }
        w.local_rows += static_cast<int>(cuts.size());
        std::vector<Index> start{0}, index;
        std::vector<double> value, rlb, rub;
        for (const Cut& c : cuts) {
          index.insert(index.end(), c.idx.begin(), c.idx.end());
          value.insert(value.end(), c.val.begin(), c.val.end());
          start.push_back(static_cast<Index>(index.size()));
          rlb.push_back(-kInf);
          rub.push_back(c.rhs);
        }
        const Index first_local = lp.num_rows();
        lp.add_rows(static_cast<Index>(rlb.size()), start, index, value, rlb, rub);
        if (carry_lazy_) {  // MILP_CUT_ROWTOL=128: the node's own cut rows carry their d_c too
          for (size_t k = 0; k < cuts.size(); ++k)
            if (cuts[k].tol > 0.0) lp.set_row_carry(first_local + static_cast<Index>(k), cuts[k].tol);
        }
      } else if (use_pool_ && w.m_base >= 0) {
        std::vector<int> ids;
        pool_publish(cuts, &ids);
        pool_pull(w);
        ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int id) { return id < 0 || w.pool_pos[id] >= 0; }),
                  ids.end());
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        if (ids.empty()) break;  // nothing new for this LP (a numerically repeated cut)
        pool_add_rows(w, ids);
      } else {
        {
          std::lock_guard<std::mutex> lk(gcut_mu_);
          for (Cut& c : cuts) gcuts_.push_back(std::move(c));
        }
        apply_global_cuts(w);
      }
      // The node's opt.time_limit was the time left at its start: each re-solve gets what is left now.
      opt.time_limit = params_.time_limit - timer_.elapsed();
      if (opt.time_limit <= 0.0) {
        st = LpStatus::TimeLimit;
        break;
      }
      const long long it2 = lp.iterations();
      st = node_solve(w, lp, opt);
      lp_iters_ += lp.iterations() - it2;
      static const bool oa_debug = std::getenv("MILP_OA_DEBUG") != nullptr;
      if (oa_debug) {
        log_.log(0, "  node %lld OA round %d (%s point): %zu cuts, %lld LP iterations, %s, %.2fs\n", node.id, round,
                 integral ? "integral" : "fractional", cuts.size(), lp.iterations() - it2, to_string(st), timer_.elapsed());
      }
      if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) {
        carry_decision(lp, st, kCarryNodeBound, 0.0, opt.objective_cutoff, node.id, node.depth);
        if (st == LpStatus::Infeasible && lp.farkas_within_tol()) DualSimplex::count_farkas_tol_node();
        count_outcome(5, node.depth);
        return 0;
      }
      if (st != LpStatus::Optimal) break;
    }
  }
  if (st != LpStatus::Optimal && st != LpStatus::TimeLimit && !recovery_tried) {
    // A cut re-solve failed (the first solve's failures went through the ladder above already).
    st = recover_lp(w, opt, node.id);
    if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) {
      carry_decision(lp, st, kCarryNodeBound, 0.0, opt.objective_cutoff, node.id, node.depth);
      if (st == LpStatus::Infeasible && node.id == 0) note_root_infeasible(lp);
      if (node.id != 0) learn_conflict(w, st);
      if (st == LpStatus::Infeasible && lp.farkas_within_tol()) DualSimplex::count_farkas_tol_node();
      count_outcome(5, node.depth);
      return 0;
    }
  }
  if (st != LpStatus::Optimal) {
    // MILP_ROOT_UNSOLVED (T-0149; default 1 since T-0305, 0: as before): a root LP that still fails after recovery
    // (not out of time) is branched without, as any other node's: a fresh cold LP over the model rows, else a split
    // of the widest integer domain. 0: the root is dropped and the result NUMERIC whatever the incumbent. Search fuzz
    // conflict 1110001 #8904 (presolved): presolve bounds the free continuous f from row def, where |a_f| = 2 beside
    // 2e9 (widened outward for its rounding); the row scale (2^-31, set by the 2e9) leaves f's entry at 9.3e-10,
    // under the ratio tests' 1e-9 pivot floor, so the dual simplex leaves f at its widened bound, sees def 0.015 off
    // its side with no admissible pivot and offers the ray e_def; the Farkas check rightly refuses it (f's range
    // moves the row), the proof repair cannot pivot f in either, and the root, feasible, was dropped. #7423: f's
    // entry is under the LU's pivot tolerance. Branched without its LP, the nine reproducers end OPTIMAL at their
    // planted optimum.
    // Read here (a failed root LP is rare), so that tests can set it.
    const bool charged = lp.ray_charged();  // MILP_FARKAS_STRICT (T-0428): for its counts only
    if (st == LpStatus::TimeLimit && w.cap_node && lp.capped()) return node_capped(w, node, children);
    if ((node.id == 0 && knob("MILP_ROOT_UNSOLVED", 1) <= 0) || st == LpStatus::TimeLimit) {
      // The root (no node to fall back on) or out of time: the subtree's bound still limits what we can prove.
      std::lock_guard<std::mutex> lk(stop_mu_);
      lost_bound_ = std::min(lost_bound_, node.bound);
      if (st == LpStatus::TimeLimit) {
        stop_reason_ = lp_limit_status();
        stop_ = true;
      } else {
        numerical_ = true;
        log_.log(1, "  node %lld: LP %s (%s), dropped\n", node.id, to_string(st), lp.fail_reason());
      }
      return 0;
    }
    log_.log(2, "  node %lld: LP %s (%s) after recovery, branching without it\n", node.id, to_string(st), lp.fail_reason());
    if (charged) DualSimplex::count_strict_node(node.id == 0);
    return unsolved_branch(w, node, children);
  }

  // MILP_CUT_ROWTOL=128: true once the node's LP was solved again with its carried rows widened (carry_resolve; at
  // most once per node: the widened LP charges no carry).
  bool carry_redo = false;
carry_resolved:
  double obj = lp.objective();
  // The node's bound: obj, or the LP's safe dual bound where that is lower (a dual infeasibility the scaled
  // tolerances let pass would make obj an invalid bound). Pruning, the children's bounds and the root bound use
  // it; pseudocosts, estimates and branching scores stay on obj.
  bool unsafe = false;
  w.phase(kPhAfterLp);
  double bnd = lp_bound(lp, &unsafe, node.id);
  w.lp_unsafe = unsafe;
  w.lp_no_bound = lp.no_bound();
  const bool short_by_margin = unsafe && lp.safe_closing() && !obj_integral_;  // MILP_SAFE_CONTOBJ (counted)
  // No reduced-cost fixing from an unconfirmed obj. MILP_SAFE_OBJINT, below by the bound's rounding term only: from
  // bnd, as on a large objective that term alone is more than the closing margin at most nodes.
  // Both, and the cutoff conflict below, by the bound in plain arithmetic, as they are computed in it: where only the
  // error-free bound (MILP_LP_SAFE_EXACT) confirms the LP, the node is closed on it and nothing else rests on it.
  const DualSimplex::SafeVerdict rc = lp.safe_plain();
  const bool rc_unsafe = rc.below && !rc.rounding_only;
  const double rc_bnd = rc.below ? rc.value : bnd;
  // MILP_CUT_ROWTOL=128: bnd is less the carry D (lp.safe_carry()). Where the bound without it would close the node,
  // the LP is solved again with its carried rows widened (the bound =1's LP would have had for them).
  const double carry_d = carry_lazy_ ? lp.safe_carry() : 0.0;
  if (carry_d > 0.0 && !carry_redo && bnd < cutoff(w) && lp.safe_uncarried() >= cutoff(w)) {
    carry_redo = true;
    const int r = carry_resolve(w, node, children, opt);
    if (r >= 0) return r;
    goto carry_resolved;
  }
  // This solve's range-repair verdict, for MILP_INT_CLOSE rule (2): polish_integral_lp below re-solves w.lp (the
  // fixed-integer LP) and restores its state, but not the flag, which every solve resets. (MILP_CUT_ROWTOL=128: after
  // a re-solve, the widened LP's, which the node goes on with.)
  const bool range_rejected = lp.range_rejected() || lp.no_bound();  // no_bound: MILP_LP_REFUSED_BOUND
  // MILP_CUT_ROWTOL=64 (counting only): the charge of this LP's duals, for the decisions on bnd below (taken now:
  // the integral point's polish and the dives change the LP before theirs).
  const CarryCharge node_carry = carry_on_ ? carry_charge(lp, LpStatus::Optimal) : CarryCharge{};
  static const long long debug_node = std::getenv("MILP_DEBUG_NODE") ? std::atoll(std::getenv("MILP_DEBUG_NODE")) : -1;
  if (debug_node >= 0 && node.id == debug_node) {
    log_.log(0, "DEBUG-NODE %lld: LP objective %.12g, safe bound %.12g (%s), reduced costs:", node.id, obj, bnd, unsafe ? "below" : "same");
    const std::vector<double> d = lp.reduced_costs();
    for (Index j = 0; j < lp.num_cols(); ++j) log_.log(0, " d%d=%.6g", j, d[j]);
    log_.log(0, "\n");
  }
  if (node.id == 0) {
    // MILP_INC_BELOW_BOUND: the bound noted before root_bound_ is stored (T-0399's review). accept_incumbent's root gap
    // stop reads root_bound_ under inc_mu_, which below_note_bound held to raise the proven bound: a helper's point
    // that meets the new root bound meets the raised proven bound too, and try_incumbent checks it against that.
    // Stored first, a point in between closed the root unchecked.
    if (below_bound_) below_note_bound(w.det ? std::min(bnd, w.incumbent) : bnd);
    root_bound_ = bnd;
    if (!carry_redo)
      log_.log(1, "Root LP: objective %.10g, %lld iterations, %.2fs\n", p_.display_sense * (obj + p_.offset),
               lp.iterations(), timer_.elapsed());
    // An incumbent that arrived before the root LP ended (a user start, FJ, local MIP) may already close the gap
    // at this bound: accept_incumbent tests the root bound only when a new incumbent arrives (MILP_ROOT_GAP_STOP).
    static const bool root_gap_stop_lp = knob("MILP_ROOT_GAP_STOP", 1) > 0;
    if (root_gap_stop_lp && !params_.deterministic && gap_closed(bnd)) trivial_solved(incumbent_.load(), true);
  }
  if (!carry_redo) pc_update_child(w, node, obj);  // the node's own LP (not the widened one)
  if (node_carry.opt && bnd < cutoff(w)) carry_bound_check(lp, node_carry, bnd, "node LP", node.id, node.depth);
  if (bnd >= cutoff(w)) {
    if (carry_on_) count_carry(node_carry, kCarryNodeBound, bnd - cutoff(w), cutoff(w), node.id, node.depth);
    if (node.id != 0) {
      pool_evidence(w, node.depth);
      if (rc_bnd >= cutoff(w)) learn_conflict(w, LpStatus::CutoffReached);
      else DualSimplex::count_exact_unlearned();
    }
    count_outcome(6, node.depth);
    return 0;
  }
  if (node.id == 0) {
    root_z_ = rc_bnd;
    root_d_.assign(p_.num_cols(), 0.0);
    root_at_.assign(p_.num_cols(), 0);
    glb_ = w.glb;
    gub_ = w.gub;
    for (Index j = 0; j < p_.num_cols() && !rc_unsafe; ++j) {  // rc_unsafe: no reduced-cost fixing from this root
      const VarStatus vs = lp.status(j);
      root_d_[j] = vs == VarStatus::Basic ? 0.0 : lp.reduced_cost(j);
      // Root reduced-cost fixing counts from the global bounds: only columns nonbasic at a global bound
      // (root-local fixings, e.g. orbitopal, leave others at a tighter bound).
      root_at_[j] = vs == VarStatus::AtLower && lp.col_lower(j) == p_.col_lb[j]   ? 1
                    : vs == VarStatus::AtUpper && lp.col_upper(j) == p_.col_ub[j] ? 2
                                                                                  : 0;
    }
    root_rc_ready_ = true;
    // An incumbent known before the root (restart start, external cutoff) fixes globally too
    // (counted for a further restart).
    if (is_finite(cutoff_.load())) root_rc_fixing(cutoff_.load());
  }
  // Node reduced-cost fixing: bounds beyond which the LP bound would exceed the cutoff.
  static const bool no_rcfix = std::getenv("MILP_NO_RCFIX") != nullptr;
  w.rcfix.clear();
  if (!no_rcfix && rc_unsafe && !unsafe && is_finite(cutoff(w))) DualSimplex::count_exact_unfixed();
  if (!no_rcfix && !rc_unsafe && is_finite(cutoff(w))) {
    // MILP_CUT_ROWTOL=128: from bnd = obj - D (a column moved by t costs at least d t from there).
    const double slack = carry_d > 0.0 || rc.below ? cutoff(w) - rc_bnd : cutoff(w) - obj;
    for (Index j = 0; j < p_.num_cols() && w.rcfix.size() < 256; ++j) {
      if (!p_.is_int[j]) continue;
      const VarStatus vs = lp.status(j);
      const double d = lp.reduced_cost(j), l = lp.col_lower(j), u = lp.col_upper(j);
      if (vs == VarStatus::AtLower && d > 1e-7) {
        const double nu = l + std::floor(slack / d + 1e-9);
        if (nu < u - 0.5) w.rcfix.push_back({j, l, nu});
      } else if (vs == VarStatus::AtUpper && d < -1e-7) {
        const double nl = u - std::floor(slack / -d + 1e-9);
        if (nl > l + 0.5) w.rcfix.push_back({j, nl, u});
      }
    }
    if (!dsol.empty() && p_.objective(dsol) - p_.offset < cutoff(w) - 1e-9) {
      for (const BoundChange& f : w.rcfix) {
        const double xs = dsol[f.col];
        if (xs < f.lb - 1e-6 || xs > f.ub + 1e-6) {
          double dist = 0.0;  // how far the optimum is outside the node LP's column bounds
          for (Index k = 0; k < p_.num_cols(); ++k)
            dist = std::max({dist, lp.col_lower(k) - dsol[k], dsol[k] - lp.col_upper(k)});
          if (dist <= 1e-6) log_.log(0, "DEBUG-SOL: node %lld rcfix col %d to [%g, %g] excludes x* %g (d %g, LP [%g, %g], node [%g, %g], obj %.10g cutoff %.10g, x* outside LP bounds by %g)\n",
                   node.id, f.col, f.lb, f.ub, xs, lp.reduced_cost(f.col), lp.col_lower(f.col), lp.col_upper(f.col),
                   w.lb[f.col], w.ub[f.col], obj + p_.offset, cutoff(w) + p_.offset, dist);
        }
      }
    }
    for (const BoundChange& f : w.rcfix) {
      // Nonbasic at the kept bound: the LP solution stays optimal.
      lp.set_col_bounds(f.col, f.lb, f.ub);
      w.lb[f.col] = f.lb;
      w.ub[f.col] = f.ub;
      w.changed.push_back(f.col);
    }
  }

  const double* x = lp.x();
  const double itol = params_.tol.integrality;
  w.fracs.clear();
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (!p_.is_int[j]) continue;
    const double f = x[j] - std::floor(x[j]);
    if (f > itol && f < 1.0 - itol) w.fracs.emplace_back(j, f);
  }
  if (w.fracs.empty() && !p_.implications.empty()) {
    // Integral, but a logical implication may still be violated: branch on its binary.
    const Index z = violated_implication(w, x);
    if (z >= 0) return implication_branch(w, node, children, z, std::max(bnd, node.bound));
  }
  if (w.fracs.empty() && !p_.bilinear.empty()) {
    // Integral, the node's McCormick rows hold, a product is still violated: split a factor's domain.
    int nc = spatial_branch(w, node, children, x, std::max(bnd, node.bound), false);
    if (nc > 0) return nc;
    // Every product holds within its tolerance. If a row that holds products still fails with the products
    // recomputed (their small errors add up, and the LP's own row tolerance comes on top; QPLIB_3814 on Linux: no
    // point was ever accepted), the point with exact products is tried as an incumbent, and the node is split on
    // any product that is off at all.
    std::vector<double> pt(x, x + p_.num_cols());
    if (p_.max_violation(pt) > kFeasTol) {
      if (spatial_complete(w, x)) opt.objective_cutoff = std::min(opt.objective_cutoff, cutoff(w));
      if (std::max(bnd, node.bound) >= cutoff(w)) {
        if (carry_on_) {
          count_carry(node_carry, kCarryNodeBound, std::max(bnd, node.bound) - cutoff(w), cutoff(w), node.id, node.depth);
        }
        count_outcome(6, node.depth);
        return 0;
      }
      nc = spatial_branch(w, node, children, x, std::max(bnd, node.bound), false, 1e-10);
      if (nc > 0) return nc;
    }
  }
  if (w.fracs.empty()) {
    w.sol.assign(x, x + p_.num_cols());
    static const bool polish_lp = knob("MILP_POLISH_LP", 1) > 0;
    if (polish_lp) polish_integral_lp(w, opt);
    if (opts_.answer_exact && all_integers_fixed(w) && !holds_exactly(p_, w.sol)) {
      exact_leaf(w, node, w.sol, std::max(bnd, node.bound));
      count_outcome(7, node.depth);
      return 0;
    }
    bool feasible = true, moved = false, refused = false, capped = false, exact_refused = false;
    if (!integral_point_closes(w, w.sol, obj, &feasible, &moved, &refused, &capped, &exact_refused)) {
      // MILP_ACCEPT_EXACT (T-0663): given up once the worker's splits are spent (see exact_refused_gives_up).
      if (exact_refused && exact_refused_gives_up(w, node)) return exact_refused_close(node, std::max(bnd, node.bound));
      double iv = 0.0;
      const double viol = p_.max_violation(w.sol, &iv);
      // The LP point is integral within tolerance but violates the model, or is feasible only at a clearly
      // worse objective: we cannot branch on its fractionalities, so branch as for an unsolvable node LP
      // (fresh LP, else a domain split).
      if (std::getenv("MILP_SPATIAL_DEBUG")) {
        for (const Bilinear& b : p_.bilinear) {
          log_.log(0, "    product w%d = x%d * x%d: %.9g vs %.9g * %.9g, viol %.3g; boxes [%g, %g] [%g, %g] [%g, %g]\n", b.w, b.x, b.y,
                   w.sol[b.w], w.sol[b.x], w.sol[b.y], b.violation(w.sol.data()), w.lb[b.w], w.ub[b.w], w.lb[b.x], w.ub[b.x], w.lb[b.y], w.ub[b.y]);
        }
        for (const QuadRow& q : p_.quad_rows) log_.log(0, "    quad row viol %.3g\n", q.violation(w.sol.data()));
        double lin = 0.0;
        p_.max_violation(w.sol, nullptr, &lin);
        log_.log(0, "    linear viol %.3g, x:", lin);
        for (double v : w.sol) log_.log(0, " %.9g", v);
        log_.log(0, "\n");
      }
      log_.log(2, "  node %lld: integral LP point %s (viol %.3g, int %.3g), branching without it\n", node.id,
               capped     ? "below the proven bound, its re-solve stopped at the work left"
               : moved    ? "attained only with integers off by their tolerance"
               : refused  ? "feasible only with integers off by their tolerance, no repair"
               : feasible ? "worse than the LP bound once exactly feasible"
                          : "violates model",
               viol, iv);
      if (refused) {
        // MILP_INT_SLACK: branched on the column whose rounding moves the most (both children exclude its value);
        // without one (the offsets lie outside the node's bounds), as an unsolvable node LP.
        Index j = broken_row_column(w, w.sol);
        if (j < 0) j = rounding_column(w, w.sol);
        if (j >= 0) {
          ++slack_branches_;
          return split_children(w, node, children, j, w.sol[static_cast<size_t>(j)], std::max(bnd, node.bound));
        }
        if (const Index m = fold_split(w, w.sol); m >= 0) {
          ++slack_branches_;
          return split_children(w, node, children, m, split_at(w, m, w.sol), std::max(bnd, node.bound));
        }
      }
      if (p_.exact_products && feasible && !moved && !capped) {
        // MILP_SPATIAL_GAP: the point holds, with its products recomputed it is worth more than the LP's bound: that is
        // the products' error in the objective. Split a factor of the product whose error weighs most.
        const int nc = spatial_branch(w, node, children, w.sol.data(), std::max(bnd, node.bound), false, 0.0, true);
        if (nc > 0) return nc;
      }
      return unsolved_branch(w, node, children);
    }
    if (unsafe && bnd < cutoff(w)) {
      // MILP_INT_CLOSE: closed as pruned when the safe bound falls short only by its rounding term.
      if (integral_lp_closes(w, lp, range_rejected, w.sol, node.id)) {
        count_outcome(7, node.depth);  // as the integral point's closure below
        return 0;
      }
      // Integral, but the LP's optimality is not confirmed (its safe bound is lower): better points may remain
      // in the subtree. Branch as for an unsolvable node LP (fresh LP, else a domain split).
      log_.log(3, "  node %lld: integral LP point, safe bound below the cutoff, branching without it\n", node.id);
      if (short_by_margin) ++g_contobj_points;
      return unsolved_branch(w, node, children);
    }
    if (carry_d > 0.0 && !carry_redo && bnd < cutoff(w)) {
      // MILP_CUT_ROWTOL=128: the point is the incumbent now, but a better one in the box needs only bnd = obj - D
      // below the cutoff: the LP is solved again with its carried rows widened (closes the node at the new cutoff,
      // or goes on from the widened LP's point).
      carry_redo = true;
      const int r = carry_resolve(w, node, children, opt);
      if (r >= 0) return r;
      goto carry_resolved;
    }
    // The box closes on its LP optimum, now the incumbent: a better point would need bnd - D below the cutoff.
    if (carry_on_) count_carry(node_carry, kCarryIntegral, bnd - cutoff(w), cutoff(w), node.id, node.depth);
    count_outcome(7, node.depth);
    return 0;
  }
  // MILP_ZIROUND = 0 (default): off, 1: ZI rounding where simple rounding fails (root, every 8th node), 2: at
  // every node. Opt-in: server core A/B (4 seeds, 2 threads, 120 s) 1.001 [0.980, 1.025], solved 212 -> 208 (neos5
  // 4 -> 1, roll3000 3 -> 1: high-variance instances; no gain anywhere measurable). Each call recomputes the row activities (a pass over the matrix): after 1000 calls of a worker
  // with fewer than 1% feasible points it stops there (as SCIP's zirounding; per worker: deterministic).
  static const int ziround = static_cast<int>(knob("MILP_ZIROUND", 0));
  auto zi = [&] {
    if (w.zi_calls >= 1000 && 100 * w.zi_found < w.zi_calls) return;
    ++w.zi_calls;
    ++zi_calls_;
    if (!zi_rounding_.run(x, w.sol)) return;
    ++w.zi_found;
    ++zi_found_;
    zi_wins_ += try_incumbent(w, w.sol, "ZI rounding");
  };
  if (node.id == 0 || w.nodes % 8 == 0) {
    if (rounding_.run(x, w.sol)) try_incumbent(w, w.sol, "rounding");
    else if (ziround > 0) zi();
  } else if (ziround > 1) {
    zi();
  }

  w.tree_iters += lp.iterations() - it0;  // before dives and probes move the LP
  ++w.tree_lps;
  w.xnode.assign(x, x + p_.num_cols());  // strong branching moves the LP
  if (debug_root_ && !debug_sol_.empty()) w.dnode = lp.reduced_costs();  // diagnostics (rins: SubMipLimits::debug_redcost)
  if (node.id == 0) root_x_ = w.xnode;
  if (node.id == 0 && ocl_root_redo(w)) {
    root_redo_ = true;
    --nodes_;
    --w.nodes;
    return 0;
  }
  if (node.id == 0 && root_sb_budget_ < 0) root_sb_base_ = lp.iterations();
  auto basis = std::make_shared<const Basis>(lp.get_basis());
  // The steepest-edge weights of this basis go with the children's stored basis, so a child taken from the
  // queue later does not recompute them (one solve per row: opm2-z10-s4 spent 45% of its thread time there,
  // roll3000 21%). MILP_NODE_WEIGHTS=0 turns it off.
  static const bool kNodeWeights = knob("MILP_NODE_WEIGHTS", 1) > 0;
  // Covered: the variables of the stored basis (columns and base rows with the cut pool, else all). Only
  // while the tree is small against the memory limit (4 bytes per row per branched node): an eighth of the
  // limit, at most 512 MB (MILP_NODE_WEIGHTS_MB).
  static const long long kNodeWeightsCap = static_cast<long long>(knob("MILP_NODE_WEIGHTS_MB", 512)) << 20;
  const long long wlimit = mem_limit_bytes() > 0 ? std::min(kNodeWeightsCap, mem_limit_bytes() / 8) : kNodeWeightsCap;
  w.wts_ok = kNodeWeights && tree_bytes(w) < wlimit &&
             lp.basic_weights(p_.num_cols() + (use_pool_ && w.m_base >= 0 ? w.m_base : lp.num_rows()), w.wts);
  // MILP_POOLROW_W: also the weights of the basic pool logicals, by pool id (4 + 1-3 bytes per row).
  if (w.wts_ok && use_pool_ && (poolrow_w() & kPoolRowWStored)) pool_row_weights(w, w.pwts);
  w.state_saved = false;
#ifdef MILP_STATE_CHECK
  lp.save_state(w.state_chk);
#endif
  if (node.id == 0) w.ensure_state();  // the root heuristics and its strong branching move the LP
  if (node.id == 0) {
    // Deterministic point: the FJ / local-MIP helper's points enter before the root heuristics, which then have
    // an incumbent (guided diving, RINS, the cutoff) or nothing left to do. Before, the next sync after the
    // initial root LP was the tree's first round (cbs-cta: optimal by the trivial bound at 0.07 s of the helper,
    // 6 s of root heuristics without it; neos-3004026-krka 5.6 s for the default mode's 0.4 s).
    static const bool det_heur_sync = knob("MILP_DET_HEUR_SYNC", 0) != 0;
    if (det_heur_sync && fj_sync_ && !root_heur_done_ && !solved_.load())
      fj_sync(3 * lp.iterations() * p_.num_rows());
    // Past the work stop (T-0315): no root heuristics; the root branches and the search ends at its end.
    if (!root_heur_done_ && !solved_.load() && !work_stopped()) {
      if (async_heur_threads() > 0) {
        // Beside the tree (MILP_ROOT_HEUR_ASYNC), from a copy of this root LP and point.
        heur_w_ = std::make_unique<Worker>();
        prompt_restart_check_ = true;
        heur_w_->lp = w.lp;
        heur_w_->xnode = w.xnode;
        heur_t_root_ = timer_.elapsed() - t_start_;
        heur_threads_ = async_heur_threads(), heur_part_ = 0;
      } else if (async_lns_threads() > 0) {
        // The dives and sub-MIPs now; the LNS rounds beside the tree (MILP_ROOT_LNS_ASYNC), from a copy of
        // this root LP and point, unless a restart or the end of the search skips the tree.
        const double t_root = timer_.elapsed() - t_start_;
        const double th0 = timer_.elapsed();
        root_heuristics(w, 0, t_root, 1);
        rt_heur_ += timer_.elapsed() - th0;
        w.restore_node_state();
        heur_w_ = std::make_unique<Worker>();
        prompt_restart_check_ = true;
        heur_w_->lp = w.lp;
        heur_w_->xnode = w.xnode;
        heur_t_root_ = t_root;
        heur_threads_ = async_lns_threads(), heur_part_ = 2;
      } else if (const int rh = rule_heur_threads(w, timer_.elapsed() - t_start_); rh > 0) {
        // Beside the tree by the rule (MILP_ROOT_HEUR_RULE), from a copy of this root LP and point.
        heur_w_ = std::make_unique<Worker>();
        prompt_restart_check_ = true;
        heur_w_->lp = w.lp;
        heur_w_->xnode = w.xnode;
        heur_t_root_ = timer_.elapsed() - t_start_;
        heur_threads_ = rh, heur_part_ = 0;
        early_lns_open_ = true;
      } else {
        const double th0 = timer_.elapsed();
        // MILP_ROOT_HEUR_RULE_BUDGET: the wait for a restart within reach ends at rule_wait_ seconds (0: none).
        const double t_root = th0 - t_start_;
        const bool budget = rule_wait_ > 0.0;
        if (budget) rh_deadline_ = th0 + rule_wait_, rh_started_ = 0, rh_tasks_left_ = false, rh_lns_left_ = false;
        rens_side_ok_ = true;  // MILP_ROOT_RENS_ASYNC: the one call that may leave RENS beside the tree
        root_heuristics(w);
        rens_side_ok_ = false;
        rh_deadline_ = kInf;
        if (rens_side_th_.joinable()) prompt_restart_check_ = true;  // as with the root heuristics beside the tree
        rt_heur_ += timer_.elapsed() - th0;
        if (budget && (rh_tasks_left_.load() || rh_lns_left_) && !solved_.load()) {
          // What the wait left, beside the tree as by the rule's "beside the tree", from a copy of this root LP and
          // point (unless the root restarts now: then no tree starts, and the restarted root runs its own).
          log_.log(1, "Root heuristics rule: the wait for a restart within reach ended at its budget, %.2fs of %.2fs "
                   "(MILP_ROOT_HEUR_RULE_BUDGET; root %.2fs): %s%s beside the tree\n", timer_.elapsed() - th0,
                   rule_wait_, t_root, rh_tasks_left_.load() ? "tasks" : "",
                   rh_lns_left_ ? (rh_tasks_left_.load() ? " and LNS rounds" : "LNS rounds") : "");
          w.restore_node_state();
          heur_w_ = std::make_unique<Worker>();
          prompt_restart_check_ = true;
          heur_w_->lp = w.lp;
          heur_w_->xnode = w.xnode;
          heur_t_root_ = t_root;
          heur_threads_ = rule_wait_h_, heur_part_ = 0;
          rh_runs_ = ~rh_started_.load(), rh_runs_lns_ = rh_lns_left_;
          early_lns_open_ = true;
        } else if (budget) {
          log_.log(2, "  root heuristics rule: the wait for a restart within reach ended within its budget, %.2fs of "
                   "%.2fs (MILP_ROOT_HEUR_RULE_BUDGET)\n", timer_.elapsed() - th0, rule_wait_);
        }
      }
    }
    root_heur_done_ = true;
  } else {
    const long long c0 = w.phase(kPhDive);
    run_dives(w);
    w.t_dive += 1e-9 * static_cast<double>(w.phase(kPhSub) - c0);  // statistics only
    run_sub_mips(w);
    if (hunt_on_.load(std::memory_order_relaxed)) hunt_pump(w);
  }
  w.phase(kPhBranch);
  if (bnd >= cutoff(w) || solved_.load()) {
    if (carry_on_ && bnd >= cutoff(w)) {
      count_carry(node_carry, kCarryNodeBound, bnd - cutoff(w), cutoff(w), node.id, node.depth);
    }
    count_outcome(9, node.depth);
    return 0;
  }
  w.node_depth = node.depth;
  w.node_id = node.id;
  Index j = -1;
  if (round_miss_ && node.id != 0) {
    // MILP_ROUND_MISS: an integer within its tolerance whose rounding breaks a row goes first.
    const Index k = round_miss_column(w, w.xnode.data());
    const double xk = k >= 0 ? w.xnode[static_cast<size_t>(k)] : 0.0;
    if (k >= 0 && xk > w.lb[k] && xk < w.ub[k]) {
      ++g_round_miss_branches;
      log_.log(3, "  node %lld: column %d at %.17g within the integrality tolerance, its rounding breaks a row: "
               "branched on it (MILP_ROUND_MISS)\n", node.id, k, xk);
      return split_children(w, node, children, k, xk, std::max(bnd, node.bound));
    }
    if (k >= 0) {
      // Past its node bound within the LP's tolerance: the LP point holds the row only with the integer off its
      // bound, so the node's LP is solved again, cold and over the model rows, where the integer starts at that
      // bound (as an unsolvable node LP: closed on its verdict, else branched on its point).
      ++g_round_miss_resolves;
      log_.log(3, "  node %lld: column %d at %.17g past its bounds [%.17g, %.17g], held there it breaks a row: "
               "the node LP solved again (MILP_ROUND_MISS)\n", node.id, k, xk, w.lb[k], w.ub[k]);
      return unsolved_branch(w, node, children);
    }
  }
  if (node.id == 0 && ocl_root_redo(w)) {  // an incumbent of the root heuristics
    root_redo_ = true;
    --nodes_;
    --w.nodes;
    return 0;
  }
  if (node.id == 0) {
    const double tsb0 = timer_.elapsed();
    const int r = root_strong_branching(w, obj, *basis);
    rt_sb_ += timer_.elapsed() - tsb0;
    if (r == 1) {
      // Global fixings: run() re-solves the root (propagation, cut rounds, another pass).
      root_redo_ = true;
      --nodes_;
      --w.nodes;
      return 0;
    }
    if (r != 2 && (root_sb_gain_bound_ >= cutoff(w)) != (root_sb_abs_bound_ >= cutoff(w))) ++g_sb_abs_root;
    if (r == 2 || root_sb_bound_ >= cutoff(w)) {
      count_outcome(10, node.depth);
      return 0;
    }
    j = root_sb_var_;
    if (j >= 0) {
      w.sb_var = j, w.sb_dn = root_sb_dn_, w.sb_up = root_sb_up_;
      w.sb_zdn = root_sb_zdn_, w.sb_zup = root_sb_zup_;
    }
    if (j < 0 && root_sb_skipped_) {
      // The root restarts (its strong branching was skipped for that): no probes for a branching whose
      // children are dropped; the most fractional candidate.
      double best = -1.0;
      for (const auto& [c, f] : w.fracs) {
        if (std::min(f, 1.0 - f) > best) best = std::min(f, 1.0 - f), j = c;
      }
    }
  }
  if (j < 0) {
    w.sbr = false;
    j = select_branch(w, obj, *basis);
    if (w.sbr) {
      // Strong-branching fixings and a new node LP: the children start from it.
      obj = w.sbr_obj;
      bnd = std::max(bnd, w.sbr_bnd);
      basis = w.sbr_basis;
      w.sbr = false;
    }
  }
  if (j < 0) {
    count_outcome(10, node.depth);
    return 0;
  }
  w.phase(kPhChildren);
  const double v = w.xnode[j];
  const double f = v - std::floor(v);
  double cur_lb = lp.col_lower(j), cur_ub = lp.col_upper(j);
  Node down, up;
  // Under memory pressure (memory_control) stop storing warm-start bases with queued nodes.
  const long long limit = mem_limit_bytes();
  const bool keep_basis = mem_state_.load() == 0;
  BasisRef packed;
  if (keep_basis) {
    if (use_pool_ && w.m_base >= 0) {
      w.nb.clear();
      for (size_t k = 0; k < w.prow.size(); ++k) {
        const VarStatus vs = basis->status[static_cast<size_t>(p_.num_cols() + w.m_base) + k];
        if (vs != VarStatus::Basic) w.nb.emplace_back(w.prow[k], vs);
      }
      std::sort(w.nb.begin(), w.nb.end());
      const bool pw = w.wts_ok && (poolrow_w() & kPoolRowWStored);
      packed = store_basis(*basis, p_.num_cols() + w.m_base, &w.nb, w.wts_ok ? &w.wts : nullptr, pw ? &w.pwts : nullptr,
                           &w.pool);
    } else {
      packed = store_basis(*basis, -1, nullptr, w.wts_ok ? &w.wts : nullptr);
    }
  }
  for (Node* c : {&down, &up}) {
    // A child's region lies within its parent's: never report a bound below the parent's (a node LP
    // can come out lower numerically; roll3000 once ended OPTIMAL with a reported bound 0.7% low).
    c->bound = std::max(bnd, node.bound);
    c->parent_obj = std::max(obj, node.bound);  // pseudocost reference (no strong branching bound)
    if (node.id == 0) c->bound = std::max(c->bound, root_sb_bound_);
    c->depth = node.depth + 1;
    if (keep_basis) c->basis = packed;
    c->parent = node.id;
    c->id = next_node_id(w);
    c->branch_var = j;
    if (node.branch_var >= 0 && node.branch_dist > 0.0) {
      c->anc_var = node.branch_var;
      c->anc_dist = static_cast<float>(node.branch_dir > 0 ? node.branch_dist : -node.branch_dist);
    }
  }
  // Bound paths: one segment with this node's own branching bound and its reduced-cost fixings
  // (shared by both children; the fixings are not kept under memory pressure: the children's LPs
  // only start weaker), then per child its branching bound, inline (the down child with orbital
  // fixings in a segment of its own).
  const PathRef base = branch_segment(w, node, keep_basis);
  w.seg.clear();
  PathSeg::encode({j, cur_lb, std::floor(v)}, p_.col_lb[j], p_.col_ub[j], w.seg);
  const size_t own_bytes = w.seg.size();
  down.sym = up.sym = node.sym;
  if (node.sym) {
    // Orbital branching: the down child also bounds the orbit of j.
    if (w.orbit_mark.empty()) w.orbit_mark.assign(p_.num_cols(), 0);
    node.sym->orbit(j, w.orbit, w.orbit_mark);
    long long added = 0;
    for (Index k : w.orbit) {
      if (k == j || w.ub[k] <= std::floor(v)) continue;
      PathSeg::encode({k, w.lb[k], std::floor(v)}, p_.col_lb[k], p_.col_ub[k], w.seg);
      ++added;
    }
    if (added > 0) {
      sym_fixed_ += added;
      ++sym_branches_;
    }
    if (w.orbit.size() > 1 && orb_fix_ == 1) {
      // MILP_ORB_FIX=1: the up child keeps the generators that fix j (the region x_j >= ceil(v) is invariant under
      // them only; see orbital_fixing), as indices into the root's group.
      up.sym = nullptr;
      if (tree_bytes(w) < limit / 4) {
        PermGroup fg = node.sym->filter(j);
        ++ofix_groups_;
        if (orb_fix_cmp_) {
          // The reach of the orbits (columns in nontrivial orbits minus the orbits) against stabilizer()'s.
          const uint64_t sseed = static_cast<uint64_t>(j) * 0x9e3779b97f4a7c15ULL +
                                 static_cast<uint64_t>(node.depth) * 1315423911ULL + node.sym->num_gens();
          const PermGroup stab = node.sym->stabilizer(j, p_.num_cols(), sseed, w.gscratch);
          fg.orbits(p_.num_cols(), w.orbs_cmp);
          const Index rf = w.orbs_cmp.reach();
          stab.orbits(p_.num_cols(), w.orbs_cmp);
          const Index rs = w.orbs_cmp.reach();
          ++(rf > rs ? ofix_larger_ : rf < rs ? ofix_smaller_ : ofix_equal_);
        }
        if (fg.ids.empty()) {
          ++ofix_empty_;
        } else {
          up.sym = make_filtered(std::move(fg));
          up.mem += up.sym->bytes();
        }
      }
    } else if (w.orbit.size() > 1) {
      // The trivial group is always valid: drop symmetry under memory pressure.
      up.sym = nullptr;
      if (tree_bytes(w) < limit / 4) {
        const uint64_t seed = static_cast<uint64_t>(j) * 0x9e3779b97f4a7c15ULL + static_cast<uint64_t>(node.depth) * 1315423911ULL +
                              node.sym->gens.size();
        auto g = std::make_shared<PermGroup>(node.sym->stabilizer(j, p_.num_cols(), seed, w.gscratch));
        ++sym_stabs_;
        if (orb_fix_) {
          // MILP_ORB_FIX=2: a subgroup of the stabilizer of j in the node's group, as the filtered form (valid for
          // orbital fixing the same way); its serial keys the workers' orbit caches.
          g->serial = ++ofix_serial_;
          ++ofix_groups_;
          if (g->gens.empty()) ++ofix_empty_;
        }
        if (!g->gens.empty()) {
          up.mem += g->bytes();
          up.sym = std::move(g);
        }
      }
    }
  }
  set_child_change(down, base, {j, cur_lb, std::floor(v)}, w.seg.size() > own_bytes ? &w.seg : nullptr);
  for (const auto& c : w.scored) {
    if (c.j != j) continue;
    const double base_est = obj + w.est_sum - std::min(c.dn, c.up);
    down.estimate = base_est + c.dn;
    up.estimate = base_est + c.up;
    break;
  }
  const bool sb_lift = w.sb_var == j && !unsafe;
  if (sb_lift || (node.id == 0 && is_finite(root_sb_abs_bound_))) {
    // Opt-in (MILP_SB_BOUNDS=1): strong branching solved the children's LPs to optimality, so their
    // objectives are valid bounds (an infeasible / cutoff probe prunes the child without an LP; the gains
    // come from the probes' safe bounds, relative to obj: not with an unconfirmed obj).
    // MILP_CUT_ROWTOL=128: relative to the tight LP's objective, D above bnd: a gain of 0 lifts nothing.
    // MILP_SB_ABS_BOUND: the probes' safe bounds themselves, not rebuilt from obj and the gains. Counted: the bound
    // each child gets against the one of the other form (the root's lift, set above, included in its two forms).
    const double parent = std::max(bnd, node.bound);
    const double root_gain = node.id == 0 ? root_sb_gain_bound_ : -kInf;
    const double root_abs = node.id == 0 ? root_sb_abs_bound_ : -kInf;
    const auto lift = [&](Node& c, double gain, double z) {
      const double by_gain = sb_lift && is_finite(gain) ? sb_child_bound(obj, gain, carry_lazy_) : -kInf;
      const double by_abs = sb_lift ? z : -kInf;
      if (is_finite(by_abs) || is_finite(root_abs))
        count_sb_child(std::max({parent, root_gain, by_gain}), std::max({parent, root_abs, by_abs}));
      c.bound = std::max(c.bound, sb_abs_ ? by_abs : by_gain);
    };
    lift(down, w.sb_dn, w.sb_zdn);
    lift(up, w.sb_up, w.sb_zup);
  }
  if (opts_.on_children) opts_.on_children(node.id, j, down.bound, up.bound);
  down.branch_dir = -1;
  down.branch_dist = f;
  set_child_change(up, base, {j, std::ceil(v), cur_ub}, nullptr);
  up.branch_dir = 1;
  up.branch_dist = 1.0 - f;
  if (!dsol.empty()) {
    // Debug: a node containing the optimum must have a child containing it (with MILP_ORBITOPE_FULL, the children's
    // copy of it: orb_point; the same for both, see orb_rows).
    const std::vector<double>& csol = dbg_child_point(w, up);
    auto in_path = [&](const Node& c, const PathSeg* stop) {
      Index bad = -1;
      auto check = [&](const BoundChange& bc) {
        const double xd = csol[bc.col];
        if (bad < 0 && (xd < bc.lb - 1e-6 || xd > bc.ub + 1e-6)) bad = bc.col;
      };
      for (const PathSeg* b = c.path.get(); b && b != stop; b = b->parent()) b->for_each(check);
      if (c.change.col >= 0) check(c.change);
      return bad;
    };
    bool node_in = true;
    for (Index k = 0; k < p_.num_cols() && node_in; ++k) node_in = dsol[k] >= w.lb[k] - 1e-6 && dsol[k] <= w.ub[k] + 1e-6;
    const Index cd = in_path(down, node.path.get()), cu = in_path(up, node.path.get());
    const double dbg_obj = p_.objective(dsol) - p_.offset;
    if (node_in && dbg_obj < cutoff(w) - 1e-9) {
      if (cd < 0 && down.bound > dbg_obj + 1e-9)
        log_.log(0, "DEBUG-SOL: node %lld down child bound %.12g > optimum %.12g (sb %d)\n", node.id, down.bound, dbg_obj, w.sb_var == j);
      if (cu < 0 && up.bound > dbg_obj + 1e-9)
        log_.log(0, "DEBUG-SOL: node %lld up child bound %.12g > optimum %.12g (sb %d)\n", node.id, up.bound, dbg_obj, w.sb_var == j);
    }
    if (node_in && cd >= 0 && cu >= 0) {
      log_.log(0, "DEBUG-SOL: node %lld branches on %d (x* = %g, v = %g): down excludes via col %d (x* = %g), up via col %d (x* = %g); rcfix %zu, orbit %d\n",
               node.id, j, csol[j], v, cd, csol[cd], cu, csol[cu], w.rcfix.size(), node.sym ? 1 : 0);
    }
  }
  // Continue with the child in the rounding direction; before any incumbent
  // exists, dive upwards (commits variables, finds feasible points faster).
  static const int child_rule = static_cast<int>(knob("MILP_CHILDSEL", 0));
  bool go_up = f >= 0.5;
  if (child_rule == 1 && !root_x_.empty()) {
    // Move away from the root LP value (the direction the LP is already drifting).
    if (v > root_x_[j] + 0.4) go_up = true;
    else if (v < root_x_[j] - 0.4) go_up = false;
  } else if (child_rule == 2) {
    // Smaller estimated objective degradation.
    double pd, pu;
    w.pc->unit_costs(j, &pd, &pu);
    go_up = pu * (1.0 - f) < pd * f;
  } else if (child_rule == 3) {
    // More propagation (inference history).
    double id, iu;
    w.pc->inference(j, &id, &iu);
    if (id != iu) go_up = iu > id;
  }
  if (go_up || !is_finite(incumbent(w))) {
    children[0] = std::move(up);
    children[1] = std::move(down);
  } else {
    children[0] = std::move(down);
    children[1] = std::move(up);
  }
  count_outcome(8, node.depth);
  return 2;
}

double Search::lp_bound(const DualSimplex& lp, bool* below, long long node_id) {
  *below = false;
  if (!DualSimplex::safe_bound_enabled()) return lp.objective();
  // The time statistic is sampled: every 16th check is timed and counts 16 times (two clock readings and a
  // shared counter at every node LP otherwise).
  const bool timed = (++safe_checks_ & 15) == 0;
  const long long ns0 = timed ? now_ns() : 0;
  const double b = lp.safe_objective(params_.tol.dual_feas, below);
  if (timed) safe_ns_ += 16 * (now_ns() - ns0);
  if (*below) {
    const long long k = ++safe_below_;
    if (k <= 10) {
      const double z = lp.objective();
      char where[48];
      if (node_id >= 0) std::snprintf(where, sizeof(where), "node %lld", node_id);
      else std::snprintf(where, sizeof(where), "strong branching probe");
      log_.log(2, "  %s: LP objective %.10g, safe bound %.10g (%.3g below)%s\n", where,
               p_.display_sense * (z + p_.offset), p_.display_sense * (b + p_.offset), z - b,
               k == 10 ? "; further ones only counted" : "");
    }
  }
  return b;
}

Search::CarryCharge Search::carry_charge(const DualSimplex& lp, LpStatus st) const {
  // Reads the LP only (a btran of the current factor for the duals, a copy of the ray): no work units, no state.
  CarryCharge c;
  c.rows = lp.carried_rows();
  if (!debug_sol_.empty() && static_cast<Index>(debug_sol_.size()) >= p_.num_cols()) {
    c.opt = true;
    for (Index j = 0; j < p_.num_cols() && c.opt; ++j) {
      c.opt = debug_sol_[j] >= lp.col_lower(j) - 1e-6 && debug_sol_[j] <= lp.col_upper(j) + 1e-6;
    }
  }
  if (c.rows == 0) return c;
  thread_local std::vector<double> y;
  if (st == LpStatus::Infeasible) {
    c.known = lp.farkas_proof(y);
  } else {
    lp.row_duals(y);
  }
  if (c.known) c.d = lp.carried_charge(y);
  return c;
}

void Search::count_carry(const CarryCharge& c, int kind, double margin, double co, long long node_id, int depth) {
  const bool with = c.rows > 0;
  // D at or above the margin (D > 0): the decision needs the LP with the cut rows' sides relaxed. A margin of NaN
  // (a cutoff stop without its Lagrangian: cannot happen) counts as needing it too.
  const bool need = with && (!c.known || (c.d > 0.0 && !(c.d < margin)));
  ++carry_dec_[kind];
  if (with) ++carry_with_[kind];
  if (need) ++carry_need_[kind];
  if (!c.known) ++carry_unknown_;
  if (with && c.known && c.d > 0.0) {
    std::lock_guard<std::mutex> lk(carry_mu_);
    if (c.d > carry_max_d_) carry_max_d_ = c.d, carry_max_margin_ = margin;
  }
  if (!c.opt) return;
  // The box holds the debug solution: the decision is wrong if it is a proof, or if the solution's objective is
  // below the decision's cutoff (it would improve on it).
  double z = 0.0;
  for (Index j = 0; j < p_.num_cols(); ++j) z += p_.cost[j] * debug_sol_[j];
  const bool proof = kind == kCarryNodeProof || kind == kCarrySbProof;
  const bool wrong = proof || z < co;
  ++carry_opt_;
  if (with) ++carry_opt_with_;
  if (need) ++carry_opt_need_;
  if (wrong) ++carry_bad_;
  if (wrong && need) ++carry_bad_need_;
  static const char* const kName[kCarryKinds] = {"node bound", "node cutoff stop", "node proof", "child bound",
                                                 "child cutoff stop", "child proof", "integral point"};
  // (Not a DEBUG-SOL line: the search fuzz's oracle reads those.)
  log_.log(0, "CARRY-SOL: node %lld depth %d, %s closes a box with the debug solution (objective %.10g, cutoff %.10g)%s:"
           " D %.6g, margin %.6g, %d carried rows%s%s\n", node_id, depth, kName[kind], z, co,
           wrong ? ", a wrong closure" : "", c.d, margin, static_cast<int>(c.rows), !c.known ? ", no ray" : "",
           need ? "; D >= margin" : "");
}

void Search::carry_bound_check(const DualSimplex& lp, const CarryCharge& c, double bound, const char* what,
                               long long node_id, int depth) {
  if (!c.opt) return;
  double z = 0.0;
  for (Index j = 0; j < p_.num_cols(); ++j) z += p_.cost[j] * debug_sol_[j];
  if (!(bound > z + 1e-9)) return;  // as the DEBUG-SOL child bound line
  double ws[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (lp.num_cols() == p_.num_cols()) lp.wrong_side(debug_sol_, lp.row_duals(), p_.num_rows(), ws);
  log_.log(0, "CARRY-SOL: node %lld depth %d, %s bound %.10g above the debug solution's objective %.10g by %.3g: D %.6g,"
           " %d carried rows%s; |y| times the solution's violation: model rows %.3g, cuts without a carry %.3g,"
           " carried cuts beyond their carry %.3g (within it %.3g), column bounds %.3g; terms with an infinite side:"
           " rows %.3g, columns %.3g; finite Lagrangian %.10g, LP objective %.10g, c x %.10g\n", node_id, depth, what,
           bound, z, bound - z, c.d, static_cast<int>(c.rows), c.d >= bound - z ? "; D >= excess" : "", ws[0], ws[1],
           ws[2], ws[3], ws[4], ws[5], ws[6], ws[7], lp.objective(), ws[8]);
}

void Search::note_root_lp_bound(const DualSimplex& lp) {
  bool below = false;
  const double b = lp.safe_objective(params_.tol.dual_feas, &below);
  if (below && !root_lp_below_logged_) {
    root_lp_below_logged_ = true;
    const double z = lp.objective();
    log_.log(2, "  root LP: objective %.10g, safe bound %.10g (%.3g below); the bound's floor takes the safe bound\n",
             p_.display_sense * (z + p_.offset), p_.display_sense * (b + p_.offset), z - b);
  }
  root_lp_lb_ = std::max(root_lp_lb_, b);
  if (!below_on()) return;
  // The cut loop's reductions against the incumbent (fix_fn, its reduced-cost fixing) tighten the LP's column bounds;
  // a restart's problem is reduced against it from the start.
  if (opts_.restarts_done + opts_.tree_restarts_done > 0) below_reduced_ = true;
  for (Index j = 0; j < p_.num_cols() && !below_reduced_; ++j) {
    below_reduced_ = lp.col_lower(j) > p_.col_lb[j] || lp.col_upper(j) < p_.col_ub[j];
  }
  below_note_bound(b, !below_reduced_);
}

int Search::carry_resolve(Worker& w, Node& node, Node* children, LpOptions& opt) {
  DualSimplex& lp = w.lp;
  ++carry_resolves_;
  lp.widen_carried_rows();
  opt.objective_cutoff = cutoff(w);
  opt.time_limit = params_.time_limit - timer_.elapsed();
  LpStatus st = LpStatus::TimeLimit;
  if (opt.time_limit > 0.0) {
    const long long it0 = lp.iterations();
    st = node_solve(w, lp, opt);
    const long long its = lp.iterations() - it0;
    lp_iters_ += its;
    carry_resolve_its_ += its;
    w.lp_work += (its + 1) * (lp.num_rows() + lp.num_cols());
  }
  if (st != LpStatus::Optimal && st != LpStatus::Infeasible && st != LpStatus::CutoffReached &&
      st != LpStatus::TimeLimit)
    st = recover_lp(w, opt, node.id);
  if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) {
    ++carry_resolve_closed_;
    if (node.id != 0) {
      if (st == LpStatus::CutoffReached || !is_finite(cutoff(w))) pool_evidence(w, node.depth);
      learn_conflict(w, st);
    }
    if (st == LpStatus::Infeasible && lp.farkas_within_tol()) DualSimplex::count_farkas_tol_node();
    count_outcome(st == LpStatus::Infeasible ? 3 : 4, node.depth);
    return 0;
  }
  if (st == LpStatus::TimeLimit && w.cap_node && lp.capped()) return node_capped(w, node, children);
  if (st == LpStatus::TimeLimit) {
    std::lock_guard<std::mutex> lk(stop_mu_);
    stop_reason_ = Status::TimeLimit;
    stop_ = true;
    lost_bound_ = std::min(lost_bound_, node.bound);
    return 0;
  }
  if (st != LpStatus::Optimal) {
    log_.log(2, "  node %lld: LP with the carried rows widened %s (%s), branching without it\n", node.id,
             to_string(st), lp.fail_reason());
    return unsolved_branch(w, node, children);
  }
  return -1;
}

LpStatus Search::recover_lp(Worker& w, const LpOptions& opt, long long node_id) {
  DualSimplex& lp = w.lp;
  ++lp_failed_;
  w.last_node = -1;  // the LP state no longer belongs to this node's parent
  LpStatus st = LpStatus::NumericalError;
  if (debug_fail(node_id)) return st;
  for (int step = 0; step < 3; ++step) {
    if (step == 0) lp.set_basis(lp.get_basis());  // fresh factorization and DSE weights
    else lp.reset_basis();
    LpOptions retry = opt;
    retry.perturb = step == 2;
    retry.time_limit = params_.time_limit - timer_.elapsed();
    const long long it1 = lp.iterations();
    st = node_solve(w, lp, retry);
    lp_iters_ += lp.iterations() - it1;
    if (st == LpStatus::Optimal || st == LpStatus::Infeasible || st == LpStatus::CutoffReached ||
        (st == LpStatus::Unbounded && DualSimplex::ray_verify_enabled())) {  // a proven ray is a verdict too
      ++lp_recovered_;
      return st;
    }
    if (st == LpStatus::TimeLimit) return st;
  }
  return st;
}

double Search::node_lp_cap_rel() {
  static const double r = knob("MILP_NODE_LP_CAP", 1.0);  // on by default since T-0591; 0: off
  const double o = g_cap_rel_override.load(std::memory_order_relaxed);
  return o < 0.0 ? r : o;
}

double Search::node_lp_cap_min() {
  static const double m = knob("MILP_NODE_LP_CAP_MIN", 5e9);
  const double o = g_cap_min_override.load(std::memory_order_relaxed);
  return o < 0.0 ? m : o;
}

LpStatus Search::node_solve(Worker& w, DualSimplex& lp, const LpOptions& opt) {
  if (!w.cap_node) return lp.solve(opt);
  long long budget = node_cap_;
  bool det = false;
  if (w.det_stop_at >= 0) {
    const long long left = std::max(0LL, w.det_stop_at - work::now());
    if (left < budget) budget = left, det = true;
  }
  lp.set_node_cap(lp.work() + budget, true);
  LpStatus st;
  if (opts_.stop_flag && !opt.stop) {
    LpOptions o = opt;
    o.stop = opts_.stop_flag;
    st = lp.solve(o);
  } else {
    st = lp.solve(opt);
  }
  lp.set_node_cap(-1, false);
  if (st == LpStatus::TimeLimit && lp.capped()) ++(det ? g_cap_det : g_cap_rel);
  return st;
}

// A tree node's LP stopped at its cap (node_solve; w.lp.capped()). The node is not closed and not counted infeasible:
// the first time it goes back to the queue (kRequeued: the caller pushes it), the second time it is branched without its
// LP (unsolved_branch). Neither can lose the optimum. A requeued node is still open with the bound it came with (valid
// for its subtree before its LP, and not raised from the stopped one): its subtree is searched later, and the search's
// bound counts it meanwhile (the pool's, or at the end the final bound's). unsolved_branch closes the node only on a
// verdict of its own (its fresh LP's infeasibility or cutoff, an integral point that is the subtree's optimum, the
// all-integers-fixed LP's), and otherwise splits it into children whose domains cover the node's (an integer column's
// domain on both sides of a value), each with at least the node's bound. A stop at the work left to the deterministic
// limit (w.cap_det: the task's share of what was left at the round's start) is treated alike; there the search stops
// at the round's barrier once the tasks have used what was left, with the node in the pool.
int Search::node_capped(Worker& w, Node& node, Node* children) {
  w.last_node = -1;  // the LP state is no longer the parent's
  bool second;
  {
    std::lock_guard<std::mutex> lk(cap_mu_);
    second = !cap_stopped_.insert(node.id).second;
  }
  if (second) {
    ++g_cap_unsolved;
    log_.log(2, "  node %lld: LP stopped at its cap again, branching without it\n", node.id);
    return unsolved_branch(w, node, children);
  }
  ++g_cap_requeued;
  return kRequeued;
}

bool Search::integral_point_closes(Worker& w, const std::vector<double>& sol, double lp_obj, bool* feasible,
                                   bool* moved, bool* refused, bool* capped, bool* exact_refused) {
  if (feasible) *feasible = true;
  if (moved) *moved = false;
  if (refused) *refused = false;
  if (capped) *capped = false;
  if (exact_refused) *exact_refused = false;
  const long long below0 = t_below_capped;
  try_incumbent(w, sol, "LP");
  if (lp_obj >= cutoff(w)) return true;  // bound prune (also after the point became the incumbent)
  if (t_below_capped != below0) {
    if (capped) *capped = true;
    return false;
  }
  std::vector<double> chk;
  double chk_obj;
  // The point that closes the node is the one that becomes the incumbent: where rounding the integers breaks the
  // model, the repaired point (repair_below = inf: always tried), as try_incumbent above keeps it. If the repair
  // fails, the point itself, as before (try_incumbent keeps it too; MILP_INT_SLACK: neither, *refused). Elsewhere
  // the repair bound does not matter: the same verdicts as before.
  static const bool exact = knob("MILP_INT_CLOSE_EXACT", 1) > 0;
  int in_only = 0;
  const long long exact0 = t_exact_refused;  // MILP_ACCEPT_EXACT: counts only with the switch on
  double proven = kInf;  // MILP_FIXED_LP_SAFE=2: what the repair's LP proved
  double* const ask = fixed_lp_safe_repaired_ && p_.quad_rows.empty() && p_.bilinear.empty() ? &proven : nullptr;
  if (!verified_point(sol, chk, &chk_obj, exact ? kInf : -kInf, kInf, &in_only, kInf, kInf, ask)) {
    if (feasible) *feasible = false;
    if (refused) *refused = in_only == 3;
    if (exact_refused) *exact_refused = in_only != 3 && t_exact_refused != exact0;
    return false;
  }
  // MILP_INT_CLOSE_STRICT=0: feasible closes (the old rule).
  static const bool strict = knob("MILP_INT_CLOSE_STRICT", 1) > 0;
  const double tol = 1e-6 * std::max(1.0, std::abs(chk_obj + p_.offset));
  bool attained = !strict || chk_obj <= lp_obj + tol;
  if (!attained && int_close_ && p_.quad_rows.empty() && p_.bilinear.empty()) {
    // MILP_INT_CLOSE rule (1): the difference is within the rounding of the two sums (see int_close_).
    const double noise = objective_noise(sol, chk);
    if (chk_obj <= lp_obj + tol + noise) {
      attained = true;
      const long long k = ++int_noise_closed_;
      const double by = chk_obj - lp_obj;
      for (double g = int_noise_gap_.load(); by > g && !int_noise_gap_.compare_exchange_weak(g, by);) {
      }
      if (k <= 10) {
        log_.log(2, "  integral LP point attained within the objectives' rounding: point %.10g, LP %.10g (%.3g above,"
                 " noise bound %.3g; MILP_INT_CLOSE)%s\n", p_.display_sense * (chk_obj + p_.offset),
                 p_.display_sense * (lp_obj + p_.offset), by, noise, k == 10 ? "; further ones only counted" : "");
      }
    }
  }
  if (attained && strict && obj_margin_on_) {
    // MILP_OBJ_MARGIN (see there): the point's c^T x summed without the offset, against the LP's, within the
    // margin and (MILP_INT_CLOSE rule (1)) the sums' rounding on top, as above. Only where the old rule attains.
    const double v = cost_value(chk);
    const double noise = objective_noise(sol, chk, false);
    const double margin = objective_margin(v, noise);
    const bool rule1 = int_close_ && p_.quad_rows.empty() && p_.bilinear.empty();
    if (!(v <= lp_obj + margin + (rule1 ? noise : 0.0))) {
      note_obj_margin(0, v, lp_obj, tol, margin, noise);
      if (obj_margin_ > 0) attained = false;
    }
  }
  if (exact && in_only == 1 && !attained) {
    // With every integer column fixed in the node, the repaired point is the subtree's optimum (the repair fixes
    // the integers every point of the subtree has, and re-solves the rest): offered, and the node closes. Branching
    // has nothing left to split there, and the fixed-integer LP over the node's bounds can fail where the repair
    // did not (T-0107's scaled fuzz, tight_row seed 1077003 case 11631: a binary fixed at 0 and off by 3.3e-7
    // gave the node LP -18.93 against -9.565 exactly; the re-solve failed numerically and the result was NUMERIC).
    bool all_fixed = true;
    for (Index k = 0; k < p_.num_cols() && all_fixed; ++k) all_fixed = !p_.is_int[k] || w.lb[k] == w.ub[k];
    if (all_fixed) {
      const long long below1 = t_below_capped;
      try_incumbent(w, chk, "LP");
      if (t_below_capped != below1 && !(chk_obj >= cutoff(w))) {
        if (capped) *capped = true;  // refused at the repair stop: unsolved_branch decides the leaf without the stop
        return false;
      }
      if (ask) {
        // MILP_FIXED_LP_SAFE=2: the point is the subtree's optimum only if its LP proved it (see fixed_lp_safe_). Else
        // unsolved_branch's leaf decides, with the node's bound.
        ++g_fixed_safe_repaired;
        if (!fixed_lp_proves(w, chk_obj, proven)) {
          ++g_fixed_safe_repaired_open;
          return false;
        }
        if (proven < std::min(cutoff(w), prune_threshold(chk_obj))) {  // as at the leaf
          std::lock_guard<std::mutex> lk(stop_mu_);
          lost_bound_ = std::min(lost_bound_, proven);
        }
      }
      return true;
    }
    if (moved) *moved = true;
    return false;
  }
  return attained;
}

double Search::cost_value(const std::vector<double>& x) const {
  double v = 0.0;
  for (Index j = 0; j < p_.num_cols(); ++j) v += p_.cost[j] * x[static_cast<size_t>(j)];
  for (Index j = 0; j < p_.Q.num_major; ++j) {
    for (Index k = p_.Q.begin(j); k < p_.Q.end(j); ++k) {
      v += (p_.Q.index[k] == j ? 0.5 : 1.0) * p_.Q.value[k] * x[static_cast<size_t>(p_.Q.index[k])] *
           x[static_cast<size_t>(j)];
    }
  }
  return v;
}

void Search::note_obj_margin(int site, double a, double b, double old_margin, double new_margin,
                             double rounding) const {
  ++obj_margin_diff_[site];
  if (!debug_obj_margin_) return;
  static const char* const kSite[] = {"integral-point", "integral-lp", "refused-orig"};
  std::fprintf(stderr,
               "OBJ-MARGIN %s %s obj %.17g ref %.17g diff %.6g old %.6g new %.6g (rounding %.3g) offset %.17g\n",
               kSite[site], obj_margin_ > 0 ? "refused" : "taken", a + p_.offset, b + p_.offset, a - b, old_margin,
               new_margin, rounding, p_.offset);
}

double Search::objective_noise(const std::vector<double>& x, const std::vector<double>& y, bool with_offset) const {
  double s = with_offset ? std::abs(p_.offset) : 0.0;
  double n = 0.0;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (p_.cost[j] == 0.0) continue;
    s += std::abs(p_.cost[j]) * std::max(std::abs(x[static_cast<size_t>(j)]), std::abs(y[static_cast<size_t>(j)]));
    n += 1.0;
  }
  return (n + 2.0) * std::numeric_limits<double>::epsilon() * s;  // eps = 2u: two sums of n terms, two offset ops
}

bool Search::integral_lp_closes(Worker& w, const DualSimplex& lp, bool range_rejected, const std::vector<double>& sol,
                                long long node_id) {
  if (!int_close_ || !p_.quad_rows.empty() || !p_.bilinear.empty()) return false;
  const double co = cutoff(w);
  const double obj = lp.objective();
  if (!(obj >= co) || range_rejected) return false;
  // The safe bound again (on the node path polish_integral_lp re-solved the LP since lp_bound and restored its state:
  // the objective, duals and bounds are this LP's again, and so are the parts computed here; the range-repair verdict
  // is not restored, hence the argument).
  bool below = false;
  const double sb = lp.safe_objective(params_.tol.dual_feas, &below);
  // MILP_CUT_ROWTOL=128: the Lagrangian with the carried cut rows at b + d_c (less D, the bound safe_objective
  // charged): the dual side must prune the node with the cuts' tolerance too (the fresh LP of unsolved_branch has
  // model rows only, D = 0).
  const double dcar = carry_lazy_ ? lp.safe_carry() : 0.0;
  const double lag = dcar > 0.0 ? lp.safe_value() - dcar : lp.safe_value();
  if (!(lp.safe_charge() == 0.0) || !(lag >= co)) return false;
  std::vector<double> chk;
  double chk_obj;
  if (!verified_point(sol, chk, &chk_obj) || !(chk_obj >= co)) return false;
  // The LP's optimum is this solution: not below the LP's objective beyond integral_point_closes' tolerance and the
  // sums' rounding (see int_close_; the "attained" side is the caller's).
  const double tol = 1e-6 * std::max(1.0, std::abs(chk_obj + p_.offset));
  bool point_below = chk_obj < obj - tol - objective_noise(sol, chk);
  if (!point_below && obj_margin_on_) {
    // MILP_OBJ_MARGIN (see there): the same test on c^T x summed without the offset, with the margin and the sums'
    // rounding as integral_point_closes' rule (1) on the other side. Only where the old test lets the node close.
    const double v = cost_value(chk);
    const double noise = objective_noise(sol, chk, false);
    const double margin = objective_margin(v, noise);
    if (v < obj - margin - noise) {
      note_obj_margin(1, v, obj, tol, margin, noise);
      point_below = obj_margin_ > 0;
    }
  }
  if (point_below) {
    ++int_close_below_;
    log_.log(3, "  node %lld: integral LP point verified at %.10g, below the LP objective %.10g: not closed"
             " (MILP_INT_CLOSE)\n", node_id, p_.display_sense * (chk_obj + p_.offset),
             p_.display_sense * (obj + p_.offset));
    return false;
  }
  const long long k = ++int_closed_;
  const double short_by = obj - sb;
  for (double g = int_close_gap_.load(); short_by > g && !int_close_gap_.compare_exchange_weak(g, short_by);) {
  }
  if (k <= 10) {
    log_.log(2, "  node %lld: integral LP point, LP objective %.10g and its duals' Lagrangian %.10g reach the cutoff"
             " %.10g, safe bound %.10g below by its rounding term only: closed (MILP_INT_CLOSE)%s\n", node_id,
             p_.display_sense * (obj + p_.offset), p_.display_sense * (lp.safe_value() + p_.offset),
             p_.display_sense * (co + p_.offset), p_.display_sense * (sb + p_.offset),
             k == 10 ? "; further ones only counted" : "");
  }
  // Reported only when the optimum is below the cutoff (as rcfix's line): a closure that loses something; with the
  // optimum already the incumbent, every closure of a node holding it would be reported.
  if (!debug_sol_.empty() && p_.objective(debug_sol_) - p_.offset < co - 1e-9) {
    // The node's own debug point (MILP_ORBITOPE_FULL moves it with the node's rows, see orb_rows; same objective).
    const std::vector<double>& ds = dbg_point(w);
    bool contains = true;
    for (Index j = 0; j < p_.num_cols() && contains; ++j) {
      contains = ds[j] >= w.lb[j] - 1e-6 && ds[j] <= w.ub[j] + 1e-6;
    }
    if (contains) {
      log_.log(0, "DEBUG-SOL: MILP_INT_CLOSE closes node %lld holding the optimum (objective %.10g): LP obj %.10g,"
               " Lagrangian %.10g, safe bound %.10g, cutoff %.10g\n", node_id, p_.objective(debug_sol_),
               obj + p_.offset, lp.safe_value() + p_.offset, sb + p_.offset, co + p_.offset);
    }
  }
  return true;
}

Index Search::rounding_column(const Worker& w, const std::vector<double>& x) const {
  Index best = -1;
  double best_score = 0.0;
  // MILP_QUAD_INT_SLACK: also the columns' coefficients in the quadratic rows and the products at x.
  std::vector<double> weight;
  if (fold_) {
    weight.assign(static_cast<size_t>(p_.num_cols()), 0.0);
    fold_->raise_weights(x, weight);
  }
  for (Index k = 0; k < p_.num_cols(); ++k) {
    if (!p_.is_int[k] || !(x[k] > w.lb[k] && x[k] < w.ub[k])) continue;
    const double d = std::abs(x[k] - std::round(x[k]));
    if (d == 0.0) continue;
    // MILP_INT_SLACK=3 (T-0172): a value a few ulps off its integer is integral as far as the LP can tell; its
    // rounding moves its rows by no more than their rounding error. Branching on it splits nothing, and the child
    // that excludes its value by an ulp can come out LP infeasible: in 053bf70's refusal of scaled near_parallel
    // 1430002 #4290 presolved, x = 20964300 + 3.7e-9 times 2e5 outscored the binary 6e-7 off that broke its row,
    // and the child x <= 20964300 was LP infeasible.
    if (int_slack_ >= 3 && d <= 4.0 * std::numeric_limits<double>::epsilon() * std::abs(x[k])) continue;
    double a = std::abs(p_.cost[k]);
    for (Index q = p_.A.begin(k); q < p_.A.end(k); ++q) a = std::max(a, std::abs(p_.A.value[q]));
    if (fold_) a = std::max(a, weight[static_cast<size_t>(k)]);
    const double score = d * std::max(a, 1.0);
    if (score > best_score) best_score = score, best = k;
  }
  return best;
}

Index Search::broken_row_column(const Worker& w, const std::vector<double>& x) const {
  if (!accept_rounded_) return -1;
  std::vector<double> miss;
  if (!(p_.max_row_miss(x, slack_k_, kFeasTol, &miss) > kFeasTol)) return -1;
  Index best = -1;
  double best_move = 0.0;
  for (Index k = 0; k < p_.num_cols(); ++k) {
    if (!p_.is_int[k] || !(x[k] > w.lb[k] && x[k] < w.ub[k])) continue;
    const double d = std::abs(x[k] - std::round(x[k]));
    if (d == 0.0) continue;
    for (Index q = p_.A.begin(k); q < p_.A.end(k); ++q) {
      if (!(miss[static_cast<size_t>(p_.A.index[q])] > kFeasTol)) continue;
      const double mv = std::abs(p_.A.value[q] * d);
      if (mv > best_move) best_move = mv, best = k;
    }
  }
  return best;
}

Index Search::round_miss_column(const Worker& w, const double* x) const {
  const Index n = p_.num_cols();
  const double itol = params_.tol.integrality;
  std::vector<Index> cand;
  std::vector<double> to;  // each candidate's integer: its rounding, or the node bound it lies past
  for (Index k = 0; k < n; ++k) {
    if (!p_.is_int[k]) continue;
    // Inside the node's bounds: the nearest integer. Past a bound (within the LP's tolerance): that bound, an integer.
    const double t = x[k] < w.lb[k] ? w.lb[k] : x[k] > w.ub[k] ? w.ub[k] : std::round(x[k]);
    const double d = std::abs(x[k] - t);
    if (d == 0.0 || d > itol) continue;  // integral, or a fractional candidate already
    if (d <= 4.0 * std::numeric_limits<double>::epsilon() * std::abs(x[k])) continue;  // as rounding_column
    cand.push_back(k);
    to.push_back(t);
  }
  if (cand.empty()) return -1;
  // Each row's move with every such integer rounded; nothing more unless one moves by more than kFeasTol.
  const Index m = p_.num_rows();
  std::vector<double> move(static_cast<size_t>(m), 0.0);
  bool far = false;
  for (size_t c = 0; c < cand.size(); ++c) {
    const Index k = cand[c];
    const double d = to[c] - x[k];
    for (Index q = p_.A.begin(k); q < p_.A.end(k); ++q) {
      double& mv = move[static_cast<size_t>(p_.A.index[q])];
      mv += p_.A.value[q] * d;
      far = far || std::abs(mv) > kFeasTol;
    }
  }
  if (!far) return -1;
  std::vector<double> act(static_cast<size_t>(m), 0.0);
  for (Index k = 0; k < n; ++k) {
    if (x[k] == 0.0) continue;
    for (Index q = p_.A.begin(k); q < p_.A.end(k); ++q) act[static_cast<size_t>(p_.A.index[q])] += p_.A.value[q] * x[k];
  }
  // The broken rows, each charged to its column with the largest move.
  std::vector<char> broken(static_cast<size_t>(m), 0);
  bool any = false;
  for (Index i = 0; i < m; ++i) {
    const size_t s = static_cast<size_t>(i);
    if (std::abs(move[s]) <= kFeasTol) continue;
    const double a = act[s] + move[s];
    const double miss = std::max(p_.row_lb[s] - a, a - p_.row_ub[s]);
    if (miss > kFeasTol) broken[s] = 1, any = true;
  }
  if (!any) return -1;
  Index best = -1;
  double best_move = 0.0;
  for (size_t c = 0; c < cand.size(); ++c) {
    const Index k = cand[c];
    const double d = to[c] - x[k];
    for (Index q = p_.A.begin(k); q < p_.A.end(k); ++q) {
      if (!broken[static_cast<size_t>(p_.A.index[q])]) continue;
      const double mv = std::abs(p_.A.value[q] * d);
      if (mv > best_move) best_move = mv, best = k;
    }
  }
  return best;
}

int Search::split_children(Worker& w, Node& node, Node* children, Index j, double v, double bound) {
  Node down, up;
  for (Node* c : {&down, &up}) {
    c->bound = bound;
    c->estimate = bound;
    c->depth = node.depth + 1;
    c->parent = node.id;
    c->id = next_node_id(w);
    c->branch_var = -1;  // no pseudocost update
    c->sym = nullptr;    // the trivial group is always valid
  }
  const PathRef base = branch_segment(w, node, false);
  set_child_change(down, base, {j, w.lb[j], std::floor(v)}, nullptr);
  set_child_change(up, base, {j, std::ceil(v), w.ub[j]}, nullptr);
  children[0] = std::move(down);
  children[1] = std::move(up);
  return 2;
}

int Search::exact_refused_close(const Node& node, double bound) {
  const long long k = ++g_accept_exact_nodes;
  {
    std::lock_guard<std::mutex> lk(stop_mu_);
    lost_bound_ = std::min(lost_bound_, bound);
  }
  log_.log(k <= 10 ? 2 : 3,
           "  node %lld: integral LP point refused by the rows' exact miss, taken by their rounding allowance: subtree "
           "given up at bound %.10g (MILP_ACCEPT_EXACT)\n",
           node.id, p_.display_sense * (bound + p_.offset));
  return 0;
}

bool Search::exact_refused_gives_up(Worker& w, const Node& node) {
  static const long long budget = [] {
    const char* v = std::getenv("MILP_ACCEPT_EXACT_SPLITS");
    return v ? std::atoll(v) : 100LL;
  }();
  if (w.exact_split_id == node.id) return false;
  if (w.exact_splits >= budget) return true;
  ++w.exact_splits;
  w.exact_split_id = node.id;
  ++g_accept_exact_splits;
  return false;
}

int Search::unsolved_branch(Worker& w, Node& node, Node* children) {
  ++lp_unsolved_;
  const Index n = p_.num_cols();
  // A fresh LP over the model rows only (cuts are redundant for validity), cold, no perturbation.
  DualSimplex fresh;
  fresh.load(p_.A, p_.cost, w.lb, w.ub, p_.row_lb, p_.row_ub);
  fresh.set_safe_strict(!p_.bilinear.empty());
  fresh.set_integer_columns(p_.is_int);
  fresh.set_objective_offset(p_.offset);
  set_closing_margin(fresh);
  LpOptions o;
  o.tol = params_.tol;
  o.perturb = false;
  o.objective_cutoff = cutoff(w);
  o.time_limit = params_.time_limit - timer_.elapsed();
  const long long it0 = fresh.iterations();
  // MILP_NODE_LP_CAP: capped as the node's own LPs; stopped at the cap, it is the split below (no LP point).
  const LpStatus st = node_solve(w, fresh, o);
  lp_iters_ += fresh.iterations() - it0;
  w.lp_no_bound = false;  // this LP's from here on, also where it fails after one that ended in the band
  if (st == LpStatus::Infeasible && fresh.farkas_within_tol()) DualSimplex::count_farkas_tol_node();
  if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) return 0;
  // A ray proven over the model rows (T-0736); they leave out a nonlinear model's cuts, so there it says nothing.
  if (st == LpStatus::Unbounded && DualSimplex::ray_verify_enabled() && !p_.nonlinear()) {
    const int nc = unbounded_lp(w, node, children);
    if (nc >= 0) return nc;
  }
  double bound = node.bound;
  Index j = -1;
  double v = 0.0;
  bool unsafe = false;
  if (opts_.answer_exact && all_integers_fixed(w)) {
    // Every integer fixed: by the exact distances to the rows' sides, from the LP's point or else the bounds nearest 0.
    std::vector<double> x(static_cast<size_t>(n));
    for (Index k = 0; k < n; ++k) x[static_cast<size_t>(k)] = std::min(std::max(0.0, w.lb[k]), w.ub[k]);
    if (st == LpStatus::Optimal) bound = std::max(bound, lp_bound(fresh, &unsafe, node.id)), x = fresh.col_values();
    if (bound < cutoff(w)) exact_leaf(w, node, x, bound);
    return 0;
  }
  bool short_by_margin = false;  // MILP_SAFE_CONTOBJ: an integral point, its safe bound short by the margin (counted)
  if (st == LpStatus::Optimal) {
    bound = std::max(bound, lp_bound(fresh, &unsafe, node.id));
    w.lp_no_bound = fresh.no_bound();
    if (bound >= cutoff(w)) return 0;
    const std::vector<double> x = fresh.col_values();
    double best = 0.0;
    for (Index k = 0; k < n; ++k) {
      if (!p_.is_int[k]) continue;
      const double f = x[k] - std::floor(x[k]);
      const double score = std::min(f, 1.0 - f);
      if (score > params_.tol.integrality && score > best) best = score, j = k, v = x[k];
    }
    if (j < 0) {
      std::vector<double> sol(x.begin(), x.end());
      // Integral: the subtree's optimum is this point if it is feasible at the LP's objective (and the LP's
      // optimality is confirmed by its safe bound; else the domain split below).
      bool moved = false, refused = false, exact_refused = false;
      if (integral_point_closes(w, sol, bound, nullptr, &moved, &refused, nullptr, &exact_refused) &&
          (!unsafe || bound >= cutoff(w)))
        return 0;
      if (!p_.implications.empty()) {
        const Index z = violated_implication(w, x.data());
        if (z >= 0) return implication_branch(w, node, children, z, bound);
      }
      if (!p_.bilinear.empty()) {
        const int nc = spatial_branch(w, node, children, x.data(), bound, false);
        if (nc > 0) return nc;
      }
      // MILP_INT_CLOSE: closed as pruned when the safe bound falls short only by its rounding term (T-0197).
      if (unsafe && integral_lp_closes(w, fresh, fresh.range_rejected() || fresh.no_bound(), sol, node.id)) return 0;
      // MILP_ACCEPT_EXACT (T-0663): given up once the worker's splits are spent (see exact_refused_gives_up).
      if (exact_refused && exact_refused_gives_up(w, node)) return exact_refused_close(node, bound);
      // The LP's value needs integers off by their tolerance: branch on the one whose rounding moves the most
      // (both children exclude its value here; without such a column, the domain split below). MILP_INT_SLACK: the
      // same for a point refused because its rounded integers break the model.
      if (moved || refused) {
        if (refused) j = broken_row_column(w, sol);
        if (j < 0) j = rounding_column(w, sol);
        if (j >= 0) v = x[j], slack_branches_ += refused;
        if (j < 0 && refused && (j = fold_split(w, sol)) >= 0) v = split_at(w, j, sol), ++slack_branches_;
      }
      short_by_margin = unsafe && fresh.safe_closing() && !obj_integral_;
    }
  }
  // MILP_QUAD_INT_SLACK: every product with an integer factor fixed (int_factor_fixed). Then no split of a factor
  // tightens anything: an unfixed integer column is split below, and with every integer fixed the subtree is the folded
  // problem, which holds no products, and the leaf below solves it exactly (solve_fixed_folded). quadint's
  // prod:86413:79: beside x0 = 1, whose folded row reads 0 = 0.01, x4 within +-1e16 was split for ever (4 million
  // nodes in 20 s, the bound at -1e16). Likewise where the products without McCormick rows all have one fixed
  // (rowless_products_fixed).
  const bool folded_leaf = j < 0 && fold_ &&
                           (std::all_of(p_.bilinear.begin(), p_.bilinear.end(),
                                        [&](const Bilinear& b) { return int_factor_fixed(w, b); }) ||
                            rowless_products_fixed(w));
  if (folded_leaf) ++fold_leaves_;
  if (j < 0 && !p_.bilinear.empty() && !folded_leaf) {
    // No LP point to go by: split the widest domain among the products' factors.
    const int nc = spatial_branch(w, node, children, nullptr, bound, true);
    if (nc > 0) return nc;
  }
  if (j < 0) {
    // Split the largest domain of an unfixed integer column.
    double width = 0.0;
    for (Index k = 0; k < n; ++k) {
      if (!p_.is_int[k] || w.ub[k] - w.lb[k] < 0.5) continue;
      const double d = std::min(w.ub[k] - w.lb[k], 1e9);
      if (d > width) width = d, j = k;
    }
    if (j >= 0 && short_by_margin) ++g_contobj_splits;
    if (j < 0) {
      // All integers fixed: the subtree is the LP over the continuous columns. Re-solve it from scratch
      // at a tightened primal tolerance (its point then passes the model check with margin), then at
      // the default one (whose infeasibility / cutoff verdict prunes like any node LP's).
      // MILP_NODE_LP_CAP: no repair stop here (a node that none of these LPs settles is dropped).
      const RepairStop no_repair_stop(-1, true);
      std::vector<double> pt;
      double relaxed = -kInf;  // the objective of an optimal LP over the tangent cuts: a bound for the subtree
      // MILP_FIXED_LP_SAFE: an LP's optimum closes the leaf only where the LP proved it. `unproven`: a point was
      // refused so (it stays the incumbent if it was taken); `safe`: the best bound these LPs proved.
      const bool linear = p_.quad_rows.empty() && p_.bilinear.empty();
      double safe = -kInf, proven = kInf, refined = -kInf;
      // MILP_SAFE_CONTOBJ without MILP_FIXED_LP_SAFE only counts the leaves that close without a proof: the LP has the
      // margin, so its range repair aims at it, but its optimum closes the leaf as before.
      const bool count_only = !fixed_lp_safe_ && linear && contobj();
      double counted = kInf;
      double* const ask = fixed_lp_safe_ && linear ? &proven : count_only ? &counted : nullptr;
      double* const ask_refined = ask && !count_only && fixed_lp_point_ ? &refined : nullptr;
      bool unproven = false;
      auto proves = [&](double z) {
        if (count_only && !fixed_lp_proves(w, z, std::max(bound, counted))) ++g_contobj_leaves;
        if (!ask || count_only) return true;
        if (!unproven) ++g_fixed_safe_leaves;
        double held = std::max(bound, proven);
        bool closes = fixed_lp_proves(w, z, held);
        if (!closes && fixed_lp_point_) {
          // MILP_FIXED_LP_POINT: the better of the two bounds, then the point's own objective.
          const bool better = refined > held;
          held = std::max(held, refined);
          proven = std::max(proven, refined);
          closes = fixed_lp_proves(w, z, held);
          if (!closes) {
            const double own = own_objective(pt);
            closes = std::isfinite(own) && fixed_lp_proves(w, own, held);
            if (closes) {
              // The incumbent takes the value the leaf closed on: the final bound is the incumbent's value, which must
              // not lie above what was proven (prod2 7299 #1781: the point at -28, its plain sum -24). Where it does
              // not take it, z stays, and the final bound is what was proven.
              ++g_fixed_safe_point;
              try_incumbent(w, pt, "LP", true);
              if (incumbent(w) <= own) z = own;
            }
          }
          if (closes && better) ++g_fixed_safe_refined;
        }
        if (closes) {
          if (unproven) ++g_fixed_safe_second;
          // Closed within the gap tolerance but below what pruning allows: OPTIMAL stands, and the final bound is
          // what was proven, not the point (T-0693's ratio #4999: -57 printed, -57.00097656 proven and the optimum).
          if (held < std::min(cutoff(w), prune_threshold(z))) {
            std::lock_guard<std::mutex> lk(stop_mu_);
            lost_bound_ = std::min(lost_bound_, held);
          }
          return true;
        }
        safe = std::max(safe, proven);
        unproven = true;
        return false;
      };
      for (const double tol : {1e-9, params_.tol.primal_feas}) {
        const LpStatus s2 =
            solve_fixed_ints(w.lb, w.lb, w.ub, tol, cutoff(w), pt, -1.0, 0.0, nullptr, false, ask, ask_refined);
        if (s2 == LpStatus::Optimal && !p_.quad_rows.empty()) relaxed = std::max(relaxed, p_.objective(pt) - p_.offset);
        std::vector<double> chk;
        double chk_obj;
        // MILP_OA_EXACT: pt's objective is the tangents' value, its own one is f(pt). The leaf closes on the point where
        // the two agree as integral_point_closes asks, else `relaxed` is what is known of it.
        auto attained = [&] {
          std::vector<double> t = pt;
          if (!p_.set_epigraph(t)) return true;
          const double z = p_.objective(t);
          return z <= p_.objective(pt) + 1e-6 * std::max(1.0, std::abs(z));
        };
        if (s2 == LpStatus::Optimal && point_violation(pt) <= kFeasTol &&
            (try_incumbent(w, pt, "LP") || verified_point(pt, chk, &chk_obj)) && proves(p_.objective(pt) - p_.offset) &&
            attained()) {
          ++fixed_recovered_;
          return 0;
        }
        // After a refused point the LP stands on that point's cutoff: CutoffReached is confirmed by its Lagrangian
        // bound, an infeasibility proof contradicts the point.
        if (tol == params_.tol.primal_feas &&
            ((s2 == LpStatus::Infeasible && !unproven) || s2 == LpStatus::CutoffReached)) {
          if (unproven) ++g_fixed_safe_second;
          ++fixed_recovered_;
          return 0;
        }
      }
      // Quadratic rows whose point neither the tangents nor the conic method made feasible: the LP over the tangent
      // cuts relaxes the subtree (portqc_hard_1, deterministic mode: node 1927's conic solve failed at 8e-6, the node
      // was dropped with its weaker node bound and the result NUMERIC). Pruned if that bound reaches the cutoff.
      if (relaxed >= cutoff(w)) {
        ++fixed_recovered_;
        return 0;
      }
      // MILP_INT_CLOSE_EXACT (T-0112): the same LP over the model's own column bounds and without the cutoff, as
      // verified_point repairs a point, relaxes the subtree (the node's bounds only narrow the continuous columns).
      // Its point is offered, and its objective bounds every point of the subtree: pruned if it reaches the cutoff.
      // intclose4 (T-0107's tight_row 1077003/11631): with every integer fixed, the node's exactly integral point
      // was the subtree's optimum and the incumbent, so the LP above stood on its cutoff and failed numerically at
      // both tolerances; the node was dropped and the result NUMERIC. Linear models only.
      static const bool exact = knob("MILP_INT_CLOSE_EXACT", 1) > 0;
      if (exact && linear && !unproven) {
        for (const double tol : {1e-9, 1e-7}) {
          if (solve_fixed_ints(w.lb, p_.col_lb, p_.col_ub, tol, kInf, pt, -1.0, 0.0, nullptr, false, ask, ask_refined) !=
                  LpStatus::Optimal ||
              (accept_rounded_ ? point_violation(pt) : p_.max_violation(pt)) > kFeasTol) {
            continue;
          }
          try_incumbent(w, pt, "LP");
          const double z = p_.objective(pt) - p_.offset;
          if (z >= cutoff(w) && proves(z)) {
            ++fixed_recovered_;
            log_.log(2, "  node %lld: LP failed with all integers fixed; the LP over the model's bounds prunes it\n",
                     node.id);
            return 0;
          }
          break;
        }
      }
      // MILP_FARKAS_TOL_VERIFY_EXACT=2 (T-0575, off; with MILP_FARKAS_TOL_VERIFY): the band decides the leaf. The LP
      // over the continuous columns with every row and every continuous column's model bound relaxed by 1e-6 (the
      // band; the model's bounds as above, a relaxation of the leaf's), at 1e-9. Infeasible or at the cutoff: the
      // subtree holds no point within the band that improves on the incumbent, and is closed. A point: offered as
      // above, closed if it reaches the cutoff; otherwise its objective bounds every point of the subtree within the
      // band, and the subtree is given up with that bound. T-0571: near_parallel 1430005 #8875 (x86-64), 256 leaves
      // whose widened rays are refused exactly too, all with an infeasible band LP.
      if (DualSimplex::farkas_tol_verify_exact_mode() >= 2 && DualSimplex::farkas_tol_verify_enabled() && linear &&
          !unproven) {
        constexpr double kBand = 1e-6;
        std::vector<double> blb = p_.col_lb, bub = p_.col_ub;
        for (Index k = 0; k < n; ++k) {
          if (p_.is_int[k]) continue;  // fixed at the leaf's values by solve_fixed_ints
          if (is_finite(blb[k])) blb[k] -= kBand;
          if (is_finite(bub[k])) bub[k] += kBand;
        }
        ++band_leaves_;
        const LpStatus sb =
            solve_fixed_ints(w.lb, blb, bub, 1e-9, cutoff(w), pt, -1.0, kBand, nullptr, false, ask, ask_refined);
        if (sb == LpStatus::Infeasible || sb == LpStatus::CutoffReached) {
          ++band_closed_;
          ++fixed_recovered_;
          log_.log(2, "  node %lld: LP failed with all integers fixed; the band LP prunes it (%s)\n", node.id,
                   to_string(sb));
          return 0;
        }
        if (sb == LpStatus::Optimal) {
          if (p_.max_violation(pt) <= kFeasTol) try_incumbent(w, pt, "LP");
          const double z = p_.objective(pt) - p_.offset;
          if (z >= cutoff(w) && proves(z)) {
            ++band_closed_;
            ++fixed_recovered_;
            log_.log(2, "  node %lld: LP failed with all integers fixed; the band LP's optimum prunes it\n", node.id);
            return 0;
          }
          relaxed = std::max(relaxed, std::min(z, proven));  // proven: kInf without MILP_FIXED_LP_SAFE
        }
      }
      // MILP_QUAD_INT_SLACK: no LP settled the leaf (its folded LP unbounded, or its proof refused): split a product's
      // continuous factor, as without the folded leaf, rather than give the subtree up. quadint's prod:86411:164: x0 = 1
      // beside x4 in [0, 1e16], the folded rows -3 x4 = 4 and = 0.001; no Farkas proof holds over a domain of 1e16 (the
      // reduced cost's rounding times the bound), and the leaf was dropped: NUMERIC for INFEASIBLE.
      if (fold_ && !p_.bilinear.empty()) {
        const int nc = spatial_branch(w, node, children, nullptr, bound, true, kFeasTol, false, true);
        if (nc > 0) {
          ++fold_leaf_splits_;
          return nc;
        }
      }
      numerical_ = true;
      if (unproven) {
        // MILP_FIXED_LP_SAFE: a point, and no LP that proves it the subtree's optimum: the subtree is given up at what
        // was proven.
        const double left = std::max({bound, relaxed, safe});
        const long long k = ++g_fixed_safe_refused;
        {
          std::lock_guard<std::mutex> lk(stop_mu_);
          lost_bound_ = std::min(lost_bound_, left);
        }
        log_.log(k <= 10 ? 1 : 3,
                 "  node %lld: the LP with all integers fixed proves %.10g only: given up at that bound "
                 "(MILP_FIXED_LP_SAFE)\n", node.id, p_.display_sense * (left + p_.offset));
        return 0;
      }
      // The LP over the continuous columns is unsolvable: give the subtree up.
      std::lock_guard<std::mutex> lk(stop_mu_);
      lost_bound_ = std::min(lost_bound_, std::max(bound, relaxed));
      log_.log(1, "  node %lld: LP failed with all integers fixed, dropped\n", node.id);
      return 0;
    }
    const double lo = std::max(w.lb[j], -1e9), hi = std::min(w.ub[j], lo + 2e9);
    v = std::floor(0.5 * (lo + hi)) + 0.5;
  }
  return split_children(w, node, children, j, v, bound);
}

Index Search::violated_implication(const Worker& w, const double* x) const {
  for (const Implication& im : p_.implications) {
    if (w.lb[im.z] < w.ub[im.z] && std::abs(x[im.z] - im.zval) < 0.5 && std::abs(x[im.col]) > 1e-9) return im.z;
  }
  return -1;
}

Index Search::open_implication(const Worker& w) const {
  for (const Implication& im : p_.implications) {
    if (w.lb[im.z] < w.ub[im.z] && (w.lb[im.col] < 0.0 || w.ub[im.col] > 0.0)) return im.z;
  }
  return -1;
}

int Search::spatial_rows(const Worker& w, const double* x, std::vector<Cut>& cuts) const {
  int added = 0;
  auto add = [&](std::initializer_list<std::pair<Index, double>> terms, double rhs) {
    // sum terms <= rhs, kept if x violates it clearly (relative to the row's size).
    double act = 0.0, scale = std::max(1.0, std::abs(rhs));
    for (const auto& [j, v] : terms) act += v * x[j], scale = std::max(scale, std::abs(v * x[j]));
    if (act <= rhs + 1e-7 * scale) return;
    Cut c;
    c.origin = "mccormick";
    // Merged per column (a square's row names its column twice).
    for (const auto& [j, v] : terms) {
      const auto it = std::find(c.idx.begin(), c.idx.end(), j);
      if (it == c.idx.end()) c.idx.push_back(j), c.val.push_back(v);
      else c.val[static_cast<size_t>(it - c.idx.begin())] += v;
    }
    c.rhs = rhs;
    cuts.push_back(std::move(c));
    ++added;
  };
  // The products the point violates; with many of them, the most violated first, at most MILP_SPATIAL_ROWS (1000)
  // a round (QPLIB_8758: a million products, each round would add millions of rows to the node's LP).
  static const size_t kCap = static_cast<size_t>(knob("MILP_SPATIAL_ROWS", 1000));
  std::vector<std::pair<double, const Bilinear*>> viol;
  for (const Bilinear& b : p_.bilinear) {
    const double v = b.violation(x);
    if (v > 0.5 * kFeasTol) viol.emplace_back(v, &b);
  }
  if (viol.size() > kCap) {
    std::nth_element(viol.begin(), viol.begin() + static_cast<std::ptrdiff_t>(kCap), viol.end(),
                     [](const auto& a, const auto& c) { return a.first > c.first || (a.first == c.first && a.second < c.second); });
    viol.resize(kCap);
    std::sort(viol.begin(), viol.end(), [](const auto& a, const auto& c) { return a.second < c.second; });
  }
  for (const auto& [vv, bp] : viol) {
    const Bilinear& b = *bp;
    const double lx = w.lb[b.x], ux = w.ub[b.x], ly = w.lb[b.y], uy = w.ub[b.y];
    const bool flx = is_finite(lx), fux = is_finite(ux), fly = is_finite(ly), fuy = is_finite(uy);
    // Each row where the two bounds it needs are finite.
    if (b.x == b.y) {
      // w >= x^2: the tangent at the point; w <= the secant over [lx, ux].
      const double x0 = std::clamp(x[b.x], lx, ux);
      add({{b.w, -1.0}, {b.x, 2.0 * x0}}, x0 * x0);
      if (flx && fux) add({{b.w, 1.0}, {b.x, -(lx + ux)}}, -lx * ux);
    } else {
      if (flx && fly) add({{b.w, -1.0}, {b.x, ly}, {b.y, lx}}, lx * ly);
      if (fux && fuy) add({{b.w, -1.0}, {b.x, uy}, {b.y, ux}}, ux * uy);
      if (fux && fly) add({{b.w, 1.0}, {b.x, -ly}, {b.y, -ux}}, -ux * ly);
      if (flx && fuy) add({{b.w, 1.0}, {b.x, -uy}, {b.y, -lx}}, -lx * uy);
    }
  }
  return added;
}

bool Search::propagate_products(Worker& w) const {
  auto mul = [](double a, double b) { return a == 0.0 || b == 0.0 ? 0.0 : a * b; };
  // New bounds [lo, hi] for column j, widened by rounding errors (integers: rounded inward within the tolerance).
  // False if they miss the column's domain.
  auto tighten = [&](Index j, double lo, double hi) {
    if (std::isnan(lo) || std::isnan(hi)) return true;
    lo -= 1e-9 * std::max(1.0, std::abs(lo));
    hi += 1e-9 * std::max(1.0, std::abs(hi));
    if (p_.is_int[j]) {
      lo = std::ceil(lo - params_.tol.integrality);
      hi = std::floor(hi + params_.tol.integrality);
    }
    double& l = w.lb[j];
    double& u = w.ub[j];
    if (lo > u + kFeasTol * std::max(1.0, std::abs(u)) || hi < l - kFeasTol * std::max(1.0, std::abs(l))) return false;
    bool changed = false;
    if (lo > l && lo <= u) l = lo, changed = true;
    if (hi < u && hi >= l) u = hi, changed = true;
    if (changed) w.changed.push_back(j);
    return true;
  };
  // x in [wl, wu] / [dl, du] where the divisor's interval excludes 0.
  auto quotient = [&](Index j, double wl, double wu, double dl, double du) {
    if (!(dl > 0.0) && !(du < 0.0)) return true;
    auto div = [](double a, double b) { return a == 0.0 ? 0.0 : std::isinf(b) ? 0.0 : a / b; };
    const double c[4] = {div(wl, dl), div(wl, du), div(wu, dl), div(wu, du)};
    return tighten(j, *std::min_element(c, c + 4), *std::max_element(c, c + 4));
  };
  for (int pass = 0; pass < 2; ++pass) {
    for (const Bilinear& b : p_.bilinear) {
      const double lx = w.lb[b.x], ux = w.ub[b.x], ly = w.lb[b.y], uy = w.ub[b.y];
      // The product from its factors.
      double lo, hi;
      if (b.x == b.y) {
        lo = lx <= 0.0 && ux >= 0.0 ? 0.0 : std::min(mul(lx, lx), mul(ux, ux));
        hi = std::max(mul(lx, lx), mul(ux, ux));
      } else {
        lo = std::min({mul(lx, ly), mul(lx, uy), mul(ux, ly), mul(ux, uy)});
        hi = std::max({mul(lx, ly), mul(lx, uy), mul(ux, ly), mul(ux, uy)});
      }
      if (!tighten(b.w, lo, hi)) return false;
      // The factors from the product (MILP_SPATIAL_FBBT=0: off).
      static const bool reverse = knob("MILP_SPATIAL_FBBT", 1) > 0;
      if (!reverse) continue;
      const double wl = w.lb[b.w], wu = w.ub[b.w];
      if (b.x == b.y) {
        if (wu < 0.0 && wu < -kFeasTol) return false;
        if (is_finite(wu)) {
          const double r = std::sqrt(std::max(wu, 0.0));
          if (!tighten(b.x, -r, r)) return false;
        }
        if (wl > 0.0) {
          const double r = std::sqrt(wl);
          if (w.lb[b.x] >= 0.0 && !tighten(b.x, r, kInf)) return false;
          if (w.ub[b.x] <= 0.0 && !tighten(b.x, -kInf, -r)) return false;
        }
      } else {
        if (!quotient(b.x, wl, wu, w.lb[b.y], w.ub[b.y])) return false;
        if (!quotient(b.y, wl, wu, w.lb[b.x], w.ub[b.x])) return false;
      }
    }
  }
  return true;
}

bool Search::spatial_complete(Worker& w, const double* x) {
  std::vector<double> lb = w.lb, ub = w.ub, pt(x, x + p_.num_cols()), out;
  for (const Bilinear& b : p_.bilinear) {
    for (const Index c : {b.x, b.y}) {
      double v = std::clamp(pt[c], lb[c], ub[c]);
      if (p_.is_int[c]) v = std::round(v);
      lb[c] = ub[c] = pt[c] = v;
    }
  }
  for (const Bilinear& b : p_.bilinear) {
    const double v = lb[b.x] * lb[b.y];
    if (!std::isfinite(v)) return false;
    lb[b.w] = ub[b.w] = pt[b.w] = v;
  }
  if (solve_fixed_ints(pt, lb, ub, 1e-9, kInf, out) != LpStatus::Optimal) return false;
  return point_violation(out) <= kFeasTol && try_incumbent(w, out, "products");
}

int Search::spatial_branch(Worker& w, Node& node, Node* children, const double* x, double bound, bool any,
                           double min_viol, bool by_objective, bool fixed_too) {
  // The column: of the most violated product, the factor whose domain is widest relative to its root domain.
  auto width = [&](Index j) {
    const double d = w.ub[j] - w.lb[j];
    if (!is_finite(d)) return 1e30;  // a domain without an end comes first: no McCormick rows until it has both
    if (p_.is_int[j] ? d < 0.5 : d <= 1e-9 * std::max(1.0, std::max(std::abs(w.lb[j]), std::abs(w.ub[j])))) return 0.0;
    const double root = p_.col_ub[j] - p_.col_lb[j];
    return is_finite(root) && root > 0.0 ? d / root : 1.0;
  };
  Index j = -1;
  double best = 0.0, best_w = 0.0;
  auto objective_error = [&](const Bilinear& b) {
    const double prod = (b.x_int ? std::round(x[b.x]) : x[b.x]) * (b.y_int ? std::round(x[b.y]) : x[b.y]);
    const double e = std::abs(p_.cost[b.w]) * std::abs(x[b.w] - prod);
    return std::isfinite(e) ? e : kInf;
  };
  for (const Bilinear& b : p_.bilinear) {
    // MILP_QUAD_INT_SLACK: linear here. Left out of the splits without an LP point (any) too: quadint's mixed:86414:2,
    // x0 fixed beside x4 free, x4 split for ever as the widest domain.
    if (fold_ && !fixed_too && int_factor_fixed(w, b)) continue;
    const double viol = any ? 1.0 : by_objective ? objective_error(b) : b.violation(x);
    if (!any && viol <= min_viol) continue;
    // MILP_QUAD_INT_SLACK: of a product with an integer factor not yet fixed, that factor is split, not the continuous
    // one. Its splits end (with the factor fixed the product is linear, and the folded rows and leaf judge it exactly),
    // where a free continuous factor comes first by width for ever (quadint's prod:86412:63: x3 free beside x1 in
    // [0, 3], the bound held at -26250.6 for the optimum -27.5).
    const bool int_first = fold_ && ((b.x_int && width(b.x) > 0.0) || (b.y_int && width(b.y) > 0.0));
    for (const Index c : {b.x, b.y}) {
      if (int_first && !(c == b.x ? b.x_int : b.y_int)) continue;
      const double wd = width(c);
      if (wd <= 0.0) continue;
      if (viol > best * (1.0 + 1e-9) || (viol >= best * (1.0 - 1e-9) && wd > best_w)) best = viol, best_w = wd, j = c;
    }
  }
  if (j < 0) return 0;
  // The point: three parts the LP value, one part the middle, kept away from the ends. A domain without an end is
  // cut beyond the LP value (by max(1, |value|)), so one child is bounded on that side and holds the value, and
  // the other one excludes it.
  const double l = w.lb[j], u = w.ub[j], mid = 0.5 * (l + u);
  double v;
  if (is_finite(l) && is_finite(u)) {
    v = x && !any ? 0.75 * std::clamp(x[j], l, u) + 0.25 * mid : mid;
    v = std::clamp(v, l + 0.1 * (u - l), u - 0.1 * (u - l));
  } else {
    const double at = x && !any ? x[j] : is_finite(l) ? l : is_finite(u) ? u : 0.0;
    const double step = std::max(1.0, std::abs(at));
    v = !is_finite(u) ? std::max(at, is_finite(l) ? l : at) + step : std::min(at, u) - step;
  }
  double down_ub = v, up_lb = v;
  if (p_.is_int[j]) {
    down_ub = std::floor(v);
    if (is_finite(u)) down_ub = std::min(down_ub, u - 1.0);
    if (is_finite(l)) down_ub = std::max(down_ub, l);
    up_lb = down_ub + 1.0;
  }
  ++spatial_branches_;
  Node down, up;
  for (Node* c : {&down, &up}) {
    c->bound = bound;
    c->estimate = bound;
    c->parent_obj = bound;
    c->depth = node.depth + 1;
    c->parent = node.id;
    c->id = next_node_id(w);
    c->branch_var = -1;  // no pseudocost update
    c->sym = nullptr;
  }
  const PathRef base = branch_segment(w, node, false);
  set_child_change(down, base, {j, l, down_ub}, nullptr);
  set_child_change(up, base, {j, up_lb, u}, nullptr);
  children[0] = std::move(down);
  children[1] = std::move(up);
  count_outcome(8, node.depth);
  return 2;
}

int Search::unbounded_lp(Worker& w, Node& node, Node* children) {
  if (!p_.implications.empty()) {
    // The LP ignores the implications (their columns are free there), so an unbounded LP says nothing
    // about the problem: branch on an open implication; with all of them decided, the subproblem is a
    // plain MILP, unbounded if it has a feasible point.
    const Index z = open_implication(w);
    if (z >= 0) return implication_branch(w, node, children, z, node.bound);
    return unbounded_leaf(w, node);
  }
  if (!p_.bilinear.empty()) {
    // The LP has no McCormick rows for a product whose factor has no finite bounds, so its ray says nothing about
    // the problem: split such a factor's domain (the bounded child gets the rows).
    // MILP_QUAD_INT_SLACK: where those products all have an integer factor fixed, no split of a factor gives them rows
    // (they are left out of the splits): settled as below, not by halving the factors of products that have them.
    if (fold_ && rowless_products_fixed(w)) return unsolved_branch(w, node, children);
    const int nc = spatial_branch(w, node, children, nullptr, node.bound, true);
    if (nc > 0) return nc;
    // MILP_QUAD_INT_SLACK: the products with an integer factor fixed are linear here and left out of the splits, but the
    // LP still lacks their McCormick rows where the other factor has no finite bounds, so the ray says nothing either.
    // The node is settled as one without an LP point: an unfixed integer split, or the leaf solved folded.
    if (fold_ &&
        std::any_of(p_.bilinear.begin(), p_.bilinear.end(), [&](const Bilinear& b) { return int_factor_fixed(w, b); })) {
      return unsolved_branch(w, node, children);
    }
    // Every factor bounded and the LP still unbounded: the ray is in the linear part.
  }
  if (node.id == 0) {
    // MILP_ROOT_UNBD_FEAS (T-0170; on by default since T-0230, =0 the old path): settle the status before answering.
    // Without it the answer is UNBOUNDED only when a helper's point (FJ, local MIP) arrived before this LP's ray,
    // INF_OR_UNBD otherwise (a quarter of the 1-thread runs of t0147_conflict10458_unbounded.mps).
    static const bool unbd_feas = knob("MILP_ROOT_UNBD_FEAS", 1) > 0;
    if (unbd_feas && !is_finite(incumbent_.load())) root_unbounded_point(w);
    root_unbounded_ = true;
    stop_ = true;
    return 0;
  }
  // MILP_LP_RAY_VERIFY (T-0736): the root's ray was refused and the root branched without its LP (no LP above this node
  // has an optimum: the node has no bound); the ray is proven here. A MILP's node with such a ray and a feasible point
  // is unbounded (rational data), so the search ends as for a root's ray.
  if (DualSimplex::ray_verify_enabled() && !p_.nonlinear() && !is_finite(node.bound)) return unbounded_leaf(w, node);
  return -1;
}

int Search::unbounded_leaf(Worker& w, Node& node) {
  MipProblem q = p_;
  std::fill(q.cost.begin(), q.cost.end(), 0.0);
  SubMipLimits lim = sub_limits();
  SubMipStats stats;
  lim.stats = &stats;
  lim.node_limit = 100000;
  lim.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());
  lim.min_fixed_fraction = 0.0;
  lim.stop = opts_.stop_flag;
  if (params_.deterministic) lim.iteration_limit = 10000000;
  std::vector<double> sol;
  if (solve_sub_mip(q, w.lb, w.ub, kInf, lim, sol) && p_.max_violation(sol) <= kFeasTol) {
    log_.log(2, "  node %lld: unbounded LP with a feasible point: the problem is unbounded\n", node.id);
    try_incumbent(w, sol, "unbounded");
    root_unbounded_ = true;
    stop_ = true;
    return 0;
  }
  if (stats.exhausted) return 0;  // infeasible subproblem
  // Undecided (limits): the subtree is lost.
  std::lock_guard<std::mutex> lk(stop_mu_);
  lost_bound_ = -kInf;
  numerical_ = true;
  log_.log(1, "  node %lld: unbounded LP, feasibility not decided; subtree dropped\n", node.id);
  return 0;
}

bool Search::point_for_ray(const std::vector<double>& lb, const std::vector<double>& ub, std::vector<double>& x,
                           const char* why) {
  MipProblem q = p_;
  std::fill(q.cost.begin(), q.cost.end(), 0.0);
  SubMipLimits lim = sub_limits();
  SubMipStats stats;
  lim.stats = &stats;
  lim.node_limit = 100000;
  const double rem = std::max(0.0, params_.time_limit - timer_.elapsed());
  // Opportunistic mode: at most 10 s (the answer without it, INF_OR_UNBD, is right too); deterministic mode: an LP
  // iteration budget instead of a clock cap, as unbounded_leaf.
  lim.time_limit = clock_free() ? rem : std::min(10.0, rem);
  lim.min_fixed_fraction = 0.0;
  lim.stop = opts_.stop_flag;
  if (params_.deterministic) lim.iteration_limit = 10000000;
  const double t0 = timer_.elapsed();
  const bool found = solve_sub_mip(q, lb, ub, kInf, lim, x) && p_.max_violation(x) <= kFeasTol;
  log_.log(2, "  %s: %s, %lld nodes, %.2fs\n", why,
           found ? "a feasible point" : stats.exhausted ? "no feasible point (answer stays INF_OR_UNBD)" : "undecided",
           stats.nodes, timer_.elapsed() - t0);
  return found;
}

void Search::root_unbounded_point(Worker& w) {
  std::vector<double> sol;
  if (point_for_ray(w.lb, w.ub, sol, "root LP unbounded, no point known (MILP_ROOT_UNBD_FEAS)")) {
    try_incumbent(w, sol, "unbounded");
  }
}

bool Search::endless_split(Worker& w, const Node& c) {
  const BoundChange& own = c.change;
  const Index j = own.col;  // -1: more than one change (orbital fixings), not asked
  if (c.bound > -kInf || j < 0 || !p_.is_int[j]) return false;
  // A change has the column's own bound as infinite too (set_child_change).
  const bool up = is_finite(own.lb) && !is_finite(own.ub) && !is_finite(p_.col_ub[j]);
  const bool down = is_finite(own.ub) && !is_finite(own.lb) && !is_finite(p_.col_lb[j]);
  if (!up && !down) return false;
  const double at = up ? own.lb : own.ub;
  double first = at;
  long long n = 1;
  for (const PathSeg* s = c.path.get(); s; s = s->parent()) {
    s->for_each([&](const BoundChange& b) {
      const double v = up ? b.lb : b.ub;
      if (b.col == j && is_finite(v)) ++n, first = v;
    });
  }
  if (n % kBandNodes != 0) return false;
  std::vector<double> lb = w.lb, ub = w.ub;
  const double far = at + kBandAhead * (up ? 1.0 : -1.0) * std::max(std::abs(at - first), static_cast<double>(n));
  lb[j] = up ? far : -kInf;
  ub[j] = up ? kInf : far;
  DualSimplex lp;
  lp.load(p_.A, std::vector<double>(p_.cost.size(), 0.0), lb, ub, p_.row_lb, p_.row_ub);
  LpOptions o;
  o.tol = params_.tol;
  o.time_limit = params_.time_limit - timer_.elapsed();
  const LpStatus st = node_solve(w, lp, o);
  lp_iters_ += lp.iterations();
  log_.log(2, "  node %lld: integer column %d split %lld times on its path, from %.10g to %.10g and open beyond; the LP %s "
              "%.10g (MILP_NODE_BAND_RAY)\n", c.parent, static_cast<int>(j), n, first, at,
           st == LpStatus::Optimal ? "still has a point at" : st == LpStatus::Infeasible ? "has no point at" : "does not say for", far);
  return st == LpStatus::Optimal;
}

bool Search::band_ray_node(Worker& w, const Node& node, const Node* children) {
  ++(opts_.sub_mip_heuristics ? g_node_band_nodes : g_node_band_sub);
  if (w.lp_no_bound) {
    ++band_open_;
  } else if (opts_.sub_mip_heuristics) {
    ++g_node_band_failed;
  }
  if (++band_nodes_ == 1) {
    log_.log(2, "  node %lld: %s; branched, its children without a bound (MILP_NODE_BAND_RAY=%d)\n", node.id,
             w.lp_no_bound ? "the LP is optimal without a proven bound, an open column's reduced cost lying inside the dual "
                             "tolerance"
                           : "the LP gave no bound",
             band_ray_on_ ? 1 : 0);
  }
  if (!band_ray_on_) return false;
  if (w.lp_no_bound && (endless_split(w, children[0]) || endless_split(w, children[1]))) band_deep_ = true;
  if (w.det && node.id != 0) return false;  // deterministic mode: at the round barrier
  band_ray_judge();
  return root_unbounded_.load();
}

void Search::band_ray_judge() {
  if (!band_ray_on_ || band_nodes_.load() == 0 || stop_.load() || !opts_.sub_mip_heuristics || p_.nonlinear() ||
      p_.quadratic() || !p_.implications.empty()) {
    return;
  }
  int fresh = 0;
  if (band_asked_.compare_exchange_strong(fresh, 1)) {
    const double t0 = timer_.elapsed();
    ++g_node_band_asked;
    char found[96] = "";
    const char* missed = "";
    if (const Index j = single_column_ray(p_); j >= 0) {
      std::snprintf(found, sizeof found, "column %d alone", static_cast<int>(j));
    } else {
      const ModelCone own = model_cone(p_, params_, timer_, true, opts_.stop_flag);
      if (!own.exact) lp_iters_ += own.cone.iterations;
      g_node_band_work += own.cone.work;
      if (own.unconfirmed) missed = ", one of its LP not confirmed in exact arithmetic";
      if (own.cone.verdict == RecessionResult::Verdict::Ray) {
        std::snprintf(found, sizeof found, "of the recession cone (%s, %lld iterations)",
                      own.exact ? "exact" : "its LP, confirmed exactly", own.cone.iterations);
      } else if (own.exact) {
        missed = ": the exact recession cone has none";
      }
    }
    if (*found) {
      ++g_node_band_rays;
      log_.log(1, "Branching on nodes without a bound, and the problem has an improving ray, %s: the search ends "
                  "(MILP_NODE_BAND_RAY; %lld nodes, %.2fs)\n", found, band_nodes_.load(), timer_.elapsed() - t0);
      std::vector<double> sol;
      if (!is_finite(incumbent_.load()) &&
          point_for_ray(p_.col_lb, p_.col_ub, sol, "a ray, no point known (MILP_NODE_BAND_RAY)")) {
        try_incumbent(sol, "unbounded");
      }
      band_claim_ = true;
      root_unbounded_ = true;
      stop_ = true;
      return;
    }
    log_.log(1, "Branching on nodes without a bound; no improving ray of the problem found%s (MILP_NODE_BAND_RAY; %.2fs)\n",
             missed, timer_.elapsed() - t0);
    band_asked_ = 2;
  }
  if (band_asked_.load() == 2 && band_deep_.load() && band_open_.load() >= kBandNodes && !band_stop_.exchange(true)) {
    ++g_node_band_stops;
    log_.log(1, "%lld nodes branched on whose LP is optimal without a proven bound, an integer column split again and again "
                "with no end in sight, and no ray proven: the search ends NUMERIC (MILP_NODE_BAND_RAY)\n", band_open_.load());
    stop_ = true;
  }
}

bool Search::root_cone_ray(Worker& w) {
  if (!ray_cone_enabled() || !DualSimplex::ray_verify_enabled() || !opts_.sub_mip_heuristics || p_.nonlinear() ||
      p_.quadratic() || !p_.implications.empty()) {
    return false;
  }
  LpOptions o;
  o.tol = params_.tol;
  o.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());
  o.iteration_limit = 10000 + 10 * (static_cast<long long>(p_.num_rows()) + p_.num_cols());
  o.stop = opts_.stop_flag;
  const double t0 = timer_.elapsed();
  const RecessionResult r =
      recession_ray(p_.A, p_.cost, w.lb, w.ub, p_.row_lb, p_.row_ub, o, params_.seed);
  lp_iters_ += r.iterations;
  log_.log(1, "  node 0: no claimed ray of the root LP holds; LP over the recession cone (MILP_LP_RAY_CONE; %d rows, %d "
              "cols): %s (%d LPs, %lld iterations, %.2fs)\n",
           r.rows, r.cols, to_string(r.verdict), r.rounds, r.iterations, timer_.elapsed() - t0);
  return r.verdict == RecessionResult::Verdict::Ray;
}

int Search::implication_branch(Worker& w, Node& node, Node* children, Index z, double bound) {
  ++impl_branches_;
  Node down, up;
  for (Node* c : {&down, &up}) {
    c->bound = bound;
    c->estimate = bound;
    c->parent_obj = bound;
    c->depth = node.depth + 1;
    c->parent = node.id;
    c->id = next_node_id(w);
    c->branch_var = -1;  // no pseudocost update
    c->sym = nullptr;
  }
  const PathRef base = branch_segment(w, node, false);
  set_child_change(down, base, {z, w.lb[z], std::floor(w.lb[z])}, nullptr);
  set_child_change(up, base, {z, std::floor(w.lb[z]) + 1.0, w.ub[z]}, nullptr);
  children[0] = std::move(down);
  children[1] = std::move(up);
  count_outcome(8, node.depth);
  return 2;
}

void Search::run_sub_mips(Worker& w) {
  static const bool disabled = std::getenv("MILP_NO_SUBMIP") != nullptr;
  // Local branching is opt-in (MILP_LB=1): it never ran in the tree before the selection fix,
  // and once it did, its full-size sub-MIPs cost easy instances 10-40% (gap/cflp medium) while
  // it improved nothing on the MIPLIB targets.
  static const bool no_lb = std::getenv("MILP_LB") == nullptr || std::getenv("MILP_NO_LB") ||
                            std::getenv("MILP_NO_LOCALSEARCH");
  static const bool no_mutation = std::getenv("MILP_NO_MUTATION") != nullptr;
  static const bool no_crossover = std::getenv("MILP_NO_CROSSOVER") != nullptr;
  if (disabled || !opts_.sub_mip_heuristics) return;
  const bool end_stop = !w.det && lns_end_stop();
  if (end_stop && stop_.load()) return;  // the search has ended meanwhile (MILP_LNS_END_STOP)
  // Sub-MIPs may use a share of the search's LP iterations (plus a start
  // allowance), at least kGap nodes apart: up to 15% while they keep improving
  // the incumbent, down to 6% when recent calls fail. Opportunistic mode: one
  // sub-MIP at a time across workers (two when boosted) with shared statistics.
  // Deterministic mode: each worker on its own node count, iteration share and statistics, and
  // (with async_jobs_) the sub-MIP call becomes a job that runs beside the tree search
  // (run_deterministic).
  constexpr long long kAllowance = 20000, kGap = 100;
  LnsState& st = w.det ? w.lns : lns_;
  // Deterministic mode with jobs: its previous job has not entered yet, or no free job slot was
  // given to this worker for the round (deciding and then dropping skewed the neighbourhood choice).
  if (w.det && (w.lns.pending || (async_jobs_ && !w.lns.may_start))) return;
  const long long nodes = w.det ? w.nodes : nodes_.load();
  const double searched = static_cast<double>(w.det ? w.iters_base / det_workers_ : lp_iters_.load());
  // At least kGap nodes apart, or (slow nodes: nexp, puriri at 1-7 nodes/s) kMinGap nodes and
  // kIterGap LP iterations of the search apart, so the first sub-MIPs do not wait minutes.
  static const long long kIterGap = static_cast<long long>(knob("MILP_LNS_ITER_GAP", 50000));
  constexpr long long kMinGap = 10;
  const long long since = nodes - (w.det ? w.lns.last_node : lns_last_node_.load());
  const long long iters_since = static_cast<long long>(searched) - (w.det ? w.lns.last_iters : lns_last_iters_.load());
  // MILP_DET_LNS_GAP_SCALE (opt-in): deterministic mode counts nodes and iterations per worker, so the spacing is
  // divided by the number of workers (neos-960392, 8 workers: 5 sub-MIPs in 58 s of tree, the optimal point from
  // one at 72 s; the default mode has it at 6 s).
  static const bool det_gap_scale = knob("MILP_DET_LNS_GAP_SCALE", 0) != 0;
  // Solution hunting (MILP_HUNT): the spacing divided by MILP_HUNT_LNS_GAP_DIV (4), the share times
  // MILP_HUNT_LNS_SHARE (3; below).
  const bool hunt = hunt_on_.load(std::memory_order_relaxed);
  static const long long hunt_gap_div = std::max(1LL, static_cast<long long>(knob("MILP_HUNT_LNS_GAP_DIV", 4)));
  static const double hunt_share_mult = knob("MILP_HUNT_LNS_SHARE", 3.0);
  const long long gap_div = (w.det && det_gap_scale ? std::max(1, det_workers_) : 1) * (hunt ? hunt_gap_div : 1);
  if (since < std::max<long long>(kGap / gap_div, 2) &&
      (kIterGap <= 0 || since < std::max<long long>(kMinGap / gap_div, 2) || iters_since < kIterGap / gap_div))
    return;
  const double used = static_cast<double>(w.det ? st.iters : sub_iters_.load());
  std::unique_lock<std::mutex> lk(lns_mu_, std::defer_lock);
  if (!w.det) {
    lk.lock();
    // A second concurrent sub-MIP once the search is clearly primal-limited (more tries per second).
    static const bool no_concurrent = std::getenv("MILP_NO_LNS_CONCURRENT") != nullptr;
    const int max_active = !no_concurrent && lns_.boost >= 3 && threads_ >= 3 ? 2 : 1;
    if (sub_active_ >= max_active) return;
  }
  static const double share_mult = knob("MILP_LNS_SHARE", 1.0);
  static const bool no_boost = std::getenv("MILP_NO_LNS_BOOST") != nullptr;
  if (!no_boost) {
    // Bound progress over the last doubling of the node count, relative to the gap at its start:
    // below 2% the share grows (up to 6x, at most half the search's LP iterations), above 10%
    // it returns to normal.
    const double lb = w.det ? det_lb_ : pool_->lower_bound();
    const double inc = incumbent(w);
    if (st.ref_nodes == 0) {
      st.ref_nodes = std::max<long long>(nodes, 1);
      st.ref_bound = lb;
    } else if (nodes >= 2 * st.ref_nodes && nodes - st.ref_nodes >= 1000) {
      if (is_finite(inc) && is_finite(lb) && is_finite(st.ref_bound) && inc > st.ref_bound) {
        const double progress = (lb - st.ref_bound) / (inc - st.ref_bound);
        if (progress < 0.02) st.boost = std::min(st.boost + 1, 5);
        else if (progress > 0.1) st.boost = 0;
      }
      st.ref_nodes = nodes;
      st.ref_bound = lb;
    }
  }
  const double share = std::min(0.5, share_mult * (hunt ? hunt_share_mult : 1.0) * (1.0 + st.boost) *
                       (0.06 + 0.09 * std::min(1.0, 2.0 * (st.recent_wins + 0.5) / (st.recent_calls + 1.0))));
  if (used > share * searched + kAllowance) return;
  if (w.det) {
    w.lns.last_node = nodes;
    w.lns.last_iters = static_cast<long long>(searched);
  } else {
    lns_last_node_ = nodes;
    lns_last_iters_ = static_cast<long long>(searched);
  }

  // Neighbourhoods available now: RINS, mutation, local branching and crossover need an
  // incumbent, RENS only the node LP point.
  const double inc_now = incumbent(w);
  const bool has_inc = is_finite(inc_now);
  bool avail[kLns] = {};
  avail[kLnsRins] = has_inc;
  avail[kLnsMutation] = has_inc && !no_mutation;
  // Local branching (a full-size sub-MIP) once the gap to the root bound is noticeable,
  // once per incumbent (it is a full-size sub-MIP: since the LNS selection fix it ran again and
  // again on an optimal incumbent with growing k, cflp_medium 6.2 -> 7.6 s).
  avail[kLnsLocalBranching] = has_inc && !no_lb && inc_now != st.lb_inc &&
                              inc_now - root_bound_ > 5e-3 * std::max(1.0, std::abs(inc_now + p_.offset));
  avail[kLnsRens] = true;
  // Crossover: the incumbent and cx_parents - 1 other pool solutions, when the pool changed
  // since the last call or offers other combinations.
  std::vector<std::vector<double>> pool;
  if (has_inc && !no_crossover) {
    long long version;
    {
      std::lock_guard<std::mutex> ilk(inc_mu_);
      version = sol_pool_version_;
      if (sol_pool_.size() >= 2) {
        for (const auto& e : sol_pool_) pool.push_back(e.second);
      }
    }
    avail[kLnsCrossover] = pool.size() >= 2 && (version != st.cx_version || st.cx_parents != st.cx_parents_used ||
                                                static_cast<int>(pool.size()) > st.cx_parents);
    st.cx_version = version;
  }
  int pick = -1;
  if (alns_) {
    // Adaptive selection: proximity search (once the incumbent is not known to be within its smallest
    // step of the optimum) and graph mutation join; all compete by alns_select alone.
    static const bool no_prox = knob("MILP_ALNS_PROX", 1) <= 0;
    static const bool no_graph = knob("MILP_ALNS_GRAPH", 1) <= 0;
    avail[kLnsProximity] = has_inc && prox_ok_ && !no_prox && inc_now != st.prox_inc;
    avail[kLnsGraph] = has_inc && !no_graph;
    pick = alns_select(st, avail);
  } else {
    double total = 0.0;
    for (int k = 0; k < kLns; ++k) total += st.calls[k];
    // Every other call is RINS while it succeeds about as often as the best other neighbourhood
    // (or has had few calls); otherwise all available neighbourhoods compete by UCB.
    static const bool rins_alternate = std::getenv("MILP_LNS_RINS_ALWAYS") != nullptr;
    double best_other = 0.0;
    for (int k = 0; k < kLns; ++k) {
      if (k != kLnsRins && st.calls[k] > 0.0) best_other = std::max(best_other, st.wins[k] / st.calls[k]);
    }
    const double rins_rate = st.calls[kLnsRins] > 0.0 ? st.wins[kLnsRins] / st.calls[kLnsRins] : 0.0;
    const bool rins_turn = avail[kLnsRins] && st.rounds++ % 2 == 0 &&
                           (rins_alternate || st.calls[kLnsRins] < 3.0 || (rins_rate > 0.0 && rins_rate >= 0.5 * best_other));
    pick = rins_turn ? kLnsRins : -1;
    double best = -kInf;
    // The other calls pick by UCB (before, the loop stopped as soon as RINS, the first entry,
    // was the provisional best: mutation, local branching and RENS never ran).
    for (int k = 0; k < kLns && !rins_turn; ++k) {
      if (!avail[k] || (k == kLnsRins && avail[kLnsMutation] && (rins_alternate || st.calls[kLnsRins] < 3.0))) continue;
      const double score =
          (st.wins[k] + 0.5) / (st.calls[k] + 1.0) + 0.5 * std::sqrt(std::log(total + 1.0) / (st.calls[k] + 1.0));
      if (score > best) best = score, pick = k;
    }
  }
  if (pick < 0) return;
  // MILP_LNS_BACKOFF: a neighbourhood whose last f >= 3 calls ran a sub-MIP and did not improve the incumbent skips
  // its next 2^(f-2) - 1 turns (run_lns counts; an improving call resets). T-0228 (240 set, seed 1, 120 s): calls
  // after 3+ such failures of the same kind held 60% of the tree's sub-MIP time and 18% of its improvements. The
  // turn passes without a sub-MIP (the spacing starts again) and counts as a rejected neighbourhood does, a quarter
  // call, so the selection moves on to the other neighbourhoods.
  if (lns_backoff_ && st.bo_skip[pick] > 0) {
    --st.bo_skip[pick];
    if (alns_) alns_reward(st, pick, 0.0, 0.0, 0.25);
    else st.calls[pick] += 0.25;
    ++bo_skipped_[pick];
    return;
  }
  auto job = std::make_shared<SubMipJob>();
  job->pick = pick;
  job->origin = w.tid;
  job->det = w.det;
  job->inc_now = inc_now;
  job->has_inc = has_inc;
  if (has_inc) incumbent_x(w, job->inc);
  if (pick == kLnsRins || pick == kLnsRens) job->xnode = w.xnode, job->dnode = w.dnode;
  job->pool = std::move(pool);
  // Deterministic mode: no wall-clock cap on the sub-MIPs (a binding cap would make the result timing
  // dependent); at most the worker's whole sub-MIP budget in LP iterations instead.
  if (w.det) job->iteration_limit = kAllowance + static_cast<long long>(share * searched);
  if (w.det && async_jobs_) {
    job->st = st;  // the job adapts a copy; it replaces the worker's state when the job enters
    w.lns.pending = true;
    w.new_jobs.push_back(std::move(job));
    return;
  }
  if (!w.det) ++sub_active_;
  if (end_stop) ++end_subs_;
  const auto t0 = clock_now();
  for (int k = 0;; ++k) {
    const int solved = run_lns(*job, st, &w, w.det ? nullptr : &lk);
    if (end_stop && stop_.load()) {
      if (end_stopped_++ == 0) end_stopped_at_ = timer_.elapsed();
      break;
    }
    // MILP_ALNS_REPICK=1: a rejected neighbourhood (no sub-MIP: too few fixings, or searched before) does not
    // use up the call; the next best one runs instead, at most twice (supportcase33, 60 s: 22 of 82 calls
    // were RENS / crossover rejections, each delaying the next call by kGap nodes). Not the default: measured
    // only together with the exploiting selection (alns_reward).
    if (!alns_repick_ || solved > 0 || k >= 2) break;
    avail[job->pick] = false;
    const int next = alns_select(st, avail);
    if (next < 0) break;
    job->pick = next;
    if (next == kLnsRins || next == kLnsRens) job->xnode = w.xnode, job->dnode = w.dnode;
  }
  w.t_sub += std::chrono::duration<double>(clock_now() - t0).count();  // statistics only
  ++w.sub_runs;
  if (!w.det) --sub_active_;
  if (end_stop) --end_subs_;
}

// The sub-MIP attempts of one LNS call (st: the neighbourhood statistics to adapt). With a worker,
// solutions go to it; without (a deterministic-mode job), they are kept in job.sols and count as
// improvements (they beat the incumbent the job started from). lk: opportunistic mode's lns_mu_.
// Returns the number of sub-MIPs solved (0: every neighbourhood was rejected).
int Search::run_lns(SubMipJob& job, LnsState& st, Worker* w, std::unique_lock<std::mutex>* lk) {
  static const bool rins_static = std::getenv("MILP_RINS_STATIC") != nullptr;
  // A neighbourhood that turns out too small (sub-MIP exhausted with almost no LP work, e.g.
  // infeasible after presolve) is retried at once with its adapted size, up to 4 times.
  static const bool no_retry = std::getenv("MILP_NO_LNS_RETRY") != nullptr;
  const int pick = job.pick;
  const std::vector<std::vector<double>>& pool = job.pool;
  std::vector<double> chain;  // proximity search: this call's last point, the next centre (job mode)
  // The sub-MIPs' stop: the job's (set by deterministic mode only), or the search's (MILP_LNS_END_STOP).
  std::atomic<bool>* const stop = !job.det && w && !w->det && lns_end_stop() ? &stop_ : &job.stop;
  int solved = 0;
  bool improved = false;  // an attempt improved the incumbent (MILP_LNS_BACKOFF)
  for (int attempt = 0; attempt < 4; ++attempt) {
    // Neighbourhood parameters now; the sub-MIP itself runs without the lock.
    const double rins_fix_used = st.rins_fix, rins_max_used = st.rins_max, mut_fix = st.mut_fix;
    const double graph_fix = st.graph_fix, prox_imp = st.prox_imp;
    const int lb_k = st.lb_k, cx_parents = st.cx_parents;
    const unsigned seq = st.seq++;
    // MILP_ALNS: fixing neighbourhoods searched completely before are skipped (copied: other threads may add).
    const bool dedup = alns_ && (pick == kLnsRins || pick == kLnsMutation || pick == kLnsCrossover || pick == kLnsGraph);
    std::vector<std::uint64_t> searched;
    if (dedup) searched = st.searched;
    std::uint64_t fingerprint = 0;
    if (pick == kLnsLocalBranching) st.lb_inc = job.inc_now;
    if (pick == kLnsCrossover) st.cx_parents_used = cx_parents;
    if (lk) lk->unlock();
    SubMipStats ss;
    SubMipLimits lim = sub_limits();
    const double rem = std::max(0.0, params_.time_limit - timer_.elapsed());
    // Deterministic mode on one thread (det1_; the plain tree, so job.det is false): no clock cap either (it bound
    // on a slow machine: dano3_5's first tree RINS at 4x the time per step ended in its initial LP and found
    // nothing, the tree followed; T-0055), the LP work that stands for the cap's seconds instead (1e9 units a
    // second, as det_secs in root_heuristics). The work limit reaches the sub-MIP's root LP and cut loop too.
    auto cap = [&](double secs, double frac) {
      if (job.det) return;  // the deterministic tree: the run's deadline and job.iteration_limit
      if (det1_) {
        lim.time_limit = rem;
        lim.work_limit = static_cast<long long>(1e9 * secs);
      } else {
        lim.time_limit = std::min(secs, frac * rem);
      }
    };
    lim.time_limit = rem;
    cap(10.0, 0.1);
    lim.node_limit = 500;
    lim.iteration_limit = job.iteration_limit;
    if (!job.det) lim.mem_limit_mb = sub_mip_mem_mb(nullptr);  // deterministic jobs keep the fixed cap
    lim.stats = &ss;
    lim.stop = stop;
    lim.progress = &job.progress;
    if (dedup) lim.fingerprint = &fingerprint, lim.skip = &searched;
    std::vector<double> sol;
    std::vector<double> inc = job.inc;
    if (w && !w->det && job.has_inc) incumbent_x(*w, inc);  // the incumbent may have improved meanwhile
    else if (!chain.empty()) inc = chain;
    const double cut = job.inc_now + p_.offset;
    // Objective the call starts from: the cutoff (proximity search: its centre).
    double c_old = job.inc_now;
    bool prox_min = false;  // proximity search asked for its smallest improvement step
    bool found = false;
    const char* source = nullptr;
    switch (pick) {
      case kLnsRins:
        lim.label = "RINS";
        if (job.dnode.size() == job.xnode.size()) lim.debug_redcost = &job.dnode;
        found = rins(p_, job.xnode.data(), inc, cut, lim, sol, rins_fix_used, rins_max_used,
                     params_.seed * 7919u + 7u * seq);
        source = "RINS";
        break;
      case kLnsMutation:
        lim.label = "mutation";
        found = mutation(p_, inc, mut_fix, params_.seed * 7919u + seq, cut, lim, sol);
        source = "mutation";
        break;
      case kLnsLocalBranching:
        cap(5.0, 0.05);
        lim.node_limit = 300;
        lim.label = "local branching";
        found = local_branching(p_, inc, lb_k, cut, lim, sol);
        source = "local branching";
        break;
      case kLnsCrossover: {
        // Parents: the incumbent plus others drawn from the pool (all of it when it is small).
        std::vector<const std::vector<double>*> parents{&inc};
        std::vector<size_t> others;
        for (size_t k = 0; k < pool.size(); ++k) {
          if (pool[k] != inc) others.push_back(k);
        }
        std::mt19937 rng(params_.seed * 7919u + 31337u + seq);
        std::shuffle(others.begin(), others.end(), rng);
        for (size_t k = 0; k < others.size() && static_cast<int>(parents.size()) < cx_parents; ++k) {
          parents.push_back(&pool[others[k]]);
        }
        lim.min_fixed_fraction = 0.3;
        lim.label = "crossover";
        found = crossover(p_, parents, cut, lim, sol);
        source = "crossover";
        break;
      }
      case kLnsProximity: {
        // Required improvement theta: prox_imp x the gap to the root bound (or to 0 when there is none), at
        // least 1 for an integral objective. Stops at the first point (the next attempt recentres there).
        c_old = p_.objective(inc) - p_.offset;
        const double rb = root_bound_.load();
        const double scale = is_finite(rb) && rb < c_old ? c_old - rb : std::max(1.0, std::abs(c_old + p_.offset));
        double theta = prox_imp * scale;
        theta = obj_integral_ ? std::max(1.0, std::floor(theta + 1e-9)) : std::max(theta, 1e-9 * scale);
        prox_min = obj_integral_ ? theta <= 1.0 : prox_imp <= kProxMin;
        cap(5.0, 0.05);
        lim.solution_limit = 1;
        lim.label = "proximity";
        found = proximity(p_, inc, c_old + p_.offset - theta, lim, sol);
        source = "proximity";
        break;
      }
      case kLnsGraph:
        lim.label = "graph mutation";
        found = graph_mutation(p_, inc, graph_fix, params_.seed * 7919u + 104723u + seq, cut, lim, sol);
        source = "graph mutation";
        break;
      default:
        lim.label = "RENS";
        found = rens(p_, job.xnode.data(), cut, lim, sol);
        source = "RENS";
        break;
    }
    double c_new = kInf;
    if (found && alns_) c_new = p_.objective(sol) - p_.offset;
    if (found && pick == kLnsProximity) chain = sol;
    bool win = found;
    if (found && w) {
      win = try_incumbent(*w, sol, source);
    } else if (found) {
      job.sols.emplace_back(std::move(sol), source);
    }
    if (lk) lk->lock();
    solved += ss.solves;
    improved = improved || win;
    double value = 0.0;
    if (alns_) {
      // `found`: the neighbourhood held a better point than the one it started from (in opportunistic mode
      // another thread may have found a still better one meanwhile).
      if (found) {
        const double rb = root_bound_.load();
        const double closed = !is_finite(c_old) ? 1.0 : is_finite(rb) && rb < c_old ? (c_old - c_new) / (c_old - rb) : 0.0;
        value = 0.8 + 0.2 * std::clamp(closed, 0.0, 1.0);
      }
      if (dedup && ss.solves > 0 && ss.exhausted && !found) {
        st.searched.push_back(fingerprint);
        if (st.searched.size() > 64) st.searched.erase(st.searched.begin());
      }
      // A rejected neighbourhood (too few fixings or searched before, no sub-MIP) counts a quarter call
      // without iterations and value, as without MILP_ALNS (MILP_ALNS_REPICK: a whole call; a quarter keeps
      // its UCB term large, so it is picked again and again: supportcase33, see run_sub_mips).
      alns_reward(st, pick, value, static_cast<double>(ss.lp_iterations), ss.solves > 0 || alns_repick_ ? 1.0 : 0.25);
      ++arm_calls_[pick];
      arm_found_[pick] += found;
      arm_iters_[pick] += ss.lp_iterations;
      if (ss.solves > 0 && (pick == kLnsMutation || pick == kLnsGraph)) {
        // Fixing rate from the outcome, with steps shrinking from 0.1 by 0.8 per adjustment (to 0.02; SCIP's ALNS:
        // 0.2 x 0.75^k): searched completely (better point or not) -> larger neighbourhood, a limit hit without a
        // better point -> smaller. (Without MILP_ALNS mutation moves by 0.05 after failures only, below.)
        double& fix = pick == kLnsMutation ? st.mut_fix : st.graph_fix;
        double& step = pick == kLnsMutation ? st.mut_step : st.graph_step;
        const double used = pick == kLnsMutation ? mut_fix : graph_fix;
        if (ss.exhausted) fix = std::max(0.2, used - step);
        else if (!found) fix = std::min(0.95, used + step);
        step = std::max(0.02, 0.8 * step);
      }
      if (pick == kLnsProximity && ss.solves > 0) {
        // A point: ask for more next time. None (infeasible: no point improves by theta; or the limits) at the
        // smallest step: leave this incumbent alone. Otherwise a smaller step.
        if (found) st.prox_imp = std::min(0.5, prox_imp * 1.5);
        else if (prox_min) st.prox_inc = c_old;
        else st.prox_imp = std::max(kProxMin, prox_imp * (ss.exhausted ? 0.25 : 0.5));
      }
    }
    if (ss.solves > 0) {
      for (int k = 0; k < kLns; ++k) st.calls[k] *= 0.97, st.wins[k] *= 0.97;  // forget old successes slowly
      st.calls[pick] += 1.0;
      st.wins[pick] += win;
      st.recent_calls = 0.9 * st.recent_calls + 1.0;
      st.recent_wins = 0.9 * st.recent_wins + win;
    } else {
      st.calls[pick] += 0.25;  // neighbourhood rejected (too few fixings): cheap, but do not retry at once
    }
    // Adapt the neighbourhood sizes: exhausted without improvement -> larger, limit hit -> smaller.
    if (!win && ss.solves > 0) {
      if (pick == kLnsMutation && !alns_) {
        // Finer steps down: the random fixings decide as much as the rate whether the
        // neighbourhood is empty (fiball: 0.6 infeasible or improving depending on the seed).
        st.mut_fix = ss.exhausted ? std::max(0.2, mut_fix - 0.05) : std::min(0.95, mut_fix + 0.05);
      }
      if (pick == kLnsRins && !rins_static) {
        // Too large (limit hit): fix more next time, at least 10% above this call's rate.
        const double rate = ss.ints > 0 ? static_cast<double>(ss.fixed) / ss.ints : 0.0;
        st.rins_fix = ss.exhausted ? std::max(0.0, st.rins_fix - 0.1) : std::min(0.9, std::max(st.rins_fix, rate) + 0.1);
        // Exhausted at a high rate: the agreement alone fixes too much; cap it below this call's rate.
        // A limit hit lets the cap grow back.
        static const bool no_rins_cap = std::getenv("MILP_NO_RINS_CAP") != nullptr;
        if (!no_rins_cap) {
          if (ss.exhausted && rate > 0.6) st.rins_max = std::max(0.5, std::min(st.rins_max, rate) - 0.1);
          else if (!ss.exhausted) st.rins_max = std::min(1.0, st.rins_max + 0.05);
        }
      }
      if (pick == kLnsLocalBranching) st.lb_k = ss.exhausted ? std::min(lb_k * 2, 80) : std::max(lb_k / 2, 5);
      // More parents agree on fewer variables: a larger neighbourhood.
      if (pick == kLnsCrossover) st.cx_parents = ss.exhausted ? std::min(cx_parents + 1, 6) : std::max(cx_parents - 1, 2);
    }
    if (pick == kLnsCrossover && ss.solves == 0) st.cx_parents = std::max(cx_parents - 1, 2);  // too few fixed
    if (std::getenv("MILP_LNS_DEBUG")) {
      log_.log(1, "  LNS %s: %s, %d solves, fixed %d/%d, %lld iters (dives %lld / %d inc, %d pumps %lld / %d inc), %lld"
               " nodes, %s, boost %d, %.2fs\n", source, win ? "improved" : "no", ss.solves, ss.fixed, ss.ints,
               ss.lp_iterations, ss.dive_iterations, ss.dive_wins, ss.fp_runs, ss.fp_iterations, ss.fp_wins, ss.nodes,
               ss.exhausted ? "exhausted" : "limit", st.boost, timer_.elapsed());
      if (alns_) {
        log_.log(1, "    ALNS value %.3f, ref %.0f iters; mutation %.2f, graph %.2f, proximity %.4f; scores", value,
                 st.iter_ref, st.mut_fix, st.graph_fix, st.prox_imp);
        for (int k = 0; k < kLns; ++k) {
          if (st.rcnt[k] > 0.0) log_.log(1, " %d:%.3f/%.1f", k, st.rsum[k] / std::max(1e-9, st.rcost[k]), st.rcnt[k]);
        }
        log_.log(1, "\n");
      }
    }
    st.iters += ss.lp_iterations;
    if (w && !w->det) sub_iters_ += ss.lp_iterations;
    ++hsub_calls_;
    hsub_wins_ += win;
    hsub_iters_ += ss.lp_iterations;
    hsub_dive_iters_ += ss.dive_iterations;
    hsub_fp_iters_ += ss.fp_iterations;
    hsub_dive_wins_ += ss.dive_wins;
    hsub_fp_runs_ += ss.fp_runs;
    hsub_fp_wins_ += ss.fp_wins;
    const bool cheap_fail = !win && ss.solves > 0 && ss.exhausted && ss.lp_iterations < 1000;
    if (pick == kLnsProximity) {
      // Chains (Fischetti and Monaci recentre at each new point): again from the new point, or at once with the
      // smaller step after a cheap proof that none improves by theta.
      if (stop->load() || !(found || (cheap_fail && st.prox_inc != c_old))) break;
      continue;
    }
    if (no_retry || !cheap_fail || pick == kLnsRens || pick == kLnsLocalBranching ||
        (pick == kLnsCrossover && st.cx_parents == cx_parents) ||
        (pick == kLnsRins && st.rins_fix == rins_fix_used && st.rins_max == rins_max_used) ||
        stop->load()) {
      break;
    }
  }
  if (lns_backoff_ && solved > 0) {
    // The call's outcome for the back-off (run_sub_mips); a call without a sub-MIP (every neighbourhood rejected)
    // neither fails nor resets. The exponent is capped against overflow only (2^40 turns are never reached).
    if (improved) {
      st.bo_fails[pick] = 0;
      st.bo_skip[pick] = 0;
    } else if (++st.bo_fails[pick] >= 3) {
      st.bo_skip[pick] = (1LL << std::min(st.bo_fails[pick] - 2, 40)) - 1;
    }
  }
  return solved;
}

thread_local int Search::last_outcome_ = -1;

int Search::process(Worker& w, Node& node, Node* children) {
  last_outcome_ = -1;
  w.ph_on = node.id != 0;
  w.phase(kPhSetup);
  w.cap_node = node_cap_ >= 0 && node.id != 0;  // MILP_NODE_LP_CAP: the node's LPs (node_solve)
  const RepairStop repair_stop(w.cap_node ? w.det_stop_at : -1, false);  // ... and its repair LPs (t_repair_stop)
  w.tm_node0 = work::now();  // the node's work (statistics, T-0945)
  w.lp_no_bound = false;
  const int nc = process_impl(w, node, children);
  tm_node_work_ += work::now() - w.tm_node0;
  w.cap_node = false;
  w.phase(kPhTree);
  // Where the columns' bounds alone bound the objective there is no ray, and the search has that bound.
  if (nc == 2 && std::min(children[0].bound, children[1].bound) == -kInf && !is_finite(trivial_lb_) &&
      band_ray_node(w, node, children)) {
    return 0;
  }
  // The node's debug point (with MILP_ORBITOPE_FULL its own symmetric copy of the optimum: orb_point).
  const std::vector<double>& ds = dbg_point(w);
  if (!ds.empty() && static_cast<Index>(ds.size()) == w.lp.num_cols()) {
    // Debug: a row or a bound of this node's LP (its own rows included) that cuts off the known optimum although
    // the node's branching bounds contain it.
    bool contains = true;
    for (Index j = 0; j < p_.num_cols() && contains; ++j) {
      const double t = 1e-6 * std::max(1.0, std::abs(ds[j]));
      contains = ds[j] >= w.lp.col_lower(j) - t && ds[j] <= w.lp.col_upper(j) + t;
    }
    if (contains && std::getenv("MILP_DEBUG_NODE") && node.id == std::atoll(std::getenv("MILP_DEBUG_NODE"))) {
      const SparseMatrix R = w.lp.unscaled_rows();
      log_.log(0, "DEBUG-NODE %lld: %d rows (%d its own), LP point:", node.id, w.lp.num_rows(), w.local_rows);
      for (Index j = 0; j < w.lp.num_cols(); ++j) log_.log(0, " x%d=%.10g [%.8g, %.8g]", j, w.lp.x()[j], w.lp.col_lower(j), w.lp.col_upper(j));
      log_.log(0, "\n");
      for (Index i = 0; i < w.lp.num_rows(); ++i) {
        log_.log(0, "  row %d:", i);
        double act = 0.0, dact = 0.0;
        for (Index k = R.begin(i); k < R.end(i); ++k) {
          log_.log(0, " %+.10g x%d", R.value[k], R.index[k]);
          act += R.value[k] * w.lp.x()[R.index[k]], dact += R.value[k] * ds[R.index[k]];
        }
        log_.log(0, "  | at the LP point %.10g, at the optimum %.10g, scaled bounds [%.8g, %.8g]\n", act, dact,
                 -w.lp.col_upper(w.lp.num_cols() + i), -w.lp.col_lower(w.lp.num_cols() + i));
      }
    }
    if (false) {
      const SparseMatrix R = w.lp.unscaled_rows();
      for (Index i = 0; i < w.lp.num_rows(); ++i) {
        double act = 0.0, mag = 1.0;
        for (Index k = R.begin(i); k < R.end(i); ++k) {
          act += R.value[k] * ds[R.index[k]];
          mag = std::max(mag, std::abs(R.value[k] * ds[R.index[k]]));
        }
        // (The row's logical column holds -activity: its bounds are [-row_ub, -row_lb].)
        const double rl = -w.lp.col_upper(w.lp.num_cols() + i), ru = -w.lp.col_lower(w.lp.num_cols() + i);
        if (act < rl - 1e-6 * mag || act > ru + 1e-6 * mag) {
          log_.log(0, "DEBUG-SOL: node %lld: LP row %d of %d (%s) cuts off the optimum: activity %.12g, bounds [%.12g, %.12g]:",
                   node.id, i, w.lp.num_rows(), i >= w.lp.num_rows() - w.local_rows ? "the node's own" : "model or pool", act,
                   rl, ru);
          for (Index k = R.begin(i); k < R.end(i); ++k) log_.log(0, " %+.10g x%d", R.value[k], R.index[k]);
          log_.log(0, "\n");
        }
      }
    }
  }
  if (w.local_rows > 0) {
    // The node's own rows (tangents in deterministic mode, see MILP_OA_DET_LOCAL; McCormick rows of its bounds):
    // the last rows of the LP.
    const Index keep = w.lp.num_rows() - static_cast<Index>(w.local_rows);
    std::vector<Index> rows;
    for (Index i = keep; i < w.lp.num_rows(); ++i) rows.push_back(i);
    w.lp.pivot_out_rows(rows);
    w.lp.remove_rows(rows);
    w.local_rows = 0;
  }
  static const bool cut_hist = knob("MILP_CUT_WEIGHT", 0.0) > 0.0;
  if (cut_hist && node.branch_var >= 0 && !stop_) {
    // Cutoff history (SCIP's cutoff score): was this child of a branching pruned? (A feasible LP
    // point closes it too; counted as not cut off.)
    const bool cut = nc == 0 && last_outcome_ != 7;
    w.pc->update_cutoff(node.branch_var, node.branch_dir, cut);
    if (w.det) w.cut_log.emplace_back(node.branch_var, node.branch_dir, cut);
  }
  if ((Pseudocosts::sd_mode() & 4) && nc == 0 && node.branch_var >= 0 && !stop_ && last_outcome_ >= 0) {
    // Leaf for the last-assignment asymmetry: infeasible (path, propagation, orbitope, LP) or integral
    // vs pruned by bound (LP cutoff, cut rounds, late cutoff, after heuristics, strong branching).
    const int k = last_outcome_;
    const bool inf = k == 0 || k == 1 || k == 2 || k == 3 || k == 7;
    w.pc->update_leaf(node.branch_dir, inf);
    if (w.det) w.leaf_log.emplace_back(node.branch_dir, inf);
  }
  if (ds.empty()) return nc;
  // Debug: report when the children of a node whose bounds contain the known optimum do not (a branching that
  // loses a part of the domain).
  if (nc > 0 && nc != kRequeued) {
    bool contains = true;
    for (Index j = 0; j < p_.num_cols() && contains; ++j) {
      contains = ds[j] >= w.lb[j] - 1e-6 * std::max(1.0, std::abs(ds[j])) &&
                 ds[j] <= w.ub[j] + 1e-6 * std::max(1.0, std::abs(ds[j]));
    }
    bool kept = false;
    // The children's copy (the same for all of them, see orb_rows).
    const std::vector<double>& cs = contains ? dbg_child_point(w, children[0]) : ds;
    for (int k = 0; k < nc && contains; ++k) {
      const BoundChange& c = children[k].change;
      kept = kept || c.col < 0 || (cs[c.col] >= c.lb - 1e-9 && cs[c.col] <= c.ub + 1e-9);
    }
    if (contains && !kept) {
      log_.log(0, "DEBUG-SOL: node %lld (bound %.10g): the optimum is in no child:", node.id, node.bound);
      for (int k = 0; k < nc; ++k) {
        const BoundChange& c = children[k].change;
        log_.log(0, " col %d [%.10g, %.10g] (value %.10g, node [%.10g, %.10g])", c.col, c.lb, c.ub, cs[c.col], w.lb[c.col], w.ub[c.col]);
      }
      log_.log(0, "\n");
    }
    if (contains) {
      log_.log(3, "DEBUG-SOL: node %lld contains the optimum, %d children, bounds %.10g; box:", node.id, nc, children[0].bound);
      for (Index j = 0; j < p_.num_cols(); ++j) log_.log(3, " x%d [%.8g, %.8g]", j, w.lb[j], w.ub[j]);
      log_.log(3, "\n");
    }
  }
  // Debug: report when a node whose bounds contain the known optimum is closed.
  if (nc == 0) {
    bool contains = true;
    for (Index j = 0; j < p_.num_cols() && contains; ++j) {
      contains = ds[j] >= w.lp.col_lower(j) - 1e-6 && ds[j] <= w.lp.col_upper(j) + 1e-6;
    }
    // ... and whose branching path contains it: a node closed because the global bounds contradict its path keeps
    // the crossed columns at their lower bound in the LP, which may hold the optimum the path excludes (T-0307:
    // a node branched to x <= 0 with x fixed to 1 globally and x = 1 in the optimum was reported as containing it).
    // The node's own debug point (ds: MILP_ORBITOPE_FULL moves it with the node's rows, see orb_rows).
    auto on_path = [&](const BoundChange& bc) {
      const Index j = bc.col;
      contains = contains && (j < 0 || (ds[j] >= bc.lb - 1e-6 && ds[j] <= bc.ub + 1e-6));
    };
    for (const PathSeg* sg = node.path.get(); sg && contains; sg = sg->parent()) sg->for_each(on_path);
    if (contains) on_path(node.change);
    if (contains) {
      // The root's return for another pass (strong branching's global fixings, an incumbent of the root
      // heuristics: run() solves it again) says so: the tree does not end there (the search fuzz's oracle).
      log_.log(0, "DEBUG-SOL: node %lld depth %d containing the optimum closed; LP obj %.10g cutoff %.10g inc %.10g%s\n",
               node.id, node.depth, w.lp.objective(), cutoff_.load(), incumbent_.load(),
               node.id == 0 && root_redo_ ? " (the root is solved again)" : "");
    }
  }
  return nc;
}

// MILP_ROOT_ROWS_POOL=1 (opt-in): the root's cut rows leave the workers' LP and become cuts of the dynamic pool.
// The root's children keep the nonbasic ones in their stored basis (by pool id), so a node LP starts with the
// cut rows its parent had binding, takes others from the pool when violated and drops them after aging, as it
// does with the cuts found in the tree. Without this every node LP carries all root cut rows for the whole
// search (beasleyC3: 2855 rows for a model of 1162).
void Search::root_rows_to_pool(Node* children, int nc) {
  static const bool on = knob("MILP_ROOT_ROWS_POOL", 0) > 0;
  const Index n = p_.num_cols(), m0 = p_.num_rows(), mr = root_lp_.num_rows();
  if (!on || !use_pool_ || nc <= 0 || mr <= m0 || prop_p_) return;
  // Only when the cut rows are a real share of the LP (MILP_ROOT_ROWS_POOL_SHARE, default 0.2 of the model's
  // rows): with a few cut rows the node LPs gain nothing and lose the cuts that were not binding at the root's
  // children (core A/Bs rrp-a/b: dano3_3 with 39 cut rows on 3174, dano3_5, ns1830653, nu25-pr12 slower in both
  // seed sets; roll3000 330 on 1530, beasleyC3 898 on 1162, rococoC10 426 on 576, 30n20b8 500 on 491 faster).
  static const double min_share = knob("MILP_ROOT_ROWS_POOL_SHARE", 0.2);
  if (static_cast<double>(mr - m0) < min_share * static_cast<double>(m0)) return;
  const SparseMatrix& R = root_lp_.scaled_row_matrix();  // entry * row_unscale(row): the cut's coefficient, exactly
  std::vector<Cut> cuts(static_cast<size_t>(mr - m0));
  for (Index i = m0; i < mr; ++i) {
    if (is_finite(root_lp_.var_upper(n + i))) return;  // not a row of the form a x <= rhs: keep the rows
    Cut& c = cuts[static_cast<size_t>(i - m0)];
    c.idx.assign(R.index.begin() + R.begin(i), R.index.begin() + R.end(i));
    c.val.assign(R.value.begin() + R.begin(i), R.value.begin() + R.end(i));
    const double us = root_lp_.row_unscale(i);
    for (double& v : c.val) v *= us;
    c.rhs = -root_lp_.var_lower(n + i);
    c.tol = root_lp_.row_carry(i);  // MILP_CUT_ROWTOL=64 (counting only)
    c.origin = "root";
  }
  std::vector<int> ids;
  pool_publish(cuts, &ids);
  if (static_cast<Index>(ids.size()) != mr - m0) return;
  for (int id : ids) {
    if (id < 0) return;  // the pool is full: the rows stay (the published cuts are ordinary pool cuts)
  }
  for (int k = 0; k < nc; ++k) {
    if (!children[k].basis) continue;
    Basis b;
    children[k].basis->unpack(b, ref_basis_.get());
    if (static_cast<Index>(b.status.size()) != n + mr) return;  // cannot happen
  }
  size_t kept = 0;
  for (int k = 0; k < nc; ++k) {
    if (!children[k].basis) continue;
    Basis b;
    children[k].basis->unpack(b, ref_basis_.get());
    std::vector<std::pair<int, VarStatus>> nb;
    for (Index i = m0; i < mr; ++i) {
      const VarStatus vs = b.status[static_cast<size_t>(n + i)];
      if (vs != VarStatus::Basic) nb.emplace_back(ids[static_cast<size_t>(i - m0)], vs);
    }
    std::sort(nb.begin(), nb.end());
    kept = std::max(kept, nb.size());
    children[k].basis = store_basis(b, n + m0, &nb);
  }
  tree_lp_ = root_lp_;
  std::vector<Index> rows;
  for (Index i = m0; i < mr; ++i) rows.push_back(i);
  tree_lp_.remove_rows(rows);
  tree_lp_.reset_basis();
  tree_lp_on_ = true;
  root_rows_moved_ = static_cast<size_t>(mr - m0);
  log_.log(2, "  root cut rows to the pool: %d rows, %d nonbasic at the root's children\n", static_cast<int>(mr - m0),
           static_cast<int>(kept));
}

void Search::worker_loop(int tid) {
  // Work count: this thread's tree work, added to the search thread's count after the join (tree_work_, one
  // slot per tree thread).
  work::Collect wc(&tree_work_[static_cast<size_t>(tid)]);
  // A one-thread tree keeps its caller's work stop (tree_stop_left_, T-0315): its LPs and the loop below end there.
  work::StopScope tree_stop(tree_stop_left_ >= 0 ? work::now() + tree_stop_left_ : -1);
  const long long work0 = work::now();
  Worker w;
  w.lp = worker_lp();
  w.units_base = w.lp.work();
  w.m_base = worker_lp().num_rows();
  w.lp.set_seed(params_.seed * 131u + static_cast<unsigned>(tid) + 1u);
  w.pc = &pc_;
  w.tid = tid;
  Node cur;
  Node children[2];
  bool have = false;
  int plunge_depth = 0;
  long long pops = 0, restart_poll = 0;
  // Node selection: 0 best bound; k > 0 best estimate with every k-th selection by best bound.
  // Default 2: the (hybrid) estimate order and best bound alternate. Pure best bound found the
  // improving solutions only by luck on primal-limited instances (timtab1: optimum at 9-116 s by
  // seed, 2/6 seeds unsolved at 120 s; alternating: optimum at 5-10 s, 6/6 solved in 9-38 s); mostly
  // pure estimate (k = 10) slowed eil33-2 (56-120 s vs 53-80 s).
  static const int best_freq = static_cast<int>(knob("MILP_NODESEL", 2));
  while (!stop_.load()) {
    if (!have) {
      bool by_est = best_freq > 0 && ++pops % best_freq != 0;
      if (hunt_on_.load(std::memory_order_relaxed)) by_est = true;  // solution hunting: plunges restart at the best estimate
      w.ph_on = true;
      w.phase(kPhWait);
      const bool got = pool_->pop(tid, cutoff_, stop_, &cur, by_est);
      w.phase(kPhTree);
      if (!got) break;
      have = true;
    }
    if (cur.bound >= cutoff_.load()) {
      tw_.close(cur.depth);
      have = false;
      pool_->done(tid);
      continue;
    }
    pool_->set_worker_bound(tid, cur.bound);
    const int nc = process(w, cur, children);
    if (nc != 2 && nc != kRequeued) tw_.close(cur.depth);
    // Plunge control (as SCIP): keep diving into the preferred child only while
    // its bound stays within 25% of the gap above the global bound; otherwise
    // return to best-first selection. Always plunge a couple of levels.
    // Opt-in (MILP_PLUNGECTL=1): neutral on the dev set (helps tsp, costs lotsize/cflp).
    static const bool no_plunge_ctl = std::getenv("MILP_PLUNGECTL") == nullptr;
    bool plunge = nc == 2;
    // Drain mode (memory): always plunge.
    if (plunge && !no_plunge_ctl && plunge_depth >= 2 && mem_state_.load() < 2) {
      const double inc = incumbent_.load();
      if (is_finite(inc)) {
        const double lb = pool_->lower_bound();
        static const double q = knob("MILP_PLUNGE_Q", 0.25);
        if (is_finite(lb) && children[0].bound > lb + q * (inc - lb) + 1e-9) plunge = false;
      }
    }
    if (plunge) {
      pool_->push(std::move(children[1]));
      cur = std::move(children[0]);
      pool_->set_worker_bound(tid, cur.bound);
      ++plunge_depth;
    } else if (nc == 2) {
      pool_->push(std::move(children[0]));
      pool_->push(std::move(children[1]));
      have = false;
      plunge_depth = 0;
      pool_->done(tid);
    } else {
      // MILP_NODE_LP_CAP: a node whose LP stopped at its cap (node_capped) is still open: back in the queue.
      if (nc == kRequeued) pool_->push(std::move(cur));
      plunge_depth = 0;
      have = false;
      pool_->done(tid);
    }
    if (params_.node_limit >= 0 && nodes_.load() >= params_.node_limit) {
      std::lock_guard<std::mutex> lk(stop_mu_);
      if (stop_reason_ == Status::Unknown) stop_reason_ = Status::NodeLimit;
      stop_ = true;
    }
    if (opts_.iteration_limit >= 0 && lp_iters_.load() >= opts_.iteration_limit) {
      std::lock_guard<std::mutex> lk(stop_mu_);
      if (stop_reason_ == Status::Unknown) stop_reason_ = Status::IterationLimit;
      stop_ = true;
    }
    if (work::stop_reached()) {  // the caller's work stop (tree_stop_left_; T-0315), as an LP stopped by it
      std::lock_guard<std::mutex> lk(stop_mu_);
      if (stop_reason_ == Status::Unknown) stop_reason_ = Status::TimeLimit;
      stop_ = true;
    }
    if (opts_.work_limit >= 0 && root_units_ + lp_units_.load() + (w.lp.work() - w.units_base) >= opts_.work_limit) {
      std::lock_guard<std::mutex> lk(stop_mu_);
      if (stop_reason_ == Status::Unknown) stop_reason_ = Status::IterationLimit;
      stop_ = true;
    }
    // SearchOptions::work_stop: a deterministic search on one thread (the only tree thread: its count is the
    // search's at the tree start plus its own).
    if (threads_ == 1 && opts_.work_stop >= 0) work_stop_check(tree_work0_ + work::now() - work0);
    // One clock reading for the checks of this node (they each read it: five readings and the log's lock per
    // node, which shows on models with 15,000 nodes per second per thread).
    const double tnow = timer_.elapsed();
    // Deterministic mode on one thread with the counted heap: the memory states as in the deterministic tree (tree
    // bytes, no clock, no resident size).
    memory_control(memcount_, tnow);
    if (memory_exceeded(false, tnow)) {
      std::lock_guard<std::mutex> lk(stop_mu_);
      if (stop_reason_ == Status::Unknown) {
        stop_reason_ = Status::MemoryLimit;
        log_memory_stop();
      }
      stop_ = true;
    }
    if (tnow > params_.time_limit) {
      std::lock_guard<std::mutex> lk(stop_mu_);
      if (stop_reason_ == Status::Unknown) stop_reason_ = Status::TimeLimit;
      stop_ = true;
    }
    report_progress();
    poll_race();
    // Deterministic mode on one thread (det1_): as the deterministic tree, not limited to a share of the time limit.
    if (tid == 0 && (++restart_poll & 127) == 0) check_tree_restart(det1_);
    else if (prompt_restart_check_ && restart_check_due_.load(std::memory_order_relaxed) && restart_check_due_.exchange(false)) {
      check_tree_restart(false);
    }
    if ((nodes_.load() & 15) == 0 || (end_subs_.load(std::memory_order_relaxed) > 0 && lns_end_stop())) {
      const double lb = pool_->lower_bound();
      hunt_update(lb, tnow);
      if (gap_closed(lb)) {
        if (!debug_sol_.empty()) log_.log(0, "DEBUG-SOL: gap closed lb %.10g inc %.10g\n", lb, incumbent_.load());
        stop_ = true;
      } else if (soft_grid_closes()) {
        stop_ = true;
      }
    } else if (opts_.soft_grid && opts_.soft_grid.use->often && soft_grid_closes()) {
      stop_ = true;
    }
    maybe_log(false, tnow);
  }
  if (have) {
    // Keep the bound of an unfinished node visible for the final report.
    pool_->push(std::move(cur));
    pool_->done(tid);
  }
  flush_phases(w);
  prop_work_total_ += w.prop_work;
  lp_work_total_ += w.lp_work;
  lp_units_ += w.lp.work() - w.units_base;
}

void Search::run_deterministic() {
  constexpr int kMaxNodes = 256;  // nodes a virtual worker may process per round
  const int T = threads_;
  // Virtual workers: the round's work is split into V = vw * T independent tasks (each with its own
  // LP, node batch, budget and snapshot of the shared state) that the T threads take in any order;
  // results are merged in task order. The outcome depends on V but not on which thread ran which
  // task or when, and a task that runs long (a slow node) no longer stalls the round: the other
  // threads take the remaining tasks meanwhile.
  static const int vw = std::max(1, static_cast<int>(knob("MILP_DET_VW", 2)));
  const int V = T * vw;
  det_workers_ = V;
  det_running_ = true;
  // Nodes handed to each virtual worker per round (best-bound order, dealt round-robin). Within a
  // round a worker plunges like the opportunistic workers and, when a plunge ends, continues with the
  // best node of its own batch (the open children it created included). MILP_DET_BATCH=0: old scheme
  // (one node per worker, depth-first over its subtree).
  static const int batch = static_cast<int>(knob("MILP_DET_BATCH", 8));
  // Round length: about this many average nodes of work per thread (split over its virtual workers).
  static const double round_nodes = knob("MILP_DET_ROUND_NODES", 32);
  // Sub-MIP jobs. A sub-MIP decided by a worker during a round is published at the round barrier and
  // run by a helper thread beside the following rounds (at most T - 1 jobs at a time; the main
  // thread never runs one). Its result enters at the first barrier at which the tree search has
  // done job_factor (2) times the job's LP iterations per thread (each round adds the round's LP
  // iterations / T to the job's credit): a deterministic point after the job usually finishes. The
  // barrier waits for a job only while it may still finish below its credit (it has used fewer
  // iterations so far).
  static const bool no_jobs = std::getenv("MILP_DET_NO_JOBS") != nullptr;
  static const double job_factor = knob("MILP_DET_JOB_FACTOR", 2.0);
  async_jobs_ = !no_jobs && T > 1;
  const int max_jobs = T - 1;
  long long round_budget = 2000 * T / V;  // work units (LP iterations) per virtual worker per round
  std::vector<std::unique_ptr<Worker>> ws;
  for (int t = 0; t < V; ++t) {
    auto w = std::make_unique<Worker>();
    w->lp = worker_lp();
    w->m_base = worker_lp().num_rows();
    w->lp.set_seed(params_.seed * 131u + static_cast<unsigned>(t) + 1u);
    w->det = true;
    w->tid = t;
    w->own_pc = std::make_unique<Pseudocosts>(p_.num_cols());
    w->own_pc->flat_hybrid = pc_.flat_hybrid;
    w->pc = w->own_pc.get();
    ws.push_back(std::move(w));
  }
  std::vector<std::vector<Node>> assigned(V);
  std::vector<char> has(V, 0);
  // A plunge interrupted by the end of a round continues in the same worker in the next round (a
  // new subtree per round cost ~20% more LP iterations per node on cflp_large).
  static const bool carry_plunge = std::getenv("MILP_DET_NO_CARRY") == nullptr;
  std::vector<Node> carry(V);
  std::vector<char> carried(V, 0);
  // Memory limit: open nodes a worker may add this round (net: children queued minus nodes it
  // closed). Memory decisions are taken only at the barriers, so without a cap one round of V
  // workers (up to kMaxNodes new nodes each) could carry the tree past the drain threshold and on
  // past the stop threshold before drain mode took effect. The caps are projected at the round
  // start (project / set_caps below); far from the limit they do not bind.
  constexpr long long kNoCap = std::numeric_limits<long long>::max();
  std::vector<long long> grow_cap(V, kNoCap);
  bool drain_round = false;  // the pool was in drain mode at the round start
  pool_->resize_workers(V);
  // Instrumentation (wall clock, statistics only: never used for decisions).
  using Clock = SolverClock;
  auto secs = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
  std::vector<double> busy(V, 0.0), tbusy(T, 0.0);
  std::vector<long long> wnodes(V, 0);
  double par_wall = 0.0, serial = 0.0, fj_wait = 0.0, job_wait = 0.0, job_secs = 0.0;
  long long jw_n[3] = {0, 0, 0};
  double jw_s[3] = {0.0, 0.0, 0.0};
  static const bool trace = std::getenv("MILP_DET_TRACE") != nullptr;
  // MILP_DEBUG_DET_DELAY=<microseconds> (debug, off; T-0190/T-0192): the main thread waits that long at the start of
  // each round (of the rounds MILP_DEBUG_DET_DELAY_SEED=<n> picks; 0: every round), so the helper threads take other
  // virtual workers than usual. Only the timing changes: the search, its counts and the MILP_DET_TRACE lines but
  // their times must stay the same.
  static const long long det_delay_us = static_cast<long long>(knob("MILP_DEBUG_DET_DELAY", 0));
  static const unsigned long long det_delay_seed = static_cast<unsigned long long>(knob("MILP_DEBUG_DET_DELAY_SEED", 0));
  std::vector<double> tr_busy(V), tr_sub(V);
  std::vector<long long> tr_nodes(V), tr_iters(V);
  long long rounds = 0, idle_slots = 0, jobs_run = 0, jobs_dropped = 0, jobs_discarded = 0;

  // Heap order of a worker's batch: best bound first, deeper first on ties, then by id; in drain
  // mode deepest first (as the pool), then best bound.
  // Solution hunting (MILP_HUNT, set at the barriers only): best estimate first, then as below.
  bool hunt_round = false;
  auto worse = [&drain_round, &hunt_round](const Node& a, const Node& b) {
    if (drain_round && a.depth != b.depth) return a.depth < b.depth;
    if (hunt_round && a.estimate != b.estimate) return a.estimate > b.estimate;
    if (a.bound != b.bound) return a.bound > b.bound;
    if (a.depth != b.depth) return a.depth < b.depth;
    return a.id > b.id;
  };
  // Deterministic work clock of a worker: its LP iterations (nodes, strong branching, dives) plus
  // those of its synchronous sub-MIPs (MILP_DET_NO_JOBS).
  auto clock_of = [](const Worker& w) { return w.lp.iterations() + w.lns.iters + w.hunt_iters; };
  // Memory projection of a round (between rounds, from deterministic data only: the tree memory and
  // the open nodes at the round start). The round may add about as many open nodes (grow) as fit
  // between the tree memory now and a target, at 1.5x the average bytes per open node (bases, bound
  // paths, queue arrays; at least NodePool::kNodeBytes), for both measures memory_control uses: the
  // bytes the open nodes use (target 78% of the limit outside drain mode, just past the drain
  // threshold of 75%: drain mode starts about where it does in opportunistic mode, not after a
  // round overshot it; 90% in drain mode) and the allocated bytes (88%, just past their drain
  // threshold of 85%; 90% in drain mode: the search stops at 95%). A target on one measure alone
  // could stall the tree just below the other measure's drain threshold. Where that binds, the
  // growth goes to few workers, each with room for a plunge of
  // kMinGrow nodes (a thin share per worker cut every plunge short: the tree then grew by one node
  // per worker and round and never drained), and the others sit the round out. Sets grow (-1: not
  // binding) and returns the number of workers to hand nodes to.
  static const long long kMinGrow = static_cast<long long>(knob("MILP_DET_MEM_GROW", 64));
  long long capped_rounds = 0, grow = -1;
  auto project = [&]() -> int {
    drain_round = pool_->drain();
    grow = -1;
    const long long limit = mem_limit_bytes();
    if (limit <= 0) return V;
    long long open = static_cast<long long>(pool_->size());
    for (int t = 0; t < V; ++t) open += carried[t];
    auto room = [&](long long used, long long target) {
      const long long per_node = std::max<long long>(NodePool::kNodeBytes, used / std::max<long long>(1, open)) * 3 / 2;
      return std::max<long long>(0, (target - used) / per_node);
    };
    const long long g = std::min(room(tree_bytes(), drain_round ? limit / 20 * 18 : limit / 100 * 78),
                                 room(tree_alloc_bytes(), drain_round ? limit / 20 * 18 : limit / 100 * 88));
    if (g >= static_cast<long long>(V) * kMaxNodes) return V;  // cannot bind this round
    ++capped_rounds;
    grow = g;
    return static_cast<int>(std::clamp<long long>(g / kMinGrow, 1, V));
  };
  // Splits grow over the workers that have nodes this round.
  auto set_caps = [&](int active) {
    std::fill(grow_cap.begin(), grow_cap.end(), kNoCap);
    if (grow < 0) return;
    int k = 0;
    for (int t = 0; t < V; ++t) {
      if (has[t]) grow_cap[t] = grow / active + (k++ < grow % active ? 1 : 0);
    }
  };
  // MILP_NODE_LP_CAP: each task's share of the work left to the limit at the round's start (-1: none). The tasks' work
  // is added at the barrier, where the limit is tested; split over the V tasks, a round's LPs cannot take the search past
  // the limit however long they would run (node_solve stops them, the task takes no further node).
  long long task_left = -1;
  auto work = [&](int t) {
    const Clock::time_point t0 = Clock::now();
    Worker& w = *ws[t];
    work::Collect wc(&w.round_work);  // added to the count at the barrier (whichever thread runs the task)
    w.det_stop_at = task_left >= 0 ? work::now() + task_left : -1;
    // Rest of the snapshot of the shared state (not written during the round), taken in parallel.
    {
      std::lock_guard<std::mutex> lk(inc_mu_);
      if (w.inc_version != inc_version_) {  // copy the incumbent only when it changed
        w.inc_x = inc_x_;
        w.inc_version = inc_version_;
      }
    }
    w.pc->copy_from(pc_);
    Node children[2];
    std::vector<Node>& local = assigned[t];
    const long long it0 = clock_of(w);
    const double sub0 = w.t_sub;
    int processed = 0;
    // Net open nodes this worker added (its batch, carried plunge and children against the start).
    const long long open0 = static_cast<long long>(local.size()) + carried[t];
    // Past the time limit a round ends at its next node (the result at a time limit depends on timing anyway): nodes
    // whose work the round budget does not see (the fixed-integer repairs of integral points that violate quadratic
    // rows, ~0.4 s each on portqc_hard_1) made one round run 91 s past a 60 s limit.
    auto more = [&](long long open_now) {
      if (w.det_stop_at >= 0 && work::now() >= w.det_stop_at) return false;  // MILP_NODE_LP_CAP: its share used
      return processed == 0 || (processed < kMaxNodes && clock_of(w) - it0 < round_budget &&
                                open_now - open0 < grow_cap[t] && timer_.elapsed() <= params_.time_limit);
    };
    if (batch <= 0) {
      // Old scheme: depth-first over the subtree of the single assigned node.
      while (!local.empty() && !stop_.load() && more(static_cast<long long>(local.size()))) {
        Node cur = std::move(local.back());
        local.pop_back();
        if (cur.bound >= w.cutoff) {
          tw_.close(cur.depth);
          continue;
        }
        ++processed;
        const int nc = process(w, cur, children);
        if (nc == 2) {
          local.push_back(std::move(children[1]));
          local.push_back(std::move(children[0]));
        } else if (nc == kRequeued) {  // MILP_NODE_LP_CAP: open, to the queue at the barrier
          w.pushed.push_back(std::move(cur));
        } else {
          tw_.close(cur.depth);
        }
      }
    } else {
      std::make_heap(local.begin(), local.end(), worse);
      // Continue the plunge of the previous round first (its LP is still at the parent).
      Node cur;
      bool have = false;
      if (carried[t]) {
        cur = std::move(carry[t]);
        carried[t] = 0;
        have = true;
      }
      while (!stop_.load() && more(static_cast<long long>(local.size()) + have)) {
        if (!have) {
          if (local.empty()) break;
          std::pop_heap(local.begin(), local.end(), worse);
          cur = std::move(local.back());
          local.pop_back();
          have = true;
        }
        if (cur.bound >= w.cutoff) {
          tw_.close(cur.depth);
          have = false;
          continue;
        }
        ++processed;
        const int nc = process(w, cur, children);
        if (nc == 2) {
          local.push_back(std::move(children[1]));
          std::push_heap(local.begin(), local.end(), worse);
          cur = std::move(children[0]);
        } else if (nc == kRequeued) {  // MILP_NODE_LP_CAP: open, to the queue at the barrier
          w.pushed.push_back(std::move(cur));
          have = false;
        } else {
          tw_.close(cur.depth);
          have = false;
        }
      }
      if (have && carry_plunge && cur.bound < w.cutoff) {
        carry[t] = std::move(cur);  // kept by this worker; its bound stays visible in the pool
        carried[t] = 1;
      } else if (have) {
        local.push_back(std::move(cur));
      }
    }
    flush_phases(w);
    for (Node& n : local) {
      if (n.bound < w.cutoff) w.pushed.push_back(std::move(n));
      else tw_.close(n.depth);
    }
    local.clear();
    wnodes[t] += processed;
    const double el = secs(t0, Clock::now());
    busy[t] += el;
    if (trace) {
      tr_busy[t] = el;
      tr_nodes[t] = processed;
      tr_iters[t] = clock_of(w) - it0;
      tr_sub[t] = w.t_sub - sub0;
    }
    return el;
  };

  // Thread pool. Each round the threads take the virtual workers in index order; helper threads
  // take queued sub-MIP jobs first. Everything below is guarded by mu.
  std::mutex mu;
  std::condition_variable cv;
  int next_task = V, tasks_done = V;
  bool quit = false;
  std::deque<std::shared_ptr<SubMipJob>> job_queue;  // published, not started
  std::vector<std::shared_ptr<SubMipJob>> jobs;      // published, not entered (publication order)
  auto run_job = [&](SubMipJob& job) {
    const Clock::time_point t0 = Clock::now();
    work::Collect wc(&job.work);  // added to the count when the job enters
    heap::Redirect hr(&job.heap);  // so is its counted heap (memcount_)
    run_lns(job, job.st, nullptr, nullptr);
    job.seconds = secs(t0, Clock::now());
  };
  std::vector<std::thread> threads;
  for (int th = 1; th < T; ++th) {
    threads.emplace_back(inherit_interrupt([&, th] {
      std::unique_lock<std::mutex> lk(mu);
      for (;;) {
        cv.wait(lk, [&] { return quit || !job_queue.empty() || next_task < V; });
        if (quit) return;
        if (!job_queue.empty()) {
          std::shared_ptr<SubMipJob> job = std::move(job_queue.front());
          job_queue.pop_front();
          job->started = true;
          lk.unlock();
          run_job(*job);
          lk.lock();
          tbusy[th] += job->seconds;
          job->done = true;
          cv.notify_all();
          continue;
        }
        const int v = next_task++;
        lk.unlock();
        const double el = has[v] ? work(v) : 0.0;
        lk.lock();
        tbusy[th] += el;
        if (++tasks_done == V) cv.notify_all();
      }
    }));
  }
  // Tree clock: LP iterations of all workers (deterministic at a barrier).
  const long long iters0 = root_lp_.iterations();  // the workers' LPs start with the root's count
  auto tree_clock = [&] {
    long long c = 0;
    for (const auto& w : ws) c += w->lp.iterations() - iters0;
    return c;
  };
  // Average LP iterations per tree node so far (the root's and its heuristics' work excluded: it
  // made the first rounds far too long when the root was expensive).
  auto tree_node_cost = [&] {
    long long n = 0;
    for (const auto& w : ws) n += w->nodes;
    return n < 2 * V ? 100.0 : std::max(1.0, static_cast<double>(tree_clock()) / static_cast<double>(n));
  };
  long long job_ids = 0, last_clock = tree_clock();
  // FJ effort is released for the tree's LP work only: releasing the root heuristics' work in the
  // first round made the search wait ~0.5 s for FJ there (cflp_medium).
  fj_iters_mark_ = lp_iters_.load();

  while (!stop_.load()) {
    Clock::time_point ts = Clock::now();
    // Hand out nodes in deterministic (best-bound) order with state snapshots.
    // Batch: at least `batch` nodes, and about twice the nodes a task's budget pays for (a task that
    // runs out of nodes ends early and leaves its thread idle at the barrier).
    // Under memory pressure only the first `use` workers get nodes; the others give their plunge back.
    int assigned_count = 0;
    const int use = project();
    hunt_round = hunt_on_.load();
    for (int t = use; t < V; ++t) {
      if (carried[t]) pool_->push(std::move(carry[t]));
      carried[t] = 0;
    }
    const double node_cost = tree_node_cost();
    const int want = std::clamp(static_cast<int>(2.0 * static_cast<double>(round_budget) / node_cost), batch, 256);
    const int per = batch <= 0 ? 1 : std::max<int>(1, std::min<int>(want, static_cast<int>(pool_->size()) / use));
    for (int k = 0; k < per; ++k) {
      for (int t = 0; t < use; ++t) {
        Node n;
        if (!pool_->try_pop(cutoff_.load(), &n, hunt_round)) break;
        assigned[t].push_back(std::move(n));
      }
    }
    for (int t = 0; t < V; ++t) {
      if (carried[t] && carry[t].bound >= cutoff_.load()) {
        tw_.close(carry[t].depth);
        carried[t] = 0;  // pruned meanwhile
      }
      pool_->set_worker_bound(t, kInf);
      has[t] = !assigned[t].empty() || carried[t];
      assigned_count += has[t];
      idle_slots += !has[t];
    }
    if (assigned_count == 0) break;
    set_caps(assigned_count);
    const int free_slots = std::max(0, max_jobs - static_cast<int>(jobs.size()));
    for (int t = 0; t < V; ++t) {
      if (!has[t]) continue;
      Worker& w = *ws[t];
      w.cutoff = cutoff_.load();
      w.incumbent = incumbent_.load();
      w.iters_base = lp_iters_.load();
      w.dive_base = dive_iters_.load();
      w.dive_iters = 0;
      // Free job slots go to the workers in rotating order.
      w.lns.may_start = (t - rounds % V + V) % V < free_slots;
      w.found.clear();
      w.pc_log.clear();
      w.pushed.clear();
    }
    // MILP_NODE_LP_CAP: the tasks' shares of the work left to the limit (rounded up: each at least 1).
    task_left = node_cap_ >= 0 && opts_.work_stop >= 0 ? (std::max(0LL, opts_.work_stop - work::now()) + V - 1) / V : -1;
    ++rounds;
    const Clock::time_point tp = Clock::now();
    serial += secs(ts, tp);
    {
      std::lock_guard<std::mutex> lk(mu);
      next_task = 0;
      tasks_done = 0;
    }
    cv.notify_all();
    {
      // The main thread takes node tasks only (never a job: it runs the barrier).
      if (det_delay_us > 0) {
        const unsigned long long h = (static_cast<unsigned long long>(rounds) + 1) * 0x9E3779B97F4A7C15ULL ^ det_delay_seed;
        if (det_delay_seed == 0 || ((h >> 29) & 1)) std::this_thread::sleep_for(std::chrono::microseconds(det_delay_us));
      }
      std::unique_lock<std::mutex> lk(mu);
      while (next_task < V) {
        const int v = next_task++;
        lk.unlock();
        const double el = has[v] ? work(v) : 0.0;
        lk.lock();
        tbusy[0] += el;
        ++tasks_done;
      }
      cv.wait(lk, [&] { return tasks_done == V; });
    }
    ts = Clock::now();
    par_wall += secs(tp, ts);
    if (trace) {
      std::fprintf(stderr, "R %lld budget %lld wall %.4f", rounds, round_budget, secs(tp, ts));
      for (int t = 0; t < V; ++t) {
        std::fprintf(stderr, " | %.4f n%lld it%lld sub%.4f", tr_busy[t], tr_nodes[t], tr_iters[t], tr_sub[t]);
        tr_busy[t] = 0.0, tr_nodes[t] = 0, tr_iters[t] = 0, tr_sub[t] = 0.0;
      }
      std::fprintf(stderr, " | jobs %zu\n", jobs.size());
    }
    // Merge results in worker order.
    for (int t = 0; t < V; ++t) {
      Worker& w = *ws[t];
      if (!has[t]) continue;
      work::add(w.round_work);
      w.round_work = 0;
      below_merge(w);  // MILP_INC_BELOW_BOUND: its points meet their own verdicts again in try_incumbent
      for (auto& f : w.found) try_incumbent(f.x, f.source, kInf, nullptr, f.own, f.own);
      for (auto& [j, dir, g] : w.pc_log) pc_.update(j, dir, g);
      for (auto& [j, dir, g] : w.inf_log) pc_.update_inference(j, dir, g);
      w.inf_log.clear();
      for (auto& [j, dir, c] : w.cut_log) pc_.update_cutoff(j, dir, c);
      w.cut_log.clear();
      for (auto [dir, inf] : w.leaf_log) pc_.update_leaf(dir, inf);
      w.leaf_log.clear();
      for (auto& [j, dir, g] : w.anc_log) pc_.update_anc(j, dir, g);
      w.anc_log.clear();
      for (const auto& cols : w.conf_bumps) pc_.bump_conflict(cols);
      w.conf_bumps.clear();
      for (Node& n : w.pushed) pool_->push(std::move(n));
      if (use_pool_ && !w.pool_used.empty()) {
        std::lock_guard<std::mutex> lk(ncp_mu_);
        pool_flush_used(w);
      }
      if (!w.new_cuts.empty() && use_pool_) {
        pool_publish(w.new_cuts, nullptr);
        w.new_cuts.clear();
      } else if (!w.new_cuts.empty()) {
        std::lock_guard<std::mutex> lk(gcut_mu_);
        for (Cut& c : w.new_cuts) gcuts_.push_back(std::move(c));
        w.new_cuts.clear();
      }
      for (const auto& c : w.new_conflicts) publish_conflict(c);
      w.new_conflicts.clear();
      w.found.clear();
      w.pushed.clear();
      if (carried[t]) pool_->set_worker_bound(t, carry[t].bound);
    }
    // Sub-MIP jobs: results that are due enter (in publication order), then the new jobs are
    // published (in worker order; beyond max_jobs pending ones they are dropped).
    if (async_jobs_) {
      const long long clock = tree_clock();
      // The round's LP work / T, at most one thread's rate. A finished job counts as pending until it enters
      // while its thread does tree work, so the round's work / (T - pending jobs) (MILP_DET_JOB_SHARE=0) can
      // credit a running job with several threads' work per round, and the barrier then waits for it. With
      // MILP_DET_JOB_FACTOR 2: server deterministic A/B (4 threads, core, 2 seeds) 0.973 [0.955, 0.989].
      static const int share_mode = static_cast<int>(knob("MILP_DET_JOB_SHARE", 1));
      const double share = static_cast<double>(clock - last_clock) /
                           (share_mode == 1 ? T : std::max<int>(1, T - static_cast<int>(jobs.size())));
      last_clock = clock;
      const Clock::time_point tw = Clock::now();
      std::vector<std::shared_ptr<SubMipJob>> keep;
      for (auto& job : jobs) {
        job->credit += share;
        const long long due = static_cast<long long>(job->credit / job_factor);
        // The job enters now iff its final LP iterations are <= due. Its progress only grows, so
        // progress > due settles "not now" without waiting for the end.
        bool enter;
        {
          const Clock::time_point tj = Clock::now();
          std::unique_lock<std::mutex> lk(mu);
          const bool waits = !job->done.load() && job->progress.load() <= due;
          while (!job->done.load() && job->progress.load() <= due) cv.wait_for(lk, std::chrono::milliseconds(1));
          enter = job->done.load() && job->progress.load() <= due;
          if (waits) {
            // Statistics: the wait ended with the job entering, finished above its due point, or still running.
            const int k = enter ? 0 : job->done.load() ? 1 : 2;
            ++jw_n[k];
            jw_s[k] += secs(tj, Clock::now());
          }
        }
        if (!enter) {
          keep.push_back(std::move(job));
          continue;
        }
        Worker& w = *ws[job->origin];
        work::add(job->work);
        det_jobs_heap_ += job->heap.load();
        for (auto& [x, src] : job->sols) try_incumbent(x, src);
        const bool may_start = w.lns.may_start;
        w.lns = job->st;  // the statistics and neighbourhood sizes the job adapted
        w.lns.may_start = may_start;
        w.lns.pending = false;
        ++w.sub_runs;
        w.t_sub += job->seconds;
        job_secs += job->seconds;
        ++jobs_run;
      }
      jobs.swap(keep);
      job_wait += secs(tw, Clock::now());
      for (int t = 0; t < V; ++t) {
        Worker& w = *ws[t];
        for (auto& job : w.new_jobs) {
          if (static_cast<int>(jobs.size()) >= max_jobs) {
            w.lns.pending = false;  // dropped: the worker decides again after its next kGap nodes
            ++jobs_dropped;
            continue;
          }
          job->id = job_ids++;
          jobs.push_back(job);
          std::lock_guard<std::mutex> lk(mu);
          job_queue.push_back(std::move(job));
        }
        w.new_jobs.clear();
      }
      cv.notify_all();
    }
    // FJ: take its solutions found up to the previous sync (it keeps running meanwhile); release
    // effort in proportion to this round's LP work.
    {
      const Clock::time_point tf = Clock::now();
      static const double fj_rate = knob("MILP_FJ_RATE", 1.0);
      fj_sync(static_cast<long long>(fj_rate * static_cast<double>(lp_iters_.load() - fj_iters_mark_) * p_.num_rows()),
              true);
      fj_wait += secs(tf, Clock::now());
    }
    det_lb_ = pool_->lower_bound();
    if (det_lb_ < kInf && !gap_closed(det_lb_)) band_ray_judge();  // a search that this round finished keeps its answer
    hunt_update(det_lb_, timer_.elapsed());
    fj_iters_mark_ = lp_iters_.load();
    if (params_.node_limit >= 0 && nodes_.load() >= params_.node_limit) {
      if (stop_reason_ == Status::Unknown) stop_reason_ = Status::NodeLimit;
      stop_ = true;
    }
    memory_control(true);
    if (memory_exceeded(true)) {
      if (stop_reason_ == Status::Unknown) {
        stop_reason_ = Status::MemoryLimit;
        log_memory_stop();
      }
      stop_ = true;
    }
    // The work limit before the clock (a round that reaches both stops at its work limit in every run), unless
    // the round closed the gap.
    if (!gap_closed(pool_->lower_bound())) work_stop_check(work::now());
    if (timer_.elapsed() > params_.time_limit) {
      if (stop_reason_ == Status::Unknown) stop_reason_ = Status::TimeLimit;
      stop_ = true;
    }
    if (gap_closed(pool_->lower_bound()) || soft_grid_closes()) stop_ = true;
    check_tree_restart(true);
    poll_race();
    // ~round_nodes average nodes of work per thread per round, split over its virtual workers.
    round_budget = std::clamp<long long>(static_cast<long long>(round_nodes * T / V * tree_node_cost()), 200 * T / V,
                                         50000);
    if (trace) {
      // The shared state after the round's merge (no times: equal in every run).
      std::fprintf(stderr, "RS %lld inc %.17g lb %.17g open %zu work %lld lpit %lld nodes %lld jobs_run %lld jobq %zu"
                   " fjc %lld held %lld miss %lld\n", rounds, incumbent_.load(), pool_->lower_bound(), pool_->size(),
                   static_cast<long long>(work::now()), lp_iters_.load(), nodes_.load(), jobs_run, jobs.size(),
                   fj_counted_, ncp_held_nnz_.load(), ncp_held_miss_.load());
    }
    maybe_log(false);
    serial += secs(ts, Clock::now());
  }
  for (int t = 0; t < V; ++t) {
    pool_->set_worker_bound(t, kInf);
    if (carried[t]) pool_->push(std::move(carry[t]));  // unfinished: keeps the final bound right
  }
  // Jobs that have not entered are discarded (stopped; their results would be timing dependent).
  {
    std::unique_lock<std::mutex> lk(mu);
    for (auto& job : jobs) job->stop = true;
    jobs_discarded = static_cast<long long>(jobs.size());
    job_queue.clear();
    cv.wait(lk, [&] {
      for (auto& job : jobs) {
        if (job->started && !job->done.load()) return false;
      }
      return true;
    });
    quit = true;
  }
  cv.notify_all();
  for (auto& th : threads) th.join();
  async_jobs_ = false;
  // Round statistics: busy = time in node processing, idle = threads waiting at the round barrier
  // (for the last task of the round), serial = hand-out, merge, FJ sync and checks.
  static const bool det_stats = std::getenv("MILP_DET_STATS") != nullptr;
  if (det_stats || log_.verbosity() >= 2) {
    double tot_busy = 0.0;
    for (double b : tbusy) tot_busy += b;
    const double cap = par_wall * T;
    log_.log(det_stats ? 0 : 2,
             "DET %d tasks, rounds %lld nodes/round %.1f  parallel %.2fs busy %.0f%% idle %.0f%% (empty tasks %lld)"
             "  serial %.2fs (FJ wait %.2fs, job wait %.2fs)  jobs %lld (%.2fs) dropped %lld discarded %lld"
             "  memory-capped rounds %lld\n",
             V, rounds, rounds ? static_cast<double>(nodes_.load()) / static_cast<double>(rounds) : 0.0, par_wall,
             cap > 0 ? 100.0 * tot_busy / cap : 0.0, cap > 0 ? 100.0 * (cap - tot_busy) / cap : 0.0, idle_slots, serial,
             fj_wait, job_wait, jobs_run, job_secs, jobs_dropped, jobs_discarded, capped_rounds);
    log_.log(det_stats ? 0 : 2, "DET   job waits: %lld entered %.2fs, %lld finished above their due point %.2fs, %lld still "
             "running %.2fs\n", jw_n[0], jw_s[0], jw_n[1], jw_s[1], jw_n[2], jw_s[2]);
    for (int t = 0; t < V; ++t) {
      log_.log(det_stats ? 0 : 2, "DET   worker %d: %lld nodes, busy %.2fs (dives %.2fs, sub-MIPs %.2fs), %lld LP iters\n",
               t, wnodes[t], busy[t], ws[t]->t_dive, ws[t]->t_sub, ws[t]->lp.iterations());
    }
  }
}

void Search::fj_start() {
  static const bool disabled = std::getenv("MILP_NO_FJ") != nullptr;
  if (disabled || !opts_.feasibility_jump || !opts_.sub_mip_heuristics || is_finite(opts_.cutoff)) return;
  if (std::find(p_.is_int.begin(), p_.is_int.end(), 1) == p_.is_int.end()) return;
  fj_sync_ = params_.deterministic;
  fj_work_budget_ = fj_sync_ && opts_.work_stop >= 0 ? std::max(0LL, opts_.work_stop - work::now()) : -1;
  fj_allowed_ = static_cast<long long>(knob("MILP_FJ_FIRST_RELEASE", 1000000));
  fj_thread_ = std::thread(inherit_interrupt([this] {
    // Its heap counts apart (memcount_): how far it ran by a barrier depends on timing.
    heap::Redirect hr(&fj_heap_);
    FjLimits lim;
    // ~3e8 effort units per second; stops early once it stops making progress.
    lim.effort = 10000000000LL;
    lim.stall_effort = 300000000LL;
    // MILP_FJ_REPORT = e (default 3e7; 0: every improving point; default mode only, deterministic mode takes points at
    // its syncs): after the first, FJ reports its best point at most every e effort units (~0.1 s) and at its end, as
    // local MIP does (MILP_LMIP_REPORT): savsched1's 2335 improving points cost 8.4 s of incumbent checks. Server A/B
    // (core, 4 seeds, 120 s, 2 threads): 0.986 [0.955, 1.019], solved 218 -> 219 of 252, WRONG 0.
    lim.report_effort = fj_sync_ ? 0 : static_cast<long long>(knob("MILP_FJ_REPORT", 3e7));
    const double deadline =
        fj_sync_ ? kInf
                 : timer_.elapsed() + std::min(30.0, 0.25 * std::max(0.0, params_.time_limit - timer_.elapsed()));
    lim.stop = &fj_stop_;
    long long base = 0;  // effort of the earlier attempts
    // Work count only (fj_sync): the work units by which 3 x the effort overstates the parts not in FJ's units
    // (the conflict search's effort counts 1 per unit, the early sub-MIPs' LP work is in this thread's own units),
    // and this thread's work units at the start.
    long long discount = 0;
    const long long units0 = work::now();
    // The search's work stop (fj_work_budget_, T-0315) as this thread's work stop for the sub-MIPs below: the
    // count at which the helper's work as fj_sync counts it (as at its end) reaches the budget.
    auto budget_stop = [&]() -> long long {
      if (fj_work_budget_ < 0) return -1;
      const long long point = 3 * base - discount + (work::now() - units0);
      return work::now() + std::max(0LL, fj_work_budget_ - point);
    };
    if (fj_sync_) {
      lim.checkpoint = [this, &base, &discount, units0](long long e) {
        e += base;
        const long long units = work::now() - units0;
        std::unique_lock<std::mutex> lk(fj_mu_);
        fj_effort_ = e;
        fj_discount_ = discount;
        fj_unit_work_ = units;
        if (e >= fj_allowed_) {
          fj_cv_.notify_all();
          fj_cv_.wait(lk, [&] { return e < fj_allowed_ || fj_stop_.load(); });
        }
        return !fj_stop_.load();
      };
    }
    auto publish = [this](const std::vector<double>& x, const char* src) {
      if (!fj_sync_) {
        try_incumbent(x, src);
        return;
      }
      std::lock_guard<std::mutex> lk(fj_mu_);
      fj_found_.push_back({fj_post_stamp_ >= 0 ? fj_post_stamp_ : fj_effort_, x, src});
    };
    std::vector<double> best, closest;
    double best_obj = kInf;
    // FPR's point (MILP_FPR) starts as the best one: local MIP and FJ then keep only better points,
    // FJ makes one attempt and the repair sub-MIP is skipped. Its continuous part is LP-optimal
    // already (no polish).
    bool polished = false;
    if (fpr_run_lp_free(publish, deadline, best)) best_obj = p_.objective(best) - p_.offset, polished = true;
    long long min_viol = -1;
    // One FJ attempt (seed a: params_.seed + 1000003 a), keeping the best point and the closest
    // infeasible one.
    auto fj_attempt = [&](int a) {
      lim.seed = params_.seed + 1000003u * static_cast<unsigned>(a);
      lim.time_limit = deadline - timer_.elapsed();
      if (lim.time_limit <= 0.0) return false;
      FjStats st;
      feasibility_jump(p_, lim, [&](const std::vector<double>& x, double obj) {
        log_.log(3, "  FJ: solution %.10g at %.2fs\n", p_.display_sense * (obj + p_.offset), timer_.elapsed());
        if (obj >= best_obj) return;
        best = x;
        best_obj = obj;
        polished = false;
        publish(x, "feasibility jump");
      }, &st);
      base += st.effort;
      log_.log(2, "  FJ: %d solutions, %lld moves, min violated %lld, effort %lld, %.2fs\n", st.solutions, st.moves,
               st.min_violated, st.effort, timer_.elapsed());
      if (best.empty() && !st.closest.empty() && (min_viol < 0 || st.min_violated < min_viol)) {
        min_viol = st.min_violated;
        closest = std::move(st.closest);
      }
      return true;
    };
    // The conflict search (heuristics/cdsearch.hpp; models with integer columns only): a depth-first search
    // without the LP that learns a clause from every dead end. MILP_CDS: 0 = off; 1 = after the local
    // searches found nothing, with the work budget MILP_CDS_EFFORT (5e9, 5-20 s on this helper thread);
    // 2 (default since 2026-11-15) = also a short pass before them (MILP_CDS_FIRST, 1e9). On the 102
    // pure-integer benchmark instances, two seed sets: final primal gap -0.022 and -0.020, time ratio 0.974
    // and 1.001; on the 240 set 0.995, a solution on 4-6 more instances. bnatt400 needs 3.4e8 (0.7 s) and
    // gfd-schedulen180f7d50m30k18 9.4e8 (2.5 s) to a point, where every other heuristic and 120 s of search
    // find none. MILP_CDS_HINT=1: start from the local searches' closest point instead of the lower bounds.
    static const int cds_mode = static_cast<int>(knob("MILP_CDS", 2));
    auto cds_run = [&](long long effort, unsigned seed) {
      static const bool cds_hint = knob("MILP_CDS_HINT", 0) > 0;
      CdsLimits cl;
      cl.effort = effort;
      cl.seed = seed;
      cl.stop = &fj_stop_;
      if (!fj_sync_) cl.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());
      if (cds_hint && !closest.empty()) cl.hint = &closest;
      CdsStats cs;
      std::vector<double> x;
      const double t0 = timer_.elapsed();
      const bool ok = conflict_search(p_, cl, x, &cs);
      base += cs.effort;
      discount += 2 * cs.effort;  // ~1.4e9 effort units per second, FJ's ~3e8
      if (cs.applicable) {
        log_.log(2, "  conflict search: %s, %lld decisions, %lld conflicts (%.1f literals), %lld restarts, effort %lld, %.2fs\n",
                 ok ? "found" : cs.infeasible ? "failed (no point exists)" : "failed", cs.decisions, cs.conflicts,
                 cs.learned ? static_cast<double>(cs.lits) / static_cast<double>(cs.learned) : 0.0, cs.restarts,
                 cs.effort, timer_.elapsed() - t0);
      }
      if (ok) {
        best = x, best_obj = p_.objective(x) - p_.offset;
        publish(x, "conflict search");
      }
    };
    if (cds_mode >= 2 && best.empty() && !fj_stop_.load()) {
      cds_run(static_cast<long long>(knob("MILP_CDS_FIRST", 1e9)), params_.seed);
    }
    // MILP_FJ_FIRST=1 (opt-in): the first FJ attempt runs before local MIP instead of after it. FJ
    // stops after ~1 s without progress; local MIP without a solution restarts until its whole budget
    // is used (5-10 s, longer on a loaded machine), and FJ, which finds neos-3381206-awhea's first
    // points in < 1 s, then only starts after that (no incumbent during the root).
    static const bool fj_first = knob("MILP_FJ_FIRST", 0) > 0;
    if (fj_first && !fj_stop_.load()) fj_attempt(0);
    // Local-MIP style search first (heuristics/lmip.hpp): it finds feasible points where FJ does
    // not and improves them with lift / breakthrough moves. MILP_LMIP=<effort budget> (default 3e9,
    // ~5-10 s; 0 = off).
    static const double lmip_effort = knob("MILP_LMIP", 3e9);
    if (lmip_effort > 0 && !fj_stop_.load()) {
      LocalMipLimits ll;
      ll.effort = static_cast<long long>(lmip_effort);
      // MILP_LMIP_REPORT = e (default 3e7 effort units, ~0.1 s; 0: every point): after the first point, a better
      // one is reported once e effort has passed since the last report (the best point then, and at the end).
      // Local MIP walks through long chains of slightly better feasible points: roll3000 reported 40874 points
      // in 2 s (25904 new incumbents, 0.29 apart), each a pass over the matrix in the search, the incumbent
      // checks, root reduced-cost fixing and objective propagation, and a callback / trace / log entry.
      // Opportunistic mode only: in deterministic mode the effort until the next report can be many rounds of a
      // small model, and the points enter at the syncs anyway.
      ll.report_effort = fj_sync_ ? 0 : static_cast<long long>(knob("MILP_LMIP_REPORT", 3e7));
      ll.stall_effort = static_cast<long long>(knob("MILP_LMIP_STALL", 5e8));
      ll.stall_restart = true;  // no solution yet: random restarts until the budget is used
      ll.seed = params_.seed;
      ll.stop = &fj_stop_;
      ll.checkpoint = lim.checkpoint;
      ll.time_limit = deadline - timer_.elapsed();
      LocalMipStats st;
      local_mip(p_, ll, [&](const std::vector<double>& x, double obj) {
        log_.log(3, "  LMIP: solution %.10g at %.2fs\n", p_.display_sense * (obj + p_.offset), timer_.elapsed());
        if (obj < best_obj) best = x, best_obj = obj, polished = false;
        publish(x, "local mip");
      }, &st);
      base += st.effort;
      log_.log(2, "  LMIP: %d solutions, %lld steps, %lld lifts, min violated %lld, effort %lld, %.2fs\n",
               st.solutions, st.steps, st.lift_moves, st.min_violated, st.effort, timer_.elapsed());
      if (best.empty() && !st.closest.empty() && (min_viol < 0 || st.min_violated < min_viol)) {
        min_viol = st.min_violated;
        closest = std::move(st.closest);
      }
    }
    // Without a solution FJ stalls after ~1 s; fresh seeds often succeed where one failed. One
    // attempt also after a local-MIP solution (its objective row sometimes does better).
    // (With MILP_FJ_FIRST the first attempt ran already: more only while nothing was found.)
    constexpr int kAttempts = 8;
    for (int a = fj_first ? 1 : 0; a < kAttempts && (a == 0 || best.empty()) && !fj_stop_.load(); ++a) {
      if (a > 0 && !fj_sync_ && is_finite(incumbent_.load())) break;  // another heuristic succeeded
      if (!fj_attempt(a)) break;
    }
    {
      // Later solutions are stamped with the total effort (>= the last checkpoint); the progress the
      // syncs wait for stays at the last checkpoint until done.
      std::lock_guard<std::mutex> lk(fj_mu_);
      fj_post_stamp_ = std::max(base, fj_effort_);
    }
    // No solution from the local searches: the conflict search with its full budget.
    if (cds_mode > 0 && best.empty() && !fj_stop_.load() && (fj_sync_ || !is_finite(incumbent_.load()))) {
      cds_run(static_cast<long long>(knob("MILP_CDS_EFFORT", 5e9)), params_.seed + 1u);
    }
    // Deterministic mode: no wall-clock caps on the sub-MIPs (a binding cap would be timing dependent).
    auto sub_time = [this] {
      const double rem = std::max(0.0, params_.time_limit - timer_.elapsed());
      return fj_sync_ ? rem : std::min(10.0, 0.1 * rem);
    };
    // No solution: repair the point with the fewest violated rows in a sub-MIP.
    if (best.empty() && !closest.empty() && !fj_stop_.load() && std::getenv("MILP_NO_FJ_REPAIR") == nullptr) {
      SubMipLimits sl = sub_limits();
      sl.node_limit = 1000;
      sl.time_limit = sub_time();
      if (fj_sync_) sl.iteration_limit = 100000;
      else sl.stop = &fj_stop_;  // the search may end (restart) while this sub-MIP runs
      SubMipStats ss;
      sl.stats = &ss;
      std::vector<double> sol;
      work::StopScope ws(budget_stop());
      const bool ok = repair(p_, closest, kInf, sl, sol);
      log_.log(2, "  FJ repair: %s, fixed %d/%d, %.2fs\n", ok ? "found" : "failed", ss.fixed, ss.ints,
               timer_.elapsed());
      if (ok) publish(sol, "feasibility jump + repair");
    }
    // Polish: re-solve the continuous part with the integers fixed.
    if (!best.empty() && !polished && !fj_stop_.load() &&
        std::find(p_.is_int.begin(), p_.is_int.end(), 0) != p_.is_int.end()) {
      std::vector<double> lb = p_.col_lb, ub = p_.col_ub, sol;
      for (Index j = 0; j < p_.num_cols(); ++j) {
        if (p_.is_int[j]) lb[j] = ub[j] = best[j];
      }
      SubMipLimits sl = sub_limits();
      sl.node_limit = 10;
      sl.time_limit = sub_time();
      if (fj_sync_) sl.iteration_limit = 100000;
      work::StopScope ws(budget_stop());
      if (solve_sub_mip(p_, lb, ub, kInf, sl, sol)) publish(sol, "feasibility jump + LP");
    }
    // Opportunistic mode: while the root node is still being processed (long root LPs), improve
    // the incumbent with mutation sub-MIPs on this otherwise idle thread. With MILP_ROOT_HEUR_RULE's root
    // heuristics beside the tree, until they end (early_lns_open_): the root ended sooner, and on
    // neos-960392 these sub-MIPs, not the root heuristics, find the optimum.
    if (!fj_sync_ && std::getenv("MILP_NO_EARLY_LNS") == nullptr) {
      double fix = 0.7;
      for (unsigned seq = 0; !fj_stop_.load() && (!root_done_.load() || early_lns_open_.load()); ++seq) {
        const double rem = params_.time_limit - timer_.elapsed();
        std::vector<double> inc, sol;
        incumbent_x_global(inc);
        if (inc.empty() || rem < 1.0) break;
        SubMipLimits sl = sub_limits();
        sl.node_limit = 500;
        sl.time_limit = std::min(5.0, 0.05 * rem);
        sl.stop = &fj_stop_;  // the search may end (restart) while this sub-MIP runs
        SubMipStats ss;
        sl.stats = &ss;
        const unsigned seed = params_.seed * 7919u + 104729u + seq;
        const bool ok = mutation(p_, inc, fix, seed, incumbent_.load() + p_.offset, sl, sol);
        if (ss.solves == 0) break;
        if (ok && try_incumbent(sol, "mutation")) continue;
        fix = ss.exhausted ? std::max(0.2, fix - 0.1) : std::min(0.95, fix + 0.05);
      }
    }
    // Deterministic mode (MILP_DET_EARLY_LNS = effort budget, opt-in): the same mutation sub-MIPs from this
    // helper's own best point, on the helper's effort clock: a sub-MIP's LP work (DualSimplex::work(), about 1 ns
    // per unit as the effort units) is added when it ends, its solution is stamped with that total and the
    // helper waits at the allowance before each one. Stops after 8 sub-MIPs in a row without an improvement.
    static const double det_early_lns = knob("MILP_DET_EARLY_LNS", 0);
    if (fj_sync_ && det_early_lns > 0 && !best.empty() && lim.checkpoint) {
      std::vector<double> cur = best;
      double cur_obj = p_.objective(cur) - p_.offset;
      double fix = 0.7;
      long long spent = 0;
      int fails = 0;
      for (unsigned seq = 0; !fj_stop_.load() && static_cast<double>(spent) < det_early_lns && fails < 8; ++seq) {
        {
          // The allowance: as lim.checkpoint, with the total effort so far.
          const long long units = work::now() - units0;
          std::unique_lock<std::mutex> lk(fj_mu_);
          fj_effort_ = base;
          fj_discount_ = discount;
          fj_unit_work_ = units;
          if (base >= fj_allowed_) {
            fj_cv_.notify_all();
            fj_cv_.wait(lk, [&] { return base < fj_allowed_ || fj_stop_.load(); });
          }
        }
        if (fj_stop_.load()) break;
        SubMipLimits sl = sub_limits();
        sl.node_limit = 500;
        sl.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());
        sl.work_limit = static_cast<long long>(knob("MILP_DET_EARLY_LNS_WORK", 1e9));
        sl.stop = &fj_stop_;
        SubMipStats ss;
        sl.stats = &ss;
        const unsigned seed = params_.seed * 7919u + 104729u + seq;
        std::vector<double> sol;
        const bool ok = mutation(p_, cur, fix, seed, cur_obj + p_.offset, sl, sol);
        if (ss.solves == 0) break;
        const long long used = std::max<long long>(ss.lp_work, 1000000);
        base += used;
        discount += 3 * used;  // its work is in this thread's units
        spent += used;
        {
          std::lock_guard<std::mutex> lk(fj_mu_);
          fj_post_stamp_ = base;
        }
        const double obj = ok ? p_.objective(sol) - p_.offset : kInf;
        log_.log(3, "  early LNS %u: %s, fix %.2f, work %lld, %.2fs\n", seq, ok ? "found" : "no", fix, ss.lp_work,
                 timer_.elapsed());
        if (ok && obj < cur_obj) {
          cur = sol;
          cur_obj = obj;
          publish(sol, "mutation");
          fails = 0;
          continue;
        }
        ++fails;
        fix = ss.exhausted ? std::max(0.2, fix - 0.1) : std::min(0.95, fix + 0.05);
      }
    }
    // Opportunistic mode, during the tree: local MIP from each new incumbent (found by others), with
    // the incumbent as cutoff; at most MILP_LMIP_TREE (default 5%) of the elapsed time.
    static const double tree_share = knob("MILP_LMIP_TREE", 0.05);
    if (!fj_sync_ && lmip_effort > 0 && tree_share > 0) {
      double tried = kInf, spent = 0.0;
      for (unsigned seq = 1; !fj_stop_.load(); ++seq) {
        {
          std::unique_lock<std::mutex> lk(fj_mu_);
          fj_cv_.wait_for(lk, std::chrono::milliseconds(200), [&] { return fj_stop_.load(); });
        }
        const double inc_obj = incumbent_.load();
        if (fj_stop_.load() || !is_finite(inc_obj) || inc_obj >= tried) continue;
        if (spent > tree_share * timer_.elapsed()) continue;
        std::vector<double> inc;
        incumbent_x_global(inc);
        if (inc.empty()) continue;
        const double t0 = timer_.elapsed();
        LocalMipLimits ll;
        ll.effort = static_cast<long long>(knob("MILP_LMIP_TREE_EFFORT", 3e8));
        ll.stall_effort = ll.effort / 3;
        ll.report_effort = static_cast<long long>(knob("MILP_LMIP_REPORT", 3e7));
        ll.seed = params_.seed + 7919u * seq;
        ll.stop = &fj_stop_;
        ll.start = &inc;
        ll.cutoff = inc_obj;
        ll.time_limit = std::max(0.0, params_.time_limit - t0);
        LocalMipStats st;
        double found = kInf;
        local_mip(p_, ll, [&](const std::vector<double>& x, double obj) {
          found = obj;
          try_incumbent(x, "local mip");
        }, &st);
        tried = std::min(inc_obj, found);
        spent += timer_.elapsed() - t0;
        log_.log(3, "  LMIP from incumbent: %d solutions, effort %lld, %.2fs\n", st.solutions, st.effort,
                 timer_.elapsed());
      }
    }
    const long long units = work::now() - units0;
    std::lock_guard<std::mutex> lk(fj_mu_);
    fj_final_effort_ = std::max(base, fj_effort_);
    fj_final_discount_ = discount;
    fj_final_units_ = units;
    fj_done_ = true;
    fj_cv_.notify_all();
  }));
}

bool Search::fpr_run_lp_free(const std::function<void(const std::vector<double>&, const char*)>& publish,
                             double deadline, std::vector<double>& point) {
  // Opt-in (MILP_FPR=1) until the end-to-end A/B; a deterministic work budget (~0.25 s at most,
  // usually far less).
  static const bool enabled = knob("MILP_FPR", 0.0) != 0.0;
  if (!enabled) return false;
  FprLimits fl;
  fl.effort = static_cast<long long>(knob("MILP_FPR_EFFORT", 5e7));
  fl.seed = params_.seed;
  fl.stop = &fj_stop_;
  if (!fj_sync_) fl.time_limit = std::max(0.0, deadline - timer_.elapsed());
  FprStats fs;
  std::vector<double> x;
  const double t0 = timer_.elapsed();
  const bool ok = fix_propagate_repair(p_, fl, x, &fs);
  log_.log(2, "  FPR: %s%s%s, %d runs, %lld nodes, %lld repairs, effort %lld, %.2fs\n", ok ? "found by " : "failed",
           ok ? fs.strategy : "", fs.infeasible ? " (infeasible)" : "", fs.runs, fs.nodes, fs.repairs, fs.effort,
           timer_.elapsed() - t0);
  if (!ok) return false;
  publish(x, "fix-propagate-repair");
  point = std::move(x);
  return true;
}

bool Search::fpr_run_lp(const std::vector<double>& lp_x, std::vector<double>& sol) {
  if (!opts_.sub_mip_heuristics || static_cast<Index>(lp_x.size()) < p_.num_cols()) return false;
  FprLimits fl;
  fl.effort = static_cast<long long>(knob("MILP_FPR_LP_EFFORT", 5e7));
  fl.seed = params_.seed + 7u;
  fl.lp_x = &lp_x;
  fl.strategies = fpr_lp_portfolio();
  static const bool det_deadline = knob("MILP_DET_DEADLINE", 1) > 0;
  if (!params_.deterministic) {
    fl.time_limit = std::max(0.0, std::min(10.0, params_.time_limit - timer_.elapsed()));
  } else if (det_deadline) {
    fl.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());  // the run's deadline only (solve_fixed_ints)
  }
  FprStats fs;
  const double t0 = timer_.elapsed();
  const bool ok = fix_propagate_repair(p_, fl, sol, &fs);
  log_.log(3, "  root FPR (LP): %s%s, %d runs, effort %lld, %.2fs\n", ok ? "found by " : "failed", ok ? fs.strategy : "",
           fs.runs, fs.effort, timer_.elapsed() - t0);
  return ok;
}

void Search::fj_sync(long long release, bool lag) {
  if (!fj_sync_ || !fj_thread_.joinable()) return;
  std::vector<FjFound> found;
  {
    std::unique_lock<std::mutex> lk(fj_mu_);
    // Every solution stamped below `target` has been published once FJ passed a checkpoint at or
    // beyond it (or finished): the solutions taken do not depend on thread timing.
    const long long target = lag ? fj_prev_allowed_ : fj_allowed_;
    // Up to the time limit (or an interrupt): a run that reaches it is not deterministic anyway, and the helper's
    // moves can be slow (gfd-schedulen180f7d50m30k18, deterministic, 12 runs at a time: the root LP waited for its
    // syncs past the limit and was killed at 144 s of 120).
    // No time limit (or ~30 years): no deadline (an infinite duration would overflow the clock's integer one).
    const double rem = params_.time_limit - timer_.elapsed();
    // On the solver's clock (timer.hpp; scaled with MILP_DEBUG_CLOCK_SCALE), so the wait is for a real duration.
    const auto deadline = rem < 1e9 ? clock_now() + std::chrono::duration_cast<SolverClock::duration>(
                                                        std::chrono::duration<double>(std::max(0.0, rem)))
                                    : SolverClock::time_point::max();
    for (;;) {
      if (fj_done_ || fj_effort_ >= target) break;
      // The time limit or an interrupt: no sync (the caller's LP stops at its own limit check).
      const auto now = clock_now();
      if (interrupted() || now >= deadline) return;
      fj_cv_.wait_for(lk, std::min<SolverClock::duration>(deadline - now, std::chrono::milliseconds(200)));
    }
    // Work count (core/work.hpp): the helper's work at a point that every run sees alike, 3 units per effort unit
    // (FJ and local MIP, ~3e8 per second) less its discount, plus its thread's own units. Not lagged, the helper
    // waits at its first checkpoint at or beyond the target (fj_effort_ is that checkpoint's) or has finished, and
    // this sync waited for that: counted up to there (the root's first sync waits for the conflict search's first
    // pass, up to ~1 s without a checkpoint). Lagged, it may have run on past the target: its effort up to the
    // target at 3 units, unless this sync waited for its end.
    long long effort = fj_counted_, point = -1;
    if (fj_done_ && (!lag || fj_effort_ < target)) {
      effort = fj_final_effort_;
      point = 3 * fj_final_effort_ - fj_final_discount_ + fj_final_units_;
    } else if (!lag) {
      effort = fj_effort_;
      point = 3 * fj_effort_ - fj_discount_ + fj_unit_work_;
    } else if (std::min(target, fj_effort_) > fj_counted_) {
      effort = std::min(target, fj_effort_);
      point = fj_counted_work_ + 3 * (effort - fj_counted_);
    }
    if (point > fj_counted_work_) {
      work::add(point - fj_counted_work_);
      fj_counted_work_ = point;
    }
    fj_counted_ = std::max(fj_counted_, effort);
    auto keep = std::stable_partition(fj_found_.begin(), fj_found_.end(),
                                      [&](const FjFound& f) { return f.stamp >= target; });
    for (auto it = keep; it != fj_found_.end(); ++it) found.push_back(std::move(*it));
    fj_found_.erase(keep, fj_found_.end());
    fj_prev_allowed_ = fj_allowed_;
    static const long long min_release = static_cast<long long>(knob("MILP_FJ_MIN_RELEASE", 100000));
    fj_allowed_ += std::clamp<long long>(release, lag ? min_release : 1000000, 2000000000);
    fj_cv_.notify_all();
  }
  for (auto& f : found) try_incumbent(f.x, f.source);
}

bool Search::work_stop_check(long long count) {
  if (opts_.work_stop < 0 || !params_.deterministic || count < opts_.work_stop) return false;
  std::lock_guard<std::mutex> lk(stop_mu_);
  if (stop_reason_ == Status::Unknown) {
    stop_reason_ = Status::IterationLimit;
    log_.log(1, "Work limit reached\n");
  }
  stop_ = true;
  return true;
}

Status Search::lp_limit_status() {
  if (!work_stopped()) return Status::TimeLimit;
  if (stop_reason_ != Status::IterationLimit) log_.log(1, "Work limit reached\n");
  return Status::IterationLimit;
}

int Search::root_sep_threads() {
  int threads = threads_;
  if (fj_thread_.joinable() && !fj_sync_) {
    std::lock_guard<std::mutex> lk(fj_mu_);
    threads -= fj_done_ ? 0 : 1;
  }
  return std::max(1, threads);
}

void Search::clh_result(int kind, bool found, bool win, double secs) {
  std::lock_guard<std::mutex> lk(clh_mu_);
  ClhKind& k = clh_kind_[kind];
  ++k.calls;
  k.found += found;
  k.wins += win;
  k.secs += secs;
  k.running = false;
  if (win) {
    k.fails = 0;
    k.next = 0;
  } else {
    k.fails = std::min(k.fails + 1, 8);
    k.next = clh_round_.load() + (1 << k.fails);
  }
}

void Search::clh_point(const DualSimplex& lp) {
  const double t_in = timer_.elapsed();
  const int round = clh_round_++;
  if (solved_.load() || stop_.load()) return;
  const double elapsed = std::max(0.0, t_in - t_start_);
  const double left = params_.time_limit - t_in;
  if (left <= 0.0) return;
  const Index n = p_.num_cols();
  const double* x = lp.x();
  bool fractional = false;
  for (Index j = 0; j < n && !fractional; ++j) {
    fractional = p_.is_int[j] && std::abs(x[j] - std::round(x[j])) > 1e-6;
  }
  if (!fractional) return;  // the root node takes an integral LP point itself
  auto due = [&](int kind) {
    std::lock_guard<std::mutex> lk(clh_mu_);
    return !clh_kind_[kind].running && round >= clh_kind_[kind].next;
  };
  // The root thread's own part: below 5% of the root's time so far (plus 5 ms).
  auto inline_ok = [&] { return clh_inline_ <= 0.05 * elapsed + 0.005; };
  if (inline_ok() && due(kClhRound)) {
    std::vector<double> sol;
    const double t0 = timer_.elapsed();
    const bool found = rounding_.run(x, sol);
    const bool win = found && try_incumbent(sol, "cut loop rounding");
    clh_result(kClhRound, found, win, timer_.elapsed() - t0);
    if (!found && due(kClhZi)) {
      const double t1 = timer_.elapsed();
      const bool zf = zi_rounding_.run(x, sol);
      const bool zw = zf && try_incumbent(sol, "cut loop ZI rounding");
      clh_result(kClhZi, zf, zw, timer_.elapsed() - t1);
    }
    clh_inline_ += timer_.elapsed() - t0;
  }
  // Tasks on the threads the root does not use: the search's less this one and the FJ helper's.
  const int slots = std::clamp(threads_ - 2, 0, 2);
  // Memory: a task holds a copy of the LP or of the problem (the root heuristics' estimate).
  const long long est = 2 * (16LL * p_.A.nnz() + 200LL * (static_cast<long long>(p_.num_rows()) + n));
  const double incumbent = incumbent_.load();
  const double task_tl = std::min(left, std::clamp(0.5 * elapsed, 0.2, 5.0));
  for (int s = 0; s < slots; ++s) {
    ClhSlot& slot = clh_slot_[s];
    if (slot.state.load() == 2) {
      slot.th.join();
      slot.state = 0;
    }
    if (slot.state.load() != 0) continue;
    if (opts_.check_resident && mem_limit_bytes() > 0 && resident_bytes() + est > mem_limit_bytes() / 10 * 8) break;
    int kind = -1;
    if (is_finite(incumbent)) {
      if (due(kClhRins)) kind = kClhRins;
      else if (due(kClhDive) && inline_ok()) kind = kClhDive;
      else if (due(kClhRens)) kind = kClhRens;
    } else {
      if (due(kClhRens)) kind = kClhRens;
      else if (due(kClhDive) && inline_ok()) kind = kClhDive;
    }
    if (kind < 0) break;
    {
      std::lock_guard<std::mutex> lk(clh_mu_);
      clh_kind_[kind].running = true;
    }
    slot.state = 1;
    const double cut_obj = incumbent + p_.offset;  // the sub-MIPs' cutoff (with the offset)
    if (kind == kClhDive) {
      const double t0 = timer_.elapsed();
      auto lpc = std::make_shared<DualSimplex>(lp);
      auto inc = std::make_shared<std::vector<double>>();
      if (is_finite(incumbent)) incumbent_x_global(*inc);
      std::shared_ptr<const SparseMatrix> rows = &prop_problem() == &p_ ? prop_rows() : nullptr;
      // Without an incumbent the rules take turns; with one the dive is guided by it.
      static const DiveRule kTurn[] = {DiveRule::Fractional, DiveRule::VectorLength, DiveRule::Coefficient};
      const DiveRule rule = inc->empty() ? kTurn[clh_dive_rule_++ % 3] : DiveRule::Guided;
      DiveLimits lim;
      lim.cutoff = cutoff_.load();
      lim.iteration_budget = std::max<long long>(1000, lp.iterations());
      lim.time_limit = task_tl;
      lim.stop = &clh_stop_;
      clh_inline_ += timer_.elapsed() - t0;
      slot.th = std::thread(inherit_interrupt([this, &slot, lpc, inc, rows, rule, lim] {
        const double t1 = timer_.elapsed();
        lpc->set_weight_threads(1);
        DomainPropagator prop(p_, rows);
        std::vector<double> sol;
        long long iters = 0;
        DiveOutcome out;
        const bool found =
            dive(p_, *lpc, rule, rounding_, inc->empty() ? nullptr : inc.get(), lim, sol, &iters, &prop, &out);
        const bool win = found && try_incumbent(sol, "cut loop diving");
        log_.log(3, "  cut loop %s dive: %s, %d steps, %lld iters (budget %lld), %.2fs\n", to_string(rule),
                 win ? "improved" : found ? "found" : out.limit_hit ? "failed at its limit" : "failed", out.steps,
                 iters, lim.iteration_budget, timer_.elapsed() - t1);
        lp_iters_ += iters;
        dive_iters_ += iters;
        {
          std::lock_guard<std::mutex> lk(clh_mu_);
          clh_dive_guided_ = rule == DiveRule::Guided;
          clh_dive_limit_ = out.limit_hit;
        }
        clh_result(kClhDive, found, win, timer_.elapsed() - t1);
        slot.state = 2;
      }));
    } else {
      const double t0 = timer_.elapsed();
      auto px = std::make_shared<std::vector<double>>(x, x + n);
      auto inc = std::make_shared<std::vector<double>>();
      auto red = std::make_shared<std::vector<double>>();
      if (kind == kClhRins) incumbent_x_global(*inc);
      else *red = lp.reduced_costs();
      if (kind == kClhRins && debug_root_ && !debug_sol_.empty()) *red = lp.reduced_costs();  // diagnostics
      // Level 2: under an incumbent's cutoff RENS retries only a neighbourhood that was infeasible at once.
      const bool empty_only = clh_level_ >= 2 && kind == kClhRens && is_finite(incumbent);
      clh_inline_ += timer_.elapsed() - t0;
      slot.th = std::thread(inherit_interrupt([this, &slot, px, inc, red, kind, cut_obj, task_tl, empty_only] {
        const double t1 = timer_.elapsed();
        SubMipStats ss;
        SubMipLimits lim = sub_limits();
        lim.time_limit = task_tl;
        lim.node_limit = 100;
        lim.stats = &ss;
        lim.stop = &clh_stop_;
        lim.retry_empty_only = empty_only;
        std::vector<double> sol;
        bool found = false;
        lim.label = kind == kClhRins ? "cut loop RINS" : "cut loop RENS";
        if (red && red->size() == px->size()) lim.debug_redcost = red.get();
        if (kind == kClhRins && !inc->empty()) found = rins(p_, px->data(), *inc, cut_obj, lim, sol);
        else if (kind == kClhRens) found = rens(p_, px->data(), cut_obj, lim, sol, red.get());
        if (kind == kClhRens) {
          std::lock_guard<std::mutex> lk(clh_mu_);
          clh_rens_exhausted_ = !found && ss.solves > 0 && ss.exhausted;
        }
        const bool win = found && try_incumbent(sol, kind == kClhRins ? "cut loop RINS" : "cut loop RENS");
        log_.log(3, "  cut loop %s: %s, %d sub-MIPs, %lld nodes, %lld iters, fixed %d of %d, %.2fs\n",
                 kind == kClhRins ? "RINS" : "RENS", win ? "improved" : found ? "found" : "failed", ss.solves, ss.nodes,
                 ss.lp_iterations, ss.fixed, ss.ints, timer_.elapsed() - t1);
        lp_iters_ += ss.lp_iterations;
        clh_result(kind, found, win, timer_.elapsed() - t1);
        slot.state = 2;
      }));
    }
  }
}

// The cut loop is over: no new tasks, the running ones are told to end. No wait for them.
void Search::clh_end() {
  if (!clh_on_) return;
  clh_on_ = false;
  clh_stop_ = true;
  for (ClhSlot& slot : clh_slot_) {
    if (slot.state.load() != 2) continue;
    slot.th.join();
    slot.state = 0;
  }
  if (clh_level_ >= 2 && clh_round_.load() > 0) {
    // The record for the root heuristics that follow. A task that was still running is told to end: its kind
    // counts as due.
    std::lock_guard<std::mutex> lk(clh_mu_);
    const int round = clh_round_.load();
    for (int k = 0; k < kClhKinds; ++k) clh_rec_due_[k] = clh_kind_[k].running || round >= clh_kind_[k].next;
    clh_rec_ = true;
  }
}

// The search is over: joins the tasks and prints the statistics.
void Search::clh_finish() {
  clh_on_ = false;
  bool any = false;
  const double t0 = timer_.elapsed();
  clh_stop_ = true;
  for (ClhSlot& slot : clh_slot_) {
    if (slot.th.joinable()) slot.th.join(), any = true;
    slot.state = 0;
  }
  if (any) clh_join_ += timer_.elapsed() - t0;
  if (clh_logged_ || clh_round_.load() == 0) return;
  clh_logged_ = true;
  static const char* const kNames[kClhKinds] = {"rounding", "ZI rounding", "dives", "RENS", "RINS"};
  std::string line;
  double task_secs = 0.0;
  for (int k = 0; k < kClhKinds; ++k) {
    const ClhKind& c = clh_kind_[k];
    char buf[96];
    std::snprintf(buf, sizeof buf, "%s%s %d (%d found, %d improved)", k ? ", " : "", kNames[k], c.calls, c.found, c.wins);
    line += buf;
    if (k >= kClhDive) task_secs += c.secs;
  }
  log_.log(2, "Cut loop heuristics: %d LP points; %s; %.2fs on the root thread, %.2f task thread-seconds, %.2fs waiting"
           " at the search's end\n", clh_round_.load(), line.c_str(), clh_inline_, task_secs, clh_join_);
  if (clh_level_ >= 2) {
    log_.log(2, "Cut loop record: after the loop skipped RENS %d, dives %d, RINS in the first LNS round %d\n",
             clh_skip_rens_.load(), clh_skip_dives_.load(), clh_skip_rins_.load());
  }
}

void Search::rens_side_join(bool stop) {
  if (!rens_side_th_.joinable()) return;
  if (stop) heur_stop_ = true;
  const double t0 = timer_.elapsed();
  rens_side_th_.join();
  log_.log(2, "  root RENS beside the tree joined without a tree (%s), waited %.2fs\n", stop ? "told to end" : "to its end",
           timer_.elapsed() - t0);
}

void Search::fj_finish() {
  clh_finish();  // no task outlives the search
  rens_side_join(true);  // MILP_ROOT_RENS_ASYNC: nor the root RENS left beside a tree that did not start
  if (opts_.sub_mip_heuristics) {
    static const char* const kNames[kRhKinds] = {"pump",           "RENS",             "LP sub-MIP",  "RINS",              "mutation",
                                                 "FPR",            "fractional dive",  "coefficient dive", "guided dive", "vector-length dive",
                                                 "lattice pair"};
    std::string line;
    for (int k = 0; k < kRhKinds; ++k) {
      const RhAcct& a = rh_acct_[k];
      if (a.runs == 0) continue;
      char buf[96];
      std::snprintf(buf, sizeof buf, "%s%s %d (%d found, %d improved) %.2fs", line.empty() ? "" : ", ", kNames[k], a.runs, a.found,
                    a.wins, a.secs);
      line += buf;
      rh_acct_[k] = RhAcct();
    }
    if (!line.empty()) {
      log_.log(2, "Root heuristics by kind: %s; wall %.2fs first phase, %.2fs LNS rounds\n", line.c_str(), rh_wall_tasks_,
               rh_wall_lns_);
    }
  }
  if (!fj_thread_.joinable()) return;
  {
    std::lock_guard<std::mutex> lk(fj_mu_);
    fj_stop_ = true;
    fj_cv_.notify_all();
  }
  fj_thread_.join();
  fj_found_.clear();  // deterministic mode: found after the last sync point (timing dependent)
}

bool Search::use_barrier_root() const {
  // Main search only (not sub-MIPs), first root only (a restarted root has cuts and a known basis).
  if (!opts_.sub_mip_heuristics || opts_.restarts_done > 0 || opts_.tree_restarts_done > 0) return false;
  if (p_.num_rows() == 0 || p_.num_cols() == 0) return false;
  switch (params_.lp_method) {
    case LpMethod::Simplex: return false;
    case LpMethod::Barrier: return true;
    case LpMethod::Auto: break;
  }
  return false;
}

bool Search::use_concurrent_root() const {
  if (params_.lp_method != LpMethod::Auto || params_.deterministic || threads_ < 2) return false;
  if (!opts_.sub_mip_heuristics || opts_.restarts_done > 0 || opts_.tree_restarts_done > 0) return false;
  if (p_.num_rows() == 0) return false;
  const long long nnz = static_cast<long long>(p_.A.nnz());
  if (std::find(p_.is_int.begin(), p_.is_int.end(), 1) != p_.is_int.end()) {
    // MIP roots: at least MILP_CONCURRENT_MIP_NNZ (default 200000; 0: off, the dual simplex alone) presolved
    // nonzeros. A barrier win changes the root vertex and with it the cut loop and the search after it: with
    // every MIP root concurrent the core set (largest 173k presolved nonzeros, every root LP <= 12 s by the
    // dual simplex) was 1.095x slower (2 threads, 1 seed; the barrier won 10 of 63 roots, e.g.
    // neos-3381206-awhea 32 s -> unsolved, mc11 37 -> 65 s). Large roots the barrier wins clearly: triptim1
    // (466k), uccase9 (259k), rail01 (258k); the simplex wins anyway on app1-2 (236k, 0.3 s),
    // academictimetablesmall (240k, 2 s), satellites2-40 (263k, 4.7 s), snp-02-004-104 (303k, 6.6 s).
    static const long long min_mip_nnz = static_cast<long long>(knob("MILP_CONCURRENT_MIP_NNZ", 200000));
    return min_mip_nnz > 0 && nnz >= min_mip_nnz;
  }
  // Small LPs take milliseconds with the simplex.
  static const long long min_nnz = static_cast<long long>(knob("MILP_CONCURRENT_NNZ", 10000));
  return nnz >= min_nnz;
}

void Search::concurrent_root(DualSimplex& lp) {
  const double t0 = timer_.elapsed();
  DualSimplex blp = lp;
  std::atomic<bool> stop{false};
  BarrierStats bs;
  LpStatus bst = LpStatus::NumericalError;
  double t_barrier = 0.0;
  Logger quiet(0);
  // The simplex runs on this thread; a MIP root also has the FJ / local-MIP helper thread busy.
  const int busy = 1 + (fj_thread_.joinable() ? 1 : 0);
  // MILP_CONCURRENT_DELAY = d (MIP roots; default 2): the barrier starts only once the dual simplex has run
  // for d seconds: a root LP done by then keeps the simplex's vertex and costs no barrier work, and narrow
  // barrier wins (fast0507 1.2 s, neos-787933 0.5 s, physiciansched6-2 0.4 s) do not move the search.
  static const double delay_knob = knob("MILP_CONCURRENT_DELAY", 2.0);
  const bool mip = std::find(p_.is_int.begin(), p_.is_int.end(), 1) != p_.is_int.end();
  const double delay = mip ? delay_knob : 0.0;
  std::mutex mu;
  std::condition_variable cv;
  bool simplex_ended = false;
  std::thread tb(inherit_interrupt([&] {
    if (delay > 0.0) {
      std::unique_lock<std::mutex> lk(mu);
      if (cv.wait_for(lk, std::chrono::duration<double>(delay), [&] { return simplex_ended; })) return;
    }
    BarrierOptions bo;
    bo.log = &quiet;
    bo.stop = &stop;
    bo.time_limit = params_.time_limit - timer_.elapsed();
    bo.ipm.threads = std::max(1, threads_ - busy);
    // Memory: gfd-schedulen180f7d50m30k18, neos-5104907-jarama and neos-5114902-kasavu (8 GB limit) went past 10 GB
    // with the barrier (2.2 / 7.8 / 7.3 GB without it), also with a factor budget checked after the symbolic
    // analysis (its structures and the frontal work are large too). Not started at all when the process holds
    // 40% of the memory limit already; else its factor gets half the limit less that, at ~32 bytes per nonzero.
    if (params_.mem_limit_mb > 0) {
      const double limit = static_cast<double>(params_.mem_limit_mb) * 1048576.0;
      const double held = static_cast<double>(resident_bytes());
      if (held > 0.4 * limit) return;
      bo.ipm.max_factor_nnz = std::max(1LL, static_cast<long long>((0.5 * limit - held) / 32.0));
    }
    bst = barrier_solve(blp, p_.A, p_.cost, p_.col_lb, p_.col_ub, p_.row_lb, p_.row_ub, bo, &bs);
    t_barrier = timer_.elapsed() - t0;
    if (bst == LpStatus::Optimal && bs.used) stop.store(true);
  }));
  LpOptions so;
  so.tol = params_.tol;
  so.time_limit = params_.time_limit - timer_.elapsed();
  so.stop = &stop;
  const long long it0 = lp.iterations();
  const LpStatus sst = lp.solve(so);
  const double t_simplex = timer_.elapsed() - t0;
  const bool simplex_done = sst == LpStatus::Optimal || sst == LpStatus::Infeasible || sst == LpStatus::Unbounded;
  // Also at the time limit or an interrupt: the barrier checks its own limit, but its crossover only this flag
  // (savsched1, 120 s limit: the simplex stopped at 120 s, the join then waited for the crossover's LU
  // factorizations, ~14 s each, until 180-215 s).
  if (simplex_done || timer_.elapsed() >= params_.time_limit || interrupted()) stop.store(true);
  {
    std::lock_guard<std::mutex> lk(mu);
    simplex_ended = true;
  }
  cv.notify_all();
  tb.join();
  if (!simplex_done && bst == LpStatus::Optimal && bs.used) {
    // The simplex had not finished after these iterations: a lower bound on its cost of the root LP.
    root_lp_equiv_iters_ = lp.iterations() - it0;
    root_barrier_time_ = t_barrier;
    lp = blp;
    note_root_lp_bound(lp);  // before set_basis (barrier_basis_weights)
    if (mip) barrier_basis_weights(lp);
    log_.log(1, "Concurrent LP: barrier finished first (%.2fs: %d iterations, crossover and %lld simplex iterations;"
             " dual simplex %lld iterations)\n", t_barrier, bs.ipm.iterations, bs.cleanup_iterations, root_lp_equiv_iters_);
  } else if (simplex_done) {
    root_lp_race_iters_ = lp.iterations() - it0;
    if (sst == LpStatus::Optimal) note_root_lp_bound(lp);
    log_.log(1, "Concurrent LP: dual simplex finished first (%.2fs)\n", t_simplex);
  }
}

// Root LP by folding (MILP_ROOT_LP_FOLD = minimum nonzeros, opt-in; main search, first root; lp/lp_fold.hpp): the
// LP folded by the coarsest equitable partition of its rows and columns is solved by the dual simplex, its primal
// and dual solution expanded, crossed over to a basis of the root LP and finished by the simplex. On symmetric
// models the folded LP is tiny (chromaticindex512-7: 33791 x 36864, 44232 iterations / 19 s directly).
bool Search::folded_root(DualSimplex& lp) {
  static const long long min_nnz = static_cast<long long>(knob("MILP_ROOT_LP_FOLD", 0));
  // At most this share of the rows + columns left: a fold by two (neos-5114902-kasavu, 954422 -> 478940 rows)
  // leaves a crossover of the size of the LP itself, which did not end in 45 s; the model's simplex needs 21 s.
  static const double max_share = knob("MILP_ROOT_LP_FOLD_SHARE", 0.4);
  if (min_nnz <= 0 || static_cast<long long>(p_.A.nnz()) < min_nnz) return false;
  if (!opts_.sub_mip_heuristics || opts_.restarts_done > 0 || opts_.tree_restarts_done > 0) return false;
  if (p_.nonlinear() || !p_.implications.empty() || p_.num_rows() == 0 || p_.num_cols() == 0) return false;
  const double t0 = timer_.elapsed();
  const LpFold f = fold_lp(p_.A, p_.cost, p_.col_lb, p_.col_ub, p_.row_lb, p_.row_ub, max_share);
  const double t_fold = timer_.elapsed() - t0;
  if (!f.ok) {
    log_.log(2, "  root LP folding: no fold (%d rounds, %d row and %d column classes when it stopped, %.2fs)\n", f.rounds,
             f.num_row_classes, f.num_col_classes, t_fold);
    return false;
  }
  DualSimplex fl;
  fl.load(f.A, f.cost, f.col_lb, f.col_ub, f.row_lb, f.row_ub);
  fl.set_seed(params_.seed);
  LpOptions fo;
  fo.tol = params_.tol;
  fo.time_limit = params_.time_limit - timer_.elapsed();
  const LpStatus fst = fl.solve(fo);
  const double t_lp = timer_.elapsed() - t0 - t_fold;
  if (fst != LpStatus::Optimal) {
    log_.log(1, "Root LP by folding: given up, folded LP (%d rows, %d cols) ended %s after %lld iterations, %.2fs\n",
             f.num_row_classes, f.num_col_classes, to_string(fst), fl.iterations(), t_fold + t_lp);
    return false;
  }
  const Index n = p_.num_cols(), m = p_.num_rows();
  std::vector<double> x(static_cast<size_t>(n)), y(static_cast<size_t>(m));
  const std::vector<double> w = fl.row_duals();
  const double* fx = fl.x();  // copies the whole point: once, not per column
  for (Index j = 0; j < n; ++j) x[j] = fx[f.col_class[j]];
  for (Index i = 0; i < m; ++i) y[i] = w[f.row_class[i]] / static_cast<double>(f.row_size[f.row_class[i]]);
  // The crossover gets at most 15% of the time limit (5 s at least): past that the fold is given up and the
  // root LP is solved as without it. Deterministic mode (no_time_shares): the time limit only, as without one; the
  // crossover ends by itself (one push per superbasic and dual candidate, on a fold of at most max_share).
  const double left = params_.time_limit - timer_.elapsed();
  DeadlineScope deadline(no_time_shares() ? left : std::min(left, std::max(5.0, 0.15 * params_.time_limit)));
  CrossoverStats cs;
  const Basis b = crossover(p_.A, p_.cost, p_.col_lb, p_.col_ub, p_.row_lb, p_.row_ub, x, y, &cs, nullptr);
  if (b.empty() || interrupted_or_expired()) {
    log_.log(1, "Root LP by folding: given up in the crossover (%d rows, %d cols -> %d rows, %d cols; folded LP %lld iterations, "
             "%.2fs; crossover %d superbasics, %lld pivots, %.2fs)\n",
             m, n, f.num_row_classes, f.num_col_classes, fl.iterations(), t_fold + t_lp, cs.superbasics, cs.pivots,
             timer_.elapsed() - t0 - t_fold - t_lp);
    return false;
  }
  lp.set_basis(b);
  LpOptions lo;
  lo.tol = params_.tol;
  lo.perturb = true;
  lo.primal_first = true;
  lo.time_limit = std::max(0.0, params_.time_limit - timer_.elapsed());
  lo.weight_threads = params_.threads;
  const long long it0 = lp.iterations();
  const double t_clean0 = timer_.elapsed();
  const LpStatus st = lp.solve(lo);
  const double t_clean = timer_.elapsed() - t_clean0;
  if (st == LpStatus::Optimal) note_root_lp_bound(lp);
  log_.log(1, "Root LP by folding: %d rows, %d cols -> %d rows, %d cols (%d splitters, %.2fs), %lld iterations, %.2fs; crossover"
           " %d superbasics (%lld pivots), dual push %d candidates (%lld pivots), %.2fs; simplex %s, %lld iterations, %.2fs; %.2fs in"
           " total\n", m, n, f.num_row_classes, f.num_col_classes, f.rounds, t_fold, fl.iterations(), t_lp, cs.superbasics,
           cs.pivots, cs.dual_candidates, cs.dual_pivots, cs.time, to_string(st), lp.iterations() - it0, t_clean,
           timer_.elapsed() - t0);
  return true;
}

void Search::barrier_root(DualSimplex& lp) {
  BarrierOptions bo;
  bo.log = &log_;
  bo.time_limit = params_.time_limit - timer_.elapsed();
  bo.ipm.threads = threads_;
  bo.ipm.log_offset = p_.offset;
  bo.ipm.log_sense = p_.display_sense;
  BarrierStats bs;
  const LpStatus st = barrier_solve(lp, p_.A, p_.cost, p_.col_lb, p_.col_ub, p_.row_lb, p_.row_ub, bo, &bs);
  if (bs.used) root_barrier_time_ = bs.total_time;
  // The root LP bound also when the cut loop's warm re-solve (a fresh factorization of the crossover basis)
  // does not finish in time; before set_basis (barrier_basis_weights).
  if (bs.used && st == LpStatus::Optimal) note_root_lp_bound(lp);
  if (bs.used) barrier_basis_weights(lp);
  if (!bs.used) {
    log_.log(1, "Barrier: %s (%s); solving the root LP with the dual simplex\n", to_string(bs.ipm.status),
             to_string(st));
  } else if (st != LpStatus::Optimal) {
    log_.log(1, "Barrier: crossover cleanup ended %s; the dual simplex continues from its basis\n", to_string(st));
  }
}

void Search::detect_symmetry_root() {
  if (std::getenv("MILP_NO_SYMMETRY") != nullptr || !params_.symmetry || !opts_.sub_mip_heuristics) return;
  if (!p_.implications.empty()) return;  // the implications are not part of the symmetry detection
  if (p_.nonlinear()) return;            // nor the quadratic rows and products
  if (std::find(p_.is_int.begin(), p_.is_int.end(), 1) == p_.is_int.end()) return;
  SymmetryOptions so;
  // Deterministic mode: the work limit only (a binding time cap would be timing dependent).
  const double rem = std::max(0.0, params_.time_limit - timer_.elapsed());
  so.time_limit = params_.deterministic ? rem : std::min(rem, std::max(1.0, 0.05 * rem));
  sym_ = detect_symmetry(p_, so);
  if (!sym_.empty() || sym_.seconds > 0.1) {
    char gave_up[64] = "";
    if (sym_.gave_up > 0) std::snprintf(gave_up, sizeof gave_up, ", %d images given up at the node cap", sym_.gave_up);
    log_.log(1, "Symmetry: %d generators moving %d columns, group order ~1e%.1f, %.2fs%s%s\n", sym_.num_generators(),
             sym_.moved_cols, sym_.log10_order(), sym_.seconds, gave_up, sym_.aborted ? " (budget exhausted)" : "");
  }
}

bool Search::restart_allowed() const {
  static const bool no_restart = std::getenv("MILP_NO_RESTART") != nullptr;
  return opts_.allow_restart && !no_restart && root_rc_ready_;
}

RestartDecision Search::restart_check(double root_work, double root_time, Index* ints, Index* newly_fixed) {
  *ints = 0, *newly_fixed = 0;
  {
    std::lock_guard<std::mutex> lk(gfix_mu_);
    for (Index j = 0; j < p_.num_cols(); ++j) {
      if (!p_.is_int[j]) continue;
      ++*ints;
      // MILP_RESTART_TIGHT=1 (off): a general integer whose range the root at least halved counts like a fixed
      // one. Presolve's coefficient tightening works with the bounds: supportcase42's incumbent tightens all
      // 1026 integers by objective propagation and fixes none, so no restart came, and its root stayed at
      // 7.344 where the private reference's (cut-free, with the same incumbent) is 7.50.
      static const bool tight = knob("MILP_RESTART_TIGHT", 0) > 0;
      const double r0 = p_.col_ub[j] - p_.col_lb[j], r1 = gub_[j] - glb_[j];
      if (glb_[j] == gub_[j]) *newly_fixed += p_.col_lb[j] != p_.col_ub[j];
      else if (tight && r0 >= 2.0 && is_finite(r1) && (!is_finite(r0) || r1 <= 0.5 * r0)) ++*newly_fixed;
    }
  }
  return root_restart_decision(opts_, params_.deterministic, *ints, *newly_fixed, root_work, root_time);
}

Index Search::count_global_fixed() {
  std::lock_guard<std::mutex> lk(gfix_mu_);
  Index fixed = 0;
  if (glb_.empty()) return 0;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    fixed += p_.is_int[j] && glb_[j] == gub_[j] && p_.col_lb[j] != p_.col_ub[j];
  }
  return fixed;
}

void Search::check_tree_restart(bool det) {
  std::lock_guard<std::mutex> lk(tree_restart_mu_);
  static const double frac = knob("MILP_TREE_RESTART", 0.1);  // <= 0: off
  // Opt-in MILP_EST_RESTART=1 (A/B against off: 1.021x, 125 -> 121 of 136; mas74 restarted at 9-15k nodes
  // and lost its solve in both seeds, eil33-2 restarted at tree weight 0.645, swath3 gained once).
  static const bool est_on = knob("MILP_EST_RESTART", 0) > 0;
  const bool fix_rule = opts_.allow_tree_restart && frac > 0.0;
  const bool est_rule = est_on && opts_.allow_est_restart;
  if (!(fix_rule || est_rule) || tree_restart_.load() || stop_.load()) return;
  Index ints = 0, free_ints = 0;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (!p_.is_int[j]) continue;
    ++ints;
    free_ints += p_.col_lb[j] != p_.col_ub[j];
  }
  const Index fixed = count_global_fixed();
  // The estimator votes at every check (also without an incumbent: its gap ratio is then 1).
  const int votes = est_rule ? est_restart_vote(fixed, free_ints) : 0;
  // Not once the tree has done most of the work: at least half of the root gap still open, and in
  // opportunistic mode at most 60% of the time limit used.
  const double inc = incumbent_.load(), lb = pool_->lower_bound();
  if (!is_finite(inc) || !is_finite(lb) || !is_finite(root_bound_)) return;
  if (inc - lb < 0.5 * (inc - root_bound_)) return;
  const double used = is_finite(params_.time_limit) ? (timer_.elapsed() - t_start_) / (params_.time_limit - t_start_) : 0.0;
  if (!det && used > 0.6) return;
  // The later in the tree, the more fixings it takes (the restart throws the tree away: mkp_hard_1
  // restarted after 20-35k nodes with 21% fixed took 4 s instead of 3).
  static const double early = knob("MILP_TREE_RESTART_NODES", 5000);
  const double late = std::max(1.0, static_cast<double>(nodes_.load()) / early);
  const Index need = static_cast<Index>(
      late * static_cast<double>(std::max<Index>(20, static_cast<Index>(frac * static_cast<double>(free_ints - tree_fixed0_)))));
  if (fix_rule && fixed - tree_fixed0_ >= need) {
    log_.log(1, "Restart: %d of %d integer variables fixed globally in the tree (%d at its start), %lld nodes\n", fixed,
             ints, tree_fixed0_, nodes_.load());
    tree_restart_ = true;
    stop_ = true;
    return;
  }
  // Estimation-driven: enough consecutive huge votes (round(r (10 + leaves / 1000) 1.5^k), k the tree
  // restarts so far), and a gain: at least max(10, MILP_EST_GATE (1%) of the free integer columns)
  // fixed since the tree started (tr12-30 and gen-ip054 fix none: their trees are huge, but a restart
  // would bring nothing). In opportunistic mode within the first half of the time limit. (Tests:
  // MILP_EST_GATE < 0, no gain needed.)
  if (votes == 0 || (!det && used > 0.5)) return;
  static const double gate = knob("MILP_EST_GATE", 0.01);
  const Index gain = fixed - tree_fixed0_;
  if (gate >= 0.0 &&
      gain < std::max<Index>(10, static_cast<Index>(gate * static_cast<double>(free_ints - tree_fixed0_)))) {
    return;
  }
  const double share = free_ints > 0 ? static_cast<double>(fixed) / static_cast<double>(free_ints) : 0.0;
  const double r = (1.0 - share) * (1.0 - share);
  const double need_votes = std::round(r * (10.0 + static_cast<double>(tw_.leaves()) / 1000.0) *
                                       std::pow(1.5, static_cast<double>(opts_.tree_restarts_done)));
  if (static_cast<double>(votes) < need_votes) return;
  log_.log(1, "Restart: tree estimated at %.3g nodes after %lld (weight %.3g, %d votes), %d of %d integer variables "
           "fixed globally in the tree (%d at its start)\n", est_nhat_, nodes_.load(), tw_.weight(), votes, fixed,
           ints, tree_fixed0_);
  tree_restart_ = true;
  est_restart_ = true;
  stop_ = true;
}

int Search::est_restart_vote(Index fixed, Index free_ints) {
  static const double factor = knob("MILP_EST_FACTOR", 20);
  static const long long min_nodes = static_cast<long long>(knob("MILP_EST_MIN_NODES", 1000));
  const long long n = nodes_.load();
  if (n < min_nodes || (est_last_ >= 0 && n - est_last_ < 100)) return est_votes_;  // at most one vote per 100 nodes
  est_last_ = n;
  const double w = tw_.weight();
  const double inc = incumbent_.load(), lb = pool_->lower_bound();
  const double gap = is_finite(inc) && is_finite(lb) ? std::max(0.0, inc - lb) : kInf;
  if (est_n_ref_ < 0) {
    est_n_ref_ = n, est_w_ref_ = w, est_gap_ref_ = gap;
    return est_votes_ = 0;
  }
  const double share = free_ints > 0 ? static_cast<double>(fixed) / static_cast<double>(free_ints) : 0.0;
  const double r = std::max(1e-6, (1.0 - share) * (1.0 - share));
  est_nhat_ = w > est_w_ref_ ? static_cast<double>(est_n_ref_) + static_cast<double>(n - est_n_ref_) * (1.0 - w) / (w - est_w_ref_)
                             : kInf;
  // Gap ratio 1 without a finite gap on either side (no incumbent yet).
  const double ratio = is_finite(gap) && is_finite(est_gap_ref_) && gap > 0.0 ? est_gap_ref_ / gap : 1.0;
  const bool huge = ratio < 1.0 + 0.05 / r && est_nhat_ >= factor * r * static_cast<double>(n);
  static const bool trace = knob("MILP_EST_TRACE", 0) > 0;
  if (trace) {
    log_.log(0, "EST n %lld w %.4g ref %lld / %.4g nhat %.3g ratio %.4g r %.3g fixed %d -> %s, votes %d, leaves %lld\n", n, w,
             est_n_ref_, est_w_ref_, est_nhat_, ratio, r, fixed, huge ? "huge" : "reset", huge ? est_votes_ + 1 : 0,
             tw_.leaves());
  }
  if (huge) return ++est_votes_;
  est_n_ref_ = n, est_w_ref_ = w, est_gap_ref_ = gap;
  return est_votes_ = 0;
}

void Search::fill_restart(MipResult& res, bool with_pool) {
  res.restart = true;
  {
    std::lock_guard<std::mutex> lk(gfix_mu_);
    res.restart_lb = glb_;
    res.restart_ub = gub_;
  }
  const SparseMatrix& R = root_lp_.scaled_row_matrix();  // entry * row_unscale(row): the cut's coefficient, exactly
  for (Index i = p_.num_rows(); i < root_lp_.num_rows(); ++i) {
    const double us = root_lp_.row_unscale(i);
    for (Index k = R.begin(i); k < R.end(i); ++k) {
      res.cut_index.push_back(R.index[k]);
      res.cut_value.push_back(R.value[k] * us);
    }
    res.cut_start.push_back(static_cast<Index>(res.cut_index.size()));
    // MILP_CUT_ROWTOL=128: the restarted search takes the cut as a model row, so at its sides relaxed by d_c (a
    // widened row has them already).
    const double cr = root_lp_.lazy_carry(i);
    const double clb = -root_lp_.var_upper(root_lp_.num_cols() + i), cub = -root_lp_.var_lower(root_lp_.num_cols() + i);
    res.cut_lb.push_back(cr > 0.0 ? clb - cr : clb);
    res.cut_ub.push_back(cr > 0.0 ? cub + cr : cub);
    // MILP_CUT_ROWTOL=64: the restarted search takes the cut as a model row (presolved again): its carry is lost.
    if (carry_on_ && root_lp_.row_carry(i) > 0.0) ++carry_restart_rows_;
  }
  if (with_pool && use_pool_) {
    // The most recently used live pool cuts (globally valid), at most a quarter of the problem rows (>= 20)
    // and half of nnz(A) (mkp_hard_1: 384 dense pool rows on a 10-row model made the restarted node LPs
    // 10x slower). Ties by id (deterministic mode merges use times at barriers).
    std::lock_guard<std::mutex> lk(ncp_mu_);
    std::vector<std::pair<long long, int>> order;
    for (size_t id = 0; id < ncp_.size(); ++id) {
      if (ncp_[id]) order.emplace_back(-ncp_used_[id], static_cast<int>(id));
    }
    std::sort(order.begin(), order.end());
    const size_t max_cuts = static_cast<size_t>(std::max<Index>(20, p_.num_rows() / 4));
    long long nnz = 0;
    const long long max_nnz = static_cast<long long>(p_.A.index.size()) / 2;
    size_t taken = 0;
    for (const auto& [neg_used, id] : order) {
      if (taken >= max_cuts) break;
      const Cut& c = *ncp_[id];
      if (nnz + static_cast<long long>(c.idx.size()) > max_nnz) continue;
      nnz += static_cast<long long>(c.idx.size());
      for (size_t k = 0; k < c.idx.size(); ++k) res.cut_index.push_back(c.idx[k]), res.cut_value.push_back(c.val[k]);
      res.cut_start.push_back(static_cast<Index>(res.cut_index.size()));
      res.cut_lb.push_back(-kInf);
      res.cut_ub.push_back(carry_lazy_ ? c.rhs + c.tol : c.rhs);  // MILP_CUT_ROWTOL=128: relaxed by d_c
      if (carry_on_ && c.tol > 0.0) ++carry_restart_rows_;
      ++taken;
    }
    log_.log(2, "  restart keeps %zu pool cuts (%lld nonzeros) and %d root cut rows\n", taken, nnz,
             static_cast<int>(root_lp_.num_rows() - p_.num_rows()));
  }
  res.debug_point = debug_sol_;
  res.pc = pc_.snapshot();
}

MipResult Search::run() {
  MipResult res;
  t_start_ = timer_.elapsed();
  checks0_ = DualSimplex::check_counts();
  cap0_ = node_lp_cap_counts();
  gmi0_ = gmi_reagg_process_counts();
  // MILP_LATTICE_PAIR (T-0579): the near-parallel pairs of the problem, once per search (a restart's search has its
  // own problem and finds its own). The main search only: sub-MIPs never run the step. Reads p_ and nothing else.
  if (lattice_pair_mode() > 0 && opts_.sub_mip_heuristics) {
    lattice_ = find_lattice_pairs(p_);
    log_lattice_pairs(log_, lattice_);
  }
  for (int s = 0; s < 3; ++s)
    for (int k = 0; k < 2; ++k) accept_exact0_[s][k] = g_accept_exact[s][k].load();
  accept_exact_nodes0_ = g_accept_exact_nodes.load();
  accept_exact_splits0_ = g_accept_exact_splits.load();
  accept_exact_verdicts0_ = g_accept_exact_verdicts.load();
  slack_margin_points0_ = g_slack_margin_points.load();
  slack_margin_rounded0_ = g_slack_margin_rounded.load();
  // Everything this search runs stops once it is solved (trivial_solved; opportunistic mode).
  SearchStopScope stop_scope(params_.deterministic ? nullptr : &solved_stop_);
  debug_root_ = opts_.sub_mip_heuristics;
  // MILP_CUT_ROWTOL=64: the main search counts; 128: every search carries (the counting stays =64's).
  carry_lazy_ = cut_row_lazy();
  carry_on_ = cut_row_carry() && !carry_lazy_ && opts_.sub_mip_heuristics;
  if (debug_int_slack_) {
    std::fprintf(stderr, "INTSLACK-SEARCH rows %lld cols %lld %s\n", static_cast<long long>(p_.num_rows()),
                 static_cast<long long>(p_.num_cols()), opts_.sub_mip_heuristics ? "main" : "sub");
  }
  // Sub-MIP heuristics keep the old permanent node cut rows (short searches; pool separation at
  // every node would mostly add LP work there).
  if (!opts_.sub_mip_heuristics) use_pool_ = false;
  load_debug_solution();
  // With a debug point, this search's sub-MIPs report whether their neighbourhood holds it (submip.hpp).
  struct DebugPointScope {
    bool on;
    const std::vector<double>* prev = nullptr;
    explicit DebugPointScope(const std::vector<double>* x) : on(x != nullptr) {
      if (on) prev = sub_mip_debug_point(x);
    }
    ~DebugPointScope() {
      if (on) sub_mip_debug_point(prev);
    }
  } debug_point_scope(debug_root_ && !debug_sol_.empty() ? &debug_sol_ : nullptr);
  if (is_finite(trivial_lb_)) log_.log(2, "  trivial objective bound %.10g\n", p_.display_sense * (trivial_lb_ + p_.offset));
  if (is_finite(opts_.cutoff)) {
    external_cutoff_ = opts_.cutoff - p_.offset;
    cutoff_.store(prune_threshold(external_cutoff_));
  }
  // The start is the user's (solver.cpp) or, after a restart, the incumbent before it.
  const char* start_source = opts_.restarts_done + opts_.tree_restarts_done > 0 ? "restart" : "start";
  // A rejected start: the cutoff from its own objective (SearchOptions::start_objective), not from the point.
  const double start_obj =
      opts_.start.empty() ? kInf : is_finite(opts_.start_objective) ? opts_.start_objective : p_.objective(opts_.start);
  bool start_taken = !opts_.start.empty() && try_incumbent(opts_.start, start_source);
  // MILP_QUAD_INT_SLACK: a start that the rows judged folded refuse is no point of the model, so its objective bounds
  // nothing. quadint's prod:86413:79: the nonconvex fix-and-solve took x0 = 1 and x4 = -1e16 for 2 x4 (x0 - 1) = 0.01
  // (a miss of 0.01 relative to products of 2e16), the search refused the point, and its objective -1e16, kept as the
  // cutoff, pruned the optimum -11250.005: INFEASIBLE.
  const bool start_false = fold_ && !opts_.start.empty() && !start_taken &&
                           fold_->folded_miss(opts_.start, slack_k_, kFeasTol) > kFeasTol;
  if (start_false) {
    ++fold_start_dropped_;
    log_.log(2, "  %s point refused by the quadratic and product rows with the integers folded in "
             "(MILP_QUAD_INT_SLACK): its objective %.10g bounds nothing\n", start_source, p_.display_sense * start_obj);
  }
  // Start repair: presolve's dual reductions (dominated columns, dual bounds) can make the crushed image of a
  // feasible start infeasible here. Rather than keep only its objective as a cutoff, fix the start's integer
  // values except in the violated rows and complete it with a small sub-MIP, so that the start can still feed
  // the guided dive and RINS. Only the user's start (solver.cpp); MILP_START_REPAIR=0: off.
  static const bool start_repair = knob("MILP_START_REPAIR", 1) > 0;
  if (!opts_.start.empty() && !start_taken && start_repair && opts_.sub_mip_heuristics &&
      opts_.restarts_done + opts_.tree_restarts_done == 0) {  // the user's start only, not a restart's incumbent
    const double t0 = timer_.elapsed();
    std::vector<double> act(p_.num_rows(), 0.0);
    for (Index j = 0; j < p_.num_cols(); ++j)
      for (Index k = p_.A.begin(j); k < p_.A.end(j); ++k) act[p_.A.index[k]] += p_.A.value[k] * opts_.start[j];
    std::vector<char> bad(p_.num_rows(), 0);
    Index nbad = 0;
    for (Index i = 0; i < p_.num_rows(); ++i)
      if (act[i] < p_.row_lb[i] - 1e-6 || act[i] > p_.row_ub[i] + 1e-6) bad[i] = 1, ++nbad;
    std::vector<double> lb = p_.col_lb, ub = p_.col_ub;
    Index fixed = 0, ints = 0;
    for (Index j = 0; j < p_.num_cols(); ++j) {
      if (!p_.is_int[j]) continue;
      ++ints;
      bool touches = false;
      for (Index k = p_.A.begin(j); k < p_.A.end(j) && !touches; ++k) touches = bad[p_.A.index[k]];
      const double v = std::round(opts_.start[j]);
      if (touches || v < lb[j] || v > ub[j]) continue;
      lb[j] = ub[j] = v;
      ++fixed;
    }
    SubMipLimits lim = sub_limits();
    lim.node_limit = 500;
    const double left = std::max(0.0, params_.time_limit - timer_.elapsed());
    // Deterministic mode: no wall-clock cap (it would make the result depend on the machine's speed), an LP
    // iteration limit instead.
    lim.time_limit = params_.deterministic ? left : std::min(5.0, 0.1 * left);
    if (params_.deterministic) lim.iteration_limit = 200000;
    std::vector<double> sol;
    const bool ok = fixed > 0 && lim.time_limit > 0.0 && solve_sub_mip(p_, lb, ub, kInf, lim, sol) &&
                    try_incumbent(sol, "start repair");
    start_taken = ok;
    if (ok) {
      log_.log(1, "Start solution: violates %d rows after presolve; repaired (%d of %d integers kept), objective %.10g\n",
               nbad, fixed, ints, p_.display_sense * (incumbent_.load() + p_.offset));
    } else {
      log_.log(1, "Start solution: violates %d rows after presolve; repair failed, its objective %.10g %s\n", nbad,
               p_.display_sense * start_obj, start_false ? "bounds nothing (MILP_QUAD_INT_SLACK)" : "bounds the search");
    }
    log_.log(2, "  start repair: %s, %d violated rows, %d of %d integers fixed, %.2fs\n", ok ? "found" : "failed", nbad,
             fixed, ints, timer_.elapsed() - t0);
  }
  // The start's own objective stays a cutoff unless the start itself (or a repair at least as good) is the incumbent.
  if (!opts_.start.empty() && !start_false && (!start_taken || incumbent_.load() > start_obj - p_.offset)) {
    external_cutoff_ = std::min(external_cutoff_, start_obj - p_.offset);
    cutoff_.store(prune_threshold(external_cutoff_));
  }
  if (!opts_.start.empty() && !start_false) inc_start_ = start_obj - p_.offset;
  // A constructed point (SearchOptions::candidate): an incumbent like any other if it holds this problem and is
  // better than what there is, else nothing at all.
  if (!opts_.candidate.empty()) {
    const CandidateOrigin& from = opts_.candidate_origin ? *opts_.candidate_origin : kPackRepairOrigin;
    const char* fault = candidate_fault(p_, opts_.candidate, opts_.candidate_objective);
    const bool taken = !fault && try_incumbent(opts_.candidate, from.source);
    from.count(fault ? CandidateOutcome::Lost : taken ? CandidateOutcome::Accepted : CandidateOutcome::Refused);
    log_.log(1, "%s: the point of objective %.10g %s%s\n", from.title, p_.display_sense * opts_.candidate_objective,
             taken   ? "is the first incumbent"
             : fault ? "is dropped, the searched problem does not hold it: "
                     : "is dropped, the search did not take it",
             fault ? fault : "");
  }
  if (!opts_.pc_init.empty()) {
    // Restart: the pseudocosts of the search before, counts capped at the reliability threshold.
    // MILP_RESTART_PC=1: the carried entries are history (counts capped at MILP_RESTART_PC_CAP, default
    // the reliability threshold); 2: estimates only, until a column has observations of its own.
    const int mode = static_cast<int>(knob("MILP_RESTART_PC", kRestartPcDefault));
    const int cap = static_cast<int>(knob("MILP_RESTART_PC_CAP", knob("MILP_REL", 4)));
    pc_.load(opts_.pc_init.capped(std::max(1, cap)), mode >= 2);
    Index carried = 0;
    for (size_t k = 0; k + 1 < opts_.pc_init.cnt.size(); k += 2) carried += opts_.pc_init.cnt[k] + opts_.pc_init.cnt[k + 1] > 0;
    log_.log(2, "  restart: pseudocosts of %d columns carried\n", carried);
  }
  root_lp_.load(p_.A, p_.cost, p_.col_lb, p_.col_ub, p_.row_lb, p_.row_ub);
  root_lp_.set_safe_strict(!p_.bilinear.empty());  // the workers' LPs are copies
  root_lp_.set_integer_columns(p_.is_int);           // MILP_FARKAS_TOL leaves their bounds as they are
  root_lp_.set_objective_offset(p_.offset);
  set_closing_margin(root_lp_);
  // MILP_CARRY_WAIVE (T-0483, off): a carried cut tolerance D is not charged on an objective bound where it is at
  // most 1e-6 (=1) or 1e-6 max(1, |bound|) (=2); not under an integral objective, where 1e-6 at the cutoff is a
  // whole unit. The workers' LPs are copies.
  if (const double waive = knob("MILP_CARRY_WAIVE", 0); waive > 0 && !obj_integral_)
    root_lp_.set_carry_waive(DualSimplex::kCarryWaive, waive >= 2);
  root_lp_.set_seed(params_.seed);
  cut_data_.build(p_);
  pool_ = std::make_unique<NodePool>(threads_, this, &path_bytes_);
  pool_->set_tree_weight(&tw_);
  {
    Index ints = 0;
    for (char c : p_.is_int) ints += c != 0;
    conf_max_nnz_ = std::max<Index>(20, ints / 5 + 20);
    // Each worker keeps up to this many conflicts (~500k nonzeros at most).
    conf_capacity_ = static_cast<size_t>(std::clamp<long long>(500000LL / conf_max_nnz_, 100, 2000));
  }
  fj_start();
  struct FjGuard {
    Search* s;
    ~FjGuard() { s->fj_finish(); }
  } fj_guard{this};

  // Root node is processed on the calling thread to keep its log ordered (not when the start point
  // solved the problem: trivial_solved).
  res.root_bound = trivial_lb_ + p_.offset;
  if (!solved_.load()) {
    Worker w;
    // SearchOptions::work_stop inside the root too (deterministic mode; T-0315): the polls of work_stopped. Before,
    // the root ran to its end (or the clock) and the stop was first tested after it: 11 of T-0293's 85 symmetric
    // models ran to the 300 s clock at 3-8 times --work-limit 1e11 (initial LP, cut rounds, a root dive, the FJ
    // helper's repair), so their work depended on the machine. The root's sequential code runs on this thread, its
    // parallel parts are collected (work::Collect, where the stop is lifted): the count at each poll, and with it
    // where the root stops, depends on the computation only.
    work::StopScope root_work_stop(params_.deterministic ? opts_.work_stop : -1);
    // The work budget of a sub-MIP reaches every LP solve of the search (the copies keep it): the root LP and
    // the cut loop too, which the check after each node does not see (qap10's sub-MIPs: 4 nodes in 27 s).
    if (opts_.work_limit >= 0) root_lp_.set_work_limit(opts_.work_limit);
    // Moved, not copied: nothing reads root_lp_ before it gets the solved root LP back at the end of this block
    // (the tree's workers and a restart read it after that), and a second copy of the matrices through the whole
    // root is 24 bytes per nonzero (square47: 200 MB while the root heuristics hold their own copies).
    w.lp = std::move(root_lp_);
    // The root's LP solves run alone: weight recomputations on a large basis use the idle threads (same
    // weights whatever the count; opm2-z10-s4: three recomputations of 3.5 s each at the root).
    w.lp.set_weight_threads(params_.threads);
    w.pc = &pc_;
    Node root;
    root.id = 0;
    const double t_sym0 = timer_.elapsed();
    detect_symmetry_root();
    rt_sym_ = timer_.elapsed() - t_sym0;
    if (!sym_.empty()) {
      // Generators of orbitope components are handled by orbitopal fixing; orbital branching
      // uses the others only (their supports are disjoint, so both reductions combine).
      std::vector<char> used;
      const double t_orb = timer_.elapsed();
      const bool full = orbitope_full();
      if (std::getenv("MILP_NO_ORBITOPE") == nullptr) orbs_ = detect_packing_orbitopes(p_, sym_, &used, full);
      const double dt_orb = timer_.elapsed() - t_orb;
      // MILP_ORBITOPE_FULL: which columns' path bounds add rows or freeze them (orb_rows).
      Index other_rows = 0, packing_rows = 0;
      for (const Orbitope& o : orbs_) other_rows += o.extra, packing_rows += o.rows;
      if (other_rows > 0) {
        orb_dyn_ = true;
        orb_of_.assign(static_cast<size_t>(p_.num_cols()), -1);
        orb_row_.assign(static_cast<size_t>(p_.num_cols()), -1);
        for (size_t k = 0; k < orbs_.size(); ++k) {
          const Orbitope& o = orbs_[k];
          for (const auto& sw : o.swaps) {
            for (const auto& [a, b] : sw) orb_of_[static_cast<size_t>(a)] = orb_of_[static_cast<size_t>(b)] = static_cast<int>(k);
          }
          for (Index i = 0; i < o.rows + o.extra; ++i) {
            for (Index c = 0; c < o.cols; ++c) {
              orb_of_[static_cast<size_t>(o.at(i, c))] = static_cast<int>(k);
              orb_row_[static_cast<size_t>(o.at(i, c))] = i;
            }
          }
        }
      }
      // Involutions alone in their component (MILP_LEXRED=1, T-0274): lexicographic reduction instead of orbital
      // branching (disjoint supports again; the generators of the orbitopes' components, with MILP_ORBITOPE_FULL
      // those of full orbitopes too, are marked used above and skipped).
      if (lexred_mode() > 0) lex_ = detect_lex_involutions(p_, sym_, &used);
      auto g = std::make_shared<PermGroup>();
      for (size_t k = 0; k < sym_.gens.size(); ++k) {
        if (used.empty() || !used[k]) g->gens.push_back(sym_.gens[k]);
      }
      if (!orbs_.empty() && !debug_sol_.empty()) {
        for (const Orbitope& o : orbs_) orbitope_canonicalize(o, debug_sol_);
        const double v = p_.max_violation(debug_sol_);
        log_.log(0, "DEBUG-SOL: canonicalized for the orbitopes (violation %.3g)\n", v);
        if (v > 1e-6) debug_sol_.clear();
      }
      if (!lex_.empty() && !debug_sol_.empty()) {
        for (const LexInvolution& l : lex_) lexred_canonicalize(l, debug_sol_);
        const double v = p_.max_violation(debug_sol_);
        log_.log(0, "DEBUG-SOL: canonicalized for the lexicographic reduction (violation %.3g)\n", v);
        if (v > 1e-6) debug_sol_.clear();
      }
      if (!lex_.empty()) {
        size_t pairs = 0;
        for (const LexInvolution& l : lex_) pairs += l.pairs.size();
        log_.log(1, "Symmetry: lexicographic reduction on %zu involution(s), %zu integer pairs\n", lex_.size(), pairs);
      }
      if (!orbs_.empty() && full) {
        Index cols = 0;
        for (const Orbitope& o : orbs_) cols += (o.rows + o.extra) * o.cols;
        log_.log(1, "Symmetry: %zu orbitope(s) on %d columns, %d packing rows and %d other rows (rows in branching "
                 "order), %.2fs\n", orbs_.size(), cols, packing_rows, other_rows, dt_orb);
      } else if (!orbs_.empty()) {
        Index cols = 0;
        for (const Orbitope& o : orbs_) cols += o.rows * o.cols;
        log_.log(1, "Symmetry: %zu packing orbitope(s) on %d columns, %.2fs\n", orbs_.size(), cols, dt_orb);
      } else if (dt_orb > 0.1) {
        log_.log(1, "Symmetry: no packing orbitope, %.2fs\n", dt_orb);
      }
      if (!g->gens.empty() && orb_fix_ == 1) {
        // MILP_ORB_FIX=1: the root's group as a filtered form of itself (all generators), filtered below up branches.
        PermGroup f;
        f.ids.resize(g->gens.size());
        for (size_t k = 0; k < f.ids.size(); ++k) f.ids[k] = static_cast<int>(k);
        f.base = std::move(g);
        root.sym = make_filtered(std::move(f));
      } else if (!g->gens.empty()) {
        if (orb_fix_) g->serial = ++ofix_serial_;  // MILP_ORB_FIX=2: keys the workers' orbit caches
        root.sym = std::move(g);
      }
      if (orb_fix_ && root.sym) root.sym->orbits(p_.num_cols(), root_orbs_);
      // The orbitopes' static fixings (orbitopal fixing on the model bounds: the zeros above the diagonal) on the
      // root LP before the root LP and cut loop, so that its cuts see them (graph20-20-1rand: a 37 x 37 packing
      // orbitope, 666 zeros; without them the cut loop stayed at -37, the root node's propagation reached -19).
      // They hold at every node (node propagation derives them again), so the cuts derived with them are valid
      // for the representatives the search keeps; they are not global bounds, and a restart's problem (its
      // global bounds plus these cuts) still contains a representative of every optimum.
      // Opt-in MILP_ORB_ROOT_FIX=1 (Mac, 4 threads: graph20-20-1rand root -19 -> -17.64 but its tree no shorter in one
      // run, drayage-25-23 2.7 / 5.4 s vs 3.4 / 3.5 s, neos-911970 1.3 / 1.1 vs 2.3 / 1.2 s: not measured broadly).
      static const bool orb_root_fix = knob("MILP_ORB_ROOT_FIX", 0) > 0;
      if (orb_root_fix && !orbs_.empty()) {
        std::vector<double> lb = p_.col_lb, ub = p_.col_ub;
        std::vector<Index> tight;
        std::vector<char> ones;
        bool ok = true;
        for (const Orbitope& o : orbs_) ok = ok && (o.rows == 0 || orbitope_propagate(o, lb, ub, tight, ones));
        if (ok) {
          for (Index j : tight) w.lp.set_col_bounds(j, lb[j], ub[j]);
          log_.log(2, "  orbitopes: %zu static fixings on the root LP\n", tight.size());
        }
      }
    }
    Node children[2];
    pool_->set_worker_bound(0, -kInf);
    const double t_rlp0 = timer_.elapsed();
    if (folded_root(w.lp)) {
    } else if (use_barrier_root()) barrier_root(w.lp);
    else if (use_concurrent_root()) concurrent_root(w.lp);
    rt_lp_ += timer_.elapsed() - t_rlp0;
    if (opts_.root_cuts && p_.is_int.end() != std::find(p_.is_int.begin(), p_.is_int.end(), 1)) {
      std::vector<Cut> dropped;
      static const bool no_lurk = std::getenv("MILP_NO_LURKRC") != nullptr;
      const bool lurk = !no_lurk && std::getenv("MILP_NO_RCFIX") == nullptr;
      if (lurk) {
        lurk_lo_.assign(p_.num_cols(), -kInf);
        lurk_up_.assign(p_.num_cols(), -kInf);
      }
      // The first call comes after the initial LP solve: its iterations (the root dive budget).
      std::function<void(const DualSimplex&)> on_lp = [this, lurk](const DualSimplex& lp) {
        if (root_lp0_iters_ < 0) root_lp0_iters_ = lp.iterations();
        // Sub-MIP job progress after every LP of the cut loop, not only at the root's end: the deterministic
        // barrier waits for a running job until its progress passes its due point, and a job reporting nothing
        // until its root was done kept it waiting through the whole root (pk1, 4 threads: 20-70 ms per wait;
        // waits 2.32 -> 2.23 s alone, 2.08 -> 1.38 s with MILP_DET_JOB_SHARE=1). The final progress is the same,
        // so the jobs enter where they did.
        // MILP_DET_ROOT_PROGRESS=0: at the root's end only.
        static const bool root_progress = knob("MILP_DET_ROOT_PROGRESS", 1) > 0;
        if (opts_.progress && root_progress) {
          opts_.progress->fetch_add(lp.iterations() - root_progress_);
          root_progress_ = lp.iterations();
        }
        note_root_lp_bound(lp);  // optimal LPs only: a global bound
        if (lurk) record_lurking(lp);
        if (clh_on_) clh_point(lp);
      };
      // Reduced-cost fixing between cut rounds against the current cutoff (deterministic: the one at the start).
      // MILP_INC_BELOW_BOUND: an incumbent dropped by the root LP's bound (below_bound_recheck) takes the start's
      // value with it; deterministic mode then reads the values that check left.
      const double cutoff0 = cutoff_.load();
      std::function<double()> cutoff_fn = [this, cutoff0, det = params_.deterministic]() {
        if (!det) return cutoff_.load();
        return below_demoted_.load() > 0 ? below_after_cutoff_.load() : cutoff0;
      };
      // Stop the cut rounds once the incumbent closes the gap (deterministic: the incumbent at the start).
      const double inc0 = incumbent_.load();
      // MILP_DET_CUT_SYNC (opt-in): deterministic mode syncs the FJ / local-MIP helper at every cut round (points
      // up to the previous release enter, no wait in the usual case) and releases the LP's work since the last
      // round (work units and the helper's effort units are both about 1 ns). Before, a root LP under
      // MILP_DET_ROOT_SYNC iterations left the helper at its first 1e6 units for the whole cut loop
      // (neos-960392: local MIP has -221 at 1.4 s in the default mode, -2 at 3.7 s here).
      static const bool det_cut_sync = knob("MILP_DET_CUT_SYNC", 0) != 0;
      long long fj_work_mark = 0;
      std::function<bool(double)> gap_fn = [this, inc0, det = params_.deterministic, &w, &fj_work_mark](double lb) {
        if (!det) return gap_closed(lb);
        if (!det_cut_sync || !fj_sync_) return gap_closed_at(lb, below_demoted_.load() > 0 ? below_after_inc_.load() : inc0);
        const long long work = w.lp.work();
        const double t0 = timer_.elapsed();  // statistics only
        fj_sync(work - fj_work_mark, true);
        root_fj_wait_ += timer_.elapsed() - t0;
        ++root_fj_syncs_;
        fj_work_mark = work;
        return solved_.load() || gap_closed_at(lb, incumbent_.load());
      };
      // Deterministic mode: the FJ / local-MIP helper's points also enter during a long initial root LP, every
      // MILP_DET_ROOT_SYNC iterations (default 5000; 0: at the end of the root cut loop only), each release
      // paying for those iterations at the tree's rate (iterations x rows, MILP_FJ_RATE). Before, the helper
      // stopped after 1e6 effort units until then (ns1116954: local MIP's point is optimal by the trivial bound,
      // but the 131k-row root LP took 53 s and the root node the rest of the time limit: no incumbent). The
      // solve stops once an incumbent meets the trivial bound.
      static const long long det_root_sync = static_cast<long long>(knob("MILP_DET_ROOT_SYNC", 5000));
      std::function<bool(long long)> lp_checkpoint;
      if (fj_sync_ && det_root_sync > 0) {
        lp_checkpoint = [this](long long) {
          static const double fj_rate = knob("MILP_FJ_RATE", 1.0);
          const double t0 = timer_.elapsed();  // statistics only
          fj_sync(static_cast<long long>(fj_rate * static_cast<double>(det_root_sync) * p_.num_rows()), true);
          root_fj_wait_ += timer_.elapsed() - t0;
          ++root_fj_syncs_;
          return !solved_.load();
        };
      }
      // Objective propagation with clique implications against the cutoff (deterministic: the one at the start)
      // after the initial LP and between the rounds, whenever the cutoff improved: global fixings, kept in the LP
      // and published for the root node (gfix_log_; glb_ is set up there). hypothyroid-k1: local MIP finds the
      // optimum -2851 at 1.3 s, before the initial LP ends; 74 fixings lift the LP from -2902.85 to -2851, while 29
      // cut rounds took it to -2861.5 in 27 s.
      std::function<Index(std::vector<double>&, std::vector<double>&, std::vector<Index>&)> fix_fn =
          [this, cutoff0, det = params_.deterministic](std::vector<double>& lb, std::vector<double>& ub,
                                                        std::vector<Index>& changed) -> Index {
        const double co = !det ? cutoff_.load() : below_demoted_.load() > 0 ? below_after_cutoff_.load() : cutoff0;
        if (!is_finite(co) || co >= ocl_cut_cutoff_) return 0;
        std::lock_guard<std::mutex> lk(gfix_mu_);
        ocl_cut_cutoff_ = co;
        const Index k = obj_clique_fix(co, lb, ub, changed);
        for (Index j : changed) {
          if (!glb_.empty()) glb_[j] = std::max(glb_[j], lb[j]), gub_[j] = std::min(gub_[j], ub[j]);
          gfix_log_.push_back({j, lb[j], ub[j]});
        }
        return k;
      };
      // Heuristics between root cut rounds: level 2 by default (MILP_CUTLOOP_HEUR=0 switches them off). Four
      // comparisons, all WRONG 0: screen 0.974, 240 set 0.984 [0.973, 0.997], core on new seeds 0.966 [0.933,
      // 0.999], 240 set on new seeds 0.989 [0.977, 1.000]. Not in deterministic mode.
      static const int clh_knob = static_cast<int>(knob("MILP_CUTLOOP_HEUR", 2));
      clh_on_ = clh_knob > 0 && !params_.deterministic && opts_.sub_mip_heuristics && opts_.root_heuristics;
      clh_level_ = clh_on_ ? clh_knob : 0;
      clh_rec_ = false;
      if (clh_on_) {  // tasks of an earlier loop of this search, if any, are gone before the flag is cleared
        for (ClhSlot& slot : clh_slot_) {
          if (slot.th.joinable()) slot.th.join();
          slot.state = 0;
        }
        clh_stop_ = false;
      }
      const double t_loop0 = timer_.elapsed();
      // MILP_INC_BELOW_BOUND: the LPs solved to their ends, their bounds check the incumbent (below_bound_recheck).
      const CutLoopStats cs = root_cut_loop(p_, w.lp, params_, log_, timer_, below_on() ? kInf : inc0, &cut_data_,
                                            !opts_.sub_mip_heuristics || opts_.no_zerohalf,
                                            use_pool_ ? &dropped : nullptr, on_lp, opts_.stop_flag, cutoff_fn,
                                            opts_.root_cut_rounds, gap_fn,
                                            root_lp_race_iters_ + (barrier_equiv() ? root_lp_equiv_iters_ : 0),
                                            lp_checkpoint, det_root_sync, root_sep_threads(), fix_fn,
                                            !no_time_shares(), obj_integral_, &debug_sol_);
      clh_end();
      if (cs.initial_infeasible) note_root_infeasible(w.lp);
      rt_pre_lp_ = rt_lp_;
      rt_loop_ += timer_.elapsed() - t_loop0, rt_lp_ += cs.initial_lp_time, rt_sep_ += cs.sep_time, rt_resolve_ += cs.resolve_time;
      if (barrier_equiv() && root_barrier_time_ > 0.0 && root_lp_equiv_iters_ == 0 && !params_.deterministic &&
          cs.resolve_iterations >= 200 && cs.resolve_time > 0.0) {
        // --lp-method barrier (no simplex raced it): the barrier's time at the rate of the cut rounds' warm
        // re-solves (wall clock: opportunistic mode only). triptim1: 18.8 s at ~1500 iterations/s.
        root_lp_equiv_iters_ = static_cast<long long>(root_barrier_time_ * static_cast<double>(cs.resolve_iterations) /
                                                      cs.resolve_time);
      }
      if (!debug_sol_.empty()) {
        const SparseMatrix& RR = w.lp.scaled_row_matrix();
        for (Index i = p_.num_rows(); i < w.lp.num_rows(); ++i) {
          double act = 0.0;
          const double us = w.lp.row_unscale(i);
          for (Index k = RR.begin(i); k < RR.end(i); ++k) act += (RR.value[k] * us) * debug_sol_[RR.index[k]];
          // MILP_CUT_ROWTOL=128: a tight carried row is valid at its side + d_c (a widened one has it in its side).
          const double ub = -w.lp.var_lower(w.lp.num_cols() + i) + w.lp.lazy_carry(i);
          if (act > ub + 1e-6 * (1.0 + std::abs(ub))) log_.log(0, "DEBUG-SOL: root cut row %d violated (%g > %g)\n", i, act, ub);
        }
        for (const Cut& c : dropped) {
          const double rhs = c.rhs + (carry_lazy_ ? c.tol : 0.0);
          if (c.activity(debug_sol_.data()) > rhs + 1e-6 * (1.0 + std::abs(rhs))) log_.log(0, "DEBUG-SOL: dropped root cut (%s) violated\n", c.origin);
        }
      }
      // Root LP and cut loop work (not in lp_iters_) for sub-MIP job progress.
      if (opts_.progress) opts_.progress->fetch_add(w.lp.iterations() - root_progress_);
      if (use_pool_) {
        const long long nnz = static_cast<long long>(p_.A.index.size());
        ncp_max_ = static_cast<size_t>(knob("MILP_POOL_MAX", 20000));
        ncp_max_nnz_ = static_cast<long long>(knob("MILP_POOL_NNZ_MULT", 1.0) * static_cast<double>(std::clamp<long long>(10 * nnz, 200000, 4000000)));
        pool_publish(dropped, nullptr);
      }
      // The root LP before cuts and before the objective-clique fixings (ROOTSTAT lp=).
      root_cs_before_ = cs.rounds > 0 || cs.global_fixed > 0 ? cs.bound_before : w.lp.objective();
      root_cs_rounds_ = cs.rounds;
      root_cs_cuts_ = cs.cuts_added;
      root_sepa_ = cs.sepa;
      carry_root_cuts(cs);
      if (cs.rounds > 0) {
        log_.log(1, "Cuts: %d rounds, %d cuts, bound %.10g -> %.10g\n", cs.rounds, cs.cuts_added,
                 p_.display_sense * (cs.bound_before + p_.offset), p_.display_sense * (cs.bound_after + p_.offset));
      }
    }
    // Deterministic point: FJ results enter before the root node (after syncs during the root LP: those up to
    // the previous release, as in the tree, so that the root does not wait for the latest one).
    if (root_fj_syncs_ > 0) log_.log(2, "  root LP: %lld FJ syncs (waited %.2fs)\n", root_fj_syncs_, root_fj_wait_);
    fj_sync(3 * w.lp.iterations() * p_.num_rows(), root_fj_syncs_ > 0);
    fj_iters_mark_ = lp_iters_.load();
    // Solved (deterministic mode: an incumbent at the trivial bound from a sync above): the root LP was stopped.
    int nc = solved_.load() ? 0 : process(w, root, children);
    while (root_redo_ && !stop_.load()) {
      // Root strong branching fixed variables globally: a few cut rounds on the tightened root LP
      // (global bounds only: the root node's reduced-cost fixings are dropped first), then the root
      // again (propagation of the fixings, LP, another strong branching pass).
      root_redo_ = false;
      static const int kSbCuts = static_cast<int>(knob("MILP_ROOT_SB_CUTS", 5));
      for (Index j : w.changed) w.lp.set_col_bounds(j, w.glb[j], w.gub[j]);
      if (kSbCuts > 0 && root_cs_rounds_ > 0) {
        CutLoopOptions co;
        co.max_rounds = kSbCuts;
        co.max_rounds_cheap = 0;
        co.degenerate_rounds = 0;
        co.keep_rows = true;  // the root cut loop's rows stay (its cuts are what the bound rests on)
        co.tol = params_.tol;
        co.zerohalf = opts_.sub_mip_heuristics && !opts_.no_zerohalf;
        co.stop = opts_.stop_flag;
        co.threads = root_sep_threads();
        co.debug_point = &debug_sol_;  // as the orbitopes left it: this loop's LP has root strong branching's fixings
        // At most 10% of the time left; deterministic mode (no_time_shares): the time limit only, the loop has
        // kSbCuts rounds.
        if (is_finite(params_.time_limit)) {
          co.time_limit = no_time_shares() ? params_.time_limit
                                           : timer_.elapsed() + 0.1 * (params_.time_limit - timer_.elapsed());
        }
        std::vector<Cut> dropped;
        const double t_loop0 = timer_.elapsed();
        const CutLoopStats cs = cut_loop(p_, w.lp, co, log_, timer_, cutoff(w), nullptr, &cut_data_,
                                         use_pool_ ? &dropped : nullptr);
        rt_loop_ += timer_.elapsed() - t_loop0, rt_lp_ += cs.initial_lp_time, rt_sep_ += cs.sep_time, rt_resolve_ += cs.resolve_time;
        if (use_pool_) pool_publish(dropped, nullptr);
        root_cs_rounds_ += cs.rounds;
        root_cs_cuts_ += cs.cuts_added;
        root_sepa_.gmi_rows += cs.sepa.gmi_rows, root_sepa_.gmi_replaced += cs.sepa.gmi_replaced;
        root_sepa_.gmi_skipped += cs.sepa.gmi_skipped, root_sepa_.gmi_row_work += cs.sepa.gmi_row_work;
        root_sepa_.gmi_extra_work += cs.sepa.gmi_extra_work;
        carry_root_cuts(cs);
        if (cs.rounds > 0) {
          log_.log(2, "  cuts after root strong branching: %d rounds, %d cuts, bound %.10g -> %.10g\n", cs.rounds,
                   cs.cuts_added, p_.display_sense * (cs.bound_before + p_.offset),
                   p_.display_sense * (cs.bound_after + p_.offset));
        }
      }
      nc = process(w, root, children);
    }
    if (root_sb_probes_ > 0) {
      log_.log(1, "Root strong branching: %d passes%s, %lld probes, %lld LP iterations, %lld fixings, bound %.10g\n",
               root_sb_passes_, root_sb_aborted_ > 0 ? " (aborted: nothing learned)" : "", root_sb_probes_,
               root_sb_iters_, root_sb_fixed_, p_.display_sense * (std::max(root_bound_.load(), root_sb_bound_) + p_.offset));
    }
    root_done_ = true;
    {
      // Machine-readable root summary (benchmarks/tools/rootgap.py): bound after the root node (the
      // incumbent if the root was pruned), the root LP bound before cuts and the root cut loop.
      double rb = incumbent_.load();
      if (nc > 0) {
        rb = kInf;
        for (int k = 0; k < nc; ++k) rb = std::min(rb, std::max(children[k].bound, root_bound_.load()));
      }
      log_.log(1, "ROOTSTAT bound=%.12g lp=%.12g nodelp=%.12g rounds=%d cuts=%d rows=%d time=%.3f\n",
               p_.display_sense * (rb + p_.offset), p_.display_sense * (root_cs_before_ + p_.offset),
               p_.display_sense * (root_bound_ + p_.offset), root_cs_rounds_, root_cs_cuts_,
               static_cast<int>(w.lp.num_rows() - p_.num_rows()), timer_.elapsed());
      if (gmi_reagg_mode() != 0) {
        // MILP_GMI_REAGG (gomory.cpp): the root cut loops' GMI rows, those whose cut came from the recomputed row,
        // those given up, and the work of the tableau rows and of the recomputing pass.
        log_.log(1, "GMIREAGG mode=%d rows=%lld replaced=%lld skipped=%lld rowwork=%lld extrawork=%lld\n",
                 gmi_reagg_mode(), root_sepa_.gmi_rows, root_sepa_.gmi_replaced, root_sepa_.gmi_skipped,
                 root_sepa_.gmi_row_work, root_sepa_.gmi_extra_work);
      }
      const double total = timer_.elapsed() - t_start_;
      // The loops' own first solves are in rt_lp_ and in rt_loop_; the LP solved before the loop only in rt_lp_.
      const double in_loop_lp = rt_lp_ - rt_pre_lp_;
      log_.log(1, "Root time: %.2fs: first LP %.2f, cut separation %.2f, cut re-solves %.2f, rest of the cut loops %.2f,"
               " heuristics %.2f, strong branching %.2f, symmetry %.2f, other %.2f\n", total, rt_lp_, rt_sep_, rt_resolve_,
               rt_loop_ - in_loop_lp - rt_sep_ - rt_resolve_, rt_heur_, rt_sb_, rt_sym_,
               total - rt_loop_ - rt_pre_lp_ - rt_heur_ - rt_sb_ - rt_sym_);
      log_unperturb_counts("Unperturbation at the root");
    }
    report_progress();
    pool_->set_worker_bound(0, kInf);
    root_lp_ = w.lp;  // workers start from the solved root basis
    if (root_lp_.carry_widened()) root_lp_.tighten_carried_rows();  // MILP_CUT_ROWTOL=128: tight in every node LP
    root_lp_.set_weight_threads(1);
    root_units_ = w.lp.work();
    static const bool cutprop = std::getenv("MILP_CUTPROP") != nullptr;
    if (cutprop && root_lp_.num_rows() > p_.num_rows()) {
      auto pp = std::make_unique<MipProblem>(p_);
      SparseMatrix R = p_.A.transpose();
      const SparseMatrix& LR = root_lp_.scaled_row_matrix();
      const Index n = p_.num_cols();
      std::vector<double> lrv;
      for (Index i = p_.num_rows(); i < root_lp_.num_rows(); ++i) {
        lrv.assign(LR.value.begin() + LR.begin(i), LR.value.begin() + LR.end(i));
        const double us = root_lp_.row_unscale(i);
        for (double& v : lrv) v *= us;
        R.append(LR.index.data() + LR.begin(i), lrv.data(), LR.end(i) - LR.begin(i));
        // MILP_CUT_ROWTOL=128: propagation takes the cut rows at their sides relaxed by d_c.
        const double cr = root_lp_.lazy_carry(i);
        pp->row_lb.push_back(cr > 0.0 ? -root_lp_.var_upper(n + i) - cr : -root_lp_.var_upper(n + i));
        pp->row_ub.push_back(cr > 0.0 ? -root_lp_.var_lower(n + i) + cr : -root_lp_.var_lower(n + i));
      }
      R.num_minor = n;
      pp->A = R.transpose();
      prop_p_ = std::move(pp);
    }
    root_rows_to_pool(children, nc);
    res.root_lp_work = root_work(w.lp);
    res.root_time = root_elapsed();
    res.root_bound = std::max(root_bound_.load(), trivial_lb_) + p_.offset;
    res.root_lns_ran = root_lns_ran_;
    res.root_lns_improved = root_lns_improved_;
    for (int k = 0; k < nc; ++k) pool_->push(std::move(children[k]));
    if (!stop_.load()) tree_bound_on_ = true;  // a root cut short may leave nothing in the pool without a proof
  }

  // A root that ended past the time limit (its heuristics run up to it) starts no restart and no tree: the
  // workers check the limit after a node, and a node LP of a large model refactorizes before its own check
  // (ns1116954 deterministic, 2 threads: root RENS to 121.4 s, then a 2 s tree round, 123.4 s in all).
  if (!stop_.load() && timer_.elapsed() > params_.time_limit) {
    std::lock_guard<std::mutex> lk(stop_mu_);
    if (stop_reason_ == Status::Unknown) stop_reason_ = Status::TimeLimit;
    stop_ = true;
  }
  // Nor a root past the work limit (deterministic mode; a root its work stop cut short after its LP, in a cut round,
  // a heuristic or strong branching, ends here: T-0315).
  if (!stop_.load() && pool_->size() > 0 && !gap_closed(pool_->lower_bound())) work_stop_check(work::now());
  // MILP_SOFT_GRID=2: no restart and no tree where the root's bound is enough with the certificate.
  if (opts_.soft_grid && pool_->size() > 0 && !gap_closed(pool_->lower_bound()) && soft_grid_closes()) stop_ = true;

  // Root restart: if the root fixed many integer variables globally (reduced-cost fixing, root strong
  // branching, conflicts), hand the tightened problem plus root cuts back for a fresh presolve.
  // Rule and budget: SearchOptions (set by solver.cpp, see RestartRule there), root_restart_decision.
  if (restart_allowed() && !stop_.load() && pool_->size() > 0) {
    Index ints = 0, newly_fixed = 0;
    RestartDecision d = restart_check(res.root_lp_work, res.root_time, &ints, &newly_fixed);
    if (root_sb_skipped_ && d.outcome != RestartDecision::Restart) {
      // Decided before root strong branching, which was skipped for it (opportunistic mode: the root's
      // time grew since; the fixings can only have grown).
      log_.log(2, "  root restart: decided before root strong branching (now: %s)\n",
               d.refused ? d.refused : "too few fixings");
      d.outcome = RestartDecision::Restart;
    }
    if (ints > 0 && d.outcome == RestartDecision::TooFew) {
      log_.log(2, "  root restart: %d of %d integer variables fixed at the root (%d needed)\n", newly_fixed, ints, d.need);
    }
    if (d.outcome != RestartDecision::TooFew) {
      // From the second root restart on: only after a restart whose presolve removed enough, and while
      // the restarted roots stay within the budget (work in deterministic mode, time otherwise).
      if (d.outcome == RestartDecision::Refused) {
        log_.log(1, "Restart: %d of %d integer variables fixed at the root, no restart (%s)\n", newly_fixed, ints, d.refused);
      } else {
        // MILP_ROOT_RENS_ASYNC: the root RENS left beside the tree ends first (the root waited for it before), so
        // that its point and the fixings it brings go with the restart, and are counted (swath3: 410 fixed
        // counted before it ended, 1274 with its point).
        if (rens_side_th_.joinable()) {
          rens_side_join(false);
          restart_check(res.root_lp_work, res.root_time, &ints, &newly_fixed);
        }
        log_.log(1, "Restart %d: %d of %d integer variables (%.1f%%) fixed at the root\n", opts_.restarts_done + 1,
                 newly_fixed, ints, 100.0 * static_cast<double>(newly_fixed) / static_cast<double>(ints));
        fill_restart(res, false);
        stop_ = true;  // skip the tree; the caller restarts
      }
    }
  }
  if (!stop_.load()) tree_fixed0_ = count_global_fixed();

  if (!stop_.load() && pool_->size() > 0) {
    const bool det = params_.deterministic && threads_ > 1;
    det1_ = params_.deterministic && !det && det_no_clock();
    // Reference of the sparse basis form: the root basis (columns and base rows).
    if (root_lp_.num_cols() > 0) ref_basis_ = std::make_shared<const std::vector<VarStatus>>(root_lp_.get_basis().status);
    build_impl_store_now();  // MILP_IMPL_PROP (before the resident size the tree's memory is measured from)
    memcount_ = params_.deterministic && opts_.check_resident && opts_.heap_base != SearchOptions::kNoHeapBase &&
                heap::enabled();
    if (!det && !memcount_ && opts_.check_resident) base_rss_ = std::max(0LL, resident_bytes() - tree_bytes());
    log_.log(1, "Branch-and-bound with %d threads%s\n", threads_, det ? " (deterministic)" : "");
    // MILP_NODE_GRID = r (default 0: off): the queue's keys on a grid of r x max(1, |root bound|), so that nodes
    // whose bounds differ by round-off only are ties and the deeper one goes first (NodePool::grid_key).
    // MILP_NODE_INTGRID=1: with an objective of integer values the bound keys are the integers the bounds stand
    // for (all nodes of one level are ties).
    static const double node_grid = knob("MILP_NODE_GRID", 0.0);
    static const bool node_intgrid = knob("MILP_NODE_INTGRID", 0.0) > 0.0;
    if ((node_grid > 0.0 || (node_intgrid && obj_integral_)) && is_finite(root_bound_)) {
      // MILP_NODE_GRID_HEAPS: 1 the best-bound heap only, 2 the estimate heap only, 3 both (default).
      static const int node_grid_heaps = static_cast<int>(knob("MILP_NODE_GRID_HEAPS", 3));
      pool_->set_key_grid(node_grid * std::max(1.0, std::abs(root_bound_)), node_intgrid && obj_integral_, node_grid_heaps);
    }
    hunt_start();
    if (node_lp_cap_rel() > 0.0) {  // MILP_NODE_LP_CAP (node_solve): from the root LP's work (its cut rounds included)
      node_cap_ = static_cast<long long>(
          std::min(4e18, std::max(node_lp_cap_min(), node_lp_cap_rel() * static_cast<double>(root_units_))));
      std::lock_guard<std::mutex> lk(cap_mu_);
      cap_stopped_.clear();
      log_.log(2, "  node LP cap %.3g work units (MILP_NODE_LP_CAP)\n", static_cast<double>(node_cap_));
    }
    if (det) {
      run_deterministic();
    } else {
      // Root heuristics beside the tree (MILP_ROOT_HEUR_ASYNC): H threads run them while the tree starts on
      // the others, then become tree workers too. MILP_ROOT_RENS_ASYNC: the root RENS left beside the tree (its
      // sub-MIP's thread) holds one thread the same way; the helper waits for it, then works on the tree.
      const bool rens_beside = !heur_w_ && rens_side_th_.joinable() && threads_ > 1;
      const int H = heur_w_ ? heur_threads_ : rens_beside ? 1 : 0;
      std::vector<std::thread> threads;
      tree_work_.assign(static_cast<size_t>(std::max(threads_, 1)), 0);
      tree_work0_ = work::now();
      tree_stop_left_ = threads_ == 1 ? work::stop_left() : -1;
      for (int t = 0; t < threads_ - H; ++t) threads.emplace_back(inherit_interrupt([this, t] { worker_loop(t); }));
      std::thread heur;
      if (H > 0) {
        if (rens_beside) log_.log(2, "  root RENS beside the tree on 1 of %d threads\n", threads_);
        else log_.log(2, "  root heuristics beside the tree on %d of %d threads\n", H, threads_);
        heur = std::thread(inherit_interrupt([this, H, rens_beside] {
          if (rens_beside) {
            rens_side_th_.join();
            log_.log(2, "  root RENS beside the tree done at %.2fs, %lld nodes\n", timer_.elapsed(), nodes_.load());
          } else {
            // MILP_ROOT_RENS_ASYNC with MILP_ROOT_HEUR_RULE_BUDGET: a RENS released in a wait that left other work ends
            // first (its cap is the wait's end), so that no more than H threads run beside the tree.
            if (rens_side_th_.joinable()) rens_side_th_.join();
            {
              LocalStopScope scope(&heur_stop_);
              root_heuristics(*heur_w_, H, heur_t_root_, heur_part_);
              rh_runs_ = ~0u, rh_runs_lns_ = true;  // MILP_ROOT_HEUR_RULE_BUDGET: what the wait left has run
            }
            early_lns_open_ = false;  // MILP_ROOT_HEUR_RULE: the helper's early LNS ends with them
            log_.log(2, "  root heuristics done at %.2fs, %lld nodes\n", timer_.elapsed(), nodes_.load());
          }
          // Their incumbents fix columns globally (root reduced-cost fixing): the restart the root would have
          // made after them, now (worker 0 checks only every 128 of its nodes).
          check_tree_restart(false);
          std::vector<std::thread> late;
          for (int t = threads_ - H + 1; t < threads_; ++t) late.emplace_back(inherit_interrupt([this, t] { worker_loop(t); }));
          worker_loop(threads_ - H);
          for (auto& th : late) th.join();
        }));
      }
      for (auto& th : threads) th.join();
      if (heur.joinable()) {
        heur_stop_ = true;
        heur.join();
        res.root_lns_ran = root_lns_ran_;
        res.root_lns_improved = root_lns_improved_;
      }
      early_lns_open_ = false;
      heur_w_.reset();
      for (long long tw : tree_work_) work::add(tw);
    }
    if (below_bound_) {
      // MILP_INC_BELOW_BOUND: what the tree proved (as the final bound below reads it before later points).
      double lb = std::min(pool_->lower_bound(), incumbent_.load());
      {
        std::lock_guard<std::mutex> lk(stop_mu_);
        lb = std::min(lb, lost_bound_);
      }
      below_note_bound(std::min({lb, refused_lp_bound_.load(), below_lp_lost(incumbent_.load())}));
    }
    maybe_log(true);
    log_.log(2, "Tree weight %.6g from %lld leaves (%.6g open), %lld nodes; last size estimate %.3g nodes\n",
             tw_.weight(), tw_.leaves(), pool_->open_weight(), nodes_.load(), est_nhat_);
    if (conf_free_kept_.load() > 0) {  // not with MILP_CONFLICT_FREEDROP=0
      log_.log(1, "Conflict proofs keeping a tiny term on an unbounded column: %lld, %lld of them accepted\n",
               conf_free_kept_.load(), conf_free_kept_ok_.load());
    }
    if (conf_learned_.load() > 0) {
      log_.log(1, "Conflicts: %lld learned (%lld from propagation), %lld nodes pruned by conflict propagation\n",
               conf_learned_.load(), prop_conf_learned_.load(), conf_pruned_.load());
      if (gdead_.load()) {
        log_.log(1, "  nodes closed by the empty global domain (MILP_CONF_GLOBAL_EMPTY): %lld\n", gdead_closed_.load());
      }
      if (conf_gate_) {
        log_.log(1, "  conflict gate: %lld closes, %lld re-tests, %lld nodes with the gate closed\n", cg_closes_.load(),
                 cg_opens_.load(), cg_closed_nodes_.load());
      }
      if (prop_conf_learned_.load() > 0) {
        log_.log(2, "  clauses: %.1f literals on average, %lld LP proofs not analysed (trail mismatch)\n",
                 static_cast<double>(prop_conf_lits_.load()) / static_cast<double>(prop_conf_learned_.load()),
                 trail_mismatch_.load());
      }
      if (gr_calls_.load() > 0) {
        const long long n = std::max(1LL, gr_learned_.load());
        log_.log(1, "  cut-based conflicts: %lld calls, %lld learned (%lld UIP, %lld partial), %.1f nonzeros,"
                 " %.2f steps/call, %lld reduced (%lld MIR), %.2f s; failures: start %lld, no step %lld, clause %lld,"
                 " reduction %lld, cont. decision %lld, limit %lld, numerics %lld, final %lld\n",
                 gr_calls_.load(), gr_learned_.load(), gr_uip_.load(), gr_partial_.load(),
                 static_cast<double>(gr_nnz_.load()) / static_cast<double>(n),
                 static_cast<double>(gr_steps_.load()) / static_cast<double>(gr_calls_.load()), gr_reduced_.load(),
                 gr_mir_.load(), 1e-9 * static_cast<double>(gr_ns_.load()), gr_fail_[1].load(), gr_fail_[2].load(),
                 gr_fail_[3].load(), gr_fail_[4].load(), gr_fail_[5].load(), gr_fail_[6].load(), gr_fail_[7].load(),
                 gr_fail_[8].load());
      }
    }
    if (oa_rounds_.load() > 0) {
      log_.log(1, "Outer approximation at nodes: %lld rounds, %lld cuts; %lld conic subproblems at integral points (%lld"
               " feasible, %lld infeasible)\n", oa_rounds_.load(), oa_cuts_.load(), oa_nlp_solves_.load(),
               oa_nlp_feasible_.load(), oa_nlp_infeasible_.load());
    }
    if (oa_unproven_.load() > 0) {
      log_.log(1, "Conic infeasibility without a proof on the model's rows (MILP_OA_PROOF): %lld assignments left open\n",
               oa_unproven_.load());
    }
    if (use_pool_ && ncp_rounds_.load() > 0) {
      log_.log(1, "Cut pool: %zu cuts (%lld deleted), %lld node rounds re-added %lld cuts, %lld rows aged out; rounds"
               " at every %d-th node, %lld strips\n",
               ncp_.size(), ncp_purged_.load(), ncp_rounds_.load(), ncp_added_.load(), ncp_removed_.load(),
               pool_interval_.load(), ncp_stripped_.load());
      if (log_.verbosity() >= 2) {
        // Exact duplicates (same coefficients) among the live pool cuts.
        std::lock_guard<std::mutex> lk(ncp_mu_);
        std::unordered_set<uint64_t> seen;
        size_t live = 0;
        for (const auto& c : ncp_) {
          if (!c) continue;
          ++live;
          uint64_t h = 1469598103934665603ULL;
          for (size_t k = 0; k < c->idx.size(); ++k) {
            uint64_t b;
            std::memcpy(&b, &c->val[k], sizeof b);
            h = (h ^ static_cast<uint64_t>(c->idx[k])) * 1099511628211ULL;
            h = (h ^ b) * 1099511628211ULL;
          }
          seen.insert(h);
        }
        log_.log(2, "  cut pool: %zu live cuts, %zu distinct coefficient vectors (%lld duplicates mapped to live cuts);"
                 " %lld node rounds without a bound change, %lld pool rows removed without ever binding\n", live,
                 seen.size(), ncp_dups_, ncp_flat_rounds_.load(), ncp_never_bind_.load());
      }
    }
    if (use_pool_) {
      log_.log(2, "  cut pool holds: %lld deleted cuts held from a worker's LP, %lld warm starts without a held cut"
               " (cold)\n", ncp_reheld_.load(), ncp_held_miss_.load());
    }
    if (mem_peak_.load() > 0) {
      log_.log(mem_drains_.load() > 0 || mem_stripped_.load() > 0 ? 1 : 2,
               "Memory: tree peak %.1f MB (of %.1f MB), %lld drain phases (%lld left, bound +%.6g in them),"
               " %lld stored bases dropped, %lld cut-off nodes purged, %lld queue compactions\n",
               mem_peak_.load() / 1048576.0, mem_limit_bytes() / 1048576.0, mem_drains_.load(), mem_drain_exits_,
               drain_rise_, mem_stripped_.load(), mem_purged_, pool_->compactions());
    }
    if (lp_work_total_.load() > 0) {
      log_.log(2, "  propagation work %.3g, %.1f%% of the node LP work\n", static_cast<double>(prop_work_total_.load()),
               100.0 * static_cast<double>(prop_work_total_.load()) / static_cast<double>(lp_work_total_.load()));
    }
    if (obj_prop_calls_.load() + obj_prop_skipped_.load() > 0) {
      log_.log(2, "  objective propagation: %lld nodes, %lld useful, %lld skipped\n", obj_prop_calls_.load(),
               obj_prop_useful_.load(), obj_prop_skipped_.load());
    }
    if (impl_) {
      log_.log(1, "Implications: %lld bounds applied at %lld nodes (%lld of them closed by propagation), %lld global "
               "bounds\n", impl_applied_.load(), impl_nodes_.load(), impl_pruned_.load(), impl_global_.load());
    }
    if (ocl_calls_ > 0) {
      log_.log(2, "  objective cliques: %lld calls, %lld columns fixed, %.3fs\n", ocl_calls_, ocl_fixed_, ocl_time_);
    }
    {
      static const char* const kPhaseNames[kPhases] = {"setup", "propagation", "LP setup", "LP", "cut rounds", "after LP",
                                                       "dives", "sub-MIPs", "branching", "children", "tree", "waiting"};
      long long total = 0;
      for (int k = 0; k < kPhases; ++k) total += phase_ns_[k].load();
      if (total > 0) {
        std::string line;
        for (int k = 0; k < kPhases; ++k) {
          char buf[64];
          std::snprintf(buf, sizeof(buf), "%s %s %.1f%%", k ? "," : "", kPhaseNames[k],
                        100.0 * static_cast<double>(phase_ns_[k].load()) / static_cast<double>(total));
          line += buf;
        }
        log_.log(1, "Node time: %.2f thread-seconds:%s\n", 1e-9 * static_cast<double>(total), line.c_str());
      }
    }
    if (sb_probes_.load() > 0) {
      // MILP_SB_PAIRSTOP adds the partner probes it skipped.
      char skips[64] = "";
      if (sb_pairstop_) std::snprintf(skips, sizeof skips, ", %lld partner probes skipped", sb_pair_skips_.load());
      if (sb_stop_ > 0) {
        log_.log(1, "Strong branching: no probes beyond the budget at %lld of %lld branchings (MILP_SB_STOP=%d)\n",
                 sb_stop_nodes_.load(), sb_calls_.load(), sb_stop_);
      }
      log_.log(1, "Strong branching: %lld probes, %lld LP iterations (%.1f%% of all)%s\n", sb_probes_.load(), sb_iters_.load(),
               100.0 * static_cast<double>(sb_iters_.load()) / static_cast<double>(std::max(1LL, lp_iters_.load())), skips);
      if (sb_reuse_ != 0) {
        log_.log(1, "Strong branching reuse (MILP_SB_REUSE=%d): %lld probe pairs not made (%lld by LP points or reliable sides,"
                 " %lld by the 1e-3 rule); %lld tree probes, %lld with an LP point, %lld at the iteration limit; %lld sides"
                 " capped, %lld zero-gain observations\n",
                 sb_reuse_, sbr_skip_a_.load() + sbr_skip_b_.load(), sbr_skip_a_.load(), sbr_skip_b_.load(), sbr_probes_.load(),
                 sbr_points_.load(), sbr_limit_.load(), sbr_caps_.load(), sbr_zero_.load());
      }
      if (sb_pl_stops_.load() > 0) log_.log(1, "Strong branching: %lld early stops (probabilistic lookahead)\n", sb_pl_stops_.load());
      if (sb_aps_nodes_.load() > 0) log_.log(1, "Branching: %lld nodes scored with ancestral pseudocosts\n", sb_aps_nodes_.load());
      if (sb_flat_nodes_.load() > 0) {
        log_.log(2, "Branching: %lld of %lld nodes without pseudocost gains (conflict / inference scores)\n",
                 sb_flat_nodes_.load(), sb_calls_.load());
      }
    }
    if (tdive_calls_.load() + hsub_calls_.load() > 0) {
      // Sub-MIP iterations are not part of the search's LP iterations (shares relative to them).
      const double all = static_cast<double>(std::max(1LL, lp_iters_.load()));
      log_.log(1, "Heuristics: %lld tree dives (%lld found, %lld improved, %lld at their limit), %lld LP iterations"
               " (%.1f%%); %lld sub-MIPs (%lld improved), %lld LP iterations (%.1f%%; dives %lld with %lld incumbents,"
               " %lld pumps %lld with %lld)\n",
               tdive_calls_.load(), tdive_found_.load(), tdive_wins_.load(), tdive_limit_.load(), tdive_iters_.load(),
               100.0 * static_cast<double>(tdive_iters_.load()) / all, hsub_calls_.load(), hsub_wins_.load(),
               hsub_iters_.load(), 100.0 * static_cast<double>(hsub_iters_.load()) / all, hsub_dive_iters_.load(),
               hsub_dive_wins_.load(), hsub_fp_runs_.load(), hsub_fp_iters_.load(), hsub_fp_wins_.load());
    }
    if (lns_backoff_) {
      static const char* const kArm[kLns] = {"RINS", "mutation", "local branching", "RENS", "crossover", "proximity",
                                             "graph mutation"};
      long long skipped = 0;
      std::string line;
      for (int k = 0; k < kLns; ++k) {
        const long long n = bo_skipped_[k].load();
        if (n == 0) continue;
        skipped += n;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s%s %lld", line.empty() ? " (" : ", ", kArm[k], n);
        line += buf;
      }
      if (skipped > 0) line += ")";
      if (skipped > 0 || hsub_calls_.load() > 0) {
        log_.log(1, "Sub-MIP back-off (MILP_LNS_BACKOFF): %lld turns skipped%s\n", skipped, line.c_str());
      }
    }
    if (end_stopped_.load() > 0) {
      log_.log(2, "Tree sub-MIP calls stopped by the search's end (MILP_LNS_END_STOP): %lld, the first at %.2fs\n",
               end_stopped_.load(), end_stopped_at_);
    }
    hunt_log();
    if (zi_calls_.load() > 0) {
      log_.log(2, "  ZI rounding: %lld calls, %lld feasible points, %lld improved\n", zi_calls_.load(), zi_found_.load(),
               zi_wins_.load());
    }
    if (alns_ && hsub_calls_.load() > 0) {
      static const char* const kArm[kLns] = {"RINS", "mutation", "local branching", "RENS", "crossover", "proximity",
                                             "graph mutation"};
      log_.log(1, "ALNS sub-MIPs (calls / better point / LP iterations):");
      for (int k = 0; k < kLns; ++k) {
        if (arm_calls_[k].load() > 0) {
          log_.log(1, " %s %lld / %lld / %lld;", kArm[k], arm_calls_[k].load(), arm_found_[k].load(), arm_iters_[k].load());
        }
      }
      log_.log(1, "\n");
    }
    if (sb_fixed_.load() + sb_degen_skips_.load() > 0) {
      log_.log(2, "  strong branching: %lld domain reductions (one child cut off), %lld of %lld branchings without "
               "probes (dual degenerate LP)\n", sb_fixed_.load(), sb_degen_skips_.load(), sb_calls_.load());
      if (sb_resolves_.load() > 0)
        log_.log(2, "  strong branching: node LP solved again %lld times after fixings, %lld nodes closed by it\n",
                 sb_resolves_.load(), sb_resolve_prunes_.load());
      if (sb_prop_tightened_.load() > 0)
        log_.log(2, "  strong branching: %lld bounds from propagating the fixings\n", sb_prop_tightened_.load());
    }
    {
      // path: global fixings contradict the branching; late cutoff: LP optimal at or above the cutoff
      // (also after pool rounds); after heuristics: the incumbent improved during dives / sub-MIPs;
      // strong branching: both children of the chosen candidate infeasible or cut off.
      static const char* const kOutcomeNames[kOutcomes] = {
          "path",        "propagation", "orbitope", "LP infeasible",    "LP cutoff",       "cut round",
          "late cutoff", "integral",    "branched", "after heuristics", "strong branching"};
      std::string line;
      long long total = 0;
      for (int k = 0; k < kOutcomes; ++k) total += outcome_[k].load();
      for (int k = 0; k < kOutcomes; ++k) {
        const long long c = outcome_[k].load();
        if (c == 0) continue;
        char buf[96];
        std::snprintf(buf, sizeof(buf), " %s %lld (depth %.1f)", kOutcomeNames[k], c,
                      static_cast<double>(outcome_depth_[k].load()) / static_cast<double>(c));
        line += buf;
      }
      if (total > 0) log_.log(2, "Node outcomes:%s\n", line.c_str());
      {
        std::string h;
        for (int d = 0; d < 64; ++d) {
          if (dh_br_[d] + dh_cut_[d] == 0) continue;
          char b[48];
          std::snprintf(b, sizeof b, " %d:%lld/%lld", d, dh_br_[d].load(), dh_cut_[d].load());
          h += b;
        }
        log_.log(3, "Node outcomes by depth (branched/closed):%s\n", h.c_str());
      }
      if (mir_runs_.load() + mir_paused_.load() > 0) {
        log_.log(2, "Node c-MIR paths: %lld runs, %lld with a selected cut, %lld paused\n", mir_runs_.load(), mir_hits_.load(),
                 mir_paused_.load());
      }
      if (ncz_blocks_.load() + ncz_skipped_.load() > 0) {
        log_.log(2, "Node cut back-off: %lld blocks (%lld zero, %lld paid), %lld back-offs, %lld reset, %lld blocks skipped\n",
                 ncz_blocks_.load(), ncz_zero_.load(), ncz_paid_.load(), ncz_started_.load(), ncz_reset_.load(),
                 ncz_skipped_.load());
      }
      if (popped_n_.load() + plunged_n_.load() > 0) {
        const double k = static_cast<double>(popped_n_.load() + plunged_n_.load());
        log_.log(2, "Pool rows in node LPs: %.1f on average, %.1f nonzeros each\n", prow_sum_.load() / k,
                 prow_nnz_.load() / std::max(1.0, static_cast<double>(prow_sum_.load())));
      }
      log_.log(2, "Node LP iterations: %lld first solves (%lld of them at %lld plunge starts, %lld in plunges), %lld cut rounds\n",
               node_it_total_.load(), popped_it_.load(), popped_n_.load(), plunged_n_.load(), pool_it_total_.load());
      if (ev_lp_solves_.load() + ev_lp_skips_.load() > 0) {
        log_.log(2, "Pool evidence base LPs: %lld solves, %lld iterations (%.1f%% of the first node LP solves, largest %lld),"
                 " %.2f s; %lld stopped by the iteration limit, %lld failed, %lld refused by the budget%s\n",
                 ev_lp_solves_.load(), ev_lp_it_.load(),
                 100.0 * static_cast<double>(ev_lp_it_.load()) / std::max(1.0, static_cast<double>(node_it_total_.load())),
                 ev_lp_max_it_.load(), 1e-9 * static_cast<double>(ev_lp_ns_.load()), ev_lp_limited_.load(),
                 ev_lp_failed_.load(), ev_lp_skips_.load(), ev_strict_ ? " (strict)" : "");
      }
      if (popped_n_.load() + plunged_n_.load() > 0) {
        log_.log(2, "Node cut time: first LP solves %.2f s (%.0f rows on average), cut-round LP solves %.2f s, separation"
                 " %.2f s in %lld calls (cover %.2f, c-MIR %.2f, clique %.2f, implied bound %.2f, tableau %.2f), pool scans"
                 " %.2f s\n",
                 1e-9 * static_cast<double>(nodelp_ns_.load()),
                 static_cast<double>(lprows_sum_.load()) / static_cast<double>(popped_n_.load() + plunged_n_.load()),
                 1e-9 * static_cast<double>(cutlp_ns_.load()), 1e-9 * static_cast<double>(sep_ns_.load()),
                 sep_calls_.load(), 1e-9 * static_cast<double>(sep_k_ns_[0].load()), 1e-9 * static_cast<double>(sep_k_ns_[1].load()),
                 1e-9 * static_cast<double>(sep_k_ns_[2].load()), 1e-9 * static_cast<double>(sep_k_ns_[3].load()),
                 1e-9 * static_cast<double>(sep_k_ns_[4].load()), 1e-9 * static_cast<double>(scan_ns_.load()));
      }
      if (tmir_rounds_.load() > 0) {
        log_.log(2, "Tableau cuts: %lld separation rounds, %lld successful\n", tmir_rounds_.load(), tmir_won_.load());
      }
      if (tm_calls_.load() > 0) {  // T-0945: what the tableau calls cost (counted work)
        const double nw = static_cast<double>(std::max(1LL, tm_node_work_.load()));
        log_.log(2, "Tableau separation work: %lld calls, %.4g (%.2f%% of the tree nodes' work %.4g), %lld rows skipped\n",
                 tm_calls_.load(), static_cast<double>(tm_work_.load()),
                 100.0 * static_cast<double>(tm_work_.load()) / nw, nw, tm_dense_rows_.load());
      }
    }
    if (orb_fixed_.load() > 0 || orb_pruned_.load() > 0) {
      log_.log(1, "Orbitopes: %lld fixings, %lld nodes pruned\n", orb_fixed_.load(), orb_pruned_.load());
    }
    if (orb_dyn_) {
      log_.log(1, "Orbitopes, rows in branching order: %lld fixings, %lld nodes pruned\n", orb_lex_fixed_.load(),
               orb_lex_pruned_.load());
    }
    if (!lex_.empty()) {
      log_.log(1, "Lexicographic reduction: %lld fixings, %lld nodes pruned\n", lex_fixed_.load(), lex_pruned_.load());
    }
    if (safe_checks_.load() > 0) {
      log_.log(safe_below_.load() > 0 ? 1 : 2, "Safe dual bounds: %lld LPs checked, %lld below the LP objective, %.3f s\n",
               safe_checks_.load(), safe_below_.load(), 1e-9 * static_cast<double>(safe_ns_.load()));
    }
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    // MILP_LP_SAFE_EXACT (all LPs of the process, as the counts below).
    const long long xb = ck.exact_bounds - checks0_.exact_bounds, xr = ck.exact_rays - checks0_.exact_rays;
    if (xb > 0 || xr > 0) {
      log_.log(1, "Safe dual bounds error-free (MILP_LP_SAFE_EXACT): %lld bounds evaluated once more, %lld LPs confirmed"
               " only so (%lld closed nodes without a conflict, %lld LPs without reduced-cost fixing); %lld rays\n",
               xb, ck.exact_confirmed - checks0_.exact_confirmed, ck.exact_unlearned - checks0_.exact_unlearned,
               ck.exact_unfixed - checks0_.exact_unfixed, xr);
    }
    log_.log(2, "LP solves (all LPs of the process): %lld, %lld of them without a factorization, %lld refactorizations, %lld row"
             " additions, %lld row removals\n", ck.solves - checks0_.solves, ck.cold_solves - checks0_.cold_solves,
             ck.refactors - checks0_.refactors, ck.row_adds - checks0_.row_adds, ck.row_removes - checks0_.row_removes);
    if (DualSimplex::lu_border()) {
      log_.log(2, "LU borders (MILP_LU_BORDER): %lld rows bordered on, %lld fallbacks; %lld rows removed, %lld fallbacks;"
               " %lld refactorizations of an edited factor, %lld of them without updates\n",
               ck.border_rows - checks0_.border_rows, ck.border_fallbacks - checks0_.border_fallbacks,
               ck.reduce_rows - checks0_.reduce_rows, ck.reduce_fallbacks - checks0_.reduce_fallbacks,
               ck.edited_refactors - checks0_.edited_refactors,
               ck.edited_refactors_unupdated - checks0_.edited_refactors_unupdated);
    }
    log_.log(2, "Steepest-edge weights recomputed for all rows: %lld times, %.2f thread-seconds; given with a node's"
             " basis: %lld times\n", ck.weight_calls - checks0_.weight_calls,
             1e-9 * static_cast<double>(ck.weight_ns - checks0_.weight_ns), ck.weight_given - checks0_.weight_given);
    log_.log(2, "Steepest-edge weights of single basic logicals (added rows, pool rows at jumps): %lld solves; pool rows"
             " at jumps: %lld given with the node's basis, %lld kept from the LP before, %lld left to a solve"
             " (MILP_POOLROW_W)\n", ck.row_weight_solves - checks0_.row_weight_solves, poolw_stored_.load(),
             poolw_kept_.load(), poolw_solves_.load());
    if (ck.cutoff_bounds > checks0_.cutoff_bounds)
      log_.log(2, "LP objective cutoff (all LPs of the process%s): %lld solves stopped, %lld iterations in them; %lld"
               " Lagrangian bounds (%.3f s), %lld at or below the cutoff (%.3f s)\n",
               DualSimplex::cutoff_inc_default() ? ", every iteration" : "",
               ck.cutoff_stops - checks0_.cutoff_stops, ck.cutoff_stop_iterations - checks0_.cutoff_stop_iterations,
               ck.cutoff_bounds - checks0_.cutoff_bounds, 1e-9 * static_cast<double>(ck.cutoff_bound_ns - checks0_.cutoff_bound_ns),
               ck.cutoff_bounds_failed - checks0_.cutoff_bounds_failed,
               1e-9 * static_cast<double>(ck.cutoff_failed_ns - checks0_.cutoff_failed_ns));
    if (ck.farkas_checked > checks0_.farkas_checked) {
      const long long failed = ck.farkas_failed - checks0_.farkas_failed;
      const long long retried = ck.farkas_retried_ok - checks0_.farkas_retried_ok;
      log_.log(failed + retried > 0 ? 1 : 2,
               "Farkas proofs: %lld infeasible LPs checked, %lld failed, %lld passed after a refactorization; %.3f s"
               " verifying, %.3f s solving again\n",
               ck.farkas_checked - checks0_.farkas_checked, failed, retried,
               1e-9 * static_cast<double>(ck.farkas_ns - checks0_.farkas_ns),
               1e-9 * static_cast<double>(ck.farkas_retry_ns - checks0_.farkas_retry_ns));
    }
    if (ck.unscaled_solves > checks0_.unscaled_solves) {
      const long long its = ck.unscaled_iterations - checks0_.unscaled_iterations;
      log_.log(1, "Unscaled dual feasibility: %lld LP solves continued, %lld iterations\n",
               ck.unscaled_solves - checks0_.unscaled_solves, its);
    }
    if (ck.cleanups > checks0_.cleanups)
      log_.log(2, "Primal clean-ups: %lld, %lld pivots; a run of 20 / 50 / 200 zero steps in %lld / %lld / %lld; %lld handed over\n",
               ck.cleanups - checks0_.cleanups, ck.cleanup_iterations - checks0_.cleanup_iterations,
               ck.cleanup_run20 - checks0_.cleanup_run20, ck.cleanup_run50 - checks0_.cleanup_run50,
               ck.cleanup_run200 - checks0_.cleanup_run200, ck.cleanup_handed - checks0_.cleanup_handed);
    log_unperturb_counts("Unperturbation");
    if (lp_failed_.load() > 0 || lp_unsolved_.load() > 0) {
      // MILP_FARKAS_TOL_VERIFY_EXACT=2 (T-0575, off): the leaves given to the band LP, only with the switch.
      char band[128] = "";
      if (DualSimplex::farkas_tol_verify_exact_mode() >= 2 && DualSimplex::farkas_tol_verify_enabled()) {
        std::snprintf(band, sizeof band, "; band LPs at failed leaves %lld, %lld of them closed", band_leaves_.load(),
                      band_closed_.load());
      }
      log_.log(1,
               "Node LP failures: %lld, recovered %lld, branched without LP %lld, all-integers-fixed re-solves %lld%s\n",
               lp_failed_.load(), lp_recovered_.load(), lp_unsolved_.load(), fixed_recovered_.load(), band);
    }
    if (node_lp_cap_rel() > 0.0) {
      // Verbosity 1 when a cap stopped an LP, 2 otherwise (on by default since T-0591: a search the caps did not touch
      // is the one without them).
      const NodeLpCapCounts c = node_lp_cap_counts();
      const long long rel = c.rel - cap0_.rel, dl = c.det - cap0_.det, rq = c.requeued - cap0_.requeued;
      const long long un = c.unsolved - cap0_.unsolved, rp = c.repair - cap0_.repair;
      log_.log(rel + dl + rq + un + rp > 0 ? 1 : 2,
               "Node LP caps (MILP_NODE_LP_CAP, sub-MIPs included): capped %lld (%lld at the relative cap, %lld at the "
               "work left), requeued %lld, branched without LP %lld; repair LPs stopped at the work left %lld\n",
               rel + dl, rel, dl, rq, un, rp);
    }
    if (int_closed_.load() > 0 || int_close_below_.load() > 0) {
      log_.log(1, "Integral nodes closed on their LP below the safe bound's rounding term (MILP_INT_CLOSE): %lld, the"
               " largest shortfall %.3g; %lld not closed, their point below the LP objective\n", int_closed_.load(),
               int_close_gap_.load(), int_close_below_.load());
    }
    if (int_noise_closed_.load() > 0) {
      log_.log(1, "Integral LP points attained within the objectives' rounding (MILP_INT_CLOSE): %lld, the largest"
               " difference %.3g\n", int_noise_closed_.load(), int_noise_gap_.load());
    }
    if (impl_branches_.load() > 0) {
      log_.log(1, "Logical implications: %lld branchings\n", impl_branches_.load());
    }
    if (slack_refused_.load() > 0 || slack_branches_.load() > 0 || slack_relaxed_.load() > 0 ||
        slack_reduced_.load() > 0 || slack_resolved_.load() > 0) {
      log_.log(1,
               "Points integral only within the tolerance (MILP_INT_SLACK): %lld refused, %lld branchings, "
               "%lld repaired with the rows relaxed, %lld taken within the rows' rounding error; %lld fixed-integer "
               "LPs re-solved without the integers, %lld of them failed again\n",
               slack_refused_.load(), slack_branches_.load(), slack_relaxed_.load(), slack_resolved_.load(),
               slack_reduced_.load(), slack_reduced_failed_.load());
    }
    if (fold_ && (fold_solves_.load() > 0 || fold_refused_.load() > 0 || fold_start_dropped_ > 0)) {
      log_.log(1, "Quadratic and product rows with the integers folded in (MILP_QUAD_INT_SLACK): %lld points refused "
               "by them alone; %lld fixed-integer solves, %lld infeasible by a row of integers alone; %lld starts "
               "refused by them, not a cutoff; %lld nodes without a point not split on a factor; %lld leaves that no "
               "LP settled split on one\n",
               fold_refused_.load(), fold_solves_.load(), fold_infeasible_.load(), fold_start_dropped_,
               fold_leaves_.load(), fold_leaf_splits_.load());
    }
    if (repair_margin_diff_.load() > 0) {
      log_.log(1, "Points taken by a repair at their objective by the old margin, not by MILP_REPAIR_MARGIN's: %lld (%s)\n",
               repair_margin_diff_.load(), repair_margin_ > 0 ? "refused" : "taken");
    }
    if (obj_margin_diff_[0].load() > 0 || obj_margin_diff_[1].load() > 0 || obj_margin_diff_[2].load() > 0) {
      log_.log(1, "Objective comparisons passed by the old margin, not by MILP_OBJ_MARGIN's (%s): integral LP points "
               "attained %lld, not below the LP %lld, refused points held before presolve %lld\n",
               obj_margin_ > 0 ? "refused" : "taken", obj_margin_diff_[0].load(), obj_margin_diff_[1].load(),
               obj_margin_diff_[2].load());
    }
    if (reduced_tol_infeasible_.load() > 0 || reduced_tol_dropped_.load() > 0 || reduced_tol_widened_.load() > 0 ||
        reduced_tol_unproven_.load() > 0) {
      log_.log(1,
               "Fixed-integer LPs without the integers by the model's tolerance (MILP_REDUCED_TOL): rows of a tiny "
               "range %lld infeasible, %lld dropped, %lld widened; %lld infeasibility verdicts not proven\n",
               reduced_tol_infeasible_.load(), reduced_tol_dropped_.load(), reduced_tol_widened_.load(),
               reduced_tol_unproven_.load());
    }
    if (reduced_point_tried_.load() > 0) {
      log_.log(1,
               "Fixed-integer LPs without a verdict re-solved with their singleton rows as bounds (MILP_REDUCED_POINT): "
               "%lld, %lld points taken\n",
               reduced_point_tried_.load(), reduced_point_found_.load());
    }
    if (repair_dl_points_.load() > 0) {
      log_.log(2, "Root heuristic points re-solved by their task's deadline (MILP_ROOT_REPAIR_CAP): %lld, %lld re-solves "
               "stopped at it, %lld not started\n", repair_dl_points_.load(), repair_dl_cut_.load(), repair_dl_skipped_.load());
    }
    if (opts_.refused_check && (slack_orig_tried_.load() > 0 || slack_orig_skipped_.load() > 0)) {
      log_.log(1,
               "Points about to be refused checked before presolve (MILP_INT_SLACK_ORIG): %lld, %lld taken; %lld not "
               "checked (no better than the incumbent)\n",
               slack_orig_tried_.load(), slack_orig_taken_.load(), slack_orig_skipped_.load());
    }
    if (!p_.bilinear.empty()) {
      log_.log(1, "Products: %zu, %lld spatial branchings, %lld McCormick rows in %lld node rounds\n", p_.bilinear.size(),
               spatial_branches_.load(), spatial_rows_.load(), spatial_rounds_.load());
    }
    if (polish_tried_.load() > 0) {
      log_.log(2, "Fixed-integer re-solves of near-feasible points: %lld, %lld feasible, %lld LP iterations; %lld repeated "
               "integer assignments from the cache\n", polish_tried_.load(), polish_ok_.load(), polish_iters_.load(),
               repair_hits_.load());
    }
    if (lp_polished_.load() > 0) {
      log_.log(2, "Integral node LP points re-solved warm with the integers fixed: %lld\n", lp_polished_.load());
    }
    if (sym_branches_.load() > 0) {
      log_.log(1, "Symmetry: %lld orbital branchings fixed %lld variables, %lld stabilizers\n", sym_branches_.load(),
               sym_fixed_.load(), sym_stabs_.load());
    }
    if (orb_fix_ && !sym_.empty()) {
      log_.log(1, "Orbital fixing: %lld at the root, %lld at nodes, %lld in probes; %lld nodes pruned, %lld infeasible "
               "orbital probes branched on; %lld up-child groups, %lld empty, against stabilizer() %lld larger, %lld "
               "smaller, %lld equal; %lld of the root's closing the global bounds\n", ofix_root_.load(),
               ofix_node_.load(), ofix_probe_.load(), ofix_pruned_.load(), ofix_probe_branch_.load(),
               ofix_groups_.load(), ofix_empty_.load(), ofix_larger_.load(), ofix_smaller_.load(), ofix_equal_.load(),
               ofix_closure_.load());
    }
  }
  if (orb_fix_) {
    OrbitalFixingTotals& t = orbital_fixing_totals();
    t.root += ofix_root_.load();
    t.closure += ofix_closure_.load();
    t.node += ofix_node_.load();
    t.probe += ofix_probe_.load();
    t.pruned += ofix_pruned_.load();
  }

  if (tree_restart_.load()) {
    fill_restart(res, true);
    res.tree_restart = true;
    res.est_restart = est_restart_;
  }
  if (accept_exact_ != 0) {  // also when the root closed the gap (no tree, so not with the summary above)
    long long d[3][2];
    for (int s = 0; s < 3; ++s)
      for (int k = 0; k < 2; ++k) d[s][k] = g_accept_exact[s][k].load() - accept_exact0_[s][k];
    log_.log(1,
             "Incumbent acceptance by the rows' exact miss (MILP_ACCEPT_EXACT=%d; the searches of the process since "
             "this one started, sub-MIPs too): %lld points refused that the rounding allowance takes (x_in %lld, "
             "rounded %lld, repair LP %lld), %lld taken that it refuses; %lld nodes split on such a point within "
             "their worker's budget (MILP_ACCEPT_EXACT_SPLITS); %lld nodes given up on such a point\n",
             accept_exact_, d[0][0] + d[1][0] + d[2][0], d[0][0], d[1][0], d[2][0], d[0][1] + d[1][1] + d[2][1],
             g_accept_exact_splits.load() - accept_exact_splits0_, g_accept_exact_nodes.load() - accept_exact_nodes0_);
  }
  if (accept_exact_fixed_) {
    log_.log(1,
             "Fixed-integer LPs judged by the rows' exact miss (MILP_ACCEPT_EXACT_FIXED; the searches of the process since "
             "this one started, sub-MIPs too): %lld infeasible that the rounding allowance leaves without a verdict\n",
             g_accept_exact_verdicts.load() - accept_exact_verdicts0_);
  }
  if (slack_margin_) {  // also when the root closed the gap; at verbosity 2 when no point was judged
    const long long points = g_slack_margin_points.load() - slack_margin_points0_;
    log_.log(points > 0 ? 1 : 2,
             "Points whose rounded point holds within the rows' rounding error (MILP_INT_SLACK_MARGIN; the searches of "
             "the process since this one started, sub-MIPs too): %lld, %lld of them replaced by it, their integers' "
             "offsets having bought objective\n",
             points, g_slack_margin_rounded.load() - slack_margin_rounded0_);
  }
  if (prop_robust_enabled() && prop_robust_dd_enabled()) {  // also when the root closed the gap (the cut loop's
    // probing and implication probes recheck too), so a solve with no tree still reports its count
    const PropRobustDdStats dd = prop_robust_dd_stats();
    log_.log(1, "Robust propagation rechecks (MILP_PROP_ROBUST_DD): %lld, %lld tighter than the robust bound, %lld "
             "nonzeros read (every propagator of the process); the global propagator's: %lld, %lld tighter\n",
             dd.rechecks, dd.tighter, dd.work, gprop_ ? gprop_->dd_rechecks : 0LL, gprop_ ? gprop_->dd_tighter : 0LL);
  }
  if (prop_int_abs_enabled()) {  // also when the root closed the gap, as above
    const PropIntAbsStats ia = prop_int_abs_stats();
    log_.log(1, "Integer bounds rounded in row units (MILP_PROP_INT_ABS): %lld one step tighter than with 1e-9, %lld "
             "propagations failed only so (every propagator of the process)\n", ia.tighter, ia.failed);
  }
  {
    // Also when the root LP was unbounded (no tree, so not with the summary above).
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    if (ck.unbounded_checked > checks0_.unbounded_checked) {
      const long long failed = ck.unbounded_failed - checks0_.unbounded_failed;
      const long long held = ck.unbounded_held - checks0_.unbounded_held;
      if (held > 0) {
        log_.log(1, "Unbounded rays: %lld checked, %lld rejected (%lld by entries taken for zero that hold a row; %lld pivots on them)\n",
                 ck.unbounded_checked - checks0_.unbounded_checked, failed, held,
                 ck.unbounded_held_pivots - checks0_.unbounded_held_pivots);
      } else {
        log_.log(failed > 0 ? 1 : 2, "Unbounded rays: %lld checked, %lld rejected\n",
                 ck.unbounded_checked - checks0_.unbounded_checked, failed);
      }
    }
    if (DualSimplex::open_ray_enabled()) {  // MILP_LP_OPEN_RAY (T-0588; on since T-0599): while on, also when all are 0
      log_.log(1, "Open-column rays (MILP_LP_OPEN_RAY): %lld optimal LPs with a candidate, %lld candidates, %lld "
               "tested, %lld rays accepted (%lld after a margin), %lld refused; %lld node LPs below the root unbounded\n",
               ck.open_ray_solves - checks0_.open_ray_solves, ck.open_ray_candidates - checks0_.open_ray_candidates,
               ck.open_ray_tested - checks0_.open_ray_tested, ck.open_ray_accepted - checks0_.open_ray_accepted,
               ck.open_ray_margin - checks0_.open_ray_margin, ck.open_ray_refused - checks0_.open_ray_refused,
               ck.open_ray_nodes - checks0_.open_ray_nodes);
    }
    if (DualSimplex::farkas_tol_mode() != 0) {  // MILP_FARKAS_TOL (T-0135; 2 by default, 0: no line); run.py sums them
      // MILP_FARKAS_TOL_VERIFY (T-0554, off): the re-solves refused, only with the switch (the line is as before
      // without it).
      char refused[256] = "";
      int len = 0;
      if (DualSimplex::farkas_tol_verify_enabled()) {
        len = std::snprintf(refused, sizeof refused, ", %lld refused (the widened LP's ray does not verify)",
                            ck.farkas_tol_unverified - checks0_.farkas_tol_unverified);
        // MILP_FARKAS_TOL_VERIFY_EXACT (T-0575, off): the refused rays closed on their error-free margin, only with
        // the switch.
        if (DualSimplex::farkas_tol_verify_exact_mode() != 0 && len >= 0 && len < static_cast<int>(sizeof refused)) {
          len += std::snprintf(refused + len, sizeof refused - static_cast<size_t>(len),
                               ", %lld closed on the ray's error-free margin",
                               ck.farkas_tol_exact - checks0_.farkas_tol_exact);
        }
      }
      // MILP_FARKAS_TOL_MODEL (T-0561; on since T-0566): the re-solves widened by the model's tolerance and those
      // optimal (the LPs the switch keeps open), only with the switch on.
      if (DualSimplex::farkas_tol_model_enabled() && len >= 0 && len < static_cast<int>(sizeof refused)) {
        len += std::snprintf(refused + len, sizeof refused - static_cast<size_t>(len),
                             ", %lld widened by the model's tolerance (%lld optimal)",
                             ck.farkas_tol_model - checks0_.farkas_tol_model,
                             ck.farkas_tol_model_optimal - checks0_.farkas_tol_model_optimal);
      }
      // MILP_FARKAS_TOL_MODEL=2 (T-0564, the default since T-0566): of the LPs examined, those within the model's
      // tolerance only.
      if (DualSimplex::farkas_tol_model_mode() >= 2 && len >= 0 && len < static_cast<int>(sizeof refused)) {
        std::snprintf(refused + len, sizeof refused - static_cast<size_t>(len), ", %lld within it only",
                      ck.farkas_tol_model_within - checks0_.farkas_tol_model_within);
      }
      log_.log(1, "Farkas within tolerance: %lld infeasible LPs examined, %lld proved nothing within the primal "
               "tolerance, %lld nodes closed on them, %lld strong-branching children; %lld re-solved, %lld optimal, "
               "%lld pivots%s; %.3f s, %.3f s of it copying and restoring the solver\n",
               ck.farkas_tol_checked - checks0_.farkas_tol_checked,
               ck.farkas_tol_within - checks0_.farkas_tol_within, ck.farkas_tol_nodes - checks0_.farkas_tol_nodes,
               ck.farkas_tol_children - checks0_.farkas_tol_children,
               ck.farkas_tol_resolves - checks0_.farkas_tol_resolves,
               ck.farkas_tol_optimal - checks0_.farkas_tol_optimal,
               ck.farkas_tol_iterations - checks0_.farkas_tol_iterations, refused,
               1e-9 * static_cast<double>(ck.farkas_tol_ns - checks0_.farkas_tol_ns),
               1e-9 * static_cast<double>(ck.farkas_tol_copy_ns - checks0_.farkas_tol_copy_ns));
    }
    if (DualSimplex::farkas_free_tol_enabled()) {  // MILP_FARKAS_FREE_TOL (T-0555; on by default since T-0938)
      // at verbosity 2 where no ray was refused or put within the tolerance, as nearly always (T-0701)
      log_.log(ck.free_tol_solves > checks0_.free_tol_solves ? 1 : 2,
               "Farkas rays at free columns (MILP_FARKAS_FREE_TOL): %lld rays refused that the old rules prove, "
               "%lld within the primal tolerance that the old rules prove beyond it; in %lld LPs, %lld of them "
               "infeasible all the same\n",
               ck.free_tol_rays - checks0_.free_tol_rays, ck.free_tol_within - checks0_.free_tol_within,
               ck.free_tol_solves - checks0_.free_tol_solves, ck.free_tol_closed - checks0_.free_tol_closed);
    }
    if (ck.strict_solves > checks0_.strict_solves) {  // MILP_FARKAS_STRICT (on by default; 0: never counted)
      const long long sv = ck.strict_solves - checks0_.strict_solves, pr = ck.strict_proofs - checks0_.strict_proofs;
      const long long pt = ck.strict_points - checks0_.strict_points, un = ck.strict_unproven - checks0_.strict_unproven;
      log_.log(1, "Farkas rays without charges (MILP_FARKAS_STRICT): %lld rays refused in %lld LPs, %lld pivots on"
               " entries below the ratio test's floor; the LPs: %lld infeasible on another ray, %lld optimal or at the"
               " cutoff, %lld unproven, %lld at a limit; %lld nodes branched on without their LP (%lld roots)\n",
               ck.strict_rays - checks0_.strict_rays, sv, ck.strict_pivots - checks0_.strict_pivots, pr, pt, un,
               sv - pr - pt - un, ck.strict_nodes - checks0_.strict_nodes, ck.strict_roots - checks0_.strict_roots);
    }
    if (ck.recheck_rays > checks0_.recheck_rays) {  // MILP_FARKAS_RECHECK (on by default; 0: never counted)
      log_.log(1, "Farkas rays checked error-free (MILP_FARKAS_RECHECK): %lld refused rays, %lld proofs beyond the"
               " primal tolerance, %lld only within it; %lld not learned from\n",
               ck.recheck_rays - checks0_.recheck_rays, ck.recheck_proofs - checks0_.recheck_proofs,
               ck.recheck_within - checks0_.recheck_within, ck.recheck_unlearned - checks0_.recheck_unlearned);
    } else if (ck.recheck_unlearned > checks0_.recheck_unlearned) {  // MILP_LP_SAFE_EXACT (T-0212; off: never)
      log_.log(1, "Farkas rays that only the error-free check accepts (MILP_LP_SAFE_EXACT): %lld not learned from\n",
               ck.recheck_unlearned - checks0_.recheck_unlearned);
    }
    if (ck.ray_int_refused > checks0_.ray_int_refused) {  // MILP_RAY_INT_TOL (T-0524; off: never counted)
      log_.log(1, "Farkas rays refused for the integer columns' tolerance (MILP_RAY_INT_TOL): %lld\n",
               ck.ray_int_refused - checks0_.ray_int_refused);
    }
    if (lattice_pair_mode() > 0 && opts_.sub_mip_heuristics) {
      // MILP_LATTICE_PAIR (T-0579): the root step's calls (roots without an incumbent, in a problem with a pair), those
      // with a point, its sub-MIPs and their nodes.
      log_.log(1, "Lattice step: %d calls, %d found, %d sub-MIPs, %lld nodes (MILP_LATTICE_PAIR; %d pairs)\n",
               lattice_calls_.load(), lattice_found_.load(), lattice_tried_.load(), lattice_nodes_.load(),
               static_cast<int>(lattice_.pairs.size()));
    }
    if (gmi_reagg_mode() != 0 && opts_.sub_mip_heuristics) {
      // MILP_GMI_REAGG (T-0548): as the GMIREAGG line after ROOTSTAT, over every cut loop of the process since this
      // search started (its root's, its nodes', its sub-MIPs'). A restart's search prints its own: the lines add up.
      const SepaCounts g = gmi_reagg_process_counts();
      log_.log(1, "GMIREAGG all: mode=%d rows=%lld replaced=%lld skipped=%lld rowwork=%lld extrawork=%lld\n",
               gmi_reagg_mode(), g.gmi_rows - gmi0_.gmi_rows, g.gmi_replaced - gmi0_.gmi_replaced,
               g.gmi_skipped - gmi0_.gmi_skipped, g.gmi_row_work - gmi0_.gmi_row_work,
               g.gmi_extra_work - gmi0_.gmi_extra_work);
    }
    // Also when the search ended at the root (T-0124's cases mostly do).
    const long long fired = ck.range_fired - checks0_.range_fired, proofs = ck.proof_resolves - checks0_.proof_resolves;
    if (ck.range_checked > checks0_.range_checked || proofs > 0) {
      // MILP_REPAIR_TINY_BLOCK (T-0380, on by default since T-0381; =0: the line as before): the clean-ups' pivots
      // on an entry at or below the floor that the rule let block, the optimal repairs with one, and those of them
      // accepted.
      char tiny[160] = "";
      if (DualSimplex::repair_tiny_block_enabled())
        std::snprintf(tiny, sizeof tiny, "; %lld tiny entries blocked (MILP_REPAIR_TINY_BLOCK) in %lld repairs, %lld"
                      " of them accepted",
                      ck.tiny_blocks - checks0_.tiny_blocks, ck.tiny_repairs - checks0_.tiny_repairs,
                      ck.tiny_repaired - checks0_.tiny_repaired);
      log_.log(fired + proofs > 0 ? 1 : 2,
               "LP range repair (MILP_LP_RANGE_REPAIR): %lld optimal solves checked against their safe bound, %lld"
               " above it, %lld repaired; %lld unverified infeasibility proofs, %lld solved as optimal; %lld pivots%s\n",
               ck.range_checked - checks0_.range_checked, fired, ck.range_repaired - checks0_.range_repaired, proofs,
               ck.proof_optimal - checks0_.proof_optimal,
               ck.range_iterations - checks0_.range_iterations + ck.proof_iterations - checks0_.proof_iterations, tiny);
    }
    // The wider form's (=2, T-0142; the default since T-0177) attempts: given up before the copy, not repeated,
    // rejected after the copy.
    const long long repeats = ck.range_repeats - checks0_.range_repeats + ck.proof_repeats - checks0_.proof_repeats;
    if (DualSimplex::range_repair_mode() == 2 && (fired + proofs + repeats > 0)) {
      log_.log(1,
               "LP range repair, wider form: %lld given up (no variable to enter), %lld optimal and %lld proofs not"
               " attempted again; rejected after an attempt: %lld optimal, %lld proofs\n",
               ck.range_gaveup - checks0_.range_gaveup, ck.range_repeats - checks0_.range_repeats,
               ck.proof_repeats - checks0_.proof_repeats, ck.range_rejected - checks0_.range_rejected,
               ck.proof_rejected - checks0_.proof_rejected);
    }
    // MILP_LP_IMPLIED_RANGE (on by default; 0: never counted, no line).
    const long long ib = ck.implied_bounds - checks0_.implied_bounds, ip = ck.implied_pivots - checks0_.implied_pivots;
    if (ib > 0 || ip > 0)
      log_.log(2, "LP implied bounds (MILP_LP_IMPLIED_RANGE): %lld safe bounds and Farkas checks with %lld terms at an"
               " implied bound; %lld clean-up pivots on entries below the ratio tests' floor (columns with an implied"
               " side)\n",
               ib, ck.implied_terms - checks0_.implied_terms, ip);
    // MILP_LP_LOGICAL_RANGE (T-0357, on by default since T-0384; =0: never counted, no line).
    const long long lb = ck.logical_bounds - checks0_.logical_bounds;
    if (lb > 0)
      log_.log(2, "LP implied row sides (MILP_LP_LOGICAL_RANGE): %lld safe bounds and Farkas checks with %lld row"
               " terms at an implied side\n",
               lb, ck.logical_terms - checks0_.logical_terms);
    // MILP_LP_RATIO_RANGE (T-0435, on by default since T-0550; =0: never counted, no line). At =2 (the default since
    // T-0586) the checks, columns and repairs count the logicals too (solve()'s line of the logicals gives their share).
    const long long rr = ck.ratio_solves - checks0_.ratio_solves;
    if (rr > 0)
      log_.log(2, "LP ratio steps (MILP_LP_RATIO_RANGE): %lld checks skipped %lld columns and measured %lld, %lld at a"
               " cap; %lld range repairs fired by them, %lld of those accepted; %lld clean-up rounds after a re-measure\n",
               rr, ck.ratio_skipped - checks0_.ratio_skipped, ck.ratio_cols - checks0_.ratio_cols,
               ck.ratio_capped - checks0_.ratio_capped, ck.ratio_fired - checks0_.ratio_fired,
               ck.ratio_repaired - checks0_.ratio_repaired, ck.ratio_rounds - checks0_.ratio_rounds);
    // MILP_LP_DUAL_FLOOR_REL (T-0697, on by default since T-0723; off: never counted, no line). Without the line the
    // search is the one without the switch: no column let in, charged or priced, and no repair or round started by it.
    const long long fc = ck.floor_cols - checks0_.floor_cols, fs = ck.floor_steps - checks0_.floor_steps;
    const long long fh = ck.floor_charges - checks0_.floor_charges, fr = ck.floor_repairs - checks0_.floor_repairs;
    if (fc > 0 || fs > 0 || fh > 0 || fr > 0)
      log_.log(1, "LP noise floor of the reduced costs (MILP_LP_DUAL_FLOOR_REL): only under it %lld columns entered in a"
               " range repair, %lld let into the ratio steps, %lld charged in a safe bound; %lld range repairs or rounds"
               " started by it, %lld repairs accepted, %lld not tried again with it (the same excess was rejected); noise"
               " measured %lld times\n",
               fc, fs, fh, fr, ck.floor_repaired - checks0_.floor_repaired,
               ck.floor_skipped - checks0_.floor_skipped, ck.floor_measures - checks0_.floor_measures);
    // MILP_LP_IMPLIED_PROP (off by default; off: never counted, no line).
    const long long pb = ck.prop_builds - checks0_.prop_builds;
    if (pb > 0)
      log_.log(2, "LP implied bounds through several rows (MILP_LP_IMPLIED_PROP): %lld propagations, %lld rounds; %lld"
               " uses of a finite bound where no single row bounds the column\n",
               pb, ck.prop_rounds - checks0_.prop_rounds, ck.prop_bounds - checks0_.prop_bounds);
    // MILP_SAFE_HIDDEN (T-0367, on by default since T-0381; =0: never counted, no line).
    const long long hf = ck.hidden_fired - checks0_.hidden_fired, hb = ck.hidden_below - checks0_.hidden_below;
    if (hf > 0 || hb > 0)
      log_.log(2, "LP safe bound, hidden charges (MILP_SAFE_HIDDEN): %lld range repairs fired by them; %lld safe"
               " bounds below their objective for them\n", hf, hb);
    // MILP_SAFE_OBJINT (T-0458, on by default since T-0490; =0: never counted, no line).
    const long long of = ck.objint_fired - checks0_.objint_fired, ob = ck.objint_below - checks0_.objint_below;
    if (of > 0 || ob > 0)
      log_.log(2, "LP safe bound, integral objective (MILP_SAFE_OBJINT): %lld range repairs fired by the closing"
               " margin; %lld safe bounds below their objective by it (%lld within the rounding)\n",
               of, ob, ck.objint_round - checks0_.objint_round);
    // MILP_SAFE_OFFSET_TOL (T-0145, off by default: never counted, no line).
    const long long ot = ck.offset_tests - checks0_.offset_tests;
    if (ot > 0)
      log_.log(2, "LP safe bound, cancelling constant (MILP_SAFE_OFFSET_TOL): %lld LP objectives tested, %lld of them"
               " error-free; below by it %lld\n",
               ot, ck.offset_exact - checks0_.offset_exact, ck.offset_below - checks0_.offset_below);
    // MILP_LP_LAGR_RANGE (on by default since T-0180; =0: never counted, no line).
    const long long lt = ck.lagr_terms - checks0_.lagr_terms, ln = ck.lagr_none - checks0_.lagr_none;
    if (lt > 0 || ln > 0)
      log_.log(2, "LP cutoff Lagrangians (MILP_LP_LAGR_RANGE): %lld terms at an implied bound; %lld bounds -inf"
               " (a column with no implied bound on the side its reduced cost needs)\n", lt, ln);
    // MILP_LP_LAGR_RANGE=2 (T-0186, off by default: never counted, no line).
    const long long cb = ck.lagr_cut_builds - checks0_.lagr_cut_builds;
    if (cb > 0)
      log_.log(2, "LP cutoff Lagrangians (MILP_LP_LAGR_RANGE=2): %lld of those terms at a bound propagated with the"
               " objective row; %lld propagations, %lld rounds\n",
               ck.lagr_cut_terms - checks0_.lagr_cut_terms, cb, ck.lagr_cut_rounds - checks0_.lagr_cut_rounds);
    // MILP_LP_CYCLE_EXIT (on by default since T-0191; =0: never counted, no line).
    const long long ce = ck.cycle_exits - checks0_.cycle_exits;
    if (ce > 0) log_.log(2, "LP cycles stopped (MILP_LP_CYCLE_EXIT): %lld dual loops back at a state 100 times\n", ce);
    // MILP_LP_REFINE (T-0206, on by default since T-0214; =0: never counted, no line).
    const long long rc = ck.refine_checked - checks0_.refine_checked;
    if (rc > 0)
      log_.log(2, "LP values refined (MILP_LP_REFINE): %lld of %lld optimal verdicts, %lld of them then infeasible\n",
               ck.refine_applied - checks0_.refine_applied, rc, ck.refine_infeasible - checks0_.refine_infeasible);
    // MILP_CUT_ROWTOL=64 (T-0258, counting only; off: never counted, no line). Per kind: decisions / with a carried
    // cut row in the LP / with D >= margin.
    if (carry_on_) {
      long long dec = 0, with = 0, need = 0;
      std::string kinds;
      static const char* const kKey[kCarryKinds] = {"node_bound", "node_stop", "node_proof", "sb_bound",
                                                    "sb_stop",    "sb_proof",  "integral"};
      for (int k = 0; k < kCarryKinds; ++k) {
        dec += carry_dec_[k].load(), with += carry_with_[k].load(), need += carry_need_[k].load();
        char b[96];
        std::snprintf(b, sizeof(b), " %s=%lld/%lld/%lld", kKey[k], carry_dec_[k].load(), carry_with_[k].load(),
                      carry_need_[k].load());
        kinds += b;
      }
      double max_d, max_margin, max_tol;
      {
        std::lock_guard<std::mutex> lk(carry_mu_);
        max_d = carry_max_d_, max_margin = carry_max_margin_, max_tol = carry_max_tol_;
      }
      log_.log(1, "Cut row tolerance carried (MILP_CUT_ROWTOL=64): decisions=%lld with_tol=%lld need_relaxed=%lld"
               " unknown=%lld;%s; max_D=%.3g (margin %.3g); cuts=%lld cuts_tol=%lld max_tol=%.3g; restart_rows=%lld;"
               " debug_sol closures=%lld with_tol=%lld need_relaxed=%lld wrong=%lld wrong_need=%lld\n",
               dec, with, need, carry_unknown_.load(), kinds.c_str(), max_d, max_margin, carry_cuts_.load(),
               carry_cuts_tol_.load(), max_tol, carry_restart_rows_.load(), carry_opt_.load(), carry_opt_with_.load(),
               carry_opt_need_.load(), carry_bad_.load(), carry_bad_need_.load());
    }
    // MILP_CUT_ROWTOL=128 (T-0262, the default; =0: no line). The node re-solves are this search's; the LP widenings
    // count every LP of the process since this search started (sub-MIPs' too).
    if (carry_lazy_ && opts_.sub_mip_heuristics) {
      log_.log(1, "Cut row tolerance carried, lazy (MILP_CUT_ROWTOL=128): node re-solves=%lld closed=%lld"
               " iterations=%lld; LP widenings at cutoff stops=%lld rays=%lld, rows widened=%lld, iterations after"
               " them=%lld\n",
               carry_resolves_.load(), carry_resolve_closed_.load(), carry_resolve_its_.load(),
               ck.carry_stops - checks0_.carry_stops, ck.carry_rays - checks0_.carry_rays,
               ck.carry_rows - checks0_.carry_rows, ck.carry_iterations - checks0_.carry_iterations);
      // Every LP of the process since this search started, as above; the largest D since the process started.
      if (knob("MILP_CARRY_WAIVE", 0) > 0)
        log_.log(1, "Cut row tolerance waived (MILP_CARRY_WAIVE): on=%d safe bounds=%lld cutoff bounds=%lld charged=%lld"
                 " max_D=%.3g\n", obj_integral_ ? 0 : 1, ck.waive_bounds - checks0_.waive_bounds,
                 ck.waive_lagr - checks0_.waive_lagr, ck.waive_charged - checks0_.waive_charged, ck.waive_max);
    }
  }
  fj_finish();
  report_progress();
  res.nodes = nodes_.load();
  res.lp_iterations = lp_iters_.load();
  res.lp_work = root_units_ + lp_units_.load();
  res.dive_iterations = dive_iters_.load();
  res.fp_iterations = fp_iters_.load();
  res.dive_wins = dive_wins_.load();
  res.fp_runs = fp_runs_.load();
  res.fp_wins = fp_wins_.load();
  res.mem_drains = mem_drains_.load();
  res.mem_resident_stop = mem_net_;
  res.mem_drain_exits = mem_drain_exits_;
  res.mem_drain_rise = drain_rise_;
  res.mem_purged = mem_purged_;
  res.pool_reheld = ncp_reheld_.load();
  res.pool_held_misses = ncp_held_miss_.load();
  res.tmir_calls = tm_calls_.load(), res.tmir_work = tm_work_.load(), res.tmir_node_work = tm_node_work_.load();
  res.tmir_dense_rows = tm_dense_rows_.load();
  const double inc = incumbent_.load();
  res.has_solution = is_finite(inc);
  // MILP_RESTART_IMPROVED_GAP (default 1; 0: beyond 1e-9 relative): an improvement counts only beyond the
  // gap tolerance (h80x6320d, deterministic: copies of the optimum 9e-6 apart counted, so a third restarted
  // root ran RENS for 11 s with the optimum as its cutoff).
  static const bool improved_gap = knob("MILP_RESTART_IMPROVED_GAP", 1) > 0;
  const double start_mag = std::max(1.0, std::abs(inc_start_ + p_.offset));
  const double improved_tol = improved_gap ? std::max(std::max(1e-9, params_.mip_rel_gap) * start_mag, params_.mip_abs_gap)
                                           : 1e-9 * start_mag;
  res.improved = is_finite(inc) && (!is_finite(inc_start_) || inc < inc_start_ - improved_tol);
  if (res.has_solution) {
    res.x = inc_x_;
    res.objective = inc + p_.offset;
  }
  if (!refused_x_.empty()) res.refused_x = refused_x_, res.refused_objective = refused_obj_;
  // The root LP bound holds for the whole problem, also when the search stopped before the root node's
  // children reached the pool (cut loop, root node LP or heuristics at the time limit: the trivial bound was
  // reported then, triptim1 -2.039 instead of 22.8681). Above the incumbent only through reductions against it:
  // capped by the incumbent below.
  static const bool root_floor = knob("MILP_ROOT_BOUND_FLOOR", 1) > 0;  // 0: the trivial bound only (as before)
  const double floor_lb = root_floor ? std::max({trivial_lb_, root_lp_lb_, root_bound_.load()}) : trivial_lb_;
  double lb = std::max(std::min(pool_->lower_bound(), inc), floor_lb);
  // An incumbent that met the root LP (or trivial) bound within the gap tolerances ended the search: the nodes it
  // closed never reached the pool, so the bound is the root's, not the incumbent (QCQP fuzz case: -19.17998 reported
  // as its own bound, the optimum -19.18046 lay within the 1e-4 gap below it).
  // Where the incumbent meets the trivial bound, that is the bound: the root LP, if it ended at all, has a bound that
  // rests on its tolerances (T-0775, adversary ratio 1 #12196 without presolve: -8.5 reported, the optimum and the
  // trivial bound -8.500045776; in default mode only in the runs where the stop did not reach the root LP first).
  // Asked here, not noted at the stop: the root LP's thread can see the incumbent, and stop at its own bound, before
  // accept_incumbent has compared it with the trivial one.
  if (solved_.load()) lb = std::min(lb, gap_closed_at(trivial_lb_, inc) ? trivial_lb_ : floor_lb);
  // Here, not with the tree's statistics: a search that ends at the root refuses points too.
  if (inc_refused_.load() > 0) {
    log_.log(1, "Incumbents refused beyond %.0e or not finite (MILP_INC_FINITE): %lld, %lld of them node LP points\n",
             kIncumbentLimit, inc_refused_.load(), inc_refused_lp_.load());
    if (inc_refused_lp_.load() > 0) {
      log_.log(1, "  their nodes closed: the bound goes no further than %.10g (no OPTIMAL short of it, no INFEASIBLE)\n",
               p_.display_sense * (refused_lp_bound_.load() + p_.offset));
    }
  }
  if (below_polished_.load() > 0 || below_same_.load() > 0 || below_capped_.load() > 0) {
    log_.log(1, "Incumbents below the proven bound (MILP_INC_BELOW_BOUND): %lld re-solved and taken, %lld with the bound "
             "or the re-solve in doubt, %lld taken as they were; %lld re-solves, %lld points with the integers of an "
             "earlier one; %lld incumbents dropped when a bound came%s\n", below_taken_.load(), below_doubt_.load(),
             below_kept_.load(), below_polished_.load(), below_same_.load(), below_demoted_.load(),
             below_capped_.load() > 0
                 ? ("; " + std::to_string(below_capped_.load()) +
                    " refused, the re-solve stopped at the work left (MILP_NODE_LP_CAP)").c_str()
                 : "");
  }
  if (ray_tests_ > 0) {
    log_.log(2, "Improving rays tested (MILP_SPATIAL_RAY): %lld incumbents, %lld directions\n", ray_tests_, ray_dirs_);
  }
  if (objint_thr_.load() > 0) {
    log_.log(2,
             "Integral objective: MILP_OBJINT_MARGIN=%d would move %lld of %lld pruning thresholds (|c^T x| up to %.3g)\n",
             objint_margin_ ? 0 : 1, objint_diff_.load(), objint_thr_.load(), objint_diff_mag_.load());
  }
  res.refused_root_ray = refused_root_ray_;
  if (root_unbounded_) {
    res.band_ray = band_claim_;
    res.status = res.has_solution ? Status::Unbounded : Status::InfeasibleOrUnbounded;
    if (res.has_solution) final_polish(res, inc, -kInf);
    res.bound = -kInf;
    count_contradictions(res, inc);
    return res;
  }
  if (sol_limit_hit_.load() && stop_reason_ == Status::Unknown) stop_reason_ = Status::Interrupted;
  double lost_bound = lost_bound_;
  bool gdead_final = false;
  if (gdead_.load()) {
    std::lock_guard<std::mutex> lk(stop_mu_);
    gdead_final = gdead_final_;
    if (gdead_final) lost_bound = gdead_lost_;  // what subtrees dropped before the event limit
  }
  if (solved_.load()) {
    // An incumbent met the trivial bound: optimal, whatever stopped the search meanwhile (the root LP
    // interrupted by solved_stop_ reports a time limit), and no restart.
    res.status = Status::Optimal;
    res.restart = false;
  } else if (gdead_final) {
    // MILP_CONF_GLOBAL_EMPTY: no point better than the cutoff is left (global_empty), whatever stopped the search
    // after the event (a limit while the open nodes closed), and no restart: the incumbent is optimal, the bound
    // closed at it; without one the model is infeasible.
    res.status = res.has_solution ? Status::Optimal : Status::Infeasible;
    res.restart = false;
    lb = res.has_solution ? inc : kInf;
  } else if (band_stop_.load()) {
    // MILP_NODE_BAND_RAY: ended by its own rule with nodes open, whatever limit came at the same moment; the bound is
    // the tree's.
    res.status = Status::NumericalError;
    res.restart = false;
  } else if (stop_reason_ == Status::TimeLimit || stop_reason_ == Status::NodeLimit || stop_reason_ == Status::MemoryLimit ||
             stop_reason_ == Status::Interrupted || stop_reason_ == Status::IterationLimit) {
    res.status = stop_reason_;
  } else {
    res.status = res.has_solution ? Status::Optimal : Status::Infeasible;
    if (!res.has_solution) lb = kInf;
  }
  // The trivial bound and the root LP bound hold in dropped subtrees too. Nodes closed by a refused point
  // (MILP_INC_FINITE) count as dropped: no OPTIMAL above the point, no INFEASIBLE (NUMERIC). So do nodes closed on a
  // point below the proven bound that was replaced (MILP_INC_BELOW_BOUND; kInf with the switch off).
  const double lost = std::max(std::min({lost_bound, refused_lp_bound_.load(), below_lp_lost(inc)}), floor_lb);
  // MILP_SOFT_GRID=2 (T-0734): a search that soft_grid_closes ended, its bound taken again now that every worker has
  // returned. Where it no longer closes the gap (a subtree lost, an incumbent dropped meanwhile), the rules below judge
  // the bound without it.
  SoftGridBound grid;
  if (soft_grid_stop_.load() && res.status == Status::Optimal && !res.restart && !solved_.load() && !gdead_final &&
      !numerical_.load() && below_demoted_.load() == 0) {
    grid = soft_grid_raise(std::min({lb, lost, below_lp_bound_.load(), cutoff_.load(), external_cutoff_}));
    if (!soft_grid_gap_closed(res.objective, grid.value, params_.mip_abs_gap, params_.mip_rel_gap) ||
        !gap_closed_at(std::nextafter(grid.value - p_.offset, -kInf), inc)) {
      grid = {};
    }
  }
  if (grid.value > -kInf) {
    lb = std::nextafter(grid.value - p_.offset, -kInf);
  } else if (lost < lb) {
    lb = lost;
    if (res.status == Status::Optimal && !gap_closed(lb)) res.status = Status::NumericalError;
    if (res.status == Status::Infeasible) res.status = Status::NumericalError;
  }
  // MILP_ROOT_CONTRADICT (T-0589, on since T-0659): an OPTIMAL that contradicts a verdict of the search (contra_decide) becomes
  // UNBOUNDED on a proven ray (as an unbounded root LP: the incumbent, no bound), else NUMERIC with no bound.
  if (contra_fix_ && contra_on() && res.status == Status::Optimal && !res.restart && res.has_solution) {
    const int c = contra_decide(inc);
    if (c == 1) {
      ++g_contra_unbounded;
      res.status = Status::Unbounded;
      final_polish(res, inc, -kInf);
      res.bound = -kInf;
      count_contradictions(res, inc);
      return res;
    }
    if (c >= 2) {
      ++(c == 3 ? g_contra_numeric_opt : g_contra_numeric);
      res.status = Status::NumericalError;
      lb = -kInf;
    }
  }
  lb = objint_ceil(lb, inc);  // inc: the scale gap_closed_at used
  if (res.has_solution) lb = std::min(lb, inc);
  res.bound = lb + p_.offset;
  if (grid.value > -kInf && res.status == Status::Optimal) {
    res.bound = std::min(res.bound, grid.value);
    res.soft_grid = true;
    res.soft_grid_value = grid.value;
    res.soft_grid_lower = grid.lower;
  }
  if (numerical_) log_.log(1, "Warning: some node LPs failed numerically; result may be inexact\n");
  if (res.restart) {
    // Not the answer (the status is not final: the caller restarts from res.x), polished as before.
    if (res.has_solution) final_polish(res, inc, lb);
  } else if (res.has_solution) {
    double taken = 0.0;
    const double obj = final_polish(res, inc, lb, &taken);
    res.claimed = claimed_tol(obj);  // read by postsolve with MILP_OBJ_MARGIN only
    // OPTIMAL only within its claim: the answer's objective within claimed_tol of the final bound, beyond it only by
    // a polish loss the incumbent's violations were worth (taken). A last check of everything above, without a switch
    // (T-0122: the final polish returned OPTIMAL with a gap of 6%).
    if (res.status == Status::Optimal && !(obj - lb <= claimed_tol(obj) + taken)) {
      log_.log(1, "Warning: objective %.12g and bound %.12g are farther apart than the gap tolerance; status NUMERIC,"
               " not OPTIMAL\n", p_.display_sense * res.objective, p_.display_sense * res.bound);
      res.status = Status::NumericalError;
    }
    // A polish that lowered the objective below the bound (the incumbent's objective profited from its violations:
    // the tree closed at it, lb = inc above) leaves a bound above the answer: the answer's objective is the bound
    // then (T-0169: timewindow3330 without presolve, gap 0, OPTIMAL 545.7415168 with the bound 545.7446753, the
    // tree closed at the incumbent 545.74467534). Output only: status, objective and the search are as before.
    // MILP_POLISH_BOUND=0: the stale bound (as before).
    static const bool polish_bound = knob("MILP_POLISH_BOUND", 1) > 0;
    if (polish_bound && obj < lb) {
      log_.log(2, "  final polish: the bound %.12g lowered to the polished objective %.12g\n",
               p_.display_sense * res.bound, p_.display_sense * res.objective);
      res.bound = res.objective;
    }
    if (res.soft_grid && res.status != Status::Optimal) {  // the answer is not the certificate's: nor is its bound
      res.soft_grid = false;
      res.bound = std::min(res.bound, res.soft_grid_lower);
    }
  }
  count_contradictions(res, inc);
  return res;
}

}  // namespace

long long pool_evidence_limit(long long base_iters, long long node_iters, bool strict) {
  const double budget = 0.05 * static_cast<double>(node_iters) + (strict ? 200.0 : 5000.0);
  if (static_cast<double>(base_iters) > budget) return -2;
  if (!strict) return -1;
  return std::max(100LL, static_cast<long long>(budget - static_cast<double>(base_iters)));
}

int pool_evidence_outcome(LpStatus st, double objective, double cutoff) {
  if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) return 0;
  if (st != LpStatus::Optimal) return -1;
  return objective < cutoff ? 1 : 0;
}

bool incumbent_finite_check() { return knob("MILP_INC_FINITE", 1) > 0; }

bool beyond_incumbent_limits(const std::vector<double>& x, double obj, bool open_objective) {
  if (!std::isfinite(obj)) return true;  // NaN and +-inf
  if (open_objective && obj < -kIncumbentLimit) return true;
  for (const double v : x) {
    if (!(std::abs(v) < kIncumbentLimit)) return true;
  }
  return false;
}

bool spatial_ray_check() { return knob("MILP_SPATIAL_RAY", 0) > 0; }

bool int_row_side() { return knob("MILP_INT_ROW_SIDE", 0) > 0; }

Index round_integral_row_sides(const MipProblem& p, double tol, MipProblem* out) {
  const Index m = p.num_rows();
  std::vector<char> integral(static_cast<size_t>(m), 1), filled(static_cast<size_t>(m), 0);
  for (Index j = 0; j < p.num_cols(); ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const double a = p.A.value[k];
      if (a == 0.0) continue;
      const Index i = p.A.index[k];
      filled[i] = 1;
      if (!p.is_int[j] || a != std::round(a)) integral[i] = 0;
    }
  }
  for (const MipProblem::LiftedRow& lr : p.lifted_rows) {
    if (lr.row >= 0 && lr.row < m) integral[lr.row] = 0;
  }
  // (row, 0: lower side / 1: upper side) of each side that moves.
  std::vector<std::pair<Index, int>> moves;
  auto near = [tol](double b) {
    const double k = std::round(b);
    return std::isfinite(b) && k != b && std::abs(b - k) <= tol;
  };
  for (Index i = 0; i < m; ++i) {
    if (!integral[i] || !filled[i]) continue;
    if (near(p.row_lb[i])) moves.emplace_back(i, 0);
    if (near(p.row_ub[i])) moves.emplace_back(i, 1);
  }
  if (out && !moves.empty()) {
    *out = p;
    for (const auto& [i, s] : moves) {
      double& b = s ? out->row_ub[i] : out->row_lb[i];
      b = std::round(b);
    }
  }
  return static_cast<Index>(moves.size());
}

OrbitalFixingCounts orbital_fixing_counts() {
  const OrbitalFixingTotals& t = orbital_fixing_totals();
  OrbitalFixingCounts c;
  c.root = t.root.load();
  c.closure = t.closure.load();
  c.node = t.node.load();
  c.probe = t.probe.load();
  c.pruned = t.pruned.load();
  return c;
}

AcceptExactCounts accept_exact_counts() {
  AcceptExactCounts c;
  for (int s = 0; s < 3; ++s) c.refused[s] = g_accept_exact[s][0].load(), c.taken[s] = g_accept_exact[s][1].load();
  c.nodes = g_accept_exact_nodes.load();
  c.splits = g_accept_exact_splits.load();
  c.verdicts = g_accept_exact_verdicts.load();
  return c;
}

int fixed_lp_safe_level() { return static_cast<int>(knob("MILP_FIXED_LP_SAFE", 2)); }
bool fixed_lp_safe_enabled() { return fixed_lp_safe_level() > 0; }

bool fixed_lp_point_enabled() { return knob("MILP_FIXED_LP_POINT", 1) > 0; }

bool node_band_ray_enabled() { return knob("MILP_NODE_BAND_RAY", 1) > 0; }

NodeBandRayCounts node_band_ray_counts() {
  return {g_node_band_nodes.load(), g_node_band_failed.load(), g_node_band_sub.load(), g_node_band_asked.load(),
          g_node_band_rays.load(),  g_node_band_stops.load(),  g_node_band_work.load()};
}

bool round_miss_enabled() { return knob("MILP_ROUND_MISS", 0) > 0; }

RoundMissCounts round_miss_counts() {
  RoundMissCounts c;
  c.branches = g_round_miss_branches.load();
  c.resolves = g_round_miss_resolves.load();
  return c;
}

FixedLpSafeCounts fixed_lp_safe_counts() {
  FixedLpSafeCounts c;
  c.leaves = g_fixed_safe_leaves.load();
  c.second = g_fixed_safe_second.load();
  c.refused = g_fixed_safe_refused.load();
  c.repaired = g_fixed_safe_repaired.load();
  c.repaired_open = g_fixed_safe_repaired_open.load();
  c.point = g_fixed_safe_point.load();
  c.refined = g_fixed_safe_refined.load();
  return c;
}

ContObjCounts contobj_counts() {
  ContObjCounts c;
  c.points = g_contobj_points.load();
  c.splits = g_contobj_splits.load();
  c.leaves = g_contobj_leaves.load();
  return c;
}

NodeLpCapCounts node_lp_cap_counts() {
  NodeLpCapCounts c;
  c.rel = g_cap_rel.load();
  c.det = g_cap_det.load();
  c.requeued = g_cap_requeued.load();
  c.unsolved = g_cap_unsolved.load();
  c.repair = g_cap_repair.load();
  c.below = g_cap_below.load();
  c.polish = g_cap_polish.load();
  return c;
}

ContradictCounts contradict_counts() {
  ContradictCounts c;
  c.searches = g_contra_searches.load();
  c.root = g_contra_root.load();
  c.tree = g_contra_tree.load();
  c.infeasible = g_contra_infeasible.load();
  c.within = g_contra_within.load();
  c.optimal = g_contra_optimal.load();
  c.unbounded = g_contra_unbounded.load();
  c.unbounded_inc = g_contra_unb_inc.load();
  c.numeric = g_contra_numeric.load();
  c.numeric_lp_optimal = g_contra_numeric_opt.load();
  return c;
}

bool root_contradict_enabled() {
  static const bool on = knob("MILP_ROOT_CONTRADICT", 1) > 0;
  return on;
}

bool polish_pool_enabled() { return knob("MILP_POLISH_POOL", 1) > 0; }

PolishPoolCounts polish_pool_counts() {
  PolishPoolCounts c;
  c.answers = g_polish_pool_answers.load();
  c.restarts = g_polish_pool_restarts.load();
  c.kept = g_polish_pool_kept.load();
  return c;
}

bool sb_abs_bound_enabled() { return knob("MILP_SB_ABS_BOUND", 1) > 0; }

SbAbsCounts sb_abs_counts() {
  SbAbsCounts c;
  c.children = g_sb_abs_children.load();
  c.moved = g_sb_abs_moved.load();
  c.differ = g_sb_abs_differ.load();
  c.above = g_sb_abs_above.load();
  c.root = g_sb_abs_root.load();
  return c;
}

double root_lns_skip_gap() {
  static const double g = knob("MILP_ROOT_LNS_SKIP_GAP", kRootSkipGap);
  return g;
}

double root_rens_skip_gap() {
  static const double g = knob("MILP_ROOT_RENS_SKIP_GAP", kRootSkipGap);
  return g;
}

int root_lns_first_mode() {
  // Any other positive value is 1, as before T-0950 (any value > 0 was on).
  static const double v = knob("MILP_ROOT_LNS_FIRST", 0);
  static const int m = v == 2 ? 2 : v > 0 ? 1 : 0;
  return m;
}

bool root_lns_enabled() {
  return root_lns_skip_gap() != kRootSkipGap || root_rens_skip_gap() != kRootSkipGap || root_lns_first_mode() >= 2;
}

RootLnsCounts root_lns_counts() {
  RootLnsCounts c;
  c.lns_inside = g_rlns_inside.load();
  c.lns_inside_won = g_rlns_inside_won.load();
  c.lns_outside = g_rlns_outside.load();
  c.rens_inside = g_rrens_inside.load();
  c.rens_inside_found = g_rrens_inside_found.load();
  c.rens_outside = g_rrens_outside.load();
  c.first_rounds = g_rlns_first.load();
  c.first_won = g_rlns_first_won.load();
  c.first_closed = g_rlns_first_closed.load();
  return c;
}

void set_node_lp_cap(double rel, double min) {
  g_cap_rel_override.store(rel, std::memory_order_relaxed);
  g_cap_min_override.store(min, std::memory_order_relaxed);
}

namespace {

constexpr double kRayTol = 1e-6;  // Search::kFeasTol

// a + b t + c t^2, with the sums of the magnitudes of the terms that gave each coefficient (the scale of its
// rounding error) and their number.
struct RayPoly {
  double a = 0.0, b = 0.0, c = 0.0, sa = 0.0, sb = 0.0, sc = 0.0;
  double terms = 0.0;
  void add(double k, const RayPoly& q) {
    a += k * q.a, b += k * q.b, c += k * q.c;
    const double m = std::abs(k);
    sa += m * q.sa, sb += m * q.sb, sc += m * q.sc;
    terms += std::max(1.0, q.terms);
  }
  // The rounding band of a coefficient of scale s.
  double band(double s) const { return std::max(1e-12, 4.0 * (terms + 1.0) * std::numeric_limits<double>::epsilon()) * s; }
  bool finite() const { return std::isfinite(a) && std::isfinite(b) && std::isfinite(c) && std::isfinite(sa + sb + sc); }
  // sign * P(t) <= sign * side for all t beyond some T: by the leading coefficient that is beyond its rounding band
  // (one within it counts as 0); with none, the constant within the feasibility tolerance.
  bool eventually_within(double sign, double side) const {
    if (std::abs(c) > band(sc)) return sign * c < 0.0;
    if (std::abs(b) > band(sb)) return sign * b < 0.0;
    return sign * (a - side) <= kRayTol * std::max(1.0, sa);
  }
  bool eventually_between(double lo, double hi) const {
    return finite() && (!(hi < kInf) || eventually_within(1.0, hi)) && (!(lo > -kInf) || eventually_within(-1.0, lo));
  }
};

// The product of two polynomials of degree 1 at most (false for a higher degree).
bool ray_product(const RayPoly& x, const RayPoly& y, RayPoly& out) {
  if (x.c != 0.0 || y.c != 0.0) return false;
  out.a = x.a * y.a, out.b = x.a * y.b + x.b * y.a, out.c = x.b * y.b;
  out.sa = x.sa * y.sa, out.sb = x.sa * y.sb + x.sb * y.sa, out.sc = x.sb * y.sb;
  out.terms = std::max(1.0, x.terms) + std::max(1.0, y.terms);
  return true;
}

// The epigraph row q's column eta at the other columns' values y (eta itself ignored): the row's finite side.
double epigraph_value(const QuadRow& q, std::vector<double>& y) {
  const Index eta = q.epigraph;
  double coef = 0.0;
  for (size_t k = 0; k < q.idx.size(); ++k) coef += q.idx[k] == eta ? q.val[k] : 0.0;
  y[eta] = 0.0;
  const double side = q.hi < kInf ? q.hi : q.lo;
  return (side - q.activity(y.data())) / coef;
}

}  // namespace

bool improving_ray(const MipProblem& p, const std::vector<double>& x0, const std::vector<double>& d) {
  const Index n = p.num_cols();
  if (static_cast<Index>(x0.size()) != n || static_cast<Index>(d.size()) != n || !p.implications.empty() ||
      p.quadratic()) {
    return false;
  }
  // 0: a column of the ray, 1: a product, 2: an epigraph column.
  std::vector<char> kind(static_cast<size_t>(n), 0);
  for (const Bilinear& b : p.bilinear) {
    if (b.w < 0 || b.w >= n || kind[b.w] != 0) return false;
    kind[b.w] = 1;
  }
  for (const QuadRow& q : p.quad_rows) {
    if (q.epigraph < 0) continue;
    if (q.epigraph >= n || kind[q.epigraph] != 0) return false;
    kind[q.epigraph] = 2;
  }
  std::vector<RayPoly> v(static_cast<size_t>(n));
  double dmax = 0.0;
  for (Index j = 0; j < n; ++j) {
    if (kind[j] != 0) continue;
    double a = x0[j];
    const double b = d[j];
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    if (p.is_int[j]) {
      // Integral at integral t.
      if (b != std::round(b) || !(std::abs(a - std::round(a)) <= 1e-6)) return false;
      a = std::round(a);
    }
    v[j] = {a, b, 0.0, std::abs(a), std::abs(b), 0.0, 1.0};
    dmax = std::max(dmax, std::abs(b));
  }
  if (!(dmax > 0.0)) return false;
  for (const Bilinear& b : p.bilinear) {
    if (kind[b.x] != 0 || kind[b.y] != 0 || !ray_product(v[b.x], v[b.y], v[b.w])) return false;
  }
  for (const QuadRow& q : p.quad_rows) {
    if (q.epigraph < 0) continue;
    double coef = 0.0;
    RayPoly r;
    for (size_t k = 0; k < q.idx.size(); ++k) {
      if (q.idx[k] == q.epigraph) coef += q.val[k];
      else if (kind[q.idx[k]] == 2) return false;
      else r.add(q.val[k], v[q.idx[k]]);
    }
    for (size_t k = 0; k < q.qc.size(); ++k) {
      RayPoly m;
      if (kind[q.qi[k]] == 2 || kind[q.qj[k]] == 2 || !ray_product(v[q.qi[k]], v[q.qj[k]], m)) return false;
      r.add(q.qc[k], m);
    }
    const double side = q.hi < kInf ? q.hi : q.lo;
    if (coef == 0.0 || !std::isfinite(side)) return false;
    // eta = (side - r) / coef: the row at its side.
    RayPoly e;
    e.add(-1.0 / coef, r);
    e.a += side / coef, e.sa += std::abs(side / coef);
    v[q.epigraph] = e;
  }
  // Bounds, rows, the other quadratic rows (a lifted row holds the products exactly here), and the objective.
  for (Index j = 0; j < n; ++j) {
    if (!v[j].eventually_between(p.col_lb[j], p.col_ub[j])) return false;
  }
  std::vector<RayPoly> rows(static_cast<size_t>(p.num_rows()));
  for (Index j = 0; j < n; ++j) {
    if (v[j].a == 0.0 && v[j].b == 0.0 && v[j].c == 0.0) continue;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) rows[p.A.index[k]].add(p.A.value[k], v[j]);
  }
  for (Index i = 0; i < p.num_rows(); ++i) {
    if (!rows[i].eventually_between(p.row_lb[i], p.row_ub[i])) return false;
  }
  for (const QuadRow& q : p.quad_rows) {
    if (q.epigraph >= 0) continue;
    RayPoly r;
    for (size_t k = 0; k < q.idx.size(); ++k) r.add(q.val[k], v[q.idx[k]]);
    for (size_t k = 0; k < q.qc.size(); ++k) {
      RayPoly m;
      if (!ray_product(v[q.qi[k]], v[q.qj[k]], m)) return false;
      r.add(q.qc[k], m);
    }
    if (!r.eventually_between(q.lo, q.hi)) return false;
  }
  RayPoly f;
  for (Index j = 0; j < n; ++j) {
    if (p.cost[j] != 0.0) f.add(p.cost[j], v[j]);
  }
  if (!f.finite()) return false;
  const bool down = std::abs(f.c) > f.band(f.sc) ? f.c < 0.0 : f.b < -f.band(f.sb);
  if (!down) return false;
  // The points themselves at three steps along the ray: feasible by the search's own check (rows within their
  // rounding, MILP_INT_SLACK=2's), their objectives falling below the start's.
  std::vector<double> y(static_cast<size_t>(n), 0.0);
  double last = p.objective(x0);
  for (const double s : {1e4, 1e8, 1e12}) {
    const double t = std::max(1.0, std::round(s / dmax));
    for (Index j = 0; j < n; ++j) {
      if (kind[j] == 0) y[j] = v[j].a + t * v[j].b;
    }
    for (const Bilinear& b : p.bilinear) {
      const double fx = b.x_int ? std::round(y[b.x]) : y[b.x], fy = b.y_int ? std::round(y[b.y]) : y[b.y];
      y[b.w] = fx * fy;
    }
    for (const QuadRow& q : p.quad_rows) {
      if (q.epigraph >= 0) y[q.epigraph] = epigraph_value(q, y);
    }
    if (!(p.max_violation_resolved(y, 2.0, kRayTol) <= kRayTol)) return false;
    const double obj = p.objective(y);
    if (!std::isfinite(obj) || !(obj < last)) return false;
    last = obj;
  }
  return true;
}

RestartDecision root_restart_decision(const SearchOptions& o, bool deterministic, Index ints, Index newly_fixed,
                                      double root_work, double root_time) {
  RestartDecision d;
  d.need = std::max<Index>(o.restart_min_cols, static_cast<Index>(std::floor(o.restart_frac * static_cast<double>(ints))));
  if (ints <= 0 || newly_fixed < d.need) return d;
  // From the second root restart on: only after a restart whose presolve removed enough, and while the
  // restarted roots stay within the budget (this root's cost again on top of it so far).
  if (o.restarts_done >= 1) {
    if (o.last_restart_removed < o.restart_min_removed) d.refused = "the last restart removed too little";
    else if (deterministic ? 2.0 * root_work > o.restart_work_left : 2.0 * root_time > o.restart_time_left)
      d.refused = "restart budget used";
  }
  d.outcome = d.refused ? RestartDecision::Refused : RestartDecision::Restart;
  return d;
}

MipResult branch_and_bound(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                           const SearchOptions& opts) {
  // MILP_INT_ROW_SIDE (branch_and_bound.hpp): the search runs on a copy with its integral rows' sides that lie
  // within the tolerance of an integer set to it (every nested search reads the switch itself).
  if (int_row_side()) {
    MipProblem q;
    const Index moved = round_integral_row_sides(p, kIntRowSideTol, &q);
    if (moved > 0) {
      log.log(2, "Search: %d sides of integral rows within %g of an integer read at it (MILP_INT_ROW_SIDE)\n", moved,
              kIntRowSideTol);
      Search s(q, params, log, timer, opts);
      return s.run();
    }
  }
  Search s(p, params, log, timer, opts);
  return s.run();
}

bool below_bound_point_holds(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                             double bound, std::vector<double>& x, double& obj) {
  if (!(knob("MILP_INC_BELOW_BOUND", 1) > 0) || !is_finite(bound) || !(obj < bound)) return true;
  const SearchOptions opts;
  Search s(p, params, log, timer, opts);
  std::vector<double> y = x;
  double v = obj - p.offset;
  if (!s.point_holds_below(y, v, bound - p.offset)) return false;
  if (y != x) {
    x = std::move(y);
    obj = v + p.offset;
  }
  return true;
}

}  // namespace milp
