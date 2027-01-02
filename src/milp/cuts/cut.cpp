#include "milp/cuts/cut.hpp"
#include "milp/core/heap_count.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "milp/core/interrupt.hpp"
#include "milp/core/worker_pool.hpp"
#include "milp/search/propagation.hpp"

namespace milp {

namespace {

bool is_binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }

// The switches' test overrides (-1: the environment).
std::atomic<int> g_tmir_dropval_override{-1}, g_implbd_margin_override{-1}, g_tmir_exact_override{-1},
    g_gmi_reagg_override{-1}, g_lot_bounds_override{-1};
std::atomic<long long> g_lots_decided{0}, g_lots_acting{0}, g_lots_yes{0}, g_lots_no{0};  // LotSizingCounts

int gmi_reagg_value(int v) { return v == 1 || v == 3 ? v : 0; }
int lot_bounds_value(int v) { return v >= 1 && v <= 3 ? v : 0; }

bool env_switch(const char* name, bool def) {
  const char* v = std::getenv(name);
  return v && *v ? std::atoi(v) != 0 : def;
}

}  // namespace

int tmir_dropval_mode() {
  static const int env = [] {
    const char* v = std::getenv("MILP_TMIR_DROPVAL");
    const int k = v && *v ? std::atoi(v) : 2;  // the default since T-0771
    return k == 0 || k == 1 ? k : 2;
  }();
  const int o = g_tmir_dropval_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o;
}

void set_tmir_dropval(int mode) { g_tmir_dropval_override.store(mode, std::memory_order_relaxed); }

namespace {
std::atomic<long long> g_dropval_rows{0}, g_dropval_cuts{0}, g_dropval_col_rows{0}, g_dropval_col_cuts{0};
}  // namespace

TmirDropvalCounts tmir_dropval_counts() {
  TmirDropvalCounts c;
  c.rows = g_dropval_rows.load(std::memory_order_relaxed);
  c.cuts = g_dropval_cuts.load(std::memory_order_relaxed);
  c.col_rows = g_dropval_col_rows.load(std::memory_order_relaxed);
  c.col_cuts = g_dropval_col_cuts.load(std::memory_order_relaxed);
  return c;
}

void count_tmir_dropval(bool column, bool cut) {
  g_dropval_rows.fetch_add(1, std::memory_order_relaxed);
  if (cut) g_dropval_cuts.fetch_add(1, std::memory_order_relaxed);
  if (column) g_dropval_col_rows.fetch_add(1, std::memory_order_relaxed);
  if (column && cut) g_dropval_col_cuts.fetch_add(1, std::memory_order_relaxed);
}

bool tmir_keepfree_enabled() {
  static const bool env = env_switch("MILP_TMIR_KEEPFREE", true);
  return env;
}

namespace {
std::atomic<long long> g_keepfree_rows{0}, g_keepfree_cuts{0};
}  // namespace

TmirKeepfreeCounts tmir_keepfree_counts() {
  TmirKeepfreeCounts c;
  c.rows = g_keepfree_rows.load(std::memory_order_relaxed);
  c.cuts = g_keepfree_cuts.load(std::memory_order_relaxed);
  return c;
}

void count_tmir_keepfree(bool cut) {
  g_keepfree_rows.fetch_add(1, std::memory_order_relaxed);
  if (cut) g_keepfree_cuts.fetch_add(1, std::memory_order_relaxed);
}

bool tmir_exact_enabled() {
  static const bool env = env_switch("MILP_TMIR_EXACT", true);
  const int o = g_tmir_exact_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void set_tmir_exact(int mode) { g_tmir_exact_override.store(mode, std::memory_order_relaxed); }

int gmi_reagg_mode() {
  static const int env = [] {
    const char* v = std::getenv("MILP_GMI_REAGG");
    return v && *v ? gmi_reagg_value(std::atoi(v)) : 3;  // 3 by default since T-0576
  }();
  const int o = g_gmi_reagg_override.load(std::memory_order_relaxed);
  return o < 0 ? env : gmi_reagg_value(o);
}

void set_gmi_reagg(int mode) { g_gmi_reagg_override.store(mode, std::memory_order_relaxed); }

bool implbd_margin_enabled() {
  static const bool env = env_switch("MILP_IMPLBD_MARGIN", true);
  const int o = g_implbd_margin_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void set_implbd_margin(int mode) { g_implbd_margin_override.store(mode, std::memory_order_relaxed); }

int lot_bounds_mode() {
  static const int env = [] {
    const char* v = std::getenv("MILP_LOT_BOUNDS");
    return v ? lot_bounds_value(std::atoi(v)) : 0;
  }();
  const int o = g_lot_bounds_override.load(std::memory_order_relaxed);
  return o < 0 ? env : lot_bounds_value(o);
}

void set_lot_bounds(int mode) { g_lot_bounds_override.store(mode, std::memory_order_relaxed); }

LotSizingCounts lot_sizing_counts() {
  return {g_lots_decided.load(std::memory_order_relaxed), g_lots_acting.load(std::memory_order_relaxed),
          g_lots_yes.load(std::memory_order_relaxed), g_lots_no.load(std::memory_order_relaxed)};
}

namespace {

// The quantities of p (LotSizing, cut.hpp) into d: the integer columns z with a range above 1 that share a row of two
// columns with a count of lots x, a general integer (range above 1, so not fixed) whose coefficient there is the larger one
// by size, as in z <= 50 x. A row with a binary x says "only if x is on" and makes no quantity. One pass over the rows, of
// which it reads those of two columns, as build()'s own pass over them.
void find_quantities(const MipProblem& p, const SparseMatrix& rows, CutData& d) {
  const auto range = [&](Index j) { return p.col_ub[j] - p.col_lb[j]; };
  d.quantity.assign(static_cast<size_t>(p.num_cols()), 0);
  for (Index i = 0; i < p.num_rows(); ++i) {
    if (rows.end(i) - rows.begin(i) != 2) continue;
    Index z = rows.index[rows.begin(i)], x = rows.index[rows.begin(i) + 1];
    double a = std::abs(rows.value[rows.begin(i)]), c = std::abs(rows.value[rows.begin(i) + 1]);
    if (a > c) std::swap(z, x), std::swap(a, c);
    if (!p.is_int[z] || !p.is_int[x] || c <= a * (1.0 + 1e-9) || range(z) < 1.5 || range(x) < 1.5) continue;
    ++d.num_lot_rows;
    d.num_quantities += d.quantity[z] == 0;
    d.quantity[z] = 1;
  }
}

}  // namespace

bool CutData::add_vb(Index x, const VarBound& vb, bool upper) {
  if (!derived_ok(vb.constant, vb.constant + vb.coef)) {
    ++num_huge_derived;
    return false;
  }
  std::vector<VarBound>& list = upper ? vub[x] : vlb[x];
  // Bound values at y = 0 / 1 (binary y): a new bound dominated by one with the same y is skipped,
  // one it dominates is replaced.
  const double s = upper ? 1.0 : -1.0;
  for (VarBound& o : list) {
    if (o.y != vb.y) continue;
    const bool new_weaker = s * vb.constant >= s * o.constant - 1e-9 &&
                            s * (vb.constant + vb.coef) >= s * (o.constant + o.coef) - 1e-9;
    if (new_weaker) return false;
    const bool new_stronger = s * vb.constant <= s * o.constant && s * (vb.constant + vb.coef) <= s * (o.constant + o.coef);
    if (new_stronger) {
      o = vb;
      return true;
    }
  }
  if (list.size() >= kMaxVbPerCol) return false;
  list.push_back(vb);
  ++num_implied_vbs;
  return true;
}

void CutData::build(const MipProblem& p, LotSizing lots) {
  const Index n = p.num_cols();
  vlb.assign(n, {});
  vub.assign(n, {});
  row_vb.assign(n, 0);
  num_implied_vbs = 0;
  num_huge_derived = 0;
  if (const char* v = std::getenv("MILP_NO_IMPLIED_VB")) implied_vbs = !(*v && *v != '0');
  if (const char* v = std::getenv("MILP_NO_PROBE_VB")) probe_vbs = !(*v && *v != '0');
  const SparseMatrix rows = p.A.transpose();
  // MILP_LOT_BOUNDS=1: the quantities, and whether they are used (LotSizing).
  quantity.clear();
  lot_sizing = false;
  num_quantities = num_lot_rows = num_int_cols = 0;
  const bool lot_rule = (lot_bounds_mode() & 1) != 0;
  if (lot_rule && lots != LotSizing::No) {
    find_quantities(p, rows, *this);
    for (char c : p.is_int) num_int_cols += c != 0;
    lot_sizing = lots == LotSizing::Yes ||
                 (num_quantities > 0 && 10 * static_cast<long long>(num_quantities) >= static_cast<long long>(num_int_cols));
    if (!lot_sizing || num_quantities == 0) quantity.clear(), num_quantities = num_lot_rows = 0;
  }
  if (lot_rule) {
    std::atomic<long long>& calls = lots == LotSizing::Decide ? g_lots_decided : lots == LotSizing::Yes ? g_lots_yes : g_lots_no;
    calls.fetch_add(1, std::memory_order_relaxed);
    if (lots == LotSizing::Decide && lot_sizing) g_lots_acting.fetch_add(1, std::memory_order_relaxed);
  }
  for (Index i = 0; i < p.num_rows(); ++i) {
    if (rows.end(i) - rows.begin(i) != 2) continue;
    Index j = rows.index[rows.begin(i)], k = rows.index[rows.begin(i) + 1];
    double a = rows.value[rows.begin(i)], c = rows.value[rows.begin(i) + 1];
    if (p.is_int[j]) std::swap(j, k), std::swap(a, c);
    if (!quantity.empty() && p.is_int[j] && p.is_int[k]) {
      // j becomes the quantity, of two the one with the smaller coefficient. Every row of a quantity with another integer
      // column is a bound on it, whatever the coefficients (z >= x: a lot has at least one piece) and whatever the other
      // column is. Exact: the bound is the model's row, divided by the quantity's coefficient.
      const bool other = quantity[j] && quantity[k] ? std::abs(a) > std::abs(c) : quantity[k] != 0;
      if (other) std::swap(j, k), std::swap(a, c);
      if (!quantity[j] || p.col_lb[k] == p.col_ub[k]) continue;
    } else if (p.is_int[j] || !p.is_int[k] || p.col_lb[k] == p.col_ub[k]) {
      continue;  // need j continuous, k integer and not fixed
    }
    row_vb[j] = 1;
    // a x + c y <= up  ->  a > 0: x <= up/a - (c/a) y (VUB), a < 0: VLB.
    if (is_finite(p.row_ub[i])) {
      VarBound vb{k, -c / a, p.row_ub[i] / a};
      (a > 0 ? vub : vlb)[j].push_back(vb);
    }
    if (is_finite(p.row_lb[i])) {
      VarBound vb{k, -c / a, p.row_lb[i] / a};
      (a > 0 ? vlb : vub)[j].push_back(vb);
    }
  }
  if (!implied_vbs) return;
  // Variable bounds of continuous columns implied by single longer rows (SCIP / HiGHS keep such
  // implications in their variable bound stores): fixing a binary y of the row to 0 / 1 bounds
  // a x <= b - minact(rest) for each continuous x, e.g. x1 + x2 <= 180 y with x2 >= 0 gives
  // x1 <= 180 y. Used by the c-MIR bound substitution and the flow cover relaxation.
  constexpr Index kMaxRowLen = 64;
  long long work = 0;
  const long long work_limit = 20 * static_cast<long long>(p.A.index.size()) + 100000;
  // MILP_IMPLBD_MARGIN: s_v relaxed outward by its rounding error bound, as in implbd's implications (implied.cpp).
  const bool margin = implbd_margin_enabled();
  for (Index i = 0; i < p.num_rows() && work < work_limit; ++i) {
    const Index rb = rows.begin(i), re = rows.end(i);
    if (re - rb < 3 || re - rb > kMaxRowLen) continue;
    Index nbin = 0, ncont = 0;
    for (Index k = rb; k < re; ++k) {
      const Index j = rows.index[k];
      nbin += is_binary(p, j);
      ncont += !p.is_int[j] && p.col_lb[j] < p.col_ub[j];
    }
    if (nbin == 0 || ncont == 0) continue;
    for (double sign : {1.0, -1.0}) {  // the row side as  sum (sign * a) x <= b
      const double b = sign > 0 ? p.row_ub[i] : -p.row_lb[i];
      if (!is_finite(b)) continue;
      double minact = 0.0, mag = std::abs(b);
      bool finite = true;
      for (Index k = rb; k < re && finite; ++k) {
        const Index j = rows.index[k];
        const double a = sign * rows.value[k];
        const double bnd = a > 0 ? p.col_lb[j] : p.col_ub[j];
        finite = is_finite(bnd);
        minact += a * bnd;
        mag += std::abs(a * bnd);
      }
      if (!finite) continue;
      const double err = margin ? implied_bound_margin(re - rb, mag) : 0.0;
      work += static_cast<long long>(nbin) * ncont;
      for (Index ky = rb; ky < re; ++ky) {
        const Index y = rows.index[ky];
        if (!is_binary(p, y)) continue;
        const double ay = sign * rows.value[ky];
        const double ymin = std::min(ay, 0.0);
        for (Index kx = rb; kx < re; ++kx) {
          const Index x = rows.index[kx];
          if (p.is_int[x] || p.col_lb[x] == p.col_ub[x]) continue;
          const double ax = sign * rows.value[kx];
          const double xmin = ax > 0 ? ax * p.col_lb[x] : ax * p.col_ub[x];
          const double rest = minact - ymin - xmin;  // minimal activity without x and y
          double s0 = b - rest, s1 = b - rest - ay;  // ax x <= s_v when y = v
          if (margin) s0 += err, s1 += err;
          if (ax > 0) {
            const double ub = p.col_ub[x];
            const double c0 = std::min(s0 / ax, ub), c1 = std::min(s1 / ax, ub);
            if (is_finite(c0) && is_finite(c1) && std::min(c0, c1) < ub - 1e-6) add_vb(x, VarBound{y, c1 - c0, c0}, true);
          } else {
            const double lb = p.col_lb[x];
            const double c0 = std::max(s0 / ax, lb), c1 = std::max(s1 / ax, lb);
            if (is_finite(c0) && is_finite(c1) && std::max(c0, c1) > lb + 1e-6) add_vb(x, VarBound{y, c1 - c0, c0}, false);
          }
        }
      }
    }
  }
}

namespace {

// CutData::probe on several threads: a batch ends once they hold this many conflicts and columns.
constexpr long long kProbeBatchImplied = 1000000;

// What fixing a binary to 0 / 1 gives for a column that is not binary: its bounds under each value, and which side of
// them is tighter than the column's own.
struct ProbedColumn {
  Index j;
  bool upper, lower;
  double u0, u1, l0, l1;
};

// The two propagations of a binary from the global bounds (CutData::probe). Nothing goes from one binary to the next:
// every prober gives the same results for y, whatever it did before.
class CutProber {
 public:
  CutProber(const MipProblem& p, std::shared_ptr<const SparseMatrix> rows, bool vbs)
      : p_(p), vbs_(vbs), prop_(p, std::move(rows)), lb_(p.col_lb), ub_(p.col_ub), seed_(1) {
    const size_t n = static_cast<size_t>(p.num_cols());
    prop_.work_limit = std::max<long long>(2 * static_cast<long long>(p.A.index.size()), 100000);  // per propagation
    prop_.continuous = true;  // e.g. time windows: a chain of arcs implies other arcs through the times
    prop_.robust = prop_robust_enabled();
    for (Side& s : side_) s.l.resize(n), s.u.resize(n), s.st.assign(n, -1);
  }

  // Propagates y = 0 and y = 1; false when one of them is infeasible (y is fixed: left to presolve). Sets `work`.
  bool run(Index y, long long& work) {
    bool ok[2];
    work = 0;
    for (int v = 0; v < 2; ++v) {
      Side& s = side_[v];
      s.t.clear();
      seed_[0] = y;
      lb_[y] = ub_[y] = v;
      ok[v] = prop_.propagate(lb_, ub_, seed_, s.t);
      work += prop_.last_work + 1;
      for (Index j : s.t) s.l[j] = lb_[j], s.u[j] = ub_[j], s.st[j] = y;
      for (Index j : s.t) lb_[j] = p_.col_lb[j], ub_[j] = p_.col_ub[j];
      lb_[y] = 0.0, ub_[y] = 1.0;
    }
    return ok[0] && ok[1];
  }

  // What the last run (of y) implies, in the order of the propagations: pair(q) for two literals in conflict (the
  // smaller one in the upper half of q), column(c) for a column that is not binary.
  template <class Pair, class Column>
  void implied(Index y, Pair&& pair, Column&& column) const {
    const Side &s0 = side_[0], &s1 = side_[1];
    for (int side = 0; side < 2; ++side) {
      for (Index j : side_[side].t) {
        if (j == y || (side == 1 && s0.st[j] == y)) continue;  // each column once
        const double lo = p_.col_lb[j], hi = p_.col_ub[j];
        const double c0u = s0.st[j] == y ? s0.u[j] : hi, c1u = s1.st[j] == y ? s1.u[j] : hi;
        const double c0l = s0.st[j] == y ? s0.l[j] : lo, c1l = s1.st[j] == y ? s1.l[j] : lo;
        if (is_binary(p_, j)) {
          // y = v implies x_j = w: literals (y = v) and (x_j = 1 - w) conflict.
          for (int v = 0; v < 2; ++v) {
            const double cu = v ? c1u : c0u, cl = v ? c1l : c0l;
            if (cu > 0.5 && cl < 0.5) continue;
            const uint64_t a = static_cast<uint64_t>(v ? 2 * y : 2 * y + 1);
            const uint64_t b = static_cast<uint64_t>(cu < 0.5 ? 2 * j : 2 * j + 1);
            pair(std::min(a, b) << 32 | std::max(a, b));
          }
          continue;
        }
        ProbedColumn c{j, false, false, c0u, c1u, c0l, c1l};
        const bool up = is_finite(c0u) && is_finite(c1u), low = is_finite(c0l) && is_finite(c1l);
        if (!p_.is_int[j]) {
          if (!vbs_) continue;
          c.upper = up && std::min(c0u, c1u) < hi - 1e-6 * (1.0 + std::abs(hi));
          c.lower = low && std::max(c0l, c1l) > lo + 1e-6 * (1.0 + std::abs(lo));
        } else {
          c.upper = up && std::min(c0u, c1u) < hi - 1e-6;
          c.lower = low && std::max(c0l, c1l) > lo + 1e-6;
        }
        if (c.upper || c.lower) column(c);
      }
    }
  }

 private:
  struct Side {
    std::vector<double> l, u;  // bounds after y = v, valid where st == y
    std::vector<Index> st, t;  // t: the tightened columns, one entry for each tightening
  };
  const MipProblem& p_;
  const bool vbs_;
  DomainPropagator prop_;
  std::vector<double> lb_, ub_;
  std::vector<Index> seed_;
  Side side_[2];
};

}  // namespace

ProbeRun CutData::probe(const MipProblem& p, const double* x, long long work_limit, const std::function<bool()>& stop,
                        const std::function<int()>& free_threads) {
  probed = true;
  ProbeRun res;
  const Index n = p.num_cols();
  std::vector<Index> order;
  for (Index j = 0; j < n; ++j) {
    if (is_binary(p, j)) order.push_back(j);
  }
  if (order.empty()) return res;
  if (x) {
    // Fractional binaries first (most fractional first), then the others in index order.
    std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) {
      const double fa = std::min(x[a], 1.0 - x[a]), fb = std::min(x[b], 1.0 - x[b]);
      return (fa > 1e-6 ? fa : 0.0) > (fb > 1e-6 ? fb : 0.0);
    });
  }
  constexpr size_t kMaxImps = 500000, kMaxPairs = 4000000;
  long long budget = work_limit;
  const auto rows = std::make_shared<const SparseMatrix>(p.A.transpose());
  std::vector<uint64_t> pairs;
  // Asked before each binary of `order`; false: the probing ends here.
  auto go_on = [&] {
    if (budget <= 0 || pairs.size() >= kMaxPairs) return false;
    // The results so far are valid; an interrupted solve stops soon (cflp_hard_1: ~1.4 s of probing).
    return (++res.probes & 63) != 0 || !(interrupted() || (stop && stop()));
  };
  auto take_column = [&](Index y, const ProbedColumn& c) {
    if (!p.is_int[c.j]) {
      // Continuous: a variable bound for the c-MIR / flow cover bound substitution (the propagated
      // bounds keep the propagator's feasibility slack, so they are valid but slightly weak).
      if (c.upper) add_vb(c.j, VarBound{y, c.u1 - c.u0, c.u0}, true);
      if (c.lower) add_vb(c.j, VarBound{y, c.l1 - c.l0, c.l0}, false);
      return;
    }
    if (probe_imps.size() >= kMaxImps) return;
    if (c.upper) {
      if (derived_ok(c.u0, c.u1)) probe_imps.push_back({c.j, y, c.u0, c.u1, true});
      else ++num_huge_derived;
    }
    if (c.lower) {
      if (derived_ok(c.l0, c.l1)) probe_imps.push_back({c.j, y, c.l0, c.l1, false});
      else ++num_huge_derived;
    }
  };

  // One binary after the other on this thread or, while free_threads gives more than one, in batches on that many: the
  // threads probe a batch's binaries, then this thread takes their results in the loop's order with the loop's tests.
  // It so ends at the same binary with the same data. The threads take the binaries in order and stop once the
  // finished ones use up the work or the pairs that are left: only the probes under way then (one a thread) and those
  // finished ahead of their turn are for nothing. (MILP_PROP_ROBUST_DD's and MILP_PROP_INT_ABS's process-wide
  // counts include them.)
  struct Slot {
    Slot(const MipProblem& prob, const std::shared_ptr<const SparseMatrix>& r, bool vbs) : prober(prob, r, vbs) {}
    CutProber prober;
    std::vector<uint64_t> pairs;  // its probes' in this batch, one after the other
    std::vector<ProbedColumn> cols;
  };
  struct Probed {
    size_t slot = 0;
    bool ok = false;
    long long work = 0;
    size_t pair0 = 0, pair1 = 0, col0 = 0, col1 = 0;  // its part of the slot's lists
  };
  std::vector<std::unique_ptr<Slot>> slots(1);
  slots[0] = std::make_unique<Slot>(p, rows, probe_vbs);
  std::vector<Probed> batch;
  std::unique_ptr<WorkerPool> pool;
  size_t at = 0;                            // the next binary
  long long ask_after = probe_serial_work;  // free_threads is asked (again) once this much work is done
  auto threads_now = [&]() -> int {
    // (Nothing left within the limits: the loop below ends by its own test. A batch would not probe anything.)
    if (!free_threads || at == 0 || budget <= 0 || pairs.size() >= kMaxPairs) return 1;
    const long long spent = work_limit - budget;
    if (spent < ask_after) return 1;
    const double each = static_cast<double>(spent) / static_cast<double>(at);
    const double left = std::min(each * static_cast<double>(order.size() - at), static_cast<double>(budget));
    const int t = left < static_cast<double>(probe_par_work) ? 1 : free_threads();
    if (t <= 1) ask_after = spent + probe_serial_work;
    return t;
  };
  for (bool more = true; more && at < order.size();) {
    const int threads = threads_now();
    if (threads <= 1) {
      if (!go_on()) break;
      const Index y = order[at++];
      CutProber& prober = slots[0]->prober;
      long long work = 0;
      const bool ok = prober.run(y, work);
      budget -= work;
      if (ok) prober.implied(y, [&](uint64_t q) { pairs.push_back(q); }, [&](const ProbedColumn& c) { take_column(y, c); });
      continue;
    }
    if (!pool || pool->size() < threads) {
      pool.reset();
      pool = std::make_unique<WorkerPool>(threads);
      slots.resize(std::max(slots.size(), static_cast<size_t>(threads)));
    }
    // A thread's share: the binaries that the loop above probes between two looks at the clock.
    const size_t m = std::min(order.size() - at, 64 * static_cast<size_t>(threads));
    batch.assign(m, Probed{});
    const long long work_left = budget;
    const long long pairs_left = static_cast<long long>(kMaxPairs) - static_cast<long long>(pairs.size());
    std::atomic<size_t> next{0};
    std::atomic<long long> work_done{0}, pairs_done{0}, implied_done{0};
    pool->run(threads, [&](int t) {
      const size_t me = static_cast<size_t>(t);
      if (!slots[me]) slots[me] = std::make_unique<Slot>(p, rows, probe_vbs);
      Slot& s = *slots[me];
      s.pairs.clear(), s.cols.clear();
      // A binary taken is probed to its end, so the binaries probed are the first ones of the batch.
      while (work_done.load(std::memory_order_relaxed) < work_left && pairs_done.load(std::memory_order_relaxed) < pairs_left &&
             implied_done.load(std::memory_order_relaxed) < kProbeBatchImplied) {
        const size_t k = next.fetch_add(1, std::memory_order_relaxed);
        if (k >= m) break;
        Probed r;
        const Index y = order[at + k];
        r.slot = me, r.pair0 = s.pairs.size(), r.col0 = s.cols.size();
        r.ok = s.prober.run(y, r.work);
        if (r.ok) {
          s.prober.implied(y, [&](uint64_t q) { s.pairs.push_back(q); }, [&](const ProbedColumn& c) { s.cols.push_back(c); });
        }
        r.pair1 = s.pairs.size(), r.col1 = s.cols.size();
        batch[k] = r;
        work_done.fetch_add(r.work, std::memory_order_relaxed);
        pairs_done.fetch_add(static_cast<long long>(r.pair1 - r.pair0), std::memory_order_relaxed);
        implied_done.fetch_add(static_cast<long long>(r.pair1 - r.pair0 + r.col1 - r.col0), std::memory_order_relaxed);
      }
    });
    const size_t done = std::min(next.load(), m);
    res.threads = std::max(res.threads, threads);
    res.on_threads += done;
    for (size_t k = 0; k < done; ++k) {
      if (!go_on()) {
        more = false;
        res.beyond = done - k;
        break;
      }
      const Probed& r = batch[k];
      const Slot& s = *slots[r.slot];
      const Index y = order[at + k];
      budget -= r.work;
      pairs.insert(pairs.end(), s.pairs.begin() + static_cast<std::ptrdiff_t>(r.pair0),
                   s.pairs.begin() + static_cast<std::ptrdiff_t>(r.pair1));
      for (size_t c = r.col0; c < r.col1; ++c) take_column(y, s.cols[c]);
    }
    at += done;
  }
  pool.reset();
  res.work = work_limit - budget;
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
  conflict_start.assign(2 * static_cast<size_t>(n) + 1, 0);
  for (uint64_t q : pairs) ++conflict_start[(q >> 32) + 1], ++conflict_start[(q & 0xffffffffu) + 1];
  for (size_t k = 1; k < conflict_start.size(); ++k) conflict_start[k] += conflict_start[k - 1];
  conflict_lit.assign(2 * pairs.size(), 0);
  std::vector<Index> pos(conflict_start.begin(), conflict_start.end() - 1);
  for (uint64_t q : pairs) {
    const Index a = static_cast<Index>(q >> 32), b = static_cast<Index>(q & 0xffffffffu);
    conflict_lit[pos[a]++] = b;
    conflict_lit[pos[b]++] = a;
  }
  return res;
}

void CutData::drop_probing(const MipProblem& p) {
  std::vector<ProbeImplication>().swap(probe_imps);
  std::vector<Index>().swap(conflict_start);
  std::vector<Index>().swap(conflict_lit);
  build(p);
}

int cut_row_tol() {
  // Read on every call (a test sets it between solves); the separators read it once per call or per build.
  const int k = cut_rowtol_env();
  return k & 1 ? static_cast<int>(kRowTolAll) : k & kRowTolAll;
}

bool cut_row_carry() {
  // Only with no relaxing part on (=64 alone): a relaxed side carries nothing more.
  const int k = cut_rowtol_env();
  return (k & (kRowTolCarry | kRowTolLazy)) != 0 && (k & (1 | kRowTolAll)) == 0;
}

bool cut_row_lazy() {
  // As DualSimplex's own reading (simplex.cpp, carry_lazy_env).
  const int k = cut_rowtol_env();
  return (k & kRowTolLazy) != 0 && (k & (1 | kRowTolAll)) == 0;
}

bool cut_row_exact(const MipProblem& p, const DualSimplex& lp, Index i) {
  auto integral = [](double b) { return !is_finite(b) || b == std::round(b); };
  if (!integral(p.row_lb[i]) || !integral(p.row_ub[i])) return false;
  const SparseMatrix& R = lp.scaled_row_matrix();  // entry * row_unscale(row): the model's coefficient, exactly
  const double us = lp.row_unscale(i);
  for (Index k = R.begin(i); k < R.end(i); ++k) {
    const Index j = R.index[k];
    const double a = R.value[k] * us;
    if (a != std::round(a)) return false;
    if (!p.is_int[j] && !(p.is_implied_int(j) && integral(p.col_lb[j]) && integral(p.col_ub[j]))) return false;
  }
  return true;
}

static bool clean_cut_ref(Cut& c, const std::vector<double>& lb, const std::vector<double>& ub, Index max_nnz) {
  if (!std::isfinite(c.rhs)) return false;
  // Cheap density test before sorting (dense Gomory candidates on wide models, neos-960392: the
  // sort dominated the root cut loop): merge in a scatter array and count the entries that survive
  // the cleaning below; reject if more than max_nnz.
  if (static_cast<Index>(c.idx.size()) > max_nnz && !lb.empty()) {
    thread_local heap::scratch_vector<double> acc;  // past the counted heap (core/heap_count.hpp)
    thread_local heap::scratch_vector<char> seen;
    thread_local heap::scratch_vector<Index> list;
    if (acc.size() < lb.size()) acc.resize(lb.size(), 0.0), seen.resize(lb.size(), 0);
    list.clear();
    for (size_t k = 0; k < c.idx.size(); ++k) {
      const Index j = c.idx[k];
      if (!seen[j]) seen[j] = 1, list.push_back(j);
      acc[j] += c.val[k];
    }
    double maxabs = 0.0;
    for (Index j : list) {
      if (lb[j] != ub[j]) maxabs = std::max(maxabs, std::abs(acc[j]));
    }
    // Slightly below the exact threshold so that summation order differences cannot reject a cut
    // that the exact path below would keep.
    const double tiny = maxabs * 1e-6 * (1.0 - 1e-6);
    Index cnt = 0;
    for (Index j : list) {
      cnt += lb[j] != ub[j] && std::abs(acc[j]) >= tiny;
      acc[j] = 0.0, seen[j] = 0;
    }
    if (cnt > max_nnz) return false;
  }
  // Sort and merge duplicates.
  std::vector<Index> order(c.idx.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](Index a, Index b) { return c.idx[a] < c.idx[b]; });
  std::vector<Index> idx;
  std::vector<double> val;
  idx.reserve(order.size());
  val.reserve(order.size());
  for (Index k : order) {
    if (!std::isfinite(c.val[k])) return false;
    if (!idx.empty() && idx.back() == c.idx[k]) {
      val.back() += c.val[k];
    } else {
      idx.push_back(c.idx[k]);
      val.push_back(c.val[k]);
    }
  }
  // Move fixed variables and exact zeros out.
  double rhs = c.rhs, maxabs = 0.0;
  size_t w = 0;
  for (size_t k = 0; k < idx.size(); ++k) {
    const Index j = idx[k];
    if (val[k] == 0.0) continue;
    if (lb[j] == ub[j]) {
      rhs -= val[k] * lb[j];
      continue;
    }
    maxabs = std::max(maxabs, std::abs(val[k]));
    idx[w] = j, val[w] = val[k], ++w;
  }
  idx.resize(w), val.resize(w);
  if (idx.empty() || maxabs < 1e-9) return false;
  // Remove coefficients below maxabs * 1e-6 (bounds dynamism), relaxing the rhs:
  // a x_j >= a lb_j for a > 0 and >= a ub_j for a < 0.
  const double tiny = maxabs * 1e-6;
  w = 0;
  for (size_t k = 0; k < idx.size(); ++k) {
    const Index j = idx[k];
    const double a = val[k];
    if (std::abs(a) < tiny) {
      const double b = a > 0 ? lb[j] : ub[j];
      if (!is_finite(b)) return false;
      rhs -= a * b;
      continue;
    }
    idx[w] = j, val[w] = a, ++w;
  }
  idx.resize(w), val.resize(w);
  if (static_cast<Index>(idx.size()) > max_nnz) return false;
  // Scale by a power of two (exact) so that max |a| is in [0.5, 1).
  int e = 0;
  std::frexp(maxabs, &e);
  for (double& v : val) v = std::ldexp(v, -e);
  rhs = std::ldexp(rhs, -e);
  c.tol = std::ldexp(c.tol, -e);  // MILP_CUT_ROWTOL=64's carried d_c, in the scaled cut's units
  if (!std::isfinite(rhs) || std::abs(rhs) > 1e9) return false;
  // Safety margin against rounding errors in the derivation.
  double sum = std::abs(rhs);
  for (size_t k = 0; k < idx.size(); ++k) {
    const double b = std::max(std::abs(lb[idx[k]]), std::abs(ub[idx[k]]));
    if (is_finite(b)) sum += std::abs(val[k]) * std::min(b, 1e6);
  }
  rhs += 1e-12 * sum + 1e-10;
  c.idx = std::move(idx);
  c.val = std::move(val);
  c.rhs = rhs;
  return true;
}

namespace {

// The columns met by one cut, all zero between two: a bit for each, a bit for each word of that map, a second bit for a
// column met twice. acc is read only where `met` has the bit.
struct ColumnBits {
  heap::scratch_vector<std::uint64_t> met, twice, words;
  heap::scratch_vector<double> acc;
};

// clean_cut_ref, bit for bit, without the sort of an index list and without new vectors (MILP_CUT_JUDGE, T-1419): what
// the cut's columns are like is looked at first. Of 3.3 million cuts on ic97_potential 21 % have ascending columns,
// which stay where they are. The others are marked in a bit map whose walk gives them in order; a column's two terms are
// added on the way, and a sum of two does not depend on their order. A sum of three does: a cut with a column met a
// third time (4 %) goes to the old code. The steps after that are the old ones, in the same order of additions; a
// change of one function is a change of both. In place: a cut that is refused is left changed, one that is taken keeps
// the capacity of its vectors.
// Clock and Work: each loop is one pass over the cut's entries (the walk: and one over the map's top level, a word for
// 4096 columns), inside what the old code does here, so it polls no clock. The cleaning is charged no Work, as before.
bool clean_cut_judged(Cut& c, const std::vector<double>& lb, const std::vector<double>& ub, Index max_nnz) {
  if (!std::isfinite(c.rhs)) return false;
  const size_t sz = c.idx.size();
  Index* const ix = c.idx.data();
  double* const v = c.val.data();
  size_t up = 1;
  while (up < sz && ix[up - 1] < ix[up]) ++up;
  size_t m = sz;
  if (up >= sz) {
    for (size_t k = 0; k < sz; ++k) {
      if (!std::isfinite(v[k])) return false;
    }
  } else {
    thread_local ColumnBits b;
    const size_t nw = lb.size() / 64 + 1;
    if (b.met.size() < nw) {
      b.met.resize(nw, 0), b.twice.resize(nw, 0), b.words.resize(nw / 64 + 1, 0), b.acc.resize(nw * 64);
    }
    bool finite = true, thrice = false;
    size_t done = 0;
    for (; done < sz; ++done) {
      const size_t j = static_cast<size_t>(ix[done]), w = j >> 6;
      const std::uint64_t bit = std::uint64_t{1} << (j & 63);
      if (!std::isfinite(v[done])) {
        finite = false;
        break;
      }
      if (!(b.met[w] & bit)) {
        b.met[w] |= bit, b.words[w >> 6] |= std::uint64_t{1} << (w & 63);
        b.acc[j] = v[done];
      } else if (!(b.twice[w] & bit)) {
        b.twice[w] |= bit;
        b.acc[j] += v[done];
      } else {
        thrice = true;
        break;
      }
    }
    if (!finite || thrice) {
      for (size_t k = 0; k < done; ++k) {
        const size_t w = static_cast<size_t>(ix[k]) >> 6;
        b.met[w] = b.twice[w] = 0, b.words[w >> 6] = 0;
      }
      return finite && clean_cut_ref(c, lb, ub, max_nnz);
    }
    m = 0;
    for (size_t s = 0; s < b.words.size(); ++s) {
      for (std::uint64_t q = b.words[s]; q != 0; q &= q - 1) {
        const size_t w = s * 64 + static_cast<size_t>(std::countr_zero(q));
        for (std::uint64_t t = b.met[w]; t != 0; t &= t - 1) {
          const size_t j = w * 64 + static_cast<size_t>(std::countr_zero(t));
          ix[m] = static_cast<Index>(j), v[m] = b.acc[j], ++m;
        }
        b.met[w] = b.twice[w] = 0;
      }
      b.words[s] = 0;
    }
  }
  // Move fixed variables and exact zeros out.
  double rhs = c.rhs, maxabs = 0.0;
  size_t w = 0;
  for (size_t k = 0; k < m; ++k) {
    const Index j = ix[k];
    const double a = v[k];
    if (a == 0.0) continue;
    if (lb[j] == ub[j]) {
      rhs -= a * lb[j];
      continue;
    }
    maxabs = std::max(maxabs, std::abs(a));
    ix[w] = j, v[w] = a, ++w;
  }
  if (w == 0 || maxabs < 1e-9) return false;
  // Remove coefficients below maxabs * 1e-6, relaxing the rhs (as the reference).
  // near: those just below the threshold, which the reference's test before its sort counts as staying (its threshold is
  // lower by a factor of 1 - 1e-6). That test is made for cuts that come with more than max_nnz entries.
  const double tiny = maxabs * 1e-6, tiny_low = tiny * (1.0 - 1e-6);
  size_t near = 0;
  m = w, w = 0;
  for (size_t k = 0; k < m; ++k) {
    const Index j = ix[k];
    const double a = v[k];
    if (std::abs(a) < tiny) {
      const double bd = a > 0 ? lb[j] : ub[j];
      if (!is_finite(bd)) return false;
      near += std::abs(a) >= tiny_low;
      rhs -= a * bd;
      continue;
    }
    ix[w] = j, v[w] = a, ++w;
  }
  if (static_cast<Index>(sz) > max_nnz && static_cast<Index>(w + near) > max_nnz) return false;
  // Scale by a power of two (exact) so that max |a| is in [0.5, 1).
  int e = 0;
  std::frexp(maxabs, &e);
  const double f = std::ldexp(1.0, -e);
  rhs = std::ldexp(rhs, -e);
  if (!std::isfinite(rhs) || std::abs(rhs) > 1e9) return false;
  // Safety margin against rounding errors in the derivation.
  double sum = std::abs(rhs);
  for (size_t k = 0; k < w; ++k) {
    const double a = v[k] * f;
    v[k] = a;
    const double bd = std::max(std::abs(lb[ix[k]]), std::abs(ub[ix[k]]));
    if (is_finite(bd)) sum += std::abs(a) * std::min(bd, 1e6);
  }
  c.tol = std::ldexp(c.tol, -e);
  c.idx.resize(w), c.val.resize(w);
  c.rhs = rhs + (1e-12 * sum + 1e-10);
  return true;
}

}  // namespace

bool clean_cut(Cut& c, const std::vector<double>& lb, const std::vector<double>& ub, Index max_nnz) {
  if (g_cut_judge == 0) return clean_cut_ref(c, lb, ub, max_nnz);
  if (g_cut_judge == 1) return clean_cut_judged(c, lb, ub, max_nnz);
  const Cut before = c;
  Cut d = c;
  const bool judged = clean_cut_judged(d, lb, ub, max_nnz), taken = clean_cut_ref(c, lb, ub, max_nnz);
  bool same = taken == judged;
  if (same && taken) {
    auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
    same = c.idx == d.idx && c.val.size() == d.val.size() && bits(c.rhs) == bits(d.rhs) && bits(c.tol) == bits(d.tol);
    for (size_t k = 0; same && k < c.val.size(); ++k) same = bits(c.val[k]) == bits(d.val[k]);
  }
  if (!same) {
    std::fprintf(stderr, "MILP_CUT_JUDGE: a cleaned cut of %zu entries differs (taken: %d, judged: %d), rhs %.17g\n",
                 before.idx.size(), taken, judged, before.rhs);
    for (size_t k = 0; k < before.idx.size(); ++k) {
      std::fprintf(stderr, "  %d %.17g\n", static_cast<int>(before.idx[k]), before.val[k]);
    }
    std::abort();
  }
  return taken;
}

bool CutPool::add(Cut c, const double* x) {
  if (!clean_cut(c, p_.col_lb, p_.col_ub, opt_.max_nnz)) return false;
  double norm = 0.0, objpar = 0.0, cnorm = 0.0;
  for (size_t k = 0; k < c.idx.size(); ++k) {
    norm += c.val[k] * c.val[k];
    objpar += c.val[k] * p_.cost[c.idx[k]];
  }
  if (cnorm_ < 0.0) {
    cnorm_ = 0.0;  // once per pool (was recomputed for every candidate: O(n) each)
    for (double v : p_.cost) cnorm_ += v * v;
  }
  cnorm = cnorm_;
  norm = std::sqrt(norm);
  const double viol = c.activity(x) - c.rhs;
  if (viol < opt_.min_violation * std::max(1.0, std::abs(c.rhs)) || norm <= 0.0) return false;
  c.efficacy = viol / norm;
  if (c.efficacy < opt_.min_efficacy) return false;
  objpar = cnorm > 0 ? std::abs(objpar) / (norm * std::sqrt(cnorm)) : 0.0;
  c.score = c.efficacy * (1.0 + 0.1 * objpar);
  c.objpar = objpar;
  Index nint = 0;
  for (Index j : c.idx) nint += p_.is_int[j];
  c.intsupport = static_cast<double>(nint) / static_cast<double>(c.idx.size());
  cuts_.push_back(std::move(c));
  return true;
}

void CutPool::remove(const std::vector<char>& marked) {
  size_t w = 0;
  for (size_t k = 0; k < cuts_.size(); ++k) {
    if (marked[k]) continue;
    if (w != k) cuts_[w] = std::move(cuts_[k]);
    ++w;
  }
  cuts_.resize(w);
}

void CutPool::drop_origin(const char* origin) {
  std::erase_if(cuts_, [&](const Cut& c) { return std::strcmp(c.origin, origin) == 0; });
}

int CutPool::drop_repeats(const char* origin, const char* other, int* of_other, long long* work) {
  if (of_other) *of_other = 0;
  auto of = [](const Cut& c, const char* o) { return std::strcmp(c.origin, o) == 0; };
  std::vector<size_t> mine;
  for (size_t k = 0; k < cuts_.size(); ++k) {
    if (of(cuts_[k], origin)) mine.push_back(k);
  }
  if (mine.empty()) return 0;
  // Per support (the entries are sorted by column): its cuts of `origin`.
  long long w = 0;
  auto support = [&](const Cut& c) {
    std::uint64_t h = 1469598103934665603ULL;
    for (Index j : c.idx) h = (h ^ static_cast<std::uint64_t>(j)) * 1099511628211ULL;
    w += static_cast<long long>(c.idx.size());
    return h;
  };
  std::unordered_map<std::uint64_t, std::vector<size_t>> by_support;
  for (size_t k : mine) by_support[support(cuts_[k])].push_back(k);
  // Whether cut a says all that cut b says: both scaled by b's largest coefficient.
  auto covers = [&](const Cut& a, const Cut& b) {
    if (a.idx != b.idx) return false;
    w += static_cast<long long>(b.idx.size());
    size_t t = 0;
    for (size_t k = 1; k < b.val.size(); ++k) {
      if (std::abs(b.val[k]) > std::abs(b.val[t])) t = k;
    }
    const double f = b.val[t] / a.val[t], big = std::abs(b.val[t]);
    if (!(f > 0.0) || !std::isfinite(f)) return false;
    for (size_t k = 0; k < b.val.size(); ++k) {
      if (std::abs(f * a.val[k] - b.val[k]) > 1e-9 * big) return false;
    }
    return f * a.rhs <= b.rhs + 1e-9 * std::max(big, std::abs(b.rhs));
  };
  std::vector<char> out(cuts_.size(), 0), by_third(cuts_.size(), 0);
  for (size_t k = 0; k < cuts_.size(); ++k) {
    if (of(cuts_[k], origin)) continue;
    const auto it = by_support.find(support(cuts_[k]));
    if (it == by_support.end()) continue;
    for (size_t b : it->second) {
      if (!covers(cuts_[k], cuts_[b])) continue;
      out[b] = 1;
      if (!other || !of(cuts_[k], other)) by_third[b] = 1;
    }
  }
  for (auto& [h, list] : by_support) {
    for (size_t a = 0; a < list.size(); ++a) {
      for (size_t b = a + 1; b < list.size() && !out[list[a]]; ++b) {
        if (!out[list[b]] && covers(cuts_[list[a]], cuts_[list[b]])) out[list[b]] = by_third[list[b]] = 1;
      }
    }
  }
  int dropped = 0;
  size_t keep = 0;
  for (size_t k = 0; k < cuts_.size(); ++k) {
    if (out[k]) {
      ++dropped;
      if (of_other && !by_third[k]) ++*of_other;
      continue;
    }
    if (keep != k) cuts_[keep] = std::move(cuts_[k]);
    ++keep;
  }
  cuts_.resize(keep);
  if (work) *work += w;
  return dropped;
}

namespace {

double norm2(const Cut& c) {
  double s = 0.0;
  for (double v : c.val) s += v * v;
  return std::sqrt(s);
}

}  // namespace

int CutPoolOptions::dense_mode() {
  static const int mode = [] { const char* v = std::getenv("MILP_CUT_DENSE_MODE"); return v ? std::atoi(v) : 6; }();
  return mode;
}

void CutPoolOptions::set_dense(const MipProblem& p, bool root) {
  static const double x = [] { const char* v = std::getenv("MILP_CUT_DENSE"); return v ? std::atof(v) : 8.0; }();
  if (!(x > 0.0) || p.num_rows() == 0) return;
  static const double floor_len = [] { const char* v = std::getenv("MILP_CUT_DENSE_FLOOR"); return v ? std::atof(v) : 10.0; }();
  static const double share = [] { const char* v = std::getenv("MILP_CUT_DENSE_SHARE"); return v ? std::atof(v) : 0.5; }();
  const int mode = dense_mode();
  dense_root = root;
  if ((mode == 1 && root) || (mode == 2 && !root)) return;
  const double avg = static_cast<double>(p.A.index.size()) / static_cast<double>(p.num_rows());
  double len = std::max(floor_len, x * avg);
  if (mode == 5) len = std::max(len, std::sqrt(static_cast<double>(p.num_cols())));
  dense_len = static_cast<Index>(len);
  dense_share = share;
  dense_gomory_only = mode == 3;
}

namespace {

// MILP_CUT_DENSE_DIAG=1: per separator, the long cuts the density rule saw and dropped, root loops and node rounds
// apart; printed at exit.
struct DenseDiag {
  struct Row {
    const char* origin;
    long long seen[2] = {0, 0}, lng[2] = {0, 0}, dropped[2] = {0, 0}, dropped_len[2] = {0, 0};
    double dropped_eff[2] = {0.0, 0.0};  // sum of efficacy / the round's best
  };
  std::mutex mu;
  std::vector<Row> rows;
  Row& row(const char* origin) {
    for (Row& r : rows) {
      if (std::strcmp(r.origin, origin) == 0) return r;
    }
    rows.push_back(Row{origin});
    return rows.back();
  }
  ~DenseDiag() {
    for (const Row& r : rows) {
      for (int k = 0; k < 2; ++k) {
        if (r.seen[k] == 0) continue;
        std::fprintf(stderr, "CUTDENSE %s %-9s seen %lld long %lld dropped %lld avg len %.0f avg rel eff %.2f\n",
                     k ? "root" : "node", r.origin, r.seen[k], r.lng[k], r.dropped[k],
                     r.dropped[k] ? static_cast<double>(r.dropped_len[k]) / static_cast<double>(r.dropped[k]) : 0.0,
                     r.dropped[k] ? r.dropped_eff[k] / static_cast<double>(r.dropped[k]) : 0.0);
      }
    }
  }
};
DenseDiag* dense_diag() {
  static const bool on = std::getenv("MILP_CUT_DENSE_DIAG") != nullptr;
  static DenseDiag d;
  return on ? &d : nullptr;
}

bool tableau_cut(const Cut& c) {
  return std::strcmp(c.origin, "gomory") == 0 || std::strcmp(c.origin, "tmir") == 0 || std::strcmp(c.origin, "zerohalf") == 0 ||
         zh_overlap_cut(c);
}

}  // namespace

void CutPool::remove_if(const std::function<bool(const Cut&)>& out) {
  cuts_.erase(std::remove_if(cuts_.begin(), cuts_.end(), out), cuts_.end());
}

size_t CutPool::remove_repeats(const std::function<bool(const Cut&)>& extra, long long* visits) {
  // Cleaned cuts: sorted by column, without zeros. The candidates by length, side and first column.
  using Key = std::tuple<size_t, double, Index>;
  auto key = [](const Cut& c) { return Key(c.idx.size(), c.rhs, c.idx.empty() ? -1 : c.idx.front()); };
  std::multimap<Key, size_t> rows;
  for (size_t k = 0; k < cuts_.size(); ++k) {
    if (!extra(cuts_[k])) rows.emplace(key(cuts_[k]), k);
  }
  *visits += static_cast<long long>(cuts_.size());
  std::vector<char> gone(cuts_.size(), 0);
  size_t removed = 0;
  for (size_t k = 0; k < cuts_.size(); ++k) {
    const Cut& c = cuts_[k];
    if (!extra(c)) continue;
    const auto same = rows.equal_range(key(c));
    for (auto it = same.first; it != same.second && !gone[k]; ++it) {
      *visits += static_cast<long long>(c.idx.size());
      gone[k] = cuts_[it->second].idx == c.idx && cuts_[it->second].val == c.val;
    }
    if (gone[k]) ++removed;
    else rows.emplace(key(c), k);
  }
  size_t w = 0;
  for (size_t k = 0; k < cuts_.size(); ++k) {
    if (gone[k]) continue;
    if (w != k) cuts_[w] = std::move(cuts_[k]);
    ++w;
  }
  cuts_.resize(w);
  return removed;
}

std::vector<Cut> CutPool::select() {
  double good = -kInf;
  if (opt_.dense_len > 0 && !cuts_.empty()) {
    double max_eff = 0.0;
    for (const Cut& c : cuts_) max_eff = std::max(max_eff, c.efficacy);
    DenseDiag* diag = dense_diag();
    std::unique_lock<std::mutex> lk;
    if (diag) lk = std::unique_lock<std::mutex>(diag->mu);
    const int dk = opt_.dense_root ? 1 : 0;
    size_t w = 0;
    for (size_t k = 0; k < cuts_.size(); ++k) {
      Cut& c = cuts_[k];
      const Index len = static_cast<Index>(c.idx.size());
      DenseDiag::Row* dr = diag ? &diag->row(c.origin) : nullptr;
      if (dr) ++dr->seen[dk];
      if (len > opt_.dense_len && (!opt_.dense_gomory_only || tableau_cut(c))) {
        const double f = std::sqrt(static_cast<double>(opt_.dense_len) / static_cast<double>(len));
        if (dr) ++dr->lng[dk];
        if (c.efficacy * f < opt_.dense_share * max_eff) {
          if (dr) ++dr->dropped[dk], dr->dropped_len[dk] += len, dr->dropped_eff[dk] += c.efficacy / max_eff;
          continue;
        }
        c.score *= f;
        c.efficacy *= f;  // the hybrid score below is built from it
      }
      if (w != k) cuts_[w] = std::move(cuts_[k]);
      ++w;
    }
    cuts_.resize(w);
  }
  if (opt_.hybrid && !cuts_.empty()) {
    double max_eff = 0.0;
    for (const Cut& c : cuts_) max_eff = std::max(max_eff, c.efficacy);
    double best = 0.0;
    for (Cut& c : cuts_) {
      c.score = c.efficacy / max_eff + opt_.obj_weight * c.objpar + opt_.int_weight * c.intsupport;
      best = std::max(best, c.score);
    }
    good = opt_.good_score * best;
  }
  std::sort(cuts_.begin(), cuts_.end(), [](const Cut& a, const Cut& b) { return a.score > b.score; });
  std::vector<Cut> sel;
  std::vector<double> norms;
  // Parallelism |a.b| / (|a| |b|) to the selected cuts, with the dot products accumulated over
  // column occurrence lists of the selected cuts (cost: shared columns only). The lists are
  // contiguous per column: a linked list over one shared array was dominated by cache misses
  // (h80x6320d: ~2/3 of the root cut loop with ~800 candidates of a few hundred nonzeros).
  struct Occ {
    int cut;
    double val;
  };
  std::vector<std::vector<Occ>> col_occ(cuts_.empty() ? 0 : p_.num_cols());
  std::vector<double> dots;
  std::vector<int> touched;
  sstats_ = SelectStats{};
  sstats_.candidates = static_cast<int>(cuts_.size());
  int seen = 0;
  for (Cut& c : cuts_) {
    if (static_cast<int>(sel.size()) >= opt_.max_cuts) {
      sstats_.over_limit = sstats_.candidates - seen;
      break;
    }
    ++seen;
    const double nc = norm2(c);
    for (size_t k = 0; k < c.idx.size(); ++k) {
      const double v = c.val[k];
      for (const Occ& o : col_occ[c.idx[k]]) {
        const int s = o.cut;
        if (dots[s] == 0.0) touched.push_back(s);
        dots[s] += v * o.val;
        if (dots[s] == 0.0) dots[s] = 1e-300;  // keep it marked as touched
      }
    }
    bool ok = true;
    const double maxpar = c.score >= good ? opt_.max_parallelism : opt_.max_parallelism_weak;
    for (int s : touched) {
      ok = ok && std::abs(dots[s]) / (nc * norms[s]) <= maxpar;
      dots[s] = 0.0;
    }
    touched.clear();
    if (!ok) {
      ++sstats_.parallel;
      continue;
    }
    const int id = static_cast<int>(sel.size());
    for (size_t k = 0; k < c.idx.size(); ++k) col_occ[c.idx[k]].push_back({id, c.val[k]});
    sel.push_back(std::move(c));
    norms.push_back(nc);
    dots.push_back(0.0);
  }
  cuts_.clear();
  return sel;
}

}  // namespace milp
