#include "milp/cuts/cut.hpp"
#include "milp/core/heap_count.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <tuple>
#include <unordered_map>

#include "milp/core/interrupt.hpp"
#include "milp/search/propagation.hpp"

namespace milp {

namespace {

bool is_binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }

// The switches' test overrides (-1: the environment).
std::atomic<int> g_tmir_dropval_override{-1}, g_implbd_margin_override{-1}, g_tmir_exact_override{-1},
    g_gmi_reagg_override{-1};

int gmi_reagg_value(int v) { return v == 1 || v == 3 ? v : 0; }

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

void CutData::build(const MipProblem& p) {
  const Index n = p.num_cols();
  vlb.assign(n, {});
  vub.assign(n, {});
  row_vb.assign(n, 0);
  num_implied_vbs = 0;
  num_huge_derived = 0;
  if (const char* v = std::getenv("MILP_NO_IMPLIED_VB")) implied_vbs = !(*v && *v != '0');
  if (const char* v = std::getenv("MILP_NO_PROBE_VB")) probe_vbs = !(*v && *v != '0');
  const SparseMatrix rows = p.A.transpose();
  for (Index i = 0; i < p.num_rows(); ++i) {
    if (rows.end(i) - rows.begin(i) != 2) continue;
    Index j = rows.index[rows.begin(i)], k = rows.index[rows.begin(i) + 1];
    double a = rows.value[rows.begin(i)], c = rows.value[rows.begin(i) + 1];
    if (p.is_int[j]) std::swap(j, k), std::swap(a, c);
    // Need j continuous, k integer and not fixed.
    if (p.is_int[j] || !p.is_int[k] || p.col_lb[k] == p.col_ub[k]) continue;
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

void CutData::probe(const MipProblem& p, const double* x, long long work_limit, const std::function<bool()>& stop) {
  probed = true;
  const Index n = p.num_cols();
  auto binary = [&](Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; };
  std::vector<Index> order;
  for (Index j = 0; j < n; ++j) {
    if (binary(j)) order.push_back(j);
  }
  if (order.empty()) return;
  if (x) {
    // Fractional binaries first (most fractional first), then the others in index order.
    std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) {
      const double fa = std::min(x[a], 1.0 - x[a]), fb = std::min(x[b], 1.0 - x[b]);
      return (fa > 1e-6 ? fa : 0.0) > (fb > 1e-6 ? fb : 0.0);
    });
  }
  constexpr size_t kMaxImps = 500000, kMaxPairs = 4000000;
  const long long nnz = static_cast<long long>(p.A.index.size());
  long long budget = work_limit;
  DomainPropagator prop(p);
  prop.work_limit = std::max<long long>(2 * nnz, 100000);  // per probe
  prop.continuous = true;  // e.g. time windows: a chain of arcs implies other arcs through the times
  prop.robust = prop_robust_enabled();
  std::vector<double> lb = p.col_lb, ub = p.col_ub;
  std::vector<double> l0(n), u0(n), l1(n), u1(n);  // bounds after y = 0 / 1, valid where st == y
  std::vector<Index> st0(n, -1), st1(n, -1), t0, t1, seed(1);
  std::vector<uint64_t> pairs;
  size_t probes = 0;
  for (Index y : order) {
    if (budget <= 0 || pairs.size() >= kMaxPairs) break;
    // The results so far are valid; an interrupted solve stops soon (cflp_hard_1: ~1.4 s of probing).
    if ((++probes & 63) == 0 && (interrupted() || (stop && stop()))) break;
    bool ok[2];
    for (int v = 0; v < 2; ++v) {
      std::vector<Index>& t = v ? t1 : t0;
      t.clear();
      seed[0] = y;
      lb[y] = ub[y] = v;
      ok[v] = prop.propagate(lb, ub, seed, t);
      budget -= prop.last_work + 1;
      std::vector<double>& l = v ? l1 : l0;
      std::vector<double>& u = v ? u1 : u0;
      std::vector<Index>& st = v ? st1 : st0;
      for (Index j : t) l[j] = lb[j], u[j] = ub[j], st[j] = y;
      for (Index j : t) lb[j] = p.col_lb[j], ub[j] = p.col_ub[j];
      lb[y] = 0.0, ub[y] = 1.0;
    }
    if (!ok[0] || !ok[1]) continue;  // y is fixed (left to presolve)
    for (int side = 0; side < 2; ++side) {
      for (Index j : side ? t1 : t0) {
        if (j == y || (side == 1 && st0[j] == y)) continue;  // each column once
        const double lo = p.col_lb[j], hi = p.col_ub[j];
        const double c0u = st0[j] == y ? u0[j] : hi, c1u = st1[j] == y ? u1[j] : hi;
        const double c0l = st0[j] == y ? l0[j] : lo, c1l = st1[j] == y ? l1[j] : lo;
        if (binary(j)) {
          // y = v implies x_j = w: literals (y = v) and (x_j = 1 - w) conflict.
          for (int v = 0; v < 2; ++v) {
            const double cu = v ? c1u : c0u, cl = v ? c1l : c0l;
            if (cu > 0.5 && cl < 0.5) continue;
            const uint64_t a = static_cast<uint64_t>(v ? 2 * y : 2 * y + 1);
            const uint64_t b = static_cast<uint64_t>(cu < 0.5 ? 2 * j : 2 * j + 1);
            pairs.push_back(std::min(a, b) << 32 | std::max(a, b));
          }
          continue;
        }
        if (!p.is_int[j]) {
          // Continuous: a variable bound for the c-MIR / flow cover bound substitution (the propagated
          // bounds keep the propagator's feasibility slack, so they are valid but slightly weak).
          if (!probe_vbs) continue;
          if (is_finite(c0u) && is_finite(c1u) && std::min(c0u, c1u) < hi - 1e-6 * (1.0 + std::abs(hi))) {
            add_vb(j, VarBound{y, c1u - c0u, c0u}, true);
          }
          if (is_finite(c0l) && is_finite(c1l) && std::max(c0l, c1l) > lo + 1e-6 * (1.0 + std::abs(lo))) {
            add_vb(j, VarBound{y, c1l - c0l, c0l}, false);
          }
          continue;
        }
        if (probe_imps.size() >= kMaxImps) continue;
        if (is_finite(c0u) && is_finite(c1u) && std::min(c0u, c1u) < hi - 1e-6) {
          if (derived_ok(c0u, c1u)) probe_imps.push_back({j, y, c0u, c1u, true});
          else ++num_huge_derived;
        }
        if (is_finite(c0l) && is_finite(c1l) && std::max(c0l, c1l) > lo + 1e-6) {
          if (derived_ok(c0l, c1l)) probe_imps.push_back({j, y, c0l, c1l, false});
          else ++num_huge_derived;
        }
      }
    }
  }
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

bool clean_cut(Cut& c, const std::vector<double>& lb, const std::vector<double>& ub, Index max_nnz) {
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
