#include "milp/presolve/implied_int.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

namespace milp {

namespace {

// Within rounding error of an integer, for a value that multiplies a column whose values reach `range` in magnitude
// (1 for a side / a_j): a column taken as implied integer is then kept integral by the search, and its true values
// are off an integer by the fraction of its side / a_j plus each ratio's fraction times its column's value, so the
// fraction times the range must stay at 1e-9, far below the integrality tolerance. A fraction of a few ulp of v is
// the division's own round-off (0.3 / 0.1), at the level of evaluating the term at all, and passes at any range.
// A relative 1e-9 accepted 0.16 at 2e8 (z = -196273682.16 or -195527064.16 by an equation with a binary became
// integral, its bounds rounded inward past both values, and the optimum was cut off: wrong since v0.5.0, default
// settings; T-0101), and 5e-4 at 1e6 (x = 999999.9995 y: the search took the objective as integral and closed
// the gap at 1 against 0.9995; T-0109's objint4).
// frac: what v's fraction adds to the distance from an integer (0 for round-off); integral: at most 1e-9.
double frac(double v, double range = 1.0) {
  const double f = std::abs(v - std::round(v));
  return f <= 4.0 * std::numeric_limits<double>::epsilon() * std::abs(v) ? 0.0 : f * std::max(1.0, range);
}
bool integral(double v, double range = 1.0) { return frac(v, range) <= 1e-9; }

// The largest magnitude column j takes (infinite when a bound is).
double col_range(const MipProblem& p, Index j) { return std::max(std::abs(p.col_lb[j]), std::abs(p.col_ub[j])); }

std::atomic<long long> g_calls{0}, g_cols{0}, g_gomory{0}, g_mir{0};  // ImpliedIntCounts

}  // namespace

bool implied_int_off() {
  const char* v = std::getenv("MILP_NO_IMPLINT");
  return v && std::atoi(v) != 0;
}

bool implied_int_quad() {
  const char* v = std::getenv("MILP_IMPLINT_QUAD");
  return !(v && *v) || std::atoi(v) != 0;  // on by default since T-1389
}

std::vector<char> nonlinear_columns(const MipProblem& p) {
  if (!p.nonlinear()) return {};
  std::vector<char> in(static_cast<size_t>(p.num_cols()), 0);
  const auto mark = [&in](Index j) {
    if (j >= 0) in[static_cast<size_t>(j)] = 1;
  };
  for (const QuadRow& q : p.quad_rows) {
    for (const Index j : q.idx) mark(j);
    for (const Index j : q.qi) mark(j);
    for (const Index j : q.qj) mark(j);
    mark(q.epigraph);
  }
  for (const Bilinear& b : p.bilinear) mark(b.w), mark(b.x), mark(b.y);
  return in;
}

ImpliedIntCounts implied_int_counts() {
  constexpr auto r = std::memory_order_relaxed;
  return {g_calls.load(r), g_cols.load(r), g_gomory.load(r), g_mir.load(r)};
}
void count_implied_int_gomory() { g_gomory.fetch_add(1, std::memory_order_relaxed); }
void count_implied_int_mir() { g_mir.fetch_add(1, std::memory_order_relaxed); }

std::vector<char> detect_implied_integers(const MipProblem& p, bool dual, double bound_tol, ImpliedIntStats* stats,
                                          int one_sided, std::vector<double>* fracs) {
  static const bool one_sided_env = [] { const char* v = std::getenv("MILP_IMPLINT_ONESIDED"); return v && *v && *v != '0'; }();
  const bool one = one_sided < 0 ? one_sided_env : one_sided > 0;
  const Index n = p.num_cols(), m = p.num_rows();
  std::vector<char> impl(static_cast<size_t>(n), 0);
  if (fracs) fracs->assign(static_cast<size_t>(n), kInf);
  if (n == 0 || implied_int_off()) return impl;
  dual = dual && !p.quadratic() && p.implications.empty();
  // MILP_IMPLINT_QUAD: the columns whose rows are not all in p.A have no dual rule (empty: every column has it).
  const std::vector<char> outside = dual && implied_int_quad() ? nonlinear_columns(p) : std::vector<char>{};
  const SparseMatrix R = p.A.transpose();  // CSR: row i's entries in R.begin(i) .. R.end(i)
  // intlike: integer, integrally fixed, or implied integer (found so far). dist: a bound on an intlike column's
  // distance from an integer where the rules put it (0 for integers; infinite for an input flag without one).
  std::vector<char> intlike(static_cast<size_t>(n), 0);
  std::vector<double> dist(static_cast<size_t>(n), kInf);
  for (Index j = 0; j < n; ++j) {
    if (p.is_int[j]) {
      intlike[j] = 1, dist[j] = 0.0;
    } else if (p.is_implied_int(j)) {
      intlike[j] = impl[j] = 1, dist[j] = p.implied_frac_of(j);
    } else if (p.col_lb[j] == p.col_ub[j] && integral(p.col_lb[j], std::numeric_limits<double>::infinity())) {
      // Its fraction would be multiplied by the ratios, which are not known here: only an integer up to round-off.
      intlike[j] = 1, dist[j] = 0.0;
    }
  }
  std::vector<Index> nonint(static_cast<size_t>(m), 0);
  for (Index i = 0; i < m; ++i) {
    for (Index k = R.begin(i); k < R.end(i); ++k) nonint[i] += !intlike[R.index[k]];
  }
  // For a row with exactly one non-intlike column j: whether the row makes x_j integral (equation with
  // integral ratios and b / a_j) and whether it allows the dual rule (integral ratios and sides / a_j).
  std::vector<char> row_eq(static_cast<size_t>(m), 0), row_dual(static_cast<size_t>(m), 0);
  std::vector<char> row_done(static_cast<size_t>(m), 0);
  // One-sided rule: the row's ratios are integral and its lower / upper side is an integral multiple of a_j.
  std::vector<char> row_lo(static_cast<size_t>(m), 0), row_hi(static_cast<size_t>(m), 0);
  // row_dist: where the row puts x_j (a side, the others integer-like), a bound on its distance from an integer:
  // the side's fraction, each ratio's fraction times its column's range, and each integral ratio times its
  // column's own distance (an implied integer found before is only near an integer).
  // Kept for every caller: a chain's next link is tested with these (eval_row).
  std::vector<double> row_dist(static_cast<size_t>(m), kInf);
  auto eval_row = [&](Index i) {
    row_done[i] = 1;
    Index j = -1;
    double aj = 0.0;
    for (Index k = R.begin(i); k < R.end(i); ++k) {
      if (!intlike[R.index[k]]) j = R.index[k], aj = R.value[k];
    }
    if (j < 0 || aj == 0.0) return;
    bool ratios = true;
    double d = 0.0;
    for (Index k = R.begin(i); k < R.end(i) && ratios; ++k) {
      const Index c = R.index[k];
      if (c == j) continue;
      // Each term may move x_j off an integer by at most 1e-9: its ratio's fraction times the column's range, plus
      // the integral ratio times the column's own distance (an implied integer found before is only near an
      // integer). The fraction alone was tested: x1 = 0.9999999992 y passed (8e-10), x2 = 2000 x1 + v passed too
      // (ratio 2000 integral) though x2 was 1.6e-6 off an integer, and its bound 3999.9999988 was rounded to 3999,
      // cutting off y = 1 (-1.58 against -1.9; default settings, since v0.5.0; T-0123).
      const double r = R.value[k] / aj, f = frac(r, col_range(p, c));
      const double t = f + (std::round(r) == 0.0 ? 0.0 : std::abs(std::round(r)) * dist[c]);
      ratios = t <= 1e-9;
      d += t;
    }
    if (!ratios) return;
    const double lo = p.row_lb[i], hi = p.row_ub[i];
    const double lo_f = std::isfinite(lo) ? frac(lo / aj) : 0.0, hi_f = std::isfinite(hi) ? frac(hi / aj) : 0.0;
    const bool lo_ok = lo_f <= 1e-9, hi_ok = hi_f <= 1e-9;
    row_eq[i] = lo == hi && std::isfinite(lo) && lo_ok;
    row_dual[i] = lo_ok && hi_ok;
    row_lo[i] = lo_ok, row_hi[i] = hi_ok;
    row_dist[i] = d + std::max(lo_ok ? lo_f : 0.0, hi_ok ? hi_f : 0.0);
  };
  auto bound_ok = [&](double b) { return !std::isfinite(b) || std::abs(b - std::round(b)) <= bound_tol; };
  // Worklist of columns to (re)check: initially every non-intlike column; a column is queued again when
  // one of its rows drops to a single non-intlike column.
  std::vector<Index> work;
  std::vector<char> queued(static_cast<size_t>(n), 0);
  for (Index j = 0; j < n; ++j) {
    if (!intlike[j] && p.A.end(j) > p.A.begin(j)) work.push_back(j), queued[j] = 1;
  }
  Index n_primal = 0, n_dual = 0;
  while (!work.empty()) {
    const Index j = work.back();
    work.pop_back();
    queued[j] = 0;
    if (intlike[j]) continue;
    const bool by_rows = dual && (outside.empty() || !outside[static_cast<size_t>(j)]);
    bool primal = false, dual_ok = by_rows && bound_ok(p.col_lb[j]) && bound_ok(p.col_ub[j]);
    // One-sided: x_j can move down (cost >= 0) to its lower bound or to the first row side that bounds it from
    // below, without worsening the objective and without leaving any row; if that bound is integral and every
    // such side has only integer-like other columns, integral ratios and an integral side / a_j, x_j ends on an
    // integer. The sides that bound it from above put no condition (they may hold other continuous columns).
    // Likewise upwards for cost <= 0. down / up: still possible; stop_*: something ends the move.
    bool down = one && by_rows && p.cost[j] >= 0.0 && bound_ok(p.col_lb[j]);
    bool up = one && by_rows && p.cost[j] <= 0.0 && bound_ok(p.col_ub[j]);
    bool stop_down = std::isfinite(p.col_lb[j]), stop_up = std::isfinite(p.col_ub[j]);
    // Distance bounds of the point each rule puts x_j at: an equation's (the closest), any side or bound
    // (dual), a side bounding it from below or its lower bound (down), likewise upwards.
    auto bound_frac = [](double b) { return std::isfinite(b) ? std::abs(b - std::round(b)) : 0.0; };
    double d_primal = kInf, d_dual = std::max(bound_frac(p.col_lb[j]), bound_frac(p.col_ub[j]));
    double d_down = bound_frac(p.col_lb[j]), d_up = bound_frac(p.col_ub[j]);
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const Index i = p.A.index[k];
      const double a = p.A.value[k];
      if (a == 0.0) continue;
      const bool flo = std::isfinite(p.row_lb[i]), fhi = std::isfinite(p.row_ub[i]);
      if (!flo && !fhi) continue;  // free row
      // The side that bounds x_j from below: the row's lower side for a > 0, its upper side for a < 0.
      const bool below = a > 0.0 ? flo : fhi, above = a > 0.0 ? fhi : flo;
      stop_down = stop_down || below;
      stop_up = stop_up || above;
      if (nonint[i] != 1) {
        dual_ok = false;
        down = down && !below;
        up = up && !above;
        continue;
      }
      if (!row_done[i]) eval_row(i);
      primal = primal || row_eq[i];
      dual_ok = dual_ok && row_dual[i];
      if (below) down = down && (a > 0.0 ? row_lo[i] : row_hi[i]);
      if (above) up = up && (a > 0.0 ? row_hi[i] : row_lo[i]);
      if (row_eq[i]) d_primal = std::min(d_primal, row_dist[i]);
      d_dual = std::max(d_dual, row_dist[i]);
      if (below) d_down = std::max(d_down, row_dist[i]);
      if (above) d_up = std::max(d_up, row_dist[i]);
    }
    const bool one_ok = (down && stop_down) || (up && stop_up);
    if (!primal && !dual_ok && !one_ok) continue;
    intlike[j] = impl[j] = 1;
    if (primal) {
      dist[j] = d_primal;
    } else {
      dist[j] = std::min({dual_ok ? d_dual : kInf, down && stop_down ? d_down : kInf, up && stop_up ? d_up : kInf});
    }
    ++(primal ? n_primal : n_dual);
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const Index i = p.A.index[k];
      if (--nonint[i] != 1) continue;
      for (Index q = R.begin(i); q < R.end(i); ++q) {
        const Index c = R.index[q];
        if (!intlike[c] && !queued[c]) work.push_back(c), queued[c] = 1;
      }
    }
  }
  if (stats) stats->primal += n_primal, stats->dual += n_dual;
  if (fracs) {
    for (Index j = 0; j < n; ++j) {
      if (intlike[j]) (*fracs)[j] = dist[j];
    }
  }
  if (const auto found = std::count(impl.begin(), impl.end(), char{1}); found > 0) {
    g_calls.fetch_add(1, std::memory_order_relaxed);
    g_cols.fetch_add(static_cast<long long>(found), std::memory_order_relaxed);
  }
  return impl;
}

Index mark_implied_integers(MipProblem& p, bool dual, ImpliedIntStats* stats, double max_frac, double row_tol) {
  std::vector<double> fracs;
  std::vector<char> impl = detect_implied_integers(p, dual, 1e-6, stats, -1, &fracs);
  const Index n = p.num_cols();
  for (Index j = 0; j < n; ++j) {
    // Each term of the row that puts x_j is limited to 1e-9, their sum is not: 2500 ratios 1 - 9.9e-13 of
    // integers up to 1000 put x_j up to 2.5e-6 off an integer, and its lower bound -1.9e-6 (x_j = S - 1.9e6 -
    // 9.9e-13 S at S = 1.9e6) was rounded to 0, cutting off the optimum (1 against -1.9e-6; default settings,
    // since v0.5.0; T-0138). Such a column is not integral within the tolerances the search keeps for it: not
    // flagged. The columns detected after it through its row carry its distance (an integral ratio times it) or
    // only a term that is itself at most 1e-9, so they pass or fail on their own. Input flags stay.
    if (impl[j] && fracs[j] > max_frac && !p.is_implied_int(j)) {
      impl[j] = 0;
      if (stats) ++stats->far;
    }
  }
  // The distance is measured in x_j, and the rows multiply it (row_tol; T-0375). A flagged column's bounds are
  // rounded below, which moves the optimum's x_j by up to its distance onto the integer, and each of its rows by
  // |a_ij| times that. x18 = 0.99999999933 y14 + w15 (an equation, all of it times 6.2e5) was flagged at distance
  // 6.65e-10, its bounds [0.9999999993, 1.9999999994] were rounded to [1, 2], and the optimum's y14 = 1, w15 = 0
  // then missed the equation by 4.1e-4: -13.95 for -16.94 (scaled_near_parallel 3990001 #8140; also 1590006 #190
  // and 3800003 #10841; default settings, since v0.16.1 or earlier). A row moves by at most the sum of |a_ij| times
  // the distances of its flagged columns, all of them put on their integers at once; a flag with a nonzero distance
  // in a row where that sum exceeds row_tol is dropped. The column is then continuous for the search (bounds kept,
  // not an integer for the cuts). The columns detected through it pass or fail on their own, as above. Input flags
  // (a restart's presolve) are read again too: their rows may have changed.
  if (row_tol < kInf) {
    std::vector<double> moved(static_cast<size_t>(p.num_rows()), 0.0);
    for (Index j = 0; j < n; ++j) {
      if (!impl[j] || fracs[j] == 0.0) continue;
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
        if (p.A.value[k] != 0.0) moved[p.A.index[k]] += std::abs(p.A.value[k]) * fracs[j];
      }
    }
    for (Index j = 0; j < n; ++j) {
      if (!impl[j] || fracs[j] == 0.0) continue;
      bool ok = true;
      for (Index k = p.A.begin(j); k < p.A.end(j) && ok; ++k) ok = p.A.value[k] == 0.0 || moved[p.A.index[k]] <= row_tol;
      if (ok) continue;
      impl[j] = 0;
      if (stats) ++stats->row_far;
    }
  }
  Index cnt = 0;
  for (Index j = 0; j < n; ++j) {
    if (!impl[j]) continue;
    double l = p.col_lb[j], u = p.col_ub[j];
    if (std::isfinite(l)) l = std::ceil(l - 1e-6);
    if (std::isfinite(u)) u = std::floor(u + 1e-6);
    if (l > u) {
      impl[j] = 0;  // no integral value: the problem is infeasible; leave it to the search
      continue;
    }
    p.col_lb[j] = l;
    p.col_ub[j] = u;
    ++cnt;
  }
  p.implied_int = cnt > 0 ? std::move(impl) : std::vector<char>{};
  p.implied_frac = cnt > 0 ? std::move(fracs) : std::vector<double>{};
  return cnt;
}

}  // namespace milp
