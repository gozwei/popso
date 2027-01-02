#include "milp/qp/qp_presolve.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <utility>

#include "milp/lp/exact_dot.hpp"
#include "milp/qp/qp.hpp"

namespace milp {

namespace {

constexpr double kFeasTol = 1e-6;      // infeasibility proofs (relative to 1 + |bound|)
constexpr double kRedundantTol = 1e-10;  // a row side is dropped if the activity bound reaches it this closely
constexpr int kMaxRounds = 25;

double tol_of(double v) { return kFeasTol * (1.0 + std::abs(v)); }

// MILP_QP_PRESOLVE_ROWS (the header):
constexpr double kRedundantShare = 0.25;  // a side is dropped if the activity bound misses it by this share of the tolerance
constexpr double kSideDrift = 1e-9;       // a shifted side further than this from its exact value takes that value

// A row's side or activity as hi + lo; hi is the plain running sum, bit for bit.
struct Sum {
  double hi = 0.0, lo = 0.0;
  void add(double a, double v) { exact::dot2_add(hi, lo, a, v); }
  double value() const { return hi + lo; }
};
double operator-(const Sum& a, const Sum& b) {
  const double s = a.hi - b.hi;
  return s + (exact::two_sum_err(a.hi, -b.hi, s) + (a.lo - b.lo));
}
double ulp4(double v) {
  v = std::abs(v);
  return 4.0 * (std::nextafter(v, kInf) - v);
}
// The miss of a row or bound that counts as none: the feasibility tolerance and, for a point rounded to doubles, 4 ulp of
// the row's largest term.
double row_tol(double largest_term) { return kFeasTol + ulp4(largest_term); }

std::atomic<long long> g_problems{0}, g_decisions{0}, g_given_up{0};

// QpPresolver::identity: r, built from p, is p: by the presolve's counts, and by the data (an explicit zero of A that
// the reduced problem leaves out, or anything of p that it does not carry, makes it another problem).
bool same_problem(const MipProblem& p, const MipProblem& r, const QpPresolveStats& s) {
  if (s.fixed_cols || s.empty_cols || s.dual_fixed || s.empty_rows || s.singleton_rows || s.redundant_rows ||
      s.bound_changes || s.sides_dropped) {
    return false;
  }
  const auto same_matrix = [](const SparseMatrix& a, const SparseMatrix& b) {
    return a.num_major == b.num_major && a.num_minor == b.num_minor && a.start == b.start && a.index == b.index &&
           a.value == b.value;
  };
  return r.num_cols() == p.num_cols() && r.num_rows() == p.num_rows() && r.cost == p.cost && r.col_lb == p.col_lb &&
         r.col_ub == p.col_ub && r.row_lb == p.row_lb && r.row_ub == p.row_ub && r.is_int == p.is_int &&
         r.offset == p.offset && same_matrix(r.A, p.A) && same_matrix(r.Q, p.Q) &&
         std::none_of(p.implied_int.begin(), p.implied_int.end(), [](char v) { return v != 0; }) &&
         p.implied_frac.empty() && p.quad_rows.empty() && p.bilinear.empty() && p.lifted_rows.empty() &&
         p.implications.empty() && !p.exact_products;
}

}  // namespace

bool qp_presolve_rows_enabled() {
  const char* v = std::getenv("MILP_QP_PRESOLVE_ROWS");
  return !(v && *v == '0');
}

QpPresolveRowCounts qp_presolve_row_counts() { return {g_problems.load(), g_decisions.load(), g_given_up.load()}; }

QpPresolveStatus QpPresolver::run(const MipProblem& p, const Logger& log) {
  orig_ = p;
  const Index n = p.num_cols(), m = p.num_rows();
  stats_ = QpPresolveStats();
  identity_ = false;
  stats_.rows_before = m;
  stats_.cols_before = n;
  std::vector<double> lb = p.col_lb, ub = p.col_ub, c = p.cost, rlo = p.row_lb, rhi = p.row_ub;
  double offset = p.offset;
  const bool has_int = std::any_of(p.is_int.begin(), p.is_int.end(), [](char v) { return v != 0; });

  // Column- and row-wise copies of A; Hessian: diagonal and symmetric adjacency.
  std::vector<std::vector<std::pair<Index, double>>> col_a(static_cast<size_t>(n)), row_a(static_cast<size_t>(m));
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (p.A.value[k] == 0.0) continue;
      col_a[j].emplace_back(p.A.index[k], p.A.value[k]);
      row_a[p.A.index[k]].emplace_back(j, p.A.value[k]);
    }
  }
  std::vector<double> qdiag(static_cast<size_t>(n), 0.0);
  std::vector<std::vector<std::pair<Index, double>>> qadj(static_cast<size_t>(n));
  for (Index j = 0; j < p.Q.num_major; ++j) {
    for (Index k = p.Q.begin(j); k < p.Q.end(j); ++k) {
      const Index i = p.Q.index[k];
      const double v = p.Q.value[k];
      if (v == 0.0) continue;
      if (i == j) {
        qdiag[j] += v;
      } else {
        qadj[j].emplace_back(i, v);
        qadj[i].emplace_back(j, v);
      }
    }
  }
  std::vector<Index> row_len(static_cast<size_t>(m), 0), col_len(static_cast<size_t>(n), 0), q_len(static_cast<size_t>(n), 0);
  for (Index j = 0; j < n; ++j) {
    col_len[j] = static_cast<Index>(col_a[j].size());
    q_len[j] = static_cast<Index>(qadj[j].size());
  }
  for (Index i = 0; i < m; ++i) row_len[i] = static_cast<Index>(row_a[i].size());
  col_removed_.assign(static_cast<size_t>(n), 0);
  std::vector<char> row_removed(static_cast<size_t>(m), 0);
  fixed_val_.assign(static_cast<size_t>(n), 0.0);
  lb_row_.assign(static_cast<size_t>(n), -1);
  ub_row_.assign(static_cast<size_t>(n), -1);
  singletons_.clear();
  bool infeasible = false;

  // MILP_QP_PRESOLVE_ROWS. Nobody looks at a dropped row again, so it has to hold, within row_tol in its own units, at
  // whatever point the rest of the solve returns. Kept for that: the rows' sides in double-double (slo, shi) and their
  // largest fixed term; the values of a column that every row and bound on it accepts within its tolerance (wide); the
  // column bounds that dropped redundant sides rely on, loosened by a share of those rows' tolerance (held). lb / ub stay
  // the bounds without a tolerance; where they cross, resolve() takes a value in both ranges, checked exactly in the rows
  // of one entry. And for the proofs of infeasibility, how far a column's bound or fixed
  // value may be from the exact one by rounding (err), and what that is in each row over its fixed columns (row_err). All
  // other arithmetic is that of the switch off: with no decision `changed` the reduced problem is the same, bit for bit.
  const bool own = qp_presolve_rows_enabled();
  bool undecided = false, no_exact_point = false;
  long long changed = 0;
  std::vector<Sum> slo, shi;
  std::vector<double> largest, wide_lo, wide_hi, held_lo, held_hi, err, row_err;
  if (own) {
    err.assign(static_cast<size_t>(n), 0.0), row_err.assign(static_cast<size_t>(m), 0.0);
    slo.resize(static_cast<size_t>(m)), shi.resize(static_cast<size_t>(m)), largest.assign(static_cast<size_t>(m), 0.0);
    for (Index i = 0; i < m; ++i) slo[i].hi = rlo[i], shi[i].hi = rhi[i];
    wide_lo = lb, wide_hi = ub;
    for (Index j = 0; j < n; ++j) {
      if (p.is_int[j]) continue;
      if (is_finite(lb[j])) wide_lo[j] -= row_tol(lb[j]);
      if (is_finite(ub[j])) wide_hi[j] += row_tol(ub[j]);
    }
    held_lo.assign(static_cast<size_t>(n), -kInf), held_hi.assign(static_cast<size_t>(n), kInf);
  }
  // The side of row i after a fixed column took a v from it.
  auto shift_exact = [&](double& side, Sum& s, double a, double v) {
    s.add(-a, v);
    if (!is_finite(s.value())) undecided = true;  // an overflow
    else if (std::abs(side - s.value()) > kSideDrift) side = s.value(), ++changed;
  };
  // Row i has only the integer column j left, with the coefficient a: the last integer k towards the side at which a k
  // passes it by at most tol + 4 ulp of the largest term. False: none found (a quotient too large for a double's integers).
  auto last_integer = [&](Index i, double a, bool upper, double tol, double* k) {
    const Sum& s = upper ? shi[i] : slo[i];
    const double q = s.value() / a, reach = (tol + ulp4(std::max(largest[i], std::abs(s.value())))) / std::abs(a);
    const double dir = upper == (a > 0.0) ? -1.0 : 1.0;  // from beyond the side back to it
    const double first = dir < 0.0 ? std::floor(q + reach) + 1.0 : std::ceil(q - reach) - 1.0;
    if (!(std::abs(first) < 1e15)) return false;
    for (int t = 0; t < 4; ++t) {
      *k = first + dir * t;
      Sum act;
      act.add(a, *k);
      if ((upper ? act - s : s - act) <= tol + ulp4(std::max(largest[i], std::abs(act.hi)))) return true;
    }
    return false;
  };
  // ... the bounds l, u of column j that replace the row, j integer or not. False: the row stays.
  auto own_bounds = [&](Index i, Index j, double a, double& l, double& u) {
    double wl = -kInf, wu = kInf;
    for (const bool upper : {false, true}) {
      const double side = upper ? rhi[i] : rlo[i];
      if (!is_finite(side)) continue;
      const bool is_ub = upper == (a > 0.0);
      double& b = is_ub ? u : l;
      double& w = is_ub ? wu : wl;
      if (!is_finite(side / a)) return false;
      if (p.is_int[j]) {
        // 1e-6 in the column's units as before, but no more than the row's tolerance.
        const double off = row_err[i] + std::abs(side - (upper ? shi[i] : slo[i]).value());
        double v = 0.0;
        if (off > std::min(1.0, std::abs(a)) * kFeasTol) return false;
        if (!last_integer(i, a, upper, std::min(1.0, std::abs(a)) * kFeasTol, &v)) return false;
        w = v;
        if (std::abs(a) < 1.0 && !last_integer(i, a, upper, kFeasTol, &w)) return false;
        if (is_ub ? std::min(v, ub[j]) != std::min(b, ub[j]) : std::max(v, lb[j]) != std::max(b, lb[j])) ++changed;
        b = v;
      } else {
        const double t = row_tol(std::max(largest[i], std::abs(side))) / std::abs(a);
        w = is_ub ? b + t : b - t;
        // The quotient's own rounding, exactly. That of a row that tightens nothing does not count.
        Sum rest = upper ? shi[i] : slo[i];
        rest.add(-a, b);
        if (is_ub ? b < ub[j] || w < wide_hi[j] : b > lb[j] || w > wide_lo[j])
          err[j] = std::max(err[j], (row_err[i] + std::abs(rest.value())) / std::abs(a));
      }
    }
    wide_lo[j] = std::max(wide_lo[j], wl), wide_hi[j] = std::min(wide_hi[j], wu);
    return true;
  };
  // Whether column j at v meets its own bounds and every row of one entry on it, dropped or not, within the tolerance:
  // exact sums. (A dropped row keeps its sides and its length of 1.)
  auto accepted = [&](Index j, double v) {
    const double t = p.is_int[j] ? 0.0 : row_tol(v);
    if (p.col_lb[j] - v > t || v - p.col_ub[j] > t) return false;
    for (const auto& [i, a] : col_a[j]) {
      if (row_len[i] != 1) continue;
      Sum act;
      act.add(a, v);
      const double tol = row_tol(std::max(largest[i], std::abs(act.hi)));
      if (is_finite(rlo[i]) && !(slo[i] - act <= tol)) return false;
      if (is_finite(rhi[i]) && !(act - shi[i] <= tol)) return false;
    }
    return true;
  };
  // No value or row holds, and the miss is no proof by itself. Where the rule without the switch says infeasible (old_says)
  // and no point meets the rows exactly, that answer is true and stays; else undecided.
  auto give_up = [&](bool old_says) { (old_says && no_exact_point ? infeasible : undecided) = true; };
  // lb_j > ub_j: gives the column one value (true), or the problem is infeasible (old_says: the rule without the switch
  // says so) or undecided.
  auto resolve = [&](Index j, bool old_says) {
    // What the column's other rows of one entry allow counts as well, or the value chosen here could miss them.
    const long long counted = changed;
    for (const auto& [i, a] : col_a[j]) {
      if (row_removed[i] || row_len[i] != 1) continue;
      double l = a > 0.0 ? rlo[i] / a : rhi[i] / a, u = a > 0.0 ? rhi[i] / a : rlo[i] / a;
      own_bounds(i, j, a, l, u);
    }
    changed = counted;
    if (wide_lo[j] - wide_hi[j] > 2.0 * err[j] + ulp4(std::max(std::abs(wide_lo[j]), std::abs(wide_hi[j])))) {
      infeasible = true;
      if (!old_says) ++changed;
      return false;
    }
    // Until the first such place no value was taken beyond a bound, so err is rounding alone and more than that is a proof;
    // so are integer bounds that cross, which were rounded outwards.
    if (p.is_int[j] || lb[j] - ub[j] > 2.0 * err[j]) no_exact_point = true;
    double lo = std::max(wide_lo[j], held_lo[j]), hi = std::min(wide_hi[j], held_hi[j]);
    double mid = 0.5 * (lb[j] + ub[j]);
    if (p.is_int[j]) lo = std::ceil(lo), hi = std::floor(hi), mid = std::round(mid);
    if (lo <= hi) {
      // The edges of the range are rounded, and where it is a few ulp wide a value on one can miss its row: the first of
      // these that the rows accept exactly.
      const double in = p.is_int[j] ? 0.0 : std::min(0.5 * (hi - lo), ulp4(mid));
      for (const double v : {std::clamp(mid, lo, hi), std::clamp(mid, lo + in, std::max(lo + in, hi - in)),
                             p.is_int[j] ? lo : 0.5 * (lo + hi)}) {
        if (!accepted(j, v)) continue;
        ++changed;
        if (!p.is_int[j]) err[j] += lb[j] - ub[j];
        lb[j] = ub[j] = v;
        return true;
      }
    }
    give_up(old_says);
    return false;
  };
  // A side of row i that the activity bound, with terms up to `term`, reaches but for `miss`: whether it can be dropped.
  // From then on the columns behind it are held: each to its bound and an equal share of what is left of half the tolerance.
  auto drop_side = [&](Index i, bool upper, double miss, double term) {
    const double tol = row_tol(term);
    if (!(miss <= std::min(kRedundantShare * tol, kRedundantTol * (1.0 + std::abs(upper ? rhi[i] : rlo[i]))))) {
      ++changed;
      return false;
    }
    const double share = (0.5 * tol - miss) / static_cast<double>(row_len[i]);
    for (const auto& [j, a] : row_a[i]) {
      if (col_removed_[j]) continue;
      if (upper == (a > 0.0)) held_hi[j] = std::min(held_hi[j], ub[j] + share / std::abs(a));
      else held_lo[j] = std::max(held_lo[j], lb[j] - share / std::abs(a));
    }
    return true;
  };

  auto fix_col = [&](Index j, double v) {
    offset += c[j] * v + 0.5 * qdiag[j] * v * v;
    for (const auto& [k, q] : qadj[j]) {
      if (col_removed_[k]) continue;
      c[k] += q * v;
      --q_len[k];
    }
    for (const auto& [i, a] : col_a[j]) {
      if (row_removed[i]) continue;
      const bool lo = is_finite(rlo[i]), hi = is_finite(rhi[i]);
      if (lo) rlo[i] -= a * v;
      if (hi) rhi[i] -= a * v;
      if (own) {
        largest[i] = std::max(largest[i], std::abs(a * v));
        row_err[i] += std::abs(a) * err[j];
        if (lo) shift_exact(rlo[i], slo[i], a, v);
        if (hi) shift_exact(rhi[i], shi[i], a, v);
      }
      --row_len[i];
    }
    col_removed_[j] = 1;
    fixed_val_[j] = v;
    lb[j] = ub[j] = v;
  };
  auto remove_row = [&](Index i) {
    row_removed[i] = 1;
    for (const auto& [j, a] : row_a[i])
      if (!col_removed_[j]) --col_len[j];
  };
  // f(v) = c v + 1/2 q v^2 of a column on its own.
  auto f1 = [](double cj, double q, double v) { return cj * v + 0.5 * q * v * v; };

  long long changes = 1;
  for (int round = 0; round < kMaxRounds && changes > 0 && !infeasible && !undecided; ++round) {
    changes = 0;
    ++stats_.rounds;
    // Columns: fixed, empty, dual fixing.
    for (Index j = 0; j < n && !infeasible && !undecided; ++j) {
      if (col_removed_[j]) continue;
      if (lb[j] > ub[j]) {
        const bool apart = lb[j] > ub[j] + tol_of(ub[j]);
        if (own) {
          if (!resolve(j, apart)) break;
        } else {
          if (apart) {
            infeasible = true;
            break;
          }
          lb[j] = ub[j] = p.is_int[j] ? std::round(0.5 * (lb[j] + ub[j])) : 0.5 * (lb[j] + ub[j]);
        }
      }
      if (lb[j] == ub[j]) {
        fix_col(j, lb[j]);
        ++stats_.fixed_cols, ++changes;
        continue;
      }
      if (col_len[j] == 0 && q_len[j] == 0 && qdiag[j] >= 0.0) {  // (a concave term is reported later)
        const double q = qdiag[j];
        double v = 0.0;
        if (q > 0.0) {
          v = std::clamp(-c[j] / q, lb[j], ub[j]);
          if (p.is_int[j]) {
            const double a = std::max(lb[j], std::floor(v)), b = std::min(ub[j], std::ceil(v));
            v = f1(c[j], q, a) <= f1(c[j], q, b) ? a : b;
          }
        } else if (c[j] > 0.0) {
          v = lb[j];
        } else if (c[j] < 0.0) {
          v = ub[j];
        } else {
          v = std::clamp(0.0, lb[j], ub[j]);
        }
        if (!is_finite(v)) continue;  // unbounded along this column if feasible: left to the solver
        fix_col(j, v);
        ++stats_.empty_cols, ++changes;
        continue;
      }
      if (q_len[j] == 0 && qdiag[j] == 0.0 && col_len[j] > 0) {
        // Locks: rows that a decrease (increase) of x_j could violate.
        int down = 0, up = 0;
        for (const auto& [i, a] : col_a[j]) {
          if (row_removed[i]) continue;
          const bool lo = is_finite(rlo[i]), hi = is_finite(rhi[i]);
          if (a > 0.0) down += lo, up += hi;
          else down += hi, up += lo;
        }
        double v = std::numeric_limits<double>::quiet_NaN();
        if (c[j] >= 0.0 && down == 0 && is_finite(lb[j])) v = lb[j];
        else if (c[j] <= 0.0 && up == 0 && is_finite(ub[j])) v = ub[j];
        if (std::isnan(v)) continue;
        fix_col(j, v);
        ++stats_.dual_fixed, ++changes;
      }
    }
    if (infeasible || undecided) break;
    // Rows: empty, free, singleton, activity.
    for (Index i = 0; i < m && !infeasible && !undecided; ++i) {
      if (row_removed[i]) continue;
      if (row_len[i] == 0) {
        bool missed = rlo[i] > tol_of(rlo[i]) || rhi[i] < -tol_of(rhi[i]);
        if (own) {
          const bool old_says = missed;
          const double miss = std::max(is_finite(rlo[i]) ? slo[i].value() : 0.0, is_finite(rhi[i]) ? -shi[i].value() : 0.0);
          missed = miss > row_tol(largest[i]);
          if (missed != old_says) ++changed;
          if (missed && !(miss > row_tol(largest[i]) + 2.0 * row_err[i])) {
            give_up(old_says);
            break;
          }
        }
        if (missed) {
          infeasible = true;
          break;
        }
        remove_row(i);
        ++stats_.empty_rows, ++changes;
        continue;
      }
      if (!is_finite(rlo[i]) && !is_finite(rhi[i])) {
        remove_row(i);
        ++stats_.redundant_rows, ++changes;
        continue;
      }
      if (row_len[i] == 1) {
        Index j = -1;
        double a = 0.0;
        for (const auto& [k, v] : row_a[i]) {
          if (!col_removed_[k]) {
            j = k, a = v;
            break;
          }
        }
        // Infinite row bounds divide into infinite column bounds of the right sign.
        double l = a > 0.0 ? rlo[i] / a : rhi[i] / a, u = a > 0.0 ? rhi[i] / a : rlo[i] / a;
        if (p.is_int[j]) {
          if (is_finite(l)) l = std::ceil(l - kFeasTol);
          if (is_finite(u)) u = std::floor(u + kFeasTol);
        }
        if (own && !own_bounds(i, j, a, l, u)) {
          ++changed;
          continue;
        }
        if (l > lb[j]) lb[j] = l, lb_row_[j] = i;
        if (u < ub[j]) ub[j] = u, ub_row_[j] = i;
        const bool apart = lb[j] > ub[j] + tol_of(ub[j]);
        if (own) {
          if (lb[j] > ub[j] && !resolve(j, apart)) break;
        } else if (apart) {
          infeasible = true;
          break;
        }
        singletons_.push_back({i, j, a});
        remove_row(i);
        ++stats_.singleton_rows, ++changes;
        continue;
      }
      // Activity bounds over the current column bounds (counting infinite contributions).
      double amin = 0.0, amax = 0.0;
      int nmin = 0, nmax = 0;
      for (const auto& [j, a] : row_a[i]) {
        if (col_removed_[j]) continue;
        const double lo = a > 0.0 ? lb[j] : ub[j], hi = a > 0.0 ? ub[j] : lb[j];
        if (is_finite(lo)) amin += a * lo;
        else ++nmin;
        if (is_finite(hi)) amax += a * hi;
        else ++nmax;
      }
      // The same activities exactly, the largest term of each, and how far they may be off (MILP_QP_PRESOLVE_ROWS).
      Sum low, high;
      double tmin = 0.0, tmax = 0.0, off = 0.0;
      if (own) {
        tmin = tmax = largest[i], off = 2.0 * row_err[i];
        for (const auto& [j, a] : row_a[i]) {
          if (col_removed_[j]) continue;
          off += 2.0 * std::abs(a) * err[j];
          const double lo = a > 0.0 ? lb[j] : ub[j], hi = a > 0.0 ? ub[j] : lb[j];
          if (is_finite(lo)) low.add(a, lo), tmin = std::max(tmin, std::abs(a * lo));
          if (is_finite(hi)) high.add(a, hi), tmax = std::max(tmax, std::abs(a * hi));
        }
      }
      if ((nmin == 0 && amin > rhi[i] + tol_of(rhi[i])) || (nmax == 0 && amax < rlo[i] - tol_of(rlo[i]))) {
        if (!own || (nmin == 0 && is_finite(rhi[i]) && low - shi[i] > row_tol(tmin) + off) ||
            (nmax == 0 && is_finite(rlo[i]) && slo[i] - high > row_tol(tmax) + off)) {
          infeasible = true;
          break;
        }
        ++changed;
      }
      if (is_finite(rlo[i]) && nmin == 0 && amin >= rlo[i] - kRedundantTol * (1.0 + std::abs(rlo[i])) &&
          (!own || drop_side(i, false, slo[i] - low, tmin))) {
        rlo[i] = -kInf;
        ++stats_.sides_dropped, ++changes;
      }
      if (is_finite(rhi[i]) && nmax == 0 && amax <= rhi[i] + kRedundantTol * (1.0 + std::abs(rhi[i])) &&
          (!own || drop_side(i, true, high - shi[i], tmax))) {
        rhi[i] = kInf;
        ++stats_.sides_dropped, ++changes;
      }
      if (!is_finite(rlo[i]) && !is_finite(rhi[i])) {
        remove_row(i);
        ++stats_.redundant_rows;
        continue;
      }
      // MIQP: integer bounds from the activities (the duals are not needed there).
      if (!has_int) continue;
      for (const auto& [j, a] : row_a[i]) {
        if (col_removed_[j] || !p.is_int[j]) continue;
        const double lo = a > 0.0 ? lb[j] : ub[j], hi = a > 0.0 ? ub[j] : lb[j];
        // Residual activities without column j.
        const bool rmin_ok = nmin == 0 || (nmin == 1 && !is_finite(lo));
        const bool rmax_ok = nmax == 0 || (nmax == 1 && !is_finite(hi));
        const double rmin = nmin == 0 ? amin - a * lo : amin, rmax = nmax == 0 ? amax - a * hi : amax;
        double nl = -kInf, nu = kInf;
        if (is_finite(rhi[i]) && rmin_ok) (a > 0.0 ? nu : nl) = (rhi[i] - rmin) / a;
        if (is_finite(rlo[i]) && rmax_ok) (a > 0.0 ? nl : nu) = (rlo[i] - rmax) / a;
        if (own) {
          // From the exact activities; and in the column's other range, with the row's tolerance.
          const double pl = nl, pu = nu;
          for (const bool upper : {false, true}) {
            if (!is_finite(upper ? rhi[i] : rlo[i]) || !(upper ? rmin_ok : rmax_ok)) continue;
            Sum rest = upper ? low : high;
            if ((upper ? nmin : nmax) == 0) rest.add(-a, upper ? lo : hi);
            const double v = ((upper ? shi[i] : slo[i]) - rest) / a;
            const double t = std::max(kFeasTol, (row_tol(upper ? tmin : tmax) + off) / std::abs(a));
            const bool is_ub = upper == (a > 0.0);
            (is_ub ? nu : nl) = is_ub ? v + off / std::abs(a) : v - off / std::abs(a);  // no integer lost to rounding
            if (!(std::abs(v) < 1e9)) continue;
            if (is_ub) wide_hi[j] = std::min(wide_hi[j], std::floor(v + t));
            else wide_lo[j] = std::max(wide_lo[j], std::ceil(v - t));
          }
          if (std::ceil(nl - kFeasTol) != std::ceil(pl - kFeasTol) && std::max(nl, pl) > lb[j]) ++changed;
          if (std::floor(nu + kFeasTol) != std::floor(pu + kFeasTol) && std::min(nu, pu) < ub[j]) ++changed;
        }
        if (is_finite(nl) && std::abs(nl) < 1e9) {
          nl = std::ceil(nl - kFeasTol);
          if (nl > lb[j]) lb[j] = nl, lb_row_[j] = -1, ++stats_.bound_changes, ++changes;
        }
        if (is_finite(nu) && std::abs(nu) < 1e9) {
          nu = std::floor(nu + kFeasTol);
          if (nu < ub[j]) ub[j] = nu, ub_row_[j] = -1, ++stats_.bound_changes, ++changes;
        }
        if (lb[j] > ub[j]) {
          if (!own) infeasible = true;
          if (!own || !resolve(j, true)) break;
        }
        // The activities are stale after a change: the row's other columns wait for the next round.
        if ((a > 0.0 ? lb[j] : ub[j]) != lo || (a > 0.0 ? ub[j] : lb[j]) != hi) break;
      }
    }
  }
  if (changed > 0 || undecided) {
    g_problems.fetch_add(1);
    g_decisions.fetch_add(changed);
    log.log(1, "Presolve: %lld decisions changed by the rows' own tolerance (MILP_QP_PRESOLVE_ROWS)\n", changed);
  }
  if (undecided) {
    // A row is missed beyond its tolerance, but by less than the proof of infeasibility asks for (or a side overflowed).
    g_given_up.fetch_add(1);
    col_map_.resize(static_cast<size_t>(n));
    row_map_.resize(static_cast<size_t>(m));
    std::iota(col_map_.begin(), col_map_.end(), Index{0});
    std::iota(row_map_.begin(), row_map_.end(), Index{0});
    col_removed_.assign(static_cast<size_t>(n), 0);
    fixed_val_.assign(static_cast<size_t>(n), 0.0);
    lb_row_.assign(static_cast<size_t>(n), -1);
    ub_row_.assign(static_cast<size_t>(n), -1);
    singletons_.clear();
    reduced_ = p;
    const int rounds = stats_.rounds;
    stats_ = QpPresolveStats();
    stats_.rows_before = stats_.rows_after = m;
    stats_.cols_before = stats_.cols_after = n;
    stats_.rounds = rounds;
    identity_ = true;
    log.log(1, "Presolve: a row missed by more than its tolerance, and no proof: solved without reductions\n");
    return QpPresolveStatus::Reduced;
  }
  if (infeasible) {
    log.summary("Presolve: the problem is infeasible\n");
    return QpPresolveStatus::Infeasible;
  }

  // Reduced problem.
  col_map_.clear();
  row_map_.clear();
  std::vector<Index> new_col(static_cast<size_t>(n), -1), new_row(static_cast<size_t>(m), -1);
  for (Index j = 0; j < n; ++j)
    if (!col_removed_[j]) new_col[j] = static_cast<Index>(col_map_.size()), col_map_.push_back(j);
  for (Index i = 0; i < m; ++i)
    if (!row_removed[i]) new_row[i] = static_cast<Index>(row_map_.size()), row_map_.push_back(i);
  const Index rn = static_cast<Index>(col_map_.size()), rm = static_cast<Index>(row_map_.size());
  MipProblem& r = reduced_;
  r = MipProblem();
  r.offset = offset;
  r.display_sense = p.display_sense;
  r.cost.resize(static_cast<size_t>(rn));
  r.col_lb.resize(static_cast<size_t>(rn));
  r.col_ub.resize(static_cast<size_t>(rn));
  r.is_int.resize(static_cast<size_t>(rn));
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index k = 0; k < rn; ++k) {
    const Index j = col_map_[k];
    r.cost[k] = c[j];
    r.col_lb[k] = lb[j];
    r.col_ub[k] = ub[j];
    r.is_int[k] = p.is_int[j];
    for (const auto& [i, a] : col_a[j]) {
      if (new_row[i] < 0) continue;
      J.push_back(k), I.push_back(new_row[i]), V.push_back(a);
    }
  }
  r.A = SparseMatrix::from_triplets(rn, rm, J, I, V);
  r.row_lb.resize(static_cast<size_t>(rm));
  r.row_ub.resize(static_cast<size_t>(rm));
  for (Index k = 0; k < rm; ++k) r.row_lb[k] = rlo[row_map_[k]], r.row_ub[k] = rhi[row_map_[k]];
  J.clear(), I.clear(), V.clear();
  for (Index j = 0; j < p.Q.num_major; ++j) {
    for (Index k = p.Q.begin(j); k < p.Q.end(j); ++k) {
      const Index i = p.Q.index[k];
      if (new_col[i] < 0 || new_col[j] < 0) continue;
      J.push_back(std::min(new_col[i], new_col[j])), I.push_back(std::max(new_col[i], new_col[j])), V.push_back(p.Q.value[k]);
    }
  }
  r.Q = SparseMatrix::from_triplets(rn, rn, J, I, V);
  stats_.rows_after = rm;
  stats_.cols_after = rn;
  identity_ = same_problem(p, r, stats_);
  log.summary("Presolve: %d rows, %d columns -> %d rows, %d columns (%lld fixed, %lld empty and %lld dual-fixed columns; "
              "%lld singleton, %lld redundant and %lld empty rows; %lld integer bounds; %d rounds)\n",
              m, n, rm, rn, stats_.fixed_cols, stats_.empty_cols, stats_.dual_fixed, stats_.singleton_rows,
              stats_.redundant_rows, stats_.empty_rows, stats_.bound_changes, stats_.rounds);
  return QpPresolveStatus::Reduced;
}

std::vector<double> QpPresolver::postsolve(const std::vector<double>& x_reduced) const {
  std::vector<double> x = fixed_val_;
  for (size_t k = 0; k < col_map_.size(); ++k) x[col_map_[k]] = x_reduced[k];
  return x;
}

std::vector<double> QpPresolver::crush(const std::vector<double>& x) const {
  std::vector<double> r(col_map_.size());
  for (size_t k = 0; k < col_map_.size(); ++k) r[k] = x[col_map_[k]];
  return r;
}

void QpPresolver::postsolve_duals(const std::vector<double>& x, const std::vector<double>& y_reduced,
                                  std::vector<double>& y, std::vector<double>& d) const {
  const MipProblem& p = orig_;
  const Index m = p.num_rows();
  y.assign(static_cast<size_t>(m), 0.0);
  for (size_t k = 0; k < row_map_.size() && k < y_reduced.size(); ++k) y[row_map_[k]] = y_reduced[k];
  d = qp_reduced_costs(p, x, y);
  if (singletons_.empty()) return;
  // Singleton rows, last removed first: a row whose bound is its column's final bound on the
  // side the reduced cost presses against takes that reduced cost over (y_i = d_j / a).
  const SparseMatrix At = p.A.transpose();
  for (auto it = singletons_.rbegin(); it != singletons_.rend(); ++it) {
    const Index i = it->row, j = it->col;
    const bool take = (d[j] > 0.0 && lb_row_[j] == i) || (d[j] < 0.0 && ub_row_[j] == i);
    if (!take) continue;
    const double t = d[j] / it->a;
    y[i] += t;
    for (Index k = At.begin(i); k < At.end(i); ++k) d[At.index[k]] -= At.value[k] * t;
    d[j] = 0.0;  // exactly (round-off)
  }
}

}  // namespace milp
