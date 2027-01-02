#include "milp/qp/qp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "milp/core/interrupt.hpp"
#include "milp/core/timer.hpp"
#include "milp/lp/barrier.hpp"
#include "milp/lp/cholesky.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/qp/dd.hpp"
#include "milp/qp/qp_active.hpp"
#include "milp/qp/qp_work.hpp"
#include "milp/qp/quad_ray.hpp"

namespace milp {

const char* to_string(QpStatus s) {
  switch (s) {
    case QpStatus::Optimal: return "optimal";
    case QpStatus::Infeasible: return "infeasible";
    case QpStatus::Unbounded: return "unbounded";
    case QpStatus::InfeasibleOrUnbounded: return "infeasible or unbounded";
    case QpStatus::TimeLimit: return "time limit";
    case QpStatus::NumericalError: return "numerical error";
  }
  return "?";
}

namespace {

// The most columns that cross terms connect: what the rounding of a factorization of the lower triangle grows with.
Index largest_block(Index n, const std::vector<Index>& J, const std::vector<Index>& I) {
  std::vector<Index> up(static_cast<size_t>(n)), size(static_cast<size_t>(n), 1);
  for (Index c = 0; c < n; ++c) up[c] = c;
  const auto top = [&](Index c) {
    while (up[c] != c) c = up[c] = up[up[c]];
    return c;
  };
  Index most = 1;
  for (size_t t = 0; t < J.size(); ++t) {
    Index a = top(J[t]), b = top(I[t]);
    if (a == b) continue;
    if (size[a] < size[b]) std::swap(a, b);
    up[b] = a, size[a] += size[b];
    most = std::max(most, size[a]);
  }
  return most;
}

}  // namespace

ConvexityResult check_convexity(const SparseMatrix& Q, bool fine, bool strict) {
  ConvexityResult r;
  const Index n = Q.num_major;
  std::vector<double> diag(static_cast<size_t>(n), 0.0);
  double maxabs = 0.0;
  bool offdiag = false;
  for (Index j = 0; j < n; ++j) {
    for (Index k = Q.begin(j); k < Q.end(j); ++k) {
      const double v = Q.value[k];
      maxabs = std::max(maxabs, std::abs(v));
      if (Q.index[k] == j) diag[j] += v;
      else if (v != 0.0) offdiag = true;
    }
  }
  if (maxabs == 0.0) return r;
  const double tiny = 1e-12 * maxabs;
  for (Index j = 0; j < n; ++j) {
    if (diag[j] < -tiny) {
      r.convex = false;
      r.message = "the quadratic objective is not convex: the diagonal entry of column " + std::to_string(j) +
                  " has the wrong sign (" + std::to_string(diag[j]) + ")";
      return r;
    }
    if (diag[j] < 0.0) {
      // Round-off: shift to zero.
      if (r.diag_shift.empty()) r.diag_shift.assign(static_cast<size_t>(n), 0.0);
      r.diag_shift[j] = -diag[j];
      r.perturbed = true;
      diag[j] = 0.0;
    }
  }
  if (!offdiag) {
    if (r.perturbed) r.message = "tiny negative diagonal entries of Q were set to zero";
    return r;
  }
  // Unit-diagonal scaling over the columns with a positive diagonal; a column with a zero
  // diagonal must have no (significant) off-diagonal entries.
  std::vector<Index> cmap(static_cast<size_t>(n), -1);
  std::vector<double> s(static_cast<size_t>(n), 0.0);
  Index nc = 0;
  for (Index j = 0; j < n; ++j) {
    if (diag[j] > 0.0) {
      cmap[j] = nc++;
      s[j] = 1.0 / std::sqrt(diag[j]);
    }
  }
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j) {
    for (Index k = Q.begin(j); k < Q.end(j); ++k) {
      const Index i = Q.index[k];
      const double v = Q.value[k];
      if (i == j || v == 0.0) continue;
      if (cmap[i] < 0 || cmap[j] < 0) {
        if (std::abs(v) <= tiny && !strict) continue;
        if (std::abs(v) <= 1e-6 * maxabs) {
          // A tiny cross term on a column without a square term (QPLIB_8515: 1.5625e-8 x2 x3, no x3^2; an eigenvalue
          // of -1.5e-17): |v| on both diagonals makes [|v| v; v |v|] PSD, the rest is tested without the term.
          if (r.diag_shift.empty()) r.diag_shift.assign(static_cast<size_t>(n), 0.0);
          r.diag_shift[i] += std::abs(v);
          r.diag_shift[j] += std::abs(v);
          r.perturbed = true;
          r.message = "Q is positive semidefinite only up to a relative 1e-6; its diagonal was increased by that much";
          continue;
        }
        r.convex = false;
        r.message = "the quadratic objective is not convex: columns " + std::to_string(std::min(i, j)) + " and " +
                    std::to_string(std::max(i, j)) + " have a cross term but one of them has no square term";
        return r;
      }
      J.push_back(cmap[j]);
      I.push_back(cmap[i]);
      V.push_back(v * s[i] * s[j]);
    }
  }
  // Lower triangle with the diagonal first in each column.
  for (Index c = 0; c < nc; ++c) J.push_back(c), I.push_back(c), V.push_back(0.0);
  std::vector<Index> start(static_cast<size_t>(nc) + 1, 0), index;
  std::vector<double> value;
  {
    std::vector<Index> cnt(static_cast<size_t>(nc) + 1, 0);
    for (size_t t = 0; t < J.size(); ++t) {
      const Index lo = std::min(J[t], I[t]);
      ++cnt[lo + 1];
    }
    for (Index c = 0; c < nc; ++c) cnt[c + 1] += cnt[c];
    start = cnt;
    index.assign(J.size(), 0);
    value.assign(J.size(), 0.0);
    std::vector<Index> pos(start.begin(), start.end() - 1);
    // Diagonal entries first (they were appended last; place them in a first pass).
    for (size_t t = 0; t < J.size(); ++t) {
      if (J[t] != I[t]) continue;
      const Index p = pos[J[t]]++;
      index[p] = I[t];
      value[p] = 0.0;
    }
    for (size_t t = 0; t < J.size(); ++t) {
      if (J[t] == I[t]) continue;
      const Index lo = std::min(J[t], I[t]), hi = std::max(J[t], I[t]);
      const Index p = pos[lo]++;
      index[p] = hi;
      value[p] = V[t];
    }
  }
  // Duplicate (i, j) pairs cannot occur: Q is a CSC matrix without duplicates.
  SparseCholesky chol;
  chol.count_work = qp_work_on();
  chol.pivot_tol = 0.0;
  if (!chol.analyze(nc, start, index)) {
    r.convex = false;
    r.message = "the convexity test of the quadratic objective failed";
    return r;
  }
  for (const double shift : {1e-10, 1e-9, 1e-8, 1e-7, 1e-6}) {
    if (!fine && shift > 1e-10 && shift < 1e-6) continue;
    for (Index c = 0; c < nc; ++c) value[start[c]] = 1.0 + shift;
    if (!chol.factorize(value)) break;
    if (chol.num_wrong_sign() == 0) {
      const double block = strict ? static_cast<double>(largest_block(nc, J, I)) : 0.0;
      const double rounding = 4.0 * (block + 1.0) * (block + 2.0) * 0x1p-53;
      if (strict && shift < 5e-10 && rounding < 1e-10) {
        const auto passes = [&](double less) {
          for (Index c = 0; c < nc; ++c) value[start[c]] = 1.0 + less;
          return chol.factorize(value) && chol.num_wrong_sign() == 0;
        };
        if (!passes(rounding)) {
          double least = 1e-10;
          for (const double less : {1e-14, 1e-13, 1e-12, 1e-11}) {
            if (less > rounding && passes(less)) {
              least = less;
              break;
            }
          }
          if (r.diag_shift.empty()) r.diag_shift.assign(static_cast<size_t>(n), 0.0);
          for (Index j = 0; j < n; ++j)
            if (cmap[j] >= 0) r.diag_shift[j] += (least + rounding) * diag[j];
          r.perturbed = true;
          r.message = "Q is positive semidefinite only up to a relative 1e-10 or less; its diagonal was increased by that much";
        }
      }
      if (shift > 1e-10) {
        if (r.diag_shift.empty()) r.diag_shift.assign(static_cast<size_t>(n), 0.0);
        for (Index j = 0; j < n; ++j)
          if (cmap[j] >= 0) r.diag_shift[j] += shift * diag[j];
        r.perturbed = true;
        const char* size = shift > 5e-7 ? "1e-6" : shift > 5e-8 ? "1e-7" : shift > 5e-9 ? "1e-8" : "1e-9";
        r.message = std::string("Q is positive semidefinite only up to a relative ") + size +
                    "; its diagonal was increased by that much";
      }
      return r;
    }
  }
  r.convex = false;
  r.message = "the quadratic objective is not convex (Q has a negative eigenvalue)";
  return r;
}

namespace {

// Row activities of x.
std::vector<double> activities(const MipProblem& p, const std::vector<double>& x) {
  std::vector<double> act(static_cast<size_t>(p.num_rows()), 0.0);
  for (Index j = 0; j < p.num_cols(); ++j)
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) act[p.A.index[k]] += p.A.value[k] * x[j];
  return act;
}

double row_violation(const MipProblem& p, const std::vector<double>& act) {
  double viol = 0.0;
  for (Index i = 0; i < p.num_rows(); ++i) viol = std::max({viol, p.row_lb[i] - act[i], act[i] - p.row_ub[i]});
  return viol;
}

// The largest row violation relative to its row's own side, max(1, |side|): the measure of the MIP search's
// solution check and of the benchmark harness.
double row_violation_rel(const MipProblem& p, const std::vector<double>& act) {
  double viol = 0.0;
  for (Index i = 0; i < p.num_rows(); ++i) {
    if (act[i] < p.row_lb[i]) viol = std::max(viol, (p.row_lb[i] - act[i]) / std::max(1.0, std::abs(p.row_lb[i])));
    if (act[i] > p.row_ub[i]) viol = std::max(viol, (act[i] - p.row_ub[i]) / std::max(1.0, std::abs(p.row_ub[i])));
  }
  return viol;
}

// Feasibility polish of an interior-point result that violates rows (by more than tol): a projection onto the rows
// that are violated or active (equalities, and rows within 1e-9 relative of a side): dx = A_V' (A_V A_V')^-1 r_V with
// r_V the distance to the side (0 for an active row that holds), over the columns not clipped at a bound in an earlier
// round, then clipped to the bounds; a few rounds, kept only while the violation falls. Without the active rows the
// correction breaks them (QPLIB_10034: 2.2e-6 -> 7e-3). The objective moves by about grad' dx, small next to the
// point's own error (QPLIB_9002: the barrier's point violated a row by 5e-5 at objective 5.7e9).
void polish_rows(const MipProblem& p, const std::vector<double>& lb, const std::vector<double>& ub, std::vector<double>& x,
                 double tol) {
  const Index n = p.num_cols(), m = p.num_rows();
  std::vector<double> act = activities(p, x);
  double viol = row_violation(p, act);
  if (!(viol > tol)) return;
  const bool debug = std::getenv("MILP_POLISH_DEBUG") != nullptr;
  std::vector<char> clipped(static_cast<size_t>(n), 0);
  for (int round = 0; round < 6 && viol > tol; ++round) {
    std::vector<Index> V, pos(static_cast<size_t>(m), -1);
    std::vector<double> r;
    for (Index i = 0; i < m; ++i) {
      const double lo = p.row_lb[i], hi = p.row_ub[i];
      const double near_lo = 1e-9 * (1.0 + std::abs(lo)), near_hi = 1e-9 * (1.0 + std::abs(hi));
      if (is_finite(lo) && act[i] < lo + near_lo) pos[i] = static_cast<Index>(V.size()), V.push_back(i), r.push_back(lo - act[i]);
      else if (is_finite(hi) && act[i] > hi - near_hi) pos[i] = static_cast<Index>(V.size()), V.push_back(i), r.push_back(hi - act[i]);
    }
    if (V.empty()) return;
    // M = A_V A_V' over the movable columns (lower triangle triplets, by columns of A).
    const Index v = static_cast<Index>(V.size());
    std::vector<Index> J, I;
    std::vector<double> Vv;
    double work = 0.0;
    std::vector<std::pair<Index, double>> colv;
    for (Index j = 0; j < n; ++j) {
      if (clipped[j] || !(lb[j] < ub[j])) continue;
      colv.clear();
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
        if (pos[p.A.index[k]] >= 0) colv.emplace_back(pos[p.A.index[k]], p.A.value[k]);
      }
      work += static_cast<double>(colv.size()) * colv.size();
      if (work > 5e7) return;
      for (size_t a = 0; a < colv.size(); ++a) {
        for (size_t b = 0; b <= a; ++b) {
          const Index ra = std::max(colv[a].first, colv[b].first), rb = std::min(colv[a].first, colv[b].first);
          J.push_back(rb), I.push_back(ra), Vv.push_back(colv[a].second * colv[b].second);
        }
      }
    }
    double dmax = 0.0;
    for (size_t t = 0; t < Vv.size(); ++t) {
      if (I[t] == J[t]) dmax = std::max(dmax, Vv[t]);
    }
    if (!(dmax > 0.0)) return;
    for (Index a = 0; a < v; ++a) J.push_back(a), I.push_back(a), Vv.push_back(1e-12 * dmax);
    const SparseMatrix M = SparseMatrix::from_triplets(v, v, J, I, Vv);  // CSC, minor >= major: lower triangle
    add_qp_work(10 * static_cast<long long>(Vv.size()) + 5LL * p.A.nnz());  // the triplets, and A's columns five times
    SparseCholesky chol;
    chol.count_work = qp_work_on();
    if (!chol.analyze(v, M.start, M.index) || !chol.factorize(M.value)) return;
    std::vector<double> w = r;
    chol.solve(w);
    std::vector<double> y = x;
    for (Index j = 0; j < n; ++j) {
      if (clipped[j] || !(lb[j] < ub[j])) continue;
      double t = 0.0;
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
        if (pos[p.A.index[k]] >= 0) t += p.A.value[k] * w[pos[p.A.index[k]]];
      }
      y[j] += t;
    }
    for (Index j = 0; j < n; ++j) {
      const double c = std::min(std::max(y[j], lb[j]), ub[j]);
      if (c != y[j]) clipped[j] = 1;
      y[j] = c;
    }
    std::vector<double> act2 = activities(p, y);
    const double viol2 = row_violation(p, act2);
    if (debug) std::fprintf(stderr, "polish round %d: %d rows, violation %.3g -> %.3g\n", round, static_cast<int>(v), viol, viol2);
    if (!(viol2 < viol)) continue;  // the clipped columns are out next round
    x.swap(y), act.swap(act2), viol = viol2;
  }
}

// Feasibility of the rows and bounds by the dual simplex: 1 feasible, 0 infeasible, -1 unknown.
int lp_feasible(const MipProblem& p, const std::vector<double>& lb, const std::vector<double>& ub, double time_limit) {
  DualSimplex lp;
  const std::vector<double> zero(static_cast<size_t>(p.num_cols()), 0.0);
  lp.load(p.A, zero, lb, ub, p.row_lb, p.row_ub);
  LpOptions o;
  o.time_limit = std::min(std::max(1.0, time_limit), deadline_left());
  if (!(o.time_limit > 0.0)) return -1;
  const LpStatus st = lp.solve(o);
  if (st == LpStatus::Optimal) return 1;
  if (st == LpStatus::Infeasible) return 0;
  return -1;
}

// Is there a recession direction d (A d within the recession cone of the rows, d of the bounds,
// |d| <= 1) with Q d = 0 and c^T d < 0? Then a feasible convex QP is unbounded (and only then).
// 1 yes, 0 no, -1 unknown.
int has_descent_ray(const MipProblem& p, const SparseMatrix& Q, const std::vector<double>& lb,
                    const std::vector<double>& ub, double time_limit) {
  if (deadline_passed()) return -1;
  if (quad_ray_enabled()) {  // MILP_QUAD_RAY: proven, or not a claim
    const QuadRay ray = quad_ray(p, p.num_rows(), &Q, lb, ub, {}, std::max(1.0, time_limit));
    return ray.verdict == QuadRay::Proven ? 1 : ray.verdict == QuadRay::None ? 0 : -1;
  }
  const Index n = p.num_cols(), m = p.num_rows();
  std::vector<double> dl(static_cast<size_t>(n)), du(static_cast<size_t>(n));
  for (Index j = 0; j < n; ++j) {
    dl[j] = is_finite(lb[j]) ? 0.0 : -1.0;
    du[j] = is_finite(ub[j]) ? 0.0 : 1.0;
  }
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j)
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) J.push_back(j), I.push_back(p.A.index[k]), V.push_back(p.A.value[k]);
  std::vector<double> rl(static_cast<size_t>(m)), ru(static_cast<size_t>(m));
  for (Index i = 0; i < m; ++i) {
    rl[i] = is_finite(p.row_lb[i]) ? 0.0 : -kInf;
    ru[i] = is_finite(p.row_ub[i]) ? 0.0 : kInf;
  }
  // Rows Q d = 0 (symmetric Q from its lower triangle), one per column with Hessian entries.
  std::vector<Index> qrow(static_cast<size_t>(n), -1);
  Index rows = m;
  for (Index j = 0; j < Q.num_major; ++j) {
    for (Index k = Q.begin(j); k < Q.end(j); ++k) {
      const Index i = Q.index[k];
      if (qrow[i] < 0) qrow[i] = rows++;
      if (qrow[j] < 0) qrow[j] = rows++;
      J.push_back(j), I.push_back(qrow[i]), V.push_back(Q.value[k]);
      if (i != j) J.push_back(i), I.push_back(qrow[j]), V.push_back(Q.value[k]);
    }
  }
  rl.resize(static_cast<size_t>(rows), 0.0);
  ru.resize(static_cast<size_t>(rows), 0.0);
  const SparseMatrix M = SparseMatrix::from_triplets(n, rows, J, I, V);
  DualSimplex lp;
  lp.load(M, p.cost, dl, du, rl, ru);
  LpOptions o;
  o.time_limit = std::max(1.0, time_limit);
  const LpStatus st = lp.solve(o);
  if (st != LpStatus::Optimal) return -1;
  double cmax = 0.0;
  for (double c : p.cost) cmax = std::max(cmax, std::abs(c));
  return lp.objective() < -1e-7 * std::max(1.0, cmax) ? 1 : 0;
}

}  // namespace

std::vector<double> qp_reduced_costs(const MipProblem& p, const std::vector<double>& x, const std::vector<double>& y) {
  std::vector<double> d = p.cost;
  for (Index j = 0; j < p.Q.num_major; ++j) {
    for (Index k = p.Q.begin(j); k < p.Q.end(j); ++k) {
      const Index i = p.Q.index[k];
      d[i] += p.Q.value[k] * x[j];
      if (i != j) d[j] += p.Q.value[k] * x[i];
    }
  }
  for (Index j = 0; j < p.num_cols(); ++j)
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) d[j] -= p.A.value[k] * y[p.A.index[k]];
  return d;
}

namespace {

// p's column bounds and, where they are tighter, those that the rows imply (x >= 0 with sum x = 1).
void implied_bounds(const MipProblem& p, std::vector<double>& lb, std::vector<double>& ub) {
  const Index n = p.num_cols(), m = p.num_rows();
  lb = p.col_lb, ub = p.col_ub;
  // The row's side less the least (greatest) that its other terms can be.
  for (int pass = 0; pass < 3; ++pass) {
    struct Side {
      double sum = 0.0, size = 0.0;
      Index infinite = 0;
    };
    std::vector<Side> low(static_cast<size_t>(m)), high(static_cast<size_t>(m));
    auto add = [](Side& s, double a, double b) {
      if (!is_finite(b)) ++s.infinite;
      else s.sum += a * b, s.size += std::abs(a * b);
    };
    for (Index j = 0; j < n; ++j) {
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
        const double a = p.A.value[k];
        if (a == 0.0) continue;
        add(low[p.A.index[k]], a, a > 0.0 ? lb[j] : ub[j]);
        add(high[p.A.index[k]], a, a > 0.0 ? ub[j] : lb[j]);
      }
    }
    std::vector<double> new_lb = lb, new_ub = ub;
    for (Index j = 0; j < n; ++j) {
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
        const Index i = p.A.index[k];
        const double a = p.A.value[k];
        if (a == 0.0) continue;
        // a x_j <= upper side - low without j; a x_j >= lower side - high without j.
        for (const bool upper : {true, false}) {
          const Side& s = upper ? low[i] : high[i];
          const double side = upper ? p.row_ub[i] : p.row_lb[i], own = upper == (a > 0.0) ? lb[j] : ub[j];
          if (!is_finite(side) || s.infinite > (is_finite(own) ? 0 : 1)) continue;
          const double rest = is_finite(own) ? s.sum - a * own : s.sum;
          const double v = (side - rest) / a, slack = 1e-9 * (std::abs(side) + s.size) / std::abs(a);
          if (upper == (a > 0.0)) {
            new_ub[j] = std::min(new_ub[j], v + slack);
          } else {
            new_lb[j] = std::max(new_lb[j], v - slack);
          }
        }
      }
    }
    lb = std::move(new_lb), ub = std::move(new_ub);
  }
}

std::vector<Dd> widen(const std::vector<double>& v) {
  std::vector<Dd> r(v.size());
  for (size_t k = 0; k < v.size(); ++k) r[k].hi = v[k];
  return r;
}

// Q's lower triangle and its mirror image.
SparseMatrix both_triangles(const MipProblem& p) {
  std::vector<Index> I, J;
  std::vector<double> V;
  for (Index j = 0; j < p.Q.num_major; ++j) {
    for (Index k = p.Q.begin(j); k < p.Q.end(j); ++k) {
      const Index i = p.Q.index[k];
      I.push_back(i), J.push_back(j), V.push_back(p.Q.value[k]);
      if (i != j) I.push_back(j), J.push_back(i), V.push_back(p.Q.value[k]);
    }
  }
  return SparseMatrix::from_triplets(p.num_cols(), p.num_cols(), J, I, V);
}

// What qp_dual_gap keeps of a model and a point while the row duals change. The sums are in double-double arithmetic, and so
// are the duals and the point w of the tangent: with x_j = 1e5 the nearest doubles leave reduced costs of 1e-10 in place of 0,
// which is 0.1 over a bound of 1e9 (safe_bound_dd, qp_active.cpp).
struct DualGapTerms {
  const MipProblem& p;
  const std::vector<double>& x;
  std::vector<Dd> act;             // the rows' activities at x
  std::vector<Dd> w;               // the point whose tangent gives the bound
  std::vector<Dd> grad;            // c + Q w
  std::vector<double> size;        // the sum of the sizes of its terms
  std::vector<double> quad;        // Q's diagonal entry of a column with no other entry there, else 0
  double shifted = 0.0;            // 1/2 (x - w)'Q(x - w)
  std::vector<double> concave;     // per column what Q lacks to be convex (empty: nothing), and the column's bounds then
  std::vector<double> lb, ub;
  // What counts as 0 in the reduced cost of a column without the bound that it is pressed towards, relative to its terms.
  // (With a perturbation next to nothing: the methods then solve a model that has an optimum where this one may have none.)
  double free_tol = kQpDualTol;

  DualGapTerms(const MipProblem& prob, const std::vector<double>& point, const std::vector<double>& perturbation)
      : p(prob), x(point), act(static_cast<size_t>(prob.num_rows())), quad(prob.cost.size(), 0.0) {
    for (Index j = 0; j < p.num_cols(); ++j) {
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) act[p.A.index[k]].add_product(p.A.value[k], Dd{x[j]});
    }
    std::vector<char> crossed(quad.size(), 0);
    for (Index j = 0; j < p.Q.num_major; ++j) {
      for (Index k = p.Q.begin(j); k < p.Q.end(j); ++k) {
        if (p.Q.index[k] == j) quad[j] += p.Q.value[k];
        else if (p.Q.value[k] != 0.0) crossed[p.Q.index[k]] = crossed[j] = 1;
      }
    }
    for (size_t j = 0; j < quad.size(); ++j) {
      if (crossed[j]) quad[j] = 0.0;
    }
    tangent_at(widen(x));
    if (perturbation.empty()) return;
    free_tol = 1e-12;
    concave = perturbation;
    for (size_t j = 0; j < quad.size(); ++j) {
      if (quad[j] != 0.0) concave[j] = std::max(0.0, -quad[j]), quad[j] = std::max(0.0, quad[j]);
    }
    implied_bounds(p, lb, ub);
  }

  // (A column that keeps its square stays at x.)
  void tangent_at(std::vector<Dd> point) {
    w = std::move(point);
    for (size_t j = 0; j < w.size(); ++j) {
      if (quad[j] > 0.0) w[j] = Dd{x[j]};
    }
    const size_t n = p.cost.size();
    add_qp_work(2 * kDdWork * p.Q.nnz());
    grad = widen(p.cost), size = p.cost;
    for (double& v : size) v = std::abs(v);
    std::vector<double> off(n), moved(n, 0.0);  // x - w and Q (x - w)
    for (size_t j = 0; j < n; ++j) off[j] = (x[j] - w[j].hi) - w[j].lo;
    for (Index j = 0; j < p.Q.num_major; ++j) {
      for (Index k = p.Q.begin(j); k < p.Q.end(j); ++k) {
        const Index i = p.Q.index[k];
        const double v = p.Q.value[k];
        grad[i].add_product(v, w[j]), size[i] += std::abs(v * w[j].hi), moved[i] += v * off[j];
        if (i != j) grad[j].add_product(v, w[i]), size[j] += std::abs(v * w[i].hi), moved[j] += v * off[i];
      }
    }
    shifted = 0.0;
    for (size_t j = 0; j < n; ++j) shifted += 0.5 * off[j] * moved[j];
  }

  // The bound that the reduced cost d presses column j towards.
  double target(Index j, double d) const { return d > 0.0 ? p.col_lb[j] : p.col_ub[j]; }
  // y, or 0 if the side of row i that it stands for is infinite.
  Dd valid(Index i, const Dd& y) const { return y.hi != 0.0 && is_finite(y.hi > 0.0 ? p.row_lb[i] : p.row_ub[i]) ? y : Dd{}; }

  // What the reduced cost d of column j, which lacks no convexity, takes from the bound: inf without the bound that d presses
  // it towards and without a square.
  double loss(Index j, double d) const {
    const double a = std::abs(d), q = quad[j], t = target(j, d);
    const double step = !is_finite(t) ? kInf : d > 0.0 ? x[j] - t : t - x[j];
    // With a square the minimum of d_j s + q s^2 / 2 can be inside the bounds.
    return q > 0.0 && a < q * step ? 0.5 * a * (a / q) : step * (a - 0.5 * q * step);
  }

  // Column j's reduced cost at the duals y, and the sum of the sizes of its terms.
  std::pair<double, double> reduced_cost(Index j, const std::vector<Dd>& y) const {
    Dd d = grad[j];
    double terms = size[j];
    add_qp_work(kDdWork * (p.A.end(j) - p.A.begin(j) + 1));
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const Dd& v = y[p.A.index[k]];
      d.add_product(-p.A.value[k], v), terms += std::abs(p.A.value[k] * v.hi);
    }
    return {d.hi + d.lo, terms};
  }

  QpDualGap gap(const std::vector<Dd>& y) const {
    QpDualGap g;
    for (Index i = 0; i < p.num_rows(); ++i) {
      if (y[i].hi == 0.0) continue;
      Dd off = act[i];
      off.add(-(y[i].hi > 0.0 ? p.row_lb[i] : p.row_ub[i]));
      g.rows += y[i].hi * (off.hi + off.lo);
    }
    g.cols = shifted;
    double worst = 0.0;
    bool open = false;
    for (Index j = 0; j < p.num_cols(); ++j) {
      const auto [d, terms] = reduced_cost(j, y);
      if (!concave.empty() && concave[j] > 0.0) {
        const double s = concave[j];
        double term = 0.0, plain = 0.0;
        if (is_finite(lb[j]) && is_finite(ub[j])) {
          // d_j (x_j - t) + 1/2 s (t - w_j)^2 is largest at an end.
          for (const double t : {lb[j], ub[j]}) {
            const double far = (t - w[j].hi) - w[j].lo;
            term = std::max(term, d * (x[j] - t) + 0.5 * s * far * far);
            plain = std::max(plain, d * (x[j] - t));
          }
        } else {
          ++g.unlimited;
          const double t = d > 0.0 ? lb[j] : ub[j];
          if (d != 0.0 && is_finite(t)) term = plain = d * (x[j] - t);
          // The bound of the objective with 1/2 s (t - w)^2 + 1/2 s (t - x)^2 more (Q's diagonal raised by 2 s, qp.hpp): the
          // first half is used up by the tangent at w, the second caps d (x - t) - 1/2 s (t - x)^2 at d^2 / (2 s).
          else if (d != 0.0) term = 0.5 * d * (d / s) + std::abs(d) * std::max(std::abs(x[j]), std::abs(w[j].hi));
        }
        g.cols += term, g.perturbed += term - plain;
        if (term > worst) worst = term, g.worst_col = j;
        continue;
      }
      if (d == 0.0) continue;
      const double a = std::abs(d), q = quad[j], t = target(j, d);
      if (!is_finite(t) && !(q > 0.0)) {
        g.free_dual = std::max(g.free_dual, a / terms);
        if (a > free_tol * terms) open = true, g.worst_col = j, worst = kInf;
        continue;
      }
      const double term = loss(j, d);
      g.cols += term;
      if (term > worst) worst = term, g.worst_col = j;
    }
    g.gap = open ? kInf : g.rows + g.cols;
    return g;
  }

  // Cuts from q, a copy of p, what cannot hold a point better than x: with the duals y the objective at t is at least
  // f(x) - gap and a term >= 0 for each row and column, the distance from the side that y_i or d_j presses towards.
  void narrow(const std::vector<Dd>& y, double gap, MipProblem& q) const {
    for (Index i = 0; i < p.num_rows(); ++i) {
      if (y[i].hi == 0.0) continue;
      const double reach = gap / std::abs(y[i].hi);
      if (y[i].hi > 0.0) q.row_ub[i] = std::min(q.row_ub[i], p.row_lb[i] + reach);
      else q.row_lb[i] = std::max(q.row_lb[i], p.row_ub[i] - reach);
    }
    for (Index j = 0; j < p.num_cols(); ++j) {
      const double d = reduced_cost(j, y).first;
      double lower = p.col_lb[j], upper = p.col_ub[j], drop = 0.0;  // what is lost from one end to the other
      if (concave[j] > 0.0) {
        lower = lb[j], upper = ub[j];
        auto at_end = [&](double t) {
          const double far = (t - w[j].hi) - w[j].lo;
          return d * (x[j] - t) + 0.5 * concave[j] * far * far;
        };
        drop = at_end(lower) - at_end(upper);
      } else if (quad[j] == 0.0 && is_finite(target(j, d))) {
        drop = d * (upper - lower);
      }
      const double reach = drop == 0.0 || !is_finite(drop) ? std::abs(d) > 0.0 && drop != 0.0 ? gap / std::abs(d) : kInf
                                                           : (upper - lower) * (gap / std::abs(drop));
      if (drop > 0.0) q.col_ub[j] = std::min({q.col_ub[j], upper, lower + reach});
      if (drop < 0.0) q.col_lb[j] = std::max({q.col_lb[j], lower, upper - reach});
      if (q.col_lb[j] > q.col_ub[j]) q.col_lb[j] = q.col_ub[j] = 0.5 * q.col_lb[j] + 0.5 * q.col_ub[j];
    }
  }

  // Moves y so that the columns that are open get a reduced cost of 0: one column at a time, each of its rows by its
  // share of the squares of the terms a_ij y_i (a dual that is 0 stays 0). In a column without a cost whose duals are all
  // noise this only shrinks them, so every tenth pass sets them to 0.
  void close(std::vector<Dd>& y) const {
    std::vector<Index> cols;
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (quad[j] > 0.0 || (!concave.empty() && concave[j] > 0.0)) continue;
      if (!is_finite(p.col_lb[j]) || !is_finite(p.col_ub[j])) cols.push_back(j);
    }
    bool moved = true;
    for (int pass = 0; pass < 50 && moved; ++pass) {
      moved = false;
      for (size_t c = 0; c < cols.size(); ++c) {
        const Index j = cols[pass % 2 ? cols.size() - 1 - c : c];
        const auto [d, terms] = reduced_cost(j, y);
        double squares = 0.0;
        for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
          const double v = p.A.value[k] * y[p.A.index[k]].hi;
          squares += v * v;
        }
        if (squares == 0.0 || std::abs(d) <= 0.5 * free_tol * terms || is_finite(target(j, d))) continue;
        moved = true;
        const bool zero = pass % 10 == 9 && size[j] == 0.0;
        for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
          const double a = p.A.value[k];
          Dd& v = y[p.A.index[k]];
          if (a == 0.0) continue;
          const double h = v.hi;
          if (zero) v = Dd{};
          else v.add(a * h * h / squares * d), v = valid(p.A.index[k], v);
        }
      }
    }
  }

  // The same by equations: the least change of the row duals that makes every open column's reduced cost 0 at once (close
  // moves one column at a time, and in a chain of free columns whose duals are noise it carries the noise into the next).
  // The change is measured in units of the largest term a_ij y_i or cost for an equality row, of the row's own dual for
  // another one, whose sign it has to keep. One sparse factorization per round, the residuals in double-double
  // arithmetic. A second and third round take in what a change has opened. False: no factor, or something is left open.
  bool solve_open(std::vector<Dd>& y) const {
    constexpr double kShift = 1e-8;
    const Index n = p.num_cols(), m = p.num_rows();
    std::vector<char> in(static_cast<size_t>(n), 0);
    std::vector<Index> cols;
    const auto missing = [&](Index j) {  // open, or with nothing to press against at all
      if (quad[j] > 0.0 || (!concave.empty() && concave[j] > 0.0)) return false;
      if (!is_finite(p.col_lb[j]) && !is_finite(p.col_ub[j])) return true;
      const auto [d, terms] = reduced_cost(j, y);
      return !is_finite(target(j, d)) && std::abs(d) > 0.5 * free_tol * terms;
    };
    for (int round = 0; round < 3; ++round) {
      const size_t before = cols.size();
      for (Index j = 0; j < n; ++j) {
        if (!in[j] && missing(j)) in[j] = 1, cols.push_back(j);
      }
      if (cols.size() == before) return true;
      double unit = 0.0;
      std::vector<double> largest(static_cast<size_t>(m), 0.0), weight(static_cast<size_t>(m), 0.0);
      for (const Index j : cols) {
        unit = std::max(unit, size[j]);
        for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
          const Index i = p.A.index[k];
          largest[i] = std::max(largest[i], std::abs(p.A.value[k]));
          unit = std::max(unit, std::abs(p.A.value[k] * y[i].hi));
        }
      }
      if (!(unit > 0.0)) return true;
      std::vector<Index> pos(static_cast<size_t>(m), -1);
      const Index nc = static_cast<Index>(cols.size());
      Index order = nc;
      for (Index i = 0; i < m; ++i) {
        if (!(largest[i] > 0.0)) continue;
        weight[i] = p.row_lb[i] == p.row_ub[i] ? std::max(std::abs(y[i].hi), unit / largest[i]) : std::abs(y[i].hi);
        if (weight[i] > 0.0) pos[i] = order++;
      }
      // [-s B'; B I] with B = weight A over the columns, each scaled to length 1.
      std::vector<Index> start{0}, index;
      std::vector<double> value, scale(cols.size(), 0.0);
      for (Index c = 0; c < nc; ++c) {
        const Index j = cols[c];
        double most = 0.0, squares = 0.0;
        for (Index k = p.A.begin(j); k < p.A.end(j); ++k) most = std::max(most, std::abs(p.A.value[k] * weight[p.A.index[k]]));
        for (Index k = p.A.begin(j); k < p.A.end(j) && most > 0.0; ++k) {
          const double v = p.A.value[k] * weight[p.A.index[k]] / most;
          squares += v * v;
        }
        if (most > 0.0) scale[c] = 1.0 / most / std::sqrt(squares);
        index.push_back(c), value.push_back(-kShift);
        for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
          const Index i = p.A.index[k];
          if (pos[i] >= 0 && p.A.value[k] != 0.0) index.push_back(pos[i]), value.push_back(p.A.value[k] * weight[i] * scale[c]);
        }
        start.push_back(static_cast<Index>(index.size()));
      }
      for (Index c = nc; c < order; ++c) {
        index.push_back(c), value.push_back(1.0);
        start.push_back(static_cast<Index>(index.size()));
      }
      std::vector<int8_t> signs(static_cast<size_t>(order), 1);
      std::fill(signs.begin(), signs.begin() + nc, static_cast<int8_t>(-1));
      SparseCholesky chol;
      chol.count_work = qp_work_on();
      chol.dynamic_reg = kShift;
      chol.nnz_limit = 20000000;
      if (!chol.analyze(order, start, index, nullptr, &signs) || !chol.factorize(value)) return false;
      std::vector<double> rhs(static_cast<size_t>(order));
      double last = kInf;
      for (int step = 0; step < 20; ++step) {
        std::fill(rhs.begin(), rhs.end(), 0.0);
        double worst = 0.0;  // relative to the column's terms
        for (Index c = 0; c < nc; ++c) {
          const auto [d, terms] = reduced_cost(cols[c], y);
          if (terms > 0.0) worst = std::max(worst, std::abs(d) / terms);
          rhs[c] = d * scale[c];
        }
        if (worst <= 1e-6 * free_tol || !(worst < kInf) || (step > 8 && worst > 0.5 * last)) break;
        last = worst;
        chol.solve(rhs);
        for (Index i = 0; i < m; ++i) {
          if (pos[i] >= 0) y[i].add(weight[i] * rhs[pos[i]]), y[i] = valid(i, y[i]);
        }
      }
    }
    for (Index j = 0; j < n; ++j) {
      if (!in[j] && missing(j)) return false;
    }
    return true;
  }

  // Moves w, the point whose tangent gives the bound, so that the columns that are still open and have a square get a
  // reduced cost of 0: one column at a time, the minimum along it. Two columns that are 0 in the answer, one of them free,
  // are open by 100% of their terms when the point has 1e-13 there.
  void shift(const std::vector<Dd>& y) {
    const Index n = p.num_cols();
    const SparseMatrix full = both_triangles(p);
    std::vector<double> diag(static_cast<size_t>(n), 0.0), sizes = diag;
    for (Index j = 0; j < n; ++j) {
      for (Index k = full.begin(j); k < full.end(j); ++k) {
        if (full.index[k] == j) diag[j] += full.value[k];
      }
    }
    std::vector<Index> cols;
    std::vector<Dd> base(static_cast<size_t>(n));  // c - A'y, and the sum of the sizes of its terms
    for (Index j = 0; j < n; ++j) {
      if (quad[j] > 0.0 || !(diag[j] > 0.0) || (!concave.empty() && concave[j] > 0.0)) continue;
      if (is_finite(p.col_lb[j]) && is_finite(p.col_ub[j])) continue;
      cols.push_back(j);
      base[j] = Dd{p.cost[j]}, sizes[j] = std::abs(p.cost[j]);
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
        const Dd& v = y[p.A.index[k]];
        base[j].add_product(-p.A.value[k], v), sizes[j] += std::abs(p.A.value[k] * v.hi);
      }
    }
    std::vector<Dd> at = w;
    bool moved = true;
    for (int pass = 0; pass < 50 && moved; ++pass) {
      moved = false;
      for (size_t c = 0; c < cols.size(); ++c) {
        const Index j = cols[pass % 2 ? cols.size() - 1 - c : c];
        Dd d = base[j];
        double terms = sizes[j];
        add_qp_work(kDdWork * (full.end(j) - full.begin(j) + 1));
        for (Index k = full.begin(j); k < full.end(j); ++k) {
          const Dd& v = at[full.index[k]];
          d.add_product(full.value[k], v), terms += std::abs(full.value[k] * v.hi);
        }
        // Far below the tolerance: what is left of d_j is not in the gap, and the bound is that much too high.
        if (std::abs(d.hi) <= 1e-6 * kQpDualTol * terms || is_finite(target(j, d.hi))) continue;
        at[j].add(-d.hi / diag[j]);
        moved = true;
      }
    }
    tangent_at(std::move(at));
  }
};

}  // namespace

QpDualGap qp_dual_gap(const MipProblem& p, const std::vector<double>& x, std::vector<double> duals,
                      const std::vector<double>& perturbation, bool equations) {
  DualGapTerms t(p, x, perturbation);
  duals.resize(static_cast<size_t>(p.num_rows()), 0.0);
  std::vector<Dd> y = widen(duals);
  for (Index i = 0; i < p.num_rows(); ++i) y[i] = t.valid(i, y[i]);
  QpDualGap g = t.gap(y);
  if (g.gap < kInf) return g;
  if (equations) {
    std::vector<Dd> solved = y;
    t.solve_open(solved);
    g = t.gap(solved);
    if (g.gap < kInf) return g;
  }
  t.close(y);
  g = t.gap(y);
  if (g.gap < kInf) return g;
  t.shift(y);
  return t.gap(y);
}

namespace {

// The optimum of the active set that a pair shows, as it comes out of the equations and rounded.
struct PolishedPair {
  QpDualGap gap;
  std::vector<double> x, y;
  std::vector<Dd> w, u;
  std::vector<signed char> col, row;  // the active set: -1 at the lower side, 1 at the upper one, 0 at none
};

// One round of qp_polish, from the active set of `last_pair` if there is one.
PolishedPair polished_pair(const MipProblem& p, const std::vector<double>& x, std::vector<double> y,
                           const std::vector<double>& perturbation, const PolishedPair* last_pair = nullptr) {
  PolishedPair best;
  const Index n = p.num_cols(), m = p.num_rows();
  if (static_cast<Index>(x.size()) != n) return best;
  y.resize(static_cast<size_t>(m), 0.0);
  for (const double v : x) {
    if (!std::isfinite(v)) return best;
  }
  for (const double v : y) {
    if (!std::isfinite(v)) return best;
  }
  const SparseMatrix Q = both_triangles(p);
  // With a perturbation s the pair is the optimum of the convex function below the objective that the bound comes from: in a
  // column with limits l and u it has 1/2 s (x - l)(x - u) more (0 at the ends and negative between them), in a column
  // without them 1/2 s (x - z)^2 more, z the point given. `tilt`: what this adds to the column's cost.
  std::vector<double> bend(static_cast<size_t>(n), 0.0), tilt = bend;
  if (!perturbation.empty()) {
    const DualGapTerms t(p, x, perturbation);
    for (Index j = 0; j < n; ++j) {
      bend[j] = t.concave[j];
      const double middle = 0.5 * t.lb[j] + 0.5 * t.ub[j];
      if (bend[j] > 0.0) tilt[j] = -bend[j] * (is_finite(t.lb[j]) && is_finite(t.ub[j]) ? middle : x[j]);
    }
  }
  // Reduced costs and activities of a point with the sizes of their terms.
  struct State {
    std::vector<double> d, dsize, act, asize;
    std::vector<Dd> exact;  // act
  };
  auto state = [&](const std::vector<Dd>& w, const std::vector<Dd>& u) {
    State s;
    add_qp_work(kDdWork * (static_cast<long long>(Q.nnz()) + 2LL * p.A.nnz() + 2LL * n + m));
    s.d.resize(static_cast<size_t>(n)), s.dsize = p.cost;
    for (double& v : s.dsize) v = std::abs(v);
    std::vector<Dd> act(static_cast<size_t>(m));
    s.asize.assign(static_cast<size_t>(m), 0.0);
    for (Index j = 0; j < n; ++j) {
      Dd d{p.cost[j]};
      d.add(tilt[j]), d.add_product(bend[j], w[j]);
      for (Index k = Q.begin(j); k < Q.end(j); ++k) {
        const Dd& v = w[Q.index[k]];
        d.add_product(Q.value[k], v), s.dsize[j] += std::abs(Q.value[k] * v.hi);
      }
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
        const Index i = p.A.index[k];
        d.add_product(-p.A.value[k], u[i]), s.dsize[j] += std::abs(p.A.value[k] * u[i].hi);
        act[i].add_product(p.A.value[k], w[j]), s.asize[i] += std::abs(p.A.value[k] * w[j].hi);
      }
      s.d[j] = d.hi + d.lo;
    }
    s.act.resize(static_cast<size_t>(m));
    for (Index i = 0; i < m; ++i) s.act[i] = act[i].hi + act[i].lo;
    s.exact = std::move(act);
    return s;
  };
  std::vector<Dd> w = widen(x), u = widen(y);
  State s = state(w, u);
  // The size of a column: what moves one of its rows, or its reduced cost, by all of its terms. Of a row dual: what moves the
  // reduced cost of one of its columns by all of its terms. Ratios to them are the same in any unit.
  std::vector<double> xsize(static_cast<size_t>(n), kInf), ysize(static_cast<size_t>(m), kInf);
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const double a = std::abs(p.A.value[k]);
      const Index i = p.A.index[k];
      if (a == 0.0) continue;
      double row = s.asize[i];
      for (const double side : {p.row_lb[i], p.row_ub[i]}) {
        if (is_finite(side)) row = std::max(row, std::abs(side));
      }
      xsize[j] = std::min(xsize[j], row / a);
      ysize[i] = std::min(ysize[i], s.dsize[j] / a);
    }
    for (Index k = Q.begin(j); k < Q.end(j); ++k) {
      if (Q.index[k] == j && Q.value[k] > 0.0) xsize[j] = std::min(xsize[j], s.dsize[j] / Q.value[k]);
    }
    for (const double v : {x[j], p.col_lb[j], p.col_ub[j]}) {
      if (is_finite(v)) xsize[j] = std::max(xsize[j] == kInf ? 0.0 : xsize[j], std::abs(v) < 1e8 ? std::abs(v) : 0.0);
    }
  }
  // The active set that the pair shows: a side is active if the distance to it is the smaller of the two ratios. (Both are 1
  // in a column with a cost only, whose size is its own: at its bound.)
  std::vector<signed char> col(static_cast<size_t>(n), 0), row(static_cast<size_t>(m), 0);
  auto ratio = [](double a, double size) { return size > 0.0 && is_finite(size) ? std::abs(a) / size : a == 0.0 ? 0.0 : 1.0; };
  for (Index j = 0; j < n; ++j) {
    const bool lower = x[j] - p.col_lb[j] <= p.col_ub[j] - x[j];
    const double t = lower ? p.col_lb[j] : p.col_ub[j];
    if (!is_finite(t)) continue;
    if (p.col_lb[j] == p.col_ub[j] || x[j] == t ||
        ((lower ? s.d[j] : -s.d[j]) > 0.0 && ratio(x[j] - t, xsize[j]) <= ratio(s.d[j], s.dsize[j]))) {
      col[j] = lower ? -1 : 1;
    }
  }
  for (Index i = 0; i < m; ++i) {
    const bool lower = s.act[i] - p.row_lb[i] <= p.row_ub[i] - s.act[i];
    const double t = lower ? p.row_lb[i] : p.row_ub[i];
    if (!is_finite(t)) continue;
    const double size = std::max(s.asize[i], std::abs(t));
    if (p.row_lb[i] == p.row_ub[i] || ((lower ? y[i] : -y[i]) > 0.0 && ratio(s.act[i] - t, size) < ratio(y[i], ysize[i]))) {
      row[i] = lower ? -1 : 1;
    }
  }
  if (last_pair) col = last_pair->col, row = last_pair->row;
  std::vector<Index> pos(static_cast<size_t>(n + m));
  for (int round = 0; round < 10 && !deadline_passed(); ++round) {
    const std::vector<signed char> used_col = col, used_row = row;
    // The equations of the active set: d_j = 0 in the columns between their bounds (the others are at theirs), the active
    // rows at their sides (the others without a dual). Solved by corrections to (w, u) with the factor of the matrix
    // [Q + s A'; A -s] scaled to entries of at most 1 and the residuals of the equations as they are. (s = 1e-9 lost a Q
    // of rank 1: the rows' pivots come first, A'A / s hides what Q has below 1e-7, and the corrections ran off.)
    constexpr double kShift = 1e-7;
    for (Index j = 0; j < n; ++j) {
      if (col[j] != 0) w[j] = Dd{col[j] < 0 ? p.col_lb[j] : p.col_ub[j]};
    }
    for (Index i = 0; i < m; ++i) {
      if (row[i] == 0) u[i] = Dd{};
    }
    Index size = 0;
    for (Index j = 0; j < n; ++j) pos[j] = col[j] == 0 ? size++ : -1;
    const Index free_cols = size;
    for (Index i = 0; i < m; ++i) pos[n + i] = row[i] != 0 ? size++ : -1;
    if (size > 0) {
      std::vector<Index> start{0}, index;
      std::vector<double> value;
      for (Index j = 0; j < n; ++j) {
        if (pos[j] < 0) continue;
        index.push_back(pos[j]), value.push_back(bend[j]);
        const size_t diag = value.size() - 1;
        for (Index k = Q.begin(j); k < Q.end(j); ++k) {
          const Index i = Q.index[k];
          if (i == j) value[diag] += Q.value[k];
          else if (i > j && pos[i] >= 0) index.push_back(pos[i]), value.push_back(Q.value[k]);
        }
        for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
          const Index i = n + p.A.index[k];
          if (pos[i] >= 0) index.push_back(pos[i]), value.push_back(p.A.value[k]);
        }
        start.push_back(static_cast<Index>(index.size()));
      }
      for (Index c = free_cols; c < size; ++c) {
        index.push_back(c), value.push_back(0.0);
        start.push_back(static_cast<Index>(index.size()));
      }
      std::vector<double> scale(static_cast<size_t>(size), 1.0), largest(static_cast<size_t>(size));
      for (int pass = 0; pass < 10; ++pass) {
        std::fill(largest.begin(), largest.end(), 0.0);
        for (Index c = 0; c < size; ++c) {
          for (Index k = start[c]; k < start[c + 1]; ++k) {
            const double v = std::abs(value[k]) * scale[c] * scale[index[k]];
            largest[c] = std::max(largest[c], v), largest[index[k]] = std::max(largest[index[k]], v);
          }
        }
        for (Index c = 0; c < size; ++c) {
          if (largest[c] > 0.0) scale[c] /= std::sqrt(largest[c]);
        }
      }
      for (Index c = 0; c < size; ++c) {
        for (Index k = start[c]; k < start[c + 1]; ++k) value[k] *= scale[c] * scale[index[k]];
        value[start[c]] += c < free_cols ? kShift : -kShift;
      }
      std::vector<int8_t> signs(static_cast<size_t>(size), 1);
      std::fill(signs.begin() + free_cols, signs.end(), static_cast<int8_t>(-1));
      SparseCholesky chol;
      chol.count_work = qp_work_on();
      chol.dynamic_reg = kShift;
      chol.nnz_limit = 20000000;
      if (!chol.analyze(size, start, index, nullptr, &signs) || !chol.factorize(value)) break;
      std::vector<double> rhs(static_cast<size_t>(size));
      double last = kInf;
      std::vector<Dd> kept_w = w, kept_u = u;
      // The residuals relative to the largest size that their terms had: a dual whose value is 0 is all residual, always.
      std::vector<double> dsize(static_cast<size_t>(n), 0.0), asize(static_cast<size_t>(m), 0.0);
      for (int step = 0; step < 30 && !deadline_passed(); ++step) {
        s = state(w, u);
        for (Index j = 0; j < n; ++j) dsize[j] = std::max(dsize[j], s.dsize[j]);
        for (Index i = 0; i < m; ++i) asize[i] = std::max(asize[i], s.asize[i]);
        double worst = 0.0;
        for (Index j = 0; j < n; ++j) {
          if (pos[j] >= 0) rhs[pos[j]] = -s.d[j] * scale[pos[j]], worst = std::max(worst, ratio(s.d[j], dsize[j]));
        }
        for (Index i = 0; i < m; ++i) {
          if (pos[n + i] < 0) continue;
          const double side = row[i] < 0 ? p.row_lb[i] : p.row_ub[i];
          const double off = (side - s.exact[i].hi) - s.exact[i].lo;
          rhs[pos[n + i]] = off * scale[pos[n + i]];
          worst = std::max(worst, ratio(off, std::max(asize[i], std::abs(side))));
        }
        if (!(worst < last)) break;
        kept_w = w, kept_u = u;
        if (worst <= 1e-28 || (step > 5 && worst > 0.5 * last)) break;
        last = worst;
        chol.solve(rhs);
        for (Index j = 0; j < n; ++j) {
          if (pos[j] >= 0) w[j].add(scale[pos[j]] * rhs[pos[j]]);
        }
        for (Index i = 0; i < m; ++i) {
          if (pos[n + i] >= 0) u[i].add(-scale[pos[n + i]] * rhs[pos[n + i]]);
        }
      }
      w = std::move(kept_w), u = std::move(kept_u);
    }
    s = state(w, u);
    // What contradicts the active set: a column outside its bounds or a row outside its sides joins it; a reduced cost or a
    // row dual of the wrong sign leaves it.
    std::vector<double> inside(static_cast<size_t>(n));
    bool changed = false;
    for (Index j = 0; j < n; ++j) {
      inside[j] = std::clamp(w[j].hi, p.col_lb[j], p.col_ub[j]);
      if (col[j] == 0) {
        if (std::abs(w[j].hi - inside[j]) > 1e-12 * std::abs(inside[j])) {
          col[j] = w[j].hi < inside[j] ? -1 : 1;
          changed = true;
        }
      } else if (p.col_lb[j] != p.col_ub[j] && (col[j] < 0 ? s.d[j] : -s.d[j]) < -1e-12 * s.dsize[j]) {
        col[j] = 0;
        changed = true;
      }
    }
    for (Index i = 0; i < m; ++i) {
      if (p.row_lb[i] == p.row_ub[i]) continue;
      if (row[i] != 0) {
        if ((row[i] < 0 ? u[i].hi : -u[i].hi) < 0.0) row[i] = 0, changed = true;
      } else {
        const double below = p.row_lb[i] - s.act[i], above = s.act[i] - p.row_ub[i];
        if (std::max(below, above) > 1e-12 * s.asize[i]) row[i] = below > above ? -1 : 1, changed = true;
      }
    }
    if (p.max_violation(inside) <= 1e-6) {
      // The tangent at w itself, which no double may hold, with the duals as they are.
      DualGapTerms t(p, inside, perturbation);
      std::vector<Dd> duals = u;
      for (Index i = 0; i < m; ++i) duals[i] = t.valid(i, duals[i]);
      t.tangent_at(w);
      const QpDualGap g = t.gap(duals);
      if (g.gap < best.gap.gap) {
        best.gap = g, best.x = inside, best.w = w, best.col = used_col, best.row = used_row;
        best.y.resize(static_cast<size_t>(m));
        for (Index i = 0; i < m; ++i) best.y[i] = duals[i].hi;
        best.u = std::move(duals);
      }
    }
    if (!changed) break;
  }
  return best;
}

// A shift of Q's diagonal that makes it convex and costs little in p's box: in a column of the width r a shift s takes at
// most s r^2 / 8 from the bound, so a narrow column gets what costs `budget`, and the wide ones the least that does it
// with that, at most `perturbation`.
std::vector<double> sparing_shift(const MipProblem& p, const std::vector<double>& perturbation, double budget) {
  const Index n = p.num_cols();
  std::vector<double> lb, ub, diag(static_cast<size_t>(n), 0.0), shift(static_cast<size_t>(n));
  implied_bounds(p, lb, ub);
  std::vector<Index> I, J;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.Q.begin(j); k < p.Q.end(j); ++k) {
      if (p.Q.index[k] == j) diag[j] += p.Q.value[k];
      I.push_back(p.Q.index[k]), J.push_back(j), V.push_back(p.Q.value[k]);
    }
  }
  const size_t entries = V.size();
  // MILP_QP_SHIFT_MARGIN (qp_shift_margin): check_convexity calls a matrix convex and not perturbed when it factorizes
  // with 1e-10 of its diagonal added, so a shift that passes can leave Q + diag(shift) indefinite by that much, and the
  // bound taken with it is above the minimum by up to 1e-10 d_j r_j^2 / 8 per column: in T-0798's boxes of width 2,000
  // that was 1e-4, above the optimum of 73 #88 (T-0862). With the margin 2e-10 of the diagonal is taken off first:
  // what passes is semidefinite with about 1e-10 to spare.
  const double margin = qp_shift_margin() ? 2e-10 : 0.0;
  auto enough = [&](double least) {
    I.resize(entries), J.resize(entries), V.resize(entries);
    for (Index j = 0; j < n; ++j) {
      const double r = std::max(0.0, ub[j] - lb[j]);
      shift[j] = perturbation[j];
      if (!(diag[j] > 0.0) || !(perturbation[j] > 0.0)) {
        if (margin > 0.0 && diag[j] > 0.0) I.push_back(j), J.push_back(j), V.push_back(-margin * diag[j]);
        continue;
      }
      const double narrow = std::min(1e-2 * diag[j], r > 0.0 ? 8.0 * (budget / r) / r : kInf);
      shift[j] = std::max(narrow, std::min(least * diag[j], perturbation[j]));
      I.push_back(j), J.push_back(j), V.push_back(shift[j] - margin * (diag[j] + shift[j]));
    }
    const ConvexityResult cv = check_convexity(SparseMatrix::from_triplets(n, n, J, I, V));
    return cv.convex && !cv.perturbed;
  };
  // Between two powers of 10 the loss is up to 10 times what it has to be.
  double low = 1e-11, high = 0.0;
  if (!enough(0.0)) {
    for (high = 1e-10; high < 5e-7 && !enough(high); high *= 10.0) low = high;
    for (int halving = 0; halving < 3; ++halving) {
      const double middle = std::sqrt(low * high);
      (enough(middle) ? high : low) = middle;
    }
    if (!enough(high)) {
      for (Index j = 0; j < n; ++j) shift[j] = std::max(shift[j], perturbation[j]);
    }
  }
  return shift;
}

}  // namespace

int qp_defect_level() {
  const char* e = std::getenv("MILP_QP_DEFECT");
  return e && *e ? std::atoi(e) : 1;
}

bool qp_shift_margin() {
  const char* e = std::getenv("MILP_QP_SHIFT_MARGIN");
  return !(e && *e) || std::atoi(e) > 0 || qp_defect_level() > 0;
}

QpDualGap qp_polish(const MipProblem& p, std::vector<double>& x, std::vector<double>& y, const std::vector<double>& perturbation) {
  PolishedPair at = polished_pair(p, x, y, perturbation);
  if (!(at.gap.gap < kInf)) return at.gap;
  const double given = qp_objective_dd(p, x);
  double best = qp_objective_dd(p, at.x), bound = best - at.gap.gap;
  std::vector<double> best_x = at.x, best_y = at.y;
  QpDualGap gap = at.gap;
  // A Q that is convex only up to the perturbation: the bound is less by what that can be in the box. But with the gap known
  // only a small part of the box can have a better point, and there it is much less.
  const double scale = std::max(1.0, std::abs(best)), aim = 0.1 * kQpGapTol * scale;
  if (!perturbation.empty() && gap.unlimited == 0) {
    MipProblem q = p;
    std::vector<double> shift = perturbation;
    {
      // The pair given can be the closer one: with a wide box the optimum is far from that of the function below it.
      const DualGapTerms t(p, x, perturbation);
      std::vector<Dd> u = widen(y);
      u.resize(static_cast<size_t>(p.num_rows()));
      for (Index i = 0; i < p.num_rows(); ++i) u[i] = t.valid(i, u[i]);
      const QpDualGap g = t.gap(u);
      if (g.gap < at.gap.gap) {
        at.gap = g, at.x = x, at.y = y, at.w = widen(x), at.u = std::move(u), at.col.clear(), at.row.clear();
        if (given - g.gap > bound) bound = given - g.gap, gap = g;
      }
    }
    for (int round = 0; round < 8 && best - bound > aim; ++round) {
      MipProblem part = q;
      {
        DualGapTerms t(q, at.x, shift);
        t.tangent_at(at.w);
        t.narrow(at.u, at.gap.gap * (1.0 + 1e-9) + 1e-12 * scale, part);
      }
      q = std::move(part);
      shift = sparing_shift(q, perturbation, aim / std::max<Index>(1, p.num_cols()));
      PolishedPair next = polished_pair(q, at.x, at.y, shift, at.col.empty() ? nullptr : &at);
      if (!(next.gap.gap < kInf)) break;
      // No point beyond q is better than at.x.
      const double value = qp_objective_dd(p, next.x), part_bound = std::min(best, value - next.gap.gap);
      const bool better = part_bound > bound, much = best - part_bound < 0.5 * (best - bound);
      if (better) bound = part_bound, gap = next.gap;
      if (value < best) best = value, best_x = next.x, bound = std::min(bound, best);
      at = std::move(next);
      if (!much) break;
    }
  }
  y = std::move(best_y);
  // The point given can be the better one: these are the optima of a function below the objective.
  if (best <= given + 1e-9 * scale) x = std::move(best_x);
  else best = given;
  gap.gap = best - bound;
  return gap;
}

QpSolution solve_qp(const MipProblem& p, const std::vector<double>& lb, const std::vector<double>& ub,
                    const QpOptions& opt, const std::vector<double>& diag_shift) {
  Timer timer;
  QpSolution sol;
  const Index n = p.num_cols();
  SparseMatrix Q = p.Q;
  if (Q.num_major != n) Q = SparseMatrix::from_triplets(n, n, {}, {}, {});
  const bool as_read = opt.ray_as_read && !diag_shift.empty();
  const SparseMatrix Q_read = as_read ? Q : SparseMatrix();  // the direction's Q (QpOptions::ray_as_read)
  if (!diag_shift.empty()) {
    std::vector<Index> J, I;
    std::vector<double> V;
    for (Index j = 0; j < n; ++j) {
      for (Index k = Q.begin(j); k < Q.end(j); ++k) J.push_back(j), I.push_back(Q.index[k]), V.push_back(Q.value[k]);
      if (diag_shift[j] != 0.0) J.push_back(j), I.push_back(j), V.push_back(diag_shift[j]);
    }
    Q = SparseMatrix::from_triplets(n, n, J, I, V);
  }
  int feasible = -1;  // rows and bounds: 1 feasible, 0 infeasible (simplex), -1 not known
  auto remaining = [&] { return opt.time_limit - timer.elapsed(); };
  // Attempts: default settings, then without scaling on the augmented system. An optimal point that violates the rows
  // a little is kept for the case that the second attempt does no better.
  IpmResult kept;
  bool have_kept = false;
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (qp_work_stopped()) {
      sol.status = QpStatus::TimeLimit;
      return sol;
    }
    IpmOptions io;
    io.count_work = qp_work_on();
    io.tol = opt.tol;
    io.max_iterations = opt.max_iterations;
    io.time_limit = remaining();
    io.threads = opt.threads;
    io.log = opt.log;
    io.stop = opt.stop;
    io.log_offset = p.offset;
    io.log_sense = p.display_sense;
    io.gap_with_offset = true;
    if (attempt == 1) {
      io.scale = false;
      io.kkt = 2;
    }
    IpmResult r = ipm_solve(p.A, p.cost, lb, ub, p.row_lb, p.row_ub, io, &Q);
    sol.iterations += r.iterations;
    bool finite = r.status == IpmStatus::Optimal;
    for (double v : r.x) finite = finite && std::isfinite(v);
    if (r.status == IpmStatus::Optimal && !finite) r.status = IpmStatus::NumericalError;
    if (attempt == 1 && r.status != IpmStatus::Optimal && have_kept && r.status != IpmStatus::TimeLimit) {
      if (opt.log) opt.log->log(2, "QP: the second attempt ended with '%s': the first point\n", to_string(r.status));
      r = std::move(kept);
      r.approximate = true;
    }
    // A point that violates a row of the original problem (the barrier's measures are scaled) is not accepted;
    // the next attempt runs without scaling. Judged per row, by more than 1e-6 relative to the row's own side
    // (until v0.9: relative to the largest side of all rows, which let a row with a small side be violated
    // by 1e-6 x that largest side; QPLIB_9002 has sides up to 5e9).
    auto rel_violation = [&](const std::vector<double>& x) {
      std::vector<double> xc = x;
      for (Index j = 0; j < n; ++j) xc[j] = std::min(std::max(xc[j], lb[j]), ub[j]);
      return row_violation_rel(p, activities(p, xc));
    };
    const bool keep_first = attempt == 1 && r.approximate && have_kept;  // the first attempt's point, taken back above
    double rv = r.status == IpmStatus::Optimal && !keep_first ? rel_violation(r.x) : 0.0;
    if (rv > 1e-6) {
      // The projection onto the active rows often repairs it (then no retry is needed).
      std::vector<double> xp = r.x;
      for (Index j = 0; j < n; ++j) xp[j] = std::min(std::max(xp[j], lb[j]), ub[j]);
      polish_rows(p, lb, ub, xp, 1e-7);
      const std::vector<double> act = activities(p, xp);
      const double pv = row_violation_rel(p, act);
      if (pv <= 1e-6) {
        if (opt.log) opt.log->log(2, "QP: barrier point violated the rows by %.3g (relative), %.3g after the projection\n", rv, pv);
        r.x = std::move(xp);
        r.primal_infeas = row_violation(p, act);
        rv = pv;
      }
    }
    if (rv > 1e-6) {
      if (opt.log) opt.log->log(2, "QP: barrier point violates the rows by %.3g (relative); retrying\n", rv);
      if (attempt == 0 && rv <= 1e-4) kept = r, have_kept = true;
      continue;
    }
    if (r.status == IpmStatus::Optimal) {
      sol.x = r.x;
      sol.y = r.y;
      for (Index j = 0; j < n; ++j) sol.x[j] = std::min(std::max(sol.x[j], lb[j]), ub[j]);
      polish_rows(p, lb, ub, sol.x, 1e-7);
      sol.objective = p.objective(sol.x);
      sol.dual_bound = sol.objective - r.rel_gap * (1.0 + std::abs(sol.objective - p.offset));
      sol.approximate = r.approximate;
      double viol = 0.0;
      std::vector<double> act(static_cast<size_t>(p.num_rows()), 0.0);
      for (Index j = 0; j < n; ++j)
        for (Index k = p.A.begin(j); k < p.A.end(j); ++k) act[p.A.index[k]] += p.A.value[k] * sol.x[j];
      for (Index i = 0; i < p.num_rows(); ++i) viol = std::max({viol, p.row_lb[i] - act[i], act[i] - p.row_ub[i]});
      sol.primal_infeas = viol;
      sol.status = QpStatus::Optimal;
      return sol;
    }
    if (r.status == IpmStatus::TimeLimit || remaining() <= 0.0 || (opt.stop && opt.stop->load())) {
      sol.status = QpStatus::TimeLimit;
      return sol;
    }
    if (r.status == IpmStatus::PrimalInfeasible || r.status == IpmStatus::DualInfeasible) {
      if (!opt.confirm) {
        sol.status = r.status == IpmStatus::PrimalInfeasible ? QpStatus::Infeasible : QpStatus::InfeasibleOrUnbounded;
        return sol;
      }
      if (feasible < 0) feasible = lp_feasible(p, lb, ub, remaining());
      if (feasible == 0) {
        sol.status = QpStatus::Infeasible;
        return sol;
      }
      if (r.status == IpmStatus::DualInfeasible && feasible == 1) {
        const int ray = has_descent_ray(p, as_read ? Q_read : Q, lb, ub, remaining());
        if (ray == 1) {
          sol.status = QpStatus::Unbounded;
          return sol;
        }
      }
    }
    if (opt.log) opt.log->log(2, "QP: barrier attempt %d ended with '%s'\n", attempt + 1, to_string(r.status));
  }
  // Both attempts failed: an infeasible or unbounded problem often ends this way (the barrier's
  // divergence tests did not trigger); the simplex decides.
  if (opt.confirm && feasible < 0 && remaining() > 0.0) feasible = lp_feasible(p, lb, ub, remaining());
  const int ray = feasible == 1 && opt.confirm && remaining() > 0.0
                      ? has_descent_ray(p, as_read ? Q_read : Q, lb, ub, remaining())
                      : -1;
  if (opt.log) opt.log->log(2, "QP: simplex checks: feasible %d, descent ray %d\n", feasible, ray);
  sol.status = feasible == 0 ? QpStatus::Infeasible : ray == 1 ? QpStatus::Unbounded : QpStatus::NumericalError;
  return sol;
}

}  // namespace milp
