#include "milp/solver/quad_point.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <utility>

#include "milp/core/exact_sum.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/qp/qp.hpp"
#include "milp/qp/qp_active.hpp"
#include "milp/qp/qp_work.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/gap_check.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

namespace {

constexpr double kPointTol = 1e-6;
constexpr int kMaxRounds = 12;
// least_miss_quad_point's active-set method: the most columns it is asked for (it is dense), and its work.
constexpr Index kDenseCols = 1000;
constexpr long long kDenseFlops = 2'000'000'000;
constexpr double kSettleFrom = 1e-3;  // a miss up to this may be the rounding of the point to doubles (settle)

// Every row's activity at x, summed without rounding error, and its largest term; below and above: how far the activity
// is below the row's lower side and above its upper one (row_lb - sum, sum - row_ub; positive: missed). With
// MILP_QP_BRING_BACK a finite side is subtracted inside the exact sum; without it from the sum rounded to a double, as
// before the switch, to the bit. exact: the switch, for `within` too. capped: MILP_QC_SIDE_CAP's rule, for `row_holds`.
struct Activities {
  std::vector<double> largest, below, above;
  bool exact = false, capped = false;
};

Activities exact_activities(const Model& m, const std::vector<double>& x, bool capped = false) {
  const size_t rows = static_cast<size_t>(m.num_rows());
  std::vector<ExactSum> sum(rows, ExactSum(0.0));
  Activities a;
  a.capped = capped;
  a.largest.assign(rows, 0.0);
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
      const Index i = m.A.index[k];
      sum[i].add_product(m.A.value[k], x[j]);
      a.largest[i] = std::max(a.largest[i], std::abs(m.A.value[k] * x[j]));
    }
  }
  for (size_t k = 0; k < m.qr_val.size(); ++k) {
    const Index i = m.qr_row[k];
    sum[i].add_product(m.qr_val[k], x[m.qr_i[k]], x[m.qr_j[k]]);
    a.largest[i] = std::max(a.largest[i], std::abs(m.qr_val[k] * x[m.qr_i[k]] * x[m.qr_j[k]]));
  }
  a.exact = quad_bring_back_enabled();
  a.below.resize(rows), a.above.resize(rows);
  for (size_t i = 0; i < rows; ++i) {
    const double value = sum[i].value(), lb = m.row_lb[i], ub = m.row_ub[i];
    a.below[i] = lb - value, a.above[i] = value - ub;
    if (!a.exact) continue;
    if (std::isfinite(lb)) {
      ExactSum d = sum[i];
      d.add(-lb);
      a.below[i] = -d.value();
    }
    if (std::isfinite(ub)) {
      ExactSum d = sum[i];
      d.add(-ub);
      a.above[i] = d.value();
    }
  }
  return a;
}

// A row or bound missed by `miss` holds if its largest term is `size`. False for NaN. exact (MILP_QP_BRING_BACK): 4 ulp
// of size itself, the answer's check's allowance (quad_answer.cpp); else 4 eps |size|, which is 4 to 8 ulp of it, so that
// a point held here and the check refused it (a row of terms of 1.9e11 missed by 1.5e-4: 1.7e-4 here, 1.2e-4 there).
bool within(double miss, double size, bool exact) {
  if (exact) {
    const double s = std::abs(size);
    return miss <= kPointTol + 4.0 * (std::nextafter(s, kInf) - s);
  }
  return miss <= kPointTol + 4.0 * std::numeric_limits<double>::epsilon() * std::abs(size);
}

// Row i holds: `within`, and capped by no more than 1e-6 (1 + |the side it misses|) either, whatever its terms' size.
bool row_holds(const Model& m, const Activities& a, Index i) {
  const double miss = std::max(a.below[i], a.above[i]);
  if (!within(miss, a.largest[i], a.exact)) return false;
  return !a.capped || miss <= kPointTol * (1.0 + std::abs(a.below[i] > a.above[i] ? m.row_lb[i] : m.row_ub[i]));
}

QuadPointMiss judge(const Model& m, const std::vector<double>& x, const Activities& a) {
  QuadPointMiss w;
  const auto take = [&](double miss, bool holds, Index row) {
    if (!holds) w.holds = false;
    if (miss > w.miss) w.miss = miss, w.row = row;
  };
  for (Index i = 0; i < m.num_rows(); ++i) take(std::max(a.below[i], a.above[i]), row_holds(m, a, i), i);
  for (Index j = 0; j < m.num_cols(); ++j) {
    const double miss = std::max(m.col_lb[j] - x[j], x[j] - m.col_ub[j]);
    take(miss, within(miss, x[j], a.exact), -1);
  }
  return w;
}

// The movement d from x that satisfies model's rows with the quadratic ones replaced by their tangents at x: the least sum
// of |d_j|, each column in a unit that makes the matrix's entries about 1, so that the model's units hardly matter, and
// weighted from 0.1 to 1.9 by what the direction does to the objective. The split d = up - down makes the slack
// basis dual feasible: the dual simplex pivots about once for a row missed.
// A row that holds within the tolerance is asked not to get worse, and one that misses to be met exactly: no movement may
// meet the first kind exactly (0.3333333 k = 1 with k = 3 an integer or a fixed column), and none has to. If no movement
// does that, half the tolerance is allowed to every row: rows can meet within the tolerance only.
bool least_movement(const Model& m, const std::vector<char>& fixed, const Activities& a, double time_limit,
                    std::vector<double>& x, long long& pivots) {
  const Index n = m.num_cols(), rows = m.num_rows();
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j) {
    if (fixed[j]) continue;
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) J.push_back(j), I.push_back(m.A.index[k]), V.push_back(m.A.value[k]);
  }
  for (size_t k = 0; k < m.qr_val.size(); ++k) {
    const Index i = m.qr_i[k], j = m.qr_j[k];
    if (!fixed[i]) J.push_back(i), I.push_back(m.qr_row[k]), V.push_back(m.qr_val[k] * x[j]);
    if (!fixed[j]) J.push_back(j), I.push_back(m.qr_row[k]), V.push_back(m.qr_val[k] * x[i]);
  }
  const SparseMatrix G = SparseMatrix::from_triplets(n, rows, J, I, V);  // the rows' gradients at x
  // Row and column sizes (Ruiz) that make the entries about 1, from the entries' terms before they cancel. A column whose
  // terms cancel in a gradient is near that row's minimum along it: it must not look like one that a small movement
  // serves, for the row's curvature then exceeds what the tangent gains (780005 #388: twelve rounds, no point).
  for (double& v : V) v = std::abs(v);
  const SparseMatrix S = SparseMatrix::from_triplets(n, rows, J, I, V);
  std::vector<double> row_size(static_cast<size_t>(rows), 1.0), col_size(static_cast<size_t>(n), 1.0);
  for (int pass = 0; pass < 8; ++pass) {
    std::vector<double> rmax(static_cast<size_t>(rows), 0.0), cmax(static_cast<size_t>(n), 0.0);
    for (Index j = 0; j < n; ++j) {
      for (Index k = S.begin(j); k < S.end(j); ++k) {
        const double v = S.value[k] * row_size[S.index[k]] * col_size[j];
        rmax[S.index[k]] = std::max(rmax[S.index[k]], v), cmax[j] = std::max(cmax[j], v);
      }
    }
    for (Index i = 0; i < rows; ++i) {
      if (rmax[i] > 0.0) row_size[i] /= std::sqrt(rmax[i]);
    }
    for (Index j = 0; j < n; ++j) {
      if (cmax[j] > 0.0) col_size[j] /= std::sqrt(cmax[j]);
    }
  }
  // The movement in units in which the worst miss is 1: the simplex method's tolerances are relative to that.
  double unit = 0.0;
  std::vector<char> holds(static_cast<size_t>(rows), 0);
  for (Index i = 0; i < rows; ++i) {
    const double miss = std::max(a.below[i], a.above[i]);
    holds[i] = row_holds(m, a, i);
    if (!holds[i]) unit = std::max(unit, row_size[i] * miss);
  }
  if (!(unit > 0.0) || !std::isfinite(unit)) return false;
  std::vector<double> lo(static_cast<size_t>(rows)), hi(static_cast<size_t>(rows));
  // -above is row_ub - sum to the bit: rounding to nearest is symmetric, and the sign of a zero is lost in + slack.
  const auto set_sides = [&](double slack) {  // slack: how far a row may be missed after the movement
    for (Index i = 0; i < rows; ++i) {
      double l = a.below[i] - slack, u = -a.above[i] + slack;
      if (holds[i]) l = std::min(l, 0.0), u = std::max(u, 0.0);
      const double f = row_size[i] / unit;
      lo[i] = is_finite(m.row_lb[i]) ? l * f : -kInf;
      hi[i] = is_finite(m.row_ub[i]) ? u * f : kInf;
    }
  };
  std::vector<Index> of;  // the LP's columns 2 t and 2 t + 1: column of[t] up and down
  J.clear(), I.clear(), V.clear();
  std::vector<double> ub;
  for (Index j = 0; j < n; ++j) {
    if (fixed[j] || G.begin(j) == G.end(j)) continue;
    const Index t = 2 * static_cast<Index>(of.size());
    of.push_back(j);
    for (Index k = G.begin(j); k < G.end(j); ++k) {
      const double v = G.value[k] * row_size[G.index[k]] * col_size[j];
      if (v == 0.0) continue;
      J.push_back(t), I.push_back(G.index[k]), V.push_back(v);
      J.push_back(t + 1), I.push_back(G.index[k]), V.push_back(-v);
    }
    const double f = 1.0 / (col_size[j] * unit);
    ub.push_back(is_finite(m.col_ub[j]) ? (m.col_ub[j] - x[j]) * f : kInf);
    ub.push_back(is_finite(m.col_lb[j]) ? (x[j] - m.col_lb[j]) * f : kInf);
  }
  if (of.empty()) return false;
  const std::vector<double> zero(ub.size(), 0.0);
  std::vector<double> cost(ub.size(), 1.0), slope(m.obj.begin(), m.obj.end());  // slope: the objective's gradient at x
  for (size_t k = 0; k < m.q_val.size(); ++k) {
    const Index i = m.q_row[k], j = m.q_col[k];
    slope[i] += m.q_val[k] * x[j];
    if (i != j) slope[j] += m.q_val[k] * x[i];
  }
  double steepest = 0.0;
  for (const Index j : of) steepest = std::max(steepest, std::abs(slope[j]) * col_size[j]);
  if (steepest > 0.0 && std::isfinite(steepest)) {
    const double f = (m.sense == ObjSense::Maximize ? -0.9 : 0.9) / steepest;
    for (size_t t = 0; t < of.size(); ++t) {
      const double tilt = f * slope[of[t]] * col_size[of[t]];
      cost[2 * t] += tilt, cost[2 * t + 1] -= tilt;
    }
  }
  const SparseMatrix M = SparseMatrix::from_triplets(static_cast<Index>(ub.size()), rows, J, I, V);
  const Timer timer;
  std::vector<double> d;
  for (const double slack : {0.0, 0.5 * kPointTol}) {
    set_sides(slack);
    DualSimplex lp;
    lp.load(M, cost, zero, ub, lo, hi);
    LpOptions opt;
    opt.time_limit = std::max(1e-3, time_limit - timer.elapsed());
    const LpStatus st = lp.solve(opt);
    pivots += lp.iterations();
    if (st == LpStatus::Optimal) {
      d = lp.col_values();
      break;
    }
    if (st != LpStatus::Infeasible) return false;
  }
  if (d.empty()) return false;
  for (size_t t = 0; t < of.size(); ++t) {
    const Index j = of[t];
    const double step = (d[2 * t] - d[2 * t + 1]) * col_size[j] * unit;
    if (!std::isfinite(step)) return false;
    x[j] = std::clamp(x[j] + step, m.col_lb[j], m.col_ub[j]);
  }
  return true;
}

}  // namespace

bool quad_point_enabled() {
  const char* e = std::getenv("MILP_QC_POINT");
  return !(e && *e == '0');
}

bool quad_bring_back_enabled() {
  const char* e = std::getenv("MILP_QP_BRING_BACK");
  return !e || !*e || std::strtol(e, nullptr, 10) > 0;  // on by default since T-0985
}

QuadPointMiss quad_point_miss(const Model& model, const std::vector<double>& x) {
  return judge(model, x, exact_activities(model, x));
}

bool quad_side_cap_enabled() {
  const char* e = std::getenv("MILP_QC_SIDE_CAP");
  return !e || !*e || std::strtol(e, nullptr, 10) > 0;  // on by default since T-1304
}

namespace {

// bring_back_quad_point; capped: until every row holds by MILP_QC_SIDE_CAP's rule.
bool bring_back(const Model& model, std::vector<double>& x, double time_limit, QuadPointFix* fix, bool capped) {
  const Timer timer;
  const QpRepairGrace grace;
  const Index n = model.num_cols();
  QuadPointFix local;
  QuadPointFix& f = fix ? *fix : local;
  std::vector<double> y = x;
  std::vector<char> fixed(static_cast<size_t>(n), 0);
  for (Index j = 0; j < n; ++j) {
    if (is_integral_type(model.col_type[j])) y[j] = std::round(y[j]);
    y[j] = std::clamp(y[j], model.col_lb[j], model.col_ub[j]);
    fixed[j] = is_integral_type(model.col_type[j]) || model.col_lb[j] == model.col_ub[j];
  }
  for (;; ++f.rounds) {
    const Activities a = exact_activities(model, y, capped);
    if (judge(model, y, a).holds) {
      x = std::move(y);
      return true;
    }
    const double left = time_limit - timer.elapsed();
    if (f.rounds == kMaxRounds || !(left > 0.0) || interrupted()) return false;
    if (!least_movement(model, fixed, a, left, y, f.pivots)) return false;
  }
}

// The last bit of least_miss_quad_point: a point of the reals rounded to doubles misses rows by the spacing of its values
// times their coefficients (6e4 and 2e6: 1e-5), however good it was. A column whose value has a fine spacing makes up for
// all of them: the one, of those with the finest steps in the most missed row, that leaves the least miss is moved to where
// that row is met, while that helps. True: every row and bound holds within 1e-6, summed exactly.
bool settle(const Model& model, const std::vector<Index>& of, double time_limit, std::vector<double>& x) {
  constexpr int kMoves = 8;
  constexpr size_t kTried = 32;
  const Timer timer;
  for (int move = 0;; ++move) {
    const Activities a = exact_activities(model, x);
    const QuadPointMiss now = judge(model, x, a);
    if (now.miss <= kPointTol) return true;
    if (move == kMoves || now.row < 0) return false;
    const Index i = now.row;
    const double by = a.above[i] >= a.below[i] ? -a.above[i] : a.below[i];  // what the row's value has to change by
    std::vector<double> slope(x.size(), 0.0);
    for (const Index j : of) {
      for (Index k = model.A.begin(j); k < model.A.end(j); ++k) {
        if (model.A.index[k] == i) slope[j] += model.A.value[k];
      }
    }
    for (size_t k = 0; k < model.qr_val.size(); ++k) {
      if (model.qr_row[k] != i) continue;
      slope[model.qr_i[k]] += model.qr_val[k] * x[model.qr_j[k]];
      slope[model.qr_j[k]] += model.qr_val[k] * x[model.qr_i[k]];
    }
    std::vector<std::pair<double, Index>> fine;  // the change of the row by one step of the column's value
    for (const Index j : of) {
      const double v = std::abs(x[j]);
      if (slope[j] != 0.0) fine.push_back({std::abs(slope[j]) * (std::nextafter(v, kInf) - v), j});
    }
    std::sort(fine.begin(), fine.end());
    if (fine.size() > kTried) fine.resize(kTried);
    double least = now.miss, to = 0.0;
    Index best = -1;
    for (const auto& [step, j] : fine) {
      if (timer.elapsed() > time_limit) return false;
      const double old = x[j], moved = std::clamp(old + by / slope[j], model.col_lb[j], model.col_ub[j]);
      if (moved == old || !std::isfinite(moved)) continue;
      x[j] = moved;
      const double miss = judge(model, x, exact_activities(model, x)).miss;
      x[j] = old;
      if (miss < least) least = miss, best = j, to = moved;
    }
    if (best < 0) return false;
    x[best] = to;
  }
}

}  // namespace

bool bring_back_quad_point(const Model& model, std::vector<double>& x, double time_limit, QuadPointFix* fix) {
  return bring_back(model, x, time_limit, fix, false);
}

bool least_miss_quad_point(const Model& model, std::vector<double>& x, double time_limit, QuadPointFix* fix) {
  const Timer timer;
  const DeadlineScope deadline(time_limit);  // seen inside the active-set method and qp_polish, which have no limit of their own
  const QpRepairGrace grace;
  const Index n = model.num_cols(), rows = model.num_rows();
  QuadPointFix local;
  QuadPointFix& f = fix ? *fix : local;
  std::vector<double> y = x;
  std::vector<Index> at(static_cast<size_t>(n), -1), of;  // the QP's columns: those that may move
  for (Index j = 0; j < n; ++j) {
    const bool whole = is_integral_type(model.col_type[j]);
    if (whole) {  // (clamped to a bound of 0.3 it would be 0.3; a bound may be missed by the tolerance)
      const double lo = std::ceil(model.col_lb[j] - kPointTol), hi = std::floor(model.col_ub[j] + kPointTol);
      if (!(lo <= hi)) return false;
      y[j] = std::clamp(std::round(y[j]), lo, hi);
    } else {
      y[j] = std::clamp(y[j], model.col_lb[j], model.col_ub[j]);
    }
    if (!whole &&model.col_lb[j] < model.col_ub[j]) at[j] = static_cast<Index>(of.size()), of.push_back(j);
  }
  const Index cols = static_cast<Index>(of.size());
  std::vector<char> quadratic(static_cast<size_t>(rows), 0);
  for (const Index i : model.qr_row) quadratic[i] = 1;
  double least = kInf, near = 1e-6;
  for (int stalled = 0;; ++f.rounds) {
    const Activities a = exact_activities(model, y);
    const double miss = judge(model, y, a).miss;
    if (miss <= kPointTol) {
      x = std::move(y);
      return true;
    }
    if (miss <= kSettleFrom) {
      std::vector<double> z = y;
      if (settle(model, of, time_limit - timer.elapsed(), z)) {
        x = std::move(z);
        return true;
      }
    }
    stalled = miss < 0.5 * least ? 0 : stalled + 1;
    least = std::min(least, miss);
    const double left = time_limit - timer.elapsed();
    if (f.rounds == kMaxRounds || stalled > 3 || cols == 0 || !(left > 0.0) || interrupted()) return false;
    // The quadratic row that is missed most; none: the first, whose value then only has to stay low.
    Index r = -1;
    for (Index i = 0; i < rows; ++i) {
      if (quadratic[i] && (r < 0 || std::max(a.below[i], a.above[i]) > std::max(a.below[r], a.above[r]))) r = i;
    }
    if (r < 0) return false;
    const double sign = a.above[r] >= a.below[r] ? 1.0 : -1.0;
    // Gradients of the rows at y; the QP's columns are the movement in units of `unit`, about as far as the misses ask.
    std::vector<Index> J, I, QJ, QI;
    std::vector<double> V, QV, cost(static_cast<size_t>(cols), 0.0);
    double curved = 0.0, steep = 0.0;
    for (Index t = 0; t < cols; ++t) {
      for (Index k = model.A.begin(of[t]); k < model.A.end(of[t]); ++k) {
        const Index i = model.A.index[k];
        if (i == r) cost[t] += sign * model.A.value[k];
        else J.push_back(t), I.push_back(i), V.push_back(model.A.value[k]);
        steep = std::max(steep, std::abs(model.A.value[k]));
      }
    }
    for (size_t k = 0; k < model.qr_val.size(); ++k) {
      const Index i = model.qr_i[k], j = model.qr_j[k], s = at[i], t = at[j];
      const double v = model.qr_val[k];
      if (model.qr_row[k] != r) {
        if (s >= 0) J.push_back(s), I.push_back(model.qr_row[k]), V.push_back(v * y[j]);
        if (t >= 0) J.push_back(t), I.push_back(model.qr_row[k]), V.push_back(v * y[i]);
        continue;
      }
      if (s >= 0) cost[s] += sign * v * y[j];
      if (t >= 0) cost[t] += sign * v * y[i];
      if (s < 0 || t < 0) continue;
      QJ.push_back(std::min(s, t)), QI.push_back(std::max(s, t)), QV.push_back(sign * v * (s == t ? 2.0 : 1.0));
      curved = std::max(curved, std::abs(v));
    }
    if (!(curved > 0.0)) return false;
    double unit = std::sqrt(miss / curved);
    if (steep > 0.0) unit = std::max(unit, miss / steep);
    if (!(unit > 0.0) || !std::isfinite(unit)) return false;
    // Every row and the objective by the power of two that makes its largest entry about 1.
    const auto down = [](double v) { return v > 0.0 && std::isfinite(v) ? std::ldexp(1.0, -std::ilogb(v)) : 1.0; };
    std::vector<double> by(static_cast<size_t>(rows), 0.0);
    for (size_t k = 0; k < V.size(); ++k) by[I[k]] = std::max(by[I[k]], std::abs(V[k]));
    for (double& v : by) v = down(v);
    for (size_t k = 0; k < V.size(); ++k) V[k] *= by[I[k]];
    MipProblem q;
    q.Q = SparseMatrix::from_triplets(cols, cols, QJ, QI, QV);
    if (!check_convexity(q.Q).convex) return false;
    q.A = SparseMatrix::from_triplets(cols, rows, J, I, V);
    q.cost = std::move(cost);
    double big = curved;
    for (double& c : q.cost) c /= unit, big = std::max(big, std::abs(c));
    const double scale = down(big);
    for (double& c : q.cost) c *= scale;
    for (double& v : QV) v *= scale;
    curved *= scale;
    q.is_int.assign(static_cast<size_t>(cols), 0);
    q.row_lb.assign(static_cast<size_t>(rows), -kInf), q.row_ub.assign(static_cast<size_t>(rows), kInf);
    // At first the other rows are met exactly, then (the doubles near the point may not do) within half the tolerance.
    const double slack = f.rounds < 4 ? 0.0 : 0.5 * kPointTol;
    for (Index i = 0; i < rows; ++i) {
      if (i == r) continue;
      if (is_finite(model.row_lb[i])) q.row_lb[i] = (a.below[i] - slack) / unit * by[i];
      if (is_finite(model.row_ub[i])) q.row_ub[i] = (slack - a.above[i]) / unit * by[i];
    }
    for (const Index j : of) {
      q.col_lb.push_back(is_finite(model.col_lb[j]) ? (model.col_lb[j] - y[j]) / unit : -kInf);
      q.col_ub.push_back(is_finite(model.col_ub[j]) ? (model.col_ub[j] - y[j]) / unit : kInf);
    }
    // With a little of |d|^2: the row says nothing about some directions, and no movement is wanted there. It vanishes with
    // d, so more of it, where neither method has an answer with less, costs rounds and not the point.
    QpSolution s;
    const size_t terms = QV.size();
    for (;; near *= 1e3) {
      QJ.resize(terms), QI.resize(terms), QV.resize(terms);
      for (Index t = 0; t < cols; ++t) QJ.push_back(t), QI.push_back(t), QV.push_back(near * curved);
      q.Q = SparseMatrix::from_triplets(cols, cols, QJ, QI, QV);
      QpOptions opt;
      opt.time_limit = time_limit - timer.elapsed();
      if (!(opt.time_limit > 0.0)) return false;
      // The active-set method first: it starts from no movement, and the barrier often has no answer for a movement that is
      // small beside the room in the other rows.
      if (cols <= kDenseCols) {
        const std::vector<double> rest(static_cast<size_t>(cols), 0.0);
        const ActiveSetResult found = ActiveSetQp(q, {}).solve(q.col_lb, q.col_ub, {}, rest, kDenseFlops);
        f.pivots += found.iterations;
        if (found.status == ActiveSetResult::Status::Optimal) {
          s.x = found.x, s.y = found.y;
          break;
        }
      }
      s = solve_qp(q, q.col_lb, q.col_ub, opt);
      f.pivots += s.iterations;
      if (s.status == QpStatus::Optimal) break;
      if (s.status == QpStatus::Infeasible || near > 1e-2) return false;
    }
    qp_polish(q, s.x, s.y);  // (the barrier's point is within 1e-8 of the data only)
    for (Index t = 0; t < cols; ++t) {
      const Index j = of[t];
      if (!std::isfinite(s.x[t])) return false;
      y[j] = std::clamp(y[j] + s.x[t] * unit, model.col_lb[j], model.col_ub[j]);
    }
  }
}

namespace {

// The worst miss of a quadratic row at x, the row summed without rounding error and nothing allowed for its terms' size.
double quad_rows_miss(const Model& m, const std::vector<double>& x) {
  const Activities a = exact_activities(m, x);
  double worst = 0.0;
  for (const Index i : m.qr_row) worst = std::max({worst, a.below[i], a.above[i]});
  return worst;
}

std::string name_of(const Model& m, Index row) {
  return m.row_names[row].empty() ? "row " + std::to_string(row) : "row " + m.row_names[row];
}

// MILP_CONIC_INFEAS: the row that x breaks most, relative to 1 + |its side|, summed without rounding error and nothing
// allowed for its terms' size. A miss that is not a number counts as infinite.
struct SideMiss {
  double miss = 0.0, relative = 0.0;
  Index row = -1;
};
SideMiss worst_side_miss(const Model& m, const std::vector<double>& x) {
  const Activities a = exact_activities(m, x);
  SideMiss w;
  const auto take = [&](double miss, double side, Index row) {
    if (!std::isfinite(side) || miss <= 0.0) return;
    if (std::isnan(miss)) miss = kInf;
    const double relative = miss / (1.0 + std::abs(side));
    if (relative > w.relative) w = {miss, relative, row};
  };
  for (Index i = 0; i < m.num_rows(); ++i) take(a.below[i], m.row_lb[i], i), take(a.above[i], m.row_ub[i], i);
  return w;
}

void correct_point(const Model& model, const SolverParams& params, SolveResult& r, const Timer& timer,
                   const Logger& log) {
  const bool capped = quad_side_cap_enabled();
  const QuadPointMiss before = judge(model, r.x, exact_activities(model, r.x, capped));
  if (before.holds) return;
  if (capped && quad_point_miss(model, r.x).holds) {
    const SideMiss w = worst_side_miss(model, r.x);
    log.log(1, "The point breaks %s by %.3g, %.3g of 1 + |side|, within the rounding of its terms only (MILP_QC_SIDE_CAP)\n",
            name_of(model, w.row).c_str(), w.miss, w.relative);
  }
  const std::string where = before.row < 0 ? "a bound" : name_of(model, before.row);
  std::vector<double> x = r.x;
  QuadPointFix fix;
  // The time limit may be what ended the search: a second then, for a few pivots.
  const bool found = bring_back(model, x, std::max(1.0, params.time_limit - timer.elapsed()), &fix, capped);
  r.stats.lp_iterations += fix.pivots;
  if (!found) {
    log.log(1, "WARNING: the point misses %s by %.3g, and no point that holds was found next to it (MILP_QC_POINT; %d "
               "rounds, %lld pivots)%s\n",
            where.c_str(), before.miss, fix.rounds, fix.pivots,
            r.status == Status::Optimal ? ": the status is numerical trouble" : "");
    if (r.status == Status::Optimal) r.status = Status::NumericalError;
    return;
  }
  const double old = r.objective, sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  r.x = std::move(x);
  r.objective = r.oa_exact ? model.exact_objective_value(0, r.x) : model.objective_value(r.x);
  log.log(1, "The point missed %s by %.3g and was brought back (MILP_QC_POINT): now %.3g, %d rounds, %lld pivots; the "
             "objective moved by %.3g to %.10g\n",
          where.c_str(), before.miss, quad_point_miss(model, r.x).miss, fix.rounds, fix.pivots, sense * (r.objective - old),
          r.objective);
  // Better than the bound by more than the gap: one of the two is wrong, and nothing here says which.
  const double beyond = sense * (r.bound - r.objective), size = std::abs(r.objective);
  const bool contradicts = beyond > std::max({params.mip_abs_gap, params.mip_rel_gap * size, 1e-9 * std::max(1.0, size)});
  if (beyond > 0.0) r.bound = r.objective;
  // A gap that was open before the correction has to be closed as well: the objective is a new one, and only the bound
  // vouches for it.
  if (r.status == Status::Optimal && (contradicts || gap_left_open(model, params, r))) {
    log.log(1, "WARNING: the corrected point's objective %.10g is not within the requested gap of the bound %.10g: the status "
               "is numerical trouble\n",
            r.objective, r.bound);
    r.status = Status::NumericalError;
  }
}

}  // namespace

void settle_quad_point(const Model& model, const SolverParams& params, SolveResult& r, const Timer& timer,
                       const Logger& log) {
  if (!r.has_solution || !model.has_quadratic_rows() || model.has_logical()) return;
  if (quad_point_enabled() || r.unbounded_refused) correct_point(model, params, r, timer, log);
  if (r.infeasible_refused && r.status == Status::Optimal) {
    const SideMiss w = worst_side_miss(model, r.x);
    if (w.relative > kPointTol) {
      log.log(1, "WARNING: after an infeasibility claim left open the point breaks %s by %.3g, %.3g of 1 + |side| "
                 "(MILP_CONIC_INFEAS): the status is numerical trouble\n",
              name_of(model, w.row).c_str(), w.miss, w.relative);
      r.status = Status::NumericalError;
    } else {
      log.log(1, "After an infeasibility claim left open the point holds every row within %.3g of 1 + |side| "
                 "(MILP_CONIC_INFEAS)\n",
              w.relative);
    }
  }
  if (!r.unbounded_refused || r.status != Status::Optimal) return;
  const double miss = quad_rows_miss(model, r.x);
  if (miss <= kPointTol) return;
  log.log(1, "WARNING: the point misses a quadratic row by %.3g, within the rounding of its terms only (MILP_QUAD_RAY): "
             "the status is numerical trouble\n",
          miss);
  r.status = Status::NumericalError;
}

QcTangentBound qc_tangent_bound(const Model& model, const std::vector<const QuadRow*>& rows, const std::vector<double>& x,
                                const std::vector<double>& y) {
  QcTangentBound out;
  const Index n = model.num_cols(), m = model.num_rows();
  if (static_cast<Index>(x.size()) != n || static_cast<Index>(y.size()) != m || static_cast<Index>(rows.size()) != m) {
    return out;
  }
  for (const double v : x) {
    if (!std::isfinite(v)) return out;
  }
  MipProblem p;
  if (!MipProblem::from_model(model, &p)) return out;
  for (Index j = 0; j < n; ++j) {
    if (p.is_int[j]) return out;
  }
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  std::vector<double> dual(static_cast<size_t>(m));  // p's minimization
  for (Index i = 0; i < m; ++i) dual[i] = sense * y[i];
  // The linear rows as they are; a quadratic row's coefficients are its tangent's, its upper side the tangent's side.
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (!rows[p.A.index[k]]) J.push_back(j), I.push_back(p.A.index[k]), V.push_back(p.A.value[k]);
    }
  }
  std::vector<double> grad(static_cast<size_t>(n), 0.0), own(static_cast<size_t>(n), 0.0);
  std::vector<std::pair<Index, double>> coef, g;
  auto inside = [n](Index j) { return j >= 0 && j < n; };
  for (Index i = 0; i < m; ++i) {
    const QuadRow* q = rows[i];
    if (!q) continue;
    bool ours = true;  // every column the row's own one (the tangent is in the model's columns)
    for (const Index j : q->idx) ours = ours && inside(j);
    for (size_t k = 0; k < q->qc.size(); ++k) ours = ours && inside(q->qi[k]) && inside(q->qj[k]);
    for (const auto& part : q->cone_a)
      for (const auto& e : part) ours = ours && inside(e.first);
    for (const auto& e : q->cone_h) ours = ours && inside(e.first);
    if (!ours) return out;
    const double yi = dual[i];
    dual[i] = 0.0;
    p.row_lb[i] = -kInf;
    p.row_ub[i] = kInf;
    double rhs = 0.0;
    if (!q->linearize(x.data(), grad, coef, rhs)) continue;  // no tangent there: the row is left out, a relaxation still
    // y_i multiplies the row's own gradient at x; the tangent's dual is its part along the tangent's coefficients (the same
    // up to the sign for a convex row, 1 / (2 h(x)) of it for a cone's norm form g(x) = |A x + b| - h(x)).
    q->gradient(x.data(), grad, g);
    for (const auto& [j, v] : g) own[j] = v;
    double along = 0.0, norm2 = 0.0;
    for (const auto& [j, v] : coef) along += own[j] * v, norm2 += v * v;
    for (const auto& [j, v] : g) own[j] = 0.0;
    for (const auto& [j, v] : coef) J.push_back(j), I.push_back(i), V.push_back(v);
    p.row_ub[i] = rhs;
    if (norm2 > 0.0 && std::isfinite(along / norm2)) dual[i] = yi * along / norm2;
  }
  p.A = SparseMatrix::from_triplets(n, m, J, I, V);
  std::vector<double> perturbation;
  if (p.Q.num_major > 0) {
    const ConvexityResult cv = check_convexity(p.Q, true);
    if (!cv.convex) return out;
    if (cv.perturbed) perturbation = cv.diag_shift;
  }
  // A bound of the objective with twice the shift is no bound for this one (qp_dual_gap's `unlimited`).
  auto bound_of = [&](const std::vector<double>& at, const QpDualGap& d) {
    return d.gap < kInf && d.unlimited == 0 ? p.objective(at) - std::max(0.0, d.gap) : -kInf;
  };
  const double f = p.objective(x);
  double bound = bound_of(x, qp_dual_gap(p, x, dual, perturbation));
  if (!(f - bound <= kQpGapTol * std::max(1.0, std::abs(f)))) {
    std::vector<double> xp = x, yp = dual;
    const QpDualGap d = qp_polish(p, xp, yp, perturbation);
    const double polished = bound_of(xp, d);
    if (polished > bound) bound = polished, out.polished = true;
  }
  if (!(bound > -kInf)) return out;
  out.proven = true;
  out.bound = sense * bound;
  out.gap = std::max(0.0, f - bound);
  return out;
}

QcTangentBound qc_priced_bound(const Model& model, const std::vector<const QuadRow*>& rows, const std::vector<double>& lo,
                               const std::vector<double>& hi, const std::vector<double>& x, const std::vector<double>& y) {
  QcTangentBound out;
  const Index n = model.num_cols(), m = model.num_rows();
  const auto fits = [](const auto& v, Index k) { return static_cast<Index>(v.size()) == k; };
  if (!fits(x, n) || !fits(lo, n) || !fits(hi, n) || !fits(y, m) || !fits(rows, m)) return out;
  for (const double v : x) {
    if (!std::isfinite(v)) return out;
  }
  MipProblem p;
  if (!MipProblem::from_model(model, &p)) return out;
  for (Index j = 0; j < n; ++j) {
    if (p.is_int[j]) return out;
  }
  const MipProblem own = p;  // for the objective of a point
  for (Index j = 0; j < n; ++j) {
    const double l = std::max(p.col_lb[j], lo[j]), u = std::min(p.col_ub[j], hi[j]);
    if (l <= u) p.col_lb[j] = l, p.col_ub[j] = u;
  }
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  std::vector<double> dual(static_cast<size_t>(m));  // p's minimization
  for (Index i = 0; i < m; ++i) dual[i] = sense * y[i];
  std::vector<Index> J, I, QJ, QI;
  std::vector<double> V, QV;
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      if (!rows[p.A.index[k]]) J.push_back(j), I.push_back(p.A.index[k]), V.push_back(p.A.value[k]);
    }
  }
  for (Index j = 0; j < p.Q.num_major; ++j) {
    for (Index k = p.Q.begin(j); k < p.Q.end(j); ++k) QJ.push_back(j), QI.push_back(p.Q.index[k]), QV.push_back(p.Q.value[k]);
  }
  const auto inside = [n](Index j) { return j >= 0 && j < n; };
  std::vector<double> multiplier(static_cast<size_t>(m), 0.0);  // of a priced row g(x) <= 0, >= 0
  for (Index i = 0; i < m; ++i) {
    const QuadRow* q = rows[i];
    if (!q) continue;
    for (const Index j : q->idx) {
      if (!inside(j)) return out;
    }
    for (size_t k = 0; k < q->qc.size(); ++k) {
      if (!inside(q->qi[k]) || !inside(q->qj[k])) return out;
    }
    p.row_lb[i] = -kInf, p.row_ub[i] = kInf;
    const double yi = dual[i];
    dual[i] = 0.0;
    if (q->cone) return out;  // not convex as it is written: the tangents' bound
    const double dir = is_finite(q->hi) ? 1.0 : -1.0, by = std::max(0.0, -dir * yi);
    if (!(by > 0.0) || !is_finite(dir > 0.0 ? q->hi : q->lo)) continue;
    multiplier[i] = by;
    for (size_t k = 0; k < q->idx.size(); ++k) p.cost[q->idx[k]] += by * dir * q->val[k];
    for (size_t k = 0; k < q->qc.size(); ++k) {
      const Index a = std::max(q->qi[k], q->qj[k]), b = std::min(q->qi[k], q->qj[k]);
      QI.push_back(a), QJ.push_back(b), QV.push_back(by * dir * (a == b ? 2.0 : 1.0) * q->qc[k]);
    }
  }
  p.A = SparseMatrix::from_triplets(n, m, J, I, V);
  p.Q = SparseMatrix::from_triplets(n, n, QJ, QI, QV);
  std::vector<double> perturbation;
  if (p.Q.nnz() > 0) {
    const ConvexityResult cv = check_convexity(p.Q, true);
    if (!cv.convex) return out;
    if (cv.perturbed) perturbation = cv.diag_shift;
  }
  // The priced objective at a point is the model's less what the multipliers take for the slack of their rows.
  const auto bound_of = [&](const std::vector<double>& at, const QpDualGap& d) {
    if (!(d.gap < kInf) || d.unlimited != 0) return -kInf;
    ExactSum slack(0.0);
    for (Index i = 0; i < m; ++i) {
      if (!(multiplier[i] > 0.0)) continue;
      const QuadRow& q = *rows[i];
      const double dir = is_finite(q.hi) ? 1.0 : -1.0;
      ExactSum s(dir > 0.0 ? q.hi : -q.lo);
      for (size_t k = 0; k < q.idx.size(); ++k) s.add_product(-dir * q.val[k], at[q.idx[k]]);
      for (size_t k = 0; k < q.qc.size(); ++k) s.add_product(-dir * q.qc[k], at[q.qi[k]], at[q.qj[k]]);
      slack.add_product(multiplier[i], s.value());
    }
    return own.objective(at) - std::max(0.0, d.gap + slack.value());
  };
  const double f = own.objective(x);
  double bound = bound_of(x, qp_dual_gap(p, x, dual, perturbation, true));
  if (!(f - bound <= kQpGapTol * std::max(1.0, std::abs(f)))) {
    std::vector<double> xp = x, yp = dual;
    const QpDualGap d = qp_polish(p, xp, yp, perturbation);
    const double polished = bound_of(xp, d);
    if (polished > bound) bound = polished, out.polished = true;
  }
  if (!(bound > -kInf)) return out;
  out.proven = true;
  out.bound = sense * bound;
  out.gap = std::max(0.0, f - bound);
  return out;
}

}  // namespace milp
