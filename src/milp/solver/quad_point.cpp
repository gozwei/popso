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
#include "milp/solver/gap_check.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

namespace {

constexpr double kPointTol = 1e-6;
constexpr int kMaxRounds = 12;

// Every row's activity at x, summed without rounding error, and its largest term.
struct Activities {
  std::vector<double> value, largest;
};

Activities exact_activities(const Model& m, const std::vector<double>& x) {
  const size_t rows = static_cast<size_t>(m.num_rows());
  std::vector<ExactSum> sum(rows, ExactSum(0.0));
  Activities a;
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
  a.value.reserve(rows);
  for (const ExactSum& s : sum) a.value.push_back(s.value());
  return a;
}

// A row or bound missed by `miss` holds if its largest term is `size`. False for NaN.
bool within(double miss, double size) {
  return miss <= kPointTol + 4.0 * std::numeric_limits<double>::epsilon() * std::abs(size);
}

QuadPointMiss judge(const Model& m, const std::vector<double>& x, const Activities& a) {
  QuadPointMiss w;
  const auto take = [&](double miss, double size, Index row) {
    if (!within(miss, size)) w.holds = false;
    if (miss > w.miss) w.miss = miss, w.row = row;
  };
  for (Index i = 0; i < m.num_rows(); ++i) {
    take(std::max(m.row_lb[i] - a.value[i], a.value[i] - m.row_ub[i]), a.largest[i], i);
  }
  for (Index j = 0; j < m.num_cols(); ++j) take(std::max(m.col_lb[j] - x[j], x[j] - m.col_ub[j]), x[j], -1);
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
    const double miss = std::max(m.row_lb[i] - a.value[i], a.value[i] - m.row_ub[i]);
    holds[i] = within(miss, a.largest[i]);
    if (!holds[i]) unit = std::max(unit, row_size[i] * miss);
  }
  if (!(unit > 0.0) || !std::isfinite(unit)) return false;
  std::vector<double> lo(static_cast<size_t>(rows)), hi(static_cast<size_t>(rows));
  const auto set_sides = [&](double slack) {  // slack: how far a row may be missed after the movement
    for (Index i = 0; i < rows; ++i) {
      double l = m.row_lb[i] - a.value[i] - slack, u = m.row_ub[i] - a.value[i] + slack;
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
  return e && *e && *e != '0';
}

QuadPointMiss quad_point_miss(const Model& model, const std::vector<double>& x) {
  return judge(model, x, exact_activities(model, x));
}

bool bring_back_quad_point(const Model& model, std::vector<double>& x, double time_limit, QuadPointFix* fix) {
  const Timer timer;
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
    const Activities a = exact_activities(model, y);
    if (judge(model, y, a).holds) {
      x = std::move(y);
      return true;
    }
    const double left = time_limit - timer.elapsed();
    if (f.rounds == kMaxRounds || !(left > 0.0) || interrupted()) return false;
    if (!least_movement(model, fixed, a, left, y, f.pivots)) return false;
  }
}

void settle_quad_point(const Model& model, const SolverParams& params, SolveResult& r, const Timer& timer,
                       const Logger& log) {
  if (!quad_point_enabled() || !r.has_solution || !model.has_quadratic_rows() || model.has_logical()) return;
  const QuadPointMiss before = quad_point_miss(model, r.x);
  if (before.holds) return;
  const std::string where = before.row < 0                          ? "a bound"
                            : model.row_names[before.row].empty() ? "row " + std::to_string(before.row)
                                                                   : "row " + model.row_names[before.row];
  std::vector<double> x = r.x;
  QuadPointFix fix;
  // The time limit may be what ended the search: a second then, for a few pivots.
  const bool found = bring_back_quad_point(model, x, std::max(1.0, params.time_limit - timer.elapsed()), &fix);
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

}  // namespace milp
