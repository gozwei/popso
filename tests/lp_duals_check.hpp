#pragma once
// An LP, a point and row duals, checked against the LP as read (T-1387): primal feasibility, dual feasibility and equal
// objectives, each as one relative number. Nothing of the solver's is used: the reduced costs are computed here from the
// duals, and every sum runs in double-double arithmetic (lp/exact_dot.hpp), so that a miss is the point's or the duals'
// and not the check's.
//
// The duals are in the model's sense, as SolveResult::row_dual: for a minimization y_i >= 0 pushes against the row's
// lower side, for a maximization against its upper one.

#include <algorithm>
#include <cmath>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/types.hpp"
#include "milp/lp/exact_dot.hpp"

namespace milp_test {

// A running sum kept as hi + lo, and the largest magnitude of its terms.
struct DdSum {
  double hi = 0.0, lo = 0.0, largest = 0.0;
  void add(double v) {
    const double s = hi + v;
    lo += milp::exact::two_sum_err(hi, v, s);
    hi = s;
    largest = std::max(largest, std::abs(v));
  }
  void add(double a, double b) {
    milp::exact::dot2_add(hi, lo, a, b);
    largest = std::max(largest, std::abs(a * b));
  }
  // The sum less v, rounded once.
  double minus(double v) const { return (hi - v) + (milp::exact::two_sum_err(hi, -v, hi - v) + lo); }
  double value() const { return hi + lo; }
};

struct LpDualsCheck {
  bool sizes = false;   // x and y have the LP's sizes and finite entries
  double primal = 0.0;  // largest miss of a row's side or a column's bound, relative to max(1, the side, its terms)
  double dual = 0.0;    // largest multiplier against an infinite side or bound, relative to max(1, the terms it is from)
  double gap = 0.0;     // |primal - dual objective| / max(1, |primal objective|)
  double primal_objective = 0.0, dual_objective = 0.0;  // in the model's sense, the offset included
  bool ok(double tol = 1e-6) const { return sizes && primal <= tol && dual <= tol && gap <= tol; }
};

inline LpDualsCheck check_lp_duals(const milp::Model& m, const std::vector<double>& x, const std::vector<double>& y) {
  using milp::Index;
  LpDualsCheck r;
  const Index n = m.num_cols(), rows = m.num_rows();
  if (static_cast<Index>(x.size()) != n || static_cast<Index>(y.size()) != rows) return r;
  for (double v : x) {
    if (!std::isfinite(v)) return r;
  }
  for (double v : y) {
    if (!std::isfinite(v)) return r;
  }
  r.sizes = true;
  const double sense = m.sense == milp::ObjSense::Maximize ? -1.0 : 1.0;  // to the minimization form
  // Multiplier z (minimization form) of a value in [lo, hi]: its term of the dual objective, or a dual miss.
  DdSum dual;
  const auto side = [&](double z, double lo, double hi, double scale) {
    if (z == 0.0) return;
    const double b = z > 0.0 ? lo : hi;
    if (milp::is_finite(b)) dual.add(z, b);
    else r.dual = std::max(r.dual, std::abs(z) / std::max(1.0, scale));
  };
  const auto miss = [&](const DdSum& v, double lo, double hi) {
    const double scale = std::max(1.0, v.largest);
    if (milp::is_finite(lo)) r.primal = std::max(r.primal, -v.minus(lo) / std::max(scale, std::abs(lo)));
    if (milp::is_finite(hi)) r.primal = std::max(r.primal, v.minus(hi) / std::max(scale, std::abs(hi)));
  };
  std::vector<DdSum> act(static_cast<size_t>(rows));
  DdSum primal;
  double largest_cost = 1.0;
  for (Index j = 0; j < n; ++j) {
    DdSum d, value;
    d.add(sense * m.obj[j]);
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
      const Index i = m.A.index[k];
      d.add(-sense * m.A.value[k], y[i]);
      act[i].add(m.A.value[k], x[j]);
    }
    primal.add(sense * m.obj[j], x[j]);
    value.add(x[j]);
    miss(value, m.col_lb[j], m.col_ub[j]);
    largest_cost = std::max(largest_cost, std::abs(m.obj[j]));
    // The duals are doubles: a basic column's d cannot come out below the last digits of its terms, and times a bound of
    // 1e9 those digits would be a gap of the check's own.
    const double z = d.value();
    if (std::abs(z) > 64 * 0x1p-53 * d.largest) side(z, m.col_lb[j], m.col_ub[j], d.largest);
  }
  for (Index i = 0; i < rows; ++i) {
    miss(act[i], m.row_lb[i], m.row_ub[i]);
    side(sense * y[i], m.row_lb[i], m.row_ub[i], largest_cost);
  }
  primal.add(sense * m.obj_offset);
  dual.add(sense * m.obj_offset);
  r.gap = std::abs(primal.minus(dual.hi) - dual.lo) / std::max(1.0, std::abs(primal.value()));
  r.primal_objective = sense * primal.value();
  r.dual_objective = sense * dual.value();
  return r;
}

}  // namespace milp_test
