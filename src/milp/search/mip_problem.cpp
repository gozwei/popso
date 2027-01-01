#include "milp/search/mip_problem.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "milp/core/exact_sum.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/qp/qp_work.hpp"

namespace milp {

namespace {

// The quadratic part of an exact epigraph row at x (QuadRow::exact), times `sign`, added to s. Products with a zero are
// left out, here and in linearize_exact: they change no bit of an ExactSum, whose two parts start at +0 and never
// become -0, and most of them are such (QPLIB_4270: 35 nonzeros in a solution of 1600 columns).
void add_quad(const QuadRow& q, const double* x, double sign, ExactSum& s) {
  for (size_t k = 0; k < q.qc.size(); ++k) {
    const double xi = x[q.qi[k]], xj = x[q.qj[k]];
    if (xi != 0.0 && xj != 0.0) s.add_product(sign * q.qc[k], xi, xj);
  }
}

ExactSum quad_sum(const QuadRow& q, const double* x) {
  ExactSum s(0.0);
  add_quad(q, x, 1.0, s);
  return s;
}

}  // namespace

double QuadRow::activity(const double* x) const {
  if (exact) {
    ExactSum e = quad_sum(*this, x);
    for (size_t k = 0; k < idx.size(); ++k) e.add_product(val[k], x[idx[k]]);
    return e.value();
  }
  double s = 0.0;
  for (size_t k = 0; k < idx.size(); ++k) s += val[k] * x[idx[k]];
  for (size_t k = 0; k < qc.size(); ++k) s += qc[k] * x[qi[k]] * x[qj[k]];
  return s;
}

double QuadRow::magnitude(const double* x) const {
  if (epigraph >= 0) return std::abs(x[epigraph]);
  double s = 0.0;
  for (size_t k = 0; k < idx.size(); ++k) s += std::abs(val[k] * x[idx[k]]);
  for (size_t k = 0; k < qc.size(); ++k) s += std::abs(qc[k] * x[qi[k]] * x[qj[k]]);
  return s;
}

double QuadRow::side_scale() const { return std::min(side_cap, std::max(1.0, std::abs(is_finite(hi) ? hi : lo))); }

double QuadRow::violation(const double* x) const {
  if (cone) {
    double r2 = cone_gamma;
    for (size_t m = 0; m < cone_a.size(); ++m) {
      double t = cone_b[m];
      for (const auto& [j, a] : cone_a[m]) t += a * x[j];
      r2 += t * t;
    }
    double hx = cone_h0, scale = std::max({1.0, std::abs(cone_h0), std::sqrt(cone_gamma)});
    for (const auto& [j, h] : cone_h) hx += h * x[j];
    for (const double b : cone_b) scale = std::max(scale, std::abs(b));
    return (std::sqrt(r2) - hx) / scale;
  }
  if (exact_miss) {
    const bool upper = is_finite(hi);
    const double sign = upper ? 1.0 : -1.0;
    ExactSum s(upper ? -hi : lo);
    for (size_t k = 0; k < idx.size(); ++k) s.add_product(sign * val[k], x[idx[k]]);
    add_quad(*this, x, sign, s);
    const double v = s.value() / side_scale();
    return std::isnan(v) ? kInf : v;
  }
  const double a = activity(x), scale = std::max(1.0, magnitude(x));
  return std::max((lo - a) / scale, (a - hi) / scale);
}

namespace {

// Adds v to grad[j], listing j in out on its first nonzero.
inline void grad_add(std::vector<double>& grad, std::vector<std::pair<Index, double>>& out, Index j, double v) {
  if (grad[j] == 0.0 && v != 0.0) out.emplace_back(j, 0.0);
  grad[j] += v;
}

// Moves the sums from grad into out (grad left zero) and drops the zeros.
void grad_collect(std::vector<double>& grad, std::vector<std::pair<Index, double>>& out) {
  for (auto& [j, v] : out) {
    v = grad[j];
    grad[j] = 0.0;
  }
  out.erase(std::remove_if(out.begin(), out.end(), [](const auto& e) { return e.second == 0.0; }), out.end());
}

}  // namespace

// The terms a row's sums run over; per term and evaluation about 0.5 ns (ExactSum: 1.1), a tangent's 1 (ExactSum: 2).
static long long row_terms(const QuadRow& q) {
  if (!q.cone) return static_cast<long long>(q.idx.size() + 2 * q.qc.size());
  long long w = static_cast<long long>(q.cone_a.size() + q.cone_h.size());
  for (const auto& a : q.cone_a) w += static_cast<long long>(a.size());
  return w;
}

long long QuadRow::violation_work() const { return 1 + (exact || (exact_miss && !cone) ? row_terms(*this) : row_terms(*this) / 2); }

long long QuadRow::tangent_work() const {
  constexpr long long kTangentStart = 40;  // the lists of the tangent's columns
  return kTangentStart + (exact || (exact_side && !cone) ? 2 : 1) * row_terms(*this);
}

void QuadRow::gradient(const double* x, std::vector<double>& grad, std::vector<std::pair<Index, double>>& out) const {
  out.clear();
  for (size_t k = 0; k < idx.size(); ++k) grad_add(grad, out, idx[k], val[k]);
  for (size_t k = 0; k < qc.size(); ++k) {
    grad_add(grad, out, qi[k], qc[k] * x[qj[k]]);
    grad_add(grad, out, qj[k], qc[k] * x[qi[k]]);
  }
  grad_collect(grad, out);
}

namespace {

// The tangent of an exact epigraph row, g z - eta <= g x - f(x) with f(x) = 1/2 x' Q x and g its gradient: every sum
// without rounding error, and the side rounded up, so that the cut never passes above f at x. (Plain sums: g x and f(x)
// are 1e18 at |x| = 1e9, and their difference can be off by hundreds either way. The gradient's sums cancel too, and
// its error counts times the distance from x.)
bool linearize_exact(const QuadRow& q, const double* x, std::vector<std::pair<Index, double>>& coef, double& rhs) {
  coef.clear();
  // One sum per column, its terms in the monomials' order. (T-0819: they were sorted by column, stably, so each sum ran
  // in this order too and has the same bits; on QPLIB_4270's 80600 monomials the sort took 60% of the run.)
  Index n = 0;
  for (size_t k = 0; k < q.qc.size(); ++k) n = std::max({n, q.qi[k] + 1, q.qj[k] + 1});
  std::vector<ExactSum> d(static_cast<size_t>(n), ExactSum(0.0));
  for (size_t k = 0; k < q.qc.size(); ++k) {
    const double xi = x[q.qi[k]], xj = x[q.qj[k]];
    if (xj != 0.0) d[q.qi[k]].add_product(q.qc[k], xj);
    if (xi != 0.0) d[q.qj[k]].add_product(q.qc[k], xi);
  }
  ExactSum side(0.0);
  for (Index j = 0; j < n; ++j) {
    const double v = d[j].value();
    if (v == 0.0) continue;
    coef.emplace_back(j, v);
    side.add_product(v, x[j]);
  }
  add_quad(q, x, -1.0, side);
  coef.emplace_back(q.epigraph, -1.0);
  rhs = side.value();
  if (side.value_error() > 0.0) rhs = std::nextafter(rhs, kInf);
  return std::isfinite(rhs) && std::all_of(coef.begin(), coef.end(), [](const auto& e) { return std::isfinite(e.second); });
}

// The tangent of a quadratic row at x (not an epigraph row, not a cone) in its direction, g z <= g x - (f(x) - side), the
// sums as in linearize_exact; their own error, second order in the unit roundoff, is paid for. `grad` (as QuadRow::gradient
// takes it) holds each column's place in the sums, so that a short row costs its own terms and not the model's columns.
bool linearize_exact_side(const QuadRow& q, const double* x, std::vector<double>& grad,
                          std::vector<std::pair<Index, double>>& coef, double& rhs) {
  coef.clear();
  const bool upper = is_finite(q.hi);
  const double sign = upper ? 1.0 : -1.0;
  std::vector<Index> cols;
  std::vector<ExactSum> d;
  auto sum = [&](Index j) -> ExactSum& {
    if (grad[j] == 0.0) {
      cols.push_back(j);
      d.emplace_back(0.0);
      grad[j] = static_cast<double>(cols.size());
    }
    return d[static_cast<size_t>(grad[j]) - 1];
  };
  ExactSum side(upper ? q.hi : -q.lo);
  double size = std::abs(upper ? q.hi : q.lo);
  for (size_t k = 0; k < q.qc.size(); ++k) {
    const double xi = x[q.qi[k]], xj = x[q.qj[k]];
    if (xj != 0.0) sum(q.qi[k]).add_product(sign * q.qc[k], xj);
    if (xi != 0.0) sum(q.qj[k]).add_product(sign * q.qc[k], xi);
    size += std::abs(q.qc[k] * xi * xj);
  }
  for (size_t k = 0; k < q.idx.size(); ++k) {
    sum(q.idx[k]).add(sign * q.val[k]);
    side.add_product(-sign * q.val[k], x[q.idx[k]]);
    size += std::abs(q.val[k] * x[q.idx[k]]);
  }
  for (size_t k = 0; k < cols.size(); ++k) {
    const Index j = cols[k];
    const double v = d[k].value();
    grad[j] = 0.0;
    if (v == 0.0) continue;
    coef.emplace_back(j, v);
    side.add_product(v, x[j]);
    size += std::abs(v * x[j]);
  }
  if (coef.empty()) return false;
  add_quad(q, x, -sign, side);
  const double terms = static_cast<double>(2 * (q.qc.size() + q.idx.size() + coef.size()) + 8);
  const double unit = terms * std::numeric_limits<double>::epsilon();
  rhs = std::nextafter(side.value() + unit * unit * size, kInf);
  return std::isfinite(rhs) && std::all_of(coef.begin(), coef.end(), [](const auto& e) { return std::isfinite(e.second); });
}

}  // namespace

bool QuadRow::linearize(const double* x, std::vector<double>& grad, std::vector<std::pair<Index, double>>& coef,
                        double& rhs) const {
  if (exact) return linearize_exact(*this, x, coef, rhs);
  if (exact_side && !cone) return linearize_exact_side(*this, x, grad, coef, rhs);
  double gval = 0.0;  // the convex function's value at x, with the cut grad (z - x) <= -gval
  if (cone) {
    coef.clear();
    std::vector<double> y(cone_a.size());
    double r2 = cone_gamma;
    for (size_t m = 0; m < cone_a.size(); ++m) {
      double s = cone_b[m];
      for (const auto& [j, a] : cone_a[m]) s += a * x[j];
      y[m] = s;
      r2 += s * s;
    }
    const double r = std::sqrt(r2);
    if (!(r > 1e-12) || !std::isfinite(r)) return false;  // the apex: g is not differentiable there
    for (size_t m = 0; m < cone_a.size(); ++m) {
      for (const auto& [j, a] : cone_a[m]) grad_add(grad, coef, j, a * y[m] / r);
    }
    if (cone_own_side) {
      for (const auto& [j, h] : cone_h) grad_add(grad, coef, j, -h);
      grad_collect(grad, coef);
      rhs = cone_h0 - cone_gamma / r;
      double size = std::abs(cone_h0) + cone_gamma / r;
      for (size_t m = 0; m < cone_b.size(); ++m) {
        const double t = cone_b[m] * (y[m] / r);
        rhs -= t, size += std::abs(t);
      }
      rhs += 4.0 * static_cast<double>(cone_b.size() + 2) * std::numeric_limits<double>::epsilon() * size;
      return !coef.empty() && std::isfinite(rhs);
    }
    double hx = cone_h0;
    for (const auto& [j, h] : cone_h) {
      grad_add(grad, coef, j, -h);
      hx += h * x[j];
    }
    grad_collect(grad, coef);
    gval = r - hx;
  } else {
    gradient(x, grad, coef);
    // The upper side's g = activity - hi; a lower side is negated into the same form.
    const bool upper = is_finite(hi);
    const double sign = upper ? 1.0 : -1.0;
    for (auto& e : coef) e.second *= sign;
    gval = sign * (activity(x) - (upper ? hi : lo));
  }
  if (coef.empty()) return false;
  double gx = 0.0;
  for (const auto& [j, v] : coef) gx += v * x[j];
  rhs = gx - gval;
  return std::isfinite(rhs);
}

bool MipProblem::from_model(const Model& m, MipProblem* out) {
  MipProblem& p = *out;
  const double sense = m.sense == ObjSense::Maximize ? -1.0 : 1.0;
  p.A = m.A;
  p.cost.resize(m.num_cols());
  for (Index j = 0; j < m.num_cols(); ++j) p.cost[j] = sense * m.obj[j];
  p.offset = sense * m.obj_offset;
  p.display_sense = sense;
  p.col_lb = m.col_lb;
  p.col_ub = m.col_ub;
  p.row_lb = m.row_lb;
  p.row_ub = m.row_ub;
  p.is_int.assign(m.num_cols(), 0);
  if (m.has_quadratic()) {
    p.Q = m.q_lower();
    for (double& v : p.Q.value) v *= sense;
  }
  bool ok = true;
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (!is_integral_type(m.col_type[j])) continue;
    p.is_int[j] = 1;
    p.col_lb[j] = std::ceil(p.col_lb[j] - 1e-6);
    p.col_ub[j] = std::floor(p.col_ub[j] + 1e-6);
    if (p.col_lb[j] > p.col_ub[j]) ok = false;
  }
  for (Index j = 0; j < m.num_cols(); ++j) ok = ok && p.col_lb[j] <= p.col_ub[j];
  for (Index i = 0; i < m.num_rows(); ++i) ok = ok && p.row_lb[i] <= p.row_ub[i];
  return ok;
}

const QuadRow* MipProblem::exact_epigraph() const {
  for (const QuadRow& q : quad_rows)
    if (q.exact) return &q;
  return nullptr;
}

bool MipProblem::set_epigraph(std::vector<double>& x) const {
  const QuadRow* q = exact_epigraph();
  if (!q) return false;
  x[static_cast<size_t>(q->epigraph)] = quad_sum(*q, x.data()).value();
  return true;
}

bool MipProblem::set_products(std::vector<double>& x) const {
  if (!exact_products || bilinear.empty()) return false;
  for (const Bilinear& b : bilinear) {
    x[static_cast<size_t>(b.w)] = (b.x_int ? std::round(x[b.x]) : x[b.x]) * (b.y_int ? std::round(x[b.y]) : x[b.y]);
  }
  return true;
}

double MipProblem::objective(const std::vector<double>& x) const {
  if (!quad_rows.empty() && exact_epigraph()) {
    ExactSum s(offset);
    for (Index j = 0; j < num_cols(); ++j) s.add_product(cost[j], x[j]);
    return s.value();
  }
  double v = offset;
  for (Index j = 0; j < num_cols(); ++j) v += cost[j] * x[j];
  for (Index j = 0; j < Q.num_major; ++j)
    for (Index k = Q.begin(j); k < Q.end(j); ++k) v += (Q.index[k] == j ? 0.5 : 1.0) * Q.value[k] * x[Q.index[k]] * x[j];
  return v;
}

double Bilinear::violation(const double* v) const {
  const double prod = (x_int ? std::round(v[x]) : v[x]) * (y_int ? std::round(v[y]) : v[y]);
  const double r = std::abs(v[w] - prod) / std::max(1.0, std::abs(prod));
  // A product that overflows (factors around 1e154 and beyond, from a relaxation without bounds) gives inf / inf:
  // never a satisfied product (std::max would skip the NaN, and such a point was once reported OPTIMAL at 1.8e308).
  return std::isfinite(r) ? r : kInf;
}

double MipProblem::max_violation(const std::vector<double>& x, double* int_viol, double* lin_viol) const {
  double viol = 0.0, iv = 0.0;
  std::vector<double> act(num_rows(), 0.0);
  for (Index j = 0; j < num_cols(); ++j) {
    viol = std::max({viol, col_lb[j] - x[j], x[j] - col_ub[j]});
    if (is_int[j]) iv = std::max(iv, std::abs(x[j] - std::round(x[j])));
    for (Index p = A.begin(j); p < A.end(j); ++p) act[A.index[p]] += A.value[p] * x[j];
  }
  for (const LiftedRow& lr : lifted_rows) {
    double e = 0.0;
    for (const auto& [t, c] : lr.terms) e += c * (x[bilinear[t].x] * x[bilinear[t].y] - x[bilinear[t].w]);
    act[lr.row] = std::isfinite(e) ? act[lr.row] + e : std::numeric_limits<double>::quiet_NaN();
  }
  for (Index i = 0; i < num_rows(); ++i) {
    const double v = std::max(row_lb[i] - act[i], act[i] - row_ub[i]);
    viol = v <= viol ? viol : std::isnan(v) ? kInf : v;
  }
  for (const Implication& im : implications) {
    if (std::abs(x[im.z] - im.zval) < 0.5) viol = std::max(viol, std::abs(x[im.col]));
  }
  if (lin_viol) *lin_viol = std::max(viol, iv);
  // (A violation that is not a number counts as infinite: std::max would drop it.)
  for (const QuadRow& q : quad_rows) {
    const double v = q.violation(x.data());
    if (qp_work_on()) work::add(q.violation_work());
    viol = v <= viol ? viol : std::isnan(v) ? kInf : v;
  }
  for (const Bilinear& b : bilinear) viol = std::max(viol, b.violation(x.data()));
  if (std::isnan(viol)) viol = kInf;
  if (int_viol) *int_viol = iv;
  return std::max(viol, iv);
}

double MipProblem::max_violation_resolved(const std::vector<double>& x, double k, double tol) const {
  double viol = 0.0, iv = 0.0;
  std::vector<double> act(num_rows(), 0.0), sabs(num_rows(), 0.0);
  std::vector<Index> nnz(num_rows(), 0);
  for (Index j = 0; j < num_cols(); ++j) {
    viol = std::max({viol, col_lb[j] - x[j], x[j] - col_ub[j]});
    if (is_int[j]) iv = std::max(iv, std::abs(x[j] - std::round(x[j])));
    for (Index p = A.begin(j); p < A.end(j); ++p) {
      const double t = A.value[p] * x[j];
      act[A.index[p]] += t;
      sabs[A.index[p]] += std::abs(t);
      ++nnz[A.index[p]];
    }
  }
  for (const LiftedRow& lr : lifted_rows) {
    double e = 0.0;
    for (const auto& [t, c] : lr.terms) {
      const double xy = x[bilinear[t].x] * x[bilinear[t].y], w = x[bilinear[t].w];
      e += c * (xy - w);
      sabs[lr.row] += std::abs(c) * (std::abs(xy) + std::abs(w));
      nnz[lr.row] += 2;
    }
    act[lr.row] = std::isfinite(e) ? act[lr.row] + e : std::numeric_limits<double>::quiet_NaN();
  }
  for (Index i = 0; i < num_rows(); ++i) {
    const double v = std::max(row_lb[i] - act[i], act[i] - row_ub[i]) - row_allowance(sabs[i], nnz[i], k, tol);
    viol = v <= viol ? viol : std::isnan(v) ? kInf : v;
  }
  for (const Implication& im : implications) {
    if (std::abs(x[im.z] - im.zval) < 0.5) viol = std::max(viol, std::abs(x[im.col]));
  }
  for (const QuadRow& q : quad_rows) {
    const double v = q.violation(x.data());
    if (qp_work_on()) work::add(q.violation_work());
    viol = v <= viol ? viol : std::isnan(v) ? kInf : v;
  }
  for (const Bilinear& b : bilinear) viol = std::max(viol, b.violation(x.data()));
  if (std::isnan(viol)) viol = kInf;
  return std::max(viol, iv);
}

double MipProblem::max_violation_exact(const std::vector<double>& x, double ulps) const {
  double viol = 0.0, iv = 0.0;
  const Index m = num_rows();
  // Each row's activity as Dot2 keeps it (hi + lo), and its largest term.
  std::vector<double> hi(m, 0.0), lo(m, 0.0), big(m, 0.0);
  for (Index j = 0; j < num_cols(); ++j) {
    viol = std::max({viol, col_lb[j] - x[j], x[j] - col_ub[j]});
    if (is_int[j]) iv = std::max(iv, std::abs(x[j] - std::round(x[j])));
    for (Index p = A.begin(j); p < A.end(j); ++p) {
      const Index i = A.index[p];
      exact::dot2_add(hi[i], lo[i], A.value[p], x[j]);
      big[i] = std::max(big[i], std::abs(A.value[p] * x[j]));
    }
  }
  std::vector<double> lifted(m, 0.0);
  for (const LiftedRow& lr : lifted_rows) {
    double e = 0.0;
    for (const auto& [t, c] : lr.terms) {
      const double xy = x[bilinear[t].x] * x[bilinear[t].y], w = x[bilinear[t].w];
      e += c * (xy - w);
      big[lr.row] = std::max({big[lr.row], std::abs(c * xy), std::abs(c * w)});
    }
    lifted[lr.row] = std::isfinite(e) ? lifted[lr.row] + e : std::numeric_limits<double>::quiet_NaN();
  }
  for (Index i = 0; i < m; ++i) {
    // lb - act and act - ub, each from c - sum (dot2_finish: the double-double's leading part, within about eps of
    // the exact difference; its error bound is not needed here, so no sum |a x| and count are given).
    double rh = 0.0, rl = 0.0, below = -kInf, above = -kInf;
    if (std::isfinite(row_lb[i])) {
      exact::dot2_finish(row_lb[i], hi[i], lo[i], 0.0, 0.0, rh, rl);
      below = rh - lifted[i];
    }
    if (std::isfinite(row_ub[i])) {
      exact::dot2_finish(row_ub[i], hi[i], lo[i], 0.0, 0.0, rh, rl);
      above = lifted[i] - rh;
    }
    if (std::isnan(below) || std::isnan(above)) {  // std::max would drop a NaN in its second argument
      viol = kInf;
      continue;
    }
    const double allow =
        ulps > 0.0 && big[i] > 0.0 && std::isfinite(big[i]) ? ulps * (std::nextafter(big[i], kInf) - big[i]) : 0.0;
    const double v = std::max(below, above) - allow;
    viol = v <= viol ? viol : std::isnan(v) ? kInf : v;
  }
  for (const Implication& im : implications) {
    if (std::abs(x[im.z] - im.zval) < 0.5) viol = std::max(viol, std::abs(x[im.col]));
  }
  for (const QuadRow& q : quad_rows) {
    const double v = q.violation(x.data());
    if (qp_work_on()) work::add(q.violation_work());
    viol = v <= viol ? viol : std::isnan(v) ? kInf : v;
  }
  for (const Bilinear& b : bilinear) viol = std::max(viol, b.violation(x.data()));
  if (std::isnan(viol)) viol = kInf;
  return std::max(viol, iv);
}

double MipProblem::max_row_miss(const std::vector<double>& x, double k, double tol, std::vector<double>* rows) const {
  const size_t m = static_cast<size_t>(num_rows());
  // Each row's activity as Dot2 keeps it (hi + lo), its products added plainly; sum |a x| and the number of its
  // continuous terms.
  std::vector<double> hi(m, 0.0), lo(m, 0.0), cabs(m, 0.0), lifted(m, 0.0);
  std::vector<Index> cnt(m, 0);
  for (Index j = 0; j < num_cols(); ++j) {
    const double v = is_int[j] ? std::round(x[static_cast<size_t>(j)]) : x[static_cast<size_t>(j)];
    for (Index p = A.begin(j); p < A.end(j); ++p) {
      const size_t i = static_cast<size_t>(A.index[p]);
      exact::dot2_add(hi[i], lo[i], A.value[p], v);
      if (is_int[j]) continue;
      cabs[i] += std::abs(A.value[p] * v);
      ++cnt[i];
    }
  }
  for (const LiftedRow& lr : lifted_rows) {
    const size_t i = static_cast<size_t>(lr.row);
    double e = 0.0;
    for (const auto& [t, c] : lr.terms) {
      const double xy = x[bilinear[t].x] * x[bilinear[t].y], w = x[bilinear[t].w];
      e += c * (xy - w);
      cabs[i] += std::abs(c) * (std::abs(xy) + std::abs(w));
      cnt[i] += 2;
    }
    lifted[i] = std::isfinite(e) ? lifted[i] + e : std::numeric_limits<double>::quiet_NaN();
  }
  if (rows) rows->assign(m, 0.0);
  double viol = 0.0;
  for (size_t i = 0; i < m; ++i) {
    double rh = 0.0, rl = 0.0, below = -kInf, above = -kInf;
    if (std::isfinite(row_lb[i])) {
      exact::dot2_finish(row_lb[i], hi[i], lo[i], 0.0, 0.0, rh, rl);
      below = rh - lifted[i];
    }
    if (std::isfinite(row_ub[i])) {
      exact::dot2_finish(row_ub[i], hi[i], lo[i], 0.0, 0.0, rh, rl);
      above = lifted[i] - rh;
    }
    double v = std::max(below, above) - row_allowance(cabs[i], cnt[i], k, tol);
    if (std::isnan(below) || std::isnan(above) || std::isnan(v)) v = kInf;
    if (rows) (*rows)[i] = std::max(0.0, v);
    viol = std::max(viol, v);
  }
  return viol;
}

bool MipProblem::apply_implications(std::vector<double>& lb, std::vector<double>& ub, std::vector<Index>* changed) const {
  for (bool again = true; again;) {
    again = false;
    for (const Implication& im : implications) {
      const Index z = im.z, c = im.col;
      const bool z_fixed = lb[z] == ub[z] && std::abs(lb[z] - im.zval) < 0.5;
      if (z_fixed) {
        if (lb[c] > 0.0 || ub[c] < 0.0) return false;
        if (lb[c] != 0.0 || ub[c] != 0.0) {
          lb[c] = ub[c] = 0.0;
          if (changed) changed->push_back(c);
        }
      } else if ((lb[c] > 0.0 || ub[c] < 0.0) && lb[z] <= im.zval && im.zval <= ub[z]) {
        // col cannot be 0: z must take another value (z is binary here).
        const double other = im.zval >= 0.5 ? 0.0 : 1.0;
        if (other < lb[z] || other > ub[z]) return false;
        lb[z] = ub[z] = other;
        if (changed) changed->push_back(z);
        again = true;
      }
    }
  }
  return true;
}

}  // namespace milp
