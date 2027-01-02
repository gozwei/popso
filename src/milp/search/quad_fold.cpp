#include "milp/search/quad_fold.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>

#include "milp/core/exact_sum.hpp"

namespace milp {

namespace {

constexpr double kTol = 1e-6;  // the search's feasibility tolerance

// max(worst, v), a v that is not a number counted as infinite.
inline double worse(double worst, double v) { return v <= worst ? worst : std::isnan(v) ? kInf : v; }

}  // namespace

bool quad_int_slack_enabled() {
  const char* v = std::getenv("MILP_QUAD_INT_SLACK");
  return !v || std::atof(v) > 0.0;
}

QuadFold::QuadFold(const MipProblem& p) : p_(p) {
  const size_t n = static_cast<size_t>(p.num_cols()), m = static_cast<size_t>(p.num_rows());
  quad_of_.assign(p.quad_rows.size(), -1);
  lifted_of_.assign(p.lifted_rows.size(), -1);
  is_lifted_.assign(m, 0);
  touched_.assign(m, 0);
  product_of_.assign(n, -1);
  for (size_t s = 0; s < p.quad_rows.size(); ++s) {
    const QuadRow& q = p.quad_rows[s];
    if (q.epigraph >= 0) continue;
    const auto is_int = [&](Index j) { return integer(j); };
    if (!std::any_of(q.idx.begin(), q.idx.end(), is_int) && !std::any_of(q.qi.begin(), q.qi.end(), is_int) &&
        !std::any_of(q.qj.begin(), q.qj.end(), is_int)) {
      continue;
    }
    Row r;
    r.source = static_cast<Index>(s);
    for (size_t k = 0; k < q.idx.size(); ++k) r.lin.emplace_back(q.idx[k], q.val[k]);
    r.qi = q.qi, r.qj = q.qj, r.qc = q.qc, r.lo = q.lo, r.hi = q.hi;
    if (q.cone) {
      // A cone's quadratic part is a sum of squares less one square or one product; without that one it is convex.
      const double dir = is_finite(q.hi) ? 1.0 : -1.0;
      for (size_t k = 0; k < q.qc.size(); ++k) {
        if (integer(q.qi[k]) || integer(q.qj[k])) continue;
        if (q.qi[k] != q.qj[k] || dir * q.qc[k] < 0.0) r.convex = false;
      }
    }
    quad_of_[s] = static_cast<int>(quads_.size());
    quads_.push_back(std::move(r));
  }
  for (size_t t = 0; t < p.bilinear.size(); ++t) {
    if (!integer(p.bilinear[t].x) && !integer(p.bilinear[t].y)) continue;
    product_of_[static_cast<size_t>(p.bilinear[t].w)] = static_cast<int>(t);
    products_ = true;
  }
  for (Index j = 0; j < p.num_cols(); ++j) {
    const bool product = product_of_[static_cast<size_t>(j)] >= 0;
    if (!product && !integer(j)) continue;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      char& t = touched_[static_cast<size_t>(p.A.index[k])];
      t = static_cast<char>(t | (product ? kProduct : kInteger));
    }
  }
  if (p.lifted_rows.empty()) return;
  // The lifted rows' own terms: the row of A without its product columns, plus the products.
  std::vector<int> at(m, -1);
  for (size_t s = 0; s < p.lifted_rows.size(); ++s) {
    is_lifted_[static_cast<size_t>(p.lifted_rows[s].row)] = 1;
    at[static_cast<size_t>(p.lifted_rows[s].row)] = static_cast<int>(s);
  }
  std::vector<Row> rows(p.lifted_rows.size());
  for (Index j = 0; j < p.num_cols(); ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const size_t i = static_cast<size_t>(p.A.index[k]);
      if (at[i] >= 0) rows[static_cast<size_t>(at[i])].lin.emplace_back(j, p.A.value[k]);
    }
  }
  for (size_t s = 0; s < rows.size(); ++s) {
    const MipProblem::LiftedRow& lr = p.lifted_rows[s];
    Row& r = rows[s];
    r.source = static_cast<Index>(s);
    r.lo = p.row_lb[static_cast<size_t>(lr.row)], r.hi = p.row_ub[static_cast<size_t>(lr.row)];
    std::map<Index, std::pair<double, double>> held;  // product column -> the sum of its terms, of their sizes
    for (const auto& [t, c] : lr.terms) {
      const Bilinear& b = p.bilinear[static_cast<size_t>(t)];
      r.qi.push_back(b.x), r.qj.push_back(b.y), r.qc.push_back(c);
      auto& h = held[b.w];
      h.first += c, h.second += std::abs(c);
    }
    std::vector<std::pair<Index, double>> lin;
    for (const auto& [j, a] : r.lin) {
      const auto it = held.find(j);
      if (it == held.end()) {
        lin.emplace_back(j, a);
        continue;
      }
      const double rest = a - it->second.first;  // 0 but for the rounding of the terms' sum
      if (std::abs(rest) > 1e-12 * it->second.second) lin.emplace_back(j, rest);
    }
    r.lin = std::move(lin);
    const bool folds = std::any_of(r.lin.begin(), r.lin.end(), [&](const auto& e) { return integer(e.first); }) ||
                       std::any_of(r.qi.begin(), r.qi.end(), [&](Index j) { return integer(j); }) ||
                       std::any_of(r.qj.begin(), r.qj.end(), [&](Index j) { return integer(j); });
    if (!folds) continue;
    lifted_of_[s] = static_cast<int>(lifted_.size());
    lifted_.push_back(std::move(r));
  }
}

QuadFold::Miss QuadFold::measure(const Row& r, const std::vector<double>& x) const {
  auto val = [&](Index j) { return integer(j) ? std::round(x[static_cast<size_t>(j)]) : x[static_cast<size_t>(j)]; };
  ExactSum act(0.0);
  // The continuous columns' coefficients, in pieces a * b. A column's terms are summed into the folded row's one
  // coefficient before it meets the column's value: pieces that cancel (9 x - 3 x z at z = 3) leave nothing, where
  // their products, added apart, lose what the row asks beyond twice the precision of their size (0 = 0.001 with
  // x at 2e28 read as met).
  struct Piece {
    Index j;
    double a, b;
  };
  std::vector<Piece> coef;
  Miss out;
  for (const auto& [j, a] : r.lin) {
    if (integer(j)) {
      act.add_product(a, val(j));
    } else {
      coef.push_back({j, a, 1.0});
    }
  }
  for (size_t k = 0; k < r.qc.size(); ++k) {
    const Index i = r.qi[k], j = r.qj[k];
    const double xi = val(i), xj = val(j);
    if (integer(i) || integer(j)) {
      if (integer(i) && integer(j)) {
        if (xi != 0.0 && xj != 0.0) act.add_product(r.qc[k], xi, xj);
      } else if (const double z = integer(i) ? xi : xj; z != 0.0) {
        coef.push_back({integer(i) ? j : i, r.qc[k], z});
      }
      continue;
    }
    if (xi != 0.0 && xj != 0.0) act.add_product(r.qc[k], xi, xj);
    out.scale += std::abs(r.qc[k] * xi * xj);
    ++out.nnz;
  }
  std::sort(coef.begin(), coef.end(), [](const Piece& a, const Piece& b) { return a.j < b.j; });
  for (size_t k = 0; k < coef.size();) {
    const Index j = coef[k].j;
    ExactSum c(0.0);
    for (; k < coef.size() && coef[k].j == j; ++k) c.add_product(coef[k].a, coef[k].b);
    const double v = c.value();
    if (v == 0.0) continue;
    act.add_product(v, x[static_cast<size_t>(j)]);
    out.scale += std::abs(v * x[static_cast<size_t>(j)]);
    ++out.nnz;
  }
  double miss = -kInf;
  if (is_finite(r.hi)) {
    ExactSum s = act;
    s.add(-r.hi);
    miss = worse(miss, s.value());
  }
  if (is_finite(r.lo)) {
    ExactSum s = act;
    s.add(-r.lo);
    miss = worse(miss, -s.value());
  }
  if (!std::isfinite(out.scale)) miss = kInf;
  out.miss = miss;
  return out;
}

double QuadFold::side_scale(const Row& r, const std::vector<double>& x) const {
  auto val = [&](Index j) { return std::round(x[static_cast<size_t>(j)]); };
  ExactSum side(is_finite(r.hi) ? r.hi : r.lo);
  for (const auto& [j, a] : r.lin) {
    if (integer(j)) side.add_product(-a, val(j));
  }
  for (size_t k = 0; k < r.qc.size(); ++k) {
    if (integer(r.qi[k]) && integer(r.qj[k])) side.add_product(-r.qc[k], val(r.qi[k]), val(r.qj[k]));
  }
  // Never more than the row itself allows: 5 x^2 - 10 x y + 6 y^2 ... <= 67684 with integers at 8190 has a folded side of
  // 1.8e9, and a point that misses the row by 1826 was within 1e-6 of it.
  return std::min(p_.quad_rows[static_cast<size_t>(r.source)].side_scale(), std::max(1.0, std::abs(side.value())));
}

double QuadFold::quad_violation(const Row& r, const std::vector<double>& x) const {
  const QuadRow& q = p_.quad_rows[static_cast<size_t>(r.source)];
  double v = -kInf;
  if (q.cone) v = worse(v, q.violation(x.data()));
  if (r.convex) {
    const Miss f = measure(r, x);
    v = worse(v, f.miss / (q.exact_miss ? side_scale(r, x) : std::max(1.0, f.scale)));
  }
  return v;
}

double QuadFold::lifted_miss(size_t r, const std::vector<double>& x, double k, double tol) const {
  const int f = lifted_of_[r];
  if (f < 0) return -kInf;
  const Miss v = measure(lifted_[static_cast<size_t>(f)], x);
  return v.miss - MipProblem::row_allowance(v.scale, v.nnz, k, tol);
}

double QuadFold::folded_miss(const std::vector<double>& x_in, double k, double tol) const {
  if (static_cast<Index>(x_in.size()) < p_.num_cols()) return -kInf;  // not a point of this problem: not judged
  std::vector<double> x = x_in;
  for (Index j = 0; j < p_.num_cols(); ++j) {
    if (integer(j)) x[static_cast<size_t>(j)] = std::round(x[static_cast<size_t>(j)]);
  }
  double v = -kInf;
  for (size_t s = 0; s < p_.lifted_rows.size(); ++s) v = worse(v, lifted_miss(s, x, k, tol));
  for (size_t s = 0; s < p_.quad_rows.size(); ++s) {
    if (const int f = quad_of_[s]; f >= 0) v = worse(v, quad_violation(quads_[static_cast<size_t>(f)], x));
  }
  return v;
}

double QuadFold::violation(const std::vector<double>& x_in, double k, double tol, double* lin_viol) const {
  std::vector<double> x = x_in;
  double viol = 0.0, iv = 0.0;
  const size_t m = static_cast<size_t>(p_.num_rows());
  std::vector<double> act(m, 0.0), sabs(m, 0.0);
  std::vector<Index> nnz(m, 0);
  for (Index j = 0; j < p_.num_cols(); ++j) {
    const size_t s = static_cast<size_t>(j);
    if (integer(j)) {
      x[s] = std::round(x[s]);
      iv = worse(iv, std::abs(x_in[s] - x[s]));
    }
    viol = worse(viol, std::max(p_.col_lb[s] - x[s], x[s] - p_.col_ub[s]));
    if (std::isnan(x[s])) viol = kInf;
    for (Index q = p_.A.begin(j); q < p_.A.end(j); ++q) {
      const size_t i = static_cast<size_t>(p_.A.index[q]);
      const double t = p_.A.value[q] * x[s];
      act[i] += t;
      sabs[i] += std::abs(t);
      ++nnz[i];
    }
  }
  std::vector<double> own(m, -kInf);  // the folded rows' misses
  for (size_t s = 0; s < p_.lifted_rows.size(); ++s) {
    const MipProblem::LiftedRow& lr = p_.lifted_rows[s];
    const size_t i = static_cast<size_t>(lr.row);
    if (lifted_of_[s] >= 0) {
      viol = worse(viol, lifted_miss(s, x, k, tol));
      nnz[i] = -1;
      continue;
    }
    double e = 0.0;  // as MipProblem::max_violation_resolved
    for (const auto& [t, c] : lr.terms) {
      const Bilinear& b = p_.bilinear[static_cast<size_t>(t)];
      const double xy = x[static_cast<size_t>(b.x)] * x[static_cast<size_t>(b.y)], w = x[static_cast<size_t>(b.w)];
      e += c * (xy - w);
      sabs[i] += std::abs(c) * (std::abs(xy) + std::abs(w));
      nnz[i] += 2;
    }
    act[i] = std::isfinite(e) ? act[i] + e : std::numeric_limits<double>::quiet_NaN();
  }
  for (size_t i = 0; i < m; ++i) {
    if (nnz[i] < 0) continue;  // judged folded
    const double v = std::max(p_.row_lb[i] - act[i], act[i] - p_.row_ub[i]);
    viol = worse(viol, std::isnan(act[i]) ? kInf : v - MipProblem::row_allowance(sabs[i], nnz[i], k, tol));
  }
  for (const Implication& im : p_.implications) {
    if (std::abs(x[static_cast<size_t>(im.z)] - im.zval) < 0.5) viol = worse(viol, std::abs(x[static_cast<size_t>(im.col)]));
  }
  if (lin_viol) *lin_viol = std::max(viol, iv);
  for (size_t s = 0; s < p_.quad_rows.size(); ++s) {
    const int f = quad_of_[s];
    viol = worse(viol, f >= 0 ? quad_violation(quads_[static_cast<size_t>(f)], x) : p_.quad_rows[s].violation(x.data()));
  }
  for (const Bilinear& b : p_.bilinear) viol = worse(viol, b.violation(x.data()));
  return std::max(viol, iv);
}

bool QuadFold::fold(const std::vector<double>& lb, const std::vector<double>& ub, double slack, MipProblem& out,
                    double* rounded) const {
  constexpr double eps = std::numeric_limits<double>::epsilon();
  const size_t n = static_cast<size_t>(p_.num_cols()), m = static_cast<size_t>(p_.num_rows());
  out = MipProblem{};
  out.cost = p_.cost;
  out.offset = p_.offset;
  out.display_sense = p_.display_sense;
  out.is_int = p_.is_int;
  out.col_lb = lb, out.col_ub = ub;
  out.row_lb = p_.row_lb, out.row_ub = p_.row_ub;
  auto at = [&](Index j) { return lb[static_cast<size_t>(j)]; };
  // The product columns with an integer factor: coefficient * column (-1: a constant).
  struct Part {
    Index col = -1;
    double a = 0.0, b = 1.0;  // the integers' values: a * x[col], or a * b
  };
  std::vector<Part> part(n);
  for (size_t j = 0; j < n; ++j) {
    if (product_of_[j] < 0) continue;
    const Bilinear& b = p_.bilinear[static_cast<size_t>(product_of_[j])];
    Part& pt = part[j];
    if (integer(b.x) && integer(b.y)) {
      pt.a = at(b.x), pt.b = at(b.y);
      out.col_lb[j] = out.col_ub[j] = pt.a * pt.b;
      continue;
    }
    pt.col = integer(b.x) ? b.y : b.x;
    pt.a = integer(b.x) ? at(b.x) : at(b.y);
    out.cost[static_cast<size_t>(pt.col)] += p_.cost[j] * pt.a;
    out.cost[j] = 0.0;
    out.col_lb[j] = out.col_ub[j] = 0.0;
  }
  // A row being folded: its sides less the integers' part, and the continuous columns' coefficients.
  struct Folding {
    ExactSum lo, hi;
    double mag = 0.0;
    std::map<Index, ExactSum> coef;
    Folding(double l, double h) : lo(is_finite(l) ? l : 0.0), hi(is_finite(h) ? h : 0.0), mag(std::max(std::abs(lo.value()), std::abs(hi.value()))) {}
    void constant(double a, double b, double c) {
      if (a == 0.0 || b == 0.0 || c == 0.0) return;
      lo.add_product(-a, b, c), hi.add_product(-a, b, c);
      mag += std::abs(a * b * c);
    }
    void term(Index j, double a, double b) {
      if (a == 0.0 || b == 0.0) return;
      coef.try_emplace(j, 0.0).first->second.add_product(a, b);
    }
    // What the sides and coefficients lose as doubles, for columns within [cl, cu].
    double lost(const std::vector<double>& cl, const std::vector<double>& cu) const {
      double e = std::max(std::abs(lo.value_error()), std::abs(hi.value_error()));
      for (const auto& [j, s] : coef) {
        const size_t k = static_cast<size_t>(j);
        if (const double v = std::abs(s.value_error()); v > 0.0) e += v * std::max(std::abs(cl[k]), std::abs(cu[k]));
      }
      return e;
    }
    std::vector<std::pair<Index, double>> terms() const {
      std::vector<std::pair<Index, double>> t;
      for (const auto& [j, s] : coef) {
        if (const double v = s.value(); v != 0.0) t.emplace_back(j, v);
      }
      return t;
    }
  };
  std::vector<Index> J, I;
  std::vector<double> V;
  std::map<Index, Folding> folded;
  for (size_t j = 0; j < n; ++j) {
    for (Index k = p_.A.begin(static_cast<Index>(j)); k < p_.A.end(static_cast<Index>(j)); ++k) {
      const Index i = p_.A.index[k];
      const double a = p_.A.value[k];
      if (!touched_[static_cast<size_t>(i)]) {
        J.push_back(static_cast<Index>(j)), I.push_back(i), V.push_back(a);
        continue;
      }
      Folding& f = folded.try_emplace(i, p_.row_lb[static_cast<size_t>(i)], p_.row_ub[static_cast<size_t>(i)]).first->second;
      if (product_of_[j] >= 0) {
        const Part& pt = part[j];
        if (pt.col < 0) f.constant(a, pt.a, pt.b);
        else f.term(pt.col, a, pt.a);
      } else if (p_.is_int[j]) {
        f.constant(a, lb[j], 1.0);
      } else {
        f.term(static_cast<Index>(j), a, 1.0);
      }
    }
  }
  for (auto& [i, f] : folded) {
    const size_t s = static_cast<size_t>(i);
    double& lo = out.row_lb[s];
    double& hi = out.row_ub[s];
    if (is_finite(lo)) lo = f.lo.value();
    if (is_finite(hi)) hi = f.hi.value();
    // A row of integers alone: a linear one is missed beyond the rounding of its activity, as in solve_fixed_reduced. The
    // rows with products that are not the model's are McCormick rows, whose sides carry the rounding of their own
    // products of bounds: never the reason for a verdict.
    const double own = is_lifted_[s] ? 0.0 : 8.0 * eps * f.mag;
    if (rounded) *rounded = std::max(*rounded, f.lost(out.col_lb, out.col_ub));
    const std::vector<std::pair<Index, double>> t = f.terms();
    if (t.empty()) {
      if (!(std::max(is_finite(lo) ? lo : -kInf, is_finite(hi) ? -hi : -kInf) <= std::max(kTol, own))) return false;
      lo = -kInf, hi = kInf;
      continue;
    }
    if (!is_lifted_[s] && (touched_[s] & kProduct)) {
      if (is_finite(lo)) lo -= own;
      if (is_finite(hi)) hi += own;
    }
    for (const auto& [j, v] : t) J.push_back(j), I.push_back(i), V.push_back(v);
  }
  Index rows = static_cast<Index>(m);
  for (size_t s = 0; s < p_.quad_rows.size(); ++s) {
    const QuadRow& q = p_.quad_rows[s];
    if (quad_of_[s] < 0) {
      out.quad_rows.push_back(q);
      continue;
    }
    const Row& r = quads_[static_cast<size_t>(quad_of_[s])];
    Folding f(r.lo, r.hi);
    QuadRow w;
    w.exact_side = q.exact_side, w.exact_miss = q.exact_miss, w.no_conic = q.no_conic;
    if (q.exact_miss) w.side_cap = q.side_scale();
    for (const auto& [j, a] : r.lin) {
      if (integer(j)) f.constant(a, at(j), 1.0);
      else f.term(j, a, 1.0);
    }
    bool diagonal = true;
    const double dir = is_finite(r.hi) ? 1.0 : -1.0;
    for (size_t k = 0; k < r.qc.size(); ++k) {
      const Index i = r.qi[k], j = r.qj[k];
      if (integer(i) && integer(j)) f.constant(r.qc[k], at(i), at(j));
      else if (integer(i)) f.term(j, r.qc[k], at(i));
      else if (integer(j)) f.term(i, r.qc[k], at(j));
      else if (r.qc[k] != 0.0) {
        w.qi.push_back(i), w.qj.push_back(j), w.qc.push_back(r.qc[k]);
        diagonal = diagonal && i == j && dir * r.qc[k] > 0.0;
      }
    }
    if (rounded) *rounded = std::max(*rounded, f.lost(lb, ub));
    for (const auto& [j, v] : f.terms()) w.idx.push_back(j), w.val.push_back(v);
    if (is_finite(r.lo)) w.lo = f.lo.value();
    if (is_finite(r.hi)) w.hi = f.hi.value();
    const double side = dir > 0 ? w.hi : -w.lo;  // the row as (its terms) * dir <= side
    if (w.qc.empty()) {
      if (w.idx.empty()) {
        if (!(side >= -kTol)) return false;
        continue;
      }
      for (size_t k = 0; k < w.idx.size(); ++k) J.push_back(w.idx[k]), I.push_back(rows), V.push_back(w.val[k]);
      out.row_lb.push_back(w.lo), out.row_ub.push_back(w.hi);
      ++rows;
      continue;
    }
    if (!r.convex) {
      // A cone over the continuous columns still, the integers in its members' constants.
      w.cone = true;
      w.cone_gamma = q.cone_gamma;
      w.cone_own_side = q.cone_own_side;
      auto split = [&](const std::vector<std::pair<Index, double>>& e, double c0, std::vector<std::pair<Index, double>>& rest) {
        ExactSum c(c0);
        for (const auto& [j, a] : e) {
          if (integer(j)) c.add_product(a, at(j));
          else rest.emplace_back(j, a);
        }
        return c.value();
      };
      for (size_t k = 0; k < q.cone_a.size(); ++k) {
        w.cone_a.emplace_back();
        w.cone_b.push_back(split(q.cone_a[k], q.cone_b[k], w.cone_a.back()));
      }
      w.cone_h0 = split(q.cone_h, q.cone_h0, w.cone_h);
    } else if (diagonal && w.idx.empty() && side <= 0.0) {
      // A sum of squares held at 0 or below: the columns are 0 (the tolerance would leave them 1e-3).
      if (!(side >= -kTol)) return false;
      bool zero = true;
      for (const Index j : w.qi) zero = zero && out.col_lb[static_cast<size_t>(j)] <= 0.0 && out.col_ub[static_cast<size_t>(j)] >= 0.0;
      if (zero) {
        for (const Index j : w.qi) out.col_lb[static_cast<size_t>(j)] = out.col_ub[static_cast<size_t>(j)] = 0.0;
        continue;
      }
    }
    if (is_finite(w.lo)) w.lo -= slack;
    if (is_finite(w.hi)) w.hi += slack;
    out.quad_rows.push_back(std::move(w));
  }
  if (slack > 0.0) {
    for (double& v : out.row_lb) v -= slack;  // -inf stays -inf
    for (double& v : out.row_ub) v += slack;
  }
  out.A = SparseMatrix::from_triplets(static_cast<Index>(n), rows, J, I, V);
  return true;
}

void QuadFold::unfold(std::vector<double>& x) const {
  if (!products_) return;
  for (size_t j = 0; j < product_of_.size(); ++j) {
    if (product_of_[j] < 0) continue;
    const Bilinear& b = p_.bilinear[static_cast<size_t>(product_of_[j])];
    const double f = x[static_cast<size_t>(b.x)], g = x[static_cast<size_t>(b.y)];
    x[j] = (integer(b.x) ? std::round(f) : f) * (integer(b.y) ? std::round(g) : g);
  }
}

void QuadFold::raise_weights(const std::vector<double>& x, std::vector<double>& weight) const {
  auto raise = [&](Index j, double v) {
    double& w = weight[static_cast<size_t>(j)];
    if (std::isfinite(v)) w = std::max(w, std::abs(v));
  };
  for (const std::vector<Row>* rows : {&quads_, &lifted_}) {
    for (const Row& r : *rows) {
      for (const auto& [j, a] : r.lin) raise(j, a);
      for (size_t k = 0; k < r.qc.size(); ++k) {
        raise(r.qi[k], r.qc[k] * x[static_cast<size_t>(r.qj[k])]);
        raise(r.qj[k], r.qc[k] * x[static_cast<size_t>(r.qi[k])]);
      }
    }
  }
}

Index QuadFold::missed_column(const std::vector<double>& x, const std::vector<double>& lb, const std::vector<double>& ub,
                              double tol) const {
  Index best = -1;
  double most = -1.0;
  auto offer = [&](Index j, double v) {
    const size_t s = static_cast<size_t>(j);
    if (!integer(j) || !(lb[s] < ub[s]) || !(std::abs(v) > most)) return;
    most = std::abs(v), best = j;
  };
  auto scan = [&](const Row& r) {
    for (const auto& [j, a] : r.lin) offer(j, a);
    for (size_t k = 0; k < r.qc.size(); ++k) {
      offer(r.qi[k], r.qc[k] * x[static_cast<size_t>(r.qj[k])]);
      offer(r.qj[k], r.qc[k] * x[static_cast<size_t>(r.qi[k])]);
    }
  };
  for (const Row& r : quads_) {
    if (quad_violation(r, x) > tol) scan(r);
  }
  for (const Row& r : lifted_) {
    if (measure(r, x).miss > tol) scan(r);
  }
  return best;
}

}  // namespace milp
