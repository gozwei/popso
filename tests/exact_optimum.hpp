#pragma once
// The exact optimum of a small model (T-0650): the reference of the search fuzz's judge (tests/test_search_fuzz.cpp) for
// an answer worse than the planted point. No tolerance, or only the rounding of the model's own data.

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/lp/exact_dot.hpp"

namespace milp_test {

using namespace milp;

// A sum of doubles and of products of two doubles without any rounding: a nonoverlapping expansion whose components
// grow in magnitude (Shewchuk, "Adaptive precision floating-point arithmetic", 1997: Grow-Expansion with the zeros
// dropped; a product is split by fma). Its sign is its largest component's. (No product here comes near underflow.)
class ExactSum {
 public:
  void add(double v) {
    size_t k = 0;
    for (size_t i = 0; i < c_.size(); ++i) {
      const double s = v + c_[i], e = exact::two_sum_err(v, c_[i], s);
      if (e != 0.0) c_[k++] = e;
      v = s;
    }
    c_.resize(k);
    if (v != 0.0) c_.push_back(v);
  }
  void add(double a, double b) {
    const double p = a * b;
    add(std::fma(a, b, -p));
    add(p);
  }
  // Adds f times o.
  void add(const ExactSum& o, double f) {
    for (double c : o.c_) add(c, f);
  }
  int sign() const { return c_.empty() ? 0 : c_.back() > 0.0 ? 1 : -1; }
  // The sum to about an ulp.
  double value() const {
    double s = 0.0;
    for (double c : c_) s += c;
    return s;
  }

 private:
  std::vector<double> c_;
};

// low: the optimum when a row or bound may be missed by the rounding of its own data where the exact model has no value
// for it; high: the optimum with every row and bound exact. kInf: there is no such point.
struct ExactOptimum {
  double low = kInf, high = kInf;
  std::string rounded;  // a row or column that low's point misses by rounding; empty: none
  std::string why;      // why there is no result (low and high say nothing then); empty: there is one
};

// Enumerates the integer columns with at most kMaxRange + 1 values, depth first, and gives every other column (each the
// only one of its kind in its rows) its best value in closed form.
//
// Rounding. What the rounding of its own data may move a row by is taken as R = 2^-53 (terms + 4) (|side| +
// sum |a_j x_j|): the search fuzz's scale() rounds each a_j twice and each x_j twice, and the side once per term and for
// the row's factor. (On T-0649's 42 dumped cases 1 to 16 times 2^-53 (|side| + sum |a_j x_j|) give the same two optima.)
// At an assignment, rows and intervals are decided in exact arithmetic (ExactSum; the interval's ends n / a are compared
// by cross multiplication). An assignment that is not exact counts for low only, and only if every row on enumerated
// columns alone is missed by at most R, and every other column whose exact interval is empty has a value once each side
// is moved by 2 R, with R taken without the column's own term (which is at most |side| + the others') and the moved side
// in doubles. (A larger allowance only lowers low, and so excuses less.) The objective at an assignment is rounded by an
// ulp or so of its terms, and one better by less than 1e-14 of them is not looked for (the judge allows 1e-13). The
// enumeration's cuts are made in doubles, with a margin of 16 (terms + 8) 2^-53 of the row's largest magnitude, above R
// and the rounding of those sums together.
class ExactEnumeration {
 public:
  explicit ExactEnumeration(const Model& m, long long max_nodes = 20000000) : m_(m), nodes_left_(max_nodes) {}

  ExactOptimum run() {
    if (!setup()) return out_;
    descend(0, m_.obj_offset, std::abs(m_.obj_offset));
    return out_;
  }

 private:
  static constexpr double kUnit = 0x1p-53, kMaxRange = 30.0;
  struct Term {
    size_t at;  // the column (in a row), or the row (in a column)
    double a;
  };
  struct End {  // a bound n / a of a closed-form column
    ExactSum n;
    double a = 1.0, value = 0.0, slack = 0.0;  // value: n / a rounded; slack: the rounding of its data
    size_t row = 0;
    bool is_row = false, set = false;
  };

  bool fail(const std::string& why) {
    if (out_.why.empty()) out_.why = why;
    return false;
  }

  bool setup() {
    const size_t n = static_cast<size_t>(m_.num_cols()), rows = static_cast<size_t>(m_.num_rows());
    x_.assign(n, 0.0);
    col_rows_.resize(n), row_terms_.resize(rows), own_.assign(rows, n);
    for (size_t j = 0; j < n; ++j) {
      if (is_semi_type(m_.col_type[j])) return fail("a semicontinuous column");
      const double lb = m_.col_lb[j], ub = m_.col_ub[j];
      const bool integral = is_integral_type(m_.col_type[j]);
      if (integral && (lb != std::round(lb) || ub != std::round(ub))) {
        return fail("column " + std::to_string(j) + " with a fractional integer bound");
      }
      const bool listed = integral && std::abs(lb) < 1e15 && std::abs(ub) < 1e15 && ub - lb <= kMaxRange;
      (listed ? listed_ : closed_).push_back(j);
      for (Index p = m_.A.begin(static_cast<Index>(j)); p < m_.A.end(static_cast<Index>(j)); ++p) {
        const size_t i = static_cast<size_t>(m_.A.index[p]);
        const double a = m_.A.value[p];
        if (a == 0.0) continue;
        col_rows_[j].push_back({i, a});
        if (listed) {
          row_terms_[i].push_back({j, a});
        } else if (own_[i] != n) {
          return fail("row " + std::to_string(i) + " with two columns that are not enumerated");
        } else {
          own_[i] = j;
        }
      }
    }
    // For the cuts: each row's range over the columns not yet set (lo_[k], hi_[k]: from the k-th listed one on), its
    // margin, and the least cost of those columns.
    const size_t d = listed_.size();
    act_.assign((d + 1) * rows, 0.0), lo_ = act_, hi_ = act_;
    cost_.assign(d + 1, 0.0), cost_mag_ = cost_;
    margin_.assign(rows, 0.0);
    for (size_t i = 0; i < rows; ++i) {
      double mag = 0.0;
      if (is_finite(m_.row_lb[i])) mag = std::abs(m_.row_lb[i]);
      if (is_finite(m_.row_ub[i])) mag = std::max(mag, std::abs(m_.row_ub[i]));
      for (const Term& t : row_terms_[i]) {
        mag += std::abs(t.a) * std::max(std::abs(m_.col_lb[t.at]), std::abs(m_.col_ub[t.at]));
      }
      margin_[i] = 16.0 * kUnit * static_cast<double>(row_terms_[i].size() + 9) * mag;
    }
    for (size_t k = d; k-- > 0;) {
      const size_t j = listed_[k];
      for (size_t i = 0; i < rows; ++i) {
        lo_[k * rows + i] = lo_[(k + 1) * rows + i], hi_[k * rows + i] = hi_[(k + 1) * rows + i];
      }
      for (const Term& t : col_rows_[j]) {
        const double p = t.a * m_.col_lb[j], q = t.a * m_.col_ub[j];
        lo_[k * rows + t.at] += std::min(p, q), hi_[k * rows + t.at] += std::max(p, q);
      }
      const double least = std::min(m_.obj[j] * m_.col_lb[j], m_.obj[j] * m_.col_ub[j]);
      cost_[k] = cost_[k + 1] + least, cost_mag_[k] = cost_mag_[k + 1] + std::abs(least);
    }
    return true;
  }

  // The first k listed columns are set; z and mag: their cost (with the offset) and the sum of its terms' magnitudes.
  void descend(size_t k, double z, double mag) {
    if (!out_.why.empty()) return;
    if (nodes_left_-- <= 0) {
      fail("too many assignments");
      return;
    }
    const size_t rows = row_terms_.size();
    const double* act = &act_[k * rows];
    const double* lo = &lo_[k * rows];
    const double* hi = &hi_[k * rows];
    for (size_t i = 0; i < rows; ++i) {
      if (own_[i] != x_.size()) continue;
      if (act[i] + lo[i] > m_.row_ub[i] + margin_[i] || act[i] + hi[i] < m_.row_lb[i] - margin_[i]) return;
    }
    double bound = z + cost_[k], bound_mag = mag + cost_mag_[k];
    for (size_t j : closed_) {
      double l = m_.col_lb[j], u = m_.col_ub[j];
      if (is_finite(l)) l -= 16.0 * kUnit * std::abs(l);
      if (is_finite(u)) u += 16.0 * kUnit * std::abs(u);
      for (const Term& t : col_rows_[j]) {
        double p = (m_.row_lb[t.at] - margin_[t.at] * 2.0 - act[t.at] - hi[t.at]) / t.a;
        double q = (m_.row_ub[t.at] + margin_[t.at] * 2.0 - act[t.at] - lo[t.at]) / t.a;
        if (t.a < 0.0) std::swap(p, q);
        l = std::max(l, p), u = std::min(u, q);
      }
      if (l > u) return;
      if (m_.obj[j] == 0.0) continue;
      const double least = m_.obj[j] * (m_.obj[j] > 0.0 ? l : u);
      bound += least, bound_mag += std::abs(least);
    }
    if (is_finite(bound) && bound >= out_.high - 1e-14 * bound_mag) return;
    if (k == listed_.size()) {
      leaf();
      return;
    }
    const size_t j = listed_[k];
    for (double v = m_.col_lb[j]; v <= m_.col_ub[j]; v += 1.0) {
      x_[j] = v;
      double* next = &act_[(k + 1) * rows];
      std::copy(act, act + rows, next);
      for (const Term& t : col_rows_[j]) next[t.at] += t.a * v;
      descend(k + 1, z + m_.obj[j] * v, mag + std::abs(m_.obj[j] * v));
    }
  }

  // n / a <= o.n / o.a.
  static bool at_most(const End& e, const End& o) {
    ExactSum s;  // n o.a - o.n a, whose sign turns with that of a o.a
    s.add(e.n, o.a);
    s.add(o.n, -e.a);
    const int g = s.sign();
    return (e.a > 0.0) == (o.a > 0.0) ? g <= 0 : g >= 0;
  }

  // The integer next to an end from inside (dir 1: the least integer >= it, -1: the largest <= it), as an End.
  bool integer_end(const End& e, int dir, End& r) {
    if (!(std::abs(e.value) < 1e15)) return fail("an integer column's value beyond 1e15");
    const double near = std::round(e.value);
    for (int s = -2; s <= 2; ++s) {
      r = End();
      r.value = near + dir * s;
      r.n.add(r.value);
      r.row = e.row, r.is_row = e.is_row, r.set = true;
      if (dir > 0 ? at_most(e, r) : at_most(r, e)) return true;
    }
    return fail("an integer column's value not found");
  }

  std::string name(const End& e, size_t j) const {
    return e.is_row ? "row " + std::to_string(e.row) : "column " + std::to_string(j);
  }

  // Every listed column is set: the closed forms and the verdict on this assignment.
  void leaf() {
    const size_t rows = row_terms_.size();
    std::string rounded;
    std::vector<ExactSum> act(rows);
    std::vector<double> mag(rows, 0.0);
    for (size_t i = 0; i < rows; ++i) {
      for (const Term& t : row_terms_[i]) act[i].add(t.a, x_[t.at]), mag[i] += std::abs(t.a * x_[t.at]);
    }
    const auto rounding = [&](size_t i, double side) {
      return kUnit * static_cast<double>(col_count(i) + 4) * (std::abs(side) + mag[i]);
    };
    for (size_t i = 0; i < rows; ++i) {
      if (own_[i] != x_.size()) continue;
      for (const bool lower : {true, false}) {
        const double side = lower ? m_.row_lb[i] : m_.row_ub[i];
        if (!is_finite(side)) continue;
        ExactSum over = act[i];
        over.add(-side);
        if (over.sign() == 0 || (over.sign() > 0) == lower) continue;
        if (std::abs(over.value()) > rounding(i, side)) return;
        rounded = "row " + std::to_string(i);
      }
    }
    ExactSum z;
    z.add(m_.obj_offset);
    for (size_t j : listed_) z.add(m_.obj[j], x_[j]);
    for (size_t j : closed_) {
      const bool integral = is_integral_type(m_.col_type[j]);
      std::vector<End> lower, upper;
      for (const bool low : {true, false}) {
        const double b = low ? m_.col_lb[j] : m_.col_ub[j];
        if (!is_finite(b)) continue;
        End e;
        e.n.add(b), e.value = b, e.slack = 4.0 * kUnit * std::abs(b), e.set = true;
        (low ? lower : upper).push_back(e);
      }
      for (const Term& t : col_rows_[j]) {
        for (const bool low : {true, false}) {
          const double side = low ? m_.row_lb[t.at] : m_.row_ub[t.at];
          if (!is_finite(side)) continue;
          End e;
          e.n.add(act[t.at], -1.0);
          e.n.add(side);
          e.a = t.a, e.value = e.n.value() / t.a;
          // (The closed-form term is at most |side| + the others' magnitude: twice those.)
          e.slack = 2.0 * rounding(t.at, side) / std::abs(t.a);
          e.row = t.at, e.is_row = true, e.set = true;
          (low == (t.a > 0.0) ? lower : upper).push_back(e);
        }
      }
      End l, u;  // the exact interval
      for (const End& e : lower) {
        if (!l.set || !at_most(e, l)) l = e;
      }
      for (const End& e : upper) {
        if (!u.set || !at_most(u, e)) u = e;
      }
      if (integral) {
        End r;
        if (l.set && !integer_end(l, 1, r)) return;
        if (l.set) l = r;
        if (u.set && !integer_end(u, -1, r)) return;
        if (u.set) u = r;
      }
      const double c = m_.obj[j];
      double lv = l.set ? l.value : -kInf, uv = u.set ? u.value : kInf;
      if (l.set && u.set && !at_most(l, u)) {  // empty: each side moved by its rounding
        lv = -kInf, uv = kInf;
        for (const End& e : lower) lv = std::max(lv, e.value - e.slack);
        for (const End& e : upper) uv = std::min(uv, e.value + e.slack);
        if (integral) lv = std::ceil(lv), uv = std::floor(uv);
        if (lv > uv) return;
        rounded = name(l.is_row ? l : u, j);
      }
      const double v = c > 0.0 ? lv : c < 0.0 ? uv : 0.0;
      if (!is_finite(v)) {
        fail("column " + std::to_string(j) + " is unbounded");
        return;
      }
      z.add(c, v);
      const End& e = c > 0.0 ? l : u;
      if (c != 0.0 && e.value == v) {  // an exact end n / a: what its rounding left out
        ExactSum rest = e.n;
        rest.add(e.a, -v);
        z.add(c, rest.value() / e.a);
      }
    }
    const double value = z.value();
    if (value < out_.low) out_.low = value, out_.rounded = rounded;
    if (rounded.empty()) out_.high = std::min(out_.high, value);
  }

  size_t col_count(size_t i) const { return row_terms_[i].size() + (own_[i] != x_.size()); }

  const Model& m_;
  long long nodes_left_;
  ExactOptimum out_;
  std::vector<size_t> listed_, closed_;  // the enumerated columns, the others
  std::vector<std::vector<Term>> col_rows_, row_terms_;  // row_terms_: the enumerated columns' only
  std::vector<size_t> own_;  // each row's column that is not enumerated (the column count: none)
  std::vector<double> margin_, act_, lo_, hi_, cost_, cost_mag_, x_;
};

inline ExactOptimum exact_optimum(const Model& m) { return ExactEnumeration(m).run(); }

}  // namespace milp_test
