#include "milp/solver/quad_answer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "milp/core/exact_sum.hpp"
#include "milp/solver/answer_check.hpp"

namespace milp {

namespace {

constexpr double kTol = 1e-6;

// Four units in the last place of v.
double ulp4(double v) {
  const double a = std::abs(v);
  return 4.0 * (std::nextafter(a, kInf) - a);
}

// A miss (positive: missed) of something whose largest term is `term`, taken as one above `tol`. What is not a number is
// missed.
void take(QuadAnswerCheck::Class& c, double miss, double term, Index at, double tol) {
  if (miss <= 0.0 || miss <= tol) return;  // the first also where tol is not a number: a free row's overflowed term
  ++c.missed;
  if (std::isnan(miss)) miss = kInf;
  if (c.at < 0 || miss > c.worst) c.worst = miss, c.at = at, c.term = term;
}

// The larger miss of lo <= s <= hi, where s = value() + more; -kInf without a finite side.
double side_miss(const ExactSum& s, double lo, double hi) {
  double miss = -kInf;
  for (const double side : {lo, hi}) {
    if (std::isinf(side)) continue;
    ExactSum d = s;
    d.add(-side);
    const double v = side == lo ? -d.value() : d.value();
    if (std::isnan(v)) return v;
    miss = std::max(miss, lo == hi ? std::abs(v) : v);
  }
  return miss;
}

std::string name_of(const std::vector<std::string>& names, Index i) {
  const std::string& s = names[static_cast<size_t>(i)];
  return s.empty() ? "#" + std::to_string(i) : s;
}

}  // namespace

bool answer_exact_quad() {
  const char* e = std::getenv("MILP_ANSWER_EXACT_QUAD");
  return (!e || !*e || std::strtol(e, nullptr, 10) > 0) && answer_exact_mode() > 0;  // on by default since T-0836
}

bool answer_retry_same() {
  const char* e = std::getenv("MILP_ANSWER_RETRY_SAME");
  return e && *e && std::strtol(e, nullptr, 10) > 0;
}

double QuadAnswerCheck::worst() const {
  return std::max({linear.worst, quadratic.worst, bounds.worst, integers.worst});
}

std::string QuadAnswerCheck::text(const Model& model) const {
  std::string s;
  const auto add = [&](const Class& c, const char* one, const char* many, const std::vector<std::string>& names) {
    if (c.missed == 0) return;
    char buf[96];
    std::snprintf(buf, sizeof buf, " by %.4g, largest term %.3g)", c.worst, c.term);
    s += (s.empty() ? "" : ", ") + std::to_string(c.missed) + " " + (c.missed == 1 ? one : many) + " (worst " +
         name_of(names, c.at) + buf;
  };
  add(linear, "linear row", "linear rows", model.row_names);
  add(quadratic, "quadratic row", "quadratic rows", model.row_names);
  add(bounds, "column bound", "column bounds", model.col_names);
  add(integers, "integer column", "integer columns", model.col_names);
  return s;
}

QuadAnswerCheck check_quad_answer(const Model& model, const std::vector<double>& x) {
  QuadAnswerCheck c;
  const Index n = model.num_cols(), m = model.num_rows();
  if (static_cast<Index>(x.size()) != n) return c;
  std::vector<ExactSum> sum(static_cast<size_t>(m), ExactSum(0.0));
  std::vector<double> largest(static_cast<size_t>(m), 0.0);
  std::vector<char> quadratic(static_cast<size_t>(m), 0);
  const auto term = [&](size_t i, double v) { largest[i] = std::max(largest[i], std::abs(v)); };
  for (Index j = 0; j < n; ++j) {
    const size_t k = static_cast<size_t>(j);
    const double v = x[k];
    double off = std::isfinite(v) ? side_miss(ExactSum(v), model.col_lb[k], model.col_ub[k]) : kInf;
    // 0 is allowed too, within the same tolerance (Model::violation): the routes return 1e-9 there.
    if (is_semi_type(model.col_type[k]) && std::isfinite(v)) off = std::min(off, std::abs(v));
    take(c.bounds, off, std::abs(v), j, kTol + ulp4(v));
    if (is_integral_type(model.col_type[k])) take(c.integers, std::abs(v - std::round(v)), std::abs(v), j, kTol);
    if (v == 0.0) continue;
    for (Index p = model.A.begin(j); p < model.A.end(j); ++p) {
      const size_t i = static_cast<size_t>(model.A.index[p]);
      sum[i].add_product(model.A.value[p], v);
      term(i, model.A.value[p] * v);
    }
  }
  for (size_t k = 0; k < model.qr_val.size(); ++k) {
    if (model.qr_val[k] == 0.0) continue;
    const size_t i = static_cast<size_t>(model.qr_row[k]);
    const double a = x[static_cast<size_t>(model.qr_i[k])], b = x[static_cast<size_t>(model.qr_j[k])];
    quadratic[i] = 1;
    sum[i].add_product(model.qr_val[k], a, b);
    term(i, model.qr_val[k] * a * b);
  }
  for (Index i = 0; i < m; ++i) {
    const size_t k = static_cast<size_t>(i);
    take(quadratic[k] ? c.quadratic : c.linear, side_miss(sum[k], model.row_lb[k], model.row_ub[k]), largest[k], i,
         kTol + ulp4(largest[k]));
  }
  return c;
}

double QuadAnswer::worst() const { return std::max(point.worst(), rounded.worst()); }

std::string QuadAnswer::text(const Model& model) const {
  std::string s = point.text(model);
  if (moved && !rounded.holds()) s += (s.empty() ? "" : "; ") + std::string("integers rounded: ") + rounded.text(model);
  return s;
}

QuadAnswer check_quad_answer_twice(const Model& model, const std::vector<double>& x) {
  QuadAnswer a;
  a.point = check_quad_answer(model, x);
  if (!answer_exact_round()) return a;
  const RoundedPoint r = round_integers(model, x);
  a.moved = r.moved, a.largest_off = r.largest_off;
  if (r.moved) a.rounded = check_quad_answer(model, r.x);
  return a;
}

double quad_objective_miss(const Model& model, const std::vector<double>& x, double value) {
  if (static_cast<Index>(x.size()) != model.num_cols()) return 0.0;
  const double own = model.exact_objective_value(0, x);
  double largest = std::abs(model.obj_offset);
  for (size_t j = 0; j < x.size(); ++j) largest = std::max(largest, std::abs(model.obj[j] * x[j]));
  for (size_t k = 0; k < model.q_val.size(); ++k) {
    const size_t i = static_cast<size_t>(model.q_row[k]), j = static_cast<size_t>(model.q_col[k]);
    largest = std::max(largest, std::abs((i == j ? 0.5 : 1.0) * model.q_val[k] * x[i] * x[j]));
  }
  const double miss = std::abs(value - own);
  if (miss <= kTol * std::max(1.0, std::abs(own)) + ulp4(largest)) return 0.0;
  return std::isnan(miss) ? kInf : miss;
}

}  // namespace milp
