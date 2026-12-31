// The objective's step (MILP_OBJ_STEP): see obj_step.hpp for the argument.
#include "milp/search/obj_step.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "milp/solver/recogniser_log.hpp"

namespace milp {

namespace {
std::atomic<int> g_mode_override{-1};
}  // namespace

int obj_step_mode() {
  static const int env = [] {
    const char* v = std::getenv("MILP_OBJ_STEP");
    const double x = v && *v ? std::atof(v) : kObjStepRows;  // on by default since T-1317
    return x >= kObjStepRows ? kObjStepRows : x > 0 ? 1 : 0;
  }();
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o >= kObjStepRows ? kObjStepRows : std::min(o, 1);
}

void set_obj_step(int mode) { g_mode_override.store(mode, std::memory_order_relaxed); }

std::atomic<long long>& obj_step_searches() {
  static std::atomic<long long> n{0};
  return n;
}

namespace {

// Euclid's algorithm on a >= b > 0, where a remainder within eps of 0 or of the divisor counts as none. Only a
// candidate: its rounding errors do not matter, as find_obj_step tests the result against every cost.
double near_gcd(double a, double b, double eps) {
  while (b > eps) {
    double r = std::fmod(a, b);
    if (b - r <= eps) r = 0.0;
    a = b, b = r;
  }
  return a;
}

// A term of a costed continuous column: c^T x at an optimal point has |v| times an integer of magnitude at most range
// (1 for a side or a bound: it is in the sum or not). round: how far v may lie from the exact number.
struct Term {
  double v, range, round;
};

// The terms of the costed continuous columns by the rows that hold them (obj_step.hpp has the argument). False: a column
// that such rows, or a bound, do not stop.
bool row_terms(const MipProblem& p, std::vector<Term>& terms) {
  const Index n = p.num_cols(), m = p.num_rows();
  // Twice the rounding of a product and a quotient, relative to the result.
  constexpr double kRound = 2.0 * std::numeric_limits<double>::epsilon();
  // a f, where f is exact or itself a rounded quotient.
  auto add = [&](double a, double f, bool f_exact, double range) {
    const double v = a * f;
    if (v == 0.0) return;
    const bool exact = f_exact && std::fma(a, f, -v) == 0.0;
    terms.push_back({std::abs(v), range, exact ? 0.0 : kRound * std::abs(v)});
  };
  std::vector<Index> cont(static_cast<size_t>(m), 0);  // the continuous columns in row i
  for (Index j = 0; j < n; ++j) {
    if (p.is_int[j]) continue;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) cont[p.A.index[k]] += p.A.value[k] != 0.0;
  }
  // c_j / a_ij where row i stops the costed column j, else 0. One column a row: it is the row's only continuous one.
  std::vector<double> factor(static_cast<size_t>(m), 0.0);
  std::vector<char> factor_exact(static_cast<size_t>(m), 0);
  std::vector<Index> stops;  // the entries of column j in the rows that stop it
  for (Index j = 0; j < n; ++j) {
    const double c = p.cost[j];
    if (c == 0.0 || p.is_int[j]) continue;
    const bool down = c > 0.0;
    // The side of an entry's row that stops x_j on its cost's way.
    auto side = [&](Index k) { return (p.A.value[k] > 0.0) == down ? p.row_lb[p.A.index[k]] : p.row_ub[p.A.index[k]]; };
    bool alone = true, equation = false;
    stops.clear();
    for (Index k = p.A.begin(j); k < p.A.end(j) && !equation; ++k) {
      const Index i = p.A.index[k];
      if (p.A.value[k] == 0.0) continue;
      if (cont[i] == 1 && p.row_lb[i] == p.row_ub[i]) {
        equation = true;
        stops.assign(1, k);
      } else if (is_finite(side(k))) {
        alone = alone && cont[i] == 1;
        stops.push_back(k);
      }
    }
    if (!equation) {
      const double b = down ? p.col_lb[j] : p.col_ub[j];
      if (!alone || (stops.empty() && !is_finite(b))) return false;
      if (is_finite(b)) add(b, c, true, 1.0);
    }
    for (const Index k : stops) {
      const Index i = p.A.index[k];
      const double a = p.A.value[k], f = c / a;
      if (!is_finite(f)) return false;
      factor[i] = f;
      factor_exact[i] = std::fma(f, a, -c) == 0.0;
      add(side(k), f, factor_exact[i], 1.0);
    }
  }
  for (Index j = 0; j < n; ++j) {
    if (!p.is_int[j]) continue;
    const double range = std::max(std::abs(p.col_lb[j]), std::abs(p.col_ub[j]));
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const Index i = p.A.index[k];
      if (factor[i] != 0.0) add(p.A.value[k], factor[i], factor_exact[i], range);
    }
  }
  return true;
}

}  // namespace

ObjStep find_obj_step(const MipProblem& p, double floor) {
  const bool rows = obj_step_mode() >= kObjStepRows;
  ObjStep s;
  std::vector<double> c;    // the distinct |c_j| of the integer columns and |v| of the terms
  std::vector<Term> terms;  // of the continuous ones
  s.integral = true;
  for (Index j = 0; j < p.num_cols(); ++j) {
    const double v = std::abs(p.cost[j]);
    if (v == 0.0) continue;
    ++s.costed;
    s.continuous += !p.is_int[j];
    s.integral = s.integral && v == std::round(v);
    if (p.is_int[j]) c.push_back(v);
  }
  auto refuse = [&](const char* why) {
    s.why = why;
    return s;
  };
  if (s.costed == 0) return refuse("no costs");
  if (s.continuous > 0 && !rows) return refuse("a costed continuous column");
  if (p.quadratic() || p.nonlinear()) return refuse("not linear");
  if (s.continuous > 0) {
    if (!p.implications.empty()) return refuse("a costed continuous column, and implications outside the rows");
    if (!row_terms(p, terms)) return refuse("a costed continuous column that no rows of integer columns hold");
    for (const Term& t : terms) c.push_back(t.v);
    if (c.empty()) return refuse("no terms");  // every costed column ends at 0
  } else if (rows && s.integral) {
    return refuse("integral costs of integer columns");
  }
  std::sort(c.begin(), c.end());
  c.erase(std::unique(c.begin(), c.end()), c.end());
  s.max_cost = c.back();
  if (!is_finite(s.max_cost)) return refuse("a cost that is not finite");

  // The candidate: a common divisor of all costs up to half the floor, then the largest cost over its whole multiple,
  // which is s to one rounding (Euclid's remainders carry the roundings of all the costs before).
  const double least = floor * s.max_cost;
  if (c.front() < least) return refuse("no step above the floor");  // s is at most the smallest cost
  double g = s.max_cost;
  for (size_t i = c.size(); i-- > 0 && g >= least;) g = near_gcd(g, c[i], 0.5 * least);
  if (g < least) return refuse("no step above the floor");
  g = s.max_cost / std::round(s.max_cost / g);
  s.tried = g;

  // The test. fma: c_j - s k_j with one rounding, so the distance itself is not lost in the product's.
  for (Index j = 0; j < p.num_cols(); ++j) {
    const double v = p.cost[j];
    if (v == 0.0 || !p.is_int[j]) continue;
    const double r = std::abs(std::fma(-g, std::round(v / g), v));
    if (r > 0.0) s.err += r * std::max(std::abs(p.col_lb[j]), std::abs(p.col_ub[j]));
  }
  for (const Term& t : terms) {
    const double r = std::abs(std::fma(-g, std::round(t.v / g), t.v)) + t.round;
    if (r > 0.0) s.err += r * t.range;
  }
  if (!(s.err <= kObjStepErr * obj_step_margin(g))) return refuse("costs off their multiples");
  if (!(obj_step_margin(g) <= kObjStepMargin * g)) return refuse("a step within the bounds' margin");
  if (!(std::abs(p.offset) <= kObjStepOffset * g)) return refuse("the constant is too large");
  s.step = g;
  return s;
}

void log_obj_step(const Logger& log, const ObjStep& s) {
  if (s.step > 0.0) {
    char held[48] = "";
    if (s.continuous > 0) std::snprintf(held, sizeof held, ", %d continuous by their rows", s.continuous);
    log.log(1, "Objective step (MILP_OBJ_STEP): %.12g over %d costed columns, largest cost %.12g, error at most %.3g%s%s\n",
            s.step, s.costed, s.max_cost, s.err, s.integral ? " (integral costs)" : "", held);
  } else {
    log.log(recogniser_level("MILP_OBJ_STEP", false),
            "Objective step (MILP_OBJ_STEP): none, %s (%d costed columns, %d continuous; tried %.12g, error %.3g)\n", s.why,
            s.costed, s.continuous, s.tried, s.err);
  }
}

}  // namespace milp
