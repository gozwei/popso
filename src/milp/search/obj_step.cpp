// The objective's step (MILP_OBJ_STEP): see obj_step.hpp for the argument.
#include "milp/search/obj_step.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace milp {

namespace {
std::atomic<int> g_mode_override{-1};
}  // namespace

int obj_step_mode() {
  static const int env = [] {
    const char* v = std::getenv("MILP_OBJ_STEP");
    return v && std::atof(v) > 0 ? 1 : 0;
  }();
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o >= 0 ? std::min(o, 1) : env;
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

}  // namespace

ObjStep find_obj_step(const MipProblem& p, double floor) {
  ObjStep s;
  std::vector<double> c;  // the distinct |c_j|
  s.integral = true;
  for (Index j = 0; j < p.num_cols(); ++j) {
    const double v = std::abs(p.cost[j]);
    if (v == 0.0) continue;
    ++s.costed;
    s.continuous += !p.is_int[j];
    s.integral = s.integral && v == std::round(v);
    c.push_back(v);
  }
  auto refuse = [&](const char* why) {
    s.why = why;
    return s;
  };
  if (c.empty()) return refuse("no costs");
  std::sort(c.begin(), c.end());
  c.erase(std::unique(c.begin(), c.end()), c.end());
  s.max_cost = c.back();
  if (s.continuous > 0) return refuse("a costed continuous column");
  if (p.quadratic() || p.nonlinear()) return refuse("not linear");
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
    if (v == 0.0) continue;
    const double r = std::abs(std::fma(-g, std::round(v / g), v));
    if (r > 0.0) s.err += r * std::max(std::abs(p.col_lb[j]), std::abs(p.col_ub[j]));
  }
  if (!(s.err <= kObjStepErr * obj_step_margin(g))) return refuse("costs off their multiples");
  if (!(obj_step_margin(g) <= kObjStepMargin * g)) return refuse("a step within the bounds' margin");
  if (!(std::abs(p.offset) <= kObjStepOffset * g)) return refuse("the constant is too large");
  s.step = g;
  return s;
}

void log_obj_step(const Logger& log, const ObjStep& s) {
  if (s.step > 0.0) {
    log.log(1, "Objective step (MILP_OBJ_STEP): %.12g over %d costed columns, largest cost %.12g, error at most %.3g%s\n",
            s.step, s.costed, s.max_cost, s.err, s.integral ? " (integral costs)" : "");
  } else {
    log.log(1, "Objective step (MILP_OBJ_STEP): none, %s (%d costed columns, %d continuous; tried %.12g, error %.3g)\n",
            s.why, s.costed, s.continuous, s.tried, s.err);
  }
}

}  // namespace milp
