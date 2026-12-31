// MILP_OBJ_STEP (T-0510; 4 by default since T-1317; search/obj_step.hpp): the objective's step s, its detection and its
// refusals, and the search that prunes by it, against the optimum by enumeration.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/obj_step.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// The switch set for the scope, then back to the environment.
struct StepMode {
  explicit StepMode(int mode) { set_obj_step(mode); }
  ~StepMode() { set_obj_step(-1); }
};

// The same numbers with every standard library.
struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed) {}
  std::uint64_t next() {
    s += 0x9e3779b97f4a7c15ull;
    std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  int in(int lo, int hi) { return lo + static_cast<int>(next() % static_cast<std::uint64_t>(hi - lo + 1)); }
};

// Integer columns of the given costs in [0, ub] and one row that keeps presolve out of it.
MipProblem problem(const std::vector<double>& cost, double ub = 10.0, double offset = 0.0, bool last_continuous = false) {
  ModelBuilder b;
  const Index r = b.add_row("r", 1.0, kInf);
  for (size_t j = 0; j < cost.size(); ++j) {
    const bool cont = last_continuous && j + 1 == cost.size();
    b.add_coef(r, b.add_col("x" + std::to_string(j), cost[j], 0.0, ub, cont ? VarType::Continuous : VarType::Integer), 1.0);
  }
  Model m = b.build();
  m.obj_offset = offset;
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

void check_step(const std::vector<double>& cost, double step) {
  const ObjStep s = find_obj_step(problem(cost));
  if (!CHECK(std::abs(s.step - step) <= 1e-14 * step && s.err <= kObjStepErr * obj_step_margin(step))) {
    std::printf("  costs %.17g ... (%zu): step %.17g for %.17g, error %.3g, %s\n", cost[0], cost.size(), s.step, step, s.err, s.why);
  }
}

// why: nullptr for any.
void check_refused(const MipProblem& p, const char* why) {
  const ObjStep s = find_obj_step(p);
  if (!CHECK(s.step == 0.0 && (why == nullptr || std::string(s.why) == why))) {
    std::printf("  step %.17g, \"%s\", expected \"%s\" (tried %.17g, error %.3g)\n", s.step, s.why, why ? why : "any", s.tried, s.err);
  }
}

// min c^T x + offset over integers 0 <= x <= ub with rows of integer coefficients. c_j = step k_j + off_j.
struct Small {
  double step = 1.0, offset = 0.0;
  std::vector<int> k, ub;
  std::vector<double> cost;
  std::vector<std::vector<int>> rows;  // a x >= b
  std::vector<int> b;

  Model model() const {
    ModelBuilder m;
    for (size_t j = 0; j < k.size(); ++j) m.add_col("x" + std::to_string(j), cost[j], 0.0, ub[j], VarType::Integer);
    for (size_t i = 0; i < rows.size(); ++i) {
      const Index r = m.add_row("r" + std::to_string(i), b[i], kInf);
      for (size_t j = 0; j < k.size(); ++j) {
        if (rows[i][j] != 0) m.add_coef(r, static_cast<Index>(j), rows[i][j]);
      }
    }
    Model out = m.build();
    out.obj_offset = offset;
    return out;
  }
  // The least c^T x without the constant over all points, and of the least sum k_j x_j; false: no point.
  bool enumerate(double* best_value, long long* best_k) const {
    const size_t n = k.size();
    std::vector<int> x(n, 0);
    *best_value = kInf;
    *best_k = 0;
    bool any = false;
    for (;;) {
      bool ok = true;
      for (size_t i = 0; i < rows.size() && ok; ++i) {
        int a = 0;
        for (size_t j = 0; j < n; ++j) a += rows[i][j] * x[j];
        ok = a >= b[i];
      }
      if (ok) {
        long long sum = 0;
        double v = 0.0;
        for (size_t j = 0; j < n; ++j) sum += static_cast<long long>(k[j]) * x[j], v += cost[j] * x[j];
        *best_k = any ? std::min(*best_k, sum) : sum;
        *best_value = std::min(*best_value, v);
        any = true;
      }
      size_t j = 0;
      while (j < n && x[j] == ub[j]) x[j++] = 0;
      if (j == n) return any;
      ++x[j];
    }
  }
};

Small random_small(Rng& rng, double step) {
  Small s;
  s.step = step;
  s.offset = step * rng.in(-50, 50) + 0.37 * rng.in(-3, 3);  // no multiple of the step
  // Costs close to the columns' share of the rows, so that many points lie within a few steps of the optimum and the last
  // improvement is often a single step.
  const int n = 13, m = rng.in(2, 3);
  for (int i = 0; i < m; ++i) {
    std::vector<int> a;
    for (int j = 0; j < n; ++j) a.push_back(rng.in(0, 7) == 0 ? -rng.in(1, 9) : rng.in(20, 90));
    s.rows.push_back(a);
  }
  for (int j = 0; j < n; ++j) {
    int sum = 0;
    for (const std::vector<int>& a : s.rows) sum += a[static_cast<size_t>(j)];
    s.k.push_back(std::max(1, sum / m + rng.in(-3, 3)));
    s.ub.push_back(rng.in(0, 4) == 0 ? 2 : 1);
    s.cost.push_back(step * s.k.back());
  }
  for (const std::vector<int>& a : s.rows) {
    int most = 0;
    for (int j = 0; j < n; ++j) most += std::max(0, a[static_cast<size_t>(j)]) * s.ub[static_cast<size_t>(j)];
    s.b.push_back(most / 2 - rng.in(0, 9));
  }
  return s;
}

SolverParams exact_params(bool presolve) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.presolve = presolve;
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 0.0;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

}  // namespace

TEST(obj_step_default) {
  if (std::getenv("MILP_OBJ_STEP") == nullptr) CHECK_EQ(obj_step_mode(), kObjStepRows);  // since T-1317; before: 0
  {
    StepMode off(0);
    CHECK_EQ(obj_step_mode(), 0);
  }
  for (const int value : {1, 2, 3, 4, 5}) {
    StepMode on(value);
    CHECK_EQ(obj_step_mode(), value < kObjStepRows ? 1 : kObjStepRows);
  }
}

TEST(obj_step_found) {
  StepMode on(1);  // the integer columns' costs alone (T-0510); the default, 4, is obj_step_rows_found's
  check_step({-4.4865}, 4.4865);             // one costed column: its cost
  check_step({0.1, 0.2, 0.3, 0.7}, 0.1);     // 0.3 and 0.7 are no multiples of the double 0.1
  check_step({1.1, -2.2, 3.3, 0.0}, 1.1);    // signs and columns without a cost
  check_step({0.25, 0.75, 17.5}, 0.25);
  check_step({1.0 / 3.0, 2.0 / 3.0, 5.0}, 1.0 / 3.0);
  check_step({6.0, 10.0, 14.0}, 2.0);        // integers with a common divisor
  check_step({3.0, 5.0}, 1.0);               // the integral rule's own case
  check_step({2.0, 0.004}, 0.004);           // above the floor (2e-3)
  // Exact multiples need no finite bound.
  const ObjStep s = find_obj_step(problem({0.25, 0.75}, kInf));
  CHECK(s.step == 0.25 && s.err == 0.0);
  // The constant is no part of the test.
  CHECK_NEAR(find_obj_step(problem({0.1, 0.3}, 10.0, 12.3456789)).step, 0.1, 1e-15);
  // The error is the costs' distance from the multiples times the bounds, whatever is accepted.
  const ObjStep near = find_obj_step(problem({1.0, 2.0 + 5e-9}, 10.0));
  CHECK(near.step > 0.0 && near.err >= 2e-8 && near.err <= 1e-7);
}

TEST(obj_step_refused) {
  StepMode on(1);
  // Multiples of a step but for a rounding that the bounds carry past a tenth of the margin.
  check_refused(problem({1.0, 2.0 + 1e-6}), "costs off their multiples");
  check_refused(problem({0.1, 0.3 + 1e-7}), "costs off their multiples");
  check_refused(problem({1.0, 2.0 + 5e-9}, 1000.0), "costs off their multiples");
  check_refused(problem({0.1, 0.3}, kInf), "costs off their multiples");  // off by an ulp, without a bound
  // No step below the floor, 1e-3 of the largest cost, though the costs are multiples of one.
  check_refused(problem({1.0, 0.0005}), "no step above the floor");
  check_refused(problem({5000.0, 5003.0}), "no step above the floor");
  check_refused(problem({2.0, 2.003}), nullptr);
  check_refused(problem({1.0, std::sqrt(2.0), std::sqrt(3.0)}), nullptr);
  // A step that the margin of the LP bounds would fill.
  check_refused(problem({1e-6, 3e-6}), "a step within the bounds' margin");
  check_refused(problem({0.1, 0.2}, 10.0, 1e10), "the constant is too large");
  check_refused(problem({0.5, 1.5}, 10.0, 0.0, true), "a costed continuous column");
  check_refused(problem({0.0, 0.0}), "no costs");
}

// The search with the step gives the optimum by enumeration, with presolve and without, and its bound is one. Every
// objective is step K plus the constant, so an answer that lost the optimum is off by a step.
TEST(obj_step_search_enumerated) {
  StepMode on(1);
  Rng rng(5100001);
  int solved = 0;
  long long nodes = 0;
  const long long before = obj_step_searches();
  for (const double step : {0.1, 0.25, 1.0 / 3.0, 0.0375, 4.4865, 7.0, 250.0}) {
    for (int t = 0; t < milp_test::sanitized_count(30, 6); ++t) {
      const Small s = random_small(rng, step);
      double value = 0.0;
      long long k = 0;
      const bool any = s.enumerate(&value, &k);
      const double opt = step * static_cast<double>(k) + s.offset, tol = 1e-6 * std::max(1.0, std::abs(opt));
      const Model m = s.model();
      for (const bool presolve : {false, true}) {
        const SolveResult r = solve(m, exact_params(presolve));
        const bool ok = any ? r.status == Status::Optimal && r.has_solution && std::abs(r.objective - opt) <= tol && r.bound <= opt + tol
                            : r.status == Status::Infeasible;
        if (!CHECK(ok)) {
          std::printf("  step %g, model %d, presolve %d: %s %.12g, bound %.12g, optimum %.12g\n", step, t, presolve,
                      to_string(r.status), r.objective, r.bound, any ? opt : kInf);
        }
        solved += ok && any;
        nodes += r.stats.nodes;
      }
    }
  }
  CHECK(solved > 0 && nodes > 0);
  CHECK(obj_step_searches() > before);
}

// Costs a few 1e-5 off their multiples: points of one K differ in value, and the best of them is the optimum. The step is
// refused, and the answer is the enumeration's to far less than those differences.
TEST(obj_step_search_near_multiples) {
  StepMode on(1);
  Rng rng(5100002);
  for (const double step : {0.1, 1.0, 7.0}) {
    for (int t = 0; t < milp_test::sanitized_count(30, 6); ++t) {
      Small s = random_small(rng, step);
      for (size_t j = 0; j < s.cost.size(); ++j) s.cost[j] += 2e-5 * step * rng.in(j == 0 ? 1 : 0, 3);
      double value = 0.0;
      long long k = 0;
      if (!s.enumerate(&value, &k)) continue;
      const Model m = s.model();
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      CHECK(find_obj_step(p).step == 0.0);
      const double opt = value + s.offset;
      const SolveResult r = solve(m, exact_params(t % 2 != 0));
      if (!CHECK(r.status == Status::Optimal && std::abs(r.objective - opt) <= 2e-6 * step)) {
        std::printf("  step %g, model %d: %s %.12g, optimum %.12g\n", step, t, to_string(r.status), r.objective, opt);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// MILP_OBJ_STEP=4 (T-1306): costed continuous columns by the rows that hold them (row_terms), and fractional costs.

namespace {

// min c z with a z - sum k_j x_j >= side over integers x_j in [0, ub]; z in [lb, inf). second: a continuous column in
// [0, 1] with this coefficient in the row.
struct Epigraph {
  std::vector<double> k;
  double c = 1.0, a = 1.0, side = 0.0, lb = -kInf, ub = 1.0, second = 0.0;
  bool equation = false;

  MipProblem problem() const {
    ModelBuilder b;
    const Index r = b.add_row("hold", side, equation ? side : kInf);
    const Index pick = b.add_row("pick", 1.0, kInf);
    b.add_coef(r, b.add_col("z", c, lb, kInf, VarType::Continuous), a);
    for (size_t j = 0; j < k.size(); ++j) {
      const Index x = b.add_col("x" + std::to_string(j), 0.0, 0.0, ub, VarType::Integer);
      b.add_coef(r, x, -k[j]);
      b.add_coef(pick, x, 1.0);
    }
    const Index w = b.add_col("w", 0.0, 0.0, 1.0, VarType::Continuous);
    if (second != 0.0) b.add_coef(r, w, second);
    // z <= 1e6 + w: it stops z on the way that its cost does not press it, so w does no harm there.
    const Index far = b.add_row("far", -kInf, 1e6);
    b.add_coef(far, 0, 1.0);
    b.add_coef(far, w, -1.0);
    MipProblem p;
    REQUIRE(MipProblem::from_model(b.build(), &p));
    return p;
  }
};

void check_rows_step(const Epigraph& e, double step) {
  const ObjStep s = find_obj_step(e.problem());
  if (!CHECK(std::abs(s.step - step) <= 1e-14 * step && s.err <= kObjStepErr * obj_step_margin(step))) {
    std::printf("  k %.17g ..., c %g, a %g, side %g: step %.17g for %.17g, error %.3g, %s\n", e.k[0], e.c, e.a, e.side, s.step,
                step, s.err, s.why);
  }
}

}  // namespace

TEST(obj_step_rows_found) {
  StepMode on(4);
  // nsrand-ipx: one free column, z >= 160 (k x).
  Epigraph e{{160.0, 320.0, 1120.0, 4800.0}};
  check_rows_step(e, 160.0);
  CHECK(find_obj_step(e.problem()).err == 0.0);
  e.ub = kInf;  // exact multiples need no finite bound
  check_rows_step(e, 160.0);
  e.ub = 1.0;
  e.side = -480.0, e.lb = 0.0;  // a side and a bound on the multiples
  check_rows_step(e, 160.0);
  e.side = 200.0;  // a side off them: a finer step
  check_rows_step(e, 40.0);
  e.side = 0.0, e.lb = 400.0;  // a bound off them
  check_rows_step(e, 80.0);
  e.lb = -kInf, e.equation = true, e.c = -2.0;  // an equation, either sign of the cost
  check_rows_step(e, 320.0);
  // A row scaled by 3 and a cost that is no exact double: the terms carry their rounding.
  check_rows_step(Epigraph{{0.1, 0.3, 0.7}, 3.0, 3.0}, 0.1);
  check_rows_step(Epigraph{{1.0, 2.0, 7.0}, 1.0 / 450.0}, 1.0 / 450.0);
  check_rows_step(Epigraph{{3.0, 5.0, 8.0}, 1.0, 14.0}, 1.0 / 14.0);
  CHECK(find_obj_step(Epigraph{{3.0, 5.0, 8.0}, 1.0, 14.0}.problem()).err > 0.0);
  // Fractional costs of integer columns, as value 1.
  check_step({0.1, 0.2, 0.3, 0.7}, 0.1);
  check_step({0.5, 2.0}, 0.5);
}

TEST(obj_step_rows_refused) {
  const char* const kNoRows = "a costed continuous column that no rows of integer columns hold";
  Epigraph e{{160.0, 320.0, 1120.0}};
  {
    StepMode on(1);  // value 1 is T-0510's
    check_refused(e.problem(), "a costed continuous column");
    check_step({6.0, 10.0, 14.0}, 2.0);
  }
  StepMode on(4);
  // T-0510's own class, integral costs of integer columns, is value 1's.
  check_refused(problem({6.0, 10.0, 14.0}), "integral costs of integer columns");
  check_refused(problem({3.0, 5.0}), "integral costs of integer columns");
  check_refused(problem({0.0, 0.0}), "no costs");
  // A row that stops z and holds a second continuous column.
  e.second = 1.0;
  check_refused(e.problem(), kNoRows);
  e.equation = true;
  check_refused(e.problem(), kNoRows);
  e.second = 0.0;
  CHECK(find_obj_step(e.problem()).step > 0.0);
  e.equation = false;
  // Nothing stops z on its cost's way (the problem is unbounded).
  e.c = -1.0;
  MipProblem open = e.problem();
  for (double& hi : open.row_ub) hi = kInf;
  check_refused(open, kNoRows);
  e.c = 1.0;
  // An implication outside the rows may fix z at 0.
  MipProblem p = e.problem();
  CHECK(find_obj_step(p).step == 160.0);
  p.implications.push_back({1, 1.0, 0});
  check_refused(p, "a costed continuous column, and implications outside the rows");
  // Terms off their multiples by more than the margin, and a rounding without a finite bound.
  check_refused(Epigraph{{0.1, 0.3 + 1e-7}, 1.0, 1.0, 0.0, -kInf, 10.0}.problem(), "costs off their multiples");
  check_refused(Epigraph{{3.0, 5.0, 8.0}, 1.0, 14.0, 0.0, -kInf, kInf}.problem(), "costs off their multiples");
}

namespace {

// A Small whose costs hang on continuous columns z_i, each held by rows a z_i - sum (a c_j / c_z) x_j >= side (or <=, or
// =). Its value at integer x is worked out piece by piece, so the enumeration needs no LP.
struct Held {
  Small s;
  struct Row {
    size_t z = 0;                // the column it holds
    double a = 1.0, side = 0.0;  // the coefficient of z, the right-hand side
    std::vector<double> x;
    bool second = false;  // a trap: the uncosted continuous column w in [0, wub] is in it with z's coefficient
    bool eq = false;
  };
  std::vector<double> zc, zlb, zub;  // costs and bounds of the z
  std::vector<Row> rows;
  double wub = 0.0;
  std::vector<double> direct;  // costs of the integer columns' own
  // linked: a continuous column u = x0 - x1 - x2 in [-2, 1.5] of the cost ucost. Presolve may take x0 out by that
  // equation, which puts u into the rows that hold the z.
  bool linked = false;
  double ucost = 0.0;

  Model model() const {
    ModelBuilder m;
    const size_t n = s.k.size();
    for (size_t j = 0; j < n; ++j) m.add_col("x" + std::to_string(j), direct[j], 0.0, s.ub[j], VarType::Integer);
    std::vector<Index> z;
    for (size_t i = 0; i < zc.size(); ++i) {
      z.push_back(m.add_col("z" + std::to_string(i), zc[i], zlb[i], zub[i], VarType::Continuous));
    }
    const Index w = wub > 0.0 ? m.add_col("w", 0.0, 0.0, wub, VarType::Continuous) : -1;
    for (size_t i = 0; i < s.rows.size(); ++i) {
      const Index r = m.add_row("r" + std::to_string(i), s.b[i], kInf);
      for (size_t j = 0; j < n; ++j) {
        if (s.rows[i][j] != 0) m.add_coef(r, static_cast<Index>(j), s.rows[i][j]);
      }
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      const Row& q = rows[i];
      const bool ge = (q.a > 0.0) == (zc[q.z] > 0.0);  // the row stops z on its cost's way
      const Index r = m.add_row("h" + std::to_string(i), ge || q.eq ? q.side : -kInf, !ge || q.eq ? q.side : kInf);
      for (size_t j = 0; j < n; ++j) {
        if (q.x[j] != 0.0) m.add_coef(r, static_cast<Index>(j), q.x[j]);
      }
      m.add_coef(r, z[q.z], q.a);
      if (q.second) m.add_coef(r, w, zc[q.z] > 0.0 ? q.a : -q.a);
    }
    if (linked) {
      const Index r = m.add_row("link", 0.0, 0.0);
      for (Index j = 0; j < 3; ++j) m.add_coef(r, j, j == 0 ? 1.0 : -1.0);
      m.add_coef(r, m.add_col("u", ucost, -2.0, 1.5, VarType::Continuous), -1.0);
    }
    Model out = m.build();
    out.obj_offset = s.offset;
    return out;
  }

  // The least objective over all integer points, each z at the best value its rows and bounds leave. False: no point.
  bool enumerate(double* best) const {
    const size_t n = s.k.size();
    std::vector<int> x(n, 0);
    bool any = false;
    *best = kInf;
    for (;;) {
      bool ok = true;
      for (size_t i = 0; i < s.rows.size() && ok; ++i) {
        int a = 0;
        for (size_t j = 0; j < n; ++j) a += s.rows[i][j] * x[j];
        ok = a >= s.b[i];
      }
      const int u = x[0] - x[1] - x[2];
      if (linked) ok = ok && u >= -2 && u <= 1;
      if (ok) {
        long double v = s.offset;
        if (linked) v += static_cast<long double>(ucost) * u;
        for (size_t j = 0; j < n; ++j) v += static_cast<long double>(direct[j]) * x[j];
        for (size_t i = 0; i < zc.size() && ok; ++i) {
          const bool down = zc[i] > 0.0;
          long double at = down ? zlb[i] : zub[i];
          for (const Row& q : rows) {
            if (q.z != i) continue;
            long double r = q.side;
            for (size_t j = 0; j < n; ++j) r -= static_cast<long double>(q.x[j]) * x[j];
            r /= q.a;
            if (q.second) r += down ? -static_cast<long double>(wub) : static_cast<long double>(wub);
            if (q.eq) {
              ok = r >= zlb[i] - 1e-9 && r <= zub[i] + 1e-9;
              at = r;
              break;
            }
            at = down ? std::max(at, r) : std::min(at, r);
          }
          ok = ok && at >= zlb[i] - 1e-9 && at <= zub[i] + 1e-9;
          v += zc[i] * at;
        }
        if (ok) any = true, *best = std::min(*best, static_cast<double>(v));
      }
      size_t j = 0;
      while (j < n && x[j] == s.ub[j]) x[j++] = 0;
      if (j == n) return any;
      ++x[j];
    }
  }
};

// The last three are traps: the objective has values off the multiples of the step.
enum Shape { kEpigraph, kScaled, kEquation, kTwo, kMinMax, kMixed, kNegative, kLinked, kOddBound, kSecond, kOddSide, kShapes };
const char* const kShapeName[] = {"epigraph", "scaled", "equation", "two", "min max", "mixed",
                                  "negative", "linked", "odd bound", "second", "odd side"};

Held random_held(Rng& rng, double step, int shape) {
  Held h;
  h.s = random_small(rng, step);
  const size_t n = h.s.k.size();
  h.direct.assign(n, 0.0);
  const double kA[] = {1.0, 2.0, 0.5, 4.0, 3.0, -1.0, -2.0}, kC[] = {1.0, 3.0, 0.25, 2.0};
  auto any_a = [&] { return kA[rng.in(0, 6)]; };
  auto any_c = [&] { return kC[rng.in(0, 3)]; };
  auto add_z = [&](double c, double lb) {
    h.zc.push_back(c), h.zlb.push_back(lb), h.zub.push_back(kInf);
    return h.zc.size() - 1;
  };
  // c_z z >= the sum of k_j step x_j over the columns of `part` (0 all, 1 the first half, 2 the second), plus q step.
  auto hold = [&](size_t z, double a, int part, double q) -> Held::Row& {
    Held::Row r;
    r.z = z, r.a = a;
    const double f = a / h.zc[z];
    for (size_t j = 0; j < n; ++j) {
      const bool in = part == 0 || (part == 1) == (j < n / 2);
      r.x.push_back(in ? -f * (step * h.s.k[j]) : 0.0);
    }
    r.side = f * (step * q);
    h.rows.push_back(r);
    return h.rows.back();
  };
  switch (shape) {
    case kEpigraph: hold(add_z(1.0, rng.in(0, 1) ? -kInf : 0.0), 1.0, 0, rng.in(-3, 3)); break;
    case kScaled: hold(add_z(any_c(), rng.in(0, 1) ? -kInf : 0.0), any_a(), 0, rng.in(-3, 3)); break;
    case kEquation: hold(add_z(any_c(), -kInf), any_a(), 0, rng.in(-3, 3)).eq = true; break;
    case kNegative: hold(add_z(-any_c(), -kInf), any_a(), 0, rng.in(-3, 3)); break;
    case kTwo: {
      const size_t y = add_z(any_c(), -kInf), z = add_z(any_c(), -kInf);
      hold(y, any_a(), 1, rng.in(-3, 3));
      hold(z, any_a(), 2, rng.in(-3, 3));
      if (rng.in(0, 1)) hold(z, 1.0, 1, rng.in(-5, 5));
      break;
    }
    case kMinMax: {
      const size_t z = add_z(any_c(), -kInf);
      hold(z, any_a(), 1, rng.in(-9, 9));
      hold(z, any_a(), 2, rng.in(-9, 9));
      hold(z, 1.0, 0, -rng.in(100, 400));
      break;
    }
    case kMixed: {
      hold(add_z(any_c(), -kInf), any_a(), 1, rng.in(-3, 3));
      for (size_t j = n / 2; j < n; ++j) h.direct[j] = step * h.s.k[j];
      break;
    }
    case kLinked: {
      hold(add_z(any_c(), -kInf), any_a(), 0, rng.in(-3, 3));
      h.linked = true;
      h.ucost = step * rng.in(-2, 2);
      break;
    }
    case kOddBound: hold(add_z(1.0, step * (rng.in(150, 420) + 0.1 * rng.in(1, 9))), 1.0, 0, 0.0); break;
    case kSecond:
      h.wub = step * 0.1 * rng.in(1, 9);
      hold(add_z(1.0, -kInf), 1.0, 0, 0.0).second = true;
      break;
    default: hold(add_z(1.0, -kInf), 1.0, 0, 0.1 * rng.in(1, 9)); break;
  }
  return h;
}

}  // namespace

// The search with the step gives the optimum by enumeration, with presolve and without. MILP_TEST_SCALE: that many times
// the models.
TEST(obj_step_rows_enumerated) {
  StepMode on(4);
  Rng rng(12930001);
  const char* scale = std::getenv("MILP_TEST_SCALE");
  const int per = milp_test::sanitized_count(2, 2) * (scale ? std::max(1, std::atoi(scale)) : 1);
  for (int shape = 0; shape < kShapes; ++shape) {
    int found = 0, full = 0, models = 0, runs = 0, wrong = 0;
    const long long before = obj_step_searches();
    for (const double step : {0.1, 0.25, 1.0 / 3.0, 1.0 / 14.0, 1.0 / 450.0, 0.0375, 4.4865, 7.0, 160.0}) {
      for (int t = 0; t < per; ++t) {
        const Held h = random_held(rng, step, shape);
        double opt = 0.0;
        const bool any = h.enumerate(&opt);
        const Model m = h.model();
        MipProblem p;
        REQUIRE(MipProblem::from_model(m, &p));
        const double s = find_obj_step(p).step;
        ++models, found += s > 0.0, full += s >= 0.99 * step;
        if (shape == kSecond) CHECK(s == 0.0);
        if (shape == kOddBound || shape == kOddSide) CHECK(s < 0.6 * step);
        for (const bool presolve : {false, true}) {
          const SolveResult r = solve(m, exact_params(presolve));
          const double tol = 1e-6 * std::max(1.0, std::abs(opt));
          const bool ok = any ? r.status == Status::Optimal && r.has_solution && std::abs(r.objective - opt) <= tol && r.bound <= opt + tol
                              : r.status == Status::Infeasible;
          ++runs;
          if (!CHECK(ok)) {
            ++wrong;
            std::printf("  %s, step %g, model %d, presolve %d: %s %.12g, bound %.12g, optimum %.12g\n", kShapeName[shape], step, t,
                        presolve, to_string(r.status), r.objective, r.bound, any ? opt : kInf);
          }
        }
      }
    }
    std::printf("  rows, %-9s: %d models, a step on %d, the full one on %d; %d runs, %d wrong, %lld searches by a step\n",
                kShapeName[shape], models, found, full, runs, wrong, obj_step_searches() - before);
    if (shape < kOddBound) CHECK(full > 0 && obj_step_searches() > before);
  }
}

// A start that the presolved problem refuses is a cutoff by its objective, and its z may be above the value that its
// integers give: the objective is then no multiple of the step, by however little. The optimum is below it and is found.
// (Taken as the multiple within 1e-4 steps, as in value 1, it pruned the optimum: INFEASIBLE.)
TEST(obj_step_rows_slack_cutoff) {
  StepMode on(4);
  Rng rng(13060001);
  for (const double step : {0.1, 4.4865, 160.0}) {
    for (const double slack : {1e-3, 9e-5, 5e-5, 2e-5}) {
      const Held h = random_held(rng, step, kEpigraph);
      double opt = 0.0;
      if (!h.enumerate(&opt)) continue;
      MipProblem p;
      REQUIRE(MipProblem::from_model(h.model(), &p));
      CHECK(find_obj_step(p).step >= 0.99 * step);
      SearchOptions o;
      o.start.assign(static_cast<size_t>(p.num_cols()), 0.0);  // breaks the rows
      o.start_objective = opt + slack * step;
      const MipResult r = branch_and_bound(p, exact_params(false), Logger(0), Timer(), o);
      if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective - opt) <= 1e-6 * std::max(1.0, std::abs(opt)))) {
        std::printf("  step %g, cutoff %g steps above the optimum %.12g: %s %.12g\n", step, slack, opt, to_string(r.status),
                    r.objective);
      }
    }
  }
}

// The same cutoff where every costed column is integer, as if a presolve had put the rows' terms in the place of z after the
// start's objective was taken (T-1312). Value 4 finds the optimum there too.
TEST(obj_step_integer_costs_slack_cutoff) {
  StepMode on(4);
  Rng rng(13120001);
  int by_step = 0;
  for (const double step : {0.1, 0.25, 4.4865}) {
    for (const double slack : {1e-3, 9e-5, 5e-5, 2e-5}) {
      const Small s = random_small(rng, step);
      double value = 0.0;
      long long k = 0;
      if (!s.enumerate(&value, &k)) continue;
      const double opt = value + s.offset;
      MipProblem p;
      REQUIRE(MipProblem::from_model(s.model(), &p));
      const ObjStep found = find_obj_step(p);
      CHECK(found.step >= 0.99 * step && found.continuous == 0);
      SearchOptions o;
      o.start.assign(static_cast<size_t>(p.num_cols()), 0.0);  // breaks the rows
      o.start_objective = opt + slack * step;
      const long long before = obj_step_searches();
      const MipResult r = branch_and_bound(p, exact_params(false), Logger(0), Timer(), o);
      by_step += obj_step_searches() > before;
      if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective - opt) <= 1e-6 * std::max(1.0, std::abs(opt)))) {
        std::printf("  step %g, cutoff %g steps above the optimum %.12g: %s %.12g\n", step, slack, opt, to_string(r.status),
                    r.objective);
      }
    }
  }
  CHECK(by_step > 0);
}
