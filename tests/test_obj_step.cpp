// MILP_OBJ_STEP (T-0510; search/obj_step.hpp): the objective's step s, its detection and its refusals, and the search that
// prunes by it, against the optimum by enumeration.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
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

TEST(obj_step_default_off) {
  if (std::getenv("MILP_OBJ_STEP") == nullptr) CHECK_EQ(obj_step_mode(), 0);
  StepMode on(1);
  CHECK_EQ(obj_step_mode(), 1);
}

TEST(obj_step_found) {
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
