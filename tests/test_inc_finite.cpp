// MILP_INC_FINITE (T-0203): the search takes no incumbent whose objective is not finite or beyond 1e30 in
// magnitude, or which has a value at or beyond the readers' infinity (1e30), and the nonconvex solve's final check
// keeps no such solution. Models from nc_fuzz seed 9503 --open-bounds (T-0201): nonconvex quadratic models whose
// open bounds let spatial branching follow an improving ray, where the 'products' heuristic took points at any
// magnitude. The objective's limit holds on the improving side only, where the bounds do not limit the objective,
// and a refused node LP point keeps the search from answering INFEASIBLE or OPTIMAL (the review's covering MILPs).

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "milp/io/lp_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

void set_env(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

// Sets the switches for one scope and removes them at its end.
struct EnvScope {
  std::vector<const char*> names;
  EnvScope(std::initializer_list<std::pair<const char*, const char*>> vars) {
    for (const auto& [n, v] : vars) {
      set_env(n, v);
      names.push_back(n);
    }
  }
  ~EnvScope() {
    for (const char* n : names) set_env(n, nullptr);
  }
};

SolveResult solve_nc(const char* text, bool det, unsigned seed, double time_limit) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 2;
  p.deterministic = det;
  p.seed = seed;
  p.mip_rel_gap = 1e-6;
  p.time_limit = time_limit;
  p.mem_limit_mb = 2000;
  return solve(read_lp_string(text), p);
}

// Unbounded (max): x2 = 1, x1 = -1, x3 = 4, x4 = 7, x0 = t gives about 7 t; the rows hold. Without the switch:
// OPTIMAL 1.797693134e+308 at 0.05 s, in deterministic mode and seeds 1 to 3.
const char* kNc160 =
    "Maximize\n obj: + 4 x0 + 4 x1 - 5 x2 + 4 x3 + 0 x4 + [ 2 x3 * x4 + 6 x0 * x2 + 2 x3^2 + 4 x1 * x2 ] / 2\n"
    "Subject To\n l0: - 4 x0 + 4 x1 + 3 x2 - 1 x3 - 4 x4 <= 12\n l1: - 3 x0 + 0 x1 - 4 x2 + 2 x3 + 3 x4 <= 2\n"
    " l2: - 4 x0 - 2 x1 + 3 x2 + 0 x3 - 2 x4 <= 19\nBounds\n x0 free\n -3 <= x1 <= -1\n 0 <= x3 <= 4\n"
    " 1 <= x4 <= 7\nBinary\n x2\nEnd\n";

// Unbounded (max): x0 = 0, x1 = 0, x2 = -3, x4 = 0, x3 = t >= 3 gives 3 + 5 t; l0 holds. Without the switch and
// with MILP_INT_SLACK=2: OPTIMAL 1.797693134e+308 in 7 of 10 seeds (seed 2 at 2.6 s); with =3 the incumbent
// overflowed to inf (TIME_LIMIT, the point dropped).
const char* kNc47 =
    "Maximize\n obj: + 0 x0 + 5 x1 - 1 x2 + 5 x3 - 2 x4 + [ - 2 x0 * x2 + 2 x1 * x3 - 2 x0 * x3 ] / 2\n"
    "Subject To\n l0: + 2 x0 - 3 x1 - 3 x2 - 2 x3 + 2 x4 <= 3\nBounds\n 0 <= x0 <= 1\n 0 <= x1 <= 1\n"
    " -5 <= x2 <= -3\n x3 free\nGeneral\n x0 x2\nBinary\n x4\nEnd\n";

// Bounded (max), optimum 8 at x0 = 1, x1 = x2 = 0, x3 = 1, x4 = 2. Without the switch (deterministic): a
// 'products' incumbent of 5.99e307 at 0.01 s that meets the lifted rows only within MILP_INT_SLACK=3's allowance
// replaced the start point 8, and the final check discarded it (a row broken by 1.49e138): NUMERIC, no point.
const char* kNc49 =
    "Maximize\n obj: + 1 x0 - 3 x1 + 0 x2 - 3 x3 + 5 x4 + [ - 4 x1 * x4 + 2 x1 * x3 - 2 x2 * x3 ] / 2\n"
    "Subject To\n q0: 0 x0 + [ 2 x1 * x3 - 1 x1 * x2 + 1 x0 * x3 ] <= 8\n"
    " l0: - 3 x0 + 4 x1 + 3 x2 - 3 x3 + 4 x4 <= 17\n l1: + 4 x0 - 4 x1 + 1 x2 - 2 x3 - 1 x4 <= 0\n"
    " l2: - 4 x0 + 3 x1 - 2 x2 - 3 x3 + 1 x4 <= 13\nBounds\n x1 >= 0\n x2 >= 0\n x3 >= 1\n 0 <= x4 <= 2\n"
    "Binary\n x0\nEnd\n";

// No OPTIMAL beyond the limit, and no point beyond it.
bool within_limits(const SolveResult& r) {
  if (r.status == Status::Optimal && !(std::abs(r.objective) <= kIncumbentLimit)) return false;
  return !r.has_solution || (std::abs(r.objective) <= kIncumbentLimit && !beyond_incumbent_limits(r.x, r.objective, false));
}

SolveResult solve_milp(const char* text, bool presolve, bool det) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 2;
  p.deterministic = det;
  p.presolve = presolve;
  p.time_limit = 20.0;
  p.mem_limit_mb = 2000;
  return solve(read_lp_string(text), p);
}

// The review's covering MILP (private/analysis/t0203/review/gen.py 1 1e29): every point's objective lies beyond
// 1e30, on the worse side; the optimum 1.11e31. With every objective beyond 1e30 refused: INFEASIBLE.
const char* kG1 =
    "Minimize\n obj: 5e+29 x0 + 1.9e+30 x1 + 3e+29 x2 + 9e+29 x3 + 4e+29 x4 + 1.6e+30 x5 + 1.5e+30 x6 + 1.6e+30 x7"
    " + 1.3e+30 x8 + 7e+29 x9 + 4e+29 x10 + 1.6e+30 x11\nSubject To\n"
    " c0: 7 x0 + 1 x1 + 4 x3 + 2 x4 + 1 x6 + 7 x8 >= 43\n c1: 8 x0 + 6 x2 + 4 x3 + 9 x7 + 5 x9 + 6 x10 >= 55\n"
    " c2: 7 x0 + 4 x1 + 8 x2 + 1 x4 + 7 x5 + 3 x6 + 6 x7 + 9 x8 + 3 x9 + 7 x10 + 1 x11 >= 40\n"
    " c3: 7 x0 + 4 x2 + 9 x5 + 9 x6 + 6 x7 + 5 x8 >= 34\n c4: 9 x5 + 1 x6 + 6 x7 + 4 x8 + 6 x10 + 1 x11 >= 44\n"
    " c5: 6 x0 + 1 x1 + 3 x4 + 2 x9 + 1 x10 + 5 x11 >= 25\n c6: 3 x0 + 2 x1 + 5 x2 + 3 x3 + 6 x6 + 2 x7 + 7 x8 + 4 x9"
    " + 5 x10 >= 42\n c7: 1 x2 + 7 x3 + 3 x4 + 9 x5 + 4 x7 + 9 x11 >= 51\nBounds\n 0 <= x0 <= 10\n 0 <= x1 <= 10\n"
    " 0 <= x2 <= 10\n 0 <= x3 <= 10\n 0 <= x4 <= 10\n 0 <= x5 <= 10\n 0 <= x6 <= 10\n 0 <= x7 <= 10\n 0 <= x8 <= 10\n"
    " 0 <= x9 <= 10\n 0 <= x10 <= 10\n 0 <= x11 <= 10\nGeneral\n x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11\nEnd\n";
// The review's big2.lp: optimum 2.01e30 (x = 2, y = 199, z = 0), INFEASIBLE in 0.001 s without presolve.
const char* kBig2 =
    "Minimize\n obj: 1e28 x + 1e28 y + z\nSubject To\n c1: 3 x + 5 y >= 1001\n c2: x + y + z >= 3.5\nBounds\n"
    " 0 <= x <= 1000\n 0 <= y <= 1000\n 0 <= z <= 10\nGeneral\n x y z\nEnd\n";
// Covering MILPs like the review's gen.py (g1-g6: 12 columns in [0, 10], 8 rows >=, integer costs 1-20 times
// scale), from a small LCG; maximize negates the costs. Every point's objective lies beyond 1e30 at scale 1e29.
std::string covering_milp(unsigned seed, double scale, bool maximize) {
  uint64_t s = 0x9E3779B97F4A7C15ULL * (seed + 1);
  auto next = [&s](int lo, int hi) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return lo + static_cast<int>((s >> 33) % static_cast<uint64_t>(hi - lo + 1));
  };
  constexpr int n = 12, m = 8;
  char buf[64];
  std::string t = maximize ? "Maximize\n obj:" : "Minimize\n obj:";
  for (int j = 0; j < n; ++j) {
    std::snprintf(buf, sizeof buf, " %s %.17g x%d", maximize ? "-" : "+", next(1, 20) * scale, j);
    t += buf;
  }
  t += "\nSubject To\n";
  for (int i = 0; i < m; ++i) {
    std::snprintf(buf, sizeof buf, " c%d: x%d", i, i);  // every row covered by a column at least
    t += buf;
    for (int j = 0; j < n; ++j) {
      if (j == i || next(0, 9) >= 6) continue;
      std::snprintf(buf, sizeof buf, " + %d x%d", next(1, 9), j);
      t += buf;
    }
    std::snprintf(buf, sizeof buf, " >= %d\n", next(10, 60));
    t += buf;
  }
  t += "Bounds\n";
  for (int j = 0; j < n; ++j) {
    std::snprintf(buf, sizeof buf, " 0 <= x%d <= 10\n", j);
    t += buf;
  }
  t += "General\n";
  for (int j = 0; j < n; ++j) {
    std::snprintf(buf, sizeof buf, " x%d", j);
    t += buf;
  }
  return t + "\nEnd\n";
}

// The improving side, with the bounds limiting the objective: optimum 1.11e31 (x = 111, y = 0.5).
const char* kMaxBounded =
    "Maximize\n obj: 1e29 x + y\nSubject To\n c1: x + y <= 111.5\nBounds\n 0 <= x <= 1000\n 0 <= y <= 1\n"
    "General\n x\nEnd\n";
// The improving side along a column with no lower bound: the optimum -1.11e31 (x = 111) is refused, and the node LP
// point that closes the last node with it must not leave an emptied tree answering INFEASIBLE.
const char* kMinOpen =
    "Minimize\n obj: - 1e29 x + y\nSubject To\n c1: x + y <= 111.5\nBounds\n x free\n 0 <= y <= 1\nGeneral\n x\nEnd\n";

}  // namespace

TEST(inc_finite_limits) {
  CHECK(!beyond_incumbent_limits({0.0, -5.0, 9.9e29}, 9.9e29, true));
  CHECK(!beyond_incumbent_limits({}, -1e30, true));
  CHECK(beyond_incumbent_limits({}, -1.0000001e30, true));
  CHECK(!beyond_incumbent_limits({}, -1.0000001e30, false));  // the bounds limit the objective: taken
  CHECK(!beyond_incumbent_limits({}, 1.0000001e30, true));    // the worse side: taken
  CHECK(!beyond_incumbent_limits({}, DBL_MAX, true));
  CHECK(beyond_incumbent_limits({}, -DBL_MAX, true));
  CHECK(!beyond_incumbent_limits({}, -DBL_MAX, false));
  for (const bool open : {true, false}) {
    CHECK(beyond_incumbent_limits({}, -std::numeric_limits<double>::infinity(), open));
    CHECK(beyond_incumbent_limits({}, std::numeric_limits<double>::infinity(), open));
    CHECK(beyond_incumbent_limits({}, std::numeric_limits<double>::quiet_NaN(), open));
    CHECK(beyond_incumbent_limits({1.0, 1e30}, 3.0, open));
    CHECK(beyond_incumbent_limits({1.0, -DBL_MAX}, 3.0, open));
    CHECK(beyond_incumbent_limits({std::numeric_limits<double>::quiet_NaN()}, 3.0, open));
    CHECK(beyond_incumbent_limits({std::numeric_limits<double>::infinity()}, 3.0, open));
  }
  {
    EnvScope env{{"MILP_INC_FINITE", "1"}};
    CHECK(incumbent_finite_check());
  }
  {
    EnvScope env{{"MILP_INC_FINITE", "0"}};
    CHECK(!incumbent_finite_check());
  }
  // On by default.
  set_env("MILP_INC_FINITE", nullptr);
  CHECK(incumbent_finite_check());
}

TEST(inc_finite_unbounded_nonconvex_not_optimal) {
  EnvScope env{{"MILP_INC_FINITE", "1"}};
  for (const bool det : {true, false}) {
    const SolveResult r = solve_nc(kNc160, det, 1, 1.0);
    CHECK(r.status != Status::Optimal);
    CHECK(within_limits(r));
  }
  const SolveResult a = solve_nc(kNc47, true, 0, 1.0);
  CHECK(a.status != Status::Optimal);
  CHECK(within_limits(a));
  {
    EnvScope slack{{"MILP_INT_SLACK", "2"}};
    const SolveResult b = solve_nc(kNc47, false, 2, 4.0);
    CHECK(b.status != Status::Optimal);
    CHECK(within_limits(b));
  }
}

TEST(inc_finite_bounded_nonconvex_keeps_optimum) {
  EnvScope env{{"MILP_INC_FINITE", "1"}};
  for (const bool det : {true, false}) {
    const SolveResult r = solve_nc(kNc49, det, 1, 1.0);
    CHECK(r.status != Status::NumericalError);
    CHECK(r.has_solution);
    CHECK_NEAR(r.objective, 8.0, 1e-6);
  }
}

// A MILP with large but legitimate values: taken as before.
TEST(inc_finite_large_values_taken) {
  EnvScope env{{"MILP_INC_FINITE", "1"}};
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.time_limit = 10.0;
  const SolveResult r = solve(read_lp_string("max\n obj: 1e5 x + y + 3 z\nst\n c1: x + 1e15 z <= 1e20\n c2: y + z <= 1.5\n"
                                             "bounds\n 0 <= x <= 1e20\n 0 <= y <= 1\ngeneral\n x\nbinary\n z\nend\n"),
                              p);
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, 1e25 + 1.0, 1e15);
}

// Objectives beyond 1e30 that the bounds limit, or on the worse side: OPTIMAL as with the switch off (the review
// of T-0203: INFEASIBLE when every objective beyond 1e30 was refused).
TEST(inc_finite_large_objectives_taken) {
  struct Case {
    const char* text;
    double optimum;
  };
  for (const Case& c : {Case{kG1, 1.11e31}, Case{kBig2, 2.01e30}, Case{kMaxBounded, 1.11e31}}) {
    for (const bool presolve : {true, false}) {
      for (const char* sw : {"1", "0"}) {
        EnvScope env{{"MILP_INC_FINITE", sw}};
        const SolveResult r = solve_milp(c.text, presolve, true);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, c.optimum, 1e-6 * c.optimum);
      }
    }
  }
  // g1-g6 alike: the same answer with the switch on as off.
  int beyond = 0;
  for (unsigned seed = 1; seed <= 6; ++seed) {
    for (const double scale : {1e29, 1e28}) {
      for (const bool maximize : {false, true}) {
        const std::string text = covering_milp(seed, scale, maximize);
        for (const bool presolve : {true, false}) {
          SolveResult off;
          {
            EnvScope env{{"MILP_INC_FINITE", "0"}};
            off = solve_milp(text.c_str(), presolve, true);
          }
          EnvScope env{{"MILP_INC_FINITE", "1"}};
          const SolveResult on = solve_milp(text.c_str(), presolve, true);
          CHECK(off.status == Status::Optimal);
          CHECK(on.status == off.status);
          CHECK_NEAR(on.objective, off.objective, 1e-9 * std::abs(off.objective));
          if (std::abs(off.objective) > kIncumbentLimit) ++beyond;
        }
      }
    }
  }
  CHECK(beyond >= 24);  // at scale 1e29 every optimum lies beyond 1e30
}

// A refused node LP point closes its node: the search answers neither INFEASIBLE nor OPTIMAL then (NUMERIC).
TEST(inc_finite_refused_point_no_claim) {
  {
    EnvScope env{{"MILP_INC_FINITE", "0"}};
    const SolveResult r = solve_milp(kMinOpen, false, true);  // the model has the optimum the switch refuses
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, -1.11e31, 1e25);
  }
  for (const bool det : {true, false}) {
    EnvScope env{{"MILP_INC_FINITE", "1"}};
    const SolveResult r = solve_milp(kMinOpen, false, det);
    CHECK(r.status != Status::Infeasible);
    CHECK(r.status != Status::Optimal);
    CHECK(!r.has_solution || within_limits(r));
    // Presolve bounds x by the row: the objective is bounded, the optimum taken.
    const SolveResult q = solve_milp(kMinOpen, true, det);
    CHECK(q.status != Status::Infeasible);
    if (q.status == Status::Optimal) CHECK_NEAR(q.objective, -1.11e31, 1e25);
  }
}
