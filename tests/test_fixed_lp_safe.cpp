// MILP_FIXED_LP_SAFE (T-0698, T-0694's mechanism M3; off by default): a node with every integer fixed, and so every pure
// LP whose first optimum its duals do not prove, is closed by its last re-solve only where that LP's safe bound proves
// the point: the bound reaches the cutoff, or the point's objective within what OPTIMAL claims. Else the point is kept,
// the node's bound stays open at the safe bound, and the answer is NUMERIC.
// t0698_ratio*.mps: T-0693's ratio family (seed 0, #154 and #275; seed 1, #4999), pure LPs whose dual simplex stops
// above the optimum. Off, OPTIMAL at the wrong value. The switch does not repair the LP, it takes the claim away.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Run {
  SolveResult r;
  long long leaves = 0, second = 0, refused = 0;
};

// One deterministic solve with MILP_FIXED_LP_SAFE at v (read when a search starts), with its counts.
// gap: the relative gap (below 0: the default).
Run run(const Model& m, const char* v, bool presolve, int threads, double gap = -1.0) {
  SolverParams p;
  if (gap >= 0.0) p.mip_rel_gap = gap;
  p.presolve = presolve;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = true;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  const milp_test::ScopedEnv env("MILP_FIXED_LP_SAFE", v);
  const FixedLpSafeCounts c0 = fixed_lp_safe_counts();
  Run out;
  out.r = solve(m, p);
  const FixedLpSafeCounts c1 = fixed_lp_safe_counts();
  out.leaves = c1.leaves - c0.leaves;
  out.second = c1.second - c0.second;
  out.refused = c1.refused - c0.refused;
  std::printf("  MILP_FIXED_LP_SAFE=%s, presolve %d, %d threads (det): %s, objective %.10g, bound %.10g, %lld nodes, work "
              "%lld; judged %lld, by a later LP %lld, given up %lld\n",
              v, presolve ? 1 : 0, threads, to_string(out.r.status), out.r.objective, out.r.bound,
              static_cast<long long>(out.r.stats.nodes), static_cast<long long>(out.r.stats.work), out.leaves, out.second,
              out.refused);
  return out;
}

Model regression(const char* name) { return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name); }

// The same answer by the same path (the work count does not see the safe bound itself, only LPs solved because of it).
void check_same(const Run& a, const Run& b) {
  CHECK(a.r.status == b.r.status);
  CHECK(a.r.objective == b.r.objective);
  CHECK(a.r.bound == b.r.bound);
  CHECK(a.r.stats.nodes == b.r.stats.nodes);
  CHECK(a.r.stats.lp_iterations == b.r.stats.lp_iterations);
  CHECK(a.r.stats.work == b.r.stats.work);
}

}  // namespace

// T-0694's case 2: the optimum is -0.000511169 (rational arithmetic), the LP stops at -0.000305166 and proves
// -0.00048827. (That safe bound lies above the optimum: it charges infinite sides by an estimate, see
// fixed_lp_safe_enabled. So the test asks for a bound well below the point, not for one below the optimum.)
TEST(fixed_lp_safe_case2) {
  const Model m = regression("t0698_ratio154.mps");
  for (const int threads : {1, 2}) {
    for (const bool presolve : {true, false}) {
      const Run off = run(m, "0", presolve, threads);
      CHECK(off.leaves == 0 && off.refused == 0);
      const Run on = run(m, "1", presolve, threads);
      REQUIRE(on.r.has_solution);
      // Repaired in the LP one day (T-0697), it may be OPTIMAL, but then at the optimum.
      if (on.r.status == Status::Optimal) {
        CHECK_NEAR(on.r.objective, -0.000511169, 1e-6);
      } else {
        CHECK(on.r.status == Status::NumericalError);
        CHECK(on.refused >= 1);
        CHECK(on.r.bound < on.r.objective - 1e-4);
        CHECK(on.r.bound > -1e-2);  // the LP's safe bound, not a lost one
      }
    }
  }
}

// T-0694's case 4: one row, optimum -687104; without presolve the LP stops at 3.7e-9 beside its own safe bound -687104.
// With presolve the model is solved there: nothing is judged.
TEST(fixed_lp_safe_case4) {
  const Model m = regression("t0698_ratio275.mps");
  constexpr double kOptimum = -687104.0;
  for (const int threads : {1, 2}) {
    const Run off = run(m, "0", false, threads);
    CHECK(off.leaves == 0 && off.refused == 0);
    const Run on = run(m, "1", false, threads);
    REQUIRE(on.r.has_solution);
    if (on.r.status == Status::Optimal) CHECK_NEAR(on.r.objective, kOptimum, 1.0);
    else CHECK(on.r.status == Status::NumericalError && on.refused >= 1);
    CHECK_NEAR(on.r.bound, kOptimum, 1.0);
    const Run pre = run(m, "1", true, threads);
    CHECK(pre.r.status == Status::Optimal);
    CHECK_NEAR(pre.r.objective, kOptimum, 1.0);
    CHECK(pre.refused == 0);
  }
}

// The ratio family's seed 1 #4999: the LP stops at -57 and proves -57.0009765625, which is the optimum (the model's
// best point, in rational arithmetic -57.0009765625082). Within the default gap (1e-4) that is OPTIMAL, with the proven
// bound and not the point's objective; at gap 0 it is not.
TEST(fixed_lp_safe_bound_within_gap) {
  const Model m = regression("t0698_ratio4999.mps");
  constexpr double kOptimum = -57.0009765625;
  for (const int threads : {1, 2}) {
    const Run on = run(m, "1", true, threads);
    CHECK(on.r.status == Status::Optimal);
    CHECK(on.refused == 0);
    CHECK_NEAR(on.r.objective, kOptimum, 1.1e-3);
    CHECK_NEAR(on.r.bound, kOptimum, 1e-6);
    const Run exact = run(m, "1", true, threads, 0.0);
    CHECK_NEAR(exact.r.bound, kOptimum, 1e-6);
    // Repaired in the LP one day (T-0697), it may be OPTIMAL, but then at the optimum.
    if (exact.r.status == Status::Optimal) CHECK_NEAR(exact.r.objective, kOptimum, 1e-6);
    else CHECK(exact.r.status == Status::NumericalError && exact.refused >= 1);
  }
}

// Leaves whose LP the safe bound confirms: the same answer, nodes and iterations with the switch on. A pure LP and a
// small MIP whose first LPs are proven (no re-solve with every integer fixed is needed), and two MIPs that do judge
// such a leaf (T-0295's conflict #1650 in the tree, T-0367's #9892 at the root).
TEST(fixed_lp_safe_confirmed) {
  const Model lp = read_lp_string(
      "Minimize\n obj: - 3 x - 2 y - z\nSubject To\n c1: x + y + z <= 10\n c2: 2 x + y <= 12\n c3: x + 3 y - z <= 9\n"
      "Bounds\n 0 <= x <= 5\n 0 <= y\n 0 <= z <= 4\nEnd\n");
  const Model mip = read_lp_string(
      "Minimize\n obj: - 5 a - 4 b - 3 c - 0.5 y\nSubject To\n c1: 2 a + 3 b + c + y <= 5.5\n c2: 4 a + b + 2 c <= 11\n"
      " c3: 3 a + 4 b + 2 c - y <= 8\nBounds\n 0 <= a <= 3\n 0 <= b <= 3\n 0 <= c <= 3\n 0 <= y <= 2\nGeneral\n a b c\nEnd\n");
  const Model tree = regression("t0295_conflict1650.mps"), root = regression("t0367_case9892.mps");
  for (const int threads : {1, 2}) {
    for (const bool presolve : {true, false}) {
      for (const Model* m : {&lp, &mip}) {
        const Run off = run(*m, "0", presolve, threads), on = run(*m, "1", presolve, threads);
        CHECK(off.r.status == Status::Optimal);
        check_same(off, on);
        CHECK(on.refused == 0);
      }
    }
    for (const Model* m : {&tree, &root}) {
      const Run off = run(*m, "0", true, threads), on = run(*m, "1", true, threads);
      CHECK(off.leaves == 0);
      CHECK(on.r.status == Status::Optimal);
      CHECK(on.refused == 0);
      if (threads == 1) CHECK(on.leaves >= 1);
      check_same(off, on);
    }
  }
}

// A leaf whose first LP does not prove its point while the one at the second tolerance does (T-0366's sparsify #11559,
// presolved; T-0468's implied integers #4229): closed there, OPTIMAL as without the switch. Counted over both: on x86-64
// #11559's LPs take another path, with the switch off too, and no such leaf comes up.
TEST(fixed_lp_safe_second_tolerance) {
  long long second = 0;
  for (const char* name : {"t0366_sparsify11559_presolved.mps", "t0468_implint4229.mps"}) {
    const Model m = regression(name);
    const Run off = run(m, "0", true, 1), on = run(m, "1", true, 1);
    CHECK(off.r.status == Status::Optimal);
    CHECK(on.r.status == Status::Optimal);
    CHECK(on.refused == 0);
    CHECK_NEAR(on.r.objective, off.r.objective, 1e-6 * std::max(1.0, std::abs(off.r.objective)));
    second += on.second;
  }
  CHECK(second >= 1);
}
