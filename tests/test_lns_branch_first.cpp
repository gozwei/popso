// MILP_LNS_BRANCH_FIRST (T-1214, the default since T-1246): in the default mode with several threads a tree sub-MIP runs
// after its node's branching, both children in the queue, instead of before it. Whole solves of small knapsack models
// with a tree, nothing set against 0: the same optimum, points that hold, no such call at 0, and none on one thread or
// in the deterministic mode. The runs with several threads differ from call to call, so the test asks for the calls in the sum
// of all of them.

#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// max c x, A x <= half of each row's sum, x binary; c near the column's sum, so the LP bound is weak. All integers.
Model knapsacks(unsigned seed, int cols, int rows) {
  std::mt19937 rng(seed);
  const auto draw = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder mb;
  mb.model().sense = ObjSense::Maximize;
  std::vector<double> total(static_cast<size_t>(rows), 0.0);
  std::vector<std::vector<int>> a(static_cast<size_t>(rows), std::vector<int>(static_cast<size_t>(cols)));
  for (int j = 0; j < cols; ++j) {
    int sum = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      const int v = draw(10, 1000);
      a[i][static_cast<size_t>(j)] = v, total[i] += v, sum += v;
    }
    mb.add_col("x" + std::to_string(j), sum / rows + draw(0, 500), 0.0, 1.0, VarType::Binary);
  }
  for (size_t i = 0; i < a.size(); ++i) {
    const Index r = mb.add_row("r" + std::to_string(i), -kInf, std::floor(total[i] / 2.0));
    for (int j = 0; j < cols; ++j) mb.add_coef(r, j, a[i][static_cast<size_t>(j)]);
  }
  return mb.build();
}

SolverParams params(int threads, bool det, unsigned seed) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = det;
  p.seed = seed;
  p.mip_rel_gap = 0.0;
  p.time_limit = 120.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

}  // namespace

TEST(lns_branch_first_same_optimum) {
  const int models = milp_test::sanitized_count(6, 3);
  long long calls = 0;
  for (int k = 0; k < models; ++k) {
    const Model m = knapsacks(100u + static_cast<unsigned>(k), 40, 5);
    double best = 0.0;
    {
      const milp_test::ScopedEnv env("MILP_LNS_BRANCH_FIRST", "0");
      const LnsBranchFirstCounts c0 = lns_branch_first_counts();
      const SolveResult r = solve(m, params(1, true, 1));
      REQUIRE(r.status == Status::Optimal && r.has_solution);
      best = r.objective;
      const SolveResult t = solve(m, params(3, false, 1));
      CHECK(t.status == Status::Optimal);
      CHECK_NEAR(t.objective, best, 1e-6);
      const LnsBranchFirstCounts c1 = lns_branch_first_counts();
      CHECK(c1.calls == c0.calls && c1.queued == c0.queued && c1.ended == c0.ended);
    }
    const milp_test::ScopedEnv env("MILP_LNS_BRANCH_FIRST", nullptr);  // the default: on
    {
      const LnsBranchFirstCounts c0 = lns_branch_first_counts();
      const SolveResult one = solve(m, params(1, false, 1)), det = solve(m, params(3, true, 1));
      CHECK(one.status == Status::Optimal && det.status == Status::Optimal);
      CHECK_NEAR(one.objective, best, 1e-6);
      CHECK_NEAR(det.objective, best, 1e-6);
      const LnsBranchFirstCounts c1 = lns_branch_first_counts();
      CHECK(c1.calls == c0.calls && c1.queued == c0.queued && c1.ended == c0.ended);  // one thread, deterministic: never
    }
    for (int threads : {2, 3, 4}) {
      const LnsBranchFirstCounts c0 = lns_branch_first_counts();
      const SolveResult r = solve(m, params(threads, false, static_cast<unsigned>(threads)));
      CHECK(r.status == Status::Optimal && r.has_solution);
      CHECK_NEAR(r.objective, best, 1e-6);
      CHECK_NEAR(r.bound, best, 1e-6);
      CHECK(m.violation(r.x).max() <= 1e-6);
      const LnsBranchFirstCounts c1 = lns_branch_first_counts();
      CHECK(c1.queued - c0.queued >= 0 && c1.ended - c0.ended >= 0);
      calls += c1.calls - c0.calls;
    }
  }
  CHECK(calls > 0);
}
