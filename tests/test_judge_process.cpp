// The process of the scaled presolve fuzz's judge (judge_process.hpp, T-0464): it has none of the environment's MILP_*
// switches, and answers as a solve in the test's own process does.

#include <cstdlib>
#include <string>
#include <vector>

#include "judge_process.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// min -x - 2y + z, x + y + z <= 4, x - y >= -1, x + 3z = 3 (or infeasible: >= 13), 0 <= x, y, z <= 3.
Model small_lp(bool infeasible) {
  ModelBuilder b;
  const Index x = b.add_col("x", -1.0, 0.0, 3.0), y = b.add_col("y", -2.0, 0.0, 3.0), z = b.add_col("z", 1.0, 0.0, 3.0);
  const Index r0 = b.add_row("r0", -kInf, 4.0), r1 = b.add_row("r1", -1.0, kInf);
  const Index r2 = b.add_row("r2", infeasible ? 13.0 : 3.0, infeasible ? kInf : 3.0);
  b.add_coef(r0, x, 1.0), b.add_coef(r0, y, 1.0), b.add_coef(r0, z, 1.0);
  b.add_coef(r1, x, 1.0), b.add_coef(r1, y, -1.0);
  b.add_coef(r2, x, 1.0), b.add_coef(r2, z, 3.0);
  b.model().obj_offset = 0.5;
  return b.build();
}

SolverParams judge_params() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.presolve = false;
  p.deterministic = true;
  p.duals = 1;
  return p;
}

}  // namespace

TEST(judge_process_has_no_switches) {
  if (!milp_test::judge_apart()) return;  // Windows, or MILP_FUZZ_JUDGE_INPROC=1
  milp_test::judge_stop();
  // Set before the process starts, as a fuzz arm sets its switch; a helper budget of the run's own too.
  milp_test::ScopedEnv env("MILP_T0464_SWITCH", "1");
  env.set("MILP_FJ_FIRST_RELEASE", "1e6");
  env.set("MILP_ANSWER_EXACT", "2");  // the run's checks of the program's answer are not the judge's (T-0670)
  const std::vector<std::string> has = milp_test::judge_environment();
  CHECK(has == (std::vector<std::string>{"MILP_ANSWER_EXACT=0", "MILP_CDS_FIRST=1e6", "MILP_FJ_FIRST_RELEASE=1e5",
                                         "MILP_HOLDS_EXACT=0"}));
  CHECK(std::string(std::getenv("MILP_T0464_SWITCH")) == "1");  // the test's own is as it was
  milp_test::judge_stop();
}

TEST(judge_process_answers_as_a_solve_here) {
  const SolverParams p = judge_params();
  const Model m = small_lp(false);
  const SolveResult here = solve(m, p), there = milp_test::judge_solve(m, p);
  REQUIRE(here.status == Status::Optimal && there.status == Status::Optimal && there.has_solution);
  CHECK_NEAR(there.objective, here.objective, 1e-9);
  REQUIRE(here.x.size() == 3 && there.x.size() == 3);
  for (size_t j = 0; j < 3; ++j) CHECK_NEAR(there.x[j], here.x[j], 1e-9);
  CHECK(here.has_duals && there.has_duals);
  REQUIRE(there.row_dual.size() == here.row_dual.size() && there.reduced_cost.size() == here.reduced_cost.size());
  for (size_t i = 0; i < here.row_dual.size(); ++i) CHECK_NEAR(there.row_dual[i], here.row_dual[i], 1e-9);
  for (size_t j = 0; j < here.reduced_cost.size(); ++j) CHECK_NEAR(there.reduced_cost[j], here.reduced_cost[j], 1e-9);
  // One process serves every request, and another starts after it has ended.
  CHECK(milp_test::judge_solve(small_lp(true), p).status == Status::Infeasible);
  milp_test::judge_stop();
  CHECK_NEAR(milp_test::judge_solve(m, p).objective, here.objective, 1e-9);
  milp_test::judge_stop();
}
