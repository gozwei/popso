// MILP_CB_CHECK (T-0434): the incumbent callback gets only points that hold the user's model (1), and its last call is
// the solution the solve returns (2, the default).

#include <algorithm>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

Model regression_model(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

struct Calls {
  SolveResult result;
  std::vector<double> objectives;
  std::vector<double> last;  // the point of the last call
  double worst = 0.0;        // the largest violation of a point handed out
};

// check: the value of MILP_CB_CHECK (nullptr: the default).
Calls run(const Model& m, const char* check, bool stop) {
  milp_test::ScopedEnv env("MILP_CB_CHECK", check);
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.time_limit = 30.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  Calls c;
  p.on_incumbent = [&](const std::vector<double>& x, double obj, double) {
    c.worst = std::max(c.worst, m.violation(x).max());
    c.objectives.push_back(obj);
    c.last = x;
    return stop;
  };
  c.result = solve(m, p);
  return c;
}

}  // namespace

// scaled_tight_row 1077002 #1422: the presolved search's point, -24.95, violates a row by 0.019 in the user's columns
// (the solve without presolve then finds 242.30). Without the check it was the only call, and a callback that
// stopped there left no solution.
TEST(cb_check_infeasible_point) {
  const Model m = regression_model("t0434_callback_case1422.mps");
  for (const char* check : {"1", "2", static_cast<const char*>(nullptr)}) {
    const Calls c = run(m, check, false);
    CHECK(c.result.status == Status::Optimal);
    REQUIRE(c.result.has_solution);
    CHECK_NEAR(c.result.objective, 242.3046, 1e-2);
    REQUIRE(!c.objectives.empty());
    CHECK(c.objectives.back() == c.result.objective);
    CHECK(c.worst <= 1e-6);
    const Calls s = run(m, check, true);
    CHECK(s.objectives.size() == 1u);
    REQUIRE(s.result.has_solution);
    CHECK(m.violation(s.result.x).max() <= 1e-6);
  }
}

// scaled_tight_row 1077001 #2385: the callback stops on a valid point, but the local search takes another one before
// the solve stops, which postsolve refuses, and the solve without presolve ends at once. The point of the call is
// returned.
TEST(cb_check_stop_leaves_the_point) {
  const Model m = regression_model("t0434_callback_case2385.mps");
  for (const char* check : {"1", "2", static_cast<const char*>(nullptr)}) {
    const Calls s = run(m, check, true);
    REQUIRE(s.objectives.size() == 1u);
    CHECK(s.worst <= 1e-6);
    REQUIRE(s.result.has_solution);
    CHECK(m.violation(s.result.x).max() <= 1e-6);
    CHECK(s.result.objective <= s.objectives[0] + 1e-6);
    CHECK(s.result.status == Status::Interrupted || s.result.status == Status::Optimal);
  }
}

// scaled_tight_row 1077003 #2409: every point is valid, and the returned one is worse than the last of the search by
// a relative 6e-5. With 2 it is reported all the same; with 1 the calls strictly improve.
TEST(cb_check_worse_final_point) {
  const Model m = regression_model("t0434_callback_case2409.mps");
  for (const char* check : {"1", "2", static_cast<const char*>(nullptr)}) {
    const bool two = check == nullptr || *check == '2';
    const Calls c = run(m, check, false);
    CHECK(c.result.status == Status::Optimal);
    REQUIRE(c.result.has_solution);
    REQUIRE(!c.objectives.empty());
    if (two) {
      CHECK(c.objectives.back() == c.result.objective);
      CHECK(c.last == c.result.x);
    }
    // The final call alone may be worse than the one before.
    const size_t improving = c.objectives.size() - (two ? 1 : 0);
    for (size_t k = 1; k < improving; ++k) CHECK(c.objectives[k] < c.objectives[k - 1]);
    CHECK(c.worst <= 1e-6);
  }
  // Not after a stop.
  CHECK(run(m, nullptr, true).objectives.size() == 1u);
}
