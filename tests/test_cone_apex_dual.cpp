// MILP_CONE_APEX_DUAL (solver/solver.cpp, T-1375): the dual of a second-order cone row whose optimum is the cone's apex.

#include <cmath>
#include <cstdio>
#include <string>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

SolveResult solve_text(const std::string& text, const char* on) {
  const milp_test::ScopedEnv apex("MILP_CONE_APEX_DUAL", on);
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.time_limit = 10.0;
  return solve(read_lp_string(text), p);
}

const std::string kFree = " -inf <= x <= inf\n -inf <= y <= inf\n 0 <= t <= inf\nend\n";

}  // namespace

TEST(cone_apex_dual_is_zero) {
  // min 0.6 x + 0.7999 y + t, |(x, y)| <= t: the optimum is the apex, as |(0.6, 0.7999)| < 1. The cone's own dual is
  // (1, -0.6, -0.7999), just inside its cone, and the method may stop at a t above 1e-7. The same in a maximization, and
  // with the row's sides turned round.
  const std::string cone = "st\n c: [ x^2 + y^2 - t^2 ] <= 0\nbounds\n" + kFree;
  const std::string turned = "st\n c: [ t^2 - x^2 - y^2 ] >= 0\nbounds\n" + kFree;
  for (const std::string& text : {"min\n 0.6 x + 0.7999 y + t\n" + cone, "max\n - 0.6 x - 0.7999 y - t\n" + cone,
                                  "min\n 0.6 x + 0.7999 y + t\n" + turned}) {
    const SolveResult off = solve_text(text, nullptr), r = solve_text(text, "1");
    REQUIRE(off.status == Status::Optimal && r.status == Status::Optimal);
    CHECK(r.objective == off.objective && r.bound == off.bound && r.x == off.x);
    CHECK_NEAR(r.objective, 0.0, 1e-6);
    REQUIRE(r.has_duals && r.row_dual.size() == 1 && r.reduced_cost.size() == 3);
    CHECK_NEAR(r.row_dual[0], 0.0, 1e-6);
    // The reduced costs belong to the reported dual: with 0 they are the objective's coefficients.
    const double sign = text.compare(0, 3, "max") == 0 ? -1.0 : 1.0;
    CHECK_NEAR(r.reduced_cost[0], sign * 0.6, 1e-6);
    CHECK_NEAR(r.reduced_cost[1], sign * 0.7999, 1e-6);
    CHECK_NEAR(r.reduced_cost[2], sign, 1e-6);
  }
}

TEST(cone_apex_dual_keeps_the_surface) {
  // min t, |(x, y)| <= t, x + 2 y >= s: t = s / sqrt(5), the line's dual is 1 / sqrt(5) and the cone's -1 / (2 t). At
  // t = 1e-3 too: near the apex, and not at it.
  for (const double t : {4.0 / std::sqrt(5.0), 1e-3}) {
    char side[32];
    std::snprintf(side, sizeof(side), "%.17g", t * std::sqrt(5.0));
    const std::string text = "min\n t\nst\n line: x + 2 y >= " + std::string(side) +
                             "\n c: [ x^2 + y^2 - t^2 ] <= 0\nbounds\n" + kFree;
    const SolveResult off = solve_text(text, nullptr), r = solve_text(text, "1");
    REQUIRE(off.status == Status::Optimal && r.status == Status::Optimal);
    CHECK_NEAR(r.objective, t, 1e-6);
    REQUIRE(off.has_duals && r.has_duals && r.row_dual.size() == 2);
    CHECK(r.row_dual == off.row_dual);
    CHECK(r.reduced_cost == off.reduced_cost);
    CHECK_NEAR(r.row_dual[0], 1.0 / std::sqrt(5.0), 1e-3);
    CHECK_NEAR(r.row_dual[1] * 2.0 * t, -1.0, 1e-2);
  }
}

TEST(cone_apex_dual_in_any_objective_scale) {
  // The cone's last steps decide, not its value: with the objective in small units a cone at t = 1e-3 or 1e-5 keeps its
  // dual (limits on the value took it for one at the apex), and one at the apex gets 0 at every scale.
  for (const double k : {1e3, 1e-2, 1e-3}) {
    for (const double t : {1e-3, 1e-5}) {
      char text[512];
      std::snprintf(text, sizeof(text), "min\n %.17g t\nst\n line: x + 2 y >= %.17g\n c: [ x^2 + y^2 - t^2 ] <= 0\nbounds\n%s",
                    k, t * std::sqrt(5.0), kFree.c_str());
      const SolveResult off = solve_text(text, nullptr), r = solve_text(text, "1");
      REQUIRE(off.status == Status::Optimal && r.status == Status::Optimal && off.has_duals && r.has_duals);
      CHECK(r.row_dual == off.row_dual);
    }
    char text[512];
    std::snprintf(text, sizeof(text), "min\n %.17g x + %.17g y + %.17g t\nst\n c: [ x^2 + y^2 - t^2 ] <= 0\nbounds\n%s",
                  0.6 * k, 0.79 * k, k, kFree.c_str());
    const SolveResult r = solve_text(text, "1");
    REQUIRE(r.status == Status::Optimal && r.has_duals && r.row_dual.size() == 1);
    CHECK_NEAR(r.row_dual[0], 0.0, 1e-6);
  }
}

TEST(cone_apex_dual_one_of_two_cones) {
  // Two cones in one model, the first at its apex and the second on its surface: only the first one's dual becomes 0.
  const std::string text =
      "min\n 0.6 x + 0.7999 y + t + w\nst\n a: [ x^2 + y^2 - t^2 ] <= 0\n line: u + 2 v >= 4\n"
      " b: [ u^2 + v^2 - w^2 ] <= 0\nbounds\n -inf <= u <= inf\n -inf <= v <= inf\n 0 <= w <= inf\n" + kFree;
  const SolveResult r = solve_text(text, "1");
  REQUIRE(r.status == Status::Optimal && r.has_duals && r.row_dual.size() == 3);
  CHECK_NEAR(r.objective, 4.0 / std::sqrt(5.0), 1e-5);
  CHECK_NEAR(r.row_dual[0], 0.0, 1e-6);
  CHECK_NEAR(r.row_dual[1], 1.0 / std::sqrt(5.0), 1e-4);
  CHECK_NEAR(r.row_dual[2], -std::sqrt(5.0) / 8.0, 1e-4);
}
