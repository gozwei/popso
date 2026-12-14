// Refinement of the basic values at the LP's final optimality verdict (T-0206, MILP_LP_REFINE, on by default since
// T-0214).
//
// scaled_tight_row 1430001 #1937 (presolve fuzz, T-0202): its LP relaxation (t0206_lp1937.mps) has its optimum at
// -82.14441 (the stored doubles, rational arithmetic) on the basis the dual simplex ends on: aj2 basic in link2
// (az2 - 0.0121 aj2 <= 602134353.3722378, az2 at that value by link4 and its bound), so aj2 = 0 exactly. The values
// from the loop's updates put aj2 at 4.47e-6: a residual of 4.3e-7 in link2, whose terms are 4.8e9 (scaled by 8),
// which the final residual test (1e-9 relative to the terms) passes. Through r0 (aj2's -720.6) it took 3.2e-3 from
// av2 (cost -5093): the LP returned -65.75. The safe bound's rounding allowance there is 569 (duals of 3e8 on sides
// of 6e8), so it took the value as safe, and the search closed the root above the MIP optimum (-72.58 without
// presolve, -79.38 with; the optimum on the doubles is -80.49205). One step of refinement with the exact residual
// moves the objective by -16.4, to the optimum.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

Model read_regression(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

// Switches MILP_LP_REFINE to mode for the scope, then back to the environment.
struct Refine {
  explicit Refine(int mode) { DualSimplex::set_refine(mode); }
  ~Refine() { DualSimplex::set_refine(-1); }
};

constexpr double kLpOpt = -82.14441144361054;   // t0206_lp1937.mps on its doubles (rational re-solve of the basis)
constexpr double kMipOpt = -80.49204817310385;  // t0206_tight_row1937.mps on its doubles (every binary 0)

// As the presolve fuzz solves it (one thread, deterministic, gap 0, 20000 nodes).
SolveResult solve_as_fuzz(const Model& m, bool presolve) {
  SolverParams p;
  p.presolve = presolve;
  p.node_limit = 20000;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 1e-9;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return solve(m, p);
}

}  // namespace

// The default: on when the environment does not set MILP_LP_REFINE (read once per process; T-0214).
TEST(lp_refine_default_on) {
  if (std::getenv("MILP_LP_REFINE") != nullptr) return;
  CHECK(DualSimplex::refine_enabled());
}

// The dual simplex alone: on, the objective is the LP optimum and one verdict was refined; off, it is printed.
TEST(lp_refine_lp1937_lp) {
  const Model m = read_regression("t0206_lp1937.mps");
  for (int mode = 0; mode < 2; ++mode) {
    Refine sw(mode);
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    lp.set_objective_offset(m.obj_offset);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = lp.solve(LpOptions{});
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    const double z = lp.objective() + m.obj_offset;
    std::printf("  switch %d: %s, objective %.10g (optimum %.10g); %lld verdicts checked, %lld refined\n", mode,
                to_string(st), z, kLpOpt, c1.refine_checked - c0.refine_checked,
                c1.refine_applied - c0.refine_applied);
    if (mode == 0) {
      CHECK(c1.refine_checked == c0.refine_checked);
      continue;
    }
    CHECK(st == LpStatus::Optimal);
    CHECK(z <= kLpOpt + 1e-6 * std::abs(kLpOpt));
    CHECK(z >= kLpOpt - 1e-6 * std::abs(kLpOpt));
    CHECK(c1.refine_applied > c0.refine_applied);
    // The refined point: aj2 at 0 (its basic value from the updates was 4.47e-6).
    CHECK(std::abs(lp.col_values()[0]) <= 1e-9);
  }
}

// The LP through the solver (the search's root LP, no presolve): OPTIMAL at the LP optimum.
TEST(lp_refine_lp1937_solver) {
  Refine sw(1);
  const Model m = read_regression("t0206_lp1937.mps");
  const SolveResult r = solve_as_fuzz(m, false);
  std::printf("  lp1937: %s, objective %.10g, bound %.10g (optimum %.10g)\n", to_string(r.status), r.objective,
              r.bound, kLpOpt);
  CHECK(r.status == Status::Optimal);
  CHECK(std::abs(r.objective - kLpOpt) <= 1e-6 * std::abs(kLpOpt));
  CHECK(r.bound <= kLpOpt + 1e-6 * std::abs(kLpOpt));
}

// MILP_FINAL_POLISH_REFINE (T-0174, off by default): the final polish's re-solve with its basic values refined.
// scaled_tight_row 1077002 #8221 (t0174_tight_row8221.mps): r0 4028.59 aj1 - 4028.59 ay1 + az1 + av1 <=
// 389998108.3260671, az1 >= 389998108.3237855, av1 costs -1351.96. The search ends with aj1 = ay1 = 0 and a point one
// ulp (5.96e-8) beyond r0; the polish's one dual step, from av1 at its upper bound, left av1 2.58e-8 short of rhs - lb
// (the rounding of az1 + av1 at 3.9e8), and with presolve the answer was OPTIMAL -3.47461447 (the polish's rule,
// T-0153). The exact optimum of these integers on the doubles is az1 = lb, av1 = rhs - lb (both exact): -3.4746493195.
// With the switch: that, with presolve; without presolve the search keeps its incumbent (not worse than it).
TEST(final_polish_refine_tight_row8221) {
  constexpr double kExact = -3.474649319454668;  // rational sum of c x at az1 = lb, av1 = rhs - lb
  const Model m = read_regression("t0174_tight_row8221.mps");
#ifdef _WIN32
  _putenv_s("MILP_FINAL_POLISH_REFINE", "1");
#else
  setenv("MILP_FINAL_POLISH_REFINE", "1", 1);
#endif
  for (int pre = 0; pre < 2; ++pre) {
    const SolveResult r = solve_as_fuzz(m, pre != 0);
    std::printf("  presolve %d: %s, objective %.12g, bound %.12g (exact %.12g)\n", pre, to_string(r.status), r.objective,
                r.bound, kExact);
    CHECK(r.status == Status::Optimal);
    CHECK(r.objective <= kExact + 1e-12);
    // Linux (gcc, gcc -march=x86-64-v3, clang) ends 3.47e-5 below kExact: av1 (cost -1351.96) differs by 2.57e-8, under
    // one ulp (5.96e-8) of the row activity 3.9e8, so the bound is a few such ulps times the cost, not 1e-12 (T-0239).
    if (pre) CHECK(r.objective >= kExact - 1e-4);
    CHECK(r.bound <= r.objective);
  }
#ifdef _WIN32
  _putenv_s("MILP_FINAL_POLISH_REFINE", "");
#else
  unsetenv("MILP_FINAL_POLISH_REFINE");
#endif
}

// The MIP with and without presolve: the optimum (presolve's reduced model has the same LP noise: -79.38 off).
TEST(lp_refine_tight_row1937_mip) {
  Refine sw(1);
  const Model m = read_regression("t0206_tight_row1937.mps");
  for (int pre = 0; pre < 2; ++pre) {
    const SolveResult r = solve_as_fuzz(m, pre != 0);
    std::printf("  presolve %d: %s, objective %.10g, bound %.10g (optimum %.10g)\n", pre, to_string(r.status),
                r.objective, r.bound, kMipOpt);
    const double tol = 1e-6 * std::abs(kMipOpt);
    CHECK(r.status == Status::Optimal);
    CHECK(r.objective <= kMipOpt + tol);
    CHECK(r.bound <= kMipOpt + tol);
  }
}
