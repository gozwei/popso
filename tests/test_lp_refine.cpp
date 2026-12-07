// Refinement of the basic values at the LP's final optimality verdict (T-0206, MILP_LP_REFINE, off by default).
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

// The default: off when the environment does not set MILP_LP_REFINE (read once per process).
TEST(lp_refine_default_off) {
  if (std::getenv("MILP_LP_REFINE") != nullptr) return;
  CHECK(!DualSimplex::refine_enabled());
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
