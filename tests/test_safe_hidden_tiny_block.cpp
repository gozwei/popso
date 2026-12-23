// A wrong-sign reduced cost inside the dual tolerance on the infinite side of a tiny column (T-0379), cured by two
// switches together, both on by default since T-0381: MILP_SAFE_HIDDEN (T-0367) and MILP_REPAIR_TINY_BLOCK (T-0380).
// A nonbasic column at its only finite bound with a reduced cost of the wrong sign inside the dual tolerance (1e-7,
// absolute) may move far when its entries are tiny. MILP_SAFE_HIDDEN makes the range repair fire on such a column
// (its charge enters the safe bound's excess). The repair's clean-up (the primal simplex) lets no entry at or below
// 1e-9 block, and here the column's only blocking basic moves by less than that per unit, only because the column is
// small: without MILP_REPAIR_TINY_BLOCK the clean-up ends Unbounded after 0 pivots and the repair is rejected. With
// it, that entry blocks (the step along the column is infinite) and the repair is accepted at the optimum.
// The case is the scaled presolve fuzz's timewindow 3620001 #8039 (T-0368): its model (t0379_case8039.mps), the
// presolved model (t0379_pre.mps: 4 rows, 6 columns, 3 binaries) and that model with its integrality dropped
// (t0379_pre_lp.mps, a pure LP). With either switch alone or neither, the LP stops at 1031.0435 with t4 (c2 here) at
// its upper bound -7.9e8 and no lower bound, d = 8.7e-9, entries 2.5e-6; its only blocking basic v9 (c4) moves
// 2.8e-10 per unit. The LP optimum is 998.347071871 (HiGHS), with t4 6.7e9 lower; the model's optimum 1005.22105838
// (HiGHS, SCIP), and the CLI answers 1017.207058 at every setting with both off (MILP_SAFE_HIDDEN alone: 1005.221
// only with --no-presolve).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "col_scale.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

Model read_regression(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

// MILP_SAFE_HIDDEN and MILP_REPAIR_TINY_BLOCK set for the scope (-1: the environment), then back to the environment
// (on unless it sets 0), so the tests hold in any run.
struct Switches {
  Switches(int hidden, int tiny) {
    DualSimplex::set_safe_hidden(hidden);
    DualSimplex::set_repair_tiny_block(tiny);
  }
  ~Switches() {
    DualSimplex::set_safe_hidden(-1);
    DualSimplex::set_repair_tiny_block(-1);
  }
};

// The pure LP's optimum (HiGHS, feasibility and dual tolerances 1e-9: 998.3470718707025).
constexpr double kLpOpt = 998.347071871;
// The model's optimum (HiGHS and SCIP on the scaled model; HiGHS on the presolved model).
constexpr double kMipOpt = 1005.22105838;

// det1, def4, def1 (as the CLI's --deterministic --threads 1 --gap 0 --abs-gap 1e-9, --threads 4, --threads 1).
SolverParams params(int setting, bool presolve) {
  SolverParams p;
  p.presolve = presolve;
  p.verbosity = 0;
  p.threads = setting == 1 ? 4 : 1;
  if (setting == 0) {
    p.deterministic = true;
    p.mip_rel_gap = 0.0;
    p.mip_abs_gap = 1e-9;
  }
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// The solver's tests run at the default (both on since T-0381) unless the environment sets a switch; then with it
// set to 1.
int on_or_default(const char* name) { return std::getenv(name) != nullptr ? 1 : -1; }

}  // namespace

// The pure LP in the dual simplex, with each switch alone, neither and both. Without both it stops at 1031.0435
// (printed, not checked: another cure may reach the optimum); with both the repair fires on the hidden charge, the
// tiny entry blocks its clean-up, and the repair is accepted at the optimum. With the tiny columns scaled
// (MILP_LP_COL_SCALE, the default since T-0771) it stops at the optimum whatever the two switches are.
TEST(safe_hidden_tiny_block_pre_lp) {
  const Model m = read_regression("t0379_pre_lp.mps");
  const LpOptions opt;
  for (int k = 0; k < 4; ++k) {
    const int hidden = k & 1, tiny = k >> 1;
    Switches set(hidden, tiny);
    {
      const milp_test::ColScale scaled(2);
      DualSimplex lp;
      lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
      CHECK(lp.solve(opt) == LpStatus::Optimal);
      CHECK_NEAR(lp.objective() + m.obj_offset, kLpOpt, 1e-6 * kLpOpt);
    }
    const milp_test::ColScale unscaled(0);
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    lp.set_objective_offset(m.obj_offset);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = lp.solve(opt);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    const double obj = lp.objective() + m.obj_offset;
    const double excess = lp.safe_excess(opt.tol.dual_feas);
    const double tol = DualSimplex::kRangeTol * std::max(1.0, std::abs(obj));
    bool below = false;
    const double b = lp.safe_objective(opt.tol.dual_feas, &below) + m.obj_offset;
    std::printf("  MILP_SAFE_HIDDEN=%d MILP_REPAIR_TINY_BLOCK=%d: %s, objective %.12g (optimum %.12g), excess %.3g"
                " (tol %.3g), repairs %lld (with a tiny entry blocked %lld), safe objective %.12g below %d\n",
                hidden, tiny, to_string(st), obj, kLpOpt, excess, tol, c1.range_repaired - c0.range_repaired,
                c1.tiny_repaired - c0.tiny_repaired, b, static_cast<int>(below));
    CHECK(st == LpStatus::Optimal);
    if (hidden == 0 || tiny == 0) continue;
    CHECK_NEAR(obj, kLpOpt, 1e-6 * kLpOpt);
    CHECK(excess <= tol);
    CHECK(c1.range_repaired > c0.range_repaired);
    CHECK(c1.tiny_repaired > c0.tiny_repaired);
    CHECK(!below);
  }
}

// The pure LP through the solver, as the CLI solves it (with presolve and without), at the three settings, at the
// default.
TEST(safe_hidden_tiny_block_pre_lp_solver) {
  const Switches on(on_or_default("MILP_SAFE_HIDDEN"), on_or_default("MILP_REPAIR_TINY_BLOCK"));
  const Model m = read_regression("t0379_pre_lp.mps");
  for (const bool presolve : {true, false}) {
    for (int setting = 0; setting < 3; ++setting) {
      const SolveResult r = solve(m, params(setting, presolve));
      std::printf("  presolve %d, setting %d: %s, objective %.12g (optimum %.12g), bound %.12g\n",
                  static_cast<int>(presolve), setting, to_string(r.status), r.objective, kLpOpt, r.bound);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, kLpOpt, 1e-6 * kLpOpt);
      CHECK(r.bound <= kLpOpt + 1e-6 * kLpOpt);
    }
  }
}

// The model as the fuzz solves it (with presolve and without) and the presolved model without presolve, at the
// three settings, at the default. Both off: 1017.207058 (1017.2 to 1017.96 without presolve).
TEST(safe_hidden_tiny_block_case8039_mip) {
  const Switches on(on_or_default("MILP_SAFE_HIDDEN"), on_or_default("MILP_REPAIR_TINY_BLOCK"));
  struct Run {
    const char* file;
    bool presolve;
  };
  for (const Run run : {Run{"t0379_case8039.mps", true}, Run{"t0379_case8039.mps", false}, Run{"t0379_pre.mps", false}}) {
    const Model m = read_regression(run.file);
    for (int setting = 0; setting < 3; ++setting) {
      const SolveResult r = solve(m, params(setting, run.presolve));
      std::printf("  %s, presolve %d, setting %d: %s, objective %.12g (optimum %.12g), bound %.12g\n", run.file,
                  static_cast<int>(run.presolve), setting, to_string(r.status), r.objective, kMipOpt, r.bound);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, kMipOpt, 1e-6 * kMipOpt);
      CHECK(r.bound <= kMipOpt + 1e-6 * kMipOpt);
    }
  }
}
