// A tiny entry blocks the optimal range repair's clean-up (T-0380, MILP_REPAIR_TINY_BLOCK, on since T-0381). The
// primal ratio test lets no entry at or below 1e-9 block. In the optimal range repair's clean-up (T-0124) such an
// entry may hold a row whose basic variable the step pushes far past its bound: the clean-up then ends primal
// infeasible, the repair is rejected, and the LP stays at the dual simplex's vertex, above its optimum by what the
// dual tolerance hides. With the switch, such an entry blocks there when the step would push its variable past its
// bound by more than its tolerance.
// The case is the scaled presolve fuzz's timewindow 2240003 #4507 (T-0376; wrong since the MILP_AGG_PIVOT flip, the
// fault is older): t3's reduced cost -6e-8 inside the dual tolerance over its range of 2.7e8 hides 7.71 of objective.
// The repair enters t3, and r4's logical, whose entry is -9.155e-10, overshoots its bound by 0.042 in row units.
// t0380_case4507.mps is the fuzz case's model (12 rows, 14 columns), t0380_case4507_pre.mps its presolved model
// (6 rows, 9 columns, MILP_PRESOLVE_DUMP), whose LP relaxation the root solves.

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

// MILP_REPAIR_TINY_BLOCK set for the scope (-1: the environment), then back to the environment (on unless it sets
// 0), so the tests hold in any run.
struct TinyBlock {
  explicit TinyBlock(int mode) { DualSimplex::set_repair_tiny_block(mode); }
  ~TinyBlock() { DualSimplex::set_repair_tiny_block(-1); }
};

// The optimum of #4507 (min), by SCIP at feasibility tolerance 1e-9 and gap 0 on the model and on both presolved
// forms (T-0376); the presolved model's LP relaxation has the same optimum (HiGHS, 545.1685838012701), at an integral
// point.
constexpr double kOptimum = 545.1685838012701;

}  // namespace

// The default: on when the environment does not set MILP_REPAIR_TINY_BLOCK (read once per process; since T-0381).
TEST(lp_repair_tiny_block_default_on) {
  if (std::getenv("MILP_REPAIR_TINY_BLOCK") != nullptr) return;
  CHECK(DualSimplex::repair_tiny_block_enabled());
  DualSimplex::set_repair_tiny_block(0);
  CHECK(!DualSimplex::repair_tiny_block_enabled());
  DualSimplex::set_repair_tiny_block(1);
  CHECK(DualSimplex::repair_tiny_block_enabled());
  DualSimplex::set_repair_tiny_block(-1);
  CHECK(DualSimplex::repair_tiny_block_enabled());
}

// The presolved model's LP relaxation. Off: the dual simplex stops above the optimum, and the repair's clean-up
// steps past a tiny entry and is rejected (printed, not checked). On: the tiny entry blocks, and the repair is
// accepted at the optimum. With the tiny columns scaled (MILP_LP_COL_SCALE, the default since T-0771) the dual simplex
// stops at the optimum in both modes and repairs nothing.
TEST(lp_repair_tiny_block_pre_lp) {
  const Model m = read_regression("t0380_case4507_pre.mps");
  for (const int mode : {0, 1}) {
    TinyBlock tb(mode);
    {
      const milp_test::ColScale scaled(2);
      DualSimplex lp;
      lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
      CHECK(lp.solve(LpOptions()) == LpStatus::Optimal);
      CHECK_NEAR(lp.objective() + m.obj_offset, kOptimum, 1e-6 * kOptimum);
    }
    const milp_test::ColScale unscaled(0);
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    lp.set_objective_offset(m.obj_offset);
    const LpOptions opt;
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = lp.solve(opt);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    const double obj = lp.objective() + m.obj_offset;
    const double excess = lp.safe_excess(opt.tol.dual_feas);
    const double tol = DualSimplex::kRangeTol * std::max(1.0, std::abs(obj));
    std::printf("  switch %d: %s, objective %.12g (optimum %.12g), above the safe bound by %.3g (tol %.3g); repairs"
                " %lld accepted of %lld, tiny entries blocked %lld in %lld repairs (%lld accepted)\n",
                mode, to_string(st), obj, kOptimum, excess, tol, c1.range_repaired - c0.range_repaired,
                c1.range_fired - c0.range_fired, c1.tiny_blocks - c0.tiny_blocks, c1.tiny_repairs - c0.tiny_repairs,
                c1.tiny_repaired - c0.tiny_repaired);
    if (mode == 0) {
      CHECK(c1.tiny_blocks == c0.tiny_blocks);
      continue;
    }
    CHECK(st == LpStatus::Optimal);
    CHECK_NEAR(obj, kOptimum, 1e-6 * std::max(1.0, std::abs(kOptimum)));
    CHECK(excess <= tol);
    CHECK(c1.tiny_blocks > c0.tiny_blocks);
    CHECK(c1.tiny_repaired > c0.tiny_repaired);
  }
}

// The MIP as the fuzz solves it (gap 0, one thread, deterministic): the model with presolve and its presolved model
// without. Off: 552.8778188 on both (node 2 of the presolved model holds the optimum, its LP stays 7.71 above it, and
// the all-integers-fixed path closes it). On: 545.1685838 at the root. At the default (on since T-0381) unless the
// environment sets the switch; then with it set to 1.
TEST(lp_repair_tiny_block_case4507_mip) {
  const TinyBlock tb(std::getenv("MILP_REPAIR_TINY_BLOCK") != nullptr ? 1 : -1);
  for (const char* name : {"t0380_case4507.mps", "t0380_case4507_pre.mps"}) {
    const Model m = read_regression(name);
    SolverParams p;
    p.presolve = std::string(name) == "t0380_case4507.mps";
    p.mip_rel_gap = 0.0;
    p.mip_abs_gap = 1e-9;
    p.verbosity = 0;
    p.threads = 1;
    p.deterministic = true;
    p.time_limit = 60.0;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    const SolveResult r = solve(m, p);
    std::printf("  %s, presolve %d: %s, objective %.12g (optimum %.12g), bound %.12g\n", name,
                static_cast<int>(p.presolve), to_string(r.status), r.objective, kOptimum, r.bound);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, kOptimum, 1e-6 * std::max(1.0, std::abs(kOptimum)));
    CHECK(r.bound <= kOptimum + 1e-6 * std::max(1.0, std::abs(kOptimum)));
  }
}
