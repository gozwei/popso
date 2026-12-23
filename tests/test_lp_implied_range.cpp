// Row-implied bounds for a nonbasic column's infinite side (T-0151, MILP_LP_IMPLIED_RANGE, on by default; 0 restores
// the old measure). The dual simplex stops when every |d_j| is inside the dual tolerance (1e-7). A column at a finite
// bound with no bound on the side it would move to, whose d_j is of the wrong sign but inside that tolerance, may
// still move far: one of its rows lets it go 1e5 to 1e9 units, and so the objective drops by much more than the
// tolerance. Before this, three places measured such a column by max(1, |x_j|, |l_j|): the range repair's trigger
// (move_range), the safe bound's Lagrangian and the Farkas check (the charge |r_j| max(1, |x_j|) on that side). The
// vertex passed as optimal, or an infeasibility proof passed, although the LP's optimum was lower. The switch measures the column by the bound one
// of its rows implies (rigorous, with an outward rounding term). The range repair then fires and its acceptance sees
// the hidden objective. In the repair's primal clean-up, an "unbounded" column with a finite implied bound has no ray.
// The cases below come from the search fuzz (T-0110: objint 1110002, conflict 1110003) and from T-0146's timewindow
// cases. With MILP_LP_IMPLIED_RANGE=0 ("off" below), every one of them ends above the optimum.
// MILP_LP_IMPLIED_RANGE=2 (T-0167, the default since; =1 restores T-0151's form) has such a column's entries below
// the ratio test's floor block from its first ratio test in a proof repair's clean-up (optimal repairs as under =1):
// the last tests (timewindow 1430001 #1 and #10709) end NUMERIC under =1.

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

// Switches MILP_LP_IMPLIED_RANGE on for the scope, then back to the environment (on unless it sets 0), so the
// tests hold also in a run with MILP_LP_IMPLIED_RANGE=0.
struct ImpliedOn {
  ImpliedOn() { DualSimplex::set_implied_range(1); }
  ~ImpliedOn() { DualSimplex::set_implied_range(-1); }
};

// MILP_LP_IMPLIED_RANGE=2 (T-0167) for the scope, then back to the environment.
struct ImpliedBlock {
  ImpliedBlock() { DualSimplex::set_implied_range(2); }
  ~ImpliedBlock() { DualSimplex::set_implied_range(-1); }
};

// The model's LP relaxation with the default options: optimal, not above the exact optimum (the value of a rational
// simplex in exact arithmetic) and within 1e-6 of it, with the safe bound agreeing.
void check_lp(const char* name, double exact) {
  const Model m = read_regression(name);
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  lp.set_objective_offset(m.obj_offset);
  const LpOptions opt;
  const LpStatus st = lp.solve(opt);
  const double obj = lp.objective() + m.obj_offset;
  const double excess = lp.safe_excess(opt.tol.dual_feas);
  const double tol = DualSimplex::kRangeTol * std::max(1.0, std::abs(obj));
  std::printf("  %s: %s, objective %.12g (exact %.12g), above the safe bound by %.3g (tol %.3g)\n", name, to_string(st),
              obj, exact, excess, tol);
  CHECK(st == LpStatus::Optimal);
  CHECK_NEAR(obj, exact, 1e-6 * std::max(1.0, std::abs(exact)));
  CHECK(excess <= tol);
}

// The MIP solved with one thread and deterministic, otherwise params as given: optimal, and its objective is the
// planted optimum within the relative gap (and not below it by more than 2e-6).
void check_mip(const char* name, SolverParams params, double planted) {
  const Model m = read_regression(name);
  params.verbosity = 0;
  params.threads = 1;
  params.deterministic = true;
  params.time_limit = 60.0;
  params.mem_limit_mb = milp_test::kTestMemLimitMb;
  const SolveResult r = solve(m, params);
  const double allowed = std::max(params.mip_rel_gap * std::abs(r.objective), params.mip_abs_gap) + 1e-9 * std::max(1.0, std::abs(planted));
  std::printf("  %s: %s, objective %.10g (planted %.10g)\n", name, to_string(r.status), r.objective, planted);
  CHECK(r.status == Status::Optimal);
  CHECK(r.objective - planted <= allowed);
  CHECK(planted - r.objective <= 2e-6 * std::max(1.0, std::abs(planted)));
}

// As the search fuzz solves its cases: no presolve, one thread, deterministic, 20000 nodes.
SolverParams fuzz_params() {
  SolverParams p;
  p.presolve = false;
  p.node_limit = 20000;
  return p;
}

}  // namespace

// The default: on when the environment does not set MILP_LP_IMPLIED_RANGE (read once per process).
TEST(lp_implied_range_default_on) {
  if (std::getenv("MILP_LP_IMPLIED_RANGE") != nullptr) return;
  CHECK(DualSimplex::implied_range_enabled());
  CHECK(DualSimplex::implied_range_mode() == 2);  // with T-0167's clean-up rule
}

// The test override's values: 0 off, 1 T-0151's form, 2 with T-0167's clean-up rule (both enabled).
TEST(lp_implied_range_mode_values) {
  {
    ImpliedBlock two;
    CHECK(DualSimplex::implied_range_mode() == 2);
    CHECK(DualSimplex::implied_range_enabled());
  }
  DualSimplex::set_implied_range(0);
  CHECK(DualSimplex::implied_range_mode() == 0);
  CHECK(!DualSimplex::implied_range_enabled());
  DualSimplex::set_implied_range(1);
  CHECK(DualSimplex::implied_range_mode() == 1);
  CHECK(DualSimplex::implied_range_enabled());
  DualSimplex::set_implied_range(-1);
}

// objint 1110002 #23's LP relaxation (T-0148): a column at 0 with d_j = -2.8e-8 (inside 1e-7) that one equation
// lets move to 4.9e5. Off: 10.0000 (0.0139 above the exact optimum), the repair silent (move_range 1). On: the
// repair fires and is accepted at the optimum. The MIP's planted optimum is the LP's (off: 10, wrong).
TEST(lp_implied_range_objint23_lp) {
  ImpliedOn on;
  check_lp("t0151_objint23.mps", 9.986142681627411);
  check_mip("t0151_objint23.mps", fuzz_params(), 9.986142682);
}

// objint 1110002 #8757: the LP relaxation (exact 1.62058623795) as #23. The MIP (off: 1.818099413 against
// the planted 1.787252904) needs the clean-up's part. The root repair's primal clean-up ended Unbounded along x3
// (lower bound -4.4e8, none below). The only row that holds x3 has an entry of 1e-9 times the other's in the
// ray, below the ratio test's 1e-9. x3's implied lower bound (-1.44e9) makes the clean-up's next ratio test let
// that entry block. With MILP_REPAIR_TINY_BLOCK (T-0380, the default since T-0381) that entry blocks in the
// optimal repair's clean-up before the Unbounded end, so =1's retry is not needed: the implied retry is checked with
// that switch off, the answer in both settings. All that with x3's tiny column unscaled; with MILP_LP_COL_SCALE (the
// default since T-0771) or MILP_COL_UNIT (since T-0938) no clean-up meets that entry, and the answer is the same.
TEST(lp_implied_range_objint8757_clean_up) {
  ImpliedOn on;
  check_lp("t0151_objint8757.mps", 1.6205862379500091);
  check_mip("t0151_objint8757.mps", fuzz_params(), 1.787252904);
  const milp_test::ColScale unscaled(0);
  const milp_test::ScopedEnv unit("MILP_COL_UNIT", "0");
  for (const int tiny : {1, 0}) {
    DualSimplex::set_repair_tiny_block(tiny);
    check_lp("t0151_objint8757.mps", 1.6205862379500091);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    check_mip("t0151_objint8757.mps", fuzz_params(), 1.787252904);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    std::printf("  MILP_REPAIR_TINY_BLOCK=%d: implied terms %lld, clean-up pivots below 1e-9 %lld, tiny entries"
                " blocked %lld\n",
                tiny, c1.implied_terms - c0.implied_terms, c1.implied_pivots - c0.implied_pivots,
                c1.tiny_blocks - c0.tiny_blocks);
    CHECK(tiny ? c1.implied_pivots + c1.tiny_blocks > c0.implied_pivots + c0.tiny_blocks
               : c1.implied_pivots > c0.implied_pivots);
  }
  DualSimplex::set_repair_tiny_block(-1);
}

// The same with MILP_LP_IMPLIED_RANGE=2 (T-0167): an optimal repair, so =1's form (the retry after the Unbounded
// end) still repairs it; =2's rule (implied_block_) is for proof repairs only.
TEST(lp_implied_range_objint8757_clean_up_block) {
  ImpliedBlock two;
  check_mip("t0151_objint8757.mps", fuzz_params(), 1.787252904);
  const milp_test::ColScale unscaled(0);  // as above
  const milp_test::ScopedEnv unit("MILP_COL_UNIT", "0");
  check_lp("t0151_objint8757.mps", 1.6205862379500091);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  check_mip("t0151_objint8757.mps", fuzz_params(), 1.787252904);
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  std::printf("  implied terms %lld, clean-up pivots below the floor %lld\n", c1.implied_terms - c0.implied_terms,
              c1.implied_pivots - c0.implied_pivots);
  CHECK(c1.implied_pivots > c0.implied_pivots);
}

// Conflict 1110003 #8415 (T-0110) at default settings: presolve leaves 3 rows and 4 columns; c3 is free with cost
// 5.2e-11 and coefficient 0.39995 in an equality whose binaries have 2e9 coefficients. The root LP after the cuts
// reported -7.529 above the optimum. Off: -7.058916519 with presolve and without (the CLI without presolve: NUMERIC).
TEST(lp_implied_range_conflict8415_default) {
  ImpliedOn on;
  check_mip("t0151_conflict8415.mps", SolverParams{}, -7.94763897924);
  check_mip("t0151_conflict8415.mps", fuzz_params(), -7.94763897924);
}

// Conflict 1110003 #4074 (T-0110) at default settings: off, the CLI ends NUMERIC -21.76 with the bound -22.939, which
// is above the planted optimum -22.9787347 (a wrong bound under an honest status); here, off, OPTIMAL -21.76008715.
TEST(lp_implied_range_conflict4074_default) {
  ImpliedOn on;
  check_mip("t0151_conflict4074.mps", SolverParams{}, -22.9787347);
  check_mip("t0151_conflict4074.mps", fuzz_params(), -22.9787347);
}

// T-0146's timewindow 1430003 #3330 at default settings (with presolve): a strong-branching child stopped optimal
// above the cutoff with a time column (cost 7e-8, no upper bound) at its lower bound and r_j inside the dual
// tolerance; its "safe" bound was the LP value and the child that held the optimum was closed. Off: 560.9990876
// (the default gap), 545.7446753 (gap 0, as here).
TEST(lp_implied_range_timewindow3330_default) {
  ImpliedOn on;
  SolverParams p;
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 1e-9;
  check_mip("t0151_timewindow3330.mps", p, 545.7415167671);
}

// T-0146's timewindow 1430002 #6920 with presolve, the heuristics held back as T-0146's runs had them
// (MILP_FJ_FIRST_RELEASE=1e5, MILP_CDS_FIRST=1e6). The strong-branching child that holds the optimum (358.05)
// returned Infeasible. Its Farkas ray had r_j = -8.9e-8 on t2 (lower bound 8.55e7, no upper bound), and the check
// charged that as a tolerance. The implied term refuses the proof. Off: 361.092646.
TEST(lp_implied_range_timewindow6920_farkas) {
  ImpliedOn on;
  milp_test::ScopedEnv env;
  env.set("MILP_FJ_FIRST_RELEASE", "1e5").set("MILP_CDS_FIRST", "1e6");
  SolverParams p;
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 1e-9;
  p.node_limit = 20000;
  check_mip("t0151_timewindow6920.mps", p, 358.0500583801);
}

// The scaled presolve fuzz's timewindow 1430001 #1 (11 rows, 9 columns). Its LP relaxation, exact 469.4638583, is
// feasible. The dual simplex stops with a ray that has r_j = -6.9e-10 on t2 (lower bound 1.9e8, no upper bound),
// inside the tolerance. Off (=0), the old charge (0.13 against a margin of 0.149) passes that false proof; the MIP
// ends OPTIMAL only because the first incumbent, 627.03, is the optimum. =1: the implied term (t2 <= 1.82e9 by row
// p4) refuses the proof, and the proof repair's primal clean-up has t2 enter upward with a step of 1.3e8 past an
// entry of 1.4e-10 in b0_1's row (b0_1 ends at -0.0185): the repair is rejected, the LP and the MIP (no presolve)
// end NUMERIC. =2 (T-0167): that entry blocks (implied_block_), the repair is accepted at the optimum.
TEST(lp_implied_range_timewindow1_proof_repair) {
  ImpliedBlock two;
  check_lp("t0151_timewindow1.mps", 469.46385828062586);
  check_mip("t0151_timewindow1.mps", fuzz_params(), 627.03);
}

// Timewindow 1430001 #10709 at default settings (with presolve). The presolved point violates the original by
// 0.00166, and the pipeline re-solves without presolve, whose root LP ends on an unverified infeasibility proof as
// #1's: =1 NUMERIC (with the optimum as incumbent), =0 and =2 OPTIMAL 550.2175584 (exact 550.217558380127).
TEST(lp_implied_range_timewindow10709_default) {
  ImpliedBlock two;
  check_mip("t0167_timewindow10709.mps", SolverParams{}, 550.217558380127);
  check_mip("t0167_timewindow10709.mps", fuzz_params(), 550.217558380127);
}

namespace {

// The MIP as check_mip solves it: OPTIMAL, and the reported bound not above the objective (beyond 1e-9 relative).
void check_bound_below_objective(const char* name, SolverParams params) {
  const Model m = read_regression(name);
  params.verbosity = 0;
  params.threads = 1;
  params.deterministic = true;
  params.time_limit = 60.0;
  params.mem_limit_mb = milp_test::kTestMemLimitMb;
  const SolveResult r = solve(m, params);
  std::printf("  %s: %s, objective %.12g, bound %.12g (above it by %.3g)\n", name, to_string(r.status), r.objective,
              r.bound, r.bound - r.objective);
  CHECK(r.status == Status::Optimal);
  CHECK(r.bound <= r.objective + 1e-9 * std::max(1.0, std::abs(r.objective)));
}

}  // namespace

// T-0169: after the final polish lowered the incumbent below the bound the tree closed at (T-0153's exact point,
// OPTIMAL within the worth of the incumbent's violations), the reported bound stayed the tree's. Without presolve,
// timewindow3330 at gap 0 was OPTIMAL 545.7415168 with the bound 545.7446753 (3.2e-3 above; both modes of
// MILP_LP_IMPLIED_RANGE), objint8757 1.78725290403 with the bound 1.78725290776 (under =1 only; =2 needs no polish).
TEST(final_polish_bound_not_above_objective) {
  if (std::getenv("MILP_POLISH_BOUND") != nullptr) return;  // read once per process; 0 restores the stale bound
  SolverParams tw = fuzz_params();
  tw.mip_rel_gap = 0.0;
  tw.mip_abs_gap = 1e-9;
  {
    ImpliedOn on;
    check_bound_below_objective("t0151_timewindow3330.mps", tw);
    check_bound_below_objective("t0151_objint8757.mps", fuzz_params());
  }
  {
    ImpliedBlock two;
    check_bound_below_objective("t0151_timewindow3330.mps", tw);
    check_bound_below_objective("t0151_objint8757.mps", fuzz_params());
  }
}
