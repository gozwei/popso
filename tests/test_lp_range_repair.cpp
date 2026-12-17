// LP range repair (T-0124, MILP_LP_RANGE_REPAIR): LPs whose optimum moves a column over a long range (1e5 to 1e9
// units) at a reduced cost inside the absolute dual tolerance (1e-7): the simplex stopped short of it and reported
// an objective above the solve's own safe bound, or, at a node with every integer fixed, an infeasibility proof it
// could not verify. The guarded re-solve, with the dual tolerance scaled to the columns' ranges, finds the optimum
// and is accepted because the objective and the safe bound then agree. Each LP below: optimal, the objective
// within 1e-6 (relative) of the reference, and the safe bound agreeing with it (DualSimplex::safe_excess).
// Without the repair (MILP_LP_RANGE_REPAIR=0) every one of them fails: W3 -0.7009, case 8827 "unverified
// infeasibility proof", case 73 7.0297, case 502 45.6254, case 6428 38.80823047. The tests run the default form
// (=2, the wider one, since T-0177; =1 before).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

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

// The model's LP relaxation (columns named in fix fixed to the value), solved with the default options.
void check_lp(const char* name, double expected, const std::vector<std::pair<std::string, double>>& fix = {}) {
  const Model m = read_regression(name);
  std::vector<double> lb = m.col_lb, ub = m.col_ub;
  for (const auto& [col, v] : fix) {
    for (Index j = 0; j < m.num_cols(); ++j)
      if (m.col_names[j] == col) lb[j] = ub[j] = v;
  }
  DualSimplex lp;
  lp.load(m.A, m.obj, lb, ub, m.row_lb, m.row_ub);
  lp.set_objective_offset(m.obj_offset);
  const LpOptions opt;
  const LpStatus st = lp.solve(opt);
  const double obj = lp.objective() + m.obj_offset;
  const double excess = lp.safe_excess(opt.tol.dual_feas);
  const double tol = DualSimplex::kRangeTol * std::max(1.0, std::abs(obj));
  std::printf("  %s: %s, objective %.12g (reference %.12g), objective above the safe bound by %.3g (tol %.3g)\n", name,
              to_string(st), obj, expected, excess, tol);
  CHECK(st == LpStatus::Optimal);
  // obj is the difference of two numbers of the offset's size, so it resolves no finer than their ulp: case 73's offset
  // is 4.6e10 (ulp 7.6e-6, more than 1e-6 of its objective 7), and builds differ there by one ulp (T-0644: the Mac
  // sanitizer build against Release). Four ulp of the offset on top; without the repair case 73 is 0.035 off.
  const double offset = std::abs(m.obj_offset);
  const double ulp = std::nextafter(offset, 2.0 * offset + 1.0) - offset;
  CHECK_NEAR(obj, expected, 1e-6 * std::max(1.0, std::abs(expected)) + 4.0 * ulp);
  CHECK(excess <= tol);
}

}  // namespace

// W3 (T-0107's fixed_W3_lift_round_1077001_case1396, T-0122): the root LP of the presolved model, 2 rows and 4
// columns; c0's range is 3.1e8 and its reduced cost -2.9e-8 at the reported point (8.9 of objective). The simplex
// reported -0.7009 with a safe bound of -9.6065; the optimum is -9.606491126.
TEST(lp_range_repair_w3_presolved_root) { check_lp("w3_presolved.mps", -9.60649112562); }

// Residue case 8827 (lift_round, seed 1077001): the node LP with every integer fixed at the optimum's values
// (lb2 = lb1 = 1, lw2 = lw1 = 0) ended with "unverified infeasibility proof" (a numerical error); it is feasible,
// with the optimum -64.671155565 (the model's optimum).
TEST(lp_range_repair_all_integers_fixed_node) {
  check_lp("lift_round_case8827.mps", -64.6711555654, {{"lb2", 1.0}, {"lw2", 0.0}, {"lb1", 1.0}, {"lw1", 0.0}});
}

// T-0110's default-settings wrong answer (margin family, seed 1100007, case 73): the root LP without presolve
// reported 7.0297 against a safe bound of 6.973 (an objective constant of 4.6e10); the LP optimum is 6.994865417,
// the planted optimum of the MIP.
TEST(lp_range_repair_margin_case73_root) { check_lp("margin_case73.mps", 6.99486541748); }

// T-0110's case 502: the pure LP relaxation itself (simplex, and barrier with crossover) reported 45.62544 against
// the optimum 45.61435; the safe bound flagged it (objective 0.0204 above it).
TEST(lp_range_repair_margin_case502_lp) { check_lp("margin_case502.mps", 45.6143462993); }

// Residue case 6428 (tight_row, seed 1077001; T-0107's scaled presolve fuzz) as the fuzz solves it: presolve, one
// thread, relative gap 0. The presolved root LP (1 row, 3 columns) reported 38.80823047, 3.4e-4 above its safe
// bound, and that was the answer; the optimum is 38.80788921. Its long column (dual tolerance times range 834 times
// the objective's tolerance) is past kRangeLong, so the default repair acts: 38.80788937.
TEST(lp_range_repair_tight_row_case6428_mip) {
  const Model m = read_regression("tight_row_case6428.mps");
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.deterministic = true;
  params.mip_rel_gap = 0.0;
  params.mip_abs_gap = 1e-9;
  params.time_limit = 60.0;
  params.mem_limit_mb = milp_test::kTestMemLimitMb;
  const SolveResult r = solve(m, params);
  CHECK(r.status == Status::Optimal);
  if (!CHECK_NEAR(r.objective, 38.80788921, 2e-6 * 38.80788921)) std::printf("  %.10g\n", r.objective);
}

// Case 502 as a MIP (with and without presolve, one thread): the root LP's wrong optimum was the answer (45.62544);
// the planted optimum is 45.6143463.
TEST(lp_range_repair_margin_case502_mip) {
  const Model m = read_regression("margin_case502.mps");
  for (int presolve = 0; presolve < 2; ++presolve) {
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    params.presolve = presolve != 0;
    params.time_limit = 60.0;
    params.mem_limit_mb = milp_test::kTestMemLimitMb;
    const SolveResult r = solve(m, params);
    CHECK(r.status == Status::Optimal);
    if (!CHECK_NEAR(r.objective, 45.6143463, 1e-6 * 45.6143463))
      std::printf("  presolve %d: %.10g\n", presolve, r.objective);
  }
}
