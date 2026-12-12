// A row's implied side for its logical (T-0357, MILP_LP_LOGICAL_RANGE, on by default since T-0384):
// MILP_LP_IMPLIED_RANGE's rule
// (T-0151, structural columns) for the logicals. The dual simplex stops when every |d_j| is inside the dual tolerance
// (1e-7). A row whose logical is nonbasic at its finite side, with a dual of the wrong sign inside that tolerance and
// no side the other way, may still let its activity move far: its columns' bounds allow it 2.8e8 more, and so the
// objective drops by much more than the tolerance. Without the switch, the safe bound's Lagrangian charges such a
// row |y_i| max(1, |activity|): the term at the current point, which the safe excess (objective less the Lagrangian
// without its charges) reads as 0, so the range repair stays silent. With it, the row's term is y_i times its largest
// (or least) activity over the column bounds, a proof, and the range repair fires and is accepted at the optimum.
// The case is the scaled presolve fuzz's near_parallel 2165003 #10659 with MILP_REDUNDANT_ABS=1 (T-0356): its
// presolve arm's model (t0357_pre_ra1.mps) and that model's continuous part (t0357_partb.mps).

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

// MILP_LP_LOGICAL_RANGE on for the scope, then back to the environment (on unless it sets one), so the tests hold
// in any run.
struct LogicalOn {
  LogicalOn() { DualSimplex::set_logical_range(1); }
  ~LogicalOn() { DualSimplex::set_logical_range(-1); }
};

}  // namespace

// The default: on (since T-0384) when the environment does not set MILP_LP_LOGICAL_RANGE (read once per process).
TEST(lp_logical_range_default_on) {
  if (std::getenv("MILP_LP_LOGICAL_RANGE") != nullptr) return;
  CHECK(DualSimplex::logical_range_enabled());
  DualSimplex::set_logical_range(0);
  CHECK(!DualSimplex::logical_range_enabled());
  DualSimplex::set_logical_range(1);
  CHECK(DualSimplex::logical_range_enabled());
  DualSimplex::set_logical_range(-1);
  CHECK(DualSimplex::logical_range_enabled());
}

// partb's LP at the default (no override): the repair fires and ends at the optimum (T-0384's flip).
TEST(lp_logical_range_partb_lp_default) {
  if (std::getenv("MILP_LP_LOGICAL_RANGE") != nullptr) return;
  const Model m = read_regression("t0357_partb.mps");
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  lp.set_objective_offset(m.obj_offset);
  const LpOptions opt;
  const LpStatus st = lp.solve(opt);
  const double exact = -3.0972236915758145;
  const double obj = lp.objective() + m.obj_offset;
  CHECK(st == LpStatus::Optimal);
  CHECK_NEAR(obj, exact, 1e-6 * std::max(1.0, std::abs(exact)));
}

// #10659's LP part (5 rows, 6 columns; exact optimum -3.0972236915758145 by vertex enumeration in rationals). With
// perturbation on, the dual simplex stops at -0.0619444738 with r5 (334.63 c7 + 0.0139 c6 >= 3.0997e10, no upper
// side) at its lower side and y = -1.1e-8. Off: that, the repair silent (its excess 0). On: the excess 3.10, and the
// repair is accepted at -3.09722369603 (4 pivots).
TEST(lp_logical_range_partb_lp) {
  LogicalOn on;
  const Model m = read_regression("t0357_partb.mps");
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  lp.set_objective_offset(m.obj_offset);
  const LpOptions opt;
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  const LpStatus st = lp.solve(opt);
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  const double exact = -3.0972236915758145;
  const double obj = lp.objective() + m.obj_offset;
  const double excess = lp.safe_excess(opt.tol.dual_feas);
  const double tol = DualSimplex::kRangeTol * std::max(1.0, std::abs(obj));
  std::printf("  %s, objective %.12g (exact %.12g), above the safe bound by %.3g (tol %.3g); row terms at an implied"
              " side %lld, repairs %lld\n",
              to_string(st), obj, exact, excess, tol, c1.logical_terms - c0.logical_terms,
              c1.range_repaired - c0.range_repaired);
  CHECK(st == LpStatus::Optimal);
  CHECK_NEAR(obj, exact, 1e-6 * std::max(1.0, std::abs(exact)));
  CHECK(excess <= tol);
  CHECK(c1.logical_terms > c0.logical_terms);
  CHECK(c1.range_repaired > c0.range_repaired);
}

// #10659's presolved model (7 rows, 10 columns; exact optimum 74.71560612141592 by brute force over the integers
// with c7's interval in rationals), as the fuzz's presolve arm solves it: no presolve, gap 0. Off: 77.75088533 (node
// 6's LP, 3.04 above its optimum, closed by the cutoff). On: three root and node LPs repaired, OPTIMAL 74.71560612.
// With presolve, both settings are right (presolve removes a row and a column).
TEST(lp_logical_range_pre_ra1_mip) {
  LogicalOn on;
  const Model m = read_regression("t0357_pre_ra1.mps");
  const double exact = 74.71560612141592;
  for (const bool presolve : {false, true}) {
    SolverParams p;
    p.presolve = presolve;
    p.mip_rel_gap = 0.0;
    p.mip_abs_gap = 1e-9;
    p.verbosity = 0;
    p.threads = 1;
    p.deterministic = true;
    p.time_limit = 60.0;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    const SolveResult r = solve(m, p);
    std::printf("  presolve %d: %s, objective %.12g (exact %.12g), bound %.12g\n", static_cast<int>(presolve),
                to_string(r.status), r.objective, exact, r.bound);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, exact, 1e-6 * std::max(1.0, std::abs(exact)));
    CHECK(r.bound <= exact + 1e-6 * std::max(1.0, std::abs(exact)));
  }
}
