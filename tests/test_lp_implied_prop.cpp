// Bounds that several rows imply for a nonbasic column's infinite side (T-0166, MILP_LP_IMPLIED_PROP, off by
// default). T-0151's MILP_LP_IMPLIED_RANGE measures a nonbasic column inside the dual tolerance whose side is infinite
// by the bound one of its rows implies. Where no single row bounds it (each of its rows has another column without a
// bound on the side that matters), that bound is infinite and the column was measured by max(1, |x_j|) again: the
// range repair did not fire and the safe bound charged |d_j|, so the LP stopped above its optimum. The switch takes,
// where the one-row bound is infinite, the bound of a propagation over all rows (outward rounded, built at the first
// such column after the bounds or rows changed). The models are T-0147's: the dual simplex stops at basis {f, y} with
// the free column z nonbasic at 0 and d_z = -1e-9 (lpz1; lpz4's chain z4 has d = -1e-12), and moving z up gains 0.2.
// Off, both LPs (and the MIPs without presolve) end at 0, the optimum is -0.2; presolve removes the free column
// singleton, so the default pipeline is right on them.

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

// MILP_LP_IMPLIED_PROP on, and MILP_LP_IMPLIED_RANGE at its default mode (the propagated bound is seen only where
// the one-row bound is), for the scope; then both back to the environment.
struct PropOn {
  PropOn() {
    DualSimplex::set_implied_range(2);
    DualSimplex::set_implied_prop(1);
  }
  ~PropOn() {
    DualSimplex::set_implied_prop(-1);
    DualSimplex::set_implied_range(-1);
  }
};

// The loaded LP solved with the default options: optimal at the exact optimum (within 1e-9 relative), with the safe
// bound agreeing.
void check_solve(DualSimplex& lp, const char* what, double exact) {
  const LpOptions opt;
  const LpStatus st = lp.solve(opt);
  const double obj = lp.objective();
  const double excess = lp.safe_excess(opt.tol.dual_feas);
  const double tol = DualSimplex::kRangeTol * std::max(1.0, std::abs(obj));
  std::printf("  %s: %s, objective %.12g (exact %.12g), above the safe bound by %.3g (tol %.3g)\n", what, to_string(st),
              obj, exact, excess, tol);
  CHECK(st == LpStatus::Optimal);
  CHECK_NEAR(obj, exact, 1e-9 * std::max(1.0, std::abs(exact)));
  CHECK(excess <= tol);
}

void check_lp(const char* name, double exact) {
  const Model m = read_regression(name);
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  lp.set_objective_offset(m.obj_offset);
  check_solve(lp, name, exact);
}

// The MIP solved with one thread and deterministic, otherwise params as given: optimal at the optimum.
void check_mip(const char* name, SolverParams params, double optimum) {
  const Model m = read_regression(name);
  params.verbosity = 0;
  params.threads = 1;
  params.deterministic = true;
  params.time_limit = 60.0;
  params.mem_limit_mb = milp_test::kTestMemLimitMb;
  const SolveResult r = solve(m, params);
  std::printf("  %s: %s, objective %.10g (optimum %.10g)\n", name, to_string(r.status), r.objective, optimum);
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, optimum, 1e-9 * std::max(1.0, std::abs(optimum)));
}

// As the search fuzz solves its cases: no presolve, one thread, deterministic.
SolverParams no_presolve() {
  SolverParams p;
  p.presolve = false;
  return p;
}

}  // namespace

// The default: off when the environment does not set MILP_LP_IMPLIED_PROP (read once per process).
TEST(lp_implied_prop_default_off) {
  if (std::getenv("MILP_LP_IMPLIED_PROP") != nullptr) return;
  CHECK(!DualSimplex::implied_prop_enabled());
  DualSimplex::set_implied_prop(1);
  CHECK(DualSimplex::implied_prop_enabled());
  DualSimplex::set_implied_prop(0);
  CHECK(!DualSimplex::implied_prop_enabled());
  DualSimplex::set_implied_prop(-1);
  CHECK(!DualSimplex::implied_prop_enabled());
}

// lpz1: min -f, -5 f + y = 0, -1e9 f + z = 0, f >= 0, y in [0, 1], z free. z's only row has f, with no upper bound:
// no one-row bound; the two rows together give z <= 2e8, and the range repair reaches -0.2. With z's column scaled
// (MILP_LP_COL_SCALE, the default since T-0771) the LP is proven without those bounds, so they are asked for at 0.
TEST(lp_implied_prop_lpz1) {
  PropOn on;
  {
    const milp_test::ColScale unscaled(0);
    const long long built = DualSimplex::check_counts().prop_bounds;
    check_lp("t0166_lpz1.mps", -0.2);
    CHECK(DualSimplex::check_counts().prop_bounds > built);
  }
  check_lp("t0166_lpz1.mps", -0.2);
  check_mip("t0166_lpz1.mps", no_presolve(), -0.2);
  check_mip("t0166_lpz1.mps", SolverParams{}, -0.2);
}

// lpz4: the chain z1 = 1000 f, z_k = 1000 z_{k-1} (k = 2..4), all free: z4 <= 2e11 takes five rows.
TEST(lp_implied_prop_lpz4) {
  PropOn on;
  check_lp("t0166_lpz4.mps", -0.2);
  check_mip("t0166_lpz4.mps", no_presolve(), -0.2);
  check_mip("t0166_lpz4.mps", SolverParams{}, -0.2);
}

// The propagated bounds follow the LP's bounds between solves (the cache is rebuilt after every change): lpz1 with
// y's upper bound widened, narrowed, and the first row's right-hand side moved.
TEST(lp_implied_prop_bounds_change) {
  PropOn on;
  const Model m = read_regression("t0166_lpz1.mps");
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  check_solve(lp, "lpz1", -0.2);
  lp.set_col_bounds(1, 0.0, 2.0);  // y <= 2: f <= 0.4
  check_solve(lp, "lpz1, y <= 2", -0.4);
  lp.set_col_bounds(1, 0.0, 0.5);  // y <= 0.5: f <= 0.1
  check_solve(lp, "lpz1, y <= 0.5", -0.1);
  lp.set_row_bounds(0, -1.0, -1.0);  // y - 5 f = -1: f <= 0.3
  check_solve(lp, "lpz1, y <= 0.5, y - 5 f = -1", -0.3);
}
