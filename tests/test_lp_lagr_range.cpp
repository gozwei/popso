// The objective cutoff's Lagrangian on columns with an infinite side (T-0180, MILP_LP_LAGR_RANGE, on by default; 0
// restores the shortcut). The dual simplex's cutoff test (LpOptions::objective_cutoff: every 10 iterations, every
// iteration with MILP_CUTOFF_INC) stops with CutoffReached once c^T x is above the cutoff and lagrangian_bound()
// confirms it. That bound charged a column with |d_j| < 1e-11 (|d_j| + e_j) max(1, |x_j|, its finite bounds), which
// bounds d_j x_j only where the side d_j's sign points to is finite. The cases below come from the search fuzz
// (T-0177: conflict 1540001 #297 and 1540002 #11401, MILP_LMIP=0): a free continuous column f with 0.18 (#297) or
// -6.2e-4 (#11401) in an equation with 2e9 on binaries, f = 1.1e9 and -1e9 at the planted optimum -10. f sat at 0
// with d_j = -1.6e-13 and 7.7e-12; the charge hid 2e-3 and 7.7e-3 of the bound, and the root closed with the
// cutoff -9.999999 of the incumbent -9: OPTIMAL -9 under MILP_LP_RANGE_REPAIR=2, and under MILP_CUTOFF_INC=1 with
// either repair. The switch takes the term d_j b at the bound b that f's rows imply on that side (1.2e10 and -1e9),
// so the bound is below the cutoff and the search goes on (both cases then end NUMERIC, as under the repair's =1).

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

// Switches MILP_LP_LAGR_RANGE to mode for the scope, then back to the environment.
struct LagrRange {
  explicit LagrRange(int mode) { DualSimplex::set_lagr_range(mode); }
  ~LagrRange() { DualSimplex::set_lagr_range(-1); }
};

// The MIP as the search fuzz solves it (no presolve, one thread, deterministic, 20000 nodes): OPTIMAL only at the
// planted optimum, or a limit status; the bound never above the optimum. Under MILP_LMIP=0 with
// MILP_LP_RANGE_REPAIR=2 (the default since T-0177) or MILP_CUTOFF_INC=1 (read once per process), the switch off
// gives OPTIMAL -9 on both.
void check_mip(const char* name, double planted) {
  const Model m = read_regression(name);
  SolverParams p;
  p.presolve = false;
  p.node_limit = 20000;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  const SolveResult r = solve(m, p);
  std::printf("  %s: %s, objective %.10g, bound %.10g (planted %.10g)\n", name, to_string(r.status), r.objective,
              r.bound, planted);
  const double tol = 1e-6 * std::max(1.0, std::abs(planted));
  if (r.status == Status::Optimal) CHECK(r.objective <= planted + tol);
  CHECK(r.bound <= planted + tol);
}

}  // namespace

// The default: on when the environment does not set MILP_LP_LAGR_RANGE (read once per process; T-0180).
TEST(lp_lagr_range_default_on) {
  if (std::getenv("MILP_LP_LAGR_RANGE") != nullptr) return;
  CHECK(DualSimplex::lagr_range_enabled());
}

// #297's LP relaxation (its optimum is at most the MIP's -10) with the cutoff -9.999999 tested at every iteration.
// Off: CutoffReached at c^T x = -9.99998416 (f free at 0, d_f = -1.6e-13). On: f's term at its implied upper bound
// (1.2e10) puts the Lagrangian below the cutoff, and the solve goes on.
TEST(lp_lagr_range_conflict297_lp) {
  const Model m = read_regression("t0180_conflict297.mps");
  for (int mode = 0; mode < 2; ++mode) {
    LagrRange sw(mode);
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    lp.set_cutoff_inc(true);
    LpOptions opt;
    opt.objective_cutoff = -9.999999;
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = lp.solve(opt);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    std::printf("  switch %d: %s, c^T x %.10g; %lld Lagrangians, %lld terms at an implied bound, %lld -inf\n", mode,
                to_string(st), lp.objective(), c1.cutoff_bounds - c0.cutoff_bounds, c1.lagr_terms - c0.lagr_terms,
                c1.lagr_none - c0.lagr_none);
    if (mode == 1) {
      CHECK(st != LpStatus::CutoffReached);
      CHECK(c1.lagr_terms > c0.lagr_terms);
    }
  }
}

TEST(lp_lagr_range_conflict297_mip) {
  LagrRange sw(1);
  check_mip("t0180_conflict297.mps", -10.0);
}

TEST(lp_lagr_range_conflict11401_mip) {
  LagrRange sw(1);
  check_mip("t0180_conflict11401.mps", -10.0);
}
