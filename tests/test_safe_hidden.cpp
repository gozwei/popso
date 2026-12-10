// Hidden charges in the safe bound (T-0367, MILP_SAFE_HIDDEN, on since T-0381). The dual simplex stops when every
// |d_j| is inside the dual tolerance (1e-7). A nonbasic column at its finite bound, with no bound the other way and
// a reduced cost of the wrong sign inside that tolerance, may still move far: the safe bound's Lagrangian charges it
// |r_j| max(1, |x_j|, finite bounds), which is exactly the term it drops at the current point, so the safe excess
// (objective less the Lagrangian without its charges) reads 0 and the range repair stays silent. MILP_LP_IMPLIED_RANGE
// measures such a column up to the bound one of its rows implies, but here that bound needs two rows. With the
// switch, the safe excess adds the charges of such certain wrong signs (the range repair fires, and accepts only an
// LP without them), and safe_objective gives an LP that still has them as below its objective (reduced-cost fixing
// and the integral closure refuse it).
// The case is the scaled presolve fuzz's timewindow 3370002 #9892 (T-0363): its model (t0367_case9892.mps) and the
// presolved model (t0367_pre.mps; 14 rows, 12 columns, 8 binaries). Off: root reduced-cost fixing on an LP 16.6 above
// its optimum fixes a binary of the optimum to 0, and the answer is 447.85.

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

// MILP_SAFE_HIDDEN set for the scope (-1: the environment), then back to the environment (on unless it sets 0), so
// the tests hold in any run.
struct HiddenMode {
  explicit HiddenMode(int mode) { DualSimplex::set_safe_hidden(mode); }
  ~HiddenMode() { DualSimplex::set_safe_hidden(-1); }
};

// The presolved model's LP relaxation: optimum 414.64786255 (with MILP_LP_IMPLIED_PROP, which finds c0's upper bound
// through two rows, as with this switch).
constexpr double kLpOpt = 414.64786255;
// The model's optimum: the 256 assignments of the presolved model's binaries, each LP solved (min at assignment 99).
constexpr double kMipOpt = 430.838233521;

}  // namespace

// The default: on when the environment does not set MILP_SAFE_HIDDEN (read once per process; since T-0381).
TEST(safe_hidden_default_on) {
  if (std::getenv("MILP_SAFE_HIDDEN") != nullptr) return;
  CHECK(DualSimplex::safe_hidden_enabled());
  DualSimplex::set_safe_hidden(0);
  CHECK(!DualSimplex::safe_hidden_enabled());
  DualSimplex::set_safe_hidden(1);
  CHECK(DualSimplex::safe_hidden_enabled());
  DualSimplex::set_safe_hidden(-1);
  CHECK(DualSimplex::safe_hidden_enabled());
}

// The LP relaxation. Off: the dual simplex stops at 431.2122666 with c0 at its lower bound 1.55e9 (no upper bound,
// r0 = -1.4e-8), the charge 21.86 hides it and the repair is silent; safe_objective with the switch then gives that LP
// as below its objective, at a bound not above the optimum. On: the repair fires on the hidden charge and is
// accepted at the optimum.
TEST(safe_hidden_pre_lp) {
  const Model m = read_regression("t0367_pre.mps");
  const LpOptions opt;
  {
    HiddenMode off(0);
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    lp.set_objective_offset(m.obj_offset);
    const LpStatus st = lp.solve(opt);
    const double obj = lp.objective() + m.obj_offset;
    const double excess = lp.safe_excess(opt.tol.dual_feas);
    std::printf("  off: %s, objective %.12g (optimum %.12g), excess %.3g, hidden charge %.3g\n", to_string(st), obj,
                kLpOpt, excess, lp.safe_hidden());
    CHECK(st == LpStatus::Optimal);
    if (obj > kLpOpt + 1e-6 * kLpOpt) {
      // (b): the same LP, read with the switch.
      HiddenMode on(1);
      bool below = false;
      const double b = lp.safe_objective(opt.tol.dual_feas, &below) + m.obj_offset;
      std::printf("  off, read with the switch: below %d, bound %.12g\n", static_cast<int>(below), b);
      CHECK(below);
      CHECK(b <= kLpOpt + 1e-6 * kLpOpt);
    }
  }
  HiddenMode on(1);
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  lp.set_objective_offset(m.obj_offset);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  const LpStatus st = lp.solve(opt);
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  const double obj = lp.objective() + m.obj_offset;
  const double excess = lp.safe_excess(opt.tol.dual_feas);
  const double tol = DualSimplex::kRangeTol * std::max(1.0, std::abs(obj));
  bool below = true;
  const double b = lp.safe_objective(opt.tol.dual_feas, &below) + m.obj_offset;
  std::printf("  on: %s, objective %.12g, excess %.3g (tol %.3g), repairs %lld (fired by hidden charges %lld), safe"
              " objective %.12g below %d\n",
              to_string(st), obj, excess, tol, c1.range_repaired - c0.range_repaired,
              c1.hidden_fired - c0.hidden_fired, b, static_cast<int>(below));
  CHECK(st == LpStatus::Optimal);
  CHECK_NEAR(obj, kLpOpt, 1e-6 * kLpOpt);
  CHECK(excess <= tol);
  CHECK(c1.hidden_fired > c0.hidden_fired);
  CHECK(c1.range_repaired > c0.range_repaired);
  CHECK(!below);
}

// The model as the fuzz's presolve arm solves it (presolve on) and the presolved model without presolve, at the
// defaults with 1 and 4 threads and deterministic with gap 0. Off: 447.85 on both at 1 thread. At the default (on
// since T-0381) unless the environment sets the switch; then with it set to 1.
TEST(safe_hidden_case9892_mip) {
  const HiddenMode on(std::getenv("MILP_SAFE_HIDDEN") != nullptr ? 1 : -1);
  struct Run {
    const char* file;
    bool presolve;
  };
  for (const Run run : {Run{"t0367_case9892.mps", true}, Run{"t0367_pre.mps", false}}) {
    const Model m = read_regression(run.file);
    for (int setting = 0; setting < 3; ++setting) {
      SolverParams p;
      p.presolve = run.presolve;
      p.verbosity = 0;
      p.threads = setting == 1 ? 4 : 1;
      if (setting == 2) {
        p.deterministic = true;
        p.mip_rel_gap = 0.0;
        p.mip_abs_gap = 1e-9;
      }
      p.time_limit = 60.0;
      p.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, p);
      std::printf("  %s, setting %d: %s, objective %.12g (optimum %.12g), bound %.12g\n", run.file, setting,
                  to_string(r.status), r.objective, kMipOpt, r.bound);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, kMipOpt, 1e-6 * kMipOpt);
      CHECK(r.bound <= kMipOpt + 1e-6 * kMipOpt);
    }
  }
}
