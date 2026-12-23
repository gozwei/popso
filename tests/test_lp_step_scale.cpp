// The ratio step behind the safe bound, measured on a scaled column (T-0752, MILP_LP_STEP_FTRAN_SCALE, on by default
// since T-0723).
// The ftran drops entries below an absolute 1e-14. A column that is tiny in every row loses the entry of the basic
// variable that ends its step: no step was recorded, the column was charged by 1, and the safe bound lay past the
// optimum (T-0743). With the switch the safe bound holds; the LP's answer may still miss the optimum (a net, no cure).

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

// MILP_LP_STEP_FTRAN_SCALE (and the relative noise floor) set for the scope, then back to the environment. The ratio
// steps and the hidden charges are set to their defaults with it and the nominal steps and the column scales, which act
// on the same columns, are off, so the tests hold in any run. So is MILP_LP_REFUSED_BOUND (=3 by default): it takes the
// bound away from the LPs whose step is not measured, the ones shown here.
struct StepScale {
  explicit StepScale(int mode, int floor) {
    DualSimplex::set_step_ftran_scale(mode);
    DualSimplex::set_dual_floor(floor);
    DualSimplex::set_ratio_range(2);
    DualSimplex::set_safe_hidden(1);
    DualSimplex::set_ratio_degen(0);
    DualSimplex::set_refused_bound(0);
    DualSimplex::set_col_scale(0);
  }
  ~StepScale() {
    DualSimplex::set_step_ftran_scale(-1);
    DualSimplex::set_dual_floor(-1);
    DualSimplex::set_ratio_range(-1);
    DualSimplex::set_safe_hidden(-1);
    DualSimplex::set_ratio_degen(-1);
    DualSimplex::set_refused_bound(-1);
    DualSimplex::set_col_scale(-1);
  }
};

struct Solved {
  LpStatus status;
  double objective, bound;
  long long cols, found, changed;
};

Solved solve_lp(const Model& m) {
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  lp.set_objective_offset(m.obj_offset);
  const LpOptions opt;
  const DualSimplex::CheckCounts a = DualSimplex::check_counts();
  Solved s;
  s.status = lp.solve(opt);
  s.objective = lp.objective() + m.obj_offset;
  s.bound = lp.safe_objective(opt.tol.dual_feas) + m.obj_offset;
  const DualSimplex::CheckCounts b = DualSimplex::check_counts();
  s.cols = b.step_cols - a.step_cols;
  s.found = b.step_found - a.step_found;
  s.changed = b.step_changed - a.step_changed;
  return s;
}

double tolerance(double opt) { return 1e-6 * std::max(1.0, std::abs(opt)); }
double two(int e) { return std::ldexp(1.0, e); }

}  // namespace

// On by default (read once per process), and the override.
TEST(lp_step_scale_mode) {
  if (std::getenv("MILP_LP_STEP_FTRAN_SCALE") == nullptr) CHECK(DualSimplex::step_ftran_scale_enabled());
  for (const int mode : {1, 0}) {
    DualSimplex::set_step_ftran_scale(mode);
    CHECK_EQ(DualSimplex::step_ftran_scale_enabled(), mode != 0);
  }
  DualSimplex::set_step_ftran_scale(-1);
}

// T-0743's LP with the relative noise floor: without the switch the LP stops at -2.98e-08 with a safe bound to match.
TEST(lp_step_scale_ratio19112) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0752_ratio1_19112.mps");
  const double opt = -0.00146484375;
  Solved s[2];
  for (const int on : {0, 1}) {
    const StepScale sw(on, 1);
    s[on] = solve_lp(m);
    CHECK(s[on].status == LpStatus::Optimal);
  }
  std::printf("  off: LP %.12g, safe bound %.12g; on: LP %.12g, safe bound %.12g (%lld measured, %lld found, %lld"
              " changed)\n",
              s[0].objective, s[0].bound, s[1].objective, s[1].bound, s[1].cols, s[1].found, s[1].changed);
  CHECK_EQ(s[0].cols + s[0].found + s[0].changed, 0);
  CHECK(s[1].bound <= opt + 1e-6);
  if (s[0].bound > opt + 1e-6) CHECK(s[1].found > 0);
  for (const bool presolve : {false, true}) {
    const StepScale sw(1, 1);
    SolverParams p;
    p.presolve = presolve;
    p.verbosity = 0;
    p.threads = 1;
    p.deterministic = true;
    p.time_limit = 60.0;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::NumericalError || r.status == Status::Optimal);
    if (r.status == Status::Optimal) CHECK_NEAR(r.objective, opt, 1e-6);
    CHECK(r.bound <= opt + 1e-6);
  }
}

// x >= 0 at cost -2^-d with entries of 2^-e only: 2^-e x - w <= 1 and w <= 2 in a row of its own (no row bounds x), so x
// goes to 3 * 2^e and the optimum is -14.25 - 3 * 2^(e-d) with z in [-2, 0] at cost 7.125. From e = 47 on the entry of
// the row's logical, which ends the step, is under the ftran's 1e-14. Up and mirrored. With the switch the safe bound is
// never past the optimum, and where the bound without it is, the step was found only so.
TEST(lp_step_scale_tiny_column) {
  int models = 0, past_off = 0, found = 0;
  for (int e = 30; e <= 60; ++e) {
    for (int d = 30; d <= 41; ++d) {
      if (e - d < -10 || e - d > 20) continue;
      for (const double sign : {1.0, -1.0}) {
        ModelBuilder b;
        b.add_col("x", -sign * two(-d), sign > 0.0 ? 0.0 : -kInf, sign > 0.0 ? kInf : 0.0);
        b.add_col("z", 7.125, -2.0, 0.0);
        b.add_col("w", 0.0, -kInf, kInf);
        const Index r0 = b.add_row("r0", -kInf, 1.0), r1 = b.add_row("r1", -kInf, 2.0);
        b.add_coef(r0, 0, sign * two(-e));
        b.add_coef(r0, 2, -1.0);
        b.add_coef(r1, 2, 1.0);
        const Model m = b.build();
        // The step of one pivot (to the row's logical) is a third of the way: the safe bound shows at least that loss.
        const double opt = -14.25 - 3.0 * two(e - d), first = -14.25 - two(e - d);
        Solved s[2];
        for (const int on : {0, 1}) {
          const StepScale sw(on, 0);
          s[on] = solve_lp(m);
          CHECK(s[on].status == LpStatus::Optimal);
        }
        CHECK_EQ(s[0].cols + s[0].found + s[0].changed, 0);
        CHECK(s[1].bound <= first + tolerance(first));
        ++models;
        const bool past = s[0].bound > first + tolerance(first);
        past_off += past;
        found += s[1].found > 0;
        if (past) CHECK(s[1].found + s[1].changed > 0);
        if (s[1].found + s[1].changed == 0) {
          CHECK_EQ(s[0].objective, s[1].objective);
          CHECK_EQ(s[0].bound, s[1].bound);
        }
        if (past && d == 40)
          std::printf("  entry 2^-%d, cost 2^-%d, %s: optimum %.9g; off: LP %.9g, safe bound %.9g; on: LP %.9g, safe"
                      " bound %.9g\n",
                      e, d, sign > 0.0 ? "up" : "down", opt, s[0].objective, s[0].bound, s[1].objective, s[1].bound);
      }
    }
  }
  std::printf("  %d LPs, the safe bound past the first step's loss in %d with the switch off; a step found only with it"
              " in %d\n", models, past_off, found);
  CHECK(past_off > 0);
  CHECK(found > 0);
}
