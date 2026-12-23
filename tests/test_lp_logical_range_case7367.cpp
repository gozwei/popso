// A row's wrong-sign dual inside the dual tolerance on its infinite side (T-0372): the scaled presolve fuzz's
// lift_round 3000002 #7367 (T-0369), cured by MILP_LP_LOGICAL_RANGE (T-0357) by its rule. Presolve keeps the optimum
// (the reference point crushed into the presolved model leaves 9.4e-4 of room in ly1, checked in rationals); the
// LP of the presolved model (t0372_pre7367_lp.mps: 4 rows, 5 columns) stops at 36.0025310209 for -21.4375222728
// (HiGHS) with r0 (2.5296 c0 + 0.000463 c1 >= -0.0455, no upper side) at its lower side and y = -6.7e-8, of the
// wrong sign inside the dual tolerance (1e-7). The row's activity may rise to 8.8e8 over its columns' bounds, so
// the objective may fall by 59.4 more; the safe bound's Lagrangian charges the row |y| max(1, |activity|), its term
// at the current point, and MILP_SAFE_HIDDEN (finite bounds only) has nothing to charge: the range repair stays
// silent. With MILP_LP_LOGICAL_RANGE the row's term is y times its largest activity, the excess 59.5, and the
// repair is accepted at the optimum after 2 pivots. The LP optimum is the model's: c3 and c4 are integral there.
// The model (t0372_case7367.mps) answers 36.00253102 with presolve at every setting without the switch (the
// presolved model, t0372_pre7367.mps, the same); without presolve the search finds -21.43752227 by itself. At gap 0
// that is so only with MILP_SAFE_CONTOBJ=0: its closing margin, the default since T-0896, finds the optimum there.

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

// MILP_LP_LOGICAL_RANGE set for the scope (-1: the default, no override), then back to the environment. The
// switch is on by default since T-0384: the arm "on" runs at the default, and is skipped when the environment
// sets the switch (the default is then not what this build ships). The arm "off" pins the wrong answer, so it keeps
// MILP_LP_RATIO_DEGEN off as well: at 2 that switch finds the optimum by itself (T-0699). So does MILP_COL_UNIT (on
// since T-0938) for the model with presolve.
struct Logical {
  explicit Logical(int mode) {
    DualSimplex::set_logical_range(mode);
    if (mode == 0) DualSimplex::set_ratio_degen(0), unit.set("MILP_COL_UNIT", "0");
  }
  ~Logical() {
    DualSimplex::set_logical_range(-1);
    DualSimplex::set_ratio_degen(-1);
  }
  milp_test::ScopedEnv unit;
};

// The arms: the default (on since T-0384), then the switch off.
constexpr int kModes[] = {-1, 0};

bool skip_mode(int mode) { return mode < 0 && std::getenv("MILP_LP_LOGICAL_RANGE") != nullptr; }

// The optimum of the model and of the presolved model's LP (HiGHS on both; SCIP and popso without presolve agree
// on the model's), and the answer without the switch.
constexpr double kOpt = -21.4375222728;
constexpr double kOff = 36.0025310209;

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

}  // namespace

// The presolved model's LP in the dual simplex, at the default (on) and with the switch off. Off it stops at 36.0025310209 with the
// repair silent (pinned: this documents the case; another cure may reach the optimum); on, the row's term is taken
// at its implied side and the repair is accepted at the optimum.
TEST(lp_logical_range_case7367_pre_lp) {
  const Model m = read_regression("t0372_pre7367_lp.mps");
  const LpOptions opt;
  for (const int mode : kModes) {
    if (skip_mode(mode)) continue;
    Logical set(mode);
    const int on = mode != 0;
    CHECK(DualSimplex::logical_range_enabled() == (on != 0));
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    lp.set_objective_offset(m.obj_offset);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = lp.solve(opt);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    const double obj = lp.objective() + m.obj_offset;
    const double excess = lp.safe_excess(opt.tol.dual_feas);
    const double tol = DualSimplex::kRangeTol * std::max(1.0, std::abs(obj));
    std::printf("  MILP_LP_LOGICAL_RANGE=%d: %s, objective %.12g (optimum %.12g), excess %.3g (tol %.3g), row terms"
                " at an implied side %lld, repairs %lld\n",
                on, to_string(st), obj, kOpt, excess, tol, c1.logical_terms - c0.logical_terms,
                c1.range_repaired - c0.range_repaired);
    CHECK(st == LpStatus::Optimal);
    if (!on) {
      CHECK_NEAR(obj, kOff, 1e-6 * kOff);
      continue;
    }
    CHECK_NEAR(obj, kOpt, 1e-6 * std::abs(kOpt));
    CHECK(excess <= tol);
    CHECK(c1.logical_terms > c0.logical_terms);
    CHECK(c1.range_repaired > c0.range_repaired);
  }
}

// The model as the fuzz solves it (with presolve and without), the presolved model and its LP without presolve,
// at the three settings: the optimum at the default (the switch on). With it off, the model with presolve and the presolved model
// answer 36.00253102 at settings 1 and 2 (pinned, as above), and at setting 0 (gap 0) the optimum since
// MILP_SAFE_CONTOBJ became the default (T-0896; 36.00253102 with MILP_SAFE_CONTOBJ=0).
TEST(lp_logical_range_case7367_mip) {
  struct Run {
    const char* file;
    bool presolve;
  };
  for (const int mode : kModes) {
    if (skip_mode(mode)) continue;
    Logical set(mode);
    const int on = mode != 0;
    CHECK(DualSimplex::logical_range_enabled() == (on != 0));
    for (const Run run : {Run{"t0372_case7367.mps", true}, Run{"t0372_case7367.mps", false},
                          Run{"t0372_pre7367.mps", false}, Run{"t0372_pre7367_lp.mps", false}}) {
      // The model without presolve: the search finds the optimum without the switch too.
      if (!on && !run.presolve && std::string(run.file) == "t0372_case7367.mps") continue;
      const Model m = read_regression(run.file);
      for (int setting = 0; setting < 3; ++setting) {
        const SolveResult r = solve(m, params(setting, run.presolve));
        std::printf("  MILP_LP_LOGICAL_RANGE=%d %s, presolve %d, setting %d: %s, objective %.12g (optimum %.12g),"
                    " bound %.12g\n",
                    on, run.file, static_cast<int>(run.presolve), setting, to_string(r.status), r.objective, kOpt,
                    r.bound);
        CHECK(r.status == Status::Optimal);
        // At setting 0 (gap 0) MILP_SAFE_CONTOBJ (on by default since T-0896) cures it without the switch too: the
        // node at 36.0025 is no longer closed on an LP value trusted to 1e-6 relative above its safe bound.
        if (!on && !(setting == 0 && DualSimplex::safe_contobj_enabled())) {
          CHECK_NEAR(r.objective, kOff, 1e-6 * kOff);
          continue;
        }
        CHECK_NEAR(r.objective, kOpt, 1e-6 * std::abs(kOpt));
        CHECK(r.bound <= kOpt + 1e-6 * std::abs(kOpt));
      }
    }
  }
}
