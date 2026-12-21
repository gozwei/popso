// A column's range by its ratio test (T-0435, MILP_LP_RATIO_RANGE, on by default since T-0550, the logicals' too at =2,
// the default since T-0586; =1 the structurals only, =0 turns it off). The
// dual simplex stops when every |d_j| is inside the dual tolerance (1e-7). A nonbasic column at its only finite bound
// with a reduced cost of the wrong sign inside that tolerance may still move far, and when no row bounds it on the
// infinite side (MILP_LP_IMPLIED_RANGE has nothing), the range repair's measures (move_range, MILP_SAFE_HIDDEN's
// charge) count its distance as 1, so the repair stays silent. With the switch, one ftran and a ratio test give the
// distance to the first basic variable's bound; the repair fires on it and is accepted at the optimum.
// The case is the scaled presolve fuzz's slack 4130002 #5126 (T-0432): its model (t0435_case5126.mps), what the dual
// pass leaves of it (t0435_lp2.mps: 1.7455e-6 y2 - w1 >= -0.2245, y2 >= 0 free of cost, w1 in [0.2245, 4.343] at cost
// -7.43e-6), and both with w1's cost at -0.05 (_cost05). y2's reduced cost is -1.3e-11 (-8.7e-8) and its step 2.36e6.
// The optimum has w1 at its upper bound (b1 = 1 and the other columns 0 in the model): w1's cost times it, exact.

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

// MILP_LP_RATIO_RANGE set for the scope, then back to the environment (on unless it sets 0), so the tests hold in
// any run. The steps act through MILP_SAFE_HIDDEN (on by default), which is set on with it.
struct RatioRange {
  explicit RatioRange(int mode) {
    DualSimplex::set_ratio_range(mode);
    DualSimplex::set_safe_hidden(1);
  }
  ~RatioRange() {
    DualSimplex::set_ratio_range(-1);
    DualSimplex::set_safe_hidden(-1);
  }
};

constexpr double kW1 = 4.342990267659587;  // w1's upper bound
constexpr double kOpt = -7.4315648583307294e-06 * kW1;
constexpr double kOpt05 = -0.05 * kW1;

struct Case {
  const char* lp;   // the pure LP
  const char* mip;  // the model
  double opt;
};
constexpr Case kCases[] = {{"t0435_lp2.mps", "t0435_case5126.mps", kOpt},
                           {"t0435_lp2_cost05.mps", "t0435_case5126_cost05.mps", kOpt05}};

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

struct Solved {
  LpStatus status;
  double objective, excess;
  long long ratio_skipped, ratio_cols, fired, repaired;
};

Solved solve_lp(const Model& m) {
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  lp.set_objective_offset(m.obj_offset);
  const LpOptions opt;
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  Solved s;
  s.status = lp.solve(opt);
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  s.objective = lp.objective() + m.obj_offset;
  s.excess = lp.safe_excess(opt.tol.dual_feas);
  s.ratio_skipped = c1.ratio_skipped - c0.ratio_skipped;
  s.ratio_cols = c1.ratio_cols - c0.ratio_cols;
  s.fired = c1.ratio_fired - c0.ratio_fired;
  s.repaired = c1.ratio_repaired - c0.ratio_repaired;
  std::printf("  %s, objective %.12g, excess %.3g; columns skipped %lld, measured %lld, repairs fired by them %lld,"
              " accepted %lld\n",
              to_string(s.status), s.objective, s.excess, s.ratio_skipped, s.ratio_cols, s.fired, s.repaired);
  return s;
}

}  // namespace

// The default: on, the logicals too (=2), when the environment does not set MILP_LP_RATIO_RANGE (read once per
// process; T-0550, T-0586).
TEST(lp_ratio_range_default_on) {
  if (std::getenv("MILP_LP_RATIO_RANGE") != nullptr) return;
  CHECK(DualSimplex::ratio_range_enabled());
  CHECK(DualSimplex::ratio_range_logicals());
  DualSimplex::set_ratio_range(0);
  CHECK(!DualSimplex::ratio_range_enabled());
  CHECK(!DualSimplex::ratio_range_logicals());
  DualSimplex::set_ratio_range(1);
  CHECK(DualSimplex::ratio_range_enabled());
  CHECK(!DualSimplex::ratio_range_logicals());
  DualSimplex::set_ratio_range(-1);
  CHECK(DualSimplex::ratio_range_enabled());
  CHECK(DualSimplex::ratio_range_logicals());
}

// The pure LPs in the dual simplex. Off (printed; another cure may reach the optimum): y2 stays at 0, -1.6685e-06 and
// -0.0112258. On: one column measured at each check, the repair fired by its step and accepted at the optimum.
TEST(lp_ratio_range_lp2) {
  for (const Case& c : kCases) {
    const Model m = read_regression(c.lp);
    {
      const RatioRange off(0);
      const Solved s = solve_lp(m);
      CHECK_EQ(s.ratio_cols, 0);
      CHECK_EQ(s.fired, 0);
    }
    const RatioRange on(1);
    const Solved s = solve_lp(m);
    CHECK(s.status == LpStatus::Optimal);
    CHECK_NEAR(s.objective, c.opt, 1e-9);
    CHECK(s.excess <= DualSimplex::kRangeTol);
    CHECK(s.ratio_cols > 0);
    CHECK(s.fired > 0);
    CHECK(s.repaired > 0);
  }
}

// The same LPs with y2 replaced by its negative: nonbasic at its upper bound 0, no lower bound, the step down.
TEST(lp_ratio_range_lp2_mirrored) {
  const RatioRange on(1);
  for (const Case& c : kCases) {
    const Model lp2 = read_regression(c.lp);
    ModelBuilder b;
    b.add_row("s0", lp2.row_lb[0], lp2.row_ub[0]);
    for (Index j = 0; j < lp2.num_cols(); ++j) {
      const bool y2 = !is_finite(lp2.col_ub[j]);
      const double s = y2 ? -1.0 : 1.0;
      b.add_col(y2 ? "y2" : "w1", s * lp2.obj[j], y2 ? -kInf : lp2.col_lb[j], y2 ? -lp2.col_lb[j] : lp2.col_ub[j]);
      for (Index k = lp2.A.begin(j); k < lp2.A.end(j); ++k) b.add_coef(0, j, s * lp2.A.value[k]);
    }
    const Solved s = solve_lp(b.build());
    CHECK(s.status == LpStatus::Optimal);
    CHECK_NEAR(s.objective, c.opt, 1e-9);
    CHECK(s.fired > 0);
    CHECK(s.repaired > 0);
  }
}

// No basic variable blocks: z >= 0 (cost -1e-9, inside the dual tolerance) in w - z <= 5 only, a ray. The column is
// measured, the old measure stays, so no repair is fired and the answer is the one without the switch
// (unbounded_verified's matter).
TEST(lp_ratio_range_no_block) {
  ModelBuilder b;
  const Index r = b.add_row("r", -kInf, 5.0);
  b.add_col("z", -1e-9, 0.0, kInf);
  b.add_col("w", 1.0, 0.0, 10.0);
  b.add_coef(r, 0, -1.0);
  b.add_coef(r, 1, 1.0);
  const Model m = b.build();
  Solved s[2];
  for (int k = 0; k < 2; ++k) {
    const RatioRange set(k);
    s[k] = solve_lp(m);
  }
  CHECK(s[1].status == s[0].status);
  CHECK_EQ(s[1].objective, s[0].objective);
  CHECK(s[1].ratio_cols > 0);
  CHECK_EQ(s[1].fired, 0);
}

// A short step: z (cost -1e-9) can rise by 5 until w, basic in z + 100 w - v = 5, is at 0: 5e-9, too little for the
// repair's pricing (1e-7), and the row alone says so: no ftran. (v >= 0 leaves the row no implied bound on z.)
// MILP_LP_RATIO_DEGEN gives such a column a nominal step (T-0699), so it is off here.
TEST(lp_ratio_range_short_step) {
  struct NoNominal {
    NoNominal() { DualSimplex::set_ratio_degen(0); }
    ~NoNominal() { DualSimplex::set_ratio_degen(-1); }
  } const no_nominal;
  ModelBuilder b;
  const Index r = b.add_row("r", 5.0, 5.0);
  b.add_col("z", -1e-9, 0.0, kInf);
  b.add_col("w", 0.0, 0.0, 10.0);
  b.add_col("v", 1.0, 0.0, kInf);
  b.add_coef(r, 0, 1.0);
  b.add_coef(r, 1, 100.0);
  b.add_coef(r, 2, -1.0);
  const Model m = b.build();
  Solved s[2];
  for (int k = 0; k < 2; ++k) {
    const RatioRange set(k);
    s[k] = solve_lp(m);
  }
  CHECK(s[1].status == s[0].status);
  CHECK_EQ(s[1].objective, s[0].objective);
  CHECK_EQ(s[0].ratio_skipped, 0);
  CHECK(s[1].ratio_skipped > 0);
  CHECK_EQ(s[1].ratio_cols, 0);
  CHECK_EQ(s[1].fired, 0);
}

// The pure LPs and the models through the solver, as the CLI and the fuzz solve them (with presolve and without), at
// the three settings, with MILP_LP_LOGICAL_RANGE off and on (T-0384's flip, which goes first).
TEST(lp_ratio_range_solver) {
  const RatioRange on(1);
  for (const int logical : {0, 1}) {
    DualSimplex::set_logical_range(logical);
    for (const Case& c : kCases) {
      for (const char* file : {c.lp, c.mip}) {
        const Model m = read_regression(file);
        for (const bool presolve : {true, false}) {
          for (int setting = 0; setting < 3; ++setting) {
            const SolveResult r = solve(m, params(setting, presolve));
            std::printf("  %s, logical range %d, presolve %d, setting %d: %s, objective %.12g (optimum %.12g), bound"
                        " %.12g\n",
                        file, logical, static_cast<int>(presolve), setting, to_string(r.status), r.objective, c.opt,
                        r.bound);
            CHECK(r.status == Status::Optimal);
            CHECK_NEAR(r.objective, c.opt, 1e-6);
            CHECK(r.bound <= c.opt + 1e-6);
          }
        }
      }
    }
  }
  DualSimplex::set_logical_range(-1);
}

// T-0503: the clean-up measures again on its own optimal basis. Scaled slack 4930003 #3616 (T-0500): its model
// (t0503_case3616.mps) and what presolve leaves of it (t0503_red3616.mps): y2 - y1 <= -0.49547113234582, y2 in
// [0, 921.836] at cost -6.33e-9, y1 >= 0.495471131418 free of cost. The repair fires on y2 (6.33e-9 times 921.8 is
// 5.8e-6 of objective); y2 enters and the row's slack leaves at once, after which y1 has d = -6.33e-9 and a step of
// 921.8 up to y2's bound. Measured only on the starting basis (where y1's d was 0), y1 went unpriced, the clean-up
// stopped and the final measure rejected the repair: 4.48e-8 for -5.79e-6. With the re-measure: one more round.
constexpr double kOpt3616 = -6.332723338886378e-09 * 921.836169474492 + 4.4816598313209756e-08;

TEST(lp_ratio_range_remeasure_lp) {
  const Model m = read_regression("t0503_red3616.mps");
  long long rounds[2] = {0, 0};
  Solved s[2];
  for (int k = 0; k < 2; ++k) {
    const RatioRange set(k);
    const long long r0 = DualSimplex::check_counts().ratio_rounds;
    s[k] = solve_lp(m);
    rounds[k] = DualSimplex::check_counts().ratio_rounds - r0;
  }
  CHECK_EQ(rounds[0], 0);
  CHECK(s[1].status == LpStatus::Optimal);
  CHECK_NEAR(s[1].objective, kOpt3616, 1e-10);
  CHECK(s[1].excess <= DualSimplex::kRangeTol);
  CHECK(rounds[1] > 0);
}

TEST(lp_ratio_range_remeasure_solver) {
  const RatioRange on(1);
  for (const char* file : {"t0503_red3616.mps", "t0503_case3616.mps"}) {
    const Model m = read_regression(file);
    for (const bool presolve : {true, false}) {
      for (int setting = 0; setting < 3; ++setting) {
        const SolveResult r = solve(m, params(setting, presolve));
        std::printf("  %s, presolve %d, setting %d: %s, objective %.12g (optimum %.12g), bound %.12g\n", file,
                    static_cast<int>(presolve), setting, to_string(r.status), r.objective, kOpt3616, r.bound);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, kOpt3616, 1e-8);
        CHECK(r.bound <= kOpt3616 + 1e-8);
      }
    }
  }
}

// T-0550: the default reaches the scaled presolve fuzz's slack 5400001 #7394 (T-0540's pair found it in both arms;
// t0550_case7394.mps, and the model it was scaled from, _ref): -0.00152 y1 - 0.141 b1 + 8.0 w2 <= 0 with y1 >= 0
// unbounded and free of cost, w2 in [0, 1.582] at cost -8.5e-6. Before the flip the CLI answered -1.49853944603e-07
// for -1.34469180478e-05 with presolve at t1 and det1 (right without presolve; _ref is right either way). The optimum
// has w2 at its upper bound: w2's cost times it, exact. At the default (the environment does not set the switch; with
// it set to 0, on) with presolve and without, det1, t4, t1; with the switch off the answers are printed only.
constexpr double kOpt7394 = -8.497860726833459e-06 * 1.5823886128589075;

TEST(lp_ratio_range_default_case7394) {
  const char* env = std::getenv("MILP_LP_RATIO_RANGE");
  const int mode = env != nullptr && std::atof(env) == 0.0 ? 1 : -1;
  for (const int sw : {0, mode}) {
    DualSimplex::set_ratio_range(sw);
    for (const char* file : {"t0550_case7394.mps", "t0550_case7394_ref.mps"}) {
      const Model m = read_regression(file);
      for (const bool presolve : {true, false}) {
        for (int setting = 0; setting < 3; ++setting) {
          const SolveResult r = solve(m, params(setting, presolve));
          std::printf("  %s, switch %d, presolve %d, setting %d: %s, objective %.12g (optimum %.12g), bound %.12g\n",
                      file, sw, static_cast<int>(presolve), setting, to_string(r.status), r.objective, kOpt7394,
                      r.bound);
          if (sw == 0) continue;
          CHECK(r.status == Status::Optimal);
          CHECK_NEAR(r.objective, kOpt7394, 1e-9);
          CHECK(r.bound <= kOpt7394 + 1e-9);
        }
      }
    }
  }
  DualSimplex::set_ratio_range(-1);
}

// T-0568 (MILP_LP_RATIO_RANGE=2): the logicals measured too. Scaled slack 5640001 #8275 (T-0565): its model
// (t0568_case8275.mps) and what presolve leaves of it (t0568_red8275.mps): r0: c1 - 0.204 c2 >= 0, r1: c1 - c0 >=
// -0.059, c0 in [0.059, 373814.85] at cost -7.18e-8, c1 >= 0 free of cost, c2 <= 0.4085 at cost -17.99. The repair
// fires on c0 (its box) and its clean-up stops with r0's logical (lb -inf, ub 0) at its ub with d = +3.6e-8, under the
// pricing's tolerance: moving it down raises c1 and lets c0 rise to its ub, 0.027 of objective. At 1 (the default from
// T-0550 to T-0586) the logical is measured by 1 and the repair is accepted at -7.3479 (every release since v0.10.2);
// at 2 (the default since T-0586) its step is measured, the clean-up goes on one round and ends at the optimum, c0 and
// c2 at their upper bounds.
namespace {

constexpr double kOpt8275 = -17.98650115679021 * 0.40852489167573014 - 7.181629752300721e-08 * 373814.8491934844;

struct LogicalCounts {
  long long checks, steps, repairs, repaired;
};

LogicalCounts logical_counts() {
  const DualSimplex::CheckCounts c = DualSimplex::check_counts();
  return {c.ratio_logical_checks, c.ratio_logical_steps, c.ratio_logical_repairs, c.ratio_logical_repaired};
}

// The LP with r0 mirrored (-c1 + 0.204 c2 <= 0): the logical (lb 0, ub inf) at its lb, its step up.
Model mirrored_8275() {
  const Model red = read_regression("t0568_red8275.mps");
  ModelBuilder b;
  b.add_row("r0", -red.row_ub[0], -red.row_lb[0]);
  b.add_row("r1", red.row_lb[1], red.row_ub[1]);
  for (Index j = 0; j < red.num_cols(); ++j) {
    b.add_col(red.col_names[j], red.obj[j], red.col_lb[j], red.col_ub[j]);
    for (Index k = red.A.begin(j); k < red.A.end(j); ++k)
      b.add_coef(red.A.index[k], j, red.A.index[k] == 0 ? -red.A.value[k] : red.A.value[k]);
  }
  return b.build();
}

}  // namespace

// The switch's values: 2 measures the logicals, 1 does not, and the default does (read once per process; T-0586).
TEST(lp_ratio_range_logicals_mode) {
  DualSimplex::set_ratio_range(2);
  CHECK(DualSimplex::ratio_range_enabled());
  CHECK(DualSimplex::ratio_range_logicals());
  DualSimplex::set_ratio_range(1);
  CHECK(DualSimplex::ratio_range_enabled());
  CHECK(!DualSimplex::ratio_range_logicals());
  DualSimplex::set_ratio_range(0);
  CHECK(!DualSimplex::ratio_range_logicals());
  DualSimplex::set_ratio_range(-1);
  const char* e = std::getenv("MILP_LP_RATIO_RANGE");
  CHECK(DualSimplex::ratio_range_logicals() == (e == nullptr || std::atof(e) >= 2.0));
}

// The presolved LP and its mirror in the dual simplex. At 1 (printed: another cure may reach the optimum) no logical
// is measured; at 2 a logical's step is found and the repair it takes part in is accepted at the optimum.
TEST(lp_ratio_range_logical_lp) {
  for (const bool mirror : {false, true}) {
    const Model m = mirror ? mirrored_8275() : read_regression("t0568_red8275.mps");
    LogicalCounts d[3] = {};
    Solved s[3];
    for (int k = 1; k <= 2; ++k) {
      const RatioRange set(k);
      const LogicalCounts c0 = logical_counts();
      std::printf("  mirror %d, MILP_LP_RATIO_RANGE=%d:", static_cast<int>(mirror), k);
      s[k] = solve_lp(m);
      const LogicalCounts c1 = logical_counts();
      d[k] = {c1.checks - c0.checks, c1.steps - c0.steps, c1.repairs - c0.repairs, c1.repaired - c0.repaired};
      std::printf("    logicals: %lld checks, %lld steps, %lld repairs, %lld accepted\n", d[k].checks, d[k].steps,
                  d[k].repairs, d[k].repaired);
    }
    CHECK_EQ(d[1].checks, 0);
    CHECK_EQ(d[1].repairs, 0);
    CHECK(s[2].status == LpStatus::Optimal);
    CHECK_NEAR(s[2].objective, kOpt8275, 1e-9);
    CHECK(s[2].excess <= DualSimplex::kRangeTol);
    CHECK(d[2].steps > 0);
    CHECK(d[2].repaired > 0);
  }
}

// The model and its presolved LP through the solver, with presolve and without, at the three settings.
TEST(lp_ratio_range_logical_solver) {
  const RatioRange on(2);
  for (const char* file : {"t0568_red8275.mps", "t0568_case8275.mps"}) {
    const Model m = read_regression(file);
    for (const bool presolve : {true, false}) {
      for (int setting = 0; setting < 3; ++setting) {
        const SolveResult r = solve(m, params(setting, presolve));
        std::printf("  %s, presolve %d, setting %d: %s, objective %.12g (optimum %.12g), bound %.12g\n", file,
                    static_cast<int>(presolve), setting, to_string(r.status), r.objective, kOpt8275, r.bound);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, kOpt8275, 1e-8);
        CHECK(r.bound <= kOpt8275 + 1e-8);
      }
    }
  }
}

// T-0586: the default reaches #8275 (the model and its presolved LP), with presolve and without, det1, t4, t1. At the
// default the environment does not set the switch; where it sets a value below 2, the test sets 2. At 1 (T-0550's
// default, the program before the flip) the answers are printed only (-7.347933447 with presolve).
TEST(lp_ratio_range_default_case8275) {
  const char* env = std::getenv("MILP_LP_RATIO_RANGE");
  const int mode = env != nullptr && std::atof(env) < 2.0 ? 2 : -1;
  for (const int sw : {1, mode}) {
    DualSimplex::set_ratio_range(sw);
    for (const char* file : {"t0568_case8275.mps", "t0568_red8275.mps"}) {
      const Model m = read_regression(file);
      for (const bool presolve : {true, false}) {
        for (int setting = 0; setting < 3; ++setting) {
          const SolveResult r = solve(m, params(setting, presolve));
          std::printf("  %s, switch %d, presolve %d, setting %d: %s, objective %.12g (optimum %.12g), bound %.12g\n",
                      file, sw, static_cast<int>(presolve), setting, to_string(r.status), r.objective, kOpt8275,
                      r.bound);
          if (sw == 1) continue;
          CHECK(r.status == Status::Optimal);
          CHECK_NEAR(r.objective, kOpt8275, 1e-8);
          CHECK(r.bound <= kOpt8275 + 1e-8);
        }
      }
    }
  }
  DualSimplex::set_ratio_range(-1);
}
