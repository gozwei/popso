// The noise floor of a reduced cost relative to its own terms (T-0697, MILP_LP_DUAL_FLOOR_REL, on by default since
// T-0723).
// A nonbasic column whose reduced cost has the wrong sign inside the dual tolerance is left to the range repair, the
// ratio steps and the safe bound's hidden charge, which all called it noise below about 1e-13, an absolute floor. With
// a long step or a long box such a column is worth more than the objective's tolerance (T-0694's mechanism M1: 29 of
// the 55 wrong answers of T-0693's family "ratio" at default settings). With the switch the floor is the error that the
// reduced cost can have at its basis (DualSimplex::measure_noise).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// MILP_LP_DUAL_FLOOR_REL set for the scope, then back to the environment. The ratio steps and the hidden charges are
// set to their defaults with it, so the tests hold in any run. So is MILP_LP_REFUSED_BOUND, 3, but for the arms without
// the floor: 3 makes the floor's measure for its own use (counted here) and takes the bound away where they expect one.
struct DualFloor {
  explicit DualFloor(int mode) {
    DualSimplex::set_dual_floor(mode);
    DualSimplex::set_ratio_range(2);
    DualSimplex::set_safe_hidden(1);
    DualSimplex::set_refused_bound(mode > 0 ? 3 : 2);
  }
  ~DualFloor() {
    DualSimplex::set_dual_floor(-1);
    DualSimplex::set_ratio_range(-1);
    DualSimplex::set_safe_hidden(-1);
    DualSimplex::set_refused_bound(-1);
  }
};

Model read_regression(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

struct Counts {
  long long measures, cols, steps, charges, repairs, repaired, skipped;
  bool acted() const { return cols > 0 || steps > 0 || charges > 0; }
};

Counts counts() {
  const DualSimplex::CheckCounts c = DualSimplex::check_counts();
  return {c.floor_measures, c.floor_cols,     c.floor_steps,  c.floor_charges,
          c.floor_repairs,  c.floor_repaired, c.floor_skipped};
}

Counts since(const Counts& a) {
  const Counts b = counts();
  return {b.measures - a.measures, b.cols - a.cols,         b.steps - a.steps,    b.charges - a.charges,
          b.repairs - a.repairs,   b.repaired - a.repaired, b.skipped - a.skipped};
}

struct Solved {
  LpStatus status;
  double objective, excess;
  Counts c;
};

Solved solve_lp(const Model& m) {
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  lp.set_objective_offset(m.obj_offset);
  const LpOptions opt;
  const Counts c0 = counts();
  Solved s;
  s.status = lp.solve(opt);
  s.objective = lp.objective() + m.obj_offset;
  s.excess = lp.safe_excess(opt.tol.dual_feas);
  s.c = since(c0);
  return s;
}

SolverParams params(bool presolve) {
  SolverParams p;
  p.presolve = presolve;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 1e-9;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

double tolerance(double opt) { return 1e-6 * std::max(1.0, std::abs(opt)); }

struct Tally {
  int models = 0, wrong_off = 0, acted = 0;
};

// The model in the dual simplex and through the solver with presolve and without: with the switch right everywhere;
// without it nothing is counted, and the wrong answers are tallied only (another cure may reach the optimum).
// rounding: what the objective's own terms lose by cancellation. with_presolve false: the solver without presolve only.
void check_model(const Model& m, double opt, const std::string& name, Tally* t, double rounding = 0.0,
                 bool with_presolve = true) {
  const double tol = tolerance(opt) + rounding;
  double off_lp, off[2] = {opt, opt};
  {
    const DualFloor sw(0);
    const Counts c0 = counts();
    off_lp = solve_lp(m).objective;
    for (int pre = 0; pre <= with_presolve; ++pre) off[pre] = solve(m, params(pre != 0)).objective;
    const Counts d = since(c0);
    CHECK_EQ(d.measures, 0);
    CHECK(!d.acted());
    CHECK_EQ(d.repairs + d.skipped, 0);
  }
  const DualFloor sw(1);
  const Counts c0 = counts();
  const Solved s = solve_lp(m);
  CHECK(s.status == LpStatus::Optimal);
  CHECK_NEAR(s.objective, opt, tol);
  CHECK(s.excess <= 2.0 * tol);
  bool right = s.status == LpStatus::Optimal && std::abs(s.objective - opt) <= tol;
  double on[2] = {opt, opt};
  for (int pre = 0; pre <= with_presolve; ++pre) {
    const SolveResult r = solve(m, params(pre != 0));
    on[pre] = r.objective;
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, opt, tol);
    CHECK(r.bound <= opt + tol);
    right = right && r.status == Status::Optimal && std::abs(r.objective - opt) <= tol;
  }
  const Counts d = since(c0);
  const auto wrong = [&](double v) { return !(std::abs(v - opt) <= tol); };
  const bool wrong_off = wrong(off_lp) || wrong(off[0]) || wrong(off[1]);
  ++t->models;
  t->wrong_off += wrong_off;
  t->acted += d.acted();
  if (wrong_off && right) CHECK(d.acted());  // a cure that the counters do not show
  if (wrong_off || !right)
    std::printf("  %s: optimum %.12g; off: LP %.12g, no presolve %.12g, presolve %.12g; on: %s,"
                " LP %.12g, no presolve %.12g, presolve %.12g (%lld entered, %lld steps, %lld charged, %lld repairs,"
                " %lld accepted)\n",
                name.c_str(), opt, off_lp, off[0], off[1], right ? "right" : "WRONG", s.objective, on[0], on[1],
                d.cols, d.steps, d.charges, d.repairs, d.repaired);
}

double two(int e) { return std::ldexp(1.0, e); }

}  // namespace

// On by default (read once per process), and the override.
TEST(lp_dual_floor_mode) {
  if (std::getenv("MILP_LP_DUAL_FLOOR_REL") == nullptr) CHECK(DualSimplex::dual_floor_enabled());
  DualSimplex::set_dual_floor(1);
  CHECK(DualSimplex::dual_floor_enabled());
  DualSimplex::set_dual_floor(0);
  CHECK(!DualSimplex::dual_floor_enabled());
  DualSimplex::set_dual_floor(-1);
}

// A column x >= 0 whose reduced cost is -2^-k with a step of 2^s, k from 30 to 45 and s from 23 to 50, next to z in
// [-2, 0] at cost 7.125: optimum -14.25 - 2^(s-k), at least 2^-12 of it x's. Five forms of the step and the cost:
// 0: x's own box. 1: a row x <= 2^s. 2: through a free column w, x + 1 (or 2) <= w, w <= 2^s in two rows (no row bounds
// x: the ratio step). 3: as 2, the reduced cost by cancellation, x at cost 64 with x = 3v and v at -192 - 3 * 2^-k: the
// dual 64 + 2^-k carries a rounding of up to 2^-47 of its own, and the old floor is 6.5e-12; the objective's two terms
// of 64 * 2^s cancel, so it is compared up to their rounding. 4: as 2, mirrored (x <= 0).
// Form 3 with presolve only up to k = 40: below 1e-14 of its two terms presolve makes the cancelled cost 0 itself.
// Form 3 at a step of 2^47: the objective's two terms are 2^53, so the LP's own value is off by up to 0.25 of them, and the
// safe bound, which is right, does not confirm it. MILP_FIXED_LP_SAFE alone ends such an LP NUMERIC; the point's error-free
// objective confirms it (MILP_FIXED_LP_POINT, on with it since T-0723). Before, OPTIMAL with a bound past the optimum (-142
// for -142.25, k = 40).
// (A step of zero in the basis at hand, as with x <= w and w nonbasic, is another mechanism: T-0694's M4.)
TEST(lp_dual_floor_long_step) {
  Tally t;
  int acted[5] = {0, 0, 0, 0, 0};
  for (int k = 30; k <= 45; ++k) {
    for (int s = 23; s <= 50; s += 3) {
      if (s - k < -12 || s - k > 10) continue;
      for (int form = 0; form < 5; ++form) {
        const double sign = form == 4 ? -1.0 : 1.0, c = form == 3 ? 64.0 : -two(-k);
        ModelBuilder b;
        const double len = form == 0 ? two(s) : kInf;
        const double gap = s % 2 == 0 ? 1.0 : 2.0;  // 2^s - gap is a multiple of 3: v is an integer, no rounding
        b.add_col("x", sign * c, sign > 0.0 ? 0.0 : -len, sign > 0.0 ? len : 0.0);
        b.add_col("z", 7.125, -2.0, 0.0);
        const Index r0 = b.add_row("r0", -kInf, form < 2 ? two(s) : -gap);
        b.add_coef(r0, 0, sign);
        if (form >= 2) {
          const Index r1 = b.add_row("r1", -kInf, two(s));
          b.add_col("w", 0.0, -kInf, kInf);
          b.add_coef(r0, 2, -1.0);
          b.add_coef(r1, 2, 1.0);
        }
        if (form == 3) {
          const Index r2 = b.add_row("r2", 0.0, 0.0);
          b.add_col("v", -192.0 - 3.0 * two(-k), -kInf, kInf);
          b.add_coef(r2, 0, 1.0);
          b.add_coef(r2, 3, -3.0);
        }
        char name[64];
        std::snprintf(name, sizeof name, "cost 2^-%d, step 2^%d, form %d", k, s, form);
        const int before = t.acted;
        const double x = form < 2 ? two(s) : two(s) - gap;
        check_model(b.build(), -14.25 - x * two(-k), name, &t, form == 3 ? 64.0 * x * two(-51) : 0.0,
                    form != 3 || k <= 40);
        acted[form] += t.acted - before;
      }
    }
  }
  std::printf("  %d models, %d wrong with the switch off, the new floor acted in %d (by form %d %d %d %d %d)\n",
              t.models, t.wrong_off, t.acted, acted[0], acted[1], acted[2], acted[3], acted[4]);
  CHECK(t.models > 500);
  for (const int a : acted) CHECK(a > 0);
}

// A small optimum beside a long box (T-0694's analyst: a long box is enough). T-0693's #10516: the optimum's values are
// at most 1152 and the entries from 2^-18 to 2^6, but X1 (cost -2^-43.4) has a box of 2^32.6. The repair prices X3
// (-3.7e-9) and reaches -14.25, where X1's reduced cost times its box, 5.5e-4, is above the tolerance: rejected, and
// -14.2476 was printed. The case itself, and X1's cost at 2^-40 to 2^-45 with a box of 2^26 to 2^40. X1 stops at 1152
// (R1 and X0 = -2), or goes on with X3 at 2^14 per unit of X3, which costs 2^-28: worth it from 2^-42 on.
TEST(lp_dual_floor_small_optimum_long_box) {
  Tally t;
  const Model base = read_regression("t0697_case10516.mps");
  check_model(base, -14.250000000098225, "#10516", &t);
  for (int k = 40; k <= 45; ++k) {
    for (int s = 26; s <= 40; s += 2) {
      if (s - k < -14 || s - k > 0) continue;
      Model m = base;
      m.obj[1] = -two(-k);
      m.col_ub[1] = two(s);
      const double far = std::min(two(s), 1152.0 + 786432.0 * two(14)), x1 = k < 42 ? far : 1152.0;
      char name[64];
      std::snprintf(name, sizeof name, "X1 at cost 2^-%d, box 2^%d", k, s);
      check_model(m, -14.25 - x1 * two(-k) + (x1 - 1152.0) * two(-42), name, &t);
    }
  }
  std::printf("  %d models, %d wrong with the switch off, the new floor acted in %d\n", t.models, t.wrong_off, t.acted);
  CHECK(t.acted > 0);
}

// T-0694's cases 2 and 3 (its exact optima). Case 2: the repair gave up with no variable to enter at an excess of
// 1.8e-4 and -0.000305165723 was printed; case 3: -7.000000001, the repair's clean-up without X3.
TEST(lp_dual_floor_cases) {
  Tally t;
  check_model(read_regression("t0697_case154.mps"), -0.0005111694267774941, "case 2 (#154)", &t);
  check_model(read_regression("t0697_case314.mps"), -7.000011424232752, "case 3 (#314)", &t);
  CHECK_EQ(t.acted, 2);
}

// The five smallest of the 29 models of T-0693's family "ratio" (seed 1) that the new floor cures at default settings
// (T-0697, T-0717), with their exact optima.
TEST(lp_dual_floor_ratio_smallest) {
  const struct {
    const char* file;
    double opt;
  } cases[] = {{"t0717_ratio2675.mps", -8.500022888183594},
               {"t0717_ratio9597.mps", -87.0003662109375},
               {"t0717_ratio13879.mps", -46.25054931640625},
               {"t0717_ratio14039.mps", -177.759765625},
               {"t0717_ratio11359.mps", -140.005859375}};
  Tally t;
  for (const auto& c : cases) check_model(read_regression(c.file), c.opt, c.file, &t);
  CHECK_EQ(t.acted, 5);
}

// A repair started by the new floor and rejected is not tried again while the excess is the same: at each node of a
// tree the same column has the same excess (t0430_near_parallel436 with T-0694's prototype: 20000 nodes for 8). Here
// the rejection is the solve's iteration limit, reached by the solve itself. x in [0, 2^44] at cost -2^-45 (excess
// 0.5), z as above, u in [0, 5] at cost 1.
TEST(lp_dual_floor_same_excess_once) {
  const DualFloor sw(1);
  ModelBuilder b;
  const Index r0 = b.add_row("r0", -kInf, two(44));
  b.add_col("x", -two(-45), 0.0, two(44));
  b.add_col("z", 7.125, -2.0, 0.0);
  b.add_col("u", 1.0, 0.0, 5.0);
  for (Index j = 0; j < 3; ++j) b.add_coef(r0, j, 1.0);
  const Model m = b.build();
  LpOptions opt;
  {
    const DualFloor off(0);
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    CHECK(lp.solve(opt) == LpStatus::Optimal);
    opt.iteration_limit = lp.iterations() + 1;  // what the solve needs (it stops at the limit), no clean-up
  }
  DualSimplex::set_dual_floor(1);
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  const auto solve_once = [&](const LpOptions& o) {
    const Counts c0 = counts();
    CHECK(lp.solve(o) == LpStatus::Optimal);
    return since(c0);
  };
  Counts d = solve_once(opt);
  CHECK_EQ(d.repairs, 1);
  CHECK_EQ(d.repaired, 0);
  CHECK_EQ(d.skipped, 0);
  CHECK_NEAR(lp.objective(), -14.25, 1e-9);
  CHECK(lp.safe_objective(opt.tol.dual_feas) <= -14.75 + 1e-6);  // rejected: the safe bound, not the LP value
  for (const double ub : {4.0, 3.0}) {  // another LP by its bounds, the same excess
    lp.set_col_bounds(2, 0.0, ub);
    d = solve_once(opt);
    CHECK_EQ(d.repairs, 0);
    CHECK_EQ(d.skipped, 1);
    CHECK(lp.safe_objective(opt.tol.dual_feas) <= -14.75 + 1e-6);
  }
  lp.set_col_bounds(0, 0.0, two(43));  // half the excess: tried, and with the iterations it needs accepted
  d = solve_once(LpOptions());
  CHECK_EQ(d.repairs, 1);
  CHECK_EQ(d.repaired, 1);
  CHECK_EQ(d.skipped, 0);
  CHECK_NEAR(lp.objective(), -14.5, 1e-6);
  // Loaded again, the first's excess: nothing is remembered (u's bound differs, so range_signature does not know it).
  lp.load(m.A, m.obj, m.col_lb, {two(44), 0.0, 2.0}, m.row_lb, m.row_ub);
  d = solve_once(LpOptions());
  CHECK_EQ(d.repaired, 1);
  CHECK_NEAR(lp.objective(), -14.75, 1e-6);
}

// The hidden charge of the safe bound alone, on a column and on a row's logical, plain and strict (set_safe_strict). The
// LP is left at a basis that is optimal within the tolerance only (no repair: the hidden charges off in the solve) and
// its safe bound taken with the new floor. Beside z at -14.25:
// column: x >= 2^40 at cost -2^-k, up to 2^41 by x <= w, w <= 2^41 in two rows;
// row: x free at cost 2^-k, basic at the side -2^40 of r0 (x <= -2^40, its logical nonbasic), down to -2^41 by r1. No
// column can be charged there: x is basic, and z's reduced cost has the right sign.
// The LP value is -14.25 - 2^(40-k), the optimum -14.25 - 2^(41-k). k = 44 is below the old floor: without the switch
// the bound is the LP value, too high by 2^-4, strict or not; with it the bound is the optimum or less, finite in the
// strict form too, and counted. k = 40 is above the old floor: the strict bound is -inf with and without the switch.
TEST(lp_dual_floor_hidden_charge) {
  for (const bool row : {false, true}) {
    for (const int k : {44, 40}) {
      ModelBuilder b;
      b.add_col("x", row ? two(-k) : -two(-k), row ? -kInf : two(40), kInf);
      b.add_col("z", 7.125, -2.0, 0.0);
      if (row) {
        b.add_coef(b.add_row("r0", -kInf, -two(40)), 0, 1.0);
        b.add_coef(b.add_row("r1", -two(41), kInf), 0, 1.0);
      } else {
        const Index r0 = b.add_row("r0", -kInf, 0.0), r1 = b.add_row("r1", -kInf, two(41));
        b.add_col("w", 0.0, -kInf, kInf);
        b.add_coef(r0, 0, 1.0);
        b.add_coef(r0, 2, -1.0);
        b.add_coef(r1, 2, 1.0);
      }
      const Model m = b.build();
      const double value = -14.25 - two(40 - k), opt = -14.25 - two(41 - k);
      const LpOptions o;
      DualSimplex lp;
      lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
      if (row) lp.set_basis(Basis{{VarStatus::Basic, VarStatus::AtLower, VarStatus::AtUpper, VarStatus::Basic}});
      const DualFloor sw(0);
      DualSimplex::set_safe_hidden(0);
      REQUIRE(lp.solve(o) == LpStatus::Optimal);
      CHECK_NEAR(lp.objective(), value, 1e-9);
      DualSimplex::set_safe_hidden(1);
      for (const bool strict : {false, true}) {
        lp.set_safe_strict(strict);
        double bound[2];
        Counts d[2];
        for (const int on : {0, 1}) {
          DualSimplex::set_dual_floor(on);
          const Counts c0 = counts();
          bound[on] = lp.safe_objective(o.tol.dual_feas);
          d[on] = since(c0);
        }
        CHECK_EQ(d[0].charges + d[0].measures, 0);
        if (k == 40) {
          if (strict) CHECK(bound[0] == -kInf && bound[1] == -kInf);
          if (!strict) CHECK(bound[0] <= opt + 1e-9 && bound[1] == bound[0]);
          CHECK_EQ(d[1].charges, 0);
        } else {
          CHECK_NEAR(bound[0], value, 1e-9);
          CHECK_NEAR(bound[1], opt, 1e-9);
          CHECK(d[1].charges > 0);  // once per evaluation: the plain one, then the error-free one
        }
        std::printf("  %s, cost 2^-%d, %s: LP value %.12g, optimum %.12g, safe bound %.12g off, %.12g on\n",
                    row ? "row" : "column", k, strict ? "strict" : "plain", value, opt, bound[0], bound[1]);
      }
    }
  }
}

// Models with a product: their LPs' safe bounds are strict. min p q with p + q >= 1, p in [-1, 2], q in [-1, 3] is -3;
// beside it z at -14.25 and x >= 2^s at cost -2^-k. Short: x - u <= 2^s + 1, u >= 0 at cost 1, so x gains nothing that
// counts (2^-k) and the objective is -17.25 - 2^(s-k). The bound was -inf at each node (OPTIMAL at one node without the
// switch, a limit with it). Long: x <= w, w <= 2^(s+2), so x gains 3 * 2^(s-k), which the LP loses without the switch.
TEST(lp_dual_floor_bilinear) {
  int models = 0, wrong_off = 0, charged = 0, acted = 0;
  for (int k = 44; k <= 46; ++k) {
    for (int s = 24; s <= 44; s += 4) {
      for (const bool far : {false, true}) {
        if (s - k < -22) continue;
        char text[640];
        std::snprintf(text, sizeof text,
                      "min\n obj: - %.17g x + 7.125 z + u + [ 2 p * q ] / 2\nst\n r: x - %s <= %.17g\n"
                      " t: w <= %.17g\n s: p + q >= 1\nbounds\n x >= %.17g\n -2 <= z <= 0\n u >= 0\n w free\n"
                      " -1 <= p <= 2\n -1 <= q <= 3\nend\n",
                      two(-k), far ? "w" : "u", far ? 0.0 : two(s) + 1.0, two(s + 2), two(s));
        const double opt = -17.25 - two((far ? s + 2 : s) - k), tol = tolerance(opt);
        const Model m = read_lp_string(text);
        for (const bool pre : {false, true}) {
          SolveResult r[2];
          Counts d[2];
          for (const int on : {0, 1}) {
            const DualFloor sw(on);
            SolverParams p = params(pre);
            p.node_limit = 2000;
            const Counts c0 = counts();
            r[on] = solve(m, p);
            d[on] = since(c0);
          }
          CHECK(!d[0].acted());
          CHECK_EQ(d[0].measures, 0);
          CHECK(r[1].status == Status::Optimal);
          CHECK_NEAR(r[1].objective, opt, tol);
          CHECK(r[1].bound <= opt + tol);
          CHECK(r[1].stats.nodes <= r[0].stats.nodes);
          const bool wrong = !(std::abs(r[0].objective - opt) <= tol);
          if (!far) CHECK(!wrong && r[0].status == Status::Optimal);
          ++models;
          wrong_off += wrong;
          charged += d[1].charges > 0;
          acted += d[1].acted();
          if (wrong) CHECK(d[1].acted());
        }
      }
    }
  }
  std::printf("  %d solves, %d wrong with the switch off; with it the new floor acted in %d, with a charge in %d\n", models,
              wrong_off, acted, charged);
  CHECK(charged > 0);
}

// The two models on which T-0694's prototype (a floor of 1e-13 of the column's own terms) took hundreds of nodes more:
// the noise measured at their bases leaves nothing to price, so the search is the one without the switch.
TEST(lp_dual_floor_watched_models) {
  for (const char* name : {"t0430_near_parallel436.mps", "t0529_near_parallel10011.mps"}) {
    const Model m = read_regression(name);
    SolveResult r[2];
    for (const int on : {0, 1}) {
      const DualFloor sw(on);
      SolverParams p = params(true);
      p.node_limit = 2000;
      r[on] = solve(m, p);
    }
    CHECK(r[0].status == r[1].status);
    CHECK_EQ(r[0].objective, r[1].objective);
    CHECK_EQ(r[0].bound, r[1].bound);
    CHECK(r[1].stats.nodes <= 2 * r[0].stats.nodes);
    std::printf("  %s: %lld nodes off, %lld on, objective %.12g\n", name, static_cast<long long>(r[0].stats.nodes),
                static_cast<long long>(r[1].stats.nodes), r[1].objective);
  }
}
