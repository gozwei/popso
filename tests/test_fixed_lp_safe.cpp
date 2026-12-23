// MILP_FIXED_LP_SAFE (T-0698, T-0694's mechanism M3; on by default since T-0723): a node with every integer fixed, and so
// every pure LP whose first optimum its duals do not prove, is closed by its last re-solve only where that LP's safe
// bound proves the point: the bound reaches the cutoff, or the point's objective within what OPTIMAL claims. Else the
// point is kept, the node's bound stays open at the safe bound, and the answer is NUMERIC.
// t0698_ratio*.mps: T-0693's ratio family (seed 0, #154 and #275; seed 1, #4999), pure LPs whose dual simplex stops
// above the optimum. Off, OPTIMAL at the wrong value. The switch does not repair the LP, it takes the claim away.
// (The other switches of the flip, MILP_LP_DUAL_FLOOR_REL above all, repair some of these LPs: both outcomes are tested.)
// At 2 (T-0848; the default) the same proof is asked where such a node is closed on its LP's repaired point.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"
#include "col_scale.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Run {
  SolveResult r;
  long long leaves = 0, second = 0, refused = 0, repaired = 0, repaired_open = 0, point = 0, refined = 0;
};

// The LP switches MILP_FIXED_LP_SAFE=2 is for (T-0723's group), for the scope; then back to the environment.
struct LpGroup {
  LpGroup() {
    DualSimplex::set_dual_floor(1);
    DualSimplex::set_ratio_degen(2);
    DualSimplex::set_step_ftran_scale(1);
    DualSimplex::set_refused_bound(3);
  }
  ~LpGroup() {
    DualSimplex::set_dual_floor(-1);
    DualSimplex::set_ratio_degen(-1);
    DualSimplex::set_step_ftran_scale(-1);
    DualSimplex::set_refused_bound(-1);
  }
  LpGroup(const LpGroup&) = delete;
  LpGroup& operator=(const LpGroup&) = delete;
};

// One deterministic solve with MILP_FIXED_LP_SAFE at v and MILP_FIXED_LP_POINT at pt (both read when a search starts),
// with its counts. gap: the relative gap (below 0: the default).
Run run(const Model& m, const char* v, bool presolve, int threads, double gap = -1.0, const char* pt = "0") {
  SolverParams p;
  if (gap >= 0.0) p.mip_rel_gap = gap;
  p.presolve = presolve;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = true;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  const milp_test::ScopedEnv env("MILP_FIXED_LP_SAFE", v), env_point("MILP_FIXED_LP_POINT", pt);
  const FixedLpSafeCounts c0 = fixed_lp_safe_counts();
  Run out;
  out.r = solve(m, p);
  const FixedLpSafeCounts c1 = fixed_lp_safe_counts();
  out.leaves = c1.leaves - c0.leaves;
  out.second = c1.second - c0.second;
  out.refused = c1.refused - c0.refused;
  out.repaired = c1.repaired - c0.repaired;
  out.repaired_open = c1.repaired_open - c0.repaired_open;
  out.point = c1.point - c0.point;
  out.refined = c1.refined - c0.refined;
  std::printf("  MILP_FIXED_LP_SAFE=%s, _POINT=%s, presolve %d, %d threads (det): %s, objective %.10g, bound %.10g, %lld "
              "nodes, work %lld; judged %lld, by a later LP %lld, given up %lld, by the point %lld, refined duals %lld; "
              "repaired points %lld, not closed on %lld\n",
              v, pt, presolve ? 1 : 0, threads, to_string(out.r.status), out.r.objective, out.r.bound,
              static_cast<long long>(out.r.stats.nodes), static_cast<long long>(out.r.stats.work), out.leaves, out.second,
              out.refused, out.point, out.refined, out.repaired, out.repaired_open);
  return out;
}

Model regression(const char* name) { return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name); }

// The same answer by the same path (the work count does not see the safe bound itself, only LPs solved because of it).
void check_same(const Run& a, const Run& b) {
  CHECK(a.r.status == b.r.status);
  CHECK(a.r.objective == b.r.objective);
  CHECK(a.r.bound == b.r.bound);
  CHECK(a.r.stats.nodes == b.r.stats.nodes);
  CHECK(a.r.stats.lp_iterations == b.r.stats.lp_iterations);
  CHECK(a.r.stats.work == b.r.stats.work);
}

}  // namespace

// 2 by default (read when a search starts).
TEST(fixed_lp_safe_mode) {
  if (std::getenv("MILP_FIXED_LP_SAFE") == nullptr) CHECK_EQ(fixed_lp_safe_level(), 2);
  for (const char* v : {"0", "1", "2"}) {
    const milp_test::ScopedEnv env("MILP_FIXED_LP_SAFE", v);
    CHECK_EQ(fixed_lp_safe_level(), v[0] - '0');
    CHECK_EQ(fixed_lp_safe_enabled(), v[0] != '0');
  }
}

// T-0694's case 2: the optimum is -0.000511169 (rational arithmetic), the LP stops at -0.000305166 and proves
// -0.00048827. (That safe bound lies above the optimum: it charges infinite sides by an estimate, see
// fixed_lp_safe_enabled. So the test asks for a bound well below the point, not for one below the optimum.)
TEST(fixed_lp_safe_case2) {
  const Model m = regression("t0698_ratio154.mps");
  for (const int threads : {1, 2}) {
    for (const bool presolve : {true, false}) {
      const Run off = run(m, "0", presolve, threads);
      CHECK(off.leaves == 0 && off.refused == 0);
      const Run on = run(m, "1", presolve, threads);
      REQUIRE(on.r.has_solution);
      // Repaired in the LP one day (T-0697), it may be OPTIMAL, but then at the optimum.
      if (on.r.status == Status::Optimal) {
        CHECK_NEAR(on.r.objective, -0.000511169, 1e-6);
      } else {
        CHECK(on.r.status == Status::NumericalError);
        CHECK(on.refused >= 1);
        CHECK(on.r.bound < on.r.objective - 1e-4);
        CHECK(on.r.bound > -1e-2);  // the LP's safe bound, not a lost one
      }
    }
  }
}

// T-0694's case 4: one row, optimum -687104; without presolve the LP stops at 3.7e-9 beside its own safe bound -687104.
// With presolve the model is solved there: nothing is judged.
TEST(fixed_lp_safe_case4) {
  const Model m = regression("t0698_ratio275.mps");
  constexpr double kOptimum = -687104.0;
  for (const int threads : {1, 2}) {
    const Run off = run(m, "0", false, threads);
    CHECK(off.leaves == 0 && off.refused == 0);
    const Run on = run(m, "1", false, threads);
    REQUIRE(on.r.has_solution);
    if (on.r.status == Status::Optimal) CHECK_NEAR(on.r.objective, kOptimum, 1.0);
    else CHECK(on.r.status == Status::NumericalError && on.refused >= 1);
    CHECK_NEAR(on.r.bound, kOptimum, 1.0);
    const Run pre = run(m, "1", true, threads);
    CHECK(pre.r.status == Status::Optimal);
    CHECK_NEAR(pre.r.objective, kOptimum, 1.0);
    CHECK(pre.refused == 0);
  }
}

// The ratio family's seed 1 #4999: the LP stops at -57 and proves -57.0009765625, which is the optimum (the model's
// best point, in rational arithmetic -57.0009765625082). Within the default gap (1e-4) that is OPTIMAL, with the proven
// bound and not the point's objective; at gap 0 it is not.
TEST(fixed_lp_safe_bound_within_gap) {
  const Model m = regression("t0698_ratio4999.mps");
  constexpr double kOptimum = -57.0009765625;
  for (const int threads : {1, 2}) {
    const Run on = run(m, "1", true, threads);
    CHECK(on.r.status == Status::Optimal);
    CHECK(on.refused == 0);
    CHECK_NEAR(on.r.objective, kOptimum, 1.1e-3);
    CHECK_NEAR(on.r.bound, kOptimum, 1e-6);
    const Run exact = run(m, "1", true, threads, 0.0);
    CHECK_NEAR(exact.r.bound, kOptimum, 1e-6);
    // Repaired in the LP one day (T-0697), it may be OPTIMAL, but then at the optimum.
    if (exact.r.status == Status::Optimal) CHECK_NEAR(exact.r.objective, kOptimum, 1e-6);
    else CHECK(exact.r.status == Status::NumericalError && exact.refused >= 1);
  }
}

// Leaves whose LP the safe bound confirms: the same answer, nodes and iterations with the switch on. A pure LP and a
// small MIP whose first LPs are proven (no re-solve with every integer fixed is needed), and two MIPs that do judge
// such a leaf (T-0295's conflict #1650 in the tree, T-0367's #9892 at the root). One of the two judges it only with its
// columns unscaled (MILP_LP_COL_SCALE=0 and MILP_COL_UNIT=0; by default since T-0771 its first LP is proven), so the count
// is asked for there.
TEST(fixed_lp_safe_confirmed) {
  const Model lp = read_lp_string(
      "Minimize\n obj: - 3 x - 2 y - z\nSubject To\n c1: x + y + z <= 10\n c2: 2 x + y <= 12\n c3: x + 3 y - z <= 9\n"
      "Bounds\n 0 <= x <= 5\n 0 <= y\n 0 <= z <= 4\nEnd\n");
  const Model mip = read_lp_string(
      "Minimize\n obj: - 5 a - 4 b - 3 c - 0.5 y\nSubject To\n c1: 2 a + 3 b + c + y <= 5.5\n c2: 4 a + b + 2 c <= 11\n"
      " c3: 3 a + 4 b + 2 c - y <= 8\nBounds\n 0 <= a <= 3\n 0 <= b <= 3\n 0 <= c <= 3\n 0 <= y <= 2\nGeneral\n a b c\nEnd\n");
  const Model tree = regression("t0295_conflict1650.mps"), root = regression("t0367_case9892.mps");
  for (const int threads : {1, 2}) {
    for (const bool presolve : {true, false}) {
      for (const Model* m : {&lp, &mip}) {
        const Run off = run(*m, "0", presolve, threads), on = run(*m, "1", presolve, threads);
        CHECK(off.r.status == Status::Optimal);
        check_same(off, on);
        CHECK(on.refused == 0);
      }
    }
    for (const int scale : {0, 2}) {
      const milp_test::ColScale col_scale(scale);
      const milp_test::ScopedEnv unit("MILP_COL_UNIT", scale == 0 ? "0" : nullptr);
      for (const Model* m : {&tree, &root}) {
        const Run off = run(*m, "0", true, threads), on = run(*m, "1", true, threads);
        CHECK(off.leaves == 0);
        CHECK(on.r.status == Status::Optimal);
        CHECK(on.refused == 0);
        if (threads == 1 && scale == 0) CHECK(on.leaves >= 1);
        check_same(off, on);
      }
    }
  }
}

// A leaf whose first LP does not prove its point while the one at the second tolerance does (T-0366's sparsify #11559,
// presolved; T-0468's implied integers #4229): closed there, OPTIMAL as without the switch. Counted over both: on x86-64
// #11559's LPs take another path, with the switch off too, and no such leaf comes up.
TEST(fixed_lp_safe_second_tolerance) {
  long long second = 0;
  for (const char* name : {"t0366_sparsify11559_presolved.mps", "t0468_implint4229.mps"}) {
    const Model m = regression(name);
    const Run off = run(m, "0", true, 1), on = run(m, "1", true, 1);
    CHECK(off.r.status == Status::Optimal);
    CHECK(on.r.status == Status::Optimal);
    CHECK(on.refused == 0);
    CHECK_NEAR(on.r.objective, off.r.objective, 1e-6 * std::max(1.0, std::abs(off.r.objective)));
    second += on.second;
  }
  CHECK(second >= 1);
}

// MILP_FIXED_LP_SAFE=2 (T-0848; prod 7300 #5813): a product chain puts two columns at 1e12 and more, where one ulp is above
// the feasibility tolerance. The LP of a node with every integer fixed is right and proven, its point misses a row by one
// ulp, and the LP that repairs the point stops at a false optimum without a bound. At 1 the node was closed on that point
// (OPTIMAL -15 for -21); at 2 it goes on to the leaf's own LPs. How often a run comes there depends on the LP's path, so the
// count is over the models; what =1 answers is printed, not asserted. MILP_FIXED_LP_POINT may close the leaf that follows,
// and then at the optimum too.
TEST(fixed_lp_safe_repaired_point_unproven) {
  const LpGroup group;
  struct Case { const char* name; double optimum; };
  long long open = 0;
  for (const Case& c : {Case{"t0848_chain1174.mps", -21.0}, Case{"t0848_chain927.mps", -20.4},
                        Case{"t0848_chain1182.mps", -48.0}}) {
    const Model m = regression(c.name);
    for (const int threads : {1, 2, 4}) {
      const Run one = run(m, "1", false, threads);
      CHECK(one.repaired == 0 && one.repaired_open == 0);
      for (const char* pt : {"0", "1"}) {
        const Run two = run(m, "2", false, threads, -1.0, pt);
        if (two.r.status == Status::Optimal) CHECK_NEAR(two.r.objective, c.optimum, 1e-6);
        else CHECK(two.r.status == Status::NumericalError);
        CHECK(two.r.bound <= c.optimum + 1e-6);
        open += two.repaired_open;
      }
    }
  }
  CHECK(open >= 1);
}

// Repaired points their LP does prove (T-0329's #6392, T-0434's #2385, T-0174's #8221): closed there at 2 as at 1, the same
// answer by the same path.
TEST(fixed_lp_safe_repaired_point_proven) {
  long long repaired = 0;
  for (const char* name : {"t0329_implint_round6392.mps", "t0434_callback_case2385.mps", "t0174_tight_row8221.mps"}) {
    const Model m = regression(name);
    for (const bool presolve : {true, false}) {
      const Run one = run(m, "1", presolve, 1), two = run(m, "2", presolve, 1);
      CHECK(two.r.status == Status::Optimal);
      CHECK(two.repaired_open == 0);
      check_same(one, two);
      repaired += two.repaired;
    }
  }
  CHECK(repaired >= 1);
}

// MILP_FIXED_LP_POINT (T-0816): the same leaves by two more proofs.

namespace {

// The adversary's family prod2, seed 7299: costs of 2^40 to 2^51 whose products cancel, unbounded columns.
// #0: the duals are 2^40 plus a fraction, no doubles, so the reduced cost of a free-upward basic column is off by 6e-4
// and the safe bound is -inf; the optimum is -8.
const char* const kProd2_0 =
    "Minimize\n obj: - 2 x0 + 5497558138883 x1 - 1099511627776 x2 - 3 x3\nSubject To\n r0: - x0 - x2 <= -1\n"
    " r1: - 5 x1 + x2 = 0\n r2: x0 <= 4\n r3: x2 - 5 x3 = 0\nBounds\n 0 <= x0 <= 9\nEnd\n";
// #71: a dual of 0.3 that is the difference of two of 2^50 (twice the precision does not hold it); the optimum is -4.
const char* const kProd2_71 =
    "Minimize\n obj: - 3659174697238529 x0 + 281474976710656 x1 + 2 x2 - x3\nSubject To\n r0: x1 - 26 x2 = 0\n"
    " r1: x3 <= 4\n r2: 13 x0 - x1 = 0\nBounds\n 0 <= x3 <= 8\nEnd\n";
// #177: lost with presolve too; the optimum is -10.
const char* const kProd2_177 =
    "Minimize\n obj: - 4 x0 - 5 x1 - 70368744177664 x2 + 492581209243652 x3\nSubject To\n r0: x2 - 7 x3 = 0\n"
    " r1: x1 + x2 >= 1\n r2: - x1 >= -2\n r3: 7 x0 - x2 = 0\nBounds\n 0 <= x1 <= 8\nEnd\n";
// #1781: x3 = 70, x1 = 10: 2^53.1 - 2^53.1 = 20, the optimum is -28 and the plain sum of its terms -24.
const char* const kProd2_1781 =
    "Minimize\n obj: - 3 x0 + 1970324836974594 x1 - 3 x2 - 281474976710656 x3\nSubject To\n r0: 5 x2 - x3 = 0\n"
    " r1: - x0 - x3 <= -1\n r2: x0 <= 2\n r3: 7 x1 - x3 = 0\nBounds\n 0 <= x0 <= 7\n 0 <= x3 <= 70\nGeneral\n x0\nEnd\n";

double refined(const Model& m, double* objective) {
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  const LpOptions opt;
  REQUIRE(lp.solve(opt) == LpStatus::Optimal);
  *objective = lp.objective();
  const double safe = lp.safe_objective(opt.tol.dual_feas), r = lp.refined_bound();
  std::printf("  LP objective %.10g, safe bound %.10g, by the refined duals %.17g\n", *objective, safe, r);
  return r;
}

}  // namespace

// The bound itself: never above the optimum, and at it where the basis is optimal, though a dual is no double. A wrong
// sign on an infinite side is no rounding however small it is: the LP below may stop at x = 0, its reduced cost -2^-40
// within the dual tolerance and worth 2^-10 on the row (T-0806's mechanism), and then nothing is proven.
TEST(fixed_lp_point_refined_bound) {
  double z = 0.0;
  const double b0 = refined(read_lp_string(kProd2_0), &z);
  CHECK(b0 <= -8.0);
  CHECK_NEAR(b0, -8.0, 1e-9);
  const double b71 = refined(read_lp_string(kProd2_71), &z);
  CHECK(b71 <= -4.0);
  CHECK_NEAR(b71, -4.0, 1e-9);
  ModelBuilder b;
  b.add_col("x", -std::ldexp(1.0, -40), 0.0, kInf);
  b.add_coef(b.add_row("r", -kInf, std::ldexp(1.0, 30)), 0, 1.0);
  const double near0 = refined(b.build(), &z);
  CHECK(near0 <= -std::ldexp(1.0, -10));
  if (z > -std::ldexp(1.0, -11)) CHECK(near0 == -kInf);
}

// prod2: NUMERIC with MILP_FIXED_LP_SAFE alone (on arm64; the path is the LP's), OPTIMAL at the optimum with the point,
// and the final bound not above the optimum: #1781's incumbent takes the value its leaf closed on, else the bound would
// be the rounded sum -24. (#1781 without presolve only: with it the model itself is lost to the same rounding.)
TEST(fixed_lp_point_prod2) {
  const struct {
    const char* lp;
    double optimum;
    bool presolve;
  } cases[] = {{kProd2_0, -8.0, true}, {kProd2_71, -4.0, true}, {kProd2_177, -10.0, true}, {kProd2_1781, -28.0, false}};
  long long refused = 0, point = 0, by_duals = 0;
  for (const auto& c : cases) {
    const Model m = read_lp_string(c.lp);
    for (const int threads : {1, 2}) {
      for (int pre = 0; pre <= c.presolve; ++pre) {
        refused += run(m, "1", pre != 0, threads).refused;
        const Run on = run(m, "1", pre != 0, threads, -1.0, "1");
        CHECK(on.r.status == Status::Optimal);
        CHECK_NEAR(on.r.objective, c.optimum, 1e-9);
        CHECK_NEAR(on.r.bound, c.optimum, 1e-3);
        CHECK(on.r.bound <= c.optimum + 1e-9);
        CHECK(on.refused == 0);
        point += on.point;
        by_duals += on.refined;
        // Alone it does nothing.
        const Run off = run(m, "0", pre != 0, threads), alone = run(m, "0", pre != 0, threads, -1.0, "1");
        CHECK(alone.leaves == 0 && alone.point == 0 && alone.refined == 0);
        check_same(off, alone);
      }
    }
  }
  std::printf("  given up without the point %lld; with it closed by the refined duals %lld, by the point %lld\n", refused,
              by_duals, point);
  CHECK(refused == 0 || by_duals > 0);
}

// lp_dual_floor_long_step's nine LPs at step 2^47: the safe bound is the exact optimum -14.25 - 2^(47 - k) and the
// point's objective, two terms of 2^53 that cancel, comes out a quarter above it. Given up with MILP_FIXED_LP_SAFE
// alone; OPTIMAL with the point, at the point's own objective and with a bound that is one (-18.25, not -18).
TEST(fixed_lp_point_long_step) {
  const struct Floor {
    Floor() { DualSimplex::set_dual_floor(1); }
    ~Floor() { DualSimplex::set_dual_floor(-1); }
  } floor;
  long long point = 0;
  for (int k = 37; k <= 45; ++k) {
    const double top = std::ldexp(1.0, 47), step = std::ldexp(1.0, -k);
    ModelBuilder b;
    b.add_col("x", 64.0, 0.0, kInf);
    b.add_col("z", 7.125, -2.0, 0.0);
    b.add_col("w", 0.0, -kInf, kInf);
    b.add_col("v", -192.0 - 3.0 * step, -kInf, kInf);
    const Index r0 = b.add_row("r0", -kInf, -2.0), r1 = b.add_row("r1", -kInf, top), r2 = b.add_row("r2", 0.0, 0.0);
    b.add_coef(r0, 0, 1.0);
    b.add_coef(r0, 2, -1.0);
    b.add_coef(r1, 2, 1.0);
    b.add_coef(r2, 0, 1.0);
    b.add_coef(r2, 3, -3.0);
    const Model m = b.build();
    const double optimum = -14.25 - (top - 2.0) * step;
    run(m, "1", false, 1, 0.0);
    const Run on = run(m, "1", false, 1, 0.0, "1");
    CHECK(on.r.status == Status::Optimal);
    CHECK_NEAR(on.r.objective, optimum, 1e-6);
    CHECK_NEAR(on.r.bound, optimum, 1e-6);
    point += on.point;
  }
  std::printf("  %lld nodes closed by the point's error-free objective\n", point);
}

// Where the point's own objective does not confirm the bound nothing changes: MILP_FIXED_LP_SAFE's cases (T-0698) are
// given up as before, with the same answer, bound and path.
TEST(fixed_lp_point_unconfirmed) {
  long long refused = 0;
  for (const char* name : {"t0698_ratio154.mps", "t0698_ratio275.mps", "t0698_ratio4999.mps"}) {
    const Model m = regression(name);
    for (const int threads : {1, 2}) {
      for (const bool presolve : {true, false}) {
        for (const double gap : {-1.0, 0.0}) {
          const Run safe = run(m, "1", presolve, threads, gap), both = run(m, "1", presolve, threads, gap, "1");
          check_same(safe, both);
          CHECK(safe.refused == both.refused);
          CHECK(both.point == 0 && both.refined == 0);
          refused += both.refused;
        }
      }
    }
  }
  std::printf("  %lld given up with both switches\n", refused);
}
