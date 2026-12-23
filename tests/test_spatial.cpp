// Spatial branch-and-bound for nonconvex quadratic models (solver.cpp solve_spatial, MipProblem::bilinear): products
// lifted to columns with McCormick rows, node-local rows and branching on the factors. Known optima, both search
// modes.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/solver/reformulate.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

SolveResult solve_text(const std::string& text, bool det) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = det ? 2 : 1;
  p.deterministic = det;
  p.mip_rel_gap = 1e-7;
  p.time_limit = 60.0;
  return solve(read_lp_string(text), p);
}

}  // namespace

TEST(spatial_known_optima) {
  for (const bool det : {false, true}) {
    // max x y with x + y <= 4 on [0, 3]^2: 4 at (2, 2).
    const SolveResult a = solve_text("max\n obj: [ 2 x * y ] / 2\nst\n c1: x + y <= 4\nbounds\n 0 <= x <= 3\n 0 <= y <= 3\nend\n", det);
    CHECK(a.status == Status::Optimal);
    CHECK_NEAR(a.objective, 4.0, 1e-5);
    // min -x - y with x y <= 1 on [0, 4]^2: -4.25 at (4, 1/4) or (1/4, 4).
    const SolveResult b = solve_text("min\n obj: - x - y\nst\n c1: [ x * y ] <= 1\nbounds\n 0 <= x <= 4\n 0 <= y <= 4\nend\n", det);
    CHECK(b.status == Status::Optimal);
    CHECK_NEAR(b.objective, -4.25, 1e-5);
    CHECK_NEAR(b.x[0] * b.x[1], 1.0, 1e-5);
    // An indefinite objective and a nonconvex row: min x^2 - y^2 + x y + z; y = 2, x = -1, z = 0: -5.
    const SolveResult c = solve_text("min\n obj: [ 2 x ^2 - 2 y ^2 + 2 x * y ] / 2 + z\nst\n c1: x + y + z >= 1\n"
                                     " c2: [ x ^2 + y ^2 - z ^2 ] >= 0.5\nbounds\n -2 <= x <= 2\n -2 <= y <= 2\n 0 <= z <= 3\nend\n", det);
    CHECK(c.status == Status::Optimal);
    CHECK_NEAR(c.objective, -5.0, 1e-5);
    // A nonconvex equality with an integer factor: x y = 6, x integer in [1, 4], y in [0, 5]: min x + y = 5 at
    // (2, 3) and (3, 2).
    const SolveResult d = solve_text("min\n obj: x + y\nst\n c1: [ x * y ] = 6\nbounds\n 1 <= x <= 4\n 0 <= y <= 5\ngeneral\n x\nend\n", det);
    CHECK(d.status == Status::Optimal);
    CHECK_NEAR(d.objective, 5.0, 1e-5);
    CHECK_NEAR(d.x[0], std::round(d.x[0]), 1e-9);
    // A convex row beside a nonconvex one stays a tangent-cut row: x^2 + y^2 <= 4 and x y >= 1, max x: the
    // intersection of the circle and the hyperbola, x^2 = 2 + sqrt(3).
    const SolveResult e = solve_text("max\n obj: x\nst\n c1: [ x ^2 + y ^2 ] <= 4\n c2: [ x * y ] >= 1\nbounds\n 0 <= x <= 3\n 0 <= y <= 3\nend\n", det);
    CHECK(e.status == Status::Optimal);
    CHECK_NEAR(e.objective, std::sqrt(2.0 + std::sqrt(3.0)), 1e-5);
  }
}

TEST(spatial_infeasible_and_unbounded_factors) {
  for (const bool det : {false, true}) {
    // x y >= 5 on [0, 2]^2: infeasible (the product is at most 4).
    CHECK(solve_text("min\n obj: x\nst\n c1: [ x * y ] >= 5\nbounds\n 0 <= x <= 2\n 0 <= y <= 2\nend\n", det).status == Status::Infeasible);
    // Infeasible only through the product: x + y = 1 and x y = 1 (the product is at most 1/4 on the line).
    CHECK(solve_text("min\n obj: x\nst\n c0: x + y = 1\n c1: [ x * y ] = 1\nbounds\n -3 <= x <= 3\n -3 <= y <= 3\nend\n", det).status ==
          Status::Infeasible);
    // A free factor whose bounds the linear rows imply: 0 <= x <= 2 from the rows, y in [0, 2]: max x y = 4.
    const SolveResult a = solve_text("max\n obj: [ 2 x * y ] / 2\nst\n c1: x <= 2\n c2: x >= 0\nbounds\n x free\n 0 <= y <= 2\nend\n", det);
    CHECK(a.status == Status::Optimal);
    CHECK_NEAR(a.objective, 4.0, 1e-5);
    // Free factors bounded only by a convex quadratic row (the circle of radius 2): max x y = 2 at (sqrt 2, sqrt 2),
    // and min z with z >= x y: -2. Their LP relaxation alone is unbounded.
    const SolveResult c = solve_text("max\n obj: [ 2 x * y ] / 2\nst\n c1: [ x ^2 + y ^2 ] <= 4\nbounds\n x free\n y free\nend\n", det);
    CHECK(c.status == Status::Optimal);
    CHECK_NEAR(c.objective, 2.0, 1e-5);
    const SolveResult e = solve_text("min\n obj: z\nst\n c1: z - [ x * y ] >= 0\n c2: [ x ^2 + y ^2 ] <= 4\nbounds\n x free\n y free\n z free\nend\n", det);
    CHECK(e.status == Status::Optimal);
    CHECK_NEAR(e.objective, -2.0, 1e-5);
    // Factors without any bound in a model that is unbounded: no optimum is claimed (2 s limit).
    {
      SolverParams p;
      p.verbosity = 0;
      p.threads = det ? 2 : 1;
      p.deterministic = det;
      p.time_limit = 2.0;
      const SolveResult u = solve(read_lp_string("max\n obj: [ 2 x * y ] / 2\nst\n c1: x + y <= 2\nbounds\n x free\n y free\nend\n"), p);
      CHECK(u.status != Status::Optimal && u.status != Status::Infeasible);
    }
  }
}

// Products with a general integer factor of small range go through the integer's binary expansion and the exact
// linearization (solve_spatial); bounds that only the linear rows give count.
TEST(spatial_integer_expansion) {
  for (const bool det : {false, true}) {
    // max x y with x + y <= 7, both integer and nonnegative (upper bounds from the row): 12 at (3, 4) or (4, 3).
    const SolveResult a = solve_text("max\n obj: [ 2 x * y ] / 2\nst\n c1: x + y <= 7\nbounds\n x >= 0\n y >= 0\ngeneral\n x y\nend\n", det);
    CHECK(a.status == Status::Optimal);
    CHECK_NEAR(a.objective, 12.0, 1e-6);
    // A concave square of an integer with a negative lower bound: min -x^2 + 3 x on [-3, 5]: -18 at x = -3.
    const SolveResult b = solve_text("min\n obj: 3 x + [ - 2 x ^2 ] / 2\nst\n c1: x + y >= -10\nbounds\n -3 <= x <= 5\n 0 <= y <= 1\ngeneral\n x\nend\n", det);
    CHECK(b.status == Status::Optimal);
    CHECK_NEAR(b.objective, -18.0, 1e-6);
    CHECK_NEAR(b.x[0], -3.0, 1e-9);
    // A continuous column times an integer in a nonconvex row: z x >= 7, z in [0, 2.5], x integer in [2, 6]:
    // min z + x = 2.333.. + 3 at x = 3 (x = 2: infeasible, z would be 3.5; x = 4: 1.75 + 4).
    const SolveResult c = solve_text("min\n obj: z + x\nst\n c1: [ z * x ] >= 7\nbounds\n 0 <= z <= 2.5\n 2 <= x <= 6\ngeneral\n x\nend\n", det);
    CHECK(c.status == Status::Optimal);
    CHECK_NEAR(c.objective, 3.0 + 7.0 / 3.0, 1e-5);
  }
}

// A binary that is integral only within the tolerance (1e-8) times a free factor at 5e8 gave a product of 6 where
// the binary's value 0 gives none: the point was returned as a solution (objective 2.9e17, the optimum is 63).
// Products are judged with their integer factors rounded.
TEST(spatial_integer_factor_times_huge_value) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.mip_rel_gap = 1e-6;
  p.time_limit = 5.0;
  const SolveResult r = solve(read_lp_string(
      "max\n obj: x0 - 4 x1 + 5 x2 + 3 x3 + [ 2 x1 ^2 - 4 x0 * x2 - 4 x3 ^2 + 4 x2 * x3 ] / 2\nst\n"
      " q0: x2 - 3 x3 + [ 2 x1 * x3 + x0 * x3 + 3 x2 ^2 - 2 x0 ^2 ] = 11\n l0: 4 x0 - 2 x1 - 2 x2 <= 2\n"
      " l1: - 4 x0 - x1 - x2 + 3 x3 <= 4\n l2: 3 x0 - x1 - 2 x2 + 3 x3 <= 19\nbounds\n 1 <= x0 <= 2\n x1 free\n"
      "binary\n x2 x3\nend\n"), p);
  CHECK(!r.has_solution || r.objective <= 63.0 + 1e-3);
}

namespace {

// Indefinite boxes of T-0798's 511 (indef stream 71, models 1 and 58), as MPS.
Model indef_box(int i) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0863_indef_71_" + std::to_string(i) + ".mps");
}

// MILP_SPATIAL_GAP's measure: the gap proven for the point, of max(1, |objective|), against max(requested gap, 1e-6).
bool gap_within(const SolveResult& r, double gap) {
  return r.objective - r.bound <= std::max(gap, 1e-6) * std::max(1.0, std::abs(r.objective));
}

}  // namespace

// MILP_SPATIAL_GAP (T-0863; the default since T-0883, 0: off): the search values its points at the product columns,
// each within its tolerance of the factors' product; with the products recomputed the point is worth more, and the gap
// to the bound opened (OPTIMAL with the WARNING). With the switch the status follows the gap proven for the point: a
// second search values every point with exact products; OPTIMAL only within max(requested gap, 1e-6), else the limit's
// status or NUMERIC.
TEST(spatial_gap_follows_proven_gap) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.time_limit = 60.0;
  // 71 #1 at gap 1e-6: 48.26864116 over the bound 48.26855584 (1.8e-6 of the objective) without the switch; the second
  // search closes it on a better point.
  const Model a = indef_box(1);
  p.mip_rel_gap = 1e-6;
  milp_test::ScopedEnv env("MILP_SPATIAL_GAP", "0");
  const SolveResult off = solve(a, p);
  REQUIRE(off.status == Status::Optimal && off.has_solution);
  env.set("MILP_SPATIAL_GAP", nullptr);  // the default since T-0883
  const SolveResult on = solve(a, p);
  REQUIRE(on.status == Status::Optimal && on.has_solution);
  CHECK(gap_within(on, 1e-6) && !on.gap_open);
  CHECK(on.objective <= off.objective);
  CHECK_NEAR(on.objective, a.objective_value(on.x), 1e-9);
  // 71 #58: terms of 1e6 that cancel; without the switch the incumbent was -2.864 and its point -0.1316 (the best known
  // -0.13411). The node limit stops the second search: never OPTIMAL above the gap, and the bound stays a bound.
  const Model b = indef_box(58);
  p.mip_rel_gap = 1e-4;
  p.node_limit = 60000;
  const SolveResult r = solve(b, p);
  REQUIRE(r.has_solution);
  CHECK_NEAR(r.objective, b.objective_value(r.x), 1e-8);  // terms of 1e6: summed in another order outside
  CHECK(!r.gap_open);
  if (r.status == Status::Optimal) {
    CHECK(gap_within(r, 1e-4));
  } else {
    CHECK(r.status == Status::NodeLimit || r.status == Status::NumericalError);
  }
  CHECK(r.bound <= -0.1341104507446289);
  CHECK(r.objective >= r.bound);
}

// MILP_IMPLIED_HUGE (T-0918): on -x4 + x3 <= 10 with x4 in [-1e16, 1e16] and x3 in [-5, 5], x4 >= -15. The least
// activity -1e16 - 5 rounds to -1e16 - 4 (the doubles there are 2 apart, the tie goes to the even one), and the
// residual of x4 taken from it was -4: x4 >= -14 cut off x4 = -15. With the switch (level 1 and 2) the 1e16 term
// counts as infinite and the residual is the sum of the other terms.
TEST(implied_bounds_huge_term_keeps_the_finite_ones) {
  const Model m = read_lp_string("min\n obj: x3\nst\n r1: - x4 + x3 <= 10\nbounds\n -5 <= x3 <= 5\n"
                                 " -10000000000000000 <= x4 <= 10000000000000000\nend\n");
  const auto col = [&](const char* name) {
    return static_cast<Index>(std::find(m.col_names.begin(), m.col_names.end(), name) - m.col_names.begin());
  };
  const Index x3 = col("x3"), x4 = col("x4");
  REQUIRE(x3 < m.num_cols() && x4 < m.num_cols());
  milp_test::ScopedEnv env("MILP_IMPLIED_HUGE", nullptr);
  for (const char* level : {"0", "1", "2"}) {
    env.set("MILP_IMPLIED_HUGE", level);
    const bool on = level[0] != '0';
    std::vector<double> lo = m.col_lb, hi = m.col_ub;
    const ImpliedBoundsCounts c0 = implied_bounds_counts();
    implied_bounds(m, lo, hi);
    const ImpliedBoundsCounts c1 = implied_bounds_counts();
    CHECK(c1.huge_terms - c0.huge_terms == 1);  // x4's least value, counted whatever the switch
    CHECK(lo[x3] == -5.0 && hi[x3] == 5.0);
    CHECK(hi[x4] == 1e16);
    if (on) {
      CHECK(lo[x4] == -15.0);
      CHECK(c1.inexact_rests == c0.inexact_rests);  // x3's residual alone, exact
    } else {
      CHECK(lo[x4] == -14.0);  // the fault, kept without the switch
      CHECK(c1.inexact_rests - c0.inexact_rests >= 1);  // x4's residual: -4 rounded, -5 exact
    }
  }
}

// MILP_IMPLIED_HUGE=2 (T-0918): a term of 1e15 is not above the limit, so it stays in the sum, and the finite terms
// beside it round to the doubles there (1/8 apart). On -x4 + x3 <= 10 with x4 in [-1e15, 1e15] and x3 in
// [-0.3, 0.3], x4 >= -10.3; the least activity -1e15 - 0.3 rounds to -1e15 - 0.25, and the residual of x4 taken from
// it, -0.25, gave x4 >= -10.25 (without the switch and at level 1). Level 2 takes the exact sum of the others, -0.3.
TEST(implied_bounds_exact_residual_beside_a_large_term) {
  const Model m = read_lp_string("min\n obj: x3\nst\n r1: - x4 + x3 <= 10\nbounds\n -0.3 <= x3 <= 0.3\n"
                                 " -1000000000000000 <= x4 <= 1000000000000000\nend\n");
  const auto col = [&](const char* name) {
    return static_cast<Index>(std::find(m.col_names.begin(), m.col_names.end(), name) - m.col_names.begin());
  };
  const Index x3 = col("x3"), x4 = col("x4");
  REQUIRE(x3 < m.num_cols() && x4 < m.num_cols());
  milp_test::ScopedEnv env("MILP_IMPLIED_HUGE", nullptr);
  for (const char* level : {"0", "1", "2"}) {
    env.set("MILP_IMPLIED_HUGE", level);
    std::vector<double> lo = m.col_lb, hi = m.col_ub;
    const ImpliedBoundsCounts c0 = implied_bounds_counts();
    implied_bounds(m, lo, hi);
    const ImpliedBoundsCounts c1 = implied_bounds_counts();
    CHECK(c1.huge_terms == c0.huge_terms);  // 1e15 is not above the limit
    CHECK(c1.inexact_rests - c0.inexact_rests >= 1);  // x4's residual: -0.25 rounded, -0.3 exact
    CHECK(lo[x3] == -0.3 && hi[x3] == 0.3);
    CHECK(hi[x4] == 1e15);
    if (level[0] == '2') CHECK(lo[x4] == -10.3);
    else CHECK(lo[x4] == -10.25);  // cuts off x4 = -10.3, kept without level 2
  }
}

// MILP_IMPLIED_HUGE (T-0918, review of 3b455448): on a row with both sides the upper side tightens x first, and the
// lower side's residual must take x's bound as the sums took it, not the new one. On 5 <= x + y <= 6 (and x + y = 5)
// with x in [0, 10] and y in [0, 1], x <= 6 (5) and x >= 4 in the first round, at every level; no residual is off its
// exact value (small integers). 3b455448 read x's new upper bound: a count at every level, and level 2 lost x >= 4 in
// that round.
TEST(implied_bounds_two_sided_row_residual_takes_the_summed_bound) {
  for (const char* row : {"r1: 5 <= x + y <= 6", "r1: x + y = 5"}) {
    const Model m = read_lp_string(std::string("min\n obj: x\nst\n ") + row +
                                   "\nbounds\n 0 <= x <= 10\n 0 <= y <= 1\nend\n");
    const auto col = [&](const char* name) {
      return static_cast<Index>(std::find(m.col_names.begin(), m.col_names.end(), name) - m.col_names.begin());
    };
    const Index x = col("x"), y = col("y");
    REQUIRE(x < m.num_cols() && y < m.num_cols());
    const double xhi = m.row_lb[0] == m.row_ub[0] ? 5.0 : 6.0;
    milp_test::ScopedEnv env("MILP_IMPLIED_HUGE", nullptr);
    for (const char* level : {"0", "1", "2"}) {
      env.set("MILP_IMPLIED_HUGE", level);
      for (const int rounds : {1, 20}) {
        std::vector<double> lo = m.col_lb, hi = m.col_ub;
        const ImpliedBoundsCounts c0 = implied_bounds_counts();
        implied_bounds(m, lo, hi, rounds);
        const ImpliedBoundsCounts c1 = implied_bounds_counts();
        CHECK(c1.huge_terms == c0.huge_terms);
        CHECK(c1.inexact_rests == c0.inexact_rests);
        CHECK(lo[x] == 4.0 && hi[x] == xhi);
        CHECK(lo[y] == 0.0 && hi[y] == 1.0);
      }
    }
  }
}

// MILP_IMPLIED_HUGE (T-0918): quadint prod:86414:129 (T-0908). The products' factor bounds come from implied_bounds; with
// x4 >= -14 the products were linearized over a box without the optimum -460.625 at x4 = -15 (OPTIMAL -457.625).
TEST(implied_bounds_huge_term_product_optimum) {
  const std::string text =
      "min\n obj: - 1.5 x0 + 1.125 x1 - 3.875 x2 + 4.5 x3 + [ 2 x0 * x4 ] / 2\nst\n"
      " r0: 2 x1 - x3 + 1000000 x0 >= -3000004\n r1: - x4 + x3 <= 10\n r2: - 4 x4 + [ 2 x0 * x4 ] <= -4\nbounds\n"
      " 0 <= x0 <= 3\n -1 <= x1 <= 1\n -100 <= x2 <= 100\n -5 <= x3 <= 5\n"
      " -10000000000000000 <= x4 <= 10000000000000000\ngenerals\n x0\nend\n";
  milp_test::ScopedEnv env("MILP_IMPLIED_HUGE", nullptr);
  for (const char* level : {"1", "2"}) {
    env.set("MILP_IMPLIED_HUGE", level);
    for (const bool presolve : {true, false}) {
      SolverParams p;
      p.verbosity = 0;
      p.threads = 1;
      p.mip_rel_gap = 1e-6;
      p.time_limit = 30.0;
      p.presolve = presolve;
      const SolveResult r = solve(read_lp_string(text), p);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, -460.625, 1e-6);
    }
  }
}
