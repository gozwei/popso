// MILP_QUAD_INT_SLACK (T-0864; on by default, so nothing is set here): quadratic and product rows judged with the
// integer columns rounded and folded in (search/quad_fold.hpp). The models are from tools/adversary/quadint.py (seed 900) and from the review of
// T-0839; the optima are exact, by enumeration of the integers. What the solver answers without the switch is the known
// issue and is not asserted; the measures of QuadFold are shown against those that let the points through.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/quad_fold.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// x in [-1e4, 1e4], z binary: x^2 + 1e9 z <= 1e9 + 4, and 3 z <= 2 when `barred`.
MipProblem opened_square(bool barred) {
  ModelBuilder b;
  const Index x = b.add_col("x", -1.0, -1e4, 1e4);
  const Index z = b.add_col("z", 0.0, 0.0, 1.0, VarType::Integer);
  if (barred) b.add_coef(b.add_row("only_z", -kInf, 2.0), z, 3.0);
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  QuadRow q;
  q.idx = {z}, q.val = {1e9};
  q.qi = {x}, q.qj = {x}, q.qc = {1.0};
  q.hi = 1e9 + 4.0;
  p.quad_rows.push_back(q);
  return p;
}

// y binary, x free, w = y x: 2 x - 2 w = rhs, so x = rhs / 2 at y = 0 and no point at y = 1.
MipProblem cancelling_product(double rhs = 4.0) {
  ModelBuilder b;
  const Index y = b.add_col("y", 0.0, 0.0, 1.0, VarType::Integer);
  const Index x = b.add_col("x", -1.0, -kInf, kInf);
  const Index w = b.add_col("w", 0.0, -kInf, kInf);
  const Index r = b.add_row("r", rhs, rhs);
  b.add_coef(r, x, 2.0);
  b.add_coef(r, w, -2.0);
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  Bilinear t;
  t.w = w, t.x = y, t.y = x, t.x_int = true;
  p.bilinear.push_back(t);
  p.lifted_rows.push_back({r, {{0, -2.0}}});
  return p;
}

SolveResult solve_on(const Model& m, bool presolve, long long nodes = -1) {
  const milp_test::ScopedEnv env("MILP_QUAD_INT_SLACK", nullptr);
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.mip_rel_gap = 1e-6;
  p.presolve = presolve;
  p.node_limit = nodes;
  return solve(m, p);
}

}  // namespace

TEST(quad_fold_judges_a_big_m_square_by_what_is_left) {
  const MipProblem p = opened_square(false);
  const QuadFold f(p);
  REQUIRE(!f.empty());
  const std::vector<double> bad = {20.0, 1.0}, good = {2.0, 1.0}, open = {1e4, 0.0};
  CHECK(p.max_violation_resolved(bad, 2.0, 1e-6) <= 1e-6);  // 396 beyond the side, of terms of 2e9
  CHECK_NEAR(f.violation(bad, 2.0, 1e-6), 396.0 / 400.0, 1e-9);
  CHECK(f.violation(good, 2.0, 1e-6) <= 1e-6);
  CHECK(f.violation(open, 2.0, 1e-6) <= 1e-6);
  // z within the integrality tolerance counts as 1: the same verdicts.
  CHECK_NEAR(f.violation({20.0, 1.0 - 4e-7}, 2.0, 1e-6), 396.0 / 400.0, 1e-9);
  CHECK(f.violation({2.0, 1.0 - 4e-7}, 2.0, 1e-6) <= 1e-6);
}

TEST(quad_fold_judges_a_product_by_what_is_left) {
  const MipProblem p = cancelling_product();
  const QuadFold f(p);
  REQUIRE(!f.empty());
  const double big = 5.6e15;
  const std::vector<double> bad = {1.0, big, big}, good = {0.0, 2.0, 0.0};
  CHECK(p.max_violation_resolved(bad, 2.0, 1e-6) <= 1e-6);  // 0 = 4, beside terms of 1e16
  CHECK_NEAR(f.violation(bad, 2.0, 1e-6), 4.0, 1e-9);
  CHECK(f.violation(good, 2.0, 1e-6) <= 1e-6);
  // The rows judged folded alone, as for a start (Search::run): the same miss, y within its tolerance rounded.
  CHECK_NEAR(f.folded_miss(bad, 2.0, 1e-6), 4.0, 1e-9);
  CHECK_NEAR(f.folded_miss({1.0 - 4e-7, big, big}, 2.0, 1e-6), 4.0, 1e-9);
  CHECK(f.folded_miss(good, 2.0, 1e-6) <= 1e-6);
  CHECK(f.folded_miss({0.0, 2.0}, 2.0, 1e-6) == -kInf);  // not a point of the problem: not judged
}

// The row asking 0.001 (as in mixed:86414:2 of quadint.py, seed 900): at y = 1 the terms of x cancel and the row
// reads 0 = 0.001, whatever x is. With x at 2e28 the products 2 x and -2 x y, added apart, lost the 0.001 below twice
// the precision of their size, and the point passed; x's coefficient, summed first, is 0.
TEST(quad_fold_judges_a_cancelled_column_by_its_coefficient) {
  const MipProblem p = cancelling_product(0.001);
  const QuadFold f(p);
  REQUIRE(!f.empty());
  const double big = 1.9807040646351991e28;
  CHECK_NEAR(f.folded_miss({1.0, big, big}, 2.0, 1e-6), 0.001, 1e-12);
  CHECK_NEAR(f.folded_miss({1.0, -big, -big}, 2.0, 1e-6), 0.001, 1e-12);
  CHECK_NEAR(f.violation({1.0, big, big}, 2.0, 1e-6), 0.001, 1e-12);
  CHECK(f.folded_miss({0.0, 0.0005, 0.0}, 2.0, 1e-6) <= 0.0);
  CHECK(f.violation({0.0, 0.0005, 0.0}, 2.0, 1e-6) <= 0.0);
}

TEST(quad_fold_fixes_the_integers_exactly) {
  const MipProblem p = opened_square(true);
  const QuadFold f(p);
  MipProblem q;
  double rounded = -1.0;
  REQUIRE(f.fold({-1e4, 0.0}, {1e4, 0.0}, 0.0, q, &rounded));
  REQUIRE(q.quad_rows.size() == 1);
  CHECK(q.quad_rows[0].hi == 1e9 + 4.0);
  CHECK(rounded == 0.0);
  // z = 1 breaks 3 z <= 2, a row without a continuous column.
  CHECK(!f.fold({-1e4, 1.0}, {1e4, 1.0}, 0.0, q));
  const MipProblem free = opened_square(false);
  const QuadFold g(free);
  REQUIRE(g.fold({-1e4, 1.0}, {1e4, 1.0}, 0.0, q, &rounded));
  REQUIRE(q.quad_rows.size() == 1);
  CHECK(q.quad_rows[0].hi == 4.0);
  CHECK(rounded == 0.0);
}

// MILP_OA_SIDE_EXACT: a folded row keeps the flags of its row. (x - y)^2 + 1e9 z <= 1e9 + 4 at z = 1 is (x - y)^2 <= 4. At
// (2^30 + 4, 2^30) it is missed by 12, three times its side and nothing beside its terms of 2^62, and the tangent there
// is x - y <= 2.5, whose side summed plainly is lost below those terms.
TEST(quad_fold_keeps_the_exact_side) {
  const double c = std::ldexp(1.0, 30);
  ModelBuilder b;
  const Index x = b.add_col("x", -1.0, -kInf, kInf), y = b.add_col("y", 0.0, -kInf, kInf);
  const Index z = b.add_col("z", 0.0, 0.0, 1.0, VarType::Integer);
  const Model m = b.build();
  for (const bool on : {false, true}) {
    MipProblem p, w;
    REQUIRE(MipProblem::from_model(m, &p));
    QuadRow q;
    q.idx = {z}, q.val = {1e9};
    q.qi = {x, x, y}, q.qj = {x, y, y}, q.qc = {1.0, -2.0, 1.0};
    q.hi = 1e9 + 4.0;
    q.exact_side = q.exact_miss = on;
    p.quad_rows.push_back(q);
    const QuadFold f(p);
    REQUIRE(f.fold({-kInf, -kInf, 1.0}, {kInf, kInf, 1.0}, 0.0, w));
    REQUIRE(w.quad_rows.size() == 1);
    const QuadRow& r = w.quad_rows[0];
    CHECK(r.hi == 4.0);
    CHECK(r.exact_side == on);
    CHECK(r.exact_miss == on);
    const std::vector<double> at = {c + 4.0, c, 1.0};
    CHECK_NEAR(r.violation(at.data()), on ? 3.0 : 0.0, 1e-9);
    CHECK_NEAR(f.violation(at, 2.0, 1e-6), on ? 3.0 : 0.0, 1e-9);
    std::vector<double> grad(3, 0.0);
    std::vector<std::pair<Index, double>> g;
    double rhs = 0.0;
    REQUIRE(r.linearize(at.data(), grad, g, rhs));
    std::sort(g.begin(), g.end());
    REQUIRE(g.size() == 2 && g[0].first == x && g[0].second > 0.0 && g[1].second == -g[0].second);
    if (on) CHECK_NEAR(rhs / g[0].second, 2.5, 1e-9);
  }
}

// And its miss is measured against the smaller of the two sides. (x - z)^2 <= 4 at z = 2^20 is x^2 - 2^21 x <= 4 - 2^40: at
// x = z + 4 the row is missed by 12, three times its side, and by 1e-11 of the folded one.
TEST(quad_fold_exact_miss_by_the_smaller_side) {
  const double c = std::ldexp(1.0, 20);
  ModelBuilder b;
  const Index x = b.add_col("x", -1.0, -kInf, kInf), z = b.add_col("z", 0.0, 0.0, 2.0 * c, VarType::Integer);
  MipProblem p, w;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  QuadRow q;
  q.qi = {x, z, z}, q.qj = {x, x, z}, q.qc = {1.0, -2.0, 1.0};
  q.hi = 4.0;
  q.exact_side = q.exact_miss = true;
  p.quad_rows.push_back(q);
  const QuadFold f(p);
  const std::vector<double> miss = {c + 4.0, c}, on = {c + 2.0, c};
  CHECK_NEAR(p.quad_rows[0].violation(miss.data()), 3.0, 1e-9);
  CHECK_NEAR(f.violation(miss, 2.0, 1e-6), 3.0, 1e-9);
  CHECK(f.violation(on, 2.0, 1e-6) <= 0.0);
  REQUIRE(f.fold({-kInf, c}, {kInf, c}, 0.0, w));
  REQUIRE(w.quad_rows.size() == 1);
  CHECK(w.quad_rows[0].hi == 4.0 - c * c);
  CHECK_NEAR(w.quad_rows[0].violation(miss.data()), 3.0, 1e-9);
  CHECK(w.quad_rows[0].violation(on.data()) <= 0.0);
}

TEST(quad_int_slack_answers) {
  struct Case {
    const char* text;
    bool feasible;
    double optimum;
  };
  const Case cases[] = {
      // quad:900:38, without the switch OPTIMAL -3.000000023
      {"Minimize\n obj: - 0.25 x0 - 3 x1\nSubject To\n r0: 10000000000 x0 + [ x1 ^2 ] <= 10000000001\n"
       " r1: 1000000 x0 + [ 4 x1 ^2 ] <= 1000001\n r2: - x1 - 100000000 x0 >= -10\n"
       " r3: - 100000000000 x0 + [ 4 x1 ^2 ] <= 1\nBounds\n x0 <= 1\n -1 <= x1 <= 1\nGenerals\n x0\nEnd\n",
       true, -1.5},
      // quad:900:24, OPTIMAL -3.75
      {"Minimize\n obj: - 2.125 x0 + 2.125 x1 - 1.625 x2\nSubject To\n"
       " r0: 10000000 x0 + [ 4 x2 ^2 - 4 x1 * x2 + x1 ^2 ] <= 10000001\n"
       " r1: 100000000000 x0 + [ 4 x1 ^2 ] <= 100000000000.25\n r2: - 100000000 x0 + [ x1 ^2 ] <= 100\n"
       "Bounds\n x0 <= 1\n x1 <= 100\n -1 <= x2 <= 1\nGenerals\n x0\nEnd\n",
       true, -2.9375},
      // quad:900:18, OPTIMAL -15.72308376
      {"Minimize\n obj: - 1.25 x0 - 4.125 x1\nSubject To\n r0: 1000000000000 x0 + [ x1 ^2 ] <= 1000000000001\n"
       " r1: 1000000000 x0 + [ 4 x1 ^2 ] <= 1000000009\n r2: - 1000000 x0 + [ x1 ^2 ] <= 9\n"
       "Bounds\n x0 <= 1\n -10000 <= x1 <= 10000\nGenerals\n x0\nEnd\n",
       true, -12.375},
      // prod:900:23, OPTIMAL -6695.2: the product linearized before the search, with a factor of 1e16
      {"Minimize\n obj: - 0.5 x0 - 4.25 x1 + 0.625 x2 - 4 x3\nSubject To\n"
       " r0: - 2 x3 + 0.001 x1 + [ 2 x0 * x3 ] = 0.25\n r1: x1 - 1000000 x0 <= 0.5\n r2: x1 + x2 - 1000 x0 <= 1\n"
       "Bounds\n x0 <= 1\n x1 <= 100\n -10000 <= x2 <= 10000\n -10000000000000000 <= x3 <= 5\nGenerals\n x0\nEnd\n",
       true, -6251.626},
      // mixed:900:27, NUMERIC
      {"Minimize\n obj: 3.25 x0 - 1.5 x1 + 2.75 x2 + x3\nSubject To\n r0: 0 x0 + [ x0 * x3 ] = 1\n"
       " r1: 1000000000 x0 + [ x2 ^2 - 2 x1 * x2 + x1 ^2 ] <= 1000000009\n r2: - 1000000000 x0 + [ x1 ^2 ] <= 9\n"
       " r3: x3 + [ - x0 * x3 ] <= 0.25\nBounds\n x0 <= 1\n -1 <= x1 <= 1\n -10000 <= x2 <= 10000\n"
       "Generals\n x0\nEnd\n",
       true, -5.25},
      // T-0839's review, qc-2-42: OPTIMAL -13.54
      {"Minimize\n obj: - 0.125 x0 - 1.25 x1 - 7.125 x2 + 2.5 z0 + 1.875 z1 + 5.875 z2 + [ 1.1875 x0 ^2 - 1.625 x0 * x1"
       " - 0.375 x0 * x2 + 1.5625 x1 ^2 + 0.0625 x2 ^2 ] / 2\nSubject To\n r0: - x0 - 1000000000 z0 <= 0\n"
       " r1: x1 + 2 x2 + 1000000000 z0 <= 1000000000\n r2: x0 + x1 + x2 - 1000000000 z1 <= 0\n"
       " r3: x1 + 1000000000 z1 <= 1000000000\n r4: x1 + 0.5 x2 - 1000000000 z2 <= 0\n e: 2 x1 + x2 = 3\n"
       " q0: - 1000000000 z2 + [ x1 ^2 + x2 ^2 ] <= 9\n q1: - 1000000000 z0 + [ x0 ^2 + 0.5 x2 ^2 ] <= 0.25\n"
       "Bounds\n x0 <= 5\n x1 <= 1\n x2 <= 10000\n z0 <= 1\n z1 <= 1\n z2 <= 1\nGenerals\n z0 z1 z2\nEnd\n",
       false, 0.0}};
  for (const Case& c : cases) {
    const Model m = read_lp_string(c.text);
    for (const bool presolve : {true, false}) {
      const SolveResult r = solve_on(m, presolve);
      if (!c.feasible) {
        CHECK(r.status == Status::Infeasible);
        continue;
      }
      CHECK(r.status == Status::Optimal);
      REQUIRE(r.has_solution);
      const double tol = 2e-6 * std::max(1.0, std::abs(c.optimum));
      CHECK_NEAR(r.objective, c.optimum, tol);
      CHECK(r.bound <= c.optimum + tol);
    }
  }
}

// prod:900:11, x6 free: products with integer factors whose coefficients of x6 cancel once the integers are integers.
// Without the switch the search takes an incumbent of -9.6e29 within 100 nodes. With it the optimum -22701.375
// (x0 = x1 = x2 = 0, x6 = -0.25) is proven: a node whose products all have an integer factor fixed is not split on
// the free x6 (no McCormick rows there, the LP unbounded) but on the integers, and its leaves are solved folded.
// Before that the bound stayed at -inf and the run ended at the node limit.
TEST(quad_int_slack_no_false_incumbent_at_a_limit) {
  const Model m = read_lp(std::string(MILP_SOURCE_DIR) + "/tests/data/miqp_check/quadint-prod-900-11.lp");
  for (const bool presolve : {true, false}) {
    const SolveResult r = solve_on(m, presolve, 300);
    CHECK(r.status == Status::Optimal);
    REQUIRE(r.has_solution);
    CHECK_NEAR(r.objective, -22701.375, 0.05);
    CHECK(r.bound <= -22701.375 + 0.05);
  }
}

// quadint's prod:86412:63, x3 free beside x1 in [0, 3]: r0 reads x3 (x1 - 1) = 0.01. Before the integer factor of a
// product was split first, the free x3 was split for ever (the widest domain) and the bound held at -26250.6; without
// the switch the answer was OPTIMAL -26250.625. The optimum -27.52625: x0 = 1, x1 = 0, x3 = -0.01, x2 = 10.01. And
// mixed:86414:2, which is infeasible (r0 and r3 disagree for each x0): with x0 fixed beside the free x4, the node LP is
// unbounded (no McCormick rows) and x4 was split for ever without an incumbent; now INFEASIBLE.
TEST(quad_int_slack_splits_the_integer_factor) {
  const Model opt = read_lp_string(
      "Minimize\n obj: -1.25 x0 +0.625 x1 -2.625 x2\nSubject To\n r0: -1 x3 + [ +1 x1 * x3 ] = 0.01\n"
      " r1: +1 x3 +1 x2 <= 10\nBounds\n 0 <= x0 <= 1\n 0 <= x1 <= 3\n 0 <= x2 <= 10000\n x3 free\n"
      "Generals\n x0 x1\nEnd\n");
  const Model inf = read_lp_string(
      "Minimize\n obj: +4.625 x0 -1.5 x1 +3.875 x2 +1.625 x3 -1 x4 + [ -4 x1 * x4 ] / 2\nSubject To\n"
      " r0: +9 x4 + [ -3 x0 * x4 ] = 0.001\n r1: +2 x2 +10000000 x0 <= 30000004\n"
      " r2: +100000000 x1 + [ +0.25 x3 ^2 ] <= 100000100\n r3: -1 x4 + [ +1 x0 * x4 ] >= 0.25\nBounds\n"
      " 0 <= x0 <= 3\n 0 <= x1 <= 1\n 0 <= x2 <= 5\n -5 <= x3 <= 5\n x4 free\nGenerals\n x0 x1\nEnd\n");
  for (const bool presolve : {true, false}) {
    const SolveResult r = solve_on(opt, presolve, 300);
    CHECK(r.status == Status::Optimal);
    REQUIRE(r.has_solution);
    CHECK_NEAR(r.objective, -27.52625, 1e-6);
    CHECK(r.bound <= -27.52625 + 1e-6);
    CHECK(solve_on(inf, presolve, 300).status == Status::Infeasible);
  }
}

// nc_fuzz --open-bounds 86421 #380, infeasible (q1 reads x5 (2 - x1) = -2: x1 = 0 misses q2, x1 = 1 misses l0 beside
// q0 and q2). With x1 = 1 beside x2 in [-8.5, inf) the node LP lacks the rows of x1 x2 and is unbounded; that product is
// left out of the splits, and the bounded factors of x4^2 and x0 x3 were halved for ever (2.7 million nodes in 20 s to
// the limit; INFEASIBLE in 19 nodes without the switch). Now x5 is split and the leaves are solved folded.
TEST(quad_int_slack_rowless_products_fixed_split_the_integers) {
  const Model m = read_lp_string(
      "Minimize\n obj: - 5 x0 + 2 x1 - 2 x2 - 4 x3 + 4 x4 + 4 x5 + [ - 4 x1 * x2 - 2 x0 * x3 ] / 2\nSubject To\n"
      " q0: 0 x0 + 1 x4 - 2 x5 + [ - 2 x1 ^2 - 1 x1 * x2 ] <= 16\n q1: 0 x0 + 2 x5 + [ - 1 x1 * x5 ] = -2\n"
      " q2: 0 x0 - 1 x0 + 1 x3 + [ - 2 x4 ^2 - 2 x1 * x2 - 1 x1 * x3 ] >= 20\n"
      " l0: + 2 x0 + 4 x1 - 4 x2 - 3 x3 + 1 x4 + 4 x5 <= 3\nBounds\n -5 <= x0 <= 5\n x1 free\n x2 free\n 0 <= x3 <= 2\n"
      " 1 <= x4 <= 7\n -5 <= x5 <= -1\nGenerals\n x1 x5\nEnd\n");
  for (const bool presolve : {true, false}) CHECK(solve_on(m, presolve, 2000).status == Status::Infeasible);
}

// quadint's prod:86411:164 (infeasible: x0 = 0 misses r2, x0 = 1 asks -3 x4 = 4 and = 0.001 of x4 >= 0). The leaf
// x0 = 1 is solved folded, and no Farkas proof of that LP holds over x4's 1e16: the leaf was dropped, NUMERIC. A leaf
// no LP settles is split on x4 instead, as without the folded leaf.
TEST(quad_int_slack_splits_a_leaf_no_lp_settles) {
  const Model m = read_lp_string(
      "Minimize\n obj: +0.125 x0 -4.75 x1 -0.5 x2 -4 x3 -1 x4 + [ +2 x0 * x4 ] / 2\nSubject To\n"
      " r0: -1 x1 +0.5 x3 -2 x0 <= 1\n r1: +1 x2 +1 x3 -2 x0 <= 1\n r2: 0 x0 + [ -3 x0 * x4 ] = 4\n"
      " r3: 0 x0 + [ -3 x0 * x4 ] = 0.001\nBounds\n 0 <= x0 <= 1\n 0 <= x1 <= 1\n -1 <= x2 <= 1\n 0 <= x3 <= 100\n"
      " 0 <= x4 <= 10000000000000000\nGenerals\n x0\nEnd\n");
  for (const bool presolve : {true, false}) CHECK(solve_on(m, presolve, 300).status == Status::Infeasible);
}

// quadint's prod:86413:79: the nonconvex fix-and-solve hands the search x0 = 1, x4 = -1e16 (r2 missed by 0.01 beside
// products of 2e16). The switch refuses that point; before the start was judged folded too, its objective -1e16 stayed
// the cutoff and pruned everything: INFEASIBLE. The optimum is -11250.005 (x0 = 0, x4 = -0.005). The node x0 = 1 is
// closed by its folded row (0 = 0.01), not split on x4 (before: 4 million nodes in 20 s, the bound at -1e16).
TEST(quad_int_slack_a_refused_start_is_no_cutoff) {
  const Model m = read_lp_string(
      "Minimize\n obj: -2.875 x0 +4.125 x1 -1.125 x2 +1 x3 +1 x4\nSubject To\n r0: -1 x2 +10000000 x0 <= 10000000.5\n"
      " r1: +1 x1 -1 x0 <= 4\n r2: -2 x4 + [ +2 x0 * x4 ] = 0.01\n r3: +1 x4 +1 x3 <= 1\nBounds\n 0 <= x0 <= 1\n"
      " 0 <= x1 <= 100\n 0 <= x2 <= 10000\n 0 <= x3 <= 1\n -10000000000000000 <= x4 <= 10000000000000000\n"
      "Generals\n x0\nEnd\n");
  for (const bool presolve : {true, false}) {
    const SolveResult r = solve_on(m, presolve, 1000);
    CHECK(r.status == Status::Optimal);
    REQUIRE(r.has_solution);
    CHECK_NEAR(r.objective, -11250.005, 1e-6);
    CHECK(r.bound <= -11250.005 + 1e-6);
  }
}
