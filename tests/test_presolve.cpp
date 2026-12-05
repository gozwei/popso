// Tests for presolve reductions and postsolve, plus randomized end-to-end
// comparisons of solving with and without presolve.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "milp/io/mps_reader.hpp"
#include "milp/presolve/clique_merge.hpp"
#include "milp/presolve/group_prop.hpp"
#include "milp/presolve/implied_int.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/presolve/probing.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/obj_cliques.hpp"
#include "milp/solver/postsolve.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Small problem builder: rows given as (col, coef) lists.
struct Builder {
  ModelBuilder b;
  Index col(double c, double lb, double ub, bool integer = false) {
    return b.add_col("c" + std::to_string(b.model().num_cols()), c, lb, ub,
                     integer ? VarType::Integer : VarType::Continuous);
  }
  Index row(double lb, double ub, const std::vector<std::pair<Index, double>>& coefs) {
    const Index r = b.add_row("r" + std::to_string(b.model().num_rows()), lb, ub);
    for (const auto& [j, v] : coefs) b.add_coef(r, j, v);
    return r;
  }
  MipProblem build() {
    MipProblem p;
    Model m = b.build();
    REQUIRE(MipProblem::from_model(m, &p));
    return p;
  }
};

PresolveOptions only(bool bt, bool coef, bool par, bool dual, bool aggr) {
  PresolveOptions o;
  o.bound_tightening = bt;
  o.coef_tightening = coef;
  o.parallel_rows = par;
  o.dual_fixing = dual;
  o.aggregation = aggr;
  o.substitution = false;
  o.probing = false;
  o.parallel_cols = false;
  o.dominated_cols = false;
  o.dual_aggregation = false;
  o.sparsify = false;
  o.group_prop = false;
  o.int_divisors = false;
  o.keep_members = false;
  o.lift_live = false;
  return o;
}

PresolveOptions only_subst() {
  PresolveOptions o = only(false, false, false, false, false);
  o.substitution = true;
  o.substitution_bounded = true;  // off by default (cut separators), kept for models where it is enabled
  return o;
}

PresolveOptions only_probing() {
  PresolveOptions o = only(false, false, false, false, false);
  o.probing = true;
  return o;
}

const Logger kQuiet(0);

// Reduced column index of original column j (-1 if removed).
Index reduced_index(const Presolver& pre, Index j) {
  const auto& map = pre.col_map();
  for (size_t k = 0; k < map.size(); ++k) {
    if (map[k] == j) return static_cast<Index>(k);
  }
  return -1;
}

}  // namespace

TEST(presolve_empty_rows_and_fixed_cols) {
  Builder b;
  const Index x = b.col(2.0, 3.0, 3.0);       // fixed at 3
  const Index y = b.col(1.0, 0.0, 10.0);
  b.row(1.0, 8.0, {{x, 1.0}, {y, 1.0}});       // 1 <= 3 + y <= 8
  b.row(-1.0, 1.0, {});                        // empty, feasible
  Presolver pre;
  REQUIRE(pre.run(b.build(), only(false, false, false, false, false), kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  // x removed; row becomes a singleton -> y in [0, 5]; then y is an empty column fixed at 0.
  CHECK_EQ(q.num_rows(), 0);
  CHECK_EQ(q.num_cols(), 0);
  CHECK_NEAR(q.offset, 6.0, 1e-12);
  const auto xs = pre.postsolve({});
  CHECK_EQ(xs[x], 3.0);
  CHECK_EQ(xs[y], 0.0);
}

TEST(presolve_empty_row_infeasible) {
  Builder b;
  const Index x = b.col(1.0, 0.0, 0.0);
  b.row(1.0, 2.0, {{x, 1.0}});
  Presolver pre;
  CHECK(pre.run(b.build(), PresolveOptions{}, kQuiet) == PresolveStatus::Infeasible);
}

TEST(presolve_empty_columns) {
  Builder b;
  const Index x = b.col(1.0, -2.0, 5.0);   // min -> lb
  const Index y = b.col(-1.0, -2.0, 5.0);  // -> ub
  const Index z = b.col(0.0, 1.0, 5.0);    // -> closest to zero
  const Index w = b.col(1.0, 0.0, 4.0);
  b.row(1.0, kInf, {{w, 1.0}, {w, 0.0}});
  Presolver pre;
  REQUIRE(pre.run(b.build(), PresolveOptions{}, kQuiet) == PresolveStatus::Reduced);
  CHECK_EQ(pre.reduced().num_cols(), 0);
  const auto xs = pre.postsolve({});
  CHECK_EQ(xs[x], -2.0);
  CHECK_EQ(xs[y], 5.0);
  CHECK_EQ(xs[z], 1.0);
  CHECK_EQ(xs[w], 1.0);
  CHECK_NEAR(pre.reduced().offset, -2.0 - 5.0 + 1.0, 1e-12);

  Builder u;
  u.col(-1.0, 0.0, kInf);  // empty, pushed to +inf
  Presolver pre2;
  CHECK(pre2.run(u.build(), PresolveOptions{}, kQuiet) == PresolveStatus::Unbounded);
}

TEST(presolve_singleton_rows_round_integers) {
  Builder b;
  const Index x = b.col(-1.0, 0.0, 10.0, true);
  const Index y = b.col(-1.0, 0.0, 10.0);
  const Index z = b.col(-1.0, 0.0, 10.0, true);
  b.row(-kInf, 5.0, {{x, 2.0}});      // x <= 2.5 -> 2
  b.row(-7.0, kInf, {{y, -2.0}});     // y <= 3.5
  b.row(-kInf, 3.0, {{x, 1.0}, {y, 1.0}, {z, 1.0}});
  Presolver pre;
  REQUIRE(pre.run(b.build(), only(false, false, false, false, false), kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  CHECK_EQ(q.num_rows(), 1);
  CHECK_EQ(q.col_ub[reduced_index(pre, x)], 2.0);
  CHECK_NEAR(q.col_ub[reduced_index(pre, y)], 3.5, 1e-12);

  Builder c;
  const Index v = c.col(1.0, 0.0, 10.0, true);
  c.row(3.0, 3.0, {{v, 2.0}});  // 2v = 3 has no integer solution
  Presolver pre2;
  CHECK(pre2.run(c.build(), PresolveOptions{}, kQuiet) == PresolveStatus::Infeasible);
}

TEST(presolve_bound_tightening) {
  Builder b;
  const Index x = b.col(-1.0, 0.0, 10.0, true);
  const Index y = b.col(-2.0, 0.0, 10.0, true);
  const Index z = b.col(-1.0, 0.0, kInf);
  b.row(-kInf, 3.5, {{x, 1.0}, {y, 1.0}});
  b.row(-kInf, 10.0, {{x, 1.0}, {z, 2.0}});
  Presolver pre;
  REQUIRE(pre.run(b.build(), only(true, false, false, false, false), kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  CHECK_EQ(q.col_ub[reduced_index(pre, x)], 3.0);
  CHECK_EQ(q.col_ub[reduced_index(pre, y)], 3.0);
  // z <= (10 - 0) / 2 = 5 (continuous, infinite before: significant).
  CHECK_NEAR(q.col_ub[reduced_index(pre, z)], 5.0, 1e-5);
  CHECK(q.col_ub[reduced_index(pre, z)] >= 5.0);
}

TEST(presolve_redundant_and_forcing_rows) {
  Builder b;
  const Index x = b.col(-1.0, 0.0, 10.0);
  const Index y = b.col(-1.0, 0.0, 10.0, true);
  const Index z = b.col(-1.0, 0.0, 5.0);
  const Index w = b.col(-1.0, 0.0, 5.0, true);
  b.row(-kInf, 30.0, {{x, 1.0}, {y, 1.0}});         // redundant
  b.row(-kInf, 15.0, {{x, 1.0}, {y, 1.0}, {z, 1.0}});
  b.row(-kInf, 0.0, {{z, 1.0}, {w, 2.0}});          // forcing: z = w = 0
  Presolver pre;
  REQUIRE(pre.run(b.build(), only(true, false, false, false, false), kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  CHECK_EQ(q.num_rows(), 1);
  CHECK_EQ(reduced_index(pre, z), -1);
  CHECK_EQ(reduced_index(pre, w), -1);
  const auto xs = pre.postsolve(std::vector<double>(q.num_cols(), 1.0));
  CHECK_EQ(xs[z], 0.0);
  CHECK_EQ(xs[w], 0.0);

  Builder c;
  const Index u = c.col(1.0, 0.0, 1.0, true);
  const Index v = c.col(1.0, 0.0, 1.0, true);
  c.row(2.5, kInf, {{u, 1.0}, {v, 1.0}});
  Presolver pre2;
  CHECK(pre2.run(c.build(), PresolveOptions{}, kQuiet) == PresolveStatus::Infeasible);
}

TEST(presolve_coefficient_tightening_big_m) {
  Builder b;
  const Index x = b.col(-1.0, 0.0, 10.0);
  const Index y = b.col(5.0, 0.0, 1.0, true);
  const Index z = b.col(-1.0, 0.0, 4.0);
  b.row(-kInf, 0.0, {{x, 1.0}, {y, -100.0}});  // x <= 100 y  ->  x <= 10 y
  b.row(1.0, kInf, {{z, 1.0}, {y, 50.0}});      // z + 50 y >= 1  ->  z + y >= 1
  Presolver pre;
  REQUIRE(pre.run(b.build(), only(false, true, false, false, false), kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  REQUIRE(q.num_rows() == 2);
  const Index ry = reduced_index(pre, y);
  REQUIRE(ry >= 0);
  std::vector<double> coefs;
  for (Index p = q.A.begin(ry); p < q.A.end(ry); ++p) coefs.push_back(q.A.value[p]);
  REQUIRE(coefs.size() == 2);
  CHECK_NEAR(coefs[0], -10.0, 1e-6);
  CHECK(coefs[0] <= -10.0);  // never stronger than valid
  CHECK_NEAR(coefs[1], 1.0, 1e-6);
  CHECK(coefs[1] >= 1.0);
  CHECK_NEAR(q.row_lb[1], 1.0, 1e-6);
}

TEST(presolve_parallel_rows) {
  Builder b;
  const Index x = b.col(-1.0, 0.0, 10.0);
  const Index y = b.col(-1.0, 0.0, 10.0);
  b.row(-kInf, 4.0, {{x, 1.0}, {y, 2.0}});
  b.row(-kInf, 6.0, {{x, 2.0}, {y, 4.0}});    // x + 2y <= 3 (tighter)
  b.row(-10.0, kInf, {{x, -3.0}, {y, -6.0}});  // x + 2y <= 10/3
  Presolver pre;
  REQUIRE(pre.run(b.build(), only(false, false, true, false, false), kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  // The row with the largest coefficients is kept: -3x - 6y >= -9.
  REQUIRE(q.num_rows() == 1);
  CHECK_NEAR(q.row_lb[0], -9.0, 1e-12);
  CHECK(q.row_ub[0] == kInf);
  CHECK_EQ(q.A.value[q.A.begin(0)], -3.0);

  Builder c;
  const Index u = c.col(1.0, 0.0, 10.0);
  const Index v = c.col(1.0, 0.0, 10.0);
  c.row(5.0, kInf, {{u, 1.0}, {v, 1.0}});
  c.row(-kInf, 8.0, {{u, 2.0}, {v, 2.0}});
  Presolver pre2;
  CHECK(pre2.run(c.build(), only(false, false, true, false, false), kQuiet) == PresolveStatus::Infeasible);
}

TEST(presolve_dual_fixing) {
  Builder b;
  const Index x = b.col(1.0, 1.0, 10.0, true);  // only in <= rows with +coef: fix at lb
  const Index y = b.col(-1.0, 0.0, 7.0);        // pushed up, only in >= rows with +coef: fix at ub
  const Index z = b.col(1.0, 0.0, 10.0);
  b.row(-kInf, 20.0, {{x, 1.0}, {z, 1.0}});
  b.row(2.0, kInf, {{y, 1.0}, {z, 1.0}});
  Presolver pre;
  REQUIRE(pre.run(b.build(), only(false, false, false, true, false), kQuiet) == PresolveStatus::Reduced);
  const auto xs = pre.postsolve(std::vector<double>(pre.reduced().num_cols(), 0.0));
  CHECK_EQ(xs[x], 1.0);
  CHECK_EQ(xs[y], 7.0);
  CHECK_EQ(reduced_index(pre, x), -1);
  CHECK_EQ(reduced_index(pre, y), -1);

  Builder c;
  const Index u = c.col(-1.0, 0.0, kInf, true);  // no up-lock, cost < 0, ub = inf
  const Index v = c.col(1.0, 0.0, 5.0);
  c.row(1.0, kInf, {{u, 1.0}, {v, 1.0}});
  Presolver pre2;
  CHECK(pre2.run(c.build(), only(false, false, false, true, false), kQuiet) == PresolveStatus::Unbounded);
}

TEST(presolve_doubleton_aggregation) {
  Builder b;
  const Index x = b.col(1.0, 0.0, 9.0);         // continuous, eliminated
  const Index y = b.col(1.0, 0.0, 10.0, true);
  const Index z = b.col(-1.0, 0.0, 10.0, true);
  b.row(1.0, 1.0, {{x, 1.0}, {y, -2.0}});        // x = 1 + 2y, x <= 9 -> y <= 4
  b.row(-kInf, 12.0, {{x, 1.0}, {z, 1.0}});      // 1 + 2y + z <= 12
  Presolver pre;
  REQUIRE(pre.run(b.build(), only(false, false, false, false, true), kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  CHECK_EQ(reduced_index(pre, x), -1);
  const Index ry = reduced_index(pre, y);
  REQUIRE(ry >= 0);
  CHECK_EQ(q.col_ub[ry], 4.0);
  CHECK_NEAR(q.cost[ry], 3.0, 1e-12);  // x + y = 1 + 3y
  CHECK_NEAR(q.offset, 1.0, 1e-12);
  REQUIRE(q.num_rows() == 1);
  CHECK_NEAR(q.row_ub[0], 11.0, 1e-12);
  std::vector<double> xr(q.num_cols(), 0.0);
  xr[ry] = 3.0;
  const auto xs = pre.postsolve(xr);
  CHECK_NEAR(xs[x], 7.0, 1e-12);
  CHECK_NEAR(xs[y], 3.0, 0);
}

TEST(presolve_integer_doubleton_aggregation) {
  Builder b;
  const Index x = b.col(1.0, 0.0, 9.0, true);
  const Index y = b.col(-1.0, 0.0, 10.0, true);
  const Index z = b.col(1.0, 0.0, 10.0, true);
  b.row(1.0, 1.0, {{x, 1.0}, {y, -2.0}});    // x = 1 + 2y stays integral -> eliminated, y <= 4
  b.row(-kInf, 12.0, {{x, 1.0}, {z, 3.0}});
  b.row(1.0, 1.0, {{y, 2.0}, {z, 3.0}});     // neither 3/2 nor 2/3 integral: kept
  Presolver pre;
  REQUIRE(pre.run(b.build(), only(false, false, false, false, true), kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  CHECK_EQ(reduced_index(pre, x), -1);
  const Index ry = reduced_index(pre, y), rz = reduced_index(pre, z);
  REQUIRE(ry >= 0);
  REQUIRE(rz >= 0);
  CHECK_EQ(q.col_ub[ry], 4.0);
  CHECK_EQ(q.num_rows(), 2);
  std::vector<double> xr(q.num_cols(), 0.0);
  xr[ry] = 2.0;
  CHECK_EQ(pre.postsolve(xr)[x], 5.0);
}

TEST(presolve_column_singleton_substitution) {
  Builder b;
  const Index x1 = b.col(2.0, 0.0, 1.0, true);
  const Index x2 = b.col(3.0, 0.0, 1.0, true);
  const Index s = b.col(1.0, 0.0, 1.0, true);  // only in the partitioning row: a slack
  const Index c = b.col(0.5, 0.0, 4.0);         // continuous singleton with a 2x coefficient
  b.row(1.0, 1.0, {{x1, 1.0}, {x2, 1.0}, {s, 1.0}});
  b.row(3.0, 3.0, {{x1, 1.0}, {x2, 1.0}, {c, 2.0}});
  Presolver pre;
  REQUIRE(pre.run(b.build(), only_subst(), kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  CHECK_EQ(reduced_index(pre, s), -1);
  CHECK_EQ(reduced_index(pre, c), -1);
  REQUIRE(q.num_cols() == 2);
  // s = 1 - x1 - x2 in [0, 1] -> x1 + x2 <= 1 (s <= 1 is implied); c = (3 - x1 - x2) / 2 in [0, 4] -> x1 + x2 <= 3.
  CHECK_NEAR(q.offset, 1.0 + 0.75, 1e-12);
  CHECK_NEAR(q.cost[reduced_index(pre, x1)], 2.0 - 1.0 - 0.25, 1e-12);
  bool found = false;
  for (Index i = 0; i < q.num_rows(); ++i) found = found || (q.row_lb[i] <= 0.0 && q.row_ub[i] == 1.0);
  CHECK(found);
  std::vector<double> xr(2, 0.0);
  xr[reduced_index(pre, x2)] = 1.0;
  const auto xs = pre.postsolve(xr);
  CHECK_EQ(xs[s], 0.0);
  CHECK_NEAR(xs[c], 1.0, 1e-12);
  // An integer singleton whose coefficient does not divide the others stays.
  Builder d;
  const Index y1 = d.col(1.0, 0.0, 3.0, true);
  const Index y2 = d.col(1.0, 0.0, 3.0, true);
  d.row(1.0, 1.0, {{y1, 2.0}, {y2, 3.0}});
  Presolver pre2;
  REQUIRE(pre2.run(d.build(), only_subst(), kQuiet) == PresolveStatus::Reduced);
  CHECK(reduced_index(pre2, y1) >= 0);
  CHECK(reduced_index(pre2, y2) >= 0);
}

TEST(presolve_implied_free_substitution) {
  Builder b;
  const Index x = b.col(1.0, -kInf, kInf);  // free: x = 4 - y - z
  const Index y = b.col(1.0, 0.0, 2.0);
  const Index z = b.col(-1.0, 0.0, 2.0);
  const Index w = b.col(0.0, -1.0, 10.0);  // only in inequalities: stays
  b.row(4.0, 4.0, {{x, 1.0}, {y, 1.0}, {z, 1.0}});
  b.row(-kInf, 3.0, {{x, 1.0}, {y, 2.0}});
  b.row(2.0, 3.0, {{w, 1.0}, {y, 1.0}, {z, 1.0}});
  b.row(-kInf, 5.0, {{w, 1.0}, {x, 1.0}});
  Presolver pre;
  REQUIRE(pre.run(b.build(), only_subst(), kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  CHECK_EQ(reduced_index(pre, x), -1);
  CHECK(reduced_index(pre, w) >= 0);
  CHECK_NEAR(q.offset, 4.0, 1e-12);
  CHECK_EQ(q.num_cols(), 3);
  std::vector<double> xr(q.num_cols(), 0.0);
  xr[reduced_index(pre, y)] = 1.0;
  xr[reduced_index(pre, z)] = 0.5;
  xr[reduced_index(pre, w)] = 0.5;
  CHECK_NEAR(pre.postsolve(xr)[x], 2.5, 1e-12);
}

TEST(presolve_long_equation_singleton_substitution) {
  // Objective-defining row z = sum_k c_k x_k with 1500 entries and a free singleton z (cost 1): z is
  // substituted (the row is longer than kMaxSubstRow) and the row disappears.
  Builder b;
  const int n = 1500;
  std::vector<std::pair<Index, double>> row;
  std::vector<Index> xs;
  for (int k = 0; k < n; ++k) {
    xs.push_back(b.col(0.0, 0.0, 1.0, true));
    row.push_back({xs.back(), (k < 10 ? 1.0 : 150.0) * (1 + k % 7)});  // z: coefficient 1 << 1e-2 * 1050
  }
  const Index z = b.col(1.0, -kInf, kInf);
  row.push_back({z, -1.0});
  b.row(0.0, 0.0, row);
  std::vector<std::pair<Index, double>> cover;
  for (int k = 0; k < 10; ++k) cover.push_back({xs[k], 1.0});
  b.row(3.0, kInf, cover);
  const Model model = b.b.build();
  MipProblem p;
  REQUIRE(MipProblem::from_model(model, &p));
  Presolver pre;
  REQUIRE(pre.run(p, only_subst(), kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  CHECK_EQ(reduced_index(pre, z), -1);
  CHECK_EQ(q.num_rows(), 1);
  CHECK_EQ(q.cost[reduced_index(pre, xs[5])], 6.0);
  std::vector<double> xr(q.num_cols(), 0.0);
  xr[reduced_index(pre, xs[1])] = 1.0;
  xr[reduced_index(pre, xs[6])] = 1.0;
  CHECK_NEAR(pre.postsolve(xr)[z], 2.0 + 7.0, 1e-12);
  // Solve end to end: the three cheapest of x0..x9 (coefficients 1, 2, .., 7, 1, 2, 3) -> 4.
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  const SolveResult r = solve(model, params);
  REQUIRE(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, 4.0, 1e-9);
}

TEST(presolve_singleton_does_not_block_substitution) {
  // 2 y + 3 w + c = 5: the integer singleton y does not qualify (2 does not divide 3); the continuous c
  // (in one more row) is substituted instead.
  Builder b;
  const Index y = b.col(1.0, 0.0, 3.0, true);
  const Index w = b.col(1.0, 0.0, 3.0, true);
  const Index c = b.col(1.0, 0.0, 10.0);
  const Index v = b.col(1.0, 0.0, 10.0);
  b.row(5.0, 5.0, {{y, 2.0}, {w, 3.0}, {c, 1.0}});
  b.row(1.0, kInf, {{c, 1.0}, {v, 1.0}});
  Presolver pre;
  REQUIRE(pre.run(b.build(), only_subst(), kQuiet) == PresolveStatus::Reduced);
  CHECK_EQ(reduced_index(pre, c), -1);
  CHECK(reduced_index(pre, y) >= 0);
  std::vector<double> xr(pre.reduced().num_cols(), 0.0);
  xr[reduced_index(pre, y)] = 1.0;
  xr[reduced_index(pre, w)] = 1.0;
  CHECK_NEAR(pre.postsolve(xr)[c], 0.0, 1e-12);
}

TEST(presolve_substitution_implied_by_other_rows) {
  // x + y - z = 1 with x in [0, 3] (cost 1): the equation alone gives x in [-9, 11], but x + w <= 3 (w in [0, 1])
  // and x - u >= 0 (u in [0, 2]) imply x in [0, 3]: x is implied free, substituted with its cost, and the equation
  // is removed. y and z (cost, bounds not implied) cannot be substituted. Off (subst_implied): x has a cost and
  // bounds of its own, so nothing is substituted.
  for (bool implied : {true, false}) {
    Builder b;
    const Index x = b.col(1.0, 0.0, 3.0);
    const Index y = b.col(1.0, 0.0, 10.0);
    const Index z = b.col(-1.0, 0.0, 10.0);
    const Index w = b.col(-1.0, 0.0, 1.0);
    const Index u = b.col(0.5, 0.0, 2.0);
    b.row(1.0, 1.0, {{x, 1.0}, {y, 1.0}, {z, -1.0}});
    b.row(-kInf, 3.0, {{x, 1.0}, {w, 1.0}});
    b.row(0.0, kInf, {{x, 1.0}, {u, -1.0}});
    b.row(-kInf, 15.0, {{y, 1.0}, {z, 1.0}});
    const MipProblem p = b.build();
    PresolveOptions o = only_subst();
    o.substitution_bounded = false;  // the default
    o.substitution_implied = implied;
    Presolver pre;
    REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
    const MipProblem& q = pre.reduced();
    CHECK_EQ(reduced_index(pre, x) < 0, implied);
    CHECK_EQ(q.num_rows(), implied ? 3 : 4);
    CHECK_EQ(pre.stats().subst_implied, implied ? 1 : 0);
    if (!implied) continue;
    // x = 1 - y + z: its cost goes to the offset and to y and z.
    CHECK_NEAR(q.offset, 1.0, 1e-12);
    CHECK_NEAR(q.cost[reduced_index(pre, y)], 0.0, 1e-12);
    CHECK_NEAR(q.cost[reduced_index(pre, z)], 0.0, 1e-12);
    // x + w <= 3 -> -y + z + w <= 2 and x - u >= 0 -> -y + z - u >= -1 keep x in [0, 3].
    std::vector<double> xr(q.num_cols(), 0.0);
    xr[reduced_index(pre, y)] = 2.0;
    xr[reduced_index(pre, z)] = 3.0;
    xr[reduced_index(pre, w)] = 1.0;
    xr[reduced_index(pre, u)] = 1.0;
    CHECK(q.max_violation(xr) <= 1e-12);
    const auto xs = pre.postsolve(xr);
    CHECK_NEAR(xs[x], 2.0, 1e-12);
    CHECK(p.max_violation(xs) <= 1e-12);
    xr[reduced_index(pre, z)] = 5.0;  // x = 4: violates the first of the two rows in the reduced problem as well
    CHECK(q.max_violation(xr) > 0.5);
  }
}

TEST(presolve_substitution_fill_limit) {
  // x + y1 + y2 + y3 = 4 with x in [0, 5] (continuous, no cost) also in x - z1 <= 5 and x - z2 >= -1: substituting
  // x keeps the equation (as y1 + y2 + y3 <= 4: x >= 0 is not implied) and adds y1..y3 to both rows, 6 entries
  // for x's 3: net +3. The y's (costs, bounds not implied) are not substituted. Allowed with the default
  // substitution_fill (8), also with probing (after its first pass: a round more), not with 0 or 2; x integer
  // (with integer y's and z's), or x with a variable bound x <= 5 w (w binary): not at all.
  for (int variant = 0; variant < 6; ++variant) {
    const int fill = variant == 1 ? 0 : (variant == 2 ? 2 : 8);
    const bool integer = variant == 4, vbound = variant == 5;
    Builder b;
    const Index x = b.col(0.0, 0.0, 5.0, integer);
    std::vector<Index> y, z;
    for (int k = 0; k < 3; ++k) y.push_back(b.col(1.0, 0.0, 2.0, integer));
    for (int k = 0; k < 2; ++k) z.push_back(b.col(-1.0, 0.0, 1.0, integer));
    b.row(4.0, 4.0, {{x, 1.0}, {y[0], 1.0}, {y[1], 1.0}, {y[2], 1.0}});
    b.row(-kInf, 5.0, {{x, 1.0}, {z[0], -1.0}});
    b.row(-1.0, kInf, {{x, 1.0}, {z[1], -1.0}});
    b.row(-kInf, 3.0, {{y[0], 1.0}, {z[0], 1.0}});
    b.row(-kInf, 3.0, {{y[1], 1.0}, {z[1], 1.0}});
    b.row(-kInf, 3.0, {{y[2], 1.0}, {z[0], 1.0}});
    if (vbound) b.row(-kInf, 0.0, {{x, 1.0}, {b.col(1.0, 0.0, 1.0, true), -5.0}});
    const MipProblem p = b.build();
    PresolveOptions o = only_subst();
    o.substitution_bounded = false;
    o.substitution_fill = fill;
    o.probing = variant == 3;
    Presolver pre;
    REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
    const MipProblem& q = pre.reduced();
    const bool subst = fill >= 3 && !integer && !vbound;
    CHECK_EQ(reduced_index(pre, x) < 0, subst);
    CHECK_EQ(pre.stats().subst_fill, subst ? 1 : 0);
    CHECK_EQ(q.num_rows(), vbound ? 7 : 6);
    CHECK_EQ(q.A.nnz(), p.A.nnz() + (subst ? 3 : 0));
    if (!subst) continue;
    // The equation stays as y1 + y2 + y3 <= 4 (x >= 0); x <= 5 is implied by it.
    std::vector<double> xr(q.num_cols(), 0.0);
    for (Index k : y) xr[reduced_index(pre, k)] = 2.0;  // x = -2
    CHECK(q.max_violation(xr) > 1.0);
    xr[reduced_index(pre, y[0])] = 0.0;  // x = 0
    CHECK(q.max_violation(xr) <= 1e-12);
    const auto xs = pre.postsolve(xr);
    CHECK_NEAR(xs[x], 0.0, 1e-12);
    CHECK(p.max_violation(xs) <= 1e-12);
  }
}

TEST(presolve_dual_bound_keeps_integral_value) {
  // makespan C >= s_i + p_i with C's cost > 0: dual bound strengthening gives C <= max(ub_s + p) = 19 exactly
  // (in the first round): no 1e-9 relative margin above an integral value.
  Builder b;
  const Index s1 = b.col(0.0, 0.0, 10.0, true);
  const Index s2 = b.col(0.0, 2.0, 12.0, true);
  const Index cmax = b.col(1.0, 0.0, kInf);
  b.row(4.0, kInf, {{cmax, 1.0}, {s1, -1.0}});
  b.row(7.0, kInf, {{cmax, 1.0}, {s2, -1.0}});
  b.row(-kInf, 15.0, {{s1, 1.0}, {s2, 1.0}});
  b.row(-3.0, 3.0, {{s1, 1.0}, {s2, -1.0}});  // locks s both ways (no dual fixing)
  PresolveOptions o = only(false, false, false, true, false);
  o.implied_int = false;
  o.max_rounds = 1;  // later rounds keep shrinking the bounds
  Presolver pre;
  REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
  const Index rc = reduced_index(pre, cmax);
  REQUIRE(rc >= 0);
  const double ub = pre.reduced().col_ub[rc];
  CHECK_EQ(ub, 19.0);
}

TEST(implied_integers_primal_chain) {
  // Inventory chain s_t = s_{t-1} + x_t - d_t (integers x, integral d): every s_t is implied integer by the
  // iterated primal rule; u = 0.5 x_1 + s_1 is not (non-integral ratio), nor is f in an inequality only.
  Builder b;
  std::vector<Index> x, st;
  for (int t = 0; t < 4; ++t) x.push_back(b.col(1.0, 0.0, 10.0, true));
  for (int t = 0; t < 4; ++t) st.push_back(b.col(0.5, 0.0, 30.5));
  const Index u = b.col(1.0, 0.0, 100.0);
  const Index f = b.col(1.0, 0.0, 100.0);
  for (int t = 0; t < 4; ++t) {
    std::vector<std::pair<Index, double>> r = {{st[t], 1.0}, {x[t], -1.0}};
    if (t > 0) r.push_back({st[t - 1], -1.0});
    b.row(-(t + 1.0), -(t + 1.0), r);
  }
  b.row(0.0, 0.0, {{u, 1.0}, {x[0], -0.5}, {st[0], -1.0}});
  b.row(1.5, kInf, {{f, 1.0}, {x[1], 1.0}, {u, 1.0}});
  const MipProblem p = b.build();
  ImpliedIntStats is;
  const std::vector<char> impl = detect_implied_integers(p, false, 1e-9, &is);
  for (int t = 0; t < 4; ++t) CHECK(impl[st[t]]);
  CHECK(!impl[u]);
  CHECK(!impl[f]);
  for (int t = 0; t < 4; ++t) CHECK(!impl[x[t]]);
  CHECK_EQ(is.primal, 4);
  CHECK_EQ(is.dual, 0);
  // mark_implied_integers rounds the bounds (s_t <= 30).
  MipProblem q = p;
  CHECK_EQ(mark_implied_integers(q, false), 4);
  CHECK_EQ(q.col_ub[st[0]], 30.0);
  CHECK(q.is_implied_int(st[3]) && !q.is_implied_int(u) && !q.is_int[st[3]]);
}

TEST(implied_integers_dual_rule_makespan) {
  // C >= s_i + p_i (integral p, integer s): only inequalities, so only the dual rule finds C. With a
  // fractional p (2.5) the dual rule does not apply.
  for (int frac = 0; frac < 2; ++frac) {
    Builder b;
    const Index s1 = b.col(0.0, 0.0, 10.0, true);
    const Index s2 = b.col(0.0, 0.0, 10.0, true);
    const Index cmax = b.col(1.0, 0.0, kInf);
    b.row(frac ? 2.5 : 3.0, kInf, {{cmax, 1.0}, {s1, -1.0}});
    b.row(4.0, kInf, {{cmax, 1.0}, {s2, -1.0}});
    b.row(-kInf, 1.0, {{s1, 1.0}, {s2, -1.0}});
    const MipProblem p = b.build();
    CHECK(!detect_implied_integers(p, false)[cmax]);
    ImpliedIntStats is;
    CHECK_EQ(detect_implied_integers(p, true, 1e-9, &is)[cmax] != 0, frac == 0);
    CHECK_EQ(is.dual, frac ? 0 : 1);
    // Through presolve: the flag reaches the reduced problem (unless presolve removes C).
    Presolver pre;
    PresolveOptions o = only(false, false, false, false, false);
    REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
    const Index rc = reduced_index(pre, cmax);
    REQUIRE(rc >= 0);
    CHECK_EQ(pre.reduced().is_implied_int(rc), frac == 0);
    CHECK_EQ(pre.stats().implied_int, frac ? 0 : 1);
    o.implied_int_dual = false;
    Presolver pre2;
    REQUIRE(pre2.run(p, o, kQuiet) == PresolveStatus::Reduced);
    CHECK(!pre2.reduced().is_implied_int(reduced_index(pre2, cmax)));
  }
}

TEST(implied_integers_fractional_start_stays_feasible) {
  // An implied integer is never required to be integral: a start with a fractional makespan (feasible)
  // crushes to a feasible point of the reduced problem, and the solve finds the optimum 4 (s = 0, w = 1).
  Builder b;
  const Index s1 = b.col(0.0, 0.0, 10.0, true);
  const Index s2 = b.col(0.0, 0.0, 10.0, true);
  const Index cmax = b.col(1.0, 0.0, 40.0);
  const Index w = b.col(0.0, 0.0, 1.0, true);
  b.row(3.0, kInf, {{cmax, 1.0}, {s1, -1.0}});
  b.row(4.0, kInf, {{cmax, 1.0}, {s2, -1.0}});
  b.row(1.0, kInf, {{s1, 1.0}, {s2, 1.0}, {w, 1.0}});
  b.row(-kInf, 1.0, {{s1, 1.0}, {w, 1.0}});
  const Model model = b.b.build();
  MipProblem p;
  REQUIRE(MipProblem::from_model(model, &p));
  Presolver pre;
  PresolveOptions o = only(false, false, false, false, false);
  REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
  REQUIRE(pre.stats().implied_int >= 1);
  const std::vector<double> start = {1.0, 2.0, 7.25, 0.0};
  CHECK(p.max_violation(start) <= 1e-9);
  CHECK(pre.reduced().max_violation(pre.crush(start)) <= 1e-9);
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  const SolveResult r = solve(model, params, start);
  REQUIRE(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, 4.0, 1e-9);
}

TEST(presolve_parallel_columns) {
  Builder b;
  const Index x1 = b.col(2.0, 0.0, 1.0, true);
  const Index x2 = b.col(2.0, 0.0, 1.0, true);   // same column and cost as x1: merged into y in [0, 2]
  const Index x3 = b.col(-2.0, 0.0, 1.0, true);  // A_3 = -A_1, c_3 = -c_1: merged too (y = x1 - x3)
  const Index x4 = b.col(3.0, 0.0, 1.0, true);   // other cost: kept
  const Index c1 = b.col(1.0, 0.0, 2.0);
  const Index c2 = b.col(0.5, 1.0, 3.0);         // A = 0.5 A_c1, c = 0.5 c_c1
  b.row(-kInf, 1.5, {{x1, 1.0}, {x2, 1.0}, {x3, -1.0}, {x4, 1.0}, {c1, 2.0}, {c2, 1.0}});
  b.row(1.0, kInf, {{x1, 2.0}, {x2, 2.0}, {x3, -2.0}, {x4, 2.0}, {c1, -2.0}, {c2, -1.0}});
  PresolveOptions o = only(false, false, false, false, false);
  o.parallel_cols = true;
  Presolver pre;
  REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  CHECK_EQ(q.num_cols(), 3);
  CHECK_EQ(pre.stats().parallel_cols, 3);
  const Index ry = reduced_index(pre, x1), rc = reduced_index(pre, c1);
  REQUIRE(ry >= 0);
  REQUIRE(rc >= 0);
  CHECK_EQ(q.col_lb[ry], -1.0);
  CHECK_EQ(q.col_ub[ry], 2.0);
  CHECK_NEAR(q.col_lb[rc], 0.5, 1e-12);
  CHECK_NEAR(q.col_ub[rc], 3.5, 1e-12);
  for (double y : {-1.0, 0.0, 1.0, 2.0}) {
    std::vector<double> xr(q.num_cols(), 0.0);
    xr[ry] = y;
    xr[rc] = 2.25;
    const auto xs = pre.postsolve(xr);
    CHECK_EQ(xs[x1] + xs[x2] - xs[x3], y);
    for (Index j : {x1, x2, x3}) CHECK(xs[j] == 0.0 || xs[j] == 1.0);
    CHECK_NEAR(xs[c1] + 0.5 * xs[c2], 2.25, 1e-12);
    CHECK(xs[c1] >= 0.0 && xs[c1] <= 2.0 && xs[c2] >= 1.0 && xs[c2] <= 3.0);
  }
}

TEST(presolve_dual_aggregation) {
  // Facilities y0 (aggregated row x0k <= 4 y0) and y1 (rows x1k <= y1) cover four clients: x0k + x1k >= 1.
  PresolveOptions o = only(false, false, false, false, false);
  o.dual_aggregation = true;
  {
    Builder b;
    const Index y0 = b.col(3.0, 0.0, 1.0, true), y1 = b.col(4.0, 0.0, 1.0, true);
    std::vector<Index> x0, x1;
    for (int k = 0; k < 4; ++k) x0.push_back(b.col(0.0, 0.0, 1.0, true)), x1.push_back(b.col(k == 0 ? -0.5 : 0.0, 0.0, 1.0, true));
    std::vector<std::pair<Index, double>> agg{{y0, -4.0}};
    for (int k = 0; k < 4; ++k) agg.push_back({x0[k], 1.0});
    b.row(-kInf, 0.0, agg);
    for (int k = 0; k < 4; ++k) b.row(0.0, kInf, {{y1, 1.0}, {x1[k], -1.0}});  // x1k <= y1 as a >= row
    for (int k = 0; k < 4; ++k) b.row(1.0, kInf, {{x0[k], 1.0}, {x1[k], 1.0}});
    Presolver pre;
    REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
    CHECK_EQ(pre.stats().dual_aggregations, 8);
    CHECK_EQ(pre.reduced().num_cols(), 2);
    // y1's cost absorbs x10's -0.5.
    CHECK_NEAR(pre.reduced().cost[reduced_index(pre, y1)], 3.5, 1e-12);
    std::vector<double> xr(2, 0.0);
    xr[reduced_index(pre, y0)] = 1.0;
    const auto xs = pre.postsolve(xr);
    for (int k = 0; k < 4; ++k) CHECK_EQ(xs[x0[k]], 1.0), CHECK_EQ(xs[x1[k]], 0.0);
  }
  {
    // Not aggregated: x0 has a positive cost; x1's row does not hold at y = 1 for all x (2 y covers 3 columns);
    // x4 has a second up-lock; x5's row is an equation.
    Builder b;
    const Index y = b.col(1.0, 0.0, 1.0, true);
    const Index x0 = b.col(1.0, 0.0, 1.0, true);
    b.row(-kInf, 0.0, {{x0, 1.0}, {y, -1.0}});
    const Index x1 = b.col(0.0, 0.0, 1.0, true), x2 = b.col(0.0, 0.0, 1.0, true), x3 = b.col(0.0, 0.0, 1.0, true);
    b.row(-kInf, 0.0, {{x1, 1.0}, {x2, 1.0}, {x3, 1.0}, {y, -2.0}});
    const Index x4 = b.col(0.0, 0.0, 1.0, true);
    b.row(-kInf, 0.0, {{x4, 1.0}, {y, -1.0}});
    b.row(-kInf, 1.0, {{x4, 1.0}, {x0, 1.0}});
    const Index x5 = b.col(0.0, 0.0, 1.0, true), z = b.col(0.0, 0.0, 1.0, true);
    b.row(0.0, 0.0, {{x5, 1.0}, {z, 1.0}, {y, -1.0}});
    for (Index x : {x0, x1, x2, x3, x4, x5}) b.row(1.0, kInf, {{x, 1.0}, {z, 1.0}});
    Presolver pre;
    REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
    CHECK_EQ(pre.stats().dual_aggregations, 0);
  }
}

TEST(presolve_dominated_columns) {
  Builder b;
  const Index z = b.col(0.0, 0.0, 50.0, true);
  const Index x1 = b.col(0.0, 0.0, 8.0, true);   // dominated by x2: cheaper capacity use, same in the link row
  const Index x2 = b.col(0.0, 0.0, 50.0, true);
  const Index y = b.col(1.0, 0.0, 10.0);         // continuous: dominated by w (unbounded, cheaper)
  const Index w = b.col(0.5, 0.0, kInf);
  const Index v = b.col(-1.0, 0.0, 10.0);
  b.row(-kInf, 10000.0, {{x1, 1200.0}, {x2, 11.0}});
  b.row(-31.0, 0.0, {{z, -1.0}, {x1, 1.0}, {x2, 1.0}});  // x1 > 0 needs x2 = 50, then x1 <= z - 50 <= 0
  b.row(3.0, kInf, {{y, 1.0}, {w, 1.0}, {v, -1.0}});
  b.row(-kInf, 4.0, {{v, 1.0}, {z, 0.1}});
  PresolveOptions o = only(false, false, false, false, false);
  o.dominated_cols = true;
  Presolver pre;
  REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
  CHECK(pre.stats().dominated >= 2);
  CHECK_EQ(reduced_index(pre, x1), -1);
  CHECK_EQ(reduced_index(pre, y), -1);
  const auto xs = pre.postsolve(std::vector<double>(pre.reduced().num_cols(), 0.0));
  CHECK_EQ(xs[x1], 0.0);
  CHECK_EQ(xs[y], 0.0);
}

TEST(presolve_dominated_columns_set_cover) {
  // x1 covers a subset of x2's rows at no lower cost: with x2 = 1 every row of x1 is covered, so x1 = 0.
  Builder b;
  const Index x1 = b.col(3.0, 0.0, 1.0, true);
  const Index x2 = b.col(2.0, 0.0, 1.0, true);
  const Index x3 = b.col(1.0, 0.0, 1.0, true);
  const Index x4 = b.col(1.0, 0.0, 1.0, true);
  b.row(1.0, kInf, {{x1, 1.0}, {x2, 1.0}, {x3, 1.0}});
  b.row(1.0, kInf, {{x1, 1.0}, {x2, 1.0}, {x4, 1.0}});
  b.row(1.0, kInf, {{x2, 1.0}, {x3, 1.0}, {x4, 1.0}});
  PresolveOptions o = only(false, false, false, false, false);
  o.dominated_cols = true;
  Presolver pre;
  REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
  CHECK_EQ(reduced_index(pre, x1), -1);
  const auto xs = pre.postsolve(std::vector<double>(pre.reduced().num_cols(), 1.0));
  CHECK_EQ(xs[x1], 0.0);
}

TEST(presolve_probing_continuous_bounds) {
  // Disjunction s2 >= s1 + 10 or s1 >= s2 + 20 (big-M on y): both settings of y imply cmax >= 30.
  Builder b;
  const Index s1 = b.col(0.0, 0.0, 1000.0);
  const Index s2 = b.col(0.0, 0.0, 1000.0);
  const Index y = b.col(0.0, 0.0, 1.0, true);
  const Index cmax = b.col(1.0, 20.0, 1000.0);
  b.row(-990.0, kInf, {{s2, 1.0}, {s1, -1.0}, {y, -1000.0}});  // s2 - s1 >= 10 - 1000 (1 - y)
  b.row(20.0, kInf, {{s1, 1.0}, {s2, -1.0}, {y, 1000.0}});     // s1 - s2 >= 20 - 1000 y
  b.row(10.0, kInf, {{cmax, 1.0}, {s1, -1.0}});
  b.row(20.0, kInf, {{cmax, 1.0}, {s2, -1.0}});
  Presolver pre;
  REQUIRE(pre.run(b.build(), only_probing(), kQuiet) == PresolveStatus::Reduced);
  const Index rc = reduced_index(pre, cmax);
  REQUIRE(rc >= 0);
  CHECK(pre.reduced().col_lb[rc] >= 30.0 - 1e-6);
}

TEST(presolve_gcd_tightening) {
  Builder b;
  const Index x = b.col(-1.0, 0.0, 10.0, true);
  const Index y = b.col(-1.0, 0.0, 10.0, true);
  const Index z = b.col(-1.0, 0.0, 10.0, true);
  b.row(-kInf, 5.0, {{x, 2.0}, {y, 4.0}});
  b.row(-7.0, kInf, {{y, -3.0}, {z, -6.0}});
  PresolveOptions o = only(false, true, false, false, false);
  Presolver pre;
  REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  REQUIRE(q.num_rows() == 2);
  CHECK_EQ(q.row_ub[0], 4.0);
  CHECK_EQ(q.row_lb[1], -6.0);
  Builder c;
  const Index u = c.col(0.0, 0.0, 10.0, true);
  const Index v = c.col(0.0, 0.0, 10.0, true);
  c.row(3.0, 3.0, {{u, 2.0}, {v, 4.0}});
  Presolver pre2;
  CHECK(pre2.run(c.build(), o, kQuiet) == PresolveStatus::Infeasible);
}

TEST(presolve_dual_bound_strengthening) {
  // y (cost >= 0) is only locked downwards by 25 y >= 10 x1 + 20 x2 + 15 x3: y never needs to exceed 2.
  // z (cost <= 0) only locked upwards by z + x1 <= 7.5 (x1 <= 1): z >= 6.5 is always possible.
  Builder b;
  const Index x1 = b.col(-1.0, 0.0, 1.0, true);
  const Index x2 = b.col(-2.0, 0.0, 1.0, true);
  const Index x3 = b.col(-3.0, 0.0, 1.0, true);
  const Index y = b.col(1.0, 0.0, kInf, true);
  const Index z = b.col(-1.0, 0.0, 100.0);
  b.row(0.0, kInf, {{y, 25.0}, {x1, -10.0}, {x2, -20.0}, {x3, -15.0}});
  b.row(-kInf, 7.5, {{z, 1.0}, {x1, 1.0}});
  b.row(-kInf, 2.0, {{x1, 1.0}, {x2, 1.0}, {x3, 1.0}, {z, 0.0}});
  PresolveOptions o = only(false, false, false, true, false);
  Presolver pre;
  const Model model = b.b.build();
  MipProblem p;
  REQUIRE(MipProblem::from_model(model, &p));
  REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
  CHECK(pre.stats().dual_bounds >= 2);
  const Index ry = reduced_index(pre, y), rz = reduced_index(pre, z);
  if (ry >= 0) CHECK_EQ(pre.reduced().col_ub[ry], 2.0);
  if (rz >= 0) CHECK(pre.reduced().col_lb[rz] >= 6.5 - 1e-6);
  // Round trip through the solver: x2 = x3 = 1, y = 2, z = 7.5.
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  const SolveResult r1 = solve(model, params);
  CHECK(r1.status == Status::Optimal);
  CHECK_NEAR(r1.objective, -10.5, 1e-6);
}

TEST(presolve_clique_extension) {
  // Packing row x1 + x2 + x3 <= 1; x4 conflicts with x1, x2 (pairwise rows) and with x3 (knapsack 3 x3 + 3 x4 <= 4).
  Builder b;
  std::vector<Index> x;
  for (int k = 0; k < 6; ++k) x.push_back(b.col(-1.0 - k, 0.0, 1.0, true));
  b.row(-kInf, 1.0, {{x[0], 1.0}, {x[1], 1.0}, {x[2], 1.0}});
  b.row(-kInf, 1.0, {{x[0], 1.0}, {x[3], 1.0}});
  b.row(0.0, 1.0, {{x[1], 1.0}, {x[3], 1.0}});
  b.row(-kInf, 4.0, {{x[2], 3.0}, {x[3], 3.0}, {x[4], 1.0}});
  // Partitioning row x4 + x5 = 1 (0-based x[4], x[5]); x[0] conflicts with both: x[0] = 0.
  b.row(1.0, 1.0, {{x[4], 1.0}, {x[5], 1.0}});
  b.row(-kInf, 1.0, {{x[0], 1.0}, {x[4], 1.0}});
  b.row(-kInf, 0.0, {{x[0], 1.0}, {x[5], 1.0}, {x[1], -1.0}});  // x0 + x5 <= x1 <= 1 - x0 ... (x0 = x5 = 1 infeasible)
  MipProblem p = b.build();
  CliqueExtendStats cs;
  REQUIRE(extend_cliques(p, 1000000, &cs));
  CHECK(cs.extended >= 1);
  CHECK(cs.dominated >= 2);  // x0 + x3 <= 1 and x1 + x3 <= 1 lie in the extended row
  CHECK_EQ(cs.fixed, 1);
  CHECK_EQ(p.col_ub[x[0]], 0.0);
  // The extended row x0 + x1 + x2 + x3 <= 1 exists.
  const SparseMatrix R = p.A.transpose();
  bool found = false;
  for (Index i = 0; i < p.num_rows(); ++i) {
    if (R.end(i) - R.begin(i) == 4 && p.row_ub[i] == 1.0) found = true;
  }
  CHECK(found);
  // End to end: same optimum as without presolve.
  Builder c;
  for (int k = 0; k < 6; ++k) c.col(-1.0 - k, 0.0, 1.0, true);
  c.row(-kInf, 1.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}});
  c.row(-kInf, 1.0, {{0, 1.0}, {3, 1.0}});
  c.row(0.0, 1.0, {{1, 1.0}, {3, 1.0}});
  c.row(-kInf, 4.0, {{2, 3.0}, {3, 3.0}, {4, 1.0}});
  c.row(1.0, 1.0, {{4, 1.0}, {5, 1.0}});
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  const Model model = c.b.build();
  const SolveResult r1 = solve(model, params);
  params.presolve = false;
  const SolveResult r2 = solve(model, params);
  CHECK(r1.status == Status::Optimal && r2.status == Status::Optimal);
  CHECK_NEAR(r1.objective, r2.objective, 1e-9);
}

TEST(presolve_probing) {
  Builder b;
  const Index x = b.col(1.0, 0.0, 1.0, true);
  const Index y = b.col(-1.0, 0.0, 1.0, true);
  const Index z = b.col(2.0, 0.0, 1.0, true);
  const Index u = b.col(1.0, 0.0, 1.0, true);
  const Index v = b.col(1.0, 0.0, 1.0, true);
  const Index f1 = b.col(1.0, 0.0, 1.0);  // continuous flows with f1 + f2 = 2 x
  const Index f2 = b.col(-1.0, 0.0, 1.0);
  b.row(-kInf, 0.0, {{x, 1.0}, {y, -1.0}});            // x <= y
  b.row(1.0, kInf, {{x, 1.0}, {y, -1.0}, {z, 2.0}});   // y = 1 & x = 0 forces z = 1 ...
  b.row(-kInf, 1.0, {{y, 1.0}, {z, 1.0}, {u, 1.0}});   // ... while y + z <= 1
  b.row(1.0, 1.0, {{x, 1.0}, {v, 1.0}, {u, 0.0}});      // v = 1 - x
  b.row(0.0, 0.0, {{f1, 1.0}, {f2, 1.0}, {x, -2.0}});
  b.row(-kInf, 3.0, {{u, 1.0}, {v, 1.0}, {z, 1.0}, {y, 1.0}});
  Presolver pre;
  REQUIRE(pre.run(b.build(), only_probing(), kQuiet) == PresolveStatus::Reduced);
  CHECK(pre.stats().probing_fixed + pre.stats().probing_equivs > 0);
  // x <= y and (y = 1 -> x = 1 or z = 1, y + z <= 1): x = y. v = 1 - x, f1 = f2 = x.
  const MipProblem& q = pre.reduced();
  CHECK(q.num_cols() <= 3);
  std::vector<double> xr(q.num_cols(), 0.0);
  const Index rx = reduced_index(pre, x);
  if (rx >= 0) xr[rx] = 1.0;
  const auto xs = pre.postsolve(xr);
  if (rx >= 0) {
    CHECK_EQ(xs[y], 1.0);
    CHECK_EQ(xs[v], 0.0);
    CHECK_NEAR(xs[f1], 1.0, 1e-9);
    CHECK_NEAR(xs[f2], 1.0, 1e-9);
  }
  // x = 1 is infeasible: probing fixes x = 0.
  Builder c;
  const Index a = c.col(-1.0, 0.0, 1.0, true);
  const Index d = c.col(0.0, 0.0, 1.0, true);
  const Index e = c.col(0.0, 0.0, 1.0, true);
  c.row(-kInf, 0.0, {{a, 1.0}, {d, -1.0}});   // a <= d
  c.row(-kInf, 0.0, {{a, 1.0}, {e, -1.0}});   // a <= e
  c.row(-kInf, 1.0, {{d, 1.0}, {e, 1.0}});    // d + e <= 1
  Presolver pre2;
  REQUIRE(pre2.run(c.build(), only_probing(), kQuiet) == PresolveStatus::Reduced);
  CHECK_EQ(reduced_index(pre2, a), -1);
  CHECK_EQ(pre2.postsolve(std::vector<double>(pre2.reduced().num_cols(), 0.0))[a], 0.0);
}

TEST(presolve_everything_removed_solve) {
  // Solved entirely by presolve; the solver must still report the optimum.
  ModelBuilder b;
  const Index x = b.add_col("x", 1.0, 0.0, 10.0, VarType::Integer);
  const Index y = b.add_col("y", 2.0, 0.0, 10.0);
  const Index r = b.add_row("r", 2.5, kInf);
  b.add_coef(r, x, 1.0);
  const Index s = b.add_row("s", 1.0, 1.0);
  b.add_coef(s, y, 4.0);
  b.model().obj_offset = 1.0;
  Model m = b.build();
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  SolveResult res = solve(m, params);
  REQUIRE(res.status == Status::Optimal);
  CHECK_NEAR(res.objective, 3.0 + 0.5 + 1.0, 1e-9);
  CHECK_NEAR(res.x[0], 3.0, 1e-9);
  CHECK_NEAR(res.x[1], 0.25, 1e-9);
}

namespace {

// Random small MILPs seeded with structures that trigger every reduction.
Model random_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  const bool big = uni(0, 4) == 0;
  const int n = big ? uni(10, 16) : uni(2, 9), m = big ? uni(6, 14) : uni(1, 8);
  const double denom = uni(0, 3) == 0 ? uni(3, 7) : 1.0;  // non-dyadic coefficients stress numerics
  const bool anchored = uni(0, 4) != 0;  // rows built around a point within the column bounds
  std::vector<double> x0;
  for (int j = 0; j < n; ++j) {
    const int kind = uni(0, 9);
    VarType t = kind < 4 ? VarType::Continuous : (kind < 7 ? VarType::Integer : VarType::Binary);
    double lb = uni(-3, 2), ub = lb + uni(0, 8);
    if (t == VarType::Binary) lb = 0, ub = 1;
    if (uni(0, 9) == 0) lb = -kInf;
    if (uni(0, 9) == 0) ub = kInf;
    if (uni(0, 14) == 0 && is_finite(lb)) ub = lb;  // fixed
    if (t == VarType::Continuous && uni(0, 3) == 0 && is_finite(lb) && is_finite(ub)) {
      lb += 0.5 * uni(0, 1);
      ub = std::max(lb, ub - 0.25 * uni(0, 2));
    }
    b.add_col("x" + std::to_string(j), uni(-6, 6) * (uni(0, 4) ? 1.0 : 0.5), lb, ub, t);
    const double lo = is_finite(lb) ? lb : (is_finite(ub) ? ub - 3 : -1), hi = is_finite(ub) ? ub : lo + 3;
    double v = lo + (hi - lo) * uni(0, 4) / 4.0;
    if (t != VarType::Continuous) v = std::floor(v);
    x0.push_back(v);
  }
  for (int i = 0; i < m; ++i) {
    const int kind = uni(0, 11);
    std::vector<std::pair<Index, double>> coefs;
    if (kind == 0) {  // singleton
      coefs.push_back({uni(0, n - 1), uni(1, 4) * (uni(0, 1) ? 1.0 : -1.0)});
    } else if (kind <= 2) {  // doubleton
      Index a = uni(0, n - 1), c = uni(0, n - 1);
      if (a == c) c = (c + 1) % n;
      coefs.push_back({a, uni(1, 3) / denom});
      coefs.push_back({c, -static_cast<double>(uni(1, 4))});
    } else if (kind == 3) {  // big-M: x_a <= M x_c
      Index a = uni(0, n - 1), c = uni(0, n - 1);
      if (a == c) c = (c + 1) % n;
      coefs.push_back({a, 1.0});
      coefs.push_back({c, -static_cast<double>(uni(10, 100))});
    } else {
      for (int j = 0; j < n; ++j) {
        if (uni(0, 2) == 0) coefs.push_back({j, uni(-5, 5) / (uni(0, 1) ? denom : 1.0)});
      }
    }
    double act = 0.0, act0 = 0.0;
    for (auto& [j, v] : coefs) act += v, act0 += v * x0[j];
    double lb = -kInf, ub = kInf;
    const int sense = uni(0, 5);
    double rhs = std::round(act * 0.3) + uni(-4, 6);
    if (anchored) rhs = act0 + (sense <= 1 ? uni(0, 3) : (sense <= 3 ? 0 : (sense == 4 ? 0 : uni(0, 2))));
    if (kind == 3) {
      ub = anchored ? std::max(0.0, act0) : 0.0;
    } else if (sense <= 1) {
      ub = rhs;
    } else if (sense <= 3) {
      lb = rhs - uni(0, 6);
    } else if (sense == 4) {
      lb = ub = (kind <= 2 && !anchored ? uni(-3, 3) : rhs);
    } else {
      lb = rhs - uni(0, 8);
      ub = rhs;
    }
    const Index r = b.add_row("r" + std::to_string(i), lb, ub);
    for (auto& [j, v] : coefs) b.add_coef(r, j, v);
    if (uni(0, 6) == 0 && coefs.size() > 1) {  // parallel copy
      const double s = uni(0, 1) ? 2.0 : -0.5;
      const Index r2 = b.add_row("p" + std::to_string(i), s > 0 ? lb * s : ub * s + uni(0, 2) * s,
                                 s > 0 ? ub * s - uni(0, 2) : lb * s);
      for (auto& [j, v] : coefs) b.add_coef(r2, j, v * s);
    }
  }
  b.model().obj_offset = uni(-3, 3);
  if (uni(0, 1)) b.model().sense = ObjSense::Maximize;
  return b.build();
}

// Converts an internal (minimization) problem back into a user model.
Model to_model(const MipProblem& q) {
  Model m;
  m.obj = q.cost;
  m.obj_offset = q.offset;
  m.col_lb = q.col_lb;
  m.col_ub = q.col_ub;
  m.row_lb = q.row_lb;
  m.row_ub = q.row_ub;
  m.A = q.A;
  for (Index j = 0; j < q.num_cols(); ++j) {
    m.col_type.push_back(q.is_int[j] ? VarType::Integer : VarType::Continuous);
    m.col_names.push_back("c" + std::to_string(j));
  }
  for (Index i = 0; i < q.num_rows(); ++i) m.row_names.push_back("r" + std::to_string(i));
  return m;
}

bool compatible(Status a, Status b) {
  if (a == b) return true;
  auto unb = [](Status s) { return s == Status::Unbounded || s == Status::InfeasibleOrUnbounded; };
  auto inf = [](Status s) { return s == Status::Infeasible || s == Status::InfeasibleOrUnbounded; };
  return (unb(a) && unb(b)) || (inf(a) && inf(b));
}

PresolveStats g_stats;  // reductions applied by the randomized tests (coverage report)
int g_numeric = 0;      // cases skipped because the LP solver reported numerical trouble
int g_tolerance = 0;    // cases whose objectives differ only through the feasibility tolerances (tolerance_level)

// Two optimal objectives beyond the comparison tolerance still agree when the better point is not exactly
// feasible (it uses the 1e-6 feasibility or integrality tolerance, e.g. a binary at 1e-7 opening a big-M row)
// and gains at most 1e-4 relative: such a point does not prove that the other solve missed a solution.
// An exactly feasible better point does, and stays a failure.
bool tolerance_level(const Model& m, const SolveResult& a, const SolveResult& b) {
  if (!a.has_solution || !b.has_solution) return false;
  if (std::abs(a.objective - b.objective) > 1e-4 * std::max(1.0, std::abs(a.objective))) return false;
  const bool a_better = (m.sense == ObjSense::Minimize) == (a.objective < b.objective);
  return m.violation(a_better ? a.x : b.x).max() > 1e-9;
}

void print_coverage(const char* name) {
  std::printf("  %s reductions: %lld aggregations, %lld substitutions (%lld implied free by other rows), %lld parallel "
              "cols, %lld dominated, probing %lld fixed / %lld bounds / %lld equivs / %lld lifts, cliques %lld extended / "
              "%lld dominated / %lld fixed, %lld rows sparsified, %lld dual aggregations, %lld columns rescaled\n",
              name, g_stats.aggregations, g_stats.substitutions, g_stats.subst_implied, g_stats.parallel_cols, g_stats.dominated,
              g_stats.probing_fixed, g_stats.probing_bounds, g_stats.probing_equivs, g_stats.probing_lifts,
              g_stats.clique_extended, g_stats.clique_dominated, g_stats.clique_fixed, g_stats.sparsify_rows,
              g_stats.dual_aggregations, g_stats.int_divisors);
  if (g_stats.nested_coef > 0 || g_stats.nested_rows > 0) {  // MILP_PRESOLVE_NESTED_COEF set for a fuzz run
    std::printf("  %s nested step: %lld coefficients, %lld rows removed (%lld after the loop)\n", name, g_stats.nested_coef,
                g_stats.nested_rows, g_stats.nested_late);
  }
  if (g_numeric > 0) std::printf("  %s: %d cases skipped (numerical trouble)\n", name, g_numeric);
  if (g_tolerance > 0) std::printf("  %s: %d cases with a tolerance-level objective difference\n", name, g_tolerance);
  g_tolerance = 0;
  g_stats = PresolveStats{};
  g_numeric = 0;
}

// Solves m with and without presolve (presolve + reduced solve + postsolve, without the solver's safety fallback)
// and checks that both agree. Returns the status without presolve (NodeLimit if skipped). sparsify: 0 / 1 off / on,
// -1 off in a third of the cases. base: the presolve options before those variations (default: the defaults).
// Violation allowed in the postsolved point: g_viol_tol absolute, plus g_viol_rel times the row's magnitude
// sum |a_ij x_j| for rows (models with data of the order 1e4 set it, see the time-window test).
double g_viol_tol = 1e-6;
double g_viol_rel = 0.0;

// Maximum violation of x in m, rows measured as violation - g_viol_rel * sum |a_ij x_j|.
double scaled_violation(const Model& m, const std::vector<double>& x) {
  const Model::Violation v = m.violation(x);
  if (g_viol_rel == 0.0) return v.max();
  std::vector<double> mag(m.num_rows(), 0.0);
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) mag[m.A.index[p]] += std::abs(m.A.value[p] * x[j]);
  }
  const std::vector<double> act = m.row_activity(x);
  double row = 0.0;
  for (Index i = 0; i < m.num_rows(); ++i) {
    row = std::max(row, std::max(m.row_lb[i] - act[i], act[i] - m.row_ub[i]) - g_viol_rel * mag[i]);
  }
  return std::max({v.bound, v.integrality, v.logical, row});
}

void set_presolve_env(const char* name, const char* value);

// With the nested step on (MILP_PRESOLVE_NESTED_COEF with bit 1 or 2), its deferred row removal (bit 4) is flipped
// in half of the cases (both arms are reached by a fuzz run with the switch set); the value is put back at the end.
struct NestedDeferMix {
  std::string saved;
  bool active = false;
  explicit NestedDeferMix(int it) {
    const char* v = std::getenv("MILP_PRESOLVE_NESTED_COEF");
    if (!v || (std::atoi(v) & 3) == 0 || (it / 5) % 2 == 0) return;
    saved = v;
    active = true;
    set_presolve_env("MILP_PRESOLVE_NESTED_COEF", std::to_string(std::atoi(v) ^ 4).c_str());
  }
  ~NestedDeferMix() {
    if (active) set_presolve_env("MILP_PRESOLVE_NESTED_COEF", saved.c_str());
  }
  NestedDeferMix(const NestedDeferMix&) = delete;
  NestedDeferMix& operator=(const NestedDeferMix&) = delete;
};

Status compare_with_presolve(const Model& m, int it, int sparsify = -1, const PresolveOptions* base = nullptr) {
  const NestedDeferMix nested_mix(it);
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.mip_rel_gap = 0.0;
  params.mip_abs_gap = 1e-9;
  params.node_limit = 20000;  // random models may have unbounded integer domains
  params.presolve = false;
  const SolveResult a = solve(m, params);
  if (a.status == Status::NodeLimit) return a.status;
  if (a.status == Status::NumericalError) return ++g_numeric, Status::NodeLimit;  // LP trouble, not presolve
  SolveResult b;
  MipProblem p;
  Presolver pre;
  const bool valid = MipProblem::from_model(m, &p);
  PresolveOptions opt = base ? *base : PresolveOptions{};
  opt.substitution_bounded = it % 2 == 1;  // the default (off) and the opt-in variant
  opt.probing_cliques = it % 4 >= 2;       // likewise
  opt.sparsify = sparsify < 0 ? it % 3 != 2 : sparsify != 0;
  opt.int_divisors = it % 5 < 3;  // opt-in
  opt.keep_members = it % 3 == 0;  // opt-in
  opt.lift_live = (it / 2) % 2 == 0;  // opt-in
  opt.lift_dyadic = (it / 3) % 2 == 0;  // opt-in
  opt.unit_rows = it % 7 < 4;  // opt-in
  opt.sparsify_protect = (it / 4) % 2 == 0;  // the default (on) and off
  const PresolveStatus ps = valid ? pre.run(p, opt, kQuiet) : PresolveStatus::Infeasible;
  g_stats.sparsify_rows += pre.stats().sparsify_rows;
  g_stats.int_divisors += pre.stats().int_divisors;
  g_stats.aggregations += pre.stats().aggregations;
  g_stats.substitutions += pre.stats().substitutions;
  g_stats.subst_implied += pre.stats().subst_implied;
  g_stats.subst_fill += pre.stats().subst_fill;
  g_stats.probing_fixed += pre.stats().probing_fixed;
  g_stats.probing_bounds += pre.stats().probing_bounds;
  g_stats.probing_equivs += pre.stats().probing_equivs;
  g_stats.probing_lifts += pre.stats().probing_lifts;
  g_stats.parallel_cols += pre.stats().parallel_cols;
  g_stats.dominated += pre.stats().dominated;
  g_stats.dual_aggregations += pre.stats().dual_aggregations;
  g_stats.clique_extended += pre.stats().clique_extended;
  g_stats.clique_dominated += pre.stats().clique_dominated;
  g_stats.clique_fixed += pre.stats().clique_fixed;
  g_stats.clique_coef += pre.stats().clique_coef;
  g_stats.nested_coef += pre.stats().nested_coef;
  g_stats.nested_rows += pre.stats().nested_rows;
  g_stats.nested_late += pre.stats().nested_late;
  g_stats.cont_round += pre.stats().cont_round;
  g_stats.cover_round += pre.stats().cover_round;
  g_stats.dual_eq += pre.stats().dual_eq;
  if (ps == PresolveStatus::Infeasible) {
    b.status = Status::Infeasible;
  } else if (ps == PresolveStatus::Unbounded) {
    b.status = Status::InfeasibleOrUnbounded;
  } else if (pre.reduced().num_cols() == 0) {
    b.status = Status::Optimal;
    b.has_solution = true;
    b.x = pre.postsolve({});
  } else {
    b = solve(to_model(pre.reduced()), params);
    if (b.has_solution) b.x = pre.postsolve(b.x);
  }
  if (b.status == Status::NodeLimit) return b.status;
  if (b.status == Status::NumericalError) return ++g_numeric, Status::NodeLimit;
  if (b.has_solution) b.objective = m.objective_value(b.x);
  const bool ok_status = compatible(a.status, b.status);
  CHECK(ok_status);
  // 2e-6: a point at the edge of the 1e-6 feasibility tolerance may be 1e-6 better (MSVC: -1.00000000003e-6 for 0).
  bool same_obj = a.status != Status::Optimal ||
                  std::abs(a.objective - b.objective) <= 2e-6 * std::max(1.0, std::abs(a.objective));
  const bool near_obj = !same_obj && tolerance_level(m, a, b);
  if (near_obj) ++g_tolerance, same_obj = true;
  const char* dump = std::getenv("MILP_FUZZ_DUMP");  // directory for failing cases
  const char* dump_case = std::getenv("MILP_FUZZ_DUMP_CASE");  // with MILP_FUZZ_DUMP: also this case (other platforms)
  const bool violated = a.status == Status::Optimal && b.has_solution && m.violation(b.x).max() > 1e-6;
  if (dump && (!ok_status || !same_obj || violated || (dump_case && std::atoi(dump_case) == it))) {
    write_mps(m, std::string(dump) + "/case" + std::to_string(it) + ".mps");
  }
  if (!ok_status) {
    std::fprintf(stderr, "  case %d: status %s (no presolve) vs %s (presolve)\n", it, to_string(a.status),
                 to_string(b.status));
    return a.status;
  }
  if (a.status == Status::Optimal) {
    REQUIRE(b.has_solution);
    const double tol = (near_obj ? 1e-4 : 2e-6) * std::max(1.0, std::abs(a.objective));  // see same_obj
    if (!CHECK_NEAR(a.objective, b.objective, tol)) std::fprintf(stderr, "  case %d: objective mismatch\n", it);
    const double v = scaled_violation(m, b.x);
    if (!CHECK(v <= g_viol_tol)) std::fprintf(stderr, "  case %d: violation %g (scaled)\n", it, v);
    // The full pipeline (with its fallback) must agree as well.
    params.presolve = true;
    const SolveResult c = solve(m, params);
    CHECK(c.status == Status::Optimal);
    if (!near_obj && std::abs(a.objective - c.objective) > tol && tolerance_level(m, a, c)) {
      ++g_tolerance;
    } else if (!CHECK_NEAR(a.objective, c.objective, tol)) {
      std::fprintf(stderr, "  case %d: objective mismatch (full pipeline)\n", it);
      if (dump) write_mps(m, std::string(dump) + "/case" + std::to_string(it) + ".mps");
    }
  }
  return a.status;
}

// MILP_FUZZ_SEED / MILP_FUZZ_ITERS override the defaults for longer fuzzing runs.
int fuzz_iters(int def) {
  const char* env = std::getenv("MILP_FUZZ_ITERS");
  return env ? std::atoi(env) : def;
}

unsigned fuzz_seed(unsigned def) {
  const char* env = std::getenv("MILP_FUZZ_SEED");
  return env ? static_cast<unsigned>(std::atoi(env)) : def;
}

// Random binary-heavy models with the structures probing and substitution target: set partitioning rows with
// slack singletons, linking rows sum x_e = k y (continuous x_e), integer doubletons, knapsacks and big-M rows.
Model random_structured_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  const int nb = uni(3, 10), nc = uni(0, 6), ni = uni(0, 3);
  std::vector<Index> bin, cont, gen;
  for (int j = 0; j < nb; ++j) bin.push_back(b.add_col("b" + std::to_string(j), uni(-5, 5), 0, 1, VarType::Binary));
  for (int j = 0; j < nc; ++j) {
    const double ub = uni(0, 3) == 0 ? kInf : uni(1, 4);
    cont.push_back(b.add_col("c" + std::to_string(j), uni(-3, 3) * (uni(0, 2) ? 1.0 : 0.0), uni(0, 3) ? 0 : -2, ub));
  }
  for (int j = 0; j < ni; ++j) {
    gen.push_back(b.add_col("g" + std::to_string(j), uni(-3, 3), uni(-2, 0), uni(1, 6), VarType::Integer));
  }
  auto pick = [&](const std::vector<Index>& v) { return v[uni(0, static_cast<int>(v.size()) - 1)]; };
  const int m = uni(2, 9);
  int r = 0;
  auto add_row = [&](double lo, double hi, const std::vector<std::pair<Index, double>>& coefs) {
    const Index i = b.add_row("r" + std::to_string(r++), lo, hi);
    std::vector<Index> seen;
    for (const auto& [j, v] : coefs) {
      if (std::find(seen.begin(), seen.end(), j) != seen.end()) continue;
      seen.push_back(j);
      b.add_coef(i, j, v);
    }
  };
  for (int i = 0; i < m; ++i) {
    const int kind = uni(0, 7);
    if (kind == 0) {  // set partitioning / packing / covering
      std::vector<std::pair<Index, double>> c;
      for (int k = uni(2, 4); k > 0; --k) c.push_back({pick(bin), 1.0});
      if (!cont.empty() && uni(0, 1)) c.push_back({pick(cont), 1.0});  // slack-like
      const int s = uni(0, 2);
      add_row(s == 2 ? -kInf : 1.0, s == 1 ? kInf : 1.0, c);
    } else if (kind == 1 && !cont.empty()) {  // sum x_e = k y
      std::vector<std::pair<Index, double>> c;
      int k = 0;
      for (int t = uni(1, 3); t > 0; --t) c.push_back({pick(cont), 1.0}), ++k;
      c.push_back({pick(bin), -static_cast<double>(uni(1, k + 1))});
      add_row(0.0, uni(0, 2) ? 0.0 : kInf, c);
    } else if (kind == 2) {  // integer doubleton
      const Index x = gen.empty() || uni(0, 1) ? pick(bin) : pick(gen), y = pick(bin);
      if (x == y) continue;
      add_row(uni(-1, 2), uni(0, 1) ? kInf : 2.0, {{x, uni(1, 2) * (uni(0, 1) ? 1.0 : -1.0)}, {y, uni(1, 3) * 1.0}});
    } else if (kind == 3) {  // implications x_a <= x_b, x_a + x_b <= 1
      const Index x = pick(bin), y = pick(bin);
      if (x == y) continue;
      if (uni(0, 1)) add_row(-kInf, 0.0, {{x, 1.0}, {y, -1.0}}); else add_row(-kInf, 1.0, {{x, 1.0}, {y, 1.0}});
    } else if (kind == 4 && !cont.empty()) {  // big-M: x_c <= M y
      add_row(-kInf, 0.0, {{pick(cont), 1.0}, {pick(bin), -static_cast<double>(uni(1, 6))}});
    } else if (kind == 5 && !cont.empty()) {  // continuous equation (substitution candidates)
      std::vector<std::pair<Index, double>> c;
      for (int t = uni(2, 4); t > 0; --t) c.push_back({uni(0, 1) ? pick(cont) : pick(bin), uni(-3, 3) * 0.5 + 0.25});
      add_row(uni(-1, 3), uni(-1, 3) + uni(0, 1) * 100.0, c);
      // Equality half of the time.
    } else {  // knapsack
      std::vector<std::pair<Index, double>> c;
      double tot = 0.0;
      for (int t = uni(2, 5); t > 0; --t) {
        const double a = uni(1, 7);
        c.push_back({uni(0, 3) || gen.empty() ? pick(bin) : pick(gen), a});
        tot += a;
      }
      add_row(uni(0, 1) ? -kInf : 1.0, std::floor(tot * uni(2, 8) / 10.0), c);
    }
  }
  // Equalities on some continuous rows.
  Model mod = b.build();
  for (Index i = 0; i < mod.num_rows(); ++i) {
    if (uni(0, 3) == 0 && is_finite(mod.row_lb[i])) mod.row_ub[i] = mod.row_lb[i];
  }
  // Parallel copies of some columns (same or negated coefficients, cost proportional or not).
  for (int copies = uni(0, 2); copies > 0 && mod.num_cols() > 0; --copies) {
    const Index src = uni(0, mod.num_cols() - 1);
    const double sgn = uni(0, 2) ? 1.0 : -1.0;
    std::vector<Index> J, I;
    std::vector<double> V;
    for (Index j = 0; j < mod.num_cols(); ++j) {
      for (Index p = mod.A.begin(j); p < mod.A.end(j); ++p) {
        J.push_back(j), I.push_back(mod.A.index[p]), V.push_back(mod.A.value[p]);
      }
    }
    for (Index p = mod.A.begin(src); p < mod.A.end(src); ++p) {
      J.push_back(mod.num_cols()), I.push_back(mod.A.index[p]), V.push_back(sgn * mod.A.value[p]);
    }
    mod.A = SparseMatrix::from_triplets(mod.num_cols() + 1, mod.num_rows(), J, I, V);
    mod.obj.push_back(uni(0, 2) ? sgn * mod.obj[src] : mod.obj[src] + uni(-2, 2));
    mod.col_lb.push_back(uni(0, 1) ? mod.col_lb[src] : 0.0);
    mod.col_ub.push_back(uni(0, 1) ? mod.col_ub[src] : 2.0);
    mod.col_type.push_back(mod.col_type[src]);
    mod.col_names.push_back("p" + std::to_string(copies));
  }
  if (uni(0, 1)) mod.sense = ObjSense::Maximize;
  return mod;
}

}  // namespace

TEST(presolve_random_milps_match_no_presolve) {
  std::mt19937 rng(fuzz_seed(12345u));
  const int iters = fuzz_iters(1500);
  int optimal = 0, infeasible = 0, other = 0;
  for (int it = 0; it < iters; ++it) {
    const Status st = compare_with_presolve(random_model(rng), it);
    if (st == Status::NodeLimit) continue;
    if (st == Status::Optimal) {
      ++optimal;
    } else if (st == Status::Infeasible) {
      ++infeasible;
    } else {
      ++other;
    }
  }
  std::printf("  random presolve: %d optimal, %d infeasible, %d other\n", optimal, infeasible, other);
  print_coverage("random");
  CHECK(optimal > iters / 5);
  CHECK(infeasible > iters / 30);
}

TEST(presolve_random_structured_milps_match_no_presolve) {
  std::mt19937 rng(fuzz_seed(777u));
  const int iters = fuzz_iters(1500);
  int optimal = 0, infeasible = 0, other = 0;
  for (int it = 0; it < iters; ++it) {
    const Status st = compare_with_presolve(random_structured_model(rng), it);
    if (st == Status::NodeLimit) continue;
    if (st == Status::Optimal) {
      ++optimal;
    } else if (st == Status::Infeasible) {
      ++infeasible;
    } else {
      ++other;
    }
  }
  std::printf("  structured presolve: %d optimal, %d infeasible, %d other\n", optimal, infeasible, other);
  print_coverage("structured");
  CHECK(optimal > iters / 5);
}

TEST(presolve_roundoff_regressions) {
  // Wrong answers of the presolve found by the sparsify fuzz test (minimized; also without sparsify).
  // (1) GCD tightening: 5 x8 + 5 x5 in [13.9999999999972, 14.9999999999972] (the coefficient tightening's safety
  // margin on a row with -3.5, carried through a parallel-row merge and two substitutions) was declared infeasible:
  // the lower side was rounded up to 15, the upper one stayed just below it. (2) The same with a margin from a
  // propagated continuous bound. (3) 0.1 - 0.1 = 1.4e-17 left by a substitution for a free integer column became
  // the pivot of the next one (optimum 160.25, presolved 27.25).
  const char* cases[] = {
      "NAME c13\nOBJSENSE\n  MAX\nROWS\n N OBJ\n E r0\n L r5\n L r6\nCOLUMNS\n"
      "    MARK0000 'MARKER' 'INTORG'\n"
      "    x10 OBJ 5\n    x10 r0 -8\n    x10 r6 -8\n    x9 OBJ 2\n    x9 r0 2\n    x9 r5 -1\n    x9 r6 2\n"
      "    x8 OBJ 5\n    x8 r0 5\n    x5 OBJ -5\n    x5 r0 5\n    x2 OBJ 2\n    x2 r0 7\n    x2 r5 -3.5\n    x2 r6 7\n"
      "    MARK0001 'MARKER' 'INTEND'\n"
      "RHS\n    RHS r0 24\n    RHS r5 -8.5\n    RHS r6 10\n"
      "BOUNDS\n BV BND x10\n UI BND x9 6\n BV BND x8\n UI BND x5 5\n UI BND x2 4\nENDATA\n",
      "NAME c21\nROWS\n N OBJ\n E r0\n L r3\n L r4\n L r5\n L r7\nCOLUMNS\n"
      "    x9 OBJ -4\n    x9 r0 5\n    x9 r3 -2.25\n    x9 r4 0.5\n    x9 r5 -0.075\n    x9 r7 -0.75\n"
      "    MARK0000 'MARKER' 'INTORG'\n"
      "    x8 OBJ -2\n    x8 r5 -4\n    x8 r7 -3\n    x7 OBJ 1\n    x7 r0 -1.75\n    x7 r3 -5.25\n    x7 r4 -0.175\n"
      "    x7 r5 -0.175\n    x7 r7 -1.75\n    x5 OBJ -3\n    x5 r5 3\n"
      "    MARK0001 'MARKER' 'INTEND'\n"
      "RHS\n    RHS r0 21.25\n    RHS r3 -6.5625\n    RHS r4 2.125\n    RHS r5 -12.31875\n    RHS r7 -12.1875\n"
      "RANGES\n    RNG r3 6\n    RNG r4 3\n    RNG r5 1\n    RNG r7 1\n"
      "BOUNDS\n UP BND x9 7\n UI BND x8 7\n BV BND x7\n BV BND x5\nENDATA\n",
      "NAME c22\nOBJSENSE\n  MAX\nROWS\n N OBJ\n E r1\n E r2\n E r4\nCOLUMNS\n"
      "    x7 OBJ 3\n    x7 r1 -5\n"
      "    MARK0000 'MARKER' 'INTORG'\n"
      "    x3 OBJ 4\n    x3 r1 -7\n    x3 r2 1\n    x3 r4 0.1\n"
      "    MARK0001 'MARKER' 'INTEND'\n"
      "    x2 OBJ 5\n    x2 r1 8\n    x2 r2 -1.5\n    x2 r4 -0.15\n"
      "    MARK0002 'MARKER' 'INTORG'\n"
      "    x1 OBJ 5\n    x1 r1 1.25\n    x1 r4 1\n"
      "    MARK0003 'MARKER' 'INTEND'\n"
      "RHS\n    RHS r1 -31.75\n    RHS r2 -0.375\n    RHS r4 0.9625\n"
      "BOUNDS\n UP BND x7 7\n LI BND x3 0\n BV BND x1\nENDATA\n",
  };
  const double opt[] = {12.0, -23.0, 160.25};
  for (int k = 0; k < 3; ++k) {
    const Model m = read_mps_string(cases[k]);
    CHECK(compare_with_presolve(m, 0) == Status::Optimal);
    SolverParams sp;
    sp.verbosity = 0;
    sp.threads = 1;
    const SolveResult r = solve(m, sp);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, opt[k], 1e-6);
  }
}

namespace {

// Random set packing / partitioning models with conflicts hidden in knapsacks and equations (clique extension,
// clique fixings, dominated packing rows).
Model random_clique_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  const int n = uni(5, 12);
  std::vector<Index> x;
  for (int j = 0; j < n; ++j) x.push_back(b.add_col("x" + std::to_string(j), uni(-6, 3), 0, 1, VarType::Binary));
  const Index c = b.add_col("c", uni(-2, 2), 0, uni(1, 3));
  auto pick = [&] { return x[uni(0, n - 1)]; };
  const int m = uni(3, 10);
  for (int i = 0; i < m; ++i) {
    const int kind = uni(0, 5);
    std::vector<std::pair<Index, double>> coefs;
    auto add = [&](Index j, double v) {
      for (const auto& e : coefs) {
        if (e.first == j) return;
      }
      coefs.push_back({j, v});
    };
    double lb = -kInf, ub = kInf;
    if (kind <= 1) {  // packing (sometimes partitioning)
      for (int k = uni(2, 5); k > 0; --k) add(pick(), 1.0);
      ub = 1.0;
      if (uni(0, 3) == 0) lb = 1.0;
    } else if (kind == 2) {  // pairwise conflict
      add(pick(), 1.0);
      add(pick(), 1.0);
      ub = 1.0;
    } else if (kind == 3) {  // knapsack with large coefficients
      double tot = 0.0;
      for (int k = uni(2, 5); k > 0; --k) {
        const double a = uni(2, 9);
        add(pick(), a);
        tot += a;
      }
      if (uni(0, 1)) add(c, uni(1, 3));
      ub = std::floor(tot * uni(3, 7) / 10.0);
    } else if (kind == 4) {  // x_a + x_b <= x_c
      add(pick(), 1.0);
      add(pick(), 1.0);
      add(pick(), -1.0);
      ub = 0.0;
    } else {  // covering
      for (int k = uni(2, 4); k > 0; --k) add(pick(), 1.0);
      lb = 1.0;
    }
    const Index r = b.add_row("r" + std::to_string(i), lb, ub);
    for (const auto& [j, v] : coefs) b.add_coef(r, j, v);
  }
  if (uni(0, 1)) b.model().sense = ObjSense::Maximize;
  return b.build();
}

}  // namespace

TEST(presolve_random_clique_models_match_no_presolve) {
  std::mt19937 rng(fuzz_seed(4242u));
  const int iters = fuzz_iters(1000);
  int optimal = 0, infeasible = 0;
  for (int it = 0; it < iters; ++it) {
    const Status st = compare_with_presolve(random_clique_model(rng), it);
    optimal += st == Status::Optimal;
    infeasible += st == Status::Infeasible;
  }
  std::printf("  clique presolve: %d optimal, %d infeasible\n", optimal, infeasible);
  const long long ext = g_stats.clique_extended, fixed = g_stats.clique_fixed;
  print_coverage("clique");
  CHECK(optimal > iters / 3);
  CHECK(ext > 0);
  CHECK(fixed > 0);
}

// The search's answer on the presolved problem, mapped back (solver/postsolve.hpp). binkar10_1: penalty
// columns (cost 1e6) are column singletons of equations s = z - a; presolve substitutes them out and
// their bound s >= 0 becomes the row z - a >= 0, which an LP point may violate within the feasibility
// tolerance. Postsolve clamps s into its bound, which moves that violation into the objective: the
// postsolved incumbent came out 1e6 * 2.5e-8 worse than the search's, beyond the gap, as "optimal".
namespace {

struct PenaltyModel {
  MipProblem p;
  Index z1 = -1, z2 = -1, a1 = -1, a2 = -1, s1 = -1, s2 = -1;
};

// min -a1 - a2 + 1e6 (s1 + s2): s_k = z_k - a_k >= 0, a1 + a2 <= 1.5, z binary, a in [0, 1]. Optimum -1.
PenaltyModel penalty_model() {
  Builder b;
  PenaltyModel m;
  m.z1 = b.col(0.0, 0.0, 1.0, true);
  m.z2 = b.col(0.0, 0.0, 1.0, true);
  m.a1 = b.col(-1.0, 0.0, 1.0);
  m.a2 = b.col(-1.0, 0.0, 1.0);
  m.s1 = b.col(1e6, 0.0, kInf);
  m.s2 = b.col(1e6, 0.0, kInf);
  b.row(0.0, 0.0, {{m.z1, 1.0}, {m.a1, -1.0}, {m.s1, -1.0}});
  b.row(0.0, 0.0, {{m.z2, 1.0}, {m.a2, -1.0}, {m.s2, -1.0}});
  b.row(-kInf, 1.5, {{m.a1, 1.0}, {m.a2, 1.0}});
  m.p = b.build();
  return m;
}

// Presolves m (substitution only: s1, s2 go) and returns the search's answer at the reduced point
// z = (z1, z2), a = (a1, a2), claimed optimal.
MipResult penalty_answer(const PenaltyModel& m, Presolver& pre, double z1, double z2, double a1, double a2) {
  PresolveOptions o = only(false, false, false, false, false);
  o.substitution = true;
  REQUIRE(pre.run(m.p, o, kQuiet) == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  REQUIRE(reduced_index(pre, m.s1) == -1);
  REQUIRE(reduced_index(pre, m.s2) == -1);
  REQUIRE(q.num_cols() == 4);
  std::vector<double> xr(4, 0.0);
  xr[reduced_index(pre, m.z1)] = z1;
  xr[reduced_index(pre, m.z2)] = z2;
  xr[reduced_index(pre, m.a1)] = a1;
  xr[reduced_index(pre, m.a2)] = a2;
  MipResult mr;
  mr.status = Status::Optimal;
  mr.has_solution = true;
  mr.x = xr;
  mr.objective = mr.bound = q.objective(xr);
  return mr;
}

}  // namespace

namespace {

// Random models with implied-integer structure: continuous columns defined by equations over integers
// (chains through other continuous columns), makespan-like inequalities, some fractional coefficients
// (no implied integer) and integral or half-integral costs.
Model random_implint_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  const int ni = uni(2, 6), nc = uni(1, 4);
  std::vector<Index> xi, xc;
  for (int j = 0; j < ni; ++j) {
    xi.push_back(b.add_col("i" + std::to_string(j), uni(-3, 3), uni(-2, 0), uni(1, 4), VarType::Integer));
  }
  for (int j = 0; j < nc; ++j) {
    const double lb = uni(0, 4) == 0 ? -kInf : (uni(0, 3) == 0 ? -1.5 : 0.0);
    const double ub = uni(0, 2) == 0 ? kInf : uni(5, 20) + 0.5 * uni(0, 1);
    xc.push_back(b.add_col("c" + std::to_string(j), uni(-1, 3) * (uni(0, 3) ? 1.0 : 0.5), lb, ub));
  }
  auto pick = [&](const std::vector<Index>& v) { return v[uni(0, static_cast<int>(v.size()) - 1)]; };
  int r = 0;
  auto add_row = [&](double lo, double hi, const std::vector<std::pair<Index, double>>& coefs) {
    const Index i = b.add_row("r" + std::to_string(r++), lo, hi);
    std::vector<Index> seen;
    for (const auto& [j, v] : coefs) {
      if (std::find(seen.begin(), seen.end(), j) != seen.end()) continue;
      seen.push_back(j);
      b.add_coef(i, j, v);
    }
  };
  for (int k = 0; k < nc; ++k) {
    const Index c = xc[k];
    const double a = uni(0, 2) == 0 ? 2.0 : 1.0;
    const int kind = uni(0, 3);
    std::vector<std::pair<Index, double>> coefs = {{c, a}};
    for (int t = uni(1, 3); t > 0; --t) coefs.push_back({pick(xi), uni(-2, 2) * a * (uni(0, 5) ? 1.0 : 0.5)});
    if (k > 0 && uni(0, 1)) coefs.push_back({xc[k - 1], -a});  // chain
    const double side = a * uni(-3, 3) + (uni(0, 6) ? 0.0 : 0.5);
    if (kind <= 1) {
      add_row(side, side, coefs);
    } else if (kind == 2) {  // makespan: c >= ... (several rows)
      add_row(side, kInf, coefs);
      add_row(side - a * uni(0, 2), kInf, {{c, a}, {pick(xi), -a}});
    } else {
      add_row(-kInf, side + a * 4, coefs);
    }
  }
  for (int t = uni(0, 3); t > 0; --t) {  // knapsacks on the integers
    std::vector<std::pair<Index, double>> coefs;
    for (int q = uni(2, 4); q > 0; --q) coefs.push_back({pick(xi), static_cast<double>(uni(1, 5))});
    add_row(-kInf, uni(2, 10), coefs);
  }
  if (uni(0, 1)) b.model().sense = ObjSense::Maximize;
  return b.build();
}

}  // namespace

TEST(postsolve_result_reoptimizes_objective_lost_to_clamping) {
  const PenaltyModel m = penalty_model();
  Presolver pre;
  // An optimal LP point within the tolerance: a1 = d puts s1 = -d (z1 - a1 >= 0 violated by d), a2 = 1 - d
  // puts s2 = d; objective -1, the optimum (-1e6 d and +1e6 d cancel).
  const double d = 1e-7;
  MipResult mr = penalty_answer(m, pre, 0.0, 1.0, d, 1.0 - d);
  CHECK(pre.reduced().max_violation(mr.x) <= 1e-6);
  CHECK_NEAR(mr.objective, -1.0, 1e-6);
  // Postsolve clamps s1 to 0 and keeps s2 = d: -1 + 1e6 d, feasible within the tolerance.
  const std::vector<double> xs = pre.postsolve(mr.x);
  CHECK_NEAR(m.p.objective(xs), -0.9, 1e-6);
  CHECK(m.p.max_violation(xs) <= 1e-6);
  SolverParams params;
  params.mip_rel_gap = 1e-6;
  const Timer timer;
  REQUIRE(postsolve_result(m.p, pre, params, timer, kQuiet, &mr));
  CHECK(mr.has_solution);
  CHECK_NEAR(mr.objective, -1.0, 1e-9);
  CHECK_NEAR(m.p.objective(mr.x), mr.objective, 1e-12);
  CHECK(m.p.max_violation(mr.x) <= 1e-9);
  CHECK(mr.bound <= mr.objective);
}

TEST(postsolve_result_repairs_or_rejects_infeasible_points) {
  // As above with d = 3e-6: the clamp leaves the postsolved point 3e-6 outside the row of s1, beyond the
  // tolerance. Repaired by the LP when that keeps the search's objective (relative 1e-6) ...
  const PenaltyModel m = penalty_model();
  const double d = 3e-6;
  SolverParams params;
  const Timer timer;
  Presolver pre;
  MipResult mr = penalty_answer(m, pre, 0.0, 1.0, d, 1.0 - d);
  CHECK(m.p.max_violation(pre.postsolve(mr.x)) > 1e-6);
  REQUIRE(postsolve_result(m.p, pre, params, timer, kQuiet, &mr));
  CHECK_NEAR(mr.objective, -1.0, 1e-9);
  CHECK(m.p.max_violation(mr.x) <= 1e-9);
  // ... else dropped (the caller solves without presolve): z = (0, 0), a1 = d claims -(1e6 + 1) d, the
  // repaired point is worth 0.
  Presolver pre2;
  MipResult mr2 = penalty_answer(m, pre2, 0.0, 0.0, d, 0.0);
  CHECK_NEAR(mr2.objective, -3.0, 1e-4);
  CHECK(!postsolve_result(m.p, pre2, params, timer, kQuiet, &mr2));
  CHECK(!mr2.has_solution);
}

TEST(presolve_random_implied_integer_models) {
  // Presolve on / off agree, and an independent reference without objective integrality (costs divided by 3,
  // so the objective is never integral) gives the same optimum: rounding the bound by the implied integers'
  // objective integrality must not cut off the optimum.
  std::mt19937 rng(fuzz_seed(2026u));
  const int iters = fuzz_iters(800);
  int optimal = 0;
  long long implied = 0;
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.mip_rel_gap = 0.0;
  params.mip_abs_gap = 1e-9;
  params.node_limit = 20000;
  for (int it = 0; it < iters; ++it) {
    const Model m = random_implint_model(rng);
    const Status st = compare_with_presolve(m, it);
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    for (char c : detect_implied_integers(p)) implied += c;
    if (st != Status::Optimal) continue;
    ++optimal;
    const SolveResult a = solve(m, params);
    Model m3 = m;
    for (double& c : m3.obj) c /= 3.0;
    const SolveResult ref = solve(m3, params);
    REQUIRE(a.status == Status::Optimal);
    if (ref.status != Status::Optimal) continue;  // node limit
    if (!CHECK_NEAR(a.objective, 3.0 * ref.objective, 1e-6 * std::max(1.0, std::abs(a.objective)))) {
      std::fprintf(stderr, "  case %d: objective %.9g vs reference %.9g\n", it, a.objective, 3.0 * ref.objective);
    }
  }
  std::printf("  implied-integer models: %d optimal, %lld implied integers\n", optimal, implied);
  print_coverage("implint");
  CHECK(optimal > iters / 4);
  CHECK(implied > iters / 2);
}

namespace {

// T-0109's market split: sum_k m_k u_k = (590, 922, 837) t over 24 binaries u. It has solutions at t = 1, hard
// to find, which keeps the heuristics from closing the root before the search's own rules decide.
void add_market_split(ModelBuilder& mb, Index t) {
  static const double m[24][3] = {{51, 25, 23}, {29, 38, 84}, {60, 90, 83}, {93, 90, 91}, {16, 84, 34}, {19, 17, 57},
                                  {78, 83, 22}, {22, 84, 80}, {56, 60, 18}, {84, 16, 82}, {17, 38, 17}, {74, 15, 89},
                                  {37, 81, 36}, {14, 27, 73}, {21, 47, 97}, {65, 63, 78}, {63, 28, 64}, {18, 79, 50},
                                  {40, 25, 69}, {21, 83, 84}, {80, 49, 68}, {64, 81, 56}, {17, 97, 48}, {82, 33, 41}};
  Index row[3];
  for (int r = 0; r < 3; ++r) row[r] = mb.add_row("m" + std::to_string(r), 0.0, 0.0);
  mb.add_coef(row[0], t, -590), mb.add_coef(row[1], t, -922), mb.add_coef(row[2], t, -837);
  for (int k = 0; k < 24; ++k) {
    const Index u = mb.add_col("u" + std::to_string(k), 0.0, 0, 1, VarType::Binary);
    for (int r = 0; r < 3; ++r) mb.add_coef(row[r], u, m[k][r]);
  }
}

// Default settings give the optimum `opt`; with presolved_point, the presolved problem alone (no fallback) gives the
// answer without presolve under the option mixes of compare_with_presolve, at a point within the scaled violation
// tolerance.
void check_same_answer(const Model& m, double opt, const char* name, bool presolved_point = true) {
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  const SolveResult res = solve(m, params);
  CHECK(res.status == Status::Optimal);
  if (!CHECK_NEAR(res.objective, opt, 1e-6)) std::fprintf(stderr, "  %s\n", name);
  if (!presolved_point) return;
  for (int it = 0; it < 4; ++it) CHECK(compare_with_presolve(m, it) == Status::Optimal);
}

}  // namespace

TEST(implied_integers_fraction_times_range) {
  // A column is implied integer only if its row's ratios and side / a_j are integral up to 1e-9 times the range of
  // the column each multiplies (1 for the side), or within a few ulp. A relative 1e-9 let all three through.
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  // Seed 5, case 3751 of the directed test below: link's side / a_z is -196273682.16 or -195527064.16 (with v), a
  // fraction of 0.16 at 2e8. z became integral, its bounds were rounded inward past both values, and the optimum
  // (199.77) was cut off: 219.28. Default settings, since v0.5.0.
  const Model c3751 = read_mps_string(
      "NAME\n"
      "ROWS\n"
      " N  OBJ\n"
      " E  link\n"
      " L  qup\n"
      " G  qlo\n"
      " L  big\n"
      " G  cover\n"
      "COLUMNS\n"
      "    z  OBJ  -4.280682707638429e-10\n"
      "    z  link  -0.014469075056403583\n"
      "    z  big  -0.036677391586834335\n"
      "    MARKER0  'MARKER'  'INTORG'\n"
      "    v  OBJ  51.75345359387526\n"
      "    v  link  5536.572679542933\n"
      "    v  qup  -640637.7025964514\n"
      "    v  qlo  -640637.7025964514\n"
      "    b  OBJ  147.93653243920062\n"
      "    b  big  1994.0345331468263\n"
      "    b  cover  1\n"
      "    w  OBJ  219.1987896990575\n"
      "    w  cover  1\n"
      "    MARKER1  'MARKER'  'INTEND'\n"
      "    q  link  0.00822040161503408\n"
      "    q  qup  1\n"
      "    q  qlo  1\n"
      "RHS\n"
      "    RHS  link  2839898.638733845\n"
      "    RHS  big  7198806.705054458\n"
      "    RHS  cover  1\n"
      "BOUNDS\n"
      " LO BND  z  -196273701.3052917\n"
      " UP BND  z  -195527063.68723884\n"
      " BV BND  v\n"
      " BV BND  b\n"
      " BV BND  w\n"
      " UP BND  q  640637.7025964514\n"
      "ENDATA\n");
  SolveResult res = solve(c3751, params);
  CHECK(res.status == Status::Optimal);
  CHECK_NEAR(res.objective, 199.773685, 1e-6);
  for (int it = 0; it < 4; ++it) CHECK(compare_with_presolve(c3751, it) == Status::Optimal);
  // T-0109's objint4: x = 999999.9995 y1, a ratio 5e-4 off an integer at 1e6. Without presolve the search took the
  // objective x - 999999 y1 + z as integral and closed the gap at 1 against the optimum 0.9995 (y1 = 1).
  // objint5: x = 1.0000000005 y, a fraction of 5e-10 (an absolute 1e-9 takes it), but y reaches 1e9: x = 1e9 + 0.5
  // at the optimum y = 1e9 (0.5); presolve made x integral and gave 1.
  for (const bool range : {false, true}) {
    ModelBuilder mb;
    const Index e = mb.add_row("e", 0.0, 0.0), c = mb.add_row("c", range ? 1e9 : 1.0, kInf);
    const Index x = mb.add_col("x", 1.0, 0, range ? 2e9 : 1e9);
    const Index y = mb.add_col("y", range ? -1.0 : -999999.0, 0, range ? 1e9 : 1.0, VarType::Integer);
    const Index z = mb.add_col("z", 1.0, 0, 1, VarType::Binary);
    mb.add_coef(e, x, 1.0), mb.add_coef(e, y, range ? -1.0000000005 : -999999.9995);
    mb.add_coef(c, y, 1.0), mb.add_coef(c, z, range ? 1e9 : 1.0);
    if (!range) add_market_split(mb, y);
    const Model m = mb.build();
    const double opt = range ? 0.5 : 0.9995;
    for (const bool pre : {false, true}) {
      params.presolve = pre;
      res = solve(m, params);
      CHECK(res.status == Status::Optimal);
      if (!CHECK_NEAR(res.objective, opt, 1e-6)) std::fprintf(stderr, "  objint%d, presolve %d\n", 4 + range, pre);
    }
    params.presolve = true;
    for (int it = 0; it < 4; ++it) CHECK(compare_with_presolve(m, it) == Status::Optimal);
  }
}

TEST(objective_integrality_costs_times_implied_fraction) {
  // An implied integer is only near an integer (5e-10 here, which the detection lets through), and its cost
  // multiplies that: the search must not take the objective as integral when the costs times the distances exceed
  // its prune tolerance. objint7 (the pre-review of T-0101): x = 0.9999999995 y1 with cost 1e6, y1 cost -999999:
  // the optimum 0.9995 (y1 = 1) is not an integer, and the search closed the gap at 1 (z = 1). chain: x = 1000 x1,
  // x1 = 0.9999999995 y1, cost 1000 on x: x1's distance times the ratio 1000 is x's (the same objective).
  // Since v0.5.0, default settings without presolve; with presolve whenever x survives it.
  for (const bool chain : {false, true}) {
    ModelBuilder mb;
    const Index e = mb.add_row("e", 0.0, 0.0), c = mb.add_row("c", 1.0, kInf);
    const Index x = mb.add_col("x", chain ? 1000.0 : 1e6, 0, chain ? 1000.0 : 1.0);
    const Index y = mb.add_col("y1", -999999.0, 0, 1, VarType::Binary);
    const Index z = mb.add_col("z", 1.0, 0, 1, VarType::Binary);
    if (chain) {
      const Index e1 = mb.add_row("e1", 0.0, 0.0);
      const Index x1 = mb.add_col("x1", 0.0, 0, 1);
      mb.add_coef(e, x, 1.0), mb.add_coef(e, x1, -1000.0);
      mb.add_coef(e1, x1, 1.0), mb.add_coef(e1, y, -0.9999999995);
    } else {
      mb.add_coef(e, x, 1.0), mb.add_coef(e, y, -0.9999999995);
    }
    mb.add_coef(c, y, 1.0), mb.add_coef(c, z, 1.0);
    add_market_split(mb, y);
    const Model m = mb.build();
    const char* name = chain ? "chain" : "objint7";
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    for (const bool pre : {false, true}) {
      params.presolve = pre;
      const SolveResult res = solve(m, params);
      CHECK(res.status == Status::Optimal);
      if (!CHECK_NEAR(res.objective, 0.9995, 1e-6)) std::fprintf(stderr, "  %s, presolve %d\n", name, pre);
    }
    // Presolve without the steps that remove x (as MILP_PRESOLVE_OFF=aggregation,substitution,subst_implied): x
    // stays, flagged implied integer, and the search takes presolve's flag with its distance.
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    PresolveOptions o;
    o.aggregation = o.substitution = o.substitution_implied = false;
    Presolver pr;
    REQUIRE(pr.run(p, o, kQuiet) == PresolveStatus::Reduced);
    const MipProblem& q = pr.reduced();
    double flagged_cost = 0.0;
    for (Index j = 0; j < q.num_cols(); ++j) flagged_cost += q.is_implied_int(j) ? std::abs(q.cost[j]) : 0.0;
    CHECK(flagged_cost >= 1000.0);
    params.presolve = false;
    Timer timer;
    const MipResult r = branch_and_bound(q, params, kQuiet, timer);
    CHECK(r.status == Status::Optimal);
    if (!CHECK_NEAR(r.objective, 0.9995, 1e-6)) std::fprintf(stderr, "  %s, presolved search\n", name);
  }
}

TEST(presolve_forcing_row_absolute_slack) {
  // A row is forcing only if its activity bound meets the side up to an absolute tolerance (at most the feasibility
  // tolerance times the smallest |a|). r1: 0.01 b + y <= 1e8 + 0.05 with y >= 1e8 has a slack of 0.05, which
  // b = 1 needs 0.01 of; a relative 1e-9 x 1e8 = 0.1 called the row forcing, fixed b = 0 and y = 1e8, and the
  // optimum -999.04 (b = 1, y = 1e8 + 0.04, w = 0.96) became 1 (T-0106's forcing1; since v0.5.0, default settings).
  // The presolved problem alone still drops r1 as redundant (its maximum activity exceeds the side by 0.01, within
  // 1e-9 x 1e8): that use only relaxes, and the postsolve check re-solves without presolve. So only the default
  // solve is compared here.
  check_same_answer(read_mps_string("NAME forcing1\n"
                                    "ROWS\n"
                                    " N  OBJ\n"
                                    " L  r1\n"
                                    " G  r2\n"
                                    "COLUMNS\n"
                                    "    MARKER  'MARKER'  'INTORG'\n"
                                    "    b  OBJ  -1000  r1  0.01\n"
                                    "    MARKER  'MARKER'  'INTEND'\n"
                                    "    y  r1  1  r2  1\n"
                                    "    w  OBJ  1  r2  1\n"
                                    "RHS\n"
                                    "    RHS  r1  100000000.05  r2  100000001\n"
                                    "BOUNDS\n"
                                    " UP BND  b  1\n"
                                    " LO BND  y  100000000\n"
                                    " UP BND  y  200000000\n"
                                    " UP BND  w  10\n"
                                    "ENDATA\n"),
                    -999.04, "forcing1", false);
}

TEST(presolve_sparsify_near_integral_coefficient) {
  // Sparsify keeps round(v) of a combined coefficient only if its fraction times its column's range is at most 1e-9
  // (or a few ulp). e + r gives y + 999999.9995 x3 - 1e6 x4 <= 0; a relative 1e-9 rounded it to y + 1e6 (x3 - x4) <= 0,
  // which at x3 = x4 = 2000 (6000) cuts off y = 1 (3): T-0106's sparsify1 and sparsify2, presolve 0 against -1 and -3;
  // since v0.6.0, default settings. sparsify4: the fraction 5e-10 (an absolute 1e-9 takes it) at x3, x4 ~ 6e9.
  struct Case {
    const char* name;
    const char* a3;
    const char* a4;
    const char* lo;
    const char* up;
    double opt;
  };
  for (const Case& c : {Case{"sparsify1", "999999.9995", "-1000000", "0", "2000", -1.0},
                        Case{"sparsify2", "999999.9995", "-1000000", "0", "6000", -3.0},
                        Case{"sparsify4", "1.9999999995", "-2", "5999999990", "6000000000", -5.0}}) {
    const std::string mps = std::string("NAME\n"
                                        "ROWS\n"
                                        " N  OBJ\n"
                                        " E  e\n"
                                        " L  r\n"
                                        " L  q\n"
                                        "COLUMNS\n"
                                        "    MARKER  'MARKER'  'INTORG'\n"
                                        "    x1  e  2  r  -2\n"
                                        "    x1  q  1\n"
                                        "    x2  e  2  r  -2\n"
                                        "    x2  q  2\n"
                                        "    x6  e  2  r  -2\n"
                                        "    x6  q  3\n"
                                        "    x3  e  ") +
                            c.a3 + "\n    x4  e  " + c.a4 +
                            "\n"
                            "    y  OBJ  -1  r  1\n"
                            "    MARKER  'MARKER'  'INTEND'\n"
                            "RHS\n"
                            "    RHS  e  3  r  -3\n"
                            "    RHS  q  7\n"
                            "BOUNDS\n"
                            " UP BND  x1  3\n"
                            " UP BND  x2  3\n"
                            " UP BND  x6  3\n"
                            " LO BND  x3  " + c.lo + "\n LO BND  x4  " + c.lo + "\n UP BND  x3  " + c.up +
                            "\n UP BND  x4  " + c.up +
                            "\n"
                            " UP BND  y  5\n"
                            "ENDATA\n";
    check_same_answer(read_mps_string(mps), c.opt, c.name);
  }
}

TEST(presolve_dual_bound_integer_rounds_outward) {
  // An integer column's dual bound v is rounded outward up to an absolute 1e-9: ub = ceil(v - 1e-9). x (cost > 0)
  // never needs more than v = 1e8 + 0.05 (r: x + y >= 1e8 + 0.05 at y = 0), so ub = 1e8 + 1; a relative 1e-9 (0.1 at
  // 1e8) gave ub = 1e8, and the optimum 120.000001 (x = 1e8 + 1, y = 0.02) became 150.0000022 (T-0106's dualbound1;
  // since v0.5.0, default settings).
  check_same_answer(read_mps_string("NAME dualbound1\n"
                                    "ROWS\n"
                                    " N  OBJ\n"
                                    " G  r\n"
                                    " G  r2\n"
                                    "COLUMNS\n"
                                    "    MARKER  'MARKER'  'INTORG'\n"
                                    "    x  OBJ  0.000001  r  1\n"
                                    "    MARKER  'MARKER'  'INTEND'\n"
                                    "    y  OBJ  1000  r  1\n"
                                    "    y  r2  1\n"
                                    "    z  OBJ  2000  r2  1\n"
                                    "RHS\n"
                                    "    RHS  r  100000000.05  r2  0.02\n"
                                    "BOUNDS\n"
                                    " UP BND  x  200000000\n"
                                    " UP BND  y  1\n"
                                    " UP BND  z  1\n"
                                    "ENDATA\n"),
                    120.000001, "dualbound1");
}

TEST(presolve_dominated_column_absolute_shortfall) {
  // Dominated columns: a row counts as satisfied with x_k at its bound (down_free) only up to an absolute shortfall
  // (at most the feasibility tolerance times |a_k|). r: xj + xk + w >= 1e8 + 0.05 with xj <= 1e8 is short by 0.05,
  // which a relative 1e-9 x 1e8 ignored: xk fixed to 0, and the model (optimum 20.10000003) was declared
  // INFEASIBLE (T-0106's domcol1; since v0.5.0, default settings).
  check_same_answer(read_mps_string("NAME domcol1\n"
                                    "ROWS\n"
                                    " N  OBJ\n"
                                    " G  r\n"
                                    " G  r2\n"
                                    "COLUMNS\n"
                                    "    xj  OBJ  0.000000001  r  1\n"
                                    "    xk  OBJ  0.000001  r  1\n"
                                    "    w  OBJ  1000  r  1\n"
                                    "    w  r2  1\n"
                                    "    z  OBJ  2000  r2  1\n"
                                    "RHS\n"
                                    "    RHS  r  100000000.05  r2  0.02\n"
                                    "BOUNDS\n"
                                    " UP BND  xj  100000000\n"
                                    " UP BND  xk  10\n"
                                    " UP BND  w  1\n"
                                    " UP BND  z  1\n"
                                    "ENDATA\n"),
                    20.10000003, "domcol1");
}

TEST(presolve_dual_aggregation_absolute_redundancy) {
  // Dual aggregation takes a row as redundant at y = 1, x_j = 1 only if maxact + a <= b up to an absolute tolerance
  // (at most the feasibility tolerance times the smallest |a|). r: 1000 xj - 1000 y + z + v <= 1e8 there has
  // maxact 1e8 + 0.05 (z = 1e8, v = 0.05), which a relative 1e-9 x 1e8 called redundant: xj was aggregated with y,
  // and the optimum -49.1 became -10.10000536 (T-0106's dualagg2; since v0.7.0, default settings).
  check_same_answer(read_mps_string("NAME dualagg2\n"
                                    "ROWS\n"
                                    " N  OBJ\n"
                                    " L  r\n"
                                    "COLUMNS\n"
                                    "    MARKER  'MARKER'  'INTORG'\n"
                                    "    xj  OBJ  -0.000001  r  1000\n"
                                    "    y  OBJ  1  r  -1000\n"
                                    "    MARKER  'MARKER'  'INTEND'\n"
                                    "    z  OBJ  -0.000000001  r  1\n"
                                    "    v  OBJ  -1000  r  1\n"
                                    "RHS\n"
                                    "    RHS  r  100000000\n"
                                    "BOUNDS\n"
                                    " UP BND  xj  1\n"
                                    " UP BND  y  1\n"
                                    " LO BND  z  99999999.99\n"
                                    " UP BND  z  100000000\n"
                                    " UP BND  v  0.05\n"
                                    "ENDATA\n"),
                    -49.1, "dualagg2");
}

namespace {

// Random pure-integer models small enough to enumerate (4-10 binaries, at most two integers in [0, 3]): set
// packing / partitioning / covering rows, knapsacks, implications, big-M rows, cardinality rows and rows with
// mixed signs; mostly one-sided (the rows probing lifts).
MipProblem random_enum_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Builder b;
  std::vector<Index> bin, gen, all;
  for (int j = uni(4, 10); j > 0; --j) bin.push_back(b.col(uni(-5, 5), 0.0, 1.0, true));
  for (int j = uni(0, 2); j > 0; --j) gen.push_back(b.col(uni(-3, 3), 0.0, uni(1, 3), true));
  all = bin;
  all.insert(all.end(), gen.begin(), gen.end());
  std::vector<double> ub(all.size() + 1, 1.0);
  for (Index g : gen) ub[g] = b.b.model().col_ub[g];
  auto pick = [&](const std::vector<Index>& v) { return v[uni(0, static_cast<int>(v.size()) - 1)]; };
  auto row = [&](double lo, double hi, const std::vector<std::pair<Index, double>>& c) {
    std::vector<std::pair<Index, double>> u;
    for (const auto& e : c) {
      if (std::none_of(u.begin(), u.end(), [&](const auto& f) { return f.first == e.first; })) u.push_back(e);
    }
    if (u.size() >= 2) b.row(lo, hi, u);
  };
  for (int i = uni(2, 9); i > 0; --i) {
    const int kind = uni(0, 5);
    std::vector<std::pair<Index, double>> c;
    if (kind == 0) {  // set packing / partitioning / covering
      for (int k = uni(2, 5); k > 0; --k) c.push_back({pick(bin), 1.0});
      const int s = uni(0, 3);
      row(s == 2 ? 1.0 : -kInf, s == 3 ? kInf : 1.0, c);
    } else if (kind == 1) {  // knapsack (or its covering counterpart)
      double tot = 0.0;
      for (int k = uni(2, 6); k > 0; --k) {
        const double a = uni(1, 9);
        c.push_back({pick(all), a});
        tot += a;
      }
      const double rhs = std::floor(tot * uni(3, 8) / 10.0);
      if (uni(0, 3)) row(-kInf, rhs, c); else row(rhs, kInf, c);
    } else if (kind == 2) {  // x <= y, x + y <= 1, x + y >= 1
      const int t = uni(0, 2);
      row(t == 2 ? 1.0 : -kInf, t == 0 ? 0.0 : (t == 1 ? 1.0 : kInf), {{pick(bin), 1.0}, {pick(bin), t == 0 ? -1.0 : 1.0}});
    } else if (kind == 3 && !gen.empty()) {  // big-M: g <= M x
      row(-kInf, 0.0, {{pick(gen), 1.0}, {pick(bin), -static_cast<double>(uni(2, 9))}});
    } else if (kind == 4) {  // cardinality
      for (int k = uni(3, 6); k > 0; --k) c.push_back({pick(bin), 1.0});
      if (uni(0, 1)) row(-kInf, 2.0, c); else row(2.0, kInf, c);
    } else {  // mixed signs, one-sided (sometimes an equation)
      double lo = 0.0, hi = 0.0;
      for (int k = uni(2, 5); k > 0; --k) {
        const Index j = pick(all);
        double a = uni(-4, 4);
        if (a == 0.0) a = 1.0;
        c.push_back({j, a});
        (a > 0 ? hi : lo) += a * ub[j];
      }
      const double rhs = std::round(lo + (hi - lo) * uni(2, 7) / 10.0);
      const int s = uni(0, 5);
      row(s >= 3 ? rhs : -kInf, s == 5 || s < 3 ? rhs : kInf, c);
    }
  }
  return b.build();
}

// The integer points within the bounds of p satisfying its rows (absolute tolerance 1e-9).
std::vector<std::vector<double>> enumerate_feasible(const MipProblem& p) {
  const Index n = p.num_cols();
  const SparseMatrix R = p.A.transpose();
  std::vector<std::vector<double>> out;
  std::vector<double> x(n);
  for (Index j = 0; j < n; ++j) x[j] = p.col_lb[j];
  for (;;) {
    bool ok = true;
    for (Index i = 0; i < p.num_rows() && ok; ++i) {
      double act = 0.0;
      for (Index k = R.begin(i); k < R.end(i); ++k) act += R.value[k] * x[R.index[k]];
      ok = act >= p.row_lb[i] - 1e-9 && act <= p.row_ub[i] + 1e-9;
    }
    if (ok) out.push_back(x);
    Index j = 0;
    while (j < n && x[j] >= p.col_ub[j]) x[j] = p.col_lb[j], ++j;
    if (j == n) break;
    x[j] += 1.0;
  }
  return out;
}

// A small model with one-of groups and rows over them, to enumerate: groups of binaries with a partitioning or
// packing row each (some binaries in two such rows, some in none), integer columns linked to a group by an
// equation  sum_k a_k x_k - y = c  (a start time), precedence-like rows between integer columns, capacity rows
// over members of several groups against an integer level with a cost, and a few rows with mixed signs.
MipProblem random_group_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Builder b;
  std::vector<std::vector<Index>> groups;
  std::vector<Index> bin, gen;
  const int ng = uni(1, 3);
  for (int g = 0; g < ng; ++g) {
    groups.emplace_back();
    for (int k = uni(2, 4); k > 0; --k) {
      groups.back().push_back(b.col(uni(0, 3) ? 0.0 : uni(-2, 2), 0.0, 1.0, true));
      bin.push_back(groups.back().back());
    }
  }
  for (int k = uni(0, 2); k > 0; --k) bin.push_back(b.col(uni(-2, 2), 0.0, 1.0, true));
  auto pick = [&](const std::vector<Index>& v) { return v[uni(0, static_cast<int>(v.size()) - 1)]; };
  for (int g = 0; g < ng; ++g) {
    std::vector<std::pair<Index, double>> c;
    for (Index j : groups[g]) c.push_back({j, 1.0});
    if (uni(0, 4) == 0) {  // a member of another group or a loose binary joins the row
      const Index j = pick(bin);
      if (std::none_of(c.begin(), c.end(), [&](const auto& e) { return e.first == j; })) c.push_back({j, 1.0});
    }
    b.row(uni(0, 3) ? 1.0 : -kInf, 1.0, c);
  }
  // Linked integer columns.
  for (int g = 0; g < ng; ++g) {
    if (uni(0, 3) == 0) continue;
    const Index y = b.col(uni(0, 2) ? 0.0 : uni(-2, 2), uni(0, 1), uni(2, 6), true);
    gen.push_back(y);
    std::vector<std::pair<Index, double>> c;
    for (Index j : groups[g]) {
      if (uni(0, 5)) c.push_back({j, static_cast<double>(uni(-1, 6))});
    }
    c.erase(std::remove_if(c.begin(), c.end(), [](const auto& e) { return e.second == 0.0; }), c.end());
    if (c.empty()) continue;
    c.push_back({y, -1.0});
    const int s = uni(0, 5);
    const double rhs = uni(-1, 1);
    b.row(s == 4 ? -kInf : rhs, s == 5 ? kInf : rhs, c);
  }
  // Levels with a cost and capacity rows against them.
  for (int k = uni(0, 2); k > 0; --k) {
    const Index lvl = b.col(uni(1, 5), 0.0, uni(1, 4), true);
    gen.push_back(lvl);
    for (int r = uni(1, 3); r > 0; --r) {
      std::vector<std::pair<Index, double>> c;
      for (Index j : bin) {
        if (uni(0, 2) == 0) c.push_back({j, static_cast<double>(uni(1, 3))});
      }
      if (c.empty()) continue;
      c.push_back({lvl, -1.0});
      b.row(-kInf, 0.0, c);
    }
  }
  // Precedence-like rows between the integer columns, and rows with mixed signs over everything.
  std::vector<Index> all = bin;
  all.insert(all.end(), gen.begin(), gen.end());
  for (int r = uni(0, 3); r > 0 && gen.size() >= 2; --r) {
    const Index u = pick(gen), v = pick(gen);
    if (u != v) b.row(-kInf, -static_cast<double>(uni(0, 2)), {{u, 1.0}, {v, -1.0}});
  }
  for (int r = uni(0, 3); r > 0; --r) {
    std::vector<std::pair<Index, double>> c;
    for (int k = uni(2, 5); k > 0; --k) {
      const Index j = pick(all);
      double a = uni(-3, 4);
      if (a == 0.0) a = 2.0;
      if (std::none_of(c.begin(), c.end(), [&](const auto& e) { return e.first == j; })) c.push_back({j, a});
    }
    if (c.size() < 2) continue;
    const double rhs = uni(-2, 5);
    const int s = uni(0, 4);
    b.row(s >= 3 ? rhs : -kInf, s == 4 || s < 3 ? rhs : kInf, c);
  }
  return b.build();
}

}  // namespace

TEST(group_prop_keeps_feasible_points) {
  // One-of group propagation and shaving on enumerable models: every feasible point lies within the derived
  // bounds, and "infeasible" only where there is none.
  std::mt19937 rng(fuzz_seed(77123u));
  const int iters = fuzz_iters(6000);
  long long groups = 0, fixed = 0, bounds = 0, shaved = 0, infeasible = 0, with_points = 0;
  for (int it = 0; it < iters; ++it) {
    const MipProblem p = it % 3 == 0 ? random_enum_model(rng) : random_group_model(rng);
    const auto pts = enumerate_feasible(p);
    with_points += !pts.empty();
    for (int mode = 0; mode < 2; ++mode) {
      GroupPropOptions go;
      go.shave = mode == 1;
      const GroupPropResult gr = group_propagate(p, go);
      if (gr.infeasible) {
        if (mode == 1) ++infeasible;
        if (!CHECK(pts.empty())) std::fprintf(stderr, "  case %d mode %d: infeasible, %zu feasible points\n", it, mode, pts.size());
        continue;
      }
      REQUIRE(gr.lb.size() == static_cast<size_t>(p.num_cols()) && gr.ub.size() == gr.lb.size());
      if (mode == 1) groups += gr.groups, fixed += gr.fixed, bounds += gr.tightened, shaved += gr.shaved;
      bool ok = true;
      for (Index j = 0; j < p.num_cols() && ok; ++j) ok = gr.lb[j] >= p.col_lb[j] && gr.ub[j] <= p.col_ub[j];
      CHECK(ok);  // bounds only tighten
      for (const auto& x : pts) {
        bool in = true;
        for (Index j = 0; j < p.num_cols() && in; ++j) in = x[j] >= gr.lb[j] && x[j] <= gr.ub[j];
        if (!CHECK(in)) {
          std::fprintf(stderr, "  case %d mode %d: a feasible point is outside the derived bounds\n", it, mode);
          break;
        }
      }
    }
  }
  std::printf("  group propagation: %lld groups, %lld members fixed, %lld bounds, %lld shaving steps, %lld infeasible, "
              "%lld of %d models with a feasible point\n", groups, fixed, bounds, shaved, infeasible, with_points, iters);
  CHECK(groups > 0 && fixed > 0 && bounds > 0 && shaved > 0 && infeasible > 0 && with_points > iters / 10);
}

TEST(presolve_probing_equivalence_roundoff_regression) {
  // Fuzz seed 22, case 1184 of the sparsify models: probing reported the continuous column x5, which both probes
  // leave within 2.5e-10 of 0.5, as "x5 = 0.5 + 3.4e-11 x8"; the substitution put 3.4e-11 into a row (optimum
  // -1.5, the presolved solve returned a point violating a row by 1.33).
  const Model m = read_mps_string(
      "NAME\n"
      "OBJSENSE\n"
      "    MAX\n"
      "ROWS\n"
      " N  OBJ\n"
      " E  r0\n"
      " E  r1\n"
      " G  r2\n"
      " L  r3\n"
      " G  r4\n"
      "COLUMNS\n"
      "    MARKER0  'MARKER'  'INTORG'\n"
      "    x9  OBJ  -5\n"
      "    x8  r1  -5\n"
      "    x8  r2  2.5\n"
      "    x7  OBJ  -4\n"
      "    x7  r4  -4\n"
      "    x6  OBJ  -3\n"
      "    x6  r4  4\n"
      "    MARKER1  'MARKER'  'INTEND'\n"
      "    x5  OBJ  -1\n"
      "    x5  r0  8\n"
      "    x5  r1  1\n"
      "    x5  r2  -0.5\n"
      "    x5  r3  -4\n"
      "    x5  r4  8\n"
      "    MARKER2  'MARKER'  'INTORG'\n"
      "    x4  OBJ  -3\n"
      "    x4  r1  2\n"
      "    x4  r2  -1\n"
      "    x4  r4  4\n"
      "    x3  OBJ  5\n"
      "    x3  r1  7\n"
      "    x3  r2  -3.5\n"
      "    x2  OBJ  2\n"
      "    x2  r0  4\n"
      "    x2  r3  -2\n"
      "    x1  OBJ  -2\n"
      "    x1  r0  4\n"
      "    x1  r3  -2\n"
      "    x1  r4  4\n"
      "    MARKER3  'MARKER'  'INTEND'\n"
      "RHS\n"
      "    RHS  r0  20\n"
      "    RHS  r1  4.5\n"
      "    RHS  r2  -3.25\n"
      "    RHS  r3  -7\n"
      "    RHS  r4  19\n"
      "RANGES\n"
      "    RNG  r4  3\n"
      "BOUNDS\n"
      " BV BND  x9\n"
      " UP BND  x8  7\n"
      " BV BND  x7\n"
      " BV BND  x6\n"
      " UP BND  x5  2\n"
      " UP BND  x4  2\n"
      " BV BND  x3\n"
      " UP BND  x2  6\n"
      " UP BND  x1  2\n"
      "ENDATA\n");
  CHECK(compare_with_presolve(m, 0) == Status::Optimal);
}

TEST(presolve_probing_equivalence_value_inside_domain) {
  // A continuous column counts as pinned by a probe only on an exact point (zero width, or a few ulp), and its value
  // is that point. Probing v = 1 leaves z in [-3000.0000191, -3000.0000188] (from the equation "link"); the value was
  // rounded to -3000, 1.9e-5 outside, and "z = 7072.1459503 - 10072.1459503 v" substituted into "link" left
  // 1.9e-5 v = 0: v fixed to 0, b with it (the row "big" needs z <= -2059 at b = 1), so the optimum b = v = 1
  // (146.11) became w = 1 (237.22). Default settings; the reduced form of fuzz seed 10010003, case 9978 of the
  // time-window models (below, with MILP_PRESOLVE_DUAL_EQ=1).
  const Model small = read_mps_string(
      "NAME\n"
      "ROWS\n"
      " N  OBJ\n"
      " G  cover\n"
      " G  big\n"
      " E  link\n"
      "COLUMNS\n"
      "    z  big  -1\n"
      "    z  link  1\n"
      "    MARKER0  'MARKER'  'INTORG'\n"
      "    b  OBJ  111.11\n"
      "    b  cover  1\n"
      "    b  big  -9131.26271765\n"
      "    v  OBJ  35\n"
      "    v  link  10072.1459694\n"
      "    w  OBJ  237.22\n"
      "    w  cover  1\n"
      "    MARKER1  'MARKER'  'INTEND'\n"
      "RHS\n"
      "    RHS  cover  1\n"
      "    RHS  big  -7072.1459574\n"
      "    RHS  link  7072.1459503174992\n"
      "BOUNDS\n"
      " LO BND  z  -3000.0000191086233\n"
      " UP BND  z  7072.14595739\n"
      " BV BND  b\n"
      " BV BND  v\n"
      " BV BND  w\n"
      "ENDATA\n");
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  SolveResult res = solve(small, params);
  CHECK(res.status == Status::Optimal);
  CHECK_NEAR(res.objective, 146.11, 1e-6);
  for (int it = 0; it < 4; ++it) CHECK(compare_with_presolve(small, it) == Status::Optimal);
  // The fuzz case: the dual equation step makes p8 an equation, parallel columns merge t3 and t4 into z = t3 - t4,
  // and probing v9 meets the shape above (optimum 722.92, with the rounding 814.03).
  const Model fuzz = read_mps_string(
      "NAME\n"
      "ROWS\n"
      " N  OBJ\n"
      " G  p0\n"
      " G  p1\n"
      " G  p2\n"
      " G  p3\n"
      " G  p4\n"
      " G  p5\n"
      " G  p6\n"
      " G  p7\n"
      " G  p8\n"
      " G  o9\n"
      " E  o10\n"
      " G  o11\n"
      " G  o12\n"
      "COLUMNS\n"
      "    t0  OBJ  0.002\n"
      "    t0  p3  1\n"
      "    t1  p0  -1\n"
      "    t1  p1  -1\n"
      "    t1  p2  -1\n"
      "    t1  p4  1\n"
      "    t1  p6  1\n"
      "    t2  p0  1\n"
      "    t2  p3  -1\n"
      "    t2  p4  -1\n"
      "    t2  p5  -1\n"
      "    t2  p7  1\n"
      "    t2  p8  1\n"
      "    t3  p1  1\n"
      "    t3  p5  1\n"
      "    t3  p6  -1\n"
      "    t3  p7  -1\n"
      "    t4  p2  1\n"
      "    t4  p8  -1\n"
      "    MARKER0  'MARKER'  'INTORG'\n"
      "    b1_2  OBJ  132.96\n"
      "    b1_2  p0  -60000\n"
      "    b1_2  o9  1\n"
      "    b1_3  OBJ  202.22\n"
      "    b1_3  p1  -60000\n"
      "    b1_3  o9  1\n"
      "    v2  OBJ  35\n"
      "    v2  p1  13013\n"
      "    b1_4  OBJ  111.11\n"
      "    b1_4  p2  -60000\n"
      "    b1_4  o9  1\n"
      "    b2_0  OBJ  121.11\n"
      "    b2_0  p3  -60000\n"
      "    b2_0  o10  1\n"
      "    b2_1  OBJ  250.74\n"
      "    b2_1  p4  -60000\n"
      "    b2_1  o10  1\n"
      "    b2_3  OBJ  181.11\n"
      "    b2_3  p5  -60000\n"
      "    b2_3  o10  1\n"
      "    b3_1  OBJ  112.96\n"
      "    b3_1  p6  -60000\n"
      "    b3_1  o11  1\n"
      "    b3_2  OBJ  91.85\n"
      "    b3_2  p7  -60000\n"
      "    b3_2  o11  1\n"
      "    b4_2  OBJ  270.74\n"
      "    b4_2  p8  -60000\n"
      "    b4_2  o12  1\n"
      "    v9  OBJ  35\n"
      "    v9  p8  13013\n"
      "    MARKER1  'MARKER'  'INTEND'\n"
      "RHS\n"
      "    RHS  p0  -56983.4708099365\n"
      "    RHS  p1  -58983.4708099365\n"
      "    RHS  p2  -58957.4124298095\n"
      "    RHS  p3  -53983.4708099365\n"
      "    RHS  p4  -54996.5\n"
      "    RHS  p5  -56957.4124298095\n"
      "    RHS  p6  -58983.4708099365\n"
      "    RHS  p7  -54983.4708099365\n"
      "    RHS  p8  -55970.441619873\n"
      "    RHS  o9  1\n"
      "    RHS  o10  1\n"
      "    RHS  o11  1\n"
      "    RHS  o12  1\n"
      "BOUNDS\n"
      " LO BND  t0  6000\n"
      " UP BND  t0  8000\n"
      " LO BND  t1  14000\n"
      " UP BND  t1  18000\n"
      " LO BND  t2  13000\n"
      " UP BND  t2  19000\n"
      " LO BND  t3  14947\n"
      " UP BND  t3  19947\n"
      " LO BND  t4  2947\n"
      " BV BND  b1_2\n"
      " BV BND  b1_3\n"
      " BV BND  v2\n"
      " BV BND  b1_4\n"
      " BV BND  b2_0\n"
      " BV BND  b2_1\n"
      " BV BND  b2_3\n"
      " BV BND  b3_1\n"
      " BV BND  b3_2\n"
      " BV BND  b4_2\n"
      " BV BND  v9\n"
      "ENDATA\n");
  const char* v = std::getenv("MILP_PRESOLVE_DUAL_EQ");
  const std::string saved = v ? v : "";
  const bool had = v != nullptr;
  for (int on = 0; on < 2; ++on) {
    set_presolve_env("MILP_PRESOLVE_DUAL_EQ", on ? "1" : nullptr);
    res = solve(fuzz, params);
    CHECK(res.status == Status::Optimal);
    CHECK_NEAR(res.objective, 722.92, 1e-6);
    for (int it = 0; it < 4; ++it) CHECK(compare_with_presolve(fuzz, it) == Status::Optimal);
  }
  set_presolve_env("MILP_PRESOLVE_DUAL_EQ", had ? saved.c_str() : nullptr);
  // The small model with z near 5e6 or 2e7: z's domain at v = 1 is [c - dz, c] plus the propagation's slack, about
  // 1e-11 of the magnitudes, so a width limit relative to |z| (the first fix, ea9d7cc) still took it as a point, and
  // the midpoint's error times v's coefficient became a residue that fixed v = 0: 237.22 again. At 2e7 the lifted and
  // tightened big row is weaker than the probe's bound by 0.0042 (valid), so v may end 4e-7 below 1, within the
  // integrality tolerance: 146.1099854. Hence 1e-4 here.
  auto scaled = [](double B, double dz) {
    ModelBuilder mb;
    const double a = 10072.1459694, side = B + 0.3719, c = side - a;
    const Index z = mb.add_col("z", 0.0, c - dz, side + 100.0);
    const Index b = mb.add_col("b", 111.11, 0, 1, VarType::Binary);
    const Index v = mb.add_col("v", 35.0, 0, 1, VarType::Binary);
    const Index w = mb.add_col("w", 237.22, 0, 1, VarType::Binary);
    const Index cover = mb.add_row("cover", 1.0, kInf), big = mb.add_row("big", -(B + 50.3719), kInf);
    const Index link = mb.add_row("link", side, side);
    mb.add_coef(cover, b, 1.0), mb.add_coef(cover, w, 1.0);
    mb.add_coef(big, z, -1.0), mb.add_coef(big, b, -5086.072984700091);
    mb.add_coef(link, z, 1.0), mb.add_coef(link, v, a);
    return mb.build();
  };
  for (const double B : {5e6, 2e7}) {
    for (const double dz : {0.0, 1e-6, 5e-6, 2e-5}) {
      const Model m = scaled(B, dz);
      res = solve(m, params);
      CHECK(res.status == Status::Optimal);
      if (!CHECK_NEAR(res.objective, 146.11, 1e-4)) std::fprintf(stderr, "  B %g, dz %g\n", B, dz);
      for (int it = 0; it < 4; ++it) CHECK(compare_with_presolve(m, it) == Status::Optimal);
    }
  }
  // Fuzz seed 11, case 1650 of the directed test below: the equivalence z = v0 + (v1 - v0) v passed a width limit
  // relative to |v1 - v0| (3.6e5), but v0's midpoint error (3.6e-7) times link's coefficient on z (51.87) landed on the
  // row's side: once v and q were gone the empty row was 1.9e-5 off and the model was declared INFEASIBLE.
  const Model c1650 = read_mps_string(
      "NAME\n"
      "ROWS\n"
      " N  OBJ\n"
      " E  link\n"
      " L  qup\n"
      " G  qlo\n"
      " L  big\n"
      " G  cover\n"
      "COLUMNS\n"
      "    z  OBJ  -0.05703323723670231\n"
      "    z  link  -51.87105343250533\n"
      "    z  big  -0.03704465756321807\n"
      "    MARKER0  'MARKER'  'INTORG'\n"
      "    v  OBJ  25.926986833293334\n"
      "    v  link  15231552.728521012\n"
      "    v  qup  -117890.17065692534\n"
      "    v  qlo  -117890.17065692534\n"
      "    b  OBJ  149.8851465916471\n"
      "    b  big  6651.97435557383\n"
      "    b  cover  1\n"
      "    w  OBJ  258.3717163878645\n"
      "    w  cover  1\n"
      "    MARKER1  'MARKER'  'INTEND'\n"
      "    q  link  27.89869047158409\n"
      "    q  qup  1\n"
      "    q  qlo  1\n"
      "RHS\n"
      "    RHS  link  -50792.49090884908\n"
      "    RHS  big  -35.74285605728629\n"
      "    RHS  cover  1\n"
      "BOUNDS\n"
      " LO BND  z  -6651.132935975632\n"
      " UP BND  z  358028.714892587\n"
      " BV BND  v\n"
      " BV BND  b\n"
      " BV BND  w\n"
      " UP BND  q  117890.17065692534\n"
      "ENDATA\n");
  res = solve(c1650, params);
  CHECK(res.status == Status::Optimal);
  CHECK_NEAR(res.objective, -20243.7245, 1e-4);
  for (int it = 0; it < 4; ++it) CHECK(compare_with_presolve(c1650, it) == Status::Optimal);
  // Seed 0, case 191 (right in v0.15.0): with an absolute limit on |a| x width instead, the residue left by the
  // tiny coefficients (0.015, 0.018) made two parallel rows contradict each other: INFEASIBLE.
  const Model c191 = read_mps_string(
      "NAME\n"
      "ROWS\n"
      " N  OBJ\n"
      " E  link\n"
      " L  qup\n"
      " G  qlo\n"
      " L  big\n"
      " G  cover\n"
      "COLUMNS\n"
      "    z  link  0.014968940704920407\n"
      "    z  big  0.010574069392079081\n"
      "    MARKER0  'MARKER'  'INTORG'\n"
      "    v  OBJ  18.218850515432695\n"
      "    v  link  1233.8982121740376\n"
      "    v  qup  -51212.338400620836\n"
      "    v  qlo  -51212.338400620836\n"
      "    b  OBJ  136.08863011836465\n"
      "    b  big  332.7543726041332\n"
      "    b  cover  1\n"
      "    w  OBJ  262.9697127757604\n"
      "    w  cover  1\n"
      "    MARKER1  'MARKER'  'INTEND'\n"
      "    q  link  0.01844246870320783\n"
      "    q  qup  1\n"
      "    q  qlo  1\n"
      "RHS\n"
      "    RHS  link  7.504661683221992\n"
      "    RHS  big  5.796153144266877\n"
      "    RHS  cover  1\n"
      "BOUNDS\n"
      " LO BND  z  -145025.32553614778\n"
      " UP BND  z  504.2791301682957\n"
      " BV BND  v\n"
      " BV BND  b\n"
      " BV BND  w\n"
      " UP BND  q  51212.338400620836\n"
      "ENDATA\n");
  res = solve(c191, params);
  CHECK(res.status == Status::Optimal);
  CHECK_NEAR(res.objective, 154.3074806, 1e-6);
  for (int it = 0; it < 4; ++it) CHECK(compare_with_presolve(c191, it) == Status::Optimal);
}

TEST(group_prop_start_time_windows) {
  // Two jobs, each with three start options (one-of rows), start columns S = sum t x_t, job 2 after job 1
  // finishes (duration 2): S2 >= S1 + 2. Plain propagation fixes nothing; the windows leave job 1 the starts
  // {0, 1} and job 2 the starts {2, 3}.
  Builder b;
  std::vector<Index> x1, x2;
  for (int t = 0; t < 3; ++t) x1.push_back(b.col(0.0, 0.0, 1.0, true));  // starts 0, 1, 2
  for (int t = 0; t < 3; ++t) x2.push_back(b.col(0.0, 0.0, 1.0, true));  // starts 1, 2, 3
  const Index s1 = b.col(0.0, 0.0, 10.0, true), s2 = b.col(0.0, 0.0, 10.0, true);
  b.row(1.0, 1.0, {{x1[0], 1.0}, {x1[1], 1.0}, {x1[2], 1.0}});
  b.row(1.0, 1.0, {{x2[0], 1.0}, {x2[1], 1.0}, {x2[2], 1.0}});
  b.row(0.0, 0.0, {{x1[1], 1.0}, {x1[2], 2.0}, {s1, -1.0}});                 // start 0 has no entry
  b.row(0.0, 0.0, {{x2[0], 1.0}, {x2[1], 2.0}, {x2[2], 3.0}, {s2, -1.0}});
  b.row(-kInf, -2.0, {{s1, 1.0}, {s2, -1.0}});
  const MipProblem p = b.build();
  const GroupPropResult gr = group_propagate(p);
  REQUIRE(!gr.infeasible);
  CHECK(gr.groups == 2);
  CHECK(gr.lb[s1] == 0.0 && gr.ub[s1] == 1.0);
  CHECK(gr.lb[s2] == 2.0 && gr.ub[s2] == 3.0);
  CHECK(gr.ub[x1[2]] == 0.0 && gr.ub[x1[0]] == 1.0 && gr.ub[x1[1]] == 1.0);
  CHECK(gr.ub[x2[0]] == 0.0 && gr.ub[x2[1]] == 1.0 && gr.ub[x2[2]] == 1.0);
}

TEST(group_prop_shaves_a_level) {
  // Three jobs with one option each of 2 units and one of 1 unit at the same time slot, level L >= usage, cost on
  // L: every choice needs at least 3 units in the slot, the LP and plain propagation allow L = 0.
  Builder b;
  const Index L = b.col(1.0, 0.0, 9.0, true);
  std::vector<std::pair<Index, double>> cap;
  for (int j = 0; j < 3; ++j) {
    const Index a = b.col(0.0, 0.0, 1.0, true), c = b.col(0.0, 0.0, 1.0, true);
    b.row(1.0, 1.0, {{a, 1.0}, {c, 1.0}});
    cap.push_back({a, 2.0});
    cap.push_back({c, 1.0});
  }
  cap.push_back({L, -1.0});
  b.row(-kInf, 0.0, cap);
  const MipProblem p = b.build();
  const GroupPropResult gr = group_propagate(p);
  REQUIRE(!gr.infeasible);
  CHECK(gr.lb[L] == 3.0);
}

TEST(probing_lifting_keeps_feasible_points) {
  // Probing results on enumerable models: every feasible point satisfies the derived bounds, equivalences and
  // conflicts and each lifted row (liftings of different rows hold together: at most one per row).
  std::mt19937 rng(fuzz_seed(4242u));
  const int iters = fuzz_iters(2000);
  long long lifts = 0, fills = 0, conflicts = 0, equivs = 0, infeasible = 0;
  for (int it = 0; it < iters; ++it) {
    const MipProblem p = random_enum_model(rng);
    const auto pts = enumerate_feasible(p);
    // Mode 0: one candidate at a time. Modes 1 and 2: batches of 4 candidates on 1 and on 4 threads (the same
    // result on any thread count); mode 3: batches of 3 on 2 threads, the helpers used for every batch.
    ProbingResult batched1;
    for (int mode = 0; mode < 4; ++mode) {
    ProbingOptions po;
    po.lift = true;
    po.max_conflicts = 100000;
    po.batch = mode == 0 ? 0 : mode == 3 ? 3 : 4;
    po.threads = mode == 2 ? 4 : mode == 3 ? 2 : 1;
    if (mode >= 2) po.par_min = 0;
    const ProbingResult pr = probe_binaries(p, 10000000, po);
    if (mode == 1) batched1 = pr;
    if (mode == 2) {
      bool same = pr.infeasible == batched1.infeasible && pr.probes == batched1.probes && pr.work == batched1.work &&
                  pr.lb == batched1.lb && pr.ub == batched1.ub && pr.conflicts == batched1.conflicts &&
                  pr.equiv.size() == batched1.equiv.size() && pr.lifts.size() == batched1.lifts.size();
      for (size_t t = 0; same && t < pr.equiv.size(); ++t) {
        same = pr.equiv[t].y == batched1.equiv[t].y && pr.equiv[t].x == batched1.equiv[t].x &&
               pr.equiv[t].v0 == batched1.equiv[t].v0 && pr.equiv[t].v1 == batched1.equiv[t].v1;
      }
      for (size_t t = 0; same && t < pr.lifts.size(); ++t) {
        same = pr.lifts[t].row == batched1.lifts[t].row && pr.lifts[t].col == batched1.lifts[t].col &&
               pr.lifts[t].delta == batched1.lifts[t].delta && pr.lifts[t].one == batched1.lifts[t].one;
      }
      if (!CHECK(same)) std::fprintf(stderr, "  case %d: batched probing differs between 1 and 4 threads\n", it);
    }
    if (pr.infeasible) {
      if (mode == 0) ++infeasible;
      if (!CHECK(pts.empty())) std::fprintf(stderr, "  case %d mode %d: probing infeasible, %zu feasible points\n", it, mode, pts.size());
      continue;
    }
    bool ok = true;
    for (const auto& x : pts) {
      for (Index j = 0; j < p.num_cols(); ++j) ok = ok && x[j] >= pr.lb[j] - 1e-9 && x[j] <= pr.ub[j] + 1e-9;
      for (const ProbingResult::Equiv& e : pr.equiv) ok = ok && std::abs(x[e.y] - (e.v0 + (e.v1 - e.v0) * x[e.x])) <= 1e-9;
      for (const auto& [a, c] : pr.conflicts) ok = ok && !(x[a >> 1] == (a & 1) && x[c >> 1] == (c & 1));
    }
    if (!CHECK(ok)) std::fprintf(stderr, "  case %d: bounds / equivalences / conflicts cut off a feasible point\n", it);
    const SparseMatrix R = p.A.transpose();
    std::vector<char> lifted(p.num_rows(), 0);
    for (const ProbingResult::Lift& l : pr.lifts) {
      CHECK(!lifted[l.row]);
      lifted[l.row] = 1;
      // The row in <= form with the lifting applied.
      const double s = l.upper ? 1.0 : -1.0;
      std::vector<double> a(p.num_cols(), 0.0);
      for (Index k = R.begin(l.row); k < R.end(l.row); ++k) a[R.index[k]] = s * R.value[k];
      CHECK(l.fill == (a[l.col] == 0.0));
      double rhs = l.upper ? p.row_ub[l.row] : -p.row_lb[l.row];
      a[l.col] += l.one ? l.delta : -l.delta;
      if (!l.one) rhs -= l.delta;
      bool row_ok = true;
      for (const auto& x : pts) {
        double act = 0.0;
        for (Index j = 0; j < p.num_cols(); ++j) act += a[j] * x[j];
        row_ok = row_ok && act <= rhs + 1e-9;
      }
      if (!CHECK(row_ok)) std::fprintf(stderr, "  case %d: lifting of row %d by col %d cuts off a feasible point\n", it, l.row, l.col);
      if (mode == 0) ++lifts, fills += l.fill;
    }
    if (mode == 0) conflicts += static_cast<long long>(pr.conflicts.size()), equivs += static_cast<long long>(pr.equiv.size());
    }
  }
  std::printf("  probing: %lld liftings (%lld new entries), %lld conflicts, %lld equivalences, %lld infeasible\n", lifts,
              fills, conflicts, equivs, infeasible);
  CHECK(lifts > iters / 4);
  CHECK(fills > 0);
  CHECK(conflicts > iters);
}

TEST(presolve_probing_round_trip_enumerated) {
  // Presolve with probing (liftings, passes, kept implications; clique extension): the feasible points of the
  // original problem map exactly onto those of the reduced one (crush), and back (postsolve).
  std::mt19937 rng(fuzz_seed(777777u));
  const int iters = fuzz_iters(1500);
  long long lifts = 0, compared = 0;
  for (int it = 0; it < iters; ++it) {
    const MipProblem p = random_enum_model(rng);
    const auto pts = enumerate_feasible(p);
    PresolveOptions o = only_probing();
    o.probing_cliques = it % 2 == 1;
    Presolver pre;
    const PresolveStatus st = pre.run(p, o, kQuiet);
    if (st == PresolveStatus::Infeasible) {
      if (!CHECK(pts.empty())) std::fprintf(stderr, "  case %d: presolve infeasible, %zu feasible points\n", it, pts.size());
      continue;
    }
    REQUIRE(st == PresolveStatus::Reduced);
    lifts += pre.stats().probing_lifts;
    const MipProblem& q = pre.reduced();
    std::set<std::vector<double>> image;
    bool ok = true;
    for (const auto& x : pts) {
      const std::vector<double> z = pre.crush(x);
      ok = ok && q.max_violation(z) <= 1e-9;
      image.insert(z);
    }
    if (!CHECK(ok)) std::fprintf(stderr, "  case %d: presolve cut off a feasible point\n", it);
    if (q.num_cols() > 14) continue;
    const auto red = enumerate_feasible(q);
    ++compared;
    if (!CHECK_EQ(red.size(), image.size())) {
      std::fprintf(stderr, "  case %d: %zu reduced vs %zu original points\n", it, red.size(), image.size());
    }
    bool back = true;
    for (const auto& z : red) back = back && p.max_violation(pre.postsolve(z)) <= 1e-9;
    if (!CHECK(back)) std::fprintf(stderr, "  case %d: a reduced point postsolves to an infeasible one\n", it);
  }
  std::printf("  probing round trip: %lld liftings, %lld compared exactly\n", lifts, compared);
  CHECK(lifts > iters / 10);
  CHECK(compared > iters / 2);
}

namespace {

// Presolves p with o and checks the round trip against enumeration: every feasible point of p crushes onto a
// feasible reduced point, and (reduced problems of at most 14 columns) the reduced feasible points are exactly
// those images and postsolve to feasible points of p. Returns false if presolve found p infeasible.
bool check_round_trip(const MipProblem& p, const PresolveOptions& o, int it, Presolver& pre, long long* compared) {
  const auto pts = enumerate_feasible(p);
  const PresolveStatus st = pre.run(p, o, kQuiet);
  if (st == PresolveStatus::Infeasible) {
    if (!CHECK(pts.empty())) std::fprintf(stderr, "  case %d: presolve infeasible, %zu feasible points\n", it, pts.size());
    return false;
  }
  REQUIRE(st == PresolveStatus::Reduced);
  const MipProblem& q = pre.reduced();
  std::set<std::vector<double>> image;
  bool ok = true;
  for (const auto& x : pts) {
    const std::vector<double> z = pre.crush(x);
    ok = ok && q.max_violation(z) <= 1e-9;
    image.insert(z);
  }
  if (!CHECK(ok)) std::fprintf(stderr, "  case %d: presolve cut off a feasible point\n", it);
  if (q.num_cols() > 14) return true;
  const auto red = enumerate_feasible(q);
  ++*compared;
  if (!CHECK_EQ(red.size(), image.size())) {
    std::fprintf(stderr, "  case %d: %zu reduced vs %zu original points\n", it, red.size(), image.size());
  }
  bool back = true;
  for (const auto& z : red) back = back && p.max_violation(pre.postsolve(z)) <= 1e-9;
  if (!CHECK(back)) std::fprintf(stderr, "  case %d: a reduced point postsolves to an infeasible one\n", it);
  return true;
}

// Random models around equations whose columns also appear in pair rows a_j x_j + a_k x_k <= / >= c with the side
// set so that the row implies a bound of x_j exactly, cuts it by 1 / a_j, or misses it by 1 / a_j (what
// implied_by_rows looks for), plus a few general rows around a point x0. Integer columns (binaries, [0, 3],
// [-1, 2]); with `mixed`, also continuous columns (some unbounded on one side), fractional coefficients and sides.
Model random_subst_model(std::mt19937& rng, bool mixed) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  std::vector<double> lb, ub, x0;
  const int n = mixed ? uni(4, 10) : uni(4, 8);
  for (int j = 0; j < n; ++j) {
    const int kind = uni(0, mixed ? 6 : 2);
    double l = 0.0, u = 1.0;
    if (kind == 1) u = 3.0;
    if (kind == 2) l = -1.0, u = 2.0;
    if (kind >= 3) l = uni(-2, 0) * 0.5, u = l + uni(1, 8) * 0.5;
    const VarType t = kind >= 3 ? VarType::Continuous : (kind == 0 ? VarType::Binary : VarType::Integer);
    const double cost = t == VarType::Continuous && uni(0, 1) == 0 ? 0.0 : uni(-4, 4) * (mixed && uni(0, 2) == 0 ? 0.5 : 1.0);
    b.add_col("x" + std::to_string(j), cost, l, u, t);
    lb.push_back(l), ub.push_back(u);
    x0.push_back(kind >= 3 ? l + (u - l) * uni(0, 4) / 4.0 : uni(static_cast<int>(l), static_cast<int>(u)));
  }
  auto pick = [&] { return uni(0, n - 1); };
  int r = 0;
  auto unique = [](const std::vector<std::pair<Index, double>>& c) {
    std::vector<std::pair<Index, double>> u;
    for (const auto& e : c) {
      if (e.second != 0.0 && std::none_of(u.begin(), u.end(), [&](const auto& f) { return f.first == e.first; })) {
        u.push_back(e);
      }
    }
    return u;
  };
  auto row = [&](double lo, double hi, const std::vector<std::pair<Index, double>>& c) {
    if (c.size() < 2) return;
    const Index i = b.add_row("r" + std::to_string(r++), lo, hi);
    for (const auto& [j, v] : c) b.add_coef(i, j, v);
  };
  auto act = [&](const std::vector<std::pair<Index, double>>& c) {
    double v = 0.0;
    for (const auto& [j, a] : c) v += a * x0[j];
    return v;
  };
  const double fracs[] = {1.0, 1.0, 1.0, 2.0, 0.5, 0.25};
  std::vector<Index> eq_cols;
  for (int k = uni(1, mixed ? 4 : 3); k > 0; --k) {  // equations through x0
    std::vector<std::pair<Index, double>> c;
    for (int t = uni(2, 4); t > 0; --t) {
      c.push_back({pick(), (uni(0, 1) ? 1.0 : -1.0) * (mixed ? fracs[uni(0, 5)] : (uni(0, 4) ? 1.0 : 2.0))});
    }
    c = unique(c);
    row(act(c), act(c), c);
    for (const auto& e : c) eq_cols.push_back(e.first);
  }
  for (int k = uni(2, 7); k > 0; --k) {  // pair rows implying (or nearly implying) a bound of x_j
    const Index j = pick();
    Index k2 = pick();
    if (k2 == j) k2 = (j + 1) % n;
    const double aj = (uni(0, 3) ? 1.0 : 2.0) * (uni(0, 1) ? 1.0 : -1.0);
    const double ak = (uni(0, 1) ? 1.0 : -1.0) * uni(1, 2) * (mixed && uni(0, 2) == 0 ? 0.5 : 1.0);
    const int side = uni(0, 4);  // cuts the bound (side 0), implies it exactly (1, 2), misses it (3, 4)
    const double slack = (side == 0 ? -1.0 : (side <= 2 ? 0.0 : 1.0)) * (mixed && uni(0, 1) ? 0.5 : 1.0);
    const double kmin = ak > 0 ? ak * lb[k2] : ak * ub[k2], kmax = ak > 0 ? ak * ub[k2] : ak * lb[k2];
    if (uni(0, 1)) {  // implies x_j <= ub_j: aj x_j + ak x_k <= aj ub_j + min(ak x_k) (aj > 0)
      if (aj > 0) row(-kInf, aj * ub[j] + kmin + slack, {{j, aj}, {k2, ak}});
      else row(aj * ub[j] + kmax - slack, kInf, {{j, aj}, {k2, ak}});
    } else {  // implies x_j >= lb_j
      if (aj > 0) row(aj * lb[j] + kmax - slack, kInf, {{j, aj}, {k2, ak}});
      else row(-kInf, aj * lb[j] + kmin + slack, {{j, aj}, {k2, ak}});
    }
  }
  for (int k = uni(1, 3); k > 0; --k) {  // general rows around x0
    std::vector<std::pair<Index, double>> c;
    for (int t = uni(2, 4); t > 0; --t) {
      // Mixed: half of the entries from the equations' columns (substitutions that add entries to these rows).
      const Index j = mixed && !eq_cols.empty() && uni(0, 1) ? eq_cols[uni(0, static_cast<int>(eq_cols.size()) - 1)] : pick();
      c.push_back({j, static_cast<double>(uni(-3, 3))});
    }
    c = unique(c);
    const double v = act(c);
    if (uni(0, 1)) row(-kInf, v + uni(0, 2), c); else row(v - uni(0, 2), kInf, c);
  }
  if (mixed && uni(0, 3) == 0) {  // a column unbounded on one side
    Model m = b.build();
    const Index j = uni(0, n - 1);
    if (m.col_type[j] == VarType::Continuous) {
      if (uni(0, 1)) m.col_lb[j] = -kInf; else m.col_ub[j] = kInf;
    }
    if (uni(0, 1)) m.sense = ObjSense::Maximize;
    return m;
  }
  if (uni(0, 1)) b.model().sense = ObjSense::Maximize;
  return b.build();
}

}  // namespace

TEST(presolve_substitution_implied_bounds_in_place) {
  // x <= y and x >= y (two rows) imply x's bounds from y's and y's from x's (both [0, 3]). Once x is substituted out
  // of x + p - q = 2 (its bounds implied by them), y >= 0 is still implied (y >= 2 - p + q) but y <= 3 is not
  // (2 - p + q reaches 4, and y + s - 2 t = 1 gives y <= 5): it must stay when y is substituted. The reduced
  // problem has exactly the original's points.
  Builder b;
  const Index x = b.col(1.0, 0.0, 3.0, true), y = b.col(-1.0, 0.0, 3.0, true);
  std::vector<Index> v;
  for (int k = 0; k < 4; ++k) v.push_back(b.col(k - 1.5, 0.0, 2.0, true));
  b.row(2.0, 2.0, {{x, 1.0}, {v[0], 1.0}, {v[1], -1.0}});
  b.row(1.0, 1.0, {{y, 1.0}, {v[2], 1.0}, {v[3], -2.0}});
  b.row(-kInf, 0.0, {{x, 1.0}, {y, -1.0}});
  b.row(0.0, kInf, {{x, 1.0}, {y, -1.0}});
  b.row(-kInf, 3.0, {{v[0], 1.0}, {v[1], 1.0}});
  b.row(-kInf, 3.0, {{v[2], 1.0}, {v[3], 1.0}});
  const MipProblem p = b.build();
  PresolveOptions o = only_subst();
  o.substitution_bounded = false;
  Presolver pre;
  long long compared = 0;
  REQUIRE(check_round_trip(p, o, 0, pre, &compared));
  CHECK_EQ(compared, 1);
  CHECK_EQ(reduced_index(pre, x), -1);
  CHECK(pre.stats().subst_implied >= 1);
  CHECK_EQ(enumerate_feasible(pre.reduced()).size(), enumerate_feasible(p).size());
}

TEST(presolve_substitution_round_trip_enumerated) {
  // Substitution with bounds implied by other rows (on, off; fill allowance on or off; alone or with bound
  // tightening, coefficient tightening and aggregation) on enumerable models: the feasible points map exactly onto
  // those of the reduced problem (crush) and back (postsolve). Pure integer: the fill allowance (continuous columns
  // only) is covered by the MILP test below.
  std::mt19937 rng(fuzz_seed(13579u));
  const int iters = fuzz_iters(2000);
  long long by_rows = 0, compared = 0;
  for (int it = 0; it < iters; ++it) {
    MipProblem p;
    REQUIRE(MipProblem::from_model(random_subst_model(rng, false), &p));
    PresolveOptions o = only(it % 2 == 0, it % 4 == 1, false, false, it % 3 == 0);
    o.substitution = true;
    o.substitution_implied = it % 5 != 4;
    o.substitution_fill = it % 7 == 6 ? 0 : 8;
    o.clique_extension = it % 2 == 1;
    Presolver pre;
    if (!check_round_trip(p, o, it, pre, &compared)) continue;
    by_rows += pre.stats().subst_implied;
    CHECK_EQ(pre.stats().subst_fill, 0);
  }
  std::printf("  substitution round trip: %lld implied free by other rows, %lld compared exactly\n", by_rows, compared);
  CHECK(by_rows > iters / 10);
  CHECK(compared > iters / 2);
}

TEST(presolve_random_substitution_milps_match_no_presolve) {
  // Mixed models around equations, with the default presolve and, in a third of the cases, without bound tightening
  // and probing (the bounds propagation tightens make most columns implied free; substitutions that add nonzeros
  // wait for probing): more substitutions that keep their row and grow the matrix.
  std::mt19937 rng(fuzz_seed(86420u));
  const int iters = fuzz_iters(2000);
  int optimal = 0;
  PresolveOptions plain;
  plain.bound_tightening = false;
  plain.probing = false;
  for (int it = 0; it < iters; ++it) {
    const Model m = random_subst_model(rng, true);
    optimal += compare_with_presolve(m, it, -1, it % 3 == 2 ? &plain : nullptr) == Status::Optimal;
  }
  const long long subst = g_stats.substitutions, by_rows = g_stats.subst_implied, grew = g_stats.subst_fill;
  std::printf("  substitution models: %d optimal, %lld kept rows grew\n", optimal, grew);
  print_coverage("substitution");
  CHECK(optimal > iters / 3);
  CHECK(subst > iters / 10);
  CHECK(by_rows > iters / 40);
  CHECK(grew > iters / 100);
}

// Facility covering models: binary facilities y_i, binary assignments x_ij with x_ij <= y_i (aggregated
// sum_j x_ij <= |J| y_i, disaggregated, or sometimes with a smaller capacity), client rows sum_i x_ij >= 1 or
// == 1, costs of either sign on the assignments and some side rows.
Model random_vub_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  const int nf = uni(2, 4), nc = uni(2, 5);
  std::vector<Index> y(nf);
  std::vector<std::vector<Index>> x(nf, std::vector<Index>(nc, -1));
  for (int i = 0; i < nf; ++i) y[i] = b.add_col("y" + std::to_string(i), uni(1, 6), 0.0, 1.0, VarType::Binary);
  int r = 0;
  auto row = [&](double lo, double hi, const std::vector<std::pair<Index, double>>& c) {
    const Index k = b.add_row("r" + std::to_string(r++), lo, hi);
    for (const auto& [j, v] : c) b.add_coef(k, j, v);
  };
  for (int i = 0; i < nf; ++i) {
    std::vector<std::pair<Index, double>> agg;
    for (int j = 0; j < nc; ++j) {
      if (uni(0, 4) == 0) continue;
      x[i][j] = b.add_col("x" + std::to_string(i) + "_" + std::to_string(j), uni(0, 3) == 0 ? uni(1, 3) : -uni(0, 2) * 0.5,
                          0.0, 1.0, VarType::Binary);
      agg.push_back({x[i][j], static_cast<double>(uni(1, 2))});
    }
    const int kind = uni(0, 3);
    double cap = 0.0;
    for (const auto& e : agg) cap += e.second;
    if (kind == 3) cap = std::max(1.0, cap - uni(1, 2));  // a capacity: not a variable upper bound
    if (kind == 0) {
      for (const auto& e : agg) row(-kInf, 0.0, {{e.first, 1.0}, {y[i], -1.0}});
    } else if (!agg.empty()) {
      agg.push_back({y[i], -cap});
      if (kind == 2) {
        for (auto& e : agg) e.second = -e.second;
        row(0.0, kInf, agg);
      } else {
        row(-kInf, 0.0, agg);
      }
    }
  }
  for (int j = 0; j < nc; ++j) {
    std::vector<std::pair<Index, double>> c;
    for (int i = 0; i < nf; ++i) {
      if (x[i][j] >= 0) c.push_back({x[i][j], 1.0});
    }
    if (c.empty()) continue;
    if (uni(0, 3) == 0) row(1.0, 1.0, c);
    else row(1.0, kInf, c);
  }
  for (int t = uni(0, 2); t > 0; --t) {  // side rows on facilities and assignments
    std::vector<std::pair<Index, double>> c;
    for (int i = 0; i < nf; ++i) {
      if (uni(0, 1)) c.push_back({y[i], static_cast<double>(uni(1, 3))});
      const int j = uni(0, nc - 1);
      if (x[i][j] >= 0 && uni(0, 2) == 0) c.push_back({x[i][j], static_cast<double>(uni(-2, 2))});
    }
    std::vector<std::pair<Index, double>> u;
    for (const auto& e : c) {
      if (e.second != 0.0 && std::none_of(u.begin(), u.end(), [&](const auto& f) { return f.first == e.first; })) u.push_back(e);
    }
    if (u.empty()) continue;
    if (uni(0, 1)) row(-kInf, uni(2, 6), u);
    else row(1.0, kInf, u);
  }
  return b.build();
}

TEST(presolve_random_vub_milps_match_no_presolve) {
  // Dual aggregation with the default presolve, and alone with bound tightening (fewer other reductions first).
  std::mt19937 rng(fuzz_seed(24680u));
  const int iters = fuzz_iters(1500);
  int optimal = 0;
  PresolveOptions alone = only(true, false, false, false, false);
  alone.dual_aggregation = true;
  for (int it = 0; it < iters; ++it) {
    optimal += compare_with_presolve(random_vub_model(rng), it, -1, it % 2 == 0 ? &alone : nullptr) == Status::Optimal;
  }
  const long long agg = g_stats.dual_aggregations;
  std::printf("  variable-upper-bound models: %d optimal\n", optimal);
  print_coverage("vub");
  CHECK(optimal > iters / 3);
  CHECK(agg > iters);
}

TEST(presolve_complement_keeps_the_group_member) {
  // x0 + x1 + x2 = 1 with complements y_k = 1 - x_k used in big-M rows: the aggregation keeps the x_k, so the
  // partitioning row survives as it is (without the rule the first complement pair may leave y in it).
  for (bool keep : {true, false}) {
    Builder b;
    std::vector<Index> x, y;
    for (int k = 0; k < 3; ++k) x.push_back(b.col(k + 1.0, 0.0, 1.0, true));
    for (int k = 0; k < 3; ++k) y.push_back(b.col(0.0, 0.0, 1.0, true));
    const Index w = b.col(-1.0, 0.0, 10.0);
    for (int k = 0; k < 3; ++k) b.row(1.0, 1.0, {{y[k], 1.0}, {x[k], 1.0}});  // y listed first
    b.row(1.0, 1.0, {{x[0], 1.0}, {x[1], 1.0}, {x[2], 1.0}});
    for (int k = 0; k < 3; ++k) {
      b.row(-kInf, 2.0 * k + 1.0, {{w, 1.0}, {y[k], -10.0}});
      b.row(-kInf, 12.0, {{w, 1.0}, {y[k], 3.0}, {x[(k + 1) % 3], 1.0}});
    }
    const Model m = b.b.build();
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    PresolveOptions o = only(false, false, false, false, true);
    o.keep_members = keep;
    Presolver pre;
    REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
    CHECK(pre.stats().aggregations == 3);
    int kept = 0;
    for (int k = 0; k < 3; ++k) kept += reduced_index(pre, x[k]) >= 0;
    if (keep) CHECK(kept == 3);
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    const SolveResult r = solve(m, params);
    REQUIRE(r.status == Status::Optimal);
    params.presolve = false;
    const SolveResult r0 = solve(m, params);
    REQUIRE(r0.status == Status::Optimal);
    CHECK_NEAR(r.objective, r0.objective, 1e-9);
  }
}

TEST(presolve_probing_does_not_lift_a_redundant_row) {
  // R: y - 3 t + 100 a <= 100 (a = 1: y <= 3 t). Probing fixes a = 0 (a = 1 forces c = 1 and c = 0), which
  // makes R redundant (y <= 50); the same pass finds the lift of R by c (c = 1: y <= 5 and a = 0, so R has a
  // slack of 98). Lifted, the row stays as y - 3 t + 98 c <= 100; with the rule it is left alone.
  for (bool live : {true, false}) {
    Builder b;
    const Index c = b.col(1.0, 0.0, 1.0, true);  // probed before a: the lift is found while a is still free
    const Index a = b.col(1.0, 0.0, 1.0, true);
    const Index y = b.col(-1.0, 0.0, 50.0);
    const Index t = b.col(2.0, 1.0, 5.0, true);
    b.row(-kInf, 100.0, {{y, 1.0}, {t, -3.0}, {a, 100.0}});
    b.row(-kInf, 0.0, {{a, 1.0}, {c, -1.0}});
    b.row(-kInf, 1.0, {{a, 1.0}, {c, 1.0}});
    b.row(-kInf, 50.0, {{y, 1.0}, {c, 45.0}});
    const Model m = b.b.build();
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    PresolveOptions o = only_probing();
    o.lift_live = live;
    Presolver pre;
    REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
    CHECK(pre.stats().probing_fixed >= 1);
    CHECK(reduced_index(pre, a) < 0);
    CHECK((pre.stats().probing_lifts == 0) == live);
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    const SolveResult r = solve(m, params);
    params.presolve = false;
    const SolveResult r0 = solve(m, params);
    REQUIRE(r.status == Status::Optimal);
    REQUIRE(r0.status == Status::Optimal);
    CHECK_NEAR(r.objective, r0.objective, 1e-9);
  }
}

TEST(presolve_dyadic_rows_tighten_exactly_and_become_unit_rows) {
  // x + 0.25 y <= 1 over binaries: coefficient tightening gives 0.25 on x and the side 0.25. With the rounding
  // margin of non-integral rows the coefficient is 0.25 + 2e-13 and the row is no clique; exact, it is
  // 0.25 (x + y) <= 0.25, which unit_rows writes as x + y <= 1. Likewise 238 (u + v + w) >= 238 becomes
  // u + v + w >= 1.
  for (int mode = 0; mode < 3; ++mode) {
    Builder b;
    const Index x = b.col(-3.0, 0.0, 1.0, true);
    const Index y = b.col(-1.0, 0.0, 1.0, true);
    const Index u = b.col(2.0, 0.0, 1.0, true), v = b.col(3.0, 0.0, 1.0, true), w = b.col(4.0, 0.0, 1.0, true);
    b.row(-kInf, 1.0, {{x, 1.0}, {y, 0.25}});
    b.row(238.0, kInf, {{u, 238.0}, {v, 238.0}, {w, 238.0}});
    b.row(-kInf, 2.0, {{x, 1.0}, {y, 1.0}, {u, 1.0}, {v, 1.0}});
    // A row with continuous columns keeps its coefficients (divided by 4 it would be held to four times the
    // feasibility tolerance in its original form).
    const Index c1 = b.col(-0.5, 0.0, 2.0), c2 = b.col(-0.25, 0.0, 2.0);
    b.row(-kInf, 6.0, {{c1, 4.0}, {c2, 4.0}});
    b.row(-kInf, 3.0, {{c1, 1.0}, {c2, 2.0}, {x, 1.0}});
    const Model m = b.b.build();
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    PresolveOptions o = only(false, true, false, false, false);
    o.lift_dyadic = mode >= 1;
    o.unit_rows = mode == 2;
    Presolver pre;
    REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
    const MipProblem& q = pre.reduced();
    const SparseMatrix R = q.A.transpose();
    REQUIRE(q.num_rows() == 5);
    CHECK(R.value[R.begin(3)] == 4.0);
    CHECK(q.row_ub[3] == 6.0);
    // Row 0: equal coefficients exactly when the tightening is exact; unit form with unit_rows.
    REQUIRE(R.end(0) - R.begin(0) == 2);
    const double a0 = R.value[R.begin(0)], a1 = R.value[R.begin(0) + 1];
    CHECK((a0 == a1) == (mode >= 1));
    CHECK((a0 == 1.0 && a1 == 1.0 && q.row_ub[0] == 1.0) == (mode == 2));
    if (mode == 1) CHECK(a0 == 0.25 && q.row_ub[0] == 0.25);
    // Row 1: the covering row.
    CHECK((R.value[R.begin(1)] == 1.0 && q.row_lb[1] == 1.0) == (mode == 2));
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    const SolveResult r = solve(m, params);
    REQUIRE(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, -1.0 - 0.75, 1e-9);  // x = 1, y = 0, u = 1; c1 = 1.5, c2 = 0
  }
}

TEST(presolve_integer_divisor_rescales_a_column) {
  // w = 10 (u - v) + 30 with u, v in [0, 5]: w is 0 modulo 10, so w = 10 w' (w in [-5, 65]: w' <= 6).
  // z = w + 5 t inherits a divisor of 5 once w is rescaled. Minimize z >= 37: z = 40.
  for (bool on : {true, false}) {
    Builder b;
    const Index u = b.col(0.0, 0.0, 5.0, true);
    const Index v = b.col(0.0, 0.0, 5.0, true);
    const Index w = b.col(0.0, -5.0, 65.0, true);
    const Index t = b.col(0.0, 0.0, 3.0, true);
    const Index z = b.col(1.0, 37.0, 200.0, true);
    b.row(30.0, 30.0, {{w, 1.0}, {u, -10.0}, {v, 10.0}});
    b.row(0.0, 0.0, {{z, 1.0}, {w, -1.0}, {t, -5.0}});
    b.row(-kInf, 7.0, {{u, 1.0}, {v, 1.0}, {t, 1.0}});
    const Model m = b.b.build();
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    PresolveOptions o = only(true, true, false, false, false);
    o.int_divisors = on;
    Presolver pre;
    REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
    CHECK(pre.stats().int_divisors == (on ? 2 : 0));
    const Index kw = reduced_index(pre, w), kz = reduced_index(pre, z);
    REQUIRE(kw >= 0);
    REQUIRE(kz >= 0);
    if (on) {
      CHECK_NEAR(pre.reduced().col_lb[kw], 3.0, 1e-12);  // w >= 37 - 5 * 3 = 22 from the second row
      CHECK_NEAR(pre.reduced().col_ub[kw], 6.0, 1e-12);
      CHECK_NEAR(pre.reduced().col_lb[kz], 8.0, 1e-12);  // z = 5 z', z >= 37
    }
    // A point of the original space survives crush and postsolve.
    std::vector<double> x(5, 0.0);
    x[u] = 3.0, x[v] = 2.0, x[w] = 40.0, x[t] = 0.0, x[z] = 40.0;
    const std::vector<double> back = pre.postsolve(pre.crush(x));
    for (Index j = 0; j < 5; ++j) CHECK_NEAR(back[j], x[j], 1e-9);
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    const SolveResult r = solve(m, params);
    REQUIRE(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, 40.0, 1e-9);
  }
}

// Integer columns defined by equations whose other coefficients share a divisor (with an offset), chains of
// them, a one-of group valued by one of them, and side rows.
Model random_divisor_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  int r = 0;
  auto row = [&](double lo, double hi, const std::vector<std::pair<Index, double>>& c) {
    const Index k = b.add_row("r" + std::to_string(r++), lo, hi);
    for (const auto& [j, v] : c) b.add_coef(k, j, v);
  };
  std::vector<Index> ints;
  const int nb = uni(2, 4);
  for (int i = 0; i < nb; ++i) {
    ints.push_back(b.add_col("u" + std::to_string(i), uni(-3, 3), uni(-2, 0), uni(2, 6), VarType::Integer));
  }
  std::vector<Index> der;
  for (int k = uni(1, 4); k > 0; --k) {
    const int g = uni(2, 5) * (uni(0, 3) == 0 ? uni(2, 3) : 1);
    const int aw = uni(0, 3) == 0 ? uni(2, 3) : 1;
    const bool wide = uni(0, 2) == 0;
    const Index w = b.add_col("w" + std::to_string(der.size()), uni(-3, 3), wide ? -200.0 : uni(-20, 0),
                              wide ? 200.0 : uni(5, 60), VarType::Integer);
    std::vector<std::pair<Index, double>> c{{w, uni(0, 1) ? aw : -aw}};
    // Terms: base columns with multiples of aw g, or an earlier derived column with coefficient aw (a chain: the
    // divisor shows only after that column was rescaled).
    for (int t = uni(1, 3); t > 0; --t) {
      const bool chain = !der.empty() && uni(0, 2) == 0;
      const Index j = chain ? der[uni(0, static_cast<int>(der.size()) - 1)] : ints[uni(0, nb - 1)];
      if (std::any_of(c.begin(), c.end(), [&](const auto& e) { return e.first == j; })) continue;
      const int m = chain ? aw : aw * g * uni(1, 2);
      c.push_back({j, uni(0, 1) ? m : -m});
    }
    if (c.size() < 2) c.push_back({ints[0], static_cast<double>(aw * g)});
    const double rhs = aw * uni(-3, 12);
    row(rhs, rhs, c);
    der.push_back(w);
  }
  if (uni(0, 1)) {  // a one-of group whose value is a derived column
    const Index w = der[uni(0, static_cast<int>(der.size()) - 1)];
    const int K = uni(3, 12), k0 = uni(-2, 2);
    std::vector<std::pair<Index, double>> one, val{{w, -1.0}};
    for (int k = 0; k <= K; ++k) {
      const Index x = b.add_col("x" + std::to_string(k), uni(-4, 4), 0.0, 1.0, VarType::Binary);
      one.push_back({x, 1.0});
      if (k0 + k != 0) val.push_back({x, static_cast<double>(k0 + k)});
    }
    row(1.0, uni(0, 3) == 0 ? kInf : 1.0, one);
    row(0.0, 0.0, val);
  }
  Index y = -1;
  if (uni(0, 2) == 0) y = b.add_col("y", uni(-2, 2), 0.0, uni(1, 9), VarType::Continuous);
  std::vector<Index> all = ints;
  all.insert(all.end(), der.begin(), der.end());
  for (int t = uni(1, 3); t > 0; --t) {  // side rows
    std::vector<std::pair<Index, double>> c;
    for (Index j : all) {
      if (uni(0, 2) == 0) c.push_back({j, static_cast<double>(uni(1, 3) * (uni(0, 1) ? 1 : -1))});
    }
    if (y >= 0 && uni(0, 1)) c.push_back({y, uni(0, 1) ? 1.0 : -1.5});
    if (c.empty()) continue;
    const int kind = uni(0, 2);
    if (kind == 0) row(-kInf, uni(-5, 30), c);
    else if (kind == 1) row(uni(-30, 5), kInf, c);
    else row(uni(-10, 0), uni(0, 25), c);
  }
  return b.build();
}

TEST(presolve_random_divisor_milps_match_no_presolve) {
  std::mt19937 rng(fuzz_seed(86420u));
  const int iters = fuzz_iters(1500);
  int optimal = 0;
  PresolveOptions alone = only(true, true, false, false, false);
  for (int it = 0; it < iters; ++it) {
    optimal += compare_with_presolve(random_divisor_model(rng), it, -1, it % 3 == 0 ? &alone : nullptr) == Status::Optimal;
  }
  const long long rescaled = g_stats.int_divisors;
  std::printf("  divisor models: %d optimal\n", optimal);
  print_coverage("divisor");
  CHECK(optimal > iters / 5);
  CHECK(rescaled > iters / 2);
}

TEST(presolve_probing_lifts_big_m) {
  // y <= 100 x where x = 1 forces w = 1 and with it y <= 5 (y + 10 w <= 15): lifted to y <= 5 x (with x = 0,
  // y = 0 already). Liftings off: the coefficient stays.
  for (bool lift : {true, false}) {
    Builder b;
    const Index x = b.col(1.0, 0.0, 1.0, true);
    const Index w = b.col(1.0, 0.0, 1.0, true);
    const Index y = b.col(-1.0, 0.0, 100.0);
    const Index z = b.col(-1.0, 0.0, 1.0, true);
    b.row(-kInf, 0.0, {{y, 1.0}, {x, -100.0}});
    b.row(-kInf, 15.0, {{y, 1.0}, {w, 10.0}, {z, 1.0}});
    b.row(-kInf, 0.0, {{x, 1.0}, {w, -1.0}});
    PresolveOptions o = only_probing();
    o.probing_lift = lift;
    Presolver pre;
    REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
    const MipProblem& q = pre.reduced();
    const Index rx = reduced_index(pre, x), ry = reduced_index(pre, y);
    REQUIRE(rx >= 0 && ry >= 0);
    // The row of exactly y and x: its coefficient ratio.
    const SparseMatrix R = q.A.transpose();
    double ratio = 0.0;
    for (Index i = 0; i < q.num_rows(); ++i) {
      double ax = 0.0, ay = 0.0;
      for (Index k = R.begin(i); k < R.end(i); ++k) {
        if (R.index[k] == rx) ax = R.value[k];
        if (R.index[k] == ry) ay = R.value[k];
      }
      if (ax != 0.0 && ay != 0.0 && R.end(i) - R.begin(i) == 2) ratio = ax / ay;
    }
    // 1e-7: the probe's bound on y is 5 plus the propagation's outward slack (about 1e-8), and the lifting does not
    // round past the probe's bound (presolve_probing_lift_stays_within_probe_bound).
    CHECK_NEAR(ratio, lift ? -5.0 : -100.0, 1e-7);
    CHECK_EQ(pre.stats().probing_lifts > 0, lift);
  }
}

TEST(presolve_probing_lift_stays_within_probe_bound) {
  // A lifting may round its coefficient to an integer within 1e-8 relative, but only up to the slack the probe's
  // bounds show (b - act), never past it. At |delta| ~ 1.6e7 rounding up strengthened the lifted row "big" by 0.092
  // against a safety margin of 0.0048: b = 1 became infeasible and the optimum b = v = 1 (134.42) became w = 1
  // (239.66). Default settings, since v0.6.0; seed 20261204, case 900 of the directed test below.
  const Model m = read_mps_string(
      "NAME\n"
      "ROWS\n"
      " N  OBJ\n"
      " E  link\n"
      " L  big\n"
      " G  cover\n"
      "COLUMNS\n"
      "    z  link  0.32314959583953196\n"
      "    z  big  78.2458358947385\n"
      "    MARKER0  'MARKER'  'INTORG'\n"
      "    v  OBJ  21.04161494444559\n"
      "    v  link  263679.63644779957\n"
      "    b  OBJ  113.3832856813563\n"
      "    b  big  47921041.87061601\n"
      "    b  cover  1\n"
      "    w  OBJ  239.66463991878575\n"
      "    w  cover  1\n"
      "    MARKER1  'MARKER'  'INTEND'\n"
      "RHS\n"
      "    RHS  link  118.4548196628623\n"
      "    RHS  big  45004.13359949924\n"
      "    RHS  cover  1\n"
      "BOUNDS\n"
      " LO BND  z  -815601.1524744498\n"
      " UP BND  z  366.57813402470174\n"
      " BV BND  v\n"
      " BV BND  b\n"
      " BV BND  w\n"
      "ENDATA\n");
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  const SolveResult res = solve(m, params);
  CHECK(res.status == Status::Optimal);
  CHECK_NEAR(res.objective, 134.4249006, 1e-6);
  for (int it = 0; it < 4; ++it) CHECK(compare_with_presolve(m, it) == Status::Optimal);
}

namespace {

// Random MILPs with the structures liftings work on: knapsacks and set packing over binaries, big-M rows of
// continuous and general integer columns, implications and partitioning rows.
Model random_lifting_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  std::vector<Index> bin, oth;
  for (int j = uni(4, 12); j > 0; --j) bin.push_back(b.add_col("b" + std::to_string(j), uni(-6, 4), 0, 1, VarType::Binary));
  for (int j = uni(1, 4); j > 0; --j) {
    const bool integer = uni(0, 1);
    oth.push_back(b.add_col("o" + std::to_string(j), uni(-4, 1), 0, uni(2, 20), integer ? VarType::Integer : VarType::Continuous));
  }
  auto pick = [&](const std::vector<Index>& v) { return v[uni(0, static_cast<int>(v.size()) - 1)]; };
  int r = 0;
  auto row = [&](double lo, double hi, const std::vector<std::pair<Index, double>>& c) {
    const Index i = b.add_row("r" + std::to_string(r++), lo, hi);
    std::vector<Index> seen;
    for (const auto& [j, v] : c) {
      if (std::find(seen.begin(), seen.end(), j) != seen.end()) continue;
      seen.push_back(j);
      b.add_coef(i, j, v);
    }
  };
  for (int i = uni(3, 10); i > 0; --i) {
    const int kind = uni(0, 4);
    std::vector<std::pair<Index, double>> c;
    if (kind == 0) {
      for (int k = uni(2, 5); k > 0; --k) c.push_back({pick(bin), 1.0});
      row(uni(0, 3) ? -kInf : 1.0, 1.0, c);
    } else if (kind == 1) {
      double tot = 0.0;
      for (int k = uni(2, 6); k > 0; --k) {
        const double a = uni(1, 9) * (uni(0, 4) ? 1.0 : 0.5);
        c.push_back({uni(0, 3) ? pick(bin) : pick(oth), a});
        tot += a;
      }
      row(-kInf, std::floor(tot * uni(3, 7) / 10.0), c);
    } else if (kind == 2) {
      row(-kInf, 0.0, {{pick(oth), 1.0}, {pick(bin), -static_cast<double>(uni(5, 50))}});
    } else if (kind == 3) {
      const bool imp = uni(0, 1);
      row(-kInf, imp ? 0.0 : 1.0, {{pick(bin), 1.0}, {pick(bin), imp ? -1.0 : 1.0}});
    } else {
      for (int k = uni(2, 4); k > 0; --k) c.push_back({pick(oth), static_cast<double>(uni(1, 3))});
      c.push_back({pick(bin), static_cast<double>(uni(1, 8))});
      row(-kInf, uni(4, 15), c);
    }
  }
  if (uni(0, 1)) b.model().sense = ObjSense::Maximize;
  return b.build();
}

}  // namespace

TEST(presolve_random_lifting_milps_match_no_presolve) {
  std::mt19937 rng(fuzz_seed(31337u));
  const int iters = fuzz_iters(1000);
  int optimal = 0;
  for (int it = 0; it < iters; ++it) optimal += compare_with_presolve(random_lifting_model(rng), it) == Status::Optimal;
  std::printf("  lifting models: %d optimal\n", optimal);
  const long long lifts = g_stats.probing_lifts;
  print_coverage("lifting");
  CHECK(optimal > iters / 2);
  CHECK(lifts > iters / 10);
}

namespace {

// Covering models for the opt-in coefficient steps (MILP_PRESOLVE_CLIQUE_COEF, _NESTED_COEF, _CONT_ROUND): binaries
// and integers in [0, 2], set-packing rows, covering rows y + sum a x >= b with a bounded continuous y, covering
// rows inside them (sum_S w x >= d), pairs z <= x1 + x2, x1 + x2 <= 3 z beside a set-packing row of x1 and x2, and
// rows y + g sum x >= g with y below g.
Model random_covering_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  std::vector<Index> x, y;
  for (int j = uni(6, 13); j > 0; --j) {
    const bool gen = uni(0, 5) == 0;
    x.push_back(b.add_col("x" + std::to_string(j), uni(1, 9), 0, gen ? 2 : 1, gen ? VarType::Integer : VarType::Binary));
  }
  for (int j = uni(1, 3); j > 0; --j) y.push_back(b.add_col("y" + std::to_string(j), uni(1, 4), 0, uni(1, 30), VarType::Continuous));
  auto pick = [&](const std::vector<Index>& v) { return v[uni(0, static_cast<int>(v.size()) - 1)]; };
  int r = 0;
  auto row = [&](double lo, double hi, const std::vector<std::pair<Index, double>>& c) {
    const Index i = b.add_row("r" + std::to_string(r++), lo, hi);
    std::vector<Index> seen;
    for (const auto& [j, v] : c) {
      if (std::find(seen.begin(), seen.end(), j) != seen.end()) continue;
      seen.push_back(j);
      b.add_coef(i, j, v);
    }
  };
  for (int i = uni(3, 8); i > 0; --i) {
    const int kind = uni(0, 9);
    std::vector<std::pair<Index, double>> c;
    if (kind >= 8) {  // sum_S x <= n z beside a capacity row over S (the bound on a row's positive part)
      std::vector<Index> sup;
      for (int k = uni(3, 8); k > 0; --k) {
        const Index j = pick(x);
        if (std::find(sup.begin(), sup.end(), j) == sup.end()) sup.push_back(j);
      }
      const Index z = pick(x);
      if (std::find(sup.begin(), sup.end(), z) != sup.end() || sup.size() < 2) continue;
      const bool weighted = uni(0, 2) == 0;
      double tot = 0.0;
      for (Index j : sup) {
        const double a = weighted ? uni(1, 9) : 1.0;
        c.push_back({j, a});
        tot += a;
      }
      c.push_back({z, -tot});
      if (uni(0, 3) == 0) c.push_back({pick(y), 1.0});
      row(-kInf, 0.0, c);
      // The capacity row: over S and sometimes a few more columns, the side a number or a multiple of z, written
      // as <= or as >=, sometimes as an equation with a continuous load.
      std::vector<std::pair<Index, double>> cap;
      double wtot = 0.0;
      for (Index j : sup) {
        if (uni(0, 5) == 0) continue;
        const double w = uni(1, 12);
        cap.push_back({j, w});
        wtot += w;
      }
      for (int k = uni(0, 2); k > 0; --k) cap.push_back({pick(x), static_cast<double>(uni(1, 6))});
      const double side = std::max(1.0, std::floor(wtot * uni(2, 8) / 10.0));
      const int form = uni(0, 4);
      if (form == 0) {
        row(-kInf, side, cap);
      } else if (form == 1) {
        for (auto& e : cap) e.second = -e.second;
        row(-side, kInf, cap);
      } else if (form == 2) {
        cap.push_back({z, -side});
        row(-kInf, 0.0, cap);
      } else if (form == 3) {
        cap.push_back({pick(y), -1.0});  // the load: a continuous column with an upper bound
        row(0.0, 0.0, cap);
      } else {
        row(std::floor(side / 2.0), side, cap);
      }
    } else if (kind >= 6) {  // a covering or knapsack row over binaries with few coefficient values (the rounding step)
      const int nv = uni(2, 5);
      std::vector<double> vals;
      const int g = uni(1, 4);
      for (int k = 0; k < nv; ++k) vals.push_back(g * uni(1, 4) + (uni(0, 2) ? 0 : uni(0, g)));
      double tot = 0.0;
      for (int k = uni(3, 9); k > 0; --k) {
        const Index j = pick(x);
        const double a = vals[uni(0, nv - 1)];
        bool dup = false;
        for (const auto& e : c) dup = dup || e.first == j;
        if (dup) continue;
        c.push_back({j, a});
        tot += a;
      }
      const double side = std::max(1.0, std::floor(tot * uni(2, 8) / 10.0));
      const int form = uni(0, 3);
      if (form == 0) {
        row(side, kInf, c);
      } else if (form == 1) {
        for (auto& e : c) e.second = -e.second;
        row(-kInf, -side, c);
      } else if (form == 2) {
        row(-kInf, side, c);  // knapsack
      } else {
        for (auto& e : c) e.second = -e.second;
        row(-side, kInf, c);  // knapsack written as >=
      }
    } else if (kind == 0) {  // set packing
      for (int k = uni(2, 5); k > 0; --k) c.push_back({pick(x), 1.0});
      row(-kInf, 1.0, c);
    } else if (kind <= 2) {  // a covering row and one or two rows inside it
      std::vector<Index> sup;
      for (int k = uni(3, 8); k > 0; --k) {
        const Index j = pick(x);
        if (std::find(sup.begin(), sup.end(), j) == sup.end()) sup.push_back(j);
      }
      const double a1 = uni(2, 30), a2 = uni(0, 1) ? a1 : a1 + uni(1, 12);
      double tot = 0.0;
      for (Index j : sup) {
        const double a = uni(0, 1) ? a1 : a2;
        c.push_back({j, a});
        tot += a;
      }
      if (uni(0, 2)) c.push_back({pick(y), 1.0});
      const bool le = uni(0, 5) == 0;  // sometimes the same row written as <=
      const double side = std::floor(tot * uni(2, 8) / 10.0);
      if (le) {
        for (auto& e : c) e.second = -e.second;
        row(-kInf, -side, c);
      } else {
        row(side, kInf, c);
      }
      for (int q = uni(1, 2); q > 0; --q) {
        std::vector<std::pair<Index, double>> in;
        for (Index j : sup) {
          if (uni(0, 3)) in.push_back({j, static_cast<double>(uni(0, 3) ? 1 : 2)});
        }
        if (in.size() < 2) continue;
        const double d = uni(1, 3);
        const int form = uni(0, 5);
        if (form == 0) {
          for (auto& e : in) e.second = -e.second;
          row(-kInf, -d, in);
        } else if (form == 1) {
          row(d, d + uni(0, 2), in);
        } else {
          row(d, kInf, in);
        }
      }
    } else if (kind == 3) {  // z <= x1 + x2, x1 + x2 <= 3 z, with a set-packing row of x1 and x2
      const Index z = pick(x), x1 = pick(x), x2 = pick(x);
      if (z == x1 || z == x2 || x1 == x2) continue;
      row(-kInf, 0.0, {{z, 1.0}, {x1, -1.0}, {x2, -1.0}});
      row(-kInf, 0.0, {{x1, 1.0}, {x2, 1.0}, {z, -static_cast<double>(uni(2, 4))}});
      c = {{x1, 1.0}, {x2, 1.0}};
      for (int k = uni(0, 2); k > 0; --k) c.push_back({pick(x), 1.0});
      if (uni(0, 3)) row(-kInf, 1.0, c);
    } else if (kind == 4) {  // y + g sum x >= g
      const double g = uni(2, 40);
      for (int k = uni(2, 5); k > 0; --k) c.push_back({pick(x), g});
      c.push_back({pick(y), static_cast<double>(uni(1, 2))});
      row(g * uni(1, 2), kInf, c);
    } else {  // a knapsack
      double tot = 0.0;
      for (int k = uni(2, 6); k > 0; --k) {
        const double a = uni(1, 9);
        c.push_back({pick(x), a});
        tot += a;
      }
      row(-kInf, std::floor(tot * uni(4, 8) / 10.0), c);
    }
  }
  if (uni(0, 3) == 0) b.model().sense = ObjSense::Maximize;
  return b.build();
}

void set_presolve_env(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

}  // namespace

namespace {

// Time-window models with non-integer data (the shape of drayage-*): continuous times t_i in [e_i, l_i], arc
// binaries with big-M precedence rows t_j - t_i - M b >= d - M, covering rows over the arcs, costs on the arcs and
// none (or little) on the times. Bounds and row sides that agree to rounding error only come out of the
// propagation and the coefficient steps here.
Model random_timewindow_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  const int n = uni(3, 5);
  std::vector<Index> t;
  std::vector<double> e, l;
  for (int i = 0; i < n; ++i) {
    e.push_back(1000.0 * uni(1, 15) + (uni(0, 2) ? 0.0 : 947.0));
    l.push_back(e.back() + 1000.0 * uni(2, 8));
    t.push_back(b.add_col("t" + std::to_string(i), uni(0, 3) ? 0.0 : 0.001 * uni(1, 5), e.back(), uni(0, 4) ? l.back() : kInf));
  }
  int r = 0;
  std::vector<std::vector<Index>> out(n), in(n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (i == j || uni(0, 2) == 0) continue;
      const Index a = b.add_col("b" + std::to_string(i) + "_" + std::to_string(j), 10.0 * uni(1, 30) + 0.37 * uni(0, 9), 0.0, 1.0, VarType::Binary);
      out[i].push_back(a), in[j].push_back(a);
      // No ties and no near-ties: with a coefficient of 60000 a binary at 6e-7 (inside the integrality
      // tolerance) gives 0.04 of slack, and the solve without presolve then takes an arc that the true model
      // forbids (seen with margins of 0 and of 0.01). The windows are multiples of 1000 (some + 947) and the
      // offsets below keep every margin at least 3.5 away from 0.
      const double big = 60000.0, d = 1000.0 * uni(1, 6) + 13.0291900635 * uni(0, 3) + 3.5;
      const Index row = b.add_row("p" + std::to_string(r++), d - big, kInf);
      b.add_coef(row, t[j], 1.0), b.add_coef(row, t[i], -1.0), b.add_coef(row, a, -big);
      if (uni(0, 3) == 0) {  // a second binary in the row, as in drayage (a vehicle type)
        const Index v = b.add_col("v" + std::to_string(r), 5.0 * uni(0, 9), 0.0, 1.0, VarType::Binary);
        b.add_coef(row, v, 13013.0 + 0.5 * uni(0, 3));
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    if (!out[i].empty() && uni(0, 2)) {
      const Index row = b.add_row("o" + std::to_string(r++), 1.0, uni(0, 1) ? 1.0 : kInf);
      for (Index a : out[i]) b.add_coef(row, a, 1.0);
    }
    if (!in[i].empty() && uni(0, 2) == 0) {
      const Index row = b.add_row("i" + std::to_string(r++), -kInf, 1.0);
      for (Index a : in[i]) b.add_coef(row, a, 1.0);
    }
  }
  b.model().sense = ObjSense::Minimize;
  return b.build();
}

}  // namespace

// The dual-equation step on time-window models with non-integer data, on in half of the cases.
TEST(presolve_random_timewindow_milps_match_no_presolve) {
  const char* v = std::getenv("MILP_PRESOLVE_DUAL_EQ");
  const std::string saved = v ? v : "";
  const bool had = v != nullptr;
  std::mt19937 rng(fuzz_seed(77123u));
  const int iters = fuzz_iters(2000);
  int optimal = 0;
  const long long d0 = g_stats.dual_eq;
  // Times of the order 1e4, coefficients 6e4: rows of magnitude sum |a_ij x_j| ~ 1e5. Presolve's reduced model is
  // a relaxation by margins relative to that magnitude: a probing lift keeps a safety margin of 1e-10 of the row's
  // magnitude, and a substitution that leaves such a margin as a near-cancelled coefficient drops it and relaxes
  // the row by its effect (presolve.cpp, substitute()). Seed 24240001, case 6978: a lift of b0_2 into row p2 with
  // a coefficient 5.2e-6 below b0_4's, b0_2 = 1 - b0_3 - b0_4 substituted, the remainder on b0_4 dropped: the
  // postsolved point violates p2 by 1.04e-5, 1.2e-10 of its magnitude 8.5e4 (the reduced solution is exact). On
  // four seeds of 12000 cases the largest such ratio was 1.2e-10, the others 1.6e-11 to 6.6e-11: 5e-10 is four
  // times that, about twice the lift's margin applied twice.
  g_viol_rel = 5e-10;
  for (int it = 0; it < iters; ++it) {
    set_presolve_env("MILP_PRESOLVE_DUAL_EQ", it % 2 == 0 ? "1" : nullptr);
    optimal += compare_with_presolve(random_timewindow_model(rng), it) == Status::Optimal;
  }
  g_viol_rel = 0.0;
  set_presolve_env("MILP_PRESOLVE_DUAL_EQ", had ? saved.c_str() : nullptr);
  std::printf("  time-window models: %d optimal; rows made equations by the dual step %lld\n", optimal, g_stats.dual_eq - d0);
  CHECK(optimal > iters / 3);
  CHECK(g_stats.dual_eq - d0 > iters / 20);
}

namespace {

// The shape of T-0101 (probing's equivalences): a continuous column z tied to a binary v by a row "link"
// (z + K v = R; or >= R, which MILP_PRESOLVE_DUAL_EQ makes an equation as z's cost pushes on it; or longer:
// z + K1 v + G q = R with q = Q v by two rows), a big-M row z + Kb b <= T that allows b = 1 only with v = 1, and a
// covering row b + w >= 1. Probing v pins z to R and to c = R - K, known to within the propagation's slack (1e-11
// of the row's magnitude): at |z| ~ 1e6 and above that is no longer negligible next to K. z's bound on c's side is
// c, or up to 1e-4 (relative or absolute) beyond it; z and the rows may be negated or scaled. Magnitudes B
// log-uniform in 1e2..1e9, K in 1e1..1e6, non-integer data. exact: the same draws (the other cases of a seed stay
// as they were), then integral data, no offsets or scales, the longer link (a doubleton is aggregated before
// probing) and z integer: probing pins z to a point in both probes (l == u), the path that still gives
// equivalences (a continuous z never does here: the propagation's slack keeps its domain wider than a point).
Model random_probe_equiv_model(std::mt19937& rng, bool exact = false) {
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  auto logu = [&](double lo, double hi) { return std::exp(std::log(lo) + unit(rng) * (std::log(hi) - std::log(lo))); };
  auto ex = [&](double x) { return exact ? std::round(x) : x; };
  const double B = ex(logu(1e2, 1e9) * (uni(0, 3) == 0 ? -1.0 : 1.0));
  const double K = ex(logu(1e1, 1e6));
  const double R = ex(B + 10.0 * unit(rng) - 5.0);
  const double c = R - K;  // z at v = 1
  double off = 0.0;        // z's bound below c
  switch (uni(0, 3)) {
    case 1: off = logu(1e-12, 1e-4) * std::abs(c); break;
    case 2: off = logu(1e-9, 1e-4); break;
    case 3: off = logu(1e-12, 1e-4) * std::abs(c) + logu(1e-9, 1e-4); break;
    default: break;
  }
  auto scale = [&] {
    const double f = uni(0, 1) ? 1.0 : logu(1e-2, 1e2);
    return exact ? 1.0 : f;
  };
  int kind = uni(0, 2);  // link: 0: equation, 1: >= (an equation by the dual step), 2: longer (q = Q v)
  if (exact) kind = 2;
  double sl = scale();
  // z = c exactly at v = 1 only for the plain doubleton: else the row's own rounding may put it an ulp below c,
  // outside the bound, and the answer depends on the tolerances (seed 10, case 2580).
  if (off == 0.0 && (kind == 2 || sl != 1.0)) off = 1e-14 * (std::abs(R) + K);
  if (exact) off = 0.0;
  const double zlb = c - off;
  double zub = uni(0, 3) == 0 ? R + logu(1e-9, 1e-4) * (1.0 + std::abs(R)) : R + logu(1e-1, 1e4);
  if (exact) zub = std::ceil(zub);
  const double s = uni(0, 1) ? -1.0 : 1.0;  // z or -z in the model
  ModelBuilder b;
  const double cb = 100.0 + 50.0 * unit(rng), cv = 10.0 + 50.0 * unit(rng);
  const double cw = uni(0, 3) == 0 ? cb + cv - 5.0 - 50.0 * unit(rng) : cb + cv + 10.0 + 100.0 * unit(rng);
  const double cz = uni(0, 2) == 0 ? 0.0 : 100.0 * unit(rng) / std::max(1.0, std::abs(B));  // pushes z down
  const VarType zt = exact ? VarType::Integer : VarType::Continuous;
  const Index z = b.add_col("z", s * cz, s > 0 ? zlb : -zub, s > 0 ? zub : -zlb, zt);
  const Index v = b.add_col("v", cv, 0.0, 1.0, VarType::Binary);
  const Index bb = b.add_col("b", cb, 0.0, 1.0, VarType::Binary);
  const Index w = b.add_col("w", cw, 0.0, 1.0, VarType::Binary);
  const Index link = b.add_row("link", sl * R, kind == 1 ? kInf : sl * R);
  b.add_coef(link, z, sl * s);
  if (kind == 2) {
    const double G = exact ? std::max(1.0, std::round(logu(1e-1, 1e1))) : logu(1e-1, 1e1);
    const double Q = ex(K * (0.1 + 0.8 * unit(rng)) / G);
    const Index q = b.add_col("q", 0.0, 0.0, Q);
    b.add_coef(link, v, sl * (K - G * Q)), b.add_coef(link, q, sl * G);
    Index r = b.add_row("qup", -kInf, 0.0);  // q <= Q v
    b.add_coef(r, q, 1.0), b.add_coef(r, v, -Q);
    r = b.add_row("qlo", 0.0, kInf);  // q >= Q v
    b.add_coef(r, q, 1.0), b.add_coef(r, v, -Q);
  } else {
    b.add_coef(link, v, sl * K);
  }
  // big: z + Kb b <= T, T = R + m; b = 1 needs z <= T - Kb in [c, R): v = 1 (a few cases: b = 1 never)
  const double m = logu(1e-1, 1e3);
  const double Kb = uni(0, 7) == 0 ? m + K * (1.0 + logu(1e-3, 1.0)) : m + K * (0.05 + 0.949 * unit(rng));
  sl = scale();
  const Index big = b.add_row("big", -kInf, sl * (R + m));
  b.add_coef(big, z, sl * s), b.add_coef(big, bb, sl * Kb);
  const Index cover = b.add_row("cover", 1.0, kInf);
  b.add_coef(cover, bb, 1.0), b.add_coef(cover, w, 1.0);
  b.model().sense = ObjSense::Minimize;
  return b.build();
}

}  // namespace

// Probing on the shape above, MILP_PRESOLVE_DUAL_EQ on in half of the cases. Wrong answers it found (T-0101, all
// with default settings): equivalences taken from probe domains that were not a single point (the domain's width
// landed on the coefficient of v, on a row's side, or on rows with small entries), a lifting rounded up past the
// probe's bound, an implied integer accepted at 0.16 from an integer. A continuous column now gives an equivalence
// only on an exact point, which propagation with its slack never yields here; one case in four (exact data, z
// integer) keeps the equivalences reached, about 1.5 per 100 cases, and the test counts them so that their path
// cannot lose its coverage silently. Violations allowed in the postsolved point: as for the time-window models
// (rows 5e-10 of their magnitude), and 1e-10 of the model's largest bound (the propagation's and the liftings'
// margins at |z| up to 1e9: bounds were seen 4e-13 relative out).
TEST(presolve_random_probing_equivalence_milps_match_no_presolve) {
  const char* v = std::getenv("MILP_PRESOLVE_DUAL_EQ");
  const std::string saved = v ? v : "";
  const bool had = v != nullptr;
  std::mt19937 rng(fuzz_seed(20261204u));
  const int iters = fuzz_iters(2000);
  int optimal = 0;
  const long long e0 = g_stats.probing_equivs, l0 = g_stats.probing_lifts;
  g_viol_rel = 5e-10;
  for (int it = 0; it < iters; ++it) {
    set_presolve_env("MILP_PRESOLVE_DUAL_EQ", it % 2 == 0 ? "1" : nullptr);
    const Model m = random_probe_equiv_model(rng, it % 4 == 2);
    double big = 0.0;
    for (Index j = 0; j < m.num_cols(); ++j) {
      for (double b : {m.col_lb[j], m.col_ub[j]}) {
        if (std::isfinite(b)) big = std::max(big, std::abs(b));
      }
    }
    g_viol_tol = 1e-6 + 1e-10 * big;
    optimal += compare_with_presolve(m, it) == Status::Optimal;
  }
  g_viol_tol = 1e-6;
  g_viol_rel = 0.0;
  set_presolve_env("MILP_PRESOLVE_DUAL_EQ", had ? saved.c_str() : nullptr);
  const long long equivs = g_stats.probing_equivs - e0, lifts = g_stats.probing_lifts - l0;
  std::printf("  probing-equivalence models: %d optimal, %lld equivalences, %lld lifted rows\n", optimal, equivs, lifts);
  print_coverage("probing-equivalence");
  CHECK(optimal > iters / 2);
  CHECK(lifts > iters / 20);
  CHECK(equivs >= iters / 200);
}

// MILP_PRESOLVE_DUAL_EQ: a lower bound that the tight row reaches only to rounding error (drayage-100-23:
// t >= 12947 beside t - 4848.97080995 b >= 12946.9999969) must not turn into b = 1.
TEST(presolve_dual_equation_bound_to_rounding_error) {
  for (int on = 0; on < 2; ++on) {
    set_presolve_env("MILP_PRESOLVE_DUAL_EQ", on ? "1" : nullptr);
    ModelBuilder b;
    const Index t = b.add_col("t", 0.0, 12947.0, 17796.0);
    const Index y = b.add_col("y", 0.0, 0.0, 1.0, VarType::Binary);
    const Index z = b.add_col("z", 3.0, 0.0, 1.0, VarType::Binary);
    const Index w = b.add_col("w", 1.0, 0.0, 30000.0);
    Index r = b.add_row("lock", 12946.9999969, kInf);
    b.add_coef(r, t, 1.0), b.add_coef(r, y, -4848.97080995);
    r = b.add_row("up1", -13000.0, kInf);  // w - t >= -13000: t <= w + 13000
    b.add_coef(r, w, 1.0), b.add_coef(r, t, -1.0);
    r = b.add_row("link", 0.0, kInf);  // y <= z
    b.add_coef(r, z, 1.0), b.add_coef(r, y, -1.0);
    r = b.add_row("need", 1.0, kInf);  // w >= 1
    b.add_coef(r, w, 1.0);
    b.model().sense = ObjSense::Minimize;
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    const SolveResult res = solve(b.build(), params);
    CHECK(res.status == Status::Optimal);
    CHECK_NEAR(res.objective, 1.0, 1e-6);  // y = z = 0, w = 1, t = 12947
  }
  set_presolve_env("MILP_PRESOLVE_DUAL_EQ", nullptr);
}

// The opt-in coefficient steps keep the optimum on covering models, each alone and all together.
TEST(presolve_random_covering_milps_match_no_presolve) {
  const char* names[4] = {"MILP_PRESOLVE_CLIQUE_COEF", "MILP_PRESOLVE_NESTED_COEF", "MILP_PRESOLVE_CONT_ROUND", "MILP_PRESOLVE_COVER_ROUND"};
  std::mt19937 rng(fuzz_seed(20261125u));
  const int iters = fuzz_iters(3000);
  int optimal = 0;
  const long long c0 = g_stats.clique_coef, n0 = g_stats.nested_coef, r0 = g_stats.nested_rows, q0 = g_stats.cont_round;
  const long long l0 = g_stats.nested_late;
  const long long v0 = g_stats.cover_round;
  std::string saved[4];  // a long fuzz may run with the switches set for all tests: put them back at the end
  bool had[4];
  for (int k = 0; k < 4; ++k) {
    const char* v = std::getenv(names[k]);
    had[k] = v != nullptr;
    if (v) saved[k] = v;
  }
  for (int it = 0; it < iters; ++it) {
    const int mode = it % 5;  // 0..3: one step, 4: all
    // The nested step: both of its modes (3), or one of them where it runs alone.
    for (int k = 0; k < 4; ++k) {
      set_presolve_env(names[k], mode == 4 || mode == k ? (k == 1 ? (mode == 4 ? "3" : (it % 3 == 0 ? "1" : it % 3 == 1 ? "2" : "3")) : "1") : nullptr);
    }
    optimal += compare_with_presolve(random_covering_model(rng), it) == Status::Optimal;
  }
  for (int k = 0; k < 4; ++k) set_presolve_env(names[k], had[k] ? saved[k].c_str() : nullptr);
  std::printf("  covering models: %d optimal; coefficients by set-packing rows %lld, by rows inside %lld (rows removed %lld, "
              "%lld of them after the loop), rows rounded %lld, covering rows with smaller coefficients %lld\n", optimal,
              g_stats.clique_coef - c0, g_stats.nested_coef - n0, g_stats.nested_rows - r0, g_stats.nested_late - l0,
              g_stats.cont_round - q0, g_stats.cover_round - v0);
  CHECK(optimal > iters / 2);
  CHECK(g_stats.clique_coef - c0 > iters / 100);
  CHECK(g_stats.nested_coef - n0 > iters / 100);
  CHECK(g_stats.nested_late - l0 > 0);  // the deferred removal (bit 4, flipped by compare_with_presolve) is reached
  CHECK(g_stats.cont_round - q0 > iters / 100);
  CHECK(g_stats.cover_round - v0 > iters / 100);
}

TEST(presolve_sparsify_cancels_entries) {
  // 2 y1 + 3 y2 + 5 y3 = 10 (general integers: not substituted, 3 / 2 is fractional) taken from
  // 2 y1 + 3 y2 + 5 y3 + 2 y4 <= 12 leaves 2 y4 <= 2: y4 <= 1, fixed there by its cost. Off: y4 <= 6.
  for (bool on : {true, false}) {
    Builder b;
    const Index y1 = b.col(1.0, 0.0, 10.0, true), y2 = b.col(1.0, 0.0, 10.0, true), y3 = b.col(1.0, 0.0, 10.0, true);
    const Index y4 = b.col(-1.0, 0.0, 10.0, true);
    b.row(10.0, 10.0, {{y1, 2.0}, {y2, 3.0}, {y3, 5.0}});
    b.row(-kInf, 12.0, {{y1, 2.0}, {y2, 3.0}, {y3, 5.0}, {y4, 2.0}});
    PresolveOptions o;
    o.sparsify = on;
    Presolver pre;
    REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
    CHECK_EQ(pre.stats().sparsify_rows, on ? 1LL : 0LL);
    const Index r4 = reduced_index(pre, y4);
    if (on) {
      CHECK(r4 < 0);
      CHECK_EQ(pre.postsolve(pre.reduced().col_lb)[y4], 1.0);
    } else {
      REQUIRE(r4 >= 0);
      CHECK_EQ(pre.reduced().col_ub[r4], 6.0);
    }
  }
}

TEST(presolve_sparsify_keeps_structure) {
  // Only sparsify (and the basic row / column passes).
  PresolveOptions o = only(false, false, false, false, false);
  o.clique_extension = false;
  o.sparsify = true;
  {
    // The set partitioning equation x1 + x2 + x3 = 1 is not used: x1 + x2 + x4 <= 1 would become x4 - x3 <= 0.
    Builder b;
    const Index x1 = b.col(-1.0, 0.0, 1.0, true), x2 = b.col(-1.0, 0.0, 1.0, true), x3 = b.col(-1.0, 0.0, 1.0, true);
    const Index x4 = b.col(-1.0, 0.0, 1.0, true), z = b.col(1.0, 0.0, 5.0);
    b.row(1.0, 1.0, {{x1, 1.0}, {x2, 1.0}, {x3, 1.0}});
    b.row(-kInf, 1.0, {{x1, 1.0}, {x2, 1.0}, {x4, 1.0}});
    b.row(-kInf, 4.0, {{x1, 2.0}, {x2, 2.0}, {x4, 1.0}, {z, 1.0}});
    Presolver pre;
    REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
    CHECK_EQ(pre.stats().sparsify_rows, 0LL);
  }
  {
    // A set packing row is kept: x1 + x2 + x3 - y + w = 1 (no partitioning row) would turn x1 + x2 + x3 <= 1 into
    // y - w <= 0 and lose the clique. The mixed row 3 x1 + 3 x2 + 3 x3 + z <= 7 becomes 3 y - 3 w + z <= 4.
    Builder b;
    const Index x1 = b.col(-1.0, 0.0, 1.0, true), x2 = b.col(-1.0, 0.0, 1.0, true), x3 = b.col(-1.0, 0.0, 1.0, true);
    const Index y = b.col(1.0, 0.0, 1.0, true), w = b.col(1.0, 0.0, 1.0, true), z = b.col(-1.0, 0.0, 5.0);
    b.row(1.0, 1.0, {{x1, 1.0}, {x2, 1.0}, {x3, 1.0}, {y, -1.0}, {w, 1.0}});
    b.row(-kInf, 1.0, {{x1, 1.0}, {x2, 1.0}, {x3, 1.0}});
    b.row(-kInf, 7.0, {{x1, 3.0}, {x2, 3.0}, {x3, 3.0}, {z, 1.0}});
    Presolver pre;
    REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
    CHECK_EQ(pre.stats().sparsify_rows, 1LL);
    CHECK_EQ(pre.stats().sparsify_removed, 1LL);
    CHECK_EQ(pre.reduced().A.nnz(), 11);
  }
  {
    // A row of integer columns with integral coefficients stays integral: 0.5 y1 + 0.5 y2 + 0.25 y3 = 1 is not added
    // to y1 + y2 + y4 <= 3 (lambda = -2 gives -0.5 y3), but it is to y1 + y2 + z <= 3 (z continuous): -0.5 y3 + z <= 1.
    Builder b;
    const Index y1 = b.col(1.0, 0.0, 4.0, true), y2 = b.col(1.0, 0.0, 4.0, true), y3 = b.col(1.0, 0.0, 4.0, true);
    const Index y4 = b.col(-1.0, 0.0, 4.0, true), z = b.col(-1.0, 0.0, 4.0);
    b.row(1.0, 1.0, {{y1, 0.5}, {y2, 0.5}, {y3, 0.25}});
    b.row(-kInf, 3.0, {{y1, 1.0}, {y2, 1.0}, {y4, 1.0}});
    b.row(-kInf, 3.0, {{y1, 1.0}, {y2, 1.0}, {z, 1.0}});
    Presolver pre;
    REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
    CHECK_EQ(pre.stats().sparsify_rows, 1LL);
    const MipProblem& q = pre.reduced();
    REQUIRE(q.num_rows() == 3);
    const SparseMatrix R = q.A.transpose();
    CHECK_EQ(R.end(1) - R.begin(1), 3);  // unchanged
    CHECK_EQ(R.end(2) - R.begin(2), 2);
    CHECK_EQ(q.row_ub[2], 1.0);
  }
}

TEST(presolve_sparsify_protects_variable_bounds) {
  // Equations with a continuous column that has a variable bound are not used (sparsify_protect); off, they are.
  for (bool protect : {true, false}) {
    PresolveOptions o = only(false, false, false, false, false);
    o.clique_extension = false;
    o.sparsify = true;
    o.sparsify_protect = protect;
    {
      // Flow balance x1 + x2 - x3 = 0 with x1 <= 5 y1, x2 <= 5 y2: x1 + x2 + x4 = 2 would become x3 + x4 = 2.
      Builder b;
      const Index x1 = b.col(1.0, 0.0, 5.0), x2 = b.col(1.0, 0.0, 5.0), x3 = b.col(1.0, 0.0, 5.0);
      const Index x4 = b.col(1.0, 0.0, 5.0), x5 = b.col(-1.0, 0.0, 5.0), x6 = b.col(-1.0, 0.0, 5.0);
      const Index y1 = b.col(1.0, 0.0, 1.0, true), y2 = b.col(1.0, 0.0, 1.0, true);
      b.row(0.0, 0.0, {{x1, 1.0}, {x2, 1.0}, {x3, -1.0}});
      b.row(-kInf, 0.0, {{x1, 1.0}, {y1, -5.0}});
      b.row(-kInf, 0.0, {{x2, 1.0}, {y2, -5.0}});
      b.row(2.0, 2.0, {{x1, 1.0}, {x2, 1.0}, {x4, 1.0}});
      b.row(-kInf, 7.0, {{x3, 1.0}, {x5, 1.0}});
      b.row(-3.0, kInf, {{x3, 1.0}, {x6, -1.0}});
      Presolver pre;
      REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
      CHECK_EQ(pre.stats().sparsify_rows, protect ? 0LL : 1LL);
    }
    {
      // Arc total z = f1 + f2 + f3 and the capacity row f1 + f2 + f3 <= 7 y (y general integer): the capacity row
      // would become z <= 7 y, hiding the flows from the cut separators.
      Builder b;
      const Index f1 = b.col(1.0, 0.0, kInf), f2 = b.col(2.0, 0.0, kInf), f3 = b.col(3.0, 0.0, kInf);
      const Index z = b.col(0.0, 0.0, kInf), y = b.col(4.0, 0.0, 10.0, true);
      b.row(0.0, 0.0, {{f1, 1.0}, {f2, 1.0}, {f3, 1.0}, {z, -1.0}});
      b.row(-kInf, 0.0, {{f1, 1.0}, {f2, 1.0}, {f3, 1.0}, {y, -7.0}});
      b.row(5.0, kInf, {{f1, 1.0}, {f2, 1.0}});
      Presolver pre;
      REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
      CHECK_EQ(pre.stats().sparsify_rows, protect ? 0LL : 1LL);
    }
  }
}

namespace {

// Random pure-integer models small enough to enumerate (4-9 binaries, at most two integers in [0, 3]) built around
// 1-3 equations (general coefficients, now and then set partitioning) and rows containing most of an equation's
// columns with proportional coefficients (multiples +-1, 2, -2, 1/2, 3; sometimes one coefficient off by 1) and a few
// others: the rows sparsify combines.
MipProblem random_sparsify_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Builder b;
  std::vector<Index> all;
  std::vector<double> ub, x0;
  for (int j = uni(4, 9); j > 0; --j) all.push_back(b.col(uni(-5, 5), 0.0, 1.0, true)), ub.push_back(1.0);
  for (int j = uni(0, 2); j > 0; --j) {
    ub.push_back(uni(1, 3));
    all.push_back(b.col(uni(-3, 3), 0.0, ub.back(), true));
  }
  for (size_t j = 0; j < all.size(); ++j) x0.push_back(uni(0, static_cast<int>(ub[j])));
  auto pick = [&] { return all[uni(0, static_cast<int>(all.size()) - 1)]; };
  auto act = [&](const std::vector<std::pair<Index, double>>& c) {
    double v = 0.0;
    for (const auto& [j, a] : c) v += a * x0[j];
    return v;
  };
  auto unique = [](const std::vector<std::pair<Index, double>>& c) {
    std::vector<std::pair<Index, double>> u;
    for (const auto& e : c) {
      if (e.second != 0.0 && std::none_of(u.begin(), u.end(), [&](const auto& f) { return f.first == e.first; })) {
        u.push_back(e);
      }
    }
    return u;
  };
  std::vector<std::vector<std::pair<Index, double>>> eqs;
  for (int k = uni(1, 3); k > 0; --k) {
    std::vector<std::pair<Index, double>> c;
    const bool part = uni(0, 4) == 0;
    for (int t = uni(2, 5); t > 0; --t) c.push_back({pick(), part ? 1.0 : (uni(0, 1) ? 1.0 : -1.0) * uni(1, 3)});
    c = unique(c);
    if (c.size() < 2) continue;
    const double rhs = part ? 1.0 : act(c);  // feasible at x0 (or a set partitioning row)
    b.row(rhs, rhs, c);
    eqs.push_back(c);
  }
  if (eqs.empty()) return b.build();
  for (int i = uni(2, 7); i > 0; --i) {
    const auto& e = eqs[uni(0, static_cast<int>(eqs.size()) - 1)];
    const double mult[] = {1.0, -1.0, 2.0, -2.0, 0.5, 3.0};
    const double s = mult[uni(0, 5)];
    const int len = static_cast<int>(e.size());
    const int skip = len > 2 && uni(0, 1) ? uni(0, len - 1) : -1;
    std::vector<std::pair<Index, double>> c;
    for (int t = 0; t < len; ++t) {
      if (t != skip) c.push_back({e[t].first, s * e[t].second + (uni(0, 5) == 0 ? 1.0 : 0.0)});
    }
    for (int t = uni(0, 2); t > 0; --t) c.push_back({pick(), static_cast<double>(uni(-3, 4))});
    c = unique(c);
    if (c.size() < 2) continue;
    const double v = act(c);
    const int sense = uni(0, 4);
    b.row(sense == 0 ? -kInf : v - uni(0, 2), sense == 1 ? kInf : (sense == 2 ? v : v + uni(0, 2)), c);
  }
  return b.build();
}

}  // namespace

TEST(presolve_sparsify_round_trip_enumerated) {
  // Presolve with sparsify and the primal reductions (bounds, coefficients, parallel rows, aggregation, substitution,
  // probing in half of the cases, clique extension), or sparsify alone: the feasible points of the original problem
  // map exactly onto those of the reduced one (crush), and back (postsolve).
  std::mt19937 rng(fuzz_seed(24680u));
  const int iters = fuzz_iters(2000);
  long long combos = 0, compared = 0;
  for (int it = 0; it < iters; ++it) {
    const MipProblem p = random_sparsify_model(rng);
    const auto pts = enumerate_feasible(p);
    PresolveOptions o = only(true, true, true, false, true);
    o.substitution = true;
    o.probing = it % 2 == 0;
    if (it % 4 == 1) {
      o = only(false, false, false, false, false);
      o.clique_extension = false;
    }
    o.sparsify = true;
    Presolver pre;
    const PresolveStatus st = pre.run(p, o, kQuiet);
    if (st == PresolveStatus::Infeasible) {
      if (!CHECK(pts.empty())) std::fprintf(stderr, "  case %d: presolve infeasible, %zu feasible points\n", it, pts.size());
      continue;
    }
    REQUIRE(st == PresolveStatus::Reduced);
    combos += pre.stats().sparsify_rows;
    const MipProblem& q = pre.reduced();
    std::set<std::vector<double>> image;
    bool ok = true;
    for (const auto& x : pts) {
      const std::vector<double> z = pre.crush(x);
      ok = ok && q.max_violation(z) <= 1e-9;
      image.insert(z);
    }
    if (!CHECK(ok)) std::fprintf(stderr, "  case %d: presolve cut off a feasible point\n", it);
    if (q.num_cols() > 14) continue;
    const auto red = enumerate_feasible(q);
    ++compared;
    if (!CHECK_EQ(red.size(), image.size())) {
      std::fprintf(stderr, "  case %d: %zu reduced vs %zu original points\n", it, red.size(), image.size());
    }
    bool back = true;
    for (const auto& z : red) back = back && p.max_violation(pre.postsolve(z)) <= 1e-9;
    if (!CHECK(back)) std::fprintf(stderr, "  case %d: a reduced point postsolves to an infeasible one\n", it);
  }
  std::printf("  sparsify round trip: %lld rows combined, %lld compared exactly\n", combos, compared);
  CHECK(combos > iters / 4);
  CHECK(compared > iters / 2);
}

namespace {

// Random MILPs around equations shared with other rows: binary, integer and continuous columns (some unbounded),
// general and fractional coefficients, rows with multiples of most of an equation's entries plus a few others.
Model random_sparsify_milp(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  std::vector<Index> cols;
  std::vector<double> x0;
  for (int j = uni(4, 12); j > 0; --j) {
    const int kind = uni(0, 2);
    const double ub = kind == 0 ? 1.0 : uni(2, 8);
    cols.push_back(b.add_col("x" + std::to_string(j), uni(-5, 5), 0.0, kind == 0 || uni(0, 6) ? ub : kInf,
                             kind == 0 ? VarType::Binary : (kind == 1 ? VarType::Integer : VarType::Continuous)));
    x0.push_back(kind == 2 ? uni(0, 4 * static_cast<int>(ub)) * 0.25 : uni(0, static_cast<int>(ub)));
  }
  auto pick = [&] { return uni(0, static_cast<int>(cols.size()) - 1); };
  int r = 0;
  // A row around x0: activity - lo <= a x <= activity + hi (infinite: no side).
  auto row = [&](double lo, double hi, const std::vector<std::pair<int, double>>& c) {
    std::vector<std::pair<int, double>> u;
    for (const auto& e : c) {
      if (e.second != 0.0 && std::none_of(u.begin(), u.end(), [&](const auto& f) { return f.first == e.first; })) {
        u.push_back(e);
      }
    }
    if (u.size() < 2) return false;
    double act = 0.0;
    for (const auto& [j, v] : u) act += v * x0[j];
    const Index i = b.add_row("r" + std::to_string(r++), is_finite(lo) ? act - lo : -kInf, is_finite(hi) ? act + hi : kInf);
    for (const auto& [j, v] : u) b.add_coef(i, cols[j], v);
    return true;
  };
  std::vector<std::vector<std::pair<int, double>>> eqs;
  for (int k = uni(1, 3); k > 0; --k) {
    std::vector<std::pair<int, double>> c;
    for (int t = uni(2, 6); t > 0; --t) {
      c.push_back({pick(), uni(1, 8) * (uni(0, 1) ? 1.0 : -1.0) * (uni(0, 3) ? 1.0 : 0.25)});
    }
    if (row(0.0, 0.0, c)) eqs.push_back(c);
  }
  if (eqs.empty()) return b.build();
  for (int i = uni(2, 10); i > 0; --i) {
    const auto& e = eqs[uni(0, static_cast<int>(eqs.size()) - 1)];
    const double mult[] = {1.0, -1.0, 2.0, -0.5, 3.0, 0.1};
    const double s = mult[uni(0, 5)];
    std::vector<std::pair<int, double>> c;
    for (const auto& [j, v] : e) {
      if (uni(0, 4)) c.push_back({j, s * v});
    }
    for (int t = uni(0, 3); t > 0; --t) c.push_back({pick(), static_cast<double>(uni(-4, 4))});
    const int sense = uni(0, 3);
    row(sense == 0 ? kInf : uni(0, 3), sense == 1 ? kInf : (sense == 2 ? 0.0 : uni(0, 3)), c);
  }
  if (uni(0, 1)) b.model().sense = ObjSense::Maximize;
  return b.build();
}

}  // namespace

TEST(presolve_random_sparsify_milps_match_no_presolve) {
  std::mt19937 rng(fuzz_seed(97531u));
  const int iters = fuzz_iters(1000);
  int optimal = 0;
  // In half of the cases without the substitutions through other rows and with fill: they remove equations that
  // sparsify would add to other rows.
  PresolveOptions no_subst5;
  no_subst5.substitution_implied = false;
  no_subst5.substitution_fill = 0;
  for (int it = 0; it < iters; ++it) {
    optimal += compare_with_presolve(random_sparsify_milp(rng), it, it % 4 != 3, it % 2 == 0 ? &no_subst5 : nullptr) ==
               Status::Optimal;
  }
  const long long combos = g_stats.sparsify_rows;
  std::printf("  sparsify models: %d optimal\n", optimal);
  print_coverage("sparsify");
  CHECK(optimal > iters / 3);
  CHECK(combos > iters / 4);
}

namespace {

// Random bin-packing / knapsack models small enough to enumerate (6-12 binaries): rows a x_S + C y <= C (y = 1
// empties the bin S; C = sum a, or a little more or less), knapsacks, covering rows y + x_S >= 1 and packing
// rows, objective coefficients in [-6, 3] (mostly a maximization of weighted items).
MipProblem random_binpack_model(std::mt19937& rng, int min_cols = 6, int max_cols = 12) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Builder b;
  std::vector<Index> bin;
  for (int j = uni(min_cols, max_cols); j > 0; --j) bin.push_back(b.col(uni(-6, 3), 0.0, 1.0, true));
  const int n = static_cast<int>(bin.size());
  auto subset = [&](Index y, int k) {
    std::vector<Index> s;
    for (int t = 0; t < 4 * k && static_cast<int>(s.size()) < k; ++t) {
      const Index j = bin[uni(0, n - 1)];
      if (j != y && std::find(s.begin(), s.end(), j) == s.end()) s.push_back(j);
    }
    return s;
  };
  for (int i = uni(2, 7 * max_cols / 12); i > 0; --i) {
    const int kind = uni(0, 5);
    const Index y = bin[uni(0, n - 1)];
    std::vector<std::pair<Index, double>> c;
    if (kind <= 2) {  // a x_S + C y <= C
      double tot = 0.0;
      for (Index j : subset(y, uni(2, 6))) {
        const double a = uni(1, 4);
        c.push_back({j, a});
        tot += a;
      }
      const double C = tot + (kind == 0 ? 0.0 : (kind == 1 ? uni(1, 2) : -uni(1, 2)));
      c.push_back({y, C});
      if (C > 0.0) b.row(-kInf, C, c);
    } else if (kind == 3) {  // knapsack
      double tot = 0.0;
      for (Index j : subset(-1, uni(3, 6))) {
        const double a = uni(1, 9);
        c.push_back({j, a});
        tot += a;
      }
      b.row(-kInf, std::floor(tot * uni(3, 7) / 10.0), c);
    } else if (kind == 4) {  // y + x_S >= 1
      c.push_back({y, 1.0});
      for (Index j : subset(y, uni(1, 4))) c.push_back({j, 1.0});
      b.row(1.0, kInf, c);
    } else {  // packing
      for (Index j : subset(-1, uni(2, 4))) c.push_back({j, 1.0});
      b.row(-kInf, 1.0, c);
    }
  }
  return b.build();
}

}  // namespace

TEST(objective_cliques_star_row) {
  // y + x_k <= 1 for every item of a x + C y <= C with C = sum a (the prefix clique of the row has only the
  // heaviest item): y = 1 forces the items' objective -12 away (c x = -1 then), so y = 0 in every point with
  // c x <= -1.5.
  Builder b;
  const Index y = b.col(-1.0, 0.0, 1.0, true);
  std::vector<std::pair<Index, double>> row;
  for (int k = 1; k <= 4; ++k) row.push_back({b.col(-3.0, 0.0, 1.0, true), static_cast<double>(k)});
  row.push_back({y, 10.0});
  b.row(-kInf, 10.0, row);
  const MipProblem p = b.build();
  ObjectiveCliques oc(p, 1000);
  CHECK(oc.lists() == 1);
  CHECK(oc.entries() == 5);
  std::vector<double> lb = p.col_lb, ub = p.col_ub;
  std::vector<Index> changed;
  CHECK(oc.propagate(-1.0 + 1e-6, lb, ub, changed, 1000000) == 0);  // y = 1 (c x = -1) is still improving
  CHECK(oc.propagate(-1.5, lb, ub, changed, 1000000) == 1);
  REQUIRE(changed.size() == 1);
  CHECK(changed[0] == y);
  CHECK(ub[y] == 0.0);
  for (Index j = 1; j < p.num_cols(); ++j) CHECK(lb[j] == 0.0 && ub[j] == 1.0);
}

TEST(objective_cliques_keep_improving_points) {
  // Objective propagation with clique implications on enumerable bin-packing / knapsack models (and the probing
  // test models): at cutoffs from just below the optimum (nothing improving left) to a few units above, within
  // random sub-boxes, every feasible point of the box with c x <= cutoff satisfies the derived bounds.
  std::mt19937 rng(fuzz_seed(31337u));
  const int iters = fuzz_iters(2000);
  long long fixings = 0, cases = 0, unions = 0;
  for (int it = 0; it < iters; ++it) {
    const MipProblem p = it % 3 == 2 ? random_enum_model(rng) : random_binpack_model(rng);
    const auto pts = enumerate_feasible(p);
    if (pts.empty()) continue;
    const Index n = p.num_cols();
    auto obj = [&](const std::vector<double>& x) {
      double v = 0.0;
      for (Index j = 0; j < n; ++j) v += p.cost[j] * x[j];
      return v;
    };
    double zmin = kInf;
    for (const auto& x : pts) zmin = std::min(zmin, obj(x));
    ObjectiveCliques oc(p, 1000000);
    for (int t = 0; t < 4; ++t) {
      // The search's prune threshold for an integral objective (incumbent zmin + t - 1 + 1e-6), or a fractional one.
      const double cutoff = t == 3 ? zmin + 1.5 : zmin + t - 1.0 + 1e-6;
      std::vector<double> lb = p.col_lb, ub = p.col_ub;
      if (rng() % 2) {  // a sub-box: one or two columns fixed at the value of a random feasible point
        const auto& x0 = pts[rng() % pts.size()];
        for (int k = 1 + static_cast<int>(rng() % 2); k > 0; --k) {
          const Index j = static_cast<Index>(rng() % static_cast<unsigned>(n));
          lb[j] = ub[j] = x0[j];
        }
      }
      const std::vector<double> lb0 = lb, ub0 = ub;
      std::vector<Index> changed;
      const long long limit = it % 5 == 4 ? 5 + rng() % 40 : 1000000000;  // sometimes cut short by the work limit
      fixings += oc.propagate(cutoff, lb, ub, changed, limit);
      ++cases;
      bool ok = true;
      for (const auto& x : pts) {
        bool in_box = obj(x) <= cutoff + 1e-9;
        for (Index j = 0; j < n && in_box; ++j) in_box = x[j] >= lb0[j] && x[j] <= ub0[j];
        if (!in_box) continue;
        for (Index j = 0; j < n; ++j) ok = ok && x[j] >= lb[j] && x[j] <= ub[j];
      }
      if (!CHECK(ok)) std::fprintf(stderr, "  case %d, cutoff %g: a fixing cuts off an improving point\n", it, cutoff);
      for (Index j : changed) CHECK(lb[j] == ub[j]);
    }
    unions += oc.unions();
  }
  std::printf("  objective cliques: %lld fixings in %lld cases, %lld exact unions\n", fixings, cases, unions);
  CHECK(fixings > cases / 4);
  CHECK(unions > 0);
}

TEST(objective_cliques_solve_matches_enumeration) {
  // End to end (presolve on and off, 1 and 2 threads): the solver's optimum on enumerable bin-packing models
  // equals the enumerated one (the search applies the propagation at the root and with every incumbent).
  std::mt19937 rng(fuzz_seed(8642u));
  const int iters = fuzz_iters(300);
  int optimal = 0, infeasible = 0;
  for (int it = 0; it < iters; ++it) {
    const MipProblem p = random_binpack_model(rng, 14, 18);
    const auto pts = enumerate_feasible(p);
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1 + it % 2;
    params.mip_rel_gap = 0.0;
    params.mip_abs_gap = 1e-9;
    params.presolve = it % 4 < 2;
    const SolveResult r = solve(to_model(p), params);
    if (pts.empty()) {
      ++infeasible;
      CHECK(r.status == Status::Infeasible || r.status == Status::InfeasibleOrUnbounded);
      continue;
    }
    double zmin = kInf;
    for (const auto& x : pts) {
      double v = 0.0;
      for (Index j = 0; j < p.num_cols(); ++j) v += p.cost[j] * x[j];
      zmin = std::min(zmin, v);
    }
    if (!CHECK(r.status == Status::Optimal)) {
      std::fprintf(stderr, "  case %d: status %s\n", it, to_string(r.status));
      continue;
    }
    ++optimal;
    if (!CHECK_NEAR(r.objective, zmin, 1e-6)) std::fprintf(stderr, "  case %d: objective %g, optimum %g\n", it, r.objective, zmin);
  }
  std::printf("  objective cliques solves: %d optimal, %d infeasible\n", optimal, infeasible);
  CHECK(optimal > iters / 2);
}
