// Tests for presolve reductions and postsolve, plus randomized end-to-end
// comparisons of solving with and without presolve.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "exact_optimum.hpp"
#include "free_cols_models.hpp"
#include "fuzz_limit.hpp"
#include "judge_process.hpp"
#include "milp/core/heap_count.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/step_stop.hpp"
#include "milp/core/work.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/clique_merge.hpp"
#include "milp/presolve/fixed_sides.hpp"
#include "milp/presolve/group_prop.hpp"
#include "milp/presolve/implied_int.hpp"
#include "milp/presolve/lift_symmetry.hpp"
#include "milp/presolve/merge_items.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/presolve/probing.hpp"
#include "milp/presolve/schedule_pred.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/obj_cliques.hpp"
#include "milp/solver/col_unit.hpp"
#include "milp/solver/postsolve.hpp"
#include "milp/solver/solver.hpp"
#include "col_scale.hpp"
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
  o.merge_items = false;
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

// The four presolve cures that T-0413 turned on together: parallel_carry, side_exact, fix_side_exact and
// implied_int_row_dist (T-0519 turned side_exact off again). One of them may cure another's case, or change the path
// a test was written for, so a test that pins the behaviour before T-0413 holds the four off: the options with all
// four off (their defaults before T-0413), and the full pipeline's variables at 0. The default arms run the program
// as shipped. MILP_FIXED_SIDE_EXACT (T-0683), which cures two of the cases too, is held off with them, and
// MILP_FIXED_VALUE_ERR (T-0756) and MILP_COEF_ERR_RANGE (T-0772), which add to the same records and take from them.
// T-0830 turned those three on by default with dominated_carry (T-0703), dominated_carry_round (T-0858),
// forcing_exact (T-0706) and parallel_equation (T-0708): those four are held off here too, at their defaults before, and
// singleton_out (T-0705), which T-0938 turned on.
PresolveOptions cures_off(PresolveOptions o = PresolveOptions{}) {
  o.parallel_carry = o.side_exact = o.fix_side_exact = o.implied_int_row_dist = o.fixed_value_err = false;
  o.coef_err_range = o.dominated_carry = o.dominated_carry_round = o.forcing_exact = o.parallel_equation = false;
  o.singleton_out = false;
  o.fixed_side_exact = 0;
  return o;
}

// The defaults before T-0830: its seven switches off (the control arm of tests that document a case they cure), and
// singleton_out, on since T-0938.
PresolveOptions before_t0830(PresolveOptions o = PresolveOptions{}) {
  o.fixed_value_err = o.coef_err_range = o.dominated_carry = o.dominated_carry_round = false;
  o.forcing_exact = o.parallel_equation = false;
  o.singleton_out = false;
  o.fixed_side_exact = 0;
  return o;
}

// Their variables for the full pipeline: "0" (all off) or nullptr (unset: the defaults).
void set_cures(milp_test::ScopedEnv& env, const char* value) {
  for (const char* name : {"MILP_PARALLEL_CARRY", "MILP_SIDE_EXACT", "MILP_FIX_SIDE_EXACT", "MILP_IMPLINT_ROWDIST",
                           "MILP_FIXED_SIDE_EXACT", "MILP_FIXED_VALUE_ERR", "MILP_COEF_ERR_RANGE", "MILP_DOM_CARRY",
                           "MILP_DOM_CARRY_ROUND", "MILP_FORCING_EXACT", "MILP_PARALLEL_EQ", "MILP_SINGLETON_OUT"}) {
    env.set(name, value);
  }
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

TEST(presolve_substitution_implied_absolute_allowance) {
  // PresolveOptions::implied_abs (MILP_IMPLIED_ABS; T-0446): x's upper bound is `gap` below what the rows imply. Off,
  // 1e-9 of the bound is close enough to drop it; on, min(that, 1e-8 / max(1, x's largest coefficient)). A bound
  // implied exactly is dropped at any magnitude where the rounding is within that (implied_by_rows' 1e-12 of the
  // row's magnitude, 2e-6 at 1e6, is not taken off then).
  struct Case {
    bool own_row;  // the bound implied by the equation x is substituted from (else by another row of x)
    double u, gap, coef;
    bool off, on;  // x substituted
  };
  for (const Case& c : {Case{true, 1e6, 0.0, 1.0, true, true}, Case{true, 1e6, 1e-4, 1.0, true, false},
                        Case{true, 1e6, 4e-9, 1.0, true, true}, Case{true, 1e6, 4e-9, 100.0, true, false},
                        Case{true, 1e6, 0.1, 1.0, false, false}, Case{false, 1e3, 0.0, 1.0, true, true},
                        Case{false, 1e3, 1e-7, 1.0, true, false}, Case{false, 1e3, 4e-9, 1.0, true, true},
                        Case{false, 1e3, 4e-9, 100.0, true, false}, Case{false, 1e3, 1e-4, 1.0, false, false},
                        Case{false, 1e6, 0.0, 1.0, true, true}, Case{false, 1e6, 4e-9, 1.0, true, true},
                        Case{false, 1e6, 1e-4, 1.0, true, false}}) {
    for (const bool on : {false, true}) {
      Builder b;
      const double u = c.u;
      const Index x = b.col(1.0, 0.0, u - c.gap);
      const Index y = b.col(1.0, 0.0, c.own_row ? 0.5 * u : 10.0 * u);
      const Index z = b.col(-1.0, 0.0, c.own_row ? 0.5 * u : 10.0 * u);
      const Index w = b.col(-1.0, 0.0, 1.0);
      if (c.own_row) {
        b.row(0.0, 0.0, {{x, 1.0}, {y, -1.0}, {z, -1.0}});  // x = y + z in [0, u]
      } else {
        b.row(1.0, 1.0, {{x, 1.0}, {y, 1.0}, {z, -1.0}});  // x = 1 - y + z: neither bound
        b.row(-kInf, u, {{x, 1.0}, {w, 1.0}});             // x <= u
        b.row(0.0, kInf, {{x, 1.0}, {w, -1.0}});           // x >= 0
      }
      b.row(-kInf, 4.0 * c.coef * u, {{x, c.coef}, {w, 1.0}});  // implies nothing
      b.row(-kInf, 15.0 * u, {{y, 1.0}, {z, 1.0}});             // y and z are no singletons
      PresolveOptions o = only_subst();
      o.substitution_bounded = false;  // x has a cost: substituted only if implied free
      o.implied_abs = on;
      Presolver pre;
      REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
      if (!CHECK_EQ(reduced_index(pre, x) < 0, on ? c.on : c.off)) {
        std::fprintf(stderr, "  %s row, bound %g, gap %g, coefficient %g, switch %d\n", c.own_row ? "own" : "other", c.u,
                     c.gap, c.coef, on);
      }
    }
  }
  CHECK(!PresolveOptions{}.implied_abs);  // the default (off)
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

TEST(implied_integers_row_distance) {
  // mark_implied_integers' row_tol (T-0375, MILP_IMPLINT_ROWDIST): x = (1 - d) y + w with d = 6.65e-10, the equation
  // times a = 6.2e5 (scaled_near_parallel 3990001 #8140), is within d of an integer: flagged by the primal rule, and
  // its bounds [1 - 7e-10, 2 - 6e-10] rounded to [1, 2], which leaves y = 1, w = 0 (x = 1 - d) missing the equation
  // by a d = 4.1e-4. With row_tol 1e-9 it is not flagged and keeps its bounds. z = y + w in an equation times 1e6
  // (distance 0) and v = (1 - 1e-12) y in an equation times 1 (1e-12 per row) stay flagged.
  const double d = 6.65e-10, a = 618664.971695915;
  Builder b;
  const Index y = b.col(-5.0, 0.0, 1.0, true);
  const Index w = b.col(-4.5, 0.0, 1.0, true);
  const Index x = b.col(0.0, 0.9999999993045653, 1.9999999993565654);
  const Index z = b.col(0.0, 0.0, 2.0);
  const Index v = b.col(0.0, 0.0, 1.0);
  b.row(0.0, 0.0, {{x, a}, {y, -a * (1.0 - d)}, {w, -a}});
  b.row(0.0, 0.0, {{z, 1e6}, {y, -1e6}, {w, -1e6}});
  b.row(0.0, 0.0, {{v, 1.0}, {y, -(1.0 - 1e-12)}});
  b.row(-kInf, 1.5, {{x, 1.0}, {z, 1.0}, {v, 1.0}});
  const MipProblem p = b.build();
  for (const bool on : {false, true}) {
    MipProblem q = p;
    ImpliedIntStats is;
    const Index cnt = mark_implied_integers(q, true, &is, 1e-9, on ? 1e-9 : kInf);
    CHECK_EQ(cnt, on ? 2 : 3);
    CHECK_EQ(is.row_far, on ? 1 : 0);
    CHECK(q.is_implied_int(x) == !on);
    CHECK(q.is_implied_int(z) && q.is_implied_int(v));
    CHECK_EQ(q.col_lb[x], on ? p.col_lb[x] : 1.0);
    CHECK_EQ(q.col_ub[x], on ? p.col_ub[x] : 2.0);
    CHECK(q.implied_frac_of(v) > 0.0 && q.implied_frac_of(v) <= 2e-12);
  }
  CHECK(PresolveOptions{}.implied_int_row_dist);  // the default (on since T-0413)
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

TEST(implied_integers_switched_off) {
  // MILP_NO_IMPLINT=1 (T-0968): no column is found by either rule, input flags are dropped, bounds stay as they are,
  // and the search takes no objective as integral through one. The answer is the same.
  Builder b;
  const Index s1 = b.col(0.0, 0.0, 10.0, true);
  const Index s2 = b.col(0.0, 0.0, 10.0, true);
  const Index cmax = b.col(1.0, 0.0, 40.0);  // dual rule
  const Index t = b.col(0.0, 0.0, 30.5);     // primal rule: t = s1 + s2
  b.row(3.0, kInf, {{cmax, 1.0}, {s1, -1.0}});
  b.row(4.0, kInf, {{cmax, 1.0}, {s2, -1.0}});
  b.row(0.0, 0.0, {{t, 1.0}, {s1, -1.0}, {s2, -1.0}});
  b.row(5.0, kInf, {{t, 1.0}});
  const Model model = b.b.build();
  MipProblem p;
  REQUIRE(MipProblem::from_model(model, &p));
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  for (const char* value : {"0", "1"}) {
    const bool off = *value == '1';
    milp_test::ScopedEnv env("MILP_NO_IMPLINT", value);
    const ImpliedIntCounts before = implied_int_counts();
    MipProblem q = p;
    CHECK_EQ(mark_implied_integers(q), off ? 0 : 2);
    CHECK(q.is_implied_int(cmax) == !off && q.is_implied_int(t) == !off);
    CHECK_EQ(q.col_ub[t], off ? 30.5 : 30.0);
    q.implied_int.assign(4, 0), q.implied_frac.assign(4, 0.0);
    q.implied_int[t] = 1;
    mark_implied_integers(q);
    CHECK(q.is_implied_int(t) == !off);
    const SolveResult r = solve(model, params);
    REQUIRE(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, 6.0, 1e-9);  // s1 = 3, s2 = 2
    CHECK((implied_int_counts().calls > before.calls) == !off);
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

// Set covering for the dominated columns in slices (PresolveOptions::dominated_resume): rows p_i = z_i + y_i >= 1
// (i < 1001) and r = sum y_i + xa >= 1; costs z 1, y 2, xa 3, w 3 (w covers p_0 only). No y or z is dominated;
// xa is dominated by every y_i but lies only in r (1002 entries, above the default pass's cap of 1000); w is
// dominated by z_0 in a short row. xa and w come last. A slice spends 7 work per (z_i, y_i) pair, 7007 in all.
struct DomcolLongRow {
  MipProblem p;
  Index xa = -1, w = -1;
  DomcolLongRow() {
    Builder b;
    std::vector<Index> ys;
    std::vector<Index> zs;
    for (int i = 0; i < 1001; ++i) {
      zs.push_back(b.col(1.0, 0.0, 1.0, true));
      ys.push_back(b.col(2.0, 0.0, 1.0, true));
    }
    xa = b.col(3.0, 0.0, 1.0, true);
    w = b.col(3.0, 0.0, 1.0, true);
    b.row(1.0, kInf, {{zs[0], 1.0}, {ys[0], 1.0}, {w, 1.0}});
    for (int i = 1; i < 1001; ++i) b.row(1.0, kInf, {{zs[i], 1.0}, {ys[i], 1.0}});
    std::vector<std::pair<Index, double>> r;
    for (const Index y : ys) r.push_back({y, 1.0});
    r.push_back({xa, 1.0});
    b.row(1.0, kInf, r);
    p = b.build();
  }
  // Runs the dominated columns alone; returns whether xa and w are gone (and at 0 after postsolve).
  std::pair<bool, bool> run(bool resume, long long slice_work) const {
    PresolveOptions o = only(false, false, false, false, false);
    o.dominated_cols = true;
    o.dominated_resume = resume;
    o.dominated_resume_work = slice_work;
    Presolver pre;
    REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
    const auto xs = pre.postsolve(std::vector<double>(pre.reduced().num_cols(), 1.0));
    const bool xa_gone = reduced_index(pre, xa) == -1, w_gone = reduced_index(pre, w) == -1;
    if (xa_gone) CHECK_EQ(xs[xa], 0.0);
    if (w_gone) CHECK_EQ(xs[w], 0.0);
    return {xa_gone, w_gone};
  }
};

TEST(presolve_dominated_columns_resume) {
  const DomcolLongRow m;
  // Off: xa's only row is above the cap.
  CHECK(m.run(false, 0) == std::make_pair(false, true));
  // One slice of the default size (20 nnz + 1e6) reaches everything; rows above 1000 entries are examined.
  CHECK(m.run(true, 0) == std::make_pair(true, true));
  // Slices of 5000 work: the first stops near column 1430 having removed nothing (5000 + 3004 for the signatures
  // of waste, below 3 x 5000), the next round's slice resumes there and removes xa and w, which a slice from
  // column 0 never reaches.
  CHECK(m.run(true, 5000) == std::make_pair(true, true));
}

TEST(presolve_dominated_columns_resume_early_stop) {
  const DomcolLongRow m;
  // Slices of 1000 work: the first removes nothing for 1000 + 3004 work, above 3 x 1000, so the step goes back to
  // the default pass well within its budget (100 x 1000): xa stays (row cap), w goes (the default pass from
  // column 0 in the next round, which runs although the round changed nothing).
  CHECK(m.run(true, 1000) == std::make_pair(false, true));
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
long long g_ftol_cases = 0, g_ftol_lps = 0, g_ftol_nodes = 0;  // MILP_FARKAS_TOL (FarkasTolCase)

// Two optimal objectives beyond the comparison tolerance still agree when the better point is not exactly
// feasible (it uses the 1e-6 feasibility or integrality tolerance, e.g. a binary at 1e-7 opening a big-M row)
// and gains at most 1e-4 relative: such a point does not prove that the other solve missed a solution.
// An exactly feasible better point does, and stays a failure. A larger gain is the tolerance's only where that is proven
// (tolerance_worth: substitution 6720003 #1831, 1.044e-4 for a bound missed by 8.2e-7; T-0677).
bool tolerance_worth(const Model& m, const SolveResult& better, const SolveResult& worse);  // defined below

// Whether two objectives differ by no more than tolerance_level takes without that proof.
bool within_1e4(const SolveResult& a, const SolveResult& b) {
  return std::abs(a.objective - b.objective) <= 1e-4 * std::max(1.0, std::abs(a.objective));
}

// The worse answer may pay for the tolerance as well, with a better one that holds every row exactly: what it pays for
// continuous columns that stand off the bound their cost wants by no more than the tolerance. Asked for by the family with
// dear slacks alone (random_one_lock_model): at a slack's cost of 1500, 5e-7 of it are 7.4e-4 of 90.58629578, in the arm
// that runs presolve alone; the whole program polishes its point (one_lock 14160104 #1040, T-1416). In the scaled test for
// that arm only: the search's point has a column 5.19e-9 beyond its bound, postsolve puts it back on the bound, and the slack
// of cost 8000 makes up for it (1.19559708 for 1.19555556; scaled_one_lock 14230101 #10486, T-1423).
bool g_hair_cost = false;

double hair_cost(const Model& m, const SolveResult& r) {
  double sum = 0.0;
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (m.col_type[j] != VarType::Continuous) continue;
    const double c = m.sense == ObjSense::Minimize ? m.obj[j] : -m.obj[j];
    const double off = c > 0.0 ? r.x[j] - m.col_lb[j] : m.col_ub[j] - r.x[j];
    if (off > 0.0 && off <= 1e-6) sum += std::abs(c) * off;
  }
  return sum;
}

bool tolerance_level(const Model& m, const SolveResult& a, const SolveResult& b) {
  if (!a.has_solution || !b.has_solution) return false;
  const bool a_better = (m.sense == ObjSense::Minimize) == (a.objective < b.objective);
  const SolveResult &better = a_better ? a : b, &worse = a_better ? b : a;
  if (g_hair_cost && std::abs(a.objective - b.objective) - hair_cost(m, worse) <= 2e-6 * std::max(1.0, std::abs(a.objective))) {
    return true;
  }
  return within_1e4(a, b) ? m.violation(better.x).max() > 1e-9 : tolerance_worth(m, better, worse);
}

// The randomized cases whose presolve-alone arm ran, and those of them that ran the options as shipped
// (fuzz_case_options; T-0441).
long long g_alone_cases = 0, g_alone_shipped = 0;

// limits: with the counts of the cases at the time limit and of those that the answer check ended (fuzz_limit.hpp); a
// scaled test has them in its own summary.
void print_shares(const char* name, bool limits = true) {
  const std::string limit = limits ? milp_test::fuzz_endings() : "";
  std::printf("  %s options: %lld cases with presolve alone, %lld of them as shipped%s\n", name, g_alone_cases,
              g_alone_shipped, limit.c_str());
  g_alone_cases = g_alone_shipped = 0;
  if (column_units_enabled()) {  // MILP_COL_UNIT (on since T-0938): how often it acted since the test before
    static ColumnUnitCounts before;
    const ColumnUnitCounts c = column_unit_counts();
    std::printf("  %s tiny columns (MILP_COL_UNIT): %lld solves with columns scaled, %lld columns, %lld solved again "
                "without\n", name, c.problems - before.problems, c.columns - before.columns, c.again - before.again);
    before = c;
  }
}

void print_coverage(const char* name, bool limits = true) {
  print_shares(name, limits);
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
  if (g_stats.mag_cross > 0) {  // keep_magnitude acted (the scaled tests)
    std::printf("  %s magnitudes: %lld reductions beyond the line, %lld columns shifted, %lld reductions skipped\n",
                name, g_stats.mag_cross, g_stats.mag_shifts, g_stats.mag_skips);
  }
  if (g_stats.free_pivots + g_stats.free_pairs > 0) {  // free_cols acted
    std::printf("  %s free columns: %lld substituted beside a large integer coefficient, %lld pairs merged\n", name,
                g_stats.free_pivots, g_stats.free_pairs);
  }
  if (g_numeric > 0) std::printf("  %s: %d cases skipped (numerical trouble)\n", name, g_numeric);
  if (g_tolerance > 0) std::printf("  %s: %d cases with a tolerance-level objective difference\n", name, g_tolerance);
  if (DualSimplex::farkas_tol_mode() != 0) {
    std::printf("  %s: Farkas within tolerance in %lld cases: %lld LPs, %lld nodes closed on them\n", name, g_ftol_cases,
                g_ftol_lps, g_ftol_nodes);
  }
  g_ftol_cases = g_ftol_lps = g_ftol_nodes = 0;
  g_tolerance = 0;
  g_stats = PresolveStats{};
  g_numeric = 0;
}

// Solves m with and without presolve (presolve + reduced solve + postsolve, without the solver's safety fallback)
// and checks that both agree (compare_with_options; compare_with_presolve and compare_random choose the options).
// Returns the status without presolve (NodeLimit if skipped). sparsify: 0 / 1 off / on, -1 as the options' mix has
// it. base: the presolve options before the mix's variations (default: the defaults).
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

// The parameters of the solves of the randomized comparisons (without presolve). The scaled tests solve in
// deterministic mode (scaled_params, below).
SolverParams fuzz_params() {
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.mip_rel_gap = 0.0;
  params.mip_abs_gap = 1e-9;
  params.node_limit = 20000;  // random models may have unbounded integer domains
  params.time_limit = milp_test::fuzz_time_limit();  // MILP_FUZZ_TIME_LIMIT: a root LP that does not end has no node
  params.presolve = false;
  return params;
}

// MILP_PROBE_EXACT_SLACK=1 (or 2, the equivalences only): probing's slack given back at that level in every case of
// the fuzz tests (fuzz_options, the probing tests that set ProbingOptions themselves). 0 when unset.
int exact_slack_env() {
  static const int level = [] {
    const char* v = std::getenv("MILP_PROBE_EXACT_SLACK");
    const int n = v ? std::atoi(v) : 0;
    return n == 2 ? 2 : n != 0 ? 1 : 0;
  }();
  return level;
}

// The combinations of presolve switches at index it: the opt-in steps on at some of the indices. The directed tests
// take the index they name; the randomized tests take them in a quarter of their cases (fuzz_case_options, below),
// so "case" in the comments here is an index. sparsify and base: see compare_with_presolve.
PresolveOptions fuzz_options(int it, int sparsify, const PresolveOptions* base) {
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
  opt.magnitude_shift = it % 4 != 1;         // the default (on) and off (a reduction beyond the line is skipped)
  // Dominated columns in slices: opt-in, every iteration with MILP_DOMCOL_RESUME=1; small slices on two thirds of
  // them so that the cursor, the long rows and the early stop are reached on these models.
  static const bool domcol_resume = [] { const char* v = std::getenv("MILP_DOMCOL_RESUME"); return v && std::atoi(v) != 0; }();
  opt.dominated_resume = domcol_resume || (it / 6) % 2 == 0;
  opt.dominated_resume_work = it % 3 == 0 ? 0 : it % 3 == 1 ? 10 : 100;
  // Probing's slack given back: every iteration at the level of MILP_PROBE_EXACT_SLACK (1 or 2); else off (level 0)
  // in case 1 and both (level 1) in case 3 of every 5, the default (level 2, the equivalences only) in the others
  // (each level among the cases 0..3 that the directed tests run, and among every fourth case).
  opt.probe_exact_slack = exact_slack_env() ? exact_slack_env() : it % 5 == 1 ? 0 : it % 5 == 3 ? 1 : 2;
  // Dual bound's rounding allowance in row units: MILP_DUALBD_ROWEPS=0 / 1 sets it in every case; else on in cases
  // 2 and 3 of every 4 (both settings among the cases 0..3 and with either substitution_bounded).
  static const int dualbd_env = [] { const char* v = std::getenv("MILP_DUALBD_ROWEPS"); return v ? std::atoi(v) != 0 : -1; }();
  opt.dual_bound_row_eps = dualbd_env >= 0 ? dualbd_env != 0 : (it / 2) % 2 == 1;
  // Redundancy within feas_tol at most (opt-in): MILP_REDUNDANT_ABS=0 / 1 sets it in every case; else on in cases 1
  // and 2 of every 4 (both settings among the cases 0..3, each with either dual_bound_row_eps; T-0165).
  static const int redabs_env = [] { const char* v = std::getenv("MILP_REDUNDANT_ABS"); return v ? std::atoi(v) != 0 : -1; }();
  opt.redundant_abs = redabs_env >= 0 ? redabs_env != 0 : (it + 1) % 4 >= 2;
  // A bound implied only within 1e-8 (T-0446, opt-in): MILP_IMPLIED_ABS=0 / 1 sets it in every case; else on where an
  // odd number of bits 2, 8 and 64 are set (cases 2 and 3 among the cases 0..3).
  static const int impabs_env = [] { const char* v = std::getenv("MILP_IMPLIED_ABS"); return v ? std::atoi(v) != 0 : -1; }();
  opt.implied_abs = impabs_env >= 0 ? impabs_env != 0 : ((it / 2) ^ (it / 8) ^ (it / 64)) % 2 == 1;
  // Threshold pivoting in aggregations and substitutions (T-0238): MILP_AGG_PIVOT=0 / 1 sets it in every case (the
  // limit from MILP_AGG_PIVOT_MAX); else on in cases 4..7 of every 8 (with each setting of the steps mixed above).
  // The error bound instead of the limit (T-0276; the default since T-0621, the mix keeps both settings):
  // MILP_AGG_PIVOT=2 in every case; else in every other block of 8 (with agg_pivot on: cases 12..15 of every 16; the
  // limit alone, cases 4..7, is the retired default, tools/fuzz_compare.py's RETIRED).
  static const int pivot_env = [] { const char* v = std::getenv("MILP_AGG_PIVOT"); return v ? std::atoi(v) : -1; }();
  static const double pivot_max = [] { const char* v = std::getenv("MILP_AGG_PIVOT_MAX"); return v ? std::atof(v) : 0.0; }();
  opt.agg_pivot = pivot_env >= 0 ? pivot_env != 0 : it % 8 >= 4;
  opt.agg_pivot_bound = pivot_env >= 0 ? pivot_env == 2 : opt.agg_pivot && (it / 8) % 2 == 1;
  if (pivot_max > 0.0) opt.agg_pivot_max = pivot_max;
  // Sparsify's rows combined by |lambda| > 1 divided (T-0159; the default since T-0427, the mix keeps both settings):
  // MILP_SPARSIFY_TOL=0|1 sets it in every case; else on in every other run of eight cases (cases 8..15 of every 16:
  // with either setting of threshold pivoting).
  static const int sptol_env = [] { const char* v = std::getenv("MILP_SPARSIFY_TOL"); return v ? std::atoi(v) : -1; }();
  opt.sparsify_tol = sptol_env >= 0 ? sptol_env != 0 : (it / 8) % 2 == 1;
  // A singleton row's continuous bound widened by its sides' rounding (T-0365; the default since T-0381, the mix keeps
  // both settings): MILP_SINGLETON_CARRY=0 / 1 sets it in every case; else on in cases 64..127 of every 128 (with
  // either setting of the steps mixed here).
  static const int scarry_env = [] { const char* v = std::getenv("MILP_SINGLETON_CARRY"); return v ? std::atoi(v) != 0 : -1; }();
  opt.singleton_carry = scarry_env >= 0 ? scarry_env != 0 : (it / 64) % 2 == 1;
  // A coefficient cancelled to within 1e-9 kept when dropping it relaxes its row by more than 1e-9 (T-0300; the
  // default since T-0323, the mix keeps both settings):
  // MILP_SUBST_DROP_CAP=0 / 1 sets it in every case; else on in cases 16..31 of every 32 (with either setting of
  // sparsify_tol and of threshold pivoting).
  static const int dropcap_env = [] { const char* v = std::getenv("MILP_SUBST_DROP_CAP"); return v ? std::atoi(v) != 0 : -1; }();
  opt.subst_drop_cap = dropcap_env >= 0 ? dropcap_env != 0 : (it / 16) % 2 == 1;
  // A continuous implied bound not applied when the row's carry reaches the old bound (T-0362; the default since
  // T-0381, the mix keeps both settings): MILP_PRESOLVE_CARRY_GAIN=0 / 1 sets it in every case; else on in cases
  // 32..63 of every 64 (with either setting of the steps mixed above).
  static const int carry_env = [] { const char* v = std::getenv("MILP_PRESOLVE_CARRY_GAIN"); return v ? std::atoi(v) != 0 : -1; }();
  opt.carry_gain = carry_env >= 0 ? carry_env != 0 : (it / 32) % 2 == 1;
  // No lift of a row redundant within its row_tol (T-0378; the default since T-0476, the mix keeps both settings):
  // MILP_LIFT_CARRY=0 / 1 sets it in every case; else on in cases 128..255 of every 256 (with either setting of
  // singleton_carry, carry_gain and the steps mixed above, lift_live among them).
  static const int liftcarry_env = [] { const char* v = std::getenv("MILP_LIFT_CARRY"); return v ? std::atoi(v) != 0 : -1; }();
  opt.lift_carry = liftcarry_env >= 0 ? liftcarry_env != 0 : (it / 128) % 2 == 1;
  // Parallel rows with crossed sides kept apart when their exact sides do not cross (T-0372, opt-in):
  // MILP_PARALLEL_CROSS=0 / 1 sets it in every case; else on in cases 256..511 of every 512 (with either setting of
  // lift_carry and the steps mixed above).
  static const int pcross_env = [] { const char* v = std::getenv("MILP_PARALLEL_CROSS"); return v ? std::atoi(v) != 0 : -1; }();
  opt.parallel_cross = pcross_env >= 0 ? pcross_env != 0 : (it / 256) % 2 == 1;
  // One-of group bounds read with their rows' tolerance (T-0373; the default since T-0456, the mix keeps both
  // settings): MILP_GROUP_TOL=0 / 1 sets it in every case; else on in cases 512..1023 of every 1024 (with either
  // setting of parallel_cross and the steps mixed above).
  static const int gtol_env = [] { const char* v = std::getenv("MILP_GROUP_TOL"); return v ? std::atoi(v) != 0 : -1; }();
  opt.group_tol = gtol_env >= 0 ? gtol_env != 0 : (it / 512) % 2 == 1;
  // An equation multiplied into other rows at the side nearest its exact side (T-0385, opt-in): MILP_SIDE_EXACT=0 / 1
  // sets it in every case; else on in cases 1024..2047 of every 2048 (with either setting of group_tol and the steps
  // mixed above).
  static const int sexact_env = [] { const char* v = std::getenv("MILP_SIDE_EXACT"); return v ? std::atoi(v) != 0 : -1; }();
  opt.side_exact = sexact_env >= 0 ? sexact_env != 0 : (it / 1024) % 2 == 1;
  // A side taken from the dropped parallel row given back its rounding (T-0396; the default since T-0413, the mix
  // keeps both settings): MILP_PARALLEL_CARRY=0 / 1 sets it in every case; else on in cases 2048..4095 of every 4096
  // (with either setting of side_exact and the steps mixed above).
  static const int pcarry_env = [] { const char* v = std::getenv("MILP_PARALLEL_CARRY"); return v ? std::atoi(v) != 0 : -1; }();
  opt.parallel_carry = pcarry_env >= 0 ? pcarry_env != 0 : (it / 2048) % 2 == 1;
  // A side a fixing left tighter than its exact side moved out to it (T-0412; the default since T-0413, the mix keeps
  // both settings): MILP_FIX_SIDE_EXACT=0 / 1 sets it in every case; else on in cases 4096..8191 of every 8192 (with
  // either setting of parallel_carry and the steps mixed above).
  static const int fsexact_env = [] { const char* v = std::getenv("MILP_FIX_SIDE_EXACT"); return v ? std::atoi(v) != 0 : -1; }();
  opt.fix_side_exact = fsexact_env >= 0 ? fsexact_env != 0 : (it / 4096) % 2 == 1;
  // An implied integer not flagged when its rounding moves a row by more than 1e-9 (T-0375; the default since T-0413,
  // the mix keeps both settings): MILP_IMPLINT_ROWDIST=0 / 1 sets it in every case; else on in cases 8192..16383 of
  // every 16384 (with either setting of fix_side_exact and the steps mixed above).
  static const int irow_env = [] { const char* v = std::getenv("MILP_IMPLINT_ROWDIST"); return v ? std::atoi(v) != 0 : -1; }();
  opt.implied_int_row_dist = irow_env >= 0 ? irow_env != 0 : (it / 8192) % 2 == 1;
  // Probing's continuous bounds read with their rows' carry (T-0370; the default since T-0423, the mix keeps both
  // settings): MILP_PROBE_CARRY=0 / 1 sets it in every case; else on where an odd number of the four above (side_exact
  // .. implied_int_row_dist, bits 1024..8192) are on: about half the cases below 12000 (a next bit, 16384, would not
  // be reached), with either setting of each of them.
  static const int probecarry_env = [] { const char* v = std::getenv("MILP_PROBE_CARRY"); return v ? std::atoi(v) != 0 : -1; }();
  opt.probe_carry = probecarry_env >= 0 ? probecarry_env != 0 : ((it / 1024) ^ (it / 2048) ^ (it / 4096) ^ (it / 8192)) % 2 == 1;
  // A forcing row whose slack another row would pay for is not forced (T-0371; 3 is the default since T-0501, the mix
  // keeps every setting): MILP_FORCING_LOCKS=0..3 sets it in every case; else on where an odd number of bits
  // 256..2048 are set (about half the cases, with either setting of each step above), as 1 (T-0371's), 2 (T-0431's)
  // or 3 (T-0493's) where none, one or both of the bits 32 and 64 are set.
  static const int flocks_env = [] { const char* v = std::getenv("MILP_FORCING_LOCKS"); return v ? std::atoi(v) : -1; }();
  const bool flocks_mix = ((it / 256) ^ (it / 512) ^ (it / 1024) ^ (it / 2048)) % 2 == 1;
  opt.forcing_locks = flocks_env >= 0 ? flocks_env : !flocks_mix ? 0 : 1 + (it / 32) % 2 + (it / 64) % 2;
  // The recorded rounding of a side as stored (T-0485, default on; arm64): MILP_SIDE_RECORD=0..3 sets it in every
  // case; else on (both parts, 3) where an odd number of bits 16, 256 and 4096 are set (about half the cases, with
  // either setting of subst_drop_cap, parallel_cross, fix_side_exact and the steps mixed above).
  static const int srecord_env = [] { const char* v = std::getenv("MILP_SIDE_RECORD"); return v ? std::atoi(v) & 3 : -1; }();
  opt.side_record = srecord_env >= 0 ? srecord_env : ((it / 16) ^ (it / 256) ^ (it / 4096)) % 2 == 1 ? 3 : 0;
  // A side widened by its recorded rounding before propagation makes it a continuous column's bound (T-0520, opt-in):
  // MILP_PROP_SIDE_CARRY=0 / 1 sets it in every case; else on where an odd number of bits 64, 512 and 8192 are set
  // (about half the cases, with either setting of singleton_carry, group_tol, side_exact and the steps mixed above).
  static const int pside_env = [] { const char* v = std::getenv("MILP_PROP_SIDE_CARRY"); return v ? std::atoi(v) != 0 : -1; }();
  opt.prop_side_carry = pside_env >= 0 ? pside_env != 0 : ((it / 64) ^ (it / 512) ^ (it / 8192)) % 2 == 1;
  // No sparsify combination that leaves only the round-off of two near-parallel rows (T-0540; the default since
  // T-0552): MILP_SPARSIFY_PARALLEL=0 / 1 sets it in every case; else on where an odd number of bits 4, 32 and 2048
  // are set (about half the cases, with either setting of sparsify_protect, carry_gain, parallel_carry and the steps
  // mixed above; off is the retired default, tools/fuzz_compare.py's RETIRED).
  static const int spar_env = [] { const char* v = std::getenv("MILP_SPARSIFY_PARALLEL"); return v ? std::atoi(v) != 0 : -1; }();
  opt.sparsify_parallel = spar_env >= 0 ? spar_env != 0 : ((it / 4) ^ (it / 32) ^ (it / 2048)) % 2 == 1;
  // An aggregation's continuous bounds widened by their rounding (T-0537, default since T-0549): MILP_AGG_ROUND=0 / 1
  // sets it in every case; else on where an odd number of bits 4, 128 and 2048 are set (about half the cases, with either setting
  // of agg_pivot, lift_carry, parallel_carry and the steps mixed above).
  // Its error-free form (agg_round_exact, MILP_AGG_ROUND=2; T-0584, opt-in): set by MILP_AGG_ROUND too (2 on, 0 / 1
  // off); else on in the cases with agg_round where an odd number of bits 8, 128 and 8192 are set (about half of them;
  // not side_nearest's bits below, so that each is drawn without the other).
  static const int aground_env = [] { const char* v = std::getenv("MILP_AGG_ROUND"); return v ? std::atoi(v) : -1; }();
  opt.agg_round = aground_env >= 0 ? aground_env != 0 : ((it / 4) ^ (it / 128) ^ (it / 2048)) % 2 == 1;
  opt.agg_round_exact =
      aground_env >= 0 ? aground_env == 2 : opt.agg_round && ((it / 8) ^ (it / 128) ^ (it / 8192)) % 2 == 1;
  // Probing's continuous bounds allow only the rounding of the row's carry, with probe_carry (T-0522; the default
  // since T-0570): MILP_PROBE_CARRY_ROUND=0 / 1 sets it in every case; else on where an odd number of bits 8, 32 and
  // 4096 are set (about half the cases, with either setting of probe_carry, sparsify_tol, carry_gain, fix_side_exact,
  // sparsify_parallel, agg_round and the steps mixed above; off is the retired default, tools/fuzz_compare.py's
  // RETIRED).
  static const int pround_env = [] { const char* v = std::getenv("MILP_PROBE_CARRY_ROUND"); return v ? std::atoi(v) != 0 : -1; }();
  opt.probe_carry_round = pround_env >= 0 ? pround_env != 0 : ((it / 8) ^ (it / 32) ^ (it / 4096)) % 2 == 1;
  // Merged parallel continuous columns' bounds widened by their rounding (T-0545, default since T-0602):
  // MILP_PARCOL_ROUND=0 / 1 sets it in every case; else on where an odd number of bits 2, 256 and 8192 are set (about
  // half the cases, with either setting of agg_round, probe_carry_round and the steps mixed above; off is the retired
  // default, tools/fuzz_compare.py's RETIRED).
  static const int pcround_env = [] { const char* v = std::getenv("MILP_PARCOL_ROUND"); return v ? std::atoi(v) != 0 : -1; }();
  opt.parcol_round = pcround_env >= 0 ? pcround_env != 0 : ((it / 2) ^ (it / 256) ^ (it / 8192)) % 2 == 1;
  // A substituted side stored nearest its exact side, the record moved by the step (T-0603; the default since
  // T-0611): MILP_SIDE_NEAREST=0 / 1 sets it in every case; else on where an odd number of bits 2, 128 and 1024 are
  // set (about half the cases, with either setting of side_record, side_exact, lift_carry, parcol_round and the steps
  // mixed above; off is the retired default, tools/fuzz_compare.py's RETIRED).
  static const int snear_env = [] { const char* v = std::getenv("MILP_SIDE_NEAREST"); return v ? std::atoi(v) != 0 : -1; }();
  opt.side_nearest = snear_env >= 0 ? snear_env != 0 : ((it / 2) ^ (it / 128) ^ (it / 1024)) % 2 == 1;
  // A continuous dual bound's margin widened by the activity snapshot's rounding (T-0607, default since T-0602):
  // MILP_DUALBD_ERR=0 / 1 sets it in every case; else on where an odd number of bits 16, 512 and 4096 are set (about
  // half the cases, with either setting of dual_bound_row_eps, side_record, parcol_round, side_nearest and the steps
  // mixed above; off is the retired default, tools/fuzz_compare.py's RETIRED).
  static const int dberr_env = [] { const char* v = std::getenv("MILP_DUALBD_ERR"); return v ? std::atoi(v) != 0 : -1; }();
  opt.dual_bound_err = dberr_env >= 0 ? dberr_env != 0 : ((it / 16) ^ (it / 512) ^ (it / 4096)) % 2 == 1;
  // The exact sides after a pass of fixings (T-0683; 2 is the default since T-0830): MILP_FIXED_SIDE_EXACT=0 / 1 / 2
  // sets it in every case; else on where an odd number of bits 2, 32 and 512 are set (about half the cases, with either
  // setting of carry_gain, group_tol, side_exact, fix_side_exact, forcing_exact and the other steps mixed here), and at 2
  // (T-0724) in those of them with an odd number of bits 16, 128 and 1024 (0 is the retired default,
  // tools/fuzz_compare.py's RETIRED).
  static const int fixed_env = std::getenv("MILP_FIXED_SIDE_EXACT") ? fixed_side_exact_level() : -1;
  const bool fixed_on = ((it / 2) ^ (it / 32) ^ (it / 512)) % 2 == 1, fixed_two = ((it / 16) ^ (it / 128) ^ (it / 1024)) % 2 == 1;
  opt.fixed_side_exact = fixed_env >= 0 ? fixed_env : fixed_on ? (fixed_two ? 2 : 1) : 0;
  // A dropped parallel equation merged at its exact side (T-0708, default since T-0830): MILP_PARALLEL_EQ=0 / 1 sets
  // it in every case; else on where an odd number of bits 8, 64 and 512 are set (about half the cases, with either
  // setting of parallel_cross, parallel_carry, side_exact, fix_side_exact and the steps mixed above; off is the retired
  // default, tools/fuzz_compare.py's RETIRED).
  static const int peq_env = [] { const char* v = std::getenv("MILP_PARALLEL_EQ"); return v ? std::atoi(v) != 0 : -1; }();
  opt.parallel_equation = peq_env >= 0 ? peq_env != 0 : ((it / 8) ^ (it / 64) ^ (it / 512)) % 2 == 1;
  // A singleton row's continuous bound rounded outward (T-0705, default since T-0938): MILP_SINGLETON_OUT=0 / 1 sets it
  // in every case; else on where an odd number of bits 16, 64 and 2048 are set (about half the cases, with either
  // setting of singleton_carry, agg_round and the steps mixed above; off is the retired default,
  // tools/fuzz_compare.py's RETIRED).
  static const int sout_env = [] {
    const char* v = std::getenv("MILP_SINGLETON_OUT");
    return v ? std::atoi(v) != 0 : -1;
  }();
  opt.singleton_out = sout_env >= 0 ? sout_env != 0 : ((it / 16) ^ (it / 64) ^ (it / 2048)) % 2 == 1;
  // The dominated-column step's quotients moved out by their rows' rounding (T-0703, default since T-0830):
  // MILP_DOM_CARRY=0 / 1 sets it in every case; else on where an odd number of bits 4, 256 and 1024 are set (about half
  // the cases, with either setting of agg_pivot, parallel_cross, side_exact, dual_bound_err and the steps mixed above;
  // off is the retired default, tools/fuzz_compare.py's RETIRED).
  static const int domcarry_env = [] { const char* v = std::getenv("MILP_DOM_CARRY"); return v ? std::atoi(v) != 0 : -1; }();
  opt.dominated_carry = domcarry_env >= 0 ? domcarry_env != 0 : ((it / 4) ^ (it / 256) ^ (it / 1024)) % 2 == 1;
  // The same without the fixed columns' tolerance (T-0858, default since T-0830; acts only with dominated_carry):
  // MILP_DOM_CARRY_ROUND=0 / 1 sets it in every case; else on where an odd number of bits 32, 128 and 4096 are set
  // (about half the cases, with either setting of dominated_carry, probe_carry_round, singleton_out and the steps mixed
  // here; off is the retired default, tools/fuzz_compare.py's RETIRED).
  static const int domround_env = [] {
    const char* v = std::getenv("MILP_DOM_CARRY_ROUND");
    return v ? std::atoi(v) != 0 : -1;
  }();
  opt.dominated_carry_round = domround_env >= 0 ? domround_env != 0 : ((it / 32) ^ (it / 128) ^ (it / 4096)) % 2 == 1;
  // A forcing row's slack without the rounding of its activity and side (T-0706, default since T-0830):
  // MILP_FORCING_EXACT=0 / 1 sets it in every case; else on where an odd number of bits 4, 64 and 1024 are set (about
  // half the cases, with either setting of forcing_locks, side_record, dual_bound_err and the steps mixed above; off is
  // the retired default, tools/fuzz_compare.py's RETIRED).
  static const int fexact_env = [] { const char* v = std::getenv("MILP_FORCING_EXACT"); return v ? std::atoi(v) != 0 : -1; }();
  opt.forcing_exact = fexact_env >= 0 ? fexact_env != 0 : ((it / 4) ^ (it / 64) ^ (it / 1024)) % 2 == 1;
  // A row missed beyond the absolute tolerance is infeasible (T-0726, default since T-0938): MILP_ROW_INFEAS_ABS=0 / 1
  // sets it in every case; else on where an odd number of bits 8, 128 and 2048 are set (about half the cases, with
  // either setting of forcing_exact, forcing_locks, redundant_abs and the steps mixed above; off is the retired default,
  // tools/fuzz_compare.py's RETIRED).
  static const int rinf_env = [] { const char* v = std::getenv("MILP_ROW_INFEAS_ABS"); return v ? std::atoi(v) != 0 : -1; }();
  opt.row_infeas_abs = rinf_env >= 0 ? rinf_env != 0 : ((it / 8) ^ (it / 128) ^ (it / 2048)) % 2 == 1;
  // Cancelled coefficients and costs that are data stay (T-0750, opt-in): MILP_SUBST_EXACT=0 / 1 sets it in every case;
  // else on where an odd number of bits 8, 32 and 1024 are set (about half the cases, with either setting of
  // agg_round_exact, whose record it shares, side_record, agg_pivot and the other steps mixed here).
  static const int substx_env = [] { const char* v = std::getenv("MILP_SUBST_EXACT"); return v ? std::atoi(v) != 0 : -1; }();
  opt.subst_exact = substx_env >= 0 ? substx_env != 0 : ((it / 8) ^ (it / 32) ^ (it / 1024)) % 2 == 1;
  // A fixed continuous column's own rounding error in its rows' records (T-0756, default since T-0830):
  // MILP_FIXED_VALUE_ERR=0 / 1 sets it in every case; else on where an odd number of bits 4, 16 and 8192 are set (about
  // half the cases, with either setting of fixed_side_exact, implied_margin, agg_round and the other steps mixed here;
  // off is the retired default, tools/fuzz_compare.py's RETIRED).
  static const int fverr_env = [] { const char* v = std::getenv("MILP_FIXED_VALUE_ERR"); return v ? std::atoi(v) != 0 : -1; }();
  opt.fixed_value_err = fverr_env >= 0 ? fverr_env != 0 : ((it / 4) ^ (it / 16) ^ (it / 8192)) % 2 == 1;
  // An implied bound taken at the integer next to it only where the row proves it (T-0729, opt-in):
  // MILP_IMPLIED_MARGIN=0 / 1 sets it in every case; else on where an odd number of bits 2, 64 and 4096 are set (about
  // half the cases, with either setting of prop_side_carry, carry_gain, agg_round and the steps mixed above).
  static const int imarg_env = [] { const char* v = std::getenv("MILP_IMPLIED_MARGIN"); return v ? std::atoi(v) != 0 : -1; }();
  opt.implied_margin = imarg_env >= 0 ? imarg_env != 0 : ((it / 2) ^ (it / 64) ^ (it / 4096)) % 2 == 1;
  // What a row's stored coefficients leave out, at its columns' present bounds (T-0772, default since T-0830):
  // MILP_COEF_ERR_RANGE=0 / 1 sets it in every case; else on where an odd number of bits 2, 128 and 8192 are set (about
  // half the cases, with either setting of fixed_value_err, implied_margin, side_nearest and the other steps mixed here;
  // off is the retired default, tools/fuzz_compare.py's RETIRED).
  static const int cerange_env = [] { const char* v = std::getenv("MILP_COEF_ERR_RANGE"); return v ? std::atoi(v) != 0 : -1; }();
  opt.coef_err_range = cerange_env >= 0 ? cerange_env != 0 : ((it / 2) ^ (it / 128) ^ (it / 8192)) % 2 == 1;
  // A singleton row on an integer column kept while an end of the domain misses it (T-0809, opt-in):
  // MILP_SINGLETON_INT=0 / 1 sets it in every case; else on where an odd number of bits 8, 256 and 4096 are set (about
  // half the cases, with either setting of redundant_abs, implied_abs, fixed_side_exact and the other steps mixed here).
  static const int sint_env = [] { const char* v = std::getenv("MILP_SINGLETON_INT"); return v ? std::atoi(v) != 0 : -1; }();
  opt.singleton_int = sint_env >= 0 ? sint_env != 0 : ((it / 8) ^ (it / 256) ^ (it / 4096)) % 2 == 1;
  // A near copy of an equation replaced by their exact difference (T-0851, opt-in): MILP_COPY_DIFF=0 / 1 sets it in every
  // case; else on where an odd number of bits 8, 256 and 8192 are set (about half the cases, with either setting of
  // subst_exact, sparsify_parallel, parallel_equation and the other steps mixed here).
  static const int copydiff_env = [] { const char* v = std::getenv("MILP_COPY_DIFF"); return v ? std::atoi(v) != 0 : -1; }();
  opt.copy_diff = copydiff_env >= 0 ? copydiff_env != 0 : ((it / 8) ^ (it / 256) ^ (it / 8192)) % 2 == 1;
  // Last-bit copies of an equation that differ from it in one term (T-0860, opt-in): MILP_COPY_DIFF_LAST=0 / 1 sets it in
  // every case; else on where an odd number of bits 4, 64 and 8192 are set (about half the cases, with either setting of
  // copy_diff, subst_exact and the other steps mixed here).
  static const int copylast_env = [] { const char* v = std::getenv("MILP_COPY_DIFF_LAST"); return v ? std::atoi(v) != 0 : -1; }();
  opt.copy_diff_last = copylast_env >= 0 ? copylast_env != 0 : ((it / 4) ^ (it / 64) ^ (it / 8192)) % 2 == 1;
  // Cancelled coefficients judged by their exact values (T-0861; the default since T-0867): MILP_SUBST_ROUNDOFF=0 / 1
  // sets it in every case; else on where an odd number of bits 4, 512 and 8192 are set (about half the cases, with
  // either setting of subst_exact, subst_drop_cap, agg_round and the other steps mixed here; off is the retired default,
  // tools/fuzz_compare.py's RETIRED).
  static const int sround_env = [] { const char* v = std::getenv("MILP_SUBST_ROUNDOFF"); return v ? std::atoi(v) != 0 : -1; }();
  opt.subst_roundoff = sround_env >= 0 ? sround_env != 0 : ((it / 4) ^ (it / 512) ^ (it / 8192)) % 2 == 1;
  // Binaries that the input's equations decide modulo two (T-0737, on by default since T-0898): MILP_PARITY_FIX=0 / 1
  // sets it in every case; else on where an odd number of bits 2, 64 and 2048 are set (about half the cases). Few models
  // here have such rows: the scan is what this covers; tests/test_parity_fix.cpp and tools/adversary.sh parity have the
  // systems.
  static const int parity_env = [] { const char* v = std::getenv("MILP_PARITY_FIX"); return v ? std::atoi(v) != 0 : -1; }();
  opt.parity_fix = parity_env >= 0 ? parity_env != 0 : ((it / 2) ^ (it / 64) ^ (it / 2048)) % 2 == 1;
  // parallel_carry's given-back side rounded outward (T-0873, default since T-0938): MILP_PARALLEL_CARRY_OUT=0 / 1 sets
  // it in every case; else on where an odd number of bits 16, 32 and 256 are set (about half the cases, with either
  // setting of parallel_carry, parallel_cross, parallel_equation and the other steps mixed here; it acts only with
  // parallel_carry; off is the retired default, tools/fuzz_compare.py's RETIRED).
  static const int pcout_env = [] { const char* v = std::getenv("MILP_PARALLEL_CARRY_OUT"); return v ? std::atoi(v) != 0 : -1; }();
  opt.parallel_carry_out = pcout_env >= 0 ? pcout_env != 0 : ((it / 16) ^ (it / 32) ^ (it / 256)) % 2 == 1;
  // Probing's continuous bounds returned without slack where exact (T-0872, opt-in): MILP_PROBE_EXACT_BOUNDS=0 / 1 sets
  // it in every case; else on where an odd number of bits 16, 128 and 512 are set (about half the cases, with either
  // setting of probe_exact_slack, which it needs, probe_carry_round and the other steps mixed here).
  static const int pxb_env = [] { const char* v = std::getenv("MILP_PROBE_EXACT_BOUNDS"); return v ? std::atoi(v) != 0 : -1; }();
  opt.probe_exact_bounds = pxb_env >= 0 ? pxb_env != 0 : ((it / 16) ^ (it / 128) ^ (it / 512)) % 2 == 1;
  // A cost cancelled only within its steps' rounding (T-0946, opt-in): MILP_COST_CANCEL_ROUND=0 / 1 sets it in every
  // case; else on where an odd number of bits 2, 16 and 4096 are set (about half the cases, with either setting of
  // subst_exact, whose cancelled_data it asks, subst_roundoff and the other steps mixed here).
  static const int ccround_env = [] {
    const char* v = std::getenv("MILP_COST_CANCEL_ROUND");
    return v ? std::atoi(v) != 0 : -1;
  }();
  opt.cost_cancel_round = ccround_env >= 0 ? ccround_env != 0 : ((it / 2) ^ (it / 16) ^ (it / 4096)) % 2 == 1;
  // The exact rows' sides next to the coefficients' roundings (T-0926, opt-in; acts only with subst_roundoff):
  // MILP_EXACT_SIDE_RECORD=0 / 1 sets it in every case; else on where an odd number of bits 16, 64 and 8192 are set
  // (about half the cases, with either setting of subst_roundoff, side_nearest, coef_err_range and the other steps mixed
  // here).
  static const int xside_env = [] {
    const char* v = std::getenv("MILP_EXACT_SIDE_RECORD");
    return v ? std::atoi(v) != 0 : -1;
  }();
  opt.exact_side_record = xside_env >= 0 ? xside_env != 0 : ((it / 16) ^ (it / 64) ^ (it / 8192)) % 2 == 1;
  // Variable bounds merged over cliques (T-0967; 1 since T-1210): MILP_VI_AGG=0 / 1 / 2 sets the level in every case; else on
  // where an odd number of bits 2, 32 and 1024 are set, with binary targets too (2) for an odd number of 16, 256 and 8192.
  static const int viagg_env = [] { const char* v = std::getenv("MILP_VI_AGG"); return v ? std::clamp(std::atoi(v), 0, 2) : -1; }();
  const bool agg_on = ((it / 2) ^ (it / 32) ^ (it / 1024)) % 2 == 1, agg_two = ((it / 16) ^ (it / 256) ^ (it / 8192)) % 2 == 1;
  opt.vi_agg = viagg_env >= 0 ? viagg_env : agg_on ? (agg_two ? 2 : 1) : 0;
  // Rows propagated with variable implications (T-0967, opt-in): MILP_VI_PROP=0 to 3 sets the level in every case; else
  // each level in a quarter of the cases: 2 for an odd number of bits 8, 512 and 2048, plus 1 for one of 4, 128 and 8192.
  static const int viprop_env = [] { const char* v = std::getenv("MILP_VI_PROP"); return v ? std::clamp(std::atoi(v), 0, 3) : -1; }();
  opt.vi_prop = viprop_env >= 0 ? viprop_env
                                : 2 * (((it / 8) ^ (it / 512) ^ (it / 2048)) % 2) + ((it / 4) ^ (it / 128) ^ (it / 8192)) % 2;
  // Binary targets merged once before probing (T-1046, on since T-1210; idle beside vi_agg = 2): MILP_VI_BINARY_EARLY=0 / 1
  // sets it in every case; else on where an odd number of bits 8, 64 and 1024 are set (about half the cases).
  static const int viearly_env = [] { const char* v = std::getenv("MILP_VI_BINARY_EARLY"); return v ? std::atoi(v) != 0 : -1; }();
  opt.vi_binary_early = viearly_env >= 0 ? viearly_env != 0 : ((it / 8) ^ (it / 64) ^ (it / 1024)) % 2 == 1;
  // Interchangeable items merged (T-0962, on since T-0993): MILP_MERGE_ITEMS=0 / 1 sets it in every case; else on where an odd
  // number of bits 4, 32 and 512 are set (about half the cases). Outside presolve_random_items few models here
  // have such rows: there mostly the scan is covered.
  static const int items_env = [] { const char* v = std::getenv("MILP_MERGE_ITEMS"); return v ? std::atoi(v) != 0 : -1; }();
  opt.merge_items = items_env >= 0 ? items_env != 0 : ((it / 4) ^ (it / 32) ^ (it / 512)) % 2 == 1;
  // Rows for complete groups of products (T-1050, opt-in): MILP_PRODUCT_PARTITION=0 to 3 sets the level in every case;
  // else on where an odd number of bits 16, 64 and 1024 are set, at levels 1, 2 and 3 in turn (T-1299). Few models here
  // have products over exactly-one rows: mostly the scan is what this covers; tests/test_product_partition.cpp has them.
  static const int products_env = [] {
    const char* v = std::getenv("MILP_PRODUCT_PARTITION");
    return v ? std::clamp(std::atoi(v), 0, 3) : -1;
  }();
  opt.product_partition = products_env >= 0 ? products_env
                          : ((it / 16) ^ (it / 64) ^ (it / 1024)) % 2 == 1 ? 1 + (it / 2) % 3 : 0;
  // Equations over integers that contradict each other modulo two (T-1337; 2 since T-1422): MILP_PARITY_INFEAS=0 to 2 sets it
  // in every case; else on where an odd number of bits 8, 16 and 256 are set (about half the cases), with bit 2 also with the
  // inequalities that are tight by counting (2; T-1411). Few models here have some: tests/test_parity_infeas.cpp has them.
  static const int refute_env = [] {
    const char* v = std::getenv("MILP_PARITY_INFEAS");
    return v ? std::clamp(std::atoi(v), 0, 2) : -1;
  }();
  opt.parity_infeas = refute_env >= 0 ? refute_env : ((it / 8) ^ (it / 16) ^ (it / 256)) % 2 == 1 ? 1 + (it / 2) % 2 : 0;
  // Bounds from rows that differ in one column (T-1417, opt-in): MILP_NEAR_ROWS=0 / 1 sets it in every case; else on where
  // an odd number of bits 4, 16 and 2048 are set (about half the cases). Few models here have such rows:
  // tests/test_near_rows.cpp has them.
  static const int nearrows_env = [] { const char* v = std::getenv("MILP_NEAR_ROWS"); return v ? std::atoi(v) != 0 : -1; }();
  opt.near_rows = nearrows_env >= 0 ? nearrows_env != 0 : ((it / 4) ^ (it / 16) ^ (it / 2048)) % 2 == 1;
  // Coefficients tightened to no less than their gap (T-1089): MILP_COEF_TIGHT_ROUND=0 / 1 sets it in every case;
  // else on where an odd number of bits 32, 512 and 2048 are set (about half the cases).
  static const int ctround_env = [] { const char* v = std::getenv("MILP_COEF_TIGHT_ROUND"); return v ? std::atoi(v) != 0 : -1; }();
  opt.coef_tight_round = ctround_env >= 0 ? ctround_env != 0 : ((it / 32) ^ (it / 512) ^ (it / 2048)) % 2 == 1;
  // Probing's liftings against the symmetry (T-1311): MILP_LIFT_SYM=0 to 3 sets it in every case; else on where an odd
  // number of bits 2, 512 and 4096 are set (about half the cases), at 2 (T-1321) with bit 8; 3 (T-1322; the default since
  // T-1389) only by the variable and in the cases at the defaults. Few models here have a group of 100 or more: mostly the
  // choice is what this covers; tests/test_lift_symmetry.cpp has the models where it acts.
  static const int liftsym_env = [] {
    const char* e = std::getenv("MILP_LIFT_SYM");
    const int v = e ? std::atoi(e) : -1;
    return !e || v == 2 || v == 3 ? v : v != 0;  // as PresolveOptions::from_env reads it
  }();
  opt.lift_sym = liftsym_env >= 0 ? liftsym_env : ((it / 2) ^ (it / 512) ^ (it / 4096)) % 2 == 1 ? 1 + (it / 8) % 2 : 0;
  // Free continuous columns (T-1369; the default 3 since T-1389): MILP_FREE_COLS=0 to 3 sets it in every case; else on
  // where an odd number of bits 32, 256 and 8192 are set (about half the cases): both rules in half of these, each alone
  // in a quarter. Rule 1 needs an equation with free columns and an integer of a large coefficient:
  // random_free_column_model has them.
  static const int freecols_env = [] {
    const char* v = std::getenv("MILP_FREE_COLS");
    return v && *v ? std::clamp(std::atoi(v), 0, 3) : -1;
  }();
  opt.free_cols = freecols_env >= 0                                    ? freecols_env
                  : ((it / 32) ^ (it / 256) ^ (it / 8192)) % 2 == 0 ? 0
                  : it / 2 % 2 == 1                                 ? 3
                                                                    : 1 + it / 4 % 2;
  return opt;
}

// One switch of the presolve at a value other than its default, for the single-switch share of the fuzz
// (fuzz_case_options). env: the variable that sets it; a fuzz run with the variable set keeps the run's value.
struct SingleSwitch {
  const char* env;
  void (*set)(PresolveOptions&);
};

const SingleSwitch kSingleSwitches[] = {
    {nullptr, [](PresolveOptions& o) { o.substitution_bounded = true; }},
    {nullptr, [](PresolveOptions& o) { o.probing_cliques = true; }},
    {nullptr, [](PresolveOptions& o) { o.sparsify = false; }},
    {nullptr, [](PresolveOptions& o) { o.sparsify_protect = false; }},
    {nullptr, [](PresolveOptions& o) { o.magnitude_shift = false; }},
    {"MILP_INT_DIV", [](PresolveOptions& o) { o.int_divisors = false; }},
    {"MILP_KEEP_MEMBERS", [](PresolveOptions& o) { o.keep_members = false; }},
    {"MILP_LIFT_LIVE", [](PresolveOptions& o) { o.lift_live = false; }},
    {"MILP_LIFT_DYADIC", [](PresolveOptions& o) { o.lift_dyadic = true; }},
    {"MILP_LIFT_CARRY", [](PresolveOptions& o) { o.lift_carry = false; }},
    {"MILP_UNIT_ROWS", [](PresolveOptions& o) { o.unit_rows = true; }},
    {"MILP_DOMCOL_RESUME", [](PresolveOptions& o) { o.dominated_resume = true, o.dominated_resume_work = 10; }},
    {"MILP_PROBE_EXACT_SLACK", [](PresolveOptions& o) { o.probe_exact_slack = 0; }},
    {"MILP_PROBE_EXACT_SLACK", [](PresolveOptions& o) { o.probe_exact_slack = 1; }},
    {"MILP_PROBE_CARRY", [](PresolveOptions& o) { o.probe_carry = false; }},
    {"MILP_PROBE_CARRY_ROUND", [](PresolveOptions& o) { o.probe_carry_round = false; }},
    {"MILP_DUALBD_ROWEPS", [](PresolveOptions& o) { o.dual_bound_row_eps = false; }},
    {"MILP_DUALBD_ERR", [](PresolveOptions& o) { o.dual_bound_err = false; }},
    // The seven of T-0830 at their retired defaults (on, and 2, since T-0830).
    {"MILP_DOM_CARRY", [](PresolveOptions& o) { o.dominated_carry = false; }},
    {"MILP_DOM_CARRY_ROUND", [](PresolveOptions& o) { o.dominated_carry_round = false; }},
    {"MILP_REDUNDANT_ABS", [](PresolveOptions& o) { o.redundant_abs = true; }},
    {"MILP_IMPLIED_ABS", [](PresolveOptions& o) { o.implied_abs = true; }},
    {"MILP_AGG_PIVOT", [](PresolveOptions& o) { o.agg_pivot = false; }},
    {"MILP_AGG_PIVOT", [](PresolveOptions& o) { o.agg_pivot_bound = false; }},
    {"MILP_AGG_ROUND", [](PresolveOptions& o) { o.agg_round = false; }},
    {"MILP_AGG_ROUND", [](PresolveOptions& o) { o.agg_round = true, o.agg_round_exact = true; }},
    {"MILP_PARCOL_ROUND", [](PresolveOptions& o) { o.parcol_round = false; }},
    {"MILP_SPARSIFY_TOL", [](PresolveOptions& o) { o.sparsify_tol = false; }},
    {"MILP_SPARSIFY_PARALLEL", [](PresolveOptions& o) { o.sparsify_parallel = false; }},
    {"MILP_SINGLETON_CARRY", [](PresolveOptions& o) { o.singleton_carry = false; }},
    {"MILP_SINGLETON_OUT", [](PresolveOptions& o) { o.singleton_out = false; }},  // the default before T-0938
    {"MILP_SINGLETON_INT", [](PresolveOptions& o) { o.singleton_int = true; }},
    {"MILP_SUBST_DROP_CAP", [](PresolveOptions& o) { o.subst_drop_cap = false; }},
    {"MILP_PRESOLVE_CARRY_GAIN", [](PresolveOptions& o) { o.carry_gain = false; }},
    {"MILP_PARALLEL_CROSS", [](PresolveOptions& o) { o.parallel_cross = true; }},
    {"MILP_GROUP_TOL", [](PresolveOptions& o) { o.group_tol = false; }},
    {"MILP_SIDE_EXACT", [](PresolveOptions& o) { o.side_exact = true; }},
    {"MILP_PARALLEL_CARRY", [](PresolveOptions& o) { o.parallel_carry = false; }},
    {"MILP_PARALLEL_EQ", [](PresolveOptions& o) { o.parallel_equation = false; }},
    {"MILP_PARALLEL_CARRY_OUT", [](PresolveOptions& o) { o.parallel_carry_out = false; }},  // the default before T-0938
    {"MILP_FIX_SIDE_EXACT", [](PresolveOptions& o) { o.fix_side_exact = false; }},
    {"MILP_FIXED_SIDE_EXACT", [](PresolveOptions& o) { o.fixed_side_exact = 0; }},
    {"MILP_FIXED_SIDE_EXACT", [](PresolveOptions& o) { o.fixed_side_exact = 1; }},
    {"MILP_PROP_SIDE_CARRY", [](PresolveOptions& o) { o.prop_side_carry = true; }},
    {"MILP_SIDE_RECORD", [](PresolveOptions& o) { o.side_record = 0; }},
    {"MILP_SIDE_NEAREST", [](PresolveOptions& o) { o.side_nearest = false; }},
    {"MILP_IMPLINT_ROWDIST", [](PresolveOptions& o) { o.implied_int_row_dist = false; }},
    {"MILP_FORCING_LOCKS", [](PresolveOptions& o) { o.forcing_locks = 0; }},
    {"MILP_FORCING_LOCKS", [](PresolveOptions& o) { o.forcing_locks = 1; }},
    {"MILP_FORCING_LOCKS", [](PresolveOptions& o) { o.forcing_locks = 2; }},
    {"MILP_FORCING_EXACT", [](PresolveOptions& o) { o.forcing_exact = false; }},
    {"MILP_ROW_INFEAS_ABS", [](PresolveOptions& o) { o.row_infeas_abs = false; }},  // the default before T-0938
    {"MILP_SUBST_EXACT", [](PresolveOptions& o) { o.subst_exact = true; }},
    {"MILP_FIXED_VALUE_ERR", [](PresolveOptions& o) { o.fixed_value_err = false; }},
    // fixed_value_err never without coef_err_range (T-0718: ratio 7562 #6025): both off, the defaults before T-0830.
    {"MILP_COEF_ERR_RANGE", [](PresolveOptions& o) { o.coef_err_range = false, o.fixed_value_err = false; }},
    {"MILP_IMPLIED_MARGIN", [](PresolveOptions& o) { o.implied_margin = true; }},
    {"MILP_COPY_DIFF", [](PresolveOptions& o) { o.copy_diff = true; }},
    {"MILP_COPY_DIFF_LAST", [](PresolveOptions& o) { o.copy_diff_last = true; }},
    {"MILP_SUBST_ROUNDOFF", [](PresolveOptions& o) { o.subst_roundoff = false; }},
    {"MILP_COST_CANCEL_ROUND", [](PresolveOptions& o) { o.cost_cancel_round = true; }},
    {"MILP_EXACT_SIDE_RECORD", [](PresolveOptions& o) { o.exact_side_record = true; }},
    {"MILP_PARITY_FIX", [](PresolveOptions& o) { o.parity_fix = false; }},
    {"MILP_PARITY_INFEAS", [](PresolveOptions& o) { o.parity_infeas = 0; }},  // the default before T-1422
    {"MILP_NEAR_ROWS", [](PresolveOptions& o) { o.near_rows = true; }},
    {"MILP_PRESOLVE_DUAL_EQ", [](PresolveOptions& o) { o.dual_eq = 2; }},
    {"MILP_PROBE_EXACT_BOUNDS", [](PresolveOptions& o) { o.probe_exact_bounds = true; }},
    {"MILP_VI_AGG", [](PresolveOptions& o) { o.vi_agg = 0; }},  // the default before T-1210
    {"MILP_VI_AGG", [](PresolveOptions& o) { o.vi_agg = 2; }},
    {"MILP_VI_BINARY_EARLY", [](PresolveOptions& o) { o.vi_binary_early = false; }},  // the default before T-1210
    {"MILP_VI_PROP", [](PresolveOptions& o) { o.vi_prop = 1; }},
    {"MILP_VI_PROP", [](PresolveOptions& o) { o.vi_prop = 3; }},  // 2 is 1 here: these presolves get no objective's range
    {"MILP_MERGE_ITEMS", [](PresolveOptions& o) { o.merge_items = false; }},  // the default before T-0993
    {"MILP_PRODUCT_PARTITION", [](PresolveOptions& o) { o.product_partition = 2; }},
    {"MILP_COEF_TIGHT_ROUND", [](PresolveOptions& o) { o.coef_tight_round = false; }},  // the default before T-1092
    {"MILP_LIFT_SYM", [](PresolveOptions& o) { o.lift_sym = 1; }},
    {"MILP_LIFT_SYM", [](PresolveOptions& o) { o.lift_sym = 2; }},
    {"MILP_FREE_COLS", [](PresolveOptions& o) { o.free_cols = 0; }},  // the default before T-1389
};
constexpr int kNumSingleSwitches = static_cast<int>(std::size(kSingleSwitches));

// The presolve options of case it of a randomized test (T-0441), by it % 8:
//   0, 1, 4, 5 (half)   the options as shipped: PresolveOptions::from_env(), what the solver itself runs (the
//                       defaults when no MILP_* variable is set);
//   2, 3 (a quarter)    the same with one switch at a value other than its default (kSingleSwitches in turn);
//   6, 7 (a quarter)    the combinations of fuzz_options.
// Both parities are in each share (tests alternate other settings by it % 2). The combinations are taken at index
// k * 10125 mod 16384 (k = 0, 1, ...): the mix's slowest bit is 8192, and the odd multiplier near 16384 over the
// golden ratio spreads a short run's indices over the whole period. A test that gives its own base gets
// the combinations on it in every such case. sparsify: 0 / 1 sets that step, whatever the share.
constexpr int mix_index(int k) { return static_cast<int>(static_cast<unsigned>(k) * 10125u % 16384u); }

PresolveOptions fuzz_case_options(int it, int sparsify = -1, const PresolveOptions* base = nullptr) {
  if (base) return fuzz_options(mix_index(it), sparsify, base);
  const PresolveOptions shipped = PresolveOptions::from_env();
  const int share = it / 2 % 4, k = it / 8 * 2 + it % 2;  // k: the case's number within its share
  if (share == 3) return fuzz_options(mix_index(k), sparsify, &shipped);
  PresolveOptions opt = shipped;
  if (share == 1) {
    const SingleSwitch& s = kSingleSwitches[k % kNumSingleSwitches];
    if (!s.env || !std::getenv(s.env)) s.set(opt);
  }
  if (sparsify >= 0) opt.sparsify = sparsify != 0;
  return opt;
}

void count_shipped(const PresolveOptions& opt) {
  ++g_alone_cases;
  g_alone_shipped += opt == PresolveOptions::from_env();
}

// The fields that fuzz_options and kSingleSwitches set, by the variable that sets each one alone (its field's name
// where it has none, or shares it): the options line of a failing case names those that differ from the shipped
// options (T-0535; presolve_fuzz_options_named checks that the list covers every field the mix changes).
struct NamedField {
  const char* name;
  double (*get)(const PresolveOptions&);
  void (*copy)(PresolveOptions&, const PresolveOptions&);
};

#define POPSO_NAMED_FIELD(name, f)                                                      \
  NamedField {                                                                          \
    name, [](const PresolveOptions& o) { return static_cast<double>(o.f); },            \
        [](PresolveOptions& d, const PresolveOptions& s) { d.f = s.f; }                 \
  }
const NamedField kNamedFields[] = {
    POPSO_NAMED_FIELD("substitution_bounded", substitution_bounded),
    POPSO_NAMED_FIELD("probing_cliques", probing_cliques),
    POPSO_NAMED_FIELD("sparsify", sparsify),
    POPSO_NAMED_FIELD("sparsify_protect", sparsify_protect),
    POPSO_NAMED_FIELD("magnitude_shift", magnitude_shift),
    POPSO_NAMED_FIELD("MILP_INT_DIV", int_divisors),
    POPSO_NAMED_FIELD("MILP_KEEP_MEMBERS", keep_members),
    POPSO_NAMED_FIELD("MILP_LIFT_LIVE", lift_live),
    POPSO_NAMED_FIELD("MILP_LIFT_DYADIC", lift_dyadic),
    POPSO_NAMED_FIELD("MILP_LIFT_CARRY", lift_carry),
    POPSO_NAMED_FIELD("MILP_LIFT_SYM", lift_sym),
    POPSO_NAMED_FIELD("MILP_UNIT_ROWS", unit_rows),
    POPSO_NAMED_FIELD("MILP_DOMCOL_RESUME", dominated_resume),
    POPSO_NAMED_FIELD("dominated_resume_work", dominated_resume_work),
    POPSO_NAMED_FIELD("MILP_PROBE_EXACT_SLACK", probe_exact_slack),
    POPSO_NAMED_FIELD("MILP_PROBE_CARRY", probe_carry),
    POPSO_NAMED_FIELD("MILP_PROBE_CARRY_ROUND", probe_carry_round),
    POPSO_NAMED_FIELD("MILP_PROBE_EXACT_BOUNDS", probe_exact_bounds),
    POPSO_NAMED_FIELD("MILP_DUALBD_ROWEPS", dual_bound_row_eps),
    POPSO_NAMED_FIELD("MILP_DUALBD_ERR", dual_bound_err),
    POPSO_NAMED_FIELD("MILP_DOM_CARRY", dominated_carry),
    POPSO_NAMED_FIELD("MILP_DOM_CARRY_ROUND", dominated_carry_round),
    POPSO_NAMED_FIELD("MILP_REDUNDANT_ABS", redundant_abs),
    POPSO_NAMED_FIELD("MILP_IMPLIED_ABS", implied_abs),
    POPSO_NAMED_FIELD("agg_pivot", agg_pivot),
    POPSO_NAMED_FIELD("agg_pivot_bound", agg_pivot_bound),
    POPSO_NAMED_FIELD("MILP_AGG_PIVOT_MAX", agg_pivot_max),
    POPSO_NAMED_FIELD("MILP_AGG_ROUND", agg_round),
    POPSO_NAMED_FIELD("agg_round_exact", agg_round_exact),
    POPSO_NAMED_FIELD("MILP_PARCOL_ROUND", parcol_round),
    POPSO_NAMED_FIELD("MILP_SPARSIFY_TOL", sparsify_tol),
    POPSO_NAMED_FIELD("MILP_SPARSIFY_PARALLEL", sparsify_parallel),
    POPSO_NAMED_FIELD("MILP_SINGLETON_CARRY", singleton_carry),
    POPSO_NAMED_FIELD("MILP_SINGLETON_OUT", singleton_out),
    POPSO_NAMED_FIELD("MILP_SINGLETON_INT", singleton_int),
    POPSO_NAMED_FIELD("MILP_SUBST_DROP_CAP", subst_drop_cap),
    POPSO_NAMED_FIELD("MILP_PRESOLVE_CARRY_GAIN", carry_gain),
    POPSO_NAMED_FIELD("MILP_PARALLEL_CROSS", parallel_cross),
    POPSO_NAMED_FIELD("MILP_GROUP_TOL", group_tol),
    POPSO_NAMED_FIELD("MILP_SIDE_EXACT", side_exact),
    POPSO_NAMED_FIELD("MILP_PARALLEL_CARRY", parallel_carry),
    POPSO_NAMED_FIELD("MILP_PARALLEL_EQ", parallel_equation),
    POPSO_NAMED_FIELD("MILP_PARALLEL_CARRY_OUT", parallel_carry_out),
    POPSO_NAMED_FIELD("MILP_FIX_SIDE_EXACT", fix_side_exact),
    POPSO_NAMED_FIELD("MILP_FIXED_SIDE_EXACT", fixed_side_exact),
    POPSO_NAMED_FIELD("MILP_IMPLINT_ROWDIST", implied_int_row_dist),
    POPSO_NAMED_FIELD("MILP_FORCING_LOCKS", forcing_locks),
    POPSO_NAMED_FIELD("MILP_FORCING_EXACT", forcing_exact),
    POPSO_NAMED_FIELD("MILP_ROW_INFEAS_ABS", row_infeas_abs),
    POPSO_NAMED_FIELD("MILP_SUBST_EXACT", subst_exact),
    POPSO_NAMED_FIELD("MILP_SUBST_ROUNDOFF", subst_roundoff),
    POPSO_NAMED_FIELD("MILP_COST_CANCEL_ROUND", cost_cancel_round),
    POPSO_NAMED_FIELD("MILP_FREE_COLS", free_cols),
    POPSO_NAMED_FIELD("MILP_COEF_TIGHT_ROUND", coef_tight_round),
    POPSO_NAMED_FIELD("MILP_EXACT_SIDE_RECORD", exact_side_record),
    POPSO_NAMED_FIELD("MILP_FIXED_VALUE_ERR", fixed_value_err),
    POPSO_NAMED_FIELD("MILP_COEF_ERR_RANGE", coef_err_range),
    POPSO_NAMED_FIELD("MILP_IMPLIED_MARGIN", implied_margin),
    POPSO_NAMED_FIELD("MILP_PARITY_FIX", parity_fix),
    POPSO_NAMED_FIELD("MILP_PARITY_INFEAS", parity_infeas),
    POPSO_NAMED_FIELD("MILP_NEAR_ROWS", near_rows),
    POPSO_NAMED_FIELD("MILP_PRESOLVE_DUAL_EQ", dual_eq),
    POPSO_NAMED_FIELD("MILP_MERGE_ITEMS", merge_items),
    POPSO_NAMED_FIELD("MILP_PRODUCT_PARTITION", product_partition),
    POPSO_NAMED_FIELD("MILP_SIDE_RECORD", side_record),
    POPSO_NAMED_FIELD("MILP_PROP_SIDE_CARRY", prop_side_carry),
    POPSO_NAMED_FIELD("MILP_SIDE_NEAREST", side_nearest),
    POPSO_NAMED_FIELD("MILP_COPY_DIFF", copy_diff),
    POPSO_NAMED_FIELD("MILP_COPY_DIFF_LAST", copy_diff_last),
    POPSO_NAMED_FIELD("MILP_VI_AGG", vi_agg),
    POPSO_NAMED_FIELD("MILP_VI_BINARY_EARLY", vi_binary_early),
    POPSO_NAMED_FIELD("MILP_VI_PROP", vi_prop),
};
#undef POPSO_NAMED_FIELD

// Where case it of a randomized test takes its options from (fuzz_case_options): "mix <index>" (the combinations
// of fuzz_options), "single <n>" (kSingleSwitches[n]) or "shipped".
std::string fuzz_case_source(int it, const PresolveOptions* base) {
  if (base) return "mix " + std::to_string(mix_index(it)) + " on the test's base";
  const int share = it / 2 % 4, k = it / 8 * 2 + it % 2;
  if (share == 3) return "mix " + std::to_string(mix_index(k));
  if (share == 1) return "single " + std::to_string(k % kNumSingleSwitches);
  return "shipped";
}

// The options line of a failing case whose options are not the shipped ones (T-0535), on stderr beside its failure
// lines: "  [<name> ]case <it> options: <source>: <switch>=<value> (shipped <value>), ...". tools/fuzz_compare.py
// reads it: a case whose options set a default that a flip retired is listed apart, not as "B only".
void print_case_options(const char* name, int it, const PresolveOptions& opt, const PresolveOptions* base) {
  const PresolveOptions shipped = PresolveOptions::from_env();
  if (opt == shipped) return;
  std::string s;
  char buf[96];
  for (const NamedField& f : kNamedFields) {
    if (f.get(opt) == f.get(shipped)) continue;
    std::snprintf(buf, sizeof buf, "%s%s=%g (shipped %g)", s.empty() ? "" : ", ", f.name, f.get(opt), f.get(shipped));
    s += buf;
  }
  std::fprintf(stderr, "  %s%scase %d options: %s: %s\n", name ? name : "", name ? " " : "", it,
               fuzz_case_source(it, base).c_str(), s.empty() ? "(a field not named)" : s.c_str());
}

// The full pipeline of a fuzz case. MILP_FUZZ_TRACE=<s> (T-0673; not set: the solve alone): a line on stdout when it took
// s seconds or more, ended NUMERIC, or re-solved beside a refused point (MILP_HOLDS_EXACT=2; RefusedResolveCounts):
//   "  [scaled <name> ]case <it> pipeline trace: <status> <objective|-> <seconds> s[; beside refused: ...]"
// The seconds are the clock's: the line says where time and points go, and is no verdict (fuzz_compare.py skips it).
// The status in the line is the one the program gives (NUMERIC also by the answer check); the result's is the search's,
// as fuzz_solve has it. judged: the case goes on to its verdict, so the answer check's ending is noted for it.
SolveResult traced_pipeline(const std::string& who, int it, const Model& m, const SolverParams& params,
                            bool judged = true) {
  const char* v = std::getenv("MILP_FUZZ_TRACE");
  if (!v || !*v) return milp_test::fuzz_solve(m, params, "full pipeline");
  const RefusedResolveCounts c0 = refused_resolve_counts();
  const Timer timer;
  bool checked = false;
  SolveResult r = milp_test::solve_unchecked(m, params, &checked);
  const double s = timer.elapsed();
  if (checked && judged) milp_test::FuzzCase::note_check(r, "full pipeline");
  const Status shown = checked ? Status::NumericalError : r.status;
  const RefusedResolveCounts c = refused_resolve_counts();
  const bool beside = c.resolves > c0.resolves;
  if (s < std::atof(v) && shown != Status::NumericalError && !beside) return r;
  char objective[32] = "-";
  if (r.has_solution) std::snprintf(objective, sizeof objective, "%.12g", r.objective);
  std::printf("  %s%scase %d pipeline trace: %s %s %.3f s", who.c_str(), who.empty() ? "" : " ", it, to_string(shown),
              objective, s);
  if (beside) {
    std::printf("; beside refused: %lld (optimum %lld, misses %lld, verdict %lld, bound %lld, limit %lld, numeric %lld), "
                "returned %lld", c.resolves - c0.resolves, c.optimal - c0.optimal, c.optimal_misses - c0.optimal_misses,
                c.verdict - c0.verdict, c.bound - c0.bound, c.limit - c0.limit, c.numeric - c0.numeric,
                c.returned - c0.returned);
  }
  std::printf("\n");
  return r;
}

// Presolve with opt, the reduced model solved with params, and the point postsolved (without the solver's safety
// fallback); the objective is that of the postsolved point in m. The reductions are counted in g_stats.
SolveResult presolved_solve(const Model& m, const PresolveOptions& opt, const SolverParams& params) {
  SolveResult b;
  MipProblem p;
  Presolver pre;
  const bool valid = MipProblem::from_model(m, &p);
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
  g_stats.mag_cross += pre.stats().mag_cross;
  g_stats.mag_shifts += pre.stats().mag_shifts;
  g_stats.mag_skips += pre.stats().mag_skips;
  g_stats.free_pivots += pre.stats().free_pivots;
  g_stats.free_pairs += pre.stats().free_pairs;
  if (ps == PresolveStatus::Infeasible) {
    b.status = Status::Infeasible;
  } else if (ps == PresolveStatus::Unbounded) {
    b.status = Status::InfeasibleOrUnbounded;
  } else if (pre.reduced().num_cols() == 0) {
    b.status = Status::Optimal;
    b.has_solution = true;
    b.x = pre.postsolve({});
  } else if (int_slack_orig()) {
    // MILP_INT_SLACK_ORIG=1 (T-0161): the reduced model (linear, no logical constraints) searched as solve() does it
    // with presolve off (solve_plain: branch_and_bound on its problem, the counted heap's base in deterministic
    // mode), with the check the solver's
    // search of a presolved problem has (SearchOptions::refused_check on p). The point is postsolved only: no
    // rounding (round_postsolved) or re-solve, as on the path above.
    const Timer timer;
    const Logger log(params.verbosity);
    MipProblem q;
    if (!MipProblem::from_model(to_model(pre.reduced()), &q)) {
      b.status = Status::Infeasible;
    } else {
      static const bool mem_count = [] {
        const char* v = std::getenv("MILP_DET_MEM_COUNT");
        return !v || std::atoi(v) != 0;
      }();
      SearchOptions o;
      if (params.deterministic && mem_count && heap::enable()) o.heap_base = heap::counted();
      o.refused_check = refused_check(p, pre, timer, params.time_limit, {});
      MipResult mr = branch_and_bound(q, params, log, timer, o);
      b.status = mr.status;
      b.has_solution = mr.has_solution;
      if (b.has_solution) b.x = pre.postsolve(mr.x);
    }
  } else {
    b = milp_test::fuzz_solve(to_model(pre.reduced()), params, "presolve");
    if (b.has_solution) b.x = pre.postsolve(b.x);
  }
  if (b.has_solution) b.objective = m.objective_value(b.x);
  return b;
}

// MILP_FARKAS_TOL (T-0135): per arm of a case, the LP verdicts whose Farkas ray proves nothing within the primal
// tolerance and the search nodes closed on them (DualSimplex::check_counts), as "arm LPs/nodes (answer)". A case
// with some prints a line when it ends; print_coverage prints the totals (g_ftol_*).
struct FarkasTolCase {
  const char* name;
  int it;
  bool on = DualSimplex::farkas_tol_mode() != 0;
  DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  std::string arms;
  long long lps = 0, nodes = 0;
  FarkasTolCase(const char* n, int i) : name(n), it(i) {}
  void arm(const char* what, const SolveResult& y) {
    if (!on) return;
    const DualSimplex::CheckCounts c = DualSimplex::check_counts();
    const long long l = c.farkas_tol_within - c0.farkas_tol_within, k = c.farkas_tol_nodes - c0.farkas_tol_nodes;
    c0 = c;
    lps += l;
    nodes += k;
    char ans[64], line[160];
    if (y.status == Status::Optimal) std::snprintf(ans, sizeof ans, "optimal %.12g", y.objective);
    else std::snprintf(ans, sizeof ans, "%s", to_string(y.status));
    std::snprintf(line, sizeof line, "%s%s %lld/%lld (%s)", arms.empty() ? "" : ", ", what, l, k, ans);
    arms += line;
  }
  ~FarkasTolCase() {
    if (!on || lps + nodes == 0) return;
    ++g_ftol_cases;
    g_ftol_lps += lps;
    g_ftol_nodes += nodes;
    std::printf("  %s case %d: Farkas within tolerance (LPs/nodes): %s\n", name, it, arms.c_str());
  }
  FarkasTolCase(const FarkasTolCase&) = delete;
  FarkasTolCase& operator=(const FarkasTolCase&) = delete;
};

const char* answer(const SolveResult& r, char* buf, size_t n);

// A standard case's full pipeline (c) that does not agree with the solve without presolve (a), on stderr: a wrong
// answer of the program as users run it, which tools/fuzz_compare.py lists (T-0464), or no verdict (NUMERIC or at
// a limit; printed only for a case that has failed, or at the node limit: a failure of the test all the same).
void print_full_pipeline(int it, const SolveResult& a, const SolveResult& c) {
  const bool none =
      c.status == Status::NodeLimit || c.status == Status::TimeLimit || c.status == Status::NumericalError;
  char aa[64], ca[64];
  std::fprintf(stderr, "  case %d: %s (full pipeline): full pipeline %s, no presolve %s\n", it,
               none ? "no verdict" : c.status == a.status ? "objective mismatch" : "status mismatch",
               answer(c, ca, sizeof ca), answer(a, aa, sizeof aa));
}

// A standard case whose answers differ by more than 1e-4, the better one excused by tolerance_worth: named, no failure.
void print_tolerance_worth(int it, const char* arm, const SolveResult& a, const SolveResult& y) {
  char aa[64], ya[64];
  std::printf("  tolerance-level beyond 1e-4: case %d: %s %s, no presolve %s\n", it, arm, answer(y, ya, sizeof ya),
              answer(a, aa, sizeof aa));
}

std::string fuzz_seed_text();

Status compare_with_options(const Model& m, int it, const PresolveOptions& opt, bool random) {
  const milp_test::FuzzCase limits("", fuzz_seed_text(), it);
  const NestedDeferMix nested_mix(it);
  FarkasTolCase ftol("presolve", it);
  SolverParams params = fuzz_params();
  const SolveResult a = milp_test::fuzz_solve(m, params, "no presolve");
  ftol.arm("no presolve", a);
  // A case skipped (LP trouble, not presolve, or a limit) is named, for tools/fuzz_compare.py (T-0464).
  char aa[64];
  if (milp_test::FuzzCase::note(a, "no presolve") || a.status == Status::NodeLimit ||
      a.status == Status::NumericalError) {
    std::printf("  case %d skipped: no presolve %s\n", it, to_string(a.status));
    g_numeric += a.status == Status::NumericalError;
    return Status::NodeLimit;
  }
  if (random) count_shipped(opt);
  SolveResult b = presolved_solve(m, opt, params);
  ftol.arm("presolve", b);
  if (milp_test::FuzzCase::note(b, "presolve") || b.status == Status::NodeLimit ||
      b.status == Status::NumericalError) {
    std::printf("  case %d skipped: presolve %s; no presolve %s\n", it, to_string(b.status), answer(a, aa, sizeof aa));
    g_numeric += b.status == Status::NumericalError;
    return Status::NodeLimit;
  }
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
    // Whether the program is wrong as well (the case has failed already).
    params.presolve = true;
    const SolveResult c = milp_test::fuzz_solve(m, params, "full pipeline");
    ftol.arm("full pipeline", c);
    milp_test::FuzzCase::note(c, "full pipeline");
    const bool same = compatible(a.status, c.status) &&
                      (a.status != Status::Optimal ||
                       std::abs(a.objective - c.objective) <= 2e-6 * std::max(1.0, std::abs(a.objective)) ||
                       tolerance_level(m, a, c));
    if (!same) print_full_pipeline(it, a, c);
    return a.status;
  }
  if (a.status == Status::Optimal) {
    REQUIRE(b.has_solution);
    const double tol = (near_obj ? 1e-4 : 2e-6) * std::max(1.0, std::abs(a.objective));  // see same_obj
    const bool worth = near_obj && !within_1e4(a, b);  // tolerance-level beyond 1e-4: tolerance_worth
    if (worth) print_tolerance_worth(it, "presolve", a, b);
    if (!worth && !CHECK_NEAR(a.objective, b.objective, tol)) {
      std::fprintf(stderr, "  case %d: objective mismatch\n", it);
    }
    double v = scaled_violation(m, b.x);
    if (v > g_viol_tol && cut_row_lazy()) {
      // MILP_CUT_ROWTOL=128 (the default since T-0442): the search may return a point that uses the tolerance of the
      // reduced rows, and a row that presolve took out can be a multiple of those (its miss up to 15 times theirs
      // here). The solver checks such a point against the original model (the check of c below); this one is of
      // presolve's own error, so it takes the point that the search finds without the tolerance.
      const milp_test::ScopedEnv exact_cuts("MILP_CUT_ROWTOL", "0");
      const SolveResult b0 = presolved_solve(m, opt, params);
      if (milp_test::FuzzCase::note(b0, "presolve (MILP_CUT_ROWTOL=0)")) {
        std::printf("  case %d skipped: presolve (MILP_CUT_ROWTOL=0) %s; no presolve %s\n", it, to_string(b0.status),
                    answer(a, aa, sizeof aa));
        return Status::NodeLimit;
      }
      if (b0.status == Status::Optimal && b0.has_solution) v = scaled_violation(m, b0.x);
    }
    if (!CHECK(v <= g_viol_tol)) std::fprintf(stderr, "  case %d: violation %g (scaled)\n", it, v);
    // The full pipeline (with its fallback) must agree as well; an answer that the answer check keeps with NUMERIC
    // counts as the answer it is (fuzz_solve, T-0670).
    params.presolve = true;
    const SolveResult c = traced_pipeline("", it, m, params);
    ftol.arm("full pipeline", c);
    if (milp_test::FuzzCase::note(c, "full pipeline")) {  // no verdict on it, and no failure (T-0667)
      std::printf("  case %d skipped: full pipeline %s; no presolve %s\n", it, to_string(c.status),
                  answer(a, aa, sizeof aa));
      return Status::NodeLimit;
    }
    const bool c_optimal = CHECK(c.status == Status::Optimal);
    // The answer itself: within the tolerance on the original model.
    const double vc = c_optimal && c.has_solution ? scaled_violation(m, c.x) : 0.0;
    if (!CHECK(vc <= g_viol_tol)) std::fprintf(stderr, "  case %d: full pipeline violation %g (scaled)\n", it, vc);
    if (c_optimal && std::abs(a.objective - c.objective) > tol && tolerance_level(m, a, c)) {
      g_tolerance += !near_obj;
      if (!within_1e4(a, c)) print_tolerance_worth(it, "full pipeline", a, c);
    } else if (!CHECK_NEAR(a.objective, c.objective, tol) || !c_optimal) {
      print_full_pipeline(it, a, c);
      if (dump) write_mps(m, std::string(dump) + "/case" + std::to_string(it) + ".mps");
    }
  }
  return a.status;
}

// A directed test: the combination of fuzz_options at index it.
Status compare_with_presolve(const Model& m, int it) {
  return compare_with_options(m, it, fuzz_options(it, -1, nullptr), false);
}

// Case it of a randomized test: the options of fuzz_case_options.
Status compare_random(const Model& m, int it, int sparsify = -1, const PresolveOptions* base = nullptr) {
  const PresolveOptions opt = fuzz_case_options(it, sparsify, base);
  const int failures = milp_test::context().failures;
  const Status st = compare_with_options(m, it, opt, true);
  if (milp_test::context().failures > failures) print_case_options(nullptr, it, opt, base);
  return st;
}

// MILP_FUZZ_SEED / MILP_FUZZ_ITERS override the defaults for longer fuzzing runs.
int fuzz_iters(int def) {
  const char* env = std::getenv("MILP_FUZZ_ITERS");
  return env ? std::atoi(env) : def;
}

// The seed the running test took (fuzz_seed), for the line of a case at the time limit; "-" for a directed test.
const char* g_seed_test = nullptr;
unsigned g_seed = 0;

unsigned fuzz_seed(unsigned def) {
  const char* env = std::getenv("MILP_FUZZ_SEED");
  g_seed_test = milp_test::context().test;
  return g_seed = env ? static_cast<unsigned>(std::atoi(env)) : def;
}

std::string fuzz_seed_text() { return g_seed_test == milp_test::context().test ? std::to_string(g_seed) : "-"; }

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

TEST(presolve_fuzz_options_run_the_shipped_combination) {
  // The shares of fuzz_case_options over a 12000-case fuzz: the options as shipped in half of the cases, from case 0;
  // each single switch, and each of T-0413's four at both settings in the combinations (without the variables that
  // set a switch in every case, which fuzz_options reads once per process).
  for (const SingleSwitch& s : kSingleSwitches) {
    PresolveOptions o;
    s.set(o);
    CHECK(!(o == PresolveOptions{}));  // a default that changed: the entry has to take the other value
  }
  const PresolveOptions shipped = PresolveOptions::from_env();
  CHECK(fuzz_case_options(0) == shipped);
  int as_shipped = 0, mixed = 0;
  int on[4] = {0, 0, 0, 0};
  for (int it = 0; it < 12000; ++it) {
    const PresolveOptions o = fuzz_case_options(it);
    const int share = it / 2 % 4;
    if (share % 2 == 0) as_shipped += o == shipped;
    if (share != 3) continue;
    ++mixed;
    on[0] += o.side_exact, on[1] += o.parallel_carry, on[2] += o.fix_side_exact, on[3] += o.implied_int_row_dist;
  }
  CHECK_EQ(as_shipped, 6000);
  CHECK_EQ(mixed, 3000);
  const char* names[4] = {"MILP_SIDE_EXACT", "MILP_PARALLEL_CARRY", "MILP_FIX_SIDE_EXACT", "MILP_IMPLINT_ROWDIST"};
  for (int k = 0; k < 4; ++k) {
    if (!std::getenv(names[k])) CHECK(on[k] > mixed / 3 && on[k] < 2 * mixed / 3);
  }
}

TEST(presolve_fuzz_options_named) {
  // The options line of a failing case (print_case_options, T-0535) names every field in which the case's options
  // differ from the shipped ones: copied field by field from kNamedFields, the shipped options become the case's.
  const PresolveOptions shipped = PresolveOptions::from_env();
  auto covered = [&](const PresolveOptions& o) {
    PresolveOptions c = shipped;
    for (const NamedField& f : kNamedFields) f.copy(c, o);
    return c == o;
  };
  int missed = 0;
  for (int it = 0; it < 16384; ++it) {
    for (int sparsify = -1; sparsify <= 1; ++sparsify) missed += !covered(fuzz_options(it, sparsify, &shipped));
  }
  for (int it = 0; it < 8 * kNumSingleSwitches; ++it) missed += !covered(fuzz_case_options(it));
  CHECK_EQ(missed, 0);
  // Where a case's options come from: scaled_substitution 4620001 #5119 (T-0534) is the mix's index 6515.
  CHECK(fuzz_case_source(5119, nullptr) == "mix 6515");
  CHECK(fuzz_case_source(0, nullptr) == "shipped");
  CHECK(fuzz_case_source(2, nullptr) == "single 0");
  // tools/fuzz_compare.py's RETIRED reads the mix's implied_abs and subst_drop_cap from the case number in logs from
  // before the options line: its formulas must stay these (#5119 draws implied_abs 0, #5102 neither retired value).
  if (!std::getenv("MILP_IMPLIED_ABS") && !std::getenv("MILP_SUBST_DROP_CAP")) {
    const PresolveOptions a = fuzz_case_options(5119), b = fuzz_case_options(5102), c = fuzz_case_options(5127);
    CHECK(!a.implied_abs && a.subst_drop_cap);
    CHECK(b.implied_abs && b.subst_drop_cap);
    CHECK(c.implied_abs && !c.subst_drop_cap);
  }
}

TEST(presolve_random_milps_match_no_presolve) {
  std::mt19937 rng(fuzz_seed(12345u));
  const int iters = fuzz_iters(1500);
  int optimal = 0, infeasible = 0, other = 0;
  for (int it = 0; it < iters; ++it) {
    const Status st = compare_random(random_model(rng), it);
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
    const Status st = compare_random(random_structured_model(rng), it);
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

TEST(presolve_cost_cancellation_is_not_unbounded) {
  // T-0134 (presolve_random_milps_match_no_presolve, seed 1150004, case 11772; since the first presolve): the
  // aggregation of y out of -0.4 x - 0.2 y = -0.25 gives x the cost 6 - 3 * -0.4 / -0.2 = -8.9e-16 instead of 0
  // (3 * -0.4 rounds up before the division), and x, without an upper bound, was then unbounded: as an empty column
  // (column_pass) and, with a row that only locks it downwards, by the dual argument (dual_fixing). Presolve
  // returned "unbounded" for models with an optimum (the solver then searched without presolve).
  const char* found =
      "NAME\nOBJSENSE\n    MAX\nROWS\n N  OBJ\n L  r0\n L  r1\n E  r2\n G  r3\n G  r4\n G  r5\nCOLUMNS\n"
      "    MARKER0  'MARKER'  'INTORG'\n"
      "    x0  OBJ  2\n    x0  r0  5\n    x0  r3  0.6\n    x1  OBJ  2\n"
      "    MARKER1  'MARKER'  'INTEND'\n"
      "    x2  r1  0.6\n    x2  r3  -0.2\n"
      "    MARKER2  'MARKER'  'INTORG'\n"
      "    x3  OBJ  -1.5\n    x3  r1  -4\n    x3  r5  -3\n    x4  OBJ  -6\n    x4  r2  -0.4\n"
      "    MARKER3  'MARKER'  'INTEND'\n"
      "    x5  OBJ  1.5\n"
      "    MARKER4  'MARKER'  'INTORG'\n"
      "    x6  r2  5\n    x6  r4  1\n    x6  r5  0.2\n"
      "    MARKER5  'MARKER'  'INTEND'\n"
      "    x7  r2  -4\n    x7  r4  -0.4\n    x8  OBJ  -3\n    x8  r2  -0.2\n"
      "    MARKER6  'MARKER'  'INTORG'\n"
      "    x9  OBJ  5\n    x9  r0  2\n    x9  r3  3\n    x9  r4  -0.6\n"
      "    MARKER7  'MARKER'  'INTEND'\n"
      "RHS\n    RHS  OBJ  3\n    RHS  r0  1\n    RHS  r1  -1.3000000000000003\n    RHS  r2  -24.25\n"
      "    RHS  r3  -6.9\n    RHS  r4  -10.4\n    RHS  r5  -6\n"
      "RANGES\n    RNG  r1  6\n    RNG  r4  8\n"
      "BOUNDS\n BV BND  x0\n BV BND  x1\n LO BND  x2  -3\n UP BND  x2  4.5\n LO BND  x3  -3\n UP BND  x3  3\n"
      " LO BND  x4  -2\n PL BND  x4\n MI BND  x5\n UP BND  x5  -1\n BV BND  x6\n MI BND  x7\n UP BND  x7  6\n"
      " MI BND  x8\n UP BND  x8  2\n BV BND  x9\nENDATA\n";
  const Model fm = read_mps_string(found);
  CHECK(compare_with_presolve(fm, 11772) == Status::Optimal);  // the case's own presolve options
  // MILP_COST_CANCEL_ROUND (T-0946) cancels the same round-off: it is the step's own rounding to the bit.
  for (const bool round : {false, true}) {
    PresolveOptions po;
    po.cost_cancel_round = round;
    const SolveResult fr = presolved_solve(fm, po, fuzz_params());
    CHECK(fr.status == Status::Optimal);
    CHECK_NEAR(fr.objective, -6.25, 1e-9);
  }
  // The two paths, minimal: min 6 x + 3 y (+ z), x >= 0 integer, y <= 2; optimum 3.75 at every x >= 0 (variant 1:
  // with x + z >= 1, z in [0, 1], at x >= 1). Variants 2 and 3: the same with MILP_COST_CANCEL_ROUND (T-0946).
  for (int variant = 0; variant < 4; ++variant) {
    PresolveOptions po;
    po.cost_cancel_round = variant >= 2;
    ModelBuilder b;
    const Index x = b.add_col("x", 6.0, 0.0, kInf, VarType::Integer);
    const Index y = b.add_col("y", 3.0, -kInf, 2.0);
    const Index r = b.add_row("eq", -0.25, -0.25);
    b.add_coef(r, x, -0.4);
    b.add_coef(r, y, -0.2);
    if (variant % 2 == 1) {
      const Index z = b.add_col("z", 1.0, 0.0, 1.0);
      const Index s = b.add_row("lock", 1.0, kInf);
      b.add_coef(s, x, 1.0);
      b.add_coef(s, z, 1.0);
    }
    const Model m = b.build();
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    CHECK(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
    CHECK(pre.stats().aggregations == 1);
    CHECK(pre.stats().cost_cancels == 1);
    CHECK(pre.stats().cost_round_cancelled + pre.stats().cost_round_kept == 0);  // as the band
    PresolveOptions old = po;  // MILP_PRESOLVE_OFF=cost_cancel: the round-off stays, as before
    old.cost_cancel = false;
    Presolver pre_old;
    CHECK(pre_old.run(p, old, kQuiet) == PresolveStatus::Unbounded);
    const SolveResult s = presolved_solve(m, po, fuzz_params());
    CHECK(s.status == Status::Optimal);
    CHECK_NEAR(s.objective, 3.75, 1e-9);
    CHECK(s.has_solution && m.violation(s.x).max() <= 1e-9);
    CHECK(compare_with_presolve(m, 0) == Status::Optimal);
  }
}

TEST(presolve_forcing_row_slack_has_a_price) {
  // T-0139 (presolve_random_scaled_tight_row_milps_match_no_presolve, seed 1077003, case 6988; force6988.mps):
  // -7505.73 y + v <= 77825.52157902901 with y binary and v (cost -1762.8) in [85331.25009199385, 85331.34...] has
  // its minimum activity 7.95e-8 below the side. Forcing fixed y = 1 and v at its lower bound; the optimum has v
  // 7.95e-8 above it, and the objective lost 1762.8 x 7.95e-8 = 1.4e-4. Variants: 0 the case (v fixed where the
  // row is exact), 1 v also in a second row (not forced: its move would be priced elsewhere), 2 v's cost positive
  // (the bound is its optimum: forced as before).
  for (int variant = 0; variant < 3; ++variant) {
    ModelBuilder b;
    const Index y = b.add_col("ay1", 4.245349760325016, 0.0, 1.0, VarType::Binary);
    const Index v = b.add_col("av1", variant == 2 ? 1762.8028618289227 : -1762.8028618289227, 85331.25009199385,
                              85331.34487365313);
    const Index r = b.add_row("r0", -kInf, 77825.52157902901);
    b.add_coef(r, y, -7505.728513044332);
    b.add_coef(r, v, 1.0);
    if (variant == 1) {
      const Index w = b.add_col("w", 1.0, 0.0, 10.0);
      const Index s = b.add_row("r1", -kInf, 85341.0);
      b.add_coef(s, v, 1.0);
      b.add_coef(s, w, 1.0);
    }
    const Model m = b.build();
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    CHECK(pre.run(p, PresolveOptions{}, kQuiet) == PresolveStatus::Reduced);
    CHECK(pre.stats().forcing_moved == (variant == 0 ? 1 : 0));
    CHECK((pre.stats().forcing_kept > 0) == (variant == 1));
    const SolveResult a = solve(m, fuzz_params());
    REQUIRE(a.status == Status::Optimal);
    const SolveResult s = presolved_solve(m, PresolveOptions{}, fuzz_params());
    REQUIRE(s.status == Status::Optimal);
    CHECK_NEAR(s.objective, a.objective, 1e-5);  // the old rule: 1.4e-4 off in variants 0 and 1
    CHECK(s.has_solution && m.violation(s.x).max() <= 1e-9);
    if (variant == 0) {
      CHECK_NEAR(s.x[v], 77825.52157902901 + 7505.728513044332, 1e-9);
      PresolveOptions old;  // MILP_PRESOLVE_OFF=forcing_price: v at its lower bound, as before
      old.forcing_price = false;
      const SolveResult o = presolved_solve(m, old, fuzz_params());
      REQUIRE(o.status == Status::Optimal);
      CHECK(o.x[v] == 85331.25009199385);
      CHECK(o.objective - a.objective > 1e-4);
    }
    CHECK(compare_with_presolve(m, 0) == Status::Optimal);
  }
}

TEST(presolve_forcing_row_kept_where_another_row_pays_for_its_slack) {
  // T-0371 (PresolveOptions::forcing_locks, MILP_FORCING_LOCKS): u + v <= 1005.0000005 with u >= 5 and v >= 1000
  // forces both to their lower bounds, 5e-7 short of the row, and w (cost 1e4 a unit) makes up for v in r1: 0.005
  // of the objective. With the switch the row is kept where r1 wants v off its bound: 0 r1 a >= row, 2 an equation,
  // 3 a <= row with v negative, 4 the mirror at the upper bounds. In 1 the bound is what r1 wants: forced as before.
  for (int variant = 0; variant < 5; ++variant) {
    const bool up = variant == 4;
    const double wcost = variant == 1 || variant >= 3 ? -1e4 : 1e4;
    ModelBuilder b;
    const Index u = b.add_col("u", up ? -1.0 : 1.0, 5.0, 6.0);
    const Index v = b.add_col("v", up ? -1.0 : 1.0, 1000.0, 1001.0);
    const Index w = b.add_col("w", wcost, 0.0, 10.0);
    const Index r0 = up ? b.add_row("r0", 1006.9999995, kInf) : b.add_row("r0", -kInf, 1005.0000005);
    b.add_coef(r0, u, 1.0);
    b.add_coef(r0, v, 1.0);
    const double side = variant == 3 ? -997.0 : 1003.0;
    const Index r1 = b.add_row("r1", variant == 0 || variant == 2 ? side : -kInf, variant == 0 ? kInf : side);
    b.add_coef(r1, v, variant == 3 ? -1.0 : 1.0);
    b.add_coef(r1, w, 1.0);
    const Model m = b.build();
    const double off_obj[] = {31005.0, -28995.0, 31005.0, -28995.0, -21007.0};
    for (const int on : {0, 1, 2, 3}) {
      PresolveOptions po;
      po.forcing_locks = on;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      pre.run(p, po, kQuiet);
      const bool kept = on > 0 && variant != 1;
      if (!CHECK((pre.stats().forcing_locked > 0) == kept)) std::fprintf(stderr, "  variant %d, switch %d\n", variant, on);
      const SolveResult s = presolved_solve(m, po, fuzz_params());
      if (!CHECK(s.status == Status::Optimal && s.has_solution)) continue;
      if (!CHECK(std::abs(s.objective - (off_obj[variant] - (kept ? 0.005 : 0.0))) <= 1e-4)) {
        std::fprintf(stderr, "  variant %d, switch %d: %.12g\n", variant, on, s.objective);
      }
    }
  }
  CHECK(PresolveOptions{}.forcing_locks == 3);  // the default (T-0501)
}

TEST(presolve_forcing_row_kept_for_a_move_above_the_least) {
  // T-0493 (MILP_FORCING_LOCKS=3): u + v <= 15.0000000001 with u >= 5 and v >= 10 forces both, with a slack of 1e-10.
  // r1, a v + w >= 10 a + 3, would have v move by that much, times a. 2 keeps the row for any move above 1e-12; 3 only
  // for one above 1e-9: not at a = 1 (1e-10), but at a = 100 (1e-8). The answer is the same.
  for (const double a : {1.0, 100.0}) {
    ModelBuilder b;
    const Index u = b.add_col("u", 1.0, 5.0, 6.0);
    const Index v = b.add_col("v", 1.0, 10.0, 11.0);
    const Index w = b.add_col("w", 1000.0, 0.0, 10.0);
    const Index r0 = b.add_row("r0", -kInf, 15.0000000001);
    b.add_coef(r0, u, 1.0);
    b.add_coef(r0, v, 1.0);
    const Index r1 = b.add_row("r1", 10.0 * a + 3.0, kInf);
    b.add_coef(r1, v, a);
    b.add_coef(r1, w, 1.0);
    const Model m = b.build();
    for (const int on : {0, 1, 2, 3}) {
      PresolveOptions po;
      po.forcing_locks = on;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      pre.run(p, po, kQuiet);
      const bool kept = on == 1 || on == 2 || (on == 3 && a > 1.0);
      if (!CHECK((pre.stats().forcing_locked > 0) == kept)) std::fprintf(stderr, "  a %g, switch %d\n", a, on);
      const SolveResult s = presolved_solve(m, po, fuzz_params());
      if (!CHECK(s.status == Status::Optimal && s.has_solution)) continue;
      if (!CHECK(std::abs(s.objective - 3015.0) <= 1e-3)) {
        std::fprintf(stderr, "  a %g, switch %d: %.12g\n", a, on, s.objective);
      }
    }
  }
}

TEST(presolve_forcing_row_slack_under_its_rounding) {
  // T-0706 (PresolveOptions::forcing_exact, MILP_FORCING_EXACT; T-0693's family chain, seed 7): at a side of 7e8 to
  // 9e9 half an ulp is 6e-8 to 1e-6, all of a column's term. The row's extreme activity came out at the side, the row
  // forced that column to its bound with slack 0, and: 0 (981) min u with v <= u: 1 for 0; 1 (911) infeasible for 0;
  // 2 (1742) v <= b forced b, worth 7: -5901367.417 for -5901374.4169. Each has its exact slack above the forcing
  // step's limit: the switch keeps the row. 3 is 1742 as generated: x's bound 4626677542.875 / 1.53125 is stored
  // 2.2e-7 low and the slack at it is negative, so only the half ulp of the derived bound shows the 2.6e-7 there are
  // (-2950647.208 for -2950687.208).
  const double tiny = std::ldexp(1.0, -24);
  const double exact[] = {0.0, 0.0, -5901374.4169323975, -2950687.2084661988};
  for (int variant = 0; variant < 4; ++variant) {
    ModelBuilder b;
    if (variant == 0) {
      const Index u = b.add_col("X0", 1.0, 0.0, 1.0);
      const Index v = b.add_col("X1", 0.0, 0.0, kInf);
      const Index x = b.add_col("X2", 0.0, 0.0, kInf);
      const Index r0 = b.add_row("R0", -763592954.625, kInf);
      b.add_coef(r0, x, -6.65625);
      const Index r1 = b.add_row("R1", 0.0, kInf);
      b.add_coef(r1, u, 1.0);
      b.add_coef(r1, v, -1.0);
      const Index r2 = b.add_row("R2", 763592954.625, 763592954.625);
      b.add_coef(r2, v, tiny);
      b.add_coef(r2, x, 6.65625);
    } else if (variant == 1) {
      const Index u = b.add_col("X0", 0.0, 0.0, 1.0);
      const Index w = b.add_col("X1", 0.0, 0.0, 1.0);
      const Index x = b.add_col("X2", 0.0, 0.0, kInf);
      const Index v = b.add_col("X3", 0.0, 0.0, kInf);
      const Index r0 = b.add_row("R0", 247.0, 247.0);
      b.add_coef(r0, w, 1.0);
      b.add_coef(r0, v, 13.0);
      const Index r1 = b.add_row("R1", -kInf, 22047616.91796875);
      b.add_coef(r1, x, 0.05859375);
      const Index r2 = b.add_row("R2", -kInf, 0.0);
      b.add_coef(r2, u, -0.5);
      b.add_coef(r2, w, 1.0);
      const Index r3 = b.add_row("R3", 705523741.3749909, 705523741.3749909);
      b.add_coef(r3, x, 1.875);
      b.add_coef(r3, v, -8.0 * tiny);
    } else if (variant == 3) {
      const Index x = b.add_col("X0", -0.0009765625, 3021503669.0, 3021503733.0);
      const Index y = b.add_col("X1", 7.0, 0.0, 1.0, VarType::Binary);
      const Index w = b.add_col("X2", 0.0, -64.0, 64.0);
      const Index v = b.add_col("X3", 0.0, -16.0, 16.0);
      const Index z4 = b.add_col("X4", 2.0, 0.0, 1.0, VarType::Binary);
      const Index z5 = b.add_col("X5", 31.0, 0.0, 1.0, VarType::Binary);
      const Index z6 = b.add_col("X6", 4.0, 0.0, 1.0, VarType::Binary);
      const Index r0 = b.add_row("R0", -kInf, 0.0);
      b.add_coef(r0, v, 2.5);
      b.add_coef(r0, z5, -2.5);
      b.add_coef(r0, z6, 3.0);
      const Index r1 = b.add_row("R1", -kInf, 0.0);
      b.add_coef(r1, y, -20.0);
      b.add_coef(r1, v, 0.15625);
      const Index r2 = b.add_row("R2", -kInf, 4626677542.875);
      b.add_coef(r2, x, 1.53125);
      const Index r3 = b.add_row("R3", -kInf, 0.0);
      b.add_coef(r3, w, -832.0 * tiny);
      b.add_coef(r3, z4, -0.00634765625);
      const Index r4 = b.add_row("R4", 0.0, 0.0);
      b.add_coef(r4, w, -0.001953125);
      b.add_coef(r4, v, -0.625);
      const Index r5 = b.add_row("R5", -9253355085.75, -9253355085.75);
      b.add_coef(r5, x, -3.0625);
      b.add_coef(r5, v, -22.0 * tiny);
    } else {
      const Index x = b.add_col("X0", -0.001953125, 0.0, kInf);
      const Index y = b.add_col("X1", 7.0, 0.0, 1.0, VarType::Binary);
      const Index v = b.add_col("X2", 0.0, 0.0, kInf);
      const Index r0 = b.add_row("R0", -kInf, 0.0);
      b.add_coef(r0, y, -1.0);
      b.add_coef(r0, v, 1.0);
      const Index r1 = b.add_row("R1", -kInf, 4626677542.875);
      b.add_coef(r1, x, 1.53125);
      const Index r2 = b.add_row("R2", -9253355085.75, -9253355085.75);
      b.add_coef(r2, x, -3.0625);
      b.add_coef(r2, v, -16.0 * tiny);
    }
    const Model m = b.build();
    const double tol = 1e-6 * std::max(1.0, std::abs(exact[variant]));
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.forcing_exact = on;
      po.forcing_count = false;  // MILP_ANSWER_REPAIR=0; on by default since T-0938
      Presolver pre;
      pre.run(p, po, kQuiet);
      if (!CHECK((pre.stats().forcing_exact_kept > 0) == on)) std::fprintf(stderr, "  variant %d, switch %d\n", variant, on);
      CHECK(pre.stats().forcing_exact_moved == 0);
      CHECK_EQ(pre.stats().forcing_short, 0);
      // forcing_count (T-0825) counts the rows without the switch, and changes nothing with or without it.
      po.forcing_count = true;
      Presolver counted;
      CHECK(counted.run(p, po, kQuiet) == pre.run(p, po, kQuiet));
      CHECK((counted.stats().forcing_short > 0) == !on);
      CHECK_EQ(counted.stats().forcing_exact_kept > 0, on);
      po.forcing_count = false;
      pre.run(p, po, kQuiet);
      const MipProblem &q = pre.reduced(), &qc = counted.reduced();
      CHECK(q.A.start == qc.A.start && q.A.index == qc.A.index && q.A.value == qc.A.value);
      CHECK(q.cost == qc.cost && q.offset == qc.offset && q.col_lb == qc.col_lb && q.col_ub == qc.col_ub);
      CHECK(q.row_lb == qc.row_lb && q.row_ub == qc.row_ub);
      if (!on) continue;  // the faults above
      const SolveResult s = presolved_solve(m, po, fuzz_params());
      if (CHECK(s.status == Status::Optimal && s.has_solution)) {
        if (!CHECK(std::abs(s.objective - exact[variant]) <= tol)) {
          std::fprintf(stderr, "  variant %d: %.12g\n", variant, s.objective);
        }
      }
    }
    // The full pipeline, the switch from the environment: one thread and four, default and deterministic.
    const milp_test::ScopedEnv env("MILP_FORCING_EXACT", "1");
    for (const int threads : {1, 4}) {
      for (const bool deterministic : {false, true}) {
        SolverParams params = fuzz_params();
        params.presolve = true;
        params.threads = threads;
        params.deterministic = deterministic;
        const long long decided = Presolver::forcing_exact_total();
        const SolveResult r = solve(m, params);
        CHECK(Presolver::forcing_exact_total() > decided);
        if (CHECK(r.status == Status::Optimal && r.has_solution) &&
            !CHECK(std::abs(r.objective - exact[variant]) <= tol)) {
          std::fprintf(stderr, "  variant %d, %d threads, deterministic %d: full pipeline %.12g\n", variant, threads,
                       deterministic, r.objective);
        }
      }
    }
  }
  CHECK(PresolveOptions{}.forcing_exact);  // on by default since T-0830
  const milp_test::ScopedEnv unset("MILP_FORCING_EXACT", nullptr);
  CHECK(PresolveOptions::from_env().forcing_exact);
  {
    const milp_test::ScopedEnv off("MILP_FORCING_EXACT", "0");
    CHECK(!PresolveOptions::from_env().forcing_exact);
  }
  for (const char* v : {static_cast<const char*>(nullptr), "0", "1", "2"}) {  // forcing_count: MILP_ANSWER_REPAIR=1 only
    const milp_test::ScopedEnv repair("MILP_ANSWER_REPAIR", v);
    CHECK_EQ(PresolveOptions::from_env().forcing_count, !v || v[0] == '1');  // unset: 1, the default since T-0938
  }
}

TEST(presolve_forcing_row_of_ordinary_size_stays_forced) {
  // T-0706 (forcing_exact): a slack that is only the sums' rounding is far below the step's limit. Rows whose decimal
  // coefficients add up to the side within an ulp are forced with the switch as without it, to the same values to the
  // bit, and nothing is counted. The exact slack is the larger one in all three: 0.3 + 0.2 + 0.1 and 0.6 is 0 in
  // doubles, 2.8e-17 exactly, which x2 (the row its only one, the largest price) does not take.
  struct Row {
    double c[3], side;
  };
  for (int variant = 0; variant < 6; ++variant) {
    const bool least = variant % 2 == 1;
    const Row rows[] = {{{0.3, 0.2, 0.1}, 0.6}, {{0.3, 0.6, 0.1}, 1.0}, {{0.4, 1000000.7, 0.2}, 1000001.3}};
    const double* c = rows[variant / 2].c;
    const double side = rows[variant / 2].side;
    ModelBuilder b;
    Index x[3];
    const Index r = least ? b.add_row("r", -kInf, -side) : b.add_row("r", side, kInf);
    const Index s = b.add_row("s", -kInf, 2.5);  // x0 + x1 + z
    const Index z = b.add_col("z", -1.0, 0.0, 10.0);
    b.add_coef(s, z, 1.0);
    for (int k = 0; k < 3; ++k) {
      x[k] = b.add_col("x" + std::to_string(k), 100.0, 0.0, 1.0);
      b.add_coef(r, x[k], least ? -c[k] : c[k]);
      if (k != 2) b.add_coef(s, x[k], 1.0);
    }
    const Model m = b.build();
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    std::vector<double> at[2];
    for (const bool on : {false, true}) {
      PresolveOptions po = only(true, false, false, false, false);
      po.forcing_exact = on;
      Presolver pre;
      pre.run(p, po, kQuiet);
      CHECK(pre.stats().forcing_exact_kept == 0 && pre.stats().forcing_exact_moved == 0);
      for (const Index j : x) CHECK(reduced_index(pre, j) < 0);
      const SolveResult a = presolved_solve(m, po, fuzz_params());
      if (!CHECK(a.status == Status::Optimal && a.has_solution)) continue;
      at[on] = a.x;
      CHECK_NEAR(a.objective, 299.5, 1e-6);
    }
    if (!CHECK(at[0] == at[1])) std::fprintf(stderr, "  variant %d\n", variant);
  }
}

TEST(presolve_forcing_row_prices_the_slack_under_its_rounding) {
  // T-0706 with T-0139's rule: x + y >= 763592954.625 with x <= 763592954.625 and y <= 2^-24. The greatest activity is
  // the side plus 2^-24, half an ulp of it: slack 0 in doubles, and y (cost 1e4) was fixed at 2^-24, 5.96e-4 of the
  // objective. The slack is below the step's limit, so the row is forced with the switch too, but y takes it: y = 0.
  ModelBuilder b;
  const double side = 763592954.625, tiny = std::ldexp(1.0, -24);
  const Index x = b.add_col("x", std::ldexp(1.0, -30), 0.0, side);
  const Index y = b.add_col("y", 1e4, 0.0, tiny);
  const Index r = b.add_row("r", side, kInf);
  b.add_coef(r, x, 1.0);
  b.add_coef(r, y, 1.0);
  const Model m = b.build();
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  for (const bool on : {false, true}) {
    PresolveOptions po = only(true, false, false, false, false);
    po.forcing_exact = on;
    Presolver pre;
    pre.run(p, po, kQuiet);
    CHECK(pre.stats().forcing_exact_moved == (on ? 1 : 0));
    CHECK(pre.stats().forcing_exact_kept == 0);
    po.forcing_count = true;  // T-0825: the row that the switch prices is counted without it
    Presolver counted;
    counted.run(p, po, kQuiet);
    CHECK_EQ(counted.stats().forcing_short, on ? 0 : 1);
    po.forcing_count = false;
    const SolveResult s = presolved_solve(m, po, fuzz_params());
    if (!CHECK(s.status == Status::Optimal && s.has_solution)) continue;
    if (on) {
      CHECK(s.x[x] == side && s.x[y] == 0.0);
      CHECK_NEAR(s.objective, std::ldexp(side, -30), 1e-9);
    }
  }
}

TEST(presolve_row_missed_beyond_the_tolerance_is_infeasible) {
  // T-0726 (PresolveOptions::row_infeas_abs, MILP_ROW_INFEAS_ABS): propagation's infeasibility test allows 1e-6 of the
  // side, 6.3 at a side of 6.3e6. A row missed by 5 went through, read as forcing and was removed; presolve alone then
  // left a problem with a ray, or said "unbounded or infeasible", for an infeasible model. 0 is T-0683's reduced model
  // (forced.mps), 1 to 4 continuous rows, either side, with misses from 6e-6 up: a point may miss 3 x + w >= side by
  // 1e-6, and x and w their bounds, 5e-6 in all. With the switch presolve proves it from the model and says infeasible.
  const double miss[] = {5.0, 5.0, 0.01, 6e-6, 6e-6};
  for (int variant = 0; variant < 5; ++variant) {
    const double f = variant % 2 == 0 ? 1.0 : -1.0;
    ModelBuilder b;
    const Index y = b.add_col("y", -1.0, 0.0, kInf);
    const Index z = b.add_col("z", variant == 0 ? -1.0 : 0.5, 0.0, kInf);
    const Index r1 = b.add_row("r1", -kInf, 5.0);
    b.add_coef(r1, y, 1.0);
    b.add_coef(r1, z, -1.0);
    if (variant == 0) {
      const Index x = b.add_col("x4", -5.0, 2088804.0, 2088807.0, VarType::Integer);
      const Index w = b.add_col("x8", 1.0, 0.0, 1.0, VarType::Binary);
      const Index r3 = b.add_row("r3", -6266416.0, -6266414.0);
      b.add_coef(r3, x, -3.0);
      b.add_coef(r3, w, -1.0);
      const Index r10 = b.add_row("r10", -6266421.0, -6266421.0);
      b.add_coef(r10, x, -3.0);
    } else {  // 3 x + w is at most 6266422
      const Index x = b.add_col("x", 0.0, 2088804.0, 2088807.0);
      const Index w = b.add_col("w", 0.0, 0.0, 1.0);
      const double side = 6266422.0 + miss[variant];
      const Index r = f > 0 ? b.add_row("r", side, kInf) : b.add_row("r", -kInf, -side);
      b.add_coef(r, x, 3.0 * f);
      b.add_coef(r, w, f);
    }
    const Model m = b.build();
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.row_infeas_abs = on;
      Presolver pre;
      const PresolveStatus ps = pre.run(p, po, kQuiet);
      if (!CHECK((ps == PresolveStatus::Infeasible) == on)) std::fprintf(stderr, "  variant %d, switch %d\n", variant, on);
      CHECK(pre.stats().row_infeas_abs == (on ? 1 : 0));
      CHECK(pre.stats().row_infeas_open == 0);
    }
    // The full pipeline, off and on: infeasible in both (the check of the postsolved point sees the miss when off).
    for (const char* on : {"0", "1", static_cast<const char*>(nullptr)}) {  // nothing set: on
      const milp_test::ScopedEnv env("MILP_ROW_INFEAS_ABS", on);
      for (const int threads : {1, 4}) {
        for (const bool deterministic : {false, true}) {
          SolverParams params = fuzz_params();
          params.presolve = true;
          params.threads = threads;
          params.deterministic = deterministic;
          const long long counted = Presolver::row_infeas_abs_total();
          const SolveResult r = solve(m, params);
          if (!CHECK(r.status == Status::Infeasible && !r.has_solution)) {
            std::fprintf(stderr, "  variant %d, switch %s, %d threads, deterministic %d: %s\n", variant,
                         on ? on : "unset", threads, deterministic, to_string(r.status));
          }
          CHECK((Presolver::row_infeas_abs_total() > counted) == (!on || on[0] == '1'));
        }
      }
    }
  }
  CHECK(PresolveOptions{}.row_infeas_abs);  // on by default since T-0938
  milp_test::ScopedEnv env("MILP_ROW_INFEAS_ABS", nullptr);
  CHECK(PresolveOptions::from_env().row_infeas_abs);
  env.set("MILP_ROW_INFEAS_ABS", "0");
  CHECK(!PresolveOptions::from_env().row_infeas_abs);
}

TEST(presolve_row_missed_within_what_doubles_resolve_is_not_infeasible) {
  // T-0726 (row_infeas_abs): what the row may be missed by: 1e-6, as much at each bound (3e-6 for x), 4 ulp of its
  // largest term. 3 x + w >= side, each missed by less than that, the last one by 3 ulp of 6e10 (2.3e-5); all stay as
  // they are without the switch.
  const double ulp = std::ldexp(1.0, -17);
  const double top[] = {7.0, 6266422.0, 6266422.0, 6266422.0, 60000000001.0}, miss[] = {9e-7, 9e-7, 4e-6, 0.0, 3.0 * ulp};
  for (int variant = 0; variant < 5; ++variant) {
    ModelBuilder b;
    const double ux = (top[variant] - 1.0) / 3.0;
    const Index x = b.add_col("x", 1.0, 0.0, ux);
    const Index w = b.add_col("w", 1.0, 0.0, 1.0);
    const Index r = b.add_row("r", top[variant] + miss[variant], kInf);
    b.add_coef(r, x, 3.0);
    b.add_coef(r, w, 1.0);
    const Model m = b.build();
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.row_infeas_abs = on;
      Presolver pre;
      const PresolveStatus ps = pre.run(p, po, kQuiet);
      if (!CHECK(ps != PresolveStatus::Infeasible)) std::fprintf(stderr, "  variant %d, switch %d\n", variant, on);
      CHECK(pre.stats().row_infeas_abs == 0);
      const milp_test::ScopedEnv env("MILP_ROW_INFEAS_ABS", on ? "1" : "0");
      SolverParams params = fuzz_params();
      params.presolve = true;
      const SolveResult r = solve(m, params);
      // At 6e10 the LP itself ends NUMERIC, without presolve too.
      const bool ok = variant < 4 ? r.status == Status::Optimal && r.has_solution : r.status != Status::Infeasible;
      if (!CHECK(ok)) {
        std::fprintf(stderr, "  variant %d, switch %d: full pipeline %s\n", variant, on, to_string(r.status));
      }
    }
  }
}

TEST(presolve_row_missed_behind_a_derived_bound_is_not_infeasible) {
  // T-0726 (row_infeas_abs): x <= 1e6 comes from a row with the coefficient 0.001 (0: 0.001 x <= 1000; 1: 0.001 x = y
  // with the integer y <= 1000), so x = 1e6 + 1e-3 misses that row by 1e-6, and 3 x + w >= 3000001.002 with w <= 1,
  // 0.002 beyond the bounds, not at all. Presolve knows that reach in 0 (a singleton row's margin) and not in 1, where
  // a first version of the switch said infeasible for the OPTIMAL model. The proof from the given problem holds in
  // neither: the row is counted as open, and the answer is the same as without the switch.
  for (const int variant : {0, 1}) {
    ModelBuilder b;
    const Index x = b.add_col("x", variant == 0 ? 1.0 : 0.0, variant == 0 ? 0.0 : -kInf, kInf);
    const Index w = b.add_col("w", 1.0, 0.0, 1.0);
    const Index s = variant == 0 ? b.add_row("s", -kInf, 1000.0) : b.add_row("s", 0.0, 0.0);
    b.add_coef(s, x, 0.001);
    if (variant == 1) b.add_coef(s, b.add_col("y", 1.0, 0.0, 1000.0, VarType::Integer), -1.0);
    const Index r = b.add_row("r", 3000001.002, kInf);
    b.add_coef(r, x, 3.0);
    b.add_coef(r, w, 1.0);
    const Model m = b.build();
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.row_infeas_abs = on;
      Presolver pre;
      const PresolveStatus ps = pre.run(p, po, kQuiet);
      if (!CHECK(ps != PresolveStatus::Infeasible)) std::fprintf(stderr, "  variant %d, switch %d\n", variant, on);
      CHECK(pre.stats().row_infeas_abs == 0);
      CHECK(pre.stats().row_infeas_open == (on ? 1 : 0));
      const milp_test::ScopedEnv env("MILP_ROW_INFEAS_ABS", on ? "1" : "0");
      SolverParams params = fuzz_params();
      params.presolve = true;
      const SolveResult res = solve(m, params);
      if (!CHECK(res.status == Status::Optimal && res.has_solution)) {
        std::fprintf(stderr, "  variant %d, switch %d: full pipeline %s\n", variant, on, to_string(res.status));
      } else {
        CHECK_NEAR(res.objective, variant == 0 ? 1000001.0 : 1001.0, 2e-3);
      }
    }
  }
}

TEST(presolve_implied_bound_at_an_integer_inside_the_exact_one_is_moved_out) {
  // T-0729 (PresolveOptions::implied_margin, MILP_IMPLIED_MARGIN): propagation's bound of a continuous column, computed
  // with the rounding of the row's activity, was taken at an integer next to it and lost its margin there. 0: ratio
  // family, seed 11, #19235: x1 <= 0 for -3.2e-9 beyond it, with the coefficient 2.7e12: -168 for -24576. 1: iint
  // family, seed 6839, #5471: x1 <= 432 for 433.07: -12962 for -12991. cols, rows: mirrored, so that the bound is an
  // upper or a lower one, from either side of the row.
  const double opt[] = {-24576.000000037253, -12991.0};
  for (int variant = 0; variant < 2; ++variant) {
    for (const double cols : {1.0, -1.0}) {
      for (const double rows : {1.0, -1.0}) {
        ModelBuilder b;
        const auto col = [&](const char* name, double cost, double lb, double ub, VarType type = VarType::Continuous) {
          return cols > 0 ? b.add_col(name, cost, lb, ub, type) : b.add_col(name, -cost, -ub, -lb, type);
        };
        const auto row = [&](const char* name, double lo, double hi, std::vector<std::pair<Index, double>> terms) {
          const Index r = rows > 0 ? b.add_row(name, lo, hi) : b.add_row(name, -hi, -lo);
          for (const auto& [j, a] : terms) b.add_coef(r, j, a * cols * rows);
        };
        if (variant == 0) {
          const Index x0 = col("x0", 0.0, -2.0, kInf), x1 = col("x1", 0.0, -kInf, 0.0);
          const Index x2 = col("x2", 48.0, -512.0, kInf), x3 = col("x3", 0x1p-34, -640.0, 0.0);
          row("r0", -64.0, kInf, {{x1, 3145728.0}, {x2, -51539607552.0}});
          row("r1", -262144.0, kInf, {{x0, -0.0048828125}, {x1, 4194304.0}, {x3, -0x1p-36}});
          row("r2", -56.0, -56.0, {{x0, -2748779069440.0}, {x2, 16.0}, {x3, 1.0}});
          row("r3", -kInf, 2097152.0, {{x0, 32768.0}, {x1, 20971520.0}, {x2, 5120.0}});
        } else {
          const Index x0 = col("x0", 5.0, 0.0, 4.0, VarType::Integer), x1 = col("x1", -30.0, 0.0, 437.0);
          const Index x2 = col("x2", 4.0, 0.0, 1.0, VarType::Integer), x3 = col("x3", 0.0, -kInf, 5002.000000000043);
          const Index x4 = col("x4", -1.0, 0.0, 3.0, VarType::Integer);
          row("r0", 1920768.0, kInf, {{x3, 384.0}});
          row("r1", -kInf, 145434686710.48218, {{x0, 128.0}, {x1, 0x1p-17}, {x3, 29075307.21920809}});
          row("r2", 0.2119140625, 0.2119140625, {{x0, 0.05029296875}, {x1, 0x1p-11}, {x2, -0x1p-11}, {x4, 0x1p-11}});
          row("r3", -kInf, 10.0, {{x0, 1.0}, {x4, 3.0}});
        }
        const Model m = b.build();
        MipProblem p;
        REQUIRE(MipProblem::from_model(m, &p));
        for (const bool on : {false, true}) {
          PresolveOptions po;
          po.implied_margin = on;
          Presolver pre;
          pre.run(p, po, kQuiet);
          if (!CHECK((pre.stats().implied_margin > 0) == on)) {
            std::fprintf(stderr, "  variant %d, columns %g, rows %g, switch %d\n", variant, cols, rows, on);
          }
        }
        const milp_test::ScopedEnv env("MILP_IMPLIED_MARGIN", "1");
        for (const int threads : {1, 4}) {
          for (const bool deterministic : {false, true}) {
            SolverParams params = fuzz_params();
            params.presolve = true;
            params.threads = threads;
            params.deterministic = deterministic;
            const long long counted = Presolver::implied_margin_total();
            const SolveResult r = solve(m, params);
            const double want = opt[variant];
            if (!CHECK(r.status == Status::Optimal && std::abs(r.objective - want) <= 1e-6 * std::abs(want))) {
              std::fprintf(stderr, "  variant %d, columns %g, rows %g, %d threads, deterministic %d: %s %.12g\n", variant,
                           cols, rows, threads, deterministic, to_string(r.status), r.objective);
            }
            CHECK(Presolver::implied_margin_total() > counted);
          }
        }
      }
    }
  }
  CHECK(!PresolveOptions{}.implied_margin);  // off until measured
  const milp_test::ScopedEnv unset("MILP_IMPLIED_MARGIN", nullptr);
  CHECK(!PresolveOptions::from_env().implied_margin);
}

TEST(presolve_implied_bound_at_an_integer_the_row_allows_stays_there) {
  // T-0729 (implied_margin): where the row allows the integer, the bound is that integer as before, not a value a margin
  // beyond it: x + y <= 3 (0), 0.1 x + y <= 0.3 (1: the exact bound of the stored numbers is 3 - 2.8e-16), 0.3 x + y <=
  // 0.9 (2: it is 3 + 1.9e-16, and no row sees that much) and 3 x + y <= 8.9999999999999 (3: 3 - 3.3e-14).
  const double a[] = {1.0, 0.1, 0.3, 3.0}, side[] = {3.0, 0.3, 0.9, 8.9999999999999};
  for (int variant = 0; variant < 4; ++variant) {
    for (const bool on : {false, true}) {
      ModelBuilder b;
      const Index x = b.add_col("x", -1.0, 0.0, kInf);
      const Index y = b.add_col("y", -1.25, 0.0, kInf);
      const Index r0 = b.add_row("r0", -kInf, side[variant]);
      b.add_coef(r0, x, a[variant]);
      b.add_coef(r0, y, 1.0);
      const Index r1 = b.add_row("r1", -kInf, 2.0);
      b.add_coef(r1, x, 0.5);
      b.add_coef(r1, y, 3.0);
      MipProblem p;
      REQUIRE(MipProblem::from_model(b.build(), &p));
      PresolveOptions po;
      po.implied_margin = on;
      Presolver pre;
      CHECK(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
      CHECK(pre.stats().implied_margin == 0);
      REQUIRE(pre.reduced().num_cols() == 2);
      if (!CHECK(pre.reduced().col_ub[0] == 3.0)) {
        std::fprintf(stderr, "  variant %d, switch %d: x <= %.17g\n", variant, on, pre.reduced().col_ub[0]);
      }
    }
  }
}

TEST(presolve_forcing_row_slack_of_propagations_margin_is_not_kept) {
  // T-0431 (PresolveOptions::forcing_locks = 2, MILP_FORCING_LOCKS=2): r0, v + w <= 0.1, gives v the upper bound 0.1
  // and propagation's margin on it, and r1, v - u >= 0.1, forces v to it. The slack of r1 is that margin, 1e-12 and
  // more, which r0 does not want: 1 keeps the row for it, 2 and 3 do not (27 rows of rocI-4-11). `up`: the mirror,
  // with a lower bound. The answer is the same in all four.
  for (const bool up : {false, true}) {
    const double d = up ? -1.0 : 1.0;
    ModelBuilder b;
    const Index v = b.add_col("v", d, up ? -1.0 : 0.0, up ? 0.0 : 1.0);
    const Index w = b.add_col("w", -10.0, 0.0, 1.0);
    const Index u = b.add_col("u", 1.0, 0.0, 1.0);
    const Index r0 = up ? b.add_row("r0", -0.1, kInf) : b.add_row("r0", -kInf, 0.1);
    b.add_coef(r0, v, 1.0);
    b.add_coef(r0, w, d);
    const Index r1 = up ? b.add_row("r1", -kInf, -0.1) : b.add_row("r1", 0.1, kInf);
    b.add_coef(r1, v, 1.0);
    b.add_coef(r1, u, -d);
    const Model m = b.build();
    for (const int on : {0, 1, 2, 3}) {
      PresolveOptions po;
      po.forcing_locks = on;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      pre.run(p, po, kQuiet);
      if (!CHECK((pre.stats().forcing_locked > 0) == (on == 1))) std::fprintf(stderr, "  up %d, switch %d\n", up, on);
      const SolveResult s = presolved_solve(m, po, fuzz_params());
      if (!CHECK(s.status == Status::Optimal && s.has_solution)) continue;
      if (!CHECK(std::abs(s.objective - 0.1) <= 1e-8)) std::fprintf(stderr, "  up %d, switch %d: %.12g\n", up, on, s.objective);
    }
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
    const Status st = compare_random(random_clique_model(rng), it);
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

TEST(postsolve_result_keeps_point_refused_by_exact_miss) {
  // T-0673 (MILP_HOLDS_EXACT=2). 94906267 x = y, all integers: at x = 94906267 the product is 2^53 + 261134297, odd, so
  // its double is one off, and with y at that double the plain sum is 0 and the exact miss 1. The switch off takes the
  // point; =1 refuses and drops it; =2 refuses it and hands it to the caller. A point that the plain sum refuses too
  // (y 4 further) is no fallback.
  const double a = 94906267.0;
  const double y = a * a;
  Builder b;
  const Index cx = b.col(0.0, 0.0, 1e8, true);
  const Index cy = b.col(-1.0, 0.0, 1e16, true);
  b.row(0.0, 0.0, {{cx, a}, {cy, -1.0}});
  const MipProblem p = b.build();
  auto run = [&](const char* level, double at, const KeptPoint* kept = nullptr) {
    milp_test::ScopedEnv env("MILP_HOLDS_EXACT", level);
    Presolver pre;
    REQUIRE(pre.run(p, only(false, false, false, false, false), kQuiet) == PresolveStatus::Reduced);
    REQUIRE(pre.reduced().num_cols() == 2);
    MipResult mr;
    mr.status = Status::Optimal;
    mr.has_solution = true;
    mr.x = {a, at};
    mr.objective = mr.bound = pre.reduced().objective(mr.x);
    SolverParams params;
    const Timer timer;
    const bool ok = postsolve_result(p, pre, params, timer, kQuiet, &mr, kept);
    CHECK(ok == mr.has_solution);
    return mr;
  };
  REQUIRE(p.max_violation({a, y}) == 0.0);
  REQUIRE(p.max_violation_exact({a, y}, 0.0) == 1.0);
  CHECK(run("0", y).has_solution);
  const MipResult one = run("1", y), two = run("2", y), far = run("2", y + 4.0);
  CHECK(!one.has_solution);
  CHECK(one.fallback.empty());
  CHECK(!two.has_solution);
  REQUIRE(two.fallback.size() == 2);
  CHECK(two.fallback[0] == a);
  CHECK(two.fallback[1] == y);
  CHECK(!far.has_solution);
  CHECK(far.fallback.empty());
  // A better point kept from the search's checks takes its place, a worse one does not; alone it is no fallback here.
  KeptPoint other;
  other.x = {1.0, a};
  other.objective = -2.0 * y;
  CHECK(run("2", y, &other).fallback == other.x);
  CHECK(run("2", y + 4.0, &other).fallback.empty());
  other.objective = -a;
  CHECK(run("2", y, &other).fallback == two.fallback);

  // The same point refused inside the presolved search, which ends with no solution (refused_point_holds): after a limit
  // the result is true, with the point, only with =2; after a verdict in every setting, with the point only with =2.
  for (const char* level : {"0", "1", "2"}) {
    milp_test::ScopedEnv env("MILP_HOLDS_EXACT", level);
    const bool keeps = level[0] == '2';
    Presolver pre;
    REQUIRE(pre.run(p, only(false, false, false, false, false), kQuiet) == PresolveStatus::Reduced);
    const SolverParams params;
    const Timer timer;
    for (const Status status : {Status::TimeLimit, Status::IterationLimit, Status::NodeLimit, Status::Infeasible}) {
      MipResult mr;
      mr.status = status;
      mr.refused_x = {a, y};
      mr.refused_objective = pre.reduced().objective(mr.refused_x);
      std::vector<double> fallback;
      const bool verdict = status == Status::NodeLimit || status == Status::Infeasible;
      CHECK(refused_point_holds(p, pre, params, timer, kQuiet, mr, &fallback) == (verdict || keeps));
      CHECK(fallback == (keeps ? mr.refused_x : std::vector<double>{}));
      mr.refused_x[1] = y + 4.0;  // refused by the plain sum too
      fallback.clear();
      CHECK(refused_point_holds(p, pre, params, timer, kQuiet, mr, &fallback) == verdict);
      CHECK(fallback.empty());
    }
    // The better of two such points that refused_check met is the fallback, whichever the search hands on (the one of
    // least objective before its integers are rounded): x = a - 2 gives the next smaller y with the same miss.
    const std::vector<double> best = {a, y}, worse = {a - 2.0, a * (a - 2.0)};
    REQUIRE(p.max_violation(worse) == 0.0);
    REQUIRE(p.max_violation_exact(worse, 0.0) == 1.0);
    KeptPoint kept;
    const auto check = refused_check(p, pre, timer, params.time_limit, {}, &kept);
    for (const std::vector<double>& x : {worse, best, worse}) {
      CHECK((check(x) == kInf) == (level[0] != '0'));
    }
    CHECK(check({a, y + 4.0}) == kInf);  // refused by the plain sum too: not kept
    CHECK(kept.x == (keeps ? best : std::vector<double>{}));
    MipResult mr;
    mr.status = Status::NodeLimit;
    mr.refused_x = worse;
    mr.refused_objective = pre.reduced().objective(worse);
    std::vector<double> fallback;
    CHECK(refused_point_holds(p, pre, params, timer, kQuiet, mr, &fallback, &kept));
    CHECK(fallback == (keeps ? best : std::vector<double>{}));
    mr.refused_x[1] += 4.0;  // no point of its own
    fallback.clear();
    CHECK(refused_point_holds(p, pre, params, timer, kQuiet, mr, &fallback, &kept));
    CHECK(fallback == (keeps ? best : std::vector<double>{}));
  }
}

TEST(refused_point_holds_obj_margin_reads_postsolved_points) {
  // T-0333 (MILP_OBJ_MARGIN=1): refused_point_holds runs before postsolve_result, so the search's answer mr.x and its
  // refused point are points of the reduced problem (4 of p's 6 columns: substitution removes s1, s2). The margin's
  // rounding reads both in p's columns (the review of c0360802: mr.x was read over p's columns, past its end). The
  // constant K = 1e12 makes the old margin 1e6: a refused point that rounds to a point of p better than the answer by
  // 1 is ignored with the switch off and re-solved without presolve with it on (margin: K's rounding, about 1e-3).
  PenaltyModel m = penalty_model();
  m.p.offset = 1e12;
  SolverParams params;
  params.mip_rel_gap = 1e-9;
  const Timer timer;
  Presolver pre;
  MipResult mr = penalty_answer(m, pre, 0.0, 0.0, 0.0, 0.0);  // z = a = 0: K, the optimum is K - 1
  REQUIRE(mr.x.size() == 4);
  REQUIRE(m.p.num_cols() == 6);
  CHECK_NEAR(mr.objective, 1e12, 1e-3);
  mr.claimed = 1e3;  // the search's claimed_tol at 1e12 and the gap 1e-9
  auto refused = [&](double z1, double a1) {
    Presolver pre2;
    const MipResult r = penalty_answer(m, pre2, z1, 0.0, a1, 0.0);
    MipResult out = mr;
    out.refused_x = r.x;
    out.refused_objective = r.objective;
    return out;
  };
  // z1 = a1 = 1 - 1e-7 (integral within the tolerance): 1 - 1e-7 better in the reduced problem; rounded and
  // re-solved, K - 1, better than the answer by 1.
  const MipResult better = refused(1.0 - 1e-7, 1.0 - 1e-7);
  CHECK_NEAR(mr.objective - better.refused_objective, 1.0 - 1e-7, 1e-3);
  // z1 = a1 = 1e-7: better by 1e-7 only (rounded: the answer itself).
  const MipResult same = refused(1e-7, 1e-7);
  for (const bool on : {false, true}) {
    milp_test::ScopedEnv env("MILP_OBJ_MARGIN", on ? nullptr : "0");  // on: the default since T-0337
    CHECK(refused_point_holds(m.p, pre, params, timer, kQuiet, better) == on);
    CHECK(!refused_point_holds(m.p, pre, params, timer, kQuiet, same));
  }
}

TEST(round_postsolved_obj_margin_claim_left_by_the_search) {
  // T-0333 (MILP_OBJ_MARGIN=1): the rounded point replaces an OPTIMAL answer only within what the claim leaves after
  // the search's own gap (objective - bound): the answer then stays within the claim of its bound. min z, z integer,
  // z >= 999.9999995: the answer z = 999.9999995 (integral within the tolerance), rounded 1000, 5e-7 worse. At the
  // gap 1e-9 the claim is 1e-6; the old margin, 1e-6 relative, is 1e-3.
  Builder b;
  const Index z = b.col(1.0, 0.0, 2000.0, true);
  b.row(999.9999995, kInf, {{z, 1.0}});
  const MipProblem p = b.build();
  SolverParams params;
  params.mip_rel_gap = 1e-9;
  const Timer timer;
  auto rounded = [&](bool on, Status status, double used) {
    milp_test::ScopedEnv env("MILP_OBJ_MARGIN", on ? nullptr : "0");  // on: the default since T-0337
    MipResult mr;
    mr.status = status;
    mr.has_solution = true;
    mr.x = {999.9999995};
    mr.objective = p.objective(mr.x);
    mr.bound = mr.objective - used;
    mr.claimed = 1e-6;
    round_postsolved(p, params, timer, kQuiet, &mr);
    CHECK(mr.bound <= mr.objective);
    return mr.x[0] == 1000.0;
  };
  CHECK(rounded(false, Status::Optimal, 0.0));
  CHECK(rounded(false, Status::Optimal, 9e-7));  // the old margin: 1.4e-6 above the bound, beyond the claim
  CHECK(rounded(true, Status::Optimal, 0.0));    // 5e-7 within the claim 1e-6
  CHECK(!rounded(true, Status::Optimal, 9e-7));  // 1e-7 left of it
  CHECK(rounded(true, Status::TimeLimit, 0.5));  // nothing claimed: as before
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
  params.time_limit = milp_test::fuzz_time_limit();
  for (int it = 0; it < iters; ++it) {
    const Model m = random_implint_model(rng);
    const milp_test::FuzzCase limits("", fuzz_seed_text(), it);
    const Status st = compare_random(m, it);
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    for (char c : detect_implied_integers(p)) implied += c;
    if (st != Status::Optimal) continue;
    ++optimal;
    const SolveResult a = milp_test::fuzz_solve(m, params, "implied integers");
    Model m3 = m;
    for (double& c : m3.obj) c /= 3.0;
    const SolveResult ref = milp_test::fuzz_solve(m3, params, "reference");
    const bool a_limit = milp_test::FuzzCase::note(a, "implied integers");
    const bool ref_limit = milp_test::FuzzCase::note(ref, "reference");
    if (a_limit || ref_limit) {
      std::printf("  case %d skipped: %s TIME_LIMIT\n", it, a_limit ? "implied integers" : "reference");
      continue;
    }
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
// tolerance. The status is the search's: a point that misses a row of huge terms in exact arithmetic ends NUMERIC by
// the answer check (MILP_ANSWER_EXACT, on by default since T-0670).
void check_same_answer(const Model& m, double opt, const char* name, bool presolved_point = true) {
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  const SolveResult res = milp_test::solve_unchecked(m, params);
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
  // the optimum 0.9995 (y1 = 1) is not an integer, and the search closed the gap at 1 (z = 1). chain: x = 2 x1,
  // x1 = 0.9999999996 y1, cost 5e5 on x: x1's distance (4e-10) times the ratio 2 is x's (8e-10, within the
  // detection's 1e-9; optimum 0.9996). chain1000: x = 1000 x1, x1 = 0.9999999995 y1, cost 1000 on x: x would be
  // 5e-7 off an integer, which the detection refuses since T-0123 (x not flagged; optimum 0.9995).
  // Since v0.5.0, default settings without presolve; with presolve whenever x survives it.
  for (const int chain : {0, 2, 1000}) {
    ModelBuilder mb;
    const Index e = mb.add_row("e", 0.0, 0.0), c = mb.add_row("c", 1.0, kInf);
    const Index x = mb.add_col("x", chain == 0 ? 1e6 : 1e6 / chain, 0, chain == 0 ? 1.0 : chain);
    const Index y = mb.add_col("y1", -999999.0, 0, 1, VarType::Binary);
    const Index z = mb.add_col("z", 1.0, 0, 1, VarType::Binary);
    if (chain) {
      const Index e1 = mb.add_row("e1", 0.0, 0.0);
      const Index x1 = mb.add_col("x1", 0.0, 0, 1);
      mb.add_coef(e, x, 1.0), mb.add_coef(e, x1, -chain);
      mb.add_coef(e1, x1, 1.0), mb.add_coef(e1, y, chain == 2 ? -0.9999999996 : -0.9999999995);
    } else {
      mb.add_coef(e, x, 1.0), mb.add_coef(e, y, -0.9999999995);
    }
    mb.add_coef(c, y, 1.0), mb.add_coef(c, z, 1.0);
    add_market_split(mb, y);
    const Model m = mb.build();
    const char* name = chain == 0 ? "objint7" : chain == 2 ? "chain" : "chain1000";
    const double opt = chain == 2 ? 0.9996 : 0.9995;
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    for (const bool pre : {false, true}) {
      params.presolve = pre;
      const SolveResult res = solve(m, params);
      CHECK(res.status == Status::Optimal);
      if (!CHECK_NEAR(res.objective, opt, 1e-6)) std::fprintf(stderr, "  %s, presolve %d\n", name, pre);
    }
    // Presolve without the steps that remove x (as MILP_PRESOLVE_OFF=aggregation,substitution,subst_implied): x
    // stays, flagged implied integer (not in chain1000), and the search takes presolve's flag with its distance.
    // MILP_IMPLINT_ROWDIST (on by default since T-0413) drops chain's flags (x and x1 together move row e by 8e-10 +
    // 2 * 4e-10 > 1e-9): held off, the test reads the search's handling of the flag.
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    PresolveOptions o;
    o.aggregation = o.substitution = o.substitution_implied = false;
    o.implied_int_row_dist = false;
    Presolver pr;
    REQUIRE(pr.run(p, o, kQuiet) == PresolveStatus::Reduced);
    const MipProblem& q = pr.reduced();
    double flagged_cost = 0.0;
    for (Index j = 0; j < q.num_cols(); ++j) flagged_cost += q.is_implied_int(j) ? std::abs(q.cost[j]) : 0.0;
    CHECK(chain == 1000 ? flagged_cost == 0.0 : flagged_cost >= 1000.0);
    params.presolve = false;
    Timer timer;
    const MipResult r = branch_and_bound(q, params, kQuiet, timer);
    CHECK(r.status == Status::Optimal);
    if (!CHECK_NEAR(r.objective, opt, 1e-6)) std::fprintf(stderr, "  %s, presolved search\n", name);
  }
}

TEST(implied_integers_chain_term_distance) {
  // Each term of the row that makes x_j an implied integer may move it off an integer by at most 1e-9: the ratio's
  // fraction times the column's range, plus the integral ratio times the column's own distance. chain8 (T-0123's
  // R8): x1 = 0.9999999992 y + w passes (8e-10); x2 = 2000 x1 + v passed too, the ratio 2000 being integral, though
  // x2 is 1.6e-6 off an integer at y = 1, and its bound 3999.9999988 was rounded to 3999: y = w = 1 (x2 =
  // 3999.9999984) was cut off, -1.58 against -1.9. x1's eight rows c (x1 + k z_k <= k + 1.5) keep presolve from
  // substituting it out (which ends the chain). Default settings, since v0.5.0.
  std::string mps = "NAME chain8\nROWS\n N  OBJ\n E  r1\n E  r2\n L  r3\n";
  for (int k = 1; k <= 8; ++k) mps += " L  c" + std::to_string(k) + "\n";
  mps += "COLUMNS\n    x1  r1  1  r2  -2000\n";
  for (int k = 1; k <= 8; ++k) mps += "    x1  c" + std::to_string(k) + "  1\n";
  mps += "    x2  r2  1  r3  1\n"
         "    M1  'MARKER'  'INTORG'\n"
         "    y  OBJ  -1  r1  -0.9999999992\n"
         "    w  OBJ  -0.9  r1  -1\n"
         "    v  r2  -1\n"
         "    s  OBJ  -0.5  r3  2000\n";
  for (int k = 1; k <= 8; ++k) mps += "    z" + std::to_string(k) + "  OBJ  -0.01  c" + std::to_string(k) + "  " + std::to_string(k) + "\n";
  mps += "    M2  'MARKER'  'INTEND'\nRHS\n    RHS  r3  3999.9999988\n";
  for (int k = 1; k <= 8; ++k) mps += "    RHS  c" + std::to_string(k) + "  " + std::to_string(k + 1) + ".5\n";
  mps += "BOUNDS\n UP BND  y  1\n UP BND  x2  3999.9999988\n UP BND  s  1\n UP BND  v  3\n UP BND  w  1\n";
  for (int k = 1; k <= 8; ++k) mps += " UP BND  z" + std::to_string(k) + "  1\n";
  mps += "ENDATA\n";
  check_same_answer(read_mps_string(mps), -1.9, "chain8");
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

TEST(presolve_forcing_row_move_in_other_rows) {
  // A forcing row's slack s moves each continuous column j it fixes by up to s / |a_ij|, and its other rows by that
  // times their coefficient: s <= feas_tol x |a_ij| / max_r |a_rj| is required too (T-0113's R3). r1: x + y >=
  // 999.9999991 with x <= 1, y <= 999 has s = 9e-7, within feas_tol for r1 and for x; forcing x = 1 moved r2 by 0.09,
  // and w = 1 (r2: 1e5 x + w <= 100000.95 needs x <= 0.9999995) was cut off: 0.999 for the optimum -0.0010000004
  // (since v0.5.0, default settings; T-0116).
  check_same_answer(read_mps_string("NAME r3force\n"
                                    "ROWS\n"
                                    " N  OBJ\n"
                                    " G  r1\n"
                                    " L  r2\n"
                                    "COLUMNS\n"
                                    "    x  r1  1  r2  100000\n"
                                    "    y  OBJ  0.001  r1  1\n"
                                    "    MARKER  'MARKER'  'INTORG'\n"
                                    "    w  OBJ  -1  r2  1\n"
                                    "    MARKER  'MARKER'  'INTEND'\n"
                                    "RHS\n"
                                    "    RHS  r1  999.9999991  r2  100000.95\n"
                                    "BOUNDS\n"
                                    " UP BND  x  1\n"
                                    " UP BND  y  999\n"
                                    " UP BND  w  1\n"
                                    "ENDATA\n"),
                    -0.0010000004, "r3force");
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

namespace {

// T-0101's sparsify5 (pre-review): 999999999.99995 x3 - 1e9 x4 in e beside -1e9 x3 + 1e9 x4 in r, x3, x4 integer
// up to 3e4, optimum -1 (y = 1). The arguments: more MPS lines in their sections (ints: in the integer block).
// The optimum needs e's terms of 3e13 to cancel to -1.5: the search may return a point 4.5 off e (x3 = x4 = 3e4,
// w = 0), 1.5e-13 of the row's magnitude, so check_same_answer's presolved points are measured with 1e-12 of it.
Model sparsify5(const std::string& rows = "", const std::string& cols = "", const std::string& ints = "",
                const std::string& rhs = "", const std::string& bounds = "") {
  return read_mps_string("NAME sparsify5\n"
                         "ROWS\n"
                         " N  OBJ\n"
                         " E  e\n"
                         " L  r\n"
                         " L  q\n" +
                         rows +
                         "COLUMNS\n" + cols +
                         "    MARKER  'MARKER'  'INTORG'\n"
                         "    x1  e  2  r  -2\n"
                         "    x1  q  1\n"
                         "    x2  e  2  r  -2\n"
                         "    x2  q  2\n"
                         "    x6  e  2  r  -2\n"
                         "    x6  q  3\n"
                         "    x3  e  999999999.99995  r  -1000000000\n"
                         "    x4  e  -1000000000  r  1000000000\n"
                         "    y  OBJ  -1  r  1\n" +
                         ints +
                         "    MARKER  'MARKER'  'INTEND'\n"
                         "RHS\n"
                         "    RHS  e  3  r  -3\n"
                         "    RHS  q  7\n" +
                         rhs +
                         "BOUNDS\n"
                         " UP BND  x1  3\n"
                         " UP BND  x2  3\n"
                         " UP BND  x6  3\n"
                         " UP BND  x3  30000\n"
                         " UP BND  x4  30000\n"
                         " UP BND  y  5\n" +
                         bounds + "ENDATA\n");
}

}  // namespace

TEST(presolve_parallel_columns_near_equal_coefficients) {
  // Two columns are merged as parallel only if each coefficient (and the cost) they differ by, times the range of
  // the column that goes, is at most 1e-9 (or a few ulp). x3 and x4 agree within a relative 5e-14 (s =
  // -1.00000000000005, taken as -1 for integers): merged, the problem left out 5e-5 x4 with x4 up to 3e4, and the
  // gcd test found it infeasible (optimum -1). r6: sparsify5 with a continuous w in e bounded by a binary v (which
  // keeps sparsify off the equation): presolve INFEASIBLE. Default settings, since v0.5.0 (T-0123's R6).
  g_viol_rel = 1e-12;
  check_same_answer(sparsify5(" L  vb\n", "    w  e  1  vb  1\n", "    v  vb  -1\n", "", " UP BND  w  1\n UP BND  v  1\n"),
                    -1.0, "r6");
  g_viol_rel = 0.0;
}

TEST(presolve_sparsify_near_cancelling_coefficient) {
  // Sparsify drops a combined coefficient within 1e-13 of the two it came from only if it is round-off or at most
  // 1e-9 times its column's range; else it does not make the combination. r - e leaves -5e-5 x3 next to 1e9, which
  // with x3 up to 3e4 moves the row by 1.5: dropped, it cut off the optimum (0 against -1). r7: sparsify5 with z (x3
  // + 2 x4 <= 7e4) that keeps x3 and x4 from being parallel columns. sparsify5 itself needs this fix and the
  // parallel columns' one. Since v0.6.0 (T-0123's R7).
  //
  // Both with the old acceptance (MILP_INT_SLACK=0): no integer point meets e within 1e-6 (999999999.99995 is 5.13e-8
  // off in double; the nearest, x3 = x4 = 20021 and x1 + x2 + x6 = 2, break it by 2.3e-5, with y = 1 as with y = 0),
  // so -1 is the answer of a tolerance, the one on the integers' offsets that =0 has. MILP_INT_SLACK=1 (T-0141)
  // refuses about 70000 points of sparsify5 that are integral only within the tolerance and break e once rounded (its
  // terms of 3e13), so the search without presolve takes about 115000 nodes (-1 in the end), over the comparison's
  // node limit. =2 (T-0164) the same: the offsets times 1e9 break e by far more than its rounding error (12376
  // refused, none taken, in the first 20000 nodes). r7 at =2 on x86-64 (Linux, the three compilers): an all-integer
  // leaf takes x3 = x4 = 19586 with y = 0, which breaks e by 0.022 on terms of 3.9e13, within e's rounding error
  // (0.1), and the open nodes close against it: 0 (=1 there: -1 after 3107 nodes; on arm64 the root's point gives -1
  // in all three settings). The y = 1 node LP points were dropped there as violating the model: 1 to 3 ulp of e's sum
  // (0.0039 each) past it, by =2's absolute check of the LP point. =3 (T-0172, the default) judges that point by e's
  // allowance too, as its rounded point, so -1 is its own optimum (y = 1 points within 2.3e-5 of e, allowance 0.1) on
  // every platform: r7 runs at the default (the variable unset, whatever the environment has).
  g_viol_rel = 1e-12;
  {
    milp_test::ScopedEnv env("MILP_INT_SLACK", nullptr);
    check_same_answer(sparsify5(" L  z\n", "", "    x3  z  1\n    x4  z  2\n", "    RHS  z  70000\n"), -1.0, "r7");
  }
  {
    milp_test::ScopedEnv env("MILP_INT_SLACK", "0");
    check_same_answer(sparsify5(), -1.0, "sparsify5");
  }
  g_viol_rel = 0.0;
}

TEST(presolve_substitute_near_cancelling_coefficient) {
  // An aggregation or substitution zeroes a combined coefficient within 1e-14 of the two it came from only if the
  // term it leaves out is round-off or at most 1e-9 times its column's range; else the coefficient stays. e: x_j =
  // 9999.99999999991 x_k (x_k integer up to 1e5) aggregated into r: x_j - 1e4 x_k + y <= 0 leaves -8.9e-11 x_k next
  // to 1e4 (1e-14 relative is 1e-10), so y <= 8.9e-11 x_k <= 8.9e-6: dropped without relaxing the row, y <= 0 cut off
  // the optimum (0 against -0.0089). Default settings, since the first presolve (T-0138).
  const Model m = read_mps_string(
      "NAME\n"
      "ROWS\n"
      " N  OBJ\n"
      " E  e\n"
      " L  r\n"
      "COLUMNS\n"
      "    xj  e  1  r  1\n"
      "    MARKER  'MARKER'  'INTORG'\n"
      "    xk  e  -9999.99999999991  r  -10000\n"
      "    MARKER  'MARKER'  'INTEND'\n"
      "    y  OBJ  -1000  r  1\n"
      "RHS\n"
      "    RHS  e  0  r  0\n"
      "BOUNDS\n"
      " FR BND  xj\n"
      " UP BND  xk  100000\n"
      " UP BND  y  5\n"
      "ENDATA\n");
  const double opt = -1000.0 * (1e4 - 9999.99999999991) * 1e5;  // -0.0089130480773747
  // Not compared with the answer without presolve (presolved_point = false). That search ends at -0.0089407: within
  // the 1e-6 band, 2.8e-5 from the exact optimum, beyond this comparison's 2e-6; whether it can be exact is T-0152's
  // band. With MILP_LP_IMPLIED_RANGE=0 (T-0148, T-0151) it ends at -0.00447, with MILP_INT_SLACK on or off (T-0141):
  // the root LP's safe bound, -0.00178, is above the LP optimum, as the free x_j's side implied by r is not used.
  // The presolved solves below are checked against the exact optimum instead.
  check_same_answer(m, opt, "subst1", false);
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  Presolver pre;
  pre.run(p, PresolveOptions{}, kQuiet);
  CHECK(pre.stats().aggregations == 1);
  CHECK(pre.stats().subst_kept == 1);
  const SolveResult s = presolved_solve(m, PresolveOptions{}, fuzz_params());
  CHECK(s.status == Status::Optimal);
  CHECK_NEAR(s.objective, opt, 1e-9);
  {
    // MILP_COST_CANCEL_ROUND (T-0946): the same.
    PresolveOptions round;
    round.cost_cancel_round = true;
    const SolveResult s_round = presolved_solve(m, round, fuzz_params());
    CHECK(s_round.status == Status::Optimal);
    CHECK_NEAR(s_round.objective, opt, 1e-9);
  }
  // MILP_PRESOLVE_OFF=subst_keep: dropped, as before. The singleton row it leaves takes its bound with the rounding
  // its sides carry (singleton_carry, T-0365; the default since T-0381), and that keeps the optimum by itself; with
  // that off too, the answer is 0, as before both.
  PresolveOptions old;
  old.subst_keep = false;
  const SolveResult s_drop = presolved_solve(m, old, fuzz_params());
  CHECK(s_drop.status == Status::Optimal);
  CHECK_NEAR(s_drop.objective, opt, 1e-9);
  old.singleton_carry = false;
  const SolveResult s_old = presolved_solve(m, old, fuzz_params());
  CHECK(s_old.status == Status::Optimal);
  CHECK_NEAR(s_old.objective, 0.0, 1e-9);
}

TEST(presolve_substitute_near_cancelling_relaxation_capped) {
  // MILP_SUBST_DROP_CAP=1 (PresolveOptions::subst_drop_cap; T-0300): rows r4 and r5 of scaled_near_parallel 2130001
  // #6538, alone. Probing finds p = 201327466 - 18064 b (b = 0 leaves r4 no room for p) and substitutes p into r5:
  // b's coefficient becomes 1509764.167566204 - 83.57861874292966 x 18064 = -0.0014061, 9.3e-10 of the terms, which
  // the near-cancellation branch (within 1e-9) drops, relaxing r5's side by 0.0014. With b = 1 and p = 201309402
  // r5 needs -s7 + s8 >= -969204.99987, i.e. -969204 in integers; the relaxed row allows -969205, and presolve alone
  // (it removes every row and column) answers s7 = 969206: -969130.18 against -969129.18, r5 missed by 0.00134. With
  // the switch the coefficient stays (its relaxation is above 1e-9) and the presolved model keeps the optimum.
  const Model m = read_mps_string(
      "NAME\n"
      "ROWS\n"
      " N  OBJ\n"
      " L  r4\n"
      " G  r5\n"
      "COLUMNS\n"
      "    MARKER  'MARKER'  'INTORG'\n"
      "    b  OBJ  -6  r4  289024\n"
      "    b  r5  1509764.167566204\n"
      "    s7  OBJ  -1  r4  -2\n"
      "    s7  r5  -10.447327333136377\n"
      "    s8  OBJ  -3  r4  2\n"
      "    s8  r5  10.447327333136377\n"
      "    p  OBJ  4.213180736419239e-07  r4  16\n"
      "    p  r5  83.57861874292966\n"
      "    MARKER  'MARKER'  'INTEND'\n"
      "RHS\n"
      "    RHS  r4  3219301049  r5  16816545921.406155\n"
      "BOUNDS\n"
      " UP BND  b  1\n"
      " LO BND  s7  969204\n"
      " UP BND  s7  969208\n"
      " UP BND  s8  1\n"
      " UP BND  p  213734363\n"
      "ENDATA\n");
  const double opt = -969129.1847105434;  // b = 1, s7 = 969205, s8 = 1, p = 201309402 (r5's slack 10.446)
  SolverParams params = fuzz_params();
  params.deterministic = true;  // as the scaled tests
  for (const bool on : {false, true}) {
    PresolveOptions po;
    po.subst_drop_cap = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    pre.run(p, po, kQuiet);
    CHECK(pre.stats().probing_equivs == 1);
    CHECK(pre.stats().subst_capped == (on ? 1 : 0));
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  switch %d: %s\n", on, to_string(b.status));
      continue;
    }
    const double v = m.violation(b.x).max();
    if (!on) {
      // Without the switch the presolved point misses r5 and its objective is a unit below the optimum. This
      // documents the case, not a requirement: a later fix elsewhere in presolve may drop the check.
      if (!CHECK(v > 1e-3 && b.objective < opt - 0.5)) {
        std::fprintf(stderr, "  off: violation %g, objective %.12g\n", v, b.objective);
      }
      continue;
    }
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  on: violation %g\n", v);
    CHECK_NEAR(b.objective, opt, 1e-6);
  }
  CHECK(PresolveOptions{}.subst_drop_cap);  // the default (on since T-0323; MILP_SUBST_DROP_CAP=0 switches it off)
}

TEST(presolve_substitute_cancelled_row_not_kept) {
  // MILP_SUBST_DROP_CAP=1 keeps a cancelled coefficient only in a row that keeps a coefficient not cancelled
  // (T-0300). scaled_clique 3000003 #11105 cut to 6 rows and 6 binaries. r0 merges into r1 (920.46 (x4 + x5) <=
  // 920.46, its side rounded 1.1e-13 down by the merge), probing lifts x3 into r1 at 920.464548324 (a margin of
  // 2.8e-7 below the side), and substituting x3 = 1 - x4 - x5 (r2, x7 at 0) into r1 leaves 2.76e-7 x4 + 2.76e-7 x5
  // <= 2.76e-7, every coefficient cancelled to within 1e-9. Dropped (either setting), the row goes. The switch's first
  // version kept both coefficients (each would have relaxed the row by 2.76e-7), parallel_rows merged the row into
  // r2's x4 + x5 <= 1 (x3 >= 0) as x4 + x5 <= 0.99999959 (the 1.1e-13 times 1 / 2.76e-7), and the LP bound
  // 0.9999988 closed the search at 0 against the optimum 1 (x5 = 1) with the objective integral.
  const Model m = read_mps_string(
      "NAME\n"
      "OBJSENSE\n"
      "    MAX\n"
      "ROWS\n"
      " N  OBJ\n"
      " L  r0\n"
      " L  r1\n"
      " E  r2\n"
      " L  r3\n"
      " L  r4\n"
      " G  r5\n"
      "COLUMNS\n"
      "    MARKER  'MARKER'  'INTORG'\n"
      "    x2  r3  1  r4  1\n"
      "    x2  r5  1\n"
      "    x3  OBJ  -3  r2  1\n"
      "    x4  r0  1  r1  920.4645486004383\n"
      "    x4  r2  1  r5  1\n"
      "    x5  OBJ  1  r0  1\n"
      "    x5  r1  920.4645486004383  r2  1\n"
      "    x5  r3  1  r5  1\n"
      "    x7  r2  1  r4  1\n"
      "    x8  r4  1\n"
      "    MARKER  'MARKER'  'INTEND'\n"
      "RHS\n"
      "    RHS  r0  1  r1  920.4645486004383\n"
      "    RHS  r2  1  r3  1\n"
      "    RHS  r4  1  r5  1\n"
      "BOUNDS\n"
      " BV BND  x2\n"
      " BV BND  x3\n"
      " BV BND  x4\n"
      " BV BND  x5\n"
      " BV BND  x7\n"
      " BV BND  x8\n"
      "ENDATA\n");
  SolverParams params = fuzz_params();
  params.deterministic = true;  // as the scaled tests
  for (const bool on : {false, true}) {
    PresolveOptions po;
    po.subst_drop_cap = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    pre.run(p, po, kQuiet);
    CHECK(pre.stats().probing_lifts >= 1);
    CHECK(pre.stats().subst_capped == 0);  // r2's coefficients all cancel: dropped with the switch too
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  switch %d: %s\n", on, to_string(b.status));
      continue;
    }
    if (!CHECK_NEAR(b.objective, 1.0, 1e-6)) std::fprintf(stderr, "  switch %d: objective %.12g\n", on, b.objective);
    CHECK(m.violation(b.x).max() <= 1e-6);
  }
}

TEST(implied_integers_summed_distance) {
  // A column is flagged implied integer only if its distance from an integer (the sum of its row's terms, each at
  // most 1e-9) is at most 1e-9. eq: x = (1 - 9.9e-13) S - 1.9e6, S the sum of 2500 integers y up to 1000 (kept
  // apart by 100 random knapsacks at 0.8 of their capacity; x also in the first): x is up to 2.5e-6 off an
  // integer. At S = 1.9e6, x = -1.881e-6, its lower bound, which was rounded to 0: the optimum -1.881e-6 cut off
  // (presolved: 1, and the search did not end). Default settings, since v0.5.0 (T-0138).
  const int n = 2500, rows = 100;
  const double d = 9.9e-13, s0 = 1.9e6;
  std::mt19937 rng(7);
  std::vector<std::array<std::pair<int, double>, 3>> terms(n);  // each y's knapsacks and coefficients
  std::vector<double> cap(rows, 0.0);
  for (auto& t : terms) {
    for (size_t q = 0; q < t.size(); ++q) {
      int k;
      do {
        k = static_cast<int>(rng() % rows);
      } while (std::any_of(t.begin(), t.begin() + static_cast<std::ptrdiff_t>(q), [&](const auto& e) { return e.first == k; }));
      t[q] = {k, 1.0 + static_cast<double>(rng() % 30)};
      cap[k] += t[q].second * 1000.0 * 0.8;
    }
  }
  cap[0] += 10.0;
  ModelBuilder b;
  const Index x = b.add_col("x", 1.0, -d * s0, 10.0);
  const Index eq = b.add_row("eq", -s0, -s0);
  b.add_coef(eq, x, 1.0);
  std::vector<Index> knap(rows);
  for (int k = 0; k < rows; ++k) knap[k] = b.add_row("c" + std::to_string(k), -kInf, cap[k]);
  b.add_coef(knap[0], x, 1.0);
  for (int i = 0; i < n; ++i) {
    const Index y = b.add_col("y" + std::to_string(i), 0.0, 0.0, 1000.0, VarType::Integer);
    b.add_coef(eq, y, -(1.0 - d));
    for (const auto& [k, a] : terms[i]) b.add_coef(knap[k], y, a);
  }
  const Model m = b.build();
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  Presolver pre;
  pre.run(p, PresolveOptions{}, kQuiet);
  CHECK(pre.stats().implied_far == 1);
  CHECK(pre.stats().implied_int == 0);
  // MILP_PRESOLVE_OFF=implint_frac: flagged, its lower bound rounded to 0. MILP_IMPLINT_ROWDIST (on by default since
  // T-0413) refuses the flag too (its rounding moves the rows): held off.
  PresolveOptions old;
  old.implied_int_frac = false;
  old.implied_int_row_dist = false;
  Presolver pre_old;
  pre_old.run(p, old, kQuiet);
  CHECK(pre_old.stats().implied_int == 1);
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.time_limit = 60.0;
  const SolveResult res = solve(m, params);
  CHECK(res.status == Status::Optimal);
  CHECK_NEAR(res.objective, -d * s0, 1e-9);
}

TEST(presolve_parallel_rows_near_equal_coefficients) {
  // Two rows are merged as parallel only if the terms the merged problem leaves out (each coefficient's difference
  // from lambda times the kept row's, times its column's range) add up to at most a tenth of the feasibility
  // tolerance in the kept row's units (1e-7; the faults below left out 3.6e-6 and 1e-4).
  // The normalized coefficients were compared with 1e-12 max(1, |v|), an absolute 1e-12 below 1. Default settings,
  // since v0.5.0 (T-0123's PR).
  // case3686 (T-0107's fuzz, T-0121's root A): rows r2 and r3 differ by a relative 3.7e-12 after coefficient
  // tightening (normalized 0.17); merged, the side carried over moved by 3.6e-6 and an integer column was rounded up
  // to 1 by the row left: 7 against 13.
  check_same_answer(read_mps_string("NAME case3686\n"
                                    "OBJSENSE\n"
                                    "    MAX\n"
                                    "ROWS\n"
                                    " N  OBJ\n"
                                    " G  r0\n"
                                    " E  r1\n"
                                    " L  r2\n"
                                    " L  r3\n"
                                    "COLUMNS\n"
                                    "    MARKER0  'MARKER'  'INTORG'\n"
                                    "    b10  OBJ  3\n"
                                    "    b10  r1  1\n"
                                    "    b9  OBJ  -4\n"
                                    "    b8  OBJ  4\n"
                                    "    b7  OBJ  2\n"
                                    "    b7  r1  1\n"
                                    "    b6  OBJ  -6\n"
                                    "    b6  r0  339876.8258485466\n"
                                    "    b6  r2  -445033.2318916169\n"
                                    "    b6  r3  -29\n"
                                    "    b5  OBJ  3\n"
                                    "    b4  OBJ  0\n"
                                    "    b3  OBJ  3\n"
                                    "    b2  OBJ  -6\n"
                                    "    b1  OBJ  -1\n"
                                    "    o1  OBJ  -4\n"
                                    "    o1  r0  -8944.126996014384\n"
                                    "    o1  r2  17116.66276506219\n"
                                    "    o1  r3  1\n"
                                    "    MARKER1  'MARKER'  'INTEND'\n"
                                    "RHS\n"
                                    "    RHS  OBJ  232\n"
                                    "    RHS  r0  518759.36576883425\n"
                                    "    RHS  r1  1\n"
                                    "    RHS  r2  -992766.440373607\n"
                                    "    RHS  r3  -58\n"
                                    "BOUNDS\n"
                                    " BV BND  b10\n"
                                    " BV BND  b9\n"
                                    " BV BND  b8\n"
                                    " BV BND  b7\n"
                                    " BV BND  b6\n"
                                    " BV BND  b5\n"
                                    " BV BND  b4\n"
                                    " BV BND  b3\n"
                                    " BV BND  b2\n"
                                    " BV BND  b1\n"
                                    " LO BND  o1  -58\n"
                                    " UP BND  o1  -52\n"
                                    "ENDATA\n"),
                    13.0, "case3686");
  // clique831 (T-0101's review, scaled tests, seed 20261205): r0 (6.29 x0 - 6.29 x3 + 6.29 x4) and r1 merged after
  // tightening though their terms left out come to 1e-4 in the kept row's units; the merged rows then contradicted
  // (presolve INFEASIBLE against -8.514015805).
  check_same_answer(read_mps_string("NAME clique831\n"
                                    "ROWS\n"
                                    " N  OBJ\n"
                                    " L  r0\n"
                                    " L  r1\n"
                                    " L  r2\n"
                                    " G  link3\n"
                                    " E  link4\n"
                                    "COLUMNS\n"
                                    "    MARKER0  'MARKER'  'INTORG'\n"
                                    "    x0  OBJ  -5\n"
                                    "    x0  r0  6.288394532545958\n"
                                    "    x0  r1  18382.417719288926\n"
                                    "    x0  r2  148006.4366744075\n"
                                    "    x1  OBJ  -1\n"
                                    "    x1  r1  18382.417719288926\n"
                                    "    x2  OBJ  -6\n"
                                    "    x2  r2  222009.65501161126\n"
                                    "    x3  OBJ  3\n"
                                    "    x3  r0  -6.288394532545958\n"
                                    "    x3  r1  18382.417719288926\n"
                                    "    x3  link4  -0.4859840660089003\n"
                                    "    x4  r0  6.288394532545958\n"
                                    "    x5  r1  18382.417719288926\n"
                                    "    x5  r2  222009.65501161126\n"
                                    "    x5  link3  112.03553775422957\n"
                                    "    x6  OBJ  1\n"
                                    "    x6  r2  148006.4366744075\n"
                                    "    MARKER1  'MARKER'  'INTEND'\n"
                                    "    c  OBJ  1.2022991726454409e-06\n"
                                    "    c  r2  -0.029658002726639997\n"
                                    "    c  link3  -7.166031975985805e-05\n"
                                    "    c  link4  -1.2022991726454409e-06\n"
                                    "RHS\n"
                                    "    RHS  OBJ  9.038958427002829\n"
                                    "    RHS  r1  18382.417719288926\n"
                                    "    RHS  r2  319719.59646802815\n"
                                    "    RHS  link3  -359.9384427282905\n"
                                    "    RHS  link4  -6.524942621769593\n"
                                    "BOUNDS\n"
                                    " BV BND  x0\n"
                                    " BV BND  x1\n"
                                    " BV BND  x2\n"
                                    " BV BND  x3\n"
                                    " BV BND  x4\n"
                                    " BV BND  x5\n"
                                    " BV BND  x6\n"
                                    " LO BND  c  5022841.705625729\n"
                                    " UP BND  c  7518060.922485909\n"
                                    "ENDATA\n"),
                    -8.5140158052332353, "clique831");
  // case1542 (the long fuzz, scaled_structured seed 1230101): with b1 = b6 (probing), r3 is 36.4 times r2 and r4
  // merged, up to 2.7e-9 in r3's units. At a bound of 1e-9 the pair stayed: sparsify combined it into 2.3e-14 c0 =
  // 3.7e-10 with c0 >= 31333, and that row forced c0 to its bound and b6 to 0 (-12 against -16, a point that
  // satisfies every row exactly). The bound is a tenth of the feasibility tolerance.
  check_same_answer(read_mps_string("NAME case1542\n"
                                    "ROWS\n"
                                    " N  OBJ\n"
                                    " G  r0\n"
                                    " G  r1\n"
                                    " L  r2\n"
                                    " E  r3\n"
                                    " G  r4\n"
                                    " L  r5\n"
                                    "COLUMNS\n"
                                    "    MARKER0  'MARKER'  'INTORG'\n"
                                    "    b0  OBJ  -4\n"
                                    "    b0  r1  1\n"
                                    "    b1  r3  -109.19842080746858\n"
                                    "    b2  r0  -1.25\n"
                                    "    b2  r1  1\n"
                                    "    b2  r5  3\n"
                                    "    b3  OBJ  5\n"
                                    "    b3  r0  -0.75\n"
                                    "    b3  r1  1\n"
                                    "    b4  OBJ  2\n"
                                    "    b5  OBJ  4\n"
                                    "    b6  OBJ  -4\n"
                                    "    b6  r0  0.25\n"
                                    "    b6  r1  1\n"
                                    "    b6  r2  -5\n"
                                    "    b6  r4  -3\n"
                                    "    b6  r5  4\n"
                                    "    MARKER1  'MARKER'  'INTEND'\n"
                                    "    c0  OBJ  -3.604389098588147e-05\n"
                                    "    c0  r1  3.604389098588147e-05\n"
                                    "    c0  r2  3.604389098588147e-05\n"
                                    "    c0  r3  0.0013119786584716029\n"
                                    "    c0  r4  3.604389098588147e-05\n"
                                    "    MARKER2  'MARKER'  'INTORG'\n"
                                    "    g0  OBJ  -1\n"
                                    "    g1  OBJ  1\n"
                                    "    g1  r5  -2\n"
                                    "    g2  OBJ  0\n"
                                    "    MARKER3  'MARKER'  'INTEND'\n"
                                    "RHS\n"
                                    "    RHS  OBJ  802134328.8706337\n"
                                    "    RHS  r0  -1\n"
                                    "    RHS  r1  2.1293663283675226\n"
                                    "    RHS  r2  1.1293663283675226\n"
                                    "    RHS  r3  41.10833985695416\n"
                                    "    RHS  r4  1.1293663283675226\n"
                                    "    RHS  r5  -1604942617\n"
                                    "RANGES\n"
                                    "    RNG  r0  1\n"
                                    "BOUNDS\n"
                                    " BV BND  b0\n"
                                    " BV BND  b1\n"
                                    " BV BND  b2\n"
                                    " BV BND  b3\n"
                                    " BV BND  b4\n"
                                    " BV BND  b5\n"
                                    " BV BND  b6\n"
                                    " LO BND  c0  -24154.819244501323\n"
                                    " LO BND  g0  336982\n"
                                    " UP BND  g0  336987\n"
                                    " LO BND  g1  802471307\n"
                                    " UP BND  g1  802471314\n"
                                    " LO BND  g2  943\n"
                                    " UP BND  g2  950\n"
                                    "ENDATA\n"),
                    -16.0, "case1542");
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

TEST(presolve_dual_bound_integer_allowance_in_row_units) {
  // The rounding allowance of an integer column's dual bound in the binding row's units (PresolveOptions::
  // dual_bound_row_eps, MILP_DUALBD_ROWEPS; T-0205). scaled_lifting 1430003 #4516 (max, optimum 10.8536904629):
  // after the aggregation through link6, link5 is -1.7668e6 b11 <= -0.00164 with b7 = 1, b11's cost locks it
  // downwards and w = 9.29e-10; ceil(w - 1e-9) = 0 fixed b11 = 0, short by 1.6e-3 in link5, and the empty row
  // made the model INFEASIBLE (v0.15.2 and v0.16.0, default settings). In row units the allowance is 5.7e-16: ub 1.
  const Model m = read_mps_string("NAME case4516\n"
                                  "OBJSENSE\n"
                                  "    MAX\n"
                                  "ROWS\n"
                                  " N  OBJ\n"
                                  " L  r0\n"
                                  " L  r1\n"
                                  " L  r2\n"
                                  " L  r3\n"
                                  " L  link4\n"
                                  " L  link5\n"
                                  " E  link6\n"
                                  "COLUMNS\n"
                                  "    MARKER0  'MARKER'  'INTORG'\n"
                                  "    b11  OBJ  3\n"
                                  "    b11  link6  5383.704530755317\n"
                                  "    b10  OBJ  2\n"
                                  "    b9  OBJ  3\n"
                                  "    b8  OBJ  4\n"
                                  "    b7  OBJ  -5\n"
                                  "    b7  link5  -1941983.9531482337\n"
                                  "    b6  OBJ  -5\n"
                                  "    b6  r3  4488.434123119489\n"
                                  "    b5  r1  1\n"
                                  "    b5  r2  -3002.484268664247\n"
                                  "    b4  OBJ  -3\n"
                                  "    b3  OBJ  -2\n"
                                  "    b3  r1  1\n"
                                  "    b3  r3  4488.434123119489\n"
                                  "    b3  link4  -12.69663526904844\n"
                                  "    b2  OBJ  1\n"
                                  "    b2  r0  8\n"
                                  "    b1  OBJ  -2\n"
                                  "    MARKER1  'MARKER'  'INTEND'\n"
                                  "    o3  OBJ  0.012448608474962389\n"
                                  "    o3  link4  0.012448608474962389\n"
                                  "    o3  link5  2167.691589265004\n"
                                  "    o3  link6  6.60532084137965\n"
                                  "    o2  OBJ  -0.02621135546319161\n"
                                  "    o2  r0  0.07863406638957483\n"
                                  "    o2  r2  6.0537832645076515\n"
                                  "    MARKER2  'MARKER'  'INTORG'\n"
                                  "    o1  OBJ  -1\n"
                                  "    MARKER3  'MARKER'  'INTEND'\n"
                                  "RHS\n"
                                  "    RHS  OBJ  12002.590050366269\n"
                                  "    RHS  r0  15\n"
                                  "    RHS  r1  1\n"
                                  "    RHS  r3  4488.434123119489\n"
                                  "    RHS  link4  11472.89341509722\n"
                                  "    RHS  link5  1998058016.0452106\n"
                                  "    RHS  link6  6094336.366013493\n"
                                  "BOUNDS\n"
                                  " BV BND  b11\n"
                                  " BV BND  b10\n"
                                  " BV BND  b9\n"
                                  " BV BND  b8\n"
                                  " BV BND  b7\n"
                                  " BV BND  b6\n"
                                  " BV BND  b5\n"
                                  " BV BND  b4\n"
                                  " BV BND  b3\n"
                                  " BV BND  b2\n"
                                  " BV BND  b1\n"
                                  " LO BND  o3  921435.5221659364\n"
                                  " UP BND  o3  922640.4761196389\n"
                                  " UP BND  o2  648.5738604351446\n"
                                  " LO BND  o1  -532\n"
                                  " UP BND  o1  -522\n"
                                  "ENDATA\n");
  const double opt = 10.8536904629;
  SolverParams params = fuzz_params();
  params.deterministic = true;  // as the scaled tests
  for (const bool on : {false, true}) {
    PresolveOptions po;
    po.dual_bound_row_eps = on;
    MipProblem p;
    Presolver pre;
    CHECK(MipProblem::from_model(m, &p));
    const PresolveStatus ps = pre.run(p, po, kQuiet);
    if (!on) {
      // The old rounding (MILP_DUALBD_ROWEPS=0) still cuts the optimum. This documents the case, not a requirement:
      // a later fix elsewhere in presolve that stops this model reaching it may drop the check.
      CHECK(ps == PresolveStatus::Infeasible);
      continue;
    }
    CHECK(ps == PresolveStatus::Reduced);
    const SolveResult b = presolved_solve(m, po, params);
    CHECK(b.status == Status::Optimal);
    CHECK_NEAR(b.objective, opt, 1e-6);
  }
  CHECK(PresolveOptions{}.dual_bound_row_eps);  // the default
  // The whole pipeline with default settings (the solver reads PresolveOptions::from_env: the variable unset).
  const char* had = std::getenv("MILP_DUALBD_ROWEPS");
  const std::string saved = had ? had : "";
  set_presolve_env("MILP_DUALBD_ROWEPS", nullptr);
  params.presolve = true;
  const SolveResult c = solve(m, params);
  set_presolve_env("MILP_DUALBD_ROWEPS", had ? saved.c_str() : nullptr);
  CHECK(c.status == Status::Optimal);
  CHECK_NEAR(c.objective, opt, 1e-6);
}

TEST(presolve_redundant_row_within_feas_tol) {
  // A row is redundant only when the bounds keep it within feas_tol (PresolveOptions::redundant_abs,
  // MILP_REDUNDANT_ABS; T-0165). Three scaled_tight_row cases (seed 1430001 #10141, #11391; 2062001 #4440): the
  // relative 1e-9 of a side at 2.2e8 to 2e9 removed a row (a link row, or r0 / r1 once dual fixing had put the
  // binary aj1 at 0) that the bounds let miss by 0.0366, 0.269 and 0.0185, and the presolved optimum was far below
  // the model's. The pipeline's postsolve check caught each and re-solved without presolve. The optima are SCIP's in
  // exact mode (TOL 0).
  struct Case {
    const char* file;
    double opt;      // the exact optimum
    double off_obj;  // presolve's optimum without the switch
  };
  SolverParams params = fuzz_params();
  params.deterministic = true;  // as the scaled tests
  for (const Case& c : {Case{"t0165_tight_row10141.mps", -0.4615070068529277, -8.18340448127},
                        Case{"t0165_tight_row11391.mps", -0.3909977162026719, -18.9432351442},
                        Case{"t0165_tight_row4440.mps", 145.21614827046474, 64.3544101755}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    const double scale = std::max(1.0, std::abs(c.opt));
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.redundant_abs = on;
      const SolveResult b = presolved_solve(m, po, params);
      if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
        std::fprintf(stderr, "  %s, switch %d: %s\n", c.file, on, to_string(b.status));
        continue;
      }
      const double v = m.violation(b.x).max();
      if (!on) {
        // Without the switch the presolved point misses a removed row and its objective is far below the optimum.
        // This documents the case, not a requirement: a later fix elsewhere in presolve may drop the check.
        if (!CHECK(v > 1e-3 && b.objective < c.opt - 1.0)) {
          std::fprintf(stderr, "  %s, off: violation %g, objective %.12g\n", c.file, v, b.objective);
        }
        CHECK_NEAR(b.objective, c.off_obj, 1e-6 * std::max(1.0, std::abs(c.off_obj)));
        continue;
      }
      if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  %s: violation %g\n", c.file, v);
      // Within the band of the feasibility tolerance: not below the exact optimum by more than what 1e-6 of a row
      // buys, nor above it by more than the solver's tolerances leave (the solve without presolve: 145.2169 for
      // #4440, 5e-6 of it).
      if (!CHECK(b.objective >= c.opt - 1e-5 * scale && b.objective <= c.opt + 1e-5 * scale)) {
        std::fprintf(stderr, "  %s: objective %.12g, exact %.12g\n", c.file, b.objective, c.opt);
      }
    }
  }
  CHECK(!PresolveOptions{}.redundant_abs);  // the default (off)
}

TEST(presolve_implied_free_bound_missed_by_the_rows) {
  // The scaled fuzz's cases of a bound dropped that the rows only nearly imply (PresolveOptions::implied_abs,
  // MILP_IMPLIED_ABS; T-0446): substitution 4410001 #1933 (x0 >= 7135081.08444, implied to 1.8e-4 by another row),
  // substitution 4620001 #5119 and sparsify 3990013 #505 (both bounds of x4, at 5.8e7). Without the switch the
  // presolved point misses a row (3.5e-6, 0.875 and 3e-4) and the pipeline solves again without presolve.
  struct Case {
    const char* file;
    double opt;
  };
  SolverParams params = fuzz_params();
  params.deterministic = true;  // as the scaled tests
  for (const Case& c : {Case{"t0446_substitution1933.mps", -0.8125}, Case{"t0446_substitution5119.mps", 5.875},
                        Case{"t0446_sparsify505.mps", -13.59375}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.implied_abs = on;
      const SolveResult b = presolved_solve(m, po, params);
      if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
        std::fprintf(stderr, "  %s, switch %d: %s\n", c.file, on, to_string(b.status));
        continue;
      }
      const double v = m.violation(b.x).max();
      if (!on) {
        // This documents the case, not a requirement: a later fix elsewhere in presolve may drop the check.
        if (!CHECK(v > 1e-6)) std::fprintf(stderr, "  %s, off: violation %g, objective %.12g\n", c.file, v, b.objective);
        continue;
      }
      if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  %s: violation %g\n", c.file, v);
      if (!CHECK_NEAR(b.objective, c.opt, 1e-6 * std::max(1.0, std::abs(c.opt)))) {
        std::fprintf(stderr, "  %s: presolve alone\n", c.file);
      }
    }
  }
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

TEST(presolve_substitution_keeps_input_magnitudes) {
  // An aggregation or substitution x_j = (b - sum a_k x_k) / a_j adds f b to the sides of column j's other rows and
  // f a_k x_k to their activities (f = a_rj / a_j). T-0107's scaled fuzz shifts integer columns to 8e7 .. 2e8: a
  // kept column there, its coefficient grown by f = 136 to 734, put 2.7e11 to 1.5e12 into the rows, beyond what the
  // absolute 1e-6 tolerance can hold (one ulp of 2.7e11 is 3e-5), and the rounding stayed in the sides when later
  // reductions cancelled them. subst1 lost its optimum -63 (-61); probing1 (-20.2936462) and subst2 (-14) ended
  // INFEASIBLE at an empty row of side 4.5e-5 and 2.4e-6 (T-0113's R1; since v0.5.0, default settings). Presolve now
  // shifts such a kept column to its bound (x_k = s + x_k'), or skips the reduction when that does not bring the
  // terms under the input's largest magnitude (PresolveWork::keep_magnitude). Both arms are checked: the default
  // and magnitude_shift off (skip only); and the presolved model stays under the line.
  struct Case {
    const char* name;
    double opt;
    const char* mps;
  };
  const Case cases[] = {
      {"subst1", -63.0,
       "NAME subst1\n"
       "ROWS\n"
       " N  OBJ\n"
       " E  r0\n"
       " E  r1\n"
       " E  r2\n"
       " G  r3\n"
       " E  r4\n"
       " G  r5\n"
       "COLUMNS\n"
       "    MARKER  'MARKER'  'INTORG'\n"
       "    u0  r0  24.955404069043517  r1  -24.9253926138017\n"
       "    u0  r2  -24.955404069043517\n"
       "    u1  OBJ  -3  r0  -24.955404069043517\n"
       "    u1  r5  3403.170166449053\n"
       "    w0  OBJ  -3  r0  -4.991080813808703\n"
       "    w0  r1  6.231348153450425  r4  -957.2158325617753\n"
       "    w1  OBJ  -2  r1  -6.231348153450425\n"
       "    w2  OBJ  -1  r2  8.318468023014505\n"
       "    w2  r5  1134.3900554830177\n"
       "    x0  OBJ  -3  r3  66541.2108364024\n"
       "    x0  r4  957.2158325617753\n"
       "    x1  OBJ  4  r3  66541.2108364024\n"
       "    x1  r4  1914.4316651235506\n"
       "    x2  OBJ  2  r3  66541.2108364024\n"
       "    x2  r4  2871.647497685326\n"
       "    x3  OBJ  3  r3  66541.2108364024\n"
       "    x3  r4  3828.863330247101\n"
       "    x4  OBJ  3  r3  66541.2108364024\n"
       "    x4  r4  4786.079162808876\n"
       "    x5  OBJ  -3  r3  66541.2108364024\n"
       "    x5  r4  5743.294995370652\n"
       "    x6  r3  66541.2108364024  r4  6700.510827932427\n"
       "    x7  OBJ  -2  r3  66541.2108364024\n"
       "    x7  r4  7657.726660494202\n"
       "    x8  OBJ  -2  r3  66541.2108364024\n"
       "    x8  r4  8614.942493055978\n"
       "    x9  OBJ  -1  r3  66541.2108364024\n"
       "    x9  r4  9572.158325617753\n"
       "    x10  OBJ  -2  r3  66541.2108364024\n"
       "    x10  r4  10529.374158179528\n"
       "    MARKER  'MARKER'  'INTEND'\n"
       "RHS\n"
       "    RHS  OBJ  -2538300  r0  1985330854.1303976\n"
       "    RHS  r1  -2e+09  r2  -1999999767.0828953\n"
       "    RHS  r3  66541.2108364024  r4  -622190.291165154\n"
       "    RHS  r5  2000000000.0000002\n"
       "BOUNDS\n"
       " LO  BND  u0  80142956\n"
       " UP  BND  u0  80142962\n"
       " LO  BND  u1  587680\n"
       " UP  BND  u1  587686\n"
       " LO  BND  w0  637\n"
       " UP  BND  w0  665\n"
       " LO  BND  w1  386605\n"
       " UP  BND  w1  386655\n"
       " LO  BND  w2  -174\n"
       " UP  BND  w2  226\n"
       " BV  BND  x0\n"
       " BV  BND  x1\n"
       " BV  BND  x2\n"
       " BV  BND  x3\n"
       " BV  BND  x4\n"
       " BV  BND  x5\n"
       " BV  BND  x6\n"
       " BV  BND  x7\n"
       " BV  BND  x8\n"
       " BV  BND  x9\n"
       " BV  BND  x10\n"
       "ENDATA\n"},
      {"probing1", -20.2936462,
       "NAME probing1\n"
       "ROWS\n"
       " N  OBJ\n"
       " E  r0\n"
       " E  r1\n"
       " E  r2\n"
       " E  r3\n"
       " E  r4\n"
       " E  r5\n"
       " G  r6\n"
       " G  link7\n"
       "COLUMNS\n"
       "    MARKER  'MARKER'  'INTORG'\n"
       "    u0  OBJ  -3  r0  9.845767358887207\n"
       "    u0  r1  -10  r3  -9.999999320000047\n"
       "    u0  r6  9.999999600000017\n"
       "    u1  OBJ  -3  r0  -9.845767358887207\n"
       "    w0  OBJ  1  r0  -2.4614418397218016\n"
       "    w0  r1  -1  r2  734.000965364272\n"
       "    w1  OBJ  3  r1  1\n"
       "    w1  r2  -734.000965364272\n"
       "    w2  OBJ  -2  r2  734.000965364272\n"
       "    w2  r5  -334885.831060481\n"
       "    w3  OBJ  2  r3  1.9999998640000092\n"
       "    x0  OBJ  -3  r4  84.34035380763478\n"
       "    x0  r5  669771.662120962\n"
       "    x1  r4  84.34035380763478  r5  1004657.4931814431\n"
       "    x2  OBJ  3  r4  84.34035380763478\n"
       "    x2  r5  1339543.324241924  link7  27.55905985818248\n"
       "    x3  OBJ  -2  r4  84.34035380763478\n"
       "    x3  r5  1674429.1553024051\n"
       "    x4  OBJ  -2  r4  84.34035380763478\n"
       "    x4  r5  2009314.9863628861\n"
       "    x5  OBJ  1  r4  84.34035380763478\n"
       "    x5  r5  2344200.817423367\n"
       "    x6  OBJ  3  r4  84.34035380763478\n"
       "    x6  r5  2679086.648483848\n"
       "    x7  OBJ  -3  r4  84.34035380763478\n"
       "    x7  r5  3013972.4795443295\n"
       "    x8  r4  84.34035380763478  r5  3348858.3106048102\n"
       "    MARKER  'MARKER'  'INTEND'\n"
       "    y  OBJ  1  r6  -14.999999400000025\n"
       "    y  link7  93.85125654033574\n"
       "RHS\n"
       "    RHS  OBJ  590603027  r0  -2e+09\n"
       "    RHS  r1  1999999911  r2  68262.0897788773\n"
       "    RHS  r3  2e+09  r4  84.34035380763478\n"
       "    RHS  r6  -2000000000.0000002  link7  187.70251308067148\n"
       "RANGES\n"
       "    RNG  r6  199.9999921321869\n"
       "BOUNDS\n"
       " LO  BND  u0  -200000001\n"
       " UP  BND  u0  -199999997\n"
       " LO  BND  u1  3132865\n"
       " UP  BND  u1  3132869\n"
       " LO  BND  w0  418\n"
       " UP  BND  w0  442\n"
       " LO  BND  w1  343\n"
       " UP  BND  w1  394\n"
       " LO  BND  w2  -15\n"
       " UP  BND  w2  41\n"
       " LO  BND  w3  -141\n"
       " UP  BND  w3  259\n"
       " BV  BND  x0\n"
       " BV  BND  x1\n"
       " BV  BND  x2\n"
       " BV  BND  x3\n"
       " BV  BND  x4\n"
       " BV  BND  x5\n"
       " BV  BND  x6\n"
       " BV  BND  x7\n"
       " BV  BND  x8\n"
       " UP  BND  y  2\n"
       "ENDATA\n"},
      {"subst2", -14.0,
       "NAME subst2\n"
       "ROWS\n"
       " N  OBJ\n"
       " E  r0\n"
       " E  r1\n"
       " E  r2\n"
       " L  r3\n"
       "COLUMNS\n"
       "    MARKER  'MARKER'  'INTORG'\n"
       "    u0  OBJ  -2  r0  -193332.58861132\n"
       "    u0  r3  2\n"
       "    u1  OBJ  3\n"
       "    u2  OBJ  2  r0  -193332.58861132\n"
       "    u2  r3  -3\n"
       "    u3  OBJ  -2  r0  193332.58861132\n"
       "    w0  OBJ  3  r0  -16111.049050943333\n"
       "    w0  r2  -396568.33860467793  r3  -3\n"
       "    x0  r1  1  r2  793136.6772093559\n"
       "    x1  OBJ  3  r1  1\n"
       "    x1  r2  1189705.0158140338\n"
       "    x2  r1  1  r2  1586273.3544187117\n"
       "    x3  OBJ  -2  r1  1\n"
       "    x3  r2  1982841.6930233897\n"
       "    x4  r1  1  r2  2379410.0316280676\n"
       "    x5  OBJ  -2  r1  1\n"
       "    x5  r2  2775978.3702327455\n"
       "    x6  OBJ  -4  r1  1\n"
       "    x6  r2  3172546.7088374235\n"
       "    x7  OBJ  3  r1  1\n"
       "    x7  r2  3569115.0474421014\n"
       "    x8  OBJ  -2  r1  1\n"
       "    x8  r2  3965683.3860467793\n"
       "    x9  OBJ  -1  r1  1\n"
       "    x9  r2  4362251.724651458\n"
       "    MARKER  'MARKER'  'INTEND'\n"
       "    y  OBJ  2\n"
       "RHS\n"
       "    RHS  OBJ  5788  r0  -559343400.9506507\n"
       "    RHS  r1  1  r3  -8665\n"
       "BOUNDS\n"
       " LO  BND  u0  -1\n"
       " UP  BND  u0  3\n"
       " LO  BND  u1  -2\n"
       " UP  BND  u1  4\n"
       " LO  BND  u2  2891\n"
       " UP  BND  u2  2895\n"
       " LO  BND  u3  -1\n"
       " UP  BND  u3  5\n"
       " LO  BND  w0  -6\n"
       " UP  BND  w0  60\n"
       " BV  BND  x0\n"
       " BV  BND  x1\n"
       " BV  BND  x2\n"
       " BV  BND  x3\n"
       " BV  BND  x4\n"
       " BV  BND  x5\n"
       " BV  BND  x6\n"
       " BV  BND  x7\n"
       " BV  BND  x8\n"
       " BV  BND  x9\n"
       " UP  BND  y  7\n"
       "ENDATA\n"},
  };
  for (const Case& c : cases) {
    const Model m = read_mps_string(c.mps);
    check_same_answer(m, c.opt, c.name, false);  // default settings
    // The presolved point in the option mixes (it % 4 == 1: magnitude_shift off). probing1 not with the opt-in
    // unit_rows (it % 7 < 4): it divides row 2, 734 (x2 - x3 + x4) = 734 x 93, by 734 first, so x2's substitution
    // from row 0 stays under the line and unshifted, and x2 = 434.000000033 (b / a = 812531894 in double, half an
    // ulp off exactly) fits the divided row but leaves row 2 2.4e-5 off.
    for (int it = 0; it < 12; ++it) {
      if (std::string(c.name) == "probing1" && it % 7 < 4) continue;
      if (!CHECK(compare_with_presolve(m, it) == Status::Optimal)) std::fprintf(stderr, "  %s, case %d\n", c.name, it);
    }
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    for (int shift = 1; shift >= 0; --shift) {
      PresolveOptions opt;
      opt.magnitude_shift = shift != 0;
      Presolver pre;
      CHECK(pre.run(p, opt, kQuiet) == PresolveStatus::Reduced);
      const PresolveStats& st = pre.stats();
      const bool acted = st.mag_cross > 0 && (shift ? st.mag_shifts > 0 : st.mag_skips > 0 && st.mag_shifts == 0);
      if (!CHECK(acted)) std::fprintf(stderr, "  %s, shift %d: the guard did not act\n", c.name, shift);
      // The presolved model's sides and terms |a| x |bound| stay under the line.
      const MipProblem& q = pre.reduced();
      auto finite = [](double v) { return std::abs(v) < 1e12; };
      double mag = 0.0;
      for (Index i = 0; i < q.num_rows(); ++i) {
        if (finite(q.row_lb[i])) mag = std::max(mag, std::abs(q.row_lb[i]));
        if (finite(q.row_ub[i])) mag = std::max(mag, std::abs(q.row_ub[i]));
      }
      for (Index j = 0; j < q.num_cols(); ++j) {
        double v = 0.0;
        if (finite(q.col_lb[j])) v = std::abs(q.col_lb[j]);
        if (finite(q.col_ub[j])) v = std::max(v, std::abs(q.col_ub[j]));
        for (Index t = q.A.begin(j); t < q.A.end(j); ++t) mag = std::max(mag, std::abs(q.A.value[t]) * v);
      }
      if (!CHECK(mag <= st.mag_line)) {
        std::fprintf(stderr, "  %s, shift %d: %g above %g\n", c.name, shift, mag, st.mag_line);
      }
    }
  }
}

TEST(presolve_sources_of_carried_violations) {
  // The steps that moved rows away from the point within the tolerances, so that the presolved point needed the
  // postsolve repair or presolve called the model infeasible (T-0116, T-0121's C1 and C3; scaled fuzz models in
  // tests/data/regression, since v0.5.0, default settings):
  //   c1_* / r2x_random4452: a continuous column fixed by a forcing row at a bound propagation had widened
  //        (2.2500000000299583 for 2.25; times 1.45e6 in another row, 4.35e-5) is fixed at the implied value;
  //   c3_*: aggregation rounded the integer x_k's bounds with feas_tol / max(1, |a_k / a_j|) where the row allows
  //        feas_tol / |a_k| (7943: [0, 0.999999892] became [0, 0], the point has x_k = 1): INFEASIBLE.
  // Presolve with the default options, the reduced model solved and the point postsolved without the solver's
  // repair: within 1e-6 of every row and bound, at the known optimum.
  struct Case {
    const char* file;
    double opt;
  };
  for (const Case& c : {Case{"t0116_r2x_random4452.mps", -23.625}, Case{"t0116_c1_sparsify1778.mps", 0.0},
                        Case{"t0116_c3_random7943.mps", 12.0}, Case{"t0116_c3_substitution1143.mps", -1.5}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    const SolveResult b = presolved_solve(m, PresolveOptions{}, fuzz_params());
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  %s: %s\n", c.file, to_string(b.status));
      continue;
    }
    const double v = m.violation(b.x).max();
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  %s: violation %g\n", c.file, v);
    if (!CHECK_NEAR(b.objective, c.opt, 1e-6 * std::max(1.0, std::abs(c.opt)))) std::fprintf(stderr, "  %s\n", c.file);
  }
}

TEST(presolve_fixed_column_keeps_its_bounds_margin) {
  // A continuous column put at one bound carries that bound's margin into its rows, not the other's (T-0116, scaled
  // fuzz structured 1937). c1 >= L (link6's singleton, margin 1e-6) and c1 <= L + 3.24 b1 (link7, at 6.2e8): link7's
  // implied upper bound was widened by 1e-11 x 6.2e8, dual fixing put c1 at its lower bound, and the widening (8.7e-3)
  // was charged to link7; its singleton then rounded b1 >= 1.1e-5 down to b1 >= 0. With b1 = 0 the point misses link6
  // by 3.55e-5 (presolve's optimum 18.66, the model's 15.66). Since commit 1 of T-0116 only, before any release.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0116_m_structured1937.mps");
  const SolveResult b = presolved_solve(m, PresolveOptions{}, fuzz_params());
  REQUIRE(b.status == Status::Optimal && b.has_solution);
  const double v = m.violation(b.x).max();
  if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  violation %g\n", v);
  CHECK_NEAR(b.objective, 15.6643916165, 1e-6 * 15.6643916165);
}

TEST(presolve_shifted_column_keeps_its_raw_bound) {
  // The magnitude guard's shift x_k = s + x_k' (T-0115) moves a bound propagation widened and the raw value behind it
  // (T-0116's C1) with the column. Row a implies y <= 50000002.3, which propagation widens by 6.5e-4 (1e-11 of the
  // value plus the activity's rounding) and records the raw value. Aggregating x out of e (x = (y - 5e7) / 2) puts
  // 50 y into g, 2.5e9 against the line 5.63e8, so y is shifted by s = 50000002 first. Row f, tight at y's widened
  // bound, is then forcing and fixes y at its upper bound. With the widened bound and its raw value left in the old
  // coordinates, the shifted bound no longer matched them and y was fixed at the widened 0.300651 + s: row a missed by
  // 6.5e-4. It is fixed at the raw 0.3 + s (T-0133; since T-0115, before any release).
  const Model m = read_mps_string("NAME shiftraw\n"
                                  "ROWS\n"
                                  " N  OBJ\n"
                                  " L  a\n"
                                  " E  e\n"
                                  " G  f\n"
                                  " G  g\n"
                                  "COLUMNS\n"
                                  "    y  OBJ  1  a  1\n"
                                  "    y  e  -1\n"
                                  "    x  e  2  f  0.0001\n"
                                  "    x  g  100\n"
                                  "    z1  OBJ  -1  a  1\n"
                                  "    z  OBJ  1  f  1\n"
                                  "    w  OBJ  1  g  -1\n"
                                  "RHS\n"
                                  "    RHS  a  50000002.3  e  -50000000\n"
                                  "    RHS  f  1.000115033  g  114.5\n"
                                  "BOUNDS\n"
                                  " LO  BND  y  50000002.2995\n"
                                  " UP  BND  y  51000000\n"
                                  " UP  BND  z1  1\n"
                                  " UP  BND  z  1\n"
                                  " FR  BND  x\n"
                                  " UP  BND  w  1\n"
                                  "ENDATA\n");
  const long long shifts = g_stats.mag_shifts;
  const SolveResult b = presolved_solve(m, PresolveOptions{}, fuzz_params());
  CHECK(g_stats.mag_shifts == shifts + 1);  // the case's premise: y was shifted
  REQUIRE(b.status == Status::Optimal && b.has_solution);
  if (!CHECK_NEAR(b.x[0], 50000002.3, 1e-7)) std::fprintf(stderr, "  y = %.17g\n", b.x[0]);
  const double v = m.violation(b.x).max();
  if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  violation %g\n", v);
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

// Integer columns of [0, 2]: four doubleton equations, three longer ones (each with a column that can go), and
// inequalities over all of them. Every substitution is one between integer points: whichever of them a presolve makes,
// its feasible points are those of the model.
MipProblem stoppable_model() {
  Builder b;
  std::vector<Index> x;
  for (const double c : {3, -2, 4, -5, 1, 2, -3, 1, -1, 2, -4}) x.push_back(b.col(c, 0.0, 2.0, true));
  b.row(2.0, 2.0, {{x[4], 1.0}, {x[0], 1.0}});
  b.row(0.0, 0.0, {{x[5], 1.0}, {x[1], -1.0}});
  b.row(2.0, 2.0, {{x[6], 1.0}, {x[2], 1.0}});
  b.row(0.0, 0.0, {{x[7], 1.0}, {x[3], -1.0}});
  b.row(3.0, 3.0, {{x[8], 1.0}, {x[0], 1.0}, {x[1], 1.0}});
  b.row(2.0, 2.0, {{x[9], 1.0}, {x[2], 1.0}, {x[3], 1.0}});
  b.row(4.0, 4.0, {{x[10], 1.0}, {x[4], 1.0}, {x[1], 1.0}, {x[3], 1.0}});
  b.row(-kInf, 9.0, {{x[4], 2.0}, {x[5], 3.0}, {x[6], 1.0}, {x[7], 2.0}, {x[0], 1.0}});
  b.row(2.0, kInf, {{x[8], 1.0}, {x[6], 1.0}, {x[10], 1.0}, {x[5], -1.0}});
  b.row(-kInf, 5.0, {{x[9], 2.0}, {x[7], 1.0}, {x[4], 1.0}, {x[2], 1.0}});
  return b.build();
}

// The feasible points of pre's problem, back in the columns of p (the model), sorted; each has p's objective.
std::vector<std::vector<double>> restored_points(const MipProblem& p, const Presolver& pre) {
  std::vector<std::vector<double>> out;
  for (const std::vector<double>& y : enumerate_feasible(pre.reduced())) {
    out.push_back(pre.postsolve(y));
    CHECK_NEAR(p.objective(out.back()), pre.reduced().objective(y), 1e-9);
  }
  std::sort(out.begin(), out.end());
  return out;
}

// Binaries with a row "at most one of them" for each set; cost is minimized. A Model, since a builder is empty once it
// has built: the problem below comes from the same one that is solved.
Model packing_model(const std::vector<double>& cost, const std::vector<std::vector<Index>>& sets) {
  Builder b;
  for (const double c : cost) b.col(c, 0.0, 1.0, true);
  for (const std::vector<Index>& s : sets) {
    std::vector<std::pair<Index, double>> row;
    for (const Index j : s) row.push_back({j, 1.0});
    b.row(-kInf, 1.0, row);
  }
  return b.b.build();
}

MipProblem problem_of(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

// Whether one row of p (every row a sum of binaries that is at most 1) contains both columns.
bool one_row_has(const MipProblem& p, Index u, Index v) {
  const SparseMatrix R = p.A.transpose();
  for (Index i = 0; i < p.num_rows(); ++i) {
    const auto from = R.index.begin() + R.start[i], to = R.index.begin() + R.start[i + 1];
    if (std::find(from, to, u) != to && std::find(from, to, v) != to) return true;
  }
  return false;
}

bool same_rows(const MipProblem& a, const MipProblem& b) {
  return a.A.start == b.A.start && a.A.index == b.A.index && a.A.value == b.A.value && a.row_lb == b.row_lb &&
         a.row_ub == b.row_ub;
}

// The presolve steps that would take the rows before the clique merging does (T-1358's list).
const char* const kOnlyCliqueMerging =
    "bounds,coef,parallel,parallel_cols,dominated,dual,dual_agg,aggregation,cliqueext,substitution,probing,sparsify,"
    "implint,group_prop,int_div,merge_items,vi_agg,vi_binary_early,parity_fix";

// T-1358's find: x0 + x3 <= 1 goes when x1 + x2 <= 1 or x0 + x2 <= 1 is taken first (the order is the hash's, and
// differs between standard libraries). Optimum 14.
const std::vector<double> kLostPairCost{-10, -1, -2, -10, -3, -4};
const std::vector<std::vector<Index>> kLostPairSets{{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3, 4, 5}};
// The same in every order: the first clique takes x0 + x1 <= 1 and one of the other two pair rows, and the last one is
// alone in its clique (tests/data/regression/clique_merge_pair_row.lp). Optimum 20.
const std::vector<double> kAlwaysLostCost{-15, -1, -10, -10, -1, -2};
const std::vector<std::vector<Index>> kAlwaysLostSets{{0, 1}, {0, 2}, {0, 3}, {1, 2, 4}, {1, 3, 5}};

}  // namespace

// MILP_CLIQUE_MERGE_KEEP (T-1380): a pair row goes only with a clique row that contains the pair.
TEST(presolve_clique_merge_keeps_pair_rows) {
  for (const bool always : {false, true}) {
    const std::vector<std::vector<Index>>& sets = always ? kAlwaysLostSets : kLostPairSets;
    const Model model = packing_model(always ? kAlwaysLostCost : kLostPairCost, sets);
    const MipProblem p = problem_of(model);
    const auto pts = enumerate_feasible(p);

    // The step alone. Without the switch: a pair row is lost, and with it the model has points it did not have.
    MipProblem off = p, on = p;
    CliqueMergeStats s;
    CHECK(merge_cliques(off, 10000, false, &s) > 0);
    if (always) CHECK(s.lost == 1 && s.open == 1);
    CHECK_EQ(s.kept, 0);
    CHECK_EQ(enumerate_feasible(off).size() > pts.size(), s.open > 0);
    CHECK(merge_cliques(on, 10000, true, &s) > 0);
    CHECK(s.lost == 0 && s.open == 0);
    if (always) CHECK_EQ(s.kept, 1);
    CHECK(enumerate_feasible(on) == pts);
    for (const std::vector<Index>& c : sets) {
      for (size_t i = 0; i < c.size(); ++i)
        for (size_t j = i + 1; j < c.size(); ++j) CHECK(one_row_has(on, c[i], c[j]));
    }

    // The presolve: its counts, and the total over the process.
    PresolveOptions o = only(false, false, false, false, false);
    o.clique_extension = o.implied_int = o.parity_fix = false;
    o.vi_binary_early = false;
    o.vi_agg = 0;
    CHECK(o.clique_merge_keep);  // the default since T-1422
    o.clique_merge_keep = false;
    const long long lost0 = Presolver::clique_lost_total();
    Presolver a;
    REQUIRE(a.run(p, o, kQuiet) == PresolveStatus::Reduced);
    CHECK_EQ(Presolver::clique_lost_total() - lost0, a.stats().clique_lost);
    if (always) CHECK(a.stats().clique_lost == 1 && a.stats().clique_lost_open == 1);
    const long long lost1 = Presolver::clique_lost_total();
    o.clique_merge_keep = true;
    Presolver k;
    REQUIRE(k.run(p, o, kQuiet) == PresolveStatus::Reduced);
    CHECK_EQ(Presolver::clique_lost_total(), lost1);
    CHECK(k.stats().clique_lost == 0 && k.stats().clique_lost_open == 0);
    if (always) CHECK_EQ(k.stats().clique_kept, 1);
    REQUIRE(k.reduced().num_cols() == p.num_cols());
    CHECK(one_row_has(k.reduced(), 0, 3));
    CHECK(enumerate_feasible(k.reduced()) == pts);

    // The solve (that it is one solve: cli_regressions, test_clique_merge_keeps_pair_rows).
    milp_test::ScopedEnv env("MILP_PRESOLVE_OFF", kOnlyCliqueMerging);
    env.set("MILP_CLIQUE_MERGE_KEEP", "1");
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    const SolveResult r = solve(model, params);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, always ? -20.0 : -14.0, 1e-9);
  }
}

// Where the clique row is added the switch changes nothing: four columns, each two of them in a pair row, make one
// clique from whichever row it grows; the pair row beside them is in no clique of three and stays.
TEST(presolve_clique_merge_keep_added_rows_unchanged) {
  const MipProblem p = problem_of(
      packing_model({-1, -2, -3, -4, -5, -6}, {{0, 1}, {0, 2}, {0, 3}, {4, 5}, {1, 2}, {1, 3}, {2, 3}}));
  MipProblem off = p, on = p;
  CliqueMergeStats a, k;
  CHECK_EQ(merge_cliques(off, 10000, false, &a), 6);
  CHECK_EQ(merge_cliques(on, 10000, true, &k), 6);
  CHECK(a.lost == 0 && a.open == 0 && a.kept == 0);
  CHECK(k.lost == 0 && k.open == 0 && k.kept == 0);
  CHECK(same_rows(off, on));
  CHECK_EQ(on.num_rows(), 2);
  CHECK(one_row_has(on, 0, 3) && one_row_has(on, 1, 2) && one_row_has(on, 4, 5));
  CHECK(enumerate_feasible(on) == enumerate_feasible(p));
}

// Small set-packing models, their points enumerated before and after the merging, and every tenth solved with and
// without presolve. Which models lose a row depends on the hash's order; that some do is checked.
TEST(presolve_clique_merge_keep_enumerated) {
  std::mt19937 rng(1380);
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  int lost = 0, open = 0, kept = 0, merged = 0;
  for (int t = 0; t < 2000; ++t) {
    const int n = uni(4, 8), density = uni(2, 6);
    std::vector<double> cost;
    for (int j = 0; j < n; ++j) cost.push_back(-uni(1, 12));
    std::vector<std::vector<Index>> sets;
    for (Index u = 0; u < n; ++u)
      for (Index v = u + 1; v < n; ++v)
        if (uni(1, 10) <= density) sets.push_back({u, v});
    for (int r = uni(0, 3); r > 0; --r) {
      std::set<Index> s;
      const size_t len = static_cast<size_t>(uni(3, 4));
      while (s.size() < len) s.insert(uni(0, n - 1));
      sets.emplace_back(s.begin(), s.end());
    }
    if (sets.empty()) continue;
    const Model model = packing_model(cost, sets);
    const MipProblem p = problem_of(model);
    const auto pts = enumerate_feasible(p);
    MipProblem off = p, on = p;
    CliqueMergeStats a, k;
    merge_cliques(off, 10000, false, &a);
    merged += merge_cliques(on, 10000, true, &k) > 0;
    CHECK(k.lost == 0 && k.open == 0);
    CHECK(enumerate_feasible(on) == pts);
    for (const std::vector<Index>& c : sets) CHECK(one_row_has(on, c[0], c[1]));
    // Without the switch the points stay exactly where the counter names no open pair; and no clique passed over with
    // the switch: the same rows without it.
    CHECK_EQ(enumerate_feasible(off) == pts, a.open == 0);
    if (k.kept == 0) CHECK(a.lost == 0 && same_rows(off, on));
    lost += a.lost > 0, open += a.open > 0, kept += k.kept > 0;
    if (t % 10 != 0) continue;
    milp_test::ScopedEnv env("MILP_PRESOLVE_OFF", kOnlyCliqueMerging);
    env.set("MILP_CLIQUE_MERGE_KEEP", "1");
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    const SolveResult with = solve(model, params);
    params.presolve = false;
    const SolveResult without = solve(model, params);
    double best = 0.0;  // the point 0 is feasible
    for (const std::vector<double>& x : pts) best = std::min(best, p.objective(x));
    CHECK(best < 0.0);
    CHECK(with.status == Status::Optimal && without.status == Status::Optimal);
    CHECK_NEAR(with.objective, best, 1e-9);
    CHECK_NEAR(without.objective, best, 1e-9);
  }
  std::printf("  %d of 2000 merged; without the switch %d lose a pair row, %d of them points' only row; %d keep one with it\n",
              merged, lost, open, kept);
  CHECK(open >= 20);
  CHECK(kept >= 20);
}

// MILP_PRESOLVE_DEADLINE (T-1327; on by default since T-1389): a presolve that a limit stops inside its loops over the
// equations.
TEST(presolve_deadline_stops_between_reductions) {
  const MipProblem p = stoppable_model();
  std::vector<std::vector<double>> pts = enumerate_feasible(p);
  std::sort(pts.begin(), pts.end());
  REQUIRE(pts.size() > 5);
  PresolveOptions off = only_subst();
  off.aggregation = true;
  off.deadline = 0;
  PresolveOptions on = off;
  on.deadline = 1;

  // Without a limit the switch changes nothing, the work count included.
  Presolver a, b;
  long long w = work::now();
  REQUIRE(a.run(p, off, kQuiet) == PresolveStatus::Reduced);
  const long long work_off = work::now() - w;
  w = work::now();
  REQUIRE(b.run(p, on, kQuiet) == PresolveStatus::Reduced);
  CHECK_EQ(work::now() - w, work_off);
  const long long aggs = a.stats().aggregations, subs = a.stats().substitutions;
  CHECK(aggs >= 2);
  CHECK(subs >= 2);
  CHECK_EQ(b.stats().aggregations, aggs);
  CHECK_EQ(b.stats().substitutions, subs);
  CHECK(b.reduced().row_lb == a.reduced().row_lb && b.reduced().row_ub == a.reduced().row_ub);
  CHECK(b.reduced().A.value == a.reduced().A.value && b.reduced().cost == a.reduced().cost);
  CHECK(!b.stats().stopped);
  CHECK_EQ(b.stats().stopped_step, 0);
  CHECK_EQ(a.stats().loop_work, 0);
  CHECK(b.stats().loop_work > 0);
  CHECK(restored_points(p, a) == pts);

  // A work stop at every count of the run: whichever reductions are made, the points and their objectives are the model's.
  std::set<long long> in_aggregate, in_substitute;  // the reductions made by the runs stopped in each loop
  bool ended = false;
  for (long long n = 0; n <= work_off + b.stats().loop_work + 1; ++n) {
    const work::StopScope stop(work::now() + n);
    Presolver pre;
    REQUIRE(pre.run(p, on, kQuiet) == PresolveStatus::Reduced);
    const PresolveStats& st = pre.stats();
    CHECK(restored_points(p, pre) == pts);
    CHECK(st.stopped || (st.aggregations == aggs && st.substitutions == subs));
    CHECK(st.stopped_step == 0 || st.stopped);
    if (st.stopped_step == 1) in_aggregate.insert(st.aggregations + st.substitutions);
    if (st.stopped_step == 2) in_substitute.insert(st.aggregations + st.substitutions);
    ended = ended || !st.stopped;
  }
  CHECK(ended);
  CHECK(in_aggregate.size() >= 2 && *in_aggregate.rbegin() < aggs + subs);
  CHECK(in_substitute.size() >= 2 && *in_substitute.rbegin() < aggs + subs);

  // The clock: a deadline that has passed stops it before the first round; without the switch nobody looks.
  const DeadlineScope past(0.0);
  Presolver c, d;
  REQUIRE(c.run(p, on, kQuiet) == PresolveStatus::Reduced);
  CHECK(c.stats().stopped);
  CHECK_EQ(c.stats().aggregations + c.stats().substitutions, 0);
  CHECK(restored_points(p, c) == pts);
  REQUIRE(d.run(p, off, kQuiet) == PresolveStatus::Reduced);
  CHECK_EQ(d.stats().aggregations, aggs);
  CHECK_EQ(d.stats().substitutions, subs);
}

// The solver sets the limits: in deterministic mode counts of work, the work limit and the time limit's worth. Both are
// 100000 units here, reached after a little more than half of the 400 substitutions.
TEST(presolve_deadline_deterministic_by_work) {
  // x_k + x_(k+1) = 1 for 400 k, and one long row over all of them for the substitutions to walk.
  Builder b;
  std::vector<std::pair<Index, double>> all;
  for (int k = 0; k <= 400; ++k) all.push_back({b.col(k % 7 - 3.0, 0.0, 1.0, true), 1.0 + k % 5});
  for (int k = 0; k < 400; ++k) b.row(1.0, 1.0, {{all[k].first, 1.0}, {all[k + 1].first, 1.0}});
  b.row(-kInf, 700.0, all);
  const Model m = b.b.build();
  const auto rows = [&m](const char* on, double time_limit, double work_limit) {
    milp_test::ScopedEnv env("MILP_PRESOLVE_DEADLINE", on);
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    params.deterministic = true;
    params.time_limit = time_limit;
    params.work_limit = work_limit;
    const PresolveSummary s = solve(m, params).stats.presolve;
    CHECK(s.ran);
    CHECK_EQ(s.rows_before, 401);
    return s.rows;
  };
  const Index full = rows("0", 1e4, -1.0);
  CHECK_EQ(rows("1", 1e4, -1.0), full);
  CHECK_EQ(rows("0", 1e4, 1e5), full);
  const Index at_work = rows("1", 1e4, 1e5);
  CHECK(at_work > full && at_work < 401);
  CHECK_EQ(rows("1", 1e4, 1e5), at_work);
  CHECK_EQ(rows(nullptr, 1e4, 1e5), at_work);  // the default since T-1389
  const Index at_time = rows("1", 1e-4, -1.0);
  CHECK(at_time > full && at_time < 401);
  CHECK_EQ(rows("1", 1e-4, -1.0), at_time);
}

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
    set_presolve_env("MILP_PRESOLVE_DUAL_EQ", on ? (had ? saved.c_str() : "1") : nullptr);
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
  // With probing's slack given back (MILP_PROBE_EXACT_SLACK) these domains stay refused: their widths are real (or
  // the data off the grid where the arithmetic is exact), so the switch finds no further equivalence in them.
  auto equivs = [](const Model& m, int exact) {
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    PresolveOptions o;
    o.probe_exact_slack = exact;
    Presolver pre;
    pre.run(p, o, kQuiet);
    return pre.stats().probing_equivs;
  };
  std::vector<std::pair<std::string, Model>> refused = {
      {"case 9978", small}, {"fuzz", fuzz}, {"1650", c1650}, {"191", c191}};
  for (const double B : {5e6, 2e7}) {
    for (const double dz : {0.0, 1e-6, 5e-6, 2e-5}) {
      refused.push_back({"B " + std::to_string(B) + " dz " + std::to_string(dz), scaled(B, dz)});
    }
  }
  for (const auto& [name, m] : refused) {
    // Level 1 (liftings and equivalences) and 2 (the equivalences only) alike.
    const long long off = equivs(m, 0);
    for (int level : {1, 2}) {
      const long long on = equivs(m, level);
      if (!CHECK_EQ(on, off)) {
        std::fprintf(stderr, "  %s: %lld equivalences with the switch at %d, %lld without\n", name.c_str(), on, level,
                     off);
      }
    }
  }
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
    po.exact_slack = exact_slack_env() || it % 2 == 1;
    po.exact_slack_lift = exact_slack_env() ? exact_slack_env() == 1 : it % 4 != 3;  // MILP_PROBE_EXACT_SLACK=2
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
    if (mode == 0 && !pr.lifts.empty()) {
      // The problem with the first liftings of presolve's order, as MILP_LIFT_SYM may cut it (lift_symmetry.hpp): with
      // any number of them no feasible point is lost, and the choice never goes past the cap.
      const std::vector<size_t> order = lift_order(pr);
      for (const int value : {1, 2, 3}) {
        const LiftChoice choice = choose_lifts(p, pr, order, p.A.nnz() / 10, kInf, value);
        CHECK(choice.take <= choice.under_cap && choice.under_cap <= order.size());
        CHECK(choice.acts || choice.take == choice.under_cap);
      }
      bool all = true;
      for (size_t count = 0; count <= order.size(); ++count) {
        const MipProblem q = with_lifts(p, pr, order, count);
        for (const auto& x : pts) {
          std::vector<double> act(p.num_rows(), 0.0);
          for (Index j = 0; j < p.num_cols(); ++j) {
            for (Index k = q.A.begin(j); k < q.A.end(j); ++k) act[q.A.index[k]] += q.A.value[k] * x[j];
          }
          for (Index i = 0; i < p.num_rows(); ++i) all = all && act[i] >= q.row_lb[i] - 1e-9 && act[i] <= q.row_ub[i] + 1e-9;
        }
      }
      if (!CHECK(all)) std::fprintf(stderr, "  case %d: a prefix of the liftings cuts off a feasible point\n", it);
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

// MILP_PRESOLVE_DEADLINE=2 (T-1358), step by step on enumerable models, each stopped at work counts all along its run: what
// it gives then is whole reductions, so that the feasible points stay what they were.
TEST(clique_extension_stopped_keeps_the_points) {
  std::mt19937 rng(fuzz_seed(135801u));
  const int iters = fuzz_iters(milp_test::sanitized_count(400, 10));
  long long partial = 0, collecting = 0;  // stopped runs with reductions, and without any
  for (int it = 0; it < iters; ++it) {
    const MipProblem p = random_enum_model(rng);
    const auto pts = enumerate_feasible(p);
    MipProblem whole = p;
    CliqueExtendStats all;
    const bool changed = extend_cliques(whole, 1000000, &all);
    CHECK(!all.stopped);
    bool ended = false;
    const long long step = 1 + all.walked / 40;
    for (long long w = 0; w <= all.walked + step; w += step) {
      const work::StopScope stop(work::now() + w);
      MipProblem q = p;
      CliqueExtendStats cs;
      const bool ch = extend_cliques(q, 1000000, &cs, StepStop::here());
      if (cs.stopped) {
        CHECK(cs.walked <= all.walked);
        ++(ch ? partial : collecting);
      } else {
        ended = true;
        CHECK_EQ(ch, changed);
        CHECK_EQ(cs.walked, all.walked);
        CHECK(q.A.index == whole.A.index && q.A.value == whole.A.value && q.col_ub == whole.col_ub && q.row_ub == whole.row_ub);
      }
      if (!CHECK(enumerate_feasible(q) == pts)) {
        std::fprintf(stderr, "  case %d: clique extension stopped at %lld of %lld changes the points\n", it, w, all.walked);
      }
    }
    CHECK(ended);
    // The clock, and no stop at all: the default argument.
    const DeadlineScope past(0.0);
    MipProblem q = p, r = p;
    CliqueExtendStats cs;
    CHECK(!extend_cliques(q, 1000000, &cs, StepStop::here()));
    CHECK((cs.stopped || cs.cliques == 0) && q.A.value == p.A.value && q.col_ub == p.col_ub);  // no clique: no loop to stop
    CHECK_EQ(extend_cliques(r, 1000000, &cs), changed);
    CHECK(!cs.stopped);
  }
  std::printf("  clique extension: %lld stopped runs with reductions, %lld without\n", partial, collecting);
  CHECK(partial > iters / 4);
  CHECK(collecting > iters);
}

TEST(probing_stopped_keeps_the_points) {
  std::mt19937 rng(fuzz_seed(135802u));
  const int iters = fuzz_iters(milp_test::sanitized_count(300, 10));
  long long stopped = 0, some = 0;  // stopped passes, and those of them that found something
  const auto same = [](const ProbingResult& a, const ProbingResult& b) {
    bool eq = a.infeasible == b.infeasible && a.stopped == b.stopped && a.probes == b.probes && a.work == b.work &&
              a.setup == b.setup && a.lb == b.lb && a.ub == b.ub && a.conflicts == b.conflicts &&
              a.equiv.size() == b.equiv.size() && a.lifts.size() == b.lifts.size();
    for (size_t t = 0; eq && t < a.equiv.size(); ++t) {
      eq = a.equiv[t].y == b.equiv[t].y && a.equiv[t].x == b.equiv[t].x && a.equiv[t].v0 == b.equiv[t].v0 &&
           a.equiv[t].v1 == b.equiv[t].v1;
    }
    for (size_t t = 0; eq && t < a.lifts.size(); ++t) {
      eq = a.lifts[t].row == b.lifts[t].row && a.lifts[t].col == b.lifts[t].col && a.lifts[t].delta == b.lifts[t].delta &&
           a.lifts[t].one == b.lifts[t].one;
    }
    return eq;
  };
  for (int it = 0; it < iters; ++it) {
    const MipProblem p = random_enum_model(rng);
    const auto pts = enumerate_feasible(p);
    for (const int batch : {0, 4}) {  // one candidate at a time; batches of 4, on 1 and on 4 threads
      ProbingOptions po;
      po.lift = true;
      po.max_conflicts = 100000;
      po.batch = batch;
      po.par_min = 0;
      const ProbingResult whole = probe_binaries(p, 10000000, po);
      CHECK(!whole.stopped);
      const long long total = whole.setup + whole.work, step = 1 + total / 25;
      bool ended = false;
      for (long long w = 0; w <= total + step; w += step) {
        const work::StopScope stop(work::now() + w);
        po.threads = 1;
        po.stop = StepStop::here();
        const ProbingResult pr = probe_binaries(p, 10000000, po);
        if (batch > 0) {
          po.threads = 4;
          if (!CHECK(same(pr, probe_binaries(p, 10000000, po)))) {
            std::fprintf(stderr, "  case %d: probing stopped at %lld of %lld differs between 1 and 4 threads\n", it, w, total);
          }
        }
        if (pr.stopped) {
          ++stopped;
          some += pr.infeasible || !pr.conflicts.empty() || !pr.equiv.empty() || !pr.lifts.empty() || pr.lb != p.col_lb ||
                  pr.ub != p.col_ub;
          // (A whole pass that proves infeasibility in a batch counts no probe of it after that one.)
          CHECK(pr.probes <= whole.probes || (batch > 0 && whole.infeasible && !pr.infeasible));
        } else {
          ended = true;
          // Infeasible in one probe of a batch: others of the batch may have been cut short, and are not counted.
          CHECK(pr.infeasible ? whole.infeasible : same(pr, whole));
        }
        if (pr.infeasible) {
          CHECK(pts.empty());
          continue;
        }
        const MipProblem lifted = with_lifts(p, pr, lift_order(pr), pr.lifts.size());
        bool ok = true;
        for (const auto& x : pts) {
          for (Index j = 0; j < p.num_cols(); ++j) ok = ok && x[j] >= pr.lb[j] - 1e-9 && x[j] <= pr.ub[j] + 1e-9;
          for (const ProbingResult::Equiv& e : pr.equiv) {
            ok = ok && std::abs(x[e.y] - (e.v0 + (e.v1 - e.v0) * x[e.x])) <= 1e-9;
          }
          for (const auto& [a, c] : pr.conflicts) ok = ok && !(x[a >> 1] == (a & 1) && x[c >> 1] == (c & 1));
          ok = ok && lifted.max_violation(x) <= 1e-9;
        }
        if (!CHECK(ok)) {
          std::fprintf(stderr, "  case %d, batch %d: probing stopped at %lld of %lld cuts off a point\n", it, batch, w, total);
        }
      }
      CHECK(ended);
      // The clock: a deadline that has passed, before the first probe.
      const DeadlineScope past(0.0);
      po.threads = 1;
      po.stop = StepStop::here();
      const ProbingResult none = probe_binaries(p, 10000000, po);
      CHECK(none.stopped && !none.infeasible);
      CHECK_EQ(none.probes, 0);
      CHECK(none.conflicts.empty() && none.equiv.empty() && none.lifts.empty());
    }
  }
  std::printf("  probing: %lld stopped passes, %lld of them with reductions\n", stopped, some);
  CHECK(stopped > 10 * iters);
  CHECK(some > 2 * iters);
}

TEST(presolve_deadline_stops_the_later_steps) {
  // The whole presolve with probing and the clique extension, stopped at work counts all along: the round trip of
  // presolve_probing_round_trip_enumerated each time. Without a limit value 2 reduces what 0 and 1 do.
  std::mt19937 rng(fuzz_seed(135803u));
  const int iters = fuzz_iters(milp_test::sanitized_count(250, 10));
  long long compared = 0, at_clique = 0, at_probing = 0, between = 0, ended = 0;
  for (int it = 0; it < iters; ++it) {
    const MipProblem p = random_enum_model(rng);
    PresolveOptions o = only_probing();
    o.aggregation = o.substitution = it % 3 == 0;
    o.probing_cliques = it % 2 == 1;
    // Not the merge of pair rows into cliques after the loop, stopped or not: it can remove a pair row x + y <= 1 that is
    // in no clique row it adds (T-1380: merge_cliques, `covered` = 1; seed 16, case 952 of 5000).
    o.clique_merging = false;
    o.deadline = 0;
    Presolver off;
    const PresolveStatus st = off.run(p, o, kQuiet);
    long long total = 0;
    for (const int level : {1, 2}) {
      o.deadline = level;
      Presolver on;
      const long long w = work::now();
      REQUIRE(on.run(p, o, kQuiet) == st);
      total = work::now() - w + on.stats().loop_work;
      CHECK(!on.stats().stopped);
      CHECK_EQ(on.stats().stopped_step, 0);
      if (st != PresolveStatus::Reduced) continue;
      CHECK(on.reduced().A.value == off.reduced().A.value && on.reduced().A.index == off.reduced().A.index);
      CHECK(on.reduced().col_lb == off.reduced().col_lb && on.reduced().col_ub == off.reduced().col_ub);
      CHECK(on.reduced().row_lb == off.reduced().row_lb && on.reduced().row_ub == off.reduced().row_ub);
    }
    const long long step = 1 + total / 30;
    for (long long w = 0; w <= total + step; w += step) {
      const work::StopScope stop(work::now() + w);
      Presolver pre;
      if (!check_round_trip(p, o, it, pre, &compared)) continue;
      const PresolveStats& s = pre.stats();
      CHECK(s.stopped_step == 0 || s.stopped);
      at_clique += s.stopped_step == 3, at_probing += s.stopped_step == 4;
      between += s.stopped && s.stopped_step == 0;
      ended += !s.stopped;
    }
  }
  std::printf("  presolve at level 2: stopped %lld times in the clique extension, %lld in probing, %lld between two steps; "
              "%lld not stopped; %lld compared exactly\n", at_clique, at_probing, between, ended, compared);
  CHECK(at_clique > iters / 4);
  CHECK(at_probing > iters);
  CHECK(between > iters);
  CHECK(ended > iters / 4);
  CHECK(compared > 5 * iters);
}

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
    optimal += compare_random(m, it, -1, it % 3 == 2 ? &plain : nullptr) == Status::Optimal;
  }
  const long long subst = g_stats.substitutions, by_rows = g_stats.subst_implied, grew = g_stats.subst_fill;
  std::printf("  substitution models: %d optimal, %lld kept rows grew\n", optimal, grew);
  print_coverage("substitution");
  CHECK(optimal > iters / 3);
  CHECK(subst > iters / 10);
  CHECK(by_rows > iters / 40);
  CHECK(grew > iters / 100);
}

namespace {

// Two presolves that gave the same problem, entry for entry and to the bit, by the same steps.
bool same_presolve(const Presolver& a, const Presolver& b) {
  const MipProblem &p = a.reduced(), &q = b.reduced();
  return p.A.num_major == q.A.num_major && p.A.num_minor == q.A.num_minor && p.A.start == q.A.start &&
         p.A.index == q.A.index && p.A.value == q.A.value && p.row_lb == q.row_lb && p.row_ub == q.row_ub &&
         p.col_lb == q.col_lb && p.col_ub == q.col_ub && p.cost == q.cost && p.is_int == q.is_int && p.offset == q.offset &&
         a.col_map() == b.col_map() && a.steps() == b.steps() && a.stats().rounds == b.stats().rounds &&
         a.stats().aggregations == b.stats().aggregations && a.stats().substitutions == b.stats().substitutions;
}

// Two long rows over the columns of 300 doubleton equations and 300 equations of three columns, each with decimals (the
// coefficients that the substitutions make are rounded: subst_roundoff's records). Of an equation's columns the long rows
// hold the one that goes, and of the others some (written in place, or cancelled) and some not (new entries).
MipProblem long_row_model() {
  Builder b;
  std::vector<std::pair<Index, double>> all, half;
  const auto add = [&](Index j, double a, int k) {
    all.push_back({j, a});
    if (k % 2 == 0) half.push_back({j, a + 0.1});
  };
  std::vector<Index> kept;
  for (int k = 0; k < 300; ++k) {
    const Index u = b.col(0.1 * (k % 7), 0.0, 3.0, false), v = b.col(1.0 - 0.3 * (k % 5), 0.0, 2.0 + k % 3, false);
    b.row(1.3, 1.3, {{u, 1.0}, {v, 0.7}});
    add(u, 1.1 + 0.1 * (k % 11), k);
    if (k % 3 == 0) add(v, 0.2 + 0.1 * (k % 4), k);
    if (k % 3 == 1) add(v, 0.7 * (1.1 + 0.1 * (k % 11)), k);  // cancels
    kept.push_back(v);
  }
  for (int k = 0; k < 300; ++k) {
    const Index p = b.col(0.2 * (k % 3), -kInf, kInf, false), q = b.col(0.5, 0.0, 1.0, k % 4 == 0);
    const Index r = b.col(-0.7, 0.0, 1.5, false);
    b.row(0.9, 0.9, {{p, 1.0}, {q, 0.3}, {r, 0.6}});
    add(p, 0.9 + 0.1 * (k % 13), k);
    if (k % 2 == 0) add(q, 0.4, k / 2);
    if (k % 5 == 0) add(r, 0.6 * (0.9 + 0.1 * (k % 13)), k);  // cancels
    kept.push_back(q);
    kept.push_back(r);
  }
  b.row(-kInf, 700.0, all);
  b.row(100.0, kInf, half);
  for (size_t k = 0; k + 5 < kept.size(); k += 3) {
    b.row(-kInf, 2.9, {{kept[k], 1.0}, {kept[k + 2], 0.9}, {kept[k + 5], 1.7}});
  }
  return b.build();
}

}  // namespace

// MILP_SUBST_INDEX (T-1371): the presolved model with the index of the long rows' positions is the one without it.
TEST(presolve_subst_index_long_row) {
  const milp_test::ScopedEnv check("MILP_DEBUG_SUBST_INDEX", "1");
  const MipProblem p = long_row_model();
  PresolveOptions alone = only_subst();
  alone.aggregation = true;
  for (PresolveOptions o : {alone, PresolveOptions{}}) {
    o.subst_index = 0;
    Presolver off;
    REQUIRE(off.run(p, o, kQuiet) == PresolveStatus::Reduced);
    CHECK(off.stats().aggregations >= 300);
    CHECK(off.stats().substitutions >= 300);
    CHECK(off.stats().subst_records > 0);
    CHECK_EQ(off.stats().subst_indexed, 0);
    for (const int level : {1, 2}) {
      o.subst_index = level;
      Presolver on;
      REQUIRE(on.run(p, o, kQuiet) == PresolveStatus::Reduced);
      CHECK_EQ(on.steps().size(), off.steps().size());
      CHECK(same_presolve(off, on));
      CHECK(on.stats().subst_indexed >= 2);
      CHECK(on.stats().subst_touched < off.stats().subst_touched / 5);
      CHECK(on.stats().subst_records < off.stats().subst_records);
    }
    std::printf("  long row: %d columns left, %d steps, %lld entries touched without the index\n",
                static_cast<int>(off.reduced().A.num_major), static_cast<int>(off.steps().size()),
                off.stats().subst_touched);
  }
}

// ... and with every row indexed (level 2), over random models and the option mix, the work of the loops too.
TEST(presolve_subst_index_random) {
  const milp_test::ScopedEnv check("MILP_DEBUG_SUBST_INDEX", "1");
  std::mt19937 rng(fuzz_seed(137100u));
  const int iters = fuzz_iters(6000);
  PresolveOptions plain;  // more substitutions, as in presolve_random_substitution_milps_match_no_presolve
  plain.bound_tightening = false;
  plain.probing = false;
  long long reduced = 0, indexed = 0, steps = 0;
  for (int it = 0; it < iters; ++it) {
    const Model m = it % 3 == 0 ? random_structured_model(rng) : random_subst_model(rng, it % 3 == 1);
    MipProblem p;
    if (!MipProblem::from_model(m, &p)) continue;
    PresolveOptions o = fuzz_case_options(it, -1, it % 2 == 1 ? &plain : nullptr);
    o.deadline = 1;  // (count_substitute() counts)
    o.subst_index = 0;
    Presolver off, on;
    const PresolveStatus s = off.run(p, o, kQuiet);
    o.subst_index = 2;
    const bool same = on.run(p, o, kQuiet) == s && (s != PresolveStatus::Reduced || same_presolve(off, on)) &&
                      on.stats().loop_work == off.stats().loop_work;
    if (!CHECK(same)) std::fprintf(stderr, "  case %d: MILP_SUBST_INDEX=2 gives another presolve\n", it);
    reduced += s == PresolveStatus::Reduced;
    indexed += on.stats().subst_indexed;
    steps += on.stats().aggregations + on.stats().substitutions;
  }
  std::printf("  subst index: %lld of %d reduced, %lld rows indexed, %lld substitutions\n", reduced, iters, indexed, steps);
  CHECK(reduced > iters / 4);
  CHECK(indexed > iters / 4);
  CHECK(steps > iters / 4);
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
    optimal += compare_random(random_vub_model(rng), it, -1, it % 2 == 0 ? &alone : nullptr) == Status::Optimal;
  }
  const long long agg = g_stats.dual_aggregations;
  std::printf("  variable-upper-bound models: %d optimal\n", optimal);
  print_coverage("vub");
  CHECK(optimal > iters / 3);
  CHECK(agg > iters);
}

// Jobs on one or two machines, no two of a machine at the same time (the rows that MILP_SCHED_PRED reads: a 0/1 column for
// each order of each pair), with costs, lateness, deadlines, knapsacks over the orders and continuous columns beside them.
// One in six sets lacks a row or an equation, so that two of its jobs may overlap. sets: the complete ones.
Model random_schedule_model(std::mt19937& rng, long long* sets) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  int rows = 0;
  auto row = [&](double lo, double hi, const std::vector<std::pair<Index, double>>& c) {
    const double s = uni(0, 1) ? 1.0 : -1.0;  // either sense
    const Index k = b.add_row("r" + std::to_string(rows++), s > 0 ? lo : -hi, s > 0 ? hi : -lo);
    for (const auto& [j, v] : c) b.add_coef(k, j, s * v);
  };
  const int scale = uni(0, 5) == 0 ? uni(20, 900) : 1, horizon = 90 * scale;
  std::vector<Index> start, order;
  std::vector<int> r, p;
  for (int machine = uni(0, 4) == 0 ? 2 : 1; machine > 0; --machine) {
    const int n = machine > 1 || !start.empty() ? 3 : uni(3, 5), first = static_cast<int>(start.size()), low = uni(-4, 6);
    for (int i = 0; i < n; ++i) {
      r.push_back((low + uni(0, 12)) * scale), p.push_back(uni(1, 8) * scale);
      if (scale > 1) p.back() += uni(0, 7);
      const double last = uni(0, 7) ? horizon : r.back() + uni(1, 25) * scale;  // some with a deadline
      start.push_back(b.add_col("s" + std::to_string(start.size()), uni(0, 5) ? uni(0, 4) : -1, r.back(), last, VarType::Integer));
    }
    const int lacks = uni(0, 5) == 0 ? uni(0, 1) : -1;  // a row or an equation of the first pair
    *sets += lacks < 0;
    for (int i = first; i < first + n; ++i) {
      for (int j = i + 1; j < first + n; ++j) {
        const Index x = b.add_col("b" + std::to_string(i) + "_" + std::to_string(j), uni(0, 8) ? 0 : uni(-3, 3), 0, 1, VarType::Binary);
        const Index y = b.add_col("b" + std::to_string(j) + "_" + std::to_string(i), 0, 0, 1, VarType::Binary);
        const bool here = i == first && j == first + 1;
        const int big = 2 * horizon + uni(0, 3) * scale;
        row(p[j], kInf, {{start[i], 1.0}, {start[j], -1.0}, {x, static_cast<double>(big)}});  // x = 0: i after j
        if (!here || lacks != 0) row(p[i], kInf, {{start[j], 1.0}, {start[i], -1.0}, {y, static_cast<double>(big)}});
        row(1.0, here && lacks == 1 ? 2.0 : 1.0, {{x, 1.0}, {y, 1.0}});
        order.push_back(x), order.push_back(y);
      }
    }
  }
  const int jobs = static_cast<int>(start.size());
  for (int i = 0; i < jobs; ++i) {  // lateness
    if (uni(0, 2)) continue;
    const int pay = uni(1, 5);
    const Index late = b.add_col("t" + std::to_string(i), pay, 0, kInf, uni(0, 1) ? VarType::Integer : VarType::Continuous);
    row(-kInf, r[i] + uni(0, 14) * scale, {{start[i], 1.0}, {late, -1.0}});
  }
  if (uni(0, 1)) {  // the end of the last job
    const Index end = b.add_col("end", uni(1, 6), -kInf, kInf);
    for (int i = 0; i < jobs; ++i) row(p[i], kInf, {{end, 1.0}, {start[i], -1.0}});
  }
  for (int k = uni(0, 2); k > 0; --k) {  // a knapsack over some orders, with a continuous column that buys room
    std::vector<std::pair<Index, double>> c;
    int sum = 0;
    for (const Index o : order) {
      if (uni(0, 2)) continue;
      c.push_back({o, uni(1, 5)});
      sum += static_cast<int>(c.back().second);
    }
    if (c.size() < 2) continue;
    if (uni(0, 1)) {
      const int pay = uni(1, 9);
      c.push_back({b.add_col("u" + std::to_string(k), pay, 0, uni(1, 4)), -1.0});
    }
    row(-kInf, sum / 2 + uni(0, 2), c);
  }
  if (uni(0, 2) == 0) {  // a job some time after another
    const int i = uni(0, jobs - 1), j = (i + uni(1, jobs - 1)) % jobs;
    row(uni(-3, 10) * scale, kInf, {{start[i], 1.0}, {start[j], -1.0}});
  }
  return b.build();
}

TEST(presolve_random_schedule_milps_match_no_presolve) {
  // MILP_SCHED_PRED is a step before presolve, so only the full pipeline has it: 0, 1 and 2 in turn, or the value in the
  // environment for all.
  std::mt19937 rng(fuzz_seed(73073u));
  const int iters = fuzz_iters(300);
  const bool fixed = std::getenv("MILP_SCHED_PRED") != nullptr;
  int optimal = 0;
  long long sets = 0;
  const SchedPredCounts before = sched_pred_counts();
  for (int it = 0; it < iters; ++it) {
    const Model m = random_schedule_model(rng, &sets);
    const int failures = milp_test::context().failures;
    if (fixed) {
      optimal += compare_random(m, it) == Status::Optimal;
    } else {
      const milp_test::ScopedEnv env("MILP_SCHED_PRED", std::to_string(it % 3).c_str());
      optimal += compare_random(m, it) == Status::Optimal;
      if (milp_test::context().failures > failures) std::fprintf(stderr, "  case %d: MILP_SCHED_PRED=%d\n", it, it % 3);
    }
  }
  const SchedPredCounts after = sched_pred_counts();
  std::printf("  schedule models: %d optimal, %lld complete sets; MILP_SCHED_PRED %s: %lld scans, %lld sets, %lld rows\n", optimal,
              sets, fixed ? "from the environment" : "0, 1 and 2 in turn", after.scans - before.scans,
              after.components - before.components, after.rows - before.rows);
  print_coverage("schedule");
  CHECK(optimal > iters / 3);
  if (!fixed) CHECK(after.rows - before.rows > iters);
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
    o.lift_carry = false;  // on by default since T-0476, it leaves the redundant row alone too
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
    optimal += compare_random(random_divisor_model(rng), it, -1, it % 3 == 0 ? &alone : nullptr) == Status::Optimal;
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

TEST(presolve_probing_lift_gives_back_the_slack) {
  // The big-M shape of presolve_probing_lifts_big_m on integral data: x = 1 forces w = 1, so y <= 15 - 10 = 5, and
  // the propagation keeps y <= 5 + 3.7e-10 (its outward slack on a continuous bound). The lifting of y <= 100 x is
  // then b - act = 95 - 3.7e-10, not 95, and the rule that never rounds past b - act leaves x's coefficient at
  // -5.00000002 (seymour1's 0.99999999988 for 1). With MILP_PROBE_EXACT_SLACK the bound without its slack, 5, is
  // exact (integral data), b less the activity over it is 95, and the coefficient is -5. At level 2
  // (MILP_PROBE_EXACT_SLACK=2, the equivalences only) the lifting keeps the rule without the switch: -5.00000002.
  for (int exact : {0, 1, 2}) {
    Builder b;
    const Index x = b.col(1.0, 0.0, 1.0, true);
    const Index w = b.col(1.0, 0.0, 1.0, true);
    const Index y = b.col(-1.0, 0.0, 100.0);
    const Index z = b.col(-1.0, 0.0, 1.0, true);
    b.row(-kInf, 0.0, {{y, 1.0}, {x, -100.0}});
    b.row(-kInf, 15.0, {{y, 1.0}, {w, 10.0}, {z, 1.0}});
    b.row(-kInf, 0.0, {{x, 1.0}, {w, -1.0}});
    PresolveOptions o = only_probing();
    o.probe_exact_slack = exact;
    Presolver pre;
    REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
    const MipProblem& q = pre.reduced();
    const Index rx = reduced_index(pre, x), ry = reduced_index(pre, y);
    REQUIRE(rx >= 0 && ry >= 0);
    const SparseMatrix R = q.A.transpose();
    double ax = 0.0, ay = 0.0;
    for (Index i = 0; i < q.num_rows(); ++i) {
      double cx = 0.0, cy = 0.0;
      for (Index k = R.begin(i); k < R.end(i); ++k) {
        if (R.index[k] == rx) cx = R.value[k];
        if (R.index[k] == ry) cy = R.value[k];
      }
      if (cx != 0.0 && cy != 0.0 && R.end(i) - R.begin(i) == 2) ax = cx, ay = cy;
    }
    REQUIRE(ay == 1.0);
    CHECK_NEAR(ax, -5.0, 1e-7);
    if (!CHECK_EQ(ax == -5.0, exact == 1)) std::fprintf(stderr, "  exact %d: coefficient %.17g\n", exact, ax);
  }
}

TEST(presolve_probing_lift_slack_keeps_a_rounding_bound) {
  // The shape above at 1e7, through a chain: x = 1 forces w = 1, then u <= S - C (row u + C w + z <= S), y <= u, and
  // y <= 2e7 x is lifted. On the grid of 1/1024 (C = 1e7 + 0.125, S = C + 5) every value is exact, and with
  // MILP_PROBE_EXACT_SLACK x's coefficient becomes -5. Off the grid (C = 1e7 + 0.1) with S - C = 5 + 2^-29, one ulp
  // of C past 5 (a real excess), the activity without slack, 5 + 2^-29 - 2e7, rounds to -19999995 (half an ulp, to
  // even) and b - tact is the integer 19999995 exactly: only the error bound carried from u's bound to y's (n + 8 ulp
  // of 2e7, the arithmetic off the grid not being exact) refuses the rounding, which would cut off the point x = 1,
  // y = u = 5 + 2^-29.
  for (bool grid : {true, false}) {
    double off_ax = 0.0;
    for (int exact : {0, 1, 2}) {  // 2: the equivalences only, the lifting as without the switch
      const double C = grid ? 1e7 + 0.125 : 1e7 + 0.1;
      const double S = grid ? C + 5.0 : std::nextafter(C + 5.0, kInf);
      Builder b;
      const Index x = b.col(1.0, 0.0, 1.0, true);
      const Index w = b.col(1.0, 0.0, 1.0, true);
      const Index y = b.col(-1.0, 0.0, 2e7);
      const Index z = b.col(-1.0, 0.0, 1.0, true);
      const Index u = b.col(0.0, 0.0, 2e7);
      b.row(-kInf, 0.0, {{y, 1.0}, {x, -2e7}});
      b.row(-kInf, S, {{u, 1.0}, {w, C}, {z, 1.0}});
      b.row(-kInf, 0.0, {{y, 1.0}, {u, -1.0}});
      b.row(-kInf, 0.0, {{x, 1.0}, {w, -1.0}});
      PresolveOptions o = only_probing();
      o.probe_exact_slack = exact;
      Presolver pre;
      REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
      const MipProblem& q = pre.reduced();
      const Index rx = reduced_index(pre, x), ry = reduced_index(pre, y);
      REQUIRE(rx >= 0 && ry >= 0);
      const SparseMatrix R = q.A.transpose();
      double ax = 0.0, ay = 0.0;
      for (Index i = 0; i < q.num_rows(); ++i) {
        double cx = 0.0, cy = 0.0;
        for (Index k = R.begin(i); k < R.end(i); ++k) {
          if (R.index[k] == rx) cx = R.value[k];
          if (R.index[k] == ry) cy = R.value[k];
        }
        if (cx != 0.0 && cy != 0.0 && R.end(i) - R.begin(i) == 2) ax = cx, ay = cy;
      }
      REQUIRE(ay == 1.0);
      CHECK_NEAR(ax, -5.0, 0.01);
      // The lifted row keeps x = 1, y = S - C (exact: Sterbenz) feasible.
      if (!CHECK((S - C) + ax <= 0.0)) std::fprintf(stderr, "  grid %d exact %d: coefficient %.17g\n", grid, exact, ax);
      if (grid) {
        if (!CHECK_EQ(ax == -5.0, exact == 1)) std::fprintf(stderr, "  grid, exact %d: coefficient %.17g\n", exact, ax);
      } else if (!exact) {
        off_ax = ax;
      } else if (!CHECK_EQ(ax, off_ax)) {
        std::fprintf(stderr, "  off the grid: coefficient %.17g with the switch, %.17g without\n", ax, off_ax);
      }
    }
  }
}

TEST(presolve_probing_equivalence_gives_back_the_slack) {
  // y continuous in [0, 10], integral rows y <= 5 x and y >= 5 - 5 z with x + z <= 1: x = 1 forces z = 0 and pins y to
  // 5, x = 0 pins it to 0, so y = 5 x (and z = 1 - x). The propagation leaves y in [5 - 3e-10, 5 + 3e-10] and
  // [0, 1e-10], wider than the few ulp probing takes as a point: no equivalence for y. With MILP_PROBE_EXACT_SLACK
  // the domains without the slack are exact points, [5, 5] and [0, 0], and y is substituted (at level 2, the
  // equivalences only, as at 1).
  for (int exact : {0, 1, 2}) {
    Builder b;
    const Index x = b.col(3.0, 0.0, 1.0, true);
    const Index z = b.col(1.0, 0.0, 1.0, true);
    const Index y = b.col(-1.0, 0.0, 10.0);
    b.row(-kInf, 0.0, {{y, 1.0}, {x, -5.0}});
    b.row(5.0, kInf, {{y, 1.0}, {z, 5.0}});
    b.row(-kInf, 1.0, {{x, 1.0}, {z, 1.0}});
    PresolveOptions o = only_probing();
    o.probe_exact_slack = exact;
    Presolver pre;
    REQUIRE(pre.run(b.build(), o, kQuiet) == PresolveStatus::Reduced);
    if (!CHECK_EQ(pre.stats().probing_equivs, exact ? 2 : 1)) {
      std::fprintf(stderr, "  exact %d: %lld equivalences\n", exact, pre.stats().probing_equivs);
    }
    CHECK_EQ(reduced_index(pre, y) < 0, exact != 0);
    if (exact) {
      // y = 5 x exactly in the postsolved points (x and z may be gone too: z = 1 - x, then x fixed by its cost).
      const Index rx = reduced_index(pre, x), rz = reduced_index(pre, z);
      for (double vx : {0.0, 1.0}) {
        std::vector<double> xr(pre.reduced().num_cols(), 0.0);
        if (rx >= 0) xr[rx] = vx;
        if (rz >= 0) xr[rz] = 1.0 - vx;
        const std::vector<double> pt = pre.postsolve(xr);
        if (!CHECK_EQ(pt[y], 5.0 * pt[x])) std::fprintf(stderr, "  x %.17g, y %.17g\n", pt[x], pt[y]);
      }
    }
  }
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
  for (int it = 0; it < iters; ++it) optimal += compare_random(random_lifting_model(rng), it) == Status::Optimal;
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

// The shape that MILP_PRESOLVE_DUAL_EQ is for (T-1416): continuous columns w that one one-sided row keeps from moving where
// their cost allows it (a w >= sum c_k v_k + s, or its mirror image), chains of them, further rows that hold them from the
// other side only, and their own bound implied by that row exactly, but for a hair on either side, or not at all. The
// hairs stay away from the feasibility tolerance: 1e-9 at most, or 1e-4 of the bound. (At 1e-6 and a few times that, a
// model is feasible or not as one reads the tolerance: 14160102 #10628, by 5.7e-6.) One in six has a second such row,
// which the step must not take; one in three has a dear slack alone in the row (an elastic row): as an equation the row
// can go out through the slack, whose cost then meets the row's magnitudes in the objective. Around them flows under
// setups, a demand, a cover and a knapsack. Whole-number data in a third of the cases.
// What it does not see: a step without its guard for the objective. tests/test_dual_equations.cpp has the case for that.
Model random_one_lock_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  const int nz = uni(2, 5), nx = uni(1, 4), nw = uni(1, 4);
  const bool exact = uni(0, 2) == 0;
  const double size = exact || uni(0, 1) ? 1.0 : 100.0;
  auto data = [&](int lo, int hi) {
    const double k = uni(lo, hi), f = 0.37 * uni(0, 2), g = 0.0291900635 * uni(0, 1);
    return exact ? k : size * (k + f + g);
  };
  struct Term {
    Index j;
    double lo, hi;
    bool integer;
  };
  std::vector<Term> v;  // the columns a defining row may use, with their ranges
  std::vector<Index> z, x;
  int r = 0;
  auto row = [&](double lo, double hi, const std::vector<std::pair<Index, double>>& c) {
    const Index i = b.add_row("r" + std::to_string(r++), lo, hi);
    for (const auto& [j, a] : c) b.add_coef(i, j, a);
  };
  for (int k = 0; k < nz; ++k) {
    z.push_back(b.add_col("z" + std::to_string(k), data(1, 9), 0.0, 1.0, VarType::Binary));
    v.push_back({z.back(), 0.0, 1.0, true});
  }
  if (uni(0, 2) == 0) {
    const double top = uni(2, 5);
    v.push_back({b.add_col("g", data(-3, 3), 0.0, top, VarType::Integer), 0.0, top, true});
  }
  for (int k = 0; k < nx; ++k) {
    const double u = data(2, 9), toward = uni(0, 2) ? -1.0 : 1.0, c = toward * 0.5 * uni(0, 6);
    x.push_back(b.add_col("x" + std::to_string(k), c, 0.0, uni(0, 3) ? u : kInf));
    row(-kInf, 0.0, {{x.back(), 1.0}, {z[uni(0, nz - 1)], -u}});
    v.push_back({x.back(), 0.0, u, false});
  }
  for (int k = 0; k < nw; ++k) {
    // In w's own direction (sign 1: its cost lets it fall) a w >= sum c_k v_k + s.
    const double sign = uni(0, 1) ? 1.0 : -1.0, a = uni(0, 1) ? 1.0 : 0.25 * uni(1, 20);
    std::vector<std::pair<Index, double>> c;
    double lo = 0.0, hi = 0.0;
    const int first = uni(0, static_cast<int>(v.size()) - 1), terms = std::min(uni(1, 3), static_cast<int>(v.size()));
    for (int t = 0; t < terms; ++t) {
      const Term& e = v[(first + t) % v.size()];
      const double toward = uni(0, 4) ? 1.0 : -1.0, q = toward * (e.integer ? data(1, 6) : 0.5 * uni(1, 4));
      c.push_back({e.j, -q});
      lo += std::min(q * e.lo, q * e.hi);
      hi += std::max(q * e.lo, q * e.hi);
    }
    const double s = uni(0, 1) ? 0.0 : data(-3, 5);
    const int dear = uni(0, 2) ? 0 : uni(1, 2);  // the slack: 0 none, 1 in [0, 1], 2 without an upper bound
    const double low = (lo + s - (dear == 1 ? 1.0 : 0.0)) / a, top = (hi + s) / a;
    const int digits = uni(8, 13);
    const double hair = digits == 8 ? 1e-4 * (1.0 + std::abs(low)) : std::min(1e-9, std::pow(10.0, -digits) * (1.0 + std::abs(low)));
    const int kind = uni(0, 6);
    const double bound = kind == 0 ? -kInf : kind == 1 ? low + hair : kind == 2 ? low - hair : kind == 3 ? low + 0.3 * (top - low) : low;
    const double cap = uni(0, 2) ? kInf : low + 0.1 * uni(5, 12) * (top - low);
    const double cost = uni(0, 2) ? 0.0 : 0.25 * uni(1, 8);
    if (!(bound <= cap)) continue;
    const Index w = b.add_col("w" + std::to_string(k), sign * cost, sign > 0 ? bound : -cap, sign > 0 ? cap : -bound);
    const double power = std::pow(10.0, uni(1, 4)), price = power * 0.1 * uni(5, 20);
    const Index slack = dear ? b.add_col("e" + std::to_string(k), price, 0.0, dear == 1 ? 1.0 : kInf) : -1;
    const int locks = uni(0, 5) == 0 ? 2 : 1;
    for (int t = 0; t < locks; ++t) {
      const double f = uni(0, 1) ? 1.0 : 0.5 * uni(1, 6), side = s - t * 0.25 * uni(0, 4);
      std::vector<std::pair<Index, double>> e{{w, f * sign * a}};
      if (dear && t == 0) e.push_back({slack, f});
      for (const auto& [j, q] : c) e.push_back({j, f * q * (t ? 0.5 : 1.0)});
      if (uni(0, 1)) {
        row(f * side, kInf, e);
      } else {
        for (auto& p : e) p.second = -p.second;
        row(-kInf, -f * side, e);
      }
    }
    for (int t = uni(1, 2); t > 0; --t) {  // rows that hold w from above only
      const double room = low + 0.1 * uni(2, 9) * (top - low);
      std::vector<std::pair<Index, double>> e{{w, sign}};
      if (uni(0, 1)) e.push_back({z[uni(0, nz - 1)], -(top - room)});
      row(-kInf, room, e);
    }
    v.push_back({w, sign > 0 ? low : -top, sign > 0 ? top : -low, false});
  }
  if (uni(0, 1)) {
    std::vector<std::pair<Index, double>> c;
    for (Index j : x) c.push_back({j, 1.0});
    row(data(1, 4), kInf, c);
  }
  if (uni(0, 2) == 0) {
    std::vector<std::pair<Index, double>> c;
    for (Index j : z) c.push_back({j, 1.0});
    row(1.0, kInf, c);
  }
  if (uni(0, 1)) {
    std::vector<std::pair<Index, double>> c;
    double sum = 0.0;
    for (Index j : z) {
      const double q = uni(1, 9);
      c.push_back({j, q});
      sum += q;
    }
    row(-kInf, std::floor(0.1 * uni(4, 9) * sum), c);
  }
  b.model().sense = ObjSense::Minimize;
  return b.build();
}

}  // namespace

// The dual-equation step on its own shape, on in half of the cases: at 1, or at the value that the run sets.
TEST(presolve_random_one_lock_milps_match_no_presolve) {
  const char* v = std::getenv("MILP_PRESOLVE_DUAL_EQ");
  const std::string saved = v ? v : "";
  const bool had = v != nullptr;
  std::mt19937 rng(fuzz_seed(14160001u));
  const int iters = fuzz_iters(2000);
  int optimal = 0, infeasible = 0;
  const long long d0 = g_stats.dual_eq;
  g_viol_rel = 5e-10;  // as for the time-window models
  g_hair_cost = true;
  for (int it = 0; it < iters; ++it) {
    set_presolve_env("MILP_PRESOLVE_DUAL_EQ", it % 2 == 0 ? (had ? saved.c_str() : "1") : nullptr);
    const Status st = compare_random(random_one_lock_model(rng), it);
    optimal += st == Status::Optimal;
    infeasible += st == Status::Infeasible;
  }
  g_hair_cost = false;
  g_viol_rel = 0.0;
  set_presolve_env("MILP_PRESOLVE_DUAL_EQ", had ? saved.c_str() : nullptr);
  std::printf("  one-lock models: %d optimal, %d infeasible; rows made equations by the dual step %lld\n", optimal,
              infeasible, g_stats.dual_eq - d0);
  print_shares("one-lock");
  CHECK(optimal > iters / 3);
  if (saved != "0") CHECK(g_stats.dual_eq - d0 > iters / 20);  // (a fuzz arm without the step)
}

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
    set_presolve_env("MILP_PRESOLVE_DUAL_EQ", it % 2 == 0 ? (had ? saved.c_str() : "1") : nullptr);
    optimal += compare_random(random_timewindow_model(rng), it) == Status::Optimal;
  }
  g_viol_rel = 0.0;
  set_presolve_env("MILP_PRESOLVE_DUAL_EQ", had ? saved.c_str() : nullptr);
  std::printf("  time-window models: %d optimal; rows made equations by the dual step %lld\n", optimal, g_stats.dual_eq - d0);
  print_shares("time-window");
  CHECK(optimal > iters / 3);
  if (saved != "0") CHECK(g_stats.dual_eq - d0 > iters / 20);  // (a fuzz arm without the step)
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
// zcont (with exact): z continuous; its domains are points only without the propagation's slack
// (MILP_PROBE_EXACT_SLACK).
Model random_probe_equiv_model(std::mt19937& rng, bool exact = false, bool zcont = false) {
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
  const VarType zt = exact && !zcont ? VarType::Integer : VarType::Continuous;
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
// only on an exact point, which propagation with its slack never yields here; one case in eight (exact data, z
// integer) keeps the equivalences reached, and the test counts them so that their path cannot lose its coverage
// silently. Another one in eight has exact data and z continuous: its domains are points without the propagation's
// slack, which MILP_PROBE_EXACT_SLACK gives back (in the cases fuzz_options switches it on). Violations allowed in
// the postsolved point: as for the time-window models (rows 5e-10 of their magnitude), and 1e-10 of the model's
// largest bound (the propagation's and the liftings' margins at |z| up to 1e9: bounds were seen 4e-13 relative
// out).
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
    set_presolve_env("MILP_PRESOLVE_DUAL_EQ", it % 2 == 0 ? (had ? saved.c_str() : "1") : nullptr);
    const Model m = random_probe_equiv_model(rng, it % 4 == 2, it % 8 == 6);
    double big = 0.0;
    for (Index j = 0; j < m.num_cols(); ++j) {
      for (double b : {m.col_lb[j], m.col_ub[j]}) {
        if (std::isfinite(b)) big = std::max(big, std::abs(b));
      }
    }
    g_viol_tol = 1e-6 + 1e-10 * big;
    optimal += compare_random(m, it) == Status::Optimal;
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

// Kinds of interchangeable items (MILP_MERGE_ITEMS): each item has a row of +-1 over a column for each place, the items of
// a kind equal in all else, beside capacities, places to open, a few columns of their own and rows over some of the
// counts. One item in three models has another entry, cost or side, which must keep it out of its class.
Model random_items_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  const int places = uni(2, 4), kinds = uni(1, 3), caps = uni(1, 2) * places;
  std::vector<double> load(static_cast<size_t>(caps), 0.0);
  std::vector<std::vector<std::pair<Index, double>>> cap(static_cast<size_t>(caps));
  struct ItemRow {
    double lo, up;
    std::vector<std::pair<Index, double>> a;
  };
  std::vector<ItemRow> rows;
  int n = 0;
  for (int t = 0; t < kinds; ++t) {
    const int items = uni(2, 5), top = uni(0, 4) == 0 ? 2 : 1, side = uni(0, 5), sign = uni(0, 4) == 0 ? -1 : 1;
    const double lo = uni(0, 3) == 0 ? top : 1.0, up = lo + (uni(0, 3) == 0 ? 1.0 : 0.0);
    const int odd = uni(0, 2) == 0 ? uni(0, items - 1) : -1, what = uni(0, 2);
    std::vector<double> cost, weight;
    for (int p = 0; p < places; ++p) cost.push_back(uni(-6, 9)), weight.push_back(uni(1, 9));
    for (int i = 0; i < items; ++i) {
      ItemRow r{side == 0 ? -kInf : lo, side == 1 ? kInf : up, {}};
      if (sign < 0) r = {-r.up, -r.lo, {}};
      if (i == odd && what == 0) r.up = std::isfinite(r.up) ? r.up + 1.0 : r.up;
      for (int p = 0; p < places; ++p) {
        const Index x = b.add_col("x" + std::to_string(n++), cost[p] + (i == odd && what == 1 && p == 0 ? 1.0 : 0.0), 0, top,
                                  VarType::Integer);
        r.a.push_back({x, sign});
        for (int c = p; c < caps; c += places) {
          const double w = c < places ? weight[p] : 1.0 + (i == odd && what == 2 && p == 0 ? 1.0 : 0.0);
          cap[c].push_back({x, w});
          load[c] += w * top;
        }
      }
      rows.push_back(std::move(r));
    }
  }
  for (int c = 0; c < caps; ++c) {
    const double size = std::ceil(load[c] * uni(30, 80) / 100.0);
    const int kind = uni(0, 3);
    if (kind == 0) cap[c].push_back({b.add_col("open" + std::to_string(c), uni(1, 20), 0, 1, VarType::Binary), -size});
    if (kind == 1) {
      const int pay = uni(1, 4);
      cap[c].push_back({b.add_col("over" + std::to_string(c), pay, 0, uni(1, 9), VarType::Continuous), -1.0});
    }
    rows.push_back({uni(0, 4) == 0 ? std::floor(size / 4) - (kind == 0 ? size : 0.0) : -kInf, kind == 0 ? 0.0 : size, cap[c]});
  }
  if (uni(0, 2) == 0) {  // rows that say nothing and tell the items apart, until the presolve has dropped them
    for (Index j = 0; j + 1 < n; ++j) rows.push_back({-kInf, 50.0 + j, {{j, 1.0}, {j + 1, 1.0}}});
  }
  for (size_t k = rows.size(); k > 1; --k) std::swap(rows[k - 1], rows[rng() % k]);
  for (size_t i = 0; i < rows.size(); ++i) {
    const Index r = b.add_row("r" + std::to_string(i), rows[i].lo, rows[i].up);
    for (const auto& [j, v] : rows[i].a) b.add_coef(r, j, v);
  }
  return b.build();
}

// Interchangeable items beside the other steps, about half the cases merged (fuzz_options).
TEST(presolve_random_items_milps_match_no_presolve) {
  std::mt19937 rng(fuzz_seed(20261221u));
  const int iters = fuzz_iters(800);
  int optimal = 0, read = 0, presolved = 0;
  long long items = 0;
  for (int it = 0; it < iters; ++it) {
    const MergeItemsCounts c0 = merge_items_counts();
    optimal += compare_random(random_items_model(rng), it) == Status::Optimal;
    const MergeItemsCounts c = merge_items_counts();
    read += c.at[0].classes > c0.at[0].classes, presolved += c.at[1].classes > c0.at[1].classes;
    items += c.at[0].items + c.at[1].items - c0.at[0].items - c0.at[1].items;
  }
  std::printf("  items: %d optimal; items merged as read in %d models, after the presolve in %d, %lld items\n", optimal, read,
              presolved, items);
  print_coverage("items");
  CHECK(optimal > iters / 2);
  CHECK(read > iters / 15);
  CHECK(presolved > iters / 100);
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
    optimal += compare_random(random_covering_model(rng), it) == Status::Optimal;
  }
  for (int k = 0; k < 4; ++k) set_presolve_env(names[k], had[k] ? saved[k].c_str() : nullptr);
  std::printf("  covering models: %d optimal; coefficients by set-packing rows %lld, by rows inside %lld (rows removed %lld, "
              "%lld of them after the loop), rows rounded %lld, covering rows with smaller coefficients %lld\n", optimal,
              g_stats.clique_coef - c0, g_stats.nested_coef - n0, g_stats.nested_rows - r0, g_stats.nested_late - l0,
              g_stats.cont_round - q0, g_stats.cover_round - v0);
  print_shares("covering");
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
  for (const bool tol : {false, true}) {
    // A row of integer columns with integral coefficients stays integral: 0.5 y1 + 0.5 y2 + 0.25 y3 = 1 is not added
    // to y1 + y2 + y4 <= 3 (lambda = -2 gives -0.5 y3), but it is to y1 + y2 + z <= 3 (z continuous): -0.5 y3 + z <= 1,
    // which sparsify_tol (the default) divides by 4 >= 1 + |lambda|.
    o.sparsify_tol = tol;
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
    CHECK_EQ(q.row_ub[2], tol ? 0.25 : 1.0);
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

TEST(presolve_sparsify_tol_keeps_points_within_tolerance) {
  // T-0159 (MILP_SPARSIFY_TOL): r += lambda e moves a point's violation of r by lambda times its violation of e (and
  // by the rounding of the new coefficients), and the reduced problem checks the new row at the same 1e-6. The scaled
  // near_integral fuzz's optima hold e0 within the tolerance only: 8318's misses it by 1.4e-7, and lambda 6.77 made
  // the reduced r1 miss by 1.66e-6 (9356: lambda -42.76; 3883: 797.95 times 2.7e-7 = 2.1e-4; 8582 and 9163 T-0141's
  // 1077001 cases; 4471 and 6376 of the same seed T-0425's, lambda 5.51 and 11.36: 1.49e-6 and 5.58e-6). Default
  // presolve settings; with sparsify_tol (the default since T-0427) the optimum, crushed, is within 1e-6 of every
  // reduced row (without it, printed, not checked).
  CHECK(PresolveOptions{}.sparsify_tol);
  struct Case {
    const char* file;
    std::vector<double> x;  // the planted optimum, in the model's column order
  };
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/";
  for (const Case& c : {Case{"t0159_near_integral8318.mps", {0, 0, 2, 0, 1, 2502, 2502}},
                        Case{"t0159_near_integral9356.mps", {0, 4, 0, 1, 8616, 8616}},  // x2 dominates x1
                        Case{"t0159_near_integral3883.mps", {4, 2, 4, -97007, -3, 4869, 4869}},
                        Case{"t0159_near_integral8582.mps", {-28, 7512722, -9742, 528480, 6545, 6545, 2200, 2200}},
                        Case{"t0159_near_integral9163.mps", {-699, -64228858, 4, 0, 52086027, 45433, 45433}},
                        Case{"t0425_near_integral4471.mps", {0, 181468217, 2, 5, 2, 2835, 2835, 2909, 2909}},
                        Case{"t0425_near_integral6376.mps", {-1653, -7141, 87994023, 1, -2, 8171, 8171}}}) {
    MipProblem p;
    REQUIRE(MipProblem::from_model(read_mps(dir + c.file), &p));
    REQUIRE(static_cast<Index>(c.x.size()) == p.num_cols());
    CHECK(p.max_violation(c.x) <= 1e-6);
    for (bool on : {false, true}) {
      PresolveOptions o;
      o.sparsify_tol = on;
      Presolver pre;
      REQUIRE(pre.run(p, o, kQuiet) != PresolveStatus::Infeasible);
      const double v = pre.reduced().max_violation(pre.crush(c.x));
      CHECK(pre.stats().sparsify_rows >= 1);
      if (!on) {
        CHECK_EQ(pre.stats().sparsify_scaled, 0LL);
        std::printf("  %s, sparsify_tol off: %lld combinations, the optimum's reduced violation %.3g\n", c.file,
                    pre.stats().sparsify_rows, v);
        continue;
      }
      CHECK(pre.stats().sparsify_scaled >= 1);
      if (!CHECK(v <= 1e-6)) std::printf("  %s, sparsify_tol: %.3g\n", c.file, v);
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
    optimal += compare_random(random_sparsify_milp(rng), it, it % 4 != 3, it % 2 == 0 ? &no_subst5 : nullptr) ==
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
    params.time_limit = milp_test::fuzz_time_limit();
    const milp_test::FuzzCase limits("", fuzz_seed_text(), it);
    const SolveResult r = milp_test::fuzz_solve(to_model(p), params, "objective cliques");
    if (milp_test::FuzzCase::note(r, "objective cliques")) {
      std::printf("  case %d skipped: objective cliques %s\n", it, to_string(r.status));
      continue;
    }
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
  std::printf("  objective cliques solves: %d optimal, %d infeasible%s\n", optimal, infeasible,
              milp_test::fuzz_endings().c_str());
  CHECK(optimal > iters / 2);
}

// ---------------------------------------------------------------------------------------------------------------
// Scaled forms of the randomized presolve tests (T-0107). The wrong answers of T-0101 (probing's equivalences and
// liftings, implied integers; default settings) each took a tolerance relative to a large magnitude as exact. The
// generators above keep coefficients, bounds and sides small and never reached them. Here each generated model is
// first given link rows between binaries and continuous columns (x + K b = R, or one side of it, x at one of its
// bounds or just inside it for one value of b: T-0101's shape), and is then written at large magnitudes without
// changing its optimal value: continuous columns scaled (x' = s x), shifted (x' = x + S) or both, general integer
// columns shifted by an integer (and negated), rows scaled. Factors 1 to 1e6 and shifts 10 to 1e9, non-integer,
// mixed inside one model; each term of a row stays below about 2e9, so that rounding the data stays below the
// 1e-6 feasibility tolerance. Three generators of their own follow the audit T-0106's models: large sides with a
// small slack next to small pieces (random_slack_model), the audit's four shapes of a large side with a slack below
// 1e-9 of it (random_tight_row_model: forcing rows, integer dual bounds, dominated columns, dual aggregation) and
// integer equations with near-integral large coefficients (random_near_integral_model: sparsify). Two more follow
// T-0101's own faults, which no other generator reached: a probe's slack of 5e7 and more next to a cover row
// (random_lift_round_model: probing's liftings) and a continuous column in an integer equation whose side over its
// coefficient is a large near-integer (random_implint_round_model: implied integers).
//
// Answers per case: R, the model with its link rows at its own magnitudes, without presolve (the reference); A, the
// scaled model without presolve; B, the scaled model presolved, solved and postsolved (no fallback); C, the scaled
// model through the full pipeline (with the postsolve check that re-solves without presolve). The mismatch
// criterion (the audit's oracle):
// - A point of B or C is valid when it violates a row by at most 1e-6 + 5e-10 of the row's magnitude sum |a_ij x_j|
//   (the lifts' and substitution's margins, see the time-window test), a bound by 1e-6 + 1e-10 of the model's
//   largest finite bound (T-0101's directed test), integrality by 1e-6. B's invalid points are what the pipeline's
//   check catches and re-solves (presolve relaxed the model): counted and printed as re-solves, a signal, not a
//   failure. An invalid point of C fails.
// - The judge (T-0152, the default). Every answer is judged in the scaled model, R's point mapped into it. At its
//   magnitudes an ulp of a row and the 1e-6 feasibility tolerance are of one size, so the exact optima at TOL 0 and
//   with the rows relaxed by 1e-6 differ by more than the comparison's slack (an integer unit bought by 1e-6, or
//   1e-6 times a dual of 1e3), and an answer anywhere between them is right (T-0146: 116 of its 167 failing cases).
//   - An answer's certificate: a point at its integer values (rounded) that is exactly feasible in the doubles, with
//     its exact objective (t152_certify): the answer's own point, else the vertex of the LP at those integer values,
//     else that of the LP tightened by 4 or 64 ulps of the rows, or by 2e-6. A point is exact when its rows, summed
//     nearly exactly, hold, or are closed exactly by moving continuous columns inside their bounds (judge_point).
//     Its floor: what one rounding of each of its activities is worth through the duals of that LP (T-0153's
//     representation floor, sum_i |y_i| 2 eps sum_k |a_ik x_k|): a right answer computed in double may be worse than
//     the exact point by that much.
//   - The band check (t152_band): the LP at an answer's integer values with every row and every continuous column's
//     bounds relaxed by 1e-6 (the bounds since T-0498). An answer whose own point, the integers rounded, is in that
//     model on error-free sums and worth the claim is inside, with no LP (own_point_in_band, T-0676). Else an answer
//     better than its optimum by more than the slack and the floor, and than a bound of the LP from its duals as well
//     (band_bound: the optimum's point may be a repaired one, worse than the optimum; T-0674), or whose LP is
//     infeasible or whose rounded integers leave their bounds, or misses by more than 1e-6 a row whose columns those
//     integers fix (on its compensated sum: the solver's own LP may take that miss within its tolerances), needs more
//     than the solver's tolerances: beyond the band. The LP's optimum counts only at its point moved inside its bounds and found exact
//     in the relaxed LP (judge_point); else the answer is not shown inside, which fails a better B or C as beyond
//     does but proves no solve without presolve wrong (main, lift_round 1430003 #10793: the LP's -63.18 only beyond
//     its bounds and rows, -55.68 the exact optimum of the doubles at TOL 0, 1e-6 and 1e-5). R's answer beyond the
//     scaled model's band is asked again in the reference, where it was solved: inside that band, it is
//     tolerance-level (T-0502; T-0500's seven cases).
//     Not decided (T-0678): an answer beyond the band only because its integers have no point in it, whose own point
//     (integers rounded) misses rows by no more than the solver's test of it cannot see, 1e-6 and 4 ulps of the row's
//     largest term (point_at_rounding). Its line ends "(not decided)"; it is counted apart, neither a failure nor
//     tolerance-level nor a wrong solve without presolve (near_parallel 6720002 #11117: the claim is the band's
//     optimum, at integers that miss an equation of terms of 2.6e12 by 4.5e-5).
//   - Reference not backed (T-0767): all the answers of a case may be the same wrong one, which the comparisons below call
//     right as their objectives are close (near_parallel 6837001 #5615: -10.936 in every arm, the exact optimum -9.630;
//     an equation of terms of 6.5e13 missed by 0.004, under an ulp of them; on seeds 6837001-3 so in 175 cases of
//     27,627, T-0757). Where the answer check ended R or A, or its own point is outside the band, s.ref is solved once
//     more, by the judge and without presolve, with its nearly parallel pairs rewritten (q = +-p + t, rewrite_pairs),
//     which leaves no term for the rounding to hide in. R or A better than that answer by more than the slack, its own
//     point outside the band and none at its integers shown in it, is wrong (PairReference), and the rewritten
//     model's answer takes its place in the comparisons. A B or C wrong by the same rule is the solves' common fault:
//     no failure if the answer check ends it (B, whose solve has no check, is asked by its rule), else a failure,
//     "(proven wrong)". The case's line names the wrong answers ("OPTIMAL" after one that the check did not end) and
//     ends "(reference not backed)"; the cases are counted apart. A model without such a pair, and a case in which
//     neither R nor A is wrong, is judged as before.
//   - y (B or C) agrees with x (A or R) when the statuses are compatible and, for optima, the objectives are within
//     2e-6 relative (the standard fuzz's comparison) plus 1e-13 of the objective's magnitude |offset| + sum |c_j y_j|
//     (a shift of 1e9 under a cost of 1e3 makes terms of 1e12 whose rounding moves the sum by 1e-4, whatever presolve
//     does). Else the better of two optima proves the other wrong when its certificate's objective is better than the
//     other's by more than that slack plus the floor. A better B or C disagrees ("beyond the band") only when both
//     judges say so: its certificate does not back its claim and the band check puts it beyond, and T-0140's judge
//     (below) fails it (its exact objective, within 1e-13 of the magnitudes, is better than the other by more than
//     the slack). The band alone is no verdict on B: the test takes B's points within 5e-10 of the rows' magnitudes
//     (presolve's margins), and what such a miss buys is tolerance-level (T-0107); on seeds 1430001-3 the band alone
//     failed 9431 such answers that T-0140's judge passed (tight_row 2274 to 2322 per seed: presolve -1344.08 against
//     -1339.34, a miss of 0.0045 at 3.9e8), and the two together keep T-0140's failures whose gain needs more than
//     the TOL 1e-6 band (near_parallel 1430001 #1306: -178.87 against an exact -175.87, an integer row of 2.85e9
//     missed by 3.2e-5). An optimum against an INFEASIBLE: the INFEASIBLE is proven wrong when the optimum has a
//     certificate; else, as in T-0140's judge, it is tolerance-level. Anything else is tolerance-level. The judge is
//     about the doubles: an integer point that misses an integer row by a fraction of an ulp is not exact, though the
//     rationals the transforms rounded hold (random 1430003 #11451: the presolve arm's 79.63 is the doubles' exact
//     optimum at TOL 0; the no-presolve arm's 82.63 misses r10 by 1.4e-8 at 2e9).
//   - A failure: B or C proven wrong by A, unless it agrees with R; proven wrong by R, unless it agrees with A (then
//     the solve without presolve has the same fault: the search's at these magnitudes, not presolve's, as for "ref
//     differs" below); else agreeing with neither, as in T-0140's judge (printed "(beyond the band)" when one of the
//     two is a better answer beyond the band). On seeds 1430001-3 a proof that overrode the other comparison failed
//     answers that T-0140's judge passed: B equal to A with both beaten by R's point (timewindow 1430003 #1909:
//     184.44 against R's 179.44), and B better than A beyond the band, whose exact objective at its integers is A's
//     and differs from R's by just over the slack (tight_row 1430001 #391: -10.96, exact -5.081533 against A's
//     -5.081533 and R's -5.081522). B better than A but beaten by R's point still fails (timewindow 1430002 #5708:
//     B 617.17, A 866.18, R's exact 547.52). B or C proving A or R wrong is printed as "a solve without presolve is
//     wrong (not a presolve failure)".
//   MILP_FUZZ_JUDGE_TRACE=1 prints each comparison that is not close on stderr ("JUDGE ..."); MILP_FUZZ_JUDGE_ULPS=K
//   lets each row of an exact point miss by K ulps of its continuous terms on top of its summation's error (0).
// - T-0140's judge (MILP_FUZZ_SCALED_JUDGE=2; =1 without its check in the reference): a point is exact when, with its
//   integer columns rounded, every row and bound holds to 1e-9 + 1e-13 of its magnitude. An optimum's exact
//   objective: its own if its point is exact, else that of the continuous columns re-solved with the integers fixed
//   at its rounded values, else that of the same re-solve moved inward by 2e-6, if exact; else it has none. For an
//   answer of the scaled model, that point must also be exact in the reference, mapped back, with 8 ulps of the
//   transformed terms on top. y agrees with x when the objectives are close as above; at the tolerance level when
//   the better of the two has no exact objective or is not better than the other by more than that, when y is
//   optimal and x infeasible, or when y is infeasible and x's optimum has no exact objective. A failure: B or C
//   agrees with neither A nor R. At the scaled magnitudes 1e-13 of 2e9 accepts points that use the tolerances as
//   exact, and the arm that returned the exact optimum at TOL 0 failed against them.
// Where A disagrees with R, the solve without presolve is what moved at the large magnitudes: counted and printed
// ("ref differs"), not a failure of presolve. The search itself has such faults at these magnitudes (T-0107's notes:
// an integral LP point closing a node on an unrounded binary, the prune margin without the objective's offset), so
// a presolve arm is also judged against R, never against A alone.
//
// Registration: the long fuzz only, until the faults these tests found are fixed. No test has default iterations
// (the default ctest prints "in the long fuzz only"); run them with MILP_FUZZ_ITERS=12000, MILP_FUZZ_SEED=<new seed>,
// filter presolve_random_scaled. Over 3 x 12000 cases per test (T-0107), main failed 0.1 to 3 percent of each test's
// cases (vub none, tight-row 42, implint-round 7), and main with T-0101's fixes still 0 to 1 percent: any seed
// fails within a few hundred cases. A fixed seed that passes would hold for one compiler only: the generators
// (these and the base ones above) draw several numbers as the arguments or operands of one expression, whose order
// of evaluation is unspecified (clang and gcc on arm64 left to right, MSVC right to left), so another compiler
// draws other models from the same seed, and a dumped case replays with the same compiler. Default iterations come
// back only when the tests are clean on three seeds and every draw is sequenced.
// MILP_FUZZ_DUMP=<dir> (an existing directory): failing cases as scaled_<test>_case<it>.mps, with the reference as
// ..._ref.mps. MILP_FUZZ_ONLY=<it>: only that case is solved (with MILP_PRESOLVE_OFF=<step>, B and C leave the step
// out). Every solve is deterministic (scaled_params, T-0128): one binary gives a case the same verdict in every run
// and alone, so a change is compared with main by one run per arm, case by case (tools/fuzz_compare.py);
// MILP_FUZZ_DEFAULT_MODE=1 solves in the default mode instead. MILP_FUZZ_TIME_LIMIT=<s>: the time limit of every
// solve (300; 0: none), whose cases are named and counted apart (fuzz_limit.hpp, T-0667); the presolve run of B by
// itself has none. A case skipped (a solve NUMERIC or at a limit) is named on stdout, else its full pipeline's
// answer, so that the comparison sees a case that a change makes the solver give up (T-0464). An answer that the answer
// check keeps with NUMERIC (MILP_ANSWER_EXACT) is judged as if it were OPTIMAL, and its case is named and counted apart
// (fuzz_limit.hpp, T-0670). The judge's solves run in a process of their own without the run's MILP_* switches
// (judge_process.hpp), so a switch under test does not change the judge; MILP_FUZZ_JUDGE_INPROC=1 has them here.

namespace {

enum ScaleKind { kScaleCol, kShiftCol, kAffineCol, kShiftInt, kScaleRow, kLinkRow, kScaleKinds };
const char* const kScaleKindNames[kScaleKinds] = {"column scaled", "column shifted", "column affine",
                                                  "integer shifted", "row scaled", "link rows"};

struct ScaledModel {
  Model ref;           // the generated model with its link rows, at its own magnitudes
  Model m;             // ref at large magnitudes, with the same optimal value
  unsigned kinds = 0;  // bit k: a transformation of kind k was applied
  // m's column j is col_scale[j] x_j + col_shift[j] of ref's x_j (1 and 0: not transformed); the rows' scaling does
  // not change a point. For the judge: a point of m is exact when it is exact in ref (T-0140).
  std::vector<double> col_scale, col_shift;
};

// Uniform in [0, 1) from 53 random bits (the standard library's distributions differ between platforms).
double unit53(std::mt19937& rng) {
  const double hi = static_cast<double>(rng() >> 5), lo = static_cast<double>(rng() >> 6);
  return (hi * 67108864.0 + lo) / 9007199254740992.0;
}

// (1 + 9u) 10^k for an integer k in [lo, hi] (powers of ten exact, no libm): log-uniform over the decades.
double magnitude(std::mt19937& rng, int lo, int hi) {
  static const double pow10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9};
  const int k = lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
  return (1.0 + 9.0 * unit53(rng)) * pow10[k];
}

bool binary_col(const Model& m, Index j) {
  return m.col_type[j] == VarType::Binary ||
         (m.col_type[j] == VarType::Integer && m.col_lb[j] >= 0.0 && m.col_ub[j] <= 1.0);
}

// Link rows x + K b = R (half of them), x + K b >= R or x + K b <= R between random binaries b and continuous
// columns x with a finite bound e: x is e or just inside it (1e-9 to 1e-5) at one value of b, and a point further
// inside its domain at the other. In half of the models, 1 to 3 rows.
unsigned add_link_rows(Model& m, std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  std::vector<Index> bins, conts;
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (binary_col(m, j)) {
      bins.push_back(j);
    } else if (m.col_type[j] == VarType::Continuous && (is_finite(m.col_lb[j]) || is_finite(m.col_ub[j]))) {
      conts.push_back(j);
    }
  }
  if (bins.empty() || conts.empty() || uni(0, 1)) return 0;
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) J.push_back(j), I.push_back(m.A.index[p]), V.push_back(m.A.value[p]);
  }
  Index rows = m.num_rows();
  for (int k = uni(1, 3); k > 0; --k) {
    const Index x = conts[uni(0, static_cast<int>(conts.size()) - 1)], b = bins[uni(0, static_cast<int>(bins.size()) - 1)];
    const double l = m.col_lb[x], u = m.col_ub[x];
    const bool at_lb = is_finite(l) && (!is_finite(u) || uni(0, 1));
    const double e = at_lb ? l : u, dir = at_lb ? 1.0 : -1.0;
    const double width = is_finite(l) && is_finite(u) ? u - l : 0.0;
    const double far = e + dir * (width > 0.0 ? width * (0.1 + 0.9 * unit53(rng)) : 1.0 + 9.0 * unit53(rng));
    const double near = e + (uni(0, 1) ? 0.0 : dir * magnitude(rng, 0, 4) * 1e-9);
    const bool near_at_one = uni(0, 1);  // x = near at b = 1 (else at b = 0)
    const double R = near_at_one ? far : near, K = near_at_one ? far - near : near - far;
    const int op = uni(0, 3);  // 0, 1: equation; 2: >=; 3: <=
    m.row_lb.push_back(op == 3 ? -kInf : R);
    m.row_ub.push_back(op == 2 ? kInf : R);
    m.row_names.push_back("link" + std::to_string(rows));
    J.push_back(x), I.push_back(rows), V.push_back(1.0);
    J.push_back(b), I.push_back(rows), V.push_back(K);
    ++rows;
  }
  m.A = SparseMatrix::from_triplets(m.num_cols(), rows, J, I, V);
  return 1u << kLinkRow;
}

// The generated model m0 with link rows (ref) and at large magnitudes (m): see above. Per case, a column is
// transformed with probability 1/4 to 1, a row scaled with probability 0 to 2/3.
ScaledModel scale_model(Model m0, std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ScaledModel s;
  s.kinds = add_link_rows(m0, rng);
  s.ref = std::move(m0);
  const Model& r = s.ref;
  Model& m = s.m;
  m = r;
  const Index n = r.num_cols(), nr = r.num_rows();
  const int pc = uni(1, 4), pr = uni(0, 2);
  std::vector<double> sc(static_cast<size_t>(n), 1.0), q(static_cast<size_t>(n), 0.0);  // x = (x' - S) / s, q = S / s
  s.col_scale.assign(static_cast<size_t>(n), 1.0);
  s.col_shift.assign(static_cast<size_t>(n), 0.0);
  for (Index j = 0; j < n; ++j) {
    if (uni(1, 4) > pc) continue;
    double amax = 1.0, bmax = 1.0;
    for (Index p = r.A.begin(j); p < r.A.end(j); ++p) amax = std::max(amax, std::abs(r.A.value[p]));
    const double l = r.col_lb[j], u = r.col_ub[j];
    if (is_finite(l)) bmax = std::max(bmax, std::abs(l));
    if (is_finite(u)) bmax = std::max(bmax, std::abs(u));
    double scale = 1.0, shift = 0.0;
    int kind;
    if (r.col_type[j] == VarType::Continuous) {
      const int pick = uni(0, 2);
      kind = pick == 0 ? kScaleCol : pick == 1 ? kShiftCol : kAffineCol;
      if (kind != kShiftCol) scale = std::min(magnitude(rng, 0, 5), 1e9 / bmax) * (uni(0, 3) == 0 ? -1.0 : 1.0);
      if (kind != kScaleCol) shift = std::min(magnitude(rng, 1, 8), 2e9 * std::abs(scale) / amax) * (uni(0, 2) == 0 ? -1.0 : 1.0);
    } else if (r.col_type[j] == VarType::Integer && !binary_col(r, j)) {
      kind = kShiftInt;
      scale = uni(0, 3) == 0 ? -1.0 : 1.0;
      shift = std::round(std::min(magnitude(rng, 1, 8), 2e9 / amax)) * (uni(0, 2) == 0 ? -1.0 : 1.0);
    } else {
      continue;
    }
    sc[j] = scale;
    q[j] = shift / scale;
    s.col_scale[j] = scale;
    s.col_shift[j] = shift;
    double nl = is_finite(l) ? l * scale + shift : (scale > 0 ? -kInf : kInf);
    double nu = is_finite(u) ? u * scale + shift : (scale > 0 ? kInf : -kInf);
    if (scale < 0) std::swap(nl, nu);
    m.col_lb[j] = nl;
    m.col_ub[j] = nu;
    m.obj[j] = r.obj[j] / scale;
    m.obj_offset -= r.obj[j] * q[j];
    s.kinds |= 1u << kind;
  }
  std::vector<double> d(static_cast<size_t>(nr), 0.0), mag(static_cast<size_t>(nr), 1.0);
  for (Index j = 0; j < n; ++j) {
    double cm = 1.0;
    if (is_finite(m.col_lb[j])) cm = std::max(cm, std::abs(m.col_lb[j]));
    if (is_finite(m.col_ub[j])) cm = std::max(cm, std::abs(m.col_ub[j]));
    for (Index p = r.A.begin(j); p < r.A.end(j); ++p) {
      const Index i = r.A.index[p];
      m.A.value[p] = r.A.value[p] / sc[j];
      d[i] += r.A.value[p] * q[j];
      mag[i] = std::max(mag[i], std::abs(m.A.value[p]) * cm);
    }
  }
  for (Index i = 0; i < nr; ++i) {
    if (is_finite(r.row_lb[i])) m.row_lb[i] = r.row_lb[i] + d[i], mag[i] = std::max(mag[i], std::abs(m.row_lb[i]));
    if (is_finite(r.row_ub[i])) m.row_ub[i] = r.row_ub[i] + d[i], mag[i] = std::max(mag[i], std::abs(m.row_ub[i]));
  }
  std::vector<double> rs(static_cast<size_t>(nr), 1.0);
  for (Index i = 0; i < nr; ++i) {
    if (uni(1, 3) > pr) continue;
    const double f = std::min(magnitude(rng, 0, 5), 2e9 / mag[i]);
    if (f <= 1.0) continue;
    rs[i] = f * (uni(0, 3) == 0 ? -1.0 : 1.0);
    s.kinds |= 1u << kScaleRow;
  }
  for (Index p = 0; p < m.A.nnz(); ++p) m.A.value[p] *= rs[m.A.index[p]];
  for (Index i = 0; i < nr; ++i) {
    double lo = m.row_lb[i] * rs[i], hi = m.row_ub[i] * rs[i];
    if (rs[i] < 0) std::swap(lo, hi);
    m.row_lb[i] = lo, m.row_ub[i] = hi;
  }
  return s;
}

// A cost of 1e-9 to 1e3 (or 0) of either sign: tiny costs make the dual steps act on columns that the rows need.
double random_cost(std::mt19937& rng) {
  const int k = static_cast<int>(rng() % 6u);
  const double c = k == 0 ? 0.0 : k == 1 ? magnitude(rng, 0, 3) * 1e-9 : magnitude(rng, 0, 3);
  return rng() % 3u == 0 ? -c : c;
}

// Large sides with a small slack next to small pieces (the models of the audit T-0106: forcing1, dualbound1,
// domcol1, dualagg2). Rows a y + sum c_p p <= (or >=) a e + delta, y a column with a wide or a narrow domain (shifted
// by the scaling to magnitudes up to 1e9) at one of its bounds e, delta 1e-2..1 (or 0); the pieces are binaries with
// coefficients near delta or large ones of both signs, continuous columns with small domains and small integers.
// Further rows tie the pieces with small sides. In the scaled models a tolerance of 1e-9 of the side is of the size
// of the slack, on which the forcing rows, dual bounds, dominated columns and dual aggregation steps decide; at
// 200 iterations per seed it reached forcing rows (and a dual-bound case of the presolved solve alone), the tight-row
// generator below the other three.
Model random_slack_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  std::vector<Index> big, pieces;
  std::vector<double> lb, ub;
  std::vector<bool> is_int;
  auto col = [&](const std::string& name, double l, double u, VarType type) {
    const double c = random_cost(rng);
    const Index j = b.add_col(name, !is_finite(u) && c < 0.0 ? -c : c, l, u, type);
    lb.push_back(l), ub.push_back(u), is_int.push_back(type != VarType::Continuous);
    return j;
  };
  for (int k = uni(1, 3); k > 0; --k) {
    const int w = uni(0, 5);  // the domain: wide, narrow, or without an upper bound
    const double u = w == 0 ? kInf : w <= 2 ? magnitude(rng, 0, 5) : magnitude(rng, 0, 1) * 1e-2;
    const bool integer = w != 0 && u >= 2.0 && uni(0, 2) == 0;
    big.push_back(col("y" + std::to_string(k), 0.0, integer ? std::floor(u) : u, integer ? VarType::Integer : VarType::Continuous));
  }
  for (int k = uni(1, 3); k > 0; --k) pieces.push_back(col("b" + std::to_string(k), 0.0, 1.0, VarType::Binary));
  for (int k = uni(1, 2); k > 0; --k) pieces.push_back(col("w" + std::to_string(k), 0.0, magnitude(rng, 0, 2) * 1e-2, VarType::Continuous));
  if (uni(0, 1)) pieces.push_back(col("i", 0.0, uni(1, 5), VarType::Integer));
  auto pick = [&](const std::vector<Index>& v) { return v[uni(0, static_cast<int>(v.size()) - 1)]; };
  int r = 0;
  for (int k = uni(1, 4); k > 0; --k) {
    const Index y = pick(big);
    const bool at_ub = is_finite(ub[y]) && uni(0, 1);
    const double e = at_ub ? ub[y] : lb[y];
    const double a = uni(0, 3) == 0 ? (uni(0, 1) ? 1.0 : -1.0) * magnitude(rng, 0, 3) : (uni(0, 1) ? 1.0 : -1.0);
    const double delta = uni(0, 4) == 0 ? 0.0 : magnitude(rng, 0, 2) * 1e-2;
    const bool le = uni(0, 1);
    const Index i = b.add_row("s" + std::to_string(r++), le ? -kInf : a * e - delta, le ? a * e + delta : kInf);
    b.add_coef(i, y, a);
    std::vector<Index> seen{y};
    if (uni(0, 3) == 0) {  // a second column with a wide domain
      const Index z = pick(big);
      if (z != y) b.add_coef(i, z, uni(0, 1) ? 1.0 : -1.0), seen.push_back(z);
    }
    for (int q = uni(1, 3); q > 0; --q) {
      const Index p = pick(pieces);
      if (std::find(seen.begin(), seen.end(), p) != seen.end()) continue;
      seen.push_back(p);
      double c;
      if (!is_int[p]) {
        c = 1.0;
      } else if (ub[p] > 1.0 || uni(0, 2)) {
        c = std::max(delta, 1e-2) * (0.1 + 1.9 * unit53(rng));
      } else {
        c = magnitude(rng, 0, 3);
      }
      b.add_coef(i, p, uni(0, 1) ? c : -c);
    }
  }
  for (int k = uni(1, 3); k > 0; --k) {  // pieces tied with small sides
    const Index p = pick(pieces), q = pick(pieces);
    if (p == q) continue;
    const double side = magnitude(rng, 0, 2) * 1e-2;
    const int op = uni(0, 2);
    const Index i = b.add_row("t" + std::to_string(r++), op == 1 ? -kInf : side, op == 0 ? kInf : side + (op == 2 ? 1.0 : 0.0));
    b.add_coef(i, p, 1.0);
    b.add_coef(i, q, uni(0, 2) == 0 ? -1.0 : 1.0);
  }
  return b.build();
}

// The audit T-0106's four models of a large side with a small slack (forcing1, dualbound1, domcol1, dualagg2), their
// numbers drawn: the side's magnitude B 1e6..1e9 (a column at or near a bound of that size), the true slack d
// 1e-3..1e-1, below 1e-9 B, the tolerance of the four steps, in about half of the cases, and costs such that using
// the slack gains L = 1..1000. One or two per model, each on its own columns, each row negated at random:
// - forcing:   y + a b <= B + d, y in [B, B + u], a < d: b = 1 fits; a forcing row fixes b = 0. y + w >= B + h with
//              w costing (one in two) gives y's value a price.
// - dual bound: x + y >= F + d, x integer in [0, 2F] with a tiny cost, y in [0, 1] dear: x = F + 1 is best; the dual
//              bound F + d rounded down gives x <= F.
// - dominated: xj + xk + w >= B + d, xj in [0, B] dominating the slightly dearer xk, w dear: xk = d is best; fixing
//              xk = 0 as dominated makes w pay. w + z >= e (one in two) keeps w from being dominated as well.
// - dual aggregation: A xj - A y + z + v <= B, binaries xj (no cost or a tiny gain) and y, z in [B - wz, B], v in
//              [0, d] dear the other way (wz < d): y = 1, xj = 0, v = d is best; taking the row as redundant at y = 1
//              aggregates xj = y, and y = 1 then leaves v only wz.
// The scaling on top keeps the ratio of the slack to the side or makes the side larger.
Model random_tight_row_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  int r = 0;
  auto row = [&](const std::vector<std::pair<Index, double>>& terms, double lo, double hi) {
    const double s = uni(0, 1) ? 1.0 : -1.0;
    const Index i = b.add_row("r" + std::to_string(r++), s > 0 ? lo : -hi, s > 0 ? hi : -lo);
    for (const auto& [j, a] : terms) b.add_coef(i, j, s * a);
  };
  for (int k = uni(1, 2); k > 0; --k) {
    const std::string n = std::to_string(k);
    const double B = magnitude(rng, 6, 8), d = magnitude(rng, 0, 1) * 1e-3, L = magnitude(rng, 0, 2);
    switch (uni(0, 3)) {
      case 0: {
        const double a = d * (0.2 + 0.7 * unit53(rng)), cw = magnitude(rng, 0, 1);
        const Index y = b.add_col("fy" + n, 0.0, B, B + magnitude(rng, 0, 3), VarType::Continuous);
        const Index bin = b.add_col("fb" + n, -(L + cw * a), 0.0, 1.0, VarType::Binary);
        row({{y, 1.0}, {bin, a}}, -kInf, B + d);
        if (uni(0, 1)) {
          const Index w = b.add_col("fw" + n, cw, 0.0, 10.0, VarType::Continuous);
          row({{y, 1.0}, {w, 1.0}}, B + 1.0 + 4.0 * unit53(rng), kInf);
        }
        break;
      }
      case 1: {
        const double F = std::floor(B), cy = L / d;
        const Index x = b.add_col("dx" + n, magnitude(rng, 0, 2) * 1e-9, 0.0, 2.0 * F, VarType::Integer);
        const Index y = b.add_col("dy" + n, cy, 0.0, 1.0, VarType::Continuous);
        row({{x, 1.0}, {y, 1.0}}, F + d, kInf);
        if (uni(0, 1)) {
          const Index z = b.add_col("dz" + n, 2.0 * cy, 0.0, 1.0, VarType::Continuous);
          row({{y, 1.0}, {z, 1.0}}, magnitude(rng, 0, 1) * 1e-3, kInf);
        }
        break;
      }
      case 2: {
        const double ej = magnitude(rng, 0, 2) * 1e-9, cw = L / d;
        const Index xj = b.add_col("xj" + n, ej, 0.0, B, VarType::Continuous);
        const Index xk = b.add_col("xk" + n, ej + magnitude(rng, 0, 2) * 1e-7, 0.0, magnitude(rng, 0, 1), VarType::Continuous);
        const Index w = b.add_col("xw" + n, cw, 0.0, 1.0, VarType::Continuous);
        row({{xj, 1.0}, {xk, 1.0}, {w, 1.0}}, B + d, kInf);
        if (uni(0, 1)) {
          const Index z = b.add_col("xz" + n, 2.0 * cw, 0.0, 1.0, VarType::Continuous);
          row({{w, 1.0}, {z, 1.0}}, magnitude(rng, 0, 1) * 1e-3, kInf);
        }
        break;
      }
      default: {
        const double A = magnitude(rng, 2, 3), wz = d * (0.1 + 0.4 * unit53(rng)), cy = magnitude(rng, 0, 0);
        const Index xj = b.add_col("aj" + n, uni(0, 1) ? 0.0 : -magnitude(rng, 0, 2) * 1e-9, 0.0, 1.0, VarType::Binary);
        const Index y = b.add_col("ay" + n, cy, 0.0, 1.0, VarType::Binary);
        const Index z = b.add_col("az" + n, -1e-9, B - wz, B, VarType::Continuous);
        const Index v = b.add_col("av" + n, -(cy + L) / (d - wz), 0.0, d, VarType::Continuous);
        row({{xj, A}, {y, -A}, {z, 1.0}, {v, 1.0}}, -kInf, B);
        break;
      }
    }
  }
  return b.build();
}

// Probing's liftings at a large slack (T-0101's second fault, probing.cpp find_lifts): the slack delta a probe shows
// in a row is rounded to an integer within 1e-8 |delta|, which from |delta| = 5e7 on is any rounding, also upwards
// past the probe's bound. One or two blocks, each row negated at random:
//   link   y + K b <= U                     y in [0, U], U 1e8..1e9, K 0.3..0.8 U: b = 1 gives y <= U - K
//   big    y + z + a b <= U + Z - e         z in [0, Z] small, e < Z: not redundant; probing b = 1 shows the slack
//                                           K - e - a and lifts a to a + K - e - a (rounded)
//   cover  y + z + D w >= D, D = U - K + Z - t, t 0 or below 1e-3
// b gains G, w costs Gw: the optimum is b = 1, w = 0 with y + z at the probe's maximum U - K + Z, which a lifting
// rounded up by more than t cuts off (b = 1 then needs w). b is in the big row already: lifts that add an entry are
// applied only within a tenth of the nonzeros, none in a model this small. The data are not integral (integral
// data below 1e9 are lifted exactly, without rounding).
Model random_lift_round_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  int r = 0;
  auto row = [&](const std::vector<std::pair<Index, double>>& terms, double lo, double hi) {
    const double s = uni(0, 1) ? 1.0 : -1.0;
    const Index i = b.add_row("r" + std::to_string(r++), s > 0 ? lo : -hi, s > 0 ? hi : -lo);
    for (const auto& [j, a] : terms) b.add_coef(i, j, s * a);
  };
  for (int k = uni(1, 2); k > 0; --k) {
    const std::string n = std::to_string(k);
    const double U = magnitude(rng, 8, 8), K = (0.3 + 0.5 * unit53(rng)) * U, Z = magnitude(rng, 0, 1);
    const double a = 0.5 + 4.5 * unit53(rng), e = (0.2 + 0.6 * unit53(rng)) * Z;
    const double t = uni(0, 1) ? 0.0 : 1e-3 * unit53(rng), D = U - K + Z - t;
    const double G = magnitude(rng, 0, 1), Gw = magnitude(rng, 0, 1);
    const Index y = b.add_col("ly" + n, magnitude(rng, 0, 0) * 1e-9, 0.0, U, VarType::Continuous);
    const Index z = b.add_col("lz" + n, magnitude(rng, 0, 0) * 1e-9, 0.0, Z, VarType::Continuous);
    const Index bin = b.add_col("lb" + n, -G, 0.0, 1.0, VarType::Binary);
    const Index w = b.add_col("lw" + n, Gw, 0.0, 1.0, VarType::Binary);
    row({{y, 1.0}, {bin, K}}, -kInf, U);
    row({{y, 1.0}, {z, 1.0}, {bin, a}}, -kInf, U + Z - e);
    row({{y, 1.0}, {z, 1.0}, {w, D}}, D, kInf);
  }
  return b.build();
}

// Implied integers at a large side (T-0101's third fault, implied_int.cpp integral()): a ratio or a side over a_j
// counts as integral within 1e-9 of its size, so from |side / a_j| = 1e8 on a fraction f up to 0.1 (0.5 at 5e8)
// passes. One or two blocks, rows negated at random, one block in two of each shape:
//   primal  c z + sum_k K_k c x_k = c (V + f)    x_k integer in [0, X_k] (X_k 1..3), K_k integers 1e4..1e7 (a ratio
//                                                that keeps the doubleton aggregation from removing z), V 1e8..1e9 an
//                                                integer, c 0.1..10; z continuous in [V + f - n1 - l0, V + f + u0],
//                                                n1 = sum K_k x_k at a point below the largest (z's lower bound cuts
//                                                part of the equation's range: z is not implied free), l0, u0 in
//                                                (0, 1 - f). z is marked integer and its bounds rounded inward: the
//                                                largest value V + f is cut, the smallest too when l0 < f.
//   dual    c z + sum_k K_k c x_k <= c (V + f), c z - c x_1 >= c (V - W), z in [0, V + W] with a gain (integral
//                                                bounds): at the optimum z sits on V + f - sum K_k x_k, which an
//                                                integral z misses by f.
// The costs are not integral (an integral objective would let the search round its bound: T-0101's S1, not this).
// The offset takes off z's cost times V.
Model random_implint_round_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  int r = 0;
  double offset = 0.0;
  auto row = [&](const std::vector<std::pair<Index, double>>& terms, double lo, double hi) {
    const double s = uni(0, 1) ? 1.0 : -1.0;
    const Index i = b.add_row("r" + std::to_string(r++), s > 0 ? lo : -hi, s > 0 ? hi : -lo);
    for (const auto& [j, a] : terms) b.add_coef(i, j, s * a);
  };
  auto cost = [&] { return (0.1 + 0.9 * unit53(rng)) * magnitude(rng, 0, 1) * (uni(0, 1) ? 1.0 : -1.0); };
  for (int k = uni(1, 2); k > 0; --k) {
    const std::string n = std::to_string(k);
    const double V = std::floor(magnitude(rng, 8, 8)), c = magnitude(rng, 0, 0) * (uni(0, 1) ? 1.0 : 0.1);
    const double f = (0.2 + 0.8 * unit53(rng)) * std::min(0.45, 1e-9 * V);
    std::vector<std::pair<Index, double>> terms;
    std::vector<Index> xs;
    // n1: sum K_k x_k at a point below the largest (z's lower bound cuts the points beyond it).
    double span = 0.0, n1 = 0.0, K0 = 0.0;
    for (int q = uni(1, 2); q > 0; --q) {
      const double K = std::floor(magnitude(rng, 4, 6));
      const int X = uni(1, 3);
      const Index x = b.add_col("ix" + n + "_" + std::to_string(q), cost(), 0.0, X, VarType::Integer);
      terms.push_back({x, K * c});
      xs.push_back(x);
      span += K * X;
      n1 += K * uni(0, X);
      if (K0 == 0.0) K0 = K;
    }
    if (n1 >= span) n1 -= K0;
    if (uni(0, 1)) {
      const double l0 = (1.0 - f) * (0.1 + 0.8 * unit53(rng)), u0 = (1.0 - f) * (0.1 + 0.8 * unit53(rng));
      const double cz = cost();
      const Index z = b.add_col("iz" + n, cz, V + f - n1 - l0, V + f + u0, VarType::Continuous);
      offset -= cz * V;
      terms.push_back({z, c});
      row(terms, c * (V + f), c * (V + f));
    } else {
      const double cz = -magnitude(rng, 0, 1), W = span + uni(1, 1000);
      const Index z = b.add_col("iz" + n, cz, 0.0, V + W, VarType::Continuous);
      offset -= cz * V;
      terms.push_back({z, c});
      row(terms, -kInf, c * (V + f));
      row({{z, c}, {xs[0], -c}}, c * (V - W), kInf);
    }
  }
  b.model().obj_offset = offset;
  return b.build();
}

// Integer equations with near-integral large coefficients (the audit's sparsify1, sparsify2, zerohalf2): g sum_S x_s +
// (K + f) x_p - K x_q = rhs over small integers x_s (s in S) and large ones x_p, x_q, K 1e5..1e6 an integer, f = t / v
// with |t| 1..3, so that x_p = x_q = v leaves t. The rows y <= g sum_S x_s - rhs (the same columns: sparsify adds
// the equation to them) tie the objective to the equation; a knapsack limits the small ones; a planted point is
// feasible. Rounding K + f to K moves a row by f x_p, t at the planted point. The domains of x_p, x_q are within 30
// of v, so that the solves without presolve stay short (sparsify2's [0, 6000] takes 12000 nodes).
// The integrality tolerance must not reach the optimum's value, or the solves without presolve take points that hold
// only by it, and the comparison has no exact optimum to judge by: an integer 1e-6 off moves a row by 1e-6 K, below
// one unit of y (an integer) for K < 1e6, but more than f, so that x_p = x_q = v + k holds for any k by the
// tolerance; x_p's cost and its upper bound v make v its best value.
Model random_near_integral_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  std::vector<Index> xs;
  std::vector<int> planted;
  for (int k = uni(2, 4); k > 0; --k) {
    const int ub = uni(1, 5);
    xs.push_back(b.add_col("x" + std::to_string(k), uni(0, 2) ? 0.0 : uni(-2, 2), 0.0, ub, VarType::Integer));
    planted.push_back(uni(0, ub));
  }
  const int ylim = uni(3, 9);
  const Index y = b.add_col("y", -1.0, -ylim, ylim, VarType::Integer);
  int r = 0;
  for (int e = uni(1, 2); e > 0; --e) {
    const int g = uni(2, 3), t = uni(0, 1) ? uni(1, 3) : -uni(1, 3);
    // |f| = |t| / v at 0.4 to 2 times sparsify's integral() threshold 1e-9 K, so that three in four are rounded to K:
    // v 500..75000, the terms K v 1e9 |t| whatever K is.
    const double K = std::round(magnitude(rng, 5, 5));
    const double v = std::round(std::abs(t) * 1e9 / K * (0.5 + 2.0 * unit53(rng)));
    const Index p = b.add_col("p" + std::to_string(e), -magnitude(rng, 0, 2) * 1e-3, v - uni(0, 30), v, VarType::Integer);
    const Index q = b.add_col("q" + std::to_string(e), 0.0, v - uni(0, 30), v + uni(0, 30), VarType::Integer);
    std::vector<Index> s;
    int sigma = 0;
    for (size_t k = 0; k < xs.size(); ++k) {
      if (s.empty() || uni(0, 3)) s.push_back(xs[k]), sigma += planted[k];
    }
    const double rhs = g * sigma + t;  // g sigma + (K + f) v - K v
    const Index i = b.add_row("e" + std::to_string(r++), uni(0, 3) == 0 ? rhs - (g - 1) : rhs, rhs);
    for (Index j : s) b.add_coef(i, j, g);
    b.add_coef(i, p, K + t / v);
    b.add_coef(i, q, -K);
    if (e == 1 || uni(0, 1)) {  // y <= g sum_S x_s - rhs, -t at the planted point (sparsify2: rhs 3, t -3)
      const Index c = b.add_row("r" + std::to_string(r++), -kInf, -rhs);
      for (Index j : s) b.add_coef(c, j, -g);
      b.add_coef(c, y, 1.0);
    }
  }
  std::vector<int> weight;
  int cap = uni(0, 3);
  for (int x : planted) weight.push_back(uni(1, 3)), cap += weight.back() * x;
  const Index kn = b.add_row("q" + std::to_string(r++), -kInf, cap);
  for (size_t k = 0; k < xs.size(); ++k) b.add_coef(kn, xs[k], weight[k]);
  return b.build();
}

// Coefficients that agree, or cancel, to a relative 5e-14..2e-12 beside terms of 1e11..1e14, and integer chains of
// implied integers (T-0123's family). One or two gadgets per model on columns of their own, each with a feasible
// point planted; small integers s (bounds 1..5, a knapsack over them that the planted point meets) with a common
// coefficient g (2 or 3). F, 0.5..20: the coefficients differ by 1e-12 / F of the size the presolve steps compared
// them at (F < 1: a control, no step took them as equal).
//   cols   sparsify5 (T-0101's pre-review): e: g sum s + (K - d) p - K q = rhs, r: -g sum s - K p + K q + y <= -rhs,
//          p and q integers in [0, U], y an integer with a cost < 0. e forces p = q and g sum s = rhs + d p; e + r
//          gives y <= d p. d = 2^-k (K - d exact), rhs = g c0 + rho with rho not a multiple of g, so d p = g m - rho:
//          the optimum is at the largest m that p <= U allows (planted: 1 or 2). p and q are parallel to d / K =
//          1e-12 / F: merged as parallel columns (F >= 1) or cancelled by sparsify (e + r: y <= 0; F >= 10), the
//          model left out d p, 1 to 5 at the optimum. K = 1e12 F d is kept in [1.25e5, 1e6) by d (p 5e5..1e9):
//          an integer 1e-6 off then moves e by less than a unit of y, so that the solves without presolve find the
//          exact optimum (at K = 1e9 they take p - q = 1e-6 for a better y: tolerance-level, which hides presolve's
//          faults). A third add p + 2 q <= cz (between 3 p* and 3 U: p and q are not parallel), a third a continuous
//          w in e with w <= v, a binary (sparsify leaves e alone; sparsify5's r6).
//   rows   A b + g sum s + c p <= R and lambda (A b + g sum s + (c + d) p) >= lambda R (lambda of either sign; b a
//          binary and the first column of both, A and c multiples of g, c < A): A b + g sum s + c p, a multiple of g,
//          lies in [R - d p, R] with R = g m + rho, so p needs d p >= rho. Normalized by A, the rows differ by d / A
//          = 1e-12 / F at c / A below 1, which an absolute 1e-12 took as equal (F >= 1): merged, the two sides make
//          the single value R or R - d p, and the model has no integer point. d = 2^-k keeps A in [1.25e5, 1e6) as K
//          above; p 5e5..1e9.
//   chain  chain8 (R8): x1 = (1 - f) y + w, x2 = M x1 + v, x2 + M t <= ub = 2 M - (1 - e) M f, x1 + k z_k <= k + 1.5
//          (k = 1..8, which keep x1 in the model), y, w, t, z_k binaries, v in [0, 3], x2 in [0, ub]. f 2e-10..9e-10
//          lets x1 pass the implied-integer test; x2 = M x1 + v is then M f (4e-7 to 1.8e-5) off an integer at y = 1,
//          and taken as integer, its bound ub rounded down by a whole unit where (1 - e) M f > 1e-6 cuts off y = w = 1.
// Every draw is sequenced (one per statement).
Model random_near_parallel_model(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  ModelBuilder b;
  int nr = 0, nc = 0;
  using Terms = std::vector<std::pair<Index, double>>;
  auto col = [&](const char* pre, double cost, double lo, double hi, VarType t) {
    return b.add_col(pre + std::to_string(nc++), cost, lo, hi, t);
  };
  auto row = [&](double lo, double hi, const Terms& terms) {
    const Index i = b.add_row("r" + std::to_string(nr++), lo, hi);
    for (const auto& [j, a] : terms) b.add_coef(i, j, a);
  };
  auto spread = [&] {  // F (see above)
    const int bucket = uni(0, 3);
    const double u = unit53(rng);
    return bucket == 0 ? 0.5 + 0.5 * u : bucket == 1 ? 1.0 + 9.0 * u : 10.0 + 10.0 * u;
  };
  // Small integers (coefficient g in `terms`, costs in [-3, 3] if `costs`); returns their planted sum (>= 1).
  auto smalls = [&](Terms& terms, double g, bool costs) {
    const int n = uni(2, 4);
    int sum = 0, cap = 0;
    Terms kn;
    for (int k = 0; k < n; ++k) {
      const int ub = uni(1, 5);
      const int cost = costs ? uni(-3, 3) : 0;
      const Index s = col("s", cost, 0.0, ub, VarType::Integer);
      const int val = uni(k == 0 ? 1 : 0, ub);
      const int w = uni(1, 3);
      terms.push_back({s, g});
      kn.push_back({s, w});
      sum += val;
      cap += w * val;
    }
    const int extra = uni(0, 3);
    row(-kInf, cap + extra, kn);
    return sum;
  };
  auto gadget_cols = [&] {
    const int g = uni(2, 3);
    const int rho = uni(1, g - 1);
    Terms e;
    const int S = smalls(e, g, false);
    const int m = std::min(uni(0, 3) == 0 ? 2 : 1, S);
    const double F = spread();
    const int k = std::ilogb(1e6 * F) + uni(1, 3);  // K = 1e12 F 2^-k in [1.25e5, 1e6)
    const double d = std::ldexp(1.0, -k);
    const double pstar = (g * m - rho) * std::ldexp(1.0, k);
    const double K = g * std::round(1e12 * d * F / g);
    const int spare = uni(2, g * (1 << k) - 1);  // p* + g 2^k would allow m + 1
    const double U = pstar + spare;
    const int kind = uni(0, 2);  // 0: p, q parallel; 1: the row z; 2: w in e
    const double cy = 0.5 + 4.5 * unit53(rng);
    const int Y = g * m + uni(0, 3);
    const Index p = col("p", 0.0, 0.0, U, VarType::Integer);
    const Index q = col("q", 0.0, 0.0, U, VarType::Integer);
    const Index y = col("y", -cy, 0.0, Y, VarType::Integer);
    const double rhs = g * (S - m) + rho;
    Terms r;
    for (const auto& [j, a] : e) r.push_back({j, -a});
    e.push_back({p, K - d});
    e.push_back({q, -K});
    r.push_back({p, -K});
    r.push_back({q, K});
    r.push_back({y, 1.0});
    if (kind == 2) {
      const Index w = col("w", 0.0, 0.0, 1.0, VarType::Continuous);
      const Index v = col("v", 0.0, 0.0, 1.0, VarType::Integer);
      e.push_back({w, 1.0});
      row(-kInf, 0.0, {{w, 1.0}, {v, -1.0}});
    }
    row(rhs, rhs, e);
    row(-kInf, -rhs, r);
    if (kind == 1) {
      const int cz = uni(0, spare - 1);
      row(-kInf, 3.0 * (pstar + cz), {{p, 1.0}, {q, 2.0}});
    }
  };
  auto gadget_rows = [&] {
    const int g = uni(2, 3);
    const int rho = uni(1, g - 1);
    const double F = spread();
    const int k = std::ilogb(1e6 * F) + uni(1, 3);  // A = 1e12 F 2^-k in [1.25e5, 1e6)
    const double d = std::ldexp(1.0, -k);
    const double A = g * std::round(1e12 * d * F / g);
    const int cb = uni(-9, 9);
    const Index bc = col("b", cb, 0.0, 1.0, VarType::Integer);  // first: the rows are normalized by A
    Terms hi = {{bc, A}};
    const int S = smalls(hi, g, true);
    const int c = g * uni(1, 20);
    const int bstar = uni(0, 1);
    const int mult = rho + uni(0, 2);
    const int off = uni(0, 1000);
    const double pstar = mult * std::ldexp(1.0, k) + off;
    const int spare = uni(0, 1 << k);
    const int cp_sign = uni(0, 1);
    const double cp = (cp_sign ? 1.0 : -1.0) * (1.0 + 9.0 * unit53(rng)) * 1e-7;
    const Index p = col("p", cp, 0.0, pstar + spare, VarType::Integer);
    hi.push_back({p, static_cast<double>(c)});
    const double R = A * bstar + g * S + c * pstar + rho;
    const int lam_kind = uni(0, 3);
    const double lam_mag = lam_kind == 0 ? 1.0 : 0.1 + 9.9 * unit53(rng);
    const double lambda = lam_kind == 1 ? -lam_mag : lam_mag;
    Terms lo;
    for (const auto& [j, a] : hi) lo.push_back({j, lambda * (j == p ? a + d : a)});
    row(-kInf, R, hi);
    if (lambda > 0) {
      row(lambda * R, kInf, lo);
    } else {
      row(-kInf, lambda * R, lo);
    }
  };
  auto gadget_chain = [&] {
    const double f = (2.0 + 7.0 * unit53(rng)) * 1e-10;
    const double M = std::round(2e3 + 1.8e4 * unit53(rng));
    const double e = 0.1 + 0.4 * unit53(rng);
    const double cst = 0.5 + 4.5 * unit53(rng);
    const double ub = 2.0 * M - (1.0 - e) * M * f;
    const Index y = col("y", -cst, 0.0, 1.0, VarType::Integer);
    const Index w = col("w", -0.9 * cst, 0.0, 1.0, VarType::Integer);
    const Index v = col("v", 0.0, 0.0, 3.0, VarType::Integer);
    const Index t = col("t", -0.5 * cst, 0.0, 1.0, VarType::Integer);
    const Index x1 = col("x", 0.0, 0.0, kInf, VarType::Continuous);
    const Index x2 = col("x", 0.0, 0.0, ub, VarType::Continuous);
    row(0.0, 0.0, {{x1, 1.0}, {y, -(1.0 - f)}, {w, -1.0}});
    row(0.0, 0.0, {{x2, 1.0}, {x1, -M}, {v, -1.0}});
    row(-kInf, ub, {{x2, 1.0}, {t, M}});
    for (int kk = 1; kk <= 8; ++kk) {
      const Index z = col("z", -0.01 * cst, 0.0, 1.0, VarType::Integer);
      row(-kInf, kk + 1.5, {{x1, 1.0}, {z, static_cast<double>(kk)}});
    }
  };
  for (int n = uni(1, 2); n > 0; --n) {
    const int kind = uni(0, 2);
    if (kind == 0) {
      gadget_cols();
    } else if (kind == 1) {
      gadget_rows();
    } else {
      gadget_chain();
    }
  }
  return b.build();
}

// Free columns in equations with an integer column of a large coefficient, neos-4984115-canche's shape (T-1369's family;
// free_cols_models.hpp): the units p x - q y - K z = r with x and y free, on their own or in a chain, K from 150 to 3e6.
// For the option's first rule. Its second needs two free columns whose costs balance but for rounding, and the scaling
// rounds every cost: such a pair makes most scaled models unbounded by 1e-16 of a cost, with the option and without it, and
// the solves that judge call some of them UNBOUNDED and some optimal (41 of 54 failing cases in 400; the other 13
// came from directions of cost 0, hence margin). tests/test_free_cols.cpp enumerates models with the pair, not scaled.
Model random_free_column_model(std::mt19937& rng) {
  milp_test::Draw draw(rng);
  const bool chain = draw.in(0, 1) == 1;
  return milp_test::random_free_col_units(rng, chain, false, true).model();
}

// MILP_FUZZ_DEFAULT_MODE=1: the scaled tests solve in the default (opportunistic) mode, as before T-0128.
bool fuzz_default_mode() {
  static const bool on = [] { const char* v = std::getenv("MILP_FUZZ_DEFAULT_MODE"); return v && std::atoi(v) != 0; }();
  return on;
}

// The parameters of every solve of the scaled tests: fuzz_params() in deterministic mode (T-0128), so that one binary
// gives each case the same answers, and so the same verdict, in every run on any machine load, and a case replayed
// alone (MILP_FUZZ_ONLY) the verdict it had in the whole run: the cases that fail with a change and not without it
// are then counted from one run per arm (tools/fuzz_compare.py). In the default mode, even on one thread and without
// a time limit, the search starts a helper thread (feasibility jump, local MIP, conflict search: Search::fj_start)
// whose points reach the search whenever the helper finds them, and the search stops it when it ends: the answers
// depended on the machine's load (tight_row, seed 1160001, twice on one machine: 54 and 47 failing cases, 11 in
// both; T-0116). Deterministic mode takes the helper's points at fixed amounts of its work. No work limit: the
// node limit (20000) bounds every search in both modes, and the time limit (MILP_FUZZ_TIME_LIMIT, 300 s; T-0667) is
// there for a root that does not end: a case that reaches it is skipped, the one verdict that the clock decides.
// The helper's budgets before the root are cut (ScaledHelperBudget, below). fuzz_params() for the standard fuzz, which runs in the default
// ctest, keeps the default mode. MILP_FUZZ_DEFAULT_MODE=1 keeps the default mode: a wrong answer that only its
// timing shows is still a wrong answer.
SolverParams scaled_params() {
  SolverParams params = fuzz_params();
  params.deterministic = !fuzz_default_mode();
  return params;
}

// An LP of the judge, in its own process. One at the time limit leaves the case without a verdict (judge_limit).
SolveResult judge_lp(const Model& m, const SolverParams& params) {
  const SolveResult r = milp_test::judge_solve(m, params);
  milp_test::FuzzCase::note(r, "judge");
  return r;
}

bool judge_limit() { return milp_test::FuzzCase::noted("judge"); }

// Deterministic mode only, for the run of a scaled test: the helper's work before the search's first sync at the
// root, which every solve waits for, cut to about what it does in the default mode before such a small model's
// search has ended (a millisecond or less): its first release MILP_FJ_FIRST_RELEASE 1e5 (1e6 by default, ~3 ms of
// feasibility jump and local MIP) and the conflict search's first pass MILP_CDS_FIRST 1e6 (1e9, up to ~0.7 s where
// it finds no point; it has no checkpoint). With the solver's budgets the long fuzz took ~33 times as long as in
// the default mode (12000 cases on a node: tight_row 242 s, divisor ~2230 s, near_integral ~4200 s; default mode
// 11-32 s per test; T-0128), with these about 2-6 times (1000 cases on the Mac: tight_row 4.6 s, near_integral
// 6.5 s, divisor 6.6 s; default mode 1.8-2.7 s). A value set in the environment is kept (MILP_FJ_FIRST_RELEASE=1e6
// MILP_CDS_FIRST=1e9: the solver's budgets); the others are put back at the end.
struct ScaledHelperBudget {
  struct Knob {
    const char* name;
    const char* value;
    bool set = false;
  };
  Knob knobs[2] = {{"MILP_FJ_FIRST_RELEASE", "1e5"}, {"MILP_CDS_FIRST", "1e6"}};
  ScaledHelperBudget() {
    if (fuzz_default_mode()) return;
    for (Knob& k : knobs) {
      if (std::getenv(k.name)) continue;
      set_presolve_env(k.name, k.value);
      k.set = true;
    }
  }
  ~ScaledHelperBudget() {
    for (const Knob& k : knobs) {
      if (k.set) set_presolve_env(k.name, nullptr);
    }
  }
  ScaledHelperBudget(const ScaledHelperBudget&) = delete;
  ScaledHelperBudget& operator=(const ScaledHelperBudget&) = delete;
  // For the run's identity line: "first release 1e5, conflict search first pass 1e6" (the values in effect).
  std::string describe() const {
    if (fuzz_default_mode()) return "";
    const char* fr = std::getenv("MILP_FJ_FIRST_RELEASE");
    const char* cf = std::getenv("MILP_CDS_FIRST");
    return std::string(", helper first release ") + (fr ? fr : "1e6") + ", conflict search first pass " +
           (cf ? cf : "1e9");
  }
};

// An optimal answer's point holds in m without the tolerances: with its integer columns rounded, every row and bound
// holds to 1e-9 + 1e-13 of its magnitude (sum |a_ij x_j|, |bound|), rounding error. A point that is feasible only
// by the tolerances (an integer 1e-7 off times a coefficient 1e6 is 0.1 of a row) is not exact, and may be better
// than any exact one by much more than the gap.
bool exact_point(const Model& m, const SolveResult& r) {
  if (r.status != Status::Optimal || !r.has_solution) return false;
  const double rel = 1e-13;
  std::vector<double> x = r.x;
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (is_integral_type(m.col_type[j])) x[j] = std::round(x[j]);
    if (x[j] < m.col_lb[j] - 1e-9 - rel * std::abs(m.col_lb[j])) return false;
    if (x[j] > m.col_ub[j] + 1e-9 + rel * std::abs(m.col_ub[j])) return false;
  }
  std::vector<double> mag(static_cast<size_t>(m.num_rows()), 0.0);
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) mag[m.A.index[p]] += std::abs(m.A.value[p] * x[j]);
  }
  const std::vector<double> act = m.row_activity(x);
  for (Index i = 0; i < m.num_rows(); ++i) {
    if (std::max(m.row_lb[i] - act[i], act[i] - m.row_ub[i]) > 1e-9 + rel * mag[i]) return false;
  }
  return true;
}

// The largest violation of a presolved point x of m beyond its allowance (<= 0: within it): rows 5e-10 of their
// magnitude sum |a_ij x_j| and bounds 1e-10 of the model's largest finite bound, beyond the absolute 1e-6.
double excess_violation(const Model& m, const std::vector<double>& x) {
  double big = 0.0;
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (is_finite(m.col_lb[j])) big = std::max(big, std::abs(m.col_lb[j]));
    if (is_finite(m.col_ub[j])) big = std::max(big, std::abs(m.col_ub[j]));
  }
  const Model::Violation v = m.violation(x);
  std::vector<double> mag(static_cast<size_t>(m.num_rows()), 0.0);
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) mag[m.A.index[p]] += std::abs(m.A.value[p] * x[j]);
  }
  const std::vector<double> act = m.row_activity(x);
  double e = std::max({v.integrality, v.logical, v.bound - 1e-10 * big}) - 1e-6;
  for (Index i = 0; i < m.num_rows(); ++i) {
    e = std::max(e, std::max(m.row_lb[i] - act[i], act[i] - m.row_ub[i]) - 5e-10 * mag[i] - 1e-6);
  }
  return e;
}

// The objective of an exact point at r's integer values: r's own if r's point is exact, else that of the continuous
// columns re-solved with the integer columns fixed at r's rounded values, if that point is exact (r's point was off
// by the tolerances where they did not matter, an LP vertex's 1e-7 on an integer), else that of the same re-solve
// with every inequality's sides and every continuous column's bounds moved inward by 2e-6 where they leave room, if
// that point is exact in m: an LP point is feasible to its tolerance, and the tightened model's tolerance lands
// inside m's. That objective may be worse than r's (min) by the tightening's price: it only counts r's answer as
// better when r's exact point is better. False when there is none: r's integer values hold only by the tolerances.
// point (if given): the exact point found (r's own, or a re-solve's).
bool exact_objective(const Model& m, const SolveResult& r, double* obj, std::vector<double>* point = nullptr) {
  auto found = [&](const SolveResult& p) {
    *obj = p.objective;
    if (point) *point = p.x;
    return true;
  };
  if (exact_point(m, r)) return found(r);
  if (r.status != Status::Optimal || !r.has_solution) return false;
  Model fixed = m;
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (!is_integral_type(m.col_type[j])) continue;
    fixed.col_lb[j] = fixed.col_ub[j] = std::min(std::max(std::round(r.x[j]), m.col_lb[j]), m.col_ub[j]);
  }
  const SolveResult l = judge_lp(fixed, scaled_params());
  if (exact_point(fixed, l)) return found(l);
  const double t = 2e-6;
  Model tight = fixed;
  for (Index i = 0; i < m.num_rows(); ++i) {
    if (!(tight.row_ub[i] - tight.row_lb[i] > 2.0 * t)) continue;
    if (is_finite(tight.row_lb[i])) tight.row_lb[i] += t;
    if (is_finite(tight.row_ub[i])) tight.row_ub[i] -= t;
  }
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (is_integral_type(m.col_type[j]) || !(tight.col_ub[j] - tight.col_lb[j] > 2.0 * t)) continue;
    if (is_finite(tight.col_lb[j])) tight.col_lb[j] += t;
    if (is_finite(tight.col_ub[j])) tight.col_ub[j] -= t;
  }
  const SolveResult lt = judge_lp(tight, scaled_params());
  if (!exact_point(fixed, lt)) return false;
  return found(lt);
}

// The judge of the scaled tests (MILP_FUZZ_SCALED_JUDGE): 0, the default, T-0152's (see t152_certify); 2 T-0140's
// (exact within 1e-13 of the magnitude, in the scaled model and in the reference: exact_objective, exact_in_ref); 1
// the one before T-0140 (in the scaled model only).
int fuzz_judge() {
  static const int v = [] { const char* e = std::getenv("MILP_FUZZ_SCALED_JUDGE"); return e ? std::atoi(e) : 0; }();
  return v;
}

// MILP_FUZZ_SCALED_JUDGE=1: the scaled model's answers are judged exact in the scaled model, as before T-0140.
bool fuzz_scaled_judge() { return fuzz_judge() == 1; }

// A point of s.m in s.ref's columns: x_j = (x'_j - shift_j) / scale_j.
std::vector<double> to_ref(const ScaledModel& s, const std::vector<double>& xs) {
  std::vector<double> x = xs;
  for (size_t j = 0; j < x.size(); ++j) x[j] = (xs[j] - s.col_shift[j]) / s.col_scale[j];
  return x;
}

// Whether a point xs of s.m, mapped back to s.ref, is exact there: exact_point's limits in s.ref's own magnitudes,
// plus what the transforms' rounding explains, 8 ulps of the transformed terms sum |a_ij| (|x'_j| + |shift_j|) /
// |scale_j| (x' itself, the mapping, and m's sides r_i + sum a_ij shift_j / scale_j are each rounded once). The
// scaled model's own 1e-13 of its magnitude is about 450 ulps: next to a shift of 8.9e7 it counted a miss of 1.26e-6
// in an O(1) row of the reference as rounding (scaled clique, seed 1077002, case 3640; T-0140).
bool exact_in_ref(const ScaledModel& s, const std::vector<double>& xs) {
  const Model& m = s.ref;
  const double rel = 1e-13, ulps = 8.0 * std::numeric_limits<double>::epsilon();
  std::vector<double> x = to_ref(s, xs), tm(static_cast<size_t>(m.num_cols()), 0.0);
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (s.col_scale[j] != 1.0 || s.col_shift[j] != 0.0) {
      tm[j] = (std::abs(xs[j]) + std::abs(s.col_shift[j])) / std::abs(s.col_scale[j]);
    }
    if (is_integral_type(m.col_type[j])) x[j] = std::round(x[j]);
    const double lim = 1e-9 + ulps * tm[j];
    if (x[j] < m.col_lb[j] - lim - rel * std::abs(m.col_lb[j])) return false;
    if (x[j] > m.col_ub[j] + lim + rel * std::abs(m.col_ub[j])) return false;
  }
  std::vector<double> mag(static_cast<size_t>(m.num_rows()), 0.0), tmag = mag;
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) {
      mag[m.A.index[p]] += std::abs(m.A.value[p] * x[j]);
      tmag[m.A.index[p]] += std::abs(m.A.value[p]) * tm[j];
    }
  }
  const std::vector<double> act = m.row_activity(x);
  for (Index i = 0; i < m.num_rows(); ++i) {
    if (std::max(m.row_lb[i] - act[i], act[i] - m.row_ub[i]) > 1e-9 + rel * mag[i] + ulps * tmag[i]) return false;
  }
  return true;
}

// T-0152's judge (the default; MILP_FUZZ_SCALED_JUDGE=2 is T-0140's; see the scaled tests' overview). At the scaled
// models' magnitudes (rows of 1e6 to 1e9, terms up to 2e9) a row's rounding and the 1e-6 feasibility tolerance are of
// one size: an ulp of 2e9 is 2.4e-7. T-0140's test (1e-9 + 1e-13 of the magnitude, ~800 ulps) took points that use
// the tolerances (1e-7 to 1e-4 at those magnitudes) as exact, and failed the arm that returned the exact optimum
// against them. A residual test of the double point alone cannot tell an exact vertex (some ulps off) from a
// tolerance point (T-0146's scratch with 1e-9 + ulps passed lift_round 1430001 #1683's -21.7 against an exact -29.74).
// So exactness is that of a real point: a point is exact when its rows hold on sums that are nearly exact (products
// split by fma, Neumaier's sum), or when continuous columns moved by real amounts close them exactly (judge_point).
// A right answer computed in double may be worse than the exact optimum by what one rounding of its activities is
// worth (T-0153: on a row of activity 4e8 one ulp is 6e-8, worth 1e-5 to 1e-4 relative through a dual of 1e3 to
// 1e4): the floor, rep_floor. An exact objective v proves another answer wrong only when that answer is worse than v
// by more than the comparison's slack plus v's floor; an answer is beyond the band when it is better than the TOL
// 1e-6 LP at its integer values by more than that (t152_band).
// MILP_FUZZ_JUDGE_ULPS=K: K ulps of a row's continuous terms (and of a continuous bound) on top of the summation's
// error (default 0).
double judge_ulps() {
  static const double k = [] { const char* e = std::getenv("MILP_FUZZ_JUDGE_ULPS"); return e ? std::atof(e) : 0.0; }();
  return k;
}

// MILP_FUZZ_JUDGE_TRACE=1: on stderr, each comparison of T-0152's judge that is not close ("JUDGE ..."), the LPs and
// points behind its certificates ("JUDGE-LP", "JUDGE-POINT"), and each presolve arm's violations ("JUDGE-ARM").
bool judge_trace() {
  static const bool on = [] { const char* v = std::getenv("MILP_FUZZ_JUDGE_TRACE"); return v && std::atoi(v) != 0; }();
  return on;
}

// Each row's activity at x as an unevaluated sum s_i + c_i (products split by fma, Neumaier's summation: within about
// an ulp of the residual plus n eps^2 of the terms), and the magnitude of its continuous columns' terms,
// sum_j |a_ij x_j| over the continuous j. With the integer columns at integers, the integer terms are exact: their
// part of a row's residual is the model's, not rounding (covering 1430003 #1773: the 88 of the no-presolve arm misses
// an integer row of the scaled model by 0.2 ulps of its magnitude; exact optimum 85, and 88 at 1e-6).
struct RowSums {
  std::vector<double> s, c, mag, all, sum_err;  // all: every term's magnitude; sum_err: the summation's error bound
};

RowSums row_sums(const Model& m, const std::vector<double>& x) {
  const size_t n = static_cast<size_t>(m.num_rows());
  const std::vector<double> zero(n, 0.0);
  RowSums r{zero, zero, zero, zero, zero};
  std::vector<int> terms(n, 0);
  auto add = [&r](size_t i, double v) {
    const double t = r.s[i] + v;
    r.c[i] += std::abs(r.s[i]) >= std::abs(v) ? (r.s[i] - t) + v : (v - t) + r.s[i];
    r.s[i] = t;
  };
  for (Index j = 0; j < m.num_cols(); ++j) {
    const bool integral = is_integral_type(m.col_type[j]);
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) {
      const size_t i = static_cast<size_t>(m.A.index[p]);
      const double a = m.A.value[p], pr = a * x[j];
      add(i, pr);
      add(i, std::fma(a, x[j], -pr));
      if (!integral) r.mag[i] += std::abs(pr);
      r.all[i] += std::abs(pr);
      ++terms[i];
    }
  }
  const double eps = std::numeric_limits<double>::epsilon();
  for (size_t i = 0; i < n; ++i) r.sum_err[i] = 4.0 * (2 * terms[i] + 2) * eps * eps * r.all[i];
  return r;
}

// The rounding a row of an exact point may show: K ulps of its continuous terms, and the summation's error.
double judge_row_allow(const RowSums& r, Index i) {
  const size_t k = static_cast<size_t>(i);
  return judge_ulps() * std::numeric_limits<double>::epsilon() * r.mag[k] + r.sum_err[k];
}

// How far row i's activity (row_sums) plus a move d is beyond one side (lower: below row_lb; > 0: beyond it).
double side_miss(const Model& m, const RowSums& r, Index i, bool lower, double d = 0.0) {
  const size_t k = static_cast<size_t>(i);
  const double b = lower ? m.row_lb[i] : m.row_ub[i];
  if (!is_finite(b)) return -kInf;
  const double s = r.s[k], t = s - b;
  const double e = std::abs(s) >= std::abs(b) ? (s - t) - b : (-b - t) + s;  // s - b = t + e exactly
  const double res = t + (e + r.c[k] + d);
  return lower ? -res : res;
}

// The objective at x, summed as row_sums does.
double judge_objective(const Model& m, const std::vector<double>& x) {
  double s = m.obj_offset, c = 0.0;
  auto add = [&](double v) {
    const double t = s + v;
    c += std::abs(s) >= std::abs(v) ? (s - t) + v : (v - t) + s;
    s = t;
  };
  for (Index j = 0; j < m.num_cols(); ++j) {
    const double pr = m.obj[j] * x[j];
    add(pr);
    add(std::fma(m.obj[j], x[j], -pr));
  }
  return s + c;
}

// A point of m as T-0152's judge sees it, its integer columns rounded: whether a real point next to it is exactly
// feasible, and that point's objective. Rows are tested on their compensated sums (row_sums): beyond its sides by
// no more than judge_row_allow (with K = 0: the summation's error), a row holds. A row beyond them by more (an
// equality of continuous columns rarely holds in double) is repaired when it can be: one continuous column of it
// moves by the real amount that closes the miss exactly. The column is unused, has room for twice the move inside its
// bounds, and enters no row repaired before; an equality it enters that held becomes one to repair (substitution
// 1430002 #8150: r1's only free column also enters r0). Rows are repaired in a triangular order: each step the row
// with the fewest columns that may repair it, by the column entering the fewest rows still to repair. Every other row
// a moved column enters must keep its sides with all the moves (their sum tested with four times its rounding). The
// repaired point exists in the reals and is exactly feasible; its objective is the point's plus the moves' costs.
// Not exact: a column beyond its bounds, or a row no column repairs (blocked). worst: the largest miss over its
// allowance before repairs (for the trace).
struct JudgePoint {
  std::vector<double> x;
  RowSums rows;
  bool exact = false;
  double obj = 0.0, worst = 0.0;
  int repaired = 0;
  Index blocked = -1;  // not exact: the row no column repairs, or a moved row that misses (-2: a bound)
};

JudgePoint judge_point(const Model& m, const std::vector<double>& x_in) {
  const double eps = std::numeric_limits<double>::epsilon(), k = judge_ulps() * eps;
  const double tiny = std::numeric_limits<double>::min();
  const Index n = m.num_cols(), nr = m.num_rows();
  JudgePoint p;
  p.x = x_in;
  bool bounds = true;
  for (Index j = 0; j < n; ++j) {
    const bool integral = is_integral_type(m.col_type[j]);
    if (integral) p.x[j] = std::round(p.x[j]);
    if (is_finite(m.col_lb[j])) {
      const double allow = tiny + (integral ? 0.0 : k * std::abs(m.col_lb[j]));
      p.worst = std::max(p.worst, (m.col_lb[j] - p.x[j]) / allow);
      bounds = bounds && p.x[j] >= m.col_lb[j] - (allow - tiny);
    }
    if (is_finite(m.col_ub[j])) {
      const double allow = tiny + (integral ? 0.0 : k * std::abs(m.col_ub[j]));
      p.worst = std::max(p.worst, (p.x[j] - m.col_ub[j]) / allow);
      bounds = bounds && p.x[j] <= m.col_ub[j] + (allow - tiny);
    }
  }
  p.rows = row_sums(m, p.x);
  std::vector<double> need(static_cast<size_t>(nr), 0.0);  // the activity's move a row needs (> 0: up)
  std::vector<std::vector<std::pair<Index, double>>> rows(static_cast<size_t>(nr));
  for (Index j = 0; j < n; ++j) {
    for (Index q = m.A.begin(j); q < m.A.end(j); ++q) rows[m.A.index[q]].push_back({j, m.A.value[q]});
  }
  // 0: a row that holds, 1: to be repaired, 2: repaired (its side met exactly; no later move may enter it), 3: an
  // equality that holds (a move that enters it makes it one to be repaired)
  std::vector<char> state(static_cast<size_t>(nr), 0), used(static_cast<size_t>(n), 0);
  std::vector<Index> targets;
  for (Index i = 0; i < nr; ++i) {
    const double allow = judge_row_allow(p.rows, i), lo = side_miss(m, p.rows, i, true),
                 hi = side_miss(m, p.rows, i, false);
    p.worst = std::max(p.worst, std::max(lo, hi) / (tiny + allow));
    if (std::max(lo, hi) <= allow) {
      if (m.row_lb[i] == m.row_ub[i]) state[i] = 3, need[i] = lo;
      continue;
    }
    need[i] = lo > allow ? lo : -hi;
    state[i] = 1;
    targets.push_back(i);
  }
  p.obj = judge_objective(m, p.x);
  if (!bounds) return p.blocked = -2, p;
  std::vector<double> moved(static_cast<size_t>(nr), 0.0), moved_mag = moved;  // the moves so far, per row
  // Whether continuous column j (coefficient a in row i) may repair row i: unused, room for twice its move, and no
  // entry in a repaired row. *hits: the rows besides i it enters that are (or become) to be repaired.
  auto may = [&](Index i, Index j, double a, int* hits) {
    if (is_integral_type(m.col_type[j]) || used[j] || a == 0.0) return false;
    const double d = (need[i] - moved[i]) / a;
    if (d < 0 ? !(p.x[j] - m.col_lb[j] >= -2.0 * d) : !(m.col_ub[j] - p.x[j] >= 2.0 * d)) return false;
    *hits = 0;
    for (Index q = m.A.begin(j); q < m.A.end(j); ++q) {
      const Index r = m.A.index[q];
      if (r == i) continue;
      if (state[r] == 2) return false;
      *hits += state[r] == 1 || state[r] == 3;
    }
    return true;
  };
  // Each step repairs the row with the fewest columns that may repair it, by the one of them entering the fewest
  // rows to be repaired (then the move that costs least objective, then the largest coefficient): an equality whose
  // only free column enters another equality goes first, the other one is repaired by its own column after it. The
  // cost: a move of a column with a cost 1e3 times its row's coefficient makes the certificate worse than the exact
  // optimum by 2.8e-6 where another column costs nothing (tight_row 1430002 #6587).
  const double sign = m.sense == ObjSense::Minimize ? 1.0 : -1.0;
  for (;;) {
    Index bi = -1, bj = -1;
    double ba = 0.0;
    size_t bcount = 0;
    for (Index i : targets) {
      if (state[i] != 1) continue;
      size_t count = 0;
      Index cj = -1;
      double ca = 0.0, ccost = 0.0;
      int chits = 0;
      for (const auto& [j, a] : rows[i]) {
        int hits = 0;
        if (!may(i, j, a, &hits)) continue;
        ++count;
        const double cost = sign * m.obj[j] * ((need[i] - moved[i]) / a);
        if (cj < 0 || hits < chits ||
            (hits == chits && (cost < ccost || (cost == ccost && std::abs(a) > std::abs(ca))))) {
          cj = j, ca = a, chits = hits, ccost = cost;
        }
      }
      if (count == 0) return p.blocked = i, p;  // a row no column repairs
      if (bi < 0 || count < bcount) bi = i, bj = cj, ba = ca, bcount = count;
    }
    if (bi < 0) break;
    const double d = (need[bi] - moved[bi]) / ba;
    state[bi] = 2;
    used[bj] = 1;
    ++p.repaired;
    p.obj += m.obj[bj] * d;
    for (Index q = m.A.begin(bj); q < m.A.end(bj); ++q) {
      const Index r = m.A.index[q];
      if (r == bi) continue;
      moved[r] += m.A.value[q] * d;
      moved_mag[r] += std::abs(m.A.value[q] * d);
      if (state[r] == 3) state[r] = 1, targets.push_back(r);
    }
  }
  for (Index i = 0; i < nr; ++i) {
    if (moved_mag[i] == 0.0 || state[i] == 2) continue;
    const double margin = judge_row_allow(p.rows, i) - 4.0 * eps * moved_mag[i];
    if (side_miss(m, p.rows, i, true, moved[i]) > margin || side_miss(m, p.rows, i, false, moved[i]) > margin) {
      return p.blocked = i, p;
    }
  }
  p.exact = true;
  return p;
}

// The LP of m at x's integer values: the integer columns fixed at x's rounded values, clamped into their bounds, and
// made continuous (an LP, with duals). False when a rounded value had to be clamped.
bool fixed_lp(const Model& m, const std::vector<double>& x, Model* fixed) {
  *fixed = m;
  bool inside = true;
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (!is_integral_type(m.col_type[j])) continue;
    const double v = std::round(x[j]), c = std::min(std::max(v, m.col_lb[j]), m.col_ub[j]);
    inside = inside && v == c;
    fixed->col_lb[j] = fixed->col_ub[j] = c;
    fixed->col_type[j] = VarType::Continuous;
  }
  return inside;
}

// An LP of T-0152's judge, solved as the scaled tests solve (with duals if asked); on a numerical error once more with
// presolve (an LP at the integer values of timewindow 1430002 #5708 ends in one without). In the judge's own process
// (judge_process.hpp): the MILP_* switches a run tests must not change the judge (T-0464).
SolveResult solve_judge_lp(const Model& m, bool duals = false) {
  SolverParams params = scaled_params();
  params.duals = duals ? 1 : 0;
  SolveResult r = judge_lp(m, params);
  if (r.status != Status::NumericalError) return r;
  params.presolve = true;
  return judge_lp(m, params);
}

SolveResult solve_with_duals(const Model& m) { return solve_judge_lp(m, true); }

bool lp_optimum(const SolveResult& l) { return l.status == Status::Optimal && l.has_solution; }

// T-0153's representation floor at a point p of m, with the duals y, d of an LP l of m at p's integer values: what one
// rounding of each activity of a point computed in double is worth, sum_i |y_i| (allow_i + 2 eps sum_j |a_ij x_j|) over
// the rows and sum_j |d_j| (K + 2) eps |x_j| over the continuous columns.
// Without duals (the solver drops them when their basis's objective misses the solution's by 1e-6 relative, as the
// rounding of terms of 1e9 does): the gain of the LP lp (of m, at some integer values) with every row's sides and every
// continuous column's bounds moved outward by those amounts, at the point of its optimum l.
double rep_floor(const Model& m, const SolveResult& l, const JudgePoint& p, const Model* lp = nullptr) {
  const double eps = std::numeric_limits<double>::epsilon(), k = judge_ulps() * eps;
  auto row_move = [&](Index i) {
    return judge_row_allow(p.rows, i) + 2.0 * eps * p.rows.all[static_cast<size_t>(i)];
  };
  auto col_move = [&](Index j) { return (k + 2.0 * eps) * std::abs(p.x[j]); };
  if (!l.has_duals) {
    if (!lp) return 0.0;
    Model wide = *lp;
    for (Index i = 0; i < m.num_rows(); ++i) {
      if (is_finite(wide.row_lb[i])) wide.row_lb[i] -= row_move(i);
      if (is_finite(wide.row_ub[i])) wide.row_ub[i] += row_move(i);
    }
    for (Index j = 0; j < m.num_cols(); ++j) {
      if (is_integral_type(m.col_type[j])) continue;
      if (is_finite(wide.col_lb[j])) wide.col_lb[j] -= col_move(j);
      if (is_finite(wide.col_ub[j])) wide.col_ub[j] += col_move(j);
    }
    const SolveResult w = solve_judge_lp(wide);
    if (!(w.status == Status::Optimal && w.has_solution)) return 0.0;
    return std::max(0.0, m.sense == ObjSense::Minimize ? l.objective - w.objective : w.objective - l.objective);
  }
  double f = 0.0;
  for (Index i = 0; i < m.num_rows(); ++i) f += std::abs(l.row_dual[i]) * row_move(i);
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (!is_integral_type(m.col_type[j])) f += std::abs(l.reduced_cost[j]) * col_move(j);
  }
  return f;
}

// T-0152's certificate: an exactly feasible point of m (judge_point) at an answer's integer values, its objective and
// its floor (rep_floor), and which point it was.
struct Certificate {
  bool found = false;
  double obj = 0.0, floor = 0.0;
  const char* how = "none";
  double worst = -1.0;  // judge_point's ratio for the answer's own point (the trace)
};

// The best exact point at x's integer values (rounded, clamped into their bounds) among x itself, the vertex of the LP
// at those values (fixed_lp), and, when neither is exact, the vertices of that LP with the sides of every row with a
// continuous column moved inward by 4 and by 64 ulps of its magnitude sum_j |a_ij x_j|, then by 2e-6 with every
// continuous column's bounds (where they leave room): a vertex computed in double misses its rows by some ulps, and
// the tightened LP's lands inside them (a row of fixed integers alone is left as it is: tightened, it makes the LP
// infeasible, random 1430003 #11451). Its floor is rep_floor with the fixed LP's duals (without them, its widened
// LP). False when none of them is exact, or the fixed LP has no optimum.
bool t152_certify(const Model& m, const std::vector<double>& x, Certificate* c) {
  Model fixed;
  fixed_lp(m, x, &fixed);
  const SolveResult l = solve_with_duals(fixed);
  c->worst = judge_point(m, x).worst;
  if (judge_trace()) {
    std::fprintf(stderr, "JUDGE-LP fixed: %s, duals %d\n", to_string(l.status), l.has_duals ? 1 : 0);
  }
  if (!lp_optimum(l)) return false;
  const bool minimize = m.sense == ObjSense::Minimize;
  bool& found = c->found;
  auto take = [&](const std::vector<double>& point, const char* how) {
    const JudgePoint p = judge_point(m, point);
    if (judge_trace()) {
      const Index b = p.blocked;
      std::fprintf(stderr, "JUDGE-POINT %s: exact %d worst %.3g repaired %d blocked %d (miss %.3g of %.3g) obj %.12g\n",
                   how, p.exact ? 1 : 0, p.worst, p.repaired, static_cast<int>(b),
                   b >= 0 ? std::max(side_miss(m, p.rows, b, true), side_miss(m, p.rows, b, false)) : 0.0,
                   b >= 0 ? p.rows.all[static_cast<size_t>(b)] : 0.0, p.obj);
    }
    if (!p.exact || (found && (minimize ? p.obj >= c->obj : p.obj <= c->obj))) return;
    found = true;
    c->obj = p.obj;
    c->floor = rep_floor(m, l, p, &fixed);
    c->how = how;
  };
  take(x, "own");
  take(l.x, "fixed");
  if (found) return true;
  const double eps = std::numeric_limits<double>::epsilon();
  const RowSums at = row_sums(m, l.x);
  std::vector<char> free_row(static_cast<size_t>(m.num_rows()), 0);  // a row with a continuous column
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (is_integral_type(m.col_type[j])) continue;
    for (Index q = m.A.begin(j); q < m.A.end(j); ++q) free_row[m.A.index[q]] |= m.A.value[q] != 0.0;
  }
  for (const double ulps : {4.0, 64.0, 0.0}) {
    Model tight = fixed;
    for (Index i = 0; i < m.num_rows(); ++i) {
      const double t = ulps > 0.0 ? ulps * eps * at.all[static_cast<size_t>(i)] : 2e-6;
      if (!free_row[i] || !(tight.row_ub[i] - tight.row_lb[i] > 2.0 * t)) continue;
      if (is_finite(tight.row_lb[i])) tight.row_lb[i] += t;
      if (is_finite(tight.row_ub[i])) tight.row_ub[i] -= t;
    }
    for (Index j = 0; j < m.num_cols() && ulps == 0.0; ++j) {
      if (is_integral_type(m.col_type[j]) || !(tight.col_ub[j] - tight.col_lb[j] > 4e-6)) continue;
      if (is_finite(tight.col_lb[j])) tight.col_lb[j] += 2e-6;
      if (is_finite(tight.col_ub[j])) tight.col_ub[j] -= 2e-6;
    }
    const SolveResult lt = solve_judge_lp(tight);
    if (lp_optimum(lt)) take(lt.x, ulps == 4.0 ? "tight4" : ulps == 64.0 ? "tight64" : "tight");
    if (found) return true;
  }
  return false;
}

bool infeasible_status(Status s) { return s == Status::Infeasible || s == Status::InfeasibleOrUnbounded; }

// lp with the bounds that its rows, and an objective no worse than cutoff, imply for the columns without one, outward
// by 1e-9 of the magnitudes that give them (the rounding here and in lp's moved sides is some 1e-16 of them). For
// band_bound: the duals of an LP are exact to the solver's tolerance only, and a reduced cost of 1e-17 on an infinite
// side would leave no bound (scaled slack 6760099 #733: a column of cost 97.8 that no row bounds above).
Model with_implied_bounds(Model lp, double cutoff) {
  if (is_finite(cutoff)) {  // the objective as a last row
    const bool minimize = lp.sense == ObjSense::Minimize;
    const double margin = 1e-9 * (std::abs(cutoff) + std::abs(lp.obj_offset));
    const Index row = lp.num_rows();
    lp.row_lb.push_back(minimize ? -kInf : cutoff - lp.obj_offset - margin);
    lp.row_ub.push_back(minimize ? cutoff - lp.obj_offset + margin : kInf);
    SparseMatrix a;
    a.num_minor = row + 1;
    for (Index j = 0; j < lp.num_cols(); ++j) {
      std::vector<Index> index(lp.A.index.begin() + lp.A.begin(j), lp.A.index.begin() + lp.A.end(j));
      std::vector<double> value(lp.A.value.begin() + lp.A.begin(j), lp.A.value.begin() + lp.A.end(j));
      index.push_back(row);
      value.push_back(lp.obj[j]);
      a.append(index.data(), value.data(), static_cast<Index>(index.size()));
    }
    lp.A = std::move(a);
  }
  const size_t nr = static_cast<size_t>(lp.num_rows());
  for (int pass = 0; pass < 5; ++pass) {
    // Each row's smallest and largest activity: the finite terms' sum, the number of infinite ones, the magnitude.
    const std::vector<double> zero(nr, 0.0);
    std::vector<double> sum[2] = {zero, zero}, mag[2] = {zero, zero};
    std::vector<int> inf[2] = {std::vector<int>(nr, 0), std::vector<int>(nr, 0)};
    auto term = [&](Index j, double a, int up) { return a * ((a > 0.0) == (up == 1) ? lp.col_ub[j] : lp.col_lb[j]); };
    for (Index j = 0; j < lp.num_cols(); ++j) {
      for (Index p = lp.A.begin(j); p < lp.A.end(j); ++p) {
        if (lp.A.value[p] == 0.0) continue;
        const size_t i = static_cast<size_t>(lp.A.index[p]);
        for (int up = 0; up < 2; ++up) {
          const double t = term(j, lp.A.value[p], up);
          if (is_finite(t)) sum[up][i] += t, mag[up][i] += std::abs(t);
          else ++inf[up][i];
        }
      }
    }
    bool changed = false;
    for (Index j = 0; j < lp.num_cols(); ++j) {
      double lo = lp.col_lb[j], hi = lp.col_ub[j];
      if (is_finite(lo) && is_finite(hi)) continue;
      for (Index p = lp.A.begin(j); p < lp.A.end(j); ++p) {
        const double a = lp.A.value[p];
        if (a == 0.0) continue;
        const Index i = lp.A.index[p];
        const size_t k = static_cast<size_t>(i);
        for (int up = 0; up < 2; ++up) {  // up: the row's upper side against the others' smallest activity
          const double side = up ? lp.row_ub[i] : lp.row_lb[i], own = term(j, a, 1 - up);
          const int others = 1 - up;  // sum[0]: the smallest activity
          if (!is_finite(side) || inf[others][k] != (is_finite(own) ? 0 : 1)) continue;
          const double rest = sum[others][k] - (is_finite(own) ? own : 0.0);
          const double margin = 1e-9 * (std::abs(side) + mag[others][k]);
          const double v = (side - rest + (up ? margin : -margin)) / a;
          if ((a > 0.0) == (up == 1)) hi = std::min(hi, v);
          else lo = std::max(lo, v);
        }
      }
      if (!is_finite(lp.col_lb[j]) && is_finite(lo)) lp.col_lb[j] = lo, changed = true;
      if (!is_finite(lp.col_ub[j]) && is_finite(hi)) lp.col_ub[j] = hi, changed = true;
    }
    if (!changed) break;
  }
  return lp;
}

// A bound that no point of the band's LP with an objective no worse than cutoff beats (T-0676), so that an answer
// better than both the cutoff and the bound is better than every point of that LP: relaxed is m with its integer
// columns fixed (and its sides moved), l its LP's answer with duals y. With d = c - A^T y, whatever y is, the objective at a point is
// offset + sum_i y_i (Ax)_i + sum_j d_j x_j, so it is no better than with every activity and column at the side its
// multiplier prefers. The sides are m's with tol added exactly (relaxed's are rounded), and d and the sum are
// error-free. A multiplier that prefers an infinite row side counts as 0; a column's that does takes the bound the rows
// and the cutoff imply (with_implied_bounds), and without one leaves no bound.
// -kInf (maximization: kInf): none, or no duals.
// tol: how far the sides are moved (0: no band, the bound of m itself at those integers; tolerance_worth).
double band_bound(const Model& m, const Model& relaxed, const SolveResult& l, bool move_bounds, double cutoff,
                  double tol = 1e-6) {
  using milp_test::ExactSum;
  const bool minimize = m.sense == ObjSense::Minimize;
  const double none = minimize ? -kInf : kInf;
  if (!l.has_duals) return none;
  ExactSum total;
  total.add(m.obj_offset);
  std::vector<double> y = l.row_dual;
  for (Index i = 0; i < m.num_rows(); ++i) {
    double& yi = y[static_cast<size_t>(i)];
    const bool lower = (yi > 0.0) == minimize;
    const double side = lower ? m.row_lb[i] : m.row_ub[i];
    if (!is_finite(side)) yi = 0.0;
    if (yi == 0.0) continue;
    total.add(yi, side);
    total.add(yi, lower ? -tol : tol);
  }
  Model implied;  // made for the first column that needs it
  for (Index j = 0; j < m.num_cols(); ++j) {
    ExactSum d;
    d.add(m.obj[j]);
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) d.add(-m.A.value[p], y[static_cast<size_t>(m.A.index[p])]);
    if (d.sign() == 0) continue;
    const bool lower = (d.sign() > 0) == minimize, fixed = is_integral_type(m.col_type[j]);
    double side = fixed ? relaxed.col_lb[j] : lower ? m.col_lb[j] : m.col_ub[j];
    const bool given = is_finite(side);
    if (!given) {
      if (implied.num_cols() == 0) implied = with_implied_bounds(relaxed, cutoff);
      side = lower ? implied.col_lb[j] : implied.col_ub[j];
      if (!is_finite(side)) return none;
    }
    total.add(d, side);
    if (!fixed && given && move_bounds) total.add(d, lower ? -tol : tol);
  }
  return total.value();
}

// The LP lp in the columns x - at. Its duals are lp's, and next to lp's optimum its terms are small: the solver drops an
// LP's duals when their basis's objective misses the solution's, as terms of 1e7 make it (#1721's band LP, T-0674).
// The sides are rounded, which band_bound does not mind: it holds for any duals.
Model shifted_lp(const Model& lp, const std::vector<double>& at) {
  Model s = lp;
  s.obj_offset = 0.0;
  std::vector<milp_test::ExactSum> act(static_cast<size_t>(lp.num_rows()));
  for (Index j = 0; j < lp.num_cols(); ++j) {
    s.col_lb[j] -= at[j];
    s.col_ub[j] -= at[j];
    for (Index p = lp.A.begin(j); p < lp.A.end(j); ++p) act[static_cast<size_t>(lp.A.index[p])].add(-lp.A.value[p], at[j]);
  }
  for (Index i = 0; i < lp.num_rows(); ++i) {
    for (double* side : {&s.row_lb[i], &s.row_ub[i]}) {
      if (!is_finite(*side)) continue;
      milp_test::ExactSum v = act[static_cast<size_t>(i)];
      v.add(*side);
      *side = v.value();
    }
  }
  return s;
}

// T-0152's band check of an answer of m with point x and objective obj: the LP at x's integer values (fixed_lp) with
// every row's sides and every continuous column's bounds moved outward by 1e-6, the integers exact: the solver's
// tolerance covers rows and bounds (T-0498; before it, the rows alone). The answer is beyond the band when a rounded
// integer value is beyond its bounds, a row of fixed columns misses a side by more than 1e-6 (below), that LP is
// infeasible, or obj is better than its optimum by more than slack plus the optimum's floor (rep_floor): the
// answer's point needs more than the solver's tolerances.
// A row whose columns are all fixed at those values (the integer columns; of the continuous ones with equal bounds
// only those so large that a move of 1e-6 is lost on them) has one activity in that LP, summed exactly enough by
// row_sums; the solver's LP may still call the LP optimal on a point within its own tolerances (main 1512932,
// near_parallel 1430001 #1306: a row of 2.85e9 missed by 3.2e-5 at the presolve arm's integers, whose -178.87 beats
// the exact optimum -175.87 at TOL 1e-6 by three integer units).
// So does it on rows of continuous columns and on bounds: its optimum counts only at a point that holds the relaxed
// rows exactly (the LP's point moved inside the moved bounds, then judge_point in that LP: compensated sums, repairs),
// else the answer is not shown inside (main, lift_round 1430003 #10793: the LP reaches -63.18 only beyond its bounds
// and rows; the exact optima of the doubles at TOL 0, 1e-6 and 1e-5 are all -55.68). That fails a better presolve
// answer as beyond does (with T-0140's judge), but proves no answer without presolve wrong.
// 1: beyond by its objective, 3: beyond because its integers have no point in the band at all (T-0678: the first three
// causes; point_at_rounding tells the two kinds of it apart), 2: not shown inside (no exact point at the LP's optimum),
// 0: inside, -1: not known (the LP has no answer). band: the LP's optimum (inside: the exact point's).
// The exact point is no better than that LP's optimum, and a repair moves it by what its columns cost: 73.3059140
// where the optimum is 73.3051747 (tight_row 6710002 #1721, T-0674). So an answer better than it is beyond the band
// only when it also beats, by as much, a bound no point of that LP beats (band_bound, from the LP's duals or from those
// of the LP shifted to its optimum); else it is not shown inside (T-0676), with that bound less the floor as band (what
// agreement152's inside_ref compares the answer with), or the LP's optimum when there is no bound.
template <class Slack>
int t152_band_lp(const Model& m, const std::vector<double>& x, double obj, const Slack& slack, bool move_bounds,
                 double* band) {
  Model relaxed;
  if (!fixed_lp(m, x, &relaxed)) return 3;
  std::vector<double> at = x;
  std::vector<char> free_row(static_cast<size_t>(m.num_rows()), 0);
  for (Index j = 0; j < m.num_cols(); ++j) {
    if (is_integral_type(m.col_type[j])) {
      at[j] = relaxed.col_lb[j];
      continue;
    }
    if (move_bounds && is_finite(relaxed.col_lb[j])) relaxed.col_lb[j] -= 1e-6;
    if (move_bounds && is_finite(relaxed.col_ub[j])) relaxed.col_ub[j] += 1e-6;
    if (relaxed.col_lb[j] == relaxed.col_ub[j]) {
      at[j] = relaxed.col_lb[j];
    } else {
      for (Index q = m.A.begin(j); q < m.A.end(j); ++q) free_row[m.A.index[q]] |= m.A.value[q] != 0.0;
    }
  }
  const RowSums fixed_rows = row_sums(m, at);
  for (Index i = 0; i < m.num_rows(); ++i) {
    const double allow = 1e-6 + judge_row_allow(fixed_rows, i);
    if (!free_row[i] && (side_miss(m, fixed_rows, i, true) > allow || side_miss(m, fixed_rows, i, false) > allow)) {
      return 3;
    }
  }
  for (Index i = 0; i < m.num_rows(); ++i) {
    if (is_finite(relaxed.row_lb[i])) relaxed.row_lb[i] -= 1e-6;
    if (is_finite(relaxed.row_ub[i])) relaxed.row_ub[i] += 1e-6;
  }
  const SolveResult l = solve_with_duals(relaxed);
  if (infeasible_status(l.status)) return 3;
  if (!lp_optimum(l)) return -1;
  *band = l.objective;
  std::vector<double> lx = l.x;  // inside the bounds (the LP's own tolerance takes them too); the rows say the rest
  for (Index j = 0; j < relaxed.num_cols(); ++j) lx[j] = std::min(std::max(lx[j], relaxed.col_lb[j]), relaxed.col_ub[j]);
  const JudgePoint at_band = judge_point(relaxed, lx);
  if (judge_trace()) {
    std::fprintf(stderr, "JUDGE-BAND lp %.12g: exact %d worst %.3g repaired %d blocked %lld obj %.12g\n", l.objective,
                 at_band.exact, at_band.worst, at_band.repaired, static_cast<long long>(at_band.blocked), at_band.obj);
  }
  if (!at_band.exact) return 2;
  *band = at_band.obj;
  const double sign = m.sense == ObjSense::Minimize ? 1.0 : -1.0;
  const double gain = sign * (at_band.obj - obj);
  const double floor = rep_floor(m, l, judge_point(m, l.x), &relaxed);
  if (gain <= slack(obj, at_band.obj) + floor) return 0;
  // The answer is better than the exact point, so a point of the LP as good as the answer is within this cutoff.
  const double cutoff = at_band.obj;
  double bound = band_bound(m, relaxed, l, move_bounds, cutoff);
  auto beats = [&] { return is_finite(bound) && sign * (bound - obj) > slack(obj, bound) + floor; };
  const double first = bound;
  if (!beats()) {
    const SolveResult shifted = solve_with_duals(shifted_lp(relaxed, lx));
    const double at_optimum = band_bound(m, relaxed, shifted, move_bounds, cutoff);
    if (sign * at_optimum > sign * bound) bound = at_optimum;
  }
  if (judge_trace()) std::fprintf(stderr, "JUDGE-BAND bound %.12g (the LP's own duals: %.12g)\n", bound, first);
  if (beats()) return 1;
  *band = is_finite(bound) ? bound - sign * floor : l.objective;
  return 2;
}

// Whether an answer's own point, its integer columns rounded, is a point of the 1e-6 band's model, and its objective
// there is the claimed one (no worse by more than slack): the answer is then no better than the band's optimum
// (T-0676). The integers are inside their bounds, every row and every continuous column's bound holds within 1e-6.
// The sums are error-free (milp_test::ExactSum) and nothing is allowed for rounding, unless rounding is set: then a row
// may miss by 4 ulps of its largest term more than 1e-6 if the solver's own test of it passes, its terms summed in
// doubles in the order of the columns (fused, as the solver's are on arm64), as the residue's classes read a feasible
// point (T-0448), and the integers are within 1e-6 of the rounded ones.
template <class Slack>
bool own_point_in_band(const Model& m, std::vector<double> x, double obj, const Slack& slack, bool rounding = false) {
  using milp_test::ExactSum;
  // Whether sign (v - side) >= -tol.
  auto holds = [](const ExactSum& v, double side, double sign, double tol) {
    if (!is_finite(side)) return true;
    ExactSum room;
    room.add(v, sign);
    room.add(-sign * side);
    room.add(tol);
    return room.sign() >= 0;
  };
  std::vector<ExactSum> act(static_cast<size_t>(m.num_rows()));
  std::vector<double> sum(act.size(), 0.0), largest = sum;  // in doubles, and the largest term (rounding)
  ExactSum own;
  own.add(m.obj_offset);
  for (Index j = 0; j < m.num_cols(); ++j) {
    const bool integral = is_integral_type(m.col_type[j]);
    if (!is_finite(x[j])) return false;
    if (integral) {
      const double v = std::round(x[j]);
      if (rounding && std::abs(x[j] - v) > 1e-6) return false;
      x[j] = v;
    }
    const double tol = integral ? 0.0 : 1e-6;
    ExactSum v;
    v.add(x[j]);
    if (!holds(v, m.col_lb[j], 1.0, tol) || !holds(v, m.col_ub[j], -1.0, tol)) return false;
    for (Index p = m.A.begin(j); p < m.A.end(j); ++p) {
      const size_t i = static_cast<size_t>(m.A.index[p]);
      act[i].add(m.A.value[p], x[j]);
      sum[i] = std::fma(m.A.value[p], x[j], sum[i]);
      largest[i] = std::max(largest[i], std::abs(m.A.value[p] * x[j]));
    }
    own.add(m.obj[j], x[j]);
  }
  for (Index i = 0; i < m.num_rows(); ++i) {
    const size_t k = static_cast<size_t>(i);
    const ExactSum& a = act[k];
    if (holds(a, m.row_lb[i], 1.0, 1e-6) && holds(a, m.row_ub[i], -1.0, 1e-6)) continue;
    if (!rounding || !(std::max(m.row_lb[i] - sum[k], sum[k] - m.row_ub[i]) <= 1e-6)) return false;
    const double tol = 1e-6 + 4.0 * (std::nextafter(largest[k], kInf) - largest[k]);
    if (!holds(a, m.row_lb[i], 1.0, tol) || !holds(a, m.row_ub[i], -1.0, tol)) return false;
  }
  const double v = own.value();
  const bool claimed = (m.sense == ObjSense::Minimize ? v - obj : obj - v) <= slack(obj, v);
  if (judge_trace()) {
    std::fprintf(stderr, "JUDGE-BAND own point inside%s: obj %.17g, claimed %.17g\n",
                 rounding ? " but for the rounding of its rows" : "", v, obj);
  }
  return claimed;
}

// Whether an answer whose integers have no point in the band (t152_band: 3) is still one the solver's own test takes,
// by the rounding of its rows alone (T-0678). Nothing tells then whether the answer is right: near_parallel 6720002
// #11117 claims the band's optimum, but its integers, which are 1e6 to 1e9 large, miss an equation of terms of 2.6e12 by
// 4.5e-5, less than an ulp of them. Not so #3132 of seed 6720001, whose rounded integers miss a row by 0.161 where 4
// ulps are 0.0625: beyond the band.
template <class Slack>
bool point_at_rounding(const Model& m, const std::vector<double>& x, double obj, const Slack& slack) {
  return own_point_in_band(m, x, obj, slack, true);
}

// The band check with rows and bounds moved. An answer whose own point is in the band is inside, whatever the LPs say
// (own_point_in_band, T-0676). An answer the first LP does not find inside is tried with the rows alone moved: a
// point of that LP is a point of the wider one too, whose own vertex may miss being exact.
template <class Slack>
int t152_band(const Model& m, const std::vector<double>& x, double obj, const Slack& slack, double* band) {
  if (own_point_in_band(m, x, obj, slack)) {
    *band = obj;
    return 0;
  }
  const int wide = t152_band_lp(m, x, obj, slack, true, band);
  if (wide <= 0) return wide;
  double rows_band = 0.0;
  if (t152_band_lp(m, x, obj, slack, false, &rows_band) != 0) return wide;
  *band = rows_band;
  return 0;
}

// Whether a better answer of a standard test owes its gain over the worse one to the feasibility tolerance, however
// large the gain (tolerance_level, T-0678). Both must hold:
// - its own point is in the 1e-6 band (own_point_in_band), so the band's optimum at its integers is no worse than it;
// - without the band, no point at its integers is better than the worse answer by more than the comparison's slack (a
//   bound from the duals of the LP there, as band_bound's with nothing moved). So what 1e-6 is worth at these integers
//   covers the gain. Without this, an optimum that presolve lost would pass too: its point is in the band as well.
// No proof, no excuse: integers that have no point without the band, an LP without an answer or without duals.
bool tolerance_worth(const Model& m, const SolveResult& better, const SolveResult& worse) {
  auto slack = [](double u, double v) { return 2e-6 * std::max({1.0, std::abs(u), std::abs(v)}); };
  if (!own_point_in_band(m, better.x, better.objective, slack)) return false;
  Model fixed;
  if (!fixed_lp(m, better.x, &fixed)) return false;
  const SolveResult l = solve_with_duals(fixed);
  if (!lp_optimum(l)) return false;
  const double sign = m.sense == ObjSense::Minimize ? 1.0 : -1.0;
  auto covers = [&](const SolveResult& duals) {
    const double bound = band_bound(m, fixed, duals, false, worse.objective, 0.0);
    if (judge_trace()) {
      std::fprintf(stderr, "JUDGE-WORTH better %.12g worse %.12g: no better than %.12g without the tolerance\n",
                   better.objective, worse.objective, bound);
    }
    return is_finite(bound) && sign * (worse.objective - bound) <= slack(worse.objective, bound);
  };
  return covers(l) || covers(solve_with_duals(shifted_lp(fixed, l.x)));
}

// exact_objective for an answer y of the scaled model s.m: as in s.m, and only if the exact point found there (y's
// own or a re-solve's), mapped back, is exact in the reference s.ref as well. The 1e-13 of the scaled magnitude in
// exact_point is there for the rounding of terms that large, not for a miss of the model's own rows (T-0140). This
// only ever takes exactness away, so a verdict can only move from No to Tolerance: a judge that re-solves in s.ref
// instead (tried first) also found better completions than the reference's optimum, by its own tolerances, and
// failed 39 cases the old judge passed at T-0107's seeds.
bool scaled_exact_objective(const ScaledModel& s, const SolveResult& y, double* obj) {
  std::vector<double> point;
  if (!exact_objective(s.m, y, obj, &point)) return false;
  return fuzz_scaled_judge() || exact_in_ref(s, point);
}

// No: the answers differ (a presolve failure unless the other comparison agrees). Beyond (T-0152's judge): y is better
// than x beyond the band, and T-0140's judge fails it; as No. Wrong (T-0152's judge): x's certificate proves y wrong,
// a failure unless the other comparison is Yes. Better: x is proven wrong (not a presolve failure). Undecided (T-0678):
// the better answer would be Better or Beyond, but only because its integers have no point in the band, and its own
// point misses by no more than the rounding of its rows (point_at_rounding): neither a failure nor a pass.
enum class Agreement { No, Yes, Tolerance, Wrong, Better, Beyond, Undecided };

// The magnitude of m's objective at x: |offset| + sum |c_j x_j|. The scaled model's objective is a sum of terms that
// large (a column shifted by 1e9 with a cost 1e3), so the rounding of its data and of the sum moves it by some ulps
// of that, whatever its value.
double objective_magnitude(const Model& m, const std::vector<double>& x) {
  double s = std::abs(m.obj_offset);
  for (Index j = 0; j < m.num_cols(); ++j) s += std::abs(m.obj[j] * x[j]);
  return s;
}

// A point of s.ref in s.m's columns: x'_j = scale_j x_j + shift_j.
std::vector<double> to_scaled(const ScaledModel& s, const std::vector<double>& x) {
  std::vector<double> xs = x;
  for (size_t j = 0; j < xs.size(); ++j) xs[j] = s.col_scale[j] * x[j] + s.col_shift[j];
  return xs;
}

// rep_floor at x's own point with the duals of the LP at x's integer values (0 when that LP has none).
double floor_at(const Model& m, const std::vector<double>& x) {
  Model fixed;
  fixed_lp(m, x, &fixed);
  const SolveResult l = solve_with_duals(fixed);
  return lp_optimum(l) ? rep_floor(m, l, judge_point(m, x), &fixed) : 0.0;
}

// T-0152's agreement of y (B or C) with x (R, x_ref, or A), both judged in s.m, the model B, C and A solve (R's point
// mapped into it): see above.
Agreement agreement152(const ScaledModel& s, bool x_ref, const SolveResult& x, const SolveResult& y) {
  const Model& m = s.m;
  if (compatible(x.status, y.status) && x.status != Status::Optimal) return Agreement::Yes;
  const bool minimize = m.sense == ObjSense::Minimize;
  const bool xo = x.status == Status::Optimal && x.has_solution, yo = y.status == Status::Optimal && y.has_solution;
  const std::vector<double> xs = xo && x_ref ? to_scaled(s, x.x) : x.x;
  const double mag = 1e-13 * (yo ? objective_magnitude(m, y.x) : xo ? objective_magnitude(m, xs) : 0.0);
  auto slack = [mag](double u, double v) { return 2e-6 * std::max({1.0, std::abs(u), std::abs(v)}) + mag; };
  Certificate cert;
  double floor = 0.0, band = 0.0;
  int beyond = -2;  // t152_band's answer (-2: not run)
  const char* who = "";
  // The better answer p's certificate against the worse objective w: whether p's exact point is better than w
  // beyond the slack and the floors (p's and w's own).
  auto proves = [&](const std::vector<double>& p, const std::vector<double>* wx, double w) {
    if (!t152_certify(m, p, &cert)) return false;
    floor = std::max(cert.floor, wx ? floor_at(m, *wx) : 0.0);
    return (minimize ? cert.obj < w : cert.obj > w) && std::abs(cert.obj - w) > slack(cert.obj, w) + floor;
  };
  auto certified = [&] { return cert.found; };
  // Whether the certificate backs an answer's claim: its exact objective is not worse than the claim beyond the slack
  // and its floor. An answer it does not back gets the band check.
  auto backs = [&](double claim) {
    return cert.found && !((minimize ? cert.obj > claim : cert.obj < claim) &&
                           std::abs(cert.obj - claim) > slack(cert.obj, claim) + cert.floor);
  };
  // T-0140's verdict on the better answer y against the worse objective w: it fails y when y's exact objective
  // (scaled_exact_objective: within 1e-13 of the magnitudes, in s.m and in s.ref) is better than w beyond the slack.
  // A better y beyond the band is proven wrong only with it (see above: the band alone fails B's points that use
  // presolve's margins). t140: -1 not asked, 0 passes, 1 fails; v140 its exact objective.
  int t140 = -1;
  double v140 = 0.0;
  auto t140_fails = [&](double w) {
    t140 = scaled_exact_objective(s, y, &v140) && (minimize ? v140 < w : v140 > w) && std::abs(v140 - w) > slack(v140, w);
    return t140 == 1;
  };
  // Whether R's answer x is inside the 1e-6 band of s.ref, the model it was solved in, at its own point (T-0502): 1e-6
  // of a row or column scaled up there is less than 1e-6 here. Asked only of an x that s.m's band puts beyond, so it
  // only turns a Better into a Tolerance. in_ref, band_ref: t152_band's answer there (-2: not run).
  int in_ref = -2;
  double band_ref = 0.0;
  auto inside_ref = [&] {
    if (!x_ref) return false;
    const double mag_ref = 1e-13 * objective_magnitude(s.ref, x.x);
    auto slack_ref = [mag_ref](double u, double v) { return 2e-6 * std::max({1.0, std::abs(u), std::abs(v)}) + mag_ref; };
    in_ref = t152_band(s.ref, x.x, x.objective, slack_ref, &band_ref);
    // 2: the LP's vertex is not exact, which proves nothing against x while that LP's optimum is no worse than x.
    return in_ref == 0 || (in_ref == 2 && (minimize ? band_ref - x.objective : x.objective - band_ref) <=
                                              slack_ref(x.objective, band_ref));
  };
  // The better answer's band verdict in the model it was solved in, and whether the rounding of that model's rows
  // explains the miss: R's in s.ref (asked after inside_ref), A's and y's in s.m.
  auto undecided = [&](const SolveResult& p, bool ref) {
    if ((ref ? in_ref : beyond) != 3) return false;
    const Model& own = ref ? s.ref : m;
    const double mag_own = 1e-13 * objective_magnitude(own, p.x);
    return point_at_rounding(own, p.x, p.objective, [mag_own](double u, double v) {
      return 2e-6 * std::max({1.0, std::abs(u), std::abs(v)}) + mag_own;
    });
  };
  auto is_beyond = [](int band_verdict) { return band_verdict == 1 || band_verdict == 3; };
  Agreement verdict = Agreement::No;
  if (compatible(x.status, y.status)) {  // both optimal
    if (!xo || !yo) return Agreement::No;
    if (std::abs(x.objective - y.objective) <= slack(x.objective, y.objective)) return Agreement::Yes;
    if (minimize == (x.objective < y.objective)) {
      who = "x";
      if (proves(xs, &y.x, y.objective)) verdict = Agreement::Wrong;
      else if (!backs(x.objective) && is_beyond(beyond = t152_band(m, xs, x.objective, slack, &band)) && !inside_ref())
        verdict = undecided(x, x_ref) ? Agreement::Undecided : Agreement::Better;
      else verdict = Agreement::Tolerance;
    } else {
      who = "y";
      if (proves(y.x, &xs, x.objective)) verdict = Agreement::Better;
      else if (!backs(y.objective) && (beyond = t152_band(m, y.x, y.objective, slack, &band)) >= 1 &&
               t140_fails(x.objective)) verdict = undecided(y, false) ? Agreement::Undecided : Agreement::Beyond;
      else verdict = Agreement::Tolerance;
    }
  } else if (y.status == Status::Optimal && infeasible_status(x.status)) {
    who = "y";
    verdict = yo && t152_certify(m, y.x, &cert) ? Agreement::Better : Agreement::Tolerance;
  } else if (x.status == Status::Optimal && infeasible_status(y.status)) {
    who = "x";
    verdict = xo && t152_certify(m, xs, &cert) ? Agreement::Wrong : Agreement::Tolerance;
  }
  if (judge_trace()) {
    static const char* const names[] = {"No", "Yes", "Tolerance", "Wrong", "Better", "Beyond",
                                        "Undecided"};
    char xa[64], ya[64];
    std::fprintf(stderr,
                 "JUDGE %s %s vs arm %s: better %s, certificate %s (own %.3g) v %.12g floor %.3g slack %.3g band %d "
                 "%.12g ref band %d %.12g t140 %d %.12g -> %s\n",
                 x_ref ? "ref" : "scaled", answer(x, xa, sizeof xa), answer(y, ya, sizeof ya), who, cert.how, cert.worst,
                 certified() ? cert.obj : 0.0, floor, slack(x.objective, y.objective), beyond, band, in_ref,
                 band_ref, t140, v140, names[static_cast<int>(verdict)]);
  }
  return verdict;
}

// Whether answer y of the scaled model s.m (B or C; its point, if optimal, within the allowance) agrees with answer x
// of s.ref (R, x_ref) or of s.m (A): see above. x_tol: the optimum (R's, else A's) has no exact point. An answer of
// s.m is judged exact in s.ref (scaled_exact_objective). T-0152's judge: agreement152.
Agreement agreement(const ScaledModel& s, bool x_ref, const SolveResult& x, const SolveResult& y, bool x_tol) {
  if (fuzz_judge() == 0) return agreement152(s, x_ref, x, y);
  const Model& mx = x_ref ? s.ref : s.m;
  const Model& m = s.m;
  if (compatible(x.status, y.status)) {
    if (x.status != Status::Optimal) return Agreement::Yes;
    if (!x.has_solution || !y.has_solution) return Agreement::No;
    const double mag = 1e-13 * objective_magnitude(m, y.x);
    auto close = [mag](double u, double v) {
      return std::abs(u - v) <= 2e-6 * std::max({1.0, std::abs(u), std::abs(v)}) + mag;
    };
    if (close(x.objective, y.objective)) return Agreement::Yes;
    const bool x_better = (mx.sense == ObjSense::Minimize) == (x.objective < y.objective);
    double v;  // the better one's exact objective: still better, or the difference was the tolerances'
    const bool exact = x_better ? (x_ref ? exact_objective(s.ref, x, &v) : scaled_exact_objective(s, x, &v))
                                : scaled_exact_objective(s, y, &v);
    if (!exact) return Agreement::Tolerance;
    const double worse = x_better ? y.objective : x.objective;
    const bool better = (mx.sense == ObjSense::Minimize) == (v < worse);
    return better && !close(v, worse) ? Agreement::No : Agreement::Tolerance;
  }
  if (y.status == Status::Optimal && infeasible_status(x.status)) return Agreement::Tolerance;
  if (x.status == Status::Optimal && infeasible_status(y.status) && x_tol) return Agreement::Tolerance;
  return Agreement::No;
}

// A model with its nearly parallel pairs rewritten (T-0767). In a row a p - (a - d) q + ... of two wide integers (T-0757:
// near_parallel 6837001 #5615, a = 241845, d = 2^-26, p and q up to 2.7e8) the terms are 6.5e13, half an ulp of them is
// 0.004, and every solve of the model may take the same point that misses the row by as much. With q = s p + t (s = 1 or
// -1, t integer, q's bounds a row) p's coefficient is d, and the row's terms are of the size of its other columns'.
struct PairRewrite {
  struct Pair {
    Index p, q;
    double s;
  };
  Model m;  // the columns of the original, t in q's place; its rows, then one per pair for q's bounds
  std::vector<Pair> pairs;

  // A point of m in the original's columns, and one of the original in m's (the pairs' columns rounded).
  std::vector<double> back(std::vector<double> x) const {
    for (const Pair& k : pairs) x[k.p] = std::round(x[k.p]), x[k.q] = k.s * x[k.p] + std::round(x[k.q]);
    return x;
  }
  std::vector<double> there(std::vector<double> x) const {
    for (const Pair& k : pairs) x[k.p] = std::round(x[k.p]), x[k.q] = std::round(x[k.q]) - k.s * x[k.p];
    return x;
  }
};

// Rewrites each equation (its sides at most 1/1000 apart) with two wide integer columns (a finite range above 64) whose
// coefficients differ by at most 1/1000 of one but for the sign; each column is in one pair at most. False when there is
// none: also a pair whose new coefficients or costs are not exact in doubles is left as it is.
bool rewrite_pairs(const Model& m, PairRewrite* out) {
  const Index n = m.num_cols(), nr = m.num_rows();
  std::vector<std::map<Index, double>> rows(static_cast<size_t>(nr));
  std::vector<char> wide(static_cast<size_t>(n), 0);
  for (Index j = 0; j < n; ++j) {
    wide[j] = m.col_type[j] == VarType::Integer && is_finite(m.col_lb[j]) && is_finite(m.col_ub[j]) &&
              m.col_ub[j] - m.col_lb[j] > 64.0;
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
      if (m.A.value[k] != 0.0) rows[m.A.index[k]][j] = m.A.value[k];
    }
  }
  Model& w = out->m;
  w = m;
  out->pairs.clear();
  for (Index r = 0; r < nr; ++r) {
    if (!is_finite(m.row_lb[r]) || !is_finite(m.row_ub[r]) || m.row_ub[r] - m.row_lb[r] > 1e-3) continue;
    std::vector<Index> both;
    for (const auto& [j, a] : rows[r]) {
      if (wide[j]) both.push_back(j);
    }
    if (both.size() != 2) continue;
    const Index p = both[0], q = both[1];
    const double aq = rows[r].at(q), s = -std::round(rows[r].at(p) / aq);
    if (std::abs(s) != 1.0 || std::abs(rows[r].at(p) + s * aq) > std::abs(aq) / 1000.0) continue;
    // a_p + s a_q in every row with q, and in the objective.
    bool exact_sums = true;
    auto plus = [&](double ap, double of_q) {
      const double v = ap + s * of_q;
      exact_sums &= exact::two_sum_err(ap, s * of_q, v) == 0.0;
      return v;
    };
    std::vector<std::pair<Index, double>> of_p;
    for (Index i = 0; i < nr; ++i) {
      const auto at_q = rows[i].find(q), at_p = rows[i].find(p);
      if (at_q != rows[i].end()) of_p.push_back({i, plus(at_p == rows[i].end() ? 0.0 : at_p->second, at_q->second)});
    }
    const double cost = plus(w.obj[p], w.obj[q]);
    if (!exact_sums) continue;
    for (const auto& [i, a] : of_p) {
      if (a == 0.0) rows[i].erase(p);
      else rows[i][p] = a;
    }
    w.obj[p] = cost;
    // t's bounds: those of q - s p, and what the equation leaves (outward by the rounding of its sums).
    const double p_lo = std::min(s * w.col_lb[p], s * w.col_ub[p]), p_hi = std::max(s * w.col_lb[p], s * w.col_ub[p]);
    double lo = m.row_lb[r], hi = m.row_ub[r];
    for (const auto& [j, a] : rows[r]) {
      if (j == q) continue;
      lo -= std::max(a * w.col_lb[j], a * w.col_ub[j]);
      hi -= std::min(a * w.col_lb[j], a * w.col_ub[j]);
    }
    if (aq < 0.0) std::swap(lo, hi);
    auto out_by = [](double v) { return 1e-6 * std::max(1.0, std::abs(v)); };
    const double t_lo = std::ceil(lo / aq - out_by(lo / aq)), t_hi = std::floor(hi / aq + out_by(hi / aq));
    const double q_lo = w.col_lb[q], q_hi = w.col_ub[q];
    w.col_lb[q] = std::max(q_lo - p_hi, t_lo);
    w.col_ub[q] = std::min(q_hi - p_lo, t_hi);
    if (w.col_lb[q] > w.col_ub[q]) w.col_lb[q] = q_lo - p_hi, w.col_ub[q] = q_hi - p_lo;  // the rows say infeasible
    w.row_lb.push_back(q_lo);
    w.row_ub.push_back(q_hi);
    if (!w.col_names.empty()) w.col_names[q] = "t_" + m.col_names[q];
    if (!w.row_names.empty()) w.row_names.push_back("bnd_" + m.col_names[q]);
    rows.push_back({{p, s}, {q, 1.0}});
    out->pairs.push_back({p, q, s});
    wide[p] = wide[q] = 0;
  }
  if (out->pairs.empty()) return false;
  std::vector<Index> cols, at;
  std::vector<double> values;
  for (size_t i = 0; i < rows.size(); ++i) {
    for (const auto& [j, a] : rows[i]) cols.push_back(j), at.push_back(static_cast<Index>(i)), values.push_back(a);
  }
  w.A = SparseMatrix::from_triplets(n, static_cast<Index>(rows.size()), cols, at, values);
  return true;
}

// The comparison's slack for an answer x of m: 2e-6 relative plus 1e-13 of its objective's magnitude.
auto answer_slack(const Model& m, const std::vector<double>& x) {
  const double mag = 1e-13 * objective_magnitude(m, x);
  return [mag](double u, double v) { return 2e-6 * std::max({1.0, std::abs(u), std::abs(v)}) + mag; };
}

// Whether the shipped answer check (MILP_ANSWER_EXACT=3, MILP_ANSWER_EXACT_ROUND=1) ends an answer with this point: for
// the presolve arm, which solves without the check.
bool answer_check_ends(const Model& m, const std::vector<double>& x) {
  auto ends = [&](const std::vector<double>& at) {
    const AnswerCheck c = check_answer_exact(m, at);
    return c.rows_missed_large + c.bounds_missed_large > 0;
  };
  return ends(x) || ends(round_integers(m, x).x);
}

// Whether nothing shows yet that an answer of a solve without presolve is one of its model m: the answer check ended the
// solve, or the answer's own point is outside the band (own_point_in_band).
bool in_question(const Model& m, const SolveResult& x, const char* solve) {
  if (x.status != Status::Optimal || !x.has_solution) return false;
  return milp_test::FuzzCase::checked(solve) || !own_point_in_band(m, x.x, x.objective, answer_slack(m, x.x));
}

// A case's reference where that of s.ref may share a wrong answer with every other solve of the case (T-0767): the answer
// of s.ref without presolve, its nearly parallel pairs rewritten, solved by the judge.
class PairReference {
 public:
  PairReference(const ScaledModel& s, SolverParams params) : s_(s) {
    if (!rewrite_pairs(s.ref, &rewrite_)) return;
    params.presolve = false;
    answer_ = milp_test::judge_solve(rewrite_.m, params);
    if (milp_test::FuzzCase::note(answer_, "rewritten")) return;
    known_ = infeasible_status(answer_.status);
    if (answer_.status != Status::Optimal || !answer_.has_solution) return;
    known_ = own_point_in_band(rewrite_.m, answer_.x, answer_.objective, answer_slack(rewrite_.m, answer_.x));
    if (judge_trace() && !known_) {
      const AnswerCheck c = check_answer_exact(rewrite_.m, round_integers(rewrite_.m, answer_.x).x);
      std::fprintf(stderr, "JUDGE-PAIR rewritten answer %.12g: outside the band itself (row %d by %.3g, column %d by %.3g)\n",
                   answer_.objective, static_cast<int>(c.worst_row), c.worst_row_miss, static_cast<int>(c.worst_col),
                   c.worst_bound_miss);
    }
    answer_.x = rewrite_.back(std::move(answer_.x));
  }

  // Whether there is one: a pair was rewritten, and the solve ended INFEASIBLE or with a point of the band.
  bool known() const { return known_; }
  const SolveResult& answer() const { return answer_; }  // its point in s.ref's columns

  // Whether an answer x of s.ref (ref) or s.m is wrong: it is better than the reference by more than the slack, its own
  // point is outside the band of its model, and at its integers no point of the rewritten model's band is shown that is
  // as good (t152_band's 1 to 3; without an answer of its LP nothing is said).
  bool wrong(const SolveResult& x, bool ref) const {
    if (!known_ || x.status != Status::Optimal || !x.has_solution) return false;
    const Model& own = ref ? s_.ref : s_.m;
    const auto slack = answer_slack(own, x.x);
    if (answer_.status == Status::Optimal) {
      const double gain = (own.sense == ObjSense::Minimize ? 1.0 : -1.0) * (answer_.objective - x.objective);
      if (!(gain > slack(x.objective, answer_.objective))) return false;
    }
    const bool inside = own_point_in_band(own, x.x, x.objective, slack);
    double band = 0.0;
    const int at_integers = inside ? 0 : t152_band(rewrite_.m, rewrite_.there(ref ? x.x : to_ref(s_, x.x)), x.objective,
                                                   slack, &band);
    if (judge_trace()) {
      std::fprintf(stderr, "JUDGE-PAIR %s answer %.12g, rewritten %s %.12g: own point %s the band, at its integers %d %.12g\n",
                   ref ? "unscaled" : "scaled", x.objective, to_string(answer_.status),
                   answer_.has_solution ? answer_.objective : 0.0, inside ? "in" : "outside", at_integers, band);
    }
    return at_integers > 0;
  }

 private:
  const ScaledModel& s_;
  PairRewrite rewrite_;
  SolveResult answer_;
  bool known_ = false;
};

struct ScaledTally {
  int optimal = 0, infeasible = 0, other = 0, failed = 0, ref_differs = 0, tolerance = 0, resolves = 0;
  // Cases skipped, by the status that ended them (NUMERIC, the node limit), and cases judged but for their full
  // pipeline, which ended so (T-0464).
  int skipped_numeric = 0, skipped_limit = 0, pipeline_numeric = 0, pipeline_limit = 0;
  // Cases whose unscaled solve without presolve (R) is proven wrong, so that the unscaled model was solved once more
  // with the full pipeline, and those of them in which that answer is wrong too (T-0661).
  int unscaled_judged = 0, unscaled_wrong = 0;
  // Cases with a comparison that is not decided (Agreement::Undecided, T-0678), and those whose unscaled full pipeline's
  // answer is.
  int undecided = 0, unscaled_undecided = 0;
  // Cases solved once more with their nearly parallel pairs rewritten (PairReference, T-0767), those of them in which R
  // or A is wrong, and those in which a wrong answer is one that the answer check did not end.
  int rewritten = 0, unbacked = 0, unbacked_optimal = 0;
  int cases[kScaleKinds] = {}, failed_by[kScaleKinds] = {};
};

std::string scale_kinds(unsigned kinds) {
  std::string s;
  for (int k = 0; k < kScaleKinds; ++k) {
    if (kinds & (1u << k)) s += std::string(s.empty() ? "" : ", ") + kScaleKindNames[k];
  }
  return s.empty() ? "none" : s;
}

const char* answer(const SolveResult& r, char* buf, size_t n) {
  if (r.status == Status::Optimal) std::snprintf(buf, n, "optimal %.12g", r.objective);
  else std::snprintf(buf, n, "%s", to_string(r.status));
  return buf;
}

// The node limit of a scaled test's solves when the test sets one (run_scaled's node_limit), else 0: fuzz_params'.
long long g_scaled_node_limit = 0;

// The unscaled model at shipped settings (T-0661). R, the reference, is s.ref solved without presolve, and is never a
// failure: a wrong R is printed "a solve without presolve is wrong (not a presolve failure)", a class read as not
// shipped. But the unscaled model with presolve on may give the same wrong answer (near_parallel 6550002 #4381,
// T-0658: 138.2561049 for 144.2587983 with presolve on and off). So where the judge proves R wrong (agreement152's
// Better, against the arm y), s.ref is solved once more with the full pipeline (the fuzz's settings, presolve on) and
// judged as R is (agreement152 with x_ref: y's certificate against it, the band in s.m and then in s.ref). One line
// for tools/fuzz_compare.py ("unscaled full pipeline wrong"): right (agrees with y), in band (tolerance-level), beyond
// the band (better than y beyond the band in s.m and in s.ref), proven wrong (y's certificate proves it worse, or it
// is not optimal where y is), not decided (Undecided: its integers have no point in the band, by the rounding of its
// rows), other (another verdict), no verdict (NUMERIC or at a limit). A report only: it fails no case, and no other case
// solves anything more. An R that is not decided is asked about in the same way (proven: false), when no arm proves it
// wrong: the pipeline may give another answer, which is wrong. An R that the rewritten reference proves wrong (pair,
// T-0767) is asked about with that reference's answer as y: the pipeline's answer is not backed (wrong by the same
// rule, ended by the answer check: not counted as wrong) or beyond the band (wrong, and OPTIMAL to a user).
void judge_unscaled_pipeline(const ScaledModel& s, int it, const char* name, const SolveResult& r, const SolveResult& y,
                             const char* arm, bool proven, ScaledTally& t, const PairReference* pair = nullptr) {
  SolverParams params = scaled_params();
  if (g_scaled_node_limit > 0) params.node_limit = g_scaled_node_limit;
  params.presolve = true;
  const SolveResult u = milp_test::fuzz_solve(s.ref, params, "unscaled full pipeline");
  ++t.unscaled_judged;
  const char* verdict = "other";
  char status[64] = "";
  if (milp_test::FuzzCase::note(u, "unscaled full pipeline") || u.status == Status::NodeLimit ||
      u.status == Status::NumericalError) {
    std::snprintf(status, sizeof status, "no verdict (%s)", to_string(u.status));
    verdict = status;
  } else {
    const bool unbacked = pair && pair->wrong(u, true);
    const Agreement v = unbacked ? Agreement::No : agreement152(s, true, u, y);
    if (judge_limit()) verdict = "no verdict (the judge at the time limit)";
    else if (unbacked) {
      const bool ended = milp_test::FuzzCase::checked("unscaled full pipeline");
      verdict = ended ? "not backed" : "beyond the band";
      t.unscaled_wrong += !ended;
    } else if (v == Agreement::Yes) verdict = "right";
    else if (v == Agreement::Tolerance) verdict = "in band";
    else if (v == Agreement::Undecided) {
      verdict = "not decided";
      ++t.unscaled_undecided;
    } else if (v == Agreement::Better) {
      const bool better = u.status == Status::Optimal &&
                          (s.m.sense == ObjSense::Minimize) == (u.objective < y.objective);
      verdict = better ? "beyond the band" : "proven wrong";
      ++t.unscaled_wrong;
    }
  }
  char ua[64], ra[64], ya[64];
  std::printf("  scaled %s case %d unscaled full pipeline: %s; %s, without presolve %s, %s %s %s\n", name,
              it, verdict, answer(u, ua, sizeof ua), answer(r, ra, sizeof ra), arm, answer(y, ya, sizeof ya),
              proven ? "proves that wrong" : "does not decide that");
}

// One case of a scaled test (see above); returns R's status (NodeLimit when the case is skipped).
Status compare_scaled(const ScaledModel& s, int it, const char* name, ScaledTally& t) {
  const milp_test::FuzzCase limits(std::string("scaled ") + name, fuzz_seed_text(), it);
  const NestedDeferMix nested_mix(it);
  FarkasTolCase ftol(name, it);
  SolverParams params = scaled_params();
  if (g_scaled_node_limit > 0) params.node_limit = g_scaled_node_limit;
  // MILP_DEBUG_INT_SLACK (the solver's refusal lines, T-0164): which solve the lines that follow belong to.
  static const bool arms = [] { const char* v = std::getenv("MILP_DEBUG_INT_SLACK"); return v && std::atoi(v) > 0; }();
  auto arm = [&](const char* a) {
    if (arms) std::fprintf(stderr, "INTSLACK-ARM %s case %d\n", a, it);
  };
  // A solve that ended NUMERIC or at a limit gives no verdict: the case is skipped, or (the full pipeline) not
  // judged on it. One that only the answer check made NUMERIC has its answer judged (fuzz_solve, T-0670). A case
  // without a verdict is named on a line of its own, with the solve, its status and the answers before it, so that
  // tools/fuzz_compare.py sees a case that an arm got right and the other skipped (T-0464).
  std::string before;
  auto no_verdict = [&](const char* what, const SolveResult& y, int& numeric, int& limit) {
    char ya[64];
    if (!milp_test::FuzzCase::note(y, what) && y.status != Status::NodeLimit && y.status != Status::NumericalError) {
      before += std::string(before.empty() ? "; " : ", ") + what + " " + answer(y, ya, sizeof ya);
      return false;
    }
    ++(y.status == Status::NumericalError ? numeric : limit);
    std::printf("  scaled %s case %d skipped: %s %s%s\n", name, it, what, to_string(y.status), before.c_str());
    return true;
  };
  auto skipped = [&](const char* what, const SolveResult& y) {
    if (!no_verdict(what, y, t.skipped_numeric, t.skipped_limit)) return false;
    g_numeric += y.status == Status::NumericalError;
    return true;
  };
  arm("unscaled");
  const SolveResult r = milp_test::fuzz_solve(s.ref, params, "unscaled");
  ftol.arm("unscaled", r);
  if (skipped("unscaled", r)) return Status::NodeLimit;
  arm("nopre");
  const SolveResult a = milp_test::fuzz_solve(s.m, params, "no presolve");
  ftol.arm("no presolve", a);
  if (skipped("no presolve", a)) return Status::NodeLimit;
  const PresolveOptions opt = fuzz_case_options(it);  // on from_env(): MILP_PRESOLVE_OFF=<step>: B without the step
  count_shipped(opt);
  arm("presolve");
  const SolveResult b = presolved_solve(s.m, opt, params);
  ftol.arm("presolve", b);
  const bool b_none = skipped("presolve", b);
  params.presolve = true;
  if (b_none) {
    if (std::getenv("MILP_FUZZ_TRACE")) traced_pipeline(std::string("scaled ") + name, it, s.m, params, false);
    return Status::NodeLimit;
  }
  arm("full");
  const SolveResult c = traced_pipeline(std::string("scaled ") + name, it, s.m, params);
  arm("end");
  ftol.arm("full pipeline", c);
  // Else the case's answer (the program's as users run it), short: it stands under the case's "start" line.
  const bool c_none = no_verdict("full pipeline", c, t.pipeline_numeric, t.pipeline_limit);
  if (!c_none) {
    char ca[64];
    std::printf("    = %s\n", answer(c, ca, sizeof ca));
  }
  const int failures = milp_test::context().failures;
  char yr[64], ar[64], rr[64];
  const std::string kinds = scale_kinds(s.kinds);
  double ignored;  // x_tol (see agreement()) is needed, and costs a solve, only where an answer is infeasible
  const bool some_infeasible = infeasible_status(a.status) || infeasible_status(b.status) || infeasible_status(c.status);
  const bool x_tol = fuzz_judge() != 0 && some_infeasible &&
                     (r.status == Status::Optimal ? !exact_objective(s.ref, r, &ignored)
                                                  : a.status == Status::Optimal && !scaled_exact_objective(s, a, &ignored));
  // T-0767: R or A may be wrong with every other answer of the case. Where nothing shows one of them to be an answer of
  // its model, both are asked against the model with its nearly parallel pairs rewritten, whose answer then stands for
  // the wrong one. A case in which neither is wrong is judged as if it had not been asked.
  std::optional<PairReference> pair;
  if (fuzz_judge() == 0 && (in_question(s.ref, r, "unscaled") || in_question(s.m, a, "no presolve"))) {
    SolverParams plain = params;
    plain.presolve = false;
    pair.emplace(s, plain);
    t.rewritten += pair->known();
  }
  const bool r_unbacked = pair && pair->wrong(r, true), a_unbacked = pair && pair->wrong(a, false);
  const bool unbacked = r_unbacked || a_unbacked;
  const SolveResult &r_by = r_unbacked ? pair->answer() : r, &a_by = a_unbacked ? pair->answer() : a;
  std::string wrong_arms;         // the wrong answers of an unbacked case, for its line
  bool unbacked_optimal = false;  // whether one of them is not ended by the answer check
  auto wrong_arm = [&](const char* arm, bool ended) {
    wrong_arms += std::string(wrong_arms.empty() ? "" : ", ") + arm + (ended ? "" : " OPTIMAL");
    unbacked_optimal |= !ended;
  };
  if (r_unbacked) wrong_arm("unscaled", milp_test::FuzzCase::checked("unscaled"));
  if (a_unbacked) wrong_arm("no presolve", milp_test::FuzzCase::checked("no presolve"));
  const Agreement ra = unbacked ? Agreement::Yes : agreement(s, true, r, a, x_tol);
  // The first arm that proves R wrong (Better: T-0152's judge only), for the unscaled full pipeline (T-0661).
  const SolveResult* r_wrong_by = ra == Agreement::Better && !judge_limit() ? &a : nullptr;
  const char* r_wrong_arm = "no presolve";
  // The first arm against which R is not decided, asked when none proves R wrong.
  const SolveResult* r_doubt_by = nullptr;
  const char* r_doubt_arm = "";
  auto doubt = [&](Agreement v, const SolveResult& y, const char* arm) {
    if (v != Agreement::Undecided || r_doubt_by || judge_limit()) return;
    if ((s.m.sense == ObjSense::Minimize) != (r.objective < y.objective)) return;  // y is the one not decided
    r_doubt_by = &y;
    r_doubt_arm = arm;
  };
  doubt(ra, a, "no presolve");
  bool undecided = false;  // whether a line of the case says "(not decided)"
  // The verdict on these two answers is printed either way (tools/fuzz_compare.py).
  if (ra != Agreement::Yes && !judge_limit()) {
    undecided = ra == Agreement::Undecided;
    t.ref_differs += ra != Agreement::Tolerance && !undecided;
    std::printf("  %s case %d [%s]: no presolve %s, unscaled %s (%s)\n", name, it, kinds.c_str(),
                answer(a, ar, sizeof ar), answer(r, rr, sizeof rr),
                undecided ? "not decided" : ra != Agreement::Tolerance ? "not a presolve failure" : "tolerance-level");
  }
  bool tolerance = false;
  auto judge = [&](const SolveResult& y, const char* arm) {
    if (y.status == Status::NodeLimit || y.status == Status::TimeLimit || y.status == Status::NumericalError) return;
    if (y.status == Status::Optimal && y.has_solution) {
      const double e = excess_violation(s.m, y.x);
      if (judge_trace()) {
        const Model::Violation v = s.m.violation(y.x);
        std::fprintf(stderr, "JUDGE-ARM %s: excess %.3g, violation row %.3g bound %.3g integrality %.3g\n", arm, e,
                     v.row, v.bound, v.integrality);
      }
      if (e > 0.0) {
        if (arm[0] == 'f') {  // the full pipeline checks its point: a violation is its failure
          CHECK(e <= 0.0);
          std::fprintf(stderr, "  %s case %d [%s]: full pipeline's point violates by %g beyond the allowance\n", name, it,
                       kinds.c_str(), e);
        } else {  // presolve relaxed the model: the pipeline's check re-solves without presolve
          ++t.resolves;
          std::printf("  %s case %d [%s]: presolved point violates by %g beyond the allowance (a re-solve)\n", name, it,
                      kinds.c_str(), e);
        }
        return;
      }
    }
    if (unbacked && pair->wrong(y, false)) {
      // The fault of the solves without presolve, and no user's answer when the answer check ends it: the case's line
      // names it. Else it is a wrong answer.
      const bool ended = arm[0] == 'f' ? milp_test::FuzzCase::checked(arm) : answer_check_ends(s.m, y.x);
      if (judge_limit()) return;
      wrong_arm(arm, ended);
      if (ended) return;
      CHECK(false);
      std::fprintf(stderr, "  %s case %d [%s]: %s %s, no presolve %s, unscaled %s (proven wrong)\n", name, it,
                   kinds.c_str(), arm, answer(y, yr, sizeof yr), answer(a, ar, sizeof ar), answer(r, rr, sizeof rr));
      return;
    }
    // (the arm that runs presolve alone, whose point nothing polishes: what y pays for hairs on dear slacks, hair_cost)
    auto but_hairs = [&](Agreement v, const SolveResult& x) {
      if (!g_hair_cost || arm[0] == 'f' || (v != Agreement::Wrong && v != Agreement::No)) return v;
      if (x.status != Status::Optimal || y.status != Status::Optimal || !x.has_solution || !y.has_solution) return v;
      const double loss = s.m.sense == ObjSense::Minimize ? y.objective - x.objective : x.objective - y.objective;
      if (!(loss > 0.0) || loss - hair_cost(s.m, y) > 2e-6 * std::max(1.0, std::abs(x.objective))) return v;
      return Agreement::Tolerance;
    };
    const Agreement ya = but_hairs(agreement(s, a_unbacked, a_by, y, x_tol), a_by),
                    yr_ = but_hairs(agreement(s, true, r_by, y, x_tol), r_by);
    if (judge_limit()) return;  // no verdict: the case is skipped below
    if (yr_ == Agreement::Better && !r_wrong_by && !r_unbacked) {
      r_wrong_by = &y;
      r_wrong_arm = arm;
    }
    if (!r_unbacked) doubt(yr_, y, arm);
    // T-0152's judge: proven wrong by A unless y agrees with R, by R unless y agrees with A.
    const bool wrong = (ya == Agreement::Wrong && yr_ != Agreement::Yes) || (yr_ == Agreement::Wrong && ya != Agreement::Yes);
    auto differs = [](Agreement v) { return v == Agreement::No || v == Agreement::Wrong || v == Agreement::Beyond; };
    if (!wrong && (ya == Agreement::Yes || yr_ == Agreement::Yes)) return;
    if (!wrong && !(differs(ya) && differs(yr_))) {
      const bool better = ya == Agreement::Better || yr_ == Agreement::Better;
      const bool open = !better && (ya == Agreement::Undecided || yr_ == Agreement::Undecided);
      (open ? undecided : tolerance) = true;
      std::printf("  %s case %d [%s]: %s %s, no presolve %s, unscaled %s%s\n", name, it, kinds.c_str(), arm,
                  answer(y, yr, sizeof yr), answer(a, ar, sizeof ar), answer(r, rr, sizeof rr),
                  better ? ": a solve without presolve is wrong (not a presolve failure)"
                  : open ? " (not decided)" : " (tolerance-level)");
      return;
    }
    CHECK(false);  // agrees with neither the scaled nor the unscaled solve without presolve, or proven wrong
    const bool beyond = ya == Agreement::Beyond || yr_ == Agreement::Beyond;
    std::fprintf(stderr, "  %s case %d [%s]: %s %s, no presolve %s, unscaled %s%s\n", name, it, kinds.c_str(), arm,
                 answer(y, yr, sizeof yr), answer(a, ar, sizeof ar), answer(r, rr, sizeof rr),
                 wrong ? " (proven wrong)" : beyond ? " (beyond the band)" : "");
  };
  judge(b, "presolve");
  judge(c, "full pipeline");
  if (unbacked && !judge_limit()) {
    ++t.unbacked;
    t.unbacked_optimal += unbacked_optimal;
    char wr[64];
    std::printf("  %s case %d [%s]: no presolve %s, unscaled %s, rewritten %s; wrong: %s (reference not backed)\n", name,
                it, kinds.c_str(), answer(a, ar, sizeof ar), answer(r, rr, sizeof rr),
                answer(pair->answer(), wr, sizeof wr), wrong_arms.c_str());
  }
  if (r_unbacked) {
    SolveResult y = pair->answer();
    if (y.has_solution) y.x = to_scaled(s, y.x);
    judge_unscaled_pipeline(s, it, name, r, y, "rewritten", true, t, &*pair);
  } else if (r_wrong_by) judge_unscaled_pipeline(s, it, name, r, *r_wrong_by, r_wrong_arm, true, t);
  else if (r_doubt_by) judge_unscaled_pipeline(s, it, name, r, *r_doubt_by, r_doubt_arm, false, t);
  t.tolerance += tolerance;
  t.undecided += undecided;
  const bool failed = milp_test::context().failures > failures;
  if (failed) print_case_options(name, it, opt, nullptr);
  t.failed += failed;
  if (judge_limit() && !failed) {  // (a full pipeline without a verdict has named and counted the case already)
    if (!c_none) {
      ++t.skipped_limit;
      std::printf("  scaled %s case %d skipped: judge TIME_LIMIT%s\n", name, it, before.c_str());
    }
    return Status::NodeLimit;
  }
  for (int k = 0; k < kScaleKinds; ++k) {
    if (!(s.kinds & (1u << k))) continue;
    ++t.cases[k];
    t.failed_by[k] += failed;
  }
  const char* dump = std::getenv("MILP_FUZZ_DUMP");
  const char* dump_case = std::getenv("MILP_FUZZ_DUMP_CASE");
  if (dump && (failed || (dump_case && std::atoi(dump_case) == it))) {
    const std::string path = std::string(dump) + "/scaled_" + name + "_case" + std::to_string(it);
    write_mps(s.m, path + ".mps");
    write_mps(s.ref, path + "_ref.mps");
  }
  return r.status;
}

// A scaled test: MILP_FUZZ_ITERS cases of gen (none by default: the long fuzz only, see above), each scaled and
// compared; seed when MILP_FUZZ_SEED is not set. dual_eq_half: MILP_PRESOLVE_DUAL_EQ=1, or at the value that the run sets
// it to, in the even cases (as the time-window test), and unset in the odd ones. node_limit: the solves' node limit if > 0
// (else fuzz_params' 20000).
template <class Gen>
void run_scaled(const char* name, unsigned seed, Gen gen, bool dual_eq_half = false, long long node_limit = 0) {
  std::mt19937 rng(fuzz_seed(seed));
  const int iters = fuzz_iters(0);
  if (iters <= 0) {
    std::printf("  scaled %s: in the long fuzz only (MILP_FUZZ_ITERS=<n>)\n", name);
    return;
  }
  const char* only_env = std::getenv("MILP_FUZZ_ONLY");
  const int only = only_env ? std::atoi(only_env) : -1;
  const ScaledHelperBudget budget;
  g_scaled_node_limit = node_limit;
  const std::string limit = (node_limit > 0 ? ", node limit " + std::to_string(node_limit) : "") +
                            milp_test::fuzz_time_limit_setting();
  // The run's identity, for tools/fuzz_compare.py: the failing cases' lines name the test and the case, this the seed.
  std::printf("  scaled %s: seed %u, %d cases, %s mode%s%s\n", name, fuzz_seed(seed), iters,
              fuzz_default_mode() ? "default" : "deterministic", budget.describe().c_str(), limit.c_str());
  const char* v = std::getenv("MILP_PRESOLVE_DUAL_EQ");
  const std::string saved = v ? v : "";
  const bool had = v != nullptr;
  ScaledTally t;
  for (int it = 0; it < iters; ++it) {
    Model m0 = gen(rng);
    const ScaledModel s = scale_model(std::move(m0), rng);
    if (only >= 0 && it != only) continue;
    if (dual_eq_half) set_presolve_env("MILP_PRESOLVE_DUAL_EQ", it % 2 == 0 ? (had ? saved.c_str() : "1") : nullptr);
    // Flushed, so a unit stopped by its limit ends on the running case (T-0193).
    std::printf("  scaled %s case %d start\n", name, it);
    std::fflush(stdout);
    const Status st = compare_scaled(s, it, name, t);
    if (st == Status::NodeLimit) continue;
    if (st == Status::Optimal) {
      ++t.optimal;
    } else if (st == Status::Infeasible) {
      ++t.infeasible;
    } else {
      ++t.other;
    }
  }
  if (dual_eq_half) set_presolve_env("MILP_PRESOLVE_DUAL_EQ", had ? saved.c_str() : nullptr);
  g_scaled_node_limit = 0;
  std::printf("  scaled %s: %d optimal, %d infeasible, %d other; %d failed; %d tolerance-level; %d presolved points "
              "violating (re-solves); %d where no presolve differs from unscaled\n", name, t.optimal, t.infeasible,
              t.other, t.failed, t.tolerance, t.resolves, t.ref_differs);
  // Read by tools/fuzz_compare.py; each of these cases has a "skipped" line.
  std::printf("  scaled %s skipped: %d cases (%d NUMERIC, %d at a limit); the full pipeline alone in %d more "
              "(%d NUMERIC, %d at a limit)%s\n", name, t.skipped_numeric + t.skipped_limit,
              t.skipped_numeric, t.skipped_limit, t.pipeline_numeric + t.pipeline_limit, t.pipeline_numeric,
              t.pipeline_limit, milp_test::fuzz_endings().c_str());
  // Read by tools/fuzz_compare.py ("unscaled full pipeline wrong", T-0661); each of these cases has a line.
  std::printf("  scaled %s unscaled full pipeline: %d cases (the solve without presolve proven wrong or not decided), "
              "%d wrong\n", name, t.unscaled_judged, t.unscaled_wrong);
  // Read by tools/fuzz_compare.py ("not decided", T-0678); each of these cases has a line of its own.
  std::printf("  scaled %s not decided: %d cases, the unscaled full pipeline in %d\n", name, t.undecided,
              t.unscaled_undecided);
  // Read by tools/fuzz_compare.py ("reference not backed", T-0767); each of these cases has a line of its own.
  std::printf("  scaled %s reference not backed: %d cases of %d solved once more with their pairs rewritten, %d with a "
              "wrong answer that the answer check did not end\n", name, t.unbacked, t.rewritten, t.unbacked_optimal);
  std::printf("  scaled %s cases (failed):", name);
  for (int k = 0; k < kScaleKinds; ++k) std::printf("%s %s %d (%d)", k ? "," : "", kScaleKindNames[k], t.cases[k], t.failed_by[k]);
  std::printf("\n");
  print_coverage((std::string("scaled ") + name).c_str(), false);
  if (only < 0) CHECK(t.optimal > iters / 5);
}

}  // namespace

TEST(scaled_judge_own_point_in_band) {
  // The models of scaled tight_row, seed 6710002, case 1721 (T-0674), and the answers without presolve. Both points miss
  // rows and bounds by at most 9.0e-7; neither model has an exact solution. The unscaled answer 73.3057095 is worse
  // than the band's optimum 73.3051747 (rational enumeration; SCIP exact), but better than the repaired point of the
  // band's LP, 73.3059140, which the judge took for that optimum: "unscaled full pipeline wrong" (T-0676).
  auto slack = [](double u, double v) { return 2e-6 * std::max({1.0, std::abs(u), std::abs(v)}); };
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/";
  const Model ref = read_mps(dir + "t0674_tight_row1721_ref.mps"), scaled = read_mps(dir + "t0674_tight_row1721_scaled.mps");
  const std::vector<double> x = {627421806, 0.059538232565654194, -2.433364060932836e-07, 0, 1, 7921140.202812465,
                                 0.005867465272822109};
  const std::vector<double> xs = {794144290, 0.0595382355881007, -90630530.20989625, 0, 1, 7921140.202812437,
                                  0.005867277314278447};
  const double obj = 73.305709479069677, objs = 73.308295094025482;
  REQUIRE(ref.num_cols() == 7 && scaled.num_cols() == 7);
  double band = 0.0;
  CHECK(own_point_in_band(ref, x, obj, slack));
  CHECK_EQ(t152_band(ref, x, obj, slack, &band), 0);
  CHECK(own_point_in_band(scaled, xs, objs, slack));
  CHECK_EQ(t152_band(scaled, xs, objs, slack, &band), 0);
  // The LP alone does not prove the answer wrong, with the bounds moved; a bound it names is no better than the optimum.
  const int lp = t152_band_lp(ref, x, obj, slack, true, &band);
  CHECK(lp != 1);
  if (lp == 2 && !CHECK(band < 73.30517474)) std::fprintf(stderr, "  bound %.12g\n", band);
  // A claim no point of the band has is beyond it, and the own point does not excuse it.
  CHECK(!own_point_in_band(ref, x, 73.30, slack));
  CHECK_EQ(t152_band(ref, x, 73.30, slack, &band), 1);
  // Nor does a point that misses by more than 1e-6: av1 in its bound (missed by 9e-7 before), an integer out of its.
  std::vector<double> off = x;
  off[6] += 2e-7;
  CHECK(!own_point_in_band(ref, off, obj, slack));
  off = x;
  off[4] = 2.0;
  CHECK(!own_point_in_band(ref, off, obj, slack));

  // The bound from duals a little off: min x - y with the rows x >= 1, y <= 2 and x <= 10 (or none), x free, y >= -1.
  // At the duals (1.001, -1, 0) x has the reduced cost -0.001 on its infinite side. The row x <= 10 bounds it there, or
  // else the cutoff 5 (x <= 5 + y <= 7); with neither there is no bound.
  for (const double top : {10.0, 7.0, kInf}) {
    const bool row = top == 10.0;
    Builder b;
    const Index c = b.col(1.0, -kInf, kInf), y = b.col(-1.0, -1.0, kInf);
    b.row(1.0, kInf, {{c, 1.0}});
    b.row(-kInf, 2.0, {{y, 1.0}});
    b.row(-kInf, row ? 10.0 : kInf, {{c, 1.0}});
    const Model m = b.b.build();
    Model relaxed = m;
    relaxed.row_lb[0] -= 1e-6, relaxed.row_ub[1] += 1e-6, relaxed.row_ub[2] += 1e-6, relaxed.col_lb[y] -= 1e-6;
    SolveResult l;
    l.has_duals = true;
    l.row_dual = {1.001, -1.0, 0.0};
    const double bound = band_bound(m, relaxed, l, true, top == 7.0 ? 5.0 : kInf);
    if (is_finite(top)) CHECK_NEAR(bound, 1.001 * (1.0 - 1e-6) - (2.0 + 1e-6) - 0.001 * (top + 1e-6), 1e-9);
    else CHECK(bound == -kInf);
  }

  // Nothing is allowed for rounding: a bound and a row missed by 1e-6, and by the next double.
  for (const bool row : {false, true}) {
    Builder b;
    const Index c = b.col(-1.0, 0.0, row ? kInf : 0.0);
    b.row(-kInf, row ? 0.0 : kInf, {{c, 1.0}});
    const Model m = b.b.build();
    CHECK(own_point_in_band(m, {1e-6}, 0.0, slack));
    CHECK(!own_point_in_band(m, {std::nextafter(1e-6, 1.0)}, 0.0, slack));
  }
}

TEST(scaled_judge_not_decided) {
  // T-0678, two unscaled models of scaled near_parallel and their answers without presolve (T-0677), whose integers have
  // no point in the 1e-6 band. Seed 6720002, case 11117: the answer is the band's optimum, at integers that miss the
  // equation r1 (terms of 2.6e12, 4 ulps 1.95e-3) by 4.5e-5: not decided. Seed 6720001, case 3132: 7.9 better than the
  // band's optimum, and rounded it misses r12 by 0.161 where 4 ulps are 0.0625: beyond the band.
  auto slack = [](double u, double v) { return 2e-6 * std::max({1.0, std::abs(u), std::abs(v)}); };
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/";
  const Model m = read_mps(dir + "t0677_near_parallel11117_ref.mps");
  const Model w = read_mps(dir + "t0677_near_parallel3132_ref.mps");
  const std::vector<double> x = {0, 3, 3, 2, 6291551, 6291551, 3, 0, 1, 0, 1, 0.9999999994536011, 6194.999996615059,
                                 1, 1, 1, 1, 1, 1, 1, 1};
  const std::vector<double> xw = {1, 1, 0, 9.648932651606123e-11, 1.9999999995012363, 32785.999991823766,
                                  6.017637500438876e-10, 1.540001459370648e-10, 1.7099993643393843e-10,
                                  1.7950034515105697e-10, 1.845998687338374e-10, 1.8800004609583323e-10,
                                  1.904286331888007e-10, 1.9224983064700796e-10, 0, 3, 0, 458947365.9999991,
                                  458947366, 6};
  const double obj = -7.1552861553066229, objw = -27.737225990681985;
  REQUIRE(m.num_cols() == 21 && w.num_cols() == 20);
  double band = 0.0;
  CHECK(!own_point_in_band(m, x, obj, slack));
  CHECK_EQ(t152_band(m, x, obj, slack, &band), 3);
  CHECK(point_at_rounding(m, x, obj, slack));
  CHECK_EQ(t152_band(w, xw, objw, slack, &band), 3);
  CHECK(!point_at_rounding(w, xw, objw, slack));
  // Nor a claim the point does not have, an integer further than 1e-6 from its rounded value or out of its bounds, and a
  // bound missed by more than 1e-6.
  CHECK(!point_at_rounding(m, x, obj - 1.0, slack));
  std::vector<double> off = x;
  off[13] = 1.0 - 2e-6;
  CHECK(!point_at_rounding(m, off, obj, slack));
  off = x;
  off[0] = -1.0;
  CHECK(!point_at_rounding(m, off, obj, slack));
  // A row of small terms missed by more than 1e-6 is no rounding.
  Builder b;
  const Index c = b.col(-1.0, 0.0, kInf);
  b.row(-kInf, 1.0, {{c, 1.0}});
  const Model small = b.b.build();
  CHECK(point_at_rounding(small, {1.0 + 9e-7}, -1.0, slack));
  CHECK(!point_at_rounding(small, {1.0 + 1.1e-6}, -1.0, slack));
}

TEST(scaled_judge_rewrites_nearly_parallel_pairs) {
  // a p - (a - d) q + 3 s = 7 with q's column in a second row and the objective: q = p + t.
  const double d = std::ldexp(1.0, -20);
  Builder b;
  const Index s = b.col(1.0, 0.0, 5.0, true), p = b.col(-0.25, 0.0, 1e6, true), q = b.col(0.5, 10.0, 1e6 + 10.0, true);
  const Index y = b.col(-1.0, 0.0, 4.0);
  b.row(7.0, 7.0, {{s, 3.0}, {p, 4096.0}, {q, d - 4096.0}});
  b.row(-kInf, 2.0, {{q, 1.0}, {p, -1.0}, {y, 1.0}});
  b.row(-kInf, 3e6, {{q, 2.0}, {s, 1.0}});
  const Model m = b.b.build();
  PairRewrite r;
  REQUIRE(rewrite_pairs(m, &r));
  REQUIRE(r.pairs.size() == 1 && r.pairs[0].p == p && r.pairs[0].q == q && r.pairs[0].s == 1.0);
  REQUIRE(r.m.num_cols() == 4 && r.m.num_rows() == 4);
  auto at = [](const Model& w, Index i, Index j) {
    for (Index k = w.A.begin(j); k < w.A.end(j); ++k) {
      if (w.A.index[k] == i) return w.A.value[k];
    }
    return 0.0;
  };
  CHECK_EQ(at(r.m, 0, p), d);
  CHECK_EQ(at(r.m, 0, q), d - 4096.0);
  CHECK_EQ(at(r.m, 1, p), 0.0);
  CHECK_EQ(at(r.m, 1, q), 1.0);
  CHECK_EQ(at(r.m, 2, p), 2.0);
  CHECK_EQ(at(r.m, 3, p), 1.0);
  CHECK_EQ(at(r.m, 3, q), 1.0);
  CHECK_EQ(r.m.row_lb[3], 10.0);
  CHECK_EQ(r.m.row_ub[3], 1e6 + 10.0);
  CHECK_EQ(r.m.obj[p], 0.25);
  // t = (7 - 3 s - d p) / (d - 4096) with s in [0, 5] and d p below 1: in [-0.002, 0.003].
  CHECK_EQ(r.m.col_lb[q], 0.0);
  CHECK_EQ(r.m.col_ub[q], 0.0);
  const std::vector<double> x = {1.0, 123456.0, 123459.0, 0.5};
  CHECK(r.there(x) == std::vector<double>({1.0, 123456.0, 3.0, 0.5}));
  CHECK(r.back(r.there(x)) == x);
  // Coefficients of one sign: q = -p + t.
  Builder c;
  const Index p2 = c.col(0.0, 0.0, 100.0, true), q2 = c.col(0.0, 0.0, 100.0, true);
  c.row(5000.0, 5000.0, {{p2, 100.0}, {q2, 100.0}});
  REQUIRE(rewrite_pairs(c.b.build(), &r));
  CHECK_EQ(r.pairs[0].s, -1.0);
  CHECK_EQ(at(r.m, 0, p2), 0.0);
  CHECK_EQ(r.m.col_lb[q2], 50.0);
  CHECK_EQ(r.m.col_ub[q2], 50.0);
  CHECK(r.back({20.0, 50.0}) == std::vector<double>({20.0, 30.0}));
  // No pair: an inequality, a narrow column, coefficients 1/500 apart, a third wide column, a new coefficient that is
  // not exact (1 + 2^-40 - 1e-20 here).
  auto none = [&](double lo, double width, double aq, bool third, double of_p) {
    Builder e;
    const Index u = e.col(0.0, 0.0, 1000.0, true), v = e.col(0.0, 0.0, width, true), w = e.col(0.0, 0.0, 1000.0, true);
    std::vector<std::pair<Index, double>> row = {{u, 1000.0}, {v, aq}};
    if (third) row.push_back({w, 1.0});
    e.row(lo, 0.0, row);
    e.row(-kInf, 1e6, {{u, of_p}, {v, 1.0}});
    return !rewrite_pairs(e.b.build(), &r);
  };
  CHECK(!none(0.0, 1000.0, -1000.0, false, 2.0));
  CHECK(none(-kInf, 1000.0, -1000.0, false, 2.0));
  CHECK(none(0.0, 64.0, -1000.0, false, 2.0));
  CHECK(none(0.0, 1000.0, -1002.0, false, 2.0));
  CHECK(none(0.0, 1000.0, -1000.0, true, 2.0));
  CHECK(none(0.0, 1000.0, -1000.0, false, 1e-20));
}

TEST(scaled_judge_reference_not_backed) {
  // Scaled near_parallel, seed 6837001, case 5615 (T-0757): R, A, the full pipeline and the presolve arm answer
  // -10.9364644; the exact optimum is -9.6303614178. Their points miss r1 (terms of 6.5e13) by 0.004.
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/";
  ScaledModel s;
  s.ref = read_mps(dir + "t0757_near_parallel5615_ref.mps");
  s.m = read_mps(dir + "t0757_near_parallel5615_scaled.mps");
  REQUIRE(s.ref.num_cols() == 20 && s.m.num_cols() == 20);
  s.kinds = (1u << kShiftInt) | (1u << kScaleRow);
  s.col_scale.assign(20, 1.0);
  s.col_shift.assign(20, 0.0);
  s.col_shift[2] = 649878.0;
  auto answer_at = [](double obj, std::vector<double> x) {
    SolveResult r;
    r.status = Status::Optimal;
    r.has_solution = true;
    r.objective = obj;
    r.x = std::move(x);
    return r;
  };
  std::vector<double> x = {1, 2, 2, 268166329.99999997, 268166330, 3, 1, 1, 0, 5.4791743226866778e-11, 1.9999999995312061,
                           24737.999994201487, 5.7179394562177238e-10, 1.5400025696595624e-10, 1.7099997344318903e-10,
                           1.7950006759583502e-10, 1.8459996310285386e-10, 1.880000229660412e-10, 1.9042839131854391e-10,
                           1.9224998330238893e-10};
  const SolveResult r = answer_at(-10.936464436602893, x);
  x[2] += 649878.0;
  const SolveResult a = answer_at(-10.936464436602893, x);
  SolverParams params = scaled_params();
  params.node_limit = 2000;
  // The comparison calls the two right; the answer check ends both.
  CHECK(agreement152(s, true, r, a) == Agreement::Yes);
  CHECK(in_question(s.ref, r, "unscaled") && in_question(s.m, a, "no presolve"));
  CHECK(answer_check_ends(s.ref, r.x) && answer_check_ends(s.m, a.x));
  const PairReference pair(s, params);
  REQUIRE(pair.known() && pair.answer().status == Status::Optimal);
  CHECK_NEAR(pair.answer().objective, -9.63036141775, 1e-6);
  CHECK(pair.wrong(r, true));
  CHECK(pair.wrong(a, false));
  // Not so the right answer, in either model, nor one within the slack of it, nor a worse one.
  SolveResult right = pair.answer();
  CHECK(own_point_in_band(s.ref, right.x, right.objective, answer_slack(s.ref, right.x)));
  CHECK(!in_question(s.ref, right, "unscaled"));
  CHECK(!pair.wrong(right, true));
  SolveResult other = r;
  other.objective = right.objective - 1e-6;
  CHECK(!pair.wrong(other, true));
  other.objective = right.objective + 1.0;
  CHECK(!pair.wrong(other, true));
  right.x = to_scaled(s, right.x);
  CHECK(!pair.wrong(right, false));
  // The whole case: named and counted, and no failure, as long as the solves without presolve give that answer. With
  // the defaults before T-0830 (the control: the seven variables at 0; the mix's draws are read first, so the case's
  // presolve options are its own; MILP_ROW_INFEAS_ABS=0 too, on since T-0938, with which this solve ends at the
  // limit as well) the presolved solve ends within 2000 nodes. As shipped the search of the presolved
  // problem folds its fixed columns (MILP_FIXED_SIDE_EXACT, solve_plain) and finds no point (none in 1e6 nodes,
  // measured): the case is skipped at the limit, no verdict and no failure; a later change may give it one. The
  // program as users run it gives no answer that is not backed (at 2000 nodes: none, NODE_LIMIT).
  (void)fuzz_case_options(5615);
  for (const bool before : {true, false}) {
    milp_test::ScopedEnv env;
    if (before) {
      for (const char* name : {"MILP_FIXED_SIDE_EXACT", "MILP_FIXED_VALUE_ERR", "MILP_COEF_ERR_RANGE", "MILP_DOM_CARRY",
                               "MILP_DOM_CARRY_ROUND", "MILP_FORCING_EXACT", "MILP_PARALLEL_EQ", "MILP_ROW_INFEAS_ABS"}) {
        env.set(name, "0");
      }
    }
    g_scaled_node_limit = 2000;
    const bool wrong_r = pair.wrong(milp_test::solve_unchecked(s.ref, params), true);
    const bool wrong_a = pair.wrong(milp_test::solve_unchecked(s.m, params), false);
    ScaledTally t;
    const Status status = compare_scaled(s, 5615, "near_parallel", t);
    g_scaled_node_limit = 0;
    if (before || status == Status::Optimal) {
      CHECK(status == Status::Optimal);
      CHECK_EQ(t.unbacked, wrong_r || wrong_a ? 1 : 0);
    } else {
      CHECK(status == Status::NodeLimit && t.skipped_limit == 1);
      SolverParams full = params;
      full.presolve = true;
      const SolveResult c = milp_test::solve(s.m, full);
      CHECK(!c.has_solution || c.status == Status::NumericalError || !pair.wrong(c, false));
    }
    CHECK_EQ(t.failed, 0);
    CHECK_EQ(t.unbacked_optimal, 0);
  }
}

TEST(tolerance_level_beyond_1e_4) {
  // Substitution, seed 6720003, case 1831 (T-0677): without presolve 1.044e-4 better than the exact optimum 0.75, its
  // point in the band (x8's bound missed by 8.2e-7, worth 128 times that).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0677_substitution1831.mps");
  auto answer_at = [](double obj, std::vector<double> x) {
    SolveResult r;
    r.status = Status::Optimal;
    r.has_solution = true;
    r.objective = obj;
    r.x = std::move(x);
    return r;
  };
  const std::vector<double> x = {0.49998694973953806, 0, 1.7499983687174423, -1, -0.5, -1, 2.5, 5.220104184771026e-05,
                                 8.156412788704732e-07, 0};
  const std::vector<double> at = {0.5, 0, 1.75, -1, -0.5, -1, 2.5, 0, 0, 0};
  REQUIRE(m.num_cols() == 10);
  const SolveResult a = answer_at(0.74989559791630456, x), exact = answer_at(0.75, at);
  CHECK(!within_1e4(a, exact));
  CHECK(tolerance_level(m, a, exact));
  CHECK(tolerance_level(m, exact, a));
  // An optimum that presolve lost: the same point in the band, and an answer worse than its integers give exactly.
  CHECK(!tolerance_level(m, a, answer_at(0.7502, at)));
  CHECK(!tolerance_level(m, exact, answer_at(0.7502, at)));
  // A point beyond the band, and a claim its point does not have.
  std::vector<double> off = x;
  off[8] = 1.1e-6;
  CHECK(!tolerance_level(m, answer_at(0.74989559791630456, off), exact));
  CHECK(!tolerance_level(m, answer_at(0.7497, x), exact));
  // A model to maximize.
  Model n = m;
  n.sense = ObjSense::Maximize;
  for (double& c : n.obj) c = -c;
  n.obj_offset = -n.obj_offset;
  CHECK(tolerance_level(n, answer_at(-0.74989559791630456, x), answer_at(-0.75, at)));
  CHECK(!tolerance_level(n, answer_at(-0.74989559791630456, x), answer_at(-0.7502, at)));
}

TEST(presolve_random_scaled_milps_match_no_presolve) {
  run_scaled("random", 1070101u, [](std::mt19937& g) { return random_model(g); });
}

TEST(presolve_random_scaled_structured_milps_match_no_presolve) {
  run_scaled("structured", 1070002u, [](std::mt19937& g) { return random_structured_model(g); });
}

TEST(presolve_random_scaled_clique_models_match_no_presolve) {
  run_scaled("clique", 1070103u, [](std::mt19937& g) { return random_clique_model(g); });
}

TEST(presolve_random_scaled_implied_integer_models) {
  run_scaled("implint", 1070204u, [](std::mt19937& g) { return random_implint_model(g); });
}

TEST(presolve_random_scaled_substitution_milps_match_no_presolve) {
  run_scaled("substitution", 1070005u, [](std::mt19937& g) { return random_subst_model(g, true); });
}

TEST(presolve_random_scaled_vub_milps_match_no_presolve) {
  run_scaled("vub", 1070006u, [](std::mt19937& g) { return random_vub_model(g); });
}

TEST(presolve_random_scaled_divisor_milps_match_no_presolve) {
  run_scaled("divisor", 1070407u, [](std::mt19937& g) { return random_divisor_model(g); });
}

TEST(presolve_random_scaled_lifting_milps_match_no_presolve) {
  run_scaled("lifting", 1070008u, [](std::mt19937& g) { return random_lifting_model(g); });
}

TEST(presolve_random_scaled_timewindow_milps_match_no_presolve) {
  run_scaled("timewindow", 1070709u, [](std::mt19937& g) { return random_timewindow_model(g); }, true);
}

TEST(presolve_random_scaled_one_lock_milps_match_no_presolve) {
  g_hair_cost = true;
  run_scaled("one_lock", 14160002u, [](std::mt19937& g) { return random_one_lock_model(g); }, true);
  g_hair_cost = false;
}

TEST(presolve_random_scaled_covering_milps_match_no_presolve) {
  run_scaled("covering", 1070010u, [](std::mt19937& g) { return random_covering_model(g); });
}

TEST(presolve_random_scaled_sparsify_milps_match_no_presolve) {
  run_scaled("sparsify", 1070111u, [](std::mt19937& g) { return random_sparsify_milp(g); });
}

TEST(presolve_random_scaled_slack_milps_match_no_presolve) {
  run_scaled("slack", 1071112u, [](std::mt19937& g) { return random_slack_model(g); });
}

TEST(presolve_random_scaled_near_integral_milps_match_no_presolve) {
  run_scaled("near_integral", 1070013u, [](std::mt19937& g) { return random_near_integral_model(g); });
}

TEST(presolve_random_scaled_tight_row_milps_match_no_presolve) {
  run_scaled("tight_row", 1070014u, [](std::mt19937& g) { return random_tight_row_model(g); });
}

TEST(presolve_random_scaled_lift_round_milps_match_no_presolve) {
  run_scaled("lift_round", 1070015u, [](std::mt19937& g) { return random_lift_round_model(g); });
}

TEST(presolve_random_scaled_implint_round_milps_match_no_presolve) {
  run_scaled("implint_round", 1070016u, [](std::mt19937& g) { return random_implint_round_model(g); });
}

TEST(presolve_random_scaled_near_parallel_milps_match_no_presolve) {
  // T-0123's family: near-parallel columns and rows, near-cancelling coefficients, chains of implied integers. Node
  // limit 2000: about a third of the cases do not finish within 20000 nodes (p and q up to 1e9 in a congruence) and
  // are skipped either way, after a solve of ~1-4 s each. Seed 1230017, 300 cases (head of T-0123 / main 9ca9dd3):
  // at 20000 nodes 176 / 179 cases compared, 0 / 72 failed, 300 s a run; at 2000 175 / 177, 0 / 71, 12 s.
  run_scaled("near_parallel", 1230017u, [](std::mt19937& g) { return random_near_parallel_model(g); }, false, 2000);
}

TEST(presolve_random_scaled_free_columns_milps_match_no_presolve) {
  run_scaled("free_columns", 13690001u, [](std::mt19937& g) { return random_free_column_model(g); });
}

// What the family above is for: free_cols' first rule acts on at least half of its cases, scaled as the long fuzz scales
// them (MILP_FREE_COLS, T-1369).
TEST(presolve_free_columns_family_acts) {
  std::mt19937 rng(13690001u);
  const int cases = milp_test::sanitized_count(400, 40);
  int pivots = 0;
  for (int it = 0; it < cases; ++it) {
    const ScaledModel s = scale_model(random_free_column_model(rng), rng);
    MipProblem p;
    REQUIRE(MipProblem::from_model(s.m, &p));
    PresolveOptions opt;
    opt.free_cols = 3;
    Presolver pre;
    pre.run(p, opt, Logger(0));
    pivots += pre.stats().free_pivots > 0;
  }
  std::printf("  %d scaled cases: columns substituted in %d\n", cases, pivots);
  CHECK(pivots >= cases / 2);
}

TEST(presolve_int_slack_orig_takes_the_optimum_the_presolved_rows_lost) {
  // MILP_INT_SLACK_ORIG=1 (T-0161; scaled fuzz 1410003, the presolve-alone arm as the fuzz runs it). The optimum of
  // each model holds its rows only within the tolerance: in implint #10000 (5x9 -> 1x4) exactly, row 3 needs row 2's
  // 1e-6 (c1 moves by 1.3e-10). Presolve shifts i5 by its bound (the magnitude guard) and substitutes c1 out of row
  // 2 into row 3 (x 3656): row 2's tolerance is gone, and the presolved row misses the optimum by 6.1e-5. The
  // search finds it with i0 = 2 - 4e-11 buying that slack, and MILP_INT_SLACK refuses it (its rounded integers
  // break the row, and no repair: c3 is at its bound); presolve alone answered -18.5 for -23.5. #5104 (MAX) and
  // sparsify #10252 are the same shape: 8 for 10, INFEASIBLE for -18. With the switch the search offers the point
  // to SearchOptions::refused_check, which finds that its rounded integers hold the original rows with the
  // continuous columns re-solved, at its objective: the point is taken. The full pipeline (where only
  // refused_point_holds' re-solve without presolve kept the answer right) gives the same optimum with its integers
  // exactly integral (round_postsolved).
  struct Case {
    const char* file;
    int it;
    double opt;
  };
  const ScaledHelperBudget budget;
  const milp_test::ScopedEnv env("MILP_INT_SLACK_ORIG", "1");
  for (const Case& c : {Case{"t0161_implint10000.mps", 10000, -23.5}, Case{"t0161_implint5104.mps", 5104, 10.0},
                        Case{"t0161_sparsify10252.mps", 10252, -18.0}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    SolverParams params = scaled_params();
    const double tol = 1e-6 * std::max(1.0, std::abs(c.opt));
    const SolveResult b = presolved_solve(m, fuzz_options(c.it, -1, nullptr), params);
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  %s: presolve alone %s\n", c.file, to_string(b.status));
      continue;
    }
    if (!CHECK_NEAR(b.objective, c.opt, tol)) std::fprintf(stderr, "  %s: presolve alone\n", c.file);
    const double v = scaled_violation(m, b.x);
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  %s: violation %g (scaled)\n", c.file, v);
    params.presolve = true;
    const SolveResult r = solve(m, params);
    if (!CHECK(r.status == Status::Optimal && r.has_solution)) continue;
    if (!CHECK_NEAR(r.objective, c.opt, tol)) std::fprintf(stderr, "  %s: full pipeline\n", c.file);
    for (Index j = 0; j < m.num_cols(); ++j) {
      if (m.col_type[j] == VarType::Integer && !CHECK(r.x[j] == std::round(r.x[j]))) {
        std::fprintf(stderr, "  %s: column %d = %.17g\n", c.file, static_cast<int>(j), r.x[j]);
      }
    }
  }
}

TEST(presolve_polish_refusal_resolves_without_presolve) {
  // MILP_POLISH_RESOLVE=1 (T-0358; scaled fuzz tight_row 2165003 #5191 and 2240003 #2802, the full pipeline, with
  // MILP_REDUNDANT_ABS=1). The presolved search's incumbent profits from violations beyond their rounding (#5191: a row
  // 9.5e-7 beyond, 975 times its rounding; #2802: 1.8e-8, 18 times), and the final polish refuses its exact point
  // (MILP_FINAL_POLISH_EXACT: the optimum may lie between the bound and that point with other integers): OPTIMAL
  // -6.0038697 and -0.1090157, beyond the claimed gap of the exact optima -6.0009453 and -0.1090008. With the switch
  // the refusal re-solves without presolve, from the polished point, and that gives the exact optima. (#5191's
  // optimum by SCIP exact is -6.00089229212, its band's -6.00527239365: -6.0009453 is in band.) The test holds
  // MILP_SIDE_NEAREST off (the default until T-0611): with it on, r0's substituted side is its exact side and the
  // answer is the optimum (presolve_side_nearest_widens_a_side_its_record_leaves_tight).
  // #2802's exact optimum is -0.108995712409 (T-0398); -0.1090008147, what the re-solve gives, is in band (r0 missed
  // by a few ulps of its side of 1.09e8). Since MILP_INC_BELOW_BOUND's flip (T-0574) the presolved search's root
  // proves -0.108995712409 and LMIP's band points below it are re-solved to that, so the answer is the exact optimum
  // and no polish is refused: either answer is right (lo .. opt), the -0.1090157 of the refusal is not.
  struct Case {
    const char* file;
    double opt, lo;
  };
  const ScaledHelperBudget budget;
  const milp_test::ScopedEnv abs("MILP_REDUNDANT_ABS", "1");
  const milp_test::ScopedEnv on("MILP_POLISH_RESOLVE", "1");
  const milp_test::ScopedEnv nearest("MILP_SIDE_NEAREST", "0");
  for (const Case& c : {Case{"t0358_tight_row5191.mps", -6.00094531253, -6.00094531253},
                        Case{"t0358_tight_row2802.mps", -0.108995712409, -0.109000814737}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    SolverParams params = scaled_params();
    params.presolve = true;
    const SolveResult r = solve(m, params);
    if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
      std::fprintf(stderr, "  %s: %s\n", c.file, to_string(r.status));
      continue;
    }
    const double tol = 1e-6 * std::max(1.0, std::abs(c.opt));
    if (!CHECK(r.objective >= c.lo - tol && r.objective <= c.opt + tol)) {
      std::fprintf(stderr, "  %s: objective %.12g, right in [%.12g, %.12g]; the solve again with its log:\n", c.file,
                   r.objective, c.lo, c.opt);
      params.verbosity = 2;
      solve(m, params);
    }
    const double v = m.violation(r.x).max();
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  %s: violation %g\n", c.file, v);
  }
}

TEST(presolve_propagation_rounds_within_the_carried_allowance) {
  // Bound propagation rounds an integer's implied bound with the allowance the row carries (T-0132, scaled fuzz
  // sparsify 1077002 #11164, default settings). Row 2, an equation at 7.2e8, holds at the optimum within 3.5e-8;
  // aggregating x1 out of it puts 37732 times that into row 5 (carried 0.038). Propagating row 5 set
  // x6 <= floor(137.9...) = 137 while row 0's singleton says x6 = 138: INFEASIBLE for the optimum -14. The point is
  // judged as the scaled fuzz judges it: row 5 (|a_ij x_j| summing to 1.8e9) misses its side by 2.2e-3, 1.2e-12 of
  // that.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0132_sparsify11164.mps");
  const SolveResult b = presolved_solve(m, PresolveOptions{}, fuzz_params());
  REQUIRE(b.status == Status::Optimal && b.has_solution);
  const double e = excess_violation(m, b.x);
  if (!CHECK(e <= 0.0)) std::fprintf(stderr, "  violation %g beyond the allowance\n", e);
  CHECK_NEAR(b.objective, -14.0, 1e-6 * 14.0);
}

TEST(presolve_singleton_row_bound_widened_by_the_carry) {
  // A singleton row's continuous bound widened by the rounding its sides carry (PresolveOptions::singleton_carry,
  // MILP_SINGLETON_CARRY; T-0365). Scaled fuzz sparsify 3570001 #9077, default settings since MILP_AGG_PIVOT's flip
  // (T-0252; found by T-0363): sparsify does r1 += 2 r2 and r1 += -0.2252 r6 (r6 an equation at 2e9), probing fixes
  // x6 = 2, x4 = -67736564 and x2 = 0, and r1 becomes 0.00080015 x5 in [0.12499994, 2.12499994], its sides off by
  // 5.96e-8 (rounding of 8.4e-7 carried, 3.22e-6 with the tolerances). Applied as written, x5 <= 2655.75127813
  // while the optimum's x5 is 2655.7513543; with x5 held there the kept r6 (0.0135 x5 + 16.87 x1 = 35.853) needs
  // x1 = 1, and the presolved optimum was -35.25 for -47.25 (the optimum meets every row within 6.4e-15 in exact
  // arithmetic).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0365_sparsify9077.mps");
  const double opt = -47.25, off_obj = -35.25;
  const double tol = 1e-6 * 47.25;
  SolverParams params = scaled_params();
  for (const bool on : {false, true}) {
    // MILP_SIDE_EXACT and MILP_FIX_SIDE_EXACT (on by default since T-0413) each cure the case too: T-0413's four held
    // off, the off arm reads the case as found.
    PresolveOptions po = cures_off();
    po.singleton_carry = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
    if (!CHECK(on ? pre.stats().singleton_carry >= 1 : pre.stats().singleton_carry == 0)) {
      std::fprintf(stderr, "  switch %d: %lld singleton bounds widened\n", on, pre.stats().singleton_carry);
    }
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  switch %d: %s\n", on, to_string(b.status));
      continue;
    }
    const double v = scaled_violation(m, b.x);
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  switch %d: violation %g (scaled)\n", on, v);
    if (!on) {
      // Without the switch presolve cuts the optimum off. This documents the case, not a requirement: a later fix
      // elsewhere in presolve (sparsify's combinations, probing) may drop the check.
      if (!CHECK_NEAR(b.objective, off_obj, 1e-6 * 35.25)) std::fprintf(stderr, "  off: %.12g\n", b.objective);
      continue;
    }
    if (!CHECK_NEAR(b.objective, opt, tol)) std::fprintf(stderr, "  on: presolve alone %.12g\n", b.objective);
  }
  // The full pipeline at the default (the variable unset).
  const milp_test::ScopedEnv env("MILP_SINGLETON_CARRY", nullptr);
  params.presolve = true;
  const SolveResult r = solve(m, params);
  if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, opt, tol)) {
    std::fprintf(stderr, "  default: full pipeline %.12g\n", r.objective);
  }
  CHECK(PresolveOptions{}.singleton_carry);  // the default (on since T-0381; MILP_SINGLETON_CARRY=0 switches it off)
  CHECK(PresolveOptions::from_env().singleton_carry);
}

TEST(presolve_singleton_row_bound_rounded_outward) {
  // PresolveOptions::singleton_out (MILP_SINGLETON_OUT, T-0705; on by default since T-0938): a continuous column's bound
  // from a singleton row a x in [lo, hi] is the double nearest side / a where that is not inside the exact quotient, else
  // the next one outward; without the switch always the nearest. Whether x lies inside: the sign of a x - side, which
  // one FMA gives exactly.
  struct Result {
    double lb = 0.0, ub = 0.0;
    long long moved = 0, open = 0;
    bool kept = false;
  };
  auto run = [](double a, double lo, double hi, double xlb, double xub, bool on) {
    Builder b;
    const Index x = b.col(1.0, xlb, xub);
    const Index y = b.col(1.0, 0.0, 1e12), z = b.col(-1.0, 0.0, 1e12);
    b.row(lo, hi, {{x, a}});
    b.row(-kInf, 10.0, {{x, 1.0}, {y, 1.0}, {z, 1.0}});  // keeps x in the model
    PresolveOptions po = only(false, false, false, false, false);
    po.singleton_out = on;
    Presolver pre;
    Result r;
    const long long total = Presolver::singleton_out_total();
    if (!CHECK(pre.run(b.build(), po, kQuiet) == PresolveStatus::Reduced)) return r;
    r.moved = pre.stats().singleton_out;
    r.open = pre.stats().singleton_out_open;
    CHECK_EQ(Presolver::singleton_out_total() - total, r.moved);
    const Index rx = reduced_index(pre, x);
    if (rx >= 0) {
      r.kept = true;
      r.lb = pre.reduced().col_lb[rx];
      r.ub = pre.reduced().col_ub[rx];
    }
    return r;
  };
  // x inside the bound side / a, as the column's upper (lower) bound: by how much the sign of a x - side tells.
  auto inside = [](double a, double side, double x, bool upper) {
    const double d = std::fma(a, x, -side);
    return upper == (a > 0.0) ? d < 0.0 : d > 0.0;
  };
  int n_moved = 0, n_kept = 0;
  for (const double a : {3.0, 5.0, 7.0, 25.0, 49.0, 0.3, 4.0, 1e-3, -3.0, -5.0, -7.0, -25.0, -0.3, -4.0}) {
    for (const double s : {1.0, 2.0, 7.0, 0.9, 3599984.0, 1337591316.0, -1.0, -11.0, -3599984.0}) {
      const double s2 = s + std::abs(s);  // the row's other side: 2 s, or 0 (whose quotient, 0, is exact)
      const Result off = run(a, s, s2, -kInf, kInf, false), on = run(a, s, s2, -kInf, kInf, true);
      if (!CHECK(off.kept && on.kept)) continue;
      const double sl = a > 0.0 ? s : s2, su = a > 0.0 ? s2 : s;
      CHECK_EQ(off.moved, 0);
      CHECK_EQ(off.lb, sl / a);
      CHECK_EQ(off.ub, su / a);
      const bool il = inside(a, sl, off.lb, false), iu = inside(a, su, off.ub, true);
      const double want_lb = il ? std::nextafter(off.lb, -kInf) : off.lb;
      const double want_ub = iu ? std::nextafter(off.ub, kInf) : off.ub;
      if (!CHECK(on.lb == want_lb && on.ub == want_ub) || !CHECK_EQ(on.moved, (il ? 1 : 0) + (iu ? 1 : 0))) {
        std::fprintf(stderr, "  %g x in [%.17g, %.17g]: [%.17g, %.17g], moved %lld\n", a, s, s2, on.lb, on.ub,
                     on.moved);
      }
      CHECK(!inside(a, sl, on.lb, false) && !inside(a, su, on.ub, true));
      n_moved += static_cast<int>(on.moved);
      n_kept += 2 - static_cast<int>(on.moved);
    }
  }
  CHECK(n_moved >= 50 && n_kept >= 50);  // both kinds were seen
  const double third = 1.0 / 3.0;        // below the exact quotient
  // The column's own bound is tighter than either: nothing to move, nothing counted.
  {
    const Result on = run(3.0, -kInf, 1.0, 0.0, 0.25, true);
    CHECK_EQ(on.ub, 0.25);
    CHECK_EQ(on.moved, 0);
  }
  // The unmoved bound closes the domain at the column's own lower bound; the moved one leaves one ulp open (counted).
  {
    const Result off = run(3.0, -kInf, 1.0, third, 1.0, false), on = run(3.0, -kInf, 1.0, third, 1.0, true);
    CHECK(!off.kept);
    CHECK_EQ(off.open, 0);
    CHECK(on.kept);
    CHECK_EQ(on.lb, third);
    CHECK_EQ(on.ub, std::nextafter(third, kInf));
    CHECK_EQ(on.moved, 1);
    CHECK_EQ(on.open, 1);
  }
  // An equation fixes the column at the nearest double, with the switch too.
  for (const bool on : {false, true}) {
    const Result r = run(3.0, 1.0, 1.0, 0.0, 1.0, on);
    CHECK(!r.kept);
    CHECK_EQ(r.moved, 0);
  }
  CHECK(PresolveOptions{}.singleton_out);  // on by default since T-0938
  milp_test::ScopedEnv env("MILP_SINGLETON_OUT", nullptr);
  CHECK(PresolveOptions::from_env().singleton_out);
  env.set("MILP_SINGLETON_OUT", "1");
  CHECK(PresolveOptions::from_env().singleton_out);
  env.set("MILP_SINGLETON_OUT", "0");
  CHECK(!PresolveOptions::from_env().singleton_out);
}

TEST(presolve_singleton_row_bound_rounded_outward_keeps_the_optimum) {
  // T-0705, reduced from T-0693's chain family; the optimum of both is 0 (exact arithmetic). chain144, 3 x 3:
  // 25 x2 <= 3599984 gives x2 <= 143999.36 - 1.4e-11, dual fixing puts x2 there, and 100 x2 + 2.98e-7 x1 =
  // 14399936.000007749 then needs x1 = 26.0046875 where the optimum has 26, the largest x1 with the binary x0 = 0.
  // chain982: x0 <= 1337591316 / 7, and the substitution of x0 carries the quotient's rounding into x3's row. With
  // the switch presolve keeps the optimum, with singleton_carry, agg_round (on by default) or without them; the
  // off arm (objective 1) documents the cases, not a requirement: a later cure may drop it. Arms 0 to 3 have the
  // defaults before T-0830 (the control); arm 4, the other defaults as shipped with the switch off: MILP_FIXED_VALUE_ERR
  // (T-0830's group) cures chain144, chain982 stays at 1; arm 5, as shipped (the switch on since T-0938).
  for (const char* name : {"t0705_chain144.mps", "t0705_chain982.mps"}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
    const bool cured = std::string(name) == "t0705_chain144.mps";
    // off; on; on without agg_round; on without singleton_carry; off, the others as shipped; as shipped
    for (const int arm : {0, 1, 2, 3, 4, 5}) {
      PresolveOptions po = arm < 4 ? before_t0830() : PresolveOptions{};
      if (arm < 5) po.singleton_out = arm > 0 && arm < 4;
      if (arm == 2) po.agg_round = false;
      if (arm == 3) po.singleton_carry = false;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      const PresolveStatus ps = pre.run(p, po, kQuiet);
      CHECK(ps == PresolveStatus::Reduced);
      if (!CHECK(po.singleton_out ? pre.stats().singleton_out >= 1 : pre.stats().singleton_out == 0)) {
        std::fprintf(stderr, "  %s arm %d: %lld bounds moved\n", name, arm, pre.stats().singleton_out);
      }
      const SolveResult r = presolved_solve(m, po, fuzz_params());
      if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
        std::fprintf(stderr, "  %s arm %d: %s\n", name, arm, to_string(r.status));
        continue;
      }
      if (!CHECK_NEAR(r.objective, po.singleton_out || (arm == 4 && cured) ? 0.0 : 1.0, 1e-6)) {
        std::fprintf(stderr, "  %s arm %d: %.12g\n", name, arm, r.objective);
      }
    }
  }
  // Together with singleton_carry: T-0365's case, whose bound both move, keeps its optimum.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0365_sparsify9077.mps");
  PresolveOptions po = cures_off();
  po.singleton_out = true;
  const SolveResult r = presolved_solve(m, po, scaled_params());
  REQUIRE(r.status == Status::Optimal && r.has_solution);
  CHECK_NEAR(r.objective, -47.25, 1e-6 * 47.25);
}

TEST(presolve_singleton_row_int_kept_while_an_end_misses_it) {
  // PresolveOptions::singleton_int (MILP_SINGLETON_INT, T-0809; off): a singleton row on an integer column stays beside
  // the bound it gives while an end of the column's domain misses it by more than feas_tol. 1000 x >= 1e12 + 0.5 gives
  // x >= 1e9 (the rounding allows 1e-12 of the bound), which misses the row by 0.5.
  struct Result {
    double lb = 0.0, ub = 0.0;
    Index rows = -1;
    long long kept = 0;
  };
  auto run = [](double a, double lo, double hi, double xlb, double xub, bool integer, bool on) {
    Builder b;
    const Index x = b.col(1.0, xlb, xub, integer);
    const Index y = b.col(1.0, 0.0, 1e12), z = b.col(-1.0, 0.0, 1e12);
    b.row(lo, hi, {{x, a}});
    b.row(-kInf, 1e10, {{x, 1.0}, {y, 1.0}, {z, 1.0}});  // keeps x in the model
    PresolveOptions po = only(false, false, false, false, false);
    po.singleton_int = on;
    Presolver pre;
    Result r;
    const long long total = Presolver::singleton_int_total();
    if (!CHECK(pre.run(b.build(), po, kQuiet) == PresolveStatus::Reduced)) return r;
    r.kept = pre.stats().singleton_int;
    CHECK_EQ(Presolver::singleton_int_total() - total, r.kept);
    CHECK_EQ(pre.stats().singleton_int_again, 0);
    r.rows = pre.reduced().num_rows();
    const Index rx = reduced_index(pre, x);
    if (rx >= 0) r.lb = pre.reduced().col_lb[rx], r.ub = pre.reduced().col_ub[rx];
    return r;
  };
  struct Case {
    double a, lo, hi, xlb, xub, lb, ub;
    bool kept;
  };
  const double s = 1e12;
  for (const Case& c : {Case{1000.0, s + 0.5, kInf, 0.0, 2e9, 1e9, 2e9, true},       // the lower end misses the lower side
                        Case{-1000.0, -kInf, -s - 0.5, 0.0, 2e9, 1e9, 2e9, true},    // the same row, negated
                        Case{1000.0, -kInf, s - 0.5, 0.0, 2e9, 0.0, 1e9, true},      // the upper end, the upper side
                        Case{-1000.0, -s + 0.5, kInf, 0.0, 2e9, 0.0, 1e9, true},     // the same row, negated
                        Case{1000.0, s, kInf, 0.0, 2e9, 1e9, 2e9, false},            // met exactly
                        Case{1.0, 3.0 + 5e-7, kInf, 0.0, 9.0, 3.0, 9.0, false},      // missed within feas_tol
                        Case{1000.0, s + 900.0, kInf, 0.0, 2e9, 1e9 + 1, 2e9, false},  // rounded up: no end misses it
                        Case{1000.0, s + 0.5, kInf, 1e9 + 1, 2e9, 1e9 + 1, 2e9, false}}) {  // the column's own bound
    const Result off = run(c.a, c.lo, c.hi, c.xlb, c.xub, true, false), on = run(c.a, c.lo, c.hi, c.xlb, c.xub, true, true);
    const bool ok = CHECK(off.lb == c.lb && off.ub == c.ub && off.rows == 1 && off.kept == 0) &&
                    CHECK(on.lb == c.lb && on.ub == c.ub && on.rows == (c.kept ? 2 : 1) && on.kept == (c.kept ? 1 : 0));
    if (!ok) {
      std::fprintf(stderr, "  %g x in [%.17g, %.17g]: off [%.17g, %.17g] %d rows, on [%.17g, %.17g] %d rows, %lld kept\n",
                   c.a, c.lo, c.hi, off.lb, off.ub, static_cast<int>(off.rows), on.lb, on.ub, static_cast<int>(on.rows),
                   on.kept);
    }
    // A continuous column: the bound is the row, whatever the switch.
    const Result cont = run(c.a, c.lo, c.hi, c.xlb, c.xub, false, true);
    CHECK(cont.rows == 1 && cont.kept == 0);
  }
  CHECK(!PresolveOptions{}.singleton_int);  // off by default
  milp_test::ScopedEnv env("MILP_SINGLETON_INT", nullptr);
  CHECK(!PresolveOptions::from_env().singleton_int);
  env.set("MILP_SINGLETON_INT", "1");
  CHECK(PresolveOptions::from_env().singleton_int);
  env.set("MILP_SINGLETON_INT", "0");
  CHECK(!PresolveOptions::from_env().singleton_int);
}

TEST(presolve_singleton_row_int_keeps_the_optimum) {
  // T-0809, scaled lift_round 8040002 #691, 8040003 #33 and 77299 #1217 (T-0808, T-0817): a singleton row on a binary
  // (1.239e8 lw1 >= 6.91e-6 in #691) has a carry of 0.002 and more, the bound rounds to 0, the row goes, and the
  // presolved optimum takes the binary at 0: 2.54 for 8.37. With the switch the row stays and the optimum is the
  // model's; #691 and #1217 need redundant_abs beside it, without which the row goes as redundant within 1e-9 of its
  // side (6.5e8). The arm without the switches documents the cases, not a requirement: a later cure may drop it. Arms
  // 0 to 3 have the defaults before T-0830 (the control), 4 to 7 the shipped ones, with which #691 needs no
  // redundant_abs either.
  struct Case {
    const char* file;
    double opt;
    bool alone;    // cured without redundant_abs
    bool shipped;  // so with the defaults since T-0830
  };
  for (const Case& c : {Case{"t0809_lift_round691.mps", 8.36955268452, false, true},
                        Case{"t0809_lift_round33.mps", 1.39827474928, true, true},
                        Case{"t0809_lift_round1217.mps", 7.16943557537, false, false}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    for (const int arm : {0, 1, 2, 3, 4, 5, 6, 7}) {  // bit 0: singleton_int, bit 1: redundant_abs, bit 2: shipped
      PresolveOptions po = arm & 4 ? PresolveOptions{} : before_t0830();
      po.singleton_int = (arm & 1) != 0;
      po.redundant_abs = (arm & 2) != 0;
      const SolveResult r = presolved_solve(m, po, scaled_params());
      if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
        std::fprintf(stderr, "  %s arm %d: %s\n", c.file, arm, to_string(r.status));
        continue;
      }
      const double v = m.violation(r.x).max();
      const bool right = (arm & 3) == 3 || ((arm & 3) == 1 && (c.alone || ((arm & 4) && c.shipped)));
      if (!CHECK(right ? v <= 1e-6 : v > 1e-6) ||
          !CHECK(right == (std::abs(r.objective - c.opt) <= 1e-6 * std::max(1.0, std::abs(c.opt))))) {
        std::fprintf(stderr, "  %s arm %d: %.12g, violation %g\n", c.file, arm, r.objective, v);
      }
    }
  }
}

TEST(presolve_singleton_row_int_gives_no_infeasible_verdict) {
  // A row that singleton_int keeps is missed by less than the tolerance carried into it, so "infeasible" is no proof
  // (T-0116, T-0809). Presolver::run: 1000 x >= 1e12 + 0.5 keeps its row, then x + y <= 1e9 fixes x = 1e9, which misses
  // it by 0.5: presolved again without the switch, the same reduced problem as without it.
  Builder b;
  const Index x = b.col(1.0, 0.0, 2e9, true), y = b.col(1.0, 0.0, 1e9), z = b.col(-1.0, 0.0, 10.0);
  b.row(1e12 + 0.5, kInf, {{x, 1000.0}});
  b.row(-kInf, 1e9, {{x, 1.0}, {y, 1.0}});
  b.row(-kInf, 5.0, {{z, 1.0}, {y, 1.0}});
  const MipProblem p = b.build();
  for (const bool on : {false, true}) {
    PresolveOptions po = only(true, false, false, false, false);
    po.redundant_abs = true;
    po.singleton_int = on;
    Presolver pre;
    const long long total = Presolver::singleton_int_total();
    const PresolveStatus ps = pre.run(p, po, kQuiet);
    const long long n = Presolver::singleton_int_total() - total;
    if (!CHECK(ps == PresolveStatus::Reduced) || !CHECK(pre.stats().singleton_int_again == (on ? 1 : 0)) ||
        !CHECK(n == (on ? 1 : 0)) || !CHECK_EQ(pre.stats().singleton_int, 0)) {
      std::fprintf(stderr, "  switch %d: status %d, again %lld, %lld kept\n", on, static_cast<int>(ps),
                   pre.stats().singleton_int_again, n);
    }
  }
  // The search: scaled lift_round 8040003 #4050 (optimum 0.4947; feasible within the rows' tolerance only). The reduced
  // problem with the row kept (2.46 lb1 >= 1.78e-6, carry 1e-6) is infeasible; the solver solves again without presolve.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0809_lift_round4050.mps");
  PresolveOptions po;
  po.singleton_int = true;
  const SolveResult alone = presolved_solve(m, po, scaled_params());
  CHECK(alone.status == Status::Infeasible);  // the premise; a later fix elsewhere in presolve may drop the check
  for (const char* abs : {"0", "1"}) {
    const milp_test::ScopedEnv e1("MILP_SINGLETON_INT", "1"), e2("MILP_REDUNDANT_ABS", abs);
    SolverParams params = scaled_params();
    params.presolve = true;
    const SolveResult r = solve(m, params);
    if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
      std::fprintf(stderr, "  MILP_REDUNDANT_ABS=%s: %s\n", abs, to_string(r.status));
      continue;
    }
    CHECK_NEAR(r.objective, 0.4947210169, 1e-6);
  }
}

TEST(presolve_shifted_row_keeps_the_slack_of_its_magnitude) {
  // A row from which the magnitude guard's shift takes a term a s keeps propagation's slack of 1e-12 of it as an
  // allowance (scaled fuzz near_parallel 1230101 #10788, default settings). Equation r1 (side 2e9) misses the optimum
  // by 7.9e-6, 1e-13 of its magnitude 4e9 (exact as the scaled fuzz judges); the integer v2 in [727189929, 727189932]
  // is shifted by 727189929 (r1's side to -45), x5 substituted out of r1 into link11 (x 20543) and x4 aggregated out
  // of link11 leave r7 a singleton row on v2 that missed its side by 6.8e-6 at v2 = 0 against feas_tol plus a carried
  // 4.6e-6: v2 >= 1, while r0 says v2 = 0, so INFEASIBLE for the optimum -2.8745 (since T-0115, before any release).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0132_near_parallel10788.mps");
  const long long shifts = g_stats.mag_shifts;
  const SolveResult b = presolved_solve(m, PresolveOptions{}, fuzz_params());
  CHECK(g_stats.mag_shifts == shifts + 1);  // the case's premise: v2 was shifted
  REQUIRE(b.status == Status::Optimal && b.has_solution);
  const double e = excess_violation(m, b.x);
  if (!CHECK(e <= 0.0)) std::fprintf(stderr, "  violation %g beyond the allowance\n", e);
  CHECK_NEAR(b.objective, -2.874491793247121, 1e-6 * 2.874491793247121);
}

TEST(presolve_continuous_bound_not_applied_within_the_carry) {
  // A continuous column's implied bound is not applied when the row's carried allowance reaches the old bound
  // (PresolveOptions::carry_gain, MILP_PRESOLVE_CARRY_GAIN; T-0362). Scaled fuzz lift_round 3580003 #6683, default
  // settings (T-0361): sparsify combines r0 twice with the equation link8 (ly2 - 351173556.1 lw1 = 1.27e8, lw1 =
  // 1 - lb2 by probing), which probing lifts r0 parallel to in between, and leaves 1.6556e-17 ly2 <= 2.12e-9 with a
  // carry of 1.58e-6. Propagated, it gave ly2 <= 1.28e8 (the optimum's ly2 is 4.78e8, within the carry's 9.5e10);
  // link8 then fixed lb2 = 1 and r2 lw2 = 1, and the presolved model's optimum was 58.745 (exactly feasible in the
  // model, so the postsolve check passed it) for 33.918 (SCIP; a brute force over the 16 binary combinations).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0362_lift_round6683.mps");
  const double opt = 33.9179740248685, off_obj = 58.7453785308;
  const double tol = 1e-6 * opt;
  SolverParams params = scaled_params();
  for (const bool on : {false, true}) {
    PresolveOptions po;
    po.carry_gain = on;
    po.lift_carry = false;  // on by default since T-0476, it cures the case too: no lift, no remnant row
    po.sparsify_parallel = false;  // on by default since T-0552, it cures the case too: the remnant row is not made
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
    if (!CHECK(on ? pre.stats().carry_skipped >= 1 : pre.stats().carry_skipped == 0)) {
      std::fprintf(stderr, "  switch %d: %lld bounds not applied\n", on, pre.stats().carry_skipped);
    }
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  switch %d: %s\n", on, to_string(b.status));
      continue;
    }
    const double v = scaled_violation(m, b.x);
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  switch %d: violation %g (scaled)\n", on, v);
    if (!on) {
      // Without the switch presolve cuts the optimum off. This documents the case, not a requirement: a later fix
      // elsewhere in presolve (sparsify's combinations) may drop the check.
      if (!CHECK_NEAR(b.objective, off_obj, 1e-6 * off_obj)) std::fprintf(stderr, "  off: %.12g\n", b.objective);
      continue;
    }
    if (!CHECK_NEAR(b.objective, opt, tol)) std::fprintf(stderr, "  on: presolve alone %.12g\n", b.objective);
  }
  // The full pipeline at the default (the variable unset).
  const milp_test::ScopedEnv env("MILP_PRESOLVE_CARRY_GAIN", nullptr);
  params.presolve = true;
  const SolveResult r = solve(m, params);
  if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, opt, tol)) {
    std::fprintf(stderr, "  default: full pipeline %.12g\n", r.objective);
  }
  CHECK(PresolveOptions{}.carry_gain);  // the default (on since T-0381; MILP_PRESOLVE_CARRY_GAIN=0 switches it off)
  CHECK(PresolveOptions::from_env().carry_gain);
}

TEST(presolve_lift_skips_a_row_redundant_within_its_carry) {
  // Probing does not lift a row whose max activity is within row_tol (feas_tol and the carried rounding) of its side
  // (PresolveOptions::lift_carry, MILP_LIFT_CARRY; T-0378), with lift_live on or off. Scaled fuzz lifting 3620003
  // #2226 (max, optimum -1; T-0368): fixing o1 = -392403115 leaves r9 = 6.7957 b7 + 5.0968 b4 <= 11.8925321102,
  // 1.19e-7 tighter than the exact side (carry 1.78e-6), and its max activity 5.45e-8 above it. Two lifts made it
  // 5.69e-8 b7 + 5.55e-8 b4 <= 5.79e-8 ("not both"), dominated columns fixed b7 = 0, and presolve answered -3 (the
  // -1 point b7 = b4 = 1 meets every row exactly). Wrong since v0.15.2 or earlier, presolve alone and the full
  // pipeline, at every thread count.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0378_lifting2226.mps");
  const double opt = -1.0, off_obj = -3.0;
  const double tol = 1e-6;
  SolverParams params = scaled_params();
  for (const bool live : {false, true})
  for (const bool on : {false, true}) {
    PresolveOptions po = cures_off();  // MILP_FIX_SIDE_EXACT cures the case too: T-0413's four held off
    po.lift_live = live;
    po.lift_carry = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
    if (!CHECK(on ? pre.stats().probing_lift_carry >= 1 : pre.stats().probing_lift_carry == 0)) {
      std::fprintf(stderr, "  live %d, switch %d: %lld lifts refused\n", live, on, pre.stats().probing_lift_carry);
    }
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  live %d, switch %d: %s\n", live, on, to_string(b.status));
      continue;
    }
    const double v = scaled_violation(m, b.x);
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  live %d, switch %d: violation %g (scaled)\n", live, on, v);
    if (!on) {
      // Without the switch presolve cuts the optimum off. This documents the case, not a requirement: a later fix
      // elsewhere in presolve may drop the check.
      if (!CHECK_NEAR(b.objective, off_obj, tol)) std::fprintf(stderr, "  live %d, off: %.12g\n", live, b.objective);
      continue;
    }
    if (!CHECK_NEAR(b.objective, opt, tol)) std::fprintf(stderr, "  live %d, on: presolve alone %.12g\n", live, b.objective);
  }
  // The full pipeline at the default (where MILP_FIX_SIDE_EXACT cures the case too), and with T-0413's four off, where
  // the default lift_carry alone cures it.
  params.presolve = true;
  for (const bool alone : {false, true}) {
    milp_test::ScopedEnv env;
    set_cures(env, alone ? "0" : nullptr);
    env.set("MILP_LIFT_CARRY", nullptr);
    const SolveResult r = solve(m, params);
    if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, opt, tol)) {
      std::fprintf(stderr, "  %s: full pipeline %.12g\n", alone ? "alone" : "default", r.objective);
    }
  }
  CHECK(PresolveOptions{}.lift_carry);  // the default (on since T-0476; MILP_LIFT_CARRY=0 switches it off)
  const milp_test::ScopedEnv unset("MILP_LIFT_CARRY", nullptr);  // the test run's environment may set it
  CHECK(PresolveOptions::from_env().lift_carry);
}

TEST(presolve_lift_skips_a_row_redundant_but_for_an_equation_side_rounding) {
  // The switch of the previous test (PresolveOptions::lift_carry, MILP_LIFT_CARRY) at its default, on another model:
  // scaled fuzz sparsify 4730001 #5911 (max, optimum 28.3375; T-0474). MILP_SIDE_EXACT moves a merged equation's side
  // by one ulp at 2e9, sparsify adds the equation to r1, whose side becomes -2.9999999851 for the exact -3, and x3 =
  // x9 leaves r1 as -2 x9 - x1 >= -2.9999999851: redundant but for 1.49e-8. Two lifts made it -1.55e-8 x9 - 1.51e-8
  // x1 >= -1.57e-8 ("not both"), and the optimum has both at 1: 25.3375 at every thread count. Without
  // MILP_SIDE_EXACT (the default but from T-0413 to T-0519) the side is -3 by luck; the lift's fault is older. So the
  // test runs with MILP_SIDE_EXACT on, and the full pipeline as shipped too.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0476_sparsify5911.mps");
  const double opt = 28.3375000002, off_obj = 25.3375000002;
  const double tol = 1e-6 * opt;
  SolverParams params = scaled_params();
  for (const bool on : {false, true}) {
    PresolveOptions po;
    po.side_exact = true;
    po.lift_carry = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
    // Which lifts the rounding asks for is the platform's; the refusals are pinned where the case was found.
#if defined(__aarch64__)
    if (!CHECK(on ? pre.stats().probing_lift_carry >= 1 : pre.stats().probing_lift_carry == 0)) {
      std::fprintf(stderr, "  switch %d: %lld lifts refused\n", on, pre.stats().probing_lift_carry);
    }
#endif
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  switch %d: %s\n", on, to_string(b.status));
      continue;
    }
    const double v = scaled_violation(m, b.x);
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  switch %d: violation %g (scaled)\n", on, v);
    // Without the switch presolve cuts the optimum off where the ulp falls as above. This documents the case, not a
    // requirement: a later fix elsewhere in presolve may drop the check.
#if defined(__aarch64__)
    const bool right = std::abs(b.objective - (on ? opt : off_obj)) <= tol;
#else
    const bool right = std::abs(b.objective - opt) <= tol || (!on && std::abs(b.objective - off_obj) <= tol);
#endif
    if (!CHECK(right)) std::fprintf(stderr, "  switch %d: presolve alone %.12g\n", on, b.objective);
  }
  // The full pipeline with the lift's default, MILP_SIDE_EXACT on and at its default, at one thread and at four.
  const milp_test::ScopedEnv unset("MILP_LIFT_CARRY", nullptr);
  params.presolve = true;
  for (const char* side : {"1", static_cast<const char*>(nullptr)}) {
    const milp_test::ScopedEnv env("MILP_SIDE_EXACT", side);
    for (const int threads : {1, 4}) {
      params.threads = threads;
      const SolveResult r = solve(m, params);
      if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, opt, tol)) {
        std::fprintf(stderr, "  side_exact %s, %d threads: full pipeline %.12g\n", side ? side : "unset", threads,
                     r.objective);
      }
    }
  }
}

TEST(presolve_parallel_rows_with_crossed_sides_kept_when_exact_sides_do_not_cross) {
  // Parallel rows whose stored sides cross are merged into the midpoint equation only when their exact sides cross
  // too (PresolveOptions::parallel_cross, MILP_PARALLEL_CROSS; T-0372). Scaled fuzz covering 2240002 #1777, default
  // settings (T-0369): the dual bound y1 <= 11279.852052833716 (link9 at x5 = 1) and coefficient tightening of
  // link9's x5 entry (-5.8834 -> -2.3009860319) leave link8 (x5 -2.300986022550362, >= -0.25362200627) and link9
  // (x5 -2.3009860319, <= -0.25362201357) with y1 entries 1.815e-4 each: parallel at lambda 1 - 4.1e-9, which leaves
  // 7.4e-13 y1 out of the merged row (up to 8.3e-9 over y1's bounds). Their stored sides cross by 6.3e-9, their exact
  // sides do not (-8.3e-9 below): at x5 = 1 the two rows leave y1 a band of 1.1e-5 (11279.852041553 to
  // 11279.852052834). The midpoint equation needs y1 = 11279.85207 there, 1.7e-5 above its bound (3.1e-9 in row
  // units): tolerance-feasible only, a root MIR cut cut the optimum by 0.526 and x5 went to 0: 26.602 for 22.602
  // (SCIP, HiGHS and popso without presolve agree on 22.602).
  // MILP_CUT_ROWTOL=128 (the default since T-0442) cures the case too, at the cut: held off.
  const milp_test::ScopedEnv exact_cuts("MILP_CUT_ROWTOL", "0");
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0372_covering1777.mps");
  const double opt = 22.6019720597, off_obj = 26.6019720597;
  const double tol = 1e-6 * opt;
  SolverParams params = scaled_params();
  for (const bool on : {false, true}) {
    // MILP_PARALLEL_CARRY (on by default since T-0413) cures the case too (the next test): T-0413's four held off,
    // the test reads MILP_PARALLEL_CROSS alone.
    PresolveOptions po = cures_off();
    po.parallel_cross = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
    if (!CHECK(on ? pre.stats().parallel_kept >= 1 : pre.stats().parallel_kept == 0)) {
      std::fprintf(stderr, "  switch %d: %lld pairs kept apart\n", on, pre.stats().parallel_kept);
    }
    const SolveResult b = presolved_solve(m, po, params);
    // MILP_ROOT_CONTRADICT (the default since T-0659; read once per process, so not set here): without the switch
    // the search's 26.602 contradicts its own verdict and is not given as OPTIMAL: NUMERIC instead.
    if (!on && b.status == Status::NumericalError && root_contradict_enabled()) continue;
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  switch %d: %s\n", on, to_string(b.status));
      continue;
    }
    const double v = scaled_violation(m, b.x);
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  switch %d: violation %g (scaled)\n", on, v);
    if (!on) {
      // Without the switch the merged row cuts the optimum off. This documents the case, not a requirement: a later
      // fix elsewhere (the cut's or the dual bound's) may drop the check.
      if (!CHECK_NEAR(b.objective, off_obj, 1e-6 * off_obj)) std::fprintf(stderr, "  off: %.12g\n", b.objective);
      continue;
    }
    if (!CHECK_NEAR(b.objective, opt, tol)) std::fprintf(stderr, "  on: presolve alone %.12g\n", b.objective);
  }
  // The full pipeline takes the switch from the environment, at one thread and at four, T-0413's four held off as
  // above.
  params.presolve = true;
  milp_test::ScopedEnv carry_off;
  set_cures(carry_off, "0");
  for (const int threads : {1, 4}) {
    params.threads = threads;
    {
      const milp_test::ScopedEnv env("MILP_PARALLEL_CROSS", "1");
      const SolveResult r = solve(m, params);
      if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, opt, tol)) {
        std::fprintf(stderr, "  on, %d threads: full pipeline %.12g\n", threads, r.objective);
      }
    }
    const milp_test::ScopedEnv env("MILP_PARALLEL_CROSS", "0");
    const SolveResult r = solve(m, params);
    if (r.status == Status::NumericalError && root_contradict_enabled()) continue;  // as above (MILP_ROOT_CONTRADICT)
    if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, off_obj, 1e-6 * off_obj)) {
      std::fprintf(stderr, "  off, %d threads: full pipeline %.12g\n", threads, r.objective);
    }
  }
  CHECK(!PresolveOptions{}.parallel_cross);  // the default (off)
}

TEST(presolve_parallel_rows_side_from_the_dropped_row_carries_its_rounding) {
  // A side that the merge of two parallel rows takes from the dropped row is given back the rounding by which the
  // dropped row's exact side lies beyond it, up to keep's side (PresolveOptions::parallel_carry, MILP_PARALLEL_CARRY;
  // T-0396). Scaled fuzz structured 3860001 #2759, a maximisation, default settings (T-0394): c4 = 237413339.16 is
  // fixed into r5 = 8.424126456499213 (b0 + b2 + b3 + b5 + c4 + p1) <= 2e9, whose side for b3 + b5 is then
  // 8.4241263866424561, 7e-8 below the exact 8.4241264565 (the rounding at 2e9). Parallel rows merge r5 into
  // r6 = 16332.646977041655 (b3 + b5) <= 16332.646977041655 (lambda 5.2e-4) and took r5's side as the tighter:
  // 16332.646841603786, 1.35e-4 short. b5 = 1, tight on both exact rows, missed the merged row by 8e-9 relative and
  // the optimum went: 9 for 10 (popso without presolve: 10, the point b1 = b4 = b5 = c5 = 1 exactly feasible).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0396_structured2759.mps");
  const double opt = 10.0, off_obj = 9.0;
  const double tol = 1e-6 * opt;
  SolverParams params = scaled_params();
  for (const bool on : {false, true}) {
    // MILP_FIX_SIDE_EXACT cures the case too: T-0413's other three held off, the test reads MILP_PARALLEL_CARRY alone.
    PresolveOptions po = cures_off();
    po.parallel_carry = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
    if (!CHECK(on ? pre.stats().parallel_carry >= 1 : pre.stats().parallel_carry == 0)) {
      std::fprintf(stderr, "  switch %d: %lld sides given back their rounding\n", on, pre.stats().parallel_carry);
    }
    CHECK(pre.stats().parallel_rows >= 1);
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  switch %d: %s\n", on, to_string(b.status));
      continue;
    }
    const double v = scaled_violation(m, b.x);
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  switch %d: violation %g (scaled)\n", on, v);
    if (!on) {
      // Without the switch the merged row cuts the optimum off. This documents the case, not a requirement: a later
      // fix elsewhere may drop the check.
      if (!CHECK_NEAR(b.objective, off_obj, 1e-6 * opt)) std::fprintf(stderr, "  off: %.12g\n", b.objective);
      continue;
    }
    if (!CHECK_NEAR(b.objective, opt, tol)) std::fprintf(stderr, "  on: presolve alone %.12g\n", b.objective);
  }
  // The full pipeline takes the switch from the environment, at one thread and at four: at the default (the four
  // variables unset), with MILP_PARALLEL_CARRY=1 alone, and with all four at 0.
  params.presolve = true;
  for (const int threads : {1, 4}) {
    params.threads = threads;
    for (const bool alone : {false, true}) {
      milp_test::ScopedEnv env;
      set_cures(env, alone ? "0" : nullptr);
      if (alone) env.set("MILP_PARALLEL_CARRY", "1");
      const SolveResult r = solve(m, params);
      if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, opt, tol)) {
        std::fprintf(stderr, "  %s, %d threads: full pipeline %.12g\n", alone ? "alone" : "default", threads,
                     r.objective);
      }
    }
    milp_test::ScopedEnv env;
    set_cures(env, "0");
    const SolveResult r = solve(m, params);
    if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, off_obj, 1e-6 * opt)) {
      std::fprintf(stderr, "  off, %d threads: full pipeline %.12g\n", threads, r.objective);
    }
  }
  // The rule cures T-0372's crossed sides too (scaled_covering 2240002 #1777, the previous test), alone: drop's
  // lower side -0.2536220073 given back its rounding -8.3e-9 no longer crosses keep's upper side -0.2536220136, and
  // the rows merge into the range between them instead of the midpoint equation (22.602, not 26.602).
  {
    const Model m1777 = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0372_covering1777.mps");
    PresolveOptions po = cures_off();
    po.parallel_carry = true;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m1777, &p));
    Presolver pre;
    REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
    CHECK(pre.stats().parallel_carry >= 1 && pre.stats().parallel_kept == 0);
    const SolveResult b = presolved_solve(m1777, po, scaled_params());
    if (CHECK(b.status == Status::Optimal && b.has_solution)) {
      CHECK(scaled_violation(m1777, b.x) <= 1e-6);
      if (!CHECK_NEAR(b.objective, 22.6019720597, 1e-6 * 22.6019720597)) std::fprintf(stderr, "  #1777: %.12g\n", b.objective);
    }
  }
  CHECK(PresolveOptions{}.parallel_carry);  // the default (on since T-0413; MILP_PARALLEL_CARRY=0 switches it off)
  const milp_test::ScopedEnv unset("MILP_PARALLEL_CARRY", nullptr);  // the test run's environment may set it
  CHECK(PresolveOptions::from_env().parallel_carry);
}

TEST(presolve_parallel_rows_given_back_side_rounded_outward) {
  // parallel_carry's given-back side, drop's side plus its rounding in keep's units, is rounded outward
  // (PresolveOptions::parallel_carry_out, MILP_PARALLEL_CARRY_OUT; T-0873, on since T-0938). Scaled fuzz slack 8670201
  // #4620 (T-0871): drop's lower side -419867983.02652907 with rounding -8.3e-8 is exactly -419867983.0265291527, and
  // the nearest double, -419867983.02652913, is 2.4e-8 inside it. That is 3e-4 of y1 at its coefficient 7.9e-5, and the
  // presolved optimum is 8.49e-6 for the model's 4.12e-6 on arm64 (exact rational; the band's, rows and bounds relaxed
  // by 1e-6, is -6.73e-5). With the switch the side is the next double out and the answer is in the band (-1.4e-11, as
  // without presolve) on every platform.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0873_slack4620.mps");
  const double opt = 4.116997679169752e-06, band = -6.729689474295254e-05;
  // Right: feasible within 1e-6 (scaled), no worse than the optimum by more than 1e-6, no better than the band's.
  const auto right = [&](const SolveResult& r) {
    return r.status == Status::Optimal && r.has_solution && scaled_violation(m, r.x) <= 1e-6 && r.objective <= opt + 1e-6 &&
           r.objective >= band - 1e-9;
  };
  double side[2] = {0.0, 0.0};
  for (const bool on : {false, true}) {
    PresolveOptions po;
    po.parallel_carry_out = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    const long long total = Presolver::parallel_carry_out_total();
    REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
    const long long n = Presolver::parallel_carry_out_total() - total;
    if (!CHECK(pre.stats().parallel_carry == 1 && pre.stats().parallel_rows == 1) ||
        !CHECK(pre.stats().parallel_carry_out == (on ? 1 : 0) && n == pre.stats().parallel_carry_out) ||
        !CHECK_EQ(pre.reduced().num_rows(), 1)) {
      std::fprintf(stderr, "  switch %d: %lld given back, %lld rounded outward (%lld counted), %d rows\n", on,
                   pre.stats().parallel_carry, pre.stats().parallel_carry_out, n,
                   static_cast<int>(pre.reduced().num_rows()));
      continue;
    }
    side[on] = pre.reduced().row_lb[0];
    const SolveResult b = presolved_solve(m, po, scaled_params());
    if (on && !CHECK(right(b))) {
      std::fprintf(stderr, "  switch 1: %s %.12g, violation %g\n", to_string(b.status), b.objective,
                   b.has_solution ? scaled_violation(m, b.x) : -1.0);
    }
#if defined(__aarch64__)
    // Without the switch the merged row cuts the optimum off, and the arm64 builds' solve of the presolved model stops at
    // 8.49e-6. This documents the case, not a requirement: a later fix elsewhere may drop the check. The x86-64 builds
    // of the Linux check (gcc, gcc-fma, clang) presolve the model to the same row, to the bit (the side check below),
    // but their solve of it ends in the band (-9.4e-12).
    if (!on && !CHECK(!right(b))) {
      std::fprintf(stderr, "  switch 0: %s %.12g, violation %g\n", to_string(b.status), b.objective,
                   b.has_solution ? scaled_violation(m, b.x) : -1.0);
    }
    const double off_obj = 8.489909723e-06;
    if (!on && b.has_solution && !CHECK_NEAR(b.objective, off_obj, 1e-12)) std::fprintf(stderr, "  off: %.12g\n", b.objective);
#endif
  }
  // The merged row's lower side: the nearest double without the switch, the next one down with it.
  if (!CHECK(side[0] == -419867983.02652913 && side[1] == std::nextafter(side[0], -kInf))) {
    std::fprintf(stderr, "  merged row's lower side: off %.17g, on %.17g\n", side[0], side[1]);
  }
  // The full pipeline as shipped (nothing set) and with the switch from the environment; the sub-MIPs' presolves carry
  // it: at one thread and at four, both modes.
  SolverParams params = scaled_params();
  params.presolve = true;
  for (const int threads : {1, 4}) {
    for (const bool det : {false, true}) {
      for (const char* on : {static_cast<const char*>(nullptr), "1"}) {
        params.threads = threads;
        params.deterministic = det;
        milp_test::ScopedEnv env("MILP_PARALLEL_CARRY_OUT", on);
        const SolveResult r = solve(m, params);
        if (!CHECK(right(r))) {
          std::fprintf(stderr, "  switch %s, %d threads, deterministic %d: %s %.12g\n", on ? on : "unset", threads, det,
                       to_string(r.status), r.objective);
        }
      }
    }
  }
  CHECK(PresolveOptions{}.parallel_carry_out);  // on by default since T-0938
  milp_test::ScopedEnv env("MILP_PARALLEL_CARRY_OUT", nullptr);
  CHECK(PresolveOptions::from_env().parallel_carry_out);
  env.set("MILP_PARALLEL_CARRY_OUT", "1");
  CHECK(PresolveOptions::from_env().parallel_carry_out);
  env.set("MILP_PARALLEL_CARRY_OUT", "0");
  CHECK(!PresolveOptions::from_env().parallel_carry_out);
}

TEST(presolve_parallel_rows_take_a_dropped_equation_at_its_exact_side) {
  // The merge of two parallel rows takes a dropped equation at its exact side when its rounding is more than a tenth of
  // the tolerance in keep's units (PresolveOptions::parallel_equation, MILP_PARALLEL_EQ; T-0708). Three of T-0704's
  // aimed models (2 rows, 4 columns; two of them fixed by their bounds), INFEASIBLE at default settings in every
  // release since v0.7.1. Fixing a column at 5.6e8 to 8.9e8 leaves the equation's side 3e-8 to 5.3e-8 off, and the merge
  // divides it by lambda = 0.0029 to 0.0049. 105: the sides do not cross, and 3 x0 + x1 = 8.99998962 is enforced for an
  // exact 9. 2066 and 2530: keep's side and the equation's are the same number, they cross by the rounding (1e-5), and
  // the midpoint is taken.
  //
  // x meets every row and bound exactly (checked here without rounding), and no point costs less: the costs at the
  // columns' bounds add up to the optimum.
  struct Case {
    const char* file;
    std::vector<double> x;
    double opt;
  };
  const Case cases[] = {{"t0708_parallel105.mps", {3.0, 0.0, 2.3848813414376195, 1.0}, 0.0},
                        {"t0708_parallel2066.mps", {2.25, 2.0, 2.0, 1.0}, -2.0},
                        {"t0708_parallel2530.mps", {864.1961388587952, 1.0, 0.0, 1.0}, 0.0}};
  SolverParams params = scaled_params();
  milp_test::ScopedEnv env;
  env.set("MILP_FIXED_SIDE_EXACT", "0");  // it takes the two fixed columns exactly before presolve: nothing left to cure
  for (const Case& c : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    REQUIRE(static_cast<size_t>(m.num_cols()) == c.x.size());
    std::vector<milp_test::ExactSum> over(static_cast<size_t>(m.num_rows())), under = over;
    double cost = 0.0, lowest = 0.0;
    for (Index j = 0; j < m.num_cols(); ++j) {
      const double v = c.x[static_cast<size_t>(j)];
      CHECK(v >= m.col_lb[j] && v <= m.col_ub[j] && (!is_integral_type(m.col_type[j]) || v == std::round(v)));
      cost += m.obj[j] * v;
      lowest += std::min(m.obj[j] * m.col_lb[j], m.obj[j] * m.col_ub[j]);
      for (Index p = m.A.begin(j); p < m.A.end(j); ++p) {
        over[static_cast<size_t>(m.A.index[p])].add(m.A.value[p], v);
        under[static_cast<size_t>(m.A.index[p])].add(m.A.value[p], v);
      }
    }
    CHECK(cost == c.opt && lowest == c.opt);
    for (Index i = 0; i < m.num_rows(); ++i) {
      const size_t r = static_cast<size_t>(i);
      if (is_finite(m.row_ub[i])) over[r].add(-m.row_ub[i]), CHECK(over[r].sign() <= 0);
      if (is_finite(m.row_lb[i])) under[r].add(-m.row_lb[i]), CHECK(under[r].sign() >= 0);
    }
    auto right = [&](const SolveResult& r, bool on) {
      if (!on) return r.status == Status::Infeasible;
      return r.status == Status::Optimal && r.has_solution && std::abs(r.objective - c.opt) <= 1e-9;
    };
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.parallel_equation = on;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      pre.run(p, po, kQuiet);
      const PresolveStats& s = pre.stats();
      if (!CHECK(s.parallel_equation == (on ? 1 : 0) && s.parallel_equation_kept == 0)) {
        std::fprintf(stderr, "  %s, switch %d: %lld at the exact side, %lld kept apart\n", c.file, on, s.parallel_equation,
                     s.parallel_equation_kept);
      }
      params.presolve = false;
      params.threads = 1;
      const SolveResult b = presolved_solve(m, po, params);
      if (!CHECK(right(b, on))) {
        std::fprintf(stderr, "  %s, switch %d: presolve alone %s, %.12g\n", c.file, on, to_string(b.status), b.objective);
      }
      params.presolve = true;
      env.set("MILP_PARALLEL_EQ", on ? "1" : "0");
      for (const bool deterministic : {false, true}) {
        for (const int threads : {1, 4}) {
          params.deterministic = deterministic;
          params.threads = threads;
          const long long total0 = Presolver::parallel_equation_total();
          const SolveResult r = milp_test::solve_unchecked(m, params);
          const long long total = Presolver::parallel_equation_total() - total0;
          if (!CHECK(right(r, on)) || !CHECK(on ? total > 0 : total == 0)) {
            std::fprintf(stderr, "  %s, switch %d, %d threads, deterministic %d: %s, %.12g, counted %lld\n", c.file, on,
                         threads, deterministic, to_string(r.status), r.objective, total);
          }
        }
      }
    }
    env.set("MILP_PARALLEL_EQ", nullptr);
  }
  CHECK(PresolveOptions{}.parallel_equation);  // the default (on since T-0830)
  CHECK(PresolveOptions::from_env().parallel_equation);
  env.set("MILP_PARALLEL_EQ", "1");
  CHECK(PresolveOptions::from_env().parallel_equation);
  env.set("MILP_PARALLEL_EQ", "0");
  CHECK(!PresolveOptions::from_env().parallel_equation);
}

TEST(presolve_parallel_rows_equation_sparsify3982) {
  // T-0855: scaled sparsify 8220003 #3982, OPTIMAL 32.75 at default settings for the optimum 28.75 (right without
  // presolve, and unscaled). Rows 3 and 1 are parallel (lambda 0.154): the dropped equation's side is rounded at 2e9, and
  // the merge took it so. MILP_PARALLEL_EQ takes the exact one. The other rounding switches of T-0718's group do not cure it.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0855_sparsify3982.mps");
  SolverParams params = scaled_params();
  params.presolve = true;
  for (const bool on : {false, true}) {
    const milp_test::ScopedEnv env("MILP_PARALLEL_EQ", on ? "1" : "0");
    for (const bool deterministic : {true, false}) {
      for (const int threads : {1, 4}) {
        params.deterministic = deterministic;
        params.threads = threads;
        const long long total0 = Presolver::parallel_equation_total();
        const SolveResult r = milp_test::solve_unchecked(m, params);
        const long long total = Presolver::parallel_equation_total() - total0;
        if (!CHECK(r.status == Status::Optimal && std::abs(r.objective - (on ? 28.75 : 32.75)) <= 1e-5) ||
            !CHECK(on ? total > 0 : total == 0)) {
          std::fprintf(stderr, "  switch %d, %d threads, deterministic %d: %s, %.12g, counted %lld\n", on, threads,
                       deterministic, to_string(r.status), r.objective, total);
        }
      }
    }
  }
}

TEST(presolve_parallel_rows_equation_decides_each_branch) {
  // Each branch of parallel_equation (T-0708), alone, on both signs of lambda. keep is 3 x0 + x1 (+ 0.1 w) with the
  // sides of the case; drop the equation lambda (3 x0 + x1 + 0.1 w) - 2^-25 z1 + (2^29 + 17) y + 2^-25 z2 = 2^29 + 17 +
  // 9 lambda, z1 = y = z2 = 1 fixed. Its exact side is 9 in keep's units. In floating point the first 2^-25 moved into
  // the side is lost at 2^29 (a quarter of an ulp) and the last one is not: the side is 2^-25 / |lambda| off, in either
  // order of the fixings and with or without fused products (every product here is exact).
  constexpr double kErr = 0x1p-25, kBig = 0x1p29 + 17.0;
  struct Case {
    const char* name;
    double lambda, lo, up;  // keep's sides
    double w;               // w's upper bound (0: no w); its entry in drop is an ulp off lambda's multiple
    int rows_on;            // rows left with the switch
    int moved, kept;        // counted with the switch
    bool infeasible;        // with and without it
  };
  const Case cases[] = {
      {"a range beside it", 0x1p-10, 1.0, kInf, 0.0, 1, 1, 0, false},
      {"the same equation twice", 0x1p-10, 9.0, 9.0, 0.0, 1, 1, 0, false},
      {"a side equal to it", 0x1p-10, 9.0, kInf, 0.0, 1, 1, 0, false},
      {"contradicting it", 0x1p-10, -kInf, 8.5, 0.0, 0, 1, 0, true},
      {"its side not known", 0x1p-10, 1.0, kInf, 4e10, 2, 0, 1, false},
      {"its rounding small", 0x1p-1, 1.0, kInf, 0.0, 1, 0, 0, false}};
  for (const Case& c : cases) {
    for (const double sign : {1.0, -1.0}) {
      const double lambda = sign * c.lambda;
      Builder b;
      const Index z1 = b.col(0.0, 1.0, 1.0), x0 = b.col(1.0, 0.0, 4.0), x1 = b.col(1.0, 0.0, 4.0);
      const Index y = b.col(0.0, 1.0, 1.0), z2 = b.col(0.0, 1.0, 1.0);
      std::vector<std::pair<Index, double>> keep = {{x0, 3.0}, {x1, 1.0}};
      std::vector<std::pair<Index, double>> drop = {{x0, 3.0 * lambda}, {x1, lambda}, {z1, -kErr}, {y, kBig}, {z2, kErr}};
      if (c.w > 0.0) {
        const Index w = b.col(1.0, 0.0, c.w);
        keep.push_back({w, 0.1});
        drop.push_back({w, lambda * std::nextafter(0.1, 1.0)});
      }
      b.row(c.lo, c.up, keep);
      b.row(kBig + 9.0 * lambda, kBig + 9.0 * lambda, drop);
      const MipProblem p = b.build();
      for (const bool on : {false, true}) {
        PresolveOptions o = only(false, false, true, false, false);
        o.parallel_equation = on;
        Presolver pre;
        const PresolveStatus st = pre.run(p, o, kQuiet);
        const PresolveStats& s = pre.stats();
        bool ok = (st == PresolveStatus::Infeasible) == c.infeasible;
        // "its side not known": counted again in each round.
        ok = ok && s.parallel_equation == (on ? c.moved : 0) && (on ? s.parallel_equation_kept >= c.kept : s.parallel_equation_kept == 0);
        ok = ok && (c.kept > 0 || s.parallel_equation_kept == 0);
        double side = 0.0;
        if (ok && !c.infeasible) {
          const MipProblem& q = pre.reduced();
          ok = q.num_rows() == (on ? c.rows_on : 1);
          if (ok && q.num_rows() == 1) {
            // Off, the merged row has the error, or half of it where the sides cross (the midpoint).
            side = q.row_lb[0];
            const double err = std::abs(side - 9.0), full = kErr / c.lambda;
            ok = q.row_ub[0] == side && (on && c.moved > 0 ? err <= 4e-15 : err == full || err == 0.5 * full);
          }
        }
        if (!CHECK(ok)) {
          std::fprintf(stderr, "  %s, lambda %g, switch %d: status %d, %lld at the exact side, %lld kept apart, side %.17g\n",
                       c.name, lambda, on, static_cast<int>(st), s.parallel_equation, s.parallel_equation_kept, side);
        }
      }
    }
  }
}

TEST(group_prop_bound_within_the_row_tolerance_direct) {
  // One-of group propagation reads a row with the tolerance its infeasibility test uses (GroupPropOptions::row_tol,
  // PresolveOptions::group_tol, MILP_GROUP_TOL; T-0373). The problem group propagation received in scaled fuzz
  // divisor 2161003 #825 on arm64 (the next test's stored model): the group x3 + x4 + x5 = 1 (costs -13, -8, -4)
  // and the row -1.0000000110618554 x3 - 1.1061855431648837e-08 x4 >= -1.0000000000024, which x3 = 1 misses by
  // 1.1e-8, inside its tolerance 1e-6. Shaving tries x3 = 1; the row then bounds x4 by v = (side - residual) / a =
  // -0.9998: rounded with 1e-6 of |v| that is x4 <= -1, infeasible, and x3 is fixed at 0 (-15 for -20). The row's
  // tolerance in x4's units is 1e-6 / 1.1e-8 = 90: with row_tol the bound is x4 <= 89, and x3 = 1 stays.
  Builder b;
  const Index x3 = b.col(-13.0, 0.0, 1.0, true), x4 = b.col(-8.0, 0.0, 1.0, true), x5 = b.col(-4.0, 0.0, 1.0, true);
  b.row(-1.0000000000023999, kInf, {{x3, -1.0000000110618554}, {x4, -1.1061855431648837e-08}});
  b.row(1.0, 1.0, {{x3, 1.0}, {x4, 1.0}, {x5, 1.0}});
  const MipProblem p = b.build();
  // The point x3 = 1 is inside the row's tolerance (the premise: the reduction below drops a feasible point).
  CHECK(-1.0000000110618554 >= -1.0000000000023999 - 1e-6);
  for (const bool on : {false, true}) {
    GroupPropOptions go;
    go.row_tol = on;
    const GroupPropResult gr = group_propagate(p, go);
    REQUIRE(!gr.infeasible);
    CHECK(gr.groups == 1);
    if (!CHECK(on ? gr.ub[x3] == 1.0 && gr.shaved == 0 && gr.row_tol_kept >= 1
                  : gr.ub[x3] == 0.0 && gr.shaved >= 1 && gr.row_tol_kept == 0)) {
      std::fprintf(stderr, "  row_tol %d: x3 in [%g, %g], %d shaving steps, %lld bounds kept\n", on, gr.lb[x3],
                   gr.ub[x3], static_cast<int>(gr.shaved), gr.row_tol_kept);
    }
  }
  CHECK(!GroupPropOptions{}.row_tol);  // off unless the caller sets it; presolve does (PresolveOptions::group_tol)
}

TEST(group_prop_bound_within_the_row_tolerance) {
  // One-of group propagation reads a row with the tolerance its infeasibility test uses (PresolveOptions::group_tol,
  // MILP_GROUP_TOL; T-0373). Scaled fuzz divisor 2161003 #825, default settings: substitutions at 9.2e8 left the
  // side 754 as 754.00000001106, coefficient tightening carried it into the coefficients, and the row became
  // -1.0000000110618554 x3 - 1.1061855431648837e-08 x4 >= -1.0000000000024 beside the group x3 + x4 + x5 = 1 (costs
  // -13, -8, -4). The optimum x3 = 1 misses the row by 1.1e-8, inside its tolerance; shaving tried x3 = 1, and the
  // bound for x4 rounded v = -0.9998 with 1e-6 of |v|: x4 <= -1, infeasible, x3 fixed at 0. -15 for -20 (the
  // reference model and the scaled one without presolve).
  // That row is the round-off of the substitutions as the arm64 builds compute it; the x86-64 builds of the Linux
  // CI (gcc, gcc -march=x86-64-v3, clang) round them otherwise, do not shave and get -20 without the switch. The
  // off arm is therefore pinned only where it shaves; the previous test pins the rule on every platform.
  // Presolve alone postsolves the substituted integer columns without rounding them (the full pipeline below rounds,
  // round_postsolved). With the nearest side (MILP_SIDE_NEAREST, the default since T-0611) the x86-64 builds get the
  // optimum's point with w1 = 323175 + 2^-25 and x0 = 2^-25 (the round-off of the equations at 9.2e8), objective
  // -20 - 2^-23; arm64 gets it exactly. Presolve alone is therefore read within tol (still far from -15).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0373_divisor825.mps");
  const double opt = -20.0, off_obj = -15.0, tol = 1e-6;
  SolverParams params = scaled_params();
  for (const bool on : {false, true}) {
    PresolveOptions po;
    po.group_tol = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
    const bool shaved = pre.stats().group_shaved >= 1;
    if (!CHECK(on ? !shaved : pre.stats().group_tol_kept == 0)) {
      std::fprintf(stderr, "  switch %d: %lld bounds kept, %lld shaving steps\n", on, pre.stats().group_tol_kept,
                   pre.stats().group_shaved);
    }
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  switch %d: %s\n", on, to_string(b.status));
      continue;
    }
    const double v = scaled_violation(m, b.x);
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  switch %d: violation %g (scaled)\n", on, v);
    if (!on) {
      // Without the switch shaving cuts the optimum off where the round-off gives the row above. This documents the
      // case, not a requirement: a later fix elsewhere in presolve (the round-off of the substitutions at 9.2e8) may
      // drop the check.
      if (!CHECK_NEAR(b.objective, shaved ? off_obj : opt, tol)) {
        std::fprintf(stderr, "  off: %.12g (%s)\n", b.objective, shaved ? "shaved" : "not shaved");
      }
      continue;
    }
    if (!CHECK_NEAR(b.objective, opt, tol)) std::fprintf(stderr, "  on: presolve alone %.12g\n", b.objective);
  }
  // The full pipeline, by default (on since T-0456; MILP_GROUP_TOL=0 switches it off).
  const milp_test::ScopedEnv unset("MILP_GROUP_TOL", nullptr);  // the test run's environment may set it
  params.presolve = true;
  const SolveResult r = solve(m, params);
  if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, opt, 1e-9)) {
    std::fprintf(stderr, "  default: full pipeline %.12g\n", r.objective);
  }
  CHECK(PresolveOptions{}.group_tol && PresolveOptions::from_env().group_tol);
}

TEST(group_prop_bound_from_a_lift_margin) {
  // The same fault as the previous test's at magnitudes of 1e3, without any large number (scaled fuzz vub 4500001
  // #10289, wrong in v0.17.0 but not in v0.16.1; T-0452). Probing's lift of r0 at x1_0 = 1 leaves its margin,
  // substitutions turn it into a coefficient, and since MILP_SUBST_DROP_CAP (T-0323) it is kept: 2103.46 y0 +
  // 2.1e-7 x1_0 + ... >= 2103.4593135548716. The optimum meets that row exactly, but its activity is computed one
  // ulp (4.5e-13) short; shaving tried y0 = 0, the row gave x1_0 >= 4.5e-13 / 2.1e-7 = 2.2e-6, rounded up to 1
  // (the rounding allows 1e-6, whatever the coefficient), and y0 was fixed at 1: 2.5 for 0, the whole model closed
  // in presolve. The ulp is the platform's, so only the right answer is pinned (2.5 without the switch on arm64).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0456_vub10289.mps");
  SolverParams params = scaled_params();
  PresolveOptions po;
  REQUIRE(po.group_tol);
  const SolveResult b = presolved_solve(m, po, params);
  if (CHECK(b.status == Status::Optimal && b.has_solution)) {
    CHECK(scaled_violation(m, b.x) <= 1e-6);
    if (!CHECK_NEAR(b.objective, 0.0, 1e-9)) std::fprintf(stderr, "  presolve alone %.12g\n", b.objective);
  }
  const milp_test::ScopedEnv unset("MILP_GROUP_TOL", nullptr);  // the test run's environment may set it
  params.presolve = true;
  const SolveResult r = solve(m, params);
  if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, 0.0, 1e-9)) {
    std::fprintf(stderr, "  full pipeline %.12g\n", r.objective);
  }
}

TEST(group_prop_bound_from_an_aggregation_residue) {
  // The same fault, ending INFEASIBLE on a feasible model (scaled fuzz covering 4680002 #10341, wrong in v0.17.0 but
  // not in v0.16.1; T-0470). Aggregating x8 = 0.9999999999998 x3 leaves the residue of 37267.657 (x9 - x8 + x3) >= 0
  // as 37267.657 x9 - 7.4e-9 x3 >= 0, kept since MILP_SUBST_DROP_CAP (T-0323). Shaving tried x9 = 0: the row gave
  // x3 <= 0 (x3 = 1 misses it by 7.4e-9, inside the row's 1e-6), so x9 was fixed at 1 and the model closed as
  // infeasible. Only the right answer is pinned (INFEASIBLE without the switch on arm64).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0456_covering10341.mps");
  SolverParams params = scaled_params();
  PresolveOptions po;
  REQUIRE(po.group_tol);
  const SolveResult b = presolved_solve(m, po, params);
  if (CHECK(b.status == Status::Optimal && b.has_solution)) {
    CHECK(scaled_violation(m, b.x) <= 1e-6);
    if (!CHECK_NEAR(b.objective, 31.0, 1e-6)) std::fprintf(stderr, "  presolve alone %.12g\n", b.objective);
  }
  const milp_test::ScopedEnv unset("MILP_GROUP_TOL", nullptr);  // the test run's environment may set it
  params.presolve = true;
  const SolveResult r = solve(m, params);
  if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, 31.0, 1e-6)) {
    std::fprintf(stderr, "  full pipeline %.12g\n", r.objective);
  }
}

TEST(probing_continuous_bound_within_the_row_carry_direct) {
  // Probing reads a row's bound on a continuous column with the row's carry, row_tol / |a| in the column's units
  // (ProbingOptions::carry_bounds, PresolveOptions::probe_carry, MILP_PROBE_CARRY; T-0370). The pattern of scaled fuzz
  // lift_round 2240003 #9445 (the next test's first model): after a lift at 1.2e8, sparsify left 3.64e-10 y <=
  // 3.64e-10 B - 8.5e-9, 8.5e-9 short of its activity at y's upper bound B = 1.6e8 (round-off, inside the row's carry
  // 1.2e-6). Read exact, the row gives y <= B - 23.4. Here y + 10 x >= B - 5 brings y's lower bound near it in
  // either probe (x = 0: y >= B - 5; x = 1: y >= B - 15), the crossing test allows the carry, and y is fixed at its
  // lower bound: y = B - 5 - 10 x, while x = 0, y = B misses the first row by 8.5e-9 only (in #9445 a third row then
  // emptied the probe x = 0 and x was fixed at 1). With the carry (1.2e-6 / 3.64e-10 = 3297 in y's units) the first
  // row bounds nothing: y keeps B in both probes.
  const double B = 160000000.0, c = 3.64e-10;
  Builder b;
  const Index x = b.col(1.0, 0.0, 1.0, true), y = b.col(0.0, 0.0, B);
  b.row(-kInf, c * B - 8.5e-9, {{y, c}});
  b.row(B - 5.0, kInf, {{y, 1.0}, {x, 10.0}});
  const MipProblem p = b.build();
  const std::vector<double> carry = {1.2e-6, 0.0};
  // The point x = 0, y = B misses the first row by no more than its carry (the premise: the bound below drops a point
  // the row's carry admits).
  CHECK(c * B - (c * B - 8.5e-9) <= carry[0]);
  for (const bool on : {false, true}) {
    ProbingOptions po;
    po.exact_slack = true;  // presolve's default level 2
    po.exact_slack_lift = false;
    po.row_tol = &carry;
    po.carry_bounds = on;
    const ProbingResult pr = probe_binaries(p, 10000000, po);
    REQUIRE(!pr.infeasible);
    if (!CHECK(on ? pr.lb[x] == 0.0 && pr.ub[x] == 1.0 && pr.ub[y] == B && pr.equiv.empty() : pr.ub[y] < B)) {
      std::fprintf(stderr, "  carry_bounds %d: x in [%g, %g], y in [%.17g, %.17g], %zu equivalences\n", on, pr.lb[x],
                   pr.ub[x], pr.lb[y], pr.ub[y], pr.equiv.size());
    }
  }
  CHECK(!ProbingOptions{}.carry_bounds);  // the default (off)
}

TEST(probing_exact_bounds_join_both_probes) {
  // ProbingOptions::exact_bounds (PresolveOptions::probe_exact_bounds, MILP_PROBE_EXACT_BOUNDS; T-0872). The binary x
  // pushes the integer t to 14 (x = 0) or 20 (x = 1), and e >= t + 3, f >= e + 1 follow in each probe: e >= 17 or 23,
  // f >= 18 or 24. Their union is e >= 17, f >= 18. The propagation stores each continuous bound with its slack of
  // 1e-11 of the magnitudes (17 - 1.2e-9), and without the switch that is what probing returns; with it they come
  // back at 17 and 18 (integral data: the arithmetic is exact). Not where a coefficient is off the grid (g >= 3 + 0.3
  // t: 7.2 keeps its slack), nor where a row carries a rounding (with carry_bounds, row_tol on e's row: e keeps its
  // slack, and so does f, whose value reads e's). The sequential probing and the batched one alike.
  Builder b;
  const Index x = b.col(0.0, 0.0, 1.0, true), t = b.col(0.0, 0.0, 100.0, true);
  const Index e = b.col(0.0, 0.0, 1000.0), f = b.col(0.0, 0.0, 1000.0), g = b.col(0.0, 0.0, 1000.0);
  b.row(14.0, kInf, {{t, 1.0}, {x, 10.0}});
  b.row(10.0, kInf, {{t, 1.0}, {x, -10.0}});
  b.row(3.0, kInf, {{e, 1.0}, {t, -1.0}});
  b.row(1.0, kInf, {{f, 1.0}, {e, -1.0}});
  b.row(3.0, kInf, {{g, 1.0}, {t, -0.3}});
  const MipProblem p = b.build();
  const std::vector<double> carry = {0.0, 0.0, 1e-7, 0.0, 0.0};
  for (const int batch : {0, 2}) {
    double g_off = 0.0;
    for (const int mode : {0, 1, 2}) {  // switch off; on; on with the carry on e's row
      ProbingOptions po;
      po.exact_slack = true;  // presolve's default level 2
      po.exact_slack_lift = false;
      po.exact_bounds = mode >= 1;
      po.batch = batch;
      if (mode == 2) po.row_tol = &carry, po.carry_bounds = true;
      const ProbingResult pr = probe_binaries(p, 10000000, po);
      REQUIRE(!pr.infeasible);
      bool ok = pr.lb[x] == 0.0 && pr.ub[x] == 1.0 && pr.lb[t] == 14.0;
      ok = ok && pr.lb[g] < 7.2 && pr.lb[g] > 7.2 - 1e-6;
      if (mode == 0) g_off = pr.lb[g];
      if (mode == 1) {
        ok = ok && pr.lb[e] == 17.0 && pr.lb[f] == 18.0 && pr.exact_bounds == 2 && pr.lb[g] == g_off;
      } else {
        ok = ok && pr.lb[e] < 17.0 && pr.lb[e] > 17.0 - 1e-6 && pr.lb[f] < 18.0 && pr.lb[f] > 18.0 - 1e-6;
        ok = ok && pr.exact_bounds == 0;
      }
      if (!CHECK(ok)) {
        std::fprintf(stderr, "  batch %d mode %d: x [%g, %g], t >= %.17g, e >= %.17g, f >= %.17g, g >= %.17g, %lld exact\n",
                     batch, mode, pr.lb[x], pr.ub[x], pr.lb[t], pr.lb[e], pr.lb[f], pr.lb[g], pr.exact_bounds);
      }
    }
  }
  CHECK(!ProbingOptions{}.exact_bounds);  // the default (off)
  CHECK(!PresolveOptions{}.probe_exact_bounds);
}

TEST(presolve_probing_exact_bounds_close_a_schedule_at_gap_0) {
  // T-0872: the schedule fuzz's case 7300013 #1274 (presolve_random_schedule_milps_match_no_presolve), with the five
  // rows of MILP_SCHED_PRED=1 written into the file. Probing joins the continuous end's bound from two probes, end >=
  // 6820 and end >= 6018, to 6017.9999995789 (the slack); the implied-integer rule refuses end as 4.2e-7 short of an
  // integer, the objective (integer starts and 3 end) is not integral, and at gap 0 the search runs 20,000 nodes up a
  // chain at 6446 - 9e-6 (NODE_LIMIT; not pinned here). With probe_exact_bounds end comes back at 6018, the objective
  // is integral, and the root closes the gap (1 node).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0872_sched1274.mps");
  SolverParams params = fuzz_params();
  params.presolve = true;
  params.node_limit = 2000;
  const milp_test::ScopedEnv on("MILP_PROBE_EXACT_BOUNDS", "1");
  const milp_test::ScopedEnv level("MILP_PROBE_EXACT_SLACK", nullptr);  // the default level 2 (the switch needs it)
  const SolveResult r = solve(m, params);
  if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective - 6446.0) <= 1e-6 &&
             r.stats.nodes <= 100)) {
    std::fprintf(stderr, "  %s %.12g, %lld nodes\n", to_string(r.status), r.objective,
                 static_cast<long long>(r.stats.nodes));
  }
}

TEST(presolve_probing_keeps_the_point_within_the_row_carry) {
  // Probing reads a row's bound on a continuous column with the row's carry (PresolveOptions::probe_carry,
  // MILP_PROBE_CARRY; T-0370). Scaled fuzz lift_round, default settings: in probing's second pass a row that sparsify
  // combined at 1e8 (carry 1.1e-6 .. 2.3e-6, 3300 and more in the column's units) bounded a continuous column below
  // the optimum's value by its round-off, read as exact; another row's bound crossed it within tolerance, the column
  // was fixed off the optimum's value, a third row emptied the probe and the binary was fixed at 1 where the optimum
  // has 0 (the previous test has the pattern). Wrong on v0.16.1 too (#9490), presolve alone and the full pipeline.
  // The off arm is pinned only where probing fixes the binary: the round-off may differ on other platforms (T-0373).
  // #7555 runs with MILP_LIFT_CARRY (T-0378) as well: with probe_carry alone presolve keeps the optimum, but the
  // search's LP fails on the reduced model (coefficients 4.9e-10 .. 1.7e9 from the lifts of the sparsified rows in
  // the later passes, which lift_carry leaves out): NUMERIC with the optimum's value 2.3407, the same as the reduced
  // model solved without presolve. lift_carry alone does not cure it (nor any of the others).
  // With probe_carry alone the remnant rows of the lifts stay in the reduced model of #9445, #9490 and #594 (#594:
  // -7.9e-17 y >= -1.4e-8, read by the LP as y <= 1.79e8 where the optimum has y = 1e9, missed by 6.5e-8): the root
  // LP is 6.41, 12.65 and 43.75 for the optima -2.74, -54.37 and 17.38, and the answer is right only because the
  // search's incumbent, within tolerance of those rows, meets that bound. With lift_carry too the root LP is at the
  // optimum in all five; the full pipeline is checked both ways: at the default (both on since T-0423), and with
  // MILP_LIFT_CARRY=0.
  struct Case {
    const char* file;
    double opt, off_obj;
    bool lift_carry;
  };
  const Case cases[] = {
      {"t0370_lift_round9445.mps", -2.73863841364, 3.93945115105, false},   // 2240003 #9445
      {"t0370_lift_round7555.mps", 2.34065307788, 58.6637484841, true},     // 3660001 #7555
      {"t0370_lift_round9490.mps", -54.3654831999, -38.1925975138, false},  // 3800001 #9490
      {"t0370_lift_round480.mps", -25.6830901961, 42.7183183499, false},    // 3860002 #480
      {"t0370_lift_round594.mps", 17.3826492895, 43.7691947828, false},     // 3990005 #594 (T-0418)
  };
  const double tol = 1e-6;
  SolverParams params = scaled_params();
  for (const Case& cs : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + cs.file);
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.probe_carry = on;
      po.lift_carry = cs.lift_carry;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
      const bool fixed = pre.stats().probing_fixed >= 1;
      if (on && !CHECK(!fixed)) std::fprintf(stderr, "  %s, on: %lld fixed by probing\n", cs.file, pre.stats().probing_fixed);
      const SolveResult r = presolved_solve(m, po, params);
      if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
        std::fprintf(stderr, "  %s, switch %d: %s\n", cs.file, on, to_string(r.status));
        continue;
      }
      const double v = scaled_violation(m, r.x);
      if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  %s, switch %d: violation %g (scaled)\n", cs.file, on, v);
      if (!on) {
        // Without the switch probing cuts the optimum off where the round-off gives the rows above. This documents
        // the case, not a requirement: a later fix elsewhere in presolve may drop the check.
        if (!CHECK_NEAR(r.objective, fixed ? cs.off_obj : cs.opt, tol)) {
          std::fprintf(stderr, "  %s, off: %.12g (%s)\n", cs.file, r.objective, fixed ? "fixed" : "not fixed");
        }
        continue;
      }
      if (!CHECK_NEAR(r.objective, cs.opt, tol)) std::fprintf(stderr, "  %s, on: presolve alone %.12g\n", cs.file, r.objective);
    }
    // The full pipeline takes the switches from the environment.
    for (const bool lift : {false, true}) {
      if (cs.lift_carry && !lift) continue;  // #7555: lift_carry is part of its case
      const milp_test::ScopedEnv env("MILP_PROBE_CARRY", nullptr);  // the default (on)
      const milp_test::ScopedEnv env_lift("MILP_LIFT_CARRY", lift ? nullptr : "0");
      SolverParams full = params;
      full.presolve = true;
      const SolveResult r = solve(m, full);
      if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, cs.opt, tol)) {
        std::fprintf(stderr, "  %s, on, lift_carry %d: full pipeline %.12g\n", cs.file, lift, r.objective);
      }
    }
  }
  CHECK(PresolveOptions{}.probe_carry);  // the default (on since T-0423; MILP_PROBE_CARRY=0 switches it off)
}

TEST(presolve_probe_carry_round_leaves_the_tolerance_out) {
  // PresolveOptions::probe_carry_round (MILP_PROBE_CARRY_ROUND; T-0522, on since T-0570): probing's bound on a
  // continuous column
  // allows the rounding the row carries, not the feas_tol shares substitution and sparsify put into its carry. Plain
  // fuzz milps 4235002 #7844 and sparsify 4235001 #11809 at the shipped settings: with the whole carry the reduced
  // optimum sits on a bound read 1e-6 times a factor past its row, and the postsolved point misses an original row
  // by 1.0006e-6 and 1.026e-6 (the full pipeline then re-solves without presolve); with the switch 1.2e-9 and 2.4e-9.
  // scaled_lift_round 4270009 #9856, one of the wrong answers probe_carry cures, stays right with the switch: a
  // lift's rounding (1.2e-7 at 2.7e8) is all that keeps 7.4e-11 x >= 3.0e-8, the round-off of two rows that agree,
  // from reading x >= 0.008 (0.743 for -8.07 without the carry, and with the sides' recorded rounding alone).
  // #9856 is solved as its scaled test solves it (scaled_params, deterministic): in the default mode the search of
  // its reduced model reads both children of the root's one branching column infeasible (root bound 0.743, with the
  // carry and with the switch alike), and the answer is -8.07 only when the helper thread's local MIP delivers it
  // before the search ends; under load it does not (10 of 64 parallel runs on arm64, and on the Linux check: T-0522).
  // The misses without the switch are arm64's round-off and pinned there only; the switch's arm is required
  // everywhere.
  struct Case {
    const char* file;
    double opt;
    bool miss;    // the whole carry's point misses a row by more than 1e-6 (arm64)
    bool scaled;  // a scaled fuzz case: scaled_params
  };
  for (const Case& c : {Case{"t0522_milps7844.mps", -7.7, true, false},
                        Case{"t0522_sparsify11809.mps", -36.75, true, false},
                        Case{"t0522_lift_round9856.mps", -8.07170148907, false, true}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    const SolverParams params = c.scaled ? scaled_params() : fuzz_params();
    const double tol = 1e-6 * std::max(1.0, std::abs(c.opt));
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.probe_carry_round = on;
      const SolveResult b = presolved_solve(m, po, params);
      if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
        std::fprintf(stderr, "  %s, switch %d: %s\n", c.file, on, to_string(b.status));
        continue;
      }
      if (!CHECK_NEAR(b.objective, c.opt, tol)) std::fprintf(stderr, "  %s, switch %d: %.12g\n", c.file, on, b.objective);
      const double v = m.violation(b.x).max();
#if defined(__aarch64__)
      const bool want_miss = c.miss && !on;
#else
      const bool want_miss = false;
#endif
      if (!CHECK(on || !c.miss ? v <= 1e-6 : !want_miss || v > 1e-6)) {
        std::fprintf(stderr, "  %s, switch %d: violation %g\n", c.file, on, v);
      }
    }
    // The full pipeline with nothing set (the default) and with the switch from the environment, at one thread and
    // at four.
    SolverParams full = params;
    full.presolve = true;
    for (const char* value : {static_cast<const char*>(nullptr), "1"}) {
      for (const int threads : {1, 4}) {
        full.threads = threads;
        const milp_test::ScopedEnv env("MILP_PROBE_CARRY_ROUND", value);
        const SolveResult r = solve(m, full);
        if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, c.opt, tol)) {
          std::fprintf(stderr, "  %s, %s, %d threads: full pipeline %.12g\n", c.file, value ? value : "unset", threads,
                       r.objective);
        }
      }
    }
  }
  CHECK(PresolveOptions{}.probe_carry_round);  // the default (on since T-0570; MILP_PROBE_CARRY_ROUND=0 switches it off)
}

TEST(presolve_equation_side_nearest_its_exact_side_before_a_substitution) {
  // An equation multiplied into other rows has the side nearest its exact side, the stored side plus its recorded
  // rounding (PresolveOptions::side_exact, MILP_SIDE_EXACT; T-0385). Scaled fuzz, default settings: a magnitude shift
  // at 2e9 left an equation's side (2359.07, 35.31) 1.57e-7 (sparsify 3000003 #9964; another, -13.66, 2.85e-7) or
  // 8.56e-8 (implied integer 3670002 #5683) short of its exact side; substituting a column from it into another row
  // multiplied that by the factor (40.75 and 15.3 into the same row, about 978): 6.4e-6 + 4.3e-6 and 8.4e-5 against the
  // search's 1e-6, and the optimum, which meets the original rows within 5e-9, was cut off: 7.75 for 5.25 and
  // 5.99999999 for 2 (the reference model and the scaled one without presolve). With the switch the side moves to the
  // exact one (to 1e-13) before the substitution (2 equations in #9964, 1 in #5683). The presolved point meets the
  // model (no re-solve): moving the other row's side to its exact
  // side instead (the first attempt) gave the right objective, but the reduced optimum, mapped back through the
  // stored side, missed that row by 1.05e-5 and the pipeline re-solved without presolve.
  // The off arm is the round-off of the shift as the arm64 builds compute it; builds that round it otherwise may keep
  // the optimum without the switch, so it is pinned there only (the on arm is required everywhere).
  struct Case {
    const char* file;
    double opt, off_obj;
  };
  SolverParams params = scaled_params();
  for (const Case& c : {Case{"t0385_sparsify9964.mps", 5.25000017881, 7.75},
                        Case{"t0385_implint5683.mps", 2.0, 5.99999999039}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    const double tol = 1e-6 * std::max(1.0, std::abs(c.opt));
    auto right_or_pinned = [&](double obj, bool on) {
#if defined(__aarch64__)
      return std::abs(obj - (on ? c.opt : c.off_obj)) <= tol;
#else
      return std::abs(obj - c.opt) <= tol || (!on && std::abs(obj - c.off_obj) <= tol);
#endif
    };
    for (const bool on : {false, true}) {
      // MILP_FIX_SIDE_EXACT alone leaves #9964 at 5.25 with the point 1.05e-5 off: T-0413's other three held off, the
      // test reads MILP_SIDE_EXACT alone. MILP_LIFT_CARRY (on since T-0476) cures #5683 too: held off as well.
      PresolveOptions po = cures_off();
      po.side_exact = on;
      po.lift_carry = false;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
      if (!CHECK(on ? pre.stats().side_exact >= 1 : pre.stats().side_exact == 0)) {
        std::fprintf(stderr, "  %s, switch %d: %lld sides moved\n", c.file, on, pre.stats().side_exact);
      }
      const SolveResult b = presolved_solve(m, po, params);
      if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
        std::fprintf(stderr, "  %s, switch %d: %s\n", c.file, on, to_string(b.status));
        continue;
      }
      const double v = scaled_violation(m, b.x);
      if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  %s, switch %d: violation %g (scaled)\n", c.file, on, v);
      // Without the switch the tight side cuts the optimum off. This documents the case, not a requirement: a later
      // fix elsewhere (the shift's round-off) may drop the check.
      if (!CHECK(right_or_pinned(b.objective, on))) {
        std::fprintf(stderr, "  %s, switch %d: presolve alone %.12g\n", c.file, on, b.objective);
      }
    }
    // The full pipeline takes the switch from the environment, at one thread and at four: the four and
    // MILP_LIFT_CARRY at 0 (arm 0), MILP_SIDE_EXACT=1 alone (1), and the default (2: the five variables unset, so
    // MILP_SIDE_EXACT off; the other four keep both answers right).
    SolverParams full = params;
    full.presolve = true;
    for (const int threads : {1, 4}) {
      full.threads = threads;
      for (const int arm : {0, 1, 2}) {
        milp_test::ScopedEnv env;
        set_cures(env, arm == 2 ? nullptr : "0");
        env.set("MILP_LIFT_CARRY", arm == 2 ? nullptr : "0");
        if (arm == 1) env.set("MILP_SIDE_EXACT", "1");
        const SolveResult r = solve(m, full);
        if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK(right_or_pinned(r.objective, arm > 0))) {
          std::fprintf(stderr, "  %s, arm %d, %d threads: full pipeline %.12g\n", c.file, arm, threads, r.objective);
        }
      }
    }
  }
  CHECK(!PresolveOptions{}.side_exact);  // the default (off since T-0519; MILP_SIDE_EXACT=1 switches it on)
  const milp_test::ScopedEnv unset("MILP_SIDE_EXACT", nullptr);  // the test run's environment may set it
  CHECK(!PresolveOptions::from_env().side_exact);
}

TEST(presolve_side_exact_off_keeps_a_sliver_feasible) {
  // Why MILP_SIDE_EXACT is off by default (T-0519). Scaled fuzz substitution 4730013 #11686 (T-0518), an LP of four
  // columns whose feasible set is 9.4e-9 wide (optimum 0). With the switch on, row 0's side moves by one ulp (2.4e-7)
  // before x0 is substituted out of it, another row's rounding then falls the other way, propagation divides that by
  // x3's coefficient 1.0e-4 into a bound, and the root LP answers INFEASIBLE, on arm64 and x86-64 at every thread
  // count. v0.17.0 answers 0.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0518_substitution11686.mps");
  const milp_test::ScopedEnv unset("MILP_SIDE_EXACT", nullptr);
  SolverParams params = scaled_params();
  params.presolve = true;
  for (const bool deterministic : {false, true}) {
    for (const int threads : {1, 4}) {
      params.deterministic = deterministic;
      params.threads = threads;
      const SolveResult r = solve(m, params);
      if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
        std::fprintf(stderr, "  %d threads, deterministic %d: %s\n", threads, deterministic, to_string(r.status));
        continue;
      }
      CHECK_NEAR(r.objective, 0.0, 1e-6);
      CHECK(scaled_violation(m, r.x) <= 1e-6);
    }
  }
}

TEST(presolve_propagation_widens_a_side_by_its_rounding) {
  // Propagation widens a row's side by its recorded rounding before it bounds a continuous column
  // (PresolveOptions::prop_side_carry, MILP_PROP_SIDE_CARRY; T-0520). Scaled fuzz substitution 4730013 #11686, an LP
  // of four columns and no objective (any feasible point: 0), with side_exact on: substituting x0 out of r0 leaves
  // r2's upper side 2.476e-7 tighter than exact, and its coefficient 1.0e-4 made that 5e-4 on x3's upper bound, which
  // cut off every feasible point (T-0518). The off arm is the round-off of that substitution as the arm64 builds
  // compute it; other builds may keep the points, so it is pinned there only. Since T-0566 the off arm needs
  // MILP_FARKAS_TOL_MODEL=0 as well: at its default (2) the root LP's ray is within the model's tolerance only, the
  // re-solve widened by it is optimal and the answer is 0 (arm64, both modes, 1 and 4 threads; T-0521's case). The
  // three arms hold MILP_SIDE_NEAREST off (the default until T-0611); with it on (arm 3, the off arm's settings
  // otherwise) the substituted side is the nearest to the exact one and the answer is 0 (arm64, T-0611).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0520_substitution11686.mps");
  auto expected = [](const SolveResult& r, bool on) {
    const bool right = r.status == Status::Optimal && r.has_solution && std::abs(r.objective) <= 1e-6;
#if defined(__aarch64__)
    return on || DualSimplex::farkas_tol_model_mode() != 0 ? right : r.status == Status::Infeasible;
#else
    return right || (!on && r.status == Status::Infeasible);
#endif
  };
  SolverParams params = scaled_params();
  for (const int arm : {0, 1, 2, 3}) {  // the switch off with MILP_FARKAS_TOL_MODEL 0, off with it at 2, on; 3: arm 0
    const bool on = arm == 2;
    const bool nearest = arm == 3;
    DualSimplex::set_farkas_tol_model(arm == 0 || nearest ? 0 : 2);
    PresolveOptions po;
    po.side_exact = true;  // whatever the default
    po.side_nearest = nearest;
    po.prop_side_carry = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    pre.run(p, po, kQuiet);
    if (!CHECK(on ? pre.stats().prop_side_carry >= 1 : pre.stats().prop_side_carry == 0)) {
      std::fprintf(stderr, "  switch %d: %lld bounds widened\n", on, pre.stats().prop_side_carry);
    }
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(expected(b, on || nearest))) {
      std::fprintf(stderr, "  arm %d: presolve alone %s, %.12g\n", arm, to_string(b.status), b.objective);
    }
    if (b.has_solution) CHECK(scaled_violation(m, b.x) <= 1e-6);
  }
  params.presolve = true;
  milp_test::ScopedEnv env;
  env.set("MILP_SIDE_EXACT", "1");
  for (const int arm : {0, 1, 2, 3}) {
    const bool on = arm == 2;
    const bool nearest = arm == 3;
    DualSimplex::set_farkas_tol_model(arm == 0 || nearest ? 0 : 2);
    env.set("MILP_PROP_SIDE_CARRY", on ? "1" : "0");
    env.set("MILP_SIDE_NEAREST", nearest ? "1" : "0");
    for (const bool deterministic : {false, true}) {
      for (const int threads : {1, 4}) {
        params.deterministic = deterministic;
        params.threads = threads;
        const SolveResult r = solve(m, params);
        if (!CHECK(expected(r, on || nearest))) {
          std::fprintf(stderr, "  arm %d, %d threads, deterministic %d: %s, %.12g\n", arm, threads, deterministic,
                       to_string(r.status), r.objective);
        }
      }
    }
  }
  DualSimplex::set_farkas_tol_model(-1);
  CHECK(!PresolveOptions{}.prop_side_carry);  // the default (off)
}

TEST(presolve_sparsify_refuses_a_round_off_row) {
  // Sparsify makes no row that is only the round-off of two near-parallel rows (PresolveOptions::sparsify_parallel,
  // MILP_SPARSIFY_PARALLEL; T-0540). Probing's lift makes a row parallel to an equation up to 1e-10, and r += lambda
  // e kept only the round-off of both: in scaled_lift_round 4270009 #9856 the row 7.38e-11 x >= 2.98e-8, which the
  // LP's row scaling reads as x >= 403.6 (T-0539); in 4350003 #7305 and t0362's #6683 rows of 5.3e-10 and 2.1e-10.
  // Off, the reduced model has a row whose every coefficient is at most 1e-9 (the arm64 builds' round-off; pinned
  // there only); with the switch, none, and presolve alone gives the optimum. The wrong answers themselves need the
  // helper thread's local MIP off, read once per process: tests/cli/test_regressions.py.
  struct Case {
    const char* file;
    double opt;
  };
  const Case cases[] = {{"t0522_lift_round9856.mps", -8.071701489},
                        {"t0540_lift_round7305.mps", 6.362322925},
                        {"t0362_lift_round6683.mps", 33.91797402}};
  for (const Case& c : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.sparsify_parallel = on;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      pre.run(p, po, kQuiet);
      const MipProblem& q = pre.reduced();
      std::vector<double> rmax(q.num_rows(), 0.0);
      for (Index j = 0; j < q.num_cols(); ++j) {
        for (Index t = q.A.begin(j); t < q.A.end(j); ++t) {
          rmax[q.A.index[t]] = std::max(rmax[q.A.index[t]], std::abs(q.A.value[t]));
        }
      }
      const auto tiny = std::count_if(rmax.begin(), rmax.end(), [](double a) { return a > 0.0 && a <= 1e-9; });
      bool ok = on ? pre.stats().sparsify_parallel >= 1 && tiny == 0 : pre.stats().sparsify_parallel == 0;
#if defined(__aarch64__)
      if (!on) ok = ok && tiny >= 1;
#endif
      if (!CHECK(ok)) {
        std::fprintf(stderr, "  %s, switch %d: %lld combinations not made, %d rows of coefficients <= 1e-9\n", c.file,
                     on, pre.stats().sparsify_parallel, static_cast<int>(tiny));
      }
      if (!on) continue;
      const SolveResult b = presolved_solve(m, po, scaled_params());
      if (!CHECK(b.status == Status::Optimal && std::abs(b.objective - c.opt) <= 1e-6 * std::max(1.0, std::abs(c.opt)))) {
        std::fprintf(stderr, "  %s: presolve alone %s, %.12g (optimum %.12g)\n", c.file, to_string(b.status),
                     b.objective, c.opt);
      }
    }
  }
  CHECK(PresolveOptions{}.sparsify_parallel);  // the default (on since T-0552)
}

TEST(presolve_aggregation_widens_carried_bounds_by_their_rounding) {
  // An aggregation that keeps a continuous column widens the bounds it carries over by their rounding
  // (PresolveOptions::agg_round, MILP_AGG_ROUND; T-0537). Scaled fuzz structured 5220001 #2220 (exact optimum
  // -6.99999998414, -7 to 1e-6), default settings: singleton row 6 sets c0's upper bound 1.586e-8 inside the exact
  // one; aggregating c0 out of -6.1343 c0 - 0.0016034 c2 = b carried it to c2 >= 6.07e-5 (ratio 3826) where c2 = 0 is
  // feasible, and probing fixed b2 = b4 = 1: -3.17e-8 (T-0536). That needs b - a_j ub_j computed fused (clang on
  // arm64): unfused it rounds to -0 and the answer is right without the switch. The off arm is pinned there only, and
  // right on x86-64 builds without FMA (gcc and clang at their default target; T-0549's x86-64 replay).
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0537_structured2220.mps");
  constexpr double kOpt = -7.0, kWrong = -3.172152542e-08;
  auto expected = [&](const SolveResult& r, bool on) {
    if (r.status != Status::Optimal || !r.has_solution) return false;
    const bool right = std::abs(r.objective - kOpt) <= 1e-6;
    const bool wrong = std::abs(r.objective - kWrong) <= 1e-6;
#if defined(__aarch64__) && defined(__clang__)
    return on ? right : wrong;
#elif defined(__x86_64__) && !defined(__FMA__)
    (void)wrong;
    return right;
#else
    return right || (!on && wrong);
#endif
  };
  SolverParams params = scaled_params();
  // 2: the widening by its true rounding only (agg_round_exact; T-0584) cures it as well: c0's upper bound is a
  // singleton row's quotient that may lie inward (kSrcSingletonIn), and keeps the full widening. All that with
  // singleton_out off: on (the default since T-0938) it moves that quotient outward, and cures the case by itself.
  for (const int mode : {0, 1, 2}) {
    const bool on = mode != 0;
    PresolveOptions po;
    po.singleton_out = false;
    po.agg_round = on;
    po.agg_round_exact = mode == 2;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    pre.run(p, po, kQuiet);
    if (!CHECK(on ? pre.stats().agg_round >= 1 : pre.stats().agg_round == 0)) {
      std::fprintf(stderr, "  switch %d: %lld bounds loosened\n", mode, pre.stats().agg_round);
    }
    if (mode == 2) CHECK(pre.stats().agg_exact_full >= 1);
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(expected(b, on))) {
      std::fprintf(stderr, "  switch %d: presolve alone %s, %.12g\n", mode, to_string(b.status), b.objective);
    }
    if (b.has_solution) CHECK(scaled_violation(m, b.x) <= 1e-6);
  }
  params.presolve = true;
  milp_test::ScopedEnv env;
  // "0", "1", "2" with MILP_SINGLETON_OUT=0 as above, and nothing set (agg_round on since T-0549, singleton_out since
  // T-0938).
  for (const char* value : {"0", "1", "2", static_cast<const char*>(nullptr)}) {
    env.set("MILP_AGG_ROUND", value);
    env.set("MILP_SINGLETON_OUT", value ? "0" : nullptr);
    const bool on = value == nullptr || value[0] != '0';
    for (const bool deterministic : {false, true}) {
      for (const int threads : {1, 4}) {
        params.deterministic = deterministic;
        params.threads = threads;
        const SolveResult r = solve(m, params);
        if (!CHECK(expected(r, on))) {
          std::fprintf(stderr, "  switch %s, %d threads, deterministic %d: %s, %.12g\n", value ? value : "unset",
                       threads, deterministic, to_string(r.status), r.objective);
        }
      }
    }
  }
  CHECK(PresolveOptions{}.agg_round);  // the default (on since T-0549; MILP_AGG_ROUND=0 switches it off)
  env.set("MILP_AGG_ROUND", nullptr);
  CHECK(PresolveOptions::from_env().agg_round);
}

TEST(presolve_aggregation_widens_by_the_true_rounding_only) {
  // MILP_AGG_ROUND=2 (PresolveOptions::agg_round_exact; T-0584): an aggregation's translated bound is widened by its
  // true rounding only where the equation is exact and x's bound cannot lie inward of its exact value, else by
  // agg_round's full widening r. a x + y = b with x eliminated, x <= u from a singleton row s x <= 1 (or its own
  // bound), y in a second row so that it stays: y's bounds after presolve, by the switch's value. The quotient as rounded
  // (singleton_out off): what lies inward is the subject here.
  struct Result {
    double lo = 0.0, hi = 0.0;
    PresolveStats st;
  };
  auto run = [](double a, double b, double xub, double s, int mode) {
    Builder m;
    const Index x = m.col(1.0, 0.0, xub);
    const Index y = m.col(1.0, 0.0, 100.0);
    const Index z = m.col(-1.0, 0.0, 100.0);
    if (s != 0.0) m.row(-kInf, 1.0, {{x, s}});
    m.row(b, b, {{x, a}, {y, 1.0}});
    m.row(-kInf, 50.0, {{y, 1.0}, {z, 1.0}});
    PresolveOptions po = only(false, false, false, false, true);
    po.singleton_out = false;
    po.agg_round = mode != 0;
    po.agg_round_exact = mode == 2;
    Presolver pre;
    Result r;
    if (!CHECK(pre.run(m.build(), po, kQuiet) == PresolveStatus::Reduced)) return r;
    CHECK_EQ(reduced_index(pre, x), -1);
    const Index ry = reduced_index(pre, y);
    if (!CHECK(ry >= 0)) return r;
    r.lo = pre.reduced().col_lb[ry];
    r.hi = pre.reduced().col_ub[ry];
    r.st = pre.stats();
    return r;
  };
  // An exact translation: 2 x + y = 10, x in [0, 3] (its own bounds): y in [4, 10] exactly, where =1 widens both
  // sides by r. Both sides formed otherwise than =1, neither otherwise than =0.
  {
    const Result r0 = run(2.0, 10.0, 3.0, 0.0, 0), r1 = run(2.0, 10.0, 3.0, 0.0, 1), r2 = run(2.0, 10.0, 3.0, 0.0, 2);
    CHECK_EQ(r0.lo, 4.0);
    CHECK_EQ(r0.hi, 10.0);
    CHECK(r1.lo < 4.0 && r1.hi > 10.0);
    CHECK_EQ(r2.lo, 4.0);
    CHECK_EQ(r2.hi, 10.0);
    CHECK_EQ(r2.st.agg_exact_plain, 2);
    CHECK_EQ(r2.st.agg_exact_full, 0);
    CHECK_EQ(r2.st.agg_round, 0);
    CHECK_EQ(r2.st.agg_round_vs1, 2);
    CHECK_EQ(r1.st.agg_round_vs1, 0);
  }
  // An inward singleton quotient: 3 x <= 1 gives x <= fl(1/3) < 1/3 (its remainder 1 - 3 fl(1/3) > 0), and y >= 1 -
  // fl(1/3) would lie above the exact 2/3: widened by the full r as under =1. y's upper side (from x >= 0, its own
  // bound) is exact: 1.
  {
    const Result r1 = run(1.0, 1.0, 3.0, 3.0, 1), r2 = run(1.0, 1.0, 3.0, 3.0, 2);
    CHECK(std::fma(-(1.0 / 3.0), 3.0, 1.0) > 0.0);
    CHECK_EQ(r2.lo, r1.lo);
    CHECK(r2.lo < 1.0 - 1.0 / 3.0);
    CHECK_EQ(r2.hi, 1.0);
    CHECK(r1.hi > 1.0);
    CHECK_EQ(r2.st.agg_exact_full, 1);
    CHECK_EQ(r2.st.agg_exact_plain, 1);
    CHECK_EQ(r2.st.agg_round_vs1, 1);
  }
  // An outward singleton quotient with an inexact numerator: 5 x <= 1 gives x <= fl(0.2) > 0.2, and 1 - fl(0.2) is
  // not a double: y's lower side moved out by the error bound, below the exact 1 - fl(0.2) (TwoSum: y + fl(0.2) <= 1
  // exactly), above =1's.
  {
    const Result r1 = run(1.0, 1.0, 3.0, 5.0, 1), r2 = run(1.0, 1.0, 3.0, 5.0, 2);
    const double u = 1.0 / 5.0;
    CHECK(std::fma(-u, 5.0, 1.0) < 0.0);
    const double t = r2.lo + u, bp = t - r2.lo, e = (r2.lo - (t - bp)) + (u - bp);  // r2.lo + u = t + e exactly
    CHECK(t < 1.0 || (t == 1.0 && e <= 0.0));
    CHECK(r2.lo > r1.lo);
    CHECK_EQ(r2.st.agg_exact_bound, 1);
    CHECK_EQ(r2.st.agg_exact_full, 0);
  }
  // Steps before the aggregation that keep the equation exact or x's bound outward, each shown exact (without them
  // CMS750_4 and snp-02-004-104 took the full widening where the program is =0's): every side plain under 2.
  auto exact_stats = [](Builder& m, PresolveOptions po) {
    po.agg_round = true;
    po.agg_round_exact = true;
    Presolver pre;
    if (!CHECK(pre.run(m.build(), po, kQuiet) == PresolveStatus::Reduced)) return PresolveStats{};
    return pre.stats();
  };
  // Parallel rows with lambda = -1: 2 x + y >= 10 and -2 x - y >= -10 merge into the exact equation 2 x + y = 10.
  {
    Builder m;
    const Index x = m.col(1.0, 0.0, 3.0), y = m.col(1.0, 0.0, 100.0), z = m.col(-1.0, 0.0, 100.0);
    m.row(10.0, kInf, {{x, 2.0}, {y, 1.0}});
    m.row(-10.0, kInf, {{x, -2.0}, {y, -1.0}});
    m.row(-kInf, 50.0, {{y, 1.0}, {z, 1.0}});
    const PresolveStats st = exact_stats(m, only(false, false, true, false, true));
    CHECK_EQ(st.parallel_rows, 1);
    CHECK_EQ(st.agg_exact_plain, 2);
    CHECK_EQ(st.agg_exact_full, 0);
  }
  // An implied bound computed exactly: x + v <= 3 (v >= 0) gives x <= 3, which relax_up keeps at 3 (an integer, w =
  // v): not inward of the exact 3 (implied_exact), and the equation's bounds from it are exact too.
  {
    Builder m;
    const Index x = m.col(1.0, 0.0, 10.0), y = m.col(1.0, 0.0, 100.0), z = m.col(-1.0, 0.0, 100.0);
    const Index v = m.col(-1.0, 0.0, 5.0);
    m.row(-kInf, 3.0, {{x, 1.0}, {v, 1.0}});
    m.row(10.0, 10.0, {{x, 2.0}, {y, 1.0}});
    m.row(-kInf, 50.0, {{y, 1.0}, {z, 1.0}, {v, 1.0}});
    const PresolveStats st = exact_stats(m, only(true, false, false, false, true));
    CHECK(st.agg_exact_plain >= 1);
    CHECK_EQ(st.agg_exact_full, 0);
  }
  // A forcing row at the input bounds: w + t <= 0 (w, t >= 0) puts w at 0, its input bound (src_fix), and fixing it
  // into 2 x + y + w = 10 leaves the equation exact.
  {
    Builder m;
    const Index x = m.col(1.0, 0.0, 3.0), y = m.col(1.0, 0.0, 100.0), z = m.col(-1.0, 0.0, 100.0);
    const Index w = m.col(-1.0, 0.0, 5.0), t = m.col(-1.0, 0.0, 5.0);
    m.row(-kInf, 0.0, {{w, 1.0}, {t, 1.0}});
    m.row(10.0, 10.0, {{x, 2.0}, {y, 1.0}, {w, 1.0}});
    m.row(-kInf, 50.0, {{y, 1.0}, {z, 1.0}, {t, 1.0}});
    const PresolveStats st = exact_stats(m, only(true, false, false, false, true));
    CHECK(st.fixed_cols >= 2);  // w and t
    CHECK(st.agg_exact_plain >= 1);
    CHECK_EQ(st.agg_exact_full, 0);
  }
  milp_test::ScopedEnv env("MILP_AGG_ROUND", "2");
  CHECK(PresolveOptions::from_env().agg_round && PresolveOptions::from_env().agg_round_exact);
  env.set("MILP_AGG_ROUND", "1");
  CHECK(PresolveOptions::from_env().agg_round && !PresolveOptions::from_env().agg_round_exact);
  CHECK(!PresolveOptions{}.agg_round_exact);  // off by default
}

TEST(presolve_parallel_cols_widens_merged_bounds_by_their_rounding) {
  // Two parallel continuous columns merged into y = x_k + s x_j get y's bounds widened by their rounding
  // (PresolveOptions::parcol_round, MILP_PARCOL_ROUND; T-0545). A model of T-0545's directed search (exact optimum
  // -2.70e-8 with b = 0): xk >= 12416132263.827244 and xj <= 211074248485.0631 / 1.7 (a singleton row; the quotient
  // rounds 5.9e-6 inward) nearly cancel in y = xk - 0.1 xj. y's exact lower bound is 2.44e-7, 1.0e-6 below the side
  // t = 1.25e-6 of thr (y - b <= t); merged, it is 1.9e-6, b = 1 is forced and the answer is 9.99. Seen with and
  // without a fused multiply-add (arm64 builds, and arm64 with -ffp-contract=off); the off arm is pinned on arm64
  // with clang only. Both arms with singleton_out off: on (the default since T-0938) it moves the quotient outward, and
  // cures the case by itself.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0545_parcol845.mps");
  constexpr double kOpt = -2.70211745738e-08, kWrong = 9.989999977;
  auto expected = [&](const SolveResult& r, bool on) {
    if (r.status != Status::Optimal || !r.has_solution) return false;
    const bool right = std::abs(r.objective - kOpt) <= 1e-6;
    const bool wrong = std::abs(r.objective - kWrong) <= 1e-6;
#if defined(__aarch64__) && defined(__clang__)
    return on ? right : wrong;
#else
    return right || (!on && wrong);
#endif
  };
  SolverParams params = scaled_params();
  for (const bool on : {false, true}) {
    PresolveOptions po;
    po.singleton_out = false;
    po.parcol_round = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    pre.run(p, po, kQuiet);
    if (!CHECK(on ? pre.stats().parcol_round >= 1 : pre.stats().parcol_round == 0)) {
      std::fprintf(stderr, "  switch %d: %lld bounds widened\n", on, pre.stats().parcol_round);
    }
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(expected(b, on))) {
      std::fprintf(stderr, "  switch %d: presolve alone %s, %.12g\n", on, to_string(b.status), b.objective);
    }
  }
  params.presolve = true;
  milp_test::ScopedEnv env;
  // Nothing set is the default (on since T-0602, with singleton_out since T-0938), then =1 and =0 with
  // MILP_SINGLETON_OUT=0 as above.
  for (const char* value : {static_cast<const char*>(nullptr), "1", "0"}) {
    const bool on = value == nullptr || value[0] == '1';
    env.set("MILP_PARCOL_ROUND", value);
    env.set("MILP_SINGLETON_OUT", value ? "0" : nullptr);
    const long long merges0 = Presolver::parcol_round_total();
    for (const bool deterministic : {false, true}) {
      for (const int threads : {1, 4}) {
        params.deterministic = deterministic;
        params.threads = threads;
        const SolveResult r = solve(m, params);
        if (!CHECK(expected(r, on))) {
          std::fprintf(stderr, "  switch %d, %d threads, deterministic %d: %s, %.12g\n", on, threads, deterministic,
                       to_string(r.status), r.objective);
        }
      }
    }
    // The whole-solve count (T-0602): every solve's top presolve made the merge under the switch, none without it.
    const long long merges = Presolver::parcol_round_total() - merges0;
    if (!CHECK(on ? merges >= 4 : merges == 0)) std::fprintf(stderr, "  switch %d: %lld merges counted\n", on, merges);
  }
  CHECK(PresolveOptions{}.parcol_round);  // the default (on since T-0602; MILP_PARCOL_ROUND=0 switches it off)
  env.set("MILP_PARCOL_ROUND", nullptr);
  CHECK(PresolveOptions::from_env().parcol_round);
}

TEST(presolve_parallel_cols_widened_bound_postsolves_within_column_bounds) {
  // A point at y's widened bound (parcol_round; T-0545's review): y = xk - 0.1 xj at 1.2e11, widened by 4 ulp of
  // the terms to 1.06e-4 below the exact lower bound. The plain split left xk 2e-5 below its bound (xj at the
  // split's other end; up to the miss / |s| on xj in other cases), and postsolve's check re-solved without presolve; the split of a widened merge puts each column at its bound
  // (the miss is beyond kSplitTol) and leaves the 1e-4 in the rows. Model c00098 of the review's directed family.
  const Model m = read_mps_string(
      "NAME c00098\nROWS\n N obj\n G thr\n G lock\n L sj\n L low\nCOLUMNS\n"
      "    xk obj 0.01\n    xk thr -601.1266977709005\n    xk lock -601.1266977709005\n    xk low -601.1266977709005\n"
      "    xj obj -0.001\n    xj thr 60.11266977709005\n    xj lock 60.11266977709005\n    xj sj 6.134334899643235\n"
      "    xj low 60.11266977709005\n"
      "    M1 'MARKER' 'INTORG'\n    b obj 10.0\n    b thr 601.1266977709005\n    M2 'MARKER' 'INTEND'\n"
      "    z obj 0.001\n    z low -601.1266977709005\n"
      "RHS\n    rhs thr -0.010134907538900253\n    rhs lock -3005.643623762041\n    rhs sj 7462567901614.917\n"
      "    rhs low -601126.7069735371\n"
      "BOUNDS\n LO bnd xk 121652437040.06006\n UP bnd xk 121652447040.06006\n LO bnd xj 1216524369400.6003\n"
      " LO bnd b 0.0\n UP bnd b 1.0\n LO bnd z 0.0\nENDATA\n");
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  PresolveOptions po;
  po.parcol_round = true;
  Presolver pre;
  REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
  REQUIRE(pre.stats().parcol_round >= 1);
  const MipProblem& r = pre.reduced();
  Index y = -1;
  for (size_t k = 0; k < pre.col_map().size(); ++k) {
    if (pre.col_map()[k] == 0) y = static_cast<Index>(k);
  }
  REQUIRE(y >= 0);
  std::vector<double> xr(static_cast<size_t>(r.num_cols()), 0.0);
  for (Index k = 0; k < r.num_cols(); ++k) {
    xr[static_cast<size_t>(k)] = std::isfinite(r.col_lb[k]) ? r.col_lb[k] : (std::isfinite(r.col_ub[k]) ? r.col_ub[k] : 0.0);
  }
  // y's exact lower bound is 1.53e-5 (xk's and xj's bounds cancel): the widened one lies below it.
  CHECK(r.col_lb[y] < 0.0);
  const std::vector<double> x = pre.postsolve(xr);
  for (const Index j : {0, 1}) {
    const double lo = p.col_lb[j], up = p.col_ub[j], v = x[static_cast<size_t>(j)];
    if (!CHECK(v >= lo && v <= up)) std::fprintf(stderr, "  col %d = %.17g outside [%.17g, %.17g]\n", j, v, lo, up);
  }
}

TEST(presolve_dual_bound_keeps_the_activity_snapshots_rounding) {
  // A continuous column's dual bound keeps a margin of the activity snapshot's rounding (PresolveOptions::
  // dual_bound_err, MILP_DUALBD_ERR; T-0607). genlow c00821 (T-0604): z (cost 0.001) is locked downwards by row low
  // only, whose other terms -0.276 xk at lb_k = 4.96e11 and 11.50 xj at xj's bound from the singleton row sj cancel
  // to 3.2187e-5; arm64 fuses one product into the snapshot's sum, which holds 2.8663e-5, and the bound z <=
  // 999.99995537 (margin 1e-6) is below every point of the optimum 0.99999862864 (z >= 999.9999936). parallel_cols
  // merges xk and xj, probing then fixes b = 1: 10.99999886. With the switch the margin is the snapshot's error
  // bound, 1.32e-3. The off arm's loss needs the fused sum: pinned on arm64 with clang only. Both arms with singleton_out
  // off: on (the default since T-0938) it moves xj's bound outward, and the off arm loses nothing.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0607_dualbd821.mps");
  constexpr double kOpt = 0.99999862864, kWrong = 10.99999886, kNeed = 999.9999936;
  constexpr bool kFused =
#if defined(__aarch64__) && defined(__clang__)
      true;
#else
      false;
#endif
  auto expected = [&](const SolveResult& r, bool on) {
    if (r.status != Status::Optimal || !r.has_solution) return false;
    const bool right = std::abs(r.objective - kOpt) <= 1e-6;
    const bool wrong = std::abs(r.objective - kWrong) <= 1e-6;
    if (kFused) return on ? right : wrong;
    return right || (!on && wrong);
  };
  SolverParams params = scaled_params();
  for (const bool parcol : {false, true}) {
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.singleton_out = false;
      po.dual_bound_err = on;
      po.parcol_round = parcol;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      pre.run(p, po, kQuiet);
      if (!CHECK(pre.stats().dual_bound_err == (on ? 1 : 0))) {
        std::fprintf(stderr, "  switch %d: %lld continuous dual bounds changed\n", on, pre.stats().dual_bound_err);
      }
      // z (column 3) keeps its dual bound in the reduced model: at least the exact need with the switch.
      double zub = -kInf;
      for (size_t k = 0; k < pre.col_map().size(); ++k) {
        if (pre.col_map()[k] == 3) zub = pre.reduced().col_ub[static_cast<Index>(k)];
      }
      if (!CHECK(on ? zub >= kNeed : (!kFused || zub < kNeed))) {
        std::fprintf(stderr, "  switch %d, parcol_round %d: z <= %.17g\n", on, parcol, zub);
      }
      const SolveResult b = presolved_solve(m, po, params);
      // parcol_round alone does not cure it (its merged bounds are not the binding ones; T-0604).
      if (!CHECK(expected(b, on))) {
        std::fprintf(stderr, "  switch %d, parcol_round %d: presolve alone %s, %.12g\n", on, parcol,
                     to_string(b.status), b.objective);
      }
    }
  }
  params.presolve = true;
  milp_test::ScopedEnv env("MILP_SINGLETON_OUT", "0");
  for (const bool on : {false, true}) {
    env.set("MILP_DUALBD_ERR", on ? "1" : "0");
    for (const bool deterministic : {false, true}) {
      for (const int threads : {1, 4}) {
        params.deterministic = deterministic;
        params.threads = threads;
        // The status the search ended with: off, the wrong point misses row low by 3.2e-6 (a term of 1.4e11), and the
        // answer check (MILP_ANSWER_EXACT, on by default since T-0670) makes its OPTIMAL a NUMERIC.
        const SolveResult r = milp_test::solve_unchecked(m, params);
        if (!CHECK(expected(r, on))) {
          std::fprintf(stderr, "  switch %d, %d threads, deterministic %d: %s, %.12g\n", on, threads, deterministic,
                       to_string(r.status), r.objective);
        }
      }
    }
  }
  // Nothing set is the default (on since T-0602, with parcol_round; singleton_out since T-0938): right, and counted over
  // the whole solve.
  env.set("MILP_DUALBD_ERR", nullptr).set("MILP_SINGLETON_OUT", nullptr);
  const long long changed0 = Presolver::dual_bound_err_total();
  const SolveResult d = solve(m, params);
  if (!CHECK(expected(d, true))) std::fprintf(stderr, "  nothing set: %s, %.12g\n", to_string(d.status), d.objective);
  CHECK(Presolver::dual_bound_err_total() > changed0);
  CHECK(PresolveOptions{}.dual_bound_err);  // the default (on since T-0602; MILP_DUALBD_ERR=0 switches it off)
  CHECK(PresolveOptions::from_env().dual_bound_err);
  env.set("MILP_DUALBD_ERR", "0");
  CHECK(!PresolveOptions::from_env().dual_bound_err);
}

TEST(presolve_dual_bound_integer_keeps_the_activity_snapshots_rounding) {
  // The integer branch of dual_bound_err (T-0607): T-0607's int1 c00144, genlow with z integer in [990, 1010] and
  // the need N = 1000 + 1.6e-5 in row low, whose other terms 145.6 xk at -2.6e11 and 196.3 xj at 1.9e11 cancel. arm64's
  // snapshot (a product fused into the sum) puts the need at 999.99999844, rounded to z <= 1000: the optimum
  // 1.00100003473 (b = 0, z = 1001) is cut, and the run ends at 11.00000034 (b = 1). With the switch the need moves out
  // by the error bound 6.96e-4 before the rounding: z <= 1001. The answer is then 1.000000035, as without presolve: the
  // point b = 0, z = 1000 is short in row thr by less than the rows' rounding allowance (not this switch's matter).
  // The off arm's loss needs the fused sum: pinned on arm64 with clang only.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0607_dualbd_int144.mps");
  constexpr double kNeed = 1001.0, kLost = 11.00000034;
  constexpr bool kFused =
#if defined(__aarch64__) && defined(__clang__)
      true;
#else
      false;
#endif
  // b = 0 (objective about 1.001, or 1.000 at the tolerance-feasible z = 1000); lost: b = 1. The search on 4 threads
  // meets node LPs that fail numerically and may end NUMERIC at the optimum 1.001000035, as it does without presolve
  // (arm64): kept either way while the point is b = 0.
  auto kept = [&](const SolveResult& r) {
    return (r.status == Status::Optimal || r.status == Status::NumericalError) && r.has_solution && r.objective < 2.0;
  };
  auto lost = [&](const SolveResult& r) {
    return r.status == Status::Optimal && r.has_solution && std::abs(r.objective - kLost) <= 1e-6;
  };
  SolverParams params = scaled_params();
  for (const bool parcol : {false, true}) {
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.dual_bound_err = on;
      po.parcol_round = parcol;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      pre.run(p, po, kQuiet);
      const long long moved = pre.stats().dual_bound_err_int;
      // Counted where the switch changes the bound made (z <= 1001, not 1000): on arm64's fused sum; elsewhere the
      // snapshot may round the other way and leave nothing to change.
      if (!CHECK(pre.stats().dual_bound_err == 0 && (on ? moved == 1 || (!kFused && moved == 0) : moved == 0))) {
        std::fprintf(stderr, "  switch %d: %lld continuous, %lld integer\n", on, pre.stats().dual_bound_err, moved);
      }
      double zub = -kInf;
      for (size_t k = 0; k < pre.col_map().size(); ++k) {
        if (pre.col_map()[k] == 3) zub = pre.reduced().col_ub[static_cast<Index>(k)];
      }
      if (!CHECK(on ? zub >= kNeed : (!kFused || zub < kNeed))) {
        std::fprintf(stderr, "  switch %d, parcol_round %d: z <= %.17g\n", on, parcol, zub);
      }
      const SolveResult b = presolved_solve(m, po, params);
      if (!CHECK(on ? kept(b) : kFused ? lost(b) : kept(b) || lost(b))) {
        std::fprintf(stderr, "  switch %d, parcol_round %d: presolve alone %s, %.12g\n", on, parcol,
                     to_string(b.status), b.objective);
      }
    }
  }
  params.presolve = true;
  milp_test::ScopedEnv env;
  for (const bool on : {false, true}) {
    env.set("MILP_DUALBD_ERR", on ? "1" : "0");
    for (const bool deterministic : {false, true}) {
      for (const int threads : {1, 4}) {
        params.deterministic = deterministic;
        params.threads = threads;
        const SolveResult r = solve(m, params);
        if (!CHECK(on ? kept(r) : kFused ? lost(r) : kept(r) || lost(r))) {
          std::fprintf(stderr, "  switch %d, %d threads, deterministic %d: %s, %.12g\n", on, threads, deterministic,
                       to_string(r.status), r.objective);
        }
      }
    }
  }
}

TEST(presolve_dual_bound_err_counts_the_bounds_it_changes) {
  // dual_bound_err's counters (T-0607) count a dual bound where the bound made, or none made, is not today's: a
  // presolve that counts none is the one without the switch. A margin widened or a need moved that leaves the bound
  // made as it is counts nothing (the first count of d3da01b6 counted these: 55 of the 240 benchmark models, nw04
  // 324924 times, and not one presolved model changed).
  // - binary x: the need 1 less the row allowance 1e-15 (a = 1e6) moved out by 1.78e-15 rounds to 2, not 1; ub 1 either
  //   way, no bound made.
  // - continuous z: the others' terms 1e12 y1 - 1e12 y2 cancel at their bounds, the need 1 gets the margin 2.66e-3
  //   (not 2e-9). With ub 1.0005 neither 1 nor 1.00266 tightens it by 1e-3: none made. With ub 10 the bound is
  //   1.00266, not 1: counted.
  auto binary = [] {
    return read_mps_string("NAME dbcount1\n"
                           "ROWS\n"
                           " N  OBJ\n"
                           " G  r\n"
                           "COLUMNS\n"
                           "    MARKER  'MARKER'  'INTORG'\n"
                           "    x  OBJ  1  r  1000000\n"
                           "    MARKER  'MARKER'  'INTEND'\n"
                           "    y1  OBJ  1  r  1\n"
                           "    y2  OBJ  1  r  1\n"
                           "    y3  OBJ  1  r  1\n"
                           "RHS\n"
                           "    RHS  r  1000000\n"
                           "BOUNDS\n"
                           " UP BND  x  1\n"
                           " UP BND  y1  1000000\n"
                           " UP BND  y2  1000000\n"
                           " UP BND  y3  1000000\n"
                           "ENDATA\n");
  };
  auto continuous = [](const char* zub) {
    return read_mps_string(std::string("NAME dbcount2\n"
                                       "ROWS\n"
                                       " N  OBJ\n"
                                       " G  r\n"
                                       " G  s\n"
                                       "COLUMNS\n"
                                       "    z  OBJ  1  r  1\n"
                                       "    y1  OBJ  1  r  1000000000000\n"
                                       "    y1  s  1\n"
                                       "    y2  OBJ  1  r  -1000000000000\n"
                                       "    y2  s  -1\n"
                                       "RHS\n"
                                       "    RHS  r  1  s  0.5\n"
                                       "BOUNDS\n"
                                       " UP BND  z  ") +
                           zub +
                           "\n"
                           " LO BND  y1  1\n"
                           " UP BND  y1  2\n"
                           " UP BND  y2  1\n"
                           "ENDATA\n");
  };
  struct Case {
    const char* name;
    Model m;
    long long cont, integer;  // counted with the switch
  };
  const Case cases[] = {{"binary", binary(), 0, 0},
                        {"continuous, ub 1.0005", continuous("1.0005"), 0, 0},
                        {"continuous, ub 10", continuous("10"), 1, 0}};
  const SolverParams params = scaled_params();
  for (const Case& c : cases) {
    long long dual_bounds[2] = {0, 0}, bound_changes[2] = {0, 0};
    for (const bool on : {false, true}) {
      PresolveOptions po;
      po.dual_bound_err = on;
      MipProblem p;
      REQUIRE(MipProblem::from_model(c.m, &p));
      Presolver pre;
      pre.run(p, po, kQuiet);
      const PresolveStats& s = pre.stats();
      if (!CHECK(s.dual_bound_err == (on ? c.cont : 0) && s.dual_bound_err_int == (on ? c.integer : 0))) {
        std::fprintf(stderr, "  %s, switch %d: %lld continuous, %lld integer\n", c.name, on, s.dual_bound_err,
                     s.dual_bound_err_int);
      }
      dual_bounds[on] = s.dual_bounds;
      bound_changes[on] = s.bound_changes;
      const SolveResult r = presolved_solve(c.m, po, params);
      if (!CHECK(r.status == Status::Optimal && std::abs(r.objective - 1.0) <= 1e-6)) {
        std::fprintf(stderr, "  %s, switch %d: %s, %.12g\n", c.name, on, to_string(r.status), r.objective);
      }
    }
    // Counted none: the same steps as without the switch. (The counted case makes a dual bound either way, 1.00266
    // or 1.)
    CHECK(dual_bounds[0] == dual_bounds[1] && bound_changes[0] == bound_changes[1]);
  }
}

TEST(presolve_dominated_columns_keep_the_rows_rounding) {
  // The dominated-column step moves its quotients out by their rows' rounding (PresolveOptions::dominated_carry,
  // MILP_DOM_CARRY; T-0703). Three of T-0693's constructed models (its presolve family, seed 1), wrong at default
  // settings in every release since v0.7.1. Each has two binaries at cost -1 and free or one-sided continuous columns at
  // cost 0. Coefficient tightening shrinks the binaries' coefficients in their common row to the size of the row's
  // continuous part (3126: 2 and 1048576 to 1.73e-6) and leaves the side's rounding where it was (3.84e-11, 2.2e-5 in
  // the column): the step read 1 - 2e-5 as 0 and fixed a binary, OPTIMAL -1.
  //
  // The optimum is -2, by exact enumeration: the four assignments of the binaries cost 0, -1, -1 and -2, and the
  // cheapest has a point that meets every row (T-0693's exactlp.py, in rational arithmetic). x is that point in doubles,
  // checked here without rounding: every bound exactly, every row within 2e-10 (the rounding of x itself).
  struct Case {
    const char* file;
    std::vector<double> x;
  };
  const Case cases[] = {
      {"t0703_presolve2904.mps",
       {1.2293457496426204e-07, 2049.0, 1.0, 0.3247069242642937, 1.0, 7.0, 36.211466439688714}},
      {"t0703_presolve3126.mps", {3.029902772319934e-07, -1.6537759039469016e-06, 1.0, 1.0}},
      {"t0703_presolve4946.mps", {1.0, -0.23912352425483602, 7.649257882907942e-07, 1.0}}};
  // Off, the loss turns on the rounding of the sides: pinned on arm64 with clang, where it was found; elsewhere an off
  // solve may be right.
  constexpr bool kPinned =
#if defined(__aarch64__) && defined(__clang__)
      true;
#else
      false;
#endif
  auto expected = [&](const SolveResult& r, bool on) {
    if (r.status != Status::Optimal || !r.has_solution) return false;
    const bool right = std::abs(r.objective + 2.0) <= 1e-6, wrong = std::abs(r.objective + 1.0) <= 1e-6;
    return on ? right : wrong || (!kPinned && right);
  };
  SolverParams params = scaled_params();
  milp_test::ScopedEnv env;
  for (const Case& c : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    REQUIRE(static_cast<size_t>(m.num_cols()) == c.x.size());
    std::vector<milp_test::ExactSum> over(static_cast<size_t>(m.num_rows())), under = over;
    double cost = 0.0, lowest = 0.0;
    for (Index j = 0; j < m.num_cols(); ++j) {
      const double v = c.x[static_cast<size_t>(j)];
      CHECK(v >= m.col_lb[j] && v <= m.col_ub[j]);
      const bool binary = is_integral_type(m.col_type[j]);
      CHECK(binary ? m.col_lb[j] == 0.0 && m.col_ub[j] == 1.0 && m.obj[j] == -1.0 && v == 1.0 : m.obj[j] == 0.0);
      cost += m.obj[j] * v;
      if (binary) lowest += std::min(0.0, m.obj[j]);
      for (Index p = m.A.begin(j); p < m.A.end(j); ++p) {
        over[static_cast<size_t>(m.A.index[p])].add(m.A.value[p], v);
        under[static_cast<size_t>(m.A.index[p])].add(m.A.value[p], v);
      }
    }
    CHECK(cost == -2.0 && lowest == -2.0);
    for (Index i = 0; i < m.num_rows(); ++i) {
      const size_t r = static_cast<size_t>(i);
      if (is_finite(m.row_ub[i])) {
        over[r].add(-m.row_ub[i]), over[r].add(-2e-10);
        if (!CHECK(over[r].sign() <= 0)) std::fprintf(stderr, "  %s: row %d over by %g\n", c.file, i, over[r].value());
      }
      if (is_finite(m.row_lb[i])) {
        under[r].add(-m.row_lb[i]), under[r].add(2e-10);
        if (!CHECK(under[r].sign() >= 0)) std::fprintf(stderr, "  %s: row %d under by %g\n", c.file, i, under[r].value());
      }
    }
    // 2: with dominated_carry_round too (T-0858): this rounding is the sides', no fixed column's tolerance.
    for (const int mode : {0, 1, 2}) {
      const bool on = mode > 0;
      PresolveOptions po;
      po.dominated_carry = on;
      po.dominated_carry_round = mode == 2;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      pre.run(p, po, kQuiet);
      const PresolveStats& s = pre.stats();
      const bool counted = s.dominated_carry == 0 && (on ? s.dominated_carry_int >= 1 || !kPinned : s.dominated_carry_int == 0);
      if (!CHECK(counted)) {
        std::fprintf(stderr, "  %s, switch %d: %lld continuous, %lld integer\n", c.file, mode, s.dominated_carry,
                     s.dominated_carry_int);
      }
      params.presolve = false;
      params.threads = 1;
      const SolveResult b = presolved_solve(m, po, params);
      if (!CHECK(expected(b, on))) {
        std::fprintf(stderr, "  %s, switch %d: presolve alone %s, %.12g\n", c.file, mode, to_string(b.status), b.objective);
      }
      params.presolve = true;
      env.set("MILP_DOM_CARRY", on ? "1" : "0");
      env.set("MILP_DOM_CARRY_ROUND", mode == 2 ? "1" : "0");
      for (const bool deterministic : {false, true}) {
        for (const int threads : {1, 4}) {
          params.deterministic = deterministic;
          params.threads = threads;
          const long long total0 = Presolver::dominated_carry_total();
          const SolveResult r = milp_test::solve_unchecked(m, params);
          const long long total = Presolver::dominated_carry_total() - total0;
          if (!CHECK(expected(r, on)) || !CHECK(on ? total > 0 || !kPinned : total == 0)) {
            std::fprintf(stderr, "  %s, switch %d, %d threads, deterministic %d: %s, %.12g, counted %lld\n", c.file, mode,
                         threads, deterministic, to_string(r.status), r.objective, total);
          }
        }
      }
    }
    env.set("MILP_DOM_CARRY", nullptr);
    env.set("MILP_DOM_CARRY_ROUND", nullptr);
  }
  CHECK(PresolveOptions{}.dominated_carry);  // the default (on since T-0830)
  CHECK(PresolveOptions::from_env().dominated_carry);
  env.set("MILP_DOM_CARRY", "1");
  CHECK(PresolveOptions::from_env().dominated_carry);
  env.set("MILP_DOM_CARRY", "0");
  CHECK(!PresolveOptions::from_env().dominated_carry);
}

TEST(presolve_dominated_columns_leave_out_the_fixed_columns_tolerance) {
  // dominated_carry_round (MILP_DOM_CARRY_ROUND; T-0858), after neos-1171448: x_k + x_j + t_1 + ... + t_22 <= 3, x_k and
  // x_j in [0, 3] at the same cost, each t_i >= 0 fixed at 0 by a row of its own. x_j = 3 leaves x_k nothing. Each t_i's
  // row gives it the margin feas_tol, and the 22 of them are 2.2e-5 in the carry of the common row, which
  // dominated_carry reads as rounding: x_k stays. They are tolerance only, unless the rows that bound the t_i are rounded
  // (`big`: 1e11 f with f fixed at 1 goes into their sides, 4.4e-5 each): then x_k stays with both switches.
  enum class How {
    Singleton,  // t_i <= 0
    Chain,      // s = 0 and t_i + s = 0, both free: the tolerance of s in t_i's row goes on to t_i
    Lower,      // t_i >= 0 by its row, at most 0 and with -1 in the common row
    Forcing,    // t_i + u + r + s <= 0 (`big` in this row) with u >= 0 forces t_i once t_i + r >= 0, r + s = 0, s = 0 bound it
    Implied,    // the same with t_i + q >= 0, q in [-1, 0], and `big` there: propagation has t_i >= 0 from it
    Settle,     // t_i >= 0 and t_i <= 1 (`big` in this one) as rows, at cost 1: dual fixing puts it at 0
    Parallel,   // twice the common row beside it
    Subst,      // y = -z + t_1 + ... put into x_k + x_j + y + 2 z <= 3
    Integer     // x_k, x_j binary and the side 1.99999: x_k <= 0.99999
  };
  const std::pair<const char*, How> hows[] = {{"singleton", How::Singleton}, {"chain", How::Chain},
                                              {"lower", How::Lower},         {"forcing", How::Forcing},
                                              {"implied", How::Implied},     {"settle", How::Settle},
                                              {"parallel", How::Parallel},   {"subst", How::Subst},
                                              {"integer", How::Integer}};
  for (const auto& [name, how] : hows) {
    for (const bool big : {false, true}) {
      const bool integer = how == How::Integer, forced = how == How::Forcing || how == How::Implied;
      const bool settle = how == How::Settle;  // the rounding is in the margin of the bound that t_i is not at
      const double top = integer ? 1.0 : 3.0, side = integer ? 1.99999 : 3.0;
      Builder b;
      const Index xk = b.col(-1.0, 0.0, top, integer), xj = b.col(-1.0, 0.0, top, integer);
      std::vector<std::pair<Index, double>> common{{xk, 1.0}, {xj, 1.0}}, equation;
      const Index f = b.col(0.0, 1.0, 1.0);
      // The terms against 0, above and below as `up` and `low` say: with large, 1e11 f is added to them and 1e11 to the side.
      auto zero = [&](const std::vector<std::pair<Index, double>>& terms, bool low, bool up, bool large) {
        const double at = large ? 1e11 : 0.0;
        const Index r = b.row(low ? at : -kInf, up ? at : kInf, terms);
        if (large) b.b.add_coef(r, f, 1e11);
      };
      for (int i = 0; i < 22; ++i) {
        const Index t = b.col(settle ? 1.0 : 0.0, how == How::Chain || how == How::Lower || forced || settle ? -kInf : 0.0,
                              how == How::Lower ? 0.0 : kInf);
        if (how == How::Chain) {
          const Index s = b.col(0.0, -kInf, kInf);
          zero({{s, 1.0}}, true, true, big);
          zero({{t, 1.0}, {s, 1.0}}, true, true, false);
        } else if (forced) {
          const bool implied = how == How::Implied;
          const Index r = b.col(0.0, -kInf, kInf), s = b.col(0.0, -kInf, kInf);
          const Index u = b.col(1.0, 0.0, kInf);  // (at cost 0 it would dominate t_i, as q would)
          const Index q = implied ? b.col(1.0, -1.0, 0.0) : r;
          zero({{t, 1.0}, {q, 1.0}}, true, false, big && implied);
          zero({{t, 1.0}, {u, 1.0}, {r, 1.0}, {s, 1.0}}, false, true, big && !implied);
          zero({{r, 1.0}, {s, 1.0}}, true, true, false);
          zero({{s, 1.0}}, true, true, false);
        } else if (settle) {
          zero({{t, 1.0}}, true, false, false);
          const Index r = b.row(-kInf, big ? 1e11 + 1.0 : 1.0, {{t, 1.0}});
          if (big) b.b.add_coef(r, f, 1e11);
        } else {
          zero({{t, 1.0}}, how == How::Lower, how != How::Lower, big);
        }
        (how == How::Subst ? equation : common).emplace_back(t, how == How::Subst || how == How::Lower ? -1.0 : 1.0);
      }
      if (how == How::Subst) {
        const Index y = b.col(0.0, -kInf, kInf), z = b.col(0.0, 0.0, 1.0);
        common.emplace_back(y, 1.0), common.emplace_back(z, 2.0);
        equation.emplace_back(y, 1.0), equation.emplace_back(z, 1.0);
        b.row(0.0, 0.0, equation);
      }
      if (settle || how == How::Implied) {  // y = 0, a round or two later: until then the common row decides nothing
        const Index y = b.col(0.0, -kInf, kInf), z = b.col(0.0, -kInf, kInf), w = b.col(0.0, -kInf, kInf);
        common.emplace_back(y, 1.0);
        zero({{y, 1.0}, {z, 1.0}}, true, true, false);
        zero({{z, 1.0}, {w, 1.0}}, true, true, false);
        zero({{w, 1.0}}, true, true, false);
      }
      b.row(-kInf, side, common);
      if (how == How::Parallel) {
        for (auto& e : common) e.second *= 2.0;
        b.row(-kInf, 2.0 * side, common);
      }
      const MipProblem p = b.build();
      for (const int mode : {0, 1, 2, 3}) {  // off, dominated_carry, both, dominated_carry_round alone (no effect)
        PresolveOptions o = only(forced, false, how == How::Parallel, settle, how == How::Subst);
        o.substitution = how == How::Subst;
        o.dominated_cols = true;
        o.dominated_carry = mode == 1 || mode == 2;
        o.dominated_carry_round = mode >= 2;
        Presolver pre;
        REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
        const PresolveStats& s = pre.stats();
        const bool kept = reduced_index(pre, xk) >= 0 && reduced_index(pre, xj) >= 0;
        const bool rounded = big && !settle;  // what the t_i bring into the common row
        const bool want_kept = mode == 1 || (mode == 2 && rounded);
        const long long carry = integer ? s.dominated_carry_int : s.dominated_carry;
        const long long round = integer ? s.dominated_carry_round_int : s.dominated_carry_round;
        const long long other = integer ? s.dominated_carry + s.dominated_carry_round
                                        : s.dominated_carry_int + s.dominated_carry_round_int;
        if (!CHECK(kept == want_kept) || !CHECK(want_kept ? carry >= 1 : carry == 0) ||
            !CHECK(mode == 2 && !rounded ? round >= 1 : round == 0) || !CHECK(other == 0)) {
          std::fprintf(stderr, "  %s, big %d, mode %d: both %s, counted %lld, %lld (round), %lld other, %lld dominated\n",
                       name, big, mode, kept ? "kept" : "not kept", carry, round, other, s.dominated);
        }
      }
    }
  }
  milp_test::ScopedEnv env;
  env.set("MILP_DOM_CARRY_ROUND", nullptr);
  CHECK(PresolveOptions{}.dominated_carry_round);  // the default (on since T-0830)
  CHECK(PresolveOptions::from_env().dominated_carry_round);
  env.set("MILP_DOM_CARRY_ROUND", "1");
  CHECK(PresolveOptions::from_env().dominated_carry_round);
  env.set("MILP_DOM_CARRY_ROUND", "0");
  CHECK(!PresolveOptions::from_env().dominated_carry_round);
}

TEST(presolve_dominated_columns_rounding_decides_each_branch) {
  // Each decision of the dominated-column step with dominated_carry (T-0703), alone, on both signs of the row. x_j (the
  // dominating one) and x_k lie in one row with 1e11 u - 1e11 v, u in [1, 2], v in [0, 1]: the others' least activity is
  // 0 from terms of 1e11 each, with an error bound of 4 * 2^-53 * 4 entries * 2e11 = 3.6e-4 in the row. A quotient
  // further than that from the next integer (or from the lower bound) is decided as without the switch, and nothing is
  // counted; one nearer is left alone and counted.
  //   integer:    2 xk + xj + ... <= side, costs -1: with xj = 1, xk <= (side - 1) / 2, 0.9999 or 0.5 (error 1.8e-4).
  //   continuous: the same row; xk is fixed where that is <= 0: 0 (the error leaves 1.8e-4) or -0.25.
  //   let go:     0.5 xk + xj + ... >= side, costs 2 and 1: xk = 0 outright where xj = 1 alone meets the row, side 1 (not
  //               with the error) or 0.9.
  enum class Kind { Integer, Continuous, LetGo };
  struct Case {
    const char* name;
    Kind kind;
    double side;
    bool near;  // nearer than the error: left alone with the switch
  };
  const Case cases[] = {{"integer, 0.9999", Kind::Integer, 2.9998, true},     {"integer, 0.5", Kind::Integer, 2.0, false},
                        {"continuous, 0", Kind::Continuous, 1.0, true},       {"continuous, -0.25", Kind::Continuous, 0.5, false},
                        {"let go, side 1", Kind::LetGo, 1.0, true},           {"let go, side 0.9", Kind::LetGo, 0.9, false}};
  for (const Case& c : cases) {
    for (const double sign : {1.0, -1.0}) {
      const bool cover = c.kind == Kind::LetGo, integer = c.kind != Kind::Continuous;
      Builder b;
      const Index xk = b.col(cover ? 2.0 : -1.0, 0.0, 1.0, integer);
      const Index xj = b.col(cover ? 1.0 : -1.0, 0.0, 1.0, integer);
      const Index u = b.col(cover ? 1.0 : -5.0, 1.0, 2.0), v = b.col(cover ? 0.0 : 1.0, 0.0, 1.0);
      const double big = sign * 1e11, side = sign * c.side;
      const bool upper = cover == (sign < 0.0);
      b.row(upper ? -kInf : side, upper ? side : kInf, {{xk, sign * (cover ? 0.5 : 2.0)}, {xj, sign}, {u, big}, {v, -big}});
      const MipProblem p = b.build();
      for (const bool on : {false, true}) {
        PresolveOptions o = only(false, false, false, false, false);
        o.dominated_cols = true;
        o.dominated_carry = on;
        Presolver pre;
        REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
        const PresolveStats& s = pre.stats();
        const bool kept = reduced_index(pre, xk) >= 0;
        const bool want_kept = on && c.near;
        const long long counted = integer ? s.dominated_carry_int : s.dominated_carry;
        const long long other = integer ? s.dominated_carry : s.dominated_carry_int;
        if (!CHECK(kept == want_kept) || !CHECK(want_kept ? counted >= 1 : counted == 0) || !CHECK(other == 0)) {
          std::fprintf(stderr, "  %s, sign %g, switch %d: xk %s, %lld continuous, %lld integer, %lld dominated\n", c.name,
                       sign, on, kept ? "kept" : "fixed", s.dominated_carry, s.dominated_carry_int, s.dominated);
        }
      }
    }
  }
}

TEST(presolve_side_record_is_of_the_side_stored) {
  // The recorded rounding of a side is that of the side stored (PresolveOptions::side_record, MILP_SIDE_RECORD;
  // T-0485). Scaled fuzz substitution 4780003 #9734, default settings, arm64 builds (clang): aggregating column 8 moves
  // row 2's side to -52657185.7162253..., fused one ulp (7.5e-9) from the side whose rounding was recorded;
  // MILP_SIDE_EXACT moved it by the record to ...401 (the exact side's nearest is ...393), and aggregating column 2 out
  // of that equation (column 6's coefficient 4.9e-4) put 1.5e-5 on column 6's bound, against an equation that fixes
  // it: "column 6 has empty domain", INFEASIBLE for -11.75. Builds that do not fuse are right in both arms, so the off
  // arm may be either. 1 is the cure, 3 everything; 2 alone does not touch this case. MILP_SIDE_EXACT is on here (its
  // default is off since T-0519, which keeps the case right whatever the record); the full pipeline runs both.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0485_substitution9734.mps");
  const double opt = -11.7500000057, tol = 1e-6 * 11.75;
  SolverParams params = scaled_params();
  // agg_round (T-0537, the default since T-0549) cures it too, with the record's first fix off: the bound carried to
  // column 6 is widened by its rounding (T-0537's replay); 2, its true rounding only (agg_round_exact; T-0584), too.
  // side_nearest (T-0603) stores the side nearest the exact one, on every platform: the stored side and the one whose
  // rounding is recorded agree whatever the compiler fuses, so it cures the case alone too (mask 0, agg_round off).
  for (const bool nearest : {false, true}) {
    for (const int agg_round : {0, 1, 2}) {
      for (const int mask : {0, 1, 2, 3}) {
        PresolveOptions po;
        po.side_exact = true;
        po.side_record = mask;
        po.agg_round = agg_round != 0;
        po.agg_round_exact = agg_round == 2;
        po.side_nearest = nearest;
        const SolveResult b = presolved_solve(m, po, params);
        const bool on = (mask & 1) || agg_round != 0 || nearest;
        const bool right = b.status == Status::Optimal && b.has_solution && std::abs(b.objective - opt) <= tol;
        if (!CHECK(right || (!on && b.status == Status::Infeasible))) {
          std::fprintf(stderr, "  mask %d, agg_round %d, nearest %d: presolve alone %s, %.12g\n", mask, agg_round,
                       nearest, to_string(b.status), b.objective);
        }
        if (right) CHECK(scaled_violation(m, b.x) <= 1e-6);
      }
    }
  }
  params.presolve = true;
  // The record's mask, side_exact, MILP_AGG_ROUND and side_nearest; nullptr: the default.
  struct Setting {
    const char* mask;
    const char* side;
    const char* agg;
    const char* nearest;
  };
  // {"0", "1"}: the record off, right by agg_round's default (T-0549), and by its true rounding only (2; T-0584).
  for (const auto& [mask, side, agg, nearest] :
       {Setting{nullptr, nullptr, nullptr, nullptr}, Setting{nullptr, "1", nullptr, nullptr},
        Setting{"1", "1", nullptr, nullptr}, Setting{"3", "1", nullptr, nullptr}, Setting{"0", "1", nullptr, nullptr},
        Setting{"0", "1", "2", nullptr}, Setting{nullptr, nullptr, nullptr, "1"}, Setting{nullptr, "1", nullptr, "1"},
        Setting{"0", "1", nullptr, "1"}, Setting{"0", "1", "2", "1"}, Setting{nullptr, nullptr, nullptr, "0"}}) {
    milp_test::ScopedEnv env("MILP_SIDE_RECORD", mask);
    env.set("MILP_SIDE_EXACT", side);
    env.set("MILP_AGG_ROUND", agg);
    env.set("MILP_SIDE_NEAREST", nearest);
    for (const bool deterministic : {false, true}) {
      for (const int threads : {1, 4}) {
        params.deterministic = deterministic;
        params.threads = threads;
        const SolveResult r = solve(m, params);
        if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK_NEAR(r.objective, opt, tol)) {
          std::fprintf(stderr,
                       "  mask %s, side_exact %s, agg_round %s, nearest %s, %d threads, deterministic %d: %.12g\n",
                       mask ? mask : "unset", side ? side : "unset", agg ? agg : "unset",
                       nearest ? nearest : "unset", threads, deterministic, r.objective);
        }
      }
    }
  }
  CHECK_EQ(PresolveOptions{}.side_record, 3);  // the default (on since T-0487; MILP_SIDE_RECORD=0 switches it off)
  const milp_test::ScopedEnv unset("MILP_SIDE_RECORD", nullptr);  // the test run's environment may set it
  CHECK_EQ(PresolveOptions::from_env().side_record, 3);
}

TEST(presolve_step_residual_exact_for_a_fused_value) {
  // step_residual (side_record, T-0485): s - a b - r for r the stored value of s - a b, fused or not, against integer
  // arithmetic: a, b below 2^31, so a b below 2^62 (inexact in a double) and every rounding a small integer. TwoSum
  // alone (the off arm, PresolveWork::step_err) is wrong for a fused r where the sum cancels.
  std::mt19937_64 rng(4850001);
  int twosum_wrong = 0;
  for (int it = 0; it < 30000; ++it) {
    const double a = static_cast<double>((1LL << 30) + static_cast<long long>(rng() >> 34));
    const double b = static_cast<double>((1LL << 30) + static_cast<long long>(rng() >> 34)) * (it % 2 ? 1.0 : -1.0);
    const long long ab = static_cast<long long>(a) * static_cast<long long>(b);
    const double p = a * b;
    // s: a b rounded (a full cancellation), a few ulps from it, its half, or any size.
    double s = p;
    if (it % 5 == 1) s = p + 512.0 * static_cast<double>(static_cast<int>(rng() % 9) - 4);
    if (it % 5 == 2) s = 0.5 * p;
    if (it % 5 >= 3) s = std::trunc(std::ldexp(static_cast<double>(static_cast<long long>(rng()) >> 11), static_cast<int>(rng() % 60) - 50));
    const double unfused = s - p;
    for (const double r : {unfused, std::fma(-a, b, s)}) {
      const double exact = static_cast<double>(static_cast<long long>(s) - ab - static_cast<long long>(r));
      if (!CHECK_EQ(step_residual(s, a, b, r), exact)) {
        std::fprintf(stderr, "  %.17g - %.17g * %.17g, stored %.17g\n", s, a, b, r);
      }
      const double bv = r - s, av = r - bv;
      const double two = ((s - av) + (-p - bv)) - std::fma(a, b, -p);
      twosum_wrong += two != exact;
    }
  }
  CHECK(twosum_wrong > 1000);
}

TEST(presolve_nearest_side_is_one_rounding_with_its_record) {
  // nearest_side (side_nearest, T-0603) against integer arithmetic, as step_residual's test: a, b below 2^31, s an
  // integer, so the exact side x = s - a b is an integer below 2^63 and every value here an integral double. The side
  // returned is the double nearest x (ties to even), the same on every platform, and the record taken against
  // fl(s - fl(a b)), x - v, becomes x - w exactly. w lies on either side of x by up to half an ulp: a lower side
  // tighter than its exact side (w > x) is recorded as such (x - w < 0), so whatever reads the side with its record
  // reads x; both directions occur here many times.
  std::mt19937_64 rng(6030001);
  int differs = 0, above = 0, below = 0;
  for (int it = 0; it < 30000; ++it) {
    const double a = static_cast<double>((1LL << 30) + static_cast<long long>(rng() >> 34));
    const double b = static_cast<double>((1LL << 30) + static_cast<long long>(rng() >> 34)) * (it % 2 ? 1.0 : -1.0);
    const long long ab = static_cast<long long>(a) * static_cast<long long>(b);
    const double p = a * b;
    double s = p;
    if (it % 5 == 1) s = p + 512.0 * static_cast<double>(static_cast<int>(rng() % 9) - 4);
    if (it % 5 == 2) s = 0.5 * p;
    if (it % 5 >= 3) s = std::trunc(std::ldexp(static_cast<double>(static_cast<long long>(rng()) >> 11), static_cast<int>(rng() % 60) - 50));
    const long long x = static_cast<long long>(s) - ab;
    const double v = s - p;
    const long long rec0 = x - static_cast<long long>(v);
    double rec = static_cast<double>(rec0);
    REQUIRE(static_cast<long long>(rec) == rec0);
    const double w = nearest_side(s, a, b, rec);
    const long long wi = static_cast<long long>(w);
    // Nearest: no double closer to x on either side (the neighbours of w are integral too, |w| >= 2^53 whenever w
    // is not x itself).
    const long long dn = static_cast<long long>(std::nextafter(w, -kInf)), up = static_cast<long long>(std::nextafter(w, kInf));
    const unsigned long long d = static_cast<unsigned long long>(std::llabs(x - wi));
    const bool nearest = d <= static_cast<unsigned long long>(std::llabs(x - dn)) &&
                         d <= static_cast<unsigned long long>(std::llabs(x - up));
    if (!CHECK(nearest && w == std::fma(-a, b, s) && static_cast<long long>(rec) == x - wi)) {
      std::fprintf(stderr, "  %.17g - %.17g * %.17g: stored %.17g, record %.17g, exact %lld\n", s, a, b, w, rec, x);
    }
    differs += w != v;
    above += wi > x;
    below += wi < x;
  }
  CHECK(differs > 1000 && above > 1000 && below > 1000);
  // One by hand, a lower side that nearest rounds inward: a = 2^31 + 1, b = 2^31 + 5, a b = 2^62 + 3 2^32 + 5, whose
  // double is 5 below; s = fl(a b) + 2^55. fl(s - fl(a b)) = 2^55, 5 above the exact 2^55 - 5; the nearest double is
  // 2^55 - 4 (the doubles below 2^55 are 4 apart), 1 above it: tighter than exact, and the record says so (-1).
  {
    const double a = std::ldexp(1.0, 31) + 1.0, b = std::ldexp(1.0, 31) + 5.0;
    const double p = a * b;
    REQUIRE(std::fma(a, b, -p) == 5.0);
    const double s = p + std::ldexp(1.0, 55);
    double rec = -5.0;  // the exact side less fl(s - fl(a b))
    const double w = nearest_side(s, a, b, rec);
    CHECK_EQ(w, std::ldexp(1.0, 55) - 4.0);
    CHECK_EQ(rec, -1.0);
  }
}

TEST(presolve_side_nearest_stores_the_nearest_side) {
  // A substitution stores the side nearest s - f rhs (PresolveOptions::side_nearest, MILP_SIDE_NEAREST; T-0603, on
  // since T-0611), on every platform. #11610's pair (scaled_near_parallel 5560003, T-0600): x1 = -134217772 + 2160 x0
  // into a row at 6.9e10 with f = -512.8622087465824. fl(s - fl(f rhs)) (side_record's bit 1, the default until
  // T-0611, and with MILP_SIDE_NEAREST=0) is -871.8657531738281, 5.28e-6 above the exact -871.8657584580233, a double,
  // which the switch stores.
  const double f = -512.8622087465824, rhs = -134217772.0, s = 68835222129.09944;
  const double exact = -871.8657584580233;
  REQUIRE(std::fma(-f, rhs, s) == exact);
  Builder b;
  const Index x0 = b.col(0.0, 0.0, 1.0, true);
  const Index x1 = b.col(0.0, -1e12, 1e12);
  const Index y = b.col(1.0, 0.0, 1e6);
  const Index z = b.col(1.0, 0.0, 1e6);
  b.row(rhs, rhs, {{x1, 1.0}, {x0, -2160.0}});
  b.row(s, kInf, {{x1, f}, {y, 1.0}, {z, 2.0}});
  const MipProblem m = b.build();
  const double frhs = f * rhs;
  const double unfused = s - frhs;  // what side_record's bit 1 stores
  REQUIRE(unfused == -871.8657531738281);
  for (const bool on : {false, true}) {
    PresolveOptions po = only(false, false, false, false, true);
    po.side_nearest = on;
    po.magnitude_guard = false;  // f rhs = 6.9e10 is beyond its line (#11610 substitutes by probing's equivalence)
    Presolver pre;
    REQUIRE(pre.run(m, po, kQuiet) == PresolveStatus::Reduced);
    CHECK_EQ(pre.stats().aggregations, 1);
    const MipProblem& red = pre.reduced();
    REQUIRE(red.num_rows() == 1);
    const double side = red.row_lb[0];
    if (!CHECK_EQ(side, on ? exact : unfused)) std::fprintf(stderr, "  switch %d: side %.17g\n", on, side);
    CHECK_EQ(pre.stats().record_nearest, on ? 1 : 0);
  }
  CHECK(PresolveOptions{}.side_nearest);  // the default (on since T-0611; MILP_SIDE_NEAREST=0 switches it off)
  milp_test::ScopedEnv env("MILP_SIDE_NEAREST", nullptr);
  CHECK(PresolveOptions::from_env().side_nearest);
  env.set("MILP_SIDE_NEAREST", "0");
  CHECK(!PresolveOptions::from_env().side_nearest);
  env.set("MILP_SIDE_NEAREST", "1");
  CHECK(PresolveOptions::from_env().side_nearest);
}

TEST(presolve_side_nearest_widens_a_side_its_record_leaves_tight) {
  // MILP_SIDE_NEAREST (T-0611): scaled tight_row 2165003 #5191 with MILP_REDUNDANT_ABS=1 (T-0358's model; SCIP exact:
  // optimum -6.00089229212, aj1 = ay1 = 0 and r0 binding; the band's -6.00527239365). Substituting az1 out of link3
  // (f = 1 / -2.2767, not a double) into r0 cancels 8.8e8 to a side of 259: the nearest side is exact to 5.7e-14, but
  // f's rounding times az1 (side_drop, in the record) leaves it 2.2e-8 tighter than r0, which av1 (2.0e-5 in r0, cost
  // -0.061) made 6.6e-5 of the objective: -6.000826348, the optimum cut off, both modes, 1 and 4 threads. The side
  // moves out to the exact side (widen_fixed_side), and the answer is the optimum. Off, fl(s - fl(f rhs)) is 3.9e-8
  // looser than the nearest: -6.000945312, in band.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0358_tight_row5191.mps");
  const ScaledHelperBudget budget;
  const milp_test::ScopedEnv abs("MILP_REDUNDANT_ABS", "1");
  milp_test::ScopedEnv env;
  SolverParams params = scaled_params();
  params.presolve = true;
  const double opt = -6.00089229212, band = -6.00527239365, tol = 1e-6 * std::abs(opt);
  for (const bool on : {true, false}) {
    env.set("MILP_SIDE_NEAREST", on ? "1" : "0");
    for (const bool deterministic : {false, true}) {
      for (const int threads : {1, 4}) {
        params.deterministic = deterministic;
        params.threads = threads;
        const SolveResult r = solve(m, params);
        const bool ok = r.status == Status::Optimal && r.has_solution &&
                        (on ? std::abs(r.objective - opt) <= tol : r.objective >= band && r.objective <= opt + tol);
        if (!CHECK(ok)) {
          std::fprintf(stderr, "  switch %d, %d threads, deterministic %d: %s, %.12g\n", on, threads, deterministic,
                       to_string(r.status), r.objective);
        }
      }
    }
  }
}

TEST(presolve_side_record_of_a_cancelled_coefficient) {
  // The rounding of a substituted coefficient that cancels counts once in its row's record (side_record & 2, T-0485).
  // x1 = -a x0 goes into f x1 + fl(f a) x0 + y <= 1: x0's coefficient fl(f a) - f a cancels to the product's rounding
  // -q and is dropped, so the row's exact side is 1 + q x0, at most 1 + 1e5 q; the singleton row's bound on y, the
  // optimum of max y, takes it from the record (singleton_carry). A fused difference (arm64) counted q twice.
  const double f = 100.3, a = 123.457, range = 1e5;
  const double p = f * a;
  const double q = std::fma(f, a, -p);  // 5.5e-13
  REQUIRE(q > 1e-13);
  Builder b;
  const Index x0 = b.col(0.0, 0.0, range, true);
  const Index x1 = b.col(0.0, -1e9, 1e9);
  const Index y = b.col(-1.0, 0.0, 1e6);
  b.row(0.0, 0.0, {{x1, 1.0}, {x0, a}});
  b.row(-kInf, 1.0, {{x1, f}, {x0, p}, {y, 1.0}});
  const MipProblem m = b.build();
  for (const int mask : {0, 2, 3}) {
    PresolveOptions po = only(false, false, false, false, true);
    po.side_record = mask;
    Presolver pre;
    REQUIRE(pre.run(m, po, kQuiet) == PresolveStatus::Reduced);
    CHECK_EQ(pre.stats().aggregations, 1);
    CHECK_EQ(pre.reduced().num_cols(), 0);
    const double wide = (-pre.reduced().offset - 1.0) / (range * q);  // the record, in units of the exact one
    const bool once = std::abs(wide - 1.0) <= 1e-3, twice = std::abs(wide - 2.0) <= 1e-3;
    if (!CHECK(once || (mask == 0 && twice))) std::fprintf(stderr, "  mask %d: %g times the exact record\n", mask, wide);
#if defined(__aarch64__) && defined(__clang__)
    CHECK(mask == 0 ? twice : once && pre.stats().record_subst == 1);  // the premise: this build fuses
#endif
  }
}

TEST(presolve_implied_integer_kept_off_its_integer_by_a_large_row) {
  // An implied integer whose rounding moves a row by more than 1e-9 is not flagged (PresolveOptions::
  // implied_int_row_dist, MILP_IMPLINT_ROWDIST; T-0375). Scaled fuzz, default settings: x = 0.99999999933 y + w (an
  // equation times 6.2e5; #190: times 4.6e5) was flagged at distance 6.65e-10 from an integer, its bounds
  // [0.9999999993, 1.9999999994] were rounded to [1, 2], and the optimum's y = 1, w = 0 missed the equation by
  // 4.1e-4: -13.95 for -16.94 (near_parallel 3990001 #8140), -4.21 for -6.78 (near_parallel 1590006 #190; one thread),
  // -8.83 for -9.42 (near_parallel 1430002 #2506, found on x86, the same on arm64), the scaled models without
  // presolve. With the switch x stays continuous with its bounds (1 column each).
  // The off arm is pinned on arm64 only, as the cases were found there (the on arm is required everywhere), and with
  // MILP_LP_COL_SCALE=0 (2 by default since T-0771): with it #190's LP finds the optimum's x 2.1e-10 under the rounded
  // bound, inside the tolerance, and the postsolve's clip to that bound moves a row of 2.4e8 by 0.05 (presolve alone;
  // the full pipeline is right).
  struct Case {
    const char* file;
    double opt, off_obj;
  };
  SolverParams params = scaled_params();
  for (const Case& c : {Case{"t0375_near_parallel8140.mps", -16.9428475102, -13.9500711928},
                        Case{"t0375_near_parallel190.mps", -6.78187966537, -4.20648232409},
                        Case{"t0375_near_parallel2506.mps", -9.41739264295, -8.83291324324}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    const double tol = 1e-6 * std::max(1.0, std::abs(c.opt));
    for (const bool on : {false, true}) {
      PresolveOptions po = cures_off();  // T-0413's other three held off: the test reads MILP_IMPLINT_ROWDIST alone
      po.implied_int_row_dist = on;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
      if (!CHECK_EQ(pre.stats().implied_row_far, on ? 1 : 0)) {
        std::fprintf(stderr, "  %s, switch %d: %lld flags dropped\n", c.file, on, pre.stats().implied_row_far);
      }
      const milp_test::ColScale col_scale(on ? milp_test::ColScale::current : 0);
      const SolveResult b = presolved_solve(m, po, params);
      if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
        std::fprintf(stderr, "  %s, switch %d: %s\n", c.file, on, to_string(b.status));
        continue;
      }
      const double v = scaled_violation(m, b.x);
      if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  %s, switch %d: violation %g (scaled)\n", c.file, on, v);
#if defined(__aarch64__)
      const bool right = std::abs(b.objective - (on ? c.opt : c.off_obj)) <= tol;
#else
      const bool right = std::abs(b.objective - c.opt) <= tol || (!on && std::abs(b.objective - c.off_obj) <= tol);
#endif
      if (!CHECK(right)) std::fprintf(stderr, "  %s, switch %d: presolve alone %.12g\n", c.file, on, b.objective);
    }
    // The full pipeline at the default (the four variables unset) and with MILP_IMPLINT_ROWDIST=1 alone: right at one
    // thread and at four, deterministic or not.
    SolverParams full = params;
    full.presolve = true;
    for (const int threads : {1, 4}) {
      for (const bool det : {false, true}) {
        for (const bool alone : {false, true}) {
          full.threads = threads;
          full.deterministic = det;
          milp_test::ScopedEnv env;
          set_cures(env, alone ? "0" : nullptr);
          if (alone) env.set("MILP_IMPLINT_ROWDIST", "1");
          const SolveResult r = solve(m, full);
          if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK(std::abs(r.objective - c.opt) <= tol)) {
            std::fprintf(stderr, "  %s, %s, %d threads, deterministic %d: full pipeline %.12g\n", c.file,
                         alone ? "alone" : "default", threads, det, r.objective);
          }
        }
      }
    }
  }
  CHECK(PresolveOptions{}.implied_int_row_dist);  // the default (on since T-0413; MILP_IMPLINT_ROWDIST=0: off)
  const milp_test::ScopedEnv unset("MILP_IMPLINT_ROWDIST", nullptr);  // the test run's environment may set it
  CHECK(PresolveOptions::from_env().implied_int_row_dist);
}

TEST(presolve_fixing_moves_a_cancelled_side_out_to_its_exact_side) {
  // A side that a fixing left tighter than its exact side moves out to it (PresolveOptions::fix_side_exact,
  // MILP_FIX_SIDE_EXACT; T-0412). Scaled fuzz covering 3960003 #1888, default settings: coefficient tightening ran
  // on r3 while it held 12.84 x7 with x7 in [155713466, 155713467] (2e9), and its side's update rounded at ulp(2e9)
  // (1.15e-7 tighter); fixing x7 rounded 3.2e-8 more, and r3 became -9.174 x12 - 12.845 x2 >= -22.0196642876, which
  // the optimum (x12 = x2 = 1) meets exactly by 4.7e-8 and the stored side misses by 1.07e-7. A lift then turned the
  // miss into a coefficient of 1.1e-7 and the search lost the optimum: 28 for 24 (the model without presolve). With
  // the switch, fixing x7 moves the side out by the recorded 1.54e-7 and r3 is redundant.
  // The off arm is the round-off as the arm64 builds compute it; builds that round otherwise may keep the optimum
  // without the switch, so it is pinned there only (the on arm is required everywhere).
  // MILP_CUT_ROWTOL=128 (the default since T-0442) cures the case too, at the cut: held off.
  const milp_test::ScopedEnv exact_cuts("MILP_CUT_ROWTOL", "0");
  const double opt = 24.0000000438, off_obj = 28.0000000438;
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0412_covering1888.mps");
  const double tol = 1e-6 * std::max(1.0, std::abs(opt));
  auto right_or_pinned = [&](double obj, bool on) {
#if defined(__aarch64__)
    return std::abs(obj - (on ? opt : off_obj)) <= tol;
#else
    return std::abs(obj - opt) <= tol || (!on && std::abs(obj - off_obj) <= tol);
#endif
  };
  SolverParams params = scaled_params();
  for (const bool on : {false, true}) {
    PresolveOptions po = cures_off();  // T-0413's other three held off: the test reads MILP_FIX_SIDE_EXACT alone
    po.fix_side_exact = on;
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    REQUIRE(pre.run(p, po, kQuiet) == PresolveStatus::Reduced);
    if (!CHECK(on ? pre.stats().fix_side_exact >= 1 : pre.stats().fix_side_exact == 0)) {
      std::fprintf(stderr, "  switch %d: %lld sides moved\n", on, pre.stats().fix_side_exact);
    }
    const SolveResult b = presolved_solve(m, po, params);
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  switch %d: %s\n", on, to_string(b.status));
      continue;
    }
    const double v = scaled_violation(m, b.x);
    if (!CHECK(v <= 1e-6)) std::fprintf(stderr, "  switch %d: violation %g (scaled)\n", on, v);
    // Without the switch the tight side cuts the optimum off. This documents the case, not a requirement: a later
    // fix elsewhere may drop the check.
    if (!CHECK(right_or_pinned(b.objective, on))) {
      std::fprintf(stderr, "  switch %d: presolve alone %.12g\n", on, b.objective);
    }
  }
  // The full pipeline takes the switch from the environment, at one thread and at four: the four at 0 (arm 0),
  // MILP_FIX_SIDE_EXACT=1 alone (1), and the default (2: the four variables unset).
  SolverParams full = params;
  full.presolve = true;
  for (const int threads : {1, 4}) {
    full.threads = threads;
    for (const int arm : {0, 1, 2}) {
      milp_test::ScopedEnv env;
      set_cures(env, arm == 2 ? nullptr : "0");
      if (arm == 1) env.set("MILP_FIX_SIDE_EXACT", "1");
      const SolveResult r = solve(m, full);
      if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK(right_or_pinned(r.objective, arm > 0))) {
        std::fprintf(stderr, "  arm %d, %d threads: full pipeline %.12g\n", arm, threads, r.objective);
      }
    }
  }
  CHECK(PresolveOptions{}.fix_side_exact);  // the default (on since T-0413; MILP_FIX_SIDE_EXACT=0 switches it off)
  const milp_test::ScopedEnv unset("MILP_FIX_SIDE_EXACT", nullptr);  // the test run's environment may set it
  CHECK(PresolveOptions::from_env().fix_side_exact);
}

TEST(presolve_forcing_row_keeps_the_tolerance_scale_optimum) {
  // T-0371: two scaled fuzz cases whose optimum a forcing row's slack carried off through another row. tight_row
  // 3000003 #7698: 4.1e-8 of xk1, worth 6.6e5 a unit to r1 (929.80771 for 929.7806); slack 3840002 #10173: one ulp
  // (1.2e-7) of y1 at 9.5e8, worth 750 a unit to s0, which left w2 a bound 8.2e-9 short (6.18e-6 for 3.1e-10).
  // A third of the same cause (T-0463): slack 3990004 #1906, 1.482655322 for 1.482650643.
  struct Case {
    const char* file;
    double opt;
  };
  for (const Case& c : {Case{"t0371_tight_row7698.mps", 929.780597}, Case{"t0371_slack10173.mps", 0.0},
                        Case{"t0399_slack_case1906.mps", 1.48265064286}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    const double tol = 2e-6 * std::max(1.0, std::abs(c.opt));
    // 2: the slack is the model's own, not propagation's margin (T-0431); 3: its move is above 1e-9 as well (T-0493).
    for (const int on : {1, 2, 3}) {
      PresolveOptions po;
      po.forcing_locks = on;
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      pre.run(p, po, kQuiet);
      CHECK(pre.stats().forcing_locked >= 1);
      SolverParams params = scaled_params();
      const SolveResult b = presolved_solve(m, po, params);
      if (CHECK(b.status == Status::Optimal && b.has_solution)) {
        if (!CHECK(std::abs(b.objective - c.opt) <= tol)) {
          std::fprintf(stderr, "  %s, switch %d: %.12g\n", c.file, on, b.objective);
        }
        CHECK(scaled_violation(m, b.x) <= 1e-6);
      }
      // The full pipeline takes the switch from the environment (3: the default, nothing set), at one thread and four.
      params.presolve = true;
      const milp_test::ScopedEnv env("MILP_FORCING_LOCKS", on == 1 ? "1" : on == 2 ? "2" : nullptr);
      for (const int threads : {1, 4}) {
        params.threads = threads;
        const SolveResult r = solve(m, params);
        if (CHECK(r.status == Status::Optimal && r.has_solution) && !CHECK(std::abs(r.objective - c.opt) <= tol)) {
          std::fprintf(stderr, "  %s, switch %d, %d threads: full pipeline %.12g\n", c.file, on, threads, r.objective);
        }
      }
    }
  }
}

TEST(presolve_threshold_pivoting_keeps_the_near_parallel_optimum) {
  // Threshold pivoting (agg_pivot, MILP_AGG_PIVOT; T-0238, scaled fuzz near_parallel 1410002 #5931, #6528 and
  // 2161002 #3814, found by T-0161). The chain x1 = (1 - f) y + w, x2 = M x1 + v (v integer) holds at the optimum
  // (y = 1) within 1e-10 of its first equation only. Probing fixes w, which makes the first equation a doubleton,
  // and aggregating x1 out of it put the miss, times M (17438, 8109, 1029), into the second: v 2e-6 off an integer,
  // and the presolved model's optimum was worse (-2.9647 for -5.7479 in #5931). Declined with the factor above the
  // default limit of 1000 (#3814's 1029 just above it): the optimum of the model without presolve, within the scaled
  // fuzz's allowance.
  struct Case {
    const char* file;
    double opt;
  };
  // The error bound (agg_pivot_bound, MILP_AGG_PIVOT=2; T-0276) declines them as well: the miss it allows times the
  // factor is 17.4, 8.13 and 8.14 times the row's tolerance.
  for (const bool bound : {false, true})
  for (const Case& c : {Case{"t0238_near_parallel5931.mps", -5.747927747}, Case{"t0238_near_parallel6528.mps", -1.580664292},
                        Case{"t0238_near_parallel3814.mps", 0.2573331628}}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    PresolveOptions opt;
    opt.agg_pivot = true;
    opt.agg_pivot_bound = bound;
    const SolveResult b = presolved_solve(m, opt, fuzz_params());
    if (!CHECK(b.status == Status::Optimal && b.has_solution)) {
      std::fprintf(stderr, "  %s: %s\n", c.file, to_string(b.status));
      continue;
    }
    const double e = excess_violation(m, b.x);
    if (!CHECK(e <= 0.0)) std::fprintf(stderr, "  %s: violation %g beyond the allowance\n", c.file, e);
    if (!CHECK_NEAR(b.objective, c.opt, 1e-6 * std::max(1.0, std::abs(c.opt)))) std::fprintf(stderr, "  %s\n", c.file);
  }
  // The case's premise: without it (MILP_AGG_PIVOT=0; on by default since T-0252), #5931's presolved model loses
  // the optimum; and the default has it on.
  CHECK(PresolveOptions{}.agg_pivot);
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0238_near_parallel5931.mps");
  PresolveOptions off;
  off.agg_pivot = false;
  const SolveResult b = presolved_solve(m, off, fuzz_params());
  CHECK(b.status == Status::Optimal && b.objective > -5.0);
}

TEST(presolve_agg_pivot_bound_accepts_exact_integer_relations) {
  // The error bound (MILP_AGG_PIVOT=2; T-0276) on traininstance6's shape: x = y (x continuous in [0, 1], y binary)
  // added into the big-M row c <= 570000 x with the factor 570000, which the limit of 1000 declines. An exact integer
  // relation is accepted at any factor (x is an implied integer, the equation held exactly at every exact point);
  // the same row with x = 0.9999999 y is not one, and its miss times the factor is beyond the row's tolerance.
  for (const double g : {1.0, 0.9999999}) {
    for (const bool bound : {false, true}) {
      Builder b;
      const Index x = b.col(0.0, 0.0, 1.0);
      const Index y = b.col(1000.0, 0.0, 1.0, true);
      const Index c = b.col(-1.0, 0.0, 1e6);
      b.row(0.0, 0.0, {{x, 1.0}, {y, -g}});
      b.row(-kInf, 0.0, {{c, 1.0}, {x, -570000.0}});
      b.row(-kInf, 600000.0, {{c, 1.0}, {y, 100.0}});
      const MipProblem p = b.build();
      PresolveOptions o = only(false, false, false, false, true);
      o.agg_pivot = true;
      o.agg_pivot_bound = bound;
      Presolver pre;
      const long long total0 = Presolver::agg_pivot_bound_total();
      REQUIRE(pre.run(p, o, kQuiet) == PresolveStatus::Reduced);
      const bool accepted = bound && g == 1.0;
      CHECK_EQ(pre.stats().aggregations, accepted ? 1 : 0);
      CHECK_EQ(reduced_index(pre, x) < 0, accepted);
      CHECK_EQ(pre.stats().pivot_skips > 0, !accepted);
      CHECK_EQ(pre.stats().pivot_bound_exact, accepted ? 1 : 0);
      // The count over the process (T-0556): the decisions the bound made otherwise than the limit (here the one
      // accepted above it; the declined one the limit declines too).
      CHECK_EQ(Presolver::agg_pivot_bound_total() - total0, accepted ? 1 : 0);
    }
  }
  // The default is the bound (on since T-0621): MILP_AGG_PIVOT=1 restores the limit, 0 switches threshold pivoting
  // off.
  CHECK(PresolveOptions{}.agg_pivot && PresolveOptions{}.agg_pivot_bound);
  milp_test::ScopedEnv env("MILP_AGG_PIVOT", nullptr);
  CHECK(PresolveOptions::from_env().agg_pivot && PresolveOptions::from_env().agg_pivot_bound);
  env.set("MILP_AGG_PIVOT", "1");
  CHECK(PresolveOptions::from_env().agg_pivot && !PresolveOptions::from_env().agg_pivot_bound);
  env.set("MILP_AGG_PIVOT", "0");
  CHECK(!PresolveOptions::from_env().agg_pivot);
  env.set("MILP_AGG_PIVOT", "2");
  CHECK(PresolveOptions::from_env().agg_pivot && PresolveOptions::from_env().agg_pivot_bound);
}
