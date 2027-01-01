// MILP_FREE_COLS (T-1369; 3 by default since T-1389): bit 1, a continuous column without any bound is substituted out of
// an equation although an integer column of it has a coefficient more than 100 times as large; bit 2, two free continuous
// columns with the same rows are merged although their costs differ, where that is within the rounding recorded for the
// two costs.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "free_cols_models.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

PresolveOptions with_free_cols(int k) {
  PresolveOptions o;
  o.free_cols = k;
  return o;
}

PresolveStats presolve_stats(const Model& m, const PresolveOptions& o, int verbosity = 0) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  Presolver pre;
  pre.run(p, o, Logger(verbosity));
  return pre.stats();
}

SolverParams exact(int threads) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.time_limit = 20.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  p.mip_rel_gap = 0.0;
  p.deterministic = true;
  return p;
}

// p x = y + K z with z integer in [0, top]; x and y are in other rows with w, none of which bounds z.
struct PivotCase {
  double K = 1000.0, top = 1000.0;
  double p = 1.0;
  double x_lb = -kInf, x_ub = kInf, y_lb = -kInf;
  bool tighten = true;  // presolve derives bounds: one of y's gives x one
  bool x_int = false;

  Model model() const {
    ModelBuilder b;
    const Index x = b.add_col("x", 1.0, x_lb, x_ub, x_int ? VarType::Integer : VarType::Continuous);
    const Index y = b.add_col("y", -0.5, y_lb, kInf, VarType::Continuous);
    const Index w = b.add_col("w", 2.0, 0.0, kInf, VarType::Continuous);
    const Index z = b.add_col("z", 0.25 * K, 0.0, top, VarType::Integer);
    const Index def = b.add_row("def", 0.0, 0.0), r1 = b.add_row("r1", 10.5, kInf), r2 = b.add_row("r2", -kInf, 500.5);
    const Index r3 = b.add_row("r3", 3.5, kInf);
    b.add_coef(def, x, p), b.add_coef(def, y, -1.0), b.add_coef(def, z, -K);
    b.add_coef(r1, x, 1.0), b.add_coef(r1, w, 1.0);
    b.add_coef(r2, x, 1.0), b.add_coef(r2, w, -2.0);
    b.add_coef(r3, y, 1.0), b.add_coef(r3, w, 3.0);
    return b.build();
  }
  // The columns that rule 1 substitutes with bits k of the switch.
  long long pivots(int k = 1) const {
    PresolveOptions o = with_free_cols(k);
    o.bound_tightening = tighten;
    return presolve_stats(model(), o).free_pivots;
  }
};

// Two free columns f and g in the same two rows; f's cost after a satellite s = f with the cost e is cf + e.
struct PairCase {
  double cf = -99.9, e = 100.2, cg = 0.3;
  double ag = 1.0;        // g's coefficient in the second row, where f's is 1
  double g_lb = -kInf;
  double unit = 0.0;      // s = f + 2 unit v - unit u with u = unit v: rounded where unit is a decimal

  Model model() const {
    ModelBuilder b;
    const Index z = b.add_col("z", 1.0, 0.0, 3.0, VarType::Integer);
    const Index f = b.add_col("f", cf, -kInf, kInf, VarType::Continuous), g = b.add_col("g", cg, g_lb, kInf, VarType::Continuous);
    for (int k = 0; k < 2; ++k) {
      const Index r = b.add_row("t" + std::to_string(k), 1.0 - k, kInf);
      b.add_coef(r, f, 1.0);
      b.add_coef(r, g, k ? ag : 1.0);
      b.add_coef(r, z, k ? 3.0 : -2.0);
    }
    if (e != 0.0) {
      const Index s = b.add_col("s", e, -kInf, kInf, VarType::Continuous);
      const Index r = b.add_row("sat", 0.0, 0.0);
      b.add_coef(r, s, 1.0);
      b.add_coef(r, f, -1.0);
      if (unit != 0.0) {
        const Index u = b.add_col("u", 0.0, 0.0, 10.0, VarType::Continuous), v = b.add_col("v", 0.0, 0.0, 10.0, VarType::Continuous);
        const Index def = b.add_row("def", 0.0, 0.0);
        b.add_coef(r, v, -2.0 * unit), b.add_coef(r, u, unit);
        b.add_coef(def, u, 1.0), b.add_coef(def, v, -unit);
      }
    }
    return b.build();
  }
  PresolveStats stats(int k) const { return presolve_stats(model(), with_free_cols(k)); }
  long long pairs(int k = 2) const { return stats(k).free_pairs; }
};

}  // namespace

TEST(free_cols_pivot_limits) {
  // The range of the row and the size of the integer column's term, from both sides.
  CHECK_EQ((PivotCase{50.0, 1000.0}.pivots()), 0);  // within 1e-2 of the largest entry: taken without the switch
  CHECK_EQ((PivotCase{1000.0, 1000.0}.pivots()), 1);
  CHECK_EQ((PivotCase{1e6, 17179.0}.pivots()), 1);  // terms of 1.7179e10, below 2^34 = 17179869184
  CHECK_EQ((PivotCase{1e6, 17180.0}.pivots()), 0);  // above
  CHECK_EQ((PivotCase{1000.0, kInf}.pivots()), 0);  // no bound on the term
  CHECK_EQ((PivotCase{1.1e6, 10.0}.pivots()), 0);   // the coefficients' range
  // Without the switch, or with the other bit alone, none.
  CHECK_EQ((PivotCase{1000.0, 1000.0}.pivots(0)), 0);
  CHECK_EQ((PivotCase{1000.0, 1000.0}.pivots(2)), 0);
  CHECK_EQ((PivotCase{1000.0, 1000.0}.pivots(3)), 1);
}

TEST(free_cols_pivot_needs_a_column_without_bounds) {
  // x with one finite bound, its own; y has one too, or it would be the column that goes.
  PivotCase c;
  c.tighten = false;
  c.y_lb = 0.0;
  CHECK_EQ(c.pivots(), 1);  // y's bound alone stops nothing while nobody derives one for x from it
  c.x_lb = -5000.0;
  CHECK_EQ(c.pivots(), 0);
  c.x_lb = -kInf, c.x_ub = 1e9;
  CHECK_EQ(c.pivots(), 0);
  // Derived: x >= 0 from y >= 0 and z >= 0.
  c = PivotCase{};
  CHECK_EQ(c.pivots(), 1);
  c.y_lb = 0.0;
  CHECK_EQ(c.pivots(), 0);
  // An integer column is never one of these.
  c = PivotCase{};
  c.y_lb = 0.0, c.tighten = false, c.x_int = true;
  CHECK_EQ(c.pivots(), 0);
}

TEST(free_cols_pivot_beside_continuous_columns) {
  // The limit of 1e-2 holds against the row's continuous columns: y has a bound, so x is the only candidate.
  PivotCase c;
  c.tighten = false;
  c.y_lb = 0.0;
  c.p = 1.0 / 64;
  CHECK_EQ(c.pivots(), 1);
  c.p = 1.0 / 128;
  CHECK_EQ(c.pivots(), 0);
}

TEST(free_cols_pairs) {
  // Within the rounding of the step and of the three decimals: -99.9 + 100.2 is 51 ulp off 0.3, -1234.5 + 1234.8 819.
  for (const PairCase& c : {PairCase{}, PairCase{-1234.5, 1234.8, 0.3}}) {
    CHECK_EQ(c.pairs(), 1);
    CHECK_EQ(c.pairs(3), 1);
    CHECK_EQ(c.stats(2).parallel_cols, 1);
    CHECK_EQ(c.pairs(0), 0);
    CHECK_EQ(c.pairs(1), 0);
    CHECK_EQ(c.stats(0).parallel_cols, 0);
  }
  // Beyond the rounding: data.
  CHECK_EQ((PairCase{0.1, 0.2, 0.3 + 1e-14}.pairs()), 0);
  CHECK_EQ((PairCase{0x1p45, 0.4, 0x1p45 + 0.6}.pairs()), 0);  // 0.2 of 3.5e13, 6e-15 relative
  // Equal costs, and costs within the 4 ulp of parallel_cols()' own test (0.1 + 0.2 is one off 0.3): merged with the switch
  // and without it, so not by this rule.
  for (const PairCase& c : {PairCase{3.0, 5.0, 8.0}, PairCase{0.1, 0.2, 0.3}}) {
    for (const int k : {0, 2}) {
      const PresolveStats s = c.stats(k);
      CHECK(s.free_pairs == 0 && s.parallel_cols == 1);
    }
  }
}

TEST(free_cols_pairs_keep_input_costs) {
  // Two costs of the input are two numbers, however close they are. One ulp is within parallel_cols()' own 4, which reads
  // them as one with the switch and without it: that is main's answer, and rule 2 adds nothing to it. From 8 ulp on they
  // stay, although the rounding of two decimals could be put to as much by a larger record.
  const double c = 0.3, ulp = 0x1p-54;
  CHECK(c + ulp != c && c + ulp / 4 == c);
  for (const int n : {1, 8, 64, 1024}) {
    const PairCase two{c, 0.0, c + n * ulp};
    const PresolveStats off = two.stats(0), on = two.stats(2);
    CHECK_EQ(on.free_pairs, 0);
    CHECK_EQ(on.parallel_cols, off.parallel_cols);
    CHECK_EQ(on.parallel_cols, n == 1 ? 1 : 0);
  }
}

TEST(free_cols_pairs_need_equal_rows) {
  // One entry of a row that is off by one ulp, up or down, is a row that sees x_j on its own.
  for (const double ag : {1.0 + 0x1p-52, 1.0 - 0x1p-53, 1.0 + 0x1p-50}) {
    PairCase c;
    c.ag = ag;
    CHECK_EQ(c.pairs(), 0);
  }
}

TEST(free_cols_pairs_need_free_columns) {
  PairCase c;
  c.g_lb = -100.0;
  const PresolveStats s = c.stats(2);
  CHECK(s.free_pairs == 0 && s.parallel_cols == 0);
}

TEST(free_cols_pairs_need_a_known_rounding) {
  // s goes by a row that an earlier step has rounded (0.2 v - 0.1 (0.1 v)), and nobody knows by how much: neither is then
  // the rounding of f's cost. The same row in multiples of 1/2 is exact.
  PairCase c;
  c.unit = 0.5;
  CHECK_EQ(c.pairs(), 1);
  c.unit = 0.1;
  CHECK_EQ(c.pairs(), 0);
}

TEST(free_cols_off_with_their_machinery) {
  const Model pivot = PivotCase{}.model(), pair = PairCase{}.model();
  PresolveOptions on = with_free_cols(3);
  CHECK_EQ(presolve_stats(pivot, on).free_pivots, 1);
  CHECK_EQ(presolve_stats(pair, on).free_pairs, 1);
  // Rule 1 not without the substitution of equations, rule 2 not without parallel columns; each leaves the other alone.
  PresolveOptions o = on;
  o.substitution = false;
  CHECK_EQ(presolve_stats(pivot, o).free_pivots, 0);
  o = on;
  o.parallel_cols = false;
  CHECK_EQ(presolve_stats(pair, o).free_pairs, 0);
  CHECK_EQ(presolve_stats(pivot, o).free_pivots, 1);
  // cost_cancel_round has the costs' record for itself: there rule 2 is off, and rule 1 is not.
  o = on;
  o.cost_cancel_round = true;
  CHECK_EQ(presolve_stats(pair, o).free_pairs, 0);
  CHECK_EQ(presolve_stats(pivot, o).free_pivots, 1);
  // Whole solves: neither without presolve, both with it.
  milp_test::ScopedEnv env("MILP_FREE_COLS", "3");
  for (const bool presolve : {false, true}) {
    SolverParams params = exact(1);
    params.presolve = presolve;
    const long long pivots = Presolver::free_pivots_total(), pairs = Presolver::free_pairs_total();
    solve(pivot, params);
    solve(pair, params);
    CHECK_EQ(Presolver::free_pivots_total() - pivots, presolve ? 1 : 0);
    CHECK_EQ(Presolver::free_pairs_total() - pairs, presolve ? 1 : 0);
  }
}

TEST(free_cols_from_env) {
  milp_test::ScopedEnv env("MILP_FREE_COLS", nullptr);
  env.set("MILP_PRESOLVE_OFF", nullptr);
  CHECK_EQ(PresolveOptions::from_env().free_cols, 3);
  struct Case {
    const char* text;
    int value;
  };
  for (const Case& c : {Case{"0", 0}, Case{"1", 1}, Case{"2", 2}, Case{"3", 3}, Case{"9", 3}, Case{"-1", 0}, Case{"", 3}}) {
    env.set("MILP_FREE_COLS", c.text);
    CHECK_EQ(PresolveOptions::from_env().free_cols, c.value);
  }
  env.set("MILP_FREE_COLS", "3");
  for (const char* off : {"free_cols", "all"}) {
    env.set("MILP_PRESOLVE_OFF", off);
    CHECK_EQ(PresolveOptions::from_env().free_cols, 0);
  }
}

TEST(free_cols_ray_of_the_stored_costs) {
  // The answer that changes by design (the class of neos-4984115-canche): f and g cost the same in the decimals, and in the
  // doubles f + g = const is a ray with a gain of 2.8e-15. No bound without the switch; the optimum with it: f + g = 1 at
  // z = 0.
  const Model m = PairCase{}.model();
  milp_test::ScopedEnv env("MILP_FREE_COLS", "0");
  for (const int threads : {1, 4}) {
    env.set("MILP_FREE_COLS", "0");
    const SolveResult off = solve(m, exact(threads));
    CHECK(off.status != Status::Optimal);  // this documents the case; a later change elsewhere may move it
    env.set("MILP_FREE_COLS", "3");
    const SolveResult on = solve(m, exact(threads));
    if (!CHECK(on.status == Status::Optimal && on.has_solution && std::abs(on.objective - 0.3) <= 1e-6)) {
      std::printf("  on, %d threads: %s %.12g\n", threads, to_string(on.status), on.objective);
    }
    CHECK(on.has_solution && m.violation(on.x).max() <= 1e-6);
  }
}

// The limits stop presolve in front of these reductions as in front of the others (MILP_PRESOLVE_DEADLINE, T-1327): a passed
// deadline leaves none, and a work stop at any count leaves a problem with the model's optimum.
TEST(free_cols_stop_at_the_limits) {
  std::mt19937 rng(13690003u);
  int stopped_between = 0, solved = 0;
  for (int t = 0; t < 12; ++t) {
    const milp_test::FreeColUnits u = milp_test::random_free_col_units(rng, t % 2 == 1, true);
    double opt = 0.0;
    if (!u.enumerate(&opt)) continue;
    const Model m = u.model();
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    PresolveOptions on = with_free_cols(3);
    on.deadline = true;
    Presolver full;
    const long long w = work::now();
    full.run(p, on, Logger(0));
    const long long work = work::now() - w + full.stats().loop_work;
    const long long all = full.stats().free_pivots + full.stats().free_pairs;
    {
      const DeadlineScope past(0.0);
      Presolver pre;
      pre.run(p, on, Logger(0));
      CHECK(pre.stats().stopped);
      CHECK_EQ(pre.stats().free_pivots + pre.stats().free_pairs, 0);
    }
    for (int k = 0; k <= 16; ++k) {
      Presolver pre;
      {
        const work::StopScope stop(work::now() + work * k / 16);
        REQUIRE(pre.run(p, on, Logger(0)) == PresolveStatus::Reduced);
      }
      const long long here = pre.stats().free_pivots + pre.stats().free_pairs;
      stopped_between += pre.stats().stopped && here > 0 && here < all;
      // Before the pair is merged, by this rule or within the 4 ulp of the merge before it, the ray of its stored costs is
      // still in the problem, and UNBOUNDED is a right answer to that.
      const bool pair_left = pre.stats().parallel_cols < full.stats().parallel_cols;
      std::vector<double> x;
      if (pre.reduced().num_cols() > 0) {
        const MipResult r = branch_and_bound(pre.reduced(), exact(1), Logger(0), Timer(), SearchOptions{});
        if (pair_left && r.status == Status::Unbounded) continue;
        if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
          std::printf("  model %d stopped at %d/16: %s, optimum %.12g\n", t, k, to_string(r.status), opt);
          continue;
        }
        ++solved;
        x = r.x;
      }
      const std::vector<double> back = pre.postsolve(x);
      const double tol = 1e-6 * std::max(1.0, std::abs(opt));
      if (!CHECK(m.violation(back).max() <= 1e-6 && std::abs(m.objective_value(back) - opt) <= tol)) {
        std::printf("  model %d stopped at %d/16: %.12g, optimum %.12g\n", t, k, m.objective_value(back), opt);
      }
    }
  }
  std::printf("  %d stops between two of the reductions, %d stopped problems solved\n", stopped_between, solved);
  CHECK(stopped_between > 0);
  CHECK(solved >= 100);
  // The whole solve with a time limit of 0.
  milp_test::ScopedEnv env("MILP_FREE_COLS", "3");
  for (const char* deadline : {"0", "1"}) {
    env.set("MILP_PRESOLVE_DEADLINE", deadline);
    SolverParams params = exact(1);
    params.time_limit = 0.0;
    const SolveResult r = solve(PairCase{}.model(), params);
    CHECK(r.status == Status::TimeLimit || r.status == Status::Optimal);
  }
}

// Both rules against full enumeration (T-1316's): units with free columns on both sides of the equation, or in a chain, and
// a pair of free columns equal but for its costs' rounding in a half of them. A run may end without an answer (NUMERIC: in
// T-1316's count 12 of 36,000 did with the rules and not without them, 7 the other way round), a wrong one is a fault.
TEST(free_cols_enumerated) {
  std::mt19937 rng(13690001u);
  const int models = milp_test::sanitized_count(300, 10);
  int feasible = 0, pivoted = 0, merged = 0, pairs = 0, open = 0;
  milp_test::ScopedEnv env("MILP_FREE_COLS", "3");
  for (int t = 0; t < models; ++t) {
    const bool chain = t % 2 == 1, pair = t / 2 % 2 == 1;
    const milp_test::FreeColUnits u = milp_test::random_free_col_units(rng, chain, pair);
    double opt = 0.0;
    const bool any = u.enumerate(&opt);
    feasible += any;
    pairs += pair;
    const Model m = u.model();
    const PresolveStats s = presolve_stats(m, PresolveOptions::from_env());
    pivoted += s.free_pivots > 0;
    merged += s.free_pairs > 0;
    const int threads = 1 + t / 4 % 2;
    const SolveResult r = solve(m, exact(threads));
    const double tol = 1e-6 * std::max(1.0, std::abs(opt));
    const bool done = r.status == Status::Optimal || r.status == Status::Infeasible || r.status == Status::Unbounded;
    open += !done;
    bool ok = !done || (any ? r.status == Status::Optimal && std::abs(r.objective - opt) <= tol : r.status == Status::Infeasible);
    if (ok && any && std::isfinite(r.bound)) ok = r.bound <= opt + tol;
    if (ok && r.has_solution) ok = any && m.violation(r.x).max() <= 1e-6 && r.objective >= opt - tol;
    if (!CHECK(ok) || !done) {
      std::printf("  model %d (chain %d, pair %d), %d threads: %s %.12g, bound %.12g, optimum %.12g\n", t, chain, pair, threads,
                  to_string(r.status), r.objective, r.bound, any ? opt : kInf);
    }
  }
  std::printf("  %d models (%d feasible): columns substituted in %d, the pair merged in %d of %d; %d without an answer\n", models,
              feasible, pivoted, merged, pairs, open);
  CHECK(pivoted >= models / 2);
  CHECK(merged >= pairs / 3);
  CHECK(feasible >= models / 2);
  CHECK(open <= models / 50);
}
