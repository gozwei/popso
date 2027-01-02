// MILP_LIFT_SYM (T-1311; 3 by default since T-1389): the cap on a probing pass's liftings does not cut between equals
// where that breaks the problem's symmetry (presolve/lift_symmetry.hpp). Models of interchangeable blocks: where the cap
// falls inside a run of equal liftings, where the liftings themselves lose the group, where main's path runs, and random
// ones point by point.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/presolve/lift_symmetry.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/presolve/probing.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/orbitope.hpp"
#include "milp/search/sst.hpp"
#include "milp/search/symmetry.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Terms = std::vector<std::pair<Index, double>>;

struct Builder {
  ModelBuilder b;
  Index col(double cost, double lb, double ub, bool integer = false) {
    return b.add_col("c" + std::to_string(b.model().num_cols()), cost, lb, ub,
                     integer ? VarType::Integer : VarType::Continuous);
  }
  void row(double lb, double ub, const Terms& a) {
    const Index r = b.add_row("r" + std::to_string(b.model().num_rows()), lb, ub);
    for (const auto& [j, v] : a) b.add_coef(r, j, v);
  }
};

MipProblem problem(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

// One probing pass and nothing else that rewrites a row.
PresolveOptions one_pass(int lift_sym) {
  PresolveOptions o;
  o.bound_tightening = o.coef_tightening = o.parallel_rows = o.dual_fixing = o.aggregation = o.substitution = false;
  o.parallel_cols = o.dominated_cols = o.dual_aggregation = o.sparsify = o.group_prop = false;
  o.int_divisors = o.keep_members = o.lift_live = o.merge_items = o.clique_merging = o.parity_fix = false;
  o.vi_agg = 0;
  o.probing_passes = 1;
  o.lift_sym = lift_sym;
  return o;
}

// The liftings that this pass finds.
ProbingResult probe(const MipProblem& p) {
  ProbingOptions po;
  po.lift = true;
  po.exact_slack = true;  // PresolveOptions::probe_exact_slack at its default, 2
  po.exact_slack_lift = false;
  return probe_binaries(p, 10000000, po);
}

double log_order(const MipProblem& p) {
  SymmetryOptions so;
  so.time_limit = 1e9;
  return detect_symmetry(p, so).log10_order();
}

// The automatic work limit of a detection on p.
long long auto_limit(const MipProblem& p) { return detect_symmetry(p).work_limit; }

// The rows, each as its sides and its entries by column.
struct RowOf {
  double lb, ub;
  Terms a;
  bool operator==(const RowOf&) const = default;
};
std::vector<RowOf> rows_of(const MipProblem& p) {
  std::vector<RowOf> r;
  for (Index i = 0; i < p.num_rows(); ++i) r.push_back({p.row_lb[i], p.row_ub[i], {}});
  for (Index j = 0; j < p.num_cols(); ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) r[p.A.index[k]].a.push_back({j, p.A.value[k]});
  }
  return r;
}

struct Pass {
  MipProblem reduced;
  PresolveStats stats;
};
Pass presolved(const MipProblem& p, int lift_sym, bool positions = false) {
  Presolver pre;
  PresolveOptions o = one_pass(lift_sym);
  o.lift_sym_positions = positions;
  REQUIRE(pre.run(p, o, Logger(0)) == PresolveStatus::Reduced);
  REQUIRE(pre.reduced().num_cols() == p.num_cols());  // so that the columns keep their numbers
  return {pre.reduced(), pre.stats()};
}

// K interchangeable blocks of 14 entries. x = 1 leaves y at most 4 and v at most 5, so that y + z <= 12 (z <= 5) can be
// lifted by 3 x and v + s <= 12 (s <= 5) by 2 x: two new entries a block, of different scores, where the cap is 1.4. With
// `second` off (s <= 10) there is no lifting of the second kind; with `common` off 12 entries a block, the cap 1.2.
MipProblem two_liftings(int blocks, bool second = true, bool common = true) {
  Builder b;
  Terms one, sum;
  for (int k = 0; k < blocks; ++k) {
    const Index x = b.col(1.0, 0.0, 1.0, true);
    const Index y = b.col(-1.0, 0.0, 10.0), z = b.col(-1.0, 0.0, 5.0);
    const Index v = b.col(-1.0, 0.0, 10.0), s = b.col(-1.0, 0.0, second ? 5.0 : 10.0), p = b.col(1.0, 0.0, 10.0);
    b.row(-kInf, 10.0, {{y, 1.0}, {x, 6.0}});
    b.row(-kInf, 10.0, {{v, 1.0}, {x, 5.0}});
    b.row(-kInf, 12.0, {{y, 1.0}, {z, 1.0}});
    b.row(-kInf, 12.0, {{v, 1.0}, {s, 1.0}});
    b.row(3.0, kInf, {{p, 1.0}, {z, 1.0}, {s, 1.0}});
    one.push_back({x, 1.0});
    if (common) sum.push_back({p, 1.0});
    sum.push_back({v, 1.0});
  }
  if (common) b.row(1.0, kInf, one);
  b.row(-kInf, (common ? 15.0 : 8.0) * blocks, sum);
  return problem(b.b.build());
}

// Blocks of four interchangeable binaries, each of which could lift the same row y + z <= 12. A row takes one lifting: the
// binary that gets into it is no longer like the other three, whatever the cap.
MipProblem one_of_four(int blocks) {
  Builder b;
  Terms one, sum;
  for (int k = 0; k < blocks; ++k) {
    const Index y = b.col(-1.0, 0.0, 10.0), z = b.col(-1.0, 0.0, 5.0);
    for (int i = 0; i < 4; ++i) {
      const Index x = b.col(1.0, 0.0, 1.0, true);
      b.row(-kInf, 10.0, {{y, 1.0}, {x, 6.0}});
      one.push_back({x, 1.0});
    }
    b.row(-kInf, 12.0, {{y, 1.0}, {z, 1.0}});
    sum.push_back({y, 1.0}), sum.push_back({z, 1.0});
  }
  b.row(1.0, kInf, one);
  b.row(-kInf, 11.0 * blocks, sum);
  return problem(b.b.build());
}

// Items of 19 entries with an objective: x = 1 lifts four rows as in two_liftings, each by another amount, and the item has a
// position p in 0..10. Two rows for each pair of items: p_i - p_j + 12 o_ij <= 10 with a binary o_ij. `sign` is p_j's.
// `switched` off: o_ij is a continuous column.
MipProblem placed_items(int items, double sign = -1.0, bool switched = true) {
  Builder b;
  std::vector<Index> at;
  for (int k = 0; k < items; ++k) {
    const Index x = b.col(1.0, 0.0, 1.0, true), p = b.col(1.0, 0.0, 10.0);
    Terms need = {{p, 1.0}};
    for (int t = 0; t < 4; ++t) {
      const Index y = b.col(-1.0, 0.0, 10.0), z = b.col(-1.0, 0.0, 5.0);
      b.row(-kInf, 10.0, {{y, 1.0}, {x, 6.0 - 0.5 * t}});
      b.row(-kInf, 12.0, {{y, 1.0}, {z, 1.0}});
      if (t < 2) need.push_back({z, 1.0});
    }
    b.row(3.0, kInf, need);
    at.push_back(p);
  }
  for (int i = 0; i < items; ++i) {
    for (int j = 0; j < items; ++j) {
      if (i != j) b.row(-kInf, 10.0, {{at[i], 1.0}, {at[j], sign}, {b.col(0.0, 0.0, 1.0, switched), 12.0}});
    }
  }
  return problem(b.b.build());
}

// The model of p, to add columns and rows to.
Builder again(const MipProblem& p) {
  Builder b;
  for (Index j = 0; j < p.num_cols(); ++j) b.col(p.cost[j], p.col_lb[j], p.col_ub[j], p.is_int[j] != 0);
  for (const RowOf& r : rows_of(p)) b.row(r.lb, r.ub, r.a);
  return b;
}

MipProblem without_objective(MipProblem p) {
  std::fill(p.cost.begin(), p.cost.end(), 0.0);
  return p;
}

// two_liftings with x = 1 leaving v at most 4 too: the two liftings of a block have one score.
MipProblem alike(MipProblem p) {
  for (double& v : p.A.value) v = v == 5.0 ? 6.0 : v;
  return p;
}

// p with one row more: at most one of its binaries.
MipProblem at_most_one(const MipProblem& p) {
  Builder b = again(p);
  Terms a;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) a.push_back({j, 1.0});
  }
  b.row(-kInf, 1.0, a);
  return problem(b.b.build());
}

bool same_as_with(const MipProblem& reduced, const MipProblem& p, const ProbingResult& pr, size_t count) {
  return rows_of(reduced) == rows_of(with_lifts(p, pr, lift_order(pr), count));
}

bool same_choice(const LiftChoice& a, const LiftChoice& b) {
  return a.acts == b.acts && a.under_cap == b.under_cap && a.take == b.take && a.order_before == b.order_before &&
         a.order_capped == b.order_capped && a.order_taken == b.order_taken;
}

// MILP_SYM_WORK for a work limit of w on p (below 1e6 it scales the automatic limit).
std::string work_factor(const MipProblem& p, long long w) {
  char factor[32];
  std::snprintf(factor, sizeof factor, "%.17g", (static_cast<double>(w) + 0.5) / static_cast<double>(auto_limit(p)));
  return factor;
}
long long size_of(const MipProblem& p) { return static_cast<long long>(p.num_cols()) + p.num_rows() + p.A.nnz(); }

}  // namespace

TEST(lift_symmetry_cut_moves_back_to_a_change_of_score) {
  // Eight blocks, 112 entries: 16 liftings, 11 under the cap, the eight best and three of the eight others. The group of 8!
  // is then one of 3! 5!; with the switch the pass applies the eight best and the group stays.
  const MipProblem p = two_liftings(8);
  REQUIRE(p.A.nnz() == 112);
  const ProbingResult pr = probe(p);
  const std::vector<size_t> order = lift_order(pr);
  REQUIRE(order.size() == 16);
  for (size_t k = 0; k < order.size(); ++k) {
    CHECK(pr.lifts[order[k]].fill);
    CHECK_NEAR(pr.lifts[order[k]].score, k < 8 ? 3.0 : 2.0, 1e-6);
  }
  const double before = log_order(p);
  CHECK_NEAR(before, std::log10(40320.0), 1e-9);
  const LiftChoice c = choose_lifts(p, pr, order, p.A.nnz() / 10);
  CHECK(c.acts && !c.no_group);
  CHECK_EQ(c.under_cap, 11u);
  CHECK_EQ(c.take, 8u);
  CHECK_NEAR(c.order_before, before, 1e-9);
  CHECK_NEAR(c.order_capped, std::log10(720.0), 1e-9);
  CHECK_NEAR(c.order_taken, before, 1e-9);
  CHECK(c.work > 0);

  const Pass off = presolved(p, false), on = presolved(p, true);
  CHECK_EQ(off.stats.probing_lifts, 11);
  CHECK_EQ(on.stats.probing_lifts, 8);
  CHECK_EQ(off.stats.lift_sym_passes, 0);
  CHECK_EQ(on.stats.lift_sym_passes, 1);
  CHECK(same_as_with(off.reduced, p, pr, 11));
  CHECK(same_as_with(on.reduced, p, pr, 8));
  CHECK_NEAR(log_order(off.reduced), std::log10(720.0), 1e-9);
  CHECK_NEAR(log_order(on.reduced), before, 1e-9);
}

TEST(lift_symmetry_none_where_the_liftings_lose_the_group) {
  // Three blocks: three liftings, all under the cap. (4!)^3 3! falls to (3!)^3 3!, by 64: the pass applies none.
  const MipProblem p = one_of_four(3);
  const ProbingResult pr = probe(p);
  const std::vector<size_t> order = lift_order(pr);
  REQUIRE(order.size() == 3 && p.A.nnz() / 10 >= 3);
  const double before = log_order(p);
  CHECK_NEAR(before, std::log10(24.0 * 24.0 * 24.0 * 6.0), 1e-9);
  const LiftChoice c = choose_lifts(p, pr, order, p.A.nnz() / 10);
  CHECK(c.acts);
  CHECK_EQ(c.under_cap, 3u);
  CHECK_EQ(c.take, 0u);
  CHECK_NEAR(c.order_capped, before - std::log10(64.0), 1e-9);
  CHECK_NEAR(c.order_taken, before, 1e-9);
  const Pass off = presolved(p, false), on = presolved(p, true);
  CHECK_EQ(off.stats.probing_lifts, 3);
  CHECK_EQ(on.stats.probing_lifts, 0);
  CHECK_EQ(on.stats.lift_sym_passes, 1);
  CHECK(same_as_with(off.reduced, p, pr, 3));
  CHECK(rows_of(on.reduced) == rows_of(p));
}

TEST(lift_symmetry_elsewhere_the_cap_stands) {
  // The group is kept (one lifting a block, all under the cap), or it is below 100 (4!: the cap cuts between equals, as
  // without the switch), or the loss is below a factor of 10 (the cap after one of the eight others: 8! falls to 7!). The
  // last case is on the other side of that line: six blocks, two of the six others, 6! falls to 2! 4!, by 15.
  struct Case {
    MipProblem p;
    size_t found, under_cap, take;
    bool no_group;
  };
  const Case cases[] = {{two_liftings(8, false), 8, 8, 8, false},
                        {two_liftings(4), 8, 5, 5, true},
                        {two_liftings(8, true, false), 16, 9, 9, false},
                        {two_liftings(6), 12, 8, 6, false}};
  for (const Case& c : cases) {
    const ProbingResult pr = probe(c.p);
    const std::vector<size_t> order = lift_order(pr);
    CHECK_EQ(order.size(), c.found);
    const LiftChoice r = choose_lifts(c.p, pr, order, c.p.A.nnz() / 10);
    CHECK_EQ(r.under_cap, c.under_cap);
    CHECK_EQ(r.take, c.take);
    CHECK_EQ(r.acts, c.take < c.under_cap);
    CHECK_EQ(r.no_group, c.no_group);
    const Pass off = presolved(c.p, false), on = presolved(c.p, true);
    CHECK_EQ(on.stats.lift_sym_passes, r.acts ? 1 : 0);
    CHECK(same_as_with(off.reduced, c.p, pr, c.under_cap));
    CHECK(same_as_with(on.reduced, c.p, pr, c.take));
    if (!r.acts) CHECK(on.stats.probing_lifts == off.stats.probing_lifts);
  }
}

TEST(lift_symmetry_not_where_symmetry_is_off) {
  // With --symmetry off or MILP_NO_SYMMETRY=1 nothing uses the group: the solve is the one without the switch, to the last
  // unit of work (a detection is counted). With symmetry on it is not.
  const Model m = again(two_liftings(8)).b.build();
  auto run = [&](const char* lift_sym, bool symmetry) {
    const milp_test::ScopedEnv on("MILP_LIFT_SYM", lift_sym);
    SolverParams sp;
    sp.verbosity = 0;
    sp.threads = 1;
    sp.deterministic = true;
    sp.symmetry = symmetry;
    sp.time_limit = 60.0;
    sp.mem_limit_mb = milp_test::kTestMemLimitMb;
    const SolveResult r = solve(m, sp);
    CHECK(r.status == Status::Optimal);
    return r.stats.work;
  };
  CHECK_EQ(run("1", false), run("0", false));
  CHECK_EQ(run("2", false), run("0", false));
  CHECK_EQ(run("3", false), run("0", false));
  CHECK(run("1", true) != run("0", true));
  CHECK(run("3", true) != run("0", true));
  {
    const milp_test::ScopedEnv none("MILP_NO_SYMMETRY", "1");
    CHECK_EQ(run("1", true), run("0", true));
    CHECK_EQ(run("2", true), run("0", true));
    CHECK_EQ(run("3", true), run("0", true));
    for (const char* value : {"1", "3"}) {
      const milp_test::ScopedEnv on("MILP_LIFT_SYM", value);
      CHECK_EQ(PresolveOptions::from_env().lift_sym, 0);
    }
  }
  for (const auto& [value, sym] :
       {std::pair("0", 0), std::pair("1", 1), std::pair("2", 2), std::pair("3", 3), std::pair("4", 1)}) {
    const milp_test::ScopedEnv on("MILP_LIFT_SYM", value);
    CHECK_EQ(PresolveOptions::from_env().lift_sym, sym);
  }
  const milp_test::ScopedEnv unset("MILP_LIFT_SYM", nullptr);
  CHECK_EQ(PresolveOptions::from_env().lift_sym, 3);
}

TEST(lift_symmetry_2_and_3_act_where_the_search_uses_the_group) {
  // MILP_LIFT_SYM=2: only for more orbitope entries or, without an objective, more symmetry-breaking rows than under the cap.
  // 3: the same.
  struct Case {
    const char* what;
    MipProblem p;
    size_t under_cap, take_1, take_2;
  };
  const Case cases[] = {
      // Eight blocks and no objective: 8! gives rows on the continuous columns, 3! 5! fewer.
      {"rows", without_objective(two_liftings(8)), 11, 8, 8},
      // With the objective of these blocks there are none, and no packing row: the group is for orbital branching only.
      {"neither", two_liftings(8), 11, 8, 11},
      // All liftings alike: the cut moves back to none.
      {"rows, no liftings", without_objective(alike(two_liftings(8))), 11, 0, 0},
      // The binaries' group is what the liftings lose; the rows on the three blocks' continuous columns are the same.
      {"as many rows", without_objective(one_of_four(3)), 3, 0, 3},
      // At most one of the eight blocks: an orbitope of 8 entries, under the cap one of 4.
      {"orbitope", at_most_one(two_liftings(8)), 12, 8, 8},
  };
  for (const Case& c : cases) {
    const ProbingResult pr = probe(c.p);
    const std::vector<size_t> order = lift_order(pr);
    const LiftChoice one = choose_lifts(c.p, pr, order, c.p.A.nnz() / 10);
    const LiftChoice two = choose_lifts(c.p, pr, order, c.p.A.nnz() / 10, kInf, 2);
    const LiftChoice three = choose_lifts(c.p, pr, order, c.p.A.nnz() / 10, kInf, 3);
    std::printf("  %s: %zu liftings, %zu under the cap, taken %zu (1) and %zu (2)\n", c.what, order.size(), one.under_cap,
                one.take, two.take);
    CHECK_EQ(one.under_cap, c.under_cap);
    CHECK_EQ(two.under_cap, c.under_cap);
    CHECK_EQ(one.take, c.take_1);
    CHECK_EQ(two.take, c.take_2);
    CHECK(one.acts && !one.no_use);
    CHECK_EQ(two.acts, c.take_2 < c.under_cap);
    CHECK(same_choice(two, three) && three.no_use == two.no_use && !three.too_large);
    CHECK(three.no_use ? three.work < two.work : three.work > two.work);  // its first test instead of, or before, the others
    const Pass off = presolved(c.p, 0);
    CHECK(same_as_with(off.reduced, c.p, pr, c.under_cap));
    for (int value : {2, 3}) {
      const Pass on = presolved(c.p, value);
      CHECK_EQ(on.stats.lift_sym_passes, two.acts ? 1 : 0);
      CHECK(same_as_with(on.reduced, c.p, pr, c.take_2));
    }
  }
}

TEST(lift_symmetry_counts_the_rows_on_positions) {
  // With an objective only the rows on positions of interchangeable items count, and only where the solve has them
  // (MILP_SST_CONT=2; SstOptions::positions). Six such items: 6! gives 15 rows; the cap of 20 leaves two of the six
  // liftings of the last kind, so 2! 4! and 7 rows.
  const MipProblem p = placed_items(6);
  const ProbingResult pr = probe(p);
  const std::vector<size_t> order = lift_order(pr);
  const long long cap = p.A.nnz() / 10;
  for (int value : {2, 3}) {
    const LiftChoice off = choose_lifts(p, pr, order, cap, kInf, value);
    const LiftChoice on = choose_lifts(p, pr, order, cap, kInf, value, true);
    std::printf("  value %d: %zu liftings, %zu under the cap, taken %zu without and %zu with the rows on positions; work %lld and "
                "%lld\n", value, order.size(), on.under_cap, off.take, on.take, off.work, on.work);
    CHECK(off.no_use && !off.acts);
    CHECK_EQ(off.take, off.under_cap);
    CHECK_EQ(on.under_cap, off.under_cap);
    CHECK(on.acts && !on.no_use && !on.clock_stop);
    CHECK_EQ(on.take, on.under_cap - 2);
    CHECK_NEAR(on.order_before, std::log10(720.0), 1e-9);
    CHECK_NEAR(on.order_capped, std::log10(48.0), 1e-9);
    CHECK_NEAR(on.order_taken, std::log10(720.0), 1e-9);
    CHECK(same_as_with(presolved(p, value).reduced, p, pr, off.under_cap));
    const Pass pass = presolved(p, value, true);
    CHECK_EQ(pass.stats.lift_sym_passes, 1);
    CHECK(same_as_with(pass.reduced, p, pr, on.take));
  }
  // Beside 60 interchangeable pairs of a continuous column and a binary, without order rows: rows on them do not count
  // (they would be 60 leaders' and reach the limit on rows, with the liftings and without).
  {
    Builder more = again(p);
    for (int k = 0; k < 60; ++k) more.row(-kInf, 1.0, {{more.col(1.0, 0.0, 1.0), 1.0}, {more.col(-1.0, 0.0, 1.0, true), 1.0}});
    const MipProblem q = problem(more.b.build());
    const ProbingResult qr = probe(q);
    const std::vector<size_t> qo = lift_order(qr);
    REQUIRE(qo.size() == order.size());
    const LiftChoice c = choose_lifts(q, qr, qo, cap, kInf, 3, true);
    CHECK(c.acts && c.take == c.under_cap - 2);
  }
  // Without an objective all rows on columns that are not binary count, whatever `positions` says.
  const MipProblem free = without_objective(p);
  const LiftChoice a = choose_lifts(free, pr, order, cap, kInf, 3), b = choose_lifts(free, pr, order, cap, kInf, 3, true);
  CHECK(a.acts && same_choice(a, b) && a.work == b.work);

  // No row that could be an order row: no use, and no detection. A coefficient 1 instead of -1; no binary column.
  for (const MipProblem& q : {placed_items(6, 1.0), placed_items(6, -1.0, false)}) {
    const ProbingResult qr = probe(q);
    const std::vector<size_t> qo = lift_order(qr);
    REQUIRE(!qo.empty());
    for (int value : {2, 3}) {
      const LiftChoice c = choose_lifts(q, qr, qo, q.A.nnz() / 10, kInf, value, true);
      CHECK(c.no_use && !c.acts && c.take == c.under_cap && c.order_before == 0.0);
      CHECK(c.work < (value == 2 ? 20 : 8) * size_of(q));
    }
  }
}

TEST(lift_symmetry_2_does_not_detect_for_nothing) {
  // No row or class of columns that could give the search an orbitope or a symmetry-breaking row: no detection at all.
  const MipProblem p = two_liftings(20);
  const ProbingResult pr = probe(p);
  const std::vector<size_t> order = lift_order(pr);
  SymmetryOptions so;
  so.time_limit = 1e9;
  const long long one = detect_symmetry(p, so).work;
  const LiftChoice none = choose_lifts(p, pr, order, p.A.nnz() / 10, kInf, 2);
  CHECK(none.no_use && !none.acts && !none.no_group);
  CHECK_EQ(none.take, none.under_cap);
  CHECK_EQ(none.order_before, 0.0);
  CHECK(none.work > 0);
  std::printf("  the test %lld, a detection %lld\n", none.work, one);
  CHECK(none.work < 20LL * (p.A.nnz() + p.num_cols() + p.num_rows()));

  // At most one of `a` more binaries, all alike, and at most one of `c` others. Class sizes without a common divisor: no
  // use. With one: of use, but the liftings under the cap leave them alike, so no detection in this pass either.
  auto two_kinds = [&](int a, int c) {
    Builder b = again(p);
    Terms first, second;
    for (int i = 0; i < a; ++i) first.push_back({b.col(-1.0, 0.0, 1.0, true), 1.0});
    for (int i = 0; i < c; ++i) second.push_back({b.col(-2.0, 0.0, 1.0, true), 1.0});
    b.row(-kInf, 1.0, first);
    b.row(-kInf, 1.0, second);
    return problem(b.b.build());
  };
  for (const auto& [size, no_use] : {std::pair(5, true), std::pair(6, false)}) {
    const MipProblem r = two_kinds(4, size);
    const ProbingResult lr = probe(r);
    const std::vector<size_t> lo = lift_order(lr);
    REQUIRE(!lo.empty());
    long long work[4] = {};
    for (int value : {2, 3}) {
      const LiftChoice c = choose_lifts(r, lr, lo, r.A.nnz() / 10, kInf, value);
      CHECK(c.under_cap > 0 && c.under_cap < lo.size());
      CHECK(c.no_use == no_use && !c.acts && !c.too_large);
      CHECK_EQ(c.take, c.under_cap);
      CHECK_EQ(c.order_before, 0.0);
      CHECK(c.work < 45LL * size_of(r));
      work[value] = c.work;
    }
    // Value 3 sees the lack of a divisor in its first test, and else asks value 2's after it.
    CHECK(no_use ? work[3] < work[2] / 2 : work[3] > work[2]);
  }
}

TEST(lift_symmetry_3_asks_half_a_round_first) {
  // Nothing of use: a few units an entry instead of value 2's fourteen and more.
  const MipProblem p = two_liftings(20);
  const ProbingResult pr = probe(p);
  const std::vector<size_t> order = lift_order(pr);
  const LiftChoice two = choose_lifts(p, pr, order, p.A.nnz() / 10, kInf, 2);
  const LiftChoice three = choose_lifts(p, pr, order, p.A.nnz() / 10, kInf, 3);
  std::printf("  the test %lld (2) and %lld (3)\n", two.work, three.work);
  CHECK(three.no_use && !three.acts && three.take == three.under_cap && three.order_before == 0.0);
  CHECK(three.work > 0 && three.work < two.work / 2 && three.work < 6 * size_of(p));

  // Six binaries, at most one of them, three on rows of one kind and three on rows whose sides differ only one step further:
  // half a round takes the six for alike, the full colours find two classes of three. Either way there is a divisor.
  // With two and three of them the full colours find none, half a round 5: value 3 goes on, and ends where value 2 does.
  for (const auto& [a, b, no_use] : {std::tuple(3, 3, false), std::tuple(2, 3, true)}) {
    Builder m = again(p);
    Terms one;
    for (int i = 0; i < a + b; ++i) {
      const Index u = m.col(-1.0, 0.0, 1.0, true), v = m.col(i < a ? -2.0 : -3.0, 0.0, 9.0);
      m.row(-kInf, 12.0, {{u, 1.0}, {v, 1.0}});
      one.push_back({u, 1.0});
    }
    m.row(-kInf, 1.0, one);
    const MipProblem r = problem(m.b.build());
    const ProbingResult lr = probe(r);
    const std::vector<size_t> lo = lift_order(lr);
    REQUIRE(!lo.empty());
    const LiftChoice x = choose_lifts(r, lr, lo, r.A.nnz() / 10, kInf, 2), y = choose_lifts(r, lr, lo, r.A.nnz() / 10, kInf, 3);
    CHECK_EQ(x.no_use, no_use);
    CHECK_EQ(y.no_use, no_use);
    CHECK(same_choice(x, y) && y.work > x.work);
  }
}

TEST(lift_symmetry_3_does_not_detect_what_its_limit_cannot_pay) {
  // At most one of the eight blocks: an orbitope of eight columns, seven generators at 3 an entry. With a work limit of that
  // much value 3 does what value 2 does under the same limit; with one unit less there is no detection and the cap stands.
  const MipProblem p = at_most_one(two_liftings(8));
  const ProbingResult pr = probe(p);
  const std::vector<size_t> order = lift_order(pr);
  const long long pays = 7 * 3 * size_of(p);
  for (const long long limit : {pays, pays - 1}) {
    const milp_test::ScopedEnv env("MILP_SYM_WORK", work_factor(p, limit).c_str());
    REQUIRE(detect_symmetry(p).work_limit == limit && symmetry_work_limit(size_of(p) + p.A.nnz()) == limit);
    const LiftChoice two = choose_lifts(p, pr, order, p.A.nnz() / 10, kInf, 2);
    const LiftChoice three = choose_lifts(p, pr, order, p.A.nnz() / 10, kInf, 3);
    CHECK(two.order_before > 0.0 && !two.too_large);
    CHECK_EQ(three.too_large, limit < pays);
    CHECK(!three.no_use && !three.clock_stop);  // the next pass looks again
    if (limit < pays) {
      CHECK(!three.acts && three.take == three.under_cap && three.order_before == 0.0);
      CHECK(three.work < 30 * size_of(p) && three.work < two.work);
    } else {
      CHECK(same_choice(two, three));
    }
  }

  // Eight blocks, at most one of each four: a class of eight, but four in a row, so orbitopes of four columns at most.
  {
    const MipProblem blocks = two_liftings(8);
    Builder b = again(blocks);
    Terms half[2];
    int k = 0;
    for (Index j = 0; j < blocks.num_cols(); ++j) {
      if (blocks.is_int[j]) half[k++ / 4].push_back({j, 1.0});
    }
    REQUIRE(k == 8);
    for (const Terms& h : half) b.row(-kInf, 1.0, h);
    const MipProblem r = problem(b.b.build());
    const ProbingResult lr = probe(r);
    const std::vector<size_t> lo = lift_order(lr);
    const long long four = 3 * 3 * size_of(r);
    for (const long long limit : {four, four - 1}) {
      const milp_test::ScopedEnv env("MILP_SYM_WORK", work_factor(r, limit).c_str());
      CHECK_EQ(choose_lifts(r, lr, lo, r.A.nnz() / 10, kInf, 3).too_large, limit < four);
    }
  }

  // Without an objective part of a group can give breaking rows: value 3 detects at any limit, as value 2 does.
  const MipProblem r = without_objective(p);
  const ProbingResult lr = probe(r);
  const std::vector<size_t> lo = lift_order(lr);
  for (const long long limit : {1LL, pays / 2, pays - 1}) {
    const milp_test::ScopedEnv env("MILP_SYM_WORK", work_factor(r, limit).c_str());
    const LiftChoice two = choose_lifts(r, lr, lo, r.A.nnz() / 10, kInf, 2);
    const LiftChoice three = choose_lifts(r, lr, lo, r.A.nnz() / 10, kInf, 3);
    CHECK(!three.too_large && same_choice(two, three));
  }
}

TEST(lift_symmetry_2_stops_after_a_detection_without_use) {
  // The blocks on a ring of packing rows: all alike, two of them in every row, and the cap tells them apart. But they
  // can only turn together: one detection, which finds no orbitope, and none for the problem under the cap.
  const int blocks = 60;
  const MipProblem p = two_liftings(blocks);
  Builder b = again(p);
  std::vector<Index> x;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) x.push_back(j);
  }
  REQUIRE(x.size() == size_t(blocks));
  for (int k = 0; k < blocks; ++k) b.row(-kInf, 1.0, {{x[k], 1.0}, {x[(k + 1) % blocks], 1.0}});
  const MipProblem r = problem(b.b.build());
  const ProbingResult pr = probe(r);
  const std::vector<size_t> order = lift_order(pr);
  SymmetryOptions so;
  so.time_limit = 1e9;
  const Symmetry g = detect_symmetry(r, so);
  CHECK_NEAR(g.log10_order(), std::log10(2.0 * blocks), 1e-9);
  for (int value : {2, 3}) {
    const LiftChoice c = choose_lifts(r, pr, order, r.A.nnz() / 10, kInf, value);
    CHECK(c.under_cap > 0 && c.under_cap < order.size());
    CHECK(c.no_use && !c.acts && !c.too_large);
    CHECK_EQ(c.take, c.under_cap);
    CHECK_NEAR(c.order_before, g.log10_order(), 1e-9);
    CHECK(c.work > g.work);
    CHECK(c.work < g.work + 60 * size_of(r));
  }
}

TEST(lift_symmetry_2_does_not_look_again_after_merged_items) {
  // Three interchangeable rows of two binaries (merge_items.hpp) that rows without effect tell apart until the presolve has
  // dropped those: it merges the three and runs again, and its probing finds the liftings that the cap left out. At 1 the
  // second run detects again; at 2 and 3, where the first has found no use for the group, it does nothing. All of the rule's
  // work is counted.
  Builder b = again(two_liftings(8));
  Terms load;
  for (int i = 0; i < 3; ++i) {
    const Index u = b.col(-1.0, 0.0, 1.0, true), w = b.col(-2.0, 0.0, 1.0, true);
    b.row(-kInf, 1.0, {{u, 1.0}, {w, 1.0}});
    b.row(-kInf, 50.0 + i, {{u, 1.0}, {w, 2.0}});
    load.push_back({u, 2.0}), load.push_back({w, 3.0});
  }
  b.row(-kInf, 7.0, load);
  const MipProblem p = problem(b.b.build());
  long long work[4] = {}, first[4] = {};
  for (int v = 0; v < 4; ++v) {
    PresolveOptions o = one_pass(v);
    o.merge_items = o.bound_tightening = true;  // the latter drops the rows without effect
    Presolver pre;
    const long long before = work::now();
    REQUIRE(pre.run(p, o, Logger(0)) == PresolveStatus::Reduced);
    work[v] = work::now() - before;
    first[v] = pre.stats().lift_sym_work;
    CHECK_EQ(pre.stats().merged_items, 3);
    CHECK_EQ(pre.stats().lift_sym_looks, v > 0 ? 1 : 0);
    CHECK_EQ(pre.stats().lift_sym_no_use, v >= 2);
  }
  CHECK(first[3] > 0 && first[2] > first[3]);
  CHECK_EQ(work[2], work[0] + first[2]);
  CHECK_EQ(work[3], work[0] + first[3]);
  CHECK(work[1] > work[0] + first[1]);
}

TEST(lift_symmetry_not_on_a_detection_that_stopped) {
  // Twenty blocks whose group is kept by the liftings under the cap (all of them). Work limits up to what the two detections
  // take: where the second one stops early it finds a part of the group, less than the first by a factor of 10 or more at
  // some of the limits, and the rule does not act at any.
  const MipProblem p = two_liftings(20, false);
  const ProbingResult pr = probe(p);
  const std::vector<size_t> order = lift_order(pr);
  const MipProblem lifted = with_lifts(p, pr, order, order.size());
  SymmetryOptions so;
  so.time_limit = 1e9;
  const long long full = std::max(detect_symmetry(p, so).work, detect_symmetry(lifted, so).work);
  int seeming = 0;
  for (long long w = 1; w <= full + 1; w += std::max(1LL, full / 400)) {
    so.work_limit = w;
    const Symmetry a = detect_symmetry(p, so), c = detect_symmetry(lifted, so);
    seeming += a.log10_order() >= 2.0 && c.aborted && c.log10_order() <= a.log10_order() - 1.0;
    char factor[32];  // MILP_SYM_WORK below 1e6 scales the automatic limit
    std::snprintf(factor, sizeof factor, "%.12g", static_cast<double>(w) / static_cast<double>(auto_limit(p)));
    const milp_test::ScopedEnv limit("MILP_SYM_WORK", factor);
    const LiftChoice r = choose_lifts(p, pr, order, p.A.nnz() / 10);
    CHECK(!r.acts);
    CHECK_EQ(r.take, r.under_cap);
  }
  std::printf("  a stopped detection seems to lose the group at %d work limits\n", seeming);
  CHECK(seeming > 0);
}

TEST(lift_symmetry_a_stopped_detection_after_the_cut_moved_back) {
  // Twelve blocks of a binary x and a column y in 30 rows of its own, at most one x at 1. The best liftings put x into 29 of
  // those rows, in every block alike; those of the last row differ from block to block, and the cap falls after seven of the
  // twelve. So under it five blocks stay alike, and the cut moves back to the first kind. A work limit that lets the
  // detection for the five end stops the two for all twelve early, the one with the liftings first, whose problem is larger.
  // There value 1 takes them (no loss is shown); values 2 and 3 only if the part of the group that was found shows more use
  // than the five, else none; never what is under the cap. (The liftings are made up; nothing here solves the model.)
  constexpr int kBlocks = 12, kAlike = 5, kRows = 30;
  constexpr size_t kFirst = static_cast<size_t>(kBlocks) * (kRows - 1), kCap = kFirst + kBlocks - kAlike;
  for (const bool objective : {true, false}) {
    Builder b;
    Terms one_x;
    ProbingResult pr;
    for (int k = 0; k < kBlocks; ++k) {
      const Index x = b.col(objective ? -1.0 : 0.0, 0.0, 1.0, true), y = b.col(0.0, 0.0, 9.0);
      b.row(-kInf, 100.0, {{x, 1.0}, {y, 1.0}});
      for (int i = 0; i < kRows; ++i) {
        const bool last = i == kRows - 1;
        pr.lifts.push_back({b.b.model().num_rows(), x, last ? 1.0 + k : 1.0, true, true, true, last ? 2.0 : 3.0});
        b.row(-kInf, 10.0 + i, {{y, 1.0}});
      }
      one_x.push_back({x, 1.0});
    }
    b.row(-kInf, 1.0, one_x);
    const MipProblem p = problem(b.b.build());
    const std::vector<size_t> order = lift_order(pr);
    const MipProblem moved_back = with_lifts(p, pr, order, kFirst);
    SymmetryOptions so;
    so.time_limit = 1e9;
    const long long full = detect_symmetry(moved_back, so).work;
    int stopped = 0, none = 0;
    for (long long w = 1; w <= full + 1; w += std::max(1LL, full / 400)) {
      so.work_limit = w;
      const bool stops = detect_symmetry(moved_back, so).aborted;
      const milp_test::ScopedEnv limit("MILP_SYM_WORK", work_factor(p, w).c_str());
      const LiftChoice one = choose_lifts(p, pr, order, kCap, kInf, 1), two = choose_lifts(p, pr, order, kCap, kInf, 2);
      const LiftChoice three = choose_lifts(p, pr, order, kCap, kInf, 3);
      CHECK_EQ(one.under_cap, kCap);
      CHECK(!two.acts || one.acts);
      CHECK_EQ(one.take, one.acts ? kFirst : kCap);
      CHECK(two.acts ? two.take == kFirst || two.take == 0 : two.take == kCap);
      if (two.take == 0) CHECK(stops && two.order_taken == two.order_before);
      if (!three.too_large) CHECK(same_choice(two, three));
      stopped += two.acts && stops, none += two.take == 0;
    }
    std::printf("  %s objective: the third detection stops at %d work limits where the rule acts, no lifting at %d of them\n",
                objective ? "an" : "no", stopped, none);
    CHECK(none > 0 && stopped > none);
  }
}

TEST(lift_symmetry_stops_at_the_time_limit) {
  // No time left: no detection, the cap stands. (With time it acts here: the first test, and "rows" above.)
  const MipProblem p = without_objective(two_liftings(8));
  const ProbingResult pr = probe(p);
  const std::vector<size_t> order = lift_order(pr);
  for (int value : {1, 2, 3}) {
    for (const double left : {0.0, -1.0, 1e-9}) {
      const LiftChoice r = choose_lifts(p, pr, order, p.A.nnz() / 10, left, value);
      CHECK(!r.acts);
      CHECK_EQ(r.take, 11u);
      if (left <= 0.0) CHECK_EQ(r.work, 0);
      CHECK(r.clock_stop == (left > 0.0));
    }
    // Any time between none and enough: the choice of a run without a limit, or a stop with the cap or fewer liftings.
    const LiftChoice open = choose_lifts(p, pr, order, p.A.nnz() / 10, kInf, value);
    CHECK(open.acts && !open.clock_stop);
    for (double left = 1e-7; left < 1.0; left *= 1.3) {
      const LiftChoice r = choose_lifts(p, pr, order, p.A.nnz() / 10, left, value);
      CHECK(r.clock_stop || (same_choice(r, open) && r.work == open.work));
      CHECK(r.acts ? r.take == 8 || r.take == 0 : r.take == 11);
      CHECK(r.work <= open.work);
    }
    PresolveOptions o = one_pass(value);
    o.lift_sym_time = 0.0;
    Presolver pre;
    REQUIRE(pre.run(p, o, Logger(0)) == PresolveStatus::Reduced);
    CHECK_EQ(pre.stats().lift_sym_passes, 0);
    CHECK_EQ(pre.stats().lift_sym_work, 0);
    CHECK_EQ(pre.stats().probing_lifts, 11);
  }
  PresolveOptions o = one_pass(1);
  // A share of a limit: none of a long one is none; without a limit any share is enough.
  o.lift_sym_time = 1e9, o.lift_sym_share = 0.0;
  Presolver none;
  REQUIRE(none.run(p, o, Logger(0)) == PresolveStatus::Reduced);
  CHECK_EQ(none.stats().lift_sym_passes, 0);
  o.lift_sym_time = kInf, o.lift_sym_share = 0.03;
  Presolver open;
  REQUIRE(open.run(p, o, Logger(0)) == PresolveStatus::Reduced);
  CHECK_EQ(open.stats().lift_sym_passes, 1);
}

TEST(lift_symmetry_the_use_of_a_group_obeys_the_time_limit) {
  // What values 2 and 3 ask of a group (packing orbitopes, breaking rows) stops with the clock too: without time it finds
  // nothing and says so, with enough of it the same to the last unit of work as without a limit.
  const MipProblem p = without_objective(at_most_one(two_liftings(8)));
  const Symmetry g = detect_symmetry(p);
  std::vector<char> used;
  long long open_work = 0, work = 0;
  bool stop = false;
  const std::vector<Orbitope> open = detect_packing_orbitopes(p, g, &used, false, &open_work, kInf, &stop);
  CHECK(!stop && open.size() == 1);
  const std::vector<Orbitope> same = detect_packing_orbitopes(p, g, &used, false, &work, 1e9, &stop);
  CHECK(!stop && same.size() == 1 && same[0].rows == open[0].rows && same[0].cols == open[0].cols && work == open_work);
  CHECK(detect_packing_orbitopes(p, g, &used, false, &work, -1.0, &stop).empty());
  CHECK(stop);

  const Symmetry h = detect_symmetry(without_objective(two_liftings(8)));
  const MipProblem q = without_objective(two_liftings(8));
  SstOptions so;
  so.mode = 3;
  used.assign(h.gens.size(), 0);
  const SstResult all = sst_reductions(q, h, used, so);
  CHECK(!all.rows.empty() && !all.clock_stop);
  so.time_limit = 1e9;
  const SstResult again = sst_reductions(q, h, used, so);
  CHECK(again.rows.size() == all.rows.size() && again.work == all.work && !again.clock_stop);
  so.time_limit = -1.0;
  const SstResult none = sst_reductions(q, h, used, so);
  CHECK(none.rows.empty() && none.clock_stop && none.budget);
}

TEST(lift_symmetry_random_blocks_point_by_point) {
  // Six copies of a random block of four binaries (pairs that exclude or imply each other, small knapsacks) under one
  // common row. Where the rule acts, every feasible point meets the rows that the pass leaves, and the solver with the
  // switch gives the enumerated answer.
  std::mt19937 rng(1311u);
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  const int iters = 1500;
  constexpr int kBlocks = 6, kCols = 4, kAll = kBlocks * kCols;
  int acted = 0, fewer = 0, none = 0;
  for (int it = 0; it < iters; ++it) {
    struct Row {
      double lb, ub;
      std::vector<double> a;
    };
    std::vector<Row> rows;
    for (int i = uni(4, 7); i > 0; --i) {
      Row r{-kInf, 1.0, std::vector<double>(kCols, 0.0)};
      const int kind = uni(0, 3), u = uni(0, kCols - 1), v = (u + uni(1, kCols - 1)) % kCols;
      if (kind == 0) {  // u + v <= 1
        r.a[u] = r.a[v] = 1.0;
      } else if (kind == 1) {  // u <= v
        r.a[u] = 1.0, r.a[v] = -1.0, r.ub = 0.0;
      } else {  // a knapsack that all but the smallest (or a covering row) can fill
        double tot = 0.0;
        for (int j = 0; j < kCols; ++j) {
          if (j == u || j == v || uni(0, 1)) r.a[j] = uni(1, 4), tot += r.a[j];
        }
        if (kind == 2 || uni(0, 1)) r.ub = tot - 1.0; else r.lb = 1.0, r.ub = kInf;
      }
      rows.push_back(r);
    }
    std::vector<double> cost(kCols), link(kCols);
    double tot = 0.0;
    for (double& c : cost) c = uni(-6, 3);
    for (double& l : link) l = uni(1, 5), tot += kBlocks * l;
    const double cap = std::floor(tot * uni(3, 6) / 10.0);
    // The points of one block, as bits; those of the model are their products under the common row.
    std::vector<int> of_block;
    for (int bits = 0; bits < 1 << kCols; ++bits) {
      const bool in = std::all_of(rows.begin(), rows.end(), [&](const Row& r) {
        double act = 0.0;
        for (int j = 0; j < kCols; ++j) act += (bits >> j & 1) * r.a[j];
        return act >= r.lb && act <= r.ub;
      });
      if (in) of_block.push_back(bits);
    }
    if (of_block.empty() || of_block.size() > 7) continue;

    Builder b;
    Terms common;
    for (int k = 0; k < kBlocks; ++k) {
      for (int j = 0; j < kCols; ++j) common.push_back({b.col(cost[j], 0.0, 1.0, true), link[j]});
      for (const Row& r : rows) {
        Terms a;
        for (int j = 0; j < kCols; ++j) {
          if (r.a[j] != 0.0) a.push_back({static_cast<Index>(k * kCols + j), r.a[j]});
        }
        b.row(r.lb, r.ub, a);
      }
    }
    b.row(-kInf, cap, common);
    const Model m = b.b.build();
    const MipProblem p = problem(m);
    const ProbingResult pr = probe(p);
    if (pr.infeasible || pr.lifts.empty()) continue;
    const std::vector<size_t> order = lift_order(pr);
    const LiftChoice c = choose_lifts(p, pr, order, p.A.nnz() / 10);
    REQUIRE(c.take <= c.under_cap && c.under_cap <= order.size());
    if (!c.acts) continue;
    ++acted, (c.take > 0 ? fewer : none) += 1;

    const std::vector<RowOf> now = rows_of(with_lifts(p, pr, order, c.take));
    bool kept = true;
    double best = kInf;
    std::vector<size_t> at(kBlocks, 0);
    for (int k = 0; k < kBlocks;) {
      int point = 0;
      for (int l = 0; l < kBlocks; ++l) point |= of_block[at[l]] << (l * kCols);
      double z = 0.0, sum = 0.0;
      for (int j = 0; j < kAll; ++j) z += (point >> j & 1) * cost[j % kCols], sum += (point >> j & 1) * link[j % kCols];
      if (sum <= cap) {
        best = std::min(best, z);
        for (const RowOf& r : now) {
          double act = 0.0;
          for (const auto& [j, v] : r.a) act += (point >> j & 1) * v;
          kept = kept && act >= r.lb - 1e-9 && act <= r.ub + 1e-9;
        }
      }
      for (k = 0; k < kBlocks && ++at[k] == of_block.size(); ++k) at[k] = 0;
    }
    if (!CHECK(kept)) std::fprintf(stderr, "  case %d: the lifted rows cut off a feasible point\n", it);
    const milp_test::ScopedEnv on("MILP_LIFT_SYM", "1");
    SolverParams sp;
    sp.verbosity = 0;
    sp.threads = 1;
    sp.time_limit = 60.0;
    sp.mem_limit_mb = milp_test::kTestMemLimitMb;
    const SolveResult r = solve(m, sp);
    if (best == kInf) {
      CHECK(r.status == Status::Infeasible);
    } else if (!CHECK(r.status == Status::Optimal && std::abs(r.objective - best) <= 1e-6)) {
      std::fprintf(stderr, "  case %d: objective %.17g, enumerated %.17g\n", it, r.objective, best);
    }
  }
  std::printf("  liftings against symmetry: acted on %d of %d models, fewer liftings on %d, none on %d\n", acted, iters, fewer,
              none);
  CHECK(fewer > 0 && none > 0);
}
