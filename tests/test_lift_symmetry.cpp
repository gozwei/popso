// MILP_LIFT_SYM (T-1311; off by default): the cap on a probing pass's liftings does not cut between equals where that breaks
// the problem's symmetry (presolve/lift_symmetry.hpp). Models of interchangeable blocks: where the cap falls inside a
// run of equal liftings, where the liftings themselves lose the group, where main's path runs, and random ones point by
// point.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/presolve/lift_symmetry.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/presolve/probing.hpp"
#include "milp/search/mip_problem.hpp"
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
PresolveOptions one_pass(bool lift_sym) {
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
Pass presolved(const MipProblem& p, bool lift_sym) {
  Presolver pre;
  REQUIRE(pre.run(p, one_pass(lift_sym), Logger(0)) == PresolveStatus::Reduced);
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

bool same_as_with(const MipProblem& reduced, const MipProblem& p, const ProbingResult& pr, size_t count) {
  return rows_of(reduced) == rows_of(with_lifts(p, pr, lift_order(pr), count));
}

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
  Builder b;
  const MipProblem p = two_liftings(8);
  for (Index j = 0; j < p.num_cols(); ++j) b.col(p.cost[j],p.col_lb[j], p.col_ub[j], p.is_int[j] != 0);
  for (const RowOf& r : rows_of(p)) b.row(r.lb, r.ub, r.a);
  const Model m = b.b.build();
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
  CHECK(run("1", true) != run("0", true));
  {
    const milp_test::ScopedEnv none("MILP_NO_SYMMETRY", "1");
    CHECK_EQ(run("1", true), run("0", true));
    const milp_test::ScopedEnv on("MILP_LIFT_SYM", "1");
    CHECK(!PresolveOptions::from_env().lift_sym);
  }
  const milp_test::ScopedEnv on("MILP_LIFT_SYM", "1");
  CHECK(PresolveOptions::from_env().lift_sym);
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

TEST(lift_symmetry_stops_at_the_time_limit) {
  // No time left: no detection, the cap stands. (With time it acts here: the first test.)
  const MipProblem p = two_liftings(8);
  const ProbingResult pr = probe(p);
  const std::vector<size_t> order = lift_order(pr);
  for (const double left : {0.0, -1.0, 1e-9}) {
    const LiftChoice r = choose_lifts(p, pr, order, p.A.nnz() / 10, left);
    CHECK(!r.acts);
    CHECK_EQ(r.take, 11u);
    if (left <= 0.0) CHECK_EQ(r.work, 0);
    CHECK(r.clock_stop == (left > 0.0));
  }
  PresolveOptions o = one_pass(true);
  o.lift_sym_time = 0.0;
  Presolver pre;
  REQUIRE(pre.run(p, o, Logger(0)) == PresolveStatus::Reduced);
  CHECK_EQ(pre.stats().lift_sym_passes, 0);
  CHECK_EQ(pre.stats().probing_lifts, 11);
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
