// MILP_LNS_POOR (T-1294; default 0: off): while the incumbent is far from the bound the tree's sub-MIPs may use a share
// of the work, and a call goes on with further neighbourhoods until it is used. First the rules (search/lns_poor.hpp),
// then whole searches of one small model: without a constant in the objective its bound stays near 0 and every
// incumbent is poor, with a large constant the same incumbents are good.

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/lns_poor.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

constexpr double kLate = 2.0 * kLnsPoorStart;  // tree work past the start

// min sum of the deviations of A x from half of each row's sum, x binary: the LP bound is 0.
Model split(unsigned seed, int cols, int rows, double offset) {
  std::mt19937 rng(seed);
  ModelBuilder mb;
  mb.model().obj_offset = offset;
  for (int j = 0; j < cols; ++j) mb.add_col("x" + std::to_string(j), 0.0, 0.0, 1.0, VarType::Binary);
  for (int i = 0; i < rows; ++i) {
    int sum = 0;
    std::vector<int> a(static_cast<size_t>(cols));
    for (int& v : a) v = 1 + static_cast<int>(rng() % 99u), sum += v;
    const double half = sum / 2;
    const Index r = mb.add_row("r" + std::to_string(i), half, half);
    for (int j = 0; j < cols; ++j) mb.add_coef(r, j, a[static_cast<size_t>(j)]);
    mb.add_coef(r, mb.add_col("u" + std::to_string(i), 1.0, 0.0, kInf, VarType::Continuous), 1.0);
    mb.add_coef(r, mb.add_col("v" + std::to_string(i), 1.0, 0.0, kInf, VarType::Continuous), -1.0);
  }
  return mb.build();
}

SolveResult run(const Model& m, int threads, bool det) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = det;
  p.seed = 1;
  p.mip_rel_gap = 0.0;
  p.node_limit = milp_test::sanitized_count(30000, 2);  // the second divides; at 2 nodes no call is made
  p.time_limit = 120.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return solve(m, p);
}

// The calls and further neighbourhoods of what ran since c0.
LnsPoorCounts since(const LnsPoorCounts& c0) {
  const LnsPoorCounts c1 = lns_poor_counts();
  return {c1.calls - c0.calls, c1.more - c0.more};
}

}  // namespace

TEST(lns_poor_trigger) {
  CHECK(lns_poor(120.0, 100.0, kLate));    // 17 % of the larger
  CHECK(!lns_poor(105.0, 100.0, kLate));   // 5 %
  CHECK(!lns_poor(100.0, 100.0, kLate));
  CHECK(lns_poor(-80.0, -100.0, kLate));   // a maximization's signs
  CHECK(!lns_poor(-95.0, -100.0, kLate));
  CHECK(lns_poor(5.0, 0.0, kLate));
  CHECK(lns_poor(5.0, -5.0, kLate));
  CHECK(!lns_poor(0.0, 0.0, kLate));
  // Not before the tree has done its first work, and not without an incumbent.
  CHECK(!lns_poor(120.0, 100.0, 0.5 * kLnsPoorStart));
  CHECK(lns_poor(120.0, 100.0, 0.5 * kLnsPoorStart, 0.25 * kLnsPoorStart));
  CHECK(!lns_poor(kInf, 100.0, kLate));
  // No bound yet: poor. The bound of a tree that has ended (+inf): not.
  CHECK(lns_poor(120.0, -kInf, kLate));
  CHECK(!lns_poor(120.0, kInf, kLate));
}

TEST(lns_poor_calls_get_work_up_to_the_share) {
  const double share = lns_poor_share(0.25);
  const double tree = 3e10;  // the sub-MIPs' quarter of tree + sub-MIPs: 1e10
  CHECK(lns_poor_left(share, tree, 0.0) > 0.99e10);
  CHECK(lns_poor_left(share, tree, 0.0) < 1.01e10);
  CHECK(lns_poor_left(share, tree, 0.9e10) > 0.0);
  CHECK(lns_poor_left(share, tree, 1.1e10) < 0.0);
  CHECK(lns_poor_left(share, 2.0 * tree, 1.1e10) > 0.0);  // the tree went on
  // Off without a positive value, and never the whole search.
  CHECK(lns_poor_share(0.0) == 0.0);
  CHECK(lns_poor_share(-1.0) == 0.0);
  CHECK(lns_poor_share(5.0) < 1.0);
}

// The share is 0.8 here, not the 0.25 the switch is meant for: on so small a tree the usual allowance alone gives the
// sub-MIPs more than a quarter of the work, and nothing is left to go on with. With 3 threads the start is past the
// deterministic mode's first round, which has no bound yet (poor, whatever the incumbent).
TEST(lns_poor_searches) {
  const Model poor = split(7, 40, 4, 0.0), good = split(7, 40, 4, 1e5);
  milp_test::ScopedEnv env;
  const auto start = [&](int threads) { env.set("MILP_DEBUG_LNS_POOR_START", threads == 1 ? "6e6" : "2e7"); };
  env.set("MILP_LNS_POOR", nullptr);  // off, the default: no such call
  for (int threads : {1, 3}) {
    start(threads);
    const LnsPoorCounts c0 = lns_poor_counts();
    CHECK(run(poor, threads, true).has_solution);
    const LnsPoorCounts c = since(c0);
    CHECK(c.calls == 0 && c.more == 0);
  }
  env.set("MILP_LNS_POOR", "0.8");
  for (int threads : {1, 3}) {
    // Deterministic: calls that go on, and two equal runs (with 3 threads their points enter one by one).
    start(threads);
    const LnsPoorCounts c0 = lns_poor_counts();
    const SolveResult a = run(poor, threads, true);
    const LnsPoorCounts ca = since(c0);
    const SolveResult b = run(poor, threads, true);
    const LnsPoorCounts cab = since(c0);
    CHECK(ca.calls > 0 && ca.more > 0);
    CHECK_EQ(cab.calls, 2 * ca.calls);
    REQUIRE(a.has_solution && b.has_solution);
    CHECK(poor.violation(a.x).max() <= 1e-6);
    CHECK(a.objective == b.objective && a.bound == b.bound);
    CHECK_EQ(a.stats.nodes, b.stats.nodes);
    CHECK_EQ(a.stats.lp_iterations, b.stats.lp_iterations);
    CHECK_EQ(a.stats.work, b.stats.work);
    // The same model with a good incumbent: none.
    const LnsPoorCounts c1 = lns_poor_counts();
    CHECK(run(good, threads, true).has_solution);
    const LnsPoorCounts c = since(c1);
    CHECK(c.calls == 0 && c.more == 0);
  }
  for (int threads : {1, 3}) {
    // The default mode. With 3 threads the number of calls depends on the clock: only one thread's is asked for.
    start(threads);
    const LnsPoorCounts c0 = lns_poor_counts();
    const SolveResult r = run(poor, threads, false);
    const LnsPoorCounts c = since(c0);
    if (threads == 1) CHECK(c.calls > 0);
    REQUIRE(r.has_solution);
    CHECK(poor.violation(r.x).max() <= 1e-6);
    CHECK(r.bound <= r.objective + 1e-6);
  }
}
