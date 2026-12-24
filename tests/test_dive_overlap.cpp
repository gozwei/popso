// MILP_BARRIER_DIVE_OVERLAP (T-1049, off): after a barrier root the vector-length dive goes on beside the tree once it is
// the last root heuristic. MILP_DEBUG_DIVE_HOLD keeps it from starting for a while, or until its search tells it to end,
// so that on these small models it is still there at each end of the search: every one of them must join it, and none may
// wait for it except a root restart.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Longer than any of these solves takes, also under a sanitizer: a solve that waits for the dive is seen by its time.
constexpr double kHold = 60.0;

struct Run {
  SolveResult result;
  long long left = 0, ended = 0, stopped = 0;
  double seconds = 0.0;
};

// A solve with a barrier root, the switch at `value`, the dive held for `hold` seconds and left running once it was the
// last root heuristic for `alone` seconds.
Run run(const Model& m, const char* value, double hold, int threads, const std::function<void(SolverParams&)>& set = {},
        double alone = 0.0) {
  milp_test::ScopedEnv env("MILP_BARRIER_DIVE_OVERLAP", value);
  env.set("MILP_BARRIER_DIVE_OVERLAP_MIN", std::to_string(alone).c_str());
  env.set("MILP_DEBUG_DIVE_HOLD", std::to_string(hold).c_str());
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.time_limit = 2 * kHold;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  p.lp_method = LpMethod::Barrier;
  if (set) set(p);
  const DiveOverlapCounts before = dive_overlap_counts();
  const auto t0 = std::chrono::steady_clock::now();
  Run r;
  r.result = solve(m, p);
  r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const DiveOverlapCounts after = dive_overlap_counts();
  r.left = after.left - before.left, r.ended = after.ended - before.ended, r.stopped = after.stopped - before.stopped;
  return r;
}

// A vehicle routing problem that takes a tree of thousands of nodes. Which incumbent its root ends with is up to the
// clock, whether the dive is left running is not: a restart needs an incumbent within 43 of the root bound 321, and the
// optimum is 416; and with fewer than four threads the root heuristics always run before the tree (MILP_ROOT_HEUR_RULE).
constexpr double kOptimum = 416.0;
Model tree_model() { return read_mps(std::string(MILP_SOURCE_DIR) + "/benchmarks/instances/cvrp_medium_1.mps"); }

}  // namespace

// The tree closes the problem while the dive is held: it is told to end, and the answer is the one without the switch.
TEST(dive_overlap_tree_ends_first) {
  const Model m = tree_model();
  for (int threads : {2, 3}) {
    const Run r = run(m, "1", kHold, threads);
    CHECK(r.result.status == Status::Optimal);
    CHECK_NEAR(r.result.objective, kOptimum, 1e-6);
    CHECK(r.left == 1);
    CHECK(r.ended == 1);
    CHECK(r.stopped == 1);
    CHECK(r.seconds < kHold);
  }
}

// The dive ends beside the tree, whose helper then joins the tree.
TEST(dive_overlap_dive_ends_first) {
  const Model m = tree_model();
  const Run r = run(m, "1", 0.02, 3);
  CHECK(r.result.status == Status::Optimal);
  CHECK_NEAR(r.result.objective, kOptimum, 1e-6);
  CHECK(r.ended == r.left);  // 0 of 0 where the other heuristics took longer than the dive
}

// A callback that stops the solve at the first incumbent after the dive was left running.
TEST(dive_overlap_callback_stops) {
  const Model m = tree_model();
  const long long before = dive_overlap_counts().left;
  long long calls_after = 0;
  double worst = 0.0;
  const Run r = run(m, "1", kHold, 3, [&](SolverParams& p) {
    p.on_incumbent = [&](const std::vector<double>& x, double, double) {
      worst = std::max(worst, m.violation(x).max());
      if (dive_overlap_counts().left == before) return false;
      ++calls_after;
      return true;
    };
  });
  CHECK(r.left == 1);
  CHECK(r.ended == 1);
  CHECK(calls_after <= 1);  // 0 where the root found the optimum
  CHECK(worst <= 1e-6);
  CHECK(r.result.has_solution);
  CHECK(r.result.status == Status::Interrupted || r.result.status == Status::Optimal);
  CHECK(r.seconds < kHold);
}

// An interrupt from another thread as soon as the dive was left running, and the node limit.
TEST(dive_overlap_interrupt_and_limit) {
  const Model m = tree_model();
  std::atomic<bool> interrupt{false}, over{false};
  const long long before = dive_overlap_counts().left;
  std::thread watch([&] {
    while (!over.load() && dive_overlap_counts().left == before) std::this_thread::sleep_for(std::chrono::microseconds(200));
    interrupt = true;
  });
  Run r = run(m, "1", kHold, 3, [&](SolverParams& p) { p.interrupt = &interrupt; });
  over = true;
  watch.join();
  CHECK(r.left == 1);
  CHECK(r.ended == 1);
  CHECK(r.result.has_solution);
  CHECK(r.result.status == Status::Interrupted || r.result.status == Status::Optimal);
  CHECK(r.seconds < kHold);

  r = run(m, "1", kHold, 3, [](SolverParams& p) { p.node_limit = 20; });
  CHECK(r.result.status == Status::NodeLimit);
  CHECK(r.result.has_solution);
  CHECK(r.result.bound <= kOptimum + 1e-6);
  CHECK(r.left == 1);
  CHECK(r.ended == 1);
  CHECK(r.seconds < kHold);
}

// The root restarts after the dive was left running (here as soon as one integer is fixed: strong branching fixes one,
// the restart test at the release sees none). The dive ends first, and the restarted search leaves none. The model is a
// random fixed-charge problem of 26 items; its root bound, 344 at best, is below the optimum 360 (also SCIP's and CBC's),
// so no point found during the wait ends the search. Where one does, the search keeps its verdict and does not restart:
// on mkp_tiny_1 the helper thread's point meets the root bound.
TEST(dive_overlap_root_restart) {
  milp_test::ScopedEnv env("MILP_RESTART_MIN", "1");
  env.set("MILP_RESTART_FRAC", "0");
  const Model m = read_lp(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t1049_dive_overlap_restart.lp");
  Run r = run(m, "1", 0.1, 2);
  if (r.left == 0) r = run(m, "1", 10.0, 2);  // a machine so busy that the other heuristics took longer
  CHECK(r.result.status == Status::Optimal);
  CHECK_NEAR(r.result.objective, 360.0, 1e-6);
  CHECK(r.left == 1);
  CHECK(r.ended == 1);
  CHECK(r.stopped == 0);
  CHECK(r.result.stats.restarts >= 1);

  r = run(read_mps(std::string(MILP_SOURCE_DIR) + "/benchmarks/instances/mkp_tiny_1.mps"), "1", kHold, 2);
  CHECK(r.result.status == Status::Optimal);
  CHECK_NEAR(r.result.objective, 2220.0, 1e-6);
  CHECK(r.left == 1);
  CHECK(r.ended == 1);
  CHECK(r.result.stats.restarts == 0);
  CHECK(r.seconds < kHold);
}

// The helper thread's early LNS goes on beside the dive and the tree, as one of the threads. It starts after the first
// local search (about a second), so the task waits for longer before it leaves the dive.
TEST(dive_overlap_early_lns) {
  std::mt19937 rng(1049);
  ModelBuilder b;
  for (int j = 0; j < 600; ++j) b.add_col("x" + std::to_string(j), 1.0, 0, 1, VarType::Binary);
  for (int i = 0; i < 300; ++i) {
    const Index r = b.add_row("r" + std::to_string(i), 1.0, kInf);
    std::set<Index> in;
    while (in.size() < 10) in.insert(static_cast<Index>(rng() % 600));
    for (Index j : in) b.add_coef(r, j, 1.0);
  }
  const Model m = b.build();
  long long lns = 0;
  for (const auto& [alone, limit] : {std::pair{2.0, 5.0}, std::pair{15.0, 45.0}}) {
    if (lns > 0) break;  // the second try is for a machine too busy for the first
    const long long before = dive_overlap_counts().lns;
    const Run r = run(m, "1", kHold, 3, [&, limit = limit](SolverParams& p) { p.time_limit = limit; }, alone);
    lns = dive_overlap_counts().lns - before;
    CHECK(r.result.has_solution);
    CHECK(m.violation(r.result.x).max() <= 1e-6);
    CHECK(r.result.bound <= r.result.objective + 1e-6);
    CHECK(r.left == 1);
    CHECK(r.ended == 1);
    CHECK(r.seconds < kHold);
  }
  CHECK(lns == 1);
}

// Off, with one thread, in deterministic mode and after a dual simplex root the task runs the dive as before.
TEST(dive_overlap_does_not_act) {
  const Model m = tree_model();
  CHECK(run(m, nullptr, 0.0, 3).left == 0);
  CHECK(run(m, "0", 0.0, 3).left == 0);
  CHECK(run(m, "1", 0.0, 1).left == 0);
  CHECK(run(m, "1", 0.0, 3, [](SolverParams& p) { p.deterministic = true; }).left == 0);
  CHECK(run(m, "1", 0.0, 3, [](SolverParams& p) { p.lp_method = LpMethod::Simplex; }).left == 0);
}
