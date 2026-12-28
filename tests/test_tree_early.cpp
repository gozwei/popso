// MILP_ROOT_TREE_EARLY (T-1249; default 2 since T-1255, the runs here with nullptr; 0: off): the root does not wait for
// its last heuristic (1) nor for the LNS rounds (2); they go on beside root strong branching and the tree.
// MILP_DEBUG_TREE_EARLY_HOLD keeps the last task's result back for a while, or until its search tells it to end, so that
// on these small models it is still there at each end of the search: every one of them must join it, and none may wait
// for it except a root restart. Below 0 the root goes on beside no task, so that it is asked at the LNS rounds.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Longer than any of these solves takes, also under a sanitizer: a solve that waits for the task is seen by its time.
constexpr double kHold = 60.0;

struct Run {
  SolveResult result;
  long long tasks = 0, rounds = 0, ended = 0, stopped = 0;
  double seconds = 0.0;
};

long long released() {
  const TreeEarlyCounts c = tree_early_counts();
  return c.tasks + c.rounds;
}

Run run(const Model& m, const char* value, double hold, int threads,
        const std::function<void(SolverParams&)>& set = {}) {
  milp_test::ScopedEnv env("MILP_ROOT_TREE_EARLY", value);
  env.set("MILP_DEBUG_TREE_EARLY_HOLD", std::to_string(hold).c_str());
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.time_limit = 2 * kHold;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  if (set) set(p);
  const TreeEarlyCounts before = tree_early_counts();
  const auto t0 = std::chrono::steady_clock::now();
  Run r;
  r.result = solve(m, p);
  r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const TreeEarlyCounts after = tree_early_counts();
  r.tasks = after.tasks - before.tasks, r.rounds = after.rounds - before.rounds;
  r.ended = after.ended - before.ended, r.stopped = after.stopped - before.stopped;
  return r;
}

// tests/test_dive_overlap.cpp's: a tree of thousands of nodes, and no root restart within reach of any incumbent. With
// fewer than four threads the root heuristics always run before the tree (MILP_ROOT_HEUR_RULE).
constexpr double kOptimum = 416.0;
Model instance(const std::string& name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/benchmarks/instances/" + name + ".mps");
}
Model tree_model() { return instance("cvrp_medium_1"); }

// Runs `m` and interrupts it from another thread as soon as its root went on.
Run interrupted_run(const Model& m, const char* value, double hold) {
  std::atomic<bool> interrupt{false}, over{false};
  const long long before = released();
  std::thread watch([&] {
    while (!over.load() && released() == before) std::this_thread::sleep_for(std::chrono::microseconds(200));
    interrupt = true;
  });
  const Run r = run(m, value, hold, 3, [&](SolverParams& p) { p.interrupt = &interrupt; });
  over = true;
  watch.join();
  return r;
}

}  // namespace

// The tree closes the problem while the task is held: it is told to end, and the answer is the one without the switch.
TEST(tree_early_tree_ends_first) {
  const Model m = tree_model();
  for (const char* value : {static_cast<const char*>(nullptr), "1", "2"}) {
    for (int threads : {2, 3}) {
      const Run r = run(m, value, kHold, threads);
      CHECK(r.result.status == Status::Optimal);
      CHECK_NEAR(r.result.objective, kOptimum, 1e-6);
      CHECK(r.tasks == 1);
      CHECK(r.rounds == 0);
      CHECK(r.ended == 1);
      CHECK(r.stopped == 0);
      CHECK(r.seconds < kHold);
    }
  }
}

// The task ends beside the tree, whose thread then joins the tree.
TEST(tree_early_task_ends_first) {
  const Model m = tree_model();
  const Run r = run(m, "1", 0.02, 3);
  CHECK(r.result.status == Status::Optimal);
  CHECK_NEAR(r.result.objective, kOptimum, 1e-6);
  CHECK(r.tasks <= 1);  // 0 where the root's thread woke up later than the task ended
  CHECK(r.ended == r.tasks);
}

// A callback that stops the solve at the first incumbent after the root went on.
TEST(tree_early_callback_stops) {
  const Model m = tree_model();
  const long long before = released();
  long long calls_after = 0;
  double worst = 0.0;
  const Run r = run(m, "1", kHold, 3, [&](SolverParams& p) {
    p.on_incumbent = [&](const std::vector<double>& x, double, double) {
      worst = std::max(worst, m.violation(x).max());
      if (released() == before) return false;
      ++calls_after;
      return true;
    };
  });
  CHECK(r.tasks == 1);
  CHECK(r.ended == 1);
  CHECK(calls_after <= 1);  // 0 where the root found the optimum
  CHECK(worst <= 1e-6);
  CHECK(r.result.has_solution);
  CHECK(r.result.status == Status::Interrupted || r.result.status == Status::Optimal);
  CHECK(r.seconds < kHold);
}

TEST(tree_early_interrupt_and_limit) {
  const Model m = tree_model();
  Run r = interrupted_run(m, "1", kHold);
  CHECK(r.tasks == 1);
  CHECK(r.ended == 1);
  CHECK(r.result.has_solution);
  CHECK(r.result.status == Status::Interrupted || r.result.status == Status::Optimal);
  CHECK(r.seconds < kHold);

  r = run(m, "1", kHold, 3, [](SolverParams& p) { p.node_limit = 20; });
  CHECK(r.result.status == Status::NodeLimit);
  CHECK(r.result.has_solution);
  CHECK(r.result.bound <= kOptimum + 1e-6);
  CHECK(r.tasks == 1);
  CHECK(r.ended == 1);
  CHECK(r.seconds < kHold);
}

// The root restarts after it went on (here as soon as one integer is fixed: strong branching fixes one): the task ends
// first, with its result. The restarted root may go on early too, and may end without a tree. On mkp_tiny_1 the root
// itself closes the problem, and the task is told to end.
TEST(tree_early_root_restart) {
  milp_test::ScopedEnv env("MILP_RESTART_MIN", "1");
  env.set("MILP_RESTART_FRAC", "0");
  const Model m = read_lp(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t1049_dive_overlap_restart.lp");
  Run r = run(m, "1", 0.1, 2);
  if (r.tasks == 0) r = run(m, "1", 10.0, 2);  // a machine so busy that the root's thread woke up too late
  CHECK(r.result.status == Status::Optimal);
  CHECK_NEAR(r.result.objective, 360.0, 1e-6);
  CHECK(r.tasks >= 1);
  CHECK(r.ended == r.tasks + r.rounds);
  CHECK(r.result.stats.restarts >= 1);

  r = run(instance("mkp_tiny_1"), "1", kHold, 2);
  CHECK(r.result.status == Status::Optimal);
  CHECK_NEAR(r.result.objective, 2220.0, 1e-6);
  CHECK(r.ended == r.tasks + r.rounds);
  CHECK(r.seconds < kHold);
}

// The LNS rounds beside the tree: a root LP of more than 2000 iterations, an incumbent far from the root bound, and no
// root restart (on some seeds the root's 22nd fixed column of 224 makes one due, and the root waits). With value 1 the
// root waits for them, with the default not. An interrupt ends them.
TEST(tree_early_lns_rounds) {
  milp_test::ScopedEnv env("MILP_RESTART_MIN", "1000");
  const Model m = instance("jobshop_large_1");
  Run r = run(m, nullptr, -1.0, 3);
  CHECK(r.result.status == Status::Optimal);
  CHECK_NEAR(r.result.objective, 743.0, 1e-5);
  CHECK(r.tasks == 0);
  CHECK(r.rounds >= 1);
  CHECK(r.ended == r.rounds);

  r = run(m, "1", -1.0, 3, [](SolverParams& p) { p.node_limit = 1; });
  CHECK(r.result.has_solution);
  CHECK(r.tasks + r.rounds == 0);
  CHECK(r.ended == 0);

  r = interrupted_run(m, "2", -1.0);
  CHECK(r.rounds >= 1);
  CHECK(r.ended == r.rounds);
  CHECK(r.result.has_solution);
  CHECK(r.result.status == Status::Interrupted);
}

// MILP_CUTPROP (set, whatever its value): the root's end gives the propagation another problem, which a task beside it
// may be reading, so the root waits. The hold makes the run without it go on beside its last task every time.
TEST(tree_early_off_with_cutprop) {
  const Model m = tree_model();
  for (const char* cutprop : {"1", "0"}) {
    const milp_test::ScopedEnv env("MILP_CUTPROP", cutprop);
    for (const char* value : {static_cast<const char*>(nullptr), "1"}) {
      const Run r = run(m, value, kHold, 3);
      CHECK(r.result.status == Status::Optimal);
      CHECK_NEAR(r.result.objective, kOptimum, 1e-6);
      CHECK(r.tasks + r.rounds == 0);
      CHECK(r.ended == 0);
      CHECK(r.seconds < kHold);
    }
  }
  CHECK(run(m, nullptr, kHold, 3).tasks == 1);
}

// Off, with one thread, in deterministic mode and with another mode that leaves a part of the root heuristics beside
// the tree, the root waits as before.
TEST(tree_early_does_not_act) {
  const Model m = tree_model();
  const long long before = released();
  run(m, "0", 0.0, 3);
  run(m, nullptr, 0.0, 1);
  run(m, nullptr, 0.0, 3, [](SolverParams& p) { p.deterministic = true; });
  milp_test::ScopedEnv env("MILP_ROOT_RENS_ASYNC", "1");
  run(m, nullptr, 0.0, 3);
  CHECK(released() == before);
}
