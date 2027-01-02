// MILP_INC_ORIG (T-1021; on by default; solver/postsolve.hpp): the search of a presolved problem takes a new incumbent
// only if the problem before presolve holds it. The model is t1021_sparsify_row.lp: presolve's sparsify puts
// (r - 65 e) / 128 in r's place, whose tolerance of 1e-6 is 1.28e-4 in the model, and z = 0 (objective 0) misses the
// model by 1e-4; the optimum is z = 1. milo-v12-6-r2-40-1 loses its solution in the same way: the false incumbent
// replaces the true one, postsolve_result refuses it, and there is no time for the re-solve without presolve.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/interrupt.hpp"
#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/presolve/int_fold.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/postsolve.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Presolve without the steps that see z = 1 by themselves or take the rows apart before sparsify does.
constexpr const char* kStepsOff = "bounds,probing,substitution,aggregation";

Model sparsify_row_model() {
  return read_lp(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t1021_sparsify_row.lp");
}

SolverParams test_params(int threads, bool det, double time_limit) {
  SolverParams params;
  params.verbosity = 0;
  params.threads = threads;
  params.deterministic = det;
  params.time_limit = time_limit;
  params.mem_limit_mb = milp_test::kTestMemLimitMb;
  return params;
}

// 25 binaries under three knapsack rows: without heuristics and cuts its points come from the tree.
MipProblem tree_knapsack(std::mt19937& rng) {
  ModelBuilder b;
  const int n = 25;
  for (int j = 0; j < n; ++j) {
    const double cost = -static_cast<double>(20 + rng() % 40);
    b.add_col("x" + std::to_string(j), cost, 0, 1, VarType::Integer);
  }
  for (int i = 0; i < 3; ++i) {
    const Index r = b.add_row("r" + std::to_string(i), -kInf, 200);
    for (Index j = 0; j < n; ++j) b.add_coef(r, j, static_cast<double>(10 + rng() % 40));
  }
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  return p;
}

}  // namespace

// The whole solve, 1 and 2 threads, opportunistic and deterministic. With no time left when the presolved search has
// ended (MILP_DEBUG_RESOLVE_WAIT waits past the limit before a re-solve; the search takes a few milliseconds) the switch
// off ends TIME_LIMIT without a solution, the switch on with the optimum's point. With time left both end OPTIMAL.
TEST(inc_orig_solve_keeps_its_solution) {
  const milp_test::ScopedEnv steps("MILP_PRESOLVE_OFF", kStepsOff);
  const Model m = sparsify_row_model();
  const double limit = milp_test::kSanitized ? 2.0 : 0.4;
  char past[32];
  std::snprintf(past, sizeof past, "%g", limit + 0.05);
  for (int on = 0; on < 2; ++on) {
    const milp_test::ScopedEnv env("MILP_INC_ORIG", on ? nullptr : "0");  // on: the default
    CHECK(inc_orig() == (on != 0));
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        const SolveResult full = solve(m, test_params(threads, det != 0, 60.0));
        SolveResult cut;
        {
          const milp_test::ScopedEnv wait("MILP_DEBUG_RESOLVE_WAIT", past);
          cut = solve(m, test_params(threads, det != 0, limit));
        }
        bool ok = CHECK(full.status == Status::Optimal) && CHECK(full.has_solution) &&
                  CHECK_NEAR(full.objective, 1.0, 1e-6) && CHECK(m.violation(full.x).max() <= 1e-6);
        ok = CHECK(cut.status == Status::TimeLimit) && CHECK(cut.has_solution == (on != 0)) && ok;
        if (on && cut.has_solution) {
          ok = CHECK_NEAR(cut.objective, 1.0, 1e-6) && CHECK(m.violation(cut.x).max() <= 1e-6) &&
               CHECK(cut.bound <= cut.objective) && ok;
        }
        if (!ok) {
          std::printf("  switch %d, %d threads, deterministic %d: %s %.10g; past the limit %s, solution %d, %.10g, "
                      "bound %.10g\n", on, threads, det, to_string(full.status), full.objective, to_string(cut.status),
                      cut.has_solution ? 1 : 0, cut.objective, cut.bound);
        }
      }
    }
  }
}

// Models whose presolved problem has nothing but points that the model does not hold: solved again without presolve, as
// with the switch off, where postsolve_result refuses the search's answer.
// t0821_near_parallel7534.mps: every point at the optimum is refused, and the search ends on its refusals (without that
// 20,000 nodes and no solution). t0877_ray_8_7659.mps: the presolved root LP is unbounded, and the point found for it
// (objective -3e27) misses the model by 9.6e8; without the re-solve the answer was INF_OR_UNBD.
TEST(inc_orig_presolved_problem_without_a_point) {
  const milp_test::ScopedEnv env("MILP_INC_ORIG", "1");
  const auto read = [](const char* f) { return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + f); };
  const Model near_parallel = read("t0821_near_parallel7534.mps"), ray = read("t0877_ray_8_7659.mps");
  for (int threads = 1; threads <= 2; ++threads) {
    for (int det = 0; det < 2; ++det) {
      SolverParams params = test_params(threads, det != 0, 60.0);
      params.node_limit = 200000;  // deterministic on 2 threads the first round has 10,000 of these small nodes
      const SolveResult a = solve(near_parallel, params), b = solve(ray, params);
      const double gap = std::max(params.mip_abs_gap, params.mip_rel_gap) + 1e-6;
      // Its answer misses r1 by 6.4e-6 with the switch off too (the point of the re-solve): not checked here.
      bool ok = CHECK(a.status == Status::Optimal) && CHECK_NEAR(a.objective, -0.475243181253, gap);
      ok = CHECK(b.status == Status::Unbounded) && ok;
      if (!ok) {
        std::printf("  %d threads, deterministic %d: %s %.12g, %lld nodes; %s\n", threads, det, to_string(a.status),
                    a.objective, a.stats.nodes, to_string(b.status));
      }
    }
  }
}

// t0683_near_parallel9532.mps: a single refusal, of the root's lattice point, which misses the model by 2.0e-4, and a
// tree that goes on without a point (78,000 nodes in 20 s, no solution). It is to end with time and nodes left for the
// re-solve without presolve, which needs 2 nodes: at the default gap soon after the bound has met the refused point, at a
// gap of 1e-12, where the bound stays 6e-8 short of it, after ten times the root's effort (54,000 nodes, 8 s: one run,
// not under a sanitizer). A deterministic run ends at the same node every time.
TEST(inc_orig_search_without_a_point_ends) {
  const milp_test::ScopedEnv env("MILP_INC_ORIG", "1");
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0683_near_parallel9532.mps");
  for (const double gap : {1e-4, 1e-12}) {
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        const bool met = gap > 1e-6;
        if (!met && (threads > 1 || det || milp_test::kSanitized)) continue;
        SolverParams params = test_params(threads, det != 0, 60.0);
        params.mip_rel_gap = gap;
        params.node_limit = met ? 20000 : 200000;
        const SolveResult a = solve(m, params);
        bool ok = CHECK(a.status == Status::Optimal && a.has_solution) &&
                  CHECK_NEAR(a.objective, -19.5663505417, 20.0 * gap + 1e-6);
        long long again = a.stats.nodes;
        if (det) again = solve(m, params).stats.nodes;
        ok = CHECK(again == a.stats.nodes) && ok;
        if (!ok) {
          std::printf("  gap %g, %d threads, deterministic %d: %s %.12g, %lld nodes, again %lld\n", gap, threads, det,
                      to_string(a.status), a.objective, a.stats.nodes, again);
        }
      }
    }
  }
}

// t1087_near_parallel939.mps (T-1087): the terms of r1 and r2 reach 5e13, and the check's plain double sums of them are
// off by more than the tolerance of 1e-6 at points that hold every row exactly. The check refused them all: 2,000 nodes
// at gap 0 and no solution. They are measured without rounding error, and the first one closes the search.
TEST(inc_orig_point_refused_by_rounding_alone) {
  const milp_test::ScopedEnv env("MILP_INC_ORIG", "1");
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t1087_near_parallel939.mps");
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  for (int threads = 1; threads <= 2; ++threads) {
    for (int det = 0; det < 2; ++det) {
      SolverParams params = test_params(threads, det != 0, 60.0);
      params.mip_rel_gap = params.mip_abs_gap = 0.0;
      params.node_limit = 2000;
      const SolveResult a = solve(m, params);
      bool ok = CHECK(a.status == Status::Optimal) && CHECK(a.has_solution) &&
                CHECK_NEAR(a.objective, -8.484088547, 1e-6) && CHECK(a.stats.nodes <= 100);
      ok = ok && CHECK(p.max_violation_exact(a.x, 0.0) <= 1e-6);
      if (!ok) {
        std::printf("  %d threads, deterministic %d: %s, solution %d, %.12g, %lld nodes\n", threads, det,
                    to_string(a.status), a.has_solution ? 1 : 0, a.objective, a.stats.nodes);
      }
    }
  }
}

// MILP_INC_ORIG_FOLD_LAZY (T-1096), t1096_fold_sparsify_row.lp: the model above beside items that MILP_FOLD_INT folds. The
// folded problem holds the point with z = 0 (objective 17), and split back it misses the model. The fold's search takes
// it, and postsolve_result refuses the answer: the solve ends as with MILP_INC_ORIG=0, OPTIMAL at 18 from the re-solve
// without presolve, or without a solution where the limit leaves no time for that; never with 17. With the switch at 0
// the point is split and refused when it is offered.
TEST(inc_orig_fold_lazy_split_point_misses_the_model) {
  const milp_test::ScopedEnv steps("MILP_PRESOLVE_OFF", kStepsOff);
  const milp_test::ScopedEnv items("MILP_MERGE_ITEMS", "0");  // it would take the items in presolve (T-0962)
  const milp_test::ScopedEnv fold("MILP_FOLD_INT", "1");
  const Model m = read_lp(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t1096_fold_sparsify_row.lp");
  const double limit = milp_test::kSanitized ? 2.0 : 0.4;
  char past[32];
  std::snprintf(past, sizeof past, "%g", limit + 0.05);
  struct Arm {
    SolveResult full, cut;
    long long folds = 0, splits = 0;  // of the full solve
  };
  const auto run = [&](const char* check, const char* lazy, int threads, bool det, const char* taken = "0") {
    const milp_test::ScopedEnv inc("MILP_INC_ORIG", check), only("MILP_INC_ORIG_FOLD_LAZY", lazy);
    const milp_test::ScopedEnv take("MILP_INC_ORIG_TAKE", taken);  // T-1097
    Arm a;
    const IntFoldCounts before = int_fold_counts();
    a.full = solve(m, test_params(threads, det, 60.0));
    const IntFoldCounts after = int_fold_counts();
    a.folds = after.folds - before.folds, a.splits = after.splits - before.splits;
    const milp_test::ScopedEnv wait("MILP_DEBUG_RESOLVE_WAIT", past);
    a.cut = solve(m, test_params(threads, det, limit));
    return a;
  };
  for (int threads = 1; threads <= 2; ++threads) {
    for (int det = 0; det < 2; ++det) {
      const Arm off = run("0", nullptr, threads, det != 0), lazy = run("1", nullptr, threads, det != 0);
      const Arm each = run("1", "0", threads, det != 0);
      const Arm lazy_take = run("1", nullptr, threads, det != 0, nullptr);  // all defaults
      const Arm each_take = run("1", "0", threads, det != 0, nullptr);
      bool ok = true;
      for (const Arm* a : {&off, &lazy, &each, &lazy_take, &each_take}) {
        ok = CHECK(a->full.status == Status::Optimal) && CHECK(a->full.has_solution) &&
             CHECK_NEAR(a->full.objective, 18.0, 1e-6) && CHECK(m.violation(a->full.x).max() <= 1e-6) &&
             CHECK(a->folds == 1) && ok;
        if (a->cut.has_solution) ok = CHECK(m.violation(a->cut.x).max() <= 1e-6) && ok;
      }
      ok = CHECK(off.cut.status == Status::TimeLimit && !off.cut.has_solution) && ok;
      ok = CHECK(lazy.cut.status == Status::TimeLimit && !lazy.cut.has_solution) && ok;
      if (det) {
        ok = CHECK(lazy.full.stats.work == off.full.stats.work && lazy.full.stats.nodes == off.full.stats.nodes) && ok;
        ok = CHECK(lazy.splits == off.splits && each.splits > off.splits) && ok;
      }
      if (!ok) {
        const std::pair<const char*, const Arm*> arms[] = {
            {"off", &off}, {"lazy", &lazy}, {"each", &each}, {"lazy, take", &lazy_take}, {"each, take", &each_take}};
        for (const auto& [name, a] : arms) {
          std::printf("  %d threads, deterministic %d, %s: %s %.10g, work %lld, %lld nodes, %lld folds, %lld splits; "
                      "past the limit %s, solution %d, %.10g\n", threads, det, name,
                      to_string(a->full.status), a->full.objective, static_cast<long long>(a->full.stats.work),
                      static_cast<long long>(a->full.stats.nodes), a->folds, a->splits, to_string(a->cut.status),
                      a->cut.has_solution ? 1 : 0, a->cut.objective);
        }
      }
    }
  }
}

// The check itself on the presolved problem, and what the solver does with the point it keeps.
TEST(inc_orig_check_reads_the_problem_before_presolve) {
  const Logger quiet(0);
  const Timer timer;
  const SolverParams params = test_params(1, false, 60.0);
  const Model m = sparsify_row_model();
  const std::vector<std::string>& names = m.col_names;
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  REQUIRE(static_cast<Index>(names.size()) == p.num_cols());
  PresolveOptions o;
  o.bound_tightening = o.coef_tightening = o.parallel_rows = o.parallel_cols = o.dominated_cols = false;
  o.dual_fixing = o.dual_aggregation = o.aggregation = o.substitution = o.probing = false;
  Presolver pre;
  REQUIRE(pre.run(p, o, quiet) == PresolveStatus::Reduced);
  REQUIRE(pre.stats().sparsify_scaled == 1);
  const MipProblem& q = pre.reduced();
  REQUIRE(q.num_cols() == p.num_cols());
  // A point of the model with x1 + .. + x5 = 1000 and w1 = w2 = y2 = 0.
  auto point = [&](double y1, double z) {
    const std::pair<const char*, double> values[] = {{"x1", 200.0}, {"x2", 200.0}, {"x3", 200.0}, {"x4", 50.0},
                                                     {"x5", 350.0}, {"y1", y1},    {"z", z}};
    std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
    for (const auto& [name, v] : values) {
      for (size_t j = 0; j < x.size(); ++j) {
        if (names[j] == name) x[j] = v;
      }
    }
    return x;
  };
  const std::vector<double> wrong = point(1.0, 0.0), right = point(1.0001, 1.0), repairable = point(1.0, 1.0);
  for (const std::vector<double>& x : {wrong, repairable}) {
    CHECK(q.max_violation(pre.crush(x)) <= 1e-6);
    CHECK_NEAR(p.max_violation(x), 1e-4, 1e-9);
  }
  REQUIRE(p.max_violation(right) <= 1e-9);

  KeptPoint held;
  const auto asks = [](const SearchOptions::IncumbentCheck& c) {
    return [c](const std::vector<double>& x, double objective) { return c(x, objective, nullptr); };
  };
  const auto check = asks(incumbent_check(p, pre, params, timer, {}, &held));
  for (int again = 0; again < 2; ++again) CHECK(!check(pre.crush(wrong), 0.0));  // the second from the cache
  CHECK(held.x.empty());
  CHECK(check(pre.crush(repairable), 1.0));  // y1 moves by 1e-4, the same objective
  REQUIRE(!held.x.empty());
  CHECK(p.max_violation(held.x) <= 1e-6);
  CHECK_NEAR(held.objective, 1.0, 1e-9);
  // An answer worse than an accepted point is the final polish's and stands.
  MipResult claim;
  claim.status = Status::Optimal, claim.has_solution = true, claim.x = right, claim.objective = claim.bound = 1.5;
  CHECK(!held_beats_optimal(p, params, held, claim));
  MipResult stopped;
  stopped.status = Status::TimeLimit, stopped.has_solution = true, stopped.x = right, stopped.objective = 1.5;
  answer_held(p, quiet, held, &stopped);
  CHECK(stopped.objective == 1.5);
  CHECK(held.refused_objective == kInf);

  CHECK(!check(pre.crush(repairable), 0.5));  // the repaired point costs more than claimed
  CHECK_NEAR(held.refused_objective, 1.0, 1e-9);
  CHECK(check(pre.crush(right), 1.0));

  // The search does not have that point: an OPTIMAL above it is none (within its claim it stands), and a stopped search
  // with a worse one answers it.
  CHECK(held_beats_optimal(p, params, held, claim));
  answer_held(p, quiet, held, &stopped);
  CHECK_NEAR(stopped.objective, 1.0, 1e-9);
  CHECK(stopped.x == held.x);
  CHECK(!held_beats_optimal(p, params, held, stopped));  // not OPTIMAL
  claim.objective = claim.bound = 1.0;
  CHECK(!held_beats_optimal(p, params, held, claim));

  // LPs that an interrupt cuts short give no verdict: the point is refused now, and asked for again it is taken. With a
  // point to answer with they are not begun.
  {
    KeptPoint later;
    const auto fresh = asks(incumbent_check(p, pre, params, timer, {}, &later));
    const std::atomic<bool> stop{true};
    {
      const InterruptScope interrupt(&stop);
      CHECK(!fresh(pre.crush(repairable), 1.0));
      CHECK(later.x.empty());
      CHECK(fresh(pre.crush(right), 1.0));  // holds as it is: no LP
      CHECK(!later.x.empty());
      CHECK(!fresh(pre.crush(repairable), 1.0));
    }
    CHECK(fresh(pre.crush(repairable), 1.0));
  }

  // p itself a presolved problem: the point goes to the check of the problem before the first presolve, in p's columns.
  std::vector<double> seen;
  double seen_obj = 0.0;
  const auto outer = [&](const std::vector<double>& x, double obj, std::vector<double>*) {
    seen = x, seen_obj = obj;
    return obj > 2.0;
  };
  const auto nested = asks(incumbent_check(p, pre, params, timer, outer, nullptr));
  CHECK(!nested(pre.crush(right), 1.0));
  CHECK(nested(pre.crush(right), 3.0));
  CHECK(seen_obj == 3.0);
  REQUIRE(seen.size() == right.size());
  for (size_t j = 0; j < seen.size(); ++j) CHECK_NEAR(seen[j], right[j], 1e-9);

  // A stopped search that ends with the wrong point, or with none: the kept point is the answer. Not where a verdict
  // stands, and not with the switch off (no kept point).
  auto ended = [&](Status status, bool solution) {
    MipResult mr;
    mr.status = status;
    mr.has_solution = solution;
    if (solution) mr.x = pre.crush(wrong), mr.objective = 0.0;
    mr.bound = 0.0;
    return mr;
  };
  MipResult mr = ended(Status::TimeLimit, true);
  CHECK(postsolve_result(p, pre, params, timer, quiet, &mr, nullptr, &held));
  CHECK(mr.x == held.x);
  CHECK_NEAR(mr.objective, 1.0, 1e-9);
  mr = ended(Status::TimeLimit, true);
  CHECK(!postsolve_result(p, pre, params, timer, quiet, &mr));
  mr = ended(Status::Optimal, true);  // its claim is worth less than the kept point: solved again
  CHECK(!postsolve_result(p, pre, params, timer, quiet, &mr, nullptr, &held));
  mr = ended(Status::TimeLimit, false);
  answer_held(p, quiet, held, &mr);
  CHECK(mr.has_solution && mr.x == held.x && mr.status == Status::TimeLimit);
  mr = ended(Status::Infeasible, false);
  answer_held(p, quiet, held, &mr);
  CHECK(!mr.has_solution);
}

// MILP_INC_ORIG_TAKE (T-1097; on by default): the check's repair LP finds a better point than the one asked for, and
// the search takes it as its incumbent.

namespace {

// sparsify_row_model with costs on x1 .. x5, presolved as in inc_orig_check_reads_the_problem_before_presolve. z costs -1:
// at a cost of 1 the search moves the start to z = 0, where no point of p is, before it asks for it.
struct RepairedModel {
  MipProblem p;
  Presolver pre;
  std::vector<double> start;  // in the presolved problem: it holds it, misses p by 1e-4, and with z = 1 is repairable

  explicit RepairedModel(const std::vector<double>& x_costs) {
    Model m = sparsify_row_model();
    const std::vector<double> at = {200.0, 200.0, 200.0, 50.0, 350.0};
    std::vector<double> x(m.obj.size(), 0.0);
    for (size_t j = 0; j < x.size(); ++j) {
      const std::string& name = m.col_names[j];
      const size_t k = static_cast<size_t>(name[name.size() - 1] - '1');
      if (name[0] == 'x') m.obj[j] = x_costs[k], x[j] = at[k];
      if (name == "z") m.obj[j] = -1.0;
      if (name == "y1" || name == "z") x[j] = 1.0;
    }
    REQUIRE(MipProblem::from_model(m, &p));
    PresolveOptions o;
    o.bound_tightening = o.coef_tightening = o.parallel_rows = o.parallel_cols = o.dominated_cols = false;
    o.dual_fixing = o.dual_aggregation = o.aggregation = o.substitution = o.probing = false;
    REQUIRE(pre.run(p, o, Logger(0)) == PresolveStatus::Reduced);
    REQUIRE(pre.stats().sparsify_scaled == 1);
    start = pre.crush(x);
    REQUIRE(pre.reduced().max_violation(start) <= 1e-6);
    CHECK_NEAR(p.max_violation(x), 1e-4, 1e-9);
  }
};

}  // namespace

// The check's side: which point it offers, and when it offers none.
TEST(inc_orig_take_check_offers_the_repaired_point) {
  const RepairedModel r({0.01, 0.02, 0.01, 0.03, 0.02});
  const MipProblem& p = r.p;
  const MipProblem& q = r.pre.reduced();
  const Timer timer;
  const SolverParams params = test_params(1, false, 60.0);
  const double asked = q.objective(r.start);
  const std::vector<double> junk = {1.0, 2.0};
  std::vector<double> better = junk;
  {
    const milp_test::ScopedEnv off("MILP_INC_ORIG_TAKE", "0");
    CHECK(!inc_orig_take());
    KeptPoint held;
    const auto check = incumbent_check(p, r.pre, params, timer, {}, &held);
    for (int again = 0; again < 2; ++again) {
      better = junk;
      CHECK(check(r.start, asked, &better));
      CHECK(better.empty());
    }
    CHECK(held.objective < asked - 0.1);  // the LP's point was better all the same
  }
  const milp_test::ScopedEnv on("MILP_INC_ORIG_TAKE", nullptr);  // the default
  CHECK(inc_orig_take());
  KeptPoint held;
  const auto check = incumbent_check(p, r.pre, params, timer, {}, &held);
  CHECK(check(r.start, asked, nullptr));  // a caller that wants no point
  std::vector<double> first;
  for (int again = 0; again < 2; ++again) {  // from the kept answer
    better = junk;
    CHECK(check(r.start, asked, &better));
    REQUIRE(static_cast<Index>(better.size()) == q.num_cols());
    CHECK(q.max_violation(better) <= 1e-6);
    const std::vector<double> x = r.pre.postsolve(better);
    CHECK(p.max_violation(x) <= 1e-6);
    CHECK_NEAR(p.objective(x), q.objective(better), 1e-9);
    CHECK(q.objective(better) < asked - 0.1);
    CHECK_NEAR(p.objective(x), held.objective, 1e-9);
    if (again == 0) first = better;
  }
  CHECK(better == first);

  // The offered point is asked for in its turn: it holds as it is, and there is nothing better.
  better = junk;
  CHECK(check(first, q.objective(first), &better));
  CHECK(better.empty());
  // Asked for at the objective that the LP reaches: a yes, but no better point.
  better = junk;
  CHECK(check(r.start, held.objective, &better));
  CHECK(better.empty());
  // Refused: at an objective below the LP's, and with z = 0, where no point of p is.
  better = junk;
  CHECK(!check(r.start, held.objective - 0.1, &better));
  CHECK(better.empty());
  std::vector<double> wrong = r.start;
  for (Index j = 0; j < q.num_cols(); ++j) {
    if (q.is_int[j]) wrong[static_cast<size_t>(j)] = 0.0;
  }
  better = junk;
  CHECK(!check(wrong, asked, &better));
  CHECK(better.empty());

  // p itself a presolved problem: its caller's better point would be in other columns, and is not asked for.
  bool null = false;
  const auto nested = incumbent_check(p, r.pre, params, timer,
                                      [&](const std::vector<double>&, double, std::vector<double>* b) {
                                        null = b == nullptr;
                                        return true;
                                      }, nullptr);
  better = junk;
  CHECK(nested(r.start, asked, &better));
  CHECK(better.empty() && null);
}

// The search's side, with a check of the test's own: which offered points replace the one asked for.
// min x + 2 y + 3 z  s.t.  x + y + z = 10, integers in [0, 10], z >= 1: optimum 12. The start costs 30.
TEST(inc_orig_take_search_takes_what_holds_and_is_better) {
  MipProblem p;
  {
    ModelBuilder b;
    const Index x = b.add_col("x", 1, 0, 10, VarType::Integer);
    const Index y = b.add_col("y", 2, 0, 10, VarType::Integer);
    const Index z = b.add_col("z", 3, 1, 10, VarType::Integer);
    const Index r = b.add_row("r", 10, 10);
    for (const Index j : {x, y, z}) b.add_coef(r, j, 1);
    REQUIRE(MipProblem::from_model(b.build(), &p));
  }
  struct Case {
    const char* name;
    std::vector<double> offer;
    bool yes;
    double first;  // the first incumbent's objective
  };
  const std::vector<Case> cases = {
      {"better", {5, 4, 1}, true, 16.0},       {"none", {}, true, 30.0},
      {"other columns", {9, 1}, true, 30.0},   {"misses the row", {5, 4, 0.99}, true, 30.0},
      {"fractional", {5.5, 3.5, 1}, true, 30.0}, {"no better", {0, 0, 10}, true, 30.0},
      {"refused", {5, 4, 1}, false, 12.0},
  };
  const Logger quiet(0);
  for (const Case& c : cases) {
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        SearchOptions opts;
        opts.check_resident = opts.feasibility_jump = false;
        opts.start = {0, 0, 10};
        opts.incumbent_check = [&](const std::vector<double>& x, double, std::vector<double>* better) {
          const bool start = x[2] > 9.5;
          if (better && start) *better = c.offer;
          return c.yes || !start;
        };
        std::vector<double> trace;
        opts.on_trace = [&](double obj, const char*, double) { trace.push_back(obj); };
        const Timer timer;
        const MipResult a = branch_and_bound(p, test_params(threads, det != 0, 60.0), quiet, timer, opts);
        bool ok = CHECK(a.status == Status::Optimal) && CHECK(a.has_solution) && CHECK_NEAR(a.objective, 12.0, 1e-9);
        ok = CHECK(!trace.empty()) && CHECK_NEAR(trace.front(), c.first, 1e-9) && ok;
        if (!ok) {
          std::printf("  %s, %d threads, deterministic %d: %s %.10g, first incumbent %.10g\n", c.name, threads, det,
                      to_string(a.status), a.objective, trace.empty() ? 0.0 : trace.front());
        }
      }
    }
  }
}

// The points a tree finds, deterministic and not: knapsacks without heuristics and cuts, and a check that offers the
// optimum for every point above it but the first, which is the root's. The second makes the optimum the incumbent. A
// deterministic worker takes it itself, before the round's merge: the point it found is not asked for again there.
TEST(inc_orig_take_in_the_tree) {
  const Logger quiet(0);
  std::mt19937 rng(10971);
  int offers[2] = {0, 0};  // opportunistic, deterministic
  for (int k = 0; k < 10; ++k) {
    const MipProblem p = tree_knapsack(rng);
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        const SolverParams params = test_params(threads, det != 0, 60.0);
        SearchOptions opts;
        opts.check_resident = opts.feasibility_jump = opts.root_heuristics = opts.root_cuts = false;
        opts.sub_mip_heuristics = false;
        const Timer timer;
        const MipResult plain = branch_and_bound(p, params, quiet, timer, opts);
        REQUIRE(plain.status == Status::Optimal && plain.has_solution);
        std::mutex mu;
        std::vector<double> first;
        std::map<std::vector<double>, int> asked;  // the later points above the optimum
        opts.incumbent_check = [&](const std::vector<double>& x, double obj, std::vector<double>* better) {
          if (obj > plain.objective + 1e-6) {
            const std::lock_guard<std::mutex> lk(mu);
            if (first.empty()) first = x;
            if (x != first) ++asked[x];
            if (x != first && better) *better = plain.x;
          }
          return true;
        };
        std::vector<double> trace;
        opts.on_trace = [&](double obj, const char*, double) { trace.push_back(obj); };
        const MipResult a = branch_and_bound(p, params, quiet, timer, opts);
        bool ok = CHECK(a.status == Status::Optimal && a.has_solution) && CHECK_NEAR(a.objective, plain.objective, 1e-6);
        ok = CHECK(trace.size() <= 2) && ok;
        for (const auto& [x, times] : asked) ok = CHECK(times == 1) && ok;
        offers[det] += static_cast<int>(asked.size());
        if (!ok) {
          std::printf("  knapsack %d, %d threads, deterministic %d: %s %.10g for %.10g, %zu incumbents, ", k, threads, det,
                      to_string(a.status), a.objective, plain.objective, trace.size());
          std::printf("%zu points asked for\n", asked.size());
        }
      }
    }
  }
  if (!(CHECK(offers[0] >= 5) && CHECK(offers[1] >= 5))) std::printf("  %d and %d offers\n", offers[0], offers[1]);
}

// Every point that the search takes from the check holds the model before presolve within 1e-6, at the objective that the
// search has for it; random costs. The whole solve gives the same optimum with the switch and without it.
TEST(inc_orig_take_points_hold_the_model) {
  const milp_test::ScopedEnv steps("MILP_PRESOLVE_OFF", kStepsOff);
  const milp_test::ScopedEnv env("MILP_INC_ORIG", "1");
  const Logger quiet(0);
  std::mt19937 rng(1097);
  for (int k = 0; k < (milp_test::kSanitized ? 4 : 20); ++k) {
    std::vector<double> costs(5);
    for (double& c : costs) c = 0.001 * static_cast<double>(rng() % 50);
    costs[4] += 0.05;  // the start has more of x5 than it needs
    const int threads = 1 + k % 2;
    const bool det = k % 4 >= 2;
    const milp_test::ScopedEnv take("MILP_INC_ORIG_TAKE", nullptr);  // the default
    const RepairedModel r(costs);
    const MipProblem& q = r.pre.reduced();
    const SolverParams params = test_params(threads, det, 60.0);
    const Timer timer;
    KeptPoint held;
    const auto check = incumbent_check(r.p, r.pre, params, timer, {}, &held);
    std::mutex mu;
    std::vector<double> offered, trace;  // objectives
    bool hold = true;
    SearchOptions opts;
    opts.check_resident = opts.feasibility_jump = false;
    opts.start = r.start;
    opts.incumbent_check = [&](const std::vector<double>& x, double obj, std::vector<double>* better) {
      const bool yes = check(x, obj, better);
      if (yes && better && !better->empty()) {
        const std::vector<double> full = r.pre.postsolve(*better);
        const std::lock_guard<std::mutex> lk(mu);
        offered.push_back(q.objective(*better));
        hold = hold && r.p.max_violation(full) <= 1e-6 && offered.back() < obj &&
               std::abs(r.p.objective(full) - offered.back()) <= 1e-9;
      }
      return yes;
    };
    opts.on_trace = [&](double obj, const char*, double) { trace.push_back(obj); };
    const MipResult a = branch_and_bound(q, params, quiet, timer, opts);
    bool ok = CHECK(a.status == Status::Optimal && a.has_solution) && CHECK(hold) && CHECK(!offered.empty()) &&
              CHECK(!trace.empty()) && CHECK_NEAR(trace.front(), offered.front(), 1e-9);

    Model m = sparsify_row_model();
    for (size_t j = 0; j < m.obj.size(); ++j) {
      if (m.col_names[j][0] == 'x') m.obj[j] = costs[static_cast<size_t>(m.col_names[j][1] - '1')];
    }
    const SolveResult with = solve(m, params);
    SolveResult without;
    {
      const milp_test::ScopedEnv off("MILP_INC_ORIG_TAKE", "0");
      without = solve(m, params);
    }
    ok = CHECK(with.status == Status::Optimal && without.status == Status::Optimal) &&
         CHECK_NEAR(with.objective, without.objective, 1e-6 + 1e-4 * std::abs(without.objective)) &&
         CHECK(m.violation(with.x).max() <= 1e-6) && ok;
    if (!ok) {
      std::printf("  costs %d, %d threads, deterministic %d: search %s %.10g, %zu offered; solve %s %.10g, without %.10g\n",
                  k, threads, det ? 1 : 0, to_string(a.status), a.objective, offered.size(), to_string(with.status),
                  with.objective, without.objective);
    }
  }
}

// MILP_ORIG_LP_WORK (T-1372; on since T-1422): the LPs of the check, and those after the search, obey the solve's work limit.

// The thread's work limit beside its work stop (core/work.hpp).
TEST(orig_lp_work_limit_scopes) {
  const long long t0 = work::now();
  CHECK(work::limit_left() == -1 && !work::limit_reached());
  {
    const work::LimitScope none(-1);
    const work::LimitGrace no_limit(50);
    CHECK(work::limit_left() == -1);
  }
  {
    const work::LimitScope outer(t0 + 100);
    CHECK(work::limit_left() == 100 && work::stop_left() == -1);
    {
      const work::LimitScope later(t0 + 200);  // the earlier one is kept
      CHECK(work::limit_left() == 100);
      const work::LimitScope sooner(t0 + 40);
      CHECK(work::limit_left() == 40);
      long long spent = 0;
      {
        const work::Collect task(&spent);
        CHECK(work::limit_left() == -1);
        work::add(30);
      }
      CHECK(work::limit_left() == 40 && spent == 30);
      work::add(spent);
      CHECK(work::limit_left() == 10 && !work::limit_reached());
      {
        const work::LimitGrace enough(10), nothing(0);
        CHECK(work::limit_left() == 10);
        const work::LimitGrace more(25);
        CHECK(work::limit_left() == 25);
      }
      work::add(15);
      CHECK(work::limit_left() == 0 && work::limit_reached() && !work::stop_reached());
      const work::LimitGrace after(7);
      CHECK(work::limit_left() == 7);
    }
    CHECK(work::limit_left() == 55);
  }
  CHECK(work::limit_left() == -1);
}

// The check under every limit up to the work of its LPs. The point needs the first LP only (over the presolved problem)
// or, asked for at less than it costs, is refused; `wrong` is refused after all three. Below that work there is no
// verdict: the point is not taken, nothing is kept of it, and the LPs stop at the limit. Asked for again without a limit
// it has the answer and the count of a first call.
TEST(orig_lp_work_check_stops_at_the_limit) {
  const RepairedModel r({0.01, 0.02, 0.01, 0.03, 0.02});
  const MipProblem& p = r.p;
  const MipProblem& q = r.pre.reduced();
  const Timer timer;
  const SolverParams params = test_params(1, true, 60.0);
  std::vector<double> wrong = r.pre.postsolve(r.start);
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) wrong[static_cast<size_t>(j)] = 0.0;
  }
  wrong = r.pre.crush(wrong);
  struct Case {
    const char* name;
    std::vector<double> x;
    bool holds;
  };
  for (const Case& c : {Case{"repaired", r.start, true}, Case{"refused", wrong, false}}) {
    const double asked = q.objective(c.x);
    // One call under a limit of `left` units (-1: none): the answer, its work and the point kept.
    const auto call = [&](const SearchOptions::IncumbentCheck& check, long long left, long long* spent) {
      const long long before = work::now();
      const work::LimitScope limit(left >= 0 ? before + left : -1);
      const bool yes = check(c.x, asked, nullptr);
      *spent = work::now() - before;
      return yes;
    };
    long long full = 0;
    KeptPoint base;
    CHECK(call(incumbent_check(p, r.pre, params, timer, {}, &base), -1, &full) == c.holds);
    REQUIRE(full > 20);
    const long long stopped0 = orig_lp_stopped();
    bool ok = true;
    const long long step = std::max(1LL, full / 50);
    for (long long left = 0; left <= full + step; left += step) {
      KeptPoint held;
      const auto check = incumbent_check(p, r.pre, params, timer, {}, &held);
      long long spent = 0, again = 0;
      const bool yes = call(check, left, &spent);
      if (left > full) {
        ok = CHECK(yes == c.holds && spent == full && held.x == base.x) && ok;
      } else if (left < full) {
        ok = CHECK(!yes || left + 200 >= full) && CHECK(spent <= full) && CHECK(yes || held.x.empty()) && ok;
      }
      if (left == 0) ok = CHECK(spent == 0) && ok;  // no LP is begun
      if (!yes) ok = CHECK(held.refused_objective == kInf) && ok;
      ok = CHECK(call(check, -1, &again) == c.holds) && CHECK(again == full) && CHECK(held.x == base.x) && ok;
      // The kept answer, with less left than its LPs took, is none either.
      ok = CHECK(!call(check, full / 2, &again)) && CHECK(again < full) && ok;
      if (!ok) {
        std::printf("  %s, %lld of %lld units left: %d, %lld used\n", c.name, left, full, yes ? 1 : 0, spent);
        break;
      }
    }
    CHECK(orig_lp_stopped() > stopped0);
  }
}

// The steps after the search with the limit reached. A point that the check held is the answer without an LP; where there
// is none the LPs have their grace, and without it there is no answer. An OPTIMAL does not outlive an LP that was stopped.
TEST(orig_lp_work_steps_after_the_search) {
  const RepairedModel r({0.01, 0.02, 0.01, 0.03, 0.02});
  const MipProblem& p = r.p;
  const MipProblem& q = r.pre.reduced();
  const Logger quiet(0);
  const Timer timer;
  SolverParams params = test_params(1, true, 60.0);
  CHECK(orig_lp_grace(params) == 1000000000LL);
  params.work_limit = 3e11;
  CHECK(orig_lp_grace(params) == 3000000000LL);
  params.work_limit = 4e18;
  CHECK(orig_lp_grace(params) == 10000000000LL);
  KeptPoint held, none;
  REQUIRE(incumbent_check(p, r.pre, params, timer, {}, &held)(r.start, q.objective(r.start), nullptr));
  REQUIRE(p.max_violation(held.x) <= 1e-6);
  const auto ended = [&](Status status, std::vector<double> x, double claimed) {
    MipResult mr;
    mr.status = status, mr.has_solution = true;
    mr.x = std::move(x), mr.objective = mr.bound = claimed;
    return mr;
  };
  for (const bool grace : {true, false}) {
    const milp_test::ScopedEnv env("MILP_ORIG_LP_GRACE", grace ? nullptr : "1");
    const work::LimitScope limit(work::now());
    MipResult mr = ended(Status::IterationLimit, r.start, q.objective(r.start));
    const long long before = work::now();
    CHECK(postsolve_result(p, r.pre, params, timer, quiet, &mr, nullptr, &held));
    CHECK(mr.x == held.x && mr.status == Status::IterationLimit && work::now() == before);
    mr = ended(Status::IterationLimit, r.start, q.objective(r.start));
    CHECK(postsolve_result(p, r.pre, params, timer, quiet, &mr, nullptr, &none) == grace);
    CHECK(mr.has_solution == grace && mr.status == Status::IterationLimit);
    if (grace) CHECK(p.max_violation(mr.x) <= 1e-6);
  }

  // A point of p whose objective comes out 0.1 above the search's: re-optimized, it is still above. OPTIMAL as before,
  // the limit where the LP was stopped, with the point, and a bound that is not above it.
  const std::vector<double> right = r.pre.crush(held.x);
  for (const long long left : {-1LL, 0LL}) {
    const milp_test::ScopedEnv env("MILP_ORIG_LP_GRACE", "1");
    const work::LimitScope limit(left >= 0 ? work::now() + left : -1);
    MipResult mr = ended(Status::Optimal, right, held.objective - 0.1);
    CHECK(postsolve_result(p, r.pre, params, timer, quiet, &mr, nullptr, &held));
    CHECK(mr.has_solution && p.max_violation(mr.x) <= 1e-6 && mr.bound <= mr.objective);
    CHECK_NEAR(mr.bound, held.objective - 0.1, 1e-12);
    CHECK(mr.status == (left < 0 ? Status::Optimal : Status::IterationLimit));
  }

  // A refused point that p does not hold leaves an OPTIMAL alone, but only once the LPs have said so.
  std::vector<double> wrong = r.pre.postsolve(r.start);
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) wrong[static_cast<size_t>(j)] = 0.0;
  }
  MipResult mr = ended(Status::Optimal, right, held.objective);
  mr.refused_x = r.pre.crush(wrong), mr.refused_objective = held.objective - 1.0;
  CHECK(!refused_point_holds(p, r.pre, params, timer, quiet, mr));
  {
    const work::LimitScope limit(work::now());
    CHECK(!refused_point_holds(p, r.pre, params, timer, quiet, mr));  // within the grace
    const milp_test::ScopedEnv env("MILP_ORIG_LP_GRACE", "1");
    CHECK(refused_point_holds(p, r.pre, params, timer, quiet, mr));
  }

  // refused_check keeps no answer of an LP that was stopped.
  const auto check = refused_check(p, r.pre, timer, params.time_limit, {});
  const std::vector<double> x = r.start;
  {
    const work::LimitScope limit(work::now() + 1);
    CHECK(check(x) == kInf);
  }
  CHECK(check(x) < kInf);
}

// Whole solves of the model whose false incumbent the check refuses, at 61 work limits up to beyond what the solve needs
// and 41 close to the first one that falls inside an LP of a check. The switch off is the measure: with it on the solve is
// the same (always where it ends before its limit) or ends ITERATION_LIMIT, with a valid bound, no more work and only a
// point that the model holds, and not without one where the switch off has one. The same includes a NUMERIC: a point
// refused by LPs that ended, and nothing left for the re-solve without presolve. The optimum is 1; the point that the
// model does not hold is at 0.
TEST(orig_lp_work_solve_ends_at_the_limit) {
  const milp_test::ScopedEnv steps("MILP_PRESOLVE_OFF", kStepsOff);
  const Model m = sparsify_row_model();
  CHECK(orig_lp_work());  // the default
  for (int threads = 1; threads <= 2; ++threads) {
    SolverParams params = test_params(threads, true, 60.0);
    const auto run = [&](bool on) {
      const milp_test::ScopedEnv env("MILP_ORIG_LP_WORK", on ? nullptr : "0");
      return solve(m, params);
    };
    const auto same = [](const SolveResult& a, const SolveResult& b) {
      return a.status == b.status && a.has_solution == b.has_solution && a.x == b.x && a.bound == b.bound &&
             (!a.has_solution || a.objective == b.objective) && a.stats.nodes == b.stats.nodes &&
             a.stats.work == b.stats.work;
    };
    const SolveResult whole = run(false);
    REQUIRE(whole.status == Status::Optimal && whole.stats.work > 0);
    CHECK(same(run(true), whole));
    std::vector<double> limits;
    for (int k = 0; k <= 60; ++k) limits.push_back(std::floor(static_cast<double>(whole.stats.work) * k / 50.0));
    // The LPs are short beside the solve (some 10,000 units of 6 million, half way), so the 61 may all miss them: the
    // first of 400 limits about the middle that stops one.
    const long long begun = orig_lp_stopped();
    for (int k = 1; k <= 400 && orig_lp_stopped() == begun; ++k) {
      params.work_limit = std::floor(static_cast<double>(whole.stats.work) * (0.49 + 0.02 * k / 400.0));
      run(true);
    }
    for (int i = -20; i <= 20 && orig_lp_stopped() > begun; ++i) {
      limits.push_back(params.work_limit + std::floor(static_cast<double>(whole.stats.work) * i / 25000.0));
    }
    int cut = 0;  // limits at which an LP was stopped
    for (const double limit : limits) {
      params.work_limit = limit;
      const long long stopped0 = orig_lp_stopped();
      const SolveResult off = run(false);
      CHECK(orig_lp_stopped() == stopped0);
      const SolveResult on = run(true);
      cut += orig_lp_stopped() > stopped0 ? 1 : 0;
      bool ok = CHECK(on.status == Status::IterationLimit || same(on, off)) && CHECK(on.bound <= 1.0 + 1e-6) &&
                CHECK(on.stats.work <= off.stats.work) && CHECK(on.has_solution || !off.has_solution);
      if (on.has_solution) ok = CHECK(m.violation(on.x).max() <= 1e-6) && CHECK(on.objective >= 1.0 - 1e-6) && ok;
      if (on.status == Status::Optimal) ok = CHECK_NEAR(on.objective, 1.0, 1e-4) && ok;
      if (static_cast<double>(off.stats.work) < params.work_limit) ok = CHECK(same(on, off)) && ok;
      ok = CHECK(same(run(true), on)) && ok;  // deterministic
      if (!ok) {
        std::printf("  %d threads, limit %.0f of %lld: off %s, solution %d, bound %.10g, %lld nodes, work %lld; on %s, "
                    "solution %d, %.10g, bound %.10g, %lld nodes, work %lld\n", threads, params.work_limit,
                    whole.stats.work, to_string(off.status), off.has_solution ? 1 : 0, off.bound, off.stats.nodes,
                    off.stats.work, to_string(on.status), on.has_solution ? 1 : 0, on.objective, on.bound,
                    on.stats.nodes, on.stats.work);
      }
    }
    if (!CHECK(cut >= 5)) std::printf("  %d threads: an LP stopped at %d limits\n", threads, cut);
  }
}

// The checks made in a tree, by a stub that costs 20 units for each one of the whole search without it, under a limit
// that leaves room for two: every check sees the solve's limit (one thread, and a deterministic round's tasks); one that
// does not fit is not taken, and the search ends at the limit, neither OPTIMAL nor NUMERIC, with a valid bound and with
// a point that was accepted, if any was.
TEST(orig_lp_work_limit_in_the_tree) {
  const Logger quiet(0);
  std::mt19937 rng(10971);
  const std::pair<int, bool> modes[] = {{1, false}, {1, true}, {2, true}};
  int stopped[3] = {0, 0, 0};
  for (int k = 0; k < 6; ++k) {
    const MipProblem p = tree_knapsack(rng);
    for (int mode = 0; mode < 3; ++mode) {
      const auto [threads, det] = modes[mode];
      const SolverParams params = test_params(threads, det, 60.0);
      SearchOptions opts;
      opts.check_resident = opts.feasibility_jump = opts.root_heuristics = opts.root_cuts = false;
      opts.sub_mip_heuristics = false;
      const Timer timer;
      long long before = work::now();
      const MipResult plain = branch_and_bound(p, params, quiet, timer, opts);
      REQUIRE(plain.status == Status::Optimal && plain.has_solution);
      const long long each = 20 * (work::now() - before);
      std::mutex mu;
      int asked = 0, unlimited = 0, cut = 0;
      std::vector<std::vector<double>> accepted;
      opts.incumbent_check = [&](const std::vector<double>& x, double, std::vector<double>*) {
        const long long left = work::limit_left();
        const bool fits = left < 0 || left > each;
        work::add(fits ? each : left);
        const std::lock_guard<std::mutex> lk(mu);
        ++asked, unlimited += left < 0, cut += !fits;
        if (fits) accepted.push_back(x);
        return fits;
      };
      before = work::now();
      opts.work_stop = before + 2 * each + each / 2;
      MipResult a;
      {
        const work::LimitScope limit(opts.work_stop);
        a = branch_and_bound(p, params, quiet, timer, opts);
      }
      const long long spent = work::now() - before;
      bool ok = CHECK(asked > 0 && unlimited == 0) && CHECK(a.bound <= plain.objective + 1e-6);
      ok = CHECK(!cut || a.status == Status::IterationLimit) && ok;
      ok = CHECK(!a.has_solution || std::find(accepted.begin(), accepted.end(), a.x) != accepted.end()) && ok;
      // What a round began with holds for each of its tasks (postsolve.hpp).
      if (threads == 1) ok = CHECK(spent <= 3 * each) && ok;
      stopped[mode] += cut > 0;
      if (!ok) {
        std::printf("  knapsack %d, %d threads, deterministic %d: %s, bound %.10g for %.10g, %d asked, %d without a limit, "
                    "%d stopped, %lld units spent at %lld each\n", k, threads, det ? 1 : 0, to_string(a.status), a.bound,
                    plain.objective, asked, unlimited, cut, spent, each);
      }
    }
  }
  if (!CHECK(std::min({stopped[0], stopped[1], stopped[2]}) >= 2)) {
    std::printf("  searches with a stopped check: %d, %d, %d\n", stopped[0], stopped[1], stopped[2]);
  }
}
