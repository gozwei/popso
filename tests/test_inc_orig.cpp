// MILP_INC_ORIG (T-1021; off by default; solver/postsolve.hpp): the search of a presolved problem takes a new incumbent
// only if the problem before presolve holds it. The model is t1021_sparsify_row.lp: presolve's sparsify puts
// (r - 65 e) / 128 in r's place, whose tolerance of 1e-6 is 1.28e-4 in the model, and z = 0 (objective 0) misses the
// model by 1e-4; the optimum is z = 1. milo-v12-6-r2-40-1 loses its solution in the same way: the false incumbent
// replaces the true one, postsolve_result refuses it, and there is no time for the re-solve without presolve.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/interrupt.hpp"
#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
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
    const milp_test::ScopedEnv env("MILP_INC_ORIG", on ? "1" : nullptr);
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
  const auto check = incumbent_check(p, pre, params, timer, {}, &held);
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
    const auto fresh = incumbent_check(p, pre, params, timer, {}, &later);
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
  const auto nested = incumbent_check(p, pre, params, timer, [&](const std::vector<double>& x, double obj) {
    seen = x, seen_obj = obj;
    return obj > 2.0;
  }, nullptr);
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
