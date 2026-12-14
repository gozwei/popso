// MILP_CONF_GLOBAL_EMPTY (T-0529, on by default since T-0530; 0 off): a learned conflict that the global bounds cannot
// meet ends the search.
//
// near_parallel 1430004 #10011 (T-0525): a strong-branching probe y4 <= 938 pruned at the incumbent -34.28844811 fixes
// y4 to [939, 940] globally; the proof 0.99999999999994382 y4 <= 938.96 learned next cannot hold under those bounds.
// Without the switch the failure only returned (no improving point left, but the nodes went on: 630k nodes in 10 s,
// TIME_LIMIT at the bound -38.87). With it the search ends: OPTIMAL at the incumbent with the bound closed, INFEASIBLE
// without an incumbent (a cutoff below the optimum), and a limit reached after it does not change that.
// The search without presolve (the CLI's own cases, with presolve and the log line: tests/cli/test_regressions.py).

#include <cmath>
#include <cstdio>
#include <string>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

constexpr double kOptimum = -34.28844811;

MipProblem near_parallel10011() {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0529_near_parallel10011.mps");
  MipProblem q;
  if (!MipProblem::from_model(m, &q)) std::fprintf(stderr, "  t0529_near_parallel10011.mps: no MipProblem\n");
  return q;
}

struct Mode {
  const char* name;
  int threads;
  bool det;
};
const Mode kModes[] = {{"t1", 1, false}, {"t4", 4, false}, {"d1", 1, true}, {"d4", 4, true}};

MipResult search(const MipProblem& q, const Mode& mode, const SearchOptions& opts0, long long node_limit = -1) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = mode.threads;
  p.deterministic = mode.det;
  p.time_limit = 30.0;
  p.mem_limit_mb = 2000;
  p.node_limit = node_limit;
  SearchOptions opts = opts0;
  opts.check_resident = false;
  Logger log(0);
  Timer timer;
  return branch_and_bound(q, p, log, timer, opts);
}

}  // namespace

// With an incumbent: OPTIMAL at it, and the bound at it too (not the last open node's), in every mode; with the
// switch at 1 and with nothing set (the default since T-0530).
TEST(conf_global_empty_optimal_with_the_bound_closed) {
  const MipProblem q = near_parallel10011();
  for (const char* value : {"1", static_cast<const char*>(nullptr)}) {
    milp_test::ScopedEnv env("MILP_CONF_GLOBAL_EMPTY", value);
    for (const Mode& mode : kModes) {
      const MipResult r = search(q, mode, SearchOptions());
      const bool ok = r.status == Status::Optimal && r.has_solution && std::abs(r.objective - kOptimum) <= 1e-6 &&
                      std::abs(r.bound - r.objective) <= 1e-9;
      if (!CHECK(ok)) {
        std::fprintf(stderr, "  %s, %s: %s, objective %.12g, bound %.12g, %lld nodes\n", mode.name,
                     value ? value : "unset", to_string(r.status), r.objective, r.bound, r.nodes);
      }
    }
  }
}

// Without an incumbent (only points below the optimum wanted: the cutoff -34.28844812 below the optimum's
// -34.2884481119): INFEASIBLE, the bound infinite.
TEST(conf_global_empty_infeasible_without_an_incumbent) {
  const MipProblem q = near_parallel10011();
  milp_test::ScopedEnv env("MILP_CONF_GLOBAL_EMPTY", "1");
  SearchOptions opts;
  opts.cutoff = -34.28844812;
  for (const Mode& mode : kModes) {
    const MipResult r = search(q, mode, opts);
    if (!CHECK(r.status == Status::Infeasible && !r.has_solution && r.bound == kInf)) {
      std::fprintf(stderr, "  %s: %s, bound %.12g, %lld nodes\n", mode.name, to_string(r.status), r.bound, r.nodes);
    }
  }
}

// A limit reached after the event: the answer stays. One thread (opportunistic and deterministic), node limit 1: the
// conflict comes at node 1 (the root's first child; in deterministic mode a round's conflicts are published before
// its limits are tested), then the limit. Off: NODE_LIMIT at the root's bound; on: OPTIMAL with the bound closed.
// (A limit before the event, with the event still coming, keeps its status; on a thread finishing its node after
// another one stopped the search: opportunistic threads only, not reproducible here.)
TEST(conf_global_empty_then_a_node_limit) {
  const MipProblem q = near_parallel10011();
  for (const Mode& mode : kModes) {
    if (mode.threads != 1) continue;
    {
      milp_test::ScopedEnv env("MILP_CONF_GLOBAL_EMPTY", "0");
      const MipResult r = search(q, mode, SearchOptions(), 1);
      if (!CHECK(r.status == Status::NodeLimit && r.bound < kOptimum - 1.0)) {
        std::fprintf(stderr, "  %s, off: %s, bound %.12g, %lld nodes\n", mode.name, to_string(r.status), r.bound,
                     r.nodes);
      }
    }
    milp_test::ScopedEnv env("MILP_CONF_GLOBAL_EMPTY", "1");
    const MipResult r = search(q, mode, SearchOptions(), 1);
    const bool ok = r.status == Status::Optimal && std::abs(r.objective - kOptimum) <= 1e-6 &&
                    std::abs(r.bound - r.objective) <= 1e-9;
    if (!CHECK(ok)) {
      std::fprintf(stderr, "  %s, on: %s, objective %.12g, bound %.12g, %lld nodes\n", mode.name, to_string(r.status),
                   r.objective, r.bound, r.nodes);
    }
  }
}

// Off (=0; the default until T-0530): the nodes go on as before, here to the node limit.
TEST(conf_global_empty_off_goes_on) {
  const MipProblem q = near_parallel10011();
  milp_test::ScopedEnv env("MILP_CONF_GLOBAL_EMPTY", "0");
  for (const Mode& mode : kModes) {
    const MipResult r = search(q, mode, SearchOptions(), 3000);
    if (!CHECK(r.status == Status::NodeLimit)) {
      std::fprintf(stderr, "  %s: %s, %lld nodes\n", mode.name, to_string(r.status), r.nodes);
    }
  }
}
