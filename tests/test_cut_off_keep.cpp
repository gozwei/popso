// MILP_CUT_OFF_KEEP (T-1338; on by default since T-1389): a cut loop whose last round left the LP infeasible keeps its
// rows also when the bound had not moved before. With a zero objective it never moves, and with the switch off the tree
// then starts from an LP without the rows that had proven the root infeasible.

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/once_switch.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/solver/solver.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// A complete graph on n nodes, a column from -1 to 1 for each edge, and for each node "my edges add up to 1". The sum
// of all rows says that twice the sum of the columns is n: with n odd there is no integer point, while every column at
// 1 / (n - 1) is a point of the LP. No objective, or the sum of all columns (n / 2 at every point of the LP).
Model complete_graph(int n, double cost = 0.0) {
  ModelBuilder b;
  std::vector<Index> row;
  for (int i = 0; i < n; ++i) row.push_back(b.add_row("v" + std::to_string(i), 1.0, 1.0));
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const Index c = b.add_col("e" + std::to_string(i) + "_" + std::to_string(j), cost, -1.0, 1.0, VarType::Integer);
      b.add_coef(row[i], c, 1.0);
      b.add_coef(row[j], c, 1.0);
    }
  }
  return b.build();
}

struct Solved {
  SolveResult r;
  CutOffKeepCounts d;
};

Solved solve_with(const Model& m, double keep) {
  const milp_test::ScopedSwitch set(OnceSwitch::CutOffKeep, keep);
  SolverParams p;
  p.verbosity = 0;
  p.threads = 2;
  p.deterministic = true;
  p.presolve = false;
  p.node_limit = 5000;
  const CutOffKeepCounts a = cut_off_keep_counts();
  Solved s;
  s.r = solve(m, p);
  const CutOffKeepCounts b = cut_off_keep_counts();
  s.d.loops = b.loops - a.loops, s.d.roots = b.roots - a.roots, s.d.kept = b.kept - a.kept;
  return s;
}

}  // namespace

TEST(cut_off_keep_is_the_default) {
  if (const char* set = std::getenv("MILP_CUT_OFF_KEEP"); set && *set) return;
  CHECK(once_switch_on(OnceSwitch::CutOffKeep));
}

TEST(cut_off_keep_zero_objective) {
  // At its default the proof by symmetry ends this model ahead of the root LP, where this switch has nothing to do.
  const milp_test::ScopedEnv proof("MILP_ORBIT_PROOF", "0");
  const Model m = complete_graph(7);
  const Solved off = solve_with(m, 0.0), on = solve_with(m, 1.0);
  std::printf("  7 nodes: off %lld nodes (%lld loops, %lld kept), on %lld nodes (%lld loops, %lld kept)\n",
              off.r.stats.nodes, off.d.loops, off.d.kept, on.r.stats.nodes, on.d.loops, on.d.kept);
  CHECK(off.r.status == Status::Infeasible);
  CHECK(on.r.status == Status::Infeasible);
  CHECK(off.d.roots >= 1);
  CHECK(off.d.kept == 0);
  CHECK(off.r.stats.nodes > 1);
  CHECK(on.d.roots >= 1);
  CHECK(on.d.kept >= 1);
  CHECK(on.r.stats.nodes == 1);
}

// With an even number of nodes there are solutions: nothing is lost with the switch on.
TEST(cut_off_keep_feasible) {
  for (const int n : {6, 8}) {
    for (const double cost : {0.0, 1.0}) {
      const Solved on = solve_with(complete_graph(n, cost), 1.0);
      CHECK(on.r.status == Status::Optimal);
      CHECK_NEAR(on.r.objective, cost * n / 2.0, 1e-6);
    }
  }
}
