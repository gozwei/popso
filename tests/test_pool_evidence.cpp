// Prune evidence for the node cut pool (Search::pool_evidence): the iteration budget of the base LP
// solves (pool_evidence_limit) and what a solve says (pool_evidence_outcome), with MILP_POOL_EV_STRICT
// (T-0026: the base LPs within their 5% iteration share, each solve limited to what is left of it).

#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct RandomLp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
};

// Bounded random LP (all columns boxed, so never unbounded; the zero point is feasible).
RandomLp random_lp(std::mt19937& rng, Index m, Index n) {
  RandomLp lp;
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j)
    for (Index i = 0; i < m; ++i)
      if (rng() % 100 < 30) J.push_back(j), I.push_back(i), V.push_back(static_cast<int>(rng() % 21) - 10);
  lp.A = SparseMatrix::from_triplets(n, m, J, I, V);
  for (Index j = 0; j < n; ++j) {
    lp.c.push_back(static_cast<int>(rng() % 21) - 10);
    lp.cl.push_back(-static_cast<double>(1 + rng() % 5));
    lp.cu.push_back(static_cast<double>(1 + rng() % 5));
  }
  for (Index i = 0; i < m; ++i) {
    lp.rl.push_back(-static_cast<double>(1 + rng() % 30));
    lp.ru.push_back(static_cast<double>(1 + rng() % 30));
  }
  return lp;
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) setenv(name, value, 1);
  else unsetenv(name);
#endif
}

// Multi-dimensional knapsack (maximize), as in test_deterministic.
Model random_mkp(std::mt19937& rng, int n, int m) {
  ModelBuilder b;
  b.model().sense = ObjSense::Maximize;
  auto w = [](std::mt19937& g) { return 10 + static_cast<int>(g() % 51); };
  auto noise = [](std::mt19937& g) { return static_cast<int>(g() % 11); };
  std::vector<std::vector<int>> a(m, std::vector<int>(n));
  std::vector<double> sum(m, 0.0);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) sum[i] += a[i][j] = w(rng);
  }
  for (int j = 0; j < n; ++j) {
    double v = noise(rng);
    for (int i = 0; i < m; ++i) v += a[i][j] / static_cast<double>(m);
    b.add_col("x" + std::to_string(j), std::round(v), 0.0, 1.0, VarType::Binary);
  }
  for (int i = 0; i < m; ++i) {
    const Index row = b.add_row("c" + std::to_string(i), -kInf, std::floor(0.5 * sum[i]));
    for (int j = 0; j < n; ++j) b.add_coef(row, j, a[i][j]);
  }
  return b.build();
}

}  // namespace

// The budget: the default rule (5% of the node LP iterations plus 5000, checked before the solve, no
// limit on the solve itself) is unchanged; strict: plus 200, the solve limited to the rest, at least 100.
TEST(pool_evidence_budget) {
  // Default: exactly the old test base_iters > 0.05 node_iters + 5000.
  CHECK_EQ(pool_evidence_limit(0, 0, false), -1);
  CHECK_EQ(pool_evidence_limit(5000, 0, false), -1);
  CHECK_EQ(pool_evidence_limit(5001, 0, false), -2);
  CHECK_EQ(pool_evidence_limit(10000, 100000, false), -1);
  CHECK_EQ(pool_evidence_limit(10001, 100000, false), -2);
  // Strict: the floor is 200, the limit what is left (at least 100).
  CHECK_EQ(pool_evidence_limit(0, 0, true), 200);
  CHECK_EQ(pool_evidence_limit(0, 100000, true), 5200);
  CHECK_EQ(pool_evidence_limit(5000, 100000, true), 200);
  CHECK_EQ(pool_evidence_limit(5150, 100000, true), 100);
  CHECK_EQ(pool_evidence_limit(5200, 100000, true), 100);
  CHECK_EQ(pool_evidence_limit(5201, 100000, true), -2);
  CHECK_EQ(pool_evidence_limit(201, 0, true), -2);
}

// What a solve says: only a finished solve is evidence; a solve stopped early (the strict iteration
// limit, time, numerics) gives none, as before.
TEST(pool_evidence_outcome_by_status) {
  CHECK_EQ(pool_evidence_outcome(LpStatus::Optimal, 1.0, 2.0), 1);
  CHECK_EQ(pool_evidence_outcome(LpStatus::Optimal, 2.0, 2.0), 0);
  CHECK_EQ(pool_evidence_outcome(LpStatus::Optimal, 1.0, kInf), 1);
  CHECK_EQ(pool_evidence_outcome(LpStatus::Infeasible, kInf, 2.0), 0);
  CHECK_EQ(pool_evidence_outcome(LpStatus::CutoffReached, 3.0, 2.0), 0);
  CHECK_EQ(pool_evidence_outcome(LpStatus::IterationLimit, 1.0, 2.0), -1);
  CHECK_EQ(pool_evidence_outcome(LpStatus::TimeLimit, 1.0, 2.0), -1);
  CHECK_EQ(pool_evidence_outcome(LpStatus::NumericalError, 1.0, 2.0), -1);
  CHECK_EQ(pool_evidence_outcome(LpStatus::Unbounded, -kInf, 2.0), -1);
}

// A base LP stopped by its iteration limit gives no evidence, and the LP stays usable: the next
// (warm-started, unlimited) solve after new bounds reaches the optimum of a cold solve.
TEST(pool_evidence_limited_base_lp_gives_no_evidence) {
  std::mt19937 rng(26);
  int limited = 0;
  for (int t = 0; t < 30; ++t) {
    const RandomLp r = random_lp(rng, 20, 30);
    DualSimplex lp;
    lp.load(r.A, r.c, r.cl, r.cu, r.rl, r.ru);
    if (lp.solve(LpOptions{}) != LpStatus::Optimal) continue;
    // A node: tighten some bounds (as branching does) and re-solve within a limit of one iteration.
    std::vector<double> lo = r.cl, up = r.cu;
    for (Index j = 0; j < static_cast<Index>(lo.size()); ++j) {
      if (rng() % 3 == 0) up[j] = lo[j];
      else if (rng() % 3 == 0) lo[j] = up[j];
      lp.set_col_bounds(j, lo[j], up[j]);
    }
    LpOptions opt;
    opt.iteration_limit = 1;
    opt.objective_cutoff = kInf;
    const long long it0 = lp.iterations();
    const LpStatus st = lp.solve(opt);
    CHECK(lp.iterations() - it0 <= 1);
    if (st != LpStatus::IterationLimit) continue;
    ++limited;
    CHECK_EQ(pool_evidence_outcome(st, st == LpStatus::Optimal ? lp.objective() : kInf, kInf), -1);
    // The next node, from the stopped basis, without a limit: the same answer as a cold solve.
    for (Index j = 0; j < static_cast<Index>(lo.size()); ++j) {
      if (rng() % 4 == 0) {
        lo[j] = r.cl[j];
        up[j] = r.cu[j];
        lp.set_col_bounds(j, lo[j], up[j]);
      }
    }
    const LpStatus st2 = lp.solve(LpOptions{});
    DualSimplex cold;
    cold.load(r.A, r.c, lo, up, r.rl, r.ru);
    const LpStatus st3 = cold.solve(LpOptions{});
    CHECK(st2 == st3);
    if (st2 == LpStatus::Optimal && st3 == LpStatus::Optimal) {
      CHECK_NEAR(lp.objective(), cold.objective(), 1e-6 * (1.0 + std::abs(cold.objective())));
      CHECK_EQ(pool_evidence_outcome(st2, lp.objective(), lp.objective() + 1.0), 1);
      CHECK_EQ(pool_evidence_outcome(st2, lp.objective(), lp.objective()), 0);
    }
  }
  CHECK(limited >= 10);  // the limit was reached on most of these LPs
}

// With the switch on, the search finds the same optimum (deterministic mode, several threads).
TEST(pool_evidence_strict_keeps_optimum) {
  std::mt19937 rng(2026);
  for (int t = 0; t < 3; ++t) {
    const Model m = random_mkp(rng, 45 + 10 * t, 4);
    SolverParams sp;
    sp.verbosity = 0;
    sp.threads = 2 + t % 2;
    sp.deterministic = true;
    sp.seed = 1 + t;
    sp.mip_rel_gap = 0.0;
    sp.mip_abs_gap = 1e-9;
    sp.node_limit = 200000;
    set_env("MILP_POOL_EV_STRICT", nullptr);
    const SolveResult a = solve(m, sp);
    set_env("MILP_POOL_EV_STRICT", "1");
    const SolveResult b = solve(m, sp);
    set_env("MILP_POOL_EV_STRICT", nullptr);
    CHECK(a.status == Status::Optimal);
    CHECK(b.status == Status::Optimal);
    CHECK_NEAR(a.objective, b.objective, 1e-6);
  }
}
