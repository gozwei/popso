// MILP_PIVOT_OUT_STOP (T-1184): a node's own rows are pivoted out of the LP's basis before they leave it, a refactorization
// every 50 of them, and that loop saw no limit: QPLIB_8585's root went on for 400 s after its 300 s. With the switch it
// ends at the solve's limits (DualSimplex::pivot_out_rows, Search::pivot_out).

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ScopedSwitch;

namespace {

double uniform(std::mt19937& rng) { return static_cast<double>(rng()) / 4294967296.0; }

// min c'y with y(i+1) = y(i) + h (u(i) - y(i)^2), y in [-1, 2], u in [-1, 1]: QPLIB_8585's structure. Every quadratic
// equality gives the nodes rows of their own.
Model chain(Index n) {
  constexpr double h = 0.25;
  std::mt19937 rng(5);
  ModelBuilder b;
  std::vector<Index> y, u;
  for (Index i = 0; i <= n; ++i) y.push_back(b.add_col("y" + std::to_string(i), 2.0 * uniform(rng) - 1.0, -1.0, 2.0, VarType::Continuous));
  for (Index i = 0; i < n; ++i) u.push_back(b.add_col("u" + std::to_string(i), 0.0, -1.0, 1.0, VarType::Continuous));
  for (Index i = 0; i < n; ++i) {
    const Index r = b.add_row("c" + std::to_string(i), 0.0, 0.0);
    b.add_coef(r, y[i + 1], 1.0), b.add_coef(r, y[i], -1.0), b.add_coef(r, u[i], -h);
  }
  Model m = b.build();
  for (Index i = 0; i < n; ++i) m.add_qrow(i, y[i], y[i], h);
  return m;
}

SolverParams deterministic(int threads) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = true;
  p.time_limit = 120.0;
  return p;
}

bool same_answer(const SolveResult& a, const SolveResult& b) {
  return a.status == b.status && a.has_solution == b.has_solution && a.objective == b.objective && a.bound == b.bound &&
         a.stats.nodes == b.stats.nodes;
}

}  // namespace

// The loop itself: a stop that never comes changes nothing, one that comes leaves a valid basis with the rows done so far.
TEST(pivot_out_stop_leaves_a_valid_basis) {
  const Index n = 240, m = 200;
  std::mt19937 rng(1184);
  ModelBuilder b;
  for (Index j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), -1.0 - uniform(rng), 0.0, 10.0, VarType::Continuous);
  const Index base = b.add_row("base", -kInf, 5.0 * static_cast<double>(n));
  for (Index j = 0; j < n; ++j) b.add_coef(base, j, 1.0);
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  const LpOptions opt;
  REQUIRE(lp.solve(opt) == LpStatus::Optimal);
  const double without_rows = lp.objective();

  std::vector<Index> start{0}, index, rows;
  std::vector<double> value;
  for (Index i = 0; i < m; ++i) {
    for (Index j = 0; j < n; ++j)
      if (rng() % 30 == 0) index.push_back(j), value.push_back(0.5 + uniform(rng));
    start.push_back(static_cast<Index>(index.size()));
    rows.push_back(1 + i);
  }
  lp.add_rows(m, start, index, value, std::vector<double>(m, -kInf), std::vector<double>(m, 6.0));
  REQUIRE(lp.solve(opt) == LpStatus::Optimal);
  const std::vector<Index> basis = lp.basic_vars();

  DualSimplex plain = lp;
  const Index all = plain.pivot_out_rows(rows);
  REQUIRE(all > 100);  // two refactorizations at least
  for (const long long at : {1LL, 2LL, 4LL, 1000000LL}) {  // the question that is answered with a stop
    DualSimplex cut = lp;
    long long asked = 0;
    const Index entered = cut.pivot_out_rows(rows, [&] { return ++asked >= at; });
    if (at == 1) {
      CHECK(entered == 0 && asked == 1 && cut.basic_vars() == basis);
    } else if (at < 1000000) {
      CHECK(entered > 0 && entered <= 16 * at && entered < all && asked == at);
    } else {
      CHECK(entered == all && cut.basic_vars() == plain.basic_vars());
      CHECK(asked >= all / 16);
    }
    cut.remove_rows(rows);  // what a node does next
    REQUIRE(cut.solve(opt) == LpStatus::Optimal);
    CHECK_NEAR(cut.objective(), without_rows, 1e-7 * std::abs(without_rows));
  }
}

// A solve that ends by itself is the same with the switch, to the work count.
TEST(pivot_out_stop_changes_no_solve_without_a_limit) {
  const Model m = chain(12);
  for (const int threads : {1, 4}) {
    SolveResult r[2];
    for (const int on : {0, 1}) {
      const ScopedSwitch s(OnceSwitch::PivotOutStop, on);
      const PivotOutCounts before = pivot_out_counts();
      r[on] = solve(m, deterministic(threads));
      const PivotOutCounts after = pivot_out_counts();
      CHECK((after.calls > before.calls) == (on == 1) && after.stops == before.stops);
    }
    CHECK(r[0].status == Status::Optimal && r[0].stats.nodes > 1);
    CHECK(same_answer(r[0], r[1]) && r[0].stats.work == r[1].stats.work);
  }
}

// A work limit (MILP_OA_WORK_LIMIT lets these models see it) that comes in a node's LP or its row loop: the same answer,
// without the factorizations after the limit. In work, not in seconds: the counts do not depend on the machine's load.
TEST(pivot_out_stop_ends_the_loop_at_the_work_limit) {
  const Model m = chain(200);
  const ScopedSwitch limit(OnceSwitch::OaWorkLimit, 1.0);
  int less = 0;
  const PivotOutCounts before = pivot_out_counts();
  for (const double work : {1e8, 2e8, 3e8}) {
    SolverParams p = deterministic(1);
    p.work_limit = work;
    SolveResult r[2];
    for (const int on : {0, 1}) {
      const ScopedSwitch s(OnceSwitch::PivotOutStop, on);
      r[on] = solve(m, p);
    }
    const bool ok = CHECK(r[0].status == Status::IterationLimit) && CHECK(same_answer(r[0], r[1])) &&
                    CHECK(r[1].stats.work <= r[0].stats.work);
    if (!ok) {
      for (const SolveResult& a : r) {
        std::printf("  limit %.0f: %s %.12g, bound %.12g, %lld nodes, work %lld\n", work, to_string(a.status), a.objective,
                    a.bound, static_cast<long long>(a.stats.nodes), static_cast<long long>(a.stats.work));
      }
    }
    less += r[1].stats.work < r[0].stats.work;
  }
  CHECK(less > 0 && pivot_out_counts().stops > before.stops);
}
