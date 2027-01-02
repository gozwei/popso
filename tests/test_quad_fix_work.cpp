// MILP_QUAD_FIX_WORK (solver.cpp, solve_spatial): the nonconvex route's fix-and-solve heuristic counts the work of the
// conic and QP kernels (1), and its budget is Work in deterministic mode (2): then the time limit decides nothing. Its
// solves have shares of that budget (2) or all that is left of it (3).

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <thread>

#include "milp/core/interrupt.hpp"
#include "milp/core/work.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/qp/qp_work.hpp"
#include "milp/solver/fix_solve.hpp"
#include "milp/solver/solver.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ScopedSwitch;

namespace {

// max c'x + b'y: n pairs of x_j in [0, 4] and y_j in [0, 3] with x_j y_j <= s_j (not convex), a ball that holds all x (the
// conic method solves the relaxations), y_j <= k_j with k_j integer (or not), and a knapsack of the k. The numbers are the
// generator's own output, scaled, drawn one after the other: the standard's distributions give other data with other libraries.
Model paired_products(int n, unsigned seed, bool integers = true) {
  std::mt19937 rng(seed);
  const auto u = [&rng](int lo, int hi) { return std::to_string(lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1))); };
  std::string obj = "max\n obj:", rows, ball = " ball: [", sum = " sum:", bounds, ints;
  for (int j = 0; j < n; ++j) {
    const std::string i = std::to_string(j), x = "x" + i, y = "y" + i, k = "k" + i;
    const std::string cx = u(1, 9), cy = u(1, 9), s = u(1, 3), w = u(1, 4);
    obj += " + " + cx + " " + x + " + " + cy + " " + y;
    rows += " p" + i + ": [ " + x + " * " + y + " ] <= " + s + "\n b" + i + ": " + y + " - " + k + " <= 0\n";
    ball += (j ? " + " : " ") + x + " ^2";
    sum += " + " + w + " " + k;
    bounds += " 0 <= " + x + " <= 4\n 0 <= " + y + " <= 3\n 0 <= " + k + " <= 3\n";
    ints += " " + k + "\n";
  }
  return read_lp_string(obj + "\nst\n" + rows + ball + " ] <= " + std::to_string(3 * n) + "\n" + sum + " <= " +
                        std::to_string(4 * n) + "\nbounds\n" + bounds + (integers ? "general\n" + ints : "") + "end\n");
}

struct Run {
  SolveResult r;
  FixSolveCounts c;  // of this solve
};

Run run(const Model& m, int value, int threads, double time_limit, double work_limit = -1.0) {
  const ScopedSwitch fix(OnceSwitch::QuadFixWork, value);
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = true;
  p.time_limit = time_limit;
  p.work_limit = work_limit;
  const FixSolveCounts o = fix_solve_counts();
  Run out{solve(m, p), fix_solve_counts()};
  out.c.runs -= o.runs, out.c.work -= o.work, out.c.solves -= o.solves, out.c.points -= o.points;
  return out;
}

bool same(const Run& a, const Run& b) {
  const bool eq = a.r.status == b.r.status && a.r.stats.work == b.r.stats.work && a.r.stats.nodes == b.r.stats.nodes &&
                  a.r.objective == b.r.objective && a.c.runs == b.c.runs && a.c.work == b.c.work &&
                  a.c.solves == b.c.solves && a.c.budget == b.c.budget;
  if (!eq) {
    for (const Run* q : {&a, &b}) {
      std::printf("  %s, objective %.17g, nodes %lld, work %lld; heuristic: work %lld, %lld solves, budget %lld\n",
                  to_string(q->r.status), q->r.objective, q->r.stats.nodes, q->r.stats.work, q->c.work, q->c.solves, q->c.budget);
    }
  }
  return eq;
}

}  // namespace

// Off: nothing is counted. 1: the same search, and the kernels' work on top of the count.
TEST(quad_fix_work_counts_the_kernels) {
  const Model m = paired_products(8, 1);
  const Run off = run(m, 0, 1, 60.0), on = run(m, 1, 1, 60.0);
  std::printf("  off: nodes %lld, work %lld; on: nodes %lld, work %lld, heuristic %lld in %lld solves\n", off.r.stats.nodes,
              off.r.stats.work, on.r.stats.nodes, on.r.stats.work, on.c.work, on.c.solves);
  CHECK(off.c.runs == 0 && off.c.work == 0);
  CHECK(on.c.runs == 1 && on.c.solves >= 2 && on.c.budget == 0);
  CHECK(off.r.status == Status::Optimal && on.r.status == Status::Optimal);
  CHECK(on.r.objective == off.r.objective && on.r.stats.nodes == off.r.stats.nodes);
  CHECK(on.r.stats.work > off.r.stats.work);
}

// 2: equal at any time limit, to the end and where the heuristic's budget (a fifth of the work limit) ends it.
TEST(quad_fix_work_budget_ignores_the_time_limit) {
  const Model m = paired_products(5, 1);
  constexpr double kLimit = 5e6;
  for (const int threads : {1, 4}) {
    const Run a = run(m, 2, threads, 5.0), b = run(m, 2, threads, 500.0);
    CHECK(same(a, b));
    CHECK(a.c.runs == 1 && a.c.budget > 0 && a.r.status == Status::Optimal);
    const Run c = run(m, 2, threads, 5.0, kLimit), d = run(m, 2, threads, 500.0, kLimit);
    const Run clock = run(m, 1, threads, 500.0, kLimit);
    std::printf("  %d threads: nodes %lld, work %lld, heuristic %lld in %lld solves; at %g: work %lld, heuristic %lld of %lld in %lld solves,"
                " by the clock %lld in %lld\n",
                threads, a.r.stats.nodes, a.r.stats.work, a.c.work, a.c.solves, kLimit, c.r.stats.work, c.c.work, c.c.budget,
                c.c.solves, clock.c.work, clock.c.solves);
    CHECK(same(c, d));
    CHECK(c.c.runs == 1 && c.c.budget > 0 && c.c.budget <= static_cast<long long>(kLimit / 5));
    CHECK(clock.c.budget == 0 && c.c.work < clock.c.work);
  }
}

// 3: where the relaxation, the first solve, needs more than its share at 2 (a quarter of the budget), the heuristic keeps
// the point that it finds without a budget, and equal runs are equal at any time limit. At 2 it finds none (QPLIB_8815).
TEST(quad_fix_work_a_solve_may_use_the_rest) {
  const Model m = paired_products(8, 3, false);
  constexpr double kLarge = 2e9;
  for (const int threads : {1, 4}) {
    const Run full = run(m, 3, threads, 60.0, kLarge);  // the budget holds nothing back
    CHECK(full.c.runs == 1 && full.c.points == 1 && full.c.first > 0 && full.c.work < full.c.budget / 5);
    // The work limit that makes the budget 3.5 times the first solve's Work: the share at 2 is 0.875 of what it needs.
    const double limit = kLarge - 5.0 * (static_cast<double>(full.c.budget) - 3.5 * static_cast<double>(full.c.first));
    const Run off = run(m, 0, threads, 60.0, limit), shares = run(m, 2, threads, 60.0, limit);
    const Run a = run(m, 3, threads, 5.0, limit), b = run(m, 3, threads, 500.0, limit);
    for (const Run* q : {&full, &shares, &a}) {
      std::printf("  %d threads: budget %lld: first solve %lld, heuristic %lld in %lld solves, %lld points; %s, objective %.10g, nodes %lld, work %lld\n",
                  threads, q->c.budget, q->c.first, q->c.work, q->c.solves, q->c.points, to_string(q->r.status), q->r.objective,
                  q->r.stats.nodes, q->r.stats.work);
    }
    CHECK(off.r.has_solution);
    CHECK(shares.c.first < full.c.first && shares.c.points == 0);
    CHECK(a.c.first == full.c.first && a.c.first > a.c.budget / 4 && a.c.points == 1 && a.r.has_solution);
    CHECK(same(a, b));
  }
}

// The default mode keeps its clock: value 2 is value 1 there.
TEST(quad_fix_work_default_mode_keeps_its_clock) {
  const Model m = paired_products(8, 1);
  const ScopedSwitch fix(OnceSwitch::QuadFixWork, 2);
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.time_limit = 60.0;
  const FixSolveCounts o = fix_solve_counts();
  const SolveResult r = solve(m, p);
  const FixSolveCounts c = fix_solve_counts();
  CHECK(r.status == Status::Optimal);
  CHECK(c.runs == o.runs + 1 && c.work > o.work && c.budget == 0);
}

// The scope ends where it should, and the threads started within it count too.
TEST(quad_fix_work_scope) {
  const ScopedSwitch off(OnceSwitch::QpWork, 0);
  CHECK(!qp_work_on());
  bool inner = false, plain = true;
  {
    const work::KernelScope on(true);
    CHECK(qp_work_on());
    {
      const work::KernelScope nested(false);  // the enclosing scope's stays
      CHECK(qp_work_on());
    }
    std::thread t(inherit_interrupt([&] { inner = qp_work_on(); }));
    t.join();
  }
  CHECK(inner && !qp_work_on());
  std::thread t(inherit_interrupt([&] { plain = qp_work_on(); }));
  t.join();
  CHECK(!plain);
}
