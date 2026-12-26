// MILP_QP_WORK (core/work.hpp, qp/qp_work.hpp): the QP and conic kernels count their work, the same for any number of
// threads, and end at the thread's work stop; off, they count nothing and see no stop.

#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "milp/conic/socp.hpp"
#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/barrier.hpp"
#include "milp/lp/cholesky.hpp"
#include "milp/qp/miqp.hpp"
#include "milp/qp/qp.hpp"
#include "milp/qp/qp_active.hpp"
#include "milp/qp/qp_work.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/quad_point.hpp"
#include "milp/solver/solver.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ScopedSwitch;

namespace {

// The work that f counts on this thread.
template <class F>
long long counted(F&& f) {
  const long long before = work::now();
  f();
  return work::now() - before;
}

// min 1/2 x'Qx + c'x over a box, m knapsack rows; Q = B B' + d I with B of `rank` columns (dense: no presolve reductions).
// The numbers are the generator's own output, scaled: the standard's distributions give other data with other libraries.
Model knapsack_qp(Index n, Index m, Index rank, unsigned seed, VarType type = VarType::Continuous, double ub = 1.0) {
  std::mt19937 rng(seed);
  const auto u = [](std::mt19937& g) { return static_cast<double>(g()) / 4294967296.0; };
  ModelBuilder b;
  for (Index j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), -1.0 - 3.0 * u(rng), 0.0, ub, type);
  for (Index i = 0; i < m; ++i) {
    const Index r = b.add_row("r" + std::to_string(i), -kInf, 0.3 * ub * static_cast<double>(n));
    for (Index j = 0; j < n; ++j) b.add_coef(r, j, 0.2 + u(rng));
  }
  Model md = b.build();
  std::vector<std::vector<double>> B(static_cast<size_t>(n), std::vector<double>(static_cast<size_t>(rank)));
  for (auto& row : B)
    for (double& v : row) v = 2.0 * u(rng) - 1.0;
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j <= i; ++j) {
      double s = i == j ? 0.5 : 0.0;
      for (Index k = 0; k < rank; ++k) s += B[i][k] * B[j][k];
      md.add_q(i, j, s);
    }
  }
  return md;
}

SolverParams deterministic(int threads = 1) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = true;
  p.time_limit = 120.0;
  return p;
}

}  // namespace

TEST(qp_work_cholesky) {
  // A 40 x 40 grid's Laplacian: fill, and more than one supernode.
  const Index k = 40, n = k * k;
  std::vector<Index> start{0}, index;
  std::vector<double> value;
  for (Index j = 0; j < n; ++j) {
    index.push_back(j), value.push_back(4.5);
    if (j % k + 1 < k) index.push_back(j + 1), value.push_back(-1.0);
    if (j + k < n) index.push_back(j + k), value.push_back(-1.0);
    start.push_back(static_cast<Index>(index.size()));
  }
  std::vector<double> x(static_cast<size_t>(n), 1.0);
  {
    SparseCholesky ch;
    CHECK(counted([&] { CHECK(ch.analyze(n, start, index) && ch.factorize(value)), ch.solve(x); }) == 0);
  }
  long long total = 0;
  for (const int threads : {1, 4}) {
    SparseCholesky ch;
    ch.threads = threads;
    ch.count_work = true;
    const long long a = counted([&] { CHECK(ch.analyze(n, start, index)); });
    const long long f = counted([&] { CHECK(ch.factorize(value)); });
    const long long s = counted([&] { ch.solve(x); });
    const long long s3 = counted([&] { ch.solve(x), ch.solve(x), ch.solve(x); });
    CHECK(ch.factor_nnz() > static_cast<long long>(index.size()));
    CHECK(a > 0 && a == ch.analyze_work());
    CHECK(f > 0 && f == ch.factorize_work());
    CHECK(s > 0 && s == ch.solve_work());
    CHECK(s3 == 3 * s);
    if (threads > 1) CHECK(a + f + s == total);
    total = a + f + s;
  }
}

TEST(qp_work_barrier) {
  const ScopedSwitch as_main(OnceSwitch::QpWork, 0.0);
  const Model md = knapsack_qp(30, 3, 5, 1);
  MipProblem p;
  REQUIRE(MipProblem::from_model(md, &p));
  // Both Newton systems: Q's diagonal alone has the normal equations.
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < p.num_cols(); ++j) J.push_back(j), I.push_back(j), V.push_back(1.0 + 0.1 * j);
  const SparseMatrix diag = SparseMatrix::from_triplets(p.num_cols(), p.num_cols(), J, I, V);
  for (const bool augmented : {false, true}) {
    const SparseMatrix& Q = augmented ? p.Q : diag;
    const auto run = [&](IpmOptions o, IpmResult* out) {
      o.kkt = augmented ? 2 : 1;
      return counted([&] { *out = ipm_solve(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub, o, &Q); });
    };
    IpmOptions o;
    IpmResult r;
    CHECK(run(o, &r) == 0);
    REQUIRE(r.status == IpmStatus::Optimal);
    CHECK(r.augmented == augmented);
    o.count_work = true;
    IpmResult s;
    const long long all = run(o, &s);
    CHECK(s.status == IpmStatus::Optimal && s.iterations == r.iterations && s.objective == r.objective);
    CHECK(run(o, &s) == all);
    o.threads = 4;
    CHECK(run(o, &s) == all);
    o.threads = 1;
    // One iteration more: at least its products, its vectors, a factorization and two solves.
    o.max_iterations = 3;
    const long long three = run(o, &s);
    o.max_iterations = 4;
    const long long four = run(o, &s);
    const long long step = 2LL * p.A.nnz() + 60LL * (p.num_cols() + p.num_rows()) + 3 * r.factor_nnz + 2 * r.factor_nnz;
    CHECK(r.factor_nnz > 0);
    CHECK(four - three >= step && four - three <= 30 * step);
    CHECK(all >= r.iterations * step);
    // The stop: at most the iteration under way beyond it. Without count_work there is none.
    o.max_iterations = 300;
    const work::StopScope stop(work::now() + three);
    const long long stopped = run(o, &s);
    CHECK(s.status == IpmStatus::TimeLimit);
    CHECK(stopped >= three && stopped <= three + 2 * (four - three));
    o.count_work = false;
    CHECK(run(o, &s) == 0);
    CHECK(s.status == IpmStatus::Optimal);
  }
}

TEST(qp_work_solve_qp) {
  const ScopedSwitch as_main(OnceSwitch::QpWork, 0.0);
  // The switch reaches the barrier through solve_qp, and solve_qp ends at the stop without another attempt.
  MipProblem p;
  REQUIRE(MipProblem::from_model(knapsack_qp(30, 3, 5, 2), &p));
  QpOptions o;
  QpSolution s;
  const auto run = [&] { return counted([&] { s = solve_qp(p, p.col_lb, p.col_ub, o); }); };
  const long long off = run();
  const double value = s.objective;
  CHECK(s.status == QpStatus::Optimal);
  const ScopedSwitch on(OnceSwitch::QpWork, 1.0);
  const long long all = run();
  CHECK(s.status == QpStatus::Optimal && s.objective == value);
  CHECK(all > off + 10000);
  CHECK(run() == all);
  const work::StopScope stop(work::now() + all / 3);
  CHECK(run() < all);
  CHECK(s.status == QpStatus::TimeLimit);
  CHECK(run() == 0);  // nothing is left
  CHECK(s.status == QpStatus::TimeLimit);
}

TEST(qp_work_active_set) {
  const ScopedSwitch as_main(OnceSwitch::QpWork, 0.0);
  MipProblem p;
  REQUIRE(MipProblem::from_model(knapsack_qp(20, 2, 4, 3), &p));
  const long long pass = kActiveSetPassWork * (p.num_cols() + p.num_rows());
  const std::vector<double> center(static_cast<size_t>(p.num_cols()), 0.0);
  ActiveSetQp as(p, {});
  ActiveSetResult r;
  const auto run = [&] { return counted([&] { r = as.solve(p.col_lb, p.col_ub, {}, center, 1000000000LL); }); };
  CHECK(run() == 0);
  REQUIRE(r.status == ActiveSetResult::Status::Optimal);
  const double value = r.objective;
  const ScopedSwitch on(OnceSwitch::QpWork, 1.0);
  const long long all = run();
  CHECK(r.status == ActiveSetResult::Status::Optimal && r.objective == value);
  CHECK(r.iterations > 2 && r.flops > 0 && r.sharpened == 0);
  // The method's own operations, its start, a pass there and one a step.
  const long long base = r.flops / kActiveSetFlopsPerWork + kActiveSetStartWork;
  CHECK((all - base) % pass == 0);
  CHECK(all >= base + (r.iterations + 1) * pass && all <= base + (2 * r.iterations + 4) * pass);
  const work::StopScope stop(work::now() + all / 2);
  const long long half = run();
  CHECK(r.status == ActiveSetResult::Status::Failed && r.reason == std::string("work stop"));
  CHECK(half >= all / 2 && half < all);
}

TEST(qp_work_conic) {
  const ScopedSwitch as_main(OnceSwitch::QpWork, 0.0);
  // min sum x over 12 cones ||(x_i, y_i)|| <= t_i, one dense equation: orthant, cones and an objective matrix.
  const Index k = 12, n = 3 * k;
  ConicProblem p;
  p.n = n;
  p.c.assign(static_cast<size_t>(n), 0.0);
  std::vector<Index> aj, ai, gj, gi, qj;
  std::vector<double> av, gv, qv;
  for (Index c = 0; c < k; ++c) {
    p.c[3 * c] = 1.0 + 0.1 * c;
    p.cones.push_back(3);
    for (Index i = 0; i < 3; ++i) {
      gj.push_back(3 * c + i), gi.push_back(3 * c + i), gv.push_back(-1.0);
      if (i > 0) aj.push_back(3 * c + i), ai.push_back(0), av.push_back(1.0 + 0.05 * (c + i));
    }
    qj.push_back(3 * c + 1), qv.push_back(0.5);
  }
  p.h.assign(static_cast<size_t>(n), 0.0);
  p.b = {10.0};
  p.A = SparseMatrix::from_triplets(n, 1, aj, ai, av);
  p.G = SparseMatrix::from_triplets(n, n, gj, gi, gv);
  p.P = SparseMatrix::from_triplets(n, n, qj, qj, qv);
  ConicOptions o;
  ConicResult r;
  const auto run = [&] { return counted([&] { r = solve_conic(p, o); }); };
  CHECK(run() == 0);
  REQUIRE(r.status == ConicStatus::Optimal);
  const double value = r.pobj;
  const int iterations = r.iterations;
  const ScopedSwitch on(OnceSwitch::QpWork, 1.0);
  const long long all = run();
  CHECK(r.status == ConicStatus::Optimal && r.pobj == value && r.iterations == iterations);
  CHECK(run() == all);
  o.threads = 4;
  CHECK(run() == all);
  o.threads = 1;
  // One iteration more: at least its residuals and vectors, two refined solves and a factorization of K's entries.
  o.max_iterations = 3;
  const long long three = run();
  o.max_iterations = 4;
  const long long four = run();
  const long long entries = static_cast<long long>(p.A.nnz()) + p.G.nnz() + p.P.nnz(), N = 2LL * n + 1;
  const long long step = 2 * entries + 60 * N + 2 * (2 * entries + 12 * N) + entries + N;
  CHECK(four - three >= step && four - three <= 30 * step);
  CHECK(all >= iterations * step);
  o.max_iterations = 100;
  const work::StopScope stop(work::now() + three);
  const long long stopped = run();
  CHECK(r.status == ConicStatus::TimeLimit);
  CHECK(stopped >= three && stopped <= three + 2 * (four - three));
}

TEST(qp_work_limit_stops_the_routes) {
  const ScopedSwitch as_main(OnceSwitch::QpWork, 0.0);
  // SolverParams::work_limit in deterministic mode: a continuous QP (the conic method), a QP with a quadratic row, a convex
  // MIQP (its own search) and a MIQP with a quadratic row (outer approximation).
  struct Case {
    const char* name;
    Model model;
  };
  std::vector<Case> cases;
  cases.push_back({"qp", knapsack_qp(40, 3, 6, 5)});
  cases.push_back({"qcqp", knapsack_qp(40, 3, 6, 6)});
  cases.push_back({"miqp", knapsack_qp(24, 3, 6, 7, VarType::Integer, 5.0)});
  cases.push_back({"miqcqp", knapsack_qp(16, 2, 4, 8, VarType::Integer, 5.0)});
  for (const size_t k : {size_t{1}, size_t{3}}) {  // sum x_j^2 <= rhs, which cuts the box
    Model& m = cases[k].model;
    for (Index j = 0; j < m.num_cols(); ++j) m.add_qrow(m.num_rows() - 1, j, j, 0.1);
  }
  for (const Case& c : cases) {
    const SolveResult off = solve(c.model, deterministic());
    CHECK(off.status == Status::Optimal);
    const ScopedSwitch on(OnceSwitch::QpWork, 1.0);
    const SolveResult full = solve(c.model, deterministic());
    CHECK(full.status == Status::Optimal);
    CHECK_NEAR(full.objective, off.objective, 1e-6 * std::max(1.0, std::abs(off.objective)));
    CHECK(full.stats.work > off.stats.work);
    CHECK(solve(c.model, deterministic()).stats.work == full.stats.work);
    SolverParams p = deterministic();
    p.work_limit = static_cast<double>(full.stats.work / 3);
    const SolveResult cut = solve(c.model, p), again = solve(c.model, p);
    if (cut.status != Status::IterationLimit || cut.stats.work >= full.stats.work) {
      std::printf("  %s: status %s, work %lld of %lld (limit %.0f)\n", c.name, to_string(cut.status), cut.stats.work,
                  full.stats.work, p.work_limit);
    }
    CHECK(cut.status == Status::IterationLimit);
    CHECK(cut.stats.work >= full.stats.work / 3 && cut.stats.work < full.stats.work);
    CHECK(again.stats.work == cut.stats.work && again.has_solution == cut.has_solution);
    if (cut.has_solution) CHECK(c.model.violation(cut.x).max() <= 1e-6);
    if (cut.has_solution) CHECK(cut.bound <= full.objective + 1e-6 * std::max(1.0, std::abs(full.objective)));
  }
}

TEST(oa_work_limit_stops_a_cone_model) {
  // MILP_OA_WORK_LIMIT (T-1151): min t - c'x over a second-order cone ||(a_j x_j)|| <= t, two knapsack rows, integer x.
  if (std::getenv("MILP_OA_WORK_LIMIT") == nullptr) CHECK(once_switch_on(OnceSwitch::OaWorkLimit));  // the default
  const ScopedSwitch no_kernels(OnceSwitch::QpWork, 0.0);
  const Index n = 14;
  std::mt19937 rng(11);
  const auto u = [&] { return static_cast<double>(rng()) / 4294967296.0; };
  ModelBuilder b;
  for (Index j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), -1.0 - 2.0 * u(), 0.0, 5.0, VarType::Integer);
  const Index t = b.add_col("t", 1.0, 0.0, 1000.0, VarType::Continuous);
  for (Index i = 0; i < 2; ++i) {
    const Index r = b.add_row("r" + std::to_string(i), -kInf, 20.0);
    for (Index j = 0; j < n; ++j) b.add_coef(r, j, 0.2 + u());
  }
  const Index cone = b.add_row("cone", -kInf, 0.0);
  Model m = b.build();
  for (Index j = 0; j < n; ++j) m.add_qrow(cone, j, j, 1.0 + 8.0 * u());
  m.add_qrow(cone, t, t, -1.0);

  for (const int threads : {1, 4}) {
    const SolveResult full = solve(m, deterministic(threads));
    REQUIRE(full.status == Status::Optimal);
    SolverParams p = deterministic(threads);
    p.work_limit = static_cast<double>(full.stats.work / 3);
    {
      // Off, the limit is dropped: the whole solve, as without one.
      const ScopedSwitch off(OnceSwitch::OaWorkLimit, 0.0);
      const SolveResult r = solve(m, p);
      CHECK(r.status == Status::Optimal && r.stats.work == full.stats.work && r.stats.nodes == full.stats.nodes);
    }
    const ScopedSwitch on(OnceSwitch::OaWorkLimit, 1.0);
    // Without a limit the switch changes nothing.
    const SolveResult free = solve(m, deterministic(threads));
    CHECK(free.status == Status::Optimal && free.stats.work == full.stats.work && free.stats.nodes == full.stats.nodes);
    const SolveResult cut = solve(m, p), again = solve(m, p);
    if (cut.status != Status::IterationLimit) {
      std::printf("  %d threads: status %s, work %lld of %lld (limit %.0f)\n", threads, to_string(cut.status),
                  cut.stats.work, full.stats.work, p.work_limit);
    }
    CHECK(cut.status == Status::IterationLimit);
    CHECK(cut.stats.work >= full.stats.work / 3 && cut.stats.work < full.stats.work);
    CHECK(again.status == cut.status && again.stats.work == cut.stats.work && again.stats.nodes == cut.stats.nodes);
    CHECK(cut.bound <= full.objective + 1e-6 * std::max(1.0, std::abs(full.objective)));
    if (cut.has_solution) CHECK(cut.objective >= full.objective - 1e-3 * std::max(1.0, std::abs(full.objective)));
  }
}

TEST(qp_work_stop_leaves_the_repair) {
  // x^2 + y^2 <= 1, x + y = 1.2, the point 1e-4 outside the circle: moved onto the rows, although the work stop is reached
  // (as a solve's time limit leaves a second for it). The stop holds again afterwards.
  ModelBuilder b;
  b.add_col("x", -1.0, 0.0, 2.0, VarType::Continuous);
  b.add_col("y", 0.0, 0.0, 2.0, VarType::Continuous);
  const Index line = b.add_row("line", 1.2, 1.2), circle = b.add_row("circle", -kInf, 1.0);
  b.add_coef(line, 0, 1.0), b.add_coef(line, 1, 1.0);
  Model m = b.build();
  m.add_qrow(circle, 0, 0, 1.0), m.add_qrow(circle, 1, 1, 1.0);
  const double edge = 0.6 + std::sqrt(0.14);
  const ScopedSwitch on(OnceSwitch::QpWork, 1.0);
  const work::StopScope spent(work::now());
  CHECK(qp_work_stopped());
  std::vector<double> x = {edge + 1e-4, 1.2 - edge - 1e-4};
  CHECK(!quad_point_miss(m, x).holds);
  CHECK(bring_back_quad_point(m, x, 60.0));
  CHECK(quad_point_miss(m, x).holds);
  CHECK(qp_work_stopped());
}

TEST(qp_work_limit_in_the_tree) {
  const ScopedSwitch as_main(OnceSwitch::QpWork, 0.0);
  // Limits spread over the whole solve of a MIQP with a quadratic row, on one thread: wherever the count passes the limit (in
  // a node's LP, between two of them, in a heuristic of the tree), the status is the work limit's, never the clock's.
  Model m = knapsack_qp(16, 2, 4, 8, VarType::Integer, 5.0);
  for (Index j = 0; j < m.num_cols(); ++j) m.add_qrow(m.num_rows() - 1, j, j, 0.1);
  const ScopedSwitch on(OnceSwitch::QpWork, 1.0);
  const SolveResult full = solve(m, deterministic());
  REQUIRE(full.status == Status::Optimal);
  constexpr int kLimits = 20;
  int in_the_tree = 0;
  for (int k = 1; k < kLimits; ++k) {
    SolverParams p = deterministic();
    p.work_limit = static_cast<double>(full.stats.work / kLimits * k);
    const SolveResult r = solve(m, p);
    // (The last nodes can close the gap at the limit.)
    const bool right = r.status == Status::IterationLimit || r.status == Status::Optimal;
    if (!right) std::printf("  limit %.0f of %lld: status %s\n", p.work_limit, full.stats.work, to_string(r.status));
    CHECK(right);
    if (r.status == Status::Optimal) CHECK_NEAR(r.objective, full.objective, 1e-6 * std::max(1.0, std::abs(full.objective)));
    if (r.status == Status::IterationLimit) CHECK(r.stats.work >= static_cast<long long>(p.work_limit));
    if (r.status == Status::IterationLimit && r.stats.nodes > 1) ++in_the_tree;
  }
  CHECK(in_the_tree > 0);
}

TEST(qp_work_grows_with_the_nodes) {
  const Model m = knapsack_qp(24, 3, 6, 9, VarType::Integer, 5.0);
  const ScopedSwitch on(OnceSwitch::QpWork, 1.0);
  for (const int threads : {1, 4}) {
    long long work = 0, nodes = 0, first = 0;
    Status status = Status::Unknown;
    for (const long long limit : {5LL, 20LL, 80LL, 320LL}) {
      SolverParams p = deterministic(threads);
      p.node_limit = limit;
      const SolveResult r = solve(m, p), s = solve(m, p);
      CHECK(r.stats.work == s.stats.work && r.stats.nodes == s.stats.nodes && r.objective == s.objective);
      // More nodes, more work: whatever number of them the model needs. Each node propagates and solves a relaxation of 24
      // columns (at least the start of the active-set method, kActiveSetStartWork).
      CHECK(r.stats.nodes >= nodes);
      CHECK(r.stats.work - work >= (r.stats.nodes - nodes) * kActiveSetStartWork);
      work = r.stats.work, nodes = r.stats.nodes, status = r.status;
      if (limit == 5) first = nodes;
      if (status == Status::Optimal) break;
    }
    CHECK(work > 0 && (nodes > first || status == Status::Optimal));
  }
}
