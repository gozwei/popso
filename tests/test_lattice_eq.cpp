// Tests for MILP_LATTICE_EQ (heuristics/lattice_eq.hpp, T-1054): the form it recognises, a point on constructed systems
// of equality knapsacks with bounds on both sides, giving up within its limits where there is none, and that a solve
// with the switch on, the default, gives the answer it gives without.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/heuristics/lattice_eq.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct ModeScope {
  explicit ModeScope(int mode) { set_lattice_eq_mode(mode); }
  ~ModeScope() { set_lattice_eq_mode(-1); }
};

MipProblem problem(const Model& m) {
  MipProblem p;
  const bool ok = MipProblem::from_model(m, &p);
  REQUIRE(ok);
  return p;
}

// Uniform in lo..hi from the generator's own numbers: the same on every platform.
int draw(std::mt19937& rng, int lo, int hi) {
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}

// Equality knapsacks through a hidden point: coefficients 0 to 190, bounds [l, l + 3 .. 6] with l from -2 to 2. (With
// ranges of 1 these are market split problems: the step has no point on them from 5 rows on, and claims none.) cost: of
// every column; far: added to every column's bounds.
Model knapsacks(unsigned seed, int rows, int cols, double cost = 0.0, int far = 0) {
  std::mt19937 rng(seed);
  ModelBuilder b;
  std::vector<int> x0;
  for (int j = 0; j < cols; ++j) {
    const int lo = far + draw(rng, -2, 2), up = lo + draw(rng, 3, 6);
    b.add_col("x" + std::to_string(j), cost, lo, up, VarType::Integer);
    x0.push_back(draw(rng, lo, up));
  }
  for (int i = 0; i < rows; ++i) {
    std::vector<int> a;
    long long side = 0;
    for (int j = 0; j < cols; ++j) {
      a.push_back(draw(rng, 0, 9) < 3 ? 0 : draw(rng, 1, 190));
      side += static_cast<long long>(a.back()) * x0[static_cast<size_t>(j)];
    }
    const Index r = b.add_row("r" + std::to_string(i), static_cast<double>(side), static_cast<double>(side));
    for (int j = 0; j < cols; ++j) {
      if (a[static_cast<size_t>(j)] != 0) b.add_coef(r, static_cast<Index>(j), a[static_cast<size_t>(j)]);
    }
  }
  return b.build();
}

// Per row 6 x + 10 y + 15 z = 14 with binaries: the LP has points and so has the lattice (the gcd is 1), but the sums of
// binaries are 0, 6, 10, 15, 16, 21, 25 and 31.
Model no_binary_point(int rows) {
  ModelBuilder b;
  for (int i = 0; i < rows; ++i) {
    const Index r = b.add_row("r" + std::to_string(i), 14, 14);
    int k = 0;
    for (double a : {6.0, 10.0, 15.0}) {
      b.add_coef(r, b.add_col("x" + std::to_string(3 * i + k++), 0.0, 0, 1, VarType::Binary), a);
    }
  }
  return b.build();
}

// Whether x holds p's bounds and rows, by integer sums of the test's own.
bool holds(const MipProblem& p, const std::vector<double>& x) {
  if (static_cast<Index>(x.size()) != p.num_cols()) return false;
  std::vector<long long> act(static_cast<size_t>(p.num_rows()), 0);
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (!(x[j] == std::floor(x[j]) && x[j] >= p.col_lb[j] && x[j] <= p.col_ub[j])) return false;
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      act[p.A.index[e]] += static_cast<long long>(p.A.value[e]) * static_cast<long long>(x[j]);
    }
  }
  for (Index i = 0; i < p.num_rows(); ++i) {
    if (static_cast<double>(act[i]) != p.row_lb[i]) return false;
  }
  return true;
}

// A small model of the form, with one thing changed.
enum class Change { None, Inequality, Continuous, Fraction, Side, Even, NoLower, Rows };
Model small(Change c) {
  ModelBuilder b;
  const int rows = c == Change::Rows ? kLatticeEqMaxRows + 1 : 2, cols = rows + 3;
  for (int j = 0; j < cols; ++j) {
    const bool first = j == 0;
    b.add_col("x" + std::to_string(j), 1.0, first && c == Change::NoLower ? -kInf : 0.0, 5,
              first && c == Change::Continuous ? VarType::Continuous : VarType::Integer);
  }
  for (int i = 0; i < rows; ++i) {
    const double side = i == 0 && c == Change::Side ? 12.5 : 12.0;
    const Index r = b.add_row("r" + std::to_string(i), i == 0 && c == Change::Inequality ? 11.0 : side, side);
    for (int k = 0; k < 4; ++k) {
      double a = c == Change::Even ? 3.0 : 2.0 + k;
      if (i == 0 && k == 0 && c == Change::Fraction) a = 2.5;
      b.add_coef(r, static_cast<Index>(i + k), a);
    }
  }
  return b.build();
}

}  // namespace

TEST(lattice_eq_recognises_equality_knapsacks) {
  const LatticeEqScan s = scan_lattice_eq(problem(small(Change::None)));
  CHECK(s.recognised);
  CHECK(s.reason == nullptr);
  CHECK_EQ(s.rows, 2);
  CHECK_EQ(s.cols, 5);
  CHECK_EQ(s.uneven, 2);
  CHECK_EQ(s.max_coef, 5.0);
  for (Change c : {Change::Inequality, Change::Continuous, Change::Fraction, Change::Side, Change::Even, Change::NoLower,
                   Change::Rows}) {
    const LatticeEqScan t = scan_lattice_eq(problem(small(c)));
    CHECK(!t.recognised);
    CHECK(t.reason != nullptr);
  }
}

// Bounds on both sides, lower bounds that are not 0: every point is checked here against the rows, not by the step's own
// check only. The same seed gives the same point and the same work.
TEST(lattice_eq_step_finds_points) {
  for (unsigned seed = 1; seed <= 6; ++seed) {
    const MipProblem p = problem(knapsacks(seed, 4 + static_cast<int>(seed % 3), 80));
    REQUIRE(scan_lattice_eq(p).recognised);
    LatticeEqLimits lim;
    lim.seed = seed;
    std::vector<double> first;
    long long work = 0;
    for (int rep = 0; rep < 2; ++rep) {
      std::vector<double> x;
      LatticeEqStats st;
      const long long before = work::now();
      REQUIRE(lattice_eq_step(p, lim, x, &st));
      CHECK_EQ(work::now() - before, st.work);
      CHECK(st.work <= lim.work_limit);
      CHECK_EQ(st.miss, 0.0);
      CHECK(holds(p, x));
      if (rep == 0) first = x, work = st.work;
      CHECK(x == first);
      CHECK_EQ(st.work, work);
    }
  }
}

// The costs play no part: the point and the work are those of the system without them, whatever they are. (With
// integer_point_holds as the step's check every point of a model with a fractional cost was thrown away.)
TEST(lattice_eq_step_ignores_the_costs) {
  for (unsigned seed = 1; seed <= 3; ++seed) {
    std::vector<double> plain;
    LatticeEqStats st0;
    REQUIRE(lattice_eq_step(problem(knapsacks(seed, 5, 80)), LatticeEqLimits(), plain, &st0));
    for (double cost : {1.0, 0.5, -1.0 / 3.0, 1e15}) {
      const MipProblem p = problem(knapsacks(seed, 5, 80, cost));
      REQUIRE(scan_lattice_eq(p).recognised);
      std::vector<double> x;
      LatticeEqStats st;
      CHECK(lattice_eq_step(p, LatticeEqLimits(), x, &st));
      CHECK(x == plain);
      CHECK_EQ(st.work, st0.work);
      CHECK_EQ(st.refused, 0);
      CHECK(holds(p, x));
    }
  }
}

// Columns far from 0: solved where the scan admits them, and what the check could not hold the scan refuses.
TEST(lattice_eq_step_far_columns) {
  for (int far : {(1 << 23) - 3, 1 << 23, -(1 << 23), 1 << 26}) {
    for (unsigned seed = 1; seed <= 3; ++seed) {
      const MipProblem p = problem(knapsacks(seed, 5, 80, 0.5, far));
      REQUIRE(scan_lattice_eq(p).recognised);
      std::vector<double> x;
      LatticeEqStats st;
      CHECK(lattice_eq_step(p, LatticeEqLimits(), x, &st));
      CHECK_EQ(st.refused, 0);
      CHECK(holds(p, x));
    }
  }
  // One column at its lower bound lb with the coefficient a, beside 2 y + 3 z = 12.
  auto one_far = [](double lb, double a) {
    ModelBuilder b;
    const Index r = b.add_row("r", 12, 12);
    b.add_coef(r, b.add_col("y", 0.5, 0, 5, VarType::Integer), 2);
    b.add_coef(r, b.add_col("z", 0.5, 0, 5, VarType::Integer), 3);
    const Index s = b.add_row("s", lb * a, lb * a);
    b.add_coef(s, b.add_col("far", 0.5, lb, lb + 4, VarType::Integer), a);
    b.add_coef(s, b.add_col("w", 0.5, 0, 5, VarType::Integer), 1);
    return problem(b.build());
  };
  const double e20 = 1048576.0;  // 2^20
  for (double lb : {8.0 * e20, -8.0 * e20, 1024.0 * e20}) {
    const MipProblem p = one_far(lb, 7);
    CHECK(scan_lattice_eq(p).recognised);
    std::vector<double> x;
    CHECK(lattice_eq_step(p, LatticeEqLimits(), x));
    CHECK(holds(p, x));
  }
  CHECK(!scan_lattice_eq(one_far(2.0 * e20 * e20, 1)).recognised);  // a bound beyond 2^40
  // Two far columns whose shares cancel in the side but not on the way: products of 2^59.
  ModelBuilder b;
  const Index r = b.add_row("r", 6, 6);
  const double lb = 0.5 * e20 * e20;
  b.add_coef(r, b.add_col("u", 0, lb, lb + 5, VarType::Integer), e20);
  b.add_coef(r, b.add_col("v", 0, lb, lb + 5, VarType::Integer), -e20);
  b.add_coef(r, b.add_col("w", 0, 0, 9, VarType::Integer), 1);
  const LatticeEqScan t = scan_lattice_eq(problem(b.build()));
  CHECK(!t.recognised);
  CHECK(t.reason != nullptr);
}

// No point: the step ends within its limits, says so and leaves the caller's vector alone.
TEST(lattice_eq_step_gives_up_within_its_limits) {
  const MipProblem p = problem(no_binary_point(6));
  REQUIRE(scan_lattice_eq(p).recognised);
  std::vector<double> x{42.0};
  LatticeEqStats st;
  LatticeEqLimits lim;
  CHECK(!lattice_eq_step(p, lim, x, &st));  // every attempt to its end, soon on 18 columns (the default limits)
  CHECK(st.work < 100000000);
  CHECK_EQ(st.attempts, lim.attempts);
  CHECK_EQ(st.lattices, lim.attempts);
  CHECK(st.miss >= 1.0);
  CHECK(!st.exhausted);
  CHECK(st.moves > 0);
  lim.work_limit = 3000000;
  CHECK(!lattice_eq_step(p, lim, x, &st));  // the work limit within the first annealing
  CHECK(st.exhausted);
  CHECK_EQ(st.attempts, 1);
  CHECK(st.work >= lim.work_limit && st.work <= lim.work_limit + 100000);
  {
    work::StopScope stop(work::now() + 1000000);  // the thread's work stop before it
    CHECK(!lattice_eq_step(p, lim, x, &st));
    CHECK(st.exhausted);
    CHECK(st.work <= 1100000);
  }
  lim.work_limit = 1LL << 50;
  lim.attempts = 1 << 30;
  lim.time_limit = 0.05;
  CHECK(!lattice_eq_step(p, lim, x, &st));  // the clock
  CHECK(st.exhausted);
  CHECK(x == std::vector<double>{42.0});

  // Even coefficients, an odd side: the lattice itself has no point.
  ModelBuilder b;
  const Index r = b.add_row("r", 15, 15);
  for (double a : {2.0, 4.0, 6.0, 10.0}) b.add_coef(r, b.add_col("x" + std::to_string(int(a)), 0, 0, 5, VarType::Integer), a);
  CHECK(!lattice_eq_step(problem(b.build()), LatticeEqLimits(), x, &st));
  CHECK_EQ(st.no_integer, st.attempts);
}

// Through solve(): off, the step never runs; on, it runs where the root has no incumbent, and the answers agree.
TEST(lattice_eq_solve_keeps_the_answer) {
  SolverParams sp;
  sp.threads = 1;
  sp.verbosity = 0;
  sp.deterministic = true;
  sp.time_limit = 60;
  const Model with = knapsacks(3, 6, 90), without = no_binary_point(6);
  const LatticeEqCounts c0 = lattice_eq_counts();
  {
    ModeScope off(0);
    CHECK(solve(without, sp).status == Status::Infeasible);
    CHECK_EQ(lattice_eq_counts().steps, c0.steps);
  }
  ModeScope on(-1);  // the default
  CHECK_EQ(lattice_eq_mode(), 1);
  CHECK(solve(without, sp).status == Status::Infeasible);
  const LatticeEqCounts c1 = lattice_eq_counts();
  const SolveResult r = solve(with, sp);
  CHECK(r.status == Status::Optimal);
  CHECK_EQ(lattice_eq_counts().steps, c1.steps + 1);
  CHECK_EQ(lattice_eq_counts().found, c1.found + 1);
  const MipProblem p = problem(with);
  std::vector<double> x(r.x.begin(), r.x.end());
  for (double& v : x) v = std::round(v);
  CHECK(holds(p, x));

  // Fractional costs: the step's point is taken as the incumbent of a search that ends at its root.
  sp.node_limit = 1;
  const Model priced = knapsacks(1, 6, 90, 0.35);
  const LatticeEqCounts c2 = lattice_eq_counts();
  const SolveResult q = solve(priced, sp);
  CHECK_EQ(lattice_eq_counts().steps, c2.steps + 1);
  CHECK_EQ(lattice_eq_counts().found, c2.found + 1);
  x.assign(q.x.begin(), q.x.end());
  for (double& v : x) v = std::round(v);
  CHECK(holds(problem(priced), x));
}
