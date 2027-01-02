// MILP_PRESOLVE_DUAL_EQ (T-1423; opt-in): a one-sided row that alone keeps a continuous column from moving where its cost
// allows it becomes an equation (PresolveWork::dual_equations). Which rows it takes and which it must leave alone, the two
// guards for the rounding with the two models they come from, the share of rows from which value 2 acts, the limits and the
// counted work, what switches it off, a start whose row is not tight, and an LP's duals. The random families that run with
// it are in test_presolve.cpp (one_lock, timewindow, probing_equivalence and the scaled ones).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "lp_duals_check.hpp"
#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

const Logger kQuiet(0);

using Terms = std::vector<std::pair<int, double>>;

struct Sys {
  struct Col {
    double lb = 0.0, ub = 1.0;
    bool integer = true;
    double cost = 0.0;
  };
  struct Row {
    double lb = 0.0, ub = 0.0;
    Terms a;
  };
  std::vector<Col> cols;
  std::vector<Row> rows;

  int col(double lb, double ub, bool integer, double cost) {
    cols.push_back({lb, ub, integer, cost});
    return static_cast<int>(cols.size()) - 1;
  }
  int row(double lb, double ub, Terms a) {
    rows.push_back({lb, ub, std::move(a)});
    return static_cast<int>(rows.size()) - 1;
  }
  Model model() const {
    ModelBuilder b;
    for (size_t j = 0; j < cols.size(); ++j) {
      b.add_col("c" + std::to_string(j), cols[j].cost, cols[j].lb, cols[j].ub,
                cols[j].integer ? VarType::Integer : VarType::Continuous);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      b.add_row("r" + std::to_string(i), rows[i].lb, rows[i].ub);
      for (const auto& [j, v] : rows[i].a) b.add_coef(static_cast<Index>(i), j, v);
    }
    return b.build();
  }
};

// Row i times -1: a >= row as a <= row.
void turn(Sys& s, int i) {
  Sys::Row& r = s.rows[static_cast<size_t>(i)];
  for (auto& [j, v] : r.a) v = -v;
  const double lb = r.lb;
  r.lb = -r.ub, r.ub = -lb;
}

// The step at `level` and nothing beside it but the passes over rows and columns and the dual fixing that it is part of.
PresolveOptions step_only(int level) {
  PresolveOptions o;
  o.bound_tightening = false;
  o.coef_tightening = false;
  o.parallel_rows = false;
  o.aggregation = false;
  o.substitution = false;
  o.probing = false;
  o.parallel_cols = false;
  o.dominated_cols = false;
  o.dual_aggregation = false;
  o.sparsify = false;
  o.group_prop = false;
  o.int_divisors = false;
  o.keep_members = false;
  o.lift_live = false;
  o.merge_items = false;
  o.dual_eq = level;
  return o;
}

struct Run {
  Presolver pre;
  PresolveStatus status = PresolveStatus::Reduced;
  long long work = 0;
  const PresolveStats& st() const { return pre.stats(); }
  const MipProblem& q() const { return pre.reduced(); }
};

Run run(const Model& m, const PresolveOptions& o) {
  Run r;
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  const long long before = work::now();
  r.status = r.pre.run(p, o, kQuiet);
  r.work = work::now() - before;
  return r;
}
Run run(const Sys& s, const PresolveOptions& o) { return run(s.model(), o); }

// The sides of the equations in the reduced problem, by size.
std::vector<double> equations(const Run& r) {
  std::vector<double> sides;
  for (Index i = 0; i < r.q().num_rows(); ++i) {
    if (r.q().row_lb[i] == r.q().row_ub[i]) sides.push_back(r.q().row_lb[i]);
  }
  std::sort(sides.begin(), sides.end());
  return sides;
}

bool same_problem(const MipProblem& a, const MipProblem& b) {
  return a.A.start == b.A.start && a.A.index == b.A.index && a.A.value == b.A.value && a.cost == b.cost &&
         a.offset == b.offset && a.col_lb == b.col_lb && a.col_ub == b.col_ub && a.row_lb == b.row_lb && a.row_ub == b.row_ub;
}

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// The model's best objective through a presolve: the reduced problem solved, and its point taken back into the model.
double best_through(const Model& m, const Run& r) {
  REQUIRE(r.status == PresolveStatus::Reduced);
  const MipProblem& q = r.q();
  std::vector<double> x;
  if (q.num_cols() > 0) {
    ModelBuilder b;
    for (Index j = 0; j < q.num_cols(); ++j) {
      b.add_col("c" + std::to_string(j), q.cost[j], q.col_lb[j], q.col_ub[j],
                q.is_int[j] ? VarType::Integer : VarType::Continuous);
    }
    for (Index i = 0; i < q.num_rows(); ++i) b.add_row("r" + std::to_string(i), q.row_lb[i], q.row_ub[i]);
    for (Index j = 0; j < q.num_cols(); ++j) {
      for (Index k = q.A.begin(j); k < q.A.end(j); ++k) b.add_coef(q.A.index[k], j, q.A.value[k]);
    }
    SolverParams p = quiet();
    p.presolve = false;
    const SolveResult s = solve(b.build(), p);
    REQUIRE(s.status == Status::Optimal);
    x = s.x;
  }
  x = r.pre.postsolve(x);
  CHECK(m.violation(x).max() <= 1e-6);
  double v = m.obj_offset;
  for (Index j = 0; j < m.num_cols(); ++j) v += m.obj[j] * x[j];
  return v;
}

double best(const Model& m, int level, const SolverParams& p = quiet()) {
  const milp_test::ScopedEnv env("MILP_PRESOLVE_DUAL_EQ", std::to_string(level).c_str());
  const SolveResult r = solve(m, p);
  REQUIRE(r.status == Status::Optimal && r.has_solution);
  CHECK(m.violation(r.x).max() <= 1e-6);
  return r.objective;
}

// The shape: a continuous y between 4 y >= 1 + x, which alone keeps it from falling, and y <= 10 - 3 z, which alone keeps it
// from rising. x and z are integer and wanted large, so that they have no step of their own. Tight, the first row gives y
// from 0.25 on, and the second one up to 10: a lower bound of 0.25 and an upper one of 10 are implied exactly.
constexpr int kY = 0, kX = 1, kZ = 2;
constexpr int kLow = 0, kHigh = 1;
Sys lock(double cost, double lb, double ub) {
  Sys s;
  s.col(lb, ub, false, cost), s.col(0.0, 8.0, true, -1.0), s.col(0.0, 3.0, true, -1.0);
  s.row(1.0, kInf, {{kY, 4.0}, {kX, -1.0}});
  s.row(-kInf, 10.0, {{kY, 1.0}, {kZ, 3.0}});
  return s;
}

// What the step makes of s, always the same whether every such row is taken or one row in twenty is asked for: the sides of
// the equations. The model's optimum goes through.
std::vector<double> made(const Sys& s) {
  const Model m = s.model();
  const Run one = run(m, step_only(1)), two = run(m, step_only(2)), off = run(m, step_only(0));
  CHECK_EQ(one.st().dual_eq, two.st().dual_eq);
  CHECK(same_problem(one.q(), two.q()));
  CHECK_EQ(off.st().dual_eq, 0);
  CHECK(one.st().dual_eq > 0 || same_problem(one.q(), off.q()));
  const double want = best_through(m, off);
  CHECK_NEAR(best_through(m, one), want, 1e-9 * std::max(1.0, std::abs(want)));
  return equations(one);
}

using Sides = std::vector<double>;

}  // namespace

TEST(dual_equations_made) {
  // A cost that wants y small: the row that keeps it from falling, whatever bound the row implies, or without one.
  for (const double lb : {-kInf, -3.0, 0.0, 0.25}) {
    for (const double cost : {1.0, 0.0}) {  // without a cost: down is tried first
      for (const bool as_le : {false, true}) {
        Sys s = lock(cost, lb, kInf);
        if (as_le) turn(s, kLow);
        CHECK(made(s) == Sides{as_le ? -1.0 : 1.0});
      }
    }
  }
  // One that wants it large: the other row.
  for (const double ub : {kInf, 12.0, 10.0}) {
    for (const bool as_ge : {false, true}) {
      Sys s = lock(-1.0, 0.0, ub);
      if (as_ge) turn(s, kHigh);
      CHECK(made(s) == Sides{as_ge ? -10.0 : 10.0});
      // Without a cost, and with two rows that keep it from falling: up is tried as well. (x goes far enough that y may have
      // to rise to its upper bound: else the dual fixing lowers that bound first.)
      s.cols[kY].cost = 0.0, s.cols[kX].ub = 1000.0;
      s.row(-3.0, kInf, {{kY, 2.0}, {kX, -1.0}});
      CHECK(made(s) == Sides{as_ge ? -10.0 : 10.0});
    }
  }
  // The bound that the equation implies goes with it.
  const Run r = run(lock(1.0, 0.25, 7.0), step_only(1));
  REQUIRE(r.q().num_cols() == 3);
  CHECK(r.q().col_lb[kY] == -kInf);
  CHECK(r.q().col_ub[kY] < kInf);
}

TEST(dual_equations_left_alone) {
  const Sides none;
  {  // two rows keep it from falling
    Sys s = lock(1.0, 0.0, kInf);
    s.row(-3.0, kInf, {{kY, 2.0}, {kX, -1.0}});
    CHECK(made(s) == none);
  }
  {  // a row with two sides keeps it from both
    Sys s = lock(1.0, 0.0, kInf);
    s.rows[kLow].ub = 30.0;
    CHECK(made(s) == none);
    s.rows[kLow].ub = 1.0;  // an equation already
    CHECK_EQ(run(s, step_only(1)).st().dual_eq, 0);
    CHECK(made(s) == Sides{1.0});
  }
  {  // an integer column
    Sys s = lock(1.0, 0.0, 10.0);
    s.cols[kY].integer = true;
    CHECK(made(s) == none);
  }
  {  // a bound that the row does not imply: y may have to stand at it with the row loose
    CHECK(made(lock(1.0, 0.25 + 1e-6, kInf)) == none);
    CHECK(made(lock(1.0, 0.6, kInf)) == none);  // (x is wanted large and raised to 1 for nothing: 0.5 would be implied)
    CHECK(made(lock(-1.0, 0.0, 10.0 - 1e-6)) == none);
    CHECK(made(lock(1.0, 0.25 + 1e-12, kInf)) == Sides{1.0});  // the rounding of an implied bound is no miss
  }
  // At a bound of 1e7 the relative tolerance alone is 1e-4: it stops at 1e-7.
  for (const double miss : {5e-5, 2e-7, 3e-8}) {
    Sys s = lock(1.0, 1e7 + miss, kInf);
    s.rows[kLow] = {1e7, kInf, {{kY, 1.0}, {kX, -1.0}}};
    s.rows[kHigh].ub = 1e7 + 10.0;
    CHECK(made(s) == (miss < 1e-7 ? Sides{1e7} : none));
  }
}

// At most 1000 rows of the column and 1000 entries of the row.
TEST(dual_equations_sizes) {
  for (const int rows : {2, 1000, 1001}) {
    Sys s = lock(1.0, 0.0, kInf);
    for (int i = 2; i < rows; ++i) s.row(-kInf, 10.0 + i, {{kY, 1.0}, {kZ, 3.0}, {kX, 1.0}});
    const Run r = run(s, step_only(1));
    CHECK_EQ(r.st().dual_eq, rows <= 1000 ? 1 : 0);
  }
  for (const int entries : {2, 1000, 1001}) {
    Sys s = lock(1.0, 0.0, kInf);
    for (int k = 2; k < entries; ++k) {
      const int x = s.col(0.0, 1.0, true, -1.0);
      s.rows[kLow].a.push_back({x, -1.0});
    }
    const Run r = run(s, step_only(1));
    CHECK_EQ(r.st().dual_eq, entries <= 1000 ? 1 : 0);
  }
}

// The guard for the objective: the row may go out through any of its columns, and the cost of that column over its
// coefficient times the row's magnitudes then stands in the objective. y + a e >= side + x with a slack e in [0, 1]; the
// line is 1e-6 x 2^49 = 5.6295e8 here.
TEST(dual_equations_objective_guard) {
  const auto elastic = [](double side, double a, double cost) {
    Sys s = lock(0.0, 0.0, side + 5.0);  // (the other row's y goes beyond: not for the move up)
    s.rows[kLow] = {side, kInf, {{kY, 1.0}, {kX, -1.0}, {s.col(0.0, 1.0, false, cost), a}}};
    s.rows[kHigh].ub = side + 10.0;
    return s;
  };
  const double big = 1048576.0;  // 2^20: a slack of cost 536.87 is at the line
  struct Case {
    double side, a, cost;
    bool made;
  };
  for (const Case& c : {Case{big, 1.0, 536.0, true}, Case{big, 1.0, 538.0, false}, Case{big, 2.0, 1072.0, true},
                        Case{big, 2.0, 1076.0, false}, Case{big, 0.5, 268.0, true}, Case{big, 0.5, 269.0, false},
                        Case{616961988.0, 1.0, 3711.0, false}, Case{1.0, 1.0, 3711.0, true}}) {
    Sys s = elastic(c.side, c.a, c.cost);
    const Run r = run(s, step_only(1));
    CHECK_EQ(r.st().dual_eq, c.made ? 1 : 0);
    CHECK_EQ(r.st().dual_eq_kept_cost > 0, !c.made);
    CHECK_EQ(r.st().dual_eq_kept_side, 0);
    CHECK(made(s) == (c.made ? Sides{c.side} : Sides{}));
    // A kept row does not count for the share either.
    CHECK_EQ(run(s, step_only(2)).st().dual_eq_round, c.made ? 1 : 0);
    // Off with MILP_PRESOLVE_OFF=magnitude; and the input's own products raise the line.
    PresolveOptions o = step_only(1);
    o.magnitude_guard = false;
    CHECK_EQ(run(s, o).st().dual_eq, 1);
    s.col(0.0, 1e7, true, 1e6);
    CHECK_EQ(run(s, step_only(1)).st().dual_eq, 1);
  }
}

// The guard for the row's side: a column fixed at 7e7 has left it with the rounding of a product of 2e9, which nothing in
// the rest of the row shows. Here the exact side is 1.2e-8 further in than the stored one (a stored side that is too far in
// goes out by itself: fix_side_exact). With a product that is exact, or a small one, the row is taken.
TEST(dual_equations_side_guard) {
  struct Case {
    double a, value;
    bool made;
  };
  for (const Case& c : {Case{28.035882003982913, 71337152.3, false}, Case{28.0, 71337152.0, true},
                        Case{28.035882003982913, 1.5, true}}) {
    for (const bool as_le : {false, true}) {
      Sys s = lock(1.0, 0.0, kInf);
      s.rows[kLow].a.push_back({s.col(c.value, c.value, false, 0.0), c.a});
      s.rows[kLow].lb = 1.0 + c.a * c.value;
      if (as_le) turn(s, kLow);
      for (const int level : {1, 2}) {
        PresolveOptions o = step_only(level);
        o.fixed_side_exact = 0;  // (it would put the side back to its exact value after the fixing)
        const Run r = run(s, o);
        CHECK_EQ(r.st().dual_eq, c.made ? 1 : 0);
        CHECK_EQ(r.st().dual_eq_round, c.made ? 1 : 0);  // a kept row does not count for the share either
        CHECK_EQ(r.st().dual_eq_kept_side > 0, !c.made && level == 1);
        CHECK_EQ(r.st().dual_eq_kept_cost, 0);
      }
    }
  }
}

// The two guards at the models they come from (T-1416): cases 11224 of scaled_tight_row and 10982 of scaled_one_lock, both
// with seed 14160102. Without them the answers were 54.05015842 and -12.14957894.
namespace {

const char* const kCase11224 = R"(NAME
ROWS
 N  OBJ
 L  r0
 L  r1
 G  r2
 L  link3
COLUMNS
    xj2  OBJ  8.569289780003952e-08
    xj2  r0  -1
    xj2  link3  1
    xk2  OBJ  8.241364937780853e-08
    xk2  r0  -0.0017417545698748846
    xw2  OBJ  3711.2397687437815
    xw2  r0  -1
    fy1  r1  1
    fy1  r2  1
    MARKER0  'MARKER'  'INTORG'
    fb1  OBJ  -9.083057548983676
    fb1  r1  0.03814950294959798
    fb1  link3  561115347.1815771
    MARKER1  'MARKER'  'INTEND'
    fw1  OBJ  0.02106819816713676
    fw1  r2  0.018389495054251987
RHS
    RHS  r0  -616961988.2206719
    RHS  r1  3555043.326302431
    RHS  r2  3555044.3568225764
    RHS  link3  616961988.2142242
BOUNDS
 UP BND  xj2  616961988.2143043
 UP BND  xk2  3246.854567695541
 UP BND  xw2  1
 LO BND  fy1  3555043.2342296503
 UP BND  fy1  3555046.3219645685
 BV BND  fb1
 UP BND  fw1  543.7887212508218
ENDATA
)";

const char* const kCase10982 = R"(NAME
ROWS
 N  OBJ
 L  r0
 L  r1
 L  r2
 L  r3
 L  r4
 G  r5
 L  r6
 G  r7
 L  r8
 L  r9
 G  r10
 L  r11
 G  r12
 G  r13
 L  r14
 L  link15
COLUMNS
    MARKER0  'MARKER'  'INTORG'
    z0  OBJ  1
    z0  r0  -8
    z0  r2  -140.17941001991457
    z0  r3  -4
    z0  r13  1
    z0  r14  8
    z1  OBJ  7
    z1  r1  -8
    z1  r7  -28960.134414507345
    z1  r9  -4.8
    z1  r13  1
    z1  r14  7
    z2  OBJ  2
    z2  r13  1
    z2  r14  9
    z2  link15  2.943407827554356
    MARKER1  'MARKER'  'INTEND'
    x0  OBJ  2.1077241574525934e-06
    x0  r0  1.405149438301729e-06
    x0  r12  5.015081261549091e-06
    x1  OBJ  0.5
    x1  r1  1
    x1  r4  21.026911502987183
    x1  r12  3.5690732422099845
    x2  OBJ  -3
    x2  r2  28.035882003982913
    x2  r4  -28.035882003982913
    x2  r12  3.5690732422099845
    x2  link15  1
    x3  OBJ  2
    x3  r3  1
    x3  r4  -21.026911502987183
    x3  r10  -7590.374975483873
    x3  r12  3.5690732422099845
    w0  r4  3.2712513261486665e-05
    w0  r5  0.18059037672633488
    w0  r6  -2.3336175588725455e-06
    w0  r10  -0.017713032321215932
    e0  OBJ  101.98848362453101
    e0  r4  -0.08935428414570297
    w1  OBJ  0.00028953081353325945
    w1  r7  5.589900851376571
    w1  r8  0.0011581232541330378
    w1  r9  0.0011581232541330378
    w1  r10  -4.39529488334868
    w2  r10  -7590.374975483873
    w2  r11  -1
    e2  OBJ  1.4263570520957834e-05
    e2  r10  0.009022154061943984
RHS
    RHS  OBJ  -214011441.94291404
    RHS  r2  1999999859.82059
    RHS  r4  -1999999816.8311481
    RHS  r5  1104052.6886544134
    RHS  r6  3.133255631507471
    RHS  r7  36261.92844690862
    RHS  r8  8.71279560955563
    RHS  r9  8.71279560955563
    RHS  r10  5137.604709969166
    RHS  r11  20.400000000000002
    RHS  r12  254607512.73027688
    RHS  r13  1
    RHS  r14  9
    RHS  link15  71337152.85698956
BOUNDS
 BV BND  z0
 BV BND  z1
 BV BND  z2
 UP BND  x0  5693344.623664257
 UP BND  x1  8
 LO BND  x2  71337147.85703765
 UP BND  x2  71337152.85703765
 MI BND  w0
 UP BND  w0  8598985.841187917
 UP BND  e0  156.8804577868198
 LO BND  w1  6487.043225100987
 MI BND  w2
 UP BND  w2  5.5
 UP BND  e2  841304.074766419
ENDATA
)";

}  // namespace

TEST(dual_equations_case_objective) {
  const Model m = read_mps_string(kCase11224);
  for (const int level : {0, 1, 2}) CHECK_NEAR(best(m, level), 54.04989162, 2e-6 * 54.05);
  PresolveOptions o;
  o.dual_eq = 1;
  const Run r = run(m, o);
  CHECK(r.st().dual_eq_kept_cost > 0);
}

TEST(dual_equations_case_side) {
  const Model m = read_mps_string(kCase10982);
  for (const char* exact : {"1", "0"}) {
    const milp_test::ScopedEnv env("MILP_SIDE_EXACT", exact);
    for (const int level : {0, 1, 2}) CHECK_NEAR(best(m, level), -12.14972756, 2e-6 * 12.15);
  }
  PresolveOptions o;
  o.dual_eq = 1;
  o.side_exact = true;
  const Run r = run(m, o);
  CHECK(r.st().dual_eq_kept_side > 0);
}

// ---- The share of rows from which 2 acts.

namespace {

// Two integer columns wanted large in a knapsack: a row that no step touches. twice: the row twice, one of which
// PresolveOptions::parallel_rows takes out.
void pads(Sys& s, int rows, bool twice = false) {
  for (int i = 0; i < rows; ++i) {
    const int p = s.col(0.0, 5.0, true, -1.0), q = s.col(0.0, 5.0, true, -1.0);
    for (int t = 0; t < (twice ? 2 : 1); ++t) s.row(-kInf, 11.0, {{p, 2.0}, {q, 3.0}});
  }
}

// The shape once more, on columns of its own; locks: how many parallel rows keep y from falling.
void add_lock(Sys& s, int locks = 1) {
  const int y = s.col(0.0, kInf, false, 1.0), x = s.col(0.0, 8.0, true, -1.0), z = s.col(0.0, 3.0, true, -1.0);
  for (int t = 1; t <= locks; ++t) s.row(t, kInf, {{y, 4.0 * t}, {x, -1.0 * t}});
  s.row(-kInf, 10.0, {{y, 1.0}, {z, 3.0}});
}

}  // namespace

TEST(dual_equations_share) {
  for (const int rows : {20, 21, 200}) {
    Sys s = lock(1.0, 0.0, kInf);
    pads(s, rows - 2);
    const Run off = run(s, step_only(0)), one = run(s, step_only(1)), two = run(s, step_only(2));
    CHECK_EQ(off.q().num_rows(), rows);
    CHECK_EQ(off.st().dual_eq_work, 0);
    CHECK_EQ(one.st().dual_eq, 1);
    CHECK_EQ(one.st().dual_eq_round, 1);
    CHECK(one.st().dual_eq_work > 0);
    if (rows == 20) {
      CHECK_EQ(two.st().dual_eq, 1);
      CHECK_EQ(two.st().dual_eq_round, 1);
      CHECK(same_problem(two.q(), one.q()));
      CHECK_EQ(two.work - one.work, two.st().dual_eq_work - one.st().dual_eq_work);  // the first pass, once
      CHECK(two.st().dual_eq_work > one.st().dual_eq_work);
    } else {
      CHECK_EQ(two.st().dual_eq, 0);
      CHECK_EQ(two.st().dual_eq_round, 0);
      CHECK(same_problem(two.q(), off.q()));
      CHECK(two.st().dual_eq_work > 0);
      CHECK_EQ(two.work - off.work, two.st().dual_eq_work);  // what it looked at is in the work count, and nothing else
    }
  }
}

// A row that keeps two columns counts once: 1 of 21 rows, not 2.
TEST(dual_equations_share_counts_rows) {
  for (const int rows : {20, 21}) {
    Sys s = lock(1.0, -kInf, kInf);  // (without lower bounds: with two such columns the tight row implies neither's)
    const int w = s.col(-kInf, kInf, false, 0.75);
    s.rows[kLow].a.push_back({w, 3.0});
    s.rows[kHigh].a.push_back({w, 1.0});
    pads(s, rows - 2);
    const Run two = run(s, step_only(2));
    CHECK_EQ(two.st().dual_eq, rows == 20 ? 1 : 0);
    CHECK_EQ(run(s, step_only(1)).st().dual_eq, 1);
  }
}

// Rows that other steps take out count no longer: 1 of 22 rows in the first round, 1 of 12 in the second.
TEST(dual_equations_share_in_round_two) {
  Sys s = lock(1.0, 0.0, kInf);
  pads(s, 10, true);
  PresolveOptions o = step_only(2);
  CHECK_EQ(run(s, o).st().dual_eq, 0);
  o.parallel_rows = true;
  const Run r = run(s, o);
  CHECK_EQ(r.st().dual_eq, 1);
  CHECK_EQ(r.st().dual_eq_round, 2);
  CHECK(equations(r) == Sides{1.0});
  CHECK_EQ(r.q().num_rows(), 12);
}

// Once it acts it does so in every later round, whatever the share: 2 of 40 rows, then 1 of 39, which alone would not do.
TEST(dual_equations_share_stays) {
  for (const int first : {2, 0}) {
    Sys s;
    for (int t = 0; t < first; ++t) add_lock(s);
    add_lock(s, 2);
    pads(s, 37 - 2 * first);
    REQUIRE(static_cast<int>(s.rows.size()) == 40);
    PresolveOptions o = step_only(2);
    o.parallel_rows = true;
    const Run r = run(s, o);
    CHECK_EQ(r.st().dual_eq, first ? 3 : 0);
    CHECK_EQ(r.st().dual_eq_round, first ? 1 : 0);
  }
}

// ---- Limits.

// A stop in either pass: what is done stands, and the presolved model has the model's optimum.
TEST(dual_equations_stop) {
  constexpr int kBlocks = 500;
  Sys s;
  for (int t = 0; t < kBlocks; ++t) add_lock(s);
  const Model m = s.model();
  const Run whole = run(m, step_only(2));
  CHECK_EQ(whole.st().dual_eq, kBlocks);
  CHECK(!whole.st().stopped);
  const double want = best_through(m, whole);
  std::set<long long> counting, making;  // rows made equations by the runs that were stopped in each pass
  for (long long n = 0; n <= whole.work + 500; n += 500) {
    const work::StopScope stop(work::now() + n);
    const Run r = run(m, step_only(2));
    REQUIRE(r.status == PresolveStatus::Reduced);
    CHECK(r.st().stopped || r.st().dual_eq == kBlocks);
    CHECK_EQ(static_cast<long long>(equations(r).size()), r.st().dual_eq);
    if (r.st().stopped_step != 5 && r.st().stopped_step != 6) continue;
    CHECK(r.st().stopped);
    (r.st().stopped_step == 5 ? counting : making).insert(r.st().dual_eq);
  }
  CHECK(counting == std::set<long long>{0});
  CHECK(making.size() >= 2);
  CHECK(!making.empty() && *making.rbegin() > 0 && *making.rbegin() < kBlocks);
  {  // the last of them solved: part of the rows are equations, the others are as they were
    Run part;
    for (long long n = whole.work; n >= 0 && (part.st().stopped_step != 6 || part.st().dual_eq == 0); n -= 500) {
      const work::StopScope stop(work::now() + n);
      part = run(m, step_only(2));
    }
    REQUIRE(part.st().stopped_step == 6);
    CHECK_NEAR(best_through(m, part), want, 1e-6 * std::abs(want));
  }
  {  // without MILP_PRESOLVE_DEADLINE nobody looks at the work stop
    const work::StopScope stop(work::now());
    PresolveOptions o = step_only(2);
    o.deadline = 0;
    CHECK_EQ(run(m, o).st().dual_eq, kBlocks);
  }
  {  // the caller's stop flag
    std::atomic<bool> flag{true};
    PresolveOptions o = step_only(2);
    o.stop = &flag;
    CHECK_EQ(run(m, o).st().dual_eq, 0);
  }
}

// Each pass ends after 20 x nonzeros + 1,000,000 entries: 2 blocks of 1000 columns in two dense rows would be 2 million.
TEST(dual_equations_cap) {
  for (const bool first : {true, false}) {  // the row to take: before the blocks, and behind them
    Sys s;
    if (first) add_lock(s);
    for (int b = 0; b < 2; ++b) {
      Terms a;
      for (int k = 0; k < 1000; ++k) a.push_back({s.col(0.0, kInf, false, 1.0), 1.0});
      s.row(1.0, kInf, a), s.row(-kInf, 900.0, a);
    }
    if (!first) add_lock(s);
    const long long cap = 20 * (4000 + 4) + 1000000;
    for (const int level : {1, 2}) {
      const Run r = run(s, step_only(level));
      REQUIRE(r.status == PresolveStatus::Reduced);
      CHECK_EQ(r.st().dual_eq, first ? 1 : 0);
      const long long passes = r.st().rounds + (level == 2 && first ? 1 : 0);
      CHECK(r.st().dual_eq_work >= cap);
      CHECK(r.st().dual_eq_work <= passes * (cap + 2100));
    }
  }
}

// ---- What switches it off.

TEST(dual_equations_from_env) {
  const auto level = [](const char* value, const char* off) {
    const milp_test::ScopedEnv env("MILP_PRESOLVE_DUAL_EQ", value);
    const milp_test::ScopedEnv parts("MILP_PRESOLVE_OFF", off);
    return PresolveOptions::from_env().dual_eq;
  };
  CHECK_EQ(level(nullptr, nullptr), 0);
  CHECK_EQ(level("", nullptr), 0);
  CHECK_EQ(level("0", nullptr), 0);
  CHECK_EQ(level("1", nullptr), 1);
  CHECK_EQ(level("2", nullptr), 2);
  CHECK_EQ(level("9", nullptr), 2);
  CHECK_EQ(level("-1", nullptr), 0);
  CHECK_EQ(level("2", "probing"), 2);
  CHECK_EQ(level("2", "dual_eq"), 0);
  CHECK_EQ(level("2", "probing,dual_eq"), 0);
  CHECK_EQ(level("2", "all"), 0);
}

namespace {

SolveResult solve_with(const Sys& s, const char* value, const char* off, bool presolve) {
  const milp_test::ScopedEnv env("MILP_PRESOLVE_DUAL_EQ", value);
  const milp_test::ScopedEnv parts("MILP_PRESOLVE_OFF", off);
  SolverParams p = quiet();
  p.presolve = presolve;
  return solve(s.model(), p);
}

// y between a flow and its setup, x <= 4 y, y <= 2 u (T-1222's shape): with y = x / 4 two rows become one.
Sys setups(int blocks) {
  Sys s;
  Terms demand, open;
  for (int t = 0; t < blocks; ++t) {
    const int y = s.col(0.0, 2.0, false, 0.0), x = s.col(0.0, kInf, false, 0.5 + 0.25 * (t % 3)), u = s.col(0.0, 1.0, true, 3.0 + t % 4);
    s.row(0.0, kInf, {{y, 4.0}, {x, -1.0}});
    s.row(-kInf, 0.0, {{y, 1.0}, {u, -2.0}});
    demand.push_back({x, 1.0}), open.push_back({u, 1.0});
  }
  s.row(3.0 * blocks, kInf, demand);
  s.row(-kInf, blocks - 1.0, open);
  return s;
}

}  // namespace

TEST(dual_equations_switched_off) {
  const Sys s = setups(6);
  const SolveResult base = solve_with(s, nullptr, nullptr, true), on = solve_with(s, "2", nullptr, true);
  CHECK(base.status == Status::Optimal && on.status == Status::Optimal);
  CHECK_NEAR(on.objective, base.objective, 1e-6 * std::abs(base.objective));
  CHECK(on.stats.presolve.rows < base.stats.presolve.rows);
  const auto same = [](const SolveResult& a, const SolveResult& b) {
    CHECK(a.status == b.status);
    CHECK(a.objective == b.objective);
    CHECK(a.x == b.x);
    CHECK_EQ(a.stats.presolve.ran, b.stats.presolve.ran);
    CHECK_EQ(a.stats.presolve.rows, b.stats.presolve.rows);
    CHECK_EQ(a.stats.presolve.cols, b.stats.presolve.cols);
    CHECK_EQ(a.stats.presolve.nnz, b.stats.presolve.nnz);
    CHECK_EQ(a.stats.work, b.stats.work);
    CHECK_EQ(a.stats.nodes, b.stats.nodes);
  };
  same(solve_with(s, "0", nullptr, true), base);
  // Its own part, the dual fixing that it belongs to, and no presolve at all.
  for (const char* off : {"dual_eq", "dual", "probing,dual"}) {
    same(solve_with(s, "2", off, true), solve_with(s, nullptr, off, true));
  }
  const SolveResult none = solve_with(s, "2", nullptr, false);
  CHECK(!none.stats.presolve.ran);
  same(none, solve_with(s, nullptr, nullptr, false));
}

// ---- Around it: a start, and an LP's duals.

// A start that does not have the rows tight is as good as any other.
TEST(dual_equations_loose_start) {
  const Sys s = setups(6);
  const Model m = s.model();
  const double want = best(m, 0);
  // u = 1 in five blocks, 2 units of slack in each of their rows x <= 4 y: a feasible point, and not the best one.
  std::vector<double> x(s.cols.size(), 0.0);
  const double flow[6] = {4.0, 4.0, 4.0, 4.0, 2.0, 0.0};
  for (size_t t = 0; t < 6; ++t) {
    x[3 * t] = flow[t] > 0.0 ? std::min(2.0, flow[t] / 4.0 + 0.5) : 0.0, x[3 * t + 1] = flow[t], x[3 * t + 2] = flow[t] > 0.0 ? 1.0 : 0.0;
  }
  REQUIRE(m.violation(x).max() == 0.0);
  double value = 0.0;
  for (size_t j = 0; j < x.size(); ++j) value += m.obj[j] * x[j];
  CHECK(value > want + 1e-6);
  for (const char* level : {"0", "1", "2"}) {
    const milp_test::ScopedEnv env("MILP_PRESOLVE_DUAL_EQ", level);
    SolverParams p = quiet();
    p.trace_incumbents = true;
    const SolveResult r = solve(m, p, x);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, want, 1e-6 * std::abs(want));
    CHECK(m.violation(r.x).max() <= 1e-6);
    REQUIRE(!r.incumbent_trace.empty());
    CHECK(r.incumbent_trace.front().source == "start");
  }
}

// LPs whose rows have the shape: the objective, the point and the duals of the LP as it was read.
TEST(dual_equations_lp_duals) {
  std::mt19937 rng(1423);
  const auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  const int runs = milp_test::sanitized_count(200, 10);
  long long made = 0;
  int optimal = 0;
  for (int it = 0; it < runs; ++it) {
    Sys s;
    Terms demand;
    const int blocks = uni(2, 8);
    for (int t = 0; t < blocks; ++t) {
      const int up = uni(0, 2) ? 1 : -1;  // y falls, or its mirror image rises
      const double a = uni(1, 8) * 0.5, low = uni(-2, 1);
      const double ylb = uni(0, 2) == 0 ? -kInf : low / a, yub = uni(0, 1) ? kInf : 30.0 / a;
      const int y = s.col(up > 0 ? ylb : -yub, up > 0 ? yub : -ylb, false, up * 0.25 * uni(0, 4));
      const double xub = uni(0, 1) ? kInf : uni(5, 12);  // (drawn one by one: compilers differ in the order of arguments)
      const int x = s.col(0.0, xub, false, uni(-2, 6)), u = s.col(0.0, 4.0, false, uni(0, 9));
      s.row(low, kInf, {{y, up * a}, {x, -1.0}});
      if (uni(0, 1)) turn(s, static_cast<int>(s.rows.size()) - 1);
      s.row(-kInf, 1.0, {{y, static_cast<double>(up)}, {u, -2.0}});
      demand.push_back({x, 1.0});
    }
    s.row(0.5 * uni(1, 4) * blocks, kInf, demand);
    const Model m = s.model();
    SolverParams p = quiet();
    p.duals = 1;
    SolveResult base;
    for (const char* level : {"0", "1", "2"}) {
      const milp_test::ScopedEnv env("MILP_PRESOLVE_DUAL_EQ", level);
      const SolveResult r = solve(m, p);
      if (level[0] == '0') base = r;
      CHECK(r.status == base.status);
      if (r.status != Status::Optimal) continue;
      CHECK_NEAR(r.objective, base.objective, 1e-6 * std::max(1.0, std::abs(base.objective)));
      REQUIRE(r.has_duals);
      CHECK(milp_test::check_lp_duals(m, r.x, r.row_dual).ok());
      optimal += level[0] == '2';
    }
    PresolveOptions o;
    o.dual_eq = 2;
    made += run(m, o).st().dual_eq;
  }
  std::printf("  %d LPs, %d optimal; rows made equations %lld\n", runs, optimal, made);
  CHECK(optimal > runs / 2);
  CHECK(made > runs / 2);
}
