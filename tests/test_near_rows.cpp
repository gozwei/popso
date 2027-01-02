// MILP_NEAR_ROWS (T-1417; opt-in): rows that hold the same entries in all columns but one bound that column
// (presolve/near_rows.hpp). Its shapes and what it must leave alone, random systems against a plain comparison of all pairs,
// small models against every point they have (with the control that a bound one step too far is seen), pairs that exclude a
// value by a hair, the limits, and the presolve and the solver around it.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/presolve/merge_items.hpp"
#include "milp/presolve/near_rows.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Outcome = NearRowsResult::Outcome;
using Terms = std::vector<std::pair<int, double>>;
using Interval = std::pair<double, double>;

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

  int col(double lb = 0.0, double ub = 1.0, bool integer = true, double cost = 0.0) {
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

MipProblem problem(const Sys& s) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(s.model(), &p));
  return p;
}

NearRowsResult run(const Sys& s, const NearRowsOptions& o = {}) { return near_rows(problem(s), o); }

// The bounds of column j after the step: its own where nothing was found.
Interval bounds_of(const Sys& s, const NearRowsResult& r, int j) {
  for (const NearRowBound& b : r.found) {
    if (b.col == j) return {b.lb, b.ub};
  }
  return {s.cols[static_cast<size_t>(j)].lb, s.cols[static_cast<size_t>(j)].ub};
}
Interval bounds_of(const Sys& s, int j) { return bounds_of(s, run(s), j); }

// Two continuous columns and an integer one, column 2. The rows of the tests are over f = x + 2 y.
constexpr int kZ = 2;
Sys base(double lb, double ub) {
  Sys s;
  s.col(-1e9, 1e9, false), s.col(-1e9, 1e9, false), s.col(lb, ub);
  return s;
}
// q (f + c z).
Terms near(double c, double q = 1.0) {
  Terms t{{0, q}, {1, 2.0 * q}};
  if (c != 0.0) t.push_back({kZ, c * q});
  return t;
}

// The pair of neos-5157194-moruya: f >= kLow, f + kBig z <= kLow + kBig - gap.
constexpr double kLow = 61968465.748, kBig = 128837387.1;
Sys thin_pair(double gap) {
  Sys s = base(0.0, 1.0);
  s.row(kLow, kInf, near(0.0));
  s.row(-kInf, std::round((kLow + kBig - gap) * 1e6) / 1e6, near(kBig));
  return s;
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

// The calls of near_rows() during f.
long long runs(const std::function<void()>& f) {
  const long long before = near_rows_runs();
  f();
  return near_rows_runs() - before;
}

// ---- Random systems, in whole multiples of a unit, so that the reference has no rounding.

struct Grid {
  struct Col {
    long long lb = 0, ub = 1, cost = 0;  // whole numbers
    bool integer = true;
  };
  struct Row {
    bool has_lo = false, has_up = false;
    long long lo = 0, up = 0;
    std::vector<long long> a;  // by column
  };
  long long unit = 1;  // of the rows' numbers
  std::vector<Col> cols;
  std::vector<Row> rows;

  double real(long long v) const { return static_cast<double>(v) / static_cast<double>(unit); }
  Sys sys() const {
    Sys s;
    for (const Col& c : cols) {
      s.col(static_cast<double>(c.lb), static_cast<double>(c.ub), c.integer, static_cast<double>(c.cost));
    }
    for (const Row& r : rows) {
      Terms t;
      for (size_t j = 0; j < cols.size(); ++j) {
        if (r.a[j] != 0) t.push_back({static_cast<int>(j), real(r.a[j])});
      }
      s.row(r.has_lo ? real(r.lo) : -kInf, r.has_up ? real(r.up) : kInf, std::move(t));
    }
    return s;
  }
};

struct Picker {
  std::mt19937 rng;
  long long operator()(long long lo, long long hi) {  // the same numbers with every compiler
    return lo + static_cast<long long>(rng() % static_cast<unsigned long long>(hi - lo + 1));
  }
  bool one_in(int n) { return (*this)(1, n) == 1; }
};

// A number of the rows. kind 0: a small whole one; 1: with a fraction; 2: 1e5 to 1e8 with three decimals.
long long number(Picker& pick, int kind, long long unit) {
  long long v = 0;
  if (kind == 0) v = pick(1, 9) * unit;
  if (kind == 1) v = pick(1, 10 * unit - 1);
  if (kind == 2) v = pick(100'000, pick(0, 2) == 0 ? 1'000'000 : pick(0, 1) ? 10'000'000 : 100'000'000) * unit +
                     pick(0, 999) * unit / 1000;
  return pick.one_in(3) ? -v : v;
}

// T-1408's neartest.py: one or two groups of rows over a common part of 2 to 4 columns, each of them that part times 1, -1,
// 2, 1/2 or -3, with a column of its own, another coefficient on one of the part, or neither. The sides lie at a point, moved
// by a slack of up to 5, often of 0.001 or 0.028, so that a value of the own column is often impossible by that little.
Grid random_grid(Picker& pick, long long unit, int kinds) {
  Grid g;
  g.unit = unit;
  const int n = static_cast<int>(pick(3, 4)), own = static_cast<int>(pick(1, 2));
  for (int k = 0; k < n; ++k) {
    const long long lb = pick.one_in(4) ? -1 : 0;
    g.cols.push_back({lb, lb + pick(1, 3), pick(-9, 9), true});
  }
  for (int k = 0; k < own; ++k) {
    const long long lb = pick.one_in(5) ? -2 : 0, wide = pick(0, 4);
    g.cols.push_back({lb, lb + (wide < 3 ? 1 : wide == 3 ? 2 : 5), pick(-40, 40), true});
  }
  const bool real = pick.one_in(3);  // a continuous column in the common part, the last one
  if (real) g.cols.push_back({pick.one_in(2) ? -5 : 0, 10, pick(-9, 9), false});
  std::vector<long long> at;
  for (const Grid::Col& c : g.cols) at.push_back(pick(c.lb, c.ub));
  for (int group = static_cast<int>(pick(1, 2)); group > 0; --group) {
    const int kind = static_cast<int>(std::min<long long>(pick(0, kinds), kinds - 1));
    std::vector<int> part;
    for (int j = 0; j < static_cast<int>(g.cols.size()); ++j) {
      if (j < n || j >= n + own) part.push_back(j);
    }
    for (size_t k = part.size(); k > 1; --k) std::swap(part[k - 1], part[static_cast<size_t>(pick(0, static_cast<long long>(k) - 1))]);
    part.resize(static_cast<size_t>(pick(2, static_cast<long long>(part.size()))));
    std::vector<long long> f(g.cols.size(), 0);
    for (int j : part) f[static_cast<size_t>(j)] = number(pick, kind, unit);
    for (int r = static_cast<int>(pick(2, 4)); r > 0; --r) {
      Grid::Row row;
      row.a = f;
      const long long how = pick(0, 19);
      if (how < 13) row.a[static_cast<size_t>(pick(n, n + own - 1))] = number(pick, kind, unit);
      if (how >= 13 && how < 16) row.a[static_cast<size_t>(part[static_cast<size_t>(pick(0, static_cast<long long>(part.size()) - 1))])] += number(pick, kind, unit);
      long long act = 0;
      for (size_t j = 0; j < at.size(); ++j) act += row.a[j] * at[j];
      const long long slacks[] = {0, 0, unit / 1000, unit / 1000, 28 * unit / 1000, 28 * unit / 1000, unit / 2, unit, 5 * unit,
                                  -unit / 1000, -28 * unit / 1000, 100'000 * unit};
      const long long slack = pick.one_in(10) ? pick(-3, 3) * unit : slacks[pick(0, 11)], side = pick(0, 99);
      row.has_lo = side >= 42, row.has_up = side < 42 || side >= 84;
      row.lo = side < 84 ? act - slack : side < 92 ? act : act - std::abs(slack);
      row.up = side < 84 ? act + slack : side < 92 ? act : act + pick(1, 9) * unit;
      const long long q = pick(0, 9);  // half, twice and -3 times; else 1 or -1
      bool even = row.lo % 2 == 0 && row.up % 2 == 0;
      for (long long v : row.a) even = even && v % 2 == 0;
      if (q != 0 || even) {
        const auto times = [q](long long v) { return q == 0 ? v / 2 : q == 1 ? 2 * v : q == 2 ? -3 * v : q < 5 ? -v : v; };
        for (long long& v : row.a) v = times(v);
        row.lo = times(row.lo), row.up = times(row.up);
        if (times(1) < 0) std::swap(row.lo, row.up), std::swap(row.has_lo, row.has_up);
      }
      if (std::any_of(row.a.begin(), row.a.end(), [](long long v) { return v != 0; })) g.rows.push_back(std::move(row));
    }
  }
  for (size_t k = g.rows.size(); k > 1; --k) std::swap(g.rows[k - 1], g.rows[static_cast<size_t>(pick(0, static_cast<long long>(k) - 1))]);
  return g;
}

// f(point) for every point of the integer columns for which the rows hold within tol (of the rows' own units), with the
// interval that they and its bounds leave to the continuous column, if there is one.
template <class F>
void each_point(const Grid& g, double tol, F f) {
  const size_t n = g.cols.size(), whole = g.cols.back().integer ? n : n - 1;
  std::vector<long long> x;
  for (size_t j = 0; j < whole; ++j) x.push_back(g.cols[j].lb);
  const double t = tol * static_cast<double>(g.unit);
  for (;;) {
    double low = whole < n ? static_cast<double>(g.cols[whole].lb) - tol : 0.0;
    double top = whole < n ? static_cast<double>(g.cols[whole].ub) + tol : 0.0;
    bool ok = true;
    for (const Grid::Row& r : g.rows) {
      long long act = 0;
      for (size_t j = 0; j < whole; ++j) act += r.a[j] * x[j];
      const double k = whole < n ? static_cast<double>(r.a[whole]) : 0.0;
      if (k == 0.0) {
        ok = ok && !(r.has_lo && static_cast<double>(r.lo - act) > t) && !(r.has_up && static_cast<double>(act - r.up) > t);
        continue;
      }
      const double a = (static_cast<double>(r.lo - act) - t) / k, b = (static_cast<double>(r.up - act) + t) / k;
      if (k > 0 ? r.has_lo : r.has_up) low = std::max(low, k > 0 ? a : b);
      if (k > 0 ? r.has_up : r.has_lo) top = std::min(top, k > 0 ? b : a);
    }
    if (ok && low <= top) f(x, low, top);
    size_t j = 0;
    while (j < whole && x[j] == g.cols[j].ub) x[j] = g.cols[j].lb, ++j;
    if (j == whole) return;
    ++x[j];
  }
}

// The least cost of these points; infinite without one.
double least_cost(const Grid& g, double tol) {
  double best = kInf;
  each_point(g, tol, [&](const std::vector<long long>& x, double low, double top) {
    double z = 0.0;
    for (size_t j = 0; j < x.size(); ++j) z += static_cast<double>(g.cols[j].cost * x[j]);
    if (x.size() < g.cols.size()) {
      const auto c = static_cast<double>(g.cols.back().cost);
      z += c >= 0.0 ? c * low : c * top;
    }
    best = std::min(best, z);
  });
  return best;
}

// The points that the bounds found cut off.
long long cut_points(const Grid& g, const NearRowsResult& r) {
  long long cut = 0;
  each_point(g, 0.5e-6, [&](const std::vector<long long>& x, double, double) {
    cut += std::any_of(r.found.begin(), r.found.end(), [&x](const NearRowBound& b) {
      const auto v = static_cast<double>(x[static_cast<size_t>(b.col)]);
      return v < b.lb || v > b.ub;
    });
  });
  return cut;
}

// The bounds of column z by the definition: every pair of rows, in whole numbers. False: a pair is so near the tolerance
// that rounding may decide it.
bool pair_bounds(const Grid& g, size_t z, long long* lb, long long* ub) {
  *lb = g.cols[z].lb, *ub = g.cols[z].ub;
  for (const Grid::Row& u : g.rows) {
    for (const Grid::Row& l : g.rows) {
      if (&u == &l) continue;
      long long a = 0, b = 0;  // the first entries of what is left: f = u / a = l / b
      bool same = true;
      for (size_t j = 0; j < g.cols.size() && same; ++j) {
        if (j == z) continue;
        same = (u.a[j] == 0) == (l.a[j] == 0);
        if (same && u.a[j] != 0) {
          if (a == 0) a = u.a[j], b = l.a[j];
          same = u.a[j] * b == l.a[j] * a;
        }
      }
      if (!same || a == 0 || !(a > 0 ? u.has_up : u.has_lo) || !(b > 0 ? l.has_lo : l.has_up)) continue;
      // d v <= room, times |a b|: violated at v if it is missed by more than 1e-6 |b| and 1e-6 |a| of the units.
      const long long sign = (a > 0) == (b > 0) ? 1 : -1;
      const long long d = (u.a[z] * b - l.a[z] * a) * sign, room = ((a > 0 ? u.up : u.lo) * b - (b > 0 ? l.lo : l.up) * a) * sign;
      if (d == 0) continue;
      const double tol = 1e-6 * static_cast<double>(g.unit) * static_cast<double>(std::abs(a) + std::abs(b));
      const auto excluded = [&](long long v) { return static_cast<double>(d * v - room) > tol; };
      for (long long v = *lb - 1; v <= *ub + 1; ++v) {
        const auto over = static_cast<double>(d * v - room);
        if (over != 0.0 && over > 0.5 * tol && over < 2.0 * tol) return false;
      }
      while (d > 0 && *ub >= g.cols[z].lb && excluded(*ub)) --*ub;
      while (d < 0 && *lb <= g.cols[z].ub && excluded(*lb)) ++*lb;
    }
  }
  return true;
}

}  // namespace

// The shapes that it reads, each with the bound worked out by hand.
TEST(near_rows_shapes) {
  {  // a column in two inequalities: f + 5 z <= 10 and f + 2 z >= 4 leave 3 z <= 6
    Sys s = base(0.0, 100.0);
    s.row(-kInf, 10.0, near(5.0)), s.row(4.0, kInf, near(2.0));
    const NearRowsResult r = run(s);
    CHECK(r.outcome == Outcome::Done && r.groups == 1 && r.members == 2 && r.fixed == 0 && !r.infeasible);
    REQUIRE(r.found.size() == 1);
    CHECK(r.found[0].col == kZ && r.found[0].lb == 0.0 && r.found[0].ub == 2.0);
    CHECK(r.found[0].upper == 0 && r.found[0].lower == 1);
    CHECK_NEAR(r.excess, 3.0 - 2e-6, 1e-9);  // at z = 3
    CHECK_NEAR(r.excess_col, 1.0 - 2e-6 / 3.0, 1e-9);
  }
  {  // in an equation and in an inequality: f + 5 z = 10 with f >= 3 from above, with f <= 4 from below
    Sys s = base(0.0, 100.0);
    s.row(10.0, 10.0, near(5.0)), s.row(3.0, kInf, near(0.0));
    CHECK(bounds_of(s, kZ) == Interval(0.0, 1.0));
    s.rows[1].lb = -kInf, s.rows[1].ub = 4.0;
    CHECK(bounds_of(s, kZ) == Interval(2.0, 100.0));
  }
  {  // in one row only, as in neos-5157194-moruya
    const Sys s = thin_pair(0.028);
    const NearRowsResult r = run(s);
    CHECK(bounds_of(s, r, kZ) == Interval(0.0, 0.0));
    CHECK_EQ(r.fixed, 1);
    CHECK_NEAR(r.excess, 0.028, 1e-5);
    CHECK(r.excess_col > 2.1e-10 && r.excess_col < 2.2e-10);
  }
  // Rows times -3 and other factors without rounding, each side then on the other end.
  for (const double q : {1.0, -1.0, 2.0, 0.5, -3.0}) {
    for (const double t : {1.0, -1.0, 2.0, 0.5, -3.0}) {
      Sys s = base(-100.0, 100.0);
      s.row(q > 0 ? -kInf : 10.0 * q, q > 0 ? 10.0 * q : kInf, near(5.0, q));
      s.row(t > 0 ? 4.0 * t : -kInf, t > 0 ? kInf : 4.0 * t, near(2.0, t));
      CHECK(bounds_of(s, kZ) == Interval(-100.0, 2.0));
      for (Sys::Row& r : s.rows) std::swap(r.lb, r.ub), r.lb = -r.lb, r.ub = -r.ub;  // -f: 3 z >= -6
      CHECK(bounds_of(s, kZ) == Interval(-2.0, 100.0));
    }
  }
  {  // a general integer with the bound 7, from above and from below
    Sys s = base(0.0, 100.0);
    s.row(0.0, kInf, near(0.0)), s.row(-kInf, 75.0, near(10.0));
    CHECK(bounds_of(s, kZ) == Interval(0.0, 7.0));
    s.rows[0] = {-kInf, 0.0, near(0.0)}, s.rows[1] = {65.0, kInf, near(10.0)};
    CHECK(bounds_of(s, kZ) == Interval(7.0, 100.0));
  }
  {  // two values that exclude each other: f + 5 z <= 3 wants 0 where f >= 0, f + 5 z >= 4 wants 1 where f <= 2
    Sys s = base(0.0, 1.0);
    s.row(0.0, 2.0, near(0.0)), s.row(-kInf, 3.0, near(5.0)), s.row(4.0, kInf, near(5.0));
    const NearRowsResult r = run(s);
    CHECK(r.infeasible && r.fixed == 0);
    CHECK(bounds_of(s, r, kZ) == Interval(1.0, 0.0));
  }
  {  // the column is the rows' first, or one of f's with two coefficients
    Sys s;
    s.col(0.0, 100.0), s.col(-1e9, 1e9, false), s.col(-1e9, 1e9, false);
    s.row(-kInf, 10.0, {{0, 5.0}, {1, 1.0}, {2, 3.0}}), s.row(4.0, kInf, {{1, 2.0}, {2, 6.0}});
    CHECK(bounds_of(s, 0) == Interval(0.0, 1.0));  // 5 z <= 10 - 2
    s.rows[1] = {8.0, kInf, {{0, 4.0}, {1, 2.0}, {2, 6.0}}};
    CHECK(bounds_of(s, 0) == Interval(0.0, 2.0));  // (5 - 2) z <= 10 - 4
  }
  {  // rows equal up to a factor are one row with the tightest sides: 2 f <= 18 stands for f <= 10, and 5 z >= 20 - 9
    Sys s = base(0.0, 100.0);
    s.row(-kInf, 10.0, near(0.0)), s.row(-kInf, 18.0, near(0.0, 2.0)), s.row(20.0, kInf, near(5.0));
    const NearRowsResult r = run(s);
    CHECK(bounds_of(s, r, kZ) == Interval(3.0, 100.0));
    CHECK_EQ(r.members, 2);
  }
  {  // a stored zero is no entry, and a bound that is no whole number is rounded inwards before it is compared
    Sys s = base(0.0, 100.0);
    s.row(-kInf, 10.0, near(5.0)), s.row(4.0, kInf, near(2.0));
    MipProblem p = problem(s);
    p.col_ub[kZ] = 2.5;
    CHECK(near_rows(p).found.empty());
    p.col_ub[kZ] = 3.0 - 1e-9;
    CHECK_EQ(near_rows(p).found.size(), 1u);
    p = problem(s);
    for (Index e = p.A.begin(kZ); e < p.A.end(kZ); ++e) {
      if (p.A.index[e] == 1) p.A.value[e] = 0.0;
    }
    REQUIRE(near_rows(p).found.size() == 1);
    CHECK_EQ(near_rows(p).found[0].ub, 1.0);  // 5 z <= 6
  }
}

// Of a group with more than 200 rows the first 200 are read.
TEST(near_rows_group_size) {
  for (const int rows : {200, 201, 300}) {
    Sys s = base(0.0, 10.0);
    s.row(0.0, kInf, near(0.0));
    for (int i = 2; i < rows; ++i) s.row(-kInf, 1e6, near(static_cast<double>(i)));
    s.row(-kInf, 1500.0, near(1000.0));  // the last one: z <= 1
    const NearRowsResult r = run(s);
    CHECK(r.groups == 1 && r.members == rows);
    CHECK(bounds_of(s, r, kZ) == Interval(0.0, rows == 200 ? 1.0 : 10.0));
    NearRowsOptions o;
    o.max_members = 1000;
    CHECK(bounds_of(s, run(s, o), kZ) == Interval(0.0, 1.0));
  }
}

// What moves no bound, each beside its neighbour that does.
TEST(near_rows_refused) {
  auto found = [](const Sys& s) { return !run(s).found.empty(); };
  auto pair = [](double up = 10.0) {
    Sys s = base(0.0, 100.0);
    s.row(-kInf, up, near(5.0)), s.row(4.0, kInf, near(2.0));
    return s;
  };
  CHECK(found(pair()));
  // An entry that differs in its last bit, or by 1e-14, in either row and on either side.
  for (size_t i : {0, 1}) {
    for (size_t k : {0, 1}) {
      for (const double by : {0x1p-52, -0x1p-53, 1e-14}) {
        Sys s = pair();
        s.rows[i].a[k].second *= 1.0 + by;
        REQUIRE(s.rows[i].a[k].second != pair().rows[i].a[k].second);
        const NearRowsResult r = run(s);
        CHECK(r.found.empty());
        CHECK(r.groups == 0 && r.refused >= 1);  // the sums take them for the same, the comparison does not
      }
    }
  }
  {  // x + 3 y times 0.1, rounded: 0.30000000000000004 is not three times 0.1 to the bit
    Sys s = pair();
    for (Sys::Row& r : s.rows) r.a[1].second = 3.0;
    CHECK(found(s));
    for (auto& [j, v] : s.rows[0].a) v *= 0.1;
    s.rows[0].ub *= 0.1;
    CHECK(!found(s));
  }
  // Short by less than both tolerances together, 1e-6 in each row's own units. f >= 0, f + z <= 1 - gap.
  for (const double gap : {0.0, 1e-6, 1.9e-6, 2.1e-6, 1e-5}) {
    Sys s = base(0.0, 1.0);
    s.row(0.0, kInf, near(0.0)), s.row(-kInf, 1.0 - gap, near(1.0));
    CHECK_EQ(found(s), gap > 2e-6);
  }
  for (const double gap : {1.3e-6, 1.4e-6}) {  // the first row times -3: a third of its tolerance
    Sys s = base(0.0, 1.0);
    s.row(-kInf, 0.0, near(0.0, -3.0)), s.row(-kInf, 1.0 - gap, near(1.0));
    CHECK_EQ(found(s), gap > 1.35e-6);
  }
  {  // the tolerance is the caller's
    Sys s = base(0.0, 1.0);
    s.row(0.0, kInf, near(0.0)), s.row(-kInf, 1.0 - 1e-5, near(1.0));
    NearRowsOptions o;
    o.feas_tol = 1e-5;
    CHECK(run(s, o).found.empty());
  }
  {  // a continuous column
    Sys s = pair();
    s.cols[kZ].integer = false;
    CHECK(!found(s));
    s.col();  // beside an integer one
    const NearRowsResult r = run(s);
    CHECK(r.found.empty() && r.groups == 0);
  }
  {  // a row with products beside its entries
    const Sys s = pair();
    for (Index i : {0, 1}) {
      MipProblem p = problem(s);
      p.lifted_rows.push_back({i, {}});
      CHECK(near_rows(p).found.empty());
    }
  }
  // A bound beyond 1e9: f >= 0, f + z <= up.
  for (const double up : {9e8, 2e9, -2e9}) {
    Sys s = base(-1e10, 1e10);
    s.row(0.0, kInf, near(0.0)), s.row(-kInf, up, near(1.0));
    CHECK_EQ(found(s), up == 9e8);
  }
  {  // no side to use: two upper ones, a free row, the same coefficient, other columns in the rest
    Sys s = pair();
    s.rows[1].lb = -kInf, s.rows[1].ub = 4.0;
    CHECK(!found(s));
    s.rows[1].ub = kInf;
    CHECK(!found(s));
    s = pair();
    s.rows[1].a = near(5.0);
    CHECK(!found(s));
    s = pair();
    s.rows[1].a.push_back({s.col(), 1.0});
    CHECK(!found(s));
  }
  // Numbers whose products leave the range of the doubles are not compared.
  for (const double q : {1e200, 1e-200}) {
    MipProblem p = problem(pair());
    for (double& v : p.A.value) v *= q;
    for (Index i = 0; i < p.num_rows(); ++i) p.row_lb[i] *= q, p.row_ub[i] *= q;
    CHECK(near_rows(p).found.empty());
  }
  CHECK(run(Sys{}).outcome == Outcome::Done);
}

// Random systems in binary fractions, where no factor rounds: the bounds are those of a plain comparison of all pairs.
TEST(near_rows_all_pairs) {
  const int count = milp_test::sanitized_count(20000, 4);
  long long moved = 0, fixed = 0, empty = 0, thin = 0;
  for (int it = 0; it < count; ++it) {
    Picker pick{std::mt19937(14170000u + static_cast<unsigned>(it))};
    const Grid g = random_grid(pick, 1024, 2);
    const Sys s = g.sys();
    const NearRowsResult r = run(s);
    CHECK(r.outcome == Outcome::Done);
    for (size_t j = 0; j < g.cols.size(); ++j) {
      if (!g.cols[j].integer) continue;
      long long lb = 0, ub = 0;
      if (!pair_bounds(g, j, &lb, &ub)) {
        ++thin;
        continue;
      }
      const Interval b = bounds_of(s, r, static_cast<int>(j));
      if (lb > ub) {  // the definition stops counting behind the column's own bounds
        CHECK(b.first > b.second);
        ++empty;
        continue;
      }
      CHECK(b == Interval(static_cast<double>(lb), static_cast<double>(ub)));
      moved += lb > g.cols[j].lb || ub < g.cols[j].ub;
      fixed += lb == ub && g.cols[j].lb < g.cols[j].ub;
    }
  }
  std::printf("  %d systems: %lld columns with a new bound, %lld fixed, %lld empty, %lld near the tolerance\n", count, moved,
              fixed, empty, thin);
  CHECK(moved > count / 10);
  CHECK(fixed > count / 20);
  CHECK(empty > count / 100);
  CHECK(thin < count / 100);
}

// Small models with numbers up to 1e8 and sides that exclude a value by 0.001 to 0.028, against every point: no bound cuts
// one off, and the solver has the right answer with the switch and without. The control: a bound one step too far is seen.
TEST(near_rows_enumeration) {
  milp_test::ScopedEnv env("MILP_NEAR_ROWS", nullptr);
  const int count = milp_test::sanitized_count(800, 2);
  long long moved = 0, fixed = 0, infeasible = 0, wrong_far = 0, broken_moved = 0;
  long long wrong[2] = {0, 0};
  for (int it = 0; it < count; ++it) {
    Picker pick{std::mt19937(14171000u + static_cast<unsigned>(it))};
    const Grid g = random_grid(pick, 10000, 3);
    const Sys s = g.sys();
    const NearRowsResult r = run(s);
    CHECK_EQ(cut_points(g, r), 0);
    moved += !r.found.empty(), fixed += r.fixed > 0;
    NearRowsOptions far;
    far.broken = true;
    const NearRowsResult f = run(s, far);
    broken_moved += !f.found.empty(), wrong_far += cut_points(g, f) > 0;
    // The best over the points that hold exactly (with a continuous column: with 1e-9 to spare), and over those that miss
    // the rows by the tolerance: an answer lies between them.
    const double strict = least_cost(g, g.cols.back().integer ? 0.0 : -1e-9), loose = least_cost(g, 1.1e-6);
    infeasible += strict == kInf;
    SolverParams p = quiet();
    p.mip_rel_gap = 0.0;
    for (const int on : {0, 1}) {
      env.set("MILP_NEAR_ROWS", on ? "1" : "0");
      const SolveResult a = solve(s.model(), p);
      const bool right = a.status == Status::Infeasible ? strict == kInf
                         : a.status == Status::Optimal && a.objective >= loose - 1e-6 * std::max(1.0, std::abs(loose)) &&
                               (strict == kInf || a.objective <= strict + 1e-6 * std::max(1.0, std::abs(strict)));
      if (!right) {
        std::fprintf(stderr, "  case %d, switch %d: %s %.10g, strict %.10g, loose %.10g\n", it, on, to_string(a.status),
                     a.objective, strict, loose);
      }
      wrong[on] += !right;
    }
  }
  std::printf("  %d models, %lld infeasible: a bound moved on %lld, a column fixed on %lld; one step too far cuts off a point "
              "on %lld of %lld\n", count, infeasible, moved, fixed, wrong_far, broken_moved);
  CHECK_EQ(wrong[0], 0);
  CHECK_EQ(wrong[1], 0);
  CHECK(moved > count / 4);
  CHECK(fixed > count / 8);
  CHECK(infeasible > count / 10);
  CHECK(wrong_far > count / 10);
}

// T-1408's thinpair.py: moruya's pair with z = 1 excluded by 0.001 to 100 of 1.9e8, where the objective wants z = 1, where
// the other way out costs 1000, and where there is none. The answers are those of a whole z, with the switch and without.
TEST(near_rows_thin_pairs) {
  milp_test::ScopedEnv env("MILP_NEAR_ROWS", nullptr);
  for (const double gap : {0.028, 1e-3, 1.0, 100.0}) {
    for (const int kind : {0, 1, 2}) {
      Sys s = thin_pair(gap);
      for (size_t j : {0, 1}) s.cols[j].lb = 0.0, s.cols[j].ub = 1e8;
      for (Sys::Row& r : s.rows) r.a[1].second = 1.0;  // f = x + y
      s.cols[kZ].cost = kind == 0 ? -1.0 : 1.0;
      if (kind > 0) s.row(1.0, kInf, {{kZ, 1.0}, {s.col(0.0, 1.0, true, kind == 1 ? 1000.0 : 1.0), 1.0}});
      if (kind == 2) s.row(-kInf, 0.0, {{3, 1.0}, {s.col(0.0, 1.0, true, 1.0), 1.0}});
      CHECK(bounds_of(s, kZ) == Interval(0.0, 0.0));
      for (const char* on : {"0", "1"}) {
        env.set("MILP_NEAR_ROWS", on);
        const SolveResult r = solve(s.model(), quiet());
        if (kind == 2) {
          CHECK(r.status == Status::Infeasible);
        } else {
          CHECK(r.status == Status::Optimal);
          CHECK_NEAR(r.objective, kind == 0 ? 0.0 : 1000.0, 1e-6);
        }
      }
    }
  }
}

// The limits. Two groups and a copy of a row, so that every pass has something to do.
TEST(near_rows_limits) {
  Sys s = base(0.0, 100.0);
  s.row(-kInf, 10.0, near(5.0)), s.row(4.0, kInf, near(2.0)), s.row(8.0, kInf, near(2.0, 2.0));
  const int a = s.col(-1e9, 1e9, false), b = s.col(-1e9, 1e9, false), c = s.col(0.0, 100.0);
  s.row(-kInf, 75.0, {{a, 1.0}, {b, 3.0}, {c, 10.0}}), s.row(0.0, kInf, {{a, 1.0}, {b, 3.0}});
  const MipProblem p = problem(s);
  const long long nnz = p.A.nnz();
  // Each pass asks first, then counts its work, and only then runs: at the k-th question the work of the passes before it
  // has been counted, and nothing else.
  std::vector<long long> at;
  NearRowsOptions o;
  const long long w0 = work::now();
  o.stop = [&] { return at.push_back(work::now() - w0), false; };
  const NearRowsResult full = near_rows(p, o);
  CHECK(full.outcome == Outcome::Done && full.groups == 2);
  CHECK(bounds_of(s, full, kZ) == Interval(0.0, 2.0) && bounds_of(s, full, c) == Interval(0.0, 7.0));
  CHECK_EQ(work::now() - w0, full.work);
  const std::vector<long long> passes{
      static_cast<long long>(p.num_rows()) + p.num_cols() + nnz,  // the first entries
      nnz,                                                        // the sums
      8 * 5,                                                      // the sort of the rows by them
      2 * nnz,                                                    // the matrix by rows
      3 + 3,                                                      // the copy against its row
      nnz,                                                        // the bit fields
      nnz,                                                        // the candidates
      8 * 3,                                                      // their sort
  };
  REQUIRE(at.size() == passes.size() + 4);  // and for each of the two groups its rows, then its pairs
  long long sum = 0;
  for (size_t k = 0; k < passes.size(); ++k) {
    CHECK_EQ(at[k], sum);
    sum += passes[k];
  }
  CHECK_EQ(at[passes.size()], sum);
  CHECK(std::is_sorted(at.begin(), at.end()) && std::adjacent_find(at.begin(), at.end()) == at.end());
  CHECK(at.back() < full.work);
  // A stop at any of the questions: nothing more is counted, and what was found until then is right.
  for (size_t k = 0; k < at.size(); ++k) {
    size_t asked = 0;
    NearRowsOptions q;
    q.stop = [&] { return asked++ == k; };
    const NearRowsResult r = near_rows(p, q);
    CHECK(r.outcome == Outcome::Stopped);
    CHECK_EQ(asked, k + 1);
    CHECK_EQ(r.work, at[k]);
    CHECK_EQ(r.found.size(), k < passes.size() + 2 ? 0u : 1u);  // the first group's, once it is through
    for (const NearRowBound& f : r.found) CHECK(Interval(f.lb, f.ub) == bounds_of(s, full, f.col));
  }
  // The work of the comparisons.
  size_t last = 0;
  long long over = 0;
  for (long long w = 0; w <= 40; ++w) {
    NearRowsOptions q;
    q.max_work = w;
    const NearRowsResult r = near_rows(p, q);
    CHECK(r.outcome == Outcome::Budget || r.outcome == Outcome::Done);
    CHECK(r.found.size() >= last && (r.outcome == Outcome::Budget || r.found.size() == 2));
    last = r.found.size(), over += r.outcome == Outcome::Budget;
  }
  CHECK(over > 1 && last == 2);
  // The memory: left out before anything is allocated, or where the candidates have no room; else the same answer.
  CHECK(full.bytes > 0);
  for (const long long bytes : {full.bytes, full.bytes - 1, 1LL}) {
    NearRowsOptions q;
    q.max_bytes = bytes;
    const NearRowsResult r = near_rows(p, q);
    CHECK(r.outcome == (bytes == full.bytes ? Outcome::Done : Outcome::Memory));
    CHECK_EQ(r.found.size(), bytes == full.bytes ? 2u : 0u);
    CHECK(r.bytes <= bytes);
    if (bytes == 1) CHECK(r.bytes == 0 && r.work == 0);
  }
  // Many rows that agree to seven digits and not to the bit: the comparisons stop at their limit.
  Sys alike = base(0.0, 1.0);
  for (int i = 0; i < 3000; ++i) {
    Terms t = near(1.0 + i);
    t[1].second *= 1.0 + i * 0x1p-50;
    alike.row(-kInf, 1e6, t);
  }
  NearRowsOptions q;
  q.max_work = 5000;
  const NearRowsResult r = run(alike, q);
  CHECK(r.outcome == Outcome::Budget && r.found.empty());
  CHECK(r.work < 20 * 9000 + 5000);
}

// The presolve: the bounds as its columns', its stop, its memory limit, and one pass only.
TEST(near_rows_presolve) {
  const Logger log(0);
  auto options = [](bool on) {
    PresolveOptions o;
    o.threads = 1;
    o.near_rows = on;
    return o;
  };
  Presolver pre;
  // Two values that exclude each other.
  Sys s = base(0.0, 1.0);
  s.row(0.0, 2.0, near(0.0)), s.row(-kInf, 3.0, near(5.0)), s.row(4.0, kInf, near(5.0));
  const MipProblem p = problem(s);
  CHECK(pre.run(p, options(true), log) == PresolveStatus::Infeasible);
  CHECK(pre.stats().near_groups == 1 && pre.stats().near_bounds == 1 && pre.stats().near_fixed == 0);
  CHECK_EQ(pre.stats().rounds, 0);
  CHECK_EQ(runs([&] { pre.run(p, options(false), log); }), 0);
  CHECK(pre.stats().near_groups == 0 && pre.stats().near_bounds == 0);
  {  // stopped: by the flag, and by the work that the step itself counts
    std::atomic<bool> stop{true};
    PresolveOptions o = options(true);
    o.stop = &stop;
    CHECK_EQ(runs([&] { pre.run(p, o, log); }), 1);
    CHECK_EQ(pre.stats().near_bounds, 0);
    o = options(true);
    CHECK(o.deadline);
    o.merge_items = false, o.product_partition = 0, o.parity_fix = false;  // the first step that counts any
    for (const long long units : {1LL, 1000000LL}) {
      const work::StopScope limit(work::now() + units);
      pre.run(p, o, log);
      CHECK_EQ(pre.stats().near_bounds, units == 1 ? 0 : 1);
    }
  }
  {  // a quarter of the memory limit has to hold its arrays: 0.25 MB is less than 3000 rows with their candidates take
    Sys big = s;
    for (int i = 0; i < 3000; ++i) big.row(-kInf, 1e6, near(6.0 + i));
    const MipProblem q = problem(big);
    for (const long long mb : {1LL, 64LL, 0LL}) {
      PresolveOptions o = options(true);
      o.mem_limit_mb = mb;
      CHECK_EQ(runs([&] { pre.run(q, o, log); }), 1);
      CHECK_EQ(pre.stats().near_bounds, mb == 1 ? 0 : 1);
    }
  }
  {  // items that the presolve merges in its own output, which it then presolves again: not read there
    Sys t;
    const int items = 5, bins = 4;
    for (int i = 0; i < items * bins; ++i) t.col(0.0, 1.0, true, 1.0 + i % bins);
    for (int i = 0; i < items; ++i) {
      Terms r;
      for (int k = 0; k < bins; ++k) r.push_back({i * bins + k, 1.0});
      t.row(1.0, 1.0, r);
    }
    for (int k = 0; k < bins; ++k) {
      Terms r;
      for (int i = 0; i < items; ++i) r.push_back({i * bins + k, 3.0});
      t.row(-kInf, 7.0, r);
    }
    for (int j = 0; j < items * bins; ++j) t.row(-kInf, 50.0 + j, {{j, 1.0}, {(j + 1) % (items * bins), 1.0}});  // say nothing
    const MipProblem q = problem(t);
    PresolveOptions o = options(true);
    const MergeItemsCounts c0 = merge_items_counts();
    CHECK_EQ(runs([&] { CHECK(pre.run(q, o, log) == PresolveStatus::Reduced); }), 1);
    CHECK(merge_items_counts().at[1].classes > c0.at[1].classes);
  }
  // A sub-MIP's presolve.
  CHECK(!sub_mip_presolve_options(options(true)).near_rows);
  // What a presolve with the switch returns is feasible, and as good: against every point.
  long long acted = 0;
  const int count = milp_test::sanitized_count(1000, 4);
  for (int it = 0; it < count; ++it) {
    Picker pick{std::mt19937(14172000u + static_cast<unsigned>(it))};
    const Grid g = random_grid(pick, 10000, 3);
    const PresolveStatus st = pre.run(problem(g.sys()), options(true), log);
    acted += pre.stats().near_bounds > 0;
    if (st == PresolveStatus::Infeasible) CHECK(least_cost(g, g.cols.back().integer ? 0.0 : -1e-9) == kInf);
  }
  CHECK(acted > count / 4);
}

// The solver: which solves ask for it, and what they answer.
TEST(near_rows_solver) {
  milp_test::ScopedEnv env("MILP_NEAR_ROWS", nullptr);
  env.set("MILP_PRESOLVE_OFF", nullptr);
  // A model that only its thin pairs make infeasible: one of two columns has to be 1, and neither can.
  Sys s = thin_pair(0.028);
  const int x = s.col(-1e9, 1e9, false), y = s.col(-1e9, 1e9, false), z = s.col();
  s.row(kLow, kInf, {{x, 1.0}, {y, 2.0}}), s.row(-kInf, s.rows[1].ub, {{x, 1.0}, {y, 2.0}, {z, kBig}});
  s.row(1.0, kInf, {{kZ, 1.0}, {z, 1.0}});
  const Model m = s.model();
  CHECK(!PresolveOptions{}.near_rows && !PresolveOptions::from_env().near_rows);
  CHECK_EQ(runs([&] { solve(m, quiet()); }), 0);
  for (const char* v : {"0", ""}) {
    env.set("MILP_NEAR_ROWS", v);
    CHECK_EQ(runs([&] { solve(m, quiet()); }), 0);
  }
  env.set("MILP_NEAR_ROWS", "1");
  CHECK_EQ(runs([&] {
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Infeasible && !r.has_solution);
    CHECK_EQ(r.stats.nodes, 0);
  }), 1);
  CHECK_EQ(runs([&] {  // without a presolve it does not run
    SolverParams p = quiet();
    p.presolve = false;
    CHECK(solve(m, p).status == Status::Infeasible);
  }), 0);
  for (const char* off : {"near_rows", "probing,near_rows", "all"}) {
    const milp_test::ScopedEnv steps("MILP_PRESOLVE_OFF", off);
    CHECK_EQ(runs([&] { CHECK(solve(m, quiet()).status == Status::Infeasible); }), 0);
  }
  {  // the presolve alone: infeasible by this step, and with 1 MB of memory it is left out
    const milp_test::ScopedEnv only("MILP_PRESOLVE_ONLY", "1");
    const milp_test::ScopedEnv others("MILP_PRESOLVE_OFF", "probing");
    Sys big = s;  // with a row that keeps f's columns apart: merged into one, its bounds say the same as the pairs
    big.row(-kInf, 1e9, {{0, 1.0}, {1, -1.0}}), big.row(-kInf, 1e9, {{x, 1.0}, {y, -1.0}});
    for (int i = 0; i < 3000; ++i) big.row(-kInf, 1e9, near(1e9 + i));
    for (const bool room : {true, false}) {
      SolverParams p = quiet();
      if (!room) p.mem_limit_mb = 1;
      CHECK_EQ(runs([&] { CHECK_EQ(solve(big.model(), p).status == Status::Infeasible, room); }), 1);
    }
  }
  // Not on a problem whose numbers are not the model's.
  {  // a semi-integer column and an indicator row become rows of the solver's own
    Model t = m;
    t.col_type[static_cast<size_t>(z)] = VarType::SemiInteger;
    t.col_lb[static_cast<size_t>(z)] = 1.0, t.col_ub[static_cast<size_t>(z)] = 3.0;
    CHECK_EQ(runs([&] { solve(t, quiet()); }), 0);
    Model k = m;
    IndicatorConstraint c;
    c.binary = kZ, c.cols = {x, y}, c.coefs = {1.0, 1.0}, c.lb = c.ub = 1.0;
    k.indicators.push_back(c);
    CHECK_EQ(runs([&] { solve(k, quiet()); }), 0);
  }
  {  // a column moved next to 0, its cost being almost the objective's constant (MILP_OBJ_SHIFT)
    Sys t = s;
    t.col(187654321.25, 187654321.75, false, 65536.0);
    Model k = t.model();
    k.obj_offset = -65536.0 * 187654321.0;
    CHECK_EQ(runs([&] { CHECK(solve(k, quiet()).status == Status::Infeasible); }), 0);
    const milp_test::ScopedEnv shift("MILP_OBJ_SHIFT", "0");
    CHECK_EQ(runs([&] { CHECK(solve(k, quiet()).status == Status::Infeasible); }), 1);
  }
  {  // f + 5 z <= 3 + u v with f >= 0: the linear part is not the row, and z = 1 has the point u = v = 2
    Sys t = base(0.0, 1.0);
    const int u = t.col(0.0, 2.0), v = t.col(0.0, 2.0);
    t.row(0.0, kInf, near(0.0)), t.row(-kInf, 3.0, near(5.0));
    t.cols[kZ].cost = -1.0;
    Model k = t.model();
    CHECK_NEAR(solve(k, quiet()).objective, 0.0, 1e-9);
    k.qr_row = {1}, k.qr_i = {std::max(u, v)}, k.qr_j = {std::min(u, v)}, k.qr_val = {-1.0};
    const SolveResult r = solve(k, quiet());
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, -1.0, 1e-6);
  }
}

// Once a solve: not in a restart nor in a sub-MIP.
TEST(near_rows_once) {
  const milp_test::ScopedEnv env("MILP_NEAR_ROWS", "1");
  Sys s = base(0.0, 100.0);
  s.row(-kInf, 10.0, near(5.0)), s.row(4.0, kInf, near(2.0));
  std::mt19937 rng(17);
  const int first = static_cast<int>(s.cols.size());
  for (int k = 0; k < 40; ++k) s.col(0.0, 1.0, true, -1.0 - static_cast<double>(rng() % 20));
  for (int i = 0; i < 8; ++i) {
    Terms a;
    for (int k = 0; k < 40; ++k) a.push_back({first + k, 5.0 + static_cast<double>(rng() % 90)});
    s.row(-kInf, 700.0, a);
  }
  SolverParams p = quiet();
  p.node_limit = 2000;
  CHECK_EQ(runs([&] {
    const SolveResult r = solve(s.model(), p);
    CHECK(r.stats.nodes > 1);
    CHECK(r.has_solution);
  }), 1);
}
