// MILP_LP_DUALS_BY_ROW (T-1382): the reduced costs recomputed from scratch are formed over the rows with a nonzero dual
// instead of over all columns, where those rows hold less than half of the matrix (reduced_costs.hpp). Nothing else may
// change: the two forms are compared bit for bit, with `check` and without, for duals that are zero, sparse and full, and
// so are whole solves with the switch off (0), on (1) and on beside the loop over the columns (2, which aborts at the first
// difference), with rows added and removed between them.

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "milp/core/sparse.hpp"
#include "milp/lp/reduced_costs.hpp"
#include "milp/lp/simplex.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Switch {
  explicit Switch(int mode) { DualSimplex::set_duals_by_row(mode); }
  ~Switch() { DualSimplex::set_duals_by_row(-1); }
  Switch(const Switch&) = delete;
  Switch& operator=(const Switch&) = delete;
};

std::size_t at(Index i) { return static_cast<std::size_t>(i); }

struct Random {
  std::mt19937_64 rng;
  explicit Random(uint64_t seed) : rng(seed) {}
  int upto(int k) { return static_cast<int>(rng() % static_cast<uint64_t>(k)); }
  double real(double a, double b) { return a + (b - a) * (static_cast<double>(rng() >> 11) * 0x1p-53); }
};

// ---- The two forms by themselves.

struct Case {
  SparseMatrix A, At;
  std::vector<double> y, cost;
  std::vector<VarStatus> status;
  redcost::Input in() const { return {A, At, y.data(), cost.data(), status.data()}; }
};

enum class Duals { Zero, Sparse, Full };

// Every column has a random status. A basic one's cost is y^T a_j as computed, so that its reduced cost vanishes.
Case random_case(Random& r, Duals kind) {
  Case c;
  const Index n = 1 + r.upto(40), m = 2 + r.upto(30);
  std::vector<Index> ri, ci;
  std::vector<double> value;
  for (Index i = 0; i < m; ++i) {
    for (Index j = 0; j < n; ++j) {
      if (r.upto(4) != 0) continue;
      ri.push_back(i), ci.push_back(j);
      value.push_back(r.real(0.1, 10.0) * (r.upto(2) == 0 ? 1.0 : -1.0) * std::ldexp(1.0, r.upto(30) - 15));
    }
  }
  c.A = SparseMatrix::from_triplets(n, m, ci, ri, value);
  c.At = c.A.transpose();
  c.y.assign(at(m), 0.0);
  for (double& v : c.y) {
    const bool set = kind == Duals::Full || (kind == Duals::Sparse && r.upto(6) == 0);
    if (set) v = r.real(0.1, 5.0) * (r.upto(2) == 0 ? 1.0 : -1.0);
    else if (r.upto(4) == 0) v = -0.0;  // a zero as any other
  }
  constexpr VarStatus kinds[] = {VarStatus::Basic, VarStatus::AtLower, VarStatus::AtUpper, VarStatus::AtZero};
  for (Index j = 0; j < n; ++j) {
    c.status.push_back(kinds[r.upto(4)]);
    double cj = r.upto(4) == 0 ? 0.0 : r.real(-9.0, 9.0);
    if (c.status.back() == VarStatus::Basic) {
      cj = 0.0;
      for (Index p = c.A.begin(j); p < c.A.end(j); ++p) cj += c.A.value[at(p)] * c.y[at(c.A.index[at(p)])];
    }
    c.cost.push_back(cj);
  }
  return c;
}

struct Result {
  bool ok;
  std::vector<double> d;
};
Result over_columns(const Case& c, bool check) {
  Result r{false, std::vector<double>(at(c.A.num_major), 7.0)};
  r.ok = redcost::by_columns(c.in(), check, r.d.data());
  return r;
}
Result over_rows(const Case& c, bool check) {
  Result r{false, std::vector<double>(at(c.A.num_major), 7.0)};
  std::vector<double> sc(check ? at(c.A.num_major) : 0, 7.0);
  r.ok = redcost::by_rows(c.in(), check, r.d.data(), sc.data());
  return r;
}
bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t k = 0; k < a.size(); ++k)
    if (std::bit_cast<uint64_t>(a[k]) != std::bit_cast<uint64_t>(b[k])) return false;
  return true;
}
bool same_values(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t k = 0; k < a.size(); ++k)
    if (!redcost::same_value(a[k], b[k])) return false;
  return true;
}

// ---- Whole solves.

struct Lp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
  Index m = 0, n = 0;
};

// What a run leaves behind, as bits (a zero as +0: its sign is the one thing the switch may change).
struct Trace {
  std::vector<uint64_t> values;
  void add(double v) { values.push_back(std::bit_cast<uint64_t>(v == 0.0 ? 0.0 : v)); }
  void add(long long v) { values.push_back(static_cast<uint64_t>(v)); }
  void add(const DualSimplex& lp, LpStatus st) {
    add(static_cast<long long>(st));
    add(lp.iterations());
    add(lp.work());
    for (Index j = 0; j < lp.num_cols() + lp.num_rows(); ++j) add(static_cast<long long>(lp.status(j)));
    if (st != LpStatus::Optimal) return;
    add(lp.objective());
    for (const double v : lp.col_values()) add(v);
    for (const double v : lp.reduced_costs()) add(v);
    for (const double v : lp.row_duals()) add(v);
  }
};

struct Uses {
  long long by_row = 0, by_col = 0;
};

// run(trace) with the switch off, on and compared: the same trace. Returns the uses of the two forms with it compared.
template <class Run>
Uses same_with_the_switch(const Run& run, const char* what) {
  Trace t[3];
  Uses uses;
  for (int mode = 0; mode < 3; ++mode) {
    const Switch set(mode);
    const DualSimplex::CheckCounts before = DualSimplex::check_counts();
    run(t[mode]);
    const DualSimplex::CheckCounts after = DualSimplex::check_counts();
    uses = {after.duals_by_row - before.duals_by_row, after.duals_by_col - before.duals_by_col};
    if (mode < 2) CHECK(uses.by_row == 0 && uses.by_col == 0);  // counted at 2 only
  }
  for (int mode = 1; mode < 3; ++mode)
    if (!CHECK(t[mode].values == t[0].values)) std::printf("  %s: other values at %d\n", what, mode);
  return uses;
}

// Bounds around p of every kind: from below, from above, free, a box, fixed.
void bounds(Random& r, double p, double& lo, double& hi) {
  const double off = r.upto(2) == 0 ? 0.0 : r.real(0.0, 5.0);
  lo = -kInf, hi = kInf;
  switch (r.upto(7)) {
    case 0:
    case 1: lo = p - off; break;
    case 2:
    case 3: hi = p + off; break;
    case 4: break;
    case 5: lo = p - off, hi = p + 3.0; break;
    default: lo = hi = p; break;
  }
}

// Feasible around a point. The costs of columns with an infinite side point away from it, so that most have an optimum.
Lp random_lp(Random& r) {
  Lp lp;
  lp.n = 5 + r.upto(30);
  lp.m = 4 + r.upto(20);
  std::vector<Index> ri, ci;
  std::vector<double> value, point(at(lp.n)), act(at(lp.m), 0.0);
  for (double& p : point) p = r.upto(3) == 0 ? 0.0 : r.real(-20.0, 20.0);
  for (Index i = 0; i < lp.m; ++i) {
    for (Index j = 0; j < lp.n; ++j) {
      if (r.upto(4) != 0) continue;
      const double a = r.real(0.5, 9.0) * (r.upto(2) == 0 ? 1.0 : -1.0);
      ri.push_back(i), ci.push_back(j), value.push_back(a);
      act[at(i)] += a * point[at(j)];
    }
  }
  lp.rl.resize(at(lp.m)), lp.ru.resize(at(lp.m));
  lp.cl.resize(at(lp.n)), lp.cu.resize(at(lp.n)), lp.c.resize(at(lp.n));
  for (Index i = 0; i < lp.m; ++i) bounds(r, act[at(i)], lp.rl[at(i)], lp.ru[at(i)]);
  for (Index j = 0; j < lp.n; ++j) {
    double &lo = lp.cl[at(j)], &hi = lp.cu[at(j)];
    bounds(r, point[at(j)], lo, hi);
    const double v = r.upto(4) == 0 ? 0.0 : r.real(0.1, 4.0);
    lp.c[at(j)] = is_finite(lo) ? (is_finite(hi) && r.upto(2) == 0 ? -v : v) : is_finite(hi) ? -v : 0.0;
  }
  lp.A = SparseMatrix::from_triplets(lp.n, lp.m, ci, ri, value);
  return lp;
}

void load(DualSimplex& s, const Lp& lp) { s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru); }

// A row over some columns that the zero point satisfies, or cuts off.
void add_row(DualSimplex& s, Index n, Random& r) {
  std::vector<Index> index;
  std::vector<double> value;
  for (Index j = 0; j < n; ++j)
    if (r.upto(3) == 0) index.push_back(j), value.push_back(r.real(0.5, 3.0) * (r.upto(2) == 0 ? 1.0 : -1.0));
  s.add_rows(1, {0, static_cast<Index>(index.size())}, index, value, {-kInf}, {r.real(-1.0, 6.0)});
}

// Cold, then warm after rows were added, removed and bounds changed; the last solve on a copy.
void solve_and_go_on(const Lp& lp, uint64_t seed, Trace& t, long long* optimal) {
  Random r(seed);
  const LpOptions opt;
  DualSimplex s;
  load(s, lp);
  const auto solve = [&](DualSimplex& d) {
    const LpStatus st = d.solve(opt);
    t.add(d, st);
    if (optimal != nullptr) *optimal += st == LpStatus::Optimal;
  };
  solve(s);
  for (int k = 0; k < 4; ++k) {
    if (k % 2 == 0) {
      add_row(s, lp.n, r);
      add_row(s, lp.n, r);
    } else {
      s.remove_rows({static_cast<Index>(r.upto(static_cast<int>(s.num_rows()) - 1)), s.num_rows() - 1});
    }
    const Index j = static_cast<Index>(r.upto(static_cast<int>(lp.n)));
    if (is_finite(lp.cl[at(j)])) s.set_col_bounds(j, lp.cl[at(j)], lp.cl[at(j)] + 1.0);
    solve(s);
  }
  DualSimplex copy(s);
  add_row(copy, lp.n, r);
  solve(copy);
}

}  // namespace

// On by default since T-1422, 0 to 2 from the environment (read once per process).
TEST(lp_duals_by_row_mode) {
  const char* e = std::getenv("MILP_LP_DUALS_BY_ROW");
  CHECK_EQ(DualSimplex::duals_by_row_mode(), e == nullptr ? 1 : std::atoi(e));
  for (int mode = 0; mode < 3; ++mode) {
    const Switch set(mode);
    CHECK_EQ(DualSimplex::duals_by_row_mode(), mode);
  }
}

// The two forms: the same bits and verdict; a basic column whose reduced cost does not vanish is refused by both. The rule
// takes the rows for zero duals, never for full ones, and never where a column is not in row order.
TEST(lp_duals_by_row_forms) {
  Random r(1382);
  long long taken = 0, left = 0, refused = 0;
  for (int k = 0; k < 3000; ++k) {
    const Duals kind = k % 3 == 0 ? Duals::Zero : k % 3 == 1 ? Duals::Sparse : Duals::Full;
    Case c = random_case(r, kind);
    const bool rows = redcost::by_rows_applies(c.in(), true);
    CHECK(!redcost::by_rows_applies(c.in(), false));
    if (kind == Duals::Zero) CHECK_EQ(rows, c.A.nnz() > 0);
    if (kind == Duals::Full) CHECK(!rows);
    if (kind == Duals::Sparse) ++(rows ? taken : left);
    for (const bool check : {false, true}) {
      const Result a = over_columns(c, check), b = over_rows(c, check);
      CHECK(a.ok && b.ok);
      CHECK(same_bits(a.d, b.d));
    }
    // One basic column, if there is one, off by more than its terms' rounding.
    for (Index j = 0; j < c.A.num_major; ++j) {
      if (c.status[at(j)] != VarStatus::Basic) continue;
      double sc = 1.0;
      for (Index p = c.A.begin(j); p < c.A.end(j); ++p)
        sc += std::abs(c.A.value[at(p)] * c.y[at(c.A.index[at(p)])]);
      c.cost[at(j)] += 1e-6 * sc;
      const Result a = over_columns(c, true), b = over_rows(c, true);
      CHECK(!a.ok && !b.ok);
      CHECK(same_bits(a.d, b.d));
      CHECK(over_columns(c, false).ok && over_rows(c, false).ok);  // not asked
      ++refused;
      break;
    }
  }
  std::printf("  sparse duals: %lld over the rows, %lld over the columns; %lld refused\n", taken, left, refused);
  CHECK(taken > 0 && left > 0 && refused > 0);
}

// A cost of -0 (the sign of a zero reduced cost may differ, nothing else), and duals that are not finite: not skipped.
TEST(lp_duals_by_row_odd_values) {
  Case c;
  c.A = SparseMatrix::from_triplets(3, 2, {0, 0, 1, 2}, {0, 1, 1, 0}, {-1.0, 2.0, 3.0, 4.0});
  c.At = c.A.transpose();
  c.cost = {-0.0, 1.0, -0.0};
  c.status = {VarStatus::AtLower, VarStatus::Basic, VarStatus::AtUpper};
  for (const double y : {0.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    c.y = {0.0, y};
    for (const bool check : {false, true}) {
      const Result a = over_columns(c, check), b = over_rows(c, check);
      // Column 1 is basic, and its reduced cost is 1, -inf or NaN. The infinite one passes: its bound is infinite too.
      CHECK_EQ(a.ok, !check || std::isinf(y));
      CHECK_EQ(b.ok, a.ok);
      CHECK(same_values(a.d, b.d));
    }
  }
}

// Random LPs with every kind of bound, solved cold and warm, with rows added and removed in between.
TEST(lp_duals_by_row_solves) {
  Random r(20261231);
  Uses total;
  long long optimal = 0;
  for (int k = 0; k < 400; ++k) {
    const Lp lp = random_lp(r);
    const uint64_t seed = r.rng();
    const Uses u = same_with_the_switch([&](Trace& t) { solve_and_go_on(lp, seed, t, &optimal); }, "random");
    total.by_row += u.by_row, total.by_col += u.by_col;
  }
  std::printf("  recomputed over the rows %lld times, over the columns %lld times; %lld optimal solves\n", total.by_row,
              total.by_col, optimal);
  CHECK(total.by_row > 0 && total.by_col > 0 && optimal > 0);
}

// A matrix with a column out of row order: over the columns, though the slack basis has no nonzero dual. Rows that come or
// go bring the matrix into row order, and from then on the rule decides.
TEST(lp_duals_by_row_unsorted) {
  Lp lp;
  lp.n = 3, lp.m = 2;
  lp.A = SparseMatrix::from_triplets(3, 2, {0, 0, 1, 1, 2}, {0, 1, 0, 1, 1}, {1.0, 2.0, 1.0, -1.0, 1.0});
  lp.c = {1.0, 2.0, 1.0};
  lp.cl = {0.0, 0.0, 0.0};
  lp.cu = {kInf, kInf, kInf};
  lp.rl = {-kInf, -kInf};
  lp.ru = {4.0, 5.0};
  const auto solve = [&](Trace& t, bool rows_change) {
    DualSimplex s;
    load(s, lp);
    if (rows_change) s.add_rows(1, {0, 1}, {2}, {1.0}, {-kInf}, {9.0});
    const LpStatus st = s.solve(LpOptions{});
    CHECK(st == LpStatus::Optimal);
    t.add(s, st);
  };
  const Uses sorted = same_with_the_switch([&](Trace& t) { solve(t, false); }, "in row order");
  CHECK(sorted.by_row > 0);
  std::swap(lp.A.index[0], lp.A.index[1]);
  std::swap(lp.A.value[0], lp.A.value[1]);
  const Uses unsorted = same_with_the_switch([&](Trace& t) { solve(t, false); }, "out of row order");
  CHECK(unsorted.by_row == 0 && unsorted.by_col > 0);
  const Uses after = same_with_the_switch([&](Trace& t) { solve(t, true); }, "put in row order");
  CHECK(after.by_row > 0);
}
