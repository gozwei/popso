// MILP_LOT_BOUNDS=1 (T-1386, off by default; cuts/cut.hpp): c-MIR substitutes a quantity, a general integer column, by its
// bound in lots, another general integer column (z <= 50 x), in models with many quantities. Which columns are quantities
// and which models have enough of them; who decides it (the main search, for its sub-MIPs too, in each of two solves at a
// time, and not without cuts); every cut against every integer point of small models; solve() against the optimum by
// enumeration. The switch's second rule, on the probe of sums, is in test_sum_cols.cpp.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct LotBounds {
  explicit LotBounds(int mode) { set_lot_bounds(mode); }
  ~LotBounds() { set_lot_bounds(-1); }
};

// The same numbers with every standard library.
struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed) {}
  std::uint64_t next() {
    s += 0x9e3779b97f4a7c15ull;
    std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  int in(int lo, int hi) { return lo + static_cast<int>(next() % static_cast<std::uint64_t>(hi - lo + 1)); }
  bool odds(int k) { return in(1, k) == 1; }
};

struct Small {
  Model m;
  int pairs = 0;
  bool cont = false;                        // a continuous column s in the demand row
  bool chain = false;                       // the first lots are themselves a quantity in the second lots
  int per = 0;                              // x0 <= per x1
  std::vector<std::vector<double>> points;  // feasible: every integer point, with s at both ends of its range
  double best = kInf;
};

// Quantities z_i in [lz, uz] with lots x_i in [lx, ux] (one in five binary, some with a lower bound away from 0):
// z_i <= u_i x_i + c_i, some z_i >= l_i x_i (l_i = 1 is culgoa's shape z >= x); a demand row over the quantities (with a
// slack column s that pays, sometimes), a capacity row over the lots, sometimes a row that mixes them, one that bounds a
// quantity from below by another's lots, and one that counts the first lots in the second (pallets of boxes of pieces).
Small make_small(Rng& r) {
  Small f;
  const int k = f.pairs = r.in(2, 3);
  f.cont = r.odds(3);
  std::vector<int> u(k), c(k), l(k), lz(k), uz(k), lx(k), ux(k), dz(k), bx(k), mz(k), mx(k);
  std::vector<double> cz(k), cx(k);
  ModelBuilder b;
  std::vector<Index> z(k), x(k);
  for (int i = 0; i < k; ++i) {
    u[i] = r.in(2, 6), c[i] = r.odds(4) ? r.in(-2, 2) : 0, l[i] = r.odds(2) ? (r.odds(2) ? 1 : r.in(1, u[i])) : 0;
    lz[i] = r.odds(5) ? r.in(-2, 2) : 0, uz[i] = lz[i] + r.in(3, 9);
    lx[i] = r.odds(5) ? r.in(-1, 1) : 0, ux[i] = lx[i] + (r.odds(5) ? 1 : r.in(2, 4));
    dz[i] = r.odds(3) ? r.in(1, 3) : 1, bx[i] = r.in(0, 4);
    mz[i] = r.in(-2, 3), mx[i] = r.in(-3, 3);
    cz[i] = r.in(-1, 2), cx[i] = r.in(1, 9);
    z[i] = b.add_col("z" + std::to_string(i), cz[i], lz[i], uz[i], VarType::Integer);
    x[i] = b.add_col("x" + std::to_string(i), cx[i], lx[i], ux[i], VarType::Integer);
  }
  const Index s = f.cont ? b.add_col("s", r.in(3, 9), 0.0, r.in(1, 4), VarType::Continuous) : -1;
  int reach = 0;
  for (int i = 0; i < k; ++i) reach += dz[i] * std::max(0, std::min(uz[i], u[i] * ux[i] + c[i]));
  const int demand = std::max(1, reach * r.in(30, 85) / 100);
  const bool capacity = r.odds(2), mixed = r.odds(3), cross = r.odds(4);
  f.chain = r.odds(4), f.per = r.in(2, 3);
  int cap = 0;
  for (int i = 0; i < k; ++i) cap += bx[i] * std::max(0, ux[i]);
  cap = cap * r.in(50, 90) / 100;
  const int side = r.in(0, 8);
  const double scale = r.odds(3) ? 0.5 : 1.0;  // rows need not be in units of the quantity
  for (int i = 0; i < k; ++i) {
    const Index v = b.add_row("v" + std::to_string(i), -kInf, scale * c[i]);
    b.add_coef(v, z[i], scale), b.add_coef(v, x[i], -scale * u[i]);
    if (l[i] == 0) continue;
    const Index w = b.add_row("w" + std::to_string(i), 0.0, kInf);
    b.add_coef(w, z[i], 1.0), b.add_coef(w, x[i], -l[i]);
  }
  const Index d = b.add_row("demand", demand, kInf);
  for (int i = 0; i < k; ++i) b.add_coef(d, z[i], dz[i]);
  if (f.cont) b.add_coef(d, s, 1.0);
  if (capacity) {
    const Index q = b.add_row("cap", -kInf, cap);
    for (int i = 0; i < k; ++i) if (bx[i]) b.add_coef(q, x[i], bx[i]);
  }
  if (mixed) {
    const Index q = b.add_row("mix", -kInf, side);
    for (int i = 0; i < k; ++i) {
      if (mz[i]) b.add_coef(q, z[i], mz[i]);
      if (mx[i]) b.add_coef(q, x[i], mx[i]);
    }
  }
  if (cross) {
    const Index q = b.add_row("cross", 0.0, kInf);
    b.add_coef(q, z[0], 1.0), b.add_coef(q, x[1], -2.0);
  }
  if (f.chain) {
    const Index q = b.add_row("chain", -kInf, 0.0);
    b.add_coef(q, x[0], 1.0), b.add_coef(q, x[1], -f.per);
  }
  f.m = b.build();
  const double cost_s = f.cont ? f.m.obj[s] : 0.0, up_s = f.cont ? f.m.col_ub[s] : 0.0;
  std::vector<int> vz(lz), vx(lx);
  while (true) {
    bool ok = true;
    int have = 0, used = 0, mix = 0;
    double obj = 0.0;
    for (int i = 0; i < k; ++i) {
      ok = ok && vz[i] <= u[i] * vx[i] + c[i] && (l[i] == 0 || vz[i] >= l[i] * vx[i]);
      have += dz[i] * vz[i], used += bx[i] * vx[i], mix += mz[i] * vz[i] + mx[i] * vx[i];
      obj += cz[i] * vz[i] + cx[i] * vx[i];
    }
    ok = ok && (!capacity || used <= cap) && (!mixed || mix <= side) && (!cross || vz[0] >= 2 * vx[1]) &&
         (!f.chain || vx[0] <= f.per * vx[1]);
    const double need = std::max(0, demand - have);
    ok = ok && need <= up_s;
    if (ok) {
      std::vector<double> p;
      for (int i = 0; i < k; ++i) p.push_back(vz[i]), p.push_back(vx[i]);
      if (f.cont) p.push_back(need);
      f.points.push_back(p);
      if (f.cont && need < up_s) p.back() = up_s, f.points.push_back(p);
      f.best = std::min(f.best, obj + cost_s * need);
    }
    int i = 0;
    for (; i < 2 * k; ++i) {
      int& v = i < k ? vz[i] : vx[i - k];
      if (++v <= (i < k ? uz[i] : ux[i - k])) break;
      v = i < k ? lz[i] : lx[i - k];
    }
    if (i == 2 * k) break;
  }
  return f;
}

MipProblem problem_of(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

CutData data_of(const MipProblem& p, int mode, LotSizing lots = LotSizing::Decide) {
  const LotBounds scope(mode);
  CutData d;
  d.build(p, lots);
  return d;
}

bool acts(const CutData& d) { return d.num_quantities > 0; }

// p beside `more` integer columns that stand in no row.
MipProblem with_idle(MipProblem p, int more) {
  for (int i = 0; i < more; ++i) {
    p.A.append(nullptr, nullptr, 0);
    p.cost.push_back(0.0), p.col_lb.push_back(0.0), p.col_ub.push_back(5.0), p.is_int.push_back(1);
  }
  return p;
}

// One row lo <= a z + b x <= up over two integer columns, z in [0, 40].
struct Pair {
  double a = 1.0, b = -10.0, lo = -kInf, up = 0.0;
  double lx = 0.0, ux = 4.0, uz = 40.0;
  bool int_x = true, int_z = true;
};
CutData data_of(const Pair& q, int mode = 1) {
  ModelBuilder b;
  const Index z = b.add_col("z", 1.0, 0.0, q.uz, q.int_z ? VarType::Integer : VarType::Continuous);
  const Index x = b.add_col("x", 1.0, q.lx, q.ux, q.int_x ? VarType::Integer : VarType::Continuous);
  const Index r = b.add_row("r", q.lo, q.up);
  b.add_coef(r, z, q.a), b.add_coef(r, x, q.b);
  return data_of(problem_of(b.build()), mode);
}

// Items in groups, each group with a demand: z of an item in lots x of 10 (x <= z <= 10 x), what is short or over in
// continuous columns, the groups joined by a capacity on the lots. more: that many binaries beside it, in covering rows
// of their own, so that the quantities are no tenth of the integer columns.
Model lots_model(Rng& r, int groups, int items, int more = 0) {
  ModelBuilder b;
  const int n = groups * items;
  std::vector<Index> z, x;
  for (int i = 0; i < n; ++i) {
    z.push_back(b.add_col("z" + std::to_string(i), r.in(1, 5), 0.0, 60.0, VarType::Integer));
    x.push_back(b.add_col("x" + std::to_string(i), r.in(20, 60), 0.0, 6.0, VarType::Integer));
    const Index v = b.add_row("v" + std::to_string(i), -kInf, 0.0), w = b.add_row("w" + std::to_string(i), 0.0, kInf);
    b.add_coef(v, z[i], 1.0), b.add_coef(v, x[i], -10.0);
    b.add_coef(w, z[i], 1.0), b.add_coef(w, x[i], -1.0);
  }
  for (int g = 0; g < groups; ++g) {
    const std::string at = std::to_string(g);
    const Index under = b.add_col("s" + at, 30.0, 0.0, 50.0, VarType::Continuous);
    const Index over = b.add_col("o" + at, 2.0, 0.0, 50.0, VarType::Continuous);
    const double demand = 12.0 * items + r.in(1, 9) + 0.5;
    const Index d = b.add_row("d" + at, demand, demand);
    for (int i = 0; i < items; ++i) b.add_coef(d, z[g * items + i], i % 3 == 2 ? 2.0 : 1.0);
    b.add_coef(d, under, 1.0), b.add_coef(d, over, -1.0);
  }
  const Index cap = b.add_row("cap", -kInf, 4.0 * n);
  for (int i = 0; i < n; ++i) b.add_coef(cap, x[i], r.in(2, 5));
  std::vector<Index> y;
  for (int i = 0; i < more; ++i) y.push_back(b.add_col("y" + std::to_string(i), r.in(20, 40), 0.0, 1.0, VarType::Integer));
  for (const Index j : y) b.add_coef(cap, j, 0.25);  // one model with the lots, not a part of its own
  for (int c = 0; c < more / 5; ++c) {
    const Index q = b.add_row("c" + std::to_string(c), 15.0, kInf);
    std::vector<char> in(y.size(), 0);
    for (int e = 0; e < 12; ++e) {
      const int j = e == 0 ? 5 * c + 1 : r.in(0, more - 1);
      if (!in[static_cast<size_t>(j)]) b.add_coef(q, y[static_cast<size_t>(j)], r.in(3, 9));
      in[static_cast<size_t>(j)] = 1;
    }
  }
  return b.build();
}

SolverParams counted_params() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.time_limit = 60.0;
  p.node_limit = 60;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// A solve in a mode, and what it added to the process's counts.
struct Counted {
  SolveResult r;
  LotSizingCounts d;
};
Counted solve_at(const Model& m, const SolverParams& p, int mode) {
  const LotBounds scope(mode);
  const LotSizingCounts a = lot_sizing_counts();
  Counted c;
  c.r = solve(m, p);
  c.d = lot_sizing_counts();
  c.d.decided -= a.decided, c.d.acting -= a.acting, c.d.told_yes -= a.told_yes, c.d.told_no -= a.told_no;
  return c;
}

// The same search, to its Work.
bool same_run(const SolveResult& a, const SolveResult& b) {
  return a.status == b.status && a.objective == b.objective && a.bound == b.bound && a.x == b.x &&
         a.stats.nodes == b.stats.nodes && a.stats.lp_iterations == b.stats.lp_iterations && a.stats.work == b.stats.work;
}

}  // namespace

// The switch: off by default, a test's value over the environment's, values that it does not have are off.
TEST(lot_bounds_mode) {
  if (!std::getenv("MILP_LOT_BOUNDS")) CHECK_EQ(lot_bounds_mode(), 0);
  for (int v = 0; v <= 5; ++v) {
    const LotBounds scope(v);
    CHECK_EQ(lot_bounds_mode(), v <= 3 ? v : 0);
  }
}

// What makes a quantity, one row at a time: from both sides of each condition.
TEST(lot_bounds_quantities) {
  const auto is = [](const CutData& d) { return acts(d) && d.quantity[0] && !d.quantity[1]; };
  Pair q;
  CHECK(is(data_of(q)) && is(data_of(q, 3)));
  CHECK(!acts(data_of(q, 0)) && !acts(data_of(q, 2)));
  {
    const CutData d = data_of(q);
    CHECK(d.lot_sizing && d.num_quantities == 1 && d.num_lot_rows == 1 && d.num_int_cols == 2);
    REQUIRE(d.vub[0].size() == 1);
    CHECK(d.vub[0][0].y == 1 && d.vub[0][0].coef == 10.0 && d.vub[0][0].constant == 0.0);
    CHECK(d.vlb[0].empty() && d.vub[1].empty() && d.vlb[1].empty() && d.row_vb[0] && !d.row_vb[1]);
    const CutData off = data_of(q, 0);
    CHECK(off.vub[0].empty() && !off.row_vb[0] && off.quantity.empty() && !off.lot_sizing && off.num_int_cols == 0);
  }
  const auto with = [&](auto&& change) {
    Pair c;
    change(c);
    return data_of(c);
  };
  // The lots: a binary is a switch, a column with one step or none is no count, a continuous one neither.
  CHECK(!acts(with([](Pair& c) { c.ux = 1.0; })));
  CHECK(!acts(with([](Pair& c) { c.lx = 3.0; })));
  CHECK(is(with([](Pair& c) { c.lx = 2.0; })));
  CHECK(!acts(with([](Pair& c) { c.lx = c.ux = 2.0; })));
  CHECK(!acts(with([](Pair& c) { c.int_x = false; })));
  // The quantity: a range above 1, and an integer column (a continuous one has its variable bound without the rule).
  CHECK(!acts(with([](Pair& c) { c.uz = 1.0; })));
  CHECK(is(with([](Pair& c) { c.uz = 2.0; })));
  {
    const CutData d = with([](Pair& c) { c.int_z = false; });
    CHECK(!acts(d) && d.vub[0].size() == 1);
  }
  // The coefficients: of one size there is none, whatever the signs; the larger one is the lots'.
  CHECK(!acts(with([](Pair& c) { c.b = -1.0; })));
  CHECK(!acts(with([](Pair& c) { c.a = 3.0, c.b = 3.0, c.up = 30.0; })));
  CHECK(is(with([](Pair& c) { c.b = -1.5; })));
  CHECK(is(with([](Pair& c) { c.a = 0.02, c.b = -1.0; })));
  {
    const CutData d = with([](Pair& c) { c.a = 10.0, c.b = -1.0, c.ux = 40.0, c.uz = 4.0; });
    CHECK(acts(d) && !d.quantity[0] && d.quantity[1]);
  }
  // Both sides of a row, and a negative coefficient: -2 z + 10 x in [-4, 6] is 5 x - 3 <= z <= 5 x + 2.
  {
    const CutData d = with([](Pair& c) { c.a = -2.0, c.b = 10.0, c.lo = -4.0, c.up = 6.0; });
    REQUIRE(is(d) && d.vub[0].size() == 1 && d.vlb[0].size() == 1);
    CHECK(d.vub[0][0].coef == 5.0 && d.vub[0][0].constant == 2.0);
    CHECK(d.vlb[0][0].coef == 5.0 && d.vlb[0][0].constant == -3.0);
  }
  // Once a quantity, its other rows of two integer columns are bounds too: z >= x, and z <= 7 y with a binary y; not one
  // with a fixed column. Only the row with the lots counts.
  {
    ModelBuilder b;
    const Index z = b.add_col("z", 1.0, 0.0, 40.0, VarType::Integer), x = b.add_col("x", 1.0, 0.0, 4.0, VarType::Integer);
    const Index y = b.add_col("y", 1.0, 0.0, 1.0, VarType::Integer), f = b.add_col("f", 1.0, 2.0, 2.0, VarType::Integer);
    const auto row = [&](double lo, double up, Index j, double a, Index k, double c) {
      const Index r = b.add_row("r" + std::to_string(j) + std::to_string(k) + std::to_string(lo), lo, up);
      b.add_coef(r, j, a), b.add_coef(r, k, c);
    };
    row(-kInf, 0.0, z, 1.0, x, -10.0);
    row(0.0, kInf, z, 1.0, x, -1.0);
    row(-kInf, 0.0, z, 1.0, y, -7.0);
    row(-kInf, 60.0, z, 1.0, f, 5.0);
    const CutData d = data_of(problem_of(b.build()), 1);
    CHECK(is(d) && d.num_lot_rows == 1);
    CHECK_EQ(d.vub[0].size(), size_t{2});
    REQUIRE(d.vlb[0].size() == 1);
    CHECK(d.vlb[0][0].y == 1 && d.vlb[0][0].coef == 1.0);
  }
}

// The data on small models: the quantities are those of the definition, every bound of theirs holds at every feasible
// point, and a switched-off rule leaves nothing.
TEST(lot_bounds_data) {
  Rng r(1293);
  int quantities = 0, bounds = 0, on_switches = 0, chained = 0;
  for (int t = 0; t < 300; ++t) {
    const Small f = make_small(r);
    const MipProblem p = problem_of(f.m);
    const CutData off = data_of(p, 0), on = data_of(p, 1), told = data_of(p, 1, LotSizing::Yes);
    CHECK(off.quantity.empty() && !off.lot_sizing);
    CHECK(told.lot_sizing && told.quantity == on.quantity);
    const SparseMatrix rows = p.A.transpose();
    std::vector<char> want(static_cast<size_t>(p.num_cols()), 0), beside(want);
    for (Index i = 0; i < p.num_rows(); ++i) {
      if (rows.end(i) - rows.begin(i) != 2) continue;
      for (int side = 0; side < 2; ++side) {
        const Index a = rows.begin(i) + side, b = rows.begin(i) + 1 - side, j = rows.index[a], k = rows.index[b];
        if (!p.is_int[j] || !p.is_int[k] || std::abs(rows.value[a]) >= std::abs(rows.value[b])) continue;
        (p.col_ub[k] - p.col_lb[k] > 1.0 && p.col_ub[j] - p.col_lb[j] > 1.0 ? want : beside)[static_cast<size_t>(j)] = 1;
      }
    }
    for (Index j = 0; j < p.num_cols(); ++j) {
      const bool is = !on.quantity.empty() && on.quantity[j];
      CHECK_EQ(is, want[static_cast<size_t>(j)] != 0);
      if (!p.is_int[j]) continue;
      CHECK(off.vub[j].empty() && off.vlb[j].empty() && !off.row_vb[j]);
      if (!is) {
        CHECK(on.vub[j].empty() && on.vlb[j].empty());
        on_switches += beside[static_cast<size_t>(j)];
        continue;
      }
      ++quantities;
      chained += f.chain && j == 1;
      bounds += static_cast<int>(on.vub[j].size() + on.vlb[j].size());
      for (const std::vector<double>& x : f.points) {
        for (const VarBound& v : on.vub[j]) CHECK(x[j] <= v.constant + v.coef * x[v.y] + 1e-9);
        for (const VarBound& v : on.vlb[j]) CHECK(x[j] >= v.constant + v.coef * x[v.y] - 1e-9);
      }
    }
  }
  std::printf("  %d quantities with %d bounds, %d of them lots of others; %d stand on a switch only\n", quantities, bounds,
              chained, on_switches);
  CHECK(quantities > 400 && bounds > quantities && chained > 20 && on_switches > 20);
}

// The share: a tenth of the integer columns is enough, one column more is not; and a sub-MIP is told, whatever its share.
TEST(lot_bounds_share) {
  for (int k = 1; k <= 4; ++k) {  // k quantities in k counts of lots
    ModelBuilder b;
    for (int i = 0; i < k; ++i) {
      const std::string at = std::to_string(i);
      const Index z = b.add_col("z" + at, 1.0, 0.0, 40.0, VarType::Integer), x = b.add_col("x" + at, 1.0, 0.0, 4.0, VarType::Integer);
      const Index v = b.add_row("v" + at, -kInf, 0.0);
      b.add_coef(v, z, 1.0), b.add_coef(v, x, -10.0);
    }
    b.add_col("s", 1.0, 0.0, 9.0, VarType::Continuous);  // no integer column: it does not count
    const MipProblem p = problem_of(b.build()), at = with_idle(p, 8 * k), above = with_idle(p, 8 * k - 1),
                     below = with_idle(p, 8 * k + 1);
    for (const MipProblem* q : {&p, &at, &above}) {
      const CutData d = data_of(*q, 1);
      CHECK(d.lot_sizing && d.num_quantities == k && d.num_lot_rows == k);
    }
    CHECK_EQ(data_of(at, 1).num_int_cols, 10 * k);
    const CutData none = data_of(below, 1);
    CHECK(!none.lot_sizing && !acts(none) && none.quantity.empty() && none.vub[0].empty() && !none.row_vb[0]);
    const CutData yes = data_of(below, 1, LotSizing::Yes), no = data_of(p, 1, LotSizing::No);
    CHECK(yes.lot_sizing && yes.num_quantities == k && yes.vub[0].size() == 1);
    CHECK(!no.lot_sizing && !acts(no) && no.quantity.empty() && no.vub[0].empty());
    const CutData off = data_of(p, 2, LotSizing::Yes);  // rule 1 is switched off
    CHECK(!off.lot_sizing && !acts(off));
  }
  // A model without quantities, told yes by its main search: nothing to use, and its own sub-MIPs are told yes too.
  const CutData none = [] {
    const Pair q;
    ModelBuilder b;
    b.add_col("z", 1.0, 0.0, q.uz, VarType::Integer);
    return data_of(problem_of(b.build()), 1, LotSizing::Yes);
  }();
  CHECK(none.lot_sizing && !acts(none) && none.quantity.empty());
  CHECK(!data_of(with_idle(MipProblem(), 3), 1).lot_sizing);
}

// Every cut with the switch holds at every feasible point: c-MIR's at the LP's point and at points with quantities at their
// variable bounds and lots fractional, and at the LP's point those of the other separators that read the data.
TEST(lot_bounds_cuts_valid) {
  Rng r(20261231);
  int models = 0, off_cuts = 0, cuts = 0, fresh = 0, other = 0, invalid = 0, chained = 0;
  const int count = milp_test::sanitized_count(4000, 8);
  for (int t = 0; t < count; ++t) {
    const Small f = make_small(r);
    if (f.points.empty()) continue;
    const MipProblem p = problem_of(f.m);
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    if (lp.solve(LpOptions()) != LpStatus::Optimal) continue;
    ++models;
    const CutData off = data_of(p, 0), on = data_of(p, 1);
    const auto holds = [&](const Cut& c, int pt) {
      double worst = -kInf;
      for (const std::vector<double>& x : f.points) {
        double act = 0.0;
        for (size_t e = 0; e < c.idx.size(); ++e) act += c.val[e] * x[c.idx[e]];
        worst = std::max(worst, act - c.rhs);
      }
      if (worst > 1e-7 * std::max(1.0, std::abs(c.rhs)) && ++invalid <= 5)
        std::printf("  model %d point %d: a feasible point cut off by %g (%s)\n", t, pt, worst, c.origin);
    };
    for (int pt = 0; pt < 4; ++pt) {
      std::vector<double> xs(lp.x(), lp.x() + p.num_cols() + lp.num_rows());
      for (int i = 0; pt > 0 && i < f.pairs; ++i) {
        const Index z = 2 * i, x = 2 * i + 1;
        xs[z] = p.col_lb[z] + (p.col_ub[z] - p.col_lb[z]) * r.in(0, 20) / 20.0;
        if (r.odds(4)) continue;
        for (Index q = p.A.begin(x); q < p.A.end(x); ++q) {  // the lots where the quantity's row is tight
          const Index row = p.A.index[q];
          if (f.m.row_names[row] != "v" + std::to_string(i)) continue;
          double a = 0.0;
          for (Index w = p.A.begin(z); w < p.A.end(z); ++w) if (p.A.index[w] == row) a = p.A.value[w];
          xs[x] = std::clamp((p.row_ub[row] - a * xs[z]) / p.A.value[q], p.col_lb[x], p.col_ub[x]);
        }
      }
      if (pt > 0 && f.chain && r.odds(2)) xs[3] = std::clamp(xs[1] / f.per, p.col_lb[3], p.col_ub[3]);  // a chain, tight
      const auto separate = [&](Separator& s, const CutData& data) {
        const SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, pt + 1};
        std::vector<Cut> made, clean;
        s.separate(ctx, made);
        for (Cut& c : made) {
          if (clean_cut(c, p.col_lb, p.col_ub, 1 << 30)) clean.push_back(c);
        }
        return clean;
      };
      const std::vector<Cut> base = separate(*make_mir_separator(), off);
      off_cuts += static_cast<int>(base.size());
      for (const Cut& c : separate(*make_mir_separator(), on)) {
        ++cuts;
        const bool is_new = std::none_of(base.begin(), base.end(), [&](const Cut& o) {
          return o.idx == c.idx && o.val == c.val && o.rhs == c.rhs;
        });
        fresh += is_new, chained += is_new && f.chain;
        holds(c, pt);
      }
      if (pt > 0) continue;
      for (const auto& make : {+[] { return make_tableau_mir_separator(); }, +[] { return make_mcf_separator(); },
                               +[] { return make_cancel_agg_separator(); }, +[] { return make_implied_bound_separator(); },
                               +[] { return make_rlt_separator(); }}) {
        for (const Cut& c : separate(*make(), on)) ++other, holds(c, pt);
      }
    }
  }
  std::printf("  %d models, %d cuts without the switch, %d with it, %d of them new (%d in chains), %d of other separators, "
              "%d invalid\n", models, off_cuts, cuts, fresh, chained, other, invalid);
  CHECK(models >= (milp_test::kSanitized ? 100 : 300));
  CHECK(fresh > (milp_test::kSanitized ? 30 : 500) && chained > 0);
  CHECK_EQ(invalid, 0);
}

// solve() with the switch, with and without presolve, at gap 0, against the optimum by enumeration.
TEST(lot_bounds_solve_enumerated) {
  Rng r(4711);
  int solved = 0, infeasible = 0, wrong = 0;
  const LotSizingCounts before = lot_sizing_counts();
  const int count = milp_test::sanitized_count(3000, 10);
  for (int t = 0; t < count; ++t) {
    const Small f = make_small(r);
    const LotBounds scope(t % 3 == 2 ? 3 : 1);
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    params.mip_rel_gap = 0.0;
    params.presolve = t % 4 < 2;
    const SolveResult s = solve(f.m, params);
    const bool ok = f.points.empty() ? s.status == Status::Infeasible
                                     : s.status == Status::Optimal &&
                                           std::abs(s.objective - f.best) <= 1e-6 * std::max(1.0, std::abs(f.best));
    (f.points.empty() ? infeasible : solved) += ok;
    if (!ok && ++wrong <= 5)
      std::printf("  model %d: status %d objective %.10g, by enumeration %.10g (%zu points)\n", t, static_cast<int>(s.status),
                  s.objective, f.best, f.points.size());
  }
  const long long acting = lot_sizing_counts().acting - before.acting;
  std::printf("  %d optimal and %d infeasible as enumerated, %d wrong; %lld searches of lot-sizing models\n", solved,
              infeasible, wrong, acting);
  CHECK(solved > count / 2 && acting > count / 4);
  CHECK_EQ(wrong, 0);
}

// The decision is the main search's: its sub-MIPs are told yes in a lot-sizing model and no in another one.
TEST(lot_bounds_sub_mips) {
  Rng r(13861);
  long long yes = 0, no = 0;
  for (int t = 0; t < 4; ++t) {
    const Model lots = lots_model(r, 3, 5), wide = lots_model(r, 2, 4, 120);
    const Counted a = solve_at(lots, counted_params(), 1), b = solve_at(wide, counted_params(), 1);
    CHECK(a.d.decided > 0 && a.d.acting == a.d.decided);
    CHECK(b.d.decided > 0 && b.d.acting == 0 && b.d.told_yes == 0);
    yes += a.d.told_yes, no += b.d.told_no;
    // The model beside the binaries has enough quantities for itself; as part of a larger one it is not asked.
    const MipProblem p = problem_of(lots), q = problem_of(wide);
    CHECK(data_of(p, 1).lot_sizing && !data_of(q, 1).lot_sizing);
    for (const MipProblem* s : {&p, &q}) {
      for (const bool told : {false, true}) {
        const LotBounds scope(1);
        const LotSizingCounts c0 = lot_sizing_counts();
        SubMipLimits lim;
        lim.min_fixed_fraction = 0.0;
        lim.node_limit = 5;
        lim.lot_sizing = told;
        std::vector<double> sol;
        solve_sub_mip(*s, s->col_lb, s->col_ub, kInf, lim, sol);
        const LotSizingCounts c1 = lot_sizing_counts();
        CHECK_EQ(c1.decided, c0.decided);
        CHECK(told ? c1.told_yes > c0.told_yes && c1.told_no == c0.told_no
                   : c1.told_no > c0.told_no && c1.told_yes == c0.told_yes);
      }
    }
    // Switched off, and with the other rule alone, nobody decides; the search is the same.
    const Counted off = solve_at(wide, counted_params(), 0);
    CHECK(off.d.decided == 0 && off.d.told_yes == 0 && off.d.told_no == 0);
    CHECK(same_run(off.r, b.r));  // no lot-sizing model: the program without the switch
  }
  std::printf("  sub-MIPs told yes: %lld, no: %lld\n", yes, no);
  CHECK(yes > 0 && no > 0);
}

// The rule changes the search of a lot-sizing model, but not with MILP_NO_CUTS=1: that ends the root's loop only, and the
// tree's separation would use it.
TEST(lot_bounds_no_cuts) {
  Rng r(13862);
  int changed = 0;
  for (int t = 0; t < 4; ++t) {
    const Model m = lots_model(r, 3, 5);
    const Counted off = solve_at(m, counted_params(), 0), on = solve_at(m, counted_params(), 1);
    CHECK(on.d.acting > 0);
    changed += !same_run(off.r, on.r);
    const milp_test::ScopedEnv env("MILP_NO_CUTS", "1");
    const Counted off_none = solve_at(m, counted_params(), 0), on_none = solve_at(m, counted_params(), 1);
    CHECK(on_none.d.decided == 0 && on_none.d.told_yes == 0 && on_none.d.told_no > 0);
    CHECK(same_run(off_none.r, on_none.r));
  }
  CHECK(changed > 0);
}

// Two solves at the same time, one of a lot-sizing model and one of another: each is the run it is alone.
TEST(lot_bounds_two_solves) {
  Rng r(13863);
  const LotBounds scope(1);
  for (int t = 0; t < 3; ++t) {
    const Model lots = lots_model(r, 3, 5), wide = lots_model(r, 2, 4, 120);
    const SolveResult a = solve(lots, counted_params()), b = solve(wide, counted_params());
    SolveResult a2, b2;
    std::thread other([&] { b2 = solve(wide, counted_params()); });
    a2 = solve(lots, counted_params());
    other.join();
    CHECK(same_run(a, a2));
    CHECK(same_run(b, b2));
  }
}
