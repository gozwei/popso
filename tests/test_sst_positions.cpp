// MILP_SST_CONT=2 (T-1385, the default since T-1422): the leader rows (search/sst.hpp) on the positions of
// interchangeable items in problems with an objective, along the widest range first. What is an orbit of positions and
// which goes first, on small models by hand; the pass's limits; the switches that turn it off; starts that break the
// rows; and small packing and sequencing models against enumeration: for fixed order binaries the positions are a system
// of difference constraints with integer data, so the integer positions hold an optimum whatever the costs of the
// positions are.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "milp/core/model.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/sst.hpp"
#include "milp/search/symmetry.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ScopedEnv;

namespace {

using Pairs = std::vector<std::pair<Index, Index>>;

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

struct Packing {
  Model m;
  int items = 0, axes = 0;
  std::vector<int> type;          // of each item
  std::vector<Index> x[2];        // positions, by axis
  int size[2] = {0, 0};           // of the container
  double best = kInf;             // minimised; infinite: infeasible
};

// Items of one to three types (the items of a type are interchangeable) in a container of one or two axes; optional items
// with a value or items that all have to go in; costs on the positions (equal within a type, of either sign), or the
// length used on the first axis. Positions continuous or general integers, and the big-M rows in two forms.
Packing make_packing(Rng& r) {
  Packing f;
  const int n = f.items = r.in(3, 4), d = f.axes = r.odds(3) ? 1 : 2, types = r.odds(2) ? 1 : 2;
  f.size[0] = d == 1 ? r.in(5, 11) : r.in(3, 6);
  f.size[1] = d == 1 ? 1 : r.in(2, 4);
  std::vector<int> w[2], value(types), cost[2];
  for (int a = 0; a < 2; ++a) w[a].resize(types), cost[a].assign(types, 0);
  const bool optional = !r.odds(3), length = r.odds(4), priced = r.odds(2), whole = r.odds(3), loaded_rows = r.odds(2);
  for (int t = 0; t < types; ++t) {
    w[0][t] = r.in(1, d == 1 ? 4 : 3);
    w[1][t] = d == 1 ? 1 : r.in(1, 2);
    value[t] = r.in(1, 9);
    for (int a = 0; a < d && priced; ++a) cost[a][t] = r.in(-2, 3);
  }
  for (int i = 0; i < n; ++i) f.type.push_back(i < 2 ? 0 : r.in(0, types - 1));

  ModelBuilder b;
  std::vector<Index> y(n, -1);
  const VarType pos = whole ? VarType::Integer : VarType::Continuous;
  for (int i = 0; i < n; ++i) {
    const int t = f.type[i];
    if (optional) y[i] = b.add_col("y" + std::to_string(i), -value[t], 0, 1, VarType::Binary);
    for (int a = 0; a < d; ++a) {
      // An item that is wider than the container cannot go in at all.
      const int room = std::max(0, f.size[a] - w[a][t]);
      f.x[a].push_back(b.add_col("x" + std::to_string(a) + "_" + std::to_string(i), cost[a][t], 0, room, pos));
      if (optional && loaded_rows) {
        const Index row = b.add_row("in" + std::to_string(a) + "_" + std::to_string(i), -kInf, 0);
        b.add_coef(row, f.x[a][i], 1);
        b.add_coef(row, y[i], -room);
      }
      if (f.size[a] < w[a][t]) {
        const Index row = b.add_row("no" + std::to_string(a) + "_" + std::to_string(i), -kInf, optional ? 0 : -1);
        if (optional) b.add_coef(row, y[i], 1);
        else b.add_coef(row, f.x[a][i], 1);
      }
    }
  }
  Index used = -1;
  if (length) {
    used = b.add_col("used", 2, 0, f.size[0], VarType::Continuous);
    for (int i = 0; i < n; ++i) {
      const int t = f.type[i];
      const Index row = b.add_row("used" + std::to_string(i), -kInf, optional ? 0 : -w[0][t]);
      b.add_coef(row, f.x[0][i], 1);
      b.add_coef(row, used, -1);
      if (optional) b.add_coef(row, y[i], w[0][t]);
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const Index apart = b.add_row("apart" + std::to_string(i) + "_" + std::to_string(j), optional ? -1 : 1, kInf);
      if (optional) b.add_coef(apart, y[i], -1), b.add_coef(apart, y[j], -1);
      for (int a = 0; a < d; ++a) {
        for (int up = 0; up < 2; ++up) {
          const int p = up ? j : i, q = up ? i : j;  // p before q on axis a
          const std::string name = "before" + std::to_string(a) + "_" + std::to_string(p) + "_" + std::to_string(q);
          const Index o = b.add_col(name, 0, 0, 1, VarType::Binary);
          b.add_coef(apart, o, 1);
          const Index row = b.add_row("r" + name, -kInf, f.size[a]);  // x_p + w_p <= x_q + size (1 - o) + ...
          b.add_coef(row, f.x[a][p], 1);
          b.add_coef(row, f.x[a][q], -1);
          b.add_coef(row, o, f.size[a] + w[a][f.type[p]]);
        }
      }
    }
  }
  f.m = b.build();

  // Every packing on integer positions (an item that stays out costs its cheapest free position).
  std::vector<int> at[2], in(n, 0);
  at[0].assign(n, 0), at[1].assign(n, 0);
  const std::function<void(int, double, int)> place = [&](int i, double c, int len) {
    if (i == n) {
      f.best = std::min(f.best, c + (length ? 2.0 * len : 0.0));
      return;
    }
    const int t = f.type[i];
    int room[2];
    for (int a = 0; a < 2; ++a) room[a] = f.size[a] - w[a][t];
    const auto price = [&](int a, int v) { return a < d ? static_cast<double>(cost[a][t] * v) : 0.0; };
    if (optional) {
      in[i] = 0;
      if (!loaded_rows) {
        // Its position is free in its box; where the length is paid for, the position on the first axis counts too.
        double least = 0.0;
        for (int a = 1; a < d; ++a) least += std::min(0.0, price(a, std::max(0, room[a])));
        for (int v = 0; v <= std::max(0, room[0]); ++v) place(i + 1, c + least + price(0, v), std::max(len, v));
      } else {
        place(i + 1, c, len);
      }
    }
    if (room[0] < 0 || room[1] < 0) return;
    in[i] = 1;
    for (int u = 0; u <= room[0]; ++u) {
      for (int v = 0; v <= room[1]; ++v) {
        bool clear = true;
        for (int k = 0; k < i && clear; ++k) {
          if (!in[k]) continue;
          const int s = f.type[k];
          clear = u + w[0][t] <= at[0][k] || at[0][k] + w[0][s] <= u || v + w[1][t] <= at[1][k] || at[1][k] + w[1][s] <= v;
        }
        if (!clear) continue;
        at[0][i] = u, at[1][i] = v;
        place(i + 1, c - (optional ? value[t] : 0) + price(0, u) + price(1, v), std::max(len, u + w[0][t]));
      }
    }
    in[i] = 0;
  };
  place(0, 0.0, 0);
  return f;
}

// Models of each enumeration test: 400, fewer in a sanitizer build; T1385_PER for a longer run by hand.
int per_family() {
  const char* s = std::getenv("T1385_PER");
  return s && *s ? std::atoi(s) : milp_test::sanitized_count(400, 4);
}

SolverParams exact_params(int threads, bool deterministic) {
  SolverParams sp;
  sp.verbosity = 0;
  sp.threads = threads;
  sp.deterministic = deterministic;
  sp.time_limit = 60;
  sp.mem_limit_mb = milp_test::kTestMemLimitMb;
  sp.mip_rel_gap = 0.0;
  sp.mip_abs_gap = 1e-9;
  return sp;
}

// All data are integers and so is the optimum: another answer is 1 or more away, the rows' tolerance a few 1e-6.
bool is_answer(const Packing& f, const SolveResult& r) {
  if (!std::isfinite(f.best)) return r.status == Status::Infeasible;
  return r.status == Status::Optimal && std::abs(r.objective - f.best) <= 1e-4 && f.m.violation(r.x).max() <= 1e-6;
}

// ---- Models by hand: items with a position on each axis, and rows for the pairs.

enum class Pair {
  Order,       // x_i - x_j + 20 o_ij <= 18
  Neighbours,  // the same, between i and i + 1 and round only
  Third,       // x_i - x_j + x_k + 20 o_ij <= 18 for the third item k
  RingThird,   // Neighbours, and x_i - x_(i+1) - x_(i+2) + 20 o_i <= 18 both ways round
  Width,       // no rows: x_i stands with 1 in the rows of item i and another on the next axis
  Uneven,     // x_i - 2 x_j + 20 o_ij <= 18
  NoBinary,    // x_i - x_j + 20 c_ij <= 18 with a continuous c_ij of 0 to 1
  Whole,      // x_i - x_j + 20 g_ij <= 18 with an integer g_ij of 0 to 2
};

struct Axis {
  double range;
  int items;
  Pair pair = Pair::Order;
  double cost = 1.0;  // of each position; two axes alike in everything can be exchanged as a whole
};

struct Shelf {
  Model m;
  std::vector<std::vector<Index>> x;  // by axis
};

// Neighbouring axes of as many items are of the same items: one group moves them together. fill: binaries that stand in
// every pair row with coefficient 1, no two alike.
Shelf shelf(const std::vector<Axis>& axes, int fill = 0) {
  Shelf s;
  ModelBuilder b;
  int names = 0;
  const auto name = [&] { return "n" + std::to_string(names++); };
  std::vector<Index> filler;
  for (int k = 0; k < fill; ++k) filler.push_back(b.add_col(name(), k + 1, 0, 1, VarType::Binary));
  for (const Axis& a : axes) {
    s.x.emplace_back();
    for (int i = 0; i < a.items; ++i) s.x.back().push_back(b.add_col(name(), a.cost, 0, a.range, VarType::Continuous));
  }
  std::vector<Index> kept;  // the row of a pair of items: they lie apart on one of the axes
  for (size_t t = 0; t < axes.size(); ++t) {
    const Axis& a = axes[t];
    const std::vector<Index>& x = s.x[t];
    if (t == 0 || a.items != axes[t - 1].items) kept.assign(static_cast<size_t>(a.items) * a.items, -1);
    if (a.pair == Pair::Width) continue;
    const bool ring = a.pair == Pair::Neighbours || a.pair == Pair::RingThird;
    const auto pair_row = [&](int i, int j, Index third, double third_coef) {
      const Index row = b.add_row(name(), -kInf, 18 + fill);
      b.add_coef(row, x[i], 1);
      b.add_coef(row, x[j], a.pair == Pair::Uneven ? -2 : -1);
      if (third >= 0) b.add_coef(row, third, third_coef);
      for (Index f : filler) b.add_coef(row, f, 1);
      const VarType type = a.pair == Pair::NoBinary ? VarType::Continuous
                           : a.pair == Pair::Whole  ? VarType::Integer
                                                    : VarType::Binary;
      const Index o = b.add_col(name(), 0, 0, a.pair == Pair::Whole ? 2 : 1, type);
      b.add_coef(row, o, 20);
      return o;
    };
    for (int i = 0; i < a.items; ++i) {
      if (a.pair == Pair::NoBinary) {  // the item's own binary: only permutations that move an integer column are looked for
        const Index own = b.add_row(name(), -kInf, a.range + 1);
        b.add_coef(own, x[i], 1);
        b.add_coef(own, b.add_col(name(), -1, 0, 1, VarType::Binary), 3);
      }
      for (int j = 0; j < a.items; ++j) {
        if (i == j || (ring && (i + 1) % a.items != j && (j + 1) % a.items != i)) continue;
        const bool width = t > 0 && axes[t - 1].pair == Pair::Width;
        const Index o = pair_row(i, j, a.pair == Pair::Third ? x[3 - i - j] : width ? s.x[t - 1][i] : -1, 1);
        if (a.pair == Pair::RingThird) pair_row(i, j, x[(2 * j - i + a.items) % a.items], -1);
        Index& k = kept[static_cast<size_t>(std::min(i, j)) * a.items + std::max(i, j)];
        if (k < 0) k = b.add_row(name(), 1, kInf);
        b.add_coef(k, o, 1);
      }
    }
  }
  s.m = b.build();
  return s;
}

MipProblem problem(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

SstResult leaders(const Model& m, bool positions, long long work_limit = 0, double time_limit = kInf) {
  const MipProblem p = problem(m);
  SstOptions o;
  o.mode = 3;
  o.positions = positions;
  o.work_limit = work_limit;
  o.time_limit = time_limit;
  const SstResult r = sst_reductions(p, detect_symmetry(p), {}, o);
  CHECK(r.fixed_zero.empty());  // rows only, and no marks left from the test of an orbit
  for (const auto& [l, f] : r.rows) {
    for (Index j : {l, f}) CHECK(!(p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0));
  }
  return r;
}

// The rows of all leaders of x in its order: x_0 >= x_1, ..., x_1 >= x_2, ...
Pairs chain(const std::vector<Index>& x) {
  Pairs r;
  for (size_t i = 0; i < x.size(); ++i) {
    for (size_t j = i + 1; j < x.size(); ++j) r.emplace_back(x[i], x[j]);
  }
  return r;
}

bool in(const std::vector<Index>& x, Index j) { return std::find(x.begin(), x.end(), j) != x.end(); }

#ifdef _WIN32
int fd_dup(int fd) { return _dup(fd); }
int fd_dup2(int a, int b) { return _dup2(a, b); }
int fd_close(int fd) { return _close(fd); }
int fd_of(std::FILE* f) { return _fileno(f); }
#else
int fd_dup(int fd) { return dup(fd); }
int fd_dup2(int a, int b) { return dup2(a, b); }
int fd_close(int fd) { return close(fd); }
int fd_of(std::FILE* f) { return fileno(f); }
#endif

// What f printed to stdout (the logger's lines).
std::string stdout_of(const std::function<void()>& f) {
  std::fflush(stdout);
  std::FILE* file = std::tmpfile();
  if (!file) return {};
  const int saved = fd_dup(fd_of(stdout));
  if (saved < 0 || fd_dup2(fd_of(file), fd_of(stdout)) < 0) {
    if (saved >= 0) fd_close(saved);
    std::fclose(file);
    return {};
  }
  f();
  std::fflush(stdout);
  fd_dup2(saved, fd_of(stdout));
  fd_close(saved);
  std::string s;
  std::rewind(file);
  char buf[4096];
  size_t k;
  while ((k = std::fread(buf, 1, sizeof buf, file)) > 0) s.append(buf, k);
  std::fclose(file);
  return s;
}

int count(const std::string& s, const std::string& what) {
  int n = 0;
  for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + 1)) ++n;
  return n;
}

// `boxes` equal boxes, of which all but one fit: 3 long and 2 high, in a container one box high (ends at the sum of the
// others' values, as the pigeon models do). priced: the values are the objective, else all but one box have to go in. The
// last row, over the boxes that are in, holds at every point.
Model pigeon(int boxes, bool priced = true) {
  ModelBuilder b;
  const int size[2] = {3 * (boxes - 1), 3}, w[2] = {3, 2};
  std::vector<Index> y, x[2];
  const Index in = priced ? -1 : b.add_row("in", boxes - 1, kInf);
  for (int i = 0; i < boxes; ++i) {
    y.push_back(b.add_col("y" + std::to_string(i), priced ? -10 : 0, 0, 1, VarType::Binary));
    if (!priced) b.add_coef(in, y[i], 1);
    for (int a = 0; a < 2; ++a) {
      x[a].push_back(b.add_col("x" + std::to_string(a) + "_" + std::to_string(i), 0, 0, size[a] - w[a], VarType::Continuous));
    }
  }
  for (int i = 0; i < boxes; ++i) {
    for (int j = i + 1; j < boxes; ++j) {
      const Index apart = b.add_row("apart" + std::to_string(i) + "_" + std::to_string(j), -1, kInf);
      b.add_coef(apart, y[i], -1), b.add_coef(apart, y[j], -1);
      for (int a = 0; a < 2; ++a) {
        for (int up = 0; up < 2; ++up) {
          const int p = up ? j : i, q = up ? i : j;
          const std::string name = "o" + std::to_string(a) + "_" + std::to_string(p) + "_" + std::to_string(q);
          const Index o = b.add_col(name, 0, 0, 1, VarType::Binary);
          b.add_coef(apart, o, 1);
          const Index row = b.add_row("r" + name, -kInf, size[a]);
          b.add_coef(row, x[a][p], 1), b.add_coef(row, x[a][q], -1), b.add_coef(row, o, size[a] + w[a]);
        }
      }
    }
  }
  const Index room = b.add_row("room", -kInf, boxes + 1);
  for (Index j : y) b.add_coef(room, j, 1);
  return b.build();
}

const char* const kActs = "Positions of interchangeable items: ";
const char* const kRows = " symmetry-breaking rows";

struct Run {
  SolveResult r;
  std::string log;
};
Run logged(const Model& m, SolverParams sp) {
  Run u;
  sp.verbosity = 2;
  u.log = stdout_of([&] { u.r = solve(m, sp); });
  return u;
}

}  // namespace

TEST(sst_positions_need_order_rows_for_every_pair) {
  // Every pair of four items has its order row: three leaders, all their rows on the one axis.
  const Shelf good = shelf({{10, 4}});
  const SstResult r = leaders(good.m, true);
  CHECK_EQ(r.leaders, 3);
  CHECK(r.rows == chain(good.x[0]));
  CHECK_EQ(r.first_size, 4);
  CHECK_EQ(r.first_range, 10.0);
  CHECK(!r.budget);

  // One orbit each, of which value 1 makes leaders; none of positions.
  struct Case {
    const char* what;
    Axis axis;
  };
  for (const Case& c : {Case{"no row for opposite items of a ring", {10, 4, Pair::Neighbours}},
                        Case{"a third item in the row", {10, 3, Pair::Third}},
                        Case{"a ring, opposite items only with a third in the row", {10, 4, Pair::RingThird}},
                        Case{"coefficients 1 and -2", {10, 4, Pair::Uneven}},
                        Case{"no binary column in the row", {10, 4, Pair::NoBinary}},
                        Case{"an integer column of 0 to 2 in the row", {10, 4, Pair::Whole}}}) {
    const Shelf s = shelf({c.axis});
    const SstResult any = leaders(s.m, false), none = leaders(s.m, true);
    std::printf("  %s: %d leaders on any orbit, %d on positions\n", c.what, any.leaders, none.leaders);
    CHECK(any.leaders >= 1);
    CHECK_EQ(none.leaders, 0);
    CHECK(none.empty() && !none.budget);
    CHECK_EQ(none.first_size, 0);
  }

  // Such an orbit does not stand in the way of a smaller one of positions.
  const Shelf both = shelf({{10, 4, Pair::Uneven}, {4, 3}});
  const SstResult b = leaders(both.m, true);
  CHECK_EQ(b.first_size, 3);
  CHECK(b.rows == chain(both.x[1]));
  // Nor do its columns count as members of the next orbit in that one's rows (items of variable width, looked at first).
  const Shelf widths = shelf({{12, 4, Pair::Width}, {10, 4}});
  CHECK(leaders(widths.m, true).rows == chain(widths.x[1]));
}

TEST(sst_positions_order_of_the_orbits) {
  // The longer axis first, wherever its columns stand; of two of one length the first; more items before a longer axis.
  for (const auto& [axes, first] : {std::pair(std::vector<Axis>{{4, 4}, {10, 4}}, 1), std::pair(std::vector<Axis>{{10, 4}, {4, 4}}, 0),
                                    std::pair(std::vector<Axis>{{10, 4}, {10, 4, Pair::Order, 2.0}}, 0),
                                    std::pair(std::vector<Axis>{{4, 4}, {6, 4}, {10, 4}}, 2),
                                    std::pair(std::vector<Axis>{{4, 4}, {10, 3}}, 0)}) {
    const Shelf s = shelf(axes);
    const SstResult r = leaders(s.m, true);
    REQUIRE(!r.rows.empty());
    CHECK(in(s.x[first], r.rows[0].first));
    CHECK_EQ(r.first_size, axes[first].items);
    CHECK_EQ(r.first_range, axes[first].range);
    // Items that go together stay on the first leader's axis (its followers' group moves all axes): all pairs of it.
    if (axes.back().items == axes[0].items) CHECK(r.rows == chain(s.x[first]));
  }
  // Value 1 takes the first of the two axes, here the short one.
  const Shelf s = shelf({{4, 4}, {10, 4}});
  const SstResult r = leaders(s.m, false);
  REQUIRE(!r.rows.empty());
  CHECK(in(s.x[0], r.rows[0].first));
  // Two axes that can be exchanged are one orbit of 8, and no row keeps an item's two positions apart: no leader.
  const Shelf alike = shelf({{10, 4}, {10, 4}});
  CHECK(leaders(alike.m, false).leaders >= 1);
  CHECK_EQ(leaders(alike.m, true).leaders, 0);
}

TEST(sst_positions_leave_binary_orbits) {
  // The order binaries and the binaries that say which box goes in have orbits of their own: no rows on them (leaders()
  // looks at every row), and none at all where there are no positions.
  const MipProblem p = problem(pigeon(5));
  const SstResult r = leaders(pigeon(5), true);
  CHECK(r.leaders == 4 && r.rows.size() == 10);
  for (const auto& [l, f] : r.rows) CHECK(p.col_ub[l] == 9.0 && p.col_ub[f] == 9.0);  // the long axis
  ModelBuilder b;
  const Index row = b.add_row("one", 2, 3);
  for (int i = 0; i < 6; ++i) b.add_coef(row, b.add_col("b" + std::to_string(i), 1, 0, 1, VarType::Binary), 1);
  const Model binaries = b.build();
  CHECK(detect_symmetry(problem(binaries)).num_generators() > 0);
  CHECK(leaders(binaries, true).empty());
}

TEST(sst_positions_obey_the_limits) {
  // Long rows, so that most of the pass is the test of the orbits. Wherever the limit falls, the rows are those of the
  // first leaders, and the pass ends within a row (and the orbit's list) of it.
  constexpr int kFill = 300;
  const Shelf s = shelf({{4, 6}, {10, 6}}, kFill);
  const MipProblem p = problem(s.m);
  const SstResult full = leaders(s.m, true);
  REQUIRE(full.leaders == 5 && full.rows == chain(s.x[1]) && !full.budget);
  const long long before = 2LL * (p.num_cols() + p.num_rows() + p.A.nnz());  // spent before the first orbit is looked at
  REQUIRE(full.work > before);
  int none = 0, some = 0, inside = 0;
  const long long step = std::max(1LL, (full.work - before) / 400);
  for (long long limit = before + 1; limit < full.work; limit += step) {
    const SstResult r = leaders(s.m, true, limit);
    REQUIRE(r.rows.size() <= full.rows.size());
    CHECK(std::equal(r.rows.begin(), r.rows.end(), full.rows.begin()));
    CHECK(r.budget && !r.clock_stop);
    none += r.rows.empty(), some += !r.rows.empty() && r.rows.size() < full.rows.size();
    inside += r.leaders == 0 && r.work <= limit + kFill + 60;
  }
  std::printf("  work %lld, of which %lld before the first orbit; %d limits leave no row, %d some, %d stop inside the first test\n",
              full.work, before, none, some, inside);
  CHECK(none > 0 && some > 0 && inside > 0);
  CHECK(!leaders(s.m, true, full.work).budget);

  // An orbit without order rows: the test reads all ten rows of its first member, and counts them. A limit inside stops it
  // within one row.
  const Shelf uneven = shelf({{10, 6, Pair::Uneven}}, kFill);
  const MipProblem q = problem(uneven.m);
  const long long row = kFill + 4, start = 2LL * (q.num_cols() + q.num_rows() + q.A.nnz());
  const SstResult whole = leaders(uneven.m, true);
  CHECK(whole.empty() && !whole.budget && whole.work >= start + 10 * row);
  for (long long limit = whole.work - 9 * row; limit < whole.work - 2 * row; limit += row) {
    const SstResult r = leaders(uneven.m, true, limit);
    CHECK(r.empty() && r.budget);
    CHECK(r.work > limit && r.work <= limit + row + 12);
  }

  // The clock is looked at first at the start and then once per 1e6 of work.
  const SstResult late = leaders(s.m, true, 0, 0.0);
  CHECK(late.budget && late.clock_stop && late.rows.empty());
  // Nothing to do where the limit left no row: the solve goes on with the problem as it was.
  CHECK(leaders(s.m, true, 1).empty());
}

TEST(sst_positions_obey_the_solves_limits) {
  // MILP_PRESOLVE_DEADLINE=2 (T-1358): the pass gets the work that the solve has left, and once that is used up no row is
  // added. Wherever a work limit falls, the answer is right for the model, a second run is the same, and the line on the
  // positions stands in the log only where the rows are in the problem.
  const Model m = pigeon(5);
  const ScopedEnv cont("MILP_SST_CONT", "2"), min_fix("MILP_SST_MIN_FIX", "0.1");
  const auto run = [&m](const char* level, double work_limit) {
    const ScopedEnv deadline("MILP_PRESOLVE_DEADLINE", level);
    SolverParams sp = exact_params(1, true);
    sp.work_limit = work_limit;
    return logged(m, sp);
  };
  const Run one = run("1", -1.0), two = run("2", -1.0);
  for (const Run* r : {&one, &two}) {
    CHECK(r->r.status == Status::Optimal);
    CHECK_NEAR(r->r.objective, -40.0, 1e-6);
    CHECK_EQ(count(r->log, kActs), 1);
    CHECK_EQ(count(r->log, kRows), 1);
  }
  CHECK_EQ(one.r.stats.nodes, two.r.stats.nodes);
  CHECK_EQ(one.r.stats.lp_iterations, two.r.stats.lp_iterations);
  {
    // What the pass does counts at level 2. Without the presolve steps that count more there too, level 2 has more work than
    // level 1 by the search for symmetry, and that by more with this rule's pass than without it.
    const ScopedEnv steps("MILP_PRESOLVE_OFF", "probing,cliqueext");
    const long long more = run("2", -1.0).r.stats.work - run("1", -1.0).r.stats.work;
    const ScopedEnv none("MILP_SST_CONT", "0");
    const long long without_pass = run("2", -1.0).r.stats.work - run("1", -1.0).r.stats.work;
    std::printf("  the search for symmetry is %lld of work with the pass, %lld without\n", more, without_pass);
    CHECK(without_pass > 0 && more > without_pass);
  }

  int with = 0, without = 0;
  const auto rows_at = [&](double limit) {
    const Run a = run("2", limit), b = run("2", limit);
    CHECK(a.r.status == b.r.status && a.r.x == b.r.x && a.r.stats.work == b.r.stats.work);
    CHECK(a.r.status == Status::Optimal || a.r.status == Status::IterationLimit);
    if (a.r.status == Status::Optimal) CHECK_NEAR(a.r.objective, -40.0, 1e-6);
    if (a.r.has_solution) CHECK(m.violation(a.r.x).max() <= 1e-6 && a.r.objective >= -40.0 - 1e-6);
    CHECK(a.r.bound <= -40.0 + 1e-6);
    CHECK_EQ(count(a.log, kActs), count(a.log, kRows));
    const bool rows = count(a.log, kRows) > 0;
    ++(rows ? with : without);
    return rows;
  };
  // From far below presolve's work up to the first limit that leaves room for the rows; then evenly between that limit and
  // the one before, where the pass itself is cut short.
  double below = 0.0, enough = 500.0;
  while (enough < static_cast<double>(two.r.stats.work) && !rows_at(enough)) below = enough, enough *= 1.3;
  REQUIRE(enough < static_cast<double>(two.r.stats.work));
  for (int k = 1; k < 60; ++k) rows_at(std::floor(below + (enough - below) * k / 60));
  std::printf("  %d work limits leave the rows out, %d do not (the first at %.0f of %lld)\n", without, with, enough,
              static_cast<long long>(two.r.stats.work));
  CHECK(without > 5 && with > 5);
}

TEST(sst_positions_switches) {
  const Model m = pigeon(5);
  const SolverParams sp = exact_params(1, true);
  const ScopedEnv min_fix("MILP_SST_MIN_FIX", "0.1");
  const auto run = [&](const char* value, SolverParams with, const Model& model) {
    const ScopedEnv cont("MILP_SST_CONT", value);
    return logged(model, with);
  };
  const Run on = run("2", sp, m);
  CHECK(on.r.status == Status::Optimal);
  CHECK_NEAR(on.r.objective, -40.0, 1e-6);
  // Once in the solve: neither its sub-MIPs nor the presolved problem with the rows gets them again.
  CHECK_EQ(count(on.log, kActs), 1);
  CHECK_EQ(count(on.log, kRows), 1);
  CHECK(on.log.find(std::string(kActs) + "the first 5 along a range of 9; 4 leaders, 10 rows") != std::string::npos);

  const Run unset = logged(m, sp);  // 2 is the default
  CHECK_EQ(count(unset.log, kActs), 1);
  CHECK_EQ(unset.r.stats.nodes, on.r.stats.nodes);
  CHECK_EQ(unset.r.stats.lp_iterations, on.r.stats.lp_iterations);

  // -1 (the default before) and 0: no rows with an objective, and the same solve.
  const Run off = run("0", sp, m);
  const Run before = run("-1", sp, m);
  for (const Run* r : {&off, &before}) {
    CHECK(r->r.status == Status::Optimal);
    CHECK_NEAR(r->r.objective, -40.0, 1e-6);
    CHECK_EQ(count(r->log, kActs), 0);
    CHECK_EQ(count(r->log, kRows), 0);
    CHECK_EQ(r->r.stats.nodes, off.r.stats.nodes);
    CHECK_EQ(r->r.stats.lp_iterations, off.r.stats.lp_iterations);
  }
  // 1: rows, but not this rule's.
  const Run any = run("1", sp, m);
  CHECK_EQ(count(any.log, kActs), 0);
  CHECK_EQ(count(any.log, kRows), 1);

  // Off with the machinery it stands on.
  SolverParams no_symmetry = sp;
  no_symmetry.symmetry = false;
  CHECK_EQ(count(run("2", no_symmetry, m).log, kRows), 0);
  {
    const ScopedEnv e("MILP_NO_SYMMETRY", "1");
    CHECK_EQ(count(run("2", sp, m).log, kRows), 0);
  }
  {
    const ScopedEnv e("MILP_SST", "0");
    CHECK_EQ(count(run("2", sp, m).log, kRows), 0);
  }

  // A problem without an objective: as at -1.
  const Model feasible = pigeon(5, false);
  const Run zero_on = run("2", sp, feasible), zero_before = run("-1", sp, feasible);
  CHECK_EQ(count(zero_on.log, kActs), 0);
  CHECK_EQ(count(zero_on.log, kRows), 1);
  CHECK_EQ(count(zero_before.log, kRows), 1);
  CHECK_EQ(zero_on.r.stats.nodes, zero_before.r.stats.nodes);
  CHECK_EQ(zero_on.r.stats.lp_iterations, zero_before.r.stats.lp_iterations);

  // The last row with squares of the positions, alike for all boxes (at most 0.41 more: every point still holds it): not a
  // linear problem, no rows.
  Model quad = m;
  const Index extra = quad.num_rows() - 1;
  REQUIRE(quad.row_names[extra] == "room");
  for (Index j = 0; j < quad.num_cols(); ++j) {
    if (quad.col_names[j].rfind("x0_", 0) != 0) continue;
    quad.qr_row.push_back(extra), quad.qr_i.push_back(j), quad.qr_j.push_back(j), quad.qr_val.push_back(1e-3);
  }
  REQUIRE(quad.has_quadratic_rows());
  CHECK_EQ(count(run("2", sp, quad).log, kActs), 0);

  // A sub-MIP's presolve does not ask for such rows.
  PresolveOptions o;
  o.lift_sym_positions = true;
  CHECK(!sub_mip_presolve_options(o).lift_sym_positions);
}

TEST(sst_positions_keep_the_optimum) {
  // The rows on the model as written, then the solves against enumeration: switch off; on; on with 3 threads, not
  // deterministic. Every fourth model without presolve.
  Rng r(1231);
  int wrong = 0, optimal = 0, infeasible = 0, acted = 0, widest_first = 0;
  const int models = per_family();
  for (int k = 0; k < models; ++k) {
    const Packing f = make_packing(r);
    const MipProblem p = problem(f.m);
    const SstResult res = leaders(f.m, true);
    acted += !res.rows.empty();
    double widest = 0.0;
    for (int a = 0; a < f.axes; ++a) {
      for (const auto& [l, e] : res.rows) {
        CHECK(in(f.x[a], l) == in(f.x[a], e));  // both on one axis, with the same numbers
        if (in(f.x[a], l)) widest = std::max(widest, p.col_ub[l] - p.col_lb[l]);
        CHECK(p.cost[l] == p.cost[e] && p.col_lb[l] == p.col_lb[e] && p.col_ub[l] == p.col_ub[e]);
      }
    }
    CHECK(res.first_range >= widest || res.first_size > 2);  // a smaller orbit can be a wider one
    widest_first += !res.rows.empty() && res.first_range >= widest;
    for (int arm = 0; arm < 3; ++arm) {
      const ScopedEnv env("MILP_SST_CONT", arm == 0 ? "0" : "2");
      SolverParams sp = exact_params(arm == 2 ? 3 : 1, arm != 2);
      sp.presolve = k % 4 != 0;
      const SolveResult s = solve(f.m, sp);
      if (!is_answer(f, s)) {
        ++wrong;
        std::fprintf(stderr, "  model %d arm %d: %s %.10g, by enumeration %.10g\n", k, arm, to_string(s.status), s.objective, f.best);
      }
      optimal += s.status == Status::Optimal, infeasible += s.status == Status::Infeasible;
    }
  }
  std::printf("  the rows act on %d of %d models, the widest range first on %d; 3 solves each: %d optimal, %d infeasible, %d wrong\n",
              acted, models, widest_first, optimal, infeasible, wrong);
  CHECK_EQ(wrong, 0);
  CHECK(acted >= models / 2);
  CHECK(infeasible >= models / 50);
}

TEST(sst_positions_keep_a_start_that_breaks_the_rows) {
  // By hand: the start is an optimum whose positions run against the leaders, so no point of the problem with the rows. It
  // stays the answer, proven.
  const Model m = pigeon(5);
  std::vector<double> start(m.num_cols(), 0.0);
  std::vector<Index> x0;
  for (Index j = 0; j < m.num_cols(); ++j) {
    const std::string& n = m.col_names[j];
    if (n[0] == 'y') start[j] = n != "y4";
    if (n.rfind("x0_", 0) == 0) start[j] = n == "x0_4" ? 9.0 : 3.0 * (n[3] - '0'), x0.push_back(j);
    if (n.rfind("o0_", 0) == 0) start[j] = n[3] < n[5] && n[5] != '4';  // o0_p_q: box p lies before box q
  }
  REQUIRE(m.violation(start).max() <= 1e-9);
  const SstResult rows = leaders(m, true);
  int broken = 0;
  for (const auto& [l, f] : rows.rows) broken += start[l] < start[f];
  CHECK_EQ(rows.rows.size(), 10u);
  CHECK_EQ(broken, 9);  // all but the row of boxes 3 and 4: both stand at 9 (box 4 is not in)
  for (int threads : {1, 3}) {
    for (const char* checked : {"0", "1"}) {  // MILP_START_CHECK drops the objective of starts that nothing stands behind
      const ScopedEnv cont("MILP_SST_CONT", "2"), check("MILP_START_CHECK", checked);
      const SolveResult r = solve(m, exact_params(threads, threads == 1), start);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, -40.0, 1e-6);
      CHECK_NEAR(r.bound, -40.0, 1e-6);
      CHECK(m.violation(r.x).max() <= 1e-6);
    }
  }

  // On the models of the enumeration: an optimum moved by generators of the group until the rows refuse it, and the worst
  // point that a search with the objective turned round finds, moved in the same way.
  Rng g(77);
  int refused = 0, worse = 0, wrong = 0;
  const int models = per_family() / 2;
  for (int k = 0; k < models; ++k) {
    const Packing f = make_packing(g);
    if (!std::isfinite(f.best)) continue;
    const MipProblem p = problem(f.m);
    const Symmetry s = detect_symmetry(p);
    const SstResult res = leaders(f.m, true);
    if (res.rows.empty()) continue;
    const MipProblem q = apply_sst(p, res);
    for (int turned = 0; turned < 2; ++turned) {
      Model away = f.m;
      if (turned) {
        for (double& c : away.obj) c = -c;
      }
      std::vector<double> x;
      {
        const ScopedEnv env("MILP_SST_CONT", "0");
        x = solve(away, exact_params(1, true)).x;
      }
      if (x.size() != static_cast<size_t>(f.m.num_cols())) continue;
      for (int t = 0; t < 20 && q.max_violation(x) <= 1e-3; ++t) {
        const std::vector<double> old = x;
        for (const auto& [from, to] : s.gens[g.in(0, s.num_generators() - 1)]) x[to] = old[from];
      }
      REQUIRE(f.m.violation(x).max() <= 1e-6);
      if (q.max_violation(x) <= 1e-3) continue;
      ++refused;
      worse += p.objective(x) > f.best + 0.5;
      const ScopedEnv env("MILP_SST_CONT", "2");
      SolverParams sp = exact_params(k % 2 ? 3 : 1, k % 2 == 0);
      sp.presolve = k % 4 > 1;
      const SolveResult r = solve(f.m, sp, x);
      if (!is_answer(f, r)) {
        ++wrong;
        std::fprintf(stderr, "  model %d, start %d: %s %.10g, by enumeration %.10g, the start %.10g\n", k, turned, to_string(r.status),
                     r.objective, f.best, p.objective(x));
      }
    }
  }
  std::printf("  %d starts that the rows refuse, %d of them no optimum: %d wrong\n", refused, worse, wrong);
  CHECK_EQ(wrong, 0);
  CHECK(refused >= models / 2);
  CHECK(worse >= models / 8);
}
