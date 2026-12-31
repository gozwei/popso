// MILP_BRANCH_NET (T-1310; on by default since T-1317): integer columns that are a network once the others have values
// are branched on last (search/branch_net.hpp). First the split: the two kinds of model it is for, and what must send a
// column to the others. Then its argument on random small models: with the others at any whole numbers the LP over the
// network's columns has a whole-number optimum. Then whole solves of small fixed-charge networks, against the optimum
// by enumeration.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/branch_net.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Terms = std::vector<std::pair<Index, double>>;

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
};

// A model by its columns and rows.
struct Sys {
  ModelBuilder b;
  Index cols = 0, rows = 0;
  Index col(double cost, double lb = 0.0, double ub = 1.0, VarType type = VarType::Integer) {
    b.add_col("x" + std::to_string(cols), cost, lb, ub, type);
    return cols++;
  }
  void row(double lb, double ub, const Terms& a) {
    b.add_row("r" + std::to_string(rows), lb, ub);
    for (const auto& [j, v] : a) b.add_coef(rows, j, v);
    ++rows;
  }
  NetColumns split() {
    MipProblem p;
    REQUIRE(MipProblem::from_model(b.build(), &p));
    const NetColumns nc = find_net_columns(p);
    CHECK_EQ(nc.ints, nc.in_net + nc.rest);
    CHECK_EQ(static_cast<Index>(std::count(nc.net.begin(), nc.net.end(), 1)), nc.in_net);
    return nc;
  }
};

// Commodities sent through a directed graph whose arcs cost something to open. No capacity is shared, so with the arcs
// chosen every commodity takes its cheapest path: the optimum by enumeration of the arcs.
struct FixedCharge {
  struct Arc {
    int from, to;
    double open, unit;
  };
  struct Commodity {
    int from, to, demand;
  };
  int nodes;
  std::vector<Arc> arcs;
  std::vector<Commodity> goods;
  int room;  // an open arc has room for so many times the demand: 1 is the tight model, more leaves half-open arcs in the LP

  // A ring, so that there is always a path, and `chords` further arcs.
  FixedCharge(Rng& rng, int n, int chords, int commodities, int times) : nodes(n), room(times) {
    const auto arc = [&](int a, int b) {
      arcs.push_back({a, b, static_cast<double>(rng.in(20, 60)), static_cast<double>(rng.in(0, 2))});
    };
    for (int v = 0; v < n; ++v) arc(v, (v + 1) % n);
    for (int c = 0; c < chords; ++c) {
      const int a = rng.in(0, n - 1);
      arc(a, (a + rng.in(2, n - 1)) % n);
    }
    for (int k = 0; k < commodities; ++k) {
      const int a = rng.in(0, n - 1);
      goods.push_back({a, (a + rng.in(1, n - 1)) % n, rng.in(1, 3)});
    }
  }

  // The arcs' columns first, then the flows, commodity by commodity.
  Sys sys() const {
    Sys s;
    for (const Arc& a : arcs) s.col(a.open);
    for (const Commodity& g : goods) {
      std::vector<Terms> balance(static_cast<size_t>(nodes));
      for (size_t a = 0; a < arcs.size(); ++a) {
        const Index x = s.col(arcs[a].unit, 0.0, g.demand);
        s.row(-kInf, 0.0, {{x, 1.0}, {static_cast<Index>(a), -static_cast<double>(room * g.demand)}});
        balance[static_cast<size_t>(arcs[a].from)].emplace_back(x, 1.0);
        balance[static_cast<size_t>(arcs[a].to)].emplace_back(x, -1.0);
      }
      for (int v = 0; v < nodes; ++v) {
        const double out = v == g.from ? g.demand : v == g.to ? -g.demand : 0.0;
        s.row(out, out, balance[static_cast<size_t>(v)]);
      }
    }
    return s;
  }

  double optimum() const {
    const size_t n = static_cast<size_t>(nodes);
    double best = kInf;
    for (unsigned open = 0; open < 1u << arcs.size(); ++open) {
      std::vector<double> d(n * n, kInf);
      for (size_t v = 0; v < n; ++v) d[v * n + v] = 0.0;
      double cost = 0.0;
      for (size_t a = 0; a < arcs.size(); ++a) {
        if (!(open >> a & 1u)) continue;
        cost += arcs[a].open;
        double& e = d[static_cast<size_t>(arcs[a].from) * n + static_cast<size_t>(arcs[a].to)];
        e = std::min(e, arcs[a].unit);
      }
      for (size_t k = 0; k < n; ++k)
        for (size_t i = 0; i < n; ++i)
          for (size_t j = 0; j < n; ++j) d[i * n + j] = std::min(d[i * n + j], d[i * n + k] + d[k * n + j]);
      for (const Commodity& g : goods) cost += g.demand * d[static_cast<size_t>(g.from) * n + static_cast<size_t>(g.to)];
      best = std::min(best, cost);
    }
    return best;
  }
};

SolverParams params(int threads, bool det) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = det;
  p.mip_rel_gap = 0.0;
  p.time_limit = 120.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

}  // namespace

TEST(branch_net_fixed_charge) {
  Rng rng(1);
  const FixedCharge f(rng, 5, 3, 12, 1);
  const NetColumns nc = f.sys().split();
  CHECK_EQ(nc.rest, 8);
  CHECK_EQ(nc.rest_costed, 8);
  CHECK_EQ(nc.in_net, 8 * 12);
  CHECK_EQ(nc.net_rows, 5 * 12);
  CHECK_EQ(nc.sign, 0);
  for (Index a = 0; a < 8; ++a) CHECK(!nc.net[static_cast<size_t>(a)]);
  CHECK(nc.use());  // 8 of 104 columns
  // With as many arcs and few commodities the arcs are more than a tenth: the same split, not used.
  const FixedCharge few(rng, 5, 3, 6, 2);
  const NetColumns nf = few.sys().split();
  CHECK_EQ(nf.rest, 8);
  CHECK_EQ(nf.in_net, 8 * 6);
  CHECK(!nf.use());
}

// Customers assigned to sites, each open site with room for 4: the assignments meet in the customers' and the sites' rows,
// all with a plus, so one of the two kinds of rows is reflected.
TEST(branch_net_assignment_to_sites) {
  constexpr Index kSites = 3, kCustomers = 10;
  Sys s;
  for (Index i = 0; i < kSites; ++i) s.col(50.0);
  for (Index c = 0; c < kCustomers; ++c) {
    Terms once;
    for (Index i = 0; i < kSites; ++i) once.emplace_back(s.col(1.0 + static_cast<double>((c * 7 + i * 5) % 11)), 1.0);
    s.row(1.0, 1.0, once);
  }
  for (Index i = 0; i < kSites; ++i) {
    Terms room{{i, -4.0}};
    for (Index c = 0; c < kCustomers; ++c) room.emplace_back(kSites + c * kSites + i, 1.0);
    s.row(-kInf, 0.0, room);
  }
  const NetColumns nc = s.split();
  CHECK_EQ(nc.rest, kSites);
  CHECK_EQ(nc.in_net, kSites * kCustomers);
  CHECK_EQ(nc.net_rows, kSites + kCustomers);
  CHECK_EQ(nc.sign, 0);
  CHECK(nc.use());
}

TEST(branch_net_continuous_column) {
  Sys s;
  const Index a = s.col(1.0), b = s.col(1.0), c = s.col(1.0), d = s.col(1.0);
  const Index u = s.col(1.0, 0.0, 5.0, VarType::Continuous);
  s.row(-kInf, 1.0, {{a, 1.0}, {b, 1.0}, {u, 1.0}});
  s.row(-kInf, 1.0, {{c, 1.0}, {d, 1.0}});
  const NetColumns nc = s.split();
  CHECK_EQ(nc.ints, 4);
  CHECK(!nc.net[static_cast<size_t>(a)] && !nc.net[static_cast<size_t>(b)] && !nc.net[static_cast<size_t>(u)]);
  CHECK(nc.net[static_cast<size_t>(c)] && nc.net[static_cast<size_t>(d)]);
}

TEST(branch_net_coefficients_off_the_scale) {
  {
    // A multiple of the scale: that column alone.
    Sys s;
    const Index a = s.col(1.0), b = s.col(1.0), c = s.col(1.0);
    s.row(-kInf, 1.5, {{a, 0.5}, {b, 0.5}, {c, 1.0}});
    const NetColumns nc = s.split();
    CHECK(nc.net[static_cast<size_t>(a)] && nc.net[static_cast<size_t>(b)] && !nc.net[static_cast<size_t>(c)]);
  }
  {
    // No multiple: with c = 1 the row says a + b <= 1.5, so every column of it.
    Sys s;
    const Index a = s.col(1.0), b = s.col(1.0), c = s.col(1.0), d = s.col(1.0);
    s.row(-kInf, 3.0, {{a, 1.0}, {b, 1.0}, {c, 1.5}});
    s.row(-kInf, 1.0, {{c, 1.0}, {d, 1.0}});
    const NetColumns nc = s.split();
    CHECK(!nc.net[static_cast<size_t>(a)] && !nc.net[static_cast<size_t>(b)] && !nc.net[static_cast<size_t>(c)]);
    CHECK(nc.net[static_cast<size_t>(d)]);
  }
}

// A side that is no multiple of the scale bounds the columns by a fraction as a coefficient does. The fixed columns' part
// belongs to the side.
TEST(branch_net_sides_off_the_scale) {
  for (const double side : {3.0, 3.5}) {
    for (const double fixed_at : {0.0, 1.0}) {
      Sys s;
      const Index a = s.col(1.0), b = s.col(1.0);
      const Index z = s.col(1.0, fixed_at, fixed_at);
      s.row(-kInf, side, {{a, 1.0}, {b, 1.0}, {z, 0.5}});
      const NetColumns nc = s.split();
      CHECK_EQ(nc.ints, 2);
      const bool whole = (side == 3.0) == (fixed_at == 0.0);
      CHECK_EQ(nc.in_net, whole ? 2 : 0);
    }
  }
}

TEST(branch_net_three_shared_rows) {
  Sys s;
  const Index x = s.col(1.0), a = s.col(1.0), b = s.col(1.0), c = s.col(1.0);
  for (const Index other : {a, b, c}) s.row(-kInf, 1.0, {{x, 1.0}, {other, 1.0}});
  const NetColumns nc = s.split();
  CHECK(!nc.net[static_cast<size_t>(x)]);
  CHECK_EQ(nc.in_net, 3);
  CHECK_EQ(nc.net_rows, 0);  // each of the others is then alone in its row
  CHECK_EQ(nc.sign, 0);
}

// Rows around a cycle, a column between each two neighbours. Same signs all around an odd cycle: x = 1/2 is a vertex, and
// one column has to leave. Around an even one every second row is reflected; with opposite signs it is a network as it is.
TEST(branch_net_cycles) {
  struct Case {
    int length;
    double second;
    Index sign;
  };
  for (const Case& c : {Case{3, 1.0, 1}, Case{5, 1.0, 1}, Case{4, 1.0, 0}, Case{3, -1.0, 0}, Case{4, -1.0, 0}}) {
    Sys s;
    std::vector<Terms> rows(static_cast<size_t>(c.length));
    for (int k = 0; k < c.length; ++k) {
      const Index x = s.col(-1.0);
      rows[static_cast<size_t>(k)].emplace_back(x, 1.0);
      rows[static_cast<size_t>((k + 1) % c.length)].emplace_back(x, c.second);
    }
    for (const Terms& r : rows) s.row(-kInf, 1.0, r);
    const NetColumns nc = s.split();
    CHECK_EQ(nc.sign, c.sign);
    CHECK_EQ(nc.rest, c.sign);
  }
}

// The argument itself: the columns outside the network fixed at random whole numbers, the LP over the network's has the
// optimum of the integer program, and is infeasible only with it.
TEST(branch_net_leaves_an_integral_lp) {
  Rng rng(7);
  int networks = 0, feasible = 0;
  for (int t = 0; t < 1000; ++t) {
    const int n = rng.in(5, 9), m = rng.in(3, 6);
    std::vector<double> cost, scale;
    std::vector<Terms> rows(static_cast<size_t>(m));
    for (int j = 0; j < n; ++j) {
      cost.push_back(rng.in(-9, 9));
      for (int i = 0; i < m; ++i) {
        // Mostly the scale, now and then a multiple of it or neither.
        const int a = rng.in(0, 99);
        if (a >= 40) continue;
        rows[static_cast<size_t>(i)].emplace_back(j, (rng.in(0, 1) ? 1.0 : -1.0) * (a < 36 ? 1.0 : a < 39 ? 2.0 : 1.5));
      }
    }
    std::vector<std::pair<double, double>> sides;
    for (int i = 0; i < m; ++i) {
      const double ub = rng.in(1, 4) + (rng.in(0, 19) == 0 ? 0.5 : 0.0);
      sides.emplace_back(rng.in(0, 3) == 0 ? ub - 2.0 : -kInf, ub);
    }
    const auto sys = [&](const NetColumns* nc, const std::vector<int>& at, VarType type) {
      Sys s;
      for (int j = 0; j < n; ++j) {
        const bool free = !nc || nc->net[static_cast<size_t>(j)];
        const double v = at[static_cast<size_t>(j)];
        s.col(cost[static_cast<size_t>(j)], free ? 0.0 : v, free ? 3.0 : v, type);
      }
      for (int i = 0; i < m; ++i) {
        const double r = i % 2 ? 0.1 : 1.0;  // a row in another unit
        Terms a = rows[static_cast<size_t>(i)];
        for (auto& [j, v] : a) v *= r;
        s.row(r * sides[static_cast<size_t>(i)].first, r * sides[static_cast<size_t>(i)].second, a);
      }
      return s;
    };
    std::vector<int> at;
    for (int j = 0; j < n; ++j) at.push_back(rng.in(0, 3));
    const NetColumns nc = sys(nullptr, at, VarType::Integer).split();
    if (nc.in_net < 3 || nc.net_rows < 2) continue;
    ++networks;
    const SolveResult ip = solve(sys(&nc, at, VarType::Integer).b.build(), params(1, true));
    const SolveResult lp = solve(sys(&nc, at, VarType::Continuous).b.build(), params(1, true));
    bool ok = CHECK(ip.status == Status::Optimal || ip.status == Status::Infeasible);
    ok = CHECK(lp.status == ip.status) && ok;
    if (ip.status == Status::Optimal && lp.status == Status::Optimal) {
      ++feasible;
      ok = CHECK_NEAR(lp.objective, ip.objective, 1e-6) && ok;
    }
    if (!ok) std::printf("  case %d: LP %.17g, integer program %.17g\n", t, lp.objective, ip.objective);
  }
  CHECK(networks >= 100);
  CHECK(feasible >= 50);
}

// Whole solves at gap 0, without cuts and root probes so that the search has to branch.
TEST(branch_net_solves_fixed_charge_networks) {
  milp_test::ScopedEnv env("MILP_BRANCH_NET", nullptr);
  CHECK_EQ(branch_net_mode(), 1);  // the default since T-1317
  env.set("MILP_NO_CUTS", "1").set("MILP_ROOT_SB", "0");
  const int models = milp_test::sanitized_count(24, 6);
  for (int t = 0; t < models; ++t) {
    Rng rng(100 + static_cast<std::uint64_t>(t));
    const FixedCharge f(rng, 6, 7, 30, 4);
    const Model m = f.sys().b.build();
    const double best = f.optimum();
    for (const char* mode : {"0", "1"}) {
      env.set("MILP_BRANCH_NET", mode);
      const BranchNetCounts c0 = branch_net_counts();
      for (int run = 0; run < 4; ++run) {
        SolverParams p = params(run % 2 ? 3 : 1, run % 2 == 0);
        p.presolve = run >= 2;  // it can leave more than a tenth of the columns to the arcs
        const SolveResult r = solve(m, p);
        REQUIRE(r.status == Status::Optimal);
        CHECK(m.violation(r.x).max() <= 1e-6);
        if (!CHECK_NEAR(r.objective, best, 1e-6)) std::printf("  model %d, switch %s, run %d\n", t, mode, run);
      }
      const BranchNetCounts c1 = branch_net_counts();
      if (*mode == '0') CHECK(c1.searches == c0.searches && c1.choices == c0.choices);
    }
  }
  const BranchNetCounts c = branch_net_counts();
  CHECK(c.searches >= 2 * models);  // at least the solves without presolve
  CHECK(c.choices > 0);
}
