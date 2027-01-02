// MILP_ORDER_CYCLE (src/milp/cuts/order_cycle.hpp): cycle and subtour inequalities from big-M order rows. The models here
// are written as lists of rows (Net); the oracle goes through every value of the binaries that the rows on binaries
// alone allow, and keeps those for which start times exist (longest paths over the order rows as written), so it does
// not use the detection's result or the inequalities' proof. Every cut is then checked at every one of these points.
// The four controls (set_order_cycle_break) leave out one step of the proof each: the same checks must find invalid cuts.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/cuts/order_cycle.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

int env_int(const char* name, int def) {
  const char* v = std::getenv(name);
  return v && *v ? std::atoi(v) : def;
}

// The switch and the control for the scope, then the environment's again.
struct Switch {
  explicit Switch(int mode, int brk = 0) {
    set_order_cycle(mode);
    set_order_cycle_break(brk);
  }
  ~Switch() {
    set_order_cycle(-1);
    set_order_cycle_break(-1);
  }
};

// The same numbers with every standard library.
struct Rng {
  std::mt19937 gen;
  explicit Rng(unsigned seed) : gen(seed) {}
  int below(int n) { return static_cast<int>(gen() % static_cast<unsigned>(n)); }
  int in(int lo, int hi) { return lo + below(hi - lo + 1); }
  double unit() { return static_cast<double>(gen() >> 5) / 134217728.0; }
  bool chance(double p) { return unit() < p; }
};

struct Row {
  double lo = -kInf, hi = kInf;
  std::vector<std::pair<int, double>> a;
};

// The row  scale (t_i - t_j + big b + sum others) <= scale (big - d), or its negative as a row >=. others: binaries, and
// at most one continuous column of the row's own (cost 0, so its lower bound is where it is best).
struct Order {
  int i, j, b;
  double big, d;
  std::vector<std::pair<int, double>> others;
};

struct Net {
  struct Col {
    double cost, lb, ub;
    VarType type;
  };
  std::vector<Col> col;
  std::vector<Row> row;  // on binaries only
  std::vector<Order> order;
  std::vector<int> time;    // the start columns (cost >= 0)
  std::vector<int> binary;  // in the order of the enumeration
  std::vector<double> scale;
  std::vector<char> flip;

  int add(double cost, double lb, double ub, VarType t) {
    col.push_back({cost, lb, ub, t});
    return static_cast<int>(col.size()) - 1;
  }
  int bin(double cost, double lb = 0.0, double ub = 1.0) {
    binary.push_back(add(cost, lb, ub, VarType::Binary));
    return binary.back();
  }
  void link(Order o, double sc = 1.0, bool negative = false) {
    order.push_back(std::move(o)), scale.push_back(sc), flip.push_back(negative);
  }
  Model model() const {
    ModelBuilder b;
    for (size_t j = 0; j < col.size(); ++j) b.add_col("x" + std::to_string(j), col[j].cost, col[j].lb, col[j].ub, col[j].type);
    for (const Row& r : row) {
      const Index i = b.add_row("r" + std::to_string(&r - row.data()), r.lo, r.hi);
      for (const auto& [j, v] : r.a) b.add_coef(i, j, v);
    }
    for (size_t k = 0; k < order.size(); ++k) {
      const Order& o = order[k];
      const double s = flip[k] ? -scale[k] : scale[k], side = s * (o.big - o.d);
      const Index i = b.add_row("o" + std::to_string(k), flip[k] ? side : -kInf, flip[k] ? kInf : side);
      b.add_coef(i, time[o.i], s), b.add_coef(i, time[o.j], -s), b.add_coef(i, o.b, s * o.big);
      for (const auto& [j, v] : o.others) b.add_coef(i, j, s * v);
    }
    return b.build();
  }
};

// The points: every value of the binaries with a feasible completion, and the least cost.
struct Points {
  std::vector<std::vector<char>> x;  // per point, per column (the others 0)
  double best = kInf;
  bool complete = true;  // false: more than the limits
};

Points enumerate(const Net& net, size_t max_points, long long max_steps) {
  Points out;
  const int nb = static_cast<int>(net.binary.size()), nr = static_cast<int>(net.row.size());
  std::vector<int> depth(net.col.size(), -1);
  for (int k = 0; k < nb; ++k) depth[net.binary[k]] = k;
  // Each row's least and greatest activity of the binaries from depth k on.
  std::vector<std::vector<double>> least(nr, std::vector<double>(nb + 1, 0.0)), most = least;
  std::vector<std::vector<std::pair<int, double>>> at(nb);
  for (int r = 0; r < nr; ++r) {
    std::vector<double> a(nb, 0.0);
    for (const auto& [j, v] : net.row[r].a) a[depth[j]] += v;
    for (int k = nb - 1; k >= 0; --k) {
      const auto& c = net.col[net.binary[k]];
      least[r][k] = least[r][k + 1] + std::min(a[k] * c.lb, a[k] * c.ub);
      most[r][k] = most[r][k + 1] + std::max(a[k] * c.lb, a[k] * c.ub);
      if (a[k] != 0.0) at[k].push_back({r, a[k]});
    }
  }
  std::vector<double> act(nr, 0.0);
  std::vector<char> x(net.col.size(), 0);
  const size_t n = net.time.size();
  // The earliest starts, all at once the least: t_j >= t_i + d - big (1 - b) + others.
  auto finish = [&] {
    std::vector<double> w, t(n);
    for (const Order& o : net.order) {
      double v = o.d - (x[o.b] ? 0.0 : o.big);
      for (const auto& [j, a] : o.others) v += a * (net.col[j].type == VarType::Binary ? x[j] : (a > 0 ? net.col[j].lb : net.col[j].ub));
      w.push_back(v);
    }
    for (size_t i = 0; i < n; ++i) t[i] = net.col[net.time[i]].lb;
    for (size_t round = 0;; ++round) {
      bool moved = false;
      for (size_t k = 0; k < net.order.size(); ++k) {
        const Order& o = net.order[k];
        double v = t[o.i] + w[k];
        if (net.col[net.time[o.j]].type == VarType::Integer) v = std::ceil(v - 1e-7);
        if (v <= t[o.j] + 1e-9) continue;
        t[o.j] = v, moved = true;
        if (v > net.col[net.time[o.j]].ub + 1e-9) return;
      }
      if (!moved) break;
      if (round > 100 * n) return;  // a cycle of a positive length that the horizon would end later
    }
    double cost = 0.0;
    for (int j : net.binary) cost += x[j] ? net.col[j].cost : 0.0;
    for (size_t i = 0; i < n; ++i) cost += net.col[net.time[i]].cost * t[i];
    out.best = std::min(out.best, cost);
    out.x.push_back(x);
  };
  long long steps = 0;
  std::function<void(int)> go = [&](int k) {
    if (!out.complete) return;
    if (++steps > max_steps || out.x.size() > max_points) {
      out.complete = false;
      return;
    }
    if (k == nb) return finish();
    const auto& c = net.col[net.binary[k]];
    for (int v = 0; v < 2; ++v) {
      if (v < c.lb || v > c.ub) continue;
      bool ok = true;
      for (const auto& [r, a] : at[k]) {
        act[r] += a * v;
        ok &= act[r] + least[r][k + 1] <= net.row[r].hi + 1e-9 && act[r] + most[r][k + 1] >= net.row[r].lo - 1e-9;
      }
      x[net.binary[k]] = static_cast<char>(v);
      if (ok) go(k + 1);
      for (const auto& [r, a] : at[k]) act[r] -= a * v;
      x[net.binary[k]] = 0;
    }
  };
  go(0);
  return out;
}

// A routing or sequencing model: 4 to 8 customers, 1 or 2 vehicles, arcs with degree rows of several kinds.
Net random_net(Rng& rng) {
  Net net;
  const int n = rng.in(4, 8), vehicles = rng.in(1, 2);
  const double density = n == 4 ? 1.0 : n == 5 ? 0.75 : n == 6 ? 0.5 : n == 7 ? 0.36 : 0.28;
  const double horizon = rng.in(20, 60);
  const bool integral = rng.chance(0.4), pay_time = rng.chance(0.3), windows = rng.chance(0.3);
  for (int i = 0; i < n; ++i) {
    const double lo = windows ? rng.in(0, 6) : 0.0, hi = windows ? horizon - rng.in(0, 10) : horizon;
    net.time.push_back(net.add(pay_time ? rng.in(0, 2) : 0.0, lo, hi, integral ? VarType::Integer : VarType::Continuous));
  }
  // The durations: positive; or a part of them 0 or below, which make no order.
  const double none = rng.chance(0.35) ? 0.15 + 0.6 * rng.unit() : 0.0;
  auto duration = [&] {
    if (rng.chance(none)) return rng.chance(0.8) ? 0.0 : -0.5 * rng.in(1, 4);
    return integral ? static_cast<double>(rng.in(1, 5)) : 0.1 * rng.in(1, 50);
  };
  struct Arc {
    int i, j, b;
  };
  std::vector<Arc> arcs;
  std::vector<int> visit(n, -1), first(n), last(n);
  const bool optional = rng.chance(0.4);
  std::vector<int> noise;
  for (int k = rng.below(3); k > 0; --k) noise.push_back(net.bin(rng.in(-3, 6)));
  const int one = rng.chance(0.2) ? net.bin(1.0, 1.0, 1.0) : -1;  // a fixed column in the degree rows
  // (The enumeration's order: node by node, all that enters it.)
  for (int j = 0; j < n; ++j) {
    if (optional && rng.chance(0.5)) visit[j] = net.bin(-rng.in(5, 25));
    first[j] = net.bin(rng.in(1, 20));
    for (int i = 0; i < n; ++i) {
      if (i == j || !rng.chance(density)) continue;
      for (int c = rng.chance(0.12) ? 2 : 1; c > 0; --c) arcs.push_back({i, j, net.bin(rng.in(1, 20))});
    }
  }
  for (int i = 0; i < n; ++i) last[i] = net.bin(rng.in(0, 5));
  for (const Arc& a : arcs) {
    Order o{a.i, a.j, a.b, 0.0, duration(), {}};
    // Another term in the row: it makes the order longer, shorter, or (when the row says so) no order at all.
    double least = 0.0;
    if (!noise.empty() && rng.chance(0.15)) {
      const double v = 0.5 * rng.in(-6, 6);
      if (v != 0.0) o.others.push_back({noise[rng.below(static_cast<int>(noise.size()))], v}), least += std::min(v, 0.0);
    }
    if (rng.chance(0.08)) {
      const double lo = -0.5 * rng.in(0, 6);
      o.others.push_back({net.add(0.0, lo, lo + rng.in(1, 4), VarType::Continuous), 1.0}), least += lo;
    }
    double most = 0.0;
    for (const auto& [j, v] : o.others) most += std::max(v * net.col[j].lb, v * net.col[j].ub);
    // With b = 0 the row is free (big enough), or now and then binds a little.
    const double free = horizon + std::max(o.d, 0.0) + most;
    o.big = rng.chance(0.1) ? 0.8 * free : free * (1.0 + (rng.chance(0.5) ? 0.0 : 2.0 * rng.unit()));
    if (integral) o.big = std::ceil(o.big);
    const double scales[] = {1.0, 1.0, 1.0, 2.0, 0.01, 30.0};
    const double scale = scales[rng.below(6)];
    net.link(std::move(o), scale, rng.chance(0.3));
  }
  // The degree rows, entering (0) and leaving (1): an equation, a packing, a knapsack whose items exclude each other
  // (or all but one do), one with an arc missing, or none; or only entering ones, every other one with an arc missing.
  const int style = rng.below(11);
  for (int dir = 0; dir < 2; ++dir) {
    if ((style == 6 && dir == 1) || (style == 7 && dir == 0) || (style == 10 && dir == 1)) continue;
    for (int v = 0; v < n; ++v) {
      std::vector<int> in;
      for (const Arc& a : arcs) {
        if ((dir == 0 ? a.j : a.i) == v) in.push_back(a.b);
      }
      const int ends = dir == 0 ? first[v] : last[v];
      const int kind = style <= 3 ? 0 : style <= 7 ? rng.below(3) : style <= 9 ? rng.below(6) : 4 * rng.below(2);
      if (kind == 5) continue;
      if (kind == 4 && in.size() >= 2) in.erase(in.begin() + rng.below(static_cast<int>(in.size())));
      Row r;
      if (kind == 2) {
        const double cap = rng.in(10, 13);
        for (int b : in) r.a.push_back({b, 0.5 * cap + 0.5 * rng.in(1, 10)});
        r.a.push_back({ends, 0.5 * cap + 0.5});
        if (rng.chance(0.3)) r.a[rng.below(static_cast<int>(r.a.size()))].second = 0.5 * cap - rng.in(0, 3);
        r.hi = cap + 0.0;
        // Every item fits alone: at most b/2 + 5 <= b.
      } else {
        for (int b : in) r.a.push_back({b, 1.0});
        r.a.push_back({ends, 1.0});
        double side = 1.0;
        if (visit[v] >= 0) r.a.push_back({visit[v], -1.0}), side = 0.0;
        if (one >= 0) r.a.push_back({one, 1.0}), side += 1.0;
        r.hi = side;
        if (kind == 0 || kind == 3) r.lo = side;
        if (rng.chance(0.2)) {
          for (auto& [j, c] : r.a) c *= -3.0;
          const double hi = r.lo == -kInf ? kInf : -3.0 * r.lo;
          r.lo = -3.0 * r.hi, r.hi = hi;
        }
      }
      net.row.push_back(std::move(r));
    }
  }
  for (int v = 0; v < n; ++v) {  // (an arc to the depot in no row only doubles the points)
    const bool used = std::any_of(net.row.begin(), net.row.end(), [&](const Row& r) {
      return std::any_of(r.a.begin(), r.a.end(), [&](const auto& e) { return e.first == last[v]; });
    });
    if (!used) net.col[last[v]].ub = 0.0;
  }
  Row fleet;
  for (int v = 0; v < n; ++v) fleet.a.push_back({first[v], 1.0});
  fleet.hi = vehicles;
  net.row.push_back(fleet);
  for (int k = rng.below(3); k > 0; --k) {  // noise
    Row r;
    double sum = 0.0;
    for (int b : net.binary) {
      if (!rng.chance(0.2)) continue;
      const double v = rng.in(1, 9);
      r.a.push_back({b, v}), sum += v;
    }
    if (r.a.size() < 2) continue;
    r.hi = std::floor(sum * (0.4 + 0.4 * rng.unit()));
    net.row.push_back(std::move(r));
  }
  return net;
}

bool same(const Cut& a, const Cut& b) { return a.idx == b.idx && a.val == b.val && a.rhs == b.rhs; }

// The largest violation of the cut over the points; every column of it must be a binary of the model.
double worst_violation(const Net& net, const Points& pts, const Cut& c) {
  for (Index j : c.idx) {
    if (net.col[j].type != VarType::Binary) return kInf;
  }
  double worst = -kInf;
  for (const std::vector<char>& x : pts.x) {
    double act = 0.0;
    for (size_t k = 0; k < c.idx.size(); ++k) act += c.val[k] * x[c.idx[k]];
    worst = std::max(worst, act - c.rhs);
  }
  return worst;
}

struct Tally {
  int models = 0, skipped = 0, with_cycle = 0, in_full = 0, one_full = 0, infeasible = 0;
  long long points = 0, cuts = 0, invalid = 0, tight = 0, loop_cuts = 0;
  int missed = 0, missed_beyond = 0;  // points with a violated set and no cut: at most 1 into each node, or more
};

// The largest sum of the arcs' values inside a set, less its size, plus 1: over all node sets.
double best_set(const OrderGraph& g, const std::vector<double>& x) {
  const int nv = g.num_nodes();
  double best = -kInf;
  for (int s = 1; s < 1 << nv; ++s) {
    double sum = 1.0;
    for (int v = 0; v < nv; ++v) sum -= s >> v & 1;
    std::set<std::pair<Index, Index>> seen;
    for (const OrderArc& a : g.arcs) {
      if ((s >> a.tail & 1) && (s >> a.head & 1) && seen.insert({a.head, a.col}).second) sum += x[a.col];
    }
    best = std::max(best, sum);
  }
  return best;
}

// The separator at LP optima of random costs, at random points and at chosen sets of arcs; and the whole cut loop. The
// cuts are checked at every point of the enumeration.
void check_cuts(const Net& net, const Points& pts, Rng& rng, Tally& t) {
  const Model m = net.model();
  MipProblem p;
  if (!CHECK(MipProblem::from_model(m, &p))) return;
  const OrderGraph g = detect_order_graph(p);
  if (g.empty()) {
    CHECK(make_order_cycle_separator(p) == nullptr);
    return;
  }
  ++t.with_cycle, t.in_full += g.in_full, t.one_full += g.in_full != g.out_full;
  CutData d;
  d.build(p);
  std::vector<Cut> cuts;
  auto keep = [&](std::vector<Cut>& found) {
    for (Cut& c : found) {
      if (std::none_of(cuts.begin(), cuts.end(), [&](const Cut& o) { return same(o, c); })) cuts.push_back(std::move(c));
    }
  };
  const auto sep = make_order_cycle_separator(p);
  if (!CHECK(sep != nullptr)) return;
  for (int k = 0; k < 12; ++k) {
    std::vector<double> x(static_cast<size_t>(p.num_cols() + p.num_rows()), 0.0);
    DualSimplex lp;
    if (k < 6) {
      std::vector<double> cost = p.cost;
      if (k > 0) {
        for (double& c : cost) c = 0.0;
        for (const OrderArc& a : g.arcs) cost[a.col] = -static_cast<double>(rng.in(0, 9));
      }
      lp.load(p.A, cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      LpOptions o;
      o.perturb = false;
      if (lp.solve(o) != LpStatus::Optimal) continue;
      const std::vector<double> v = lp.col_values();
      std::copy(v.begin(), v.begin() + p.num_cols(), x.begin());
    } else {
      for (const OrderArc& a : g.arcs) x[a.col] = k < 9 ? rng.chance(0.4) : rng.chance(0.5) ? rng.unit() : 0.0;
    }
    std::vector<Cut> found;
    sep->separate(SepaContext{p, lp, x.data(), p.num_rows(), d}, found);
    for (const Cut& c : found) CHECK(c.activity(x.data()) > c.rhs + 1e-4);
    // At an LP's point (which keeps the equations) with at most 1 into each node, all of it in rows, a violated set is
    // found if there is one. With more than 1 into a node (a knapsack's items, the clique cuts' work) it need not be.
    std::vector<double> into(static_cast<size_t>(g.num_nodes()), 0.0);
    for (const OrderArc& a : g.arcs) into[a.head] += x[a.col];
    const bool within = std::all_of(into.begin(), into.end(), [](double v) { return v <= 1.0 + 1e-6; });
    if (order_cycle_break() == OrderCycleBreak::None && k < 6 && g.in_full && found.empty() && best_set(g, x) > 0.01) {
      ++(within ? t.missed : t.missed_beyond);
    }
    keep(found);
  }
  const size_t direct = cuts.size();
  {
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    Logger log(0);
    Timer timer;
    std::vector<Cut> all;
    cut_loop(p, lp, CutLoopOptions{}, log, timer, kInf, &all);
    all.erase(std::remove_if(all.begin(), all.end(), [](const Cut& c) { return std::strcmp(c.origin, "ordcyc") != 0; }), all.end());
    keep(all);
  }
  t.loop_cuts += static_cast<long long>(cuts.size() - direct);
  t.cuts += static_cast<long long>(cuts.size());
  for (const Cut& c : cuts) {
    const double worst = worst_violation(net, pts, c);
    t.invalid += worst > 1e-9;
    t.tight += std::abs(worst) <= 1e-9;
  }
}

SolverParams quiet(bool presolve) {
  SolverParams prm;
  prm.verbosity = 0;
  prm.threads = 1;
  prm.deterministic = true;
  prm.presolve = presolve;
  prm.time_limit = 60.0;
  prm.mem_limit_mb = milp_test::kTestMemLimitMb;
  return prm;
}

// The solves' answers against the enumeration's; returns how many are wrong.
int wrong_answers(const Net& net, const Points& pts) {
  int wrong = 0;
  const Model m = net.model();
  for (int k = 0; k < 3; ++k) {  // without and with presolve, then with the trial of =1 as well
    if (k == 2) set_order_cycle(1);
    const SolveResult r = solve(m, quiet(k != 0));
    if (pts.x.empty()) {
      wrong += r.status != Status::Infeasible;
    } else {
      wrong += r.status != Status::Optimal || std::abs(r.objective - pts.best) > 1e-3 + 2e-4 * std::abs(pts.best);
    }
  }
  return wrong;
}

constexpr size_t kMaxPoints = 20000;
constexpr long long kMaxSteps = 3000000;

Tally run_family(unsigned seed, int iters, int brk, int* wrong) {
  Tally t;
  Rng rng(seed);
  for (int it = 0; it < iters; ++it) {
    const Net net = random_net(rng);
    ++t.models;
    const Points pts = enumerate(net, kMaxPoints, kMaxSteps);
    if (!pts.complete) {
      ++t.skipped;
      continue;
    }
    t.infeasible += pts.x.empty();
    t.points += static_cast<long long>(pts.x.size());
    Switch sw(2, brk);  // in every loop, its gain untested
    check_cuts(net, pts, rng, t);
    if (wrong) *wrong += wrong_answers(net, pts);
  }
  return t;
}

// Nodes 0 .. n-1 with all arcs and equations for the arcs into and out of each (a depot's arcs s, e as well).
// first, last: per node the arc from and to the depot.
Net tour_net(int n, unsigned seed, double horizon, std::vector<int>* first = nullptr, std::vector<int>* last = nullptr) {
  Rng rng(seed);
  Net net;
  for (int i = 0; i < n; ++i) net.time.push_back(net.add(0.0, 0.0, horizon, VarType::Continuous));
  std::vector<Row> in(n), out(n);
  Row fleet;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      if (i == j) continue;
      const int b = net.bin(rng.in(1, 40));
      net.link({i, j, b, horizon + 1.0, 1.0, {}});
      in[j].a.push_back({b, 1.0}), out[i].a.push_back({b, 1.0});
    }
    const int s = net.bin(rng.in(1, 40)), e = net.bin(rng.in(1, 40));
    in[j].a.push_back({s, 1.0}), out[j].a.push_back({e, 1.0}), fleet.a.push_back({s, 1.0});
    if (first) first->push_back(s), last->push_back(e);
  }
  for (auto* rows : {&in, &out}) {
    for (Row& r : *rows) r.lo = r.hi = 1.0, net.row.push_back(r);
  }
  fleet.lo = fleet.hi = 1.0;
  net.row.push_back(fleet);
  return net;
}

}  // namespace

// Every cut at every feasible point, and the solves' answers, over the random family. MILP_FUZZ_ITERS and
// MILP_FUZZ_SEED run more of it.
TEST(order_cycle_cuts_hold_at_every_point) {
  const unsigned seed = static_cast<unsigned>(env_int("MILP_FUZZ_SEED", 975));
  const int iters = env_int("MILP_FUZZ_ITERS", 160);
  int wrong = 0;
  const OrderCycleCounts c0 = order_cycle_counts();
  const Tally t = run_family(seed, iters, 0, &wrong);
  const OrderCycleCounts c = order_cycle_counts();
  std::printf("  seed %u: %d models (%d too large, %d infeasible), %d with a cycle (%d with every entering arc in a row, "
              "%d in one direction only), %lld points; %lld cuts (%lld from the cut loops alone), %lld invalid, %lld "
              "tight; %d violated sets missed (and %d at points with more than 1 into a node); %d wrong answers; counters: %lld cycle, %lld subtour\n",
              seed, t.models, t.skipped, t.infeasible, t.with_cycle, t.in_full, t.one_full, t.points, t.cuts, t.loop_cuts,
              t.invalid, t.tight, t.missed, t.missed_beyond, wrong, c.cycle_cuts - c0.cycle_cuts, c.subtour_cuts - c0.subtour_cuts);
  CHECK_EQ(t.invalid, 0LL);
  CHECK_EQ(t.missed, 0);
  CHECK_EQ(wrong, 0);
  CHECK(2 * t.skipped < t.models);
  CHECK(2 * t.with_cycle > t.models);
  CHECK(t.in_full > 0 && t.one_full > 0);
  CHECK(t.cuts > 5 * t.with_cycle);
  CHECK(2 * t.tight > t.cuts);
  CHECK(c.cycle_cuts > c0.cycle_cuts && c.subtour_cuts > c0.subtour_cuts);
}

// The controls: with one step of the proof left out the same family has invalid cuts.
TEST(order_cycle_a_step_left_out_is_found) {
  const char* what[] = {"", "an arc of duration 0", "a packing row with an arc missing", "the side |S| - 2",
                        "entering and leaving arcs mixed"};
  for (int brk = 1; brk <= 4; ++brk) {
    const Tally t = run_family(975, milp_test::sanitized_count(120, 4), brk, nullptr);
    std::printf("  %s: %lld of %lld cuts invalid\n", what[brk], t.invalid, t.cuts);
    CHECK(t.invalid > 0);
  }
}

// The answers with the side |S| - 2: the enumeration finds the solver wrong too.
TEST(order_cycle_a_wrong_side_gives_wrong_answers) {
  int wrong = 0;
  run_family(975, milp_test::sanitized_count(40, 2), 3, &wrong);
  std::printf("  %d wrong answers\n", wrong);
  CHECK(wrong > 0);
}

// Models without a directed cycle through three nodes: no separator, and the solve is the one without the switch.
TEST(order_cycle_no_cycle_no_separator) {
  std::map<std::string, Net> nets;
  {  // jobs on one machine, a binary per pair: b = 1 orders them one way, b = 0 the other
    Net net;
    for (int i = 0; i < 5; ++i) net.time.push_back(net.add(1.0, i, 60.0, VarType::Continuous));
    for (int i = 0; i < 5; ++i) {
      for (int j = i + 1; j < 5; ++j) {
        const int b = net.bin(0.0);
        net.link({i, j, b, 80.0, 3.0 + i, {}});
        net.link({j, i, b, -80.0, -80.0 + 3.0 + j, {}});  // t_j - t_i - 80 b <= -d
      }
    }
    nets["either-or"] = net;
  }
  {  // both orders of two pairs that share a node: cycles through two nodes only
    Net net;
    for (int i = 0; i < 3; ++i) net.time.push_back(net.add(1.0, 0.0, 40.0, VarType::Continuous));
    for (const auto& [i, j] : {std::pair{0, 1}, {1, 0}, {1, 2}, {2, 1}}) net.link({i, j, net.bin(-3.0), 50.0, 4.0, {}});
    nets["two pairs"] = net;
  }
  {  // a cycle of three whose last arc has no duration, and one whose last row another binary relieves
    for (int k = 0; k < 2; ++k) {
      Net net;
      for (int i = 0; i < 3; ++i) net.time.push_back(net.add(1.0, 0.0, 40.0, VarType::Continuous));
      for (int i = 0; i < 3; ++i) {
        Order o{i, (i + 1) % 3, net.bin(-3.0), 50.0, i < 2 || k == 1 ? 4.0 : 0.0, {}};
        if (i == 2 && k == 1) o.others.push_back({net.bin(1.0), -4.0});
        net.link(std::move(o));
      }
      nets[k == 0 ? "no duration" : "relieved"] = net;
    }
  }
  {  // durations that a point within the tolerances need not keep
    Net net;
    for (int i = 0; i < 3; ++i) net.time.push_back(net.add(1.0, 0.0, 1.0, VarType::Continuous));
    for (int i = 0; i < 3; ++i) net.link({i, (i + 1) % 3, net.bin(-3.0), 2.0, 1e-6, {}});
    nets["tiny"] = net;
  }
  for (const auto& [name, net] : nets) {
    const Model m = net.model();
    MipProblem p;
    if (!CHECK(MipProblem::from_model(m, &p))) continue;
    if (!CHECK(detect_order_graph(p).empty())) std::printf("  %s: a cycle\n", name.c_str());
    SolveResult r[2];
    const OrderCycleCounts c0 = order_cycle_counts();
    for (int mode = 0; mode < 2; ++mode) {
      Switch sw(mode);
      r[mode] = solve(m, quiet(true));
    }
    const OrderCycleCounts c = order_cycle_counts();
    CHECK_EQ(c.loops, c0.loops);
    CHECK_EQ(c.work, c0.work);
    CHECK(r[0].status == Status::Optimal && r[1].status == Status::Optimal);
    CHECK(r[0].objective == r[1].objective);
    CHECK_EQ(r[0].stats.nodes, r[1].stats.nodes);
    CHECK_EQ(r[0].stats.lp_iterations, r[1].stats.lp_iterations);
  }
}

// What the detection reads off one small model, by hand: 0 -> 1 -> 2 -> 0 and 1 -> 0, the arcs into 0 in one row.
TEST(order_cycle_graph_of_a_small_model) {
  Net net;
  for (int i = 0; i < 4; ++i) net.time.push_back(net.add(1.0, 0.0, 40.0, VarType::Continuous));
  const int a01 = net.bin(-1.0), a12 = net.bin(-1.0), a20 = net.bin(-1.0), a10 = net.bin(-1.0), a03 = net.bin(-1.0);
  net.link({0, 1, a01, 50.0, 4.0, {}});
  net.link({1, 2, a12, 50.0, 4.0, {}}, 0.01, true);
  net.link({2, 0, a20, 50.0, 4.0, {}}, 30.0);
  net.link({1, 0, a10, 50.0, 4.0, {}});
  net.link({0, 3, a03, 50.0, 4.0, {}});  // leads out of the cycle
  Row r;
  r.a = {{a20, 1.0}, {a10, 1.0}}, r.hi = 1.0;
  net.row.push_back(r);
  MipProblem p;
  REQUIRE(MipProblem::from_model(net.model(), &p));
  const OrderGraph g = detect_order_graph(p);
  CHECK_EQ(g.num_nodes(), Index{3});
  CHECK_EQ(g.num_pairs(), Index{4});
  CHECK_EQ(g.components, Index{1});
  CHECK_EQ(g.pack_rows, Index{1});
  CHECK(g.in_full);
  CHECK(!g.out_full);
  std::set<Index> cols;
  for (const OrderArc& a : g.arcs) cols.insert(a.col);
  CHECK(cols == (std::set<Index>{a01, a12, a20, a10}));
  // All of the four at 0.8 and 0.5: the set {0, 1, 2} has 0.8 + 0.8 + 0.5 + 0.5 > 2.
  const auto sep = make_order_cycle_separator(p);
  CutData d;
  d.build(p);
  DualSimplex lp;
  std::vector<double> x(static_cast<size_t>(p.num_cols() + p.num_rows()), 0.0);
  x[a01] = x[a12] = 0.8, x[a20] = x[a10] = 0.5;
  std::vector<Cut> cuts;
  sep->separate(SepaContext{p, lp, x.data(), p.num_rows(), d}, cuts);
  const bool whole = std::any_of(cuts.begin(), cuts.end(), [&](const Cut& c) {
    return c.idx == std::vector<Index>{a01, a12, a20, a10} && c.val == std::vector<double>(4, 1.0) && c.rhs == 2.0;
  });
  CHECK(whole);
}

// Tours of 14 places: a set of 8 has 56 arcs inside and 7 x 8 from outside, and the cut takes the shorter form. Random
// tours satisfy every cut; all but a few of the cuts bind at one of them.
TEST(order_cycle_a_large_set_is_written_from_outside) {
  const int n = 14;
  std::vector<int> first, last;
  const Net net = tour_net(n, 14, 30.0, &first, &last);
  const Model m = net.model();
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  const OrderGraph g = detect_order_graph(p);
  CHECK(g.in_full && g.out_full);
  CHECK_EQ(static_cast<Index>(g.equations.size()), Index{2 * n});
  const auto sep = make_order_cycle_separator(p);
  REQUIRE(sep != nullptr);
  CutData d;
  d.build(p);
  DualSimplex lp;
  // Two or three closed tours of the places, the depot between two places of the last: the sets of the others are cut.
  Rng rng(15);
  std::vector<std::vector<int>> arc(n, std::vector<int>(n, -1));
  for (const Order& o : net.order) arc[o.i][o.j] = o.b;
  auto shuffled = [&] {
    std::vector<int> s(n);
    std::iota(s.begin(), s.end(), 0);
    for (int i = n - 1; i > 0; --i) std::swap(s[i], s[rng.below(i + 1)]);
    return s;
  };
  std::vector<Cut> cuts;
  for (int k = 0; k < 60; ++k) {
    const std::vector<int> s = shuffled();
    const int size = rng.in(2, n - 2);
    std::vector<double> x(static_cast<size_t>(p.num_cols() + p.num_rows()), 0.0);
    for (int i = 0; i < size; ++i) x[arc[s[i]][s[(i + 1) % size]]] = 1.0;
    x[first[s[size]]] = x[last[s[n - 1]]] = 1.0;
    for (int i = size; i + 1 < n; ++i) x[arc[s[i]][s[i + 1]]] = 1.0;
    const size_t before = cuts.size();
    sep->separate(SepaContext{p, lp, x.data(), p.num_rows(), d}, cuts);
    CHECK(cuts.size() > before);
  }
  size_t longest = 0;
  for (const Cut& c : cuts) longest = std::max(longest, c.idx.size());
  size_t most = 0;  // k places: k (k - 1) arcs inside, k (n - k) and k from the depot into them
  for (int k = 1; k <= n; ++k) most = std::max(most, static_cast<size_t>(k * std::min(k - 1, n - k + 1)));
  CHECK(longest <= most);
  std::vector<char> binds(cuts.size(), 0);
  int invalid = 0;
  for (int k = 0; k < milp_test::sanitized_count(4000, 8); ++k) {
    const std::vector<int> s = shuffled();
    std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
    x[first[s[0]]] = x[last[s[n - 1]]] = 1.0;
    for (int i = 0; i + 1 < n; ++i) x[arc[s[i]][s[i + 1]]] = 1.0;
    for (size_t c = 0; c < cuts.size(); ++c) {
      const double v = cuts[c].activity(x.data()) - cuts[c].rhs;
      invalid += v > 1e-9;
      if (v > -1e-9) binds[c] = 1;
    }
  }
  std::printf("  %zu cuts, the longest of %zu entries, %d violations by a tour, %d bind\n", cuts.size(), longest, invalid,
              static_cast<int>(std::count(binds.begin(), binds.end(), 1)));
  CHECK_EQ(invalid, 0);
}

// 450 places with a few arcs each, more than the minimum cuts take: the grown sets' cuts at random sets of arcs without
// a cycle, one into each place at most.
TEST(order_cycle_grown_sets_of_a_large_graph) {
  const int n = 450;
  Rng rng(450);
  Net net;
  for (int i = 0; i < n; ++i) net.time.push_back(net.add(0.0, 0.0, 1000.0, VarType::Continuous));
  std::vector<Row> in(n);
  struct Arc {
    int i, j, b;
  };
  std::vector<Arc> arcs;
  for (int j = 0; j < n; ++j) {
    std::set<int> from{(j + n - 1) % n};  // a ring, so all are one component
    while (from.size() < 5) {
      const int i = (j + n + rng.in(-6, 6)) % n;
      if (i != j) from.insert(i);
    }
    for (int i : from) {
      const int b = net.bin(1.0);
      net.link({i, j, b, 1002.0, 2.0, {}});
      in[j].a.push_back({b, 1.0});
      arcs.push_back({i, j, b});
    }
    in[j].hi = 1.0;
    net.row.push_back(in[j]);
  }
  MipProblem p;
  REQUIRE(MipProblem::from_model(net.model(), &p));
  const auto sep = make_order_cycle_separator(p);
  REQUIRE(sep != nullptr);
  CutData d;
  d.build(p);
  DualSimplex lp;
  std::vector<Cut> cuts;
  for (int k = 0; k < 4; ++k) {
    std::vector<double> x(static_cast<size_t>(p.num_cols() + p.num_rows()), 0.0);
    for (int j = 0; j < n; ++j) {  // a little of each arc (one component), most on one of them: small cycles
      for (int e = 0; e < 5; ++e) x[in[j].a[e].first] = 0.01;
      x[in[j].a[rng.below(5)].first] += 0.9;
    }
    const size_t before = cuts.size();
    SepaContext ctx{p, lp, x.data(), p.num_rows(), d};
    sep->separate(ctx, cuts);
    CHECK(cuts.size() > before);
    // The caller's work limit ends the search (the trial's: a share of the LP work so far); the call reads x and the
    // graph once beside it.
    const long long whole = sep->work(), pass = static_cast<long long>(10 * arcs.size());
    std::vector<Cut> some;
    ctx.max_work = whole / 10;
    sep->separate(ctx, some);
    CHECK(sep->work() <= ctx.max_work + pass);
    CHECK(some.size() < cuts.size() - before);
    ctx.max_work = whole;  // enough: the same call
    some.clear();
    sep->separate(ctx, some);
    CHECK_EQ(sep->work(), whole);
    CHECK_EQ(some.size(), cuts.size() - before);
  }
  int invalid = 0, tight = 0;
  for (int k = 0; k < milp_test::sanitized_count(400, 8); ++k) {
    // A random order of the places; into each, one of its arcs from an earlier one.
    std::vector<int> rank(n), take(n, -1), seen(n, 0);
    std::iota(rank.begin(), rank.end(), 0);
    for (int i = n - 1; i > 0; --i) std::swap(rank[i], rank[rng.below(i + 1)]);
    std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
    for (const Arc& a : arcs) {
      if (rank[a.i] < rank[a.j] && rng.below(++seen[a.j]) == 0) take[a.j] = a.b;
    }
    for (int j = 0; j < n; ++j) {
      if (take[j] >= 0) x[take[j]] = 1.0;
    }
    for (const Cut& c : cuts) {
      const double v = c.activity(x.data()) - c.rhs;
      invalid += v > 1e-9, tight += std::abs(v) <= 1e-9;
    }
  }
  std::printf("  %zu cuts, %d violations, %d times tight\n", cuts.size(), invalid, tight);
  CHECK_EQ(invalid, 0);
  CHECK(tight > 0);
}

// The arcs of a tour model that cost nothing, beside a knapsack that has the whole objective: the separator finds
// violated cuts, the bound does not move.
Net flat_net() {
  Net flat = tour_net(8, 3, 30.0);
  Rng rng(7);
  for (Net::Col& c : flat.col) c.cost = 0.0;
  Row sack;
  for (int k = 0; k < 14; ++k) sack.a.push_back({flat.bin(-static_cast<double>(rng.in(20, 60))), static_cast<double>(rng.in(15, 50))});
  sack.hi = 170.0;
  flat.row.push_back(sack);
  return flat;
}

// The trial: a model whose bound the cuts do not move is solved as without the switch, pivot by pivot, though the
// separator finds violated cuts there; a tour model keeps them.
TEST(order_cycle_trial_keeps_only_what_moves_the_bound) {
  // Without the rows for continuous positions (T-1385), which leave the flat model no violated cut.
  const milp_test::ScopedEnv positions("MILP_SST_CONT", "-1");
  const Net flat = flat_net(), tour = tour_net(12, 12, 30.0);
  for (const bool pays : {false, true}) {
    const Model m = (pays ? tour : flat).model();
    SolveResult r[3];
    OrderCycleCounts c[4];
    c[0] = order_cycle_counts();
    for (int mode = 0; mode < 3; ++mode) {
      Switch sw(mode);
      r[mode] = solve(m, quiet(true));
      c[mode + 1] = order_cycle_counts();
    }
    const long long trials = c[2].trials - c[1].trials, kept = c[2].kept - c[1].kept;
    std::printf("  %s: nodes %lld, %lld, %lld; %lld trials, %lld kept, work of the others %lld; %lld cuts found\n",
                pays ? "tour" : "flat", static_cast<long long>(r[0].stats.nodes), static_cast<long long>(r[1].stats.nodes),
                static_cast<long long>(r[2].stats.nodes), trials, kept, c[2].undone_work - c[1].undone_work,
                c[2].subtour_cuts - c[1].subtour_cuts);
    for (const SolveResult& a : r) {
      CHECK(a.status == Status::Optimal);
      CHECK_NEAR(a.objective, r[0].objective, 1e-6);
    }
    CHECK(trials > 0);
    CHECK(c[2].subtour_cuts > c[1].subtour_cuts);
    CHECK_EQ(c[1].trials, c[0].trials);
    CHECK_EQ(c[3].trials, c[2].trials);  // =2: none
    CHECK(c[3].loops > c[2].loops);
    if (pays) {
      CHECK(kept > 0);
      continue;
    }
    CHECK_EQ(kept, 0LL);
    CHECK(c[2].undone_work > c[1].undone_work);
    CHECK(r[0].objective == r[1].objective);
    CHECK_EQ(r[0].stats.nodes, r[1].stats.nodes);
    CHECK_EQ(r[0].stats.lp_iterations, r[1].stats.lp_iterations);
    CHECK_EQ(r[0].stats.work, r[1].stats.work);
  }
}

// A cut loop on threads gives the cuts, the bound and the work count of one thread, and passes MILP_DEBUG_SEPA_PAR=1
// (every round separated once more by separators of its own, one after the other; aborts on the first cut or work count
// that differs): also after a trial, which has called the loop's separator and not the other one.
TEST(order_cycle_threaded_loops_pass_the_cross_check) {
  milp_test::ScopedEnv env("MILP_DEBUG_SEPA_PAR", "1");
  const Net flat = flat_net(), tour = tour_net(12, 12, 30.0);
  for (const bool pays : {false, true}) {
    MipProblem p;
    REQUIRE(MipProblem::from_model((pays ? tour : flat).model(), &p));
    for (int mode = 1; mode <= 2; ++mode) {
      Switch sw(mode);
      std::vector<Cut> ref;
      double ref_bound = 0.0;
      long long ref_work = 0;
      for (int threads : {1, 2, 4}) {
        CutLoopOptions o;
        o.max_rounds = 10;
        o.threads = threads;
        DualSimplex lp;
        lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
        Logger log(0);
        Timer timer;
        std::vector<Cut> cuts;
        long long work = 0;
        double bound = 0.0;
        const OrderCycleCounts c0 = order_cycle_counts();
        {
          work::Collect collect(&work);
          bound = cut_loop(p, lp, o, log, timer, kInf, &cuts).bound_after;
        }
        const OrderCycleCounts c1 = order_cycle_counts();
        CHECK_EQ(c1.trials - c0.trials, mode == 1 ? 1LL : 0LL);
        CHECK_EQ(c1.kept - c0.kept, mode == 1 && pays ? 1LL : 0LL);
        const auto order = std::count_if(cuts.begin(), cuts.end(), [](const Cut& c) { return std::strcmp(c.origin, "ordcyc") == 0; });
        if (threads == 1) {
          std::printf("  %s, =%d: %zu cuts, %d of them order cuts, bound %g, work %lld\n", pays ? "tour" : "flat", mode,
                      cuts.size(), static_cast<int>(order), bound, work);
          CHECK_EQ(order > 0, mode == 2 || pays);
          ref = std::move(cuts), ref_bound = bound, ref_work = work;
          continue;
        }
        CHECK(bound == ref_bound);
        CHECK_EQ(work, ref_work);
        REQUIRE(cuts.size() == ref.size());
        for (size_t k = 0; k < cuts.size(); ++k) {
          CHECK(cuts[k].idx == ref[k].idx && cuts[k].val == ref[k].val && cuts[k].rhs == ref[k].rhs);
          CHECK(std::strcmp(cuts[k].origin, ref[k].origin) == 0);
        }
      }
    }
  }
}

// A tour model solves at the root with the cuts and needs a search without them.
TEST(order_cycle_closes_a_tour_model) {
  const Net net = tour_net(12, 12, 30.0);
  const Model m = net.model();
  SolveResult r[2];
  OrderCycleCounts c[3];
  c[0] = order_cycle_counts();
  for (int mode = 0; mode < 2; ++mode) {
    Switch sw(mode);
    r[mode] = solve(m, quiet(true));
    c[mode + 1] = order_cycle_counts();
  }
  std::printf("  objective %g and %g, nodes %lld and %lld, %lld subtour cuts\n", r[0].objective, r[1].objective,
              static_cast<long long>(r[0].stats.nodes), static_cast<long long>(r[1].stats.nodes),
              c[2].subtour_cuts - c[1].subtour_cuts);
  CHECK(r[0].status == Status::Optimal && r[1].status == Status::Optimal);
  CHECK_NEAR(r[0].objective, r[1].objective, 1e-6);
  CHECK_EQ(c[1].loops, c[0].loops);
  CHECK(c[2].subtour_cuts > c[1].subtour_cuts);
  CHECK(r[1].stats.nodes <= r[0].stats.nodes);
}
