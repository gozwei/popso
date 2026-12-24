// MILP_DICUT (src/milp/cuts/dicut.hpp, src/milp/presolve/dicut_rows.hpp): the dicut inequalities of fixed-charge
// networks. The models here are written as a list of nodes and arcs (Net); the oracle reads that list, not what the
// detector made of the model: for every set of open switches it solves a minimum cost flow in integers. That gives the
// optimum of the model, and the least value that an inequality's left side takes over all feasible points.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/cuts/dicut.hpp"
#include "milp/presolve/dicut_rows.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Demands, capacities and flows are integers here, in steps of `unit` in the model.
struct Net {
  struct Node {
    long long d;           // flow in less flow out: d, or at least d
    bool equation = true;
    double scale = 1.0;    // of the model's row; negative: the row is out less in
    std::vector<double> copies{};  // the scales of further rows that say the same
  };
  struct Arc {
    int tail, head;        // -1: outside
    long long cost;        // of a unit of flow
    int y = -1;            // its switch
    long long u = 0;       // x <= u y
    long long cap = -1;    // x <= cap (-1: none)
    double scale = 1.0;    // of the switch's row
    long long least = 0;   // x >= least
  };
  std::vector<Node> node;
  std::vector<Arc> arc;
  std::vector<long long> open;                 // cost of the switches
  std::vector<std::pair<std::vector<std::pair<int, int>>, int>> side;  // sum a y <= b on the switches
  double unit = 1.0;

  int add_arc(int tail, int head, long long cost, long long u, long long fixed) {
    Arc a{tail, head, cost, -1, 0, -1, 1.0};
    if (u > 0) a.y = static_cast<int>(open.size()), a.u = u, open.push_back(fixed);
    arc.push_back(a);
    return static_cast<int>(arc.size()) - 1;
  }
};

struct Columns {
  std::vector<int> x, y;  // the model's column of an arc's flow, of a switch
};

Model build(const Net& net, Columns* where = nullptr, std::mt19937* rng = nullptr) {
  const size_t arcs = net.arc.size(), cols = arcs + net.open.size();
  std::vector<int> order(cols), to(cols);
  std::iota(order.begin(), order.end(), 0);
  if (rng) std::shuffle(order.begin(), order.end(), *rng);
  ModelBuilder b;
  for (const int c : order) {
    if (c < static_cast<int>(arcs)) {
      const Net::Arc& a = net.arc[c];
      // A flow costs per unit of the oracle.
      to[c] = static_cast<int>(b.add_col("x" + std::to_string(c), static_cast<double>(a.cost) / net.unit,
                                         static_cast<double>(a.least) * net.unit, a.cap < 0 ? kInf : static_cast<double>(a.cap) * net.unit, VarType::Continuous));
    } else {
      const int y = c - static_cast<int>(arcs);
      to[c] = static_cast<int>(b.add_col("y" + std::to_string(y), static_cast<double>(net.open[y]), 0, 1, VarType::Binary));
    }
  }
  std::vector<std::pair<int, double>> copies;  // node, scale
  for (size_t v = 0; v < net.node.size(); ++v) {
    for (const double s : net.node[v].copies) copies.emplace_back(static_cast<int>(v), s);
  }
  std::vector<int> rows(net.node.size() + arcs + net.side.size() + copies.size());
  std::iota(rows.begin(), rows.end(), 0);
  if (rng) std::shuffle(rows.begin(), rows.end(), *rng);
  auto node_row = [&](const std::string& name, int r, double scale) {
    const Net::Node& v = net.node[static_cast<size_t>(r)];
    const double lo = static_cast<double>(v.d) * net.unit * scale, hi = v.equation ? lo : scale > 0 ? kInf : -kInf;
    const Index i = b.add_row(name, std::min(lo, hi), std::max(lo, hi));
    for (size_t a = 0; a < arcs; ++a) {
      if (net.arc[a].head == r) b.add_coef(i, to[a], scale);
      if (net.arc[a].tail == r) b.add_coef(i, to[a], -scale);
    }
  };
  for (const int r : rows) {
    size_t k = static_cast<size_t>(r);
    if (k < net.node.size()) {
      node_row("n" + std::to_string(k), r, net.node[k].scale);
      continue;
    }
    k -= net.node.size();
    if (k >= arcs + net.side.size()) {
      const size_t c = k - arcs - net.side.size();
      node_row("c" + std::to_string(c), copies[c].first, copies[c].second);
      continue;
    }
    if (k < arcs) {
      const Net::Arc& a = net.arc[k];
      if (a.y < 0) continue;
      const Index i = b.add_row("s" + std::to_string(k), a.scale > 0 ? -kInf : 0, a.scale > 0 ? 0 : kInf);
      b.add_coef(i, to[k], a.scale);
      b.add_coef(i, to[arcs + static_cast<size_t>(a.y)], -static_cast<double>(a.u) * net.unit * a.scale);
      continue;
    }
    k -= arcs;
    const Index i = b.add_row("k" + std::to_string(k), -kInf, net.side[k].second);
    for (const auto& [y, v] : net.side[k].first) b.add_coef(i, to[arcs + static_cast<size_t>(y)], v);
  }
  if (where) {
    where->x.assign(to.begin(), to.begin() + static_cast<std::ptrdiff_t>(arcs));
    where->y.assign(to.begin() + static_cast<std::ptrdiff_t>(arcs), to.end());
  }
  return b.build();
}

constexpr long long kNone = -1;  // no feasible flow

// The least sum of cost[a] x_a over the flows of the net with the switches in `on` open, all in integers.
long long least_flow(const Net& net, unsigned on, const std::vector<long long>& cost) {
  struct Edge {
    int to;
    long long cap, cost;
  };
  const int n = static_cast<int>(net.node.size()), outside = n, from = n + 1, sink = n + 2;
  std::vector<Edge> e;
  std::vector<std::vector<int>> adj(static_cast<size_t>(n) + 3);
  auto edge = [&](int a, int b, long long cap, long long c) {
    adj[a].push_back(static_cast<int>(e.size())), e.push_back({b, cap, c});
    adj[b].push_back(static_cast<int>(e.size())), e.push_back({a, 0, -c});
  };
  constexpr long long kMany = 1LL << 40;
  long long need = 0, sum = 0, total = 0;
  std::vector<long long> demand;
  for (const Net::Node& v : net.node) demand.push_back(v.d);
  for (size_t a = 0; a < net.arc.size(); ++a) {  // what an arc must carry flows already; the rest is above it
    const Net::Arc& q = net.arc[a];
    if (q.tail >= 0) demand[static_cast<size_t>(q.tail)] += q.least;
    if (q.head >= 0) demand[static_cast<size_t>(q.head)] -= q.least;
    total += q.least * cost[a];
  }
  for (int v = 0; v < n; ++v) {
    const long long d = demand[static_cast<size_t>(v)];
    sum += d;
    if (d > 0) edge(v, sink, d, 0), need += d;
    if (d < 0) edge(from, v, -d, 0);
    if (!net.node[v].equation) edge(v, outside, kMany, 0);
  }
  if (sum > 0) edge(from, outside, sum, 0);
  if (sum < 0) edge(outside, sink, -sum, 0), need += -sum;
  for (size_t a = 0; a < net.arc.size(); ++a) {
    const Net::Arc& q = net.arc[a];
    long long cap = q.cap < 0 ? kMany : q.cap;
    if (q.y >= 0) cap = std::min(cap, (on >> q.y) & 1 ? q.u : 0);
    if (cap < q.least) return kNone;
    cap -= q.least;
    if (cap > 0) edge(q.tail < 0 ? outside : q.tail, q.head < 0 ? outside : q.head, cap, cost[a]);
  }
  while (need > 0) {
    std::vector<long long> dist(adj.size(), kMany * 1024);
    std::vector<int> via(adj.size(), -1);
    dist[from] = 0;
    for (bool moved = true; moved;) {
      moved = false;
      for (size_t v = 0; v < adj.size(); ++v) {
        if (dist[v] >= kMany * 1024) continue;
        for (const int k : adj[v]) {
          if (e[k].cap > 0 && dist[v] + e[k].cost < dist[e[k].to]) dist[e[k].to] = dist[v] + e[k].cost, via[e[k].to] = k, moved = true;
        }
      }
    }
    if (via[sink] < 0) return kNone;
    long long push = need;
    for (int v = sink; v != from; v = e[via[v] ^ 1].to) push = std::min(push, e[via[v]].cap);
    for (int v = sink; v != from; v = e[via[v] ^ 1].to) e[via[v]].cap -= push, e[via[v] ^ 1].cap += push;
    total += push * dist[sink], need -= push;
  }
  return total;
}

struct Oracle {
  const Net& net;
  std::vector<unsigned> feasible;  // the sets of switches with a flow (the side rows do not count: a cut holds without)
  long long best = kNone;          // the model's optimum, side rows included
  explicit Oracle(const Net& q) : net(q) {
    std::vector<long long> cost;
    for (const Net::Arc& a : net.arc) cost.push_back(a.cost);
    REQUIRE(net.open.size() <= 12);
    for (unsigned on = 0; on < 1u << net.open.size(); ++on) {
      long long c = least_flow(net, on, cost);
      if (c == kNone) continue;
      feasible.push_back(on);
      bool kept = true;
      for (const auto& [a, b] : net.side) {
        int s = 0;
        for (const auto& [y, v] : a) s += (on >> y) & 1 ? v : 0;
        kept = kept && s <= b;
      }
      for (size_t y = 0; y < net.open.size(); ++y) c += (on >> y) & 1 ? net.open[y] : 0;
      if (kept && (best == kNone || c < best)) best = c;
    }
  }
  // The least of the left side less the right side over all feasible points. Where it is negative the inequality is wrong.
  long long slack(const DicutRow& row, const Columns& at) const {
    std::map<int, double> coef;
    for (const auto& [j, a] : row.coef) coef[static_cast<int>(j)] = a;
    // In steps of the unit. Integers are exact; else a coefficient may only be rounded up and the right side down
    // (0.25: the model has the net's numbers exactly, 0.1: only nearly).
    auto steps = [&](double v, bool up) {
      const double s = std::round(v / net.unit), exact = s * net.unit;
      CHECK_NEAR(exact, v, 1e-12);
      if (net.unit == 1.0) CHECK(v == exact);
      if (net.unit == 0.25) CHECK(up ? v >= exact : v <= exact);
      return static_cast<long long>(s);
    };
    std::vector<long long> flow(net.arc.size(), 0), open(net.open.size(), 0);
    size_t used = 0;
    for (size_t a = 0; a < flow.size(); ++a) {
      const auto it = coef.find(at.x[a]);
      if (it == coef.end()) continue;
      CHECK(it->second == 1.0);
      flow[a] = 1, ++used;
    }
    for (size_t y = 0; y < open.size(); ++y) {
      const auto it = coef.find(at.y[y]);
      if (it != coef.end()) open[y] = steps(it->second, true), ++used;
    }
    CHECK(used == coef.size());
    const long long rhs = steps(row.rhs, false);
    long long least = 1LL << 50;
    for (const unsigned on : feasible) {
      long long v = least_flow(net, on, flow);
      for (size_t y = 0; y < open.size(); ++y) v += (on >> y) & 1 ? open[y] : 0;
      least = std::min(least, v - rhs);
    }
    return least;
  }
};

// Nodes in a random digraph, most arcs with a switch; every sink can be reached with all switches open more often than not.
// more: a larger one, beyond the oracle.
Net random_net(std::mt19937& rng, bool more = false) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Net net;
  const int n = more ? uni(12, 25) : uni(4, 7), sources = uni(1, 2), switches = more ? uni(60, 90) : uni(5, 10);
  const double units[] = {1.0, 1.0, 0.25, 0.1};
  const double scales[] = {1.0, 1.0, 1.0, -1.0, 2.0, 3.0};
  net.unit = units[rng() % 4];
  const bool stubs = uni(0, 3) == 0;
  long long total = 0;
  for (int v = 0; v < n; ++v) {
    Net::Node q{v >= sources && uni(0, 3) ? uni(1, 9) : 0};
    q.scale = scales[rng() % 6];
    total += q.d;
    if (q.d > 0) q.equation = uni(0, 4) > 0;
    net.node.push_back(q);
  }
  for (int v = 0; v < sources; ++v) {
    // Often more supply than demand, by an inequality; a source may also lie behind another node.
    const long long s = v + 1 < sources ? total / 2 : total - total / 2 * (sources - 1);
    const int extra = stubs ? 0 : uni(0, 4);
    net.node[v].d = -(s + extra), net.node[v].equation = extra == 0 && !stubs;
    if (extra == 0 && uni(0, 1)) net.node[v].equation = false;
  }
  // A tree from the first source, so that much is feasible, then arcs at random (opposite and parallel ones too).
  for (int k = 0; k < switches; ++k) {
    int head = k + 1, tail = 0;
    if (k + 1 >= n) {
      head = uni(0, n - 1);
      do tail = uni(0, n - 1);
      while (tail == head);
    } else {
      tail = uni(0, k);
    }
    const int u = uni(0, 2) ? uni(3, 30) : static_cast<int>(std::max(total, 1LL));
    const int a = net.add_arc(tail, head, uni(0, 4), u, uni(1, 40));
    if (uni(0, 5) == 0) net.arc[a].cap = uni(2, 12);
    net.arc[a].scale = scales[rng() % 6];
    if (k > 4 && uni(0, 7) == 0) {  // one switch for two arcs
      net.arc[a].y = uni(0, static_cast<int>(net.open.size()) - 2);
      net.open.pop_back();
    }
  }
  for (int k = uni(0, 2); k > 0; --k) {  // arcs that are always open
    const int tail = uni(0, n - 1), head = (tail + uni(1, n - 1)) % n;
    net.add_arc(tail, head, uni(3, 12), 0, 0);
    if (uni(0, 1)) net.arc.back().cap = uni(1, 6);
  }
  if (stubs) {
    for (int k = uni(1, 2); k > 0; --k) {
      const int v = uni(0, n - 1);
      const bool in = uni(0, 2) > 0;
      const int a = net.add_arc(in ? -1 : v, in ? v : -1, uni(1, 8), 0, 0);
      net.arc[a].cap = uni(2, 9);
    }
  }
  for (int k = uni(0, 2); k > 0; --k) {  // rows on the switches
    std::vector<std::pair<int, int>> a;
    int sum = 0;
    for (int y = 0; y < static_cast<int>(net.open.size()); ++y) {
      if (uni(0, 1)) a.emplace_back(y, uni(1, 5)), sum += a.back().second;
    }
    if (a.size() > 1) net.side.emplace_back(std::move(a), sum - uni(1, 4));
  }
  return net;
}

// A net of random_net with what MILP_DICUT=2 reads: equations repeated with other factors, and columns with a lower bound
// at one end outside (some from there, some with a switch, some on a node that is no equation) or between two nodes.
Net random_wide_net(std::mt19937& rng) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Net net = random_net(rng);
  const double scales[] = {1.0, -1.0, 2.0, -3.0, 0.5};
  for (Net::Node& v : net.node) {
    for (int k = uni(0, 2); k > 0; --k) v.copies.push_back(scales[rng() % 5]);
  }
  const int n = static_cast<int>(net.node.size());
  for (int k = uni(1, 3); k > 0; --k) {
    const int v = uni(0, n - 1), kind = uni(0, 5);
    const bool in = kind == 0, between = kind == 1;
    const int a = net.add_arc(in ? -1 : v, in ? v : between ? (v + 1) % n : -1, uni(0, 4), 0, 0);
    net.arc[a].least = uni(1, 6);
    if (uni(0, 1)) net.arc[a].cap = net.arc[a].least + uni(0, 5);
    if (uni(0, 3) == 0) net.arc[a].y = uni(0, static_cast<int>(net.open.size()) - 1), net.arc[a].u = net.arc[a].least + uni(0, 5);
    // The supplies grow with it, often enough.
    if (!in && !between && uni(0, 3)) net.node[0].d -= net.arc[a].least;
  }
  return net;
}

MipProblem problem(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

DicutLoopOptions loop_options() {
  DicutLoopOptions opt;
  opt.detect.min_nodes = 2, opt.detect.min_switches = 1;
  opt.keep_all = true;
  return opt;
}

SolverParams exact_params() {
  SolverParams p;
  p.verbosity = 0, p.threads = 1, p.deterministic = true;
  p.time_limit = 60, p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// Every inequality the loop finds on the net, and those of points that no LP gives. Returns how many are wrong.
// wide: with copies and lower bounds read; *read then grows by the lower bounds in the network.
int count_wrong(const Net& net, const Oracle& oracle, std::mt19937& rng, DicutBreak broken, int* checked,
                bool wide = false, int* read = nullptr) {
  Columns at;
  const MipProblem p = problem(build(net, &at, &rng));
  DicutLoopOptions opt = loop_options();
  opt.separate.broken = opt.detect.broken = broken;
  opt.detect.copies = opt.detect.lower_bounds = wide;
  std::vector<DicutRow> rows = find_dicut_rows(p, opt).all;
  DicutNetwork found = detect_dicut_network(p, opt.detect);
  if (read) *read += found.bounds;
  if (!found.empty()) {
    DicutSeparator separator(std::move(found), opt.separate);
    std::vector<double> x(static_cast<size_t>(p.num_cols()));
    for (int k = 0; k < 3; ++k) {
      for (size_t j = 0; j < x.size(); ++j) {
        x[j] = rng() % 3 ? static_cast<double>(rng() % 1000) / 1000.0 * (p.is_int[j] ? 1.0 : 9.0 * net.unit) : 0.0;
      }
      separator.separate(x.data(), rows);
    }
  }
  std::set<uint64_t> seen;
  int wrong = 0;
  for (const DicutRow& r : rows) {
    if (!seen.insert(r.hash).second) continue;
    ++*checked;
    wrong += oracle.slack(r, at) < 0;
  }
  return wrong;
}

}  // namespace

TEST(dicut_random_cuts_hold_at_every_set_of_switches) {
  std::mt19937 rng(974);
  int checked = 0, wrong = 0, nets = 0, feasible = 0;
  for (int it = 0; it < milp_test::sanitized_count(1000, 20); ++it) {
    const Net net = random_net(rng);
    const Oracle oracle(net);
    feasible += oracle.best != kNone;
    const int before = checked;
    wrong += count_wrong(net, oracle, rng, DicutBreak::None, &checked);
    nets += checked > before;
  }
  std::printf("  dicut: %d nets with a cut (%d feasible), %d cuts checked, %d wrong\n", nets, feasible, checked, wrong);
  CHECK(wrong == 0);
}

TEST(dicut_broken_steps_give_wrong_cuts) {
  for (const DicutBreak broken : {DicutBreak::Coefficient, DicutBreak::Supply, DicutBreak::Arc}) {
    std::mt19937 rng(974);
    int checked = 0, wrong = 0;
    for (int it = 0; it < 30; ++it) {
      const Net net = random_net(rng);
      wrong += count_wrong(net, Oracle(net), rng, broken, &checked);
    }
    std::printf("  dicut, broken step %d: %d of %d cuts wrong\n", static_cast<int>(broken), wrong, checked);
    CHECK(wrong > 0);
  }
}

TEST(dicut_random_networks_match_the_enumeration) {
  std::mt19937 rng(4097);
  const milp_test::ScopedEnv on("MILP_DICUT", nullptr);  // the default
  const DicutCounts before = dicut_counts();
  int solved = 0;
  for (int it = 0; it < milp_test::sanitized_count(300, 10); ++it) {
    const Net net = random_net(rng);
    const Oracle oracle(net);
    const SolveResult r = solve(build(net, nullptr, &rng), exact_params());
    if (oracle.best == kNone) {
      CHECK(r.status == Status::Infeasible);
      continue;
    }
    ++solved;
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, static_cast<double>(oracle.best), 1e-6 * std::max(1.0, static_cast<double>(oracle.best)));
  }
  const DicutCounts c = dicut_counts();
  std::printf("  dicut: %d solved, %lld with a network, %lld with rows, %lld rows\n", solved, c.networks - before.networks,
              c.with_rows - before.with_rows, c.rows - before.rows);
  CHECK(c.networks - before.networks > 0 && c.with_rows - before.with_rows > 0);
}

namespace {

// Lot sizing: a time line. What is made in period t comes from outside (at most u_t, with a set-up), stock goes on.
struct Lots {
  std::vector<long long> d, u, setup, unit_cost, hold;
  // The least cost by the stock at the end of each period, in integers.
  long long least() const {
    const long long all = std::accumulate(d.begin(), d.end(), 0LL);
    constexpr long long kMany = 1LL << 50;
    std::vector<long long> best(static_cast<size_t>(all) + 1, kMany), next;
    best[0] = 0;
    for (size_t t = 0; t < d.size(); ++t) {
      next.assign(best.size(), kMany);
      for (long long s = 0; s <= all; ++s) {
        if (best[s] >= kMany) continue;
        for (long long q = 0; q <= u[t] && s + q - d[t] <= all; ++q) {
          const long long left = s + q - d[t];
          if (left < 0) continue;
          next[left] = std::min(next[left], best[s] + (q > 0 ? setup[t] : 0) + q * unit_cost[t] + left * hold[t]);
        }
      }
      best = next;
    }
    const long long v = *std::min_element(best.begin(), best.end());
    return v >= kMany ? kNone : v;
  }
  Net net() const {
    Net q;
    for (const long long v : d) q.node.push_back({v});
    for (size_t t = 0; t < d.size(); ++t) {
      const int v = static_cast<int>(t);
      q.add_arc(-1, v, unit_cost[t], u[t], setup[t]);
      q.add_arc(v, t + 1 < d.size() ? v + 1 : -1, hold[t], 0, 0);
    }
    return q;
  }
};

Lots random_lots(std::mt19937& rng, bool capacities) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  Lots q;
  const int periods = uni(5, 8);
  for (int t = 0; t < periods; ++t) {
    q.d.push_back(uni(0, 4) ? uni(1, 12) : 0), q.setup.push_back(uni(10, 60));
    q.unit_cost.push_back(uni(0, 3)), q.hold.push_back(uni(1, 3));
  }
  const long long all = std::accumulate(q.d.begin(), q.d.end(), 0LL);
  for (int t = 0; t < periods; ++t) q.u.push_back(capacities ? uni(8, 24) : std::max(all, 1LL));
  return q;
}

// A source of 10 units and four sinks, six arcs with a switch.
Net small_net() {
  Net net;
  net.node = {{-10}, {2}, {3}, {1}, {4}};
  const int ends[6][2] = {{0, 1}, {0, 2}, {1, 3}, {2, 4}, {3, 4}, {1, 2}};
  for (const auto& e : ends) net.add_arc(e[0], e[1], 1, 10, 7);
  return net;
}

Index row_named(const Model& m, const std::string& name) {
  for (Index i = 0; i < m.num_rows(); ++i) {
    if (m.row_names[static_cast<size_t>(i)] == name) return i;
  }
  REQUIRE(false);
  return -1;
}

double& entry(MipProblem& p, Index i, Index j) {
  for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
    if (p.A.index[k] == i) return p.A.value[k];
  }
  REQUIRE(false);
  return p.A.value[0];
}

}  // namespace

TEST(dicut_lot_sizing_against_the_dynamic_program) {
  std::mt19937 rng(1958);
  const milp_test::ScopedEnv on("MILP_DICUT", nullptr);  // the default
  int checked = 0, wrong = 0, closed = 0, open = 0;
  double before = 0.0, after = 0.0, best = 0.0;
  for (int it = 0; it < milp_test::sanitized_count(120, 6); ++it) {
    const bool capacities = it % 2 != 0;
    const Lots lots = random_lots(rng, capacities);
    const Net net = lots.net();
    const Oracle oracle(net);
    const long long want = lots.least();
    CHECK(oracle.best == want);  // two oracles
    wrong += count_wrong(net, oracle, rng, DicutBreak::None, &checked);
    const Model m = build(net, nullptr, &rng);
    const SolveResult r = solve(m, exact_params());
    if (want == kNone) {
      CHECK(r.status == Status::Infeasible);
      continue;
    }
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, static_cast<double>(want), 1e-6 * static_cast<double>(want));
    if (capacities) continue;
    // Without capacities these inequalities (the (l, S) inequalities here) describe the convex hull.
    const DicutLoopResult loop = find_dicut_rows(problem(m), loop_options());
    CHECK(loop.bound_after <= static_cast<double>(want) * (1.0 + 1e-9));
    ++(loop.bound_after >= static_cast<double>(want) * (1.0 - 1e-6) ? closed : open);
    before += loop.bound_before, after += loop.bound_after, best += static_cast<double>(want);
  }
  std::printf("  dicut, lot sizing: %d cuts checked, %d wrong; without capacities %d at the optimum, %d below; bounds %.0f -> "
              "%.0f of %.0f\n", checked, wrong, closed, open, before, after, best);
  CHECK(wrong == 0 && checked > 0);
  CHECK(best - after <= 0.02 * (best - before));
}

TEST(dicut_the_network_is_read_exactly) {
  const Net net = small_net();
  Columns at;
  const Model m = build(net, &at);
  const MipProblem p = problem(m);
  // Equations can be read in both directions: in the other one node 0 is the only sink.
  const DicutNetwork both = detect_dicut_network(p);
  REQUIRE(both.components.size() == 2u);
  CHECK(both.num_nodes() == 10 && both.sinks.size() == 5u && both.switched == 6);
  CHECK(both.components[0].sinks == 4 && both.components[1].sinks == 1 && both.components[0].integral);
  DicutDetectOptions one_way;
  one_way.both_ways = false;
  const DicutNetwork base = detect_dicut_network(p, one_way);
  CHECK(base.num_nodes() == 5 && base.sinks.size() == 4u && base.switched == 6);
  auto with = [&](auto change) {
    MipProblem q = p;
    change(q);
    return detect_dicut_network(q, one_way);
  };
  const Index n2 = row_named(m, "n2"), s0 = row_named(m, "s0");
  // A flow that may be negative: no network at all.
  CHECK(with([&](MipProblem& q) { q.col_lb[at.x[2]] = -1.0; }).empty());
  // The switch may be 2, the row has a constant, its signs are of another kind, the flow is an integer.
  CHECK(with([&](MipProblem& q) { q.col_ub[at.y[0]] = 2.0; }).switched == 5);
  CHECK(with([&](MipProblem& q) { q.row_ub[s0] = 1.0; }).switched == 5);
  CHECK(with([&](MipProblem& q) { entry(q, s0, at.y[0]) = 10.0; }).switched == 5);
  CHECK(with([&](MipProblem& q) { q.col_lb[at.y[0]] = -1.0; }).switched == 5);
  // One other coefficient: the row is no node, what ends in it ends outside.
  const DicutNetwork other = with([&](MipProblem& q) { entry(q, n2, at.x[1]) = 2.0; });
  CHECK(other.num_nodes() == 4 && other.sinks.size() == 3u);
  CHECK(with([&](MipProblem& q) { q.is_int[at.x[1]] = 1; }).num_nodes() < 5);
  // A flow that enters both of its rows, on a cycle: there are no directions.
  CHECK(with([&](MipProblem& q) { entry(q, row_named(m, "n1"), at.x[5]) = 1.0; }).empty());
  // The switch of least capacity counts, and the flow's own bound.
  const DicutNetwork narrow = with([&](MipProblem& q) { q.col_ub[at.x[0]] = 6.5; });
  for (const DicutNetwork::Arc& a : narrow.arcs) CHECK(a.u == (a.col == at.x[0] ? 6.5 : 10.0));
  // Too few switches or nodes for the limits.
  DicutDetectOptions opt = one_way;
  opt.min_switches = 7;
  CHECK(detect_dicut_network(p, opt).empty());
  opt.min_switches = 5, opt.min_nodes = 6;
  CHECK(detect_dicut_network(p, opt).empty());
}

TEST(dicut_a_column_in_three_equations) {
  // Two copies of the balance of node 1 on other flows: with a third equation of the same length on a flow the model has
  // several commodities or none, and is refused; a long total over all flows is left out, and the rest is the network.
  const Net net = small_net();
  for (const bool total : {false, true}) {
    Columns at;
    Model m = build(net, &at);
    ModelBuilder b;
    for (Index j = 0; j < m.num_cols(); ++j) b.add_col(m.col_names[j], m.obj[j], m.col_lb[j], m.col_ub[j], m.col_type[j]);
    for (Index i = 0; i < m.num_rows(); ++i) b.add_row(m.row_names[i], m.row_lb[i], m.row_ub[i]);
    const MipProblem p = problem(m);
    for (Index j = 0; j < m.num_cols(); ++j) {
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) b.add_coef(p.A.index[k], j, p.A.value[k]);
    }
    const Index i = b.add_row("extra", total ? 0.0 : 5.0, total ? kInf : 5.0);
    for (size_t a = 0; a < net.arc.size(); ++a) {
      if (total || a == 0 || a == 2 || a == 5) b.add_coef(i, at.x[a], 1.0);
    }
    DicutDetectOptions one_way;
    one_way.both_ways = false;
    const DicutNetwork found = detect_dicut_network(problem(b.build()), one_way);
    CHECK(found.empty() == !total);
    if (total) CHECK(found.num_nodes() == 5 && found.switched == 6);
  }
}

// MILP_DICUT=2 (T-1040). small_net with its demands as lower bounds of columns that leave the sinks, and every equation
// twice or three times over: the cuts of the plain form, where each node has one row and the demands are in it.
TEST(dicut_copies_and_lower_bounds_give_the_cuts_of_the_plain_form) {
  Net plain = small_net();
  for (int v = 1; v <= 4; ++v) plain.add_arc(v, -1, 0, 0, 0);
  Net given = plain;
  for (size_t v = 1; v <= 4; ++v) {
    given.arc[5 + v].least = given.node[v].d, given.node[v].d = 0;
    given.node[v].copies = {-2.0};
  }
  given.node[0].copies = {3.0, -0.5};
  Columns at, at_given;
  const MipProblem p = problem(build(plain, &at)), q = problem(build(given, &at_given));
  REQUIRE(at.x == at_given.x && at.y == at_given.y);
  CHECK(q.num_rows() == p.num_rows() + 6);
  const DicutDetectOptions narrow;
  DicutDetectOptions wide;
  wide.copies = wide.lower_bounds = true;
  CHECK(detect_dicut_network(q, narrow).empty());
  // Each reading alone is not enough here: without the copies' one there is no network, without the bounds' no demand.
  DicutDetectOptions one = wide;
  one.copies = false;
  CHECK(detect_dicut_network(q, one).empty());
  one = wide, one.lower_bounds = false;
  const DicutNetwork no_demand = detect_dicut_network(q, one);
  CHECK(no_demand.copies == 6 && no_demand.bounds == 0 && no_demand.sinks.size() == 1u);  // the source, read backwards
  // The same network, but for the rows' numbers.
  const DicutNetwork a = detect_dicut_network(p, narrow), b = detect_dicut_network(q, wide);
  REQUIRE(a.num_nodes() == b.num_nodes() && a.arcs.size() == b.arcs.size() && a.num_nodes() == 10);
  CHECK(b.copies == 6 && b.bounds == 4 && a.copies == 0 && a.bounds == 0);
  for (const DicutNetwork* net : {&a, &b}) CHECK(net->components.size() == 2u && net->components[0].sinks == 4);
  // Read forwards the demands are the same; backwards the columns that leave come from outside, and stay as they are.
  for (Index v = 0; v < 5; ++v) {
    CHECK(a.node_row[v] == b.node_row[v] && a.demand[v] == b.demand[v]);
    CHECK(b.demand[v + 5] == (v == 0 ? 10.0 : 0.0));
  }
  // The same cuts at the same points, in the forward direction.
  DicutDetectOptions plain_one = narrow, wide_one = wide;
  plain_one.both_ways = wide_one.both_ways = false;
  DicutSeparator sa(detect_dicut_network(p, plain_one), {}), sb(detect_dicut_network(q, wide_one), {});
  std::mt19937 rng(1040);
  size_t cuts = 0;
  for (int it = 0; it < 200; ++it) {
    std::vector<double> x(static_cast<size_t>(p.num_cols()));
    for (size_t j = 0; j < x.size(); ++j) x[j] = rng() % 3 ? static_cast<double>(rng() % 1000) / 1000.0 * (p.is_int[j] ? 1 : 9) : 0;
    std::vector<DicutRow> ra, rb;
    sa.separate(x.data(), ra), sb.separate(x.data(), rb);
    auto rows = [](const std::vector<DicutRow>& from) {
      std::set<std::pair<std::vector<std::pair<Index, double>>, double>> s;
      for (const DicutRow& r : from) s.emplace(r.coef, r.rhs);
      return s;
    };
    CHECK(rows(ra) == rows(rb));
    cuts += ra.size();
  }
  CHECK(cuts > 200u);
  // And the loop's bound, from the default detection and from the wide one.
  DicutLoopOptions la = loop_options(), lb = loop_options();
  lb.detect.copies = lb.detect.lower_bounds = true;
  const DicutLoopResult x = find_dicut_rows(p, la), y = find_dicut_rows(q, lb);
  CHECK(y.copies == 6 && y.bounds == 4 && x.bound_after > x.bound_before + 1.0);
  CHECK_NEAR(x.bound_before, y.bound_before, 1e-6);
  CHECK_NEAR(x.bound_after, y.bound_after, 1e-6);
  std::printf("  dicut, plain form: %zu cuts at 200 points; bound %.6g -> %.6g, with copies and lower bounds -> %.6g\n", cuts,
              x.bound_before, x.bound_after, y.bound_after);
}

TEST(dicut_copies_are_compared_entry_by_entry) {
  // Rows that are no copies: one sign other, one column other, one entry more; and an inequality on the same flows.
  const Net net = small_net();
  Columns at;
  const Model m = build(net, &at);
  DicutDetectOptions wide;
  wide.copies = true;
  auto with_row = [&](std::vector<std::pair<int, double>> entries, double lo, double hi) {
    const MipProblem p = problem(m);
    ModelBuilder b;
    for (Index j = 0; j < m.num_cols(); ++j) b.add_col(m.col_names[j], m.obj[j], m.col_lb[j], m.col_ub[j], m.col_type[j]);
    for (Index i = 0; i < m.num_rows(); ++i) b.add_row(m.row_names[i], m.row_lb[i], m.row_ub[i]);
    for (Index j = 0; j < m.num_cols(); ++j) {
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) b.add_coef(p.A.index[k], j, p.A.value[k]);
    }
    const Index i = b.add_row("extra", lo, hi);
    for (const auto& [a, v] : entries) b.add_coef(i, at.x[static_cast<size_t>(a)], v);
    return detect_dicut_network(problem(b.build()), wide).copies;
  };
  // Node 1: in by arc 0, out by arcs 2 and 5, 2 units.
  CHECK(with_row({{0, 1.0}, {2, -1.0}, {5, -1.0}}, 2.0, 2.0) == 1);
  CHECK(with_row({{0, -4.0}, {2, 4.0}, {5, 4.0}}, -8.0, -8.0) == 1);
  CHECK(with_row({{0, 1.0}, {2, -1.0}, {5, 1.0}}, 2.0, 2.0) == 0);
  CHECK(with_row({{0, 1.0}, {2, -1.0}, {4, -1.0}}, 2.0, 2.0) == 0);
  CHECK(with_row({{0, 1.0}, {2, -1.0}}, 2.0, 2.0) == 0);
  CHECK(with_row({{0, 1.0}, {2, -1.0}, {5, -2.0}}, 2.0, 2.0) == 0);
  CHECK(with_row({{0, 1.0}, {2, -1.0}, {5, -1.0}}, 2.0, kInf) == 0);
}

TEST(dicut_wide_random_cuts_hold_at_every_set_of_switches) {
  std::mt19937 rng(1040);
  int checked = 0, wrong = 0, bounds = 0, feasible = 0;
  for (int it = 0; it < milp_test::sanitized_count(1000, 20); ++it) {
    const Net net = random_wide_net(rng);
    const Oracle oracle(net);
    feasible += oracle.best != kNone;
    wrong += count_wrong(net, oracle, rng, DicutBreak::None, &checked, true, &bounds);
  }
  std::printf("  dicut, copies and lower bounds: %d nets feasible, %d lower bounds read, %d cuts checked, %d wrong\n", feasible,
              bounds, checked, wrong);
  CHECK(wrong == 0 && checked > 0 && bounds > 0 && feasible > 0);
}

TEST(dicut_wide_broken_steps_give_wrong_cuts) {
  for (const DicutBreak broken : {DicutBreak::Supply, DicutBreak::Bound}) {
    std::mt19937 rng(1040);
    int checked = 0, wrong = 0;
    for (int it = 0; it < 100; ++it) {
      const Net net = random_wide_net(rng);
      wrong += count_wrong(net, Oracle(net), rng, broken, &checked, true);
    }
    std::printf("  dicut, copies and lower bounds, broken step %d: %d of %d cuts wrong\n", static_cast<int>(broken), wrong, checked);
    CHECK(wrong > 0);
  }
}

TEST(dicut_wide_random_networks_match_the_enumeration) {
  std::mt19937 rng(4099);
  const milp_test::ScopedEnv on("MILP_DICUT", "2");
  const DicutCounts before = dicut_counts();
  int solved = 0;
  for (int it = 0; it < milp_test::sanitized_count(300, 10); ++it) {
    const Net net = random_wide_net(rng);
    const Oracle oracle(net);
    const SolveResult r = solve(build(net, nullptr, &rng), exact_params());
    if (oracle.best == kNone) {
      CHECK(r.status == Status::Infeasible);
      continue;
    }
    ++solved;
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, static_cast<double>(oracle.best), 1e-6 * std::max(1.0, static_cast<double>(oracle.best)));
  }
  const DicutCounts c = dicut_counts();
  std::printf("  dicut, copies and lower bounds: %d solved, %lld with a network, %lld with rows\n", solved,
              c.networks - before.networks, c.with_rows - before.with_rows);
  CHECK(solved > 0 && c.networks - before.networks > 0 && c.with_rows - before.with_rows > 0);
}

TEST(dicut_start_and_work_limit) {
  std::mt19937 rng(31);
  int several = 0;
  for (int it = 0; it < 60; ++it) {
    const MipProblem p = problem(build(random_net(rng, true), nullptr, &rng));
    DicutLoopOptions opt = loop_options();
    const DicutLoopResult with = find_dicut_rows(p, opt);
    opt.crash = false;
    const DicutLoopResult without = find_dicut_rows(p, opt);
    // One LP value whatever the start; the rounds go on from other optima, to nearly the same bound.
    CHECK(with.found() == without.found() && is_finite(with.bound_before) == is_finite(without.bound_before));
    if (is_finite(with.bound_before)) CHECK_NEAR(with.bound_before, without.bound_before, 1e-6 * (1.0 + std::abs(with.bound_before)));
    if (with.rounds < 2) continue;
    ++several;
    // Ended by the limit: the same end twice, with rows that hold like the others.
    opt.crash = true;
    opt.max_work = with.lp_work / 2;
    const DicutLoopResult a = find_dicut_rows(p, opt), b = find_dicut_rows(p, opt);
    CHECK(a.exhausted && a.rounds <= with.rounds);
    CHECK(a.rounds == b.rounds && a.rows.size() == b.rows.size() && a.bound_after == b.bound_after && a.lp_work == b.lp_work);
    opt.max_rounds = 1;
    CHECK(find_dicut_rows(p, opt).rounds <= 1);
  }
  std::printf("  dicut, start and limit: %d of 60 nets with two rounds or more\n", several);
  CHECK(several > 20);
}

TEST(dicut_where_the_solver_does_not_try) {
  const Model m = build(small_net());
  const double want = static_cast<double>(Oracle(small_net()).best);
  auto scans = [] { return dicut_counts().scans; };
  long long s0 = scans();
  milp_test::ScopedEnv env("MILP_DICUT", "0");
  CHECK_NEAR(solve(m, exact_params()).objective, want, 1e-9);
  CHECK(scans() == s0);  // off
  env.set("MILP_DICUT", nullptr);  // the default: on
  CHECK_NEAR(solve(m, exact_params()).objective, want, 1e-9);
  CHECK(scans() == s0 + 1);  // once per solve
  s0 = scans();
  SolverParams p = exact_params();
  p.presolve = false;
  CHECK_NEAR(solve(m, p).objective, want, 1e-9);
  Model q = m;
  q.add_q(0, 0, 2.0);
  CHECK(solve(q, exact_params()).status == Status::Optimal);
  CHECK(scans() == s0);
  // Without a network the search is the same.
  std::mt19937 rng(5);
  for (int it = 0; it < 6; ++it) {
    ModelBuilder b;
    for (int j = 0; j < 24; ++j) {
      b.add_col("x" + std::to_string(j), -1.0 - static_cast<double>(rng() % 20), 0, j % 4 ? 1 : 5,
                j % 4 ? VarType::Binary : VarType::Continuous);
    }
    for (int k = 0; k < 10; ++k) {
      const Index r = b.add_row("c" + std::to_string(k), -kInf, 5.0 + static_cast<double>(rng() % 30));
      for (int j = 0; j < 24; ++j) {
        if (rng() % 3 == 0) b.add_coef(r, j, 1.0 + static_cast<double>(rng() % 9));
      }
    }
    const Model plain = b.build();
    const SolveResult on_result = solve(plain, exact_params());
    const milp_test::ScopedEnv off("MILP_DICUT", "0");
    const SolveResult off_result = solve(plain, exact_params());
    CHECK(on_result.objective == off_result.objective && on_result.x == off_result.x);
    CHECK(on_result.stats.nodes == off_result.stats.nodes && on_result.stats.lp_iterations == off_result.stats.lp_iterations);
  }
}
