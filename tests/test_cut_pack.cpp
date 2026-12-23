// MILP_CUT_PACK (T-0741; solver/cut_pack.hpp; on by default since T-0898): the most disjoint cuts of a graph in
// interchangeable slots. The oracle shares nothing with it: every 0-1 value of a slot's vertices, held against the slot's rows as written here,
// gives the sets of edges that the slot can have; the most slots with disjoint nonempty sets come from a recursion on the
// lowest edge not yet decided (the same sets in every slot) or slot by slot. No basis, no Gray code, no order by size. The
// first tests look at the search alone (its answers, its proof broken on purpose as their control, each of its exits at
// every place it can fall), the next at what is read from a model, the others at whole solves.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/cut_pack.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// ---- graphs, models and the oracle --------------------------------------------------------------------------------

// The draws are the same on every platform only if no call takes two of them among its arguments: the order in which
// a call's arguments are evaluated is the compiler's (gcc and clang differ). Two draws for one call are made in
// statements of their own, or in the declarators of one declaration, which are evaluated in order.
using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}
template <class T>
void shuffle(Rng& rng, std::vector<T>& v) {
  for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[static_cast<size_t>(draw(rng, 0, static_cast<int>(i) - 1))]);
}

using Edges = std::vector<std::array<int, 2>>;

enum GraphKind { kRandom, kPath, kCycle, kComplete, kTwoParts, kWindmill, kKinds };

// A random tree on the vertices [first, first + n) and `more` edges, some of them parallel.
void tree(Rng& rng, int first, int n, int more, Edges* e) {
  for (int v = 1; v < n; ++v) e->push_back({first + draw(rng, 0, v - 1), first + v});
  for (int k = 0; k < more; ++k) {
    const int a = draw(rng, 0, n - 1), b = (a + draw(rng, 1, n - 1)) % n;
    e->push_back({first + a, first + b});
  }
}

// A graph of n vertices, none of them alone, its edges in a random order. A windmill: (n - 1) / 2 triangles at vertex 0.
Edges graph(Rng& rng, GraphKind kind, int n) {
  Edges e;
  switch (kind) {
    case kRandom: tree(rng, 0, n, draw(rng, 0, n), &e); break;
    case kPath:
      for (int v = 1; v < n; ++v) e.push_back({v - 1, v});
      break;
    case kCycle: for (int v = 0; v < n; ++v) e.push_back({v, (v + 1) % n}); break;
    case kComplete:
      for (int a = 0; a < n; ++a) {
        for (int b = a + 1; b < n; ++b) e.push_back({a, b});
      }
      break;
    case kTwoParts:
      tree(rng, 0, n / 2, draw(rng, 0, 2), &e);
      tree(rng, n / 2, n - n / 2, draw(rng, 0, 2), &e);
      break;
    case kWindmill:
      for (int t = 0; 2 * t + 2 < n; ++t) {
        e.push_back({0, 2 * t + 1});
        e.push_back({0, 2 * t + 2});
        e.push_back({2 * t + 1, 2 * t + 2});
      }
      break;
    case kKinds: break;
  }
  shuffle(rng, e);
  return e;
}

// n less the components: the rank of the cuts.
int rank_of(int n, const Edges& edges) {
  std::vector<int> up(static_cast<size_t>(n));
  std::iota(up.begin(), up.end(), 0);
  const std::function<int(int)> top = [&](int v) { return up[static_cast<size_t>(v)] == v ? v : up[static_cast<size_t>(v)] = top(up[static_cast<size_t>(v)]); };
  int rank = 0;
  for (const auto& [a, b] : edges) {
    const int p = top(a), q = top(b);
    if (p != q) up[static_cast<size_t>(p)] = q, ++rank;
  }
  return rank;
}

// The odd sets of an edge column's rows: bit 0 y, bit 1 the edge's first vertex, bit 2 its second. Each row: the columns
// of the set +1, the others -1, at most the set's size less 1.
constexpr std::array<int, 4> kSets = {1, 2, 4, 7};

// S slots of a graph: per slot its vertices, per edge its two vertices there, its fixed vertex and the sides of its rows.
struct Graphs {
  int m = 0;
  std::vector<int> n;
  std::vector<Edges> ends;                   // per slot, per edge
  std::vector<int> pin;                      // per slot
  std::vector<std::array<double, 4>> side;   // per slot and edge (s m + e), per odd set
  int slots() const { return static_cast<int>(n.size()); }
};

// The slots of one graph: each with its own names of the vertices (unless `same`), its own fixed vertex and each edge's
// vertices in either order.
Graphs slots_of(Rng& rng, int n, const Edges& edges, int slots, bool same = false) {
  Graphs g;
  g.m = static_cast<int>(edges.size());
  for (int s = 0; s < slots; ++s) {
    std::vector<int> name(static_cast<size_t>(n));
    std::iota(name.begin(), name.end(), 0);
    if (!same) shuffle(rng, name);
    g.n.push_back(n);
    g.ends.emplace_back();
    for (const auto& [a, b] : edges) {
      const int p = name[static_cast<size_t>(a)], q = name[static_cast<size_t>(b)];
      g.ends.back().push_back(!same && draw(rng, 0, 1) ? std::array<int, 2>{q, p} : std::array<int, 2>{p, q});
    }
    g.pin.push_back(same ? 0 : draw(rng, 0, n - 1));
  }
  g.side.assign(static_cast<size_t>(slots * g.m), {0.0, 0.0, 0.0, 2.0});
  return g;
}

// A model as a list of columns and rows, to be changed entry by entry before it is built, and where its parts are.
struct Draft {
  struct Col {
    double cost = 0.0, lb = 0.0, ub = 1.0;
    VarType type = VarType::Binary;
  };
  struct Row {
    double lb = 0.0, ub = 0.0;
    std::vector<std::pair<int, double>> a;  // column, value
  };
  int slots = 0, m = 0;
  std::vector<Col> cols;
  std::vector<Row> rows;
  std::vector<int> act_col, act_row, pin_row;    // per slot
  std::vector<int> slack_col, edge_row;          // per edge
  std::vector<std::vector<int>> vertex_col;      // per slot, per vertex
  std::vector<int> edge_col;                     // per slot and edge, s m + e
  std::vector<int> xor_row;                      // per slot, edge and odd set, 4 (s m + e) + t

  int y(int s, int e) const { return edge_col[static_cast<size_t>(s * m + e)]; }
  Row& xor_of(int s, int e, int t) { return rows[static_cast<size_t>(xor_row[static_cast<size_t>(4 * (s * m + e) + t)])]; }
};

// The columns slot by slot (x, the vertices, the edge columns), then the slacks; the rows slot by slot (the activation
// row, the fixed vertex, the four rows of each edge column), then the edge equations.
Draft draft(const Graphs& g) {
  Draft d;
  const int S = g.slots(), m = g.m;
  d.slots = S, d.m = m;
  const auto col = [&](double cost) {
    d.cols.push_back({cost, 0.0, 1.0, VarType::Binary});
    return static_cast<int>(d.cols.size()) - 1;
  };
  const auto row = [&](double lb, double ub) {
    d.rows.push_back({lb, ub, {}});
    return static_cast<int>(d.rows.size()) - 1;
  };
  d.vertex_col.resize(static_cast<size_t>(S));
  d.edge_col.resize(static_cast<size_t>(S * m));
  for (int s = 0; s < S; ++s) {
    d.act_col.push_back(col(-1.0));
    for (int v = 0; v < g.n[static_cast<size_t>(s)]; ++v) d.vertex_col[static_cast<size_t>(s)].push_back(col(0.0));
    for (int e = 0; e < m; ++e) d.edge_col[static_cast<size_t>(s * m + e)] = col(0.0);
  }
  for (int e = 0; e < m; ++e) d.slack_col.push_back(col(0.0));
  for (int s = 0; s < S; ++s) {
    d.act_row.push_back(row(-kInf, 0.0));
    d.rows.back().a.push_back({d.act_col[static_cast<size_t>(s)], 1.0});
    for (int e = 0; e < m; ++e) d.rows.back().a.push_back({d.y(s, e), -1.0});
    d.pin_row.push_back(row(0.0, 0.0));
    d.rows.back().a.push_back({d.vertex_col[static_cast<size_t>(s)][static_cast<size_t>(g.pin[static_cast<size_t>(s)])], 1.0});
    for (int e = 0; e < m; ++e) {
      const auto& [u, v] = g.ends[static_cast<size_t>(s)][static_cast<size_t>(e)];
      const int z[3] = {d.y(s, e), d.vertex_col[static_cast<size_t>(s)][static_cast<size_t>(u)],
                        d.vertex_col[static_cast<size_t>(s)][static_cast<size_t>(v)]};
      for (int t = 0; t < 4; ++t) {
        d.xor_row.push_back(row(-kInf, g.side[static_cast<size_t>(s * m + e)][static_cast<size_t>(t)]));
        for (int b = 0; b < 3; ++b) d.rows.back().a.push_back({z[b], kSets[static_cast<size_t>(t)] >> b & 1 ? 1.0 : -1.0});
      }
    }
  }
  for (int e = 0; e < m; ++e) {
    d.edge_row.push_back(row(1.0, 1.0));
    for (int s = 0; s < S; ++s) d.rows.back().a.push_back({d.y(s, e), 1.0});
    d.rows.back().a.push_back({d.slack_col[static_cast<size_t>(e)], 1.0});
  }
  return d;
}

// The model: as written, or with the rows and columns in a random order, random names, and about half of the rows
// multiplied by -1. place: where each column of the draft went.
Model build(const Draft& d, Rng* rng = nullptr, std::vector<int>* place = nullptr) {
  std::vector<int> cols(d.cols.size()), rows(d.rows.size());
  std::iota(cols.begin(), cols.end(), 0);
  std::iota(rows.begin(), rows.end(), 0);
  if (rng) shuffle(*rng, cols), shuffle(*rng, rows);
  std::vector<int> at(cols.size());
  ModelBuilder b;
  for (const int j : cols) {
    const Draft::Col& c = d.cols[static_cast<size_t>(j)];
    const std::string name = rng ? "v" + std::to_string((*rng)()) + "_" + std::to_string(j) : "x" + std::to_string(j);
    at[static_cast<size_t>(j)] = static_cast<int>(b.add_col(name, c.cost, c.lb, c.ub, c.type));
  }
  for (const int i : rows) {
    const Draft::Row& r = d.rows[static_cast<size_t>(i)];
    const bool flip = rng && draw(*rng, 0, 1);
    const Index row = b.add_row((rng ? "c" + std::to_string((*rng)()) + "_" : "r") + std::to_string(i),
                                flip ? -r.ub : r.lb, flip ? -r.lb : r.ub);
    for (const auto& [j, v] : r.a) b.add_coef(row, at[static_cast<size_t>(j)], flip ? -v : v);
  }
  if (place) *place = at;
  return b.build();
}

// Per slot, every nonempty set of edges (bit e) of a 0-1 point of its rows as written: each value of its vertices with
// the fixed one at 0, and per edge each value of y that its four rows allow there.
std::vector<std::set<uint64_t>> sets_of(const Graphs& g) {
  std::vector<std::set<uint64_t>> out(static_cast<size_t>(g.slots()));
  for (int s = 0; s < g.slots(); ++s) {
    const int n = g.n[static_cast<size_t>(s)];
    for (uint32_t value = 0; value < uint32_t{1} << n; ++value) {
      if (value >> g.pin[static_cast<size_t>(s)] & 1) continue;
      std::vector<uint64_t> sets{0};
      for (int e = 0; e < g.m && !sets.empty(); ++e) {
        const auto& [a, b] = g.ends[static_cast<size_t>(s)][static_cast<size_t>(e)];
        int allowed = 0;
        for (int y = 0; y < 2; ++y) {
          const int z[3] = {y, static_cast<int>(value >> a & 1), static_cast<int>(value >> b & 1)};
          bool holds = true;
          for (int t = 0; t < 4; ++t) {
            int sum = 0;
            for (int k = 0; k < 3; ++k) sum += kSets[static_cast<size_t>(t)] >> k & 1 ? z[k] : -z[k];
            holds &= sum <= g.side[static_cast<size_t>(s * g.m + e)][static_cast<size_t>(t)];
          }
          if (holds) allowed |= 1 << y;
        }
        if (allowed == 0) sets.clear();
        if (allowed == 2) {
          for (uint64_t& q : sets) q |= uint64_t{1} << e;
        }
        if (allowed == 3) {
          const size_t k = sets.size();
          for (size_t i = 0; i < k; ++i) sets.push_back(sets[i] | uint64_t{1} << e);
        }
      }
      for (const uint64_t q : sets) {
        if (q) out[static_cast<size_t>(s)].insert(q);
      }
    }
  }
  return out;
}

// Those without a smaller one in them: a packing may take these alone.
std::vector<uint64_t> least(const std::set<uint64_t>& sets) {
  std::vector<uint64_t> all(sets.begin(), sets.end()), out;
  std::stable_sort(all.begin(), all.end(), [](uint64_t a, uint64_t b) { return std::popcount(a) < std::popcount(b); });
  for (const uint64_t q : all) {
    if (std::none_of(out.begin(), out.end(), [q](uint64_t p) { return (p & ~q) == 0; })) out.push_back(q);
  }
  return out;
}

// The most slots with disjoint sets, one set each; in *packing such sets. With the same sets in every slot: the most
// disjoint sets, decided edge by edge from the lowest (no set has it, or the one that has it), at most the slots (in
// *unbounded: without that limit). Otherwise slot by slot (for a few slots).
int optimum(const Graphs& g, std::vector<uint64_t>* packing = nullptr, int* unbounded = nullptr) {
  const std::vector<std::set<uint64_t>> sets = sets_of(g);
  const int S = g.slots();
  const uint64_t all = g.m == 64 ? ~uint64_t{0} : (uint64_t{1} << g.m) - 1;
  std::vector<uint64_t> found;
  int best = 0;
  if (std::all_of(sets.begin(), sets.end(), [&](const auto& q) { return q == sets[0]; })) {
    const std::vector<uint64_t> family = least(sets[0]);
    std::unordered_map<uint64_t, int> memo;
    const std::function<int(uint64_t)> most = [&](uint64_t free) -> int {
      if (free == 0) return 0;
      if (const auto it = memo.find(free); it != memo.end()) return it->second;
      const uint64_t low = free & (~free + 1);
      int b = most(free & ~low);
      for (const uint64_t q : family) {
        if ((q & low) && (q & ~free) == 0) b = std::max(b, 1 + most(free & ~q));
      }
      return memo[free] = b;
    };
    best = std::min(S, most(all));
    if (unbounded) *unbounded = most(all);
    for (uint64_t free = all; free != 0 && static_cast<int>(found.size()) < best;) {
      const uint64_t low = free & (~free + 1);
      if (most(free & ~low) == most(free)) {
        free &= ~low;
        continue;
      }
      for (const uint64_t q : family) {
        if ((q & low) && (q & ~free) == 0 && 1 + most(free & ~q) == most(free)) {
          found.push_back(q);
          free &= ~q;
          break;
        }
      }
    }
  } else {
    REQUIRE(S <= 6);
    std::vector<std::vector<uint64_t>> family;
    for (const auto& q : sets) family.push_back(least(q));
    std::vector<std::map<uint64_t, int>> memo(static_cast<size_t>(S));
    const std::function<int(int, uint64_t)> most = [&](int s, uint64_t used) -> int {
      if (s == S) return 0;
      if (const auto it = memo[static_cast<size_t>(s)].find(used); it != memo[static_cast<size_t>(s)].end()) return it->second;
      int b = most(s + 1, used);
      for (const uint64_t q : family[static_cast<size_t>(s)]) {
        if ((q & used) == 0) b = std::max(b, 1 + most(s + 1, used | q));
      }
      return memo[static_cast<size_t>(s)][used] = b;
    };
    best = most(0, 0);
    uint64_t used = 0;
    for (int s = 0; s < S; ++s) {
      if (most(s + 1, used) == most(s, used)) continue;
      for (const uint64_t q : family[static_cast<size_t>(s)]) {
        if ((q & used) == 0 && 1 + most(s + 1, used | q) == most(s, used)) {
          found.push_back(q);
          used |= q;
          break;
        }
      }
    }
  }
  REQUIRE(static_cast<int>(found.size()) == best);
  if (packing) *packing = found;
  return best;
}

CutPackInstance read(const Model& m, int broken = 0) {
  CutPackInstance in;
  const char* reason = "";
  long long looked = 0;
  const bool ok = cut_pack_read(m, &in, &reason, &looked, broken);
  if (!ok) std::printf("  not read: %s\n", reason);
  REQUIRE(ok);
  return in;
}

// The reason why it is not read; empty if it is.
std::string refused(const Model& m, long long* looked = nullptr, int broken = 0) {
  CutPackInstance in;
  const char* reason = "";
  long long seen = -1;
  const bool ok = cut_pack_read(m, &in, &reason, &seen, broken);
  if (looked) *looked = seen;
  CHECK_EQ(ok, *reason == '\0');
  return reason;
}

// The instance's edge of each of the draft's (by the slacks).
std::vector<int> edges_in(const Draft& d, const CutPackInstance& in, const std::vector<int>& place) {
  std::vector<int> out(static_cast<size_t>(d.m), -1);
  for (int e = 0; e < d.m; ++e) {
    for (Index f = 0; f < in.edges; ++f) {
      if (in.slack[static_cast<size_t>(f)] == place[static_cast<size_t>(d.slack_col[static_cast<size_t>(e)])]) out[static_cast<size_t>(e)] = f;
    }
  }
  return out;
}
uint64_t mapped(const std::vector<int>& edge, uint64_t q) {
  uint64_t out = 0;
  for (size_t e = 0; e < edge.size(); ++e) {
    if (q >> e & 1) out |= uint64_t{1} << edge[e];
  }
  return out;
}

// Disjoint nonempty sets, no more than the slots, that lift to a point of the model with minus their number as its value.
bool packs(const Model& m, const CutPackInstance& in, const std::vector<uint64_t>& cuts) {
  uint64_t used = 0;
  for (const uint64_t q : cuts) {
    if (q == 0 || (q & used)) return false;
    used |= q;
  }
  const std::vector<double> x = cut_pack_point(in, cuts);
  return static_cast<Index>(cuts.size()) <= in.slots && !x.empty() && m.violation(x).max() == 0.0 &&
         m.objective_value(x) == -static_cast<double>(cuts.size());
}

// A finished search with the optimum, whose packing is a point of the model.
bool right(const Model& m, const CutPackInstance& in, const CutPackResult& r, int best) {
  return r.end == CutPackEnd::Complete && static_cast<int>(r.best.size()) == best && packs(m, in, r.best);
}

// One edge of one slot moved to other vertices of it in all four of its rows: the same rank, cuts that are not all the
// same. False where no such move was found.
bool rewire(Rng& rng, Graphs& g, int s) {
  const int n = g.n[static_cast<size_t>(s)];
  Edges& ends = g.ends[static_cast<size_t>(s)];
  const int rank = rank_of(n, ends);
  const std::set<uint64_t> before = sets_of(g)[static_cast<size_t>(s)];
  for (int tries = 0; tries < 50; ++tries) {
    const int e = draw(rng, 0, g.m - 1);
    const std::array<int, 2> was = ends[static_cast<size_t>(e)];
    const int a = draw(rng, 0, n - 1), b = (a + draw(rng, 1, n - 1)) % n;
    ends[static_cast<size_t>(e)] = {a, b};
    std::vector<int> degree(static_cast<size_t>(n), 0);
    for (const auto& [p, q] : ends) ++degree[static_cast<size_t>(p)], ++degree[static_cast<size_t>(q)];
    if (rank_of(n, ends) == rank && std::count(degree.begin(), degree.end(), 0) == 0 &&
        sets_of(g)[static_cast<size_t>(s)] != before) {
      return true;
    }
    ends[static_cast<size_t>(e)] = was;
  }
  return false;
}

// A random graph of each kind, with its slots: scarce, as many as its most disjoint cuts, or more.
struct Case {
  Graphs g;
  int n = 0, rank = 0;
  GraphKind kind = kRandom;
};
Case random_case(Rng& rng, GraphKind kind, int n, int slots_kind) {
  Case c;
  c.kind = kind, c.n = n;
  const Edges e = graph(rng, kind, n);
  c.rank = rank_of(n, e);
  int most = 0;
  optimum(slots_of(rng, n, e, 1, true), nullptr, &most);
  const int slots[] = {2, std::max(2, most - 1), std::max(2, most), std::min(64, c.rank + 1)};
  c.g = slots_of(rng, n, e, slots[slots_kind % 4]);
  return c;
}

// Cases whose greedy packing is not the best one (graphs of 8 to 12 vertices, as many slots as the rank and one): the
// searches for the larger counts have something to find.
std::vector<Case> past_greedy(Rng& rng, int count) {
  std::vector<Case> out;
  while (static_cast<int>(out.size()) < count) {
    const Case c = random_case(rng, kRandom, draw(rng, 8, 12), 3);
    if (cut_pack_search(read(build(draft(c.g))), {}).greedy < optimum(c.g)) out.push_back(c);
  }
  return out;
}

// k triangles at one vertex in k + 1 slots: the most disjoint cuts are k, one in each triangle, as the greedy packing
// finds; that there are no k + 1 takes the search through about 3^k choices.
Graphs windmill(Rng& rng, int k) {
  const int n = 2 * k + 1;
  return slots_of(rng, n, graph(rng, kWindmill, n), k + 1);
}

// A random graph of n vertices in lo to hi slots: the graph first, then the number of slots.
Graphs random_slots(Rng& rng, int n, GraphKind kind, int lo, int hi) {
  const Edges e = graph(rng, kind, n);
  const int slots = draw(rng, lo, hi);
  return slots_of(rng, n, e, slots);
}

}  // namespace

// ---- the search ---------------------------------------------------------------------------------------------------

TEST(cut_pack_against_the_oracle) {
  Rng rng(1);
  int models = 0, below_greedy = 0;
  long long vectors = 0, scans = 0;
  for (int kind = 0; kind < kKinds; ++kind) {
    for (int n = 3; n <= 8; ++n) {
      if ((kind == kTwoParts && n < 4) || (kind == kWindmill && n % 2 == 0)) continue;
      const int count = milp_test::sanitized_count(kind == kRandom ? 24 : 8, 4);
      for (int i = 0; i < count; ++i) {
        const Case c = random_case(rng, static_cast<GraphKind>(kind), n, i);
        const Draft d = draft(c.g);
        std::vector<int> place;
        const Model m = build(d, i % 2 ? &rng : nullptr, &place);
        const int best = optimum(c.g);
        const CutPackInstance in = read(m);
        CHECK_EQ(in.slots, c.g.slots());
        CHECK_EQ(in.edges, c.g.m);
        CHECK_EQ(in.rank, c.rank);
        const CutPackResult r = cut_pack_search(in, {});
        CHECK(right(m, in, r, best));
        CHECK_EQ(r.vectors, (1LL << c.rank) - 1);
        CHECK(r.greedy <= best && !r.lost);
        // The greedy packing stopped at one vector (MILP_DEBUG_CUT_PACK_GREEDY=1): the searches find the rest.
        CutPackOptions one;
        one.greedy = 1;
        const CutPackResult r1 = cut_pack_search(in, one);
        CHECK(right(m, in, r1, best));
        CHECK_EQ(r1.greedy, 1);
        // Every set of the packing is one of the oracle's.
        const std::set<uint64_t> sets = sets_of(c.g)[0];
        const std::vector<int> edge = edges_in(d, in, place);
        for (const uint64_t q : r.best) {
          uint64_t back = 0;
          for (int e = 0; e < c.g.m; ++e) back |= (q >> edge[static_cast<size_t>(e)] & 1) << e;
          CHECK(sets.count(back) == 1);
        }
        ++models;
        below_greedy += r.greedy < best;
        vectors += r.vectors;
        scans += r.scans;
      }
    }
  }
  std::printf("  %d models, %d of them past the greedy packing; %lld cuts, %lld looked at\n", models, below_greedy, vectors,
              scans);
}

// Larger graphs, and the cases where the greedy packing is not the best one: the searches for the larger counts.
TEST(cut_pack_past_the_greedy_packing) {
  Rng rng(2);
  int models = 0, past = 0;
  const int count = milp_test::sanitized_count(300, 10);
  for (int i = 0; i < count; ++i) {
    const int n = draw(rng, 8, 12);
    const Case c = random_case(rng, i % 5 == 4 ? kTwoParts : kRandom, n, 3);
    const Draft d = draft(c.g);
    const Model m = build(d, &rng);
    const int best = optimum(c.g);
    const CutPackInstance in = read(m);
    const CutPackResult r = cut_pack_search(in, {});
    CHECK(right(m, in, r, best));
    ++models;
    past += r.greedy < best;
  }
  std::printf("  %d models, %d of them past the greedy packing\n", models, past);
  if (!milp_test::kSanitized) CHECK(past > 0);  // 7 of the 300; a sanitizer build tries 30
}

// The control of the tests above: each step of the proof left out must give a wrong answer that they see. 2: slots whose
// cuts are others of the same rank; 4: one row of one slot that allows more than the XOR. The others on the cases past the
// greedy packing, with the optimum as the witness: every wrong answer names the step that dropped it. Few of the models
// of 2 and 4 are answered wrong (one in about forty of 4's): up to 200 of them, until three are.
TEST(cut_pack_broken_proofs_are_seen) {
  Rng rng(3);
  const std::vector<Case> past = past_greedy(rng, milp_test::sanitized_count(12, 3));
  for (int broken = 0; broken <= 5; ++broken) {
    const bool other = broken == 2 || broken == 4;
    int wrong = 0, lost = 0, count = 0;
    const int most = other ? 200 : static_cast<int>(past.size());
    for (int i = 0; i < most && !(other && wrong >= 3); ++i) {
      ++count;
      Graphs g;
      if (other) {
        const int n = draw(rng, 4, 6);
        g = random_slots(rng, n, kRandom, 2, 4);
        const int s = draw(rng, 0, g.slots() - 1);
        if (broken == 2 && !rewire(rng, g, s)) continue;
        if (broken == 4) g.side[static_cast<size_t>(s * g.m + draw(rng, 0, g.m - 1))][static_cast<size_t>(draw(rng, 0, 3))] += 1.0;
      } else {
        g = past[static_cast<size_t>(i)].g;
      }
      const Draft d = draft(g);
      std::vector<int> place;
      const Model m = build(d, &rng, &place);
      if (other) CHECK(!refused(m).empty());
      const CutPackInstance in = read(m, broken);
      std::vector<uint64_t> packing;
      const int best = optimum(g, &packing);
      CutPackOptions o;
      o.broken = broken;
      if (broken == 3) o.scans = 10;
      if (!other) {
        for (const uint64_t q : packing) o.witness.push_back(mapped(edges_in(d, in, place), q));
      }
      const CutPackResult r = cut_pack_search(in, o);
      const bool bad = r.end == CutPackEnd::Complete && !right(m, in, r, best);
      wrong += bad;
      lost += r.lost != nullptr;
      if (!other) CHECK(!bad || r.lost);
      if (broken == 0) CHECK(!bad && !r.lost);
    }
    std::printf("  proof step %d left out: %d of %d wrong, the witness lost %d times\n", broken, wrong, count, lost);
    CHECK_EQ(wrong > 0, broken != 0);
  }
}

// k triangles at one vertex: the cap ends the search for k + 1 from k = 8 on (81,513,714 vectors looked at without it, in
// the order by size alone); the greedy packing is the best one all the same.
TEST(cut_pack_windmills) {
  Rng rng(4);
  for (int k = 2; k <= 9; ++k) {
    if (milp_test::kSanitized && k > 8) continue;
    const Graphs g = windmill(rng, k);
    const Model m = build(draft(g), &rng);
    const CutPackInstance in = read(m);
    CHECK_EQ(in.rank, 2 * k);
    const long long w0 = work::now();
    const CutPackResult r = cut_pack_search(in, {});
    const long long w = work::now() - w0;
    CHECK(r.greedy == k && packs(m, in, r.best) && static_cast<int>(r.best.size()) == k);
    CHECK(r.end == (k >= 8 ? CutPackEnd::Scans : CutPackEnd::Complete));
    std::printf("  k = %d: %s, %lld cuts, %lld looked at, %lld steps, work %lld\n", k,
                r.end == CutPackEnd::Complete ? "complete" : "capped", r.vectors, r.scans, r.calls, w);
  }
}

// Every packing of the sets of the oracle lifts to a point of the model, and the point's cuts are the packing again; what
// is no packing of the slots lifts to nothing.
TEST(cut_pack_lifts_every_packing) {
  Rng rng(5);
  int points = 0;
  for (int i = 0; i < 40; ++i) {
    const Case c = random_case(rng, i % 3 ? kRandom : kCycle, draw(rng, 3, 7), i);
    const Draft d = draft(c.g);
    std::vector<int> place;
    const Model m = build(d, &rng, &place);
    const CutPackInstance in = read(m);
    const std::vector<int> edge = edges_in(d, in, place);
    const std::set<uint64_t> sets = sets_of(c.g)[0];
    std::vector<uint64_t> all;
    for (const uint64_t q : sets) all.push_back(mapped(edge, q));
    for (int k = 0; k < 20; ++k) {
      // A random packing of the slots.
      shuffle(rng, all);
      std::vector<uint64_t> cuts;
      uint64_t used = 0;
      for (const uint64_t q : all) {
        if ((q & used) == 0 && static_cast<Index>(cuts.size()) < in.slots && draw(rng, 0, 2)) cuts.push_back(q), used |= q;
      }
      CHECK(packs(m, in, cuts));
      const std::vector<double> x = cut_pack_point(in, cuts);
      bool ok = false;
      CHECK(cut_pack_cuts(in, x, &ok) == cuts && ok);
      ++points;
      if (cuts.empty()) continue;
      // Not disjoint, empty, more than the slots.
      std::vector<uint64_t> no = cuts;
      no.push_back(cuts[0]);
      CHECK(cut_pack_point(in, no).empty());
      no.back() = 0;
      CHECK(cut_pack_point(in, no).empty());
      no.assign(static_cast<size_t>(in.slots) + 1, 0);
      CHECK(cut_pack_point(in, no).empty());
    }
    // A set of edges that no slot has.
    for (int e = 0; e < c.g.m; ++e) {
      if (!sets.count(uint64_t{1} << e)) CHECK(cut_pack_point(in, {mapped(edge, uint64_t{1} << e)}).empty());
    }
    // A point that is not 0-1, or short.
    std::vector<double> x = cut_pack_point(in, {});
    bool ok = true;
    x[static_cast<size_t>(draw(rng, 0, static_cast<int>(x.size()) - 1))] = 0.5;
    CHECK(cut_pack_cuts(in, x, &ok).empty() && !ok);
    x.assign(x.size(), 0.0);
    x[0] = std::nan("");
    CHECK(cut_pack_cuts(in, x, &ok).empty() && !ok);
    x.assign(1, 0.0);
    cut_pack_cuts(in, x, &ok);
    CHECK(!ok);
  }
  std::printf("  %d packings lifted\n", points);
}

// Past a cap nothing is proven: at every cap below the one that the search needs it ends at the cap with a packing; a stop
// at each place it is asked ends the search there; a packing refused ends it with the one before.
TEST(cut_pack_ends_at_every_place) {
  Rng rng(6);
  const std::vector<Case> past = past_greedy(rng, 4);
  int caps = 0, stops = 0, refusals = 0;
  for (const Case& c : past) {
    const Model m = build(draft(c.g), &rng);
    const CutPackInstance in = read(m);
    const int best = optimum(c.g);
    const long long w0 = work::now();
    const CutPackResult all = cut_pack_search(in, {});
    CHECK(right(m, in, all, best));
    // Its work: the cuts, those looked at and the steps.
    CHECK_EQ(work::now() - w0, 4 * all.vectors + 2 * all.scans + (4 + in.rank * in.rank / 2) * all.calls);
    long long need = -1;
    for (long long cap = 0; need < 0; ++cap) {
      CutPackOptions o;
      o.scans = cap;
      const CutPackResult r = cut_pack_search(in, o);
      if (r.end == CutPackEnd::Complete) {
        need = cap;
        CHECK(right(m, in, r, best));
      } else {
        CHECK(r.end == CutPackEnd::Scans && packs(m, in, r.best));
        CHECK(static_cast<int>(r.best.size()) >= all.greedy && static_cast<int>(r.best.size()) <= best);
        ++caps;
      }
    }
    CHECK(need > 0);
    // Stops: asked at the start, after the enumeration, after each packing found and every kPoll vectors looked at.
    int asked = 0;
    CutPackOptions o;
    o.stop = [&] { return ++asked < 0; };
    cut_pack_search(in, o);
    CHECK(asked >= 3 + best - all.greedy);
    for (int k = 1; k <= asked; ++k) {
      int n = 0;
      o.stop = [&] { return ++n >= k; };
      const CutPackResult r = cut_pack_search(in, o);
      CHECK(r.end == CutPackEnd::Stopped && (r.best.empty() || packs(m, in, r.best)));
      CHECK(k > 2 || r.best.empty());
      ++stops;
    }
    // The packings found: the greedy one and one for each count past it.
    int accepted = 0;
    o = {};
    o.accept = [&](const std::vector<uint64_t>& cuts) {
      CHECK(static_cast<int>(cuts.size()) == all.greedy + accepted && packs(m, in, cuts));
      ++accepted;
      return true;
    };
    CHECK(right(m, in, cut_pack_search(in, o), best));
    CHECK_EQ(accepted, 1 + best - all.greedy);
    for (int k = 1; k <= accepted; ++k) {
      int n = 0;
      o.accept = [&](const std::vector<uint64_t>&) { return ++n < k; };
      const CutPackResult r = cut_pack_search(in, o);
      CHECK(r.end == CutPackEnd::Refused);
      CHECK_EQ(static_cast<int>(r.best.size()), k == 1 ? 0 : all.greedy + k - 2);
      ++refusals;
    }
  }
  std::printf("  %d caps, %d stops, %d refusals\n", caps, stops, refusals);
}

// A witness: never lost by the search as it is, and one that is no packing of the span is named as such.
TEST(cut_pack_witness) {
  Rng rng(7);
  for (int i = 0; i < 30; ++i) {
    const Case c = random_case(rng, kRandom, draw(rng, 4, 9), i);
    const Draft d = draft(c.g);
    std::vector<int> place;
    const Model m = build(d, &rng, &place);
    const CutPackInstance in = read(m);
    std::vector<uint64_t> packing;
    optimum(c.g, &packing);
    const std::vector<int> edge = edges_in(d, in, place);
    CutPackOptions o;
    for (const uint64_t q : packing) o.witness.push_back(mapped(edge, q));
    CHECK(!cut_pack_search(in, o).lost);
    // The witness from the optimum's point, as the solve reads it.
    bool ok = false;
    CHECK(cut_pack_cuts(in, cut_pack_point(in, o.witness), &ok) == o.witness && ok);
    const std::set<uint64_t> sets = sets_of(c.g)[0];
    for (int e = 0; e < c.g.m; ++e) {
      if (sets.count(uint64_t{1} << e)) continue;
      o.witness = {mapped(edge, uint64_t{1} << e)};
      const CutPackResult r = cut_pack_search(in, o);
      CHECK(r.lost && std::string(r.lost) == "enumeration of the cuts");
      break;
    }
  }
}

// ---- what is read -------------------------------------------------------------------------------------------------

// The same model in other forms: the rows and columns in any order, rows multiplied by -1, integer columns in [0, 1]
// rather than binary ones, each vertex as the fixed one.
TEST(cut_pack_reads_every_form) {
  Rng rng(8);
  int models = 0;
  for (int i = 0; i < 20; ++i) {
    const int n = draw(rng, 3, 7);
    Case c = random_case(rng, kRandom, n, i);
    const int best = optimum(c.g);
    for (int pin = 0; pin < n; ++pin) {
      c.g.pin[static_cast<size_t>(draw(rng, 0, c.g.slots() - 1))] = pin;
      Draft d = draft(c.g);
      if (pin % 2) {
        for (Draft::Col& col : d.cols) col.type = draw(rng, 0, 1) ? VarType::Integer : VarType::Binary;
      }
      const Model m = build(d, &rng);
      const CutPackInstance in = read(m);
      CHECK(right(m, in, cut_pack_search(in, {}), best));
      ++models;
    }
  }
  std::printf("  %d models\n", models);
}

// Any other row, column or entry, sign or side: not read.
TEST(cut_pack_changed_models_are_refused) {
  struct Change {
    const char* what;
    std::function<void(Rng&, Draft&)> apply;
  };
  const auto slot = [](Rng& r, const Draft& d) { return draw(r, 0, d.slots - 1); };
  const auto edge = [](Rng& r, const Draft& d) { return draw(r, 0, d.m - 1); };
  const auto other = [](Rng& r, int n, int a) { return (a + draw(r, 1, n - 1)) % n; };
  const auto some_xor = [=](Rng& r, Draft& d) -> Draft::Row& {  // a slot, an edge, one of its four rows
    const int s = slot(r, d), e = edge(r, d), t = draw(r, 0, 3);
    return d.xor_of(s, e, t);
  };
  std::vector<Change> changes;
  changes.push_back({"the sign of an activation", [=](Rng& r, Draft& d) {
    d.rows[static_cast<size_t>(d.act_row[static_cast<size_t>(slot(r, d))])].a[0].second = -1.0;
  }});
  changes.push_back({"the sign of an edge in an activation row", [=](Rng& r, Draft& d) {
    d.rows[static_cast<size_t>(d.act_row[static_cast<size_t>(slot(r, d))])].a[static_cast<size_t>(1 + edge(r, d))].second = 1.0;
  }});
  changes.push_back({"the side of an activation row", [=](Rng& r, Draft& d) {
    d.rows[static_cast<size_t>(d.act_row[static_cast<size_t>(slot(r, d))])].ub = 1.0;
  }});
  changes.push_back({"the sign of an entry of an XOR row", [=](Rng& r, Draft& d) {
    Draft::Row& row = some_xor(r, d);
    row.a[static_cast<size_t>(draw(r, 0, 2))].second *= -1.0;
  }});
  changes.push_back({"the side of an XOR row", [=](Rng& r, Draft& d) {
    const double by = draw(r, 0, 1) ? 1.0 : -1.0;  // before the row: the right side of += is evaluated first
    some_xor(r, d).ub += by;
  }});
  changes.push_back({"an XOR row as an equation", [=](Rng& r, Draft& d) {
    Draft::Row& row = some_xor(r, d);
    row.lb = row.ub;
  }});
  changes.push_back({"two XOR rows of an edge with the same signs", [=](Rng& r, Draft& d) {
    const int s = slot(r, d), e = edge(r, d), t = draw(r, 0, 3);
    const Draft::Row copy = d.xor_of(s, e, t);
    d.xor_of(s, e, other(r, 4, t)) = copy;
  }});
  changes.push_back({"another vertex of the slot in an XOR row", [=](Rng& r, Draft& d) {
    const int s = slot(r, d), e = edge(r, d), t = draw(r, 0, 3);
    Draft::Row& row = d.xor_of(s, e, t);
    const std::vector<int>& v = d.vertex_col[static_cast<size_t>(s)];
    int w = row.a[1].first;
    while (w == row.a[1].first || w == row.a[2].first) w = v[static_cast<size_t>(draw(r, 0, static_cast<int>(v.size()) - 1))];
    row.a[static_cast<size_t>(draw(r, 1, 2))].first = w;
  }});
  changes.push_back({"a vertex of another slot in an edge's rows", [=](Rng& r, Draft& d) {
    const int s = slot(r, d), e = edge(r, d), t = other(r, d.slots, s), b = draw(r, 1, 2);
    const std::vector<int>& v = d.vertex_col[static_cast<size_t>(t)];
    const int w = v[static_cast<size_t>(draw(r, 0, static_cast<int>(v.size()) - 1))];
    for (int k = 0; k < 4; ++k) d.xor_of(s, e, k).a[static_cast<size_t>(b)].first = w;
  }});
  changes.push_back({"an edge column out of an XOR row", [=](Rng& r, Draft& d) {
    Draft::Row& row = some_xor(r, d);
    row.a.erase(row.a.begin());
  }});
  changes.push_back({"the fixed vertex at 1", [=](Rng& r, Draft& d) {
    Draft::Row& row = d.rows[static_cast<size_t>(d.pin_row[static_cast<size_t>(slot(r, d))])];
    row.lb = row.ub = 1.0;
  }});
  changes.push_back({"the fixed vertex at most 0", [=](Rng& r, Draft& d) {
    d.rows[static_cast<size_t>(d.pin_row[static_cast<size_t>(slot(r, d))])].lb = -kInf;
  }});
  changes.push_back({"a slot's fixed vertex in another slot", [=](Rng& r, Draft& d) {
    const int s = slot(r, d), t = other(r, d.slots, s);
    Draft::Row& row = d.rows[static_cast<size_t>(d.pin_row[static_cast<size_t>(s)])];
    const std::vector<int>& v = d.vertex_col[static_cast<size_t>(t)];
    const int fixed = d.rows[static_cast<size_t>(d.pin_row[static_cast<size_t>(t)])].a[0].first;
    int w = fixed;
    while (w == fixed) w = v[static_cast<size_t>(draw(r, 0, static_cast<int>(v.size()) - 1))];
    row.a[0].first = w;
  }});
  changes.push_back({"a slack in two edge equations", [=](Rng& r, Draft& d) {
    const int e = edge(r, d), f = other(r, d.m, e);
    d.rows[static_cast<size_t>(d.edge_row[static_cast<size_t>(f)])].a.push_back({d.slack_col[static_cast<size_t>(e)], 1.0});
  }});
  changes.push_back({"one slack for two edges", [=](Rng& r, Draft& d) {
    const int e = edge(r, d), f = other(r, d.m, e);
    d.rows[static_cast<size_t>(d.edge_row[static_cast<size_t>(f)])].a.back().first = d.slack_col[static_cast<size_t>(e)];
  }});
  changes.push_back({"an edge column in another edge equation", [=](Rng& r, Draft& d) {
    const int s = slot(r, d), e = edge(r, d), f = other(r, d.m, e);
    d.rows[static_cast<size_t>(d.edge_row[static_cast<size_t>(e)])].a[static_cast<size_t>(s)].first = d.y(s, f);
  }});
  changes.push_back({"an edge equation as an inequality", [=](Rng& r, Draft& d) {
    d.rows[static_cast<size_t>(d.edge_row[static_cast<size_t>(edge(r, d))])].lb = -kInf;
  }});
  changes.push_back({"an edge equation with side 2", [=](Rng& r, Draft& d) {
    Draft::Row& row = d.rows[static_cast<size_t>(d.edge_row[static_cast<size_t>(edge(r, d))])];
    row.lb = row.ub = 2.0;
  }});
  changes.push_back({"a slack's sign", [=](Rng& r, Draft& d) {
    d.rows[static_cast<size_t>(d.edge_row[static_cast<size_t>(edge(r, d))])].a.back().second = -1.0;
  }});
  changes.push_back({"a cost of -2", [=](Rng& r, Draft& d) {
    d.cols[static_cast<size_t>(d.act_col[static_cast<size_t>(slot(r, d))])].cost = -2.0;
  }});
  changes.push_back({"a cost of an edge column", [=](Rng& r, Draft& d) {
    const double c[] = {1.0, -1.0, 0.5, -1e-12};
    const int k = draw(r, 0, 3);  // before the column: the right side of = is evaluated first
    const int s = slot(r, d), e = edge(r, d);
    d.cols[static_cast<size_t>(d.y(s, e))].cost = c[k];
  }});
  changes.push_back({"a cost of a vertex", [=](Rng& r, Draft& d) {
    const std::vector<int>& v = d.vertex_col[static_cast<size_t>(slot(r, d))];
    d.cols[static_cast<size_t>(v[static_cast<size_t>(draw(r, 0, static_cast<int>(v.size()) - 1))])].cost = draw(r, 0, 1) ? 1.0 : -1.0;
  }});
  changes.push_back({"a cost of a slack", [=](Rng& r, Draft& d) {
    d.cols[static_cast<size_t>(d.slack_col[static_cast<size_t>(edge(r, d))])].cost = draw(r, 0, 1) ? 1.0 : -1.0;
  }});
  changes.push_back({"a bound", [](Rng& r, Draft& d) {
    Draft::Col& c = d.cols[static_cast<size_t>(draw(r, 0, static_cast<int>(d.cols.size()) - 1))];
    const int k = draw(r, 0, 3);
    if (k == 0) c.ub = 2.0;
    if (k == 1) c.lb = -1.0;
    if (k == 2) c.ub = 0.0;
    if (k == 3) c.lb = 1.0;
    c.type = VarType::Integer;
  }});
  changes.push_back({"a continuous column", [](Rng& r, Draft& d) {
    d.cols[static_cast<size_t>(draw(r, 0, static_cast<int>(d.cols.size()) - 1))].type = VarType::Continuous;
  }});
  changes.push_back({"an XOR row more", [=](Rng& r, Draft& d) {
    d.rows.push_back(some_xor(r, d));
  }});
  changes.push_back({"a row less", [](Rng& r, Draft& d) {
    d.rows.erase(d.rows.begin() + draw(r, 0, static_cast<int>(d.rows.size()) - 1));
  }});
  changes.push_back({"a column more", [](Rng&, Draft& d) { d.cols.emplace_back(); }});
  changes.push_back({"an entry more", [=](Rng& r, Draft& d) {
    const int s = slot(r, d);
    d.rows[static_cast<size_t>(d.act_row[static_cast<size_t>(s)])].a.push_back({d.vertex_col[static_cast<size_t>(s)][0], -1.0});
  }});
  changes.push_back({"a slot of two activation columns", [=](Rng& r, Draft& d) {
    d.cols.push_back({-1.0, 0.0, 1.0, VarType::Binary});
    d.rows[static_cast<size_t>(d.act_row[static_cast<size_t>(slot(r, d))])].a.push_back({static_cast<int>(d.cols.size()) - 1, 1.0});
  }});
  int tried = 0;
  for (const int n : {4, 5, 7}) {
    Rng rng(9 + static_cast<unsigned>(n));
    for (const Change& c : changes) {
      for (int i = 0; i < 4; ++i) {
        Draft d = draft(random_case(rng, kRandom, n, i).g);
        CHECK(refused(build(d, &rng)).empty());
        c.apply(rng, d);
        const bool no = !refused(build(d, i ? &rng : nullptr)).empty();
        if (!no) std::printf("  read with a change: %s (n = %d)\n", c.what, n);
        CHECK(no);
        ++tried;
      }
    }
  }
  std::printf("  %d changed models\n", tried);
}

// One edge of one slot elsewhere in all four of its rows, the rank as before: read only where the slot's cuts are the
// others' (by the oracle), and solved right then. With the spans compared by their ranks (MILP_DEBUG_CUT_PACK=2) all are
// read.
TEST(cut_pack_one_slot_with_other_cuts) {
  Rng rng(10);
  int other = 0, same = 0;
  for (int i = 0; i < 60; ++i) {
    const int n = draw(rng, 4, 8);
    Graphs g = random_slots(rng, n, i % 4 ? kRandom : kCycle, 2, 4);
    const int s = draw(rng, 0, g.slots() - 1);
    Edges& ends = g.ends[static_cast<size_t>(s)];
    const Edges& base = g.ends[s == 0 ? 1 : 0];
    const int e = draw(rng, 0, g.m - 1), a = draw(rng, 0, n - 1);
    ends[static_cast<size_t>(e)] = {a, (a + draw(rng, 1, n - 1)) % n};
    std::vector<int> degree(static_cast<size_t>(n), 0);
    for (const auto& [p, q] : ends) ++degree[static_cast<size_t>(p)], ++degree[static_cast<size_t>(q)];
    if (std::count(degree.begin(), degree.end(), 0) > 0) continue;
    const std::vector<std::set<uint64_t>> sets = sets_of(g);
    const bool equal = std::all_of(sets.begin(), sets.end(), [&](const auto& q) { return q == sets[0]; });
    const Model m = build(draft(g), &rng);
    const std::string reason = refused(m);
    CHECK_EQ(reason.empty(), equal);
    if (equal) {
      CHECK(right(m, read(m), cut_pack_search(read(m), {}), optimum(g)));
      ++same;
      continue;
    }
    ++other;
    CHECK_EQ(reason, std::string("slots whose cuts are not the same"));
    CHECK_EQ(refused(m, nullptr, 2).empty(), rank_of(n, ends) == rank_of(n, base));
  }
  std::printf("  %d models with other cuts in a slot, %d with the same\n", other, same);
  CHECK(other > 20 && same > 0);
}

// What is not in the rows and columns: the sense, a constant, other objectives, quadratic and logical parts, and entries
// that a reader of a file would have summed.
TEST(cut_pack_reads_linear_models_only) {
  Rng rng(11);
  const Model m = build(draft(random_case(rng, kRandom, 4, 2).g), &rng);
  CHECK(refused(m).empty());
  const auto no = [&](const std::function<void(Model&)>& change) {
    Model c = m;
    change(c);
    return !refused(c).empty();
  };
  CHECK(no([](Model& c) { c.sense = ObjSense::Maximize; }));
  CHECK(no([](Model& c) { c.obj_offset = 1.0; }));
  CHECK(no([](Model& c) { c.obj_offset = 1e-12; }));
  CHECK(no([](Model& c) { c.objectives.emplace_back(); }));
  CHECK(no([](Model& c) { c.add_q(0, 1, 1.0); }));
  CHECK(no([](Model& c) { c.add_qrow(0, 0, 1, 1.0); }));
  CHECK(no([](Model& c) { c.sos.push_back({"s", 1, {0, 1}, {1.0, 2.0}}); }));
  CHECK(no([](Model& c) { c.indicators.push_back({"i", 0, 1, {1}, {1.0}, 0.0, 1.0}); }));
  // An entry on its neighbour's row, in each column.
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index k = m.A.begin(j); k + 1 < m.A.end(j); ++k) {
      CHECK(no([k](Model& c) { c.A.index[static_cast<size_t>(k)] = c.A.index[static_cast<size_t>(k) + 1]; }));
    }
  }
}

// The sizes on both sides of those read. Slots and edges: refused before anything else is looked at.
TEST(cut_pack_sizes) {
  Rng rng(12);
  const auto looked_at = [](const Graphs& g, std::string* reason) {
    long long looked = 0;
    *reason = refused(build(draft(g)), &looked);
    return looked;
  };
  std::string reason;
  // The numbers of rows and entries may be those of other numbers of slots and edges (1 slot of 4 edges: 2 of 2): then
  // the columns of cost -1 tell.
  const std::string columns = "not as many columns of cost -1 as the rows and entries have slots";
  for (const int slots : {1, 2, 64, 65}) {
    const long long looked = looked_at(slots_of(rng, 4, graph(rng, kCycle, 4), slots), &reason);
    CHECK_EQ(reason.empty(), slots >= 2 && slots <= 64);
    if (slots < 2 || slots > 64) CHECK(looked == 0 || reason == columns);
    if (slots < 2 || slots > 64) std::printf("  %d slots: %s, %lld looked at\n", slots, reason.c_str(), looked);
  }
  // 1 to 64 edges, of 3 vertices (some of them parallel).
  for (const int m : {1, 2, 63, 64}) {
    Edges e;
    for (int k = 0; k < m; ++k) e.push_back({k % 3, (k + 1) % 3});
    if (m == 1) e = {{0, 1}};
    const long long looked = looked_at(slots_of(rng, m == 1 ? 2 : 3, e, 2), &reason);
    CHECK_EQ(reason.empty(), m >= 2 && m <= 63);
    if (m < 2 || m > 63) CHECK(looked == 0 || reason == columns);
    if (m < 2 || m > 63) std::printf("  %d edges: %s, %lld looked at\n", m, reason.c_str(), looked);
  }
  // Ranks 19 and 20: paths of 20 and 21 vertices.
  for (const int n : {20, 21}) {
    const long long looked = looked_at(slots_of(rng, n, graph(rng, kPath, n), 2), &reason);
    CHECK_EQ(reason.empty(), n == 20);
    CHECK(looked > 0);
    if (n == 21) CHECK_EQ(reason, std::string("a rank above 19"));
  }
  // 66 vertices of 33 edges: more than 64 free ones.
  Edges matching;
  for (int k = 0; k < 33; ++k) matching.push_back({2 * k, 2 * k + 1});
  looked_at(slots_of(rng, 66, matching, 2), &reason);
  CHECK_EQ(reason, std::string("a slot of more than 64 vertices, so of a rank above 19"));
  ModelBuilder b;
  long long looked = 0;
  CHECK(!refused(b.build(), &looked).empty() && looked == 0);
}

// ---- whole solves -------------------------------------------------------------------------------------------------

namespace {

SolverParams quiet(int threads = 1, bool det = true) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = det;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// A result that may be returned, judged by the optimum: a point of the model, a bound that holds, a verdict that is so.
bool holds(const Model& m, const SolveResult& r, double best, const SolverParams& p) {
  if (r.status == Status::Infeasible) return best == kInf && !r.has_solution;
  if (r.has_solution && (m.violation(r.x).max() > 1e-6 || r.objective < best - 1e-6 * (1.0 + std::abs(best)))) return false;
  if (is_finite(r.bound) && r.bound > best + 1e-9 * (1.0 + std::abs(best))) return false;
  if (r.status != Status::Optimal) return true;
  return r.has_solution && r.objective - best <= std::max(p.mip_abs_gap, p.mip_rel_gap * std::abs(best)) + 1e-6 * (1.0 + std::abs(best));
}

CutPackCounts since(const CutPackCounts& c) {
  const CutPackCounts n = cut_pack_counts();
  return {n.looked - c.looked, n.tried - c.tried, n.proven - c.proven, n.capped - c.capped, n.stopped - c.stopped,
          n.refused - c.refused};
}

}  // namespace

TEST(cut_pack_solves_against_the_optimum) {
  Rng rng(13);
  const CutPackCounts c0 = cut_pack_counts();
  const int count = milp_test::sanitized_count(24, 4);
  for (int i = 0; i < count; ++i) {
    const Case c = random_case(rng, i % 4 == 3 ? kCycle : kRandom, draw(rng, 4, 7), i);
    const Model m = build(draft(c.g), &rng);
    const double best = -optimum(c.g);
    const SolverParams p = quiet(1 + i % 3, i % 2 == 0);
    const CutPackCounts before = cut_pack_counts();
    milp_test::ScopedEnv env("MILP_CUT_PACK", "0");
    const SolveResult off = solve(m, p);
    CHECK(off.status == Status::Optimal && holds(m, off, best, p));
    CHECK_EQ(since(before).looked, 0);  // off: not even a look
    env.set("MILP_CUT_PACK", "1");
    const SolveResult r = solve(m, p);
    CHECK(since(before).looked == 1 && since(before).proven == 1);
    CHECK(r.status == Status::Optimal && r.has_solution && !r.gap_open);
    CHECK_EQ(r.stats.nodes, 0);
    CHECK_EQ(r.stats.lp_iterations, 0);
    CHECK(r.stats.work > 0);
    CHECK_EQ(m.violation(r.x).max(), 0.0);
    CHECK_EQ(r.objective, best);
    CHECK_EQ(r.bound, best);
  }
  CHECK_EQ(since(c0).proven, count);
}

// Nothing set, or set to nothing, is 1 (T-0898): the same solve in every field, the answer the packing proven; 0 is off,
// without even a look at the model.
TEST(cut_pack_default) {
  Rng rng(898);
  for (int i = 0; i < 8; ++i) {
    const Case c = random_case(rng, i % 4 == 3 ? kCycle : kRandom, 5 + i % 2, i);
    const Model m = build(draft(c.g), &rng);
    const double best = -optimum(c.g);
    const SolverParams p = quiet();
    milp_test::ScopedEnv env("MILP_CUT_PACK", "1");
    const SolveResult set = solve(m, p);
    for (const char* value : {static_cast<const char*>(nullptr), ""}) {
      env.set("MILP_CUT_PACK", value);
      const CutPackCounts before = cut_pack_counts();
      const SolveResult r = solve(m, p);
      CHECK(since(before).looked == 1 && since(before).proven == 1);
      CHECK(r.status == Status::Optimal && r.objective == best && r.bound == best);
      CHECK(r.status == set.status && r.objective == set.objective && r.bound == set.bound && r.x == set.x);
      CHECK_EQ(r.stats.nodes, 0);
      CHECK_EQ(r.stats.work, set.stats.work);
    }
    env.set("MILP_CUT_PACK", "0");
    const CutPackCounts before = cut_pack_counts();
    CHECK(holds(m, solve(m, p), best, p));
    CHECK_EQ(since(before).looked, 0);
  }
}

// Models with a slot of other cuts, with the attempt on: the ordinary solve's, whatever their optimum.
TEST(cut_pack_changed_models_are_solved) {
  Rng rng(14);
  const milp_test::ScopedEnv env("MILP_CUT_PACK", "1");
  const int count = milp_test::sanitized_count(20, 4);
  for (int i = 0; i < count; ++i) {
    const int n = draw(rng, 4, 6);
    Graphs g = random_slots(rng, n, kRandom, 2, 3);
    if (!rewire(rng, g, draw(rng, 0, g.slots() - 1))) continue;
    if (i % 2) g.side[static_cast<size_t>(draw(rng, 0, g.slots() * g.m - 1))][static_cast<size_t>(draw(rng, 0, 3))] += 1.0;
    const Model m = build(draft(g), &rng);
    const double best = -optimum(g);
    const CutPackCounts before = cut_pack_counts();
    const SolverParams p = quiet();
    const SolveResult r = solve(m, p);
    CHECK(since(before).looked == 1 && since(before).tried == 0);
    CHECK(r.status == Status::Optimal && holds(m, r, best, p));
    // Rejected: the solve without the attempt, up to the entries looked at.
    const milp_test::ScopedEnv none("MILP_CUT_PACK", "0");
    const SolveResult off = solve(m, p);
    CHECK(off.status == r.status && off.x == r.x && off.stats.nodes == r.stats.nodes);
    CHECK_EQ(off.stats.lp_iterations, r.stats.lp_iterations);
    CHECK(r.stats.work > off.stats.work && r.stats.work < off.stats.work + 4 * (m.num_rows() + m.num_cols() + m.A.nnz()));
  }
}

// The control of the whole solves: the proof broken on purpose must give answers that the oracle calls wrong. Few of
// the models of 2 and 4 are (two in twenty): up to 200 of them, until three are.
TEST(cut_pack_broken_proofs_give_wrong_answers) {
  Rng rng(15);
  const std::vector<Case> past = past_greedy(rng, 6);
  const milp_test::ScopedEnv env("MILP_CUT_PACK", "1");
  for (int broken = 0; broken <= 5; ++broken) {
    const milp_test::ScopedEnv how("MILP_DEBUG_CUT_PACK", std::to_string(broken).c_str());
    milp_test::ScopedEnv cap;
    if (broken == 3) cap.set("MILP_DEBUG_CUT_PACK_SCANS", "10");
    const bool other = broken == 2 || broken == 4;
    int wrong = 0, count = 0;
    const int most = other ? 200 : static_cast<int>(past.size());
    for (int i = 0; i < most && !(other && wrong >= 3); ++i) {
      ++count;
      Graphs g;
      if (other) {
        const int n = draw(rng, 4, 6);
        g = random_slots(rng, n, kRandom, 2, 4);
        const int s = draw(rng, 0, g.slots() - 1);
        if (broken == 2 && !rewire(rng, g, s)) continue;
        if (broken == 4) g.side[static_cast<size_t>(s * g.m + draw(rng, 0, g.m - 1))][static_cast<size_t>(draw(rng, 0, 3))] += 1.0;
      } else {
        g = past[static_cast<size_t>(i)].g;
      }
      const Model m = build(draft(g), &rng);
      SolverParams p = quiet();
      p.mip_rel_gap = 0.0;
      const SolveResult r = solve(m, p);
      wrong += !holds(m, r, -optimum(g), p);
    }
    std::printf("  proof step %d left out: %d of %d wrong\n", broken, wrong, count);
    CHECK_EQ(wrong > 0, broken != 0);
  }
}

// Past a cap nothing is proven: the ordinary solve answers, with the best packing so far as its start. (Small models:
// those past the greedy packing take the ordinary solve minutes.)
TEST(cut_pack_cap_goes_on) {
  Rng rng(16);
  const milp_test::ScopedEnv env("MILP_CUT_PACK", "1");
  int capped = 0, drawn = 0;
  for (int found = 0; found < 4 && drawn < 400; ++drawn) {
    // As many slots as the rank and one, so that a count is excluded; a search that looks at 3 cuts at least.
    const Case c = random_case(rng, drawn % 2 ? kRandom : kTwoParts, draw(rng, 5, 6), 3);
    const Model m = build(draft(c.g), &rng);
    const CutPackInstance in = read(m);
    long long need = 0;
    CutPackOptions o;
    for (o.scans = 0; cut_pack_search(in, o).end != CutPackEnd::Complete; o.scans = ++need) {}
    if (need < 3) continue;
    ++found;
    const double best = -optimum(c.g);
    for (const long long scans : {1LL, need / 2, need - 1, need}) {
      if (scans < 1) continue;
      const milp_test::ScopedEnv at("MILP_DEBUG_CUT_PACK_SCANS", std::to_string(scans).c_str());
      const CutPackCounts before = cut_pack_counts();
      const SolverParams p = quiet(1 + capped % 2, capped % 4 < 2);
      const SolveResult r = solve(m, p);
      const CutPackCounts n = since(before);
      CHECK(n.tried == 1 && n.capped == (scans < need) && n.proven == (scans == need));
      CHECK(r.status == Status::Optimal && holds(m, r, best, p));
      if (scans < need) std::printf("  n %d, %d slots, cap %lld of %lld: %s %g, %lld nodes, %.2f s\n", c.n, c.g.slots(), scans, need, to_string(r.status), r.objective, r.stats.nodes, r.stats.time);
      capped += static_cast<int>(n.capped);
    }
  }
  std::printf("  %d solves past a cap\n", capped);
  CHECK(capped >= 6);
}

// The windmills of eight and nine triangles: the cap, then the ordinary solve from the greedy packing (the best one).
TEST(cut_pack_windmill_goes_on) {
  Rng rng(17);
  const milp_test::ScopedEnv env("MILP_CUT_PACK", "1");
  for (const int k : {8, 9}) {
    if (milp_test::kSanitized && k > 8) continue;
    const Model m = build(draft(windmill(rng, k)), &rng);
    SolverParams p = quiet();
    p.time_limit = 1.0;
    const CutPackCounts before = cut_pack_counts();
    const SolveResult r = solve(m, p);
    CHECK(since(before).capped == 1);
    CHECK(holds(m, r, -k, p) && r.has_solution && r.objective == -k);
    std::printf("  k = %d: %s, bound %g, %lld nodes, %.2f s\n", k, to_string(r.status), r.bound, r.stats.nodes, r.stats.time);
  }
}

// The limits of the solve: the status of the limit, at most a packing, and no bound.
TEST(cut_pack_limits_of_the_solve) {
  Rng rng(18);
  const milp_test::ScopedEnv env("MILP_CUT_PACK", "1");
  const Graphs g = windmill(rng, 7);
  const Model m = build(draft(g), &rng);
  const double best = -7;
  SolverParams p = quiet();
  const SolveResult whole = solve(m, p);
  CHECK(whole.status == Status::Optimal && whole.objective == best);
  p.time_limit = 0.0;
  SolveResult r = solve(m, p);
  CHECK(r.status == Status::TimeLimit && !is_finite(r.bound) && !r.has_solution);
  std::atomic<bool> flag{true};
  p = quiet();
  p.interrupt = &flag;
  r = solve(m, p);
  CHECK(r.status == Status::Interrupted && !is_finite(r.bound) && !r.has_solution);
  // The work limit, anywhere: reached, the solve ends with it, and the same limit gives the same end.
  int stopped = 0, with_point = 0;
  for (int k = 0; k <= 40; ++k) {
    p = quiet();
    p.work_limit = static_cast<double>(whole.stats.work) * k / 40.0;
    const CutPackCounts before = cut_pack_counts();
    r = solve(m, p);
    CHECK(holds(m, r, best, p));
    CHECK(r.status == Status::IterationLimit || r.status == Status::Optimal);
    CHECK_EQ(since(before).stopped, r.status == Status::IterationLimit);
    if (r.status == Status::IterationLimit) {
      CHECK(!is_finite(r.bound));
      // Not far past the limit: a poll's vectors, or a better point's check.
      CHECK(static_cast<double>(r.stats.work) <= p.work_limit + 100000.0);
      ++stopped;
      with_point += r.has_solution;
    }
    const SolveResult again = solve(m, p);
    CHECK(again.status == r.status && again.x == r.x && again.stats.work == r.stats.work);
  }
  std::printf("  %d of 41 work limits reached, %d with a packing\n", stopped, with_point);
  CHECK(stopped > 10 && with_point > 5);
  // Without deterministic mode the work limit is none, as documented.
  p = quiet(1, false);
  p.work_limit = 0.0;
  CHECK(solve(m, p).status == Status::Optimal);
  // A memory limit too low for the vectors: not tried, nothing allocated, the ordinary solve has its say.
  const Case small = random_case(rng, kRandom, 5, 2);
  const Model s = build(draft(small.g));
  p = quiet();
  p.mem_limit_mb = 0;
  const CutPackCounts before = cut_pack_counts();
  r = solve(s, p);
  CHECK(holds(s, r, -optimum(small.g), p));
  CHECK(since(before).looked == 1 && since(before).tried == 0);
}

// The callback and the trace see each better packing; a callback that stops keeps the point it stopped on. (Models in the
// order past_greedy saw them, so the greedy packing is not the best one.)
TEST(cut_pack_callback_and_trace) {
  Rng rng(19);
  const milp_test::ScopedEnv env("MILP_CUT_PACK", "1");
  const std::vector<Case> past = past_greedy(rng, 4);
  int points = 0, stops = 0;
  for (const Case& c : past) {
    const Model m = build(draft(c.g));
    const double best = -optimum(c.g);
    SolverParams p = quiet();
    p.trace_incumbents = true;
    double last = kInf;
    int calls = 0;
    std::vector<double> x;
    p.on_incumbent = [&](const std::vector<double>& point, double objective, double bound) {
      CHECK(objective < last && bound <= best && m.violation(point).max() == 0.0 && m.objective_value(point) == objective);
      last = objective;
      x = point;
      ++calls;
      return false;
    };
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::Optimal && last == best && x == r.x);
    REQUIRE(!r.incumbent_trace.empty());
    CHECK(r.incumbent_trace.back().last_objective == r.objective);
    CHECK_EQ(r.incumbent_trace.front().source, std::string("cut packing"));
    points += calls;
    CHECK(calls >= 2);
    int before_stop = 0;
    p.on_incumbent = [&](const std::vector<double>& point, double, double) {
      x = point;
      return ++before_stop >= 1;
    };
    const SolveResult s = solve(m, p);
    CHECK(s.status == Status::Interrupted && before_stop == 1 && s.has_solution && s.x == x);
    CHECK(holds(m, s, best, p) && !is_finite(s.bound));
    ++stops;
  }
  std::printf("  %d packings reported by %zu solves, %d solves stopped\n", points, past.size(), stops);
}

// What the attempt does not handle goes to the ordinary solve before the model is looked at.
TEST(cut_pack_leaves_to_the_ordinary_solve) {
  Rng rng(20);
  const milp_test::ScopedEnv env("MILP_CUT_PACK", "1");
  const Case c = random_case(rng, kRandom, 5, 3);
  const Draft d = draft(c.g);
  const Model m = build(d);
  const double best = -optimum(c.g);
  const CutPackCounts c0 = cut_pack_counts();
  // Starts: the point of no cut, a part of it, and a point of the optimum.
  const CutPackInstance in = read(m);
  for (int kind = 0; kind < 3; ++kind) {
    std::vector<double> x = cut_pack_point(in, {});
    if (kind == 1) std::fill(x.begin() + 3, x.end(), std::nan(""));
    if (kind == 2) x = cut_pack_point(in, cut_pack_search(in, {}).best);
    const SolverParams p = quiet();
    const SolveResult r = solve(m, p, x);
    CHECK(r.status == Status::Optimal && holds(m, r, best, p));
  }
  SolverParams p = quiet();
  p.duals = 2;
  SolveResult r = solve(m, p);
  CHECK(r.status == Status::Optimal && holds(m, r, best, p) && r.has_duals);
  p = quiet();
  p.node_limit = 0;
  CHECK(holds(m, solve(m, p), best, p));
  {
    const milp_test::ScopedEnv cutoff("MILP_CUTOFF", "1e9");
    p = quiet();
    CHECK(holds(m, solve(m, p), best, p));
  }
  {
    const milp_test::ScopedEnv only("MILP_PRESOLVE_ONLY", "1");
    CHECK(solve(m, quiet()).status == Status::Unknown);
  }
  CHECK_EQ(since(c0).looked, 0);
  // The stages of several objectives are solves of a solve.
  Model two = m;
  Objective o;
  o.cols = {0};
  o.coefs = {1.0};
  o.priority = -1;
  two.objectives.push_back(o);
  CHECK(solve(two, quiet()).status == Status::Optimal);
  CHECK_EQ(since(c0).tried, 0);
  // The mirrored model is another one: solved by the ordinary solve.
  Model most = m;
  most.sense = ObjSense::Maximize;
  for (double& v : most.obj) v = v == 0.0 ? 0.0 : -v;
  const SolveResult mirrored = solve(most, quiet());
  CHECK(mirrored.status == Status::Optimal);
  CHECK_NEAR(mirrored.objective, -best, 1e-6);
  CHECK_EQ(since(c0).tried, 0);
}

// Solves side by side give what they give alone.
TEST(cut_pack_solves_side_by_side) {
  Rng rng(21);
  const milp_test::ScopedEnv env("MILP_CUT_PACK", "1");
  std::vector<Model> m;
  for (const Case& c : past_greedy(rng, 3)) m.push_back(build(draft(c.g), &rng));
  const SolverParams p = quiet();
  std::vector<SolveResult> alone, both(6);
  for (const Model& q : m) alone.push_back(solve(q, p));
  std::vector<std::thread> t;
  for (size_t i = 0; i < 6; ++i) t.emplace_back([&, i] { both[i] = solve(m[i % 3], p); });
  for (std::thread& q : t) q.join();
  for (size_t i = 0; i < 6; ++i) {
    const SolveResult& a = alone[i % 3];
    CHECK(a.status == Status::Optimal && a.status == both[i].status && a.x == both[i].x && a.bound == both[i].bound);
    CHECK_EQ(a.stats.work, both[i].stats.work);
  }
}
