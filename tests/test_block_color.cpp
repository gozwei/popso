// MILP_BLOCK_COLOR (T-0744; solver/block_color.hpp; on by default since T-0898): the least number of colors of a conflict
// graph, proven block by block. The oracles share nothing with it: the chromatic number from the least cover of the vertices by
// independent sets (every subset), from plain backtracking in the order of the vertices, and for the smallest graphs from
// every assignment of colors; the blocks from another rule (two edges at a vertex are in one block when their other ends are
// joined without it); and for models whose rows were changed, every point of the model held against its rows as written
// here. The first tests look at the search alone (its answers, its proof broken on purpose as their control, its exits at
// every place it can fall), the next at what is read from a model, the others at whole solves.

#include <algorithm>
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
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/block_color.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// ---- graphs and oracles -------------------------------------------------------------------------------------------

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}
template <class T>
void shuffle(Rng& rng, std::vector<T>& v) {
  for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[static_cast<size_t>(draw(rng, 0, static_cast<int>(i) - 1))]);
}

struct Graph {
  int n = 0;
  std::vector<std::pair<int, int>> edges;  // never a loop
  void add(int a, int b) { edges.emplace_back(a, b); }
  // Another graph beside this one; returns the number of its first vertex.
  int put(const Graph& g) {
    const int first = n;
    n += g.n;
    for (auto [a, b] : g.edges) add(first + a, first + b);
    return first;
  }
  std::vector<std::pair<Index, Index>> pairs() const {
    std::vector<std::pair<Index, Index>> p;
    for (auto [a, b] : edges) p.emplace_back(a, b);
    return p;
  }
};

// The neighbors of each vertex as bits (n <= 32).
std::vector<uint32_t> bits(const Graph& g) {
  std::vector<uint32_t> nb(static_cast<size_t>(g.n), 0);
  for (auto [a, b] : g.edges) {
    nb[static_cast<size_t>(a)] |= uint32_t{1} << b;
    nb[static_cast<size_t>(b)] |= uint32_t{1} << a;
  }
  return nb;
}

// The chromatic number by the least cover with independent sets, over every subset (n <= 14), and a coloring with it.
int chromatic(const Graph& g, std::vector<int>* coloring = nullptr) {
  REQUIRE(g.n <= 14);
  const std::vector<uint32_t> nb = bits(g);
  const uint32_t all = (uint32_t{1} << g.n) - 1;
  std::vector<uint8_t> independent(size_t{1} << g.n, 0), least(size_t{1} << g.n, 0);
  std::vector<uint32_t> first(size_t{1} << g.n, 0);
  independent[0] = 1;
  for (uint32_t s = 1; s <= all; ++s) {
    const int v = std::countr_zero(s);
    const uint32_t rest = s & (s - 1);
    independent[s] = independent[rest] && !(nb[static_cast<size_t>(v)] & rest);
    // The set of the lowest vertex: each independent one of it and some of the others.
    least[s] = 255;
    for (uint32_t t = rest;; t = (t - 1) & rest) {
      const uint32_t set = t | (uint32_t{1} << v);
      if (independent[set] && least[s & ~set] + 1 < least[s]) {
        least[s] = static_cast<uint8_t>(least[s & ~set] + 1);
        first[s] = set;
      }
      if (t == 0) break;
    }
  }
  if (coloring) {
    coloring->assign(static_cast<size_t>(g.n), -1);
    int c = 0;
    for (uint32_t s = all; s; s &= ~first[s], ++c) {
      for (uint32_t t = first[s]; t; t &= t - 1) (*coloring)[static_cast<size_t>(std::countr_zero(t))] = c;
    }
  }
  return least[all];
}

// The chromatic number by every assignment of k colors, k = 1, 2, ... (n <= 7).
int chromatic_by_assignments(const Graph& g) {
  REQUIRE(g.n <= 7);
  if (g.n == 0) return 0;
  for (int k = 1;; ++k) {
    long long count = 1;
    for (int i = 0; i < g.n; ++i) count *= k;
    for (long long a = 0; a < count; ++a) {
      std::vector<int> c(static_cast<size_t>(g.n));
      long long r = a;
      for (int i = 0; i < g.n; ++i) c[static_cast<size_t>(i)] = static_cast<int>(r % k), r /= k;
      if (std::all_of(g.edges.begin(), g.edges.end(), [&](auto e) {
            return c[static_cast<size_t>(e.first)] != c[static_cast<size_t>(e.second)];
          })) {
        return k;
      }
    }
  }
}

// Whether k colors are enough, and a coloring with them: every color for each vertex in turn, in the order of a
// breadth-first walk from the vertices with the smallest numbers, back on a conflict with a vertex before it.
bool colorable(const Graph& g, int k, std::vector<int>* coloring = nullptr) {
  const size_t n = static_cast<size_t>(g.n);
  std::vector<std::vector<int>> nb(n);
  for (auto [a, b] : g.edges) nb[static_cast<size_t>(a)].push_back(b), nb[static_cast<size_t>(b)].push_back(a);
  std::vector<int> order, place(n, -1);
  for (int s = 0; s < g.n; ++s) {
    if (place[static_cast<size_t>(s)] >= 0) continue;
    place[static_cast<size_t>(s)] = static_cast<int>(order.size());
    order.push_back(s);
    for (size_t h = order.size() - 1; h < order.size(); ++h) {
      for (const int w : nb[static_cast<size_t>(order[h])]) {
        if (place[static_cast<size_t>(w)] < 0) place[static_cast<size_t>(w)] = static_cast<int>(order.size()), order.push_back(w);
      }
    }
  }
  std::vector<std::vector<int>> before(n);  // per place, the places of the neighbors before it
  for (auto [a, b] : g.edges) {
    const int p = place[static_cast<size_t>(a)], q = place[static_cast<size_t>(b)];
    before[static_cast<size_t>(std::max(p, q))].push_back(std::min(p, q));
  }
  std::vector<int> c(n, -1);
  const std::function<bool(int)> go = [&](int p) {
    if (p == g.n) return true;
    for (int x = 0; x < k; ++x) {
      const auto& b = before[static_cast<size_t>(p)];
      if (std::any_of(b.begin(), b.end(), [&](int u) { return c[static_cast<size_t>(u)] == x; })) continue;
      c[static_cast<size_t>(p)] = x;
      if (go(p + 1)) return true;
    }
    c[static_cast<size_t>(p)] = -1;
    return false;
  };
  if (!go(0)) return false;
  if (coloring) {
    coloring->assign(n, -1);
    for (size_t v = 0; v < n; ++v) (*coloring)[v] = c[static_cast<size_t>(place[v])];
  }
  return true;
}

int chromatic_by_backtracking(const Graph& g, std::vector<int>* coloring = nullptr) {
  int k = g.n > 0 ? 1 : 0;
  while (!colorable(g, k, coloring)) ++k;
  return k;
}

// The blocks (vertex sets, sorted) by another rule than the solver's: two edges at a vertex u are in one block when their
// other ends are joined in the graph without u; each block is the union of such edges. Bridges are blocks of two.
std::vector<std::vector<int>> blocks_of(const Graph& g) {
  std::set<std::pair<int, int>> unique;
  for (auto [a, b] : g.edges) unique.emplace(std::min(a, b), std::max(a, b));
  const std::vector<std::pair<int, int>> e(unique.begin(), unique.end());
  std::vector<std::vector<std::pair<int, int>>> at(static_cast<size_t>(g.n));  // per vertex: (other end, edge)
  for (size_t k = 0; k < e.size(); ++k) {
    at[static_cast<size_t>(e[k].first)].emplace_back(e[k].second, static_cast<int>(k));
    at[static_cast<size_t>(e[k].second)].emplace_back(e[k].first, static_cast<int>(k));
  }
  std::vector<int> root(e.size());
  std::iota(root.begin(), root.end(), 0);
  const std::function<int(int)> find = [&](int x) {
    return root[static_cast<size_t>(x)] == x ? x : root[static_cast<size_t>(x)] = find(root[static_cast<size_t>(x)]);
  };
  std::vector<int> part(static_cast<size_t>(g.n));
  for (int u = 0; u < g.n; ++u) {
    const auto& here = at[static_cast<size_t>(u)];
    if (here.size() < 2) continue;
    std::fill(part.begin(), part.end(), -1);
    for (const auto& [s, k0] : here) {
      if (part[static_cast<size_t>(s)] >= 0) continue;
      std::vector<int> todo{s};
      part[static_cast<size_t>(s)] = s;
      while (!todo.empty()) {
        const int v = todo.back();
        todo.pop_back();
        for (auto [w, k] : at[static_cast<size_t>(v)]) {
          if (w != u && part[static_cast<size_t>(w)] < 0) part[static_cast<size_t>(w)] = s, todo.push_back(w);
        }
      }
    }
    for (size_t p = 0; p < here.size(); ++p) {
      for (size_t q = p + 1; q < here.size(); ++q) {
        if (part[static_cast<size_t>(here[p].first)] == part[static_cast<size_t>(here[q].first)]) {
          root[static_cast<size_t>(find(here[p].second))] = find(here[q].second);
        }
      }
    }
  }
  std::map<int, std::set<int>> sets;
  for (size_t k = 0; k < e.size(); ++k) {
    std::set<int>& s = sets[find(static_cast<int>(k))];
    s.insert(e[k].first);
    s.insert(e[k].second);
  }
  std::vector<std::vector<int>> out;
  for (const auto& [r, s] : sets) out.emplace_back(s.begin(), s.end());
  std::sort(out.begin(), out.end());
  return out;
}

Graph induced(const Graph& g, const std::vector<int>& vertices) {
  std::vector<int> place(static_cast<size_t>(g.n), -1);
  for (size_t i = 0; i < vertices.size(); ++i) place[static_cast<size_t>(vertices[i])] = static_cast<int>(i);
  Graph h;
  h.n = static_cast<int>(vertices.size());
  for (auto [a, b] : g.edges) {
    if (place[static_cast<size_t>(a)] >= 0 && place[static_cast<size_t>(b)] >= 0) {
      h.add(place[static_cast<size_t>(a)], place[static_cast<size_t>(b)]);
    }
  }
  return h;
}

// The largest chromatic number of a block (a lower bound: the block is part of the graph; that it is the chromatic number
// is what the tests check of a coloring with as many colors).
int chromatic_by_blocks(const Graph& g) {
  int most = g.n > 0 ? 1 : 0;
  for (const std::vector<int>& b : blocks_of(g)) most = std::max(most, chromatic_by_backtracking(induced(g, b)));
  return most;
}

// The largest clique, by every subset (n <= 16).
int largest_clique(const Graph& g) {
  const std::vector<uint32_t> nb = bits(g);
  int most = g.n > 0 ? 1 : 0;
  for (uint32_t s = 1; s < uint32_t{1} << g.n; ++s) {
    bool clique = true;
    for (uint32_t t = s; t && clique; t &= t - 1) {
      const int v = std::countr_zero(t);
      clique = (s & ~(nb[static_cast<size_t>(v)] | uint32_t{1} << v)) == 0;
    }
    if (clique) most = std::max(most, std::popcount(s));
  }
  return most;
}

int distinct(const std::vector<Index>& color) {
  return static_cast<int>(std::set<Index>(color.begin(), color.end()).size());
}

bool proper(const Graph& g, const std::vector<Index>& color, int k) {
  if (color.size() != static_cast<size_t>(g.n)) return false;
  for (const Index c : color) {
    if (c < 0 || c >= k) return false;
  }
  return std::all_of(g.edges.begin(), g.edges.end(), [&](auto e) {
    return color[static_cast<size_t>(e.first)] != color[static_cast<size_t>(e.second)];
  });
}

// ---- graphs -------------------------------------------------------------------------------------------------------

Graph cycle(int m) {
  Graph g;
  g.n = m;
  for (int i = 0; i < m; ++i) g.add(i, (i + 1) % m);
  return g;
}

Graph complete(int m) {
  Graph g;
  g.n = m;
  for (int i = 0; i < m; ++i) {
    for (int j = i + 1; j < m; ++j) g.add(i, j);
  }
  return g;
}

Graph wheel(int m) {  // a hub and a cycle of m: 3 colors for m even, 4 for m odd
  Graph g = cycle(m);
  ++g.n;
  for (int i = 0; i < m; ++i) g.add(m, i);
  return g;
}

Graph mycielski(const Graph& g) {  // no larger clique (for a graph with an edge), one color more
  Graph h;
  h.n = 2 * g.n + 1;
  for (auto [a, b] : g.edges) h.add(a, b), h.add(a, g.n + b), h.add(g.n + a, b);
  for (int i = 0; i < g.n; ++i) h.add(g.n + i, 2 * g.n);
  return h;
}

Graph groetzsch() { return mycielski(cycle(5)); }  // 11 vertices, no triangle, 4 colors

Graph random_graph(Rng& rng, int n, int percent) {
  Graph g;
  g.n = n;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (draw(rng, 1, 100) <= percent) g.add(i, j);
    }
  }
  return g;
}

// A cycle of m with chords: two-connected.
Graph ring(Rng& rng, int m, int percent) {
  Graph g = cycle(m);
  for (int i = 0; i < m; ++i) {
    for (int j = i + 2; j < m; ++j) {
      if ((i > 0 || j < m - 1) && draw(rng, 1, 100) <= percent) g.add(i, j);
    }
  }
  return g;
}

// One of the blocks of the trees below, of at most 12 vertices.
Graph some_block(Rng& rng) {
  switch (draw(rng, 0, 8)) {
    case 0: return complete(2);
    case 1: return cycle(draw(rng, 3, 9));
    case 2: return complete(draw(rng, 3, 6));
    case 3: return wheel(draw(rng, 3, 8));
    case 4: return groetzsch();
    case 5: return ring(rng, draw(rng, 4, 12), 25);
    case 6: return ring(rng, draw(rng, 6, 12), 70);
    case 7: return mycielski(complete(3));  // 7 vertices, 4 colors
    default: return complete(2);
  }
}

// A graph whose vertices have 2 or 3 edges each (all 3 if cubic), at random: the ends of the edges paired at random,
// drawn again until no edge is a loop or (unless multi) twice.
Graph random_subcubic(Rng& rng, int n, bool cubic, bool multi = false) {
  for (;;) {
    std::vector<int> ends;
    for (int v = 0; v < n; ++v) ends.insert(ends.end(), static_cast<size_t>(cubic ? 3 : draw(rng, 2, 3)), v);
    if (ends.size() % 2) continue;
    shuffle(rng, ends);
    Graph g;
    g.n = n;
    std::set<std::pair<int, int>> seen;
    bool ok = true;
    for (size_t i = 0; i < ends.size() && ok; i += 2) {
      const int a = std::min(ends[i], ends[i + 1]), b = std::max(ends[i], ends[i + 1]);
      ok = a != b && (seen.emplace(a, b).second || multi);
      g.add(a, b);
    }
    if (ok) return g;
  }
}

// The conflicts of the edges of a graph as objects: two edges with an end in common.
Graph line_graph(const Graph& g) {
  Graph h;
  h.n = static_cast<int>(g.edges.size());
  for (int i = 0; i < h.n; ++i) {
    for (int j = i + 1; j < h.n; ++j) {
      const auto [a, b] = g.edges[static_cast<size_t>(i)];
      const auto [c, e] = g.edges[static_cast<size_t>(j)];
      if (a == c || a == e || b == c || b == e) h.add(i, j);
    }
  }
  return h;
}

// Block b of a graph of blocks.
using Maker = std::function<Graph(Rng&, int b, int blocks)>;
Graph any_block(Rng& rng, int, int) { return some_block(rng); }

// Blocks, each hung by its vertex 0 at a vertex of the graph so far (in a chain: the last one; else at random), or apart (a
// new part) one time in apart; then vertices without edges; then every vertex numbered at random.
Graph block_tree(Rng& rng, int blocks, int apart, int lonely, bool chain, const Maker& block) {
  Graph g;
  for (int b = 0; b < blocks; ++b) {
    const Graph h = block(rng, b, blocks);
    if (g.n == 0 || (!chain && draw(rng, 1, apart) == 1)) {
      g.put(h);
      continue;
    }
    const int at = chain ? g.n - 1 : draw(rng, 0, g.n - 1);
    const int first = g.n - 1;
    g.n += h.n - 1;
    for (auto [a, c] : h.edges) g.add(a == 0 ? at : first + a, c == 0 ? at : first + c);
  }
  g.n += lonely;
  std::vector<int> name(static_cast<size_t>(g.n));
  std::iota(name.begin(), name.end(), 0);
  shuffle(rng, name);
  for (auto& [a, c] : g.edges) a = name[static_cast<size_t>(a)], c = name[static_cast<size_t>(c)];
  shuffle(rng, g.edges);
  return g;
}

ColorInstance instance(const Graph& g, int clique = -1, Index colors = ColorInstance::kMaxColors) {
  const ColorInstance in = block_color_graph(g.n, g.pairs(), colors, clique < 0 ? (g.edges.empty() ? 1 : 2) : clique);
  REQUIRE(in.objects == g.n);
  return in;
}

ColorBlocks split(const ColorInstance& in) {
  ColorBlocks b;
  const char* reason = "";
  long long looked = 0;
  REQUIRE(block_color_split(in, &b, &reason, &looked));
  return b;
}

BlockColorResult search(const Graph& g, const BlockColorOptions& o = {}, int clique = -1) {
  const ColorInstance in = instance(g, clique);
  return block_color_search(in, split(in), o);
}

// The search's answer, checked: every block colored, a proper coloring with its own number of colors, which is chi.
bool right(const Graph& g, const BlockColorResult& r, int chi) {
  return r.end == BlockColorEnd::Complete && r.colors == chi && proper(g, r.color, chi) && distinct(r.color) == chi;
}

}  // namespace

// ---- the search ---------------------------------------------------------------------------------------------------

TEST(block_color_against_every_subset) {
  Rng rng(1);
  long long calls = 0;
  int graphs = 0, raised = 0;
  for (int n = 1; n <= 13; ++n) {
    const int count = milp_test::sanitized_count(n <= 8 ? 60 : 25, 5);
    for (int i = 0; i < count; ++i) {
      const Graph g = random_graph(rng, n, draw(rng, 5, 95));
      const int chi = chromatic(g);
      CHECK_EQ(chromatic_by_backtracking(g), chi);
      if (n <= 6) CHECK_EQ(chromatic_by_assignments(g), chi);
      // From the least lower bound, or from the largest clique: the search raises it.
      const BlockColorResult r = search(g, {}, i % 2 ? largest_clique(g) : -1);
      CHECK(right(g, r, chi));
      calls += r.calls;
      raised += static_cast<int>(r.raised);
      ++graphs;
    }
  }
  std::printf("  %d graphs, %lld calls, the bound raised %d times\n", graphs, calls, raised);
  CHECK(raised > graphs / 4);
}

// The blocks against another rule, in an order in which each shares at most one vertex with those before it; and the
// colors against the largest chromatic number of a block.
TEST(block_color_block_trees) {
  Rng rng(2);
  struct Family {
    const char* what;
    int count, blocks, apart, lonely;
    bool chain;
    Maker block;
  };
  const std::vector<Family> families{
      {"mixed blocks", 120, 12, 6, 0, false, any_block},
      {"mixed blocks, isolated parts and vertices", 60, 20, 3, 5, false, any_block},
      {"a chain of 300 bridges to a cycle of 5", 4, 301, 1, 0, true,
       [](Rng&, int b, int all) { return b == all - 1 ? cycle(5) : complete(2); }},
      {"a tree of bridges with one hard block", 20, 200, 1000000, 0, false,
       [](Rng&, int b, int all) { return b == all / 2 ? groetzsch() : complete(2); }},
      {"odd cycles", 30, 15, 4, 2, false, [](Rng& r, int, int) { return cycle(2 * draw(r, 1, 6) + 1); }},
      {"K5 among easy blocks", 30, 30, 1000, 0, false,
       [](Rng& r, int b, int) { return b == 15 ? complete(5) : cycle(draw(r, 3, 8)); }},
      {"dense single blocks", 30, 1, 1, 0, false, [](Rng& r, int, int) { return ring(r, draw(r, 8, 14), 85); }},
      {"many easy blocks before a hard one", 10, 400, 1000000, 0, false,
       [](Rng& r, int b, int all) { return b == all - 1 ? groetzsch() : cycle(4 + 2 * draw(r, 0, 3)); }},
  };
  for (const Family& f : families) {
    int blocks = 0, most = 0;
    long long hardest = 0;
    for (int i = 0; i < milp_test::sanitized_count(f.count, 4); ++i) {
      const Graph g = block_tree(rng, f.blocks, f.apart, f.lonely, f.chain, f.block);
      const ColorInstance in = instance(g);
      const ColorBlocks b = split(in);
      // The same blocks as the other rule's, in an order of the proof.
      std::vector<std::vector<int>> mine;
      std::vector<uint8_t> seen(static_cast<size_t>(g.n), 0);
      for (Index k = 0; k < b.count(); ++k) {
        std::vector<int> s(b.members.begin() + b.start[static_cast<size_t>(k)],
                           b.members.begin() + b.start[static_cast<size_t>(k) + 1]);
        CHECK(std::is_sorted(s.begin(), s.end()));
        CHECK(std::count_if(s.begin(), s.end(), [&](int v) { return seen[static_cast<size_t>(v)] != 0; }) <= 1);
        for (const int v : s) seen[static_cast<size_t>(v)] = 1;
        mine.push_back(std::move(s));
      }
      std::sort(mine.begin(), mine.end());
      const std::vector<std::vector<int>> theirs = blocks_of(g);
      CHECK(mine == theirs);
      Index largest = 0;
      for (const auto& s : theirs) largest = std::max<Index>(largest, static_cast<Index>(s.size()));
      CHECK_EQ(b.largest, largest);
      const int chi = chromatic_by_blocks(g);
      const BlockColorResult r = block_color_search(in, b, {});
      CHECK(right(g, r, chi));
      blocks += static_cast<int>(b.count());
      most = std::max(most, chi);
      hardest = std::max(hardest, r.most);
    }
    std::printf("  %s: %d blocks, up to %d colors, the most calls of a test %lld\n", f.what, blocks, most, hardest);
  }
}

// The same graphs searched as one block: the same answers. Equal caps on the calls of a test end the search of the one
// block at least as often.
TEST(block_color_one_block_and_blocks) {
  Rng rng(21);
  long long one_calls = 0, many_calls = 0;
  int graphs = 0, one_capped = 0, many_capped = 0;
  for (int i = 0; graphs < 150 && i < 100000; ++i) {
    const Graph g = block_tree(rng, draw(rng, 2, 6), 1000, 0, false, any_block);
    if (g.n > ColorBlocks::kMaxBlock) continue;
    ++graphs;
    const ColorInstance in = instance(g);
    ColorBlocks one;
    std::vector<uint8_t> has(static_cast<size_t>(g.n), 0);
    for (auto [a, b] : g.edges) has[static_cast<size_t>(a)] = has[static_cast<size_t>(b)] = 1;
    for (int v = 0; v < g.n; ++v) {
      if (has[static_cast<size_t>(v)]) one.members.push_back(v);
    }
    one.start.push_back(static_cast<Index>(one.members.size()));
    one.largest = static_cast<Index>(one.members.size());
    const int chi = chromatic_by_blocks(g);
    for (const long long cap : {kBlockColorTestCalls, 200LL}) {
      BlockColorOptions o;
      o.test_calls = cap;
      const BlockColorResult a = block_color_search(in, one, o), b = block_color_search(in, split(in), o);
      for (const BlockColorResult* r : {&a, &b}) {
        CHECK(right(g, *r, chi) || (r->end == BlockColorEnd::Calls && r->color.empty()));
      }
      if (cap != kBlockColorTestCalls) continue;
      one_calls += a.calls, many_calls += b.calls;
      one_capped += a.end == BlockColorEnd::Calls, many_capped += b.end == BlockColorEnd::Calls;
    }
  }
  std::printf("  %d graphs: as one block %lld calls, %d capped; by blocks %lld calls, %d capped\n", graphs, one_calls,
              one_capped, many_calls, many_capped);
  CHECK(graphs == 150 && many_capped <= one_capped);
}

// A block of 33 vertices is refused, one of 32 is not; so is a graph with such a block among others.
TEST(block_color_blocks_of_33) {
  for (const int m : {31, 32, 33, 40}) {
    for (const bool alone : {true, false}) {
      Graph g = cycle(m);
      if (!alone) {
        const int first = g.put(complete(4));
        g.add(first, 0);
      }
      const ColorInstance in = instance(g);
      ColorBlocks b;
      const char* reason = "";
      long long looked = 0;
      const bool ok = block_color_split(in, &b, &reason, &looked);
      CHECK_EQ(ok, m <= 32);
      CHECK(looked > 0);
      if (!ok) {
        CHECK_EQ(std::string(reason), std::string("a block of more than 32 objects"));
        continue;
      }
      CHECK_EQ(b.largest, m);
      CHECK(right(g, block_color_search(in, b, {}), alone ? 2 + m % 2 : 4));
    }
  }
}

// More colors needed than the model has: nothing concluded.
TEST(block_color_palette) {
  Rng rng(3);
  for (int i = 0; i < 40; ++i) {
    const Graph g = block_tree(rng, 6, 4, 0, false, any_block);
    const int chi = chromatic_by_blocks(g);
    for (Index colors = std::max(1, chi - 2); colors <= chi + 1; ++colors) {
      const ColorInstance in = instance(g, -1, colors);
      const BlockColorResult r = block_color_search(in, split(in), {});
      if (colors < chi) CHECK(r.end == BlockColorEnd::Palette && r.color.empty());
      else CHECK(right(g, r, chi));
    }
  }
}

// The control of the tests above: each step of the proof left out must give a wrong answer that they see, on graphs where
// the step matters: 1 (the colors used so far tried) on the conflicts of graphs whose vertices have 2 or 3 edges; 3 (a
// cap is no proof) with the cap just above the size of the largest block, on those of cubic graphs; 4 (the colors of a
// block exchanged at the object it shares) on trees of blocks. The witness, an optimal coloring from the oracle, is named
// lost wherever 1 or 3 gives too many colors, and never when the proof is whole.
TEST(block_color_broken_proofs_are_seen) {
  for (const int broken : {0, 1, 3, 4}) {
    Rng rng(4);
    int wrong = 0, lost = 0;
    const int count = 300;
    for (int i = 0; i < count; ++i) {
      const int family = broken == 0 ? i % 3 : broken == 1 ? 0 : broken == 3 ? 1 : 2;
      const Graph g = family == 0   ? line_graph(random_subcubic(rng, draw(rng, 6, 16), false))
                      : family == 1 ? line_graph(random_subcubic(rng, 2 * draw(rng, 4, 8), true))
                                    : block_tree(rng, 5, 1000, 0, false, any_block);
      std::vector<int> best;
      const int chi = family == 2 ? chromatic_by_blocks(g) : chromatic_by_backtracking(g, &best);
      const ColorInstance in = instance(g);
      const ColorBlocks b = split(in);
      BlockColorOptions o;
      o.broken = broken;
      if (family == 1) o.test_calls = b.largest + 1;
      o.witness.assign(best.begin(), best.end());
      const BlockColorResult r = block_color_search(in, b, o);
      const bool ok = right(g, r, chi) || (broken == 0 && family == 1 && r.end == BlockColorEnd::Calls);
      wrong += !ok;
      lost += r.lost != nullptr;
      if (broken == 0) CHECK(ok && !r.lost);
      if (broken == 1 || broken == 3) CHECK(ok || r.lost);
    }
    std::printf("  proof step %d left out: %d of %d wrong, %d witnesses lost\n", broken, wrong, count, lost);
    CHECK_EQ(wrong > 0, broken != 0);
    if (broken != 0) CHECK(wrong >= count / 50);
  }
}

// The caps at every place: below what the search needs nothing is concluded, from there on the answer.
TEST(block_color_caps_at_every_place) {
  Rng rng(5);
  for (int i = 0; i < 6; ++i) {
    const Graph g = block_tree(rng, 8, 1000, 0, false,
                               [](Rng& r, int, int) { return draw(r, 0, 1) ? groetzsch() : ring(r, 9, 40); });
    const int chi = chromatic_by_blocks(g);
    const BlockColorResult whole = search(g);
    CHECK(right(g, whole, chi));
    for (long long cap = 1; cap <= whole.most + 1; ++cap) {
      BlockColorOptions o;
      o.test_calls = cap;
      const BlockColorResult r = search(g, o);
      if (cap < whole.most) CHECK(r.end == BlockColorEnd::Calls && r.color.empty() && !r.lost);
      else CHECK(right(g, r, chi) && r.calls == whole.calls);
    }
    for (long long cap = 1; cap <= whole.calls + 1; ++cap) {
      BlockColorOptions o;
      o.calls = cap;
      const BlockColorResult r = search(g, o);
      CHECK(r.calls <= cap);
      if (cap < whole.calls) CHECK(r.end == BlockColorEnd::Calls && r.color.empty());
      else CHECK(right(g, r, chi) && r.calls == whole.calls);
    }
  }
}

// A stop at each place where it is asked for.
TEST(block_color_stops_at_every_place) {
  Rng rng(6);
  const Graph g = block_tree(rng, 2000, 1000, 0, false, [](Rng&, int, int) { return groetzsch(); });
  int asked = 0;
  BlockColorOptions o;
  o.stop = [&] { return ++asked < 0; };
  const BlockColorResult whole = search(g, o);
  const int places = asked;
  CHECK(right(g, whole, 4));
  CHECK_EQ(places, 1 + static_cast<int>(whole.calls / BlockColorOptions::kPoll));
  CHECK(whole.calls > 4 * BlockColorOptions::kPoll);
  for (int k = 1; k <= places; ++k) {
    asked = 0;
    o.stop = [&] { return ++asked == k; };
    const BlockColorResult r = search(g, o);
    CHECK(r.end == BlockColorEnd::Stopped && asked == k && r.color.empty());
  }
  std::printf("  %d places to stop in %lld calls\n", places, whole.calls);
}

TEST(block_color_work_is_counted) {
  Rng rng(7);
  const Graph g = block_tree(rng, 100, 1000, 0, false, any_block);
  const ColorInstance in = instance(g);
  const ColorBlocks b = split(in);
  const long long before = work::now();
  const BlockColorResult r = block_color_search(in, b, {});
  const long long used = work::now() - before;
  CHECK(used >= 2 * r.calls);
  const long long again = work::now();
  block_color_search(in, b, {});
  CHECK_EQ(work::now() - again, used);
}

// ---- models -------------------------------------------------------------------------------------------------------

namespace {

// A coloring of the edges of a graph whose vertices have 2 or 3 edges, as a model: an object for each edge, a group for
// each vertex (its edges), in each of K colors.
struct Draft {
  struct Col {
    double cost = 0.0, lb = 0.0, ub = 1.0;
    VarType type = VarType::Binary;
  };
  struct Row {
    double lb = 0.0, ub = 0.0;
    std::vector<std::pair<int, double>> a;  // column, value
  };
  int objects = 0, colors = 0, groups = 0;  // groups: of each color
  std::vector<Col> cols;  // the K activations, then object i's choices at K + i K + c
  std::vector<Row> rows;  // the equations of the objects, then color c's groups at objects + c groups + v
  int choice(int i, int c) const { return colors + i * colors + c; }
  Row& group(int c, int v) { return rows[static_cast<size_t>(objects + c * groups + v)]; }
  long long points() const {
    long long p = 1;
    for (int i = 0; i < objects && p <= 100000000; ++i) p *= colors;
    return p;
  }
};

Draft draft(const Graph& g, int colors) {
  Draft d;
  d.objects = static_cast<int>(g.edges.size());
  d.colors = colors;
  d.groups = g.n;
  for (int c = 0; c < colors; ++c) d.cols.push_back({1.0, 0.0, 1.0, VarType::Binary});
  d.cols.resize(static_cast<size_t>(colors + d.objects * colors));
  for (int i = 0; i < d.objects; ++i) {
    d.rows.push_back({1.0, 1.0, {}});
    for (int c = 0; c < colors; ++c) d.rows.back().a.push_back({d.choice(i, c), 1.0});
  }
  for (int c = 0; c < colors; ++c) {
    for (int v = 0; v < g.n; ++v) {
      d.rows.push_back({-kInf, 0.0, {}});
      for (int i = 0; i < d.objects; ++i) {
        const auto [a, b] = g.edges[static_cast<size_t>(i)];
        if (a == v || b == v) d.rows.back().a.push_back({d.choice(i, c), 1.0});
      }
      d.rows.back().a.push_back({c, -1.0});
    }
  }
  return d;
}

// The model: as written, or with the rows, the columns and the entries of each row in a random order (so the objects and
// the colors in another order too), and random names that end in the draft's number.
Model build(const Draft& d, Rng* rng = nullptr) {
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
    Draft::Row r = d.rows[static_cast<size_t>(i)];
    if (rng) shuffle(*rng, r.a);
    const Index row = b.add_row((rng ? "c" + std::to_string((*rng)()) + "_" : "r") + std::to_string(i), r.lb, r.ub);
    for (const auto& [j, v] : r.a) b.add_coef(row, at[static_cast<size_t>(j)], v);
  }
  return b.build();
}

// The draft's number of a column of a model built from it with random names.
int draft_col(const Model& m, Index j) {
  const std::string& name = m.col_names[static_cast<size_t>(j)];
  return std::stoi(name.substr(name.rfind('_') + 1));
}

// The optimum of a draft whose equations and columns are as built, whatever its groups: every assignment of a color to each
// object, and every choice of the activations, held against every row as written (kInf: no point). Small drafts only.
double best_of_points(const Draft& d) {
  const long long count = d.points();
  REQUIRE(count <= 20000);
  double best = kInf;
  std::vector<double> x(d.cols.size(), 0.0);
  for (long long a = 0; a < count; ++a) {
    std::fill(x.begin(), x.end(), 0.0);
    long long r = a;
    for (int i = 0; i < d.objects; ++i) {
      x[static_cast<size_t>(d.choice(i, static_cast<int>(r % d.colors)))] = 1.0;
      r /= d.colors;
    }
    for (uint32_t y = 0; y < uint32_t{1} << d.colors; ++y) {
      double cost = 0.0;
      for (int c = 0; c < d.colors; ++c) {
        x[static_cast<size_t>(c)] = y >> c & 1;
        cost += d.cols[static_cast<size_t>(c)].cost * x[static_cast<size_t>(c)];
      }
      if (cost >= best) continue;
      const bool holds = std::all_of(d.rows.begin(), d.rows.end(), [&](const Draft::Row& row) {
        double sum = 0.0;
        for (const auto& [j, v] : row.a) sum += v * x[static_cast<size_t>(j)];
        return sum >= row.lb && sum <= row.ub;
      });
      if (holds) best = cost;
    }
  }
  return best;
}

// Graphs whose vertices have 2 or 3 edges, no edge twice. Ears: a cycle, then paths between two vertices of 2 edges.
Graph ears(Rng& rng, int count, int longest) {
  Graph g = cycle(draw(rng, 3, 6));
  std::vector<int> degree(static_cast<size_t>(g.n), 2);
  for (int e = 0; e < count; ++e) {
    std::vector<int> two;
    for (int v = 0; v < g.n; ++v) {
      if (degree[static_cast<size_t>(v)] == 2) two.push_back(v);
    }
    if (two.size() < 2) break;
    shuffle(rng, two);
    const int a = two[0], b = two[1];
    int length = draw(rng, 1, longest);
    if (length == 1 && std::any_of(g.edges.begin(), g.edges.end(), [&](auto x) {
          return (x.first == a && x.second == b) || (x.first == b && x.second == a);
        })) {
      length = 2;
    }
    int last = a;
    for (int k = 1; k < length; ++k) {
      g.add(last, g.n);
      degree.push_back(2);
      last = g.n++;
    }
    g.add(last, b);
    ++degree[static_cast<size_t>(a)], ++degree[static_cast<size_t>(b)];
  }
  return g;
}

// Parts joined by edges between vertices of 2 edges (bridges of the graph; their objects are the ones that the blocks of
// the conflicts share).
Graph joined(Rng& rng, const std::vector<Graph>& parts) {
  Graph g;
  std::vector<int> degree;
  for (const Graph& p : parts) {
    const int first = g.put(p);
    degree.resize(static_cast<size_t>(g.n), 0);
    for (auto [a, b] : p.edges) ++degree[static_cast<size_t>(first + a)], ++degree[static_cast<size_t>(first + b)];
    if (first == 0) continue;
    std::vector<int> before, now;
    for (int v = 0; v < g.n; ++v) {
      if (degree[static_cast<size_t>(v)] == 2) (v < first ? before : now).push_back(v);
    }
    if (before.empty() || now.empty()) continue;
    const int a = before[static_cast<size_t>(draw(rng, 0, static_cast<int>(before.size()) - 1))];
    const int b = now[static_cast<size_t>(draw(rng, 0, static_cast<int>(now.size()) - 1))];
    g.add(a, b);
    ++degree[static_cast<size_t>(a)], ++degree[static_cast<size_t>(b)];
  }
  return g;
}

Graph petersen() {  // 4 colors for its 15 edges
  Graph g;
  g.n = 10;
  for (int i = 0; i < 5; ++i) g.add(i, (i + 1) % 5), g.add(i, i + 5), g.add(5 + i, 5 + (i + 2) % 5);
  return g;
}

Graph k4_subdivided() {  // 7 edges on 5 vertices, a matching at most 2 of them: 4 colors
  Graph g = complete(4);
  g.edges[0] = {0, 4};
  g.add(4, 1);
  g.n = 5;
  return g;
}

// Small edge colorings, at most 15 edges: cycles, ears, and some known ones.
Graph some_edges(Rng& rng) {
  switch (draw(rng, 0, 6)) {
    case 0: return cycle(draw(rng, 3, 8));
    case 1: return complete(4);
    case 2: return k4_subdivided();
    case 3: return petersen();
    default: return ears(rng, draw(rng, 1, 3), 3);
  }
}

// Parts of a chain: with the edges that join them at most 16 objects in a block of the conflicts.
Graph chain_part(Rng& rng) {
  switch (draw(rng, 0, 4)) {
    case 0: return cycle(draw(rng, 3, 8));
    case 1: return k4_subdivided();
    case 2: return complete(4);
    default: return ears(rng, draw(rng, 1, 2), 2);
  }
}

Graph chain(Rng& rng, int parts, const std::function<Graph(Rng&)>& part) {
  std::vector<Graph> p;
  for (int i = 0; i < parts; ++i) p.push_back(part(rng));
  return joined(rng, p);
}

int max_degree(const Graph& g) {
  std::vector<int> degree(static_cast<size_t>(g.n), 0);
  for (auto [a, b] : g.edges) ++degree[static_cast<size_t>(a)], ++degree[static_cast<size_t>(b)];
  return g.n ? *std::max_element(degree.begin(), degree.end()) : 0;
}

// The chromatic index (by the blocks of the conflicts), or kInf where more colors are needed than the model has.
double optimum(const Graph& g, int colors) {
  const int chi = chromatic_by_blocks(line_graph(g));
  return chi <= colors ? chi : kInf;
}

ColorInstance read(const Model& m, int broken = 0) {
  ColorInstance in;
  const char* reason = "";
  long long looked = 0, scratch = 0;
  REQUIRE(block_color_read(m, &in, &reason, &looked, &scratch, 1LL << 40, broken));
  return in;
}

// The reason why it is not read; empty if it is.
std::string refused(const Model& m, long long* looked = nullptr, long long budget = 1LL << 40) {
  ColorInstance in;
  const char* reason = "";
  long long seen = -1, scratch = 0;
  const bool ok = block_color_read(m, &in, &reason, &seen, &scratch, budget);
  if (looked) *looked = seen;
  CHECK_EQ(ok, *reason == '\0');
  return reason;
}

// The instance's graph, its objects numbered as the instance numbers them, or by number.
Graph graph_of(const ColorInstance& in, const std::vector<int>& number = {}) {
  Graph g;
  g.n = static_cast<int>(in.objects);
  const auto at = [&](Index i) { return number.empty() ? static_cast<int>(i) : number[static_cast<size_t>(i)]; };
  for (Index i = 0; i < in.objects; ++i) {
    for (Index e = in.start[static_cast<size_t>(i)]; e < in.start[static_cast<size_t>(i) + 1]; ++e) {
      const Index w = in.adj[static_cast<size_t>(e)];
      if (w > i) g.add(std::min(at(i), at(w)), std::max(at(i), at(w)));
    }
  }
  std::sort(g.edges.begin(), g.edges.end());
  return g;
}

// Exchanges two objects of two groups of one color: every count stays. False where they cannot be exchanged.
bool exchange_members(Rng& rng, Draft& d) {
  const int c = draw(rng, 0, d.colors - 1), u = draw(rng, 0, d.groups - 1), v = draw(rng, 0, d.groups - 1);
  if (u == v) return false;
  auto& r = d.group(c, u).a;
  auto& s = d.group(c, v).a;
  auto& z = r[static_cast<size_t>(draw(rng, 0, static_cast<int>(r.size()) - 2))];  // the activation is last
  auto& w = s[static_cast<size_t>(draw(rng, 0, static_cast<int>(s.size()) - 2))];
  const auto has = [](const std::vector<std::pair<int, double>>& row, int j) {
    return std::any_of(row.begin(), row.end(), [j](const auto& e) { return e.first == j; });
  };
  if (has(r, w.first) || has(s, z.first)) return false;
  std::swap(z, w);
  return true;
}

// Whether every color has the same groups (as sets of objects) as color 0, in any order.
bool same_groups(const Draft& d) {
  const auto sets = [&](int c) {
    std::vector<std::vector<int>> all;
    for (int v = 0; v < d.groups; ++v) {
      std::vector<int> s;
      for (const auto& [j, x] : d.rows[static_cast<size_t>(d.objects + c * d.groups + v)].a) {
        if (j >= d.colors) s.push_back((j - d.colors) / d.colors);
      }
      std::sort(s.begin(), s.end());
      all.push_back(s);
    }
    std::sort(all.begin(), all.end());
    return all;
  };
  for (int c = 1; c < d.colors; ++c) {
    if (sets(c) != sets(0)) return false;
  }
  return true;
}

}  // namespace

// ---- what is read -------------------------------------------------------------------------------------------------

// The graph of the conflicts, in any order of the rows, columns, entries, objects and colors; and the theorem: the optimum
// of the model is the chromatic number of that graph (no point where K is less).
TEST(block_color_reads_the_conflicts) {
  Rng rng(8);
  int checked = 0, infeasible = 0;
  for (int i = 0; i < 300; ++i) {
    const Graph g = some_edges(rng);
    const int colors = draw(rng, 2, 5);
    const Draft d = draft(g, colors);
    const ColorInstance in = read(build(d));
    const Graph h = line_graph(g);
    CHECK(in.objects == h.n && in.colors == colors && in.cols == static_cast<Index>(d.cols.size()));
    CHECK_EQ(in.clique, max_degree(g));
    CHECK(graph_of(in).edges == h.edges);
    // Shuffled: the same graph, the objects and colors found again by the names of their columns.
    const Model shuffled = build(d, &rng);
    const ColorInstance other = read(shuffled);
    std::vector<int> object(static_cast<size_t>(other.objects), -1), color(static_cast<size_t>(colors), -1);
    for (Index c = 0; c < colors; ++c) {
      color[static_cast<size_t>(c)] = draft_col(shuffled, other.activation[static_cast<size_t>(c)]);
    }
    bool consistent = true;
    for (Index k = 0; k < other.objects; ++k) {
      for (Index c = 0; c < colors; ++c) {
        const int j = draft_col(shuffled, other.choice[static_cast<size_t>(k * colors + c)]) - colors;
        if (c == 0) object[static_cast<size_t>(k)] = j / colors;
        consistent = consistent && j / colors == object[static_cast<size_t>(k)] && j % colors == color[static_cast<size_t>(c)];
      }
    }
    CHECK(consistent);
    CHECK(graph_of(other, object).edges == h.edges);
    const int chi = chromatic_by_backtracking(h);
    if (d.points() <= 20000) {
      CHECK_EQ(best_of_points(d), chi <= colors ? chi : kInf);
      ++checked;
      infeasible += chi > colors;
    }
  }
  std::printf("  %d models checked against every point, %d of them without one\n", checked, infeasible);
  CHECK(checked > 50 && infeasible > 5);
}

// Exchanged members that keep every count: read where the groups of every color are still the same sets, and then with the
// same optimum.
TEST(block_color_exchanged_members) {
  Rng rng(9);
  int same = 0, other = 0, changed = 0, checked = 0;
  for (int i = 0; i < 400; ++i) {
    const Graph g = some_edges(rng);
    const Draft d = draft(g, draw(rng, 3, 4));
    Draft e = d;
    for (int k = 1 + i % 2 * draw(rng, 0, 6); k > 0; k -= exchange_members(rng, e)) {}
    const bool read_it = refused(build(e, &rng)).empty();
    CHECK_EQ(read_it, same_groups(e));
    ++(read_it ? same : other);
    if (e.points() > 20000) continue;
    const double best = best_of_points(e), before = best_of_points(d);
    if (read_it) CHECK_EQ(best, before);
    changed += best != before;
    ++checked;
  }
  std::printf("  %d models with the same groups, %d with others; %d checked, %d of them with another optimum\n", same,
              other, checked, changed);
  CHECK(other >= 200 && checked > 50);
}

// One thing changed anywhere: not read. Each change is tried on models in a random order, so at random places.
TEST(block_color_reads_nothing_else) {
  struct Change {
    const char* what;
    std::function<void(Rng&, Draft&)> apply;
  };
  const auto activation = [](Rng& r, Draft& d) -> Draft::Col& { return d.cols[static_cast<size_t>(draw(r, 0, d.colors - 1))]; };
  const auto choice = [](Rng& r, Draft& d) -> Draft::Col& {
    return d.cols[static_cast<size_t>(draw(r, d.colors, static_cast<int>(d.cols.size()) - 1))];
  };
  const auto equation = [](Rng& r, Draft& d) -> Draft::Row& { return d.rows[static_cast<size_t>(draw(r, 0, d.objects - 1))]; };
  const auto group = [](Rng& r, Draft& d) -> Draft::Row& {
    return d.rows[static_cast<size_t>(draw(r, d.objects, static_cast<int>(d.rows.size()) - 1))];
  };
  const auto entry = [](Rng& r, Draft::Row& row) -> double& {
    return row.a[static_cast<size_t>(draw(r, 0, static_cast<int>(row.a.size()) - 1))].second;
  };
  std::vector<Change> changes;
  for (const double v : {1.0 + 1e-12, 1.0 - 1e-12, 2.0, -1.0, 0.5}) {
    changes.push_back({"an entry of an equation", [=](Rng& r, Draft& d) { entry(r, equation(r, d)) = v; }});
    changes.push_back({"a choice's entry in a group", [=](Rng& r, Draft& d) { group(r, d).a[0].second *= v; }});
    changes.push_back({"an activation's entry", [=](Rng& r, Draft& d) { group(r, d).a.back().second *= v; }});
  }
  for (const double v : {1e-12, -1e-12, 1.0, -1.0}) {
    changes.push_back({"side 1", [=](Rng& r, Draft& d) {
                         Draft::Row& q = equation(r, d);
                         q.lb += v, q.ub += v;
                       }});
    changes.push_back({"side 0", [=](Rng& r, Draft& d) { group(r, d).ub += v; }});
  }
  changes.push_back({"an equation at most 1", [=](Rng& r, Draft& d) { equation(r, d).lb = -kInf; }});
  changes.push_back({"an equation at least 1", [=](Rng& r, Draft& d) { equation(r, d).ub = kInf; }});
  changes.push_back({"a group as an equation", [=](Rng& r, Draft& d) { group(r, d).lb = 0.0; }});
  changes.push_back({"a ranged group", [=](Rng& r, Draft& d) { group(r, d).lb = -1.0; }});
  changes.push_back({"a group the other way", [=](Rng& r, Draft& d) {
                       Draft::Row& q = group(r, d);
                       for (auto& e : q.a) e.second = -e.second;
                       q.lb = 0.0, q.ub = kInf;
                     }});
  for (const bool at_activation : {true, false}) {
    const auto col = [=](Rng& r, Draft& d) -> Draft::Col& { return at_activation ? activation(r, d) : choice(r, d); };
    changes.push_back({"pinned at 1", [=](Rng& r, Draft& d) { col(r, d).lb = 1.0; }});
    changes.push_back({"pinned at 0", [=](Rng& r, Draft& d) { col(r, d).ub = 0.0; }});
    for (const double v : {2.0, 1.0 + 1e-12, 1.0 - 1e-12, kInf}) {
      changes.push_back({"an upper bound", [=](Rng& r, Draft& d) {
                           Draft::Col& c = col(r, d);
                           c.type = VarType::Integer, c.ub = v;
                         }});
    }
    changes.push_back({"a lower bound", [=](Rng& r, Draft& d) {
                         Draft::Col& c = col(r, d);
                         c.type = VarType::Integer, c.lb = -1.0;
                       }});
    for (const VarType t : {VarType::Continuous, VarType::SemiContinuous, VarType::SemiInteger}) {
      changes.push_back({"a type", [=](Rng& r, Draft& d) { col(r, d).type = t; }});
    }
  }
  for (const double v : {2.0, 1.0 + 1e-12, 1.0 - 1e-12, 0.5, 0.0, -1.0}) {
    changes.push_back({"an activation's cost", [=](Rng& r, Draft& d) { activation(r, d).cost = v; }});
  }
  for (const double v : {1e-12, -1e-12, 1.0, -1.0, 0.5}) {
    changes.push_back({"a choice's cost", [=](Rng& r, Draft& d) { choice(r, d).cost = v; }});
  }
  changes.push_back({"an activation link less", [=](Rng& r, Draft& d) { group(r, d).a.pop_back(); }});
  changes.push_back({"an activation of another color", [=](Rng& r, Draft& d) {
                       int& j = group(r, d).a.back().first;
                       j = (j + 1) % d.colors;
                     }});
  changes.push_back({"a choice in a group of another color", [=](Rng& r, Draft& d) {
                       for (;;) {
                         Draft::Row& q = group(r, d);
                         int& j = q.a.front().first;
                         const int c = (j - d.colors) % d.colors;
                         const int moved = j - c + (c + 1) % d.colors;
                         if (std::none_of(q.a.begin(), q.a.end(), [&](const auto& e) { return e.first == moved; })) {
                           j = moved;
                           return;
                         }
                       }
                     }});
  changes.push_back({"a group of one", [=](Rng& r, Draft& d) {
                       Draft::Row& q = group(r, d);
                       q.a.erase(q.a.begin());
                       if (q.a.size() > 2) q.a.erase(q.a.begin());
                     }});
  changes.push_back({"a choice in a third group", [=](Rng& r, Draft& d) {
                       Draft::Row& q = group(r, d);
                       const int c = q.a.back().first;
                       for (int i = 0;; ++i) {
                         const int j = d.choice(i % d.objects, c);
                         if (std::none_of(q.a.begin(), q.a.end(), [&](const auto& e) { return e.first == j; })) {
                           q.a.insert(q.a.begin(), {j, 1.0});
                           return;
                         }
                       }
                     }});
  changes.push_back({"a group written twice in place of another", [=](Rng& r, Draft& d) {
                       Draft::Row& p = group(r, d);
                       const Draft::Row& q = group(r, d);
                       if (&p == &q) {
                         d.rows.erase(d.rows.begin() + (&p - d.rows.data()));
                         return;
                       }
                       p = q;
                     }});
  changes.push_back({"an equation twice in place of another", [](Rng& r, Draft& d) {
                       const int i = draw(r, 0, d.objects - 1);
                       d.rows[static_cast<size_t>(i)] = d.rows[static_cast<size_t>((i + 1) % d.objects)];
                     }});
  changes.push_back({"a group more", [=](Rng& r, Draft& d) { d.rows.push_back(group(r, d)); }});
  changes.push_back({"a side row more", [](Rng& r, Draft& d) {
                       d.rows.push_back({-kInf, 1.0, {{d.choice(draw(r, 0, d.objects - 1), 0), 1.0}, {d.choice(0, 1), 1.0}}});
                     }});
  changes.push_back({"a free row more", [](Rng&, Draft& d) { d.rows.push_back({-kInf, kInf, {{0, 1.0}}}); }});
  changes.push_back({"an empty row more", [](Rng&, Draft& d) { d.rows.push_back({0.0, 0.0, {}}); }});
  changes.push_back({"a row less", [](Rng& r, Draft& d) {
                       d.rows.erase(d.rows.begin() + draw(r, 0, static_cast<int>(d.rows.size()) - 1));
                     }});
  changes.push_back({"a column more", [](Rng&, Draft& d) { d.cols.emplace_back(); }});
  changes.push_back({"a column more for each color", [](Rng&, Draft& d) {
                       d.cols.resize(d.cols.size() + static_cast<size_t>(d.colors));
                     }});
  changes.push_back({"an entry more", [=](Rng& r, Draft& d) { equation(r, d).a.push_back({0, 1.0}); }});
  changes.push_back({"a choice less in its equation", [=](Rng& r, Draft& d) { equation(r, d).a.pop_back(); }});
  changes.push_back({"a choice in another equation", [](Rng& r, Draft& d) {
                       const int i = draw(r, 0, d.objects - 1);
                       Draft::Row& p = d.rows[static_cast<size_t>(i)];
                       Draft::Row& q = d.rows[static_cast<size_t>((i + 1) % d.objects)];
                       q.a.push_back(p.a.back());
                       p.a.pop_back();
                     }});
  changes.push_back({"an object with two choices of one color", [](Rng& r, Draft& d) {
                       // Exchanged between two equations: each group keeps its entries.
                       const int i = draw(r, 0, d.objects - 1), k = (i + 1) % d.objects;
                       for (auto& [j, v] : d.rows[static_cast<size_t>(i)].a) {
                         if (j == d.choice(i, 1)) j = d.choice(k, 0);
                       }
                       for (auto& [j, v] : d.rows[static_cast<size_t>(k)].a) {
                         if (j == d.choice(k, 0)) j = d.choice(i, 1);
                       }
                     }});
  changes.push_back({"the groups of one color less", [](Rng&, Draft& d) {
                       d.rows.resize(static_cast<size_t>(d.objects + (d.colors - 1) * d.groups));
                     }});
  int tried = 0;
  for (const int k : {2, 3, 4}) {
    Rng rng(10 + static_cast<unsigned>(k));
    for (const Change& c : changes) {
      for (int i = 0; i < 4; ++i) {
        Draft d = draft(ears(rng, draw(rng, 1, 3), 3), k);
        CHECK(refused(build(d, &rng)).empty());
        c.apply(rng, d);
        const bool no = !refused(build(d, i ? &rng : nullptr)).empty();
        if (!no) std::printf("  read with a change: %s (K = %d)\n", c.what, k);
        CHECK(no);
        ++tried;
      }
    }
  }
  std::printf("  %d changed models\n", tried);
}

// What is not in the rows and columns: the sense, a constant, other objectives, quadratic and logical parts, and entries
// that a reader of a file would have summed.
TEST(block_color_reads_linear_models_only) {
  Rng rng(11);
  const Model m = build(draft(k4_subdivided(), 4), &rng);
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

// The numbers of colors on both sides of those read, an empty model, and the memory: refused before any table is made.
TEST(block_color_sizes) {
  for (const int k : {1, 2, 32, 33}) {
    const Model m = build(draft(cycle(4), k));
    CHECK_EQ(refused(m).empty(), k >= 2 && k <= 32);
  }
  ModelBuilder b;
  long long looked = 0;
  CHECK(!refused(b.build(), &looked).empty() && looked == 0);
  const Model m = build(draft(petersen(), 4));
  ColorInstance in;
  const char* reason = "";
  long long scratch = 0;
  CHECK(block_color_read(m, &in, &reason, &looked, &scratch, 1LL << 40));
  CHECK(scratch > in.bytes() && scratch < 200 * m.A.nnz());
  CHECK(!block_color_read(m, &in, &reason, &looked, &scratch, scratch - 1));
  CHECK(reason == kBlockColorMemory && looked == m.num_rows() + m.num_cols());
}

// The point of a coloring and the coloring of a point.
TEST(block_color_points) {
  Rng rng(12);
  const Model m = build(draft(petersen(), 5), &rng);
  const ColorInstance in = read(m);
  const BlockColorResult r = block_color_search(in, split(in), {});
  CHECK(r.end == BlockColorEnd::Complete && r.colors == 4);
  const std::vector<double> x = block_color_point(in, r.color);
  CHECK_EQ(m.violation(x).max(), 0.0);
  CHECK_EQ(m.objective_value(x), 4.0);
  CHECK(block_color_colors(in, x) == r.color);
  std::vector<double> y = x;
  y[static_cast<size_t>(in.choice[0])] += 1e-7;
  CHECK(block_color_colors(in, y) == r.color);
  y[static_cast<size_t>(in.choice[0])] = 0.5;
  CHECK(block_color_colors(in, y).empty());
  y = x;
  for (Index c = 0; c < in.colors; ++c) y[static_cast<size_t>(in.choice[static_cast<size_t>(c)])] = 1.0;
  CHECK(block_color_colors(in, y).empty());
  CHECK(block_color_point(in, std::vector<Index>(static_cast<size_t>(in.objects), 5)).empty());
  CHECK(block_color_point(in, {}).empty());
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
  if (r.has_solution && (m.violation(r.x).max() > 1e-6 || r.objective < best - 1e-6 * (1.0 + best))) return false;
  if (is_finite(r.bound) && r.bound > best + 1e-9 * (1.0 + best)) return false;
  if (r.status != Status::Optimal) return true;
  return r.has_solution && r.objective - best <= std::max(p.mip_abs_gap, p.mip_rel_gap * best) + 1e-6 * (1.0 + best);
}

BlockColorCounts since(const BlockColorCounts& c) {
  const BlockColorCounts n = block_color_counts();
  return {n.looked - c.looked, n.tried - c.tried, n.proven - c.proven, n.capped - c.capped, n.stopped - c.stopped,
          n.refused - c.refused, n.large - c.large};
}

}  // namespace

TEST(block_color_solves_against_the_optimum) {
  Rng rng(13);
  const BlockColorCounts c0 = block_color_counts();
  const int count = milp_test::sanitized_count(40, 5);
  int proven = 0, infeasible = 0;
  for (int i = 0; i < count; ++i) {
    const Graph g = i % 4 == 3 ? chain(rng, draw(rng, 2, 4), chain_part) : some_edges(rng);
    const int chi = chromatic_by_blocks(line_graph(g));
    int k = chi + draw(rng, 0, 1);
    if (i % 5 == 4 && g.edges.size() <= 8) k = chi - 1;
    k = std::max(k, 2);
    const Model m = build(draft(g, k), &rng);
    const double best = chi <= k ? chi : kInf;
    const SolverParams p = quiet(1 + i % 3, i % 2 == 0);
    const BlockColorCounts before = block_color_counts();
    milp_test::ScopedEnv env("MILP_BLOCK_COLOR", "0");
    const SolveResult off = solve(m, p);
    CHECK(off.status == (best == kInf ? Status::Infeasible : Status::Optimal) && holds(m, off, best, p));
    CHECK_EQ(since(before).looked, 0);  // off: not even a look
    env.set("MILP_BLOCK_COLOR", "1");
    const SolveResult r = solve(m, p);
    CHECK(since(before).looked == 1 && since(before).tried == 1);
    if (best == kInf) {
      // More colors needed than the model has: nothing concluded, the ordinary solve proves that there is no point.
      CHECK(r.status == Status::Infeasible && since(before).refused == 1);
      ++infeasible;
      continue;
    }
    CHECK(since(before).proven == 1);
    CHECK(r.status == Status::Optimal && r.has_solution && !r.gap_open);
    CHECK_EQ(r.stats.nodes, 0);
    CHECK_EQ(r.stats.lp_iterations, 0);
    CHECK(r.stats.work > 0);
    CHECK_EQ(m.violation(r.x).max(), 0.0);
    CHECK_EQ(r.objective, best);
    CHECK_EQ(r.bound, best);
    ++proven;
  }
  std::printf("  %d models, %d proven, %d without a point\n", count, proven, infeasible);
  CHECK_EQ(since(c0).proven, proven);
  CHECK(proven > count / 2 && infeasible > 0);
}

// Nothing set, or set to nothing, is 1 (T-0898): the same solve in every field, the answer the number of colors proven;
// 0 is off, without even a look at the model.
TEST(block_color_default) {
  Rng rng(898);
  for (int i = 0; i < 10; ++i) {
    const Graph g = i % 2 ? chain(rng, 3, chain_part) : some_edges(rng);
    const int chi = chromatic_by_blocks(line_graph(g));
    const Model m = build(draft(g, std::max(chi, 2)), &rng);
    const SolverParams p = quiet();
    milp_test::ScopedEnv env("MILP_BLOCK_COLOR", "1");
    const SolveResult set = solve(m, p);
    for (const char* value : {static_cast<const char*>(nullptr), ""}) {
      env.set("MILP_BLOCK_COLOR", value);
      const BlockColorCounts before = block_color_counts();
      const SolveResult r = solve(m, p);
      CHECK(since(before).looked == 1 && since(before).proven == 1);
      CHECK(r.status == Status::Optimal && r.objective == chi && r.bound == chi);
      CHECK(r.status == set.status && r.objective == set.objective && r.bound == set.bound && r.x == set.x);
      CHECK_EQ(r.stats.nodes, 0);
      CHECK_EQ(r.stats.work, set.stats.work);
    }
    env.set("MILP_BLOCK_COLOR", "0");
    const BlockColorCounts before = block_color_counts();
    CHECK(holds(m, solve(m, p), chi, p));
    CHECK_EQ(since(before).looked, 0);
  }
}

// Models with other groups, with the attempt on: the ordinary solve's, whatever their optimum, and the solve without the
// attempt up to the entries looked at.
TEST(block_color_changed_models_are_solved) {
  Rng rng(14);
  const milp_test::ScopedEnv env("MILP_BLOCK_COLOR", "1");
  int infeasible = 0, solved = 0;
  const int count = milp_test::sanitized_count(30, 5);
  while (solved < count) {
    const Graph g = ears(rng, draw(rng, 1, 2), 2);
    Draft d = draft(g, draw(rng, 3, 4));
    for (int k = 1 + solved % 3 * 3; k > 0; k -= exchange_members(rng, d)) {}
    if (same_groups(d) || d.points() > 20000) continue;
    const Model m = build(d, &rng);
    const double best = best_of_points(d);
    infeasible += best == kInf;
    const BlockColorCounts before = block_color_counts();
    const SolverParams p = quiet();
    const SolveResult r = solve(m, p);
    CHECK(since(before).looked == 1 && since(before).tried == 0);
    CHECK(r.status == (best == kInf ? Status::Infeasible : Status::Optimal) && holds(m, r, best, p));
    const milp_test::ScopedEnv none("MILP_BLOCK_COLOR", "0");
    const SolveResult off = solve(m, p);
    CHECK(off.status == r.status && off.x == r.x && off.stats.nodes == r.stats.nodes);
    CHECK_EQ(off.stats.lp_iterations, r.stats.lp_iterations);
    CHECK(r.stats.work > off.stats.work && r.stats.work < off.stats.work + 2000);
    ++solved;
  }
  std::printf("  %d models, %d of them infeasible\n", solved, infeasible);
}

// The control of the whole solves: the proof broken on purpose must give answers that the oracle calls wrong, on models
// where the step matters (as in block_color_broken_proofs_are_seen; 2: groups exchanged in one color, judged by every
// point). Whole, the same models with the same caps are answered right.
TEST(block_color_broken_proofs_give_wrong_answers) {
  const milp_test::ScopedEnv env("MILP_BLOCK_COLOR", "1");
  for (const int broken : {1, 2, 3, 4}) {
    for (const bool control : {true, false}) {
      const milp_test::ScopedEnv how("MILP_DEBUG_BLOCK_COLOR", control ? std::to_string(broken).c_str() : "0");
      Rng rng(15);
      int wrong = 0;
      const int count = 60;
      for (int i = 0; i < count; ++i) {
        const Graph g = broken == 1   ? random_subcubic(rng, draw(rng, 6, 20), false)
                        : broken == 2 ? ears(rng, 1, 2)
                        : broken == 3 ? random_subcubic(rng, 2 * draw(rng, 4, 10), true)
                                      : chain(rng, 6, chain_part);
        Draft d = draft(g, broken == 2 ? 3 : 5);
        if (broken == 2) {
          while (same_groups(d)) exchange_members(rng, d);
        }
        const Model m = build(d, &rng);
        milp_test::ScopedEnv cap;
        if (broken == 3) {
          // Just above the size of the largest block: a search that goes back more is cut, and taken as exhausted.
          const ColorInstance in = read(m);
          cap.set("MILP_DEBUG_BLOCK_COLOR_CALLS", std::to_string(split(in).largest + 1).c_str());
        }
        SolverParams p = quiet();
        p.mip_rel_gap = 0.0;
        const SolveResult r = solve(m, p);
        wrong += !holds(m, r, broken == 2 ? best_of_points(d) : optimum(g, d.colors), p);
      }
      std::printf("  proof step %d %s: %d of %d wrong\n", broken, control ? "left out" : "whole", wrong, count);
      CHECK_EQ(wrong > 0, control);
    }
  }
}

// Past a cap nothing is proven: the ordinary solve answers.
TEST(block_color_cap_goes_on) {
  Rng rng(16);
  const milp_test::ScopedEnv env("MILP_BLOCK_COLOR", "1");
  int capped = 0;
  for (int i = 0; i < 8; ++i) {
    const Graph g = i % 2 ? k4_subdivided() : chain(rng, 3, chain_part);
    const Model m = build(draft(g, 4), &rng);
    const double best = optimum(g, 4);
    const ColorInstance in = read(m);
    const long long most = block_color_search(in, split(in), {}).most;
    for (const long long calls : {1LL, most / 2, most - 1, most}) {
      if (calls < 1) continue;
      const milp_test::ScopedEnv cap("MILP_DEBUG_BLOCK_COLOR_CALLS", std::to_string(calls).c_str());
      const BlockColorCounts before = block_color_counts();
      const SolverParams p = quiet(1 + i % 2, i % 4 < 2);
      const SolveResult r = solve(m, p);
      const BlockColorCounts n = since(before);
      CHECK(n.tried == 1 && n.capped == (calls < most) && n.proven == (calls >= most));
      CHECK(r.status == Status::Optimal && holds(m, r, best, p));
      if (calls < most) CHECK(r.stats.lp_iterations > 0 || r.stats.nodes > 0);
      capped += static_cast<int>(n.capped);
    }
  }
  std::printf("  %d solves past a cap\n", capped);
  CHECK(capped >= 12);
}

// The limits of the solve: the status of the limit, no point and no bound.
TEST(block_color_limits_of_the_solve) {
  Rng rng(17);
  const milp_test::ScopedEnv env("MILP_BLOCK_COLOR", "1");
  const Graph g = chain(rng, 600, chain_part);
  const Model m = build(draft(g, 4), &rng);
  const double best = optimum(g, 4);
  SolverParams p = quiet();
  const SolveResult whole = solve(m, p);
  CHECK(whole.status == Status::Optimal && whole.objective == best && whole.bound == best);
  p.time_limit = 0.0;
  SolveResult r = solve(m, p);
  CHECK(r.status == Status::TimeLimit && !is_finite(r.bound) && !r.has_solution);
  std::atomic<bool> flag{true};
  p = quiet();
  p.interrupt = &flag;
  r = solve(m, p);
  CHECK(r.status == Status::Interrupted && !is_finite(r.bound) && !r.has_solution);
  // The work limit, anywhere: reached, the solve ends with it, and the same limit gives the same end. The look at the
  // model and its blocks (one pass each) comes before the first time the search asks; then at most the work of kPoll
  // calls passes the limit.
  p = quiet();
  p.work_limit = 0.0;
  const double look = static_cast<double>(solve(m, p).stats.work);
  int stopped = 0;
  for (int k = 0; k <= 40; ++k) {
    p = quiet();
    p.work_limit = static_cast<double>(whole.stats.work) * k / 40.0;
    const BlockColorCounts before = block_color_counts();
    r = solve(m, p);
    CHECK(r.status == Status::IterationLimit || r.status == Status::Optimal);
    CHECK(holds(m, r, best, p));
    CHECK_EQ(since(before).stopped, r.status == Status::IterationLimit);
    if (r.status == Status::IterationLimit) {
      CHECK(!is_finite(r.bound) && !r.has_solution);
      CHECK(static_cast<double>(r.stats.work) <= std::max(p.work_limit, look) + 200000.0);
      ++stopped;
    }
    const SolveResult again = solve(m, p);
    CHECK(again.status == r.status && again.x == r.x && again.stats.work == r.stats.work);
  }
  std::printf("  %d of 41 work limits reached\n", stopped);
  CHECK(stopped > 5);
  // Without deterministic mode the work limit is none, as documented.
  p = quiet(1, false);
  p.work_limit = 0.0;
  CHECK(solve(m, p).status == Status::Optimal);
  // A memory limit too low for the tables: not tried, nothing allocated, the ordinary solve has its say.
  const Model s = build(draft(k4_subdivided(), 4));
  p = quiet();
  p.mem_limit_mb = 0;
  const BlockColorCounts before = block_color_counts();
  r = solve(s, p);
  CHECK(holds(s, r, 4.0, p));
  CHECK(since(before).looked == 1 && since(before).tried == 0);
}

// The callback and the trace see the point once; a callback that asks to stop on it still has the proof's answer.
TEST(block_color_callback_and_trace) {
  Rng rng(18);
  const milp_test::ScopedEnv env("MILP_BLOCK_COLOR", "1");
  for (int i = 0; i < 6; ++i) {
    const Graph g = chain(rng, 5, chain_part);
    const Model m = build(draft(g, 4), &rng);
    const double best = optimum(g, 4);
    SolverParams p = quiet();
    p.trace_incumbents = true;
    int calls = 0;
    std::vector<double> x;
    p.on_incumbent = [&](const std::vector<double>& point, double objective, double bound) {
      CHECK(objective == best && bound <= best && m.violation(point).max() == 0.0);
      x = point;
      ++calls;
      return i % 2 == 1;
    };
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::Optimal && r.objective == best && r.bound == best && x == r.x && calls == 1);
    REQUIRE(!r.incumbent_trace.empty());
    CHECK_EQ(r.incumbent_trace.front().source, std::string("block coloring"));
  }
}

// What the attempt does not handle goes to the ordinary solve before the model is looked at.
TEST(block_color_leaves_to_the_ordinary_solve) {
  const milp_test::ScopedEnv env("MILP_BLOCK_COLOR", "1");
  const Model m = build(draft(k4_subdivided(), 4));
  const BlockColorCounts c0 = block_color_counts();
  // A start: a coloring's point, and no point at all.
  const ColorInstance in = read(m);
  const std::vector<double> start = block_color_point(in, block_color_search(in, split(in), {}).color);
  CHECK_EQ(m.violation(start).max(), 0.0);
  for (int kind = 0; kind < 2; ++kind) {
    const std::vector<double> x = kind ? std::vector<double>(start.size(), 0.0) : start;
    const SolverParams p = quiet();
    const SolveResult r = solve(m, p, x);
    CHECK(r.status == Status::Optimal && holds(m, r, 4.0, p));
  }
  SolverParams p = quiet();
  p.duals = 2;
  SolveResult r = solve(m, p);
  CHECK(r.status == Status::Optimal && holds(m, r, 4.0, p) && r.has_duals);
  p = quiet();
  p.node_limit = 0;
  CHECK(holds(m, solve(m, p), 4.0, p));
  {
    const milp_test::ScopedEnv cutoff("MILP_CUTOFF", "1e9");
    p = quiet();
    CHECK(holds(m, solve(m, p), 4.0, p));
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
  for (double& c : most.obj) c = c == 0.0 ? 0.0 : -c;
  const SolveResult mirrored = solve(most, quiet());
  CHECK(mirrored.status == Status::Optimal);
  CHECK_NEAR(mirrored.objective, -4.0, 1e-6);
  CHECK_EQ(since(c0).tried, 0);
}

// Solves side by side give what they give alone.
TEST(block_color_solves_side_by_side) {
  Rng rng(20);
  const milp_test::ScopedEnv env("MILP_BLOCK_COLOR", "1");
  std::vector<Model> m;
  for (const int parts : {20, 40, 80}) m.push_back(build(draft(chain(rng, parts, some_edges), 4), &rng));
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
