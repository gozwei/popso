// Tests for symmetry detection (every generator must map the problem exactly
// onto itself; group orders of small graphs) and for orbital branching
// end to end (random symmetric models solve to the same optimum with and
// without symmetry handling).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/lexred.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/orbitope.hpp"
#include "milp/search/sst.hpp"
#include "milp/search/symmetry.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

int scaled(int base) {
#ifdef _MSC_VER
#pragma warning(suppress : 4996)
#endif
  const char* v = std::getenv("MILP_TEST_SCALE");
  return v ? base * std::max(1, std::atoi(v)) : base;
}

void set_env(const char* name, bool on) {
#ifdef _WIN32
  _putenv_s(name, on ? "1" : "");
#else
  if (on) setenv(name, "1", 1);
  else unsetenv(name);
#endif
}

void set_env_value(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value);
#else
  setenv(name, value, 1);
#endif
}

using RowKey = std::tuple<double, double, std::vector<std::pair<Index, double>>>;

// Independent check: sigma maps columns onto columns with equal data, and the
// multiset of rows (sides + entries) is invariant under sigma.
bool maps_onto_itself(const MipProblem& p, const std::vector<Index>& sigma) {
  const Index n = p.num_cols(), m = p.num_rows();
  std::vector<char> seen(n, 0);
  for (Index j = 0; j < n; ++j) {
    const Index k = sigma[j];
    if (k < 0 || k >= n || seen[k]) return false;
    seen[k] = 1;
    if (p.cost[j] != p.cost[k] || p.col_lb[j] != p.col_lb[k] || p.col_ub[j] != p.col_ub[k] ||
        p.is_int[j] != p.is_int[k]) {
      return false;
    }
  }
  std::vector<RowKey> orig(m), img(m);
  for (Index r = 0; r < m; ++r) {
    std::get<0>(orig[r]) = std::get<0>(img[r]) = p.row_lb[r];
    std::get<1>(orig[r]) = std::get<1>(img[r]) = p.row_ub[r];
  }
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      std::get<2>(orig[p.A.index[k]]).emplace_back(j, p.A.value[k]);
      std::get<2>(img[p.A.index[k]]).emplace_back(sigma[j], p.A.value[k]);
    }
  }
  for (Index r = 0; r < m; ++r) {
    std::sort(std::get<2>(orig[r]).begin(), std::get<2>(orig[r]).end());
    std::sort(std::get<2>(img[r]).begin(), std::get<2>(img[r]).end());
  }
  std::sort(orig.begin(), orig.end());
  std::sort(img.begin(), img.end());
  return orig == img;
}

std::vector<Index> generator(const Symmetry& s, int g, Index n) {
  std::vector<Index> sigma(n);
  for (Index j = 0; j < n; ++j) sigma[j] = j;
  for (const auto& [j, k] : s.gens[g]) sigma[j] = k;
  return sigma;
}

bool all_generators_valid(const MipProblem& p, const Symmetry& s) {
  for (int g = 0; g < s.num_generators(); ++g) {
    if (s.gens[g].empty() || !maps_onto_itself(p, generator(s, g, p.num_cols()))) return false;
  }
  return true;
}

// Group order from the stabilizer chain (exact if the detection was complete).
double group_order(const Symmetry& s) {
  double o = 1.0;
  for (const auto& t : s.tree) o *= t.empty() ? 1.0 : static_cast<double>(t.size());
  return o;
}

std::vector<Index> full_orbit(const Symmetry& s, Index j, Index n) {
  PermGroup g;
  g.gens = s.gens;
  std::vector<Index> out;
  std::vector<char> mark(n, 0);
  g.orbit(j, out, mark);
  std::sort(out.begin(), out.end());
  return out;
}

// Maximum independent set (as minimization) on a graph, optional weights.
Model independent_set(int nv, const std::vector<std::pair<int, int>>& edges, const std::vector<double>& w = {}) {
  ModelBuilder b;
  for (int v = 0; v < nv; ++v) b.add_col("x" + std::to_string(v), w.empty() ? -1.0 : -w[v], 0, 1, VarType::Binary);
  for (size_t e = 0; e < edges.size(); ++e) {
    const Index r = b.add_row("e" + std::to_string(e), -kInf, 1);
    b.add_coef(r, edges[e].first, 1);
    b.add_coef(r, edges[e].second, 1);
  }
  return b.build();
}

std::vector<std::pair<int, int>> cycle(int n, int off = 0) {
  std::vector<std::pair<int, int>> e;
  for (int i = 0; i < n; ++i) e.emplace_back(off + i, off + (i + 1) % n);
  return e;
}

// Bin packing with k identical bins.
Model bin_packing(const std::vector<int>& sizes, int k, int cap) {
  ModelBuilder b;
  const int n = static_cast<int>(sizes.size());
  std::vector<Index> y(k);
  std::vector<std::vector<Index>> x(n, std::vector<Index>(k));
  for (int c = 0; c < k; ++c) y[c] = b.add_col("y" + std::to_string(c), 1, 0, 1, VarType::Binary);
  for (int i = 0; i < n; ++i) {
    for (int c = 0; c < k; ++c) {
      x[i][c] = b.add_col("x" + std::to_string(i) + "_" + std::to_string(c), 0, 0, 1, VarType::Binary);
    }
  }
  for (int i = 0; i < n; ++i) {
    const Index r = b.add_row("a" + std::to_string(i), 1, 1);
    for (int c = 0; c < k; ++c) b.add_coef(r, x[i][c], 1);
  }
  for (int c = 0; c < k; ++c) {
    const Index r = b.add_row("c" + std::to_string(c), -kInf, 0);
    for (int i = 0; i < n; ++i) b.add_coef(r, x[i][c], sizes[i]);
    b.add_coef(r, y[c], -cap);
  }
  return b.build();
}

// Graph coloring with k identical colors: x[v][c], w[c]; min sum w.
Model coloring(int nv, const std::vector<std::pair<int, int>>& edges, int k) {
  ModelBuilder b;
  std::vector<Index> w(k);
  std::vector<std::vector<Index>> x(nv, std::vector<Index>(k));
  for (int c = 0; c < k; ++c) w[c] = b.add_col("w" + std::to_string(c), 1, 0, 1, VarType::Binary);
  for (int v = 0; v < nv; ++v) {
    for (int c = 0; c < k; ++c) {
      x[v][c] = b.add_col("x" + std::to_string(v) + "_" + std::to_string(c), 0, 0, 1, VarType::Binary);
    }
  }
  for (int v = 0; v < nv; ++v) {
    const Index r = b.add_row("a" + std::to_string(v), 1, 1);
    for (int c = 0; c < k; ++c) b.add_coef(r, x[v][c], 1);
  }
  for (size_t e = 0; e < edges.size(); ++e) {
    for (int c = 0; c < k; ++c) {
      const Index r = b.add_row("e" + std::to_string(e) + "_" + std::to_string(c), -kInf, 0);
      b.add_coef(r, x[edges[e].first][c], 1);
      b.add_coef(r, x[edges[e].second][c], 1);
      b.add_coef(r, w[c], -1);
    }
  }
  return b.build();
}

// k copies of a random block (integers in [0, ub], a couple of continuous
// columns) plus linking rows with equal coefficients on corresponding
// columns of every copy; columns and rows are emitted in a shuffled order.
Model duplicated_blocks(std::mt19937& rng, int k, int ni, int nc, int nr, int nlink) {
  std::uniform_int_distribution<int> coef(-6, 6);
  const int nb = ni + nc;
  std::vector<double> cost(nb), lb(nb), ub(nb);
  for (int j = 0; j < nb; ++j) {
    cost[j] = coef(rng);
    lb[j] = 0;
    ub[j] = j < ni ? 1 + rng() % 3 : 2.5;
  }
  struct Row {
    double lo, up;
    std::vector<std::pair<int, double>> t;  // (block column or -1 - global column, value)
  };
  std::vector<Row> block(nr);
  for (auto& r : block) {
    double act = 0.0;
    for (int j = 0; j < nb; ++j) {
      if (rng() % 2) continue;
      const double a = coef(rng) + (j >= ni ? 0.5 : 0.0);
      if (a == 0.0) continue;
      r.t.emplace_back(j, a);
      act += a * std::floor(ub[j] / 2);
    }
    r.lo = rng() % 2 ? -kInf : act - 2;
    r.up = act + 1 + rng() % 3;
  }
  // Global column order: a random permutation of all (copy, block column).
  std::vector<std::pair<int, int>> cols;
  for (int c = 0; c < k; ++c) {
    for (int j = 0; j < nb; ++j) cols.emplace_back(c, j);
  }
  std::shuffle(cols.begin(), cols.end(), rng);
  std::map<std::pair<int, int>, Index> id;
  ModelBuilder b;
  for (auto [c, j] : cols) {
    id[{c, j}] = b.add_col("c" + std::to_string(c) + "_" + std::to_string(j), cost[j], lb[j], ub[j],
                           j < ni ? VarType::Integer : VarType::Continuous);
  }
  std::vector<std::pair<int, int>> rows;  // (copy or -1 for linking, row)
  for (int c = 0; c < k; ++c) {
    for (int r = 0; r < nr; ++r) rows.emplace_back(c, r);
  }
  for (int r = 0; r < nlink; ++r) rows.emplace_back(-1, r);
  std::shuffle(rows.begin(), rows.end(), rng);
  std::vector<std::vector<std::pair<int, double>>> link(nlink);
  std::vector<double> link_up(nlink);
  for (int r = 0; r < nlink; ++r) {
    for (int j = 0; j < nb; ++j) {
      if (rng() % 3 == 0) link[r].emplace_back(j, 1 + rng() % 3);
    }
    link_up[r] = static_cast<double>(k * (1 + rng() % 2));
  }
  int cnt = 0;
  for (auto [c, r] : rows) {
    if (c >= 0) {
      const Index row = b.add_row("r" + std::to_string(cnt++), block[r].lo, block[r].up);
      for (auto [j, a] : block[r].t) b.add_coef(row, id[{c, j}], a);
    } else {
      const Index row = b.add_row("l" + std::to_string(cnt++), -kInf, link_up[r]);
      for (int cc = 0; cc < k; ++cc) {
        for (auto [j, a] : link[r]) b.add_coef(row, id[{cc, j}], a);
      }
    }
  }
  return b.build();
}

MipProblem to_problem(const Model& m) {
  MipProblem p;
  MipProblem::from_model(m, &p);
  return p;
}

double factorial(int k) {
  double f = 1.0;
  for (int i = 2; i <= k; ++i) f *= i;
  return f;
}

}  // namespace

TEST(symmetry_small_graph_groups) {
  // Petersen graph: |Aut| = 120, vertex transitive.
  std::vector<std::pair<int, int>> pet = cycle(5);
  for (auto [a, b] : std::vector<std::pair<int, int>>{{5, 7}, {7, 9}, {9, 6}, {6, 8}, {8, 5}}) pet.emplace_back(a, b);
  for (int i = 0; i < 5; ++i) pet.emplace_back(i, i + 5);
  {
    const MipProblem p = to_problem(independent_set(10, pet));
    const Symmetry s = detect_symmetry(p);
    CHECK(all_generators_valid(p, s));
    CHECK(!s.aborted);
    CHECK_NEAR(group_order(s), 120.0, 0.5);
    CHECK(full_orbit(s, 0, 10).size() == 10u);
  }
  // 3-cube: |Aut| = 48.
  std::vector<std::pair<int, int>> cube;
  for (int v = 0; v < 8; ++v) {
    for (int b = 0; b < 3; ++b) {
      if (v < (v ^ (1 << b))) cube.emplace_back(v, v ^ (1 << b));
    }
  }
  {
    const MipProblem p = to_problem(independent_set(8, cube));
    const Symmetry s = detect_symmetry(p);
    CHECK(all_generators_valid(p, s));
    CHECK_NEAR(group_order(s), 48.0, 0.5);
  }
  // C6 plus two triangles: all vertices are 2-regular, so refinement alone
  // cannot separate them; the group is D6 x (S3 wr S2) of order 12 * 72.
  {
    std::vector<std::pair<int, int>> e = cycle(6);
    for (auto x : cycle(3, 6)) e.push_back(x);
    for (auto x : cycle(3, 9)) e.push_back(x);
    const MipProblem p = to_problem(independent_set(12, e));
    const Symmetry s = detect_symmetry(p);
    CHECK(all_generators_valid(p, s));
    CHECK_NEAR(group_order(s), 864.0, 0.5);
    CHECK(full_orbit(s, 0, 12) == (std::vector<Index>{0, 1, 2, 3, 4, 5}));
    CHECK(full_orbit(s, 7, 12) == (std::vector<Index>{6, 7, 8, 9, 10, 11}));
  }
  // Weights break the symmetry of a cycle down to a reflection.
  {
    const MipProblem p = to_problem(independent_set(6, cycle(6), {1, 2, 3, 4, 3, 2}));
    const Symmetry s = detect_symmetry(p);
    CHECK(all_generators_valid(p, s));
    CHECK_NEAR(group_order(s), 2.0, 0.1);
    CHECK(full_orbit(s, 0, 6).size() == 1u);
    CHECK(full_orbit(s, 1, 6) == (std::vector<Index>{1, 5}));
  }
}

TEST(symmetry_bin_packing_and_coloring) {
  {
    // 4 identical bins x 2 equal items: S4 x S2.
    const MipProblem p = to_problem(bin_packing({3, 3, 4, 5, 6}, 4, 10));
    const Symmetry s = detect_symmetry(p);
    CHECK(all_generators_valid(p, s));
    CHECK_NEAR(group_order(s), 48.0, 0.5);
    CHECK(full_orbit(s, 0, p.num_cols()) == (std::vector<Index>{0, 1, 2, 3}));
  }
  {
    // Coloring a 5-cycle with 4 colors: D5 x S4.
    const MipProblem p = to_problem(coloring(5, cycle(5), 4));
    const Symmetry s = detect_symmetry(p);
    CHECK(all_generators_valid(p, s));
    CHECK_NEAR(group_order(s), 10.0 * 24.0, 0.5);
  }
}

TEST(symmetry_work_and_node_limits) {
  // MILP_SYM_WORK and MILP_SYM_TRY_NODES (T-0275), read per detection. C6 plus two triangles: refinement
  // alone separates no vertex, so a candidate image needs a search below it.
  std::vector<std::pair<int, int>> e = cycle(6);
  for (auto x : cycle(3, 6)) e.push_back(x);
  for (auto x : cycle(3, 9)) e.push_back(x);
  const MipProblem p = to_problem(independent_set(12, e));
  const Symmetry s0 = detect_symmetry(p);
  // 12 column and 12 row vertices, 2 x 24 adjacency entries: min(60 * 72 + 3e7, 4e8).
  CHECK(s0.work_limit == 60LL * 72 + 30000000LL);
  CHECK(!s0.aborted && !s0.work_stop);
  CHECK(s0.gave_up == 0);
  CHECK_NEAR(group_order(s0), 864.0, 0.5);
  // A factor below 1e6, a number of work units from 1e6 up, no limit.
  set_env_value("MILP_SYM_WORK", "10");
  CHECK(detect_symmetry(p).work_limit == 10 * s0.work_limit);
  set_env_value("MILP_SYM_WORK", "5e7");
  CHECK(detect_symmetry(p).work_limit == 50000000LL);
  set_env_value("MILP_SYM_WORK", "inf");
  const Symmetry si = detect_symmetry(p);
  CHECK(si.work_limit == std::numeric_limits<long long>::max());
  CHECK(si.gens == s0.gens);
  set_env("MILP_SYM_WORK", false);
  // A limit set by the caller wins, and an abort there is the work limit's.
  SymmetryOptions tiny;
  tiny.work_limit = 100;
  const Symmetry st = detect_symmetry(p, tiny);
  CHECK(st.aborted && st.work_stop && st.work_limit == 100);
  // One node per candidate image: candidates are given up, the group found is smaller, its generators still exact.
  set_env_value("MILP_SYM_TRY_NODES", "1");
  const Symmetry s1 = detect_symmetry(p);
  CHECK(all_generators_valid(p, s1));
  CHECK(!s1.aborted);
  CHECK(s1.gave_up > 0);
  CHECK(group_order(s1) < 863.5);
  // No cap: the same generators as the default cap of 256 on this small graph.
  set_env_value("MILP_SYM_TRY_NODES", "0");
  const Symmetry su = detect_symmetry(p);
  CHECK(su.gave_up == 0);
  CHECK(su.gens == s0.gens);
  set_env("MILP_SYM_TRY_NODES", false);
}

TEST(symmetry_none_when_asymmetric) {
  std::mt19937 rng(3);
  for (int t = 0; t < 20; ++t) {
    ModelBuilder b;
    const int n = 6 + t;
    for (int j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), j + 1.0, 0, 1, VarType::Binary);
    for (int r = 0; r < 4; ++r) {
      const Index row = b.add_row("r" + std::to_string(r), -kInf, 3);
      for (int j = 0; j < n; ++j) {
        if (rng() % 2) b.add_coef(row, j, 1 + rng() % 3);
      }
    }
    const MipProblem p = to_problem(b.build());
    const Symmetry s = detect_symmetry(p);
    CHECK(s.empty());
  }
}

TEST(symmetry_stabilizer_chain_valid) {
  // Repeated stabilizers (as along a path of up-branchings) stay automorphisms
  // and fix every point stabilized so far; on S_k-like groups they stay large.
  std::mt19937 rng(7);
  GroupScratch scratch;
  for (int t = 0; t < scaled(30); ++t) {
    Model m;
    if (t % 3 == 0) {
      m = coloring(6 + t % 4, cycle(6 + t % 4), 5);
    } else if (t % 3 == 1) {
      std::vector<std::pair<int, int>> pet = cycle(5);
      for (auto [a, b] : std::vector<std::pair<int, int>>{{5, 7}, {7, 9}, {9, 6}, {6, 8}, {8, 5}}) pet.emplace_back(a, b);
      for (int i = 0; i < 5; ++i) pet.emplace_back(i, i + 5);
      m = independent_set(10, pet);
    } else {
      m = duplicated_blocks(rng, 3 + rng() % 3, 2 + rng() % 3, 0, 1 + rng() % 2, 1);
    }
    const MipProblem p = to_problem(m);
    const Index n = p.num_cols();
    const Symmetry s = detect_symmetry(p);
    PermGroup g;
    g.gens = s.gens;
    std::vector<Index> fixed;
    std::vector<Index> orb;
    std::vector<char> mark(n, 0);
    for (int step = 0; step < 6 && !g.gens.empty(); ++step) {
      // Branch on a moved column, as the search would.
      Index j = -1;
      for (int tries = 0; tries < 50 && j < 0; ++tries) {
        const Index c = static_cast<Index>(rng() % n);
        g.orbit(c, orb, mark);
        if (orb.size() > 1) j = c;
      }
      if (j < 0) break;
      g = g.stabilizer(j, n, rng(), scratch);
      fixed.push_back(j);
      for (size_t k = 0; k < g.gens.size(); ++k) {
        const std::vector<Index> sigma = [&] {
          std::vector<Index> v(n);
          for (Index c = 0; c < n; ++c) v[c] = c;
          for (const auto& [a, b] : g.gens[k]) v[a] = b;
          return v;
        }();
        CHECK(maps_onto_itself(p, sigma));
        for (Index f : fixed) CHECK(sigma[f] == f);
        CHECK(std::is_sorted(g.gens[k].begin(), g.gens[k].end()));
      }
    }
  }
  {
    // Coloring with 6 identical colors: after fixing x[0][c], colors other
    // than c stay interchangeable (orbit of w_c' has 5 elements).
    const MipProblem p = to_problem(coloring(4, cycle(4), 6));
    const Symmetry s = detect_symmetry(p);
    PermGroup g;
    g.gens = s.gens;
    const Index x00 = 6;  // columns: w_0..w_5, then x[v][c]
    g = g.stabilizer(x00, p.num_cols(), 1, scratch);
    std::vector<Index> orb;
    std::vector<char> mark(p.num_cols(), 0);
    g.orbit(1, orb, mark);
    CHECK(orb.size() == 5u);
    g.orbit(0, orb, mark);
    CHECK(orb.size() == 1u);
  }
}

TEST(symmetry_duplicated_blocks_detected) {
  std::mt19937 rng(11);
  for (int t = 0; t < scaled(100); ++t) {
    const int k = 2 + rng() % 4;
    const MipProblem p = to_problem(duplicated_blocks(rng, k, 2 + rng() % 4, rng() % 2, 1 + rng() % 3, rng() % 3));
    const Symmetry s = detect_symmetry(p);
    CHECK(all_generators_valid(p, s));
    // The copies are interchangeable: the group contains S_k.
    CHECK(group_order(s) >= factorial(k) - 0.5);
    // Each generator really moves something and the chain is consistent.
    for (int g = 0; g < s.num_generators(); ++g) {
      const std::vector<Index> sigma = generator(s, g, p.num_cols());
      for (int l = 0; l < s.gen_level[g]; ++l) CHECK(sigma[s.base[l]] == s.base[l]);
    }
    for (size_t l = 0; l < s.tree.size(); ++l) {
      for (const auto& e : s.tree[l]) {
        std::vector<Index> tr;
        REQUIRE(s.transversal(static_cast<int>(l), e.point, tr));
        CHECK(tr[s.base[l]] == e.point);
        CHECK(maps_onto_itself(p, tr));
      }
    }
  }
}

namespace {

struct Outcome {
  Status status;
  double obj, bound;
  bool feasible;
  long long nodes;
  double secs;
};

Outcome run(const Model& m, bool sym, int threads, bool presolve, bool det) {
  set_env("MILP_NO_SYMMETRY", !sym);
  SolverParams sp;
  sp.verbosity = 0;
  sp.threads = threads;
  sp.presolve = presolve;
  sp.deterministic = det;
  sp.time_limit = 2;
  sp.mip_rel_gap = 0.0;
  sp.mip_abs_gap = 1e-9;
  const auto start = std::chrono::steady_clock::now();
  const SolveResult r = solve(m, sp);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  set_env("MILP_NO_SYMMETRY", false);
  bool feas = true;
  if (r.has_solution) feas = m.violation(r.x).max() <= 1e-5;
  return {r.status, r.has_solution ? r.objective : kInf, r.bound, feas, r.stats.nodes, secs};
}

// Whether two solves of the same model agree: both optimal, the same optimum; one optimal and the other stopped
// at the time limit, the stopped one's incumbent no better and its bound no worse than the optimum; one
// infeasible, the other infeasible too or stopped at the time limit without a solution. Other pairs (both at
// the limit) agree. A time limit is no answer, and a loaded machine reaches it: with libstdc++'s instances the
// infeasible binpack68 (variant 68: 3 threads, deterministic) takes 1.3 s of the 2 s on an idle Linux server and
// up to 1.6 s inside the whole suite run three times side by side (every other solve takes under 0.3 s); the
// equal statuses required here before failed the Linux check of 6d7eca8 once (T-0129).
bool agree(const Outcome& x, const Outcome& y) {
  const auto tol = [](double opt) { return 1e-6 * (1.0 + std::abs(opt)); };
  if (x.status == Status::Optimal && y.status == Status::Optimal) return std::abs(x.obj - y.obj) <= tol(x.obj);
  if (x.status == Status::Optimal && y.status == Status::TimeLimit) {
    return y.obj >= x.obj - tol(x.obj) && y.bound <= x.obj + tol(x.obj);
  }
  if (y.status == Status::Optimal && x.status == Status::TimeLimit) return agree(y, x);
  if (x.status == Status::Infeasible || y.status == Status::Infeasible) {
    const Outcome& other = x.status == Status::Infeasible ? y : x;
    return other.status == Status::Infeasible || (other.status == Status::TimeLimit && other.obj == kInf);
  }
  return true;
}

// agree(x, y), with both outcomes printed when they disagree.
bool agree(const Model& m, int variant, const char* sides, const Outcome& x, const Outcome& y) {
  if (agree(x, y)) return true;
  std::fprintf(stderr, "  %s v%d, %s: %s obj %.10g bound %.10g (%.2f s) / %s obj %.10g bound %.10g (%.2f s)\n",
               m.name.c_str(), variant, sides, to_string(x.status), x.obj, x.bound, x.secs, to_string(y.status), y.obj,
               y.bound, y.secs);
  return false;
}

// Same optimum with and without symmetry handling, and with orbital branching alone (agree() above).
void compare(const Model& m, int variant, int& checked, long long& branched) {
  const int threads = variant % 3 == 0 ? 1 : variant % 3 == 1 ? 2 : 3;
  const bool presolve = variant % 2 == 0, det = variant % 3 == 2;
  const Outcome a = run(m, false, threads, presolve, det);
  const Outcome b = run(m, true, threads, presolve, det);
  CHECK(b.feasible);
  // Orbital branching alone (orbitopal fixing and symmetry-breaking rows off) on the same model.
  set_env("MILP_NO_ORBITOPE", true);
  set_env_value("MILP_SST", "0");
  const Outcome c = run(m, true, threads, presolve, det);
  set_env("MILP_NO_ORBITOPE", false);
  set_env("MILP_SST", false);
  CHECK(c.feasible);
  branched += c.nodes > 1;
  if (std::getenv("MILP_TEST_VERBOSE")) {
    std::fprintf(stderr,
                 "  %s v%d: obj %g / %g / %g, bound %g / %g / %g, nodes %lld / %lld / %lld, %s / %s / %s, "
                 "%.2f / %.2f / %.2f s\n",
                 m.name.c_str(), variant, a.obj, b.obj, c.obj, a.bound, b.bound, c.bound, a.nodes, b.nodes, c.nodes,
                 to_string(a.status), to_string(b.status), to_string(c.status), a.secs, b.secs, c.secs);
  }
  checked += a.status == Status::Optimal && b.status == Status::Optimal;
  CHECK(agree(m, variant, "without / with symmetry", a, b));
  CHECK(agree(m, variant, "without symmetry / orbital branching alone", a, c));
}

}  // namespace

TEST(symmetry_end_to_end_same_optimum) {
  std::mt19937 rng(2024);
  int checked = 0;
  long long branched = 0;
  // Zero-half cuts (odd cycles) solve most independent set instances at the root, and root strong
  // branching (fixings, root bound) closes many of the others there; the test needs symmetric
  // searches that branch.
  set_env("MILP_NO_ZEROHALF", true);
  set_env_value("MILP_ROOT_SB", "0");
  for (int t = 0; t < scaled(30); ++t) {
    Model m = duplicated_blocks(rng, 2 + rng() % 4, 2 + rng() % 4, rng() % 2, 1 + rng() % 3, 1 + rng() % 2);
    m.name = "blocks" + std::to_string(t);
    compare(m, t, checked, branched);
  }
  for (int t = 0; t < scaled(100); ++t) {
    std::vector<int> sizes;
    const int n = 8 + rng() % 5;
    for (int i = 0; i < n; ++i) sizes.push_back(4 + rng() % 9);
    Model m = bin_packing(sizes, 2 + n / 2, 17 + rng() % 4);
    m.name = "binpack" + std::to_string(t);
    compare(m, t, checked, branched);
  }
  for (int t = 0; t < scaled(40); ++t) {
    // Coloring of random graphs (identical colors) and independent sets on
    // circulant graphs (vertex transitive).
    std::vector<std::pair<int, int>> e;
    if (t % 2 == 0) {
      const int n = 10 + rng() % 6;
      for (int u = 0; u < n; ++u) {
        for (int v = u + 1; v < n; ++v) {
          if (rng() % 2) e.emplace_back(u, v);
        }
      }
      Model m = coloring(n, e, 5 + rng() % 2);
      m.name = "coloring" + std::to_string(t);
      compare(m, t, checked, branched);
    } else {
      const int n = 14 + rng() % 12;
      for (int d = 1; d <= n / 2; ++d) {
        if (d == 1 || rng() % 3 == 0) {
          for (int i = 0; i < n; ++i) {
            if (d * 2 != n || i < d) e.emplace_back(i, (i + d) % n);
          }
        }
      }
      Model m = independent_set(n, e);
      m.name = "indset" + std::to_string(t);
      compare(m, t, checked, branched);
    }
  }
  set_env("MILP_NO_ZEROHALF", false);
  set_env("MILP_ROOT_SB", false);
  std::printf("  %d instances checked, %lld branched\n", checked, branched);
  CHECK(checked > 30);
  // The symmetric searches really branch (v0.6.0: 10 of the instances on macOS, 9 on Linux / GCC; 12-15
  // before the v0.6 root changes; the count moves with LP pivoting details, so the bound leaves some room).
  CHECK(branched >= 6);
}

TEST(symmetry_end_to_end_agreement_rule) {
  // compare()'s rule: a time limit is no answer, so it never contradicts infeasibility or an optimum it is
  // consistent with; every wrong answer still disagrees. (The infeasible case used to require equal statuses,
  // which a solve stopped at the time limit fails: T-0129.)
  const auto out = [](Status s, double obj, double bound) { return Outcome{s, obj, bound, true, 0, 0.0}; };
  const Outcome opt5 = out(Status::Optimal, 5, 5), inf = out(Status::Infeasible, kInf, kInf);
  CHECK(agree(opt5, opt5));
  CHECK(agree(inf, inf));
  CHECK(!agree(opt5, out(Status::Optimal, 6, 6)));
  CHECK(!agree(opt5, inf));
  CHECK(!agree(inf, opt5));
  // Stopped without a solution: consistent with infeasibility and with an optimum.
  const Outcome tl_none = out(Status::TimeLimit, kInf, 3);
  CHECK(agree(inf, tl_none));
  CHECK(agree(tl_none, inf));
  CHECK(agree(opt5, tl_none));
  CHECK(agree(tl_none, opt5));
  // Stopped with a solution: not if the other side proved infeasibility, nor with an incumbent better or a bound
  // above the optimum.
  CHECK(!agree(inf, out(Status::TimeLimit, 7, 3)));
  CHECK(!agree(out(Status::TimeLimit, 7, 3), inf));
  CHECK(agree(opt5, out(Status::TimeLimit, 7, 3)));
  CHECK(!agree(opt5, out(Status::TimeLimit, 4, 3)));
  CHECK(!agree(out(Status::TimeLimit, 7, 5.5), opt5));
  CHECK(agree(out(Status::TimeLimit, 7, 3), out(Status::TimeLimit, kInf, 4)));
}

TEST(orbitope_detected_on_coloring_and_bin_packing) {
  {
    // Coloring a random graph with 5 identical colors: rows "vertex v gets one color" are packing rows.
    std::vector<std::pair<int, int>> e{{0, 1}, {1, 2}, {2, 3}, {3, 0}, {0, 2}, {4, 5}, {5, 6}, {6, 4}, {1, 5}};
    const MipProblem p = to_problem(coloring(7, e, 5));
    const Symmetry s = detect_symmetry(p);
    std::vector<char> used;
    const std::vector<Orbitope> orbs = detect_packing_orbitopes(p, s, &used);
    CHECK(orbs.size() == 1);
    if (!orbs.empty()) {
      CHECK(orbs[0].cols == 5);
      CHECK(orbs[0].rows >= 1);
      // Swapping two matrix columns (colors with all their columns) is a symmetry.
      // (Checked by the detection itself; here: entries are distinct binaries.)
      std::vector<Index> v = orbs[0].var;
      std::sort(v.begin(), v.end());
      CHECK(std::unique(v.begin(), v.end()) == v.end());
    }
  }
  {
    const MipProblem p = to_problem(bin_packing({3, 4, 5, 6, 7}, 4, 10));
    const Symmetry s = detect_symmetry(p);
    const std::vector<Orbitope> orbs = detect_packing_orbitopes(p, s, nullptr);
    for (const Orbitope& o : orbs) CHECK(o.cols >= 2 && o.rows >= 1);
  }
}

TEST(orbitope_fixing_keeps_all_representatives) {
  // Enumerate all r x p packing matrices (each row at most one 1); the representatives have strictly
  // increasing leading rows of the nonzero columns, zero columns last. Under random fixings, the
  // propagation must keep every representative that satisfies them and fail only if none does.
  std::mt19937 rng(7);
  for (int t = 0; t < scaled(400); ++t) {
    const Index r = 1 + rng() % 4, pc = 1 + rng() % 4;
    Orbitope o;
    o.rows = r, o.cols = pc;
    for (Index k = 0; k < r * pc; ++k) o.var.push_back(k);
    std::vector<double> lb(r * pc, 0.0), ub(r * pc, 1.0);
    for (Index k = 0; k < r * pc; ++k) {
      const int f = rng() % 6;
      if (f == 0) ub[k] = 0.0;
      if (f == 1) lb[k] = 1.0;
    }
    std::vector<double> lb0 = lb, ub0 = ub;
    std::vector<Index> tight;
    std::vector<char> ones;
    const bool ok = orbitope_propagate(o, lb, ub, tight, ones);
    // Enumerate: each row picks a column or none ((pc + 1)^r).
    long long total = 1;
    for (Index i = 0; i < r; ++i) total *= pc + 1;
    bool any = false;
    for (long long code = 0; code < total; ++code) {
      std::vector<int> x(r * pc, 0);
      long long c = code;
      for (Index i = 0; i < r; ++i) {
        const int col = static_cast<int>(c % (pc + 1));
        c /= pc + 1;
        if (col < pc) x[i * pc + col] = 1;
      }
      bool fits = true;
      for (Index k = 0; k < r * pc; ++k) fits = fits && x[k] >= lb0[k] && x[k] <= ub0[k];
      if (!fits) continue;
      // Representative check.
      int prev = -1;
      bool rep = true, zero_seen = false;
      for (Index col = 0; col < pc; ++col) {
        int lead = -1;
        for (Index i = 0; i < r && lead < 0; ++i) {
          if (x[i * pc + col]) lead = i;
        }
        if (lead < 0) {
          zero_seen = true;
          continue;
        }
        if (zero_seen || lead <= prev) rep = false;
        prev = lead;
      }
      if (!rep) continue;
      any = true;
      CHECK(ok);
      for (Index k = 0; k < r * pc && ok; ++k) CHECK(x[k] >= lb[k] && x[k] <= ub[k]);
    }
    if (!any) CHECK(!ok || true);  // failing early is optional, keeping a representative is not
  }
}

TEST(orbitope_lex_fixing_is_exact) {
  // Full-orbitope fixing (MILP_ORBITOPE_FULL) on all r x p binary matrices, under random fixings and a random order
  // of some of the rows. The matrices within the bounds whose columns are lexicographically non-increasing over
  // those rows (in that order) decide it exactly: an entry the propagation fixes takes that value on all of them,
  // an entry it leaves free takes both values, and it fails if and only if there are none.
  std::mt19937 rng(23);
  int failed = 0, fixed = 0;
  for (int t = 0; t < scaled(1500); ++t) {
    const Index r = 1 + static_cast<Index>(rng() % 4), pc = 2 + static_cast<Index>(rng() % 3);
    if (r * pc > 14) continue;
    Orbitope o;
    o.rows = static_cast<Index>(rng() % (r + 1)), o.extra = r - o.rows, o.cols = pc;
    for (Index k = 0; k < r * pc; ++k) o.var.push_back(k);
    std::vector<double> lb(static_cast<size_t>(r * pc), 0.0), ub(static_cast<size_t>(r * pc), 1.0);
    const int density = 2 + static_cast<int>(rng() % 6);
    for (size_t k = 0; k < lb.size(); ++k) {
      const int f = static_cast<int>(rng() % static_cast<unsigned>(density));
      if (f == 0) ub[k] = 0.0;
      if (f == 1) lb[k] = 1.0;
    }
    std::vector<Index> order(static_cast<size_t>(r));
    std::iota(order.begin(), order.end(), Index{0});
    std::shuffle(order.begin(), order.end(), rng);
    order.resize(1 + rng() % static_cast<unsigned>(r));
    std::vector<double> lb2 = lb, ub2 = ub;
    std::vector<Index> tight;
    std::vector<char> ones, scratch;
    const bool ok = orbitope_propagate_lex(o, order, lb2, ub2, tight, ones, scratch);
    CHECK_EQ(tight.size(), ones.size());
    for (size_t q = 0; q < tight.size(); ++q) {
      const size_t j = static_cast<size_t>(tight[q]);
      CHECK(lb[j] < ub[j]);  // only free entries
      CHECK(ones[q] ? lb2[j] == 1.0 : ub2[j] == 0.0);
    }
    // Enumerate: the values each entry takes on the matrices kept.
    std::vector<int> seen(static_cast<size_t>(r * pc), 0);  // bit 1: takes 0, bit 2: takes 1
    bool any = false;
    for (long long mask = 0; mask < (1LL << (r * pc)); ++mask) {
      auto x = [&](Index i, Index c) { return static_cast<int>((mask >> (i * pc + c)) & 1); };
      bool fits = true;
      for (Index k = 0; k < r * pc && fits; ++k) {
        const double v = static_cast<double>((mask >> k) & 1);
        fits = v >= lb[static_cast<size_t>(k)] && v <= ub[static_cast<size_t>(k)];
      }
      for (Index c = 0; c + 1 < pc && fits; ++c) {
        for (Index i : order) {  // column c >= column c + 1 over the order's rows
          if (x(i, c) != x(i, c + 1)) {
            fits = x(i, c) > x(i, c + 1);
            break;
          }
        }
      }
      if (!fits) continue;
      any = true;
      for (Index k = 0; k < r * pc; ++k) seen[static_cast<size_t>(k)] |= 1 << ((mask >> k) & 1);
    }
    CHECK_EQ(ok, any);
    if (!ok) {
      ++failed;
      continue;
    }
    fixed += !tight.empty();
    for (size_t k = 0; k < seen.size(); ++k) {
      const int want = (ub2[k] >= 1.0 ? 2 : 0) | (lb2[k] <= 0.0 ? 1 : 0);
      CHECK_EQ(seen[k], want);
    }
  }
  CHECK(failed > 10);
  CHECK(fixed > 100);
}

TEST(orbitope_canonical_solutions_survive_fixing) {
  // Optimal colorings mapped onto their representative satisfy orbitopal fixing at full assignment.
  std::mt19937 rng(11);
  int tested = 0;
  for (int t = 0; t < scaled(10); ++t) {
    std::vector<std::pair<int, int>> e;
    const int nv = 6 + rng() % 4;
    for (int u = 0; u < nv; ++u)
      for (int v = u + 1; v < nv; ++v)
        if (rng() % 3 == 0) e.emplace_back(u, v);
    const Model m = coloring(nv, e, 4);
    const MipProblem p = to_problem(m);
    const Symmetry s = detect_symmetry(p);
    const std::vector<Orbitope> orbs = detect_packing_orbitopes(p, s, nullptr);
    SolverParams prm;
    prm.verbosity = 0;
    prm.threads = 1;
    prm.presolve = false;
    const SolveResult r = solve(m, prm);
    if (r.status != Status::Optimal || orbs.empty()) continue;
    std::vector<double> x = r.x;
    for (const Orbitope& o : orbs) orbitope_canonicalize(o, x);
    CHECK(p.max_violation(x) <= 1e-6);
    CHECK(std::abs(p.objective(x) - p.objective(r.x)) <= 1e-6);
    for (const Orbitope& o : orbs) {
      std::vector<double> lb = x, ub = x;
      std::vector<Index> tight;
      std::vector<char> ones;
      CHECK(orbitope_propagate(o, lb, ub, tight, ones));
      CHECK(tight.empty());
    }
    ++tested;
  }
  CHECK(tested >= 3);
}

namespace {

// Number of column permutations mapping p onto itself (brute force, n <= 8).
long long count_automorphisms(const MipProblem& p) {
  const Index n = p.num_cols();
  std::vector<Index> sigma(n);
  for (Index j = 0; j < n; ++j) sigma[j] = j;
  long long cnt = 0;
  do {
    cnt += maps_onto_itself(p, sigma);
  } while (std::next_permutation(sigma.begin(), sigma.end()));
  return cnt;
}

// Optimum of a pure binary problem by enumeration (kInf if infeasible).
double enumerate_binary(const MipProblem& p) {
  const Index n = p.num_cols(), m = p.num_rows();
  const SparseMatrix R = p.A.transpose();
  double best = kInf;
  std::vector<double> x(n);
  for (long long mask = 0; mask < (1LL << n); ++mask) {
    bool ok = true;
    for (Index j = 0; j < n && ok; ++j) {
      x[j] = static_cast<double>((mask >> j) & 1);
      ok = x[j] >= p.col_lb[j] && x[j] <= p.col_ub[j];
    }
    for (Index r = 0; r < m && ok; ++r) {
      double a = 0.0;
      for (Index k = R.begin(r); k < R.end(r); ++k) a += R.value[k] * x[R.index[k]];
      ok = a >= p.row_lb[r] - 1e-9 && a <= p.row_ub[r] + 1e-9;
    }
    if (ok) best = std::min(best, p.objective(x));
  }
  return best;
}

// Small pure binary models with symmetry: independent sets on vertex-transitive graphs (weights
// equal or equal on orbits of a rotation), colorings, bin packing, a covering design.
Model small_symmetric_binary(std::mt19937& rng, int t) {
  switch (t % 5) {
    case 0: {
      const int n = 8 + rng() % 7;
      std::vector<std::pair<int, int>> e;
      for (int d = 1; d <= n / 2; ++d) {
        if (d == 1 || rng() % 3 == 0) {
          for (int i = 0; i < n; ++i) {
            if (d * 2 != n || i < d) e.emplace_back(i, (i + d) % n);
          }
        }
      }
      std::vector<double> w;
      if (rng() % 2) {
        // Weights invariant under the rotation by 2 (n even) or none.
        for (int i = 0; i < n; ++i) w.push_back(n % 2 == 0 ? 1.0 + (i % 2) : 1.0);
      }
      return independent_set(n, e, w);
    }
    case 1: {
      // Hypercube Q4 with its antipodal pairs also in conflict, or the Petersen graph.
      if (rng() % 2) {
        std::vector<std::pair<int, int>> e;
        for (int v = 0; v < 16; ++v) {
          for (int b = 0; b < 4; ++b) {
            if (v < (v ^ (1 << b))) e.emplace_back(v, v ^ (1 << b));
          }
          if (v < 15 - v) e.emplace_back(v, 15 - v);
        }
        return independent_set(16, e);
      }
      std::vector<std::pair<int, int>> pet = cycle(5);
      for (auto [a, b] : std::vector<std::pair<int, int>>{{5, 7}, {7, 9}, {9, 6}, {6, 8}, {8, 5}}) pet.emplace_back(a, b);
      for (int i = 0; i < 5; ++i) pet.emplace_back(i, i + 5);
      return independent_set(10, pet);
    }
    case 2: {
      std::vector<std::pair<int, int>> e;
      const int nv = 3 + rng() % 2;
      for (int u = 0; u < nv; ++u)
        for (int v = u + 1; v < nv; ++v)
          if (rng() % 3) e.emplace_back(u, v);
      return coloring(nv, e, 3);
    }
    case 3: {
      std::vector<int> sizes;
      for (int i = 0; i < 4; ++i) sizes.push_back(2 + rng() % 3);
      return bin_packing(sizes, 3, 6);
    }
    default: {
      // Circulant covering (each triple i, i + d, i + 2d + 1 has a chosen column) with a
      // cardinality row: symmetric under the rotations.
      const int n = 9 + rng() % 6;
      ModelBuilder b;
      for (int j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), 1, 0, 1, VarType::Binary);
      const int d = 1 + rng() % 3;
      for (int i = 0; i < n; ++i) {
        const Index r = b.add_row("c" + std::to_string(i), 1, kInf);
        b.add_coef(r, i, 1);
        b.add_coef(r, (i + d) % n, 1);
        b.add_coef(r, (i + 2 * d + 1) % n, 1);
      }
      const Index r = b.add_row("card", 2, n - 1);
      for (int j = 0; j < n; ++j) b.add_coef(r, j, 1);
      return b.build();
    }
  }
}

}  // namespace

TEST(symmetry_group_order_matches_brute_force) {
  // The automorphism search on small random symmetric models: the group order from the
  // stabilizer chain equals the number of column automorphisms found by brute force.
  std::mt19937 rng(5);
  int compared = 0;
  for (int t = 0; t < scaled(60); ++t) {
    ModelBuilder b;
    const int n = 3 + rng() % 6;
    std::vector<double> cost(n);
    for (int j = 0; j < n; ++j) cost[j] = static_cast<double>(rng() % 2);
    for (int j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), cost[j], 0, 1, VarType::Binary);
    // Random graph-like rows (pairs with coefficient 1 or 2), so that there is often symmetry.
    const int nr = 1 + rng() % (2 * n);
    for (int r = 0; r < nr; ++r) {
      const Index row = b.add_row("r" + std::to_string(r), -kInf, 1 + rng() % 2);
      const int u = rng() % n, v = (u + 1 + rng() % (n - 1)) % n;
      const double c = 1.0 + rng() % 2;
      b.add_coef(row, u, c);
      b.add_coef(row, v, c);
    }
    const MipProblem p = to_problem(b.build());
    const Symmetry s = detect_symmetry(p);
    CHECK(all_generators_valid(p, s));
    if (s.aborted) continue;
    const long long bf = count_automorphisms(p);
    CHECK_NEAR(group_order(s), static_cast<double>(bf), 0.5);
    // Local generators (SymmetryOptions::local): the same group.
    SymmetryOptions lo;
    lo.local = true;
    const Symmetry sl = detect_symmetry(p, lo);
    CHECK(all_generators_valid(p, sl));
    CHECK(!sl.aborted);
    if (!sl.aborted) CHECK_NEAR(group_order(sl), static_cast<double>(bf), 0.5);
    ++compared;
  }
  CHECK(compared >= scaled(50));
  // Complete graph K6: S6.
  std::vector<std::pair<int, int>> k6;
  for (int u = 0; u < 6; ++u)
    for (int v = u + 1; v < 6; ++v) k6.emplace_back(u, v);
  const MipProblem p = to_problem(independent_set(6, k6));
  CHECK_NEAR(group_order(detect_symmetry(p)), 720.0, 0.5);
}

namespace {

// Components of the generators: columns moved by one generator are in one component.
int count_components(const Symmetry& s, Index n) {
  std::vector<Index> uf(n);
  for (Index j = 0; j < n; ++j) uf[j] = j;
  const auto root = [&](Index j) {
    while (uf[j] != j) j = uf[j] = uf[uf[j]];
    return j;
  };
  std::vector<char> moved(n, 0);
  for (const auto& g : s.gens) {
    for (const auto& e : g) {
      moved[e.first] = 1;
      uf[root(e.first)] = root(g[0].first);
    }
  }
  int c = 0;
  for (Index j = 0; j < n; ++j) c += moved[j] && root(j) == j;
  return c;
}

// Bin packing with k identical bins (bin_packing) beside m identical items in a knapsack that holds half of them:
// the group is S_k times S_m (S_k alone when the sizes are distinct).
Model bins_and_items(const std::vector<int>& sizes, int k, int cap, int m) {
  const Model bins = bin_packing(sizes, k, cap);
  ModelBuilder b;
  for (Index j = 0; j < bins.num_cols(); ++j) {
    b.add_col(bins.col_names[j], bins.obj[j], bins.col_lb[j], bins.col_ub[j], bins.col_type[j]);
  }
  const SparseMatrix R = bins.A.transpose();
  for (Index r = 0; r < bins.num_rows(); ++r) {
    const Index row = b.add_row(bins.row_names[r], bins.row_lb[r], bins.row_ub[r]);
    for (Index q = R.begin(r); q < R.end(r); ++q) b.add_coef(row, R.index[q], R.value[q]);
  }
  const Index knap = b.add_row("items", -kInf, m);
  for (int i = 0; i < m; ++i) {
    const Index z = b.add_col("z" + std::to_string(i), -1, 0, 1, VarType::Binary);
    b.add_coef(knap, z, 2);
  }
  return b.build();
}

}  // namespace

TEST(symmetry_local_generators_same_group) {
  // SymmetryOptions::local (MILP_SYM_LOCAL) changes the generators, not the group: on symmetric models (small
  // binary ones, duplicated blocks, bins beside items, colorings) the generators are automorphisms, the chain is
  // consistent, and where both detections are complete the group order and every column's orbit are the same.
  std::mt19937 rng(31);
  SymmetryOptions on;
  on.local = true;
  SymmetryOptions off;
  off.local = false;
  int compared = 0;
  for (int t = 0; t < scaled(80); ++t) {
    Model m;
    if (t % 4 == 0) {
      m = small_symmetric_binary(rng, t / 4);
    } else if (t % 4 == 1) {
      const int k = 2 + rng() % 4;
      m = duplicated_blocks(rng, k, 2 + rng() % 4, rng() % 2, 1 + rng() % 3, rng() % 3);
    } else if (t % 4 == 2) {
      std::vector<int> sizes;
      const int n = 2 + rng() % 4;
      for (int i = 0; i < n; ++i) sizes.push_back(2 + rng() % 5);
      m = bins_and_items(sizes, 2 + rng() % 4, 7 + rng() % 4, rng() % 5);
    } else {
      std::vector<std::pair<int, int>> e;
      const int nv = 4 + rng() % 4;
      for (int u = 0; u < nv; ++u)
        for (int v = u + 1; v < nv; ++v)
          if (rng() % 3 == 0) e.emplace_back(u, v);
      m = coloring(nv, e, 3 + rng() % 3);
    }
    const MipProblem p = to_problem(m);
    const Symmetry s0 = detect_symmetry(p, off);
    const Symmetry s1 = detect_symmetry(p, on);
    CHECK(all_generators_valid(p, s1));
    for (int g = 0; g < s1.num_generators(); ++g) {
      const std::vector<Index> sigma = generator(s1, g, p.num_cols());
      for (int l = 0; l < s1.gen_level[g]; ++l) CHECK(sigma[s1.base[l]] == s1.base[l]);
    }
    for (size_t l = 0; l < s1.tree.size(); ++l) {
      for (const auto& e : s1.tree[l]) {
        std::vector<Index> tr;
        REQUIRE(s1.transversal(static_cast<int>(l), e.point, tr));
        CHECK(tr[s1.base[l]] == e.point);
        CHECK(maps_onto_itself(p, tr));
      }
    }
    // The same first path: the base does not depend on the switch.
    CHECK(s0.base == s1.base);
    if (s0.aborted || s1.aborted) continue;
    const double o0 = group_order(s0), o1 = group_order(s1);
    CHECK(std::abs(o0 - o1) <= 1e-9 * o0);
    // The integer columns' orbits. (With the base fixed every integer column is a singleton, so complete detections
    // act on them as the whole group does. A continuous column outside the base, interchangeable with others once
    // the integers are fixed, e.g. one in no row of duplicated_blocks, is moved only by chance: by a generator's
    // product in cell order without the switch, not with it.)
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (p.is_int[j]) CHECK(full_orbit(s0, j, p.num_cols()) == full_orbit(s1, j, p.num_cols()));
    }
    ++compared;
  }
  CHECK(compared >= scaled(80) * 3 / 4);
}

TEST(symmetry_local_generators_split_factors) {
  // Bins (an orbitope: the rows "item i in one bin" are packing rows) beside identical items: with local
  // generators no generator moves both, so the bins are a component of their own, each of its generators swaps
  // two bins, and the orbitope is found whatever the number of items (a component of both has orbits of the
  // sizes k and m, rejected when m is not a multiple of k). Without the switch: one component in all 12 models,
  // the bins' orbitope in 4.
  SymmetryOptions on;
  on.local = true;
  for (int k = 2; k <= 5; ++k) {
    for (int m = 2; m <= 4; ++m) {
      const MipProblem p = to_problem(bins_and_items({3, 4, 5, 6}, k, 10, m));
      const Symmetry s = detect_symmetry(p, on);
      CHECK(all_generators_valid(p, s));
      REQUIRE(!s.aborted);
      CHECK_NEAR(group_order(s), factorial(k) * factorial(m), 0.5);
      CHECK_EQ(count_components(s, p.num_cols()), 2);
      const Index nb = k + 4 * k;  // the bins' columns: y_c, x[i][c]
      for (int g = 0; g < s.num_generators(); ++g) {
        bool bins = false, items = false;
        for (const auto& [j, img] : s.gens[g]) {
          (j < nb ? bins : items) = true;
          if (j < nb) CHECK(generator(s, g, p.num_cols())[img] == j);  // an involution on the bins
        }
        CHECK(bins != items);
      }
      // The bins' orbitope, a row per item (and, for m <= 3, the items' 1 x m one: their knapsack is then a packing
      // row too).
      const std::vector<Orbitope> orbs = detect_packing_orbitopes(p, s, nullptr);
      CHECK(orbs.size() == (m <= 3 ? 2u : 1u));
      CHECK(std::any_of(orbs.begin(), orbs.end(), [&](const Orbitope& o) { return o.cols == k && o.rows == 4; }));
    }
  }
}

namespace {

// k identical machines and t jobs: x_ic (job i on machine c, cost a_i), y_c (machine c used, cost f), every job on
// at least one machine (or at most two: rows that are not packing rows), capacities sum_i w_i x_ic <= cap y_c with
// distinct weights. With pack, one more job on at most one machine (a packing row).
Model machines(std::mt19937& rng, int t, int k, bool pack) {
  ModelBuilder b;
  std::vector<Index> y(static_cast<size_t>(k));
  const int f = 1 + static_cast<int>(rng() % 4);
  for (int c = 0; c < k; ++c) y[static_cast<size_t>(c)] = b.add_col("y" + std::to_string(c), f, 0, 1, VarType::Binary);
  const int n = t + (pack ? 1 : 0);
  std::vector<std::vector<Index>> x(static_cast<size_t>(n), std::vector<Index>(static_cast<size_t>(k)));
  std::vector<int> w;
  for (int i = 0; i < n; ++i) {
    const int a = static_cast<int>(rng() % 7) - 3;
    w.push_back(1 + 2 * i + static_cast<int>(rng() % 2));  // distinct: no symmetry between jobs
    for (int c = 0; c < k; ++c) {
      x[static_cast<size_t>(i)][static_cast<size_t>(c)] =
          b.add_col("x" + std::to_string(i) + "_" + std::to_string(c), a, 0, 1, VarType::Binary);
    }
  }
  for (int i = 0; i < n; ++i) {
    const bool at_most_two = i < t && k >= 3 && rng() % 3 == 0;
    const Index r = b.add_row("j" + std::to_string(i), i == t ? -kInf : at_most_two ? -kInf : 1.0,
                              i == t ? 1.0 : at_most_two ? 2.0 : kInf);
    for (int c = 0; c < k; ++c) b.add_coef(r, x[static_cast<size_t>(i)][static_cast<size_t>(c)], 1);
  }
  int sumw = 0;
  for (int v : w) sumw += v;
  const int cap = std::max(*std::max_element(w.begin(), w.end()), sumw / k + static_cast<int>(rng() % 3));
  for (int c = 0; c < k; ++c) {
    const Index r = b.add_row("cap" + std::to_string(c), -kInf, 0);
    for (int i = 0; i < n; ++i) b.add_coef(r, x[static_cast<size_t>(i)][static_cast<size_t>(c)], w[static_cast<size_t>(i)]);
    b.add_coef(r, y[static_cast<size_t>(c)], -cap);
  }
  return b.build();
}

}  // namespace

TEST(orbitope_full_detection) {
  // The job rows are covering rows (or at most two): no packing orbitope; with full detection an orbitope whose rows
  // are the jobs and the machines' y (not packing rows either). A job in a packing row is a packing row.
  std::mt19937 rng(29);
  for (int t = 0; t < 20; ++t) {
    const int jobs = 2 + t % 3, k = 2 + t % 2;
    const bool pack = t % 4 == 1;
    const MipProblem p = to_problem(machines(rng, jobs, k, pack));
    const Symmetry s = detect_symmetry(p);
    if (s.empty()) continue;
    const std::vector<Orbitope> none = detect_packing_orbitopes(p, s, nullptr);
    std::vector<char> used;
    const std::vector<Orbitope> full = detect_packing_orbitopes(p, s, &used, true);
    CHECK_EQ(none.size(), pack ? 1u : 0u);
    CHECK_EQ(full.size(), 1u);
    if (full.size() != 1) continue;
    const Orbitope& o = full[0];
    CHECK_EQ(o.cols, k);
    CHECK_EQ(o.rows, pack ? 1 : 0);
    CHECK_EQ(o.extra, jobs + 1);
    CHECK_EQ(o.var.size(), static_cast<size_t>((o.rows + o.extra) * o.cols));
    CHECK(std::all_of(used.begin(), used.end(), [](char u) { return u != 0; }));
    if (pack) {
      CHECK_EQ(none[0].rows, 1);
      for (Index c = 0; c < k; ++c) CHECK_EQ(none[0].at(0, c), o.at(0, c));  // the packing row first, as without
    }
  }
}

TEST(orbitope_full_search_keeps_the_optimum) {
  // MILP_ORBITOPE_FULL on small machine models (pure binary): the optimum by enumeration, with and without it, on
  // one thread and four, and with the debug point (a node that holds the search's copy of the optimum and loses
  // it prints a DEBUG-SOL line, which the search fuzz judges).
  std::mt19937 rng(31);
  int solved = 0;
  for (int t = 0; t < scaled(40); ++t) {
    const int jobs = 3 + t % 3, k = 2 + t % 2;
    const Model m = machines(rng, jobs, k, t % 3 == 0);
    const MipProblem p = to_problem(m);
    if (p.num_cols() > 20) continue;
    const double opt = enumerate_binary(p);
    for (int arm = 0; arm < 3; ++arm) {
      milp_test::ScopedEnv env("MILP_ORBITOPE_FULL", arm == 0 ? nullptr : "1");
      SolverParams prm;
      prm.verbosity = 0;
      prm.threads = arm == 2 ? 4 : 1;
      prm.presolve = false;
      prm.deterministic = true;
      const SolveResult r = solve(m, prm);
      if (!std::isfinite(opt)) {
        CHECK(r.status == Status::Infeasible);
        continue;
      }
      CHECK(r.status == Status::Optimal);
      CHECK(std::abs(r.objective - opt) <= 1e-6);
    }
    ++solved;
  }
  CHECK(solved >= scaled(40) / 2);
}

TEST(sst_rows_keep_the_optimum) {
  // Symmetry-breaking rows and fixings (search/sst.hpp) on small symmetric binary models: the
  // optimum by enumeration is unchanged, for both modes, several seeds and with the generators of
  // packing orbitopes skipped or not.
  std::mt19937 rng(17);
  int reduced = 0, fixed = 0;
  for (int t = 0; t < scaled(60); ++t) {
    const MipProblem p = to_problem(small_symmetric_binary(rng, t));
    if (p.num_cols() > 18) continue;
    const Symmetry s = detect_symmetry(p);
    CHECK(all_generators_valid(p, s));
    const double opt = enumerate_binary(p);
    std::vector<char> used;
    detect_packing_orbitopes(p, s, &used);
    for (int variant = 0; variant < 4; ++variant) {
      SstOptions o;
      o.mode = 1 + variant % 2;
      o.seed = static_cast<uint64_t>(t * 7 + variant);
      const SstResult r = sst_reductions(p, s, variant < 2 ? std::vector<char>{} : used, o);
      // Rows only between columns of one orbit (equal data), fixings only of binaries.
      for (const auto& [l, f] : r.rows) {
        CHECK(l != f);
        CHECK(p.cost[l] == p.cost[f] && p.col_lb[l] == p.col_lb[f] && p.col_ub[l] == p.col_ub[f]);
      }
      if (r.empty()) continue;
      ++reduced;
      fixed += !r.fixed_zero.empty();
      const MipProblem q = apply_sst(p, r);
      const double opt2 = enumerate_binary(q);
      if (std::abs(opt2 - opt) > 1e-9) {
        std::fprintf(stderr, "  model %d variant %d: optimum %g, with SST rows %g (%zu rows, %zu fixed)\n", t, variant,
                     opt, opt2, r.rows.size(), r.fixed_zero.size());
        CHECK(false);
      }
    }
  }
  CHECK(reduced >= scaled(60));
  CHECK(fixed >= 10);
}

TEST(sst_continuous_leaders_keep_the_optimum) {
  // SST rows with continuous leaders (SstOptions::mode 3, MILP_SST_CONT): k identical items, each a
  // binary y_i (open) and a continuous x_i <= U y_i, a demand sum x_i >= D and pair rows
  // x_i + x_j <= P (the item permutations stay symmetries). Rows only between non-binary columns
  // of one orbit; solves with and without them agree (optimal value, or infeasible).
  std::mt19937 rng(29);
  int with_rows = 0, checked = 0;
  for (int t = 0; t < scaled(16); ++t) {
    const int k = 3 + static_cast<int>(rng() % 3);
    const double U = 4.0 + rng() % 4, P = U + rng() % 3, F = 1.0 + rng() % 5, c = 0.5 * (1 + rng() % 3);
    const double D = 0.5 * (1 + rng() % static_cast<unsigned>(2 * k * U));  // above k U / 2 often infeasible
    ModelBuilder b;
    std::vector<Index> y(k), x(k);
    for (int i = 0; i < k; ++i) {
      y[i] = b.add_col("y" + std::to_string(i), F, 0, 1, VarType::Binary);
      x[i] = b.add_col("x" + std::to_string(i), c, 0, U, VarType::Continuous);
      const Index r = b.add_row("link" + std::to_string(i), -kInf, 0);
      b.add_coef(r, x[i], 1);
      b.add_coef(r, y[i], -U);
    }
    const Index d = b.add_row("demand", D, kInf);
    for (int i = 0; i < k; ++i) b.add_coef(d, x[i], 1);
    for (int i = 0; i < k; ++i) {
      for (int j = i + 1; j < k; ++j) {
        const Index r = b.add_row("pair" + std::to_string(i) + "_" + std::to_string(j), -kInf, P);
        b.add_coef(r, x[i], 1);
        b.add_coef(r, x[j], 1);
      }
    }
    const Model m = b.build();
    const MipProblem p = to_problem(m);
    const Symmetry s = detect_symmetry(p);
    CHECK(all_generators_valid(p, s));
    SstOptions o;
    o.mode = 3;
    o.seed = static_cast<uint64_t>(t);
    const SstResult r = sst_reductions(p, s, {}, o);
    CHECK(r.fixed_zero.empty());
    for (const auto& [l, f] : r.rows) {
      CHECK(l != f && !p.is_int[l] && !p.is_int[f]);
      CHECK(p.cost[l] == p.cost[f] && p.col_lb[l] == p.col_lb[f] && p.col_ub[l] == p.col_ub[f]);
    }
    with_rows += !r.rows.empty();
    double obj[2] = {0.0, 0.0};
    Status st[2] = {Status::Unknown, Status::Unknown};
    for (int v = 0; v < 2; ++v) {
      set_env_value("MILP_SST_CONT", v == 1 ? "1" : "0");
      SolverParams sp;
      sp.verbosity = 0;
      sp.threads = 1 + v;
      sp.time_limit = 5;
      sp.mip_rel_gap = 0.0;
      sp.mip_abs_gap = 1e-9;
      const SolveResult res = solve(m, sp);
      st[v] = res.status;
      obj[v] = res.objective;
      if (res.status == Status::Optimal) CHECK(m.violation(res.x).max() <= 1e-6);
    }
    set_env("MILP_SST_CONT", false);
    CHECK(st[0] == Status::Optimal || st[0] == Status::Infeasible);
    CHECK(st[0] == st[1]);
    if (st[0] == Status::Optimal && st[1] == Status::Optimal) CHECK_NEAR(obj[0], obj[1], 1e-6);
    ++checked;
  }
  CHECK(with_rows >= scaled(16) / 2);
  CHECK(checked == scaled(16));
}

TEST(symmetry_solves_match_enumeration) {
  // End to end with all symmetry handling (SST rows, orbitopal fixing, orbital branching) against
  // enumeration, opportunistic with 1 / 3 threads and deterministic with 2.
  std::mt19937 rng(23);
  set_env("MILP_NO_ZEROHALF", true);
  set_env_value("MILP_SST_MIN_FIX", "0");  // symmetry-breaking rows whenever they fix something
  int checked = 0;
  for (int t = 0; t < scaled(40); ++t) {
    const Model m = small_symmetric_binary(rng, t);
    const MipProblem p = to_problem(m);
    if (p.num_cols() > 18) continue;
    const double opt = enumerate_binary(p);
    for (int variant = 0; variant < 3; ++variant) {
      SolverParams sp;
      sp.verbosity = 0;
      sp.threads = variant == 0 ? 1 : variant == 1 ? 3 : 2;
      sp.deterministic = variant == 2;
      sp.time_limit = 5;
      sp.mip_rel_gap = 0.0;
      sp.mip_abs_gap = 1e-9;
      const SolveResult r = solve(m, sp);
      if (opt == kInf) {
        CHECK(r.status == Status::Infeasible);
        continue;
      }
      REQUIRE(r.status == Status::Optimal);
      CHECK(m.violation(r.x).max() <= 1e-6);
      if (std::abs(r.objective - opt) > 1e-6) {
        std::fprintf(stderr, "  model %d variant %d: optimum %g, solve %g\n", t, variant, opt, r.objective);
        CHECK(false);
      }
      ++checked;
    }
  }
  set_env("MILP_NO_ZEROHALF", false);
  set_env("MILP_SST_MIN_FIX", false);
  CHECK(checked >= scaled(90));
}

TEST(symmetry_rows_obey_the_limits) {
  // MILP_PRESOLVE_DEADLINE=2 (T-1358): the search for symmetry-breaking rows ends at the solve's limits, and then adds
  // nothing. Solves under work limits from far below presolve's work up to the whole solve's: whatever they end with is
  // right for the model, and the same in a second run. Without a limit the solve is the one without the switch, but for the
  // work count, which has the search for symmetry too.
  std::mt19937 rng(1358);
  const milp_test::ScopedEnv no_zerohalf("MILP_NO_ZEROHALF", "1"), min_fix("MILP_SST_MIN_FIX", "0");
  int counted = 0, stopped = 0, checked = 0;
  for (int t = 0; t < scaled(20); ++t) {
    const Model m = small_symmetric_binary(rng, t);
    const MipProblem p = to_problem(m);
    if (p.num_cols() > 18) continue;
    const double opt = enumerate_binary(p);
    const auto run = [&m](const char* level, double work_limit, double time_limit, bool deterministic) {
      const milp_test::ScopedEnv on("MILP_PRESOLVE_DEADLINE", level);
      SolverParams sp;
      sp.verbosity = 0;
      sp.threads = 1;
      sp.deterministic = deterministic;
      sp.time_limit = time_limit;
      sp.work_limit = work_limit;
      sp.mip_rel_gap = 0.0;
      sp.mip_abs_gap = 1e-9;
      return solve(m, sp);
    };
    const auto right = [&](const SolveResult& r) {
      if (r.has_solution && (m.violation(r.x).max() > 1e-6 || r.objective < opt - 1e-6)) return false;
      if (r.status == Status::Optimal) return r.has_solution && std::abs(r.objective - opt) <= 1e-6;
      if (r.status == Status::Infeasible) return opt == kInf;
      return (r.status == Status::IterationLimit || r.status == Status::TimeLimit) && r.bound <= opt + 1e-6;
    };
    const SolveResult off = run("0", -1.0, 60.0, true), on = run("2", -1.0, 60.0, true);
    CHECK(right(off) && right(on));
    CHECK(on.status == off.status && on.x == off.x);
    CHECK_EQ(on.stats.nodes, off.stats.nodes);
    CHECK_EQ(on.stats.lp_iterations, off.stats.lp_iterations);
    CHECK(on.stats.work >= off.stats.work);
    counted += on.stats.work > off.stats.work;
    for (double w = 500.0; w < 1.3 * static_cast<double>(on.stats.work); w *= 1.3) {
      const SolveResult a = run("2", w, 60.0, true), b = run("2", w, 60.0, true);
      if (!CHECK(right(a))) {
        std::fprintf(stderr, "  model %d at %g units: status %d, objective %g, bound %g, optimum %g\n", t, w,
                     static_cast<int>(a.status), a.objective, a.bound, opt);
      }
      CHECK(a.status == b.status && a.x == b.x && a.stats.work == b.stats.work && a.stats.nodes == b.stats.nodes);
      stopped += a.status == Status::IterationLimit;
      ++checked;
    }
    for (const double seconds : {0.0, 0.0005, 0.002}) CHECK(right(run("2", -1.0, seconds, false)));
  }
  std::printf("  %d solves under a work limit, %d stopped by it; the search for symmetry counted in %d models\n", checked, stopped,
              counted);
  CHECK(counted >= scaled(5));
  CHECK(stopped >= checked / 4);
}

TEST(symmetry_filtered_group_orbits) {
  // Seven columns, g0 = (0 1), g1 = (2 3)(4 5), g2 = (1 2): orbits {0, 1, 2, 3} and {4, 5}, 6 fixed.
  auto base = std::make_shared<PermGroup>();
  base->gens = {{{0, 1}, {1, 0}}, {{2, 3}, {3, 2}, {4, 5}, {5, 4}}, {{1, 2}, {2, 1}}};
  PermGroup root;
  root.base = base;
  root.ids = {0, 1, 2};
  root.serial = 1;
  CHECK_EQ(root.num_gens(), 3);
  OrbitPartition o;
  root.orbits(7, o);
  CHECK_EQ(o.num_orbits(), 2);
  CHECK(o.cols == std::vector<Index>({0, 1, 2, 3, 4, 5}));
  CHECK(o.start == std::vector<Index>({0, 4, 6}));
  CHECK_EQ(o.of[3], 0);
  CHECK_EQ(o.of[5], 1);
  CHECK_EQ(o.of[6], -1);
  CHECK_EQ(o.reach(), 4);
  std::vector<Index> orb;
  std::vector<char> mark(7, 0);
  root.orbit(3, orb, mark);
  std::sort(orb.begin(), orb.end());
  CHECK(orb == std::vector<Index>({0, 1, 2, 3}));
  // An up branch on 0 keeps g1 and g2 (the indices are into the base): orbits {1, 2, 3} and {4, 5}; the
  // partition is reused.
  const PermGroup up = root.filter(0);
  CHECK(up.ids == std::vector<int>({1, 2}));
  CHECK(up.base == base);
  CHECK_EQ(up.serial, 0u);
  up.orbits(7, o);
  CHECK(o.cols == std::vector<Index>({1, 2, 3, 4, 5}));
  CHECK(o.start == std::vector<Index>({0, 3, 5}));
  CHECK_EQ(o.of[0], -1);
  CHECK_EQ(o.of[1], 0);
  CHECK_EQ(o.of[3], 0);
  CHECK_EQ(o.of[4], 1);
  // Then up on 4: g2 alone, orbit {1, 2}; then up on 1: nothing left.
  const PermGroup up2 = up.filter(4);
  CHECK(up2.ids == std::vector<int>({2}));
  up2.orbits(7, o);
  CHECK(o.cols == std::vector<Index>({1, 2}));
  CHECK_EQ(o.of[3], -1);
  CHECK_EQ(o.of[5], -1);
  CHECK(up2.filter(1).ids.empty());
  // A node holds the indices only.
  CHECK(up.bytes() < base->bytes());

  // Random groups: orbits() against orbit(), filter() against image().
  std::mt19937 rng(7);
  for (int t = 0; t < 200; ++t) {
    const Index n = 4 + static_cast<Index>(rng() % 30);
    auto b = std::make_shared<PermGroup>();
    const int ng = 1 + static_cast<int>(rng() % 6);
    for (int g = 0; g < ng; ++g) {
      // A cycle on a random subset.
      std::vector<Index> s(static_cast<size_t>(n));
      for (Index j = 0; j < n; ++j) s[j] = j;
      std::shuffle(s.begin(), s.end(), rng);
      const size_t len = 2 + rng() % std::min<size_t>(6, static_cast<size_t>(n) - 1);
      std::vector<std::pair<Index, Index>> gen;
      for (size_t k = 0; k < len; ++k) gen.emplace_back(s[k], s[(k + 1) % len]);
      std::sort(gen.begin(), gen.end());
      b->gens.push_back(gen);
    }
    PermGroup f;
    f.base = b;
    for (int g = 0; g < ng; ++g) f.ids.push_back(g);
    for (int step = 0; step < 3; ++step) {
      f.orbits(n, o);
      std::vector<char> mk(static_cast<size_t>(n), 0);
      for (Index j = 0; j < n; ++j) {
        f.orbit(j, orb, mk);
        if (orb.size() == 1) {
          CHECK_EQ(o.of[j], -1);
          continue;
        }
        REQUIRE(o.of[j] >= 0);
        std::vector<Index> mine(o.cols.begin() + o.start[o.of[j]], o.cols.begin() + o.start[o.of[j] + 1]);
        std::sort(orb.begin(), orb.end());
        CHECK(mine == orb);
      }
      const Index j = static_cast<Index>(rng() % n);
      const PermGroup next = f.filter(j);
      size_t fixing = 0;
      for (int g = 0; g < f.num_gens(); ++g) fixing += f.image(g, j) == j;
      CHECK_EQ(next.ids.size(), fixing);
      for (int g = 0; g < next.num_gens(); ++g) CHECK_EQ(next.image(g, j), j);
      if (next.ids.empty()) break;
      f = next;
    }
  }
}

TEST(symmetry_orbital_fixing_matches_enumeration) {
  // MILP_ORB_FIX (orbital fixing at the root, at nodes and in probes; below up branches the filtered groups, 1, or
  // stabilizer()'s, 2) against enumeration: with all symmetry handling, opportunistic with 1 / 3 threads and
  // deterministic with 2, and with orbital branching and fixing alone (no SST rows, no orbitopes: the largest
  // groups).
  std::mt19937 rng(29);
  set_env("MILP_NO_ZEROHALF", true);
  int checked = 0;
  for (int t = 0; t < scaled(40); ++t) {
    const Model m = small_symmetric_binary(rng, t);
    const MipProblem p = to_problem(m);
    if (p.num_cols() > 18) continue;
    const double opt = enumerate_binary(p);
    for (int variant = 0; variant < 8; ++variant) {
      set_env_value("MILP_ORB_FIX", variant < 4 ? "1" : "2");
      set_env_value("MILP_SST", variant % 4 == 3 ? "0" : "1");
      set_env("MILP_NO_ORBITOPE", variant % 4 == 3);
      SolverParams sp;
      sp.verbosity = 0;
      sp.threads = variant % 4 == 1 ? 3 : variant % 4 == 2 ? 2 : 1;
      sp.deterministic = variant % 4 >= 2;
      sp.time_limit = 5;
      sp.mip_rel_gap = 0.0;
      sp.mip_abs_gap = 1e-9;
      const SolveResult r = solve(m, sp);
      if (opt == kInf) {
        CHECK(r.status == Status::Infeasible);
        continue;
      }
      REQUIRE(r.status == Status::Optimal);
      CHECK(m.violation(r.x).max() <= 1e-6);
      if (std::abs(r.objective - opt) > 1e-6) {
        std::fprintf(stderr, "  model %d variant %d: optimum %g, solve %g\n", t, variant, opt, r.objective);
        CHECK(false);
      }
      ++checked;
    }
  }
  set_env("MILP_NO_ZEROHALF", false);
  set_env("MILP_ORB_FIX", false);
  set_env("MILP_NO_ORBITOPE", false);
  set_env("MILP_SST", false);
  CHECK(checked >= scaled(240));
}

TEST(lexred_propagation_is_exact) {
  // lexred_propagate (search/lexred.hpp) on random boxes of small integer domains against enumeration: it fails
  // only when no point of the box has x >=lex gamma(x), and otherwise its bounds are the hull of those points (none
  // is cut off, every bound is attained), with one fixing reported per bound it moved. lexred_canonicalize maps
  // every point onto the one of x, gamma(x) that the order keeps, continuous pairs swapped along.
  std::mt19937 rng(41);
  int failed = 0, tightened = 0, equal_walks = 0;
  for (int t = 0; t < scaled(3000); ++t) {
    const int np = 1 + rng() % 4;
    const Index n = 2 * np + 3;  // np integer pairs, a continuous pair, a column gamma fixes
    std::vector<Index> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    LexInvolution g;
    for (int k = 0; k <= np; ++k) {
      const Index a = std::min(perm[2 * k], perm[2 * k + 1]), b = std::max(perm[2 * k], perm[2 * k + 1]);
      g.swaps.emplace_back(a, b);
      if (k < np) g.pairs.emplace_back(a, b);
    }
    const Index fixed_col = perm[n - 1];
    std::sort(g.pairs.begin(), g.pairs.end());
    std::sort(g.swaps.begin(), g.swaps.end());
    std::vector<char> is_int(n, 1);
    is_int[perm[2 * np]] = is_int[perm[2 * np + 1]] = 0;
    std::vector<double> lb(n), ub(n);
    for (Index j = 0; j < n; ++j) {
      lb[j] = rng() % 3;
      ub[j] = is_int[j] ? lb[j] + rng() % 3 : lb[j] + 0.5;
    }
    const auto holds = [&](const std::vector<double>& x) {
      for (auto [a, b] : g.pairs) {
        if (x[a] != x[b]) return x[a] > x[b];
      }
      return true;
    };
    // Every integer point of the box (the continuous pair at its lower bounds).
    std::vector<double> lo(n, kInf), hi(n, -kInf);
    bool any = false;
    std::vector<double> x(lb);
    for (;;) {
      if (holds(x)) {
        any = true;
        for (Index j = 0; j < n; ++j) {
          lo[j] = std::min(lo[j], x[j]);
          hi[j] = std::max(hi[j], x[j]);
        }
      }
      Index j = 0;
      while (j < n && (!is_int[j] || x[j] == ub[j])) {
        if (is_int[j]) x[j] = lb[j];
        ++j;
      }
      if (j == n) break;
      x[j] += 1;
    }
    std::vector<double> l2(lb), u2(ub);
    std::vector<LexFix> fixes;
    const bool ok = lexred_propagate(g, l2, u2, fixes);
    CHECK(ok == any);
    if (!ok) {
      ++failed;
      continue;
    }
    int moved = 0;
    for (Index j = 0; j < n; ++j) {
      if (!is_int[j]) {
        CHECK(l2[j] == lb[j] && u2[j] == ub[j]);
        continue;
      }
      if (l2[j] != lo[j] || u2[j] != hi[j]) {
        std::fprintf(stderr, "  case %d col %d: [%g, %g] -> [%g, %g], the hull [%g, %g]\n", t, static_cast<int>(j),
                     lb[j], ub[j], l2[j], u2[j], lo[j], hi[j]);
        CHECK(false);
      }
      moved += (l2[j] != lb[j]) + (u2[j] != ub[j]);
    }
    CHECK_EQ(static_cast<int>(fixes.size()), moved);
    for (const LexFix& f : fixes) CHECK(f.val == (f.upper ? u2[f.col] : l2[f.col]));
    tightened += moved > 0;
    equal_walks += lb[g.pairs[0].first] == ub[g.pairs[0].first] && lb[g.pairs[0].second] == ub[g.pairs[0].second] &&
                   lb[g.pairs[0].first] == lb[g.pairs[0].second];
    // Canonical points: random points of the box with the continuous pair at fractional values.
    for (int r = 0; r < 4; ++r) {
      std::vector<double> y(n), z;
      for (Index j = 0; j < n; ++j) {
        y[j] = is_int[j] ? lb[j] + static_cast<double>(rng() % static_cast<unsigned>(ub[j] - lb[j] + 1))
                         : lb[j] + 0.1 * static_cast<double>(rng() % 6);
      }
      z = y;
      lexred_canonicalize(g, z);
      CHECK(holds(z));
      std::vector<double> gy(y);
      for (auto [a, b] : g.swaps) std::swap(gy[a], gy[b]);
      CHECK(z == y || z == gy);
      CHECK(z[fixed_col] == y[fixed_col]);
    }
  }
  // Every kind of case is met: infeasible boxes, tightenings, walks past a pair fixed equal.
  CHECK(failed >= scaled(3000) / 50);
  CHECK(tightened >= scaled(3000) / 5);
  CHECK(equal_walks >= scaled(3000) / 100);
}

namespace {

// Blocks side by side, each two copies of a random block (duplicated_blocks with k = 2), so that the group of
// each is one involution, the swap of its copies (when the block has no symmetry of its own); the costs are
// shifted by block so that no two blocks are interchangeable.
Model involution_blocks(std::mt19937& rng, int nblocks, int size) {
  ModelBuilder b;
  for (int q = 0; q < nblocks; ++q) {
    const Model m = duplicated_blocks(rng, 2, size + rng() % 3, rng() % 2, size + rng() % 3, rng() % 3);
    Index first = -1;
    for (Index j = 0; j < m.num_cols(); ++j) {
      const Index c = b.add_col("b" + std::to_string(q) + "_" + m.col_names[j], m.obj[j] + 0.125 * (q + 1),
                                m.col_lb[j], m.col_ub[j], m.col_type[j]);
      if (j == 0) first = c;
    }
    const SparseMatrix R = m.A.transpose();
    for (Index r = 0; r < m.num_rows(); ++r) {
      const Index row = b.add_row("b" + std::to_string(q) + "_" + m.row_names[r], m.row_lb[r], m.row_ub[r]);
      for (Index k = R.begin(r); k < R.end(r); ++k) b.add_coef(row, first + R.index[k], R.value[k]);
    }
  }
  return b.build();
}

// Blocks of two identical knapsacks (integer items in [0, 1..3], sometimes a continuous one) under a shared capacity
// row with other weights: the group is one involution per block, the swap of its two knapsacks (the blocks' data
// differ), the LP is fractional and the search branches. The columns come in a shuffled order.
Model involution_knapsacks(std::mt19937& rng, int nblocks) {
  struct Item {
    int q, c, j;
  };
  std::vector<Item> items;
  std::vector<std::vector<double>> profit(nblocks), weight(nblocks), shared(nblocks), ub(nblocks);
  std::vector<char> with_cont(nblocks);
  double total = 0.0;
  for (int q = 0; q < nblocks; ++q) {
    with_cont[q] = rng() % 3 == 0;  // the last item continuous
    const int ni = 3 + rng() % 3 + with_cont[q];
    for (int j = 0; j < ni; ++j) {
      weight[q].push_back(5 + rng() % 16);
      profit[q].push_back(weight[q].back() + rng() % 5 + 0.125 * (q + 1));  // correlated: harder
      shared[q].push_back(1 + rng() % 6);
      ub[q].push_back(1 + rng() % 3);
      total += 2 * shared[q].back() * ub[q].back();
      for (int c = 0; c < 2; ++c) items.push_back({q, c, j});
    }
  }
  std::shuffle(items.begin(), items.end(), rng);
  ModelBuilder b;
  std::map<std::tuple<int, int, int>, Index> id;
  for (const Item& it : items) {
    const bool cont = with_cont[it.q] && it.j == static_cast<int>(profit[it.q].size()) - 1;
    const std::string name = "x" + std::to_string(it.q) + "_" + std::to_string(it.c) + "_" + std::to_string(it.j);
    id[{it.q, it.c, it.j}] = b.add_col(name, -profit[it.q][it.j], 0, cont ? 2.5 : ub[it.q][it.j],
                                       cont ? VarType::Continuous : VarType::Integer);
  }
  for (int q = 0; q < nblocks; ++q) {
    double cap = 0.0;
    for (size_t j = 0; j < weight[q].size(); ++j) cap += weight[q][j] * ub[q][j];
    cap = std::floor(cap / 2) + 0.5 * (rng() % 2);
    for (int c = 0; c < 2; ++c) {
      const Index r = b.add_row("k" + std::to_string(q) + "_" + std::to_string(c), -kInf, cap);
      for (size_t j = 0; j < weight[q].size(); ++j) b.add_coef(r, id[{q, c, static_cast<int>(j)}], weight[q][j]);
    }
  }
  const Index r = b.add_row("shared", -kInf, std::floor(total / 3));
  for (int q = 0; q < nblocks; ++q) {
    for (size_t j = 0; j < shared[q].size(); ++j) {
      for (int c = 0; c < 2; ++c) b.add_coef(r, id[{q, c, static_cast<int>(j)}], shared[q][j]);
    }
  }
  return b.build();
}

}  // namespace

TEST(lexred_detects_lone_involutions) {
  // detect_lex_involutions takes exactly the generators that are involutions moving integer columns and no column
  // another generator moves, skips the ones already used, and lists their 2-cycles and integer pairs in order.
  std::mt19937 rng(43);
  SymmetryOptions on;
  on.local = true;
  int found = 0, blocks = 0;
  for (int t = 0; t < scaled(60); ++t) {
    const int nb = 1 + rng() % 4;
    const MipProblem p = to_problem(involution_blocks(rng, nb, 1));
    const Index n = p.num_cols();
    const Symmetry s = detect_symmetry(p, on);
    CHECK(all_generators_valid(p, s));
    std::vector<char> used(s.gens.size(), 0);
    if (t % 3 == 0 && !used.empty()) used[0] = 1;  // as if a packing orbitope had taken it
    const std::vector<char> before = used;
    const std::vector<LexInvolution> lex = detect_lex_involutions(p, s, &used);
    std::vector<int> movers(n, 0);
    for (const auto& g : s.gens) {
      for (const auto& e : g) movers[e.first] += e.first != e.second;
    }
    std::vector<char> taken(s.gens.size(), 0);
    for (const LexInvolution& g : lex) {
      REQUIRE(g.gen >= 0 && g.gen < s.num_generators());
      CHECK(!before[g.gen] && used[g.gen] && !taken[g.gen]);
      taken[g.gen] = 1;
      const std::vector<Index> sigma = generator(s, g.gen, n);
      size_t moved = 0;
      for (Index j = 0; j < n; ++j) moved += sigma[j] != j;
      CHECK_EQ(2 * g.swaps.size(), moved);
      size_t nint = 0;
      for (size_t k = 0; k < g.swaps.size(); ++k) {
        const auto [a, b] = g.swaps[k];
        CHECK(a < b && sigma[a] == b && sigma[b] == a);
        CHECK(movers[a] == 1 && movers[b] == 1);
        nint += p.is_int[a];
      }
      CHECK(!g.pairs.empty());
      CHECK_EQ(g.pairs.size(), nint);
      for (size_t k = 0; k < g.pairs.size(); ++k) {
        const auto [a, b] = g.pairs[k];
        CHECK(a < b && sigma[a] == b && p.is_int[a] && p.is_int[b]);
        if (k > 0) CHECK(g.pairs[k - 1].first < a);
      }
    }
    for (int q = 0; q < s.num_generators(); ++q) {
      if (taken[q] || before[q]) {
        CHECK(used[q]);
        continue;
      }
      CHECK(!used[q]);
      const std::vector<Index> sigma = generator(s, q, n);
      bool lone = true, invol = true, ints = false;
      for (Index j = 0; j < n; ++j) {
        if (sigma[j] == j) continue;
        lone = lone && movers[j] == 1;
        invol = invol && sigma[sigma[j]] == j;
        ints = ints || p.is_int[j];
      }
      CHECK(!(lone && invol && ints));
    }
    found += static_cast<int>(lex.size());
    blocks += nb;
  }
  CHECK(found >= blocks / 2);
}

TEST(lexred_solves_agree) {
  // MILP_LEXRED=1 with local generators (MILP_SYM_LOCAL=1) on blocks of lone involutions: the same answer as
  // without symmetry handling, with 1 / 2 / 3 threads, presolve on and off, deterministic and not.
  std::mt19937 rng(47);
  set_env("MILP_SYM_LOCAL", true);
  set_env("MILP_LEXRED", true);
  int checked = 0;
  for (int t = 0; t < scaled(40); ++t) {
    const Model m = involution_knapsacks(rng, 3 + rng() % 4);
    const int threads = t % 3 == 0 ? 1 : t % 3 == 1 ? 2 : 3;
    const bool presolve = t % 2 == 0, det = t % 3 == 2;
    const Outcome a = run(m, false, threads, presolve, det);
    const Outcome b = run(m, true, threads, presolve, det);
    CHECK(a.feasible && b.feasible);
    CHECK(agree(m, t, "no symmetry / lexicographic reduction", a, b));
    checked += a.status == Status::Optimal && b.status == Status::Optimal;
  }
  set_env("MILP_SYM_LOCAL", false);
  set_env("MILP_LEXRED", false);
  CHECK(checked >= scaled(40) * 3 / 4);
}

namespace {

// An independent set on a cycle of 6 or 7 binaries with equal weights (the dihedral group: a component of more than
// one generator) beside one or two blocks of two identical binary knapsacks (2 or 3 items with distinct data, the
// blocks' profits apart: the swap of a block's copies is an involution alone in its component), under a shared
// capacity row. With local generators MILP_LEXRED takes the involutions and the cycle's group stays for orbital
// branching and fixing. At most 18 columns.
Model cycle_beside_involutions(std::mt19937& rng) {
  ModelBuilder b;
  const int n = 6 + static_cast<int>(rng() % 2);
  std::vector<Index> cyc;
  for (int i = 0; i < n; ++i) cyc.push_back(b.add_col("c" + std::to_string(i), -3, 0, 1, VarType::Binary));
  for (int i = 0; i < n; ++i) {
    const Index r = b.add_row("e" + std::to_string(i), -kInf, 1);
    b.add_coef(r, cyc[i], 1);
    b.add_coef(r, cyc[(i + 1) % n], 1);
  }
  const int nblocks = n == 6 ? 1 + static_cast<int>(rng() % 2) : 1;
  std::vector<std::pair<Index, double>> shared;
  double total = 2.0 * n;
  for (int i = 0; i < n; ++i) shared.emplace_back(cyc[i], 2.0);
  for (int q = 0; q < nblocks; ++q) {
    const int ni = 2 + static_cast<int>(rng() % 2);
    std::vector<double> w, s;
    std::vector<Index> col[2];
    double wsum = 0.0;
    for (int j = 0; j < ni; ++j) {
      w.push_back(2 + 3 * j + rng() % 3);
      s.push_back(1 + rng() % 4);
      wsum += w.back();
      const double profit = w.back() + rng() % 3 + 0.25 * (q + 1);
      for (int c = 0; c < 2; ++c) {
        const std::string name = "x" + std::to_string(q) + "_" + std::to_string(c) + "_" + std::to_string(j);
        col[c].push_back(b.add_col(name, -profit, 0, 1, VarType::Binary));
        shared.emplace_back(col[c].back(), s.back());
        total += s.back();
      }
    }
    for (int c = 0; c < 2; ++c) {
      const Index r = b.add_row("k" + std::to_string(q) + "_" + std::to_string(c), -kInf, std::floor(wsum / 2));
      for (int j = 0; j < ni; ++j) b.add_coef(r, col[c][j], w[j]);
    }
  }
  const Index r = b.add_row("shared", -kInf, std::floor(total / 2));
  for (const auto& [j, a] : shared) b.add_coef(r, j, a);
  return b.build();
}

}  // namespace

TEST(orbital_fixing_with_lexred_matches_enumeration) {
  // MILP_ORB_FIX=1 / 2 with MILP_LEXRED=1 (local generators): the lexicographic reduction's involutions stay out of
  // the node group, so orbital fixing never carries a bound that holds only for its representatives (orbital_fixing
  // in branch_and_bound.cpp). Against enumeration, opportunistic with 1 / 3 threads, deterministic with 2, presolve
  // on and off; on most models detection leaves both an involution and a group (counted on the model as given).
  std::mt19937 rng(53);
  SymmetryOptions local;
  local.local = true;
  set_env("MILP_NO_ZEROHALF", true);
  set_env("MILP_SYM_LOCAL", true);
  set_env("MILP_LEXRED", true);
  int checked = 0, both = 0;
  long long nodes = 0;
  for (int t = 0; t < scaled(30); ++t) {
    const Model m = cycle_beside_involutions(rng);
    const MipProblem p = to_problem(m);
    REQUIRE(p.num_cols() <= 18);
    const Symmetry s = detect_symmetry(p, local);
    std::vector<char> used(s.gens.size(), 0);
    detect_packing_orbitopes(p, s, &used);
    const bool lex = !detect_lex_involutions(p, s, &used).empty();
    both += lex && std::count(used.begin(), used.end(), 0) > 0;
    const double opt = enumerate_binary(p);
    REQUIRE(opt < kInf);  // 0 is feasible
    for (int variant = 0; variant < 6; ++variant) {
      set_env_value("MILP_ORB_FIX", variant % 2 == 0 ? "1" : "2");
      set_env("MILP_NO_CUTS", (t + variant / 2) % 2 == 0);  // without cuts the search branches
      SolverParams sp;
      sp.verbosity = 0;
      sp.threads = variant / 2 == 0 ? 1 : variant / 2 == 1 ? 3 : 2;
      sp.deterministic = variant / 2 == 2;
      sp.presolve = (t + variant) % 2 == 0;
      sp.time_limit = 5;
      sp.mip_rel_gap = 0.0;
      sp.mip_abs_gap = 1e-9;
      const SolveResult r = solve(m, sp);
      REQUIRE(r.status == Status::Optimal);
      CHECK(m.violation(r.x).max() <= 1e-6);
      if (std::abs(r.objective - opt) > 1e-6) {
        std::fprintf(stderr, "  model %d variant %d: optimum %g, solve %g\n", t, variant, opt, r.objective);
        CHECK(false);
      }
      ++checked;
      nodes += r.stats.nodes;
    }
  }
  set_env("MILP_NO_ZEROHALF", false);
  set_env("MILP_SYM_LOCAL", false);
  set_env("MILP_LEXRED", false);
  set_env("MILP_ORB_FIX", false);
  set_env("MILP_NO_CUTS", false);
  std::printf("  orbital fixing with lexred: %d of %d models with an involution and a group, %d solves, %lld nodes\n",
              both, scaled(30), checked, nodes);
  CHECK(both >= scaled(30) * 3 / 4);
  CHECK_EQ(checked, scaled(30) * 6);
}

namespace {

// k copies of one block of nb binary items: two knapsack rows per copy and a link row over all copies, with the same
// data in each copy. In the correlated models the profits are the first knapsack's weights plus 4 (near ties: the
// search branches). The group permutes the copies. With no packing rows there is no packing orbitope, so the whole
// group is orbital fixing's (MILP_ORBITOPE_FULL would take it as a full orbitope). At most 20 columns.
Model block_copies(std::mt19937& rng, int k, int nb, bool corr) {
  ModelBuilder b;
  const size_t n = static_cast<size_t>(nb);
  std::vector<double> profit(n), w0(n);
  for (size_t j = 0; j < n; ++j) {
    w0[j] = 1 + static_cast<double>(rng() % 9);
    profit[j] = corr ? w0[j] + 4 : 1 + static_cast<double>(rng() % 9);
  }
  std::vector<std::vector<Index>> x(static_cast<size_t>(k), std::vector<Index>(n));
  for (size_t c = 0; c < x.size(); ++c) {
    for (size_t j = 0; j < n; ++j) {
      x[c][j] = b.add_col("x" + std::to_string(c) + "_" + std::to_string(j), -profit[j], 0, 1, VarType::Binary);
    }
  }
  for (int q = 0; q < 2; ++q) {
    std::vector<double> wt(n);
    double sum = 0;
    for (size_t j = 0; j < n; ++j) {
      wt[j] = q == 0 && corr ? w0[j] : 1 + static_cast<double>(rng() % 9);
      sum += wt[j];
    }
    const double cap = std::floor(sum * (0.3 + 0.1 * static_cast<double>(rng() % 3)));
    for (size_t c = 0; c < x.size(); ++c) {
      const Index r = b.add_row("k" + std::to_string(q) + "_" + std::to_string(c), -kInf, cap);
      for (size_t j = 0; j < n; ++j) b.add_coef(r, x[c][j], wt[j]);
    }
  }
  std::vector<double> lw(n);
  double lsum = 0;
  for (size_t j = 0; j < n; ++j) {
    lw[j] = 1 + static_cast<double>(rng() % 5);
    lsum += lw[j];
  }
  const Index r = b.add_row("link", -kInf, std::floor(lsum * k * 0.4));
  for (size_t c = 0; c < x.size(); ++c) {
    for (size_t j = 0; j < n; ++j) b.add_coef(r, x[c][j], lw[j]);
  }
  return b.build();
}

// The machines of machines() (job rows that are covering rows or at most two, capacities with the machines' y_c: a
// full orbitope under MILP_ORBITOPE_FULL, T-0272) beside a component whose group is dihedral (no orbitope, so orbital
// branching and fixing take it), under a shared row that both groups keep (s_i on job i's columns, 1 on the y_c, 2 on
// the other component's). The other component: an independent set on a cycle of 6 or 7 binaries, or (ring) a ring of
// 4 copies of 2 or 3 items with correlated profits, a knapsack per copy and a row per pair of neighbouring copies
// (the search branches more). At most 19 columns, or 20 with a ring.
Model machines_beside_cycle(std::mt19937& rng, int jobs, int k, bool ring) {
  const Model mm = machines(rng, jobs, k, false);
  ModelBuilder b;
  for (Index j = 0; j < mm.num_cols(); ++j) {
    const size_t jj = static_cast<size_t>(j);
    b.add_col(mm.col_names[jj], mm.obj[jj], mm.col_lb[jj], mm.col_ub[jj], mm.col_type[jj]);
  }
  for (Index i = 0; i < mm.num_rows(); ++i) {
    const size_t ii = static_cast<size_t>(i);
    b.add_row(mm.row_names[ii], mm.row_lb[ii], mm.row_ub[ii]);
  }
  for (Index j = 0; j < mm.num_cols(); ++j) {
    for (Index q = mm.A.begin(j); q < mm.A.end(j); ++q) {
      b.add_coef(mm.A.index[static_cast<size_t>(q)], j, mm.A.value[static_cast<size_t>(q)]);
    }
  }
  std::vector<Index> cyc;
  if (!ring) {
    const int n = 6 + static_cast<int>(rng() % 2);
    for (int i = 0; i < n; ++i) cyc.push_back(b.add_col("c" + std::to_string(i), -3, 0, 1, VarType::Binary));
    for (int i = 0; i < n; ++i) {
      const Index r = b.add_row("e" + std::to_string(i), -kInf, 1);
      b.add_coef(r, cyc[static_cast<size_t>(i)], 1);
      b.add_coef(r, cyc[static_cast<size_t>((i + 1) % n)], 1);
    }
  } else {
    const size_t ni = mm.num_cols() <= 8 ? 3 : 2;
    std::vector<double> w(ni), lw(ni);
    double wsum = 0.0, lsum = 0.0;
    for (size_t j = 0; j < ni; ++j) {
      w[j] = 1 + static_cast<double>(rng() % 9);
      lw[j] = 1 + static_cast<double>(rng() % 5);
      wsum += w[j], lsum += lw[j];
    }
    std::vector<std::vector<Index>> x(4, std::vector<Index>(ni));
    for (size_t c = 0; c < 4; ++c) {
      for (size_t j = 0; j < ni; ++j) {
        x[c][j] = b.add_col("r" + std::to_string(c) + "_" + std::to_string(j), -(w[j] + 4), 0, 1, VarType::Binary);
        cyc.push_back(x[c][j]);
      }
      const Index r = b.add_row("rk" + std::to_string(c), -kInf, std::floor(wsum / 2));
      for (size_t j = 0; j < ni; ++j) b.add_coef(r, x[c][j], w[j]);
    }
    for (size_t c = 0; c < 4; ++c) {
      const Index r = b.add_row("rp" + std::to_string(c), -kInf, std::floor(lsum * 1.2));
      for (size_t j = 0; j < ni; ++j) {
        b.add_coef(r, x[c][j], lw[j]);
        b.add_coef(r, x[(c + 1) % 4][j], lw[j]);
      }
    }
  }
  std::vector<double> s;  // per job
  for (int i = 0; i < jobs; ++i) s.push_back(1 + static_cast<double>(rng() % 4));
  std::vector<std::pair<Index, double>> shared;
  for (Index j = 0; j < mm.num_cols(); ++j) {  // machines(): the k y_c, then x_ic job by job
    shared.emplace_back(j, j < k ? 1.0 : s[static_cast<size_t>((j - k) / k)]);
  }
  for (Index j : cyc) shared.emplace_back(j, 2.0);
  double total = 0.0;
  for (const auto& e : shared) total += e.second;
  const Index r = b.add_row("shared", -kInf, std::floor(total / 2));
  for (const auto& [j, a] : shared) b.add_coef(r, j, a);
  return b.build();
}

}  // namespace

TEST(orbital_fixing_at_nodes_matches_enumeration) {
  // MILP_ORB_FIX=1 / 2 where its fixings below the root and its root closure happen: copies of a binary knapsack
  // block (block_copies), without presolve. Without cuts the search branches. Its conflicts and inherited
  // reduced-cost fixings give nodes bounds that are not symmetric: orbital fixing carries them over the node group's
  // orbits, and prunes a node whose orbit has a 0 and a 1. With cuts the root's reduced-cost fixing fixes binaries,
  // and root_rc_fixing closes the global bounds under the root group's orbits. Against enumeration: one thread
  // (cuts off and on), three opportunistic (presolve on in half the models), two deterministic. The counters
  // (orbital_fixing_counts) show that each path ran.
  struct Shape {
    int k, nb;
    bool corr;
  };
  const Shape shapes[] = {{3, 6, true}, {2, 10, true}, {4, 5, true}, {3, 6, false}};
  std::mt19937 rng(101);
  set_env("MILP_NO_ZEROHALF", true);
  const OrbitalFixingCounts c0 = orbital_fixing_counts();
  int checked = 0;
  long long nodes = 0;
  for (int t = 0; t < scaled(64); ++t) {
    const Shape& sh = shapes[t % 4];
    const Model m = block_copies(rng, sh.k, sh.nb, sh.corr);
    const MipProblem p = to_problem(m);
    REQUIRE(p.num_cols() <= 20);
    const double opt = enumerate_binary(p);
    REQUIRE(opt < kInf);  // 0 is feasible
    for (int variant = 0; variant < 8; ++variant) {
      const int setting = variant / 2;
      set_env_value("MILP_ORB_FIX", variant % 2 == 0 ? "1" : "2");
      set_env("MILP_NO_CUTS", setting != 1);
      SolverParams sp;
      sp.verbosity = 0;
      sp.threads = setting == 2 ? 3 : setting == 3 ? 2 : 1;
      sp.deterministic = setting != 2;
      sp.presolve = setting == 2 && t % 2 == 0;
      sp.time_limit = 5;
      sp.mip_rel_gap = 0.0;
      sp.mip_abs_gap = 1e-9;
      const SolveResult r = solve(m, sp);
      REQUIRE(r.status == Status::Optimal);
      CHECK(m.violation(r.x).max() <= 1e-6);
      if (std::abs(r.objective - opt) > 1e-6) {
        std::fprintf(stderr, "  model %d variant %d: optimum %g, solve %g\n", t, variant, opt, r.objective);
        CHECK(false);
      }
      ++checked;
      nodes += r.stats.nodes;
    }
  }
  set_env("MILP_NO_ZEROHALF", false);
  set_env("MILP_ORB_FIX", false);
  set_env("MILP_NO_CUTS", false);
  const OrbitalFixingCounts c1 = orbital_fixing_counts();
  std::printf("  orbital fixing at nodes: %d solves, %lld nodes; fixings %lld at the root (%lld closing the global "
              "bounds), %lld at nodes, %lld in probes; %lld nodes pruned\n",
              checked, nodes, c1.root - c0.root, c1.closure - c0.closure, c1.node - c0.node, c1.probe - c0.probe,
              c1.pruned - c0.pruned);
  CHECK_EQ(checked, scaled(64) * 8);
  CHECK(c1.node > c0.node);
  CHECK(c1.pruned > c0.pruned);
  CHECK(c1.closure > c0.closure);
}

TEST(orbital_fixing_with_full_orbitopes_matches_enumeration) {
  // MILP_ORB_FIX=1 / 2 with MILP_ORBITOPE_FULL=1 (local generators): the full orbitope's generators stay out of the
  // node group, which fixes the orbitope's columns pointwise, so orbital fixing never carries a bound that holds only
  // for the orbitope's representatives (orbital_fixing in branch_and_bound.cpp). Against enumeration on
  // machines_beside_cycle, opportunistic with 1 / 3 threads, deterministic with 2, cuts and presolve on and off; on
  // most models detection finds both a full orbitope and generators outside it (counted on the model as given).
  std::mt19937 rng(59);
  SymmetryOptions local;
  local.local = true;
  set_env("MILP_NO_ZEROHALF", true);
  set_env("MILP_SYM_LOCAL", true);
  set_env("MILP_ORBITOPE_FULL", true);
  const OrbitalFixingCounts c0 = orbital_fixing_counts();
  int checked = 0, both = 0;
  long long nodes = 0;
  for (int t = 0; t < scaled(30); ++t) {
    const Model m = machines_beside_cycle(rng, 2 + t % 2, 2 + (t / 2) % 2, t % 3 != 0);
    const MipProblem p = to_problem(m);
    REQUIRE(p.num_cols() <= 20);
    const Symmetry s = detect_symmetry(p, local);
    std::vector<char> used(s.gens.size(), 0);
    const std::vector<Orbitope> full = detect_packing_orbitopes(p, s, &used, true);
    both += std::any_of(full.begin(), full.end(), [](const Orbitope& o) { return o.extra > 0; }) &&
            std::count(used.begin(), used.end(), 0) > 0;
    const double opt = enumerate_binary(p);
    for (int variant = 0; variant < 6; ++variant) {
      set_env_value("MILP_ORB_FIX", variant % 2 == 0 ? "1" : "2");
      set_env("MILP_NO_CUTS", (t + variant / 2) % 2 == 0);
      SolverParams sp;
      sp.verbosity = 0;
      sp.threads = variant / 2 == 0 ? 1 : variant / 2 == 1 ? 3 : 2;
      sp.deterministic = variant / 2 == 2;
      sp.presolve = (t + variant) % 2 == 0;
      sp.time_limit = 5;
      sp.mip_rel_gap = 0.0;
      sp.mip_abs_gap = 1e-9;
      const SolveResult r = solve(m, sp);
      ++checked;
      if (opt == kInf) {
        CHECK(r.status == Status::Infeasible);
        continue;
      }
      REQUIRE(r.status == Status::Optimal);
      CHECK(m.violation(r.x).max() <= 1e-6);
      if (std::abs(r.objective - opt) > 1e-6) {
        std::fprintf(stderr, "  model %d variant %d: optimum %g, solve %g\n", t, variant, opt, r.objective);
        CHECK(false);
      }
      nodes += r.stats.nodes;
    }
  }
  set_env("MILP_NO_ZEROHALF", false);
  set_env("MILP_SYM_LOCAL", false);
  set_env("MILP_ORBITOPE_FULL", false);
  set_env("MILP_ORB_FIX", false);
  set_env("MILP_NO_CUTS", false);
  const OrbitalFixingCounts c1 = orbital_fixing_counts();
  std::printf("  orbital fixing with full orbitopes: %d of %d models with a full orbitope and generators outside it, "
              "%d solves, %lld nodes; fixings %lld at the root, %lld at nodes, %lld in probes; %lld nodes pruned\n",
              both, scaled(30), checked, nodes, c1.root - c0.root, c1.node - c0.node, c1.probe - c0.probe,
              c1.pruned - c0.pruned);
  CHECK(both >= scaled(30) * 3 / 4);
  CHECK_EQ(checked, scaled(30) * 6);
  CHECK(c1.node + c1.probe > c0.node + c0.probe);
}
