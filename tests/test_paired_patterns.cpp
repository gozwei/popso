// Tests for MILP_PAIRED_PATTERNS (heuristics/paired_patterns.hpp, T-0739): the pattern search against an independent
// enumeration, the solves against the switch off, what it recognises and refuses, the masters that cannot succeed (and
// that conclude nothing then), its limits, and that a point that does not hold leaves the search as it was.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/heuristics/paired_patterns.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Sets the mode for a scope and takes the hooks away at its end.
struct ModeScope {
  explicit ModeScope(int mode) { set_paired_patterns_mode(mode); }
  ~ModeScope() {
    set_paired_patterns_mode(-1);
    paired_patterns_hooks() = {};
  }
};

// A row of one block in local indices: c < C the quantity of commodity c, C + c its activation.
struct Row {
  std::vector<std::pair<int, long long>> e;
  double lo = -kInf, hi = kInf;
};

// Repeated blocks as this test sees them: C commodities, B blocks, the ceilings sum_b x_bc <= D; in each block the links
// link_x x_c - link_y y_c <= 0 and its own copy of the template's rows (a test may change one block's).
struct Gen {
  int C = 3, B = 3;
  long long D = 5;
  long long link_x = 1, link_y = 5;
  std::vector<std::vector<Row>> rows;    // per block
  std::vector<std::vector<double>> qub;  // per block and commodity
  // Rows over (block, local) pairs (coupling rows of a test), with their upper side.
  std::vector<std::pair<std::vector<std::pair<std::pair<int, int>, long long>>, double>> coupling;
  std::vector<double> ceiling;  // per commodity, its ceiling's side (D at first)
  double x_cost = -1.0;
  unsigned shuffle = 0;  // 0: columns and rows in block order; else the seed of their permutation
  // Set by model(): the column of (block, local), the rows of the ceilings.
  mutable std::vector<Index> col;
  mutable std::vector<Index> ceilings;

  Gen(int c, int b, long long d, const std::vector<Row>& tmpl) : C(c), B(b), D(d), link_y(d) {
    rows.assign(static_cast<size_t>(b), tmpl);
    qub.assign(static_cast<size_t>(b), std::vector<double>(static_cast<size_t>(c), kInf));
    ceiling.assign(static_cast<size_t>(c), static_cast<double>(d));
  }
  int key(int block, int local) const { return block * 2 * C + local; }
  Model model() const;
};

// Uniform in lo..hi, and a shuffle, from the generator's own numbers (the same instances on every platform).
long long draw(std::mt19937& rng, long long lo, long long hi) {
  return lo + static_cast<long long>(rng() % static_cast<unsigned>(hi - lo + 1));
}

template <class T>
void mix(std::vector<T>& v, std::mt19937& rng) {
  for (size_t k = v.size(); k > 1; --k) std::swap(v[k - 1], v[rng() % k]);
}

Model Gen::model() const {
  ModelBuilder m;
  std::mt19937 rng(shuffle);
  const int n = B * 2 * C;
  std::vector<int> order(static_cast<size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  if (shuffle) mix(order, rng);
  col.assign(static_cast<size_t>(n), -1);
  for (const int k : order) {
    const int block = k / (2 * C), local = k % (2 * C);
    const std::string name = std::to_string(block) + "_" + std::to_string(local % C);
    col[k] = local < C ? m.add_col("x" + name, x_cost, 0.0, qub[block][local], VarType::Continuous)
                       : m.add_col("y" + name, 0.0, 0.0, 1.0, VarType::Binary);
  }
  struct Desc {
    int kind, a, b;  // 0: ceiling a; 1: link of (block a, commodity b); 2: row b of block a; 3: coupling row a
  };
  std::vector<Desc> rs;
  for (int c = 0; c < C; ++c) rs.push_back({0, c, 0});
  for (int block = 0; block < B; ++block) {
    for (int c = 0; c < C; ++c) rs.push_back({1, block, c});
    for (int t = 0; t < static_cast<int>(rows[block].size()); ++t) rs.push_back({2, block, t});
  }
  for (int k = 0; k < static_cast<int>(coupling.size()); ++k) rs.push_back({3, k, 0});
  if (shuffle) mix(rs, rng);
  ceilings.clear();
  for (const Desc& d : rs) {
    const std::string name = "r" + std::to_string(d.kind) + "_" + std::to_string(d.a) + "_" + std::to_string(d.b);
    if (d.kind == 0) {
      const Index r = m.add_row(name, -kInf, ceiling[d.a]);
      ceilings.push_back(r);
      for (int block = 0; block < B; ++block) m.add_coef(r, col[key(block, d.a)], 1.0);
    } else if (d.kind == 1) {
      const Index r = m.add_row(name, -kInf, 0.0);
      m.add_coef(r, col[key(d.a, d.b)], static_cast<double>(link_x));
      m.add_coef(r, col[key(d.a, C + d.b)], -static_cast<double>(link_y));
    } else if (d.kind == 2) {
      const Row& row = rows[d.a][d.b];
      const Index r = m.add_row(name, row.lo, row.hi);
      for (const auto& [local, v] : row.e) m.add_coef(r, col[key(d.a, local)], static_cast<double>(v));
    } else {
      const Index r = m.add_row(name, -kInf, coupling[d.a].second);
      for (const auto& [at, v] : coupling[d.a].first) m.add_coef(r, col[key(at.first, at.second)], static_cast<double>(v));
    }
  }
  return m.build();
}

MipProblem problem(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

// Every pattern of block 0 by brute force, written apart from the solver's search: every set of k <= K commodities,
// every tuple of amounts, block 0's quantities and activations set (y = 1 exactly where x > 0) and every other column 0;
// then every row of p with a column of block 0 (the ceilings aside) within its sides, where a row of quantities with
// positive coefficients a must meet a side s with D sum a = B s (the target fills it in every block).
struct Count {
  long long total = 0;
  std::vector<long long> by_size;
};

Count oracle(const Gen& g, const MipProblem& p, int K, const std::vector<long long>& amounts) {
  const Index n = p.num_cols(), m = p.num_rows();
  std::vector<int> local_of(static_cast<size_t>(n), -1);
  for (int l = 0; l < 2 * g.C; ++l) local_of[g.col[g.key(0, l)]] = l;
  std::vector<int> quantity(static_cast<size_t>(n), 0);
  for (int block = 0; block < g.B; ++block) {
    for (int c = 0; c < g.C; ++c) quantity[g.col[g.key(block, c)]] = 1;
  }
  std::vector<std::vector<std::pair<Index, double>>> entries(static_cast<size_t>(m));
  for (Index j = 0; j < n; ++j) {
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) entries[p.A.index[k]].push_back({j, p.A.value[k]});
  }
  struct R {
    std::vector<std::pair<Index, double>> e;
    double lo, hi;
  };
  std::vector<R> rows;
  for (Index i = 0; i < m; ++i) {
    if (std::find(g.ceilings.begin(), g.ceilings.end(), i) != g.ceilings.end()) continue;
    bool mine = false, repeated = !entries[i].empty();
    double sum = 0.0;
    for (const auto& [j, v] : entries[i]) {
      mine = mine || local_of[j] >= 0;
      repeated = repeated && quantity[j] && v > 0;
      sum += v;
    }
    if (!mine) continue;
    R r{entries[i], p.row_lb[i], p.row_ub[i]};
    if (repeated && r.hi != kInf && static_cast<double>(g.D) * sum == g.B * r.hi) r.lo = r.hi;
    if (repeated && r.lo != -kInf && static_cast<double>(g.D) * sum == g.B * r.lo) r.hi = r.lo;
    rows.push_back(r);
  }
  Count out;
  out.by_size.assign(static_cast<size_t>(K) + 1, 0);
  std::vector<double> x(static_cast<size_t>(n), 0.0);
  std::vector<int> set;
  auto holds = [&] {
    for (const R& r : rows) {
      double a = 0.0;
      for (const auto& [j, v] : r.e) a += v * x[j];
      if (a < r.lo || a > r.hi) return false;
    }
    return true;
  };
  // Every amount tuple of the chosen set.
  std::function<void(size_t)> amounts_of = [&](size_t k) {
    if (k == set.size()) {
      if (holds()) ++out.total, ++out.by_size[set.size()];
      return;
    }
    const Index xj = g.col[g.key(0, set[k])], yj = g.col[g.key(0, g.C + set[k])];
    for (const long long q : amounts) {
      if (static_cast<double>(q) > p.col_ub[xj]) continue;
      x[xj] = static_cast<double>(q);
      x[yj] = 1.0;
      amounts_of(k + 1);
    }
    x[xj] = 0.0;
    x[yj] = 0.0;
  };
  std::function<void(int)> choose = [&](int from) {
    if (!set.empty()) amounts_of(0);
    if (static_cast<int>(set.size()) == K) return;
    for (int c = from; c < g.C; ++c) {
      set.push_back(c);
      choose(c + 1);
      set.pop_back();
    }
  };
  choose(0);
  return out;
}

std::vector<long long> amounts_of_mode(int mode, long long D) {
  std::vector<long long> a;
  if (mode == 2) {
    a.push_back(1);
    if (D - 1 > 1) a.push_back(D - 1);
  } else {
    for (long long q = 1; q < D; ++q) a.push_back(q);
  }
  return a;
}

// A conditional row that never binds, sum x + 40 y_0 <= 1040: it joins a block's commodities.
Row inactive(int C) {
  Row r;
  for (int c = 0; c < C; ++c) r.e.push_back({c, 1});
  r.e.push_back({C, 40});
  r.hi = 1040;
  return r;
}

// Whether a template has the form the recogniser looks for, in the test's own words: no unit row of a block (quantities,
// coefficients 1, an upper side) at the ceilings' side D, no other side whose unit rows hold each commodity of a block
// once (they would compete with the ceilings), and each block's quantities and activations joined by its rows and links.
bool fits(const std::vector<Row>& rows, int C, long long D) {
  std::vector<int> root(static_cast<size_t>(2 * C));
  std::iota(root.begin(), root.end(), 0);
  std::function<int(int)> find = [&](int a) { return root[a] == a ? a : root[a] = find(root[a]); };
  for (int c = 0; c < C; ++c) root[find(c)] = find(C + c);
  std::vector<std::pair<double, std::vector<int>>> sides;
  for (const Row& r : rows) {
    bool unit = r.hi != kInf && !r.e.empty();
    for (const auto& [local, v] : r.e) unit = unit && local < C && v == 1;
    if (unit) {
      if (r.hi == static_cast<double>(D)) return false;
      auto at = std::find_if(sides.begin(), sides.end(), [&](const auto& s) { return s.first == r.hi; });
      if (at == sides.end()) at = sides.insert(sides.end(), {r.hi, std::vector<int>(static_cast<size_t>(C), 0)});
      for (const auto& e : r.e) ++at->second[e.first];
    }
    for (const auto& e : r.e) root[find(e.first)] = find(r.e[0].first);
  }
  for (const auto& s : sides) {
    if (std::all_of(s.second.begin(), s.second.end(), [](int k) { return k == 1; })) return false;
  }
  for (int l = 0; l < 2 * C; ++l) {
    if (find(l) != find(0)) return false;
  }
  return true;
}

// A side of the capacity rows of resource_template that the target fills exactly where it can (not D).
long long cap_for(int C, long long D, int B) {
  const long long cap = (D * (C - 1) + B - 1) / B;
  return cap == D ? cap + 1 : cap;
}

// A random template: capacity rows (some that the target fills exactly), conflicts of activations, conditional rows
// sum x + M y_i <= M + cap, one that never binds, sometimes a lower side or an equation of activations.
std::vector<Row> random_template(std::mt19937& rng, int C, long long D, int B) {
  std::vector<Row> rows;
  for (int t = static_cast<int>(draw(rng, 1, 3)); t > 0; --t) {
    Row r;
    long long sum = 0;
    for (int c = 0; c < C; ++c) {
      if (draw(rng, 0, 1)) r.e.push_back({c, draw(rng, 1, 3) == 1 ? 2 : 1}), sum += r.e.back().second;
    }
    if (r.e.empty()) r.e.push_back({static_cast<int>(draw(rng, 0, C - 1)), 1}), sum = 1;
    if (draw(rng, 0, 1) == 0 && (D * sum) % B == 0) {
      r.hi = static_cast<double>(D * sum / B);
    } else {
      r.hi = static_cast<double>(draw(rng, 1, std::max(1LL, D * sum / 2)));
    }
    rows.push_back(r);
  }
  for (int t = static_cast<int>(draw(rng, 0, 2)); t > 0; --t) {
    Row r;
    const int a = static_cast<int>(draw(rng, 0, C - 1)), b = static_cast<int>(draw(rng, 0, C - 1));
    if (a == b) continue;
    r.e = {{C + a, 1}, {C + b, 1}};
    r.hi = 1;
    rows.push_back(r);
  }
  for (int t = static_cast<int>(draw(rng, 0, 2)); t > 0; --t) {
    Row r;
    const int i = static_cast<int>(draw(rng, 0, C - 1));
    for (int c = 0; c < C; ++c) {
      if (draw(rng, 0, 1)) r.e.push_back({c, 1});
    }
    const long long M = 40;
    r.e.push_back({C + i, M});
    r.hi = static_cast<double>(M + draw(rng, 1, D));
    rows.push_back(r);
  }
  rows.push_back(inactive(C));
  if (draw(rng, 0, 4) == 0) {
    Row r;
    for (int c = 0; c < C; ++c) {
      if (draw(rng, 0, 1)) r.e.push_back({c, 1});
    }
    if (!r.e.empty()) {
      r.lo = 1;
      rows.push_back(r);
    }
  }
  if (draw(rng, 0, 6) == 0 && C >= 3) {
    Row r;
    r.e = {{C + 0, 1}, {C + 1, 1}, {C + 2, 1}};
    r.lo = r.hi = 1;
    rows.push_back(r);
  }
  return rows;
}

Gen random_gen(std::mt19937& rng, int max_c, int max_b, long long max_d) {
  const int C = static_cast<int>(draw(rng, 2, max_c)), B = static_cast<int>(draw(rng, 2, max_b));
  const long long D = draw(rng, 2, max_d);
  std::vector<Row> tmpl;
  do {
    tmpl = random_template(rng, C, D, B);
  } while (!fits(tmpl, C, D));
  Gen g(C, B, D, tmpl);
  if (draw(rng, 0, 2) == 0) g.link_x = 2, g.link_y = 2 * draw(rng, std::max(1LL, D - 1), D + 1);
  if (draw(rng, 0, 3) == 0) {
    const int c = static_cast<int>(draw(rng, 0, C - 1));
    const double ub = static_cast<double>(draw(rng, 1, D));
    for (int block = 0; block < B; ++block) g.qub[block][c] = ub;
  }
  g.shuffle = draw(rng, 0, 1) ? static_cast<unsigned>(rng() | 1u) : 0u;
  return g;
}

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 0.0;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

PairedPatternsReport run(const MipProblem& p, int mode, const PairedPatternsLimits& lim = {}) {
  const Timer timer;
  const Logger log(0);
  return paired_patterns(p, mode, quiet(), lim, timer, log);
}

PairedPatternsCounts minus(const PairedPatternsCounts& a, const PairedPatternsCounts& b) {
  PairedPatternsCounts d;
  d.scans = a.scans - b.scans, d.early = a.early - b.early, d.recognised = a.recognised - b.recognised;
  d.deficits = a.deficits - b.deficits, d.searched = a.searched - b.searched, d.masters = a.masters - b.masters;
  d.failures = a.failures - b.failures, d.capped = a.capped - b.capped, d.invalid = a.invalid - b.invalid;
  d.points = a.points - b.points, d.lost = a.lost - b.lost, d.refused = a.refused - b.refused;
  d.accepted = a.accepted - b.accepted, d.work = a.work - b.work;
  return d;
}

// The motivating form in small (C >= 3): C commodities with ceiling D over B blocks; two capacity rows over all but one
// commodity that the target fills exactly when B cap = D (C - 1); one conflict; a conditional row per commodity.
std::vector<Row> resource_template(int C, long long D, int B, long long cap) {
  std::vector<Row> rows;
  for (int skip = 0; skip < 2; ++skip) {
    Row r;
    for (int c = 0; c < C; ++c) {
      if (c != skip) r.e.push_back({c, 1});
    }
    r.hi = static_cast<double>(cap);
    rows.push_back(r);
  }
  Row conflict;
  conflict.e = {{C + 0, 1}, {C + C - 1, 1}};
  conflict.hi = 1;
  rows.push_back(conflict);
  for (int i = 0; i < C; ++i) {
    Row r;
    for (int c = 0; c < C; ++c) r.e.push_back({c, 1});
    r.e.push_back({C + i, 100});
    r.hi = static_cast<double>(100 + D * B);  // never binds
    rows.push_back(r);
  }
  return rows;
}

}  // namespace

// The pattern search finds exactly the patterns of the brute force, by size, in every mode, on permuted models.
TEST(paired_patterns_count_matches_an_independent_enumeration) {
  std::mt19937 rng(73911u);
  int compared = 0, with_tight = 0, deficits = 0, solved = 0, points = 0;
  for (int t = 0; t < milp_test::sanitized_count(120, 6); ++t) {
    const Gen g = random_gen(rng, 6, 6, t % 4 == 0 ? 4 : 7);
    const Model m = g.model();
    const MipProblem p = problem(m);
    for (int mode = 1; mode <= 3; ++mode) {
      if (mode == 3 && (g.C > 5 || g.D > 4)) continue;  // the brute force of eight commodities
      const PairedPatternsReport r = run(p, mode);
      REQUIRE(r.recognised);
      CHECK_EQ(r.commodities, static_cast<Index>(g.C));
      CHECK_EQ(r.blocks, static_cast<Index>(g.B));
      CHECK_EQ(r.ceiling, static_cast<Index>(g.D));
      if (r.deficit) {
        ++deficits;
        CHECK(!r.solved);
        CHECK_EQ(r.master_work, 0LL);
        break;
      }
      const Count want = oracle(g, p, mode == 3 ? 8 : 3, amounts_of_mode(mode, g.D));
      CHECK_EQ(static_cast<long long>(r.patterns), want.total);
      for (size_t k = 1; k < want.by_size.size() && k < r.by_size.size(); ++k) {
        CHECK_EQ(static_cast<long long>(r.by_size[k]), want.by_size[k]);
      }
      ++compared;
      with_tight += r.tight_rows > 0;
      solved += r.solved;
      points += !r.x.empty();
      CHECK(r.x.empty() || r.objective == -static_cast<double>(g.C * g.D));
    }
  }
  CHECK(compared > 0);
  if (milp_test::kSanitized) return;  // 20 models there: too few for the counts below
  CHECK(compared > 100);
  CHECK(with_tight > 10);
  CHECK(deficits > 0);
  CHECK(solved > 20);
  CHECK(points > 5);
}

// With the switch on, the solve's answer is the one without it; a point of the constructor is a point of the model at
// the ceilings' total. Reaches the feature: points found and taken, masters without a point, deficits.
// MILP_FUZZ_ITERS / MILP_FUZZ_SEED: more models, another seed (the long fuzz).
TEST(paired_patterns_solves_match_the_switch_off) {
  const char* it_env = std::getenv("MILP_FUZZ_ITERS");
  const char* seed_env = std::getenv("MILP_FUZZ_SEED");
  const int iters = it_env ? std::atoi(it_env) : milp_test::sanitized_count(80, 8);
  std::mt19937 rng(seed_env ? static_cast<unsigned>(std::atoi(seed_env)) : 7391u);
  const PairedPatternsCounts all0 = paired_patterns_counts();
  int optimal = 0, infeasible = 0;
  for (int t = 0; t < iters; ++t) {
    Gen g = random_gen(rng, 6, 6, 7);
    if (t % 3 == 0 && g.C >= 3) {
      g.rows.assign(static_cast<size_t>(g.B), resource_template(g.C, g.D, g.B, cap_for(g.C, g.D, g.B)));
    }
    const Model m = g.model();
    SolverParams sp = quiet();
    sp.presolve = t % 4 != 1;
    SolveResult off;
    {
      ModeScope scope(0);
      off = solve(m, sp);
    }
    for (int mode = 1; mode <= 3; ++mode) {
      ModeScope scope(mode);
      const PairedPatternsCounts c0 = paired_patterns_counts();
      const SolveResult r = solve(m, sp);
      const PairedPatternsCounts c = minus(paired_patterns_counts(), c0);
      CHECK_EQ(c.scans, 1LL);
      CHECK_EQ(c.recognised, 1LL);
      CHECK_EQ(c.invalid, 0LL);
      CHECK(c.accepted + c.refused + c.lost <= c.points);
      CHECK(r.status == off.status);
      if (off.status == Status::Optimal) {
        REQUIRE(r.has_solution);
        CHECK_NEAR(r.objective, off.objective, 1e-6);
        CHECK(m.violation(r.x).max() <= 1e-6);
      }
      if (c.points == 0) {
        // Nothing offered: the search without the switch, step for step.
        CHECK_EQ(r.objective, off.objective);
        CHECK_EQ(r.stats.nodes, off.stats.nodes);
        CHECK_EQ(r.stats.lp_iterations, off.stats.lp_iterations);
      } else {
        // A point is at the ceilings' total, which is then the optimum.
        CHECK_NEAR(off.objective, -static_cast<double>(g.C * g.D), 1e-6);
      }
    }
    optimal += off.status == Status::Optimal;
    infeasible += off.status == Status::Infeasible;
  }
  const PairedPatternsCounts all = minus(paired_patterns_counts(), all0);
  if (it_env) {
    std::printf("  %d models (%d optimal, %d infeasible); %lld scans, %lld recognised, %lld deficits, %lld masters, "
                "%lld without a point, %lld at a limit; %lld points offered: %lld lost, %lld not taken, %lld taken\n",
                iters, optimal, infeasible, all.scans, all.recognised, all.deficits, all.masters, all.failures,
                all.capped, all.points, all.lost, all.refused, all.accepted);
  }
  CHECK(all.accepted > iters / 10);
  CHECK(all.failures > 0);
  CHECK(all.deficits > 0);
  CHECK_EQ(all.invalid, 0LL);
}

// Held-out sizes: more commodities and blocks than above, ceilings 3 and 7. Recognised, the brute force's patterns.
TEST(paired_patterns_held_out_sizes) {
  const std::pair<int, int> sizes[] = {{9, 8}, {12, 10}, {7, 16}};
  int points = 0;
  for (const auto& [C, B] : sizes) {
    for (const long long D : {3LL, 7LL}) {
      Gen g(C, B, D, resource_template(C, D, B, cap_for(C, D, B)));
      REQUIRE(fits(g.rows[0], C, D));
      g.shuffle = static_cast<unsigned>(C * B * D);
      const Model m = g.model();
      const MipProblem p = problem(m);
      const PairedPatternsReport r = run(p, 1);
      REQUIRE(r.recognised);
      CHECK_EQ(r.commodities, static_cast<Index>(C));
      CHECK_EQ(r.blocks, static_cast<Index>(B));
      if (r.deficit) continue;
      const Count want = oracle(g, p, 3, amounts_of_mode(1, D));
      CHECK_EQ(static_cast<long long>(r.patterns), want.total);
      if (!r.x.empty()) {
        ++points;
        CHECK(m.violation(r.x).max() == 0.0);
        CHECK_EQ(m.objective_value(r.x), -static_cast<double>(C * D));
      }
    }
  }
  CHECK(points > 0);
}

// Targets that the masters cannot reach: a pattern needed twice, a commodity split three ways, amounts that are not
// integers. No point, and nothing concluded: the solve finds the ceilings' total as without the switch.
TEST(paired_patterns_unreachable_targets_conclude_nothing) {
  struct Case {
    const char* what;
    Gen g;
    int mode_that_finds;  // 0: none
  };
  std::vector<Case> cases;
  {
    // D = 4: x0 - x1 = 0 and x0 <= 2 in each block (filled by the target): both blocks take (2, 2), the same pattern.
    Row same{{{0, 1}, {1, -1}}, 0, 0}, cap{{{0, 1}}, -kInf, 2};
    cases.push_back({"a repeated pattern", Gen(2, 2, 4, {same, cap}), 0});
  }
  {
    // D = 3, 2 x_c <= 3 over four blocks: each commodity in three blocks at 1 (the paired masters need an amount 2;
    // four distinct patterns of the quantity master reach it).
    Row a{{{0, 2}}, -kInf, 3}, b{{{1, 2}}, -kInf, 3}, c{{{2, 2}}, -kInf, 3};
    cases.push_back({"a three-way split", Gen(3, 4, 3, {a, b, c, inactive(3)}), 3});
  }
  {
    // D = 3, 2 x_c <= 3 over two blocks, filled by the target: x_c = 1.5 in each.
    Row a{{{0, 2}}, -kInf, 3}, b{{{1, 2}}, -kInf, 3};
    cases.push_back({"amounts that are not integers", Gen(2, 2, 3, {a, b, inactive(2)}), 0});
  }
  for (Case& k : cases) {
    REQUIRE(fits(k.g.rows[0], k.g.C, k.g.D));
    k.g.shuffle = 17;
    const Model m = k.g.model();
    SolveResult off;
    {
      ModeScope scope(0);
      off = solve(m, quiet());
    }
    REQUIRE(off.status == Status::Optimal);
    CHECK_NEAR(off.objective, -static_cast<double>(k.g.C * k.g.D), 1e-9);
    for (int mode = 1; mode <= 3; ++mode) {
      const PairedPatternsReport rep = run(problem(m), mode);
      CHECK(rep.recognised);
      CHECK(!rep.deficit);
      CHECK_EQ(!rep.x.empty(), mode == k.mode_that_finds);
      ModeScope scope(mode);
      const PairedPatternsCounts c0 = paired_patterns_counts();
      const SolveResult r = solve(m, quiet());
      const PairedPatternsCounts c = minus(paired_patterns_counts(), c0);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, off.objective, 1e-9);
      CHECK_EQ(c.points, mode == k.mode_that_finds ? 1LL : 0LL);
      if (mode != k.mode_that_finds) {
        // As without the switch: the same search.
        CHECK_EQ(r.stats.nodes, off.stats.nodes);
        CHECK_EQ(r.stats.lp_iterations, off.stats.lp_iterations);
      }
    }
  }
}

// A deficit refuses the model before any pattern: nothing searched, no master.
TEST(paired_patterns_deficit_skips_everything) {
  // 3 blocks, D = 4, a row x0 + x1 <= 2: the target needs 8 there, the blocks allow 6.
  Row cap{{{0, 1}, {1, 1}}, -kInf, 2};
  Gen g(3, 3, 4, resource_template(3, 4, 3, 100));
  for (auto& rows : g.rows) rows.push_back(cap);
  const Model m = g.model();
  const PairedPatternsReport r = run(problem(m), 1);
  CHECK(r.recognised);
  CHECK(r.deficit);
  CHECK_EQ(r.trials, 0LL);
  CHECK(!r.solved);
  CHECK_EQ(r.master_work, 0LL);
  CHECK_EQ(r.work, 0LL);
  ModeScope scope(1);
  const PairedPatternsCounts c0 = paired_patterns_counts();
  const SolveResult s = solve(m, quiet());
  const PairedPatternsCounts c = minus(paired_patterns_counts(), c0);
  CHECK_EQ(c.deficits, 1LL);
  CHECK_EQ(c.masters, 0LL);
  CHECK(s.status == Status::Optimal);
}

// One block unlike the others, a row across blocks, or another form: refused, with the reason.
TEST(paired_patterns_recognition_is_strict) {
  const std::vector<Row> tmpl = resource_template(4, 5, 4, 4);
  REQUIRE(fits(tmpl, 4, 5));
  auto refused = [&](const Gen& g, bool early) {
    const PairedPatternsReport r = run(problem(g.model()), 1);
    CHECK(!r.recognised);
    CHECK(r.reason != nullptr);
    CHECK_EQ(r.early, early);
    CHECK(r.x.empty());
    CHECK_EQ(r.trials, 0LL);
    return r;
  };
  {
    Gen g(4, 4, 5, tmpl);
    CHECK(run(problem(g.model()), 1).recognised);
  }
  {
    Gen g(4, 4, 5, tmpl);  // a coefficient of one block
    g.rows[2][0].e[1].second = 2;
    refused(g, false);
  }
  {
    Gen g(4, 4, 5, tmpl);  // a side of one block
    g.rows[3][1].hi += 1;
    refused(g, false);
  }
  {
    Gen g(4, 4, 5, tmpl);  // an upper bound of one block
    g.qub[1][2] = 7;
    refused(g, false);
  }
  {
    Gen g(4, 4, 5, tmpl);  // a conflict of one block between other activations
    g.rows[1][2].e = {{4 + 1, 1}, {4 + 2, 1}};
    refused(g, false);
  }
  {
    Gen g(4, 4, 5, tmpl);  // a row across two blocks
    g.coupling.push_back({{{{0, 0}, 1}, {{1, 1}, 1}}, 6.0});
    refused(g, false);
  }
  {
    Gen g(4, 4, 5, tmpl);  // a row across two blocks at the ceilings' side
    g.coupling.push_back({{{{0, 0}, 1}, {{1, 1}, 1}}, 5.0});
    refused(g, false);
  }
  {
    Gen g(4, 4, 5, tmpl);  // a row of activations across two blocks
    g.coupling.push_back({{{{0, 4}, 1}, {{2, 4}, 1}}, 1.0});
    refused(g, false);
  }
  {
    Gen g(4, 4, 5, tmpl);  // a ceiling with another side
    g.ceiling[2] = 6;
    refused(g, false);
  }
  for (const double side : {-3e9, -1.0, 0.0, 65.0, 1e19}) {  // ceilings that no int holds, and others out of range
    Gen g(4, 4, 5, tmpl);
    g.ceiling.assign(4, side);
    const PairedPatternsReport r = run(problem(g.model()), 1);
    CHECK(!r.recognised && r.reason != nullptr && r.x.empty());
    CHECK_EQ(r.ceiling, 0);
  }
  {
    Gen g(4, 4, 5, tmpl);  // a second activation for a quantity
    g.rows[0].push_back({{{0, 1}, {4 + 1, -5}}, -kInf, 0});
    for (int b = 1; b < 4; ++b) g.rows[b].push_back(g.rows[0].back());
    refused(g, false);
  }
  {
    Gen g(4, 4, 5, tmpl);  // another cost
    g.x_cost = -2;
    refused(g, true);
  }
  // Changes to the built model: a coefficient that is not an integer, maximization, an objective offset.
  const std::vector<std::function<void(Model&, const Gen&)>> changes = {
      [](Model& m, const Gen& g) { m.A.value[m.A.begin(g.col[g.key(2, 1)])] = 0.5; },
      [](Model& m, const Gen&) { m.sense = ObjSense::Maximize; },
      [](Model& m, const Gen&) { m.obj_offset = 3.0; },
  };
  for (const auto& change : changes) {
    Gen g(4, 4, 5, tmpl);
    Model m = g.model();
    change(m, g);
    const PairedPatternsReport r = run(problem(m), 1);
    CHECK(!r.recognised);
    CHECK(r.early);
  }
}

// The limits: the pattern search's, the number of patterns, the solve's, and the master's.
TEST(paired_patterns_limits) {
  Gen g(6, 6, 5, resource_template(6, 5, 6, 10));
  const MipProblem p = problem(g.model());
  const PairedPatternsReport full = run(p, 1);
  REQUIRE(full.recognised);
  REQUIRE(!full.x.empty());
  REQUIRE(full.trials > 100);
  REQUIRE(full.patterns > 20);
  CHECK(full.searched);
  PairedPatternsLimits lim;
  lim.max_trials = 100;
  PairedPatternsReport r = run(p, 1, lim);
  CHECK(r.capped);
  CHECK(!r.searched);
  CHECK(r.x.empty());
  CHECK(!r.solved);
  CHECK_EQ(r.trials, 101LL);
  lim = {};
  lim.max_patterns = 20;
  r = run(p, 1, lim);
  CHECK(r.capped);
  CHECK(!r.searched);
  CHECK(!r.solved);
  // A deterministic solve's master has no clock cap of its own: the same point and work however short
  // master_seconds is (the solve's deadline still stops it).
  lim = {};
  lim.master_seconds = 1e-9;
  r = run(p, 1, lim);
  CHECK(r.searched);
  CHECK(r.solved);
  CHECK(r.x == full.x);
  CHECK_EQ(r.master_work, full.master_work);
  lim = {};
  lim.stop = [](long long) { return true; };
  r = run(p, 1, lim);
  CHECK(r.recognised);
  CHECK(r.x.empty());
  CHECK(!r.solved);
  lim = {};
  lim.work_left = 1000;
  r = run(p, 1, lim);
  CHECK(r.capped);
  CHECK(!r.solved);
  lim = {};
  lim.max_master_nnz = 10;
  r = run(p, 1, lim);
  CHECK(r.capped);
  CHECK(!r.solved);
  lim = {};
  lim.master_nodes = 0;
  lim.master_work = 1;
  r = run(p, 1, lim);
  CHECK(r.searched);  // the patterns were all found; the master's limits are not the search's
  CHECK(r.solved);
  CHECK(r.x.empty() || r.master_nodes <= 1);
  lim = {};
  lim.max_commodities = 5;
  CHECK(!run(p, 1, lim).recognised);
  lim = {};
  lim.max_cols = 50;
  r = run(p, 1, lim);
  CHECK(!r.recognised);
  CHECK(r.early);
}

// Nothing set is 1 (T-0898). The environment is read once per process; tests/cli/test_regressions.py has solves with
// nothing set and with 0 (test_detector_line_of_pack_repair).
TEST(paired_patterns_default) {
  const char* v = std::getenv("MILP_PAIRED_PATTERNS");
  if (v && *v) return;  // run with the switch set
  CHECK_EQ(paired_patterns_mode(), 1);
  Gen g(6, 6, 5, resource_template(6, 5, 6, 10));
  g.shuffle = 5;
  const Model m = g.model();
  const PairedPatternsCounts c0 = paired_patterns_counts();
  const SolveResult r = solve(m, quiet());
  const PairedPatternsCounts c = minus(paired_patterns_counts(), c0);
  CHECK(c.scans == 1 && c.recognised == 1 && c.points == 1 && c.accepted == 1);
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, -static_cast<double>(g.C * g.D), 1e-9);
  ModeScope scope(1);
  const SolveResult set = solve(m, quiet());
  CHECK(r.status == set.status && r.objective == set.objective && r.bound == set.bound && r.x == set.x);
  CHECK(r.stats.nodes == set.stats.nodes && r.stats.work == set.stats.work);
}

// A corrupted master point or point leaves the solve as without the switch: no cutoff, nothing fixed.
TEST(paired_patterns_corrupted_points_change_nothing) {
  Gen g(6, 6, 5, resource_template(6, 5, 6, 10));
  g.shuffle = 5;
  const Model m = g.model();
  // The first positive quantity of a point, and its activation.
  auto positive = [&g](const std::vector<double>& x) {
    for (int b = 0; b < g.B; ++b) {
      for (int c = 0; c < g.C; ++c) {
        if (x[g.col[g.key(b, c)]] > 0) return std::make_pair(g.col[g.key(b, c)], g.col[g.key(b, g.C + c)]);
      }
    }
    return std::make_pair(Index{0}, Index{0});
  };
  SolveResult off;
  {
    ModeScope scope(0);
    off = solve(m, quiet());
    REQUIRE(off.status == Status::Optimal);
  }
  auto same = [&](const SolveResult& r) {
    CHECK(r.status == off.status);
    CHECK_EQ(r.objective, off.objective);
    CHECK_EQ(r.bound, off.bound);
    CHECK_EQ(r.stats.nodes, off.stats.nodes);
    CHECK_EQ(r.stats.lp_iterations, off.stats.lp_iterations);
    CHECK(r.x == off.x);
  };
  const std::vector<std::function<void(std::vector<double>&)>> master = {
      [](std::vector<double>& h) { *std::find(h.begin(), h.end(), 1.0) = 0.0; },  // a block without a pattern
      [](std::vector<double>& h) { *std::find(h.begin(), h.end(), 1.0) = 0.5; },
      [](std::vector<double>& h) { *std::find(h.begin(), h.end(), 0.0) = 1.0; },  // a pattern more
  };
  // Each breaks the point: a ceiling over D, a link, an amount that is not an integer.
  const std::vector<std::function<void(std::vector<double>&)>> point = {
      [&](std::vector<double>& x) { x[positive(x).first] += 1.0; },
      [&](std::vector<double>& x) { x[positive(x).second] = 0.0; },
      [&](std::vector<double>& x) { x[positive(x).first] -= 0.5; },
  };
  for (int kind = 0; kind < 2; ++kind) {
    const auto& list = kind == 0 ? master : point;
    for (const auto& corrupt : list) {
      ModeScope scope(1);
      (kind == 0 ? paired_patterns_hooks().master : paired_patterns_hooks().constructed) = corrupt;
      const PairedPatternsCounts c0 = paired_patterns_counts();
      const SolveResult r = solve(m, quiet());
      const PairedPatternsCounts c = minus(paired_patterns_counts(), c0);
      CHECK_EQ(c.points, 0LL);
      CHECK_EQ(c.accepted, 0LL);
      CHECK_EQ(c.invalid, kind == 1 ? 1LL : 0LL);  // a point that is no point of the model is counted
      same(r);
    }
  }
  ModeScope scope(1);
  const PairedPatternsCounts c0 = paired_patterns_counts();
  const SolveResult r = solve(m, quiet());
  const PairedPatternsCounts c = minus(paired_patterns_counts(), c0);
  CHECK_EQ(c.points, 1LL);
  CHECK_EQ(c.accepted, 1LL);
  CHECK(r.status == Status::Optimal);
  CHECK_EQ(r.objective, off.objective);
}

// Where it does not run: a user start, several objectives, logical constraints; and at the solve's limits.
TEST(paired_patterns_runs_once_on_the_callers_model) {
  Gen g(5, 5, 5, resource_template(5, 5, 5, 10));
  const Model m = g.model();
  ModeScope scope(1);
  auto counted = [&](const Model& model, const SolverParams& sp, const std::vector<double>& start) {
    const PairedPatternsCounts c0 = paired_patterns_counts();
    const SolveResult r = solve(model, sp, start);
    CHECK(!r.has_solution || model.violation(r.x).max() <= 1e-6);
    return minus(paired_patterns_counts(), c0);
  };
  PairedPatternsCounts c = counted(m, quiet(), {});
  CHECK_EQ(c.scans, 1LL);
  CHECK_EQ(c.points, 1LL);
  CHECK_EQ(c.accepted, 1LL);
  const std::vector<double> point = run(problem(m), 1).x;
  REQUIRE(!point.empty());
  CHECK_EQ(counted(m, quiet(), point).scans, 0LL);
  Model two = m;
  Objective second;
  second.name = "second";
  second.priority = -1;
  second.cols = {0};
  second.coefs = {1.0};
  two.objectives.push_back(second);
  CHECK_EQ(counted(two, quiet(), {}).scans, 0LL);
  Model sos = m;
  sos.sos.push_back({"s", 1, {0, 1}, {1.0, 2.0}});
  CHECK_EQ(counted(sos, quiet(), {}).scans, 0LL);
  SolverParams sp = quiet();
  sp.work_limit = 0;
  CHECK_EQ(counted(m, sp, {}).points, 0LL);
  sp = quiet();
  sp.time_limit = 0.0;
  CHECK_EQ(counted(m, sp, {}).points, 0LL);
  std::atomic<bool> interrupt{true};
  sp = quiet();
  sp.interrupt = &interrupt;
  CHECK_EQ(counted(m, sp, {}).points, 0LL);
  sp = quiet();
  sp.mem_limit_mb = 1;
  CHECK_EQ(counted(m, sp, {}).points, 0LL);
  // The work of a deterministic solve is the same twice.
  sp = quiet();
  const PairedPatternsCounts a = counted(m, sp, {}), b = counted(m, sp, {});
  CHECK_EQ(a.work, b.work);
  CHECK(a.work > 0);
}

// Permuting columns and rows changes neither the patterns nor the point's objective.
TEST(paired_patterns_permutations_agree) {
  const std::vector<Row> tmpl = resource_template(7, 5, 5, cap_for(7, 5, 5));  // filled exactly: 6
  REQUIRE(fits(tmpl, 7, 5));
  long long patterns = -1;
  for (unsigned s = 0; s < 6; ++s) {
    Gen g(7, 5, 5, tmpl);
    g.shuffle = s * 7919u;
    const Model m = g.model();
    const PairedPatternsReport r = run(problem(m), 1);
    REQUIRE(r.recognised);
    if (patterns < 0) patterns = r.patterns;
    CHECK_EQ(static_cast<long long>(r.patterns), patterns);
    REQUIRE(!r.x.empty());
    CHECK_EQ(r.objective, -35.0);
    CHECK(m.violation(r.x).max() == 0.0);
  }
}
