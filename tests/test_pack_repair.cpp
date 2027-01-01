// Tests for MILP_PACK_REPAIR (heuristics/pack_repair.hpp, T-0731; 2 by default since T-0802): the packing constructor
// against an exhaustive oracle, what it recognises, its limits, and that a point that does not hold leaves the search
// as it was.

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
#include "milp/heuristics/pack_repair.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/pattern_bound.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Sets the mode for a scope and takes the hooks away at its end.
struct ModeScope {
  explicit ModeScope(int mode) { set_pack_repair_mode(mode); }
  ~ModeScope() {
    set_pack_repair_mode(-1);
    pack_repair_hooks() = {};
  }
};

// A packing model as this test sees it: columns of items and bins, the rows built from it.
struct Pack {
  struct Col {
    std::vector<int> items;
    std::vector<std::pair<int, long long>> bins;
  };
  std::vector<long long> w;
  long long C = 10;
  int B = 2;
  std::vector<Col> cols;
  std::vector<int> chain;     // bins in the order y_k >= y_next (empty: none)
  bool opens_last = false;    // the open columns after the assignment columns
  bool chain_le = false;      // y_next - y_k <= 0 instead of y_k - y_next >= 0

  void add(int item, int bin) { cols.push_back({{item}, {{bin, w[item]}}}); }
  void add_all() {
    for (int i = 0; i < static_cast<int>(w.size()); ++i)
      for (int b = 0; b < B; ++b) add(i, b);
  }
  ModelBuilder builder() const {
    ModelBuilder m;
    std::vector<Index> item_row, cap_row, open(static_cast<size_t>(B), -1);
    for (size_t i = 0; i < w.size(); ++i) item_row.push_back(m.add_row("assign" + std::to_string(i), 1, 1));
    for (int b = 0; b < B; ++b) cap_row.push_back(m.add_row("cap" + std::to_string(b), -kInf, 0));
    auto opens = [&] {
      for (int b = 0; b < B; ++b) {
        open[b] = m.add_col("y" + std::to_string(b), 1, 0, 1, VarType::Binary);
        m.add_coef(cap_row[b], open[b], -static_cast<double>(C));
      }
    };
    if (!opens_last) opens();
    for (size_t c = 0; c < cols.size(); ++c) {
      const Index j = m.add_col("x" + std::to_string(c), 0, 0, 1, VarType::Binary);
      for (int i : cols[c].items) m.add_coef(item_row[i], j, 1);
      for (auto [b, v] : cols[c].bins) m.add_coef(cap_row[b], j, static_cast<double>(v));
    }
    if (opens_last) opens();
    for (size_t k = 0; k + 1 < chain.size(); ++k) {
      const Index r = m.add_row("chain" + std::to_string(k), chain_le ? -kInf : 0, chain_le ? 0 : kInf);
      m.add_coef(r, open[chain[k]], chain_le ? -1 : 1);
      m.add_coef(r, open[chain[k + 1]], chain_le ? 1 : -1);
    }
    return m;
  }
  Model model() const { return builder().build(); }

  // The fewest open bins of any point, by trying every column for the first item not covered yet; -1: infeasible.
  int optimum() const {
    const int n = static_cast<int>(w.size());
    std::vector<int> pos(static_cast<size_t>(B), 0);
    for (size_t k = 0; k < chain.size(); ++k) pos[chain[k]] = static_cast<int>(k);
    std::vector<char> covered(static_cast<size_t>(n), 0);
    std::vector<long long> load(static_cast<size_t>(B), 0);
    int best = -1;
    std::function<void(int)> rec = [&](int i) {
      while (i < n && covered[i]) ++i;
      if (i == n) {
        int open = 0;
        for (int b = 0; b < B; ++b) {
          if (load[b] > 0) open = chain.empty() ? open + 1 : std::max(open, pos[b] + 1);
        }
        if (best < 0 || open < best) best = open;
        return;
      }
      for (const Col& c : cols) {
        if (std::find(c.items.begin(), c.items.end(), i) == c.items.end()) continue;
        if (std::any_of(c.items.begin(), c.items.end(), [&](int k) { return covered[k] != 0; })) continue;
        for (int k : c.items) covered[k] = 1;
        bool fits = true;
        for (auto [b, v] : c.bins) load[b] += v, fits = fits && load[b] <= C;
        if (fits) rec(i + 1);
        for (auto [b, v] : c.bins) load[b] -= v;
        for (int k : c.items) covered[k] = 0;
      }
    };
    rec(0);
    return best;
  }
};

MipProblem problem(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

// Uniform in lo..hi, and a shuffle, from the generator's own numbers: std's distributions and std::shuffle draw
// otherwise in each standard library, and these instances are to be the same on every platform.
int draw(std::mt19937& rng, int lo, int hi) {
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}

template <class T>
void mix(std::vector<T>& v, std::mt19937& rng) {
  for (size_t k = v.size(); k > 1; --k) std::swap(v[k - 1], v[rng() % k]);
}

// A random tiny model: restricted choices, equal columns, shared columns, a chain in a random order.
Pack random_pack(std::mt19937& rng, bool full) {
  auto pick = [&](int lo, int hi) { return draw(rng, lo, hi); };
  Pack q;
  const int n = pick(2, full ? 8 : 6);
  q.B = pick(2, 4);
  q.C = pick(6, 20);
  for (int i = 0; i < n; ++i) q.w.push_back(pick(1, static_cast<int>(full ? (q.C + 1) / 2 + 1 : q.C)));
  const int density = full ? 100 : pick(0, 2) == 0 ? 100 : pick(40, 90);
  for (int i = 0; i < n; ++i) {
    for (int b = 0; b < q.B; ++b) {
      if (pick(1, 100) > density) continue;
      q.add(i, b);
      if (pick(1, 100) <= 15) q.add(i, b);
    }
  }
  if (!full) {
    for (int s = pick(0, 3); s > 0; --s) {
      const int i = pick(0, n - 1), k = pick(0, n - 1), b = pick(0, q.B - 1), c = pick(0, q.B - 1);
      if (i != k) q.cols.push_back({{i, k}, {{b, q.w[i] + q.w[k]}}});  // two items in one bin
      else if (b != c) q.cols.push_back({{i}, {{b, 1}, {c, q.w[i]}}});  // one item, room in two bins
    }
  }
  mix(q.cols, rng);
  if (pick(0, 1)) {
    q.chain.resize(static_cast<size_t>(q.B));
    std::iota(q.chain.begin(), q.chain.end(), 0);
    if (pick(0, 1)) mix(q.chain, rng);
  }
  q.opens_last = pick(0, 1) != 0;
  q.chain_le = pick(0, 1) != 0;
  return q;
}

// n items with weights 20..100 and bins of 150, the family of benchmarks/generators/families.py (its bound too large:
// as many bins as items / 2 + 2), so that a search has something to do.
Pack family(unsigned seed, int n, int bins, bool chain) {
  std::mt19937 rng(seed);
  Pack q;
  q.C = 150, q.B = bins;
  for (int i = 0; i < n; ++i) q.w.push_back(draw(rng, 20, 100));
  q.add_all();
  if (chain) {
    q.chain.resize(static_cast<size_t>(bins));
    std::iota(q.chain.begin(), q.chain.end(), 0);
  }
  return q;
}

// Best-fit decreasing needs three bins (9 + 8, 7 + 6 + 5, 5), the optimum is two (9 + 6 + 5, 8 + 7 + 5).
Pack improvable() {
  Pack q;
  q.C = 20, q.B = 4;
  q.w = {9, 8, 7, 6, 5, 5};
  q.add_all();
  return q;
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

PackRepairCounts minus(const PackRepairCounts& a, const PackRepairCounts& b) {
  PackRepairCounts d;
  d.scans = a.scans - b.scans, d.recognised = a.recognised - b.recognised, d.improved = a.improved - b.improved;
  d.exhausted = a.exhausted - b.exhausted, d.map_failures = a.map_failures - b.map_failures;
  d.invalid = a.invalid - b.invalid, d.points = a.points - b.points;
  d.lost = a.lost - b.lost, d.refused = a.refused - b.refused, d.accepted = a.accepted - b.accepted;
  return d;
}

}  // namespace

// Every point is a point of the model with no violation, and no better than the exhaustive optimum.
TEST(pack_repair_points_hold_tiny_models) {
  std::mt19937 rng(731);
  int points = 0, infeasible = 0, failed = 0, shared = 0, duplicates = 0, chains = 0;
  for (int t = 0; t < milp_test::sanitized_count(3000, 10); ++t) {
    const Pack q = random_pack(rng, false);
    const Model m = q.model();
    const MipProblem p = problem(m);
    const int opt = q.optimum();
    infeasible += opt < 0;
    double obj[3] = {0, kInf, kInf};
    for (int mode = 1; mode <= 2; ++mode) {
      const PackRepairReport r = pack_repair(p, mode);
      CHECK(r.recognised);
      CHECK_EQ(r.items, static_cast<Index>(q.w.size()));
      CHECK_EQ(r.bins, q.B);
      CHECK_EQ(r.chain, !q.chain.empty());
      CHECK_EQ(r.x.empty(), r.reason != nullptr);
      CHECK(!r.invalid);
      CHECK(mode == 2 || (r.repaired == 0 && r.expansions == 0));
      failed += r.mapping_failures;
      shared += r.shared > 0, duplicates += r.duplicates > 0, chains += r.chain;
      if (r.x.empty()) continue;
      ++points;
      obj[mode] = r.objective;
      CHECK(opt > 0);
      CHECK(r.objective >= opt);
      CHECK_EQ(m.violation(r.x).max(), 0.0);
      CHECK_EQ(m.objective_value(r.x), r.objective);
    }
    CHECK(obj[2] <= obj[1]);
  }
  CHECK(points > 100);
  CHECK(infeasible > 10);
  CHECK(failed > 100);
  CHECK(shared > 100);
  CHECK(duplicates > 100);
  CHECK(chains > 100);
}

// Every item in every bin: the point exists whenever the packs fit into the bins, and with at most four packs (so
// the repacking sees them all together) mode 2 saves a pack exactly where the optimum is below the greedy count.
TEST(pack_repair_full_choice_is_exact_on_few_packs) {
  std::mt19937 rng(7310);
  int improved = 0, kept = 0, too_many = 0;
  for (int t = 0; t < milp_test::sanitized_count(1500, 10); ++t) {
    const Pack q = random_pack(rng, true);
    const MipProblem p = problem(q.model());
    const PackRepairReport r1 = pack_repair(p, 1), r2 = pack_repair(p, 2);
    CHECK_EQ(r1.greedy, r2.greedy);
    if (r1.greedy > q.B) {
      CHECK(r1.x.empty());
      ++too_many;
    } else {
      REQUIRE(!r1.x.empty());
      CHECK_EQ(r1.objective, static_cast<double>(r1.greedy));
      const int opt = q.optimum();
      REQUIRE(!r2.x.empty());
      CHECK(!r2.exhausted);
      CHECK_EQ(r2.objective, static_cast<double>(std::max(opt, r1.greedy - 1)));
      ++(r2.repaired > 0 ? improved : kept);
    }
  }
  CHECK(improved > 0);
  CHECK(kept > 100);
  CHECK(too_many > 0);
}

// Items as heavy as a bin are packs of their own: there is a point exactly where the choices match the items to
// distinct bins, which is where the model is feasible.
TEST(pack_repair_matching_is_exact) {
  std::mt19937 rng(73100);
  int found = 0, none = 0;
  for (int t = 0; t < milp_test::sanitized_count(1500, 10); ++t) {
    auto pick = [&](int lo, int hi) { return draw(rng, lo, hi); };
    Pack q;
    q.C = 7, q.B = pick(2, 6);
    q.w.assign(static_cast<size_t>(pick(2, q.B)), 7);
    const int density = pick(20, 80);
    for (int i = 0; i < static_cast<int>(q.w.size()); ++i)
      for (int b = 0; b < q.B; ++b)
        if (pick(1, 100) <= density) q.add(i, b);
    if (pick(0, 2) == 0) {
      q.chain.resize(static_cast<size_t>(q.B));
      std::iota(q.chain.begin(), q.chain.end(), 0);
      mix(q.chain, rng);
    }
    const PackRepairReport r = pack_repair(problem(q.model()), 2);
    const int opt = q.optimum(), n = static_cast<int>(q.w.size());
    // With a chain the point has the first n bins open; the model may need later ones.
    CHECK_EQ(!r.x.empty(), opt == n);
    ++(r.x.empty() ? none : found);
  }
  std::printf("  %d models with a point, %d without\n", found, none);
  // Both outcomes in every sample (T-0889: the sanitizer build has 150 models).
  CHECK(found > milp_test::sanitized_count(100, 10));
  CHECK(none > milp_test::sanitized_count(100, 10));
}

TEST(pack_repair_two_packs_one_bin) {
  // Three bins, two packs whose only common bin is bin 1. The model is feasible by splitting the second pack.
  Pack q;
  q.C = 10, q.B = 3;
  q.w = {6, 4, 5, 5};
  for (int i = 0; i < 4; ++i) q.add(i, 1);
  q.add(2, 0), q.add(3, 2);
  CHECK_EQ(q.optimum(), 3);
  const PackRepairReport r = pack_repair(problem(q.model()), 2);
  CHECK(r.recognised);
  CHECK_EQ(r.greedy, 2);
  CHECK_EQ(r.edges, 2LL);
  CHECK_EQ(r.mapping_failures, 1);
  CHECK(r.x.empty());
  // Its failure proves nothing: the solve ends with the optimum.
  ModeScope mode(2);
  const SolveResult s = solve(q.model(), quiet());
  CHECK(s.status == Status::Optimal);
  CHECK_NEAR(s.objective, 3.0, 1e-9);
}

TEST(pack_repair_shared_columns_stay_free) {
  // Item 0 is packed only together with item 1: no choice for it, and the model is feasible.
  Pack q;
  q.C = 10, q.B = 2;
  q.w = {4, 5, 6};
  q.add(1, 0), q.add(2, 0), q.add(2, 1);
  q.cols.push_back({{0, 1}, {{0, 9}}});
  CHECK_EQ(q.optimum(), 2);
  const PackRepairReport r = pack_repair(problem(q.model()), 2);
  CHECK(r.recognised);
  CHECK_EQ(r.shared, 1);
  CHECK(r.x.empty());
  // A shared column cheaper than its items: the optimum uses it although the point does not.
  Pack c;
  c.C = 10, c.B = 2;
  c.w = {6, 6};
  c.add_all();
  c.cols.push_back({{0, 1}, {{0, 10}}});
  CHECK_EQ(c.optimum(), 1);
  const PackRepairReport rc = pack_repair(problem(c.model()), 2);
  CHECK_EQ(rc.objective, 2.0);
  ModeScope mode(2);
  SolveResult s = solve(q.model(), quiet());
  CHECK(s.status == Status::Optimal);
  CHECK_NEAR(s.objective, 2.0, 1e-9);
  s = solve(c.model(), quiet());
  CHECK(s.status == Status::Optimal);
  CHECK_NEAR(s.objective, 1.0, 1e-9);
}

// What the recogniser refuses, each by one change of a model it takes.
TEST(pack_repair_recognition_is_strict) {
  const Pack base = [] {
    Pack q = family(1, 8, 6, true);
    return q;
  }();
  REQUIRE(pack_repair(problem(base.model()), 2).recognised);
  auto refused = [&](const std::function<void(Model&)>& change) {
    Model m = base.model();
    change(m);
    const PackRepairReport r = pack_repair(problem(m), 2);
    return !r.recognised && r.reason != nullptr && r.x.empty();
  };
  auto coef = [](Model& m, Index row, Index col) -> double& {
    for (Index k = m.A.begin(col); k < m.A.end(col); ++k)
      if (m.A.index[k] == row) return m.A.value[k];
    REQUIRE(false);
    return m.A.value[0];
  };
  // Rows: 8 items, 6 capacities (8..13), 5 chain rows (14..18); columns: 6 opens, then item i in bin b at 6 + 6 i + b.
  CHECK(!refused([](Model&) {}));
  CHECK(refused([](Model& m) { m.obj[0] = 2; }));
  CHECK(refused([](Model& m) { m.obj[7] = 1e-9; }));
  CHECK(refused([](Model& m) { m.obj_offset = 1; }));
  CHECK(refused([](Model& m) { m.sense = ObjSense::Maximize; }));
  CHECK(refused([](Model& m) { m.col_type[7] = VarType::Continuous; }));
  CHECK(refused([](Model& m) { m.col_type[7] = VarType::Integer, m.col_ub[7] = 2; }));
  CHECK(refused([](Model& m) { m.col_lb[7] = 1; }));
  CHECK(refused([](Model& m) { m.col_ub[0] = 0; }));
  CHECK(refused([](Model& m) { m.row_lb[0] = -kInf; }));
  CHECK(refused([](Model& m) { m.row_lb[0] = m.row_ub[0] = 2; }));
  CHECK(refused([](Model& m) { m.row_ub[8] = 1; }));
  CHECK(refused([](Model& m) { m.row_ub[8] = 1e-9; }));
  CHECK(refused([](Model& m) { m.row_lb[8] = -1000; }));
  CHECK(refused([](Model& m) { m.row_lb[8] = m.row_ub[8]; }));
  CHECK(refused([&](Model& m) { coef(m, 0, 6) = 2; }));
  CHECK(refused([&](Model& m) { coef(m, 8, 0) = -151; }));    // another capacity
  CHECK(refused([&](Model& m) { coef(m, 8, 0) = -150.5; }));
  CHECK(refused([&](Model& m) { coef(m, 8, 0) = 150; }));
  CHECK(refused([&](Model& m) { coef(m, 8, 6) += 1; }));      // an item with two weights
  CHECK(refused([&](Model& m) { coef(m, 8, 6) += 0.5; }));
  CHECK(refused([&](Model& m) { coef(m, 8, 6) = -coef(m, 8, 6); }));
  CHECK(refused([&](Model& m) { coef(m, 14, 0) = 2; }));      // y_0 + y_0 >= y_1
  CHECK(refused([&](Model& m) { std::swap(coef(m, 14, 0), coef(m, 14, 1)); }));  // y_1 >= y_0 and y_1 >= y_2
  CHECK(refused([](Model& m) { m.row_lb[14] = -kInf, m.row_ub[14] = 0; }));       // the same by its side
  // Rows more or less: a step of the chain missing or twice, a row of another kind.
  auto with = [&](const std::function<void(ModelBuilder&, Index row)>& add, const Pack& q, double lb, double ub) {
    ModelBuilder b = q.builder();
    const Index r = b.add_row("extra", lb, ub);
    add(b, r);
    return pack_repair(problem(b.build()), 2).recognised;
  };
  Pack part = base, none = base;
  part.chain.pop_back();
  none.chain.clear();
  CHECK(!pack_repair(problem(part.model()), 2).recognised);
  {
    Model m = base.model();
    coef(m, 8, 6) += 1;  // two weights: found in the tables only
    const PackRepairReport r = pack_repair(problem(m), 2);
    CHECK(!r.recognised && !r.early);
    CHECK(r.scratch_bytes > 0);
  }
  CHECK(pack_repair(problem(none.model()), 2).recognised);
  auto step = [](Index from, Index to) {
    return [=](ModelBuilder& b, Index r) { b.add_coef(r, from, 1), b.add_coef(r, to, -1); };
  };
  CHECK(with(step(4, 5), part, 0, kInf));    // the whole chain again
  CHECK(!with(step(3, 4), part, 0, kInf));   // the same step twice
  CHECK(!with(step(3, 5), part, 0, kInf));   // a branch
  CHECK(!with(step(4, 0), part, 0, kInf));   // a cycle, one bin outside it
  CHECK(!with(step(4, 5), base, 0, kInf));   // one row too many
  CHECK(!with([](ModelBuilder& b, Index r) { b.add_coef(r, 6, 1), b.add_coef(r, 13, 1); }, none, -kInf, 1));  // a conflict
  CHECK(!with([](ModelBuilder& b, Index r) { b.add_coef(r, 6, 1), b.add_coef(r, 0, -1); }, part, -kInf, 0));  // x <= y
  // A chain row with an assignment column in it.
  CHECK(!with([](ModelBuilder& b, Index r) { b.add_coef(r, 5, 1), b.add_coef(r, 4, -1), b.add_coef(r, 6, 1); }, part,
              -kInf, 0));
  // Sizes.
  PackRepairLimits lim;
  const MipProblem p = problem(base.model());
  lim.max_items = 7;
  CHECK(!pack_repair(p, 2, lim).recognised);
  lim = {}, lim.max_bins = 5;
  CHECK(!pack_repair(p, 2, lim).recognised);
  lim = {}, lim.max_cols = p.num_cols() - 1;
  CHECK(!pack_repair(p, 2, lim).recognised);
  CHECK_EQ(pack_repair(p, 2, lim).scan_work, 0LL);
  CHECK(pack_repair(p, 2, lim).early);
  CHECK_EQ(pack_repair(p, 2, lim).scratch_bytes, 0LL);
  lim = {}, lim.max_nnz = p.A.nnz() - 1;
  CHECK(!pack_repair(p, 2, lim).recognised);
  lim = {}, lim.max_rows = p.num_rows() - 1;
  CHECK(!pack_repair(p, 2, lim).recognised);
}

TEST(pack_repair_improves_greedy) {
  const Pack q = improvable();
  REQUIRE(q.optimum() == 2);
  const MipProblem p = problem(q.model());
  const PackRepairReport r1 = pack_repair(p, 1), r2 = pack_repair(p, 2);
  CHECK_EQ(r1.objective, 3.0);
  CHECK_EQ(r1.groups, 0);
  CHECK_EQ(r2.greedy, 3);
  CHECK_EQ(r2.repaired, 2);
  CHECK_EQ(r2.objective, 2.0);
  CHECK(r2.expansions > 0);
  // The repaired packs have no bins: the greedy ones are tried once. Bins 2 and 3 take everything but item 0 (9),
  // bin 0 items 0 and 1 (9 + 8) only, so 9 + 6 + 5 has no bin.
  Pack c = q;
  c.cols.clear();
  for (int i = 0; i < 6; ++i)
    for (int b = 0; b < 4; ++b)
      if (b == 0 ? i <= 1 : b != 1 && i != 0) c.add(i, b);
  const PackRepairReport r = pack_repair(problem(c.model()), 2);
  CHECK_EQ(r.repaired, 2);
  CHECK_EQ(r.mappings, 2);
  CHECK_EQ(r.mapping_failures, 1);
  CHECK_EQ(r.objective, 3.0);
}

// The limits: of the repacking (the greedy packs stay), of the matching, and the solve's at every poll.
TEST(pack_repair_limits) {
  const MipProblem p = problem(improvable().model());
  PackRepairLimits lim;
  lim.max_expansions = 3;
  PackRepairReport r = pack_repair(p, 2, lim);
  CHECK(r.exhausted);
  CHECK(!r.match_limited);
  CHECK_EQ(r.expansions, 3LL);
  CHECK_EQ(r.repaired, 0);
  CHECK_EQ(r.objective, 3.0);
  lim = {}, lim.max_group = 2;  // the two lightest do not fit into one
  r = pack_repair(p, 2, lim);
  CHECK_EQ(r.groups, 0);
  CHECK_EQ(r.objective, 3.0);
  lim = {}, lim.max_match_steps = 1;
  r = pack_repair(p, 2, lim);
  CHECK_EQ(r.mapping_failures, 2);
  CHECK(r.match_limited && !r.exhausted);
  CHECK(r.x.empty());
  // A packing with a long repacking and a long matching: even weights in odd bins leave room that no item takes, so
  // the totals promise a pack less than there is. Stopped at each poll (one every few thousand steps).
  const Pack big = [] {
    Pack q;
    std::mt19937 rng(5);
    q.C = 151, q.B = 150;
    for (int i = 0; i < 200; ++i) q.w.push_back(2 * draw(rng, 17, 37));
    q.add_all();
    return q;
  }();
  const MipProblem pb = problem(big.model());
  const PackRepairReport all = pack_repair(pb, 2);
  REQUIRE(!all.x.empty());
  int polls = 0, in_repacking = 0, in_matching = 0;
  lim = {}, lim.stop = [&](long long) { return ++polls, false; };
  CHECK_EQ(pack_repair(pb, 2, lim).objective, all.objective);
  REQUIRE(polls > 3);
  for (int at = 1; at <= polls; ++at) {
    int k = 0;
    long long last = 0;
    lim.stop = [&](long long work) {
      CHECK(work >= last);
      last = work;
      return ++k >= at;
    };
    r = pack_repair(pb, 2, lim);
    CHECK_EQ(k, at);  // not asked again: it gave up at once
    CHECK(r.x.empty());
    CHECK(r.reason != nullptr);
    CHECK(!r.invalid);
    in_repacking += r.expansions > 0 && r.mappings == 0;
    in_matching += r.mappings > 0;
  }
  CHECK(in_repacking > 0);
  CHECK(in_matching > 0);
}

TEST(pack_repair_integer_check) {
  const Pack q = improvable();
  const Model m = q.model();
  const MipProblem p = problem(m);
  const PackRepairReport r = pack_repair(p, 2);
  REQUIRE(!r.x.empty());
  long long obj = 0;
  CHECK(integer_point_holds(p, r.x, &obj));
  CHECK_EQ(obj, 2LL);
  // Every single flip of a column breaks a row, except closing nothing: an open bin more holds (its objective differs).
  for (Index j = 0; j < p.num_cols(); ++j) {
    std::vector<double> x = r.x;
    x[j] = 1.0 - x[j];
    CHECK_EQ(integer_point_holds(p, x, &obj), m.violation(x).max() == 0.0);
    CHECK_EQ(candidate_fault(p, x, 2.0) == nullptr, false);
    x[j] = 0.5;
    CHECK(!integer_point_holds(p, x, &obj));
    x[j] = std::nan("");
    CHECK(!integer_point_holds(p, x, &obj));
    CHECK(candidate_fault(p, x, 2.0) != nullptr);
  }
  CHECK(candidate_fault(p, r.x, 2.0) == nullptr);
  CHECK(candidate_fault(p, r.x, 1.0) != nullptr);
  CHECK(candidate_fault(p, std::vector<double>(3, 0.0), 2.0) != nullptr);
  // Sums that would leave 64 bits are refused, not wrapped.
  ModelBuilder b;
  const Index row = b.add_row("r", -kInf, 5);
  for (int k = 0; k < 8; ++k) b.add_coef(row, b.add_col("x" + std::to_string(k), 0, 0, 4e6, VarType::Integer), 1e12);
  const MipProblem big = problem(b.build());
  CHECK(!integer_point_holds(big, std::vector<double>(8, 4e6), &obj));
  CHECK(integer_point_holds(big, std::vector<double>(8, 0.0), &obj));
}

// The solves with the switch at 0, 1 and 2 agree with the exhaustive optimum, also where the point is not the optimum,
// where there is none and where the model is infeasible. MILP_FUZZ_ITERS / MILP_FUZZ_SEED: longer runs.
TEST(pack_repair_solves_match_the_oracle) {
  const char* it_env = std::getenv("MILP_FUZZ_ITERS");
  const char* seed_env = std::getenv("MILP_FUZZ_SEED");
  const int iters = it_env ? std::atoi(it_env) : milp_test::sanitized_count(150, 5);
  std::mt19937 rng(seed_env ? static_cast<unsigned>(std::atoi(seed_env)) : 7311u);
  const PackRepairCounts all0 = pack_repair_counts();
  int accepted = 0, infeasible = 0;
  for (int t = 0; t < iters; ++t) {
    const Pack q = random_pack(rng, t % 3 == 0);
    const Model m = q.model();
    const int opt = q.optimum();
    for (int mode = 0; mode <= 2; ++mode) {
      ModeScope scope(mode);
      const PackRepairCounts c0 = pack_repair_counts();
      SolverParams sp = quiet();
      sp.presolve = t % 4 != 1;
      const SolveResult r = solve(m, sp);
      const PackRepairCounts c = minus(pack_repair_counts(), c0);
      CHECK_EQ(c.scans, mode > 0 ? 1LL : 0LL);
      CHECK(c.accepted + c.refused + c.lost <= c.points);  // fewer: presolve solved the model
      accepted += static_cast<int>(c.accepted);
      if (opt < 0) {
        CHECK(r.status == Status::Infeasible);
        ++infeasible;
      } else {
        CHECK(r.status == Status::Optimal);
        REQUIRE(r.has_solution);
        CHECK_NEAR(r.objective, static_cast<double>(opt), 1e-9);
        CHECK(m.violation(r.x).max() <= 1e-6);
      }
    }
  }
  const PackRepairCounts all = minus(pack_repair_counts(), all0);
  if (it_env) {
    std::printf("  %d models, %d solves of infeasible ones; %lld scans, %lld recognised, %lld repacked, %lld matchings "
                "failed, %lld points offered: %lld lost, %lld not taken, %lld taken\n",
                iters, infeasible, all.scans, all.recognised, all.improved, all.map_failures, all.points, all.lost,
                all.refused, all.accepted);
  }
  CHECK(accepted > 10);
  CHECK(infeasible > 0);
  CHECK_EQ(all.invalid, 0LL);
}

// A corrupted point, whether refused against the model or lost in the searched problem, leaves the solve as without the
// switch: no cutoff, no fixing. The corrupted points have fewer open bins than the optimum (a cutoff from their
// objective would end the solve without a solution), or hold the model with another objective than claimed.
// Without the pattern bound (on by default since T-1325): it makes its own point only where this one left none, so the
// solve without the switch would hold that point and the solves with a point lost later would not.
TEST(pack_repair_corrupted_points_change_nothing) {
  struct NoPattern {
    NoPattern() { set_pattern_bound_mode(0); }
    ~NoPattern() { set_pattern_bound_mode(-1); }
  } no_pattern;
  const Pack q = family(2, 14, 9, false);
  const Model m = q.model();
  SolveResult off;
  {
    ModeScope scope(0);
    off = solve(m, quiet());
    REQUIRE(off.status == Status::Optimal);
    REQUIRE(off.stats.lp_iterations > 0);
  }
  auto same = [&](const SolveResult& r) {
    CHECK(r.status == off.status);
    CHECK_EQ(r.objective, off.objective);
    CHECK_EQ(r.bound, off.bound);
    CHECK_EQ(r.stats.nodes, off.stats.nodes);
    CHECK_EQ(r.stats.lp_iterations, off.stats.lp_iterations);
    CHECK(r.x == off.x);
  };
  const std::vector<std::function<void(std::vector<double>&)>> corrupt = {
      [](std::vector<double>& x) { std::fill(x.begin(), x.end(), 0.0); },                       // nothing packed
      [](std::vector<double>& x) { *std::find(x.begin(), x.end(), 1.0) = 0.0; },                // a bin closed
      [](std::vector<double>& x) { *std::find(x.begin(), x.end(), 1.0) = 0.5; },                // half open
      [](std::vector<double>& x) { *std::find(x.begin(), x.end(), 1.0) = std::nan(""); },
      [](std::vector<double>& x) { *(std::find(x.rbegin(), x.rend(), 1.0)) = 0.0; },            // an item left out
      [](std::vector<double>& x) { *std::find(x.begin(), x.end(), 0.0) = 1.0; },                // an open bin more
      [](std::vector<double>& x) { x.pop_back(); },
  };
  for (size_t k = 0; k < corrupt.size(); ++k) {
    for (int where = 0; where < 2; ++where) {
      if (where == 0 && k + 1 == corrupt.size()) continue;  // a point of the wrong size cannot come from the constructor
      ModeScope scope(2);
      (where == 0 ? pack_repair_hooks().constructed : pack_repair_hooks().projected) = corrupt[k];
      const PackRepairCounts c0 = pack_repair_counts();
      const SolveResult r = solve(m, quiet());
      const PackRepairCounts c = minus(pack_repair_counts(), c0);
      same(r);
      CHECK_EQ(c.scans, 1LL);
      CHECK_EQ(c.accepted, 0LL);
      CHECK_EQ(c.refused, 0LL);
      CHECK_EQ(c.invalid, where == 0 ? 1LL : 0LL);
      CHECK_EQ(c.points, where == 0 ? 0LL : 1LL);
      CHECK_EQ(c.lost, where == 0 ? 0LL : 1LL);
    }
  }
  // The point itself is taken.
  ModeScope scope(2);
  const PackRepairCounts c0 = pack_repair_counts();
  const SolveResult r = solve(m, quiet());
  const PackRepairCounts c = minus(pack_repair_counts(), c0);
  CHECK_EQ(c.points, 1LL);
  CHECK_EQ(c.accepted, 1LL);
  CHECK(r.status == Status::Optimal);
  CHECK_EQ(r.objective, off.objective);
}

// The same on the search itself: a candidate that does not hold, with claims below the optimum. On instances whose
// search branches: a cutoff taken from the claim 1 (tried by hand) ends these at the root, the second with 10 for the
// optimum 9. A claim just below the optimum is no such control: the next incumbent replaces its cutoff.
TEST(pack_repair_candidate_sets_no_cutoff) {
  const std::pair<unsigned, int> cases[] = {{2, 14}, {5, 22}};
  for (const auto& [seed, n] : cases) {
    const Pack q = family(seed, n, n / 2 + 2, false);
    const MipProblem p = problem(q.model());
    const PackRepairReport pr = pack_repair(p, 2);
    REQUIRE(!pr.x.empty());
    Logger log(0);
    auto run = [&](const std::vector<double>& x, double obj) {
      Timer timer;
      SearchOptions o;
      o.candidate = x;
      o.candidate_objective = obj;
      return branch_and_bound(p, quiet(), log, timer, o);
    };
    const MipResult off = run({}, kInf);
    REQUIRE(off.status == Status::Optimal);
    CHECK(off.lp_iterations > 100);
    auto same = [&](const MipResult& r) {
      CHECK(r.status == off.status);
      CHECK_EQ(r.objective, off.objective);
      CHECK_EQ(r.bound, off.bound);
      CHECK_EQ(r.nodes, off.nodes);
      CHECK_EQ(r.lp_iterations, off.lp_iterations);
      CHECK(r.x == off.x);
    };
    std::vector<double> bad = pr.x;
    *std::find(bad.begin(), bad.end(), 1.0) = 0.0;
    for (const double obj : {p.objective(bad), 1.0, off.objective, -1e9}) same(run(bad, obj));
    same(run(pr.x, 1.0));  // a good point with a wrong claim
    const MipResult good = run(pr.x, pr.objective);
    CHECK(good.status == Status::Optimal);
    CHECK_EQ(good.objective, off.objective);
  }
}

// Equal columns: presolve keeps one of them and fixes the others at 0. The point takes the one that stays, else it
// would be lost (as every point of a model with equal columns was at first).
TEST(pack_repair_point_survives_equal_columns) {
  Pack q = family(5, 22, 13, false);
  const std::vector<Pack::Col> once = q.cols;
  for (int copies = 2; copies <= 3; ++copies) {
    q.cols.insert(q.cols.end(), once.begin(), once.end());
    ModeScope scope(2);
    const PackRepairCounts c0 = pack_repair_counts();
    const SolveResult r = solve(q.model(), quiet());
    const PackRepairCounts c = minus(pack_repair_counts(), c0);
    CHECK(r.status == Status::Optimal);
    CHECK_EQ(r.objective, 9.0);
    CHECK_EQ(c.points, 1LL);
    CHECK_EQ(c.lost, 0LL);
    CHECK_EQ(c.accepted, 1LL);
  }
}

// Nothing set is 2 (T-0802). The environment is read once per process; tests/cli/test_regressions.py has the solves with
// nothing set and with 0 (test_detector_line_of_pack_repair).
TEST(pack_repair_default) {
  const char* v = std::getenv("MILP_PACK_REPAIR");
  if (v && *v) return;  // run with the switch set
  CHECK_EQ(pack_repair_mode(), 2);
  const Pack q = improvable();
  const PackRepairCounts c0 = pack_repair_counts();
  const SolveResult r = solve(q.model(), quiet());
  const PackRepairCounts c = minus(pack_repair_counts(), c0);
  CHECK(r.status == Status::Optimal);
  CHECK_EQ(r.objective, 2.0);
  CHECK_EQ(c.recognised, 1LL);
  CHECK_EQ(c.improved, 1LL);  // repacked: mode 2's step
}

// Where it does not run: a user start, several objectives, logical constraints; and at the limits.
TEST(pack_repair_runs_once_on_the_callers_model) {
  const Pack q = family(6, 12, 10, true);
  const Model m = q.model();
  ModeScope scope(2);
  auto counted = [&](const Model& model, const SolverParams& sp, const std::vector<double>& start) {
    const PackRepairCounts c0 = pack_repair_counts();
    const SolveResult r = solve(model, sp, start);
    CHECK(!r.has_solution || model.violation(r.x).max() <= 1e-6);
    return minus(pack_repair_counts(), c0);
  };
  PackRepairCounts c = counted(m, quiet(), {});
  CHECK_EQ(c.scans, 1LL);
  CHECK_EQ(c.points, 1LL);
  const std::vector<double> point = pack_repair(problem(m), 2).x;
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
  sos.sos.push_back({"s", 1, {6, 7}, {1.0, 2.0}});
  CHECK_EQ(counted(sos, quiet(), {}).scans, 0LL);
  // Nothing left of a limit: no point, and no harm.
  SolverParams sp = quiet();
  sp.work_limit = 0;
  c = counted(m, sp, {});
  CHECK_EQ(c.points, 0LL);
  sp = quiet();
  sp.time_limit = 0.0;
  c = counted(m, sp, {});
  CHECK_EQ(c.points, 0LL);
  std::atomic<bool> interrupt{true};
  sp = quiet();
  sp.interrupt = &interrupt;
  c = counted(m, sp, {});
  CHECK_EQ(c.points, 0LL);
  sp = quiet();
  sp.mem_limit_mb = 1;
  c = counted(m, sp, {});
  CHECK_EQ(c.points, 0LL);
  // A race of searches is offered it once.
  sp = quiet();
  sp.deterministic = false;
  sp.threads = 2;
  sp.racing = 2;
  c = counted(m, sp, {});
  CHECK_EQ(c.points, 1LL);
  CHECK_EQ(c.lost + c.refused + c.accepted, 1LL);
}

// The callback gets the point as any incumbent: in the model's columns, valid, and it may stop the solve there.
TEST(pack_repair_point_reaches_the_callback) {
  const Pack q = family(7, 16, 12, false);
  const Model m = q.model();
  ModeScope scope(2);
  SolverParams sp = quiet();
  int calls = 0;
  double first = kInf;
  sp.on_incumbent = [&](const std::vector<double>& x, double objective, double bound) {
    if (++calls == 1) first = objective;
    CHECK(m.violation(x).max() <= 1e-9);
    CHECK_EQ(m.objective_value(x), objective);
    CHECK(bound <= objective);
    return true;
  };
  const SolveResult r = solve(m, sp);
  CHECK_EQ(first, pack_repair(problem(m), 2).objective);
  CHECK(r.has_solution);
  CHECK_EQ(r.objective, first);
}
