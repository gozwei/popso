// MILP_PARITY_FIX (T-0737; on by default since T-0898): binaries that integer equations decide modulo two
// (presolve/parity_fix.hpp). Tiny systems against every integer point they have, the shapes it must leave alone, its
// limits, and the solver around it.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/presolve/parity_fix.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Terms = std::vector<std::pair<int, double>>;

// A model by its columns and rows, so that a test can permute, mutate and enumerate it.
struct Sys {
  struct Col {
    double cost = 0.0, lb = 0.0, ub = 1.0;
    bool integer = true;
  };
  struct Row {
    double lb = 0.0, ub = 0.0;
    Terms a;
  };
  std::vector<Col> cols;
  std::vector<Row> rows;

  int col(double cost, double lb, double ub, bool integer = true) {
    cols.push_back({cost, lb, ub, integer});
    return static_cast<int>(cols.size()) - 1;
  }
  int binary(double cost = 1.0) { return col(cost, 0.0, 1.0); }
  int row(double lb, double ub, Terms a) {
    rows.push_back({lb, ub, std::move(a)});
    return static_cast<int>(rows.size()) - 1;
  }
  // sum of the columns `on` at +1, with y of its own at `coef`: = b.
  int parity(const std::vector<int>& on, double b, double coef = -2.0, double ylb = -50.0, double yub = 50.0) {
    Terms a;
    for (int j : on) a.push_back({j, 1.0});
    a.push_back({col(0.0, ylb, yub), coef});
    return row(b, b, std::move(a));
  }
  Model model() const {
    ModelBuilder b;
    for (size_t j = 0; j < cols.size(); ++j) {
      b.add_col("c" + std::to_string(j), cols[j].cost, cols[j].lb, cols[j].ub,
                cols[j].integer ? VarType::Integer : VarType::Continuous);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      b.add_row("r" + std::to_string(i), rows[i].lb, rows[i].ub);
      for (const auto& [j, v] : rows[i].a) b.add_coef(static_cast<Index>(i), j, v);
    }
    return b.build();
  }
};

MipProblem problem(const Sys& s) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(s.model(), &p));
  return p;
}

ParityFixResult run(const Sys& s, ParityFixOptions o = {}) {
  o.witnesses = true;
  return parity_fix(problem(s), o);
}

long long count(const ParityFixResult& r, ParityOutcome o) {
  return std::count_if(r.components.begin(), r.components.end(), [o](const ParityComponent& c) { return c.outcome == o; });
}

// Every feasible point of a system whose integer columns have small ranges, and whose continuous columns (one per row at
// most, in that row only) take the value the equation leaves them. f(point).
template <class F>
void enumerate(const Sys& s, F&& f) {
  std::vector<double> x(s.cols.size(), 0.0);
  // The columns that a row decides: in one row, an equation, the last of them there.
  std::vector<int> by(s.cols.size(), -1), uses(s.cols.size(), 0);
  for (const Sys::Row& r : s.rows) {
    for (const auto& [j, v] : r.a) ++uses[j];
  }
  std::vector<int> own(s.rows.size(), -1);
  for (size_t i = 0; i < s.rows.size(); ++i) {
    if (s.rows[i].lb != s.rows[i].ub) continue;
    for (const auto& [j, v] : s.rows[i].a) {
      if (uses[j] == 1 && std::abs(v) == 2.0) own[i] = j;
    }
    if (own[i] >= 0) by[own[i]] = static_cast<int>(i);
  }
  std::vector<int> free;
  for (size_t j = 0; j < s.cols.size(); ++j) {
    if (by[j] < 0) {
      REQUIRE(s.cols[j].integer);
      free.push_back(static_cast<int>(j));
      x[j] = s.cols[j].lb;
    }
  }
  for (;;) {
    bool ok = true;
    for (size_t i = 0; i < s.rows.size() && ok; ++i) {
      double sum = 0.0, coef = 0.0;
      for (const auto& [j, v] : s.rows[i].a) j == own[i] ? coef = v : sum += v * x[j];
      if (own[i] < 0) {
        ok = s.rows[i].lb <= sum && sum <= s.rows[i].ub;
        continue;
      }
      const Sys::Col& c = s.cols[own[i]];
      const double y = (s.rows[i].lb - sum) / coef;  // halves of small integers: exact
      x[own[i]] = y;
      ok = c.lb <= y && y <= c.ub && (!c.integer || y == std::floor(y));
    }
    if (ok) f(x);
    size_t k = 0;
    while (k < free.size() && x[free[k]] == s.cols[free[k]].ub) {
      x[free[k]] = s.cols[free[k]].lb;
      ++k;
    }
    if (k == free.size()) return;
    x[free[k]] += 1.0;
  }
}

// A random system of up to 8 binaries in 1 to 3 blocks: parity equations (signed, odd and negative sides, narrow bounds
// on their y), redundant and contradicting ones, rows without binaries or without a y, a shared y, a continuous y.
Sys random_system(std::mt19937& rng) {
  auto pick = [&rng](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  auto sign = [&] { return pick(0, 1) ? 1.0 : -1.0; };
  Sys s;
  const int n = pick(4, 8), blocks = pick(1, 3);
  std::vector<double> plant;
  for (int j = 0; j < n; ++j) {
    s.binary(pick(-3, 5));
    plant.push_back(pick(0, 1));
  }
  std::vector<std::vector<int>> block(blocks);
  for (int j = 0; j < n; ++j) block[pick(0, blocks - 1)].push_back(j);
  const bool consistent = pick(0, 5) > 0;
  const int odd_one = pick(0, 9);  // what one row of some systems has wrong
  bool did = false;
  for (const std::vector<int>& on : block) {
    if (on.empty()) continue;
    const int rows = std::max(1, static_cast<int>(on.size()) + pick(-1, 2));
    for (int q = 0; q < rows; ++q) {
      Terms a;
      double sum = 0.0;
      for (int j : on) {
        if (pick(0, 2) == 0) continue;
        a.push_back({j, sign()});
        sum += a.back().second * plant[j];
      }
      const double b = sum + 2.0 * pick(-3, 3) + (!consistent && pick(0, 3) == 0 ? 1.0 : 0.0);
      const double coef = 2.0 * sign(), y = std::floor((b - sum) / coef);
      const int room = pick(0, 3);  // the bounds of y: often tight about the planted point
      const bool wrong = !did && odd_one < 4 && !a.empty() && pick(0, 2) == 0;
      did = did || wrong;
      const int c = s.col(pick(-1, 1), y - pick(0, room), y + pick(0, room), !(wrong && odd_one == 0));
      a.push_back({c, coef});
      const int r = s.row(b, b, a);
      if (wrong && odd_one == 1) s.rows[r].ub += 1.0;  // a range
      if (wrong && odd_one == 2) s.rows[r].a.pop_back();  // no y
      if (wrong && odd_one == 3) s.row(-30.0, 30.0, {{c, 1.0}, {on[0], 1.0}});  // y used twice
    }
  }
  if (pick(0, 2) == 0) s.row(0.0, n, [&] { Terms a; for (int j = 0; j < n; ++j) a.push_back({j, 1.0}); return a; }());
  return s;
}

// The same system with its columns and rows in another order: position of old column j in to[j].
Sys permuted(const Sys& s, std::mt19937& rng, std::vector<int>* to = nullptr) {
  std::vector<int> at(s.cols.size()), order(s.rows.size());
  std::iota(at.begin(), at.end(), 0);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(at.begin(), at.end(), rng);
  std::shuffle(order.begin(), order.end(), rng);
  Sys t;
  t.cols.resize(s.cols.size());
  for (size_t j = 0; j < s.cols.size(); ++j) t.cols[at[j]] = s.cols[j];
  for (int i : order) {
    t.rows.push_back(s.rows[i]);
    for (auto& [j, v] : t.rows.back().a) j = at[j];
    std::shuffle(t.rows.back().a.begin(), t.rows.back().a.end(), rng);
  }
  if (to) *to = at;
  return t;
}

ParityFixOptions small() {
  ParityFixOptions o;
  o.min_rows = o.min_binaries = 1;
  return o;
}

// What a brute force over the binaries of the eligible rows says each component is: how many assignments meet its
// equations modulo two.
struct Parity {
  std::vector<int> bin;
  std::vector<std::pair<unsigned, int>> eq;  // mask over bin, side
  long long solutions() const {
    long long c = 0;
    for (unsigned z = 0; z < (1U << bin.size()); ++z) {
      c += std::all_of(eq.begin(), eq.end(), [z](const auto& e) { return (std::popcount(z & e.first) & 1) == e.second; });
    }
    return c;
  }
};

// Lights-out on an n by n grid: a cell and its neighbours, minus twice a y of its own, is 0 or -1 as `plant` says.
Sys grid(int n, const std::vector<int>& plant) {
  Sys s;
  for (int k = 0; k < n * n; ++k) s.binary();
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      std::vector<int> on{r * n + c};
      if (r > 0) on.push_back((r - 1) * n + c);
      if (r + 1 < n) on.push_back((r + 1) * n + c);
      if (c > 0) on.push_back(r * n + c - 1);
      if (c + 1 < n) on.push_back(r * n + c + 1);
      int sum = 0;
      for (int j : on) sum += plant[j];
      s.parity(on, sum % 2 ? -1.0 : 0.0, -2.0, 0.0, kInf);
    }
  }
  return s;
}

std::vector<int> bits(int count, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<int> b(count);
  for (int& v : b) v = static_cast<int>(rng() & 1U);
  return b;
}

SolverParams quiet(unsigned seed = 1) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.seed = seed;
  p.time_limit = 60.0;
  return p;
}

}  // namespace

// Every fixing holds in every feasible point of the system, and a component's outcome is the one a brute force gives it.
// The control: with one step of the proof left out (ParityFixOptions::broken) the same systems show wrong fixings.
TEST(parity_fix_enumeration) {
  long long fixed = 0, points = 0, systems = 0, outcome[kParityOutcomes] = {}, wrong[4] = {};
  for (int it = 0; it < 3000; ++it) {
    std::mt19937 rng(7370000u + static_cast<unsigned>(it));
    const Sys s = random_system(rng);
    std::vector<std::vector<double>> feasible;
    enumerate(s, [&](const std::vector<double>& x) { feasible.push_back(x); });
    for (int broken = 0; broken < 4; ++broken) {
      ParityFixOptions o = small();
      o.broken = broken;
      const ParityFixResult r = run(s, o);
      long long bad = 0;
      for (const auto& [j, v] : r.fixed) {
        bad += std::any_of(feasible.begin(), feasible.end(), [&](const std::vector<double>& x) { return x[j] != v; });
      }
      wrong[broken] += bad > 0;
      if (broken) continue;
      CHECK_EQ(bad, 0);
      systems += !r.fixed.empty() && !feasible.empty();
      fixed += static_cast<long long>(r.fixed.size());
      points += static_cast<long long>(feasible.size());
      for (const ParityComponent& c : r.components) ++outcome[static_cast<int>(c.outcome)];
      REQUIRE(r.witness.size() == r.fixed.size());
      for (size_t k = 0; k < r.fixed.size(); ++k) {  // the witness' rows sum to the one binary and its value, modulo two
        std::vector<int> sum(s.cols.size(), 0);
        long long side = 0;
        for (Index i : r.witness[k]) {
          side += static_cast<long long>(s.rows[i].lb);
          for (const auto& [j, v] : s.rows[i].a) sum[j] += static_cast<int>(v);
        }
        for (size_t j = 0; j < sum.size(); ++j) {
          CHECK_EQ(sum[j] % 2 != 0, static_cast<Index>(j) == r.fixed[k].first);
        }
        CHECK_EQ(side % 2 != 0, r.fixed[k].second == 1.0);
      }
    }
  }
  std::printf("  %lld systems with fixings and a point, %lld fixings, %lld points; wrong with a broken step: %lld %lld %lld\n",
              systems, fixed, points, wrong[1], wrong[2], wrong[3]);
  CHECK(systems > 300);
  CHECK(outcome[static_cast<int>(ParityOutcome::Fixed)] > 300);
  CHECK(outcome[static_cast<int>(ParityOutcome::Underdetermined)] > 100);
  CHECK(outcome[static_cast<int>(ParityOutcome::Deficient)] > 100);
  CHECK(outcome[static_cast<int>(ParityOutcome::Inconsistent)] > 20);
  CHECK_EQ(outcome[static_cast<int>(ParityOutcome::Refused)], 0);
  CHECK_EQ(wrong[0], 0);
  for (int broken = 1; broken < 4; ++broken) CHECK(wrong[broken] > 10);
}

// The outcome of each component against the number of its solutions modulo two, and the same answer in any order of the
// rows and columns.
TEST(parity_fix_outcome_and_order) {
  for (int it = 0; it < 1000; ++it) {
    std::mt19937 rng(7371000u + static_cast<unsigned>(it));
    auto pick = [&rng](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    Sys s;
    std::vector<Parity> part(pick(1, 4));
    for (Parity& q : part) {
      const int n = pick(1, 5), m = pick(n, n + 3);
      for (int k = 0; k < n; ++k) q.bin.push_back(s.binary());
      for (int i = 0; i < m; ++i) {  // each row with the first binary: one component
        unsigned mask = 1U;
        std::vector<int> on{q.bin[0]};
        for (int k = 1; k < n; ++k) {
          if (i == 0 || pick(0, 1)) mask |= 1U << k, on.push_back(q.bin[k]);
        }
        const double b = pick(-5, 5);
        s.parity(on, b);
        q.eq.emplace_back(mask, std::abs(b) == 1.0 || std::abs(b) == 3.0 || std::abs(b) == 5.0);
      }
    }
    const ParityFixResult r = run(s, small());
    REQUIRE(r.components.size() == part.size());
    size_t want = 0;
    for (size_t c = 0; c < part.size(); ++c) {  // numbered by their first rows: as built
      CHECK_EQ(static_cast<size_t>(r.components[c].rows), part[c].eq.size());
      CHECK_EQ(static_cast<size_t>(r.components[c].binaries), part[c].bin.size());
      Parity homogeneous = part[c];
      for (auto& e : homogeneous.eq) e.second = 0;
      const bool full = homogeneous.solutions() == 1, some = part[c].solutions() > 0;
      CHECK(r.components[c].outcome ==
            (!full ? ParityOutcome::Deficient : some ? ParityOutcome::Fixed : ParityOutcome::Inconsistent));
      CHECK_EQ(1LL << (r.components[c].binaries - r.components[c].rank), homogeneous.solutions());
      if (full && some) want += part[c].bin.size();
    }
    CHECK_EQ(r.fixed.size(), want);
    std::vector<int> to;
    const ParityFixResult t = run(permuted(s, rng, &to), small());
    std::vector<std::pair<Index, double>> a, b = t.fixed;
    for (const auto& [j, v] : r.fixed) a.emplace_back(to[j], v);
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    CHECK(a == b);
  }
}

// Four binaries decided by four equations: the base of the tests below.
static Sys four() {
  Sys s;
  for (int j = 0; j < 4; ++j) s.binary();
  s.parity({0, 1}, 1.0);
  s.parity({1, 2}, 0.0);
  s.parity({2, 3}, -1.0);
  s.parity({0, 1, 2}, -1.0);  // x0 + x1 + x2 odd, x0 + x1 odd: x2 = 0, x1 = 0, x0 = 1, x3 = 1
  return s;
}

TEST(parity_fix_shapes) {
  const std::vector<std::pair<Index, double>> base{{0, 1.0}, {1, 0.0}, {2, 0.0}, {3, 1.0}};
  CHECK(run(four()).fixed == base);
  {  // beside it a deficient component, an underdetermined one, an inconsistent one and a row without binaries
    Sys s = four();
    const int a = s.binary(), b = s.binary(), c = s.binary(), d = s.binary(), e = s.binary(), f = s.binary();
    s.parity({a, b}, 1.0), s.parity({a, b}, -3.0);        // forced: none
    s.parity({c, d}, 0.0);                                // one row, two binaries
    s.parity({e, f}, 0.0), s.parity({e}, 1.0), s.parity({f}, 0.0);
    s.parity({}, 4.0);
    const ParityFixResult r = run(s);
    CHECK(r.fixed == base);
    CHECK_EQ(r.rows, 10);
    CHECK_EQ(r.binaries, 10);
    REQUIRE(r.components.size() == 4);
    CHECK(r.components[0].outcome == ParityOutcome::Fixed);
    CHECK(r.components[1].outcome == ParityOutcome::Deficient && r.components[1].rank == 1);
    CHECK(r.components[2].outcome == ParityOutcome::Underdetermined && r.components[2].rank == -1);
    CHECK(r.components[3].outcome == ParityOutcome::Inconsistent && r.components[3].rank == 2);
  }
  {  // a binary that is forced alone, in a component that is not decided: left
    Sys s = four();
    const int a = s.binary(), b = s.binary(), c = s.binary();
    s.parity({a, b, c}, 1.0), s.parity({b, c}, 0.0), s.parity({a, b, c}, 1.0);  // a = 1; b = c open
    const ParityFixResult r = run(s);
    CHECK(r.fixed == base);
    CHECK_EQ(count(r, ParityOutcome::Deficient), 1);
  }
  {  // a y whose bounds leave no point: the fixings stand (they hold in none), nothing is claimed
    Sys s = four();
    s.cols[4].lb = s.cols[4].ub = 7.0;
    CHECK(run(s).fixed == base);
  }
  {  // the y may cost something; a side of 2^53 is still read, a larger one is not
    Sys s = four();
    s.cols[4].cost = 3.0;
    s.rows[1].lb = s.rows[1].ub = 0x1p53;
    CHECK(run(s).fixed == base);
    s.rows[1].lb = s.rows[1].ub = 0x1p54;
    CHECK(run(s).fixed.empty());
  }
}

// One thing of one row a hair off: the row is not read. Without row 0 or 1 two equations are left for three binaries, and
// nothing is fixed; without row 2 only x3, which is in no other, is left out.
TEST(parity_fix_exactness) {
  const double up = 1.0 + 0x1p-52;
  auto fixed_after = [](const std::function<void(Sys&)>& f) {
    Sys s = four();
    f(s);
    ParityFixOptions o = small();
    return run(s, o).fixed.size();
  };
  CHECK_EQ(fixed_after([](Sys&) {}), 4u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].lb = s.rows[0].ub = up; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[2].lb = s.rows[2].ub = -1.0 + 1e-12; }), 3u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].lb = s.rows[0].ub = 1.0 - 1e-12; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].ub = up; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].lb = -kInf; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].a[0].second = up; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].a[0].second = 3.0; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].a[2].second = -2.0 * up; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].a[2].second = -4.0; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].a[2].second = -1.0; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].a[2].second = 2.0; }), 4u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].a[0].second = -1.0; }), 4u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.cols[4].integer = false; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].a.push_back({s.col(0.0, 0.0, 1.0, false), 1e-9}); }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[0].a.push_back({s.col(0.0, -9.0, 9.0), 2.0}); }), 0u);  // two of them
  CHECK_EQ(fixed_after([&](Sys& s) { s.row(-9.0, 99.0, {{4, 1.0}, {5, 1.0}}); }), 0u);              // used elsewhere
  CHECK_EQ(fixed_after([&](Sys& s) { s.rows[1].a[2].first = 4; }), 0u);                            // shared by two rows
  CHECK_EQ(fixed_after([&](Sys& s) { s.cols[0].ub = 2.0; s.row(0.0, 1.0, {{0, 1.0}}); }), 0u);       // a binary by a row
  CHECK_EQ(fixed_after([&](Sys& s) { s.cols[0].lb = -1.0; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.cols[0].integer = false; }), 0u);
  CHECK_EQ(fixed_after([&](Sys& s) { s.row(1.0, 1.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}, {3, 1.0}}); }), 4u);  // another row
  {  // an integer column whose rows make it one: an equation over integers with the coefficient 1, declared continuous
    Sys s = four();
    s.cols[4].integer = false;
    s.row(0.0, 0.0, {{4, 1.0}, {s.col(0.0, -50.0, 50.0), -1.0}});
    CHECK(run(s, small()).fixed.empty());
  }
  {  // why: x - 2 y = 0 over a continuous y has x = 1 at y = 1/2, and reading it as a parity row says x = 0
    Sys s;
    s.binary(-1.0);
    s.row(0.0, 0.0, {{0, 1.0}, {s.col(0.0, 0.0, 5.0, false), -2.0}});
    CHECK(run(s, small()).fixed.empty());
    ParityFixOptions o = small();
    o.broken = 1;
    const ParityFixResult r = run(s, o);
    REQUIRE(r.fixed.size() == 1);
    CHECK_EQ(r.fixed[0].second, 0.0);
    const milp_test::ScopedEnv on("MILP_PARITY_FIX", "1");
    const SolveResult sol = solve(s.model(), quiet());
    CHECK(sol.status == Status::Optimal);
    CHECK_EQ(sol.x[0], 1.0);
    CHECK_EQ(sol.x[1], 0.5);
  }
}

// The gates, in the order they are asked, and what each reads.
TEST(parity_fix_limits) {
  using Reject = ParityFixResult::Reject;
  const Sys s = grid(6, bits(36, 1));  // 36 equations and binaries of full rank
  auto with = [&s](const std::function<void(ParityFixOptions&)>& f) {
    ParityFixOptions o;
    f(o);
    return run(s, o);
  };
  CHECK_EQ(with([](ParityFixOptions&) {}).fixed.size(), 36u);
  CHECK(with([](ParityFixOptions& o) { o.max_rows = 35; }).reject == Reject::Size);
  CHECK(with([](ParityFixOptions& o) { o.max_cols = 71; }).reject == Reject::Size);
  const ParityFixResult big = with([](ParityFixOptions& o) { o.max_entries = 191; });  // 36 + 120 + 36 = 192 entries
  CHECK(big.reject == Reject::Size && big.work == 0 && big.scratch == 0 && big.fixed.empty());
  CHECK_EQ(with([](ParityFixOptions& o) { o.max_entries = 192; }).fixed.size(), 36u);
  const ParityFixResult few = with([](ParityFixOptions& o) { o.min_rows = 37; });
  CHECK(few.reject == Reject::Equations && few.work == 36 && few.scratch == 0);
  const ParityFixResult bins = with([](ParityFixOptions& o) { o.min_binaries = 37; });
  CHECK(bins.reject == Reject::Columns && bins.work == 36 + 72 && bins.scratch == 0);
  CHECK_EQ(with([](ParityFixOptions& o) { o.min_rows = o.min_binaries = 36; }).fixed.size(), 36u);
  CHECK_EQ(count(with([](ParityFixOptions& o) { o.max_component_rows = 35; }), ParityOutcome::Capped), 1);
  CHECK_EQ(count(with([](ParityFixOptions& o) { o.max_component_binaries = 35; }), ParityOutcome::Capped), 1);
  // The work limit: every value ends in all fixings or none, and from the pass' own cost on it is all.
  const long long cost = with([](ParityFixOptions&) {}).word_ops;
  long long budget_exits = 0;
  for (long long w = 0; w <= cost + 50; w += 50) {
    const ParityFixResult r = with([w](ParityFixOptions& o) { o.max_word_ops = w; });
    CHECK(r.fixed.size() == 36 || (r.fixed.empty() && count(r, ParityOutcome::Budget) == 1));
    if (w >= cost) CHECK_EQ(r.fixed.size(), 36u);
    CHECK(r.word_ops <= w + 36 * 8);  // asked after each pivot: past it by the packing and one pivot at most
    budget_exits += r.fixed.empty();
  }
  CHECK(budget_exits > 10);
  const ParityFixResult stop = with([](ParityFixOptions& o) { o.stop = [] { return true; }; });
  CHECK(stop.fixed.empty() && count(stop, ParityOutcome::Budget) == 1);
  {  // stopped before the second of two components: the first stands
    Sys two = four();
    const int a = two.binary();
    two.parity({a}, 1.0);
    int asked = 0;
    ParityFixOptions o;
    o.stop = [&asked] { return ++asked > 1; };
    const ParityFixResult r = run(two, o);
    CHECK_EQ(r.fixed.size(), 4u);
    CHECK_EQ(count(r, ParityOutcome::Budget), 1);
  }
}

// Dense components at the limits, deficient by one and full: within the work limit, and over it when there are more.
TEST(parity_fix_dense) {
  auto dense = [](int n, int m, bool deficient, int copies) {
    Sys s;
    std::mt19937 rng(99);
    for (int c = 0; c < copies; ++c) {
      std::vector<int> x, plant;
      for (int j = 0; j < n; ++j) x.push_back(s.binary()), plant.push_back(static_cast<int>(rng() & 1U));
      for (int i = 0; i < m; ++i) {
        std::vector<int> on;
        int sum = 0;
        for (int j = 0; j + 1 < n; ++j) {
          if (rng() & 1U) on.push_back(x[j]), sum += plant[j];
        }
        // The last binary: the one before it again (no row tells the two apart), or its own.
        const bool last = deficient ? !on.empty() && on.back() == x[n - 2] : (rng() & 1U) != 0;
        if (last) on.push_back(x[n - 1]), sum += plant[n - 1];
        s.parity(on, sum % 2);
      }
    }
    return s;
  };
  const ParityFixResult d = run(dense(256, 512, true, 1));
  REQUIRE(d.components.size() == 1);
  CHECK(d.components[0].outcome == ParityOutcome::Deficient && d.components[0].rank == 255 && d.fixed.empty());
  const ParityFixResult f = run(dense(256, 512, false, 1));
  REQUIRE(f.components.size() == 1);
  CHECK(f.components[0].outcome == ParityOutcome::Fixed && f.fixed.size() == 256);
  CHECK(f.word_ops < ParityFixOptions{}.max_word_ops);
  const ParityFixResult over = run(dense(257, 512, false, 1));
  CHECK(over.components[0].outcome == ParityOutcome::Capped && over.word_ops == 0);
  const ParityFixResult many = run(dense(256, 512, false, 5));  // 3840 columns
  CHECK(many.reject == ParityFixResult::Reject::None);
  CHECK(many.fixed.size() % 256 == 0 && !many.fixed.empty());
  CHECK(count(many, ParityOutcome::Budget) > 0);
  CHECK(many.word_ops < ParityFixOptions{}.max_word_ops + 20000);
  std::printf("  word operations: deficient %lld, full %lld (%.0f us), five full %lld (%.0f us)\n", d.word_ops, f.word_ops,
              1e6 * f.action_time, many.word_ops, 1e6 * many.action_time);
}

// The grids of the task, sides 5 to 12: decided where the rank is full, left where it is not (5, 9 and 11), whatever the
// planted bits.
TEST(parity_fix_grids) {
  const int nullity[] = {2, 0, 0, 0, 8, 0, 6, 0};
  for (int n = 5; n <= 12; ++n) {
    for (unsigned seed = 0; seed < 3; ++seed) {
      const std::vector<int> plant = bits(n * n, 231u + static_cast<unsigned>(n) + 1000 * seed);
      const ParityFixResult r = run(grid(n, plant));
      REQUIRE(r.components.size() == 1);
      CHECK_EQ(r.components[0].rank, n * n - nullity[n - 5]);
      CHECK_EQ(r.fixed.size(), nullity[n - 5] ? 0u : static_cast<size_t>(n * n));
      for (const auto& [j, v] : r.fixed) CHECK_EQ(static_cast<int>(v), plant[j]);
    }
  }
}

// The presolve with the switch: the point that comes back is a point of the model, in the full mix of other steps off and
// on, and with the switch off nothing of it runs. Without the proof by the same equations (MILP_PARITY_INFEAS), which ends
// the presolve of a model without a point before the pass.
TEST(parity_fix_presolve) {
  const milp_test::ScopedEnv proof("MILP_PARITY_INFEAS", "0");
  for (int it = 0; it < 400; ++it) {
    std::mt19937 rng(7374000u + static_cast<unsigned>(it));
    const Sys s = random_system(rng);
    double best = kInf;
    enumerate(s, [&](const std::vector<double>& x) {
      double z = 0.0;
      for (size_t j = 0; j < x.size(); ++j) z += s.cols[j].cost * x[j];
      best = std::min(best, z);
    });
    const Model m = s.model();
    for (const char* on : {"0", "1"}) {
      const milp_test::ScopedEnv env("MILP_PARITY_FIX", on);
      const ParityFixCounts c0 = parity_fix_counts();
      const SolveResult r = solve(m, quiet());
      const ParityFixCounts c = parity_fix_counts();
      CHECK_EQ(c.attempts - c0.attempts, *on == '1' ? 1 : 0);
      if (best == kInf) {
        CHECK(r.status == Status::Infeasible);
        continue;
      }
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, best, 1e-6);
    }
  }
}

TEST(parity_fix_solver) {
  const std::vector<int> plant = bits(64, 5);
  const Sys s = grid(8, plant);
  const Model m = s.model();
  const double ones = std::accumulate(plant.begin(), plant.end(), 0);
  std::vector<double> start(s.cols.size(), 0.0);
  for (size_t j = 0; j < plant.size(); ++j) start[j] = plant[j];
  for (size_t i = 0; i < s.rows.size(); ++i) {
    double sum = -s.rows[i].lb;
    for (const auto& [j, v] : s.rows[i].a) sum += j < 64 ? v * start[j] : 0.0;
    start[64 + i] = sum / 2.0;
  }
  auto attempts = [](const std::function<void()>& f) {
    const ParityFixCounts c0 = parity_fix_counts();
    f();
    const ParityFixCounts c = parity_fix_counts();
    return std::pair<long long, long long>{c.attempts - c0.attempts, c.fixed - c0.fixed};
  };
  using Counts = std::pair<long long, long long>;
  const milp_test::ScopedEnv on("MILP_PARITY_FIX", "1");
  CHECK(attempts([&] {
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal && r.objective == ones && r.bound == ones);
    CHECK_EQ(r.stats.nodes, 0);
    for (size_t j = 0; j < start.size(); ++j) CHECK_EQ(r.x[j], start[j]);
  }) == (Counts{1, 64}));
  CHECK(attempts([&] {  // a starting point: the only one there is
    const SolveResult r = solve(m, quiet(), start);
    CHECK(r.status == Status::Optimal && r.objective == ones);
  }) == (Counts{1, 64}));
  CHECK(attempts([&] {  // without a presolve there is no pass, and the search starts as ever
    SolverParams p = quiet();
    p.presolve = false;
    p.node_limit = 5;
    const SolveResult r = solve(m, p);
    CHECK(r.status != Status::Infeasible);
    CHECK(r.bound <= ones);
  }) == (Counts{0, 0}));
  CHECK(attempts([&] {  // no time left: nothing is claimed
    SolverParams p = quiet();
    p.time_limit = 0.0;
    const SolveResult r = solve(m, p);
    CHECK(r.status != Status::Infeasible);
    if (r.has_solution) CHECK(r.objective == ones);
    CHECK(r.bound <= ones);
  }).second <= 64);
  {  // maximized: the values are the equations' own
    Model top = m;
    top.sense = ObjSense::Maximize;
    const SolveResult r = solve(top, quiet());
    CHECK(r.status == Status::Optimal && r.objective == ones);
  }
  {  // an integer column in [5e-7, 1] is read as [0, 1] (from_model): not the model's own bound, so no pass
    Sys t = s;
    t.cols[0].lb = 5e-7;
    CHECK(attempts([&] { solve(t.model(), quiet()); }) == (Counts{0, 0}));
  }
  {  // contradicting rows: the search says so, the pass only leaves them
    Sys t = grid(6, bits(36, 3));
    t.rows[0].lb = t.rows[0].ub = t.rows[0].lb - 1.0;
    CHECK(attempts([&] { CHECK(solve(t.model(), quiet()).status == Status::Optimal); }) == (Counts{1, 36}));
    t.parity({0}, -1.0, -2.0, 0.0, kInf), t.parity({0}, 0.0, -2.0, 0.0, kInf);
    CHECK(attempts([&] { CHECK(solve(t.model(), quiet()).status == Status::Infeasible); }) == (Counts{0, 0}));
    const milp_test::ScopedEnv proof("MILP_PARITY_INFEAS", "0");  // the proof by the same equations, which comes before
    CHECK(attempts([&] { CHECK(solve(t.model(), quiet()).status == Status::Infeasible); }) == (Counts{1, 0}));
  }
  {  // rows over the same binaries that rule the one point out: infeasible, not a wrong answer
    Sys t = s;
    Terms a;
    for (int j = 0; j < 64; ++j) a.push_back({j, plant[j] ? 1.0 : -1.0});
    t.row(-kInf, ones - 1.0, a);
    CHECK(solve(t.model(), quiet()).status == Status::Infeasible);
  }
}

// Only the first presolve makes a pass: not a restart's, not a sub-MIP's; and none does with the switch at 0.
TEST(parity_fix_once) {
  Sys s = grid(8, bits(64, 6));
  std::mt19937 rng(17);
  for (int k = 0; k < 40; ++k) s.col(-1.0 - static_cast<double>(rng() % 20), 0.0, 1.0);  // a knapsack beside it
  for (int i = 0; i < 8; ++i) {
    Terms a;
    for (int k = 0; k < 40; ++k) a.push_back({128 + k, 5.0 + static_cast<double>(rng() % 90)});
    s.row(-kInf, 700.0, a);
  }
  const Model m = s.model();
  const ParityFixCounts c0 = parity_fix_counts();
  SolverParams p = quiet();
  p.node_limit = 2000;
  milp_test::ScopedEnv env("MILP_PARITY_FIX", "0");
  CHECK(!PresolveOptions::from_env().parity_fix);
  solve(m, p);
  CHECK_EQ(parity_fix_counts().attempts, c0.attempts);
  env.set("MILP_PARITY_FIX", "1");
  CHECK(PresolveOptions::from_env().parity_fix);
  const SolveResult r = solve(m, p);
  CHECK(r.stats.nodes > 1);
  CHECK_EQ(parity_fix_counts().attempts - c0.attempts, 1);
  CHECK_EQ(parity_fix_counts().fixed - c0.fixed, 64);
}

// The default (T-0898): nothing set, or set to nothing, is the value 1, in the same steps; 0 makes no pass.
TEST(parity_fix_default) {
  CHECK(PresolveOptions{}.parity_fix);
  const Model m = grid(8, bits(64, 6)).model();
  milp_test::ScopedEnv env("MILP_PARITY_FIX", "1");
  const ParityFixCounts c0 = parity_fix_counts();
  const SolveResult set = solve(m, quiet());
  CHECK(set.status == Status::Optimal);
  CHECK_EQ(set.stats.nodes, 0);
  CHECK_EQ(parity_fix_counts().fixed - c0.fixed, 64);
  for (const char* v : {static_cast<const char*>(nullptr), ""}) {
    env.set("MILP_PARITY_FIX", v);
    CHECK(PresolveOptions::from_env().parity_fix);
    const ParityFixCounts before = parity_fix_counts();
    const SolveResult r = solve(m, quiet());
    CHECK_EQ(parity_fix_counts().fixed - before.fixed, 64);
    CHECK(r.status == set.status);
    CHECK(r.x == set.x);
    CHECK_EQ(r.objective, set.objective);
    CHECK_EQ(r.bound, set.bound);
    CHECK_EQ(r.stats.nodes, 0);
    CHECK_EQ(r.stats.work, set.stats.work);
  }
  env.set("MILP_PARITY_FIX", "0");
  const ParityFixCounts before = parity_fix_counts();
  solve(m, quiet());
  CHECK_EQ(parity_fix_counts().attempts, before.attempts);
}
