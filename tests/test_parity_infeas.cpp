// MILP_PARITY_INFEAS (T-1337; opt-in): equations over integers that contradict each other modulo two
// (presolve/parity_infeas.hpp). Small systems against every integer point they have and every set of their equations,
// larger ones against a plain elimination, what must not be read, the limits, and the presolve and the solver around it.

#include <algorithm>
#include <atomic>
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
#include "milp/presolve/parity_infeas.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Outcome = ParityInfeasResult::Outcome;
using Terms = std::vector<std::pair<int, double>>;

struct Sys {
  struct Col {
    double lb = 0.0, ub = 1.0;
    bool integer = true;
    double cost = 0.0;
  };
  struct Row {
    double lb = 0.0, ub = 0.0;
    Terms a;
  };
  std::vector<Col> cols;
  std::vector<Row> rows;

  int col(double lb = 0.0, double ub = 1.0, bool integer = true, double cost = 0.0) {
    cols.push_back({lb, ub, integer, cost});
    return static_cast<int>(cols.size()) - 1;
  }
  int row(double lb, double ub, Terms a) {
    rows.push_back({lb, ub, std::move(a)});
    return static_cast<int>(rows.size()) - 1;
  }
  int eq(double b, Terms a) { return row(b, b, std::move(a)); }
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

ParityInfeasResult run(const Sys& s, const ParityInfeasOptions& o = {}) { return parity_infeas(problem(s), o); }

bool is_whole(double v) { return std::abs(v) < 1e6 && v == std::floor(v); }

// By the definition: an equation over integers with whole numbers. (The tests' numbers are small.)
bool qualifies(const Sys& s, const Sys::Row& r) {
  return r.lb == r.ub && is_whole(r.lb) &&
         std::all_of(r.a.begin(), r.a.end(),
                     [&s](const auto& t) { return s.cols[t.first].integer && is_whole(t.second); });
}

// Do some of the qualifying equations refute the system? Every set of them is tried.
bool refutable(const Sys& s) {
  std::vector<const Sys::Row*> eq;
  for (const Sys::Row& r : s.rows) {
    if (qualifies(s, r)) eq.push_back(&r);
  }
  REQUIRE(eq.size() <= 12);
  std::vector<unsigned> odd(s.cols.size(), 0);  // of a column: the equations with an odd coefficient
  unsigned side = 0;
  for (size_t i = 0; i < eq.size(); ++i) {
    for (const auto& [j, v] : eq[i]->a) odd[j] ^= static_cast<unsigned>(std::llround(std::abs(v)) & 1) << i;
    side |= static_cast<unsigned>(std::llround(std::abs(eq[i]->lb)) & 1) << i;
  }
  for (unsigned set = 1; set < 1U << eq.size(); ++set) {
    if ((std::popcount(set & side) & 1) == 0) continue;
    if (std::all_of(odd.begin(), odd.end(), [set](unsigned c) { return (std::popcount(set & c) & 1) == 0; })) return true;
  }
  return false;
}

bool feasible_at(const Sys& s, const std::vector<double>& x) {
  return std::all_of(s.rows.begin(), s.rows.end(), [&x](const Sys::Row& r) {
    double sum = 0.0;  // of halves: exact
    for (const auto& [j, v] : r.a) sum += v * x[j];
    return r.lb <= sum && sum <= r.ub;
  });
}

// Has it a point, with its continuous columns at halves?
bool has_point(const Sys& s) {
  std::vector<double> x;
  for (const Sys::Col& c : s.cols) x.push_back(c.lb);
  for (;;) {
    if (feasible_at(s, x)) return true;
    size_t k = 0;
    while (k < x.size() && x[k] == s.cols[k].ub) x[k] = s.cols[k].lb, ++k;
    if (k == x.size()) return false;
    x[k] += s.cols[k].integer ? 1.0 : 0.5;
  }
}

// The equations found, summed up as integers.
void check_found(const Sys& s, const ParityInfeasResult& r) {
  CHECK(!r.rows.empty());
  CHECK(std::is_sorted(r.rows.begin(), r.rows.end()));
  CHECK(std::adjacent_find(r.rows.begin(), r.rows.end()) == r.rows.end());
  std::vector<long long> sum(s.cols.size(), 0);
  long long side = 0;
  for (Index i : r.rows) {
    CHECK(qualifies(s, s.rows[i]));
    side += std::llround(s.rows[i].lb);
    for (const auto& [j, v] : s.rows[i].a) sum[j] += std::llround(v);
  }
  CHECK(side % 2 != 0);
  CHECK(std::all_of(sum.begin(), sum.end(), [](long long v) { return v % 2 == 0; }));
}

// Up to 6 columns with small ranges, some continuous, and up to 10 rows, mostly equations; in most systems a planted point
// meets every row. Whole coefficients, some even or beyond one, a few halves; some ranges and inequalities.
Sys random_system(std::mt19937& rng) {
  auto pick = [&rng](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  Sys s;
  const int n = pick(1, 6), m = pick(1, 10), planted = pick(0, 2), odd_ones = pick(0, 3);
  std::vector<double> x;
  for (int j = 0; j < n; ++j) {
    const double lb = pick(-3, 2);
    s.col(lb, lb + pick(1, n > 4 ? 2 : 3), odd_ones != 0 || pick(0, 3) != 0);
    x.push_back(lb + pick(0, static_cast<int>(s.cols[j].ub - lb)));
    if (!s.cols[j].integer && pick(0, 1)) x[j] = lb + 0.5;
  }
  for (int i = 0; i < m; ++i) {
    Terms a;
    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
      if (pick(0, 2) == 0) continue;
      double v = pick(0, 3) == 0 ? 2.0 * pick(-2, 2) : pick(0, 4) == 0 ? 3.0 : pick(0, 1) ? 1.0 : -1.0;
      if (odd_ones == 1 && pick(0, 7) == 0) v += 0.5;
      if (v == 0.0) continue;
      a.push_back({j, v});
      sum += v * x[j];
    }
    if (planted == 0 && pick(0, 2) == 0) sum += pick(-1, 1);
    const int kind = odd_ones == 2 ? pick(0, 5) : 5;  // 0, 1: no lower side or a lower one; 2, 3: the same above
    s.row(kind == 0 ? -kInf : kind == 1 ? sum - 1.0 : sum, kind == 2 ? kInf : kind == 3 ? sum + 1.0 : sum, a);
  }
  return s;
}

// The same rows and columns in another order.
Sys permuted(const Sys& s, std::mt19937& rng) {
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
  }
  return t;
}

// The edges of the complete graph on n nodes, `degree` of them at every node: none for odd n and an odd degree.
Sys factor(int n, double degree) {
  Sys s;
  for (int i = 0; i < n; ++i) s.eq(degree, {});
  for (int i = 0; i < n; ++i) {
    for (int k = i + 1; k < n; ++k) {
      const int e = s.col(0.0, 1.0, true, 1.0 + (7 * i + 3 * k) % 5);
      s.rows[i].a.push_back({e, 1.0});
      s.rows[k].a.push_back({e, 1.0});
    }
  }
  return s;
}

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.time_limit = 60.0;
  return p;
}

}  // namespace

// Found exactly where some of the equations refute the system, never where there is a point; the same in another order.
TEST(parity_infeas_enumeration) {
  long long found = 0, points = 0, eliminated = 0, eliminated_found = 0, later = 0;
  for (int it = 0; it < 20000; ++it) {
    std::mt19937 rng(13370000u + static_cast<unsigned>(it));
    const Sys s = random_system(rng);
    const ParityInfeasResult r = run(s);
    const bool refuted = refutable(s), point = has_point(s);
    CHECK_EQ(r.outcome == Outcome::Found, refuted);
    CHECK(r.outcome == Outcome::Found || r.outcome == Outcome::None || r.outcome == Outcome::NoOdd);
    CHECK(!(r.outcome == Outcome::Found && point));
    CHECK_EQ(r.rows.empty(), r.outcome != Outcome::Found);
    if (r.outcome == Outcome::Found) check_found(s, r);
    CHECK_EQ(run(permuted(s, rng)).outcome == Outcome::Found, refuted);
    found += refuted, points += point, later += r.passes > 0;
    eliminated += r.classes > 0, eliminated_found += r.classes > 0 && refuted;
  }
  std::printf("  %lld refuted, %lld with a point, %lld read again, %lld eliminated (%lld refuted)\n", found, points, later,
              eliminated, eliminated_found);
  CHECK(found > 2000);
  CHECK(points > 5000);
  CHECK(eliminated > 500);
  CHECK(eliminated_found > 100);
}

// Up to 200 equations, sparse and dense, against a plain elimination: is the side a sum of columns modulo two?
TEST(parity_infeas_large) {
  long long found = 0, none = 0, words = 0;
  for (int it = 0; it < 300; ++it) {
    std::mt19937 rng(13380000u + static_cast<unsigned>(it));
    auto pick = [&rng](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const int m = pick(2, 200), n = std::max(1, m + pick(-m / 4, 3));
    const int per = pick(2, it % 3 ? 6 : std::max(6, m / 2));
    Sys s;
    std::vector<std::vector<int>> col(n + 1, std::vector<int>(m, 0));  // the last one: the sides
    for (int i = 0; i < m; ++i) s.eq(0.0, {});
    for (int j = 0; j < n; ++j) {
      s.col(-kInf, kInf);
      for (int e = pick(1, per); e > 0; --e) {
        const int i = pick(0, m - 1);
        if (col[j][i]) continue;
        col[j][i] = 1;
        s.rows[i].a.push_back({j, pick(0, 1) ? 1.0 : -3.0});
      }
    }
    if (it % 2) {  // sides of a point
      for (int j = 0; j < n; ++j) {
        if (pick(0, 1) == 0) continue;
        for (int i = 0; i < m; ++i) col[n][i] ^= col[j][i];
      }
    } else {
      for (int i = 0; i < m; ++i) col[n][i] = pick(0, 1);
    }
    for (int i = 0; i < m; ++i) s.rows[i].lb = s.rows[i].ub = col[n][i] + 2.0 * pick(-3, 3);
    const ParityInfeasResult r = run(s);
    for (int i = 0, k = 0; i < m && k < n; ++i) {
      int c = k;
      while (c < n && !col[c][i]) ++c;
      if (c == n) continue;
      std::swap(col[c], col[k]);
      for (int j = 0; j <= n; ++j) {
        if (j == k || !col[j][i]) continue;
        for (int q = 0; q < m; ++q) col[j][q] ^= col[k][q];
      }
      ++k;
    }
    const bool in_span = std::count(col[n].begin(), col[n].end(), 1) == 0;
    CHECK(r.outcome == (in_span ? r.outcome == Outcome::NoOdd ? Outcome::NoOdd : Outcome::None : Outcome::Found));
    if (it % 2) CHECK(in_span);
    if (!in_span) check_found(s, r);
    found += !in_span, none += in_span, words += r.classes > 64;
  }
  std::printf("  %lld refuted, %lld not, %lld with more than 64 classes\n", found, none, words);
  CHECK(found > 50);
  CHECK(none > 150);
  CHECK(words > 20);
}

// What is read and what is not. The base: x + y = 1, y + z = 1, x + z = 1 (twice an integer is 3).
TEST(parity_infeas_rows) {
  auto outcome = [](const std::function<void(Sys&)>& f) {
    Sys s;
    s.col(), s.col(), s.col();
    s.eq(1.0, {{0, 1.0}, {1, 1.0}}), s.eq(1.0, {{1, 1.0}, {2, 1.0}}), s.eq(1.0, {{0, 1.0}, {2, 1.0}});
    f(s);
    return run(s).outcome;
  };
  const double up = 1.0 + 0x1p-52;
  CHECK(outcome([](Sys&) {}) == Outcome::Found);
  // The bounds do not matter: free, wide or empty of integers.
  CHECK(outcome([](Sys& s) { for (Sys::Col& c : s.cols) c.lb = -kInf, c.ub = kInf; }) == Outcome::Found);
  CHECK(outcome([](Sys& s) { s.cols[0].lb = -1e12; }) == Outcome::Found);
  // A continuous column: the point (1/2, 1/2, 1/2) is one if all are, and without the row of one that is not.
  for (int j = 0; j < 3; ++j) CHECK(outcome([j](Sys& s) { s.cols[j].integer = false; }) == Outcome::None);
  CHECK(outcome([](Sys& s) { s.rows[1].a.push_back({s.col(0.0, 1.0, false), 1e-9}); }) == Outcome::None);
  CHECK(outcome([](Sys& s) { s.rows[1].a.push_back({s.col(0.0, 1.0, false), 2.0}); }) == Outcome::None);
  // Even coefficients of integers do not matter, odd ones of a further column do.
  CHECK(outcome([](Sys& s) { s.rows[1].a.push_back({s.col(-9.0, 9.0), 2.0}); }) == Outcome::Found);
  CHECK(outcome([](Sys& s) { s.rows[1].a.push_back({s.col(-9.0, 9.0), -0x1p52}); }) == Outcome::Found);
  CHECK(outcome([](Sys& s) { s.rows[1].a.push_back({s.col(-9.0, 9.0), 3.0}); }) == Outcome::None);
  CHECK(outcome([](Sys& s) { s.rows[0].a[0].second = -7.0, s.rows[2].a[0].second = 1000001.0; }) == Outcome::Found);
  // A coefficient or a side a hair off.
  CHECK(outcome([&](Sys& s) { s.rows[0].a[0].second = up; }) == Outcome::None);
  CHECK(outcome([](Sys& s) { s.rows[0].a[0].second = 0.5; }) == Outcome::None);
  CHECK(outcome([&](Sys& s) { s.rows[0].lb = s.rows[0].ub = up; }) == Outcome::None);
  CHECK(outcome([](Sys& s) { s.rows[0].lb = s.rows[0].ub = 1.0 - 1e-12; }) == Outcome::None);
  // Ranges and inequalities, as narrow as they come.
  CHECK(outcome([&](Sys& s) { s.rows[0].ub = up; }) == Outcome::None);
  CHECK(outcome([](Sys& s) { s.rows[0].lb = -kInf; }) == Outcome::None);
  CHECK(outcome([](Sys& s) { s.rows[0].ub = kInf; }) == Outcome::None);
  CHECK(outcome([](Sys& s) { s.rows[0].lb = 0.0; }) == Outcome::None);
  // Even sides alone say nothing, two odd ones cancel, a negative one is as odd.
  CHECK(outcome([](Sys& s) { for (Sys::Row& r : s.rows) r.lb = r.ub = 2.0; }) == Outcome::NoOdd);
  CHECK(outcome([](Sys& s) { s.rows[0].lb = s.rows[0].ub = 0.0; }) == Outcome::None);
  CHECK(outcome([](Sys& s) { s.rows[0].lb = s.rows[0].ub = -5.0; }) == Outcome::Found);
  // From 2^53 on a side or a coefficient may be a rounded odd number (2^53 + 1 reads as 2^53): not read. Below it is.
  CHECK(0x1p53 + 1.0 == 0x1p53);
  CHECK(outcome([](Sys& s) { s.rows[0].lb = s.rows[0].ub = 0x1p53 - 1.0; }) == Outcome::Found);
  CHECK(outcome([](Sys& s) { s.rows[0].lb = s.rows[0].ub = -0x1p53 + 1.0; }) == Outcome::Found);
  for (double b : {0x1p53, -0x1p53, 0x1p60, 1e300}) {
    CHECK(outcome([b](Sys& s) {  // the others alone contradict each other, were this one read as an even side
      s.rows[0].lb = s.rows[0].ub = b;
      s.rows[1].lb = s.rows[1].ub = 2.0;
    }) == Outcome::None);
  }
  CHECK(outcome([](Sys& s) { s.rows[1].a.push_back({s.col(-9.0, 9.0), 0x1p53}); }) == Outcome::None);
  CHECK(outcome([](Sys& s) { s.rows[1].a.push_back({s.col(-9.0, 9.0), 1e300}); }) == Outcome::None);
  CHECK(outcome([](Sys& s) {  // 2^53 - 1 is odd, and read
    const int a = s.col(-9.0, 9.0);
    s.rows[1].a.push_back({a, 0x1p53 - 1.0});
    s.rows[2].a.push_back({a, 1.0});
  }) == Outcome::Found);
  {  // one equation: 2 x + 4 y = 3; and one without a column, 0 = 1
    Sys s;
    s.col(-kInf, kInf), s.col(-kInf, kInf);
    s.eq(4.0, {{0, 1.0}, {1, 1.0}}), s.eq(3.0, {{0, 2.0}, {1, 4.0}});
    const ParityInfeasResult r = run(s);
    CHECK(r.outcome == Outcome::Found && r.rows == std::vector<Index>{1});
    s.rows[1] = {1.0, 1.0, {}};
    CHECK(run(s).outcome == Outcome::Found);
    s.rows[1].lb = s.rows[1].ub = 2.0;  // infeasible as well, but not modulo two
    CHECK(run(s).outcome == Outcome::NoOdd);
  }
  CHECK(run(Sys{}).outcome == Outcome::NoOdd);
}

// The same system with a column declared continuous has a point, with it an integer none: the declaration decides.
TEST(parity_infeas_declaration) {
  Sys s = factor(5, 1.0);
  CHECK(run(s).outcome == Outcome::Found);
  for (int j = 0; j < static_cast<int>(s.cols.size()); ++j) {
    Sys t = s;
    t.cols[j].integer = false;
    CHECK(run(t).outcome == Outcome::None);
  }
  for (Sys::Col& c : s.cols) c.integer = false;  // 1/4 each
  const std::vector<double> x(s.cols.size(), 0.25);
  CHECK(feasible_at(s, x));
  CHECK(run(s).outcome == Outcome::None);
}

// The exact check on its own: the right equations, and every way to be wrong.
TEST(parity_infeas_check) {
  Sys s = factor(5, 3.0);
  s.eq(1.0, {{0, 1.0}});
  s.row(0.0, 1.0, {{0, 2.0}});
  s.eq(1.0, {{s.col(0.0, 1.0, false), 2.0}});
  s.eq(1.0, {{0, 1.5}, {1, 2.0}});
  s.eq(0x1p53, {{0, 2.0}});
  s.eq(7.0, {{0, 2.0}, {1, 2.0}});
  MipProblem p = problem(s);
  const std::vector<Index> all{0, 1, 2, 3, 4};
  CHECK(parity_contradiction(p, all));
  CHECK(parity_contradiction(p, {4, 2, 0, 1, 3}));
  CHECK(parity_contradiction(p, {10}));
  CHECK(!parity_contradiction(p, {}));
  CHECK(!parity_contradiction(p, {0, 1, 2, 3}));            // a column left over, and an even side
  CHECK(!parity_contradiction(p, {0, 1, 2}));               // columns left over, an odd side
  CHECK(!parity_contradiction(p, {0, 1, 2, 3, 4, 10}));     // two contradictions: an even side
  CHECK(!parity_contradiction(p, {0, 1, 2, 3, 4, 4, 4}));   // named twice more
  CHECK(!parity_contradiction(p, {0, 1, 2, 3, 4, 5}));      // a column of it
  CHECK(!parity_contradiction(p, {6}));                     // a range
  CHECK(!parity_contradiction(p, {7}));                     // a continuous column
  CHECK(!parity_contradiction(p, {8}));                     // 1.5
  CHECK(!parity_contradiction(p, {9}));                     // 2^53
  CHECK(!parity_contradiction(p, {-1, 0, 1, 2, 3, 4}));
  CHECK(!parity_contradiction(p, {0, 1, 2, 3, 4, p.num_rows()}));
  // A row with products besides its matrix entries: not read by either.
  CHECK_EQ(run(s).rows.size(), 5u);
  p.lifted_rows.push_back({10, {}});
  CHECK(!parity_contradiction(p, {10}));
  CHECK(parity_infeas(p).rows == all);
  p.lifted_rows.push_back({2, {}});
  CHECK(!parity_contradiction(p, all));
  CHECK(parity_infeas(p).outcome == Outcome::None);
}

// The limits: no answer below the work that it takes, the answer from there on; the caller's stop at any place.
TEST(parity_infeas_limits) {
  Sys s;  // 120 equations with five columns less, 30 rows a column: the elimination
  std::mt19937 rng(5);
  for (int i = 0; i < 120; ++i) s.eq(i % 2, {});
  for (int j = 0; j < 115; ++j) {
    s.col(-5.0, 5.0);
    for (int i = 0; i < 120; ++i) {
      if (rng() % 4 == 0) s.rows[i].a.push_back({j, 1.0});
    }
  }
  int asks = 0;
  ParityInfeasOptions o;
  o.stop = [&asks] { return ++asks, false; };
  const ParityInfeasResult full = run(s, o);
  CHECK(full.outcome == Outcome::Found && full.classes == 120);
  CHECK(asks > 100);
  check_found(s, full);
  long long without = 0;
  bool seen = false;
  for (long long w = 0; w <= 400000; w += 5000) {
    ParityInfeasOptions q;
    q.max_work = w;
    const ParityInfeasResult r = run(s, q);
    CHECK(r.outcome == Outcome::Found || (r.outcome == Outcome::Budget && r.rows.empty()));
    CHECK(!seen || r.outcome == Outcome::Found);
    if (r.outcome == Outcome::Found) CHECK(r.rows == full.rows && r.work == full.work);
    seen = seen || r.outcome == Outcome::Found;
    without += r.outcome == Outcome::Budget;
  }
  CHECK(seen);
  CHECK(without > 1);
  for (int at = 1; at <= asks; ++at) {
    int k = 0;
    ParityInfeasOptions q;
    q.stop = [&k, at] { return ++k == at; };
    const ParityInfeasResult r = run(s, q);
    CHECK(r.outcome == Outcome::Stopped && r.rows.empty());
  }
  // Few columns, each in very many equations: what is stored grows with the columns (a full table would be 1.2 GB).
  for (const bool odd : {true, false}) {
    Sys wide;
    for (int i = 0; i < 100000; ++i) wide.eq(i == 7 || (!odd && i == 11), {});
    for (int j = 0; j < 3; ++j) {
      wide.col(-kInf, kInf);
      for (int i = 0; i < 100000; ++i) wide.rows[i].a.push_back({j, j == 0 || i % (j + 1) == 0 ? 1.0 : 2.0});
    }
    const ParityInfeasResult r = run(wide);
    CHECK(r.outcome == Outcome::Found && r.classes == 100000);
    CHECK(r.work < 4000000);
    check_found(wide, r);
  }
  // A column of equations each settled by the next: read again from the other end, so not once per equation.
  for (const bool back : {false, true}) {
    const int n = 2000;
    Sys chain;
    for (int i = 0; i < n + 2; ++i) chain.eq(1.0, {});
    for (int i = 0; i < n; ++i) {
      const int j = chain.col(), a = back ? n - 1 - i : i;
      for (int k : {a, a + 1, a + 2}) chain.rows[k].a.push_back({j, 1.0});
    }
    const int j = chain.col(), k = chain.col();
    chain.rows[0].a.push_back({j, 1.0});
    chain.rows[1].a.push_back({k, 1.0});
    const ParityInfeasResult r = run(chain);
    CHECK(r.outcome == Outcome::None);
    CHECK(r.passes <= 2 && r.classes == 0);
    CHECK(r.work < 60 * n);
  }
}

// The presolve: infeasible with the switch, on the rows as given, whatever else it does; and usable for the next model.
TEST(parity_infeas_presolve) {
  const Logger log(0);
  auto options = [](bool on) {
    PresolveOptions o;
    o.threads = 1;
    o.parity_infeas = on;
    return o;
  };
  Presolver pre;
  const MipProblem p = problem(factor(9, 3.0));
  CHECK(pre.run(p, options(true), log) == PresolveStatus::Infeasible);
  CHECK_EQ(pre.stats().parity_infeas_rows, 9);
  CHECK_EQ(pre.stats().rows_before, 9);
  CHECK_EQ(pre.stats().cols_before, 36);
  CHECK_EQ(pre.stats().rounds, 0);
  const long long runs = parity_infeas_runs();
  CHECK(pre.run(p, options(false), log) == PresolveStatus::Reduced);
  CHECK_EQ(pre.stats().parity_infeas_rows, 0);
  CHECK_EQ(parity_infeas_runs(), runs);
  // Two copies of an infeasible system: merged, their sides add up to even ones.
  Sys two = factor(5, 1.0);
  const int n = static_cast<int>(two.cols.size());
  for (int j = 0; j < n; ++j) two.cols.push_back(two.cols[j]);
  for (int i = 0; i < 5; ++i) {
    Sys::Row r = two.rows[i];
    for (auto& [j, v] : r.a) j += n;
    two.rows.push_back(r);
  }
  CHECK(pre.run(problem(two), options(true), log) == PresolveStatus::Infeasible);
  CHECK_EQ(pre.stats().parity_infeas_rows, 5);
  // A stop that is set already: no answer.
  std::atomic<bool> stop{true};
  PresolveOptions o = options(true);
  o.stop = &stop;
  CHECK(pre.run(p, o, log) != PresolveStatus::Infeasible);
  // Systems with a point: what comes back is one, and the check changes nothing.
  for (int it = 0; it < 300; ++it) {
    std::mt19937 rng(13390000u + static_cast<unsigned>(it));
    const Sys s = random_system(rng);
    const MipProblem q = problem(s);
    const PresolveStatus off = pre.run(q, options(false), log);
    const Index rows = pre.reduced().num_rows(), cols = pre.reduced().num_cols();
    const PresolveStatus on = pre.run(q, options(true), log);
    if (refutable(s)) {
      CHECK(on == PresolveStatus::Infeasible);
    } else {
      CHECK(on == off);
      CHECK_EQ(pre.reduced().num_rows(), rows);
      CHECK_EQ(pre.reduced().num_cols(), cols);
    }
  }
}

// The solver: which solves ask for it, and what they answer.
TEST(parity_infeas_solver) {
  milp_test::ScopedEnv env("MILP_PARITY_INFEAS", nullptr);
  auto runs = [](const std::function<void()>& f) {
    const long long before = parity_infeas_runs();
    f();
    return parity_infeas_runs() - before;
  };
  const Model odd = factor(11, 5.0).model();
  CHECK(!PresolveOptions::from_env().parity_infeas);
  SolverParams one = quiet();
  one.node_limit = 1;
  CHECK_EQ(runs([&] { solve(odd, one); }), 0);
  env.set("MILP_PARITY_INFEAS", "0");
  CHECK_EQ(runs([&] { solve(odd, one); }), 0);
  env.set("MILP_PARITY_INFEAS", "1");
  CHECK_EQ(runs([&] {
    const SolveResult r = solve(odd, quiet());
    CHECK(r.status == Status::Infeasible);
    CHECK(!r.has_solution);
    CHECK_EQ(r.stats.nodes, 0);
  }), 1);
  CHECK_EQ(runs([&] {
    const SolveResult r = solve(factor(10, 5.0).model(), quiet());
    CHECK(r.status == Status::Optimal);
  }), 1);
  CHECK_EQ(runs([&] {  // without a presolve there is no check
    SolverParams p = one;
    p.presolve = false;
    solve(odd, p);
  }), 0);
  {  // a semi-integer column and an indicator row are rows of the solver's own: not read
    Model m = odd;
    m.col_type[0] = VarType::SemiInteger;
    m.col_lb[0] = 1.0, m.col_ub[0] = 3.0;
    CHECK_EQ(runs([&] { solve(m, one); }), 0);
    Model k = odd;
    IndicatorConstraint c;
    c.binary = 0, c.cols = {1, 2}, c.coefs = {1.0, 1.0}, c.lb = c.ub = 1.0;
    k.indicators.push_back(c);
    CHECK_EQ(runs([&] { solve(k, one); }), 0);
  }
  {  // 2 x + 2 y = 3 with a quadratic term that makes it 2 x + 2 y + z^2 or u v: the linear part is not the row
    Sys s;
    s.col(0.0, 3.0), s.col(0.0, 3.0), s.col(0.0, 3.0), s.col(), s.col();
    s.eq(3.0, {{0, 2.0}, {1, 2.0}});
    CHECK(run(s).outcome == Outcome::Found);
    for (const auto& [i, j] : {std::pair<Index, Index>{2, 2}, {4, 3}}) {
      Model m = s.model();
      m.qr_row = {0}, m.qr_i = {i}, m.qr_j = {j}, m.qr_val = {1.0};
      CHECK_EQ(runs([&] {
        const SolveResult r = solve(m, quiet());
        CHECK(r.status == Status::Optimal);
        CHECK(r.has_solution);
      }), 0);
      const milp_test::ScopedEnv only("MILP_PRESOLVE_ONLY", "1");
      CHECK_EQ(runs([&] { CHECK(solve(m, quiet()).status != Status::Infeasible); }), 0);
    }
  }
  // Every answer against every point.
  long long infeasible = 0;
  for (int it = 0; it < 400; ++it) {
    std::mt19937 rng(13395000u + static_cast<unsigned>(it));
    Sys s = random_system(rng);
    for (Sys::Col& c : s.cols) c.integer = true, c.cost = static_cast<double>(rng() % 7) - 3.0;
    const SolveResult r = solve(s.model(), quiet());
    const bool point = has_point(s);
    CHECK(r.status == (point ? Status::Optimal : Status::Infeasible));
    infeasible += !point;
  }
  CHECK(infeasible > 20);
}

// Once a solve: not in a restart nor in a sub-MIP.
TEST(parity_infeas_once) {
  const milp_test::ScopedEnv env("MILP_PARITY_INFEAS", "1");
  Sys s = factor(6, 3.0);
  std::mt19937 rng(17);
  const int first = static_cast<int>(s.cols.size());
  for (int k = 0; k < 40; ++k) s.col(0.0, 1.0, true, -1.0 - static_cast<double>(rng() % 20));
  for (int i = 0; i < 8; ++i) {
    Terms a;
    for (int k = 0; k < 40; ++k) a.push_back({first + k, 5.0 + static_cast<double>(rng() % 90)});
    s.row(-kInf, 700.0, a);
  }
  SolverParams p = quiet();
  p.node_limit = 2000;
  const long long before = parity_infeas_runs();
  const SolveResult r = solve(s.model(), p);
  CHECK(r.stats.nodes > 1);
  CHECK(r.has_solution);
  CHECK_EQ(parity_infeas_runs() - before, 1);
}
