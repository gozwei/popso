// MILP_PARITY_INFEAS (T-1337; 2 by default since T-1422): equations over integers that contradict each other modulo two
// (presolve/parity_infeas.hpp). Small systems against every integer point they have and every set of their equations,
// larger ones against a plain elimination, what must not be read, the limits, and the presolve and the solver around it.
// The same again for value 2, with inequalities that are tight by counting (T-1411): "Counted rows" below.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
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

// Every point, with the continuous columns at halves, until `f` says true; did it?
bool any_point(const Sys& s, const std::function<bool(const std::vector<double>&)>& f) {
  std::vector<double> x;
  for (const Sys::Col& c : s.cols) x.push_back(c.lb);
  for (;;) {
    if (feasible_at(s, x) && f(x)) return true;
    size_t k = 0;
    while (k < x.size() && x[k] == s.cols[k].ub) x[k] = s.cols[k].lb, ++k;
    if (k == x.size()) return false;
    x[k] += s.cols[k].integer ? 1.0 : 0.5;
  }
}
bool has_point(const Sys& s) {
  return any_point(s, [](const std::vector<double>&) { return true; });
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

// ---- Counted rows (MILP_PARITY_INFEAS=2; T-1411) ----

ParityInfeasOptions counted() {
  ParityInfeasOptions o;
  o.counted = true;
  return o;
}

// The Langford pairing of order n: of the columns of each number k (rows 0 to n - 1) one is taken, and it fills two places
// k + 1 apart; a place takes at most one. With 2 n places all are needed.
Sys langford(int n, int places) {
  Sys s;
  for (int k = 0; k < n; ++k) s.eq(1.0, {});
  for (int i = 0; i < places; ++i) s.row(-kInf, 1.0, {});
  for (int k = 1; k <= n; ++k) {
    for (int i = 0; i + k + 1 < places; ++i) {
      const int c = s.col();
      for (int r : {k - 1, n + i, n + i + k + 1}) s.rows[r].a.push_back({c, 1.0});
    }
  }
  return s;
}

// A point of langford(n, places), by trying all places for n, then for n - 1 and so on; empty: there is none.
std::vector<double> langford_point(int n, int places) {
  std::vector<int> at(n + 1, -1);
  std::vector<char> full(places, 0);
  const std::function<bool(int)> put = [&](int k) {
    if (k == 0) return true;
    for (int i = 0; i + k + 1 < places; ++i) {
      if (full[i] || full[i + k + 1]) continue;
      full[i] = full[i + k + 1] = 1, at[k] = i;
      if (put(k - 1)) return true;
      full[i] = full[i + k + 1] = 0;
    }
    return false;
  };
  if (!put(n)) return {};
  std::vector<double> x;
  for (int k = 1; k <= n; ++k) {
    for (int i = 0; i + k + 1 < places; ++i) x.push_back(at[k] == i);
  }
  return x;
}

// Every two teams meet once (the first rows), and a team plays at most once a round. Column: the pairs in order, by round.
Sys league(int teams, int rounds) {
  Sys s;
  const int pairs = teams * (teams - 1) / 2;
  for (int k = 0; k < pairs; ++k) s.eq(1.0, {});
  for (int k = 0; k < teams * rounds; ++k) s.row(-kInf, 1.0, {});
  int pair = 0;
  for (int a = 0; a < teams; ++a) {
    for (int b = a + 1; b < teams; ++b, ++pair) {
      for (int r = 0; r < rounds; ++r) {
        const int c = s.col();
        for (int i : {pair, pairs + a * rounds + r, pairs + b * rounds + r}) s.rows[i].a.push_back({c, 1.0});
      }
    }
  }
  return s;
}

// Row i of s times k.
void scale(Sys& s, int i, double k) {
  Sys::Row& r = s.rows[i];
  for (auto& [j, v] : r.a) v *= k;
  r.lb *= k, r.ub *= k;
  if (k < 0) std::swap(r.lb, r.ub);
}

// Does every row with a multiplier hold with equality at x, at the side that the multiplier names?
bool tight_at(const Sys& s, const std::vector<long long>& y, const std::vector<double>& x) {
  for (size_t i = 0; i < s.rows.size(); ++i) {
    double sum = 0.0;
    for (const auto& [j, v] : s.rows[i].a) sum += v * x[j];
    if ((y[i] > 0 && sum != s.rows[i].ub) || (y[i] < 0 && sum != s.rows[i].lb)) return false;
  }
  return true;
}

// The rows found with their tight inequalities, summed up as integers.
void check_counted_found(const Sys& s, const ParityInfeasResult& r) {
  CHECK(!r.rows.empty());
  std::vector<long long> sum(s.cols.size(), 0);
  long long side = 0;
  for (Index i : r.rows) {
    const Sys::Row& row = s.rows[i];
    const long long y = r.counted.y.empty() ? 0 : r.counted.y[i];
    CHECK(row.lb == row.ub || y != 0);
    side += std::llround(y > 0 ? row.ub : row.lb);
    for (const auto& [j, v] : row.a) {
      CHECK(s.cols[j].integer && is_whole(v));
      sum[j] += std::llround(v);
    }
  }
  CHECK(side % 2 != 0);
  CHECK(std::all_of(sum.begin(), sum.end(), [](long long v) { return v % 2 == 0; }));
}

// Up to 13 columns in 2 to 4 groups. Of a group a number of units is taken, a unit fills some places, and the places have
// room for just that or for one or two units more. In most systems the places have hidden colours, and a unit of a group
// always fills an odd number of coloured ones or always an even one, so that counting them modulo two says something. The
// groups are the equations, or in a mirrored system half of the places are, so that the second reading is needed; there one
// group is always odd and one even. Rows without a column are avoided (as equations they would be 0 = 1, which nobody has
// to count for). Some rows negated or scaled, some columns shifted, fixed or general integers, sometimes a row besides.
Sys supply_and_demand(std::mt19937& rng, bool mirrored) {
  auto pick = [&rng](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  Sys s;
  const int groups = pick(2, 4), fill = std::clamp(pick(0, 4), 1, 3), over = std::max(0, pick(-2, 2));
  std::vector<int> need, room, colour;
  int units = over;
  for (int g = 0; g < groups; ++g) need.push_back(pick(0, 3) ? 1 : 2), units += fill * need[g];
  while (units > 0) {
    room.push_back(std::min(units, pick(0, 3) ? 1 : 2));
    colour.push_back(pick(0, 1));
    units -= room.back();
  }
  const int places = static_cast<int>(room.size());
  const bool coloured = pick(0, 9) < 7;
  std::vector<char> filled(places, 0);
  for (int g = 0; g < groups; ++g) {
    const bool least = mirrored || pick(0, 4) == 0;
    s.row(need[g], least ? kInf : need[g], {});
  }
  for (int k = 0; k < places; ++k) s.row(mirrored && pick(0, 1) ? room[k] : -kInf, room[k], {});
  for (int g = 0; g < groups; ++g) {
    const int odd = mirrored && g < 2 ? 1 - g : pick(0, 1);
    int want = pick(2, groups > 3 ? 4 : 5);
    for (int t = 0; t < 200 && want > 0 && s.cols.size() < 13; ++t) {
      std::vector<int> at(places, 0);
      int sum = 0;
      for (int f = 0; f < fill; ++f) {
        int k = pick(0, places - 1);
        for (int again = 0; again < 4 && filled[k]; ++again) k = pick(0, places - 1);
        ++at[k], sum += colour[k];
      }
      if (coloured && sum % 2 != odd && (t < 100 || !s.rows[g].a.empty())) continue;
      const double ub = pick(0, 6) ? 1.0 : 2.0;
      const int c = s.col(pick(0, 32) ? 0.0 : 1.0, ub, true, pick(-1, 2));
      s.rows[g].a.push_back({c, 1.0});
      for (int k = 0; k < places; ++k) {
        if (at[k]) s.rows[groups + k].a.push_back({c, static_cast<double>(at[k])}), filled[k] = 1;
      }
      --want;
    }
  }
  const int most = pick(0, 3) ? 1 : 3;  // a row scaled alone seldom adds up any more: in a quarter of the systems only
  for (int i = 0; i < groups + places; ++i) scale(s, i, pick(1, most) * (pick(0, 3) ? 1.0 : -1.0));
  if (pick(0, 4) == 0) {
    Terms a;
    for (int j = 0; j < static_cast<int>(s.cols.size()); ++j) {
      if (const int v = pick(-2, 2)) a.push_back({j, static_cast<double>(v)});
    }
    s.row(-kInf, pick(0, 3), a);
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
  // The floors only say that the draw reaches each case. The counts are not the code's: std::uniform_int_distribution
  // and std::shuffle differ between standard libraries, so each platform draws other systems. Refuted seen: 2094 (Mac),
  // 2142 and 2151 (Linux).
  CHECK(found > 1000);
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
  CHECK_EQ(PresolveOptions::from_env().parity_infeas, 2);
  SolverParams one = quiet();
  one.node_limit = 1;
  CHECK_EQ(runs([&] { solve(odd, one); }), 1);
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

// ---- Counted rows (MILP_PARITY_INFEAS=2; T-1411) ----

// Langford pairings of order 1 to 12: found where there is none, never where a point exists; the rows in other forms.
TEST(parity_infeas_counted_langford) {
  for (int n = 1; n <= 12; ++n) {
    const Sys s = langford(n, 2 * n);
    const std::vector<double> x = langford_point(n, 2 * n);
    const bool point = !x.empty();
    CHECK_EQ(point, n % 4 == 0 || n % 4 == 3);
    if (point) CHECK(feasible_at(s, x));
    auto check = [&](const Sys& t, Index tight) {
      const ParityInfeasResult r = run(t, counted());
      CHECK_EQ(r.counted.rows, tight);
      CHECK_EQ(r.outcome == Outcome::Found, !point);
      if (!point) check_counted_found(t, r);
      if (point && tight > 0) CHECK(tight_at(t, r.counted.y, x));
      return r;
    };
    if (n == 1) {  // its number has no column: 0 = 1
      CHECK(run(s).outcome == Outcome::Found);
      check(s, 0);
      continue;
    }
    const ParityInfeasResult r = check(s, 2 * n);
    CHECK_EQ(r.counted.supply, 2 * n);
    CHECK_EQ(r.counted.demand, n);
    CHECK_EQ(r.counted.parts, 1);
    CHECK_EQ(r.equations, 3 * n);
    CHECK(run(s).outcome != Outcome::Found);  // the n equations alone
    CHECK(run(s).counted.y.empty());

    Sys t = s;  // the places as equations: then nothing has to be counted
    for (int i = n; i < 3 * n; ++i) t.rows[i].lb = 1.0;
    check(t, 0);
    CHECK_EQ(run(t).outcome == Outcome::Found, !point);
    for (int k = 0; k < n; ++k) t.rows[k].ub = kInf;  // and the numbers at least once: the second reading
    check(t, n);
    t = s;
    for (int i = 0; i < 3 * n; ++i) scale(t, i, -1.0);
    check(t, 2 * n);
    t = s;  // all places and one number times 3: it is taken twice, the others six times
    for (int i = n; i < 3 * n; ++i) scale(t, i, 3.0);
    scale(t, 0, 3.0);
    const std::vector<long long> y = check(t, 2 * n).counted.y;
    CHECK(y[0] == -2 && y[1] == -6 && y[n] == 1);
    // One row alone times 3 is the same row, but it does not add up any more, since a supply row is laid out once. A number
    // times 3 does not fit into the two units that each of its columns has: nothing is claimed.
    auto nothing = [&](const Sys& u) {
      const ParityInfeasResult q = run(u, counted());
      CHECK(q.counted.y.empty() && q.counted.rows == 0 && q.outcome != Outcome::Found);
    };
    t = s;
    scale(t, 0, 3.0);
    nothing(t);
    // The first place times 3 offers two units more, 2n + 2, and every number is still taken twice: nothing is claimed. But
    // in order 2 the number 2 has one column only, over the first place, and is taken four times: 2 * 1 + 4 * 1 = 3 + 3.
    t = s;
    scale(t, n, 3.0);
    if (n == 2) check(t, 4);
    else nothing(t);
    // One place more, one unit left over: nothing is said, and there is a point more often.
    const Sys more = langford(n, 2 * n + 1);
    const ParityInfeasResult q = run(more, counted());
    CHECK(q.counted.y.empty() && q.counted.rows == 0 && q.counted.parts == 0);
    CHECK(q.outcome != Outcome::Found);
    CHECK(feasible_at(more, langford_point(n, 2 * n + 1)));
  }
  // Order 26 is ponderthis0517-inf: the numbers of T-1408's count, with the work of the proof.
  const ParityInfeasResult r = run(langford(26, 52), counted());
  CHECK(r.outcome == Outcome::Found);
  CHECK_EQ(r.counted.rows, 52);
  CHECK_EQ(r.rows.size(), 39u);
  CHECK_EQ(r.work, 92182);
}

// 9 teams meet each other once: not in 8 rounds, since one of them would rest in each, but in 9.
TEST(parity_infeas_counted_league) {
  const Sys s = league(9, 8);
  CHECK(run(s).outcome != Outcome::Found);
  const ParityInfeasResult r = run(s, counted());
  CHECK(r.outcome == Outcome::Found);
  CHECK_EQ(r.counted.rows, 72);
  CHECK_EQ(r.counted.demand, 36);
  CHECK_EQ(r.rows.size(), 9u);  // the teams of one round
  check_counted_found(s, r);
  Sys t = s;
  for (int i = 0; i < 108; ++i) scale(t, i, i % 2 ? -3.0 : 3.0);
  CHECK(run(t, counted()).outcome == Outcome::Found);
  t = s;
  for (int i = 36; i < 108; ++i) t.rows[i].lb = 1.0;
  CHECK(run(t).outcome == Outcome::Found);
  CHECK(run(t, counted()).outcome == Outcome::Found);

  const Sys nine = league(9, 9);
  std::vector<double> x;  // teams a and b meet in round a + b modulo 9
  for (int a = 0; a < 9; ++a) {
    for (int b = a + 1; b < 9; ++b) {
      for (int k = 0; k < 9; ++k) x.push_back((a + b) % 9 == k);
    }
  }
  CHECK(feasible_at(nine, x));
  const ParityInfeasResult q = run(nine, counted());
  CHECK(q.outcome != Outcome::Found);
  CHECK(q.counted.y.empty());
  // 8 teams in 7 rounds: every row is tight and there is a point (team 7 meets the one that would rest).
  const Sys even = league(8, 7);
  x.clear();
  for (int a = 0; a < 8; ++a) {
    for (int b = a + 1; b < 8; ++b) {
      for (int k = 0; k < 7; ++k) x.push_back((b == 7 ? 2 * a : a + b) % 7 == k);
    }
  }
  CHECK(feasible_at(even, x));
  const ParityInfeasResult e = run(even, counted());
  CHECK(e.outcome != Outcome::Found);
  CHECK_EQ(e.counted.rows, 56);
  CHECK(tight_at(even, e.counted.y, x));
}

// What is read and what is not. The base: 3 teams in 2 rounds (3 pairs, 6 team-rounds, 6 columns).
TEST(parity_infeas_counted_rows) {
  auto tight = [](const std::function<void(Sys&)>& f) {
    Sys s = league(3, 2);
    f(s);
    const ParityInfeasResult r = run(s, counted());
    CHECK_EQ(r.outcome == Outcome::Found, r.counted.rows > 0);
    return r.counted.rows;
  };
  CHECK_EQ(tight([](Sys&) {}), 6);
  // A column: continuous, without a lower bound, with one that is not whole or too large; its upper bound does not matter.
  CHECK_EQ(tight([](Sys& s) { s.cols[0].integer = false; }), 0);
  CHECK_EQ(tight([](Sys& s) { s.cols[0].lb = -kInf; }), 0);
  CHECK_EQ(tight([](Sys& s) { s.cols[0].lb = -0x1p32; }), 0);
  CHECK_EQ(tight([](Sys& s) { s.cols[0].ub = kInf; }), 6);
  // A coefficient: a half, one of the other sign.
  CHECK_EQ(tight([](Sys& s) { s.rows[3].a[0].second = 1.5; }), 0);
  CHECK_EQ(tight([](Sys& s) { s.rows[0].a[0].second = 1.5; }), 0);
  CHECK_EQ(tight([](Sys& s) { s.rows[3].a[0].second = -1.0; }), 0);
  // A side: not whole, one unit more, one less (then no point is left at all, and that is not claimed here).
  CHECK_EQ(tight([](Sys& s) { s.rows[3].ub = 1.5; }), 0);
  CHECK_EQ(tight([](Sys& s) { s.rows[3].ub = 2.0; }), 0);
  CHECK_EQ(tight([](Sys& s) { s.rows[3].ub = 0.0; }), 0);
  CHECK_EQ(tight([](Sys& s) { s.rows[3].ub = kInf; }), 0);
  // A lower side that says nothing beside the upper one; one that does makes the row neither supply nor demand.
  CHECK_EQ(tight([](Sys& s) { s.rows[3].lb = 0.0; }), 6);
  CHECK_EQ(tight([](Sys& s) { s.rows[3].ub = 2.0, s.rows[3].lb = 1.0; }), 0);
  // Counted from the lower bounds: columns from 5 on, and from -3 on.
  for (const double by : {5.0, -3.0}) {
    CHECK_EQ(tight([by](Sys& s) {
      for (Sys::Col& c : s.cols) c.lb += by, c.ub += by;
      for (Sys::Row& r : s.rows) {
        const double sum = by * static_cast<double>(r.a.size());
        r.lb += sum, r.ub += sum;
      }
    }), 6);
  }
  // A column of a demand row in no supply row: it may meet the demand alone, unless it is fixed.
  CHECK_EQ(tight([](Sys& s) { s.rows[0].a.push_back({s.col(), 1.0}); }), 0);
  CHECK_EQ(tight([](Sys& s) { s.rows[0].a.push_back({s.col(0.0, 0.0), 1.0}); }), 6);
  CHECK_EQ(tight([](Sys& s) {
    s.rows[0].a.push_back({s.col(3.0, 3.0), 2.0});
    s.rows[0].lb = s.rows[0].ub = 7.0;
  }), 6);
  CHECK_EQ(tight([](Sys& s) {
    s.rows[3].a.push_back({s.col(3.0, 3.0), 2.0});
    s.rows[3].ub = 7.0;
  }), 6);
  {  // the numbers' size, with all supply in one row: x + y <= b, x >= b - 1, y >= 1
    auto one = [](double b) {
      Sys s;
      s.col(0.0, kInf), s.col(0.0, kInf);
      s.row(-kInf, b, {{0, 1.0}, {1, 1.0}});
      s.row(b - 1.0, kInf, {{0, 1.0}});
      s.row(1.0, kInf, {{1, 1.0}});
      const CountedRows r = counted_rows(problem(s));
      CHECK(r.y.empty() || counted_rows_hold(problem(s), r.y));
      return r.rows;
    };
    CHECK_EQ(one(5.0), 3);
    CHECK_EQ(one(0x1p31), 3);
    CHECK_EQ(one(0x1p31 + 1.0), 0);
    CHECK_EQ(one(0x1p53), 0);
  }
  {  // a row with products besides its matrix entries
    MipProblem p = problem(league(3, 2));
    p.lifted_rows.push_back({3, {}});
    CHECK_EQ(counted_rows(p).rows, 0);
  }
  // Two parts, one of them with a unit left over: only the other one is tight. A fixed column does not join them.
  for (const int link : {0, 1, 2}) {
    Sys s = league(3, 2);
    const Sys b = langford(3, 7);
    const int cols = static_cast<int>(s.cols.size()), rows = static_cast<int>(s.rows.size());
    s.cols.insert(s.cols.end(), b.cols.begin(), b.cols.end());
    for (Sys::Row r : b.rows) {
      for (auto& [j, v] : r.a) j += cols;
      s.rows.push_back(r);
    }
    if (link > 0) {  // a column in a demand row of each, and in no supply row but one: fixed or not
      const int c = s.col(0.0, link == 1 ? 0.0 : 1.0);
      for (int i : {0, rows, rows + 3}) s.rows[i].a.push_back({c, 1.0});
    }
    const ParityInfeasResult r = run(s, counted());
    CHECK_EQ(r.counted.rows, link == 2 ? 0 : 6);
    CHECK_EQ(r.counted.parts, link == 2 ? 0 : 1);
    CHECK_EQ(r.outcome == Outcome::Found, link != 2);
    for (int i = rows; link != 2 && i < static_cast<int>(s.rows.size()); ++i) CHECK_EQ(r.counted.y[i], 0);
  }
  CHECK(counted_rows(problem(Sys{})).y.empty());
}

// The certificate's check on its own: the right multipliers, and every way to be wrong.
TEST(parity_infeas_counted_check) {
  const MipProblem p = problem(league(9, 8));
  const std::vector<long long> y = counted_rows(p).y;
  REQUIRE(y.size() == 108);
  CHECK(counted_rows_hold(p, y));
  CHECK(counted_rows_hold(p, std::vector<long long>(108, 0)));  // says nothing of any row
  for (size_t i = 0; i < y.size(); ++i) {
    for (const long long by : {-1LL, 1LL, -y[i], 1LL << 40}) {
      std::vector<long long> z = y;
      z[i] += by;
      CHECK(!counted_rows_hold(p, z));
    }
  }
  std::vector<long long> z = y;
  for (long long& v : z) v *= 1000000007;  // a multiple is as good
  CHECK(counted_rows_hold(p, z));
  for (long long& v : z) v = -v;  // the open sides of the places
  CHECK(!counted_rows_hold(p, z));
  z = y, z.pop_back();
  CHECK(!counted_rows_hold(p, z));
  z = y, z.push_back(0);
  CHECK(!counted_rows_hold(p, z));
  CHECK(!counted_rows_hold(p, {}));

  // It has to hold before an inequality is taken for an equation, whatever the rows are; without it none is.
  const std::vector<Index> round{36, 44, 52, 60, 68, 76, 84, 92, 100};
  CHECK(parity_contradiction(p, round, &y));
  CHECK(!parity_contradiction(p, round));
  z = y, z[0] -= 1;
  CHECK(!parity_contradiction(p, round, &z));
  z.assign(108, 0);
  CHECK(!parity_contradiction(p, round, &z));

  // x + y + z <= 2 with x >= 1 and y >= 1 in rows: z is left with 1, so its lower bound is needed; no upper one is.
  const std::vector<long long> w{1, -1, -1};
  auto holds = [](const std::vector<long long>& v, const std::function<void(Sys&)>& f) {
    Sys s;
    s.col(0.0, 3.0), s.col(0.0, 3.0), s.col(0.0, 3.0);
    s.row(-kInf, 2.0, {{0, 1.0}, {1, 1.0}, {2, 1.0}});
    s.row(1.0, kInf, {{0, 1.0}}), s.row(1.0, kInf, {{1, 1.0}});
    f(s);
    return counted_rows_hold(problem(s), v);
  };
  CHECK(holds(w, [](Sys&) {}));
  CHECK(holds(w, [](Sys& s) { for (Sys::Col& c : s.cols) c.ub = kInf; }));
  CHECK(holds(w, [](Sys& s) { s.cols[0].lb = s.cols[1].lb = -kInf; }));
  CHECK(!holds(w, [](Sys& s) { s.cols[2].lb = -kInf; }));
  CHECK(!holds(w, [](Sys& s) { s.cols[2].lb = -1.0; }));
  CHECK(!holds(w, [](Sys& s) { s.cols[2].lb = 0.5; }));
  CHECK(!holds(w, [](Sys& s) { s.cols[2].lb = 1.0; }));  // no point is left: not claimed
  CHECK(!holds(w, [](Sys& s) { s.rows[0].ub = kInf; }));
  CHECK(!holds(w, [](Sys& s) { s.rows[1].lb = -kInf; }));
  CHECK(!holds(w, [](Sys& s) { s.rows[1].lb = 0.5, s.rows[2].lb = 1.5; }));  // it adds up, but in halves
  CHECK(!holds(w, [](Sys& s) { s.rows[0].a[0].second = s.rows[1].a[0].second = 1.5; }));
  // The negated form needs the upper bound: -x - y - z >= -2, z in [-3, 0] with the coefficient -1.
  const std::vector<long long> u{1, -1, -1};
  auto turned = [](double ub) {
    return [ub](Sys& s) { s.rows[0].a[2].second = -1.0, s.cols[2].lb = -3.0, s.cols[2].ub = ub; };
  };
  CHECK(holds(u, turned(0.0)));
  CHECK(!holds(u, turned(kInf)));
  CHECK(!holds(u, turned(1.0)));
  // Products and sums beyond 64 bits: refused, also where they would wrap round to the right number.
  constexpr long long kBig = 1LL << 62;
  CHECK(holds({kBig, -kBig, -kBig}, [](Sys& s) { s.rows[0].ub = 0.0, s.rows[1].lb = s.rows[2].lb = 0.0; }));
  CHECK(!holds({kBig, -kBig, -kBig}, [](Sys&) {}));
  CHECK(!holds({std::numeric_limits<long long>::min(), 0, 0}, [](Sys& s) { s.rows[0].lb = 0.0; }));
  CHECK(!holds({0, std::numeric_limits<long long>::min(), 0}, [](Sys&) {}));
  CHECK(!holds({4, 0, 0}, [](Sys& s) {  // 4 * 2^62 = 2^64 is 0 in 64 bits, but a coefficient ends at 2^31
    s.rows[0] = {-kInf, 0.0, {{0, 0x1p62}}};
    s.cols[0].lb = -1.0;
  }));
  CHECK(!holds({1LL << 33, 1LL << 33, 0}, [](Sys& s) {  // 2^33 * 2^31 = 2^64
    for (int i : {0, 1}) s.rows[i] = {-kInf, 0.0, {{0, 0x1p31}}};
    s.cols[0].lb = -1.0;
  }));
  {
    MipProblem q = p;
    q.lifted_rows.push_back({40, {}});
    CHECK(!counted_rows_hold(q, y));
    CHECK(!parity_contradiction(q, round, &y));
  }
}

// At least 500 small systems of both kinds against every point: no contradiction where there is one, and every row called
// tight is met with equality at each. Then the check alone, on multipliers that nothing has chosen.
TEST(parity_infeas_counted_enumeration) {
  for (const bool mirrored : {false, true}) {
    long long points = 0, tight = 0, tight_points = 0, found = 0, equations_alone = 0, held = 0;
    for (int it = 0; it < 1000; ++it) {
      std::mt19937 rng((mirrored ? 14120000u : 14110000u) + static_cast<unsigned>(it));
      const Sys s = supply_and_demand(rng, mirrored);
      const MipProblem p = problem(s);
      const ParityInfeasResult before = parity_infeas(p), r = parity_infeas(p, counted());
      const bool point = has_point(s);
      CHECK(!(r.outcome == Outcome::Found && point));
      CHECK(!(before.outcome == Outcome::Found && r.outcome != Outcome::Found));
      if (r.outcome == Outcome::Found) check_counted_found(s, r);
      CHECK_EQ(r.counted.y.empty(), r.counted.rows == 0);
      if (r.counted.rows > 0) {
        CHECK(counted_rows_hold(p, r.counted.y));
        CHECK(!any_point(s, [&](const std::vector<double>& x) { return !tight_at(s, r.counted.y, x); }));
      }
      points += point, tight += r.counted.rows > 0, tight_points += r.counted.rows > 0 && point;
      found += r.outcome == Outcome::Found, equations_alone += before.outcome == Outcome::Found;
      // The multipliers with one or two of them changed, or all of them small numbers.
      for (int k = 0; k < 20; ++k) {
        std::vector<long long> y = r.counted.y;
        if (y.empty() || k % 2) {
          y.assign(s.rows.size(), 0);
          for (long long& v : y) v = static_cast<long long>(rng() % 5) - 2;
        } else {
          for (int c = 0; c <= k % 4 / 2; ++c) y[rng() % y.size()] += rng() % 2 ? 1 : -1;
        }
        if (!counted_rows_hold(p, y)) continue;
        ++held;
        CHECK(!any_point(s, [&](const std::vector<double>& x) { return !tight_at(s, y, x); }));
      }
    }
    std::printf("  %s: %lld with a point; tight rows in %lld (%lld with a point), %lld refuted (%lld by the equations alone), "
                "%lld other multipliers held\n", mirrored ? "mirrored" : "plain", points, tight, tight_points, found,
                equations_alone, held);
    CHECK(points > 100);
    CHECK(tight > 100);
    CHECK(tight_points > 20);
    CHECK(found > equations_alone + 20);
    CHECK(held > 20);
  }
}

// The limits: the caller's stop before every pass, in both readings; the elimination's work limit; the work is linear.
TEST(parity_infeas_counted_limits) {
  const MipProblem p = problem(langford(10, 20));
  // Asked before each pass: three times in the first reading; the second has no demand and ends after its first pass.
  int asks = 0;
  const CountedRows full = counted_rows(p, [&asks] { return ++asks, false; });
  CHECK_EQ(asks, 4);
  CHECK_EQ(full.rows, 20);
  for (int at = 1; at <= 4; ++at) {  // 1: before the first reading; 4: between the two
    int k = 0;
    const CountedRows r = counted_rows(p, [&k, at] { return ++k == at; });
    CHECK(r.stopped && r.y.empty() && r.rows == 0);
    CHECK_EQ(k, at);
    CHECK(at == 1 ? r.work == 0 || r.work == p.num_rows() : r.work > 0);
    CHECK(r.work < full.work);
    k = 0;
    ParityInfeasOptions o = counted();
    o.stop = [&k, at] { return ++k == at; };
    CHECK(parity_infeas(p, o).outcome == Outcome::Stopped);
  }
  {  // both readings in full: groups as equations and as least numbers, places as equations and as most
    Sys s = league(3, 2);
    const Sys b = league(3, 2);
    for (size_t j = 0; j < b.cols.size(); ++j) s.col();
    for (size_t i = 0; i < b.rows.size(); ++i) {
      Sys::Row r = b.rows[i];
      for (auto& [j, v] : r.a) j += 6;
      if (i < 3) r.ub = kInf; else r.lb = 1.0;
      s.rows.push_back(r);
    }
    const MipProblem q = problem(s);
    asks = 0;
    const CountedRows r = counted_rows(q, [&asks] { return ++asks, false; });
    CHECK_EQ(asks, 6);
    CHECK_EQ(r.rows, 9);  // 6 places by the first reading, 3 least numbers by the second
    CHECK(counted_rows_hold(q, r.y));
    CHECK_EQ(r.work, 2 * (2 * q.num_rows() + q.num_cols() + 5 * q.A.nnz()) + q.num_rows());
  }
  // The elimination: no answer below the work that it takes, and nothing claimed.
  const ParityInfeasResult all = parity_infeas(p, counted());
  CHECK(all.outcome == Outcome::Found && all.classes > 0);
  long long without = 0;
  bool seen = false;
  for (long long w = 0; w <= 40000; w += 500) {
    ParityInfeasOptions o = counted();
    o.max_work = w;
    const ParityInfeasResult r = parity_infeas(p, o);
    CHECK(r.outcome == Outcome::Found || (r.outcome == Outcome::Budget && r.rows.empty()));
    CHECK(!seen || r.outcome == Outcome::Found);
    seen = seen || r.outcome == Outcome::Found;
    without += r.outcome == Outcome::Budget;
  }
  CHECK(seen);
  CHECK(without > 1);
  // 900 rows in classes of their own over 134,550 columns do not fit into the default limit: the elimination is not begun.
  const Sys big = langford(300, 600);
  const ParityInfeasResult r = run(big, counted());
  CHECK(r.outcome == Outcome::Budget && r.rows.empty());
  CHECK_EQ(r.counted.rows, 600);
  long long nnz = 0;
  for (const Sys::Row& row : big.rows) nnz += static_cast<long long>(row.a.size());
  CHECK(r.counted.work <= 10 * nnz);
}

// The presolve: value 2 finds what value 1 does not, and changes nothing else.
TEST(parity_infeas_counted_presolve) {
  const Logger log(0);
  auto options = [](int level) {
    PresolveOptions o;
    o.threads = 1;
    o.parity_infeas = level;
    return o;
  };
  Presolver pre;
  const MipProblem p = problem(league(9, 8));
  CHECK(pre.run(p, options(2), log) == PresolveStatus::Infeasible);
  CHECK_EQ(pre.stats().parity_infeas_rows, 9);
  CHECK(pre.run(p, options(1), log) == PresolveStatus::Reduced);
  CHECK_EQ(pre.stats().parity_infeas_rows, 0);
  std::atomic<bool> stop{true};
  PresolveOptions o = options(2);
  o.stop = &stop;
  CHECK(pre.run(p, o, log) != PresolveStatus::Infeasible);
  int found = 0;
  for (int it = 0; it < 300; ++it) {
    std::mt19937 rng(14130000u + static_cast<unsigned>(it));
    const Sys s = supply_and_demand(rng, it % 2);
    const MipProblem q = problem(s);
    const PresolveStatus one = pre.run(q, options(1), log);  // often Infeasible too, by the steps after the proof
    const Index rows = pre.reduced().num_rows(), cols = pre.reduced().num_cols();
    const PresolveStatus two = pre.run(q, options(2), log);
    if (parity_infeas(q, counted()).outcome == Outcome::Found) {
      CHECK(two == PresolveStatus::Infeasible);
      CHECK(!has_point(s));
      ++found;
      continue;
    }
    CHECK(two == one);
    CHECK_EQ(pre.reduced().num_rows(), rows);
    CHECK_EQ(pre.reduced().num_cols(), cols);
  }
  CHECK(found > 20);
}

// The solver: where value 2 is asked for, where it is switched off, and what it answers.
TEST(parity_infeas_counted_solver) {
  milp_test::ScopedEnv env("MILP_PARITY_INFEAS", nullptr);
  auto runs = [](const std::function<void()>& f) {
    const long long before = parity_infeas_runs();
    f();
    return parity_infeas_runs() - before;
  };
  auto level = [] { return PresolveOptions::from_env().parity_infeas; };
  CHECK_EQ(level(), 2);  // the default since T-1422
  for (const auto& [text, value] : {std::pair<const char*, int>{"", 2}, {"0", 0}, {"1", 1}, {"2", 2}, {"7", 2}}) {
    env.set("MILP_PARITY_INFEAS", text);
    CHECK_EQ(level(), value);
  }
  const milp_test::ScopedEnv orbits("MILP_ORBIT_PROOF", "0");  // it proves this league infeasible at no node too
  const Model m = league(9, 8).model();
  SolverParams one = quiet();
  one.node_limit = 1;
  // `proof`: the solve ends before the search, at no node. Without the proof the root's cuts may end it too, at one node
  // (they do with MILP_CUT_OFF_KEEP=1, the default since T-1389): right as well, but not this proof's answer.
  auto solved = [&runs](const Model& k, const SolverParams& p, bool proof, long long asked) {
    CHECK_EQ(runs([&] {
      const SolveResult r = solve(k, p);
      CHECK_EQ(r.status == Status::Infeasible && r.stats.nodes == 0, proof);
      CHECK(!r.has_solution);
    }), asked);
  };
  env.set("MILP_PARITY_INFEAS", "2");
  solved(m, quiet(), true, 1);
  env.set("MILP_PARITY_INFEAS", "1");  // the equations alone say nothing here
  solved(m, one, false, 1);
  env.set("MILP_PARITY_INFEAS", "2");
  {
    SolverParams p = one;  // --no-presolve
    p.presolve = false;
    solved(m, p, false, 0);
  }
  {
    const milp_test::ScopedEnv off("MILP_PRESOLVE_OFF", "parity_infeas");
    CHECK_EQ(level(), 0);
    solved(m, one, false, 0);
  }
  {  // not the user's own model any more (SearchOptions::as_given): a semi-integer column, an indicator row
    Model k = m;
    k.col_type[0] = VarType::SemiInteger;
    k.col_lb[0] = 1.0, k.col_ub[0] = 3.0;
    CHECK_EQ(runs([&] { solve(k, one); }), 0);
    Model q = m;
    IndicatorConstraint c;
    c.binary = 0, c.cols = {1, 2}, c.coefs = {1.0, 1.0}, c.lb = c.ub = 1.0;
    q.indicators.push_back(c);
    CHECK_EQ(runs([&] { solve(q, one); }), 0);
  }
  // Every answer against every point.
  long long infeasible = 0;
  for (int it = 0; it < 300; ++it) {
    std::mt19937 rng(14140000u + static_cast<unsigned>(it));
    const Sys s = supply_and_demand(rng, it % 2);
    const SolveResult r = solve(s.model(), quiet());
    double best = kInf;
    any_point(s, [&](const std::vector<double>& x) {
      double cost = 0.0;
      for (size_t j = 0; j < x.size(); ++j) cost += s.cols[j].cost * x[j];
      best = std::min(best, cost);
      return false;
    });
    CHECK(r.status == (best < kInf ? Status::Optimal : Status::Infeasible));
    if (best < kInf) CHECK(std::abs(r.objective - best) < 1e-6);
    infeasible += best == kInf;
  }
  CHECK(infeasible > 50);
}

// Not in a sub-MIP nor in a restart, whose rows are a presolve's: once a solve.
TEST(parity_infeas_counted_once) {
  const milp_test::ScopedEnv env("MILP_PARITY_INFEAS", "2");
  Sys s = league(6, 5);
  std::mt19937 rng(17);
  const int first = static_cast<int>(s.cols.size());
  for (int k = 0; k < 40; ++k) s.col(0.0, 1.0, true, -1.0 - static_cast<double>(rng() % 20));
  for (int i = 0; i < 8; ++i) {
    Terms a;
    for (int k = 0; k < 40; ++k) a.push_back({first + k, 5.0 + static_cast<double>(rng() % 90)});
    s.row(-kInf, 700.0, a);
  }
  CHECK_EQ(run(s, counted()).counted.rows, 30);
  SolverParams p = quiet();
  p.node_limit = 2000;
  const long long before = parity_infeas_runs();
  const SolveResult r = solve(s.model(), p);
  CHECK(r.stats.nodes > 1);
  CHECK(r.has_solution);
  CHECK_EQ(parity_infeas_runs() - before, 1);
}
