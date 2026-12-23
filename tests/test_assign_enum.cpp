// MILP_ASSIGN_ENUM (T-0740; solver/assign_enum.hpp; on by default since T-0802): fully linked assignments solved by
// enumeration. The oracles share nothing with it: the price of every permutation from the generator's own costs, and
// for models whose equations were changed every choice of the products of every permutation, held against every row as
// written here. The first tests look at the enumeration alone (its answers, its proof broken on purpose as their
// control, each of its exits at every place it can fall), the next at what is read from a model, the others at whole
// solves.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/assign_enum.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// ---- models and oracles -------------------------------------------------------------------------------------------

constexpr double kMaxSum = 9007199254740991.0;  // 2^53 - 1

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}
template <class T>
void shuffle(Rng& rng, std::vector<T>& v) {
  for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[static_cast<size_t>(draw(rng, 0, static_cast<int>(i) - 1))]);
}

// A model as a list of columns and rows, to be changed entry by entry before it is built.
struct Draft {
  struct Col {
    double cost = 0.0, lb = 0.0, ub = 1.0;
    VarType type = VarType::Binary;
  };
  struct Row {
    double lb = 0.0, ub = 0.0;
    std::vector<std::pair<int, double>> a;  // column, value
    int owner = -1;                         // the base column of an equation with side 0
  };
  int n = 0;
  std::vector<Col> cols;  // the n^2 base columns (a n + b), then the products
  std::vector<Row> rows;  // the n equations of the a, the n of the b, then 2n - 2 per base column
  std::vector<int> pair;  // per two base columns their product, or -1

  int cells() const { return n * n; }
  int product(int p, int q) const { return pair[static_cast<size_t>(p * cells() + q)]; }
  double base_cost(int p) const { return cols[static_cast<size_t>(p)].cost; }
  double product_cost(int p, int q) const { return cols[static_cast<size_t>(product(p, q))].cost; }
};

// Row-major base columns, then the products of p < q in lexicographic order; cost(column) in this order.
Draft draft(int n, const std::function<double(int)>& cost) {
  Draft d;
  d.n = n;
  const int cells = n * n;
  d.pair.assign(static_cast<size_t>(cells * cells), -1);
  const auto add = [&] {
    d.cols.emplace_back();
    d.cols.back().cost = cost(static_cast<int>(d.cols.size()) - 1);
  };
  const auto together = [n](int p, int q) { return p / n != q / n && p % n != q % n; };
  for (int p = 0; p < cells; ++p) add();
  for (int p = 0; p < cells; ++p) {
    for (int q = p + 1; q < cells; ++q) {
      if (!together(p, q)) continue;
      d.pair[static_cast<size_t>(p * cells + q)] = d.pair[static_cast<size_t>(q * cells + p)] = static_cast<int>(d.cols.size());
      add();
    }
  }
  const auto in_row = [n](int r, int p) { return r < n ? p / n == r : p % n == r - n; };
  for (int r = 0; r < 2 * n; ++r) {
    d.rows.push_back({1.0, 1.0, {}, -1});
    for (int p = 0; p < cells; ++p) {
      if (in_row(r, p)) d.rows.back().a.push_back({p, 1.0});
    }
  }
  for (int p = 0; p < cells; ++p) {
    for (int r = 0; r < 2 * n; ++r) {
      if (in_row(r, p)) continue;
      d.rows.push_back({0.0, 0.0, {{p, -1.0}}, p});
      for (int q = 0; q < cells; ++q) {
        if (in_row(r, q) && together(p, q)) d.rows.back().a.push_back({d.product(p, q), 1.0});
      }
    }
  }
  return d;
}

// Small costs, so with ties, or larger ones that differ.
Draft random_draft(Rng& rng, int n, int highest) {
  return draft(n, [&](int) { return static_cast<double>(draw(rng, 0, highest)); });
}

// The model: as written, or with the rows and columns in a random order, random names, and half of the equations with side
// 0 multiplied by -1. place: where each column of the draft went.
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
    const double sign = rng && r.lb == 0.0 && r.ub == 0.0 && draw(*rng, 0, 1) ? -1.0 : 1.0;
    const Index row = b.add_row((rng ? "c" + std::to_string((*rng)()) + "_" : "r") + std::to_string(i), r.lb, r.ub);
    for (const auto& [j, v] : r.a) b.add_coef(row, at[static_cast<size_t>(j)], sign * v);
  }
  if (place) *place = at;
  return b.build();
}

double price(const Draft& d, const std::vector<int>& b) {
  double sum = 0.0;
  for (int a = 0; a < d.n; ++a) {
    const int p = a * d.n + b[static_cast<size_t>(a)];
    sum += d.base_cost(p);
    for (int e = 0; e < a; ++e) sum += d.product_cost(p, e * d.n + b[static_cast<size_t>(e)]);
  }
  return sum;
}

// The least price of all permutations.
double best_of_permutations(const Draft& d) {
  std::vector<int> b(static_cast<size_t>(d.n));
  std::iota(b.begin(), b.end(), 0);
  double best = kInf;
  do {
    best = std::min(best, price(d, b));
  } while (std::next_permutation(b.begin(), b.end()));
  return best;
}

// The optimum where the equations with side 0 were changed, those with side 1 and the columns' number were not: every
// permutation with every choice of all its products (the others are 0: each stays in an equation of both its base columns).
// kInf: no solution. For n = 3 and 4.
double best_of_points(const Draft& d) {
  std::vector<int> b(static_cast<size_t>(d.n));
  std::iota(b.begin(), b.end(), 0);
  double best = kInf;
  do {
    std::vector<int> products;
    std::vector<double> x(d.cols.size(), 0.0);
    for (int a = 0; a < d.n; ++a) {
      const int p = a * d.n + b[static_cast<size_t>(a)];
      x[static_cast<size_t>(p)] = 1.0;
      for (int e = 0; e < a; ++e) products.push_back(d.product(p, e * d.n + b[static_cast<size_t>(e)]));
    }
    for (uint32_t s = 0; s < uint32_t{1} << products.size(); ++s) {
      for (size_t k = 0; k < products.size(); ++k) x[static_cast<size_t>(products[k])] = s >> k & 1 ? 1.0 : 0.0;
      const bool holds = std::all_of(d.rows.begin(), d.rows.end(), [&](const Draft::Row& r) {
        double sum = 0.0;
        for (const auto& [j, v] : r.a) sum += v * x[static_cast<size_t>(j)];
        return sum >= r.lb && sum <= r.ub;
      });
      if (!holds) continue;
      double value = 0.0;
      for (size_t j = 0; j < x.size(); ++j) value += d.cols[j].cost * x[j];
      best = std::min(best, value);
    }
  } while (std::next_permutation(b.begin(), b.end()));
  return best;
}

AssignInstance read(const Model& m, int broken = 0) {
  AssignInstance in;
  const char* reason = "";
  long long looked = 0;
  REQUIRE(assign_enum_read(m, &in, &reason, &looked, broken));
  return in;
}

// The reason why it is not read; empty if it is.
std::string refused(const Model& m, long long* looked = nullptr) {
  AssignInstance in;
  const char* reason = "";
  long long seen = -1;
  const bool ok = assign_enum_read(m, &in, &reason, &seen);
  if (looked) *looked = seen;
  CHECK_EQ(ok, *reason == '\0');
  return reason;
}

// A finished enumeration with the optimum, whose permutation has this cost on the model itself.
bool right(const Model& m, const AssignInstance& in, const AssignEnumResult& r, double best) {
  if (r.end != AssignEnumEnd::Complete || !r.has_point || static_cast<double>(r.cost) != best) return false;
  const std::vector<double> x = assign_enum_point(in, r.choice);
  return m.violation(x).max() == 0.0 && m.objective_value(x) == best;
}

// Takes the products z and w of one base column x out of two of its equations and puts each into the other's: every column
// keeps its number of entries and its two base columns, every row its size. False where they cannot be exchanged.
bool exchange_links(Rng& rng, Draft& d) {
  const int each = 2 * d.n - 2, first = 2 * d.n + each * draw(rng, 0, d.cells() - 1);
  const int i = first + draw(rng, 0, each - 1), k = first + draw(rng, 0, each - 1);
  if (i == k) return false;
  auto &r = d.rows[static_cast<size_t>(i)].a, &s = d.rows[static_cast<size_t>(k)].a;
  auto &z = r[static_cast<size_t>(draw(rng, 1, d.n - 1))], &w = s[static_cast<size_t>(draw(rng, 1, d.n - 1))];
  const auto has = [](const std::vector<std::pair<int, double>>& row, int j) {
    return std::any_of(row.begin(), row.end(), [j](const auto& e) { return e.first == j; });
  };
  if (has(r, w.first) || has(s, z.first)) return false;
  std::swap(z, w);
  return true;
}

// Whether the equations of every base column are those of the model as it was, in any order.
bool same_links(const Draft& d, const Draft& e) {
  const auto sets = [](const Draft& m) {
    std::vector<std::vector<int>> all;
    for (const Draft::Row& r : m.rows) {
      std::vector<int> s{r.owner};
      for (const auto& c : r.a) s.push_back(c.first);
      std::sort(s.begin() + 1, s.end());
      all.push_back(s);
    }
    std::sort(all.begin(), all.end());
    return all;
  };
  return sets(d) == sets(e);
}

}  // namespace

// ---- the enumeration ----------------------------------------------------------------------------------------------

TEST(assign_enum_against_every_permutation) {
  Rng rng(1);
  long long states = 0;
  for (const int n : {3, 4, 5, 6, 7, 8}) {
    const int count = milp_test::sanitized_count(n < 7 ? 120 : n == 7 ? 40 : 10, 10);
    for (int i = 0; i < count; ++i) {
      const int highest[] = {0, 1, 3, 100, 1000000};
      const Draft d = random_draft(rng, n, highest[i % 5]);
      const Model m = build(d, i % 2 ? &rng : nullptr);
      const AssignInstance in = read(m);
      CHECK_EQ(in.n, n);
      const AssignEnumResult r = assign_enum_search(in, {});
      CHECK(right(m, in, r, best_of_permutations(d)));
      states += r.states;
      // Costs that are all equal: the first permutation, and nothing after it.
      if (i % 5 == 0) CHECK(r.states <= n * n + 1);
    }
  }
  std::printf("  %lld partial permutations\n", states);
}

// The sizes of the pilot and the one before it, with costs that are not symmetric.
TEST(assign_enum_large_sizes) {
  Rng rng(2);
  for (const int n : {9, 10}) {
    if (milp_test::kSanitized && n == 10) continue;
    const Draft d = random_draft(rng, n, 100);
    const Model m = build(d, &rng);
    const AssignInstance in = read(m);
    const AssignEnumResult r = assign_enum_search(in, {});
    CHECK(right(m, in, r, best_of_permutations(d)));
    std::printf("  n = %d: %lld partial permutations\n", n, r.states);
  }
}

// Costs per b and products per b, b' only: every permutation has the same price, and the least costs per a do not see it.
// Nothing is pruned before the last choices: near the 9,864,101 partial permutations that the cap allows, never past it.
TEST(assign_enum_all_ties) {
  for (const int n : {4, 6, 8, 10}) {
    if (milp_test::kSanitized && n == 10) continue;
    Draft d = draft(n, [](int) { return 0.0; });
    double all = 0.0;
    for (int b = 0; b < n; ++b) all += 1 + b;
    for (int p = 0; p < d.cells(); ++p) d.cols[static_cast<size_t>(p)].cost = 1 + p % n;
    const Model m = build(d);
    const AssignInstance in = read(m);
    const AssignEnumResult r = assign_enum_search(in, {});
    CHECK(right(m, in, r, all));
    CHECK(r.states <= kAssignEnumStates);
    std::printf("  n = %d: %lld partial permutations\n", n, r.states);
  }
  long long all = 0, level = 1;
  for (int k = 0; k <= AssignInstance::kMaxSize; ++k) all += level, level *= AssignInstance::kMaxSize - k;
  CHECK_EQ(all, kAssignEnumStates);
}

// The control of the tests above: each step of the proof left out must give a wrong answer that they see.
TEST(assign_enum_broken_proofs_are_seen) {
  for (int broken = 0; broken <= 4; ++broken) {
    Rng rng(3);
    int wrong = 0, lost = 0;
    const int count = 150;
    for (int i = 0; i < count; ++i) {
      Draft d = random_draft(rng, 4, 3);
      if (broken == 2) {
        while (!exchange_links(rng, d)) {}
        if (best_of_points(d) == best_of_permutations(d)) continue;
      }
      if (broken == 3) {
        for (Draft::Col& c : d.cols) c.cost /= 4.0;
      }
      const Model m = build(d, &rng);
      if (broken == 2 || broken == 3) CHECK(!refused(m).empty() || (broken == 3 && best_of_permutations(d) == 0.0));
      const AssignInstance in = read(m, broken);
      const double best = broken == 2 ? best_of_points(d) : best_of_permutations(d);
      AssignEnumOptions o;
      o.broken = broken;
      if (broken == 4) o.states = 12;
      // The optimum as the witness: named exactly when a step drops it. Its choice is in the instance's order of the a and b,
      // which is not the draft's.
      if (broken < 2) {
        std::vector<Index> c(4);
        std::iota(c.begin(), c.end(), 0);
        while (m.objective_value(assign_enum_point(in, c)) != best && std::next_permutation(c.begin(), c.end())) {}
        o.witness = c;
      }
      const AssignEnumResult r = assign_enum_search(in, o);
      const bool ok = right(m, in, r, best);
      wrong += !ok;
      lost += r.lost != nullptr;
      if (broken == 0) CHECK(ok && !r.lost);
      if (broken == 1) CHECK(ok == !r.lost);
    }
    std::printf("  proof step %d left out: %d of %d wrong, %d witnesses lost\n", broken, wrong, count, lost);
    CHECK_EQ(wrong > 0, broken != 0);
  }
}

// The cap at every place: never past it, never a proof, and what is there is the best of the part enumerated.
TEST(assign_enum_caps_at_every_place) {
  Rng rng(4);
  for (const int n : {3, 4, 5}) {
    const Draft d = random_draft(rng, n, 6);
    const Model m = build(d, &rng);
    const AssignInstance in = read(m);
    const AssignEnumResult whole = assign_enum_search(in, {});
    uint64_t last = UINT64_MAX;
    for (long long cap = 1; cap <= whole.states + 1; ++cap) {
      AssignEnumOptions o;
      o.states = cap;
      const AssignEnumResult r = assign_enum_search(in, o);
      CHECK(r.end == (cap < whole.states ? AssignEnumEnd::States : AssignEnumEnd::Complete));
      CHECK_EQ(r.states, std::min(cap, whole.states));
      CHECK(!r.lost);
      if (!r.has_point) continue;
      CHECK(r.cost <= last && r.cost >= whole.cost);
      last = r.cost;
      CHECK_EQ(m.objective_value(assign_enum_point(in, r.choice)), static_cast<double>(r.cost));
    }
    CHECK_EQ(last, whole.cost);
  }
}

// A stop at each place where it is asked for, and a permutation refused.
TEST(assign_enum_stops_at_every_place) {
  Rng rng(5);
  const Draft d = random_draft(rng, 8, 30);
  const AssignInstance in = read(build(d));
  int asked = 0, accepted = 0;
  AssignEnumOptions o;
  o.stop = [&] { return ++asked < 0; };
  o.accept = [&](const std::vector<Index>&, uint64_t) { return ++accepted > 0; };
  const AssignEnumResult whole = assign_enum_search(in, o);
  const int places = asked, better = accepted;
  CHECK(whole.end == AssignEnumEnd::Complete);
  CHECK(places >= 1 + better + static_cast<int>(whole.states / AssignEnumOptions::kPoll));
  CHECK(whole.states > 2 * AssignEnumOptions::kPoll);
  for (int k = 1; k <= places; ++k) {
    asked = accepted = 0;
    o.stop = [&] { return ++asked == k; };
    const AssignEnumResult r = assign_enum_search(in, o);
    CHECK(r.end == AssignEnumEnd::Stopped && asked == k);
    CHECK_EQ(r.has_point, accepted > 0);
    CHECK(r.states <= whole.states && (!r.has_point || r.cost >= whole.cost));
  }
  for (int k = 1; k <= better; ++k) {
    accepted = 0;
    o.stop = nullptr;
    o.accept = [&](const std::vector<Index>&, uint64_t) { return ++accepted != k; };
    const AssignEnumResult r = assign_enum_search(in, o);
    CHECK(r.end == AssignEnumEnd::Refused && accepted == k);
    CHECK(r.has_point == (k > 1) && (k == 1 || r.cost > whole.cost));
  }
  std::printf("  %d places to stop, %d permutations to refuse\n", places, better);
}

TEST(assign_enum_work_is_counted) {
  Rng rng(6);
  const AssignInstance in = read(build(random_draft(rng, 8, 50)));
  const long long before = work::now();
  const AssignEnumResult r = assign_enum_search(in, {});
  const long long used = work::now() - before;
  CHECK(used >= 4 * r.states);
  const long long again = work::now();
  assign_enum_search(in, {});
  CHECK_EQ(work::now() - again, used);
}

// ---- what is read -------------------------------------------------------------------------------------------------

TEST(assign_enum_permutation_of_a_point) {
  Rng rng(7);
  const AssignInstance in = read(build(random_draft(rng, 5, 9), &rng));
  std::vector<Index> choice{0, 1, 2, 3, 4};
  do {
    const std::vector<double> x = assign_enum_point(in, choice);
    CHECK(assign_enum_choice(in, x) == choice);
  } while (std::next_permutation(choice.begin(), choice.end()));
  const std::vector<double> x = assign_enum_point(in, choice);
  for (size_t j = 0; j < x.size(); ++j) {
    for (const double v : {1.0 - x[j], 0.5, std::nan(""), x[j] + 1e-5}) {
      std::vector<double> y = x;
      y[j] = v;
      CHECK(assign_enum_choice(in, y).empty());
    }
    std::vector<double> y = x;
    y[j] += 1e-7;
    CHECK(assign_enum_choice(in, y) == choice);
  }
  CHECK(assign_enum_choice(in, {}).empty());
  CHECK(assign_enum_choice(in, std::vector<double>(x.size(), 0.0)).empty());
}

// Exchanged links that keep every count: the model is another one wherever the sets of some base column's equations are.
// For n = 3 an exchange can give the same sets in another order; that is the same model, and it is read.
TEST(assign_enum_exchanged_links) {
  Rng rng(8);
  int same = 0, other = 0, changed = 0;
  for (const int n : {3, 4, 5, 7, 10}) {
    const int count = n < 10 ? 60 : 10;
    for (int i = 0; i < count; ++i) {
      const Draft d = random_draft(rng, n, 3);
      Draft e = d;
      for (int k = 1 + i % 2 * draw(rng, 0, 12); k > 0; k -= exchange_links(rng, e)) {}
      const Model m = build(e, &rng);
      const bool read_it = refused(m).empty();
      CHECK_EQ(read_it, same_links(d, e));
      ++(read_it ? same : other);
      if (n > 4) continue;
      const double best = best_of_points(e);
      if (read_it) CHECK_EQ(best, best_of_permutations(d));
      changed += best != best_of_permutations(d);
    }
  }
  std::printf("  %d models with the same equations, %d with others (%d of these with another optimum)\n", same, other, changed);
  CHECK(same > 0 && other >= 200 && changed >= 30);
}

// One thing changed anywhere: not read. Each change is tried on models in a random order, so at random places.
TEST(assign_enum_reads_nothing_else) {
  struct Change {
    const char* what;
    std::function<void(Rng&, Draft&)> apply;
  };
  const auto base = [](Rng& r, Draft& d) -> Draft::Col& { return d.cols[static_cast<size_t>(draw(r, 0, d.cells() - 1))]; };
  const auto product = [](Rng& r, Draft& d) -> Draft::Col& {
    return d.cols[static_cast<size_t>(draw(r, d.cells(), static_cast<int>(d.cols.size()) - 1))];
  };
  const auto unit = [](Rng& r, Draft& d) -> Draft::Row& { return d.rows[static_cast<size_t>(draw(r, 0, 2 * d.n - 1))]; };
  const auto link = [](Rng& r, Draft& d) -> Draft::Row& {
    return d.rows[static_cast<size_t>(draw(r, 2 * d.n, static_cast<int>(d.rows.size()) - 1))];
  };
  const auto entry = [](Rng& r, Draft::Row& row) -> double& {
    return row.a[static_cast<size_t>(draw(r, 0, static_cast<int>(row.a.size()) - 1))].second;
  };
  std::vector<Change> changes;
  for (const double v : {1.0 + 1e-12, 1.0 - 1e-12, 2.0, -1.0, 0.5}) {
    changes.push_back({"an entry of an equation with side 1", [=](Rng& r, Draft& d) { entry(r, unit(r, d)) = v; }});
    changes.push_back({"an entry of an equation with side 0", [=](Rng& r, Draft& d) { entry(r, link(r, d)) *= v; }});
    changes.push_back({"a base column's entry there", [=](Rng& r, Draft& d) { link(r, d).a[0].second *= v; }});
  }
  for (const double v : {1e-12, -1e-12, 1.0, -1.0}) {
    changes.push_back({"side 1", [=](Rng& r, Draft& d) { Draft::Row& q = unit(r, d); q.lb += v, q.ub += v; }});
    changes.push_back({"side 0", [=](Rng& r, Draft& d) { Draft::Row& q = link(r, d); q.lb += v, q.ub += v; }});
  }
  changes.push_back({"an inequality", [=](Rng& r, Draft& d) { unit(r, d).lb = -kInf; }});
  changes.push_back({"an inequality", [=](Rng& r, Draft& d) { unit(r, d).ub = kInf; }});
  changes.push_back({"an inequality", [=](Rng& r, Draft& d) { link(r, d).lb = -kInf; }});
  changes.push_back({"an inequality", [=](Rng& r, Draft& d) { link(r, d).ub = 1e-12; }});
  for (const bool at_base : {true, false}) {
    const auto col = [=](Rng& r, Draft& d) -> Draft::Col& { return at_base ? base(r, d) : product(r, d); };
    changes.push_back({"fixed at 1", [=](Rng& r, Draft& d) { col(r, d).lb = 1.0; }});
    changes.push_back({"fixed at 0", [=](Rng& r, Draft& d) { col(r, d).ub = 0.0; }});
    for (const double v : {2.0, 1.0 + 1e-12, 1.0 - 1e-12, kInf}) {
      changes.push_back({"upper bound", [=](Rng& r, Draft& d) { Draft::Col& c = col(r, d); c.type = VarType::Integer, c.ub = v; }});
    }
    changes.push_back({"lower bound", [=](Rng& r, Draft& d) { Draft::Col& c = col(r, d); c.type = VarType::Integer, c.lb = -1.0; }});
    for (const VarType t : {VarType::Continuous, VarType::SemiContinuous, VarType::SemiInteger}) {
      changes.push_back({"type", [=](Rng& r, Draft& d) { col(r, d).type = t; }});
    }
    for (const double v : {-1.0, -1e-12, 0.5, 3.0 + 1e-12, 9007199254740992.0, 1e300}) {
      changes.push_back({"cost", [=](Rng& r, Draft& d) { col(r, d).cost = v; }});
    }
  }
  changes.push_back({"a row written twice in place of another", [=](Rng& r, Draft& d) {
    Draft::Row &p = link(r, d), &q = link(r, d);
    if (&p == &q) d.rows.pop_back();
    p = q;
  }});
  changes.push_back({"an equation with side 1 twice in place of another", [](Rng& r, Draft& d) {
    const int i = draw(r, 0, 2 * d.n - 1);
    d.rows[static_cast<size_t>(i)] = d.rows[static_cast<size_t>((i + 1) % (2 * d.n))];
  }});
  changes.push_back({"a row more", [=](Rng& r, Draft& d) { d.rows.push_back(link(r, d)); }});
  changes.push_back({"a free row more", [](Rng&, Draft& d) { d.rows.push_back({-kInf, kInf, {{0, 1.0}}, -1}); }});
  changes.push_back({"an empty row more", [](Rng&, Draft& d) { d.rows.push_back({0.0, 0.0, {}, -1}); }});
  changes.push_back({"a row less", [](Rng& r, Draft& d) {
    d.rows.erase(d.rows.begin() + draw(r, 0, static_cast<int>(d.rows.size()) - 1));
  }});
  changes.push_back({"a column more", [](Rng&, Draft& d) { d.cols.emplace_back(); }});
  changes.push_back({"an entry more", [=](Rng& r, Draft& d) { unit(r, d).a.push_back({d.cells(), 1.0}); }});
  changes.push_back({"a link less", [=](Rng& r, Draft& d) { link(r, d).a.pop_back(); }});
  changes.push_back({"a link moved to another row", [=](Rng& r, Draft& d) {
    Draft::Row& p = link(r, d);
    Draft::Row* q = &p;
    while (q->owner == p.owner) q = &link(r, d);
    q->a.push_back(p.a.back());
    p.a.pop_back();
  }});
  changes.push_back({"two products of one pair, none of another", [=](Rng& r, Draft& d) {
    const int p = draw(r, d.cells(), static_cast<int>(d.cols.size()) - 1);
    const int q = p + 1 < static_cast<int>(d.cols.size()) ? p + 1 : p - 1;
    for (Draft::Row& row : d.rows) {
      std::erase_if(row.a, [=](const auto& e) { return e.first == p; });
      for (size_t k = 0; k < row.a.size(); ++k) {
        if (row.a[k].first == q) {
          row.a.push_back({p, row.a[k].second});
          break;
        }
      }
    }
  }});
  // Two base columns that change places in their equations of the b: each two classes as before, but some pair (a, b) twice.
  changes.push_back({"base columns exchanged in one class", [](Rng& r, Draft& d) {
    const int n = d.n, a = draw(r, 0, n - 1), e = (a + draw(r, 1, n - 1)) % n, b = draw(r, 0, n - 1);
    const int c = (b + draw(r, 1, n - 1)) % n, p = a * n + b, q = e * n + c;
    for (int i = n; i < 2 * n; ++i) {
      for (auto& [j, v] : d.rows[static_cast<size_t>(i)].a) j = j == p ? q : j == q ? p : j;
    }
  }});
  int tried = 0;
  for (const int n : {3, 4, 6}) {
    Rng rng(9 + static_cast<unsigned>(n));
    for (const Change& c : changes) {
      for (int i = 0; i < 4; ++i) {
        Draft d = random_draft(rng, n, 9);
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

// What is not in the rows and columns: the sense, a constant, other objectives, quadratic and logical parts, and entries
// that a reader of a file would have summed.
TEST(assign_enum_reads_linear_models_only) {
  Rng rng(10);
  const Model m = build(random_draft(rng, 4, 9), &rng);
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

// The sizes on both sides of those read; they are refused before anything else is looked at.
TEST(assign_enum_sizes) {
  for (const int n : {1, 2, 3, 10, 11}) {
    const Model m = build(draft(n, [n](int j) { return j < n * n ? 0.0 : 1.0; }));
    long long looked = 0;
    const std::string reason = refused(m, &looked);
    CHECK_EQ(reason.empty(), n >= 3 && n <= 10);
    CHECK_EQ(looked == 0, n < 3 || n > 10);
  }
  ModelBuilder b;
  long long looked = 0;
  CHECK(!refused(b.build(), &looked).empty() && looked == 0);
}

// The worst sum at 2^53 - 1 exactly, and above it by one unit of either cost.
TEST(assign_enum_largest_costs) {
  Rng rng(11);
  for (const int n : {3, 5, 10}) {
    const double pairs = n * (n - 1) / 2;
    for (int i = 0; i < 6; ++i) {
      const double product = i < 3 ? std::floor(kMaxSum / pairs / (2 + i)) : static_cast<double>(i);
      const double base = std::floor((kMaxSum - pairs * product) / n);
      const double most = std::floor((kMaxSum - n * base) / pairs);  // of a product, next to this base cost
      const Draft d = draft(n, [&](int j) { return j < n * n ? base : most; });
      CHECK(refused(build(d)).empty());
      Draft e = d;
      e.cols[static_cast<size_t>(draw(rng, n * n, static_cast<int>(e.cols.size()) - 1))].cost = most + 1.0;
      CHECK(!refused(build(e)).empty());
      e = d;
      for (Draft::Col& c : e.cols) c.cost = c.cost == base ? base + 1.0 : most;
      CHECK(!refused(build(e)).empty());
      if (n > 5) continue;
      const Model m = build(d);
      const AssignInstance in = read(m);
      CHECK(right(m, in, assign_enum_search(in, {}), n * base + pairs * most));
    }
  }
  // Large costs that differ in the last unit.
  for (int i = 0; i < 20; ++i) {
    const Draft d = draft(5, [&](int) { return 600479950316066.0 - draw(rng, 0, 2); });  // (2^53 - 1) / 15
    const Model m = build(d, &rng);
    const AssignInstance in = read(m);
    CHECK(right(m, in, assign_enum_search(in, {}), best_of_permutations(d)));
  }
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

AssignEnumCounts since(const AssignEnumCounts& c) {
  const AssignEnumCounts n = assign_enum_counts();
  return {n.looked - c.looked, n.tried - c.tried, n.proven - c.proven, n.capped - c.capped, n.stopped - c.stopped,
          n.refused - c.refused};
}

}  // namespace

TEST(assign_enum_solves_against_the_optimum) {
  Rng rng(12);
  const AssignEnumCounts c0 = assign_enum_counts();
  const int count = milp_test::sanitized_count(24, 4);
  for (int i = 0; i < count; ++i) {
    const int n = i % 12 == 11 ? 5 : 3 + i % 2;
    const Draft d = random_draft(rng, n, i % 3 ? 20 : 2);
    const Model m = build(d, &rng);
    const double best = best_of_permutations(d);
    const SolverParams p = quiet(1 + i % 3, i % 2 == 0);
    const AssignEnumCounts before = assign_enum_counts();
    milp_test::ScopedEnv env("MILP_ASSIGN_ENUM", "0");
    const SolveResult off = solve(m, p);
    CHECK(off.status == Status::Optimal && holds(m, off, best, p));
    CHECK_EQ(since(before).looked, 0);  // off: not even a look
    env.set("MILP_ASSIGN_ENUM", "1");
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

// Nothing set, or set to nothing, is 1 (T-0802): the same solve in every field, the answer the enumeration's; 0 is off,
// without even a look at the model.
TEST(assign_enum_default) {
  Rng rng(802);
  for (int i = 0; i < 8; ++i) {
    const Draft d = random_draft(rng, 3 + i % 2, 20);
    const Model m = build(d, &rng);
    const double best = best_of_permutations(d);
    const SolverParams p = quiet();
    milp_test::ScopedEnv env("MILP_ASSIGN_ENUM", "1");
    const SolveResult set = solve(m, p);
    for (const char* value : {static_cast<const char*>(nullptr), ""}) {
      env.set("MILP_ASSIGN_ENUM", value);
      const AssignEnumCounts before = assign_enum_counts();
      const SolveResult r = solve(m, p);
      CHECK(since(before).looked == 1 && since(before).proven == 1);
      CHECK(r.status == Status::Optimal && holds(m, r, best, p));
      CHECK(r.status == set.status && r.objective == set.objective && r.bound == set.bound && r.x == set.x);
      CHECK_EQ(r.stats.nodes, 0);
      CHECK_EQ(r.stats.work, set.stats.work);
    }
    env.set("MILP_ASSIGN_ENUM", "0");
    const AssignEnumCounts before = assign_enum_counts();
    CHECK(holds(m, solve(m, p), best, p));
    CHECK_EQ(since(before).looked, 0);
  }
}

// Models with other equations, with the attempt on: the ordinary solve's, whatever their optimum.
TEST(assign_enum_changed_models_are_solved) {
  Rng rng(13);
  const milp_test::ScopedEnv env("MILP_ASSIGN_ENUM", "1");
  int infeasible = 0;
  const int count = milp_test::sanitized_count(30, 5);
  for (int i = 0; i < count; ++i) {
    Draft d = random_draft(rng, 4, 9);
    for (int k = 1 + i % 3 * 8; k > 0; k -= exchange_links(rng, d)) {}
    const Model m = build(d, &rng);
    const double best = best_of_points(d);
    infeasible += best == kInf;
    const AssignEnumCounts before = assign_enum_counts();
    const SolverParams p = quiet();
    const SolveResult r = solve(m, p);
    CHECK(since(before).looked == 1 && since(before).tried == 0);
    CHECK(r.status == (best == kInf ? Status::Infeasible : Status::Optimal) && holds(m, r, best, p));
    // Rejected: the solve without the attempt, up to the entries looked at.
    const milp_test::ScopedEnv none("MILP_ASSIGN_ENUM", "0");
    const SolveResult off = solve(m, p);
    CHECK(off.status == r.status && off.x == r.x && off.stats.nodes == r.stats.nodes);
    CHECK_EQ(off.stats.lp_iterations, r.stats.lp_iterations);
    CHECK(r.stats.work > off.stats.work && r.stats.work < off.stats.work + 1000);
  }
  std::printf("  %d models, %d of them infeasible\n", count, infeasible);
}

// The control of the whole solves: the proof broken on purpose must give answers that the oracle calls wrong.
TEST(assign_enum_broken_proofs_give_wrong_answers) {
  const milp_test::ScopedEnv env("MILP_ASSIGN_ENUM", "1");
  for (int broken = 0; broken <= 4; ++broken) {
    const milp_test::ScopedEnv how("MILP_DEBUG_ASSIGN_ENUM", std::to_string(broken).c_str());
    milp_test::ScopedEnv cap;
    if (broken == 4) cap.set("MILP_DEBUG_ASSIGN_ENUM_STATES", "8");
    Rng rng(14);
    int wrong = 0;
    const int count = 40;
    for (int i = 0; i < count; ++i) {
      Draft d = random_draft(rng, 4, broken == 1 ? 2 : 9);
      if (broken == 2) {
        while (!exchange_links(rng, d)) {}
      }
      if (broken == 3) {
        for (Draft::Col& c : d.cols) c.cost /= 8.0;
      }
      const Model m = build(d, &rng);
      SolverParams p = quiet();
      p.mip_rel_gap = 0.0;
      const SolveResult r = solve(m, p);
      wrong += !holds(m, r, broken == 2 ? best_of_points(d) : best_of_permutations(d), p);
    }
    std::printf("  proof step %d left out: %d of %d wrong\n", broken, wrong, count);
    CHECK_EQ(wrong > 0, broken != 0);
  }
}

// Past a cap nothing is proven: the ordinary solve answers, with the best permutation so far as its start.
TEST(assign_enum_cap_goes_on) {
  Rng rng(15);
  const milp_test::ScopedEnv env("MILP_ASSIGN_ENUM", "1");
  int capped = 0;
  for (int i = 0; i < 6; ++i) {
    const Draft d = random_draft(rng, 4, 20);
    const Model m = build(d, &rng);
    const double best = best_of_permutations(d);
    const long long all = assign_enum_search(read(m), {}).states;
    for (const long long states : {1LL, 5LL, all / 2, all - 1, all}) {
      const milp_test::ScopedEnv cap("MILP_DEBUG_ASSIGN_ENUM_STATES", std::to_string(states).c_str());
      const AssignEnumCounts before = assign_enum_counts();
      const SolverParams p = quiet(1 + i % 2, i % 4 < 2);
      const SolveResult r = solve(m, p);
      const AssignEnumCounts n = since(before);
      CHECK(n.tried == 1 && n.capped == (states < all) && n.proven == (states == all));
      CHECK(r.status == Status::Optimal && holds(m, r, best, p));
      capped += static_cast<int>(n.capped);
    }
    // No time is left after it: the permutation found is the answer, without a bound from it.
    const milp_test::ScopedEnv cap("MILP_DEBUG_ASSIGN_ENUM_STATES", std::to_string(all - 1).c_str());
    SolverParams p = quiet();
    p.work_limit = 4000.0;
    const SolveResult r = solve(m, p);
    CHECK(holds(m, r, best, p) && r.status != Status::Infeasible);
    if (r.status == Status::IterationLimit) CHECK(r.has_solution);
  }
  std::printf("  %d solves past a cap\n", capped);
  CHECK(capped >= 18);
}

// The limits of the solve: the status of the limit, at most a permutation, and no bound.
TEST(assign_enum_limits_of_the_solve) {
  Rng rng(16);
  const milp_test::ScopedEnv env("MILP_ASSIGN_ENUM", "1");
  const Draft d = random_draft(rng, 8, 40);
  const Model m = build(d, &rng);
  const double best = best_of_permutations(d);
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
    const AssignEnumCounts before = assign_enum_counts();
    r = solve(m, p);
    CHECK(holds(m, r, best, p));
    CHECK(r.status == Status::IterationLimit || r.status == Status::Optimal);
    CHECK_EQ(since(before).stopped, r.status == Status::IterationLimit);
    if (r.status == Status::IterationLimit) {
      CHECK(!is_finite(r.bound));
      // Not far past the limit: a poll's partial permutations, or a better point's check.
      CHECK(static_cast<double>(r.stats.work) <= p.work_limit + 60000.0);
      ++stopped;
      with_point += r.has_solution;
    }
    const SolveResult again = solve(m, p);
    CHECK(again.status == r.status && again.x == r.x && again.stats.work == r.stats.work);
  }
  std::printf("  %d of 41 work limits reached, %d with a permutation\n", stopped, with_point);
  CHECK(stopped > 10 && with_point > 5);
  // Without deterministic mode the work limit is none, as documented.
  p = quiet(1, false);
  p.work_limit = 0.0;
  CHECK(solve(m, p).status == Status::Optimal);
  // A memory limit too low for the tables: not tried, nothing allocated, the ordinary solve has its say.
  const Draft small = random_draft(rng, 4, 9);
  const Model s = build(small);
  p = quiet();
  p.mem_limit_mb = 0;
  const AssignEnumCounts before = assign_enum_counts();
  r = solve(s, p);
  CHECK(holds(s, r, best_of_permutations(small), p));
  CHECK(since(before).looked == 1 && since(before).tried == 0);
}

// The callback and the trace see each better permutation; a callback that stops keeps the point it stopped on.
TEST(assign_enum_callback_and_trace) {
  Rng rng(17);
  const milp_test::ScopedEnv env("MILP_ASSIGN_ENUM", "1");
  int points = 0, stops = 0;
  for (int i = 0; i < 10; ++i) {
    const Draft d = random_draft(rng, 6, 50);
    const Model m = build(d, &rng);
    const double best = best_of_permutations(d);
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
    CHECK_EQ(r.incumbent_trace.front().source, std::string("assignment enumeration"));
    points += calls;
    if (calls < 2) continue;
    int before_stop = 0;
    p.on_incumbent = [&](const std::vector<double>& point, double, double) {
      x = point;
      return ++before_stop >= 2;
    };
    const SolveResult s = solve(m, p);
    CHECK(s.status == Status::Interrupted && before_stop == 2 && s.has_solution && s.x == x);
    CHECK(holds(m, s, best, p) && !is_finite(s.bound));
    ++stops;
  }
  std::printf("  %d permutations reported by 10 solves, %d solves stopped\n", points, stops);
  CHECK(points > 10 && stops > 0);
}

// What the attempt does not handle goes to the ordinary solve before the model is looked at.
TEST(assign_enum_leaves_to_the_ordinary_solve) {
  Rng rng(18);
  const milp_test::ScopedEnv env("MILP_ASSIGN_ENUM", "1");
  const Draft d = random_draft(rng, 4, 9);
  std::vector<int> place;
  const Model m = build(d, &rng, &place);
  const double best = best_of_permutations(d);
  const AssignEnumCounts c0 = assign_enum_counts();
  // Starts: a permutation's point, a part of one, and no point at all.
  std::vector<int> b{0, 1, 2, 3};
  std::vector<double> start(d.cols.size(), 0.0);
  for (int a = 0; a < 4; ++a) {
    const int p = a * 4 + b[static_cast<size_t>(a)];
    start[static_cast<size_t>(place[static_cast<size_t>(p)])] = 1.0;
    for (int e = 0; e < a; ++e) start[static_cast<size_t>(place[static_cast<size_t>(d.product(p, e * 5))])] = 1.0;
  }
  CHECK_EQ(m.violation(start).max(), 0.0);
  for (int kind = 0; kind < 3; ++kind) {
    std::vector<double> x = start;
    if (kind == 1) std::fill(x.begin() + 9, x.end(), std::nan(""));
    if (kind == 2) std::fill(x.begin(), x.end(), 0.0);
    const SolverParams p = quiet();
    const SolveResult r = solve(m, p, x);
    CHECK(r.status == Status::Optimal && holds(m, r, best, p));
    if (kind > 0) continue;
    SolverParams now = quiet();
    now.time_limit = 0.0;
    const SolveResult s = solve(m, now, x);
    CHECK(s.status == Status::TimeLimit && s.has_solution && s.objective <= price(d, b) + 1e-9);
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
  for (double& c : most.obj) c = c == 0.0 ? 0.0 : -c;
  const SolveResult mirrored = solve(most, quiet());
  CHECK(mirrored.status == Status::Optimal);
  CHECK_NEAR(mirrored.objective, -best, 1e-6 * (1.0 + best));
  CHECK_EQ(since(c0).tried, 0);
}

// Solves side by side give what they give alone.
TEST(assign_enum_solves_side_by_side) {
  Rng rng(19);
  const milp_test::ScopedEnv env("MILP_ASSIGN_ENUM", "1");
  std::vector<Model> m;
  for (const int n : {6, 7, 8}) m.push_back(build(random_draft(rng, n, 100), &rng));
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
