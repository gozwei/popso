// MILP_PARTITION_MAX (T-0747; solver/partition_max.hpp; on by default since T-0898): items in bins whose highest loads are
// paid, solved by enumeration. The oracles share nothing with it: the price of every labelled partition from the generator's own loads, and
// for models whose rows were changed every choice of a bin for every item, held against every row as written here. The first
// tests look at the enumeration alone (its answers, its bound at every set, the partitions its rules keep, its proof broken
// on purpose as their control, each of its exits at every place it can fall), the next at what is read from a model, the
// others at whole solves.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/partition_max.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// ---- models and oracles -------------------------------------------------------------------------------------------

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}
template <class T>
void shuffle(Rng& rng, std::vector<T>& v) {
  for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[static_cast<size_t>(draw(rng, 0, static_cast<int>(i) - 1))]);
}
template <class V>
auto& at(V& v, int i) {
  return v[static_cast<size_t>(i)];
}

using Loads = std::vector<std::vector<int>>;

// A model as a list of columns and rows, to be changed entry by entry before it is built.
struct Draft {
  struct Col {
    double cost = 0.0, lb = 0.0, ub = 1.0;
    VarType type = VarType::Binary;
  };
  struct Row {
    double lb = 0.0, ub = 0.0;
    std::vector<std::pair<int, double>> a;  // column, value
  };
  int n = 0, q = 0, d = 0, u = 0;
  std::vector<int> sizes;
  Loads w;
  std::vector<Col> cols;  // the x by item and bin, then the z
  std::vector<Row> rows;  // the items' equations, the bins', then the load rows by z and bin: -(W x) + z >= -d

  int x(int j, int t) const { return j * q + t; }
  int z(int i) const { return n * q + i; }
  int load(int i, int t) const { return n + q + i * q + t; }
};

Draft draft(const std::vector<int>& sizes, const Loads& w, int d, int u) {
  Draft m;
  m.n = static_cast<int>(w.size()), m.q = static_cast<int>(sizes.size()), m.d = d, m.u = u, m.sizes = sizes, m.w = w;
  m.cols.resize(static_cast<size_t>(m.n * m.q));
  for (int i = 0; i < m.n; ++i) m.cols.push_back({1.0, 0.0, static_cast<double>(u), VarType::Continuous});
  for (int j = 0; j < m.n; ++j) {
    m.rows.push_back({1.0, 1.0, {}});
    for (int t = 0; t < m.q; ++t) m.rows.back().a.push_back({m.x(j, t), 1.0});
  }
  for (int t = 0; t < m.q; ++t) {
    const double size = at(sizes, t);
    m.rows.push_back({size, size, {}});
    for (int j = 0; j < m.n; ++j) m.rows.back().a.push_back({m.x(j, t), 1.0});
  }
  for (int i = 0; i < m.n; ++i) {
    for (int t = 0; t < m.q; ++t) {
      m.rows.push_back({static_cast<double>(-d), kInf, {{m.z(i), 1.0}}});
      for (int j = 0; j < m.n; ++j) {
        if (at(at(w, i), j)) m.rows.back().a.push_back({m.x(j, t), static_cast<double>(-at(at(w, i), j))});
      }
    }
  }
  return m;
}

// Loads of 0 to `highest` beside a larger one at the item itself. Types: the loads depend on the types of both items only, so
// items of one type are equal ones. Columns: those of one type have equal columns, but rows of their own.
enum class Kind { Any, Symmetric, Types, OneType, Columns };
Loads random_loads(Rng& rng, int n, Kind kind, int highest) {
  const auto value = [&] { return draw(rng, 0, highest); };
  const int types = kind == Kind::OneType ? 1 : std::max(2, n / 2);
  std::vector<int> type(static_cast<size_t>(n)), own(static_cast<size_t>(n));
  for (int& t : type) t = draw(rng, 0, types - 1);
  for (int& o : own) o = highest + 1 + draw(rng, 0, 1);
  Loads table(static_cast<size_t>(n), std::vector<int>(static_cast<size_t>(n)));
  for (auto& row : table) {
    for (int& v : row) v = value();
  }
  Loads w = table;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const int a = at(type, i), b = at(type, j);
      int& v = at(at(w, i), j);
      if (kind == Kind::Symmetric && j < i) v = at(at(w, j), i);
      if (kind == Kind::Types || kind == Kind::OneType) v = at(at(table, a), b);
      if (kind == Kind::Columns) v = a == b ? at(at(table, a), a) : at(at(table, i), b);
      if (i == j) v = kind == Kind::Any || kind == Kind::Symmetric ? at(own, i) : at(own, a);
    }
  }
  return w;
}

// d and U near where they matter, or U where it does not.
Draft random_draft(Rng& rng, const std::vector<int>& sizes, Kind kind, int highest, bool limited = false) {
  const int n = std::accumulate(sizes.begin(), sizes.end(), 0);
  const Loads w = random_loads(rng, n, kind, highest);
  const int d = draw(rng, 0, highest + 2);
  return draft(sizes, w, d, limited ? draw(rng, 0, 2 * highest) : 2 * n * highest);
}

// The model: as written, or with the rows and columns in a random order, random names, and half of the inequalities written
// the other way round. place: where each column of the draft went.
Model build(const Draft& d, Rng* rng = nullptr, std::vector<int>* place = nullptr) {
  std::vector<int> cols(d.cols.size()), rows(d.rows.size());
  std::iota(cols.begin(), cols.end(), 0);
  std::iota(rows.begin(), rows.end(), 0);
  if (rng) shuffle(*rng, cols), shuffle(*rng, rows);
  std::vector<int> to(cols.size());
  ModelBuilder b;
  for (const int j : cols) {
    const Draft::Col& c = at(d.cols, j);
    const std::string name = rng ? "v" + std::to_string((*rng)()) + "_" + std::to_string(j) : "x" + std::to_string(j);
    at(to, j) = static_cast<int>(b.add_col(name, c.cost, c.lb, c.ub, c.type));
  }
  for (const int i : rows) {
    const Draft::Row& r = at(d.rows, i);
    const bool turn = rng && r.lb != r.ub && draw(*rng, 0, 1);
    const Index row = b.add_row((rng ? "c" + std::to_string((*rng)()) + "_" : "r") + std::to_string(i), turn ? -r.ub : r.lb,
                                turn ? -r.lb : r.ub);
    for (const auto& [j, v] : r.a) b.add_coef(row, at(to, j), turn ? -v : v);
  }
  if (place) *place = to;
  return b.build();
}

// What a partition (per item its bin) costs by the loads; kInf above U.
double price(const Draft& d, const std::vector<int>& bin) {
  double sum = 0.0;
  for (int i = 0; i < d.n; ++i) {
    std::vector<int> load(static_cast<size_t>(d.q), 0);
    for (int j = 0; j < d.n; ++j) at(load, at(bin, j)) += at(at(d.w, i), j);
    const int z = std::max(0, *std::max_element(load.begin(), load.end()) - d.d);
    if (z > d.u) return kInf;
    sum += z;
  }
  return sum;
}

// Every labelled partition with these sizes.
void each_partition(const std::vector<int>& sizes, const std::function<void(const std::vector<int>&)>& visit) {
  std::vector<int> left = sizes, bin;
  const size_t n = static_cast<size_t>(std::accumulate(sizes.begin(), sizes.end(), 0));
  const std::function<void()> put = [&] {
    if (bin.size() == n) return visit(bin);
    for (int t = 0; t < static_cast<int>(sizes.size()); ++t) {
      if (at(left, t) == 0) continue;
      --at(left, t);
      bin.push_back(t);
      put();
      bin.pop_back();
      ++at(left, t);
    }
  };
  put();
}

// The least price of all of them; kInf: no solution.
double best_of_partitions(const Draft& d, std::vector<int>* bin = nullptr) {
  double best = kInf;
  each_partition(d.sizes, [&](const std::vector<int>& b) {
    const double p = price(d, b);
    if (p < best && bin) *bin = b;
    best = std::min(best, p);
  });
  return best;
}

// The optimum where rows were changed or added, but for the items' equations: each item in any bin, every z the least that
// its rows allow, every row as written.
double best_of_points(const Draft& d) {
  const int first_z = d.n * d.q;
  double best = kInf;
  std::vector<int> bin(static_cast<size_t>(d.n), 0);
  while (true) {
    std::vector<double> low, high;
    for (int i = 0; i < d.n; ++i) low.push_back(at(d.cols, d.z(i)).lb), high.push_back(at(d.cols, d.z(i)).ub);
    bool holds = true;
    for (const Draft::Row& r : d.rows) {
      double sum = 0.0, c = 0.0;
      int z = -1;
      for (const auto& [j, v] : r.a) {
        if (j >= first_z) {
          REQUIRE(z < 0);
          z = j - first_z, c = v;
        } else if (at(bin, j / d.q) == j % d.q) {
          sum += v;
        }
      }
      if (z < 0) {
        holds = holds && sum >= r.lb && sum <= r.ub;
        continue;
      }
      const double a = (r.lb - sum) / c, b = (r.ub - sum) / c;
      at(low, z) = std::max(at(low, z), std::min(a, b));
      at(high, z) = std::min(at(high, z), std::max(a, b));
    }
    double value = 0.0;
    for (int i = 0; i < d.n; ++i) {
      holds = holds && at(low, i) <= at(high, i);
      value += at(d.cols, d.z(i)).cost * at(low, i);
    }
    if (holds) best = std::min(best, value);
    int j = 0;
    while (j < d.n && ++at(bin, j) == d.q) at(bin, j++) = 0;
    if (j == d.n) return best;
  }
}

PartitionInstance read(const Model& m, int broken = 0) {
  PartitionInstance in;
  const char* reason = "";
  long long looked = 0;
  REQUIRE(partition_max_read(m, &in, &reason, &looked, broken));
  return in;
}

// The reason why it is not read; empty if it is.
std::string refused(const Model& m, long long* looked = nullptr) {
  PartitionInstance in;
  const char* reason = "";
  long long seen = -1;
  const bool ok = partition_max_read(m, &in, &reason, &seen);
  if (looked) *looked = seen;
  CHECK_EQ(ok, *reason == '\0');
  return reason;
}

// A finished enumeration with the optimum, whose partition has this cost on the model itself; kInf: without a partition.
bool right(const Model& m, const PartitionInstance& in, const PartitionResult& r, double best) {
  if (r.end != PartitionEnd::Complete || r.has_point != (best < kInf)) return false;
  if (!r.has_point) return true;
  if (static_cast<double>(r.cost) != best) return false;
  const std::vector<double> x = partition_max_point(in, r.bin);
  return m.violation(x).max() == 0.0 && m.objective_value(x) == best;
}

const std::vector<std::vector<int>> kSizes = {{2, 2},       {3, 2},    {3, 3},       {3, 2, 2}, {2, 2, 2}, {5, 2},
                                              {4, 2, 2},    {2, 2, 2, 2}, {3, 2, 2, 2}, {3, 3, 3}, {4, 3, 3}};
constexpr Kind kKinds[] = {Kind::Any, Kind::Symmetric, Kind::Types, Kind::OneType, Kind::Columns};

// One load other than before by 1, in one bin only. The item's own stays the largest of its row.
void change_one_bin(Rng& rng, Draft& d) {
  const int i = draw(rng, 0, d.n - 1), t = draw(rng, 0, d.q - 1);
  auto& a = at(d.rows, d.load(i, t)).a;
  const int k = draw(rng, 1, static_cast<int>(a.size()) - 1);
  const int own = at(at(d.w, i), i), load = static_cast<int>(-at(a, k).second);
  const bool more = at(a, k).first == d.x(i, t) || (load + 1 < own && draw(rng, 0, 1));
  at(a, k).second = -(more ? load + 1.0 : load - 1.0);
  if (at(a, k).second == 0.0) a.erase(a.begin() + k);
}

}  // namespace

// ---- the enumeration ----------------------------------------------------------------------------------------------

TEST(partition_max_against_every_partition) {
  Rng rng(1);
  long long sets = 0, partials = 0;
  int none = 0, binding = 0, models = 0;
  for (const std::vector<int>& given : kSizes) {
    for (const Kind kind : kKinds) {
      const int count = milp_test::sanitized_count(48, 6);
      for (int i = 0; i < count; ++i) {
        std::vector<int> sizes = given;
        shuffle(rng, sizes);  // the larger bin anywhere
        const int highest[] = {1, 2, 4, 30};
        Draft d = random_draft(rng, sizes, kind, highest[i % 4], i % 3 == 0);
        double best = best_of_partitions(d);
        if (i % 3 == 1 && best > 0.0) {  // U one less than the most that a cheapest partition pays for an item
          const double free = best;
          std::vector<int> bin;
          best_of_partitions(d, &bin);
          while (price(d, bin) < kInf) --d.u;
          d = draft(d.sizes, d.w, d.d, d.u);
          best = best_of_partitions(d);
          binding += free < best && best < kInf;
        }
        const Model m = build(d, i % 2 ? &rng : nullptr);
        const PartitionInstance in = read(m);
        const PartitionResult r = partition_max_search(in, {});
        CHECK(right(m, in, r, best));
        sets += r.trials, partials += r.partials, ++models;
        none += best == kInf;
        // Without the rules for equal bins and items, and without the bound.
        for (int rules = 0; rules < 8 && i % 8 == 0; ++rules) {
          PartitionOptions o;
          o.equal_bins = rules & 1, o.equal_items = rules & 2, o.bound = rules & 4;
          const PartitionResult s = partition_max_search(in, o);
          CHECK(right(m, in, s, best));
          if (o.bound || rules == 3) continue;
          CHECK(s.trials >= r.trials);
        }
      }
    }
  }
  std::printf("  %d models, %d without a solution, %d where U excludes the cheapest partition; %lld sets priced, %lld partial "
              "partitions\n", models, none, binding, sets, partials);
  CHECK(none >= models / 50 && binding >= models / 100);
}

// More items than the labelled partitions can be gone through for: a witness that a random order finds is no better, and
// the rules left out one by one give the same optimum.
TEST(partition_max_larger_sizes) {
  Rng rng(2);
  const std::vector<std::vector<int>> all = {{4, 4, 4}, {6, 5}, {4, 3, 3, 3}, {5, 4, 4}, {3, 3, 3, 3}, {3, 2, 2, 2, 2, 2}};
  for (const std::vector<int>& sizes : all) {
    for (const Kind kind : {Kind::Any, Kind::Types}) {
      const Draft d = random_draft(rng, sizes, kind, 4);
      const Model m = build(d, &rng);
      const PartitionInstance in = read(m);
      const PartitionResult r = partition_max_search(in, {});
      REQUIRE(r.end == PartitionEnd::Complete && r.has_point);
      const double best = static_cast<double>(r.cost);
      CHECK(right(m, in, r, best));
      std::vector<int> bin;
      for (int t = 0; t < d.q; ++t) bin.insert(bin.end(), static_cast<size_t>(at(sizes, t)), t);
      for (int i = 0; i < milp_test::sanitized_count(20000, 500); ++i) {
        shuffle(rng, bin);
        CHECK(price(d, bin) >= best);
      }
      PartitionOptions o;
      o.equal_items = false;
      CHECK(right(m, in, partition_max_search(in, o), best));
      if (milp_test::kSanitized) continue;
      o.equal_items = true, o.equal_bins = false;
      CHECK(right(m, in, partition_max_search(in, o), best));
    }
  }
}

// The bound of every set priced, with the bin still open or just filled, against the cheapest partition that has these bins.
// That of the last choice is the cost itself.
TEST(partition_max_bound_at_every_set) {
  Rng rng(3);
  long long looks = 0, above = 0, exact = 0, tight = 0;
  const std::vector<std::vector<int>> some = {{3, 2, 2}, {2, 2, 2, 2}, {4, 2, 2}, {3, 3, 3}, {3, 3}, {3, 2, 2, 2}};
  for (const std::vector<int>& sizes : some) {
    for (int i = 0; i < milp_test::sanitized_count(15, 2); ++i) {
      const Draft d = random_draft(rng, sizes, kKinds[i % 5], i % 2 ? 3 : 12, i % 3 == 0);
      const PartitionInstance in = read(build(d));  // as written: the same items and bins
      std::vector<std::pair<std::vector<uint32_t>, double>> all;
      each_partition(sizes, [&](const std::vector<int>& bin) {
        std::vector<uint32_t> sets(sizes.size(), 0);
        for (int j = 0; j < d.n; ++j) at(sets, at(bin, j)) |= uint32_t{1} << j;
        all.push_back({sets, price(d, bin)});
      });
      for (const bool bound : {true, false}) {
        PartitionOptions o;
        o.bound = bound;
        o.look = [&](const std::vector<uint32_t>& bins, bool open, std::optional<uint64_t> told) {
          double best = kInf;
          for (const auto& [sets, cost] : all) {
            bool in_it = cost < best;
            for (size_t t = 0; t < bins.size() && in_it; ++t) {
              in_it = t + 1 == bins.size() && open ? (bins[t] & ~sets[t]) == 0 : bins[t] == sets[t];
            }
            if (in_it) best = cost;
          }
          const double b = told ? static_cast<double>(*told) : kInf;
          ++looks, above += !told, tight += b == best;
          const bool last = !open && bins.size() + 1 == sizes.size();
          CHECK(last ? b == best : b <= best);
          exact += last;
        };
        partition_max_search(in, o);
      }
    }
  }
  std::printf("  %lld sets priced, %lld of them all of a partition, %lld above U, %lld bounds met by a partition\n", looks, exact,
              above, tight);
  CHECK(above > 0 && tight > exact);
}

// The partitions that the enumeration comes to without the bound: of every partition one that is the same up to exchanged
// bins of one size and equal items, where equal means that exchanging both rows and both columns leaves the loads as they are.
TEST(partition_max_keeps_one_of_each_orbit) {
  Rng rng(4);
  long long labelled = 0, orbits = 0, kept = 0;
  for (const std::vector<int>& sizes : kSizes) {
    if (sizes.size() == 1 || (milp_test::kSanitized && sizes.size() > 3)) continue;
    for (int i = 0; i < milp_test::sanitized_count(10, 2); ++i) {
      const Draft d = random_draft(rng, sizes, kKinds[i % 5], 1 + i % 3);
      const PartitionInstance in = read(build(d));
      std::vector<int> type(static_cast<size_t>(d.n));
      for (int j = 0; j < d.n; ++j) {
        at(type, j) = j;
        for (int k = j - 1; k >= 0; --k) {
          std::vector<int> to(type.size());
          std::iota(to.begin(), to.end(), 0);
          std::swap(at(to, j), at(to, k));
          bool same = true;
          for (int a = 0; a < d.n; ++a) {
            for (int b = 0; b < d.n; ++b) same = same && at(at(d.w, a), b) == at(at(d.w, at(to, a)), at(to, b));
          }
          if (same) at(type, j) = at(type, k);
        }
      }
      // A partition up to both: per bin the types of its items, sorted, and the bins of equal size sorted.
      const auto orbit = [&](const std::vector<std::vector<int>>& bins) {
        std::vector<std::vector<int>> key = bins;
        for (auto& bin : key) {
          for (int& j : bin) j = at(type, j);
          std::sort(bin.begin(), bin.end());
        }
        std::sort(key.begin() + (sizes[0] != sizes[1]), key.end());
        return key;
      };
      std::set<std::vector<std::vector<int>>> all, seen;
      each_partition(sizes, [&](const std::vector<int>& bin) {
        std::vector<std::vector<int>> bins(sizes.size());
        for (int j = 0; j < d.n; ++j) at(bins, at(bin, j)).push_back(j);
        all.insert(orbit(bins));
        ++labelled;
      });
      PartitionOptions o;
      o.bound = false;
      o.look = [&](const std::vector<uint32_t>& filled, bool open, std::optional<uint64_t>) {
        if (open || filled.size() + 1 < sizes.size()) return;
        std::vector<std::vector<int>> bins(sizes.size());
        for (int j = 0; j < d.n; ++j) {
          size_t t = 0;
          while (t < filled.size() && !(filled[t] >> j & 1)) ++t;
          bins[t].push_back(j);
        }
        seen.insert(orbit(bins));
        ++kept;
      };
      partition_max_search(in, o);
      CHECK(seen == all);
      orbits += static_cast<long long>(all.size());
    }
  }
  std::printf("  %lld labelled partitions in %lld orbits, %lld gone through\n", labelled, orbits, kept);
  CHECK(orbits < labelled / 4 && kept < labelled / 2);
}

// The control of the tests above: each step of the proof left out must give a wrong answer that they see.
TEST(partition_max_broken_proofs_are_seen) {
  for (int broken = 0; broken <= 5; ++broken) {
    Rng rng(5);
    int wrong = 0, lost = 0;
    const int count = 200;
    for (int i = 0; i < count; ++i) {
      Draft d = random_draft(rng, {3, 2, 2}, broken == 3 ? Kind::Columns : kKinds[i % 5], broken == 2 ? 4 : 3, broken == 5);
      if (broken == 2) change_one_bin(rng, d);
      std::vector<int> bin(7, 0);
      const double best = broken == 2 ? best_of_points(d) : best_of_partitions(d, &bin);
      const Model m = build(d, broken == 2 ? &rng : nullptr);
      if (broken == 2) CHECK(!refused(m).empty());
      const PartitionInstance in = read(m, broken);
      PartitionOptions o;
      o.broken = broken;
      if (broken == 4) o.trials = 30;
      // The optimum as the witness: named when a step drops it, or a partition that is the same up to the rules.
      if (broken != 2 && best < kInf) o.witness.assign(bin.begin(), bin.end());
      const PartitionResult r = partition_max_search(in, o);
      const bool ok = right(m, in, r, best);
      wrong += !ok;
      lost += r.lost != nullptr;
      if (broken == 0) CHECK(ok && !r.lost);
      if (broken == 1) CHECK(ok == !r.lost);
      if (broken == 3 || (broken == 4 && best < kInf)) CHECK(ok || r.lost);
    }
    std::printf("  proof step %d left out: %d of %d wrong, %d witnesses lost\n", broken, wrong, count, lost);
    CHECK_EQ(wrong > 0, broken != 0);
  }
}

// The cap at every place: never past it, never a proof, and what is there is the best of the part enumerated.
TEST(partition_max_caps_at_every_place) {
  Rng rng(6);
  for (const std::vector<int>& sizes : {std::vector<int>{3, 3}, {3, 2, 2}, {3, 3, 3}}) {
    const Draft d = random_draft(rng, sizes, Kind::Any, 6);
    const Model m = build(d, &rng);
    const PartitionInstance in = read(m);
    const PartitionResult whole = partition_max_search(in, {});
    REQUIRE(whole.has_point);
    uint64_t last = UINT64_MAX;
    for (long long cap = 1; cap <= whole.trials + 1; ++cap) {
      PartitionOptions o;
      o.trials = cap, o.estimate = false, o.witness = whole.bin;
      const PartitionResult r = partition_max_search(in, o);
      CHECK(r.end == (cap <= whole.trials ? PartitionEnd::Trials : PartitionEnd::Complete));
      CHECK_EQ(r.trials, std::min(cap, whole.trials));
      CHECK(!r.lost);
      if (!r.has_point) continue;
      CHECK(r.cost <= last && r.cost >= whole.cost);
      last = r.cost;
      CHECK_EQ(m.objective_value(partition_max_point(in, r.bin)), static_cast<double>(r.cost));
    }
    CHECK_EQ(last, whole.cost);
    // The choices of the first bin are counted before anything is stored or priced.
    PartitionOptions o;
    o.first = whole.first;
    CHECK(partition_max_search(in, o).end == PartitionEnd::Complete);
    o.first = whole.first - 1;
    const PartitionResult r = partition_max_search(in, o);
    CHECK(r.end == PartitionEnd::First && r.trials == 0 && r.bytes == 0 && r.first == whole.first && !r.has_point);
  }
  // Too many of them for any list: 16 of 32 items.
  Loads w(32, std::vector<int>(32, 0));
  for (int j = 0; j < 32; ++j) at(at(w, j), j) = 1 + j;
  const PartitionResult r = partition_max_search(read(build(draft({16, 16}, w, 0, 100))), {});
  CHECK(r.end == PartitionEnd::First && r.first == 300540195 && r.trials == 0);  // 15 of 31 beside the first
  // As many, all equal: one of them.
  for (int j = 0; j < 32; ++j) at(at(w, j), j) = 1;
  const PartitionResult s = partition_max_search(read(build(draft({16, 16}, w, 0, 100))), {});
  CHECK(s.end == PartitionEnd::Complete && s.first == 1 && s.trials == 1 && s.cost == 32 && s.classes == 1);
}

// An enumeration that the cap cannot hold ends early, by the estimate; one that needs 1/kProbe of the cap is never asked.
TEST(partition_max_estimate) {
  Rng rng(7);
  const Draft d = random_draft(rng, {5, 5, 5, 5}, Kind::Any, 4);
  const PartitionInstance in = read(build(d));
  PartitionOptions o;
  o.trials = milp_test::sanitized_count(400000, 4);  // a cap of 100000 there: the second argument divides (T-0889)
  const PartitionResult r = partition_max_search(in, o);
  CHECK(r.end == PartitionEnd::Estimate && r.trials >= o.trials / PartitionOptions::kProbe && r.trials < o.trials / 2);
  CHECK(r.has_point);
  o.estimate = false;
  const PartitionResult s = partition_max_search(in, o);
  CHECK(s.end == PartitionEnd::Trials && s.trials == o.trials && s.cost <= r.cost);
  const PartitionInstance small = read(build(random_draft(rng, {4, 4, 4, 4}, Kind::Any, 4)));
  const PartitionResult whole = partition_max_search(small, {});
  REQUIRE(whole.end == PartitionEnd::Complete && whole.trials > 4 * PartitionOptions::kPoll);
  o.estimate = true;
  o.trials = PartitionOptions::kProbe * (whole.trials + 1);
  CHECK(partition_max_search(small, o).end == PartitionEnd::Complete);
}

// A stop at each place where it is asked for, and a partition refused.
TEST(partition_max_stops_at_every_place) {
  Rng rng(8);
  const PartitionInstance in = read(build(random_draft(rng, {4, 4, 4, 4}, Kind::Any, 5)));
  int asked = 0, accepted = 0;
  PartitionOptions o;
  o.stop = [&] { return ++asked < 0; };
  o.accept = [&](const std::vector<Index>&, uint64_t) { return ++accepted > 0; };
  const PartitionResult whole = partition_max_search(in, o);
  const int places = asked, better = accepted;
  CHECK(whole.end == PartitionEnd::Complete);
  CHECK(places >= 1 + better + static_cast<int>(whole.trials / PartitionOptions::kPoll) - 1);
  CHECK(whole.trials > 2 * PartitionOptions::kPoll);
  const int step = milp_test::kSanitized ? 1 + places / 8 : 1;
  for (int k = 1; k <= places; k += step) {
    asked = accepted = 0;
    o.stop = [&] { return ++asked == k; };
    const PartitionResult r = partition_max_search(in, o);
    CHECK(r.end == PartitionEnd::Stopped && asked == k);
    CHECK_EQ(r.has_point, accepted > 0);
    CHECK(r.trials <= whole.trials && (!r.has_point || r.cost >= whole.cost));
  }
  for (int k = 1; k <= better; ++k) {
    accepted = 0;
    o.stop = nullptr;
    o.accept = [&](const std::vector<Index>&, uint64_t) { return ++accepted != k; };
    const PartitionResult r = partition_max_search(in, o);
    CHECK(r.end == PartitionEnd::Refused && accepted == k);
    CHECK(r.has_point == (k > 1) && (k == 1 || r.cost > whole.cost));
  }
  std::printf("  %lld sets priced, %d places to stop, %d partitions to refuse\n", whole.trials, places, better);
}

TEST(partition_max_work_is_counted) {
  Rng rng(9);
  const PartitionInstance in = read(build(random_draft(rng, {4, 3, 3}, Kind::Any, 5)));
  const long long before = work::now();
  const PartitionResult r = partition_max_search(in, {});
  const long long used = work::now() - before;
  CHECK(used >= kPartitionTrialWork * r.trials && used <= kPartitionTrialWork * r.trials + 100000);
  const long long again = work::now();
  partition_max_search(in, {});
  CHECK_EQ(work::now() - again, used);
}

// ---- what is read -------------------------------------------------------------------------------------------------

// Items, bins, rows and columns in any order: the loads that are read are those of the items that the columns belong to.
TEST(partition_max_reads_any_order) {
  Rng rng(10);
  for (const std::vector<int>& given : kSizes) {
    for (int i = 0; i < 20; ++i) {
      std::vector<int> sizes = given;
      shuffle(rng, sizes);
      const Draft d = random_draft(rng, sizes, kKinds[i % 5], 5);
      std::vector<int> place;
      const PartitionInstance in = read(build(d, &rng, &place));
      std::vector<int> from(place.size());
      for (int j = 0; j < static_cast<int>(place.size()); ++j) at(from, at(place, j)) = j;
      CHECK(in.items == d.n && in.bins == d.q && static_cast<int>(in.offset) == d.d);
      const auto cell = [&](int j, int t) { return at(from, static_cast<int>(at(in.cell, j * d.q + t))); };
      for (int j = 0; j < d.n; ++j) {
        const int item = cell(j, 0) / d.q;
        CHECK_EQ(at(from, static_cast<int>(at(in.excess, j))), d.z(item));
        for (int t = 0; t < d.q; ++t) {
          CHECK(cell(j, t) / d.q == item && cell(j, t) % d.q == cell(0, t) % d.q);
          CHECK_EQ(static_cast<int>(in.bin_size(static_cast<size_t>(t))), at(sizes, cell(j, t) % d.q));
        }
        for (int k = 0; k < d.n; ++k) {
          CHECK_EQ(static_cast<int>(at(in.weight, j * d.n + k)), at(at(d.w, item), cell(k, 0) / d.q));
        }
      }
      CHECK(in.first >= in.size && in.first + (in.bins - 1) * in.size == in.items);
    }
  }
}

TEST(partition_max_partition_of_a_point) {
  Rng rng(11);
  const Draft d = random_draft(rng, {3, 2, 2}, Kind::Any, 5, true);
  const Model m = build(d);
  const PartitionInstance in = read(m);
  std::vector<Index> bin;
  each_partition(d.sizes, [&](const std::vector<int>& b) {
    bin.assign(b.begin(), b.end());
    const std::vector<double> x = partition_max_point(in, bin);
    CHECK(partition_max_bins(in, x) == bin);
    const double cost = price(d, b);
    const std::optional<uint64_t> told = partition_max_cost(in, bin);
    CHECK_EQ(told.has_value(), cost < kInf);
    CHECK_EQ(m.violation(x).max() == 0.0, cost < kInf);
    if (told) CHECK(static_cast<double>(*told) == cost && m.objective_value(x) == cost);
  });
  const std::vector<double> x = partition_max_point(in, bin);
  for (int j = 0; j < d.n * d.q; ++j) {
    for (const double v : {1.0 - at(x, j), 0.5, std::nan(""), at(x, j) + 1e-5}) {
      std::vector<double> y = x;
      at(y, j) = v;
      CHECK(partition_max_bins(in, y).empty());
    }
    std::vector<double> y = x;
    at(y, j) += 1e-7;
    CHECK(partition_max_bins(in, y) == bin);
  }
  // An item moved: the sizes are others.
  std::vector<double> y = x;
  const int t = static_cast<int>(bin[0]);
  at(y, t) = 0.0, at(y, (t + 1) % d.q) = 1.0;
  CHECK(partition_max_bins(in, y).empty());
  CHECK(partition_max_bins(in, {}).empty());
  CHECK(partition_max_bins(in, std::vector<double>(x.size(), 0.0)).empty());
}

// One thing changed anywhere: not read. Each change is tried on models in a random order, so at random places.
TEST(partition_max_reads_nothing_else) {
  struct Change {
    const char* what;
    std::function<void(Rng&, Draft&)> apply;
  };
  const auto item = [](Rng& r, Draft& d) -> Draft::Row& { return at(d.rows, draw(r, 0, d.n - 1)); };
  const auto bin = [](Rng& r, Draft& d) -> Draft::Row& { return at(d.rows, d.n + draw(r, 0, d.q - 1)); };
  const auto load = [](Rng& r, Draft& d) -> Draft::Row& {
    const int i = draw(r, 0, d.n - 1);
    return at(d.rows, d.load(i, draw(r, 0, d.q - 1)));
  };
  const auto binary = [](Rng& r, Draft& d) -> Draft::Col& { return at(d.cols, draw(r, 0, d.n * d.q - 1)); };
  const auto paid = [](Rng& r, Draft& d) -> Draft::Col& { return at(d.cols, d.z(draw(r, 0, d.n - 1))); };
  const auto entry = [](Rng& r, Draft::Row& row) -> double& { return at(row.a, draw(r, 0, static_cast<int>(row.a.size()) - 1)).second; };
  const auto weight = [](Rng& r, Draft::Row& row) -> double& {
    return at(row.a, draw(r, 1, static_cast<int>(row.a.size()) - 1)).second;
  };
  // The same change of W in every bin.
  const auto loads = [](Draft& d, const std::function<void(Loads&)>& change) {
    Loads w = d.w;
    change(w);
    d = draft(d.sizes, w, d.d, d.u);
  };
  std::vector<Change> changes = {
      {"an entry of one bin", change_one_bin},
      {"an entry less", [=](Rng& r, Draft& d) { load(r, d).a.pop_back(); }},
      {"an entry more", [](Rng& r, Draft& d) {
         for (int i = draw(r, 0, d.n - 1);; i = (i + 1) % d.n) {
           for (int j = 0; j < d.n; ++j) {
             if (at(at(d.w, i), j)) continue;
             const int t = draw(r, 0, d.q - 1);
             return at(d.rows, d.load(i, t)).a.push_back({d.x(j, t), -1.0});
           }
         }
       }},
      {"a load of another bin's binary", [](Rng& r, Draft& d) {
         const int t = draw(r, 0, d.q - 1);
         auto& a = at(d.rows, d.load(draw(r, 0, d.n - 1), t)).a;
         a[1].first += (t + 1) % d.q - t;
       }},
      {"two load rows of one bin with each other's column", [](Rng& r, Draft& d) {
         const int i = draw(r, 0, d.n - 1), k = (i + draw(r, 1, d.n - 1)) % d.n, t = draw(r, 0, d.q - 1);
         std::swap(at(d.rows, d.load(i, t)).a[0].first, at(d.rows, d.load(k, t)).a[0].first);
       }},
      {"a continuous column in a bin's row twice, in another not", [](Rng& r, Draft& d) {
         const int i = draw(r, 0, d.n - 1), k = (i + draw(r, 1, d.n - 1)) % d.n, t = draw(r, 0, d.q - 1);
         at(d.rows, d.load(i, t)).a.erase(at(d.rows, d.load(i, t)).a.begin());
         at(d.rows, d.load(k, t)).a.push_back({d.z(i), 1.0});
       }},
      {"a load row of a bin in place of another", [](Rng& r, Draft& d) {
         const int i = draw(r, 0, d.n - 1), t = draw(r, 0, d.q - 1);
         at(d.rows, d.load(i, t)) = at(d.rows, d.load(i, (t + 1) % d.q));
       }},
      {"a load row without a load", [=](Rng& r, Draft& d) { load(r, d).a.resize(1); }},
      {"a binary twice in place of another bin's", [](Rng& r, Draft& d) {
         const int j = draw(r, 0, d.n - 1), p = d.x(j, 0), q = d.x(j, 1);
         for (Draft::Row& row : d.rows) {
           std::erase_if(row.a, [=](const auto& e) { return e.first == p; });
           for (size_t k = 0; k < row.a.size(); ++k) {
             if (row.a[k].first != q) continue;
             row.a.push_back({p, row.a[k].second});
             break;
           }
         }
       }},
      {"a load row with both sides",[=](Rng& r, Draft& d) { load(r, d).ub = 1000.0; }},
      {"a load row without a side", [=](Rng& r, Draft& d) { load(r, d).lb = -kInf; }},
      {"a load row that is an equation", [=](Rng& r, Draft& d) { Draft::Row& q = load(r, d); q.ub = q.lb; }},
      {"a load row on the other side", [=](Rng& r, Draft& d) { Draft::Row& q = load(r, d); q.ub = q.lb, q.lb = -kInf; }},
      {"another U for one", [=](Rng& r, Draft& d) { paid(r, d).ub += 1.0; }},
      {"no U for one", [=](Rng& r, Draft& d) { paid(r, d).ub = kInf; }},
      {"no U", [](Rng&, Draft& d) { for (int i = 0; i < d.n; ++i) at(d.cols, d.z(i)).ub = kInf; }},
      {"U between integers", [](Rng&, Draft& d) { for (int i = 0; i < d.n; ++i) at(d.cols, d.z(i)).ub += 0.5; }},
      {"U below 0", [](Rng&, Draft& d) { for (int i = 0; i < d.n; ++i) at(d.cols, d.z(i)).ub = -1.0; }},
      {"d between integers", [](Rng&, Draft& d) { for (int i = 0; i < d.n * d.q; ++i) at(d.rows, d.load(0, 0) + i).lb -= 0.5; }},
      {"d below 0", [](Rng&, Draft& d) { for (int i = 0; i < d.n * d.q; ++i) at(d.rows, d.load(0, 0) + i).lb = 1.0; }},
      {"d too large", [](Rng&, Draft& d) { for (int i = 0; i < d.n * d.q; ++i) at(d.rows, d.load(0, 0) + i).lb = -32768.0; }},
      {"a continuous column that is integral", [=](Rng& r, Draft& d) { paid(r, d).type = VarType::Integer; }},
      {"a binary that is not", [=](Rng& r, Draft& d) { binary(r, d).type = VarType::Continuous; }},
      {"a continuous column like the others as a binary", [=](Rng& r, Draft& d) { binary(r, d) = paid(r, d); }},
      {"a binary fixed at 1", [=](Rng& r, Draft& d) { binary(r, d).lb = 1.0; }},
      {"a binary fixed at 0", [=](Rng& r, Draft& d) { binary(r, d).ub = 0.0; }},
      {"a bin too large", [=](Rng& r, Draft& d) { Draft::Row& q = bin(r, d); q.lb += 1.0, q.ub += 1.0; }},
      {"a bin too small", [=](Rng& r, Draft& d) { Draft::Row& q = bin(r, d); q.lb -= 1.0, q.ub -= 1.0; }},
      {"a bin's equation twice in place of another", [](Rng& r, Draft& d) {
         const int t = draw(r, 0, d.q - 1);
         at(d.rows, d.n + t) = at(d.rows, d.n + (t + 1) % d.q);
       }},
      {"an item's equation twice in place of another", [](Rng& r, Draft& d) {
         const int j = draw(r, 0, d.n - 1);
         at(d.rows, j) = at(d.rows, (j + 1) % d.n);
       }},
      {"an inequality for an item", [=](Rng& r, Draft& d) { item(r, d).lb = -kInf; }},
      {"an inequality for a bin", [=](Rng& r, Draft& d) { bin(r, d).ub = kInf; }},
      {"binaries of an item with each other's bins", [](Rng& r, Draft& d) {
         const int j = draw(r, 0, d.n - 1), t = draw(r, 0, d.q - 1), s = (t + 1) % d.q;
         std::swap(at(at(d.rows, d.n + t).a, j), at(at(d.rows, d.n + s).a, j));
       }},
      {"binaries of a bin with each other's items", [](Rng& r, Draft& d) {
         const int j = draw(r, 0, d.n - 1), k = (j + 1) % d.n, t = draw(r, 0, d.q - 1);
         std::swap(at(at(d.rows, j).a, t), at(at(d.rows, k).a, t));
       }},
      {"a binary of two items", [](Rng& r, Draft& d) {
         const int j = draw(r, 0, d.n - 1), t = draw(r, 0, d.q - 1);
         at(d.rows, j).a.push_back(at(at(d.rows, (j + 1) % d.n).a, t));
       }},
      {"a binary of no item", [=](Rng& r, Draft& d) { item(r, d).a.pop_back(); }},
      {"a binary of no bin", [=](Rng& r, Draft& d) { bin(r, d).a.pop_back(); }},
      {"a continuous column in an equation", [=](Rng& r, Draft& d) {
         at(d.rows, d.load(0, 0)).a.erase(at(d.rows, d.load(0, 0)).a.begin());
         item(r, d).a.push_back({d.z(0), 1.0});
       }},
      {"two items that may not go together", [](Rng& r, Draft& d) {
         const int j = draw(r, 0, d.n - 1), t = draw(r, 0, d.q - 1);
         d.rows.push_back({-kInf, 1.0, {{d.x(j, t), 1.0}, {d.x((j + 1) % d.n, t), 1.0}}});
       }},
      {"a row more", [=](Rng& r, Draft& d) { d.rows.push_back(load(r, d)); }},
      {"a free row more", [](Rng&, Draft& d) { d.rows.push_back({-kInf, kInf, {{0, 1.0}}}); }},
      {"an empty row more", [](Rng&, Draft& d) { d.rows.push_back({0.0, 0.0, {}}); }},
      {"a row less", [](Rng& r, Draft& d) { d.rows.erase(d.rows.begin() + draw(r, 0, static_cast<int>(d.rows.size()) - 1)); }},
      {"a column more", [](Rng&, Draft& d) { d.cols.emplace_back(); }},
      {"two largest loads of an item", [=](Rng& r, Draft& d) {
         const int i = draw(r, 0, d.n - 1), j = (i + draw(r, 1, d.n - 1)) % d.n;
         loads(d, [=](Loads& w) { at(at(w, i), j) = at(at(w, i), i); });
       }},
      {"the largest loads of two items at one", [=](Rng& r, Draft& d) {
         const int i = draw(r, 0, d.n - 1), j = (i + draw(r, 1, d.n - 1)) % d.n;
         loads(d, [=](Loads& w) { at(at(w, i), j) = at(at(w, i), i) + 1; });
       }},
      {"a load below 0", [=](Rng& r, Draft& d) {
         const int i = draw(r, 0, d.n - 1), j = (i + draw(r, 1, d.n - 1)) % d.n;
         loads(d, [=](Loads& w) { at(at(w, i), j) = -1; });
       }},
      {"loads too large", [=](Rng& r, Draft& d) {
         const int i = draw(r, 0, d.n - 1);
         loads(d, [=](Loads& w) { at(at(w, i), i) = 40000; });
       }},
      {"a load out of range", [=](Rng& r, Draft& d) {
         const int i = draw(r, 0, d.n - 1);
         loads(d, [=](Loads& w) { at(at(w, i), i) = 65536 + at(at(w, i), i); });
       }},
  };
  for (const double v : {1.0 + 1e-12, 1.0 - 1e-12, 2.0, -1.0, 0.5}) {
    changes.push_back({"an entry of an item's equation", [=](Rng& r, Draft& d) { entry(r, item(r, d)) = v; }});
    changes.push_back({"an entry of a bin's equation", [=](Rng& r, Draft& d) { entry(r, bin(r, d)) = v; }});
    changes.push_back({"a continuous column's entry", [=](Rng& r, Draft& d) { load(r, d).a[0].second = v; }});
    changes.push_back({"a load of one bin", [=](Rng& r, Draft& d) { weight(r, load(r, d)) *= v; }});
    changes.push_back({"a continuous column's cost", [=](Rng& r, Draft& d) { paid(r, d).cost = v; }});
    changes.push_back({"a binary's cost", [=](Rng& r, Draft& d) { binary(r, d).cost = v - 1.5; }});
    // In every bin alike.
    if (v > 0.0 && v != 2.0) {
      changes.push_back({"a load that is no integer", [=](Rng& r, Draft& d) {
        const int i = draw(r, 0, d.n - 1);
        for (int t = 0; t < d.q; ++t) {
          for (auto& [j, a] : at(d.rows, d.load(i, t)).a) a = j == d.x(i, t) ? -5.0 * v : a;
        }
      }});
    }
  }
  for (const double v : {1e-12, -1e-12, 1.0, -1.0}) {
    changes.push_back({"an item's side", [=](Rng& r, Draft& d) { Draft::Row& q = item(r, d); q.lb += v, q.ub += v; }});
    changes.push_back({"a bin's side", [=](Rng& r, Draft& d) { Draft::Row& q = bin(r, d); q.lb += v, q.ub += v; }});
    changes.push_back({"a load row's side", [=](Rng& r, Draft& d) { load(r, d).lb += v; }});
    changes.push_back({"a continuous column's lower bound", [=](Rng& r, Draft& d) { paid(r, d).lb = v; }});
    changes.push_back({"a binary's lower bound", [=](Rng& r, Draft& d) { Draft::Col& c = binary(r, d); c.type = VarType::Integer, c.lb = v; }});
    changes.push_back({"a binary's upper bound", [=](Rng& r, Draft& d) { Draft::Col& c = binary(r, d); c.type = VarType::Integer, c.ub += v; }});
  }
  for (const VarType t : {VarType::SemiContinuous, VarType::SemiInteger}) {
    changes.push_back({"a semi-continuous column", [=](Rng& r, Draft& d) { at(d.cols, draw(r, 0, d.n * (d.q + 1) - 1)).type = t; }});
  }
  int tried = 0;
  std::set<std::string> reasons;
  for (const std::vector<int>& sizes : {std::vector<int>{3, 2, 2}, {3, 3}, {4, 3, 3}, {2, 2, 2, 2}}) {
    Rng rng(12 + static_cast<unsigned>(sizes.size() * 10) + static_cast<unsigned>(sizes[0]));
    for (const Change& c : changes) {
      for (int i = 0; i < 4; ++i) {
        Draft d = random_draft(rng, sizes, Kind::Any, 3);
        at(at(d.w, 0), 1) = 0;  // a place without an entry at least
        d = draft(d.sizes, d.w, d.d, d.u);
        CHECK(refused(build(d, &rng)).empty());
        c.apply(rng, d);
        const std::string reason = refused(build(d, i ? &rng : nullptr));
        if (reason.empty()) std::printf("  read with a change: %s (%d items)\n", c.what, d.n);
        CHECK(!reason.empty());
        reasons.insert(reason);
        ++tried;
      }
    }
  }
  // Sizes that are none of equal bins beside one larger one.
  for (const std::vector<int>& sizes : {std::vector<int>{3, 3, 2}, {4, 3, 2}, {4, 4, 2, 2}, {6, 1}, {5, 1, 1}, {7, 0}}) {
    Rng rng(13);
    const int n = std::accumulate(sizes.begin(), sizes.end(), 0);
    reasons.insert(refused(build(draft(sizes, random_loads(rng, n, Kind::Any, 3), 2, 9), &rng)));
    ++tried;
  }
  CHECK(!reasons.count(""));
  std::printf("  %d changed models, refused for %zu reasons\n", tried, reasons.size());
  CHECK_EQ(reasons.size(), size_t{30});  // all but the four of the next test but one
}

// A row changed in one bin: the model is another one, with another optimum or not.
TEST(partition_max_one_bin_changed) {
  Rng rng(14);
  int changed = 0;
  const int count = milp_test::sanitized_count(150, 20);
  for (int i = 0; i < count; ++i) {
    Draft d = random_draft(rng, {3, 2, 2}, kKinds[i % 5], 4);
    const double before = best_of_partitions(d);
    CHECK_EQ(best_of_points(d), before);
    change_one_bin(rng, d);
    CHECK(!refused(build(d, &rng)).empty());
    changed += best_of_points(d) != before;
  }
  std::printf("  %d of %d with another optimum\n", changed, count);
  CHECK(changed > 0);
}

// What is not in the rows and columns: the sense, a constant, other objectives, quadratic and logical parts, and entries
// that a reader of a file would have summed.
TEST(partition_max_reads_linear_models_only) {
  Rng rng(15);
  const Model m = build(random_draft(rng, {3, 2, 2}, Kind::Any, 5), &rng);
  CHECK(refused(m).empty());
  std::set<std::string> reasons;
  const auto no =[&](const std::function<void(Model&)>& change) {
    Model c = m;
    change(c);
    const std::string reason = refused(c);
    reasons.insert(reason);
    return !reason.empty();
  };
  CHECK(no([](Model& c) { c.sense = ObjSense::Maximize; }));
  CHECK(no([](Model& c) { c.obj_offset = 1.0; }));
  CHECK(no([](Model& c) { c.obj_offset = 1e-12; }));
  CHECK(no([](Model& c) { c.objectives.emplace_back(); }));
  CHECK(no([](Model& c) { c.add_q(0, 1, 1.0); }));
  CHECK(no([](Model& c) { c.add_qrow(0, 0, 1, 1.0); }));
  CHECK(no([](Model& c) { c.sos.push_back({"s", 1, {0, 1}, {1.0, 2.0}}); }));
  CHECK(no([](Model& c) { c.indicators.push_back({"i", 0, 1, {1}, {1.0}, 0.0, 1.0}); }));
  // An entry on its neighbour's row, in each column; an entry that is 0; one in no row.
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
      CHECK(no([k](Model& c) { c.A.value[static_cast<size_t>(k)] = 0.0; }));
      CHECK(no([k](Model& c) { c.A.index[static_cast<size_t>(k)] = -1; }));
      CHECK(no([k](Model& c) { c.A.index[static_cast<size_t>(k)] = c.num_rows(); }));
      if (k + 1 == m.A.end(j)) continue;
      CHECK(no([k](Model& c) { c.A.index[static_cast<size_t>(k)] = c.A.index[static_cast<size_t>(k) + 1]; }));
    }
  }
  for (const char* only_here : {"not a minimization", "an objective constant", "an entry outside the rows",
                                "two entries of a column in one row"}) {
    CHECK(reasons.count(only_here));
  }
}

// The sizes on both sides of those read; they are refused before anything else is looked at.
TEST(partition_max_sizes) {
  Rng rng(16);
  const auto sized = [&](const std::vector<int>& sizes) {
    const int n = std::accumulate(sizes.begin(), sizes.end(), 0);
    return build(draft(sizes, random_loads(rng, n, Kind::Any, 3), 2, 100));
  };
  long long looked = 0;
  for (const std::vector<int>& sizes : {std::vector<int>{2, 2}, {3, 2}, {16, 16}, {30, 2}, {5, 5, 5, 5, 6}, std::vector<int>(16, 2)}) {
    CHECK(refused(sized(sizes), &looked).empty());
    CHECK(looked > 0);
  }
  for (const std::vector<int>& sizes : {std::vector<int>{3}, {2, 1}, {8}, {17, 16}, {31, 2}, std::vector<int>(17, 2)}) {
    CHECK(!refused(sized(sizes), &looked).empty());
    CHECK_EQ(looked, 0);
  }
  ModelBuilder b;
  CHECK(!refused(b.build(), &looked).empty() && looked == 0);
}

// The largest loads that the 16 bits hold, and one more; loads that differ in the last unit only.
TEST(partition_max_largest_loads) {
  Rng rng(17);
  int read_it = 0;
  for (const std::vector<int>& sizes : {std::vector<int>{3, 3}, {3, 2, 2}, {2, 2, 2, 2}}) {
    const int n = std::accumulate(sizes.begin(), sizes.end(), 0), q = static_cast<int>(sizes.size());
    const int most = 65535 / q - (q - 1);  // a row's sum
    for (int i = 0; i < 20; ++i) {
      Loads w(static_cast<size_t>(n), std::vector<int>(static_cast<size_t>(n)));
      for (int k = 0; k < n; ++k) {
        int rest = most - (i % 2 ? draw(rng, 0, 3) : 0);
        for (int j = 0; j < n; ++j) {
          if (j != k) rest -= at(at(w, k), j) = most / n - draw(rng, 1, 3);
        }
        at(at(w, k), k) = rest;
      }
      const int d = i % 3 ? draw(rng, 0, most / q + 100) : i % 2 ? 32767 : 0;
      const Draft g = draft(sizes, w, d, 60000);
      const Model m = build(g, &rng);
      const PartitionInstance in = read(m);
      CHECK(right(m, in, partition_max_search(in, {}), best_of_partitions(g)));
      ++read_it;
      if (i % 2) continue;
      const int k = draw(rng, 0, n - 1);
      ++at(at(w, k), k);
      CHECK_EQ(refused(build(draft(sizes, w, d, 60000), &rng)), std::string("loads too large"));
    }
  }
  std::printf("  %d models at the limit\n", read_it);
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
  if (best == kInf) return r.status != Status::Optimal && !r.has_solution;
  if (r.has_solution && (m.violation(r.x).max() > 1e-6 || r.objective < best - 1e-6 * (1.0 + best))) return false;
  if (is_finite(r.bound) && r.bound > best + 1e-9 * (1.0 + best)) return false;
  if (r.status != Status::Optimal) return true;
  return r.has_solution && r.objective - best <= std::max(p.mip_abs_gap, p.mip_rel_gap * best) + 1e-6 * (1.0 + best);
}

PartitionCounts since(const PartitionCounts& c) {
  const PartitionCounts n = partition_max_counts();
  return {n.looked - c.looked, n.tried - c.tried, n.proven - c.proven, n.capped - c.capped, n.stopped - c.stopped,
          n.refused - c.refused};
}

}  // namespace

TEST(partition_max_solves_against_the_optimum) {
  Rng rng(18);
  const PartitionCounts c0 = partition_max_counts();
  const int count = milp_test::sanitized_count(40, 5);
  int none = 0;
  for (int i = 0; i < count; ++i) {
    const std::vector<std::vector<int>> some = {{3, 2, 2}, {3, 3}, {2, 2, 2}, {4, 2, 2}};
    const Draft d = random_draft(rng, at(some, i % 4), kKinds[i % 5], i % 3 ? 5 : 2, i % 3 == 0);
    const Model m = build(d, &rng);
    const double best = best_of_partitions(d);
    const SolverParams p = quiet(1 + i % 3, i % 2 == 0);
    const PartitionCounts before = partition_max_counts();
    milp_test::ScopedEnv env("MILP_PARTITION_MAX", "0");
    const SolveResult off = solve(m, p);
    CHECK(off.status == (best == kInf ? Status::Infeasible : Status::Optimal) && holds(m, off, best, p));
    CHECK_EQ(since(before).looked, 0);  // off: not even a look
    env.set("MILP_PARTITION_MAX", "1");
    const SolveResult r = solve(m, p);
    CHECK(since(before).looked == 1 && since(before).proven == 1);
    CHECK(r.status == off.status && r.has_solution == (best < kInf) && !r.gap_open);
    CHECK_EQ(r.stats.nodes, 0);
    CHECK_EQ(r.stats.lp_iterations, 0);
    CHECK(r.stats.work > 0);
    none += best == kInf;
    if (best == kInf) continue;
    CHECK_EQ(m.violation(r.x).max(), 0.0);
    CHECK_EQ(r.objective, best);
    CHECK_EQ(r.bound, best);
  }
  CHECK_EQ(since(c0).proven, count);
  std::printf("  %d models, %d without a solution\n", count, none);
  if (!milp_test::kSanitized) CHECK(none > 0);
}

// Nothing set, or set to nothing, is 1 (T-0898): the same solve in every field, the answer the enumeration's; 0 is off,
// without even a look at the model.
TEST(partition_max_default) {
  Rng rng(898);
  for (int i = 0; i < 10; ++i) {
    const Draft d = random_draft(rng, {3, 2, 2}, kKinds[i % 5], 5, i % 3 == 0);
    const Model m = build(d, &rng);
    const double best = best_of_partitions(d);
    const SolverParams p = quiet();
    milp_test::ScopedEnv env("MILP_PARTITION_MAX", "1");
    const SolveResult set = solve(m, p);
    for (const char* value : {static_cast<const char*>(nullptr), ""}) {
      env.set("MILP_PARTITION_MAX", value);
      const PartitionCounts before = partition_max_counts();
      const SolveResult r = solve(m, p);
      CHECK(since(before).looked == 1 && since(before).proven == 1);
      CHECK(r.status == (best == kInf ? Status::Infeasible : Status::Optimal) && holds(m, r, best, p));
      CHECK(r.status == set.status && r.objective == set.objective && r.bound == set.bound && r.x == set.x);
      CHECK_EQ(r.stats.nodes, 0);
      CHECK_EQ(r.stats.work, set.stats.work);
    }
    env.set("MILP_PARTITION_MAX", "0");
    const PartitionCounts before = partition_max_counts();
    CHECK(holds(m, solve(m, p), best, p));
    CHECK_EQ(since(before).looked, 0);
  }
}

// Models with other rows, with the attempt on: the ordinary solve's, whatever their optimum.
TEST(partition_max_changed_models_are_solved) {
  Rng rng(19);
  const milp_test::ScopedEnv env("MILP_PARTITION_MAX", "1");
  const int count = milp_test::sanitized_count(30, 5);
  for (int i = 0; i < count; ++i) {
    Draft d = random_draft(rng, {3, 2, 2}, kKinds[i % 5], 4);
    if (i % 2) {
      change_one_bin(rng, d);
    } else {  // two items that may not go together in the first bin: the bins are no longer equal
      d.rows.push_back({-kInf, 1.0, {{d.x(0, 0), 1.0}, {d.x(1, 0), 1.0}}});
    }
    const Model m = build(d, &rng);
    const double best = best_of_points(d);
    const PartitionCounts before = partition_max_counts();
    const SolverParams p = quiet();
    const SolveResult r = solve(m, p);
    CHECK(since(before).looked == 1 && since(before).tried == 0);
    CHECK(r.status == Status::Optimal && holds(m, r, best, p));
    // Rejected: the solve without the attempt, up to the entries looked at.
    const milp_test::ScopedEnv none("MILP_PARTITION_MAX", "0");
    const SolveResult off = solve(m, p);
    CHECK(off.status == r.status && off.x == r.x && off.stats.nodes == r.stats.nodes);
    CHECK_EQ(off.stats.lp_iterations, r.stats.lp_iterations);
    CHECK(r.stats.work >= off.stats.work && r.stats.work < off.stats.work + 1000);
  }
}

// The control of the whole solves: the proof broken on purpose must give answers that the oracle calls wrong.
TEST(partition_max_broken_proofs_give_wrong_answers) {
  const milp_test::ScopedEnv env("MILP_PARTITION_MAX", "1");
  for (int broken = 0; broken <= 5; ++broken) {
    const milp_test::ScopedEnv how("MILP_DEBUG_PARTITION_MAX", std::to_string(broken).c_str());
    milp_test::ScopedEnv cap;
    if (broken == 4) cap.set("MILP_DEBUG_PARTITION_MAX_TRIALS", "25");
    Rng rng(20);
    int wrong = 0;
    const int count = 60;
    for (int i = 0; i < count; ++i) {
      Draft d = random_draft(rng, {3, 2, 2}, broken == 3 ? Kind::Columns : kKinds[i % 5], 3, broken == 5);
      if (broken == 2) change_one_bin(rng, d);
      const Model m = build(d, &rng);
      SolverParams p = quiet();
      p.mip_rel_gap = 0.0;
      const SolveResult r = solve(m, p);
      wrong += !holds(m, r, broken == 2 ? best_of_points(d) : best_of_partitions(d), p);
    }
    std::printf("  proof step %d left out: %d of %d wrong\n", broken, wrong, count);
    CHECK_EQ(wrong > 0, broken != 0);
  }
}

// Past a cap nothing is proven: the ordinary solve answers, with the best partition so far as its start.
TEST(partition_max_cap_goes_on) {
  Rng rng(21);
  const milp_test::ScopedEnv env("MILP_PARTITION_MAX", "1");
  int capped = 0;
  for (int i = 0; i < 6; ++i) {
    const Draft d = random_draft(rng, {3, 2, 2}, Kind::Any, 5);
    const Model m = build(d, &rng);
    const double best = best_of_partitions(d);
    const long long all = partition_max_search(read(m), {}).trials;
    for (const long long trials : {1LL, 40LL, all / 2, all, all + 1}) {
      const milp_test::ScopedEnv cap("MILP_DEBUG_PARTITION_MAX_TRIALS", std::to_string(trials).c_str());
      const PartitionCounts before = partition_max_counts();
      const SolverParams p = quiet(1 + i % 2, i % 4 < 2);
      const SolveResult r = solve(m, p);
      const PartitionCounts n = since(before);
      CHECK(n.tried == 1 && n.capped == (trials <= all) && n.proven == (trials > all));
      CHECK(r.status == Status::Optimal && holds(m, r, best, p));
      capped += static_cast<int>(n.capped);
    }
    // No time is left after it: the partition found is the answer, without a bound from it.
    const milp_test::ScopedEnv cap("MILP_DEBUG_PARTITION_MAX_TRIALS", std::to_string(all).c_str());
    SolverParams p = quiet();
    p.work_limit = static_cast<double>(kPartitionTrialWork * all + 20000);
    const SolveResult r = solve(m, p);
    CHECK(holds(m, r, best, p) && r.status != Status::Infeasible);
    if (r.status == Status::IterationLimit) CHECK(r.has_solution);
  }
  std::printf("  %d solves past a cap\n", capped);
  CHECK(capped >= 18);
}

// The limits of the solve: the status of the limit, at most a partition, and no bound.
TEST(partition_max_limits_of_the_solve) {
  Rng rng(22);
  const milp_test::ScopedEnv env("MILP_PARTITION_MAX", "1");
  const Model m = build(random_draft(rng, {4, 4, 4}, Kind::Any, 9), &rng);
  SolverParams p = quiet();
  const SolveResult whole = solve(m, p);
  REQUIRE(whole.status == Status::Optimal);
  const double best = whole.objective;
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
    const PartitionCounts before = partition_max_counts();
    r = solve(m, p);
    CHECK(holds(m, r, best, p));
    CHECK(r.status == Status::IterationLimit || r.status == Status::Optimal);
    CHECK_EQ(since(before).stopped, r.status == Status::IterationLimit);
    if (r.status == Status::IterationLimit) {
      CHECK(!is_finite(r.bound));
      // Not far past the limit: a poll's sets, or a better point's check.
      CHECK(static_cast<double>(r.stats.work) <= p.work_limit + 60000.0);
      ++stopped;
      with_point += r.has_solution;
    }
    const SolveResult again = solve(m, p);
    CHECK(again.status == r.status && again.x == r.x && again.stats.work == r.stats.work);
  }
  std::printf("  %d of 41 work limits reached, %d with a partition\n", stopped, with_point);
  CHECK(stopped > 10 && with_point > 5);
  // Without deterministic mode the work limit is none, as documented.
  p = quiet(1, false);
  p.work_limit = 0.0;
  CHECK(solve(m, p).status == Status::Optimal);
  // A memory limit too low for the list: not tried, nothing allocated, the ordinary solve has its say.
  const Draft small = random_draft(rng, {3, 2, 2}, Kind::Any, 4);
  const Model s = build(small);
  p = quiet();
  p.mem_limit_mb = 0;
  const PartitionCounts before = partition_max_counts();
  r = solve(s, p);
  CHECK(holds(s, r, best_of_partitions(small), p));
  CHECK(since(before).looked == 1 && since(before).tried == 0);
}

// The callback and the trace see each better partition; a callback that stops keeps the point it stopped on.
TEST(partition_max_callback_and_trace) {
  Rng rng(23);
  const milp_test::ScopedEnv env("MILP_PARTITION_MAX", "1");
  int points = 0, stops = 0;
  for (int i = 0; i < 10; ++i) {
    const Draft d = random_draft(rng, {4, 3, 3}, Kind::Any, 20);
    const Model m = build(d, &rng);
    const double best = best_of_partitions(d);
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
    CHECK_EQ(r.incumbent_trace.front().source, std::string("partition enumeration"));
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
  std::printf("  %d partitions reported by 10 solves, %d solves stopped\n", points, stops);
  CHECK(points > 10 && stops > 0);
}

// An offered solution (SolverParams::offered) that is better by the feasibility tolerance alone, its highest loads a
// little below the loads, does not replace the proven answer (T-1395).
TEST(partition_max_offer_within_the_tolerance) {
  Rng rng(26);
  const milp_test::ScopedEnv env("MILP_PARTITION_MAX", "1");
  int offers = 0;
  for (int i = 0; i < 10; ++i) {
    const Draft d = random_draft(rng, {3, 2, 2}, kKinds[i % 5], 5);
    const Model m = build(d, &rng);
    const double best = best_of_partitions(d);
    SolverParams p = quiet(2, false);
    const SolveResult r = solve(m, p);
    REQUIRE(r.status == Status::Optimal && r.objective == best);
    OfferedSolution offered;
    offered.x = r.x;
    for (Index j = 0; j < m.num_cols(); ++j) {
      if (at(m.col_type, j) == VarType::Continuous && at(offered.x, j) > 0.5) at(offered.x, j) -= 9e-7;
    }
    offered.key = m.objective_value(offered.x);
    if (!(offered.key < best - 5e-7)) continue;  // no load is paid
    CHECK(m.violation(offered.x).max() <= 1e-6);
    p.offered = &offered;
    const PartitionCounts before = partition_max_counts();
    const SolveResult s = solve(m, p);
    CHECK_EQ(since(before).proven, 1);
    CHECK(offered.read);
    CHECK(s.status == Status::Optimal && s.objective == best && s.bound == best);
    CHECK_EQ(m.violation(s.x).max(), 0.0);
    ++offers;
  }
  CHECK(offers > 0);
}

// What the attempt does not handle goes to the ordinary solve before the model is looked at.
TEST(partition_max_leaves_to_the_ordinary_solve) {
  Rng rng(24);
  const milp_test::ScopedEnv env("MILP_PARTITION_MAX", "1");
  const Draft d = random_draft(rng, {3, 2, 2}, Kind::Any, 5);
  std::vector<int> place;
  const Model m = build(d, &rng, &place);
  const double best = best_of_partitions(d);
  const PartitionCounts c0 = partition_max_counts();
  // Starts: a partition's point, a part of one, and no point at all.
  const std::vector<int> bin{0, 1, 2, 0, 1, 2, 0};
  std::vector<double> start(d.cols.size(), 0.0);
  for (int j = 0; j < d.n; ++j) at(start, at(place, d.x(j, at(bin, j)))) = 1.0;
  for (int i = 0; i < d.n; ++i) {
    std::vector<int> load(3, 0);
    for (int j = 0; j < d.n; ++j) at(load, at(bin, j)) += at(at(d.w, i), j);
    at(start, at(place, d.z(i))) = std::max(0, *std::max_element(load.begin(), load.end()) - d.d);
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
    CHECK(s.status == Status::TimeLimit && s.has_solution && s.objective <= price(d, bin) + 1e-9);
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
TEST(partition_max_solves_side_by_side) {
  Rng rng(25);
  const milp_test::ScopedEnv env("MILP_PARTITION_MAX", "1");
  std::vector<Model> m;
  for (const std::vector<int>& sizes : {std::vector<int>{4, 3, 3}, {4, 4, 4}, {3, 3, 3, 3}}) {
    m.push_back(build(random_draft(rng, sizes, Kind::Any, 9), &rng));
  }
  const SolverParams p = quiet();
  std::vector<SolveResult> alone, both(6);
  for (const Model& k : m) alone.push_back(solve(k, p));
  std::vector<std::thread> t;
  for (size_t i = 0; i < 6; ++i) t.emplace_back([&, i] { both[i] = solve(m[i % 3], p); });
  for (std::thread& k : t) k.join();
  for (size_t i = 0; i < 6; ++i) {
    const SolveResult& a = alone[i % 3];
    CHECK(a.status == Status::Optimal && a.status == both[i].status && a.x == both[i].x && a.bound == both[i].bound);
    CHECK_EQ(a.stats.work, both[i].stats.work);
  }
}
