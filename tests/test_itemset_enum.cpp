// MILP_ITEMSET_ENUM (T-0963; solver/itemset_enum.hpp; 2 by default since T-0993): weighted transactions that a few items
// decide, solved by going through the sets of items. The oracle shares nothing with it: every set of the items, one after
// the other, and for each the best value that every transaction may take by its own rows; for models with rows over
// several transactions the ordinary solve with the switch at 0. The first tests look at the search alone (its answers, its
// steps broken on purpose as their control, its caps), the next at what is read from a model, the others at whole solves.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/itemset_enum.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}
template <class T>
void shuffle(Rng& rng, std::vector<T>& v) {
  for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[static_cast<size_t>(draw(rng, 0, static_cast<int>(i) - 1))]);
}
size_t at(int i) { return static_cast<size_t>(i); }

// ---- the search ---------------------------------------------------------------------------------------------------

// Random sets over a few items, some items fixed, weights of both signs; `equal`: many sets of one weight.
ItemsetInstance random_sets(Rng& rng, int items, int sets, bool equal) {
  ItemsetInstance in;
  for (int i = 0; i < items; ++i) {
    in.item.push_back(i);
    in.fixed.push_back(static_cast<int8_t>(draw(rng, 0, 9) == 0 ? draw(rng, 0, 1) : -1));
  }
  std::map<std::vector<Index>, int> known;
  for (int s = 0; s < sets; ++s) {
    std::vector<Index> set;
    const int one_in = draw(rng, 2, 5);
    for (int i = 0; i < items; ++i) {
      if (draw(rng, 1, one_in) == 1) set.push_back(i);
    }
    if (set.empty() || !known.emplace(set, s).second) continue;
    in.set_item.insert(in.set_item.end(), set.begin(), set.end());
    in.set_start.push_back(static_cast<Index>(in.set_item.size()));
    in.set_weight.push_back(equal ? 2 * draw(rng, 0, 1) - 1 : draw(rng, -20, 20));
  }
  in.constant = draw(rng, -5, 5);
  return in;
}

// The values of all different families of missed sets (those with a weight), the best first.
std::vector<int64_t> every_family(const ItemsetInstance& in) {
  const int n = static_cast<int>(in.item.size());
  std::map<std::vector<char>, int64_t> value;
  for (unsigned mask = 0; mask < 1u << n; ++mask) {
    bool allowed = true;
    for (int i = 0; i < n; ++i) allowed &= in.fixed[at(i)] < 0 || in.fixed[at(i)] == static_cast<int8_t>(mask >> i & 1);
    if (!allowed) continue;
    std::vector<char> family;
    int64_t v = in.constant;
    for (Index s = 0; s < in.sets(); ++s) {
      bool missed = in.set_weight[at(s)] != 0;
      for (Index k = in.set_start[at(s)]; k < in.set_start[at(s) + 1]; ++k) missed &= !(mask >> in.set_item[at(k)] & 1);
      family.push_back(missed);
      if (missed) v += in.set_weight[at(s)];
    }
    value[family] = v;
  }
  std::vector<int64_t> all;
  for (const auto& [family, v] : value) all.push_back(v);
  std::sort(all.rbegin(), all.rend());
  return all;
}

// The result is made of sets of items that the instance allows, each with its value, the best first.
bool consistent(const ItemsetInstance& in, const ItemsetResult& r) {
  for (size_t k = 0; k < r.best.size(); ++k) {
    const ItemsetState& s = r.best[k];
    if (s.chosen.size() != in.item.size() || in.total(s.chosen) != s.value) return false;
    for (size_t i = 0; i < s.chosen.size(); ++i) {
      if (in.fixed[i] >= 0 && s.chosen[i] != in.fixed[i]) return false;
    }
    if (k > 0 && r.best[k - 1].value < s.value) return false;
  }
  return true;
}

}  // namespace

TEST(itemset_search_against_every_set) {
  Rng rng(1);
  const int count = milp_test::sanitized_count(400, 40);
  for (int i = 0; i < count; ++i) {
    // Up to 200 sets: bit sets of several words, with and without words of one weight.
    const ItemsetInstance in = random_sets(rng, draw(rng, 1, 9), draw(rng, 0, i % 3 ? 40 : 200), i % 2 == 0);
    const std::vector<int64_t> all = every_family(in);
    for (const int keep : {1, 3, kItemsetCovers}) {
      ItemsetOptions o;
      o.keep = keep;
      const ItemsetResult r = itemset_search(in, o);
      CHECK(r.end == ItemsetEnd::Complete && consistent(in, r));
      REQUIRE(r.best.size() == std::min(all.size(), at(keep)));
      for (size_t k = 0; k < r.best.size(); ++k) CHECK_EQ(r.best[k].value, all[k]);
    }
  }
}

// The controls: with a step broken the same comparison must fail somewhere, and only then.
TEST(itemset_search_broken_steps_are_seen) {
  for (const int broken : {0, 1, 4}) {
    Rng rng(2);
    int wrong = 0;
    for (int i = 0; i < 100; ++i) {
      const ItemsetInstance in = random_sets(rng, 8, 40, false);
      ItemsetOptions o;
      o.broken = broken;
      if (broken == 4) o.work = 5;
      const ItemsetResult r = itemset_search(in, o);
      wrong += r.end == ItemsetEnd::Complete && r.best[0].value != every_family(in)[0];
    }
    std::printf("  step %d broken: %d of 100 wrong\n", broken, wrong);
    CHECK_EQ(wrong > 0, broken != 0);
  }
}

TEST(itemset_search_caps_and_stops) {
  Rng rng(3);
  int capped = 0;
  for (int i = 0; i < 20; ++i) {
    const ItemsetInstance in = random_sets(rng, 8, 60, i % 2 == 0);
    const int64_t best = every_family(in)[0];
    const long long before = work::now();
    const ItemsetResult whole = itemset_search(in, {});
    CHECK_EQ(work::now() - before, whole.work);
    CHECK(whole.states >= 1 && whole.priced >= whole.states - 1);
    // Every cap: a state of the model's, and the end is only called complete when the best one is there.
    for (long long w = 1; w <= whole.work + 1; w += std::max(1LL, whole.work / 50)) {
      ItemsetOptions o;
      o.work = w;
      const ItemsetResult r = itemset_search(in, o);
      REQUIRE(!r.best.empty());
      CHECK(consistent(in, r) && r.best[0].value <= best);
      if (r.end == ItemsetEnd::Complete) CHECK_EQ(r.best[0].value, best);
      CHECK(r.end != ItemsetEnd::Stopped);
      capped += r.end == ItemsetEnd::Capped;
    }
    ItemsetOptions o;
    o.stop = [] { return true; };
    CHECK(itemset_search(in, o).end == ItemsetEnd::Stopped);
  }
  CHECK(capped > 50);
  // A long search: asked again and again, it ends at the ask that says so.
  const ItemsetInstance in = random_sets(rng, 40, 6000, false);
  for (const int last : {2, 3, 5}) {
    int asks = 0;
    ItemsetOptions o;
    o.stop = [&] { return ++asks == last; };
    const ItemsetResult r = itemset_search(in, o);
    CHECK(r.end == ItemsetEnd::Stopped && asks == last);
    CHECK(r.work >= (last - 1) * ItemsetOptions::kPoll && r.work <= 2 * last * ItemsetOptions::kPoll);
  }
}

// ---- models -------------------------------------------------------------------------------------------------------

namespace {

struct Trans {
  std::vector<int> items;
  double w = 1.0;  // of the maximization
  bool forward = true, reverse = true;
  int fixed = -1;
};
struct Draft {
  int items = 0;
  std::vector<Trans> t;
  std::vector<int> fixed;  // per item, -1: free
  int least = 0, most = 1 << 20;  // items chosen (a row where it says something)
  // How it is written: the costs on the transactions or on a z of an equation, the sense, forward rows split or not.
  bool on_z = true, maximize = true, integer_z = false;
  double a = -1.0, offset = 0.0, side = 0.0;  // z's entry, the objective's constant, the equation's side
  bool item_cost = false;
};

// 100 to 112 transactions over a few items. style: weights of 1 and 2, eighths, or tenths.
Draft draft(Rng& rng, int items, int style = 0) {
  Draft d;
  d.items = items;
  d.fixed.assign(at(items), -1);
  const int n = draw(rng, 100, 112), one_in = draw(rng, 2, 4);
  for (int k = 0; k < n; ++k) {
    Trans t;
    for (int i = 0; i < items; ++i) {
      if (draw(rng, 1, one_in) == 1) t.items.push_back(i);
    }
    if (t.items.empty()) t.items.push_back(draw(rng, 0, items - 1));
    t.w = style == 0 ? draw(rng, 1, 2) : style == 1 ? draw(rng, 1, 20) / 8.0 : draw(rng, 1, 30) / 10.0;
    if (draw(rng, 0, 1)) t.w = -t.w;
    d.t.push_back(t);
  }
  d.on_z = draw(rng, 0, 2) > 0;
  d.maximize = draw(rng, 0, 1) == 1;
  d.a = std::vector<double>{-1.0, 1.0, 2.0, -0.5}[at(draw(rng, 0, 3))];
  d.integer_z = d.on_z && style == 0 && std::abs(d.a) == 1.0 && draw(rng, 0, 1) == 1;
  d.offset = draw(rng, -3, 3);
  d.side = draw(rng, -2, 2);
  return d;
}

// The model, columns and rows in a random order. Items are the columns named i<number>, transactions t<number>.
Model build(const Draft& d, Rng& rng) {
  struct Row {
    double lb, ub;
    std::vector<std::pair<int, double>> a;  // column (items, transactions, z), value
  };
  const int n = d.items, m = static_cast<int>(d.t.size()), z = n + m;
  std::vector<Row> rows;
  auto add = [&](double lb, double ub, std::vector<std::pair<int, double>> a) {
    if (draw(rng, 0, 2) == 0) {  // times -2
      std::swap(lb, ub);
      lb *= -2.0, ub *= -2.0;
      for (auto& e : a) e.second *= -2.0;
    }
    rows.push_back({lb, ub, std::move(a)});
  };
  for (int k = 0; k < m; ++k) {
    const Trans& t = d.t[at(k)];
    const double size = static_cast<double>(t.items.size());
    std::vector<std::pair<int, double>> f{{n + k, size}}, r{{n + k, 1.0}};
    for (const int i : t.items) f.push_back({i, 1.0}), r.push_back({i, 1.0});
    if (t.forward && draw(rng, 0, 3) == 0) {
      for (const int i : t.items) add(-kInf, 1.0, {{n + k, 1.0}, {i, 1.0}});
    } else if (t.forward) {
      add(-kInf, size, f);
    }
    if (t.reverse) add(1.0, kInf, r);
  }
  if (d.least > 0 || d.most < n) {
    std::vector<std::pair<int, double>> a;
    for (int i = 0; i < n; ++i) a.push_back({i, 1.0});
    add(d.least, d.most, a);
  }
  const double sense = d.maximize ? 1.0 : -1.0;
  if (d.on_z) {  // sense z = -(sum entry T - side) / a, so entry = -sense w a
    std::vector<std::pair<int, double>> a{{z, d.a}};
    for (int k = 0; k < m; ++k) a.push_back({n + k, -sense * d.t[at(k)].w * d.a});
    rows.push_back({d.side, d.side, a});
  }
  std::vector<int> cols(at(n + m + (d.on_z ? 1 : 0))), place(cols.size());
  for (size_t j = 0; j < cols.size(); ++j) cols[j] = static_cast<int>(j);
  shuffle(rng, cols);
  shuffle(rng, rows);
  ModelBuilder b;
  for (const int j : cols) {
    double lb = 0.0, ub = 1.0, cost = 0.0;
    int fixed = -1;
    std::string name = j < n ? "i" + std::to_string(j) : j < z ? "t" + std::to_string(j - n) : "z";
    if (j < n) fixed = d.fixed[at(j)];
    else if (j < z) fixed = d.t[at(j - n)].fixed;
    if (fixed >= 0) lb = ub = fixed;
    if (j == z) lb = d.integer_z ? -5000.0 : -kInf, ub = d.integer_z ? 5000.0 : kInf, cost = 1.0;
    if (!d.on_z && j >= n) cost = sense * d.t[at(j - n)].w;
    if (j == 0 && d.item_cost) cost = 1.0;
    const VarType type = j != z ? VarType::Binary : d.integer_z ? VarType::Integer : VarType::Continuous;
    place[at(j)] = static_cast<int>(b.add_col(name, cost, lb, ub, type));
  }
  for (size_t i = 0; i < rows.size(); ++i) {
    shuffle(rng, rows[i].a);
    const Index r = b.add_row("r" + std::to_string(i), rows[i].lb, rows[i].ub);
    for (const auto& [j, v] : rows[i].a) b.add_coef(r, place[at(j)], v);
  }
  Model model = b.build();
  model.sense = d.maximize ? ObjSense::Maximize : ObjSense::Minimize;
  model.obj_offset = d.offset;
  return model;
}

// The maximization's value for one set of items: each transaction the best that its rows and bounds allow; -kInf where
// one allows nothing or the number of items is wrong. relaxed: the number is not asked for.
double value_of(const Draft& d, unsigned mask, bool relaxed = false) {
  int number = 0;
  for (int i = 0; i < d.items; ++i) {
    const int on = mask >> i & 1;
    if (d.fixed[at(i)] >= 0 && d.fixed[at(i)] != on) return -kInf;
    number += on;
  }
  if (!relaxed && (number < d.least || number > d.most)) return -kInf;
  double v = 0.0;
  for (const Trans& t : d.t) {
    bool hit = false;
    for (const int i : t.items) hit |= (mask >> i & 1) != 0;
    double best = -kInf;
    for (const int one : {0, 1}) {
      if (t.fixed >= 0 && t.fixed != one) continue;
      if (one && hit && t.forward) continue;
      if (!one && !hit && t.reverse) continue;
      best = std::max(best, one * t.w);
    }
    if (best == -kInf) return -kInf;
    v += best;
  }
  return v;
}

double constant_of(const Draft& d) {  // what the objective adds to sense * the maximization's value
  return d.offset + (d.on_z ? d.side / d.a : 0.0);
}
// The best objective of the model; +-kInf (the worst of the sense) without a point.
double best_of(const Draft& d) {
  double best = -kInf;
  for (unsigned mask = 0; mask < 1u << d.items; ++mask) best = std::max(best, value_of(d, mask));
  if (best == -kInf) return d.maximize ? -kInf : kInf;
  return (d.maximize ? best : -best) + constant_of(d);
}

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
  const double s = m.sense == ObjSense::Maximize ? 1.0 : -1.0, size = 1e-6 * (1.0 + std::abs(best));
  if (r.status == Status::Infeasible) return !is_finite(best) && !r.has_solution;
  if (!is_finite(best)) return !r.has_solution && r.status != Status::Optimal;
  if (r.has_solution && (m.violation(r.x).max() > 1e-6 || s * (r.objective - best) > size)) return false;
  if (is_finite(r.bound) && s * (best - r.bound) > size) return false;
  if (r.status != Status::Optimal) return true;
  return r.has_solution &&
         s * (best - r.objective) <= std::max(p.mip_abs_gap, p.mip_rel_gap * std::abs(best)) + size;
}

ItemsetCounts since(const ItemsetCounts& c) {
  const ItemsetCounts n = itemset_enum_counts();
  return {n.looked - c.looked,     n.recognized - c.recognized, n.proven - c.proven,
          n.passed - c.passed,     n.no_point - c.no_point,     n.stopped - c.stopped,
          n.capped - c.capped,     n.raised - c.raised,         n.completions - c.completions};
}

bool read(const Model& m, ItemsetInstance* in, std::string* why = nullptr, long long budget = 1LL << 40) {
  const char* reason = nullptr;
  long long looked = 0, scratch = 0;
  const bool ok = itemset_enum_read(m, in, &reason, &looked, &scratch, budget);
  if (why) *why = reason;
  CHECK(looked >= 0 && looked <= 20LL * (m.num_rows() + m.num_cols() + m.A.nnz()));
  CHECK(!ok || scratch >= in->bytes());
  return ok;
}

// The draft's items that an instance chose.
unsigned mask_of(const Model& m, const ItemsetInstance& in, const std::vector<char>& chosen) {
  unsigned mask = 0;
  for (size_t i = 0; i < chosen.size(); ++i) {
    if (chosen[i]) mask |= 1u << std::stoi(m.col_names[at(in.item[i])].substr(1));
  }
  return mask;
}

}  // namespace

// What is read says of every set of items that the model allows exactly the model's best value for it (and never less),
// also where items or transactions are fixed and where a transaction lacks one direction. The rows left out, which make
// it more, are the business of the tests of whole solves.
TEST(itemset_reads_the_transactions) {
  Rng rng(4);
  const int count = milp_test::sanitized_count(150, 12);
  int sets = 0;
  for (int i = 0; i < count; ++i) {
    Draft d = draft(rng, draw(rng, 3, 7), i % 3);
    const int kind = i % 5;
    if (kind == 1) d.fixed[at(draw(rng, 0, d.items - 1))] = 0;
    if (kind == 2) d.fixed[at(draw(rng, 0, d.items - 1))] = 1;
    if (kind == 3) d.t[at(draw(rng, 0, 99))].fixed = draw(rng, 0, 1);
    if (kind == 4) {
      for (int k = draw(rng, 1, 10); k > 0; --k) {
        Trans& t = d.t[at(draw(rng, 0, 99))];
        (draw(rng, 0, 1) ? t.forward : t.reverse) = false;
      }
    }
    const Model m = build(d, rng);
    ItemsetInstance in;
    REQUIRE(read(m, &in));
    CHECK_EQ(in.transaction.size(), d.t.size());
    CHECK_EQ(in.left_cols, 0);
    CHECK_EQ(in.objective_col >= 0, d.on_z);
    const double sense = d.maximize ? 1.0 : -1.0;
    for (unsigned mask = 0; mask < 1u << d.items; ++mask) {
      const double v = value_of(d, mask);
      if (v == -kInf) continue;
      std::vector<char> chosen;
      for (const Index j : in.item) chosen.push_back(static_cast<char>(mask >> std::stoi(m.col_names[at(j)].substr(1)) & 1));
      const double f = v + sense * constant_of(d), u = in.value(in.total(chosen));
      CHECK(u >= f - 1e-12 * (1.0 + std::abs(f)));  // the oracle's own sum of tenths is rounded
      if (i % 3 < 2) CHECK_EQ(u, f);                // short binary fractions: exact
      CHECK_NEAR(u, f, 1e-9);
      ++sets;
    }
  }
  std::printf("  %d sets of items\n", sets);
  CHECK(sets > 10 * count);
}

// A bound carried in doubles is never below the exact one: costs of 0.1, whose sum no double holds.
TEST(itemset_weights_round_up) {
  Rng rng(5);
  for (int i = 0; i < 20; ++i) {
    Draft d = draft(rng, 4, 2);
    d.on_z = i % 2 == 0;
    d.a = 3.0;  // w = entry / 3: rounded in the model, and a quotient that is not exact
    for (Trans& t : d.t) t.w = std::abs(t.w);
    const Model m = build(d, rng);
    ItemsetInstance in;
    REQUIRE(read(m, &in));
    // What the total is above the sum of the weights exactly as the model has them, both times 3 for a quotient. Without
    // any rounding: the total goes in as two halves, which doubles hold. (MSVC, which builds this too, has no __int128.)
    const std::vector<char> none(in.item.size(), 0);
    const int64_t u = in.total(none), half = int64_t{1} << 32;
    const double times = d.on_z ? 3.0 : 1.0;
    milp_test::ExactSum above;
    above.add(std::ldexp(static_cast<double>(u / half), in.unit + 32), times);
    above.add(std::ldexp(static_cast<double>(u % half), in.unit), times);
    double sum = 0.0;
    for (const auto& t : in.transaction) {
      above.add(-std::abs(t.entry));
      sum += std::abs(t.entry);
    }
    CHECK(above.sign() >= 0);
    CHECK(above.value() <= 1e-12 * sum);
  }
}

TEST(itemset_ninety_percent) {
  Rng rng(6);
  for (const int count : {100, 110, 117}) {
    for (const bool forward : {true, false}) {
      Draft d = draft(rng, 5);
      while (static_cast<int>(d.t.size()) > count) d.t.pop_back();
      while (static_cast<int>(d.t.size()) < count) d.t.push_back(d.t[at(draw(rng, 0, 50))]);
      const int most = count / 10;  // may be unpaired
      for (int k = 0; k <= most; ++k) (forward ? d.t[at(k)].forward : d.t[at(k)].reverse) = false;
      ItemsetInstance in;
      std::string why;
      CHECK(!read(build(d, rng), &in, &why));
      CHECK_EQ(why.find("too few transactions with a row pair"), size_t{0});
      (forward ? d.t[0].forward : d.t[0].reverse) = true;
      REQUIRE(read(build(d, rng), &in));
      CHECK_EQ(in.paired, count - most);
    }
  }
}

TEST(itemset_reads_nothing_else) {
  Rng rng(7);
  auto refuses = [&](const Model& m, const char* why, int line) {
    ItemsetInstance in;
    std::string reason;
    const bool ok = read(m, &in, &reason);
    if (ok || reason.find(why) == std::string::npos) {
      std::printf("  line %d: %s\n", line, ok ? "read" : reason.c_str());
      CHECK(false);
    }
  };
  auto base = [&](bool on_z) {
    Draft d = draft(rng, 5);
    d.on_z = on_z;
    d.integer_z = false;
    return d;
  };
  auto column = [](const Model& m, const std::string& name) {
    return static_cast<size_t>(std::find(m.col_names.begin(), m.col_names.end(), name) - m.col_names.begin());
  };
  for (const bool on_z : {true, false}) {
    ItemsetInstance in;
    Draft d = base(on_z);
    REQUIRE(read(build(d, rng), &in));
    d.t.resize(99);  // too few
    refuses(build(d, rng), on_z ? "no equation of it with 100" : "fewer than 100", __LINE__);
    d = base(on_z);
    Model m = build(d, rng);
    m.add_q(0, 0, 1.0);
    refuses(m, "not a linear model", __LINE__);
    m = build(d, rng);
    m.objectives.emplace_back();
    refuses(m, "not a linear model", __LINE__);
    // A transaction that may be 2, or need not be whole.
    m = build(d, rng);
    m.col_type[column(m, "t3")] = VarType::Integer;
    m.col_ub[column(m, "t3")] = 2.0;
    refuses(m, on_z ? "no equation of it with 100" : "not all of them binary", __LINE__);
    m = build(d, rng);
    m.col_type[column(m, "t3")] = VarType::Continuous;
    refuses(m, on_z ? "no equation of it with 100" : "not all of them binary", __LINE__);
    // Items that need not be whole say nothing about the transactions.
    m = build(d, rng);
    for (int i = 0; i < d.items; ++i) m.col_type[column(m, "i" + std::to_string(i))] = VarType::Continuous;
    refuses(m, on_z ? "no" : "no binaries beside", __LINE__);
    // A weight that no sum of 64 bits should carry.
    m = build(d, rng);
    for (double& c : m.obj) c *= 1e18;
    refuses(m, "a weight that is too large", __LINE__);
    // Too many items for the transactions: one of its own for every fourth.
    d = base(on_z);
    d.items = 30;
    d.fixed.assign(30, -1);
    for (size_t k = 0; k < d.t.size(); ++k) d.t[k].items = {static_cast<int>(k % 30)};
    refuses(build(d, rng), "too many items", __LINE__);
    // Forward rows that break only by a miss a solver tolerates.
    d = base(on_z);
    m = build(d, rng);
    for (Index r = 0; r < m.num_rows(); ++r) {
      if (m.row_lb[at(r)] == -kInf && m.row_ub[at(r)] > 0.0) m.row_ub[at(r)] += 0.9999995 * (m.row_ub[at(r)] > 0.0);
    }
    refuses(m, "too few transactions", __LINE__);
    // A transaction that must be 1 beside an item that must be chosen.
    d = base(on_z);
    d.t[0].fixed = 1;
    d.fixed[at(d.t[0].items[0])] = 1;
    refuses(build(d, rng), "fixed at 1", __LINE__);
    // Memory: every stage of the reading may be the one that has too little.
    std::string reason;
    m = build(base(on_z), rng);
    CHECK(!read(m, &in, &reason, 100) && reason == kItemsetMemory);
    CHECK(!read(m, &in, &reason, 10000) && reason == kItemsetMemory);
  }
  // The objective's row an inequality, and two columns with a cost.
  Draft d = base(true);
  Model m = build(d, rng);
  for (Index r = 0; r < m.num_rows(); ++r) {
    if (m.row_lb[at(r)] == m.row_ub[at(r)]) m.row_ub[at(r)] += 1.0;
  }
  refuses(m, "no equation of it", __LINE__);
  m = build(d, rng);
  m.obj[column(m, "t0")] = 1.0;
  refuses(m, "costs on more than one column", __LINE__);
  // A cost on an item that a tenth of the transactions or more have: it is a transaction then, and their rows are lost.
  for (const bool on_z : {true, false}) {
    d = base(on_z);
    for (size_t k = 0; k < 30; ++k) d.t[k].items = {0, 1};
    if (on_z) {
      m = build(d, rng);
      const Index z = static_cast<Index>(column(m, "z")), r = m.A.index[at(m.A.begin(z))];
      const Index i0 = static_cast<Index>(column(m, "i0"));
      std::vector<Index> col, row;
      std::vector<double> val;
      for (Index j = 0; j < m.num_cols(); ++j) {
        for (Index k = m.A.begin(j); k < m.A.end(j); ++k) {
          col.push_back(j), row.push_back(m.A.index[at(k)]), val.push_back(m.A.value[at(k)]);
        }
      }
      col.push_back(i0), row.push_back(r), val.push_back(1.0);
      m.A = SparseMatrix::from_triplets(m.num_cols(), m.num_rows(), col, row, val);
    } else {
      d.item_cost = true;
      m = build(d, rng);
    }
    refuses(m, "transactions", __LINE__);
  }
}

// ---- whole solves -------------------------------------------------------------------------------------------------

TEST(itemset_solves_against_the_optimum) {
  Rng rng(8);
  const int count = 48;  // sanitizer builds too: the first model without a point is number 12, and it is cheap
  int proven = 0, infeasible = 0, raised = 0, passed = 0;
  for (int i = 0; i < count; ++i) {
    Draft d = draft(rng, draw(rng, 3, 6), i % 3);
    const int kind = i % 6;
    if (kind == 1) d.fixed[at(draw(rng, 0, d.items - 1))] = draw(rng, 0, 1);
    if (kind == 2) d.least = d.most = draw(rng, 1, d.items - 1);
    if (kind == 3) {
      for (int k = 0; k < 5; ++k) d.t[at(draw(rng, 0, 99))].reverse = false;
      d.most = draw(rng, 1, d.items);
    }
    if (kind == 4) {
      for (int k = 0; k < 5; ++k) d.t[at(draw(rng, 0, 99))].forward = false;
    }
    if (kind == 5) {  // at most one item, all but one fixed at 1: no point
      d.most = 1;
      for (int j = 1; j < d.items; ++j) d.fixed[at(j)] = 1;
      if (i % 12 == 5) d.least = d.items - 1, d.most = d.items;  // or there are some after all
    }
    const Model m = build(d, rng);
    const double best = best_of(d);
    const SolverParams p = quiet(1 + i % 3, i % 2 == 0);
    ItemsetCounts was = itemset_enum_counts();
    SolveResult r = [&] {
      const milp_test::ScopedEnv env("MILP_ITEMSET_ENUM", "0");
      return solve(m, p);
    }();
    CHECK(holds(m, r, best, p) && r.status == (is_finite(best) ? Status::Optimal : Status::Infeasible));
    CHECK_EQ(since(was).looked, 0);  // off: not even a look
    for (const char* mode : {"1", static_cast<const char*>(nullptr)}) {  // not set: 2
      const milp_test::ScopedEnv env("MILP_ITEMSET_ENUM", mode);
      was = itemset_enum_counts();
      r = solve(m, p);
      const ItemsetCounts n = since(was);
      CHECK(n.looked == 1 && n.recognized == 1 && n.capped == 0);
      CHECK(holds(m, r, best, p) && r.status == (is_finite(best) ? Status::Optimal : Status::Infeasible));
      CHECK_EQ(n.proven + n.passed + n.no_point, 1);
      if (mode) {
        CHECK(n.proven == 0 && n.raised == 0);
        passed += static_cast<int>(n.passed);
        continue;
      }
      if (!is_finite(best)) CHECK_EQ(n.proven, 0);
      infeasible += !is_finite(best);
      raised += static_cast<int>(n.raised);
      if (kind == 0 || kind == 1) CHECK_EQ(n.proven, 1);
      if (!n.proven) continue;
      ++proven;
      CHECK_NEAR(r.objective, best, 1e-9 * (1.0 + std::abs(best)));
      CHECK_NEAR(r.bound, best, 1e-8 * (1.0 + std::abs(best)));
      CHECK(!r.gap_open && r.stats.nodes == 0 && r.stats.lp_iterations == 0 && r.stats.work > 0);
      CHECK(m.violation(r.x).max() <= 1e-9);
    }
  }
  std::printf("  %d models, %d proven, %d without a point, %d bounds passed on; mode 1: %d points passed on\n", count, proven,
              infeasible, raised, passed);
  CHECK(proven >= count / 3 && infeasible > 0 && raised > 0 && passed >= count / 3);
}

// The control of the whole solves: a step of the proof broken on purpose must give answers that the oracle calls wrong,
// and whole, the same models are answered right.
TEST(itemset_broken_proofs_give_wrong_answers) {
  const milp_test::ScopedEnv env("MILP_ITEMSET_ENUM", "2");
  for (const int broken : {1, 2, 3, 4}) {
    for (const bool control : {true, false}) {
      const milp_test::ScopedEnv how("MILP_DEBUG_ITEMSET_ENUM", control ? std::to_string(broken).c_str() : "0");
      milp_test::ScopedEnv cap;
      if (broken == 4) cap.set("MILP_DEBUG_ITEMSET_ENUM_WORK", "20");
      Rng rng(9);
      int wrong = 0;
      const int count = milp_test::sanitized_count(30, 10);
      for (int i = 0; i < count; ++i) {
        Draft d = draft(rng, 6, i % 2);
        if (broken == 2) d.least = d.most = 2;
        if (broken == 3) {
          for (int k = 0; k < 10; ++k) (d.t[at(k)].w > 0.0 ? d.t[at(k)].forward : d.t[at(k)].reverse) = false;
        }
        const Model m = build(d, rng);
        SolverParams p = quiet();
        p.mip_rel_gap = 0.0;
        wrong += !holds(m, solve(m, p), best_of(d), p);
      }
      std::printf("  proof step %d %s: %d of %d wrong\n", broken, control ? "left out" : "whole", wrong, count);
      CHECK_EQ(wrong > 0, control);
    }
  }
}

// Two transactions that exclude each other, both in the best cover: the bound stays right, the point is another one.
TEST(itemset_rows_beside_the_transactions) {
  Rng rng(10);
  const int count = milp_test::sanitized_count(24, 8);
  int raised_z = 0, raised_row = 0, passed = 0, tried = 0;
  for (int i = 0; i < count; ++i) {
    Draft d = draft(rng, 5, i % 2);
    d.on_z = i % 3 != 0;
    d.integer_z = d.integer_z && d.on_z;
    Model m = build(d, rng);
    ItemsetInstance in;
    REQUIRE(read(m, &in));
    const unsigned mask = mask_of(m, in, itemset_search(in, {}).best[0].chosen);
    std::vector<Index> one;  // columns at 1 in the best cover
    for (size_t k = 0; k < d.t.size(); ++k) {
      bool hit = false;
      for (const int j : d.t[k].items) hit |= (mask >> j & 1) != 0;
      const std::string name = "t" + std::to_string(k);
      if (!hit) one.push_back(static_cast<Index>(std::find(m.col_names.begin(), m.col_names.end(), name) - m.col_names.begin()));
    }
    if (one.size() < 2) continue;
    ModelBuilder b;  // the same model with the row T_a + T_b <= 1
    for (Index j = 0; j < m.num_cols(); ++j) {
      b.add_col(m.col_names[at(j)], m.obj[at(j)], m.col_lb[at(j)], m.col_ub[at(j)], m.col_type[at(j)]);
    }
    for (Index r = 0; r < m.num_rows(); ++r) b.add_row(m.row_names[at(r)], m.row_lb[at(r)], m.row_ub[at(r)]);
    const Index extra = b.add_row("extra", -kInf, 1.0);
    for (Index j = 0; j < m.num_cols(); ++j) {
      for (Index k = m.A.begin(j); k < m.A.end(j); ++k) b.add_coef(m.A.index[at(k)], j, m.A.value[at(k)]);
    }
    b.add_coef(extra, one[0], 1.0);
    b.add_coef(extra, one[1], 1.0);
    Model q = b.build();
    q.sense = m.sense, q.obj_offset = m.obj_offset;
    const SolverParams p = quiet(1 + i % 2, i % 4 < 2);
    const SolveResult off = [&] {
      const milp_test::ScopedEnv env("MILP_ITEMSET_ENUM", "0");
      return solve(q, p);
    }();
    REQUIRE(off.status == Status::Optimal);
    const milp_test::ScopedEnv env("MILP_ITEMSET_ENUM", "2");
    const ItemsetCounts was = itemset_enum_counts();
    const SolveResult r = solve(q, p);
    const ItemsetCounts n = since(was);
    CHECK(n.recognized == 1 && n.completions >= 2);
    CHECK(r.status == Status::Optimal && holds(q, r, off.objective, p));
    ++tried;
    passed += static_cast<int>(n.passed);
    (d.on_z ? raised_z : raised_row) += static_cast<int>(n.raised);
    CHECK_EQ(r.x.size(), at(q.num_cols()));
  }
  std::printf("  %d models, %d with a point passed on, bounds passed on: %d on z, %d as a row\n", tried, passed, raised_z,
              raised_row);
  CHECK(passed > 0 && raised_z > 0 && raised_row > 0);
}

// Past the cap nothing is proven: the best set so far is completed, the ordinary solve answers.
TEST(itemset_cap_goes_on) {
  Rng rng(11);
  const milp_test::ScopedEnv env("MILP_ITEMSET_ENUM", "2");
  int capped = 0, passed = 0;
  for (int i = 0; i < 6; ++i) {
    const Draft d = draft(rng, 6, i % 3);
    const Model m = build(d, rng);
    ItemsetInstance in;
    REQUIRE(read(m, &in));
    const long long whole = itemset_search(in, {}).work;
    for (const long long cap : {1LL, whole / 2, whole + 1}) {
      const milp_test::ScopedEnv work("MILP_DEBUG_ITEMSET_ENUM_WORK", std::to_string(std::max(1LL, cap)).c_str());
      const ItemsetCounts was = itemset_enum_counts();
      const SolverParams p = quiet(1 + i % 2, i % 4 < 2);
      const SolveResult r = solve(m, p);
      const ItemsetCounts n = since(was);
      CHECK(r.status == Status::Optimal && holds(m, r, best_of(d), p));
      CHECK_EQ(n.capped + n.proven, 1);
      if (n.capped) CHECK_EQ(n.raised, 0);
      if (cap > whole) CHECK_EQ(n.proven, 1);
      capped += static_cast<int>(n.capped);
      passed += static_cast<int>(n.capped && n.passed);
    }
  }
  std::printf("  %d solves past a cap, %d with a point passed on\n", capped, passed);
  CHECK(capped >= 6 && passed > 0);
}

TEST(itemset_limits_of_the_solve) {
  Rng rng(12);
  const milp_test::ScopedEnv env("MILP_ITEMSET_ENUM", "2");
  for (const bool maximize : {true, false}) {
    Draft d = draft(rng, 6);
    d.maximize = maximize;
    const Model m = build(d, rng);
    const double best = best_of(d), none = maximize ? kInf : -kInf;
    SolverParams p = quiet();
    const SolveResult whole = solve(m, p);
    CHECK(whole.status == Status::Optimal && whole.objective == best && whole.bound == best);
    p.time_limit = 0.0;
    SolveResult r = solve(m, p);
    CHECK(r.status == Status::TimeLimit && r.bound == none && !r.has_solution);
    std::atomic<bool> flag{true};
    p = quiet();
    p.interrupt = &flag;
    r = solve(m, p);
    CHECK(r.status == Status::Interrupted && r.bound == none && !r.has_solution);
    for (int k = 0; k <= 10; ++k) {  // the work limit, anywhere: the same limit, the same end
      p = quiet();
      p.work_limit = static_cast<double>(whole.stats.work) * k / 10.0;
      r = solve(m, p);
      const SolveResult again = solve(m, p);
      CHECK(r.status == Status::IterationLimit || r.status == Status::Optimal);
      CHECK(holds(m, r, best, p));
      CHECK(again.status == r.status && again.x == r.x && again.stats.work == r.stats.work && again.bound == r.bound);
      if (k == 0) CHECK(r.status == Status::IterationLimit);
    }
    // Without deterministic mode the work limit is none, as documented.
    p = quiet(1, false);
    p.work_limit = 0.0;
    CHECK(solve(m, p).status == Status::Optimal);
    // A memory limit too low for the reading: not tried, the ordinary solve has its say.
    p = quiet();
    p.mem_limit_mb = 0;
    const ItemsetCounts was = itemset_enum_counts();
    r = solve(m, p);
    CHECK(holds(m, r, best, p));
    CHECK(since(was).looked == 1 && since(was).recognized == 0);
  }
}

// The callback and the trace see the point once; a callback that asks to stop on it still has the proof's answer.
TEST(itemset_callback_and_trace) {
  Rng rng(13);
  const milp_test::ScopedEnv env("MILP_ITEMSET_ENUM", "2");
  for (int i = 0; i < 4; ++i) {
    const Draft d = draft(rng, 5);
    const double best = best_of(d);
    const Model m = build(d, rng);
    SolverParams p = quiet();
    p.trace_incumbents = true;
    int calls = 0;
    std::vector<double> x;
    p.on_incumbent = [&](const std::vector<double>& point, double objective, double) {
      CHECK(objective == best && m.violation(point).max() <= 1e-9);
      x = point;
      ++calls;
      return i % 2 == 1;
    };
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::Optimal && r.objective == best && r.bound == best && x == r.x && calls == 1);
    REQUIRE(!r.incumbent_trace.empty());
    CHECK_EQ(r.incumbent_trace.front().source, std::string("itemset enumeration"));
  }
}

// What the attempt does not handle goes to the ordinary solve before the model is looked at.
TEST(itemset_leaves_to_the_ordinary_solve) {
  Rng rng(14);
  Draft d = draft(rng, 5);
  d.on_z = true;
  const Model m = build(d, rng);
  const double best = best_of(d);
  std::vector<double> start;
  {
    const milp_test::ScopedEnv env("MILP_ITEMSET_ENUM", "2");
    start = solve(m, quiet()).x;
  }
  const milp_test::ScopedEnv env("MILP_ITEMSET_ENUM", "2");
  const ItemsetCounts c0 = itemset_enum_counts();
  SolverParams p = quiet();
  CHECK(holds(m, solve(m, p, start), best, p));
  p.duals = 2;
  const SolveResult q = solve(m, p);
  CHECK(q.status == Status::Optimal && holds(m, q, best, p));
  p = quiet();
  p.node_limit = 0;
  CHECK(holds(m, solve(m, p), best, p));
  {
    const milp_test::ScopedEnv cutoff("MILP_CUTOFF", d.maximize ? "-1e9" : "1e9");  // one that every point beats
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
  CHECK_EQ(since(c0).looked, 0);
}

// Solves side by side give what they give alone.
TEST(itemset_solves_side_by_side) {
  Rng rng(15);
  const milp_test::ScopedEnv env("MILP_ITEMSET_ENUM", "2");
  std::vector<Model> m;
  for (int k = 0; k < 3; ++k) m.push_back(build(draft(rng, 6, k), rng));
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
