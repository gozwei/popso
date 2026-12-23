// Tests for MILP_GROUP_LNS (heuristics/group_lns.hpp, T-0748): the groups it keeps against scores computed from the
// data, what it recognises, and that a restriction, also a wrong or an infeasible one, leaves the search's answer alone.

#include <algorithm>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/heuristics/group_lns.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct ModeScope {
  explicit ModeScope(int mode) { set_group_lns_mode(mode); }
  ~ModeScope() { set_group_lns_mode(-1); }
};

// Uniform in lo..hi from the generator's own numbers: the same on every platform.
int draw(std::mt19937& rng, int lo, int hi) {
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}

template <class T>
void mix(std::vector<T>& v, std::mt19937& rng) {
  for (size_t k = v.size(); k > 1; --k) std::swap(v[k - 1], v[rng() % k]);
}

struct Row {
  double lb, ub;
  std::vector<std::pair<int, double>> terms;  // (variable, coefficient)
};

// Staged assignments: an item at a place stays there. Places open first in stage 0, all of them later.
struct Staged {
  int items = 0, labels = 0, places = 0, first = 0;
  std::vector<int> demand;                              // per stage
  std::vector<int> label;                               // per item
  std::vector<std::vector<std::vector<int>>> cost;      // stage, place, item
  std::vector<std::vector<std::vector<int>>> penalty;   // stage, place, pair of labels in order
  std::set<std::vector<int>> closed;                    // stage, place, item: x <= 0

  int stages() const { return static_cast<int>(demand.size()); }
  int open(int t) const { return t == 0 ? first : places; }
};

struct Form {
  std::vector<double> cost, lb, ub;
  std::vector<char> integer;
  std::vector<Row> rows;
  std::vector<int> col_order, row_order;  // position -> variable, row
  std::map<std::vector<int>, int> x, y;   // (stage, place, item) and (stage, place, label) -> variable
  std::map<std::string, int> row_at;      // a name for the rows that tests change

  int var(double c, bool is_int, double up) {
    cost.push_back(c), lb.push_back(0.0), ub.push_back(up), integer.push_back(is_int);
    col_order.push_back(static_cast<int>(cost.size()) - 1);
    return col_order.back();
  }
  int row(double lo, double up, std::vector<std::pair<int, double>> terms, const std::string& name = "") {
    rows.push_back({lo, up, std::move(terms)});
    row_order.push_back(static_cast<int>(rows.size()) - 1);
    if (!name.empty()) row_at[name] = row_order.back();
    return row_order.back();
  }
  Row& at(const std::string& name) { return rows[static_cast<size_t>(row_at.at(name))]; }
  Index column(int var) const {
    return static_cast<Index>(std::find(col_order.begin(), col_order.end(), var) - col_order.begin());
  }
  void shuffle(unsigned seed) {
    std::mt19937 rng(seed);
    mix(col_order, rng), mix(row_order, rng);
    for (Row& r : rows) mix(r.terms, rng);
  }
  Model model() const {
    ModelBuilder m;
    std::vector<Index> to(cost.size());
    for (size_t c = 0; c < col_order.size(); ++c) {
      const size_t v = static_cast<size_t>(col_order[c]);
      to[v] = m.add_col("c" + std::to_string(c), cost[v], lb[v], ub[v],
                        !integer[v] ? VarType::Continuous : ub[v] == 1.0 ? VarType::Binary : VarType::Integer);
    }
    for (size_t k = 0; k < row_order.size(); ++k) {
      const Row& r = rows[static_cast<size_t>(row_order[k])];
      const Index i = m.add_row("r" + std::to_string(k), r.lb, r.ub);
      for (auto [v, a] : r.terms) m.add_coef(i, to[static_cast<size_t>(v)], a);
    }
    return m.build();
  }
};

Form form(const Staged& s) {
  Form f;
  const int last = s.stages() - 1;
  const auto name = [](const char* kind, int a, int b, int c = 0) {
    return kind + std::to_string(a) + "_" + std::to_string(b) + "_" + std::to_string(c);
  };
  for (int t = 0; t <= last; ++t) {
    for (int p = 0; p < s.open(t); ++p) {
      for (int i = 0; i < s.items; ++i) f.x[{t, p, i}] = f.var(s.cost[t][p][i], t == 0, 1.0);
      for (int a = 0; a < s.labels; ++a) f.y[{t, p, a}] = f.var(0.0, false, kInf);
    }
  }
  for (int t = 0; t <= last; ++t) {
    std::vector<std::pair<int, double>> all;
    for (int i = 0; i < s.items; ++i) {
      std::vector<std::pair<int, double>> one;
      for (int p = 0; p < s.open(t); ++p) one.push_back({f.x[{t, p, i}], 1.0});
      all.insert(all.end(), one.begin(), one.end());
      f.row(t == last ? 1.0 : -kInf, 1.0, one, name("item", t, i));
    }
    f.row(s.demand[t], kInf, all, name("demand", t, 0));
    for (int p = 0; p < s.open(t); ++p) {
      for (int i = 0; i < s.items; ++i) {
        const int x = f.x[{t, p, i}];
        f.row(-kInf, 0.0, {{x, 1.0}, {f.y[{t, p, s.label[i]}], -1.0}}, name("group", t, p, i));
        if (t < last) f.row(-kInf, 0.0, {{x, 1.0}, {f.x[{t + 1, p, i}], -1.0}}, name("chain", t, p, i));
        if (s.closed.count({t, p, i})) f.row(-kInf, 0.0, {{x, 1.0}});
      }
      size_t k = 0;
      for (int a = 0; a < s.labels; ++a) {
        for (int b = a + 1; b < s.labels; ++b) {
          const int z = f.var(s.penalty[t][p][k++], false, kInf);
          f.row(-kInf, 1.0, {{f.y[{t, p, a}], 1.0}, {f.y[{t, p, b}], 1.0}, {z, -1.0}},
                name("pair", t, p, a * s.labels + b));
        }
      }
    }
  }
  return f;
}

Staged random_staged(unsigned seed, int items, int labels, int places, int first, std::vector<int> demand, int cost = 1000,
                     int penalty = 200, int closed = 0) {
  std::mt19937 rng(seed);
  Staged s;
  s.items = items, s.labels = labels, s.places = places, s.first = first;
  s.demand = std::move(demand);
  for (int i = 0; i < items; ++i) s.label.push_back(i % labels);
  mix(s.label, rng);
  s.cost.resize(static_cast<size_t>(s.stages())), s.penalty = s.cost;
  for (int t = 0; t < s.stages(); ++t) {
    for (int p = 0; p < s.open(t); ++p) {
      s.cost[t].emplace_back();
      for (int i = 0; i < items; ++i) s.cost[t][p].push_back(draw(rng, 1, cost));
      s.penalty[t].emplace_back();
      for (int k = 0; k < labels * (labels - 1) / 2; ++k) s.penalty[t][p].push_back(draw(rng, 1, penalty));
    }
  }
  for (int k = 0; k < closed; ++k) {
    const int t = draw(rng, 0, 1);
    s.closed.insert({t, draw(rng, 0, s.open(t) - 1), draw(rng, 0, items - 1)});
  }
  return s;
}

// The scores by the definition, from the data: per place, label -> score (none: too few items).
std::vector<std::map<int, double>> direct_scores(const Staged& s, int quota, bool immediate) {
  const auto chain = [&](int t, int p, int i) {
    double c = 0.0;
    for (; t < s.stages(); ++t) c += s.closed.count({t, p, i}) ? kInf : s.cost[t][p][i];
    return c;
  };
  std::vector<std::map<int, double>> out;
  for (int p = 0; p < s.first; ++p) {
    std::map<int, std::vector<double>> of;
    for (int i = 0; i < s.items; ++i) {
      double later = kInf;
      for (int q = 0; q < s.places; ++q) later = std::min(later, chain(1, q, i));
      const double c = chain(0, p, i);
      if (c < kInf) of[s.label[i]].push_back(immediate ? s.cost[0][p][i] : c - later);
    }
    out.emplace_back();
    for (auto& [a, v] : of) {
      if (static_cast<int>(v.size()) < quota) continue;
      std::sort(v.begin(), v.end());
      out.back()[a] = std::accumulate(v.begin(), v.begin() + quota, 0.0);
    }
  }
  return out;
}

MipProblem problem(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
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

GroupLnsCounts minus(const GroupLnsCounts& a, const GroupLnsCounts& b) {
  GroupLnsCounts d;
  d.scans = a.scans - b.scans, d.recognised = a.recognised - b.recognised, d.plans = a.plans - b.plans;
  d.lost = a.lost - b.lost, d.shorts = a.shorts - b.shorts, d.attempts = a.attempts - b.attempts;
  d.capped = a.capped - b.capped, d.empty = a.empty - b.empty, d.found = a.found - b.found;
  d.beaten = a.beaten - b.beaten, d.refused = a.refused - b.refused, d.accepted = a.accepted - b.accepted;
  return d;
}

// Small, and with a root that leaves the heuristics something to do.
Staged searching(unsigned seed) { return random_staged(seed, 14, 3, 3, 2, {5, 11, 14}, 60, 120); }

}  // namespace

TEST(group_lns_against_direct_scores) {
  int plans = 0, uncovered = 0, differ = 0;
  for (unsigned seed = 1; seed <= 60; ++seed) {
    const int first = 2 + static_cast<int>(seed % 2);
    const Staged s = random_staged(seed, 24, 4, 4, first, {7, 18, 24}, 1000, 200, seed % 3 == 0 ? 12 : 0);
    Form f = form(s);
    std::set<Index> kept[2];
    for (const bool immediate : {false, true}) {
      for (const unsigned order : {0u, seed}) {
        if (order) f.shuffle(order);
        GroupLnsLimits lim;
        lim.immediate = immediate;
        const GroupLnsReport r = group_lns_scan(problem(f.model()), lim);
        REQUIRE(r.recognised);
        const int quota = 7 / first;
        CHECK_EQ(r.stages, 3);
        CHECK_EQ(r.cliques, first);
        CHECK_EQ(r.demand, 7);
        CHECK_EQ(r.quota, quota);
        const auto scores = direct_scores(s, quota, immediate);
        std::map<Index, double> want;  // the kept group's column -> its score
        std::set<Index> keep, close;
        std::set<int> covered;
        for (int p = 0; p < first; ++p) {
          REQUIRE(!scores[p].empty());
          const auto best = std::min_element(scores[p].begin(), scores[p].end(),
                                             [](const auto& a, const auto& b) { return a.second < b.second; });
          want[f.column(f.y.at({0, p, best->first}))] = best->second;
          for (int i = 0; i < s.items; ++i) {
            bool open = true;
            for (int t = 0; t < s.stages(); ++t) open = open && !s.closed.count({t, p, i});
            if (!open) continue;
            const Index j = f.column(f.x.at({0, p, i}));
            (s.label[i] == best->first ? keep : close).insert(j);
            if (s.label[i] == best->first) covered.insert(i);
          }
        }
        CHECK_EQ(r.covered, static_cast<Index>(covered.size()));
        CHECK_EQ(r.live, static_cast<Index>(keep.size() + close.size()));
        REQUIRE(r.kept.size() == want.size());
        for (size_t k = 0; k < r.kept.size(); ++k) {
          REQUIRE(want.count(r.kept[k]) == 1);
          CHECK_EQ(r.scores[k], want[r.kept[k]]);
        }
        // Several places may prefer one label: too few items then, and no plan.
        CHECK_EQ(r.reason == nullptr, covered.size() >= 7);
        CHECK_EQ(r.plan.empty(), covered.size() < 7);
        if (covered.size() < 7) {
          ++uncovered;
          continue;
        }
        ++plans;
        CHECK(std::set<Index>(r.plan.keep.begin(), r.plan.keep.end()) == keep);
        CHECK(std::set<Index>(r.plan.close.begin(), r.plan.close.end()) == close);
        if (order == 0) kept[immediate] = keep;
      }
    }
    differ += kept[0] != kept[1];
  }
  // Each outcome was seen, and the two rankings are not the same one.
  CHECK(plans > 60);
  CHECK(uncovered > 5);
  CHECK(differ > 10);
}

// Equal scores: the group whose column comes first, on every run.
TEST(group_lns_ties_take_the_first_column) {
  Staged s = random_staged(5, 16, 4, 3, 2, {4, 10, 16});
  for (auto& stage : s.cost)
    for (auto& place : stage) std::fill(place.begin(), place.end(), 10);
  const Form f = form(s);
  const GroupLnsReport r = group_lns_scan(problem(f.model()));
  REQUIRE(r.recognised);
  REQUIRE(r.kept.size() == 2);
  CHECK_EQ(r.kept[0], f.column(f.y.at({0, 0, 0})));
  CHECK_EQ(r.kept[1], f.column(f.y.at({0, 1, 0})));
}

TEST(group_lns_two_rows_of_an_item) {
  const Staged s = random_staged(7, 16, 4, 3, 2, {5, 10, 16});
  Form f = form(s);
  const GroupLnsReport one = group_lns_scan(problem(f.model()));
  REQUIRE(one.reason == nullptr);
  // The last stage's items as "at most one" beside "exactly one": the same model, the same plan.
  for (int i = 0; i < s.items; ++i) {
    Row r = f.at("item2_" + std::to_string(i) + "_0");
    r.lb = -kInf;
    f.row(r.lb, r.ub, r.terms);
  }
  const GroupLnsReport two = group_lns_scan(problem(f.model()));
  CHECK(two.reason == nullptr);
  CHECK(two.plan.keep == one.plan.keep);
  CHECK(two.plan.close == one.plan.close);
  // Over other choices they are not one item's.
  f.rows.back().terms.pop_back();
  CHECK(!group_lns_scan(problem(f.model())).recognised);
}

TEST(group_lns_rejects_other_forms) {
  const Staged s = random_staged(11, 16, 4, 3, 2, {5, 10, 16});
  REQUIRE(group_lns_scan(problem(form(s).model())).reason == nullptr);
  const auto x = [](Form& f, int t, int p, int i) { return static_cast<size_t>(f.x.at({t, p, i})); };
  const std::vector<std::pair<const char*, std::function<void(Form&)>>> changes = {
      {"no successor", [](Form& f) { f.at("chain0_1_3") = {-kInf, 1.0, {}}; }},
      {"two successors", [&](Form& f) { f.row(-kInf, 0.0, {{x(f, 0, 0, 1), 1.0}, {x(f, 1, 1, 1), -1.0}}); }},
      {"two predecessors", [&](Form& f) { f.at("chain0_1_3").terms[1].first = static_cast<int>(x(f, 1, 1, 4)); }},
      {"a chain into another item",
       [&](Form& f) {
         std::swap(f.at("chain0_1_3").terms[1], f.at("chain0_1_4").terms[1]);
       }},
      {"a chain backwards", [&](Form& f) { f.at("chain1_2_0").terms[1].first = static_cast<int>(x(f, 0, 0, 0)); }},
      {"a demand of other units", [](Form& f) { f.at("demand0_0_0").terms[2].second = 2.0; }},
      {"a fractional demand", [](Form& f) { f.at("demand0_0_0").lb = 4.5; }},
      {"a second demand", [](Form& f) { const Row r = f.at("demand0_0_0"); f.row(1.0, kInf, r.terms); }},
      {"a missing pair", [](Form& f) { f.at("pair0_1_1") = {-kInf, 1.0, {}}; }},
      {"a pair twice", [](Form& f) {
         Row r = f.at("pair0_1_1");
         r.terms[2].first = f.var(5.0, false, kInf);
         f.row(r.lb, r.ub, r.terms);
       }},
      {"a pair of two places", [](Form& f) {
         f.row(-kInf, 1.0, {{f.y.at({0, 0, 0}), 1.0}, {f.y.at({0, 1, 0}), 1.0}, {f.var(5.0, false, kInf), -1.0}});
       }},
      {"a free penalty", [](Form& f) { f.cost[static_cast<size_t>(f.at("pair0_0_1").terms[2].first)] = 0.0; }},
      {"a priced group", [](Form& f) { f.cost[static_cast<size_t>(f.y.at({0, 0, 1}))] = 3.0; }},
      {"a group of two stages", [](Form& f) { f.at("group1_0_0").terms[1].first = f.y.at({0, 0, 0}); }},
      {"two groups of a choice", [&](Form& f) { f.row(-kInf, 0.0, {{x(f, 0, 0, 1), 1.0}, {f.y.at({0, 1, 1}), -1.0}}); }},
      {"no group", [](Form& f) { f.at("group0_1_2") = {-kInf, 1.0, {}}; }},
      {"a negative cost", [&](Form& f) { f.cost[x(f, 0, 0, 2)] = -4.0; }},
      {"a free choice", [&](Form& f) { f.cost[x(f, 1, 0, 2)] = 0.0; }},
      {"a continuous first choice", [&](Form& f) { f.integer[x(f, 0, 1, 5)] = 0; }},
      {"a general integer", [&](Form& f) { f.ub[x(f, 0, 1, 5)] = 2.0; }},
      {"a capacity", [&](Form& f) { f.row(-kInf, 3.0, {{x(f, 0, 0, 0), 1.0}, {x(f, 0, 0, 1), 1.0}, {x(f, 0, 0, 2), 1.0}}); }},
      {"a knapsack", [&](Form& f) { f.row(-kInf, 7.0, {{x(f, 0, 0, 0), 3.0}, {x(f, 0, 0, 1), 5.0}}); }},
  };
  for (const auto& [what, change] : changes) {
    for (const unsigned order : {0u, 3u}) {
      Form f = form(s);
      change(f);
      if (order) f.shuffle(order);
      const GroupLnsReport r = group_lns_scan(problem(f.model()));
      if (r.recognised || !r.reason || !r.plan.empty()) std::printf("  not refused: %s (order %u)\n", what, order);
      CHECK(!r.recognised);
      CHECK(r.reason != nullptr);
      CHECK(r.plan.empty());
    }
  }
}

// Of the form, but without a restriction worth a sub-MIP.
TEST(group_lns_abstains) {
  // Fewer items asked for than places: no quota.
  GroupLnsReport r = group_lns_scan(problem(form(random_staged(3, 16, 4, 3, 2, {1, 10, 16})).model()));
  CHECK(r.recognised);
  CHECK_EQ(r.quota, 0);
  CHECK(r.reason != nullptr);
  CHECK(r.plan.empty());
  // Every place prefers label 0, whose items cannot meet the demand.
  Staged s = random_staged(3, 16, 4, 3, 2, {6, 10, 16});
  for (int p = 0; p < 2; ++p)
    for (int i = 0; i < s.items; ++i) s.cost[0][p][i] = s.label[i] == 0 ? 1 : 5000;
  r = group_lns_scan(problem(form(s).model()));
  CHECK(r.recognised);
  CHECK_EQ(r.covered, 4);
  CHECK(r.reason != nullptr);
  CHECK(r.plan.empty());
  // A place without a group of `quota` items.
  s = random_staged(3, 8, 4, 3, 2, {6, 7, 8});
  r = group_lns_scan(problem(form(s).model()));
  CHECK(r.recognised);
  CHECK(r.plan.empty());
  // The size limits, before any table.
  GroupLnsLimits lim;
  lim.max_cols = 10;
  r = group_lns_scan(problem(form(s).model()), lim);
  CHECK(r.early);
  CHECK_EQ(r.scratch_bytes, 0LL);
}

TEST(group_lns_bounds_keep_a_positive_lower_bound) {
  MipProblem p = problem(form(random_staged(11, 16, 4, 3, 2, {5, 10, 16})).model());
  const GroupLnsReport r = group_lns_scan(p);
  REQUIRE(r.plan.close.size() > 3);
  p.col_lb[r.plan.close[1]] = 1.0;
  std::vector<double> lb, ub;
  CHECK_EQ(group_lns_bounds(p, r.plan, lb, ub), static_cast<Index>(r.plan.close.size()) - 1);
  CHECK(lb == p.col_lb);
  for (Index j = 0; j < p.num_cols(); ++j) {
    const bool close = std::count(r.plan.close.begin(), r.plan.close.end(), j) > 0 && j != r.plan.close[1];
    CHECK_EQ(ub[j], close ? 0.0 : p.col_ub[j]);
  }
}

// A restriction speaks for itself only: whatever plan the search is given, also one that nothing satisfies or that cuts
// the optimum off, it proves the same optimum.
TEST(group_lns_wrong_plans_change_no_answer) {
  long long attempts = 0, empty = 0, worse = 0;
  for (const unsigned seed : {1u, 2u, 4u, 9u}) {
    const MipProblem p = problem(form(searching(seed)).model());
    const GroupLnsReport scan = group_lns_scan(p);
    REQUIRE(scan.recognised);
    Logger log(0);
    auto run = [&](const GroupLnsPlan& plan) {
      Timer timer;
      SearchOptions o;
      o.group_lns = plan;
      return branch_and_bound(p, quiet(), log, timer, o);
    };
    const MipResult off = run({});
    REQUIRE(off.status == Status::Optimal);
    // The restriction's own optimum, by a solve of its own.
    auto restricted = [&](const GroupLnsPlan& plan) {
      MipProblem q = p;
      for (const Index j : plan.close) q.col_ub[j] = 0.0;
      Timer timer;
      return branch_and_bound(q, quiet(), log, timer, {});
    };
    std::vector<Index> first;
    for (Index j = 0; j < p.num_cols(); ++j)
      if (p.is_int[j]) first.push_back(j);
    std::vector<GroupLnsPlan> plans;
    if (!scan.plan.empty()) plans.push_back(scan.plan);
    plans.push_back({{}, first});  // no first choice at all: infeasible, the demand is positive
    GroupLnsPlan used;             // the optimum's own first choices closed
    for (const Index j : first) (off.x[j] > 0.5 ? used.close : used.keep).push_back(j);
    plans.push_back(used);
    std::mt19937 rng(seed);
    GroupLnsPlan half;
    for (const Index j : first) (rng() % 2 ? half.close : half.keep).push_back(j);
    plans.push_back(half);
    for (const GroupLnsPlan& plan : plans) {
      const GroupLnsCounts c0 = group_lns_counts();
      const MipResult r = run(plan);
      const GroupLnsCounts c = minus(group_lns_counts(), c0);
      CHECK(r.status == Status::Optimal);
      CHECK(std::abs(r.objective - off.objective) <= 1e-6);
      CHECK(r.bound <= off.objective + 1e-6);
      CHECK(c.attempts <= 1);
      CHECK_EQ(c.attempts, c.capped + c.empty + c.found);
      CHECK_EQ(c.found, c.beaten + c.refused + c.accepted);
      attempts += c.attempts;
      empty += c.empty;
      const MipResult own = restricted(plan);
      if (plan.keep.empty()) {
        CHECK(own.status == Status::Infeasible);
        CHECK_EQ(c.found, 0LL);
      } else if (own.status == Status::Optimal && own.objective > off.objective + 1e-6) {
        worse += c.attempts;  // a better optimum outside the restriction
      }
    }
  }
  // The searches reached the step, with infeasible restrictions and with ones that miss the optimum.
  CHECK(attempts >= 8);
  CHECK(empty >= 2);
  CHECK(worse >= 2);
}

TEST(group_lns_solves_give_the_same_optimum) {
  long long recognised = 0, attempts = 0;
  for (unsigned seed = 1; seed <= 8; ++seed) {
    Form f = form(searching(seed));
    f.shuffle(seed);
    const Model m = f.model();
    const SolveResult off = solve(m, quiet());
    REQUIRE(off.status == Status::Optimal);
    for (const int mode : {1, 2, 3}) {
      ModeScope scope(mode);
      const GroupLnsCounts c0 = group_lns_counts();
      const SolveResult r = solve(m, quiet());
      const GroupLnsCounts c = minus(group_lns_counts(), c0);
      CHECK(r.status == Status::Optimal);
      CHECK(std::abs(r.objective - off.objective) <= 1e-6);
      CHECK(m.violation(r.x).max() <= 1e-6);
      CHECK_EQ(c.scans, 1LL);
      CHECK(c.attempts <= (mode == 3 ? 0 : 1));
      CHECK_EQ(c.lost, 0LL);
      recognised += c.recognised;
      attempts += c.attempts;
    }
  }
  CHECK_EQ(recognised, 24LL);
  CHECK(attempts >= 4);
}

// One scan and one step a solve; none with a user start or with the switch off, and none under a short budget, where the
// solve is the one without the switch.
TEST(group_lns_runs_once_and_not_on_a_short_budget) {
  const Model m = form(random_staged(21, 30, 4, 4, 3, {8, 22, 30}, 100, 200)).model();
  auto counted = [&](int mode, const SolverParams& sp, const std::vector<double>& start, SolveResult* out = nullptr) {
    ModeScope scope(mode);
    const GroupLnsCounts c0 = group_lns_counts();
    SolveResult r = solve(m, sp, start);
    CHECK(!r.has_solution || m.violation(r.x).max() <= 1e-6);
    if (out) *out = std::move(r);
    return minus(group_lns_counts(), c0);
  };
  SolverParams sp = quiet();
  sp.node_limit = 20;
  SolveResult a, b;
  CHECK_EQ(counted(0, sp, {}, &a).scans, 0LL);
  REQUIRE(a.has_solution);
  GroupLnsCounts c = counted(1, sp, {}, &b);
  CHECK_EQ(c.scans, 1LL);
  CHECK_EQ(c.attempts, 1LL);
  CHECK_EQ(counted(1, sp, a.x).scans, 0LL);
  sp.presolve = false;
  c = counted(1, sp, {});
  CHECK_EQ(c.scans, 1LL);
  CHECK_EQ(c.attempts, 1LL);
  // A work stop before the end of RENS's allowance (at least 2e9).
  sp = quiet();
  sp.work_limit = 500000000;
  counted(0, sp, {}, &a);
  c = counted(1, sp, {}, &b);
  CHECK_EQ(c.shorts, 1LL);
  CHECK_EQ(c.attempts, 0LL);
  CHECK(a.status == b.status);
  CHECK_EQ(a.stats.nodes, b.stats.nodes);
  CHECK_EQ(a.stats.lp_iterations, b.stats.lp_iterations);
  CHECK_EQ(a.objective, b.objective);
  CHECK_EQ(a.bound, b.bound);
  CHECK(a.x == b.x);
}
