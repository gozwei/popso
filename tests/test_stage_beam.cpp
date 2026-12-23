// Tests for MILP_STAGE_BEAM (heuristics/stage_beam.hpp, T-0733): the beam against the enumeration of every sequence, what
// it recognises, its limits, and that a point that does not hold leaves the search as it was.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
#include "milp/heuristics/stage_beam.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Sets the mode for a scope and takes the hooks away at its end.
struct ModeScope {
  explicit ModeScope(int mode) { set_stage_beam_mode(mode); }
  ~ModeScope() {
    set_stage_beam_mode(-1);
    stage_beam_hooks() = {};
  }
};

// Uniform in lo..hi, and a shuffle, from the generator's own numbers: std's distributions and std::shuffle draw
// otherwise in each standard library, and these instances are to be the same on every platform.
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

// A linear model as this test sees it: variables in an order of its own, and the columns and rows they become.
struct Form {
  std::vector<double> cost, ub;
  std::vector<char> integer;
  std::vector<Row> rows;
  std::vector<int> col_order;  // column -> variable
  std::vector<int> row_order;
  std::string prefix = "c";

  Index column(int var) const {
    return static_cast<Index>(std::find(col_order.begin(), col_order.end(), var) - col_order.begin());
  }
  Model model() const {
    ModelBuilder m;
    std::vector<Index> at(cost.size());
    for (size_t c = 0; c < col_order.size(); ++c) {
      const size_t v = static_cast<size_t>(col_order[c]);
      at[v] = m.add_col(prefix + std::to_string(c), cost[v], 0, ub[v],
                        integer[v] ? (ub[v] == 1.0 ? VarType::Binary : VarType::Integer) : VarType::Continuous);
    }
    for (size_t k = 0; k < row_order.size(); ++k) {
      const Row& r = rows[static_cast<size_t>(row_order[k])];
      const Index i = m.add_row(prefix + "r" + std::to_string(k), r.lb, r.ub);
      for (auto [v, a] : r.terms) m.add_coef(i, at[static_cast<size_t>(v)], a);
    }
    return m.build();
  }
};

// A transition system: 0/1 components, and in each stage the actions offered, as integer vectors added to the state.
struct System {
  int n = 0;
  std::vector<int> start;
  std::vector<std::vector<std::vector<int>>> stage;  // stage -> action -> change per component
  std::vector<Row> side;                             // over the variables below

  int stages() const { return static_cast<int>(stage.size()); }
  int state(int t, int i) const { return t * n + i; }
  int action(int t, int a) const {
    int v = n * (stages() + 1) + a;
    for (int s = 0; s < t; ++s) v += static_cast<int>(stage[static_cast<size_t>(s)].size());
    return v;
  }
  int variables() const { return action(stages(), 0); }

  // The model, states first, the equations in the order of the spec; the last 0 .. n stages + stages - 1 after the
  // given states: per stage its choice and its transitions.
  Form form() const {
    Form f;
    const size_t nv = static_cast<size_t>(variables());
    f.cost.assign(nv, 0.0), f.ub.assign(nv, 1.0), f.integer.assign(nv, 1);
    for (int i = 0; i < n; ++i) {
      f.cost[static_cast<size_t>(state(stages(), i))] = 1.0;
      const double v = start[static_cast<size_t>(i)];
      f.rows.push_back({v, v, {{state(0, i), 1.0}}});
    }
    for (int t = 0; t < stages(); ++t) {
      const auto& acts = stage[static_cast<size_t>(t)];
      Row choice{1, 1, {}};
      for (int a = 0; a < static_cast<int>(acts.size()); ++a) choice.terms.push_back({action(t, a), 1.0});
      f.rows.push_back(choice);
      for (int i = 0; i < n; ++i) {
        Row r{0, 0, {{state(t, i), -1.0}, {state(t + 1, i), 1.0}}};
        for (int a = 0; a < static_cast<int>(acts.size()); ++a) {
          if (const int d = acts[static_cast<size_t>(a)][static_cast<size_t>(i)]) r.terms.push_back({action(t, a), -d});
        }
        f.rows.push_back(r);
      }
    }
    for (const Row& r : side) f.rows.push_back(r);
    f.col_order.resize(nv), f.row_order.resize(f.rows.size());
    std::iota(f.col_order.begin(), f.col_order.end(), 0);
    std::iota(f.row_order.begin(), f.row_order.end(), 0);
    return f;
  }
  int given_row(int i) const { return i; }
  int choice_row(int t) const { return n + t * (n + 1); }
  int transition_row(int t, int i) const { return choice_row(t) + 1 + i; }

  // The point of a sequence of actions by adding their vectors, {} when a component leaves 0..1.
  std::vector<int> replay(const std::vector<int>& seq) const {
    std::vector<int> v(static_cast<size_t>(variables()), 0), s = start;
    for (int t = 0; t <= stages(); ++t) {
      for (int i = 0; i < n; ++i) {
        if (s[static_cast<size_t>(i)] < 0 || s[static_cast<size_t>(i)] > 1) return {};
        v[static_cast<size_t>(state(t, i))] = s[static_cast<size_t>(i)];
      }
      if (t == stages()) break;
      const int a = seq[static_cast<size_t>(t)];
      v[static_cast<size_t>(action(t, a))] = 1;
      for (int i = 0; i < n; ++i) s[static_cast<size_t>(i)] += stage[static_cast<size_t>(t)][static_cast<size_t>(a)][static_cast<size_t>(i)];
    }
    return v;
  }
  bool side_holds(const std::vector<int>& v) const {
    return std::all_of(side.begin(), side.end(), [&](const Row& r) {
      double sum = 0;
      for (auto [j, a] : r.terms) sum += a * v[static_cast<size_t>(j)];
      return sum >= r.lb && sum <= r.ub;
    });
  }
  // Every sequence: how many are legal, how many of them hold the side rows too, the objective they have (-1: none).
  struct Count {
    long long legal = 0, good = 0;
    int objective = -1;
    size_t states = 0;         // different last states of the legal ones
  };
  Count enumerate() const {
    Count c;
    std::set<std::vector<int>> last;
    std::vector<int> seq(static_cast<size_t>(stages()), 0);
    for (;;) {
      if (const std::vector<int> v = replay(seq); !v.empty()) {
        ++c.legal;
        const std::vector<int> end(v.begin() + state(stages(), 0), v.begin() + state(stages(), 0) + n);
        last.insert(end);
        if (side_holds(v)) {
          ++c.good;
          const int sum = std::accumulate(end.begin(), end.end(), 0);
          CHECK(c.objective < 0 || c.objective == sum);
          c.objective = sum;
        }
      }
      int t = stages() - 1;
      while (t >= 0 && ++seq[static_cast<size_t>(t)] == static_cast<int>(stage[static_cast<size_t>(t)].size())) {
        seq[static_cast<size_t>(t--)] = 0;
      }
      if (t < 0) break;
    }
    c.states = last.size();
    return c;
  }
  // The actions of a point of `f`'s model ({}: not one action in each stage), then the point is the replay of them.
  bool is_replay(const Form& f, const std::vector<double>& x, std::vector<int>* point = nullptr) const {
    std::vector<int> seq, v(static_cast<size_t>(variables()), -1);
    for (size_t c = 0; c < f.col_order.size(); ++c) v[static_cast<size_t>(f.col_order[c])] = x[c] == 1.0 ? 1 : x[c] == 0.0 ? 0 : -1;
    for (int t = 0; t < stages(); ++t) {
      int taken = -1;
      for (int a = 0; a < static_cast<int>(stage[static_cast<size_t>(t)].size()); ++a) {
        if (v[static_cast<size_t>(action(t, a))] == 0) continue;
        if (taken >= 0) return false;
        taken = a;
      }
      if (taken < 0) return false;
      seq.push_back(taken);
    }
    if (point) *point = v;
    return replay(seq) == v;
  }
};

void shuffle_form(Form& f, std::mt19937& rng) {
  mix(f.col_order, rng);
  mix(f.row_order, rng);
  f.prefix = "z" + std::to_string(rng() % 97);
}

// A tiny system: other actions in each stage, with idle ones where the stage keeps the sum, repeated ones, and side rows
// that look back (some of them out of reach).
System random_system(std::mt19937& rng, bool with_side) {
  System s;
  s.n = draw(rng, 2, 5);
  for (int i = 0; i < s.n; ++i) s.start.push_back(draw(rng, 0, 1));
  const int T = draw(rng, 1, 5);
  for (int t = 0; t < T; ++t) {
    const int net = draw(rng, -1, 1), k = draw(rng, 2, 5);
    std::vector<std::vector<int>> acts;
    for (int a = 0; a < k; ++a) {
      if (!acts.empty() && draw(rng, 0, 9) == 0) {
        acts.push_back(acts[static_cast<size_t>(draw(rng, 0, static_cast<int>(acts.size()) - 1))]);
        continue;
      }
      std::vector<int> at(static_cast<size_t>(s.n)), d(static_cast<size_t>(s.n), 0);
      std::iota(at.begin(), at.end(), 0);
      mix(at, rng);
      const int more = draw(rng, 0, (s.n - std::abs(net)) / 2);  // pairs of +1 and -1 beside the net change
      int used = 0;
      for (int c = 0; c < std::abs(net); ++c) d[static_cast<size_t>(at[static_cast<size_t>(used++)])] = net;
      for (int c = 0; c < more; ++c) {
        d[static_cast<size_t>(at[static_cast<size_t>(used++)])] = 1;
        d[static_cast<size_t>(at[static_cast<size_t>(used++)])] = -1;
      }
      acts.push_back(d);
    }
    // A stage needs an action in one transition at least, to be told from another.
    if (std::all_of(acts.begin(), acts.end(), [](const auto& d) { return std::all_of(d.begin(), d.end(), [](int v) { return v == 0; }); })) {
      acts[0][0] = 1, acts[0][1] = -1;
    }
    s.stage.push_back(acts);
  }
  if (!with_side) return s;
  const int nv = s.variables();
  for (int k = draw(rng, 1, 3); k > 0; --k) {
    Row r{0, 0, {}};
    std::vector<int> v(static_cast<size_t>(nv));
    std::iota(v.begin(), v.end(), 0);
    mix(v, rng);
    for (int c = 0; c < draw(rng, 2, 4); ++c) r.terms.push_back({v[static_cast<size_t>(c)], draw(rng, 0, 1) ? 1.0 : -1.0});
    const int side = draw(rng, -1, 1);
    if (draw(rng, 0, 1)) r.lb = side, r.ub = kInf;
    else r.lb = -kInf, r.ub = side;
    if (draw(rng, 0, 5) == 0) r.lb = -2, r.ub = 1;  // a range
    s.side.push_back(r);
  }
  return s;
}

// A large sparse system with a sequence planted: n components, all but one set, and in each of `stages` stages an action
// that clears two and sets one; `offered` actions, the same in each stage, or of each stage its own.
System planted(unsigned seed, int n, int stages, int offered, bool changing) {
  std::mt19937 rng(seed);
  System s;
  s.n = n;
  s.start.assign(static_cast<size_t>(n), 1);
  s.start.back() = 0;
  using Action = std::array<int, 3>;
  auto vec = [&](const Action& a) {
    std::vector<int> d(static_cast<size_t>(n), 0);
    d[static_cast<size_t>(a[0])] = d[static_cast<size_t>(a[1])] = -1, d[static_cast<size_t>(a[2])] = 1;
    return d;
  };
  std::vector<int> x = s.start;
  std::vector<Action> way;
  for (int t = 0; t < stages; ++t) {
    std::vector<int> on, off;
    for (int i = 0; i < n; ++i) (x[static_cast<size_t>(i)] ? on : off).push_back(i);
    mix(on, rng), mix(off, rng);
    const Action a{std::min(on[0], on[1]), std::max(on[0], on[1]), off[0]};
    way.push_back(a);
    x[static_cast<size_t>(a[0])] = x[static_cast<size_t>(a[1])] = 0, x[static_cast<size_t>(a[2])] = 1;
  }
  auto fill = [&](std::vector<Action> acts) {
    while (static_cast<int>(acts.size()) < offered) {
      int a = draw(rng, 0, n - 1), b = draw(rng, 0, n - 1), c = draw(rng, 0, n - 1);
      if (a == b || b == c || a == c) continue;
      if (a > b) std::swap(a, b);
      if (std::find(acts.begin(), acts.end(), Action{a, b, c}) == acts.end()) acts.push_back({a, b, c});
    }
    mix(acts, rng);
    std::vector<std::vector<int>> out;
    for (const Action& a : acts) out.push_back(vec(a));
    return out;
  };
  std::vector<Action> unique;
  for (const Action& a : way) {
    if (std::find(unique.begin(), unique.end(), a) == unique.end()) unique.push_back(a);
  }
  const auto same = changing ? std::vector<std::vector<int>>{} : fill(unique);
  for (int t = 0; t < stages; ++t) s.stage.push_back(changing ? fill({way[static_cast<size_t>(t)]}) : same);
  return s;
}

// The rows of a jump: an action needs its two set components and the free one (implied by the transitions).
void add_jump_rows(System& s) {
  for (int t = 0; t < s.stages(); ++t) {
    for (int a = 0; a < static_cast<int>(s.stage[static_cast<size_t>(t)].size()); ++a) {
      Row r{-1, kInf, {}};
      for (int i = 0; i < s.n; ++i) {
        const int d = s.stage[static_cast<size_t>(t)][static_cast<size_t>(a)][static_cast<size_t>(i)];
        if (d) r.terms.push_back({s.state(t, i), -d});
      }
      r.terms.push_back({s.action(t, a), -3.0});
      s.side.push_back(r);
    }
  }
}

// The beam as the task describes it, with ordered containers and whole vectors: the actions of the sequence it ends
// with, {} without one.
std::vector<int> reference_beam(const System& s, size_t width, bool rank) {
  struct Node {
    std::vector<int> state, seq;
  };
  auto allowed = [&](const std::vector<int>& x, const std::vector<int>& d) {
    for (size_t i = 0; i < x.size(); ++i)
      if (x[i] + d[i] < 0 || x[i] + d[i] > 1) return false;
    return true;
  };
  std::vector<Node> beam{{s.start, {}}};
  for (int t = 0; t < s.stages(); ++t) {
    std::vector<Node> next;
    std::set<std::vector<int>> seen;
    for (const Node& q : beam) {
      for (int a = 0; a < static_cast<int>(s.stage[static_cast<size_t>(t)].size()); ++a) {
        const std::vector<int>& d = s.stage[static_cast<size_t>(t)][static_cast<size_t>(a)];
        if (!allowed(q.state, d)) continue;
        Node to = q;
        for (size_t i = 0; i < d.size(); ++i) to.state[i] += d[i];
        to.seq.push_back(a);
        if (seen.insert(to.state).second) next.push_back(to);
      }
    }
    if (next.empty()) return {};
    if (t + 1 < s.stages() && next.size() > width) {
      if (rank) {
        std::map<std::vector<int>, int> left;
        for (const Node& q : next)
          for (const auto& d : s.stage[static_cast<size_t>(t) + 1]) left[q.state] += allowed(q.state, d);
        std::stable_sort(next.begin(), next.end(), [&](const Node& x, const Node& y) { return left[x.state] > left[y.state]; });
      }
      next.resize(width);
    }
    beam = next;
  }
  return beam[0].seq;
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

StageBeamCounts minus(const StageBeamCounts& a, const StageBeamCounts& b) {
  StageBeamCounts d;
  d.scans = a.scans - b.scans, d.recognised = a.recognised - b.recognised, d.exhausted = a.exhausted - b.exhausted;
  d.finals = a.finals - b.finals, d.misses = a.misses - b.misses, d.points = a.points - b.points;
  d.lost = a.lost - b.lost, d.refused = a.refused - b.refused, d.accepted = a.accepted - b.accepted;
  return d;
}

// Two components, two stages, where the action found first leads into a dead end: (1,0) goes to (0,1) first, from
// which nothing is allowed, and stays at (1,0) second, from which the last stage is. Width 1 unranked loses it.
System dead_end() {
  System s;
  s.n = 2;
  s.start = {1, 0};
  s.stage = {{{-1, 1}, {0, 0}}, {{-1, 1}, {-1, 1}}};
  return s;
}

// A system on which the solver's search has something to do: the planted family with few actions.
System searching(unsigned seed) {
  System s = planted(seed, 12, 10, 30, true);
  return s;
}

}  // namespace

// Every point is the replay of its own actions and holds the side rows; where no state is left out and there are no side
// rows, there is a point exactly where a legal sequence exists. With side rows a missing point says nothing (one sequence
// per state is kept), which the solves below check.
TEST(stage_beam_against_every_sequence) {
  std::mt19937 rng(733);
  int points = 0, infeasible = 0, dead = 0, missed = 0, refused = 0, merged = 0, idle = 0;
  for (int t = 0; t < milp_test::sanitized_count(4000, 10); ++t) {
    const bool with_side = t % 2 == 1;
    const System s = random_system(rng, with_side);
    Form f = s.form();
    shuffle_form(f, rng);
    const Model m = f.model();
    const MipProblem p = problem(m);
    const System::Count all = s.enumerate();
    infeasible += all.good == 0, dead += all.legal == 0;
    merged += all.legal > static_cast<long long>(all.states);
    for (const auto& acts : s.stage)
      for (const auto& d : acts) idle += std::all_of(d.begin(), d.end(), [](int v) { return v == 0; });
    const StageBeamReport r = stage_beam(p);
    CHECK(r.recognised);
    CHECK_EQ(r.components, s.n);
    CHECK_EQ(r.layers, s.stages() + 1);
    CHECK_EQ(r.side_rows, static_cast<Index>(s.side.size()));
    CHECK_EQ(r.x.empty(), r.reason != nullptr);
    CHECK(!r.exhausted);
    CHECK_EQ(r.dropped, 0LL);  // 2^5 states at most
    CHECK_EQ(r.finals, static_cast<long long>(all.states));
    if (all.legal == 0) CHECK(r.x.empty());
    if (!with_side) {
      CHECK_EQ(r.x.empty(), all.legal == 0);
      CHECK_EQ(r.misses, 0LL);
    }
    refused += r.misses > 0;
    if (r.x.empty()) {
      missed += all.good > 0;
      continue;
    }
    ++points;
    CHECK(all.good > 0);
    std::vector<int> v;
    CHECK(s.is_replay(f, r.x, &v));
    CHECK(s.side_holds(v));
    CHECK_EQ(r.objective, static_cast<double>(all.objective));
    CHECK_EQ(m.violation(r.x).max(), 0.0);
    CHECK_EQ(m.objective_value(r.x), r.objective);
    REQUIRE(static_cast<int>(r.path.size()) == s.stages());
    for (const Index j : r.path) CHECK_EQ(r.x[static_cast<size_t>(j)], 1.0);
  }
  CHECK(points > 100);
  CHECK(infeasible > 100);
  CHECK(dead > 20);
  CHECK(missed > 0);   // a completion lost with a state's other history: allowed, and never a verdict
  CHECK(refused > 20);
  CHECK(merged > 100);
  CHECK(idle > 100);
}

// The same sequence as the plain description of the beam gives, whatever the order of the rows and the names.
TEST(stage_beam_is_the_reference_beam) {
  std::mt19937 rng(7330);
  int found = 0, none = 0, narrowed = 0;
  for (unsigned t = 0; t < static_cast<unsigned>(milp_test::sanitized_count(60, 6)); ++t) {
    const int n = 9 + static_cast<int>(t % 5);  // a sequence of n - 2 actions leaves one component set
    System s = planted(1000 + t, n, n - 2 - static_cast<int>(t % 3), 14 + static_cast<int>(t % 9), t % 2 == 1);
    if (t % 3 == 0) add_jump_rows(s);
    Form f = s.form();
    mix(f.row_order, rng);
    f.prefix = "any";
    const MipProblem p = problem(f.model());
    for (const int width : {1, 2, 5, 32}) {
      for (const bool rank : {true, false}) {
        StageBeamLimits lim;
        lim.width = width, lim.rank = rank;
        const StageBeamReport r = stage_beam(p, lim);
        REQUIRE(r.recognised);
        const std::vector<int> seq = reference_beam(s, static_cast<size_t>(width), rank);
        CHECK_EQ(r.x.empty(), seq.empty());
        REQUIRE(r.path.size() == seq.size());
        narrowed += r.narrowed > 0;
        ++(seq.empty() ? none : found);
        for (size_t k = 0; k < seq.size(); ++k) CHECK_EQ(r.path[k], static_cast<Index>(s.action(static_cast<int>(k), seq[k])));
      }
    }
  }
  CHECK(found > 20);
  CHECK(none > 5);
  CHECK(narrowed > 50);
}

// Columns and rows in any order under any names: recognised as the same system, with a point where the beam finds one.
TEST(stage_beam_reads_no_order_and_no_names) {
  std::mt19937 rng(73300);
  for (int t = 0; t < 12; ++t) {
    System s = planted(2000 + static_cast<unsigned>(t), 14, 12, 24, t % 2 == 0);
    add_jump_rows(s);
    Form f = s.form();
    int points = 0;
    for (int k = 0; k < 4; ++k) {
      const StageBeamReport r = stage_beam(problem(f.model()));
      CHECK(r.recognised);
      CHECK_EQ(r.components, 14);
      CHECK_EQ(r.layers, 13);
      CHECK_EQ(r.misses, 0LL);
      if (!r.x.empty()) {
        ++points;
        CHECK(s.is_replay(f, r.x));
        CHECK_EQ(r.objective, 1.0);
      }
      shuffle_form(f, rng);
    }
    CHECK(points > 0);
  }
}

// What is not this form is left alone, before any table where the sizes, sides, costs or coefficients say so.
TEST(stage_beam_rejects_other_forms) {
  const System base = planted(5, 6, 4, 8, true);
  REQUIRE(stage_beam(problem(base.form().model())).recognised);
  struct Case {
    const char* what;
    bool early;
    std::function<void(Form&)> change;
  };
  const System& s = base;
  auto row = [](Form& f, int i) -> Row& { return f.rows[static_cast<size_t>(i)]; };
  auto flip = [](Row& r) {
    for (auto& [v, a] : r.terms) a = -a;
  };
  auto drop = [](Form& f, int i) { f.row_order.erase(std::find(f.row_order.begin(), f.row_order.end(), i)); };
  auto add = [](Form& f, Row r) {
    f.row_order.push_back(static_cast<int>(f.rows.size()));
    f.rows.push_back(std::move(r));
  };
  auto column = [](Form& f) {
    f.col_order.push_back(static_cast<int>(f.cost.size()));
    f.cost.push_back(0.0), f.ub.push_back(1.0), f.integer.push_back(1);
    return static_cast<int>(f.cost.size()) - 1;
  };
  auto term = [](Row& r, int v) -> double& {
    return std::find_if(r.terms.begin(), r.terms.end(), [&](const auto& t) { return t.first == v; })->second;
  };
  const std::vector<Case> cases = {
      {"a continuous column", true, [&](Form& f) { f.integer[static_cast<size_t>(s.action(1, 2))] = 0; }},
      {"a general integer", true, [&](Form& f) { f.ub[static_cast<size_t>(s.state(2, 1))] = 2.0; }},
      {"a fixed column", true, [&](Form& f) { f.ub[static_cast<size_t>(s.action(0, 0))] = 0.0; }},
      {"a cost of 2", true, [&](Form& f) { f.cost[static_cast<size_t>(s.state(4, 1))] = 2.0; }},
      {"a negative cost", true, [&](Form& f) { f.cost[static_cast<size_t>(s.state(4, 1))] = -1.0; }},
      {"a last state without a cost", true, [&](Form& f) { f.cost[static_cast<size_t>(s.state(4, 1))] = 0.0; }},
      {"a cost on an action", true, [&](Form& f) { f.cost[static_cast<size_t>(s.action(1, 1))] = 1.0; }},
      {"costs on an action and not on a last state", false,
       [&](Form& f) { std::swap(f.cost[static_cast<size_t>(s.action(1, 1))], f.cost[static_cast<size_t>(s.state(4, 1))]); }},
      {"costs on another layer", false,
       [&](Form& f) {
         for (int i = 0; i < s.n; ++i) std::swap(f.cost[static_cast<size_t>(s.state(3, i))], f.cost[static_cast<size_t>(s.state(4, i))]);
       }},
      {"a choice of two", true, [&](Form& f) { row(f, s.choice_row(2)).lb = row(f, s.choice_row(2)).ub = 2; }},
      {"a choice of at most one", true, [&](Form& f) { row(f, s.choice_row(2)).lb = -kInf; }},
      {"a choice with a coefficient 2", true, [&](Form& f) { row(f, s.choice_row(2)).terms[1].second = 2; }},
      {"a choice with a coefficient -1", true, [&](Form& f) { row(f, s.choice_row(2)).terms[1].second = -1; }},
      {"a transition with a coefficient 2", true,
       [&](Form& f) { row(f, s.transition_row(1, s.n - 1)).terms.back().second *= 2; }},
      {"a transition with a coefficient 1.5", true, [&](Form& f) { term(row(f, s.transition_row(1, 0)), s.state(1, 0)) = -1.5; }},
      {"a transition with the side 1", true, [&](Form& f) { row(f, s.transition_row(1, 2)).lb = row(f, s.transition_row(1, 2)).ub = 1; }},
      {"a transition with two states of one sign", false,
       [&](Form& f) { term(row(f, s.transition_row(1, 2)), s.state(1, 2)) = 1; }},
      {"one transition the other way round", false, [&](Form& f) { flip(row(f, s.transition_row(1, 2))); }},
      {"the first transition the other way round", false, [&](Form& f) { flip(row(f, s.transition_row(0, 2))); }},
      {"the last transition the other way round", false, [&](Form& f) { flip(row(f, s.transition_row(3, 2))); }},
      {"all transitions the other way round", false,
       [&](Form& f) {
         for (int t = 0; t < s.stages(); ++t)
           for (int i = 0; i < s.n; ++i) flip(row(f, s.transition_row(t, i)));
       }},
      {"an action's entry the other way round", false,
       [&](Form& f) {
         for (int i = 0; i < s.n; ++i) {
           Row& r = row(f, s.transition_row(2, i));
           if (r.terms.size() > 2) return void(r.terms.back().second *= -1);
         }
       }},
      {"an action's entry gone", false,
       [&](Form& f) {
         for (int i = 0; i < s.n; ++i) {
           Row& r = row(f, s.transition_row(2, i));
           if (r.terms.size() > 2) return r.terms.pop_back();
         }
       }},
      {"a transition gone", true, [&](Form& f) { drop(f, s.transition_row(2, 3)); }},
      {"a whole stage's transitions of one component gone", true,
       [&](Form& f) {
         for (int t = 0; t < s.stages(); ++t) drop(f, s.transition_row(t, 3));
       }},
      {"a choice gone", true, [&](Form& f) { drop(f, s.choice_row(1)); }},
      {"a given state gone", true, [&](Form& f) { drop(f, s.given_row(1)); }},
      {"a state given twice", false, [&](Form& f) { row(f, s.given_row(1)).terms[0].first = s.state(0, 0); }},
      {"a later state given", false, [&](Form& f) { row(f, s.given_row(1)).terms[0].first = s.state(2, 1); }},
      {"an action given", false, [&](Form& f) { row(f, s.given_row(1)).terms[0].first = s.action(2, 1); }},
      {"a given state with the coefficient -1", false,
       [&](Form& f) {
         row(f, s.given_row(s.n - 1)).terms[0].second = -1;  // -x = 0
       }},
      {"an equation more", true, [&](Form& f) { add(f, {0, 0, {{s.state(1, 0), 1.0}, {s.state(2, 0), -1.0}}}); }},
      {"an action in two choices", false, [&](Form& f) { row(f, s.choice_row(1)).terms[0].first = s.action(2, 0); }},
      {"an action of another stage in a transition", false,
       [&](Form& f) {
         for (int i = 0; i < s.n; ++i) {
           Row& r = row(f, s.transition_row(1, i));
           if (r.terms.size() > 3) return void(r.terms.back().first = s.action(2, 0));
         }
       }},
      {"a state reused by two transitions", false, [&](Form& f) { row(f, s.transition_row(2, 1)).terms[0].first = s.state(2, 0); }},
      {"a state made twice", false, [&](Form& f) { row(f, s.transition_row(2, 1)).terms[1].first = s.state(3, 0); }},
      {"a chain through two stages in the other order", false,
       [&](Form& f) {
         // Component 0 is changed by the actions of stage 2 before those of stage 1.
         for (int k = 0; k < 2; ++k) std::swap(row(f, s.transition_row(1, 0)).terms[k], row(f, s.transition_row(2, 0)).terms[k]);
       }},
      {"a cycle beside the chain", false,
       [&](Form& f) {
         // x[1,0] -> x[3,0] -> x[4,0] by the rows of stages 1 and 3; that of stage 2 makes x[2,0] from itself.
         row(f, s.transition_row(1, 0)).terms[1].first = s.state(3, 0);
         row(f, s.transition_row(2, 0)).terms[1].first = s.state(2, 0);
       }},
      {"a binary more, in no equation", false, [&](Form& f) { add(f, {-kInf, 1, {{column(f), 1.0}, {s.state(1, 0), 1.0}}}); }},
      {"a side row with a fraction", true, [&](Form& f) { add(f, {-kInf, 1, {{s.state(1, 0), 0.5}, {s.state(2, 0), 1.0}}}); }},
      {"a side of 0.5", true, [&](Form& f) { add(f, {-kInf, 0.5, {{s.state(1, 0), 1.0}, {s.state(2, 0), 1.0}}}); }},
      {"unrelated choices only", true,
       [&](Form& f) {
         for (int t = 0; t < s.stages(); ++t)
           for (int i = 0; i < s.n; ++i) drop(f, s.transition_row(t, i));
       }},
  };
  for (const Case& c : cases) {
    Form f = base.form();
    c.change(f);
    const Model m = f.model();
    const MipProblem p = problem(m);
    const StageBeamReport r = stage_beam(p);
    const bool as_expected = !r.recognised && r.early == c.early && r.x.empty() && r.reason != nullptr &&
                             r.work == 0 && (r.scratch_bytes == 0) == r.early;
    if (!as_expected) std::printf("  %s: recognised %d, early %d, %s\n", c.what, r.recognised, r.early, r.reason ? r.reason : "-");
    CHECK(as_expected);
    // And the solve is the one without the switch.
    SolveResult off, on;
    {
      ModeScope mode(0);
      off = solve(m, quiet());
    }
    ModeScope mode(1);
    on = solve(m, quiet());
    CHECK(on.status == off.status);
    CHECK_EQ(on.has_solution, off.has_solution);
    CHECK_EQ(on.stats.nodes, off.stats.nodes);
    CHECK_EQ(on.stats.lp_iterations, off.stats.lp_iterations);
    CHECK(on.x == off.x);
  }
  Model m = base.form().model();
  m.sense = ObjSense::Maximize;
  CHECK(!stage_beam(problem(m)).recognised);
  m = base.form().model();
  m.obj_offset = 1.0;
  CHECK(!stage_beam(problem(m)).recognised);
  // Actions that change the sum differently: the objective would depend on the sequence.
  System other = base;
  other.stage[1][3] = std::vector<int>(static_cast<size_t>(base.n), 0);
  const StageBeamReport r = stage_beam(problem(other.form().model()));
  CHECK(!r.recognised);
  CHECK(!r.early);
}

TEST(stage_beam_sizes) {
  const System s = planted(6, 8, 5, 12, true);
  const MipProblem p = problem(s.form().model());
  auto with = [&](const std::function<void(StageBeamLimits&)>& change) {
    StageBeamLimits lim;
    change(lim);
    return stage_beam(p, lim);
  };
  CHECK(with([](StageBeamLimits&) {}).recognised);
  for (const auto& change : std::vector<std::function<void(StageBeamLimits&)>>{
           [&](StageBeamLimits& l) { l.max_cols = p.num_cols() - 1; }, [&](StageBeamLimits& l) { l.max_rows = p.num_rows() - 1; },
           [&](StageBeamLimits& l) { l.max_nnz = p.A.nnz() - 1; }}) {
    const StageBeamReport r = with(change);
    CHECK(!r.recognised);
    CHECK(r.early);
    CHECK_EQ(r.scan_work, 0LL);  // the sizes alone
    CHECK_EQ(r.scratch_bytes, 0LL);
  }
  for (const auto& change : std::vector<std::function<void(StageBeamLimits&)>>{
           [](StageBeamLimits& l) { l.max_components = 7; }, [](StageBeamLimits& l) { l.min_components = 9; },
           [](StageBeamLimits& l) { l.max_layers = 5; }, [](StageBeamLimits& l) { l.min_layers = 7; },
           [](StageBeamLimits& l) { l.max_actions = 11; }, [](StageBeamLimits& l) { l.min_actions = 13; }}) {
    const StageBeamReport r = with(change);
    CHECK(!r.recognised);
    CHECK(r.early);
    CHECK_EQ(r.scratch_bytes, 0LL);
  }
  // The largest state and number of layers: 64 components, the top bit too, through 63 stages.
  System big;
  big.n = 64;
  big.start.assign(64, 0);
  big.start[0] = 1;
  for (int t = 0; t < 63; ++t) {
    std::vector<int> d(64, 0), e(64, 0);
    d[static_cast<size_t>(t)] = -1, d[static_cast<size_t>(t) + 1] = 1;
    e[63] = -1, e[0] = 1;
    big.stage.push_back({d, e});
  }
  Form f = big.form();
  const StageBeamReport r = stage_beam(problem(f.model()));
  CHECK(r.recognised);
  REQUIRE(!r.x.empty());
  CHECK(big.is_replay(f, r.x));
  CHECK_EQ(r.x[static_cast<size_t>(big.state(63, 63))], 1.0);
}

// A beam too small for the sequence gives no point, and no verdict: the solve finds the optimum all the same.
TEST(stage_beam_too_small_proves_nothing) {
  const System s = dead_end();
  REQUIRE(s.enumerate().good > 0);
  const Model m = s.form().model();
  StageBeamLimits lim;
  lim.width = 1, lim.rank = false;
  const StageBeamReport narrow = stage_beam(problem(m), lim);
  CHECK(narrow.recognised);
  CHECK(narrow.x.empty());
  CHECK_EQ(narrow.depth, 1);
  CHECK_EQ(narrow.dropped, 1LL);
  lim.rank = true;  // the state that allows more is kept
  CHECK(!stage_beam(problem(m), lim).x.empty());
  // Found by the default width or not, the answer is the optimum.
  int lost = 0;
  for (unsigned seed = 1; seed <= 6; ++seed) {
    System q = planted(seed + 40, 10, 8, 16, false);
    // The only last state allowed: the planted one's. The beam keeps other sequences to other states.
    ModeScope mode(1);
    const StageBeamCounts c0 = stage_beam_counts();
    stage_beam_hooks().constructed = [&](std::vector<double>& x) { x[0] = 1.0 - x[0]; };  // every sequence refused
    const SolveResult r = solve(q.form().model(), quiet());
    const StageBeamCounts c = minus(stage_beam_counts(), c0);
    lost += c.recognised == 1 && c.points == 0 && c.finals > 0 && c.misses == c.finals;
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, 1.0, 1e-9);
  }
  CHECK_EQ(lost, 6);
}

// The limits: of the pairs, of the checks, and the solve's at every poll.
TEST(stage_beam_limits) {
  System s = planted(11, 20, 18, 48, false);
  add_jump_rows(s);
  const MipProblem p = problem(s.form().model());
  const StageBeamReport all = stage_beam(p);
  REQUIRE(!all.x.empty());
  CHECK(all.narrowed > 0);
  StageBeamLimits lim;
  lim.max_tests = all.tests;
  CHECK(stage_beam(p, lim).x == all.x);
  for (const long long tests : {0LL, 47LL, 48LL, 1000LL, all.tests / 2, all.tests - 1}) {
    lim.max_tests = tests;
    const StageBeamReport r = stage_beam(p, lim);
    CHECK(r.recognised);
    CHECK(r.exhausted);
    CHECK(r.x.empty());
    CHECK(r.tests <= tests);
  }
  lim = {}, lim.max_check_work = 100;
  StageBeamReport r = stage_beam(p, lim);
  CHECK(r.exhausted && r.x.empty());
  CHECK_EQ(r.tried, 0LL);
  int polls = 0;
  lim = {}, lim.stop = [&](long long) { return ++polls, false; };
  CHECK(stage_beam(p, lim).x == all.x);
  REQUIRE(polls > 3);
  for (int at = 1; at <= polls; ++at) {
    int k = 0;
    long long last = 0;
    lim.stop = [&](long long work) {
      CHECK(work > last);
      CHECK(work <= last + all.scan_work + 4096 + 20000);
      last = work;
      return ++k >= at;
    };
    r = stage_beam(p, lim);
    CHECK_EQ(k, at);  // not asked again: it gave up at once
    CHECK(r.x.empty());
    CHECK(r.reason != nullptr);
    CHECK(!r.exhausted);
  }
}

TEST(stage_beam_integer_check) {
  System s = planted(12, 8, 6, 12, true);
  add_jump_rows(s);
  const Model m = s.form().model();
  const MipProblem p = problem(m);
  const StageBeamReport r = stage_beam(p);
  REQUIRE(!r.x.empty());
  long long obj = 0;
  CHECK(integer_point_holds(p, r.x, &obj));
  CHECK_EQ(static_cast<double>(obj), r.objective);
  // Every single flip of a column breaks a row: an equation has each of them.
  for (Index j = 0; j < p.num_cols(); ++j) {
    std::vector<double> x = r.x;
    x[static_cast<size_t>(j)] = 1.0 - x[static_cast<size_t>(j)];
    CHECK(m.violation(x).max() > 0.0);
    CHECK(!integer_point_holds(p, x, &obj));
    CHECK(candidate_fault(p, x, r.objective) != nullptr);
    for (const double v : {0.5, std::nan(""), kInf, -1.0, 2.0}) {
      x[static_cast<size_t>(j)] = v;
      CHECK(!integer_point_holds(p, x, &obj));
      CHECK(candidate_fault(p, x, r.objective) != nullptr);
    }
  }
  CHECK(candidate_fault(p, r.x, r.objective) == nullptr);
  CHECK(candidate_fault(p, r.x, r.objective - 1) != nullptr);
  CHECK(candidate_fault(p, std::vector<double>(3, 0.0), r.objective) != nullptr);
  CHECK(!integer_point_holds(p, std::vector<double>(3, 0.0), &obj));
  // Sums that would leave 64 bits are refused, not wrapped.
  ModelBuilder b;
  const Index row = b.add_row("r", -kInf, 5);
  for (int k = 0; k < 8; ++k) b.add_coef(row, b.add_col("x" + std::to_string(k), 0, 0, 4e6, VarType::Integer), 1e12);
  const MipProblem big = problem(b.build());
  CHECK(!integer_point_holds(big, std::vector<double>(8, 4e6), &obj));
  CHECK(integer_point_holds(big, std::vector<double>(8, 0.0), &obj));
}

// The solves with the switch off and on agree with the enumeration, also where the beam misses the sequences that hold the
// side rows, where there are none and where no sequence is legal. MILP_FUZZ_ITERS / MILP_FUZZ_SEED: longer runs.
TEST(stage_beam_solves_match_the_enumeration) {
  const char* it_env = std::getenv("MILP_FUZZ_ITERS");
  const char* seed_env = std::getenv("MILP_FUZZ_SEED");
  const int iters = it_env ? std::atoi(it_env) : milp_test::sanitized_count(200, 5);
  std::mt19937 rng(seed_env ? static_cast<unsigned>(std::atoi(seed_env)) : 7333u);
  const StageBeamCounts all0 = stage_beam_counts();
  int infeasible = 0, missed = 0;
  for (int t = 0; t < iters; ++t) {
    const System s = random_system(rng, t % 4 != 0);
    Form f = s.form();
    shuffle_form(f, rng);
    const Model m = f.model();
    const System::Count all = s.enumerate();
    infeasible += all.good == 0;
    for (int mode = 0; mode <= 1; ++mode) {
      ModeScope scope(mode);
      const StageBeamCounts c0 = stage_beam_counts();
      SolverParams sp = quiet();
      sp.presolve = t % 3 != 1;
      const SolveResult r = solve(m, sp);
      const StageBeamCounts c = minus(stage_beam_counts(), c0);
      CHECK_EQ(c.scans, static_cast<long long>(mode));
      CHECK_EQ(c.recognised, static_cast<long long>(mode));
      CHECK(c.accepted + c.refused + c.lost <= c.points);  // fewer: presolve solved the model
      missed += mode == 1 && all.good > 0 && c.points == 0;
      if (all.good == 0) {
        CHECK_EQ(c.points, 0LL);
        CHECK(r.status == Status::Infeasible);
      } else {
        CHECK(r.status == Status::Optimal);
        REQUIRE(r.has_solution);
        CHECK_NEAR(r.objective, static_cast<double>(all.objective), 1e-9);
        CHECK(m.violation(r.x).max() <= 1e-6);
      }
    }
  }
  const StageBeamCounts all = minus(stage_beam_counts(), all0);
  if (it_env) {
    std::printf("  %d models, %d infeasible, %d feasible ones missed; %lld scans, %lld recognised, %lld sequences, %lld "
                "refused by side rows, %lld points offered: %lld lost, %lld not taken, %lld taken\n",
                iters, infeasible, missed, all.scans, all.recognised, all.finals, all.misses, all.points, all.lost,
                all.refused, all.accepted);
  }
  CHECK(all.accepted > 0);
  CHECK(infeasible > 0);
}

// Nothing set is 1 (T-0898). The environment is read once per process; tests/cli/test_regressions.py has the solves with
// nothing set and with 0 (test_detector_line_of_stage_beam).
TEST(stage_beam_default) {
  const char* v = std::getenv("MILP_STAGE_BEAM");
  if (v && *v) return;  // run with the switch set
  CHECK_EQ(stage_beam_mode(), 1);
  const Model m = searching(3).form().model();
  const StageBeamCounts c0 = stage_beam_counts();
  const SolveResult r = solve(m, quiet());
  const StageBeamCounts c = minus(stage_beam_counts(), c0);
  CHECK(c.scans == 1 && c.recognised == 1 && c.points == 1 && c.accepted == 1);
  CHECK(r.status == Status::Optimal);
  ModeScope scope(1);
  const SolveResult set = solve(m, quiet());
  CHECK(r.status == set.status && r.objective == set.objective && r.bound == set.bound && r.x == set.x);
  CHECK(r.stats.nodes == set.stats.nodes && r.stats.work == set.stats.work);
}

// A corrupted point, whether refused against the model or lost in the searched problem, leaves the solve as without the
// switch: no cutoff, no fixing.
TEST(stage_beam_corrupted_points_change_nothing) {
  const System s = searching(3);
  const Model m = s.form().model();
  SolveResult off;
  {
    ModeScope scope(0);
    off = solve(m, quiet());
    REQUIRE(off.status == Status::Optimal);
    // The search's own point is another one, so taking the beam's would show.
    CHECK(off.x != stage_beam(problem(m)).x);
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
      [](std::vector<double>& x) { std::fill(x.begin(), x.end(), 0.0); },  // an objective of 0, below the optimum
      [](std::vector<double>& x) { *std::find(x.begin(), x.end(), 1.0) = 0.0; },
      [](std::vector<double>& x) { *std::find(x.rbegin(), x.rend(), 1.0) = 0.0; },  // no action in the last stage
      [](std::vector<double>& x) { *std::find(x.begin(), x.end(), 1.0) = 0.5; },
      [](std::vector<double>& x) { *std::find(x.begin(), x.end(), 1.0) = std::nan(""); },
      [](std::vector<double>& x) { *std::find(x.begin(), x.end(), 0.0) = 1.0; },
      [](std::vector<double>& x) { x.pop_back(); },
  };
  for (size_t k = 0; k < corrupt.size(); ++k) {
    for (int where = 0; where < 2; ++where) {
      ModeScope scope(1);
      (where == 0 ? stage_beam_hooks().constructed : stage_beam_hooks().projected) = corrupt[k];
      const StageBeamCounts c0 = stage_beam_counts();
      const SolveResult r = solve(m, quiet());
      const StageBeamCounts c = minus(stage_beam_counts(), c0);
      same(r);
      CHECK_EQ(c.scans, 1LL);
      CHECK_EQ(c.accepted, 0LL);
      CHECK_EQ(c.refused, 0LL);
      CHECK_EQ(c.misses > 0, where == 0);
      CHECK_EQ(c.points, where == 0 ? 0LL : 1LL);
      CHECK_EQ(c.lost, where == 0 ? 0LL : 1LL);
    }
  }
  // The point itself is taken.
  ModeScope scope(1);
  const StageBeamCounts c0 = stage_beam_counts();
  const SolveResult r = solve(m, quiet());
  const StageBeamCounts c = minus(stage_beam_counts(), c0);
  CHECK_EQ(c.points, 1LL);
  CHECK_EQ(c.accepted, 1LL);
  CHECK(r.status == Status::Optimal);
  CHECK_EQ(r.objective, off.objective);
}

// The same on the search itself: a candidate that does not hold, with claims below the optimum, and a good one with a
// wrong claim.
TEST(stage_beam_candidate_sets_no_cutoff) {
  for (const unsigned seed : {3u, 8u}) {
    const MipProblem p = problem(searching(seed).form().model());
    const StageBeamReport beam = stage_beam(p);
    REQUIRE(!beam.x.empty());
    Logger log(0);
    auto run = [&](const std::vector<double>& x, double obj) {
      Timer timer;
      SearchOptions o;
      o.candidate = x;
      o.candidate_objective = obj;
      o.candidate_origin = &kStageBeamOrigin;
      return branch_and_bound(p, quiet(), log, timer, o);
    };
    const MipResult off = run({}, kInf);
    REQUIRE(off.status == Status::Optimal);
    CHECK(off.x != beam.x);
    // The control: a cutoff below the optimum does change this search, which then ends without a point.
    {
      Timer timer;
      SearchOptions o;
      o.cutoff = off.objective - 0.5;
      const MipResult cut = branch_and_bound(p, quiet(), log, timer, o);
      CHECK(cut.status != off.status);
      CHECK(cut.x.empty());
    }
    auto same = [&](const MipResult& r) {
      CHECK(r.status == off.status);
      CHECK_EQ(r.objective, off.objective);
      CHECK_EQ(r.bound, off.bound);
      CHECK_EQ(r.nodes, off.nodes);
      CHECK_EQ(r.lp_iterations, off.lp_iterations);
      CHECK(r.x == off.x);
    };
    std::vector<double> bad = beam.x;
    *std::find(bad.rbegin(), bad.rend(), 1.0) = 0.0;
    for (const double obj : {p.objective(bad), off.objective - 1, off.objective, -1e9}) same(run(bad, obj));
    same(run(beam.x, beam.objective - 1));
    const MipResult good = run(beam.x, beam.objective);
    CHECK(good.status == Status::Optimal);
    CHECK_EQ(good.objective, off.objective);
  }
}

// Equal columns: presolve keeps one of them and fixes the others at 0. The point takes the one that stays, else it would
// be lost.
TEST(stage_beam_point_survives_equal_columns) {
  for (int copies = 2; copies <= 3; ++copies) {
    System s = searching(4);
    for (auto& acts : s.stage) {
      const auto once = acts;
      for (int k = 1; k < copies; ++k) acts.insert(acts.end(), once.begin(), once.end());
    }
    ModeScope scope(1);
    const StageBeamCounts c0 = stage_beam_counts();
    const SolveResult r = solve(s.form().model(), quiet());
    const StageBeamCounts c = minus(stage_beam_counts(), c0);
    CHECK(r.status == Status::Optimal);
    CHECK_EQ(c.points, 1LL);
    CHECK_EQ(c.lost, 0LL);
    CHECK_EQ(c.accepted, 1LL);
  }
}

// Where it does not run: a user start, several objectives, logical constraints; and at the limits.
TEST(stage_beam_runs_once_on_the_callers_model) {
  const System s = searching(5);
  const Model m = s.form().model();
  ModeScope scope(1);
  auto counted = [&](const Model& model, const SolverParams& sp, const std::vector<double>& start) {
    const StageBeamCounts c0 = stage_beam_counts();
    const SolveResult r = solve(model, sp, start);
    CHECK(!r.has_solution || model.violation(r.x).max() <= 1e-6);
    return minus(stage_beam_counts(), c0);
  };
  StageBeamCounts c = counted(m, quiet(), {});
  CHECK_EQ(c.scans, 1LL);
  CHECK_EQ(c.points, 1LL);
  const std::vector<double> point = stage_beam(problem(m)).x;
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
  // Without presolve the search of the model itself gets it, once.
  SolverParams sp = quiet();
  sp.presolve = false;
  c = counted(m, sp, {});
  CHECK_EQ(c.scans, 1LL);
  CHECK_EQ(c.accepted, 1LL);
  // Nothing left of a limit: no point, and no harm.
  sp = quiet();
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
TEST(stage_beam_point_reaches_the_callback) {
  const System s = searching(7);
  Form f = s.form();
  std::mt19937 rng(1);
  shuffle_form(f, rng);
  const Model m = f.model();
  ModeScope scope(1);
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
  CHECK(r.has_solution);
  CHECK(calls > 0);
  CHECK_EQ(first, stage_beam(problem(m)).objective);
  CHECK_EQ(r.objective, first);
  CHECK(s.is_replay(f, r.x));
}
