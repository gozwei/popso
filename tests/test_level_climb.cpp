// MILP_LEVEL_CLIMB (T-1363, on by default since T-1389, at 2 (T-1403) since T-1422; Search::level_climb, solver.cpp's
// level_solver): the objective levels at the tree's bound asked as problems of their own. An empty level raises the
// bound, so a wrong "empty" is a wrong answer.
//
// The first tests call the search alone with a level_solve of their own, which answers what the test wants: what the search
// makes of each answer, right or wrong. The others are whole solves: limits, where no climb may be, and two enumerations
// against every point of small models. MILP_NO_RESTART (read once a process) and --symmetry off:
// tests/cli/test_regressions.py, test_level_climb_switched_off.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Colouring a graph without triangles that needs k colours all the same (Mycielski's; k = 5: 23 vertices, k = 6: 47), with
// k + 1 at hand: the fewest used, or the most left over. The LP's bound is 2 colours and hardly moves in the tree, so the
// levels from there to k - 1 are empty and the bound stands. A colour is worth step.
struct Kind {
  bool fewest;
  double step, offset;
};
// As it is; a step of 5 and an offset; a maximisation with both.
constexpr Kind kKinds[] = {{true, 1.0, 0.0}, {true, 5.0, 7.5}, {false, 2.0, -3.25}};

Model colouring(int k, const Kind& kind) {
  int n = 2;
  std::vector<std::pair<int, int>> edges = {{0, 1}};
  for (int c = 2; c < k; ++c) {
    std::vector<std::pair<int, int>> next = edges;
    for (const auto& [u, v] : edges) next.push_back({u, n + v}), next.push_back({v, n + u});
    for (int u = 0; u < n; ++u) next.push_back({n + u, 2 * n});
    edges = std::move(next), n = 2 * n + 1;
  }
  ModelBuilder b;
  // Column c: colour c is used (fewest) or left over.
  for (int c = 0; c <= k; ++c) b.add_col("c" + std::to_string(c), kind.step, 0.0, 1.0, VarType::Integer);
  const auto x = [k](int u, int c) { return static_cast<Index>((u + 1) * (k + 1) + c); };
  for (int u = 0; u < n; ++u) {
    const Index r = b.add_row("v" + std::to_string(u), 1.0, 1.0);
    for (int c = 0; c <= k; ++c) {
      b.add_col("x" + std::to_string(u) + "_" + std::to_string(c), 0.0, 0.0, 1.0, VarType::Integer);
      b.add_coef(r, x(u, c), 1.0);
    }
  }
  for (const auto& [u, v] : edges) {
    for (int c = 0; c <= k; ++c) {
      const Index r = b.add_row("e" + std::to_string(u) + "_" + std::to_string(v) + "_" + std::to_string(c), -kInf,
                                kind.fewest ? 0.0 : 1.0);
      b.add_coef(r, x(u, c), 1.0), b.add_coef(r, x(v, c), 1.0), b.add_coef(r, c, kind.fewest ? -1.0 : 1.0);
    }
  }
  Model m = b.build();
  m.obj_offset = kind.offset;
  if (!kind.fewest) m.sense = ObjSense::Maximize;
  return m;
}

// The objective with that many of the k + 1 colours used: the model's, and the search's own (minimised).
double worth(int k, const Kind& kind, int used) {
  return (kind.fewest ? used : k + 1 - used) * kind.step + kind.offset;
}
double value(int k, const Kind& kind, int used) { return (kind.fewest ? 1.0 : -1.0) * worth(k, kind, used); }

// Eighteen jobs for three machines, the longest load least; the bound is the mean load. The jobs by sixes: 7,552 each, so
// their mean is reached. Column 0 is the longest load, 1 + 18 i + j job j on machine i. A job takes scale times its length,
// the first one plus more than that.
constexpr int kJobs[] = {1845, 1639, 1124, 868, 1263, 813, 991, 841, 1759, 932, 748, 2281,
                         516, 943, 513, 1340, 1802, 2438};
Model machines(int scale, int plus) {
  ModelBuilder b;
  const Index t = b.add_col("t", 1.0, 0.0, 3 * 7552.0 * scale + plus, VarType::Integer);
  std::vector<Index> once;
  for (int w : kJobs) once.push_back(b.add_row("job" + std::to_string(once.size()) + "_" + std::to_string(w), 1.0, 1.0));
  for (int i = 0; i < 3; ++i) {
    const Index r = b.add_row("load" + std::to_string(i), -kInf, 0.0);
    b.add_coef(r, t, -1.0);
    for (size_t j = 0; j < once.size(); ++j) {
      const Index x = b.add_col("x" + std::to_string(i) + "_" + std::to_string(j), 0.0, 0.0, 1.0, VarType::Integer);
      b.add_coef(r, x, kJobs[j] * scale + (j == 0 ? plus : 0)), b.add_coef(once[j], x, 1.0);
    }
  }
  return b.build();
}

LevelClimbCounts since(const LevelClimbCounts& a) {
  const LevelClimbCounts b = level_climb_counts();
  LevelClimbCounts d;
  d.due = b.due - a.due, d.left = b.left - a.left, d.climbs = b.climbs - a.climbs, d.solves = b.solves - a.solves;
  d.empty = b.empty - a.empty, d.points = b.points - a.points, d.refused = b.refused - a.refused;
  d.stopped = b.stopped - a.stopped, d.overtaken = b.overtaken - a.overtaken, d.raised = b.raised - a.raised;
  d.given_up = b.given_up - a.given_up;
  return d;
}

void print(const char* what, const LevelClimbCounts& c) {
  std::printf("  %s: %lld due (%lld left), %lld climbs, %lld solves; %lld empty, %lld points, %lld refused, %lld stopped, %lld "
              "overtaken; bound raised %lld times; %lld given up\n", what, c.due, c.left, c.climbs, c.solves, c.empty, c.points,
              c.refused, c.stopped, c.overtaken, c.raised, c.given_up);
}

bool near(double a, double b) { return std::abs(a - b) <= 1e-6 * std::max(1.0, std::abs(b)); }

// Whole solves whose first climb comes at the tree's first poll, whatever the level's cutoff fixes, behind a root that finds
// and cuts little: it would solve these small models by itself.
class Early {
 public:
  Early() {
    env_.set("MILP_LEVEL_CLIMB", "1").set("MILP_LEVEL_DELAY", "0").set("MILP_RESTART_FRAC", "0").set("MILP_RESTART_MIN", "0");
    env_.set("MILP_MAX_RESTARTS", "0").set("MILP_NO_CUTS", "1").set("MILP_NO_FP", "1").set("MILP_ROOT_SB", "0");
    for (OnceSwitch s : {OnceSwitch::NoDive, OnceSwitch::NoFj, OnceSwitch::NoLocalSearch, OnceSwitch::NoNodeCuts,
                         OnceSwitch::NoRootLns, OnceSwitch::NoSubMip}) {
      once_.set(s, 1.0);
    }
    once_.set(OnceSwitch::Lmip, 0.0);
  }
  milp_test::ScopedEnv& env() { return env_; }

 private:
  milp_test::ScopedEnv env_;
  milp_test::ScopedSwitch once_;
};

using LevelSolve = std::function<MipResult(const MipResult&, const LevelRequest&)>;

// The search alone, with a root that finds and cuts nothing, and `answer` as its level_solve (none: no climb).
struct Alone {
  explicit Alone(const Model& m) {
    CHECK(MipProblem::from_model(m, &q));
    params.verbosity = 0;
    params.threads = 1;
    params.deterministic = true;
    params.time_limit = 60.0;
    params.mem_limit_mb = milp_test::kTestMemLimitMb;
    params.mip_rel_gap = 0.0;
    opts.root_cuts = opts.root_heuristics = opts.feasibility_jump = false;
    opts.restart_frac = 0.0, opts.restart_min_cols = 0;
    opts.check_resident = false;
  }
  MipResult run(LevelSolve answer = nullptr) {
    const milp_test::ScopedEnv env("MILP_LEVEL_DELAY", "0");
    const milp_test::ScopedObjStep step(1);  // a step of whole costs too, which the default leaves to presolve
    SearchOptions o = opts;
    o.level_solve = std::move(answer);
    Logger log(params.verbosity);
    Timer timer;
    return branch_and_bound(q, params, log, timer, o);
  }
  MipProblem q;
  SolverParams params;
  SearchOptions opts;
};

MipResult says(Status s) {
  MipResult r;
  r.status = s;
  return r;
}

SolverParams exact(bool deterministic, int threads) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  p.mip_rel_gap = 0.0;
  p.deterministic = deterministic;
  return p;
}

}  // namespace

// One empty level, then nothing learned any more: the bound one step above the level where the search without climbs
// stands. The cutoff asked lies half a step above the level.
TEST(level_climb_empty_level_raises_the_bound_one_step) {
  for (const Kind& k : kKinds) {
    for (const bool det : {true, false}) {
      Alone a(colouring(5, k));
      a.params.node_limit = 6;
      a.params.deterministic = det;
      const MipResult off = a.run();
      const LevelClimbCounts c0 = level_climb_counts();
      std::vector<double> asked;
      const MipResult on = a.run([&](const MipResult&, const LevelRequest& ask) {
        asked.push_back(ask.cutoff);
        return says(asked.size() == 1 ? Status::Infeasible : Status::Unknown);
      });
      const LevelClimbCounts c = since(c0);
      const double level = off.bound;
      const bool ok = CHECK(!asked.empty() && near(asked[0], level + 0.5 * k.step)) &
                      CHECK(c.empty == 1 && c.raised == 1 && c.stopped == static_cast<long long>(asked.size()) - 1) &
                      CHECK(off.status == Status::NodeLimit && on.status == Status::NodeLimit) &
                      CHECK(near(level, value(5, k, 3)) && near(on.bound, value(5, k, 4))) &
                      CHECK(off.level_floor == -kInf && near(on.level_floor, value(5, k, 4)));
      if (!ok) {
        std::printf("  step %g, %s: off %s bound %.10g, on %s bound %.10g floor %.10g\n", k.step, det ? "rounds" : "free",
                    to_string(off.status), off.bound, to_string(on.status), on.bound, on.level_floor);
        print("climbs", c);
      }
    }
  }
}

// A level_solve that calls every level empty, right or wrong: only levels below the incumbent are asked, and the bound ends
// at the incumbent, not past it. The same with the caller's cutoff in place of an incumbent.
TEST(level_climb_never_past_the_incumbent) {
  for (const Kind& k : kKinds) {
    for (const bool det : {true, false}) {
      Alone a(colouring(5, k));
      a.params.deterministic = det;
      double best = kInf, last = kInf;
      a.opts.on_incumbent = [&](const std::vector<double>& x, double) { best = std::min(best, a.q.objective(x)); };
      int asked = 0;
      const auto empty = [&](const MipResult&, const LevelRequest& ask) {
        ++asked;
        CHECK(ask.cutoff < std::min(best, last));
        return says(Status::Infeasible);
      };
      const MipResult r = a.run(empty);
      CHECK(asked > 0);
      CHECK(r.status == Status::Optimal && near(r.objective, best) && near(r.bound, best));

      a.opts.cutoff = last = value(5, k, 5) - 0.3 * k.step;
      best = kInf, asked = 0;
      const MipResult none = a.run(empty);
      CHECK(asked > 0);
      if (!CHECK(none.status == Status::Infeasible && !none.has_solution)) {
        std::printf("  step %g: %s, bound %.10g\n", k.step, to_string(none.status), none.bound);
      }
    }
  }
}

// Presolve can solve a level outright and gives its optimum, above the cutoff: empty, and the point is still offered. An
// optimum that is one within a gap only, with a bound below the cutoff, proves nothing.
TEST(level_climb_optimum_above_the_cutoff_is_empty) {
  for (const Kind& k : kKinds) {
    Alone a(colouring(5, k));
    const double optimum = value(5, k, 5);
    MipResult solved = says(Status::Optimal);
    solved.has_solution = true;
    // Mycielski's own colouring: the copy of a vertex has its colour, the new vertex a new one.
    std::vector<int> colour = {0, 1};
    for (int c = 2; c < 5; ++c) {
      const std::vector<int> copy = colour;
      colour.insert(colour.end(), copy.begin(), copy.end());
      colour.push_back(c);
    }
    solved.x.assign(static_cast<size_t>(a.q.num_cols()), 0.0);
    for (int c = 0; c <= 5; ++c) solved.x[static_cast<size_t>(c)] = (c < 5) == k.fewest ? 1.0 : 0.0;
    for (size_t u = 0; u < colour.size(); ++u) solved.x[(u + 1) * 6 + static_cast<size_t>(colour[u])] = 1.0;
    solved.objective = solved.bound = a.q.objective(solved.x);
    CHECK(near(solved.objective, optimum) && a.q.max_violation(solved.x) <= 1e-9);
    LevelClimbCounts c0 = level_climb_counts();
    MipResult r = a.run([&](const MipResult&, const LevelRequest& ask) {
      CHECK(ask.cutoff < optimum);
      return solved;
    });
    LevelClimbCounts c = since(c0);
    CHECK(c.empty > 0 && c.raised == c.empty && c.solves == c.empty && c.stopped == 0);
    CHECK(r.status == Status::Optimal && near(r.objective, optimum) && near(r.bound, optimum) && r.nodes < 20);

    MipResult loose = solved;
    loose.bound = value(5, k, 2);
    a.params.node_limit = 6;
    c0 = level_climb_counts();
    r = a.run([&](const MipResult&, const LevelRequest&) { return loose; });
    c = since(c0);
    CHECK(c.solves > 0 && c.stopped == c.solves && c.empty == 0 && c.raised == 0);
    CHECK(near(r.bound, value(5, k, 3)) && r.has_solution && near(r.objective, optimum));
  }
}

// A point that is none of the problem (it breaks a row): refused, and no verdict on the level.
TEST(level_climb_refused_point_says_nothing) {
  const Kind k = kKinds[0];
  Alone a(colouring(5, k));
  a.params.node_limit = 6;
  const LevelClimbCounts c0 = level_climb_counts();
  const MipResult r = a.run([&](const MipResult&, const LevelRequest& ask) {
    MipResult s = says(Status::Optimal);
    s.has_solution = true;
    s.x.assign(static_cast<size_t>(a.q.num_cols()), 0.0);
    s.objective = s.bound = a.q.objective(s.x);
    CHECK(s.objective < ask.cutoff);
    return s;
  });
  const LevelClimbCounts c = since(c0);
  CHECK(c.refused > 0 && c.points == 0 && c.empty == 0 && c.raised == 0);
  CHECK(r.status == Status::NodeLimit && near(r.bound, value(5, k, 3)));
  CHECK(!r.has_solution || r.objective >= value(5, k, 5) - 1e-6);
}

// MILP_LEVEL_CLIMB=2 (T-1403): no climb more once more climbs were in vain than not. The answers by the letter, a climb each:
// v learns nothing, e closes a level first; after the last letter every climb is in vain. With 1 the climbs go on.
// Not deterministic, the budgets are far below a millisecond and may be gone before a level is asked: in vain too, so only
// the scripts that begin in vain.
TEST(level_climb_given_up_when_more_were_in_vain) {
  const milp_test::ScopedEnv small("MILP_LEVEL_WORK", "0.01");
  struct Case {
    const char* climbs;
    long long made;  // with 2
  };
  for (const Case& t : {Case{"v", 1}, Case{"ve", 1}, Case{"e", 3}, Case{"eve", 5}, Case{"ee", 5}}) {
    const std::string script = t.climbs;
    const int k = script.find('e') == script.rfind('e') ? 5 : 6;  // two levels to close: the greater graph
    for (const bool det : {true, false}) {
      if (!det && script[0] != 'v') continue;
      for (const bool two : {false, true}) {
        const milp_test::ScopedEnv env("MILP_LEVEL_CLIMB", two ? "2" : "1");
        Alone a(colouring(k, kKinds[0]));
        a.params.deterministic = det;
        a.params.node_limit = 40;
        const LevelClimbCounts c0 = level_climb_counts();
        long long climb = 0;
        bool closed = false;
        const MipResult r = a.run([&](const MipResult&, const LevelRequest&) {
          const LevelClimbCounts c = since(c0);
          if (c.climbs != climb) climb = c.climbs, closed = false;
          const size_t i = static_cast<size_t>(climb - 1);
          if (closed || i >= script.size() || script[i] == 'v') return says(Status::Unknown);
          closed = true;
          return says(Status::Infeasible);
        });
        const LevelClimbCounts c = since(c0);
        if (!CHECK(two ? c.climbs == t.made && c.given_up == 1 : c.climbs > t.made && c.given_up == 0) |
            !CHECK(r.status == Status::NodeLimit && r.bound <= value(k, kKinds[0], k) + 1e-6)) {
          std::printf("  %s, %s, value %d: %s\n", t.climbs, det ? "rounds" : "free", two ? 2 : 1, to_string(r.status));
          print("climbs", c);
        }
      }
    }
  }
}

// A point counts like a level closed. The jobs times 15 and one more for the first: the mean load is 113,285, the best split
// the sixes', 113,295. The first climb closes the values up to 6 above the mean and stops at the next 8 at once, the second
// asks 4 of them and gets the split, then stops below it, and the three after it are in vain.
TEST(level_climb_point_counts_for_the_next_climbs) {
  const milp_test::ScopedEnv small("MILP_LEVEL_WORK", "0.2"), env("MILP_LEVEL_CLIMB", "2");
  Alone a(machines(15, 15));
  a.params.node_limit = 5000;
  std::vector<double> split(static_cast<size_t>(a.q.num_cols()), 0.0);
  split[0] = 113295.0;
  for (size_t j = 0; j < 18; ++j) split[1 + 18 * (j / 6) + j] = 1.0;
  CHECK(a.q.max_violation(split) <= 1e-9);
  const LevelClimbCounts c0 = level_climb_counts();
  std::vector<double> asked;
  const MipResult r = a.run([&](const MipResult&, const LevelRequest& ask) {
    asked.push_back(ask.cutoff - 113285.0);
    if (asked.size() <= 3) return says(Status::Infeasible);
    MipResult s = says(asked.size() == 5 ? Status::Optimal : Status::Unknown);
    if (asked.size() == 5) s.has_solution = true, s.x = split, s.objective = s.bound = a.q.objective(split);
    return s;
  });
  const LevelClimbCounts c = since(c0);
  const std::vector<double> first = {0.5, 2.5, 6.5, 14.5, 10.5, 8.5};
  const bool as_told = asked.size() >= first.size() && std::equal(first.begin(), first.end(), asked.begin());
  if (!CHECK(as_told && c.points == 1 && c.climbs == 5 && c.given_up == 1) |
      !CHECK(r.status == Status::NodeLimit && near(r.objective, 113295.0) && near(r.bound, 113292.0))) {
    std::printf("  %s, objective %.10g, bound %.10g; asked", to_string(r.status), r.objective, r.bound);
    for (double v : asked) std::printf(" %g", v);
    std::printf("\n");
    print("climbs", c);
  }
}

// While worker 0 asks the level of the bound, the other worker finds a point there: the "empty" that comes back
// contradicts it and is not used. On the jobs for three machines some split reaches the bound, which takes the other worker
// some hundred nodes. Should it be there before the first level is asked, the solve is done again.
TEST(level_climb_overtaken_by_another_worker) {
  Alone a(machines(1, 0));
  a.params.deterministic = false;
  a.params.threads = 2;
  std::atomic<double> best;
  a.opts.on_incumbent = [&](const std::vector<double>& x, double) { best = std::min(best.load(), a.q.objective(x)); };
  int asked = 0;
  for (int time = 0; time < 5 && asked == 0; ++time) {
    best = kInf;
    const LevelClimbCounts c0 = level_climb_counts();
    const MipResult s = a.run([&](const MipResult&, const LevelRequest& ask) {
      ++asked;
      const auto t0 = std::chrono::steady_clock::now();
      while (best.load() > ask.cutoff && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(40)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      return says(Status::Infeasible);
    });
    const LevelClimbCounts c = since(c0);
    if (!CHECK(c.overtaken == asked && c.raised == 0 && asked <= 1)) print("overtaken", c);
    CHECK(s.status == Status::Optimal && near(s.objective, 7552.0) && near(s.bound, 7552.0));
  }
  CHECK(asked == 1);
}

// The bound that empty levels raised before a restart holds after it (SearchOptions::level_floor from
// MipResult::level_floor), and the levels asked go on from it.
TEST(level_climb_raised_bound_after_a_restart) {
  for (const Kind& k : kKinds) {
    Alone a(colouring(6, k));
    a.params.node_limit = 6;
    a.opts.level_floor = value(6, k, 4);
    a.opts.tree_restarts_done = 1;
    const MipResult off = a.run();
    CHECK(off.status == Status::NodeLimit && near(off.bound, value(6, k, 4)) && near(off.level_floor, value(6, k, 4)));
    std::vector<double> asked;
    const MipResult on = a.run([&](const MipResult&, const LevelRequest& ask) {
      asked.push_back(ask.cutoff);
      return says(asked.size() == 1 ? Status::Infeasible : Status::Unknown);
    });
    CHECK(!asked.empty() && near(asked[0], value(6, k, 4) + 0.5 * k.step));
    CHECK(near(on.bound, value(6, k, 5)) && near(on.level_floor, value(6, k, 5)));
  }
}

// The nodes of the levels' solves are the search's: they count for its node limit, each solve is given what is left, and a
// limit that they use up ends the search with the bound it has.
TEST(level_climb_nodes_count_for_the_node_limit) {
  const Kind k = kKinds[0];
  for (const bool det : {true, false}) {
    for (const int threads : {1, 2}) {
      Alone a(colouring(6, k));
      a.params.deterministic = det;
      a.params.threads = threads;
      a.params.node_limit = 60;
      long long given = 0;
      int asked = 0;
      const MipResult r = a.run([&](const MipResult&, const LevelRequest& ask) {
        ++asked;
        CHECK(ask.nodes > 0 && ask.nodes <= 60 - given);
        CHECK(ask.threads >= 1 && ask.threads <= threads);
        MipResult s = says(Status::NodeLimit);
        s.nodes = std::min(ask.nodes, 40LL);
        s.bound = 1000.0;  // nothing may be read from it
        given += s.nodes;
        return s;
      });
      const bool ok = CHECK(asked > 0 && r.status == Status::NodeLimit) & CHECK(r.nodes >= 60 && r.nodes >= given) &
                      CHECK(threads > 1 || r.nodes <= 64) & CHECK(r.bound <= value(6, k, 6) + 1e-6);
      if (!ok) {
        std::printf("  %d threads: %s, %lld nodes, %lld of them in %d levels, bound %.10g\n", threads, to_string(r.status),
                    r.nodes, given, asked, r.bound);
      }
    }
  }
}

// The time limit has passed when a level's solve comes back: a limit's answer, with the bound from before, whatever the
// solve says of its own. On a machine so slow that the limit passes before a level is asked: again with a longer one.
TEST(level_climb_time_limit_during_a_level) {
  const Kind k = kKinds[0];
  for (const bool det : {true, false}) {
    int asked = 0;
    for (double limit = 1.0; asked == 0 && limit < 100.0; limit *= 4.0) {
      Alone a(colouring(6, k));
      a.params.deterministic = det;
      a.params.time_limit = limit;
      const LevelClimbCounts c0 = level_climb_counts();
      const MipResult r = a.run([&](const MipResult&, const LevelRequest&) {
        ++asked;
        std::this_thread::sleep_for(std::chrono::duration<double>(limit));
        MipResult s = says(Status::TimeLimit);
        s.bound = 1000.0;
        return s;
      });
      CHECK(asked <= 1 && since(c0).raised == 0);
      CHECK(r.status == Status::TimeLimit && r.bound <= value(6, k, 6) + 1e-6);
    }
    CHECK(asked == 1);
  }
}

// The search's sub-MIPs ask no levels: one climb is due in all, and a level_solve is given the search's own columns.
TEST(level_climb_not_in_sub_mips) {
  const Kind k = kKinds[0];
  Alone a(colouring(5, k));
  a.opts.root_heuristics = true;
  const LevelClimbCounts c0 = level_climb_counts();
  bool own = true;
  const MipResult r = a.run([&](const MipResult& at, const LevelRequest&) {
    own = own && static_cast<Index>(at.restart_lb.size()) == a.q.num_cols();
    return says(Status::Unknown);
  });
  CHECK(r.status == Status::Optimal && near(r.objective, value(5, k, 5)));
  CHECK(own && since(c0).due == 1);
}

// Whole solves under limits, on the graph of 47 vertices (far out of reach): the status is the limit's, the bound holds, the
// levels' work and nodes are in the solve's. With several threads a node limit is passed by up to a round, as without
// climbs. Budgets of next to nothing: every level's solve is over before it began.
TEST(level_climb_limits_of_the_whole_solve) {
  const Kind k = kKinds[0];
  const Model m = colouring(6, k);
  const double optimum = worth(6, k, 6);
  const Early early;
  const auto sound = [&](const SolveResult& r) {
    return r.bound <= optimum + 1e-6 && (r.x.empty() || (r.objective >= optimum - 1e-6 && m.violation(r.x).max() <= 1e-6));
  };
  for (const int threads : {1, 2}) {
    LevelClimbCounts c0 = level_climb_counts();
    SolverParams p = exact(true, threads);
    p.node_limit = 100;
    SolveResult r = solve(m, p);
    LevelClimbCounts c = since(c0);
    if (!CHECK(r.status == Status::NodeLimit && sound(r) && c.solves > 0 && r.stats.nodes >= 100 &&
               r.stats.nodes < (threads == 1 ? 110 : 400))) {
      std::printf("  node limit, %d threads: %s, bound %.10g, %lld nodes\n", threads, to_string(r.status), r.bound, r.stats.nodes);
      print("climbs", c);
    }
    c0 = level_climb_counts();
    p.node_limit = -1;
    p.work_limit = 1e9;
    r = solve(m, p);
    c = since(c0);
    if (!CHECK(r.status == Status::IterationLimit && sound(r) && c.solves > 0 && static_cast<double>(r.stats.work) < 1.5e9)) {
      std::printf("  work limit, %d threads: %s, bound %.10g, work %lld\n", threads, to_string(r.status), r.bound, r.stats.work);
      print("climbs", c);
    }
    for (const double seconds : {0.0, 0.05, 0.5}) {
      p = exact(false, threads);
      p.time_limit = seconds;
      r = solve(m, p);
      if (!CHECK(r.status == Status::TimeLimit && sound(r))) {
        std::printf("  %.2f s, %d threads: %s, bound %.10g\n", seconds, threads, to_string(r.status), r.bound);
      }
    }
  }
  const Model small = colouring(5, k);
  const milp_test::ScopedEnv budget("MILP_LEVEL_WORK", "1e-9");
  for (const bool det : {true, false}) {
    const LevelClimbCounts c0 = level_climb_counts();
    const SolveResult r = solve(small, exact(det, 1));
    const LevelClimbCounts c = since(c0);
    CHECK(r.status == Status::Optimal && near(r.objective, worth(5, k, 5)) && near(r.bound, worth(5, k, 5)));
    if (!CHECK(c.climbs > 0)) print(det ? "no budget, deterministic" : "no budget", c);
  }
}

// An answer of a level's solve that postsolve discards (forced: MILP_DEBUG_DISCARD_RESTART, which takes the first
// restarted problem's, as a level's is) is no proof: nothing is raised, and the tree finds the optimum.
// That a kept answer proves a level empty is asserted in the deterministic half only. In the opportunistic one a level's
// budget is seconds, 3 times the root's and doubled per climb: the second climb had about 1.5 times what level 3 needs,
// and when it was stopped too the tree moved the bound before a third was due, so no level was empty (T-1372: 1 of 200
// calm runs on main, 2 of 16 with the process paused 60 ms at a time).
TEST(level_climb_discarded_answer_raises_nothing) {
  const Kind k = kKinds[0];
  const Model m = colouring(5, k);
  Early early;
  for (const bool det : {true, false}) {
    for (const bool discard : {false, true}) {
      early.env().set("MILP_DEBUG_DISCARD_RESTART", discard ? "1" : nullptr);
      const LevelClimbCounts c0 = level_climb_counts();
      const SolveResult r = solve(m, exact(det, 1));
      const LevelClimbCounts c = since(c0);
      const bool kept = c.solves > 0 && c.raised <= c.empty && (!det || c.empty > 0);
      if (!CHECK(discard ? c.solves > 0 && c.stopped == c.solves && c.empty == 0 && c.raised == 0 : kept)) {
        print(discard ? "discarded" : "kept", c);
      }
      CHECK(r.status == Status::Optimal && near(r.objective, worth(5, k, 5)) && near(r.bound, worth(5, k, 5)));
    }
  }
}

// Where no climb may be: the switch off or not set (the same solve to the work count), no presolve, a race, an objective
// with a continuous column. And on, where the same solve climbs.
TEST(level_climb_only_where_it_belongs) {
  const Kind k = kKinds[0];
  const Model m = colouring(5, k);
  const auto due = [&](const SolverParams& p, SolveResult* out = nullptr) {
    const LevelClimbCounts c0 = level_climb_counts();
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::Optimal && near(r.objective, worth(5, k, 5)) && near(r.bound, worth(5, k, 5)));
    if (out) *out = r;
    const LevelClimbCounts c = since(c0);
    CHECK(c.due > 0 || c.solves == 0);
    return c.due;
  };
  Early early;
  CHECK(due(exact(true, 1)) == 1);
  CHECK(due(exact(false, 2)) == 1);
  SolverParams p = exact(true, 1);
  p.presolve = false;
  CHECK(due(p) == 0);
  p = exact(false, 2);
  p.racing = 2;
  CHECK(due(p) == 0);
  {
    milp_test::ScopedEnv off("MILP_LEVEL_CLIMB", "0");
    SolveResult zero, unset;
    CHECK(due(exact(true, 2), &zero) == 0);
    off.set("MILP_LEVEL_CLIMB", nullptr);
    CHECK(due(exact(true, 2), &unset) == 1);  // on by default
    CHECK(near(zero.objective, unset.objective));
  }
  // A continuous column at a cost, at least a share of the vertices in each colour: the objective takes no step.
  ModelBuilder b;
  for (Index j = 0; j < m.num_cols(); ++j) b.add_col("x" + std::to_string(j), m.obj[j], 0.0, 1.0, VarType::Integer);
  const Index y = b.add_col("y", 0.01, 0.0, 10.0);
  for (Index i = 0; i < m.num_rows(); ++i) b.add_row("r" + std::to_string(i), m.row_lb[i], m.row_ub[i]);
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index l = m.A.begin(j); l < m.A.end(j); ++l) b.add_coef(m.A.index[l], j, m.A.value[l]);
  }
  for (int c = 0; c < 6; ++c) {
    const Index r = b.add_row("y" + std::to_string(c), 0.0, kInf);
    b.add_coef(r, y, 1.0);
    for (int u = 0; u < 23; ++u) b.add_coef(r, static_cast<Index>((u + 1) * 6 + c), -0.1234567 - 0.0171 * u);
  }
  const milp_test::ScopedObjStep step(0);
  const LevelClimbCounts c0 = level_climb_counts();
  p = exact(true, 1);
  p.node_limit = 100;  // a climb would be due at the root's end
  const SolveResult r = solve(b.build(), p);
  CHECK(r.status == Status::NodeLimit && r.bound < worth(5, k, 6));
  CHECK(since(c0).due == 0);
}

namespace {

struct Rng {
  explicit Rng(unsigned s) : g(s) {}
  int in(int lo, int hi) { return lo + static_cast<int>(g() % static_cast<unsigned>(hi - lo + 1)); }
  std::mt19937 g;
};

// Against off and against all points: 12 to 15 binaries, a general integer in some, covering or packing rows, knapsacks and
// now and then an equation; costs that are multiples of 1, 2 or 5, an offset, both senses.
// blocks: three equal blocks of 4 or 5 binaries, each row either once for every block or with the same weights over all
// three, so the blocks can be exchanged: symmetry handling cuts optimal points off, in the tree and in a level's solve.
void enumerated(bool blocks, unsigned seed) {
  static constexpr double kStep[] = {1.0, 1.0, 2.0, 5.0};
  Rng rng(seed);
  const int models = milp_test::sanitized_count(300, 10);
  // Off; one budget as by default; one that goes as far as it can; many climbs with budgets that begin with next to
  // nothing; not deterministic, with one worker and with three, of which the first asks the levels beside the tree; the
  // small budgets again with MILP_LEVEL_CLIMB=2.
  constexpr int kArms = 7;
  static const char* const kWork[kArms] = {"3", "3", "1000", "0.01", "3", "3", "0.01"};
  static const char* const kClimb[kArms] = {"0", "1", "1", "1", "1", "1", "2"};
  LevelClimbCounts arm_counts[kArms];
  long long nodes[kArms] = {};
  int infeasible = 0, wrong = 0;
  const auto add = [](LevelClimbCounts& t, const LevelClimbCounts& c) {
    t.due += c.due, t.left += c.left, t.climbs += c.climbs, t.solves += c.solves, t.empty += c.empty, t.points += c.points;
    t.refused += c.refused, t.stopped += c.stopped, t.overtaken += c.overtaken, t.raised += c.raised, t.given_up += c.given_up;
  };
  for (int it = 0; it < models; ++it) {
    const int wide = blocks ? rng.in(4, 5) : 0;
    const int n = blocks ? 3 * wide : rng.in(12, 15), rows = blocks ? rng.in(4, 8) : rng.in(8, 18);
    const bool most = rng.in(0, 1) == 1, general = rng.in(0, 3) == 0 && !blocks;
    const double step = kStep[rng.in(0, 3)], offset = 0.5 * rng.in(-3, 3);
    ModelBuilder b;
    std::vector<int> cost, top;
    for (int j = 0; j < n; ++j) {
      cost.push_back(blocks && j >= wide ? cost[static_cast<size_t>(j - wide)] : rng.in(1, 4));
      top.push_back(general && j == 0 ? 3 : 1);
      b.add_col("x" + std::to_string(j), step * cost.back(), 0.0, top.back(), VarType::Integer);
    }
    constexpr int kOpen = 1000000;
    std::vector<std::vector<int>> a;
    std::vector<int> lo, hi;
    for (int i = 0; i < rows; ++i) {
      std::vector<int> w(static_cast<size_t>(n), 0);
      const int kind = rng.in(0, 9);
      const bool each = blocks && rng.in(0, 1) == 1;  // a row of the first block, and its copies below
      int all = 0, count = 0;
      for (int j = 0; j < (each ? wide : n); ++j) {
        if (blocks && j >= wide) {
          w[static_cast<size_t>(j)] = w[static_cast<size_t>(j - wide)];
          if (!w[static_cast<size_t>(j)]) continue;
        } else {
          if (rng.in(0, 99) >= (kind < 6 ? 30 : 70)) continue;
          w[static_cast<size_t>(j)] = kind < 6 || kind == 9 ? 1 : rng.in(3, 19);
        }
        all += w[static_cast<size_t>(j)], ++count;
      }
      if (count < 2) continue;
      a.push_back(w);
      if (kind == 9) {
        const int k = rng.in(1, count - 1);
        lo.push_back(k), hi.push_back(k);
      } else if (most) {
        lo.push_back(-kOpen), hi.push_back(kind < 6 ? rng.in(1, std::max(1, count - 2)) : all * rng.in(3, 6) / 10);
      } else {
        lo.push_back(kind < 6 ? 1 : all * rng.in(3, 6) / 10), hi.push_back(kOpen);
      }
      for (int k = 1; each && k < 3; ++k) {
        std::rotate(w.begin(), w.end() - wide, w.end());
        const int l = lo.back(), h = hi.back();
        a.push_back(w), lo.push_back(l), hi.push_back(h);
      }
    }
    for (size_t i = 0; i < a.size(); ++i) {
      const Index r = b.add_row("r" + std::to_string(i), lo[i] == -kOpen ? -kInf : lo[i], hi[i] == kOpen ? kInf : hi[i]);
      for (int j = 0; j < n; ++j) {
        if (a[i][static_cast<size_t>(j)]) b.add_coef(r, j, a[i][static_cast<size_t>(j)]);
      }
    }
    Model m = b.build();
    m.obj_offset = offset;
    if (most) m.sense = ObjSense::Maximize;
    // All points: x0 by hand, the others by a Gray code.
    bool any = false;
    int best = 0;
    std::vector<int> act(a.size());
    for (int x0 = 0; x0 <= top[0]; ++x0) {
      int z = cost[0] * x0, bits = 0;
      for (size_t i = 0; i < a.size(); ++i) act[i] = a[i][0] * x0;
      for (int s = 0;; ++s) {
        bool ok = true;
        for (size_t i = 0; i < a.size() && ok; ++i) ok = act[i] >= lo[i] && act[i] <= hi[i];
        if (ok && (!any || (most ? z > best : z < best))) any = true, best = z;
        if (s + 1 == 1 << (n - 1)) break;
        int k = 0;
        while (!((s + 1) >> k & 1)) ++k;
        const int sign = bits >> k & 1 ? -1 : 1;
        bits ^= 1 << k;
        z += sign * cost[static_cast<size_t>(k) + 1];
        for (size_t i = 0; i < a.size(); ++i) act[i] += sign * a[i][static_cast<size_t>(k) + 1];
      }
    }
    infeasible += !any;
    const double opt = step * best + offset, tol = 1e-6 * std::max(1.0, std::abs(opt)), sign = most ? -1.0 : 1.0;
    const milp_test::ScopedObjStep whole(it % 3 == 0 ? 1 : -1);  // in some models the costs' common step, not 1
    for (int arm = 0; arm < kArms; ++arm) {
      Early early;
      early.env().set("MILP_LEVEL_CLIMB", kClimb[arm]).set("MILP_LEVEL_WORK", kWork[arm]);
      early.env().set("MILP_MAX_RESTARTS", nullptr);  // and root restarts, so that searches after one climb too
      const bool det = arm < 4 || arm == 6;
      const SolverParams p = exact(det, det ? 1 + it % 2 : arm == 4 ? 1 : 3);
      const LevelClimbCounts c0 = level_climb_counts();
      const SolveResult r = solve(m, p);
      add(arm_counts[arm], since(c0));
      nodes[arm] += r.stats.nodes;
      const bool ok = any ? r.status == Status::Optimal && std::abs(r.objective - opt) <= tol && sign * r.bound <= sign * opt + tol &&
                                m.violation(r.x).max() <= 1e-6
                          : r.status == Status::Infeasible;
      if (!CHECK(ok)) {
        ++wrong;
        std::printf("  model %d arm %d: %s %.12g, bound %.12g, optimum %.12g\n", it, arm, to_string(r.status), r.objective, r.bound,
                    any ? opt : kInf);
      }
    }
  }
  static const char* const kName[kArms] = {"off",        "on",            "far",          "small budgets",
                                           "one worker", "three workers", "small budgets, 2"};
  std::printf("  %d models (%d infeasible), %d arms, %d wrong; nodes", models, infeasible, kArms, wrong);
  for (long long n : nodes) std::printf(" %lld", n);
  std::printf("\n");
  for (int arm = 1; arm < kArms; ++arm) print(kName[arm], arm_counts[arm]);
  CHECK(arm_counts[0].due == 0);
  for (int arm = 1; arm < kArms && !milp_test::kSanitized; ++arm) CHECK(arm_counts[arm].empty > 0 && arm_counts[arm].raised > 0);
  // Alone or in rounds nobody else can have found the level's point meanwhile, so it is always news.
  for (int arm = 1; arm < kArms; ++arm) CHECK(arm == 5 || (arm_counts[arm].refused == 0 && arm_counts[arm].overtaken == 0));
  for (int arm = 1; arm < 6; ++arm) CHECK(arm_counts[arm].given_up == 0);
  CHECK(milp_test::kSanitized || arm_counts[6].given_up > 0);
}

}  // namespace

TEST(level_climb_enumerated) { enumerated(false, 13160004u); }
TEST(level_climb_enumerated_symmetric) { enumerated(true, 13160008u); }
