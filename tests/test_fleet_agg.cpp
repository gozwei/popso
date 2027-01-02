// MILP_FLEET_AGG (T-1052; solver/fleet_agg.hpp; 1 by default): equal vehicles of a fleet added up into one flow. The oracle is
// a full enumeration of tiny fleets that shares nothing with it: every split of the visits into ordered routes (or, where
// a vehicle may come back to its depot, every set of arcs that a flow allows), each checked by its own times and loads. Every
// solution found that way has to have an image in the relaxation with the same objective: that is the proof's claim, tested
// directly. Three formulations are built, by different rules: arcs with times per vehicle; visits as columns of their own,
// a fixed charge and rows of the other sign; and duties that leave the depot several times under one start of the shift.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/once_switch.hpp"
#include "milp/core/sparse.hpp"
#include "milp/core/timer.hpp"
#include "milp/solver/fleet_agg.hpp"
#include "milp/solver/solver.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}
size_t at(int i) { return static_cast<size_t>(i); }

// ---- the fleets ---------------------------------------------------------------------------------------------------

enum class Form { Arcs, Visits, Duties };

struct Arc {
  int from, to;  // 0: the depot
};

struct Fleet {
  Form form = Form::Arcs;
  int customers = 0;
  std::vector<Arc> arc;
  std::vector<std::vector<int>> cost;  // [vehicle][arc]
  std::vector<int> capacity;           // [vehicle]
  std::vector<int> charge;             // [vehicle]: for using it (Visits)
  std::vector<int> demand, open, close, service, prize;  // [customer], [0] unused; prize 0: has to be visited
  std::vector<int> length;             // [arc]: time
  std::vector<std::vector<int>> barred;  // [vehicle]: arcs that it may not use
  bool timed = true;                   // false: no times, and a cycle beside the depot is then a legal part of a vehicle
  int shift = 0;                       // the longest one (Duties)
  double over = 0.0;                   // a full vehicle's load is this much above its capacity (Arcs, Visits): a tolerance's worth
  double unit = 1.0;                   // the size of one unit of load in the row for it
  int load_cost = 0;                   // the load is a column of its own with this cost, at most the capacity (Arcs)
  std::vector<std::pair<int, int>> only_with;  // the first customer only by a vehicle that visits the second one too
  bool maximize = false;

  int vehicles() const { return static_cast<int>(cost.size()); }
  int arcs() const { return static_cast<int>(arc.size()); }
};

struct Built {
  Model model;
  std::vector<std::vector<Index>> x, t, y;  // [vehicle][arc], [vehicle][customer], [vehicle][customer]
  std::vector<Index> used, start, load;     // [vehicle]
};

Fleet random_fleet(Rng& rng, Form form, int vehicles, int customers) {
  Fleet f;
  f.form = form;
  f.customers = customers;
  f.demand = f.open = f.close = f.service = f.prize = std::vector<int>(at(customers + 1), 0);
  for (int i = 1; i <= customers; ++i) {
    f.demand[at(i)] = draw(rng, 1, 6);
    f.open[at(i)] = draw(rng, 0, 12);
    f.close[at(i)] = f.open[at(i)] + (form == Form::Duties ? 0 : draw(rng, 0, 12));
    f.service[at(i)] = draw(rng, 1, 3);
    f.prize[at(i)] = draw(rng, 0, 3) == 0 ? draw(rng, 5, 25) : 0;
  }
  std::vector<int> cost;
  for (int i = 0; i <= customers; ++i) {
    for (int j = 0; j <= customers; ++j) {
      if (i == j) continue;
      const int length = draw(rng, 1, 5);
      // Duties: a job after another one only where its fixed time allows it.
      if (form == Form::Duties && i > 0 && j > 0 && f.open[at(i)] + f.service[at(i)] + length > f.open[at(j)]) continue;
      f.arc.push_back({i, j});
      f.length.push_back(length);
      cost.push_back(length + draw(rng, 0, 4) + (i == 0 ? 6 : 0));
    }
  }
  f.shift = draw(rng, 8, 14);
  f.cost.assign(at(vehicles), cost);
  f.capacity.assign(at(vehicles), draw(rng, 7, 14));
  f.charge.assign(at(vehicles), draw(rng, 0, 8));
  f.barred.assign(at(vehicles), {});
  return f;
}

Built build(const Fleet& f) {
  Built b;
  ModelBuilder m;
  const double sign = f.maximize ? -1.0 : 1.0;
  const int K = f.vehicles(), n = f.customers;
  m.model().sense = f.maximize ? ObjSense::Maximize : ObjSense::Minimize;
  m.model().obj_offset = sign * std::accumulate(f.prize.begin(), f.prize.end(), 0);  // lost by who is not visited
  b.x.resize(at(K)), b.t.resize(at(K)), b.y.resize(at(K));
  auto name = [](const char* what, int k, int i) { return what + std::to_string(k) + "_" + std::to_string(i); };
  for (int k = 0; k < K; ++k) {
    for (int a = 0; a < f.arcs(); ++a) {
      const std::vector<int>& no = f.barred[at(k)];
      const double prize = f.form == Form::Visits ? 0 : f.prize[at(f.arc[at(a)].to)];
      b.x[at(k)].push_back(m.add_col(name("x", k, a), sign * (f.cost[at(k)][at(a)] - prize), 0.0,
                                     std::count(no.begin(), no.end(), a) ? 0.0 : 1.0, VarType::Binary));
    }
    if (f.form == Form::Duties) b.start.push_back(m.add_col(name("s", k, 0), 0.0, 0.0, 40.0));
    if (f.load_cost > 0) b.load.push_back(m.add_col(name("l", k, 0), sign * f.load_cost, 0.0, f.capacity[at(k)]));
    if (f.form == Form::Visits) b.used.push_back(m.add_col(name("u", k, 0), sign * f.charge[at(k)], 0.0, 1.0, VarType::Binary));
    for (int i = 1; i <= n; ++i) {
      if (f.form == Form::Visits) b.y[at(k)].push_back(m.add_col(name("y", k, i), -sign * f.prize[at(i)], 0.0, 1.0, VarType::Binary));
      if (f.form == Form::Arcs && f.timed) b.t[at(k)].push_back(m.add_col(name("t", k, i), 0.0, f.open[at(i)], f.close[at(i)]));
      if (f.form == Form::Visits && f.timed) b.t[at(k)].push_back(m.add_col(name("t", k, i), 0.0, 0.0, f.close[at(i)]));
    }
  }
  int rows = 0;
  auto row = [&](double lb, double ub) { return m.add_row("r" + std::to_string(rows++), lb, ub); };
  for (int k = 0; k < K; ++k) {
    const std::vector<Index>& x = b.x[at(k)];
    for (int i = 0; i <= n; ++i) {
      if (f.form == Form::Visits && i > 0) {
        const Index in = row(0.0, 0.0), out = row(0.0, 0.0);
        for (int a = 0; a < f.arcs(); ++a) {
          if (f.arc[at(a)].to == i) m.add_coef(in, x[at(a)], 1.0);
          if (f.arc[at(a)].from == i) m.add_coef(out, x[at(a)], -2.0);
        }
        m.add_coef(in, b.y[at(k)][at(i - 1)], -1.0);
        m.add_coef(out, b.y[at(k)][at(i - 1)], 2.0);
        continue;
      }
      const Index r = row(0.0, 0.0);
      for (int a = 0; a < f.arcs(); ++a) {
        if (f.arc[at(a)].to == i) m.add_coef(r, x[at(a)], 1.0);
        if (f.arc[at(a)].from == i) m.add_coef(r, x[at(a)], -1.0);
      }
    }
    const double capacity = f.capacity[at(k)] * f.unit, scale = f.unit * (1.0 + f.over / capacity);
    if (f.form != Form::Duties) {
      const Index once = row(-kInf, f.form == Form::Visits ? 0.0 : 1.0);
      for (int a = 0; a < f.arcs(); ++a) {
        if (f.arc[at(a)].from == 0) m.add_coef(once, x[at(a)], 1.0);
      }
      if (f.form == Form::Visits) m.add_coef(once, b.used[at(k)], -1.0);
      if (f.form == Form::Visits) {
        const Index load = row(0.0, kInf);
        m.add_coef(load, b.used[at(k)], capacity);
        for (int i = 1; i <= n; ++i) m.add_coef(load, b.y[at(k)][at(i - 1)], -f.demand[at(i)] * scale);
      } else {
        const Index load = f.load_cost > 0 ? row(0.0, 0.0) : row(-kInf, capacity);
        if (f.load_cost > 0) m.add_coef(load, b.load[at(k)], -1.0);
        for (int a = 0; a < f.arcs(); ++a) {
          if (f.arc[at(a)].to > 0) m.add_coef(load, x[at(a)], f.demand[at(f.arc[at(a)].to)] * scale);
        }
      }
    }
    for (int a = 0; a < f.arcs() && f.timed; ++a) {
      const auto [i, j] = f.arc[at(a)];
      if (f.form == Form::Duties) {
        // The shift begins before the job that it goes out for, and ends in time after the one that it comes back from.
        if (i == 0) {
          const Index r = row(-kInf, 40.0);
          m.add_coef(r, b.start[at(k)], 1.0);
          m.add_coef(r, x[at(a)], 40.0 - f.open[at(j)]);
        } else if (j == 0) {
          const Index r = row(0.0, kInf);
          m.add_coef(r, b.start[at(k)], 1.0);
          m.add_coef(r, x[at(a)], -std::max(0, f.open[at(i)] + f.service[at(i)] - f.shift));
        }
        continue;
      }
      if (i == 0 || j == 0) continue;
      const double step = f.service[at(i)] + f.length[at(a)], M = f.close[at(i)] + step;
      if (f.form == Form::Arcs) {  // t_j >= t_i + step - M (1 - x)
        const Index r = row(step - M, kInf);
        m.add_coef(r, b.t[at(k)][at(j - 1)], 1.0);
        m.add_coef(r, b.t[at(k)][at(i - 1)], -1.0);
        m.add_coef(r, x[at(a)], -M);
      } else {
        const Index r = row(-kInf, 3.0 * (M - step));
        m.add_coef(r, b.t[at(k)][at(i - 1)], 3.0);
        m.add_coef(r, b.t[at(k)][at(j - 1)], -3.0);
        m.add_coef(r, x[at(a)], 3.0 * M);
      }
    }
    if (f.form == Form::Visits && f.timed) {
      for (int i = 1; i <= n; ++i) {
        const Index early = row(0.0, kInf), late = row(-kInf, 0.0);
        m.add_coef(early, b.t[at(k)][at(i - 1)], 1.0);
        m.add_coef(early, b.y[at(k)][at(i - 1)], -f.open[at(i)]);
        m.add_coef(late, b.t[at(k)][at(i - 1)], 1.0);
        m.add_coef(late, b.y[at(k)][at(i - 1)], -f.close[at(i)]);
      }
    }
    for (const auto& [i, j] : f.only_with) {
      const Index r = row(-kInf, 0.0);
      for (int a = 0; a < f.arcs(); ++a) {
        if (f.arc[at(a)].to == i) m.add_coef(r, x[at(a)], 1.0);
        if (f.arc[at(a)].to == j) m.add_coef(r, x[at(a)], -1.0);
      }
    }
  }
  for (int i = 1; i <= n; ++i) {
    const Index r = row(f.prize[at(i)] > 0 ? -kInf : 1.0, 1.0);
    for (int k = 0; k < K; ++k) {
      if (f.form == Form::Visits) m.add_coef(r, b.y[at(k)][at(i - 1)], 1.0);
      for (int a = 0; a < f.arcs() && f.form != Form::Visits; ++a) {
        if (f.arc[at(a)].to == i) m.add_coef(r, b.x[at(k)][at(a)], 1.0);
      }
    }
  }
  b.model = m.build();
  return b;
}

// ---- the enumeration ----------------------------------------------------------------------------------------------

struct Plan {  // what one vehicle does
  std::vector<int> arcs;
  std::vector<double> time;  // [customer - 1], of those visited
  double start = 0.0;
};

// Every way for vehicle k to serve exactly the customers of `mask`, each with the earliest or the latest times.
void plans(const Fleet& f, int k, unsigned mask, bool late, std::vector<Plan>* out) {
  out->clear();
  std::vector<int> all;
  for (int a = 0; a < f.arcs(); ++a) {
    const std::vector<int>& no = f.barred[at(k)];
    auto in = [&](int i) { return i == 0 || (mask >> (i - 1) & 1); };
    if (in(f.arc[at(a)].from) && in(f.arc[at(a)].to) && !std::count(no.begin(), no.end(), a)) all.push_back(a);
  }
  int load = 0;
  for (int i = 1; i <= f.customers; ++i) load += mask >> (i - 1) & 1 ? f.demand[at(i)] : 0;
  if (f.form != Form::Duties && load > f.capacity[at(k)]) return;
  for (const auto& [i, j] : f.only_with) {
    if ((mask >> (i - 1) & 1) && !(mask >> (j - 1) & 1)) return;
  }
  // One arc into each customer, chosen in turn; then the flow and the times are checked.
  std::vector<int> visited;
  for (int i = 1; i <= f.customers; ++i) {
    if (mask >> (i - 1) & 1) visited.push_back(i);
  }
  std::vector<int> chosen;
  auto close = [&] {
    std::vector<int> outgoing(at(f.customers + 1), 0);
    int leaving = 0;
    for (int a : chosen) {
      if (f.arc[at(a)].from == 0) ++leaving;
      else if (++outgoing[at(f.arc[at(a)].from)] > 1) return;
    }
    if (f.form != Form::Duties && leaving > 1) return;
    Plan p;
    p.arcs = chosen;
    for (int i : visited) {
      if (outgoing[at(i)]) continue;
      for (int a : all) {
        if (f.arc[at(a)].from == i && f.arc[at(a)].to == 0) p.arcs.push_back(a);
      }
    }
    if (p.arcs.size() != chosen.size() + static_cast<size_t>(leaving)) return;
    p.time.assign(at(f.customers), 0.0);
    if (!f.timed) return out->push_back(p);
    if (f.form == Form::Duties) {
      double low = 0.0, high = 40.0;
      for (int a : p.arcs) {
        const auto [i, j] = f.arc[at(a)];
        if (i == 0) high = std::min<double>(high, f.open[at(j)]);
        if (j == 0) low = std::max<double>(low, f.open[at(i)] + f.service[at(i)] - f.shift);
      }
      p.start = late ? high : low;
      if (low <= high) out->push_back(p);
      return;
    }
    for (int i : visited) p.time[at(i - 1)] = late ? f.close[at(i)] : f.open[at(i)];
    for (int round = 0; round <= f.customers; ++round) {
      for (int a : p.arcs) {
        const auto [i, j] = f.arc[at(a)];
        if (i == 0 || j == 0) continue;
        const double step = f.service[at(i)] + f.length[at(a)];
        if (late) p.time[at(i - 1)] = std::min(p.time[at(i - 1)], p.time[at(j - 1)] - step);
        else p.time[at(j - 1)] = std::max(p.time[at(j - 1)], p.time[at(i - 1)] + step);
      }
    }
    for (int i : visited) {
      if (p.time[at(i - 1)] < f.open[at(i)] || p.time[at(i - 1)] > f.close[at(i)]) return;
    }
    for (int a : p.arcs) {  // around a cycle the times never settle
      const auto [i, j] = f.arc[at(a)];
      if (i > 0 && j > 0 && p.time[at(j - 1)] < p.time[at(i - 1)] + f.service[at(i)] + f.length[at(a)]) return;
    }
    out->push_back(p);
  };
  std::function<void(size_t)> choose = [&](size_t next) {
    if (next == visited.size()) return close();
    for (int a : all) {
      if (f.arc[at(a)].to != visited[next]) continue;
      chosen.push_back(a);
      choose(next + 1);
      chosen.pop_back();
    }
  };
  choose(0);
}

// Calls see(x, objective) for every solution (with one choice of the times each); the objective is the plan's own sum.
void every_solution(const Fleet& f, const Built& b, bool late, const std::function<void(const std::vector<double>&, double)>& see) {
  const int K = f.vehicles();
  const unsigned full = (1u << f.customers) - 1;
  std::vector<std::vector<std::vector<Plan>>> plan(at(K), std::vector<std::vector<Plan>>(full + 1));
  for (int k = 0; k < K; ++k) {
    for (unsigned mask = 0; mask <= full; ++mask) plans(f, k, mask, late, &plan[at(k)][mask]);
  }
  std::vector<double> x(static_cast<size_t>(b.model.num_cols()), 0.0);
  std::function<void(int, unsigned, double)> go = [&](int k, unsigned left, double value) {
    if (k == K) {
      for (int i = 1; i <= f.customers; ++i) {
        if (!(left >> (i - 1) & 1)) continue;
        if (f.prize[at(i)] == 0) return;
        value += f.prize[at(i)];
      }
      return see(x, f.maximize ? -value : value);
    }
    for (unsigned mask = left;; mask = (mask - 1) & left) {
      for (const Plan& p : plan[at(k)][mask]) {
        // A vehicle is used by leaving the depot or by a load (one on a cycle beside the depot, where the model allows that).
        bool used = false;
        int load = 0;
        for (int i = 1; i <= f.customers; ++i) used = used || ((mask >> (i - 1) & 1) && f.demand[at(i)] > 0);
        for (int a : p.arcs) used = used || f.arc[at(a)].from == 0;
        for (int i = 1; i <= f.customers; ++i) load += (mask >> (i - 1) & 1) ? f.demand[at(i)] : 0;
        double cost = used && f.form == Form::Visits ? f.charge[at(k)] : 0.0;
        if (f.load_cost > 0) x[b.load[at(k)]] = load, cost += f.load_cost * load;
        for (int a : p.arcs) x[b.x[at(k)][at(a)]] = 1.0, cost += f.cost[at(k)][at(a)];
        for (int i = 1; i <= f.customers; ++i) {
          const bool here = mask >> (i - 1) & 1;
          if (f.form == Form::Visits) x[b.y[at(k)][at(i - 1)]] = here;
          if (f.form != Form::Duties && f.timed) {
            x[b.t[at(k)][at(i - 1)]] = here ? p.time[at(i - 1)] : f.form == Form::Visits ? 0.0 : late ? f.close[at(i)] : f.open[at(i)];
          }
        }
        if (f.form == Form::Visits) x[b.used[at(k)]] = used;
        if (f.form == Form::Duties) x[b.start[at(k)]] = p.start;
        go(k + 1, left & ~mask, value + cost);
        for (int a : p.arcs) x[b.x[at(k)][at(a)]] = 0.0;
      }
      if (mask == 0) break;
    }
  };
  go(0, full, 0.0);
}

struct Oracle {
  long long solutions = 0;
  double best = kInf;  // in the sense of a minimization
};

struct Images {  // of all solutions of a fleet in its relaxation
  long long solutions = 0, none = 0, outside = 0, other_value = 0;
  double best = kInf;
};

Images images(const Fleet& f, const Built& b, const FleetAggregate& a) {
  Images r;
  for (const bool late : {false, true}) {
    every_solution(f, b, late, [&](const std::vector<double>& x, double objective) {
      ++r.solutions;
      r.best = std::min(r.best, f.maximize ? -objective : objective);
      const std::vector<double> y = fleet_agg_map(a, x);
      if (y.empty()) {
        ++r.none;
        return;
      }
      r.outside += a.model.violation(y).max() > 1e-9;
      r.other_value += std::abs(a.model.objective_value(y) - objective) > 1e-9;
    });
  }
  return r;
}

Oracle enumerate(const Fleet& f, const Built& b) {
  Oracle o;
  every_solution(f, b, false, [&](const std::vector<double>& x, double objective) {
    ++o.solutions;
    o.best = std::min(o.best, f.maximize ? -objective : objective);
    CHECK(b.model.violation(x).max() <= 1e-9);
    CHECK_NEAR(b.model.objective_value(x), objective, 1e-9);
  });
  return o;
}

bool read(const Model& m, FleetAggregate* a, std::string* why = nullptr, int broken = 0) {
  const char* reason = "";
  long long looked = 0;
  const bool is = fleet_agg_read(m, a, &reason, &looked, broken);
  if (why) *why = reason;
  CHECK_EQ(is, *reason == '\0');
  CHECK_EQ(looked > 0, std::string(reason) != "not a linear model with one objective");
  return is;
}

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 0.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

SolveResult run(const Model& m, bool on, const SolverParams& p = quiet(), const std::vector<double>& start = {}) {
  const milp_test::ScopedEnv env("MILP_FLEET_AGG", on ? nullptr : "0");  // on: the default
  return solve(m, p, start);
}

FleetCounts since(const FleetCounts& c0) {
  const FleetCounts c = fleet_agg_counts();
  return {c.looked - c0.looked, c.recognized - c0.recognized, c.proven - c0.proven,
          c.open - c0.open, c.no_point - c0.no_point, c.stopped - c0.stopped};
}

// The answer is the enumeration's, and a point is one of the model's.
void check_answer(const Fleet& f, const Built& b, const SolveResult& r, const Oracle& o) {
  if (o.solutions == 0) {
    CHECK(r.status == Status::Infeasible);
    return;
  }
  CHECK(r.status == Status::Optimal);
  REQUIRE(r.has_solution);
  CHECK_NEAR(r.objective, f.maximize ? -o.best : o.best, 1e-6);
  CHECK_NEAR(r.bound, r.objective, 1e-6);
  CHECK(b.model.violation(r.x).max() <= 1e-6);
  CHECK_NEAR(b.model.objective_value(r.x), r.objective, 1e-9);
}

// The model with its columns and rows in another order, under other names and with some rows' signs turned.
Model shuffled(const Model& m, Rng& rng) {
  std::vector<Index> col(static_cast<size_t>(m.num_cols())), row(static_cast<size_t>(m.num_rows()));
  std::iota(col.begin(), col.end(), 0), std::iota(row.begin(), row.end(), 0);
  for (std::vector<Index>* v : {&col, &row}) {
    for (size_t i = v->size(); i > 1; --i) std::swap((*v)[i - 1], (*v)[at(draw(rng, 0, static_cast<int>(i) - 1))]);
  }
  ModelBuilder b;
  b.model().sense = m.sense;
  b.model().obj_offset = m.obj_offset;
  std::vector<Index> to(col.size());
  for (size_t i = 0; i < col.size(); ++i) {
    const Index j = col[i];
    to[j] = b.add_col("c" + std::to_string(i), m.obj[j], m.col_lb[j], m.col_ub[j], m.col_type[j]);
  }
  const SparseMatrix rows = m.A.transpose();
  for (Index r : row) {
    const Index i = b.add_row("q" + std::to_string(r * 7 % 1000), m.row_lb[r], m.row_ub[r]);
    for (Index k = rows.begin(r); k < rows.end(r); ++k) b.add_coef(i, to[rows.index[k]], rows.value[k]);
  }
  return b.build();
}

// The model with rules that no layout above has, the same ones for every vehicle: arcs that may be used twice, customers visited
// twice, costs on times, integer times, rows over any columns of a vehicle with any signs, rows over all vehicles, and a
// column z of no vehicle in some of them.
Model with_odd_rules(const Fleet& f, const Built& built, Rng& rng) {
  const Model& m = built.model;
  const int K = f.vehicles();
  std::vector<std::vector<Index>> own(at(K));  // [vehicle]: its columns, in the same order for each
  for (int k = 0; k < K; ++k) {
    std::vector<Index>& mine = own[at(k)];
    for (const auto* list : {&built.x, &built.t, &built.y}) mine.insert(mine.end(), (*list)[at(k)].begin(), (*list)[at(k)].end());
    if (!built.used.empty()) mine.push_back(built.used[at(k)]);
    if (!built.start.empty()) mine.push_back(built.start[at(k)]);
  }
  std::vector<double> obj = m.obj, lb = m.col_lb, ub = m.col_ub, row_lb = m.row_lb, row_ub = m.row_ub;
  std::vector<VarType> type = m.col_type;
  for (size_t p = 0; p < own[0].size(); ++p) {
    const bool arc = p < built.x[0].size(), time = type[own[0][p]] == VarType::Continuous;
    const int what = draw(rng, 0, 9), by = draw(rng, -2, 2);
    for (int k = 0; k < K; ++k) {
      const Index j = own[at(k)][p];
      if (arc && what == 0) type[j] = VarType::Integer, ub[j] = 2.0;
      if (time && what <= 2) obj[j] = by;
      if (time && what == 3) type[j] = VarType::Integer;
      if (time && what == 4) lb[j] -= 3.0;
      if (time && what == 5) lb[j] = -kInf;
    }
  }
  for (Index r = m.num_rows() - f.customers; r < m.num_rows(); ++r) {
    const int what = draw(rng, 0, 7);
    if (what == 0) row_ub[r] = 2.0;
    if (what <= 2) row_lb[r] = -kInf;
  }
  ModelBuilder b;
  b.model().sense = m.sense;
  b.model().obj_offset = m.obj_offset;
  for (Index j = 0; j < m.num_cols(); ++j) b.add_col(m.col_names[j], obj[j], lb[j], ub[j], type[j]);
  const Index z = b.add_col("z", draw(rng, 0, 1), -5.0, 60.0);
  const SparseMatrix rows = m.A.transpose();
  for (Index r = 0; r < m.num_rows(); ++r) {
    const Index i = b.add_row(m.row_names[r], row_lb[r], row_ub[r]);
    for (Index k = rows.begin(r); k < rows.end(r); ++k) b.add_coef(i, rows.index[k], rows.value[k]);
  }
  for (int extra = draw(rng, 0, 4); extra > 0; --extra) {
    std::vector<std::pair<size_t, double>> entry;
    for (int n = draw(rng, 1, 5); n > 0; --n) {
      const size_t p = at(draw(rng, 0, static_cast<int>(own[0].size()) - 1));
      const int size = draw(rng, 1, 3), sign = draw(rng, 0, 2) ? 1 : -1;
      if (std::none_of(entry.begin(), entry.end(), [&](const auto& e) { return e.first == p; })) entry.emplace_back(p, size * sign);
    }
    const int kind = draw(rng, 0, 3), side = draw(rng, 0, 4) ? draw(rng, 0, 12) : 0;
    const bool across = draw(rng, 0, 4) == 0, with_z = draw(rng, 0, 3) == 0;
    for (int k = 0; k < (across ? 1 : K); ++k) {
      const Index r = b.add_row("odd", kind == 0 ? -side : kind == 1 ? -side - 3.0 : -kInf, kind == 0 ? kInf : side);
      for (const auto& [p, v] : entry) {
        for (int q = k; q < (across ? K : k + 1); ++q) b.add_coef(r, own[at(q)][p], v);
      }
      if (with_z) b.add_coef(r, z, kind == 0 ? 1.0 : -1.0);
    }
  }
  return b.build();
}

constexpr Form kForms[] = {Form::Arcs, Form::Visits, Form::Duties};
const char* form_name(Form f) { return f == Form::Arcs ? "arcs" : f == Form::Visits ? "visits" : "duties"; }

}  // namespace

// Rules 1 to 5: every solution has an image, and the relaxation's optimum is no worse than the best of them.
TEST(fleet_every_solution_maps_to_the_relaxation) {
  for (const Form form : kForms) {
    Rng rng(11);
    long long solutions = 0, equal = 0, shared = 0, thresholds = 0, loads = 0, routes = 0;
    int feasible = 0;
    const int count = milp_test::sanitized_count(60, 6);
    for (int i = 0; i < count; ++i) {
      Fleet f = random_fleet(rng, form, draw(rng, 2, 3), draw(rng, 3, 4));
      f.maximize = i % 5 == 4;
      const Built b = build(f);
      FleetAggregate a;
      REQUIRE(read(b.model, &a));
      REQUIRE(a.group.size() == 1);
      CHECK_EQ(a.vehicles(), f.vehicles());
      CHECK(a.model.num_cols() < b.model.num_cols());
      a.model.validate();
      const Images r = images(f, b, a);
      CHECK_EQ(r.none, 0);
      CHECK_EQ(r.outside, 0);
      CHECK_EQ(r.other_value, 0);
      solutions += r.solutions;
      shared += a.shared, thresholds += a.threshold_rows, loads += a.load_cols, routes += a.route_rows;
      if (r.solutions == 0) continue;
      ++feasible;
      const SolveResult s = run(a.model, false);
      REQUIRE(s.status == Status::Optimal);
      const double value = f.maximize ? -s.objective : s.objective;
      CHECK(value <= r.best + 1e-6);
      equal += std::abs(value - r.best) <= 1e-6;
    }
    std::printf("  %s: %d fleets, %d with a solution, %lld solutions, bound equal to the optimum %lld times; %lld shared times, %lld "
                "threshold rows, %lld loads, %lld rows for the fewest routes\n",
                form_name(form), count, feasible, solutions, equal, shared, thresholds, loads, routes);
    CHECK(feasible > 0 && equal > 0);
    CHECK((form == Form::Duties ? thresholds : shared) > 0);
    if (form != Form::Duties) CHECK(loads > 0 && routes > 0);
  }
}

// The controls: with a step broken the same comparison has to fail somewhere.
TEST(fleet_broken_steps_are_seen) {
  const int count = milp_test::sanitized_count(40, 8);
  // 1: vehicles of different costs taken as equal.
  long long wrong[5] = {0, 0, 0, 0, 0}, whole[5] = {0, 0, 0, 0, 0};
  for (const int broken : {1, 2, 3, 4}) {
    for (const bool on : {true, false}) {
      Rng rng(12);
      for (int i = 0; i < count; ++i) {
        const Form form = broken == 4 ? Form::Duties : broken == 3 && i % 2 ? Form::Visits : Form::Arcs;
        Fleet f = random_fleet(rng, form, 2, 4);
        if (broken == 1) f.cost[1][at(draw(rng, 0, f.arcs() - 1))] += 3;
        if (broken == 2) {  // no times: two customers may drive around beside the depot
          f.timed = false;
          f.demand.assign(f.demand.size(), 1);
        }
        if (broken == 4) {  // jobs at few different times, so that many a shift has no slack
          for (int j = 1; j <= f.customers; ++j) f.service[at(j)] = f.shift;
        }
        const Built b = build(f);
        FleetAggregate a;
        if (!read(b.model, &a, nullptr, on ? broken : 0)) continue;
        const Images r = images(f, b, a);
        (on ? wrong : whole)[broken] += r.none + r.outside + r.other_value > 0;
      }
    }
    std::printf("  step %d broken: %lld of %d fleets with a solution that does not map (whole: %lld)\n", broken, wrong[broken], count,
                whole[broken]);
    CHECK(wrong[broken] > 0);
    CHECK_EQ(whole[broken], 0);
  }
}

// Rules that no layout has. No enumeration here: points of the model come from solves with other objectives, which treat the
// vehicles differently; each has to have an image, and the answer with the switch is the one without it.
TEST(fleet_odd_rules) {
  Rng rng(28);
  const FleetCounts c0 = fleet_agg_counts();
  const int count = milp_test::sanitized_count(100, 10);
  long long known = 0, points = 0, none = 0, outside = 0, other_value = 0;
  for (int i = 0; i < count; ++i) {
    Fleet f = random_fleet(rng, kForms[i % 3], draw(rng, 2, 3), draw(rng, 3, 4));
    f.timed = f.form == Form::Duties || draw(rng, 0, 3) > 0;
    const Model m = with_odd_rules(f, build(f), rng);
    FleetAggregate a;
    if (!read(m, &a)) continue;
    ++known;
    a.model.validate();
    Model other = m;
    for (int turn = 0; turn < 4; ++turn) {
      for (Index j = 0; j < m.num_cols(); ++j) other.obj[j] = is_finite(m.col_lb[j]) ? draw(rng, -9, 9) : draw(rng, 0, 9);
      const SolveResult r = run(other, false);
      if (!r.has_solution) break;
      std::vector<double> x = r.x;
      for (Index j = 0; j < m.num_cols(); ++j) x[j] = is_integral_type(m.col_type[j]) ? std::round(x[j]) : x[j];
      REQUIRE(m.violation(x).max() <= 1e-6);
      const std::vector<double> y = fleet_agg_map(a, x);
      ++points;
      if (y.empty()) {
        ++none;
        continue;
      }
      outside += a.model.violation(y).max() > 1e-5;
      other_value += std::abs(a.model.objective_value(y) - m.objective_value(x)) > 1e-5;
    }
    const SolveResult on = run(m, true), off = run(m, false);
    CHECK(on.status == off.status);
    CHECK_EQ(on.has_solution, off.has_solution);
    if (!on.has_solution || on.status != Status::Optimal) continue;
    CHECK_NEAR(on.objective, off.objective, 1e-5);
    CHECK(m.violation(on.x).max() <= 1e-6);
  }
  const FleetCounts c = since(c0);
  std::printf("  %lld of %d models read, %lld points: %lld without an image, %lld outside, %lld of another value; %lld proven, %lld points "
              "left open, %lld without a point\n",
              known, count, points, none, outside, other_value, c.proven, c.open, c.no_point);
  CHECK(known > count / 4 && points > known);
  CHECK_EQ(none + outside + other_value, 0);
}

TEST(fleet_solves_against_the_enumeration) {
  for (const Form form : kForms) {
    Rng rng(13);
    const FleetCounts c0 = fleet_agg_counts();
    const int count = milp_test::sanitized_count(40, 5);
    for (int i = 0; i < count; ++i) {
      Fleet f = random_fleet(rng, form, draw(rng, 2, 3), draw(rng, 3, 5));
      f.maximize = i % 4 == 3;
      const Built b = build(f);
      const Oracle o = enumerate(f, b);
      check_answer(f, b, run(b.model, true), o);
      if (i % 4 == 0) check_answer(f, b, run(b.model, false), o);
    }
    const FleetCounts c = since(c0);
    std::printf("  %s: %lld of %d fleets known, %lld proven by the relaxation, %lld points left open, %lld without a point\n", form_name(form),
                c.recognized, count, c.proven, c.open, c.no_point);
    CHECK_EQ(c.looked, count);
    CHECK_EQ(c.recognized, count);
    CHECK_EQ(c.stopped, 0);
    CHECK(c.proven > 0);
  }
}

// The switch off: nothing is looked at. Not set, it is on.
TEST(fleet_off_looks_at_nothing) {
  Rng rng(14);
  const Built b = build(random_fleet(rng, Form::Arcs, 3, 3));
  milp_test::ScopedEnv env("MILP_FLEET_AGG", nullptr);
  CHECK_EQ(fleet_agg_mode(), 1);
  env.set("MILP_FLEET_AGG", "0");
  CHECK_EQ(fleet_agg_mode(), 0);
  const FleetCounts c0 = fleet_agg_counts();
  solve(b.model, quiet());
  CHECK_EQ(since(c0).looked, 0);
}

// Two customers at the same moment at opposite ends: both vehicles leave together, whatever that costs.
TEST(fleet_simultaneous_departures) {
  Rng rng(15);
  for (const Form form : {Form::Arcs, Form::Visits}) {
    Fleet f = random_fleet(rng, form, 2, 3);
    f.prize.assign(f.prize.size(), 0);
    f.demand.assign(f.demand.size(), 1);
    f.capacity.assign(2, 10);
    f.open = {0, 5, 5, 0}, f.close = {0, 5, 5, 30};
    const Built b = build(f);
    const Oracle o = enumerate(f, b);
    REQUIRE(o.solutions > 0);
    const FleetCounts c0 = fleet_agg_counts();
    const SolveResult r = run(b.model, true);
    check_answer(f, b, r, o);
    CHECK_EQ(since(c0).proven, 1);
    for (int k = 0; k < 2; ++k) {
      double leaving = 0.0;
      for (int a = 0; a < f.arcs(); ++a) leaving += f.arc[at(a)].from == 0 ? r.x[b.x[at(k)][at(a)]] : 0.0;
      CHECK_NEAR(leaving, 1.0, 1e-6);
    }
  }
}

// A window that forbids the cheapest order. Sums alone (step 5: no times) would take that order.
TEST(fleet_binding_time_window) {
  Rng rng(16);
  Fleet f = random_fleet(rng, Form::Arcs, 2, 3);
  f.prize.assign(f.prize.size(), 0);
  f.demand.assign(f.demand.size(), 1);
  f.capacity.assign(2, 10);
  f.service.assign(f.service.size(), 1);
  f.length.assign(f.length.size(), 2);
  for (std::vector<int>& cost : f.cost) {
    for (int a = 0; a < f.arcs(); ++a) {
      const auto [i, j] = f.arc[at(a)];
      cost[at(a)] = i == 0 || j == 0 ? 10 : j == i % 3 + 1 ? 1 : 5;  // cheap: 1, 2, 3, 1
    }
  }
  f.open = {0, 0, 0, 0}, f.close = {0, 30, 30, 30};
  Built b = build(f);
  const Oracle wide = enumerate(f, b);
  check_answer(f, b, run(b.model, true), wide);
  f.close = {0, 4, 4, 4};  // two customers on a route at most
  f.open[2] = 4;
  b = build(f);
  const Oracle tight = enumerate(f, b);
  CHECK(tight.best > wide.best);
  FleetCounts c0 = fleet_agg_counts();
  check_answer(f, b, run(b.model, true), tight);
  CHECK_EQ(since(c0).proven, 1);
  const milp_test::ScopedEnv env("MILP_DEBUG_FLEET_AGG", "5");
  c0 = fleet_agg_counts();
  check_answer(f, b, run(b.model, true), tight);
  const FleetCounts c = since(c0);
  CHECK_EQ(c.proven, 0);
  CHECK_EQ(c.no_point + c.open, 1);  // rejected lifts, and the ordinary solve's right answer
}

// What makes a vehicle a different one: with two vehicles nothing is left to add up, with three the other two are.
TEST(fleet_different_vehicles) {
  for (const Form form : kForms) {
    for (int kind = 0; kind < 4; ++kind) {
      for (const int vehicles : {2, 3}) {
        Rng rng(17);
        int solved = 0;
        for (int i = 0; i < 3; ++i) {
          Fleet f = random_fleet(rng, form, vehicles, 3);
          const char* what = kind == 0 ? "a cost" : kind == 1 ? "an arc barred" : kind == 2 ? "a capacity" : "a charge";
          if (kind == 0) f.cost[0][at(draw(rng, 0, f.arcs() - 1))] += 1;
          if (kind == 1) f.barred[0].push_back(draw(rng, 0, f.arcs() - 1));
          if (kind == 2 && form == Form::Duties) continue;  // has no loads
          if (kind == 2) f.capacity[0] += 1;
          if (kind == 3 && form != Form::Visits) continue;  // has no charge
          if (kind == 3) f.charge[0] += 1;
          const Built b = build(f);
          FleetAggregate a;
          std::string why;
          const bool is = read(b.model, &a, &why);
          CHECK_EQ(is, vehicles == 3);
          if (is) CHECK_EQ(a.vehicles(), 2);
          else CHECK(why == "no two vehicles alike" || why == "no two vehicles equal");
          if (is) {
            const Images r = images(f, b, a);
            CHECK_EQ(r.none + r.outside + r.other_value, 0);
          }
          check_answer(f, b, run(b.model, true), enumerate(f, b));
          ++solved;
          if (i == 0 && form == Form::Visits) std::printf("  %d vehicles, %s: %s\n", vehicles, what, is ? "two added up" : why.c_str());
        }
        CHECK(solved == 3 || solved == 0);
      }
    }
  }
}

// Any one number of a vehicle changed, wherever it stands: of two vehicles none is left to add up, of three the other two are.
TEST(fleet_one_number_changed) {
  Rng rng(29);
  const int count = milp_test::sanitized_count(300, 30);
  int seen[6] = {0, 0, 0, 0, 0, 0};
  for (int i = 0; i < count; ++i) {
    const Fleet f = random_fleet(rng, kForms[i % 3], 2 + i / 3 % 2, 3);
    Built b = build(f);
    Model& m = b.model;
    std::vector<Index> mine = b.x[0];
    mine.insert(mine.end(), b.y[0].begin(), b.y[0].end());
    mine.insert(mine.end(), b.t[0].begin(), b.t[0].end());
    for (const auto* one : {&b.used, &b.start}) {
      if (!one->empty()) mine.push_back(one->front());
    }
    const Index j = mine[at(draw(rng, 0, static_cast<int>(mine.size()) - 1))];
    const int kind = draw(rng, 0, 5);
    if (kind == 0) m.obj[j] += 0.5;
    if (kind == 1) m.col_ub[j] += 1.0;
    if (kind == 2) m.col_lb[j] -= 1.0;
    if (kind == 3) m.col_type[j] = is_integral_type(m.col_type[j]) ? VarType::Continuous : VarType::Integer;
    if (kind >= 4) {
      const Index e = m.A.begin(j) + draw(rng, 0, static_cast<int>(m.A.end(j) - m.A.begin(j)) - 1), r = m.A.index[e];
      if (kind == 4) m.A.value[e] += 1e-7;
      if (kind == 5 && r >= m.num_rows() - f.customers) continue;  // a row of all vehicles
      if (kind == 5) (is_finite(m.row_ub[r]) ? m.row_ub : m.row_lb)[r] += 1e-7;
    }
    ++seen[kind];
    FleetAggregate a;
    if (!read(m, &a)) continue;
    CHECK_EQ(f.vehicles(), 3);
    REQUIRE(a.group.size() == 1);
    CHECK_EQ(a.vehicles(), 2);
    for (const std::vector<Index>& c : a.group[0].col) CHECK(std::find(c.begin(), c.end(), j) == c.end());
  }
  for (const int n : seen) CHECK(n > 0);
}

// Two types of vehicles, two of each: two groups.
TEST(fleet_of_two_types) {
  Rng rng(18);
  const FleetCounts c0 = fleet_agg_counts();
  for (int i = 0; i < 6; ++i) {
    Fleet f = random_fleet(rng, kForms[i % 3], 4, 3);
    for (int k : {1, 3}) {
      f.cost[at(k)][0] += 2;
      f.capacity[at(k)] += 3;
    }
    const Built b = build(f);
    FleetAggregate a;
    REQUIRE(read(b.model, &a));
    REQUIRE(a.group.size() == 2);
    CHECK_EQ(a.group[0].vehicles(), 2);
    CHECK_EQ(a.group[1].vehicles(), 2);
    const Images r = images(f, b, a);
    CHECK_EQ(r.none + r.outside + r.other_value, 0);
    check_answer(f, b, run(b.model, true), enumerate(f, b));
  }
  CHECK_EQ(since(c0).recognized, 6);
}

// Without times nothing forbids two customers to be served by a cycle beside the depot: legal here, however odd. No arc is
// guarded then, so no load goes along any.
TEST(fleet_without_a_cycle_guard) {
  Rng rng(19);
  long long cycles = 0;
  for (int i = 0; i < 12; ++i) {
    Fleet f = random_fleet(rng, i % 2 ? Form::Visits : Form::Arcs, 2, 4);
    f.timed = false;
    if (i % 3 == 0) f.demand.assign(f.demand.size(), 0);
    const Built b = build(f);
    FleetAggregate a;
    REQUIRE(read(b.model, &a));
    CHECK_EQ(a.load_cols, 0);
    CHECK_EQ(a.route_rows, 0);
    const Images r = images(f, b, a);
    CHECK_EQ(r.none + r.outside + r.other_value, 0);
    const Oracle o = enumerate(f, b);
    check_answer(f, b, run(b.model, true), o);
    every_solution(f, b, false, [&](const std::vector<double>& x, double) {
      double leaving = 0.0, used = 0.0;
      for (int k = 0; k < 2; ++k) {
        for (int e = 0; e < f.arcs(); ++e) {
          used += x[b.x[at(k)][at(e)]];
          if (f.arc[at(e)].from == 0) leaving += x[b.x[at(k)][at(e)]];
        }
      }
      cycles += leaving == 0.0 && used > 0.0;
    });
  }
  CHECK(cycles > 0);
}

// Customers with no demand on a cycle: guarded by the times, so the loads are safe, and a cycle is no solution.
TEST(fleet_customers_without_demand) {
  Rng rng(20);
  for (int i = 0; i < 10; ++i) {
    Fleet f = random_fleet(rng, i % 2 ? Form::Visits : Form::Arcs, 2, 4);
    for (int j = 1; j <= 4; ++j) f.demand[at(j)] = j <= 1 ? 9 : 0;
    const Built b = build(f);
    FleetAggregate a;
    REQUIRE(read(b.model, &a));
    const Images r = images(f, b, a);
    CHECK_EQ(r.none + r.outside + r.other_value, 0);
    check_answer(f, b, run(b.model, true), enumerate(f, b));
  }
}

// A customer that only goes with another one in the same vehicle: added up, that row says no more than that somebody visits the
// other one, so some relaxations' routes do not split. A failed split proves nothing: the answers stay the enumeration's.
TEST(fleet_rejected_lifts) {
  Rng rng(21);
  const FleetCounts c0 = fleet_agg_counts();
  const int count = milp_test::sanitized_count(24, 4);
  int infeasible = 0;
  for (int i = 0; i < count; ++i) {
    Fleet f = random_fleet(rng, Form::Arcs, 2, 4);
    f.demand.assign(f.demand.size(), 1);
    f.capacity.assign(2, i % 4 == 3 ? 1 : 2);
    f.only_with = {{1, 2}, {3, 4}};
    for (int j = 1; j <= 4; ++j) f.close[at(j)] = 30;
    const Built b = build(f);
    FleetAggregate a;
    REQUIRE(read(b.model, &a));
    const Images r = images(f, b, a);
    CHECK_EQ(r.none + r.outside + r.other_value, 0);
    const Oracle o = enumerate(f, b);
    infeasible += o.solutions == 0;
    check_answer(f, b, run(b.model, true), o);
    // With the default gap too, which is a part of an objective that a failed split does not have.
    const FleetCounts before = fleet_agg_counts();
    SolverParams p = quiet();
    p.mip_rel_gap = SolverParams().mip_rel_gap;
    const SolveResult s = run(b.model, true, p);
    CHECK(s.status == (o.solutions > 0 ? Status::Optimal : Status::Infeasible));
    CHECK_EQ(s.has_solution, o.solutions > 0);
    if (s.has_solution) CHECK(s.objective <= o.best + 1e-6 + p.mip_rel_gap * std::abs(o.best));
    if (since(before).proven > 0) CHECK(s.has_solution);
  }
  const FleetCounts c = since(c0);
  std::printf("  %d fleets, %d without a solution; two solves each: %lld proven, %lld points left open, %lld without a point\n", count,
              infeasible, c.proven, c.open, c.no_point);
  CHECK(c.no_point > 0);
}

// A lifted point that misses a row is refused, and the ordinary solve gives the answer.
TEST(fleet_refuses_a_spoiled_point) {
  Rng rng(22);
  const milp_test::ScopedEnv env("MILP_DEBUG_FLEET_AGG", "6");
  for (int i = 0; i < 6; ++i) {
    const Fleet f = random_fleet(rng, kForms[i % 3], 2, 3);
    const Built b = build(f);
    const Oracle o = enumerate(f, b);
    const FleetCounts c0 = fleet_agg_counts();
    check_answer(f, b, run(b.model, true), o);
    CHECK_EQ(since(c0).no_point, 1);
    CHECK_EQ(since(c0).proven, 0);
  }
}

// Loads at the edge of the tolerance: a full vehicle is 9e-7 above its capacity, which the model's rows accept. Added up, such
// misses add up too, and divided by the capacity they would ask for one more route: every plan has to keep its image, without
// a miss, and what the attempt proves is the best of all these plans. The ordinary solve, which finishes the others, may pass
// over a plan with such a miss (with the switch off it often does): its answer is between that best and the best without one.
TEST(fleet_loads_at_the_tolerance) {
  for (const int kind : {0, 1, 2}) {  // the load in a row of its own; over the visits; in a column with a cost
    Rng rng(29);
    long long solutions = 0, full = 0;
    const FleetCounts c0 = fleet_agg_counts();
    const int count = milp_test::sanitized_count(40, 5);
    for (int i = 0; i < count; ++i) {
      Fleet f = random_fleet(rng, kind == 1 ? Form::Visits : Form::Arcs, draw(rng, 2, 3), 4);
      f.capacity.assign(f.capacity.size(), 3);
      for (int j = 1; j <= 4; ++j) f.demand[at(j)] = draw(rng, 1, 2), f.close[at(j)] = f.open[at(j)] + 20;
      f.over = 9e-7;
      if (kind == 2) f.load_cost = 2;
      else if (i % 2) f.unit = 1.0 / 3.0;
      const Built b = build(f);
      FleetAggregate a;
      REQUIRE(read(b.model, &a));
      CHECK(kind == 2 || a.load_cols > 0);
      const Images r = images(f, b, a);
      CHECK_EQ(r.none + r.outside + r.other_value, 0);
      double best = kInf, within = kInf;  // of all; of those with no vehicle above its capacity
      every_solution(f, b, false, [&](const std::vector<double>& x, double objective) {
        const double miss = b.model.violation(x).max();
        CHECK(miss <= 1e-6);
        ++solutions;
        full += miss > 8e-7;
        best = std::min(best, objective);
        if (miss <= 8e-7) within = std::min(within, objective);
      });
      const FleetCounts before = fleet_agg_counts();
      const SolveResult on = run(b.model, true);
      const bool proven = since(before).proven > 0;
      CHECK_EQ(on.status == Status::Optimal, on.has_solution);
      if (on.has_solution) {
        CHECK(b.model.violation(on.x).max() <= 1e-6);
        CHECK(on.objective >= best - 1e-5);
        CHECK(on.objective <= (proven ? best : within) + 1e-5);
      } else {
        CHECK(on.status == Status::Infeasible);
        CHECK(!proven && !is_finite(within));
      }
    }
    const FleetCounts c = since(c0);
    std::printf("  %lld solutions, %lld with a vehicle above its capacity; %lld proven, %lld points left open, %lld without a point\n",
                solutions, full, c.proven, c.open, c.no_point);
    CHECK(full > 0);
    CHECK(kind == 2 || c.proven > 0);  // no rule reads a load from a column
  }
}

// The same where a whole route hangs on it: 6 customers of 0.33333365 in 3 vehicles of 1. Three fit into one; the row for the
// fewest routes would say three routes, and the added up capacity of two vehicles would say five customers.
TEST(fleet_fewest_routes_at_the_tolerance) {
  for (const bool prizes : {false, true}) {
    Fleet f;
    f.customers = 6;
    f.demand.assign(7, 1), f.open.assign(7, 0), f.close.assign(7, 30), f.service.assign(7, 1), f.prize.assign(7, prizes ? 5 : 0);
    f.demand[0] = f.prize[0] = 0;
    for (int i = 0; i <= 6; ++i) {
      for (int j = 0; j <= 6; ++j) {
        if (i != j) f.arc.push_back({i, j}), f.length.push_back(1);
      }
    }
    const int K = prizes ? 2 : 3;
    f.cost.assign(at(K), std::vector<int>(f.arc.size(), 1));
    f.capacity.assign(at(K), 3), f.charge.assign(at(K), 0), f.barred.assign(at(K), {});
    f.over = 9.5e-7, f.unit = 1.0 / 3.0;
    const Built b = build(f);
    FleetAggregate a;
    REQUIRE(read(b.model, &a));
    CHECK_EQ(a.route_rows, prizes ? 0 : 1);
    const FleetCounts c0 = fleet_agg_counts();
    const SolveResult r = run(b.model, true);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, 8.0, 1e-6);  // six customers on two routes
    CHECK_EQ(since(c0).proven, 1);
  }
}

// The read looks at each entry a bounded number of times, whatever rows the vehicles have (here one over all of a vehicle's
// arcs, and a pair of arcs in each of many), and ends when the solve does. Without looks left for the optional rows it is
// weaker, not wrong.
TEST(fleet_read_is_bounded) {
  Rng rng(30);
  double per_entry[2] = {0.0, 0.0};
  for (const int turn : {0, 1}) {
    Fleet f = random_fleet(rng, Form::Arcs, 2, turn == 0 ? 10 : 40);
    f.load_cost = 1;
    Model m = build(f).model;
    std::vector<Index> major, minor;
    std::vector<double> value;
    for (Index j = 0; j < m.num_cols(); ++j) {
      for (Index e = m.A.begin(j); e < m.A.end(j); ++e) major.push_back(j), minor.push_back(m.A.index[e]), value.push_back(m.A.value[e]);
    }
    const Built b = build(f);
    for (int k = 0; k < 2; ++k) {
      for (int x = 0; x < f.arcs(); ++x) {
        const auto [i, j] = f.arc[at(x)];
        if (i == 0 || j <= i) continue;
        const auto back = std::find_if(f.arc.begin(), f.arc.end(), [&, i_ = i, j_ = j](const Arc& y) { return y.from == j_ && y.to == i_; });
        for (const size_t p : {at(x), static_cast<size_t>(back - f.arc.begin())}) {
          major.push_back(b.x[at(k)][p]), minor.push_back(m.num_rows()), value.push_back(1.0);
        }
        m.row_lb.push_back(-kInf), m.row_ub.push_back(1.0), m.row_names.push_back("pair");
      }
    }
    m.A = SparseMatrix::from_triplets(m.num_cols(), m.num_rows(), major, minor, value);
    FleetAggregate a;
    const char* why = "";
    long long looked = 0;
    REQUIRE(fleet_agg_read(m, &a, &why, &looked));
    per_entry[turn] = static_cast<double>(looked) / static_cast<double>(m.num_nonzeros());
    const Index columns = a.model.num_cols(), rows = a.model.num_rows();
    int asked = 0;
    for (int stop_at = 0;; ++stop_at) {  // the solve is over at any one of the times that the read asks
      asked = 0;
      const bool is = fleet_agg_read(m, &a, &why, &looked, 0, [&] { return asked++ >= stop_at; });
      if (is) break;
      CHECK(*why != '\0');
      CHECK(a.group.empty() && a.model.num_cols() == 0);
      if (stop_at > 40) stop_at += stop_at / 4;
    }
    CHECK(asked > 10);
    CHECK_EQ(a.model.num_cols(), columns);
    CHECK_EQ(a.model.num_rows(), rows);
  }
  std::printf("  looked at %.1f per entry with 10 customers, %.1f with 40\n", per_entry[0], per_entry[1]);
  CHECK(per_entry[1] < 1.5 * per_entry[0]);

  for (int i = 0; i < 12; ++i) {
    const Fleet f = random_fleet(rng, kForms[i % 3], 2, 4);
    const Built b = build(f);
    FleetAggregate a;
    REQUIRE(read(b.model, &a, nullptr, 8));
    CHECK_EQ(a.shared_rows + a.threshold_rows + a.load_cols + a.route_rows, 0);
    const Images r = images(f, b, a);
    CHECK_EQ(r.none + r.outside + r.other_value, 0);
    const milp_test::ScopedEnv env("MILP_DEBUG_FLEET_AGG", "8");
    check_answer(f, b, run(b.model, true), enumerate(f, b));
  }
}

// Vehicles that take many looks to compare are given up at 60 for each entry of the model, and a round more. Pairs of equal
// vehicles without a row that allows a customer one visit: each round takes one pair out and looks at the others again. Rings
// of arcs with one that costs more: the refinement tells one more place apart per round.
TEST(fleet_read_gives_up) {
  auto rings = [](int pairs, int nodes) {
    ModelBuilder m;
    for (int k = 0; k < 2 * pairs; ++k) {
      std::vector<Index> there, back;
      for (int i = 0; i < nodes; ++i) {
        there.push_back(m.add_col("a", i == 0 ? 50.0 + k / 2 : 1.0, 0.0, 1.0, VarType::Binary));
        back.push_back(m.add_col("b", 2.0, 0.0, 1.0, VarType::Binary));
      }
      for (int i = 0; i < nodes; ++i) {
        const int next = (i + 1) % nodes;
        const Index r = m.add_row("flow", 0.0, 0.0);
        m.add_coef(r, there[at(i)], 1.0), m.add_coef(r, there[at(next)], -1.0);
        m.add_coef(r, back[at(next)], 1.0), m.add_coef(r, back[at(i)], -1.0);
      }
    }
    return m.build();
  };
  auto looks = [](const Model& m, std::string* why) {
    FleetAggregate a;
    const char* reason = "";
    long long looked = 0;
    CHECK(!fleet_agg_read(m, &a, &reason, &looked));
    CHECK(a.group.empty() && a.model.num_cols() == 0);
    *why = reason;
    return static_cast<double>(looked) / static_cast<double>(m.num_nonzeros());
  };
  const std::string over = "the looks at its entries are used up";
  std::string why;
  for (const auto& [pairs, nodes, up] : {std::tuple(2, 4, false), std::tuple(40, 4, true), std::tuple(1, 200, true)}) {
    const double n = looks(rings(pairs, nodes), &why);
    std::printf("  %d pairs of vehicles with %d nodes: %.1f looks per entry, %s\n", pairs, nodes, n, why.c_str());
    CHECK_EQ(why == over, up);
    CHECK(n <= 66.0);
    CHECK_EQ(n > 60.0, up);
  }
  // The answer is the ordinary solve's.
  const Model m = rings(40, 4);
  const FleetCounts c0 = fleet_agg_counts();
  const SolveResult on = run(m, true), off = run(m, false);
  CHECK_EQ(since(c0).looked, 1);
  CHECK_EQ(since(c0).recognized, 0);
  CHECK(on.status == Status::Optimal && off.status == Status::Optimal);
  CHECK_EQ(on.objective, off.objective);
}

// What the attempt may take: a quarter of what the solve has, for the relaxation and the split together, and no more than a
// minute or so where that has no limit. A deterministic solve's part does not depend on how long its time limit is.
TEST(fleet_attempt_is_bounded) {
  Rng rng(31);
  Fleet f = random_fleet(rng, Form::Arcs, 2, 4);
  f.prize.assign(f.prize.size(), 0);
  f.capacity.assign(2, 30);
  for (int j = 1; j <= 4; ++j) f.close[at(j)] = f.open[at(j)] + 20;
  const Model m = build(f).model;
  for (const bool deterministic : {false, true}) {
    for (const auto& [limit, work] : {std::pair(kInf, -1.0), std::pair(3600.0, -1.0), std::pair(10.0, -1.0), std::pair(3600.0, 4e11),
                                      std::pair(kInf, 4e10), std::pair(10.0, 4e8), std::pair(kInf, 1.0)}) {
      if (!deterministic && work >= 0.0) continue;
      SolverParams p = quiet();
      p.deterministic = deterministic;
      p.time_limit = limit;
      p.work_limit = work;
      std::vector<SolverParams> inner;
      FleetRecord record;
      const FleetAttempt attempt = fleet_agg_solve(m, p, {}, Timer(), Logger(0), [&](const Model& other, const SolverParams& q) {
        inner.push_back(q);
        SolverParams plain = q;
        plain.time_limit = 60.0;
        return solve(other, plain);
      }, [](const std::vector<double>&, double) {}, &record);
      CHECK(attempt.answer.has_value());
      if (work == 1.0) {  // the read has used it up: no work is left, which is not the same as no limit
        REQUIRE(!inner.empty());
        CHECK_EQ(inner[0].work_limit, 0.0);
        CHECK(attempt.answer->status == Status::IterationLimit);
        continue;
      }
      REQUIRE(inner.size() == 2);
      if (deterministic) {
        const double most = work >= 0.0 ? std::min(work / 4.0, 5e10) : limit < kInf ? 1.5e10 : 5e10;
        CHECK(inner[0].work_limit > 0.89 * most && inner[0].work_limit <= 0.9 * most);
        CHECK(inner[1].work_limit >= 0.0999 * most && inner[1].work_limit <= most);
        CHECK(inner[0].time_limit > (limit == 10.0 ? 9.0 : 3000.0));  // the clock ends the solve, never the attempt alone
      } else {
        const double most = limit == 10.0 ? 2.5 : 60.0;
        CHECK(inner[0].time_limit > 0.8 * most && inner[0].time_limit <= 0.9 * most);
        CHECK(inner[1].time_limit >= 0.0999 * most && inner[1].time_limit <= most);
      }
    }
  }
}

// A bound that is better than the lifted point is none: it is dropped, and the ordinary solve gives the answer.
TEST(fleet_drops_a_wrong_bound) {
  Rng rng(32);
  const milp_test::ScopedEnv env("MILP_DEBUG_FLEET_AGG", "7");
  const FleetCounts c0 = fleet_agg_counts();
  for (int i = 0; i < 12; ++i) {
    Fleet f = random_fleet(rng, kForms[i % 3], 2, 3);
    f.maximize = i % 2 == 1;
    const Built b = build(f);
    check_answer(f, b, run(b.model, true), enumerate(f, b));
  }
  CHECK_EQ(since(c0).proven, 0);
  CHECK(since(c0).open > 0);
}

// Neither names nor the order of columns and rows matter: the same groups, sizes and answers.
TEST(fleet_in_any_order) {
  Rng rng(23);
  for (int i = 0; i < 12; ++i) {
    const Fleet f = random_fleet(rng, kForms[i % 3], 3, 4);
    const Built b = build(f);
    FleetAggregate a, other;
    REQUIRE(read(b.model, &a));
    for (int turn = 0; turn < 3; ++turn) {
      const Model m = shuffled(b.model, rng);
      REQUIRE(read(m, &other));
      CHECK_EQ(other.vehicles(), a.vehicles());
      CHECK_EQ(other.model.num_cols(), a.model.num_cols());
      CHECK_EQ(other.model.num_rows(), a.model.num_rows());
      CHECK_EQ(other.threshold_rows, a.threshold_rows);
      CHECK_EQ(other.load_rows, a.load_rows);
      if (turn > 0) continue;
      const SolveResult r = run(m, true), known = run(b.model, true);
      CHECK(r.status == known.status);
      if (known.has_solution) CHECK_NEAR(r.objective, known.objective, 1e-6);
      if (r.has_solution) CHECK(m.violation(r.x).max() <= 1e-6);
    }
  }
}

// What is no fleet of equal vehicles goes by.
TEST(fleet_reads_nothing_else) {
  FleetAggregate a;
  std::string why;
  Rng rng(24);
  // One arc column per pair of places, as a fleet already added up (popso's own generator of vehicle routing models).
  {
    const int n = 6;
    ModelBuilder m;
    std::vector<std::vector<Index>> x(at(n), std::vector<Index>(at(n), -1));
    std::vector<Index> load;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        if (i != j) x[at(i)][at(j)] = m.add_col("x", draw(rng, 1, 9), 0.0, 1.0, VarType::Binary);
      }
      load.push_back(m.add_col("u", 0.0, i == 0 ? 0.0 : 1.0, 10.0));
    }
    const Index out = m.add_row("out", -kInf, 2.0), balance = m.add_row("balance", 0.0, 0.0);
    for (int j = 1; j < n; ++j) {
      const Index in = m.add_row("in", 1.0, 1.0), leave = m.add_row("leave", 1.0, 1.0);
      for (int i = 0; i < n; ++i) {
        if (i == j) continue;
        m.add_coef(in, x[at(i)][at(j)], 1.0), m.add_coef(leave, x[at(j)][at(i)], 1.0);
        if (i == 0) continue;
        const Index r = m.add_row("order", -9.0, kInf);
        m.add_coef(r, load[at(j)], 1.0), m.add_coef(r, load[at(i)], -1.0), m.add_coef(r, x[at(i)][at(j)], -10.0);
      }
      m.add_coef(out, x[0][at(j)], 1.0), m.add_coef(balance, x[0][at(j)], 1.0), m.add_coef(balance, x[at(j)][0], -1.0);
    }
    const Model model = m.build();
    CHECK(!read(model, &a, &why));
    CHECK(why == "no nodes (equations with side 0)");
    const SolveResult on = run(model, true), off = run(model, false);
    CHECK(on.status == off.status);
    CHECK_NEAR(on.objective, off.objective, 1e-9);
    CHECK_EQ(on.stats.nodes, off.stats.nodes);
  }
  // Split service: a customer's demand over several visits, so no place is passed once.
  {
    Fleet f = random_fleet(rng, Form::Duties, 3, 4);
    Built b = build(f);
    for (Index r = b.model.num_rows() - 4; r < b.model.num_rows(); ++r) b.model.row_ub[r] = 3.0;
    CHECK(!read(b.model, &a, &why));
    CHECK(why == "customers without a row that allows one visit");
  }
  // One vehicle.
  {
    Fleet f = random_fleet(rng, Form::Arcs, 1, 4);
    CHECK(!read(build(f).model, &a, &why));
    CHECK(why == "no two vehicles alike");
  }
  // Not linear, or with a second objective.
  {
    Built b = build(random_fleet(rng, Form::Arcs, 2, 3));
    REQUIRE(read(b.model, &a));
    Model semi = b.model;
    semi.col_type[b.t[0][0]] = VarType::SemiContinuous;
    CHECK(!read(semi, &a, &why));
    CHECK(why == "not a linear model with one objective");
  }
}

TEST(fleet_leaves_to_the_ordinary_solve) {
  Rng rng(25);
  Fleet f = random_fleet(rng, Form::Arcs, 2, 4);
  f.prize = {0, 9, 9, 9, 9};
  const Built b = build(f);
  const Oracle o = enumerate(f, b);
  REQUIRE(o.solutions > 0);
  const SolveResult known = run(b.model, true);
  check_answer(f, b, known, o);
  const FleetCounts c0 = fleet_agg_counts();
  check_answer(f, b, run(b.model, true, quiet(), known.x), o);
  SolverParams p = quiet();
  p.duals = 2;
  check_answer(f, b, run(b.model, true, p), o);
  p = quiet();
  p.node_limit = 1000000;
  check_answer(f, b, run(b.model, true, p), o);
  {
    const milp_test::ScopedEnv env("MILP_CUTOFF", "1e9");
    check_answer(f, b, run(b.model, true), o);
  }
  CHECK_EQ(since(c0).looked, 0);
}

// Limits at every point of the attempt: never a wrong bound or a claim that is none, and the same again.
TEST(fleet_limits_of_the_solve) {
  Rng rng(26);
  Fleet f = random_fleet(rng, Form::Arcs, 3, 5);
  f.prize.assign(f.prize.size(), 0);
  f.capacity.assign(3, 12);
  for (int j = 1; j <= 5; ++j) f.close[at(j)] = f.open[at(j)] + 15;
  const Built b = build(f);
  const Oracle o = enumerate(f, b);
  REQUIRE(o.solutions > 0);
  const SolveResult whole = run(b.model, true);
  check_answer(f, b, whole, o);
  long long stopped = 0;
  for (int k = 0; k <= 12; ++k) {
    SolverParams p = quiet();
    p.work_limit = static_cast<double>(whole.stats.work) * k / 10.0;
    const SolveResult r = run(b.model, true, p), again = run(b.model, true, p);
    CHECK(r.status == Status::Optimal || r.status == Status::IterationLimit);
    CHECK(r.status == again.status && r.has_solution == again.has_solution && r.bound == again.bound && r.x == again.x);
    CHECK_EQ(r.stats.nodes, again.stats.nodes);
    CHECK_EQ(r.stats.work, again.stats.work);
    CHECK(r.bound <= o.best + 1e-6);
    if (r.has_solution) {
      CHECK(r.objective >= o.best - 1e-6);
      CHECK(b.model.violation(r.x).max() <= 1e-6);
    }
    if (r.status == Status::Optimal) CHECK_NEAR(r.objective, o.best, 1e-6);
    stopped += r.status != Status::Optimal;
  }
  CHECK(stopped > 0);
  SolverParams p = quiet();
  p.time_limit = 0.0;
  CHECK(run(b.model, true, p).status == Status::TimeLimit);
  std::atomic<bool> flag{true};
  p = quiet();
  p.interrupt = &flag;
  const SolveResult r = run(b.model, true, p);
  CHECK(r.status == Status::Interrupted);
  CHECK(r.bound <= o.best + 1e-6);
}

TEST(fleet_callback_and_trace) {
  Rng rng(27);
  Fleet f = random_fleet(rng, Form::Visits, 3, 4);
  f.prize.assign(f.prize.size(), 0);
  for (int j = 1; j <= 4; ++j) f.close[at(j)] = f.open[at(j)] + 15;
  const Built b = build(f);
  const Oracle o = enumerate(f, b);
  REQUIRE(o.solutions > 0);
  for (const bool stop : {false, true}) {
    int calls = 0;
    std::vector<double> last;
    SolverParams p = quiet();
    p.trace_incumbents = true;
    p.on_incumbent = [&](const std::vector<double>& x, double objective, double) {
      ++calls;
      REQUIRE(x.size() == static_cast<size_t>(b.model.num_cols()));  // the model's columns, never the relaxation's
      CHECK(b.model.violation(x).max() <= 1e-6);
      CHECK_NEAR(b.model.objective_value(x), objective, 1e-9);
      last = x;
      return stop;
    };
    const FleetCounts c0 = fleet_agg_counts();
    const SolveResult r = run(b.model, true, p);
    CHECK_EQ(since(c0).recognized, 1);
    CHECK(calls > 0 && !r.incumbent_trace.empty());
    if (!stop) {
      check_answer(f, b, r, o);
      CHECK(last == r.x);
    } else {
      CHECK(r.has_solution);
    }
  }
}

// With several threads and without the deterministic mode the answers are the same.
TEST(fleet_with_threads) {
  Rng rng(28);
  int offers = 0;
  for (int i = 0; i < 6; ++i) {
    const Fleet f = random_fleet(rng, kForms[i % 3], 3, 4);
    const Built b = build(f);
    const Oracle o = enumerate(f, b);
    SolverParams p = quiet();
    p.threads = 2;
    p.deterministic = i >= 3;
    p.time_limit = 60.0;
    const FleetCounts c0 = fleet_agg_counts();
    const SolveResult r = run(b.model, true, p);
    check_answer(f, b, r, o);
    if (p.deterministic || since(c0).proven == 0) continue;
    // An offered solution (SolverParams::offered) has the model's columns: the two models solved here never see it.
    OfferedSolution offered;
    offered.x = r.x, offered.key = f.maximize ? -r.objective : r.objective;
    p.offered = &offered;
    check_answer(f, b, run(b.model, true, p), o);
    CHECK_EQ(since(c0).proven, 2);
    CHECK(!offered.read);
    ++offers;
  }
  CHECK(offers > 0);
}

// The aggregation ends within the gap that the solve allows: its answer can be worse than an offered solution, which is
// then the answer (T-1395's review). The status stays, and the bound is none that the offer passes.
// The offer is read only where the aggregation's own answer is worse. With four customers that is so only where a point of
// the feasibility jump, a thread of its own also in a solve with one thread, comes before the search's better one: a race
// that under load no case won in 1 to 3 runs of 100 (T-1430). So these are asked for the right answer only, and the offers
// are counted with five customers, one thread and no feasibility jump, where the search's own answer is worse in some cases
// and no other thread gives it points.
TEST(fleet_takes_a_better_offer_within_the_gap) {
  int taken = 0;
  for (const bool count : {false, true}) {
    const int threads = count ? 1 : 2, customers = count ? 5 : 4;
    milp_test::ScopedSwitch no_fj;
    if (count) no_fj.set(OnceSwitch::NoFj, 1.0);
    for (int i = 0; i < 120; ++i) {
      Rng rng(1000 + i % 60);
      Fleet f = random_fleet(rng, kForms[i % 3], 3, customers);
      f.maximize = i >= 60;
      const Built b = build(f);
      const double sense = f.maximize ? -1.0 : 1.0;
      OfferedSolution offered;
      offered.key = kInf;
      every_solution(f, b, false, [&](const std::vector<double>& x, double objective) {
        if (sense * objective < offered.key) offered.key = sense * objective, offered.x = x;
      });
      if (offered.x.empty()) continue;
      const double best = offered.key;
      SolverParams p = quiet();
      p.threads = threads;
      p.deterministic = false;
      p.time_limit = 60.0;
      p.mip_rel_gap = 0.3;
      p.offered = &offered;
      const FleetCounts c0 = fleet_agg_counts();
      const SolveResult r = run(b.model, true, p);
      CHECK(r.status == Status::Optimal);
      REQUIRE(r.has_solution);
      CHECK_NEAR(sense * r.objective, best, 1e-6);
      CHECK(sense * r.bound <= sense * r.objective + 1e-9);
      CHECK(b.model.violation(r.x).max() <= 1e-6);
      CHECK_NEAR(b.model.objective_value(r.x), r.objective, 1e-9);
      if (count && since(c0).proven == 1 && offered.read) ++taken;
    }
  }
  CHECK(taken > 0);
}

// An offer that is better by the feasibility tolerance alone, its arcs taken a little less than once, replaces no answer
// that is proven: its integers are rounded first (settle_offered). Within a wide gap the answer is the rounded offer.
TEST(fleet_offer_within_the_tolerance) {
  int closed = 0, wide = 0;
  for (int i = 0; i < 120; ++i) {
    Rng rng(2000 + i / 2);
    Fleet f = random_fleet(rng, Form::Arcs, 3, 4);
    f.timed = false;
    f.maximize = i % 4 >= 2;
    const Built b = build(f);
    const double sense = f.maximize ? -1.0 : 1.0;
    OfferedSolution offered;
    double best = kInf;
    every_solution(f, b, false, [&](const std::vector<double>& x, double objective) {
      if (sense * objective < best) best = sense * objective, offered.x = x;
    });
    if (offered.x.empty()) continue;
    for (const std::vector<Index>& arcs : b.x) {
      for (const Index j : arcs) {
        if (offered.x[j] > 0.5 && sense * b.model.obj[j] > 0.0) offered.x[j] -= 4e-7;
      }
    }
    offered.key = sense * b.model.objective_value(offered.x);
    if (!(offered.key < best - 1e-7)) continue;  // nobody drives
    CHECK(b.model.violation(offered.x).max() <= 1e-6);
    SolverParams p = quiet();
    p.threads = 2;
    p.deterministic = false;
    p.time_limit = 60.0;
    if (i % 2) p.mip_rel_gap = 0.3;
    p.offered = &offered;
    const FleetCounts c0 = fleet_agg_counts();
    const SolveResult r = run(b.model, true, p);
    CHECK(offered.read);
    CHECK(r.status == Status::Optimal);
    REQUIRE(r.has_solution);
    CHECK_NEAR(sense * r.objective, best, 1e-8);
    CHECK(sense * r.bound <= sense * r.objective + 1e-9);
    CHECK(b.model.violation(r.x).max() <= 1e-6);
    if (i % 2 == 0) CHECK_NEAR(r.bound, r.objective, 1e-8);
    if (since(c0).proven == 1) ++(i % 2 ? wide : closed);
  }
  CHECK(closed > 0 && wide > 0);
}
