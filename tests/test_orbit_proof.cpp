// MILP_ORBIT_PROOF (T-1418; on by default, 0 off): infeasible by symmetry, a cut loop on the LP folded over the column
// orbits with cuts averaged over them (cuts/orbit_proof.hpp). A fault there is a false INFEASIBLE. So: small models of
// equal blocks and of cyclic rows against an exact reference, and the same with averaged cuts that are one unit too strong,
// which the reference has to notice; the classes (orbits, not a refinement's cells); the averaged cut and the ray by hand;
// shift plans of neos-3988577-wolgan's shape on both sides of the edge; and where the search has to stay out of it or stop
// it.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iterator>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/sparse.hpp"
#include "milp/core/timer.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/cuts/orbit_proof.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/symmetry.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

MipProblem problem(ModelBuilder& b) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  return p;
}

// wolgan's shape, small (private/analysis/t1408/scripts/shiftplan.py): `persons` persons, 6 periods, one shift a person
// without a gap and of at most 5 periods; x[p][t]: p works in period t, s[p][t]: p's shift begins there. Nobody covers the
// first and the last period, whose demands together are persons + over: with over = 1 there is no plan, and the LP has a
// point in both. long_person: the last person's shift may have all 6 periods.
constexpr Index kPeriods = 6;

Model shift_plan(Index persons, int over, bool long_person = false) {
  ModelBuilder b;
  const auto x = [](Index p, Index t) { return 2 * kPeriods * p + t; };
  const auto s = [](Index p, Index t) { return 2 * kPeriods * p + kPeriods + t; };
  for (Index p = 0; p < persons; ++p) {
    for (const char kind : {'x', 's'}) {
      for (Index t = 0; t < kPeriods; ++t) {
        b.add_col(kind + std::to_string(p) + "_" + std::to_string(t), kind == 'x' ? 1.0 : 0.0, 0.0, 1.0, VarType::Integer);
      }
    }
  }
  Index r = 0;
  const auto row = [&](double lo, double hi) {
    b.add_row("r" + std::to_string(r), lo, hi);
    return r++;
  };
  for (Index p = 0; p < persons; ++p) {
    for (Index t = 0; t < kPeriods; ++t) {
      const Index i = row(0.0, kInf);
      b.add_coef(i, s(p, t), 1.0), b.add_coef(i, x(p, t), -1.0);
      if (t > 0) b.add_coef(i, x(p, t - 1), 1.0);
    }
    const Index one = row(-kInf, 1.0);
    for (Index t = 0; t < kPeriods; ++t) b.add_coef(one, s(p, t), 1.0);
    const Index length = row(-kInf, long_person && p + 1 == persons ? kPeriods : kPeriods - 1);
    for (Index t = 0; t < kPeriods; ++t) b.add_coef(length, x(p, t), 1.0);
  }
  const int first = (6 * persons + 9) / 10;
  for (Index t = 0; t < kPeriods; ++t) {
    const Index i = row(t == 0 ? first : t + 1 < kPeriods ? (3 * persons) / 10 : persons - first + over, kInf);
    for (Index p = 0; p < persons; ++p) b.add_coef(i, x(p, t), 1.0);
  }
  return b.build();
}

MipProblem shift_problem(Index persons, int over, bool long_person = false) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(shift_plan(persons, over, long_person), &p));
  return p;
}

// A point of the plan with over = 0: the first persons work in the periods 0 to 4, the others in 1 to 5.
std::vector<double> shift_point(Index persons) {
  std::vector<double> x(static_cast<size_t>(2 * kPeriods * persons), 0.0);
  const Index first = (6 * persons + 9) / 10;
  for (Index p = 0; p < persons; ++p) {
    const Index from = p < first ? 0 : 1;
    for (Index t = from; t < from + kPeriods - 1; ++t) x[static_cast<size_t>(2 * kPeriods * p + t)] = 1.0;
    x[static_cast<size_t>(2 * kPeriods * p + kPeriods + from)] = 1.0;
  }
  return x;
}

SolverParams params() {
  SolverParams sp;
  sp.verbosity = 0;
  sp.threads = 1;
  sp.deterministic = true;
  sp.seed = 1;
  sp.node_limit = 20000;
  sp.mem_limit_mb = milp_test::kTestMemLimitMb;
  return sp;
}

MipResult search(const MipProblem& p, bool on, const SearchOptions& so = {}, const SolverParams& sp = params()) {
  const milp_test::ScopedEnv env("MILP_ORBIT_PROOF", on ? "1" : "0");  // read per search
  Timer timer;
  return branch_and_bound(p, sp, Logger(0), timer, so);
}

bool same_search(const MipResult& a, const MipResult& b) {
  return a.status == b.status && a.nodes == b.nodes && a.lp_iterations == b.lp_iterations &&
         a.has_solution == b.has_solution && a.objective == b.objective && a.bound == b.bound;
}

OrbitClasses orbits_of(const MipProblem& p) { return orbit_classes(detect_symmetry(p, SymmetryOptions()), p.num_cols()); }

OrbitProof prove(const MipProblem& p, const OrbitClasses& c, double shift = 0.0) {
  OrbitProofOptions o;
  o.shift = shift;
  return orbit_proof(p, c, o);
}

// The stop that only the proof sees, for the time of the scope.
struct StopAt {
  explicit StopAt(OrbitPoll at, int from = 1) { set_orbit_proof_stop(at, from); }
  ~StopAt() { set_orbit_proof_stop(OrbitPoll::None); }
  StopAt(const StopAt&) = delete;
  StopAt& operator=(const StopAt&) = delete;
};

// At most one end of each edge, on a ring of 6 nodes beside two triangles, and at least `some` nodes. Every node has two
// neighbours: a refinement leaves one cell of 12, and no symmetry maps the ring onto the triangles. At most 3 + 1 + 1 nodes.
MipProblem ring_and_triangles(double some) {
  ModelBuilder b;
  for (int j = 0; j < 12; ++j) b.add_col("x" + std::to_string(j), 1.0, 0.0, 1.0, VarType::Integer);
  Index r = 0;
  const auto edge = [&](Index i, Index j) {
    b.add_row("e" + std::to_string(r), -kInf, 1.0);
    b.add_coef(r, i, 1.0), b.add_coef(r, j, 1.0);
    ++r;
  };
  for (Index i = 0; i < 6; ++i) edge(i, (i + 1) % 6);
  for (const Index t : {6, 9}) edge(t, t + 1), edge(t + 1, t + 2), edge(t, t + 2);
  b.add_row("some", some, kInf);
  for (Index j = 0; j < 12; ++j) b.add_coef(r, j, 1.0);
  return problem(b);
}

// A small whole-number model with a symmetry group, and whether it has a point and its least cost by enumeration
// (private/analysis/t1408/scripts/orbtest.py).
struct Small {
  MipProblem p;
  bool feasible = false;
  double best = kInf;
};

using Rng = std::mt19937;

int below(Rng& rng, int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); }

int pick(Rng& rng, const std::vector<int>& of) { return of[static_cast<size_t>(below(rng, static_cast<int>(of.size())))]; }

struct Side {
  double lo = -kInf, hi = kInf;
  bool holds(int v) const { return v >= lo && v <= hi; }
};

// A row's side near the activity of some point.
Side side(Rng& rng, int activity, int slack) {
  Side s;
  const int k = below(rng, 20);
  if (k < 9) {
    s.hi = activity + slack;
  } else if (k < 16) {
    s.lo = activity - slack;
  } else {
    s.lo = s.hi = activity + (below(rng, 10) < 3 ? slack : 0);
  }
  return s;
}

int dot(const std::vector<int>& a, const std::vector<int>& x) {
  int s = 0;
  for (size_t j = 0; j < a.size(); ++j) s += a[j] * x[j];
  return s;
}

void add_row(ModelBuilder& b, Index& r, const Side& s, const std::vector<std::pair<Index, int>>& row) {
  b.add_row("r" + std::to_string(r), s.lo, s.hi);
  for (const auto& [j, a] : row) b.add_coef(r, j, a);
  ++r;
}

// One or two kinds of equal blocks with rows of their own, tied by one to three rows over all blocks (persons and demands).
// Reference: every pattern of a block, then the least cost of each reachable vector of the tying rows' activities.
Small blocks(Rng& rng) {
  ModelBuilder b;
  Index n = 0, r = 0;
  const size_t ties = static_cast<size_t>(1 + below(rng, 3));
  std::vector<std::vector<std::pair<Index, int>>> tie(ties);
  std::vector<int> star(ties, 0);
  std::map<std::vector<int>, int> reach{{star, 0}};
  const int kinds = pick(rng, {1, 1, 2});
  struct Own {
    Side s;
    std::vector<int> a;
  };
  std::vector<std::pair<Side, std::vector<std::pair<Index, int>>>> rows;
  for (int k = 0; k < kinds; ++k) {
    const int count = 3 + below(rng, k == 0 ? 6 : 3);
    const size_t cols = static_cast<size_t>(2 + below(rng, 4));
    std::vector<int> ub(cols), cost(cols);
    for (int& v : ub) v = pick(rng, {1, 1, 1, 1, 2});
    for (int& v : cost) v = below(rng, 13) - 6;
    std::vector<std::vector<int>> pattern{std::vector<int>(cols, 0)};
    for (size_t j = 0; j < cols; ++j) {
      const size_t had = pattern.size();
      for (int v = 1; v <= ub[j]; ++v) {
        for (size_t q = 0; q < had; ++q) pattern.push_back(pattern[q]), pattern.back()[j] = v;
      }
    }
    std::vector<Own> own;
    for (int i = 1 + below(rng, 3); i > 0; --i) {
      std::vector<int> a(cols);
      for (int& v : a) v = pick(rng, {0, 1, 1, 2, 3, -1, -2, 5});
      if (static_cast<size_t>(std::count(a.begin(), a.end(), 0)) + 2 > cols) continue;
      const int at = dot(a, pattern[static_cast<size_t>(below(rng, static_cast<int>(pattern.size())))]);
      const Side s = side(rng, at, pick(rng, {0, 0, 1}));
      std::vector<std::vector<int>> kept;
      std::copy_if(pattern.begin(), pattern.end(), std::back_inserter(kept), [&](const auto& x) { return s.holds(dot(a, x)); });
      if (kept.size() < 2) continue;
      pattern = std::move(kept);
      own.push_back({s, a});
    }
    std::vector<std::vector<int>> w(ties, std::vector<int>(cols));
    for (auto& v : w) {
      for (int& a : v) a = pick(rng, {0, 1, 1, 1, 2, 3});
    }
    const auto activity = [&](const std::vector<int>& x) {
      std::vector<int> q;
      for (const auto& v : w) q.push_back(dot(v, x));
      return q;
    };
    std::map<std::vector<int>, int> least;
    for (const auto& x : pattern) {
      const auto it = least.emplace(activity(x), dot(cost, x)).first;
      it->second = std::min(it->second, dot(cost, x));
    }
    for (int q = 0; q < count; ++q) {
      for (size_t j = 0; j < cols; ++j) {
        b.add_col("x" + std::to_string(n + static_cast<Index>(j)), cost[j], 0.0, ub[j], VarType::Integer);
      }
      const auto over = [&](const std::vector<int>& a, std::vector<std::pair<Index, int>>& row) {
        for (size_t j = 0; j < cols; ++j) {
          if (a[j] != 0) row.push_back({n + static_cast<Index>(j), a[j]});
        }
      };
      for (const Own& o : own) {
        rows.push_back({o.s, {}});
        over(o.a, rows.back().second);
      }
      for (size_t t = 0; t < ties; ++t) over(w[t], tie[t]);
      const std::vector<int> some = activity(pattern[static_cast<size_t>(below(rng, static_cast<int>(pattern.size())))]);
      for (size_t t = 0; t < ties; ++t) star[t] += some[t];
      n += static_cast<Index>(cols);
      std::map<std::vector<int>, int> next;
      for (const auto& [at, c] : reach) {
        for (const auto& [d, e] : least) {
          std::vector<int> to = at;
          for (size_t t = 0; t < ties; ++t) to[t] += d[t];
          const auto it = next.emplace(std::move(to), c + e).first;
          it->second = std::min(it->second, c + e);
        }
      }
      reach = std::move(next);
    }
  }
  Small m;
  std::vector<Side> sides;
  for (const int s : star) sides.push_back(side(rng, s, pick(rng, {0, 0, 0, 1, -1})));
  for (size_t t = 0; t < ties; ++t) {
    if (tie[t].empty()) sides[t] = Side{};
    else rows.push_back({sides[t], tie[t]});
  }
  for (const auto& [s, row] : rows) add_row(b, r, s, row);
  for (const auto& [at, c] : reach) {
    bool fits = true;
    for (size_t t = 0; t < ties; ++t) fits = fits && sides[t].holds(at[t]);
    if (fits) m.feasible = true, m.best = std::min(m.best, static_cast<double>(c));
  }
  m.p = problem(b);
  return m;
}

// One or two rings of columns and rows that go round with them. Reference: every point.
Small cyclic(Rng& rng) {
  const int rings = pick(rng, {1, 1, 2});
  const int n = rings == 1 ? 6 + below(rng, 7) : 4 + below(rng, 4), all = rings * n;
  ModelBuilder b;
  std::vector<int> cost;
  for (int q = 0; q < rings; ++q) {
    const int c = pick(rng, {-3, -2, -1, -1, 1, 1, 2, 3});
    for (int j = 0; j < n; ++j) cost.push_back(c);
  }
  for (int j = 0; j < all; ++j) b.add_col("x" + std::to_string(j), cost[static_cast<size_t>(j)], 0.0, 1.0, VarType::Integer);
  std::vector<std::vector<int>> points;
  for (unsigned v = 0; v < 1U << all; ++v) {
    std::vector<int> x(static_cast<size_t>(all));
    for (int j = 0; j < all; ++j) x[static_cast<size_t>(j)] = (v >> j) & 1U;
    points.push_back(std::move(x));
  }
  const std::vector<std::vector<int>> every = points;
  Index r = 0;
  for (int i = 1 + below(rng, 3); i > 0; --i) {
    std::vector<int> a(static_cast<size_t>(all), 0);
    for (int left = 2 + below(rng, std::min(6, all) - 1); left > 0;) {
      int& v = a[static_cast<size_t>(below(rng, all))];
      if (v != 0) continue;
      v = pick(rng, {1, 1, 1, 2, 3, -1});
      --left;
    }
    const Side s = side(rng, dot(a, every[static_cast<size_t>(below(rng, static_cast<int>(every.size())))]), pick(rng, {0, 0, 1}));
    for (int by = 0; by < n; ++by) {
      std::vector<int> turned(static_cast<size_t>(all), 0);
      std::vector<std::pair<Index, int>> row;
      for (int j = 0; j < all; ++j) {
        const int to = (j / n) * n + (j % n + by) % n;
        turned[static_cast<size_t>(to)] = a[static_cast<size_t>(j)];
      }
      for (int j = 0; j < all; ++j) {
        if (turned[static_cast<size_t>(j)] != 0) row.push_back({j, turned[static_cast<size_t>(j)]});
      }
      add_row(b, r, s, row);
      points.erase(std::remove_if(points.begin(), points.end(), [&](const auto& x) { return !s.holds(dot(turned, x)); }), points.end());
    }
  }
  Small m;
  for (const auto& x : points) m.feasible = true, m.best = std::min(m.best, static_cast<double>(dot(cost, x)));
  m.p = problem(b);
  return m;
}

// The same model with every side tighter by `by`: with less than the feasibility tolerance of 1e-6 its points are points still,
// and each that stands at a side misses it. An equation moves as a whole. Alike rows stay alike, so the group stays too.
MipProblem tightened(MipProblem p, double by) {
  for (Index i = 0; i < p.num_rows(); ++i) {
    const bool equation = p.row_lb[i] == p.row_ub[i];
    if (is_finite(p.row_lb[i])) p.row_lb[i] += by;
    if (is_finite(p.row_ub[i])) p.row_ub[i] += equation ? by : -by;
  }
  return p;
}

// `persons` persons, each in 3 of 6 periods, at most 2 of them even ones, and at most half of the persons in each period. "At
// least 3" is a * sum >= 1 with a just below 1/3: a = 0.3333333 misses the side by 1e-7, 0.333332 by 4e-6. The folded LP adds
// these misses up over the persons (the review of T-1418).
Model thirds_plan(Index persons, double a) {
  ModelBuilder b;
  const auto x = [](Index p, Index t) { return kPeriods * p + t; };
  for (Index p = 0; p < persons; ++p) {
    for (Index t = 0; t < kPeriods; ++t) {
      b.add_col("x" + std::to_string(p) + "_" + std::to_string(t), 1.0 + (7 * t) % 5, 0.0, 1.0, VarType::Integer);
    }
  }
  Index r = 0;
  const auto row = [&](double lo, double hi) {
    b.add_row("r" + std::to_string(r), lo, hi);
    return r++;
  };
  for (Index p = 0; p < persons; ++p) {
    const Index least = row(1.0, kInf), most = row(-kInf, 3.0), even = row(-kInf, 2.0);
    for (Index t = 0; t < kPeriods; ++t) {
      b.add_coef(least, x(p, t), a), b.add_coef(most, x(p, t), 1.0);
      if (t % 2 == 0) b.add_coef(even, x(p, t), 1.0);
    }
  }
  for (Index t = 0; t < kPeriods; ++t) {
    const Index i = row(-kInf, persons / 2);
    for (Index p = 0; p < persons; ++p) b.add_coef(i, x(p, t), 1.0);
  }
  return b.build();
}

}  // namespace

// The loop alone, on the orbits that there are: no verdict on a model with a point, many on models without one. With every
// averaged cut one unit too strong some of the first must come out infeasible: the reference sees such a fault.
TEST(orbit_proof_enumeration) {
  Rng rng(1418);
  const int models = milp_test::sanitized_count(800, 8);
  int none = 0, folded = 0, cut = 0, proved[2] = {0, 0}, wrong = 0, control = 0;
  for (int k = 0; k < models; ++k) {
    const int kind = below(rng, 5) < 3 ? 0 : 1;
    const Small m = kind == 0 ? blocks(rng) : cyclic(rng);
    none += !m.feasible;
    const OrbitClasses c = orbits_of(m.p);
    if (c.num() == m.p.num_cols()) continue;
    const OrbitProof o = prove(m.p, c);
    CHECK(o.stats.ran);
    ++folded;
    cut += o.stats.added > 0;
    if (o.stats.proved) ++(m.feasible ? wrong : proved[kind]);
    if (m.feasible) control += prove(m.p, c, 1.0).stats.proved;
  }
  std::printf("  %d models, %d without a point; folded %d, with averaged cuts %d; proved %d (blocks) + %d (cyclic), wrong %d; control %d wrong\n",
              models, none, folded, cut, proved[0], proved[1], wrong, control);
  CHECK_EQ(wrong, 0);
  CHECK(folded > models / 2);
  CHECK(cut > models / 20);
  CHECK(proved[0] > 0 && proved[1] > 0);
  CHECK(control > 0);
}

// Points that miss rows within the feasibility tolerance are points: with every side tighter by 9e-7 the loop claims nothing on
// a model that has one, although the folded LP adds the misses up to a ray whose margin is above 0 (the control). Models
// without a point that miss by whole units are still proved.
TEST(orbit_proof_enumeration_within_tolerance) {
  Rng rng(1419);
  const int models = milp_test::sanitized_count(800, 8);
  int thin = 0, proved = 0, wrong = 0;
  for (int k = 0; k < models; ++k) {
    Small m = below(rng, 5) < 3 ? blocks(rng) : cyclic(rng);
    m.p = tightened(std::move(m.p), 9e-7);
    const OrbitClasses c = orbits_of(m.p);
    if (c.num() == m.p.num_cols()) continue;
    const OrbitProof o = prove(m.p, c);
    thin += m.feasible && o.stats.margin > 0.0;
    wrong += m.feasible && o.stats.proved;
    proved += !m.feasible && o.stats.proved;
  }
  std::printf("  %d models: proved %d, wrong %d; a margin above 0 on %d that have a point\n", models, proved, wrong, thin);
  CHECK_EQ(wrong, 0);
  CHECK(proved > 0);
  CHECK(thin > 0);
}

// Whole searches with the switch on: the reference's status and optimum, and without a proof the search without the switch.
TEST(orbit_proof_enumeration_searches) {
  Rng rng(8141);
  const int models = milp_test::sanitized_count(500, 10);
  int ran = 0, proved = 0;
  SolverParams sp = params();
  sp.mip_rel_gap = 0.0;
  for (int k = 0; k < models; ++k) {
    const Small m = below(rng, 5) < 3 ? blocks(rng) : cyclic(rng);
    const MipResult on = search(m.p, true, {}, sp);
    CHECK_EQ(on.status, m.feasible ? Status::Optimal : Status::Infeasible);
    if (m.feasible) CHECK_NEAR(on.objective, m.best, 1e-6 * std::max(1.0, std::abs(m.best)));
    ran += on.orbit_proof.ran;
    proved += on.orbit_proof.proved;
    if (on.orbit_proof.proved) {
      CHECK_EQ(on.nodes, 0LL);
    } else {
      CHECK(same_search(on, search(m.p, false, {}, sp)));
    }
  }
  std::printf("  %d models: the loop ran on %d and proved %d\n", models, ran, proved);
  CHECK(ran > 0);
  CHECK(proved > 0);
}

// The classes are the group's orbits. Over the cells of a refinement the same loop calls a model with a point infeasible.
TEST(orbit_proof_classes_are_orbits) {
  const MipProblem p = ring_and_triangles(5.0);
  const Symmetry s = detect_symmetry(p, SymmetryOptions());
  CHECK_EQ(s.coarse, 1);
  const OrbitClasses c = orbit_classes(s, p.num_cols());
  REQUIRE(c.num() == 2);
  CHECK_EQ(c.size[0], 6);
  CHECK_EQ(c.size[1], 6);
  CHECK_EQ(c.first[0], 0);
  CHECK_EQ(c.first[1], 6);
  for (Index j = 0; j < 12; ++j) CHECK_EQ(c.of[j], j < 6 ? 0 : 1);
  const OrbitProof right = prove(p, c);
  CHECK(right.stats.ran && right.stats.added > 0);
  CHECK(!right.stats.proved);
  OrbitClasses cell;
  cell.of.assign(12, 0), cell.size = {12}, cell.first = {0};
  CHECK(prove(p, cell).stats.proved);  // the triangle's clique over the cell: at most 4, and 5 is feasible
  CHECK(search(p, true).status == Status::Optimal);
  // One more than there is room for.
  const MipProblem q = ring_and_triangles(6.0);
  CHECK(prove(q, orbits_of(q)).stats.proved);
  const MipResult r = search(q, true);
  CHECK(r.status == Status::Infeasible);
  CHECK(r.orbit_proof.proved);
  CHECK_EQ(r.nodes, 0LL);
}

// Without generators every column is an orbit of its own; the members that a generator moves are joined along its cycles.
TEST(orbit_proof_classes_of_generators) {
  Symmetry s;
  CHECK_EQ(orbit_classes(s, 4).num(), 4);
  s.gens = {{{1, 4}, {4, 1}}, {{2, 3}, {3, 5}, {5, 2}}, {{0, 4}, {4, 0}}};
  const OrbitClasses c = orbit_classes(s, 7);
  CHECK(c.of == (std::vector<Index>{0, 0, 1, 1, 0, 1, 2}));
  CHECK(c.size == (std::vector<Index>{3, 3, 1}));
  CHECK(c.first == (std::vector<Index>{0, 2, 6}));
}

// An averaged cut by hand: its coefficients, its side and its carry; terms that cancel within an orbit.
TEST(orbit_proof_fold_cut) {
  OrbitClasses c;
  c.of = {0, 0, 0, 1, 1, 1, 1, 1, 1, 2}, c.size = {3, 6, 1}, c.first = {0, 3, 9};
  MipProblem f;
  f.col_lb = {3.0, 0.0, -kInf}, f.col_ub = {6.0, 6.0, kInf};
  Cut k, out;
  k.origin = "test";
  k.idx = {3, 0, 4, 1}, k.val = {1.0, 2.0, 3.0, 4.0}, k.rhs = 5.0, k.tol = 0.25;
  // (2 + 4) / 3 z_0 + (1 + 3) / 6 z_1 <= 5, times the smaller orbit's 3.
  REQUIRE(fold_cut(c, f, k, &out));
  CHECK(out.idx == (std::vector<Index>{0, 1}));
  CHECK_NEAR(out.val[0], 6.0, 1e-15);
  CHECK_NEAR(out.val[1], 2.0, 1e-15);
  CHECK_EQ(out.rhs, 15.0);
  CHECK_EQ(out.tol, 0.75);
  // Exactly 0: the orbit leaves, the side stays. 1 / 6 z_1 <= 5, times 3.
  k.idx = {0, 1, 3}, k.val = {2.0, -2.0, 1.0}, k.rhs = 5.0, k.tol = 0.0;
  REQUIRE(fold_cut(c, f, k, &out));
  CHECK(out.idx == (std::vector<Index>{1}));
  CHECK_EQ(out.val[0], 0.5);
  CHECK_EQ(out.rhs, 15.0);
  // 0.1 + 0.2 - 0.3 is not 0 in doubles: no coefficient of 1e-17, and the side no tighter than without the rounding.
  k.idx = {0, 1, 2, 3}, k.val = {0.1, 0.2, -0.3, 1.0};
  REQUIRE(fold_cut(c, f, k, &out));
  CHECK(out.idx == (std::vector<Index>{1}));
  CHECK_NEAR(out.rhs, 15.0, 1e-14);
  // A larger rest a beside larger terms, +-0.5 beside 1e9: a z_0 + 0.5 z_1 <= 15 without its first term is valid with the
  // side 15 - a z_0 at the z_0 in [3, 6] where that is largest: at 3 for a positive rest, at 6 for a negative one.
  for (const double a : {0.5, -0.5}) {
    k.val = {1e9, -1e9 + a, 0.0, 1.0};
    REQUIRE(fold_cut(c, f, k, &out));
    CHECK(out.idx == (std::vector<Index>{1}));
    CHECK_EQ(out.val[0], 0.5);
    CHECK_NEAR(out.rhs, a > 0.0 ? 13.5 : 18.0, 1e-9);
  }
  // No finite bound on the side that counts: no cut.
  f.col_lb[0] = -kInf;
  k.val = {1e9, -1e9 + 0.5, 0.0, 1.0};
  CHECK(!fold_cut(c, f, k, &out));
  k.val = {1e9, -1e9 - 0.5, 0.0, 1.0};
  CHECK(fold_cut(c, f, k, &out));
}

// The folded LP: equal rows are one, their sum; a point that is constant on the orbits has the same activities.
TEST(orbit_proof_folded_problem) {
  const Index persons = 10;
  const MipProblem p = shift_problem(persons, 0);
  const OrbitClasses c = orbits_of(p);
  REQUIRE(c.num() == 2 * kPeriods);
  const FoldedProblem f = fold_problem(p, c);
  CHECK_EQ(f.p.num_cols(), 2 * kPeriods);
  CHECK_EQ(f.p.num_rows(), kPeriods + 2 + kPeriods);  // one person's rows, and the demands
  std::vector<double> x(static_cast<size_t>(p.num_cols())), z(static_cast<size_t>(c.num()));
  for (size_t k = 0; k < z.size(); ++k) z[k] = 0.25 * static_cast<double>(k + 1);
  for (Index j = 0; j < p.num_cols(); ++j) x[j] = z[c.of[j]] / static_cast<double>(c.size[c.of[j]]);
  const auto activities = [](const MipProblem& q, const std::vector<double>& at) {
    std::vector<double> a(static_cast<size_t>(q.num_rows()), 0.0);
    for (Index j = 0; j < q.num_cols(); ++j) {
      for (Index k = q.A.begin(j); k < q.A.end(j); ++k) a[q.A.index[k]] += q.A.value[k] * at[j];
    }
    return a;
  };
  std::vector<double> sum(static_cast<size_t>(f.p.num_rows()), 0.0);
  const std::vector<double> a = activities(p, x), g = activities(f.p, z);
  for (Index r = 0; r < p.num_rows(); ++r) {
    REQUIRE(f.row_of[r] >= 0);
    sum[f.row_of[r]] += a[r] * f.row_scale[f.row_of[r]];
  }
  for (size_t q = 0; q < sum.size(); ++q) CHECK_NEAR(sum[q], g[q], 1e-12);
}

// The ray on the problem's own rows: accepted in both signs; refused with a multiplier changed, or one missing.
TEST(orbit_proof_ray) {
  const MipProblem p = shift_problem(10, 1);
  const OrbitProof o = prove(p, orbits_of(p));
  REQUIRE(o.stats.proved);
  REQUIRE(o.ray.size() == static_cast<size_t>(p.num_rows()) + o.cuts.size());
  CHECK(o.stats.margin > 0.5);
  CHECK_EQ(orbit_ray_margin(p, o.cuts, o.ray), o.stats.margin);
  std::vector<double> turned = o.ray;
  for (double& v : turned) v = -v;
  CHECK_EQ(orbit_ray_margin(p, o.cuts, turned), o.stats.margin);
  // The demands of the first and of the last period carry the proof.
  const size_t first = static_cast<size_t>(p.num_rows() - kPeriods), last = static_cast<size_t>(p.num_rows() - 1);
  for (const size_t r : {first, last}) {
    REQUIRE(o.ray[r] != 0.0);
    for (const double times : {0.0, 0.5, 2.0, -1.0}) {
      std::vector<double> y = o.ray;
      y[r] *= times;
      CHECK(!(orbit_ray_margin(p, o.cuts, y) > 0.0));
    }
  }
  std::vector<double> less = o.ray;
  less.pop_back();
  CHECK(!(orbit_ray_margin(p, o.cuts, less) > 0.0));
  // The same ray and cuts on the plan that one person less asks for: no proof.
  CHECK(!(orbit_ray_margin(shift_problem(10, 0), o.cuts, o.ray) > 0.0));
}

// What the tolerance is worth on a ray, by hand: 1e-6 times |y| on the rows, times |y| and the images on a cut, and times
// |A^T y| on the columns. A solve's larger tolerance counts, a smaller one does not.
TEST(orbit_proof_ray_tolerance) {
  ModelBuilder b;
  for (int j = 0; j < 3; ++j) b.add_col("x" + std::to_string(j), 0.0, 0.0, 1.0, VarType::Integer);
  b.add_col("y", 0.0, 0.0, kInf, VarType::Continuous);
  b.add_row("r0", -kInf, 1.0), b.add_row("r1", 2.0, kInf);
  b.add_coef(0, 0, 1.0), b.add_coef(0, 1, 1.0), b.add_coef(0, 2, 1.0), b.add_coef(0, 3, 5.0);
  b.add_coef(1, 0, 4.0), b.add_coef(1, 3, 1.0);
  const MipProblem p = problem(b);
  OrbitClasses c;
  c.of = {0, 0, 0, 1}, c.size = {3, 1}, c.first = {0, 3};
  Cut k;
  k.idx = {0, 1, 2}, k.val = {2.0, 2.0, 2.0}, k.rhs = 1.0;
  // The rows 2 + 1, the cut 0.5 * 3 images; A^T y = (2 - 4 + 1, 2 + 1, 2 + 1, 10 - 1).
  const std::vector<double> ray{2.0, -1.0, 0.5};
  const double units = 3.0 + 1.5 + (1.0 + 3.0 + 3.0) + 9.0;
  Tolerances tol;
  CHECK_NEAR(orbit_ray_tolerance(p, c, {k}, ray, tol), 1e-6 * units, 1e-18);
  tol.primal_feas = 1e-9;
  CHECK_NEAR(orbit_ray_tolerance(p, c, {k}, ray, tol), 1e-6 * units, 1e-18);
  tol.primal_feas = 1e-4;
  CHECK_NEAR(orbit_ray_tolerance(p, c, {k}, ray, tol), 1e-4 * units, 1e-16);
  CHECK(orbit_ray_tolerance(p, c, {}, ray, tol) == kInf);  // a ray of another size proves nothing
}

// One demand too many: infeasible ahead of the root LP, where the search needs hundreds of nodes. One less: no claim, and the
// search without the switch.
TEST(orbit_proof_shift_plans) {
  for (const Index persons : {10, 20, 40}) {
    const MipProblem bad = shift_problem(persons, 1);
    const MipResult r = search(bad, true);
    {
      const milp_test::ScopedEnv env("MILP_ORBIT_PROOF", nullptr);
      Timer timer;
      const MipResult unset = branch_and_bound(bad, params(), Logger(0), timer, SearchOptions{});
      CHECK(unset.orbit_proof.ran && unset.orbit_proof.proved && same_search(r, unset));
    }
    std::printf("  %d persons: %d orbits, %d rounds, %zu cuts, margin %g, the tolerance's worth %g\n", static_cast<int>(persons),
                static_cast<int>(r.orbit_proof.orbits), r.orbit_proof.rounds, r.orbit_proof.added, r.orbit_proof.margin,
                r.orbit_proof.tolerance);
    CHECK(r.status == Status::Infeasible);
    CHECK(r.orbit_proof.proved);
    CHECK(r.orbit_proof.margin > 0.5 && r.orbit_proof.tolerance > 0.0 && r.orbit_proof.tolerance < 0.01);
    CHECK_EQ(r.orbit_proof.orbits, 2 * kPeriods);
    CHECK_EQ(r.nodes, 0LL);
    CHECK_EQ(r.lp_iterations, 0LL);
    CHECK(!r.has_solution);
    const MipProblem good = shift_problem(persons, 0);
    const MipResult off = search(good, false), on = search(good, true);
    CHECK(on.orbit_proof.ran && !on.orbit_proof.proved && !off.orbit_proof.ran);
    CHECK(off.status == Status::Optimal);
    CHECK(same_search(off, on));
    // Through the whole solve, presolve ahead of it, with the switch unset: 1 is the default.
    for (const int over : {0, 1}) {
      const milp_test::ScopedEnv env("MILP_ORBIT_PROOF", nullptr);
      const SolveResult s = solve(shift_plan(persons, over), params());
      CHECK(s.status == (over ? Status::Infeasible : Status::Optimal));
    }
  }
  CHECK(search(shift_problem(10, 1), false).status == Status::Infeasible);
}

// The review's model: every person misses a row by 1e-7, within the tolerance, and there are points. The folded LP is
// infeasible with a margin above 0, which is no proof; the search is the one without the switch. With misses of 4e-6 there are
// none, and it is one.
TEST(orbit_proof_within_tolerance) {
  for (const Index persons : {10, 40}) {
    const double best = 8.0 * persons;
    MipProblem p;
    REQUIRE(MipProblem::from_model(thirds_plan(persons, 0.3333333), &p));
    const OrbitProof o = prove(p, orbits_of(p));
    std::printf("  %d persons: margin %g, the tolerance's worth %g\n", static_cast<int>(persons), o.stats.margin,
                o.stats.tolerance);
    CHECK(o.stats.lp_infeasible && o.stats.margin > 0.0);
    CHECK(!o.stats.proved);
    const MipResult off = search(p, false), on = search(p, true);
    CHECK(on.orbit_proof.ran && !on.orbit_proof.proved);
    CHECK(on.status == Status::Optimal);
    CHECK_NEAR(on.objective, best, 1e-4 * best);
    CHECK(same_search(off, on));
    // Through the whole solve, as the command line runs it too.
    const milp_test::ScopedEnv env("MILP_ORBIT_PROOF", "1");
    for (const bool deterministic : {true, false}) {
      SolverParams sp = params();
      sp.deterministic = deterministic;
      const SolveResult s = solve(thirds_plan(persons, 0.3333333), sp);
      CHECK(s.status == Status::Optimal);
      CHECK_NEAR(s.objective, best, 1e-4 * best);
    }
    REQUIRE(MipProblem::from_model(thirds_plan(persons, 0.333332), &p));
    CHECK(prove(p, orbits_of(p)).stats.proved);
  }
}

// A cut that only the exact rows give: at most 1.9999999 of 3 periods a person is a clique, "at most one", and with it there
// are too few persons for three periods that ask for half of them each. But two periods miss the row by 1e-7 only. The clique
// carries the unit that it is wrong by (Cut::tol), so its ray proves nothing; without the carry the loop stays out.
TEST(orbit_proof_clique_within_tolerance) {
  for (const Index persons : {10, 40}) {
    ModelBuilder b;
    for (Index j = 0; j < 3 * persons; ++j) b.add_col("x" + std::to_string(j), 1.0 + j % 3, 0.0, 1.0, VarType::Integer);
    for (Index p = 0; p < persons; ++p) {
      b.add_row("most" + std::to_string(p), -kInf, 1.9999999);
      for (Index t = 0; t < 3; ++t) b.add_coef(p, 3 * p + t, 1.0);
    }
    for (Index t = 0; t < 3; ++t) {
      b.add_row("demand" + std::to_string(t), persons / 2, kInf);
      for (Index p = 0; p < persons; ++p) b.add_coef(persons + t, 3 * p + t, 1.0);
    }
    const MipProblem p = problem(b);
    const MipResult off = search(p, false), on = search(p, true);
    std::printf("  %d persons: %zu cuts, margin %g\n", static_cast<int>(persons), on.orbit_proof.added, on.orbit_proof.margin);
    CHECK(on.orbit_proof.ran && on.orbit_proof.lp_infeasible && !on.orbit_proof.proved);
    CHECK(on.status == Status::Optimal);
    CHECK_NEAR(on.objective, 3.0 * persons, 1e-6 * persons);
    CHECK(same_search(off, on));
    for (const char* mode : {"0", "2", "32"}) {  // exact rows, the relaxed rows of another separator, those of the cliques
      const milp_test::ScopedEnv env("MILP_CUT_ROWTOL", mode);
      const MipResult r = search(p, true), same = search(p, false);
      std::printf("    MILP_CUT_ROWTOL=%s: ran %d, %s; without the switch %s\n", mode, r.orbit_proof.ran, to_string(r.status),
                  to_string(same.status));
      CHECK_EQ(r.orbit_proof.ran, std::string(mode) == "32");
      CHECK(!r.orbit_proof.proved);
      CHECK(same_search(r, same));  // whose own cliques at 0 and 2 are as wrong
    }
  }
}

// One person whose shift may have all six periods: two orbits a period. With one demand more that person covers both ends, so
// there is a plan and no claim; with two more there is none.
TEST(orbit_proof_shift_plan_with_one_longer) {
  for (const Index persons : {10, 20}) {
    const MipProblem good = shift_problem(persons, 1, true);
    const OrbitClasses c = orbits_of(good);
    CHECK_EQ(c.num(), 4 * kPeriods);
    CHECK(!prove(good, c).stats.proved);
    const MipResult off = search(good, false), on = search(good, true);
    CHECK(on.orbit_proof.ran && !on.orbit_proof.proved);
    CHECK(off.status == Status::Optimal);
    CHECK(same_search(off, on));
    const MipResult bad = search(shift_problem(persons, 2, true), true);
    CHECK(bad.status == Status::Infeasible);
    CHECK(bad.orbit_proof.proved);
  }
}

// A stop ahead of the second detection, ahead of a round, behind a separator and in the folded LP: no verdict, and the search
// without the switch.
TEST(orbit_proof_stops) {
  const MipProblem p = shift_problem(10, 1);
  // The first detection ends at its work limit, past its first refinement; the second has ten times as much.
  const Symmetry whole = detect_symmetry(p, SymmetryOptions());
  char factor[40];
  std::snprintf(factor, sizeof factor, "%.17g", 0.5 * static_cast<double>(whole.work) / static_cast<double>(whole.work_limit));
  const milp_test::ScopedEnv env("MILP_SYM_WORK", factor);
  const Symmetry part = detect_symmetry(p, SymmetryOptions());
  REQUIRE(part.work_stop && part.coarse > 0);
  CHECK(part.num_generators() < whole.num_generators());
  const MipResult off = search(p, false), on = search(p, true);
  CHECK(off.status == Status::Infeasible && !off.orbit_proof.ran);
  CHECK(on.orbit_proof.proved && on.orbit_proof.detected_again && on.orbit_proof.detect_work > 0);
  CHECK_EQ(on.orbit_proof.generators, whole.num_generators());
  const auto stopped = [&](OrbitPoll at, int from) {
    const StopAt stop(at, from);
    const MipResult r = search(p, true);
    CHECK(!r.orbit_proof.proved);
    CHECK(same_search(r, off));
    return r.orbit_proof;
  };
  const OrbitProofStats detection = stopped(OrbitPoll::Detection, 1);
  CHECK(!detection.ran && detection.detect_work == 0);
  const OrbitProofStats first = stopped(OrbitPoll::Round, 1);
  CHECK(first.ran && first.rounds == 0);
  CHECK_EQ(std::string(first.end), std::string("stopped"));
  const OrbitProofStats separator = stopped(OrbitPoll::Separator, 1);
  CHECK(separator.ran && separator.added == 0);
  const OrbitProofStats lp = stopped(OrbitPoll::FoldedLp, 1);
  CHECK(lp.ran && !lp.lp_infeasible && lp.added == 0);
  CHECK_EQ(std::string(lp.end), std::string("stopped"));
  // The loop's own work limit, and the caller's stop.
  OrbitProofOptions o;
  o.max_work = 1;
  const OrbitProof little = orbit_proof(p, orbits_of(p), o);
  CHECK(!little.stats.proved);
  CHECK_EQ(std::string(little.stats.end), std::string("work limit"));
  o.max_work = 0;
  o.stop = [] { return true; };
  CHECK(!orbit_proof(p, orbits_of(p), o).stats.proved);
  // A time limit that is over, and the run's own work limit.
  SolverParams sp = params();
  sp.time_limit = 0.0;
  CHECK(!search(p, true, {}, sp).orbit_proof.proved);
  SearchOptions so;
  so.work_stop = 1;
  CHECK(!search(p, true, so).orbit_proof.proved);
}

// The stop between two rounds, and in a later folded LP, on models whose proof takes more than one round.
TEST(orbit_proof_stops_between_rounds) {
  Rng rng(77);
  int found = 0;
  for (int k = 0; k < 3000 && found < 3; ++k) {
    const Small m = cyclic(rng);
    if (m.feasible) continue;
    const OrbitClasses c = orbits_of(m.p);
    if (2 * c.num() > m.p.num_cols()) continue;
    const OrbitProofStats alone = prove(m.p, c).stats;
    if (!alone.proved || alone.rounds < 2) continue;
    ++found;
    const MipResult on = search(m.p, true), off = search(m.p, false);
    CHECK(on.orbit_proof.proved);
    CHECK_EQ(on.orbit_proof.rounds, alone.rounds);
    CHECK(off.status == Status::Infeasible);
    {
      const StopAt stop(OrbitPoll::Round, 2);
      const MipResult r = search(m.p, true);
      CHECK(r.orbit_proof.ran && !r.orbit_proof.proved);
      CHECK_EQ(r.orbit_proof.rounds, 1);
      CHECK_EQ(std::string(r.orbit_proof.end), std::string("stopped"));
      CHECK(same_search(r, off));
    }
    {
      const StopAt stop(OrbitPoll::Separator, 3);  // behind the first separator of the second round
      const MipResult r = search(m.p, true);
      CHECK(!r.orbit_proof.proved);
      CHECK_EQ(r.orbit_proof.rounds, 1);
      CHECK(same_search(r, off));
    }
  }
  std::printf("  %d models\n", found);
  CHECK_EQ(found, 3);
}

// Where the rule does not hold the search stays out of the loop, and is the one without the switch.
TEST(orbit_proof_stays_out) {
  const MipProblem p = shift_problem(10, 0);
  CHECK(search(p, true).orbit_proof.ran);  // here it runs
  const auto out = [&](const char* what, const MipProblem& q, const SearchOptions& so, const SolverParams& sp) {
    const MipResult off = search(q, false, so, sp), on = search(q, true, so, sp);
    if (on.orbit_proof.ran || !same_search(off, on)) std::printf("  %s: ran %d\n", what, on.orbit_proof.ran);
    CHECK(!on.orbit_proof.ran);
    CHECK_EQ(on.orbit_proof.detect_work, 0LL);
    CHECK(same_search(off, on));
  };
  SolverParams plain = params();
  plain.symmetry = false;
  out("--symmetry off", p, {}, plain);
  {
    const milp_test::ScopedEnv env("MILP_NO_SYMMETRY", "1");
    out("MILP_NO_SYMMETRY", p, {}, params());
  }
  {
    // Behind a search that has read the setting for the root LP, which stays as it was for the process.
    const milp_test::ScopedEnv env("MILP_ORB_ROOT_FIX", "1");
    out("MILP_ORB_ROOT_FIX=1", p, {}, params());
  }
  SearchOptions so;
  so.sub_mip_heuristics = false;
  out("a sub-MIP", p, so, params());
  so = {};
  so.restarts_done = 1;
  out("a root restart", p, so, params());
  so = {};
  so.tree_restarts_done = 1;
  out("an in-tree restart", p, so, params());
  so = {};
  so.start = shift_point(10);
  out("a point known", p, so, params());
  so = {};
  so.cutoff = 1000.0;
  out("a cutoff from outside", p, so, params());
  MipProblem q = p;
  q.implications.push_back({0, 1.0, kPeriods + 1});  // who begins in period 0 does not begin in period 1
  out("an implication", q, {}, params());
  q = p;
  QuadRow square;
  square.qi = {0}, square.qj = {0}, square.qc = {1.0}, square.hi = 2.0;
  q.quad_rows.push_back(square);
  out("a quadratic row", q, {}, params());
  // More than half as many orbits as columns: two equal columns among five.
  ModelBuilder b;
  for (int j = 0; j < 5; ++j) b.add_col("x" + std::to_string(j), j < 2 ? 1.0 : 2.0 + j, 0.0, 1.0, VarType::Integer);
  b.add_row("r", 2.5, kInf);
  for (Index j = 0; j < 5; ++j) b.add_coef(0, j, 1.0);
  q = problem(b);
  CHECK(!detect_symmetry(q, SymmetryOptions()).empty());
  out("too many orbits", q, {}, params());
}
