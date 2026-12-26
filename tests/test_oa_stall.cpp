// MILP_OA_STALL (T-1124): the count of tangent re-solves that leave an integral point in place (search/oa_stall.hpp), and
// whole solves with and without it against an exact enumeration. The conic attempts' settings, which the search reads
// once a process, are varied by test_oa_stall_* in tests/cli/test_regressions.py.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "milp/io/lp_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/oa_stall.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct FakeLp {
  std::vector<double> point{1.0, 0.0, 2.5, 7.25};
  long long count = 40;
  const double* x() const { return point.data(); }
  long long iterations() const { return count; }
};

// One re-solve: the LP after it is `next`.
bool resolve(OaStall& s, FakeLp& lp, const FakeLp& next, bool integral = true, LpStatus st = LpStatus::Optimal) {
  s.before(integral, lp, lp.point.size());
  lp = next;
  return s.after(st, lp);
}

bool resolve(OaStall& s, FakeLp& lp) { return resolve(s, lp, FakeLp(lp)); }

struct Run {
  SolveResult r;
  OaStallCounts c;  // of this solve
};

Run run(const Model& m, bool on, int threads = 1) {
  const milp_test::ScopedEnv env("MILP_OA_STALL", on ? nullptr : "0");  // not set: 1
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = true;
  p.mip_rel_gap = 1e-6;
  p.mip_abs_gap = 1e-9;
  const OaStallCounts o = oa_stall_counts();
  Run out{solve(m, p), oa_stall_counts()};
  out.c.repeats -= o.repeats, out.c.repeats_sub -= o.repeats_sub;
  out.c.exits -= o.exits, out.c.exits_sub -= o.exits_sub;
  out.c.avoided -= o.avoided, out.c.avoided_sub -= o.avoided_sub;
  return out;
}

bool none(const OaStallCounts& c) {
  return c.repeats == 0 && c.repeats_sub == 0 && c.exits == 0 && c.exits_sub == 0 && c.avoided == 0 && c.avoided_sub == 0;
}

std::string term(long long c, const std::string& name) {
  return (c < 0 ? " - " : " + ") + std::to_string(c < 0 ? -c : c) + " " + name;
}

// One of three selections; x and y put (u, v) on (3, 4) and (4, 3) with t = 5 - miss, outside the cone, z on (3, 4) with
// t = 6, inside. Every continuous column is determined by the selection. extra: more rows.
Model near_miss(const std::string& t, const std::string& extra = "") {
  return read_lp_string("min\n obj: t + 0.1 x + 0.2 y + 3 z\nst\n u_: u - 3 x - 4 y - 3 z = 0\n v_: v - 4 x - 3 y - 4 z = 0\n t_: t - " + t +
                        " x - " + t + " y - 6 z = 0\n one: x + y + z = 1\n q: [ u^2 + v^2 - t^2 ] <= 0\n" + extra +
                        "bounds\n 0 <= u <= 10\n 0 <= v <= 10\n 0 <= t <= 10\nbinary\n x y z\nend\n");
}

// n rooms of area side[i]^2, w_i h_i >= side[i]^2 as a rotated cone, pairwise apart by one of four binaries, in a box of
// the least perimeter 2 (W + H) >= 4 sqrt(W H) >= 4 sqrt(total area), which a strip of rooms of one height attains.
Model rooms(const std::vector<int>& side) {
  const size_t n = side.size();
  std::string rows, bounds = "bounds\n 0 <= W <= 40\n 0 <= H <= 40\n", binaries = "binary\n";
  const auto v = [](const char* name, size_t i) { return name + std::to_string(i); };
  for (size_t i = 0; i < n; ++i) {
    rows += v(" right", i) + ": " + v("x", i) + " + " + v("w", i) + " - W <= 0\n";
    rows += v(" top", i) + ": " + v("y", i) + " + " + v("h", i) + " - H <= 0\n";
    rows += v(" area", i) + ": [ " + v("s", i) + "^2 - " + v("w", i) + " * " + v("h", i) + " ] <= 0\n";
    bounds += " 0 <= " + v("x", i) + " <= 40\n 0 <= " + v("y", i) + " <= 40\n 1 <= " + v("w", i) + " <= 40\n 1 <= " + v("h", i) +
              " <= 40\n " + v("s", i) + " = " + std::to_string(side[i]) + "\n";
    for (size_t j = i + 1; j < n; ++j) {
      const std::string id = std::to_string(i) + "_" + std::to_string(j), b[4] = {"b0_" + id, "b1_" + id, "b2_" + id, "b3_" + id};
      const auto apart = [&](int k, const char* at, const char* size, size_t p, size_t q) {
        rows += " d" + std::to_string(k) + "_" + id + ": " + v(at, p) + " + " + v(size, p) + " - " + v(at, q) + " + 40 " + b[k] + " <= 40\n";
      };
      apart(0, "x", "w", i, j), apart(1, "x", "w", j, i), apart(2, "y", "h", i, j), apart(3, "y", "h", j, i);
      rows += " one_" + id + ": " + b[0] + " + " + b[1] + " + " + b[2] + " + " + b[3] + " = 1\n";
      for (const std::string& name : b) binaries += " " + name;
    }
  }
  return read_lp_string("min\n obj: 2 W + 2 H\nst\n" + rows + bounds + binaries + "\nend\n");
}

// Three integers in 0..2 and one or two cones p u^2 + q v^2 <= t^2, t >= 0, whose columns are affine in the integers over a
// common denominator D (rows D u = a x + a0 with integral data). Everything below is exact in 64-bit integers.
struct LinkedCones {
  static constexpr int kInts = 3, kMax = 2;
  struct Cone {
    long long p, q;
    long long link[3][kInts + 1];  // of u, v and t: a, a0
    long long cost[3];
  };
  long long D = 1;
  long long cost[kInts] = {};
  std::vector<Cone> cones;

  static long long link(const long long (&a)[kInts + 1], const long long (&x)[kInts]) {
    long long s = a[kInts];
    for (int j = 0; j < kInts; ++j) s += a[j] * x[j];
    return s;
  }
  // The squared inequalities and the bound t >= 0.
  bool holds(const long long (&x)[kInts]) const {
    return std::all_of(cones.begin(), cones.end(), [&](const Cone& c) {
      const long long u = link(c.link[0], x), v = link(c.link[1], x), t = link(c.link[2], x);
      return t >= 0 && c.p * u * u + c.q * v * v <= t * t;
    });
  }
  bool apex(const long long (&x)[kInts]) const {
    return std::any_of(cones.begin(), cones.end(), [&](const Cone& c) {
      return link(c.link[0], x) == 0 && link(c.link[1], x) == 0 && link(c.link[2], x) == 0;
    });
  }
  // D times the objective.
  long long value(const long long (&x)[kInts]) const {
    long long s = 0;
    for (int j = 0; j < kInts; ++j) s += D * cost[j] * x[j];
    for (const Cone& c : cones)
      for (int k = 0; k < 3; ++k) s += c.cost[k] * link(c.link[k], x);
    return s;
  }
  Model model() const {
    std::string obj, rows, bounds;
    const char* names[3] = {"u", "v", "t"};
    for (int j = 0; j < kInts; ++j) obj += term(cost[j], "x" + std::to_string(j));
    for (size_t i = 0; i < cones.size(); ++i) {
      const Cone& c = cones[i];
      const std::string id = std::to_string(i);
      for (int k = 0; k < 3; ++k) {
        const std::string name = names[k] + id;
        obj += term(c.cost[k], name);
        rows += " link_" + name + ": " + std::to_string(D) + " " + name;
        for (int j = 0; j < kInts; ++j) rows += term(-c.link[k][j], "x" + std::to_string(j));
        rows += " = " + std::to_string(c.link[k][kInts]) + "\n";
        bounds += (k == 2 ? " 0 <= " : " -100 <= ") + name + " <= 100\n";
      }
      rows += " cone" + id + ": [ " + std::to_string(c.p) + " u" + id + "^2 + " + std::to_string(c.q) + " v" + id + "^2 - t" + id + "^2 ] <= 0\n";
    }
    std::string ints = "general\n";
    for (int j = 0; j < kInts; ++j) {
      bounds += " 0 <= x" + std::to_string(j) + " <= " + std::to_string(kMax) + "\n";
      ints += " x" + std::to_string(j);
    }
    return read_lp_string("min\n obj:" + obj + "\nst\n" + rows + "bounds\n" + bounds + ints + "\nend\n");
  }
};

}  // namespace

TEST(oa_stall_three_repeats) {
  std::vector<double> buffer;
  FakeLp lp;
  OaStall s(buffer);
  CHECK(!s.ends(false));
  CHECK(resolve(s, lp));
  CHECK(!s.ends(false));
  CHECK(resolve(s, lp));
  CHECK(!s.ends(false));  // two are not enough
  CHECK(resolve(s, lp));
  CHECK(s.ends(false));
  CHECK(!s.ends(true));  // a conic solve of the fixed integers may still change the rows
  CHECK(resolve(s, lp));
  CHECK(!s.ends(true));
  CHECK(s.ends(false));  // the attempts used up later: the repeats before that count
}

TEST(oa_stall_resets) {
  FakeLp lp;
  FakeLp moved = lp, pivoted = lp, both = lp;
  moved.point[3] = std::nextafter(moved.point[3], 8.0);  // one continuous column, by one unit in the last place
  pivoted.count += 1;                                    // a degenerate pivot: the same point
  both.point[2] = 2.0, both.count += 3;
  struct Case {
    const char* name;
    FakeLp next;
    bool integral;
    LpStatus st;
  };
  const Case cases[] = {{"a column moved", moved, true, LpStatus::Optimal},
                        {"a pivot", pivoted, true, LpStatus::Optimal},
                        {"motion and pivots", both, true, LpStatus::Optimal},
                        {"from a fractional point", lp, false, LpStatus::Optimal},
                        {"iteration limit", lp, true, LpStatus::IterationLimit},
                        {"numerical error", lp, true, LpStatus::NumericalError},
                        {"infeasible", lp, true, LpStatus::Infeasible}};
  for (const Case& c : cases) {
    for (int hits = 0; hits <= 4; ++hits) {
      std::vector<double> buffer;
      FakeLp now;
      OaStall s(buffer);
      for (int k = 0; k < hits; ++k) CHECK(resolve(s, now));
      const bool counted = resolve(s, now, c.next, c.integral, c.st);
      if (!CHECK(!counted && !s.ends(false))) std::printf("  %s after %d repeats\n", c.name, hits);
      // From here three again.
      CHECK(resolve(s, now) && resolve(s, now) && !s.ends(false));
      CHECK(resolve(s, now) && s.ends(false));
    }
  }
}

TEST(oa_stall_moving_point_never_ends) {
  std::vector<double> buffer;
  FakeLp lp;
  OaStall s(buffer);
  for (int k = 0; k < 200; ++k) {
    FakeLp next = lp;
    if (k % 3 == 2) next.point[2] += 0x1p-40;  // two repeats, then motion without a pivot
    CHECK(resolve(s, lp, next) == (k % 3 != 2));
    CHECK(!s.ends(false));
  }
}

TEST(oa_stall_fresh_node) {
  // The buffer outlives the node, the count does not; a node of another LP size takes the buffer over.
  std::vector<double> buffer;
  FakeLp lp;
  {
    OaStall s(buffer);
    CHECK(resolve(s, lp) && resolve(s, lp) && resolve(s, lp) && s.ends(false));
  }
  OaStall s(buffer);
  CHECK(!s.ends(false));
  FakeLp small;
  small.point.resize(2);
  CHECK(resolve(s, small) && resolve(s, small) && !s.ends(false));
  CHECK(buffer.size() == 2);
  // A fractional point is not copied.
  small.point[0] = 0.5;
  CHECK(!resolve(s, small, FakeLp(small), false));
  CHECK(buffer[0] == 1.0);
}

TEST(oa_stall_applies_to_cones_only) {
  MipProblem p;
  CHECK(!oa_stall_applies(p));  // linear
  QuadRow cone, convex;
  cone.cone = true;
  p.quad_rows = {cone};
  CHECK(oa_stall_applies(p));
  p.quad_rows = {cone, cone};
  CHECK(oa_stall_applies(p));
  p.quad_rows = {cone, convex};
  CHECK(!oa_stall_applies(p));  // mixed
  p.quad_rows = {convex};
  CHECK(!oa_stall_applies(p));
  p.quad_rows = {cone};
  p.bilinear.resize(1);
  CHECK(!oa_stall_applies(p));  // products
  p.quad_rows.clear();
  CHECK(!oa_stall_applies(p));
}

// Every continuous column determined by the integers: the exact optimum by enumeration, its selections included that the
// cones refuse and those at an apex. A selection that misses a cone misses it by far more than the tolerances.
TEST(oa_stall_exact_reference) {
  std::mt19937 rng(1124);
  const auto pick = [&](int lo, int hi) { return lo + static_cast<long long>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  int solved = 0, infeasible = 0, refused = 0, at_apex = 0;
  for (int it = 0; it < 90; ++it) {
    LinkedCones g;
    g.D = pick(1, 5);
    for (long long& c : g.cost) c = pick(-6, 6);
    const int cones = 1 + it % 2;
    for (int i = 0; i < cones; ++i) {
      LinkedCones::Cone c{};
      c.p = pick(1, 3), c.q = pick(1, 3);
      for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < LinkedCones::kInts; ++j) c.link[k][j] = k < 2 ? pick(-3, 3) : pick(-2, 5);
        c.link[k][LinkedCones::kInts] = k < 2 ? pick(-4, 4) : pick(-3, 6);
        c.cost[k] = pick(-2, 2);
      }
      g.cones.push_back(c);
    }
    if (it % 3 == 0) {  // the first cone's apex at one of the assignments, and the objective drawn to it
      long long x[LinkedCones::kInts];
      for (long long& v : x) v = pick(0, LinkedCones::kMax);
      for (auto& a : g.cones[0].link) {
        a[LinkedCones::kInts] = 0;
        a[LinkedCones::kInts] = -LinkedCones::link(a, x);
      }
      g.cones[0].cost[2] = 4;
    }
    bool any = false, apex = false;
    long long best = 0;
    long long x[LinkedCones::kInts];
    for (x[0] = 0; x[0] <= LinkedCones::kMax; ++x[0])
      for (x[1] = 0; x[1] <= LinkedCones::kMax; ++x[1])
        for (x[2] = 0; x[2] <= LinkedCones::kMax; ++x[2]) {
          if (!g.holds(x)) {
            ++refused;
            continue;
          }
          const long long z = g.value(x);
          if (!any || z < best) best = z, apex = false;
          if (z == best) apex |= g.apex(x);
          any = true;
        }
    const Model m = g.model();
    for (const int threads : {1, 2}) {
      if (threads == 2 && it % 5 != 0) continue;
      for (const bool on : {false, true}) {
        const Run a = run(m, on, threads);
        if (!on) CHECK(none(a.c));
        if (!any) {
          if (!CHECK(a.r.status == Status::Infeasible)) std::printf("  model %d, switch %d: %s\n", it, on, to_string(a.r.status));
          continue;
        }
        const double ref = static_cast<double>(best) / static_cast<double>(g.D);
        if (!CHECK(a.r.status == Status::Optimal && a.r.has_solution)) {
          std::printf("  model %d, switch %d: %s, optimum %.9g\n", it, on, to_string(a.r.status), ref);
          continue;
        }
        CHECK_NEAR(a.r.objective, ref, 2e-6 * std::max(1.0, std::abs(ref)));
        CHECK(a.r.bound <= ref + 2e-6 * std::max(1.0, std::abs(ref)));
        for (int j = 0; j < LinkedCones::kInts; ++j) x[j] = std::llround(a.r.x[static_cast<size_t>(j)]);
        CHECK(g.holds(x) && g.value(x) == best);
      }
    }
    solved += any, infeasible += !any, at_apex += any && apex;
  }
  if (!CHECK(solved >= 40 && infeasible >= 5 && refused >= 500 && at_apex >= 5))
    std::printf("  %d solved, %d infeasible, %d selections refused, %d optima at an apex\n", solved, infeasible, refused, at_apex);
}

// The LP is idle at its first selection, 3e-7 outside the cone: within the rows' tolerance, so the answer in both modes.
// The rounds end once the conic attempts are used up (five, in rounds 1 to 5).
TEST(oa_stall_ends_at_a_point_within_tolerance) {
  const Model m = near_miss("4.9999997");
  for (const int threads : {1, 2}) {
    const Run off = run(m, false, threads), on = run(m, true, threads);
    CHECK(none(off.c));
    CHECK(on.c.exits == 1 && on.c.repeats == 6 && on.c.avoided == 194);
    for (const Run* a : {&off, &on}) {
      CHECK(a->r.status == Status::Optimal);
      CHECK_NEAR(a->r.objective, 5.0999997, 1e-8);
    }
    CHECK(on.r.stats.work < off.r.stats.work);
  }
}

// The same 3e-6 outside: the LP stays (its rows' tolerances add up), the point is refused, and nothing closes the node. The
// proof is withheld with and without the switch.
TEST(oa_stall_proves_nothing) {
  const Model m = near_miss("4.999997");
  const Run off = run(m, false), on = run(m, true);
  CHECK(none(off.c));
  CHECK(on.c.exits >= 1 && on.c.exits_sub >= 1);
  CHECK(on.r.status == off.r.status && on.r.status != Status::Optimal && on.r.status != Status::Infeasible);
  CHECK_NEAR(on.r.objective, off.r.objective, 1e-7);
}

// Clearly outside: the first tangents move the LP to the selection inside.
TEST(oa_stall_leaves_a_moving_point_alone) {
  const Model m = near_miss("4.99");
  const Run off = run(m, false), on = run(m, true);
  CHECK(on.c.exits == 0 && on.c.exits_sub == 0);
  CHECK(on.r.status == Status::Optimal && off.r.status == Status::Optimal);
  CHECK_NEAR(on.r.objective, 9.0, 1e-9);
  CHECK(on.r.stats.work == off.r.stats.work && on.r.stats.nodes == off.r.stats.nodes);
}

// A convex row that is no cone: the solve is the one without the switch. (With a product, solve_spatial also solves models
// with one factor fixed, which are cones alone and where the rule acts: oa_stall_applies_to_cones_only has that case.)
TEST(oa_stall_needs_cones_alone) {
  const Model m = near_miss("4.9999997", " c: [ u^2 + v^2 ] <= 1000\n");
  const Run off = run(m, false), on = run(m, true);
  CHECK(none(on.c));
  CHECK(on.r.status == off.r.status && on.r.objective == off.r.objective);
  CHECK(on.r.stats.work == off.r.stats.work && on.r.stats.nodes == off.r.stats.nodes);
}

// Continuous columns with a choice, where the rounds stall in the main search and in sub-MIPs. A proof can be withheld in
// either mode for a point that uses the rows' tolerance; the value never is off. MILP_OA_HONEST=0 here: with it (1 when
// not set) the points are judged before a round stalls, all 12 models are proven, and there is no exit to count.
TEST(oa_stall_rooms) {
  const milp_test::ScopedEnv honest("MILP_OA_HONEST", "0");
  std::mt19937 rng(24);
  int proven[2] = {}, models = 0;
  OaStallCounts sum;
  for (int it = 0; it < 12; ++it) {
    std::vector<int> side(it % 4 == 3 ? 3 : 2);
    double area = 0.0;
    for (int& s : side) s = 4 + static_cast<int>(rng() % 6), area += s * s;
    const double best = 4.0 * std::sqrt(area);
    const Model m = rooms(side);
    ++models;
    for (const bool on : {false, true}) {
      const Run a = run(m, on, 1 + it % 2);
      if (!CHECK(a.r.has_solution && (a.r.status == Status::Optimal || a.r.status == Status::NumericalError))) {
        std::printf("  model %d, switch %d: %s\n", it, on, to_string(a.r.status));
        continue;
      }
      proven[on] += a.r.status == Status::Optimal;
      CHECK_NEAR(a.r.objective, best, 2e-6 * best);
      CHECK(a.r.bound <= best * (1.0 + 2e-6));
      if (on) sum.exits += a.c.exits, sum.exits_sub += a.c.exits_sub;
      else CHECK(none(a.c));
    }
  }
  if (!CHECK(sum.exits >= models && sum.exits_sub >= models && 2 * proven[0] >= models && 2 * proven[1] >= models))
    std::printf("  %d models: %lld and %lld exits, %d and %d proven\n", models, sum.exits, sum.exits_sub, proven[0], proven[1]);
}
