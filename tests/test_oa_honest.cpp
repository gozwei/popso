// MILP_OA_HONEST (T-1142): the store of optima by integer assignment (search/fixed_optima.hpp), and whole solves with and
// without the switch on layouts of rooms, whose optimum is known exactly. Their cones are written as those of CBLIB's
// flay04m, where an incumbent that missed a cone by 9.4e-7 cost 6e-6 less than its integers' optimum and ended the solve
// NUMERIC.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "milp/io/lp_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/fixed_optima.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Run {
  SolveResult r;
  OaHonestCounts c;  // of this solve
};

Run run(const Model& m, bool on, int threads = 1, const std::vector<double>& start = {}, const char* stall = "0") {
  milp_test::ScopedEnv env("MILP_OA_HONEST", on ? "1" : "0");
  env.set("MILP_OA_STALL", stall);
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = true;
  p.mip_rel_gap = 1e-6;
  p.mip_abs_gap = 1e-9;
  const OaHonestCounts o = oa_honest_counts();
  Run out{solve(m, p, start), oa_honest_counts()};
  const auto since = [](OaHonestCounts::Of& a, const OaHonestCounts::Of& b) {
    a.solves -= b.solves, a.failed -= b.failed, a.known -= b.known, a.replaced -= b.replaced, a.nodes -= b.nodes;
    a.conic -= b.conic, a.rounds -= b.rounds, a.unproven -= b.unproven;
  };
  since(out.c.main, o.main), since(out.c.sub, o.sub);
  return out;
}

bool none(const OaHonestCounts& c) {
  const auto zero = [](const OaHonestCounts::Of& a) {
    return a.solves == 0 && a.failed == 0 && a.known == 0 && a.replaced == 0 && a.nodes == 0 && a.conic == 0 && a.rounds == 0 &&
           a.unproven == 0;
  };
  return zero(c.main) && zero(c.sub);
}

std::string num(double v) {
  char s[40];
  std::snprintf(s, sizeof s, "%.17g", v);
  return s;
}

struct Room {
  double x, y, h;  // its place and height in a layout; the width is what the area needs
};

// Rooms of the given areas in a W by H box, 2 (W + H) least, no side below 3, each pair apart by one of four binaries.
// As in flay04m a room's width is at least area * r, where r >= 1 / h is the cone |(r - h, 2)| <= r + h: what the cone is
// missed by comes back in the width times the area. At least 4 sqrt(the total area), which a square attains.
Model rooms(const std::vector<int>& area) {
  const double box = 100.0, lo = 3.0;
  std::string rows, bounds = "bounds\n 0 <= W <= 100\n 0 <= H <= 100\n", binaries = "binary\n";
  const auto v = [](const char* name, size_t i) { return name + std::to_string(i); };
  for (size_t i = 0; i < area.size(); ++i) {
    const std::string up = num(std::min(box, area[i] / lo));
    rows += v(" right", i) + ": " + v("x", i) + " + " + v("w", i) + " - W <= 0\n";
    rows += v(" top", i) + ": " + v("y", i) + " + " + v("h", i) + " - H <= 0\n";
    rows += v(" area", i) + ": " + v("w", i) + " - " + std::to_string(area[i]) + " " + v("r", i) + " >= 0\n";
    rows += v(" sum", i) + ": " + v("p", i) + " - " + v("h", i) + " - " + v("r", i) + " = 0\n";
    rows += v(" diff", i) + ": " + v("m", i) + " + " + v("h", i) + " - " + v("r", i) + " = 0\n";
    rows += v(" cone", i) + ": [ " + v("m", i) + "^2 + " + v("k", i) + "^2 - " + v("p", i) + "^2 ] <= 0\n";
    bounds += " 0 <= " + v("x", i) + " <= 97\n 0 <= " + v("y", i) + " <= 97\n 3 <= " + v("w", i) + " <= " + up + "\n 3 <= " +
              v("h", i) + " <= " + up + "\n " + v("r", i) + " free\n " + v("m", i) + " free\n " + v("p", i) + " >= 0\n " +
              v("k", i) + " = 2\n";
    for (size_t j = i + 1; j < area.size(); ++j) {
      const std::string id = std::to_string(i) + "_" + std::to_string(j);
      const auto apart = [&](int k, const char* at, const char* size, size_t p, size_t q) {
        const std::string b = "b" + std::to_string(k) + "_" + id;
        const std::string big = num(box + std::min(box, area[p] / lo));
        rows += " d" + std::to_string(k) + "_" + id + ": " + v(at, p) + " + " + v(size, p) + " - " + v(at, q) + " + " + big + " " + b +
                " <= " + big + "\n";
        binaries += " " + b;
      };
      apart(0, "x", "w", i, j), apart(1, "x", "w", j, i), apart(2, "y", "h", i, j), apart(3, "y", "h", j, i);
      rows += " one_" + id + ": b0_" + id + " + b1_" + id + " + b2_" + id + " + b3_" + id + " = 1\n";
    }
  }
  return read_lp_string("min\n obj: 2 W + 2 H\nst\n" + rows + bounds + binaries + "\nend\n");
}

double least(const std::vector<int>& area) {
  double s = 0.0;
  for (const int a : area) s += a;
  return 4.0 * std::sqrt(s);
}

// The rooms side by side, all of the height sqrt(total area), as a start whose cones are all missed by `miss`.
std::vector<double> row_of_rooms(const Model& m, const std::vector<int>& area, double miss, double* objective) {
  const double h = least(area) / 4.0;
  std::vector<double> x(static_cast<size_t>(m.num_cols()), 0.0);
  const auto set = [&](const std::string& name, double v) {
    for (Index j = 0; j < m.num_cols(); ++j) {
      if (m.col_names[static_cast<size_t>(j)] == name) x[static_cast<size_t>(j)] = v;
    }
  };
  double at = 0.0;
  for (size_t i = 0; i < area.size(); ++i) {
    const std::string id = std::to_string(i);
    double lo = 0.9 / h, hi = 1.0 / h;  // sqrt((r - h)^2 + 4) - (r + h) falls from above `miss` to 0
    for (int k = 0; k < 100; ++k) {
      const double r = 0.5 * (lo + hi);
      (std::hypot(r - h, 2.0) - (r + h) > miss ? lo : hi) = r;
    }
    set("x" + id, at), set("h" + id, h), set("r" + id, hi), set("w" + id, area[i] * hi);
    set("p" + id, hi + h), set("m" + id, hi - h), set("k" + id, 2.0);
    at += area[i] * hi;
    for (size_t j = i + 1; j < area.size(); ++j) set("b0_" + id + "_" + std::to_string(j), 1.0);
  }
  set("W", at), set("H", h);
  *objective = 2.0 * (at + h);
  return x;
}

}  // namespace

TEST(oa_honest_store) {
  FixedOptima s;
  std::vector<double> x{7.0};
  CHECK(s.find({0.0, 1.0}, x) == FixedOptima::Known::No && x == std::vector<double>{7.0});
  s.add({0.0, 1.0}, {0.0, 1.0, 2.5});
  CHECK(s.find({0.0, 1.0}, x) == FixedOptima::Known::Optimum && x == (std::vector<double>{0.0, 1.0, 2.5}));
  CHECK(s.find({-0.0, 1.0}, x) == FixedOptima::Known::Optimum);  // the same integers
  CHECK(s.find({1.0, 0.0}, x) == FixedOptima::Known::No);
  s.add({1.0, 0.0}, {});  // no usable optimum: remembered, x untouched
  CHECK(s.find({1.0, 0.0}, x) == FixedOptima::Known::Failed && x.size() == 3);
  s.add({0.0, 1.0}, {0.0, 1.0, 9.0});  // the first stays
  CHECK(s.find({0.0, 1.0}, x) == FixedOptima::Known::Optimum && x[2] == 2.5 && s.size() == 2);
}

TEST(oa_honest_store_keeps_what_is_proven) {
  FixedOptima s, worker;
  worker.add({1.0}, {1.0, 4.5}, 4.25), worker.add({2.0}, {});
  s.merge(worker);
  std::vector<double> x;
  double bound = 7.0;
  CHECK(s.find({2.0}, x, &bound) == FixedOptima::Known::Failed && bound == 7.0);
  CHECK(s.find({1.0}, x, &bound) == FixedOptima::Known::Optimum && x[1] == 4.5 && bound == 4.25);
  // As fine as the gap asks: 1e-6 of the objective, less where OPTIMAL claims less.
  CHECK(honest_value_tol(-200.0, 1.0) == 1e-6 * 200.0 && honest_value_tol(0.5, 1.0) == 1e-6 && honest_value_tol(-200.0, 1e-9) == 1e-9);
}

TEST(oa_honest_store_merges_in_order_and_starts_over_when_full) {
  FixedOptima s, a, b;
  a.add({1.0}, {1.0, 10.0}), a.add({2.0}, {2.0, 20.0});
  b.add({2.0}, {2.0, 21.0}), b.add({3.0}, {});
  s.merge(a), s.merge(b);
  CHECK(a.size() == 0 && b.size() == 0 && s.size() == 3);
  std::vector<double> x;
  CHECK(s.find({2.0}, x) == FixedOptima::Known::Optimum && x[1] == 20.0);  // the first worker's
  CHECK(s.find({3.0}, x) == FixedOptima::Known::Failed);
  CHECK(a.find({1.0}, x) == FixedOptima::Known::No);

  FixedOptima small(6);  // two entries of three values
  small.add({1.0}, {1.0, 1.0}), small.add({2.0}, {2.0, 2.0});
  CHECK(small.size() == 2);
  small.add({3.0}, {3.0, 3.0});
  CHECK(small.size() == 1 && small.find({1.0}, x) == FixedOptima::Known::No);
  CHECK(small.find({3.0}, x) == FixedOptima::Known::Optimum);
}

TEST(oa_honest_applies_to_cones_only) {
  MipProblem p;
  CHECK(!oa_honest_applies(p));  // linear
  QuadRow cone, convex;
  cone.cone = true;
  p.quad_rows = {cone, cone};
  CHECK(oa_honest_applies(p));
  p.quad_rows = {cone, convex};
  CHECK(!oa_honest_applies(p));
  p.quad_rows = {cone};
  p.bilinear.resize(1);
  CHECK(!oa_honest_applies(p));  // products
}

// Two rooms of 400 and 500: 120, from a start that misses its cones by 9e-7 and costs 8.1e-4 less, 7e-6 relative. Without
// the switch it is the incumbent, the search closes on it, and the final polish cannot confirm OPTIMAL. With the
// start check (MILP_START_CHECK, on since T-1389) the start's value bounds nothing and the solve does not end so: off here.
TEST(oa_honest_incumbent_that_sells_the_tolerance) {
  const milp_test::ScopedEnv start_check("MILP_START_CHECK", "0");
  const std::vector<int> area{400, 500};
  const Model m = rooms(area);
  double sold = 0.0;
  const std::vector<double> start = row_of_rooms(m, area, 9e-7, &sold);
  CHECK(sold < 120.0 - 7e-4 && sold > 120.0 - 9e-4);
  for (const char* stall : {"0", "1"}) {
    for (const int threads : {1, 4}) {
      const Run off = run(m, false, threads, start, stall), on = run(m, true, threads, start, stall);
      CHECK(none(off.c));
      CHECK(off.r.status == Status::NumericalError);
      CHECK(off.r.bound < 120.0 - 7e-4);
      CHECK(on.r.status == Status::Optimal && on.c.main.replaced >= 1);
      // Within the fixed solve's 1e-9, times the areas; the bound too.
      CHECK_NEAR(on.r.objective, 120.0, 1e-5);
      CHECK_NEAR(on.r.bound, 120.0, 1.3e-4);
    }
  }
}

// flay04m's rooms, 40, 50, 60 and 35: 4 sqrt(185) = 54.40588. (Its own file is not in the repository.)
TEST(oa_honest_flay04) {
  const std::vector<int> area{40, 50, 60, 35};
  const Model m = rooms(area);
  const double best = least(area);
  const Run on = run(m, true, 4);
  CHECK(on.r.status == Status::Optimal);
  CHECK_NEAR(on.r.objective, best, 2e-7 * best);
  CHECK(on.r.bound <= best * (1.0 + 1e-7) && on.r.bound >= best * (1.0 - 1.2e-6));
  CHECK(on.c.main.solves + on.c.sub.solves >= 1);
}

// Two and three rooms: no value below the optimum by more than the fixed solves' 1e-9 is worth, and always a proof. Twice
// the same work with several threads: what a worker learns in a round is the others' only after it.
TEST(oa_honest_rooms) {
  std::mt19937 rng(1142);
  long long solves = 0;
  for (int it = 0; it < 10; ++it) {
    std::vector<int> area(it % 3 == 2 ? 3 : 2);
    for (int& a : area) a = 40 + static_cast<int>(rng() % 400);
    const double best = least(area);
    const Model m = rooms(area);
    const Run on = run(m, true, 1 + 3 * (it % 2)), again = run(m, true, 1 + 3 * (it % 2));
    if (!CHECK(on.r.status == Status::Optimal)) std::printf("  model %d: %s\n", it, to_string(on.r.status));
    CHECK(on.r.objective >= best * (1.0 - 2e-7) && on.r.objective <= best * (1.0 + 1.2e-6));
    CHECK(on.r.bound <= best * (1.0 + 1e-7));
    CHECK(again.r.objective == on.r.objective && again.r.stats.nodes == on.r.stats.nodes && again.r.stats.work == on.r.stats.work);
    solves += on.c.main.solves + on.c.sub.solves;
  }
  CHECK(solves >= 10);
}

// Every continuous column determined by the selection, whose cone is missed by 3e-7: the integers have no optimum at 1e-9,
// so the point is judged as without the switch. The failure is remembered: one solve per search.
TEST(oa_honest_no_optimum_of_the_integers) {
  const Model m = read_lp_string(
      "min\n obj: t + 0.1 x + 0.2 y + 3 z\nst\n u_: u - 3 x - 4 y - 3 z = 0\n v_: v - 4 x - 3 y - 4 z = 0\n"
      " t_: t - 4.9999997 x - 4.9999997 y - 6 z = 0\n one: x + y + z = 1\n q: [ u^2 + v^2 - t^2 ] <= 0\n"
      "bounds\n 0 <= u <= 10\n 0 <= v <= 10\n 0 <= t <= 10\nbinary\n x y z\nend\n");
  const Run off = run(m, false), on = run(m, true);
  CHECK(none(off.c));
  for (const Run* a : {&off, &on}) {
    CHECK(a->r.status == Status::Optimal);
    CHECK_NEAR(a->r.objective, 5.0999997, 1e-8);
  }
  CHECK(on.c.main.failed >= 1 && on.c.main.replaced == 0);
  CHECK(on.c.main.known >= 1);
}

// A convex row that is no cone: the solve without the switch.
TEST(oa_honest_needs_cones_alone) {
  const Model m = read_lp_string(
      "min\n obj: 3 t - x\nst\n u_: u - 3 x - 1 = 0\n v_: v - 4 x + 1 = 0\n q: [ u^2 + v^2 - t^2 ] <= 0\n"
      " c: [ u^2 + v^2 ] <= 1000\n pick: x + y >= 1\nbounds\n 0 <= u <= 20\n -20 <= v <= 20\n 0 <= t <= 40\n"
      " 0 <= x <= 3\n 0 <= y <= 3\ngeneral\n x y\nend\n");
  const Run off = run(m, false), on = run(m, true);
  CHECK(none(on.c));
  CHECK(on.r.status == off.r.status && on.r.objective == off.r.objective);
  CHECK(on.r.stats.work == off.r.stats.work && on.r.stats.nodes == off.r.stats.nodes);
}

// The conic method's point of these integers is feasible and not their optimum: it leaves y1, of cost 2e-7, at 3150 of the
// 4000 that r1 allows, inside its dual residual (T-1168, T-1174). Stored as the optimum it took the place of the right
// point, and the answer was OPTIMAL at -1.1740433. The optimum: x = 0, t = 0.7, (w0, w1) = -0.7 (0.5, -1.6) / |(0.5, 1.6)|.
TEST(oa_honest_optimum_needs_a_proof) {
  const Model m = read_lp_string(
      "min\n obj: 1.7 x + 0.5 w0 - 1.6 w1 - 2e-07 y1\nst\n r0: t - 0.5 x = 0.7\n r1: y1 + y2 <= 4000\n"
      " q0: [ w0 ^ 2 + w1 ^ 2 + w2 ^ 2 + w3 ^ 2 - t ^ 2 ] <= 0\nbounds\n y1 <= 10000\n y2 <= 10000\n w0 free\n w1 free\n"
      " w2 free\n w3 free\nbinary\n x\nend\n");
  const double best = -0.7 * std::hypot(0.5, 1.6) - 2e-7 * 4000.0;
  for (const int threads : {1, 4}) {
    const Run off = run(m, false, threads), on = run(m, true, threads);
    CHECK(none(off.c));
    for (const Run* a : {&off, &on}) {
      CHECK(a->r.status == Status::Optimal);
      CHECK_NEAR(a->r.objective, best, 1.2e-6 * std::abs(best));
      CHECK(a->r.bound <= best + 1e-7);
    }
    // Proven, though not by the LP's own point.
    const OaHonestCounts::Of& c = on.c.main;
    CHECK(c.solves >= 1 && c.conic + c.rounds >= 1 && c.failed == 0 && c.unproven == 0);
  }
}
