// MILP_OA_LEAF_PROOF (T-1175): a leaf with every integer fixed closes at the optimum of its integers with a proof of the
// value, not at the conic method's point for them, which is known to hold only. The models are three of T-1168's generated
// ones cut down (a ball of radius t, which the selection gives, beside long columns with costs of 1e-9): the conic method
// leaves some of those columns short of their bounds, inside its dual residual. The optima are by enumeration: with the
// selection fixed the ball gives -t |c|, and the columns are an LP of their own.

#include <algorithm>
#include <cmath>
#include <cstdio>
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
  OaLeafProofCounts c;  // of this solve
};

Run run(const Model& m, bool on, int threads = 1, bool honest = false) {
  milp_test::ScopedEnv env("MILP_OA_LEAF_PROOF", on ? "1" : "0");
  env.set("MILP_OA_HONEST", honest ? "1" : "0");
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = true;
  p.mip_rel_gap = 1e-6;
  p.mip_abs_gap = 1e-9;
  const OaLeafProofCounts o = oa_leaf_proof_counts();
  Run out{solve(m, p), oa_leaf_proof_counts()};
  const auto since = [](OaLeafProofCounts::Of& a, const OaLeafProofCounts::Of& b) {
    a.asked -= b.asked, a.optimum -= b.optimum, a.bound -= b.bound, a.given_up -= b.given_up;
  };
  since(out.c.main, o.main), since(out.c.sub, o.sub);
  return out;
}

bool none(const OaLeafProofCounts& c) {
  const auto zero = [](const OaLeafProofCounts::Of& a) {
    return a.asked == 0 && a.optimum == 0 && a.bound == 0 && a.given_up == 0;
  };
  return zero(c.main) && zero(c.sub);
}

void show(const char* what, const Run& a) {
  std::printf("  %s: %s %.12g, bound %.12g; asked %lld, optimum %lld, bound %lld, given up %lld\n", what, to_string(a.r.status),
              a.r.objective, a.r.bound, a.c.main.asked, a.c.main.optimum, a.c.main.bound, a.c.main.given_up);
}

// The answer is the optimum, OPTIMAL, in the four runs with the switch: 1 and 4 threads, without and with MILP_OA_HONEST.
// Without the switch nothing is counted (the answer there is the model's story, and the platform's). Which search meets the
// conic method's point is the platform's too (x86-64: one of the two thread counts, the tangents' own point in the other):
// one of them closes a leaf at a proven optimum.
void closes_at_the_optimum(const Model& m, double best) {
  const double tol = 1.2e-6 * std::abs(best);
  long long optimum = 0;
  for (const int threads : {1, 4}) {
    CHECK(none(run(m, false, threads).c));
    for (const bool honest : {false, true}) {
      const Run on = run(m, true, threads, honest);
      const OaLeafProofCounts::Of& c = on.c.main;
      bool ok = CHECK(on.r.status == Status::Optimal);
      ok = CHECK_NEAR(on.r.objective, best, tol) && ok;
      ok = CHECK(on.r.bound <= best + 1e-7) && ok;
      ok = CHECK(c.asked >= c.optimum + c.bound && c.given_up == 0) && ok;
      if (!ok) show(honest ? "with MILP_OA_HONEST" : "alone", on);
      if (!honest) optimum += c.optimum;  // with it the point is judged before the leaf would close on it
    }
  }
  CHECK(optimum >= 1);
}

}  // namespace

TEST(oa_leaf_proof_store_keeps_the_bound_of_a_failure) {
  FixedOptima s, worker;
  worker.add({1.0}, {}, -3.5), worker.add({2.0}, {}, kInf), worker.add({3.0}, {});
  s.merge(worker);
  std::vector<double> x{7.0};
  double bound = 1.0;
  CHECK(s.find({1.0}, x, &bound) == FixedOptima::Known::Failed && bound == -3.5);
  CHECK(s.find({2.0}, x, &bound) == FixedOptima::Known::Failed && bound == kInf);  // no point has these integers
  bound = 1.0;
  CHECK(s.find({3.0}, x, &bound) == FixedOptima::Known::Failed && bound == 1.0);  // nothing is proven
  CHECK(x == std::vector<double>{7.0});
}

// The integral point of a node with every integer fixed (integral_point_closes; tiny 10): OPTIMAL at -4.7562536.
TEST(oa_leaf_proof_integral_point) {
  const Model m = read_lp_string(
      "min\n obj: - 0.201 x0 + 0.603 x1 + 1.207 x2 + 1.408 x4 - 0.786 w1 + 1.595 w2 - 0.292 w3 + 0.887 w4 - 6.55e-09 y1"
      " - 1.76e-09 y2 + 1.8e-09 y3 + 4e-09 y4 + 1.59e-09 y5 + 2.22e-09 y6 + 3.81e-09 y7\nst\n"
      " kn0: x0 + 4 x1 + 2 x2 + 7 x4 <= 11\n"
      " tr0: - 3 y1 - 2 y2 + 4 y3 + 4 y4 + 3 y5 + 4 y6 + 4 y7 - 2520000 x0 - 2520000 x1 - 2520000 x2 - 2520000 x4 <= 15960000\n"
      " tr1: - 3 y1 + 3 y2 - 3 y3 + 4 y4 - 3 y5 + 2 y6 + 2 y7 - 2160000 x0 - 2160000 x1 - 2160000 x2 - 2160000 x4 <= 21360000\n"
      " tr2: 4 y1 - y2 - 2 y4 + 3 y5 + 4 y6 - 3240000 x0 - 3240000 x1 - 3240000 x2 - 3240000 x4 <= 7080000\n"
      " tr3: 2 y1 - 3 y3 + y4 + 3 y5 + 3 y7 - 480000 x0 - 480000 x1 - 480000 x2 - 480000 x4 <= 4920000\n"
      " rad: t - 0.24 x0 - 0.46 x1 - 0.52 x2 - 0.89 x4 = 1.81\n q: [ w1 ^ 2 + w2 ^ 2 + w3 ^ 2 + w4 ^ 2 - t ^ 2 ] <= 0\n"
      "bounds\n y1 <= 12000000\n y2 <= 12000000\n y3 <= 12000000\n y4 <= 12000000\n y5 <= 12000000\n y6 <= 12000000\n"
      " y7 <= 12000000\n w1 free\n w2 free\n w3 free\n w4 free\nbinary\n x0 x1 x2 x4\nend\n");
  // x0 = x4 = 1.
  const double best = -0.201 + 1.408 - 2.94 * std::sqrt(0.786 * 0.786 + 1.595 * 1.595 + 0.292 * 0.292 + 0.887 * 0.887) - 0.0588345;
  CHECK_NEAR(best, -4.75666476296, 1e-10);
  closes_at_the_optimum(m, best);
}

// The re-solve of a node with every integer fixed (unsolved_branch; tiny 43): OPTIMAL at -7.5586173.
TEST(oa_leaf_proof_leaf_solved_again) {
  const Model m = read_lp_string(
      "min\n obj: 1.801 x0 - 1.501 x1 + 1.501 x2 + 3.002 x3 + 1.201 x4 + 3.002 x5 - 1.083 w1 - 0.806 w4 - 1.864 w5 + 0.607 w6"
      " - 1.365 w7 + 0.799 w8 - 3.97e-10 y4 - 2.82e-09 y6\nst\n kn0: 7 x0 + x1 + 2 x2 + 6 x3 + x4 + 9 x5 <= 14\n"
      " kn1: x0 + 3 x1 + x2 + 4 x3 + x4 + 6 x5 >= 6\n"
      " tr1: 2 y4 + 2 y6 - 153900 x0 - 153900 x1 - 153900 x2 - 153900 x3 - 153900 x4 - 153900 x5 <= 866400\n"
      " rad: t - 0.48 x0 - 0.56 x1 - 0.15 x2 - 0.37 x3 - 0.55 x4 - 0.75 x5 = 1.73\n"
      " q: [ w1 ^ 2 + w4 ^ 2 + w5 ^ 2 + w6 ^ 2 + w7 ^ 2 + w8 ^ 2 - t ^ 2 ] <= 0\n"
      "bounds\n y4 <= 570000\n y6 <= 570000\n w1 free\n w4 free\n w5 free\n w6 free\n w7 free\n w8 free\n"
      "binary\n x0 x1 x2 x3 x4 x5\nend\n");
  // x1 = x4 = x5 = 1; y6 at its bound, y4 at what tr1 leaves: (866400 + 3 * 153900) / 2 - 570000.
  const double ball = std::sqrt(1.083 * 1.083 + 0.806 * 0.806 + 1.864 * 1.864 + 0.607 * 0.607 + 1.365 * 1.365 + 0.799 * 0.799);
  const double best = -1.501 + 1.201 + 3.002 - 3.59 * ball - 2.82e-9 * 570000.0 - 3.97e-10 * 94050.0;
  CHECK_NEAR(best, -7.55919394615, 1e-10);
  closes_at_the_optimum(m, best);
}

// No point with a proof (tiny 49): OPTIMAL at -7.9142142 without the switch. The leaf is given up at what is proven, which is
// the optimum itself: not OPTIMAL, or right.
TEST(oa_leaf_proof_without_one_keeps_the_bound) {
  const Model m = read_lp_string(
      "min\n obj: - 2.23 x0 + 0.892 x1 - 0.446 x4 - 0.958 w1 + 0.9 w2 - 0.077 w4 - 1.13 w5 + 1.189 w6 + 2.12e-09 y0"
      " + 7.6e-11 y1 + 3.69e-09 y2 + 2.65e-09 y3 + 5.08e-09 y4 - 1.18e-09 y5 - 5.88e-09 y6\nst\n"
      " kn0: 3 x0 + 9 x1 + 8 x4 <= 18\n"
      " tr0: - y0 + y1 - y2 - 3 y4 + y5 + 2 y6 - 7800 x0 - 7800 x1 - 7800 x4 <= 390000\n"
      " rad: t - 0.35 x0 - 0.54 x1 - 0.47 x4 = 1.67\n q: [ w1 ^ 2 + w2 ^ 2 + w4 ^ 2 + w5 ^ 2 + w6 ^ 2 - t ^ 2 ] <= 0\n"
      "bounds\n y0 <= 260000\n y1 <= 260000\n y2 <= 260000\n y3 <= 260000\n y4 <= 260000\n y5 <= 260000\n y6 <= 260000\n"
      " w1 free\n w2 free\n w4 free\n w5 free\n w6 free\nbinary\n x0 x1 x4\nend\n");
  const double best = -7.91481436486;  // x0 = x4 = 1
  for (const int threads : {1, 4}) {
    CHECK(none(run(m, false, threads).c));
    for (const bool honest : {false, true}) {
      const Run on = run(m, true, threads, honest);
      const double tol = 1.2e-6 * std::abs(best);
      bool ok = CHECK(on.r.status == Status::NumericalError || (on.r.status == Status::Optimal && std::abs(on.r.objective - best) <= tol));
      ok = CHECK(on.r.objective >= best - tol && on.r.objective <= best + 1e-3) && ok;
      ok = CHECK(on.r.bound <= best + 1e-7 && on.r.bound >= best - 1e-5) && ok;
      if (!ok) show("without a proof", on);
    }
  }
}

// A convex row that is no cone: the solve without the switch.
TEST(oa_leaf_proof_needs_cones_alone) {
  const Model m = read_lp_string(
      "min\n obj: 3 t - x\nst\n u_: u - 3 x - 1 = 0\n v_: v - 4 x + 1 = 0\n q: [ u^2 + v^2 - t^2 ] <= 0\n"
      " c: [ u^2 + v^2 ] <= 1000\n pick: x + y >= 1\nbounds\n 0 <= u <= 20\n -20 <= v <= 20\n 0 <= t <= 40\n"
      " 0 <= x <= 3\n 0 <= y <= 3\ngeneral\n x y\nend\n");
  const Run off = run(m, false), on = run(m, true);
  CHECK(none(on.c));
  CHECK(on.r.status == off.r.status && on.r.objective == off.r.objective);
  CHECK(on.r.stats.work == off.r.stats.work && on.r.stats.nodes == off.r.stats.nodes);
}
