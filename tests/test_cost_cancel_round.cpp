// MILP_COST_CANCEL_ROUND (T-0946; off): a cost that an aggregation or substitution cancels goes to 0 only within what the
// steps' rounding and the input's decimals can leave of an exact cancellation, not within 1e-14 of its terms.

#include <cmath>
#include <cstdio>
#include <string>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

const Logger kQuiet(0);

SolverParams quiet(int threads, bool deterministic) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = deterministic;
  p.time_limit = 30.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

PresolveStats presolve_stats(const Model& m, const PresolveOptions& o) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  Presolver pre;
  pre.run(p, o, kQuiet);
  return pre.stats();
}

// prod2:1:23 of the adversary (seed 1, 20,000 models; T-0943). X2 = X3 / 5 and X1 = X3 / 5 aggregated leave X3 the cost
// -2^45 + (5 2^45 + 2) / 5 - 3 / 5 = -0.2 exactly, computed -0.203125 (each quotient rounds by 0.0016 at 2^45): 25 ulps of
// the terms, within the band's 1e-14 (0.35). Cancelled, X3 has no price and stays at 0: -20 against the optimum -25
// (X0 = 5, X3 = 25).
const char* const kProd2_23 =
    "NAME adv_prod2_1_23\nROWS\n N OBJ\n E R0\n E R1\n L R2\n G R3\nCOLUMNS\n"
    " M0 'MARKER' 'INTORG'\n X0 OBJ -4.0\n X0 R2 1.0\n X0 R3 1.0\n N0 'MARKER' 'INTEND'\n"
    " X1 OBJ 175921860444162.0\n X1 R1 -5.0\n X2 OBJ -3.0\n X2 R0 5.0\n"
    " X3 OBJ -35184372088832.0\n X3 R0 -1.0\n X3 R1 1.0\n X3 R3 1.0\n"
    "RHS\n b R0 0.0\n b R1 0.0\n b R2 5.0\n b R3 1.0\n"
    "BOUNDS\n LO b X0 0.0\n UP b X0 6.0\n LO b X1 0.0\n PL b X1\n LO b X2 0.0\n PL b X2\n LO b X3 0.0\n UP b X3 25.0\n"
    "ENDATA\n";

// min c1 x1 + c2 x2 - K x3 with m2 x2 - x3 = 0, x3 - m1 x1 = 0 and 0 <= x3 <= m1 m2, c1 = m1 K + n1, c2 = n2: two
// aggregations leave x3 the cost n1 / m1 + n2 / m2 out of terms about K. The optimum: min(0, n1 m2 + n2 m1), every
// term of it an integer below 2^53 at x3 = m1 m2 (K up to 2^45 with m1, m2 up to 13).
Model two_aggregations(double K, int m1, int m2, int n1, int n2) {
  ModelBuilder b;
  const Index x1 = b.add_col("x1", m1 * K + n1, 0.0, kInf);
  const Index x2 = b.add_col("x2", n2, 0.0, kInf);
  const Index x3 = b.add_col("x3", -K, 0.0, static_cast<double>(m1) * m2);
  const Index e2 = b.add_row("e2", 0.0, 0.0);
  b.add_coef(e2, x2, m2), b.add_coef(e2, x3, -1.0);
  const Index e1 = b.add_row("e1", 0.0, 0.0);
  b.add_coef(e1, x3, 1.0), b.add_coef(e1, x1, -m1);
  return b.build();
}

}  // namespace

TEST(cost_cancel_round_prod2_23) {
  const Model m = read_mps_string(kProd2_23);
  // Presolve alone: the band cancels the cost, the switch keeps it, with MILP_SUBST_EXACT at 0 and 1 (whose
  // cancelled_data refuses it: the first step's rounding is in its record).
  for (const bool exact : {false, true}) {
    PresolveOptions off;
    off.subst_exact = exact;
    PresolveOptions on = off;
    on.cost_cancel_round = true;
    const PresolveStats a = presolve_stats(m, off), b = presolve_stats(m, on);
    CHECK(a.aggregations == 2 && b.aggregations == 2);
    CHECK(a.cost_cancels == 1 && a.cost_round_kept == 0 && a.cost_round_cancelled == 0);
    if (!CHECK(b.cost_cancels == 0 && b.cost_round_kept == 1 && b.cost_round_cancelled == 0)) {
      std::printf("  subst_exact %d: %lld cancelled, %lld kept\n", exact, b.cost_cancels, b.cost_round_kept);
    }
  }
  // The whole solve, at 1 and 4 threads, deterministic or not.
  milp_test::ScopedEnv env("MILP_COST_CANCEL_ROUND", "0");
  for (const char* exact : {"0", "1"}) {
    env.set("MILP_SUBST_EXACT", exact);
    for (int s = 0; s < 4; ++s) {
      const SolverParams params = quiet(s & 1 ? 4 : 1, s & 2);
      const long long before = Presolver::cost_cancel_round_total();
      env.set("MILP_COST_CANCEL_ROUND", "0");
      const SolveResult r0 = solve(m, params);
      // Without the switch: the band's answer. This documents the case; a later fix elsewhere may move it.
      if (!CHECK(r0.status == Status::Optimal && std::abs(r0.objective + 20.0) <= 1e-6)) {
        std::printf("  off, subst_exact %s, setting %d: %s %.17g\n", exact, s, to_string(r0.status), r0.objective);
      }
      CHECK(Presolver::cost_cancel_round_total() == before);
      env.set("MILP_COST_CANCEL_ROUND", "1");
      const SolveResult r1 = solve(m, params);
      if (!CHECK(r1.status == Status::Optimal && r1.has_solution && std::abs(r1.objective + 25.0) <= 1e-6)) {
        std::printf("  on, subst_exact %s, setting %d: %s %.17g\n", exact, s, to_string(r1.status), r1.objective);
      }
      CHECK(r1.has_solution && m.violation(r1.x).max() <= 1e-6);
      CHECK(Presolver::cost_cancel_round_total() > before);
    }
  }
}

TEST(cost_cancel_round_two_aggregations) {
  // Every remainder n1 / m1 + n2 / m2 out of terms K = 2^41 .. 2^45. Presolve alone: where the exact remainder is 0
  // the switch cancels what the band cancels. Where the band cancels a remainder that is data and the switch keeps it,
  // the whole solve with the switch: the optimum. Where the switch cancels it too, the remainder is within the steps'
  // rounding, which cannot tell it from 0 (counted: as prod2's #12572, 1/39 under one ulp of 2^48).
  int cases = 0, zero = 0, band_lost = 0, kept = 0, under = 0, wrong = 0;
  for (int k = 41; k <= 45; ++k) {
    const double K = std::ldexp(1.0, k);
    for (const int m1 : {3, 5, 7, 13}) {
      for (const int m2 : {3, 5, 7, 13}) {
        for (int n1 = -3; n1 <= 3; ++n1) {
          for (int n2 = -3; n2 <= 3; ++n2) {
            if (n1 == 0 && n2 == 0) continue;
            ++cases;
            const Model m = two_aggregations(K, m1, m2, n1, n2);
            const long long num = static_cast<long long>(n1) * m2 + static_cast<long long>(n2) * m1;  // m1 m2 x the rest
            PresolveOptions on;
            on.cost_cancel_round = true;
            const PresolveStats a = presolve_stats(m, PresolveOptions{}), b = presolve_stats(m, on);
            if (num == 0) {
              ++zero;
              if (!CHECK(b.cost_round_kept == 0 && b.cost_cancels == a.cost_cancels)) {
                std::printf("  K 2^%d, %d/%d %+d/%d: exact 0, kept\n", k, n1, m1, n2, m2);
              }
              continue;
            }
            if (a.cost_cancels == 0) continue;  // the band keeps it as well
            ++band_lost;
            if (b.cost_round_kept == 0) {
              ++under;
              continue;
            }
            ++kept;
            const milp_test::ScopedEnv env("MILP_COST_CANCEL_ROUND", "1");
            const SolveResult r = solve(m, quiet(1, true));
            const double opt = std::min(0.0, static_cast<double>(num));
            if (!CHECK(r.status == Status::Optimal && std::abs(r.objective - opt) <= 1e-6 * (1.0 + std::abs(opt)))) {
              ++wrong;
              std::printf("  K 2^%d, %d/%d %+d/%d: %s %.17g, optimum %g\n", k, n1, m1, n2, m2, to_string(r.status),
                          r.objective, opt);
            }
          }
        }
      }
    }
  }
  std::printf("  cost_cancel_round: %d models, %d with the exact remainder 0, %d data that the band cancels, %d of them "
              "kept by the switch (%d wrong with it), %d within the steps' rounding\n", cases, zero, band_lost, kept, wrong,
              under);
  CHECK(zero > 0);
  CHECK(band_lost > 0);
  CHECK(kept > 0);
}
