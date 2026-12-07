// Regression tests for wrong answers found by fuzzing: one small model each under tests/data/regression/,
// solved in every mode against its known optimum, plus a check of the step that went wrong.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

Model read_regression(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

}  // namespace

// Fuzz case 2419 (T-0024): cut probing on x7 = 0 (infeasible, not proved by the propagator) drives the lower bounds
// of x3 and x6 up to 6e307. The variable bound x3 >= 6e307 - 6e307 x7 stored from it made the aggregated knapsack
// cover lose the row's other terms (capacity 2.04 instead of 6.055) and cut off the optimum 21.1 (23.0333 without
// presolve up to v0.13.0). With and without presolve, 1 and 2 threads, opportunistic and deterministic.
TEST(regression_case2419_optimum) {
  const Model m = read_regression("case2419.mps");
  for (int presolve = 0; presolve < 2; ++presolve) {
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        SolverParams params;
        params.verbosity = 0;
        params.threads = threads;
        params.deterministic = det != 0;
        params.presolve = presolve != 0;
        params.time_limit = 60.0;
        params.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, params);
        CHECK(r.status == Status::Optimal);
        if (!CHECK_NEAR(r.objective, 21.1, 1e-6)) {
          std::printf("  presolve %d, %d threads, deterministic %d: %.10g\n", presolve, threads, det, r.objective);
        }
      }
    }
  }
}

// T-0107's scaled fuzz (T-0112): a node LP point integral only within the integrality tolerance closed its node at
// the LP's value while its point with the integers rounded (and the rest re-solved) was much worse. intclose1: a
// binary at 5.5e-7 with a coefficient of 6.1e6 buys 3.4 of slack on a row with a side of 2e9; the node closed at
// -180.78, the repaired point -89.1067 became the answer, and the optimum -171.9669 (the binary at 1) was lost.
// intclose2 (no presolve: -255.029) and intclose3 (-1110.22, from the root's own LP point) the same. intclose4
// (tight_row seed 1077003 case 11631) is the fix's own trap: a node with every integer fixed, a binary off its
// bound by 3.3e-7, the node LP -18.93 against -9.565 exactly; kept open, it had nothing to branch on, its
// fixed-integer re-solve failed numerically and the result was NUMERIC (the node now closes at the repaired
// point). Each against its known optimum within the gap tolerance, with and without presolve, 1 and 2 threads,
// opportunistic and deterministic.
TEST(regression_intclose_optimum) {
  struct Case {
    const char* file;
    double optimum;
  };
  const Case cases[] = {{"intclose1.mps", -171.9669342},
                        {"intclose2.mps", -1002.718077},
                        {"intclose3.mps", -1550.807143},
                        {"intclose4.mps", -9.565279849}};
  for (const Case& c : cases) {
    const Model m = read_regression(c.file);
    for (int presolve = 0; presolve < 2; ++presolve) {
      for (int threads = 1; threads <= 2; ++threads) {
        for (int det = 0; det < 2; ++det) {
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = det != 0;
          params.presolve = presolve != 0;
          params.time_limit = 60.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const SolveResult r = solve(m, params);
          CHECK(r.status == Status::Optimal);
          if (!CHECK_NEAR(r.objective, c.optimum, 1e-4 * std::abs(c.optimum))) {
            std::printf("  %s: presolve %d, %d threads, deterministic %d: %.10g (optimum %.10g)\n", c.file, presolve,
                        threads, det, r.objective, c.optimum);
          }
        }
      }
    }
  }
}

// MILP_INT_SLACK=1 (T-0141): a point whose integers are integral only within the integrality tolerance and whose
// rounded integers break the rows is not a solution. lift_round 1077001/6170 (T-0124): the root LP point has lb1 = 1 -
// 3.5e-9 with a coefficient of 4e8, 1.4 units of slack on r3; it closed the root at 6.921 (exact optimum 16.8108219,
// exact enumeration, also with the rows relaxed by 1e-6). 6470: the same through verified_point's fallback to the
// unrounded point when the fixed-integer re-solve failed: -24.088 (exact -19.39724503). near_integral 1077001/2666
// (presolved): every point of the reduced problem is such a point (the presolved rows are stricter than the original
// ones, T-0135) and the reduced search ends INFEASIBLE; the model holds -222.9497564 within 1e-6 (infeasible in exact
// arithmetic), so the refused point sends it to the solve without presolve. With and without presolve, 1 and 2
// threads, opportunistic and deterministic. MILP_INT_SLACK=2 (T-0164) and =3 (T-0172, the default) the same: the
// rounded points break the rows by far more than their rounding error. lift_round 1077003/10332 (T-0124's bed): the
// repair LP with the rows relaxed by 0.999e-6 holds the rounded integers at x_in's objective, -1.758, missing r3 by
// 1.028e-6 (exactly) on sum |a x| = 2.6e8, within the rounding error there; =2 took x_in for it (exact optimum
// 1.026309285, also with the rows relaxed by 1e-6). The rounding allowance is not given on top of the relaxed rows.
TEST(regression_int_slack_optimum) {
  struct Case {
    const char* file;
    double optimum;
  };
  const Case cases[] = {{"t0141_lift_round6170.mps", 16.8108219},
                        {"t0141_lift_round6470.mps", -19.39724503},
                        {"t0141_near_integral2666.mps", -222.9497564},
                        {"t0164_lift_round10332.mps", 1.026309285}};
  for (int k = 0; k < 12; ++k) {
    const char* slack = k < 4 ? "1" : k < 8 ? "2" : "3";
    const Case& c = cases[k % 4];
    milp_test::ScopedEnv env("MILP_INT_SLACK", slack);
    const Model m = read_regression(c.file);
    for (int presolve = 0; presolve < 2; ++presolve) {
      for (int threads = 1; threads <= 2; ++threads) {
        for (int det = 0; det < 2; ++det) {
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = det != 0;
          params.presolve = presolve != 0;
          params.time_limit = 60.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const SolveResult r = solve(m, params);
          CHECK(r.status == Status::Optimal);
          if (!CHECK_NEAR(r.objective, c.optimum, 1e-6 * std::max(1.0, std::abs(c.optimum)))) {
            std::printf("  %s: slack %s, presolve %d, %d threads, deterministic %d: %.10g (optimum %.10g)\n", c.file,
                        slack, presolve, threads, det, r.objective, c.optimum);
          }
        }
      }
    }
  }
}

// MILP_INT_SLACK=2 (T-0164; =3, T-0172's default, too): a point whose rounded integers break a row by no more than the
// row's rounding error is a solution, and an all-integer row broken by no more than that does not make a leaf
// infeasible. Two models
// of the scaled presolve fuzz (near_integral, seed 1430001), both holding their optimum within 1e-6 (exact enumeration)
// and infeasible in exact arithmetic. 4956: with presolve, the optimum's rounded point breaks a presolved row by
// 1.14e-5 on sum |a x| = 6.2e10, where the row cannot represent its value to better than 1.1e-4; MILP_INT_SLACK=1
// refused it and the search ended OPTIMAL -696.2078763, 1.0 worse, in every mode with presolve (about 100 such
// failures per seed of the fuzz). 2327: with presolve, the fixed-integer re-solve of a leaf finds an all-integer row
// broken by 1.5e-5 on sum |a x| = 1.3e11 (rounding error 1.7e-4); MILP_INT_SLACK=1 called the leaf infeasible and the
// search ended INFEASIBLE in every mode with presolve. With =2 it ends NUMERIC there (as with the check off), which
// the test allows; without presolve it is OPTIMAL. With and without presolve, 1 and 2 threads, opportunistic and
// deterministic, once with MILP_INT_SLACK as the environment has it (unset: the default) and once with =2, so the test
// fails if the default goes back to =1. With the fuzz's helper budgets (MILP_FJ_FIRST_RELEASE 1e5, MILP_CDS_FIRST 1e6,
// unless the environment sets them): with the solver's, every deterministic solve of 4956 spends 1.3 s in the
// conflict search before the root, whatever MILP_INT_SLACK is.
TEST(regression_int_slack_rounding_error) {
  struct Case {
    const char* file;
    double optimum;
    bool numeric_with_presolve;  // NUMERIC is allowed with presolve
  };
  const Case cases[] = {{"t0164_near_integral4956.mps", -697.2078763, false},
                        {"t0164_near_integral2327.mps", -61.20511961, true}};
  milp_test::ScopedEnv budget;
  if (!std::getenv("MILP_FJ_FIRST_RELEASE")) budget.set("MILP_FJ_FIRST_RELEASE", "1e5");
  if (!std::getenv("MILP_CDS_FIRST")) budget.set("MILP_CDS_FIRST", "1e6");
  for (const Case& c : cases) {
    const Model m = read_regression(c.file);
    for (int arm = 0; arm < 2; ++arm) {
      milp_test::ScopedEnv env;
      if (arm == 1) env.set("MILP_INT_SLACK", "2");
      const char* slack = std::getenv("MILP_INT_SLACK");
      for (int presolve = 0; presolve < 2; ++presolve) {
        for (int threads = 1; threads <= 2; ++threads) {
          for (int det = 0; det < 2; ++det) {
            SolverParams params;
            params.verbosity = 0;
            params.threads = threads;
            params.deterministic = det != 0;
            params.presolve = presolve != 0;
            params.time_limit = 60.0;
            params.mem_limit_mb = milp_test::kTestMemLimitMb;
            const SolveResult r = solve(m, params);
            const bool right = r.status == Status::Optimal &&
                               std::abs(r.objective - c.optimum) <= 1e-6 * std::max(1.0, std::abs(c.optimum));
            const bool ok = right || (c.numeric_with_presolve && presolve && r.status == Status::NumericalError);
            if (!CHECK(ok)) {
              std::printf("  %s: MILP_INT_SLACK %s, presolve %d, %d threads, deterministic %d: status %d, %.10g "
                          "(optimum %.10g)\n",
                          c.file, slack ? slack : "unset", presolve, threads, det, static_cast<int>(r.status),
                          r.objective, c.optimum);
            }
          }
        }
      }
    }
  }
}

// T-0107's search_prunemargin1 (T-0111): columns shifted by 1e8 to 1e9 and an objective constant of 8.6e10 that
// cancels them (true objective 14.68 at the first incumbent, optimum 2.598191770). The pruning margin was 1e-9 x
// |c^T x| without the constant, 86: the root (LP bound -65.5, 2.598 after its cut) was pruned against the incumbent
// 14.68, OPTIMAL 14.68457945. With and without presolve, 1 and 2 threads, opportunistic and deterministic. Without
// presolve the search meets the fault; with presolve (default settings) presolve's forcing rows decided the model
// (14.68 up to v0.15.0, then right with v0.15.1's forcing rows, T-0101), so that arm guards the default settings.
// The bar. Without presolve the search ends at one of two points: 2.598288134 (feasibility jump's point, when it
// comes before the root heuristics) or 2.597686768 (the root LP sub-MIP's, when it does not; 2.59768655 reported).
// They differ only in av2, 8.1e7, by 5.7e-7 (38 ulp, well inside the primal tolerance), which its cost -1062.4
// makes 6.0e-4 of objective: on this model's shifted columns the objective is not resolved more finely than that,
// and the search's own bar (mip_rel_gap x |opt|, 2.6e-4 around the optimum 2.598191770) is finer. Deterministic
// mode takes feasibility jump's point at a fixed sync and keeps that bar; opportunistic mode (whichever thread
// comes first, decided by the machine's load) accepts either point within 1e-3 relative (2.6e-3, both inside;
// the fault's 14.68 is 12.1 away, 4600 times that bar).
TEST(regression_prune_margin_shifted_columns) {
  const Model m = read_regression("search_prunemargin1.mps");
  const double opt = 2.598191770;
  for (int presolve = 0; presolve < 2; ++presolve) {
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        SolverParams params;
        params.verbosity = 0;
        params.threads = threads;
        params.deterministic = det != 0;
        params.presolve = presolve != 0;
        params.time_limit = 60.0;
        params.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, params);
        CHECK(r.status == Status::Optimal);
        const double bar = det != 0 ? params.mip_rel_gap : 1e-3;
        if (!CHECK(std::abs(r.objective - opt) <= bar * std::abs(opt))) {
          std::printf("  presolve %d, %d threads, deterministic %d: %.10g\n", presolve, threads, det, r.objective);
        }
      }
    }
  }
}

// T-0107's scaled fuzz (T-0122, W3): the root LP's objective (-0.70) was 8.9 above its own safe dual bound, the
// subtree with the optimum (feasible only within 1.2e-7 on a row with a side of 9.6e8) was dropped when its LP
// failed with all integers fixed, and the final bound's floor, the root LP's objective, hid the dropped subtree:
// OPTIMAL -0.7467184681, optimum -9.606491126. search_rootfloor1 shows it with presolve, its presolved model also
// without. An answer is right when it is OPTIMAL at the optimum within the gap tolerance, or not OPTIMAL with a
// bound at or below the optimum (the dropped subtree's bound). 1 and 2 threads, opportunistic and deterministic.
TEST(regression_root_floor_dropped_subtree) {
  const double opt = -9.606491126;
  const char* files[] = {"search_rootfloor1.mps", "search_rootfloor1_presolved.mps"};
  for (const char* file : files) {
    const Model m = read_regression(file);
    for (int presolve = 0; presolve < 2; ++presolve) {
      for (int threads = 1; threads <= 2; ++threads) {
        for (int det = 0; det < 2; ++det) {
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = det != 0;
          params.presolve = presolve != 0;
          params.time_limit = 60.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const SolveResult r = solve(m, params);
          const double tol = params.mip_rel_gap * std::abs(opt);
          const bool ok = r.status == Status::Optimal ? std::abs(r.objective - opt) <= tol : r.bound <= opt + tol;
          if (!CHECK(ok)) {
            std::printf("  %s, presolve %d, %d threads, deterministic %d: %s, objective %.10g, bound %.10g\n", file,
                        presolve, threads, det, to_string(r.status), r.objective, r.bound);
          }
        }
      }
    }
  }
}

namespace {

// A model whose objective has a constant of 1e11 cancelling c^T x, built either way the search can get one:
// a column F fixed at L = 1e11 with cost 1 (presolve removes it and the offset becomes L; without presolve no
// offset) or the model's own constant (Model::obj_offset). B in [L - 1000, L] with cost -1 sits in three <= rows
// with sides L + 155..316 beside 8 binaries; B = L + min(0, min_i (side_i - L - a_i y)). The true objective is
// about -10, c^T x about -1e11 where the offset is the search's: a margin of 1e-9 |c^T x| = 100 pruned the root
// against the first incumbent (-9.29, optimum -10.19). maximize: every cost and the constant negated.
struct OffsetModel {
  static constexpr double kL = 1e11;
  static constexpr int kN = 8, kM = 3;
  static constexpr double cost[kN] = {-4.69, -10.19, -3.79, -6.19, -4.49, -9.29, -8.69, -8.99};
  static constexpr double a[kM][kN] = {{123, 88, 140, 66, 52, 102, 43, 146},
                                       {89, 95, 117, 137, 138, 40, 129, 97},
                                       {74, 132, 142, 69, 115, 53, 80, 43}};
  static constexpr double side[kM] = {155, 156, 316};  // above L

  static Model build(bool fixed_column, bool maximize) {
    const double s = maximize ? -1.0 : 1.0;
    ModelBuilder b;
    b.model().sense = maximize ? ObjSense::Maximize : ObjSense::Minimize;
    if (fixed_column) b.add_col("F", s, kL, kL);
    else b.model().obj_offset = s * kL;
    const Index bc = b.add_col("B", -s, kL - 1000, kL);
    Index y[kN];
    for (int j = 0; j < kN; ++j) y[j] = b.add_col("y" + std::to_string(j), s * cost[j], 0, 1, VarType::Integer);
    for (int i = 0; i < kM; ++i) {
      const Index r = b.add_row("R" + std::to_string(i), -kInf, kL + side[i]);
      b.add_coef(r, bc, 1);
      for (int j = 0; j < kN; ++j) b.add_coef(r, y[j], a[i][j]);
    }
    return b.build();
  }
  // The minimum of the true objective, by enumeration of the binaries (B - L in small numbers).
  static double optimum() {
    double best = kInf;
    for (int mask = 0; mask < (1 << kN); ++mask) {
      double t = 0.0, c = 0.0;
      for (int j = 0; j < kN; ++j) c += (mask >> j & 1) ? cost[j] : 0.0;
      for (int i = 0; i < kM; ++i) {
        double act = 0.0;
        for (int j = 0; j < kN; ++j) act += (mask >> j & 1) ? a[i][j] : 0.0;
        t = std::min(t, side[i] - act);
      }
      if (t >= -1000.0) best = std::min(best, c - t);
    }
    return best;
  }
};

}  // namespace

// The objective's constant made by presolve (a fixed column) and given by the model, both senses, with and
// without presolve, 1 and 2 threads, opportunistic and deterministic (T-0111).
TEST(regression_prune_margin_offset) {
  const double opt = OffsetModel::optimum();
  CHECK_NEAR(opt, -10.19, 1e-9);
  int bad = 0;
  for (int fixed_column = 0; fixed_column < 2; ++fixed_column) {
    for (int maximize = 0; maximize < 2; ++maximize) {
      const Model m = OffsetModel::build(fixed_column != 0, maximize != 0);
      const double want = maximize ? -opt : opt;
      for (int presolve = 0; presolve < 2; ++presolve) {
        for (int threads = 1; threads <= 2; ++threads) {
          for (int det = 0; det < 2; ++det) {
            SolverParams params;
            params.verbosity = 0;
            params.threads = threads;
            params.deterministic = det != 0;
            params.presolve = presolve != 0;
            params.time_limit = 60.0;
            params.mem_limit_mb = milp_test::kTestMemLimitMb;
            const SolveResult r = solve(m, params);
            if (r.status != Status::Optimal || !(std::abs(r.objective - want) <= params.mip_rel_gap * std::abs(want))) {
              ++bad;
              std::printf("  fixed column %d, maximize %d, presolve %d, %d threads, deterministic %d: %s %.10g\n",
                          fixed_column, maximize, presolve, threads, det, to_string(r.status), r.objective);
            }
          }
        }
      }
    }
  }
  CHECK_EQ(bad, 0);
}

// T-0107's scaled fuzz (T-0122, W4): the search ended at the optimum -26.31652057 with a point 1.2e-7 beyond a row
// with a side of 8.1e8; the final polish re-solved it with the integers fixed at a 1e-9 primal tolerance, lost 6%
// and returned OPTIMAL -24.77773004 with a bound of -26.31652057 (1 thread, opportunistic). search_polish1 shows it
// with presolve, its presolved model also without. Every result: OPTIMAL at the optimum within the gap tolerance,
// or not OPTIMAL with a bound at or below the optimum; and OPTIMAL never farther from its bound than the tolerance.
// 1 and 2 threads, opportunistic and deterministic.
TEST(regression_final_polish_keeps_claim) {
  const double opt = -26.31652057;
  const char* files[] = {"search_polish1.mps", "search_polish1_presolved.mps"};
  for (const char* file : files) {
    const Model m = read_regression(file);
    for (int presolve = 0; presolve < 2; ++presolve) {
      for (int threads = 1; threads <= 2; ++threads) {
        for (int det = 0; det < 2; ++det) {
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = det != 0;
          params.presolve = presolve != 0;
          params.time_limit = 60.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const SolveResult r = solve(m, params);
          const double tol = params.mip_rel_gap * std::abs(opt);
          const bool ok = r.status == Status::Optimal
                              ? std::abs(r.objective - opt) <= tol && std::abs(r.objective - r.bound) <= tol
                              : r.bound <= opt + tol;
          if (!CHECK(ok)) {
            std::printf("  %s, presolve %d, %d threads, deterministic %d: %s, objective %.10g, bound %.10g\n", file,
                        presolve, threads, det, to_string(r.status), r.objective, r.bound);
          }
        }
      }
    }
  }
}

// T-0146's scaled fuzz (T-0153): the search ends 2.2e-4 below the exact optimum -41.1432952007 with a point 1e-7
// beyond a row (within the feasibility tolerance); the final polish finds the exact point at a loss beyond OPTIMAL's
// gap tolerance, but within what the incumbent's violations are worth by the polish LP's duals, and they are within
// the rounding of its activities (0.22 of 1e-9 + 1e-13 of their magnitude, a row of activity 4.4e6), so the polished
// point is returned with OPTIMAL (7229a46 to a6b5cd0 kept the incumbent). Without presolve: OPTIMAL within 1e-5
// relative of the exact optimum (the polished point 1.6e-6 from it; the incumbent 2.2e-4). With presolve the presolved
// model's incumbent is 2.2e-8 beyond a row of magnitude 9e-3, 22 times its rounding: kept (OPTIMAL within the
// tolerance band, 5e-4 relative). A bound not above the optimum. 1 and 2 threads, opportunistic and deterministic.
TEST(regression_final_polish_takes_worth) {
  const double opt = -41.1432952007;
  const Model m = read_regression("final_polish_worth1.mps");
  for (int presolve = 0; presolve < 2; ++presolve) {
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        SolverParams params;
        params.verbosity = 0;
        params.threads = threads;
        params.deterministic = det != 0;
        params.presolve = presolve != 0;
        params.time_limit = 60.0;
        params.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, params);
        const double tol = presolve ? 5e-4 : 1e-5;
        const bool ok = r.status == Status::Optimal && std::abs(r.objective - opt) <= tol * std::abs(opt) &&
                        r.bound <= opt + 1e-5 * std::abs(opt);
        if (!CHECK(ok)) {
          std::printf("  presolve %d, %d threads, deterministic %d: %s, objective %.10g, bound %.10g\n", presolve,
                      threads, det, to_string(r.status), r.objective, r.bound);
        }
      }
    }
  }
}

// Search fuzz, margin family, seed 1430001 #372 (T-0153): the search ends at 3.864483 with a point 9.7e-8 beyond a
// row of magnitude 16 (97 times 1e-9 + 1e-13 of it: the tolerance, not rounding). The polished point with the same
// integers, 3.865326, loses exactly what the violation is worth by the duals, but the optimum, 3.8647539467 (the
// planted point), has other integers: returned with OPTIMAL, the polished point was 1.5e-4 relative from it against
// the default gap of 1e-4 (eb34269, deterministic). Every result: OPTIMAL within the gap of the optimum, with a bound
// not above it.
// With and without presolve, 1 and 2 threads, opportunistic and deterministic.
TEST(regression_final_polish_keeps_tolerance_point) {
  const double opt = 3.8647539467;
  const Model m = read_regression("final_polish_margin1.mps");
  for (int presolve = 0; presolve < 2; ++presolve) {
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        SolverParams params;
        params.verbosity = 0;
        params.threads = threads;
        params.deterministic = det != 0;
        params.presolve = presolve != 0;
        params.time_limit = 60.0;
        params.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, params);
        const bool ok = r.status == Status::Optimal && std::abs(r.objective - opt) <= 1e-4 * std::abs(opt) &&
                        r.bound <= opt + 1e-6 * std::abs(opt);
        if (!CHECK(ok)) {
          std::printf("  presolve %d, %d threads, deterministic %d: %s, objective %.10g, bound %.10g\n", presolve,
                      threads, det, to_string(r.status), r.objective, r.bound);
        }
      }
    }
  }
}

// The derived bounds of the cut data store (implied variable bounds, probing's implications) on case 2419: within
// +-1e9 (the cuts' double arithmetic cannot carry 6e307) and satisfied by the optimum.
TEST(regression_case2419_probe_derived_bounds) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(read_regression("case2419.mps"), &p));
  CutData d;
  d.build(p);
  d.probe(p, nullptr, 1000000);
  // The optimum in the model's column order x7 x6 x5 x4 x3 x2 x1.
  const std::vector<double> opt = {1.0, 1.35, 10.0, 0.0, 0.35, 0.0, 1.0};
  REQUIRE(p.num_cols() == static_cast<Index>(opt.size()));
  int stored = 0, bad = 0;
  for (Index j = 0; j < p.num_cols(); ++j) {
    for (int side = 0; side < 2; ++side) {
      for (const VarBound& vb : side ? d.vlb[j] : d.vub[j]) {
        ++stored;
        const double v0 = vb.constant, v1 = vb.constant + vb.coef, at = vb.constant + vb.coef * opt[vb.y];
        bad += !(std::abs(v0) <= 1e9 && std::abs(v1) <= 1e9);
        bad += side ? opt[j] < at - 1e-6 : opt[j] > at + 1e-6;
      }
    }
  }
  for (const ProbeImplication& im : d.probe_imps) {
    ++stored;
    const double at = im.v0 + (im.v1 - im.v0) * opt[im.y];
    bad += !(std::abs(im.v0) <= 1e9 && std::abs(im.v1) <= 1e9);
    bad += im.upper ? opt[im.x] > at + 1e-6 : opt[im.x] < at - 1e-6;
  }
  std::printf("  case 2419: %d derived bounds stored\n", stored);
  CHECK_EQ(bad, 0);
}

// Presolve's infeasibility verdicts within the rounding its own steps carried into a row (T-0116; T-0107's scaled
// fuzz, the scaled_* tests of test_presolve.cpp). Each model is feasible, and presolve (default settings, since
// v0.5.0) called it infeasible over a difference its steps had made:
//   r2_*  an empty row whose side is the rounding of the large values that entered it (subst2 2.4e-6, probing1
//         4.5e-5);
//   s1_*  a singleton row whose bound crosses the column's by the tolerances of the rows behind it, or whose integer
//         rounding with feas_tol / |a| misses an integer the point holds within the integrality tolerance (3235:
//         13.898 x = 13.898078692, x = 1 + 1.3e-7, rounded up to 2);
//   r2x_* an empty row left with the tolerance of an equation substituted into it or a column fixed at a bound
//         propagation had widened (sparsify82: T-0101's review; the forcing row it refuses leaves the margin);
//   p1_*  parallel rows whose sides cross by the dropped row's tolerance, compared in the kept row's units but
//         divided by its coefficient (clique11146: INFEASIBLE over 5.8e-17).
// Now every verdict compares with feas_tol plus what the row carries. Presolve alone gives no verdict. With
// MILP_INT_SLACK=0 the solve (default settings, one thread) gives the known optimum.
// MILP_INT_SLACK=1 (T-0141): near_integral3235 and tight_row8828 are infeasible exactly, also with the rows relaxed by
// 1e-6 (exact_mip.py). The optima above hold only through integers that are integral within the tolerance, whose
// offsets carry slack the rows need. The switch refuses such points: 3235 is INFEASIBLE, 8828 INFEASIBLE or NUMERIC,
// never OPTIMAL at -3.878157082. MILP_INT_SLACK=2 (T-0164) refuses only beyond the larger of 1e-6 and the rows'
// rounding error, max(1e-6, 2 (nnz + 1) eps sum |a x|): 8828 as with =1, and 3235 too. The unscaled model's
// optimum is -6588.928368, but the scaled row's data cannot hold it: the rounded optimum misses row e0 by 1.858e-6
// (exactly) on sum |a x| = 6.7e8 with 4 nonzeros, beyond max(1e-6, 1.49e-6) (the rule would need k = 2.50), so
// INFEASIBLE is the right answer for the model as given. The sum 1e-6 + 2 r took it (k 1.16), and with it a point
// 182 below the optimum in the scaled fuzz's timewindow 1430001 #8935 once presolve had halved its row (k 1.90; the
// larger refuses it up to k 3.4). =3 (T-0172, the default) as =2.
TEST(regression_t0116_presolve_verdicts_within_rounding) {
  enum class Slack { Same, Infeasible, NoOptimum };  // the answer with MILP_INT_SLACK=1, or 2 and 3
  struct Case {
    const char* file;
    double opt;
    Slack slack;   // MILP_INT_SLACK=1
    Slack slack2;  // MILP_INT_SLACK=2 and 3
  };
  const Logger quiet(0);
  for (const char* slack : {"0", "1", "2", "3"}) {
    milp_test::ScopedEnv env("MILP_INT_SLACK", slack);
    const char on = slack[0];
    const Slack S = Slack::Same;
    for (const Case& c : {Case{"t0116_r2_probing1.mps", -20.29364615, S, S}, Case{"t0116_r2_subst2.mps", -14.0, S, S},
                          Case{"t0116_s1_random10032.mps", -0.925, S, S}, Case{"t0116_s1_random6764.mps", 9.0, S, S},
                          Case{"t0116_s1_near_integral3235.mps", -6588.928368, Slack::Infeasible, Slack::Infeasible},
                          Case{"t0116_s1_tight_row8828.mps", -3.878157082, Slack::NoOptimum, Slack::NoOptimum},
                          Case{"t0116_r2x_divisor5193.mps", -5.0, S, S}, Case{"t0116_r2x_sparsify82.mps", 27.0, S, S},
                          Case{"t0116_r2x_random4452.mps", -23.625, S, S},
                          Case{"t0116_p1_clique11146.mps", 8.0, S, S}}) {
      const Model m = read_regression(c.file);
      MipProblem p;
      REQUIRE(MipProblem::from_model(m, &p));
      Presolver pre;
      if (!CHECK(pre.run(p, PresolveOptions{}, quiet) != PresolveStatus::Infeasible))
        std::printf("  %s: presolve\n", c.file);
      SolverParams params;
      params.verbosity = 0;
      params.threads = 1;
      params.time_limit = 60.0;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, params);
      const Slack want = on == '0' ? Slack::Same : on == '1' ? c.slack : c.slack2;
      if (want == Slack::Infeasible) {
        if (!CHECK(r.status == Status::Infeasible)) std::printf("  %s, slack %s: %s\n", c.file, slack, to_string(r.status));
      } else if (want == Slack::NoOptimum) {
        if (!CHECK(r.status == Status::Infeasible || r.status == Status::NumericalError))
          std::printf("  %s, slack %s: %s %.10g\n", c.file, slack, to_string(r.status), r.objective);
      } else {
        CHECK(r.status == Status::Optimal);
        if (!CHECK_NEAR(r.objective, c.opt, 1e-6 * std::max(1.0, std::abs(c.opt))))
          std::printf("  %s, slack %s: %.10g\n", c.file, slack, r.objective);
      }
    }
  }
}

// T-0116: probing's verdicts did not allow what the presolve's steps had carried into a row's sides. sparsify 9204
// ends with 17.03 c0 + 8.515 c1 = 103751810.80924606, off by 1.04e-6 at its point (presolve's tolerance for the
// row 1.4e-6); both probes of c1 failed and the optimum 58.75 became INFEASIBLE (since v0.5.0, default settings).
// The other four are the same verdict in T-0107's scaled fuzz (seeds 1077001-1077003).
TEST(regression_t0116_probing_verdicts_within_rounding) {
  struct Case {
    const char* file;
    double opt;
  };
  const Logger quiet(0);
  for (const Case& c : {Case{"t0116_pr_sparsify9204.mps", 58.75}, Case{"t0116_pr_sparsify11308.mps", 5.0},
                        Case{"t0116_pr_divisor8234.mps", -7.0}, Case{"t0116_pr_divisor2688.mps", 6.0},
                        Case{"t0116_pr_covering11127.mps", 23.87882489}}) {
    const Model m = read_regression(c.file);
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    Presolver pre;
    if (!CHECK(pre.run(p, PresolveOptions{}, quiet) != PresolveStatus::Infeasible)) std::printf("  %s: presolve\n", c.file);
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    params.time_limit = 60.0;
    params.mem_limit_mb = milp_test::kTestMemLimitMb;
    const SolveResult r = solve(m, params);
    CHECK(r.status == Status::Optimal);
    if (!CHECK_NEAR(r.objective, c.opt, 1e-6 * std::max(1.0, std::abs(c.opt)))) std::printf("  %s: %.10g\n", c.file, r.objective);
  }
}

// T-0135 (MILP_FARKAS_TOL=2, the default since T-0171): models whose optimum holds only within the 1e-6
// feasibility tolerance (no integer point is exactly feasible). The dual simplex closed the LP that holds the point
// on an exact Farkas ray that proves nothing within the tolerance: the root LP (fuzz substitution 1150005 #6210's
// and sparsify 1230102 #1525's reduced models; ord2, a 3-row model of ordinary magnitudes whose row r1 the optimum
// misses by 5e-7) or a strong-branching child (sparsify #10379's). Without presolve, 1 and 2 threads, opportunistic
// and deterministic; MILP_FARKAS_TOL=0: INFEASIBLE (or 1.16903 on #10379), not checked here.
TEST(regression_t0135_points_within_the_tolerance) {
  struct Case {
    const char* file;
    double opt;
  };
  DualSimplex::set_farkas_tol(2);
  for (const Case& c : {Case{"t0135_substitution6210_presolved.mps", -9.5}, Case{"t0135_sparsify1525_presolved.mps", 18.5},
                        Case{"t0135_sparsify10379_presolved.mps", 7.0 / 6.0}, Case{"t0135_ord2.mps", -2.0}}) {
    const Model m = read_regression(c.file);
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        SolverParams params;
        params.verbosity = 0;
        params.threads = threads;
        params.deterministic = det != 0;
        params.presolve = false;
        params.time_limit = 60.0;
        params.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, params);
        CHECK(r.status == Status::Optimal);
        if (!CHECK_NEAR(r.objective, c.opt, 2e-6 * std::max(1.0, std::abs(c.opt)))) {
          std::printf("  %s, %d threads, deterministic %d: %s %.10g\n", c.file, threads, det, to_string(r.status),
                      r.objective);
        }
      }
    }
  }
  DualSimplex::set_farkas_tol(-1);
}

// T-0191: scaled fuzz near_parallel 1410003 #10186, the unscaled model without presolve (the fuzz's unit ran into its
// two-hour limit on it). At node 3 the node LP's dual loop alternates two pivots without end: q3 at its branched
// bound 2^22 leaves 1.1e-4 above it, the logical of a cut row with coefficients of 754356 enters on a pivot flagged
// unstable, the refactorization's values put that logical 0.19 below its bound, it leaves, q3 enters again. With
// MILP_LP_CYCLE_EXIT=0 (as before T-0191) only a time limit ends the solve, and it does; with 1 (the default) the
// loop stops as a numerical failure, the node's recovery solves the LP, and the search ends OPTIMAL in 5 nodes.
// The cycle is the arithmetic of one platform (macOS arm64). On Linux x86-64 (gcc, gcc with FMA, clang) the model
// never cycles and both settings end at the node limit with the optimum found and a valid bound (gap 0 asked for):
// there the test asserts only the answers. lp_cycle_exit_samples (test_lp.cpp) checks the cycle test everywhere.
// The exit-off solve's time limit does not tell a cycle from a slow build (T-0207: under ASan+UBSan on Linux it
// stops at 0.5 s without a cycle, and the exit-on solve ends at the node limit with nothing to fire), so it only
// prints what happened. The exit-on solve decides: where the exit fires, the answer is OPTIMAL; a cycle it missed
// runs into the 60 s time limit, which no accepted answer has.
TEST(regression_t0191_dual_loop_cycle) {
  const Model m = read_regression("t0191_near_parallel10186.mps");
  constexpr double kOpt = -17.89733855, kTol = 1e-8 * 17.9;
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.presolve = false;
  params.mip_rel_gap = 0.0;
  params.mip_abs_gap = 1e-9;
  params.node_limit = 2000;
  params.mem_limit_mb = milp_test::kTestMemLimitMb;
  // The optimum, or the node limit with the optimum as incumbent and a bound that does not cut it off.
  const auto right = [&](const SolveResult& r, bool optimal_only) {
    const bool found = r.has_solution && std::abs(r.objective - kOpt) <= kTol;
    if (r.status == Status::Optimal) return found;
    return !optimal_only && r.status == Status::NodeLimit && found && r.bound <= kOpt + kTol;
  };
  for (int det = 0; det < 2; ++det) {
    params.deterministic = det != 0;
    // The loop as before: where it cycles, the time limit stops the search inside it.
    DualSimplex::set_cycle_exit(0);
    params.time_limit = 0.5;
    const auto t0 = std::chrono::steady_clock::now();
    const SolveResult t = solve(m, params);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // A cycle, or a build too slow to finish in 0.5 s (sanitizers): not told apart here.
    const bool stopped = t.status == Status::TimeLimit;
    if (!CHECK(secs < 5.0)) std::printf("  deterministic %d: the time limit of 0.5 s ended the solve after %.2f s\n", det, secs);
    if (!stopped && !CHECK(right(t, false)))
      std::printf("  deterministic %d, exit off: %s %.10g bound %.10g\n", det, to_string(t.status), t.objective, t.bound);
    // MILP_LP_CYCLE_EXIT (the default unless the environment says otherwise): where the loop cycles it stops (the
    // counter moves), and the search ends OPTIMAL within its node limit; a missed cycle ends at the time limit.
    DualSimplex::set_cycle_exit(-1);
    if (std::getenv("MILP_LP_CYCLE_EXIT") == nullptr) CHECK(DualSimplex::cycle_exit_enabled());
    DualSimplex::set_cycle_exit(1);
    params.time_limit = 60.0;
    const long long exits = DualSimplex::check_counts().cycle_exits;
    const SolveResult r = solve(m, params);
    const bool fired = DualSimplex::check_counts().cycle_exits > exits;
    if (!CHECK(right(r, fired)))
      std::printf("  deterministic %d, exit on (exit %s; exit off %s): %s %.10g bound %.10g\n", det,
                  fired ? "fired" : "not fired", stopped ? "stopped at 0.5 s" : "ended", to_string(r.status),
                  r.objective, r.bound);
    if (det == 1 && !fired)
      std::printf("  the cycle is not reached on this platform (exit off %s): answers checked only\n",
                  stopped ? "stopped at 0.5 s" : "ended");
  }
  DualSimplex::set_cycle_exit(-1);
}

// T-0157 (MILP_CUT_ROWTOL, T-0178): T-0110's search fuzz, zero-half family, seeds 1110001 #9392 and 1110002 #2509,
// #4907, #6858. Equations with data about 1e9 that the integer points meet only within 5e-8 to 2.6e-7, inside the
// row tolerance; a GMI cut derived as if they held exactly removed every such point (violation 7e-8 to 5.4e-7), the
// LP after it was infeasible and the answer INFEASIBLE (or -1, suboptimal) in most arms. With the switch on the
// cuts are relaxed by the rows' tolerances and beta's rounding: the optimum, with and without presolve, 1 and 2
// threads, opportunistic and deterministic.
TEST(regression_t0157_cuts_keep_tolerance_points) {
  struct Case {
    const char* file;
    double opt;
  };
  milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "1");
  for (const Case& c : {Case{"t0157_zerohalf_case9392.mps", -1.00235307051}, Case{"t0157_zerohalf_case2509.mps", -1.00617973609},
                        Case{"t0157_zerohalf_case4907.mps", -1.0}, Case{"t0157_zerohalf_case6858.mps", -1.00200206134}}) {
    const Model m = read_regression(c.file);
    for (int presolve = 0; presolve < 2; ++presolve) {
      for (int threads = 1; threads <= 2; ++threads) {
        for (int det = 0; det < 2; ++det) {
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = det != 0;
          params.presolve = presolve != 0;
          params.time_limit = 60.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const SolveResult r = solve(m, params);
          const bool ok = r.status == Status::Optimal && std::abs(r.objective - c.opt) <= 2e-6 * std::abs(c.opt);
          if (!CHECK(ok)) {
            std::printf("  %s, presolve %d, %d threads, deterministic %d: %s %.10g\n", c.file, presolve, threads, det,
                        to_string(r.status), r.objective);
          }
        }
      }
    }
  }
}

// T-0110's search fuzz, conflict family seed 1110001 #10458 (T-0147): a free f (cost 2e-7) only in
// -2e9 y0 + 5.79e8 y3 + 0.534 f = 20655 over binaries, so the binaries bound f. A primal ratio test found no row to
// block f (y0's entry, 2.7e-10 per unit of f, below the absolute 1e-9), and the ray check took the same entry for
// zero although it is all of the row (2.7e-10 x 2e9 = 0.54): UNBOUNDED at default settings (presolve leaves the
// model as it is) in the releases with the check (v0.14.0 to v0.15.1). The optimum -9.991998487, with and without
// presolve, 1, 2 and the default number of threads, opportunistic and deterministic. The same model with y0 free
// below is unbounded (y0 moves towards its infinite side): UNBOUNDED in deterministic mode, with and without presolve
// (120 of 120 each under load, T-0164). In opportunistic mode the root LP proves the ray before any feasible point
// is known, and the answer is UNBOUNDED when a helper's point (-4.99) arrives before the search ends, INF_OR_UNBD
// otherwise: both are right for an unbounded model, and which one comes depends on the machine's load (about 5% of
// runs under load on the Mac and the nodes, at every MILP_INT_SLACK; T-0170 is the solver's side).
TEST(regression_t0147_ray_entry_holding_its_row) {
  const Model m = read_regression("t0147_conflict10458.mps");
  const double opt = -9.991998487;
  for (int presolve = 0; presolve < 2; ++presolve) {
    for (int threads = 0; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        SolverParams params;
        params.verbosity = 0;
        params.threads = threads;
        params.deterministic = det != 0;
        params.presolve = presolve != 0;
        params.time_limit = 60.0;
        params.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, params);
        if (!CHECK(r.status == Status::Optimal) ||
            !CHECK(std::abs(r.objective - opt) <= params.mip_rel_gap * std::abs(opt))) {
          std::printf("  presolve %d, %d threads, deterministic %d: status %d, %.10g\n", presolve, threads, det,
                      static_cast<int>(r.status), r.objective);
        }
      }
    }
  }
  const Model u = read_regression("t0147_conflict10458_unbounded.mps");
  for (int presolve = 0; presolve < 2; ++presolve) {
    for (int det = 0; det < 2; ++det) {
      SolverParams params;
      params.verbosity = 0;
      params.threads = 1;
      params.deterministic = det != 0;
      params.presolve = presolve != 0;
      params.time_limit = 60.0;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(u, params);
      const bool ok = r.status == Status::Unbounded || (!det && r.status == Status::InfeasibleOrUnbounded);
      if (!CHECK(ok)) {
        std::printf("  unbounded, presolve %d, deterministic %d: status %d\n", presolve, det, static_cast<int>(r.status));
      }
    }
  }
}

// The scaled presolve fuzz, timewindow seed 1430001 #1269 and 1430003 #2208 (T-0146's root U, T-0156, fixed by
// T-0147): after presolve a ray moves t2 at cost 2.4e-8 per unit, and two basic binaries move with it by 8.7e-10 per
// unit (1.19e-5 / 13728), below the ray check's 1e-9: taken for zero against their bounds, UNBOUNDED at default
// settings (also in v0.15.1). Each of those entries is what holds its row (8.7e-10 x 13728 = 1.19e-5, the row's
// other term): the ray is refused. Optima 156.1570837 and 160.0191168, with and without presolve.
TEST(regression_t0147_timewindow_ray_blocked_by_binary) {
  struct Case {
    const char* file;
    double opt;
  };
  for (const Case& c : {Case{"t0147_timewindow1269.mps", 156.1570837}, Case{"t0147_timewindow2208.mps", 160.0191168}}) {
    const Model m = read_regression(c.file);
    for (int presolve = 0; presolve < 2; ++presolve) {
      for (int threads = 0; threads <= 1; ++threads) {
        SolverParams params;
        params.verbosity = 0;
        params.threads = threads;
        params.presolve = presolve != 0;
        params.time_limit = 60.0;
        params.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, params);
        if (!CHECK(r.status == Status::Optimal) ||
            !CHECK(std::abs(r.objective - c.opt) <= params.mip_rel_gap * std::abs(c.opt))) {
          std::printf("  %s, presolve %d, %d threads: status %d, %.10g\n", c.file, presolve, threads,
                      static_cast<int>(r.status), r.objective);
        }
      }
    }
  }
}

// The scaled presolve fuzz, seed 1410003 (T-0141, T-0162): four models on which the presolved search's answer is
// dropped and the model solved again without presolve (refused_point_holds). implint 8360, 10000 and 5104: the
// presolved search refuses a point better than its answer that holds the model with its integers rounded; sparsify
// 10252: it ends with no solution after refusing points. Exact optima (exact enumeration) 22, -23.5, 10 (MAX) and -18.
// With and without presolve, 1 and 2 threads, opportunistic and deterministic, no limit: the re-solve, which now
// starts from the presolved search's point and counts its nodes, still ends at the optimum.
TEST(regression_t0162_resolve_optimum) {
  struct Case {
    const char* file;
    double opt;
  };
  const Case cases[] = {{"t0162_implint8360.mps", 22.0},
                        {"t0162_implint10000.mps", -23.5},
                        {"t0162_implint5104.mps", 10.0},
                        {"t0162_sparsify10252.mps", -18.0}};
  for (const Case& c : cases) {
    const Model m = read_regression(c.file);
    for (int presolve = 0; presolve < 2; ++presolve) {
      for (int threads = 1; threads <= 2; ++threads) {
        for (int det = 0; det < 2; ++det) {
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = det != 0;
          params.presolve = presolve != 0;
          params.time_limit = 60.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const SolveResult r = solve(m, params);
          if (!CHECK(r.status == Status::Optimal) || !CHECK_NEAR(r.objective, c.opt, 1e-6 * std::abs(c.opt))) {
            std::printf("  %s, presolve %d, %d threads, deterministic %d: status %d, %.10g\n", c.file, presolve,
                        threads, det, static_cast<int>(r.status), r.objective);
          }
        }
      }
    }
  }
}

// T-0162: the time limit passing before the re-solve without presolve. implint 5104 (MAX, optimum 10): the presolved
// search ends with the incumbent 8 and refuses the optimum, which holds the model with its integers rounded, so its
// answer is dropped and the model solved again without presolve. MILP_DEBUG_RESOLVE_WAIT makes the solve wait past
// the time limit before that re-solve (the presolved search takes 2 ms). The answer is the presolved search's point,
// 8, with TIME_LIMIT. Before, the re-solve started from the user's start only and the solve ended TIME_LIMIT with no
// solution. 1 and 2 threads, opportunistic and deterministic.
TEST(regression_t0162_resolve_after_time_limit_keeps_point) {
  const double limit = milp_test::kSanitized ? 1.0 : 0.2;
  char wait[32];
  std::snprintf(wait, sizeof wait, "%g", limit + 0.05);
  milp_test::ScopedEnv env("MILP_DEBUG_RESOLVE_WAIT", wait);
  const Model m = read_regression("t0162_implint5104.mps");
  for (int threads = 1; threads <= 2; ++threads) {
    for (int det = 0; det < 2; ++det) {
      SolverParams params;
      params.verbosity = 0;
      params.threads = threads;
      params.deterministic = det != 0;
      params.time_limit = limit;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, params);
      if (!CHECK(r.status == Status::TimeLimit) || !CHECK(r.has_solution) || !CHECK_NEAR(r.objective, 8.0, 1e-6)) {
        std::printf("  %d threads, deterministic %d: status %d, solution %d, %.10g\n", threads, det,
                    static_cast<int>(r.status), r.has_solution ? 1 : 0, r.objective);
      }
    }
  }
}

// T-0162: the node limit shared by the presolved search and the re-solve without presolve. sparsify 10252 (optimum
// -18): with a node limit of 2 or 3 the presolved search stops at it with no solution after refusing points, so its
// answer is dropped. Nothing is left of the limit for the re-solve: NODE_LIMIT, with no more nodes reported than the
// limit. Before, the re-solve had a node limit of its own (the user's limit counted twice), ended OPTIMAL -18, and
// reported its own nodes only. 1 thread (2 threads may stop a node past the limit), opportunistic and deterministic.
TEST(regression_t0162_resolve_shares_node_limit) {
  const Model m = read_regression("t0162_sparsify10252.mps");
  for (long long limit = 2; limit <= 3; ++limit) {
    for (int det = 0; det < 2; ++det) {
      SolverParams params;
      params.verbosity = 0;
      params.threads = 1;
      params.deterministic = det != 0;
      params.node_limit = limit;
      params.time_limit = 60.0;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, params);
      if (!CHECK(r.status == Status::NodeLimit) || !CHECK(r.stats.nodes <= limit)) {
        std::printf("  node limit %lld, deterministic %d: status %d, %.10g, %lld nodes\n", limit, det,
                    static_cast<int>(r.status), r.objective, r.stats.nodes);
      }
    }
  }
}

// T-0162: the re-solve's own answer stands when it has one. The scaled presolve fuzz, tight_row seed 1410002, case
// 683 (MIN): the presolved search's point, postsolved, misses the model by 0.0197; polished, it holds the model within
// 1.2e-7 at -235.0705, worse than the presolved objective, so the model is solved again without presolve from that
// point. The re-solve's final polish trades it for the exact point, -235.0538 (the unscaled model's optimum is
// -235.0548): the answer at the fuzz's settings (gap 0). A first version of the change put the start back as the
// answer because its objective was better: the tolerance's gain, reported as OPTIMAL. 1 and 2 threads,
// opportunistic and deterministic.
TEST(regression_t0162_resolve_keeps_polished_answer) {
  const Model m = read_regression("t0162_tight_row683.mps");
  for (int threads = 1; threads <= 2; ++threads) {
    for (int det = 0; det < 2; ++det) {
      SolverParams params;
      params.verbosity = 0;
      params.threads = threads;
      params.deterministic = det != 0;
      params.mip_rel_gap = 0.0;
      params.mip_abs_gap = 1e-9;
      params.time_limit = 60.0;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, params);
      if (!CHECK(r.status == Status::Optimal) || !CHECK(r.has_solution) || !CHECK(r.objective >= -235.0555) ||
          !CHECK(r.objective <= -235.053)) {
        std::printf("  %d threads, deterministic %d: status %d, solution %d, %.10g\n", threads, det,
                    static_cast<int>(r.status), r.has_solution ? 1 : 0, r.objective);
      }
    }
  }
}
