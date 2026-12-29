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
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "scoped_switch.hpp"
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

// MILP_POLISH_POOL (T-0804, on by default since T-0938): presolve fuzz scaled_tight_row 7360001 #4657, unscaled
// (T-0789), and the same fault on one row and two columns. At gap 0 the search held the exact optimum; an LP point 1e-7
// better and 9e-7 beyond a row replaced it, and the final polish repaired that point at its own integers: OPTIMAL
// 3.930009004 for 3.928860933 (small: 3.020995944 for 3.0200965). With the switch (nothing set, or 1) the earlier
// incumbent is the answer, exact on the rows, with the bound and the nodes of the run without it (output only).
// Deterministic, 1 and 2 threads, with and without presolve.
TEST(regression_final_polish_keeps_exact_incumbent) {
  struct Case {
    const char* file;
    double opt;  // by fractions on the model's doubles (T-0789)
  };
  for (const Case c : {Case{"t0789_tight_row4657.mps", 3.928860932741}, Case{"t0789_small.mps", 3.0200965}}) {
    const Model m = read_regression(c.file);
    for (const bool presolve : {false, true}) {
      for (const int threads : {1, 2}) {
        SolverParams p;
        p.verbosity = 0;
        p.threads = threads;
        p.deterministic = true;
        p.presolve = presolve;
        p.mip_rel_gap = 0.0;
        p.time_limit = 60.0;
        p.mem_limit_mb = milp_test::kTestMemLimitMb;
        auto run = [&](const char* value, long long& taken) {
          const milp_test::ScopedEnv env("MILP_POLISH_POOL", value);
          const PolishPoolCounts c0 = polish_pool_counts();
          const SolveResult r = solve(m, p);
          const PolishPoolCounts c1 = polish_pool_counts();
          taken = c1.answers - c0.answers;
          CHECK_EQ(c1.restarts, c0.restarts);
          CHECK_EQ(c1.kept, c0.kept);
          return r;
        };
        long long none = 0, off = 0, on = 0;
        const SolveResult r_none = run(nullptr, none), r_off = run("0", off), r_on = run("1", on);
        std::printf("  %s, presolve %d, %d threads: off %s %.12g, on %s %.12g (taken %lld)\n", c.file, presolve, threads,
                    to_string(r_off.status), r_off.objective, to_string(r_on.status), r_on.objective, on);
        CHECK_EQ(off, 0);
        CHECK_EQ(none, on);
        CHECK(r_none.status == r_on.status && r_none.objective == r_on.objective && r_none.x == r_on.x);
        CHECK(r_on.status == Status::Optimal);
        CHECK_NEAR(r_on.objective, c.opt, 1e-9);
        CHECK(m.violation(r_on.x).max() <= 1e-9);
        CHECK(r_on.bound <= r_on.objective);
        CHECK(on > 0);  // the case still takes the path
        CHECK_EQ(r_on.stats.nodes, r_off.stats.nodes);
      }
    }
  }
}

// MILP_POLISH_POOL does not undo the polish: at the polished point's own integers that point is the LP's optimum, and an
// earlier incumbent below it only violates more. Presolve fuzz scaled_tight_row 8040001 #1469, unscaled, without
// presolve: one 1.4e-10 beyond a row is 4.8e-6 better by that (-25.7811207 for -25.7811159), within the 1e-9 that a
// point of other integers may have. The answer is the one without the switch, to the bit.
TEST(regression_final_polish_pool_keeps_polished_point) {
  const Model m = read_regression("t0804_same_integers.mps");
  for (const double gap : {0.0, 1e-4}) {
    SolverParams p;
    p.verbosity = 0;
    p.threads = 1;
    p.deterministic = true;
    p.presolve = false;
    p.mip_rel_gap = gap;
    p.time_limit = 60.0;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    auto run = [&](const char* value) {
      const milp_test::ScopedEnv env("MILP_POLISH_POOL", value);
      return solve(m, p);
    };
    const SolveResult off = run("0");
    const PolishPoolCounts c0 = polish_pool_counts();
    const SolveResult on = run(nullptr);  // as shipped
    const PolishPoolCounts c1 = polish_pool_counts();
    std::printf("  gap %g: off %.12g, on %.12g (taken %lld)\n", gap, off.objective, on.objective, c1.answers - c0.answers);
    CHECK(off.status == Status::Optimal && on.status == Status::Optimal);
    CHECK_NEAR(off.objective, -25.7811159, 1e-6);  // the polished point
    CHECK_EQ(c1.answers + c1.restarts, c0.answers + c0.restarts);
    CHECK(on.objective == off.objective && on.x == off.x);
  }
}

// MILP_FINAL_POLISH_WORK (T-0637, off by default): under a work limit the final polish's LP stops at the limit or at
// the switch's share of it past the polish's start. On the model above without presolve the polish takes its point
// (0.0087 worse than the incumbent). Forced to stop (a tiny share, the limits swept over the work the polish takes,
// the end of the run's own work), the answer is the incumbent the search reported before the polish, with the status,
// the bound and the nodes of the run whose polish ended. Never stopped: at the share of 0.01 (3e4 units, the polish
// takes some 100), and without a work limit, where the switch changes nothing.
TEST(regression_final_polish_work_stop_keeps_incumbent) {
  const Model m = read_regression("final_polish_worth1.mps");
  struct Run {
    SolveResult r;
    std::vector<std::vector<double>> points;  // the incumbents reported, the answer last
    long long stopped = 0;
  };
  auto run = [&](const char* share, int threads, double work_limit) {
    milp_test::ScopedEnv env("MILP_FINAL_POLISH_WORK", share);
    SolverParams p;
    p.verbosity = 0;
    p.threads = threads;
    p.deterministic = true;
    p.presolve = false;
    p.time_limit = 60.0;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    p.work_limit = work_limit;
    Run out;
    p.on_incumbent = [&](const std::vector<double>& x, double, double) {
      out.points.push_back(x);
      return false;
    };
    const long long c0 = node_lp_cap_counts().polish;
    out.r = solve(m, p);
    out.stopped = node_lp_cap_counts().polish - c0;
    return out;
  };
  auto same = [](const SolveResult& a, const SolveResult& b) {
    return a.status == b.status && a.objective == b.objective && a.bound == b.bound && a.x == b.x &&
           a.stats.nodes == b.stats.nodes && a.stats.work == b.stats.work;
  };
  for (const int threads : {1, 2}) {
    const Run free_off = run(nullptr, threads, -1.0), free_on = run("1e-12", threads, -1.0);
    CHECK(free_off.r.status == Status::Optimal);
    CHECK(same(free_off.r, free_on.r) && free_on.stopped == 0);
    const long long w0 = free_off.r.stats.work;
    int stopped = 0, stopped_optimal = 0;
    for (long long w = w0 - 200; w <= w0 + 20; w += 10) {
      const Run off = run(nullptr, threads, static_cast<double>(w));
      const Run on = run("1e-12", threads, static_cast<double>(w));
      const Run wide = run("0.01", threads, static_cast<double>(w));
      bool ok = off.stopped == 0 && wide.stopped == 0 && same(off.r, wide.r);
      if (on.stopped == 0) {
        ok = ok && same(off.r, on.r);
      } else {
        ++stopped;
        stopped_optimal += on.r.status == Status::Optimal;
        // The incumbent: what the run without the stop reported before its polished answer.
        ok = ok && on.stopped == 1 && on.r.has_solution && off.points.size() >= 2 &&
             on.r.x == off.points[off.points.size() - 2] && on.r.x != off.r.x &&
             std::abs(on.r.objective - m.objective_value(on.r.x)) <= 1e-9 && on.r.status == off.r.status &&
             on.r.bound == off.r.bound && on.r.stats.nodes == off.r.stats.nodes && on.r.stats.work <= off.r.stats.work;
      }
      if (!CHECK(ok)) {
        std::printf("  %d threads, work limit %lld: off %s %.12g / %.12g, stopped %lld %s %.12g / %.12g, 0.01 stopped "
                    "%lld %.12g\n", threads, w, to_string(off.r.status), off.r.objective, off.r.bound, on.stopped,
                    to_string(on.r.status), on.r.objective, on.r.bound, wide.stopped, wide.r.objective);
      }
    }
    std::printf("  %d threads: work %lld, %d polishes stopped, %d of them OPTIMAL\n", threads, w0, stopped,
                stopped_optimal);
    CHECK(stopped > 0);
    CHECK(stopped_optimal > 0);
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

// T-0561 (MILP_FARKAS_TOL_MODEL; 2 by default since T-0566; T-0560): scaled sparsify 1430006 #3706's presolved model,
// whose root LP holds points only within the model's tolerance. The ray (rows scaled by 8 and 128 inside the solver)
// proves the LP empty within the solve's scaled tolerance: exactly, its shortfall is 1.17e-6 against a budget of
// 1.05e-6, so the re-solve widened by 0.9 of it (and any share) is Infeasible, and the LP was closed (INFEASIBLE; NUMERIC
// 25.75 with MILP_FARKAS_TOL_VERIFY=1). Within the model's tolerance, ptol on every row in its own units, the budget is
// 1.47e-5: the re-solve widened by 0.11 of that is optimal and the search finds -8.99 (the band's optimum -8.99000033).
// With the switch (the default, where the environment does not set it, 1 and 2), whatever MILP_FARKAS_TOL_VERIFY says,
// 1 and 2 threads, both modes; at 0 the switch's re-solves are not counted.
TEST(regression_t0561_farkas_tol_model_sparsify3706) {
  const Model m = read_regression("t0561_sparsify3706_presolved.mps");
  DualSimplex::set_farkas_tol(2);
  for (int on = -1; on <= 2; ++on) {
    if (on < 0 && std::getenv("MILP_FARKAS_TOL_MODEL") != nullptr) continue;  // the default only where not set
    DualSimplex::set_farkas_tol_model(on);
    if (on < 0) CHECK_EQ(DualSimplex::farkas_tol_model_mode(), 2);
    for (int verify = 0; verify < 2; ++verify) {
      DualSimplex::set_farkas_tol_verify(verify);
      for (int threads = 1; threads <= 2; ++threads) {
        for (int det = 0; det < 2; ++det) {
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = det != 0;
          params.presolve = false;
          params.time_limit = 60.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
          const SolveResult r = solve(m, params);
          const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
          if (on == 0) {
            CHECK_EQ(c1.farkas_tol_model, c0.farkas_tol_model);
            continue;
          }
          CHECK(c1.farkas_tol_model_optimal > c0.farkas_tol_model_optimal);
          if (!CHECK(r.status == Status::Optimal) || !CHECK_NEAR(r.objective, -8.99, 2e-6)) {
            std::printf("  switch %d, verify %d, %d threads, deterministic %d: %s %.10g\n", on, verify, threads, det,
                        to_string(r.status), r.objective);
          }
        }
      }
    }
  }
  DualSimplex::set_farkas_tol_verify(-1);
  DualSimplex::set_farkas_tol_model(-1);
  DualSimplex::set_farkas_tol(-1);
}

// T-0564 (MILP_FARKAS_TOL_MODEL=2, the default since T-0566; T-0563): scaled substitution 5610001 #4735's presolved
// model (5 rows, objective 0.5 c1 + 695434, c1 integer in [-1390868, -1390866]). With c1 at -1390868 (objective 0) the
// LP has no exact point (it misses by 9.7e-9) and its ray, on rows scaled by 256 to 2048 inside the solver, has a margin
// of 3.49e-6 against the solve's scaled budget of 1.38e-6: not within, so the LP was closed without a re-solve
// (MILP_FARKAS_TOL_MODEL=1's widening is never reached) and the answer was 0.5. Within the model's tolerance (budget
// 5.6e-4) the ray needs 0.62%: with the switch at 2 (and the default, where the environment does not set it) the verdict
// counts it as within, the re-solve widened by the model's tolerance is optimal and the answer is 0, whatever
// MILP_FARKAS_TOL_VERIFY says, 1 and 2 threads, both modes. At 0 and 1 no verdict is within the model's tolerance only
// (the answer, 0.5, is not checked here).
TEST(regression_t0564_farkas_tol_model_within_substitution4735) {
  const Model m = read_regression("t0564_substitution4735_presolved.mps");
  DualSimplex::set_farkas_tol(2);
  for (int mode = -1; mode <= 2; ++mode) {
    if (mode < 0 && std::getenv("MILP_FARKAS_TOL_MODEL") != nullptr) continue;  // the default only where not set
    DualSimplex::set_farkas_tol_model(mode);
    if (mode < 0) CHECK_EQ(DualSimplex::farkas_tol_model_mode(), 2);
    for (int verify = 0; verify < 2; ++verify) {
      DualSimplex::set_farkas_tol_verify(verify);
      for (int threads = 1; threads <= 2; ++threads) {
        for (int det = 0; det < 2; ++det) {
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = det != 0;
          params.presolve = false;
          params.time_limit = 60.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
          const SolveResult r = solve(m, params);
          const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
          if (mode == 0 || mode == 1) {
            CHECK_EQ(c1.farkas_tol_model_within, c0.farkas_tol_model_within);
            continue;
          }
          CHECK(c1.farkas_tol_model_within > c0.farkas_tol_model_within);
          CHECK(c1.farkas_tol_model_optimal > c0.farkas_tol_model_optimal);
          if (!CHECK(r.status == Status::Optimal) || !CHECK_NEAR(r.objective, 0.0, 1e-6)) {
            std::printf("  switch %d, verify %d, %d threads, deterministic %d: %s %.10g\n", mode, verify, threads, det,
                        to_string(r.status), r.objective);
          }
        }
      }
    }
  }
  DualSimplex::set_farkas_tol_verify(-1);
  DualSimplex::set_farkas_tol_model(-1);
  DualSimplex::set_farkas_tol(-1);
}

// T-0894 (MILP_FARKAS_INF_FLOOR, off; T-0880): adversary copyb 8510011 #1924, #8388 and #9796 without presolve,
// feasible LPs of two near-copy equations whose root ray has A^T y on a column with an infinite side above its rounding
// bound and under the noise floor 1e-13 (1 + sum |a y|); the check charged the column and the LP was called infeasible
// (#1924 and #9796 after a widened re-solve that ended Unbounded). With MILP_FARKAS_INF_FLOOR the ray is refused (the
// count of columns certain by their rounding bound moves) and the answer is right or NumericalError, never Infeasible.
// 1 and 2 threads, both modes. The answer with the switch off is not asserted (platform's arithmetic;
// tests/cli/test_regressions.py pins it on arm64).
TEST(regression_t0894_farkas_inf_floor_copyb) {
  struct Case {
    const char* file;
    double opt, band;  // exact optimum, and with rows and bounds relaxed by 1e-6
  };
  const Case cases[] = {{"t0894_copyb1924.mps", -4.7605728821218744e16, -4.760619481153766e16},
                        {"t0894_copyb8388.mps", 3052896.2255464518, 2147175.5615791674},
                        {"t0894_copyb9796.mps", -652962184253.3639, -17756380335783.027}};
  DualSimplex::set_farkas_inf_floor(1);
  for (const Case& c : cases) {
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
        const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
        const SolveResult r = solve(m, params);
        const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
        const bool right = r.status == Status::NumericalError ||
                           (r.status == Status::Optimal && r.objective >= c.band - 1e-9 * std::abs(c.band) &&
                            r.objective <= c.opt + 1e-6 * std::abs(c.opt));
        const bool counted = c1.inf_floor_certain > c0.inf_floor_certain;
        if (!CHECK(right) || !CHECK(counted)) {
          std::printf("  %s, %d threads, deterministic %d: %s %.17g\n", c.file, threads, det, to_string(r.status),
                      r.objective);
        }
      }
    }
  }
  DualSimplex::set_farkas_inf_floor(-1);
}

// T-0191:scaled fuzz near_parallel 1410003 #10186, the unscaled model without presolve (the fuzz's unit ran into its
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
namespace {
void t0157_cases(const char* rowtol) {
  struct Case {
    const char* file;
    double opt;
  };
  milp_test::ScopedEnv env("MILP_CUT_ROWTOL", rowtol);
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
            std::printf("  MILP_CUT_ROWTOL=%s: %s, presolve %d, %d threads, deterministic %d: %s %.10g\n", rowtol,
                        c.file, presolve, threads, det, to_string(r.status), r.objective);
          }
        }
      }
    }
  }
}
}  // namespace

TEST(regression_t0157_cuts_keep_tolerance_points) { t0157_cases("1"); }

// T-0262: the same under the lazy form (MILP_CUT_ROWTOL=128): the cuts stay tight in the LP, the LP that proves the
// node infeasible only at their tight sides is solved again at b + d_c, and its point is the optimum.
TEST(regression_t0157_cuts_keep_tolerance_points_lazy) { t0157_cases("128"); }

// T-0442: the lazy form is the default. Two models of the presolve fuzz's scaled_divisor family where a cut removed
// the optimum: t0442_divisor11670 (1077003 #11670, T-0400) answered -24 for -25 at 4 threads and deterministic, new in
// v0.17.0; t0442_divisor11713 (3990016 #11713, T-0479) -26 for -27 at 1 thread and deterministic. The answers with the
// switch at 0 are printed only: they hang on the last bits.
TEST(regression_t0442_cut_rowtol_default) {
  const char* v = std::getenv("MILP_CUT_ROWTOL");
  if (!v || !*v) CHECK_EQ(cut_rowtol_env(), 128);  // the default
  struct Case {
    const char* file;
    double opt;
  };
  for (const Case& c : {Case{"t0442_divisor11670.mps", -25.0}, Case{"t0442_divisor11713.mps", -27.0}}) {
    const Model m = read_regression(c.file);
    for (const char* rowtol : {"0", "128"}) {
      milp_test::ScopedEnv env("MILP_CUT_ROWTOL", rowtol);
      for (int threads : {1, 4}) {
        for (bool det : {false, true}) {
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = det;
          params.time_limit = 60.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const SolveResult r = solve(m, params);
          std::printf("  %s, MILP_CUT_ROWTOL=%s, %d threads%s: %s, objective %.10g (optimum %g)\n", c.file, rowtol,
                      threads, det ? ", deterministic" : "", to_string(r.status), r.objective, c.opt);
          if (rowtol[0] == '0') continue;
          CHECK(r.status == Status::Optimal);
          CHECK_NEAR(r.objective, c.opt, 1e-5);
        }
      }
    }
  }
}

// T-0483 (MILP_CARRY_WAIVE, off): the cases above with a small carried tolerance waived on objective bounds. The
// zero-half models keep their optimum; on the divisor models (an integral objective) nothing is waived.
static void carry_waive_cases(const char* value) {
  milp_test::ScopedEnv env("MILP_CARRY_WAIVE", value);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  t0157_cases("128");
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  std::printf("  zero-half: waived at %lld safe bounds and %lld cutoff bounds, charged %lld, largest D %.3g\n",
              c1.waive_bounds - c0.waive_bounds, c1.waive_lagr - c0.waive_lagr, c1.waive_charged - c0.waive_charged,
              c1.waive_max);
  struct Case {
    const char* file;
    double opt;
  };
  milp_test::ScopedEnv lazy("MILP_CUT_ROWTOL", "128");
  for (const Case& c : {Case{"t0442_divisor11670.mps", -25.0}, Case{"t0442_divisor11713.mps", -27.0}}) {
    const Model m = read_regression(c.file);
    for (int threads : {1, 4}) {
      for (bool det : {false, true}) {
        SolverParams params;
        params.verbosity = 0;
        params.threads = threads;
        params.deterministic = det;
        params.time_limit = 60.0;
        params.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, params);
        std::printf("  %s, %d threads%s: %s, objective %.10g (optimum %g)\n", c.file, threads,
                    det ? ", deterministic" : "", to_string(r.status), r.objective, c.opt);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, c.opt, 1e-5);
      }
    }
  }
  const DualSimplex::CheckCounts c2 = DualSimplex::check_counts();
  CHECK_EQ(c2.waive_bounds - c1.waive_bounds, 0);
  CHECK_EQ(c2.waive_lagr - c1.waive_lagr, 0);
  CHECK_EQ(c2.waive_charged - c1.waive_charged, 0);
}

TEST(regression_t0483_carry_waive) { carry_waive_cases("1"); }
TEST(regression_t0483_carry_waive_relative) { carry_waive_cases("2"); }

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
  // MILP_ROOT_UNBD_FEAS (T-0170, on by default since T-0230; read once per process, so =0 only from outside): the
  // root looks for a feasible point before answering, and UNBOUNDED is the only right status in both modes.
  // MILP_TEST_UNBD_REPEAT=n: the unbounded solves n times (the count of T-0170: 360 loaded solves).
  const char* feas_env = std::getenv("MILP_ROOT_UNBD_FEAS");
  const bool strict = feas_env == nullptr || *feas_env == '\0' || std::atof(feas_env) > 0;
  const char* rep_env = std::getenv("MILP_TEST_UNBD_REPEAT");
  const int repeat = rep_env != nullptr ? std::max(1, std::atoi(rep_env)) : 1;
  const Model u = read_regression("t0147_conflict10458_unbounded.mps");
  for (int rep = 0; rep < repeat; ++rep)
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
      const bool ok = r.status == Status::Unbounded || (!det && !strict && r.status == Status::InfeasibleOrUnbounded);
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
// starts from the presolved search's point and counts its nodes, still ends at the optimum. Threshold pivoting (on by
// default since T-0252) keeps the optimum of implint 5104 and sparsify 10252 in the presolved model, so the presolved
// solves also run with MILP_AGG_PIVOT=0, which keeps the re-solve path for all four.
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
    for (int presolve = 0; presolve < 3; ++presolve) {  // 2: presolve with MILP_AGG_PIVOT=0
      milp_test::ScopedEnv pivot("MILP_AGG_PIVOT", presolve == 2 ? "0" : nullptr);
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
// solution. 1 and 2 threads, opportunistic and deterministic. Threshold pivoting (on by default since T-0252) keeps
// the optimum in the presolved model, and MILP_INT_SLACK_ORIG (on by default since T-0253) takes the refused optimum
// (its rounded integers hold the original rows), so either one leaves no re-solve; MILP_SIDE_EXACT (off by default)
// keeps the optimum in the presolved model too: the case runs with the three off.
TEST(regression_t0162_resolve_after_time_limit_keeps_point) {
  const double limit = milp_test::kSanitized ? 1.0 : 0.2;
  char wait[32];
  std::snprintf(wait, sizeof wait, "%g", limit + 0.05);
  milp_test::ScopedEnv env("MILP_DEBUG_RESOLVE_WAIT", wait);
  milp_test::ScopedEnv pivot("MILP_AGG_PIVOT", "0");
  milp_test::ScopedEnv orig("MILP_INT_SLACK_ORIG", "0");
  milp_test::ScopedEnv side("MILP_SIDE_EXACT", "0");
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
// Threshold pivoting (on by default since T-0252) keeps the optimum in the presolved model, so nothing is refused,
// and MILP_INT_SLACK_ORIG (on by default since T-0253) takes the refused points whose rounded integers hold the
// original rows, so the answer is kept; MILP_SIDE_EXACT (off by default) keeps the optimum in the presolved model
// too: the case runs with the three off.
TEST(regression_t0162_resolve_shares_node_limit) {
  milp_test::ScopedEnv pivot("MILP_AGG_PIVOT", "0");
  milp_test::ScopedEnv orig("MILP_INT_SLACK_ORIG", "0");
  milp_test::ScopedEnv side("MILP_SIDE_EXACT", "0");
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

// MILP_NUMERIC_RESOLVE=1 (T-0468): a presolved search that ends NUMERIC is solved again without presolve. The scaled
// presolve fuzz with MILP_REDUNDANT_ABS=1 and MILP_POLISH_RESOLVE=1 (T-0447), seed 4470001: implint case 4229
// (infeasible exactly, 0.99999981 within 1e-6) and tight_row case 10719 (-375.164503717 exactly, -663.9145 within
// 1e-6). The LPs of the fixed-integer leaves of both presolved models fail: NUMERIC, with no point and with the point
// -375.1645061. Without presolve both are OPTIMAL within the tolerance, and so they are here: at a point of the model,
// no worse than the exact optimum and no better than the rows relaxed by 1e-6 allow.
TEST(regression_t0468_numeric_resolves_without_presolve) {
  struct Case {
    const char* file;
    double best, worst;
  };
  const milp_test::ScopedEnv abs("MILP_REDUNDANT_ABS", "1");
  const milp_test::ScopedEnv polish("MILP_POLISH_RESOLVE", "1");
  const milp_test::ScopedEnv on("MILP_NUMERIC_RESOLVE", "1");
  for (const Case& c : {Case{"t0468_implint4229.mps", 0.99999, 1.00001}, Case{"t0468_tight_row10719.mps", -663.92, -375.164}}) {
    const Model m = read_regression(c.file);
    for (int mode = 0; mode < 3; ++mode) {  // 1 thread, 4 threads, 4 threads deterministic
      SolverParams params;
      params.verbosity = 0;
      params.threads = mode == 0 ? 1 : 4;
      params.deterministic = mode == 2;
      params.mip_rel_gap = 0.0;
      params.mip_abs_gap = 1e-9;
      params.time_limit = 60.0;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, params);
      if (!CHECK(r.status == Status::Optimal) || !CHECK(r.has_solution) || !CHECK(r.objective >= c.best) ||
          !CHECK(r.objective <= c.worst) || !CHECK(m.violation(r.x).max() <= 1e-6)) {
        std::printf("  %s, mode %d: status %d, solution %d, %.10g\n", c.file, mode, static_cast<int>(r.status),
                    r.has_solution ? 1 : 0, r.objective);
      }
    }
  }
}

// MILP_NUMERIC_RESOLVE=1 (T-0468): the re-solve shares the user's limits. tight_row 10719 (above), whose presolved
// search ends NUMERIC in milliseconds with the point -375.1645061 (-663.9145 with clang on x86-64): past the time limit
// before the re-solve (MILP_DEBUG_RESOLVE_WAIT) the answer is that point, TIME_LIMIT, with the presolved search's
// bound. And implint 4229 at every node limit up to 12 (the presolved search takes 7, the re-solve 3): never more nodes
// than the limit (one more: a search may finish the node it is in), and never a finished answer other than OPTIMAL.
TEST(regression_t0468_numeric_resolve_shares_limits) {
  const milp_test::ScopedEnv abs("MILP_REDUNDANT_ABS", "1");
  const milp_test::ScopedEnv polish("MILP_POLISH_RESOLVE", "1");
  const milp_test::ScopedEnv on("MILP_NUMERIC_RESOLVE", "1");
  {
    const double limit = milp_test::kSanitized ? 1.0 : 0.2;
    char wait[32];
    std::snprintf(wait, sizeof wait, "%g", limit + 0.05);
    const milp_test::ScopedEnv env("MILP_DEBUG_RESOLVE_WAIT", wait);
    // The presolved search ends NUMERIC with the dual bounds of v0.17.4 only: with MILP_DUALBD_ERR (the default since
    // T-0602) one dual bound keeps its margin and that search finds the optimum -663.9145072 itself.
    const milp_test::ScopedEnv dualbd("MILP_DUALBD_ERR", "0");
    const Model m = read_regression("t0468_tight_row10719.mps");
    for (int det = 0; det < 2; ++det) {
      SolverParams params;
      params.verbosity = 0;
      params.threads = 1 + det;
      params.deterministic = det != 0;
      params.mip_rel_gap = 0.0;
      params.mip_abs_gap = 1e-9;
      params.time_limit = limit;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, params);
      if (!CHECK(r.status == Status::TimeLimit) || !CHECK(r.has_solution) || !CHECK(r.objective >= -663.92) ||
          !CHECK(r.objective <= -375.164) || !CHECK(m.violation(r.x).max() <= 1e-6) || !CHECK(r.bound > -1e4) ||
          !CHECK(r.bound <= r.objective)) {
        std::printf("  deterministic %d: status %d, solution %d, %.10g, bound %.10g\n", det, static_cast<int>(r.status),
                    r.has_solution ? 1 : 0, r.objective, r.bound);
      }
    }
  }
  const Model m = read_regression("t0468_implint4229.mps");
  for (long long limit = 1; limit <= 12; ++limit) {
    SolverParams params;
    params.verbosity = 0;
    params.threads = 1;
    params.mip_rel_gap = 0.0;
    params.mip_abs_gap = 1e-9;
    params.node_limit = limit;
    params.time_limit = 60.0;
    params.mem_limit_mb = milp_test::kTestMemLimitMb;
    const SolveResult r = solve(m, params);
    const bool known = r.status == Status::NodeLimit || r.status == Status::NumericalError || r.status == Status::Optimal;
    if (!CHECK(known) || !CHECK(r.stats.nodes <= limit + 1)) {
      std::printf("  node limit %lld: status %d, %lld nodes\n", limit, static_cast<int>(r.status), r.stats.nodes);
    }
  }
}

// T-0197 / T-0211 (MILP_INT_CLOSE rule 2): t0162_tight_row683 with MILP_IMPLBD_MARGIN=1. The margin keeps the
// tolerance point -235.1752 at the root, and a node whose fresh LP optimum is the incumbent -235.0705033 has a safe
// bound 0.14 lower by its rounding term alone (charge 0); without the switch that node went to the domain split of a
// general integer with cost 6.8e-9 (TIME_LIMIT at 60 s, ~1e6 nodes per 10 s), with it the node closes as pruned:
// OPTIMAL -235.0537583 in 4 nodes. 1 and 2 threads, opportunistic and deterministic.
TEST(regression_t0211_int_close_safe_bound_rounding) {
  const Model m = read_regression("t0162_tight_row683.mps");
  const milp_test::ScopedEnv on("MILP_INT_CLOSE", nullptr);  // the default (on since T-0286)
  set_implbd_margin(1);
  for (int threads = 1; threads <= 2; ++threads) {
    for (int det = 0; det < 2; ++det) {
      SolverParams params;
      params.verbosity = 0;
      params.threads = threads;
      params.deterministic = det != 0;
      params.mip_rel_gap = 0.0;
      params.mip_abs_gap = 1e-9;
      params.time_limit = 10.0;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, params);
      // "Under 1 s" as a node count (a time would not hold under the sanitizers): 3-4 nodes, against ~1e5 a second
      // without the switch.
      if (!CHECK(r.status == Status::Optimal) || !CHECK(r.has_solution) || !CHECK(r.objective >= -235.0555) ||
          !CHECK(r.objective <= -235.053) || !CHECK(r.stats.nodes <= 100)) {
        std::printf("  %d threads, deterministic %d: status %d, solution %d, %.10g, %lld nodes\n", threads, det,
                    static_cast<int>(r.status), r.has_solution ? 1 : 0, r.objective, r.stats.nodes);
      }
    }
  }
  set_implbd_margin(-1);
}

// T-0197 / T-0211 (MILP_INT_CLOSE rule 1): scaled tight_row seed 1970001 case 506 (the scaled model). An offset of
// -9.3e13 cancels c^T x down to 5979.6; the node LP's point is integral and exactly feasible, yet its objective by
// the model (5979.640625) is one ulp of c^T x above the LP's (5979.625), more than 1e-6 of the displayed value, so
// it was not "attained" and the search bisected a general integer of cost 7.9e-9 (NODE_LIMIT at the fuzz's 20000
// nodes, with and without presolve). With the switch the difference is within the two sums' rounding: OPTIMAL at the
// root. 1 and 2 threads, opportunistic and deterministic, without and with presolve.
TEST(regression_t0211_int_close_objective_rounding) {
  const Model m = read_regression("t0211_tight_row506.mps");
  const milp_test::ScopedEnv on("MILP_INT_CLOSE", nullptr);  // the default (on since T-0286)
  for (int presolve = 0; presolve < 2; ++presolve) {
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        SolverParams params;
        params.verbosity = 0;
        params.threads = threads;
        params.deterministic = det != 0;
        params.presolve = presolve != 0;
        params.mip_rel_gap = 0.0;
        params.mip_abs_gap = 1e-9;
        params.node_limit = 20000;
        params.time_limit = 10.0;
        params.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, params);
        if (!CHECK(r.status == Status::Optimal) || !CHECK(r.has_solution) || !CHECK(r.objective >= 5979.62) ||
            !CHECK(r.objective <= 5979.65)) {
          std::printf("  presolve %d, %d threads, deterministic %d: status %d, solution %d, %.10g, %lld nodes\n",
                      presolve, threads, det, static_cast<int>(r.status), r.has_solution ? 1 : 0, r.objective,
                      r.stats.nodes);
        }
      }
    }
  }
}

// T-0211 (MILP_INT_CLOSE rule 2 refused): scaled tight_row seed 2110005 case 100 (the scaled model; row scaled, link
// rows). The root's LP objective is -0.6245678, its integral point verified at -0.6262357 (1.7e-3 lower: a point of
// the root's region below what the LP calls its optimum), the duals' Lagrangian 422 with a rounding term of 1.7e5; a
// child's LP reaches -0.6267652. Rule (2) without its two-sided check closed the root (answer -0.6262357, where the
// switch off gives -0.6264030 in 5 nodes); with it the root branches as without the switch, and a child closes on
// rule (2) (3 nodes). The switch must leave the answer as it is off: deterministic, 1 and 2 threads, no presolve
// (as the fuzz's no-presolve arm), both arms on the same machine.
TEST(regression_t0211_int_close_point_below_lp) {
  const Model m = read_regression("t0211_tight_row2110005_100.mps");
  for (int threads = 1; threads <= 2; ++threads) {
    SolveResult r[2];
    for (int on = 0; on < 2; ++on) {
      const milp_test::ScopedEnv env("MILP_INT_CLOSE", on ? nullptr : "0");  // on: the default since T-0286
      SolverParams params;
      params.verbosity = 0;
      params.threads = threads;
      params.deterministic = true;
      params.presolve = false;
      params.node_limit = 20000;
      params.time_limit = 10.0;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      r[on] = solve(m, params);
    }
    if (!CHECK(r[0].status == Status::Optimal) || !CHECK(r[1].status == Status::Optimal) ||
        !CHECK(r[0].has_solution && r[1].has_solution) ||
        !CHECK(std::abs(r[1].objective - r[0].objective) <= 1e-9 * std::max(1.0, std::abs(r[0].objective)))) {
      std::printf("  %d threads: off status %d %.10g (%lld nodes), on status %d %.10g (%lld nodes)\n", threads,
                  static_cast<int>(r[0].status), r[0].objective, r[0].stats.nodes, static_cast<int>(r[1].status),
                  r[1].objective, r[1].stats.nodes);
    }
  }
}

// T-0295 (MILP_REDUCED_TOL, on by default since T-0304): search fuzz conflict 1580003 MILP_LMIP=0 #1650. At node 24 every
// integer is fixed and the fixed-integer LP fails numerically (the fixed columns' 4e7 entries set the def row's scale,
// f's 2.2e-4 falls under the pivot floor), so solve_fixed_reduced moves the integers' activity into the row sides:
// kn0 keeps only f's -1.9e-15, and over f's box its activity passes the side by about 5.6e-10. The LP scales that row
// by about 1/e and proved the miss infeasible exactly; the node holding the optimum closed: OPTIMAL -13 against -16.
// The switch judges such a row by its continuous part's range at the model's tolerance (here: left out of the LP).
// The search fuzz's settings (no presolve, 20000 nodes), 1 and 2 threads, opportunistic and deterministic: OPTIMAL
// only at -16, no bound above it, never INFEASIBLE. The wrong answer needs MILP_LMIP=0 (read once per process: local
// MIP finds -16 at the root otherwise), so with the default environment this checks only that the switch does no
// harm; with MILP_LMIP=0 the switch off gives -13 in both deterministic runs and in most opportunistic ones (4 of 4
// in a run of this test on macOS arm64).
TEST(regression_t0295_reduced_lp_tiny_row) {
  const Model m = read_regression("t0295_conflict1650.mps");
  constexpr double kOpt = -16.0, kTol = 1e-6 * 16.0;
  milp_test::ScopedEnv env("MILP_REDUCED_TOL", "1");
  for (int threads = 1; threads <= 2; ++threads) {
    for (int det = 0; det < 2; ++det) {
      SolverParams params;
      params.verbosity = 0;
      params.threads = threads;
      params.deterministic = det != 0;
      params.presolve = false;
      params.node_limit = 20000;
      params.time_limit = 60.0;
      params.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, params);
      const bool ok = r.status != Status::Infeasible && (r.status != Status::Optimal || r.objective <= kOpt + kTol) &&
                      r.bound <= kOpt + kTol;
      if (!CHECK(ok)) {
        std::printf("  %d threads, deterministic %d: %s %.10g, bound %.10g\n", threads, det, to_string(r.status),
                    r.objective, r.bound);
      }
    }
  }
}

// T-0366 (MILP_REDUCED_POINT, on by default since T-0382; with MILP_REDUCED_TOL=1, also the default): scaled presolve fuzz sparsify 3370003 #11559
// (maximize; optimum 36.75), and the model presolve makes of it (2 rows x 5 columns, minimize; optimum -36.75). The
// node holding the optimum fixes every integer (c2 = 71070420, c3 = 1, c4 = 67601); its LP fails, and
// solve_fixed_reduced keeps r1 as -0.0041 c1 = rhs', whose exact c1 lies 1.06e-5 above c1's upper bound (4.3e-8 in
// r1's units). The LP holds the scaled row about 250x tighter and proves it infeasible: with both switches off the
// node closed (OPTIMAL 32, -32 on the presolved model); MILP_REDUCED_TOL=1 alone gives no verdict there (NUMERIC 32,
// bound 36.75). With MILP_REDUCED_POINT=1 the singleton rows become bounds, c1 is taken at its upper bound, and the
// point passes the model check: OPTIMAL at the optimum. The fuzz's comparison settings (gap 0, abs gap 1e-9), 1 and
// 2 threads, opportunistic and deterministic, on default settings (no switch set).
TEST(regression_t0366_reduced_lp_singleton_row_point) {
  struct Case {
    const char* file;
    bool presolve;
    double opt;
  };
  const Case cases[] = {{"t0366_sparsify3370003_11559.mps", true, 36.75},
                        {"t0366_sparsify11559_presolved.mps", false, -36.75}};
  for (const Case& c : cases) {
    const Model m = read_regression(c.file);
    for (int threads = 1; threads <= 2; ++threads) {
      for (int det = 0; det < 2; ++det) {
        SolverParams params;
        params.verbosity = 0;
        params.threads = threads;
        params.deterministic = det != 0;
        params.presolve = c.presolve;
        params.mip_rel_gap = 0.0;
        params.mip_abs_gap = 1e-9;
        params.node_limit = 20000;
        params.time_limit = 30.0;
        params.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, params);
        if (!CHECK(r.status == Status::Optimal) || !CHECK(r.has_solution) ||
            !CHECK_NEAR(r.objective, c.opt, 1e-6 * std::abs(c.opt))) {
          std::printf("  %s, %d threads, deterministic %d: %s %.10g, bound %.10g\n", c.file, threads, det,
                      to_string(r.status), r.objective, r.bound);
        }
      }
    }
  }
}

// T-0159 (MILP_SPARSIFY_TOL, on by default since T-0427): sparsify's r += lambda e moved a point's violation of r by lambda times its
// violation of e, and the reduced problem checks the new row at the same 1e-6. The scaled near_integral fuzz's optima
// hold e0 only within the tolerance (no presolve and the unscaled model give them): seed 2160001 #8318 misses e0 by
// 1.4e-7, lambda 6.77 and the rounding of the new coefficients (5.9e6 times 2502) made the reduced r1 miss by
// 1.66e-6, and the search ended one unit above the optimum (-138.5964772); #9356 lambda -42.76, the same
// (-6656.325881); #3883 lambda 797.95 times 2.7e-7, INFEASIBLE. Default settings since sparsify (v0.6.0). T-0141's
// 1077001 #8582 and #9163 the same with MILP_INT_SLACK=1 (-26.08971148, -225.7077619); the default MILP_INT_SLACK=3
// takes their optima on the rows' rounding allowance. 1077001 #4471 (lambda 5.51: 4.4e-8 became 1.49e-6) ended one
// unit above its optimum at 1 thread (-154.93231) and #6376 (11.36: 4.2e-7 became 5.6e-6) in deterministic mode
// (-48.78518707), at default settings in v0.17.0 (T-0425). With the switch, which divides a row combined by
// |lambda| > 1 by a power of two 2^k >= 1 + |lambda|, all seven keep their optima: the default settings.
// MILP_INT_SLACK 1 and 3, 1 and 2 threads, opportunistic and deterministic.
TEST(regression_t0159_sparsify_keeps_points_within_tolerance) {
  struct Case {
    const char* file;
    double opt;
  };
  const Case cases[] = {{"t0159_near_integral8318.mps", -139.596477232},
                        {"t0159_near_integral9356.mps", -6657.3258809},
                        {"t0159_near_integral3883.mps", -38.6649510054},
                        {"t0159_near_integral8582.mps", -27.08971148},
                        {"t0159_near_integral9163.mps", -226.7077619},
                        {"t0425_near_integral4471.mps", -155.932310042},
                        {"t0425_near_integral6376.mps", -49.7851870739}};
  milp_test::ScopedEnv tol("MILP_SPARSIFY_TOL", nullptr);
  for (const char* slack : {"1", "3"}) {
    milp_test::ScopedEnv env("MILP_INT_SLACK", slack);
    for (const Case& c : cases) {
      const Model m = read_regression(c.file);
      for (int threads = 1; threads <= 2; ++threads) {
        for (int det = 0; det < 2; ++det) {
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = det != 0;
          params.time_limit = 60.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const SolveResult r = solve(m, params);
          if (!CHECK(r.status == Status::Optimal) ||
              !CHECK_NEAR(r.objective, c.opt, 1e-6 * std::max(1.0, std::abs(c.opt)))) {
            std::printf("  %s: slack %s, %d threads, deterministic %d: %s %.10g\n", c.file, slack, threads, det,
                        to_string(r.status), r.objective);
          }
        }
      }
    }
  }
}

// MILP_ROOT_UNSOLVED=1 (T-0149; the default since T-0305, both arms set here): a root LP that fails numerically
// after recovery is branched without, like any other node's. Nine models of the search fuzz's conflict family (seeds
// 1110001-1110003; a binary with a coefficient of 2e9 and a free continuous column beside it in one row): presolve
// bounds that column from the row, the LP cannot pivot on its entry (under the ratio tests' 1e-9 floor once the row
// is scaled by the 2e9, or under the LU's pivot tolerance), and the root LP ends with an infeasibility proof that the Farkas check refuses. Off, the root was
// dropped and the result NUMERIC with the planted objective (all nine at default settings on c31ca7b). On: OPTIMAL at
// the planted optimum, with and without presolve, 1 and 2 threads, opportunistic and deterministic. Off is printed
// only (another fix may solve the root LP).
TEST(regression_t0149_root_lp_failure_branches) {
  struct Case {
    const char* file;
    double optimum;
  };
  const Case cases[] = {{"t0149_conflict1110001_5102.mps", -8.304595498},
                        {"t0149_conflict1110001_7423.mps", -15.00002013},
                        {"t0149_conflict1110001_8684.mps", -17.0},
                        {"t0149_conflict1110001_8904.mps", -22.47132988},
                        {"t0149_conflict1110002_11342.mps", -14.14034618},
                        {"t0149_conflict1110002_147.mps", -8.009330958},
                        {"t0149_conflict1110003_11134.mps", -9.926565085},
                        {"t0149_conflict1110003_6297.mps", -8.0},
                        {"t0149_conflict1110003_9530.mps", -20.0}};
  for (int on = 0; on < 2; ++on) {
    milp_test::ScopedEnv env("MILP_ROOT_UNSOLVED", on ? "1" : "0");
    int numeric = 0, runs = 0;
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
            ++runs;
            numeric += r.status == Status::NumericalError;
            if (on == 0) continue;
            if (!CHECK(r.status == Status::Optimal) ||
                !CHECK_NEAR(r.objective, c.optimum, 1e-6 * std::max(1.0, std::abs(c.optimum)))) {
              std::printf("  %s: presolve %d, %d threads, deterministic %d: status %d, %.10g (optimum %.10g)\n", c.file,
                          presolve, threads, det, static_cast<int>(r.status), r.objective, c.optimum);
            }
          }
        }
      }
    }
    std::printf("  MILP_ROOT_UNSOLVED=%d: %d of %d solves NUMERIC\n", on, numeric, runs);
  }
}

// MILP_OBJINT_MARGIN=1 (T-0331; the default since T-0337, checked here unset, with T-0329's and T-0333's switches
// at their defaults too): the integral-objective rule's margin grows with |c^T x|. gap_small_1 (optimum 1387)
// plus an integer column with cost 1 fixed at K and the constant -K, without presolve (which removes the column):
// c^T x is about K while the objective is 1387. Off, inc - 1 + 1e-6 rounds to inc - 1 from K ~ 3e10 on, and at
// K = 1e12 the node whose bound was exactly the optimum was pruned against the incumbent 1388: OPTIMAL 1388, Bound
// 1388, at the default gap and at gap 0 (T-0330, on the Mac; another platform's LP rounding may hide it). On: 1387
// and a bound at or below it for K from 1e9 to 1e13 (beyond 5e12 the continuous rule). Off is printed only.
TEST(regression_t0331_integral_rule_large_objective) {
  const Model base = read_mps(std::string(MILP_SOURCE_DIR) + "/benchmarks/instances/gap_small_1.mps");
  const double optimum = 1387.0;
  for (int on = 0; on < 2; ++on) {
    milp_test::ScopedEnv env("MILP_OBJINT_MARGIN", on ? nullptr : "0");  // on: the default since T-0337
    for (const double k : {1e9, 1e10, 1e11, 1e12, 1e13}) {
      Model m = base;
      m.col_names.push_back("__shift");
      m.obj.push_back(1.0);
      m.col_lb.push_back(k);
      m.col_ub.push_back(k);
      m.col_type.push_back(VarType::Integer);
      m.A.append(nullptr, nullptr, 0);
      m.obj_offset -= k;
      for (int gap0 = 0; gap0 < 2; ++gap0) {
        for (int threads = 1; threads <= 2; ++threads) {
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = threads == 1;
          params.presolve = false;
          if (gap0) params.mip_rel_gap = 0.0, params.mip_abs_gap = 1e-9;
          params.time_limit = 60.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const SolveResult r = solve(m, params);
          // 0.01: the objective and the bound pass through the constant K (ulp 2e-3 at 1e13).
          const bool right = r.status == Status::Optimal && std::abs(r.objective - optimum) <= 0.01 &&
                             r.bound <= optimum + 0.01;
          if (on == 0) {
            if (!right) std::printf("  off, K %g, gap0 %d, %d threads: status %d, %.10g, bound %.10g\n", k, gap0,
                                    threads, static_cast<int>(r.status), r.objective, r.bound);
            continue;
          }
          if (!CHECK(right)) {
            std::printf("  K %g, gap0 %d, %d threads: status %d, %.10g, bound %.10g (optimum %g)\n", k, gap0, threads,
                        static_cast<int>(r.status), r.objective, r.bound, optimum);
          }
        }
      }
    }
  }
}

// T-0329 (MILP_REPAIR_MARGIN=1; the default since T-0337, checked here unset, with the other two switches of T-0337
// at their defaults too): verified_point took x_in, whose integers sit off their values by up to the
// integrality tolerance, when a repair LP's point with the integers rounded came within 1e-6 of x_in's objective
// relative to c^T x, which leaves out the objective's constant. The scaled fuzz's implint_round models have columns
// near 1e9 cancelled by a constant of 4.6e9 to 6.7e10: margins of 4.6e3 to 6.7e4, and points 0.555 (#5706), 0.192
// (#6392) and 26.0 (#4046, 1.07e-7 of its objective) better than any point with their integers rounded were taken
// (OPTIMAL 6.440202855, 1.811222601, -241889741.8, by every mode at gap 0, also at the default gap but #4046). The
// switch bounds the margin by the objective's rounding error, 1e-6 of the objective with its constant and what
// OPTIMAL claims (gap 0: 1e-9). Each model's answer at gap 0 lies between its exact optimum with the rows relaxed by
// 1e-6 (lo) and with none (hi), within the objective's rounding (1e-4) and the pruning margin (1e-9 relative); at the
// default gap not below lo by more than 1e-6 of it (#4046 takes its point there: 26.0 is within both). Presolve on
// and off, 1 and 2 threads, opportunistic and deterministic; the switch off is printed, not checked.
TEST(regression_t0329_repair_margin_objective_constant) {
  struct Case {
    const char* file;
    double lo, hi;  // the exact optima at TOL 1e-6 and 0 (private/analysis/t0141/losses/exact.tsv)
  };
  const Case cases[] = {{"t0329_implint_round5706.mps", 6.99488768003, 6.99489828179},
                        {"t0329_implint_round6392.mps", 2.00314148937, 2.00314300972},
                        {"t0329_implint_round4046.mps", -241889715.802, -241889715.802}};
  for (int on = 0; on < 2; ++on) {
    milp_test::ScopedEnv env("MILP_REPAIR_MARGIN", on ? nullptr : "0");  // on: the default since T-0337
    for (const Case& c : cases) {
      const Model m = read_regression(c.file);
      for (int gap0 = 0; gap0 < 2; ++gap0) {
        for (int presolve = 0; presolve < 2; ++presolve) {
          for (int threads = 1; threads <= 2; ++threads) {
            for (int det = 0; det < 2; ++det) {
              SolverParams params;
              params.verbosity = 0;
              params.threads = threads;
              params.deterministic = det != 0;
              params.presolve = presolve != 0;
              if (gap0) params.mip_rel_gap = 0.0, params.mip_abs_gap = 1e-9;
              params.node_limit = 20000;
              params.time_limit = 60.0;
              params.mem_limit_mb = milp_test::kTestMemLimitMb;
              const SolveResult r = solve(m, params);
              const double below = gap0 ? 1e-4 + 1e-9 * std::abs(c.lo) : 1e-6 * std::max(1.0, std::abs(c.lo));
              const double above = gap0 ? 1e-4 + 1e-9 * std::abs(c.hi) : params.mip_rel_gap * std::abs(c.hi) + 1e-4;
              const bool ok = r.status == Status::NumericalError ||
                              (r.status == Status::Optimal && r.objective >= c.lo - below && r.objective <= c.hi + above);
              if (on == 0) {
                if (gap0 && presolve == 0 && threads == 1 && det == 1) {
                  std::printf("  MILP_REPAIR_MARGIN=0 %s gap 0: %s %.10g (exact %.10g)\n", c.file,
                              to_string(r.status), r.objective, c.lo);
                }
                continue;
              }
              if (!CHECK(ok)) {
                std::printf("  %s: gap 0 %d, presolve %d, %d threads, deterministic %d: %s %.10g (exact %.10g to %.10g)\n",
                            c.file, gap0, presolve, threads, det, to_string(r.status), r.objective, c.lo, c.hi);
              }
            }
          }
        }
      }
    }
  }
}

// T-0821 (MILP_INT_SLACK_MARGIN, on by default since T-0938): verified_point stored an LP point with its integers off
// their values wherever the rounded point holds within the rows' rounding error, whatever the offsets bought. Scaled
// near_parallel 7500002 #7534 (T-0796): y6 = 87 + 9.5e-7 at the cost -2.847, OPTIMAL -0.4752458961 with and without
// presolve; the exact optimum (rationals; also with the rows relaxed by 1e-6) is -0.475243181253. With the switch the
// rounded point is stored and the node split. Gap 0 and the default gap, presolve on and off, 1 and 2 threads,
// opportunistic and deterministic: OPTIMAL, no better than the optimum by more than the switch's margin (1e-6; the
// fault is 2.7e-6), no worse than it by more than the gap, with nothing set. The switch off (0) is printed, not checked.
TEST(regression_t0821_integer_offsets_objective) {
  const Model m = read_regression("t0821_near_parallel7534.mps");
  const double optimum = -0.475243181253;
  for (int on = 0; on < 2; ++on) {
    milp_test::ScopedEnv env("MILP_INT_SLACK_MARGIN", on ? nullptr : "0");
    for (int gap0 = 0; gap0 < 2; ++gap0) {
      for (int presolve = 0; presolve < 2; ++presolve) {
        for (int threads = 1; threads <= 2; ++threads) {
          for (int det = 0; det < 2; ++det) {
            if (!on && (threads > 1 || !det)) continue;
            SolverParams params;
            params.verbosity = 0;
            params.threads = threads;
            params.deterministic = det != 0;
            params.presolve = presolve != 0;
            if (gap0) params.mip_rel_gap = 0.0, params.mip_abs_gap = 1e-9;
            params.node_limit = 20000;
            params.time_limit = 60.0;
            params.mem_limit_mb = milp_test::kTestMemLimitMb;
            const SolveResult r = solve(m, params);
            if (!on) {
              std::printf("  switch off, gap 0 %d, presolve %d: %s %.10g (optimum %.10g)\n", gap0, presolve,
                          to_string(r.status), r.objective, optimum);
              continue;
            }
            const double above = gap0 ? 1e-6 : std::max(params.mip_abs_gap, params.mip_rel_gap) + 1e-6;
            const bool ok = r.status == Status::Optimal && r.objective >= optimum - 1e-6 && r.objective <= optimum + above;
            if (!CHECK(ok)) {
              std::printf("  gap 0 %d, presolve %d, %d threads, deterministic %d: %s %.12g (optimum %.12g)\n", gap0,
                          presolve, threads, det, to_string(r.status), r.objective, optimum);
            }
          }
        }
      }
    }
  }
}

// T-0333 (MILP_OBJ_MARGIN=1; the default since T-0337, checked here unset, with the other two switches of T-0337 at
// their defaults too): integral_point_closes took a node's verified point (its integers rounded, the rest
// re-solved) as the node's answer when it was worse than the node's LP by up to 1e-6 max(1, |objective + constant|):
// 1e6 at a constant of 1e12, beyond what OPTIMAL claims at --gap 1e-9 (1e3; T-0330, flavour B). Here min z - x + 1e12,
// x <= 1e12 z, z binary, x <= 1e5: the root LP's z = 1e-7 is integral within the tolerance, its point with z = 0 is
// 1e5 worse, and the tree closed there: OPTIMAL 1e12 against the optimum 999999900001 (no presolve, LMIP off, which
// otherwise finds z = 1 first). The switch bounds that margin by the claim and the objective's rounding, with the
// scale of c^T x without the constant. Presolve on and off, 1 and 2 threads, opportunistic and deterministic, --gap
// 1e-9 and the default gap; the answer within the claim; the switch off is printed, not checked.
TEST(regression_t0333_objective_margin_constant) {
  const Model m = read_regression("t0333_bigm_offset1e12.mps");
  const double optimum = 999999900001.0;
  const milp_test::ScopedSwitch lmip(OnceSwitch::Lmip, 0.0);
  for (int on = 0; on < 2; ++on) {
    milp_test::ScopedEnv env("MILP_OBJ_MARGIN", on ? nullptr : "0");  // on: the default since T-0337
    for (int tight = 0; tight < 2; ++tight) {
      for (int presolve = 0; presolve < 2; ++presolve) {
        for (int threads = 1; threads <= 2; ++threads) {
          for (int det = 0; det < 2; ++det) {
            SolverParams params;
            params.verbosity = 0;
            params.threads = threads;
            params.deterministic = det != 0;
            params.presolve = presolve != 0;
            if (tight) params.mip_rel_gap = 1e-9;
            params.node_limit = 20000;
            params.time_limit = 60.0;
            params.mem_limit_mb = milp_test::kTestMemLimitMb;
            const SolveResult r = solve(m, params);
            // The claim, and the objective's rounding at 1e12 (ulp 1.2e-4).
            const double claim = params.mip_rel_gap * optimum + 1e-3;
            const bool ok = r.status == Status::Optimal && std::abs(r.objective - optimum) <= claim;
            if (on == 0) {
              if (tight && presolve == 0 && threads == 1 && det == 1) {
                std::printf("  MILP_OBJ_MARGIN=0 gap 1e-9, no presolve: %s %.12g (optimum %.12g)\n", to_string(r.status),
                            r.objective, optimum);
              }
              continue;
            }
            if (!CHECK(ok)) {
              std::printf("  gap 1e-9 %d, presolve %d, %d threads, deterministic %d: %s %.12g (optimum %.12g)\n", tight,
                          presolve, threads, det, to_string(r.status), r.objective, optimum);
            }
          }
        }
      }
    }
  }
}

// T-0386 (MILP_INT_ROW_SIDE, branch_and_bound.hpp): which sides round_integral_row_sides sets to an integer. Rows of
// integer columns with integral coefficients whose side lies within 1e-6 of an integer, on either side of it, and
// only those: not a row with a continuous column or a fractional coefficient, not a side 0.5 off an integer or
// already integral.
TEST(regression_t0386_integral_row_sides_rule) {
  const Model m = read_lp_string(
      "Minimize\n obj: x1 + x2 + x3 + y\nSubject To\n"
      " e0: x1 + 2 x2 + 3 x3 = 6.0000001192092896\n"  // both sides (2^-23 above 6)
      " u1: x1 + x2 <= 1.9999995\n"                   // the upper side, below 2
      " l2: x1 + x2 >= 0.0000004\n"                   // the lower side, above 0
      " r3: -1 <= x1 - x2 <= 2.0000002\n"             // the upper side (above 2); the lower is integral
      " c4: x1 + x2 + y <= 1.9999995\n"               // a continuous column: not integral
      " f5: x1 + 0.5 x2 <= 1.9999995\n"               // a fractional coefficient
      " h6: x1 + x2 <= 1.5\n"                         // 0.5 off: the exact reading admits the same points
      " t7: x1 + x2 <= 1.999998\n"                    // 2e-6 off: beyond the tolerance
      "Bounds\n 0 <= x1 <= 3\n 0 <= x2 <= 3\n 0 <= x3 <= 3\n 0 <= y <= 1\nGeneral\n x1 x2 x3\nEnd\n");
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  REQUIRE(p.num_rows() == 8);
  CHECK(round_integral_row_sides(p, kIntRowSideTol, nullptr) == 5);
  MipProblem q;
  REQUIRE(round_integral_row_sides(p, kIntRowSideTol, &q) == 5);
  const double lb[] = {6, -kInf, 0, -1, -kInf, -kInf, -kInf, -kInf};
  const double ub[] = {6, 2, kInf, 2, 1.9999995, 1.9999995, 1.5, 1.999998};
  for (Index i = 0; i < 8; ++i) {
    if (!CHECK(q.row_lb[i] == lb[i] && q.row_ub[i] == ub[i])) {
      std::printf("  row %d: [%.17g, %.17g], expected [%.17g, %.17g]\n", i, q.row_lb[i], q.row_ub[i], lb[i], ub[i]);
    }
  }
  CHECK(q.A.nnz() == p.A.nnz() && q.cost == p.cost && q.col_lb == p.col_lb && q.col_ub == p.col_ub);
  // Nothing to move: the copy is not written.
  MipProblem none;
  CHECK(round_integral_row_sides(q, kIntRowSideTol, &none) == 0 && none.num_rows() == 0);
}

// T-0386 (MILP_INT_ROW_SIDE, branch_and_bound.hpp): scaled fuzz divisor 3000001 #9566 (t0300-fzA). Presolve keeps
// the optimum (0 in the unscaled reference; 3.18e-7 here, the objective's offset at 1.3e9) within its tolerance but
// leaves the integral equation c2 + 2 c3 + 3 c4 + 4 c5 + 5 c6 + 6 c7 = 6.0000001192092896 (integer columns, 2^-23
// above 6: one ulp of the side 666666667 before the integer shift). Read exactly it has no integer point; the
// knapsack cover separator complemented its lower side to the capacity 14.99999988 instead of 15 and cut off the
// optimum (activity 6): OPTIMAL 2.000000318 at 1 and 2 threads, opportunistic and deterministic (v0.16.1 too; right
// at 4 threads by another path). The presolved model (t0386_divisor9566_presolved.mps, written by
// MILP_PRESOLVE_DUMP) gives the same without presolve: the search's reading is at fault by itself. With the switch
// the search reads that equation at 6 and both models give the optimum. The fuzz's comparison settings (gap 0, abs
// gap 1e-9), 1 and 2 threads, opportunistic and deterministic. The switch off at 1 thread documents the case (another
// fix elsewhere may drop that check): the wrong answer is the arithmetic of one platform (macOS arm64, where the fuzz
// found it and the gate runs), and is pinned there. On Linux x86-64 (gcc, gcc with FMA, clang) two of the four off
// solves give the optimum (0) by another path: there an off solve passes with either answer and says which.
TEST(regression_t0386_integral_row_side_cover) {
#if defined(__APPLE__) && defined(__aarch64__)
  constexpr bool off_pinned = true;
#else
  constexpr bool off_pinned = false;
#endif
  // MILP_CUT_ROWTOL=128 (the default since T-0442) cures the case too: held off, to read MILP_INT_ROW_SIDE alone.
  const milp_test::ScopedEnv exact_cuts("MILP_CUT_ROWTOL", "0");
  // So does MILP_SIDE_RECORD=3 (the default since T-0487; arm64 only): held off for the same reason.
  const milp_test::ScopedEnv fused_sides("MILP_SIDE_RECORD", "0");
  // And so does MILP_BLOCK_SPLIT=1 (the default since T-1289), by another path to the optimum.
  const milp_test::ScopedEnv whole("MILP_BLOCK_SPLIT", "0");
  struct Case {
    const char* file;
    bool presolve;
  };
  const Case cases[] = {{"t0386_divisor9566.mps", true}, {"t0386_divisor9566_presolved.mps", false}};
  const double off_obj = 2.000000318;
  for (const Case& c : cases) {
    const Model m = read_regression(c.file);
    for (int on = 0; on < 2; ++on) {
      const milp_test::ScopedEnv env("MILP_INT_ROW_SIDE", on ? "1" : nullptr);
      for (int threads = 1; threads <= 2; ++threads) {
        for (int det = 0; det < 2; ++det) {
          if (!on && threads > 1) continue;
          SolverParams params;
          params.verbosity = 0;
          params.threads = threads;
          params.deterministic = det != 0;
          params.presolve = c.presolve;
          params.mip_rel_gap = 0.0;
          params.mip_abs_gap = 1e-9;
          params.node_limit = 20000;
          params.time_limit = 30.0;
          params.mem_limit_mb = milp_test::kTestMemLimitMb;
          const SolveResult r = solve(m, params);
          if (!on && !off_pinned) {
            const bool right = std::abs(r.objective) <= 1e-6, old = std::abs(r.objective - off_obj) <= 1e-6;
            if (!CHECK(r.status == Status::Optimal && r.has_solution && (right || old))) {
              std::printf("  %s, switch off, deterministic %d: %s %.10g, bound %.10g (neither 0 nor %.10g)\n", c.file,
                          det, to_string(r.status), r.objective, r.bound, off_obj);
            } else if (right) {
              std::printf("  %s, switch off, deterministic %d: the optimum; the wrong answer is not reached here\n",
                          c.file, det);
            }
            continue;
          }
          const double want = on ? 0.0 : off_obj;
          if (!CHECK(r.status == Status::Optimal) || !CHECK(r.has_solution) ||
              !CHECK_NEAR(r.objective, want, 1e-6)) {
            std::printf("  %s, switch %d, %d threads, deterministic %d: %s %.10g, bound %.10g\n", c.file, on, threads,
                        det, to_string(r.status), r.objective, r.bound);
          }
        }
      }
    }
  }
  const milp_test::ScopedEnv unset("MILP_INT_ROW_SIDE", nullptr);
  CHECK(!int_row_side());  // the default (off)
}
