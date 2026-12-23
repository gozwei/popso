// Refinement of the basic values at the LP's final optimality verdict (T-0206, MILP_LP_REFINE, on by default since
// T-0214).
//
// scaled_tight_row 1430001 #1937 (presolve fuzz, T-0202): its LP relaxation (t0206_lp1937.mps) has its optimum at
// -82.14441 (the stored doubles, rational arithmetic) on the basis the dual simplex ends on: aj2 basic in link2
// (az2 - 0.0121 aj2 <= 602134353.3722378, az2 at that value by link4 and its bound), so aj2 = 0 exactly. The values
// from the loop's updates put aj2 at 4.47e-6: a residual of 4.3e-7 in link2, whose terms are 4.8e9 (scaled by 8),
// which the final residual test (1e-9 relative to the terms) passes. Through r0 (aj2's -720.6) it took 3.2e-3 from
// av2 (cost -5093): the LP returned -65.75. The safe bound's rounding allowance there is 569 (duals of 3e8 on sides
// of 6e8), so it took the value as safe, and the search closed the root above the MIP optimum (-72.58 without
// presolve, -79.38 with; the optimum on the doubles is -80.49205). One step of refinement with the exact residual
// moves the objective by -16.4, to the optimum.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

Model read_regression(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

// Switches MILP_LP_REFINE to mode for the scope, then back to the environment.
struct Refine {
  explicit Refine(int mode) { DualSimplex::set_refine(mode); }
  ~Refine() { DualSimplex::set_refine(-1); }
};

constexpr double kLpOpt = -82.14441144361054;   // t0206_lp1937.mps on its doubles (rational re-solve of the basis)
constexpr double kMipOpt = -80.49204817310385;  // t0206_tight_row1937.mps on its doubles (every binary 0)

// As the presolve fuzz solves it (one thread, deterministic, gap 0, 20000 nodes).
SolveResult solve_as_fuzz(const Model& m, bool presolve) {
  SolverParams p;
  p.presolve = presolve;
  p.node_limit = 20000;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 1e-9;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return solve(m, p);
}

}  // namespace

// The default: on when the environment does not set MILP_LP_REFINE (read once per process; T-0214).
TEST(lp_refine_default_on) {
  if (std::getenv("MILP_LP_REFINE") != nullptr) return;
  CHECK(DualSimplex::refine_enabled());
}

// The dual simplex alone: on, the objective is the LP optimum and one verdict was refined; off, it is printed.
TEST(lp_refine_lp1937_lp) {
  const Model m = read_regression("t0206_lp1937.mps");
  for (int mode = 0; mode < 2; ++mode) {
    Refine sw(mode);
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    lp.set_objective_offset(m.obj_offset);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = lp.solve(LpOptions{});
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    const double z = lp.objective() + m.obj_offset;
    std::printf("  switch %d: %s, objective %.10g (optimum %.10g); %lld verdicts checked, %lld refined\n", mode,
                to_string(st), z, kLpOpt, c1.refine_checked - c0.refine_checked,
                c1.refine_applied - c0.refine_applied);
    if (mode == 0) {
      CHECK(c1.refine_checked == c0.refine_checked);
      continue;
    }
    CHECK(st == LpStatus::Optimal);
    CHECK(z <= kLpOpt + 1e-6 * std::abs(kLpOpt));
    CHECK(z >= kLpOpt - 1e-6 * std::abs(kLpOpt));
    CHECK(c1.refine_applied > c0.refine_applied);
    // The refined point: aj2 at 0 (its basic value from the updates was 4.47e-6).
    CHECK(std::abs(lp.col_values()[0]) <= 1e-9);
  }
}

// The LP through the solver (the search's root LP, no presolve): OPTIMAL at the LP optimum.
TEST(lp_refine_lp1937_solver) {
  Refine sw(1);
  const Model m = read_regression("t0206_lp1937.mps");
  const SolveResult r = solve_as_fuzz(m, false);
  std::printf("  lp1937: %s, objective %.10g, bound %.10g (optimum %.10g)\n", to_string(r.status), r.objective,
              r.bound, kLpOpt);
  CHECK(r.status == Status::Optimal);
  CHECK(std::abs(r.objective - kLpOpt) <= 1e-6 * std::abs(kLpOpt));
  CHECK(r.bound <= kLpOpt + 1e-6 * std::abs(kLpOpt));
}

// MILP_FINAL_POLISH_REFINE (T-0174, off by default): the final polish's re-solve with its basic values refined.
// scaled_tight_row 1077002 #8221 (t0174_tight_row8221.mps): r0 4028.59 aj1 - 4028.59 ay1 + az1 + av1 <=
// 389998108.3260671, az1 >= 389998108.3237855, av1 costs -1351.96. The search ends with aj1 = ay1 = 0 and a point one
// ulp (5.96e-8) beyond r0; the polish's one dual step, from av1 at its upper bound, left av1 2.58e-8 short of rhs - lb
// (the rounding of az1 + av1 at 3.9e8), and with presolve the answer was OPTIMAL -3.47461447 (the polish's rule,
// T-0153). The exact optimum of these integers on the doubles is az1 = lb, av1 = rhs - lb (both exact): -3.4746493195.
// With the switch: that, with presolve; without presolve the search keeps its incumbent (not worse than it).
TEST(final_polish_refine_tight_row8221) {
  constexpr double kExact = -3.474649319454668;  // rational sum of c x at az1 = lb, av1 = rhs - lb
  const Model m = read_regression("t0174_tight_row8221.mps");
#ifdef _WIN32
  _putenv_s("MILP_FINAL_POLISH_REFINE", "1");
#else
  setenv("MILP_FINAL_POLISH_REFINE", "1", 1);
#endif
  for (int pre = 0; pre < 2; ++pre) {
    const SolveResult r = solve_as_fuzz(m, pre != 0);
    std::printf("  presolve %d: %s, objective %.12g, bound %.12g (exact %.12g)\n", pre, to_string(r.status), r.objective,
                r.bound, kExact);
    CHECK(r.status == Status::Optimal);
    CHECK(r.objective <= kExact + 1e-12);
    // Linux (gcc, gcc -march=x86-64-v3, clang) ends 3.47e-5 below kExact: av1 (cost -1351.96) differs by 2.57e-8, under
    // one ulp (5.96e-8) of the row activity 3.9e8, so the bound is a few such ulps times the cost, not 1e-12 (T-0239).
    if (pre) CHECK(r.objective >= kExact - 1e-4);
    CHECK(r.bound <= r.objective);
  }
#ifdef _WIN32
  _putenv_s("MILP_FINAL_POLISH_REFINE", "");
#else
  unsetenv("MILP_FINAL_POLISH_REFINE");
#endif
}

// MILP_LP_REFINE_STEPS (T-0846, 4 by default since T-0938): the step repeated until it is small.
//
// The adversary's copy 4 #1099 (T-0845, t0845_copy4_1099.mps): its presolved LP has two rows in the optimal basis that
// are multiples of each other up to 1.9e-12 of their determinant's terms. The basis is the optimal one, the values through
// it are off by 4.46e7, and the one step, made with the same factorization, leaves 1377 of that: OPTIMAL -125784786.1
// (-125784189.7 on x86) for -125786163.52. The steps after it shrink by the same factor.
namespace {

struct RefineSteps {
  explicit RefineSteps(int steps) { DualSimplex::set_refine_steps(steps); }
  ~RefineSteps() { DualSimplex::set_refine_steps(-1); }
};

constexpr double kCopyOpt = -1e6 / 0.00795;  // x1 alone, at R2's side: -125786163.5220126

// That presolved LP with R1 = 3 R0 + d (-x0 + 3 x2) in place of its own R1; the optimum is kCopyOpt for every d > 0.
Model two_close_rows(double d) {
  char text[1024];
  std::snprintf(text, sizeof text,
                "NAME t0846\nROWS\n N OBJ\n E R0\n L R1\n G R2\nCOLUMNS\n x0 OBJ 2.0\n x0 R0 0.00775\n x0 R1 %.17g\n"
                " x1 OBJ -1.0\n x1 R2 -0.00795\n x2 OBJ -0.001841269841269841\n x2 R0 0.08460317460317461\n x2 R1 %.17g\n"
                " x2 R2 3.222222222222223e-05\n x3 OBJ 5.0\n x3 R0 -0.052\n x3 R1 -0.156\nRHS\n b R2 -1000000.0\nRANGES\n"
                " r R1 1000000.0\nBOUNDS\n FR b x0\n LO b x2 -31034482758.96208\nENDATA\n",
                3 * 0.00775 - d, 3 * 0.08460317460317461 + 3 * d);
  return read_mps_string(text);
}

}  // namespace

TEST(lp_refine_steps_default) {
  if (std::getenv("MILP_LP_REFINE_STEPS") != nullptr) return;
  CHECK(DualSimplex::refine_steps() == 4);
}

// Rows ever closer, the cap at 0 (off), 1 and 4. A refined value is the optimum with the switch on, or the solve fails at
// the cap; off it is wrong on some. A value that the first step would raise is not refined: it is the one of the switch off.
TEST(lp_refine_steps_two_close_rows) {
  Refine sw(1);
  int wrong_off = 0, failed[5] = {}, third[5] = {};
  for (int k = 43; k <= 46; ++k) {
    for (int num = 128; num < 256; ++num) {
      const Model m = two_close_rows(std::ldexp(num / 128.0, -k));
      double off = 0.0;
      for (const int steps : {0, 1, 4}) {
        RefineSteps cap(steps);
        DualSimplex lp;
        lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
        const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
        const LpStatus st = lp.solve(LpOptions{});
        const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
        const double z = lp.objective(), miss = std::abs(z - kCopyOpt) / std::abs(kCopyOpt);
        const bool refined = c1.refine_applied > c0.refine_applied, open = c1.refine_open > c0.refine_open;
        if (steps == 0) {
          off = z;
          wrong_off += st == LpStatus::Optimal && refined && miss > 1e-6;
          CHECK(c1.refine_again == c0.refine_again && c1.refine_open == c0.refine_open);
          CHECK(c1.refine_steps == c0.refine_steps && c1.refine_other == c0.refine_other);
          continue;
        }
        failed[steps] += open;
        third[steps] += c1.refine_third > c0.refine_third;
        if (open) CHECK(st == LpStatus::NumericalError);
        if (st != LpStatus::Optimal) continue;
        if (refined) CHECK(miss <= 2e-9);
        if (!refined) CHECK(z == off);
      }
    }
  }
  std::printf("  512 LPs: %d refined to a wrong value with the switch off; cap 1: %d not settled; cap 4: %d not settled, %d"
              " with a third step\n", wrong_off, failed[1], failed[4], third[4]);
  CHECK(wrong_off > 0);
  CHECK(failed[1] > 0);  // one more step is not enough for the closest rows: no value is better than a wrong one
  CHECK(third[1] == 0);
  CHECK(third[4] > 0);
  CHECK(failed[4] < failed[1]);
}

// The model through the solver: right with the switch, at the safe bound's judgement of fixed leaves (MILP_FIXED_LP_SAFE)
// right or NUMERIC (the bound is -inf: the duals' rounding to doubles alone leaves the free columns reduced costs of 4e-5
// and 4e-4, whatever their refinement), and the point is the optimum either way.
// The default cap is 4. With MILP_COPY_DIFF=1 presolve replaces the near copies the second step is for (T-0877): the model
// is right there without it, so the test that a verdict takes one holds the switch at 0.
TEST(lp_refine_steps_copy4_1099) {
  Refine sw(1);
  const Model m = read_regression("t0845_copy4_1099.mps");
  for (const char* safe : {"0", "1"}) {
    const milp_test::ScopedEnv env("MILP_FIXED_LP_SAFE", safe);
    for (int arm = 0; arm < 3; ++arm) {  // without presolve; with it and the near copies kept; and replaced
      const bool pre = arm > 0;
      const milp_test::ScopedEnv copies("MILP_COPY_DIFF", arm == 2 ? "1" : "0");
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const SolveResult r = solve_as_fuzz(m, pre);
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      std::printf("  MILP_FIXED_LP_SAFE=%s, MILP_COPY_DIFF=%d, presolve %d: %s, objective %.12g, bound %.12g"
                  " (optimum %.12g), %lld verdicts took a second step\n", safe, arm == 2, pre, to_string(r.status), r.objective, r.bound, kCopyOpt,
                  c1.refine_again - c0.refine_again);
      CHECK(r.status == Status::Optimal || r.status == Status::NumericalError);
      if (r.status == Status::Optimal) CHECK(std::abs(r.objective - kCopyOpt) <= 1e-6 * std::abs(kCopyOpt));
      if (!pre) continue;
      CHECK(*safe == '1' || r.status == Status::Optimal);
      CHECK(std::abs(r.objective - kCopyOpt) <= 1e-8 * std::abs(kCopyOpt));
      if (arm == 1) CHECK(c1.refine_again > c0.refine_again);
    }
  }
}

// The MIP with and without presolve: the optimum (presolve's reduced model has the same LP noise: -79.38 off).
TEST(lp_refine_tight_row1937_mip) {
  Refine sw(1);
  const Model m = read_regression("t0206_tight_row1937.mps");
  for (int pre = 0; pre < 2; ++pre) {
    const SolveResult r = solve_as_fuzz(m, pre != 0);
    std::printf("  presolve %d: %s, objective %.10g, bound %.10g (optimum %.10g)\n", pre, to_string(r.status),
                r.objective, r.bound, kMipOpt);
    const double tol = 1e-6 * std::abs(kMipOpt);
    CHECK(r.status == Status::Optimal);
    CHECK(r.objective <= kMipOpt + tol);
    CHECK(r.bound <= kMipOpt + tol);
  }
}
