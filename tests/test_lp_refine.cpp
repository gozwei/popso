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
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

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

// MILP_LP_REFINE_SKIP (T-1392, off by default): the first step is left out where a bound on its objective move rules it out.
// 1: where the step is taken it still is, and everything is bit for bit the switch off's; 2: every step is computed and one
// that the bound had ruled out wrongly aborts the program.
namespace {

struct RefineSkip {
  explicit RefineSkip(int mode) { DualSimplex::set_refine_skip(mode); }
  ~RefineSkip() { DualSimplex::set_refine_skip(-1); }
};

struct LpEnd {
  LpStatus status = LpStatus::NumericalError;
  long long iterations = 0, checked = 0, applied = 0, steps = 0, small = 0;
  double objective = 0.0;
  std::vector<double> x;
  bool same(const LpEnd& o) const {
    return status == o.status && iterations == o.iterations && checked == o.checked && applied == o.applied &&
           steps == o.steps && same_bits({objective}, {o.objective}) && same_bits(x, o.x);
  }
  static bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](double u, double v) {
      return std::bit_cast<std::uint64_t>(u) == std::bit_cast<std::uint64_t>(v);
    });
  }
};

LpEnd solve_with_skip(const Model& m, int mode) {
  RefineSkip skip(mode);
  DualSimplex lp;
  lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  lp.set_objective_offset(m.obj_offset);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  LpEnd e;
  e.status = lp.solve(LpOptions{});
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  e.iterations = lp.iterations();
  e.checked = c1.refine_checked - c0.refine_checked, e.applied = c1.refine_applied - c0.refine_applied;
  e.steps = c1.refine_steps - c0.refine_steps, e.small = c1.refine_small - c0.refine_small;
  e.objective = lp.objective();
  e.x = lp.col_values();
  return e;
}

}  // namespace

TEST(lp_refine_skip_default_off) {
  if (std::getenv("MILP_LP_REFINE_SKIP") == nullptr) CHECK(DualSimplex::refine_skip() == 0);
}

// The LPs above on which the step is taken: it is taken with the switch too, to the same bits.
TEST(lp_refine_skip_keeps_the_steps) {
  Refine sw(1);
  std::vector<Model> lps{read_regression("t0206_lp1937.mps")};
  for (int k = 43; k <= 46; ++k)
    for (int num = 128; num < 256; ++num) lps.push_back(two_close_rows(std::ldexp(num / 128.0, -k)));
  long long applied = 0, small = 0;
  for (std::size_t i = 0; i < lps.size(); ++i) {
    const LpEnd off = solve_with_skip(lps[i], 0);
    CHECK(off.small == 0);
    if (i == 0) CHECK(off.applied > 0);
    for (int mode = 1; mode <= 2; ++mode) {
      const LpEnd on = solve_with_skip(lps[i], mode);
      CHECK(on.same(off));
      if (mode == 1) small += on.small;
    }
    applied += off.applied;
  }
  std::printf("  %d LPs: %lld verdicts refined, %lld ruled out by the bound\n", static_cast<int>(lps.size()), applied, small);
  CHECK(applied > 1);
}

// The models above through the solver.
TEST(lp_refine_skip_solver) {
  Refine sw(1);
  const milp_test::ScopedEnv copies("MILP_COPY_DIFF", "0");
  const struct {
    const char* file;
    bool pre;
  } runs[] = {{"t0206_lp1937.mps", false},       {"t0206_tight_row1937.mps", false}, {"t0206_tight_row1937.mps", true},
              {"t0845_copy4_1099.mps", false}, {"t0845_copy4_1099.mps", true},     {"t0174_tight_row8221.mps", true}};
  for (const auto& run : runs) {
    const Model m = read_regression(run.file);
    SolveResult off;
    long long applied_off = 0;
    for (int mode = 0; mode <= 2; ++mode) {
      RefineSkip skip(mode);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const SolveResult r = solve_as_fuzz(m, run.pre);
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      const long long applied = c1.refine_applied - c0.refine_applied;
      if (mode == 0) {
        off = r, applied_off = applied;
        continue;
      }
      if (mode == 1)
        std::printf("  %s, presolve %d: %lld of %lld verdicts refined, %lld ruled out by the bound\n", run.file, run.pre,
                    applied, c1.refine_checked - c0.refine_checked, c1.refine_small - c0.refine_small);
      CHECK(applied == applied_off);
      CHECK(r.status == off.status && r.stats.nodes == off.stats.nodes);
      CHECK(LpEnd::same_bits({r.objective, r.bound}, {off.objective, off.bound}));
      CHECK(LpEnd::same_bits(r.x, off.x));
    }
  }
}

// Random LPs with rows that nearly are multiples of each other, large sides and costs: poor bases, where the bound's safety
// factor is needed most. Compared (2), then on (1).
TEST(lp_refine_skip_near_parallel_rows) {
  Refine sw(1);
  std::mt19937 rng(1392);
  auto unit = [&rng] { return static_cast<double>(rng()) / 4294967296.0; };
  long long checked = 0, small = 0, applied = 0;
  for (int k = 0; k < 600; ++k) {
    const Index n = 4 + static_cast<Index>(rng() % 12), base = 2 + static_cast<Index>(rng() % 5);
    const double size = std::pow(10.0, 9.0 * unit());  // of the sides
    Model m;
    std::vector<Index> J, I;
    std::vector<double> V, x0(n);
    for (Index j = 0; j < n; ++j) {
      x0[j] = size * unit();
      m.obj.push_back(std::ldexp(unit() - 0.3, static_cast<int>(rng() % 14)));
      m.col_lb.push_back(rng() % 6 == 0 ? -kInf : 0.0);
      m.col_ub.push_back(4.0 * size);
    }
    Index rows = 0;
    auto add_row = [&](const std::vector<double>& a) {
      double act = 0.0;
      for (Index j = 0; j < n; ++j) {
        if (a[j] == 0.0) continue;
        J.push_back(j), I.push_back(rows), V.push_back(a[j]);
        act += a[j] * x0[j];
      }
      const bool eq = rng() % 3 == 0;
      m.row_lb.push_back(eq || rng() % 2 ? act : -kInf);
      m.row_ub.push_back(eq || m.row_lb.back() == -kInf ? act : act + size);
      ++rows;
    };
    for (Index i = 0; i < base; ++i) {
      std::vector<double> a(n, 0.0);
      for (double& v : a)
        if (rng() % 3 != 0) v = 2.0 * unit() - 1.0;
      add_row(a);
      // Up to two near copies: a multiple of the row, some entries off by 2^-20 to 2^-46 of themselves.
      for (unsigned c = rng() % 3; c > 0; --c) {
        const double f = 0.25 + 4.0 * unit(), e = std::ldexp(1.0, -20 - static_cast<int>(rng() % 27));
        std::vector<double> b = a;
        for (double& v : b) v *= f * (rng() % 2 ? 1.0 + e * unit() : 1.0);
        add_row(b);
      }
    }
    m.A = SparseMatrix::from_triplets(n, rows, J, I, V);
    const LpEnd off = solve_with_skip(m, 0), compared = solve_with_skip(m, 2), on = solve_with_skip(m, 1);
    CHECK(compared.same(off));
    CHECK(on.same(off));
    CHECK(on.small == compared.small);
    checked += off.checked, small += on.small, applied += off.applied;
  }
  std::printf("  600 LPs: %lld verdicts, %lld ruled out by the bound, %lld refined\n", checked, small, applied);
  CHECK(checked > 100);
  CHECK(small > 0);
  CHECK(small < checked);
}

// Without the refinement the switch does nothing.
TEST(lp_refine_skip_needs_refine) {
  Refine sw(0);
  const Model m = read_regression("t0206_lp1937.mps");
  const LpEnd off = solve_with_skip(m, 0), on = solve_with_skip(m, 1);
  CHECK(on.same(off));
  CHECK(on.checked == 0 && on.small == 0);
}

// MILP_LP_DUALCOUNT_BLOCK (T-1392, on since T-1422): the count by blocks against the old loop, on a solved LP's basis
// with random statuses, values, bounds, reduced costs (many at the tolerance, one ulp to either side) and tolerance
// factors.
TEST(lp_dualcount_block_matches_loop) {
  if (std::getenv("MILP_LP_DUALCOUNT_BLOCK") == nullptr) CHECK(DualSimplex::dualcount_block());
  struct Restore {
    ~Restore() { DualSimplex::set_dualcount_block(-1); }
  } restore;
  std::mt19937 rng(1392);
  auto unit = [&rng] { return static_cast<double>(rng()) / 4294967296.0; };
  const Index n = 500, m = 37, total = n + m, last = (total - 1) / 128;  // 5 blocks, the last of 25
  static_assert(total % 128 != 0);
  std::vector<Index> J, I;
  std::vector<double> V, c(n), cl(n, 0.0), cu(n, 10.0), rl(m, 5.0), ru(m, kInf);
  for (Index j = 0; j < n; ++j) {
    c[j] = 1.0 + unit();
    for (Index i = 0; i < m; ++i)
      if (i == j % m || rng() % 10 == 0) J.push_back(j), I.push_back(i), V.push_back(0.5 + unit());
  }
  DualSimplex solved;
  solved.load(SparseMatrix::from_triplets(n, m, J, I, V), c, cl, cu, rl, ru);
  CHECK(solved.solve(LpOptions{}) == LpStatus::Optimal);
  const std::vector<VarStatus> basis = solved.get_basis().status;
  long long found = 0, flips = 0;
  // where: the block that holds the one infeasible variable; -1: none; -2: any number of them, anywhere.
  for (Index where = -2; where <= last; ++where) {
    for (int k = 0; k < 40; ++k) {
      DualSimplex::DualCountState s;
      s.status.resize(total), s.x.resize(total), s.d.resize(total), s.lb.resize(total), s.ub.resize(total), s.dftol.resize(total);
      for (Index j = 0; j < total; ++j) {
        s.lb[j] = rng() % 5 == 0 ? -kInf : -unit();
        s.ub[j] = rng() % 5 == 0 ? kInf : rng() % 6 == 0 && s.lb[j] > -kInf ? s.lb[j] : unit();
        s.dftol[j] = std::ldexp(1.0, static_cast<int>(rng() % 9) - 4);
        const unsigned kind = rng() % 3;
        s.status[j] = kind == 0 ? VarStatus::AtLower : kind == 1 ? VarStatus::AtUpper : VarStatus::AtZero;
        s.x[j] = unit();
        const double tol = 1e-7 * (rng() % 2 ? s.dftol[j] : 1.0);
        const double size = rng() % 4 == 0 ? unit() : rng() % 3 == 0 ? tol : std::nextafter(tol, rng() % 2 ? 1.0 : 0.0);
        s.d[j] = rng() % 2 ? size : -size;
        if (where != -2) {  // feasible under both tolerances
          if (kind == 0) s.d[j] = std::abs(s.d[j]);
          if (kind == 1) s.d[j] = -std::abs(s.d[j]);
          if (kind == 2) s.d[j] = 0.0;
        }
        if (basis[j] == VarStatus::Basic) s.d[j] = 0.0;
      }
      bool boxed = false;
      if (where >= 0) {
        const Index b = 128 * where, len = std::min<Index>(128, total - b);
        Index j = b + static_cast<Index>(rng() % static_cast<unsigned>(len));
        while (basis[j] == VarStatus::Basic) j = b + (j - b + 1) % len;
        boxed = k % 2 == 0;
        s.status[j] = VarStatus::AtLower, s.d[j] = -1.0, s.lb[j] = 0.0, s.ub[j] = boxed ? 1.0 : kInf;
      }
      for (int arg = 0; arg < 4; ++arg) {
        const bool flip = (arg & 1) != 0, unscaled = (arg & 2) != 0;
        DualSimplex::DualCountState a = s, b = s;
        DualSimplex one = solved, two = solved;
        DualSimplex::set_dualcount_block(0);
        const Index loop = one.test_dual_count(a, flip, unscaled);
        DualSimplex::set_dualcount_block(1);
        const Index blocks = two.test_dual_count(b, flip, unscaled);
        CHECK(loop == blocks);
        CHECK(a.status == b.status);
        CHECK(LpEnd::same_bits(a.x, b.x));
        CHECK(a.unscaled_from == b.unscaled_from);
        if (where == -1) CHECK(loop == 0);
        if (where >= 0) CHECK(loop == (flip && boxed ? 0 : 1));
        found += loop;
        for (Index j = 0; j < total; ++j) flips += basis[j] != VarStatus::Basic && a.status[j] != s.status[j];
      }
    }
  }
  std::printf("  %lld infeasible variables counted, %lld flipped\n", found, flips);
  CHECK(found > 0);
  CHECK(flips > 0);
}
