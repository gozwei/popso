// The range repair and a ratio step that is zero or ends after one pivot (T-0699, MILP_LP_RATIO_DEGEN, 2 by default since
// T-0723).
// A nonbasic column whose reduced cost has the wrong sign inside the dual tolerance is measured by its ratio step over the
// basis at hand. Behind a degenerate pivot that step is 0, and where the way is several pivots long the first one can be
// short: the loss was not seen (T-0694's mechanism M4: 58 of the 136 wrong answers of the private family "ratio" without
// presolve). =1 gives a column with a step of 0 a nominal step; =2 every blocked one, and the repair prices the open
// columns at their noise floor.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "col_scale.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// MILP_LP_RATIO_DEGEN (and the relative noise floor) set for the scope, then back to the environment. The ratio steps and
// the hidden charges are set to their defaults with it, so the tests hold in any run.
struct Degen {
  explicit Degen(int mode, int floor = 0) {
    DualSimplex::set_ratio_degen(mode);
    DualSimplex::set_dual_floor(floor);
    DualSimplex::set_ratio_range(2);
    DualSimplex::set_safe_hidden(1);
  }
  ~Degen() {
    DualSimplex::set_ratio_degen(-1);
    DualSimplex::set_dual_floor(-1);
    DualSimplex::set_ratio_range(-1);
    DualSimplex::set_safe_hidden(-1);
  }
};

Model read_regression(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

struct Counts {
  long long cols, fired, repaired, iterations;
};

Counts counts() {
  const DualSimplex::CheckCounts c = DualSimplex::check_counts();
  return {c.degen_cols, c.degen_fired, c.degen_repaired, c.degen_iterations};
}

Counts since(const Counts& a) {
  const Counts b = counts();
  return {b.cols - a.cols, b.fired - a.fired, b.repaired - a.repaired, b.iterations - a.iterations};
}

void load(DualSimplex* lp, const Model& m) {
  lp->load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
  lp->set_objective_offset(m.obj_offset);
}

SolverParams params(bool presolve) {
  SolverParams p;
  p.presolve = presolve;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 1e-9;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

double tolerance(double opt) { return 1e-6 * std::max(1.0, std::abs(opt)); }
double two(int e) { return std::ldexp(1.0, e); }

// x >= 0 at cost -2^-k (inside the dual tolerance) and z in [-2, 0] at cost 7.125. x <= w_1 + gap, w_1 <= w_2 + gap, ..,
// w_links <= 2^s, each in a row of its own, so that no row bounds x: optimum -14.25 - 2^-k (2^s + links gap). At the
// basis where the solve stops every w_i is at 0: x's step is the gap, and the way is links + 1 pivots long.
Model chain(int k, int s, int links, double gap, bool mirrored) {
  ModelBuilder b;
  const double sign = mirrored ? -1.0 : 1.0;
  const auto add = [&](const char* name, double cost) {
    return b.add_col(name, sign * cost, mirrored ? -kInf : 0.0, mirrored ? 0.0 : kInf);
  };
  Index last = add("x", -two(-k));
  b.add_col("z", 7.125, -2.0, 0.0);
  for (int i = 1; i <= links; ++i) {
    const Index w = add(("w" + std::to_string(i)).c_str(), 0.0);
    const Index r = b.add_row("r" + std::to_string(i), -kInf, gap);
    b.add_coef(r, last, sign);
    b.add_coef(r, w, -sign);
    last = w;
  }
  b.add_coef(b.add_row("end", -kInf, two(s)), last, sign);
  return b.build();
}

}  // namespace

// =2 by default since T-0723 (read once per process), and the override.
TEST(lp_ratio_degen_mode) {
  if (std::getenv("MILP_LP_RATIO_DEGEN") == nullptr) CHECK_EQ(DualSimplex::ratio_degen_mode(), 2);
  for (const int mode : {2, 1, 0}) {
    DualSimplex::set_ratio_degen(mode);
    CHECK_EQ(DualSimplex::ratio_degen_mode(), mode);
  }
  DualSimplex::set_ratio_degen(-1);
}

// Cases of the private family "ratio" (exact optima). from: the least value of the switch that cures it; floor: needs
// MILP_LP_DUAL_FLOOR_REL too; presolve: the mode that was wrong. Without the switch nothing is counted. le3_m24 and
// chain2_k12 are T-0749's: min -q with p >= 2^24 q and p - v within [0, 1] (wrong at default settings, 0 for -1), and
// two equations with a ratio of 2^12 each before the same row. The counts with MILP_COL_UNIT=0: on (the default since
// T-0938) it hands some of the models to the LP in other units, where the switch has nothing to do; then the answers only.
TEST(lp_ratio_degen_cases) {
  struct Case {
    const char* name;
    double opt;
    int from;
    bool floor, presolve;
  };
  for (const Case& c : {Case{"t0699_le3_m24.mps", -1.0, 1, false, true},
                        Case{"t0699_chain2_k12.mps", -1.0, 1, false, false},
                        Case{"t0699_ratio1_1253.mps", 35.7499994635582, 1, false, false},
                        Case{"t0699_ratio1_1435.mps", -154.0, 2, false, false},
                        Case{"t0699_ratio1_6811.mps", -46.500057220458984, 2, false, false},
                        Case{"t0699_ratio11_2757.mps", -9.000011444091797, 1, false, true},
                        Case{"t0699_ratio11_10072.mps", -28.500000004773028, 1, false, true},
                        Case{"t0699_ratio11_11639.mps", -152.75, 1, true, true},
                        Case{"t0699_ratio11_15876.mps", -15.753662109375, 1, true, true}}) {
    const Model m = read_regression(c.name);
    const double tol = tolerance(c.opt);
    for (const int run : {0, 1, 2, 3, 4, 5}) {
      const int mode = run % 3;
      const bool unit = run >= 3;  // MILP_COL_UNIT as shipped
      const Degen sw(mode, c.floor);
      const milp_test::ScopedEnv env("MILP_COL_UNIT", unit ? nullptr : "0");
      const Counts c0 = counts();
      const SolveResult r = solve(m, params(c.presolve));
      const Counts d = since(c0);
      std::printf("  %s, switch %d, unit %d: %s %.12g (optimum %.12g; %lld nominal steps, %lld repairs, %lld accepted, "
                  "%lld pivots)\n",
                  c.name, mode, unit, to_string(r.status), r.objective, c.opt, d.cols, d.fired, d.repaired, d.iterations);
      if (mode == 0) CHECK_EQ(d.cols + d.fired + d.repaired + d.iterations, 0);
      if (mode < c.from) continue;
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, c.opt, tol);
      CHECK(r.bound <= c.opt + tol);
      if (!unit) CHECK(d.cols > 0);
      // The other mode too: right before, right still.
      const SolveResult o = solve(m, params(!c.presolve));
      CHECK(o.status == Status::Optimal);
      CHECK_NEAR(o.objective, c.opt, tol);
    }
  }
}

// The chain, links from 1 to 6, the gap 0 (a step of 0) or 1 (a short one), x's share of the objective at least 2^-12.
// =2 finds every way in one clean-up; =1 those behind a step of 0, one link per measure of the steps, so at most
// kRatioRounds + 1 pivots far. Off, the LP stops at -14.25 and its own safe bound says the same.
TEST(lp_ratio_degen_chain) {
  int models = 0, wrong_off = 0, right_one = 0, zero = 0, most = 0;
  for (int k = 25; k <= 41; k += 2) {
    for (int s = k - 12; s <= k + 6; s += 3) {
      for (int links = 1; links <= 6; ++links) {
        for (const double gap : {0.0, 1.0}) {
          for (const bool mirrored : {false, true}) {
            const Model m = chain(k, s, links, gap, mirrored);
            const double opt = -14.25 - two(-k) * (two(s) + links * gap), tol = tolerance(opt);
            const LpOptions o;
            double value[3];
            Counts d[3];
            for (const int mode : {0, 1, 2}) {
              const Degen sw(mode);
              DualSimplex lp;
              load(&lp, m);
              const Counts c0 = counts();
              REQUIRE(lp.solve(o) == LpStatus::Optimal);
              value[mode] = lp.objective();
              d[mode] = since(c0);
              if (mode == 2) CHECK(lp.safe_objective(o.tol.dual_feas) <= opt + tol);
            }
            ++models;
            wrong_off += std::abs(value[0] - opt) > tol;
            CHECK_EQ(d[0].cols + d[0].fired, 0);
            CHECK_NEAR(value[2], opt, tol);
            if (std::abs(value[0] - opt) > tol) CHECK(d[2].repaired > 0);
            most = std::max(most, static_cast<int>(d[2].iterations));
            if (gap == 0.0) {
              ++zero;
              right_one += std::abs(value[1] - opt) <= tol;
              if (links <= DualSimplex::kRatioRounds) CHECK_NEAR(value[1], opt, tol);
            }
            if (links <= 2) {
              const Degen sw(2);
              for (const bool pre : {false, true}) {
                const SolveResult r = solve(m, params(pre));
                CHECK(r.status == Status::Optimal);
                CHECK_NEAR(r.objective, opt, tol);
              }
            }
          }
        }
      }
    }
  }
  std::printf("  %d models, %d wrong with the switch off; at 2 all right, at most %d pivots in a repair; at 1 %d of the %d"
              " with a step of 0\n",
              models, wrong_off, most, right_one, zero);
  CHECK(wrong_off > models / 2);
}

// T-0751: the same chain with x's cost under the old noise floor (2^-44 is 5.7e-14), the first step 0 and x's share of the
// objective at least 2^-6. Neither switch alone sees the loss: MILP_LP_RATIO_DEGEN does not read the column, and
// MILP_LP_DUAL_FLOOR_REL left out a step of 0. With both the column gets the nominal step like any other.
TEST(lp_ratio_degen_under_the_floor) {
  int models = 0;
  for (int k = 44; k <= 52; k += 2) {
    for (int s = k - 6; s <= k; s += 3) {
      for (int links = 1; links <= 4; ++links) {
        for (const bool mirrored : {false, true}) {
          const Model m = chain(k, s, links, 0.0, mirrored);
          const double opt = -14.25 - two(s - k), tol = tolerance(opt);
          const LpOptions o;
          ++models;
          for (const int mode : {0, 1, 2}) {
            for (const int floor : {0, 1}) {
              const Degen sw(mode, floor);
              DualSimplex lp;
              load(&lp, m);
              const Counts c0 = counts();
              REQUIRE(lp.solve(o) == LpStatus::Optimal);
              const Counts d = since(c0);
              if (mode == 0 || floor == 0) {
                CHECK_EQ(d.cols + d.fired, 0);
                CHECK_NEAR(lp.objective(), -14.25, 1e-9);
                continue;
              }
              CHECK_NEAR(lp.objective(), opt, tol);
              CHECK(lp.safe_objective(o.tol.dual_feas) <= opt + tol);
              CHECK(d.repaired > 0);
              if (links > 2) continue;
              for (const bool pre : {false, true}) {
                const SolveResult r = solve(m, params(pre));
                CHECK(r.status == Status::Optimal);
                CHECK_NEAR(r.objective, opt, tol);
              }
            }
          }
        }
      }
    }
  }
  std::printf("  %d models, wrong with either switch alone, right with both\n", models);
}

// A repair that only nominal steps started and that does not end: the state before it comes back, and the solve says that
// its value is not proven. Here the repair is stopped by the solve's iteration limit; a solve with the iterations it needs
// then reaches the optimum, and one with the switch off is the solve without the switch (nothing of the pricing is left).
TEST(lp_ratio_degen_rejected) {
  const Model m = chain(35, 33, 3, 1.0, false);
  const double opt = -14.25 - two(-35) * (two(33) + 3.0);
  LpOptions opt_few;
  DualSimplex off;
  {
    const Degen sw(0);
    load(&off, m);
    CHECK(off.solve(opt_few) == LpStatus::Optimal);
    CHECK_NEAR(off.objective(), -14.25, 1e-9);
    CHECK(!off.range_rejected());
    opt_few.iteration_limit = off.iterations() + 1;  // what the solve needs (it stops at the limit), no clean-up
  }
  const Degen sw(2);
  DualSimplex lp;
  load(&lp, m);
  Counts c0 = counts();
  CHECK(lp.solve(opt_few) == LpStatus::Optimal);
  Counts d = since(c0);
  CHECK_EQ(d.fired, 1);
  CHECK_EQ(d.repaired, 0);
  CHECK(lp.range_rejected());
  CHECK_NEAR(lp.objective(), -14.25, 1e-9);
  CHECK(lp.safe_objective(opt_few.tol.dual_feas) < -14.25 - 1e-5);  // lowered by the nominal step's charge
  const Basis basis = lp.get_basis();
  DualSimplex::set_ratio_degen(0);
  c0 = counts();
  CHECK(lp.solve(LpOptions()) == LpStatus::Optimal);
  CHECK_EQ(since(c0).cols, 0);
  CHECK_NEAR(lp.objective(), off.objective(), 0.0);
  CHECK(lp.get_basis().status == basis.status);
  // The same LP in the same object: not tried again (range_signature), and the value still not called proven.
  DualSimplex::set_ratio_degen(2);
  c0 = counts();
  CHECK(lp.solve(LpOptions()) == LpStatus::Optimal);
  CHECK_EQ(since(c0).fired, 0);
  CHECK(lp.range_rejected());
  DualSimplex fresh;
  load(&fresh, m);
  c0 = counts();
  CHECK(fresh.solve(LpOptions()) == LpStatus::Optimal);
  d = since(c0);
  CHECK_EQ(d.fired, 1);
  CHECK_EQ(d.repaired, 1);
  CHECK(!fresh.range_rejected());
  CHECK_NEAR(fresh.objective(), opt, 1e-9);
}

// Ratio 11 #18450, exact unbounded: min 2^-41 x0 + 3.5e-10 x1 - 2^-24 x2, 768 x0 - x1 / 128 - 5/128 x2 >= -896, x0 <= 64,
// x1 free, x2 >= 0. x2 enters, then x1 goes down for ever. The repair at =2's pricing takes both and ends Unbounded,
// which is no repair; run once more as at =1 it stops after x2, where MILP_LP_OPEN_RAY proves the ray.
TEST(lp_ratio_degen_second_try) {
  const Model m = read_regression("t0699_ratio11_18450.mps");
  for (const int mode : {0, 1, 2}) {
    const Degen sw(mode);
    DualSimplex lp;
    load(&lp, m);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    CHECK(lp.solve(LpOptions()) == LpStatus::Unbounded);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    CHECK_EQ(c1.degen_rays - c0.degen_rays, mode > 0 ? 1 : 0);  // T-0781: the repair that ends there gives the ray itself
    CHECK_EQ(c1.degen_refused - c0.degen_refused, 0);
    for (const bool pre : {false, true}) CHECK(solve(m, params(pre)).status == Status::Unbounded);
  }
}

// T-0781: min -q, p = 2^k q, v = p - q, p - v <= 1, all >= 0: optimum -1 at q = 1. At the basis where the repair's clean-up
// stops, p has the reduced cost -2^-k and is blocked by an entry of 2^-k alone. The ftran drops it from k = 47 on (1e-14),
// nothing blocks p, and the value 0 was accepted at both levels (at =2 by the second try). Refused now: the value is not
// proven. Controls: k = 30 is repaired to the optimum; k = 46, the last entry kept, is rejected by the pivot limit, not by
// this test; without its last row the LP is unbounded, and no value of it is proven either (0 was, from k = 30 on): NUMERIC,
// and UNBOUNDED with MILP_LP_BAND_RAY (the default since T-0993), which proves a ray where that would be the answer.
TEST(lp_ratio_degen_dropped_block) {
  const auto product = [](int k, bool closed) {
    ModelBuilder b;
    for (const char* name : {"q", "p", "v"}) b.add_col(name, name[0] == 'q' ? -1.0 : 0.0, 0.0, kInf);
    const Index r0 = b.add_row("r0", 0.0, 0.0), r1 = b.add_row("r1", 0.0, 0.0);
    b.add_coef(r0, 0, -two(k));
    b.add_coef(r0, 1, 1.0);
    b.add_coef(r1, 0, 1.0);
    b.add_coef(r1, 1, -1.0);
    b.add_coef(r1, 2, 1.0);
    if (closed) {
      const Index r2 = b.add_row("r2", -kInf, 1.0);
      b.add_coef(r2, 1, 1.0);
      b.add_coef(r2, 2, -1.0);
    }
    return b.build();
  };
  const milp_test::ScopedEnv fixed("MILP_FIXED_LP_SAFE", "1");  // the search's last LP is judged by its safe bound too
  for (const bool closed : {true, false}) {
    for (const int k : {30, 46, 47, 50, 56}) {
      const Model m = product(k, closed);
      for (const int mode : {1, 2}) {
        const Degen sw(mode, 1);
        DualSimplex lp;
        load(&lp, m);
        const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
        const LpStatus st = lp.solve(LpOptions());
        const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
        CHECK_EQ(c1.degen_rays - c0.degen_rays, 0);
        CHECK_EQ(c1.degen_refused - c0.degen_refused, closed && k < 47 ? 0 : 1);
        const SolveResult r = solve(m, params(false));
        if (closed && k == 30) {
          CHECK(st == LpStatus::Optimal && !lp.range_rejected());
          CHECK_NEAR(lp.objective(), -1.0, 1e-6);
          CHECK(r.status == Status::Optimal);
          CHECK_NEAR(r.objective, -1.0, 1e-6);
        } else {
          CHECK(st == LpStatus::Optimal && lp.range_rejected());
          CHECK(lp.safe_objective(LpOptions().tol.dual_feas) < -5e-6);  // 0 less the nominal step's charge
          CHECK(r.status == (closed ? Status::NumericalError : Status::Unbounded));
          const milp_test::ScopedEnv band("MILP_LP_BAND_RAY", "0");
          CHECK(solve(m, params(false)).status == Status::NumericalError);
        }
      }
    }
  }
}

// T-0781: the same in a repair that no nominal step is part of. Ratio 1 #19112 (T-0752), optimum -0.0015: with the relative
// noise floor the repair ends at -3e-08, where a column of largest entry 2^-49 has lost the entry that blocks it. Accepted
// with the switch off; refused at 1 and 2. Measured on the scaled column (MILP_LP_STEP_FTRAN_SCALE) the step is found and
// nothing is left to refuse. With MILP_LP_COL_SCALE (the default since T-0771) the column loses no entry: held at 0 here.
TEST(lp_ratio_degen_dropped_block_without_nominal_step) {
  const milp_test::ColScale unscaled(0);
  const Model m = read_regression("t0752_ratio1_19112.mps");
  struct Scale {
    ~Scale() { DualSimplex::set_step_ftran_scale(-1); }
  } const back;
  for (const int scale : {0, 1}) {
    DualSimplex::set_step_ftran_scale(scale);
    for (const int mode : {0, 1, 2}) {
      const Degen sw(mode, 1);
      DualSimplex lp;
      load(&lp, m);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      CHECK(lp.solve(LpOptions()) == LpStatus::Optimal);
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      CHECK_EQ(c1.degen_refused - c0.degen_refused, scale == 0 && mode > 0 ? 1 : 0);
      CHECK_EQ(c1.degen_rays - c0.degen_rays, 0);
      if (scale == 0) {
        CHECK_EQ(c1.degen_cols - c0.degen_cols, 0);
        CHECK(lp.range_rejected() == (mode > 0));
      }
    }
  }
}

// A column that no basic variable blocks is a ray, not a step: the switch leaves it to MILP_LP_OPEN_RAY. And one whose row
// gives it an implied side has that measure already. Nothing is counted on either.
TEST(lp_ratio_degen_leaves_rays_and_implied_sides) {
  for (const bool ray : {true, false}) {
    ModelBuilder b;
    b.add_col("x", -two(-30), 0.0, kInf);
    b.add_col("z", 7.125, -2.0, 0.0);
    const Index r = b.add_row("r", ray ? -1.0 : -kInf, ray ? kInf : two(28));
    b.add_coef(r, 0, 1.0);
    b.add_coef(r, 1, 1.0);
    const Model m = b.build();
    for (const int mode : {0, 2}) {
      const Degen sw(mode);
      DualSimplex lp;
      load(&lp, m);
      const Counts c0 = counts();
      const LpStatus st = lp.solve(LpOptions());
      CHECK_EQ(since(c0).cols, 0);
      if (!ray) {
        CHECK(st == LpStatus::Optimal);
        CHECK_NEAR(lp.objective(), -14.25 - two(-30) * (two(28) + 2.0), 1e-5);
      }
    }
  }
}
