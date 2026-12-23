// The safe bound and a continuous objective (T-0776, MILP_SAFE_CONTOBJ, on by default since T-0896). A box is closed
// against the cutoff less 1e-9 relative, but DualSimplex::safe_objective trusted the LP's objective up to 1e-6 relative
// above its safe bound: a box whose optimum beats the incumbent by less than that was closed over it, and at a gap of 0
// or 1e-9 the answer was OPTIMAL at the worse point. With the switch the LP knows the gap asked, and a tenth of what
// OPTIMAL claims there is trusted, never less than the absolute gap (T-0896). test_safe_objint.cpp has the same for an
// integral objective.
// The models are T-0773's: two fuzz cases' structure (a free column f defined by an equation with coefficients of 1e8
// to 1e9 and a cost of about 1e-9), varied and shrunk to 5 columns. f stops at the wrong one of its propagated bounds,
// its reduced cost inside the dual tolerance, and a binary about 1e-7 off its bound pays for it.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "col_scale.hpp"
#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// MILP_SAFE_CONTOBJ set for the scope, then back to the environment.
struct ContobjMode {
  explicit ContobjMode(int mode) { DualSimplex::set_safe_contobj(mode); }
  ~ContobjMode() { DualSimplex::set_safe_contobj(-1); }
};

struct Case {
  const char* file;
  double opt;     // exact, by enumeration in rational arithmetic
  double second;  // the next best point's: the answer without the switch at the setting below
  bool presolve;  // the setting that is wrong without the switch (deterministic, one thread)
};
constexpr Case kCases[] = {{"t0776_mut3_201.mps", -53.58745700077822, -53.58745398964066, false},
                           {"t0776_mut1_511.mps", -132.80730974741692, -132.8073020930043, true}};

Model read_case(const Case& c) { return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file); }

SolveResult run(const Model& m, double gap, bool presolve, bool deterministic, int threads) {
  SolverParams p;
  p.presolve = presolve;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = deterministic;
  p.mip_rel_gap = gap;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return solve(m, p);
}

// min -50 y - 1.3e-8 f, y in [0, 1], f >= 0, f + y <= 99: the optimum y = 1, f = 98 is -50 - 1.274e-6. f's reduced
// cost is inside the dual tolerance, so the dual simplex stops at f = 0, an objective of -50; the row implies f's
// bound. 1.274e-6 is inside the old trust of 5e-5 and beyond what OPTIMAL claims at a gap of 0.
constexpr double kOpt = -50.0 - 98 * 1.3e-8;

void load(DualSimplex& lp) {
  const SparseMatrix a = SparseMatrix::from_triplets(2, 1, {0, 1}, {0, 0}, {1.0, 1.0});
  lp.load(a, {-50.0, -1.3e-8}, {0.0, 0.0}, {1.0, kInf}, {-kInf}, {99.0});
}

}  // namespace

// On by default since T-0896; MILP_SAFE_CONTOBJ=0 turns it off.
TEST(safe_contobj_default_on) {
  if (std::getenv("MILP_SAFE_CONTOBJ") != nullptr) return;
  CHECK(DualSimplex::safe_contobj_enabled());
  {
    const ContobjMode off(0);
    CHECK(!DualSimplex::safe_contobj_enabled());
  }
  CHECK(DualSimplex::safe_contobj_enabled());
}

// The tolerance: max(a tenth of max(abs, rel |z + offset|, prune min(|z|, |z + offset|)), abs, 4 eps |z|), and none
// where that is not narrower than the old trust of 1e-6 max(1, |z|). abs is at least 1e-6 in the search, so there is
// none for |z| <= 1 at any gap (T-0896: a tenth of abs alone, 1e-7, lost answers near an objective of 0).
TEST(safe_contobj_closing_tol) {
  DualSimplex lp;
  CHECK(!is_finite(lp.closing_tol(-50.0)));
  lp.set_closing_gap(1e-6, 0.0, 1e-9);  // a gap of 0
  for (const double z : {0.0, 0.05, -1.0}) CHECK(!is_finite(lp.closing_tol(z)));  // abs: the old trust
  CHECK_NEAR(lp.closing_tol(-50.0), 1e-6, 1e-15);
  CHECK_NEAR(lp.closing_tol(-1e6), 1e-4, 1e-12);  // the pruning margin's 1e-9
  const DualSimplex copy = lp;  // the workers' LPs are copies of the root's
  CHECK_NEAR(copy.closing_tol(-50.0), 1e-6, 1e-15);
  lp.set_closing_gap(1e-6, 1e-4, 1e-9);  // the default gap: the old rule
  for (const double z : {-1e9, -50.0, -1.0, 0.0, 0.05, 0.11, 2.0, 1e6}) CHECK(!is_finite(lp.closing_tol(z)));
  lp.set_closing_gap(1e-6, 1e-6, 1e-9);  // the benchmarks' 1e-6: abs up to |z| of 10, then a tenth of the gap
  CHECK(!is_finite(lp.closing_tol(-1.0)));
  CHECK_NEAR(lp.closing_tol(-5.0), 1e-6, 1e-15);
  CHECK_NEAR(lp.closing_tol(-50.0), 5e-6, 1e-15);
  lp.set_closing_gap(1e-6, 1e-3, 1e-9);  // a sub-MIP's
  for (const double z : {-1e9, -50.0, 0.011}) CHECK(!is_finite(lp.closing_tol(z)));
  lp.set_closing_gap(1.0, 0.0, 1e-9);  // an absolute gap of 1
  for (const double z : {-50.0, -1e6}) CHECK(!is_finite(lp.closing_tol(z)));
  CHECK_NEAR(lp.closing_tol(-1e7), 1.0, 1e-12);
  // A constant that cancels the objective: the gap is measured on what is left.
  lp.set_objective_offset(1e6 + 10.0);
  lp.set_closing_gap(1e-6, 1e-4, 1e-9);
  CHECK_NEAR(lp.closing_tol(-1e6), 1e-4, 1e-12);
  lp.set_closing_gap(1e-6, 0.0, 1e-9);
  CHECK_NEAR(lp.closing_tol(-1e6), 1e-6, 1e-15);
  // ... and one that cancels a large objective: no less than 4 roundings of it (more than abs above 1.1e9).
  lp.set_objective_offset(8e8 - 7.0);
  CHECK_NEAR(lp.closing_tol(-8e8), 1e-6, 1e-15);
  lp.set_objective_offset(4e9 - 7.0);
  CHECK_NEAR(lp.closing_tol(-4e9), 4.0 * 0x1p-52 * 4e9, 1e-18);
  lp.set_closing_margin(1e-6, 1e-13, 0.5);  // the integral objective's rule again
  CHECK_NEAR(lp.closing_tol(-1e9), 1e-5, 1e-13);
}

// The LP above. Without the margin, and with the default gap's, its objective of -50 is trusted (the control); with the
// margin of a gap of 0 safe_objective gives the LP as below it, and given before the solve the range repair moves f.
TEST(safe_contobj_lp) {
  const LpOptions opt;
  const double tau = opt.tol.dual_feas;
  DualSimplex lp;
  load(lp);
  const LpStatus st = lp.solve(opt);
  bool below = true;
  const double obj = lp.objective(), b = lp.safe_objective(tau, &below);
  std::printf("  no margin: %s, objective %.12g (optimum %.12g), safe objective %.12g below %d\n", to_string(st), obj,
              kOpt, b, static_cast<int>(below));
  CHECK(st == LpStatus::Optimal);
  if (obj > kOpt + 1e-6) {  // else the simplex moved f by itself, and there is nothing to show
    CHECK(!below);
    CHECK(b == obj);
    lp.set_closing_gap(1e-6, 1e-4, 1e-9);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    CHECK(lp.safe_objective(tau, &below) == obj);
    CHECK(!below);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    CHECK(c1.contobj_tight == c0.contobj_tight);
    CHECK(c1.contobj_below == c0.contobj_below);
    lp.set_closing_gap(1e-6, 0.0, 1e-9);
    const double b1 = lp.safe_objective(tau, &below);
    const DualSimplex::CheckCounts c2 = DualSimplex::check_counts();
    std::printf("  margin after the solve: safe objective %.12g below %d\n", b1, static_cast<int>(below));
    CHECK(below);
    CHECK(lp.safe_closing());
    CHECK(!lp.safe_rounding_only());
    CHECK(b1 <= kOpt + 1e-12);
    CHECK(b1 >= kOpt - 1e-6);
    CHECK(c2.contobj_tight > c1.contobj_tight);
    CHECK(c2.contobj_below == c1.contobj_below + 1);
    CHECK(c2.objint_below == c1.objint_below);  // MILP_SAFE_OBJINT's counts are its own
  }
  DualSimplex with;
  load(with);
  with.set_closing_gap(1e-6, 0.0, 1e-9);
  const LpStatus st2 = with.solve(opt);
  const double b2 = with.safe_objective(tau, &below);
  std::printf("  margin before it: %s, objective %.12g, safe objective %.12g below %d\n", to_string(st2),
              with.objective(), b2, static_cast<int>(below));
  CHECK(st2 == LpStatus::Optimal);
  CHECK(b2 <= kOpt + 1e-7);
  if (DualSimplex::range_repair_enabled()) {
    CHECK_NEAR(with.objective(), kOpt, 1e-7);
    CHECK(!below);
  }
}

// The control: without the switch each case ends OPTIMAL at its second best point at a gap of 0 and 1e-9, more than
// that gap above the optimum. If a change elsewhere cures one, it shows nothing any more: take another of T-0773's.
// Without MILP_LP_COL_SCALE: mut3_201's LPs have a tiny column, and scaled (the default since T-0771) they give the
// optimum with this switch off too; mut1_511 is wrong either way.
TEST(safe_contobj_cases_off) {
  const milp_test::ColScale unscaled(0);
  const ContobjMode off(0);
  for (const Case& c : kCases) {
    const Model m = read_case(c);
    for (const double gap : {0.0, 1e-9}) {
      const SolveResult r = run(m, gap, c.presolve, true, 1);
      std::printf("  %s, gap %g: %s, objective %.12g (optimum %.12g)\n", c.file, gap, to_string(r.status), r.objective,
                  c.opt);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, c.second, 1e-8);
    }
  }
}

// With it the answer is the optimum in every setting: presolve on and off, deterministic and default mode, one thread
// and four.
TEST(safe_contobj_cases_on) {
  const ContobjMode on(1);
  for (const Case& c : kCases) {
    const Model m = read_case(c);
    for (const double gap : {0.0, 1e-9}) {
      for (int setting = 0; setting < 8; ++setting) {
        const bool presolve = setting & 4, det = setting & 2;
        const int threads = setting & 1 ? 4 : 1;
        const SolveResult r = run(m, gap, presolve, det, threads);
        std::printf("  %s, gap %g, presolve %d, %s, %d threads: %s, objective %.12g (optimum %.12g), bound %.12g\n",
                    c.file, gap, static_cast<int>(presolve), det ? "deterministic" : "default", threads,
                    to_string(r.status), r.objective, c.opt, r.bound);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, c.opt, 1e-6);
        CHECK(r.bound <= c.opt + 1e-6);
      }
    }
  }
}

// At the default gap the switch does nothing here: no LP has a narrower margin, and the search is the same.
TEST(safe_contobj_default_gap) {
  for (const Case& c : kCases) {
    const Model m = read_case(c);
    SolveResult r[2];
    for (int k = 0; k < 2; ++k) {
      const ContobjMode mode(k);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      r[k] = run(m, SolverParams().mip_rel_gap, c.presolve, true, 1);
      CHECK(DualSimplex::check_counts().contobj_tight == c0.contobj_tight);
    }
    CHECK(r[0].status == r[1].status);
    CHECK(r[0].objective == r[1].objective);
    CHECK(r[0].stats.nodes == r[1].stats.nodes);
    CHECK(r[0].stats.lp_iterations == r[1].stats.lp_iterations);
    CHECK(r[0].stats.work == r[1].stats.work);
  }
}

// A constant of 2.4e8 that cancels the objective to -7.0065 (search fuzz, zerohalf 7760003 #1985): the safe bound is
// one ulp (3e-8 to 1.2e-7 on the way) below the LP's objective at every node. Trusted to a tenth of 1e-6 alone, each
// integral point was split until all its integers were fixed, 64225 nodes; with the floor of 4 eps |z| it closes (and
// with the floor of abs, T-0896's, which is the larger here).
TEST(safe_contobj_cancelled_objective) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0776_zerohalf1985.mps");
  SolveResult r[2];
  for (int k = 0; k < 2; ++k) {
    const ContobjMode mode(k);
    r[k] = run(m, 0.0, false, true, 1);
    std::printf("  switch %d: %s, objective %.12g, %lld nodes\n", k, to_string(r[k].status), r[k].objective,
                static_cast<long long>(r[k].stats.nodes));
    CHECK(r[k].status == Status::Optimal);
    CHECK(r[k].stats.nodes < 1000);
  }
  CHECK_NEAR(r[1].objective, r[0].objective, 1e-6);
}

// T-0896: ratio 11 #18450 (T-0699), exact unbounded: min 2^-41 x0 + 3.5e-10 x1 - 2^-24 x2, 768 x0 - x1 / 128 - 5/128 x2
// >= -896, x0 <= 64, x1 free, x2 >= 0. Its objective is near 0, so with a tenth of the absolute gap 1e-6 (T-0776's
// margin) the margin was 1e-7 at the default gap too, below the old trust of 1e-6, and the range repair priced by its
// tenth: the clean-up took x2 and then x1 itself and ended Unbounded, no repair; rejected, MILP_LP_OPEN_RAY's test at
// the old basis refused, the LP was Optimal and the answer OPTIMAL (both before the try below). Priced once more by the
// old trust, the clean-up stops after x2, within the margin, where the open-ray test proves the ray. Since the margin's
// floor at the absolute gap (T-0896) the search leaves this LP alone; the LP below is given that margin of 1e-7 by an
// absolute gap of 1e-7. Without the switch the search sets no margin and nothing is tried.
TEST(safe_contobj_repair_ray) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0699_ratio11_18450.mps");
  {
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    lp.set_closing_gap(1e-6, SolverParams().mip_rel_gap, 1e-9);  // the search's at the default gap: none here
    CHECK(!is_finite(lp.closing_tol(0.0)));
    lp.set_closing_gap(1e-7, SolverParams().mip_rel_gap, 1e-9);  // T-0776's margin here (the same for |z| < 0.01)
    CHECK_NEAR(lp.closing_tol(0.0), 1e-7, 1e-15);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = lp.solve(LpOptions());
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    std::printf("  LP with the margin: %s, %lld tried again, %lld repaired\n", to_string(st),
                c1.contobj_coarse - c0.contobj_coarse, c1.contobj_coarse_ok - c0.contobj_coarse_ok);
    CHECK(st == LpStatus::Unbounded);
    CHECK_EQ(c1.contobj_coarse - c0.contobj_coarse, 1);
    CHECK_EQ(c1.contobj_coarse_ok - c0.contobj_coarse_ok, 1);
  }
  for (int k = 0; k < 2; ++k) {
    const ContobjMode mode(k);
    for (const bool presolve : {false, true}) {
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const SolveResult r = run(m, SolverParams().mip_rel_gap, presolve, true, 1);
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      std::printf("  switch %d, presolve %d: %s, %lld tried again\n", k, static_cast<int>(presolve),
                  to_string(r.status), c1.contobj_coarse - c0.contobj_coarse);
      CHECK(r.status == Status::Unbounded);
      CHECK_EQ(c1.contobj_coarse - c0.contobj_coarse, 0);
    }
  }
}

// T-0896: adversary ratio 766 #5222, exact unbounded: X0 free at cost 2^-24 per unit, its row R0 (96 X0 + ... <= 4)
// lets it go down. The solve stops at -4 with X0 nonbasic and an excess of 3.9e-6, inside the old trust of 4e-6, where
// MILP_LP_OPEN_RAY's test proves the ray. With the switch at --gap 1e-6 (and 0) the margin is the absolute gap, 1e-6:
// the range repair fired, its clean-up moved to -4.0333 where X0 is no candidate, and the answer was OPTIMAL. Now the
// test comes first, at the basis the solve stopped at. At the default gap the margin is the old trust: nothing tried.
TEST(safe_contobj_ray_before_repair) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0896_ratio766_5222.mps");
  {
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    lp.set_closing_gap(1e-6, 1e-6, 1e-9);  // the search's at --gap 1e-6
    CHECK_NEAR(lp.closing_tol(-4.0), 1e-6, 1e-15);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = lp.solve(LpOptions());
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    std::printf("  LP with the margin: %s, %lld rays before a repair, %lld repairs fired\n", to_string(st),
                c1.contobj_ray - c0.contobj_ray, c1.contobj_fired - c0.contobj_fired);
    CHECK(st == LpStatus::Unbounded);
    CHECK_EQ(c1.contobj_ray - c0.contobj_ray, 1);
    CHECK_EQ(c1.contobj_fired - c0.contobj_fired, 0);
  }
  for (const double gap : {1e-4, 1e-5, 1e-6, 1e-9, 0.0}) {
    for (const bool presolve : {false, true}) {
      for (int k = 0; k < 2; ++k) {
        const ContobjMode mode(k);
        const SolveResult r = run(m, gap, presolve, true, 1);
        std::printf("  gap %g, presolve %d, switch %d: %s %.10g\n", gap, static_cast<int>(presolve), k,
                    to_string(r.status), r.objective);
        CHECK(r.status == Status::Unbounded);
      }
    }
  }
}

// T-0896: models whose objective is near 0, where a margin of a tenth of the absolute gap (1e-7) lost the answer at
// every gap; with the floor at the absolute gap the switch changes neither, at any gap. The outer approximations
// t0788_4410_241 and t0788_5521_151 (optimum 0; MILP_MIQP_OA=1 and the default) went OPTIMAL -> NUMERIC at gaps 1e-4 to
// 0; 5521_151 at gap 0 is NUMERIC without the switch too, so there only the two must agree. With the floor they went
// NUMERIC again without FMA (Linux; A-0097): c^T x is -169 and -451.6, cancelled by the constant, so the margin was the
// absolute gap against the old trust's 1e-6 |c^T x|, and the leaves it led to were dropped. The margin is now for linear
// models only: the switch's margin is not set on their LPs (no closing_tol, contobj_tight unmoved). T-0697's #154
// (optimum -0.000511, MILP_LP_DUAL_FLOOR_REL on) answered -0.000305 at gap 0 without presolve.
TEST(safe_contobj_near_zero_objective) {
  const std::string dir = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/";
  const double gaps[] = {1e-4, 1e-5, 1e-6, 1e-9, 0.0};
  for (const char* oa : {"1", static_cast<const char*>(nullptr)}) {
    milp_test::ScopedEnv env("MILP_MIQP_OA", oa);
    env.set("MILP_OA_EXACT", nullptr);
    for (const char* file : {"t0788_4410_241.mps", "t0788_5521_151.mps"}) {
      const Model m = read_mps(dir + file);
      for (const double gap : gaps) {
        SolveResult r[2];
        for (int k = 0; k < 2; ++k) {
          const ContobjMode mode(k);
          const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
          r[k] = run(m, gap, true, true, 1);
          CHECK_EQ(DualSimplex::check_counts().contobj_tight - c0.contobj_tight, 0);
        }
        std::printf("  %s, MILP_MIQP_OA %s, gap %g: off %s %.6g, on %s %.6g\n", file, oa ? oa : "unset", gap,
                    to_string(r[0].status), r[0].objective, to_string(r[1].status), r[1].objective);
        CHECK(r[1].status == r[0].status);
        if (gap == 0.0 && std::string(file) == "t0788_5521_151.mps") continue;
        for (const SolveResult& x : r) {
          CHECK(x.status == Status::Optimal);
          CHECK_NEAR(x.objective, 0.0, 1e-7);
        }
      }
    }
  }
  struct DualFloor {
    DualFloor() { DualSimplex::set_dual_floor(1), DualSimplex::set_ratio_range(2), DualSimplex::set_safe_hidden(1); }
    ~DualFloor() { DualSimplex::set_dual_floor(-1), DualSimplex::set_ratio_range(-1), DualSimplex::set_safe_hidden(-1); }
  } floor;
  const Model m = read_mps(dir + "t0697_case154.mps");
  for (const double gap : gaps) {
    for (const bool presolve : {false, true}) {
      for (int k = 0; k < 2; ++k) {
        const ContobjMode mode(k);
        const SolveResult r = run(m, gap, presolve, true, 1);
        std::printf("  t0697_case154, gap %g, presolve %d, switch %d: %s %.12g\n", gap, static_cast<int>(presolve), k,
                    to_string(r.status), r.objective);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, -0.0005111694267774941, 1e-6);
      }
    }
  }
}
