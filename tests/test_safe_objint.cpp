// The safe bound and an integral objective (T-0458, MILP_SAFE_OBJINT, on by default since T-0490). The integral rule
// closes a node whose bound is above the next better integer by more than 1e-6 absolute (objint_margin). The bound is
// DualSimplex::safe_objective's, which trusted the LP's objective up to 1e-6 relative above the safe bound, and the
// range repair that would lower such an objective started at the same tolerance: at an objective of -10 an excess of
// 1.3e-6, below both, closed the root over the optimum. With the switch the LP knows the margin and both take a tenth
// of it where that is smaller.
// The cases are the search fuzz's conflict 2305001 and 2305002 (T-0457: #2041, #5968, #8936, #9221, #10562), as they
// are (no presolve). In all of them a free column's reduced cost of about 1e-8, inside the dual tolerance, times the
// range a row implies (98 in #2041) is the excess. Off, they are wrong where no heuristic finds the optimum before the
// root closes: at the defaults #2041 only (-9), with MILP_LMIP=0 in the environment (read once per process) all five,
// each one above its optimum.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// MILP_SAFE_OBJINT set for the scope, then back to the environment.
struct ObjintMode {
  explicit ObjintMode(int mode) { DualSimplex::set_safe_objint(mode); }
  ~ObjintMode() { DualSimplex::set_safe_objint(-1); }
};

struct Case {
  const char* file;
  double opt;
};
// The planted optima, as the solver proves them with presolve.
constexpr Case kCases[] = {{"t0458_conflict2041.mps", -10.0},
                           {"t0458_conflict5968.mps", -9.0},
                           {"t0458_conflict8936.mps", -6.0},
                           {"t0458_conflict9221.mps", -13.0},
                           {"t0458_conflict10562.mps", -17.0}};

// min -10 y - 1.3e-8 f, y in [0, 1], f >= 0, f + y <= 99: the optimum y = 1, f = 98 is -10 - 1.274e-6. f's reduced
// cost is inside the dual tolerance, so the dual simplex stops at f = 0, an objective of -10; the row implies f's
// bound.
constexpr double kOpt = -10.0 - 98 * 1.3e-8;

void load(DualSimplex& lp) {
  const SparseMatrix a = SparseMatrix::from_triplets(2, 1, {0, 1}, {0, 0}, {1.0, 1.0});
  lp.load(a, {-10.0, -1.3e-8}, {0.0, 0.0}, {1.0, kInf}, {-kInf}, {99.0});
}

}  // namespace

// The default: on when the environment does not set MILP_SAFE_OBJINT (since T-0490; read once per process).
TEST(safe_objint_default_on) {
  if (std::getenv("MILP_SAFE_OBJINT") != nullptr) return;
  CHECK(DualSimplex::safe_objint_enabled());
  DualSimplex::set_safe_objint(0);
  CHECK(!DualSimplex::safe_objint_enabled());
  DualSimplex::set_safe_objint(1);
  CHECK(DualSimplex::safe_objint_enabled());
  DualSimplex::set_safe_objint(-1);
  CHECK(DualSimplex::safe_objint_enabled());
}

// The margin's tolerance: none without a margin; a tenth of max(abs, rel |z|); none again beyond max.
TEST(safe_objint_closing_tol) {
  DualSimplex lp;
  CHECK(!is_finite(lp.closing_tol(0.0)));
  CHECK(!is_finite(lp.closing_tol(1e9)));
  lp.set_closing_margin(1e-6, 1e-13, 0.5);
  CHECK_NEAR(lp.closing_tol(0.0), 1e-7, 1e-15);
  CHECK_NEAR(lp.closing_tol(-1e6), 1e-7, 1e-15);
  CHECK_NEAR(lp.closing_tol(-1e9), 1e-5, 1e-13);
  CHECK(!is_finite(lp.closing_tol(1e13)));
  const DualSimplex copy = lp;  // the workers' LPs are copies of the root's
  CHECK_NEAR(copy.closing_tol(0.0), 1e-7, 1e-15);
  lp.set_closing_margin(1e-6, 0.0, kInf);  // MILP_OBJINT_MARGIN=0: 1e-6 at every scale
  CHECK_NEAR(lp.closing_tol(1e13), 1e-7, 1e-15);
}

// The LP above. Without a margin it stays at -10, trusted. With one given after the solve safe_objective gives the LP
// as below its objective; with one given before it the range repair moves f.
TEST(safe_objint_lp) {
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
    lp.set_closing_margin(1e-6, 1e-13, 0.5);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const double b1 = lp.safe_objective(tau, &below);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    std::printf("  margin after the solve: safe objective %.12g below %d\n", b1, static_cast<int>(below));
    CHECK(below);
    CHECK(b1 <= kOpt + 1e-12);
    CHECK(b1 >= kOpt - 1e-6);
    CHECK(c1.objint_below == c0.objint_below + 1);
    CHECK(c1.objint_round == c0.objint_round);
    CHECK(!lp.safe_rounding_only());      // f's excess: no reduced-cost fixing from this LP
    CHECK(lp.safe_objective(tau) == b1);  // the flag may be left out
  }
  DualSimplex with;
  load(with);
  with.set_closing_margin(1e-6, 1e-13, 0.5);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  const LpStatus st2 = with.solve(opt);
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  const double b2 = with.safe_objective(tau, &below);
  std::printf("  margin before it: %s, objective %.12g, safe objective %.12g below %d, %lld repairs, %lld fired by the"
              " margin\n",
              to_string(st2), with.objective(), b2, static_cast<int>(below), c1.range_repaired - c0.range_repaired,
              c1.objint_fired - c0.objint_fired);
  CHECK(st2 == LpStatus::Optimal);
  CHECK(b2 <= kOpt + 1e-7);
  if (DualSimplex::range_repair_enabled()) {
    CHECK_NEAR(with.objective(), kOpt, 1e-7);
    CHECK(!below);
  }
}

// Below by the safe bound's rounding term alone: min 3 x + 5 z, x + z >= 7e5, exact at 2.1e6, whose rounding term is
// above the tolerance of a margin of 1e-12 (as large objectives' is above the usual one's). The value is the safe
// bound; safe_rounding_only says that reduced costs may be added to it, and is the last call's.
TEST(safe_objint_rounding_only) {
  if (!DualSimplex::safe_bound_enabled()) return;
  const LpOptions opt;
  const double tau = opt.tol.dual_feas, z = 2.1e6;
  DualSimplex lp;
  const SparseMatrix a = SparseMatrix::from_triplets(2, 1, {0, 1}, {0, 0}, {1.0, 1.0});
  lp.load(a, {3.0, 5.0}, {0.0, 0.0}, {kInf, kInf}, {7e5}, {kInf});
  CHECK(lp.solve(opt) == LpStatus::Optimal);
  CHECK_NEAR(lp.objective(), z, 1e-9);
  bool below = true;
  for (const double abs : {0.0, 1e-6}) {  // no margin, and one far above the rounding
    lp.set_closing_margin(abs, 0.0, kInf);
    CHECK(lp.safe_objective(tau, &below) == lp.objective());
    CHECK(!below);
    CHECK(!lp.safe_rounding_only());
  }
  lp.set_closing_margin(1e-12, 0.0, kInf);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  const double b = lp.safe_objective(tau, &below);
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  CHECK(below);
  CHECK(lp.safe_rounding_only());
  CHECK(b < z);
  CHECK(b > z - 1e-6);
  CHECK(lp.safe_uncarried() == b);  // the cut loop's reduced-cost fixing counts from this one
  CHECK(c1.objint_round == c0.objint_round + 1);
  lp.set_closing_margin(1e-6, 0.0, kInf);
  lp.safe_objective(tau, &below);
  CHECK(!below);
  CHECK(!lp.safe_rounding_only());
}

// What the closing rule needs of every LP with a margin: the value safe_objective gives is at most a tenth of it above
// the safe bound. The five cases' root relaxations (the simplex stops 1.8e-6 to 6.8e-6 above it on three of them).
TEST(safe_objint_roots) {
  const LpOptions opt;
  for (const Case& c : kCases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    for (const bool margin : {false, true}) {
      DualSimplex lp;
      lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
      lp.set_objective_offset(m.obj_offset);
      if (margin) lp.set_closing_margin(1e-6, 1e-13, 0.5);
      const LpStatus st = lp.solve(opt);
      bool below = false;
      const double b = lp.safe_objective(opt.tol.dual_feas, &below);
      const double sb = lp.safe_bound(lp.row_duals(), opt.tol.dual_feas);
      std::printf("  %s, margin %d: %s, objective %.12g, safe bound %.3g below it, safe objective %.3g above that\n",
                  c.file, static_cast<int>(margin), to_string(st), lp.objective(), lp.objective() - sb, b - sb);
      CHECK(st == LpStatus::Optimal);
      CHECK(b <= lp.objective());
      if (margin) CHECK(b - sb <= lp.closing_tol(lp.objective()) + 1e-12);
    }
  }
}

// The cases with the switch on, without presolve: the fuzz's settings and the default mode, one thread and four. The
// answer is the optimum; #9221 alone may also end without a proof (NUMERIC, never beyond the optimum): its LPs meet
// infeasibility proofs that do not verify, and a root stopped on one is dropped (T-0457; seen only when the cut rounds
// stop early on the unsupported objective, which the switch prevents).
TEST(safe_objint_cases_mip) {
  const ObjintMode on(1);
  for (const Case& c : kCases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    for (int setting = 0; setting < 4; ++setting) {
      SolverParams p;
      p.presolve = false;
      p.verbosity = 0;
      p.threads = setting % 2 == 1 ? 4 : 1;
      p.deterministic = setting >= 2;
      p.mip_rel_gap = 0.0;
      p.time_limit = 60.0;
      p.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, p);
      std::printf("  %s, %s, %d threads: %s, objective %.12g (optimum %.12g), bound %.12g\n", c.file,
                  p.deterministic ? "deterministic" : "default", p.threads, to_string(r.status), r.objective, c.opt,
                  r.bound);
      CHECK(r.bound <= c.opt + 1e-6);
      if (c.opt == -13.0 && r.status == Status::NumericalError) continue;
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, c.opt, 1e-6);
    }
  }
}
