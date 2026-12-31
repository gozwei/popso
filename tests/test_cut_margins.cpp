// T-0188: two cut rules for models whose columns sit at 1e8 to 1e9 (shifted integer and affine columns), both found by
// the search fuzz (T-0187). Both are on by default (MILP_TMIR_DROPVAL since T-0188, at 2 since T-0771, MILP_IMPLBD_MARGIN
// since T-0287; =0 restores the old code); each test sets its rule off and on through its override, so they hold
// whatever the environment says.
// - MILP_TMIR_DROPVAL (mir.cpp, separate_tableau): the tableau c-MIR's base row left out an entry below the row's
//   rounding level (1e-4 x 1e-11 max |t|) whose relaxing-side bound is infinite. Implied 1780003 #9434: the logical of
//   a row with rhs -5.0255e8 sits at 5.0255e8 with t = -4.03e-14, a term of -2.0e-5 that the base inequality lost; the
//   node cuts built on it closed the node holding the optimum, OPTIMAL -11050.48 against the planted -17516.45. At 1 the
//   entry is left out only when |t_j| max(1, |x_j|) <= 1e-9, at 2 (T-0763, test_cut_frac.cpp) never.
// - MILP_IMPLBD_MARGIN (implied.cpp and CutData::build's implied variable-bound store): s_v = b - rest - ay v is a
//   difference of numbers of 2e9 whose rounding, divided by |ax| = 1.5e-8, moved the bound past the optimum, tight on
//   the row. Implied 1110003 #9797: row im1 (-0.00093 y0 - 5 v1 + 4 v2 - 1.5366e-8 x1 <= -1.6e9) implied
//   x1 >= -104654.899 at y0 = 0 where the optimum has x1 = -104663.195. On, s_v is relaxed outward by its rounding
//   error bound 2.3e-16 (len + 2) (|b| + sum |a_k bnd_k|) before the division.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "fuzz_limit.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

std::string regression_file(const char* name) { return std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name; }

// A point as the search fuzz writes it (MILP_DEBUG_SOL's format: one value per line).
std::vector<double> read_point(const std::string& file) {
  std::ifstream in(file);
  std::vector<double> x;
  double v;
  while (in >> v) x.push_back(v);
  return x;
}

// Sets both switches for the scope (0 off, 1 on), then back to the environment.
struct Switches {
  Switches(int dropval, int margin) {
    set_tmir_dropval(dropval);
    set_implbd_margin(margin);
  }
  ~Switches() {
    set_tmir_dropval(-1);
    set_implbd_margin(-1);
  }
};

bool binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }

}  // namespace

// The implications of #9797 at its planted optimum x*: the variable-bound store's bounds on binaries and the cuts
// implbd separates at x* (each one violated there by more than 1e-6). Off: both hold x1 >= -104654.899 + ... y0, 8.3
// units past x*. On: none violated, and the store still has bounds on binaries (the margin, 287 units on x1, keeps
// them tighter than the columns' own bounds).
TEST(cuts_implbd_margin_implied9797) {
  const Model m = read_mps(regression_file("t0188_implied9797.mps"));
  const std::vector<double> xs = read_point(regression_file("t0188_implied9797.sol"));
  MipProblem p;
  CHECK(MipProblem::from_model(m, &p));
  if (!CHECK_EQ(static_cast<Index>(xs.size()), p.num_cols())) return;
  for (int mode = 0; mode < 2; ++mode) {
    Switches sw(0, mode);
    CutData d;
    d.build(p);
    int stored = 0, store_violated = 0;
    for (Index j = 0; j < p.num_cols(); ++j) {
      for (int side = 0; side < 2; ++side) {
        for (const VarBound& vb : side ? d.vlb[j] : d.vub[j]) {
          if (!binary(p, vb.y)) continue;
          ++stored;
          const double bound = vb.constant + vb.coef * xs[vb.y];
          const double viol = side ? bound - xs[j] : xs[j] - bound;
          if (viol > 1e-6) ++store_violated;
        }
      }
    }
    const auto sep = make_implied_bound_separator();
    DualSimplex lp;  // (implbd reads no LP)
    std::vector<double> xv = xs;
    xv.resize(static_cast<size_t>(p.num_cols() + p.num_rows()), 0.0);
    const SepaContext ctx{p, lp, xv.data(), p.num_rows(), d};
    std::vector<Cut> out;
    sep->separate(ctx, out);
    double worst = 0.0;
    for (const Cut& c : out) worst = std::max(worst, c.activity(xs.data()) - c.rhs);
    std::printf("  MILP_IMPLBD_MARGIN %d: %d stored bounds on binaries, %d violated at x*; %zu implbd cuts violated at x* "
                "(largest %.3g)\n",
                mode, stored, store_violated, out.size(), worst);
    if (mode == 0) {
      CHECK(store_violated > 0);
      CHECK(!out.empty());
    } else {
      CHECK(stored > 0);
      CHECK_EQ(store_violated, 0);
      CHECK(out.empty());
    }
  }
}

// #9434 solved as the search fuzz solves it (no presolve, one thread, deterministic, 20000 nodes, the fuzz's helper
// budgets), MILP_IMPLBD_MARGIN off (on, the search takes another path and also ends right). Off: OPTIMAL -11050.48.
// On: OPTIMAL at the planted optimum (within the gap), the bound never above it.
TEST(cuts_tmir_dropval_implied9434) {
  const Model m = read_mps(regression_file("t0188_implied9434.mps"));
  const double planted = -17516.451247;
  milp_test::ScopedEnv budget;
  if (!std::getenv("MILP_FJ_FIRST_RELEASE")) budget.set("MILP_FJ_FIRST_RELEASE", "1e5");
  if (!std::getenv("MILP_CDS_FIRST")) budget.set("MILP_CDS_FIRST", "1e6");
  for (int mode = 0; mode < 2; ++mode) {
    Switches sw(mode, 0);
    SolverParams prm;
    prm.verbosity = 0;
    prm.threads = 1;
    prm.presolve = false;
    prm.node_limit = 20000;
    prm.deterministic = true;
    prm.time_limit = 60.0;
    prm.mem_limit_mb = milp_test::kTestMemLimitMb;
    const SolveResult r = solve(m, prm);
    std::printf("  MILP_TMIR_DROPVAL %d: %s, objective %.10g, bound %.10g (planted %.10g)\n", mode, to_string(r.status),
                r.objective, r.bound, planted);
    if (mode == 0) continue;
    const double tol = 1e-6 * std::max(1.0, std::abs(planted));
    CHECK(r.status == Status::Optimal);
    CHECK(r.objective <= planted + std::max(tol, prm.mip_rel_gap * std::abs(planted)));
    CHECK(r.bound <= planted + tol);
  }
}

// T-0346, MILP_GMI_ROUND (gomory.cpp; on by default since T-0355, read on every call): T-0240's c11644 presolved model
// (t0346_gmi_round_pre1.mps: 5 rows, 7 columns, c5 at 1.06e9, binary c4). The root GMI cut from c4's tableau row
// (row r2) passes exactly through the optimum. Its side is a sum of two terms of 5.98e11 that cancel, and it came out
// 4.16e-5 too large: the cut caps c6 4.2e-8 below its bound and the root bound rises to 0.1308703 (T-0344; main
// answers 0.1307171859 since MILP_LP_REFINE=1). On, the side is relaxed by its computed rounding error (4.17e-5)
// and the answer is the optimum 0.1306270262, without presolve (as the fuzz solves) and with it. Mode 2 is the
// default (the variable unset), which must be on. Off is printed only.
TEST(cuts_gmi_round_t0344_pre1) {
  const Model m = read_mps(regression_file("t0346_gmi_round_pre1.mps"));
  const double optimum = 0.13062702620667666;  // the optimum's point evaluated in exact arithmetic
  for (int mode = 0; mode < 3; ++mode) {
    milp_test::ScopedEnv env("MILP_GMI_ROUND", mode == 0 ? "0" : mode == 1 ? "1" : nullptr);
    for (const bool presolve : {false, true}) {
      SolverParams prm;
      prm.verbosity = 0;
      prm.threads = 1;
      prm.presolve = presolve;
      prm.deterministic = true;
      prm.time_limit = 60.0;
      prm.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, prm);
      std::printf("  MILP_GMI_ROUND %d, presolve %d: %s, objective %.10g, bound %.10g (optimum %.10g)\n", mode,
                  presolve ? 1 : 0, to_string(r.status), r.objective, r.bound, optimum);
      if (mode == 0) continue;
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, optimum, 1e-8);
      CHECK(r.bound <= optimum + 1e-8);
    }
  }
}

// T-0415, MILP_TMIR_EXACT (mir.cpp, separate_tableau and round_cut; on by default): the presolve fuzz's
// scaled_near_parallel 4120001 #11540 (6 rows, 11 integer columns; r1 at 1.2e10 and its near-parallel twin r2 at
// 7.6e10, both tight at the optimum). The tableau c-MIR cut of b0's row was violated at the optimum by 0.087 (the
// LP's entry of p5, a column at 2.68e8, off by 4.4e-11, and the cut's own rounding: terms of 5.2e14 on its side, a
// residue of 2^-29 on p5's coefficient), and the search answered -156.19 (deterministic) / -153.17 for -157.19. On,
// the answer is the optimum (presolve on as the CLI solves, off as the fuzz's other arm). Off is printed only. The
// path is the arithmetic of one platform (macOS arm64, where the fuzz found it and the gate runs) and is pinned there:
// on Linux x86-64 (gcc, gcc with FMA, clang) the presolved solve stops NUMERIC in both modes (objective the optimum,
// bound -157.95 below it), so there an on solve passes as OPTIMAL or as a NUMERIC stop that is not wrong (its bound
// at most the optimum) and says which. Every on solve: an OPTIMAL objective within the gap of the optimum, a bound
// at most the optimum.
TEST(cuts_tmir_exact_near_parallel11540) {
#if defined(__APPLE__) && defined(__aarch64__)
  constexpr bool pinned = true;
#else
  constexpr bool pinned = false;
#endif
  const Model m = read_mps(regression_file("t0415_near_parallel11540.mps"));
  const double optimum = -157.18596979478352;  // the optimum's point evaluated in exact arithmetic
  for (int mode = 0; mode < 2; ++mode) {
    set_tmir_exact(mode);
    for (const bool presolve : {true, false}) {
      SolverParams prm;
      prm.verbosity = 0;
      prm.threads = 1;
      prm.presolve = presolve;
      prm.deterministic = true;
      prm.time_limit = 60.0;
      prm.mem_limit_mb = milp_test::kTestMemLimitMb;
      const SolveResult r = solve(m, prm);
      std::printf("  MILP_TMIR_EXACT %d, presolve %d: %s, objective %.10g, bound %.10g (optimum %.10g)\n", mode,
                  presolve ? 1 : 0, to_string(r.status), r.objective, r.bound, optimum);
      if (mode == 0) continue;
      const double tol = 1e-6 * std::max(1.0, std::abs(optimum));
      if (pinned || r.status != Status::NumericalError) {
        CHECK(r.status == Status::Optimal);
        CHECK(r.objective <= optimum + std::max(tol, prm.mip_rel_gap * std::abs(optimum)));
      } else {
        std::printf("    (not pinned on this platform: a NUMERIC stop, not wrong if its bound is at most the optimum)\n");
      }
      CHECK(r.bound <= optimum + tol);
    }
  }
  set_tmir_exact(-1);
}

// T-0430, the same fault: the presolve fuzz's scaled_near_parallel 4280002 #436 (rows r1 at 6.7e9 and its
// near-parallel twin r2 at 3.8e10). A node's tableau c-MIR cut was violated at the optimum by 0.136, and the search
// called the model INFEASIBLE in every mode. On, the answer is the optimum. Off is printed only. Pinned to macOS
// arm64 as the test above: on Linux x86-64 (gcc, gcc with FMA, clang) no solve finishes, on or off, with or without
// presolve (60 s each; the incumbent is the optimum), so elsewhere only on is run, to a node limit, and passes where
// it is not wrong: OPTIMAL at the optimum, or stopped with a bound at most the optimum. INFEASIBLE never passes.
// The status is the search's: the returned point misses r5 by 4.3e-5 (a term of 4.7e13), and the answer check
// (MILP_ANSWER_EXACT, on by default since T-0670) makes the OPTIMAL a NUMERIC.
// MILP_BLOCK_SPLIT (on by default since T-1289) is held off: the presolved model falls into two blocks, and the first (5
// columns, terms of 4.7e13) does not close as a model of its own; the test is about the cut in the search of the whole.
TEST(cuts_tmir_exact_near_parallel436) {
  const milp_test::ScopedEnv whole("MILP_BLOCK_SPLIT", "0");
#if defined(__APPLE__) && defined(__aarch64__)
  constexpr bool pinned = true;
#else
  constexpr bool pinned = false;
#endif
  const Model m = read_mps(regression_file("t0430_near_parallel436.mps"));
  const double optimum = -104.94433382701584;  // SCIP in exact arithmetic
  for (int mode = pinned ? 0 : 1; mode < 2; ++mode) {
    set_tmir_exact(mode);
    for (const bool presolve : {true, false}) {
      SolverParams prm;
      prm.verbosity = 0;
      prm.threads = 1;
      prm.presolve = presolve;
      prm.deterministic = true;
      prm.time_limit = 60.0;
      prm.mem_limit_mb = milp_test::kTestMemLimitMb;
      if (!pinned) prm.node_limit = 20000;
      bool checked = false;
      const SolveResult r = milp_test::solve_unchecked(m, prm, &checked);
      std::printf("  MILP_TMIR_EXACT %d, presolve %d: %s%s, objective %.10g, bound %.10g (optimum %.10g)\n", mode,
                  presolve ? 1 : 0, to_string(r.status), checked ? " (NUMERIC by the answer check)" : "", r.objective,
                  r.bound, optimum);
      if (mode == 0) continue;
      const double tol = 1e-6 * std::max(1.0, std::abs(optimum));
      const bool stopped = r.status == Status::NumericalError || r.status == Status::NodeLimit ||
                           r.status == Status::TimeLimit;
      if (pinned || !stopped) {
        CHECK(r.status == Status::Optimal);
        CHECK(r.objective <= optimum + std::max(tol, prm.mip_rel_gap * std::abs(optimum)));
      } else {
        std::printf("    (not pinned on this platform: stopped, not wrong if its bound is at most the optimum)\n");
      }
      CHECK(r.bound <= optimum + tol);
    }
  }
  set_tmir_exact(-1);
}

// T-0548, MILP_GMI_REAGG (gomory.cpp; 3 by default since T-0576): the search fuzz's scaled_near_parallel 1430006 #1365
// (3 rows, 7 integer columns; p4 and q5 with terms of 3.5e13 in the near-parallel rows r1 and r2). The root GMI cut
// of y6's tableau row was built from p4's entry 2.98605e-8, whose exact value is 2.98023e-8 (two terms of 3.5e5
// cancelling): times p4's bound 1.04e8 that moved beta by 6e-3, and the cut p4 >= -100461398 cut off the optimum
// (p4 = -100657568). Off (0, the default of v0.17.0 and v0.17.1), deterministic with 2 and 4 threads, the answer is
// OPTIMAL -9.20901074 (1 thread: no answer in 20 s). With the switch (1: every row recomputed from its multipliers,
// 3: the rows whose error the cut's margin does not cover) the answer is the optimum, with and without presolve, at
// 2 and 4 threads; -1 is the default (3 unless MILP_GMI_REAGG is set). Off is printed only (to a node limit). The
// status is the search's: the returned point misses r1 and r2 by up to 0.0054 (a term of 3.5e13), and the answer check
// (MILP_ANSWER_EXACT, on by default since T-0670) makes the OPTIMAL a NUMERIC.
TEST(cuts_gmi_reagg_near_parallel1365) {
  const Model m = read_mps_string(
      "NAME near_parallel1365\nROWS\n N OBJ\n L r0\n E r1\n L r2\nCOLUMNS\n"
      " M0 'MARKER' 'INTORG'\n"
      " s0 r0 1\n s0 r1 2\n s0 r2 -2\n s1 r0 2\n s1 r1 2\n s1 r2 -2\n s2 r0 2\n s2 r1 2\n s2 r2 -2\n"
      " s3 r0 1\n s3 r1 2\n s3 r2 -2\n p4 r1 -349047.9999999702\n p4 r2 349048\n q5 r1 -349048\n q5 r2 349048\n"
      " y6 OBJ -4.604505370060949\n y6 r2 1\n M1 'MARKER' 'INTEND'\n"
      "RHS\n RHS r0 8069\n RHS r1 -4000075566.9998293\n RHS r2 4000075567\n"
      "BOUNDS\n UP BND s0 5\n LO BND s1 805\n UP BND s1 808\n UP BND s2 1\n LO BND s3 6445\n UP BND s3 6449\n"
      " LO BND p4 -104395615\n UP BND p4 5730\n LO BND q5 5730\n UP BND q5 104407075\n UP BND y6 7\nENDATA\n");
  // MILP_OBJ_STEP (on by default since T-1317) closes the root before y6's row is asked
  const milp_test::ScopedObjStep step_off(0);
  // The optimum's point s = (0, 808, 1, 6449), p4 = -100657568, q5 = 100669028, y6 = 3.
  const double optimum = -13.813516110182847;
  // The default (T-0576): 3 when the environment does not set the switch.
  const char* env = std::getenv("MILP_GMI_REAGG");
  set_gmi_reagg(-1);
  if (!env || !*env) CHECK(gmi_reagg_mode() == 3);
  for (const int set : {-1, 0, 1, 3}) {
    set_gmi_reagg(set);
    const int mode = gmi_reagg_mode();
    for (const int threads : {2, 4}) {
      for (const bool presolve : {true, false}) {
        SolverParams prm;
        prm.verbosity = 0;
        prm.threads = threads;
        prm.presolve = presolve;
        prm.deterministic = true;
        prm.time_limit = 60.0;
        prm.mem_limit_mb = milp_test::kTestMemLimitMb;
        if (mode == 0) prm.node_limit = 2000;
        const SepaCounts g0 = gmi_reagg_process_counts();
        bool checked = false;
        const SolveResult r = milp_test::solve_unchecked(m, prm, &checked);
        const SepaCounts g1 = gmi_reagg_process_counts();
        std::printf("  MILP_GMI_REAGG %d%s, %d threads, presolve %d: %s%s, objective %.10g, bound %.10g (optimum "
                    "%.10g); rows %lld, replaced %lld\n", mode, set < 0 ? " (default)" : "", threads,
                    presolve ? 1 : 0, to_string(r.status), checked ? " (NUMERIC by the answer check)" : "",
                    r.objective, r.bound, optimum, g1.gmi_rows - g0.gmi_rows, g1.gmi_replaced - g0.gmi_replaced);
        // The whole solve's count (gmi_reagg_process_counts): none off; with the switch, y6's row at least.
        CHECK(mode == 0 ? g1.gmi_rows == g0.gmi_rows : g1.gmi_replaced > g0.gmi_replaced);
        if (mode == 0) continue;
        const double tol = 1e-6 * std::max(1.0, std::abs(optimum));
        CHECK(r.status == Status::Optimal);
        CHECK(std::abs(r.objective - optimum) <= std::max(tol, prm.mip_rel_gap * std::abs(optimum)));
        CHECK(r.bound <= optimum + tol);
      }
    }
  }
  set_gmi_reagg(-1);
}
