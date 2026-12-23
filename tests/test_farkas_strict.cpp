// A Farkas ray that is a proof only while a column without a bound stays near its value (T-0428, MILP_FARKAS_STRICT,
// on by default since T-0473). Off, the Farkas check charges a ray's entry r_j within its tolerance on a column's
// infinite side at |r_j| times the column's current value; a point with the column further away pays for the row. The
// entry is one the dual ratio test leaves out (its floor is 1e-9), so the column never enters. On, the check refuses
// such a ray, and the dual simplex lets the column in there.
// t0428_slack11484.mps (scaled slack 1077003 #11484, 6 rows, 6 columns): the root LP. y1 >= 7.07e7 has no upper bound,
// and all its entries are near 4e-10 after the row scaling. The ray's value is 0.0595, y1's charge 0.0299: INFEASIBLE,
// in some of the runs at one thread; a point exists.
// t0428_timewindow6329.mps (scaled timewindow 2381003 #6329, 8 rows, 10 columns): a probe of root strong branching.
// t0 >= 1.03e9 has no upper bound; r = -1.16e-10 is worth 0.32 more at the optimum (t0 at 3.83e9) than its charge.
// Deterministic at one thread: 203.0492627 for 197.9287627.

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "col_scale.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

Model read_regression(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

// MILP_FARKAS_STRICT and MILP_FARKAS_RECHECK set for the scope, then back to the environment.
struct Strict {
  Strict(int mode, int recheck) {
    DualSimplex::set_farkas_strict(mode);
    DualSimplex::set_farkas_recheck(recheck);
  }
  ~Strict() {
    DualSimplex::set_farkas_strict(-1);
    DualSimplex::set_farkas_recheck(-1);
  }
};

constexpr double kSlack = -0.5662046459;       // #11484's optimum (min; in rational arithmetic on the doubles read)
constexpr double kTimewindow = 197.9287627;    // #6329's
// The tolerances: 1e-6, relative above 1; #11484's objective constant is 5.3e11, and half an ulp there is 3.1e-5.
constexpr double kSlackTol = 3.1e-5;
constexpr double kTimewindowTol = 2e-4;

// The answer with the switch on: OPTIMAL at the optimum.
SolveResult check_mip(const char* name, double optimum, double tol, bool presolve, int threads, bool deterministic,
                      unsigned seed = 0, long long node_limit = -1, double rel_gap = 0.0) {
  const Model m = read_regression(name);
  SolverParams p;
  p.presolve = presolve;
  p.mip_rel_gap = rel_gap;
  p.mip_abs_gap = 1e-9;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = deterministic;
  p.seed = seed;
  p.node_limit = node_limit;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  SolveResult r = solve(m, p);
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  std::printf("  %s, presolve %d, threads %d%s, seed %d, recheck %d: %s, objective %.12g (optimum %.12g), %lld nodes;"
              " rays refused %lld, tiny pivots %lld, LPs unproven %lld, nodes without their LP %lld; rays evaluated"
              " again %lld, proofs %lld, within the tolerance %lld\n",
              name, static_cast<int>(presolve), threads, deterministic ? " (det)" : "", seed,
              static_cast<int>(DualSimplex::farkas_recheck_enabled()), to_string(r.status), r.objective, optimum,
              r.stats.nodes, c1.strict_rays - c0.strict_rays, c1.strict_pivots - c0.strict_pivots,
              c1.strict_unproven - c0.strict_unproven, c1.strict_nodes - c0.strict_nodes,
              c1.recheck_rays - c0.recheck_rays, c1.recheck_proofs - c0.recheck_proofs,
              c1.recheck_within - c0.recheck_within);
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, optimum, tol);
  return r;
}

}  // namespace

// The default: on when the environment does not set MILP_FARKAS_STRICT (read once per process).
TEST(farkas_strict_default_on) {
  if (std::getenv("MILP_FARKAS_STRICT") != nullptr) return;
  CHECK(DualSimplex::farkas_strict_enabled());
  {
    const Strict off(0, 0);
    CHECK(!DualSimplex::farkas_strict_enabled());
  }
  CHECK(DualSimplex::farkas_strict_enabled());
}

// #11484's LP relaxation. Off: infeasible on the charged ray (printed, not checked), no ray counted as refused. On:
// the ray is refused, y1 enters on its entry of 4e-10, and the LP is optimal at a point of the model's relaxation.
// With MILP_FARKAS_RECHECK (mode 2) the same.
TEST(farkas_strict_slack_lp) {
  const Model m = read_regression("t0428_slack11484.mps");
  for (const int mode : {0, 1, 2}) {
    const Strict strict(mode > 0, mode > 1);
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = lp.solve(LpOptions());
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    std::printf("  switch %d: %s; rays refused %lld, tiny pivots %lld\n", mode, to_string(st),
                c1.strict_rays - c0.strict_rays, c1.strict_pivots - c0.strict_pivots);
    if (mode == 0) {
      CHECK(c1.strict_rays == c0.strict_rays);
      CHECK(c1.strict_pivots == c0.strict_pivots);
      continue;
    }
    CHECK(st == LpStatus::Optimal);
    CHECK(c1.strict_pivots > c0.strict_pivots);
    CHECK(c1.strict_points == c0.strict_points + 1);
    CHECK(lp.col_values()[0] > m.col_lb[0] + 1.0);  // y1
  }
}

// Two rows: x <= 1 and x + e z >= 1.01, x in [0, 10], z >= 1 without an upper bound, |e| = 4e-10. e > 0: z at 2.5e7
// meets the second row, and the ray (1.01 - 1 - e z, at z = 1) proves nothing; off: infeasible (printed, not checked),
// on: optimal. e < 0: infeasible at any z, the same with the switch (z's entry is on its finite side). e = 4e-12,
// under the smallest pivot: no verdict with the switch, and the LP says why (ray_charged). With MILP_FARKAS_RECHECK
// (switch 2) the same. All that on the unscaled column (MILP_LP_COL_SCALE=0). At its default (T-0771) z's entry comes to
// about 1 whatever e is: no ray is charged, and every LP has its right answer, z at 0.01 / e, with the switch off too.
TEST(farkas_strict_two_rows) {
  for (const double e : {4e-10, -4e-10, 4e-12}) {
    const SparseMatrix A = SparseMatrix::from_triplets(2, 2, {0, 0, 1}, {0, 1, 1}, {1.0, 1.0, e});
    for (const int mode : {0, 1, 2}) {
      const Strict strict(mode > 0, mode > 1);
      {
        const milp_test::ColScale scaled(2);
        DualSimplex lp;
        lp.load(A, {0.0, 1.0}, {0.0, 1.0}, {10.0, kInf}, {-kInf, 1.01}, {1.0, kInf});
        CHECK(lp.solve(LpOptions()) == (e > 0.0 ? LpStatus::Optimal : LpStatus::Infeasible));
        CHECK(!lp.ray_charged());
        if (e > 0.0) CHECK_NEAR(lp.objective() * e / 0.01, 1.0, 1e-6);
      }
      const milp_test::ColScale unscaled(0);
      DualSimplex lp;
      lp.load(A, {0.0, 1.0}, {0.0, 1.0}, {10.0, kInf}, {-kInf, 1.01}, {1.0, kInf});
      const LpStatus st = lp.solve(LpOptions());
      std::printf("  e %g, switch %d: %s\n", e, mode, to_string(st));
      CHECK(lp.ray_charged() == (e == 4e-12 && mode > 0));
      if (e < 0.0) CHECK(st == LpStatus::Infeasible);
      if (e == 4e-12 && mode > 0) CHECK(st == LpStatus::NumericalError);
      if (e == 4e-10 && mode > 0) {
        CHECK(st == LpStatus::Optimal);
        CHECK_NEAR(lp.objective(), 2.5e7, 1.0);
      }
    }
  }
}

// A root LP without a verdict: x + y <= 1, x + 4e-12 z >= 1.01, x - y >= -5, x and y integers in [0, 10], z >= 1
// without an upper bound, min -x - y + 1e-12 z; no presolve. z's entry is under the smallest pivot, so with the switch
// the root's LP fails on the refused ray. The root is branched on without its LP, not dropped (NUMERIC): the answer is
// OPTIMAL at x = 1, y = 0, z = 2.5e9. With z's column scaled, in the LP (MILP_LP_COL_SCALE, the default since T-0771) or
// before (MILP_COL_UNIT, the default since T-0938), the root has its LP, and the answer is the same.
TEST(farkas_strict_root_branched) {
  const Model m = read_mps_string(
      "NAME root\nROWS\n N OBJ\n L u\n G l\n G k\nCOLUMNS\n"
      " M0 'MARKER' 'INTORG'\n x OBJ -1\n x u 1\n x l 1\n x k 1\n y OBJ -1\n y u 1\n y k -1\n M1 'MARKER' 'INTEND'\n"
      " z OBJ 1e-12\n z l 4e-12\nRHS\n RHS u 1\n RHS l 1.01\n RHS k -5\n"
      "BOUNDS\n UP BND x 10\n UP BND y 10\n LO BND z 1\nENDATA\n");
  for (const int k : {0, 1, 2, 3, 4, 5}) {
    const int recheck = k & 1, scale = k & 2, unit = k & 4;  // unit: with MILP_COL_UNIT as shipped, else 0
    const Strict strict(1, recheck);
    const milp_test::ColScale col_scale(scale);
    const milp_test::ScopedEnv env("MILP_COL_UNIT", unit ? nullptr : "0");
    SolverParams p;
    p.presolve = false;
    p.verbosity = 0;
    p.threads = 1;
    p.deterministic = true;
    p.time_limit = 60.0;
    p.mem_limit_mb = milp_test::kTestMemLimitMb;
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const SolveResult r = solve(m, p);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    std::printf("  recheck %d, column scaling %d, units %s: %s, objective %.12g; LPs unproven %lld, roots without their LP "
                "%lld\n", recheck, scale, unit ? "as shipped" : "off", to_string(r.status), r.objective,
                c1.strict_unproven - c0.strict_unproven, c1.strict_roots - c0.strict_roots);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, -0.9975, 1e-6);
    CHECK(c1.strict_roots == c0.strict_roots + (scale || unit ? 0 : 1));
  }
}

// The MIPs, the switch on (with and without MILP_FARKAS_RECHECK), at the thread counts and modes the cases were seen
// at.
TEST(farkas_strict_timewindow_mip) {
  for (const int recheck : {0, 1}) {
    const Strict strict(1, recheck);
    check_mip("t0428_timewindow6329.mps", kTimewindow, kTimewindowTol, true, 1, true);
    check_mip("t0428_timewindow6329.mps", kTimewindow, kTimewindowTol, true, 1, false);
    check_mip("t0428_timewindow6329.mps", kTimewindow, kTimewindowTol, true, 4, false);
  }
}

TEST(farkas_strict_slack_mip) {
  for (const int recheck : {0, 1}) {
    const Strict strict(1, recheck);
    for (const bool presolve : {true, false}) {
      check_mip("t0428_slack11484.mps", kSlack, kSlackTol, presolve, 1, true);
      check_mip("t0428_slack11484.mps", kSlack, kSlackTol, presolve, 1, false);
      check_mip("t0428_slack11484.mps", kSlack, kSlackTol, presolve, 4, false);
    }
  }
}

// MILP_FARKAS_RECHECK (T-0477; on by default since T-0473; acts with MILP_FARKAS_STRICT): where a refused ray
// would close the LP with its charges, the rays are evaluated once more error-free, and one is a proof beyond the
// tolerance; the pivot on a tiny entry only there too.
TEST(farkas_recheck_default_on) {
  if (std::getenv("MILP_FARKAS_RECHECK") != nullptr) return;
  CHECK(DualSimplex::farkas_recheck_enabled());
  {
    const Strict off(1, 0);
    CHECK(!DualSimplex::farkas_recheck_enabled());
  }
  CHECK(DualSimplex::farkas_recheck_enabled());
}

// sum_j x_j <= 1 and sum_j x_j + e z >= 1 + d + e, 40 columns x_j in [0, u], d = 5e-6, z >= 1 without an upper bound
// (e = 0: no z). The ray (both rows) proves d > 0 without z.
// u = 1e8: the check's error term, 40 times about 1.8e-7, refuses the ray with MILP_FARKAS_STRICT off as well. Such an
// LP stays unproven with the switch, and its ray is not evaluated again: exact and beyond the tolerance as it is, the
// rows of other such LPs hold their points no better than their rounding (regression_int_slack_rounding_error, which
// ended OPTIMAL at a worse point). All that with MILP_LP_SAFE_EXACT=0 (and 2): with 1 the LP is infeasible,
// closed on the error-free margin, which is above what the model's tolerance is worth on the ray.
// u = 1 and e > 0: z's charge leaves the ray a proof, so it is evaluated again, and refused whatever the arithmetic:
// z's entry is certain on an infinite side. z at (d + e) / e is a point, which the pivot on 4e-10 reaches; 4e-12 is
// under the smallest pivot. All that on z's unscaled column; with MILP_LP_COL_SCALE (the default since T-0771) the pivot
// is about 1, and the LP ends at that point under every setting of the switches.
TEST(farkas_recheck_rounding_lp) {
  const Index k = 40;
  struct Case {
    double u, e;
    LpStatus status, strict_off;
  };
  for (const Case& c : {Case{1e8, 0.0, LpStatus::NumericalError, LpStatus::NumericalError},
                        Case{1.0, 4e-10, LpStatus::Optimal, LpStatus::Infeasible},
                        Case{1.0, 4e-12, LpStatus::NumericalError, LpStatus::Infeasible}}) {
    const double d = 5e-6;
    std::vector<Index> rows, cols;
    std::vector<double> vals;
    for (Index i = 0; i < 2; ++i)
      for (Index j = 0; j < k; ++j) rows.push_back(i), cols.push_back(j), vals.push_back(1.0);
    const Index n = c.e != 0.0 ? k + 1 : k;
    if (c.e != 0.0) rows.push_back(1), cols.push_back(k), vals.push_back(c.e);
    std::vector<double> cost(n, 1.0), lo(n, 0.0), up(n, c.u);
    if (c.e != 0.0) lo[k] = 1.0, up[k] = kInf;
    const SparseMatrix A = SparseMatrix::from_triplets(n, 2, cols, rows, vals);
    for (const int mode : {0, 1, 2}) {  // both switches off; MILP_FARKAS_STRICT; both on
      for (const int tol : {0, 2}) {
        for (const int exact : {0, 1, 2}) {  // MILP_LP_SAFE_EXACT (2: the Farkas check plain, as at 0)
          const Strict strict(mode > 0, mode > 1);
          DualSimplex::set_farkas_tol(tol);
          DualSimplex::set_safe_exact(exact);
          LpOptions opt;
          opt.farkas_tol_resolve = false;  // as in the root cut loop and the dives
          if (c.e != 0.0) {
            const milp_test::ColScale scaled(2);
            DualSimplex lp;
            lp.load(A, cost, lo, up, {-kInf, 1.0 + d + c.e}, {1.0, kInf});
            CHECK(lp.solve(opt) == LpStatus::Optimal);
            CHECK_NEAR(lp.objective() / (1.0 + (d + c.e) / c.e), 1.0, 1e-6);
          }
          const milp_test::ColScale unscaled(0);
          DualSimplex lp;
          lp.load(A, cost, lo, up, {-kInf, 1.0 + d + c.e}, {1.0, kInf});
          const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
          const LpStatus st = lp.solve(opt);
          const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
          DualSimplex::set_farkas_tol(-1);
          DualSimplex::set_safe_exact(-1);
          std::printf("  u %g, e %g, switches %d, MILP_FARKAS_TOL %d, MILP_LP_SAFE_EXACT %d: %s; %lld rays evaluated"
                      " again, %lld proofs\n", c.u, c.e, mode, tol, exact, to_string(st),
                      c1.recheck_rays - c0.recheck_rays, c1.recheck_proofs - c0.recheck_proofs);
          const bool closed = exact == 1 && c.e == 0.0;
          CHECK(st == (closed ? LpStatus::Infeasible : mode > 0 ? c.status : c.strict_off));
          CHECK(lp.ray_rechecked() == closed);
          CHECK((c1.recheck_rays > c0.recheck_rays) == (mode == 2 && c.e != 0.0));
          CHECK(c1.recheck_proofs == c0.recheck_proofs);
        }
      }
    }
  }
}

// The recheck accepts a ray at once (T-0495). sum_j x_j <= 1 and sum_j x_j - e z >= 1 + d, 40 columns x_j in [0, 1e8];
// z + v <= 5, z >= -Z, v <= 0 without a lower bound; e = 2e-10, d = 8e-6, Z = 2e4. Basic z has the pivot row reach the
// last row's infinite side and v's, both at e, under the ratio test's floor. Infeasible: e Z = 4e-6 < d. Without
// MILP_FARKAS_STRICT the ray closes the LP with its charges (margin 8.9e-7); with it, at multiplier 0 on that row, the
// check's error term (7.1e-6) refuses what the exact margin (d - e Z) still proves, beyond the tolerance's 2e-6.
// MILP_LP_SAFE_EXACT=1 accepts that ray without the recheck, at the same margin (2, the default, does not: T-0526).
TEST(farkas_recheck_charged_lp) {
  const Index k = 40;
  const double e = 2e-10, d = 8e-6, Z = 2e4;
  std::vector<Index> rows, cols;
  std::vector<double> vals;
  for (Index i = 0; i < 2; ++i)
    for (Index j = 0; j < k; ++j) rows.push_back(i), cols.push_back(j), vals.push_back(1.0);
  rows.push_back(1), cols.push_back(k), vals.push_back(-e);
  rows.push_back(2), cols.push_back(k), vals.push_back(1.0);
  rows.push_back(2), cols.push_back(k + 1), vals.push_back(1.0);
  std::vector<double> cost(k + 2, 1.0), lo(k + 2, 0.0), up(k + 2, 1e8);
  cost[k] = -1.0, lo[k] = -Z, up[k] = kInf;
  cost[k + 1] = -2.0, lo[k + 1] = -kInf, up[k + 1] = 0.0;
  const SparseMatrix A = SparseMatrix::from_triplets(k + 2, 3, cols, rows, vals);
  for (const int exact : {0, 1, 2}) {  // MILP_LP_SAFE_EXACT (2: the Farkas check plain, as at 0)
    for (const int mode : {0, 1, 2}) {  // both switches off; MILP_FARKAS_STRICT; both on
      const Strict strict(mode > 0, mode > 1);
      DualSimplex::set_safe_exact(exact);
      DualSimplex lp;
      lp.load(A, cost, lo, up, {-kInf, 1.0 + d, -kInf}, {1.0, kInf, 5.0});
      LpOptions opt;
      opt.farkas_tol_resolve = false;
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const LpStatus st = lp.solve(opt);
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      std::printf("  MILP_LP_SAFE_EXACT %d, switches %d: %s, margin %g; %lld rays evaluated again, %lld proofs\n",
                  exact, mode, to_string(st), lp.farkas_margin(), c1.recheck_rays - c0.recheck_rays,
                  c1.recheck_proofs - c0.recheck_proofs);
      const bool again = mode == 2 || (mode == 1 && exact == 1);  // accepted on the error-free margin alone
      CHECK(st == (mode == 0 || again ? LpStatus::Infeasible : LpStatus::NumericalError));
      CHECK(lp.ray_rechecked() == again);
      CHECK((c1.recheck_proofs > c0.recheck_proofs) == (mode == 2 && exact != 1));
      if (again) {
        CHECK_NEAR(lp.farkas_margin(), d - e * Z, 1e-7);
        // Only the last solve's: the LP without the second row has a point.
        lp.set_row_bounds(1, -kInf, kInf);
        CHECK(lp.solve(opt) == LpStatus::Optimal);
        CHECK(!lp.ray_rechecked());
      }
      DualSimplex::set_safe_exact(-1);
    }
  }
}

// t0477_near_parallel4189.mps (scaled near_parallel 4730003 #4189, the model before its scaling): the first ray of a
// strong-branching child is a proof with a margin of 0.884, its error term 2.0e4; the retry's is one with its charges
// alone. Both refused, the search branched on another column, down a staircase: no point in 20000 nodes, for the 63 of
// the solve without MILP_FARKAS_STRICT (and of the one with both switches: the first ray is kept for the retry).
// That is arm64's search; x86-64's has no refused ray (the acceptance there: farkas_recheck_charged_lp). The gap is
// 1e-6, not 0: cuts that carry the row tolerance (MILP_CUT_ROWTOL's default since T-0442) leave the bound up to
// 1.1e-5 (6.4e-7 relative) below the optimum, and x86-64's search then never closes a gap of 0, with the Farkas
// switches or without them.
TEST(farkas_recheck_near_parallel_mip) {
  const Strict strict(1, 1);
  for (const int exact : {0, 1}) {  // MILP_LP_SAFE_EXACT, which accepts such a ray before the recheck
    DualSimplex::set_safe_exact(exact);
    for (const int seed : {0, 1, 2}) {
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const SolveResult r =
          check_mip("t0477_near_parallel4189.mps", -17.2562254, 1.8e-5, false, 1, true, seed, 1000, 1e-6);
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      std::printf("  MILP_LP_SAFE_EXACT %d, seed %d: %lld nodes, %lld strict rays, %lld recheck proofs\n", exact, seed,
                  static_cast<long long>(r.stats.nodes), c1.strict_rays - c0.strict_rays,
                  c1.recheck_proofs - c0.recheck_proofs);
      CHECK(r.stats.nodes < 1000);
      if (exact == 0 && c1.strict_rays > c0.strict_rays) CHECK(c1.recheck_proofs > c0.recheck_proofs);
    }
  }
  DualSimplex::set_safe_exact(-1);
}

// t0477_lift_round2691.mps (scaled lift_round 4730003 #2691): the pivot on a tiny entry, after a ray that is no proof
// with its charges either, cost the point that the range repair finds at a node with all integers fixed: NUMERIC at
// -5.519 on some seeds. A ray that is a proof only within the tolerance, taken as one, gives OPTIMAL at -5.519 or
// -3.632 with MILP_FARKAS_TOL=0.
TEST(farkas_recheck_lift_round_mip) {
  const Strict strict(1, 1);
  for (const int tol : {-1, 0}) {
    DualSimplex::set_farkas_tol(tol);
    for (int seed = 0; seed < 10; ++seed)
      check_mip("t0477_lift_round2691.mps", -8.071428635, 8.1e-6, false, 1, true, seed);
    DualSimplex::set_farkas_tol(-1);
  }
}

// MILP_FARKAS_RETRY_CAP (T-0559, on by default since T-0591): verify_infeasible's retry of a ray that was not charged
// gets the charged retry's cap, and run()'s primal loop after dual phase 1 gets one too. Below the caps the path is the
// one without the switch. No small case reaches a cap: both are the iterations so far + 1000 + 2m, which takes an LP
// that refactorizes its way through more than a thousand pivots of one loop (momentum1's node LPs, rocI-4-11 with
// MILP_FARKAS_TOL_VERIFY=1: private/analysis/t0559). So these check that the switch changes nothing where no cap
// is reached (the counts stay 0), and that solve() prints the count with the switch on, also for a solve that ends
// at the root.
namespace {

struct RetryCap {
  explicit RetryCap(int mode) { DualSimplex::set_farkas_retry_cap(mode); }
  ~RetryCap() { DualSimplex::set_farkas_retry_cap(-1); }
};

#ifdef _WIN32
int fd_dup(int fd) { return _dup(fd); }
int fd_dup2(int a, int b) { return _dup2(a, b); }
int fd_close(int fd) { return _close(fd); }
int fd_of(std::FILE* f) { return _fileno(f); }
#else
int fd_dup(int fd) { return dup(fd); }
int fd_dup2(int a, int b) { return dup2(a, b); }
int fd_close(int fd) { return close(fd); }
int fd_of(std::FILE* f) { return fileno(f); }
#endif

// What the solve printed to stdout (the logger's lines).
std::string stdout_of(const std::function<void()>& f) {
  std::fflush(stdout);
  std::FILE* file = std::tmpfile();
  if (!file) return {};
  const int saved = fd_dup(fd_of(stdout));
  if (saved < 0 || fd_dup2(fd_of(file), fd_of(stdout)) < 0) {
    if (saved >= 0) fd_close(saved);
    std::fclose(file);
    return {};
  }
  f();
  std::fflush(stdout);
  fd_dup2(saved, fd_of(stdout));
  fd_close(saved);
  std::string s;
  std::rewind(file);
  char buf[4096];
  size_t k;
  while ((k = std::fread(buf, 1, sizeof buf, file)) > 0) s.append(buf, k);
  std::fclose(file);
  return s;
}

}  // namespace

// On by default since T-0591; the override turns it off and back.
TEST(farkas_retry_cap_default_on) {
  if (std::getenv("MILP_FARKAS_RETRY_CAP") != nullptr) return;
  CHECK(DualSimplex::farkas_retry_cap_enabled());
  {
    const RetryCap off(0);
    CHECK(!DualSimplex::farkas_retry_cap_enabled());
  }
  CHECK(DualSimplex::farkas_retry_cap_enabled());
}

// farkas_strict_two_rows' LPs: with e = 4e-10 the refused ray is not charged and its retry (now capped) finds the
// optimum; with 4e-12 the charged one fails as before. The same status and objective with the switch, no cap reached.
TEST(farkas_retry_cap_two_rows) {
  const Strict strict(1, 1);
  for (const double e : {4e-10, -4e-10, 4e-12}) {
    const SparseMatrix A = SparseMatrix::from_triplets(2, 2, {0, 0, 1}, {0, 1, 1}, {1.0, 1.0, e});
    LpStatus st[2];
    double obj[2];
    for (const int cap : {0, 1}) {
      const RetryCap rc(cap);
      DualSimplex lp;
      lp.load(A, {0.0, 1.0}, {0.0, 1.0}, {10.0, kInf}, {-kInf, 1.01}, {1.0, kInf});
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      st[cap] = lp.solve(LpOptions());
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      obj[cap] = st[cap] == LpStatus::Optimal ? lp.objective() : 0.0;
      std::printf("  e %g, cap %d: %s\n", e, cap, to_string(st[cap]));
      CHECK(c1.farkas_retry_capped == c0.farkas_retry_capped);
      CHECK(c1.dinf_primal_capped == c0.dinf_primal_capped);
    }
    CHECK(st[0] == st[1]);
    CHECK(obj[0] == obj[1]);
  }
}

// A MIP whose root LP is integral (no tree: the search's statistics are not printed), farkas_strict_root_branched's
// model (its root LP fails on a charged ray) and #11484 (det, one thread): the same answer, nodes and work with the
// switch, and solve() prints the count line (0, at verbosity 2).
TEST(farkas_retry_cap_mip_count_line) {
  const Strict strict(1, 1);
  const Model root = read_mps_string(
      "NAME root\nROWS\n N OBJ\n L u\n G l\n G k\nCOLUMNS\n"
      " M0 'MARKER' 'INTORG'\n x OBJ -1\n x u 1\n x l 1\n x k 1\n y OBJ -1\n y u 1\n y k -1\n M1 'MARKER' 'INTEND'\n"
      " z OBJ 1e-12\n z l 4e-12\nRHS\n RHS u 1\n RHS l 1.01\n RHS k -5\n"
      "BOUNDS\n UP BND x 10\n UP BND y 10\n LO BND z 1\nENDATA\n");
  const Model integral = read_mps_string(
      "NAME integral\nROWS\n N OBJ\n L u\nCOLUMNS\n M0 'MARKER' 'INTORG'\n x OBJ -2\n x u 1\n y OBJ -1\n y u 1\n"
      " M1 'MARKER' 'INTEND'\nRHS\n RHS u 1\nBOUNDS\n UP BND x 1\n UP BND y 1\nENDATA\n");
  const Model slack = read_regression("t0428_slack11484.mps");
  for (const Model* m : {&integral, &root, &slack}) {
    SolveResult r[2];
    for (const int cap : {0, 1}) {
      const RetryCap rc(cap);
      SolverParams p;
      p.presolve = false;
      p.mip_rel_gap = 0.0;
      p.mip_abs_gap = 1e-9;
      p.verbosity = 2;
      p.threads = 1;
      p.deterministic = true;
      p.time_limit = 60.0;
      p.mem_limit_mb = milp_test::kTestMemLimitMb;
      const std::string out = stdout_of([&] { r[cap] = solve(*m, p); });
      const bool line = out.find("LP solves stopped at a cap of MILP_FARKAS_RETRY_CAP (every LP of the solve, sub-MIPs"
                                 " included): 0 Farkas retries, 0 primal loops after dual phase 1") != std::string::npos;
      std::printf("  %s, cap %d: %s, objective %.12g, %lld nodes, work %lld; count line %d\n", m == &integral ? "integral" : m == &root ? "root" : "slack",
                  cap, to_string(r[cap].status), r[cap].objective, static_cast<long long>(r[cap].stats.nodes),
                  static_cast<long long>(r[cap].stats.work), static_cast<int>(line));
      CHECK(r[cap].status == Status::Optimal);
      CHECK(line == (cap == 1));
    }
    CHECK(r[0].objective == r[1].objective);
    CHECK(r[0].stats.nodes == r[1].stats.nodes);
    CHECK(r[0].stats.work == r[1].stats.work);
  }
}
