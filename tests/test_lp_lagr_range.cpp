// The objective cutoff's Lagrangian on columns with an infinite side (T-0180, MILP_LP_LAGR_RANGE, on by default; 0
// restores the shortcut). The dual simplex's cutoff test (LpOptions::objective_cutoff: every 10 iterations, every
// iteration with MILP_CUTOFF_INC) stops with CutoffReached once c^T x is above the cutoff and lagrangian_bound()
// confirms it. That bound charged a column with |d_j| < 1e-11 (|d_j| + e_j) max(1, |x_j|, its finite bounds), which
// bounds d_j x_j only where the side d_j's sign points to is finite. The cases below come from the search fuzz
// (T-0177: conflict 1540001 #297 and 1540002 #11401, MILP_LMIP=0): a free continuous column f with 0.18 (#297) or
// -6.2e-4 (#11401) in an equation with 2e9 on binaries, f = 1.1e9 and -1e9 at the planted optimum -10. f sat at 0
// with d_j = -1.6e-13 and 7.7e-12; the charge hid 2e-3 and 7.7e-3 of the bound, and the root closed with the
// cutoff -9.999999 of the incumbent -9: OPTIMAL -9 under MILP_LP_RANGE_REPAIR=2, and under MILP_CUTOFF_INC=1 with
// either repair. The switch takes the term d_j b at the bound b that f's rows imply on that side (1.2e10 and -1e9),
// so the bound is below the cutoff and the search goes on (both cases then end NUMERIC, as under the repair's =1).
//
// =2 (T-0186, off by default): where no single row bounds the side, the bound that propagation over the rows and
// the objective row c^T x <= cutoff implies. pk1's shape (below, make_chain): min t over 15 equations
// sum_k a_ik b_k + p_i - q_i = 731 with p_i, q_i >= 0 bounded only by t >= p_i, t >= q_i; a basic p_i with a tiny
// d_j (the residual of y's solve) has no single-row upper bound, so under =1 the Lagrangian is -inf and the solve runs
// on to its optimum; t <= cutoff (the objective row) and then p_i <= t (its row) give one.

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
#include "col_scale.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

Model read_regression(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

// Switches MILP_LP_LAGR_RANGE to mode for the scope, then back to the environment.
struct LagrRange {
  explicit LagrRange(int mode) { DualSimplex::set_lagr_range(mode); }
  ~LagrRange() { DualSimplex::set_lagr_range(-1); }
};

// The MIP as the search fuzz solves it (no presolve, one thread, deterministic, 20000 nodes): OPTIMAL only at the
// planted optimum, or a limit status; the bound never above the optimum. Under MILP_LMIP=0 with
// MILP_LP_RANGE_REPAIR=2 (the default since T-0177) or MILP_CUTOFF_INC=1 (read once per process), the switch off
// gives OPTIMAL -9 on both.
void check_mip(const char* name, double planted) {
  const Model m = read_regression(name);
  SolverParams p;
  p.presolve = false;
  p.node_limit = 20000;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  const SolveResult r = solve(m, p);
  std::printf("  %s: %s, objective %.10g, bound %.10g (planted %.10g)\n", name, to_string(r.status), r.objective,
              r.bound, planted);
  const double tol = 1e-6 * std::max(1.0, std::abs(planted));
  if (r.status == Status::Optimal) CHECK(r.objective <= planted + tol);
  CHECK(r.bound <= planted + tol);
}

// pk1's shape as an LP: columns t, b_1..b_55 in [0, 1] (the first nfix fixed at 0 or 1), p_i, q_i >= 0 (i < 15);
// min t (mixed: plus costs in [-3, 3] on the b_k, so the objective row has many terms of both signs) over
// sum_k a_ik b_k + p_i - q_i = 731 (a_ik in 1..60), t - p_i >= 0, t - q_i >= 0. Integer data from a fixed LCG.
struct ChainLp {
  SparseMatrix A;
  std::vector<double> cost, lb, ub, rlb, rub;
};

ChainLp make_chain(unsigned seed, int nfix, bool mixed) {
  const int nb = 55, nr = 15, n = 1 + nb + 2 * nr, m = 3 * nr;
  unsigned s = seed * 2654435761u + 12345u;
  auto rnd = [&s]() {
    s = s * 1664525u + 1013904223u;
    return s >> 8;
  };
  ChainLp L;
  std::vector<Index> maj, mnr;
  std::vector<double> val;
  L.cost.assign(n, 0.0);
  L.cost[0] = 1.0;
  L.lb.assign(n, 0.0);
  L.ub.assign(n, kInf);
  for (int k = 0; k < nb; ++k) {
    const Index j = 1 + k;
    L.ub[j] = 1.0;
    if (k < nfix) L.lb[j] = L.ub[j] = static_cast<double>(rnd() % 2);
    if (mixed) L.cost[j] = static_cast<double>(rnd() % 7) - 3.0;
    for (int i = 0; i < nr; ++i) maj.push_back(j), mnr.push_back(i), val.push_back(1.0 + rnd() % 60);
  }
  for (int i = 0; i < nr; ++i) {
    const Index p = 1 + nb + 2 * i, q = p + 1;
    maj.push_back(p), mnr.push_back(i), val.push_back(1.0);
    maj.push_back(q), mnr.push_back(i), val.push_back(-1.0);
    maj.push_back(p), mnr.push_back(nr + 2 * i), val.push_back(-1.0);
    maj.push_back(q), mnr.push_back(nr + 2 * i + 1), val.push_back(-1.0);
    maj.push_back(0), mnr.push_back(nr + 2 * i), val.push_back(1.0);
    maj.push_back(0), mnr.push_back(nr + 2 * i + 1), val.push_back(1.0);
  }
  L.A = SparseMatrix::from_triplets(n, m, maj, mnr, val);
  L.rlb.assign(nr, 731.0), L.rub.assign(nr, 731.0);
  L.rlb.resize(m, 0.0), L.rub.resize(m, kInf);
  return L;
}

// The LP with the cutoff tested at every iteration, under the mode; the counters' differences in *d, the solve's
// iterations in *iters.
LpStatus solve_chain(const ChainLp& L, double cutoff, int mode, DualSimplex::CheckCounts* d,
                     long long* iters = nullptr) {
  LagrRange sw(mode);
  DualSimplex lp;
  lp.load(L.A, L.cost, L.lb, L.ub, L.rlb, L.rub);
  lp.set_cutoff_inc(true);
  LpOptions opt;
  opt.objective_cutoff = cutoff;
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  const LpStatus st = lp.solve(opt);
  if (iters != nullptr) *iters = lp.iterations();
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  d->cutoff_bounds = c1.cutoff_bounds - c0.cutoff_bounds;
  d->lagr_terms = c1.lagr_terms - c0.lagr_terms;
  d->lagr_none = c1.lagr_none - c0.lagr_none;
  d->lagr_cut_terms = c1.lagr_cut_terms - c0.lagr_cut_terms;
  d->lagr_cut_builds = c1.lagr_cut_builds - c0.lagr_cut_builds;
  return st;
}

}  // namespace

// The default: on (=1) when the environment does not set MILP_LP_LAGR_RANGE (read once per process; T-0180).
TEST(lp_lagr_range_default_on) {
  if (std::getenv("MILP_LP_LAGR_RANGE") != nullptr) return;
  CHECK(DualSimplex::lagr_range_enabled());
  CHECK_EQ(DualSimplex::lagr_range_mode(), 1);
}

// #297's LP relaxation (its optimum is at most the MIP's -10) with the cutoff -9.999999 tested at every iteration.
// Off: CutoffReached at c^T x = -9.99998416 (f free at 0, d_f = -1.6e-13). On (=1 and =2): f's term at its implied
// upper bound (1.2e10, from one row) puts the Lagrangian below the cutoff, and the solve goes on. That is f's unscaled
// column; scaled (MILP_LP_COL_SCALE, the default since T-0771) the LP comes to its optimum with the switch off too.
TEST(lp_lagr_range_conflict297_lp) {
  const Model m = read_regression("t0180_conflict297.mps");
  for (int mode = 0; mode <= 2; ++mode) {
    LagrRange sw(mode);
    {
      const milp_test::ColScale scaled(2);
      DualSimplex lp;
      lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
      lp.set_cutoff_inc(true);
      LpOptions opt;
      opt.objective_cutoff = -9.999999;
      CHECK(lp.solve(opt) == LpStatus::Optimal);
      CHECK(lp.objective() <= -10.0 + 1e-6);
    }
    const milp_test::ColScale unscaled(0);
    DualSimplex lp;
    lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
    lp.set_cutoff_inc(true);
    LpOptions opt;
    opt.objective_cutoff = -9.999999;
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = lp.solve(opt);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    std::printf("  switch %d: %s, c^T x %.10g; %lld Lagrangians, %lld terms at an implied bound, %lld -inf\n", mode,
                to_string(st), lp.objective(), c1.cutoff_bounds - c0.cutoff_bounds, c1.lagr_terms - c0.lagr_terms,
                c1.lagr_none - c0.lagr_none);
    if (mode == 0) {
      CHECK(st == LpStatus::CutoffReached);  // the invalid stop the test is about
    } else {
      CHECK(st != LpStatus::CutoffReached);
      CHECK(c1.lagr_terms > c0.lagr_terms);
    }
  }
}

TEST(lp_lagr_range_conflict297_mip) {
  for (int mode = 1; mode <= 2; ++mode) {
    LagrRange sw(mode);
    check_mip("t0180_conflict297.mps", -10.0);
  }
}

TEST(lp_lagr_range_conflict11401_mip) {
  for (int mode = 1; mode <= 2; ++mode) {
    LagrRange sw(mode);
    check_mip("t0180_conflict11401.mps", -10.0);
  }
}

// pk1's shape over 40 seeds, 4 fixings and both objectives, the cutoff at 90% of the LP's optimum (and at 1e-6
// relative below it): where =1 meets a column with an infinite side and no single-row bound (a basic p_i or q_i with
// a tiny d_j, or a d_j of the true costs whose sign the perturbation turned), its Lagrangian is -inf; =2 bounds the
// column through the objective row and may stop there. The two modes take the same path until a stop (the
// Lagrangian moves no pivot), and =2's bound equals =1's wherever it uses no propagated term. So, in every case: =2
// stops wherever =1 does, at the same iteration or earlier; and where it stops earlier (or =1 does not stop), it used
// a propagated term. Which cases those are depends on residuals of y's solve, so on the platform's rounding (seed 1
// with 45 fixed: =1 runs to the optimum on arm64 macOS, stops like =2 on x86 Linux): the test finds them at run time
// and requires at least one.
TEST(lp_lagr_range_chain_stop) {
  long long cases = 0, stop1 = 0, stop2 = 0, earlier = 0, never1 = 0, none1 = 0, cut_terms = 0;
  bool shown = false;
  for (unsigned seed = 1; seed <= 40; ++seed) {
    for (int nfix : {45, 30, 0, 55}) {
      for (bool mixed : {false, true}) {
        const ChainLp L = make_chain(seed, nfix, mixed);
        DualSimplex lp0;
        lp0.load(L.A, L.cost, L.lb, L.ub, L.rlb, L.rub);
        LpOptions o0;
        if (lp0.solve(o0) != LpStatus::Optimal) continue;
        const double opt = lp0.objective(), a = 1.0 + std::abs(opt);
        for (double cutoff : {opt - 0.1 * a, opt - 1e-6 * a}) {
          ++cases;
          DualSimplex::CheckCounts d1, d2;
          long long it1 = 0, it2 = 0;
          const LpStatus s1 = solve_chain(L, cutoff, 1, &d1, &it1);
          const LpStatus s2 = solve_chain(L, cutoff, 2, &d2, &it2);
          const bool c1 = s1 == LpStatus::CutoffReached, c2 = s2 == LpStatus::CutoffReached;
          stop1 += c1;
          stop2 += c2;
          none1 += d1.lagr_none;
          cut_terms += d2.lagr_cut_terms;
          if (c1) {
            CHECK(c2);
            CHECK(it2 <= it1);
          }
          if (c2 && (!c1 || it2 < it1)) {
            ++earlier;
            never1 += !c1;
            CHECK(d2.lagr_cut_terms > 0);
            if (!shown) {
              shown = true;
              std::printf("  first: seed %u, %d fixed, %s, optimum %.10g, cutoff %.10g; =1: %s after %lld iterations,"
                          " %lld Lagrangians, %lld -inf at a tiny d_j; =2: %s after %lld, %lld Lagrangians, %lld"
                          " terms at a propagated bound\n",
                          seed, nfix, mixed ? "mixed" : "min t", opt, cutoff, to_string(s1), it1, d1.cutoff_bounds,
                          d1.lagr_none, to_string(s2), it2, d2.cutoff_bounds, d2.lagr_cut_terms);
            }
          }
        }
      }
    }
  }
  std::printf("  %lld cutoffs below the optimum: stops =1 %lld, =2 %lld; =2 earlier in %lld (=1 never in %lld); =1 %lld"
              " -inf at a tiny d_j, =2 %lld terms at a propagated bound\n",
              cases, stop1, stop2, earlier, never1, none1, cut_terms);
  REQUIRE(cases > 0);
  CHECK(earlier > 0);
}

// Validity: over 40 seeds, 4 fixings and both objectives, a cutoff above the LP's optimum (by 1e-9 and 1e-6 relative)
// never stops the solve in any mode, and one below it stops at least as often under =2 as under =1 (T-0186's sweep
// of 300 seeds: below 6300 runs, stops =0 6300, =1 4997, =2 6300; above 6300 runs, no stop).
TEST(lp_lagr_range_chain_valid) {
  long long below = 0, above = 0, stop_below[3] = {0, 0, 0}, stop_above[3] = {0, 0, 0}, cut_terms = 0;
  for (unsigned seed = 1; seed <= 40; ++seed) {
    for (int nfix : {0, 30, 45, 55}) {
      for (bool mixed : {false, true}) {
        const ChainLp L = make_chain(seed, nfix, mixed);
        DualSimplex lp0;
        lp0.load(L.A, L.cost, L.lb, L.ub, L.rlb, L.rub);
        LpOptions o0;
        if (lp0.solve(o0) != LpStatus::Optimal) continue;
        const double opt = lp0.objective(), a = 1.0 + std::abs(opt);
        for (double cutoff : {opt - 0.5 * a, opt - 1e-6 * a, opt + 1e-9 * a, opt + 1e-6 * a}) {
          const bool up = cutoff > opt;
          ++(up ? above : below);
          for (int mode = 0; mode <= 2; ++mode) {
            DualSimplex::CheckCounts d;
            if (solve_chain(L, cutoff, mode, &d) == LpStatus::CutoffReached) ++(up ? stop_above : stop_below)[mode];
            if (mode == 2) cut_terms += d.lagr_cut_terms;
          }
        }
      }
    }
  }
  std::printf("  below the optimum: %lld cutoffs, stops =0 %lld, =1 %lld, =2 %lld; above: %lld cutoffs, stops %lld %lld"
              " %lld; =2: %lld terms at a propagated bound\n",
              below, stop_below[0], stop_below[1], stop_below[2], above, stop_above[0], stop_above[1], stop_above[2],
              cut_terms);
  CHECK(above > 0);
  CHECK_EQ(stop_above[0] + stop_above[1] + stop_above[2], 0);
  CHECK(stop_below[2] >= stop_below[1]);
  CHECK(cut_terms > 0);
}
