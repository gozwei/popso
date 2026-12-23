// T-0900: MILP_MIR_BETA_EXACT (mir.cpp, beta_cover; off by default). The c-MIR cuts of the aggregation paths take the
// terms that transform moves to the side (b -= a bound) in plain doubles; where those terms are large and cancel, beta
// keeps their rounding, and where delta is small that rounding moves f0. The model is the adversary's par 7650013
// #4571 (T-0897): R0 is 80216064 X0 + 2^-15 X1 + 10 2^-16 x2 + 15 2^-16 x3 = 421936496640 + 32 2^-16 with X0 = 5260
// and X1 = 1 fixed, so 10 x2 + 15 x3 = 30 exactly, and (x2, x3) = (0, 2) is the only feasible point (objective -6).
// transform's b is -32 2^-16 for -30 2^-16 exactly (X1's term loses half an ulp of 4.2e11), f0 0.8 where the base has
// no cut, and the c-MIR cut x2 + x3 >= 3 cuts that point off: with MILP_FIXED_SIDE_EXACT=0 and MILP_NO_FJ=1 the
// search said INFEASIBLE in 500 of 500 runs, from a node c-MIR cut. Here the aggregation c-MIR alone on the LP's point
// in that node's box (x3 >= 1), without presolve (fold_fixed_columns, MILP_FIXED_SIDE_EXACT, is solve()'s, so the
// rows keep X0 and X1 here).
// Off (the control): -0.625 x2 - 0.9375 x3 <= -2.1875 (in clean_cut's scale) cuts the point off by 0.3125. On: its side
// is relaxed (by delta over 1 - f0), the cut is no longer violated at the LP point and not made, and no cut cuts the
// point off.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/model.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/mip_problem.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

std::string regression_file(const char* name) { return std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name; }

struct BetaOverride {
  ~BetaOverride() { set_mir_beta_exact(-1); }
};

}  // namespace

TEST(mir_beta_exact_par4571) {
  BetaOverride restore;
  const Model m = read_mps(regression_file("t0900_par4571.mps"));
  MipProblem p;
  if (!CHECK(MipProblem::from_model(m, &p))) return;
  const Index n = p.num_cols();
  if (!CHECK_EQ(n, static_cast<Index>(4))) return;
  const std::vector<double> opt = {5260.0, 1.0, 0.0, 2.0};  // X0, X1, x2, x3
  // The search's node 1 (T-0897's debug log): x3 >= 1 after the root, LP point x2 = 1.5, x3 = 1 (objective -14).
  p.col_lb[3] = 1.0;
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  const LpStatus st = lp.solve(LpOptions());
  if (!CHECK(st == LpStatus::Optimal)) return;
  std::vector<double> xs(lp.x(), lp.x() + n + lp.num_rows());
  std::printf("  node LP: x2 %.17g, x3 %.17g\n", xs[2], xs[3]);
  CutData data;
  data.build(p);
  const SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, 0};
  for (int mode = 0; mode < 2; ++mode) {
    set_mir_beta_exact(mode);
    const MirBetaCounts c0 = mir_beta_counts();
    std::vector<Cut> cuts;
    make_mir_separator()->separate(ctx, cuts);
    const MirBetaCounts c1 = mir_beta_counts();
    int kept = 0, cut_off = 0;
    double worst = 0.0;
    for (Cut& c : cuts) {
      if (!clean_cut(c, p.col_lb, p.col_ub, 1 << 30)) continue;
      ++kept;
      milp_test::ExactSum act;
      for (size_t k = 0; k < c.idx.size(); ++k) act.add(c.val[k], opt[c.idx[k]]);
      act.add(-c.rhs);
      if (act.sign() > 0) ++cut_off, worst = std::max(worst, act.value());
      std::printf("    cut:");
      for (size_t k = 0; k < c.idx.size(); ++k) std::printf(" %+.6g x%d", c.val[k], static_cast<int>(c.idx[k]));
      std::printf(" <= %.17g\n", c.rhs);
    }
    std::printf("  MILP_MIR_BETA_EXACT=%d: %zu c-MIR cuts, %d after clean_cut, %d cut off the optimum (by up to %g); "
                "checked %lld, relaxed %lld (%lld made), dropped %lld\n",
                mode, cuts.size(), kept, cut_off, worst, c1.cuts - c0.cuts, c1.relaxed - c0.relaxed, c1.made - c0.made,
                c1.dropped - c0.dropped);
    if (mode == 0) {
      CHECK(cut_off > 0);
      CHECK(worst > 0.25);
      CHECK_EQ(c1.cuts - c0.cuts, 0LL);
    } else {
      CHECK_EQ(cut_off, 0);
      CHECK(c1.relaxed - c0.relaxed > 0);
    }
  }
}

// The tableau part (tableau_residuals): the adversary's par 9001 #10358 (bare mode). R2 is -2^-15 x0 + 15 2^-15 x1
// (as 0.000457763671875) + 5 2^-15 x2 + 2^-29 x3 + 333160 X4 = 65410580.48346813 with x3 = 1 and X4 = 196.33... fixed;
// R0 and R1 are small knapsacks; the optimum is (1, 1, 1, 1, X4), objective -4. A tableau row with R2's logical holds
// X4 at an entry of about -1.09e9 whose exact sum is 6.06e-8 away: times 196.33, the base loses 1.19e-5, which
// round_cut (MILP_TMIR_EXACT) took as exact. Here the tableau separator at every box of the integers that holds the
// optimum, each cut checked against the optimum exactly.
TEST(mir_beta_exact_tmir_par10358) {
  BetaOverride restore;
  const Model m = read_mps(regression_file("t0900_par10358.mps"));
  MipProblem p0;
  if (!CHECK(MipProblem::from_model(m, &p0))) return;
  const Index n = p0.num_cols();
  if (!CHECK_EQ(n, static_cast<Index>(5))) return;
  const std::vector<double> opt = {1.0, 1.0, 1.0, 1.0, p0.col_lb[4]};
  // The optimum's own residual in R2 (the equation as the doubles state it): far below what the cuts lose.
  milp_test::ExactSum r2;
  for (Index j = 0; j < n; ++j) {
    for (Index k = p0.A.begin(j); k < p0.A.end(j); ++k) {
      if (p0.A.index[k] == 2) r2.add(p0.A.value[k], opt[j]);
    }
  }
  r2.add(-p0.row_lb[2]);
  std::printf("  R2 at the optimum: %.6g\n", r2.value());
  CHECK(std::abs(r2.value()) < 1e-7);
  for (int mode = 0; mode < 2; ++mode) {
    set_mir_beta_exact(mode);
    const MirBetaCounts c0 = mir_beta_counts();
    int boxes = 0, ncuts = 0, cut_off = 0;
    double worst = 0.0;
    for (int l0 = 0; l0 <= 1; ++l0)
      for (int u0 = 1; u0 <= 4; ++u0)
        for (int l1 = 0; l1 <= 1; ++l1)
          for (int u1 = 1; u1 <= 2; ++u1)
            for (int l2 = 0; l2 <= 1; ++l2) {
              MipProblem p = p0;
              p.col_lb[0] = l0, p.col_ub[0] = u0, p.col_lb[1] = l1, p.col_ub[1] = u1, p.col_lb[2] = l2;
              DualSimplex lp;
              lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
              if (lp.solve(LpOptions()) != LpStatus::Optimal) continue;
              ++boxes;
              std::vector<double> xs(lp.x(), lp.x() + n + lp.num_rows());
              CutData data;
              data.build(p);
              const SepaContext ctx{p, lp, xs.data(), p.num_rows(), data, 0};
              std::vector<Cut> cuts;
              make_tableau_mir_separator()->separate(ctx, cuts);
              for (Cut& c : cuts) {
                if (!clean_cut(c, p.col_lb, p.col_ub, 1 << 30)) continue;
                ++ncuts;
                milp_test::ExactSum act;
                for (size_t k = 0; k < c.idx.size(); ++k) act.add(c.val[k], opt[c.idx[k]]);
                act.add(-c.rhs);
                if (act.sign() > 0) {
                  ++cut_off, worst = std::max(worst, act.value());
                  std::printf("    box x0 [%d,%d] x1 [%d,%d] x2 >= %d: %s cut off the optimum by %g\n", l0, u0, l1,
                              u1, l2, c.origin, act.value());
                }
              }
            }
    const MirBetaCounts c1 = mir_beta_counts();
    std::printf("  MILP_MIR_BETA_EXACT=%d: %d boxes, %d tableau cuts, %d cut off the optimum (by up to %g); tmir "
                "checked with the entries' rounding %lld, relaxed for it %lld\n",
                mode, boxes, ncuts, cut_off, worst, c1.tcuts - c0.tcuts, c1.tdecided - c0.tdecided);
    CHECK(boxes > 0);
    CHECK(ncuts > 0);
    if (mode == 0) {  // MILP_TMIR_EXACT alone: the cuts lose the entry's 1.2e-5
      CHECK(cut_off > 0);
      CHECK(worst > 1e-5);
      CHECK_EQ(c1.tcuts - c0.tcuts, 0LL);
    } else {
      CHECK_EQ(cut_off, 0);
      CHECK(c1.tdecided - c0.tdecided > 0);
    }
  }
}
