// MILP_CUT_ROWTOL=128 (T-0262, the lazy form; cut.hpp's cut_row_lazy, DualSimplex::set_row_carry): a carried cut row
// stays tight in the LP, and its carry d_c is charged where a decision rests on it. The safe bound drops by
// D = sum |y_c| d_c; a cutoff stop or a Farkas ray that holds only without D widens the carried rows to b + d_c and the
// dual simplex goes on; tighten_carried_rows restores the sides; add_rows / remove_rows keep the state; a conflict
// derived from an LP proof takes the side b + d_c. Under 64 alone (counting only) nothing changes.

#include <algorithm>
#include <cmath>
#include <vector>

#include "milp/lp/simplex.hpp"
#include "milp/search/branch_score.hpp"
#include "milp/search/conflict.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// min -x - y s.t. x + y <= 1 (row 0, a cut carrying d), 0 <= x, y <= 1: optimum -1 with the row's multiplier -1;
// at the widened side 1 + d the optimum is -1 - d.
void load_one_cut(DualSimplex& s, double d) {
  const SparseMatrix A = SparseMatrix::from_triplets(2, 1, {0, 1}, {0, 0}, {1.0, 1.0});  // by column
  s.load(A, {-1.0, -1.0}, {0.0, 0.0}, {1.0, 1.0}, {-kInf}, {1.0});
  s.set_row_carry(0, d);
}

// The row's upper side (unscaled) as the LP has it now.
double row_upper(const DualSimplex& s, Index i) { return -s.var_lower(s.num_cols() + i); }

}  // namespace

TEST(cut_rowtol_lazy_safe_bound_charges_the_carry) {
  constexpr double d = 1e-3;
  {
    milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "128");
    DualSimplex s;
    load_one_cut(s, d);
    CHECK(s.carry_lazy());
    CHECK_EQ(s.lazy_carry(0), d);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    CHECK_NEAR(s.objective(), -1.0, 1e-12);
    bool below = false;
    const double sb = s.safe_objective(1e-7, &below);
    CHECK(!below);  // the LP's own bound confirms its objective
    CHECK(sb <= -1.0 - d);  // less D = |y| d (rounded down)
    CHECK_NEAR(sb, -1.0 - d, 1e-12);
    CHECK(s.safe_carry() >= d);
    CHECK_NEAR(s.safe_carry(), d, 1e-15);
    CHECK_EQ(s.safe_uncarried(), s.objective());
    // The charge on given multipliers.
    CHECK(s.safe_bound(s.row_duals(), 1e-7) <= -1.0 - d);
  }
  {
    // 64 alone: the carry is kept, nothing charged.
    milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "64");
    DualSimplex s;
    load_one_cut(s, d);
    CHECK(!s.carry_lazy());
    CHECK_EQ(s.row_carry(0), d);
    CHECK_EQ(s.lazy_carry(0), 0.0);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    bool below = true;
    CHECK_EQ(s.safe_objective(1e-7, &below), s.objective());
    CHECK(!below);
    CHECK_EQ(s.safe_carry(), 0.0);
  }
}

TEST(cut_rowtol_lazy_cutoff_stop_widens_and_goes_on) {
  constexpr double d = 1e-3;
  for (int lazy = 0; lazy < 2; ++lazy) {
    milp_test::ScopedEnv env("MILP_CUT_ROWTOL", lazy ? "128" : "64");
    DualSimplex s;
    load_one_cut(s, d);
    s.set_cutoff_inc(true);  // the cutoff test on every iteration (the first one at the warm start)
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    // A cutoff between the optimum with the carry (-1.001) and without it (-1): the stop holds only without D.
    LpOptions opt;
    opt.objective_cutoff = -1.0 - d / 2;
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = s.solve(opt);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    if (!lazy) {
      CHECK(st == LpStatus::CutoffReached);
      CHECK(!s.carry_widened());
      continue;
    }
    // The rows widened to 1 + d, the dual simplex went on to the widened LP's optimum (below the cutoff).
    REQUIRE(st == LpStatus::Optimal);
    CHECK(s.carry_widened());
    CHECK_NEAR(s.objective(), -1.0 - d, 1e-12);
    CHECK(row_upper(s, 0) >= 1.0 + d);
    CHECK_NEAR(row_upper(s, 0), 1.0 + d, 1e-15);
    CHECK_EQ(s.lazy_carry(0), 0.0);  // charged by the side now
    CHECK_EQ(s.row_carry(0), d);
    CHECK_EQ(c1.carry_stops - c0.carry_stops, 1);
    CHECK_EQ(c1.carry_rows - c0.carry_rows, 1);
    bool below = false;
    CHECK_EQ(s.safe_objective(1e-7, &below), s.objective());  // nothing left to charge
    CHECK_EQ(s.safe_carry(), 0.0);
    // Tightened again: the side 1, the carry charged; a cutoff below the carried bound stops as before.
    s.tighten_carried_rows();
    CHECK(!s.carry_widened());
    CHECK_EQ(row_upper(s, 0), 1.0);
    CHECK_EQ(s.lazy_carry(0), d);
    opt.objective_cutoff = -1.0 - 2 * d;
    const DualSimplex::CheckCounts c2 = DualSimplex::check_counts();
    CHECK(s.solve(opt) == LpStatus::CutoffReached);
    CHECK(!s.carry_widened());
    CHECK_EQ(DualSimplex::check_counts().carry_stops, c2.carry_stops);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    CHECK_NEAR(s.objective(), -1.0, 1e-12);
  }
}

TEST(cut_rowtol_lazy_ray_at_the_tight_side_widens) {
  // x + y <= 1 (row 0, a cut carrying 1e-3) and x + y >= 1.0005 (row 1, a model row): infeasible at the tight side
  // by 5e-4, feasible at 1 + 1e-3.
  constexpr double d = 1e-3;
  const SparseMatrix A = SparseMatrix::from_triplets(2, 2, {0, 0, 1, 1}, {0, 1, 0, 1}, {1.0, 1.0, 1.0, 1.0});
  for (int lazy = 0; lazy < 2; ++lazy) {
    milp_test::ScopedEnv env("MILP_CUT_ROWTOL", lazy ? "128" : "64");
    DualSimplex s;
    s.load(A, {1.0, 1.0}, {0.0, 0.0}, {1.0, 1.0}, {-kInf, 1.0005}, {1.0, kInf});
    s.set_row_carry(0, d);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = s.solve(LpOptions{});
    if (!lazy) {
      CHECK(st == LpStatus::Infeasible);
      continue;
    }
    REQUIRE(st == LpStatus::Optimal);
    CHECK_NEAR(s.objective(), 1.0005, 1e-12);
    CHECK(s.carry_widened());
    CHECK_EQ(DualSimplex::check_counts().carry_rays - c0.carry_rays, 1);
    // Farther than the carry: a ray that holds with it (verified, Infeasible).
    s.tighten_carried_rows();
    s.set_row_bounds(1, 1.01, kInf);
    CHECK(s.solve(LpOptions{}) == LpStatus::Infeasible);
    CHECK(s.farkas_margin() > 0.0);
  }
}

TEST(cut_rowtol_lazy_rows_added_and_removed_keep_their_sides) {
  milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "128");
  // Rows 0..2: x + y <= 1 (carry 1e-3), x <= 0.9 (carry 2e-3), y <= 0.8 (no carry).
  const SparseMatrix A = SparseMatrix::from_triplets(2, 3, {0, 0, 1, 1}, {0, 1, 0, 2}, {1.0, 1.0, 1.0, 1.0});
  DualSimplex s;
  s.load(A, {-1.0, -1.0}, {0.0, 0.0}, {1.0, 1.0}, {-kInf, -kInf, -kInf}, {1.0, 0.9, 0.8});
  s.set_row_carry(0, 1e-3);
  s.set_row_carry(1, 2e-3);
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_EQ(s.widen_carried_rows(), 2);
  CHECK_NEAR(row_upper(s, 0), 1.001, 1e-15);
  CHECK_NEAR(row_upper(s, 1), 0.902, 1e-15);
  CHECK_EQ(row_upper(s, 2), 0.8);
  CHECK_EQ(s.widen_carried_rows(), 0);  // nothing left tight
  // A new row with its own carry, then row 0 removed: the widened row 1 (now 0) keeps its tight side.
  s.add_rows(1, {0, 1}, {1}, {1.0}, {-kInf}, {0.7});
  s.set_row_carry(3, 4e-3);
  CHECK_EQ(s.lazy_carry(3), 4e-3);
  s.remove_rows({0});
  REQUIRE(s.num_rows() == 3);
  CHECK_EQ(s.row_carry(0), 2e-3);
  CHECK_EQ(s.lazy_carry(0), 0.0);
  CHECK_EQ(s.lazy_carry(2), 4e-3);
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  s.tighten_carried_rows();
  CHECK_EQ(row_upper(s, 0), 0.9);
  CHECK_EQ(row_upper(s, 1), 0.8);
  CHECK_EQ(row_upper(s, 2), 0.7);
  CHECK_EQ(s.lazy_carry(0), 2e-3);
  // A widened row given new sides is tight at them; a widened row given a new carry goes back to its tight side.
  CHECK_EQ(s.widen_carried_rows(), 2);
  s.set_row_bounds(0, -kInf, 0.95);
  CHECK_EQ(row_upper(s, 0), 0.95);
  CHECK_EQ(s.lazy_carry(0), 2e-3);
  s.set_row_carry(2, 1e-3);
  CHECK_EQ(row_upper(s, 2), 0.7);
  CHECK_EQ(s.lazy_carry(2), 1e-3);
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(s.objective(), -1.65, 1e-12);  // x <= 0.95 and y <= 0.7, both tight
}

TEST(cut_rowtol_lazy_conflict_takes_the_relaxed_side) {
  // Continuous x, y in [0, 1] globally, at the node x, y >= 0.4; the cut row x + y <= 0.79 proves the node
  // infeasible with mu = 1. With the carry d the proof is x + y <= 0.79 + d (no proof once d >= 0.01).
  const std::vector<char> is_int{0, 0};
  const std::vector<double> glb{0.0, 0.0}, gub{1.0, 1.0}, cost{0.0, 0.0};
  const SparseMatrix A = SparseMatrix::from_triplets(2, 1, {0, 1}, {0, 0}, {1.0, 1.0});
  const std::vector<double> mu{1.0};
  ConflictOptions copt;
  for (const char* rowtol : {"64", "128"}) {
    milp_test::ScopedEnv env("MILP_CUT_ROWTOL", rowtol);
    const bool lazy = rowtol[0] == '1';
    for (const double d : {0.005, 0.02}) {
      DualSimplex lp;
      lp.load(A, cost, {0.4, 0.4}, {1.0, 1.0}, {-kInf}, {0.79});
      lp.set_row_carry(0, d);
      Conflict c;
      const bool ok = derive_conflict(lp, mu, 0.0, cost, kInf, is_int, glb, gub, copt, c);
      if (lazy && d > 0.01) {
        CHECK(!ok);
        continue;
      }
      REQUIRE(ok);
      REQUIRE(c.idx.size() == 2 && c.val[0] > 0.0);
      // clean_cut scales the proof and relaxes its side a little: the side per unit of x's coefficient.
      const double side = c.rhs / c.val[0], want = lazy ? 0.79 + d : 0.79;
      CHECK(side >= want);
      CHECK_NEAR(side, want, 1e-8);
      CHECK(!c.violated_by({0.4, 0.39 + (lazy ? d : 0.0)}, 0.0));
    }
  }
}

// The implied sides (side_lo / side_hi: row_side, lagr_side, prop_rounds, so build_prop and build_cut_prop) take a
// tight carried row at b + d_c, rounded outward, and a widened row at its widened side (no second carry); 64 alone:
// the tight side.
TEST(cut_rowtol_lazy_implied_sides_take_the_carry) {
  constexpr double d = 1e-3;
  {
    milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "128");
    DualSimplex s;
    load_one_cut(s, d);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    const double us = s.row_unscale(0);
    const double hi = s.side_hi(0);
    CHECK_NEAR(row_upper(s, 0), 1.0, 1e-15);  // the LP keeps the tight side
    CHECK(hi * us > 1.0 + d);                  // b + d_c, rounded outward
    CHECK_NEAR(hi * us, 1.0 + d, 1e-15);
    CHECK(!std::isfinite(s.side_lo(0)));       // an infinite side stays so
    REQUIRE(s.widen_carried_rows() == 1);
    CHECK_EQ(s.lazy_carry(0), 0.0);
    CHECK_NEAR(s.side_hi(0) * us, row_upper(s, 0), 1e-15);  // the widened side as it stands
    CHECK(s.side_hi(0) * us < 1.0 + 1.5 * d);                // not 1 + 2 d
    s.tighten_carried_rows();
    CHECK_EQ(s.side_hi(0), hi);
  }
  {
    milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "64");
    DualSimplex s;
    load_one_cut(s, d);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    CHECK_NEAR(s.side_hi(0) * s.row_unscale(0), 1.0, 1e-15);
  }
}

// Strong branching (root_sb_bound_, the root's children, MILP_SB_BOUNDS) lifts a child to obj + gain, the gain
// max(z - obj, 0) with z the probe's safe bound. Under the lazy form obj is the tight LP's objective, D above the
// node's bound: a degenerate child (gain 0) would be lifted above its optimum with the cut at b + d_c. sb_child_bound
// lifts it to nothing there; off, obj + gain as before.
TEST(cut_rowtol_lazy_strong_branching_gain_zero_lifts_nothing) {
  CHECK_EQ(sb_child_bound(-1.0, 0.0, false), -1.0);
  CHECK_EQ(sb_child_bound(-1.0, 0.25, false), -0.75);
  CHECK(sb_child_bound(-1.0, 0.0, true) == -kInf);
  CHECK_EQ(sb_child_bound(-1.0, 0.25, true), -0.75);
  constexpr double d = 1e-3;
  milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "128");
  DualSimplex s;
  load_one_cut(s, d);
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  const double obj = s.objective();           // -1, the tight LP's
  const double bnd = s.safe_objective(1e-7);  // -1 - d, the node's bound
  CHECK(bnd < obj);
  // The child y <= 0.5, as probe() sees it: the LP optimum stays -1 (x = y = 0.5 or x = 1, y = 0), its safe bound
  // -1 - d, so the gain is 0. With the cut at 1 + d the child's optimum is -1 - d (x = 1, y = d).
  s.set_col_bounds(1, 0.0, 0.5);
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(s.objective(), -1.0, 1e-12);
  const double z = s.safe_objective(1e-7);
  const double gain = std::max(z - obj, 0.0);
  CHECK_EQ(gain, 0.0);
  const double widened = -1.0 - d;
  CHECK(obj + gain > widened);                    // the old lift: above the child's optimum
  CHECK(sb_child_bound(obj, gain, true) == -kInf);  // no lift: the child keeps the parent's bound
  CHECK(std::max(bnd, sb_child_bound(obj, gain, true)) <= widened);
}

// MILP_CARRY_WAIVE (T-0483, DualSimplex::set_carry_waive): a D of at most the tolerance is not charged on the
// objective bound, a larger one whole; safe_bound itself stays charged. Copies (the workers' LPs) keep the tolerance.
TEST(carry_waive_safe_bound) {
  milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "128");
  constexpr double tol = DualSimplex::kCarryWaive;
  for (const double d : {tol / 2, 2 * tol}) {
    DualSimplex a;
    CHECK_EQ(a.carry_waive(), 0.0);  // the default: none
    a.set_carry_waive(tol);
    load_one_cut(a, d);
    DualSimplex s = a;
    CHECK_EQ(s.carry_waive(), tol);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    bool below = true;
    const double sb = s.safe_objective(1e-7, &below);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    CHECK(!below);
    const bool waived = d <= tol;
    if (waived) {
      CHECK_EQ(sb, s.objective());
      CHECK_EQ(s.safe_carry(), 0.0);
    } else {
      CHECK(sb <= -1.0 - d);
      CHECK(s.safe_carry() >= d);
    }
    CHECK_EQ(s.safe_uncarried(), s.objective());
    CHECK_EQ(c1.waive_bounds - c0.waive_bounds, waived ? 1 : 0);
    CHECK_EQ(c1.waive_charged - c0.waive_charged, waived ? 0 : 1);
    CHECK(s.safe_bound(s.row_duals(), 1e-7) <= -1.0 - d);
  }
}

// =2: the tolerance relative to the bound where that is above 1, the offset counted (the LP's optimum is -1).
TEST(carry_waive_relative) {
  milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "128");
  constexpr double tol = DualSimplex::kCarryWaive;
  for (const bool relative : {false, true}) {
    for (const double offset : {0.0, -16.0, 1.0}) {
      const double size = relative ? std::max(1.0, std::abs(-1.0 + offset)) : 1.0;  // 1, 17, 1 (the bound 0)
      for (const double f : {0.5, 2.0}) {
        const double d = f * size * tol;
        DualSimplex a;
        a.set_carry_waive(tol, relative);
        load_one_cut(a, d);
        a.set_objective_offset(offset);
        DualSimplex s = a;
        CHECK_EQ(s.carry_waive_relative(), relative);
        REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
        CHECK_EQ(s.safe_objective(1e-7) == s.objective(), f < 1.0);
      }
    }
  }
}

TEST(carry_waive_cutoff_stop) {
  milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "128");
  constexpr double tol = DualSimplex::kCarryWaive, d = tol / 2;
  for (const bool waive : {false, true}) {
    DualSimplex s;
    load_one_cut(s, d);
    if (waive) s.set_carry_waive(tol);
    s.set_cutoff_inc(true);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    LpOptions opt;
    opt.objective_cutoff = -1.0 - d / 2;  // between the optimum with the carry and without it
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = s.solve(opt);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    CHECK(st == (waive ? LpStatus::CutoffReached : LpStatus::Optimal));
    CHECK_EQ(s.carry_widened(), !waive);
    CHECK_EQ(c1.carry_stops - c0.carry_stops, waive ? 0 : 1);
    CHECK_EQ(c1.waive_lagr - c0.waive_lagr, waive ? 1 : 0);
    if (waive) CHECK(s.cutoff_lagrangian() > opt.objective_cutoff);
  }
}

TEST(carry_waive_leaves_rays_and_conflict_sides_charged) {
  // The ray test above with a carry inside the tolerance: infeasible at the tight side by d / 2 only.
  milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "128");
  constexpr double d = 1e-3;
  const SparseMatrix A = SparseMatrix::from_triplets(2, 2, {0, 0, 1, 1}, {0, 1, 0, 1}, {1.0, 1.0, 1.0, 1.0});
  DualSimplex s;
  s.load(A, {1.0, 1.0}, {0.0, 0.0}, {1.0, 1.0}, {-kInf, 1.0 + d / 2}, {1.0, kInf});
  s.set_row_carry(0, d);
  s.set_carry_waive(1.0);
  CHECK_EQ(s.lazy_carry(0), d);                            // what a conflict and cut propagation take
  CHECK(s.side_hi(0) * s.row_unscale(0) > 1.0 + 0.9 * d);  // the implied sides
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(s.objective(), 1.0 + d / 2, 1e-12);
  CHECK(s.carry_widened());
  CHECK_EQ(DualSimplex::check_counts().carry_rays - c0.carry_rays, 1);
}
