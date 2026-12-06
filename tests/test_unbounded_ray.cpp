// Tests for the check of the dual simplex's Unbounded verdicts (DualSimplex::unbounded_verified, T-0048): a
// primal loop that claims Unbounded on a bounded LP (forced through the test hook set_test_unbounded, which makes
// the ratio test report that no row blocks, as an alpha from a bad factorization would) does not end the solve,
// and truly unbounded LPs still end Unbounded, with a ray that is one.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

#include "milp/lp/simplex.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Lp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
  Index m = 0, n = 0;
};

// min c^T x, A x >= b, x >= 0 with A >= 0 and c > 0: bounded, and the slack basis is dual feasible (no dual phase
// 1, so the first primal loop of a solve is the clean-up after the perturbation's removal). Costs near 1 that
// differ by 1e-7 to 1e-5: the perturbed costs often order them otherwise than the true ones, and the clean-up
// has dual infeasibilities to repair.
Lp covering_lp(std::mt19937& rng, Index m, Index n) {
  Lp lp;
  lp.m = m, lp.n = n;
  std::vector<Index> J, I;
  std::vector<double> V;
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (Index j = 0; j < n; ++j) {
    for (Index i = 0; i < m; ++i) {
      if (rng() % 100 < 35) J.push_back(j), I.push_back(i), V.push_back(1.0 + static_cast<double>(rng() % 3));
    }
    lp.c.push_back(1.0 + std::pow(10.0, -7.0 + 2.0 * u(rng)));
    lp.cl.push_back(0.0);
    lp.cu.push_back(kInf);
  }
  for (Index i = 0; i < m; ++i) {
    J.push_back(rng() % n), I.push_back(i), V.push_back(1.0);  // every row can be covered
    lp.rl.push_back(1.0 + static_cast<double>(rng() % 4));
    lp.ru.push_back(kInf);
  }
  lp.A = SparseMatrix::from_triplets(n, m, J, I, V);
  return lp;
}

// Random LP with free, half-bounded and boxed columns and one- and two-sided rows: often unbounded.
Lp open_lp(std::mt19937& rng, Index m, Index n) {
  Lp lp;
  lp.m = m, lp.n = n;
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j) {
    for (Index i = 0; i < m; ++i) {
      if (rng() % 100 < 40) J.push_back(j), I.push_back(i), V.push_back(static_cast<int>(rng() % 11) - 5);
    }
    lp.c.push_back(static_cast<int>(rng() % 11) - 5);
    const int kind = rng() % 4;
    lp.cl.push_back(kind == 0 ? -kInf : kind == 3 ? -static_cast<double>(rng() % 3) : 0.0);
    lp.cu.push_back(kind == 3 ? static_cast<double>(1 + rng() % 3) : kind == 2 ? static_cast<double>(1 + rng() % 5) : kInf);
  }
  for (Index i = 0; i < m; ++i) {
    const int kind = rng() % 3;
    lp.rl.push_back(kind == 1 ? -kInf : -static_cast<double>(rng() % 10));
    lp.ru.push_back(kind == 2 ? kInf : static_cast<double>(rng() % 10));
  }
  lp.A = SparseMatrix::from_triplets(n, m, J, I, V);
  return lp;
}

// d is a ray of the LP: every column and row moves only towards an infinite side (entries up to tol relative
// to the largest |d_j| count as zero) and c^T d < 0.
bool is_ray(const Lp& lp, const std::vector<double>& d, double* obj_out) {
  if (static_cast<Index>(d.size()) != lp.n) return false;
  double big = 0.0, obj = 0.0;
  for (Index j = 0; j < lp.n; ++j) big = std::max(big, std::abs(d[j]));
  if (!(big > 0.0)) return false;
  const double tol = 1e-8 * big;
  for (Index j = 0; j < lp.n; ++j) {
    if ((d[j] > tol && is_finite(lp.cu[j])) || (d[j] < -tol && is_finite(lp.cl[j]))) return false;
    obj += lp.c[j] * d[j];
  }
  std::vector<double> r(lp.m, 0.0);
  for (Index j = 0; j < lp.n; ++j) {
    for (Index p = lp.A.begin(j); p < lp.A.end(j); ++p) r[lp.A.index[p]] += lp.A.value[p] * d[j];
  }
  for (Index i = 0; i < lp.m; ++i) {
    if ((r[i] > tol && is_finite(lp.ru[i])) || (r[i] < -tol && is_finite(lp.rl[i]))) return false;
  }
  *obj_out = obj;
  return obj < -1e-9 * big;
}

// MILP_LP_PRIMAL_COLD (a measurement switch): a solve from the slack basis runs the primal simplex first, whose
// ratio tests take the hook's claims; its Unbounded never leaves run() (the dual simplex goes on), so the tests
// of the hook below, which expect the claim in the clean-up, do not apply.
bool primal_cold_on() {
  const char* v = std::getenv("MILP_LP_PRIMAL_COLD");
  return v && std::atof(v) != 0.0;
}

}  // namespace

// The clean-up's first ratio test claims Unbounded on a bounded LP: the ray fails the check (a row blocks in
// the fresh column), the solve goes on and ends optimal at the objective of a solve without the hook.
TEST(unbounded_ray_cleanup_claim_on_bounded_lp_is_not_returned) {
  // Without the check the claims are returned.
  if (!DualSimplex::unbounded_check_enabled() || primal_cold_on()) return;
  std::mt19937 rng(11);
  int fired = 0;
  for (int t = 0; t < 1000 && fired < 25; ++t) {
    const Lp lp = covering_lp(rng, 4 + rng() % 12, 6 + rng() % 20);
    DualSimplex ref;
    ref.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    REQUIRE(ref.solve(LpOptions{}) == LpStatus::Optimal);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    s.set_test_unbounded(1);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = s.solve(LpOptions{});
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    if (s.test_unbounded_left() != 0) continue;  // no primal ratio test in this solve
    ++fired;
    // The only primal loops of this solve: the clean-up, and what goes on after it (the counter counts
    // primal_loop's clean-ups, not those of primal2_loop with MILP_LP_PRIMAL2=1).
    const char* p2 = std::getenv("MILP_LP_PRIMAL2");
    if (!(p2 && std::atoi(p2) == 1)) CHECK(c1.cleanups > c0.cleanups);
    CHECK(c1.unbounded_checked - c0.unbounded_checked >= 1);
    CHECK(c1.unbounded_failed - c0.unbounded_failed >= 1);
    CHECK(st == LpStatus::Optimal);
    std::vector<double> d;
    CHECK(!s.primal_ray(d));
    if (st == LpStatus::Optimal) CHECK_NEAR(s.objective(), ref.objective(), 1e-6 * (1.0 + std::abs(ref.objective())));
  }
  CHECK(fired >= 10);
}

// Every primal ratio test claims Unbounded: each claim fails the check, and the third failure ends the solve
// with NumericalError (never Unbounded).
TEST(unbounded_ray_repeated_claims_end_in_numerical_error) {
  if (!DualSimplex::unbounded_check_enabled() || primal_cold_on()) return;
  std::mt19937 rng(12);
  int fired = 0;
  for (int t = 0; t < 1000 && fired < 10; ++t) {
    const Lp lp = covering_lp(rng, 4 + rng() % 12, 6 + rng() % 20);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    s.set_test_unbounded(1000);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = s.solve(LpOptions{});
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    if (s.test_unbounded_left() == 1000) continue;
    ++fired;
    CHECK(st != LpStatus::Unbounded);
    CHECK(st == LpStatus::NumericalError);
    CHECK(std::string(s.fail_reason()) == "unverified unbounded ray");
    CHECK(c1.unbounded_failed - c0.unbounded_failed == 3);
  }
  CHECK(fired >= 5);
}

// Truly unbounded LPs end Unbounded with a ray that is one; no check fails on them. Bounded ones are not
// touched by the check.
TEST(unbounded_ray_true_unbounded_lps_keep_their_verdict) {
  if (!DualSimplex::unbounded_check_enabled()) return;
  {
    // min -x s.t. x - y <= 1, x, y >= 0: the ray (1, 1).
    Lp lp;
    lp.m = 1, lp.n = 2;
    lp.A = SparseMatrix::from_triplets(2, 1, {0, 1}, {0, 0}, {1.0, -1.0});
    lp.c = {-1.0, 0.0}, lp.cl = {0.0, 0.0}, lp.cu = {kInf, kInf}, lp.rl = {-kInf}, lp.ru = {1.0};
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Unbounded);
    std::vector<double> d;
    REQUIRE(s.primal_ray(d));
    double obj = 0.0;
    CHECK(is_ray(lp, d, &obj));
    CHECK(d[0] > 0.0 && d[1] > 0.0);
  }
  std::mt19937 rng(13);
  int unbounded = 0, optimal = 0;
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  for (int t = 0; t < 400; ++t) {
    const Lp lp = open_lp(rng, 1 + rng() % 15, 1 + rng() % 20);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    const LpStatus st = s.solve(LpOptions{});
    CHECK(st != LpStatus::NumericalError);
    std::vector<double> d;
    if (st == LpStatus::Unbounded) {
      ++unbounded;
      REQUIRE(s.primal_ray(d));
      double obj = 0.0;
      if (!CHECK(is_ray(lp, d, &obj))) std::printf("  case %d: not a ray (c^T d %.3g)\n", t, obj);
      // Feasible (zero costs: not infeasible), so unbounded.
      DualSimplex f;
      f.load(lp.A, std::vector<double>(lp.n, 0.0), lp.cl, lp.cu, lp.rl, lp.ru);
      CHECK(f.solve(LpOptions{}) == LpStatus::Optimal);
    } else {
      CHECK(!s.primal_ray(d));
      optimal += st == LpStatus::Optimal;
    }
  }
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  CHECK(unbounded >= 40);
  CHECK(optimal >= 40);
  CHECK(c1.unbounded_checked - c0.unbounded_checked >= unbounded);
  CHECK(c1.unbounded_failed == c0.unbounded_failed);
  std::printf("  %d unbounded, %d optimal of 400\n", unbounded, optimal);
}

namespace {

// The LP of T-0110's conflict fuzz seed 1110001 #10458 (T-0147): a free f (cost 2e-7) only in
// -2e9 y0 + 5.79e8 y3 + 0.534 f = 20655 (and with -1.9e-11 in a knapsack), so the [0, 1] columns y0 and y3 bound
// f. y0's bounds: [y0_lb, 1].
Lp case10458_lp(double y0_lb) {
  Lp lp;
  lp.m = 3, lp.n = 14;
  // Columns y0..y3, f, u0..u8; rows def, kn0, guard0.
  const double u_guard[9] = {-72285006.19460002, -56101795.85252538, -83073813.08931644,
                             -98178142.74191943, -96020381.36297613, -21038173.44469702,
                             -27511457.58152687, -78758290.33142987, -88468216.53667465};
  std::vector<Index> J = {0, 0, 1, 1, 2, 3, 3, 4, 4};
  std::vector<Index> I = {0, 1, 1, 2, 1, 0, 1, 0, 1};
  std::vector<double> V = {-2e9, 3.0, 5.0, 420763468.8939404, 1.0, 578879940.0990157, 14.0,
                           0.5342861155674304, -1.8587646811541162e-11};
  for (Index k = 0; k < 9; ++k) J.push_back(5 + k), I.push_back(2), V.push_back(u_guard[k]);
  lp.A = SparseMatrix::from_triplets(lp.n, lp.m, J, I, V);
  lp.c = {-1.0, -5.0, -5.0, -9.0, 2.0697784964099432e-07, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.cl.assign(lp.n, 0.0), lp.cu.assign(lp.n, 1.0);
  lp.cl[0] = y0_lb;
  lp.cl[4] = -kInf, lp.cu[4] = kInf;
  lp.rl = {20654.975394257683, -kInf, 0.0}, lp.ru = {20654.975394257683, 7.0, 0.0};
  return lp;
}

// The same LP with f eliminated through def and guard0 dropped (the u columns, cost 0, meet any y1 in [0, 1]):
// min -y0 - 5 y1 - 5 y2 - 9 y3 + cf f(y) s.t. 3 y0 + 5 y1 + y2 + 14 y3 + kf f(y) <= 7, f(y) = (b + 2e9 y0 - a3 y3)
// / af. Coefficients near 1: the reference for case10458_lp.
Lp case10458_reduced() {
  const double af = 0.5342861155674304, b = 20654.975394257683, a3 = 578879940.0990157;
  const double cf = 2.0697784964099432e-07, kf = -1.8587646811541162e-11;
  Lp lp;
  lp.m = 1, lp.n = 4;
  lp.A = SparseMatrix::from_triplets(4, 1, {0, 1, 2, 3}, {0, 0, 0, 0},
                                     {3.0 + kf * 2e9 / af, 5.0, 1.0, 14.0 - kf * a3 / af});
  lp.c = {-1.0 + cf * 2e9 / af, -5.0, -5.0, -9.0 - cf * a3 / af};
  lp.cl.assign(4, 0.0), lp.cu.assign(4, 1.0);
  lp.rl = {-kInf}, lp.ru = {7.0 - kf * b / af};
  return lp;
}

}  // namespace

// T-0147: the #10458 LP under every fixing of y0..y3 (free, 0 or 1), warm from the root's basis and cold. Never
// Unbounded (the binaries bound f): the ray the primal clean-up found moved y0 by 2.7e-10 per unit of f (0.54 in
// def), an entry the check took for zero; the old rule (MILP_UNB_RAY_OLD=1) answers Unbounded at the root and in
// 18 of these solves. Optimal at the reduced LP's objective, Infeasible only where it is infeasible.
// NumericalError ("unverified infeasibility proof", 33 of the 162 cold solves, 69 with the old rule) is another
// class (T-0147's out of scope) and is only counted.
TEST(unbounded_ray_case10458_fixings_never_unbounded) {
  if (!DualSimplex::unbounded_check_enabled()) return;
  const Lp lp = case10458_lp(0.0), red = case10458_reduced();
  const double obj0 = 2.0697784964099432e-07 * 20654.975394257683 / 0.5342861155674304;  // cf b / af
  DualSimplex root;
  root.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
  CHECK(root.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(root.objective(), -116.4510407, 1e-6);
  const Basis b = root.get_basis();
  int optimal = 0, infeasible = 0, numerical = 0;
  for (int pat = 0; pat < 81; ++pat) {
    DualSimplex ref;
    ref.load(red.A, red.c, red.cl, red.cu, red.rl, red.ru);
    for (int k = 0, p = pat; k < 4; ++k, p /= 3) {
      if (p % 3 != 2) ref.set_col_bounds(k, p % 3, p % 3);
    }
    const LpStatus rst = ref.solve(LpOptions{});
    REQUIRE(rst == LpStatus::Optimal || rst == LpStatus::Infeasible);
    for (int warm = 0; warm < 2; ++warm) {
      DualSimplex s;
      s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
      if (warm) s.set_basis(b);
      for (int k = 0, p = pat; k < 4; ++k, p /= 3) {
        if (p % 3 != 2) s.set_col_bounds(k, p % 3, p % 3);
      }
      const LpStatus st = s.solve(LpOptions{});
      if (st == LpStatus::NumericalError) {
        ++numerical;
        continue;
      }
      if (!CHECK(st == rst)) {
        std::printf("  pattern %d warm %d: %s, reference %s\n", pat, warm, to_string(st), to_string(rst));
        continue;
      }
      if (st == LpStatus::Optimal) {
        ++optimal;
        const double want = ref.objective() + obj0;
        if (!CHECK_NEAR(s.objective(), want, 1e-6 * (1.0 + std::abs(want))))
          std::printf("  pattern %d warm %d: %.10g, reference %.10g\n", pat, warm, s.objective(), want);
      } else {
        ++infeasible;
      }
    }
  }
  CHECK(optimal >= 60);
  std::printf("  %d optimal, %d infeasible, %d numerical errors of 162\n", optimal, infeasible, numerical);
}

// T-0147, coefficients of 1e9: the #10458 LP with y0 free below is unbounded (f to -inf with y0 by 2.7e-10 per unit
// of f, towards its infinite side). It stays Unbounded, with a ray that is one, under fixings of y1 and y2 (free, 0
// or 1) with y3 free or 0, warm from the basis of the LP with y0 in [0, 1] and cold. (y3 fixed at 1 ends
// Infeasible, also unbounded: an older fault of another verdict, the same with the old rule and without the check.)
TEST(unbounded_ray_case10458_free_y0_stays_unbounded) {
  if (!DualSimplex::unbounded_check_enabled()) return;
  const Lp lp = case10458_lp(-kInf);
  int unbounded = 0;
  for (int pat = 0; pat < 18; ++pat) {
    for (int warm = 0; warm < 2; ++warm) {
      DualSimplex s;
      s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
      if (warm) {
        DualSimplex r;
        r.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
        r.set_col_bounds(0, 0.0, 1.0);
        CHECK(r.solve(LpOptions{}) == LpStatus::Optimal);
        s.set_basis(r.get_basis());
      }
      for (int k = 1, p = pat; k < 3; ++k, p /= 3) {
        if (p % 3 != 2) s.set_col_bounds(k, p % 3, p % 3);
      }
      if (pat < 9) s.set_col_bounds(3, 0.0, 0.0);
      const LpStatus st = s.solve(LpOptions{});
      if (!CHECK(st == LpStatus::Unbounded)) {
        std::printf("  pattern %d warm %d: %s\n", pat, warm, to_string(st));
        continue;
      }
      ++unbounded;
      std::vector<double> d;
      REQUIRE(s.primal_ray(d));
      double obj = 0.0;
      if (!CHECK(is_ray(lp, d, &obj))) std::printf("  pattern %d warm %d: not a ray (c^T d %.3g)\n", pat, warm, obj);
      CHECK(d[4] < 0.0 && d[0] < 0.0);
    }
  }
  std::printf("  %d unbounded of 36\n", unbounded);
}
