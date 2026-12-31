// Tests for the check of the dual simplex's Unbounded verdicts (DualSimplex::unbounded_verified, T-0048): a
// primal loop that claims Unbounded on a bounded LP (forced through the test hook set_test_unbounded, which makes
// the ratio test report that no row blocks, as an alpha from a bad factorization would) does not end the solve,
// and truly unbounded LPs still end Unbounded, with a ray that is one.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "fuzz_limit.hpp"
#include "col_scale.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Lp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
  Index m = 0, n = 0;
};

// MILP_LP_RAY_VERIFY on (1) or off (0) for the time of the scope.
struct RayVerify {
  explicit RayVerify(int mode) { DualSimplex::set_ray_verify(mode); }
  RayVerify(const RayVerify&) = delete;
  RayVerify& operator=(const RayVerify&) = delete;
  ~RayVerify() { DualSimplex::set_ray_verify(-1); }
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
// with NumericalError (never Unbounded). MILP_LP_RAY_VERIFY would solve again after that: it has its own test below.
TEST(unbounded_ray_repeated_claims_end_in_numerical_error) {
  if (!DualSimplex::unbounded_check_enabled() || primal_cold_on()) return;
  const RayVerify off(0);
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

// MILP_LP_RAY_VERIFY (T-0681): bounded LPs whose only blocker is an entry that the ftran or the check takes for zero.
namespace {

// The outside review's case A: min -y with a: y - M x <= 0 and b: y + M x <= M, x, y >= 0, M = 2^e; optimum -2^(e-1) at
// x = 1/2 (0 with x integer: y <= M min(x, 1 - x)). Without b it is unbounded (y = M x). sign 1: y -> -y; sign 2: the
// rows as >=. b_first: the rows in the other order.
Model case_a(int e, bool b_first, int sign, bool integer, bool bounded) {
  const double M = std::ldexp(1.0, e);
  ModelBuilder b;
  const Index y = sign == 1 ? b.add_col("y", 1.0, -kInf, 0.0) : b.add_col("y", -1.0, 0.0, kInf);
  const Index x = b.add_col("x", 0.0, 0.0, kInf, integer ? VarType::Integer : VarType::Continuous);
  const double sy = sign == 0 ? 1.0 : -1.0, sr = sign == 2 ? -1.0 : 1.0;
  const auto row = [&](const char* name, double ax, double rhs) {
    const Index i = sign == 2 ? b.add_row(name, -rhs, kInf) : b.add_row(name, -kInf, rhs);
    b.add_coef(i, y, sy), b.add_coef(i, x, sr * ax);
  };
  if (bounded && b_first) row("b", M, M);
  row("a", -M, 0.0);
  if (bounded && !b_first) row("b", M, M);
  return b.build();
}

Lp lp_of(const Model& m) {
  Lp lp;
  lp.A = m.A, lp.c = m.obj, lp.cl = m.col_lb, lp.cu = m.col_ub, lp.rl = m.row_lb, lp.ru = m.row_ub;
  lp.m = m.num_rows(), lp.n = m.num_cols();
  return lp;
}

// The counts of one or more solves: every claim is proven, refined or refused, every refused one is solved again or
// given up (CheckCounts::ray_verify_*).
DualSimplex::CheckCounts verify_counts(const DualSimplex::CheckCounts& c0) {
  DualSimplex::CheckCounts d = DualSimplex::check_counts();
  d.ray_verify_claims -= c0.ray_verify_claims, d.ray_verify_proven -= c0.ray_verify_proven;
  d.ray_verify_refined -= c0.ray_verify_refined, d.ray_verify_column -= c0.ray_verify_column;
  d.ray_verify_refused -= c0.ray_verify_refused;
  d.ray_verify_retries -= c0.ray_verify_retries, d.ray_verify_final -= c0.ray_verify_final;
  d.ray_verify_optimal -= c0.ray_verify_optimal, d.ray_verify_infeasible -= c0.ray_verify_infeasible;
  d.ray_verify_unbounded -= c0.ray_verify_unbounded, d.ray_verify_numeric -= c0.ray_verify_numeric;
  CHECK(d.ray_verify_claims == d.ray_verify_proven + d.ray_verify_refined + d.ray_verify_column + d.ray_verify_refused);
  CHECK(d.ray_verify_refused == d.ray_verify_retries + d.ray_verify_final);
  return d;
}

// One of T-0693's reduced models (bounded LPs answered UNBOUNDED at default settings; the optimum by its exact solver).
struct Reduced {
  const char* name;
  std::vector<double> c, cl, cu;
  std::vector<std::vector<double>> rows;  // dense, then lb, ub
  double opt;
  bool numeric_allowed;  // the blocker is lost without the row scaling too, or the point misses a row exactly
  bool with_presolve = true;
};

std::vector<Reduced> reduced_models() {
  const double I = kInf;
  return {
      {"7184", {-1, 0}, {0, 0}, {I, 1}, {{0.09375, 100663296, 1, 1}, {-1, 0, -I, 0}}, -32.0 / 3.0, false},
      {"8467", {1, 0}, {-I, 0}, {I, 1}, {{-1, -1, 0, I}, {0.015625, 16777216, 0, I}}, -0x1p30, false},
      {"18344", {0, 1, 0}, {-I, -I, -1}, {I, I, I},
       {{1, 0, 1, 0, 0}, {0, 0x1p-18, -4096, 0, I}, {1, 1, 0, -I, 0}}, -0x1p30, false},
      {"5661", {0, -2, 1}, {-I, -1, -I}, {0, I, 0}, {{1, 1, -1, 0, 0}, {-0x1p-24, 64, 0, -I, 1}}, -1090519039.0, false},
      {"3635", {0, 1}, {0, -I}, {I, I}, {{0x1p38, -0x1p-9, -I, 0}}, 0.0, false},
      {"14759", {-1, -2}, {-I, 0}, {I, I}, {{0x1p-30, 131072, -I, 1}}, -0x1p30, true},
      {"19261", {0, 0, 1}, {0, 0, -I}, {I, I, I}, {{-262144, -0x1p-12, 0, -4, I}, {0, -2097152, -1.25, -I, 0}},
       -27487790694.4, true},
      {"16347", {-1, 0, 0, 0}, {-I, -I, -I, -I}, {I, 1048576, I, 0},
       {{-0x1p-15, 0, 0, 0x1p32, 0, I}, {0, -32768, -48, 0, 0, 0}}, 0.0, true},
      // Not reduced: the unscaled rows' duals (19313: 48 / 2^43) lie below an absolute dual tolerance, and the second
      // solve stopped Optimal far from the optimum (at 0 and -49) before unscale_rows kept the scaled rows' tolerance.
      {"19313", {0, -48}, {-2048, -32}, {0.5625, I}, {{20480, -0x1p43, -I, 0}, {-12884901888.0, 0x1p-31, -I, 2048}},
       -7.470933460914694e+20, true},
      // (Presolve answers -49 itself, with the switch off too: another fault, not of the LP's claim.)
      {"10187", {7, 0, -0x1p-23, 0, 2.086162567138672e-07, 0x1p-30}, {-7, -I, -I, -I, -I, 0}, {0, 0.5, I, 0, 256, I},
       {{0, 0x1.4p-20, 0, 0, -16777216, 0, -192, I}, {0, -2, 0, 0, 524288, -0x1p-17, 114688, 114688},
        {0, 0, 0x1p35, 0x1p-16, 0, 0, -I, 0}, {67108864, 0, 0, -262144, -0x1.8p-24, 0, 1536, 1536}},
       -1096115078.3333333, true, false},
      {"2191", {0x1.8p-20, 0.75, 0, 64}, {-0.01953125, -I, 0, 0}, {0.125, I, 5, 0.015625},
       {{0, 0.03125, -33554432, 8388608, -I, 131072}, {-1280, 103079215104.0, 0, 6, -I, 24576},
        {160, -0x1p-26, 0, 0, -I, 5242880}, {-0x1p-11, 0, -0x1p-7, -0x1.8p-20, -I, 0}}, -263882947952640.0, true},
  };
}

Model model_of(const Reduced& r) {
  ModelBuilder b;
  for (size_t j = 0; j < r.c.size(); ++j) b.add_col("x" + std::to_string(j), r.c[j], r.cl[j], r.cu[j]);
  for (size_t i = 0; i < r.rows.size(); ++i) {
    const std::vector<double>& a = r.rows[i];
    const Index ri = b.add_row("r" + std::to_string(i), a[a.size() - 2], a[a.size() - 1]);
    for (size_t j = 0; j < r.c.size(); ++j) {
      if (a[j] != 0.0) b.add_coef(ri, static_cast<Index>(j), a[j]);
    }
  }
  return b.build();
}

SolverParams quiet(bool presolve) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.presolve = presolve;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

}  // namespace

// On unless the environment turns it off (T-0736); the override wins over both.
TEST(unbounded_ray_verify_on_by_default) {
  const char* e = std::getenv("MILP_LP_RAY_VERIFY");
  CHECK(DualSimplex::ray_verify_enabled() == (e == nullptr || std::atof(e) != 0.0));
  {
    const RayVerify on(1);
    CHECK(DualSimplex::ray_verify_enabled());
  }
  const RayVerify off(0);
  CHECK(!DualSimplex::ray_verify_enabled());
}

// Case A's family in the LP engine, M = 2^40 to 2^52: the bounded LP is Optimal at -2^(e-1), the one without the second
// row Unbounded with a ray that is one on the model's data. At 2^48 and above the first claim is refused (y's column,
// scaled by 1 / M, comes back empty from the ftran) and the LP is solved again without its row scaling. That is with y's
// column unscaled (MILP_LP_COL_SCALE=0, as in the tests of the retry below); the next test has the default's.
TEST(unbounded_ray_verify_case_a_in_the_lp) {
  const RayVerify on(1);
  const milp_test::ColScale unscaled(0);
  long long retries = 0, claims = 0;
  for (int e = 40; e <= 52; ++e) {
    for (int k = 0; k < 12; ++k) {
      const bool bounded = k % 2 == 0;
      const Lp lp = lp_of(case_a(e, k / 2 % 2 == 1, k / 4, false, bounded));
      DualSimplex s;
      s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const LpStatus st = s.solve(LpOptions{});
      const DualSimplex::CheckCounts c = verify_counts(c0);
      claims += c.ray_verify_claims, retries += c.ray_verify_retries;
      std::vector<double> d;
      bool ok = false;
      if (bounded) {
        ok = st == LpStatus::Optimal && std::abs(s.objective() / -std::ldexp(1.0, e - 1) - 1.0) <= 1e-9 && !s.primal_ray(d);
        if (e >= 48 && DualSimplex::unbounded_check_enabled() && !primal_cold_on()) CHECK(c.ray_verify_retries == 1);
        CHECK(s.rows_unscaled() == (c.ray_verify_retries > 0));
      } else {
        double obj = 0.0;
        ok = st == LpStatus::Unbounded && s.primal_ray(d) && is_ray(lp, d, &obj);
        CHECK(c.ray_verify_final == 0);
      }
      if (!CHECK(ok)) std::printf("  e %d, form %d: %s %.17g\n", e, k, to_string(st), s.objective());
    }
  }
  CHECK(claims >= 13 * 6);
  std::printf("  %lld claims, %lld solved again unscaled\n", claims, retries);
}

// The same LPs with y's column scaled (MILP_LP_COL_SCALE, the default since T-0771): the right answer at the first try, the
// row scaling kept, with MILP_LP_RAY_VERIFY on and off.
TEST(unbounded_ray_case_a_scaled_column_needs_no_retry) {
  const milp_test::ColScale scaled(2);
  for (const int verify : {1, 0}) {
    const RayVerify ray(verify);
    for (int e = 40; e <= 52; ++e) {
      for (int k = 0; k < 12; ++k) {
        const bool bounded = k % 2 == 0;
        const Lp lp = lp_of(case_a(e, k / 2 % 2 == 1, k / 4, false, bounded));
        DualSimplex s;
        s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
        const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
        const LpStatus st = s.solve(LpOptions{});
        CHECK(verify_counts(c0).ray_verify_retries == 0 && !s.rows_unscaled());
        std::vector<double> d;
        double obj = 0.0;
        const bool ok = bounded ? st == LpStatus::Optimal && std::abs(s.objective() / -std::ldexp(1.0, e - 1) - 1.0) <= 1e-9
                                : st == LpStatus::Unbounded && s.primal_ray(d) && is_ray(lp, d, &obj);
        if (!CHECK(ok)) std::printf("  e %d, form %d, switch %d: %s %.17g\n", e, k, verify, to_string(st), s.objective());
      }
    }
  }
}

// The same family through the solver: as an LP and with x integer, with and without presolve.
TEST(unbounded_ray_verify_case_a_in_the_solver) {
  const RayVerify on(1);
  for (int e = 40; e <= 52; ++e) {
    for (int k = 0; k < 48; ++k) {
      const bool bounded = k % 2 == 0, integer = k / 2 % 2 == 1, presolve = k / 4 % 2 == 1;
      const Model m = case_a(e, k / 8 % 2 == 1, k / 16, integer, bounded);
      const SolveResult r = solve(m, quiet(presolve));
      const double opt = integer ? 0.0 : -std::ldexp(1.0, e - 1);
      const bool ok = bounded ? r.status == Status::Optimal && std::abs(r.objective - opt) <= 1e-6 * std::max(1.0, -opt)
                              : r.status == Status::Unbounded;
      if (!CHECK(ok))
        std::printf("  e %d, form %d (%s, %s, presolve %s): %s %.17g\n", e, k, bounded ? "bounded" : "unbounded",
                    integer ? "x integer" : "LP", presolve ? "on" : "off", to_string(r.status), r.objective);
    }
  }
}

// The bounded integer forms end OPTIMAL 0 with MILP_LMIP_EXACT (T-0760; the default since T-0771), in both modes, under
// MILP_LP_RAY_VERIFY=1 alone and under MILP_LP_COL_SCALE=1 alone. (With both off the LP claims a ray from 2^47 on.)
// Control: without MILP_LMIP_EXACT local MIP hands over points that only the rounding of y + M makes feasible,
// and deterministic solves end NUMERIC. (In default mode that depends on the threads' timing.)
TEST(lmip_exact_case_a_in_the_solver) {
  for (const bool scale : {false, true}) {
    const RayVerify ray(scale ? 0 : 1);
    const milp_test::ColScale col(scale ? 1 : 0);
    const char* arm = scale ? "MILP_LP_COL_SCALE" : "MILP_LP_RAY_VERIFY";
    int numeric = 0;
    for (int e = 36; e <= 52; ++e) {
      for (int k = 0; k < 12; ++k) {
        const bool presolve = k % 2 == 1;
        const Model m = case_a(e, k / 2 % 2 == 1, k / 4, true, true);
        SolverParams q = quiet(presolve);
        for (const bool det : {false, true}) {
          q.deterministic = det;
          const milp_test::ScopedEnv env("MILP_LMIP_EXACT", "1");
          const SolveResult r = solve(m, q);
          if (!CHECK(r.status == Status::Optimal && std::abs(r.objective) <= 1.001e-6))
            std::printf("  %s, e %d, form %d, %s: %s %.17g\n", arm, e, k, det ? "deterministic" : "default",
                        to_string(r.status), r.objective);
        }
        const milp_test::ScopedEnv env("MILP_LMIP_EXACT", "0");
        numeric += solve(m, q).status == Status::NumericalError;
      }
    }
    CHECK(numeric > 0);
    std::printf("  %s: %d of %d deterministic solves NUMERIC without the switch\n", arm, numeric, 17 * 12);
  }
}

// The defaults (T-0736), nothing set: bounded models that v0.6.1 to v0.17.7 answer UNBOUNDED. Case A at M = 2^48 and
// 2^52 and two siblings: case A with x integer, and the small coefficient of the changelog's known issue, max x with
// 0.09375 x + 100663296 y = 1, 0 <= y <= 1 (optimum 32 / 3 at y = 0). And case A without the row that bounds it.
TEST(unbounded_ray_defaults_answer_case_a) {
  if (std::getenv("MILP_LP_RAY_VERIFY") || std::getenv("MILP_NUMERIC_RESOLVE")) return;
  ModelBuilder b;
  b.add_col("x", -1.0, 0.0, kInf);
  b.add_col("y", 0.0, 0.0, 1.0);
  const Index r = b.add_row("r", 1.0, 1.0);
  b.add_coef(r, 0, 0.09375), b.add_coef(r, 1, 100663296.0);
  const Model small = b.build();
  for (const bool presolve : {false, true}) {
    for (const int e : {48, 52}) {
      const SolveResult lp = solve(case_a(e, false, 0, false, true), quiet(presolve));
      CHECK(lp.status == Status::Optimal && std::abs(lp.objective + std::ldexp(1.0, e - 1)) <= std::ldexp(1.0, e - 20));
      const SolveResult mip = solve(case_a(e, false, 0, true, true), quiet(presolve));
      CHECK(mip.status == Status::Optimal && std::abs(mip.objective) <= 1e-6);
      CHECK(solve(case_a(e, false, 0, false, false), quiet(presolve)).status == Status::Unbounded);
    }
    const SolveResult s = solve(small, quiet(presolve));
    CHECK(s.status == Status::Optimal && std::abs(s.objective + 32.0 / 3.0) <= 1e-6);
  }
}

// T-0693's models: entries of 2^-30 to 2^38, 1 to 3 rows. Never UNBOUNDED; the optimum, but for the three whose blocker is
// also lost without the row scaling (14759, 19261) or whose point misses a row of 3e10 by 2e-6 (16347,
// MILP_ANSWER_EXACT): those may end NUMERIC.
TEST(unbounded_ray_verify_reduced_models) {
  const RayVerify on(1);
  int optimal = 0, numeric = 0, runs = 0;
  for (const Reduced& q : reduced_models()) {
    for (int presolve = 0; presolve < (q.with_presolve ? 2 : 1); ++presolve) {
      const SolveResult r = solve(model_of(q), quiet(presolve == 1));
      ++runs;
      const bool right = r.status == Status::Optimal && std::abs(r.objective - q.opt) <= 1e-6 * std::max(1.0, std::abs(q.opt));
      optimal += right, numeric += r.status == Status::NumericalError;
      if (!CHECK(right || (q.numeric_allowed && r.status == Status::NumericalError)))
        std::printf("  %s presolve %d: %s %.17g, optimum %.17g\n", q.name, presolve, to_string(r.status), r.objective, q.opt);
    }
  }
  std::printf("  %d optimal, %d NUMERIC of %d\n", optimal, numeric, runs);
}

// Truly unbounded LPs keep their verdict with the switch on: each claim is confirmed on its first judgement, with
// integer data (rays in thirds and sevenths on two-sided rows, whose sums are no exact zeros, need ray_refined).
TEST(unbounded_ray_verify_keeps_true_rays) {
  if (!DualSimplex::unbounded_check_enabled()) return;
  std::mt19937 rng(17);
  int unbounded = 0, changed = 0;
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  for (int t = 0; t < 600; ++t) {
    Lp lp = open_lp(rng, 1 + rng() % 15, 1 + rng() % 20);
    if (t % 2) {  // equations
      for (Index i = 0; i < lp.m; ++i) {
        if (rng() % 2) lp.rl[i] = lp.ru[i] = is_finite(lp.rl[i]) ? lp.rl[i] : lp.ru[i];
      }
    }
    LpStatus st[2];
    for (int mode = 0; mode < 2; ++mode) {
      const RayVerify set(mode);
      DualSimplex s;
      s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
      st[mode] = s.solve(LpOptions{});
      std::vector<double> d;
      double obj = 0.0;
      if (mode && st[mode] == LpStatus::Unbounded && CHECK(s.primal_ray(d)) && !CHECK(is_ray(lp, d, &obj)))
        std::printf("  case %d: not a ray (c^T d %.3g)\n", t, obj);
    }
    unbounded += st[0] == LpStatus::Unbounded;
    changed += st[0] != st[1];
    if (!CHECK(st[0] == st[1])) std::printf("  case %d: %s, with the switch %s\n", t, to_string(st[0]), to_string(st[1]));
  }
  const DualSimplex::CheckCounts c = verify_counts(c0);
  CHECK(unbounded >= 60);
  CHECK(c.ray_verify_claims == unbounded);
  CHECK(c.ray_verify_refused == 0);
  CHECK(c.ray_verify_refined > 0);
  std::printf("  %d unbounded of 600, %d changed; %lld proven, %lld refined\n", unbounded, changed, c.ray_verify_proven,
              c.ray_verify_refined);
}

// The root LP's first claim is refused, also on unscaled rows, and the recovery ladder proves a ray: that is the root's
// verdict (T-0736; before, the ladder went on past it, the root was dropped and the answer NUMERIC). T-0693's ratio model
// 2947, seed 78: -1.25 x0 + 1.25 * 2^-9 x2 - 1.4e12 x3 = 18432 with x2 free, unbounded along x0 = 2^-9 x2.
// With x3's column scaled (MILP_LP_COL_SCALE, the default since T-0771) the first claim holds.
TEST(unbounded_ray_verify_takes_the_recovery_ray) {
  if (!DualSimplex::unbounded_check_enabled() || primal_cold_on()) return;
  const RayVerify on(1);
  const double I = kInf;
  for (int integers = 0; integers < 2; ++integers) {
    ModelBuilder b;
    b.add_col("x0", 0.0, 0.0, I);
    b.add_col("x1", 0.0, -0.015625, 0.0);
    b.add_col("x2", -0.046875, -I, I);
    b.add_col("x3", 0.0, -I, 0.0);
    if (integers) b.add_col("y", 1.0, 0.0, 5.0, VarType::Integer);
    const Index r = b.add_row("r0", 18432.0, 18432.0);
    b.add_coef(r, 0, -1.25), b.add_coef(r, 2, 0.00244140625), b.add_coef(r, 3, -1374389534720.0);
    const Model m = b.build();
    for (const bool presolve : {false, true}) {
      CHECK(solve(m, quiet(presolve)).status == Status::Unbounded);
      const milp_test::ColScale unscaled(0);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const SolveResult s = solve(m, quiet(presolve));
      const DualSimplex::CheckCounts c = verify_counts(c0);
      if (!CHECK(s.status == Status::Unbounded))
        std::printf("  integers %d presolve %d: %s\n", integers, presolve, to_string(s.status));
      CHECK(c.ray_verify_refused > 0);  // else the model does not test the ladder any more
      CHECK(c.ray_verify_proven + c.ray_verify_refined > 0);
    }
  }
}

// The LP claims the direction of x0 and a tiny entry stops it (or does: which one is priced first is the rounding's), but
// a single other column is a ray by its signs alone (T-0736; before, the refused claims ended NUMERIC): x2 falls in the
// ratio models 7361 #2595 and 78 #2035, x1 rises in the third. Each with the column's open bound closed: never UNBOUNDED.
TEST(unbounded_ray_verify_takes_a_single_column) {
  if (!DualSimplex::unbounded_check_enabled() || primal_cold_on()) return;
  const RayVerify on(1);
  const double I = kInf;
  for (int which = 0; which < 3; ++which) {
    for (const bool closed : {false, true}) {
      ModelBuilder b;
      if (which == 0) {
        b.add_col("x0", -48.0, 0.0, 64.0);
        b.add_col("x1", 0.0, 0.0, I);
        b.add_col("x2", 32.0, closed ? -0x1p30 : -I, I);
        b.add_col("x3", 0.0, -524288.0, 0.0);
        b.add_col("x4", 0.0, 0.0, I);
        const Index r0 = b.add_row("r0", -I, 2560.0), r1 = b.add_row("r1", -I, 24576.0), r2 = b.add_row("r2", 448.0, 448.0);
        b.add_coef(r1, 0, 0x1.4p-10), b.add_coef(r2, 0, 16.0);
        b.add_coef(r0, 1, 0x1p-21), b.add_coef(r1, 1, 0x1.4p-8), b.add_coef(r2, 1, 0x1p-10);
        b.add_coef(r0, 2, 0x1.8p-22), b.add_coef(r0, 3, -41943040.0), b.add_coef(r1, 4, -0x1p-40);
      } else if (which == 1) {
        b.add_col("x0", 0x1.8p-38, -2048.0, 512.0);
        b.add_col("x1", 0.0, 0.0, 1024.0);
        b.add_col("x2", 1152.0, closed ? -0x1p30 : -I, I);
        b.add_col("x3", 0.0, -I, 0.0);
        const Index r0 = b.add_row("r0", -I, 0.875), r1 = b.add_row("r1", -48.0, I);
        const Index r2 = b.add_row("r2", -96.0, I), r3 = b.add_row("r3", -I, 3072.0);
        b.add_coef(r3, 0, -85899345920.0);
        b.add_coef(r0, 1, 0x1p-14), b.add_coef(r1, 1, -0x1.4p-20), b.add_coef(r2, 1, 24576.0);
        b.add_coef(r3, 1, -0x1.8p-10), b.add_coef(r0, 2, 0x1p-14), b.add_coef(r1, 2, -2048.0);
        b.add_coef(r0, 3, -0.125), b.add_coef(r1, 3, 81920.0), b.add_coef(r2, 3, 0x1p-23);
      } else {
        b.add_col("x0", -100.0, 0.0, I);
        b.add_col("x1", -1.0, 0.0, closed ? 0x1p30 : I);
        const Index r0 = b.add_row("r0", -I, 10.0), r1 = b.add_row("r1", -I, 5.0);
        b.add_coef(r0, 0, 1.0), b.add_coef(r1, 0, 1.0), b.add_coef(r1, 1, -1.0);
      }
      const Model m = b.build();
      for (const bool presolve : {false, true}) {
        const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
        const SolveResult s = solve(m, quiet(presolve));
        verify_counts(c0);
        if (!CHECK(closed ? s.status != Status::Unbounded && s.status != Status::InfeasibleOrUnbounded
                          : s.status == Status::Unbounded))
          std::printf("  model %d closed %d presolve %d: %s\n", which, closed, presolve, to_string(s.status));
      }
    }
  }
}

// The same at the LP, on any machine: every ratio test of a bounded covering LP claims that nothing stops a column. One
// more column y is a ray by its signs, with a gain the pricing does not see (5e-8 on entries of 2^-10), so the claim is
// never y's and is confirmed with y all the same. The twins of y are no rays: a tiny entry that a row stops (either
// side), a finite bound, a gain below the dual tolerance also when scaled.
TEST(unbounded_ray_verify_single_column_rules) {
  if (!DualSimplex::unbounded_check_enabled() || primal_cold_on()) return;
  const RayVerify on(1);
  for (int twin = 0; twin < 5; ++twin) {
    std::mt19937 rng(12);
    int fired = 0, by_column = 0;
    for (int t = 0; t < 1000 && fired < 10; ++t) {
      Lp lp = covering_lp(rng, 4 + rng() % 12, 6 + rng() % 20);
      std::vector<Index> J, I;
      std::vector<double> V;
      for (Index j = 0; j < lp.n; ++j) {
        for (Index p = lp.A.begin(j); p < lp.A.end(j); ++p) J.push_back(j), I.push_back(lp.A.index[p]), V.push_back(lp.A.value[p]);
      }
      const Index y = lp.n++;
      lp.c.push_back(twin == 4 ? -5e-12 : -5e-8), lp.cl.push_back(0.0), lp.cu.push_back(twin == 3 ? 0x1p30 : kInf);
      J.push_back(y), I.push_back(0), V.push_back(0x1p-10);
      const Index r = lp.m++;  // x_0 +- 2^-40 y: y may go where the row is open
      J.push_back(0), I.push_back(r), V.push_back(1.0), J.push_back(y), I.push_back(r), V.push_back(twin == 2 ? -0x1p-40 : 0x1p-40);
      lp.rl.push_back(twin == 1 ? -kInf : -1000.0), lp.ru.push_back(twin == 1 ? 1000.0 : kInf);
      lp.A = SparseMatrix::from_triplets(lp.n, lp.m, J, I, V);
      DualSimplex s;
      s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
      s.set_test_unbounded(1000);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const LpStatus st = s.solve(LpOptions{});
      const DualSimplex::CheckCounts c = verify_counts(c0);
      if (s.test_unbounded_left() == 1000) continue;
      ++fired;
      by_column += c.ray_verify_column > 0;
      std::vector<double> d;
      const bool ray = s.primal_ray(d);
      double obj = 0.0;
      if (!CHECK((st == LpStatus::Unbounded) == (twin == 0) && ray == (twin == 0)))
        std::printf("  twin %d, LP %d: %s\n", twin, t, to_string(st));
      if (c.ray_verify_column > 0) CHECK(ray && is_ray(lp, d, &obj) && d[y] == 1.0 && obj == lp.c[y]);
    }
    CHECK(fired >= 5);
    CHECK(twin == 0 ? by_column >= 5 : by_column == 0);
    std::printf("  twin %d: %d solves with a false claim, %d held by y\n", twin, fired, by_column);
  }
}

Model read_regression(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name);
}

// The presolved root's claims are all refused, the root is branched without its LP, and a node below proves a ray
// (T-0736): with a feasible point that is the problem's verdict. unbdroot 6812002 #5996, NUMERIC before. Without the
// second solve of MILP_NUMERIC_RESOLVE, which would answer first.
TEST(unbounded_ray_verify_takes_a_ray_below_an_unsolved_root) {
  if (!DualSimplex::unbounded_check_enabled() || primal_cold_on()) return;
  const RayVerify on(1);
  const milp_test::ScopedEnv resolve("MILP_NUMERIC_RESOLVE", "0");
  const Model m = read_regression("t0736_unbdroot5996.mps");
  for (int mode = 0; mode < 3; ++mode) {  // 1 thread, 4 threads, 4 threads deterministic
    SolverParams params = quiet(true);
    params.threads = mode == 0 ? 1 : 4;
    params.deterministic = mode == 2;
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const SolveResult s = solve(m, params);
    const DualSimplex::CheckCounts c = verify_counts(c0);
    if (!CHECK(s.status == Status::Unbounded)) std::printf("  mode %d: %s\n", mode, to_string(s.status));
    CHECK(s.has_solution && m.violation(s.x).max() <= 1e-6);
#if defined(__aarch64__)
    CHECK(c.ray_verify_refused > 0);  // else the root is solved and the model tests nothing: so on x86 (other rounding)
#endif
  }
}

// MILP_NUMERIC_RESOLVE=2 (T-0736): no ray of the presolved root holds on the presolved data; the search ends there and
// the model is solved without presolve, where the first claim is proven. unbdroot 6812003 #9556: branched without its
// root LP the presolved search runs to any time limit. On x86 no claim on #5996 is refused (other rounding).
TEST(unbounded_ray_verify_refused_root_ray_solves_without_presolve) {
  if (!DualSimplex::unbounded_check_enabled() || primal_cold_on()) return;
  const RayVerify on(1);
  const milp_test::ScopedEnv resolve("MILP_NUMERIC_RESOLVE", "2");
#if defined(__aarch64__)
  const bool arm = true;
#else
  const bool arm = false;
#endif
  for (const bool first : {true, false}) {
    const char* file = first ? "t0736_unbdroot9556.mps" : "t0736_unbdroot5996.mps";
    const Model m = read_regression(file);
    for (int mode = 0; mode < 3; ++mode) {
      SolverParams params = quiet(true);
      params.threads = mode == 0 ? 1 : 4;
      params.deterministic = mode == 2;
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const SolveResult s = solve(m, params);
      const DualSimplex::CheckCounts c = verify_counts(c0);
      if (!CHECK(s.status == Status::Unbounded)) std::printf("  %s, mode %d: %s\n", file, mode, to_string(s.status));
      CHECK(s.has_solution && m.violation(s.x).max() <= 1e-6);
      if ((first || arm) && !CHECK(c.ray_verify_refused > 0)) std::printf("  %s, mode %d: no claim refused\n", file, mode);
      CHECK(s.stats.nodes <= 10);  // the presolved search ended at its root
    }
  }
}

// The same with nothing set: this pins the default, MILP_NUMERIC_RESOLVE=2. With 0 or 1 in the environment #9556 ends at
// the time limit and the test fails, on purpose (so it does not look at the environment).
TEST(unbounded_ray_default_solves_again_without_presolve) {
  if (!DualSimplex::unbounded_check_enabled() || primal_cold_on()) return;
  const Model m = read_regression("t0736_unbdroot9556.mps");
  SolverParams params = quiet(true);
  params.deterministic = true;
  params.time_limit = 20.0;
  const SolveResult s = solve(m, params);
  if (!CHECK(s.status == Status::Unbounded)) std::printf("  %s\n", to_string(s.status));
  CHECK(s.has_solution && m.violation(s.x).max() <= 1e-6);
}

// Every ratio test claims Unbounded, on a bounded LP: the claims are refused before and after the retry, and the solve
// ends NumericalError, never Unbounded.
TEST(unbounded_ray_verify_second_refusal_is_numeric) {
  if (primal_cold_on()) return;
  const RayVerify on(1);
  std::mt19937 rng(12);
  int fired = 0, retried = 0;
  for (int t = 0; t < 1000 && fired < 10; ++t) {
    const Lp lp = covering_lp(rng, 4 + rng() % 12, 6 + rng() % 20);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    s.set_test_unbounded(1000);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    const LpStatus st = s.solve(LpOptions{});
    const DualSimplex::CheckCounts c = verify_counts(c0);
    if (s.test_unbounded_left() == 1000) continue;
    ++fired;
    retried += c.ray_verify_retries > 0;
    std::vector<double> d;
    CHECK(!s.primal_ray(d));
    CHECK(st != LpStatus::Unbounded);
    if (st != LpStatus::NumericalError) continue;  // the retry needed no primal pivot
    CHECK(std::string(s.fail_reason()) == "unverified unbounded ray");
    CHECK(c.ray_verify_final == 1);
  }
  CHECK(fired >= 5);
  std::printf("  %d solves, %d with a retry\n", fired, retried);
}

// A true ray on unscaled rows: case A solved (which takes its row scaling away), then its second row freed. The ray
// (y, x) = (1, 2^-e) has an entry that the ftran drops (2^-53 beside 1): the refinement solves with a larger right-hand
// side for it. Nothing is left to unscale, so a refusal would end the LP NumericalError.
TEST(unbounded_ray_verify_finds_tiny_entries_on_unscaled_rows) {
  if (!DualSimplex::unbounded_check_enabled() || primal_cold_on()) return;
  const RayVerify on(1);
  const milp_test::ColScale unscaled(0);  // else there is no retry that unscales the rows; so in the next two
  for (int e = 48; e <= 52; ++e) {
    for (int k = 0; k < 6; ++k) {
      const bool b_first = k % 2 == 1;
      Lp lp = lp_of(case_a(e, b_first, k / 2, false, true));
      DualSimplex s;
      s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
      REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
      REQUIRE(s.rows_unscaled());
      const Index b = b_first ? 0 : 1;
      lp.rl[b] = -kInf, lp.ru[b] = kInf;
      s.set_row_bounds(b, -kInf, kInf);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      const LpStatus st = s.solve(LpOptions{});
      const DualSimplex::CheckCounts c = verify_counts(c0);
      std::vector<double> d;
      double obj = 0.0;
      const bool ok = st == LpStatus::Unbounded && s.primal_ray(d) && is_ray(lp, d, &obj);
      if (!CHECK(ok)) std::printf("  e %d, form %d: %s\n", e, k, to_string(st));
      CHECK(c.ray_verify_claims == 1 && c.ray_verify_refused == 0);
    }
  }
}

// A state saved before the retry holds a factor, values and weights of the scaled rows: restored after it, only its basis
// is taken. Rows added after the retry are not scaled, and load() starts afresh.
TEST(unbounded_ray_verify_states_rows_and_load_after_the_retry) {
  const RayVerify on(1);
  const milp_test::ColScale unscaled(0);
  const double opt = -0x1p47;
  const Lp lp = lp_of(case_a(48, false, 0, false, true));
  DualSimplex s;
  s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
  s.set_col_bounds(0, 0.0, 1024.0);  // y <= 1024: optimal without a claim
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(s.objective(), -1024.0, 1e-6);
  CHECK(!s.rows_unscaled());
  DualSimplex::State before, after;
  s.save_state(before);
  s.set_col_bounds(0, 0.0, kInf);
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(s.objective() / opt, 1.0, 1e-9);
  REQUIRE(s.rows_unscaled());
  s.save_state(after);
  for (int k = 0; k < 2; ++k) {
    s.restore_state(k == 0 ? before : after);
    s.set_col_bounds(0, 0.0, 1024.0);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    CHECK_NEAR(s.objective(), -1024.0, 1e-6);
    s.restore_state(k == 0 ? before : after);
    s.set_col_bounds(0, 0.0, kInf);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    CHECK_NEAR(s.objective() / opt, 1.0, 1e-9);
  }
  // 2^20 y <= 2^30.
  s.add_rows(1, {0, 1}, {0}, {0x1p20}, {-kInf}, {0x1p30});
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(s.objective(), -1024.0, 1e-6);
  CHECK(s.row_scale(2) == 1.0);
  s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
  CHECK(!s.rows_unscaled());
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(s.objective() / opt, 1.0, 1e-9);
}

// A row added after the retry is not scaled either, and its dual tolerance is the scaled row's: case A with a column z of
// cost -2^-6 and z +- t <= 2^50, t free, then 2^20 z >= 0, started at that side (z = 0), where the row's dual is 2^-26 of
// the wrong sign, below the tolerance of 1e-7. (MILP_LP_RATIO_RANGE off: its repair measures the step of 2^70 and takes
// it whatever the tolerance is.)
TEST(unbounded_ray_verify_row_added_after_the_retry_keeps_its_dual_tolerance) {
  const RayVerify on(1);
  const milp_test::ColScale unscaled(0);
  struct NoRatioRange {
    NoRatioRange() { DualSimplex::set_ratio_range(0); }
    ~NoRatioRange() { DualSimplex::set_ratio_range(-1); }
  } const no_ratio_range;
  Model m = case_a(48, false, 0, false, true);
  ModelBuilder b;
  for (Index j = 0; j < 2; ++j) b.add_col("c" + std::to_string(j), m.obj[j], m.col_lb[j], m.col_ub[j]);
  b.add_col("z", -0x1p-6, -1.0, 0.0);
  b.add_col("t", 0.0, -kInf, kInf);
  for (Index i = 0; i < 2; ++i) b.add_row("r" + std::to_string(i), m.row_lb[i], m.row_ub[i]);
  for (const double side : {-1.0, 1.0}) {
    const Index i = b.add_row(side < 0.0 ? "zt-" : "zt+", -kInf, 0x1p50);
    b.add_coef(i, 2, 1.0), b.add_coef(i, 3, side);
  }
  for (Index j = 0; j < 2; ++j) {
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) b.add_coef(m.A.index[k], j, m.A.value[k]);
  }
  const Lp lp = lp_of(b.build());
  DualSimplex s;
  s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(s.objective() / -0x1p47, 1.0, 1e-9);
  REQUIRE(s.rows_unscaled());
  s.add_rows(1, {0, 1}, {2}, {0x1p20}, {0.0}, {kInf});
  s.set_col_bounds(2, -1.0, kInf);
  Basis start = s.get_basis();
  REQUIRE(start.status.size() == 9u && start.status[2] != VarStatus::Basic && start.status[8] == VarStatus::Basic);
  start.status[2] = VarStatus::Basic, start.status[8] = VarStatus::AtUpper;  // the logical is -2^20 z
  s.set_basis(start);
  REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(s.objective() / (-0x1p47 - 0x1p44), 1.0, 1e-9);
}

// MILP_LP_RAY_ZERO (T-0851). Three bounded models of the adversary's copy family (seeds 8 and 9) that end Unbounded: the
// refined direction misses a finite side by 1.2e-27 to 9.8e-26 of the row's terms, under the 1e-22 that counts as zero.
struct RayZero {
  explicit RayZero(int mode) { DualSimplex::set_ray_zero(mode); }
  RayZero(const RayZero&) = delete;
  RayZero& operator=(const RayZero&) = delete;
  ~RayZero() { DualSimplex::set_ray_zero(-1); }
};

TEST(unbounded_ray_zero_sees_small_blockers) {
  const double I = kInf;
  const std::vector<Reduced> models = {
      {"copy:8:6905", {-3, 4, -1, 1}, {-I, -I, 0, -I}, {0, I, I, I},
       {{-3.573, 0, 8.637, -2.94, -1e6, I}, {-4.130000000413, 0, -3.50000000035, 8.60000000086, -I, 1000},
        {0, 1.264, 0, 3.527, -1000, I}, {4.13, 0, 3.5, -8.6, -I, 0}}, 0.0, true},
      {"copy:9:3879", {0, -4, 0}, {0, -I, -I}, {I, I, I},
       {{0.8374, -0.0002, -14.64, 0, 1}, {-0.00216, 47.6, 0.03275, -1e6, 1000}, {0.00108, -23.8, -0.016375, -I, 0},
        {0, 0.1421, -0.5618, -I, 0}, {0.8374, -0.00020000000000000004, -14.64, -1e6, I},
        {8, 0.4607, -0.003087, -1e6, I}}, 0.0, true},
      {"copy:9:9689 relaxed", {5, 4, -4}, {0, 0, 0}, {2, I, I},
       {{1.249, 3.7, -3.6, -1000, I}, {0, -8, -8.4, -I, 1e6}, {-0.62449999993755, -1.849999999815, 1.79999999982, -1, I}},
       0.0, true}};
  const RayVerify verify(1);
  const milp_test::ScopedEnv confirm("MILP_UNBD_CONFIRM", "0");  // on (the default) it refutes the off arm's claims
  for (const Reduced& r : models) {
    const Model m = model_of(r);
    // Without presolve: with it, the presolved model's verdict stands unless MILP_UNBD_ORIG asks for the model's own
    // (test_unbounded_original.cpp has that pair).
    for (const int on : {0, 1}) {
      const RayZero zero(on);
      const auto c0 = DualSimplex::check_counts();
      const SolveResult s = solve(m, quiet(false));
      const auto c1 = DualSimplex::check_counts();
      CHECK((c1.ray_zero_refused > c0.ray_zero_refused) == (on == 1));
      if (!CHECK((s.status == Status::Unbounded) == (on == 0)))
        std::printf("  %s, MILP_LP_RAY_ZERO=%d: %s\n", r.name, on, to_string(s.status));
    }
  }
}

// True rays stay: free columns, equations with whole coefficients whose only common direction d is no vector of doubles
// (thirds, sevenths), and rows with two finite sides that are whole combinations of the equations, so exactly 0 along d.
// Equation e1 is N e0 + u with N up to 2^35, so the two nearly agree, and u, a row of its own, sees their residuals N
// times as large as its own terms' error: the entries that the switch has to measure.
TEST(unbounded_ray_zero_keeps_true_rays) {
  std::mt19937 rng(851);
  const RayVerify verify(1);
  const auto c0 = DualSimplex::check_counts();
  int rays = 0, held = 0;
  for (int it = 0; it < 400; ++it) {
    const auto pick = [&](int k) { return static_cast<long long>(rng() % (2 * static_cast<unsigned>(k) + 1)) - k; };
    long long a[3][4], c[4], e1[4];  // a[1] is u
    for (auto& row : a) {
      for (long long& v : row) v = pick(9);
    }
    for (long long& v : c) v = pick(5);
    const long long N = 1LL << (10 + rng() % 26);
    for (int j = 0; j < 4; ++j) e1[j] = N * a[0][j] + a[1][j];
    // d by the minors of the equations, exactly.
    long long cd = 0;
    for (int j = 0; j < 4; ++j) {
      int k[3], n = 0;
      for (int l = 0; l < 4; ++l) {
        if (l != j) k[n++] = l;
      }
      const long long det = a[0][k[0]] * (a[1][k[1]] * a[2][k[2]] - a[1][k[2]] * a[2][k[1]]) -
                            a[0][k[1]] * (a[1][k[0]] * a[2][k[2]] - a[1][k[2]] * a[2][k[0]]) +
                            a[0][k[2]] * (a[1][k[0]] * a[2][k[1]] - a[1][k[1]] * a[2][k[0]]);
      cd += (j % 2 == 0 ? det : -det) * c[j];
    }
    if (cd == 0) continue;
    ++rays;
    ModelBuilder b;
    for (int j = 0; j < 4; ++j) b.add_col("x" + std::to_string(j), static_cast<double>(c[j]), -kInf, kInf);
    const auto add = [&](const char* name, double lb, double ub, const long long* v) {
      const Index i = b.add_row(name, lb, ub);
      for (int j = 0; j < 4; ++j) {
        if (v[j] != 0) b.add_coef(i, j, static_cast<double>(v[j]));
      }
    };
    add("e0", 0, 0, a[0]), add("e1", 0, 0, e1), add("e2", -2, -2, a[2]);
    for (int r = 0; r < 3; ++r) {
      const long long w[3] = {r == 0 ? 0 : pick(5), pick(5), r == 0 ? 0 : pick(5)};
      long long v[4], any = 0;
      for (int j = 0; j < 4; ++j) v[j] = w[0] * a[0][j] + w[1] * a[1][j] + w[2] * a[2][j], any |= v[j];
      if (any != 0) add(("r" + std::to_string(r)).c_str(), -1e6, 1e6, v);
    }
    const Model m = b.build();
    for (const bool presolve : {false, true}) {
      Status st[2];
      for (const int on : {0, 1}) {
        const RayZero zero(on);
        st[on] = solve(m, quiet(presolve)).status;
      }
      // The larger N can end without an answer (the point, or the factor); no ray proven without the switch is lost with
      // it. Its two more steps may prove one more (case 99).
      const auto right = [](Status v) { return v == Status::Unbounded || v == Status::NumericalError; };
      if (!CHECK(right(st[0]) && right(st[1]) && (st[0] != Status::Unbounded || st[1] == Status::Unbounded)))
        std::printf("  case %d, presolve %d: %s, with MILP_LP_RAY_ZERO %s\n", it, presolve, to_string(st[0]), to_string(st[1]));
      held += st[1] == Status::Unbounded;
    }
  }
  const auto c1 = DualSimplex::check_counts();
  std::printf("  %d true rays, %d of %d answers Unbounded, %lld small entries tested, %lld refused\n", rays, held, 2 * rays,
              c1.ray_zero_tested - c0.ray_zero_tested, c1.ray_zero_refused - c0.ray_zero_refused);
  CHECK(rays > 300 && held > rays && c1.ray_zero_tested > c0.ray_zero_tested + 50 && c1.ray_zero_refused == c0.ray_zero_refused);
}

// near_rays, seed 8510102, case 9105: the steps beyond the first tight one bring in a column at 1e-33 of the ray, alone in
// its row. Beside that row's terms it is no small entry, and the true ray was refused (NUMERIC). It is tested instead.
TEST(unbounded_ray_zero_keeps_late_round_off) {
  const double I = kInf;
  const Model m = model_of({"late", {0, 2, 4, -1.25, 5}, {-I, 0, 0, 0, 0}, {0, 3, 3, I, 3},
                            {{0, 0, -5, 0, 0, -I, 2}, {0.03125, 0, -0.375, 0.09375, 0.125, 0, 0},
                             {0.009765625, 0.03125, -0.0625, 0.029296875, 0, -0.0234375, 0.0234375}}, 0.0, false});
  const RayVerify verify(1);
  for (const int on : {0, 1}) {
    const RayZero zero(on);
    const auto c0 = DualSimplex::check_counts();
    CHECK(solve(m, quiet(false)).status == Status::Unbounded);
    const auto c1 = DualSimplex::check_counts();
    CHECK(c1.ray_verify_refined > c0.ray_verify_refined && c1.ray_zero_refused == c0.ray_zero_refused);
    if (on == 0) CHECK(c1.ray_zero_tested == c0.ray_zero_tested);
  }
}

TEST(unbounded_ray_zero_off_by_default) {
  const char* e = std::getenv("MILP_LP_RAY_ZERO");
  CHECK(DualSimplex::ray_zero_enabled() == (e != nullptr && std::atof(e) != 0.0));
}
