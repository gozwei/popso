// Tests for MILP_LP_OPEN_RAY (T-0588): an Optimal verdict whose improving open column hides its reduced cost in the
// dual tolerance only by its tiny entries is tested as a ray (DualSimplex::open_ray_check), and returned Unbounded
// only on an error-free proof. The LPs are the shape of scaled_random 5680001 #3723 (T-0585): y open below at cost 0
// with an entry e of 0.002-0.005 in a row whose other column x (open below, cost 4) has an entry -a of 2e5-3e5, so
// that y's reduced cost 4 e / a (2.7e-8 to 1e-7) is within the dual tolerance while y down and x down by e / a per
// unit is a ray.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "milp/lp/exact_dot.hpp"
#include "milp/lp/simplex.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Lp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
  Index m = 0, n = 0;
};

// min 4 x  s.t.  r0: -a x + e y <= b  (= b with eq),  r1: -5 x >= 0  (<= 1000 with r1_blocks),  x_lb <= x <= -86,
// y <= -4069713; at y's bound r0 puts x just below -86 (by 1000 / a + 2 e 4069713 / a).
Lp case3723_shape(double a, double e, bool eq, double x_lb, bool r1_blocks) {
  Lp lp;
  lp.m = 2, lp.n = 2;
  lp.A = SparseMatrix::from_triplets(2, 2, {0, 0, 1}, {0, 1, 0}, {-a, -5.0, e});
  const double y_ub = -4069713.0;
  const double b = -e * y_ub + a * 86.0 + 1000.0;
  lp.c = {4.0, 0.0};
  lp.cl = {x_lb, -kInf};
  lp.cu = {-86.0, y_ub};
  lp.rl = {eq ? b : -kInf, r1_blocks ? -kInf : 0.0};
  lp.ru = {b, r1_blocks ? 1000.0 : kInf};
  return lp;
}

// d is a ray of lp, error-free: every column moves only towards an infinite bound, every row's (A d)_i is exactly 0
// or certainly of the sign whose side is infinite (Dot2, exact_dot.hpp), and c^T d is certainly negative.
bool certified_ray(const Lp& lp, const std::vector<double>& d) {
  if (static_cast<Index>(d.size()) != lp.n) return false;
  std::vector<double> hi(lp.m, 0.0), lo(lp.m, 0.0), abs_sum(lp.m, 0.0), cnt(lp.m, 0.0);
  double chi = 0.0, clo = 0.0, cabs = 0.0;
  for (Index j = 0; j < lp.n; ++j) {
    if (d[j] == 0.0) continue;
    if (d[j] > 0.0 ? std::isfinite(lp.cu[j]) : std::isfinite(lp.cl[j])) return false;
    exact::dot2_add(chi, clo, lp.c[j], d[j]);
    cabs += std::abs(lp.c[j] * d[j]);
    for (Index k = lp.A.begin(j); k < lp.A.end(j); ++k) {
      const Index i = lp.A.index[k];
      exact::dot2_add(hi[i], lo[i], lp.A.value[k], d[j]);
      abs_sum[i] += std::abs(lp.A.value[k] * d[j]);
      cnt[i] += 1.0;
    }
  }
  for (Index i = 0; i < lp.m; ++i) {
    if (cnt[i] == 0.0) continue;
    double rh = 0.0, rl = 0.0;  // -(A d)_i
    const double err = exact::dot2_finish(0.0, hi[i], lo[i], abs_sum[i], cnt[i], rh, rl);
    const bool pos = rh + err < 0.0, neg = rh - err > 0.0;
    const bool zero = hi[i] == 0.0 && lo[i] == 0.0;  // the plain sum and its errors 0 (the tests' exact cases)
    if (!(zero || (pos && !std::isfinite(lp.ru[i])) || (neg && !std::isfinite(lp.rl[i])))) return false;
  }
  double rh = 0.0, rl = 0.0;  // -c^T d
  const double err = exact::dot2_finish(0.0, chi, clo, cabs, static_cast<double>(lp.n), rh, rl);
  return rh - err > 0.0;
}

// warm: from #3723's basis (x basic, r0 at its upper side, y at its upper bound, r1's logical basic), where the
// tolerance reads the LP as optimal whatever x's lower bound and r1's sides (from the slack basis the solver may reach
// a bounded LP's true optimum, with y basic).
LpStatus solve(const Lp& lp, std::vector<double>* ray = nullptr, bool warm = false, double* obj = nullptr) {
  DualSimplex s;
  s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
  if (warm) s.set_basis(Basis{{VarStatus::Basic, VarStatus::AtUpper, VarStatus::AtLower, VarStatus::Basic}});
  const LpStatus st = s.solve(LpOptions{});
  if (obj) *obj = s.objective();
  if (ray && !s.primal_ray(*ray)) ray->clear();
  return st;
}

}  // namespace

// #3723's own coefficients: Optimal without the switch (the old answer), Unbounded with it, on a certified ray.
TEST(lp_open_ray_case3723_shape) {
  const Lp lp = case3723_shape(231570.04, 0.0049016, false, -kInf, false);
  DualSimplex::set_open_ray(0);
  CHECK(solve(lp) == LpStatus::Optimal);
  DualSimplex::set_open_ray(1);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  std::vector<double> d;
  CHECK(solve(lp, &d) == LpStatus::Unbounded);
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  CHECK(certified_ray(lp, d));
  CHECK(d.size() == 2 && d[0] < 0.0 && d[1] < 0.0);
  CHECK_EQ(c1.open_ray_accepted - c0.open_ray_accepted, 1);
  DualSimplex::set_open_ray(-1);
}

// The default (T-0599): with no override and MILP_LP_OPEN_RAY not set, the check is on and #3723's shape is Unbounded.
TEST(lp_open_ray_default_on) {
  if (std::getenv("MILP_LP_OPEN_RAY") != nullptr) return;  // the environment decides; nothing to check
  DualSimplex::set_open_ray(-1);
  CHECK(DualSimplex::open_ray_enabled());
  CHECK(solve(case3723_shape(231570.04, 0.0049016, false, -kInf, false)) == LpStatus::Unbounded);
}

// Random coefficients of the shape: every LP Unbounded on a certified ray; where the row's rounding left its sign
// unproven (about half of them), after a margin round. Without the switch, Optimal.
TEST(lp_open_ray_random_shapes_and_margins) {
  std::mt19937 rng(3723);
  std::uniform_real_distribution<double> ua(2e5, 3e5), ue(0.002, 0.005);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  int unbounded = 0;
  for (int t = 0; t < 60; ++t) {
    const Lp lp = case3723_shape(ua(rng), ue(rng), false, -kInf, false);
    DualSimplex::set_open_ray(0);
    CHECK(solve(lp) == LpStatus::Optimal);
    DualSimplex::set_open_ray(1);
    std::vector<double> d;
    const LpStatus st = solve(lp, &d);
    if (CHECK(st == LpStatus::Unbounded)) {
      ++unbounded;
      if (!CHECK(certified_ray(lp, d))) std::printf("  case %d: not a certified ray\n", t);
    }
  }
  DualSimplex::set_open_ray(-1);
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  CHECK_EQ(unbounded, 60);
  CHECK_EQ(c1.open_ray_accepted - c0.open_ray_accepted, 60);
  CHECK(c1.open_ray_margin - c0.open_ray_margin >= 10);  // the margin round is exercised
  CHECK_EQ(c1.open_ray_refused - c0.open_ray_refused, 0);
}

// Bounded LPs of the shape (x with a finite lower bound, or r1 an upper side x down meets), from the slack basis and
// from #3723's: their true optimum (x at its limit), no ray accepted. The same basis on #3723's LP: Unbounded.
TEST(lp_open_ray_bounded_shapes_stay_optimal) {
  DualSimplex::set_open_ray(1);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  double obj = 0.0;
  for (const bool warm : {false, true}) {
    for (const double lb : {-1e4, -87.0, -86.01, -86.0035}) {
      CHECK(solve(case3723_shape(1e7, 0.004, false, lb, false), nullptr, warm, &obj) == LpStatus::Optimal);
      CHECK_NEAR(obj, 4.0 * lb, 1e-6 * std::abs(lb));
    }
    CHECK(solve(case3723_shape(1e7, 0.004, false, -kInf, true), nullptr, warm, &obj) == LpStatus::Optimal);
    CHECK_NEAR(obj, -800.0, 1e-6);
  }
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  CHECK(solve(case3723_shape(1e7, 0.004, false, -kInf, false), nullptr, true) == LpStatus::Unbounded);
  const DualSimplex::CheckCounts c2 = DualSimplex::check_counts();
  DualSimplex::set_open_ray(-1);
  CHECK_EQ(c1.open_ray_accepted - c0.open_ray_accepted, 0);
  CHECK_EQ(c2.open_ray_accepted - c1.open_ray_accepted, 1);
}

// r0 an equation: its (A d)_0 must be exactly 0. With powers of two (a = 2^18, e = 2^-8) the ray's products and sum
// are exact and it is accepted; with #3723's coefficients the rounded sum is not 0 and no margin may move an
// equation's logical, so it is refused (the old Optimal stays: unbounded in truth, but not proven).
TEST(lp_open_ray_equation_only_exact) {
  DualSimplex::set_open_ray(1);
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  const Lp exact_lp = case3723_shape(262144.0, 0.00390625, true, -kInf, false);
  std::vector<double> d;
  CHECK(solve(exact_lp, &d) == LpStatus::Unbounded);
  CHECK(certified_ray(exact_lp, d));
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  CHECK(solve(case3723_shape(231570.04, 0.0049016, true, -kInf, false)) == LpStatus::Optimal);
  const DualSimplex::CheckCounts c2 = DualSimplex::check_counts();
  DualSimplex::set_open_ray(-1);
  CHECK_EQ(c1.open_ray_accepted - c0.open_ray_accepted, 1);
  CHECK_EQ(c2.open_ray_refused - c1.open_ray_refused, 1);
}
