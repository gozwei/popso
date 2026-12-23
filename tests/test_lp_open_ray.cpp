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
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"
#include "col_scale.hpp"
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

// The switch is for a tiny column that the tolerances do not see: y, whose only entry is 2e-8 of its row. With the column
// scaled (MILP_LP_COL_SCALE, the default since T-0771) y's ray is found without it, so the tests of the switch hold the
// scaling at 0 (Unscaled), and this one has the new default's answers with the switch off: Unbounded on a certified ray.
using Unscaled = milp_test::ColScale;
TEST(lp_open_ray_scaled_column_needs_no_switch) {
  std::mt19937 rng(3723);
  std::uniform_real_distribution<double> ua(2e5, 3e5), ue(0.002, 0.005);
  const milp_test::ColScale scaled(2);
  DualSimplex::set_open_ray(0);
  for (int t = 0; t < 60; ++t) {
    const double a = t ? ua(rng) : 231570.04, e = t ? ue(rng) : 0.0049016;
    const Lp lp = case3723_shape(a, e, false, -kInf, false);
    std::vector<double> d;
    CHECK(solve(lp, &d) == LpStatus::Unbounded);
    if (!CHECK(certified_ray(lp, d))) std::printf("  case %d: not a certified ray\n", t);
    CHECK(solve(case3723_shape(a, e, true, -kInf, false)) == LpStatus::Unbounded);  // r0 an equation
    double obj = 0.0;
    CHECK(solve(case3723_shape(a, e, false, -87.0, false), nullptr, false, &obj) == LpStatus::Optimal);
    CHECK_NEAR(obj, -348.0, 1e-4);
  }
  DualSimplex::set_open_ray(-1);
}

// #3723's own coefficients: Optimal without the switch (the old answer), Unbounded with it, on a certified ray.
TEST(lp_open_ray_case3723_shape) {
  const Unscaled unscaled(0);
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
  const Unscaled unscaled(0);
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
  const Unscaled unscaled(0);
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
  const Unscaled unscaled(0);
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

// MILP_LP_OPEN_RAY=2 (T-0844, the default since T-0879): the basis directions of the rows too.

namespace {

// The switch set for the scope.
struct OpenRay {
  explicit OpenRay(int mode) { DualSimplex::set_open_ray(mode); }
  ~OpenRay() { DualSimplex::set_open_ray(-1); }
};

// The open_row_* counts since c0.
struct RowCounts {
  long long solves, rows, ftrans, tested, accepted, refused;
};
RowCounts rows_since(const DualSimplex::CheckCounts& c0) {
  const DualSimplex::CheckCounts c = DualSimplex::check_counts();
  return {c.open_row_solves - c0.open_row_solves, c.open_row_rows - c0.open_row_rows,
          c.open_row_ftrans - c0.open_row_ftrans, c.open_row_tested - c0.open_row_tested,
          c.open_row_accepted - c0.open_row_accepted, c.open_row_refused - c0.open_row_refused};
}

// Model 1-257 of T-0795's review fuzz (T-0841): x0 >= 0, x1..x3 free, cost (1, 0, -1, -1). Its answer x = 0 has the basis
// x1, x2, x3 and the logicals of r1, r2, r3; the ray is the basis direction of r5's logical: x1 falls by 1 and x2 rises
// by 0.00075 / 324, a gain of 2.3e-6 per unit of x1 that r5's entry of -278.7 hides in the dual tolerance. The last three
// bound that ray, so near that the answer 0 stays right within 1e-7: x1's lower bound, x2's upper bound, r3's lower side.
struct Case257 {
  double x1_lb = -kInf, x2_ub = kInf, r3_lb = -kInf;
  double cost = 1.0;  // times the costs
};
Lp lp257(const std::vector<Case257>& blocks) {  // one block of 6 rows and 4 columns each
  const struct {
    Index i, j;
    double v;
  } entries[] = {{0, 0, 0.0008227000000000001}, {2, 0, -0.008}, {3, 0, 0.034300000000000004}, {4, 0, -8e-05},
                 {5, 0, -127.69999999999999}, {1, 1, 0.005}, {3, 1, 0.013200000000000002}, {4, 1, 0.00075},
                 {5, 1, -278.7}, {1, 2, -0.00751}, {3, 2, 0.00048}, {4, 2, 324.0}, {5, 2, -2.9}, {0, 3, -0.0894},
                 {1, 3, 6.000000000000001e-05}, {2, 3, 0.0024}, {3, 3, 129.6}, {5, 3, 0.0435}};
  Lp lp;
  std::vector<Index> ri, ci;
  std::vector<double> v;
  for (const Case257& b : blocks) {
    for (const auto& e : entries) ri.push_back(lp.m + e.i), ci.push_back(lp.n + e.j), v.push_back(e.v);
    lp.m += 6, lp.n += 4;
    for (const double c : {1.0, 0.0, -1.0, -1.0}) lp.c.push_back(b.cost * c);
    for (const double l : {0.0, b.x1_lb, -kInf, -kInf}) lp.cl.push_back(l);
    for (const double u : {kInf, kInf, b.x2_ub, kInf}) lp.cu.push_back(u);
    for (const double l : {0.0, -kInf, -kInf, b.r3_lb, -kInf, 0.0}) lp.rl.push_back(l);
    for (const double u : {kInf, 1e6, 0.0, 0.0, 0.0, kInf}) lp.ru.push_back(u);
  }
  lp.A = SparseMatrix::from_triplets(lp.n, lp.m, ci, ri, v);  // by columns
  return lp;
}

// From the basis above in every block.
LpStatus solve257(const Lp& lp, std::vector<double>* ray = nullptr, long long* work = nullptr) {
  DualSimplex s;
  s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
  Basis b;
  for (Index j = 0; j < lp.n; ++j) b.status.push_back(j % 4 == 0 ? VarStatus::AtLower : VarStatus::Basic);
  for (Index i = 0; i < lp.m; ++i) {
    const Index k = i % 6;
    b.status.push_back(k == 0 || k == 5 ? VarStatus::AtUpper : k == 4 ? VarStatus::AtLower : VarStatus::Basic);
  }
  s.set_basis(b);
  const LpStatus st = s.solve(LpOptions{});
  if (work) *work = s.work();
  if (ray && !s.primal_ray(*ray)) ray->clear();
  return st;
}

Model model257(const Case257& c) {
  const Lp lp = lp257({c});
  ModelBuilder b;
  for (Index j = 0; j < lp.n; ++j) b.add_col("x" + std::to_string(j), lp.c[j], lp.cl[j], lp.cu[j]);
  for (Index i = 0; i < lp.m; ++i) b.add_row("r" + std::to_string(i), lp.rl[i], lp.ru[i]);
  for (Index j = 0; j < lp.n; ++j) {
    for (Index e = lp.A.begin(j); e < lp.A.end(j); ++e) b.add_coef(lp.A.index[e], j, lp.A.value[e]);
  }
  return b.build();
}

}  // namespace

// On by default since T-0879: the mode is 2 with nothing set, and every mode the override's.
TEST(lp_open_row_ray_mode) {
  if (std::getenv("MILP_LP_OPEN_RAY") == nullptr) CHECK_EQ(DualSimplex::open_ray_mode(), 2);
  for (const int mode : {0, 1, 2}) {
    const OpenRay on(mode);
    CHECK_EQ(DualSimplex::open_ray_mode(), mode);
    CHECK_EQ(DualSimplex::open_ray_enabled(), mode != 0);
  }
}

// 1-257, from scratch and from its basis: Optimal at =1 (the old answer, no row looked at), Unbounded at =2 on a certified
// ray. One row is left by the bound and measured; MILP_LP_RAY_VERIFY proves the claim at the scale it was made with.
TEST(lp_open_row_ray_1_257) {
  const Lp lp = lp257({Case257{}});
  DualSimplex::set_ray_verify(1);
  for (const bool warm : {false, true}) {
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    {
      const OpenRay off(1);
      CHECK((warm ? solve257(lp) : solve(lp)) == LpStatus::Optimal);
      const RowCounts r = rows_since(c0);
      CHECK_EQ(r.solves + r.rows + r.ftrans + r.tested, 0);
    }
    const OpenRay on(2);
    std::vector<double> d;
    CHECK((warm ? solve257(lp, &d) : solve(lp, &d)) == LpStatus::Unbounded);
    CHECK(certified_ray(lp, d));
    CHECK(d.size() == 4 && d[1] < 0.0 && d[2] > 0.0);
    const RowCounts r = rows_since(c0);
    CHECK_EQ(r.rows, 1);
    CHECK_EQ(r.ftrans, 1);
    CHECK_EQ(r.accepted, 1);
    const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
    CHECK_EQ(c1.ray_verify_proven - c0.ray_verify_proven, 1);
    CHECK_EQ(c1.ray_verify_refused - c0.ray_verify_refused, 0);
  }
  DualSimplex::set_ray_verify(-1);
}

// 1-257 through the solver, with and without presolve: UNBOUNDED at =2 and with nothing set (the default since T-0879;
// mode -1 is the environment's, so that arm is checked only where MILP_LP_OPEN_RAY is not set). At =1 the old answer is
// OPTIMAL 0 for a model that is unbounded (the judge's band-ray, T-0841). With the LP group's defaults (T-0723) it is
// NUMERIC there: MILP_LP_REFUSED_BOUND (2 or more) gives the LP no bound, since x1 could still improve the objective and no
// measured step says by how much, and MILP_FIXED_LP_SAFE then gives the node up. Either of the two set back alone gives
// OPTIMAL again. Where it is NUMERIC, MILP_LP_BAND_RAY (the default since T-0993) proves a ray: UNBOUNDED.
TEST(lp_open_row_ray_1_257_solver) {
  const Model m = model257(Case257{});
  const bool env = std::getenv("MILP_LP_OPEN_RAY") != nullptr;
  const Status at1 = fixed_lp_safe_enabled() && DualSimplex::refused_bound_mode() >= 2 ? Status::NumericalError : Status::Optimal;
  for (const bool presolve : {true, false}) {
    for (const int mode : {1, 2, -1}) {
      if (mode < 0 && env) continue;
      const OpenRay on(mode);
      SolverParams p;
      p.presolve = presolve;
      p.verbosity = 0;
      p.threads = 1;
      p.deterministic = true;
      p.time_limit = 60.0;
      p.mem_limit_mb = milp_test::kTestMemLimitMb;
      CHECK(milp::solve(m, p).status == (mode == 1 && at1 == Status::Optimal ? at1 : Status::Unbounded));
      const milp_test::ScopedEnv band("MILP_LP_BAND_RAY", "0");
      CHECK(milp::solve(m, p).status == (mode == 1 ? at1 : Status::Unbounded));
    }
  }
}

// The bounded neighbours stay Optimal at =2, each stopped at its own step. x1 bounded: it is no part of S, and no row is
// left (the solve is the one at =1, its work too). x2 bounded: measured, and not tested. r3 bounded: tested and refused.
// These steps are reached with MILP_LP_RATIO_DEGEN off, as the first part pins it: at its default (2, T-0723) the nominal
// ratio steps end the last two LPs Optimal before any row is left open, and =2 measures nothing there. The second part,
// at the defaults, checks the verdicts: Optimal, no ray accepted, no less work than at =1.
TEST(lp_open_row_ray_bounded_stay_optimal) {
  const struct {
    Case257 c;
    long long rows, ftrans, tested;
  } cases[] = {{{-1e-3, kInf, -kInf, 1.0}, 0, 0, 0}, {{-kInf, 1e-9, -kInf, 1.0}, 1, 1, 0}, {{-kInf, kInf, -1e-6, 1.0}, 1, 1, 1}};
  struct Degen {
    explicit Degen(int mode) { DualSimplex::set_ratio_degen(mode); }
    ~Degen() { DualSimplex::set_ratio_degen(-1); }
  };
  for (const int degen : {0, -1}) {
    const Degen pin(degen);
    for (const auto& t : cases) {
      const Lp lp = lp257({t.c});
      long long work1 = 0, work2 = 0;
      {
        const OpenRay off(1);
        CHECK(solve257(lp, nullptr, &work1) == LpStatus::Optimal);
      }
      const OpenRay on(2);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      CHECK(solve257(lp, nullptr, &work2) == LpStatus::Optimal);
      const RowCounts r = rows_since(c0);
      CHECK_EQ(r.accepted, 0);
      CHECK(work2 >= work1);
      if (degen != 0) continue;
      CHECK_EQ(r.rows, t.rows);
      CHECK_EQ(r.ftrans, t.ftrans);
      CHECK_EQ(r.tested, t.tested);
      CHECK_EQ(r.refused, t.tested);
      CHECK_EQ(work2 > work1, t.rows > 0);
    }
  }
}

// At most kOpenRowFtrans = 8 rows are measured, by the bound on their gain: beside 7 bounded blocks of twice the cost the
// unbounded one is found, beside 8 it is not (the answer is the one at =1).
TEST(lp_open_row_ray_cap) {
  for (const int held : {7, 8}) {
    std::vector<Case257> blocks(held, Case257{-kInf, 1e-9, -kInf, 2.0});
    blocks.push_back(Case257{});
    const Lp lp = lp257(blocks);
    const OpenRay on(2);
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    CHECK(solve257(lp) == (held == 7 ? LpStatus::Unbounded : LpStatus::Optimal));
    const RowCounts r = rows_since(c0);
    CHECK_EQ(r.rows, held + 1);
    CHECK_EQ(r.ftrans, 8);
    CHECK_EQ(r.accepted, held == 7 ? 1 : 0);
  }
}
