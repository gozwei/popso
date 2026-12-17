// MILP_CUTLOOP_FRESH (T-0642): the cut loop's gap test reads the safe dual bound, which needs a factor of the LP's
// basis. When slack cut rows leave the LP there is none (T-0640: test_stale_factor.cpp), the bound is useless and the
// loop goes on with the gap closed. DualSimplex::refresh_factor factorizes the basis the LP has now. On by default
// since T-0647.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/lp/simplex.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// MILP_CUTLOOP_FRESH and MILP_SAFE_OBJINT set for the scope, then back to the environment.
struct Modes {
  explicit Modes(int fresh) { set_cutloop_fresh(fresh), DualSimplex::set_safe_objint(1); }
  ~Modes() { set_cutloop_fresh(-1), DualSimplex::set_safe_objint(-1); }
};

// max sum c x, knapsacks over binaries: the root has fractional points for many rounds of cuts.
MipProblem knapsacks(std::mt19937& rng) {
  ModelBuilder b;
  const Index n = 20 + static_cast<Index>(rng() % 15), m = 6;
  for (Index j = 0; j < n; ++j)
    b.add_col("x" + std::to_string(j), -1.0 - static_cast<double>(rng() % 20), 0, 1, VarType::Binary);
  for (Index i = 0; i < m; ++i) {
    double sum = 0.0;
    std::vector<double> a(n, 0.0);
    for (Index j = 0; j < n; ++j) {
      if (rng() % 2) a[j] = 3.0 + static_cast<double>(rng() % 30);
      sum += a[j];
    }
    const Index r = b.add_row("k" + std::to_string(i), -kInf, std::floor(sum * 0.4));
    for (Index j = 0; j < n; ++j)
      if (a[j] != 0.0) b.add_coef(r, j, a[j]);
  }
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  return p;
}

void load(DualSimplex& lp, const MipProblem& p) {
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  lp.set_closing_margin(1e-6, 1e-13, 0.5);
}

}  // namespace

// On unless the environment says 0; the tests' override wins over both and -1 gives the environment back.
TEST(cutloop_fresh_default) {
  const char* v = std::getenv("MILP_CUTLOOP_FRESH");
  const bool env = !v || *v != '0';
  CHECK(cutloop_fresh_enabled() == env);
  for (const int mode : {0, 1}) {
    const Modes set(mode);
    CHECK(cutloop_fresh_enabled() == (mode == 1));
  }
  CHECK(cutloop_fresh_enabled() == env);
}

// Rows whose slack is basic leave the LP: after refresh_factor the safe bound is the one of the same basis factorized
// in an LP that never had the rows, and it confirms the objective. Nothing but the factor changes.
TEST(cutloop_fresh_bound_after_remove_rows) {
  const Modes on(1);
  const LpOptions opt;
  const double tau = opt.tol.dual_feas;
  std::mt19937 rng(640);
  int checked = 0;
  for (int t = 0; t < 40; ++t) {
    const MipProblem p = knapsacks(rng);
    const Index n = p.num_cols(), m = p.num_rows();
    DualSimplex lp;
    load(lp, p);
    REQUIRE(lp.solve(opt) == LpStatus::Optimal);
    // Eight more rows, loose enough that most stay slack.
    std::vector<Index> start{0}, idx;
    std::vector<double> val, lo, up;
    for (int r = 0; r < 8; ++r) {
      double act = 0.0;
      for (Index j = 0; j < n; ++j)
        if (rng() % 3 == 0) idx.push_back(j), val.push_back(1.0), act += lp.x()[j];
      start.push_back(static_cast<Index>(idx.size()));
      lo.push_back(-kInf), up.push_back(r < 3 ? std::floor(act) : std::ceil(act) + 1.0);
    }
    lp.add_rows(8, start, idx, val, lo, up);
    REQUIRE(lp.solve(opt) == LpStatus::Optimal);
    std::vector<Index> slack;
    std::vector<Index> kept;
    for (Index i = m; i < m + 8; ++i) (lp.row_is_basic(i) ? slack : kept).push_back(i);
    if (slack.empty()) continue;
    lp.remove_rows(slack);
    if (lp.factor_ready()) continue;  // MILP_LU_BORDER keeps the factor current
    const std::vector<Index> basis = lp.basic_vars();
    const std::vector<double> x = lp.col_values();
    const double obj = lp.objective();
    std::vector<double> y;
    CHECK(!lp.row_duals(y));  // no factor, no duals; the bound is valid
    CHECK(lp.safe_objective(tau) <= obj);
    REQUIRE(lp.refresh_factor());
    CHECK(lp.factor_ready());
    CHECK(lp.basic_vars() == basis);
    CHECK(lp.col_values() == x);
    CHECK(lp.objective() == obj);
    bool below = true;
    const double b = lp.safe_objective(tau, &below);
    const double sb = lp.safe_bound(lp.row_duals(), tau);
    CHECK(!below);
    CHECK(b == obj);

    DualSimplex cold;
    load(cold, p);
    if (!kept.empty()) {
      std::vector<Index> s2{0}, i2;
      std::vector<double> v2, l2, u2;
      for (const Index i : kept) {
        const Index r = i - m;
        for (Index k = start[r]; k < start[r + 1]; ++k) i2.push_back(idx[k]), v2.push_back(val[k]);
        s2.push_back(static_cast<Index>(i2.size())), l2.push_back(lo[r]), u2.push_back(up[r]);
      }
      cold.add_rows(static_cast<Index>(kept.size()), s2, i2, v2, l2, u2);
    }
    cold.set_basis(lp.get_basis());
    REQUIRE(cold.solve(opt) == LpStatus::Optimal);
    CHECK_NEAR(cold.objective(), obj, 1e-7);
    CHECK_NEAR(cold.safe_bound(cold.row_duals(), tau), sb, 1e-7);
    ++checked;
  }
  std::printf("  %d LPs with rows removed\n", checked);
  CHECK(checked > 20 || DualSimplex::lu_border());
}

// A singular basis: refresh_factor says so and leaves it, where make_factor_current replaces a column.
TEST(cutloop_fresh_singular_basis) {
  DualSimplex lp;
  // x + y <= 2 and 2x + 2y <= 5: the columns of x and y are parallel.
  const SparseMatrix a = SparseMatrix::from_triplets(2, 2, {0, 0, 1, 1}, {0, 1, 0, 1}, {1.0, 2.0, 1.0, 2.0});
  lp.load(a, {-1.0, -1.0}, {0.0, 0.0}, {3.0, 3.0}, {-kInf, -kInf}, {2.0, 5.0});
  Basis b;
  b.status = {VarStatus::Basic, VarStatus::Basic, VarStatus::AtUpper, VarStatus::AtUpper};
  lp.set_basis(b);
  const std::vector<Index> basis = lp.basic_vars();
  const std::vector<VarStatus> status = lp.get_basis().status;
  const std::vector<double> x = lp.col_values();
  CHECK(!lp.refresh_factor());
  CHECK(!lp.factor_ready());
  CHECK(lp.basic_vars() == basis);
  CHECK(lp.get_basis().status == status);
  CHECK(lp.col_values() == x);
  lp.make_factor_current();
  CHECK(lp.factor_ready());
  CHECK(lp.basic_vars() != basis);
  REQUIRE(lp.solve(LpOptions{}) == LpStatus::Optimal);
  CHECK_NEAR(lp.objective(), -2.0, 1e-9);
}

// The loop: against an incumbent its bound reaches, it never runs more rounds with the switch on, and some loops stop
// on a test that met a stale factor. The bound it stops with closes the gap. Off, nothing is counted.
TEST(cutloop_fresh_stops) {
  std::mt19937 rng(641);
  int rounds_off = 0, rounds_on = 0;
  CutLoopFreshCounts sum;
  for (int t = 0; t < 40; ++t) {
    const MipProblem p = knapsacks(rng);
    auto run = [&](int fresh, double target, double* bound) {
      const Modes mode(fresh);
      DualSimplex lp;
      load(lp, p);
      const Logger log(0);
      const Timer timer;
      CutLoopOptions o;
      o.max_rounds = 12;
      o.stall_rounds = 100;
      if (is_finite(target)) o.gap_closed = [target](double z) { return z >= target; };
      const CutLoopFreshCounts c0 = cutloop_fresh_counts();
      const CutLoopStats st = cut_loop(p, lp, o, log, timer, kInf);
      const CutLoopFreshCounts c1 = cutloop_fresh_counts();
      if (!fresh) CHECK(c1.tests == c0.tests && c1.fixings == c0.fixings);
      sum.tests += c1.tests - c0.tests, sum.closed += c1.closed - c0.closed;
      sum.singular += c1.singular - c0.singular;
      if (c1.closed > c0.closed) CHECK(st.bound_after >= target - 1e-6);
      *bound = st.bound_after;
      return st.rounds;
    };
    double first = -kInf, last = -kInf, b = -kInf;
    {
      DualSimplex lp;
      load(lp, p);
      REQUIRE(lp.solve(LpOptions{}) == LpStatus::Optimal);
      first = lp.objective();
    }
    run(0, kInf, &last);
    if (!(last > first + 1e-3)) continue;
    const double target = first + 0.5 * (last - first);
    const int off = run(0, target, &b), on = run(1, target, &b);
    CHECK(on <= off);
    rounds_off += off, rounds_on += on;
  }
  std::printf("  rounds: %d off, %d on; %lld tests refreshed, %lld closed, %lld singular\n", rounds_off, rounds_on,
              sum.tests, sum.closed, sum.singular);
  if (DualSimplex::lu_border()) return;  // the factor stays current
  CHECK(sum.closed > 0);
  CHECK(rounds_on < rounds_off);
}
