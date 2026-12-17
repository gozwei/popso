// An LP whose rows were removed has no factor of its basis until the next solve (T-0640). The cut loop's gap test asks
// the safe bound there, after it took slack cut rows out: row_duals solved with the larger basis's factor and wrote past
// the end of its vector (AddressSanitizer: heap-buffer-overflow). It leaves the factor alone now and gives zeros, whose
// bound is valid and closes nothing.

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/lp/simplex.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// MILP_SAFE_OBJINT=1 for the scope (the gap test asks the safe bound only with it), then back to the environment.
// MILP_CUTLOOP_FRESH off: with it the test factorizes first and never asks without a factor.
struct ObjintOn {
  ObjintOn() { DualSimplex::set_safe_objint(1), set_cutloop_fresh(0); }
  ~ObjintOn() { DualSimplex::set_safe_objint(-1), set_cutloop_fresh(-1); }
};

// Knapsacks over binaries, integral costs: the root takes cuts for many rounds.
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

long long stale() { return DualSimplex::check_counts().stale_duals; }

}  // namespace

// Rows with a basic slack leave: no duals (zeros, counted), a valid bound below the objective, the LP as it was. With
// the basis factorized again the duals are back and the bound confirms the objective.
TEST(stale_factor_row_duals) {
  const ObjintOn on;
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
    std::vector<Index> start{0}, idx;
    std::vector<double> val;
    for (Index r = 0; r < 40; ++r) {  // rows that no point reaches
      for (Index j = 0; j < n; ++j)
        if (rng() % 3 == 0) idx.push_back(j), val.push_back(1.0);
      start.push_back(static_cast<Index>(idx.size()));
    }
    lp.add_rows(40, start, idx, val, std::vector<double>(40, -kInf), std::vector<double>(40, n + 1.0));
    REQUIRE(lp.solve(opt) == LpStatus::Optimal);
    std::vector<double> y;
    CHECK(lp.row_duals(y));
    std::vector<Index> rows;
    for (Index i = m; i < m + 40; ++i)
      if (lp.row_is_basic(i)) rows.push_back(i);
    REQUIRE(rows.size() == 40);
    lp.remove_rows(rows);
    if (lp.factor_ready()) continue;  // MILP_LU_BORDER=1 keeps the factor current
    const double obj = lp.objective();
    const std::vector<double> x = lp.col_values();
    const long long c0 = stale();
    std::vector<double> z;
    CHECK(!lp.row_duals(z));
    CHECK(z == std::vector<double>(static_cast<size_t>(m), 0.0));
    bool below = false;
    const double b = lp.safe_objective(tau, &below);
    CHECK(below);
    CHECK(b < obj - 1.0);
    CHECK(stale() == c0 + 2);
    CHECK(lp.col_values() == x);
    lp.make_factor_current();
    CHECK(lp.row_duals(z));
    y.resize(static_cast<size_t>(m));  // the removed rows were the last, their duals 0
    for (Index i = 0; i < m; ++i) CHECK_NEAR(z[i], y[i], 1e-9);
    CHECK(lp.safe_objective(tau, &below) == obj);
    CHECK(!below);
    CHECK(stale() == c0 + 2);
    ++checked;
  }
  CHECK(checked == 40 || DualSimplex::lu_border());
}

// The loop with an incumbent that its bound reaches: the gap test meets LPs whose rows were just removed.
TEST(stale_factor_cut_loop) {
  const ObjintOn on;
  std::mt19937 rng(641);
  const long long c0 = stale();
  for (int t = 0; t < 40; ++t) {
    const MipProblem p = knapsacks(rng);
    const Logger log(0);
    const Timer timer;
    CutLoopOptions o;
    o.max_rounds = 12;
    o.stall_rounds = 100;
    DualSimplex lp;
    load(lp, p);
    const CutLoopStats st = cut_loop(p, lp, o, log, timer, kInf);
    if (!(st.bound_after > st.bound_before + 1e-3)) continue;
    const double target = st.bound_before + 0.5 * (st.bound_after - st.bound_before);
    o.gap_closed = [target](double v) { return v >= target; };
    DualSimplex lp2;
    load(lp2, p);
    const CutLoopStats s2 = cut_loop(p, lp2, o, log, timer, kInf);
    CHECK(s2.bound_after >= target - 1e-6);
    CHECK(lp2.factor_ready());  // the loop ends on a solve
  }
  const long long n = stale() - c0;
  std::printf("  %lld gap tests without a factor\n", n);
  CHECK(n > 0 || DualSimplex::lu_border());
}
