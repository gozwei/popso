// safe_objective's trust in the LP objective where the objective's constant cancels part of c^T x (T-0145,
// MILP_SAFE_OFFSET_TOL, off by default): within 1e-6 of the displayed magnitude |c^T x + constant|, tested on an
// error-free safe bound where the plain one does not support it, instead of 1e-6 |c^T x|.
// - A LP whose objective is 1e-3 above what its duals prove, with c^T x at 1e6 and a displayed objective of -10: trusted
//   without the switch, below with it; as without the switch where the constant cancels nothing.
// - At c^T x = 1e12 (one ulp is 1.2e-4) an LP below by the rounding of its own objective's sum, and one that only the
//   error-free bound supports: still below in plain arithmetic, which reduced-cost fixing and conflicts go by (T-0507).
// - Random LPs against the exact Lagrangian (expansions of doubles): never above it by more than the tolerance.
// - T-0332's construction: MIPs with a fixed column of cost 1 at K (1e6, 1e9, 1e12) and the constant -K.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// MILP_SAFE_OFFSET_TOL set for the scope, then back to the environment.
struct OffsetTol {
  explicit OffsetTol(int mode) { DualSimplex::set_safe_offset_tol(mode); }
  ~OffsetTol() { DualSimplex::set_safe_offset_tol(-1); }
};

// MILP_LP_SAFE_EXACT likewise.
struct SafeExact {
  explicit SafeExact(int mode) { DualSimplex::set_safe_exact(mode); }
  ~SafeExact() { DualSimplex::set_safe_exact(-1); }
};

// A sum of doubles held exactly, as a nonoverlapping expansion in increasing magnitude (Shewchuk, "Adaptive precision
// floating-point arithmetic", 1997: grow-expansion, zero components dropped). Exact while nothing over- or underflows.
struct Exact {
  std::vector<double> e;
  void add(double b) {
    std::vector<double> r;
    double q = b;
    for (const double x : e) {
      const double s = q + x, h = exact::two_sum_err(q, x, s);
      if (h != 0.0) r.push_back(h);
      q = s;
    }
    if (q != 0.0) r.push_back(q);
    e = std::move(r);
  }
  void add_product(double a, double b) {
    const double p = a * b;
    add(std::fma(a, b, -p));
    add(p);
  }
  // Plus f times x.
  void add_scaled(const Exact& x, double f) {
    for (const double t : x.e) add_product(t, f);
  }
  int sign() const { return e.empty() ? 0 : e.back() > 0.0 ? 1 : -1; }
  double value() const {  // rounded, for messages and tolerances
    double v = 0.0;
    for (const double t : e) v += t;
    return v;
  }
};

// x >= d exactly.
bool at_least(Exact x, double d) {
  x.add(-d);
  return x.sign() >= 0;
}

// min k s - 10 y - 1e-8 f with s fixed at 1 (its value times its cost: k), y in [0, 1], f >= 0, f + y <= 100001: the
// optimum y = 1, f = 1e5 is k - 10 - 1e-3. f's reduced cost is inside the dual tolerance, so the dual simplex stops at
// f = 0, 1e-3 above what its duals prove (the row implies f's bound).
constexpr double kExcess = 1e-3;

void load_excess(DualSimplex& lp, double k) {
  const SparseMatrix a = SparseMatrix::from_triplets(3, 1, {1, 2}, {0, 0}, {1.0, 1.0});
  lp.load(a, {k, -10.0, -1e-8}, {1.0, 0.0, 0.0}, {1.0, 1.0, kInf}, {-kInf}, {100001.0});
}

}  // namespace

// The default: off when the environment does not set MILP_SAFE_OFFSET_TOL (read once per process).
TEST(lp_safe_offset_tol_default_off) {
  if (std::getenv("MILP_SAFE_OFFSET_TOL") != nullptr) return;
  CHECK(!DualSimplex::safe_offset_tol_enabled());
  DualSimplex::set_safe_offset_tol(1);
  CHECK(DualSimplex::safe_offset_tol_enabled());
  DualSimplex::set_safe_offset_tol(0);
  CHECK(!DualSimplex::safe_offset_tol_enabled());
  DualSimplex::set_safe_offset_tol(-1);
  CHECK(!DualSimplex::safe_offset_tol_enabled());
}

// The LP above at k = 1e6. The constant is set after the solve: before it the range repair, whose tolerance is the
// displayed objective's, would move f.
TEST(lp_safe_offset_tol_excess) {
  if (!DualSimplex::safe_bound_enabled() || !DualSimplex::implied_range_enabled()) return;
  const LpOptions opt;
  const double tau = opt.tol.dual_feas, k = 1e6, shown = -10.0 - kExcess;
  for (const int se : {0, 1}) {  // MILP_LP_SAFE_EXACT: the same verdicts
    const SafeExact exact_bound(se);
    DualSimplex lp;
    load_excess(lp, k);
    REQUIRE(lp.solve(opt) == LpStatus::Optimal);
    const double obj = lp.objective();
    std::printf("  safe exact %d: c^T x %.17g, its duals prove %.17g\n", se, obj, lp.safe_bound(lp.row_duals(), tau));
    if (!(obj > k + shown + 0.5 * kExcess)) return;  // the simplex moved f by itself: nothing to show
    for (const int mode : {0, 1}) {
      const OffsetTol sw(mode);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      // No constant, and constants that cancel nothing: one that adds to c^T x, and one so large that less is
      // cancelled than it leaves (|c^T x - 3e6| is above |c^T x|).
      bool below = true;
      for (const double off : {0.0, 1e6, -3e6}) {
        lp.set_objective_offset(off);
        CHECK(lp.safe_objective(tau, &below) == obj);
        CHECK(!below);
      }
      CHECK(DualSimplex::check_counts().offset_tests == c0.offset_tests);
      // The constant -k: the displayed objective is -10.
      lp.set_objective_offset(-k);
      const double b = lp.safe_objective(tau, &below);
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      std::printf("  switch %d: safe objective %.10g below %d (the optimum is %.10g)\n", mode, b - k,
                  static_cast<int>(below), shown);
      CHECK(below == (mode == 1));
      if (mode == 0) {
        CHECK(b == obj);
        CHECK(c1.offset_tests == c0.offset_tests);
      } else {
        CHECK(b <= k + shown + 1e-9);
        CHECK(b >= k + shown - 1e-6);
        CHECK(!lp.safe_rounding_only());
        CHECK(lp.safe_plain().below);  // no reduced-cost fixing from this LP
        CHECK(!lp.safe_plain().rounding_only);
        CHECK(lp.safe_uncarried() == b);
        CHECK(lp.safe_objective(tau) == b);  // the flag may be left out
        CHECK(c1.offset_tests == c0.offset_tests + 1);
        CHECK(c1.offset_exact == c0.offset_exact + 1);
        CHECK(c1.offset_below == c0.offset_below + 1);
        // Partly cancelled: |c^T x + constant| is 5e4, whose tolerance of 0.05 the excess is within.
        lp.set_objective_offset(5e4 - k);
        CHECK(lp.safe_objective(tau, &below) == obj);
        CHECK(!below);
        CHECK(!lp.safe_plain().below);
      }
    }
  }
}

// min 1e12 s + 3.0001 x, s fixed at 1, x >= 1, the constant -1e12: 3.0001. At 1e12 doubles are 2^-13 apart and c^T x
// comes out 2.2e-5 above the optimum, beyond 1e-6 of 3: below, by the rounding of that sum alone, and the value is the
// double under the optimum. Where the sum is rounded down the error-free bound supports the objective. The plain bound
// supports neither (its rounding term is above 1e-4): below in plain arithmetic, so no reduced cost fixes anything.
TEST(lp_safe_offset_tol_rounded_objective) {
  if (!DualSimplex::safe_bound_enabled()) return;
  int lower = 0, confirmed = 0;
  const LpOptions opt;
  const double tau = opt.tol.dual_feas, k = 1e12, ulp = std::ldexp(1.0, -13);
  const SparseMatrix a = SparseMatrix::from_triplets(2, 1, {1}, {0}, {1.0});
  for (const double c : {3.0001, 3.00005, -3.00005}) {
    DualSimplex lp;
    lp.load(a, {k, c}, {1.0, 1.0}, {1.0, 1.0}, {0.0}, {kInf});
    lp.set_objective_offset(-k);
    REQUIRE(lp.solve(opt) == LpStatus::Optimal);
    const double obj = lp.objective();
    const bool above = obj - k > c + 1e-6 * std::abs(c);  // the sum was rounded up, by more than the tolerance
    for (const int mode : {0, 1}) {
      const OffsetTol sw(mode);
      const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
      bool below = true;
      const double b = lp.safe_objective(tau, &below);
      const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
      std::printf("  optimum %.10g, switch %d: objective %.10g, safe objective %.10g below %d\n", c, mode, obj - k,
                  b - k, static_cast<int>(below));
      CHECK(below == (mode == 1 && above));
      CHECK(lp.safe_plain().below == (mode == 1));
      CHECK(!lp.safe_rounding_only() && !lp.safe_plain().rounding_only);
      CHECK(c1.offset_exact == c0.offset_exact + mode);
      CHECK(c1.offset_below == c0.offset_below + (below ? 1 : 0));
      if (below) {
        ++lower;
        CHECK(b - k <= c);
        CHECK(b - k >= c - 1.01 * ulp);
      } else {
        confirmed += mode;
        CHECK(b == obj);
      }
    }
  }
  CHECK(lower >= 1);
  CHECK(confirmed >= 1);
}

// Random LPs, columns boxed and rows with two sides (no charge on an infinite side), some columns of reduced cost
// within the dual tolerance in wide boxes, some fixed at 1e6 to 1e12, and the constant that cancels those. The value
// against the exact Lagrangian L of the LP's duals: with the switch at most 1e-6 max(1, |c^T x + constant|) above it
// (where the LP is below: not above it at all, and within two ulp); without the switch it is above by more in many (or
// the test would show nothing).
TEST(lp_safe_offset_tol_lagrangian_random) {
  if (!DualSimplex::safe_bound_enabled()) return;
  std::mt19937_64 rng(1450001);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const LpOptions opt;
  const double tau = opt.tol.dual_feas;
  int lps = 0, cancel = 0, over_off = 0, below_on = 0, confirmed = 0, same = 0;
  for (int t = 0; t < 600; ++t) {
    const Index m = 1 + static_cast<Index>(rng() % 5), n = 3 + static_cast<Index>(rng() % 6);
    const double K = std::pow(10.0, 6 + static_cast<int>(rng() % 7));
    std::vector<Index> J, I;
    std::vector<double> V, c(n), cl(n), cu(n), rl(m), ru(m);
    for (Index j = 0; j < n; ++j) {
      if (j == 0 || rng() % 6 == 0) {  // the large part
        c[j] = 1.0 + unit(rng);
        cl[j] = cu[j] = K * (1.0 + unit(rng)) * (rng() % 2 ? 1.0 : -1.0);
      } else if (rng() % 3 == 0) {  // within the dual tolerance
        c[j] = (rng() % 2 ? 1.0 : -1.0) * (1.0 + 8.0 * unit(rng)) * 1e-9;
        cl[j] = 0.0, cu[j] = std::pow(10.0, 2 + static_cast<int>(rng() % 4));
      } else {
        c[j] = std::ldexp(static_cast<double>(static_cast<int>(rng() % 4001) - 2000), -8);
        cl[j] = -static_cast<double>(rng() % 4), cu[j] = 1.0 + static_cast<double>(rng() % 5);
      }
      const bool fixed = cl[j] == cu[j];
      for (Index i = 0; i < m && !fixed; ++i)
        if (rng() % 2) {
          const double a = std::ldexp(static_cast<double>(static_cast<int>(rng() % 201) - 100), -4);
          J.push_back(j), I.push_back(i), V.push_back(a);
        }
    }
    for (Index i = 0; i < m; ++i) rl[i] = -10.0 * unit(rng), ru[i] = 10.0 * unit(rng);
    DualSimplex lp;
    lp.load(SparseMatrix::from_triplets(n, m, J, I, V), c, cl, cu, rl, ru);
    if (lp.solve(opt) != LpStatus::Optimal) continue;
    ++lps;
    const double obj = lp.objective();
    const double off = -std::nearbyint(obj);  // after the solve: the range repair has not seen it
    lp.set_objective_offset(off);
    const std::vector<double> y = lp.row_duals();
    Exact L;
    std::vector<Exact> r(n);
    for (Index j = 0; j < n; ++j) r[j].add(c[j]);
    for (Index i = 0; i < m; ++i)
      if (y[i] != 0.0) L.add_product(y[i], y[i] > 0.0 ? rl[i] : ru[i]);
    for (size_t p = 0; p < I.size(); ++p) r[J[p]].add_product(-V[p], y[I[p]]);
    for (Index j = 0; j < n; ++j) L.add_scaled(r[j], r[j].sign() > 0 ? cl[j] : cu[j]);
    const double shown = std::abs(obj + off);
    const double otol = 1e-6 * std::max(1.0, shown);
    Exact top = L;  // L plus the tolerance, and a little for the test's own sums
    top.add(otol * (1.0 + 1e-9));
    bool below = false;
    double v;
    {
      const OffsetTol sw(0);
      v = lp.safe_objective(tau, &below);
      if (!at_least(top, v)) ++over_off;
      if (v == obj && !below) ++same;
    }
    const OffsetTol sw(1);
    v = lp.safe_objective(tau, &below);
    if (shown < std::abs(obj)) ++cancel;
    if (below) ++below_on;
    const bool plain = lp.safe_plain().below;
    if (plain && !below) ++confirmed;
    const double ulp = std::nextafter(std::abs(obj), kInf) - std::abs(obj);
    bool ok = CHECK(below ? at_least(L, v) : v == obj && at_least(top, v));
    ok = CHECK(!lp.safe_rounding_only() && (plain || !below)) && ok;  // an LP is below error-free only if it is plainly
    if (below) ok = CHECK(v < obj && v >= L.value() - 2.0 * ulp - 1e-9) && ok;
    if (!ok)
      std::printf("  case %d: objective %.17g, constant %.17g, Lagrangian %.17g, value %.17g below %d\n", t, obj, off,
                  L.value(), v, static_cast<int>(below));
  }
  std::printf("  %d LPs (%d cancelling): switch off %d beyond the displayed tolerance (%d trusted); on, %d below, %d"
              " supported by the error-free bound alone\n", lps, cancel, over_off, same, below_on, confirmed);
  CHECK(lps >= 200);
  CHECK(over_off >= 20);
  CHECK(confirmed >= 20);
  CHECK(below_on >= over_off);
}

// T-0332's construction (T-0330's shift_mps.py, "fixed"): a MIP plus a continuous column of cost 1 fixed at K and the
// constant -K, without presolve (it would remove the pair) and MILP_OBJ_SHIFT (it would move the column to 0 from 1e10
// on). The optimum does not move, and the node LPs' c^T x is at K.
// The base: a fixed-charge model with a covering row, whose optimum is enumerated.
TEST(lp_safe_offset_tol_shifted_mip) {
  const milp_test::ScopedEnv unshifted("MILP_OBJ_SHIFT", "0");
  std::mt19937_64 rng(1450002);
  for (int t = 0; t < 6; ++t) {
    const int n = 6;
    std::vector<double> f(n), c(n), w(n);
    double cap = 0.0;
    for (int j = 0; j < n; ++j) {
      f[j] = static_cast<double>(20 + rng() % 60) / 7.0;
      c[j] = static_cast<double>(1 + rng() % 24) / 7.0;
      w[j] = static_cast<double>(2 + rng() % 9);
      cap += w[j];
    }
    const double need = std::floor(0.6 * cap);
    // min sum f_j y_j + c_j x_j, sum x_j >= need, 0 <= x_j <= w_j y_j: for each set of open j the cheapest fill.
    double best = kInf;
    for (int s = 0; s < (1 << n); ++s) {
      std::vector<int> open;
      double z = 0.0, left = need;
      for (int j = 0; j < n; ++j)
        if (s >> j & 1) open.push_back(j), z += f[j];
      std::sort(open.begin(), open.end(), [&](int a, int b) { return c[a] < c[b]; });
      for (const int j : open) {
        const double x = std::min(left, w[j]);
        z += c[j] * x;
        left -= x;
      }
      if (left <= 0.0) best = std::min(best, z);
    }
    for (const double K : {1e6, 1e9, 1e12}) {
      ModelBuilder b;
      const Index cover = b.add_row("cover", need, kInf);
      for (int j = 0; j < n; ++j) {
        const std::string s = std::to_string(j);
        const Index y = b.add_col("y" + s, f[j], 0.0, 1.0, VarType::Binary);
        const Index x = b.add_col("x" + s, c[j], 0.0, w[j]);
        const Index r = b.add_row("cap" + s, -kInf, 0.0);
        b.add_coef(cover, x, 1.0);
        b.add_coef(r, x, 1.0);
        b.add_coef(r, y, -w[j]);
      }
      b.add_col("shift", 1.0, K, K);
      b.model().obj_offset = -K;
      const Model m = b.build();
      for (const int mode : {0, 1}) {
        const OffsetTol sw(mode);
        SolverParams p;
        p.presolve = false;
        p.verbosity = 0;
        p.threads = 1;
        p.deterministic = true;
        p.mip_rel_gap = 0.0;
        p.time_limit = 60.0;
        p.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, p);
        const double ulp = std::nextafter(K, kInf) - K;
        std::printf("  model %d (optimum %.10g), K %.0e, switch %d: %s, objective %.10g, bound %.10g, %lld nodes\n", t,
                    best, K, mode, to_string(r.status), r.objective, r.bound, r.stats.nodes);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, best, 1e-6 + 8.0 * ulp);  // c^T x sums 13 terms in doubles at K
        CHECK(r.bound <= best + 1e-6 + 8.0 * ulp);
      }
    }
  }
}
