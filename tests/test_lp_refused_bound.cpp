// MILP_LP_REFUSED_BOUND (T-0806, found by T-0781; 3 by default since T-0723): an LP with a column that its reduced cost still
// moves toward an infinite side, and that no ratio step measures, gives the search no bound. The safe bound charges such a column
// |r_j| max(1, |x_j|, |l_j|), an estimate: in the product chain p = 2^k q, v = p - q, p - v <= U the column p has the
// reduced cost -2^-k and 2^k U to go, and a MIP with such a chain was closed at its root, OPTIMAL 0 for -U.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

#include "fuzz_limit.hpp"
#include "milp/core/model.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// MILP_LP_REFUSED_BOUND for the scope, with the switches it works with (the nominal steps at 2 and the relative noise floor,
// or neither), then back to the environment. The ratio steps and the hidden charges are at their defaults, so the tests hold
// in any run.
struct Refused {
  Refused(int mode, bool group) {
    DualSimplex::set_refused_bound(mode);
    DualSimplex::set_ratio_degen(group ? 2 : 0);
    DualSimplex::set_dual_floor(group ? 1 : 0);
    DualSimplex::set_ratio_range(2);
    DualSimplex::set_safe_hidden(1);
    DualSimplex::set_step_ftran_scale(0);
    DualSimplex::set_col_scale(0);
  }
  ~Refused() {
    DualSimplex::set_refused_bound(-1);
    DualSimplex::set_ratio_degen(-1);
    DualSimplex::set_dual_floor(-1);
    DualSimplex::set_ratio_range(-1);
    DualSimplex::set_safe_hidden(-1);
    DualSimplex::set_step_ftran_scale(-1);
    DualSimplex::set_col_scale(-1);
  }
};

double two(int e) { return std::ldexp(1.0, e); }

// min -q; p = 2^k q, v = p - q, p - v <= u, all >= 0: q <= u, optimum -u.
Model chain(int k, double u, bool integer) {
  ModelBuilder b;
  const Index q = b.add_col("q", -1.0, 0.0, kInf, integer ? VarType::Integer : VarType::Continuous);
  const Index p = b.add_col("p", 0.0, 0.0, kInf);
  const Index v = b.add_col("v", 0.0, 0.0, kInf);
  const Index r0 = b.add_row("r0", 0.0, 0.0);
  b.add_coef(r0, q, -two(k));
  b.add_coef(r0, p, 1.0);
  const Index r1 = b.add_row("r1", 0.0, 0.0);
  b.add_coef(r1, q, 1.0);
  b.add_coef(r1, p, -1.0);
  b.add_coef(r1, v, 1.0);
  const Index r2 = b.add_row("r2", -kInf, u);
  b.add_coef(r2, p, 1.0);
  b.add_coef(r2, v, -1.0);
  return b.build();
}

// The chain with q continuous beside a binary z at cost 0.5, q + z >= 1: optimum -u at z = 0 (u >= 1). With z fixed at 1 the
// LP stops at a basis where nothing blocks p from 2^47 on (its entry 2^-k is below the ftran's 1e-14): no step is recorded,
// the charge is 2^-k alone, and no repair begins that could be refused.
Model link(int k, double u) {
  ModelBuilder b;
  const Index q = b.add_col("q", -1.0, 0.0, kInf);
  const Index p = b.add_col("p", 0.0, 0.0, kInf);
  const Index v = b.add_col("v", 0.0, 0.0, kInf);
  const Index z = b.add_col("z", 0.5, 0.0, 1.0, VarType::Integer);
  const Index r0 = b.add_row("r0", 0.0, 0.0);
  b.add_coef(r0, q, -two(k));
  b.add_coef(r0, p, 1.0);
  const Index r1 = b.add_row("r1", 0.0, 0.0);
  b.add_coef(r1, q, 1.0);
  b.add_coef(r1, p, -1.0);
  b.add_coef(r1, v, 1.0);
  const Index r2 = b.add_row("r2", -kInf, u);
  b.add_coef(r2, p, 1.0);
  b.add_coef(r2, v, -1.0);
  const Index r3 = b.add_row("k", 1.0, kInf);
  b.add_coef(r3, q, 1.0);
  b.add_coef(r3, z, 1.0);
  return b.build();
}

// min -c q; p - v - q = 0, 2^k q = 2 p, p - v <= 3, all >= 0: q <= 3, optimum -3 c. The columns and the rows in the order of
// the private family's model, its fixed integers left out.
Model leaf(int k, double c) {
  ModelBuilder b;
  const Index v = b.add_col("v", 0.0, 0.0, kInf);
  const Index p = b.add_col("p", 0.0, 0.0, kInf);
  const Index q = b.add_col("q", -c, 0.0, kInf);
  const Index r0 = b.add_row("r0", 0.0, 0.0);
  b.add_coef(r0, v, -1.0);
  b.add_coef(r0, p, 1.0);
  b.add_coef(r0, q, -1.0);
  const Index r2 = b.add_row("r2", 0.0, 0.0);
  b.add_coef(r2, p, -2.0);
  b.add_coef(r2, q, two(k));
  const Index r3 = b.add_row("r3", -kInf, 3.0);
  b.add_coef(r3, v, -1.0);
  b.add_coef(r3, p, 1.0);
  return b.build();
}

// A small MIP with nothing hidden: max 5a + 4b + 3c + 2d + y over two knapsacks, y continuous.
Model ordinary() {
  ModelBuilder b;
  const double cost[] = {-5.0, -4.0, -3.0, -2.0}, w0[] = {2.0, 3.0, 1.0, 2.0}, w1[] = {4.0, 1.0, 2.0, 3.0};
  const Index r0 = b.add_row("k0", -kInf, 5.5), r1 = b.add_row("k1", -kInf, 7.5);
  for (int j = 0; j < 4; ++j) {
    const Index x = b.add_col("x" + std::to_string(j), cost[j], 0.0, 3.0, VarType::Integer);
    b.add_coef(r0, x, w0[j]);
    b.add_coef(r1, x, w1[j]);
  }
  const Index y = b.add_col("y", -1.0, 0.0, kInf);
  b.add_coef(r0, y, 1.5);
  b.add_coef(r1, y, 0.5);
  return b.build();
}

SolverParams params(bool presolve) {
  SolverParams p;
  p.presolve = presolve;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

long long without_bound() {
  const DualSimplex::CheckCounts c = DualSimplex::check_counts();
  return c.open_refused + c.open_unrepaired;
}

}  // namespace

// 3 by default (read once per process), and the override.
TEST(lp_refused_bound_mode) {
  if (std::getenv("MILP_LP_REFUSED_BOUND") == nullptr) CHECK_EQ(DualSimplex::refused_bound_mode(), 3);
  for (const int mode : {3, 2, 1, 0}) {
    DualSimplex::set_refused_bound(mode);
    CHECK_EQ(DualSimplex::refused_bound_mode(), mode);
  }
  DualSimplex::set_refused_bound(-1);
}

// The LP under the MIPs below. Where the solve does not reach -u, the switch takes its bound away; off, nothing is counted.
// The next solve of the same object, with p's range finite, has its bound again.
TEST(lp_refused_bound_lp) {
  const LpOptions o;
  int short_of = 0, none = 0;
  for (const int k : {38, 40, 42, 44, 46}) {
    for (const int mode : {0, 1, 2, 3}) {
      const Refused sw(mode, true);
      const Model m = chain(k, 3.0, false);
      DualSimplex lp;
      lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
      const long long c0 = without_bound();
      REQUIRE(lp.solve(o) == LpStatus::Optimal);
      bool below = false;
      const double b = lp.safe_objective(o.tol.dual_feas, &below);
      std::printf("  2^%d, MILP_LP_REFUSED_BOUND=%d: objective %.6g, repair refused %d, bound %.6g\n", k, mode, lp.objective(),
                  lp.range_rejected() ? 1 : 0, b);
      if (mode == 0) {
        CHECK(!lp.no_bound());
        CHECK_EQ(without_bound() - c0, 0);
        continue;
      }
      if (lp.objective() > -3.0 + 1e-5) ++short_of;
      CHECK(b <= -3.0 + 1e-5);  // a bound, or none
      CHECK_EQ(lp.no_bound(), b == -kInf);
      if (!lp.no_bound()) continue;
      ++none;
      CHECK(below);
      CHECK_EQ(without_bound() - c0, 1);
      // q <= 1: p's range is finite by its row, so the charge is a bound, and the optimum is -1.
      lp.set_col_bounds(0, 0.0, 1.0);
      REQUIRE(lp.solve(o) == LpStatus::Optimal);
      CHECK(!lp.no_bound());
      const double bounded = lp.safe_objective(o.tol.dual_feas);
      CHECK(bounded > -2.0 && bounded <= -1.0 + 1e-5);
    }
  }
  CHECK(short_of == 0 || none > 0);
}

// T-0852, found by T-0849 (the private family "prod", 7300 #1254): the LP of the leaf that holds the optimum. At the basis where
// it stops the row dual behind v is -c 2^-(k-1), below 1e-14, and an update of the factor leaves it out: v's reduced cost
// reads 0, =2 sees nothing open, and the objective 0 is a bound that the search believes. The refined duals show it (=3).
TEST(lp_refused_bound_unseen_lp) {
  const LpOptions o;
  int wrong2 = 0, unseen = 0;
  for (const int k : {44, 46, 47, 48, 49, 50, 51, 52}) {
    for (const double c : {1.0, 2.5, 7.0}) {
      const Model m = leaf(k, c);
      for (const int mode : {2, 3}) {
        const Refused sw(mode, true);
        DualSimplex lp;
        lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
        const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
        REQUIRE(lp.solve(o) == LpStatus::Optimal);
        const double b = lp.safe_objective(o.tol.dual_feas);
        const long long only = DualSimplex::check_counts().open_unseen - c0.open_unseen;
        std::printf("  2^%d, cost %g, MILP_LP_REFUSED_BOUND=%d: objective %.6g of %.6g, bound %.6g, only refined %lld\n", k, c,
                    mode, lp.objective(), -3.0 * c, b, only);
        if (mode == 2) {
          CHECK_EQ(only, 0);
          wrong2 += b > -3.0 * c + 1e-5;
        } else {
          CHECK(b <= -3.0 * c + 1e-5);
          CHECK(only == 0 || lp.no_bound());
          unseen += only > 0;
        }
      }
    }
  }
  CHECK(wrong2 == 0 || unseen > 0);
}

// Costs that cancel but for the rounding of the data: y's reduced cost c - a - b is 0 in decimals and not in doubles (0.3 -
// 0.1 - 0.2 is -2.8e-17). That size says nothing about a column: =3 counts none by it, and the bound is the one of =2.
TEST(lp_refused_bound_unseen_rounding) {
  const LpOptions o;
  const double costs[][3] = {{0.1, 0.2, 0.3}, {0.1, 0.7, 0.8}, {1.1, 2.2, 3.3}, {0.4, 0.2, 0.6}, {1e6 + 0.1, 0.2, 1e6 + 0.3}};
  for (const auto& c : costs) {
    ModelBuilder b;
    const Index x = b.add_col("x", c[0], 0.0, kInf);
    const Index z = b.add_col("z", c[1], 0.0, kInf);
    const Index y = b.add_col("y", c[2], 0.0, kInf);
    const Index r0 = b.add_row("r0", 1.0, kInf), r1 = b.add_row("r1", 1.0, kInf);
    b.add_coef(r0, x, 1.0);
    b.add_coef(r0, y, 1.0);
    b.add_coef(r1, z, 1.0);
    b.add_coef(r1, y, 1.0);
    const Model m = b.build();
    for (const bool group : {false, true}) {
      double bound2 = 0.0;
      for (const int mode : {2, 3}) {
        const Refused sw(mode, group);
        DualSimplex lp;
        lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
        const long long c0 = DualSimplex::check_counts().open_unseen;
        REQUIRE(lp.solve(o) == LpStatus::Optimal);
        const double bound = lp.safe_objective(o.tol.dual_feas);
        std::printf("  costs %.17g %.17g %.17g, group %d, MILP_LP_REFUSED_BOUND=%d: bound %.17g\n", c[0], c[1], c[2],
                    group ? 1 : 0, mode, bound);
        CHECK_EQ(DualSimplex::check_counts().open_unseen - c0, 0);
        if (mode == 2) bound2 = bound;
        CHECK(bound == bound2);
      }
    }
  }
}

// Small integers, one LP after another from the last basis: where a row's dual is exactly 0, the refinement leaves some
// 1e-32 to 1e-37 of either sign. No finite step gains anything by that: =3 counts no column, and the LP keeps its bound.
// (Before T-0723 a few of these LPs lost it, others on each machine: fused multiply-adds change the remainders.)
TEST(lp_refused_bound_unseen_remainder) {
  const Refused sw(3, true);
  const LpOptions o;
  std::mt19937 rng(43);
  const auto draw = [&](int lo, int count) { return static_cast<double>(lo + static_cast<int>(rng() % count)); };
  long long unseen = 0;
  int optimal = 0, no_bound = 0;
  for (int it = 0; it < milp_test::sanitized_count(12000, 15); ++it) {
    const Index n = 4 + static_cast<Index>(rng() % 5), m = 3 + static_cast<Index>(rng() % 5);
    ModelBuilder b;
    for (Index j = 0; j < n; ++j) {
      const double c = draw(-5, 11), lo = draw(-2, 3);
      const bool open = rng() % 2 == 0;
      b.add_col("x" + std::to_string(j), c, lo, open ? kInf : lo + draw(1, 5));
    }
    for (Index i = 0; i < m; ++i) {
      const double side = draw(0, 10);
      const Index r = rng() % 2 ? b.add_row("r" + std::to_string(i), -kInf, side) : b.add_row("r" + std::to_string(i), -side, kInf);
      for (Index j = 0; j < n; ++j) {
        const double v = draw(-5, 11);
        if (rng() % 2 && v != 0.0) b.add_coef(r, j, v);
      }
    }
    const Model mod = b.build();
    DualSimplex lp;
    lp.load(mod.A, mod.obj, mod.col_lb, mod.col_ub, mod.row_lb, mod.row_ub);
    for (int step = 0; step < 12; ++step) {
      const long long c0 = DualSimplex::check_counts().open_unseen;
      if (lp.solve(o) == LpStatus::Optimal) {
        ++optimal;
        unseen += DualSimplex::check_counts().open_unseen - c0;
        no_bound += lp.safe_objective(o.tol.dual_feas) == -kInf;
      }
      const Index j = static_cast<Index>(rng() % n);
      const double lo = draw(-2, 4);
      const bool open = rng() % 2 == 0;
      lp.set_col_bounds(j, lo, open ? kInf : lo + draw(0, 5));
    }
  }
  std::printf("  %d optimal LPs, %lld by a remainder only, %d without a bound\n", optimal, unseen, no_bound);
  CHECK(optimal > 50);
  CHECK_EQ(unseen, 0);
  CHECK_EQ(no_bound, 0);  // the safe bound stays finite
}

// The same in the rows: the dual of r1 is c - a 3 (0.3 - 0.1 * 3), 0 in decimals and some 1e-17 in doubles, and x and z are
// free, so nothing stops r1's logical. What counts is the rounding in the basic columns' terms, not the dual's own size.
TEST(lp_refused_bound_unseen_row_rounding) {
  const LpOptions o;
  const double data[][3] = {{0.1, 3.0, 0.3}, {0.1, 7.0, 0.7}, {0.7, 3.0, 2.1}, {0.07, 3.0, 0.21}, {0.3, 11.0, 3.3},
                            {0.6, 7.0, 4.2}, {1.1, 3.0, 3.3}, {0.12, 9.0, 1.08}};
  for (const auto& d : data) {
    for (const double sign : {1.0, -1.0}) {  // both directions of the logical
      ModelBuilder b;
      const Index x = b.add_col("x", d[1], -kInf, kInf);
      const Index z = b.add_col("z", sign * d[2], -kInf, kInf);
      const Index r0 = b.add_row("r0", 5.0, kInf), r1 = b.add_row("r1", 1.0, kInf);
      b.add_coef(r0, x, 1.0);
      b.add_coef(r0, z, sign * d[0]);
      b.add_coef(r1, z, 1.0);
      const Model m = b.build();
      double bound2 = 0.0;
      for (const int mode : {2, 3}) {
        const Refused sw(mode, true);
        DualSimplex lp;
        lp.load(m.A, m.obj, m.col_lb, m.col_ub, m.row_lb, m.row_ub);
        const long long c0 = DualSimplex::check_counts().open_unseen;
        REQUIRE(lp.solve(o) == LpStatus::Optimal);
        const double bound = lp.safe_objective(o.tol.dual_feas);
        std::printf("  %g - %g * %g = %.3g, sign %g, MILP_LP_REFUSED_BOUND=%d: objective %.17g, bound %.17g, only refined %lld\n",
                    d[2], d[0], d[1], std::fma(-d[0], d[1], d[2]), sign, mode, lp.objective(), bound,
                    DualSimplex::check_counts().open_unseen - c0);
        CHECK_EQ(DualSimplex::check_counts().open_unseen - c0, 0);
        if (mode == 2) bound2 = bound;
        CHECK(bound == bound2);
      }
    }
  }
}

// The task's MIP: q integer, no presolve. Not OPTIMAL at a worse point, and the bound is one.
TEST(lp_refused_bound_integer_chain) {
  for (const int k : {12, 24, 36, 40, 44, 46}) {
    for (const double u : {1.0, 3.0}) {
      const Model m = chain(k, u, true);
      for (const int mode : {0, 1, 2, 3}) {
        const Refused sw(mode, true);
        const milp_test::ScopedEnv fixed("MILP_FIXED_LP_SAFE", "1");
        const SolveResult r = solve(m, params(false));
        std::printf("  2^%d, u %g, MILP_LP_REFUSED_BOUND=%d: %s %.6g, bound %.6g, %lld nodes\n", k, u, mode, to_string(r.status),
                    r.objective, r.bound, static_cast<long long>(r.stats.nodes));
        if (mode == 0) continue;  // OPTIMAL 0 from 2^40 on
        CHECK(r.status == Status::Optimal || r.status == Status::NumericalError);
        if (r.status == Status::Optimal) CHECK_NEAR(r.objective, -u, 1e-5);
        CHECK(r.bound <= -u + 1e-5);
      }
    }
  }
}

// The same with q continuous: =2 is no wrong answer. =1 leaves the LPs whose repair never began (2^47 and on, see link).
TEST(lp_refused_bound_link_chain) {
  for (const int k : {12, 24, 40, 44, 47, 50, 54, 56}) {
    for (const double u : {1.0, 3.0}) {
      const Model m = link(k, u);
      for (const int mode : {0, 1, 2, 3}) {
        const Refused sw(mode, true);
        const milp_test::ScopedEnv fixed("MILP_FIXED_LP_SAFE", "1");
        const SolveResult r = solve(m, params(false));
        std::printf("  2^%d, u %g, MILP_LP_REFUSED_BOUND=%d: %s %.6g, bound %.6g, %lld nodes\n", k, u, mode, to_string(r.status),
                    r.objective, r.bound, static_cast<long long>(r.stats.nodes));
        if (mode < 2) continue;
        CHECK(r.status == Status::Optimal || r.status == Status::NumericalError);
        if (r.status == Status::Optimal) CHECK_NEAR(r.objective, -u, 1e-5);
        CHECK(r.bound <= -u + 1e-5);
      }
    }
  }
}

// The control: no column is left unmeasured, and the solve is the same at every value, with the other switches and without.
TEST(lp_refused_bound_control) {
  const Model m = ordinary();
  for (const bool group : {false, true}) {
    for (const bool presolve : {false, true}) {
      SolveResult off;
      for (const int mode : {0, 1, 2, 3}) {
        const Refused sw(mode, group);
        const long long c0 = without_bound();
        const SolveResult r = solve(m, params(presolve));
        CHECK_EQ(without_bound() - c0, 0);
        REQUIRE(r.status == Status::Optimal);
        if (mode == 0) {
          off = r;
          continue;
        }
        CHECK(r.objective == off.objective);
        CHECK(r.bound == off.bound);
        CHECK_EQ(r.stats.nodes, off.stats.nodes);
        CHECK_EQ(r.stats.lp_iterations, off.stats.lp_iterations);
        CHECK_EQ(r.stats.work, off.stats.work);
      }
    }
  }
}
