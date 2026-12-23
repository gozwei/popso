// T-0876, MILP_PROP_INT_ABS (off by default; propagation.hpp): an integer column's bound implied by a row is rounded
// with an epsilon of at most what 1e-6 (and the quotient's rounding) is worth in x on that row, not 1e-9 in x.
// np8090002-1111/pre1.mps (T-0809's case, here tests/data/regression/t0876_np1111_pre1.mps) without presolve: row r2,
// 703879609.042392 c0 <= 703879609.0416212 on a binary, implies c0 <= 1 - 1.1e-12, which floor(v + 1e-9) rounds to 1,
// though c0 = 1 misses the row by 7.7e-4. Every node LP kept c0 at 1 - 1.1e-12 (integral within the tolerance) and
// the search ran to its node limit with the bound 0.0438 (c0's cost) below the optimum -6.851707133.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/propagation.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

constexpr double kR2a = 703879609.042392, kR2rhs = 703879609.0416212;  // pre1's row r2

std::string regression_file(const char* name) { return std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name; }

// Sets the switch for the scope (0 off, 1 on), then back to the environment.
struct PropIntAbs {
  explicit PropIntAbs(int on) { set_prop_int_abs(on); }
  ~PropIntAbs() { set_prop_int_abs(-1); }
};

// One row lo <= a x <= hi on an integer column x in [l, u].
MipProblem one_row(double a, double lo, double hi, double l, double u) {
  ModelBuilder b;
  b.add_col("x", 0.0, l, u, l == 0.0 && u == 1.0 ? VarType::Binary : VarType::Integer);
  const Index r = b.add_row("r", lo, hi);
  b.add_coef(r, 0, a);
  MipProblem p;
  MipProblem::from_model(b.build(), &p);
  return p;
}

// Propagates p from the box [lb, ub] (in place) with the switch `on`; whether no row failed.
bool prop(const MipProblem& p, int on, bool robust, std::vector<double>& lb, std::vector<double>& ub) {
  PropIntAbs sw(on);
  DomainPropagator d(p);
  d.robust = robust;
  std::vector<Index> seeds, t;
  for (Index j = 0; j < p.num_cols(); ++j) seeds.push_back(j);
  return d.propagate(lb, ub, seeds, t);
}

}  // namespace

// The default: off when the environment does not set MILP_PROP_INT_ABS.
TEST(prop_int_abs_default_off) {
  if (std::getenv("MILP_PROP_INT_ABS") != nullptr) return;
  CHECK(!prop_int_abs_enabled());
  set_prop_int_abs(1);
  CHECK(prop_int_abs_enabled());
  set_prop_int_abs(0);
  CHECK(!prop_int_abs_enabled());
  set_prop_int_abs(-1);
  CHECK(!prop_int_abs_enabled());
}

// pre1's r2: off, c0 keeps its upper bound 1, and c0 = 1 passes; on, c0 <= 0, and the node c0 = 1 fails. Both with and
// without `robust`; the process's counts move by one each.
TEST(prop_int_abs_pre1_r2) {
  const MipProblem p = one_row(kR2a, -kInf, kR2rhs, 0.0, 1.0);
  REQUIRE(p.num_cols() == 1);
  for (int robust = 0; robust < 2; ++robust) {
    for (int on = 0; on < 2; ++on) {
      const PropIntAbsStats s0 = prop_int_abs_stats();
      std::vector<double> lb{0.0}, ub{1.0};
      CHECK(prop(p, on, robust != 0, lb, ub));
      CHECK_EQ(lb[0], 0.0);
      CHECK_EQ(ub[0], on ? 0.0 : 1.0);
      std::vector<double> lb1{1.0}, ub1{1.0};
      CHECK_EQ(prop(p, on, robust != 0, lb1, ub1), on == 0);
      const PropIntAbsStats s1 = prop_int_abs_stats();
      CHECK_EQ(s1.tighter - s0.tighter, on ? 1LL : 0LL);
      CHECK_EQ(s1.failed - s0.failed, on ? 1LL : 0LL);
    }
  }
}

// The four sides (upper / lower row side, a > 0 / a < 0) on a general integer x in [0, 10] with |a| = 7e8: a side 1e-3
// short of x = 3 (7e8 x = 2.1e9) bounds x at 3 off and at 2 (or 4) on. One ulp of 2.1e9 short (2.4e-7, within 1e-6):
// 3 either way.
TEST(prop_int_abs_sides) {
  constexpr double a = 7e8, at3 = 2.1e9;
  const double ulp_below = std::nextafter(at3, 0.0), ulp_above = std::nextafter(at3, 1e10);
  REQUIRE(at3 - ulp_below < 1e-6 && ulp_above - at3 < 1e-6);
  struct Case {
    double a, lo, hi;
    bool upper;          // the side bounds x from above
    double off, on;      // the bound found with the switch off / on
  };
  const Case cases[] = {
      {a, -kInf, at3 - 1e-3, true, 3.0, 2.0},        {a, at3 + 1e-3, kInf, false, 3.0, 4.0},
      {-a, -kInf, -(at3 + 1e-3), false, 3.0, 4.0},   {-a, -(at3 - 1e-3), kInf, true, 3.0, 2.0},
      {a, -kInf, ulp_below, true, 3.0, 3.0},         {a, ulp_above, kInf, false, 3.0, 3.0},
      {-a, -kInf, -ulp_above, false, 3.0, 3.0},      {-a, -ulp_below, kInf, true, 3.0, 3.0},
  };
  for (const Case& c : cases) {
    const MipProblem p = one_row(c.a, c.lo, c.hi, 0.0, 10.0);
    for (int robust = 0; robust < 2; ++robust) {
      for (int on = 0; on < 2; ++on) {
        std::vector<double> lb{0.0}, ub{10.0};
        CHECK(prop(p, on, robust != 0, lb, ub));
        CHECK_EQ(c.upper ? ub[0] : lb[0], on ? c.on : c.off);
        CHECK_EQ(c.upper ? lb[0] : ub[0], c.upper ? 0.0 : 10.0);
      }
    }
  }
}

// The objective's cutoff row is left as it was: a cost of 7e8 on x with the cutoff 1e-3 short of x = 3 bounds x at 3.
TEST(prop_int_abs_not_the_cutoff_row) {
  ModelBuilder b;
  b.add_col("x", 7e8, 0.0, 10.0, VarType::Integer);
  b.add_col("y", 0.0, 0.0, 10.0, VarType::Integer);
  const Index r = b.add_row("r", -kInf, 20.0);
  b.add_coef(r, 1, 1.0);
  MipProblem p;
  REQUIRE(MipProblem::from_model(b.build(), &p));
  for (int on = 0; on < 2; ++on) {
    PropIntAbs sw(on);
    DomainPropagator d(p);
    d.robust = true;
    d.enable_objective();
    d.set_objective_cutoff(2.1e9 - 1e-3);
    std::vector<double> lb = p.col_lb, ub = p.col_ub;
    std::vector<Index> t;
    CHECK(d.propagate(lb, ub, {0, 1}, t));
    CHECK_EQ(ub[0], 3.0);
  }
}

// Where |a| 1e-9 <= 1e-6 (|a| up to 1000) nothing changes: random rows of 1 to 4 integer columns with |a| in [1e-3,
// 1000] and random sides, the bounds and verdicts on and off agree.
TEST(prop_int_abs_small_coefficients_same) {
  std::mt19937_64 rng(876001);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  int differ = 0, tightened = 0;
  for (int trial = 0; trial < 3000; ++trial) {
    const int n = 1 + static_cast<int>(rng() % 4);
    ModelBuilder b;
    for (int k = 0; k < n; ++k) {
      const double l = std::floor(unit(rng) * 20.0 - 10.0);
      b.add_col("x" + std::to_string(k), 0.0, l, l + std::floor(unit(rng) * 6.0), VarType::Integer);
    }
    const double lo = unit(rng) < 0.5 ? -kInf : (unit(rng) - 0.5) * 4000.0;
    const double hi = unit(rng) < 0.5 && lo > -kInf ? kInf : (std::isfinite(lo) ? lo : -2000.0) + unit(rng) * 4000.0;
    const Index r = b.add_row("r", lo, hi);
    for (int k = 0; k < n; ++k) {
      const double mag = trial % 7 == 0 ? 1000.0 : std::pow(10.0, unit(rng) * 6.0 - 3.0);
      b.add_coef(r, k, unit(rng) < 0.5 ? mag : -mag);
    }
    MipProblem p;
    REQUIRE(MipProblem::from_model(b.build(), &p));
    std::vector<double> lb0 = p.col_lb, ub0 = p.col_ub, lb1 = p.col_lb, ub1 = p.col_ub;
    const bool robust = trial % 2 == 0;
    const bool ok0 = prop(p, 0, robust, lb0, ub0), ok1 = prop(p, 1, robust, lb1, ub1);
    if (ok0 != ok1 || (ok0 && (lb0 != lb1 || ub0 != ub1))) ++differ;
    if (ok0 && (lb0 != p.col_lb || ub0 != p.col_ub)) ++tightened;
  }
  std::printf("  |a| <= 1000: %d of 3000 rows tighten a bound, %d differ with the switch\n", tightened, differ);
  CHECK(tightened > 100);
  CHECK_EQ(differ, 0);
}

// No integer point that meets the row to 1e-6 is cut off: rows of 1 to 3 integer columns with |a| from 0.5 to 2^29 on
// boxes of up to 7 values a column, every activity exact (a multiple of 2^-20 below 2^33), each point of the box checked
// against the bounds propagated with the switch on and off, with and without `robust`. The sides: through a planted
// point of the box, 2^-20 (9.5e-7) beyond it or exactly; or (one row in two) a step of the first column beyond it less
// g in [2^-20, 1], which leaves the next value of that column missing the row by g plus what the others add: the
// switch drops it from 2e-6 or so (plus the rounding term) on a row whose other columns add little.
TEST(prop_int_abs_keeps_every_point_within_1e6) {
  std::mt19937_64 rng(876002);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  constexpr double q = 0x1p-20;
  long long points = 0, inside = 0, lost = 0, lost_broken = 0;
  int failed_with_points = 0, failed_broken = 0, tighter_on = 0, failed_on_only = 0;
  double dropped_miss = kInf;
  for (int trial = 0; trial < 8000; ++trial) {
    const bool wide = trial % 2 == 0;  // |a| < 2^23, |x| <= 53; else |a| < 2^29, |x| <= 4
    const bool step = trial % 4 >= 2;   // the side a step of column 0 beyond the planted point, less g
    const int n = 1 + static_cast<int>(rng() % 3);
    std::vector<double> a(n), xs(n), l(n), u(n);
    double act = 0.0;
    ModelBuilder b;
    for (int k = 0; k < n; ++k) {
      // Column 0 large; the others of any size (small ones leave the residual small, where the switch can act).
      const int e = k == 0 ? static_cast<int>(10.0 + unit(rng) * (wide ? 13.0 : 19.0))
                           : static_cast<int>(unit(rng) * (wide ? 23.0 : 29.0));
      const double mag = std::ldexp(1.0, e);
      a[k] = std::max(q, std::floor(mag * (1.0 + unit(rng)) / 2.0 / q) * q);  // in [mag / 2, mag), on the grid
      if (rng() % 2) a[k] = -a[k];
      xs[k] = std::floor(unit(rng) * (wide ? 101.0 : 3.0)) - (wide ? 50.0 : 1.0);
      act += a[k] * xs[k];
      l[k] = xs[k] - static_cast<double>(rng() % 4), u[k] = xs[k] + static_cast<double>(rng() % 4);
      b.add_col("x" + std::to_string(k), 0.0, l[k], u[k], VarType::Integer);
    }
    const double delta = rng() % 2 ? q : 0.0;
    const double g = std::ldexp(1.0, -static_cast<int>(unit(rng) * 21.0));  // 2^-20 .. 1, on the grid
    const int type = static_cast<int>(rng() % 3);  // 0: a x <= hi, 1: a x >= lo, 2: an equation
    double lo, hi;
    if (step) {
      // a x <= act + beyond, a x >= act - beyond, or a x = act + beyond (which the planted point misses).
      const double beyond = std::abs(a[0]) - g;
      lo = type == 0 ? -kInf : type == 1 ? act - beyond : act + beyond;
      hi = type == 1 ? kInf : act + beyond;
    } else {
      const double eq = act + (rng() % 2 ? delta : -delta);
      lo = type == 0 ? -kInf : type == 1 ? act + delta : eq;
      hi = type == 1 ? kInf : type == 0 ? act - delta : eq;
    }
    const Index r = b.add_row("r", lo, hi);
    for (int k = 0; k < n; ++k) b.add_coef(r, k, a[k]);
    MipProblem p;
    REQUIRE(MipProblem::from_model(b.build(), &p));
    // The box's points within 1e-6 of the row (exact activities).
    std::vector<std::vector<double>> ok_points;
    std::vector<double> x = l;
    for (;;) {
      double ax = 0.0;
      for (int k = 0; k < n; ++k) ax += a[k] * x[k];
      const double miss = std::max({0.0, ax - hi, lo - ax});
      ++points;
      if (miss <= 1e-6) ok_points.push_back(x);
      int k = 0;
      while (k < n && x[k] == u[k]) x[k] = l[k], ++k;
      if (k == n) break;
      x[k] += 1.0;
    }
    inside += static_cast<long long>(ok_points.size());
    // Arms: 0 off, 1 on, 2 on with MILP_DEBUG_PROP_INT_ABS (no slack and no margin: the control, which must lose some).
    std::vector<double> lb[3], ub[3];
    bool ok[3];
    for (int on = 0; on < 3; ++on) {
      set_prop_int_abs_debug(on == 2 ? 1 : 0);
      lb[on] = p.col_lb, ub[on] = p.col_ub;
      ok[on] = prop(p, on ? 1 : 0, trial % 8 < 4, lb[on], ub[on]);
      set_prop_int_abs_debug(-1);
      long long& lost_here = on == 2 ? lost_broken : lost;
      if (!ok[on]) {
        if (!ok_points.empty()) ++(on == 2 ? failed_broken : failed_with_points);
        continue;
      }
      for (const auto& pt : ok_points) {
        for (int k = 0; k < n; ++k) {
          if (pt[k] < lb[on][k] || pt[k] > ub[on][k]) {
            ++lost_here;
            break;
          }
        }
      }
    }
    if (ok[0] && !ok[1]) ++failed_on_only;
    else if (ok[0] && ok[1] && (lb[0] != lb[1] || ub[0] != ub[1])) ++tighter_on;
    if (ok[0] && (!ok[1] || lb[0] != lb[1] || ub[0] != ub[1])) {
      // The smallest miss among the points that the switch drops (kept without it).
      std::vector<double> y = l;
      for (;;) {
        bool kept0 = true, kept1 = ok[1];
        for (int k = 0; k < n; ++k) {
          kept0 = kept0 && y[k] >= lb[0][k] && y[k] <= ub[0][k];
          kept1 = kept1 && y[k] >= lb[1][k] && y[k] <= ub[1][k];
        }
        if (kept0 && !kept1) {
          double ax = 0.0;
          for (int k = 0; k < n; ++k) ax += a[k] * y[k];
          dropped_miss = std::min(dropped_miss, std::max({0.0, ax - hi, lo - ax}));
        }
        int k = 0;
        while (k < n && y[k] == u[k]) y[k] = l[k], ++k;
        if (k == n) break;
        y[k] += 1.0;
      }
    }
  }
  std::printf("  %lld box points, %lld within 1e-6 of their row; lost: %lld points, %d failed rows that hold one; with "
              "the switch: %d of 8000 rows tighter, %d fail only so; the closest point it drops misses by %.3g\n",
              points, inside, lost, failed_with_points, tighter_on, failed_on_only, dropped_miss);
  std::printf("  control (MILP_DEBUG_PROP_INT_ABS: no slack, no margin): %lld points lost, %d failed rows that hold one\n",
              lost_broken, failed_broken);
  CHECK_EQ(lost, 0LL);
  CHECK_EQ(failed_with_points, 0);
  CHECK(tighter_on + failed_on_only > 200);
  CHECK(dropped_miss > 2e-6);  // beyond the row's slack (1e-6 at least) and 1e-6
  CHECK(lost_broken + failed_broken > 0);  // the rows see a margin that is too small
}

// The case itself, without presolve: optimal at -6.851707133 with the switch in both modes, 1 and 2 threads, well
// inside 1000 nodes. Off, the answer is printed (NODE_LIMIT with the bound -6.8954616 on 4c4a2cb5).
TEST(prop_int_abs_pre1_solve) {
  const Model m = read_mps(regression_file("t0876_np1111_pre1.mps"));
  for (int on = 0; on < 2; ++on) {
    PropIntAbs sw(on);
    for (int det = 0; det < 2; ++det) {
      for (int threads = 1; threads <= 2; ++threads) {
        if (!on && (det || threads > 1)) continue;
        SolverParams params;
        params.verbosity = 0;
        params.presolve = false;
        params.deterministic = det != 0;
        params.threads = threads;
        params.node_limit = 1000;
        params.time_limit = 60.0;
        params.mem_limit_mb = milp_test::kTestMemLimitMb;
        const SolveResult r = solve(m, params);
        if (!on) {
          std::printf("  MILP_PROP_INT_ABS off: status %d, objective %.10g, bound %.10g, %lld nodes\n",
                      static_cast<int>(r.status), r.objective, r.bound, r.stats.nodes);
          continue;
        }
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, -6.851707133, 1e-6);
      }
    }
  }
}
