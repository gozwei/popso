// MILP_COL_UNIT (T-0762; 3 by default since T-0938): a continuous column whose entries are all tiny is brought to ordinary
// units before presolve, by an exact power of two (solver/col_unit.hpp).

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/cuts/cut_frac.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/fixed_sides.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/col_unit.hpp"
#include "milp/solver/solver.hpp"
#include "col_scale.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// The controls' LP. The correctness switches that T-0723 turned on (MILP_LP_DUAL_FLOOR_REL, MILP_LP_RATIO_DEGEN,
// MILP_LP_STEP_FTRAN_SCALE, MILP_LP_REFUSED_BOUND, MILP_FIXED_LP_SAFE, and MILP_FIXED_LP_POINT, which needs the one before)
// cure some of the wrong answers below without any scaling, and make others NUMERIC. A control shows what the scaling alone
// is worth, so it runs with them at 0 (on = false: nothing is changed).
class OldLp {
 public:
  explicit OldLp(bool on = true) : on_(on) {
    if (on_) set(0), env_.set("MILP_FIXED_LP_SAFE", "0");
  }
  ~OldLp() {
    if (on_) set(-1);
  }
  OldLp(const OldLp&) = delete;
  OldLp& operator=(const OldLp&) = delete;

 private:
  static void set(int mode) {
    DualSimplex::set_dual_floor(mode);
    DualSimplex::set_ratio_degen(mode);
    DualSimplex::set_step_ftran_scale(mode);
    DualSimplex::set_refused_bound(mode);
  }
  bool on_;
  milp_test::ScopedEnv env_;
};

// MILP_FARKAS_FREE_TOL (1 by default since T-0938) at mode for the time of the scope, then the environment's value (-1).
struct FreeTol {
  explicit FreeTol(int mode) { DualSimplex::set_farkas_free_tol(mode); }
  FreeTol(const FreeTol&) = delete;
  FreeTol& operator=(const FreeTol&) = delete;
  ~FreeTol() { DualSimplex::set_farkas_free_tol(-1); }
};

SolverParams quiet(bool presolve) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.presolve = presolve;
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 1e-9;
  p.time_limit = 30.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

struct Case {
  MipProblem before, after;
  ColumnUnits units;
};

Case scale(const Model& m, const std::vector<char>& keep = {}) {
  Case s;
  REQUIRE(MipProblem::from_model(m, &s.before));
  s.after = s.before;
  s.units = scale_tiny_columns(s.after, keep, Logger(0));
  return s;
}

constexpr double kE = 0x1p-50;  // the tiny unit of the models below

// min -3 kE x + 2 y with x in [lo, hi] continuous, y in [0, 10] integer, and a x - 4 y <= 1. x is worth 3 of every unit
// it takes of the row, y costs 2 for 4 of them: x goes to its upper bound.
Model one_column(double lo, double hi, double a = kE, double cost = -3.0 * kE, double other = -4.0) {
  ModelBuilder b;
  const Index x = b.add_col("x", cost, lo, hi);
  const Index y = b.add_col("y", 2.0, 0.0, 10.0, VarType::Integer);
  const Index r = b.add_row("r", -kInf, 1.0);
  b.add_coef(r, x, a);
  b.add_coef(r, y, other);
  return b.build();
}

// x up to 22.5 units: 22.5 - 4 y <= 1, so y = 6 and the objective is -67.5 + 12 (y = 5 allows 21 units: -63 + 10 = -53).
constexpr double kBest = -55.5;
Model tiny() { return one_column(0.0, 22.5 / kE); }

}  // namespace

// Models of T-0759 and T-0696 (private/analysis/t0759/report.md), each with one such column; the optima are exact. The
// controls, with the switch off: a wrong OPTIMAL or NUMERIC, but for tiny674, which only presolve gets wrong, and m81,
// which ends NUMERIC in the default mode only (with presolve; not deterministic, so no control here). That is the LP of
// before T-0723 (OldLp) with MILP_LP_COL_SCALE=0 and MILP_CUT_FRAC_SAFE=0. At the defaults of these two (2 and 1 since
// T-0771) that LP and the cuts are right on all of them, and without this switch only the presolve of m129, m131 and m180
// is not. With nothing but this switch off no answer without presolve is a wrong OPTIMAL: right or NUMERIC. With presolve
// one can be: presolve takes the column out before any LP sees it.
TEST(col_unit_answers) {
  struct {
    const char* file;
    double best;
    bool fails[2];   // without, with presolve, the switch off, MILP_LP_COL_SCALE=0 and MILP_CUT_FRAC_SAFE=0
    bool scaled[2];  // the same at 2 and 1
  } const cases[] = {
      {"t0762_m131", -10.75, {true, true}, {false, true}},   {"t0762_m129", -25.0, {true, true}, {false, true}},
      {"t0762_m180", -22.25, {true, true}, {false, true}},   {"t0762_m81", -20.0, {false, false}, {false, false}},
      {"t0762_tiny70", -35.5, {true, true}, {false, false}}, {"t0762_tiny674", -7.5, {false, true}, {false, false}},
  };
  for (const auto& c : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file + ".mps");
    for (const bool presolve : {false, true}) {
      bool claims = false;  // the last answer was OPTIMAL
      auto right = [&](const char* value) {
        milp_test::ScopedEnv env("MILP_COL_UNIT", value);
        const ColumnUnitCounts n0 = column_unit_counts();
        const SolveResult r = solve(m, quiet(presolve));
        const ColumnUnitCounts n1 = column_unit_counts();
        const bool on = value && value[0] == '1';
        CHECK(n1.columns - n0.columns == (on ? 1 : 0));
        CHECK(n1.again == n0.again);
        if (r.has_solution) CHECK(m.violation(r.x).max() <= 1e-6);
        claims = r.status == Status::Optimal;
        return claims && r.has_solution && std::abs(r.objective - c.best) <= 1e-6 && std::abs(r.bound - c.best) <= 1e-6;
      };
      const bool on = right("1");
      const bool unscaled = right("0");
      const bool wrong = !unscaled && claims;
      CHECK(!wrong || presolve);
      if (wrong) std::printf("  %s%s is wrong with the switch off\n", c.file, presolve ? "" : " without presolve");
      CHECK(on);
      if (!on) std::printf("  %s%s is not right with MILP_COL_UNIT=1\n", c.file, presolve ? "" : " without presolve");
#if defined(__aarch64__)
      // Documents the cases: a cure elsewhere may make one of them right, and then its entry goes.
      for (const int scale : {0, 2}) {
        const OldLp old;
        const milp_test::ColScale col_scale(scale);
        set_cut_frac_safe(scale != 0);
        const bool off = right("0"), fails = scale ? c.scaled[presolve] : c.fails[presolve];
        CHECK(off == !fails);
        if (off == fails) {
          std::printf("  %s%s is %s with the switch off, MILP_LP_COL_SCALE=%d\n", c.file, presolve ? "" : " without presolve",
                      off ? "right" : "wrong", scale);
        }
      }
      set_cut_frac_safe(-1);
#endif
    }
  }
}

// One column: the entry comes to [1, 2), cost and bounds go with it, the rest stays, and undo() gives the same bits back.
TEST(col_unit_one_column) {
  Case s = scale(one_column(-0x1p51, 22.5 / kE, 1.5 * kE));
  REQUIRE(s.units.cols.size() == 1);
  CHECK(s.units.cols[0].j == 0 && s.units.cols[0].s == 1.0 / kE);
  CHECK(s.after.A.value[s.after.A.begin(0)] == 1.5);
  CHECK(s.after.cost[0] == -3.0 && s.after.cost[1] == s.before.cost[1]);
  CHECK(s.after.col_lb[0] == -2.0 && s.after.col_ub[0] == 22.5);
  CHECK(s.after.col_lb[1] == 0.0 && s.after.col_ub[1] == 10.0);
  CHECK(same(s.after.row_lb, s.before.row_lb) && same(s.after.row_ub, s.before.row_ub));
  std::vector<double> x = {3.0 / kE, 7.0};
  s.units.to_scaled(x, s.after);
  CHECK(x[0] == 3.0 && x[1] == 7.0);
  s.units.to_model(x);
  CHECK(x[0] == 3.0 / kE && x[1] == 7.0);
  // Beyond a bound by no more than the tolerance: to the bound, exactly. Farther: as it is, for the caller's check.
  x = {22.5 + 9e-7, 7.0};
  s.units.to_model(x);
  CHECK(x[0] == 22.5 / kE);
  x = {-2.0 - 9e-7, 7.0};
  s.units.to_model(x);
  CHECK(x[0] == -0x1p51);
  x = {22.5 + 2e-6, 7.0};
  s.units.to_model(x);
  CHECK(x[0] == (22.5 + 2e-6) / kE);
  x = {std::numeric_limits<double>::quiet_NaN(), 7.0};  // "not given" in a start
  s.units.to_scaled(x, s.after);
  CHECK(std::isnan(x[0]) && x[1] == 7.0);
  std::vector<double> d = {-3.0, 2.0};
  s.units.costs_to_model(d);
  CHECK(d[0] == -3.0 * kE && d[1] == 2.0);
  s.units.undo(s.after);
  CHECK(same(s.after.A.value, s.before.A.value) && same(s.after.cost, s.before.cost));
  CHECK(same(s.after.col_lb, s.before.col_lb) && same(s.after.col_ub, s.before.col_ub));
}

// Each of the rule's conditions on its own leaves the column as it is.
TEST(col_unit_conditions) {
  auto scaled = [](const Model& m) { return scale(m).units.active(); };
  const double hi = 22.5 / kE;
  CHECK(scaled(tiny()));
  CHECK(scaled(one_column(0.0, kInf)));
  CHECK(scaled(one_column(-kInf, kInf)));
  CHECK(!scaled(one_column(0.0, 0.5 / kE)));  // a box of half a unit
  CHECK(scaled(one_column(0.0, 1.0 / kE)));
  // Below 2^-20 of the row's largest entry (4), and not at it.
  CHECK(!scaled(one_column(0.0, hi, 0x1p-18)));
  CHECK(scaled(one_column(0.0, hi, std::nextafter(0x1p-18, 0.0))));
  // A model that is small throughout: the column is not tiny in it.
  CHECK(!scaled(one_column(0.0, hi, kE, -3.0 * kE, -4.0 * kE)));
  // An entry of 1 or more is in ordinary units, however large the row's others are.
  CHECK(!scaled(one_column(0.0, 1e6, 1.0, -3.0, -0x1p22)));
  // Numbers that would not stay exact: an entry, a bound and a cost at the ends of the double range.
  CHECK(!scaled(one_column(0.0, kInf, 0x1p-1060)));
  CHECK(scaled(one_column(0x1p-960, hi)));
  CHECK(!scaled(one_column(0x1p-1000, hi)));
  CHECK(scaled(one_column(0.0, hi, kE, 0x1p900)));
  CHECK(!scaled(one_column(0.0, hi, kE, 0x1p1000)));
  // A column without entries, and one that is tiny in one of two rows only.
  ModelBuilder b;
  b.add_col("e", -kE, 0.0, hi);
  const Index x = b.add_col("x", -kE, 0.0, hi), y = b.add_col("y", 1.0, 0.0, 9.0);
  const Index r0 = b.add_row("r0", -kInf, 5.0), r1 = b.add_row("r1", -kInf, 5.0);
  b.add_coef(r0, x, kE), b.add_coef(r0, y, -1.0);
  b.add_coef(r1, x, 2.0 * kE), b.add_coef(r1, y, -0x1p-40);
  CHECK(!scaled(b.build()));
  // An integer column.
  Model m = tiny();
  m.col_type[0] = VarType::Integer;
  CHECK(!scaled(m));
  // The caller's list, and a column beyond its end (a reformulation's own).
  CHECK(!scale(tiny(), {1, 0}).units.active());
  CHECK(scale(tiny(), {0, 0}).units.active());
  Model turned = tiny();
  CHECK(!scale(turned, std::vector<char>(1, 1)).units.active());
  // Quadratic problems, whole.
  m = tiny();
  m.add_q(1, 1, 2.0);
  Case s;
  REQUIRE(MipProblem::from_model(m, &s.after));
  if (s.after.quadratic()) CHECK(!scale_tiny_columns(s.after, {}, Logger(0)).active());
}

// Random problems: the scaled one has the same row activities to the bit, every scaled column's largest entry is in
// [1, 2), every other number is the old one, and undo() restores the bits.
TEST(col_unit_random) {
  std::mt19937_64 rng(762);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  int scaled = 0, left = 0;
  for (int rep = 0; rep < 300; ++rep) {
    const int rows = 1 + static_cast<int>(rng() % 5), cols = 2 + static_cast<int>(rng() % 6);
    ModelBuilder b;
    std::vector<double> x, unit;
    for (int j = 0; j < cols; ++j) {
      const bool small = rng() % 3 == 0;
      unit.push_back(small ? std::ldexp(1.0, -static_cast<int>(22 + rng() % 40)) : 1.0);
      const double lo = -10.0 * std::abs(u(rng)) / unit.back(), hi = 10.0 * std::abs(u(rng)) / unit.back();
      b.add_col("x" + std::to_string(j), u(rng) * unit.back(), lo, rng() % 8 ? hi : kInf,
                !small && rng() % 2 ? VarType::Integer : VarType::Continuous);
      x.push_back(lo + (hi - lo) * 0.5 * (1.0 + u(rng)));
    }
    for (int i = 0; i < rows; ++i) {
      const Index r = b.add_row("r" + std::to_string(i), -5.0, 5.0);
      for (int j = 0; j < cols; ++j) {
        if (rng() % 3) b.add_coef(r, static_cast<Index>(j), 4.0 * u(rng) * unit[static_cast<size_t>(j)]);
      }
    }
    Case s = scale(b.build());
    left += !s.units.active();
    scaled += s.units.active();
    std::vector<double> y = x;
    s.units.to_scaled(y, s.after);
    size_t k = 0;
    for (Index j = 0; j < s.after.num_cols(); ++j) {
      const bool mine = k < s.units.cols.size() && s.units.cols[k].j == j;
      const double f = mine ? s.units.cols[k++].s : 1.0;
      double largest = 0.0;
      for (Index q = s.after.A.begin(j); q < s.after.A.end(j); ++q) {
        largest = std::max(largest, std::abs(s.after.A.value[q]));
        CHECK(s.after.A.value[q] == s.before.A.value[q] * f);
        CHECK(s.after.A.value[q] * y[static_cast<size_t>(j)] == s.before.A.value[q] * x[static_cast<size_t>(j)]);
      }
      if (mine) CHECK(largest >= 1.0 && largest < 2.0);
      CHECK(s.after.cost[j] == s.before.cost[j] * f);
      CHECK(s.after.col_lb[j] == s.before.col_lb[j] / f && s.after.col_ub[j] == s.before.col_ub[j] / f);
    }
    CHECK(k == s.units.cols.size());
    CHECK(s.after.objective(y) == s.before.objective(x));
    s.units.to_model(y);
    CHECK(same(y, x));
    s.units.undo(s.after);
    CHECK(same(s.after.A.value, s.before.A.value) && same(s.after.cost, s.before.cost));
    CHECK(same(s.after.col_lb, s.before.col_lb) && same(s.after.col_ub, s.before.col_ub));
  }
  CHECK(scaled >= 100);
  CHECK(left >= 30);
}

// Both senses, with and without presolve, from a start and without one: the optimum, in the user's units, also in the
// points handed to the incumbent callback.
TEST(col_unit_solve) {
  milp_test::ScopedEnv env("MILP_COL_UNIT", "1");
  for (const bool maximize : {false, true}) {
    for (const bool presolve : {false, true}) {
      for (const bool start : {false, true}) {
        Model m = tiny();
        if (maximize) {
          m.sense = ObjSense::Maximize;
          for (double& c : m.obj) c = -c;
        }
        SolverParams prm = quiet(presolve);
        int calls = 0;
        double worst = 0.0, largest = 0.0;
        prm.on_incumbent = [&](const std::vector<double>& x, double objective, double) {
          ++calls;
          worst = std::max(worst, x.size() == 2 ? m.violation(x).max() : kInf);
          worst = std::max(worst, std::abs(m.objective_value(x) - objective));
          largest = std::max(largest, x.empty() ? 0.0 : x[0]);
          return false;
        };
        const ColumnUnitCounts n0 = column_unit_counts();
        // The start: 20 units need y = 5.
        const SolveResult r = solve(m, prm, start ? std::vector<double>{20.0 / kE, 5.0} : std::vector<double>{});
        CHECK(column_unit_counts().columns - n0.columns == 1);
        CHECK(r.status == Status::Optimal);
        REQUIRE(r.has_solution && r.x.size() == 2);
        CHECK_NEAR(r.objective, maximize ? -kBest : kBest, 1e-6);
        CHECK_NEAR(r.bound, maximize ? -kBest : kBest, 1e-6);
        CHECK_NEAR(r.x[0] * kE, 22.5, 1e-6);
        CHECK_NEAR(r.x[1], 6.0, 1e-9);
        CHECK(m.violation(r.x).max() <= 1e-6);
        CHECK(calls >= 1);
        CHECK(worst <= 1e-6);
        CHECK(largest * kE >= 1.0);  // the model's column, not the scaled one
      }
    }
  }
}

// A start is used: with no nodes to search, its value is the answer's at least.
TEST(col_unit_start) {
  milp_test::ScopedEnv env("MILP_COL_UNIT", "1");
  const Model m = tiny();
  SolverParams prm = quiet(false);
  prm.node_limit = 0;
  const SolveResult r = solve(m, prm, {21.0 / kE, 5.0});
  REQUIRE(r.has_solution);
  CHECK(r.objective <= -53.0 + 1e-6);
  CHECK(m.violation(r.x).max() <= 1e-6);
}

// The duals of an LP with a scaled column are the model's: every reduced cost is c - A'y in the user's units.
TEST(col_unit_duals) {
  milp_test::ScopedEnv env("MILP_COL_UNIT", "1");
  for (const bool maximize : {false, true}) {
    for (const bool presolve : {false, true}) {
      Model m = tiny();
      m.col_type[1] = VarType::Continuous;
      m.col_ub[1] = 2.0;  // the row limits x to 9 units
      if (maximize) {
        m.sense = ObjSense::Maximize;
        for (double& c : m.obj) c = -c;
      }
      SolverParams prm = quiet(presolve);
      prm.duals = 1;
      const ColumnUnitCounts n0 = column_unit_counts();
      const SolveResult r = solve(m, prm);
      CHECK(column_unit_counts().columns - n0.columns >= 1);
      CHECK(r.status == Status::Optimal);
      const double sign = maximize ? -1.0 : 1.0;
      CHECK_NEAR(r.objective, sign * (-27.0 + 4.0), 1e-6);
      REQUIRE(r.row_dual.size() == 1 && r.reduced_cost.size() == 2);
      CHECK_NEAR(r.row_dual[0], sign * -3.0, 1e-9);
      CHECK_NEAR(r.reduced_cost[0] / kE, 0.0, 1e-9);
      CHECK_NEAR(r.reduced_cost[1], sign * (2.0 - 12.0), 1e-9);
    }
  }
}

// Columns that a reformulation writes into rows of its own are left alone: those of a semi-continuous type, an SOS set,
// an indicator constraint and a product. The answers are the same with the switch on and off.
TEST(col_unit_left_alone) {
  auto cols_scaled = [](const Model& m) {
    milp_test::ScopedEnv env("MILP_COL_UNIT", "1");
    const ColumnUnitCounts n0 = column_unit_counts();
    const SolveResult r = solve(m, quiet(true));
    CHECK(r.status == Status::Optimal);
    if (r.has_solution) CHECK(m.violation(r.x).max() <= 1e-6);
    return column_unit_counts().columns - n0.columns;
  };
  // Another column with the tiny unit, which none of these touches: it is scaled (the control).
  auto with_free = [] {
    Model m = tiny();
    ModelBuilder b;
    b.model() = Model{};
    const Index x = b.add_col("x", m.obj[0], m.col_lb[0], m.col_ub[0]);
    const Index y = b.add_col("y", m.obj[1], 0.0, 10.0, VarType::Integer);
    const Index z = b.add_col("z", -kE, 0.0, 8.0 / kE);
    const Index b0 = b.add_col("b", 0.5, 0.0, 1.0, VarType::Binary);
    const Index r = b.add_row("r", -kInf, 1.0), t = b.add_row("t", -kInf, 4.0);
    b.add_coef(r, x, kE), b.add_coef(r, y, -4.0);
    b.add_coef(t, z, kE), b.add_coef(t, y, -1.0), b.add_coef(t, b0, -1.0);
    return b.build();
  };
  CHECK(cols_scaled(with_free()) == 2);
  {
    Model m = with_free();
    m.col_type[0] = VarType::SemiContinuous;
    m.col_lb[0] = 2.0 / kE;
    CHECK(cols_scaled(m) == 1);
  }
  {
    Model m = with_free();
    m.sos.push_back({"s", 1, {0, 3}, {1.0, 2.0}});
    CHECK(cols_scaled(m) == 1);
  }
  {
    Model m = with_free();
    m.indicators.push_back({"i", 3, 1, {0, 1}, {kE, -3.0}, -kInf, 2.0});
    CHECK(cols_scaled(m) == 1);
  }
}

// With MILP_FIXED_SIDE_EXACT (T-0683), whose fold of the fixed columns comes before the scaling and is undone after it. Its
// family: 12 pairs (10 + 2^-30) u - 10737427841 v with u = 2^30 + 960 and v = 1 fixed are 1.07e-5 exactly, 0 in doubles.
TEST(col_unit_with_folded_columns) {
  const milp_test::ScopedEnv unit("MILP_COL_UNIT", "1");
  const double part = 12.0 * 960.0 * 0x1p-30;
  auto add_pairs = [](ModelBuilder& b, Index r, double sign) {
    for (int k = 0; k < 12; ++k) {
      b.add_coef(r, b.add_col("u" + std::to_string(k), 0.0, 1073742784.0, 1073742784.0), sign * (10.0 + 0x1p-30));
      b.add_coef(r, b.add_col("v" + std::to_string(k), 0.0, 1.0, 1.0), sign * -10737427841.0);
    }
  };
  {
    // tiny(), and x in the pairs' row with z: part + x - z <= 22.5 units. z = 1 costs 1, the part taken off x 3 of it.
    ModelBuilder b;
    const Index x = b.add_col("x", -3.0 * kE, 0.0, 22.5 / kE);
    const Index y = b.add_col("y", 2.0, 0.0, 10.0, VarType::Integer);
    const Index z = b.add_col("z", 1.0, 0.0, 1.0, VarType::Binary);
    const Index r = b.add_row("r", -kInf, 1.0), f = b.add_row("f", -kInf, 22.5);
    b.add_coef(r, x, kE), b.add_coef(r, y, -4.0);
    b.add_coef(f, x, kE), b.add_coef(f, z, -1.0);
    add_pairs(b, f, 1.0);
    const Model m = b.build();
    for (const bool presolve : {false, true}) {
      for (const bool fold : {false, true}) {
        const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", fold ? "1" : "0");
        const ColumnUnitCounts n0 = column_unit_counts();
        const FixedSideCounts c0 = fixed_side_counts();
        const SolveResult s = solve(m, quiet(presolve));
        CHECK(column_unit_counts().columns - n0.columns == 1 && column_unit_counts().again == n0.again);
        CHECK((fixed_side_counts().folded > c0.folded) == fold);
        CHECK(s.status == Status::Optimal);
        REQUIRE(s.has_solution);
        CHECK_NEAR(s.objective, fold ? kBest + 3.0 * part : kBest, 4e-6);  // without the fold: the control
        CHECK_NEAR(s.x[1], 6.0, 1e-9);
      }
    }
  }
  {
    // Duals: the LP of col_unit_duals, and min 3 w with w >= the fixed part.
    const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", "1");
    ModelBuilder b;
    const Index x = b.add_col("x", -3.0 * kE, 0.0, 22.5 / kE), y = b.add_col("y", 2.0, 0.0, 2.0);
    const Index w = b.add_col("w", 3.0, 0.0, 10.0);
    const Index r = b.add_row("r", -kInf, 1.0), f = b.add_row("f", 0.0, kInf);
    b.add_coef(r, x, kE), b.add_coef(r, y, -4.0);
    b.add_coef(f, w, 1.0);
    add_pairs(b, f, -1.0);
    const Model m = b.build();
    for (const bool presolve : {false, true}) {
      SolverParams prm = quiet(presolve);
      prm.duals = 1;
      const SolveResult s = solve(m, prm);
      REQUIRE(s.status == Status::Optimal && s.has_solution);
      CHECK_NEAR(s.objective, -23.0 + 3.0 * part, 4e-6);
      if (!CHECK(s.has_duals && s.row_dual.size() == 2 && s.reduced_cost.size() == 27)) continue;
      CHECK_NEAR(s.row_dual[0], -3.0, 1e-9);
      CHECK_NEAR(s.row_dual[1], 3.0, 1e-9);
      for (Index j = 0; j < m.num_cols(); ++j) {  // c - A'y in the user's units, the folded entries included
        double d = m.obj[static_cast<size_t>(j)], size = std::abs(d);
        for (Index q = m.A.begin(j); q < m.A.end(j); ++q) {
          const double t = m.A.value[q] * s.row_dual[static_cast<size_t>(m.A.index[q])];
          d -= t, size = std::max(size, std::abs(t));
        }
        CHECK_NEAR(s.reduced_cost[static_cast<size_t>(j)], d, 1e-9 * size);
      }
    }
  }
}

// MILP_COL_UNIT=2 (T-0768): also rows that hold only tiny columns, and the columns of logical constraints.

namespace {

// m with the columns of `which` in units of e: x_j = x'_j / e with entries, cost and bounds to match. The same model.
Model in_units(const Model& m, const std::vector<Index>& which, double e) {
  Model t = m;
  for (const Index j : which) {
    for (Index q = t.A.begin(j); q < t.A.end(j); ++q) t.A.value[q] *= e;
    t.obj[j] *= e;
    t.col_lb[j] /= e;
    t.col_ub[j] /= e;
    for (IndicatorConstraint& c : t.indicators) {
      for (size_t k = 0; k < c.cols.size(); ++k) {
        if (c.cols[k] == j) c.coefs[k] *= e;
      }
    }
    for (size_t k = 0; k < t.q_val.size(); ++k) t.q_val[k] *= (t.q_row[k] == j ? e : 1.0) * (t.q_col[k] == j ? e : 1.0);
    for (size_t k = 0; k < t.qr_val.size(); ++k) t.qr_val[k] *= (t.qr_i[k] == j ? e : 1.0) * (t.qr_j[k] == j ? e : 1.0);
  }
  return t;
}

// Two jobs on a machine, as in indsched: starts s1 >= 1 and s2 >= 0 without an upper bound, the end C >= s1 + 3 and
// C >= s2 + 5; b = value: s1 >= s2 + 5, else s2 >= s1 + 3. min C + b / 2. s2 first ends at 8, s1 first at 9.
Model two_jobs(int value) {
  ModelBuilder b;
  const Index s1 = b.add_col("s1", 0.0, 1.0, kInf), s2 = b.add_col("s2", 0.0, 0.0, kInf);
  const Index c = b.add_col("C", 1.0, 0.0, kInf);
  const Index z = b.add_col("b", value ? 0.5 : -0.5, 0.0, 1.0, VarType::Binary);
  const Index e1 = b.add_row("e1", 3.0, kInf), e2 = b.add_row("e2", 5.0, kInf);
  b.add_coef(e1, c, 1.0), b.add_coef(e1, s1, -1.0);
  b.add_coef(e2, c, 1.0), b.add_coef(e2, s2, -1.0);
  Model m = b.build();
  m.obj_offset = value ? 0.0 : 0.5;
  m.indicators.push_back({"i1", z, value, {s1, s2}, {1.0, -1.0}, 5.0, kInf});
  m.indicators.push_back({"i2", z, 1 - value, {s2, s1}, {1.0, -1.0}, 3.0, kInf});
  return m;
}

// x1, x2, x3 in [0, 22.5] worth 3, 2 and 2.5 each, at most one of them (SOS1) or two neighbours (SOS2) nonzero, and
// x1 + x2 + x3 <= 1 + 4 y with y <= 10 integer at 2 each. SOS1: x1 = 22.5, y = 6: -55.5. SOS2: x1 + x2 = 41, y = 10:
// -(67.5 + 2 * 18.5) + 20 = -84.5 (without the set: x1 and x3, -93.75).
Model three_in_set(int type) {
  ModelBuilder b;
  const Index r = b.add_row("r", -kInf, 1.0);
  const double worth[] = {3.0, 2.0, 2.5};
  for (int j = 0; j < 3; ++j) b.add_coef(r, b.add_col("x" + std::to_string(j), -worth[j], 0.0, 22.5), 1.0);
  b.add_coef(r, b.add_col("y", 2.0, 0.0, 10.0, VarType::Integer), -4.0);
  Model m = b.build();
  m.sos.push_back({"s", type, {0, 1, 2}, {1.0, 2.0, 3.0}});
  return m;
}

// x is 0 or in [3, 22.5] at 1 each with a fixed cost of 2 (z) and d = 2.5 wanted: x + w >= 2.5, w at 4 each. x = 3 costs
// 5, w = 2.5 costs 10, and x = 2.5 (4.5) is in the gap.
Model semi() {
  ModelBuilder b;
  const Index x = b.add_col("x", 1.0, 3.0, 22.5, VarType::SemiContinuous), w = b.add_col("w", 4.0, 0.0, 10.0);
  const Index z = b.add_col("z", 2.0, 0.0, 1.0, VarType::Binary);
  const Index d = b.add_row("d", 2.5, kInf), f = b.add_row("f", -kInf, 0.0);
  b.add_coef(d, x, 1.0), b.add_coef(d, w, 1.0);
  b.add_coef(f, x, 1.0), b.add_coef(f, z, -22.5);
  return b.build();
}

// Starts s1 + 3 <= s2, s2 + 4 <= s3 and s3 <= 1 + 4 y, y integer at 2 each, s3 also costs 1: s3 = 7, y = 2, 11.
Model chain() {
  ModelBuilder b;
  const Index s1 = b.add_col("s1", 0.0, 0.0, kInf), s2 = b.add_col("s2", 0.0, 0.0, kInf);
  const Index s3 = b.add_col("s3", 1.0, 0.0, kInf), y = b.add_col("y", 2.0, 0.0, 10.0, VarType::Integer);
  const Index p1 = b.add_row("p1", 3.0, kInf), p2 = b.add_row("p2", 4.0, kInf), r = b.add_row("r", -kInf, 1.0);
  b.add_coef(p1, s2, 1.0), b.add_coef(p1, s1, -1.0);
  b.add_coef(p2, s3, 1.0), b.add_coef(p2, s2, -1.0);
  b.add_coef(r, s3, 1.0), b.add_coef(r, y, -4.0);
  return b.build();
}

// The columns of m's problem that the rule scales, as a string of their indices.
std::string scaled_columns(const Model& m, int mode = 2) {
  Case s;
  REQUIRE(MipProblem::from_model(m, &s.after));
  std::string out;
  for (const ColumnUnits::Col& c : scale_tiny_columns(s.after, {}, Logger(0), mode).cols) out += std::to_string(c.j);
  return out;
}

}  // namespace

// The answers in units of 2^-30 to 2^-50 are those in ordinary units, in every mode. With 0 and 1 no column is scaled, and
// some answers of the first three are not right (the controls, with OldLp).
TEST(col_unit2_answers) {
  struct {
    const char* name;
    Model m;
    std::vector<Index> cols;
    double best;
    bool fails;  // with the switch at 0 or 1, in some unit and mode, MILP_LP_COL_SCALE=0 (at 2 the SOS1 set's is right)
  } const cases[] = {
      {"indicator, value 1", two_jobs(1), {0, 1, 2}, 8.5, true},
      {"indicator, value 0", two_jobs(0), {0, 1, 2}, 8.5, true},
      {"SOS1", three_in_set(1), {0, 1, 2}, kBest, true},
      {"SOS2", three_in_set(2), {0, 1, 2}, -84.5, false},
      {"semi-continuous", semi(), {0}, 5.0, false},
      {"tiny rows", chain(), {0, 1, 2}, 11.0, false},
  };
  for (const auto& c : cases) {
    int wrong = 0;
    for (const double e : {1.0, 0x1p-30, 0x1p-45, 0x1p-50}) {
      const Model m = in_units(c.m, c.cols, e);
      for (const bool presolve : {false, true}) {
        for (const char* value : {"0", "1", "2"}) {
          const bool on = value[0] == '2';
          const milp_test::ScopedEnv env("MILP_COL_UNIT", value);
          const milp_test::ColScale col_scale(on ? milp_test::ColScale::current : 0);
          const OldLp old(!on);
          const ColumnUnitCounts n0 = column_unit_counts();
          const SolveResult r = solve(m, quiet(presolve));
          const ColumnUnitCounts n1 = column_unit_counts();
          const bool right = r.status == Status::Optimal && r.has_solution &&
                                                   std::abs(r.objective - c.best) <= 1e-6 && std::abs(r.bound - c.best) <= 1e-6;
          CHECK(n1.again == n0.again);
          CHECK(n1.columns - n0.columns == (on && e < 1.0 ? static_cast<long long>(c.cols.size()) : 0));
          if (!on) {
            wrong += !right;
            if (e == 1.0) CHECK(right);
            continue;
          }
          CHECK(right);
          if (r.has_solution) CHECK(m.violation(r.x).max() <= 1e-6);
          if (!right) {
            std::printf("  %s in units of %g%s: %s %.10g, not %g\n", c.name, e, presolve ? "" : " without presolve",
                        to_string(r.status), r.has_solution ? r.objective : 0.0, c.best);
          }
        }
      }
    }
#if defined(__aarch64__)
    CHECK((wrong > 0) == c.fails);  // documents the case, as in col_unit_answers
#endif
    if ((wrong > 0) != c.fails) std::printf("  %s: %d answers not right with the switch at 0 and 1\n", c.name, wrong);
  }
}

// Rows that hold only tiny columns have no say; a column of another kind with an entry of that size brings it back.
TEST(col_unit2_tiny_rows) {
  const std::vector<Index> all = {0, 1, 2};
  const Model m = in_units(chain(), all, kE);
  CHECK(scaled_columns(m) == "012");
  CHECK(scaled_columns(m, 1).empty());
  // The relative rule's own columns are scaled as before.
  CHECK(scaled_columns(tiny()) == "0" && scaled_columns(tiny(), 1) == "0");
  // A row is tiny below 2^-20: at it, the columns keep each other.
  CHECK(scaled_columns(in_units(chain(), all, 0x1p-20)).empty());
  CHECK(scaled_columns(in_units(chain(), all, 0x1p-23)) == "012");
  {
    Model t = m;  // s1 an integer: s2 is as large as it, s3 as large as s2
    t.col_type[0] = VarType::Integer;
    CHECK(scaled_columns(t).empty());
  }
  for (const double a : {1.0, kE}) {
    // Another row for s1: with 1 it is an ordinary column, with kE it is not.
    ModelBuilder b;
    for (Index j = 0; j < 4; ++j) b.add_col(m.col_names[j], m.obj[j], m.col_lb[j], m.col_ub[j], m.col_type[j]);
    for (Index i = 0; i < 3; ++i) b.add_row(m.row_names[i], m.row_lb[i], m.row_ub[i]);
    for (Index j = 0; j < 4; ++j) {
      for (Index q = m.A.begin(j); q < m.A.end(j); ++q) b.add_coef(m.A.index[q], j, m.A.value[q]);
    }
    const Index r = b.add_row("more", -kInf, 5.0);
    b.add_coef(r, 0, a), b.add_coef(r, 3, 1.0);
    CHECK(scaled_columns(b.build()) == (a == 1.0 ? "" : "012"));
  }
  for (const double side : {1.0, -8.0, 0.5, -0.5, 0.0}) {
    // Only tiny rows: a side of 1 or more takes large values; without one, nothing says that the unit is not the model's
    // own.
    ModelBuilder b;
    const Index x = b.add_col("x", kE, -kInf, kInf), y = b.add_col("y", kE, 0.0, kInf);
    const Index z = b.add_col("z", 1.0, 0.0, 9.0), w = b.add_col("w", 1.0, 0.0, 9.0);
    const Index r = b.add_row("r", side > 0.0 ? side : -kInf, side > 0.0 ? kInf : side), t = b.add_row("t", 1.0, kInf);
    b.add_coef(r, x, kE), b.add_coef(r, y, kE);
    b.add_coef(t, z, 1.0), b.add_coef(t, w, 1.0);
    CHECK(scaled_columns(b.build()) == (std::abs(side) >= 1.0 ? "01" : ""));
  }
  for (const double side : {3.0, 0.5}) {
    Model t = m;  // s2's box is narrow in the new unit: it stays, and s1 and s3 do not wait for it
    t.col_lb[1] = 0.0, t.col_ub[1] = 0.25 / kE;
    t.row_lb[0] = side;  // s1 meets s2 only: the side of that row alone says that it is tiny
    CHECK(scaled_columns(t) == (side >= 1.0 ? "02" : "2"));
  }
}

// Linear models with every column in units of 2^-30 to 2^-50: only the rows' sides say that the columns are tiny.
TEST(col_unit2_all_tiny) {
  std::mt19937_64 rng(7681);
  auto pick = [&](int k) { return static_cast<int>(rng() % static_cast<unsigned long long>(k)); };
  int scaled = 0, optimal = 0, bad = 0, lost = 0;
  for (int rep = 0; rep < 200; ++rep) {
    ModelBuilder b;
    const int n = 6 + pick(15), rows = 4 + pick(9);
    std::vector<Index> all;
    for (int j = 0; j < n; ++j) all.push_back(b.add_col("x" + std::to_string(j), pick(19) - 12.0, 0.0, 5.0 + pick(20)));
    for (int i = 0; i < rows; ++i) {
      const Index r = b.add_row("r" + std::to_string(i), -kInf, 10.0 + pick(60));
      for (const Index j : all) {
        if (pick(2)) b.add_coef(r, j, pick(12) - 2.0);
      }
    }
    const Model m = b.build(), t = in_units(m, all, std::ldexp(1.0, -(30 + pick(21))));
    const bool presolve = pick(2) != 0;
    const SolveResult ref = solve(m, quiet(presolve));
    auto agrees = [&](const char* value) {
      const milp_test::ScopedEnv env("MILP_COL_UNIT", value);
      const SolveResult r = solve(t, quiet(presolve));
      return r.status == ref.status && r.has_solution == ref.has_solution &&
             (!r.has_solution || (std::abs(r.objective - ref.objective) <= 1e-6 * (1.0 + std::abs(ref.objective)) &&
                                  t.violation(r.x).max() <= 1e-6));
    };
    const ColumnUnitCounts n0 = column_unit_counts();
    const bool ok = agrees("2");
    scaled += column_unit_counts().columns > n0.columns;
    optimal += ref.status == Status::Optimal;
    bad += !ok;
    const OldLp old;  // the control
    lost += !agrees("1");
    CHECK(ok);
    if (!ok) std::printf("  model %d differs with MILP_COL_UNIT=2\n", rep);
  }
  CHECK(scaled == 200 && optimal == 200);
#if defined(__aarch64__)
  CHECK(lost >= 20);  // the control
#endif
  std::printf("  200 models: %d scaled, %d optimal, %d differ at 2, %d at 1\n", scaled, optimal, bad, lost);
}

// A model with logical constraints is scaled itself: the entries in its rows and its indicator constraints, cost and bounds;
// the sets' weights, sides and other columns stay.
TEST(col_unit2_model) {
  const Logger none(0);
  Model m = in_units(two_jobs(1), {0, 1, 2}, kE), out;
  m.sos.push_back({"s", 1, {0, 3}, {1.0 * kE, 2.0}});
  const ColumnUnits units = scale_tiny_columns(m, &out, none);
  REQUIRE(units.cols.size() == 3);
  const Model ordinary = two_jobs(1);
  CHECK(same(out.A.value, ordinary.A.value) && same(out.obj, ordinary.obj));
  CHECK(same(out.col_lb, ordinary.col_lb) && same(out.col_ub, ordinary.col_ub));
  CHECK(same(out.row_lb, m.row_lb) && same(out.row_ub, m.row_ub));
  REQUIRE(out.indicators.size() == 2 && out.sos.size() == 1);
  for (const size_t i : {size_t{0}, size_t{1}}) {
    CHECK(same(out.indicators[i].coefs, ordinary.indicators[i].coefs));
    CHECK(out.indicators[i].lb == m.indicators[i].lb && out.indicators[i].ub == m.indicators[i].ub);
  }
  CHECK(same(out.sos[0].weights, m.sos[0].weights));
  std::vector<double> x = {6.0 / kE, 1.0 / kE, 9.0 / kE, 1.0};
  units.to_scaled(x);
  CHECK(x[0] == 6.0 && x[1] == 1.0 && x[2] == 9.0 && x[3] == 1.0);
  units.to_model(x);
  CHECK(x[0] == 6.0 / kE && x[1] == 1.0 / kE && x[2] == 9.0 / kE && x[3] == 1.0);

  // An ordinary or integer column in the indicator constraint is no reason to keep the tiny one; a tiny one that is
  // ordinary elsewhere stays.
  m = in_units(two_jobs(1), {0}, kE);
  CHECK(scale_tiny_columns(m, &out, none).cols.size() == 1);
  m = in_units(two_jobs(1), {0, 1, 2}, kE);
  m.col_type[1] = VarType::Integer;  // in e2 with C: C stays, and so does s1, which meets C in e1
  CHECK(!scale_tiny_columns(m, &out, none).active());
  CHECK(!scale_tiny_columns(two_jobs(1), &out, none).active());

  // Semi-continuous: 0 stays 0, whatever the bounds; its width is taken from 0.
  m = in_units(semi(), {0}, kE);
  const ColumnUnits u = scale_tiny_columns(m, &out, none);
  REQUIRE(u.cols.size() == 1 && u.cols[0].semi);
  CHECK(out.col_lb[0] == 3.0 && out.col_ub[0] == 22.5 && out.col_type[0] == VarType::SemiContinuous);
  x = {0.0, 2.5, 0.0};
  u.to_scaled(x);
  CHECK(x[0] == 0.0);
  u.to_model(x);
  CHECK(x[0] == 0.0);
  m.col_lb[0] = 5e-7 / kE;  // a zero within the tolerance of the lower bound is a zero
  const ColumnUnits v = scale_tiny_columns(m, &out, none);
  REQUIRE(v.cols.size() == 1);
  v.to_scaled(x);
  CHECK(x[0] == 0.0);
  v.to_model(x);
  CHECK(x[0] == 0.0);
  m.col_type[0] = VarType::SemiInteger;
  CHECK(!scale_tiny_columns(m, &out, none).active());

  // Quadratic models, whole: an objective and a row.
  m = in_units(two_jobs(1), {0, 1, 2}, kE);
  CHECK(scale_tiny_columns(m, &out, none).active());
  m.add_q(3, 3, 2.0);
  CHECK(!scale_tiny_columns(m, &out, none).active());
}

// Starts and the incumbent callback are in the user's units, in both senses and at 1 and 4 threads.
TEST(col_unit2_start_and_callback) {
  const milp_test::ScopedEnv env("MILP_COL_UNIT", "2");
  const struct {
    Model m;
    std::vector<Index> cols;
    std::vector<double> start;  // in ordinary units
    double best, at_start;
  } cases[] = {
      {two_jobs(1), {0, 1, 2}, {1.0, 4.0, 9.0, 0.0}, 8.5, 9.0},
      {three_in_set(1), {0, 1, 2}, {0.0, 0.0, 21.0, 5.0}, kBest, -42.5},
      {semi(), {0}, {0.0, 2.5, 0.0}, 5.0, 10.0},
      {chain(), {0, 1, 2}, {0.0, 3.0, 9.0, 2.0}, 11.0, 13.0},
  };
  for (const auto& c : cases) {
    for (const bool maximize : {false, true}) {
      Model m = in_units(c.m, c.cols, kE);
      const double sign = maximize ? -1.0 : 1.0;
      if (maximize) {
        m.sense = ObjSense::Maximize;
        for (double& v : m.obj) v = -v;
        m.obj_offset = -m.obj_offset;
      }
      std::vector<double> start = c.start;
      for (const Index j : c.cols) start[j] /= kE;
      REQUIRE(m.violation(start).max() <= 1e-9);
      for (const int threads : {1, 4}) {
        SolverParams prm = quiet(true);
        prm.threads = threads;
        int calls = 0;
        double worst = 0.0;
        prm.on_incumbent = [&](const std::vector<double>& x, double objective, double) {
          ++calls;
          worst = std::max(worst, static_cast<Index>(x.size()) == m.num_cols() ? m.violation(x).max() : kInf);
          worst = std::max(worst, std::abs(m.objective_value(x) - objective));
          return false;
        };
        const SolveResult r = solve(m, prm, start);
        CHECK(r.status == Status::Optimal);
        CHECK(r.has_solution && std::abs(r.objective - sign * c.best) <= 1e-6);
        CHECK(std::abs(r.bound - sign * c.best) <= 1e-6);
        CHECK(calls >= 1 && worst <= 1e-6);
      }
      SolverParams prm = quiet(false);
      prm.node_limit = 0;
      const SolveResult r = solve(m, prm, start);
      CHECK(r.has_solution && sign * r.objective <= c.at_start + 1e-6);
      if (r.has_solution) CHECK(m.violation(r.x).max() <= 1e-6);
    }
  }
}

// Random models with every kind of logical constraint and rows among the tiny columns: at 2 the answer in tiny units is the
// one in ordinary units. Two of them need the repair of the point (exact_zeros_point in solver.cpp): without presolve the
// search ends with an SOS member at 1e-6 of the scaled column.
TEST(col_unit2_random) {
  std::mt19937_64 rng(768);
  auto pick = [&](int k) { return static_cast<int>(rng() % static_cast<unsigned long long>(k)); };
  int scaled = 0, optimal = 0, bad = 0, lost = 0;
  for (int rep = 0; rep < 250; ++rep) {
    ModelBuilder b;
    const int n = 3 + pick(4), k = 2 + pick(2);
    for (int j = 0; j < n; ++j) {
      const bool is_semi = pick(6) == 0, open = !is_semi && pick(3) == 0;
      b.add_col("x" + std::to_string(j), 0.5 * (pick(13) - 6), is_semi ? 2.0 : 0.0, open ? kInf : 4.0 + pick(20),
                is_semi ? VarType::SemiContinuous : VarType::Continuous);
    }
    for (int j = 0; j < k; ++j) b.add_col("b" + std::to_string(j), 0.5 * (pick(13) - 6), 0.0, 1.0, VarType::Binary);
    const Index cap = b.add_row("cap", -kInf, 20.0 + pick(20));
    for (int j = 0; j < n; ++j) b.add_coef(cap, static_cast<Index>(j), 1.0 + pick(3));
    b.add_coef(cap, static_cast<Index>(n), 5.0);
    for (int i = 0; i < 3; ++i) {
      const Index r = b.add_row("r" + std::to_string(i), -1.0 - pick(8), pick(2) ? kInf : 3.0 + pick(9));
      for (int j = 0; j < n + (i ? k : 0); ++j) {  // the first with continuous columns only
        if (pick(2)) b.add_coef(r, static_cast<Index>(j), 1.0 + pick(4) - 5.0 * pick(2));
      }
    }
    Model m = b.build();
    for (int i = 0; i < 2; ++i) {
      const Index p = static_cast<Index>(pick(n)), q = static_cast<Index>((p + 1 + pick(n - 1)) % n);
      m.indicators.push_back({"i" + std::to_string(i), static_cast<Index>(n + pick(k)), pick(2), {p, q},
                              {1.0, -1.0 - pick(2)}, 1.0 + pick(5), kInf});
    }
    if (pick(2)) m.sos.push_back({"s", 1 + pick(2), {0, 1, 2}, {1.0, 2.0, 3.0}});
    std::vector<Index> all;
    for (int j = 0; j < n; ++j) all.push_back(static_cast<Index>(j));
    const bool presolve = pick(2) != 0;
    const SolveResult ref = solve(m, quiet(presolve));
    const Model t = in_units(m, all, std::ldexp(1.0, -(30 + pick(21))));
    auto agrees = [&](const char* value) {
      const milp_test::ScopedEnv env("MILP_COL_UNIT", value);
      const SolveResult r = solve(t, quiet(presolve));
      if (r.status != ref.status || r.has_solution != ref.has_solution) return false;
      return !r.has_solution || (std::abs(r.objective - ref.objective) <= 1e-6 * (1.0 + std::abs(ref.objective)) &&
                                 t.violation(r.x).max() <= 1e-6);
    };
    const ColumnUnitCounts n0 = column_unit_counts();
    const bool ok = agrees("2");
    scaled += column_unit_counts().columns > n0.columns;
    optimal += ref.status == Status::Optimal;
    bad += !ok;
    lost += !agrees("0");
    CHECK(ok);
    if (!ok) std::printf("  model %d differs with MILP_COL_UNIT=2\n", rep);
  }
  CHECK(scaled >= 240);
  CHECK(optimal >= 100);
#if defined(__aarch64__)
  CHECK(lost >= 20);  // the control
#endif
  std::printf("  250 models: %d scaled, %d optimal, %d differ at 2, %d with the switch off\n", scaled, optimal, bad, lost);
}

// A schedule as in jobshop: 4 to 6 tasks on two machines, starts s and the end C without an upper bound; rows
// C - s_j >= p_j, s_j - s_i >= p_i between the machines, and s_j - s_i + 50 b >= p_i or s_i - s_j - 50 b >= p_j - 50 for
// two tasks on one machine. *all: its continuous columns.
template <class Pick>
Model schedule(Pick& pick, std::vector<Index>* all) {
  ModelBuilder b;
  const int n = 4 + pick(3);
  const Index c = b.add_col("C", 1.0, 0.0, kInf);
  std::vector<Index> s;
  std::vector<int> machine;
  std::vector<double> p;
  *all = {c};
  for (int j = 0; j < n; ++j) {
    s.push_back(b.add_col("s" + std::to_string(j), 0.25 * pick(2), 0.0, kInf));
    all->push_back(s.back()), machine.push_back(pick(2)), p.push_back(1.0 + pick(9));
    const Index e = b.add_row("e" + std::to_string(j), p.back(), kInf);
    b.add_coef(e, c, 1.0), b.add_coef(e, s.back(), -1.0);
  }
  for (int j = 1; j < n; ++j) {
    for (int i = 0; i < j; ++i) {
      const std::string name = std::to_string(i) + "_" + std::to_string(j);
      const Index si = s[static_cast<size_t>(i)], sj = s[static_cast<size_t>(j)];
      const double pi = p[static_cast<size_t>(i)], pj = p[static_cast<size_t>(j)];
      if (machine[static_cast<size_t>(i)] != machine[static_cast<size_t>(j)]) {
        if (pick(3)) continue;
        const Index r = b.add_row("p" + name, pi, kInf);
        b.add_coef(r, sj, 1.0), b.add_coef(r, si, -1.0);
        continue;
      }
      const Index z = b.add_col("b" + name, 0.0, 0.0, 1.0, VarType::Binary);
      const Index r = b.add_row("d" + name, pi, kInf), t = b.add_row("u" + name, pj - 50.0, kInf);
      b.add_coef(r, sj, 1.0), b.add_coef(r, si, -1.0), b.add_coef(r, z, 50.0);
      b.add_coef(t, si, 1.0), b.add_coef(t, sj, -1.0), b.add_coef(t, z, -50.0);
    }
  }
  return b.build();
}

// Schedules with every continuous column in units of 2^-30 to 2^-50, so that the rows without a binary hold only tiny
// columns. Right at 2, not all of them at 1 (the control, with MILP_FARKAS_FREE_TOL at 0, the default until T-0938: with it
// all of them are right at 1 too, where 79 of the first 120 and 7 of the 9 were not).
// The models of the second run need the repair of the point in solve_plain: the search ends with a point that uses the row
// tolerance up (b = 2e-8 is 1e-6 of its row), and a start of -5e-7 put on its bound then misses the row. Solved again
// without the scaling instead, seven of the nine ended INFEASIBLE.
TEST(col_unit2_schedules) {
  const struct {
    unsigned long long seed;
    int count;
    std::vector<int> only;  // empty: all of them
  } runs[] = {{7680, 120, {}}, {1, 948, {35, 464, 507, 779, 795, 820, 852, 884, 947}}};
  for (const auto& run : runs) {
    std::mt19937_64 rng(run.seed);
    auto pick = [&](int k) { return static_cast<int>(rng() % static_cast<unsigned long long>(k)); };
    int models = 0, bad = 0, lost = 0;
    long long again = 0;
    for (int rep = 0; rep < run.count; ++rep) {
      std::vector<Index> all;
      const Model m = schedule(pick, &all);
      const double e = std::ldexp(1.0, -(30 + pick(21)));
      const bool presolve = pick(2) != 0;
      if (!run.only.empty() && std::find(run.only.begin(), run.only.end(), rep) == run.only.end()) continue;
      const Model t = in_units(m, all, e);
      const SolveResult ref = solve(m, quiet(presolve));
      CHECK(ref.status == Status::Optimal);
      auto agrees = [&](const char* value) {
        const milp_test::ScopedEnv env("MILP_COL_UNIT", value);
        const SolveResult r = solve(t, quiet(presolve));
        return r.status == ref.status && r.has_solution && std::abs(r.objective - ref.objective) <= 1e-5 &&
               t.violation(r.x).max() <= 1e-6;
      };
      const ColumnUnitCounts n0 = column_unit_counts();
      const bool ok = agrees("2");
      const ColumnUnitCounts n1 = column_unit_counts();
      CHECK(n1.columns - n0.columns == static_cast<long long>(all.size()));
      again += n1.again - n0.again;
      ++models;
      bad += !ok;
      {
        const FreeTol old(0);
        lost += !agrees("1");
      }
      CHECK(ok);
      if (!ok) std::printf("  schedule %d of seed %llu differs with MILP_COL_UNIT=2\n", rep, run.seed);
    }
    CHECK(again == 0);
#if defined(__aarch64__)
    CHECK(lost >= (run.only.empty() ? 20 : 5));  // the control
#endif
    std::printf("  %d schedules: %d differ at 2, %d at 1 without MILP_FARKAS_FREE_TOL; %lld solved again without the "
                "scaling\n", models, bad, lost, again);
  }
}

// A schedule of 5 jobs with near ties (T-0783; T-0774's 1 #616): the repaired point is 1.3e-4 worse than the optimum that the
// scaled search proved, so it is refused and becomes the start of the solve without the scaling. That one says OPTIMAL with
// the start's objective, 5.49e-4, as its bound; the exact optimum is 480 * 2^-20 (by enumeration, dyadic data). The scaled
// search's bound, 4.20e-4, is kept, and the answer says that its gap is open. In both senses, and through solve_logical as
// well (an indicator constraint that always holds). These are arm64's numbers. On x86 the start is the optimum and the bound
// 3.14e-4: how far below the optimum it is depends on how much of the rows' tolerance the search uses. c^T x is 672 without
// the offset, so 1e-3 below is about 1e-6 relative.
// All that is with MILP_FARKAS_FREE_TOL at 0, the default until T-0938. With it the solve without the scaling finds a
// point of its own, 3.43e-4 within the rows' tolerance, and closes the gap there: the arm as shipped, nothing set, also
// the shipped MILP_COL_UNIT's (3) test that comes to the solve without the scaling.
TEST(col_unit2_kept_bound) {
  const Model schedule = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0783_sched616.mps");
  const double exact = 480.0 * 0x1p-20;
  REQUIRE(schedule.num_cols() == 12 && schedule.col_names[1] == "s0" && schedule.col_names[6] == "b0_1");
  for (const int arm : {0, 1, 2, 3, 4, 5, 6, 7}) {
    const bool logical = arm & 1, maximize = arm & 2, shipped = arm & 4;
    const FreeTol free_tol(shipped ? -1 : 0);
    const milp_test::ScopedEnv env("MILP_COL_UNIT", shipped ? nullptr : "2");
    Model m = schedule;
    const double sign = maximize ? -1.0 : 1.0;
    if (maximize) {
      m.sense = ObjSense::Maximize;
      for (double& v : m.obj) v = -v;
      m.obj_offset = -m.obj_offset;
    }
    if (logical) m.indicators.push_back({"i", 6, 1, {1}, {kE}, 0.0, kInf});
    const ColumnUnitCounts n0 = column_unit_counts();
    const SolveResult r = solve(m, quiet(false));
    const long long again = column_unit_counts().again - n0.again;
    CHECK(again == 1);  // else the case no longer comes to the solve that it is here for
    CHECK(r.status == Status::Optimal && r.has_solution);
    if (r.has_solution) CHECK(m.violation(r.x).max() <= 1e-6);
    CHECK(sign * r.bound <= exact + 1e-12);
    CHECK(sign * r.bound >= exact - 1e-3);
    CHECK(sign * r.objective >= sign * r.bound - 1e-12);
    if (!shipped) CHECK(r.gap_open);
    std::printf("  %s, %s, %s: %s %.6g, bound %.6g, gap %s, %lld solved again\n",
                shipped ? "as shipped" : "MILP_FARKAS_FREE_TOL=0", logical ? "indicator" : "plain",
                maximize ? "max" : "min", to_string(r.status), r.objective, r.bound, r.gap_open ? "open" : "closed", again);
  }
}

namespace {

// (x - 3)^2 + (y - 2)^2 / 2 - 11 with x + y <= 4 and x, y in [0, 10], y integer if asked for. Continuous: x = 8/3 and
// y = 4/3, 1/9 + 2/9 - 11. Integer: y = 1, x = 3, 1/2 - 11.
Model nearest(bool integer) {
  ModelBuilder b;
  const Index x = b.add_col("x", -6.0, 0.0, 10.0);
  const Index y = b.add_col("y", -2.0, 0.0, 10.0, integer ? VarType::Integer : VarType::Continuous);
  const Index r = b.add_row("r", -kInf, 4.0);
  b.add_coef(r, x, 1.0), b.add_coef(r, y, 1.0);
  Model m = b.build();
  m.add_q(x, x, 2.0), m.add_q(y, y, 1.0);
  return m;
}

// max 3 x + 4 y in the disc x^2 + y^2 <= 25, as a minimum: -25 at (3, 4).
Model disc() {
  ModelBuilder b;
  const Index x = b.add_col("x", -3.0, 0.0, 10.0), y = b.add_col("y", -4.0, 0.0, 10.0);
  const Index r = b.add_row("r", -kInf, 25.0), t = b.add_row("t", -kInf, 12.0);
  b.add_coef(t, x, 1.0), b.add_coef(t, y, 1.0);
  Model m = b.build();
  m.add_qrow(r, x, x, 1.0), m.add_qrow(r, y, y, 1.0);
  return m;
}

// Nonconvex: min -x y with x + 2 y <= 8 and x, y in [0, 10]: -8 at (4, 2). Neither has a square.
Model product() {
  ModelBuilder b;
  const Index x = b.add_col("x", 0.0, 0.0, 10.0), y = b.add_col("y", 0.0, 0.0, 10.0);
  const Index r = b.add_row("r", -kInf, 8.0);
  b.add_coef(r, x, 1.0), b.add_coef(r, y, 2.0);
  Model m = b.build();
  m.add_q(y, x, -1.0);
  return m;
}

// Nonconvex: min -p y - w with y + z <= 4, p in [0, 10] and w in [0, 3]: -43. p is in a product only, w has a cost only.
Model quality() {
  ModelBuilder b;
  const Index p = b.add_col("p", 0.0, 0.0, 10.0), y = b.add_col("y", 0.0, 0.0, 10.0);
  b.add_col("w", -1.0, 0.0, 3.0);
  const Index z = b.add_col("z", 1.0, 0.0, 10.0), r = b.add_row("r", -kInf, 4.0);
  b.add_coef(r, y, 1.0), b.add_coef(r, z, 1.0);
  Model m = b.build();
  m.add_q(y, p, -1.0);
  return m;
}

// nearest() with at most one of x and y nonzero: x = 3, 0 + 2 - 11.
Model nearest_sos() {
  Model m = nearest(false);
  m.sos.push_back({"s", 1, {0, 1}, {1.0, 2.0}});
  return m;
}

// MILP_COL_UNIT_QUAD (T-0770), and MILP_COL_UNIT (nullptr: unset).
struct QuadEnv {
  milp_test::ScopedEnv env;
  // before: MILP_QP_BOUND and MILP_QC_POINT at 0, the defaults before T-0798; else at their defaults, 3 and 1
  QuadEnv(const char* quad, const char* unit = nullptr, bool before = false) {
    env.set("MILP_COL_UNIT_QUAD", quad).set("MILP_COL_UNIT", unit);
    for (const char* name : {"MILP_QP_BOUND", "MILP_QC_POINT"}) env.set(name, before ? "0" : nullptr);
  }
};

// The columns that MILP_COL_UNIT_QUAD scales in m, as a string of their indices.
std::string scaled_quadratic(const Model& m, Model* out = nullptr) {
  Model t;
  std::string s;
  for (const ColumnUnits::Col& c : scale_quadratic_columns(m, out ? out : &t, Logger(0)).cols) s += std::to_string(c.j);
  return s;
}

}  // namespace

// The models of T-0770: two least-squares models (benchmarks/instances) with some of the columns that have a bound in units
// of 2^-25, 2^-30 and 2^-45. With MILP_COL_UNIT_QUAD the answers are those in ordinary units, whatever MILP_COL_UNIT is.
// It is on by default (T-1016). At 0 no column is scaled, at MILP_COL_UNIT=2 neither, and with MILP_QP_BOUND and
// MILP_QC_POINT at 0 every answer is a wrong OPTIMAL or not OPTIMAL (the controls). With those at their defaults, 3 and 1,
// it is right at 0 too.
TEST(col_unit_quad_least_squares) {
  const struct {
    const char* file;
    int step;  // every step-th of the columns with a bound
    double best;
  } cases[] = {{"lsq_tiny_1", 2, 27.31836542}, {"lsq_small_1", 5, 20.61021493}};
  for (const auto& c : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/benchmarks/instances/" + c.file + ".mps");
    std::vector<Index> cols;
    int bounded = 0;
    for (Index j = 0; j < m.num_cols(); ++j) {
      if ((is_finite(m.col_lb[j]) || is_finite(m.col_ub[j])) && bounded++ % c.step == 0) cols.push_back(j);
    }
    REQUIRE(!cols.empty());
    for (const double e : {1.0, 0x1p-25, 0x1p-30, 0x1p-45}) {
      const Model t = in_units(m, cols, e);
      const struct {
        const char *quad, *unit;
        bool before;
      } arms[] = {{"0", "0", true},      {"0", "2", true}, {"0", "0", false}, {"0", "2", false},
                  {nullptr, nullptr, false}, {"", nullptr, false}, {"1", "0", false}, {"1", "2", false}};  // (unset: on)
      for (const auto& arm : arms) {
        const QuadEnv env(arm.quad, arm.unit, arm.before);
        const ColumnUnitCounts n0 = column_unit_counts(true), linear0 = column_unit_counts();
        const SolveResult r = solve(t, quiet(true));
        const ColumnUnitCounts n1 = column_unit_counts(true);
        const bool on = !(arm.quad && arm.quad[0] == '0') && e < 1.0;
        const bool right = r.status == Status::Optimal && r.has_solution && std::abs(r.objective - c.best) <= 1e-5 * c.best;
        CHECK(n1.columns - n0.columns == (on ? static_cast<long long>(cols.size()) : 0) && n1.again == n0.again);
        CHECK(column_unit_counts().columns == linear0.columns);
        if (on || e == 1.0) {
          CHECK(right);
          if (r.has_solution) CHECK(t.violation(r.x).max() <= 1e-6);
        }
        if (!right) {
          std::printf("  %s in units of %g, MILP_COL_UNIT_QUAD=%s, MILP_COL_UNIT=%s%s: %s %.8g, not %.8g\n", c.file, e,
                      arm.quad ? arm.quad : "unset", arm.unit ? arm.unit : "unset", arm.before ? ", before T-0798" : "",
                      to_string(r.status), r.has_solution ? r.objective : 0.0, c.best);
        }
        if (!arm.before) CHECK(right || r.status != Status::Optimal);
#if defined(__aarch64__)
        if (!on && e < 1.0) CHECK(right == !arm.before);  // documents the case, as in col_unit_answers
#endif
      }
    }
  }
}

// MILP_CONIC_COL_SIZE (T-0780): the same two models with their bounded columns in units of 2^-1 to 2^-20, where the model is not
// scaled. With the switch every answer is right; without it some are not (the control), and MILP_QP_BOUND=3, the default,
// lets none of those pass as OPTIMAL.
TEST(conic_col_size_least_squares) {
  const struct {
    const char* file;
    int step;
    double best;
  } cases[] = {{"lsq_tiny_1", 2, 27.31836542}, {"lsq_tiny_1", 1, 27.31836542}, {"lsq_small_1", 5, 20.61021493}, {"lsq_small_1", 1, 20.61021493}};
  int wrong_off = 0;
  for (const auto& c : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/benchmarks/instances/" + c.file + ".mps");
    std::vector<Index> cols;
    int bounded = 0;
    for (Index j = 0; j < m.num_cols(); ++j) {
      if ((is_finite(m.col_lb[j]) || is_finite(m.col_ub[j])) && bounded++ % c.step == 0) cols.push_back(j);
    }
    REQUIRE(!cols.empty());
    for (const int k : {0, 5, 10, 13, 15, 16, 17, 18, 19, 20}) {
      const Model t = in_units(m, cols, std::ldexp(1.0, -k));
      for (const bool presolve : {true, false}) {
        for (const bool on : {false, true}) {
          for (const bool proved : {false, true}) {
            milp_test::ScopedEnv env;
            env.set("MILP_CONIC_COL_SIZE", on ? "1" : nullptr).set("MILP_QP_BOUND", proved ? nullptr : "0");  // (unset: 0 and 3)
            env.set("MILP_COL_UNIT_QUAD", "0").set("MILP_COL_UNIT", "0");
            const SolveResult r = solve(t, quiet(presolve));
            const bool right = r.status == Status::Optimal && r.has_solution && std::abs(r.objective - c.best) <= 1e-5 * c.best;
            if (on || k == 0) CHECK(right);
            if (on && r.has_solution) CHECK(t.violation(r.x).max() <= 1e-6);
            if (proved) {
              CHECK(right || r.status != Status::Optimal);
              if (r.has_solution) CHECK(r.bound <= c.best * (1.0 + 1e-6));  // also where the point is not right
              if (right) CHECK(r.bound >= r.objective - 1e-6 * std::max(1.0, r.objective));
            }
            if (!on && !proved) wrong_off += !right;
            if (!right) {
              std::printf("  %s, every %d, units of 2^-%d%s, MILP_CONIC_COL_SIZE=%d MILP_QP_BOUND=%d: %s %.8g (bound %.8g), not %.8g\n",
                          c.file, c.step, k, presolve ? "" : ", no presolve", on, proved ? 3 : 0, to_string(r.status),
                          r.has_solution ? r.objective : 0.0, r.bound, c.best);
            }
          }
        }
      }
    }
  }
  std::printf("  not right without the switch: %d\n", wrong_off);
#if defined(__aarch64__)
  CHECK(wrong_off > 0);  // documents the case; where the conic method stops depends on the rounding
#endif
}

// Four small models of T-0780's generator that the column sizes alone do not cure, in their units and in ordinary ones:
// the point misses a bound of 2^15 by more than 1e-6, though by nothing next to the bound; it keeps every row, but not
// after its columns are moved to their bounds; the second-order correction goes round in a cycle of 4 iterations; and the
// same with a free column and with columns that have no upper bound.
TEST(conic_col_size_small_models) {
  const struct {
    const char* name;
    const char* text;
    std::vector<int> units;  // the columns are in units of 2^-units
    double best;
  } cases[] = {
      {"clamp",
       "NAME QP\nROWS\n N obj\n L r0\n L r1\n L r2\nCOLUMNS\n x0 obj -7.25 r0 -2.75\n x1 obj 0 r1 -2.25\n"
       " x2 obj 0.125 r2 -2.5\nRHS\n RHS r0 -270.625 r1 22.25\n RHS r2 -70.625\nBOUNDS\n LO BND x0 -100\n UP BND x0 100\n"
       " LO BND x1 -10\n UP BND x1 10\n LO BND x2 -100\n UP BND x2 100\nQUADOBJ\n x0 x0 1.5625\n x0 x1 -0.375\n"
       " x1 x1 0.25\n x0 x2 0.5625\n x1 x2 -0.375\n x2 x2 1.5625\nENDATA\n",
       {15, 15, 15},
       8580.75983},
      {"moved to a bound",
       "NAME QP\nROWS\n N obj\n E r0\n L r1\nCOLUMNS\n x0 obj -7.75 r0 3.375\n x0 r1 -2\n x1 obj 0 r0 -1.75\n x1 r1 -1.5\n"
       " x2 obj 0 r0 -2.375\nRHS\n RHS r0 251.09375 r1 -153.375\nBOUNDS\n LO BND x0 0\n LO BND x1 -2\n UP BND x1 2\n"
       " LO BND x2 0\nQUADOBJ\n x0 x0 6.5625\n x0 x1 -1.5\n x1 x1 3.0625\n x0 x2 1.25\n x1 x2 0.3125\n x2 x2 4.0625\nENDATA\n",
       {18, 16, 0},
       17838.97066},
      {"cycle",
       "NAME QP\nROWS\n N obj\n L r0\nCOLUMNS\n x0 obj 0\n x1 obj 9.375\n x2 obj 0.375 r0 -2.625\n x3 obj -4.25 r0 2.25\n"
       " x4 obj 0\nRHS\n RHS r0 216.03125\nBOUNDS\n LO BND x0 -5\n UP BND x0 5\n LO BND x1 0\n UP BND x1 2\n LO BND x2 -5\n"
       " UP BND x2 5\n LO BND x3 0\n UP BND x3 100\n LO BND x4 -10\n UP BND x4 10\nQUADOBJ\n x0 x0 9\n x0 x1 1.5\n"
       " x1 x1 0.875\n x0 x2 3.5\n x1 x2 0.9375\n x2 x2 6.125\n x0 x3 -2.5\n x3 x3 5.8125\n x0 x4 3.5\n x1 x4 1.3125\n"
       " x2 x4 3.0625\n x4 x4 4.0625\nENDATA\n",
       {15, 15, 18, 16, 15},
       -1.960119773},
      {"cycle, free column",
       "NAME QP\nROWS\n N obj\n G r0\nCOLUMNS\n x0 obj 0\n x1 obj 8.75\n x2 obj 2.875\n x3 obj -3.25\n x4 obj -8.375\n"
       " x5 obj -2.625\n x6 obj -9.625 r0 3.75\n x7 obj -3.25 r0 -0.25\n x8 obj -0.375 r0 3.25\nRHS\n RHS r0 102.6875\n"
       "BOUNDS\n LO BND x0 0\n LO BND x1 -10\n UP BND x1 10\n LO BND x2 0\n UP BND x2 10\n LO BND x3 0\n UP BND x3 2\n"
       " LO BND x4 0\n LO BND x5 -1\n UP BND x5 1\n LO BND x6 0\n UP BND x6 100\n LO BND x7 -2\n UP BND x7 2\n FR BND x8\n"
       "QUADOBJ\n x0 x0 5.5\n x0 x2 1.5\n x2 x2 10.625\n x0 x4 -2\n x2 x4 4\n x4 x4 5\n x0 x5 -0.75\n x2 x5 1.1875\n"
       " x4 x5 1.5\n x5 x5 2.625\n x0 x7 -2.25\n x2 x7 4.125\n x4 x7 2.5\n x5 x7 0.4375\n x7 x7 5.8125\n x0 x8 -1.75\n"
       " x2 x8 3.5\n x4 x8 3.5\n x5 x8 1.3125\n x7 x8 2.1875\n x8 x8 4.0625\nENDATA\n",
       {19, 16, 0, 0, 15, 16, 16, 15, 17},
       -1073.818085},
  };
  int wrong_off = 0, missed_off = 0, refused = 0;
  for (const auto& c : cases) {
    const Model m = read_mps_string(c.text);
    Model t = m;
    for (Index j = 0; j < m.num_cols(); ++j) t = in_units(t, {j}, std::ldexp(1.0, -c.units[j]));
    for (const bool tiny : {false, true}) {
      for (const bool presolve : {true, false}) {
        for (const bool on : {false, true}) {
          for (const bool proved : {false, true}) {
            milp_test::ScopedEnv env;
            env.set("MILP_CONIC_COL_SIZE", on ? "1" : nullptr).set("MILP_QP_BOUND", proved ? nullptr : "0");  // (unset: 0 and 3)
            env.set("MILP_COL_UNIT_QUAD", "0").set("MILP_COL_UNIT", "0");
            // The arm without either switch documents the old answers, so the check of the returned point is at its old
            // value there too: MILP_ANSWER_EXACT_QUAD, the default since T-0836, refuses a point outside the tolerance.
            const bool control = !on && !proved && tiny;
            if (control) env.set("MILP_ANSWER_EXACT_QUAD", "0");
            const SolveResult r = solve(tiny ? t : m, quiet(presolve));
            const double scale = std::max(1.0, std::abs(c.best));
            const bool right = r.status == Status::Optimal && r.has_solution && std::abs(r.objective - c.best) <= 1e-5 * scale;
            if (on || !tiny) CHECK(right);
            if (proved) {
              CHECK(right || r.status != Status::Optimal);
              if (r.has_solution) CHECK(r.bound <= c.best + 1e-6 * scale);
            }
            const bool kept = r.has_solution && (tiny ? t : m).violation(r.x).max() <= 1e-6;
            if (right && (on || proved)) CHECK(kept);
            if (control) wrong_off += !right, missed_off += right && !kept;
            if (control && right && !kept) {  // the same solve with the check at its default: not OPTIMAL at that point
              env.set("MILP_ANSWER_EXACT_QUAD", nullptr);
              const SolveResult d = solve(t, quiet(presolve));
              CHECK(d.status != Status::Optimal || (d.has_solution && t.violation(d.x).max() <= 1e-6));
              refused += d.status != Status::Optimal;
            }
            if (!right) {
              std::printf("  %s%s%s, MILP_CONIC_COL_SIZE=%d MILP_QP_BOUND=%d: %s %.10g (bound %.10g), not %.10g\n", c.name,
                          tiny ? ", small units" : "", presolve ? "" : ", no presolve", on, proved ? 3 : 0, to_string(r.status),
                          r.has_solution ? r.objective : 0.0, r.bound, c.best);
            }
          }
        }
      }
    }
  }
  std::printf("  without either switch, of 8: not right %d, a point outside the tolerance %d (with the check: refused %d)\n",
              wrong_off, missed_off, refused);
#if defined(__aarch64__)
  CHECK(wrong_off > 0);  // documents the cases, as above
  CHECK(missed_off > 0);
#endif
}

// Why MILP_CONIC_COL_SIZE needs MILP_QP_BOUND (T-0798; 3, the default): two models with planted optima, Q down to 2^-20 and units of 2^-1 to 2^-19
// (the conic method ends at its reduced accuracy, or fails and leaves the barrier's approximate point). With the column
// sizes alone both are OPTIMAL with a wrong objective (2.4e-5 and 1e-4 relative). With the bound as well the
// answer is right or it is not OPTIMAL, and the bound is never above the optimum.
TEST(conic_col_size_needs_bound) {
  const struct {
    const char* file;
    double best;
  } cases[] = {{"t0798_planted467.mps", 580.965887}, {"t0798_planted534.mps", -23.54997587}};
  int wrong_alone = 0;
  for (const auto& c : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    const double scale = std::max(1.0, std::abs(c.best));
    for (const bool presolve : {true, false}) {
      for (const bool proved : {true, false}) {
        milp_test::ScopedEnv env;
        env.set("MILP_CONIC_COL_SIZE", "1").set("MILP_QP_BOUND", proved ? nullptr : "0").set("MILP_COL_UNIT_QUAD", "0");
        const SolveResult r = solve(m, quiet(presolve));
        const bool right = r.has_solution && std::abs(r.objective - c.best) <= 1e-5 * scale;
        std::printf("  %s%s, MILP_QP_BOUND=%d: %s %.10g (bound %.10g), best %.10g\n", c.file, presolve ? "" : ", no presolve",
                    proved ? 3 : 0, to_string(r.status), r.has_solution ? r.objective : 0.0, r.bound, c.best);
        if (proved) {
          CHECK(r.status == Status::Optimal ? right : r.status == Status::NumericalError);
          CHECK(r.bound <= c.best + 1e-6 * scale);
        } else {
          wrong_alone += r.status == Status::Optimal && !right;
        }
      }
    }
  }
#if defined(__aarch64__)
  CHECK(wrong_alone > 0);  // documents the cases; where the conic method stops depends on the rounding
#else
  (void)wrong_alone;
#endif
}

// Small models with known optima through each quadratic route: the conic method, the MIQP search, quadratic constraints,
// spatial branch-and-bound and the reformulation of a set. Every column in tiny units, or the first one only.
// level: MILP_COL_UNIT_QUAD.
static void check_quad_answers(const char* level) {
  struct {
    const char* name;
    Model m;
    std::vector<Index> cols;
    double best;
  } const cases[] = {
      {"QP", nearest(false), {0}, 1.0 / 3.0 - 11.0},    {"QP, all", nearest(false), {0, 1}, 1.0 / 3.0 - 11.0},
      {"MIQP", nearest(true), {0}, -10.5},              {"disc", disc(), {0}, -25.0},
      {"disc, all", disc(), {0, 1}, -25.0},             {"product", product(), {0}, -8.0},
      {"product, all", product(), {0, 1}, -8.0},        {"SOS1", nearest_sos(), {0}, -9.0},
      {"SOS1, all", nearest_sos(), {0, 1}, -9.0},       {"quality", quality(), {0}, -43.0},
      {"cost only", quality(), {2}, -43.0},             {"quality, all", quality(), {0, 1, 2, 3}, -43.0},
  };
  const QuadEnv env(level);
  for (const auto& c : cases) {
    for (const double e : {1.0, 0x1p-15, 0x1p-25, 0x1p-30, 0x1p-45}) {
      for (const bool maximize : {false, true}) {
        Model m = in_units(c.m, c.cols, e);
        const double sign = maximize ? -1.0 : 1.0;
        if (maximize) {
          m.sense = ObjSense::Maximize;
          for (double& v : m.obj) v = -v;
          for (double& v : m.q_val) v = -v;
        }
        for (const int threads : {1, 4}) {
          SolverParams prm = quiet(true);
          prm.threads = threads;
          prm.mip_rel_gap = 1e-7;
          const ColumnUnitCounts n0 = column_unit_counts(true);
          const SolveResult r = solve(m, prm);
          const ColumnUnitCounts n1 = column_unit_counts(true);
          const bool right = r.status == Status::Optimal && r.has_solution && std::abs(r.objective - sign * c.best) <= 1e-5 &&
                             std::abs(r.bound - sign * c.best) <= 1e-4;
          CHECK(right);
          CHECK(n1.columns - n0.columns == (e < 1.0 ? static_cast<long long>(c.cols.size()) : 0) && n1.again == n0.again);
          if (r.has_solution) CHECK(m.violation(r.x).max() <= 1e-6);
          if (!right) {
            std::printf("  %s in units of %g%s, %d threads: %s %.10g bound %.10g, not %g\n", c.name, e,
                        maximize ? ", maximized" : "", threads, to_string(r.status), r.has_solution ? r.objective : 0.0,
                        r.bound, sign * c.best);
          }
        }
      }
    }
  }
}

TEST(col_unit_quad_answers) { check_quad_answers(nullptr); }
TEST(col_unit_quad_2_answers) { check_quad_answers("2"); }

// The rule's conditions for quadratic models, the same at both levels.
static void check_quad_conditions(const char* level) {
  const QuadEnv env(level);
  const std::vector<Index> both = {0, 1};
  const Logger none(0);
  Model out;
  // MILP_COL_UNIT leaves a quadratic model alone, whole, and MILP_COL_UNIT_QUAD a linear one.
  for (const int mode : {2, 3}) {
    CHECK(!scale_tiny_columns(in_units(nearest(false), {0}, kE), &out, none, mode).active());
    CHECK(!scale_tiny_columns(in_units(disc(), {0}, kE), &out, none, mode).active());
    CHECK(scale_tiny_columns(tiny(), &out, none, mode).active());
  }
  CHECK(!scale_quadratic_columns(tiny(), &out, none).active());
  // A model in ordinary units, and the threshold of 2^-12.
  for (const Model& m : {nearest(false), nearest(true), disc(), product(), nearest_sos()}) CHECK(scaled_quadratic(m).empty());
  CHECK(scaled_quadratic(in_units(nearest(false), {0}, 0x1p-12)).empty());
  CHECK(scaled_quadratic(in_units(nearest(false), {0}, 0x1p-13)) == "0");
  // Tiny entries and an ordinary square, in the objective and in a row: an ordinary column.
  Model m = in_units(nearest(false), {0}, kE);
  m.q_val[0] = 2.0;
  CHECK(scaled_quadratic(m).empty());
  m = in_units(disc(), {0}, kE);
  m.qr_val[0] = 1.0;
  CHECK(scaled_quadratic(m).empty());
  // Duplicate terms are one: here they cancel but for the tiny part.
  m = in_units(nearest(false), {0}, kE);
  m.add_q(0, 0, 4.0), m.add_q(0, 0, -4.0);
  CHECK(scaled_quadratic(m) == "0");
  // A square and a linear term of one column in one row: the larger counts, and they do not cancel.
  m = in_units(disc(), {0}, kE);
  ModelBuilder b;
  for (Index j = 0; j < 2; ++j) b.add_col(m.col_names[j], m.obj[j], m.col_lb[j], m.col_ub[j]);
  b.add_row("r", -kInf, 25.0);
  b.add_coef(0, 0, -kE), b.add_coef(0, 1, -1.0);
  Model with_linear = b.build();
  with_linear.add_qrow(0, 0, 0, kE * kE), with_linear.add_qrow(0, 1, 1, 1.0);
  CHECK(scaled_quadratic(with_linear, &out) == "0");
  CHECK(out.A.value[out.A.begin(0)] == -1.0 && out.qr_val[0] == 1.0);

  // Every column tiny: a bound at which a square is worth 1 says so, or a cost beside which the squares are small. With
  // neither the unit may be the model's own.
  m = nearest(false);
  m.row_ub[0] = kInf;
  CHECK(scaled_quadratic(in_units(m, both, kE)) == "01");
  m.col_ub = {kInf, kInf};
  CHECK(scaled_quadratic(in_units(m, both, kE)) == "01");
  m.obj = {-0.25, 0.25};
  CHECK(scaled_quadratic(in_units(m, both, kE)).empty());

  // The same for a row of tiny columns with a side below 1, x - y <= 1/2 beside a square of z.
  ModelBuilder rows;
  for (const char* name : {"x", "y", "z"}) rows.add_col(name, -1.0, 0.0, 10.0);
  rows.add_row("r", -kInf, 0.5);
  rows.add_coef(0, 0, 1.0), rows.add_coef(0, 1, -1.0);
  Model side = rows.build();
  side.add_q(2, 2, 2.0);
  CHECK(scaled_quadratic(side).empty());
  CHECK(scaled_quadratic(in_units(side, both, kE)) == "01");
  side.col_ub = {kInf, kInf, 10.0};
  CHECK(scaled_quadratic(in_units(side, both, kE)).empty());

  // The step stops where the box is 1 wide, and where the cost is the model's largest.
  m = in_units(nearest(false), {0}, kE);
  m.col_ub[0] = 0x1p20;
  ColumnUnits u = scale_quadratic_columns(m, &out, none);
  REQUIRE(u.cols.size() == 1);
  CHECK(u.cols[0].s == 0x1p20 && out.col_ub[0] == 1.0);
  m.col_ub[0] = 1.0;
  CHECK(scaled_quadratic(m).empty());
  m = in_units(nearest(false), {0}, kE);
  m.obj[0] = -0x1p-10;
  u = scale_quadratic_columns(m, &out, none);
  REQUIRE(u.cols.size() == 1);
  CHECK(u.cols[0].s == 0x1p11 && out.obj[0] == -2.0);

  // Two columns that meet in a product only: the new units may not make it larger than the terms beside it. x y with
  // the entries of x in units of 2^-50 and the product in the model's own.
  m = in_units(product(), {0}, kE);
  CHECK(scaled_quadratic(m) == "0");
  m.q_val[0] = -1.0;
  CHECK(scaled_quadratic(m).empty());
  m.q_val[0] = -0x1p12 * kE;
  CHECK(scaled_quadratic(m) == "0");
  m.q_val[0] = -0x1p13 * kE;
  CHECK(scaled_quadratic(m).empty());
  m.add_q(1, 1, 2.0);  // beside a square of 2
  CHECK(scaled_quadratic(m) == "0");

  // A column in a product only, and one with a cost only: tiny if worth 1 at a bound.
  CHECK(scaled_quadratic(quality()).empty());
  CHECK(scaled_quadratic(in_units(quality(), {0}, kE)) == "0");
  CHECK(scaled_quadratic(in_units(quality(), {2}, kE)) == "2");
  CHECK(scaled_quadratic(in_units(quality(), {0, 1}, kE)) == "01");
  m = in_units(quality(), {0, 2}, kE);
  m.col_ub[0] = 0.5 / kE, m.col_ub[2] = 0.5 / kE;
  CHECK(scaled_quadratic(m).empty());
}

TEST(col_unit_quad_conditions) { check_quad_conditions("1"); }
TEST(col_unit_quad_2_conditions) { check_quad_conditions(nullptr); }

// MILP_COL_UNIT_QUAD=2 (T-1010; the default since T-1304): a product of a tiny column and an ordinary one counts as an entry
// of the tiny one, |v|.
TEST(col_unit_quad_2_products) {
  Model m = nearest(false);  // without the square of y, which makes the objective a row of ordinary size by itself
  m.q_row.pop_back(), m.q_col.pop_back(), m.q_val.pop_back();
  m.add_q(1, 0, 0.5);
  const std::string file = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t1010_nc_555107_640_tiny.mps";
  const Model planted = read_mps(file);
  const struct {
    const char* value;
    int level;
  } arms[] = {{nullptr, 2}, {"", 2}, {"0", 0}, {"1", 1}, {"2", 2}, {"3", 1}};
  for (const auto& arm : arms) {
    const QuadEnv env(arm.value);
    CHECK(quadratic_units_level() == arm.level && quadratic_units_enabled() == (arm.level != 0));
    if (arm.level == 0) continue;
    const bool two = arm.level == 2;
    // x in units of 2^-16: the product is 2^-17 x y. As sqrt|v| it is above 2^-12 and keeps x in its unit.
    CHECK(scaled_quadratic(in_units(m, {0}, 0x1p-16)) == (two ? "0" : ""));
    // Both in tiny units: a product of two tiny columns is sized as a square at either level. Neither: nothing to scale.
    CHECK(scaled_quadratic(in_units(m, {0, 1}, 0x1p-16)) == "01");
    CHECK(scaled_quadratic(m).empty());
    // Nonconvex fuzz 555107-640 with x0 in units of 2^-21 beside an integer: a maximum of -14.5334680 (by enumeration of the
    // integer). In that unit its nonconvex row passes the convexity test, and tangents cut the optimum off.
    CHECK(scaled_quadratic(planted) == (two ? "0" : ""));
    if (!two) continue;
    for (const bool presolve : {true, false}) {
      const SolveResult r = solve(planted, quiet(presolve));
      CHECK(r.status == Status::Optimal);
      REQUIRE(r.has_solution);
      CHECK_NEAR(r.objective, -14.533468, 2e-3);
      CHECK(r.bound >= -14.533468 - 1e-4);
      CHECK(planted.violation(r.x).max() <= 1e-6);
    }
  }
}

// The scaled model is the same one in units near the ordinary ones, bit for bit, and its points go back.
TEST(col_unit_quad_model) {
  const Logger none(0);
  const struct {
    Model m;
    std::vector<Index> cols;
  } cases[] = {{nearest(true), {0}}, {disc(), {0, 1}}, {product(), {0}}, {nearest_sos(), {0}}};
  for (const auto& c : cases) {
    const Model t = in_units(c.m, c.cols, kE);
    Model out;
    const ColumnUnits units = scale_quadratic_columns(t, &out, none);
    REQUIRE(units.cols.size() == c.cols.size());
    Model want = c.m;  // nearest()'s x stops at a quarter of the ordinary unit, where its cost is the other's
    for (const ColumnUnits::Col& u : units.cols) {
      CHECK(u.s * kE >= 0.125 && u.s * kE <= 2.0);
      want = in_units(want, {u.j}, u.s * kE);
    }
    CHECK(same(out.A.value, want.A.value) && same(out.obj, want.obj));
    CHECK(same(out.q_val, want.q_val) && same(out.qr_val, want.qr_val));
    CHECK(same(out.col_lb, want.col_lb) && same(out.col_ub, want.col_ub));
    CHECK(same(out.row_lb, want.row_lb) && same(out.row_ub, want.row_ub));
    const std::vector<double> scaled_x = {1.5, 2.0};
    std::vector<double> x = scaled_x;
    const double z = want.objective_value(x);
    units.to_model(x);
    CHECK(t.objective_value(x) == z);
    units.to_scaled(x);
    CHECK(same(x, scaled_x));
  }
}

// A start and the duals are in the user's units.
TEST(col_unit_quad_start_and_duals) {
  const QuadEnv env(nullptr);
  const Model m = in_units(nearest(true), {0}, kE);
  SolverParams prm = quiet(false);
  prm.node_limit = 0;
  const SolveResult s = solve(m, prm, {3.0 / kE, 1.0});
  REQUIRE(s.has_solution);
  CHECK(s.objective <= -10.5 + 1e-6 && m.violation(s.x).max() <= 1e-6);
  for (const bool maximize : {false, true}) {
    // x <= 2: y = 2 and the row is tight with the multiplier 0; x's reduced cost is 2 (x - 3) = -2 in its own unit.
    Model t = nearest(false);
    t.col_ub[0] = 2.0;
    t = in_units(t, {0}, kE);
    if (maximize) {
      t.sense = ObjSense::Maximize;
      for (double& v : t.obj) v = -v;
      for (double& v : t.q_val) v = -v;
    }
    SolverParams p = quiet(true);
    p.duals = 1;
    const ColumnUnitCounts n0 = column_unit_counts(true);
    const SolveResult r = solve(t, p);
    CHECK(column_unit_counts(true).columns - n0.columns == 1);
    const double sign = maximize ? -1.0 : 1.0;
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, sign * -10.0, 1e-5);
    if (!r.has_duals) continue;  // not every route gives them
    REQUIRE(r.reduced_cost.size() == 2);
    CHECK_NEAR(r.reduced_cost[0] / kE, sign * -2.0, 1e-3);  // -1.99986 in ordinary units, the conic method's accuracy
    CHECK_NEAR(r.reduced_cost[1], 0.0, 1e-3);
  }
}

// An SOS2 set of 5 columns, four of them in units of 2^-25 to 2^-30, and a convex objective (T-0785; T-0770's review, 770901
// #2). In those units no big-M is finite, so the model is refused. With the switch it is solved, but a member that has to be
// 0 is 2e-10, which is 0.0067 of a row in the user's units, and the solve without the scaling is refused as well: that was
// the answer. Now the members outside the pattern are 0 and the rest is solved once more. The optimum in ordinary units is
// -2937.5 / 99.
TEST(col_unit_quad_refused_again) {
  const Model tiny_sos2 = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0785_sos2.mps");
  const double exact = -2937.5 / 99.0;
  for (const bool maximize : {false, true}) {
    Model m = tiny_sos2;
    const double sign = maximize ? -1.0 : 1.0;
    if (maximize) {
      m.sense = ObjSense::Maximize;
      for (double& v : m.obj) v = -v;
      for (double& v : m.q_val) v = -v;
    }
    for (const bool presolve : {false, true}) {
      SolverParams p = quiet(presolve);
      p.mip_rel_gap = 1e-6;
      {
        const QuadEnv env("0");  // control: refused, as before
        CHECK_THROWS(solve(m, p), std::runtime_error);
      }
      const QuadEnv env(nullptr);
      const ColumnUnitCounts n0 = column_unit_counts(true);
      const SolveResult r = solve(m, p);
      CHECK(column_unit_counts(true).again - n0.again == 1);  // else the case no longer comes to the second solve
      CHECK(r.status == Status::Optimal && r.has_solution);
      CHECK_NEAR(r.objective, sign * exact, 1e-5);
      CHECK_NEAR(r.bound, sign * exact, 1e-4);
      if (r.has_solution) CHECK(m.violation(r.x).max() <= 1e-6);
    }
  }
}

// A model without quadratic terms is MILP_COL_UNIT's alone: MILP_COL_UNIT_QUAD changes nothing, at 0, 2 and 3.
TEST(col_unit_quad_linear) {
  for (const Model& m : {tiny(), in_units(chain(), {0, 1, 2}, kE), in_units(two_jobs(1), {0, 1, 2}, kE)}) {
    for (const char* unit : {"0", "2", "3"}) {
      SolveResult r[2];
      long long scaled[2];
      const ColumnUnitCounts quad0 = column_unit_counts(true);
      for (const int k : {0, 1}) {
        const QuadEnv env(k ? "1" : "0", unit);
        const ColumnUnitCounts n0 = column_unit_counts();
        r[k] = solve(m, quiet(true));
        scaled[k] = column_unit_counts().columns - n0.columns;
      }
      CHECK(column_unit_counts(true).columns == quad0.columns);
      CHECK((scaled[0] >= 1) == (unit[0] != '0') && scaled[0] == scaled[1]);
      if (unit[0] != '0') CHECK(r[0].status == Status::Optimal);
      CHECK(r[0].status == r[1].status);
      CHECK(r[0].stats.nodes == r[1].stats.nodes && r[0].stats.lp_iterations == r[1].stats.lp_iterations);
      CHECK(same(r[0].x, r[1].x));
    }
  }
}

// Random convex models, a third of them with a quadratic constraint, with a random share of their columns in units of 2^-13
// to 2^-45: with MILP_COL_UNIT_QUAD, the default, the answer in tiny units is the one in ordinary units. At 0,
// MILP_QP_BOUND=3 and MILP_QC_POINT=1 (the defaults) leave fewer than half as many that are not right as those two at 0.
TEST(col_unit_quad_random) {
  std::mt19937_64 rng(770);
  auto pick = [&](int k) { return static_cast<int>(rng() % static_cast<unsigned long long>(k)); };
  int models = 0, scaled = 0, bad = 0, lost = 0, open = 0, wrong = 0, wrong_ball = 0;
  for (int rep = 0; rep < 250; ++rep) {
    ModelBuilder b;
    const int n = 3 + pick(8), rows = 1 + pick(4);
    for (int j = 0; j < n; ++j) {
      const double u = 1.0 + pick(20);
      b.add_col("x" + std::to_string(j), 0.5 * (pick(41) - 20), pick(3) ? 0.0 : -u, u);
    }
    for (int i = 0; i < rows; ++i) {
      const Index r = b.add_row("r" + std::to_string(i), -kInf, 1.0 + pick(12));
      for (int j = 0; j < n; ++j) {
        if (pick(2)) b.add_coef(r, static_cast<Index>(j), 0.5 * (1 + pick(8)) * (pick(3) ? 1.0 : -1.0));
      }
    }
    const bool ball = pick(3) == 0;
    if (ball) b.add_row("ball", -kInf, 4.0 + pick(60));
    Model m = b.build();
    for (int f = 0; f < 1 + n / 2; ++f) {  // Q = F'F, and a part of a diagonal
      std::vector<double> g(static_cast<size_t>(n));
      for (double& v : g) v = pick(2) ? 0.5 * (pick(9) - 4) : 0.0;
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
          const double v = g[static_cast<size_t>(i)] * g[static_cast<size_t>(j)];
          if (v != 0.0) m.add_q(static_cast<Index>(i), static_cast<Index>(j), v);
        }
      }
    }
    for (int j = 0; j < n; ++j) {
      if (pick(2)) m.add_q(static_cast<Index>(j), static_cast<Index>(j), 0.5 * (1 + pick(4)));
      if (ball) m.add_qrow(static_cast<Index>(rows), static_cast<Index>(j), static_cast<Index>(j), 0.5 * (1 + pick(3)));
    }
    std::vector<Index> some;
    const int share = 1 + pick(4);
    for (int j = 0; j < n; ++j) {
      if (pick(4) < share) some.push_back(static_cast<Index>(j));
    }
    const Model t = in_units(m, some, std::ldexp(1.0, -(13 + pick(33))));
    if (!t.has_quadratic() && !t.has_quadratic_rows()) continue;  // a few draws: a linear model is MILP_COL_UNIT's
    const SolveResult ref = solve(m, quiet(true));
    CHECK(ref.status == Status::Optimal);
    if (some.empty() || ref.status != Status::Optimal) continue;
    Status last = Status::Optimal;
    auto agrees = [&](const char* quad, bool before = false) {
      const QuadEnv env(quad, nullptr, before);
      const SolveResult r = solve(t, quiet(true));
      last = r.status;
      return r.status == Status::Optimal && std::abs(r.objective - ref.objective) <= 1e-5 * (1.0 + std::abs(ref.objective)) &&
             t.violation(r.x).max() <= 1e-6;
    };
    const ColumnUnitCounts n0 = column_unit_counts(true);
    const bool ok = agrees(nullptr);  // (nothing set)
    const ColumnUnitCounts n1 = column_unit_counts(true);
    CHECK(n1.again == n0.again);
    scaled += n1.columns > n0.columns;
    ++models;
    bad += !ok;
    lost += !agrees("0", true);
    if (!agrees("0")) {
      ++open;
      if (last != Status::NumericalError) ++(ball ? wrong_ball : wrong);
      if (last != Status::NumericalError) std::printf("  model %d without the switch: %s, not right\n", rep, to_string(last));
    }
    CHECK(ok);
    if (!ok) std::printf("  model %d differs with MILP_COL_UNIT_QUAD unset\n", rep);
  }
  CHECK(models >= 220 && scaled >= models - 10);
#if defined(__aarch64__)
  CHECK(lost >= 100);      // the control, with the defaults before T-0798
  CHECK(2 * open < lost);  // and since: 71 for 145
#endif
  CHECK(wrong == 0);  // the 48 that are not NUMERIC have the quadratic constraint: MILP_QP_BOUND does not check those
  std::printf("  %d models: %d scaled, %d differ with the switch, %d without (%d of them not NUMERIC), %d with the defaults before T-0798\n",
              models, scaled, bad, open, wrong + wrong_ball, lost);
}

// At 0 nothing is scaled. Unset is 3 (T-0938): the two give one solve, and the right answer.
TEST(col_unit_off_and_default) {
  const Model m = tiny();
  for (const bool presolve : {false, true}) {
    SolveResult r[3];
    const char* const values[] = {"0", nullptr, "3"};
    for (const int k : {0, 1, 2}) {
      milp_test::ScopedEnv env("MILP_COL_UNIT", values[k]);
      const ColumnUnitCounts n0 = column_unit_counts();
      r[k] = solve(m, quiet(presolve));
      const ColumnUnitCounts n1 = column_unit_counts();
      const int on = k > 0;
      CHECK(n1.problems - n0.problems == on && n1.columns - n0.columns == on && n1.again == n0.again);
    }
    CHECK(r[1].status == Status::Optimal);
    CHECK_NEAR(r[1].objective, kBest, 1e-6);
    CHECK(r[1].status == r[2].status && r[1].stats.nodes == r[2].stats.nodes);
    CHECK(r[1].stats.lp_iterations == r[2].stats.lp_iterations);
    CHECK(same(r[1].x, r[2].x));
  }
}

// MILP_COL_UNIT=3 (T-0782): 2 with the columns and rows below 2^-10 instead of 2^-20 as the tiny ones.

// T-0774's smallest model and three of T-0768's review (seed and number in the name; with a semi-continuous column and
// an indicator constraint or an SOS set in the last two). One column or row just above 2^-20 keeps the others from
// being scaled at 2. The optima are those of the models in ordinary units.
TEST(col_unit3_answers) {
  struct {
    const char* file;
    double best;
    bool fails[4];  // at 0 to 3, with presolve and gap 0; 0 to 2 with OldLp
  } const cases[] = {
      {"t0782_limit20", -902.0 / 75.0, {true, true, true, false}},
      {"t0782_rev202_644", 655.0 / 52.0, {true, true, true, false}},
      {"t0782_rev303_1370", -893.0 / 14.0, {true, true, true, false}},
      {"t0782_rev404_762", -72.0 / 7.0, {false, false, true, false}},  // NUMERIC at 2: its bound stays at -10.388
  };
  for (const auto& c : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file + ".mps");
    for (const bool presolve : {false, true}) {
      long long columns[4];
      for (const int mode : {0, 1, 2, 3}) {
        const milp_test::ScopedEnv env("MILP_COL_UNIT", std::to_string(mode).c_str());
        const OldLp old(mode < 3);
        const ColumnUnitCounts n0 = column_unit_counts();
        const SolveResult r = solve(m, quiet(presolve));
        const ColumnUnitCounts n1 = column_unit_counts();
        columns[mode] = n1.columns - n0.columns;
        const bool right = r.status == Status::Optimal && r.has_solution && std::abs(r.objective - c.best) <= 1e-6 &&
                           std::abs(r.bound - c.best) <= 1e-6;
        if (mode == 3) {
          CHECK(right);
          CHECK(n1.again == n0.again);
          if (r.has_solution) CHECK(m.violation(r.x).max() <= 1e-6);
        }
#if defined(__aarch64__)
        // Documents the cases, as in col_unit_answers.
        if (presolve) CHECK(right == !c.fails[mode]);
#endif
        if (presolve ? right == c.fails[mode] : mode == 3 && !right) {
          std::printf("  %s%s at %d: %s %.10g, bound %.10g\n", c.file, presolve ? "" : " without presolve", mode,
                      to_string(r.status), r.has_solution ? r.objective : 0.0, r.bound);
        }
      }
      CHECK(columns[0] == 0 && columns[3] > columns[2] && columns[2] >= columns[1]);
    }
  }
}

// The two limits: a column or row below 2^-10 is a tiny one, and an entry or a row with a large side says that a unit
// is foreign only below 2^-20.
TEST(col_unit3_rule) {
  const std::vector<Index> all = {0, 1, 2};
  // chain(): the rows p1 and p2 have the size of the unit, and s3 is a quarter of it in r. At 2^-19 that is evidence,
  // at 2^-18 it is not, and the sides 3 and 4 of rows above 2^-20 are none.
  CHECK(scaled_columns(in_units(chain(), all, kE), 3) == "012");
  CHECK(scaled_columns(in_units(chain(), all, 0x1p-19), 2).empty());
  CHECK(scaled_columns(in_units(chain(), all, 0x1p-19), 3) == "012");
  for (const double e : {1.0, 0x1p-5, 0x1p-10, 0x1p-12, 0x1p-18}) {
    CHECK(scaled_columns(in_units(chain(), all, e), 3).empty());
  }
  // Evidence goes to the columns met in a tiny row with an entry of its size. s3 at 2^-30 is tiny in r, and s2 at 2^-15
  // is 2^15 times as large in p2: s1 and s2 have no evidence and stay. With s2 at 2^-30 as well only s1 does.
  CHECK(scaled_columns(in_units(in_units(chain(), {0, 1}, 0x1p-15), {2}, 0x1p-30), 3) == "2");
  CHECK(scaled_columns(in_units(in_units(chain(), {0}, 0x1p-15), {1, 2}, 0x1p-30), 3) == "12");
  const Model m = in_units(chain(), all, 0x1p-30);
  for (const double a : {1.0, 0x1p-10, 0x1p-11, 0x1p-19, 0x1p-20, 0x1p-21}) {
    // Another row for s1, with an entry of 1: below the limit s1 stays a tiny column, and keeps neither s2 nor s3.
    ModelBuilder b;
    for (Index j = 0; j < 4; ++j) b.add_col(m.col_names[j], m.obj[j], m.col_lb[j], m.col_ub[j], m.col_type[j]);
    for (Index i = 0; i < 3; ++i) b.add_row(m.row_names[i], m.row_lb[i], m.row_ub[i]);
    for (Index j = 0; j < 4; ++j) {
      for (Index q = m.A.begin(j); q < m.A.end(j); ++q) b.add_coef(m.A.index[q], j, m.A.value[q]);
    }
    const Index r = b.add_row("more", -kInf, 5.0);
    b.add_coef(r, 0, a), b.add_coef(r, 3, 1.0);
    const Model t = b.build();
    Model out;
    CHECK(scaled_columns(t, 2) == (a < 0x1p-20 ? "012" : ""));
    CHECK(scaled_columns(t, 3) == (a < 0x1p-10 ? "012" : ""));
    CHECK(scale_tiny_columns(t, &out, Logger(0), 3).cols.size() == (a < 0x1p-10 ? 3u : 0u));
  }
  Model t = m;  // an integer of the row's size still keeps the others
  t.col_type[0] = VarType::Integer;
  CHECK(scaled_columns(t, 3).empty());
  // A tiny row's side is evidence for the columns of the row's size only: at 3 not for one at 2^-11 of it, which 2
  // scales.
  for (const double a : {1.0, 0x1p-9, 0x1p-10, 0x1p-11, 0x1p-19}) {
    ModelBuilder b;
    for (const char* name : {"x", "y"}) b.add_col(name, 0.0, 0.0, kInf, VarType::Continuous);
    const Index r = b.add_row("r", 2.0, 2.0);
    b.add_coef(r, 0, 0x1p-24), b.add_coef(r, 1, a * 0x1p-24);
    const Model one_row = b.build();
    CHECK(scaled_columns(one_row, 2) == "01");
    CHECK(scaled_columns(one_row, 3) == (a < 0x1p-10 ? "0" : "01"));
  }
  const std::pair<const char*, int> values[] = {{"0", 0}, {"1", 1}, {"2", 2}, {"3", 3}, {"4", 3}, {nullptr, 3}};
  for (const auto& [value, mode] : values) {
    const milp_test::ScopedEnv env("MILP_COL_UNIT", value);
    CHECK(column_units_mode() == mode);
  }
}
