// MILP_OBJ_SHIFT (T-0450; on since T-0455, 0: off): columns whose objective terms cancel against the objective's constant are moved next to
// 0 before presolve and the search (solver/obj_shift.hpp).

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "milp/core/exact_sum.hpp"
#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/obj_shift.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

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

struct Shifted {
  MipProblem before, after;
  ObjectiveShift shift;
};

Shifted shift_of(const Model& m) {
  Shifted s;
  REQUIRE(MipProblem::from_model(m, &s.before));
  s.after = s.before;
  s.shift = shift_objective(s.after, Logger(0));
  return s;
}

// min c x + 2 y + offset with x in [lb, lb + width], y in [0, 10] integer and a x + y >= side.
Model one_column(double c, double lb, double width, double a, double offset, double side) {
  ModelBuilder b;
  const Index x = b.add_col("x", c, lb, lb + width);
  const Index y = b.add_col("y", 2.0, 0.0, 10.0, VarType::Integer);
  const Index r = b.add_row("r", side, kInf);
  b.add_coef(r, x, a);
  b.add_coef(r, y, 1.0);
  Model m = b.build();
  m.obj_offset = offset;
  return m;
}

// Its shiftable version: a term of about 1.2e13 against the constant, and a row that takes y to 3.
Model cancelling() { return one_column(65536.0, 187654321.25, 0.5, 1.0, -65536.0 * 187654321.0, 187654321.25 + 2.5); }

}  // namespace

// Scaled fuzz, tight_row 1077002 #1422: without the shift 242.3045832, one ulp of the constant (4.9e12) from the
// optimum 242.30375894970351 (private/analysis/t-0448-residue-main.md; exact arithmetic).
TEST(obj_shift_tight_row_1422) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0434_callback_case1422.mps");
  milp_test::ScopedEnv env("MILP_OBJ_SHIFT", nullptr);  // the default
  for (const bool presolve : {false, true}) {
    const SolveResult r = solve(m, quiet(presolve));
    CHECK(r.status == Status::Optimal);
    REQUIRE(r.has_solution);
    CHECK_NEAR(r.objective, 242.30375894970351, 1e-5);
    CHECK_NEAR(r.bound, 242.30375894970351, 1e-5);
    CHECK(m.violation(r.x).max() <= 1e-6);
  }
}

// The shift of one column: the bounds and the constant are moved, the matrix and the costs are not, and undo() gives
// the same bits back.
TEST(obj_shift_one_column) {
  const Shifted s = shift_of(cancelling());
  REQUIRE(s.shift.cols.size() == 1);
  CHECK(s.shift.cols[0].first == 0);
  const double at = s.shift.cols[0].second;
  CHECK(at == std::round(at));
  CHECK(s.after.col_lb[0] == s.before.col_lb[0] - at);
  CHECK(s.after.col_ub[0] == s.before.col_ub[0] - at);
  CHECK(s.after.row_lb[0] == s.before.row_lb[0] - at);
  CHECK(s.after.row_ub[0] == kInf);
  CHECK(s.after.offset == s.before.offset + 65536.0 * at);  // both exact
  CHECK(std::abs(s.after.offset) <= 1e-3 * std::abs(s.before.offset));
  CHECK(same(s.after.cost, s.before.cost));
  CHECK(same(s.after.A.value, s.before.A.value));
  std::vector<double> x = {187654321.5, 3.0};
  s.shift.to_shifted(x);
  CHECK(x[0] == 187654321.5 - at && x[1] == 3.0);
  s.shift.to_model(x);
  CHECK(x[0] == 187654321.5 && x[1] == 3.0);
  MipProblem p = s.after;
  s.shift.undo(p);
  CHECK(same(p.col_lb, s.before.col_lb) && same(p.col_ub, s.before.col_ub));
  CHECK(same(p.row_lb, s.before.row_lb) && same(p.row_ub, s.before.row_ub));
  CHECK(p.offset == s.before.offset);
}

// Each of the rule's conditions on its own keeps the problem as it is.
TEST(obj_shift_conditions) {
  const double lb = 187654321.25, c = 65536.0, k = -65536.0 * 187654321.0;
  auto shifted = [](const Model& m) { return shift_of(m).shift.active(); };
  CHECK(shifted(one_column(c, lb, 0.5, 1.0, k, lb + 2.5)));
  CHECK(!shifted(one_column(c, lb, lb, 1.0, k, lb + 2.5)));             // a wide box
  CHECK(!shifted(one_column(c, lb, kInf, 1.0, k, lb + 2.5)));           // no upper bound
  CHECK(!shifted(one_column(c, lb, 0.5, 1.0, 0.0, lb + 2.5)));          // no constant
  CHECK(!shifted(one_column(c, lb, 0.5, 1.0, -k, lb + 2.5)));           // of the other sign
  CHECK(!shifted(one_column(c, lb, 0.5, 1.0, 1.1 * k, lb + 2.5)));      // not the term's
  CHECK(!shifted(one_column(32.0, lb, 0.5, 1.0, -32.0 * lb, lb + 2.5)));  // a term of 6e9
  CHECK(shifted(one_column(64.0, lb, 0.5, 1.0, -64.0 * lb, lb + 2.5)));   // and one of 1.2e10
  CHECK(!shifted(one_column(1e7, 12345.25, 0.5, 1.0, -1.2345e11, 12345.25 + 2.5)));  // near 0
  // A row whose coefficient times the column's spacing at 1.9e8 (3e-8) is beyond what a point may lose.
  CHECK(!shifted(one_column(c, lb, 0.5, 64.0, k, 64.0 * lb + 2.5)));
}

// The same model with the column near 0 to begin with (nothing large in it) has the same optimum, with and without
// presolve, for both senses, from a start, and in the points handed to the incumbent callback.
TEST(obj_shift_solve) {
  for (const bool maximize : {false, true}) {
    for (const bool presolve : {false, true}) {
      Model m = cancelling();
      if (maximize) {
        m.sense = ObjSense::Maximize;
        m.obj_offset = -m.obj_offset;
        for (double& c : m.obj) c = -c;
      }
      // x >= lb and x + y >= lb + 2.5: y = 3 at x = lb (cost 65536 * 0.25 + 6), as x may rise by 0.5 only, at 65536.
      const double best = (maximize ? -1.0 : 1.0) * (65536.0 * 0.25 + 6.0);
      milp_test::ScopedEnv env("MILP_OBJ_SHIFT", nullptr);  // the default
      for (const bool start : {false, true}) {
        SolverParams prm = quiet(presolve);
        int calls = 0;
        double worst = 0.0;
        prm.on_incumbent = [&](const std::vector<double>& x, double, double) {
          ++calls;
          worst = std::max(worst, x.size() == 2 ? m.violation(x).max() : kInf);
          return false;
        };
        const SolveResult r = solve(m, prm, start ? std::vector<double>{187654321.5, 7.0} : std::vector<double>{});
        CHECK(r.status == Status::Optimal);
        REQUIRE(r.has_solution);
        CHECK_NEAR(r.objective, best, 1e-2);
        CHECK_NEAR(r.bound, best, 1e-2);
        REQUIRE(r.x.size() == 2);
        CHECK(m.violation(r.x).max() <= 1e-6);
        CHECK_NEAR(r.x[0], 187654321.25, 1e-6);
        CHECK_NEAR(r.x[1], 3.0, 1e-6);
        CHECK(calls >= 1);
        CHECK(worst <= 1e-6);
      }
    }
  }
}

// An integer column is shifted by an integer, fixed columns count as narrow, and several columns are shifted at once.
TEST(obj_shift_several_columns) {
  ModelBuilder b;
  const Index x = b.add_col("x", -4096.0, -900000003.0, -900000001.0, VarType::Integer);
  const Index f = b.add_col("f", 4096.0, 7000000.125, 7000000.125);
  const Index y = b.add_col("y", 1.0, 0.0, 5.0);
  const Index e = b.add_row("e", -893000000.0, -893000000.0);
  b.add_coef(e, x, 1.0);
  b.add_coef(e, f, 1.0);
  b.add_coef(e, y, 1.0);
  Model m = b.build();
  m.obj_offset = -(4096.0 * 900000000.0 + 4096.0 * 7000000.0);
  const Shifted s = shift_of(m);
  REQUIRE(s.shift.cols.size() == 2);
  CHECK(s.shift.cols[0].first == x && s.shift.cols[1].first == f);
  for (const auto& [j, at] : s.shift.cols) CHECK(at == std::round(at));
  CHECK(s.after.col_lb[x] == std::round(s.after.col_lb[x]) && s.after.col_ub[x] - s.after.col_lb[x] == 2.0);
  CHECK(s.after.col_lb[f] == s.after.col_ub[f]);
  CHECK(s.after.row_lb[e] == s.after.row_ub[e]);
  CHECK(std::abs(s.after.offset) < 1e7);
  milp_test::ScopedEnv env("MILP_OBJ_SHIFT", nullptr);  // the default
  const SolveResult r = solve(m, quiet(true));
  CHECK(r.status == Status::Optimal);
  REQUIRE(r.has_solution);
  // x + y = -900000000.125: x = -900000001 with y = 0.875.
  CHECK_NEAR(r.x[static_cast<size_t>(x)], -900000001.0, 0.0);
  CHECK_NEAR(r.x[static_cast<size_t>(y)], 0.875, 1e-6);
  CHECK_NEAR(r.objective, 4096.0 + 4096.0 * 0.125 + 0.875, 1e-2);
}

// to_model: each column goes to one of the two doubles around s + x', inside the bounds, so that the objective is
// nearer the shifted point's than with every column at its nearest double.
TEST(obj_shift_rounding_keeps_objective) {
  std::mt19937_64 rng(4284);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  int seen = 0, better = 0;
  double sum_near = 0.0, sum = 0.0;
  for (int rep = 0; rep < 300; ++rep) {
    const int n = 1 + rep % 5;
    ModelBuilder b;
    std::vector<double> c, lb;
    ExactSum k(0.0);
    for (int j = 0; j < n; ++j) {
      c.push_back((rng() % 2 ? 1.0 : -1.0) * (200.0 + 5000.0 * std::abs(u(rng))));
      lb.push_back((rng() % 2 ? 1.0 : -1.0) * (1e8 + 5e8 * std::abs(u(rng))));
      b.add_col("x" + std::to_string(j), c.back(), lb.back(), lb.back() + 1.0);
      k.add_product(-c.back(), lb.back());
    }
    Model m = b.build();
    m.obj_offset = k.value();
    const Shifted s = shift_of(m);
    if (!s.shift.active()) continue;  // the constant is small by chance
    REQUIRE(s.shift.cols.size() == static_cast<size_t>(n));
    ++seen;
    std::vector<double> at;
    for (size_t j = 0; j < static_cast<size_t>(n); ++j) {
      const double lo = s.after.col_lb[j], hi = s.after.col_ub[j];
      // At the upper bound now and then: the farther double may be outside.
      at.push_back(rng() % 6 == 0 ? hi : std::min(hi, lo + (hi - lo) * std::abs(u(rng))));
    }
    std::vector<double> near = at, x = at;
    s.shift.to_model(near, true);
    s.shift.to_model(x);
    ExactSum e_near(0.0), e(0.0);  // the objectives less the shifted point's
    for (size_t j = 0; j < static_cast<size_t>(n); ++j) {
      const double by = s.shift.cols[j].second;
      CHECK(near[j] == at[j] + by);
      CHECK(x[j] >= s.before.col_lb[j] && x[j] <= s.before.col_ub[j]);
      CHECK(x[j] == near[j] || std::nextafter(x[j], near[j]) == near[j]);
      for (auto& [sum_of, v] : {std::pair<ExactSum*, double>{&e_near, near[j]}, {&e, x[j]}}) {
        sum_of->add_product(c[j], v);
        sum_of->add_product(-c[j], at[j]);
        sum_of->add_product(-c[j], by);
      }
    }
    const double err = std::abs(e.value()), err_near = std::abs(e_near.value());
    CHECK(err <= err_near * (1.0 + 1e-9));
    if (n == 1) CHECK(err == err_near);  // one column's nearest double is its best
    better += err < err_near;
    sum += err, sum_near += err_near;
  }
  CHECK(seen >= 200);
  CHECK(better >= 50);
  CHECK(sum < 0.7 * sum_near);
}

// Random problems. Where there is a shift: every row side is the old one moved by the columns' terms to 1e-9, in
// error-free arithmetic, bounds are exact, and undo() restores the bits. Sides of 1e9 (a spacing of 1e-7) need the
// choice among the integers near the bound; with sixteen rows that round like that there is hardly ever one.
TEST(obj_shift_random_rows) {
  std::mt19937_64 rng(450);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  int shifted = 0, moved = 0, refused = 0;
  for (int rep = 0; rep < 200; ++rep) {
    const int rows = rep % 4 == 3 ? 16 : 1 + static_cast<int>(rng() % 2);
    ModelBuilder b;
    const double at = (rng() % 2 ? 1.0 : -1.0) * (1e8 + 1e8 * std::abs(u(rng)));
    const double c = 30000.0 * u(rng);
    if (std::abs(c) < 100.0) continue;
    const Index x = b.add_col("x", c, at, at + 1e-3);
    const Index y = b.add_col("y", u(rng), 0.0, kInf);
    std::vector<double> coef;
    for (int i = 0; i < rows; ++i) {
      const double a = 3.0 * u(rng);
      coef.push_back(a);
      const double side = -a * at * (1.0 + std::abs(u(rng)));  // far from a * at: the moved side is of its size
      const Index r = b.add_row("r" + std::to_string(i), i % 3 == 1 ? -kInf : side, i % 3 == 0 ? kInf : side);
      b.add_coef(r, x, a);
      b.add_coef(r, y, i % 3 == 1 ? -1.0 : 1.0);
    }
    Model m = b.build();
    m.obj_offset = -c * at + u(rng);
    const Shifted s = shift_of(m);
    if (!s.shift.active()) {
      ++refused;
      CHECK(same(s.after.row_lb, s.before.row_lb) && same(s.after.row_ub, s.before.row_ub));
      CHECK(same(s.after.col_lb, s.before.col_lb) && same(s.after.col_ub, s.before.col_ub));
      CHECK(s.after.offset == s.before.offset);
      continue;
    }
    ++shifted;
    const double by = s.shift.cols[0].second;
    moved += by != std::round(at > 0.0 ? at : at + 1e-3);
    CHECK(s.after.col_lb[x] + by == s.before.col_lb[x] && s.after.col_ub[x] + by == s.before.col_ub[x]);
    for (int i = 0; i < rows; ++i) {
      for (const bool upper : {false, true}) {
        const double before = (upper ? s.before.row_ub : s.before.row_lb)[static_cast<size_t>(i)];
        const double after = (upper ? s.after.row_ub : s.after.row_lb)[static_cast<size_t>(i)];
        if (!is_finite(before)) {
          CHECK(after == before);
          continue;
        }
        ExactSum d(before);
        d.add_product(-coef[static_cast<size_t>(i)], by);
        d.add(-after);
        CHECK(std::abs(d.value()) <= 1e-9);
      }
    }
    MipProblem p = s.after;
    s.shift.undo(p);
    CHECK(same(p.row_lb, s.before.row_lb) && same(p.row_ub, s.before.row_ub));
    CHECK(same(p.col_lb, s.before.col_lb) && same(p.col_ub, s.before.col_ub));
    CHECK(p.offset == s.before.offset);
  }
  CHECK(shifted >= 50);
  CHECK(moved >= 20);
  CHECK(refused >= 20);
}

// The optimum x = 187654321 + f / 3 falls between two doubles. Where it is rounded down, the point is better than the
// optimum the search proved (by up to 65536 * 2^-26, 1e-3), and the Bound does not exclude it.
TEST(obj_shift_bound_allows_rounded_point) {
  milp_test::ScopedEnv env("MILP_OBJ_SHIFT", nullptr);  // the default
  const double m = 187654321.0;
  int below = 0;
  for (int k = 1; k <= 9; ++k) {
    const double side = 3.0 * m + 10.0 + 0.1 * k;  // y = 10
    const Model model = one_column(65536.0, m, 1.0, 3.0, -65536.0 * m, side);
    REQUIRE(shift_of(model).shift.active());
    const double optimum = 65536.0 * (side - 3.0 * m - 10.0) / 3.0 + 20.0;
    for (const bool presolve : {false, true}) {
      const SolveResult r = solve(model, quiet(presolve));
      CHECK(r.status == Status::Optimal);
      REQUIRE(r.has_solution);
      CHECK_NEAR(r.objective, optimum, 1e-3);
      CHECK(r.bound <= r.objective + 1e-9);
      below += r.objective < optimum - 1e-5;
    }
  }
  CHECK(below >= 4);
}

// On by default; with 0 the problem is the model's own.
TEST(obj_shift_off) {
  milp_test::ScopedEnv env("MILP_OBJ_SHIFT", nullptr);
  CHECK(objective_shift_enabled());
  env.set("MILP_OBJ_SHIFT", "0");
  CHECK(!objective_shift_enabled());
  const SolveResult r = solve(cancelling(), quiet(true));
  CHECK(r.status == Status::Optimal);
  REQUIRE(r.has_solution);
  CHECK_NEAR(r.x[1], 3.0, 1e-6);
}
