// MILP_FIXED_SIDE_EXACT (T-0683; off): what fixed columns contribute to a row's side, with its rounding error known
// (presolve/fixed_sides.hpp): the fold before presolve and the search, and presolve's own fixings.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/presolve/fixed_sides.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

constexpr double kX = 1073742784.0;  // 2^30 + 960
const double kUnit30 = std::ldexp(1.0, -30);

struct Family {
  int pairs = 12;
  bool ge = false;       // the row negated, as a >= row
  bool integer = false;  // z a general integer in [0, 5], else binary
  bool up = false;       // the coefficient 10 - 2^-30: the exact sum is negative and z = 0 holds
  int free_by = 0;       // the columns fixed by singleton rows instead of by their bounds, which allow this much more
  double side = 0.0;     // the row's side (negated with it)
  bool alone = false;    // z is not in the row: all its columns are fixed
};

// Case C of the review of 2026-12-18 (12 pairs): min z with sum_k (10 + 2^-30) x_k - 10737427841 y_k - z <= 0, every
// x_k = 2^30 + 960 and y_k = 1. Each pair is 960 / 2^30 = 8.9e-7 exactly, and 0 in doubles.
Model family(const Family& f) {
  ModelBuilder b;
  const double s = f.ge ? -1.0 : 1.0;
  const double a = f.up ? 10.0 - kUnit30 : 10.0 + kUnit30, c = f.up ? 10737427839.0 : 10737427841.0;
  const Index r = f.ge ? b.add_row("r", -f.side, kInf) : b.add_row("r", -kInf, f.side);
  for (int k = 0; k < f.pairs; ++k) {
    const std::string n = std::to_string(k);
    const Index x = b.add_col("x" + n, 0.0, kX, kX + f.free_by, VarType::Integer);
    const Index y = b.add_col("y" + n, 0.0, 1.0, 1.0 + f.free_by, VarType::Integer);
    b.add_coef(r, x, s * a);
    b.add_coef(r, y, -s * c);
    if (f.free_by > 0) {
      b.add_coef(b.add_row("sx" + n, -kInf, kX), x, 1.0);
      b.add_coef(b.add_row("sy" + n, -kInf, 1.0), y, 1.0);
    }
  }
  const Index z = f.integer ? b.add_col("z", 1.0, 0.0, 5.0, VarType::Integer) : b.add_col("z", 1.0, 0.0, 1.0, VarType::Binary);
  if (!f.alone) b.add_coef(r, z, -s);
  return b.build();
}

// The optimum in exact arithmetic, every row and bound without tolerance.
double exact_optimum(const Model& m) {
  const milp_test::ExactOptimum o = milp_test::ExactEnumeration(m).run();
  REQUIRE(o.why.empty());
  return o.high;
}

// m with each fixed continuous column in units of a power of two in which its value is an integer, and integer: the same
// rows exactly, and a column that ExactEnumeration can list.
Model fixed_as_integers(Model m) {
  for (Index j = 0; j < m.num_cols(); ++j) {
    const size_t k = static_cast<size_t>(j);
    if (m.col_type[k] != VarType::Continuous || m.col_lb[k] != m.col_ub[k]) continue;
    double unit = 1.0;
    while (m.col_lb[k] / unit != std::round(m.col_lb[k] / unit)) unit *= 0.5;
    m.col_lb[k] /= unit, m.col_ub[k] /= unit;
    m.obj[k] *= unit;
    for (Index q = m.A.begin(j); q < m.A.end(j); ++q) m.A.value[static_cast<size_t>(q)] *= unit;
    m.col_type[k] = VarType::Integer;
  }
  return m;
}

SolverParams quiet(bool presolve, int threads = 1, bool deterministic = true) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = deterministic;
  p.presolve = presolve;
  p.time_limit = 30.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

MipProblem problem_of(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

bool same_rows(const MipProblem& a, const MipProblem& b) {
  return same(a.row_lb, b.row_lb) && same(a.row_ub, b.row_ub) && a.A.start == b.A.start && a.A.index == b.A.index &&
         same(a.A.value, b.A.value);
}

// z after a presolve that decides everything; -1: it does not, or it calls the problem infeasible.
double presolved_z(const Model& m, bool on, PresolveStats* stats = nullptr) {
  PresolveOptions o;
  o.fixed_side_exact = on;
  Presolver pre;
  const PresolveStatus st = pre.run(problem_of(m), o, Logger(0));
  if (stats) *stats = pre.stats();
  if (st != PresolveStatus::Reduced || pre.reduced().num_cols() != 0) return -1.0;
  return pre.postsolve({}).back();
}

}  // namespace

TEST(fixed_side_exact_family) {
  // The whole solve, with and without presolve, on 1 and 4 threads, in both modes.
  const milp_test::ScopedEnv on("MILP_FIXED_SIDE_EXACT", "1");
  for (const int pairs : {6, 12, 17, 24}) {
    for (int k = 0; k < 8; ++k) {
      Family f;
      f.pairs = pairs, f.ge = k & 1, f.integer = k & 2, f.up = k & 4;
      const Model m = family(f);
      const double opt = exact_optimum(m);
      CHECK_EQ(opt, f.up ? 0.0 : 1.0);
      for (int s = 0; s < 8; ++s) {
        const SolveResult r = solve(m, quiet(s & 1, s & 2 ? 4 : 1, s & 4));
        if (!CHECK(r.status == Status::Optimal && r.has_solution && r.objective == opt)) {
          std::printf("  %d pairs, variant %d, setting %d: %s %g for %g\n", pairs, k, s, to_string(r.status), r.objective, opt);
        }
      }
    }
  }
}

TEST(fixed_side_exact_other_way) {
  // The sides where the plain sum, 0, is the one that misses: an exact sum of -1.07e-5 at its own side or twice as far
  // inside, where z = 0 holds (at default settings the answer was NUMERIC with z = 1). And rows of fixed columns only,
  // which the exact sum decides: at their side, or 1.07e-5 and 5.4e-6 beyond it, more than the tolerance.
  const milp_test::ScopedEnv on("MILP_FIXED_SIDE_EXACT", "1");
  const double part = 12.0 * 960.0 * kUnit30;  // exact
  struct Case {
    bool up, alone;
    double side, opt;
  };
  for (const Case& c : {Case{true, false, -part, 0.0}, Case{true, false, -0.5 * part, 0.0}, Case{true, true, -part, 0.0},
                        Case{false, true, part, 0.0}, Case{false, true, 0.0, kInf}, Case{true, true, -1.5 * part, kInf}}) {
    for (const bool ge : {false, true}) {
      Family f;
      f.up = c.up, f.alone = c.alone, f.side = c.side, f.ge = ge;
      const Model m = family(f);
      CHECK_EQ(exact_optimum(m), c.opt);
      for (int s = 0; s < 4; ++s) {
        const SolveResult r = solve(m, quiet(s & 1, 1, s & 2));
        if (!CHECK(c.opt == kInf ? r.status == Status::Infeasible
                                 : r.status == Status::Optimal && r.has_solution && r.objective == c.opt)) {
          std::printf("  up %d, alone %d, side %g, ge %d, setting %d: %s %g for %g\n", c.up, c.alone, c.side, ge, s,
                      to_string(r.status), r.objective, c.opt);
        }
      }
    }
  }
}

TEST(fixed_side_exact_presolve_alone) {
  // Presolve's own fixings, without the fold before it: the columns fixed by their bounds, and by rows of the model
  // in its first round. Off, z = 0 comes out; on, the exact optimum.
  for (int k = 0; k < 16; ++k) {
    Family f;
    f.ge = k & 1, f.integer = k & 2, f.up = k & 4, f.free_by = k & 8 ? 3 : 0;
    const Model m = family(f);
    const double opt = exact_optimum(m);
    PresolveStats st;
    CHECK_EQ(presolved_z(m, true, &st), opt);
    CHECK(st.fixed_side_moved >= 1 && st.fixed_side_carry >= 1);
    CHECK_EQ(presolved_z(m, false, &st), 0.0);
    CHECK(st.fixed_side_moved == 0 && st.fixed_side_moved_rel == 0 && st.fixed_side_carry == 0 &&
          st.fixed_side_early == 0);
  }
}

TEST(fixed_side_exact_presolve_fixes) {
  // The whole solve where only presolve fixes the columns: nothing for the fold, the rows' sides are fix_col's.
  const milp_test::ScopedEnv on("MILP_FIXED_SIDE_EXACT", "1");
  Family f;
  f.free_by = 3;
  const Model m = family(f);
  MipProblem p = problem_of(m);
  CHECK(!fixed_columns_round(p) && !fold_fixed_columns(p, Logger(0)).active());
  const FixedSideCounts before = fixed_side_counts();
  const SolveResult r = solve(m, quiet(true));
  const FixedSideCounts after = fixed_side_counts();
  CHECK(r.status == Status::Optimal && r.objective == exact_optimum(m));
  CHECK(after.moved > before.moved && after.carries > before.carries);
}

TEST(fixed_side_exact_keeps_a_continuous_value_s_rounding) {
  // Scaled fuzz substitution 1077001 #621 (the residue): a row gives x6 the lower bound 66130782.409483545, its upper
  // bound, and presolve fixes it there; the model has a point, with 1.2e-10 of room in x6, less than a double's spacing
  // there (1.5e-8). With all of the row's carry replaced, its exact side at that value left x7 <= -0.750000001095 for
  // the -0.75 of an equation: INFEASIBLE. Reference 4.75 (a maximisation), the same within the tolerance.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0683_substitution621.mps");
  for (const char* value : {"0", "1"}) {
    const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", value);
    for (int s = 0; s < 8; ++s) {
      const SolveResult r = solve(m, quiet(s & 1, s & 2 ? 4 : 1, s & 4));
      if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective - 4.75) <= 2e-6 * 4.75)) {
        std::printf("  switch %s, setting %d: %s %.12g\n", value, s, to_string(r.status), r.objective);
      }
    }
  }
}

TEST(fixed_side_exact_no_side_in_by_a_continuous_value_s_rounding) {
  // T-0706's chain 1742, and the same with a larger c: max x / 512 - 700 y with r1: x <= 4626677542.875 / 1.53125, r2:
  // 3.0625 x + c v >= 9253355085.75 (twice r1's side) and r0: v <= y, y binary. With x at r1's bound exactly, v = y = 0
  // holds every row. The bound is stored 2.2e-7 low, and presolve fixed x there: the exact side of what is left was
  // c v >= 6.9e-7 for c v >= 0, and y = 1 the answer. The smallest c needs MILP_FORCING_EXACT too, without which a
  // forcing row decides it, wrongly.
  const double opt = -4626677542.875 / 1.53125 / 512.0;
  CHECK(4626677542.875 * 2.0 == 9253355085.75 && 1.53125 * 2.0 == 3.0625);
  for (const double c : {std::ldexp(1.0, -20), std::ldexp(1.0, -16), std::ldexp(1.0, -13), std::ldexp(1.0, -10)}) {
    for (const bool ge : {false, true}) {
      ModelBuilder b;
      const Index x = b.add_col("x", -1.0 / 512.0, 0.0, kInf);
      const Index y = b.add_col("y", 700.0, 0.0, 1.0, VarType::Binary), v = b.add_col("v", 0.0, 0.0, kInf);
      const Index r0 = b.add_row("r0", -kInf, 0.0), r1 = b.add_row("r1", -kInf, 4626677542.875);
      const double s = ge ? 1.0 : -1.0;
      const Index r2 = ge ? b.add_row("r2", 9253355085.75, kInf) : b.add_row("r2", -kInf, -9253355085.75);
      b.add_coef(r0, y, -1.0), b.add_coef(r0, v, 1.0);
      b.add_coef(r1, x, 1.53125);
      b.add_coef(r2, x, s * 3.0625), b.add_coef(r2, v, s * c);
      const Model m = b.build();
      const milp_test::ScopedEnv forcing("MILP_FORCING_EXACT", "1");
      for (const char* value : {"0", "1"}) {
        const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", value);
        for (int k = 0; k < 8; ++k) {
          const SolveResult r = solve(m, quiet(k & 1, k & 2 ? 4 : 1, k & 4));
          if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective - opt) <= 1e-6 * std::abs(opt))) {
            std::printf("  c %g, ge %d, switch %s, setting %d: %s %.12g for %.12g\n", c, ge, value, k, to_string(r.status),
                        r.objective, opt);
          }
        }
      }
    }
  }
}

TEST(fixed_side_exact_restart_start) {
  // Scaled fuzz scaled_near_parallel 6831002 #9532: after a restart the search without presolve folds two rows, and its
  // start, the incumbent, misses a row with terms of 3e13 by 1.2e-7 exactly and by 2.0e-4 in its plain sum. Dropped by
  // the plain sum, it left a search that found no point (NODE_LIMIT; 144228 nodes in 60 s). Reference -19.5663505417.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0683_near_parallel9532.mps");
  for (const char* value : {"0", "1"}) {
    const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", value);
    for (const bool presolve : {true, false}) {
      SolverParams p = quiet(presolve, 1, true);
      p.node_limit = 2000;
      const SolveResult r = solve(m, p);
      if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective + 19.5663505417) <= 4e-5)) {
        std::printf("  switch %s, presolve %d: %s %.12g\n", value, presolve, to_string(r.status), r.objective);
      }
    }
  }
}

TEST(fixed_side_exact_fixed_value_returned) {
  // Scaled fuzz scaled_random 6832003 #5164: x5, fixed at -3, has the coefficient -6.0e5 in a folded row. The LP left
  // it at -3.0000003, within the bound tolerance, and the row with its entry back missed by 0.18. At -3 exactly link9
  // misses by 1.8e-5 whatever the rest (its integers exact); the solve without the fold holds every row.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0683_random5164.mps");
  const MipProblem p = problem_of(m);
  for (const char* value : {"0", "1"}) {
    const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", value);
    for (int s = 0; s < 8; ++s) {
      const SolveResult r = solve(m, quiet(s & 1, s & 2 ? 4 : 1, s & 4));
      const double miss = r.has_solution ? p.max_violation_exact(r.x, 0.0) : kInf;
      if (!CHECK(r.status == Status::Optimal && std::abs(r.objective + 3.237875) <= 1e-5 && miss <= 1e-6)) {
        std::printf("  switch %s, setting %d: %s %.12g, a miss of %.3g\n", value, s, to_string(r.status), r.objective, miss);
      }
    }
  }
}

TEST(fixed_side_exact_keeps_the_side_on_record) {
  // Scaled fuzz scaled_covering 6834001 #4239, its optimum 42 at a point that holds every row (exact miss 0). A
  // tightened coefficient rounded row 3's side in by 1.6e-7, which MILP_FIX_SIDE_EXACT gives back at the next fixing.
  // Measured from the first fixing only, the side went in again, 5.4e-8 past the point, and with these three options
  // what was left of the row (entries of 5e-8) made the search end NUMERIC.
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0683_covering4239.mps");
  for (const char* value : {"0", "1"}) {
    const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", value);
    for (const bool mixed : {false, true}) {
      const milp_test::ScopedEnv carry("MILP_LIFT_CARRY", mixed ? "0" : "1");
      const milp_test::ScopedEnv unit("MILP_UNIT_ROWS", mixed ? "1" : "0");
      const milp_test::ScopedEnv group("MILP_GROUP_TOL", mixed ? "0" : "1");
      const SolveResult r = solve(m, quiet(true, 1, true));
      if (!CHECK(r.status == Status::Optimal && std::abs(r.objective - 42.0) < 1e-6)) {
        std::printf("  switch %s, mixed %d: %s %.12g\n", value, mixed, to_string(r.status), r.objective);
      }
    }
  }
}

TEST(fixed_side_exact_unfolded_verdict) {
  // Scaled fuzz scaled_random 6833003. The fold takes a fixed continuous column out of one row, and its value is free
  // within the bound tolerance in the others. #6200: at best a row misses by 2.9e-6 (exact); the fold's answer, -12, did,
  // and the solve without it finds the model infeasible. #9016: link8 is 5.6e-6 off with x3 at its value, INFEASIBLE to
  // the fold, and holds within 1e-6 with x3 8.2e-8 from it; the model is unbounded then. 6835003 #375: the same with an
  // integer column folded; r2 is 1.1e-7 off with x0 at its bound.
  const std::pair<const char*, Status> cases[] = {{"t0683_random6200.mps", Status::Infeasible},
                                                  {"t0683_random9016.mps", Status::Unbounded},
                                                  {"t0683_random375.mps", Status::Unbounded}};
  for (const auto& [file, status] : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + file);
    for (const char* value : {"0", "1"}) {
      const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", value);
      for (int s = 0; s < 8; ++s) {
        const SolveResult r = solve(m, quiet(s & 1, s & 2 ? 4 : 1, s & 4));
        if (!CHECK(r.status == status)) {
          std::printf("  %s, switch %s, setting %d: %s %.12g\n", file, value, s, to_string(r.status), r.objective);
        }
      }
    }
  }
}

TEST(fixed_side_exact_restore_values) {
  // r0: (6e8 + 2^-20) f + x + y <= 1 - 1.8e9 is folded; r1: f + y >= -3 is not (nothing rounds).
  ModelBuilder b;
  const Index f = b.add_col("f", 0.0, -3.0, -3.0), x = b.add_col("x", -1.0, 0.0, 5.0), y = b.add_col("y", 1.0, 0.0, 5.0);
  const Index r0 = b.add_row("r0", -kInf, 1.0 - 1.8e9), r1 = b.add_row("r1", -3.0, kInf);
  b.add_coef(r0, f, 6e8 + kUnit30 * 1024), b.add_coef(r0, x, 1.0), b.add_coef(r0, y, 1.0);
  b.add_coef(r1, f, 1.0), b.add_coef(r1, y, 1.0);
  const Model m = b.build();
  const MipProblem before = problem_of(m);
  MipProblem p = before;
  const FixedColumnFold fold = fold_fixed_columns(p, Logger(0));
  REQUIRE(fold.active());
  CHECK(fold.rows.size() == 1 && fold.rows[0].i == r0 && fold.cols == std::vector<Index>{f});
  fold.undo(p, before.A);
  CHECK(same_rows(p, before));
  // Off its value by what the bound tolerance allows: back on it, and r0 holds again.
  std::vector<double> z = {-3.0 + 1e-7, 1.0, 0.0};
  CHECK(p.max_violation_exact(z, 0.0) > 50.0);
  CHECK(fold.restore_values(p, z));
  CHECK(z[0] == -3.0 && z[1] == 1.0 && z[2] == 0.0 && p.max_violation_exact(z, 0.0) <= 1e-5);
  CHECK(!fold.restore_values(p, z));  // nothing to move
  // Where a row misses by more with the value than without it, the point stays.
  std::vector<double> w = {-3.0 - 1e-7, 1.0 + 60.0, 0.0};
  const std::vector<double> given = w;
  CHECK(!fold.restore_values(p, w) && w == given);
}

TEST(fixed_side_exact_start) {
  // A start with z = 0 misses the row by 1.07e-5, which its plain sum does not show.
  const milp_test::ScopedEnv on("MILP_FIXED_SIDE_EXACT", "1");
  const Model m = family({});
  std::vector<double> start(static_cast<size_t>(m.num_cols()), 1.0);
  for (size_t k = 0; k + 1 < start.size(); k += 2) start[k] = kX;
  start.back() = 0.0;
  CHECK_EQ(problem_of(m).max_violation(start), 0.0);
  for (const bool presolve : {true, false}) {
    const SolveResult r = solve(m, quiet(presolve), start);
    CHECK(r.status == Status::Optimal && r.has_solution && r.objective == 1.0);
  }
}

TEST(fixed_side_exact_fold) {
  // Random rows with fixed columns over ten magnitudes, the sides near the fixed part: the folded sides against an
  // exact sum. Never more than 1e-9 inside the exact side, and the nearest double or the one outside it.
  std::mt19937 rng(683);
  auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
  int folded = 0, kept = 0;
  for (int it = 0; it < 400; ++it) {
    ModelBuilder b;
    const int n = 2 + static_cast<int>(rng() % 12);
    const double size = std::pow(10.0, uni(-2.0, 6.0));
    std::vector<double> a, v;
    double plain = 0.0;
    for (int k = 0; k < n; ++k) {
      a.push_back(uni(-size, size)), v.push_back(std::round(uni(-size, size)) + (k % 3 ? 0.0 : 0.5));
      plain += a.back() * v.back();
    }
    const int kind = it % 4;  // <=, >=, a range, an equation
    const double lo = kind == 0 ? -kInf : plain + uni(-5.0, 5.0);
    const double up = kind == 1 ? kInf : kind == 3 ? lo : kind == 2 ? lo + uni(0.0, 3.0) : plain + uni(-5.0, 5.0);
    const Index r = b.add_row("r", lo, up), other = b.add_row("other", -kInf, 7.0);
    const Index x = b.add_col("x", 1.0, -kInf, kInf);
    b.add_coef(r, x, 1.0), b.add_coef(other, x, 2.0);
    for (int k = 0; k < n; ++k) {
      const Index j = b.add_col("f" + std::to_string(k), 0.0, v[static_cast<size_t>(k)], v[static_cast<size_t>(k)]);
      b.add_coef(r, j, a[static_cast<size_t>(k)]);
    }
    const Model m = b.build();
    const MipProblem before = problem_of(m);
    MipProblem p = before;
    const FixedColumnFold fold = fold_fixed_columns(p, Logger(0));
    CHECK_EQ(fixed_columns_round(before), fold.active());
    if (!fold.active()) {
      ++kept;
      CHECK(same_rows(p, before));
      continue;
    }
    ++folded;
    CHECK(fold.rows.size() == 1 && fold.rows[0].i == 0);
    CHECK(p.A.nnz() == 2 && p.row_lb[1] == before.row_lb[1] && p.row_ub[1] == before.row_ub[1]);
    for (const bool lower : {true, false}) {
      const double s = lower ? lo : up, t = lower ? p.row_lb[0] : p.row_ub[0];
      if (!is_finite(s)) {
        CHECK_EQ(t, s);
        continue;
      }
      milp_test::ExactSum miss;  // the stored side less the exact one
      miss.add(t), miss.add(-s);
      for (size_t k = 0; k < a.size(); ++k) miss.add(a[k], v[k]);
      const double d = lower ? miss.value() : -miss.value();  // > 0: inside
      const double ulp = std::nextafter(std::abs(t), kInf) - std::abs(t);
      if (kind == 3) {
        CHECK(std::abs(d) <= 0.5 * ulp * (1.0 + 1e-9));
      } else {
        CHECK(d <= 1e-9 && d >= -ulp);
      }
    }
    if (kind == 3) CHECK_EQ(p.row_lb[0], p.row_ub[0]);
    CHECK(p.row_lb[0] <= p.row_ub[0]);
    fold.undo(p, m.A);
    CHECK(same_rows(p, before));
  }
  CHECK(folded > 100 && kept > 100);
}

TEST(fixed_side_exact_presolve_sides) {
  // The same rows through presolve's fix_col, with two free integer columns left in the row: the reduced row's sides
  // against the exact ones, and those of a row that nothing rounds by 1e-9 as with the switch off.
  std::mt19937 rng(6830);
  auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
  int moved = 0, kept = 0;
  for (int it = 0; it < 400; ++it) {
    const int n = 2 + static_cast<int>(rng() % 12);
    const double size = std::pow(10.0, uni(-2.0, 6.0));
    std::vector<double> a, v;
    double plain = 0.0;
    for (int k = 0; k < n; ++k) {
      a.push_back(uni(-size, size)), v.push_back(std::round(uni(-size, size)) + 1e7);
      plain += a.back() * v.back();
    }
    ModelBuilder b;
    const double up = plain + uni(2.0, 9.0);
    const Index r = b.add_row("r", -kInf, up);
    const Index x = b.add_col("x", -1.0, 0.0, 20.0, VarType::Integer), y = b.add_col("y", -1.0, 0.0, 20.0, VarType::Integer);
    b.add_coef(r, x, 1.3), b.add_coef(r, y, 1.7);
    for (int k = 0; k < n; ++k) {
      const Index j = b.add_col("f" + std::to_string(k), 0.0, v[static_cast<size_t>(k)], v[static_cast<size_t>(k)], VarType::Integer);
      b.add_coef(r, j, a[static_cast<size_t>(k)]);
    }
    const MipProblem p = problem_of(b.build());
    PresolveOptions o;
    o.bound_tightening = o.coef_tightening = o.probing = o.aggregation = o.substitution = false;
    o.dual_fixing = o.dominated_cols = o.parallel_cols = o.int_divisors = false;
    o.fix_side_exact = it % 2 == 0;
    Presolver off, on;
    const PresolveStatus s0 = off.run(p, o, Logger(0));
    o.fixed_side_exact = 1;
    const PresolveStatus s1 = on.run(p, o, Logger(0));
    REQUIRE(s0 == PresolveStatus::Reduced && s1 == PresolveStatus::Reduced);
    if (on.reduced().num_rows() != 1 || off.reduced().num_rows() != 1) continue;
    const double t = on.reduced().row_ub[0];
    milp_test::ExactSum miss;
    miss.add(t), miss.add(-up);
    for (size_t k = 0; k < a.size(); ++k) miss.add(a[k], v[k]);
    const double ulp = std::nextafter(std::abs(t), kInf) - std::abs(t);
    CHECK(miss.value() >= -1e-9 && miss.value() <= std::max(1e-9, ulp));
    if (on.stats().fixed_side_moved == 0) {
      ++kept;
      CHECK_EQ(t, off.reduced().row_ub[0]);
    } else {
      ++moved;
    }
  }
  CHECK(moved > 100 && kept > 50);
}

TEST(fixed_side_exact_duals) {
  // The duals are those of the model's rows, with the fixed columns back in them: min 3 z with z >= the fixed part.
  const milp_test::ScopedEnv on("MILP_FIXED_SIDE_EXACT", "1");
  ModelBuilder b;
  const Index r = b.add_row("r", 0.0, kInf);
  const Index z = b.add_col("z", 3.0, 0.0, 10.0);
  b.add_coef(r, z, 1.0);
  for (int k = 0; k < 12; ++k) {
    b.add_coef(r, b.add_col("x" + std::to_string(k), 0.0, kX, kX), -(10.0 + kUnit30));
    b.add_coef(r, b.add_col("y" + std::to_string(k), 0.0, 1.0, 1.0), 10737427841.0);
  }
  const Model m = b.build();
  for (const bool presolve : {true, false}) {
    SolverParams p = quiet(presolve);
    p.duals = 1;
    const SolveResult s = solve(m, p);
    REQUIRE(s.status == Status::Optimal && s.has_solution);
    CHECK_NEAR(s.objective, 3.0 * 12.0 * 960.0 * kUnit30, 3e-6);
    if (!CHECK(s.has_duals && s.row_dual.size() == 1 && s.reduced_cost.size() == 25)) continue;
    CHECK_NEAR(s.row_dual[0], 3.0, 1e-9);
    for (Index j = 0; j < m.num_cols(); ++j) {  // c - A'y, the fixed columns' entries included
      double d = m.obj[static_cast<size_t>(j)];
      for (Index q = m.A.begin(j); q < m.A.end(j); ++q) d -= m.A.value[q] * s.row_dual[0];
      CHECK_NEAR(s.reduced_cost[static_cast<size_t>(j)], d, 1e-9 * std::max(1.0, std::abs(d)));
    }
  }
}

TEST(fixed_side_exact_counts) {
  // The counts cover the solve, and stay zero where the fixed columns do not round by 1e-9: the sides are the same.
  ModelBuilder b;
  const Index r = b.add_row("r", -kInf, 10.0);
  for (int j = 0; j < 6; ++j) {
    const double v = 1.0 + 0.1 * j;
    b.add_coef(r, j < 3 ? b.add_col("f" + std::to_string(j), 1.0, v, v) : b.add_col("i" + std::to_string(j), -v, 0.0, 4.0, VarType::Integer),
               1.1 + 0.3 * j);
  }
  const Model small = b.build();
  SolveResult s[2];
  for (const int on : {0, 1}) {
    const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", on ? "1" : "0");
    const FixedSideCounts c0 = fixed_side_counts();
    s[on] = solve(small, quiet(true));
    const FixedSideCounts c1 = fixed_side_counts();
    CHECK(c1.folded == c0.folded && c1.moved == c0.moved && c1.moved_rel == c0.moved_rel &&
          c1.carries == c0.carries && c1.early == c0.early);
  }
  CHECK(s[0].status == Status::Optimal && s[0].objective == s[1].objective && same(s[0].x, s[1].x));
  const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", "1");
  const FixedSideCounts c0 = fixed_side_counts();
  solve(family({}), quiet(true));
  const FixedSideCounts c1 = fixed_side_counts();
  CHECK(c1.folded > c0.folded && c1.folded_rel > c0.folded_rel);
}

// MILP_FIXED_SIDE_EXACT=2 (T-0724): the error a side may keep is scaled by the row's least unfixed coefficient.

TEST(fixed_side_scaled_cases) {
  // T-0720's models of 1 to 4 rows with fixed terms near 5e6 and 3e7 and unfixed coefficients near 1e-5: a side 4.7e-10
  // to 9.4e-10 off, which value 1 lets stand, gave -14.9997 for -15, -16.9972 for -17, -5.99902 for -6.0000076 and (the
  // last) INFEASIBLE for -3. In the other two the fixed terms' own sum is exact and only presolve's, term by term from
  // the side, rounds: INFEASIBLE for -7, and -50.9993 for -51, at value 1 too.
  for (const char* name : {"sub11524", "sub14376", "red14376", "sub11445", "sub1993", "sub10434"}) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0724_" + name + ".mps");
    const double opt = exact_optimum(fixed_as_integers(m));
    const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", "2");
    for (int s = 0; s < 8; ++s) {
      const FixedSideCounts c0 = fixed_side_counts();
      const SolveResult r = solve(m, quiet(s & 1, s & 2 ? 4 : 1, s & 4));
      if (!CHECK(r.status == Status::Optimal && r.has_solution && std::abs(r.objective - opt) <= 1e-6 * std::abs(opt))) {
        std::printf("  %s, setting %d: %s %.12g for %.12g\n", name, s, to_string(r.status), r.objective, opt);
      }
      CHECK(fixed_side_counts().scaled > c0.scaled);
    }
  }
}

TEST(fixed_side_scaled_fold) {
  // Random rows with an unfixed coefficient between 1e-7 and 10: the folded sides against an exact sum, never more than
  // 1e-9 times that coefficient inside the exact side. A row counts as scaled when value 1's fold leaves another row,
  // and none does where the coefficient is 1 or more.
  std::mt19937 rng(724);
  auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
  int scaled = 0, kept = 0, alike = 0;
  for (int it = 0; it < 1200; ++it) {
    ModelBuilder b;
    const int n = 1 + static_cast<int>(rng() % 6);
    const double size = std::pow(10.0, uni(-2.0, 6.0)), least = std::pow(10.0, uni(-7.0, 1.0));
    std::vector<double> a, v;
    double plain = 0.0;
    for (int k = 0; k < n; ++k) {
      a.push_back(uni(-size, size)), v.push_back(std::round(uni(-size, size)) + (k % 3 ? 0.0 : 0.5));
      plain += a.back() * v.back();
    }
    const int kind = it % 4;  // <=, >=, a range, an equation
    const double lo = kind == 0 ? -kInf : plain + least * uni(-5.0, 5.0);
    const double up = kind == 1 ? kInf : kind == 3 ? lo : kind == 2 ? lo + least * uni(0.0, 3.0) : plain + least * uni(-5.0, 5.0);
    const Index r = b.add_row("r", lo, up), other = b.add_row("other", -kInf, 7.0);
    const Index x = b.add_col("x", 1.0, -kInf, kInf), y = b.add_col("y", 1.0, 0.0, kInf);
    b.add_coef(r, x, it % 8 < 4 ? least : -least), b.add_coef(r, y, 3.0 * least), b.add_coef(other, x, 1e-9 * least);
    for (int k = 0; k < n; ++k) {
      const Index j = b.add_col("f" + std::to_string(k), 0.0, v[static_cast<size_t>(k)], v[static_cast<size_t>(k)]);
      b.add_coef(r, j, a[static_cast<size_t>(k)]);
    }
    b.add_coef(r, b.add_col("at0", 1.0, 0.0, 0.0), 1e-12);  // fixed: its coefficient says nothing
    const MipProblem before = problem_of(b.build());
    MipProblem p[2] = {before, before};
    long long count[2] = {0, 0};
    for (const int k : {0, 1}) {
      const milp_test::ScopedEnv env("MILP_FIXED_SIDE_EXACT", k ? "2" : "1");
      const FixedSideCounts c0 = fixed_side_counts();
      const FixedColumnFold fold = fold_fixed_columns(p[k], Logger(0));
      CHECK_EQ(fixed_columns_round(before), fold.active());
      count[k] = fixed_side_counts().scaled - c0.scaled;
      if (!fold.active()) CHECK(same_rows(p[k], before));
    }
    CHECK(count[0] == 0 && count[1] == (same_rows(p[0], p[1]) ? 0 : 1));
    if (least >= 1.0) CHECK(same_rows(p[0], p[1]));
    if (same_rows(p[1], before)) {
      ++kept;
      double size_sum = 0.0;  // no order of the sum rounds by more than about this many eps
      for (size_t k = 0; k < a.size(); ++k) size_sum += std::abs(a[k] * v[k]);
      CHECK(std::numeric_limits<double>::epsilon() * size_sum <= 1.1e-7 * std::min(1.0, least));
      continue;
    }
    count[1] ? ++scaled : ++alike;
    const double error = 1e-9 * std::min(1.0, least);
    for (const bool lower : {true, false}) {
      const double s = lower ? lo : up, t = lower ? p[1].row_lb[0] : p[1].row_ub[0];
      if (!is_finite(s)) {
        CHECK_EQ(t, s);
        continue;
      }
      milp_test::ExactSum miss;  // the stored side less the exact one
      miss.add(t), miss.add(-s);
      for (size_t k = 0; k < a.size(); ++k) miss.add(a[k], v[k]);
      const double d = lower ? miss.value() : -miss.value();  // > 0: inside
      const double ulp = std::nextafter(std::abs(t), kInf) - std::abs(t);
      if (kind == 3) {
        CHECK(std::abs(d) <= 0.5 * ulp * (1.0 + 1e-9));
      } else {
        CHECK(d <= 1.1 * error && d >= -1.1 * ulp);
      }
    }
    CHECK(p[1].row_lb[0] <= p[1].row_ub[0]);
  }
  CHECK(scaled > 100 && kept > 100 && alike > 50);
}

TEST(fixed_side_scaled_presolve_sides) {
  // The same through presolve's fix_col: the reduced row's side is within 1e-9 times the least unfixed coefficient of the
  // exact one (or the double next to it), and the row is value 1's where it is not counted.
  std::mt19937 rng(7240);
  auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
  int scaled = 0, alike = 0;
  for (int it = 0; it < 600; ++it) {
    const int n = 1 + static_cast<int>(rng() % 8);
    const double size = std::pow(10.0, uni(-2.0, 2.0)), c = std::pow(10.0, uni(-4.0, 0.5));
    std::vector<double> a, v;
    double plain = 0.0;
    for (int k = 0; k < n; ++k) {
      a.push_back(uni(-size, size)), v.push_back(std::round(uni(-size, size)) + 1e5);
      plain += a.back() * v.back();
    }
    ModelBuilder b;
    const double up = plain + c * uni(2.0, 9.0);
    const Index r = b.add_row("r", -kInf, up);
    const Index x = b.add_col("x", -1.0, 0.0, 20.0, VarType::Integer), y = b.add_col("y", -1.0, 0.0, 20.0, VarType::Integer);
    b.add_coef(r, x, 1.3 * c), b.add_coef(r, y, 1.7 * c);
    for (int k = 0; k < n; ++k) {
      const Index j = b.add_col("f" + std::to_string(k), 0.0, v[static_cast<size_t>(k)], v[static_cast<size_t>(k)], VarType::Integer);
      b.add_coef(r, j, a[static_cast<size_t>(k)]);
    }
    const MipProblem p = problem_of(b.build());
    PresolveOptions o;
    o.bound_tightening = o.coef_tightening = o.probing = o.aggregation = o.substitution = false;
    o.dual_fixing = o.dominated_cols = o.parallel_cols = o.int_divisors = false;
    o.fix_side_exact = it % 2 == 0;
    Presolver one, two;
    o.fixed_side_exact = 1;
    const PresolveStatus s1 = one.run(p, o, Logger(0));
    o.fixed_side_exact = 2;
    const PresolveStatus s2 = two.run(p, o, Logger(0));
    REQUIRE(s1 == PresolveStatus::Reduced && s2 == PresolveStatus::Reduced);
    if (one.reduced().num_rows() != 1 || two.reduced().num_rows() != 1) continue;
    const double t = two.reduced().row_ub[0], error = 1e-9 * std::min(1.0, 1.3 * c);
    milp_test::ExactSum miss;
    miss.add(t), miss.add(-up);
    for (size_t k = 0; k < a.size(); ++k) miss.add(a[k], v[k]);
    const double ulp = std::nextafter(std::abs(t), kInf) - std::abs(t);
    CHECK(miss.value() >= -1.1 * error && miss.value() <= std::max(1.1 * error, 1.1 * ulp));
    CHECK_EQ(one.stats().fixed_side_scaled, 0);
    if (two.stats().fixed_side_scaled == 0) {
      ++alike;
      CHECK_EQ(t, one.reduced().row_ub[0]);
    } else {
      ++scaled;
      CHECK(c < 1.0 && two.stats().fixed_side_moved + two.stats().fixed_side_early > 0);
    }
  }
  CHECK(scaled > 100 && alike > 100);
}

TEST(fixed_side_scaled_presolve_fixes) {
  // An integer column that singleton rows fix at 3e5 just before propagation reads its row, for presolve alone
  // (fix_row_columns): 1.1 * 3e5 rounds by 2.7e-11, less than value 1's 1e-9, and more than 1e-9 times the 2^-12 or the
  // 2^-5 (not the 2^-5 alone: the least counts) of the row's other columns. With 1 in their place neither value acts.
  const double a = 1.1, v = 3e5, rounding = std::abs(std::fma(a, v, -(a * v)));
  for (const bool ge : {false, true}) {
    for (const double least : {std::ldexp(1.0, -12), 1.0}) {
      CHECK(rounding < 1e-9 && rounding < 1e-9 * std::ldexp(1.0, -5) && rounding > 1e-9 * std::ldexp(1.0, -12));
      ModelBuilder b;
      const double s = ge ? -1.0 : 1.0, side = a * v + 4.0 * least;
      const Index r = ge ? b.add_row("r", -side, kInf) : b.add_row("r", -kInf, side);
      const Index f = b.add_col("f", 0.0, 0.0, 9e5, VarType::Integer);
      const Index x = b.add_col("x", -1.0, 0.0, 5.0), y = b.add_col("y", -1.0, 0.0, 5.0);
      b.add_coef(r, f, s * a), b.add_coef(r, x, s * least), b.add_coef(r, y, s * 128.0 * least);
      b.add_coef(b.add_row("sf", v, kInf), f, 1.0), b.add_coef(b.add_row("tf", -kInf, v), f, 1.0);
      const MipProblem p = problem_of(b.build());
      for (const int level : {1, 2}) {
        PresolveOptions o;
        o.fixed_side_exact = level;
        Presolver pre;
        CHECK(pre.run(p, o, Logger(0)) != PresolveStatus::Infeasible);
        const bool acts = level == 2 && least < 1.0;
        CHECK_EQ(pre.stats().fixed_side_early, acts ? 1 : 0);
        CHECK_EQ(pre.stats().fixed_side_scaled, acts ? 1 : 0);
      }
    }
  }
}
