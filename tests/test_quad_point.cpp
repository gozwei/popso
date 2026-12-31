// T-0797 (solver/quad_point.hpp, MILP_QC_POINT): the outer approximation's point is brought back onto the quadratic
// constraints it misses, or the answer is not OPTIMAL.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/quad_point.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// Not deterministic: the generated models end with a point that holds in that mode.
SolverParams quiet(bool presolve) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.presolve = presolve;
  p.mip_rel_gap = 1e-6;
  p.time_limit = 30.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

Index column(const Model& m, const std::string& name) {
  return static_cast<Index>(std::find(m.col_names.begin(), m.col_names.end(), name) - m.col_names.begin());
}

// Column j in units of 2^-k[j].
Model in_units(const Model& m, const std::vector<int>& k) {
  Model t = m;
  for (Index j = 0; j < t.num_cols(); ++j) {
    const double e = std::ldexp(1.0, -k[j]);
    for (Index q = t.A.begin(j); q < t.A.end(j); ++q) t.A.value[q] *= e;
    t.obj[j] *= e, t.col_lb[j] /= e, t.col_ub[j] /= e;
  }
  for (size_t q = 0; q < t.q_val.size(); ++q) t.q_val[q] = std::ldexp(t.q_val[q], -k[t.q_row[q]] - k[t.q_col[q]]);
  for (size_t q = 0; q < t.qr_val.size(); ++q) t.qr_val[q] = std::ldexp(t.qr_val[q], -k[t.qr_i[q]] - k[t.qr_j[q]]);
  return t;
}

const char* kDisc = "min\n - x - y\nst\n c: [ x^2 + y^2 ] <= 25\n d: x - y <= 1\nbounds\n 0 <= x <= 10\n 0 <= y <= 10\nend\n";

// #125 of T-0780's generator (seed 780005), with `bound` (lines of the BOUNDS section for a column k) also the row
// 0.3333333 k = 1: k = 3 misses it by 1e-7, so it holds, and no movement makes it exact.
constexpr double kBest125 = 7913.133696;
std::string model_125(const std::string& bound = "") {
  const bool row = !bound.empty();
  return std::string("NAME QP\nROWS\n N obj\n E r0\n G r1\n L r2\n") + (row ? " E thirds\n" : "") +
         "COLUMNS\n x0 obj -1.75\n x0 r0 1.0\n x0 r1 0.875\n"
         " x0 r2 -1.625\n x1 obj 2.125\n x1 r0 1.0\n x1 r1 0.5\n x2 obj -9.0\n x2 r0 1.0\n x2 r1 0.375\n"
         " x2 r2 -1.25\n x3 obj 1.75\n x3 r0 1.0\n x3 r1 0.625\n x3 r2 0.625\n x4 obj 0.0\n x4 r0 1.0\n"
         " x4 r1 2.0\n x4 r2 -1.375\n x5 obj 0.0\n x5 r0 1.0\n x5 r1 1.875\n" +
         (row ? " k thirds 0.3333333\n" : "") + "RHS\n RHS r0 89.5\n RHS r1 165.9375\n RHS r2 32350.5\n" +
         (row ? " RHS thirds 1.0\n" : "") + "BOUNDS\n" + bound +
         " LO BND x0 0.0\n UP BND x0 2.0\n LO BND x1 0.0\n"
         " UP BND x1 5.0\n LO BND x2 0.0\n UP BND x2 10.0\n LO BND x3 0.0\n UP BND x3 1.0\n"
         " LO BND x4 -100.0\n UP BND x4 100.0\n LO BND x5 0.0\n UP BND x5 2.0\nQUADOBJ\n x0 x0 0.25\n"
         " x1 x1 2.0\n x2 x2 2.0\n x3 x3 0.25\n x4 x4 2.5625\n x5 x5 0.25\nQCMATRIX r2\n x0 x0 1.0625\n"
         " x1 x0 -0.5\n x0 x1 -0.5\n x1 x1 5.0\n x2 x0 0.375\n x0 x2 0.375\n x2 x1 -3.0\n x1 x2 -3.0\n"
         " x2 x2 3.25\n x3 x3 1.0\n x4 x0 -0.5\n x0 x4 -0.5\n x4 x1 4.0\n x1 x4 4.0\n x4 x2 -3.0\n"
         " x2 x4 -3.0\n x4 x4 5.0\n x5 x5 1.0\nENDATA\n";
}

// The arms with MILP_QC_POINT=0 document the old answers, so the check of the returned point is at its old value there
// too (MILP_ANSWER_EXACT_QUAD=0). With that check at its default (on since T-0836) the same solve does not answer OPTIMAL
// with a point that misses a row. Returns whether it refused one.
bool old_point_refused(const Model& m, const SolverParams& params) {
  const milp_test::ScopedEnv env("MILP_ANSWER_EXACT_QUAD", nullptr);
  const SolveResult d = solve(m, params);
  const bool holds = d.has_solution && quad_point_miss(m, d.x).holds;
  CHECK(d.status != Status::Optimal || holds);
  return d.status != Status::Optimal && !holds;
}

}  // namespace

// Three of the 17 models of T-0780's generator (seed 780005: #4, #175 and #125) whose point missed the constraint by
// 1.1e-6, 5.8e-6 and 9.2e-4 in ordinary units, and #167 in units of 2^-17 with MILP_CONIC_COL_SIZE=1. Without the switch
// the answer is OPTIMAL with that point (the control).
TEST(quad_point_generated_models) {
  const std::string reg = std::string(MILP_SOURCE_DIR) + "/tests/data/regression/";
  const struct {
    const char* name;
    Model m;
    const char* col_size;
    double best;
  } cases[] = {
      {"#4",
       read_mps_string("NAME QP\nOBJSENSE\n MAX\nROWS\n N obj\n E r0\n L r1\n L r2\nCOLUMNS\n x0 obj 1.625\n x0 r0 0.5\n"
                       " x1 obj 1.5\n x1 r1 -0.875\n x1 r2 -1.0\n x2 obj -7.75\nRHS\n RHS r0 47.75\n RHS r1 1.28125\n"
                       " RHS r2 9120.75390625\nBOUNDS\n FR BND x0\n LO BND x1 0.0\n UP BND x1 1.0\n LO BND x2 -2.0\n"
                       " UP BND x2 2.0\nQUADOBJ\n x0 x0 -4.3125\n x1 x1 -0.25\n x0 x2 -1.875\n x2 x2 -2.75\n"
                       "QCMATRIX r2\n x0 x0 1.0\n x1 x1 4.0625\nENDATA\n"),
       "0", -19141.5131},
      {"#175",
       read_mps_string("NAME QP\nROWS\n N obj\n E r0\n G r1\n L r2\nCOLUMNS\n x0 obj 0.0\n x0 r0 1.0\n x0 r1 0.5\n"
                       " x0 r2 0.5\n x1 obj 0.0\n x1 r0 1.0\n x1 r1 1.25\n x2 obj -5.875\n x2 r0 1.0\n x2 r1 1.75\n"
                       " x2 r2 1.75\n x3 obj 5.75\n x3 r0 1.0\n x3 r1 0.25\n x4 obj -5.75\n x4 r0 1.0\n x4 r1 0.25\n"
                       "RHS\n RHS r0 88.75\n RHS r1 22.125\n RHS r2 71.015625\nBOUNDS\n LO BND x0 0.0\n UP BND x0 2.0\n"
                       " LO BND x1 -10.0\n UP BND x1 10.0\n LO BND x2 0.0\n UP BND x2 2.0\n LO BND x3 0.0\n"
                       " UP BND x3 100.0\n LO BND x4 0.0\n UP BND x4 5.0\nQUADOBJ\n x0 x0 6.0\n x1 x1 0.25\n x2 x2 0.5\n"
                       " x3 x3 0.25\n x0 x4 2.5\n x4 x4 1.8125\nQCMATRIX r2\n x0 x0 2.5625\n x1 x0 1.875\n x0 x1 1.875\n"
                       " x1 x1 2.25\n x2 x0 -0.625\n x0 x2 -0.625\n x2 x1 -0.75\n x1 x2 -0.75\n x2 x2 1.25\n"
                       " x4 x0 1.5625\n x0 x4 1.5625\n x4 x1 1.875\n x1 x4 1.875\n x4 x2 -0.625\n x2 x4 -0.625\n"
                       " x4 x4 2.5625\nENDATA\n"),
       "0", 1258.174597},
      {"#125", read_mps_string(model_125()), "0", kBest125},
      {"#167, small units",
       in_units(read_mps(reg + "t0797_qc167.mps"), {0, 17, 0, 17, 0, 17, 17, 17, 0, 17, 0, 17, 0}), "1", 0.0},
  };
  for (const auto& c : cases) {
    double best = c.best;
    if (best == 0.0) {  // the model in its own units
      const SolveResult r = solve(read_mps(reg + "t0797_qc167.mps"), quiet(true));
      REQUIRE(r.status == Status::Optimal);
      best = r.objective;
    }
    int missed_off = 0;
    for (const bool presolve : {true, false}) {
      for (const bool on : {false, true}) {
        milp_test::ScopedEnv env;
        env.set("MILP_QC_POINT", on ? nullptr : "0").set("MILP_CONIC_COL_SIZE", c.col_size).set("MILP_QP_BOUND", "0");  // (unset: on)
        env.set("MILP_COL_UNIT_QUAD", "0").set("MILP_COL_UNIT", "0").set("MILP_ANSWER_EXACT_QUAD", on ? nullptr : "0");
        env.set("MILP_OA_SIDE_EXACT", "0");  // (on by default since T-1317: #167's point then holds without the correction)
        const SolveResult r = solve(c.m, quiet(presolve));
        REQUIRE(r.has_solution);
        const QuadPointMiss miss = quad_point_miss(c.m, r.x);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, best, 1e-6 * std::abs(best));
        if (on) {
          CHECK(miss.holds);
          CHECK(miss.miss <= 1.01e-6);
          CHECK_NEAR(r.objective, c.m.objective_value(r.x), 1e-12 * std::abs(best));
        } else {
          missed_off += !miss.holds;
          if (!miss.holds) old_point_refused(c.m, quiet(presolve));
        }
        std::printf("  %s%s, MILP_QC_POINT=%d: %s %.10g, missed by %.3g\n", c.name, presolve ? "" : ", no presolve", on,
                    to_string(r.status), r.objective, miss.miss);
      }
    }
#if defined(__aarch64__)
    CHECK(missed_off > 0);  // documents the case; where the conic method stops depends on the rounding
#else
    (void)missed_off;
#endif
  }
}

// T-0780's qcqp 780202 #194: the search's point is 5.1e-6 over q0 and its objective 1.3e-3 better than any point within the
// tolerance (exact enumeration: -43.324545552 at tolerance 0, -43.325212669 at 1e-6). The integers stay; the bound is the
// search's, so that the answer is not OPTIMAL unless it is right.
TEST(quad_point_integer_model) {
  const Model m = read_lp_string(
      "Minimize\n obj: - 2 x0 + 1 x1 + 1 x2 - 2 x3 + 4 x4 + 5 x5 - 5 x6 - 4 x7 - 2 x8\nSubject To\n"
      " q0: 2 x5 + [ 9 x0^2 - 12 x0 * x1 + 12 x0 * x4 + 12 x0 * x6 + 6 x0 * x7 - 6 x0 * x8 + 4 x1^2 - 8 x1 * x4 - 8 x1 * x6"
      " - 4 x1 * x7 + 4 x1 * x8 + 4 x4^2 + 8 x4 * x6 + 4 x4 * x7 - 4 x4 * x8 + 4 x6^2 + 4 x6 * x7 - 4 x6 * x8 + 2 x7^2"
      " - 2 x7 * x8 + 5 x8^2 + 1 x2^2 - 2 x2 * x3 + 2 x2 * x7 + 1 x3^2 - 2 x3 * x7 ] <= 8\n"
      " q1: 2 x3 + [ 13 x4^2 - 4 x4 * x5 + 12 x4 * x6 + 6 x4 * x7 + 1 x5^2 - 6 x5 * x6 - 6 x5 * x7 + 9 x6^2 + 18 x6 * x7"
      " + 10 x7^2 + 4 x3^2 + 12 x3 * x4 - 4 x3 * x7 ] <= 22\n"
      " l0: - 2 x0 - 3 x1 - 4 x2 + 3 x3 - 2 x5 + 2 x6 + 3 x7 + 2 x8 <= 6\nBounds\n -10 <= x0 <= 10\n -5 <= x1 <= 5\n"
      " -5 <= x3 <= 5\n -10 <= x4 <= 10\n -5 <= x6 <= 5\n -5 <= x7 <= 5\nGeneral\n x1 x3 x6 x7\nBinary\n x2 x5 x8\nEnd\n");
  for (const bool on : {false, true}) {
    milp_test::ScopedEnv env("MILP_QC_POINT", on ? nullptr : "0");
    env.set("MILP_ANSWER_EXACT_QUAD", on ? nullptr : "0");
    env.set("MILP_OA_SIDE_EXACT", "0");  // (on by default since T-1317: the search's point then holds)
    const SolveResult r = solve(m, quiet(true));
    REQUIRE(r.has_solution);
    const QuadPointMiss miss = quad_point_miss(m, r.x);
    std::printf("  MILP_QC_POINT=%d: %s %.10g (bound %.10g), missed by %.3g\n", on, to_string(r.status), r.objective, r.bound,
                miss.miss);
    if (!on) {
#if defined(__aarch64__)
      CHECK(r.status == Status::Optimal);
      CHECK(!miss.holds);
#endif
      if (!miss.holds) old_point_refused(m, quiet(true));
      continue;
    }
    CHECK(miss.holds);
    CHECK(r.objective >= -43.325212669 - 1e-6);
    CHECK(r.bound <= -43.324545552 + 1e-6);
    CHECK(r.status != Status::Optimal || std::abs(r.objective + 43.324545552) <= 1e-3);
    for (Index j = 0; j < m.num_cols(); ++j) {
      if (is_integral_type(m.col_type[j])) CHECK(r.x[j] == std::round(r.x[j]));
    }
  }
}

// The correction by itself: the point holds after it, linear rows included, and is as near in small units as in ordinary ones
// (which of two movements about as long it takes may depend on them).
TEST(quad_point_correction) {
  const Model m = read_lp_string(kDisc);
  std::vector<double> x = {3.501, 3.571};  // (3.5355, 3.5355) is the optimum
  REQUIRE(quad_point_miss(m, x).row == 0);
  QuadPointFix fix;
  REQUIRE(bring_back_quad_point(m, x, 1.0, &fix));
  CHECK(quad_point_miss(m, x).holds);
  CHECK(fix.rounds >= 1 && fix.rounds <= 3);
  CHECK(std::abs(x[0] - 3.501) <= 2e-3 && std::abs(x[1] - 3.571) <= 2e-3);
  for (const std::vector<int>& k : {std::vector<int>{17, 0}, {0, 19}, {18, 16}}) {
    const Model t = in_units(m, k);
    std::vector<double> y = {std::ldexp(3.501, k[0]), std::ldexp(3.571, k[1])};
    REQUIRE(bring_back_quad_point(t, y, 1.0));
    CHECK(quad_point_miss(t, y).holds);
    CHECK(std::abs(std::ldexp(y[0], -k[0]) - 3.501) <= 2e-3 && std::abs(std::ldexp(y[1], -k[1]) - 3.571) <= 2e-3);
  }
  // Both rows active: x = 4, y = 3 is their corner.
  x = {4.001, 3.0005};
  REQUIRE(bring_back_quad_point(m, x, 1.0));
  CHECK(quad_point_miss(m, x).holds);
  // A point that holds stays as it is to the last bit, also one within the tolerance only.
  for (const std::vector<double>& at : {std::vector<double>{3.0, 4.0}, {3.0, 4.0000001}, {1.0 / 3.0, 0.1}}) {
    x = at;
    fix = QuadPointFix{};
    CHECK(bring_back_quad_point(m, x, 1.0, &fix));
    CHECK(x == at);
    CHECK(fix.rounds == 0 && fix.pivots == 0);
  }
}

// Rows that hold within the tolerance and that no movement meets exactly do not stop the correction of another row.
TEST(quad_point_rows_that_hold) {
  const double c = 100.0 / std::sqrt(2.0);
  const std::string disc = "min\n - x - y\nst\n c: [ x^2 + y^2 ] <= 10000\n ";
  const std::string box = "\nbounds\n 0 <= x <= 1000\n 0 <= y <= 1000\n ";
  const struct {
    const char* what;
    std::string model;
  } cases[] = {
      {"an integer column's row", disc + "e: 0.3333333 k = 1" + box + "0 <= k <= 10\ngeneral\n k\nend\n"},
      {"a fixed continuous column's row", disc + "e: 0.3333333 k = 1" + box + "k = 3\nend\n"},
      // At z = 0 the second row's gradient is 0 in z.
      {"a quadratic row at its minimum", disc + "e: 0.33333336 k + [ z^2 ] <= 1" + box + "0 <= k <= 10\n -1 <= z <= 1\n"
                                         "general\n k\nend\n"},
  };
  for (const auto& t : cases) {
    const Model m = read_lp_string(t.model);
    const Index k = column(m, "k");
    std::vector<double> x(static_cast<size_t>(m.num_cols()), 0.0);
    x[column(m, "x")] = x[column(m, "y")] = c + 1e-6, x[k] = 3.0;
    const QuadPointMiss before = quad_point_miss(m, x);
    CHECK(before.row == 0 && !before.holds);
    QuadPointFix fix;
    const bool found = bring_back_quad_point(m, x, 1.0, &fix);
    std::printf("  %s: %s, %d rounds, missed by %.3g\n", t.what, found ? "brought back" : "no point found", fix.rounds,
                quad_point_miss(m, x).miss);
    CHECK(found);
    CHECK(quad_point_miss(m, x).holds);
    CHECK(x[k] == 3.0);
    CHECK(std::abs(x[column(m, "x")] - c) <= 1e-5 && std::abs(x[column(m, "y")] - c) <= 1e-5);
  }
  // A row with free columns that holds stays within the tolerance, on the side where it is missed.
  {
    const Model m = read_lp_string(disc + "e: x - y = 0" + box + "\nend\n");
    std::vector<double> x = {c + 1e-6 + 8e-7, c + 1e-6};
    REQUIRE(bring_back_quad_point(m, x, 1.0));
    CHECK(quad_point_miss(m, x).holds);
    CHECK(x[0] - x[1] >= -1e-9 && x[0] - x[1] <= 8.01e-7);
  }
  // Two rows that meet within the tolerance only, 9e-8 apart, with the point over the quadratic one.
  {
    const Model m = read_lp_string("min\n x\nst\n c: [ x^2 + y^2 ] <= 25\n e: x + y >= 7.0710679\nbounds\n 0 <= x <= 10\n"
                                   " 0 <= y <= 10\nend\n");
    std::vector<double> x = {3.535541, 3.535541};
    CHECK(quad_point_miss(m, x).miss >= 1e-4);
    CHECK(bring_back_quad_point(m, x, 1.0));
    CHECK(quad_point_miss(m, x).holds);
  }
}

// The same in full solves: #125 with the row of an integer or a fixed column is brought back as without it, and OPTIMAL.
TEST(quad_point_rows_that_hold_solve) {
  for (const char* bound : {" LI BND k 0\n UI BND k 10\n", " FX BND k 3.0\n"}) {
    const Model m = read_mps_string(model_125(bound));
    for (const bool on : {false, true}) {
      milp_test::ScopedEnv env("MILP_QC_POINT", on ? nullptr : "0");
      env.set("MILP_ANSWER_EXACT_QUAD", on ? nullptr : "0");
      const SolveResult r = solve(m, quiet(true));
      REQUIRE(r.has_solution);
      const QuadPointMiss miss = quad_point_miss(m, r.x);
      std::printf("  MILP_QC_POINT=%d: %s %.10g, missed by %.3g\n", on, to_string(r.status), r.objective, miss.miss);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, kBest125, 1e-6 * kBest125);
      if (on) CHECK(miss.holds);
#if defined(__aarch64__)
      if (!on) CHECK(!miss.holds);  // documents the case
#endif
      if (!on && !miss.holds) old_point_refused(m, quiet(true));
    }
  }
}

// No point near holds: x >= 100.00001 and x^2 <= 10000, missed by 2e-3, which is 2e-7 of the row's terms.
TEST(quad_point_none_near) {
  const Model m = read_lp_string("min\n x + y\nst\n c: [ x^2 + y^2 ] <= 10000\nbounds\n x >= 100.00001\n y >= 0\nend\n");
  std::vector<double> x = {100.00001, 0.0};
  const std::vector<double> at = x;
  CHECK(!bring_back_quad_point(m, x, 1.0));
  CHECK(x == at);
  // An answer with that point is not OPTIMAL; the point is returned as it is.
  const milp_test::ScopedEnv env("MILP_QC_POINT", nullptr);
  SolveResult r;
  r.status = Status::Optimal, r.has_solution = true;
  r.x = at, r.objective = r.bound = 100.00001;
  settle_quad_point(m, quiet(true), r, Timer(), Logger(0));
  CHECK(r.status == Status::NumericalError);
  CHECK(r.x == at);
  CHECK(r.objective == 100.00001);
  CHECK(solve(m, quiet(true)).status != Status::Optimal);
}

// MILP_QC_SIDE_CAP (T-0956; on by default since T-1304): far out, 4 ulp of a row's largest term excuse any miss. The switch
// excuses them only up to 1e-6 (1 + |side|): the point is brought back so far, or the answer is not OPTIMAL.
TEST(quad_point_side_cap) {
  const milp_test::ScopedEnv point("MILP_QC_POINT", nullptr);
  const struct {
    const char* model;
    std::vector<double> x;
    double most;   // 1e-6 (1 + |side|) of the row missed
    bool feasible;
  } cases[] = {
      // Terms of 2e16 (4 ulp: 16) at a point that misses the side 1 by 3; one within 1e-6 is next to it.
      {"min\n 0 x\nst\n c: [ x^2 - 2 x * y + y^2 ] <= 1\nbounds\n x free\n y free\nend\n", {1e8 + 2.0, 1e8}, 2e-6, true},
      // The same with x - y >= 2: no such point. Terms of 2e18 (4 ulp: 1024).
      {"min\n 0 x\nst\n c: [ x^2 - 2 x * y + y^2 ] <= 1\n d: x - y >= 2\nbounds\n x free\n y free\nend\n",
       {1e9 + 2.0, 1e9}, 2e-6, false},
      // A linear row beside a quadratic one: terms of 1e12 (4 ulp: 4.9e-4), missed by 3.7e-4.
      {"min\n 0 x\nst\n c: [ z^2 ] <= 4\n d: x + y <= 1\nbounds\n x free\n y free\n z free\nend\n",
       {1e12, -999999999998.9996, 0.0}, 2e-6, true},
  };
  for (const auto& c : cases) {
    const Model m = read_lp_string(c.model);
    std::vector<double> x(static_cast<size_t>(m.num_cols()), 0.0);
    const char* names[] = {"x", "y", "z"};
    for (size_t j = 0; j < c.x.size(); ++j) x[static_cast<size_t>(column(m, names[j]))] = c.x[j];
    for (const char* value : {static_cast<const char*>(nullptr), "", "0", "1"}) {
      const milp_test::ScopedEnv env("MILP_QC_SIDE_CAP", value);
      const bool on = !(value && *value == '0');
      SolveResult r;
      r.status = Status::Optimal, r.has_solution = true;
      r.x = x, r.objective = r.bound = 0.0;
      settle_quad_point(m, quiet(true), r, Timer(), Logger(0));
      const QuadPointMiss miss = quad_point_miss(m, r.x);
      CHECK(miss.holds);  // the rule without the switch
      if (on && c.feasible) {
        CHECK(r.status == Status::Optimal);
        CHECK(miss.miss <= c.most);
      } else {
        CHECK(r.status == (on ? Status::NumericalError : Status::Optimal));
        CHECK(r.x == x);
        CHECK(miss.miss > 100.0 * c.most);
      }
    }
  }
}

// Infeasible: one row, a sum of two or three squares, whose side is below the least value over the row l (t0856's lowfeas.py,
// seeds 6000838 and 6000233). OPTIMAL at points up to 1e10 out that break the row by 0.25 to 136 times 1 + |side|, the first
// at default settings and the other two where no infeasibility claim is left open (MILP_CONIC_INFEAS=0). NUMERIC by the cap
// alone (MILP_OA_SIDE_EXACT=0, on by default since T-1317).
TEST(quad_point_side_cap_infeasible) {
  milp_test::ScopedEnv cap("MILP_QC_SIDE_CAP", nullptr);
  cap.set("MILP_OA_SIDE_EXACT", "0");
  for (const char* file : {"t0956_sumsq20_g1e-6.lp", "t0956_sumsq20_g1e-3.lp", "t0956_sumsq150_g1e-3.lp"}) {
    const Model m = read_lp(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + file);
    for (const char* claims : {static_cast<const char*>(nullptr), "0"}) {
      const milp_test::ScopedEnv env("MILP_CONIC_INFEAS", claims);
      for (const bool presolve : {true, false}) {
        const SolveResult r = solve(m, quiet(presolve));
        std::printf("  %s%s, MILP_CONIC_INFEAS %s: %s\n", file, presolve ? "" : ", no presolve", claims ? claims : "default",
                    to_string(r.status));
        CHECK(r.status == Status::NumericalError || r.status == Status::Infeasible);
      }
    }
  }
}

// Two models that are not convex (seed 555102 of T-0770's generator, #195 and #52), in ordinary units. The point of the spatial
// search is checked at its end: #195's had been corrected inside one of the search's parts and missed a row by more than 1e-6
// in the answer; #52's misses a convex row by 1.5e-6 and was not corrected at all (T-0798).
TEST(quad_point_nonconvex) {
  const struct {
    const char* file;
    double best;
    bool misses;
  } cases[] = {{"t0798_nc195.mps", 13.4863, false}, {"t0798_nc52.mps", -149.6067, true}};
  for (const auto& c : cases) {
    const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + c.file);
    int missed_off = 0;
    for (const bool presolve : {true, false}) {
      for (const bool on : {false, true}) {
        milp_test::ScopedEnv env("MILP_QC_POINT", on ? nullptr : "0");
        env.set("MILP_ANSWER_EXACT_QUAD", on ? nullptr : "0");
        SolverParams params = quiet(presolve);
        params.mip_rel_gap = 1e-4;  // the default
        const SolveResult r = solve(m, params);
        REQUIRE(r.has_solution);
        const QuadPointMiss miss = quad_point_miss(m, r.x);
        std::printf("  %s%s, MILP_QC_POINT=%d: %s %.10g, missed by %.3g\n", c.file, presolve ? "" : ", no presolve", on,
                    to_string(r.status), r.objective, miss.miss);
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, c.best, 1e-4 * std::abs(c.best));
        if (on) CHECK(miss.holds);
        if (on) CHECK_NEAR(r.objective, m.objective_value(r.x), 1e-9 * std::abs(c.best));
        if (!on) missed_off += !miss.holds;
        if (!on && !miss.holds) old_point_refused(m, params);
      }
    }
#if defined(__aarch64__)
    if (c.misses) CHECK(missed_off > 0);  // documents the case; the search's point depends on the rounding
#else
    (void)missed_off;
#endif
  }
}

// What becomes of the status: the objective of the corrected point against the search's bound.
TEST(quad_point_status) {
  const Model m = read_lp_string(kDisc);
  const milp_test::ScopedEnv env("MILP_QC_POINT", nullptr);
  const Timer timer;
  const Logger log(0);
  const double best = -5.0 * std::sqrt(2.0), c = 5.0 / std::sqrt(2.0);
  const auto answer = [&](double d, double bound, Status status) {
    SolveResult r;
    r.status = status, r.has_solution = true;
    r.x = {c + d, c + d};
    r.objective = m.objective_value(r.x), r.bound = bound;
    return r;
  };
  // The gap closes against the bound: OPTIMAL.
  SolveResult r = answer(1e-5, best - 1e-7, Status::Optimal);
  settle_quad_point(m, quiet(true), r, timer, log);
  CHECK(r.status == Status::Optimal);
  CHECK(quad_point_miss(m, r.x).holds);
  CHECK_NEAR(r.objective, best, 1e-6);
  CHECK(r.bound <= r.objective);
  // The bound belonged to the point that missed: the corrected one is outside the requested gap.
  r = answer(1e-3, best - 2e-3, Status::Optimal);
  settle_quad_point(m, quiet(true), r, timer, log);
  CHECK(r.status == Status::NumericalError);
  CHECK(quad_point_miss(m, r.x).holds);
  CHECK(r.bound == best - 2e-3);
  // The same where the gap was already open by a little before the correction (1.4e-6 relative): no exception.
  r = answer(1e-2, 0.0, Status::Optimal);
  r.bound = r.objective - 1e-5;
  const double bound = r.bound;
  settle_quad_point(m, quiet(true), r, timer, log);
  CHECK(r.status == Status::NumericalError);
  CHECK(quad_point_miss(m, r.x).holds);
  CHECK(r.bound == bound);
  // Open before and closed by the correction: OPTIMAL.
  r = answer(1e-5, best - 1e-7, Status::Optimal);
  r.objective = best + 1e-3;
  settle_quad_point(m, quiet(true), r, timer, log);
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, best, 1e-6);
  // A bound above the corrected point's objective by more than the gap is wrong.
  r = answer(1e-3, best + 1e-2, Status::Optimal);
  settle_quad_point(m, quiet(true), r, timer, log);
  CHECK(r.status == Status::NumericalError);
  CHECK(r.bound <= r.objective);
  // A search that stopped at its time limit keeps its status; its point is brought back all the same.
  r = answer(1e-3, best - 1.0, Status::TimeLimit);
  settle_quad_point(m, quiet(true), r, timer, log);
  CHECK(r.status == Status::TimeLimit);
  CHECK(quad_point_miss(m, r.x).holds);
  // Off: nothing is touched.
  milp_test::ScopedEnv off("MILP_QC_POINT", "0");
  r = answer(1e-3, best - 2e-3, Status::Optimal);
  const std::vector<double> at = r.x;
  settle_quad_point(m, quiet(true), r, timer, log);
  CHECK(r.status == Status::Optimal);
  CHECK(r.x == at);
  // Off, but the answer of a search that went on as MILP_QUAD_RAY refused an UNBOUNDED claim (T-0857): brought back.
  r = answer(1e-5, best - 1e-7, Status::Optimal);
  r.unbounded_refused = true;
  settle_quad_point(m, quiet(true), r, timer, log);
  CHECK(r.status == Status::Optimal);
  CHECK(quad_point_miss(m, r.x).holds);
  CHECK_NEAR(r.objective, best, 1e-6);
}

// T-0857: x = 3 y + 1 in the row's square, at 1e9: the terms are 1e18, 4 ulp of them 512 or more, so a point that misses
// the row by 1 holds for the judge. After a refused UNBOUNDED claim it is no OPTIMAL; any other status stays.
TEST(quad_point_refused_claim_needs_the_row) {
  const Model m = read_lp_string("min\n t\nst\n c: [ x^2 - 6 x * y + 9 y^2 ] - t <= 0\nbounds\n x free\n y free\n"
                                 " t free\nend\n");
  const milp_test::ScopedEnv env("MILP_QC_POINT", "0");
  const Timer timer;
  const Logger log(0);
  SolveResult r;
  r.has_solution = true;
  r.x.assign(static_cast<size_t>(m.num_cols()), 0.0);
  r.x[column(m, "x")] = 3e9 + 1.0, r.x[column(m, "y")] = 1e9;
  r.objective = r.bound = 0.0;  // t = 0, and the square is 1
  REQUIRE(quad_point_miss(m, r.x).holds);
  CHECK_NEAR(quad_point_miss(m, r.x).miss, 1.0, 1e-12);
  for (const bool refused : {false, true}) {
    for (const Status status : {Status::Optimal, Status::TimeLimit}) {
      r.status = status, r.unbounded_refused = refused;
      settle_quad_point(m, quiet(true), r, timer, log);
      CHECK(r.status == (refused && status == Status::Optimal ? Status::NumericalError : status));
    }
  }
}

namespace {

// kDisc's quadratic row as the outer approximation holds it, and the bound that y proves at x.
QcTangentBound disc_bound(const Model& m, const std::vector<double>& x, const std::vector<double>& y) {
  QuadRow q;
  q.hi = 25.0;
  q.qi = {0, 1}, q.qj = {0, 1}, q.qc = {1.0, 1.0};
  std::vector<const QuadRow*> rows(static_cast<size_t>(m.num_rows()), nullptr);
  for (Index i = 0; i < m.num_rows(); ++i) {
    if (m.row_names[i] == "c") rows[i] = &q;
  }
  return qc_tangent_bound(m, rows, x, y);
}

}  // namespace

// MILP_QP_BOUND=2 on a conic answer of reduced accuracy (T-0798): the bound that the duals prove over the tangents at the
// point. At the optimum with its dual the gap is 0; a point 1e-3 inside the disc is proven to be about 2e-3 off; with no
// duals at all the bound is the box's. Every bound is one, the same for the maximum.
TEST(qc_tangent_bound_disc) {
  const Model m = read_lp_string(kDisc);
  const double c = 5.0 / std::sqrt(2.0), best = -2.0 * c;
  std::vector<double> y(static_cast<size_t>(m.num_rows()), 0.0);
  const Index row = static_cast<Index>(std::find(m.row_names.begin(), m.row_names.end(), "c") - m.row_names.begin());
  y[row] = -1.0 / (2.0 * c);  // -1 = y (2 x): the objective's gradient along the row's
  QcTangentBound b = disc_bound(m, {c, c}, y);
  CHECK(b.proven);
  CHECK(b.gap <= 1e-12);
  CHECK(b.bound <= best + 1e-12);
  CHECK_NEAR(b.bound, best, 1e-12);
  b = disc_bound(m, {c - 1e-3, c - 1e-3}, y);
  CHECK(b.proven);
  CHECK(b.bound <= best + 1e-12);
  CHECK_NEAR(b.gap, 2e-3, 1e-5);
  b = disc_bound(m, {c, c}, std::vector<double>(static_cast<size_t>(m.num_rows()), 0.0));
  CHECK(b.proven);
  CHECK(b.bound <= best + 1e-12);
  // The maximum of x + y: the duals in the model's sense (the minimization's negated).
  Model mx = m;
  mx.sense = ObjSense::Maximize;
  for (double& v : mx.obj) v = -v;
  std::vector<double> ymax = y;
  for (double& v : ymax) v = -v;
  b = disc_bound(mx, {c - 1e-3, c - 1e-3}, ymax);
  CHECK(b.proven);
  CHECK(b.bound >= -best - 1e-12);
  CHECK_NEAR(b.gap, 2e-3, 1e-5);
  // Sizes that do not fit: no bound.
  CHECK(!disc_bound(m, {c}, y).proven);
}

// MILP_QP_BOUND=3 (T-1013), QPLIB_2784's parts in small: every column is free, and the disc of u and v is not active, so
// its multiplier and the dual of their row are noise, 100% of what the reduced costs are made of. With the discs in the
// objective, their own box for their columns and w's row dual corrected the duals prove the optimum -sqrt(2). (Here the
// tangents' bound gets by too, by setting the noise to 0; where it cannot: qp_dual_gap_equations in test_qp.cpp.)
TEST(qc_priced_bound_free_columns) {
  Model m = read_lp_string(
      "min\n z\nst\n a: z - x - y = 0\n b: u - v + w = 0\n c: [ x^2 + y^2 ] <= 1\n d: [ u^2 + v^2 ] <= 1\n"
      "bounds\n z free\n x free\n y free\n u free\n v free\n w free\nend\n");
  const Index n = m.num_cols(), rows = m.num_rows();
  const auto row = [&](const char* name) {
    return static_cast<size_t>(std::find(m.row_names.begin(), m.row_names.end(), name) - m.row_names.begin());
  };
  const auto col = [&](const char* name) { return static_cast<size_t>(column(m, name)); };
  const auto disc = [&](const char* i, const char* j) {
    QuadRow q;
    q.hi = 1.0;
    q.qi = {static_cast<Index>(col(i)), static_cast<Index>(col(j))}, q.qj = q.qi, q.qc = {1.0, 1.0};
    return q;
  };
  const QuadRow first = disc("x", "y"), second = disc("u", "v");
  std::vector<const QuadRow*> of(static_cast<size_t>(rows), nullptr);
  of[row("c")] = &first, of[row("d")] = &second;
  const double s = std::sqrt(0.5), best = -2.0 * s;
  std::vector<double> x(static_cast<size_t>(n), 0.0), y(static_cast<size_t>(rows), 0.0);
  std::vector<double> lo(static_cast<size_t>(n), -kInf), hi(static_cast<size_t>(n), kInf);
  for (const char* name : {"x", "y", "u", "v"}) lo[col(name)] = -1.0, hi[col(name)] = 1.0;
  x[col("z")] = best, x[col("x")] = x[col("y")] = -s;
  x[col("u")] = 0.25, x[col("v")] = -0.125, x[col("w")] = -0.375;
  y[row("a")] = 1.0, y[row("c")] = -s;  // 0 = -(-1) + y (2 x)
  y[row("b")] = 3e-12, y[row("d")] = -2e-12;
  QcTangentBound b = qc_priced_bound(m, of, lo, hi, x, y);
  std::printf("  noise: bound %.15g, gap %.3g\n", b.bound, b.gap);
  CHECK(b.proven);
  CHECK(b.gap <= 1e-10);
  CHECK(b.bound <= best + 1e-12);
  // A point 1e-3 inside the disc is off by its distance, whatever the duals: every bound is one.
  std::vector<double> in = x;
  in[col("x")] += 1e-3, in[col("y")] += 1e-3, in[col("z")] += 2e-3;
  b = qc_priced_bound(m, of, lo, hi, in, y);
  CHECK(b.proven);
  CHECK(b.bound <= best + 1e-12);
  CHECK_NEAR(b.gap, 2e-3, 1e-5);
  std::vector<double> off = y;
  off[row("c")] *= 1.1;
  b = qc_priced_bound(m, of, lo, hi, x, off);
  CHECK(b.proven);
  CHECK(b.bound <= best + 1e-12);
  // The maximum of -z: the duals in the model's sense.
  Model mx = m;
  mx.sense = ObjSense::Maximize;
  for (double& v : mx.obj) v = -v;
  std::vector<double> ymax = y;
  for (double& v : ymax) v = -v;
  b = qc_priced_bound(mx, of, lo, hi, x, ymax);
  CHECK(b.proven);
  CHECK(b.bound >= -best - 1e-12);
  CHECK(b.gap <= 1e-10);
  CHECK(!qc_priced_bound(m, of, lo, hi, {0.0}, y).proven);  // sizes that do not fit
}

// 798054 #70 of T-0770's generator in units of 2^-[2, 10, 13] (T-0798): the column scaling of MILP_COL_UNIT_QUAD leaves
// the conic method at reduced accuracy, OPTIMAL 4779.734 with its own bound 4779.7338, for 4779.6427. The duals over the
// tangents prove a gap of 0.09 at that point, and the outer approximation from it answers. MILP_QP_BOUND=1 is the
// control (it depends on the rounding: on arm64 only).
TEST(qc_tangent_bound_reduced_accuracy) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0798_qc70.mps");
  const double best = 4779.642749;
  milp_test::ScopedEnv env;  // T-0798's three switches together (unset: on)
  env.set("MILP_COL_UNIT_QUAD", nullptr).set("MILP_QC_POINT", nullptr);
  for (const char* level : {"2", static_cast<const char*>(nullptr)}) {  // (unset: 3)
    env.set("MILP_QP_BOUND", level);
    for (const bool presolve : {true, false}) {
      const SolveResult r = solve(m, quiet(presolve));
      std::printf("  t0798_qc70, %s%s: %s %.10g, bound %.10g\n", level ? level : "3", presolve ? "" : ", no presolve",
                  to_string(r.status), r.objective, r.bound);
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, best, 1e-6 * best);
      CHECK(r.bound <= best + 1e-6 * best);
    }
  }
#if defined(__aarch64__)
  env.set("MILP_QP_BOUND", "1");
  const SolveResult r = solve(m, quiet(true));
  CHECK(r.status == Status::Optimal);
  CHECK(r.objective > best + 1e-5 * best);  // documents the case
#endif
}

// free-q1ord-28-row-c of T-0857's generator (T-0798): min t over a convex quadratic row of rank-deficient Q with free
// columns, optimum 0. The conic method ends at reduced accuracy without a bound from its duals, and the outer
// approximation from its point accepted an LP point that misses the row by 0.0636 (6e-8 of its terms of 1e6): brought
// back by MILP_QC_POINT it lay 0.06 from the bound, NUMERIC. The conic point holds, and the search's bound proves it.
TEST(qc_reduced_accuracy_point_held) {
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0798_row28.mps");
  milp_test::ScopedEnv env;
  env.set("MILP_QC_POINT", "1");
  for (const char* level : {"2", static_cast<const char*>(nullptr)}) {  // (unset: 3)
    env.set("MILP_QP_BOUND", level);
    for (const bool presolve : {true, false}) {
      SolverParams p = quiet(presolve);
      p.mip_rel_gap = 1e-4;
      const SolveResult r = solve(m, p);
      std::printf("  t0798_row28, %s%s: %s %.10g, bound %.10g\n", level ? level : "3", presolve ? "" : ", no presolve",
                  to_string(r.status), r.objective, r.bound);
      CHECK(r.status == Status::Optimal);
      CHECK(std::abs(r.objective) <= 1e-4);
      CHECK(r.bound <= 1e-6);
      CHECK(r.has_solution && quad_point_miss(m, r.x).holds);
    }
  }
}
