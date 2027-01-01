// MILP_ANSWER_EXACT_QUAD (T-0787, the default since T-0836; solver/quad_answer.hpp): the returned point of a quadratic
// model measured error-free against the model as read; a point that misses is solved again without presolve, or the
// status is NUMERIC. The tests run with nothing set; the old value 0 is kept as a control where it was pinned.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/presolve/implied_int.hpp"
#include "milp/qp/qp_presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/quad_answer.hpp"
#include "milp/solver/quad_point.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct QuadSwitch : milp_test::ScopedEnv {
  explicit QuadSwitch(const char* v) : ScopedEnv("MILP_ANSWER_EXACT_QUAD", v) {}
};

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 1e-6;
  p.time_limit = 30.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// Columns in the order x, y, z, s (the objective's). big has a term of 1e9 at z = 1, 4 ulp of which are 4.8e-7.
const char* const kMixed =
    "Minimize\n obj: x + y + z + s + [ 2 x ^2 ] / 2\nSubject To\n big: y + 1000000000 z <= 1000000000\n"
    " q: x + [ x * y ] <= 4\n low: x + y + s >= 1\nBounds\n x <= 10\n y <= 1000\n z <= 1\n 1 <= s <= 3\n"
    "Generals\n z\nSemi-continuous\n s\nEnd\n";

// The big-M row of T-0779's 77941-71: x = 20.75 makes it z >= 2.2e-8, which the QP presolve rounds down to 0 (3.515625,
// the row missed by 20.75; MILP_QP_PRESOLVE_ROWS is its cure).
const char* const kBigM =
    "Minimize\n obj: 6.625 z - 20.53125 x + [ 1.125 x ^2 ] / 2 + 187.34765625\nSubject To\n u: x - 933000000 z <= 0\n"
    " c: x = 20.75\nBounds\n z <= 3\nGenerals\n z\nEnd\n";

}  // namespace

TEST(quad_answer_switch) {
  for (const auto& [v, want] : {std::pair<const char*, bool>{nullptr, true}, {"", true}, {"0", false}, {"1", true}}) {
    const QuadSwitch e(v);
    CHECK_EQ(answer_exact_quad(), want);
    const milp_test::ScopedEnv none("MILP_ANSWER_EXACT", "0");
    CHECK(!answer_exact_quad());
  }
}

// What is counted, by the rule 1e-6 plus 4 ulp of the row's largest term (a bound: of the value), linear and quadratic.
TEST(quad_answer_measure) {
  const Model m = read_lp_string(kMixed);
  REQUIRE(m.num_cols() == 4 && m.num_rows() == 3 && m.col_names[3] == "s");
  const auto missed = [&](const std::vector<double>& x) {
    const QuadAnswerCheck c = check_quad_answer(m, x);
    CHECK_EQ(c.holds(), c.text(m).empty());
    return std::vector<Index>{c.linear.missed, c.quadratic.missed, c.bounds.missed, c.integers.missed};
  };
  const std::vector<Index> none{0, 0, 0, 0};
  CHECK(missed({1.0, 1.0, 0.0, 0.0}) == none);  // s: 0 is allowed beside [1, 3]
  CHECK(missed({1.0, 1.4e-6, 1.0, 0.0}) == none);
  CHECK(missed({1.0, 1.6e-6, 1.0, 0.0}) == (std::vector<Index>{1, 0, 0, 0}));
  CHECK(missed({2.0, 1.0 + 4e-7, 0.0, 0.0}) == none);
  CHECK(missed({2.0, 1.0 + 6e-7, 0.0, 0.0}) == (std::vector<Index>{0, 1, 0, 0}));
  for (const double s : {1e-9, -1e-9, 9e-7, 1.0 - 9e-7, 2.0, 3.0 + 9e-7}) CHECK(missed({1.0, 1.0, 0.0, s}) == none);
  for (const double s : {-2e-6, 2e-6, 0.5, 1.0 - 2e-6, 3.0 + 2e-6}) {
    CHECK(missed({1.0, 1.0, 0.0, s}) == (std::vector<Index>{0, 0, 1, 0}));
  }
  CHECK_NEAR(check_quad_answer(m, {1.0, 1.0, 0.0, 0.25}).worst(), 0.25, 1e-12);  // from 0, the nearer one
  CHECK_NEAR(check_quad_answer(m, {1.0, 1.0, 0.0, 0.75}).worst(), 0.25, 1e-12);  // from its lower bound
  CHECK(missed({-2e-6, 1.5, 0.0, 0.0}) == (std::vector<Index>{0, 0, 1, 0}));
  CHECK(missed({1.0, 1.0, 1e-7, 0.0}) == none);
  CHECK(missed({1.0, 1.0, 0.25, 0.0}) == (std::vector<Index>{0, 0, 0, 1}));
  CHECK(missed({0.0, 0.0, 0.0, 0.0}) == (std::vector<Index>{1, 0, 0, 0}));
  const QuadAnswerCheck c = check_quad_answer(m, {3.0, 2.0, 0.0, 0.0});
  CHECK(c.quadratic.missed == 1 && c.quadratic.worst == 5.0 && c.quadratic.term == 6.0);
  CHECK(c.worst() == 5.0);
  const double inf = std::numeric_limits<double>::infinity();
  for (const double bad : {inf, -inf, std::numeric_limits<double>::quiet_NaN()}) {
    CHECK(!check_quad_answer(m, {bad, 1.0, 0.0, 0.0}).holds());
    CHECK(!check_quad_answer(m, {1.0, 1.0, bad, 0.0}).holds());
    CHECK(!check_quad_answer(m, {1.0, 1.0, 0.0, bad}).holds());
  }
  // A row without a side is not missed, whatever its terms.
  const Model open = read_lp_string("Minimize\n obj: x + [ x ^2 ] / 2\nSubject To\n r: 1e200 x >= -1e30\nBounds\n x free\nEnd\n");
  Model f = open;
  f.row_lb[0] = -inf, f.row_ub[0] = inf;
  CHECK(check_quad_answer(f, {1e200}).holds());
}

// z is 5e-7 off its integer: big holds only through that (y = 500), so the rounded point misses it.
TEST(quad_answer_rounded) {
  const Model m = read_lp_string(kMixed);
  const std::vector<double> x{0.0, 500.0, 1.0 - 5e-7, 0.0};
  const QuadAnswer a = check_quad_answer_twice(m, x);
  CHECK(a.point.holds() && a.moved && !a.holds());
  CHECK(a.rounded.linear.missed == 1);
  CHECK_NEAR(a.worst(), 500.0, 1e-6);
  const milp_test::ScopedEnv once("MILP_ANSWER_EXACT_ROUND", "0");
  CHECK(check_quad_answer_twice(m, x).holds());
}

TEST(quad_answer_objective) {
  const Model m = read_lp_string(kMixed);
  const std::vector<double> x{3.0, 1.0, 0.0, 0.0};  // 3 + 1 + 3^2
  CHECK(quad_objective_miss(m, x, 13.0) == 0.0);
  CHECK(quad_objective_miss(m, x, 13.00001) == 0.0);
  CHECK_NEAR(quad_objective_miss(m, x, 13.0001), 1e-4, 1e-9);
  CHECK(quad_objective_miss(m, x, std::numeric_limits<double>::quiet_NaN()) == kInf);
}

// The report's status: with the switch (nothing set, or 1) a missed point keeps no status that claims it; at 0 nothing
// changes.
TEST(quad_answer_status) {
  const Model m = read_lp_string(kMixed);
  const SolverParams params = quiet();
  for (const char* v : {"0", static_cast<const char*>(nullptr), "1"}) {
    const bool on = v == nullptr || *v != '0';
    const QuadSwitch e(v);
    for (const bool miss : {false, true}) {
      for (const Status st : {Status::Optimal, Status::TimeLimit, Status::NodeLimit, Status::MemoryLimit,
                              Status::IterationLimit, Status::Interrupted, Status::NumericalError, Status::Unbounded}) {
        SolveResult r;
        r.has_solution = true;
        r.x = {2.0, miss ? 1.1 : 1.0, 0.0, 0.0};
        r.objective = 7.0;
        r.status = st;
        const long long n0 = answer_exact_reports();
        answer_exact_report(m, params, r);
        CHECK_EQ(answer_exact_reports() - n0, 1LL);
        const bool changes = on && miss && (st == Status::Optimal || st == Status::TimeLimit || st == Status::NodeLimit ||
                                            st == Status::MemoryLimit || st == Status::IterationLimit ||
                                            st == Status::Interrupted);
        CHECK(r.status == (changes ? Status::NumericalError : st));
        CHECK(answer_exact_take_replaced().has_value() == changes);
        CHECK(r.has_solution && r.objective == 7.0);
      }
    }
    SolveResult no_point;
    no_point.status = Status::Optimal;
    answer_exact_report(m, params, no_point);
    CHECK(no_point.status == Status::Optimal);
  }
}

// Points that presolve got wrong: the solve without presolve answers. Since T-0836 the QP presolve keeps kBigM's row by
// its own tolerance (MILP_QP_PRESOLVE_ROWS), so the point holds the first time; at that switch's old value 0 it does not.
TEST(quad_answer_solved_again) {
  const QuadSwitch e(nullptr);
  const Model m = read_lp_string(kBigM);
  {
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, 10.140625, 1e-6);
    CHECK(check_quad_answer(m, r.x).holds());
  }
  const milp_test::ScopedEnv rows("MILP_QP_PRESOLVE_ROWS", "0");
  const SolveResult r = solve(m, quiet());
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, 10.140625, 1e-6);
  CHECK(check_quad_answer(m, r.x).holds());
  CHECK(r.stats.presolve.ran);
  // Two rows that leave x no value (they cross by 400 at 1e9): presolve took the middle, OPTIMAL.
  const Model empty = read_lp_string("Minimize\n obj: x + z - 2 y + [ y ^2 ] / 2\nSubject To\n a: x >= 1000000400\n"
                                     " b: x <= 1000000000\nBounds\n y <= 5\n z <= 1\nGenerals\n z\nEnd\n");
  CHECK(solve(empty, quiet()).status == Status::Infeasible);
  // No nodes left for a second solve: NUMERIC, the point still there.
  SolverParams none = quiet();
  none.node_limit = 0;
  const SolveResult s = solve(m, none);
  CHECK(s.status == Status::NumericalError);
  REQUIRE(s.has_solution);
  CHECK(!check_quad_answer(m, s.x).holds());
}

// #125 of T-0780's generator (seed 780005): the outer approximation's point misses the quadratic row by more than 1e-6,
// and there is no presolve to leave out. The model is in test_quad_point.cpp too, with its cure (MILP_QC_POINT).
// MILP_QP_BRING_BACK cures it as well, after the check: it is pinned off, the case of a point that misses.
TEST(quad_answer_outer_approximation) {
  const milp_test::ScopedEnv bring("MILP_QP_BRING_BACK", "0");
  const Model m = read_mps_string(
      "NAME QP\nROWS\n N obj\n E r0\n G r1\n L r2\nCOLUMNS\n x0 obj -1.75\n x0 r0 1.0\n x0 r1 0.875\n x0 r2 -1.625\n"
      " x1 obj 2.125\n x1 r0 1.0\n x1 r1 0.5\n x2 obj -9.0\n x2 r0 1.0\n x2 r1 0.375\n x2 r2 -1.25\n x3 obj 1.75\n"
      " x3 r0 1.0\n x3 r1 0.625\n x3 r2 0.625\n x4 obj 0.0\n x4 r0 1.0\n x4 r1 2.0\n x4 r2 -1.375\n x5 obj 0.0\n"
      " x5 r0 1.0\n x5 r1 1.875\nRHS\n RHS r0 89.5\n RHS r1 165.9375\n RHS r2 32350.5\nBOUNDS\n LO BND x0 0.0\n"
      " UP BND x0 2.0\n LO BND x1 0.0\n UP BND x1 5.0\n LO BND x2 0.0\n UP BND x2 10.0\n LO BND x3 0.0\n UP BND x3 1.0\n"
      " LO BND x4 -100.0\n UP BND x4 100.0\n LO BND x5 0.0\n UP BND x5 2.0\nQUADOBJ\n x0 x0 0.25\n x1 x1 2.0\n"
      " x2 x2 2.0\n x3 x3 0.25\n x4 x4 2.5625\n x5 x5 0.25\nQCMATRIX r2\n x0 x0 1.0625\n x1 x0 -0.5\n x0 x1 -0.5\n"
      " x1 x1 5.0\n x2 x0 0.375\n x0 x2 0.375\n x2 x1 -3.0\n x1 x2 -3.0\n x2 x2 3.25\n x3 x3 1.0\n x4 x0 -0.5\n"
      " x0 x4 -0.5\n x4 x1 4.0\n x1 x4 4.0\n x4 x2 -3.0\n x2 x4 -3.0\n x4 x4 5.0\n x5 x5 1.0\nENDATA\n");
  SolverParams p = quiet();
  p.deterministic = false;  // in deterministic mode its point holds
  for (const bool cure : {false, true}) {
    const milp_test::ScopedEnv point("MILP_QC_POINT", cure ? "1" : "0");
    const QuadSwitch e(nullptr);
    const SolveResult r = solve(m, p);
    REQUIRE(r.has_solution);
    const QuadAnswerCheck c = check_quad_answer(m, r.x);
    std::printf("  MILP_QC_POINT=%d: %s %.10g, missed by %.3g\n", cure, to_string(r.status), r.objective, c.worst());
    CHECK(r.status == (c.holds() ? Status::Optimal : Status::NumericalError));
    CHECK(c.holds() == cure);
    CHECK_NEAR(r.objective, 7913.133696, 1e-2);
  }
}

// Semi-continuous columns at zero come back as 1e-10 to 6e-8 (from the barrier at the nodes): they hold. With 0 taken
// as exactly 0.0 only, both of these right answers were NUMERIC (#6 and #90 of the review's generator, seed 787002).
TEST(quad_answer_semicontinuous) {
  const QuadSwitch e(nullptr);
  const std::pair<const char*, double> models[] = {
      {"Minimize\n obj: 8 x0 + 5.75 x1 - 6.5 x2 + 1.5 x3 + 7.5 x4 + 5.25 x5 - 6 x6 + 7.75 x7 + [ 1.125 x0 ^2 + 1.625 x1 ^2"
       " + 1.25 x2 ^2 + 0.5 x3 ^2 + 1.375 x4 ^2 + 1.125 x5 ^2 + 1.875 x6 ^2 + 2 x7 ^2 ] / 2\nSubject To\n"
       " c0: 2.125 x1 + 2.75 x2 + 2.625 x3 + 2.75 x4 + 0.625 x5 + 0.25 x6 + 0.75 x7 >= 27\n"
       " c1: 1.25 x0 + 3 x1 + 1.875 x3 = 27\n c2: 0.625 x0 + 3 x2 + 2.625 x3 + 0.25 x4 <= 19\n"
       " c3: x1 + 1.875 x2 + 1.125 x4 + 0.5 x5 + 1.5 x6 + 0.625 x7 >= 4\nBounds\n 1.25 <= x0 <= 24\n x1 <= 25\n"
       " 1 <= x2 <= 11\n x3 <= 38\n x4 <= 36\n 3 <= x5 <= 38\n x6 <= 16\n 2.25 <= x7 <= 38\n"
       "Semi-continuous\n x0 x2 x5 x7\nEnd\n",
       54.67246107},
      {"Minimize\n obj: - 4.75 x0 + 6.5 x1 + 9 x2 + 8.25 x3 + [ 0.375 x0 ^2 + 0.625 x1 ^2 + 0.375 x2 ^2 + 1.5 x3 ^2 ] / 2\n"
       "Subject To\n c0: 1.25 x0 + 1.375 x1 + 1.125 x2 >= 27\nBounds\n 1.25 <= x0 <= 35\n 1.25 <= x1 <= 10\n"
       " 0.25 <= x2 <= 35\n 1.75 <= x3 <= 4\nGenerals\n x1\nSemi-continuous\n x0 x1 x2 x3\nEnd\n",
       -15.12}};
  for (const auto& [text, want] : models) {
    const Model m = read_lp_string(text);
    for (const bool presolve : {true, false}) {
      SolverParams p = quiet();
      p.presolve = presolve;
      const SolveResult r = solve(m, p);
      CHECK(r.status == Status::Optimal);
      REQUIRE(r.has_solution);
      CHECK_NEAR(r.objective, want, 1e-5);
      double near = 0.0;  // the largest of the semi-continuous columns read as 0
      for (size_t j = 0; j < r.x.size(); ++j) {
        if (is_semi_type(m.col_type[j]) && std::abs(r.x[j]) <= 1e-6) near = std::max(near, std::abs(r.x[j]));
      }
      std::printf("  presolve %d: %.10g, zeros up to %.3g\n", presolve, r.objective, near);
    }
  }
}

// Where the point holds the solve is the one without the switch, to the last bit.
TEST(quad_answer_same_solve) {
  for (const char* text :
       {"Minimize\n obj: - 3 x - 2 y - z + [ 2 x ^2 + 2 x * y + 3 y ^2 ] / 2\nSubject To\n c: x + y + z <= 6.5\n"
        " d: x - 2 y >= -3\nBounds\n x <= 4\n y <= 4\n z <= 3\nGenerals\n x z\nEnd\n",
        "Minimize\n obj: - x - y\nSubject To\n c: [ x ^2 + y ^2 ] <= 25\n d: x - y <= 1\nBounds\n x <= 10\n y <= 10\n"
        "Generals\n x\nEnd\n",
        "Minimize\n obj: x + 2 y + [ x ^2 + y ^2 ] / 2\nSubject To\n c: x + y >= 2\nEnd\n"}) {
    const Model m = read_lp_string(text);
    SolveResult off, on;
    {
      const QuadSwitch e("0");
      off = solve(m, quiet());
    }
    {
      const QuadSwitch e(nullptr);
      on = solve(m, quiet());
    }
    CHECK(off.status == Status::Optimal && on.status == off.status);
    CHECK(on.x == off.x && on.objective == off.objective && on.bound == off.bound);
    CHECK_EQ(on.stats.nodes, off.stats.nodes);
    CHECK_EQ(on.stats.lp_iterations, off.stats.lp_iterations);
    CHECK_EQ(on.stats.work, off.stats.work);
  }
}

// MILP_ANSWER_RETRY_SAME (T-0936): where the QP presolve changed nothing, the solve without presolve is the same solve
// again, so it is not made. t0936_identity_qp.lp: four dense equations over 100 columns, coefficients up to 1e9 (a small
// BOYD1); the barrier's point misses r1 by 1.5e-5, the rule allows 4.8e-6 there. Without the switch the model is solved
// twice and ends NUMERIC at the point of the first solve; with it once, the same status and point. MILP_QP_BRING_BACK
// (T-0949) brings that point back, OPTIMAL: it is pinned off, the case of a point that misses.
TEST(quad_answer_retry_same) {
  const QuadSwitch e(nullptr);
  const milp_test::ScopedEnv bring("MILP_QP_BRING_BACK", "0");
  const Model m = read_lp(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0936_identity_qp.lp");
  REQUIRE(m.num_cols() == 100 && m.num_rows() == 4);
  SolveResult two, one, off;
  {
    const milp_test::ScopedEnv same("MILP_ANSWER_RETRY_SAME", nullptr);
    CHECK(!answer_retry_same());
    two = solve(m, quiet());
  }
  {
    const milp_test::ScopedEnv same("MILP_ANSWER_RETRY_SAME", "1");
    CHECK(answer_retry_same());
    one = solve(m, quiet());
  }
  {
    const QuadSwitch none("0");
    off = solve(m, quiet());
  }
  std::printf("  without the switch: %s %.10g, %lld iterations; with it: %s %.10g, %lld iterations; no check: %s, %lld\n",
              to_string(two.status), two.objective, two.stats.lp_iterations, to_string(one.status), one.objective,
              one.stats.lp_iterations, to_string(off.status), off.stats.lp_iterations);
  REQUIRE(two.has_solution && one.has_solution && off.has_solution);
  CHECK(!check_quad_answer(m, off.x).holds());  // the point that the check refuses
  CHECK(off.status == Status::Optimal);
  CHECK(two.stats.presolve.ran && two.stats.presolve.identity);
  CHECK(two.status == Status::NumericalError && one.status == Status::NumericalError);
  CHECK(one.x == two.x && one.objective == two.objective && one.bound == two.bound);
  CHECK(one.x == off.x && one.objective == off.objective);
  CHECK(off.stats.lp_iterations > 0);
  CHECK_EQ(one.stats.lp_iterations, off.stats.lp_iterations);       // one solve
  CHECK_EQ(two.stats.lp_iterations, 2 * off.stats.lp_iterations);   // two
  // Without presolve there is no second solve either way.
  const milp_test::ScopedEnv same("MILP_ANSWER_RETRY_SAME", "1");
  SolverParams p = quiet();
  p.presolve = false;
  const SolveResult np = solve(m, p);
  CHECK(!np.stats.presolve.ran && !np.stats.presolve.identity);
  CHECK(np.status == Status::NumericalError && np.x == off.x);
}

// MILP_QP_BRING_BACK (T-0949, the default since T-0985; solver/quad_point.hpp): off at 0 only, read per call.
TEST(quad_bring_back_switch) {
  for (const auto& [v, want] :
       {std::pair<const char*, bool>{nullptr, true}, {"", true}, {"0", false}, {"1", true}, {"2", true}}) {
    const milp_test::ScopedEnv e("MILP_QP_BRING_BACK", v);
    CHECK_EQ(quad_bring_back_enabled(), want);
  }
}

// quad_point_miss and bring_back_quad_point beside the check, on two rows that the check refuses at x = 1 and y as given.
// big: 200 terms of 1.875e10 and BOYD1's side 3.75e12, missed by y = 1e-4, which is less than half an ulp of the side
// (2.4e-4): the activity rounded to a double is the side. w: a term of 3.4e10 (just below 2^35) missed by y = 2.5e-5,
// more than the check's 1e-6 + 4 ulp (1.6e-5) and less than the old 1e-6 + 4 eps 3.4e10 (3.1e-5). Without the switch both
// hold there and the point stays as it is; with it both miss, and the point brought back passes the check.
TEST(quad_bring_back_exact_sides) {
  std::string big = "Minimize\n obj: y\nSubject To\n big:";
  for (int j = 0; j < 200; ++j) big += " + 18750000000 x" + std::to_string(j);
  big += " + y = 3750000000000\nBounds\n";
  for (int j = 0; j < 200; ++j) big += " x" + std::to_string(j) + " <= 2\n";
  big += " y <= 1\nEnd\n";
  const struct {
    std::string text;
    double y;
  } cases[] = {{big, 1e-4},
               {"Minimize\n obj: y\nSubject To\n w: 34000000000 x + y = 34000000000\nBounds\n x <= 2\n y <= 1\nEnd\n", 2.5e-5}};
  for (const auto& c : cases) {
    const Model m = read_lp_string(c.text);
    const size_t yj = static_cast<size_t>(std::find(m.col_names.begin(), m.col_names.end(), "y") - m.col_names.begin());
    REQUIRE(yj < m.col_names.size());
    std::vector<double> at(static_cast<size_t>(m.num_cols()), 1.0);
    at[yj] = c.y;
    const QuadAnswerCheck check = check_quad_answer(m, at);
    CHECK_EQ(check.linear.missed, 1);
    CHECK_NEAR(check.linear.worst, c.y, 1e-12);
    {
      const milp_test::ScopedEnv off("MILP_QP_BRING_BACK", "0");
      CHECK(quad_point_miss(m, at).holds);
      std::vector<double> x = at;
      QuadPointFix fix;
      CHECK(bring_back_quad_point(m, x, 1.0, &fix));
      CHECK(x == at && fix.rounds == 0);
    }
    const milp_test::ScopedEnv on("MILP_QP_BRING_BACK", nullptr);
    const QuadPointMiss miss = quad_point_miss(m, at);
    CHECK(!miss.holds && miss.row == 0);
    CHECK_NEAR(miss.miss, c.y, 1e-12);
    std::vector<double> x = at;
    QuadPointFix fix;
    CHECK(bring_back_quad_point(m, x, 1.0, &fix));
    const QuadAnswerCheck after = check_quad_answer(m, x);
    std::printf("  %s: %d rounds, %lld pivots, y %.3g, the check: %s\n", m.row_names[0].c_str(), fix.rounds, fix.pivots,
                x[yj], after.holds() ? "holds" : after.text(m).c_str());
    CHECK(fix.rounds >= 1);
    CHECK(quad_point_miss(m, x).holds && after.holds());
  }
}

// T-0949: t0949_huge_sides_qp.lp, four equations of side 7.9e11 to 9.0e11 over 100 columns with terms of about 1e10 (a
// small BOYD1). The barrier's point misses r3 by 4.4e-4 (aarch64); without MILP_QP_BRING_BACK the answer is NUMERIC
// after the solve without presolve (with MILP_ANSWER_RETRY_SAME without it); with the switch the point is brought back
// in a round of a few pivots and is OPTIMAL, its objective its own, before either: the same with MILP_ANSWER_RETRY_SAME.
TEST(quad_bring_back_solve) {
  const QuadSwitch e(nullptr);
  const Model m = read_lp(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0949_huge_sides_qp.lp");
  REQUIRE(m.num_cols() == 100 && m.num_rows() == 4);
  SolveResult first, off, on, both;
  {
    const QuadSwitch none("0");
    first = solve(m, quiet());  // the barrier's point, not checked
  }
  {
    const milp_test::ScopedEnv bring("MILP_QP_BRING_BACK", "0");
    off = solve(m, quiet());
  }
  {
    milp_test::ScopedEnv bring("MILP_QP_BRING_BACK", nullptr);
    on = solve(m, quiet());
    bring.set("MILP_ANSWER_RETRY_SAME", "1");
    both = solve(m, quiet());
  }
  REQUIRE(first.has_solution && off.has_solution && on.has_solution && both.has_solution);
  const QuadAnswerCheck barrier = check_quad_answer(m, first.x);
  std::printf("  the barrier's point: %s; without the switch %s, with it %s %.10g (%lld iterations, %lld without)\n",
              barrier.holds() ? "holds" : barrier.text(m).c_str(), to_string(off.status), to_string(on.status),
              on.objective, on.stats.lp_iterations, first.stats.lp_iterations);
#if defined(__aarch64__)
  CHECK(!barrier.holds());  // documents the case
#endif
  CHECK(on.status == Status::Optimal);
  CHECK(check_quad_answer(m, on.x).holds());
  CHECK_NEAR(on.objective, m.objective_value(on.x), 1e-9 * std::abs(on.objective));
  CHECK_NEAR(on.objective, first.objective, 1e-6 * std::abs(first.objective));
  CHECK(on.bound <= on.objective && on.objective - on.bound <= 1e-6 * std::abs(on.objective));
  CHECK(both.status == on.status && both.x == on.x && both.objective == on.objective && both.bound == on.bound);
  CHECK_EQ(both.stats.lp_iterations, on.stats.lp_iterations);
  if (!barrier.holds()) {
    CHECK(off.status == Status::NumericalError);
    CHECK(on.x != first.x);
    CHECK(on.stats.lp_iterations > first.stats.lp_iterations);  // the bring-back's pivots; no second solve
  } else {
    CHECK(on.x == first.x && on.objective == first.objective);
  }
}

// QpPresolver::identity: the presolve's own record that the reduced problem is the model. One changed thing of each kind
// makes it false: a column fixed, a side dropped (the row stays), a singleton row, a bound of an integer tightened, an
// explicit zero in A.
TEST(quad_answer_presolve_identity) {
  const auto identity = [](const char* text) {
    const Model m = read_lp_string(text);
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    QpPresolver pre;
    REQUIRE(pre.run(p, Logger(0)) == QpPresolveStatus::Reduced);
    return pre.identity();
  };
  CHECK(identity("Minimize\n obj: x + y + [ x ^2 + y ^2 ] / 2\nSubject To\n c: x + y >= 2\n d: x - y <= 1\nEnd\n"));
  CHECK(!identity("Minimize\n obj: x + y + [ x ^2 + y ^2 ] / 2\nSubject To\n c: x + y >= 2\n d: x - y <= 1\n"
                  "Bounds\n x = 3\nEnd\n"));
  CHECK(!identity("Minimize\n obj: x + y + [ x ^2 + y ^2 ] / 2\nSubject To\n c: 2 <= x + y <= 100\n d: x - y <= 1\n"
                  "Bounds\n x <= 10\n y <= 10\nEnd\n"));
  CHECK(!identity("Minimize\n obj: x + y + [ x ^2 + y ^2 ] / 2\nSubject To\n c: x + y >= 2\n s: x <= 4\nEnd\n"));
  CHECK(!identity("Minimize\n obj: x + y + [ x ^2 + y ^2 ] / 2\nSubject To\n c: x + 2 y <= 7\n d: x - y >= -3\n"
                  "Bounds\n x <= 10\nGenerals\n y\nEnd\n"));
  {
    const Model m = read_lp_string("Minimize\n obj: x + y + [ x ^2 + y ^2 ] / 2\nSubject To\n c: x + y >= 2\n"
                                   " d: x - y <= 1\nEnd\n");
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    p.A = SparseMatrix::from_triplets(2, 2, {0, 0, 1, 1}, {0, 1, 0, 1}, {1.0, 1.0, 1.0, -1.0});
    QpPresolver pre;
    REQUIRE(pre.run(p, Logger(0)) == QpPresolveStatus::Reduced);
    CHECK(pre.identity());
    p.A.value[1] = 0.0;  // d: x's coefficient an explicit 0, which the reduced problem leaves out
    REQUIRE(pre.run(p, Logger(0)) == QpPresolveStatus::Reduced);
    CHECK(!pre.identity());
  }
}

// MILP_IMPLINT_QUAD (T-1328; presolve/implied_int.hpp): on by default since T-1389, read per call. The dual rule reads the
// linear rows of a column; with the switch it leaves out the columns that a quadratic row or a product holds too.
// Columns: 0 z, 1 u, 2 v, 3 t, 4 n (an integer), 5 e. Linear rows: z >= 0, u - n >= 0, v - n <= 2, t - n >= 1,
// e - 2 n = 1 (the primal rule).
TEST(quad_implied_int_columns) {
  for (const auto& [v, want] : {std::pair<const char*, bool>{nullptr, true}, {"", true}, {"0", false}, {"1", true}}) {
    const milp_test::ScopedEnv e("MILP_IMPLINT_QUAD", v);
    CHECK_EQ(implied_int_quad(), want);
  }
  MipProblem p;
  p.A = SparseMatrix::from_triplets(6, 5, {0, 1, 4, 2, 4, 3, 4, 5, 4}, {0, 1, 1, 2, 2, 3, 3, 4, 4},
                                    {1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -2.0});
  p.cost.assign(6, 1.0);
  p.col_lb.assign(6, 0.0);
  p.col_ub.assign(6, 5.0);
  p.row_lb = {0.0, 0.0, -kInf, 1.0, 1.0};
  p.row_ub = {kInf, kInf, 2.0, kInf, 1.0};
  p.is_int = {0, 0, 0, 0, 1, 0};
  using Flags = std::vector<char>;
  const Flags all{1, 1, 1, 1, 0, 1};
  const milp_test::ScopedEnv on("MILP_IMPLINT_QUAD", "1");
  CHECK(nonlinear_columns(p).empty());
  CHECK(detect_implied_integers(p) == all);  // a linear problem: as without the switch
  MipProblem rows = p, products = p;
  QuadRow q;  // -z + 0.1 u^2 + 0.15 v^2 + 0.5 e^2 <= 0
  q.idx = {0}, q.val = {-1.0};
  q.qi = {1, 2, 5}, q.qj = {1, 2, 5}, q.qc = {0.1, 0.15, 0.5};
  q.hi = 0.0;
  rows.quad_rows.push_back(q);
  Bilinear b;  // z = u v
  b.w = 0, b.x = 1, b.y = 2;
  products.bilinear.push_back(b);
  CHECK(nonlinear_columns(rows) == (Flags{1, 1, 1, 0, 0, 1}));
  CHECK(nonlinear_columns(products) == (Flags{1, 1, 1, 0, 0, 0}));
  // t keeps the dual rule and e, by its equation, the primal one.
  for (const MipProblem* m : {&rows, &products}) {
    CHECK(detect_implied_integers(*m) == (Flags{0, 0, 0, 1, 0, 1}));
    CHECK(detect_implied_integers(*m, true, 1e-9, nullptr, 1) == (Flags{0, 0, 0, 1, 0, 1}));  // one-sided too
    const milp_test::ScopedEnv off("MILP_IMPLINT_QUAD", "0");
    CHECK(detect_implied_integers(*m) == all);
  }
}

// The whole solve. row: z only in a quadratic row, its one linear row the solver's tangent z >= 0. obj: the same in the
// objective, which is an epigraph row beside the product. linear: z in a linear row with an integer column too. product:
// no quadratic row but a product. nonconvex: only an objective, its product column's one linear row w >= 0.
TEST(quad_implied_int_solve) {
  const std::string rest = " p: [ u * v ] <= 0.5\n s: u + v >= 1.5\nBounds\n u <= 3\n v <= 3\n";
  const std::string row = " q: - z + [ 0.1 u ^2 + 0.15 v ^2 ] <= 0\n";
  const struct {
    const char* name;
    std::string text;
    double optimum;
  } cases[] = {
      {"row", "Minimize\n obj: z\nSubject To\n" + row + rest + "End\n", 0.1375},
      {"obj", "Minimize\n obj: [ 0.2 u ^2 + 0.3 v ^2 ] / 2\nSubject To\n" + rest + "End\n", 0.1375},
      {"linear", "Minimize\n obj: z\nSubject To\n l: z - y >= -1\n k: u + v + y >= 2.5\n" + row + rest +
                     " y <= 1\nGenerals\n y\nEnd\n", 0.1375},
      {"product", "Minimize\n obj: x + y\nSubject To\n e: [ x * y ] = 2.5\n a: x - n >= -3\n b: y - k >= -3\n"
                  "Bounds\n n <= 5\n k <= 5\nGenerals\n n k\nEnd\n", 2.0 * std::sqrt(2.5)},
      {"nonconvex", "Minimize\n obj: [ 4 a * d ] / 2\nSubject To\n s: a + b + c + d >= 1.25\n r1: a - d <= 0\n"
                    " r2: 2 b - a <= 0.25\n r3: 2 b - c <= 0.25\n r4: 2 c - a <= 0.5\n r5: d - a <= 0.25\nEnd\n", 49.0 / 288.0},
  };
  for (const auto& c : cases) {
    const Model m = read_lp_string(c.text);
    SolveResult off;
    {
      const milp_test::ScopedEnv none("MILP_IMPLINT_QUAD", "0");
      off = solve(m, quiet());
    }
    const milp_test::ScopedEnv e("MILP_IMPLINT_QUAD", "1");
    const SolveResult on = solve(m, quiet());
    std::printf("  %s: %.8g, without the switch %.8g\n", c.name, on.objective, off.objective);
    CHECK(on.status == Status::Optimal);
    CHECK_NEAR(on.objective, c.optimum, 1e-5);
    CHECK(check_quad_answer(m, on.x).holds());
  }
}

// Least squares over four integers in 0 .. 3 as one quadratic row, z >= |A x - b|^2, against all points. A is in halves and
// b whole (A x = b at a point in halves), so the tangent at 0 is whole and the values are quarters. z >= 2 k - side with a
// bonus of 2 or 3 per k holds the relaxation's z above the row: a tangent there would have fractions and stop the rule.
TEST(quad_implied_int_enumeration) {
  std::mt19937_64 rng(1328);
  const auto draw = [&rng](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<uint64_t>(hi - lo + 1)); };
  const milp_test::ScopedEnv e("MILP_IMPLINT_QUAD", "1");
  const auto term = [](double c, const std::string& what) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), " %c %.10g ", c < 0.0 ? '-' : '+', std::abs(c));
    return buf + what;
  };
  SolverParams params = quiet();
  params.mip_rel_gap = 1e-5;  // at 1e-6 some end NUMERIC, switch or not: the point moved onto the row is 1e-6 worse
  int wrong = 0;
  for (int no = 0; no < 120; ++no) {
    const int terms = draw(4, 7), side = draw(0, 8), bonus = draw(2, 3);
    double at[4], a[7][4] = {}, b[7] = {}, constant = 0.0;
    for (double& v : at) v = 0.5 * draw(1, 5);
    for (int t = 0; t < terms; ++t) {
      do {
        b[t] = 0.0;
        for (int i = 0; i < 4; ++i) a[t][i] = 0.5 * draw(-6, 6), b[t] += a[t][i] * at[i];
      } while (b[t] != std::round(b[t]));
      constant += b[t] * b[t];
    }
    std::string lin, quad;
    for (int i = 0; i < 4; ++i) {
      const std::string xi = "x" + std::to_string(i);
      double l = 0.0;
      for (int t = 0; t < terms; ++t) l -= 2.0 * a[t][i] * b[t];
      lin += term(l, xi);
      for (int j = 0; j <= i; ++j) {
        double q = 0.0;
        for (int t = 0; t < terms; ++t) q += (i == j ? 1.0 : 2.0) * a[t][i] * a[t][j];
        if (q != 0.0) quad += i == j ? term(q, xi + " ^2") : term(q, xi + " * x" + std::to_string(j));
      }
    }
    if (quad.empty()) continue;
    double best = kInf;
    for (int point = 0; point < 256; ++point) {
      const int x[4] = {point % 4, point / 4 % 4, point / 16 % 4, point / 64};
      double z = 0.0;
      for (int t = 0; t < terms; ++t) {
        const double r = a[t][0] * x[0] + a[t][1] * x[1] + a[t][2] * x[2] + a[t][3] * x[3] - b[t];
        z += r * r;
      }
      for (int k = 0; k <= 4; ++k) best = std::min(best, std::max(z, 2.0 * k - side) - bonus * k);
    }
    const std::string text = "Minimize\n obj: z - " + std::to_string(bonus) + " k\nSubject To\n q: - z" + lin + " + [" + quad +
                             "] <= " + term(-constant, "").substr(1) + "\n l: z - 2 k >= " + std::to_string(-side) +
                             "\nBounds\n x0 <= 3\n x1 <= 3\n x2 <= 3\n x3 <= 3\n k <= 4\nGenerals\n x0 x1 x2 x3 k\nEnd\n";
    const Model m = read_lp_string(text);
    const double tol = 2e-5 * std::max(1.0, std::abs(best));
    {
      const milp_test::ScopedEnv off("MILP_IMPLINT_QUAD", "0");
      const SolveResult r = solve(m, params);
      if (r.status == Status::Optimal && r.objective > best + tol) ++wrong;
    }
    const SolveResult r = solve(m, params);
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, best, tol);
    CHECK(r.has_solution && check_quad_answer(m, r.x).holds());
  }
  std::printf("  without the switch %d of 120 are OPTIMAL above the optimum\n", wrong);
}

// A convex objective over linear rows, on the outer approximation (MILP_MIQP_OA=1; at defaults the MIQP race runs it when
// there are two threads): there the objective is a quadratic row whose column has cost 1 and no linear row of its own. Two
// loads of binaries, exactly `need` of them in the first, the squared difference divided by den, against all choices.
TEST(quad_implied_int_convex_objective) {
  std::mt19937_64 rng(13280);
  const auto draw = [&rng](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<uint64_t>(hi - lo + 1)); };
  const milp_test::ScopedEnv oa("MILP_MIQP_OA", "1");
  const milp_test::ScopedEnv e("MILP_IMPLINT_QUAD", "1");
  int wrong = 0;
  for (int no = 0; no < 40; ++no) {
    const int n = draw(6, 11), need = draw(2, n - 2), den = draw(0, 1) ? 100 : 1000;
    std::vector<int> w(static_cast<size_t>(n));
    int total = 0;
    for (int& v : w) v = draw(1, 40), total += v;
    double best = kInf;
    for (int point = 0; point < (1 << n); ++point) {
      int load = 0, count = 0;
      for (int i = 0; i < n; ++i) {
        if (point >> i & 1) load += w[static_cast<size_t>(i)], ++count;
      }
      if (count == need) best = std::min(best, static_cast<double>((2 * load - total) * (2 * load - total)) / den);
    }
    const std::string c = std::to_string(2.0 / den), c2 = std::to_string(4.0 / den), all = std::to_string(total);
    std::string load, count, names;
    for (int i = 0; i < n; ++i) {
      const std::string xi = "x" + std::to_string(i);
      load += " + " + std::to_string(w[static_cast<size_t>(i)]) + " " + xi;
      count += " + " + xi;
      names += " " + xi;
    }
    const Model m = read_lp_string("Minimize\n obj: [ " + c + " a ^2 - " + c2 + " a * b + " + c + " b ^2 ] / 2\nSubject To\n la:" +
                                   load + " - a = 0\n lb: a + b = " + all + "\n c:" + count + " = " + std::to_string(need) +
                                   "\nBounds\n a <= " + all + "\n b <= " + all + "\nBinaries\n" + names + "\nEnd\n");
    {
      const milp_test::ScopedEnv off("MILP_IMPLINT_QUAD", "0");
      const SolveResult r = solve(m, quiet());
      if (r.status == Status::Optimal && r.objective > best + 1e-4) ++wrong;
    }
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, best, 1e-5);
  }
  std::printf("  without the switch %d of 40 are OPTIMAL above the optimum\n", wrong);
}
