// MILP_ANSWER_EXACT_QUAD (T-0787, off; solver/quad_answer.hpp): the returned point of a quadratic model measured
// error-free against the model as read; a point that misses is solved again without presolve, or the status is NUMERIC.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/quad_answer.hpp"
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
  for (const auto& [v, want] : {std::pair<const char*, bool>{nullptr, false}, {"", false}, {"0", false}, {"1", true}}) {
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

// The report's status: with the switch a missed point keeps no status that claims it; without it nothing changes.
TEST(quad_answer_status) {
  const Model m = read_lp_string(kMixed);
  const SolverParams params = quiet();
  for (const bool on : {false, true}) {
    const QuadSwitch e(on ? "1" : nullptr);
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
                                            st == Status::MemoryLimit || st == Status::IterationLimit);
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

// Points that presolve got wrong: the solve without presolve answers.
TEST(quad_answer_solved_again) {
  const QuadSwitch e("1");
  const Model m = read_lp_string(kBigM);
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
TEST(quad_answer_outer_approximation) {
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
    const QuadSwitch e("1");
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
  const QuadSwitch e("1");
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
      const QuadSwitch e(nullptr);
      off = solve(m, quiet());
    }
    {
      const QuadSwitch e("1");
      on = solve(m, quiet());
    }
    CHECK(off.status == Status::Optimal && on.status == off.status);
    CHECK(on.x == off.x && on.objective == off.objective && on.bound == off.bound);
    CHECK_EQ(on.stats.nodes, off.stats.nodes);
    CHECK_EQ(on.stats.lp_iterations, off.stats.lp_iterations);
    CHECK_EQ(on.stats.work, off.stats.work);
  }
}
