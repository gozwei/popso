// MILP_ANSWER_REPAIR (T-0825; 1 by default since T-0938): a returned point that misses a row by the double its wide column
// sits on is moved to the neighbouring one (solver/answer_repair.hpp). The CLI regressions
// (tests/cli/test_regressions.py) run it on the two models it is for, chain 71803 #820 and 7242 #1128 with
// MILP_SINGLETON_OUT=1.

#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/answer_repair.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// #820's singleton row 44.5 x <= 7582801029.5: the double next to the quotient meets it by 1.04e-7, the one above misses
// it by 1.22e-6.
const double kInner = 170400023.13483146;
const double kOuter = std::nextafter(kInner, kInf);

size_t col(const Model& m, const char* name) {
  size_t j = 0;
  while (j < m.col_names.size() && m.col_names[j] != name) ++j;
  REQUIRE(j < m.col_names.size());
  return j;
}

bool misses(const Model& m, const std::vector<double>& x) {
  const AnswerCheck c = check_answer_exact(m, x);
  return c.rows_missed + c.bounds_missed > 0;
}

SolveResult result(const Model& m, std::vector<double> x, Status status = Status::Optimal) {
  SolveResult r;
  r.status = status;
  r.has_solution = true;
  r.x = std::move(x);
  r.objective = m.objective_value(r.x);
  r.bound = r.objective;
  return r;
}

SolverParams exact_gap() {
  SolverParams p;
  p.verbosity = 0;
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 0.0;
  return p;
}

// The repair leaves the point, the objective and the status.
void check_kept(const Model& m, const SolverParams& p, const SolveResult& before, bool missed) {
  SolveResult r = before;
  const AnswerRepair a = repair_answer(m, p, r);
  CHECK(a.missed == missed);
  CHECK(!a.taken);
  CHECK(r.x == before.x);
  CHECK(r.objective == before.objective);
  CHECK(r.bound == before.bound);
  CHECK(r.status == before.status);
}

}  // namespace

TEST(answer_repair_switch) {
  for (const auto& [v, mode] : {std::pair<const char*, int>{nullptr, 1}, {"0", 0}, {"1", 1}, {"2", 2}, {"7", 2},
                                {"-1", 0}, {"on", 0}}) {
    const milp_test::ScopedEnv e("MILP_ANSWER_REPAIR", v);
    CHECK_EQ(answer_repair_mode(), mode);
  }
#ifndef _WIN32
  // An empty value means 0. Windows has no empty variable: _putenv_s(name, "") removes it, and the default (1) holds.
  const milp_test::ScopedEnv e("MILP_ANSWER_REPAIR", "");
  CHECK_EQ(answer_repair_mode(), 0);
#endif
}

// #820's row alone: the point goes to the double inside, its objective (worse by one ulp of its term) with it. The step
// in the solver does it with the switch only, at 1 (nothing set too) only where MILP_SINGLETON_OUT moved a bound of the
// solve or MILP_SUBST_ROUNDOFF changed a coefficient or side of it (T-0867), and presolve forced no row by its slack in
// doubles alone, and counts it.
TEST(answer_repair_singleton_row) {
  const Model m = read_lp_string(
      "Minimize\n obj: -0.0078125 x\nSubject To\n r: 44.5 x <= 7582801029.5\nBounds\n 0 <= x <= 170400087\nEnd\n");
  REQUIRE(misses(m, {kOuter}));
  REQUIRE(!misses(m, {kInner}));
  const SolveResult before = result(m, {kOuter});
  for (const Status st : {Status::Optimal, Status::TimeLimit, Status::NumericalError}) {
    SolveResult r = before;
    r.status = st;
    const AnswerRepair a = repair_answer(m, exact_gap(), r);
    CHECK(a.missed);
    CHECK(a.taken);
    CHECK_EQ(a.trials, 1);
    CHECK_EQ(a.others, 0);
    CHECK(a.from == kOuter && a.to == kInner);
    CHECK(r.x == std::vector<double>{kInner});
    CHECK(r.objective == -0.0078125 * kInner);
    CHECK(r.bound == before.bound);
    CHECK(r.status == st);  // the answer check decides it, after the repair
  }
  for (const char* v : {static_cast<const char*>(nullptr), "0", "1", "2"}) {
    for (int c = 0; c < 8; ++c) {
      const long long bounds = c & 1, rows = c >> 1 & 1, coefs = c >> 2 & 1;
      const milp_test::ScopedEnv e("MILP_ANSWER_REPAIR", v);
      const int mode = v ? v[0] - '0' : 1;
      const long long on = mode == 2 || (mode == 1 && bounds + coefs > 0 && rows == 0) ? 1 : 0;
      const AnswerRepairCounts n0 = answer_repair_counts();
      SolveResult r = before;
      r.stats.presolve.singleton_out = bounds;
      r.stats.presolve.subst_roundoff = coefs;
      r.stats.presolve.forcing_short = rows;
      answer_repair_step(m, exact_gap(), r);
      const AnswerRepairCounts n = answer_repair_counts();
      CHECK(r.x[0] == (on ? kInner : kOuter));
      CHECK_EQ(n.missed - n0.missed, on);
      CHECK_EQ(n.tried - n0.tried, on);
      CHECK_EQ(n.taken - n0.taken, on);
    }
  }
  // Without a miss nothing changes; nor where the status says that the point is no answer.
  check_kept(m, exact_gap(), result(m, {kInner}), false);
  check_kept(m, exact_gap(), result(m, {kOuter}, Status::Unbounded), false);
  SolveResult none = before;
  none.has_solution = false;
  check_kept(m, exact_gap(), none, false);
}

// The move breaks an equation, whose other continuous column is set again. That costs 2.08 in the objective: taken only
// where the requested gap holds against the bound.
TEST(answer_repair_other_column_and_gap) {
  const Model m = read_lp_string(
      "Minimize\n obj: -1000000 y\nSubject To\n r: 44.5 x <= 7582801029.5\n e: 100 x - y = 17040002313\n"
      "Bounds\n 0 <= x <= 170400087\n y free\nEnd\n");
  const size_t x = col(m, "x"), y = col(m, "y");
  std::vector<double> p(2, 0.0);
  p[x] = kOuter, p[y] = std::fma(100.0, kOuter, -17040002313.0);  // 0.48314881..: e holds exactly
  REQUIRE(check_answer_exact(m, p).rows_missed == 1);
  const SolveResult before = result(m, p);
  check_kept(m, exact_gap(), before, true);
  SolverParams wide = exact_gap();
  wide.mip_rel_gap = 1e-4;  // 48 at this objective
  SolveResult r = before;
  r.bound = -kInf;
  check_kept(m, wide, r, true);
  r = before;
  const AnswerRepair a = repair_answer(m, wide, r);
  REQUIRE(a.taken);
  CHECK_EQ(static_cast<size_t>(a.col), x);
  CHECK_EQ(a.others, 1);
  CHECK(r.x[x] == kInner);
  CHECK(r.x[y] < p[y]);
  CHECK_NEAR(r.x[y], p[y], 3e-6);
  CHECK_NEAR(a.worse, 2.08, 0.02);
  CHECK(!misses(m, r.x));
  CHECK(r.objective == m.objective_value(r.x));
}

// 1000 x = 170400023134.5: no double meets it within 1e-6. The old answer stays, bit for bit.
TEST(answer_repair_no_neighbour) {
  const Model m = read_lp_string(
      "Minimize\n obj: x\nSubject To\n r: 1000 x = 170400023134.5\nBounds\n 0 <= x <= 170400087\nEnd\n");
  const double q = 170400023134.5 / 1000.0;
  for (const double v : {std::nextafter(q, 0.0), q, std::nextafter(q, kInf)}) REQUIRE(misses(m, {v}));
  for (const Status st : {Status::Optimal, Status::TimeLimit, Status::NumericalError}) {
    check_kept(m, exact_gap(), result(m, {q}, st), true);
  }
}

// Integer columns stay, also where one is the widest of the row and its neighbour would do, and where it came back off
// its integer (then the point is measured with the integers rounded too, and only that misses here).
TEST(answer_repair_integers_stay) {
  {
    const Model m = read_lp_string(
        "Minimize\n obj: x\nSubject To\n r: 44.5 x + k <= 1107094428805.5\nBounds\n 0 <= x <= 170400087\n"
        " 0 <= k <= 2000000000000\nGeneral\n k\nEnd\n");
    const size_t x = col(m, "x"), k = col(m, "k");
    std::vector<double> p(2, 0.0);
    p[x] = kOuter, p[k] = 1099511627776.0;  // 2^40
    REQUIRE(check_answer_exact(m, p).rows_missed == 1);
    SolveResult r = result(m, p);
    const AnswerRepair a = repair_answer(m, exact_gap(), r);
    CHECK(a.taken);
    CHECK_EQ(static_cast<size_t>(a.col), x);
    CHECK(r.x[x] == kInner);
    CHECK(r.x[k] == p[k]);
  }
  {
    const Model m = read_lp_string(
        "Minimize\n obj: k\nSubject To\n r: k + l <= 1\nBounds\n 0 <= k <= 3\n 0 <= l <= 3\nGeneral\n k l\nEnd\n");
    SolveResult r = result(m, {1.0, 1.0});
    const AnswerRepair a = repair_answer(m, exact_gap(), r);
    CHECK(a.missed);
    CHECK(!a.taken);
    CHECK_EQ(a.trials, 0);
    CHECK(r.x == (std::vector<double>{1.0, 1.0}));
  }
  {
    const Model m = read_lp_string(
        "Minimize\n obj: x\nSubject To\n r: 44.5 x + 1000 n <= 7582802029.5\nBounds\n 0 <= x <= 170400087\n"
        " 0 <= n <= 3\nGeneral\n n\nEnd\n");
    const size_t x = col(m, "x"), n = col(m, "n");
    std::vector<double> p(2, 0.0);
    p[x] = kOuter, p[n] = 1.0 - 1e-9;
    REQUIRE(!misses(m, p));
    REQUIRE(misses(m, round_integers(m, p).x));
    SolveResult r = result(m, p);
    const AnswerRepair a = repair_answer(m, exact_gap(), r);
    CHECK(a.taken);
    CHECK(r.x[x] == kInner);
    CHECK(r.x[n] == p[n]);
    CHECK(!misses(m, r.x));
    CHECK(!misses(m, round_integers(m, r.x).x));
  }
}

// Models with a logical constraint, a quadratic term or several objectives are left alone.
TEST(answer_repair_left_alone) {
  Model m = read_lp_string(
      "Minimize\n obj: -0.0078125 x\nSubject To\n r: 44.5 x <= 7582801029.5\nBounds\n 0 <= x <= 170400087\nEnd\n");
  const SolveResult before = result(m, {kOuter});
  Model semi = m;
  semi.col_type[0] = VarType::SemiContinuous;
  check_kept(semi, exact_gap(), before, false);
  Model quad = m;
  quad.add_q(0, 0, 1e-9);
  check_kept(quad, exact_gap(), before, false);
  Model several = m;
  several.objectives.emplace_back();
  check_kept(several, exact_gap(), before, false);
}

// A bound missed by one ulp of a column of 2^34: the neighbour is the bound.
TEST(answer_repair_bound) {
  const Model m = read_lp_string(
      "Maximize\n obj: x\nSubject To\n r: x - y <= 17179869184\nBounds\n 0 <= x <= 17179869184\n 0 <= y <= 1\nEnd\n");
  std::vector<double> p(2, 0.0);
  p[col(m, "x")] = std::nextafter(17179869184.0, kInf);
  p[col(m, "y")] = 1.0;
  REQUIRE(check_answer_exact(m, p).bounds_missed == 1);
  SolveResult r = result(m, p);
  const AnswerRepair a = repair_answer(m, exact_gap(), r);
  CHECK(a.taken);
  CHECK(r.x[col(m, "x")] == 17179869184.0);
  CHECK(r.x[col(m, "y")] == 1.0);
}
