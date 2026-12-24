// The time limit of the fuzz tests' solves and the answer check's ending of them (fuzz_limit.hpp, T-0667, T-0670).

#include <cmath>
#include <string>

#include "fuzz_limit.hpp"
#include "judge_process.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/solver/answer_check.hpp"
#include "test_framework.hpp"

using namespace milp;

TEST(fuzz_time_limit_reads_the_environment) {
  milp_test::ScopedEnv env("MILP_FUZZ_TIME_LIMIT", nullptr);
  CHECK(milp_test::fuzz_time_limit() == 300.0);
  CHECK(milp_test::fuzz_time_limit_setting().empty());
  env.set("MILP_FUZZ_TIME_LIMIT", "2.5");
  CHECK(milp_test::fuzz_time_limit() == 2.5);
  CHECK(milp_test::fuzz_time_limit_setting() == ", time limit 2.5 s");
  env.set("MILP_FUZZ_TIME_LIMIT", "0");
  CHECK(std::isinf(milp_test::fuzz_time_limit()));
  CHECK(milp_test::fuzz_time_limit_setting() == ", no time limit");
  for (const char* no_number : {"-1", "nan", "2 min", "x"}) {
    env.set("MILP_FUZZ_TIME_LIMIT", no_number);
    CHECK(milp_test::fuzz_time_limit() == 300.0);
  }
}

TEST(fuzz_case_at_the_time_limit_counts_once) {
  milp_test::FuzzCase::take_count();
  SolveResult at_limit, at_nodes;
  at_limit.status = Status::TimeLimit;
  at_nodes.status = Status::NodeLimit;
  {
    const milp_test::FuzzCase outer("", "-", 7, 2.0);
    {
      const milp_test::FuzzCase inner("", "-", 7, 2.0);
      CHECK(!milp_test::FuzzCase::note(at_nodes, "no presolve"));
      CHECK(milp_test::FuzzCase::note(at_limit, "judge"));
      CHECK(milp_test::FuzzCase::note(at_limit, "judge"));
    }
    CHECK(milp_test::FuzzCase::noted("judge") && !milp_test::FuzzCase::noted("no presolve"));
    CHECK(milp_test::FuzzCase::note(at_limit, "reference"));
  }
  { const milp_test::FuzzCase next("", "-", 8, 2.0); CHECK(!milp_test::FuzzCase::noted("judge")); }
  CHECK(milp_test::FuzzCase::note(at_limit, "judge"));  // outside a case: the status alone
  CHECK_EQ(milp_test::FuzzCase::take_count(), 1);
  CHECK_EQ(milp_test::FuzzCase::take_count(), 0);
}

namespace {

// x is fixed at 1 and y at 2e-6 by its bounds: r misses its side 2^35 by 2e-6 exactly, which its double sum rounds off
// (half an ulp of 2^35 is 3.8e-6). So the solve is OPTIMAL 1, NUMERIC with the same answer by the answer check, and a
// row scaled by 2^-35 (large false) has no such term: no exact miss above 1e-6 either.
Model missed_row(bool large) {
  return read_lp_string(std::string("Minimize\n obj: x\nSubject To\n r: ") +
                        (large ? "34359738368 x + y <= 34359738368" : "x + 0.0000000000291038304567337 y <= 1") +
                        "\nBounds\n x = 1\n y = 0.000002\nEnd\n");
}

}  // namespace

// fuzz_solve puts back the status that the answer check replaced, and the case is counted once, under the running test.
TEST(fuzz_case_ended_by_the_answer_check) {
  milp_test::FuzzCase::take_checks();
  milp_test::FuzzCase::take_count();
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.presolve = false;
  const Model large = missed_row(true), small = missed_row(false);
  milp_test::ScopedEnv env("MILP_ANSWER_EXACT", "3");
  env.set("MILP_FIXED_SIDE_EXACT", "0");  // it sees the miss itself: INFEASIBLE, and nothing for the answer check
  {
    const SolveResult plain = solve(large, p);
    REQUIRE(plain.status == Status::NumericalError && plain.has_solution);
    CHECK(answer_exact_take_replaced() == Status::Optimal);
    CHECK(!answer_exact_take_replaced().has_value());  // given once
    CHECK(solve(large, p).status == Status::NumericalError);
    CHECK(solve(small, p).status == Status::Optimal);
    CHECK(!answer_exact_take_replaced().has_value());  // the last report left the status
  }
  {
    const milp_test::FuzzCase outer("", "-", 7, 2.0);
    for (const char* name : {"no presolve", "full pipeline", "full pipeline"}) {
      const SolveResult r = milp_test::fuzz_solve(large, p, name);
      CHECK(r.status == Status::Optimal && r.has_solution);
      CHECK_NEAR(r.objective, 1.0, 1e-9);
    }
    CHECK(!milp_test::FuzzCase::noted("full pipeline"));  // (the time limit's)
  }
  {
    const milp_test::FuzzCase next("", "-", 8, 2.0);
    CHECK(milp_test::fuzz_solve(small, p, "no presolve").status == Status::Optimal);
  }
  CHECK_EQ(milp_test::FuzzCase::take_checks(), 1);
  CHECK_EQ(milp_test::FuzzCase::take_checks(), 0);
  CHECK_EQ(milp_test::FuzzCase::take_count(), 0);
  CHECK(milp_test::fuzz_endings() == "; time limit: 0; answer check: 0");
  // Off: no ending, and the status is the search's.
  env.set("MILP_ANSWER_EXACT", "0");
  bool checked = true;
  CHECK(milp_test::solve_unchecked(large, p, &checked).status == Status::Optimal);
  CHECK(!checked);
  // The judge's solve has the search's status whatever the run's switch is, in its process and in this one. Its own
  // process has none of this one's MILP_* variables: MILP_FIXED_SIDE_EXACT at its default (2 since T-0830) sees the
  // miss there, INFEASIBLE; in this one it is held at 0.
  env.set("MILP_ANSWER_EXACT", "2");
  CHECK(milp_test::judge_solve(large, p).status ==
        (milp_test::judge_apart() ? Status::Infeasible : Status::Optimal));
  milp_test::judge_stop();
}

// The limit reaches a solve of the judge's process: a market split that the search does not close in it (40 binaries in
// 4 equations with coefficients below 100 and odd sides; every number is drawn by a fixed recurrence). The inequality
// keeps MILP_LATTICE_EQ away, on by default in the judge's process: it has a point of the equations alone in 0.01 s.
TEST(fuzz_time_limit_reaches_the_judge) {
  ModelBuilder b;
  unsigned x = 12345;
  auto draw = [&x] { return (x = x * 1103515245u + 12345u) >> 16 & 0x7fffu; };
  double sum[4] = {};
  Index row[4];
  double a[4][40];
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 40; ++j) sum[i] += a[i][j] = draw() % 100u;
    const double side = std::floor(sum[i] / 2.0);
    row[i] = b.add_row("r" + std::to_string(i), side, side);
  }
  const Index most = b.add_row("most", -kInf, 39.0);
  for (int j = 0; j < 40; ++j) {
    const Index c = b.add_col("x" + std::to_string(j), 0.0, 0.0, 1.0, VarType::Binary);
    for (int i = 0; i < 4; ++i) b.add_coef(row[i], c, a[i][j]);
    b.add_coef(most, c, 1.0);
  }
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.presolve = false;
  p.deterministic = true;
  p.time_limit = 0.2;
  CHECK(milp_test::judge_solve(b.build(), p).status == Status::TimeLimit);
  milp_test::judge_stop();
}
