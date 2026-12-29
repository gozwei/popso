// MILP_ANSWER_EXACT (T-0665; 3 by default since T-0670): the returned point measured error-free against the model as
// read (solver/answer_check.hpp). 0 nothing, 1 warns, 2 also ends NUMERIC with the answer kept, 3 (T-0668) only where a
// missed row or bound has a term of 2^34 or more, 4 (T-0682) also where the miss is above 1e-6 plus 4 ulp of the row's
// largest term; the solve's path is that of 0. The CLI regressions (tests/cli/test_regressions.py) run it on the known
// wrong answers #5953 and #7051.

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// MILP_ANSWER_EXACT for one scope (read per call; nullptr: unset).
struct AnswerExact : milp_test::ScopedEnv {
  explicit AnswerExact(const char* v) : ScopedEnv("MILP_ANSWER_EXACT", v) {}
};

Index col(const Model& m, const char* name) {
  Index j = 0;
  while (j < m.num_cols() && m.col_names[static_cast<size_t>(j)] != name) ++j;
  REQUIRE(j < m.num_cols());
  return j;
}

// r1: 2^33 x + y <= 2^33 (the miss y, exactly; the double sum rounds to 2 ulp of 2^33 = 3.81e-6). r3: y3 + 1e16 a -
// 1e16 b <= 0 summed in that order (y3 the first column): the double sum is 0 (y3 lost in 1e16), the exact miss y3.
// r4: 2^35 z - w >= 2^35, missed by w.
const char* const kRows =
    "Minimize\n obj: y3 + y + w\nSubject To\n r3: y3 + 10000000000000000 a - 10000000000000000 b <= 0\n"
    " r1: 8589934592 x + y <= 8589934592\n r4: 34359738368 z - w >= 34359738368\n"
    "Bounds\n 0 <= a <= 1\n 0 <= b <= 1\n 0 <= x <= 1\n 0 <= z <= 1\n 1 <= s <= 3\nGeneral\n a b x z\nEnd\n";

}  // namespace

TEST(answer_exact_mode_values) {
  for (const auto& [v, want] : {std::pair<const char*, int>{nullptr, 3}, {"", 3}, {"0", 0}, {"1", 1}, {"2", 2},
                              {"3", 3}, {"4", 4}, {"5", 4}, {"-1", 0}}) {
    const AnswerExact e(v);
    CHECK_EQ(answer_exact_mode(), want);
  }
}

// The measure: rows by Dot2 against their sides, the column bounds, and the rows' largest terms at the point.
TEST(answer_exact_measure) {
  Model m = read_lp_string(kRows);
  const size_t y3 = static_cast<size_t>(col(m, "y3")), a = static_cast<size_t>(col(m, "a")),
               b = static_cast<size_t>(col(m, "b")), x = static_cast<size_t>(col(m, "x")),
               y = static_cast<size_t>(col(m, "y")), z = static_cast<size_t>(col(m, "z")),
               w = static_cast<size_t>(col(m, "w")), s = static_cast<size_t>(col(m, "s"));
  REQUIRE(y3 == 0);
  std::vector<double> p(static_cast<size_t>(m.num_cols()), 0.0);
  p[s] = 1.0, p[z] = 1.0;
  // All rows met; r4 at z = 1 meets its side with a large term (2^35 >= 2^34).
  AnswerCheck c = check_answer_exact(m, p);
  CHECK_EQ(c.rows_missed, 0);
  CHECK_EQ(c.bounds_missed, 0);
  CHECK_EQ(c.rows_large, 1);
  CHECK_EQ(c.worst_row, -1);
  // r3 at y3 = 2e-6, a = b = 1: the double sum 0, the exact miss 2e-6.
  p[y3] = 2e-6, p[a] = 1.0, p[b] = 1.0;
  CHECK(m.violation(p).row == 0.0);
  c = check_answer_exact(m, p);
  CHECK_EQ(c.rows_missed, 1);
  CHECK_EQ(c.rows_large, 2);
  CHECK_EQ(c.worst_row, 0);
  CHECK_NEAR(c.worst_row_miss, 2e-6, 1e-20);
  CHECK(c.worst_row_plain == 0.0);
  CHECK_NEAR(c.worst_row_term, 1e16, 0.0);
  // r1 at x = 1, y = 3e-6: the larger miss (3e-6; the double sum's 3.81e-6), its largest term 2^33 is not large.
  p[x] = 1.0, p[y] = 3e-6;
  c = check_answer_exact(m, p);
  CHECK_EQ(c.rows_missed, 2);
  CHECK_EQ(c.rows_large, 2);
  CHECK_EQ(c.rows_missed_large, 1);  // r3 only, not the worst row
  CHECK_EQ(m.row_names[static_cast<size_t>(c.worst_row)], std::string("r1"));
  CHECK_NEAR(c.worst_row_miss, 3e-6, 1e-20);
  CHECK(c.worst_row_plain > 3.8e-6 && c.worst_row_plain < 3.9e-6);
  CHECK_NEAR(c.worst_row_term, 8589934592.0, 0.0);
  // Within 1e-6 exactly is no miss: y = 1e-6 (r1), y3 = 5e-7 (r3); the >= side: w = 1e-6 meets r4, 1.5e-6 misses.
  p[y] = 1e-6, p[y3] = 5e-7, p[w] = 1e-6;
  c = check_answer_exact(m, p);
  CHECK_EQ(c.rows_missed, 0);
  p[w] = 1.5e-6;
  c = check_answer_exact(m, p);
  CHECK_EQ(c.rows_missed, 1);
  CHECK_EQ(m.row_names[static_cast<size_t>(c.worst_row)], std::string("r4"));
  CHECK_NEAR(c.worst_row_miss, 1.5e-6, 1e-20);
  p[w] = 0.0;
  // Bounds: s in [1, 3]; 3 + 2e-6 misses, 3 + 5e-7 and 1 - 5e-7 do not, 0 does (unless s is semi-continuous).
  for (const auto& [v, missed] : {std::pair<double, bool>{3.0 + 2e-6, true}, {3.0 + 5e-7, false}, {1.0 - 5e-7, false},
                                  {1.0 - 2e-6, true}, {0.0, true}}) {
    p[s] = v;
    c = check_answer_exact(m, p);
    CHECK_EQ(c.bounds_missed, missed ? 1 : 0);
    CHECK_EQ(c.worst_col, missed ? static_cast<Index>(s) : -1);
    CHECK_EQ(c.rows_missed, 0);
    CHECK_EQ(c.bounds_missed_large, 0);
    if (missed) {
      CHECK_NEAR(c.worst_bound_miss, v > 2.0 ? v - 3.0 : 1.0 - v, 1e-15);
    }
  }
  m.col_type[s] = VarType::SemiContinuous;
  p[s] = 0.0;
  CHECK_EQ(check_answer_exact(m, p).bounds_missed, 0);
  p[s] = 0.5;
  CHECK_EQ(check_answer_exact(m, p).bounds_missed, 1);
}

// The report's status: 2, 3, 4 and unset make OPTIMAL, the limits and INTERRUPTED (T-1280) NUMERIC where the point misses
// (here by a row of large terms); 0 and 1 leave it; other statuses stay. The answer and the point are kept.
TEST(answer_exact_report_status) {
  const Model m = read_lp_string(kRows);
  SolverParams params;
  params.verbosity = 0;
  SolveResult r;
  r.has_solution = true;
  r.x.assign(static_cast<size_t>(m.num_cols()), 0.0);
  r.x[static_cast<size_t>(col(m, "s"))] = 1.0;
  r.x[static_cast<size_t>(col(m, "z"))] = 1.0;
  r.objective = 0.0;
  const std::vector<double> met = r.x;
  r.x[0] = 2e-6, r.x[static_cast<size_t>(col(m, "a"))] = 1.0, r.x[static_cast<size_t>(col(m, "b"))] = 1.0;
  const std::vector<double> missed = r.x;
  const Status all[] = {Status::Optimal,       Status::TimeLimit,   Status::NodeLimit,     Status::MemoryLimit,
                        Status::IterationLimit, Status::Interrupted, Status::NumericalError, Status::Unbounded,
                        Status::Unknown};
  for (const char* v : {static_cast<const char*>(nullptr), "0", "1", "2", "3", "4"}) {  // (the missed row: 1e16)
    const AnswerExact e(v);
    for (const Status st : all) {
      for (const bool miss : {false, true}) {
        r.status = st;
        r.x = miss ? missed : met;
        const long long n0 = answer_exact_reports();
        answer_exact_report(m, params, r);
        CHECK_EQ(answer_exact_reports() - n0, !v || v[0] != '0' ? 1LL : 0LL);
        const bool changes = miss && (!v || v[0] >= '2') &&
                             (st == Status::Optimal || st == Status::TimeLimit || st == Status::NodeLimit ||
                              st == Status::MemoryLimit || st == Status::IterationLimit || st == Status::Interrupted);
        CHECK(r.status == (changes ? Status::NumericalError : st));
        CHECK(r.has_solution);
        CHECK(r.x == (miss ? missed : met));
        CHECK(r.objective == 0.0);
      }
    }
  }
  // No point: nothing changes.
  for (const char* v : {"2", "3", "4"}) {
    const AnswerExact e(v);
    r.has_solution = false;
    r.status = Status::Infeasible;
    answer_exact_report(m, params, r);
    CHECK(r.status == Status::Infeasible);
  }
}

// 3 (T-0668): NUMERIC only where a missed row has a term of 2^34 or more at the point, or a missed bound's column a
// value that large. A large term on a row that is met does not count, and the row with one need not be the worst.
TEST(answer_exact_large_term_status) {
  Model m = read_lp_string(kRows);
  const size_t y3 = static_cast<size_t>(col(m, "y3")), a = static_cast<size_t>(col(m, "a")),
               b = static_cast<size_t>(col(m, "b")), x = static_cast<size_t>(col(m, "x")),
               y = static_cast<size_t>(col(m, "y")), z = static_cast<size_t>(col(m, "z")),
               s = static_cast<size_t>(col(m, "s"));
  SolverParams params;
  params.verbosity = 0;
  std::vector<double> met(static_cast<size_t>(m.num_cols()), 0.0);
  met[s] = 1.0, met[z] = 1.0;  // r4 met with a term of 2^35
  const auto status = [&](const char* v, const std::vector<double>& p, Status before) {
    const AnswerExact e(v);
    SolveResult r;
    r.has_solution = true;
    r.x = p;
    r.objective = 7.0;
    r.status = before;
    answer_exact_report(m, params, r);
    CHECK(r.has_solution);
    CHECK(r.x == p || std::isnan(p[y]));
    CHECK(r.objective == 7.0);
    return r.status;
  };
  const auto check = [&](const std::vector<double>& p, bool two, bool three) {
    for (const Status st : {Status::Optimal, Status::TimeLimit, Status::NodeLimit, Status::MemoryLimit,
                            Status::IterationLimit, Status::Interrupted}) {
      CHECK(status("1", p, st) == st);
      CHECK(status("2", p, st) == (two ? Status::NumericalError : st));
      CHECK(status("3", p, st) == (three ? Status::NumericalError : st));
    }
    for (const Status st : {Status::NumericalError, Status::Unbounded}) {
      CHECK(status("3", p, st) == st);
    }
  };
  check(met, false, false);
  std::vector<double> p = met;
  p[x] = 1.0, p[y] = 3e-6;  // r1 missed, its largest term 2^33
  check(p, true, false);
  p[y3] = 2e-6, p[a] = 1.0, p[b] = 1.0;  // and r3, by less, its terms 1e16
  check(p, true, true);
  p[x] = 0.0, p[y] = 0.0;  // r3 alone
  check(p, true, true);
  p = met;
  p[s] = 3.5;  // a bound missed by a small column
  check(p, true, false);
  // At the limit: x = 2 gives r1 a term of exactly 2^34 (and misses r1 and its own bound).
  p = met;
  p[x] = 2.0;
  check(p, true, true);
  // Just below it the term is too small as returned, but not once x is rounded to 2 (MILP_ANSWER_EXACT_ROUND).
  p[x] = std::nextafter(2.0, 0.0);
  check(p, true, true);
  {
    const milp_test::ScopedEnv once("MILP_ANSWER_EXACT_ROUND", "0");
    check(p, true, false);
  }
  // A bound missed by a column of 2^34 or more, in no row.
  m.col_ub[s] = 17179869184.0;
  p = met;
  p[s] = 17179869184.0 + 1.0;
  CHECK_EQ(check_answer_exact(m, p).bounds_missed_large, 1);
  check(p, true, true);
  p[s] = 17179869184.0;
  check(p, false, false);
  // No finite activity: never judged as the tolerance's edge.
  p = met;
  p[y] = std::nan("");
  check(p, true, true);
}

// 4 (T-0682): as 3, and NUMERIC also where a row without a term of 2^34 is missed by more than 1e-6 plus 4 ulp of its
// largest term (a bound: of its column's value), as returned or with the integer columns rounded.
TEST(answer_exact_beyond_status) {
  Model m = read_lp_string(kRows);
  const size_t y3 = static_cast<size_t>(col(m, "y3")), a = static_cast<size_t>(col(m, "a")),
               b = static_cast<size_t>(col(m, "b")), x = static_cast<size_t>(col(m, "x")),
               y = static_cast<size_t>(col(m, "y")), z = static_cast<size_t>(col(m, "z")),
               w = static_cast<size_t>(col(m, "w")), s = static_cast<size_t>(col(m, "s"));
  SolverParams params;
  params.verbosity = 0;
  const auto status = [&](const char* v, const char* round, const std::vector<double>& p) {
    const AnswerExact e(v);
    const milp_test::ScopedEnv e2("MILP_ANSWER_EXACT_ROUND", round);
    SolveResult r;
    r.has_solution = true;
    r.x = p;
    r.status = Status::Optimal;
    answer_exact_report(m, params, r);
    CHECK(r.has_solution);
    CHECK(r.x == p || std::isnan(p[y]));
    return r.status;
  };
  const auto check = [&](const std::vector<double>& p, bool three, bool four) {
    for (const char* round : {"0", "1"}) {
      CHECK(status("3", round, p) == (three ? Status::NumericalError : Status::Optimal));
      CHECK(status("4", round, p) == (four ? Status::NumericalError : Status::Optimal));
    }
  };
  std::vector<double> met(static_cast<size_t>(m.num_cols()), 0.0);
  met[s] = 1.0, met[z] = 1.0;
  check(met, false, false);
  // r1 at x = 1: its largest term 2^33, an ulp of it 2^-19, so the limit is 1e-6 + 2^-17 = 8.63e-6; the miss is y.
  const double limit = 1e-6 + std::ldexp(1.0, -17);
  std::vector<double> p = met;
  p[x] = 1.0;
  for (const auto& [v, beyond] : {std::pair<double, bool>{3e-6, false}, {limit * (1.0 - 1e-12), false},
                                  {limit * (1.0 + 1e-12), true}, {1e-5, true}}) {
    p[y] = v;
    const AnswerCheck c = check_answer_exact(m, p);
    CHECK_EQ(c.rows_missed, 1);
    CHECK_EQ(c.rows_missed_large, 0);
    CHECK_EQ(c.rows_missed_beyond, beyond ? 1 : 0);
    CHECK_EQ(c.beyond_row, beyond ? c.worst_row : -1);
    CHECK(c.beyond_row_miss == (beyond ? c.worst_row_miss : 0.0));
    check(p, false, beyond);
  }
  // A row with a large term is in value 3's class only, whatever the size of its miss; the worst of each apart.
  p[y] = 1e-5, p[y3] = 1.0, p[a] = 1.0, p[b] = 1.0;
  AnswerCheck c = check_answer_exact(m, p);
  CHECK_EQ(c.rows_missed, 2);
  CHECK_EQ(c.rows_missed_large, 1);
  CHECK_EQ(c.rows_missed_beyond, 1);
  CHECK_EQ(m.row_names[static_cast<size_t>(c.worst_row)], std::string("r3"));
  CHECK_EQ(m.row_names[static_cast<size_t>(c.beyond_row)], std::string("r1"));
  CHECK_NEAR(c.beyond_row_miss, 1e-5, 1e-20);
  check(p, true, true);
  // The >= side: r4 at z = 0 (no term but w) is missed by 2^35 + w.
  p = met;
  p[z] = 0.0, p[w] = 1.0;
  CHECK_EQ(check_answer_exact(m, p).rows_missed_beyond, 1);
  check(p, false, true);
  // A bound: s in [1, 3] by 4 ulp of 3 (2^-49) and more; a semi-continuous column at 0 misses nothing.
  p = met;
  for (const auto& [v, beyond] : {std::pair<double, bool>{3.0 + 5e-7, false}, {3.0 + 1.001e-6, true}, {0.5, true}}) {
    p[s] = v;
    c = check_answer_exact(m, p);
    CHECK_EQ(c.bounds_missed_beyond, beyond ? 1 : 0);
    CHECK_EQ(c.beyond_col, beyond ? static_cast<Index>(s) : -1);
    check(p, false, beyond);
  }
  m.col_type[s] = VarType::SemiContinuous;
  p[s] = 0.0;
  CHECK_EQ(check_answer_exact(m, p).bounds_missed_beyond, 0);
  check(p, false, false);
  // At 2^33 the value's own rounding counts: 4 ulp are 7.6e-6, so one ulp (1.9e-6) over the bound is no class of 4's.
  m.col_ub[s] = 8589934592.0;
  p[s] = std::nextafter(8589934592.0, 1e10);
  c = check_answer_exact(m, p);
  CHECK_EQ(c.bounds_missed, 1);
  CHECK_EQ(c.bounds_missed_beyond, 0);
  check(p, false, false);
  // No finite activity is value 3's class.
  p = met;
  p[y] = std::nan("");
  c = check_answer_exact(m, p);
  CHECK_EQ(c.rows_missed_beyond, 0);
  check(p, true, true);
}

// One report per top solve: none for the stages of several objectives or for solve_spatial's inner solves (bounds,
// fix-and-solve), whose statuses the switch must not touch. Answers as without the switch.
TEST(answer_exact_top_solve_only) {
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.deterministic = true;
  params.time_limit = 60.0;
  // Several objectives (two stages).
  Model mo = read_lp_string("Maximize\n obj: x + 2 y\nSubject To\n c1: x + y + z <= 7\n c2: x - y >= -2\n"
                            "Bounds\n 0 <= x <= 10\n 0 <= y <= 5\n 0 <= z <= 1\nGeneral\n x z\nEnd\n");
  Objective second;
  second.name = "second";
  second.cols = {col(mo, "x"), col(mo, "z")};
  second.coefs = {-1.0, 1.0};
  second.priority = -1;
  mo.objectives.push_back(second);
  // A nonconvex row (spatial branch-and-bound): min -x - y with x y <= 1 on [0, 4]^2, -4.25.
  const Model ms = read_lp_string("Minimize\n obj: - x - y\nSubject To\n c1: [ x * y ] <= 1\n"
                                  "Bounds\n 0 <= x <= 4\n 0 <= y <= 4\nEnd\n");
  // A plain MILP.
  const Model mp = read_lp_string("Maximize\n obj: 5 x + 4 y\nSubject To\n c1: 6 x + 4 y <= 24\n c2: x + 2 y <= 6\n"
                                  "General\n x y\nEnd\n");
  for (const Model* m : {static_cast<const Model*>(&mo), &ms, &mp}) {
    SolveResult want;
    {
      const AnswerExact e("0");
      const long long n0 = answer_exact_reports();
      want = solve(*m, params);
      CHECK_EQ(answer_exact_reports() - n0, 0LL);
    }
    for (const char* v : {static_cast<const char*>(nullptr), "1", "2", "3", "4"}) {
      const AnswerExact e(v);
      const long long n0 = answer_exact_reports();
      const SolveResult r = solve(*m, params);
      CHECK_EQ(answer_exact_reports() - n0, 1LL);
      CHECK(r.status == Status::Optimal);
      CHECK(r.status == want.status);
      CHECK(r.has_solution && want.has_solution);
      // The spatial search's inner solves have budgets by the clock: its answer is compared to the gap.
      if (m == &ms) {
        CHECK_NEAR(r.objective, -4.25, 1e-5);
        CHECK_NEAR(want.objective, -4.25, 1e-5);
        continue;
      }
      CHECK(r.objective == want.objective);
      CHECK(r.x == want.x);
      CHECK_EQ(r.stats.nodes, want.stats.nodes);
      CHECK_EQ(r.stats.work, want.stats.work);
    }
  }
}

// T-1280: a solve stopped by the caller whose point the check refuses ends NUMERIC, as at a node limit, with the point
// kept. The model is T-1272's big-38013606 (one equality of binaries with coefficients near 1e11).
TEST(answer_exact_interrupted_solve) {
  SolverParams params;
  params.verbosity = 0;
  params.threads = 1;
  params.deterministic = true;
  params.time_limit = 60.0;
  const Model m = read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t1280_interrupt_refused.mps");
  const auto stop_at_first = [](SolverParams p, std::atomic<bool>& flag) {
    p.interrupt = &flag;
    p.on_incumbent = [&flag](const std::vector<double>&, double, double) {
      flag.store(true);
      return false;
    };
    return p;
  };
  {
    std::atomic<bool> flag{false};
    answer_exact_take_replaced();
    const SolveResult r = solve(m, stop_at_first(params, flag));
    CHECK(flag.load());
    CHECK(answer_exact_take_replaced() == Status::Interrupted);
    CHECK(r.status == Status::NumericalError);
    REQUIRE(r.has_solution);
    CHECK(answer_refused(m, r.x));
  }
  {
    SolverParams p = params;
    p.node_limit = 1;
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::NumericalError);
    REQUIRE(r.has_solution);
    CHECK(answer_refused(m, r.x));
  }
  // A point that holds: INTERRUPTED, and the point.
  const Model held = read_mps(std::string(MILP_SOURCE_DIR) + "/benchmarks/instances/cflp_medium_1.mps");
  std::atomic<bool> flag{false};
  const SolveResult r = solve(held, stop_at_first(params, flag));
  CHECK(flag.load());
  CHECK(r.status == Status::Interrupted);
  CHECK(!answer_exact_take_replaced().has_value());
  REQUIRE(r.has_solution);
  CHECK(!answer_refused(held, r.x));
  CHECK(answer_holds(held, r.x));
}

// MILP_ANSWER_EXACT_ROUND (T-0671; on by default since T-0675): the point is measured again with its integer columns
// rounded.
TEST(answer_exact_round_point) {
  for (const auto& [v, want] : {std::pair<const char*, bool>{nullptr, true}, {"", true}, {"0", false}, {"1", true}}) {
    const milp_test::ScopedEnv e("MILP_ANSWER_EXACT_ROUND", v);
    CHECK(answer_exact_round() == want);
  }
  Model m = read_lp_string("Minimize\n obj: c\nSubject To\n r1: i + k + s + c >= 0\nBounds\n 0 <= i <= 10\n"
                           " 0 <= k <= 10\n 0 <= s <= 10\n 0 <= c <= 10\nGeneral\n i k\nEnd\n");
  const size_t i = static_cast<size_t>(col(m, "i")), k = static_cast<size_t>(col(m, "k")),
               s = static_cast<size_t>(col(m, "s")), c = static_cast<size_t>(col(m, "c"));
  m.col_type[s] = VarType::SemiInteger;
  std::vector<double> p(static_cast<size_t>(m.num_cols()), 0.0);
  p[i] = 3.0, p[c] = 0.25;
  RoundedPoint q = round_integers(m, p);
  CHECK(!q.moved);
  CHECK(q.x == p);
  CHECK_EQ(q.ints_off, 0);
  CHECK(q.largest_off == 0.0);
  p[i] = 3.0 - 5e-7, p[k] = 2.0 + 1e-10, p[s] = 4.0 + 2e-8;
  q = round_integers(m, p);
  CHECK(q.moved);
  CHECK(q.x[i] == 3.0 && q.x[k] == 2.0 && q.x[s] == 4.0 && q.x[c] == 0.25);  // the continuous column stays
  CHECK_EQ(q.ints_off, 2);                                                  // k by 1e-10 only
  CHECK_NEAR(q.largest_off, 5e-7, 1e-15);
  p[i] = std::nan("");
  q = round_integers(m, p);
  CHECK(std::isnan(q.x[i]));
}

// The status follows the worse of the two measurements, by each value's own rule; the returned point is kept.
TEST(answer_exact_round_status) {
  // r1: 2^35 a - 2^35 b <= 0 (terms of 2^35). r2: 1000 d - 1000 e <= 0 (small terms).
  const Model m = read_lp_string("Minimize\n obj: a\nSubject To\n r1: 34359738368 a - 34359738368 b + y <= 0\n"
                                 " r2: 1000 d - 1000 e + z <= 0\nBounds\n 0 <= a <= 5\n 0 <= b <= 5\n 0 <= d <= 5\n"
                                 " 0 <= e <= 5\n 0 <= y <= 9e9\n 0 <= z <= 9\nGeneral\n a b d e\nEnd\n");
  const size_t a = static_cast<size_t>(col(m, "a")), b = static_cast<size_t>(col(m, "b")),
               d = static_cast<size_t>(col(m, "d")), e = static_cast<size_t>(col(m, "e")),
               y = static_cast<size_t>(col(m, "y")), z = static_cast<size_t>(col(m, "z"));
  SolverParams params;
  params.verbosity = 0;
  const double off = std::ldexp(1.0, -21);  // 4.8e-7, exact in every product
  const auto status = [&](const char* exact, const char* round, const std::vector<double>& p) {
    const AnswerExact e1(exact);
    const milp_test::ScopedEnv e2("MILP_ANSWER_EXACT_ROUND", round);
    SolveResult r;
    r.has_solution = true;
    r.x = p;
    r.status = Status::Optimal;
    answer_exact_report(m, params, r);
    CHECK(r.x == p);
    return r.status;
  };
  const auto check = [&](const std::vector<double>& p, bool two, bool three, bool two_round, bool three_round) {
    const auto want = [](bool numeric) { return numeric ? Status::NumericalError : Status::Optimal; };
    CHECK(status(nullptr, "0", p) == want(three));  // MILP_ANSWER_EXACT unset is 3 (T-0670)
    CHECK(status("2", "0", p) == want(two));
    CHECK(status("3", "0", p) == want(three));
    for (const char* on : {static_cast<const char*>(nullptr), "1"}) {  // unset is on (T-0675)
      CHECK(status("0", on, p) == Status::Optimal);                    // nothing with MILP_ANSWER_EXACT=0
      CHECK(status("1", on, p) == Status::Optimal);
      CHECK(status(nullptr, on, p) == want(three_round));
      CHECK(status("2", on, p) == want(two_round));
      CHECK(status("3", on, p) == want(three_round));
    }
  };
  std::vector<double> p(static_cast<size_t>(m.num_cols()), 0.0);
  p[a] = p[b] = p[d] = p[e] = 1.0;
  check(p, false, false, false, false);
  // r1 holds only through b's distance (y = 2^35 2^-21 = 16384): rounded it is missed by 16384, its term 2^35.
  p[b] = 1.0 + off, p[y] = 16384.0;
  check(p, false, false, true, true);
  CHECK_EQ(check_answer_exact(m, p).rows_missed, 0);
  const AnswerCheck c = check_answer_exact(m, round_integers(m, p).x);
  CHECK_EQ(c.rows_missed_large, 1);
  CHECK_NEAR(c.worst_row_miss, 16384.0, 0.0);
  // The same on r2 (miss 4.8e-4, terms of 1000): value 2 only.
  p[b] = 1.0, p[y] = 0.0, p[e] = 1.0 + off, p[z] = 1000.0 * off;
  check(p, false, false, true, false);
  // Value 4 (T-0682) takes it when rounded: 4.8e-4 is far above 1e-6 plus 4 ulp of 1000.
  CHECK_EQ(check_answer_exact(m, round_integers(m, p).x).rows_missed_beyond, 1);
  CHECK(status("4", "0", p) == Status::Optimal);
  CHECK(status("4", "1", p) == Status::NumericalError);
  // The other way round: missed as returned (by 16384), met when rounded. The worse one counts.
  p[e] = 1.0, p[z] = 0.0, p[a] = 1.0 + off;
  CHECK_EQ(check_answer_exact(m, round_integers(m, p).x).rows_missed, 0);
  check(p, true, true, true, true);
}
