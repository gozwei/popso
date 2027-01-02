// MILP_START_CHECK (T-1357; on by default since T-1389; SearchOptions::start_checked and solver/start.hpp): a start that
// the search refuses gives its objective as a cutoff only where a check of the whole model stands behind it, whoever made
// the start: the user, on a model with quadratic terms, or the spatial search's own fix-and-solve. With the switch off the
// objective is kept all the same: INFEASIBLE, or an answer above the optimum (T-1333, rule S7).

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "milp/io/lp_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/quad_answer.hpp"
#include "milp/solver/solver.hpp"
#include "milp/solver/start.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

const double kNan = std::numeric_limits<double>::quiet_NaN();

struct Case {
  const char* name;
  std::string lp;
  std::vector<double> start;  // misses the model
  double optimum;
  const char* env;  // a switch set to the value, or none
  const char* value;
};

// Seven assets (percent), at most four held, 5 to 30 percent each, return at least 9. The start is the optimum of the old
// target 5 and misses the return row alone. Both optima by all sets of four assets in exact fractions: 506462840/126121.
Case portfolio() {
  const double f[7] = {2.0, 1.7, 2.0, 1.7, -0.9, -0.8, -0.8}, d[7] = {2.8, 1.5, 2.4, 2.1, 1.8, 0.7, 1.5};
  const double r[7] = {7.5, 10.1, 7.0, 11.2, 8.5, 6.7, 8.9};
  const auto num = [](double v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%+.4g ", v);
    return std::string(b);
  };
  std::string obj, all, ret = " ret:", held, link, bounds, bin;
  for (int i = 0; i < 7; ++i) {
    const std::string x = "x" + std::to_string(i + 1), z = "z" + std::to_string(i + 1);
    for (int j = i; j < 7; ++j) {
      const double q = f[i] * f[j] * (i == j ? 2 : 4) + (i == j ? 2 * d[i] : 0.0);
      obj += num(q) + x + (i == j ? " ^2 " : " * x" + std::to_string(j + 1) + " ");
    }
    all += " + " + x, held += " + " + z, ret += " " + num(r[i]) + x;
    link += " up" + x + ": " + x + " - 30 " + z + " <= 0\n lo" + x + ": " + x + " - 5 " + z + " >= 0\n";
    bounds += " 0 <= " + x + " <= 30\n", bin += " " + z;
  }
  return {"portfolio",
          "Minimize\n risk: [ " + obj + "] / 2\nSubject To\n" + link + " all:" + all + " = 100\n held:" + held + " <= 4\n" + ret +
              " >= 900\nBounds\n" + bounds + "Binaries\n" + bin + "\nEnd\n",
          {},
          506462840.0 / 126121.0,
          "MILP_MIQP_OA",
          "1"};
}

std::vector<double> portfolio_start(const Model& m) {
  const double x[7] = {0, 30, 0, 0, 17.97583081570997, 30, 22.02416918429003};
  std::vector<double> s(static_cast<size_t>(m.num_cols()), 0.0);
  for (size_t j = 0; j < s.size(); ++j) {
    const std::string& n = m.col_names[j];
    const double v = x[n[1] - '1'];
    s[j] = n[0] == 'x' ? v : v > 0 ? 1.0 : 0.0;
  }
  return s;
}

const char* kProduct = "Minimize\n obj: x + y\nSubject To\n c: [ x * y ] = 4\nBounds\n 1 <= x <= 4\n 1 <= y <= 4\nEnd\n";
const char* kDisc = "Minimize\n obj: 2 x + 3 z\nSubject To\n need: x + z >= 5\n disc: [ x ^2 + z ^2 ] <= 25\n"
                    "Bounds\n 0 <= x <= 5\n 0 <= z <= 5\nGenerals\n x\nEnd\n";
// A product with an integer factor of a wide range, which stays a product.
const char* kFactor = "Minimize\n obj: x + y\nSubject To\n p: [ x * y ] = 4000.5\n c: x + 2 y >= 200\n"
                      "Bounds\n 1 <= x <= 1000\n 1 <= y <= 1000\nGenerals\n x\nEnd\n";
const double kFactorOpt = 55.0 + 8001.0 / 110.0;

std::vector<Case> cases() {
  return {{"product", kProduct, {1, 1}, 4, nullptr, nullptr},
          {"disc", kDisc, {1, 1}, 10, nullptr, nullptr},
          {"disc, sides not exact", kDisc, {1, 1}, 10, "MILP_OA_SIDE_EXACT", "0"},
          {"convex objective by outer approximation",
           "Minimize\n obj: [ 2 x ^2 + 2 z ^2 ] / 2\nSubject To\n need: x + z >= 5\nBounds\n 0 <= x <= 10\n 0 <= z <= 10\n"
           "Generals\n x\nEnd\n",
           {1, 1}, 13, "MILP_MIQP_OA", "1"},
          {"convex objective beside a product",
           "Minimize\n obj: [ 2 x ^2 + 2 y ^2 ] / 2\nSubject To\n c: [ x * y ] = 4\nBounds\n 1 <= x <= 4\n 1 <= y <= 4\nEnd\n",
           {1, 1}, 8, nullptr, nullptr},
          {"nonconvex objective",
           "Minimize\n obj: [ - 2 x * y ] / 2\nSubject To\n c: x + y <= 4\nBounds\n 0 <= x <= 3\n 0 <= y <= 3\nEnd\n",
           {3, 3}, -4, nullptr, nullptr},
          {"product with an integer factor, a linear row missed", kFactor, {63, 63.5}, kFactorOpt, nullptr, nullptr},
          portfolio()};
}

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  return p;
}

using Verdict = QuadStart::Verdict;

}  // namespace

TEST(start_check_a_start_that_misses_bounds_nothing) {
  for (const auto& [v, want] : {std::pair<const char*, bool>{nullptr, true}, {"0", false}, {"1", true}}) {
    const milp_test::ScopedEnv e("MILP_START_CHECK", v);
    CHECK_EQ(start_check_enabled(), want);
  }
#ifndef _WIN32
  {
    // An empty value means 0. Windows has no empty variable: _putenv_s(name, "") removes it, and the default (1) holds.
    const milp_test::ScopedEnv e("MILP_START_CHECK", "");
    CHECK(!start_check_enabled());
  }
#endif
  int wrong = 0;  // without the switch
  for (Case& c : cases()) {
    const Model m = read_lp_string(c.lp);
    if (c.start.empty()) c.start = portfolio_start(m);
    REQUIRE(c.start.size() == static_cast<size_t>(m.num_cols()));
    CHECK(!check_quad_answer(m, c.start).holds());
    milp_test::ScopedEnv env("MILP_START_CHECK", "0");
    if (c.env) env.set(c.env, c.value);
    const SolveResult off = solve(m, quiet(), c.start);
    env.set("MILP_START_CHECK", "1");
    const SolveResult on = solve(m, quiet(), c.start);
    std::printf("  %s: off %s %.10g, on %s %.10g, right %.10g\n", c.name, to_string(off.status), off.has_solution ? off.objective : 0.0,
                to_string(on.status), on.has_solution ? on.objective : 0.0, c.optimum);
    wrong += off.status == Status::Infeasible;
    CHECK(on.status == Status::Optimal);
    REQUIRE(on.has_solution);
    CHECK_NEAR(on.objective, c.optimum, 1e-4 * std::abs(c.optimum));
    CHECK(check_quad_answer(m, on.x).holds());
  }
  std::printf("  without the switch INFEASIBLE: %d of %d\n", wrong, static_cast<int>(cases().size()));
}

// Four columns, no start by the user. x y <= 1e6 on the box, so r1 asks for z >= 0.1, and u <= 2e6: the optimum is
// -2e6 + 0.2 at (1, 1e6, 2e6, 0.1), which holds exactly. fix-and-solve's point has x = 1.0000001 and z = 0: both rows hold
// and x passes its bound by 1e-7 only, but the search's column for x y passes its own by 0.1. As the user's start it holds
// by the measure on the model, so only the rule in the search sees it.
TEST(start_check_a_start_of_the_solver_bounds_nothing) {
  const Model m = read_lp_string("Minimize\n obj: - u + 2 z\nSubject To\n r1: z + [ x * y ] = 1000000.1\n"
                                 " r2: z + [ 3 x * y + x * u ] >= 3000000.3\nBounds\n 0 <= x <= 1\n 0 <= y <= 1000000\n"
                                 " 0 <= u <= 2000000\n 0 <= z <= 10000000\nEnd\n");
  std::vector<double> point(4);
  for (size_t j = 0; j < 4; ++j) {
    const std::string& name = m.col_names[j];
    point[j] = name == "x" ? 1.0000001 : name == "y" ? 1e6 : name == "u" ? 2e6 : 0.0;
  }
  CHECK(check_quad_start(m, point).verdict == Verdict::Holds);
  for (const std::vector<double>& start : {std::vector<double>{}, point}) {
    milp_test::ScopedEnv env("MILP_START_CHECK", "0");
    const SolveResult off = solve(m, quiet(), start);
    env.set("MILP_START_CHECK", "1");
    const SolveResult on = solve(m, quiet(), start);
    std::printf("  %s: off %s %.10g, on %s %.10g, right -1999999.8\n", start.empty() ? "no start" : "its point as start",
                to_string(off.status), off.has_solution ? off.objective : 0.0, to_string(on.status),
                on.has_solution ? on.objective : 0.0);
    CHECK(on.status == Status::Optimal);
    REQUIRE(on.has_solution);
    CHECK_NEAR(on.objective, -1999999.8, 2.0);
    CHECK(check_quad_answer(m, on.x).holds());
  }
}

// The rule itself, in one search: min x + y with x + y >= 3, whole numbers in [0, 10], the start (1, 0) of objective 1.
TEST(start_check_rule_in_the_search) {
  const Model m = read_lp_string("Minimize\n obj: x + y\nSubject To\n r: x + y >= 3\nBounds\n x <= 10\n y <= 10\nGenerals\n x y\nEnd\n");
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  const auto run = [&](const char* on, bool checked, double x, double y) {
    milp_test::ScopedEnv env("MILP_START_CHECK", on);
    SearchOptions opts;
    opts.check_resident = opts.feasibility_jump = false;
    opts.start = {x, y};
    opts.start_checked = checked;
    return branch_and_bound(p, quiet(), Logger(0), Timer(), opts);
  };
  CHECK(!run("0", false, 1, 0).has_solution);  // before: its objective prunes the optimum
  CHECK(!run("1", true, 1, 0).has_solution);       // its maker says that it holds on the model: it bounds
  const MipResult r = run("1", false, 1, 0);
  CHECK(r.status == Status::Optimal && r.has_solution);
  CHECK_NEAR(r.objective, 3.0, 1e-9);
  // A start that the search takes is its incumbent in every form.
  for (const bool checked : {false, true}) CHECK_NEAR(run("1", checked, 1, 2).objective, 3.0, 1e-9);
}

// A linear model's start was checked before presolve: the switch changes nothing there, whatever the search makes of it.
TEST(start_check_leaves_linear_models_alone) {
  const Model m = read_lp_string("Maximize\n obj: 5 a + 4 b + 3 c + 7 d + 2 e\nSubject To\n r1: 2 a + 3 b + c + 4 d + e <= 9\n"
                                 " r2: 4 a + b + 2 c + 3 d + 2 e <= 11\n r3: 3 a + 4 b + 2 c + d + e <= 8\nBounds\n a <= 3\n b <= 3\n"
                                 " c <= 3\n d <= 3\n e <= 3\nGenerals\n a b c d e\nEnd\n");
  for (const std::vector<double>& start : {std::vector<double>{1, 0, 0, 1, 0}, std::vector<double>{3, 3, 3, 3, 3},
                                           std::vector<double>{0, 0, 0, 0, 0}}) {
    milp_test::ScopedEnv env("MILP_START_CHECK", "0");
    const SolveResult off = solve(m, quiet(), start);
    env.set("MILP_START_CHECK", "1");
    const SolveResult on = solve(m, quiet(), start);
    CHECK(on.status == Status::Optimal && off.status == Status::Optimal);
    CHECK(on.objective == off.objective && on.stats.nodes == off.stats.nodes &&
          on.stats.lp_iterations == off.stats.lp_iterations);
  }
}

TEST(start_check_a_start_that_holds_still_bounds) {
  const Model m = read_lp_string(kFactor);
  const std::vector<double> best = {55.0, 8001.0 / 110.0};
  milp_test::ScopedEnv env("MILP_START_CHECK", "0");
  const SolveResult off = solve(m, quiet(), best);
  env.set("MILP_START_CHECK", "1");
  const SolveResult none = solve(m, quiet()), on = solve(m, quiet(), best);
  std::printf("  nodes: no start %lld, the optimum as start %lld, the same without the switch %lld\n", static_cast<long long>(none.stats.nodes),
              static_cast<long long>(on.stats.nodes), static_cast<long long>(off.stats.nodes));
  for (const SolveResult* r : {&none, &on, &off}) {
    CHECK(r->status == Status::Optimal);
    CHECK_NEAR(r->objective, kFactorOpt, 1e-4 * kFactorOpt);
  }
  CHECK(on.stats.nodes <= none.stats.nodes);
  CHECK(on.stats.nodes == off.stats.nodes && on.objective == off.objective);
  // popso's own answers hold within the tolerance only, often a little better than the optimum: they stay starts.
  for (const char* lp : {kProduct, kDisc, kFactor}) {
    const Model q = read_lp_string(lp);
    const SolveResult first = solve(q, quiet());
    REQUIRE(first.status == Status::Optimal && first.has_solution);
    CHECK(check_quad_start(q, first.x).verdict == Verdict::Holds);
    const SolveResult again = solve(q, quiet(), first.x);
    CHECK(again.status == Status::Optimal);
    CHECK_NEAR(again.objective, first.objective, 1e-4 * std::abs(first.objective));
  }
}

TEST(start_check_verdicts) {
  const Model product = read_lp_string(kProduct), disc = read_lp_string(kDisc);
  // Not measured: no start, one of a wrong length, a partial one.
  CHECK(check_quad_start(disc, {}).verdict == Verdict::AsGiven);
  CHECK(check_quad_start(disc, {1, 2, 3}).verdict == Verdict::AsGiven);
  const QuadStart partial = check_quad_start(disc, {1, kNan});
  CHECK(partial.verdict == Verdict::AsGiven && partial.message.empty());
  CHECK(partial.x.size() == 2 && partial.x[0] == 1.0 && std::isnan(partial.x[1]));
  // Within the answer's tolerance, and just outside.
  CHECK(check_quad_start(product, {2, 2}).verdict == Verdict::Holds);
  CHECK(check_quad_start(product, {2, 2 - 4e-7}).verdict == Verdict::Holds);
  CHECK(check_quad_start(product, {2, 2 - 6e-7}).verdict == Verdict::Dropped);
  CHECK(check_quad_start(product, {1, 1}).x.empty());  // no integer column: nothing to keep
  // A bound counts as a row does.
  CHECK(check_quad_start(product, {0.5, 8}).verdict == Verdict::Dropped);
  // The integers of a start that misses are kept, the others are not.
  const QuadStart kept = check_quad_start(disc, {1, 1});
  CHECK(kept.verdict == Verdict::Integers);
  CHECK(kept.x.size() == 2 && kept.x[0] == 1.0 && std::isnan(kept.x[1]));
  CHECK(kept.message.find("need by 3") != std::string::npos);
  // Integers that are not whole: rounded where that is all it takes.
  const QuadStart whole = check_quad_start(disc, {3.00001, 2.5});
  CHECK(whole.verdict == Verdict::Rounded);
  CHECK(whole.x.size() == 2 && whole.x[0] == 3.0 && whole.x[1] == 2.5);
  CHECK(check_quad_start(disc, {3.4, 1.6}).verdict == Verdict::Integers);  // 3 + 1.6 < 5
  // An infinite value is no point.
  CHECK(check_quad_start(disc, {5, kInf}).verdict == Verdict::Integers);
  // A logical constraint counts: b = 1 asks for x <= 1. By hand: b = 0: x = 1.5, 2.25 + 7.5; b = 1: x = 1, 1 + 9 - 1 = 9.
  // The start with b = 1 and x = 1.5 misses the indicator alone; its objective is 8.75.
  const Model logical = read_lp_string("Minimize\n obj: 3 y - b + [ 2 x ^2 ] / 2\nSubject To\n c: x + y >= 4\n i: b = 1 -> x <= 1\n"
                                       "Bounds\n 0 <= x <= 4\n 0 <= y <= 4\nBinaries\n b\nEnd\n");
  REQUIRE(logical.has_logical() && logical.num_cols() == 3);
  const auto point = [&](double b) {
    std::vector<double> at(3);
    for (size_t j = 0; j < 3; ++j) at[j] = logical.col_names[j] == "b" ? b : logical.col_names[j] == "x" ? 1.5 : 2.5;
    return at;
  };
  CHECK(check_quad_start(logical, point(0.0)).verdict == Verdict::Holds);
  const QuadStart broken = check_quad_start(logical, point(1.0));
  CHECK(broken.verdict == Verdict::Integers);
  CHECK(broken.message.find("logical") != std::string::npos);
  milp_test::ScopedEnv env("MILP_START_CHECK", "1");
  for (const char* oa : {"0", "1"}) {
    env.set("MILP_MIQP_OA", oa);
    for (const double b : {0.0, 1.0}) {
      const SolveResult r = solve(logical, quiet(), point(b));
      CHECK(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, 9.0, 9e-4);
    }
  }
}

// MILP_START_BEATS (T-1414; start.hpp): the rule on answers made by hand. min y + x^2 with x + y >= 1: 0.75 at (0.5, 0.5).
TEST(start_beats_the_rule) {
  for (const auto& [v, want] : {std::pair<const char*, bool>{nullptr, true}, {"", true}, {"0", false}, {"1", true}}) {
    const milp_test::ScopedEnv e("MILP_START_BEATS", v);
    CHECK_EQ(start_beats_enabled(), want);
  }
  const std::string rows = "Subject To\n c: x + y >= 1\nBounds\n 0 <= x <= 10\n 0 <= y <= 10\nEnd\n";
  const Model low = read_lp_string("Minimize\n obj: y + [ 2 x ^2 ] / 2\n" + rows);
  const Model high = read_lp_string("Maximize\n obj: - y + [ - 2 x ^2 ] / 2\n" + rows);
  const size_t ix = low.col_names[0] == "x" ? 0 : 1;
  const auto at = [&](double x, double y) {
    std::vector<double> p(2);
    p[ix] = x, p[1 - ix] = y;
    return p;
  };
  const std::vector<double> best = at(0.5, 0.5), worse = at(1, 1), none;
  struct Rule {
    const char* name;
    Status status;
    std::vector<double> x;  // the answer's point, or none
    double bound;
    std::vector<double> start;
    bool absolute, beaten;
    double after;  // the bound then
  };
  const std::vector<Rule> rules = {
      {"OPTIMAL at 2", Status::Optimal, worse, 2, best, false, true, -kInf},
      {"OPTIMAL at 2 with a bound that the start allows", Status::Optimal, worse, 0.7, best, false, true, 0.7},
      {"within the relative gap", Status::Optimal, at(0.5, 0.50005), 0.75005, best, false, false, 0.75005},
      {"above it", Status::Optimal, at(0.5, 0.50009), 0.75009, best, false, true, -kInf},
      {"above it, within the absolute measure", Status::Optimal, at(0.5, 0.50009), 0.75009, best, true, false, 0.75009},
      {"the start is the answer", Status::Optimal, best, 0.75, best, false, false, 0.75},
      {"the start is worse", Status::Optimal, best, 0.75, worse, false, false, 0.75},
      {"the start misses by 0.5", Status::Optimal, worse, 2, at(0.5, 0), false, false, 2},
      {"the start misses by 1e-7, as an answer may", Status::Optimal, worse, 2, at(0.5, 0.5 - 1e-7), false, false, 2},
      {"partial", Status::Optimal, worse, 2, at(0.5, kNan), false, false, 2},
      {"no start", Status::Optimal, worse, 2, none, false, false, 2},
      {"a limit before the start was reached", Status::TimeLimit, worse, 0.1, best, false, false, 0.1},
      {"a limit with a bound that the start refutes", Status::TimeLimit, worse, 1.5, best, false, true, -kInf},
      {"the same without a point", Status::NodeLimit, none, 1.5, best, false, true, -kInf},
      {"INFEASIBLE", Status::Infeasible, none, kInf, best, false, false, kInf},
  };
  const Logger log(0);
  for (const char* on : {"1", "0"}) {
    const milp_test::ScopedEnv e("MILP_START_BEATS", on);
    for (const Model* m : {&low, &high}) {
      const double sense = m == &high ? -1.0 : 1.0;
      for (const Rule& c : rules) {
        SolveResult r;
        r.status = c.status, r.has_solution = !c.x.empty(), r.x = c.x;
        r.objective = c.x.empty() ? sense * kInf : m->objective_value(c.x);
        r.bound = r.stats.root_bound = sense * c.bound;
        r.has_duals = true;
        const bool beaten = start_beats_answer(*m, quiet(), c.start, c.absolute, r, log);
        const bool want = c.beaten && *on == '1';
        if (beaten != want) std::printf("  %s (%s)\n", c.name, sense < 0 ? "maximum" : "minimum");
        CHECK_EQ(beaten, want);
        CHECK(r.status == (want ? Status::NumericalError : c.status));
        CHECK_EQ(r.bound, sense * (want ? c.after : c.bound));
        CHECK_EQ(r.stats.root_bound, r.bound);
        CHECK_EQ(r.has_duals, !want);
        if (want) {
          CHECK(r.has_solution && r.x == c.start);
          CHECK_NEAR(r.objective, sense * 0.75, 1e-12);
        }
      }
    }
  }
}

// near-031 of T-0961: x^2's form misses convexity by 8e-11, the optimum is -8.00000066 at (1e5, 1e5). Taken as convex
// (MILP_NEAR_CONVEX=1; not at 2, the default since T-1422) the search ends OPTIMAL at -5.49992 on tangents that cut the
// optimum off, with that point in hand as its start. (Seen on arm64; elsewhere the search may take other points, so the
// answer with the switch may be another one that is right.)
TEST(start_beats_a_near_convex_model) {
  const milp_test::ScopedEnv convex("MILP_NEAR_CONVEX", "1");
  const Model m = read_lp_string("Minimize\n cost: - 2.5 x + 2.5 y + [ 10 x ^2 - 20.0000000016 x * y + 10 y ^2 ] / 2\n"
                                 "Subject To\n idle: x + y >= 0\nBounds\n 0 <= x <= 100000\n 0 <= y <= 100000\n"
                                 "Generals\n x y\nEnd\n");
  const double optimum = -8.000000661922968;
  for (const std::vector<double>& start : {std::vector<double>{}, std::vector<double>{1e5, 1e5}}) {
    milp_test::ScopedEnv env("MILP_START_BEATS", "0");
    const SolveResult off = solve(m, quiet(), start);
    env.set("MILP_START_BEATS", nullptr);  // on by default since T-1422
    const SolveResult on = solve(m, quiet(), start);
    std::printf("  %s: off %s %.10g, on %s %.10g (bound %.10g)\n", start.empty() ? "no start" : "the optimum as the start",
                to_string(off.status), off.has_solution ? off.objective : 0.0, to_string(on.status),
                on.has_solution ? on.objective : 0.0, on.bound);
    CHECK(on.status == Status::NumericalError || on.status == Status::Optimal);
    REQUIRE(on.has_solution);
    CHECK_NEAR(on.objective, optimum, 1e-4 * std::abs(optimum));
    CHECK(check_quad_answer(m, on.x).holds());
    CHECK(on.bound <= on.objective + 1e-3);
  }
}
