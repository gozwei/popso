// MILP_CENTRE_FIX (T-1373, off): integer columns that no point of the root LP moves off a bound, named by the LP's analytic
// centre and proven by a certificate LP (search/centre_fix.hpp). Which columns a point names; columns that an LP point does
// move, which are not fixed; a set that the certificate proves, and the solve with it; every integer point of 300 small
// models against what is fixed, and their optima; the time, Work and memory limits, and the Work counted; and where the
// step does not run: with the switch off, without presolve, in sub-MIPs, with MILP_NO_RESTART=1, after a restart.
// MILP_CENTRE_FIX=2 (T-1409, off): the same for points that miss rows within the tolerance, and what bounds its cost.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/centre_fix.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Terms = std::vector<std::pair<Index, double>>;

// A minimisation problem by its columns and rows.
struct Sys {
  struct Col {
    double cost = 0.0, lb = 0.0, ub = 1.0;
    bool integer = true;
  };
  struct Row {
    double lb = 0.0, ub = 0.0;
    Terms a;
  };
  std::vector<Col> cols;
  std::vector<Row> rows;

  Index col(double cost, double lb = 0.0, double ub = 1.0, bool integer = true) {
    cols.push_back({cost, lb, ub, integer});
    return static_cast<Index>(cols.size()) - 1;
  }
  void row(double lb, double ub, Terms a) { rows.push_back({lb, ub, std::move(a)}); }
  Model model() const {
    ModelBuilder b;
    for (size_t j = 0; j < cols.size(); ++j) {
      b.add_col("c" + std::to_string(j), cols[j].cost, cols[j].lb, cols[j].ub,
                cols[j].integer ? VarType::Integer : VarType::Continuous);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      b.add_row("r" + std::to_string(i), rows[i].lb, rows[i].ub);
      for (const auto& [j, v] : rows[i].a) b.add_coef(static_cast<Index>(i), j, v);
    }
    return b.build();
  }
  MipProblem problem() const {
    MipProblem p;
    REQUIRE(MipProblem::from_model(model(), &p));
    return p;
  }
};

// Five integers x of 0..2 around an odd cycle, two neighbours at most 2 together: the LP's largest sum is 5, at 1 each.
// The row  sum x - sum z >= 5 - slack  then holds the `count` binaries z at 0 together (slack 0), or up to slack in sum. No
// row does so alone: at the bounds of x it leaves the z free. Costs pull the z up. Returns the first z.
Index odd_cycle(Sys& s, std::mt19937& rng, Index count, double slack) {
  const Index x = static_cast<Index>(s.cols.size());
  for (int k = 0; k < 5; ++k) s.col(static_cast<double>(rng() % 5) - 2.0, 0.0, 2.0);
  for (Index k = 0; k < 5; ++k) s.row(-kInf, 2.0, {{x + k, 1.0}, {x + (k + 1) % 5, 1.0}});
  Terms a;
  for (Index k = 0; k < 5; ++k) a.push_back({x + k, 1.0});
  const Index z = static_cast<Index>(s.cols.size());
  for (Index k = 0; k < count; ++k) a.push_back({s.col(-1.0 - static_cast<double>(rng() % 9)), -1.0});
  s.row(5.0 - slack, kInf, a);
  return z;
}

// Every integer point within the rows, for all-integer models of small ranges.
void for_each_point(const Sys& s, const std::function<void(const std::vector<double>&)>& visit) {
  const size_t n = s.cols.size(), m = s.rows.size();
  std::vector<std::vector<double>> a(n, std::vector<double>(m, 0.0));
  for (size_t i = 0; i < m; ++i) {
    for (const auto& [j, v] : s.rows[i].a) a[static_cast<size_t>(j)][i] += v;
  }
  // What the columns from j on add to row i at least and at most.
  std::vector<std::vector<double>> low(n + 1, std::vector<double>(m, 0.0)), high = low;
  for (size_t j = n; j-- > 0;) {
    for (size_t i = 0; i < m; ++i) {
      const double u = a[j][i] * s.cols[j].lb, v = a[j][i] * s.cols[j].ub;
      low[j][i] = low[j + 1][i] + std::min(u, v);
      high[j][i] = high[j + 1][i] + std::max(u, v);
    }
  }
  std::vector<double> x(n, 0.0);
  std::vector<std::vector<double>> act(n + 1, std::vector<double>(m, 0.0));
  const std::function<void(size_t)> go = [&](size_t j) {
    for (size_t i = 0; i < m; ++i) {
      if (act[j][i] + low[j][i] > s.rows[i].ub + 1e-9 || act[j][i] + high[j][i] < s.rows[i].lb - 1e-9) return;
    }
    if (j == n) {
      visit(x);
      return;
    }
    for (double v = s.cols[j].lb; v <= s.cols[j].ub; v += 1.0) {
      x[j] = v;
      for (size_t i = 0; i < m; ++i) act[j + 1][i] = act[j][i] + a[j][i] * v;
      go(j + 1);
    }
  };
  go(0);
}

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  p.mip_rel_gap = 0.0;
  return p;
}

// `copies` odd cycles over one knapsack of all columns, so that the model does not fall apart, with some integers of its own.
Sys cycles(std::mt19937& rng, Index copies) {
  Sys s;
  for (Index c = 0; c < copies; ++c) odd_cycle(s, rng, 6, 0.0);
  Terms all;
  double most = 0.0;
  for (Index k = 0; k < 6 * copies; ++k) s.col(-5.0 - static_cast<double>(rng() % 20), 0.0, 3.0);
  for (Index j = 0; j < static_cast<Index>(s.cols.size()); ++j) {
    const double w = 5.0 + static_cast<double>(rng() % 30);
    all.push_back({j, w});
    most += w * s.cols[static_cast<size_t>(j)].ub;
  }
  s.row(-kInf, std::floor(0.55 * most), all);
  return s;
}

// MILP_CENTRE_FIX=2: the certificate's charge for the points that miss rows and bounds within the tolerance (T-1373's review,
// finding F1). An odd cycle holds a continuous t at 0 exactly: its row  sum x - sum t >= 5  lets t reach 1e-6 where it is
// missed by 1e-6. With  z <= M sum t  and M of 1e6 and more a z can then be 1 in a point that the solver accepts, although no
// exactly feasible one has it. Each of the `copies` t has a cycle of its own, and the z are held by all t together. Returns the first z.
Index large_m(Sys& s, std::mt19937& rng, Index copies, Index count, double m) {
  Terms all;
  for (Index c = 0; c < copies; ++c) {
    const Index x = static_cast<Index>(s.cols.size());
    for (int k = 0; k < 5; ++k) s.col(static_cast<double>(rng() % 5) - 2.0, 0.0, 2.0);
    for (Index k = 0; k < 5; ++k) s.row(-kInf, 2.0, {{x + k, 1.0}, {x + (k + 1) % 5, 1.0}});
    const Index t = s.col(0.0, 0.0, 1.0, false);
    Terms a{{t, -1.0}};
    for (Index k = 0; k < 5; ++k) a.push_back({x + k, 1.0});
    s.row(5.0, kInf, a);
    all.push_back({t, -m});
  }
  const Index z = static_cast<Index>(s.cols.size());
  for (Index k = 0; k < count; ++k) {
    Terms a = all;
    a.push_back({s.col(-1.0 - static_cast<double>(rng() % 9)), 1.0});
    s.row(-kInf, 0.0, a);
  }
  return z;
}

// The counts of the step since `from`.
CentreFixCounts since(const CentreFixCounts& from) {
  const CentreFixCounts c = centre_fix_counts();
  return {c.steps - from.steps, c.proven - from.proven, c.columns - from.columns, c.restarts - from.restarts};
}

}  // namespace

// The columns a point is at a bound of: integers alone, not fixed ones, within 1e-4 of the range where that is below 1.
TEST(centre_fix_columns_at_bound) {
  Sys s;
  s.col(0.0);                      // 0: at 0
  s.col(0.0);                      // 1: at 1
  s.col(0.0);                      // 2: 2e-4 off
  s.col(0.0, 0.0, 1.0, false);     // 3: continuous
  s.col(0.0, 2.0, 2.0);            // 4: fixed
  s.col(0.0, -3.0, 40.0);          // 5: at -3, within 1e-4 although its range is 43
  s.col(0.0, 0.0, kInf);           // 6: far up, no upper bound
  s.col(0.0, -kInf, 7.0);          // 7: at 7
  s.row(-kInf, 100.0, {{0, 1.0}, {1, 1.0}});
  const std::vector<CentreColumn> at =
      columns_at_bound(s.problem(), {5e-5, 1.0 - 5e-5, 2e-4, 0.0, 2.0, -3.0 + 9e-5, 1e9, 7.0}, CentreFixOptions());
  REQUIRE(at.size() == 4);
  CHECK(at[0].col == 0 && !at[0].upper);
  CHECK(at[1].col == 1 && at[1].upper);
  CHECK(at[2].col == 5 && !at[2].upper);
  CHECK(at[3].col == 7 && at[3].upper);
}

// The certificate on columns given by hand. A column that an LP point moves is dropped and the rest proven; where only the
// sum of many small moves is large, nothing is.
TEST(centre_fix_certificate) {
  std::mt19937 rng(13731);
  Sys s;
  const Index z = odd_cycle(s, rng, 4, 0.0), free = s.col(-1.0), up = s.col(1.0);
  s.row(1.0, kInf, {{up, 1.0}, {z, -1.0}});  // up is at 1 as well: at least 1 + z
  const MipProblem p = s.problem();
  std::vector<CentreColumn> given;
  for (Index k = 0; k < 4; ++k) given.push_back({z + k, false});
  given.push_back({free, false});
  given.push_back({up, true});
  for (const bool barrier : {false, true}) {  // the simplex's rounds, or at once the interior point method's
    CentreFixOptions o;
    if (barrier) o.simplex_work = 1;
    CentreFix r;
    certify_at_bound(p, Basis(), given, o, &r);
    CHECK(r.outcome == CentreFixOutcome::Proven);
    CHECK_EQ(r.rounds, 2);
    CHECK((r.certificate_ipm_iterations > 0) == barrier);
    CHECK(r.sum <= 1e-5 && r.safe_sum < 1e-3 && r.safe_sum >= r.sum - 1e-6);
    REQUIRE(r.fixed.size() == 5);
    for (size_t k = 0; k < 4; ++k) CHECK(r.fixed[k].first == z + static_cast<Index>(k) && r.fixed[k].second == 0.0);
    CHECK(r.fixed[4].first == up && r.fixed[4].second == 1.0);
    // The same with one column asked for more than the rounds leave.
    o.min_columns = 6;
    CentreFix few;
    certify_at_bound(p, Basis(), given, o, &few);
    CHECK(few.outcome == CentreFixOutcome::Moved && few.fixed.empty() && few.kept == 5);
    // The slack row lets the z reach 0.9 together, or 0.4: neither an integer point's move, but only the second is below 0.5.
    o.min_columns = 4;
    for (const double slack : {0.9, 0.4}) {
      Sys t;
      const Index w = odd_cycle(t, rng, 4, slack);
      std::vector<CentreColumn> all;
      for (Index k = 0; k < 4; ++k) all.push_back({w + k, false});
      CentreFix q;
      certify_at_bound(t.problem(), Basis(), all, o, &q);
      CHECK((q.outcome == CentreFixOutcome::Proven) == (slack < 0.5));
      CHECK(q.fixed.size() == (slack < 0.5 ? 4u : 0u));
    }
  }
}

// By hand: the charge is what such a point can gain. At M = 1e4 no point within the tolerance has a z of 1 and the set is
// proven at either value; at M = 1e6 one has, and only value 1 (exactly feasible points) still fixes the z.
TEST(centre_fix_tolerance_charge) {
  std::mt19937 rng(14091);
  for (const double m : {1e4, 1e6}) {
    Sys s;
    const Index z = large_m(s, rng, 2, 4, m);
    const MipProblem p = s.problem();
    std::vector<CentreColumn> given;
    for (Index k = 0; k < 4; ++k) given.push_back({z + k, false});
    for (const bool barrier : {false, true}) {  // the simplex's duals, or the interior point method's
      if (barrier && m > 1e4) continue;           // which does not converge with such an M
      CentreFixOptions o;
      if (barrier) o.simplex_work = 1;
      CentreFix exact, charged;
      certify_at_bound(p, Basis(), given, o, &exact);
      CHECK(exact.outcome == CentreFixOutcome::Proven && exact.fixed.size() == 4 && exact.charge == 0.0);
      o.within_tolerance = true;
      certify_at_bound(p, Basis(), given, o, &charged);
      std::printf("  M %.0e, %s: sum at most %.3g, and %.3g within the tolerance (rows %.3g, integer columns %.3g)\n", m,
                  barrier ? "interior point" : "simplex", charged.safe_sum, charged.charge, charged.charge_rows, charged.charge_ints);
      CHECK((charged.outcome == CentreFixOutcome::Proven) == (m == 1e4));
      CHECK(charged.fixed.size() == (m == 1e4 ? 4u : 0u));
      // A t is worth 4 M, so each of the two rows that hold one charges 4 M times 1e-6 at least.
      CHECK(charged.charge_rows >= 4.0 * 1e-6 * 2.0 * m * 0.999);
      CHECK(charged.charge >= charged.charge_rows + charged.charge_ints);
    }
  }
}

// Through whole solves, the review's family: 1 to 8 cycles, M from 1e2 to 2e6, integers and two knapsacks over everything so
// that there is something to search. With value 2 no model ends with an answer worse than the base's point, also where that
// point is one of the tolerance's; with value 1 some do, which is the fault. A third of the models is feasible only with one
// of the z at 1, which their LP does not show (sum y + sum z + s >= 7.5, s <= 0.2, integers y around an odd cycle: 7 at most,
// and 7.5 in the LP). Where M is large the base finds such a point within the tolerance; value 1 calls the model INFEASIBLE,
// and value 2 does not.
TEST(centre_fix_keeps_tolerance_points) {
  std::mt19937 rng(14092);
  const int count = milp_test::sanitized_count(160, 16);
  int worse[3] = {0, 0, 0}, lost[3] = {0, 0, 0}, infeasible[3] = {0, 0, 0}, fixed[3] = {0, 0, 0}, points = 0, asked = 0;
  for (int it = 0; it < count; ++it) {
    Sys s;
    const Index copies = 1 + static_cast<Index>(rng() % 8), extra = 20 + static_cast<Index>(rng() % 10);
    const Index zs = 6 + (5 * copies + extra) * (3 + static_cast<Index>(rng() % 4)) / 10;  // enough of the integers
    const double ms[] = {1e2, 1e3, 1e5, 1e6, 1e6, 2e6};
    const Index z = large_m(s, rng, copies, zs, ms[rng() % 6]);
    for (Index k = 0; k < extra; ++k) s.col(-5.0 - static_cast<double>(rng() % 20), 0.0, 3.0);
    for (int r = 0; r < 2; ++r) {
      Terms a;
      double most = 0.0;
      for (Index j = 0; j < static_cast<Index>(s.cols.size()); ++j) {
        if (!s.cols[static_cast<size_t>(j)].integer) continue;
        a.push_back({j, 5.0 + static_cast<double>(rng() % 30)});
        most += a.back().second * s.cols[static_cast<size_t>(j)].ub;
      }
      s.row(-kInf, std::floor(0.5 * most), a);
    }
    const bool ask = it % 3 == 2;
    if (ask) {
      const Index y = static_cast<Index>(s.cols.size());
      Terms a;
      for (Index k = 0; k < zs; ++k) a.push_back({z + k, 1.0});
      for (Index k = 0; k < 5; ++k) a.push_back({s.col(0.0, 0.0, 3.0), 1.0});
      for (Index k = 0; k < 5; ++k) s.row(-kInf, 3.0, {{y + k, 1.0}, {y + (k + 1) % 5, 1.0}});
      a.push_back({s.col(0.0, 0.0, 0.2, false), 1.0});
      s.row(7.5, kInf, a);
    }
    const Model m = s.model();
    SolverParams p = quiet();
    p.deterministic = true;
    p.work_limit = 100000000;  // a few with M = 1e5 take many nodes to end without a point
    milp_test::ScopedEnv env("MILP_CENTRE_FIX", nullptr);
    env.set("MILP_CENTRE_FIX_MIN_LP", "0");
    env.set("MILP_RESTART_MIN", "1");
    env.set("MILP_CENTRE_FIX_SHARE", "1");  // of this small limit
    const SolveResult base = solve(m, p);
    points += base.has_solution, asked += ask && base.has_solution;
    for (const int value : {1, 2}) {
      env.set("MILP_CENTRE_FIX", value == 1 ? "1" : "2");
      const CentreFixCounts from = centre_fix_counts();
      const SolveResult r = solve(m, p);
      fixed[value] += since(from).columns > 0;
      if (r.has_solution) CHECK(m.violation(r.x).max() <= 1e-5);
      if (!base.has_solution) continue;
      lost[value] += !r.has_solution;
      infeasible[value] += r.status == Status::Infeasible;
      worse[value] += r.has_solution && r.objective > base.objective + 1e-4 * (1.0 + std::abs(base.objective));
    }
  }
  std::printf("  %d models, the base has a point on %d (%d that need a z); value 1 / 2: columns fixed on %d / %d, a worse answer on "
              "%d / %d, none on %d / %d, INFEASIBLE %d / %d\n", count, points, asked, fixed[1], fixed[2], worse[1], worse[2], lost[1],
              lost[2], infeasible[1], infeasible[2]);
  CHECK(worse[2] == 0 && lost[2] == 0 && infeasible[2] == 0);
  // What the set has to show of value 1 needs all of its models: a sanitizer build draws too few (T-1441).
  if (!milp_test::kSanitized) {
    CHECK(worse[1] + lost[1] > 0);
    CHECK(asked > 0 && fixed[2] > 0 && fixed[2] < fixed[1]);
  }
}

// Columns that the centre names and that LP points do move: a set packing row over many binaries has all of them near 0 in
// its centre, and each can be 1. Nothing is fixed.
TEST(centre_fix_moved) {
  const Index n = 30000;
  Sys s;
  Terms a;
  for (Index j = 0; j < n; ++j) a.push_back({s.col(-1.0), 1.0});
  s.row(-kInf, 1.0, a);
  const CentreFix r = centre_fix(s.problem(), Basis(), CentreFixOptions());
  std::printf("  %d of %d columns named, %d rounds, sum %.3g, at most %.3g: %s\n", r.candidates, r.integers, r.rounds, r.sum,
              r.safe_sum, to_string(r.outcome));
  CHECK_EQ(r.integers, n);
  CHECK(r.candidates > n / 2);
  CHECK(r.rounds > 0 && r.sum > 0.5 && r.safe_sum >= 1.0 - 1e-6);
  CHECK(r.outcome == CentreFixOutcome::Moved && r.fixed.empty());
}

// A set that the certificate proves, through a whole solve: the columns are fixed, the search restarts behind its first
// root LP, and the optimum is that of the solve with the switch off; deterministic mode repeats itself.
TEST(centre_fix_solves) {
  std::mt19937 rng(13732);
  const int count = milp_test::sanitized_count(12, 3);
  long long restarts = 0;
  for (int it = 0; it < count; ++it) {
    const Model m = cycles(rng, 4 + static_cast<Index>(rng() % 4)).model();
    SolverParams p = quiet();
    p.threads = 1 + it % 2;
    p.deterministic = it % 3 != 0;
    milp_test::ScopedEnv env("MILP_CENTRE_FIX", nullptr);
    env.set("MILP_CENTRE_FIX_MIN_LP", "0");
    CentreFixCounts from = centre_fix_counts();
    const SolveResult off = solve(m, p);
    CHECK_EQ(since(from).steps, 0);
    env.set("MILP_CENTRE_FIX", "1");
    from = centre_fix_counts();
    const SolveResult on = solve(m, p);
    const CentreFixCounts c = since(from);
    CHECK(c.steps == 1 && c.proven == 1 && c.columns >= 10);  // once per solve
    REQUIRE(off.status == Status::Optimal && on.status == Status::Optimal);
    CHECK_NEAR(on.objective, off.objective, 1e-6 * (1.0 + std::abs(off.objective)));
    REQUIRE(on.x.size() == static_cast<size_t>(m.num_cols()));
    CHECK(m.violation(on.x).max() <= 1e-6);
    CHECK(c.restarts == 0 || on.stats.restarts > 0);
    restarts += c.restarts;
    // From the optimum as a start, which is not lost on the way.
    const SolveResult started = solve(m, p, off.x);
    CHECK(started.status == Status::Optimal);
    CHECK_NEAR(started.objective, off.objective, 1e-6 * (1.0 + std::abs(off.objective)));
    if (!p.deterministic) continue;
    const SolveResult again = solve(m, p);
    CHECK(again.stats.nodes == on.stats.nodes && again.stats.work == on.stats.work && again.x == on.x);
  }
  std::printf("  %lld restarts in %d solves\n", restarts, count);
  CHECK(restarts >= count / 2);  // the helper thread's point may end a search before
}

// 300 models of 12 to 15 integers whose points are all listed: a set held by an odd cycle, tight, loose or not held, some of
// it turned over (at 1), and rows between everything. No point of the model moves a column that the step fixes, whatever
// columns are asked for, and the solve finds the optimum.
TEST(centre_fix_loses_no_point) {
  std::mt19937 rng(13733);
  const int count = milp_test::sanitized_count(300, 30);
  int proven = 0, given_proven = 0, infeasible = 0;
  long long columns = 0, restarts = 0;
  milp_test::ScopedEnv env("MILP_CENTRE_FIX", "1");
  env.set("MILP_CENTRE_FIX_MIN_LP", "0");
  env.set("MILP_RESTART_MIN", "1");
  for (int it = 0; it < count; ++it) {
    Sys s;
    const Index z_count = 4 + static_cast<Index>(rng() % 3), others = 3 + static_cast<Index>(rng() % 2);
    const double slacks[] = {0.0, 0.0, 0.0, 0.25, 1.0, 2.0};
    const Index z = odd_cycle(s, rng, z_count, slacks[rng() % 6]);
    for (Index k = 0; k < others; ++k) s.col(static_cast<double>(rng() % 13) - 6.0, 0.0, 1.0 + static_cast<double>(rng() % 3));
    const Index n = static_cast<Index>(s.cols.size());
    for (int r = 0; r < 3; ++r) {
      Terms a;
      double most = 0.0;
      for (Index j = 0; j < n; ++j) {
        if (rng() % 3 == 0) continue;
        const double v = static_cast<double>(1 + rng() % 9) * (rng() % 4 == 0 ? -1.0 : 1.0);
        a.push_back({j, v});
        most += std::max(0.0, v) * s.cols[static_cast<size_t>(j)].ub;
      }
      s.row(-kInf, std::floor(most * (0.3 + 0.1 * static_cast<double>(rng() % 5))) + 0.5, a);
    }
    for (Index j = z; j < z + z_count; ++j) {  // z -> 1 - z
      if (rng() % 3 != 0) continue;
      s.cols[static_cast<size_t>(j)].cost *= -1.0;
      for (Sys::Row& r : s.rows) {
        for (auto& [k, v] : r.a) {
          if (k != j) continue;
          if (is_finite(r.lb)) r.lb -= v;
          if (is_finite(r.ub)) r.ub -= v;
          v = -v;
        }
      }
    }
    const MipProblem p = s.problem();
    CentreFixOptions o;
    o.mem_limit_mb = milp_test::kTestMemLimitMb;
    const CentreFix centre = centre_fix(p, Basis(), o);
    std::vector<CentreColumn> given;
    for (Index j = 0; j < n; ++j) {
      if (rng() % 2 == 0) given.push_back({j, rng() % 2 == 0});
    }
    CentreFix hand;
    if (it % 2 == 1) o.simplex_work = 1;  // the interior point method's duals
    certify_at_bound(p, Basis(), given, o, &hand);
    double best = kInf;
    int moved = 0;
    for_each_point(s, [&](const std::vector<double>& x) {
      double v = 0.0;
      for (size_t j = 0; j < x.size(); ++j) v += s.cols[j].cost * x[j];
      best = std::min(best, v);
      for (const auto& [j, at] : centre.fixed) moved += x[static_cast<size_t>(j)] != at;
      for (const auto& [j, at] : hand.fixed) moved += x[static_cast<size_t>(j)] != at;
    });
    CHECK_EQ(moved, 0);
    proven += !centre.fixed.empty(), given_proven += !hand.fixed.empty();
    SolverParams sp = quiet();
    sp.deterministic = it % 2 == 0;
    const CentreFixCounts from = centre_fix_counts();
    const SolveResult r = solve(s.model(), sp);
    const CentreFixCounts c = since(from);
    columns += c.columns, restarts += c.restarts;
    if (best == kInf) {
      ++infeasible;
      CHECK(r.status == Status::Infeasible);
      continue;
    }
    REQUIRE(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, best, 1e-6 * (1.0 + std::abs(best)));
  }
  std::printf("  %d models (%d infeasible): columns proven by the centre's step in %d, by hand in %d; in the solves %lld "
              "columns, %lld restarts\n", count, infeasible, proven, given_proven, columns, restarts);
  CHECK(proven > count / 10 && given_proven > 0);
  CHECK(columns > 0 && restarts > 0);
  CHECK(infeasible < count / 2);
}

// The solve's time limit, before the centre and behind it: nothing is fixed.
TEST(centre_fix_time_limit) {
  std::mt19937 rng(13734);
  const Sys s = cycles(rng, 5);
  const MipProblem p = s.problem();
  CentreFixOptions o;
  REQUIRE(centre_fix(p, Basis(), o).outcome == CentreFixOutcome::Proven);
  o.time_limit = 0.0;
  const CentreFix r = centre_fix(p, Basis(), o);
  CHECK(r.outcome == CentreFixOutcome::SolveLimit && r.fixed.empty() && r.rounds == 0);
  CentreFix c;
  certify_at_bound(p, Basis(), {{5, false}, {6, false}}, o, &c);
  CHECK(c.outcome == CentreFixOutcome::SolveLimit && c.fixed.empty());
  milp_test::ScopedEnv env("MILP_CENTRE_FIX", "1");
  env.set("MILP_CENTRE_FIX_MIN_LP", "0");
  SolverParams sp = quiet();
  sp.time_limit = 0.0;
  const CentreFixCounts from = centre_fix_counts();
  CHECK(solve(s.model(), sp).status == Status::TimeLimit);
  CHECK_EQ(since(from).columns, 0);
}

// Its Work goes on the thread's count and is what it says. At every stop of the solve's (SolverParams::work_limit sets the
// thread's work stop) and at every limit of its own it ends with nothing fixed, and soon.
TEST(centre_fix_work_limit) {
  std::mt19937 rng(13735);
  const Sys s = cycles(rng, 8);
  const MipProblem p = s.problem();
  long long before = work::now();
  const CentreFix all = centre_fix(p, Basis(), CentreFixOptions());
  CHECK_EQ(all.work, work::now() - before);
  CHECK(all.work_centre > 0 && all.work > all.work_centre);
  REQUIRE(all.outcome == CentreFixOutcome::Proven);
  int in_centre = 0, behind = 0;
  for (int k = 1; k < 20; ++k) {
    const long long at = all.work * k / 20;
    before = work::now();
    {
      work::StopScope stop(before + at);
      const CentreFix r = centre_fix(p, Basis(), CentreFixOptions());
      CHECK(r.outcome == CentreFixOutcome::SolveLimit || (r.outcome == CentreFixOutcome::Proven && at > all.work_centre));
      CHECK(r.fixed.empty() == (r.outcome != CentreFixOutcome::Proven));
      CHECK_EQ(r.work, work::now() - before);
      in_centre += r.outcome == CentreFixOutcome::SolveLimit && r.candidates == 0;
      behind += r.outcome == CentreFixOutcome::SolveLimit && r.candidates > 0;
    }
    CentreFixOptions o;
    o.work_limit = at;
    const CentreFix r = centre_fix(p, Basis(), o);
    CHECK(r.outcome == CentreFixOutcome::WorkLimit || (r.outcome == CentreFixOutcome::Proven && at > all.work_centre));
    CHECK(r.fixed.empty() == (r.outcome != CentreFixOutcome::Proven));
  }
  std::printf("  work %lld, of it the centre %lld; stopped %d times in the centre, %d behind it\n", all.work, all.work_centre,
              in_centre, behind);
  CHECK(in_centre > 0);
  // A solve with a work limit: it ends there, also where that is in the step.
  milp_test::ScopedEnv env("MILP_CENTRE_FIX", "1");
  env.set("MILP_CENTRE_FIX_MIN_LP", "0");
  SolverParams sp = quiet();
  sp.deterministic = true;
  const Model m = s.model();
  const SolveResult whole = solve(m, sp);
  REQUIRE(whole.status == Status::Optimal);
  for (int k = 1; k < 10; ++k) {
    sp.work_limit = whole.stats.work * k / 10;
    const SolveResult r = solve(m, sp);
    CHECK(r.status == Status::IterationLimit || r.status == Status::Optimal);
    if (r.has_solution) CHECK(m.violation(r.x).max() <= 1e-6);
    if (r.status == Status::Optimal) CHECK_NEAR(r.objective, whole.objective, 1e-6 * (1.0 + std::abs(whole.objective)));
  }
}

// MILP_CENTRE_FIX=2's options, with room in every limit, and p's root LP for the sample.
struct Root {
  Basis basis;
  CentreFixOptions opt;
};
Root value_2(const MipProblem& p, bool sample = true) {
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  REQUIRE(lp.solve(LpOptions()) == LpStatus::Optimal);
  Root r;
  r.basis = lp.get_basis();
  r.opt.within_tolerance = r.opt.factor_fits = true;
  if (sample) r.opt.vertex = lp.col_values();
  return r;
}

// Value 2 computes a centre only where the LP holds a column of a random sample. It changes no set that is proven, only
// whether there is a centre: there is none where all of the sample moves, and the step is then cheaper. At the odds of the
// sample (99 to 1 at least) a set is missed; none is in these models.
TEST(centre_fix_sample) {
  std::mt19937 rng(14093);
  int proven = 0, sampled = 0, missed = 0, neither = 0;
  for (int it = 0; it < milp_test::sanitized_count(150, 20); ++it) {
    Sys s = cycles(rng, 1 + static_cast<Index>(rng() % 6));
    if (it % 3 != 0) {  // columns that no row holds: in some models the held ones are then too small a share
      const Index n = 20 + static_cast<Index>(rng() % 200);
      for (Index from = 0; from < n; from += 10) {
        Terms a;
        for (Index k = 0; k < 10; ++k) a.push_back({s.col(-static_cast<double>(rng() % 3)), 1.0});
        s.row(-kInf, 1.0, a);
      }
    }
    const MipProblem p = s.problem();
    const Root whole = value_2(p, false), with = value_2(p);
    const CentreFix a = centre_fix(p, whole.basis, whole.opt), b = centre_fix(p, with.basis, with.opt);
    CHECK(a.sample == 0 && a.work_sample == 0 && a.outcome != CentreFixOutcome::Sampled);
    if (b.outcome == CentreFixOutcome::Sampled) {
      CHECK(b.fixed.empty() && b.centre_iterations == 0 && b.rounds == 0 && b.work == b.work_sample);
      CHECK(b.sample > 0 && b.sample_moved == b.sample);  // no limit: all of them moved
      missed += a.outcome == CentreFixOutcome::Proven;
      ++sampled;
    } else {
      CHECK(a.outcome == b.outcome && a.fixed == b.fixed);
      CHECK(b.sample_moved < b.sample);
      proven += b.outcome == CentreFixOutcome::Proven, neither += b.outcome != CentreFixOutcome::Proven;
    }
  }
  std::printf("  proven %d, a centre for nothing %d, no centre %d, where a set is missed %d\n", proven, neither, sampled, missed);
  CHECK(proven > 0 && sampled > 0 && missed == 0);
  // Set packing rows over many binaries: all of the columns are near 0 in the centre, and each of them moves.
  Sys s;
  for (Index r = 0; r < 200; ++r) {
    Terms a;
    for (Index k = 0; k < 30; ++k) a.push_back({s.col(k == 0 ? -1.0 : 1.0), 1.0});
    s.row(-kInf, 1.0, a);
  }
  const MipProblem p = s.problem();
  const Root whole = value_2(p, false), with = value_2(p);
  const CentreFix a = centre_fix(p, whole.basis, whole.opt), b = centre_fix(p, with.basis, with.opt);
  std::printf("  set packing: %d of %d columns move in %lld iterations, work %lld of %lld\n", static_cast<int>(b.sample_moved),
              static_cast<int>(b.sample), b.sample_iterations, b.work, a.work);
  CHECK(a.outcome != CentreFixOutcome::Proven && b.outcome == CentreFixOutcome::Sampled);
  CHECK(b.sample >= 15 && b.sample <= 21 && b.sample_moved == b.sample && 2 * b.work < a.work);
  // A test that ends by its Work limit before the LP has said anything: no centre.
  const MipProblem held = cycles(rng, 8).problem();
  Root few = value_2(held);
  CHECK(centre_fix(held, few.basis, few.opt).outcome == CentreFixOutcome::Proven);
  few.opt.sample_work = 1;
  const CentreFix c = centre_fix(held, few.basis, few.opt);
  CHECK(c.outcome == CentreFixOutcome::Sampled && c.fixed.empty() && c.centre_iterations == 0 && c.sample_iterations == 0);
}

// Value 2's limits: at every limit of the step's Work and every stop of the solve's it ends with all of the columns or none; a
// centre whose factorizations do not fit is not begun; no time, no memory; and in a solve the share of its Work.
TEST(centre_fix_bounded_cost) {
  std::mt19937 rng(14094);
  const Sys s = cycles(rng, 8);
  const MipProblem p = s.problem();
  const Root root = value_2(p);
  const CentreFix all = centre_fix(p, root.basis, root.opt);
  REQUIRE(all.outcome == CentreFixOutcome::Proven);
  CHECK(all.centre_iterations > 1 && all.work_sample > 0);
  for (int k = 1; k < 20; ++k) {
    const long long at = all.work * k / 20;
    CentreFixOptions o = root.opt;
    o.work_limit = o.sample_work = at;
    CentreFix r = centre_fix(p, root.basis, o);
    CHECK(r.outcome == CentreFixOutcome::WorkLimit || r.outcome == CentreFixOutcome::Sampled ||
          (r.outcome == CentreFixOutcome::Proven && r.fixed == all.fixed));
    CHECK(r.fixed.empty() == (r.outcome != CentreFixOutcome::Proven));
    const long long before = work::now();
    {
      work::StopScope stop(before + at);
      r = centre_fix(p, root.basis, root.opt);
    }
    CHECK(r.outcome == CentreFixOutcome::SolveLimit || r.outcome == CentreFixOutcome::Sampled ||
          (r.outcome == CentreFixOutcome::Proven && r.fixed == all.fixed));
    CHECK_EQ(r.work, work::now() - before);
  }
  // 2700 columns of three entries each at random in 900 rows: the factor fills in, and a tenth of this limit is less than one
  // factorization. Without factor_fits it is computed twice, for the starting point and the first iteration, before that shows.
  Sys d;
  std::vector<Terms> rows(900);
  for (Index j = 0; j < 2700; ++j) {
    d.col(0.0);
    for (size_t k = 0; k < 3; ++k) rows[300 * k + rng() % 300].push_back({j, 1.0});
  }
  for (const Terms& a : rows) d.row(-kInf, 5.0, a);
  CentreFixOptions o;
  o.within_tolerance = o.factor_fits = true;
  o.work_limit = 20000000;
  const CentreFix not_begun = centre_fix(d.problem(), Basis(), o);
  o.factor_fits = false;
  const CentreFix begun = centre_fix(d.problem(), Basis(), o);
  std::printf("  a factor that does not fit the limit of %lld: work %lld, and %lld once it is begun (%d iterations)\n", o.work_limit,
              not_begun.work, begun.work, begun.centre_iterations);
  CHECK(not_begun.outcome == CentreFixOutcome::WorkLimit && begun.outcome == CentreFixOutcome::WorkLimit);
  CHECK(not_begun.centre_iterations == 0 && 2 * not_begun.work < begun.work);
  o = root.opt;
  o.time_limit = 0.0;
  CentreFix r = centre_fix(p, root.basis, o);
  CHECK(r.outcome == CentreFixOutcome::Sampled && r.fixed.empty() && r.centre_iterations == 0);
  const MipProblem large = cycles(rng, 40).problem();
  Root memory = value_2(large);
  memory.opt.mem_limit_mb = 1;
  r = centre_fix(large, memory.basis, memory.opt);
  CHECK(r.outcome == CentreFixOutcome::Memory && r.fixed.empty() && r.work == 0);
  // The share, in solves with a Work limit far behind their end: the columns are fixed where it has room for the step.
  milp_test::ScopedEnv env("MILP_CENTRE_FIX", "2");
  env.set("MILP_CENTRE_FIX_MIN_LP", "0");
  SolverParams sp = quiet();
  sp.deterministic = true;
  const Model m = s.model();
  const SolveResult whole = solve(m, sp);
  REQUIRE(whole.status == Status::Optimal);
  for (const bool room : {true, false}) {
    sp.work_limit = 20 * (whole.stats.work + all.work);
    char share[32];
    std::snprintf(share, sizeof share, "%.17g", room ? 0.9 : 0.1 * static_cast<double>(all.work) / static_cast<double>(sp.work_limit));
    env.set("MILP_CENTRE_FIX_SHARE", share);
    const CentreFixCounts from = centre_fix_counts();
    const SolveResult got = solve(m, sp);
    CHECK_EQ(since(from).steps, 1);
    CHECK((since(from).columns > 0) == room);
    REQUIRE(got.status == Status::Optimal);
    CHECK_NEAR(got.objective, whole.objective, 1e-6 * (1.0 + std::abs(whole.objective)));
  }
}

// The memory limit: no room beside two LPs of this size, none beside what the process holds, or not for the factor.
TEST(centre_fix_memory_limit) {
  std::mt19937 rng(13736);
  const MipProblem p = cycles(rng, 40).problem();
  CentreFixOptions o;
  o.mem_limit_mb = 1;
  CentreFix r = centre_fix(p, Basis(), o);
  CHECK(r.outcome == CentreFixOutcome::Memory && r.fixed.empty() && r.work_centre == 0);
  o.mem_limit_mb = 1000;
  o.resident = 500LL << 20;
  r = centre_fix(p, Basis(), o);
  CHECK(r.outcome == CentreFixOutcome::Memory && r.fixed.empty());
  o.resident = 399LL << 20;
  CHECK(centre_fix(p, Basis(), o).outcome == CentreFixOutcome::Proven);
  // 900 columns of three entries each at random in 300 rows: a small LP whose factor fills in to tens of thousands of
  // nonzeros. The limit has room for about 13,000: the centre is set up and analysed, and then given up.
  Sys d;
  std::vector<Terms> rows(300);
  for (Index j = 0; j < 900; ++j) {
    d.col(0.0);
    for (size_t k = 0; k < 3; ++k) rows[100 * k + rng() % 100].push_back({j, 1.0});
  }
  for (const Terms& a : rows) d.row(-kInf, 5.0, a);
  o.mem_limit_mb = 4;
  o.resident = 1600LL << 10;
  r = centre_fix(d.problem(), Basis(), o);
  CHECK(r.outcome == CentreFixOutcome::Memory && r.fixed.empty() && r.work_centre > 0);
  o.mem_limit_mb = 100;
  CHECK(centre_fix(d.problem(), Basis(), o).outcome != CentreFixOutcome::Memory);
}

// Without presolve the step does not run.
TEST(centre_fix_off_without_presolve) {
  std::mt19937 rng(13737);
  const Model m = cycles(rng, 4).model();
  milp_test::ScopedEnv env("MILP_CENTRE_FIX", "1");
  env.set("MILP_CENTRE_FIX_MIN_LP", "0");
  SolverParams p = quiet();
  p.presolve = false;
  const CentreFixCounts from = centre_fix_counts();
  CHECK(solve(m, p).status == Status::Optimal);
  CHECK_EQ(since(from).steps, 0);
  p.presolve = true;
  CHECK(solve(m, p).status == Status::Optimal);
  CHECK_EQ(since(from).steps, 1);
}

// Nor in a sub-MIP, nor in a search that a restart (its own or another) comes before, nor where no restart may follow.
TEST(centre_fix_off_in_sub_mips) {
  std::mt19937 rng(13738);
  const MipProblem p = cycles(rng, 4).problem();
  milp_test::ScopedEnv env("MILP_CENTRE_FIX", "1");
  env.set("MILP_CENTRE_FIX_MIN_LP", "0");
  const auto steps = [&](const std::function<void(SearchOptions&)>& change) {
    SearchOptions o;
    o.allow_centre_fix = o.allow_restart = true;
    change(o);
    const CentreFixCounts from = centre_fix_counts();
    const Timer timer;
    const MipResult r = branch_and_bound(p, quiet(), Logger(0), timer, o);
    CHECK(r.status == Status::Optimal || r.restart);
    CHECK(!r.centre_restart || (r.restart && r.cut_lb.empty() && r.restart_lb.size() == static_cast<size_t>(p.num_cols())));
    return since(from).steps;
  };
  CHECK_EQ(steps([](SearchOptions&) {}), 1);
  CHECK_EQ(steps([](SearchOptions& o) { o.sub_mip_heuristics = false; }), 0);
  CHECK_EQ(steps([](SearchOptions& o) { o.allow_restart = false; }), 0);
  CHECK_EQ(steps([](SearchOptions& o) { o.restarts_done = 1; }), 0);
  CHECK_EQ(steps([](SearchOptions& o) { o.tree_restarts_done = 1; }), 0);
  CHECK_EQ(steps([](SearchOptions& o) { o.allow_centre_fix = false; }), 0);  // the default: sub-MIPs, re-solves, races
  CHECK(!SearchOptions().allow_centre_fix);
}

// Nor with MILP_NO_RESTART=1 or MILP_MAX_RESTARTS=0, nor with the switch at 0, nor behind a root LP as cheap as this one
// (MILP_CENTRE_FIX_MIN_LP).
TEST(centre_fix_off_without_restarts) {
  std::mt19937 rng(13739);
  const Model m = cycles(rng, 4).model();
  const auto steps = [&](const char* name, const char* value) {
    milp_test::ScopedEnv env("MILP_CENTRE_FIX", "1");
    env.set("MILP_CENTRE_FIX_MIN_LP", "0");
    if (name) env.set(name, value);
    const CentreFixCounts from = centre_fix_counts();
    CHECK(solve(m, quiet()).status == Status::Optimal);
    return since(from).steps;
  };
  CHECK_EQ(steps(nullptr, nullptr), 1);  // first: the search's own reading of MILP_NO_RESTART is kept for the process
  CHECK_EQ(steps("MILP_NO_RESTART", "1"), 0);
  CHECK_EQ(steps("MILP_MAX_RESTARTS", "0"), 0);
  CHECK_EQ(steps("MILP_CENTRE_FIX", "0"), 0);
  CHECK_EQ(steps("MILP_CENTRE_FIX_MIN_LP", nullptr), 0);
}
