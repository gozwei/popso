// MILP_START_REPLAN (T-1045; off by default; solver/start_replan.hpp): a complete start that a small change of the data
// made infeasible gets one repair on the decisions behind its violated rows. The first model: six jobs choose one of
// three sites, and the sites' capacities go from (2, 2, 2) to (1, 3, 2) under the plan (0, 0, 1, 1, 2, 2).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/interrupt.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "milp/solver/start.hpp"
#include "milp/solver/start_replan.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

using Costs = std::vector<std::vector<double>>;

const Costs kSixJobs = {{0, 3, 7}, {0, 5, 5}, {4, 0, 8}, {9, 0, 8}, {5, 7, 0}, {5, 8, 0}};
const std::vector<int> kOldPlan = {0, 0, 1, 1, 2, 2};

// Each job on one site: x[job * sites + site]. A site takes at least lo and at most cap jobs.
Model site_model(const Costs& cost, const std::vector<double>& cap, const std::vector<double>& lo = {}) {
  ModelBuilder b;
  const int jobs = static_cast<int>(cost.size()), sites = static_cast<int>(cap.size());
  std::vector<Index> x;
  for (int i = 0; i < jobs; ++i) {
    for (int k = 0; k < sites; ++k) {
      x.push_back(b.add_col("x" + std::to_string(i) + "_" + std::to_string(k), cost[i][k], 0, 1, VarType::Integer));
    }
  }
  for (int i = 0; i < jobs; ++i) {
    const Index r = b.add_row("job" + std::to_string(i), 1, 1);
    for (int k = 0; k < sites; ++k) b.add_coef(r, x[i * sites + k], 1);
  }
  for (int k = 0; k < sites; ++k) {
    const Index r = b.add_row("site" + std::to_string(k), lo.empty() ? -kInf : lo[k], cap[k]);
    for (int i = 0; i < jobs; ++i) b.add_coef(r, x[i * sites + k], 1);
  }
  return b.build();
}

std::vector<double> plan_values(const std::vector<int>& site_of, int sites) {
  std::vector<double> x(site_of.size() * static_cast<size_t>(sites), 0.0);
  for (size_t i = 0; i < site_of.size(); ++i) x[i * static_cast<size_t>(sites) + static_cast<size_t>(site_of[i])] = 1.0;
  return x;
}

// Every plan of m within [lb, ub]: how many hold it, and the best and the worst one's cost.
struct Enumerated {
  int feasible = 0;
  double best = kInf, worst = -kInf;
};
Enumerated enumerate(const Model& m, int jobs, int sites, const std::vector<double>& lb, const std::vector<double>& ub) {
  Enumerated e;
  int count = 1;
  for (int i = 0; i < jobs; ++i) count *= sites;
  for (int code = 0; code < count; ++code) {
    std::vector<int> site_of;
    for (int i = 0, c = code; i < jobs; ++i, c /= sites) site_of.push_back(c % sites);
    const std::vector<double> x = plan_values(site_of, sites);
    bool ok = m.violation(x).max() <= 1e-9;
    double cost = 0.0;
    for (size_t j = 0; j < x.size(); ++j) {
      ok = ok && x[j] >= lb[j] && x[j] <= ub[j];
      cost += m.obj[j] * x[j];
    }
    if (!ok) continue;
    ++e.feasible;
    e.best = std::min(e.best, cost);
    e.worst = std::max(e.worst, cost);
  }
  return e;
}

MipProblem problem(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}

SolverParams quiet_params(bool det = false) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = det;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

StartOutcome prepare(const Model& m, const std::vector<double>& start, bool replan = true, bool det = false,
                     long long work_stop = -1) {
  const Timer t;
  return prepare_start(problem(m), start, quiet_params(det), t, false, replan, work_stop);
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// The names of the integers that the neighbourhood leaves free.
std::set<std::string> free_names(const Model& m, const MipProblem& p, const ReplanHood& h) {
  std::set<std::string> out;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j] && h.lb[j] < h.ub[j]) out.insert(m.col_names[static_cast<size_t>(j)]);
  }
  return out;
}

// The repaired start holds the model, and its cost is one that the neighbourhood's plans have (the sub-MIP stops at its
// first point, which need not be the best).
void check_repaired(const Model& m, const std::vector<double>& start, double best, double worst) {
  CHECK(prepare(m, start, false).x.empty());  // the completion alone drops it
  for (int det = 0; det < 2; ++det) {
    const StartOutcome o = prepare(m, start, true, det != 0);
    REQUIRE(o.x.size() == start.size());
    CHECK(o.replanned);
    CHECK(has(o.message, "MILP_START_REPLAN"));
    CHECK(has(o.replan, "repaired"));
    CHECK(m.violation(o.x).max() <= 1e-6);
    double cost = 0.0;
    for (size_t j = 0; j < o.x.size(); ++j) cost += m.obj[j] * o.x[j];
    CHECK(cost >= best - 1e-6);
    CHECK(cost <= worst + 1e-6);
  }
}

}  // namespace

TEST(start_replan_is_off_by_default) {
  const milp_test::ScopedEnv unset("MILP_START_REPLAN", nullptr);
  CHECK(!start_replan_enabled());
  {
    const milp_test::ScopedEnv on("MILP_START_REPLAN", "1");
    CHECK(start_replan_enabled());
    const milp_test::ScopedSwitch none(OnceSwitch::NoSubMip, 1.0);
    CHECK(!start_replan_enabled());
  }
  const StartOutcome o = prepare(site_model(kSixJobs, {1, 3, 2}), plan_values(kOldPlan, 3), false);
  CHECK(o.x.empty());
  CHECK(o.replan.empty());
  CHECK(!o.replanned);
  CHECK(has(o.message, "could not be completed to a feasible solution, ignored"));
}

// The reproducer with its controls: the unchanged plan, the overloaded row's variables alone (no completion), and the
// alternatives of the two jobs in it (two completions, the better one the optimum of all 729 plans).
TEST(start_replan_six_jobs_three_sites) {
  const std::vector<double> plan = plan_values(kOldPlan, 3);
  const Model before = site_model(kSixJobs, {2, 2, 2});
  const StartOutcome same = prepare(before, plan);
  CHECK(same.x == plan);
  CHECK(same.replan.empty());
  CHECK(!same.replanned);

  const Model m = site_model(kSixJobs, {1, 3, 2});
  const MipProblem p = problem(m);
  const Enumerated all = enumerate(m, 6, 3, p.col_lb, p.col_ub);
  CHECK(all.feasible > 0);
  CHECK_NEAR(all.best, 3.0, 1e-9);

  std::vector<double> lb = plan, ub = plan;
  for (size_t i = 0; i < 6; ++i) lb[i * 3] = 0.0, ub[i * 3] = 1.0;  // the row of site 0
  CHECK(enumerate(m, 6, 3, lb, ub).feasible == 0);

  const ReplanHood h = replan_hood(p, plan);
  REQUIRE(h.refused == nullptr);
  CHECK(h.violated_rows == 1);
  CHECK(h.moved == 0);
  CHECK(h.levels == 2);
  CHECK(h.ints == 18);
  CHECK(h.free_ints == 6);  // 12 of 18 values kept
  CHECK((free_names(m, p, h) == std::set<std::string>{"x0_0", "x0_1", "x0_2", "x1_0", "x1_1", "x1_2"}));
  const Enumerated hood = enumerate(m, 6, 3, h.lb, h.ub);
  CHECK(hood.feasible == 2);
  CHECK_NEAR(hood.best, 3.0, 1e-9);  // the best of all 729
  CHECK_NEAR(hood.worst, 5.0, 1e-9);
  check_repaired(m, plan, hood.best, hood.worst);
}

// A full site on the way: job 0 may leave site 0 for site 1 only, and a job of site 1 has to make room.
TEST(start_replan_follows_a_chain) {
  Costs cost = {{0, 1, 0}, {0, 0, 9}, {0, 0, 2}};
  std::vector<int> old = {0, 1, 2};
  // With these three jobs alone the chain takes more than half of the integers that can change.
  Model m = site_model(cost, {0, 1, 2});
  m.col_ub[2] = 0;  // job 0 never on site 2
  CHECK(replan_hood(problem(m), plan_values(old, 3)).refused != nullptr);
  for (int i = 0; i < 6; ++i) cost.push_back({0, 0, 0}), old.push_back(2);
  Model big = site_model(cost, {0, 1, 8});
  big.col_ub[2] = 0;
  const std::vector<double> big_plan = plan_values(old, 3);
  const MipProblem q = problem(big);
  const ReplanHood h = replan_hood(q, big_plan);
  REQUIRE(h.refused == nullptr);
  CHECK(h.levels == 4);
  CHECK(h.lb[2] == 0.0 && h.ub[2] == 0.0);  // the caller's fixing stays
  // The only plans: site 0 is closed, so job 0 is on site 1 (1), which is then full, and the others are on site 2 (9 and 2
  // for jobs 1 and 2, 0 for the rest).
  check_repaired(big, big_plan, 1.0 + 9.0 + 2.0, 1.0 + 9.0 + 2.0);
}

// A demand goes up: a site that needs one more job takes it from one that can spare it.
TEST(start_replan_demand) {
  const std::vector<double> plan = plan_values(kOldPlan, 3);
  const Model m = site_model(kSixJobs, {6, 6, 6}, {1, 3, 1});
  const MipProblem p = problem(m);
  const ReplanHood h = replan_hood(p, plan);
  REQUIRE(h.refused == nullptr);
  CHECK(h.violated_rows == 1);
  const Enumerated all = enumerate(m, 6, 3, p.col_lb, p.col_ub);
  CHECK_NEAR(all.best, 3.0, 1e-9);
  const StartOutcome o = prepare(m, plan);
  REQUIRE(o.x.size() == plan.size());
  CHECK(o.replanned);
  CHECK(m.violation(o.x).max() <= 1e-6);
}

// A site is no longer available to a job that the plan puts there.
TEST(start_replan_availability) {
  const std::vector<double> plan = plan_values(kOldPlan, 3);
  Model m = site_model(kSixJobs, {3, 3, 3});
  m.col_ub[0] = 0;
  const MipProblem p = problem(m);
  const ReplanHood h = replan_hood(p, plan);
  REQUIRE(h.refused == nullptr);
  CHECK(h.moved == 1);
  CHECK(h.violated_rows == 1);
  CHECK((free_names(m, p, h) == std::set<std::string>{"x0_1", "x0_2"}));
  CHECK(h.lb[0] == 0.0 && h.ub[0] == 0.0);
  const Enumerated hood = enumerate(m, 6, 3, h.lb, h.ub);
  CHECK(hood.feasible == 2);
  CHECK_NEAR(hood.best, enumerate(m, 6, 3, p.col_lb, p.col_ub).best, 1e-9);
  check_repaired(m, plan, hood.best, hood.worst);
}

// Linking rows: the site's load is a continuous column, and its capacity a bound on that column.
TEST(start_replan_continuous_load) {
  ModelBuilder b;
  std::vector<Index> x;
  for (int i = 0; i < 6; ++i) {
    for (int k = 0; k < 3; ++k) {
      x.push_back(b.add_col("x" + std::to_string(i) + "_" + std::to_string(k), kSixJobs[i][k], 0, 1, VarType::Integer));
    }
  }
  const double cap[3] = {1, 3, 2};
  std::vector<Index> load;
  for (int k = 0; k < 3; ++k) load.push_back(b.add_col("load" + std::to_string(k), 0, 0, cap[k]));
  for (int i = 0; i < 6; ++i) {
    const Index r = b.add_row("job" + std::to_string(i), 1, 1);
    for (int k = 0; k < 3; ++k) b.add_coef(r, x[i * 3 + k], 1);
  }
  for (int k = 0; k < 3; ++k) {
    const Index r = b.add_row("link" + std::to_string(k), 0, 0);
    for (int i = 0; i < 6; ++i) b.add_coef(r, x[i * 3 + k], 1);
    b.add_coef(r, load[k], -1);
  }
  const Model m = b.build();
  std::vector<double> plan = plan_values(kOldPlan, 3);
  plan.insert(plan.end(), {2, 2, 2});
  check_repaired(m, plan, 3.0, 5.0);  // as without the load columns: job 0 or job 1 to site 1
}

// No plan holds the change: the start is dropped, and the solve's answer is the model's.
TEST(start_replan_impossible) {
  const std::vector<double> plan = plan_values(kOldPlan, 3);
  const Model m = site_model(kSixJobs, {1, 2, 2});  // five places for six jobs
  for (int det = 0; det < 2; ++det) {
    const StartOutcome o = prepare(m, plan, true, det != 0);
    CHECK(o.x.empty());
    CHECK(!o.replanned);
    CHECK(!o.replan.empty());
    CHECK(o.message == prepare(m, plan, false, det != 0).message);
    const milp_test::ScopedEnv on("MILP_START_REPLAN", "1");
    const SolveResult r = solve(m, quiet_params(det != 0), plan);
    CHECK(r.status == Status::Infeasible);
    CHECK(!r.has_solution);
  }
}

// A row over most of the decisions, and each cap by itself: no neighbourhood, no sub-MIP, and the solve is unharmed.
TEST(start_replan_caps) {
  const std::vector<double> plan = plan_values(kOldPlan, 3);
  const Model m = site_model(kSixJobs, {1, 3, 2});
  const MipProblem p = problem(m);
  auto refused = [&](const ReplanCaps& caps) {
    const ReplanHood h = replan_hood(p, plan, caps);
    return h.refused != nullptr && h.lb.empty() && h.ub.empty();
  };
  ReplanCaps caps;
  CHECK(!refused(caps));
  caps.violated = 0;
  CHECK(refused(caps));
  caps = {};
  caps.rows = 2;
  CHECK(refused(caps));
  caps = {};
  caps.free_ints = 5;
  CHECK(refused(caps));
  caps = {};
  caps.levels = 1;
  CHECK(refused(caps));
  caps = {};
  caps.work = 60;  // the first reading of the matrix takes more
  CHECK(refused(caps));

  const std::vector<int> crowd(40, 0);
  const Costs cost(40, {0.0, 1.0});
  const Model dense = site_model(cost, {20, 20});
  const std::vector<double> crowded = plan_values(crowd, 2);
  const StartOutcome o = prepare(dense, crowded);
  CHECK(o.x.empty());
  CHECK(has(o.replan, "too many decisions in reach"));
  CHECK(has(o.replan, "sub-MIPs 0"));
  const milp_test::ScopedEnv on("MILP_START_REPLAN", "1");
  const SolveResult r = solve(dense, quiet_params(), crowded);
  CHECK(r.status == Status::Optimal);
  CHECK_NEAR(r.objective, 20.0, 1e-6);
}

// Interrupted, or at the work stop: no attempt, and the thread's work stop is as before.
TEST(start_replan_stops) {
  const std::vector<double> plan = plan_values(kOldPlan, 3);
  const Model m = site_model(kSixJobs, {1, 3, 2});
  {
    std::atomic<bool> stop{true};
    const InterruptScope scope(&stop);
    const StartOutcome o = prepare(m, plan);
    CHECK(o.x.empty());
    CHECK(!o.replanned);
    CHECK(has(o.replan, "interrupted"));
  }
  const StartOutcome o = prepare(m, plan, true, true, work::now());
  CHECK(o.x.empty());
  CHECK(has(o.replan, "sub-MIPs 0"));
  CHECK(work::stop_left() == -1);
  CHECK(!prepare(m, plan, true, true).x.empty());
}

// Starts that the attempt has no part in: the same point and message with it on and off.
TEST(start_replan_leaves_other_starts) {
  const Model m = site_model(kSixJobs, {1, 3, 2});
  const std::vector<double> good = plan_values({1, 0, 1, 1, 2, 2}, 3);
  std::vector<double> partial = plan_values(kOldPlan, 3), stuck = partial, infinite = partial;
  for (int j = 0; j < 6; ++j) partial[j] = kNaN;
  stuck[17] = kNaN;  // incomplete, and what is given overloads site 0
  infinite[0] = kInf;
  const std::vector<double> none(18, kNaN);
  for (const std::vector<double>& s : {good, partial, stuck, none, std::vector<double>{1, 0}}) {
    const StartOutcome off = prepare(m, s, false), on = prepare(m, s, true);
    CHECK(on.x == off.x);
    CHECK(on.message == off.message);
    CHECK(on.replan.empty());
  }
  CHECK(replan_hood(problem(m), infinite).refused != nullptr);
  CHECK(replan_hood(problem(m), stuck).refused != nullptr);
}

// The neighbourhood and the repaired point do not depend on the order of rows and columns, nor on the run.
TEST(start_replan_order) {
  const Model m = site_model(kSixJobs, {1, 3, 2});
  const std::vector<double> plan = plan_values(kOldPlan, 3);
  const MipProblem p = problem(m);
  const ReplanHood h = replan_hood(p, plan);
  REQUIRE(h.refused == nullptr);
  const std::set<std::string> names = free_names(m, p, h);
  for (int turn = 1; turn < 6; ++turn) {
    // Columns j * step mod 18 and rows i * step mod 9, step prime to both.
    const Index step = std::vector<Index>{1, 5, 7, 11, 13, 17}[static_cast<size_t>(turn)];
    ModelBuilder b;
    std::vector<double> turned;
    std::vector<Index> col(18), row(9);
    for (Index c = 0; c < 18; ++c) {
      const Index j = c * step % 18;
      col[j] = b.add_col(m.col_names[j], m.obj[j], m.col_lb[j], m.col_ub[j], VarType::Integer);
      turned.push_back(plan[j]);
    }
    for (Index r = 0; r < 9; ++r) {
      const Index i = r * step % 9;
      row[i] = b.add_row("r" + std::to_string(i), m.row_lb[i], m.row_ub[i]);
    }
    for (Index j = 0; j < 18; ++j) {
      for (Index k = m.A.begin(j); k < m.A.end(j); ++k) b.add_coef(row[m.A.index[k]], col[j], m.A.value[k]);
    }
    const Model t = b.build();
    const MipProblem q = problem(t);
    const ReplanHood g = replan_hood(q, turned);
    REQUIRE(g.refused == nullptr);
    CHECK(g.levels == h.levels);
    CHECK(g.rows == h.rows);
    CHECK(free_names(t, q, g) == names);
  }
  const StartOutcome a = prepare(m, plan, true, true), c = prepare(m, plan, true, true);
  CHECK(a.x == c.x);
  CHECK(!a.x.empty());
}

// The whole solve: the optimum with the switch off and on, with and without presolve, and the caller's bounds hold.
TEST(start_replan_solve) {
  const std::vector<double> plan = plan_values(kOldPlan, 3);
  Model m = site_model(kSixJobs, {1, 3, 2});
  m.col_ub[1] = 0;  // job 0 never on site 1
  const MipProblem p = problem(m);
  const double best = enumerate(m, 6, 3, p.col_lb, p.col_ub).best;
  for (int variant = 0; variant < 8; ++variant) {
    const milp_test::ScopedEnv env("MILP_START_REPLAN", variant & 4 ? "1" : nullptr);
    SolverParams params = quiet_params((variant & 1) != 0);
    params.presolve = (variant & 2) == 0;
    params.threads = variant & 1 ? 2 : 1;
    const SolveResult r = solve(m, params, plan);
    CHECK(r.status == Status::Optimal);
    REQUIRE(r.has_solution);
    CHECK_NEAR(r.objective, best, 1e-6);
    CHECK_NEAR(r.bound, best, 1e-6);
    CHECK(m.violation(r.x).max() <= 1e-6);
  }
}
