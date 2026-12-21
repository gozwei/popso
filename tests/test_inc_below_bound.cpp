// MILP_INC_BELOW_BOUND (T-0399): a point that would become the incumbent below the bound the search has proved is
// re-solved over its integers. Re-solved feasible and not below the bound, at a loss its violations explain, the point
// was only tolerance-feasible (taken, it lowered the reported bound with it: Objective = Bound beyond the optimum),
// and the re-solved point is taken instead. Otherwise (a larger loss, a re-solved point still below the bound, the
// integers infeasible) the bound is as much in doubt as the point, which is taken as before, or its re-solved point.
// No point is refused.
// On by default since T-0574 (MILP_INC_BELOW_BOUND=0 switches it off): the tests read the default with the variable
// unset (kDefault), the old behaviour with "0".

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/propagation.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// The switch's value in a ScopedEnv: unset, so the default (on) acts as the program ships.
constexpr const char* kDefault = nullptr;

// tight_row 2240003 #2802 (T-0398; T-0358's tests/data/regression/t0358_tight_row2802.mps). The optimum: aj1 = ay1 =
// 0, az1 = 108995712.40853065 (link1), av1 = 0 (r0), objective -0.108995712409. Row r0 has a right-hand side of 1.09e8
// and av1 a cost of -113.8: av1 = 9.4e-7 misses r0 by 9.6e-8, a few ulps of the side, and gains 1.07e-4.
const char* kTightRow2802 = R"(NAME
ROWS
 N  OBJ
 G  r0
 E  link1
 G  link2
 L  link3
COLUMNS
    MARKER0  'MARKER'  'INTORG'
    aj1  OBJ  -4.3031800158862094e-07
    aj1  r0  -152.84894121063783
    ay1  OBJ  9.188351044146131
    ay1  r0  152.84894121063783
    ay1  link1  0.0028857290744781494
    ay1  link2  0.004069730639457703
    ay1  link3  0.021178483552072226
    MARKER1  'MARKER'  'INTEND'
    az1  OBJ  -1e-09
    az1  r0  -1
    az1  link1  1
    az1  link2  1
    av1  OBJ  -113.81738427305771
    av1  r0  -0.10270762509639007
    av1  link3  0.10270762509639007
RHS
    RHS  r0  -108995712.40853065
    RHS  link1  108995712.40853065
    RHS  link2  108995712.40328896
    RHS  link3  0.02118844254297862
BOUNDS
 BV BND  aj1
 BV BND  ay1
 LO BND  az1  108995712.39921923
 UP BND  az1  108995712.40853065
 UP BND  av1  0.7552980219516238
ENDATA
)";

}  // namespace

// On the Mac (arm64) every default-mode run answered -0.10910258 / -0.10910258 without the switch: presolve's answer
// fails the postsolve check, the re-solve without presolve closes its root at -0.1090030747, then LMIP's late
// -0.10910258 (feasibility jump's -0.1090929474 under MILP_LMIP=0) became the incumbent and the bound. With the switch
// that point is re-solved to -0.1090008147 (not below the bound) and the run ends at the root's LP point,
// -0.1090030738 / -0.1090030738. That point is still 7.4e-6 below the optimum: av1 = 6.5e-8 misses r0 by 6.6e-9,
// under half an ulp of 1.09e8, so it is feasible as double arithmetic computes the row. The checks hold on the
// bound's side: never more than 1e-5 below the optimum (the late points were 1.07e-4 and 9.7e-5 below it).
// Deterministic mode at the default gap: LMIP's points, 1.09e-6 apart along the band, were taken down to the gap
// tolerance below the bound (-0.109013153); such points are re-solved too.
// MILP_LMIP is read once per process (as in regression_t0295_reduced_lp_tiny_row), so this checks LMIP's late point
// in the default environment; the feasibility jump's under MILP_LMIP=0 was checked from the CLI (T-0399's notes).
// Without the cuts' row tolerance (MILP_CUT_ROWTOL=0): with it, the default since T-0442, the search itself uses r0's
// tolerance and the bound ends 2.4e-5 below the optimum, in deterministic mode 1.07e-4, as without this switch.
TEST(inc_below_bound_late_point_does_not_lower_the_bound) {
  const Model m = read_mps_string(kTightRow2802);
  const double opt = -0.108995712409;
  struct Setting {
    const char* name;
    int threads;
    bool gap0, det;
  };
  const Setting settings[] = {{"def1", 1, false, false}, {"def4", 4, false, false}, {"g0t1", 1, true, false},
                              {"g0t4", 4, true, false},  {"g0det1", 1, true, true}, {"det1", 1, false, true},
                              {"det4", 4, false, true}};
  milp_test::ScopedEnv exact_cuts("MILP_CUT_ROWTOL", "0");
  milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", kDefault);
  for (const Setting& s : settings) {
    SolverParams p;
    p.verbosity = 0;
    p.threads = s.threads;
    p.deterministic = s.det;
    if (s.gap0) p.mip_rel_gap = 0.0, p.mip_abs_gap = 1e-9;
    p.time_limit = 30.0;
    p.mem_limit_mb = 2000;
    const SolveResult r = solve(m, p);
    if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
      std::fprintf(stderr, "  %s: %s\n", s.name, to_string(r.status));
      continue;
    }
    const bool ok = r.bound >= opt - 1e-5 && r.objective >= opt - 1e-5 && r.bound <= r.objective + 1e-12;
    if (!CHECK(ok)) {
      std::fprintf(stderr, "  %s: objective %.12g, bound %.12g (optimum %.12g)\n", s.name, r.objective, r.bound, opt);
    }
  }
}

namespace {

std::string regression_file(const char* name) { return std::string(MILP_SOURCE_DIR) + "/tests/data/regression/" + name; }

}  // namespace

// Scaled presolve fuzz slack 1077002 #3871 without presolve (T-0400): a node LP as the source. The root's bound is
// -2.217417e-6 and the root's integral LP point -2.200828921e-6 the incumbent; node 2's integral LP point,
// -0.005582031141 (row s2 off by 1e-6, w2's cost -5582), became the incumbent and the bound in every setting (exact
// optimum 0; v0.16.1 -2.2e-6). With the switch the point is re-solved over its integers to 0, not below the bound:
// the node closes on it (root reduced-cost fixing fixed both integers, so the re-solve is the subtree's optimum) and
// the answer is the root's point, -2.200828921e-6 / -2.200828921e-6. (Under MILP_LMIP=0, read once per process and
// so not checked here, deterministic mode met feasibility jump's walk along s2's band, some 600 points with the same
// integers down to -0.000558: one re-solve, its verdict reused; checked from the CLI.)
// Since MILP_PROP_ROBUST (T-0490, the default) propagation takes the search another way and node 2's point no longer
// comes (-2.2e-6 without the switch too); the test runs each setting with propagation's old sums as well
// (set_prop_robust(0)), where the band point comes and only the switch keeps it from the answer (T-0574: without it
// -0.00558 in all four settings).
TEST(inc_below_bound_node_lp_point_does_not_lower_the_bound) {
  const Model m = read_mps(regression_file("t0399_slack_case3871.mps"));
  milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", kDefault);
  struct PropRobust {
    explicit PropRobust(int mode) { set_prop_robust(mode); }
    ~PropRobust() { set_prop_robust(-1); }
  };
  struct Setting {
    const char* name;
    int threads;
    bool det;
    int prop_robust;
  };
  const Setting settings[] = {{"t1", 1, false, -1}, {"t4", 4, false, -1}, {"det1", 1, true, -1},
                              {"det4", 4, true, -1}, {"t1 prop0", 1, false, 0}, {"t4 prop0", 4, false, 0},
                              {"det1 prop0", 1, true, 0}, {"det4 prop0", 4, true, 0}};
  for (const Setting& s : settings) {
    PropRobust prop(s.prop_robust);
    SolverParams p;
    p.verbosity = 0;
    p.presolve = false;
    p.threads = s.threads;
    p.deterministic = s.det;
    p.time_limit = 30.0;
    p.mem_limit_mb = 2000;
    const SolveResult r = solve(m, p);
    if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
      std::fprintf(stderr, "  %s: %s\n", s.name, to_string(r.status));
      continue;
    }
    // Both at the root's bound or above it (the exact optimum 0 too), not at the band point's -0.00558.
    const bool ok = r.bound >= -2.3e-6 && r.objective >= -2.3e-6 && r.objective <= 1e-9 && r.bound <= r.objective + 1e-12;
    if (!CHECK(ok)) std::fprintf(stderr, "  %s: objective %.12g, bound %.12g\n", s.name, r.objective, r.bound);
  }
}

// The same model with the band point as the search's start: an incumbent taken before any bound is proven. On Linux
// (gcc's build, 4 threads) LMIP's early point did this: it came while the root LP ran, the root's bound -2.2e-6 then
// found the gap closed ("Incumbent -0.005582031141 meets the root LP bound: optimal"), -0.00558 / -0.00558; given as
// the start, the same in every setting. The root's bound now checks the incumbent it finds (below_bound_recheck): the
// band point is re-solved to 0, dropped, its re-solved point offered again, and the search ends at the root's point.
// (The search only; solve()'s own check of a user start is inc_below_bound_user_start's.)
TEST(inc_below_bound_start_point_checked_when_the_bound_comes) {
  const Model m = read_mps(regression_file("t0399_slack_case3871.mps"));
  MipProblem q;
  REQUIRE(MipProblem::from_model(m, &q));
  // y2 y1 b1 w2 w1 i: row s2 (0.161 y2 - 244.7 b1 + w2 + 0.0155 i <= 0) off by 1e-6; objective -0.005582031141.
  const std::vector<double> band = {0.0, 486079.3123319613, 0.0, 1e-6, 0.0, 0.0};
  milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", kDefault);
  struct Setting {
    const char* name;
    int threads;
    bool det;
  };
  const Setting settings[] = {{"t1", 1, false}, {"t4", 4, false}, {"det1", 1, true}, {"det4", 4, true}};
  for (const Setting& s : settings) {
    SolverParams p;
    p.verbosity = 0;
    p.threads = s.threads;
    p.deterministic = s.det;
    p.time_limit = 30.0;
    p.mem_limit_mb = 2000;
    SearchOptions opts;
    opts.check_resident = false;
    opts.start = band;
    Logger log(0);
    Timer timer;
    const MipResult r = branch_and_bound(q, p, log, timer, opts);
    if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
      std::fprintf(stderr, "  %s: %s\n", s.name, to_string(r.status));
      continue;
    }
    const bool ok = r.bound >= -2.3e-6 && r.objective >= -2.3e-6 && r.objective <= 1e-9 && r.bound <= r.objective + 1e-12;
    if (!CHECK(ok)) std::fprintf(stderr, "  %s: objective %.12g, bound %.12g\n", s.name, r.objective, r.bound);
  }
}

// The same start under a solution limit of 3 (T-0399's review): the start is one solution, and its re-solved point,
// offered again after the drop, is not a new one; the root's LP point -2.2e-6 is the second, and the search ends
// OPTIMAL. Counted again, the re-solved point made the root's the third: INTERRUPTED in every setting (T-0574).
TEST(inc_below_bound_dropped_start_counts_once) {
  const Model m = read_mps(regression_file("t0399_slack_case3871.mps"));
  MipProblem q;
  REQUIRE(MipProblem::from_model(m, &q));
  const std::vector<double> band = {0.0, 486079.3123319613, 0.0, 1e-6, 0.0, 0.0};
  milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", kDefault);
  struct Setting {
    const char* name;
    int threads;
    bool det;
  };
  const Setting settings[] = {{"t1", 1, false}, {"t4", 4, false}, {"det1", 1, true}, {"det4", 4, true}};
  for (const Setting& s : settings) {
    for (int run = 0; run < 3; ++run) {
      SolverParams p;
      p.verbosity = 0;
      p.threads = s.threads;
      p.deterministic = s.det;
      p.time_limit = 30.0;
      p.mem_limit_mb = 2000;
      SearchOptions opts;
      opts.check_resident = false;
      opts.start = band;
      opts.solution_limit = 3;
      // Opportunistic mode without the FJ / local-MIP helper (T-0889): its point 0 races the drop. Taken while the start
      // is the incumbent it is no new solution; taken between the drop and the re-solved point's return it is the
      // second, the root's LP point the third, and the search ends INTERRUPTED at the root's bound (server, gcc-fma,
      // t1 run 0: objective -2.2027e-06, bound -2.3830e-06). Deterministic mode takes its points at fixed syncs.
      opts.feasibility_jump = s.det;
      Logger log(0);
      Timer timer;
      const MipResult r = branch_and_bound(q, p, log, timer, opts);
      const bool ok = r.status == Status::Optimal && r.has_solution && r.objective >= -2.3e-6 &&
                      r.objective <= 1e-9 && r.bound <= r.objective + 1e-12;
      if (!CHECK(ok)) {
        std::fprintf(stderr, "  %s run %d: %s, objective %.12g, bound %.12g\n", s.name, run, to_string(r.status),
                     r.objective, r.bound);
      }
    }
  }
}

// The band point given to solve() as the user's start (T-0419). solve() answers with a start better than the search's
// answer, so without the switch the run ends at the start, -0.005582031141 / -0.005582031141. With it the start,
// below the search's bound, is re-solved to 0: the search's answer and bound stand.
TEST(inc_below_bound_user_start) {
  const Model m = read_mps(regression_file("t0399_slack_case3871.mps"));
  const std::vector<double> band = {0.0, 486079.3123319613, 0.0, 1e-6, 0.0, 0.0};
  struct Setting {
    const char* name;
    int threads;
    bool det;
  };
  const Setting settings[] = {{"t1", 1, false}, {"t4", 4, false}, {"det1", 1, true}, {"det4", 4, true}};
  for (const Setting& s : settings) {
    for (const bool presolve : {false, true}) {
      for (const bool on : {false, true}) {
        milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", on ? kDefault : "0");
        SolverParams p;
        p.verbosity = 0;
        p.presolve = presolve;
        p.threads = s.threads;
        p.deterministic = s.det;
        p.time_limit = 30.0;
        p.mem_limit_mb = 2000;
        const SolveResult r = solve(m, p, band);
        if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
          std::fprintf(stderr, "  %s presolve %d switch %d: %s\n", s.name, presolve, on, to_string(r.status));
          continue;
        }
        const bool ok = on ? r.bound >= -2.3e-6 && r.objective >= -2.3e-6 && r.objective <= 1e-9 &&
                                 r.bound <= r.objective + 1e-12
                           : std::abs(r.objective + 0.005582031141) <= 1e-9 && r.bound <= r.objective + 1e-12;
        if (!CHECK(ok)) {
          std::fprintf(stderr, "  %s presolve %d switch %d: objective %.12g, bound %.12g\n", s.name, presolve, on,
                       r.objective, r.bound);
        }
      }
    }
  }
}

// The test solve() gives the start, on the same point, with each outcome: re-solved to 0, not below the bound -2.2e-6
// (the point gives way and is left as it was), or still below a bound of 1 (that bound is in doubt: the re-solved
// point holds); a point not below the bound, and any point with the switch off, holds as it is.
TEST(inc_below_bound_point_holds) {
  const Model m = read_mps(regression_file("t0399_slack_case3871.mps"));
  MipProblem q;
  REQUIRE(MipProblem::from_model(m, &q));
  const std::vector<double> band = {0.0, 486079.3123319613, 0.0, 1e-6, 0.0, 0.0};
  const double given = q.objective(band);
  CHECK(std::abs(given + 0.005582031141) <= 1e-9);
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.time_limit = 30.0;
  Logger log(0);
  struct Case {
    const char* env;
    double bound;
    bool holds, moved;
  };
  const Case cases[] = {{kDefault, -2.2e-6, false, false}, {kDefault, 1.0, true, true}, {kDefault, -1.0, true, false},
                        {kDefault, -kInf, true, false},    {"1", -2.2e-6, false, false}, {"0", -2.2e-6, true, false}};
  for (const Case& c : cases) {
    milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", c.env);
    std::vector<double> x = band;
    double obj = given;
    Timer timer;
    const bool holds = below_bound_point_holds(q, p, log, timer, c.bound, x, obj);
    const bool ok = holds == c.holds && (c.moved ? x != band && std::abs(obj) <= 1e-5 && std::abs(q.objective(x) - obj) <= 1e-9
                                                 : x == band && obj == given);
    if (!CHECK(ok)) {
      std::fprintf(stderr, "  switch %s, bound %g: holds %d, objective %.12g\n", c.env ? c.env : "unset", c.bound,
                   holds, obj);
    }
  }
}

// A bound that the incumbent's own cutoff raised does not judge that incumbent: scaled search fuzz zerohalf 3990008
// #1972. The optimum -2.003404452 (here the start: violation 1.1e-9, its integers infeasible at the re-solve's 1e-9)
// pruned the root's probes until the root's bound stood at -2; checked against that bound (79c4754e) it was refused
// and dropped, and the answer was -2. Such bounds are capped by the incumbent (below_note_bound).
TEST(inc_below_bound_keeps_the_incumbent_that_raised_the_bound) {
  const Model m = read_mps(regression_file("t0399_zerohalf_case1972.mps"));
  MipProblem q;
  REQUIRE(MipProblem::from_model(m, &q));
  const double opt = -2.003404452;
  milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", kDefault);
  struct Setting {
    const char* name;
    int threads;
    bool det, start;
  };
  const Setting settings[] = {{"t1", 1, false, true},      {"t4", 4, false, true},      {"det1", 1, true, true},
                              {"det4", 4, true, true},     {"t1 none", 1, false, false}, {"t4 none", 4, false, false},
                              {"det1 none", 1, true, false}, {"det4 none", 4, true, false}};
  for (const Setting& s : settings) {
    SolverParams p;
    p.verbosity = 0;
    p.threads = s.threads;
    p.deterministic = s.det;
    p.time_limit = 30.0;
    p.mem_limit_mb = 2000;
    SearchOptions opts;
    opts.check_resident = false;
    if (s.start) opts.start = {0.0, 0.0, 2.0, 5.0, 5.0};  // x0 x1 x2 p0 q0
    Logger log(0);
    Timer timer;
    const MipResult r = branch_and_bound(q, p, log, timer, opts);
    if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
      std::fprintf(stderr, "  %s: %s\n", s.name, to_string(r.status));
      continue;
    }
    if (!CHECK(std::abs(r.objective - opt) <= 1e-6 && std::abs(r.bound - opt) <= 1e-6)) {
      std::fprintf(stderr, "  %s: objective %.12g, bound %.12g (optimum %.12g)\n", s.name, r.objective, r.bound, opt);
    }
  }
}

// The proven bound itself can be wrong, and then the point below it is the answer: scaled presolve fuzz models whose
// presolved model's root LP lies above the optimum (main's faults; the switch off answers them right because the
// final bound takes min(bound, incumbent)). lift_round 3990002 #6965: LMIP's 65.0260907 against the root's 75.87990882
// re-solves over its integers to itself (violation 0), still below: taken. sparsify 3990001 #10532 (maximize): LMIP's
// -8 against the root's -9 has integers infeasible in the presolved model at 1e-9: taken. Refused (c2e490d8), the
// answers were 75.87990882 and -9.
// Deterministic mode only: in opportunistic mode the root closes on the wrong bound at once and LMIP's point arrives
// only if its thread reports before the search stops it (1 of 11 runs of these tests did not; the switch off as well).
TEST(inc_below_bound_keeps_a_point_below_a_wrong_bound) {
  milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", kDefault);
  struct Case {
    const char* file;
    double opt;
  };
  const Case cases[] = {{"t0399_lift_round_case6965.mps", 65.026090697}, {"t0399_sparsify_case10532.mps", -8.0}};
  for (const Case& c : cases) {
    const Model m = read_mps(regression_file(c.file));
    SolverParams p;
    p.verbosity = 0;
    p.threads = 1;
    p.deterministic = true;
    p.time_limit = 30.0;
    p.mem_limit_mb = 2000;
    const SolveResult r = solve(m, p);
    if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
      std::fprintf(stderr, "  %s: %s\n", c.file, to_string(r.status));
      continue;
    }
    const double tol = 1e-6 * std::max(1.0, std::abs(c.opt));
    if (!CHECK(std::abs(r.objective - c.opt) <= tol && std::abs(r.bound - c.opt) <= tol)) {
      std::fprintf(stderr, "  %s: objective %.12g, bound %.12g (optimum %.12g)\n", c.file, r.objective, r.bound, c.opt);
    }
  }
}

// The switch costs no answer: scaled presolve fuzz slack models without presolve, each against the switch off. The
// re-solve and the bound come from the same LP code, so a wrong bound can be confirmed by a wrong re-solve: 3990011
// #4800's root LP stops at 460.16 and the re-solve of LMIP's 21.1245495206 (the optimum, violation 2.2e-8) with it;
// 3990006 #1063's root at -3.403588649, LMIP's optimum -3.410743659. The duals show it: the violations are worth far
// less than the loss. d4766c3e took the re-solved points. 3990004 #1906 (gap 0): a node LP point, violation 7.4e-10
// and 4.6e-7 below the bound, was replaced by its re-solved point and its node's subtree then counted as open: NUMERIC
// where the switch off ends OPTIMAL. Such a point is now replaced only where that costs no OPTIMAL.
// Against the switch off rather than the optimum: the LP's faults may differ between machines. Deterministic mode
// only (in opportunistic mode whether LMIP's point comes before the search stops is a matter of time). Without the
// cuts' row tolerance (MILP_CUT_ROWTOL=0): with it, the default since T-0442, #1906 ends with the switch off at a
// point that uses the whole tolerance (1.48192548, violation 1e-6), which the switch replaces by one that uses none
// (1.48265064; with presolve every setting answered 1.48265532 until T-0437, and 1.48265064 since).
TEST(inc_below_bound_answers_as_well_as_without_it) {
  milp_test::ScopedEnv exact_cuts("MILP_CUT_ROWTOL", "0");
  for (const char* file : {"t0399_slack_case1063.mps", "t0399_slack_case4800.mps", "t0399_slack_case1906.mps"}) {
    const Model m = read_mps(regression_file(file));
    for (const bool gap0 : {false, true}) {
      SolverParams p;
      p.verbosity = 0;
      p.presolve = false;
      p.threads = 1;
      p.deterministic = true;
      if (gap0) p.mip_rel_gap = 0.0, p.mip_abs_gap = 1e-9;
      p.time_limit = 30.0;
      p.mem_limit_mb = 2000;
      SolveResult off, on;
      {
        milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", "0");
        off = solve(m, p);
      }
      {
        milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", kDefault);
        on = solve(m, p);
      }
      CHECK(off.status == Status::Optimal);
      if (!CHECK(on.status == off.status && on.has_solution == off.has_solution)) {
        std::fprintf(stderr, "  %s%s: %s, without the switch %s\n", file, gap0 ? " gap 0" : "", to_string(on.status),
                     to_string(off.status));
        continue;
      }
      const double tol = 1e-6 * std::max(1.0, std::abs(off.objective));
      if (!CHECK(on.objective <= off.objective + tol && on.bound <= on.objective + tol)) {
        std::fprintf(stderr, "  %s%s: objective %.12g, bound %.12g, without the switch %.12g\n", file,
                     gap0 ? " gap 0" : "", on.objective, on.bound, off.objective);
      }
    }
  }
}

// Presolve fuzz covering 5220003 #3709, the presolved model alone (T-0541): sparsify's r1 - 16 r2, divided by 32
// (MILP_SPARSIFY_TOL: the row has a continuous column, c5), leaves a row on which LMIP's walk lowers c5 1e-6 at a
// time within its own row tolerance (1e-7, 3.125e-8 a step): 16 -> 15.999997, 3e-6 below the root's bound 16, and
// the search took that point as the answer and the bound (default mode, 1 and 4 threads, gap 0: 20 of 20 runs on
// the Mac; deterministic mode answers 16, polished at the end, with the bound 15.999997). With the switch the point
// is re-solved over its integers to 16 and that is taken, the bound 16. Whether LMIP's point comes before the search
// stops is a matter of time in default mode, so the test asks for the right answer in every setting and does not
// check the switch off (T-0574: every run of it fails without the switch).
TEST(inc_below_bound_lmip_walk_below_the_root_bound) {
  const Model m = read_mps(regression_file("t0574_covering_case3709_reduced.mps"));
  milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", kDefault);
  struct Setting {
    const char* name;
    int threads;
    bool det;
  };
  const Setting settings[] = {{"t1", 1, false}, {"t4", 4, false}, {"det1", 1, true}, {"det4", 4, true}};
  for (const Setting& s : settings) {
    for (int run = 0; run < 3; ++run) {
      SolverParams p;
      p.verbosity = 0;
      p.presolve = false;
      p.threads = s.threads;
      p.deterministic = s.det;
      p.mip_rel_gap = 0.0, p.mip_abs_gap = 1e-9;
      p.time_limit = 10.0;
      p.mem_limit_mb = 500;
      const SolveResult r = solve(m, p);
      if (!CHECK(r.status == Status::Optimal && r.has_solution)) {
        std::fprintf(stderr, "  %s run %d: %s\n", s.name, run, to_string(r.status));
        continue;
      }
      if (!CHECK(std::abs(r.objective - 16.0) <= 1e-7 && r.bound >= 16.0 - 1e-7 && r.bound <= r.objective + 1e-12)) {
        std::fprintf(stderr, "  %s run %d: objective %.12g, bound %.12g (optimum 16)\n", s.name, run, r.objective,
                     r.bound);
      }
    }
  }
}

// MILP_NODE_LP_CAP (T-0591, on by default): in a deterministic tree task under a work limit the repair LPs stop at
// the task's share of the work left (t_repair_stop), and the re-solve of a point below the proven bound is such an LP.
// Stopped there, it gives no verdict, and the point is refused: taken undecided, as an LP stopped by anything else is,
// #3871's band point lowered the bound again (prop0, 4 threads, --work-limit 3003500 on the Mac: OPTIMAL at
// -0.005582031141 / -0.005582031141, the exact optimum 0). The node whose LP point it is is branched, not closed on it:
// with every integer fixed, unsolved_branch decides the leaf without the stop (the re-solve to 0).
// Swept over work limits around the run's own work (the window that reaches the stop: some 1000 units past it at 4
// threads), with the caps as they ship and forced tiny: no answer below the root's point and no bound above the
// optimum, at any limit; and at least one refusal with the forced cap (the path is reached). Without a work limit
// (below every cap) the caps change nothing: status, objective, bound, nodes and work as with both caps off.
TEST(inc_below_bound_refused_at_the_repair_stop) {
  const Model m = read_mps(regression_file("t0399_slack_case3871.mps"));
  milp_test::ScopedEnv env("MILP_INC_BELOW_BOUND", kDefault);
  struct PropRobust {
    explicit PropRobust(int mode) { set_prop_robust(mode); }
    ~PropRobust() { set_prop_robust(-1); }
  };
  struct Cap {
    Cap(double rel, double min) { set_node_lp_cap(rel, min); }
    ~Cap() { set_node_lp_cap(-1.0, -1.0); }
  };
  long long forced_refused = 0;
  for (const int prop : {0, -1}) {
    PropRobust robust(prop);
    for (const int threads : {1, 4}) {
      SolverParams p;
      p.verbosity = 0;
      p.presolve = false;
      p.threads = threads;
      p.deterministic = true;
      p.time_limit = 30.0;
      p.mem_limit_mb = 2000;
      SolveResult off, shipped;
      {
        const Cap cap(0.0, -1.0);
        off = solve(m, p);
      }
      shipped = solve(m, p);
      const bool same = shipped.status == off.status && shipped.objective == off.objective &&
                        shipped.bound == off.bound && shipped.stats.nodes == off.stats.nodes &&
                        shipped.stats.work == off.stats.work;
      if (!CHECK(same && off.status == Status::Optimal)) {
        std::fprintf(stderr, "  prop %d, %d threads: caps off %s %.12g / %.12g, %lld nodes, work %lld; shipped %s "
                     "%.12g / %.12g, %lld nodes, work %lld\n", prop, threads, to_string(off.status), off.objective,
                     off.bound, static_cast<long long>(off.stats.nodes), off.stats.work, to_string(shipped.status),
                     shipped.objective, shipped.bound, static_cast<long long>(shipped.stats.nodes), shipped.stats.work);
      }
      if (threads == 1) continue;  // the one-thread tree has no tasks, so no repair stop: the free runs only
      for (const bool forced : {false, true}) {
        const Cap cap(forced ? 1e-9 : -1.0, forced ? 2000.0 : -1.0);
        const long long w0 = solve(m, p).stats.work;
        long long refused = 0, runs = 0;
        for (long long w = w0 - 1500; w <= w0 + 4000; w += 50) {
          SolverParams q = p;
          q.work_limit = static_cast<double>(w);
          const NodeLpCapCounts c0 = node_lp_cap_counts();
          const SolveResult r = solve(m, q);
          refused += node_lp_cap_counts().below - c0.below;
          ++runs;
          // The band point -0.00558 neither the answer nor the bound; the exact optimum 0 not cut off.
          const bool ok = (r.status == Status::Optimal || r.status == Status::IterationLimit) && r.bound <= 1e-9 &&
                          (!r.has_solution || (r.objective >= -2.3e-6 && r.objective <= 1e-9 &&
                                               r.bound <= r.objective + 1e-12)) &&
                          (r.status != Status::Optimal || r.bound >= -2.3e-6);
          if (!CHECK(ok)) {
            std::fprintf(stderr, "  prop %d, forced %d, work limit %lld: %s, objective %.12g, bound %.12g\n", prop,
                         static_cast<int>(forced), w, to_string(r.status), r.objective, r.bound);
          }
        }
        std::printf("  prop %d, %d threads, forced %d: work %lld, %lld limits, %lld points refused at the stop\n",
                    prop, threads, static_cast<int>(forced), w0, runs, refused);
        if (forced && prop == 0) forced_refused += refused;
      }
    }
  }
  CHECK(forced_refused > 0);
}
