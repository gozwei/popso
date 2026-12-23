// MILP_ANSWER_RETRY (T-0765; off by default): an answer whose point the final check (MILP_ANSWER_EXACT) refuses is
// repaired by exactly summed rows (search/exact_repair.hpp), and one bounded solve without presolve from the repaired
// point, whose search takes only points that hold exactly, decides whether the model is solved.
// The models: the gadget of T-0760's review (below), and models of the adversary's chain family (T-0754, seed 7540001),
// which presolve solves alone, to a point that misses an equation with terms of 1e10 to 1e13. #12's value is right; in
// #987 and #9498 the NUMERIC hides a wrong one (33 above the optimum, 4 above it). #268 and the ratio family's #6315 are
// the controls of two wrong answers of the switch's first version. Those of seed 7650011 (families prod, chain, ratio and
// par) are of the 59 that the second solve answered wrong before its bound had to agree with what exact_repair proves
// about the refused point's integers; par #18907 of seed 7650013 is one that had nothing to agree with. The optima are
// the exact oracle's (tools/adversary/oracle.py).

#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "col_scale.hpp"
#include "fuzz_limit.hpp"
#include "milp/core/model.hpp"
#include "milp/io/lp_reader.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/exact_repair.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// M = 2^50: at x0 = 1 the rows hold y0 at 0 exactly, and at up to 0.125 in double arithmetic. The optimum is 3.
const char* const kGadget =
    "Maximize\n obj: y0 + y1 + v\nSubject To\n"
    " c0: y0 - 1125899906842624 x0 <= 0\n c1: y0 + 1125899906842624 x0 <= 1125899906842624\n"
    " c2: y1 - 3377699720527872 x1 <= 0\n c3: y1 + 3377699720527872 x1 <= 3377699720527872\n"
    " c4: z + v + 2 x0 + 3 x1 + 2 x2 + x3 <= 7\n c5: v - 2 z <= 1\n"
    "Bounds\n z <= 4\n v <= 3\nGeneral\n z\nBinary\n x0 x1 x2 x3\nEnd\n";

// MILP_LP_REFUSED_BOUND at 0 for the scope (main's value before T-0723), then back to the environment. At 2 or more an LP
// whose range repair is refused gets no bound, and on the two unbounded ratio models below the search then ends NUMERIC
// by itself: no point reaches the final check, and nothing is refused (the band-ray -> NUMERIC answers of T-0723). At 0
// the search overlooks the ray as it did when these tests were written, and the final check sees its point.
struct RefusedBoundOff {
  RefusedBoundOff() { DualSimplex::set_refused_bound(0); }
  ~RefusedBoundOff() { DualSimplex::set_refused_bound(-1); }
  RefusedBoundOff(const RefusedBoundOff&) = delete;
  RefusedBoundOff& operator=(const RefusedBoundOff&) = delete;
};

Model chain(const char* name) {
  return read_mps(std::string(MILP_SOURCE_DIR) + "/tests/data/regression/t0765_" + name + ".mps");
}

Index col(const Model& m, const char* name) {
  Index j = 0;
  while (j < m.num_cols() && m.col_names[static_cast<size_t>(j)] != name) ++j;
  REQUIRE(j < m.num_cols());
  return j;
}

SolverParams params() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// One solve with the switch at `value`, and what the switch counted in it.
struct Run {
  SolveResult r;
  AnswerRetryCounts n;
};
Run run(const Model& m, const SolverParams& p, const char* value) {
  const milp_test::ScopedEnv env("MILP_ANSWER_RETRY", value);
  const AnswerRetryCounts a = answer_retry_counts();
  Run out;
  out.r = solve(m, p);
  const AnswerRetryCounts b = answer_retry_counts();
  out.n.refused = b.refused - a.refused, out.n.repaired = b.repaired - a.repaired;
  out.n.resolves = b.resolves - a.resolves, out.n.taken = b.taken - a.taken, out.n.limit = b.limit - a.limit;
  out.n.unproven = b.unproven - a.unproven, out.n.refuted = b.refuted - a.refuted;
  return out;
}

// MILP_LP_OPEN_RAY's mode set for the scope (DualSimplex::set_open_ray; -1 gives the environment's back).
struct OpenRayMode {
  explicit OpenRayMode(int mode) { DualSimplex::set_open_ray(mode); }
  ~OpenRayMode() { DualSimplex::set_open_ray(-1); }
  OpenRayMode(const OpenRayMode&) = delete;
  OpenRayMode& operator=(const OpenRayMode&) = delete;
};

// As shipped (T-0830's presolve defaults) presolve no longer makes the wrong point: the exact optimum, nothing refused.
void solved_as_shipped(const Model& m, double optimum, double tol) {
  for (const char* value : {"0", "1"}) {
    const Run r = run(m, params(), value);
    CHECK(r.r.status == Status::Optimal && r.n.refused == 0 && r.n.resolves == 0);
    CHECK_NEAR(r.r.objective, optimum, tol);
    CHECK(r.r.has_solution && answer_holds(m, r.r.x));
  }
}

}  // namespace

TEST(answer_retry_switch_values) {
  milp_test::ScopedEnv env;
  for (const char* off : {static_cast<const char*>(nullptr), "", "0", "x"}) {
    env.set("MILP_ANSWER_RETRY", off);
    CHECK(!answer_retry());
  }
  env.set("MILP_ANSWER_RETRY", "1");
  CHECK(answer_retry());
}

// The gadget at x0 = 1 with the LP's y0 = 0.1: the final check refuses the point, the repaired one has y0 = 0 and the
// proven bound is its objective. With c4 broken by the integers alone nothing is left.
TEST(answer_retry_repair_gadget) {
  const Model m = read_lp_string(kGadget);
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
  const size_t y0 = static_cast<size_t>(col(m, "y0")), x0 = static_cast<size_t>(col(m, "x0")),
               x1 = static_cast<size_t>(col(m, "x1")), x2 = static_cast<size_t>(col(m, "x2")),
               z = static_cast<size_t>(col(m, "z")), v = static_cast<size_t>(col(m, "v"));
  x[x0] = 1.0, x[y0] = 0.1, x[z] = 1.0, x[v] = 3.0;
  CHECK(p.max_violation(x) <= 1e-6);
  CHECK(answer_refused(p, x));
  CHECK(answer_refused(m, x));
  const ExactRepair r = exact_repair(p, x, p.col_lb, p.col_ub);
  REQUIRE(r.holds);
  CHECK(!answer_refused(p, r.x));
  CHECK(p.max_violation_exact(r.x, 0.0) <= 1e-6);
  CHECK(r.x[x0] == 1.0 && r.x[z] == 1.0);
  CHECK_NEAR(r.objective, -3.0, 2e-6);  // the problem minimizes
  CHECK_NEAR(r.bound, -3.0, 2e-6);
  CHECK(!r.infeasible);
  x[x1] = x[x2] = 1.0, x[z] = 4.0;  // 4 + 2 + 3 + 2 > 7, v >= 0
  const ExactRepair none = exact_repair(p, x, p.col_lb, p.col_ub);
  CHECK(!none.holds && none.infeasible);
  // Integer columns beyond their bounds: not an assignment of the node, and nothing is said about it.
  x[z] = 9.0;
  const ExactRepair outside = exact_repair(p, x, p.col_lb, p.col_ub);
  CHECK(!outside.holds && !outside.infeasible && outside.bound == -kInf);
}

// Chain #12: X1 near 598127964.58 with the coefficient -11008 in an equation: one ulp of it moves the row by 1.3e-3, so
// the rows hold only with X1 at a double and X2, X7 taking up the rest: not at the nearest doubles of an LP's vertex.
TEST(answer_retry_repair_wide_column) {
  const Model m = chain("chain12");
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
  const size_t x1 = static_cast<size_t>(col(m, "X1"));
  x[x1] = 598127964.5813954;
  CHECK(answer_refused(p, x));
  const ExactRepair r = exact_repair(p, x, p.col_lb, p.col_ub);
  REQUIRE(r.holds);
  CHECK(p.max_violation_exact(r.x, 0.0) <= 1e-6);
  CHECK_NEAR(r.objective, 0.0, 1e-9);
  CHECK_NEAR(r.bound, 0.0, 1e-9);
  CHECK(r.x[static_cast<size_t>(col(m, "X2"))] > 0.0);
  // The same again: no clock and no state in it.
  const ExactRepair again = exact_repair(p, x, p.col_lb, p.col_ub);
  CHECK(again.holds && again.x == r.x && again.bound == r.bound);
}

// Chain #2372: X2 is a double near 2644042841 in two rows, and at the best one X0 must share a rest between the other two
// rows that leaves each of them 0.983e-6 off at the least: the repair tries up to the edge of the tolerance.
TEST(answer_retry_repair_edge) {
  const Model m = chain("chain2372");
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
  x[static_cast<size_t>(col(m, "X2"))] = 2644042841.0153846;
  CHECK(answer_refused(p, x));
  const ExactRepair r = exact_repair(p, x, p.col_lb, p.col_ub);
  REQUIRE(r.holds);
  const double miss = p.max_violation_exact(r.x, 0.0);
  CHECK(miss <= 1e-6 && miss >= 0.98e-6);
  CHECK(r.objective == 0.0 && r.bound == 0.0);
}

namespace {

// The gadget as it was before T-0771's defaults, for the scope: its y0 and y1 are tiny columns, and unscaled
// (MILP_LP_COL_SCALE=0) the LP gives the point that the final check refuses. MILP_LMIP_EXACT=0 too: MILP_LMIP is read once
// per process, so where another test has solved a MILP before, local MIP runs here whatever MILP_LMIP says, and with the
// exact measure it finds the optimum itself.
struct GadgetRefused {
  const milp_test::ColScale unscaled{0};
  const milp_test::ScopedEnv lmip_exact{"MILP_LMIP_EXACT", "0"};
};

}  // namespace

// The review's gadget without presolve and local MIP: NUMERIC 3.1097 with the switch off, the optimum with it on. That is
// without the defaults of T-0771 (GadgetRefused). With them it is the optimum with nothing refused, the switch on or off.
TEST(answer_retry_gadget) {
  const Model m = read_lp_string(kGadget);
  const milp_test::ScopedEnv lmip("MILP_LMIP", "0");
  SolverParams p = params();
  p.presolve = false;
  {
    const milp_test::ColScale scaled(2);
    const milp_test::ScopedEnv exact("MILP_LMIP_EXACT", "1");
    for (const char* value : {"0", "1"}) {
      const Run s = run(m, p, value);
      CHECK(s.r.status == Status::Optimal);
      CHECK_NEAR(s.r.objective, 3.0, 3e-6);
      CHECK_NEAR(s.r.bound, 3.0, 3e-6);
      CHECK(s.r.has_solution && !answer_refused(m, s.r.x));
      CHECK(s.n.refused == 0 && s.n.resolves == 0);
    }
  }
  const GadgetRefused old;
  const Run off = run(m, p, "0");
  CHECK(off.r.status == Status::NumericalError);
  CHECK(off.r.objective > 3.0 + 1e-3);
  CHECK(off.n.refused == 0 && off.n.resolves == 0);
  const Run on = run(m, p, "1");
  CHECK(on.r.status == Status::Optimal);
  CHECK_NEAR(on.r.objective, 3.0, 3e-6);
  CHECK_NEAR(on.r.bound, 3.0, 3e-6);
  CHECK(!answer_refused(m, on.r.x));
  CHECK(on.n.refused == 1 && on.n.repaired == 1 && on.n.resolves == 1 && on.n.taken == 1);
}

// The chain models: NUMERIC with the switch off; OPTIMAL at the exact optimum with it, also where the refused answer's
// own value was wrong: that is with MILP_FORCING_EXACT=0; as shipped (=1 since T-0830) the refused value is the optimum.
// The switch needs the final check: with MILP_ANSWER_EXACT=1 nothing is refused.
TEST(answer_retry_chain) {
  struct Case {
    const char* name;
    double optimum;
    bool hidden;  // the refused answer is worse than the optimum, with MILP_FORCING_EXACT=0
  };
  for (const Case& c : {Case{"chain12", 0.0, false}, Case{"chain987", -7567594.019311798, true},
                        Case{"chain9498", -5.0, true}, Case{"chain2372", 0.0, false}}) {
    const Model m = chain(c.name);
    const double tol = 2e-6 * std::max(1.0, std::abs(c.optimum));
    for (const char* forcing : {"0", static_cast<const char*>(nullptr)}) {
      const milp_test::ScopedEnv old("MILP_FORCING_EXACT", forcing);
      const Run off = run(m, params(), "0");
      CHECK(off.r.status == Status::NumericalError);
      CHECK((off.r.objective > c.optimum + tol) == (c.hidden && forcing != nullptr));
      for (const bool deterministic : {true, false}) {
        SolverParams p = params();
        p.deterministic = deterministic;
        const Run on = run(m, p, "1");
        CHECK(on.r.status == Status::Optimal);
        CHECK_NEAR(on.r.objective, c.optimum, tol);
        CHECK(on.r.has_solution && answer_holds(m, on.r.x));
        CHECK(on.n.refused == 1 && on.n.taken == 1);
      }
      const milp_test::ScopedEnv warn("MILP_ANSWER_EXACT", "1");
      CHECK(run(m, params(), "1").n.refused == 0);
    }
  }
}

// Chain #268: the second solve's LP point has an integer column 5e-7 off its integer, and with it rounded a row of small
// terms misses by 1.7e-4, which the final check lets stand. What replaces a refused answer holds with integral integers.
TEST(answer_retry_integers_integral) {
  const Model m = chain("chain268");
  CHECK(run(m, params(), "0").r.status == Status::NumericalError);
  for (const bool deterministic : {true, false}) {
    SolverParams p = params();
    p.deterministic = deterministic;
    const Run on = run(m, p, "1");
    CHECK(on.r.status == Status::Optimal);
    CHECK(on.n.refused == 1 && on.n.taken == 1);
    REQUIRE(on.r.has_solution);
    CHECK(answer_holds(m, on.r.x));
    for (Index j = 0; j < m.num_cols(); ++j) {
      const size_t s = static_cast<size_t>(j);
      if (m.col_type[s] != VarType::Continuous) CHECK(on.r.x[s] == std::round(on.r.x[s]));
    }
  }
}

// Ratio #6315 is unbounded. Presolve says so (unbounded or infeasible). With MILP_LP_OPEN_RAY=1 (the columns only, the
// default before T-0879) the search without it overlooks the ray, which runs along a row's slack: with
// MILP_LP_REFUSED_BOUND at 0 (the default before T-0723) the final check refuses its point: no second search of that
// kind, and the answer stays NUMERIC. With MILP_LP_REFUSED_BOUND at 2 or more (3 since T-0723) the search's LPs get no
// bound and it ends NUMERIC by itself: nothing reaches the final check. By default (MILP_LP_OPEN_RAY=2 since T-0879) the
// LP's row check proves the ray: UNBOUNDED, with no point refused, the switch on or off; that arm is checked only where
// MILP_LP_OPEN_RAY is not set (the environment's mode is read once). The NUMERIC arms with MILP_LP_BAND_RAY at 0: on (the
// default since T-0993) it proves the ray where the answer has a point within the tolerance, as on x86-64: UNBOUNDED.
TEST(answer_retry_not_against_presolve) {
  const Model m = chain("ratio6315");
  for (const bool pinned : {false, true}) {
    const OpenRayMode columns(1);
    const std::unique_ptr<RefusedBoundOff> old(pinned ? new RefusedBoundOff : nullptr);
    const bool quiet = DualSimplex::refused_bound_mode() >= 2;
    const Status now = run(m, params(), "0").r.status;
    CHECK(now == Status::Unbounded || now == Status::NumericalError);
    const milp_test::ScopedEnv band("MILP_LP_BAND_RAY", "0");
    CHECK(run(m, params(), "0").r.status == Status::NumericalError);
    const Run on = run(m, params(), "1");
    CHECK(on.r.status == Status::NumericalError);
    CHECK(on.r.stats.presolve.unbounded_or_infeasible);
    CHECK(on.n.refused == (quiet ? 0 : 1) && on.n.resolves == 0 && on.n.taken == 0);
  }
  if (std::getenv("MILP_LP_OPEN_RAY") != nullptr) return;
  for (const char* value : {"0", "1"}) {
    const Run def = run(m, params(), value);
    CHECK(def.r.status == Status::Unbounded);
    CHECK(def.r.stats.presolve.unbounded_or_infeasible);
    CHECK(def.n.refused == 0 && def.n.resolves == 0 && def.n.taken == 0);
  }
}

// The second solve proves a wrong value here (adversary seed 7650011: prod #92 -20 for -30, prod #1413 0 for -15, chain
// #4402 12 for 0, chain #3379 a bound 9 above the optimum; ratio #19978 is unbounded and was OPTIMAL -43008; seed
// 7650012: chain #10330 2 for 0). Its bound is above what the refused point's integers allow, or nothing is proven about
// them: the answer stays NUMERIC. The last bits decide which second solves end so: #4402 and #3379 on arm64, #10330 on
// x86-64. The others end unproven, or (#3379 on x86-64) right and are taken. No wrong value is OPTIMAL on either.
// The refused answers are those of presolve before T-0867: since MILP_SUBST_ROUNDOFF is the default, presolve answers
// prod #92 right by itself (a cancelled coefficient taken at its exact value), on arm64 and x86-64 alike.
// With MILP_FIXED_LP_SAFE on and MILP_LP_REFUSED_BOUND at 2 or more (the defaults since T-0723) the search on #19978 ends
// NUMERIC by itself: the node with every integer fixed proves no bound and is given up, and nothing reaches the final
// check. Its refusal is checked with MILP_LP_REFUSED_BOUND at 0, after the loop. All of that with MILP_LP_BAND_RAY at 0: on
// (the default since T-0993) it proves a ray where the answer would be NUMERIC, and #19978 is UNBOUNDED, as it should be.
TEST(answer_retry_second_proof_wrong) {
  CHECK(run(chain("ratio19978"), params(), "0").r.status == Status::Unbounded);
  const milp_test::ScopedEnv band("MILP_LP_BAND_RAY", "0");
  {
    const Model m = chain("prod92");
    const Run now = run(m, params(), "0");
    CHECK(now.r.status == Status::Optimal);
    CHECK(std::abs(now.r.objective + 30.0) <= 1e-4 * 30.0 && now.n.refused == 0);
    CHECK(now.r.has_solution && answer_holds(m, now.r.x));
  }
  const milp_test::ScopedEnv before("MILP_SUBST_ROUNDOFF", "0");
  struct Case {
    const char* name;
    double optimum;     // -inf: unbounded
    bool solved_again;  // something is proven about the refused point's integers
  };
  long long refuted = 0;
  for (const Case& c : {Case{"prod92", -30.0, false}, Case{"prod1413", -15.0, false}, Case{"chain4402", 0.0, true},
                        Case{"chain3379", -1955197.1902521306, true}, Case{"chain10330", 0.0, true},
                        Case{"ratio19978", -kInf, false}}) {
    const Model m = chain(c.name);
    const bool quiet = c.optimum == -kInf && fixed_lp_safe_enabled() && DualSimplex::refused_bound_mode() >= 2;
    const Run off = run(m, params(), "0");
    CHECK(off.r.status == Status::NumericalError);
    const double size = std::max(1.0, std::abs(c.optimum));
    for (const bool deterministic : {true, false}) {
      SolverParams q = params();
      q.deterministic = deterministic;
      const Run on = run(m, q, "1");
      CHECK(on.n.refused == (quiet ? 0 : 1) && on.n.taken + on.n.refuted <= on.n.resolves);
      CHECK(on.r.status == (on.n.taken == 1 ? Status::Optimal : Status::NumericalError));
      if (on.r.status == Status::Optimal) {
        CHECK(std::abs(on.r.objective - c.optimum) <= 1e-4 * size && on.r.bound <= c.optimum + 2e-6 * size);
        CHECK(answer_holds(m, on.r.x));
      }
      if (!deterministic) continue;  // by the clock the repair may end before its proof
      CHECK(on.n.unproven == (c.solved_again || quiet ? 0 : 1) && on.n.resolves == (c.solved_again ? 1 : 0));
      refuted += on.n.refuted;
    }
    // The optimum has the refused point's integers: what is proven about them is not above it.
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    const ExactRepair r = exact_repair(p, off.r.x, p.col_lb, p.col_ub);
    CHECK(!r.infeasible);
    CHECK(r.bound == -kInf || r.bound <= c.optimum + 2e-6 * size);
  }
  CHECK(refuted >= 1);
  // #19978 as the search overlooks its ray: the final check refuses the point, and nothing is proven about its integers.
  const RefusedBoundOff old;
  const Model m = chain("ratio19978");
  CHECK(run(m, params(), "0").r.status == Status::NumericalError);
  for (const bool deterministic : {true, false}) {
    SolverParams q = params();
    q.deterministic = deterministic;
    const Run on = run(m, q, "1");
    CHECK(on.r.status == Status::NumericalError);
    CHECK(on.n.refused == 1 && on.n.taken == 0);
    if (deterministic) CHECK(on.n.unproven == 1 && on.n.resolves == 0);
  }
}

// Par #63: no point has the refused point's integers, and the optimum (30) is 10 worse than the refused 20: the
// infeasibility is proven, and the second answer stands. That is with MILP_FIXED_SIDE_EXACT=0 and MILP_PARALLEL_EQ=0;
// either of the two (both shipped since T-0830) gives 30 at once.
TEST(answer_retry_integers_infeasible) {
  const Model m = chain("par63");
  solved_as_shipped(m, 30.0, 6e-5);
  milp_test::ScopedEnv old("MILP_FIXED_SIDE_EXACT", "0");
  old.set("MILP_PARALLEL_EQ", "0");
  const Run off = run(m, params(), "0");
  CHECK(off.r.status == Status::NumericalError);
  CHECK_NEAR(off.r.objective, 20.0, 1e-3);
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  CHECK(exact_repair(p, off.r.x, p.col_lb, p.col_ub).infeasible);
  const Run on = run(m, params(), "1");
  CHECK(on.r.status == Status::Optimal && on.n.taken == 1);
  CHECK_NEAR(on.r.objective, 30.0, 6e-5);
  CHECK(on.r.has_solution && answer_holds(m, on.r.x));
}

// Par #18907 (seed 7650013): no point has the refused point's integers (-32), so the second bound has nothing to agree
// with, and with the fixed X0 (a term of 4.2e11 beside integer terms of 1.5e-5) in its row the second solve was OPTIMAL
// -38. With X0 out of the row it finds the optimum, -43. As shipped (MILP_FIXED_SIDE_EXACT=2 since T-0830) the first
// solve has X0 out of the row already.
TEST(answer_retry_fixed_column_hides) {
  const Model m = chain("par18907");
  solved_as_shipped(m, -43.0, 1e-4);
  const milp_test::ScopedEnv old("MILP_FIXED_SIDE_EXACT", "0");
  const Run off = run(m, params(), "0");
  CHECK(off.r.status == Status::NumericalError);
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  CHECK(exact_repair(p, off.r.x, p.col_lb, p.col_ub).infeasible);
  for (const bool deterministic : {true, false}) {
    SolverParams q = params();
    q.deterministic = deterministic;
    const Run on = run(m, q, "1");
    CHECK(on.r.status == Status::Optimal && on.n.refused == 1 && on.n.taken == 1);
    CHECK_NEAR(on.r.objective, -43.0, 1e-4);
    CHECK(on.r.has_solution && answer_holds(m, on.r.x));
  }
}

// Dbl #2167 (seed 7650012): again no point has the refused point's integers, but here an integer column near 3.5e10 stays
// in a row. The second bound could not be checked: no second solve, and the answer stays NUMERIC. As shipped
// (MILP_FIXED_SIDE_EXACT=2 since T-0830) the first solve finds the optimum.
TEST(answer_retry_infeasible_large_rows) {
  const Model m = chain("dbl2167");
  solved_as_shipped(m, -69680528164.0, 1e-4);
  const milp_test::ScopedEnv old("MILP_FIXED_SIDE_EXACT", "0");
  const Run off = run(m, params(), "0");
  CHECK(off.r.status == Status::NumericalError);
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  CHECK(exact_repair(p, off.r.x, p.col_lb, p.col_ub).infeasible);
  CHECK(fixed_columns_out(m).largest >= 17179869184.0);
  const Run on = run(m, params(), "1");
  CHECK(on.r.status == Status::NumericalError);
  CHECK(on.n.refused == 1 && on.n.unproven == 1 && on.n.resolves == 0 && on.n.taken == 0);
}

// Fixed columns go out of the rows exactly, or the row stays as it is; the columns and the points stay.
TEST(answer_retry_fixed_columns_out) {
  const Model m = chain("par18907");
  const FixedColumnsOut r = fixed_columns_out(m);
  CHECK(r.model.num_cols() == m.num_cols() && r.model.num_rows() == m.num_rows());
  CHECK(r.model.row_lb[0] == 6.0 / 65536.0 && r.model.row_ub[0] == 6.0 / 65536.0);  // less X0 and X3
  CHECK(r.model.row_lb[1] == m.row_lb[1] && r.model.row_ub[1] == m.row_ub[1]);
  CHECK(r.out.size() == 2 && r.model.A.nnz() == m.A.nnz() - 2);
  CHECK_NEAR(r.largest, 18.0 + 8.0 + 6.0, 1e-12);  // R1 at the upper bounds
  // 0.3 less the fixed 2^53: no double within 1e-9 of that, so the row stays. 0.1 - 2 has one.
  const Model wide = read_lp_string(
      "Minimize\n obj: x\nSubject To\n c0: 9007199254740992 f + 0.1 x >= 0.3\n c1: 2 f + x + g >= 0.1\n"
      "Bounds\n f = 1\n x <= 8\n g = 0.5\nGeneral\n g\nEnd\n");
  const FixedColumnsOut w = fixed_columns_out(wide);
  const size_t f = static_cast<size_t>(col(wide, "f"));
  CHECK(w.out.size() == 1 && w.out[0].row == 1 && w.out[0].col == static_cast<Index>(f));  // g = 0.5 is no integer
  CHECK(w.model.row_lb[0] == 0.3 && w.model.row_lb[1] == 0.1 - 2.0);
  CHECK(w.largest >= 9007199254740992.0);
}

// An answer that passes the check is returned by the same path, and so is one with nothing left of the node limit.
TEST(answer_retry_unchanged_path) {
  const Model m = read_lp_string(
      "Maximize\n obj: 5 a + 4 b + 3 c + 7 d\nSubject To\n r1: 2 a + 3 b + c + 4 d <= 5\n r2: 4 a + b + 2 c + 3 d <= 11\n"
      " r3: 3 a + 4 b + 2 c + d <= 8\nBounds\n a <= 3\n b <= 3\n c <= 3\n d <= 3\nGeneral\n a b c d\nEnd\n");
  SolverParams p = params();
  p.presolve = false;
  const Run off = run(m, p, "0"), on = run(m, p, "1");
  CHECK(off.r.status == Status::Optimal && on.r.status == Status::Optimal);
  CHECK(on.r.x == off.r.x && on.r.stats.nodes == off.r.stats.nodes);
  CHECK(on.r.stats.lp_iterations == off.r.stats.lp_iterations && on.r.stats.work == off.r.stats.work);
  CHECK(on.n.refused == 0 && on.n.resolves == 0);
  // The gadget's first solve spends the node: its answer stays, refused.
  const GadgetRefused old;
  const Model g = read_lp_string(kGadget);
  const milp_test::ScopedEnv lmip("MILP_LMIP", "0");
  const long long nodes = run(g, p, "0").r.stats.nodes;
  REQUIRE(nodes > 0);
  p.node_limit = nodes;
  const Run spent = run(g, p, "1");
  CHECK(spent.n.resolves == 0 && spent.n.taken == 0);
  CHECK(spent.r.status != Status::Optimal);
}

// A solve that stops at a node limit past the root with the refused point: the repaired point is taken, the status
// stays, the bound is lowered to the repaired objective, and nothing is solved again.
TEST(answer_retry_at_limit_taken) {
  const GadgetRefused old;
  const Model g = read_lp_string(kGadget);
  const milp_test::ScopedEnv lmip("MILP_LMIP", "0");
  SolverParams p = params();
  p.presolve = false;
  const long long nodes = run(g, p, "0").r.stats.nodes;
  REQUIRE(nodes > 1);
  for (long long limit = nodes - 1; limit >= 1; --limit) {
    p.node_limit = limit;
    const Run on = run(g, p, "1");
    if (on.n.limit == 0) continue;
    CHECK(on.r.status == Status::NodeLimit);
    CHECK(on.n.refused == 1 && on.n.repaired == 1 && on.n.limit == 1 && on.n.resolves == 0 && on.n.taken == 0);
    CHECK(on.r.has_solution && !answer_refused(g, on.r.x));
    CHECK(on.r.bound >= on.r.objective - 1e-6);
    return;
  }
  CHECK(false);  // no node limit reached the branch
}
