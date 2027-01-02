#pragma once
// The search's answer on the presolved problem, mapped back to the original columns.

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

// MILP_HOLDS_EXACT (T-0660; 0, the default: off; =1, =2 on; read per call, so tests can set it). The checks below of a
// point against a problem (polish_point, postsolve_result, round_postsolved, start_of; through polish_point also
// refused_check, MILP_INT_SLACK_ORIG's verdict on a point the presolved search is about to refuse, and
// refused_point_holds) compare p.max_violation, each row's activity summed in plain doubles, with 1e-6. On a row whose
// activity reaches 1e10 that sum can round a miss beyond 1e-6 to within it: the unscaled near_parallel 6550002 #4381,
// all integers, misses r5 (rhs -5.3e10) by 1.10e-6 exactly and by 0 in the plain sum (one ulp there is 7.6e-6);
// refused_check took it, postsolve_result and round_postsolved passed it on, and the answer 138.2561049 was 6.0
// below the optimum 144.2587983 of the rows and bounds relaxed by 1e-6 (WRONG by the band, project rule T-0544;
// default settings, since v0.16.0 at least). With the switch, a point the plain sum takes is also measured
// error-free (MipProblem::max_violation_exact with no ulp allowance, the band's 1e-6 alone) and refused there as the
// plain check refuses it: refused_check answers that it does not hold (the search refuses it), postsolve_result
// repairs it or has p re-solved without presolve, round_postsolved keeps the unrounded point, start_of gives no
// start. MILP_ACCEPT_EXACT (T-0547) refuses no point here: it measures the search's rounding-allowance judgements,
// behind its plain gate, and in postsolve_result (T-0663) only keeps a point whose plain sums miss by more than 1e-6
// and whose exact miss does not; a refusal of this switch stands with both set. holds_exact_counts: the refusals, per
// check (process-wide; solve() prints the solve's with the switch on).
// =2 (T-0673): the same refusals, and the point they refuse is not lost: the first of postsolve's points that only the
// exact miss refuses (the answer with the switch off) goes to the caller in MipResult::fallback, and the re-solve
// without presolve runs beside it (solver.cpp, resolve_beside_refused: bounded by the presolved solve's effort; with no
// answer of its own the refused point is returned, NUMERIC). With =1 that re-solve has all that is left of the limits
// and may end with no point where the switch off has the right one (near_parallel 5560003 #4189 perturbed, T-0670).
int holds_exact_level();  // 0, 1 or 2
bool holds_exact();       // level > 0
struct HoldsExactCounts {
  long long polish = 0, postsolved = 0, rounded = 0, start = 0;
};
HoldsExactCounts holds_exact_counts();

// MILP_ORIG_LP_WORK (T-1372; 1, the default since T-1422: on, 0: off; read per call, so tests can set it): the LPs below
// that check or repair a point on the problem before presolve (polish_point) obey the solve's work limit
// (SolverParams::work_limit, deterministic mode). The search makes them with its own stops lifted, and the solver after
// the search has none, so that they ran to their end: neos-5018451-chiese (170,175 rows, 265,713 columns) at a limit of
// 2e11 spent 8.1e11, most of it in the check of one point, which was then refused. With the switch the solve's thread
// carries the count at which its limit falls (work::LimitScope), and polish_point and the rounds of MILP_REPAIR_ROWS stop
// there. A stopped check gives no verdict:
// - in the search the point is not taken, is not counted as refused and is asked for again if it comes again; a search
//   that it leaves unproven ends at the limit (ITERATION_LIMIT), not NUMERIC;
// - after the search the point that the check held is the answer. Where there is none, or where the search says OPTIMAL,
//   the LPs get orig_lp_grace past the limit first, as they get a few seconds past the time limit (MILP_REPAIR_GRACE); an
//   OPTIMAL whose check is stopped all the same ends as the limit.
// An LP is stopped only once the solve's count has reached the limit: a solve that ends before it does the same with the
// switch on. Each task of a deterministic round is given all that was left when the round began, not its share, for that
// reason; long checks in several tasks of one round can together pass the limit by a multiple of that.
bool orig_lp_work();
// The work units past the limit: 1% of it, 1e9 to 1e10 (MILP_ORIG_LP_GRACE, a test knob: that many).
long long orig_lp_grace(const SolverParams& params);
long long orig_lp_stopped();  // LPs begun and stopped at the limit (process-wide; for tests)

// Re-optimizes the continuous columns of x by an LP with the integer columns fixed at their rounded
// values (unperturbed, primal feasibility tolerance primal_tol). Returns false, leaving x as it is, if
// that LP fails or its point violates p by more than 1e-6. MILP_HOLDS_EXACT=2: a point refused by the exact miss
// alone is given in *refused (if not null). stop (optional) ends the LP once set (false then). So does the thread's work
// limit (MILP_ORIG_LP_WORK); work::limit_reached() then tells a "no" from no verdict. kept (optional): where the result
// is true and there was an LP (p has a continuous column), that LP as it was solved, x its point, for a caller that goes
// on with it (MILP_REPAIR_ROWS); not touched otherwise.
bool polish_point(const MipProblem& p, const Timer& timer, double time_limit, std::vector<double>& x,
                  double primal_tol = 1e-6, std::vector<double>* refused = nullptr,
                  const std::atomic<bool>* stop = nullptr, std::unique_ptr<DualSimplex>* kept = nullptr);

// MILP_HOLDS_EXACT=2: the best point of p that refused_check refused in a search by its exact miss alone. With the
// switch off the search takes it; refused, it can leave the search with a worse incumbent, which postsolve refuses in
// turn (scaled near_parallel 6600001 #2568: -7.267, the kept point -8.820).
struct KeptPoint {
  std::mutex mu;
  std::vector<double> x;  // in p's columns; empty: none
  double objective = kInf;
  // incumbent_check: the least objective of a point of p found for a point that the check refused, so that the search
  // does not have it (kInf: none). An answer worse than an accepted point is the final polish's, which gives up
  // objective for exact rows; an answer worse than this one is not the best that p has.
  double refused_objective = kInf;
};

// Postsolves mr (the search's answer on pre.reduced(): x in its columns, objective and bound with its
// offset) into p's columns and sets mr->objective to the objective of the point in p.
//
// A point that violates p by more than 1e-6 is repaired by polish_point. A point whose objective came
// out worse than the search's gets its continuous columns re-optimized at a tight tolerance: postsolve
// keeps the objective up to round-off except where it clamps a substituted column into its bounds
// (see the implementation).
//
// Returns false (and clears the solution) if the point cannot be repaired: p should then be solved
// without presolve. When polish_point gave a point of p that is only worse than the search's objective (an
// optimal answer), that point is left in mr->resolve_start for the re-solve to start from; with MILP_HOLDS_EXACT=2 a
// point that only its exact miss refuses in mr->fallback, or the one in *kept where that is better.
// MILP_INC_ORIG: a point that violates p and that no LP over the reduced problem's columns repairs gives way to *held
// (incumbent_check's best point of p), at the search's objective or, where the search is not OPTIMAL, at any.
bool postsolve_result(const MipProblem& p, const Presolver& pre, const SolverParams& params, const Timer& timer,
                      const Logger& log, MipResult* mr, const KeptPoint* kept = nullptr,
                      const KeptPoint* held = nullptr);

// MILP_DUALS_BASIS (T-1387): `reduced`, a basis of the LP pre.reduced() (n + m statuses, as DualSimplex has them), as one
// of p, the problem that pre presolved. A kept row or column has its status; a removed row its logical basic; the column
// that a row's equation gave has the place of that row's logical, kept or removed; any other removed column is nonbasic.
// Which are basic is what counts: a nonbasic one's status does not say at which bound it is. These are as many basics
// as rows, and near an optimal basis, not always one: a column can be nonbasic at a bound that presolve tightened,
// and between p's own bounds then; the reduced cost of a fixed one can point the other way; and rows that presolve added to
// each other can make it singular where an equation's logical is basic. crossover's start basis takes the first and the
// last, and the simplex the second. Empty where presolve kept no map of its rows (clique merging, merged items) or the
// sizes do not match.
Basis postsolve_basis(const MipProblem& p, const Presolver& pre, const Basis& reduced);

// MILP_INT_SLACK=1 (T-0141): true if the search on pre.reduced() refused points (mr.refused_x, the best: it held
// the reduced rows only through its integers' offsets) and either found no solution (infeasible, numerical trouble
// or the node limit), or the refused point, postsolved, its integers rounded and its continuous columns re-solved
// (polish_point), holds p within 1e-6 and is better than the search's answer (optimal or numerical trouble).
// A presolved row can be stricter than the rows it came from (the allowance presolve carried into it is not
// handed on, T-0135), so the reduced problem may have lost points of p: p should then be solved without presolve.
// MILP_HOLDS_EXACT=2, no solution: the refused point, polished, goes to *fallback (if not null) when only its exact
// miss is beyond 1e-6 (with the switch off refused_check takes it, and it is the answer), and the result is then true
// after any limit too (the caller's re-solve has nothing left and returns the fallback). The point in *kept is the
// fallback where it is better or there is no other.
bool refused_point_holds(const MipProblem& p, const Presolver& pre, const SolverParams& params, const Timer& timer,
                         const Logger& log, const MipResult& mr, std::vector<double>* fallback = nullptr,
                         const KeptPoint* kept = nullptr);

// MILP_INT_SLACK_ORIG (T-0161; the default since T-0253, =0 off): whether the switch is on (read per call, so
// tests can set it).
bool int_slack_orig();

// MILP_INT_SLACK_ORIG=1 (T-0161): SearchOptions::refused_check for the search of pre.reduced(), p the problem pre
// presolved. outer empty: a point of pre.reduced() is postsolved, its integers rounded, its continuous columns
// re-solved (polish_point, at 1e-9 and then 1e-6, as refused_point_holds); the answer is p's objective of the result
// if it holds p within 1e-6, else kInf. outer set (p is itself a presolved problem: a restart, the symmetry-breaking
// rows): the point postsolved into p's columns and handed to outer, which checks the problem before the first
// presolve. Answers are kept per rounded integer assignment of p (the re-solve depends on nothing else), shared by
// the threads of the search. p, pre, timer and kept must outlive the search.
// MILP_HOLDS_EXACT=2, outer empty, kept not null: of the re-solved points that only the exact miss refuses, the one of
// least objective (ties: the lexicographically smaller) is left in *kept.
std::function<double(const std::vector<double>&)> refused_check(const MipProblem& p, const Presolver& pre,
                                                                const Timer& timer, double time_limit,
                                                                std::function<double(const std::vector<double>&)> outer,
                                                                KeptPoint* kept = nullptr);

// MILP_INC_ORIG (T-1021; on by default since T-1092, 0: off; read per call, so tests can set it): the search of a
// presolved problem takes a new incumbent only if the problem before presolve holds it. A row of the reduced problem met
// within 1e-6 can stand for a row of p missed by far more (sparsify's r + lambda e, |lambda| up to 1000, and its division
// by 2^k >= 1 + |lambda|), and a point that uses the tolerance of hundreds of rows at once buys objective with it.
// milo-v12-6-r2-40-1 (120 s, 4 threads): an LNS point at 326376.95 with 859 rows 9e-7 off each (the repair with the rows
// relaxed, MILP_INT_SLACK) replaced the true 326481.14 and pruned the tree; postsolved it missed R1852 by 1.15e-4 (128
// times 9e-7), no LP over the continuous columns repaired it, postsolve_result refused it, and the re-solve without
// presolve had no time left: TIME_LIMIT without a solution. With the switch such a point is refused when it is offered
// (SearchOptions::incumbent_check), a node whose LP point it is is branched instead of closed (a leaf with every integer
// fixed is given up at its bound), and the best point of p that the checks saw is kept: it is the answer where a stopped
// search has none, or a worse one, or one that postsolve_result cannot bring back. A search that gave up such a leaf can
// end NUMERIC; with limits left the model is then solved again without presolve, from its point (resolve_numeric), as
// after a postsolved point that misses the model. The same re-solve follows
// - a search that its refusals end, since the reduced problem can have its optimum only as points that p does not hold
//   (Search::refusals_close): the bound meets the best refused point after 100 refusals, or, with no solution at hand,
//   after a quarter more effort (LP iterations and nodes); or no solution comes in ten times the effort;
// - an INF_OR_UNBD without a solution whose search refused points, and an OPTIMAL that a point of p found for a refused
//   one beats by more than it claims (solve_presolved, held_beats_optimal).
bool inc_orig();

// MILP_INC_ORIG_TAKE (T-1097; on by default since T-1092, 0: off; needs MILP_INC_ORIG; read when a check is made, so
// tests can set it): where incumbent_check's repair LP over the reduced problem (the point's integers fixed) finds a
// point of p better than the one asked for, the search takes that point as its incumbent. With 0 the LP answers yes or
// no and its point is only kept for the end (KeptPoint), and the search goes on asking for points that it could have
// beaten: supportcase12 (deterministic, 2 threads, Work limit 2e11) had 129 repairs, one of them -7234.9 for a point at
// -1522.0, at 83.8e9 Work; T-1094's trial of the rule 4.4e9. Six runs of it and irish-electricity there: nodes at the
// limit 0.535 of those with MILP_INC_ORIG=0, with the rule 0.959. Under an integer fold whose points are split for the
// check nothing is offered (the better point is in the unfolded columns); with MILP_INC_ORIG_FOLD_LAZY=1 the fold's
// search has a check of its own against the folded problem, and takes that check's points as any other search does.
bool inc_orig_take();

// MILP_INC_ORIG_FOLD_LAZY (T-1096; on by default since T-1092, 0: off; read per call; needs MILP_INC_ORIG): the search
// of an integer fold (MILP_FOLD_INT, solve_int_folded) checks its incumbents against the folded problem only. With 0
// each one is first split back into the unfolded columns, an LP over the whole unfolded problem: 0.8e9 work a point on
// neos-4722843-widden and 6.0e9 on neos-631710, where every point passed and the solves took 1.4 to 1.8 and 3.2 times the
// work of MILP_INC_ORIG=0 (T-1094). With it the answer alone is split for the check, once, and postsolve_result makes it,
// as with MILP_INC_ORIG=0: a point that the fold holds and whose split misses the problem before presolve is found out at
// the end, not when it is offered. The splits for on_incumbent and refused_check stay.
bool inc_orig_fold_lazy();

// MILP_REPAIR_ROWS=k (T-1370; 3, the value measured, by default since T-1422; 0: off; at most 20; read when a check is
// made, so tests can set it; needs MILP_INC_ORIG): where the point of incumbent_check's LP over the reduced problem misses
// a few rows of p, that LP is solved on with those rows, up to k times, before the LPs over p. What presolve's steps
// carried into a long row's side and coefficients can be more than 1e-6 there, however tight the LP's tolerance:
// neos-5018451-chiese (with MILP_FREE_COLS=3) has a row of 264,247 columns with terms up to 9.5e7, and every such point
// missed it by about 6.5e-6. The LP over p, 170,175 rows from the slack basis, then took minutes for each of them and the
// run ended at its limit with one point, 25 % off; with the switch it is solved. A round:
// - Each row of p at the postsolved point, summed without rounding error; missed is a row off by more than 2e-7. None, or
//   more than 8: the repair ends, and the LPs over p follow as without it.
// - Each missed row over the reduced columns (Presolver::fold_row; none with merged items), its sides moved by what the
//   two rows' sums differ by at the point, 5e-7 inside except for an equation. It joins the LP, or its sides move there
//   if an earlier round added it, and the LP goes on from its basis at 1e-9, the integers fixed. (An equation of p that
//   the reduced problem still holds, at another side, leaves that LP without a point: the LPs over p follow.)
// - The new point counts if, postsolved, p's rows hold within 1e-6 by the sums without rounding error and the check's own
//   test takes it. The first is there for free columns: the LP's vertex can lie far out, where terms of 1e14 hide a
//   miss of 0.016 from the plain sums.
// Only such a point comes of it: a wrong fold_row costs a small LP. No round starts past the time limit or interrupted, nor
// at the work limit with MILP_ORIG_LP_WORK, which stops the LPs too.
// Not where p has quadratic rows or products: the sums are of the linear rows.
int repair_rows();
// The repairs of the process so far (concurrent solves included; solve() prints its own share with the switch on). An
// answer that the check had kept counts again, as its Work does: the counts of a deterministic run are the same in
// every run. All zero over a solve: the switch changed nothing in it.
struct RepairRowsCounts {
  long long tried = 0, held = 0;  // points for which at least one such LP was solved, and those of them it gave a point of p
  long long left = 0;             // points it began with and left without an LP
  long long lps = 0, work = 0;    // of all of them
};
RepairRowsCounts repair_rows_counts();

// MILP_INC_ORIG=1: SearchOptions::incumbent_check for the search of pre.reduced(), p the problem pre presolved. outer
// empty: true if the point postsolved holds p by postsolve_result's own test (at whatever objective it has there: the
// answer it would be), or by the rows' sums without rounding error where that test's plain double sums miss (T-1087:
// terms of 1e13 put them 1e-4 off; postsolve_result, which goes by the plain sums, then answers the point kept in
// *held), or if a repair of postsolve_result's does at no more than the point's objective (1e-6 relative):
// the exact coefficients of the substituted columns, the continuous columns re-solved in pre.reduced() (and again with
// the rows of p that this point misses: MILP_REPAIR_ROWS), and, where that gives no point of p, re-solved in p. The LPs
// depend on the integers only and are kept per assignment, with their work, which counts at every call (the same count
// whichever thread asks first); a point that holds p as it is costs a postsolve and a pass over p's matrix. LPs that the
// time limit, an interrupt or the thread's work limit (MILP_ORIG_LP_WORK) may have cut short give no verdict: false, and
// not kept. The caller lifts the search's own stops. outer set (a restart): as refused_check. The best point of p seen
// (outer empty) is left in *held. p, pre, params, timer and held must outlive the search.
// MILP_INC_ORIG_TAKE=1: *better is the point of the LP over pre.reduced() where its postsolved point holds p at an
// objective below the one asked for by more than 1e-6 relative; a kept answer gives it too. Not with outer set, whose
// better points are in the columns before the outer presolve.
SearchOptions::IncumbentCheck incumbent_check(const MipProblem& p, const Presolver& pre, const SolverParams& params,
                                              const Timer& timer, SearchOptions::IncumbentCheck outer, KeptPoint* held);

// MILP_INC_ORIG=1, after postsolve_result took mr: a search stopped short of OPTIMAL and INFEASIBLE with no solution, or
// one worse than a point of p it was refused (KeptPoint::refused_objective), answers *held (in p's columns; mr->bound
// follows).
void answer_held(const MipProblem& p, const Logger& log, const KeptPoint& held, MipResult* mr);

// MILP_INC_ORIG=1, there too: whether such a point of p is better than mr, an OPTIMAL in p's columns, by more than
// OPTIMAL claims (the margins of refused_point_holds): the answer is not the optimum, and p is to be solved again.
bool held_beats_optimal(const MipProblem& p, const SolverParams& params, const KeptPoint& held, const MipResult& mr);

// MILP_INT_SLACK_ORIG=1 (T-0161), after postsolve_result on the problem before the first presolve: a point taken by
// refused_check holds p only through its integers' offsets, unrounded, though its rounded integers hold p (the
// check's verdict). mr->x with integers not exactly integral: replaced by its rounded point if that holds p within
// 1e-6, else by that point with its continuous columns re-solved (polish_point), when the result is no worse than
// mr->objective by more than 1e-6 (relative); mr->objective and mr->bound follow. Otherwise left as it is.
// MILP_OBJ_MARGIN=1 (T-0333; the default since T-0337): for an OPTIMAL answer, the 1e-6 relative to p's objective
// with its constant is also capped by what OPTIMAL claims (params' gaps, mr->claimed) less the gap the search used
// (mr->objective - mr->bound), here as in postsolve_result (refused_point_holds: by the claim; see the
// implementation).
void round_postsolved(const MipProblem& p, const SolverParams& params, const Timer& timer, const Logger& log,
                      MipResult* mr);

// The search's point on pre.reduced() (reduced_x) in p's columns, for the re-solve without presolve to start from
// when the search's answer is discarded (MipResult::resolve_start, T-0162): postsolved with its integers rounded, and
// repaired by polish_point when that misses p by more than 1e-6. Empty if it cannot be made to hold p.
std::vector<double> postsolved_start(const MipProblem& p, const Presolver& pre, const Timer& timer, double time_limit,
                                     const std::vector<double>& reduced_x);

// The same for a point x already in p's columns (postsolved_start after its postsolve): its integers rounded, repaired
// by polish_point when that misses p by more than 1e-6. Empty if it cannot be made to hold p (or has other columns).
std::vector<double> start_of(const MipProblem& p, const Timer& timer, double time_limit, std::vector<double> x);

}  // namespace milp
