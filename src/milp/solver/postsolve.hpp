#pragma once
// The search's answer on the presolved problem, mapped back to the original columns.

#include <functional>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

// Re-optimizes the continuous columns of x by an LP with the integer columns fixed at their rounded
// values (unperturbed, primal feasibility tolerance primal_tol). Returns false, leaving x as it is, if
// that LP fails or its point violates p by more than 1e-6.
bool polish_point(const MipProblem& p, const Timer& timer, double time_limit, std::vector<double>& x,
                  double primal_tol = 1e-6);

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
// optimal answer), that point is left in mr->resolve_start for the re-solve to start from.
bool postsolve_result(const MipProblem& p, const Presolver& pre, const SolverParams& params, const Timer& timer,
                      const Logger& log, MipResult* mr);

// MILP_INT_SLACK=1 (T-0141): true if the search on pre.reduced() refused points (mr.refused_x, the best: it held
// the reduced rows only through its integers' offsets) and either found no solution (infeasible, numerical trouble
// or the node limit), or the refused point, postsolved, its integers rounded and its continuous columns re-solved
// (polish_point), holds p within 1e-6 and is better than the search's answer (optimal or numerical trouble).
// A presolved row can be stricter than the rows it came from (the allowance presolve carried into it is not
// handed on, T-0135), so the reduced problem may have lost points of p: p should then be solved without presolve.
bool refused_point_holds(const MipProblem& p, const Presolver& pre, const SolverParams& params, const Timer& timer,
                         const Logger& log, const MipResult& mr);

// MILP_INT_SLACK_ORIG (T-0161; the default since T-0253, =0 off): whether the switch is on (read per call, so
// tests can set it).
bool int_slack_orig();

// MILP_INT_SLACK_ORIG=1 (T-0161): SearchOptions::refused_check for the search of pre.reduced(), p the problem pre
// presolved. outer empty: a point of pre.reduced() is postsolved, its integers rounded, its continuous columns
// re-solved (polish_point, at 1e-9 and then 1e-6, as refused_point_holds); the answer is p's objective of the result
// if it holds p within 1e-6, else kInf. outer set (p is itself a presolved problem: a restart, the symmetry-breaking
// rows): the point postsolved into p's columns and handed to outer, which checks the problem before the first
// presolve. Answers are kept per rounded integer assignment of p (the re-solve depends on nothing else), shared by
// the threads of the search. p, pre and timer must outlive the search.
std::function<double(const std::vector<double>&)> refused_check(const MipProblem& p, const Presolver& pre,
                                                                const Timer& timer, double time_limit,
                                                                std::function<double(const std::vector<double>&)> outer);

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
