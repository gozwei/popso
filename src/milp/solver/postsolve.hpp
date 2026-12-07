#pragma once
// The search's answer on the presolved problem, mapped back to the original columns.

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

// The search's point on pre.reduced() (reduced_x) in p's columns, for the re-solve without presolve to start from
// when the search's answer is discarded (MipResult::resolve_start, T-0162): postsolved with its integers rounded, and
// repaired by polish_point when that misses p by more than 1e-6. Empty if it cannot be made to hold p.
std::vector<double> postsolved_start(const MipProblem& p, const Presolver& pre, const Timer& timer, double time_limit,
                                     const std::vector<double>& reduced_x);

}  // namespace milp
