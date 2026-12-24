#pragma once
// User starting solutions (MIP starts).
//
// A start has one value per model column; NaN means "not given". A complete
// start that is feasible is used as it is. Otherwise the given integer values
// are rounded, clamped to their bounds and fixed, and the remaining columns
// are completed by a short sub-MIP (an LP if every integer is fixed). If that
// fails the start is dropped. Continuous values of a partial start are not
// fixed (they rarely fit the completion). With MILP_START_REPLAN (off;
// solver/start_replan.hpp) a complete start gets one more attempt before it is
// dropped, with the decisions behind its violated rows free as well.

#include <string>
#include <vector>

#include "milp/core/timer.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

struct StartOutcome {
  std::vector<double> x;  // feasible point of p (empty: no usable start)
  std::string message;    // what happened, for the log
  std::string replan;     // MILP_START_REPLAN: what its attempt did and cost, for the log (empty: none made)
  bool replanned = false;  // x is from that attempt
};

// exact_rows (MILP_ANSWER_RETRY, T-0765): a complete start is feasible if it holds the rows within the tolerance
// exactly, whatever their plain sums say. replan: MILP_START_REPLAN's attempt may be made, within what the completion
// left of its limits and up to the thread's work count work_stop (SearchOptions::work_stop; -1: none).
StartOutcome prepare_start(const MipProblem& p, const std::vector<double>& start, const SolverParams& params,
                           const Timer& timer, bool exact_rows = false, bool replan = false,
                           long long work_stop = -1);

}  // namespace milp
