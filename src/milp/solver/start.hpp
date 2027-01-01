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

#include "milp/core/model.hpp"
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

// MILP_START_CHECK (T-1357; on by default since T-1389; start_check_enabled in search/branch_and_bound.hpp). The rule
// stands in the search: the objective of a start that it refuses bounds nothing, whoever made the start, unless a check of
// the whole problem stands behind it (SearchOptions::start_checked). prepare_start is that check for linear models. This
// one is the second lock, for the user's start of a model with a quadratic objective or quadratic rows: measured on the
// whole model before the routes divide (solver.cpp, solve_ordinary). Without the switch the outer approximation and the
// spatial search take such a start as it is: the search refuses it, keeps its objective as a cutoff all the same, and
// prunes the optimum. min x + y with x y = 4 and x, y in [1, 4] from the start (1, 1): INFEASIBLE, the optimum is 4
// (T-1333).
//
// The measure is the answer's own (quad_answer.hpp: every row, bound and integer within 1e-6, summed exactly, a row or
// bound also within 4 ulp of its largest term) and the logical constraints (Model::violation), so a point that popso
// returned as OPTIMAL holds here. What comes out:
//  - the start itself where it holds: the solve is then the one without the switch;
//  - the start with its integers rounded where only their fractions missed;
//  - else its integer values alone, the other columns NaN: a partial start, which no route takes an objective from and
//    which the MIQP tree and the linearized models complete, as prepare_start does for a linear model;
//  - else nothing: no integer column, or no other one, so that there is nothing to complete.
// A partial start stays as it is, and so does one with a wrong number of values (every route ignores that).
// Whether every value of a start of the right length is given (a finite number).
bool start_complete(const std::vector<double>& start);
struct QuadStart {
  enum class Verdict { AsGiven, Holds, Rounded, Integers, Dropped };
  Verdict verdict = Verdict::AsGiven;  // AsGiven: not measured (empty, partial or of a wrong length)
  std::vector<double> x;
  std::string message;  // for the log; empty for AsGiven
};
QuadStart check_quad_start(const Model& model, const std::vector<double>& start);

}  // namespace milp
