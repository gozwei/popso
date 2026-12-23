#pragma once
// MILP_ANSWER_REPAIR (T-0825; 1 by default since T-0938, with MILP_SINGLETON_OUT=1; read per call): a returned point that
// misses a row or a column bound by more than 1e-6 in exact arithmetic is moved onto it, where moving one continuous
// column to a neighbouring double does it.
//   0  never
//   1  only in a solve where MILP_SINGLETON_OUT moved a singleton row's bound or MILP_SUBST_ROUNDOFF dropped a
//      coefficient or stored one, or a side, otherwise (T-0867), and where presolve forced no row only by its slack in
//      doubles (PresolveSummary::singleton_out, subst_roundoff, forcing_short; with MILP_FORCING_EXACT on, the default
//      since T-0830, there is none)
//   2  in every solve (a measuring aid)
// A miss is also what stops some answers of solves that had already lost the optimum, or whose bound is wrong: NUMERIC
// instead of a wrong OPTIMAL. Value 2 mends their point as well and lets them through: 18 new wrong answers beside 6878
// NUMERIC -> right on the adversary's chain family (160,000 models, MILP_SINGLETON_OUT=1). In all 18 presolve had forced
// such a row (T-0706's fault), in 4 the singleton switch had moved a bound as well; of the 3035 that the first condition
// mends alone, the second gives up 7.
//
// Where a column's ulp times its coefficient is over 1e-6, a row can hold within 1e-6 at one double and fail at the next
// (44.5 x <= 7582801029.5: met by 1.0e-7 at the double below the quotient, missed by 1.2e-6 at the one above; T-0823).
// Which of the two the solve returns is chance, and MILP_SINGLETON_OUT=1 takes the outer one on purpose: right for the
// search, and the answer then ends NUMERIC by MILP_ANSWER_EXACT, or OPTIMAL with its warning.
//
// The caller's own solve only, before the objective is summed for the report (so the incumbent callback, the trace,
// MILP_ANSWER_EXACT's check and the gap's all see the point that is returned), and only when check_answer_exact finds a
// miss: without one nothing is changed. For each continuous column of a missed row (and each with a missed bound), the
// largest value first, its two neighbouring doubles are tried; the other continuous columns of the rows that miss then
// go, one at a time, to the nearest value that their rows and bounds allow, in a few rounds. Integer columns stay. The
// first point that passes is taken:
//   - no row and no bound is missed by more than 1e-6, as returned and with the integer columns rounded (the two
//     measurements of MILP_ANSWER_EXACT_ROUND), and
//   - its objective, summed exactly, is worse than the old point's by at most one ulp of the largest objective term,
//     or the requested gap holds between it and the bound.
// Otherwise the old point is returned as it was, and the check decides its status as without the switch. The repair
// itself never changes the status or the bound; duals and a basis stay those of the point before it.
//
// Left alone: quadratic models (the check does not measure them), models with SOS sets, indicators or semi-continuous
// columns (a moved column could break those), and models with several objectives. The work is limited (kRepairRows,
// kRepairCols and a number of nonzeros read, in the .cpp), not timed: a repair is the same in every run.

#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/types.hpp"

namespace milp {

struct SolveResult;
struct SolverParams;

// The switch's value: 0 (empty, not a number or below 1), 1 (unset too) or 2 (larger values too).
int answer_repair_mode();

struct AnswerRepair {
  bool missed = false;      // the point misses a row or a bound by more than 1e-6
  bool taken = false;       // r has the new point
  bool out_of_work = false;  // ended by the limit on rows, columns or work
  int trials = 0;           // points tried
  Index col = -1;           // taken: the column moved to its neighbour, from its old value to its new one
  double from = 0.0, to = 0.0;
  Index others = 0;         // taken: the other columns changed
  double worse = 0.0;       // taken: the new objective less the old one, above 0 when worse
  long long work = 0;       // nonzeros read
};

// Tries the repair on r (a solution of a model with linear rows, one linear objective and no logical constraint; any
// other: nothing). Taken: r.x and r.objective are the new point's.
AnswerRepair repair_answer(const Model& model, const SolverParams& params, SolveResult& r);

// With the switch: the repair, and its line in the log (at verbosity 2 when no row or bound is missed, or when value 1
// has nothing to do with this solve: then the point is not even measured). Without it: nothing at all.
void answer_repair_step(const Model& model, const SolverParams& params, SolveResult& r);

// The repairs of this process so far, for the tests: points that missed, those with a point tried, those taken.
struct AnswerRepairCounts {
  long long missed = 0, tried = 0, taken = 0;
};
AnswerRepairCounts answer_repair_counts();

}  // namespace milp
