#pragma once
// The point and the proven bound of one assignment of the integer columns, on exactly summed rows (MILP_ANSWER_RETRY,
// T-0765).
//
// A row with a term of 2^34 or more can hold in double arithmetic at a point that misses it by more than 1e-6, because
// half an ulp of the term is above that. The final check (MILP_ANSWER_EXACT) refuses such a point. Two things go wrong
// with it:
//  - its continuous columns were computed by plain sums: 21 x1 + 232 x3 - 6 x5 = 5e10 solved for x3, whose nearest double
//    leaves 4e-6 of the row, though x1 could take that up;
//  - the LP is wrong by as much: y + M x <= M at x = 1, M = 2^50, takes y = 0.1 (half an ulp of M is 0.125), and with
//    it the LP's objective is below every real point's.
// Here the integers are fixed and the LP runs over the corrections d of the continuous columns, its rows' sides the
// exact distances to the row's sides (Dot2). They are small where the terms are large, so the LP sees the row as it is.
// The corrected point is measured again and corrected up to three times (iterative refinement). Where the rounding of
// the columns themselves stands in the way (a wide column: half an ulp of its value times its largest coefficient is no
// small part of 1e-6), a small MIP chooses their values among neighbouring doubles, in whole ulps, and the other
// columns take up the rest.

#include <atomic>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct ExactRepairLimits {
  double time_limit = kInf;  // seconds (a safety cap: the LPs' iterations and the MIP's nodes bound it)
  std::atomic<bool>* stop = nullptr;
};

struct ExactRepair {
  bool holds = false;      // x holds every row and bound of p within 1e-6 in exact arithmetic, its integers integral
  std::vector<double> x;   // (empty unless holds)
  double objective = kInf;  // of x, with the offset
  // No point with these integers and its continuous columns within [lb, ub] has an objective (with the offset) below
  // this, as far as an LP's safe bound proves it; -inf: nothing proven. The safe bound is the strict one (no dual
  // infeasibility let pass on a column without a bound): with the LP's tolerance it was too high on 4 of the 59 models
  // of the adversary's where it has to refute a wrong answer (retry_refused_answer; the prod and ratio families).
  double bound = -kInf;
  bool infeasible = false;  // no such point holds the rows within 1e-6 either
};

// x: its integer columns, rounded, are the assignment; its continuous columns the start. Linear models (no quadratic
// rows, products or implications; nothing is done otherwise). The same result for the same arguments, whatever the
// clock says, unless a limit stops it.
ExactRepair exact_repair(const MipProblem& p, const std::vector<double>& x, const std::vector<double>& lb,
                         const std::vector<double>& ub, const ExactRepairLimits& limits = {});

// Whether x's integer columns are integral and it holds every row and bound of p within 1e-6 in exact arithmetic. The
// size of the rows' terms does not matter: stricter than the final check's answer_refused (solver/answer_check.hpp).
bool holds_exactly(const MipProblem& p, const std::vector<double>& x);

// A linear model whose fixed columns' terms are out of its rows: each row's sides less their exact sum, where a double is
// within 1e-9 of that; the other rows stay as they are. The columns stay too, without entries in those rows, so a point
// of one model is a point of the other. Without presolve a fixed column's large term is added in every row sum of the
// search and hides the others: 5.4e11 x0 + 1.5e-5 (3 x1 + x2 + 3 x4) + .. = 4.2e11 with x0 fixed at 0.78125 was proven
// infeasible at the optimum's integers (par #18907 of tests/test_answer_retry.cpp).
struct FixedColumnsOut {
  Model model;
  double largest = 0.0;  // of the entries left: the largest row sum of |a_ij x_j| that the column bounds allow
  struct Entry {
    Index row, col;
    double value;
  };
  std::vector<Entry> out;  // the entries taken out
};
FixedColumnsOut fixed_columns_out(const Model& model);

// MILP_ANSWER_RETRY (0, off; read per solve): what a solve does about an answer whose point the final check refuses
// (solver.cpp, retry_refused_answer). 1: the point is repaired as above, and one bounded solve without presolve, started
// from it, with the fixed columns out of the rows, whose search takes a point only if it holds_exactly
// (SearchOptions::answer_exact), decides whether the model is solved: OPTIMAL if the bound it proves is not above
// ExactRepair::bound of the refused point's integers. Where no point has those integers there is no such bound to agree
// with: then only a model whose rows' terms all sum to less than 2^34 is solved again, so that doubles resolve 1e-6 of
// its rows.
bool answer_retry();

// What the switch did so far in this process (every solve), for the log and the tests.
struct AnswerRetryCounts {
  long long refused = 0;    // answers whose point the final check refuses
  long long repaired = 0;   // of them, with a repaired point that passes
  long long resolves = 0;   // solves without presolve started
  long long taken = 0;      // their OPTIMAL taken as the answer
  long long unproven = 0;   // answers not solved again: nothing is proven about the refused point's integers, or only
                            // that no point has them, and a row with terms of 2^34 or more in all is left
  long long refuted = 0;    // OPTIMAL not taken: its bound is above what the refused point's integers may allow
  long long limit = 0;      // answers at a limit: the repaired point taken, the status kept
  // In those solves' searches:
  long long points = 0;           // points that do not hold exactly
  long long points_repaired = 0;  // of them, repaired
  long long leaves = 0;           // nodes with every integer fixed closed by exact_repair's bound or infeasibility
};
AnswerRetryCounts answer_retry_counts();
void count_answer_retry(const AnswerRetryCounts& d);  // adds d

}  // namespace milp
