#pragma once
// MILP_ANSWER_EXACT (T-0665; 3, the default since T-0670; 0: off; read per call): the point a solve returns, measured
// error-free against the model as read, after everything that can still change it (postsolve, polish, the re-solve
// without presolve, the logical columns' snap, a callback's stop point).
//
// T-0664 (private/analysis/t0664-unjudgeable-rows.md): every known wrong answer of 12-17 sits on a row with a term
// of 2^34 or more at its point, where half an ulp of the term is above 1e-6, so that even a correctly rounded double
// sum can pass a row the point misses by more than 1e-6 (or refuse one it meets). Ten of the eleven return a point
// whose exact miss is above 1e-6 while the plain sum passes. The check says so; it cures nothing.
//   1: a warning when a row's or a column bound's exact miss is above 1e-6 (the worst row, its exact miss, its
//      double sum's miss and its largest term at the point, and how many rows miss), and one line when rows have a
//      term of 2^34 or more at the point but none misses. Status and answer unchanged.
//   2: the same lines, and a status of OPTIMAL, a limit (time, node, memory, iteration) or INTERRUPTED (since T-1280)
//      with that point becomes NUMERIC, the answer and the point still returned.
//   3 (T-0668): as 2, but only when a row the point misses has a term of 2^34 or more at it (or a bound it misses, its
//      column's value that large); otherwise the status stays, as with 1. The warnings say how many of the missed rows
//      and bounds have such a term. A miss without one is a point at the tolerance's edge in all that was seen (T-0665:
//      273 right answers of its fuzz pairs and the residue, misses of 1.00e-6 to 1e-5, none of the wrong ones).
//   4 (T-0682): as 3, and also when a row without such a term is missed by more than 1e-6 plus 4 ulp of its largest term
//      at the point (a bound: 4 ulp of its column's value). That is the residue's rule for a point that misses only by
//      rounding at the row's size (project rules); a miss beyond it is none. Terms below 2^34 can hide one too: in a row
//      of many products whose roundings add up (tests/data/regression/t0682_rounded_products.mps: 12 products of 1.07e10,
//      each rounded by 8.9e-7, a miss of 1.07e-5 that the double sum reads as 0; OPTIMAL 0 for 1 with 3). The warnings
//      and the count line give this class apart from 3's, and the warning names its worst row.
// With any of them a count line per solve (always printed, zeros included: a log without it is a solve that did not
// reach its end). The search does not read it: the solve's path, Work and Nodes are those of 0.
//
// MILP_ANSWER_EXACT_ROUND (T-0671; 1, the default since T-0675; 0: off; read per call; nothing with
// MILP_ANSWER_EXACT=0): the point is measured a second time with its integer columns rounded to the nearest integer,
// rows and bounds alike, and the status follows the worse of the two measurements. An integer column may come back off
// its integer within the integrality tolerance, and then a row of integer columns can hold only through that distance
// (T-0669: near_parallel 6600002 #6744). The returned point stays as it is. The rounded point's misses have a warning of
// their own, and the count line gives its counts, the integer columns more than 1e-9 off an integer and the largest
// distance.

#include <optional>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/types.hpp"

namespace milp {

enum class Status;
struct MipProblem;
struct SolveResult;
struct SolverParams;

// The switch's value (0 to 4; unset or empty: 3; other values as 4 when larger, 0 when smaller).
int answer_exact_mode();
// MILP_ANSWER_EXACT_ROUND: unset, empty or a number above 0.
bool answer_exact_round();

// The exact measure of x against model's linear rows and column bounds (semi-continuous columns: 0 or within the
// bounds). Integrality is not measured: an integer column may come back off an integer within the integrality
// tolerance, and such a point can pass although the rounded one (round_integers) misses a row (T-0665: scaled
// near_parallel 6600002 #6744 without presolve, a wrong answer). Indicator constraints and SOS sets are not checked.
struct AnswerCheck {
  Index rows_large = 0;      // rows with a term |a_ij x_j| of 2^34 or more at x
  Index rows_missed = 0;     // rows whose exact miss is above 1e-6
  Index bounds_missed = 0;   // columns whose bound miss is above 1e-6
  Index rows_missed_large = 0;    // of rows_missed, those with a term of 2^34 or more at x (or no finite activity)
  Index bounds_missed_large = 0;  // of bounds_missed, those with |x_j| of 2^34 or more (or NaN)
  double worst_row_miss = 0.0;  // the largest exact row miss (0: none positive)
  Index worst_row = -1;         // its row (-1: no row misses)
  double worst_row_plain = 0.0;  // that row's miss by the plain double sum (Model::row_activity), negative if met
  double worst_row_term = 0.0;   // that row's largest term at x
  double worst_bound_miss = 0.0;  // the largest bound miss
  Index worst_col = -1;           // its column (-1: none misses)
  // Value 4's class, apart from the large ones: of rows_missed (bounds_missed) without a term (a value) of 2^34, those
  // whose miss is above 1e-6 plus 4 ulp of the row's largest term at x (of the column's value), and the worst of them.
  Index rows_missed_beyond = 0;
  Index bounds_missed_beyond = 0;
  double beyond_row_miss = 0.0;
  Index beyond_row = -1;
  double beyond_bound_miss = 0.0;
  Index beyond_col = -1;
};
AnswerCheck check_answer_exact(const Model& model, const std::vector<double>& x);
// The same measure against the linear rows and column bounds of the search's form of a problem (MILP_ANSWER_RETRY).
// worst_row_plain is not set.
AnswerCheck check_answer_exact(const MipProblem& p, const std::vector<double>& x);

// Whether the check would not let a solve's OPTIMAL stand with the point x, under the two switches as they are set: the
// rule of answer_exact_report, both measurements. Always false with MILP_ANSWER_EXACT at 0 or 1.
bool answer_refused(const Model& model, const std::vector<double>& x);
bool answer_refused(const MipProblem& p, const std::vector<double>& x);

// Stricter, and whatever the switches say: x and x with its integer columns rounded both hold every row and bound within
// 1e-6, the size of the terms no matter (MILP_ANSWER_RETRY: what an answer needs to replace a refused one). Chain #268 of
// T-0754's record: an integer column 5e-7 off its integer, and rounded a miss of 1.7e-4 in a row of small terms, which
// MILP_ANSWER_EXACT=3 lets stand.
bool answer_holds(const Model& model, const std::vector<double>& x);

// x with its integer columns (semi-integer ones too) at the nearest integer.
struct RoundedPoint {
  std::vector<double> x;
  bool moved = false;         // a column changed
  Index ints_off = 0;         // integer columns more than 1e-9 off an integer in the point given
  double largest_off = 0.0;   // the largest such distance (below 1e-9 too)
};
RoundedPoint round_integers(const Model& model, const std::vector<double>& x);

// The check at the end of the top solve (solver.cpp): with the switch at 0 nothing at all. Otherwise the lines
// above, and with 2, 3 and 4 the status. Quadratic models (objective or rows) are measured with MILP_ANSWER_EXACT_QUAD
// only (the default since T-0836; quad_answer.hpp: a rule of its own, whatever the value of MILP_ANSWER_EXACT above 0);
// with it at 0 a line says that they are not.
void answer_exact_report(const Model& model, const SolverParams& params, SolveResult& r);

// The reports made so far in this process (switch set; quadratic models and solves without a point included), for
// the tests: one per top solve, none for the solves made inside it.
long long answer_exact_reports();

// For the tests (T-0670): the status that the last report on this thread replaced by NUMERIC, given once (nullopt: it
// left the status, or the status was taken already). The result alone does not tell the check's ending from the
// search's own NUMERIC. Nothing in the solver reads it.
std::optional<Status> answer_exact_take_replaced();

}  // namespace milp
