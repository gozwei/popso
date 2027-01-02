#pragma once
// MILP_NEAR_ROWS (T-1417; 0, off): rows that hold the same entries in all columns but one bound that column.
//
// Models with big constants have such rows: a maximum or a switched cost. In neos-5157194-moruya
//     f(x) >= 61968465.748   and   f(x) + 128837387.1 z <= 190805852.82
// hold the same f. Together they say 128837387.1 z <= 128837387.072, whatever f is, so the binary z is 0. Propagation does
// not see it: it knows f by the bounds of its columns only, and these are wide.
//
// Which rows: every one with a finite side, but for those with products (MipProblem::lifted_rows). Rows equal up to a factor
// count as one, with the tightest sides of them.
//
// Groups: the rest of a row without one of its columns z is taken over its own first entry. The rows with the same z and the
// same rest are a group, and so is the row that is the rest itself. Hash sums find the candidates in linear time; then the
// entries are compared one by one without rounding (a b == c d with both products exact). Rests that differ in a last bit
// are different.
//
// The bound: a row of a group reads  lo <= f(x) + c z <= up  with the group's f. The upper side of row u and the lower side
// of row l give  (c_u - c_l) z <= up_u - lo_l. Each of the two sides is widened by the feasibility tolerance in its own
// row's units, and the right side and the coefficient by the rounding of the arithmetic here. A value v of z is excluded only
// if the pair is violated at v after all of that: then no x meets both rows within the tolerance at z = v. The values behind
// v are excluded with it, and the bound is the last one that is not.
//
// Why z has to be whole: with a continuous z the same pair gives a bound too, but one that is as thin as the sides' excess
// over a big coefficient. In the pair above z = 1 is excluded by 0.028 in the rows' units, and by 2e-10 of a unit of z: a
// point with z = 1 - 1e-9 meets both rows. That is no point of the model by popso's own measure. A point is feasible if it
// misses the rows and bounds by at most 1e-6 with its integer columns at whole numbers: the answer is checked with them
// rounded (solver/answer_check.hpp), and the search, which fixes z at 0 or 1, finds the same rows violated there. So an
// integer column gets no margin of its own, and a continuous one gets no bound.
//
// It compares numbers without rounding, so the caller passes the rows as the user gave them: after a shift, a fold or a
// scaling equal entries are no longer equal. solver.cpp asks for it in the first presolve of an unchanged model only
// (SearchOptions::as_given), not in restarts or sub-MIPs, and presolve does it once.

#include <functional>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct NearRowsOptions {
  double feas_tol = 1e-6;  // what each row may be missed by, in its own units
  int max_members = 200;   // rows read of a group: every upper side is paired with every lower one
  // Work (core/work.hpp's units) that the comparisons of rows may take; the rest is linear. Rows that agree to the seven
  // digits of a hash, but not exactly, could take the square of their number. The most seen on a model is 0.03e9.
  long long max_work = 500'000'000;
  long long max_bytes = 0;     // the memory it may take, by the sizes of its arrays; 0: no limit
  std::function<bool()> stop;  // asked before each pass over the matrix, before each sort and before each group
  bool broken = false;         // for the control of the tests only: every bound one step too far
};

// The bounds of an integer column from its groups.
struct NearRowBound {
  Index col = -1;
  double lb = 0.0, ub = 0.0;     // both, whichever moved; lb > ub: the rows exclude every value
  Index upper = -1, lower = -1;  // the pair that moved one last: the row with the upper side, the row with the lower
};

struct NearRowsResult {
  // Of the last three, the bounds found until then are right ones and stay.
  enum class Outcome : char {
    Done,
    Memory,   // max_bytes: before anything is allocated, or where the candidates do not fit
    Budget,   // max_work
    Stopped,  // by the caller
  };
  Outcome outcome = Outcome::Done;
  std::vector<NearRowBound> found;  // by column
  long long groups = 0;             // over an integer column, with two rows or more
  long long members = 0;            // rows in them
  long long refused = 0;            // candidates whose entries are not the same
  long long fixed = 0;              // columns found with one value left
  bool infeasible = false;          // a column found without any
  // The least excess that a bound rests on, beyond all that was allowed: in the units of the row (the smaller one of the
  // pair's) and in those of the column. Infinite where nothing was found.
  double excess = kInf, excess_col = kInf;
  long long work = 0;   // core/work.hpp's units, already added to the thread's count: each pass before it runs
  long long bytes = 0;  // the arrays' sizes at their most, 0 where nothing was allocated
};

NearRowsResult near_rows(const MipProblem& p, const NearRowsOptions& opt = {});

const char* near_rows_name(NearRowsResult::Outcome o);

long long near_rows_runs();  // calls of near_rows() in this process, for the tests

}  // namespace milp
