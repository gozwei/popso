#pragma once
// MILP_FOLD_INT (T-0989; 1 by default since T-0993, 0: off; read once per solve): classes of interchangeable integer columns are replaced by
// one integer column each, their sum, where the sum can always be split back into integers. After the last presolve round,
// before the symmetry detection; the folded problem is then solved as a presolved problem of its own (solver.cpp).
//
// The partition. Rows and columns are put into classes such that the columns of a class have one type, cost and pair of
// bounds, the rows of a class one pair of sides, every row of a class R has the same sum of coefficients over a class C of
// columns, and every column of C the same sum over R (an equitable partition; colour refinement finds the coarsest one, as
// in lp/lp_fold.hpp). For a point x take y_C = the sum of x over C. Then y satisfies the sum of the rows of each R, with
// the coefficient a_RC (what a column of C has in R), and costs what x costs: the folded problem is a relaxation. The
// other way, x_j = y_C / |C| satisfies every row, but is not integral.
//
// When y can be split. Hold the sum of each class of integer columns at y's value and look at the polyhedron of the x with
// these sums that satisfy the rows and bounds. It is not empty (the point above), its cost is y's, and it is enough that
// its vertices are integral. That is so if what is left of the matrix is a network's:
// - A row in which all columns of a class have the same coefficient takes the class's sum only, a constant: these entries
//   go. For it the sum is a row of its own, with a 1 in each of the class's columns.
// - Of the rest, every entry must be +1 or -1, in a row whose coefficients and sides are integers ("integral row").
// - The rows and columns joined by these entries, over all classes together, fall into components, and each passes one of
//   two tests. By columns: a column has at most two entries (the class's sum included), and the rows can be negated so that
//   the two are +1 and -1. By rows: a row has at most two entries, the row of a class's sum as well, and the columns can be
//   negated so that the two are +1 and -1. Then the component or its transpose is the incidence matrix of a directed
//   graph, so totally unimodular. (Odd cycles x_i + x_i+1 <= 1 fail both.)
// Before the tests, rows and columns that make no difference are left out, again and again: those with at most one entry,
// and rows equal to another one but for the sign. A matrix is totally unimodular with them if it is without them. (A row
// x_1 + ... + x_10 = 1 whose columns else have only z_i - x_i <= 0 and z_i - x_i >= -1 fails both tests; all of it goes
// here.) It is done once, for the classes to test together, and holds for any selection of them: taking columns away
// leaves such a row or column one of its kind. So nothing is merged that a class's failing could part: no equal columns.
// A continuous column must pass as well where it touches an integral row with such an entry. The continuous columns joined
// by rows are tested together, first; where they fail, all of their rows count as not integral.
// So a class of integer columns is tested as follows. Columns with different coefficients in a row that is not integral, or
// a different coefficient other than +-1, start in different classes. Then the classes are tested one by one, the largest
// first, each with those that passed before it; the columns of one that fails become classes of their own, and the
// partition is refined again (what passed stays valid when it is split further: its sum is that of its parts).
// The condition is that of arXiv:2603.12136, sections 4 and 5, with these two simple tests in place of a recogniser of
// network matrices, and without the paper's reflections.
//
// Rows are read at a scale. A row whose coefficients are exact multiples of its smallest one (or are integers as they are)
// is divided by it. The sides of a row of integer columns alone then go to the integer inside; not where the tolerance of
// a row (1e-6) would let the next one pass: that row counts as not integral.
//
// Exactness. Sums of coefficients are compared as the reals they are, by their residues modulo 2^61 - 1 (a double is a
// dyadic fraction, and 2 has an inverse), and the partition is checked at the end once more, with the sums in doubles
// beside them. A folded row of integers has integer coefficients, divided by their gcd, its sides rounded to the inside
// again. Any other folded row is the mean of its class's rows or their sum, whichever is exact, times a power of two that
// keeps its tolerance from getting looser than the rows'; if neither is exact, the mean rounded, if that moves no activity
// by more than 1e-9.
//
// Splitting a point (split): the integer columns that are classes of their own are fixed, the class sums held, and the
// linear program over the rest solved. Its integers are rounded, continuous columns solved again for them, and the point
// checked against the problem before the fold, with exact row sums. A point that fails is no point, and the solver then
// solves without the fold: a wrong fold costs time, never the answer's feasibility. (What it may cost is the bound's
// validity, which rests on the partition alone.)
//
// Limits. Level 1 folds only if at most half of the columns remain (T-0992). Of T-0989's eight models the six that gain
// keep 0.04 to 0.19 of them. The two others stay unsolved with the fold, at the same bound (one seed): brazil3 (0.66) with a
// better incumbent (33 for 283, optimum 24), academictimetablesmall (0.79) without one. Level 2 folds if at least a tenth of
// the columns go, as T-0989 did. The refinement and the test stop as soon as it is certain that less
// than a tenth would go, at both levels (so that the log can say what would remain), or at a work limit (work count, not
// time).
//
// What the search loses: a class of binaries is one general integer column, which cliques, covers and orbitopes do not see.

#include <optional>
#include <vector>

#include "milp/core/sparse.hpp"
#include "milp/core/step_stop.hpp"
#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_FOLD_INT: 0 (off), 1 (the default), or 2 (1 without IntFoldOptions::max_remain).
int fold_int_mode();

struct IntFoldOptions {
  double min_share = 0.1;     // fold only if at least this share of the columns goes; the work stops when it cannot
  double max_remain = 0.5;    // and only if at most this share remains
  long long work_limit = -1;  // refinement and test, in units of work.hpp; -1: by the size of the problem
  // Gives up early (step_stop.hpp; by default never): asked with the work so far in the loops over rows, classes and
  // columns, up to the making of the folded problem. There is no fold then: a partition is of use only once it is
  // equitable and tested. q is read only, so nothing is left behind.
  StepStop stop;
};

struct IntFoldStats {
  Index cols = 0, rows = 0, nnz = 0;                 // before
  Index fold_cols = 0, fold_rows = 0, fold_nnz = 0;  // after (0 if not folded)
  Index classes = 0;                                 // classes of two or more integer columns before the test
  Index tested = 0, passed = 0;                      // of them
  Index passed_cols = 0;                             // the columns in those that passed
  Index by_rows = 0;                                 // of those that passed: in a component that passes by rows only
  Index would_remain = 0;                            // not folded because of max_remain: the columns of the fold
  long long work = 0;
  const char* why = "";  // not folded: the reason
};

// MILP_DEBUG_FOLD_DISCARD (development; 0, the default, does nothing), for tests of what solver.cpp does when the presolved
// answer of a folded problem is refused, which no known model brings about by itself. 1: the first such answer is discarded.
// 2: and the search without presolve that follows may ask for a restart, as it must not.
int fold_discard_debug();

// Process-wide, for tests: folds made, points split, and points that split() found none for. By solver.cpp: folded problems
// solved again without presolve, and answers of folded problems not used because their search had stopped for a restart.
struct IntFoldCounts {
  long long folds = 0, splits = 0, failures = 0;
  long long again = 0, open_restarts = 0;
};
IntFoldCounts int_fold_counts();
void count_fold_again();
void count_fold_open_restart();

class IntFold {
 public:
  // The fold of q, which must outlive it and not change; empty if there is none (stats->why). Adds its work to the
  // thread's count.
  static std::optional<IntFold> make(const MipProblem& q, const IntFoldOptions& options, IntFoldStats* stats);

  const MipProblem& problem() const { return folded_; }
  // The class of each column of q: the folded problem's column.
  const std::vector<Index>& classes() const { return col_class_; }

  // The class sums of a point of q.
  std::vector<double> sums(const std::vector<double>& x) const;
  // A point x of q for y, a point of the folded problem: its integers are integral, its rows and bounds hold within 1e-6, and
  // it costs no more than y. It has y's sums of the integer classes that some row takes by their sum; another class, which no
  // such row holds, may come out with a cheaper one. False (x untouched) if none was found. time_limit: seconds for each of
  // its LPs. May be called from several threads at once.
  bool split(const std::vector<double>& y, double time_limit, std::vector<double>& x) const;

 private:
  IntFold() = default;
  bool split_point(const std::vector<double>& y, double time_limit, std::vector<double>& x) const;

  const MipProblem* q_ = nullptr;
  MipProblem folded_;
  std::vector<Index> col_class_, class_size_;
  std::vector<char> single_;  // integer columns to fix: classes of their own
  // The rows of the split's LP: q's at their integral scale, sides rounded, then a row per class sum that is held.
  SparseMatrix lp_A_;
  std::vector<double> lp_lb_, lp_ub_;
  std::vector<std::vector<Index>> sum_parts_;  // per held sum: the classes it is the sum of
};

}  // namespace milp
