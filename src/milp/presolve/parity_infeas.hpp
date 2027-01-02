#pragma once
// MILP_PARITY_INFEAS (T-1337; 0: off): equations over integer columns that contradict each other modulo two; at 2, the
// default since T-1422, also inequalities that counting shows to be equations (T-1411).
//
// Some equations of a model, added up, may have an even coefficient in every column and an odd side: an even number would
// equal an odd one, so the model has no integer point. An LP sees nothing of it (at halves the equations hold) and a
// search has to enumerate. Four of the infeasible models of the 2027 MIP competition are of this kind (06, 07, 08 and
// 38: 31 to 101 equations).
//
// Which rows: both sides the same whole number, every column integer, every coefficient a whole number, all of them
// below 2^53 in size: from there on a double may be the rounding of an odd number (2^53 + 1 is read as 2^53). No
// tolerance anywhere: a row with a continuous column, a coefficient or a side a hair off a whole number, or a range is
// not read. Nor is a row with products (MipProblem::lifted_rows). The columns' bounds are never read, so a free integer
// column is as good as a binary (counted rows are another matter, below). Unlike parity_fix.hpp, which fixes binaries, it
// asks nothing of the coefficients' size, of the number of rows or of the rank.
//
// How: for every row the question is whether it is in the contradiction, and every column answers a part of it: of the
// rows in which it is odd an even number is. So a row with a column that is odd in it alone is not in one, and two rows
// that share a column odd in no other are both in it or both not. One pass over the columns puts the rows into such
// classes, and it ends as soon as no class with an odd side is left, on most models at once. The columns odd in three
// classes or more are read again while that settles any, and what is left is eliminated over GF(2). Within the work
// limit it finds a contradiction wherever there is one.
//
// Why the answer is right: it does not rest on any of that. parity_contradiction() reads the equations found once more
// from the matrix, by the rules above, and adds up the parity of every column's coefficients and of the sides; only that
// makes an outcome Found. The parity of a sum is the sum of the parities, so nothing is rounded and nothing overflows.
// Every integer point then misses at least one of the equations by 1 or more, far beyond any row tolerance.
//
// Counted rows (MILP_PARITY_INFEAS=2; T-1411). Often such an argument needs inequalities that hold with equality at every
// point, and often counting alone shows it: 26 pairs fill 52 places of which each takes at most one unit, and there are
// 52, so every place is taken (the Langford pairing of order 26, ponderthis0517-inf: with the places as equations 39 rows
// contradict each other). counted_rows() looks for such rows. It reads the rows over integer columns with whole lower
// bounds that have whole coefficients of one sign and whole sides, all numbers at most 2^31 in size, takes a row with
// negative coefficients times -1 and counts every column from its lower bound; fixed columns drop out. Then a x <= b is
// supply and a x >= b with b > 0 is demand; an equation is both, so it is demand in a first reading and supply in a second
// one. For each connected part of these rows all the supply is laid out, once, and the demand rows take from it one after
// the other, each as often as every one of its columns has enough left. If the sides of both add up to the same number,
// the supply rows and the demand rows that took something are tight.
//
// Why counting proves equality. Take a whole multiplier y for each row; y > 0 names its upper side, y < 0 its lower one.
// At every point of the model each y (a x) is at most y times the side that y names, so their sum, a form g x, is at most
// the sum of y times the sides. But g x is also at least its least value over the columns' bounds. Where these two numbers
// are equal nothing is left between them: every single y (a x) is equal to y times its side, and each row with y != 0
// holds with equality at that side. In the reading above y is 1 for a supply row and minus the number of times taken for a
// demand row (times the row's sign), and in g every column is left with a coefficient of at least 0, so its lower bound
// counts. Both readings have that, so the sum of their multipliers is such a proof again. Whether the columns are integer
// plays no part here, only in the parity.
//
// The answer rests on counted_rows_hold() alone, which reads this from the matrix, for any y, in whole numbers with every
// overflow checked; how the multipliers were found does not matter. parity_contradiction() asks it before it takes an
// inequality for an equation. More rows make the elimination larger: it may not fit where that of the equations would.
//
// The caller passes the model as the user gave it, and all of it: MipProblem::from_model() leaves out the quadratic terms
// of a row, and what is left of such rows may contradict each other where the rows do not (it does in 36 QPLIB models).
// solver.cpp asks for it in the first presolve of an unchanged linear model only (SearchOptions::as_given), not for models
// with quadratic terms, semi-integer columns, indicators or SOS nor for their reformulations, not after a shift, a fold
// or a scaling, and not in restarts or sub-MIPs.

#include <functional>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct CountedRows {
  std::vector<long long> y;  // the multiplier of every row, 0 where nothing is said of it; empty: no inequality is tight
  Index rows = 0;            // inequalities with y != 0
  // The tight parts of the reading that has more such inequalities (of the first, if equal): connected parts, their supply
  // rows, and their demand rows that took something. An equation is one of them.
  Index parts = 0, supply = 0, demand = 0;
  bool stopped = false;  // by the caller; then y is empty
  long long work = 0;    // core/work.hpp's units; the caller adds it
};

// Both readings, each linear in the matrix. `stop` is asked before each pass over it, so before each reading too.
CountedRows counted_rows(const MipProblem& p, const std::function<bool()>& stop = {});

// Does every row with y != 0 hold with equality at every point of p, by the argument above? False where y does not prove
// it: also where a side or a bound that it needs is open, a number is not whole or above 2^31, or a sum leaves 64 bits.
bool counted_rows_hold(const MipProblem& p, const std::vector<long long>& y);

struct ParityInfeasOptions {
  bool counted = false;  // counted_rows() too; its work comes before that of max_work
  // Work (core/work.hpp's units) that the pass may take after its first reading of the matrix, which is linear; beyond it
  // the pass ends without an answer. An elimination that may not fit is not begun.
  long long max_work = 10000000;
  std::function<bool()> stop;  // asked at the start, before each later reading and at each column of the elimination
};

struct ParityInfeasResult {
  enum class Outcome : char {
    NoOdd,    // no equation has an odd side
    None,     // the equations have a solution modulo two
    Found,    // `rows` contradict each other, checked by parity_contradiction()
    Budget,   // max_work
    Stopped,  // by the caller
    Refused,  // the check did not confirm the rows (never seen; no claim is made)
  };
  Outcome outcome = Outcome::NoOdd;
  std::vector<Index> rows;  // Found: the equations, tight inequalities among them, ascending
  CountedRows counted;      // with `counted` on
  Index equations = 0;      // with whole sides, tight inequalities among them
  Index classes = 0;        // of rows, in the elimination
  int passes = 0;           // later readings of the columns not settled
  long long work = 0;       // core/work.hpp's units; the caller adds it
};

ParityInfeasResult parity_infeas(const MipProblem& p, const ParityInfeasOptions& opt = {});

// Do these rows of p, each named once, contradict each other modulo two? By the rules above, from the matrix alone.
// y, unless null: an inequality with y != 0 is an equation at the side that y names, and counted_rows_hold(p, *y) has to
// be true, else the answer is no.
bool parity_contradiction(const MipProblem& p, const std::vector<Index>& rows, const std::vector<long long>* y = nullptr);

const char* parity_infeas_name(ParityInfeasResult::Outcome o);

long long parity_infeas_runs();  // calls of parity_infeas() in this process, for the tests

}  // namespace milp
