#pragma once
// MILP_PARITY_INFEAS (T-1337; 0, off): equations over integer columns that contradict each other modulo two.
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
// column is as good as a binary. Unlike parity_fix.hpp, which fixes binaries, it asks nothing of the coefficients' size,
// of the number of rows or of the rank.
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
// The caller passes the model as the user gave it, and all of it: MipProblem::from_model() leaves out the quadratic terms
// of a row, and what is left of such rows may contradict each other where the rows do not (it does in 36 QPLIB models).
// solver.cpp asks for it in the first presolve of an unchanged linear model only (SearchOptions::as_given), not for models
// with quadratic terms, semi-integer columns, indicators or SOS nor for their reformulations, not after a shift, a fold
// or a scaling, and not in restarts or sub-MIPs.

#include <functional>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct ParityInfeasOptions {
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
  std::vector<Index> rows;  // Found: the equations, ascending
  Index equations = 0;      // with whole sides
  Index classes = 0;        // of rows, in the elimination
  int passes = 0;           // later readings of the columns not settled
  long long work = 0;       // core/work.hpp's units; the caller adds it
};

ParityInfeasResult parity_infeas(const MipProblem& p, const ParityInfeasOptions& opt = {});

// Do these rows of p, each named once, contradict each other modulo two? By the rules above, from the matrix alone.
bool parity_contradiction(const MipProblem& p, const std::vector<Index>& rows);

const char* parity_infeas_name(ParityInfeasResult::Outcome o);

long long parity_infeas_runs();  // calls of parity_infeas() in this process, for the tests

}  // namespace milp
