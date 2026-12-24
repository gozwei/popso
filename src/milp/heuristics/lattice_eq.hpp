#pragma once
// A first incumbent for systems of a few integer equality knapsacks (T-1054, T-1033): lattice basis reduction on a few
// hundred columns that an LP chooses (Aardal, Hurkens, Lenstra, Math. OR 25, 2000). Primal only: it proves nothing and
// restricts nothing, also where it finds nothing.

#include <functional>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_LATTICE_EQ (T-1054; 1 by default since T-1092, 0: nothing is scanned; read once per process): the main search
// looks once whether its problem has the form below (the "Lattice equations" line) and, at a root that ends its cut
// loop without an incumbent, runs lattice_eq_step as a root heuristic task; with MILP_PRESOLVE_ONLY the presolve tool
// prints the line of the presolved model. Sub-MIPs never run it.
int lattice_eq_mode();
// Tests: mode >= 0 overrides the environment for the whole process; -1 goes back to it.
void set_lattice_eq_mode(int mode);

// The form: A x = b with 1 to kLatticeEqMaxRows rows, all of them equations, every column integer with a finite lower
// bound, every coefficient, side and finite column bound an integer (|a| <= 2^20, the others up to 2^40), b - A lb exact
// in doubles (its products and sums up to 2^50), more columns than rows, and a row whose coefficients differ in magnitude
// (without one the rows are counting rows, which the other heuristics handle). The costs may be anything.
constexpr Index kLatticeEqMaxRows = 100;
constexpr Index kLatticeEqMaxCols = 200000;
struct LatticeEqScan {
  bool recognised = false;
  const char* reason = nullptr;  // what does not fit (null: recognised)
  Index rows = 0, cols = 0;
  Index uneven = 0;        // rows with coefficients of different magnitude
  double max_coef = 0.0;   // the largest |a|
  double seconds = 0.0;
};
// Reads the rows first: a model with too many rows or with an inequality costs at most kLatticeEqMaxRows steps.
LatticeEqScan scan_lattice_eq(const MipProblem& p);

// The line of the scan, one format for the search and the presolve tool (level 1 where recognised, else 2).
void log_lattice_eq(const Logger& log, const LatticeEqScan& s);

struct LatticeEqLimits {
  Index max_kept = 400;              // columns the LP may choose (more: the next cap)
  int attempts = 6;                  // caps 3, 5, 8, 3, 5, 8, each with its own weights
  long long work_limit = 4000000000LL;   // of the whole step (LP, reduction, annealing), about 1 ns each
  long long anneal_work = 500000000LL;   // of one attempt's annealing at most (a small lattice gets less)
  double time_limit = kInf;          // seconds
  unsigned seed = 0;
};

struct LatticeEqStats {
  int attempts = 0;      // LPs solved
  int lattices = 0;      // reductions that ran to their end
  int no_integer = 0;    // of them, without an integer point of the equations on the columns chosen
  int refused = 0;       // points within the bounds that failed the check against p (rounding in the reduction)
  Index kept = 0;        // columns chosen by the last attempt
  Index kernel = 0;      // vectors in its kernel basis
  long long swaps = 0;   // of all reductions
  long long moves = 0;   // of all annealings
  double miss = -1.0;    // the least sum of squared bound violations seen (0: a point; -1: none computed)
  long long lp_iterations = 0;
  long long work = 0;    // of the whole step
  bool exhausted = false;  // it ended at its work or time limit
};

// The step. Per attempt, with z = x - lb and u = ub - lb:
//  1. LP: max sum w_j min(z_j, c_j) on the rows, 0 <= z <= u, c_j = min(cap, u_j / 2), w_j random in [1, 1.2]: a point far
//     from its bounds in as many columns as the rows allow. The columns positive in it are kept, the others stay at lb.
//  2. LLL on (I | W A) of the kept columns: a short basis of the kernel lattice, and the rows that span A Z^k, from which
//     an integer point of the equations follows (no such point: the next attempt).
//  3. Babai's nearest plane: that point moved by kernel vectors towards the LP's.
//  4. Where columns still miss their bounds: annealing over single kernel vectors on the sum of the squared misses.
// Every point is checked against p's bounds and rows in 64-bit integers before it is returned (sol, in p's columns); the
// costs are not looked at. A column without an upper bound is held up to 2^41. The result depends on p, the seed and the
// limits only, unless the clock ends it. Where it works: columns with room for a few values. On systems of binaries only
// (market split) it had no point from 5 rows of coefficients up to 190 on (0 of 4). The step's work is added to this
// thread's count, and it ends at the thread's work stop (core/work.hpp). p must have the form (scan_lattice_eq).
bool lattice_eq_step(const MipProblem& p, const LatticeEqLimits& limits, std::vector<double>& sol,
                     LatticeEqStats* stats = nullptr);

// The process's steps so far and those with a point (tests).
struct LatticeEqCounts {
  long long steps = 0, found = 0;
};
LatticeEqCounts lattice_eq_counts();

}  // namespace milp
