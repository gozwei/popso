#pragma once
// The near-parallel lattice step (T-0546, T-0578, T-0579): integer points of an equation row with two integer
// columns whose coefficients nearly cancel.

#include <vector>

#include "milp/core/log.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_LATTICE_PAIR (T-0579; default 1 since T-0590, 0: off; read once per process). 1: the main search detects the
// pairs below once per search (the "Lattice pairs" line) and, at a root that ends its cut loop without an incumbent,
// runs lattice_pair_step as a root heuristic task; with MILP_PRESOLVE_ONLY the presolve tool prints the detection line
// of the presolved model (a count, no search). Sub-MIPs never run it.
int lattice_pair_mode();
// Tests: mode >= 0 overrides the environment and the default for the whole process; -1 goes back to them.
void set_lattice_pair_mode(int mode);

// An equation row a_j x_j + a_k x_k + rest = rhs with integer columns j < k whose coefficients cancel to
// 0 < |sg a_j + a_k| <= 1e-9 |a_j|, |a_j| >= 1, sg = +1 when their signs differ and -1 when they agree (a negated
// column). It reads a_j (x_j - sg x_k) + d x_k + rest = rhs with d = sg a_j + a_k: moving x_j by t and x_k by sg t
// changes the row by d t only, so at integers the row holds only where d x_k meets rhs - a_j delta - rest within the
// tolerance (delta = x_j - sg x_k), a window of x_k that the LP's flat face along (1, sg) does not see (T-0578: the
// root vertex sits eps / d from it, eps the slack the cuts leave). The rest is integer columns whose coefficients are
// integer multiples of the smallest, G (none: G = inf), so it takes the values of G Z.
struct LatticePair {
  Index row = -1;
  Index j = -1, k = -1;
  double aj = 0.0, sg = 1.0, d = 0.0;
  double G = 0.0;
};

// The pairs of a problem. The rows that hold a pair are kept (their entries in column order) for the step's rest.
struct LatticePairs {
  std::vector<LatticePair> pairs;
  std::vector<Index> pair_row;  // per pair: its row's place in row_start
  std::vector<Index> row_start{0};
  std::vector<Index> row_col;
  std::vector<double> row_val;
  Index rows = 0;            // equation rows with a pair (row_start.size() - 1)
  Index eq_rows = 0;         // equation rows of integer columns only, with two entries or more: the rows scanned
  long long entries = 0;     // their entries
  long long examined = 0;    // coefficient pairs tested (at most 64 per row)
  double seconds = 0.0;
  bool empty() const { return pairs.empty(); }
};

// Detection: per equation row whose columns are all integer, the entries sorted by |a|; a pair's coefficients are
// then neighbours of distinct magnitude (|d| = ||a_j| - |a_k||), so each entry is tested against the next larger
// magnitudes within 1e-9 only (not every pair of the row). O(nnz log nnz) over those rows, plus the rest's check per
// pair found. Nothing for problems with logical implications, nonlinear rows or a quadratic objective.
LatticePairs find_lattice_pairs(const MipProblem& p);

// The detection's line (level 1), one format for the search and the presolve tool (the count jobs read it):
// "Lattice pairs: <rows> rows, <pairs> pairs (MILP_LATTICE_PAIR; ...)".
void log_lattice_pairs(const Logger& log, const LatticePairs& lp);

struct LatticeStats {
  int candidates = 0;  // candidates of every pair (before the cut to max_tries)
  int tried = 0;       // sub-MIPs solved
  long long nodes = 0, lp_work = 0;
};

// The step around the point x (the root LP's): per pair delta = round(x_j - sg x_k), the rest's value c taken from
// the multiples of G nearest rest(x) (up to 200 on each side), and x_k = round((rhs - a_j delta - c) / d),
// x_j = delta + sg x_k, in bounds; the candidates of all pairs nearest x first (|x_k - x[k]|; ties in pair order),
// duplicates dropped, at most max_tries. Each fixes x_j and x_k and solves a sub-MIP (limits) of p in which the
// pair's terms are folded into the row sides error-free (ExactSum; the two columns left empty): their products
// cancel to ~1e-4 at ~1e12 (T-0578: with them left in the rows the fixed sub-MIP of 1430006 #8990 ends NUMERIC).
// limits.work_limit (if >= 0) is the budget of all the step's sub-MIPs together. True with the first point found
// (sol, in p's columns, the pair at the candidate's values).
bool lattice_pair_step(const MipProblem& p, const LatticePairs& lp, const double* x, double cutoff,
                       const SubMipLimits& limits, int max_tries, std::vector<double>& sol, LatticeStats* st = nullptr);

}  // namespace milp
