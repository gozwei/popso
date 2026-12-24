#pragma once
// Row seeding: a starting basis for a tall LP (many more rows than columns, all of them sparse) from a much smaller
// scratch LP that holds a part of its rows.
//
// The scratch LP starts with the equalities, the rows that are long for this LP, the rows violated at the projected zero
// point or at the box point the cost prefers, and the rows that can bound a column whose preferred bound is infinite. It is
// solved by the dual simplex; the most violated of the omitted rows are added in batches and the solve goes on from the
// same basis, which stays dual feasible (a new row's logical is basic). In the end the scratch basis, with the
// logical of every omitted row basic, is a basis of the full LP.
//
// Nothing here is a result: the scratch LP's status, objective and point are not returned as such. The caller sets the
// basis and solves the full LP, which alone gives bounds and statuses. Every way out but Basis leaves the caller with
// what it had.

#include <atomic>
#include <functional>
#include <vector>

#include "milp/core/sparse.hpp"
#include "milp/core/types.hpp"
#include "milp/lp/simplex.hpp"

namespace milp {

struct RowSeedOptions {
  Tolerances tol;
  double time_limit = kInf;  // seconds
  unsigned seed = 1;         // the scratch LP's seed, and the order among equally violated rows
  const std::atomic<bool>* stop = nullptr;
  // As LpOptions::checkpoint, over the iterations of all scratch solves; false stops the seeding.
  std::function<bool(long long)> checkpoint;
  long long checkpoint_every = 0;

  // The screen: on counts of the full LP and two passes over its matrix, before anything of its size is allocated.
  Index min_rows = 20000;
  double min_ratio = 4.0;         // rows per column
  double max_mean_length = 12.0;  // nonzeros per row
  double long_factor = 4.0;       // a row longer than this times the mean length is in the scratch LP from the start
  double max_start = 0.35;        // share of the rows, and of the nonzeros, the scratch LP may start with
  double max_violated = 0.05;     // share of the omitted rows that may be violated at the cost's box point

  // Caps of the rounds.
  double max_share = 0.6;      // share of the rows, and of the nonzeros, the scratch LP may ever hold
  int max_rounds = 100;
  double batch = 0.25;         // rows added in a round: this share of the scratch LP's rows (at least min_batch)
  Index min_batch = 200;
  // Omitted rows that may be violated at a scratch optimum, as a share of the scratch LP's rows + columns (min_batch
  // of them always may). An LP whose
  // omitted rows come back in numbers is not decided by the rows it started with: supportcase10 has 3145 violated at
  // the first optimum against 5455 rows and 8950 columns, and its scratch LP took twice the full LP's iterations
  // at a sixth of the rows without an end; ns1760995 has 376 against 11350 and 17796, and ended after 12312.
  double max_reentry = 0.1;
  // Rounds in a row without fewer violated rows than ever before, once they have taken stall_share of the work.
  int stall_rounds = 8;
  double stall_share = 0.3;
  long long work_limit = -1;    // DualSimplex::work() units of the scratch LP; -1: none
  long long memory_limit = -1;  // bytes, estimated, for the full and the scratch LP together; -1: none
};

enum class RowSeedOutcome {
  Basis,       // `basis` is set
  Shape,       // screen: too few rows, too few per column, or rows too long
  Start,       // screen: too large a part of the rows would be in the scratch LP from the start
  Violated,    // screen: too many omitted rows violated at the box point the cost prefers
  Memory,      // the two LPs would be larger than memory_limit
  Reentry,     // too many omitted rows violated at a scratch optimum
  Stall,       // the number of violated rows stopped falling
  Growth,      // the scratch LP reached max_share
  Rounds,      // max_rounds reached
  Work,        // work_limit reached
  Unbounded,   // the scratch LP is unbounded: the omitted rows bound it, or nothing does
  Numerical,   // the scratch LP ended without a verdict, or its basis failed the check
  Stopped      // time limit, interrupt, stop flag or checkpoint
};
const char* to_string(RowSeedOutcome o);

struct RowSeed {
  RowSeedOutcome outcome = RowSeedOutcome::Shape;
  // Of the full LP; empty unless outcome == Basis. A basis from a seeding stopped halfway is not worth having:
  // supportcase10's after 16807 scratch iterations led to 124784 more on the full LP without an end, 69232 from cold.
  Basis basis;
  // The scratch LP proved infeasible: the basis is that of its proof (the full LP has to find it again).
  bool infeasible = false;
  // Statistics.
  Index rows = 0, cols = 0;
  Index equalities = 0, long_rows = 0, violated_zero = 0, violated_box = 0, guards = 0;  // of the starting rows, by first reason
  Index start_rows = 0, final_rows = 0, omitted = 0, reentered = 0;  // reentered: omitted at the start, added later
  Index first_violated = 0, last_violated = 0;                      // omitted rows violated at the first / last scratch optimum
  long long start_nnz = 0, final_nnz = 0, memory = 0;               // memory: the estimate held against memory_limit
  int rounds = 0;  // scratch solves
  long long iterations = 0, work = 0;
  double screen_time = 0.0, time = 0.0;
};

// A: CSC (columns x rows). Bounds of absolute value kInf or more are infinite.
RowSeed seed_rows(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                  const std::vector<double>& col_ub, const std::vector<double>& row_lb, const std::vector<double>& row_ub,
                  const RowSeedOptions& opt);

// Calls of seed_rows in this process, those that solved a scratch LP, and those that ended with a basis.
struct RowSeedCounts {
  long long calls = 0, tried = 0, bases = 0;
};
RowSeedCounts row_seed_counts();

// True if b is a basis of an LP with these bounds: one basic variable per row, and every nonbasic one at a bound it has
// (AtZero: without bounds). Says nothing about the basis matrix; the simplex repairs a singular one.
bool basis_consistent(const Basis& b, const std::vector<double>& col_lb, const std::vector<double>& col_ub,
                      const std::vector<double>& row_lb, const std::vector<double>& row_ub);

}  // namespace milp
