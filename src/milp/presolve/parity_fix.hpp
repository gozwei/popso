#pragma once
// MILP_PARITY_FIX (T-0737; 1 by default since T-0898, 0: off): binaries that integer equations decide modulo two.
//
// An equation  sum_j +-x_j +- 2 y = b  over binaries x_j, an integer y and an integer b says, modulo two, that the
// number of ones among its x_j has the parity of b, whatever y is. Several such equations over the same binaries are a
// linear system over GF(2). Where its matrix has full column rank every x_j has one value, in every feasible point; an
// LP sees nothing of it (enlight_hard: 100 equations over 100 binaries of rank 100; LP bound 15.5, optimum 37).
//
// Which rows: equations whose two sides are the same integer, with binaries (integer columns with the bounds 0 and 1) at
// +-1, at least one, and exactly one integer column at +-2 that has no other entry in the matrix. No tolerance anywhere:
// a row with any other entry, a side or a coefficient a hair off, or a continuous column at +-2 (x - 2 y = 0 has x = 1 at
// y = 0.5) is not taken.
//
// Which fixings: the rows and binaries are split into components (rows sharing a binary). A component is fixed as a
// whole, or not at all: only if every one of its binaries is forced (rank = number of binaries). On a deficient
// component a few bits may be forced too; fixing only those made a search worse (T-0737, a grid of side 11, 9 of 121
// bits), so they are left. An inconsistent component has no integer point; that is left to the search, nothing is
// claimed.
//
// The proof of a fixing x_c = v is its witness: a set of rows whose sum modulo two is x_c = v. The elimination carries
// the witnesses, and each is checked against the rows as they were packed, and the values against the matrix itself,
// before anything is returned. The value of y is not touched: its bounds and all other rows are the ordinary presolve's.
//
// The caller has to pass rows that are the model's own. After a presolve, a shift or a scaling an integer side may be a
// rounded one; so the solver asks for it in the first presolve of an unchanged model only (solver.cpp, solve_presolved),
// not in restarts or sub-MIPs. One path is looser: where the quadratic presolve leaves nothing quadratic, the model
// solved is its output, and a row that was quadratic may have a side or a coefficient rounded when fixed factors were
// folded into it (about 1e-16 relative, far below the row tolerance). Rows that were linear are untouched there.

#include <functional>
#include <utility>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

struct ParityFixOptions {
  Index max_rows = 4096, max_cols = 4096;             // of the problem; beyond: rejected before anything is read
  long long max_entries = 1LL << 20;                  // nonzeros of the problem
  Index min_rows = 4, min_binaries = 4;               // eligible rows, and binaries in them
  Index max_component_rows = 512, max_component_binaries = 256;
  // 64-bit words combined, all components together. A random dense component at both limits above takes 1.2 million (1.4
  // ms), so the pass ends within a few milliseconds on any input.
  long long max_word_ops = 1LL << 22;
  bool witnesses = false;                             // return them (ParityFixResult::witness)
  std::function<bool()> stop;                         // asked before each component; true ends the pass
  // MILP_DEBUG_PARITY_FIX, for the control of the exact tests only (tests/test_parity_fix.cpp, tools/adversary.sh
  // parity): a step of the proof left out. 1: a continuous column at +-2 is taken; 2: a deficient component is fixed, its
  // free binaries at 0; 3: a negative side is read as even.
  int broken = 0;
};

// What became of a component.
enum class ParityOutcome : char {
  Fixed,            // full rank: every binary fixed
  Underdetermined,  // fewer rows than binaries: skipped without an elimination
  Capped,           // more rows or binaries than the limits
  Budget,           // the elimination would pass max_word_ops, or the caller stopped the pass
  Deficient,        // rank below the number of binaries
  Inconsistent,     // full rank, and no point modulo two
  Refused,          // a check of the result failed (never seen; nothing is fixed)
};
constexpr int kParityOutcomes = 7;

struct ParityComponent {
  Index rows = 0, binaries = 0;
  Index rank = -1;  // -1: not computed
  ParityOutcome outcome = ParityOutcome::Capped;
};

struct ParityFixResult {
  // Size: the problem is beyond the limits. Equations, Columns: too few candidates by a count that allocates nothing.
  // Rows: too few eligible rows or binaries after the scan of the matrix. None: there were components to look at.
  enum class Reject : char { None, Size, Equations, Columns, Rows } reject = Reject::None;
  Index rows = 0, binaries = 0;  // eligible rows, and the binaries in them
  std::vector<ParityComponent> components;
  std::vector<std::pair<Index, double>> fixed;  // column and value, components in the order of their first rows
  std::vector<std::vector<Index>> witness;      // per fixing: the rows whose sum it is (ParityFixOptions::witnesses)
  long long work = 0;      // rows, columns and entries read plus words combined (core/work.hpp's unit; the caller adds it)
  long long word_ops = 0;  // of it
  long long scratch = 0;   // bytes allocated at most at one time
  double scan_time = 0.0, action_time = 0.0;  // seconds to the components (or the rejection), and from there on
};

ParityFixResult parity_fix(const MipProblem& p, const ParityFixOptions& opt = {});

int parity_fix_broken();  // MILP_DEBUG_PARITY_FIX (ParityFixOptions::broken), 0 when unset; read at each call

const char* parity_reject_name(ParityFixResult::Reject r);
const char* parity_outcome_name(ParityOutcome o);

// Over every pass of the process so far (a solve reports the difference; a restart or a sub-MIP makes no pass). The first
// seven are the counters of tools/regress_report.md, by pass.
struct ParityFixCounts {
  long long attempts = 0;
  long long early_rejects = 0;     // ended by ParityFixResult::reject
  long long recognized = 0;        // a component of full rank
  long long constructed = 0;       // and a point modulo two
  long long budget_exhausted = 0;  // a component over a limit
  long long accepted = 0;          // something fixed
  long long fallbacks = 0;         // past the early tests, nothing fixed
  long long rows = 0, binaries = 0;         // eligible
  long long outcome[kParityOutcomes] = {};  // components by ParityOutcome
  long long fixed = 0;                      // binaries fixed
  double scan_time = 0.0, action_time = 0.0;
  long long work = 0;
  long long scratch = 0;  // the largest of any pass so far, not a sum
};
ParityFixCounts parity_fix_counts();
void parity_fix_count(const ParityFixResult& r);

}  // namespace milp
