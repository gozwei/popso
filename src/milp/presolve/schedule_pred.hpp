#pragma once
// MILP_SCHED_PRED (T-0730; 2 by default since T-0898, 0: off; read per solve): rows that add up the jobs done before a job,
// for sets of jobs of which no two overlap (a machine's), written with a start column per job and two order binaries per
// pair.
//
// The structure, all of it read from the model's own rows and bounds, every number compared exactly:
//   - a job i has a start s_i, an explicitly integer column with a finite integral lower bound r_i (its release), and a
//     duration p_i, a positive integer;
//   - every ordered pair i != j has a binary b_ij and a row  s_i - s_j + M b_ij >= p_j  with an integer M > 0 (or the
//     row's negative, <=): b_ij = 0 lets i start only when j is done;
//   - b_ij + b_ji = 1 is a row. So b_ji = 1 says that j is done before i starts, and b_ij = 1 the other way round.
// The rows. For a job i and a release t <= r_i of the set's:
//   s_i - sum {p_j b_ji : j != i, r_j >= t} >= t.
// Proof: take a feasible point and the jobs j counted in the sum, those with b_ji = 1 and r_j >= t. Each starts at t or
// later and is done by s_i; of any two of them one is done before the other starts (one of the pair's binaries is 0). So
// they lie side by side in [t, s_i], and their durations add up to at most s_i - t. With none counted s_i >= r_i >= t.
// Idle time, a different M per row, upper bounds and any other row do not matter. What does: the binaries' direction,
// the pairs among the counted jobs (a star, "A and B before C" with A and B free to overlap, has no such row), both
// halves of a pair tied by the equation, and counting no job released before t.
//
// Why: the linear relaxation sets b_ij near 1 - p_j / M and has both jobs of a pair at their releases, so a big-M model's
// root bound knows nothing of the machine's load. On neos-3046615-murg (16 jobs) the first LP goes from 192 to 1553 of
// the optimum 1600.
//
// Not recognised (the component is left alone, with the reason counted): fewer than 3 jobs or more than 32; a pair without
// one of its two rows or the equation; two binaries for the same ordered pair, a binary in two pairs or in two equations;
// rows that give a job two durations, or a pair two values of M; a start without a finite integral lower bound. The
// components are those of the graph that has the starts as nodes and the disjunctive rows as edges. A component is
// certified as a whole before its rows are kept; no cliques are searched for inside an incomplete one.
//
// Cost on a model without the structure: one look at each row's bounds, and only when at least three rows could be
// b + b' = 1 and six could be disjunctions a pass over the matrix. No dense matrix beyond a component's 32 x 32.

#include <array>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_SCHED_PRED: 0 off; 1 the rows with t = the set's least release only (one per job); 2 all t (unset or empty: 2;
// larger values as 2).
int sched_pred_mode();

// One step of the proof left out on purpose (MILP_DEBUG_SCHED_PRED_BREAK; tests and tools/adversary: a check that finds
// nothing with the rows as they are must find these). Never set otherwise.
enum class SchedPredBreak {
  None = 0,
  Reversed = 1,    // b_ij in the place of b_ji
  Star = 2,        // a pair without its rows is accepted (the jobs may overlap)
  Release = 3,     // jobs released before t are counted too
  Duration = 4,    // two durations of a job: the larger one is taken
  Complement = 5,  // no equation asked for: both binaries may be 1, and the jobs overlap
};
SchedPredBreak sched_pred_break();

struct SchedPredOptions {
  int mode = 2;                    // 1 or 2, as MILP_SCHED_PRED
  Index min_jobs = 3, max_jobs = 32;
  double max_abs = 1e6;            // of every number used: releases, durations, M
  long long max_nnz = 200000;      // of all rows made; a component that would pass it is left out (32 jobs: up to 11440)
  SchedPredBreak broken = SchedPredBreak::None;
  // A limit of the solve, asked about every 65536 units of work (the argument: the work so far). True: no rows at all.
  std::function<bool(long long)> stop;
};

// Why a component was left alone (the first that applies, in this order).
enum class SchedPredSkip {
  Small, Large,
  Conflict,    // the same ordered pair with two binaries, or twice with another M
  Reused,      // a binary in two pairs, or one that is a start elsewhere
  Duration,    // two durations for one job
  Release,     // a start's lower bound is not a finite integer within max_abs
  Missing,     // an ordered pair without its row
  Complement,  // a pair whose binaries are not tied by b + b' = 1, or tied to others as well
  Cap,         // max_nnz
};
constexpr int kSchedPredSkips = 9;
const char* sched_pred_skip_name(SchedPredSkip s);

struct SchedPredComponent {
  std::vector<Index> start;         // the jobs' start columns, ascending
  std::vector<long long> release;   // r and p of each job
  std::vector<long long> duration;
  // Of the ordered pair (i, j), at i * jobs + j (-1 on the diagonal): the binary that is 0 only if i starts after j is
  // done, the row that says so, and the row of the pair's equation (the same for (j, i)).
  std::vector<Index> binary, row, equation;
  int jobs() const { return static_cast<int>(start.size()); }
};

// s_start - sum coef >= side, the start's entry included in coef (columns ascending).
struct SchedPredRow {
  Index component = 0, start = 0;
  long long side = 0;
  std::vector<std::pair<Index, long long>> coef;
};

struct SchedPredResult {
  std::vector<SchedPredComponent> components;  // the accepted ones, by their first start column
  std::vector<SchedPredRow> rows;              // by component, start column, t
  long long nnz = 0;                           // of the rows
  long long work = 0;                          // elementary steps, about 1 ns each; a function of the model only
  bool stopped = false;                        // by options.stop
  Index disjunctions = 0, equations = 0;       // rows of these forms in the model
  Index duplicates = 0;                        // of them, repetitions of another
  Index found = 0;                             // components, accepted or not
  std::array<Index, kSchedPredSkips> skipped{};
};

// The rows for a model. Only linear rows, bounds and types are read; the caller keeps other classes of models away (every
// row holds all the same for any model that has the recognised rows).
SchedPredResult find_schedule_rows(const Model& m, const SchedPredOptions& opt = {});

// p with the rows added below its own.
MipProblem with_schedule_rows(const MipProblem& p, const std::vector<SchedPredRow>& rows);

// A row's activity less its side at a point with its values rounded to integers (< 0: violated).
long long schedule_row_slack(const SchedPredRow& row, const std::vector<double>& x);

// MILP_DEBUG_SCHED_PRED=1: the accepted components (each job's start, release and duration; each ordered pair's row,
// binary and equation) and the rows made, by the model's names.
void print_schedule_rows(std::FILE* f, const Model& m, const SchedPredResult& r);

// Every solve of the process so far (atomic; counts only).
struct SchedPredCounts {
  long long scans = 0, found = 0, components = 0, rows = 0, nnz = 0, work = 0;
};
SchedPredCounts sched_pred_counts();
void count_sched_pred(const SchedPredResult& r);

}  // namespace milp
