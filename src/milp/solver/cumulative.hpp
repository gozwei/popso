#pragma once
// MILP_CUMULATIVE (T-0746; 1 by default since T-0898, 0: off; read once per solve): the least makespan of jobs that share
// one resource, proven deadline by deadline by a search of start windows with compulsory loads, with a local search for a
// placement beside it. Written as a time-indexed binary model, the linear relaxation spreads each job over its starts and
// leaves the bound at the longest job; the tree search does not raise it far.
//
// The model, as read (before presolve, shifts or any other transformation), every row, column and entry one of these
// and nothing else, in any order and under any names:
//   M, the one column with a cost: continuous, cost exactly 1, bounds exactly 0 and +inf. Minimized, no constant.
//   T + 1 loads z_0 .. z_T, continuous, cost 0, bounds exactly 0 and C, C a positive integer (the capacity).
//   An equation "z_0 = 0" (side 0, the one entry 1), and T equations, the time links: for t = 1 .. T
//     z_t - z_{t-1} - sum_{starts at t} w x + sum_{ends at t} w x = 0 (side 0; z_t's entry 1, z_{t-1}'s -1).
//     The links are found by walking from z_0, so a chain that branches, closes or misses a link is refused.
//   n jobs i, each: binaries x_it (integer, bounds exactly 0 and 1, cost 0), one for each start t of a window of
//   consecutive times [r_i, l_i], none twice; each x_it with exactly four entries: 1 in the job's equation
//   "sum_t x_it = 1" (side 1, nothing else in it), -t in the job's equation "s_i - sum_t t x_it = 0" (side 0, s_i's entry
//   1), -w_i in the link at t (its start) and w_i in the link at t + p_i (its end, at most T), w_i and p_i positive
//   integers, the same for all of the job's starts.
//   s_i continuous, cost 0, bounds exactly r_i and l_i, in that equation and in "M - s_i >= p_i" (side p_i to +inf,
//   entries 1 and -1), the job's own p_i.
// So the rows are 1 + T + 3 n, the columns 1 + n + (T + 1) + X, the entries 1 + 2 T + 3 n + 4 X (X binaries), each
// checked where it is. Nothing is compared within a tolerance, and nothing is concluded from a name or an order.
//
// Why the optimum is the least deadline H for which the jobs fit: a choice of one start s_i for each job is a point of the
// model exactly when the load sum_{i: s_i <= t < s_i + p_i} w_i (z_t, by the links from z_0 = 0) is at most C at every t,
// and its least M is max_i (s_i + p_i), an integer. So the optimum is the least H with such a choice of s_i + p_i <= H,
// at least H_0 = max_i (r_i + p_i).
//
// The proof. Deadlines H = H_0, H_0 + 1, .. in turn; at H job i has the window [a_i, b_i] = [r_i, min(l_i, H - p_i)].
//   The compulsory load L: each job i covers [b_i, a_i + p_i) wherever it starts (when that is not empty), L > C
//   fails. Then for each job, with its window as it was: a slot t in [a_i, min(b_i, a_i + p_i)) is covered by every start
//   up to t, and is outside the job's own compulsory part, so the last such t with L[t] + w_i > C raises a_i to t + 1; a
//   slot t in [max(b_i, a_i + p_i), b_i + p_i) is covered by every start after t - p_i, so the first such t lowers b_i to
//   t - p_i. To a fixed point; an empty window fails.
//   The search: the job not yet fixed with the largest 20 w_i + b_i + p_i + (b_i - a_i) (the first of equals), its first
//   start alone, then the rest of its window; both children exhausted before a node is. A leaf has every window one
//   start, and its schedule is checked again from nothing (loads, windows, deadline). Only a search that ended exhausted
//   excludes H; a cap leaves the deadline open, and nothing after it is excluded.
//   The local search (placement), at each deadline that the first kCumulativeFirstStates states of its search leave open,
//   before that search in full: up to 500,000 moves in the windows after the propagation; random starts, a restart every
//   50,000 moves; a job moved to a start drawn with weight exp((best - cost) / T) of its overload,
//   T = 4 * 0.04^((move mod 5000) / 5000); a schedule without overload is checked from nothing. Its randomness and scores
//   decide only where to look, never what is excluded. The first states come first because a deadline without a schedule
//   takes all of the moves, and is most often excluded in a few states.
//   A schedule at H after every deadline below it was excluded is optimal: its point is put together and checked on
//   the model's rows, without any miss, and its objective must be H.
//
// What may be said: OPTIMAL with bound H only for the whole proof and a point checked on the model. A cap (1,000,000
// states of one deadline, kCumulativeStates in the whole solve), all deadlines excluded (the model would be infeasible;
// the first version says nothing) or a schedule that a check refuses: the ordinary solve goes on with what is left of the
// limits, M's lower bound raised to the least deadline not excluded, and with the local search's point as its start when
// it has one. A limit or an interrupt of the solve ends it at once: no point, and the least deadline not excluded as the
// bound when some deadline was.
//   0: nothing, not even the look at the model.
//   1: the proof and the local search.
//   2: the proof alone.
//   3: the local search alone (its point is the ordinary solve's start; nothing is proven).
//
// Scope: the caller's own linear solve with one objective; no restart, sub-MIP or stage of several objectives.

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/types.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

// The switch: 0 to 3 (unset or empty: 1; larger values as 3).
int cumulative_mode();
// MILP_DEBUG_CUMULATIVE, for the control of the exact tests only (tests/test_cumulative.cpp, tools/adversary.sh cumul):
// breaks one step of the proof on purpose, so that the checks can be seen to fail. 1: the scans of the propagation run
// over the job's own compulsory part as well, whose load is the job's own; 2: the pivot is the best of the scores
// negated above a first best of 0 (the prototype's sentinel), so no job is chosen, and a leaf is taken without the check
// that its windows are single starts, without the schedule's check and without the point's; 3: a deadline whose search
// ended at its cap raises the bound past it, as an excluded one does (the ordinary solve goes on with M's lower bound
// past a deadline that may hold); 4: the propagation raises a_i to t + 2; 5: the reading takes p_i from the row of
// M and not from the ends of the starts, and the point is not checked on the model.
int cumulative_break();
// MILP_DEBUG_CUMULATIVE_STATES=n and MILP_DEBUG_CUMULATIVE_MOVES=n, for the same tests: the caps of one deadline (0: the
// defaults).
long long cumulative_debug_states();
long long cumulative_debug_moves();

struct CumulJob {
  int release = 0;   // r_i
  int latest = 0;    // l_i
  int duration = 0;  // p_i
  long long demand = 0;  // w_i
};

// The model in the form that the search reads. The jobs in the order of (release, latest, duration, demand), equal ones
// in the order of the rows of M; the search does not see any other order.
struct CumulInstance {
  long long capacity = 0;  // C
  int horizon = 0;         // T: no job ends after it
  std::vector<CumulJob> jobs;
  // The columns, empty for an instance of the tests alone: M, s_i, z_t (t = 0 .. T), and x of job i at start t at
  // start_col[first[i] + t - release].
  Index cols = 0, makespan = -1;
  std::vector<Index> start_var, load, first, start_col;
  int jobs_count() const { return static_cast<int>(jobs.size()); }
  int lower() const;  // H_0 = max (r_i + p_i)
  int upper() const;  // max (l_i + p_i)
  long long bytes() const;
};

// The jobs alone, for the tests (in the order given; no model).
CumulInstance cumulative_instance(long long capacity, int horizon, std::vector<CumulJob> jobs);

// The model's instance. False, with the reason, for any other model. *looked: the rows, columns and entries looked at.
// The numbers of rows, columns and entries come first, and the memory that the attempt would hold (*scratch, against
// budget bytes; over it the reason is kCumulativeMemory); a model with others costs no more than that.
// kCumulativeMemory is an array, one object with one address in every file: a pointer to a string literal could point at
// another copy of the literal in another file (the sanitizer build keeps the copies apart).
inline constexpr char kCumulativeMemory[] = "not enough memory";
bool cumulative_read(const Model& model, CumulInstance* out, const char** reason, long long* looked, long long* scratch,
                     long long budget, int broken = 0);

// A schedule checked from nothing: every start in its job's window, every end at most deadline, every load at most C.
// nullptr when it holds, else what fails; *makespan: max (s_i + p_i).
const char* cumulative_check(const CumulInstance& in, const std::vector<int>& start, int deadline,
                             long long* makespan = nullptr);

// The point of the model of a schedule (empty for an instance without one), and the schedule of a point whose binaries
// are all within 1e-6 of 0 or 1, with one start of each job at 1 (empty for any other).
std::vector<double> cumulative_point(const CumulInstance& in, const std::vector<int>& start);
std::vector<int> cumulative_starts(const CumulInstance& in, const std::vector<double>& x);

// The propagation at deadline H on the windows [a_i, b_i] (any within the jobs' own): false when a window is empty or a
// compulsory load is over C. The windows are those of the fixed point (or as far as it went). *work: the steps taken.
bool cumulative_propagate(const CumulInstance& in, std::vector<int>& a, std::vector<int>& b, long long* work,
                          int broken = 0);

// One deadline's search: states, the root's included, at most cap.
enum class CumulEnd {
  Excluded,  // exhausted: no schedule ends by H
  Found,     // a schedule, checked
  Capped,    // the cap on the states
  Stopped,   // the stop asked
  Refused,   // a leaf or a schedule that a check refuses (never an exclusion)
};
const char* to_string(CumulEnd end);

struct CumulSearchOptions {
  long long states = 1000000;  // of the deadline
  // Asked at the start and every kPoll states or moves; true ends the search.
  std::function<bool()> stop;
  // A known schedule for debugging (empty: none): CumulDeadline::lost names the first step that excludes it.
  std::vector<int> witness;
  int broken = 0;
  static constexpr long long kPoll = 1024;
};

struct CumulDeadline {
  CumulEnd end = CumulEnd::Excluded;
  std::vector<int> start;    // with Found
  long long states = 0, work = 0, depth = 0;
  const char* lost = nullptr;
  const char* refused = nullptr;  // with Refused
};
CumulDeadline cumulative_deadline(const CumulInstance& in, int deadline, const CumulSearchOptions& options);

// The local search at deadline H in the windows [a_i, b_i] (each within the job's own and ending by H), at most moves
// moves; seed fixes its draws. Found only with a schedule that cumulative_check accepts at H.
struct CumulPlacement {
  bool found = false, stopped = false;
  const char* refused = nullptr;  // a schedule without overload that the check refuses
  std::vector<int> start;
  long long moves = 0, work = 0;
};
CumulPlacement cumulative_place(const CumulInstance& in, int deadline, const std::vector<int>& a,
                                const std::vector<int>& b, uint64_t seed, long long moves,
                                const std::function<bool()>& stop);

// The deadlines in turn, as the switch's mode says (1, 2 or 3).
inline constexpr long long kCumulativeStates = 4000000;     // states in the whole solve
inline constexpr long long kCumulativeDeadlineStates = 1000000;
inline constexpr long long kCumulativeFirstStates = 10000;  // mode 1: of a deadline, before the local search
inline constexpr long long kCumulativeMoves = 2000000;      // local search moves in the whole solve
inline constexpr long long kCumulativeDeadlineMoves = 500000;

struct CumulRunOptions {
  int mode = 1;
  long long states = kCumulativeStates, deadline_states = kCumulativeDeadlineStates;
  long long moves = kCumulativeMoves, deadline_moves = kCumulativeDeadlineMoves;
  uint64_t seed = 0;
  std::function<bool()> stop;
  std::vector<int> witness;
  int broken = 0;
};

enum class CumulRunEnd {
  Optimal,     // a schedule at the least deadline: every one below it excluded
  Capped,      // a cap of the states, or the local search's moves used up (mode 3)
  Incumbent,   // mode 3: a schedule found, nothing proven
  Stopped,     // the stop asked
  Exhausted,   // every deadline excluded: the jobs do not fit at all (nothing is said)
  Refused,     // a check refused a schedule
};
const char* to_string(CumulRunEnd end);

struct CumulRun {
  CumulRunEnd end = CumulRunEnd::Capped;
  int lower = 0;                 // the least deadline not excluded (H_0 when none is)
  int deadline = 0;              // the deadline of the schedule, with Optimal and Incumbent
  long long makespan = 0;        // the schedule's, from its check
  std::vector<int> start;        // with Optimal and Incumbent
  long long states = 0, moves = 0, work = 0, most_states = 0;  // most_states: of one deadline
  int excluded = 0, by_root = 0, placed = 0;  // deadlines excluded (by the root's propagation alone); local search finds
  int searched = 0;              // deadlines whose search ran
  double first_point_s = -1.0;   // seconds from the start to the first schedule (-1: none)
  const char* lost = nullptr;
  const char* refused = nullptr;
};
CumulRun cumulative_run(const CumulInstance& in, const CumulRunOptions& options);

// What one solve of the caller did, for its line "Detector MILP_CUMULATIVE=m (whole solve): ..." (the fields and their
// meaning: tools/regress_report.md). constructed: a schedule's point built and checked; accepted: the answer is the
// proof's.
struct CumulativeRecord {
  int attempts = 0, early_rejects = 0, recognized = 0, constructed = 0, budget_exhausted = 0, accepted = 0, fallbacks = 0;
  double scan_s = 0.0, action_s = 0.0;
  long long work = 0, peak_scratch_bytes = 0;
};

// Counts of this process so far, every solve and thread (nothing with the switch off), for the tests. looked: solves
// that read the model; recognized; tried: those that ran the deadlines; and how they ended, one each: a proof, a cap, a
// limit or an interrupt of the solve, mode 3's point, nothing concluded (all deadlines excluded, a schedule or a point
// refused). raised: fallbacks with M's lower bound raised.
struct CumulativeCounts {
  long long looked = 0, recognized = 0, tried = 0, proven = 0, capped = 0, stopped = 0, incumbent = 0, refused = 0,
            raised = 0;
};
CumulativeCounts cumulative_counts();

// The attempt of one solve. The solve is over with an answer; without one the ordinary solve goes on, on the rest of the
// work limit (as given where nothing was searched), on the model with M's lower bound raised to lower when lower is
// set, and with point as its start when it is not empty.
struct CumulativeAttempt {
  std::optional<SolveResult> answer;
  double work_limit = -1.0;
  std::vector<double> point;
  std::optional<double> lower;
  Index makespan = -1;
};
// found: the point of the proof, with its objective, before it is the answer.
CumulativeAttempt cumulative_solve(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                   const Timer& timer, const Logger& log,
                                   const std::function<void(const std::vector<double>&, double)>& found,
                                   CumulativeRecord* record);

}  // namespace milp
