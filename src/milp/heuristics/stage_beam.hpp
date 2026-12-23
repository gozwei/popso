#pragma once
// A first incumbent for binary transition models (T-0733): states of 0/1 components in stages, one action taken in each
// stage, and a sum of the last state as the objective. A beam search over the states, ranked by how many actions they
// leave for the next stage. Primal only: it proves nothing and restricts nothing, also where it finds nothing.

#include <functional>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/heuristics/pack_repair.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_STAGE_BEAM (T-0733; 1 by default since T-0898; read once per process). 0: off, nothing is read or scanned. 1: the
// beam search. solve_plain runs it once, on the model as read, when there is no user start; the point goes to the first
// search as SearchOptions::candidate, never as its start.
int stage_beam_mode();
// Tests: mode >= 0 overrides the environment for the whole process; -1 goes back to it.
void set_stage_beam_mode(int mode);

struct StageBeamLimits {
  Index min_components = 2, max_components = 64;  // of a state
  Index min_layers = 2, max_layers = 64;          // states of a sequence, the first one included
  Index min_actions = 2, max_actions = 256;       // per stage
  Index max_rows = 65536;
  Index max_cols = 16384;
  Index max_nnz = 262144;
  int width = 32;                        // states kept per layer
  bool rank = true;                      // false (tests, measurements): the first `width` as found
  long long max_tests = 3000000;         // state-action pairs looked at, for the next states and for their ranks
  long long max_check_work = 2000000;    // of the checks of complete sequences against the model
  // The solve's limits: asked with the work of this call so far, true to give up (no point then).
  std::function<bool(long long work)> stop;
};

// What one call did. The model, all binary, with T stages and n components:
//   x[0,i] = 0 or 1                                          (equations of one column each),
//   sum_a y[t,a] = 1                                         for t < T, over the actions of stage t only,
//   x[t+1,i] - x[t,i] + sum_a d[t,i,a] y[t,a] = 0            for t < T and every i, d in {-1, 0, 1},
//   min sum_i x[T,i],
// and any number of other rows that are not equations, with integers. Every action of a stage changes the number of ones
// by the same amount, so the objective is the same for every sequence. The stages and the order of the states come from
// the equations alone, from the states that are given onwards.
struct StageBeamReport {
  bool recognised = false;       // the model has this form (else `reason` says what does not fit)
  const char* reason = nullptr;  // why there is no point (null with one)
  bool early = false;            // refused by the first pass, before any table was built
  Index components = 0, layers = 0, actions = 0, side_rows = 0;  // layers: T + 1; actions: of all stages
  Index max_actions = 0;                                         // of one stage
  Index depth = 0;                   // the last layer with a state in it
  long long expanded = 0;            // states whose actions were looked at
  long long legal = 0;               // of those pairs, the ones allowed
  long long unique = 0;              // different states, summed over the layers (the first left out)
  long long dropped = 0;             // of them, left out of the beam
  int narrowed = 0;                  // layers that lost states that way
  long long tests = 0;               // state-action pairs looked at (StageBeamLimits::max_tests)
  long long finals = 0, tried = 0;   // complete sequences (one per last state); checked against the model
  long long misses = 0;              // of them, refused by it: they miss a side row
  bool exhausted = false;            // it ended at max_tests or at max_check_work
  long long scan_work = 0, work = 0;  // recognition; everything after it (elementary steps)
  double scan_seconds = 0.0, seconds = 0.0;
  long long scratch_bytes = 0;  // the tables, at their largest
  std::vector<double> x;        // the point, in the model's columns (empty: none)
  double objective = kInf;      // the ones of its last state
  std::vector<Index> path;      // its actions' columns, by stage
};

// The constructor. Every bound and row of the point is checked against p in integers (integer_point_holds) before it is
// returned. Nothing is allocated before a first pass over the columns, the rows and the entries has found only the
// bounds, costs, sides and coefficients of this form, in numbers that fit together.
StageBeamReport stage_beam(const MipProblem& p, const StageBeamLimits& limits = {});

// Counts over the process (solve() prints the difference over a solve).
struct StageBeamCounts {
  long long scans = 0;       // models looked at
  long long early = 0;       // of them, refused before any table was built
  long long recognised = 0;  // of them, of this form
  long long exhausted = 0;   // ended at a limit of the beam
  long long expanded = 0, unique = 0, dropped = 0, tests = 0;
  long long finals = 0, misses = 0;
  long long points = 0;    // points handed to a search
  long long lost = 0;      // of them, not a point of the searched problem (candidate_fault)
  long long refused = 0;   // not taken by the search (no better than what it has)
  long long accepted = 0;
  long long scan_work = 0, work = 0;
  long long scan_ns = 0, ns = 0;
  long long scratch_bytes = 0;  // summed over the scans (a solve makes one at most)
};
StageBeamCounts stage_beam_counts();
void count_stage_beam(const StageBeamReport& r);
void count_stage_beam_candidate(CandidateOutcome o);
extern const CandidateOrigin kStageBeamOrigin;  // its point in the search's log and counts

// Tests: called with each complete point after its construction (before the check against the model) and with the point's
// image in the searched problem's columns (before candidate_fault). Not thread-safe; empty in every other run.
struct StageBeamHooks {
  std::function<void(std::vector<double>&)> constructed;
  std::function<void(std::vector<double>&)> projected;
};
StageBeamHooks& stage_beam_hooks();

}  // namespace milp
