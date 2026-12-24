#pragma once
// MILP_DICUT (T-0974; on by default): the dicut inequalities (cuts/dicut.hpp) that bind at the end of a cutting loop on
// the model as it is given, as rows of the problem that presolve reads. Presolve merges the nodes of a network (a node
// with one open way out is substituted away), and the sets that the inequalities need are then no longer there: the loop
// runs before it, on the LP relaxation of the model, with these inequalities only. MILP_DICUT=2 (T-1040, off): repeated
// equations and the lower bounds of columns that end outside are read too (DicutLoopOptions::detect).

#include <functional>
#include <vector>

#include "milp/cuts/dicut.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

struct DicutLoopOptions {
  DicutDetectOptions detect;
  DicutOptions separate;
  int max_rounds = 60;
  // Where copies or lower bounds were read (DicutNetwork::copies, bounds), so that every other model keeps its rounds.
  // tavua's root bound with 60: 29.67, with 120: 32.40, up to the work limit (154): 32.79; the optimum is 33.38.
  int max_rounds_read = 120;
  int max_rows_per_round = 1000;
  bool crash = true;            // the first LP from a basis of the problem without the switches' rows
  // Work units (core/work.hpp) of the loop, LPs included, so that it ends at the same point in every run; 0: no limit.
  // The rows of the last LP that was solved stay.
  long long max_work = 20'000'000'000;
  double min_gain = 1e-4;       // the bound's gain, relative to max(1, |bound|), below which no rows are returned
  double time_limit = kInf;     // seconds, of the loop
  std::function<bool()> stop;   // a limit of the solve
  bool keep_all = false;        // DicutLoopResult::all, for the checks
  std::function<void(int round, double bound, int added, int rows)> on_round;  // diagnostics
};

struct DicutLoopResult {
  std::vector<DicutRow> rows;  // those that bind in the last LP; none where they gain too little
  std::vector<DicutRow> all;   // every inequality found (keep_all), once per round
  Index components = 0, nodes = 0, arcs = 0, switched = 0, sinks = 0;
  Index copies = 0, bounds = 0;  // DicutNetwork::copies, bounds
  long long detect_work = 0, separate_work = 0, first_lp_work = 0, lp_work = 0, lp_iterations = 0;
  DicutStats stats;
  int rounds = 0;
  int added = 0;               // rows that the LP had at some time
  int binding = 0;             // of them, those that bind in the last one
  bool found() const { return components > 0; }
  bool exhausted = false;      // ended by its work limits, not by a limit of the solve
  long long scratch_bytes = 0; // the network, the flow graph and the rows, at their largest (without the LP)
  double bound_before = -kInf, bound_after = -kInf;
  double detect_seconds = 0.0, seconds = 0.0;
  const char* ended = "no network";
};

DicutLoopResult find_dicut_rows(const MipProblem& p, const DicutLoopOptions& opt);

// p with the rows added below its own.
MipProblem with_dicut_rows(const MipProblem& p, const std::vector<DicutRow>& rows);

// Every solve of the process so far (atomic; counts only). solve() prints the difference over a solve.
struct DicutCounts {
  long long scans = 0, networks = 0;  // models looked at; of them, with a network
  long long components = 0, nodes = 0, switched = 0, sinks = 0;
  long long with_cuts = 0, with_rows = 0, exhausted = 0;  // models: a cut found, rows added, ended by the work limits
  long long rounds = 0, flows = 0, sets = 0, cuts = 0, rows = 0;  // cuts found; rows that joined the model
  long long detect_work = 0, separate_work = 0, lp_work = 0;
  long long detect_ns = 0, ns = 0, scratch_bytes = 0;
};
DicutCounts dicut_counts();
void count_dicut(const DicutLoopResult& r);

}  // namespace milp
