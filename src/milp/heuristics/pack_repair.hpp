#pragma once
// A first incumbent for bin packing models (T-0731): best-fit decreasing, a bounded repacking of the lightest bins,
// and a matching of the packs to the model's bins. Primal only: it proves nothing and restricts nothing.

#include <functional>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_PACK_REPAIR (T-0731; 2 by default since T-0802; read once per process). 0: off, nothing is read or scanned. 1:
// the packing by best-fit decreasing, matched to the model's bins. 2: the lightest packs repacked into one fewer first
// (one bin saved at most). solve_plain runs it once, on the model as read, when there is no user start; the point goes
// to the first search as SearchOptions::candidate, never as its start.
int pack_repair_mode();
// Tests: mode >= 0 overrides the environment for the whole process; -1 goes back to it.
void set_pack_repair_mode(int mode);

struct PackRepairLimits {
  Index min_items = 2, max_items = 512;
  Index min_bins = 2, max_bins = 256;
  Index max_rows = 1024;
  Index max_cols = 65536;
  Index max_nnz = 262144;
  int max_group = 10;                  // the most packs repacked together
  long long max_expansions = 5000;     // of the repacking's depth-first search, all groups together
  long long max_match_steps = 4000000; // pack-bin pairs looked at by the matching's augmenting paths, per mapping
  // The solve's limits: asked with the work of this call so far, true to give up (no point then).
  std::function<bool(long long work)> stop;
};

// What one call did. The model: "items" are its equations sum x = 1, "bins" its unit-cost binaries y_k with one row
// sum w_j x_j - C y_k <= 0 each; every other binary costs 0 and is in one item row and one capacity row at least.
// A column with exactly one of each is a usable choice (item, bin); the others (a column that packs several items, or
// takes room in several bins) stay at 0 in the point, which says nothing about them.
struct PackRepairReport {
  bool recognised = false;       // the model has this form (else `reason` says what does not fit)
  const char* reason = nullptr;  // why there is no point (null with one)
  bool early = false;            // refused by the first pass, before any table was built
  Index items = 0, bins = 0;
  bool chain = false;  // rows y_k >= y_next through all the bins: the packs then go to the first bins of the chain
  long long capacity = 0, total_weight = 0;
  Index usable = 0, duplicates = 0, shared = 0;  // columns: usable choices, more of the same choice, the others
  Index greedy = 0;                              // packs of best-fit decreasing
  Index repaired = 0;                            // packs after the repacking (0: no improvement, or mode 1)
  int groups = 0;                                // groups of packs searched (the others do not fit by their total)
  long long expansions = 0;                      // nodes of that search with an item left to place
  bool exhausted = false;                        // it ended at max_expansions
  bool match_limited = false;                    // a matching ended at max_match_steps
  int mappings = 0, mapping_failures = 0;        // matchings tried (the repaired packs', the greedy ones'), failed
  long long edges = 0, match_steps = 0;          // of the last one: eligible pack-bin pairs; steps of all
  bool invalid = false;                          // the point failed the check against the model
  std::vector<long long> loads;                  // of the packs tried last, as packed
  long long scan_work = 0, work = 0;             // recognition; everything after it (elementary steps)
  double scan_seconds = 0.0, seconds = 0.0;
  long long scratch_bytes = 0;  // the tables, by the sizes of the model and of the matching's pairs
  std::vector<double> x;   // the point, in the model's columns (empty: none)
  double objective = kInf; // its number of open bins
};

// The constructor. Every bound and row of the point is checked against p in integers (integer_point_holds) before it is
// returned. Nothing is allocated before a first pass over the rows and columns has found only the sides, costs and
// coefficients of this form.
PackRepairReport pack_repair(const MipProblem& p, int mode, const PackRepairLimits& limits = {});

// Whether the integer point x holds p exactly, by integer arithmetic checked for overflow: every column integral and
// within its bounds, every row within its sides. False too where that cannot be told (a coefficient or finite side that
// is not an integer up to 2^40, an activity past 2^62, a problem with more than linear rows). *objective: the number
// cost^T x (false if a cost of a nonzero column is not such an integer).
bool integer_point_holds(const MipProblem& p, const std::vector<double>& x, long long* objective);

// The check of a candidate in the columns of the problem a search runs on (SearchOptions::candidate): every column
// finite and within its bounds, integer columns integral, the rows held within 1e-9 by error-free sums, and the
// objective the one the point had where it was made (a presolve reduction may move the crushed point). Null if it
// holds, else what does not.
const char* candidate_fault(const MipProblem& p, const std::vector<double>& x, double objective);

// Counts over the process (solve() prints the difference over a solve).
struct PackRepairCounts {
  long long scans = 0;       // models looked at
  long long early = 0;       // of them, refused before any table was built
  long long recognised = 0;  // of them, of this form
  long long improved = 0;    // the repacking saved a pack
  long long exhausted = 0;   // the repacking ended at its limit
  long long limited = 0;     // the repacking or a matching ended at its limit
  long long map_failures = 0;
  long long invalid = 0;  // points that failed the check against the model
  long long points = 0;   // points handed to a search
  long long lost = 0;     // of them, not a point of the searched problem (candidate_fault)
  long long refused = 0;  // not taken by the search (no better than what it has)
  long long accepted = 0;
  long long scan_work = 0, work = 0;
  long long scan_ns = 0, ns = 0;
  long long scratch_bytes = 0;  // summed over the scans (a solve makes one at most)
};
PackRepairCounts pack_repair_counts();
void count_pack_repair(const PackRepairReport& r);
enum class CandidateOutcome { Lost, Refused, Accepted };
void count_candidate(CandidateOutcome o);

// Which constructor made a search's candidate (SearchOptions::candidate_origin): its name in the log, the source of its
// incumbent in the trace, and its count of what became of the point.
struct CandidateOrigin {
  const char* title;
  const char* source;
  void (*count)(CandidateOutcome);
};
extern const CandidateOrigin kPackRepairOrigin;

// Tests: called with the point after its construction (before the check against the model) and with its image in the
// searched problem's columns (before candidate_fault). Not thread-safe; empty in every other run.
struct PackRepairHooks {
  std::function<void(std::vector<double>&)> constructed;
  std::function<void(std::vector<double>&)> projected;
};
PackRepairHooks& pack_repair_hooks();

}  // namespace milp
