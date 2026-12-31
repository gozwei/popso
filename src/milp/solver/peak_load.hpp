#pragma once
// MILP_PEAK_LOAD (T-0738; 4 by default since T-1304; 0, off: nothing is read or scanned): models that place every job once
// and pay for the peak of the load.
//
//   min h,  sum_j x_ij = 1 for every job i,  sum_{(i,j) on row t} w_i x_ij - h <= 0 for every resource row t,  x binary.
//
// A placement j of job i lies on the rows S_ij and puts the job's demand w_i, a positive integer, on each of them.
//
// The bound (modes 1, 2 and 4). mu_t >= 0 are integer weights of the resource rows, M their sum, q_i = min_j mu(S_ij), d a
// positive integer, a_i = floor(w_i / d) and K(C) the largest sum of a_i over a set of jobs whose demands sum to C at most.
// If some point has every load at most C, the jobs on a row have a profit of K(C) at most, and the weighted sum over the
// rows gives sum_i a_i q_i <= M K(C). Where that fails, every point has a load above C, and the loads are integers: h >= C + 1.
// Everything in it is an integer far from the end of 64 bits (the caps below), and the weights may be any: those used here
// are rounded duals of the LP relaxation, hints that can only make the bound weaker, never wrong.
//
// The point (modes 2, 3 and 4). For models whose placements are intervals of rows in the model's order: the jobs in a random
// order that prefers large demands, each at its first place from the left or from the right where it fits under a height. A
// point is a guess for the search (SearchOptions::candidate), and that none was found says nothing.

#include <functional>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/heuristics/pack_repair.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// 1: the bound. 2: the bound and the point. 3: the point alone (for measurements). 4: as 2 where the proven bound is above
// the LP relaxation's value rounded up (peak_load_rounded_lp), else, and without an LP value, the model is left as it is:
// no bound, no placement tried, no point (T-1295). Read once per process.
int peak_load_mode();
// Tests: mode >= 0 overrides the environment for the whole process; -1 goes back to it.
void set_peak_load_mode(int mode);

// MILP_DEBUG_PEAK_LOAD, for the control of the exact tests only (tests/test_peak_load.cpp, tools/adversary.sh peak): the
// proof with one step broken. 1: equality taken for a violation; 2: q_i from the job's first placement alone; 3: K of the
// capacity C - 1; 4: M without its largest weight.
int peak_load_break();
void set_peak_load_break(int step);  // as set_peak_load_mode

struct PeakLoadLimits {
  static constexpr Index kMaxJobs = 64, kMaxRows = 256;
  static constexpr long long kMaxDemand = 1 << 16, kMaxWeight = 1 << 20;  // no peak above 2^22: integer_point_holds
  static constexpr int kMaxDivisor = 32;
  Index max_cols = 65536;
  Index max_nnz = 1 << 20;
  long long max_capacity = 1 << 16;       // of the knapsack's table
  long long max_steps = 20000000;         // of the knapsacks, all divisors together
  long long lp_work = 200000000;          // the LP relaxation
  int max_attempts = 10000;               // of the placement, per height
  int max_heights = 24;
  long long max_height_visits = 10000000; // rows and placements looked at, per height
  long long max_visits = 30000000;        // and in all
  double time_limit = kInf;               // seconds for the LP relaxation
  // The solve's limits: asked with the work of this call so far (the LP's apart), true to give up.
  std::function<bool(long long work)> stop;
};

// The recognised model.
struct PeakLoadInstance {
  Index height = -1;                   // the column h
  Index rows = 0;                      // resource rows, in the model's order
  std::vector<Index> row;              // their rows of the model
  std::vector<long long> demand;       // per job
  std::vector<Index> job_start;        // the placements of job i: job_start[i] .. job_start[i + 1]
  std::vector<Index> column;           // per placement: its column
  std::vector<Index> support_start;    // per placement: its rows in support, increasing
  std::vector<Index> support;          // resource rows, 0 .. rows - 1
  Index jobs() const { return static_cast<Index>(demand.size()); }
  long long total_demand() const;
  long long largest_demand() const;
};

// Null if p has this form, else what does not fit. Columns fixed to 0 are left out of it. *work: entries looked at.
// Nothing is allocated before the whole form is confirmed.
const char* peak_load_read(const MipProblem& p, const PeakLoadLimits& limits, PeakLoadInstance* out, long long* work);

// The two sides of the necessary condition for loads of at most `capacity`, by a knapsack of its own. reason: why there are
// none (a weight below 0 or above kMaxWeight, weights without a sum, a capacity beyond the limit).
struct PeakLoadSides {
  long long need = 0;    // sum_i a_i q_i
  long long weight = 0;  // M
  long long most = 0;    // K(capacity)
  const char* reason = nullptr;
  bool violated() const { return !reason && need > weight * most; }
};
PeakLoadSides peak_load_sides(const PeakLoadInstance& in, const std::vector<long long>& weights, long long capacity,
                              int divisor, const PeakLoadLimits& limits = {});

// The best bound of these weights (several vectors) over the divisors 1 .. kMaxDivisor and the capacities up to
// `capacity`; at least the largest demand, which every point has on some row.
struct PeakLoadProof {
  long long bound = 0;    // h >= bound (0: no proof)
  int divisor = 0;        // 0: the largest demand
  int prices = -1;        // the index of the weights used
  long long capacity = 0; // the C refuted: bound - 1
  PeakLoadSides sides;
  long long steps = 0;
  bool capped = false;  // divisors left out at max_steps
  const char* reason = nullptr;
};
PeakLoadProof peak_load_prove(const PeakLoadInstance& in, const std::vector<std::vector<long long>>& weights,
                              long long capacity, const PeakLoadLimits& limits = {}, int broken = 0);

// The placement under a height: one placement per job (an index into column), empty if none was found.
struct PeakLoadPlacement {
  std::vector<Index> choice;
  long long peak = 0;       // the largest load
  long long height = 0;     // the last height tried
  int heights = 0;          // tried
  long long attempts = 0, visits = 0;
  bool capped = false;      // a limit on the attempts, the heights or the visits ended it
  const char* reason = nullptr;
};
// Heights from `height` on: one attempt after another, then the height plus 1, 2, 4, ... more.
PeakLoadPlacement peak_load_place(const PeakLoadInstance& in, long long height, unsigned seed,
                                  const PeakLoadLimits& limits = {});

// The least integer peak the LP relaxation's value allows, a value up to 1e-6 above an integer taken for that integer. What
// mode 4 holds a proven bound against: only a bound above it says more than the LP. 0: a value beyond 1e15, of no use (a
// peak is 1 at least).
long long peak_load_rounded_lp(double lp_value);

struct PeakLoadReport {
  bool recognised = false;
  const char* reason = nullptr;  // what does not fit (not recognised)
  Index jobs = 0, rows = 0, placements = 0;
  Index height = -1;
  long long total_demand = 0;
  bool lp_ok = false;
  double lp_value = 0.0;
  long long lp_iterations = 0;
  bool tried_bound = false, tried_point = false;
  bool held_back = false;   // mode 4: the model is left as it is; proof has what was proven, if there was an LP value
  PeakLoadProof proof;
  long long bound = 0;      // the proof's: h >= bound holds at every point of the model (0: none, or held back)
  PeakLoadPlacement placed; // without its choice
  bool invalid = false;     // the point failed the check against the model
  bool contradiction = false;  // the point holds the model and lies below the proof's bound: neither is returned
  std::vector<double> x;    // the point in the model's columns (empty: none)
  double objective = kInf;
  long long scan_work = 0, work = 0, lp_work = 0;
  double scan_seconds = 0.0, lp_seconds = 0.0, proof_seconds = 0.0, place_seconds = 0.0;
  long long scratch_bytes = 0;  // the tables, without the LP's
};

// All of it on p: the bound in modes 1, 2 and 4, the point in modes 2, 3 and 4 if `point`. A point is checked against every
// bound and row of p in integers before it is returned. p is not changed. The LP's work goes on this thread's count by
// itself; the caller adds scan_work and work.
PeakLoadReport peak_load(const MipProblem& p, int mode, bool point, unsigned seed, long long work_stop,
                         const PeakLoadLimits& limits = {});

// Counts over the process (solve() prints the difference over a solve).
struct PeakLoadCounts {
  long long scans = 0, recognised = 0;
  long long bounds = 0;       // models whose h got a higher lower bound
  long long points = 0;       // points handed to a search
  long long misses = 0;       // the placement was tried and found none
  long long capped = 0;       // models on which a budget ended the proof or the placement
  long long invalid = 0;
  long long used = 0;         // models with a bound or a point taken
  long long lost = 0, refused = 0, accepted = 0;  // of the points, as in PackRepairCounts
  long long attempts = 0, visits = 0, steps = 0;
  long long scan_work = 0, work = 0, lp_work = 0;
  long long scan_ns = 0, ns = 0;
  long long scratch_bytes = 0;  // summed over the scans (a solve makes one at most)
};
PeakLoadCounts peak_load_counts();
void count_peak_load(const PeakLoadReport& r, bool raised);
extern const CandidateOrigin kPeakLoadOrigin;  // its points in the search's log and counts

}  // namespace milp
