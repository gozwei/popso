#pragma once
// A first incumbent for repeated blocks under common commodity ceilings (T-0739): the legal fillings of one block with a
// few positive quantities ("patterns"), and a small binary master that picks one pattern per block such that every
// ceiling is met exactly. Primal only: it proves nothing and restricts nothing. A master without a point, a limit or a
// refused point says nothing about the model.

#include <functional>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/heuristics/pack_repair.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

class Logger;
class Timer;
struct SolverParams;

// MILP_PAIRED_PATTERNS (T-0739; 1 by default since T-0898; read once per process). 0: off, nothing is read or scanned.
// 1: patterns of one to three commodities with amounts 1..D-1, the master pairs each commodity's amounts as q and D-q in
// two blocks. 2 (a control): as 1 with the amounts 1 and D-1 only. 3 (a control): patterns of up to eight commodities, the
// master asks only that each commodity's amounts sum to D. solve_plain runs it once, on the model as read, when there is
// no user start and no other constructed point; the point goes to the first search as SearchOptions::candidate.
int paired_patterns_mode();
// Tests: mode >= 0 overrides the environment for the whole process; -1 goes back to it.
void set_paired_patterns_mode(int mode);

// The form taken: minimize -sum x over nonnegative continuous quantities x (cost -1) and binary activations y (cost 0);
// rows sum_b x_bc <= D, one per commodity c, each with every quantity of c once (coefficient 1) and nothing else, the
// only rows across blocks; one row a x - b y <= 0 (a, b > 0) per quantity that names its activation; the blocks (the
// components of the other rows) identical up to a relabelling by commodity, with one quantity of each commodity.
struct PairedPatternsLimits {
  Index max_commodities = 64, max_blocks = 64;
  Index max_cols = 8192;
  Index max_rows = 65536;
  Index max_nnz = 262144;
  Index min_ceiling = 2, max_ceiling = 15;  // D
  int max_distinct_sides = 16;              // of the quantity rows with unit coefficients (the ceiling's candidates)
  long long max_trials = 5000000;           // nodes of the pattern search (commodity and amount set), all depths
  long long max_patterns = 20000;
  long long max_master_nnz = 400000;
  long long max_scratch_bytes = 64LL << 20;  // tables of the scan, the patterns and the master
  // The master's search: one thread, no sub-MIPs, no cutoff, at most this long (not in a deterministic solve, whose
  // master only the solve's deadline stops, as its sub-MIPs), this many nodes, this much LP work
  // (DualSimplex::work() units; the deterministic bound) and memory; less if the solve's limits leave less.
  double master_seconds = 5.0;
  long long master_nodes = 20000;
  long long master_work = 1000000000LL;
  long long master_mem_mb = 256;
  long long min_master_work = 100000000LL;  // less left of the solve's work: not solved
  double min_master_seconds = 0.05;         // less left of the solve's time: not solved
  // The solve's limits: asked with the work of this call so far, true to give up (no point then).
  std::function<bool(long long work)> stop;
  long long work_left = -1;  // the solve's work count left at the call (-1: no work limit); bounds the master's
};

// What one call did.
struct PairedPatternsReport {
  bool recognised = false;       // the model has this form (else `reason` says what does not fit)
  const char* reason = nullptr;  // why there is no point (null with one)
  bool early = false;            // refused by the first pass, before any table was built
  bool deficit = false;          // a repeated row cannot hold the ceilings' total: no target, nothing searched
  Index commodities = 0, blocks = 0, ceiling = 0, block_rows = 0;
  Index tight_rows = 0;  // of a block's rows, those the target fills exactly (each block at its side)
  long long trials = 0;  // nodes of the pattern search
  Index patterns = 0;
  std::vector<Index> by_size;  // patterns by their number of positive quantities (index 0 unused)
  bool searched = false;       // the pattern search ran to its end (no limit stopped it)
  bool capped = false;         // the pattern search or the master ended at a limit (no point)
  bool solved = false;         // the master was searched (once at most)
  Index master_rows = 0, master_cols = 0;
  long long master_nnz = 0, master_nodes = 0, master_work = 0;
  double master_seconds = 0.0;
  const char* master_status = "";  // the master's status (to_string), empty when not searched
  bool invalid = false;            // the point failed the check against the model
  // Recognition; the pattern search, the master's set-up and the point's check (the master's own search is master_work,
  // which that search counts on the thread's work itself).
  long long scan_work = 0, work = 0;
  double scan_seconds = 0.0, seconds = 0.0;
  long long scratch_bytes = 0;  // peak of the tables, by their sizes
  std::vector<double> x;        // the point, in the model's columns (empty: none)
  double objective = kInf;
};

// The constructor. The point is checked against p in integers (integer_point_holds) before it is returned. Nothing is
// allocated before a first pass over the columns and rows has found only the domains, costs and coefficients of this
// form. params: the solve's (time and memory limits, determinism, seed); log: the lines of the master's search at
// verbosity 3 and more.
PairedPatternsReport paired_patterns(const MipProblem& p, int mode, const SolverParams& params,
                                     const PairedPatternsLimits& limits, const Timer& timer, const Logger& log);

// Counts over the process (solve() prints the difference over a solve).
struct PairedPatternsCounts {
  long long scans = 0;       // models looked at
  long long early = 0;       // of them, refused before any table was built
  long long recognised = 0;  // of them, of this form
  long long deficits = 0;    // of them, refused by a repeated row's total (no pattern search)
  long long searched = 0;    // pattern searches run to their end
  long long masters = 0;     // masters searched
  long long failures = 0;    // masters without a point (infeasible, or none found within the limits)
  long long capped = 0;      // pattern searches or masters stopped by a limit
  long long invalid = 0;     // points that failed the check against the model
  long long points = 0;      // points handed to a search (none of the three below where presolve ends the solve)
  long long lost = 0;        // of them, not a point of the searched problem (candidate_fault)
  long long refused = 0;     // not taken by the search
  long long accepted = 0;
  long long scan_work = 0, work = 0;  // recognition; the rest, the masters' searches included
  long long scan_ns = 0, ns = 0;
  long long scratch_bytes = 0;  // the sum of the scans' peaks (one scan a solve: over a solve, its peak)
};
PairedPatternsCounts paired_patterns_counts();
void count_paired_patterns(const PairedPatternsReport& r);
extern const CandidateOrigin kPairedPatternsOrigin;  // its point in the search's log and counts

// Tests: called with the master's point (before it is mapped to the blocks) and with the point in the model's columns
// (before the check against the model). Not thread-safe; empty in every other run.
struct PairedPatternsHooks {
  std::function<void(std::vector<double>&)> master;
  std::function<void(std::vector<double>&)> constructed;
};
PairedPatternsHooks& paired_patterns_hooks();

}  // namespace milp
