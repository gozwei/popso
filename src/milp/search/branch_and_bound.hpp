#pragma once
// Parallel LP-based branch-and-bound.

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/cuts/orbit_proof.hpp"
#include "milp/heuristics/group_lns.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/face_stats.hpp"
#include "milp/search/localcut_stats.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/tmir_yield.hpp"
#include "milp/solver/soft_grid.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

struct CandidateOrigin;  // heuristics/pack_repair.hpp
struct SumRoot;          // search/sum_cols.hpp
struct ColumnSum;        // the same

// Pseudocosts handed from a search to its restart (solver.cpp): per (column, direction) entry, key
// 2 j + (dir > 0), the sum of the objective gains per unit and their count, and the same for the
// inference history (bounds propagated after the branching). In the columns of the problem the
// search solved.
struct PseudocostSnapshot {
  std::vector<double> sum, inf_sum;
  std::vector<int> cnt, inf_cnt;
  bool empty() const { return cnt.empty(); }
  // In the columns of a presolved problem: column k is column col_map[k] here (Presolver::col_map; a
  // kept column has the same values, a merged parallel column keeps the surviving column's entry).
  PseudocostSnapshot mapped(const std::vector<Index>& col_map) const {
    PseudocostSnapshot out;
    if (empty()) return out;
    const size_t n = col_map.size();
    out.sum.assign(2 * n, 0.0), out.inf_sum.assign(2 * n, 0.0);
    out.cnt.assign(2 * n, 0), out.inf_cnt.assign(2 * n, 0);
    for (size_t k = 0; k < n; ++k) {
      const size_t j = static_cast<size_t>(col_map[k]);
      if (2 * j + 1 >= cnt.size() || 2 * j + 1 >= sum.size() || 2 * j + 1 >= inf_cnt.size() || 2 * j + 1 >= inf_sum.size())
        continue;
      for (size_t d = 0; d < 2; ++d) {
        out.sum[2 * k + d] = sum[2 * j + d], out.cnt[2 * k + d] = cnt[2 * j + d];
        out.inf_sum[2 * k + d] = inf_sum[2 * j + d], out.inf_cnt[2 * k + d] = inf_cnt[2 * j + d];
      }
    }
    return out;
  }
  // Counts capped at `cap` (the reliability threshold), the averages kept: a carried entry counts as
  // reliable at most, and the new search's own observations soon outweigh it.
  PseudocostSnapshot capped(int cap) const {
    PseudocostSnapshot out = *this;
    auto cap_entries = [cap](std::vector<double>& s, std::vector<int>& c) {
      for (size_t k = 0; k < c.size() && k < s.size(); ++k) {
        if (c[k] <= cap) continue;
        s[k] *= static_cast<double>(cap) / static_cast<double>(c[k]);
        c[k] = cap;
      }
    };
    cap_entries(out.sum, out.cnt);
    cap_entries(out.inf_sum, out.inf_cnt);
    return out;
  }
};

// Default of MILP_RESTART_PC (pseudocosts carried across restarts): 0 off, 1 as history (counts capped at
// MILP_RESTART_PC_CAP, default the reliability threshold), 2 as estimates for columns without observations
// of the restarted search.
inline constexpr int kRestartPcDefault = 0;

struct MipResult {
  Status status = Status::Unknown;
  bool has_solution = false;
  double objective = kInf;  // internal (minimization) objective incl. offset
  double bound = -kInf;     // internal lower bound incl. offset
  // What OPTIMAL claims at the answer's objective (the search's claimed_tol: the gaps, the pruning margin; 1 - 1e-6
  // for an integral objective); 0 if not set. Postsolve's margins read it with MILP_OBJ_MARGIN (T-0333).
  double claimed = 0.0;
  std::vector<double> x;
  long long nodes = 0;
  long long lp_iterations = 0;
  // LP work (DualSimplex::work() units, ~1 ns each) of the root and the tree workers' LPs; opportunistic
  // searches only (the sub-MIPs' budgets, SearchOptions::work_limit).
  long long lp_work = 0;
  // Of lp_iterations: the dives (root and tree) and the root feasibility pump, and the new incumbents
  // they found (statistics of the sub-MIPs, SubMipStats).
  long long dive_iterations = 0, fp_iterations = 0;
  int dive_wins = 0, fp_runs = 0, fp_wins = 0;
  long long mem_drains = 0;  // drain phases under the memory limit (SearchOptions::mem_limit_bytes)
  long long mem_drain_exits = 0;  // drain phases left again (the memory fell below the exit threshold)
  double mem_drain_rise = 0.0;    // lower-bound rise over the finished drain phases (internal objective)
  long long mem_purged = 0;       // queued nodes purged at an improved cutoff (memory pressure)
  // Node cut pool (statistics): cuts deleted from the pool and no longer held that a stored basis held again from
  // the storing worker's LP, and warm starts that found no cut for a pool row of their basis (started cold; T-0192).
  // Both are the same in every run of a deterministic search, whatever its threads' order within a round (T-1063).
  long long pool_reheld = 0, pool_held_misses = 0;
  // The root cut loop was flat and the tree went without its dropped cuts and the cut probing's data (MILP_FLAT_ROOT);
  // conflicts and implied bounds of the cut probing that the tree had (statistics, T-1383).
  bool flat_root = false;
  long long probed_facts = 0;
  OrbitProofStats orbit_proof;  // MILP_ORBIT_PROOF (T-1418); ran is false where the search stayed out of it
  // Node tableau c-MIR separation (statistics, T-0945): its calls and their work (the separator's count), the tree
  // nodes' work (all of it, the calls' included), and the tableau rows MILP_TMIR_DENSE skipped.
  long long tmir_calls = 0, tmir_work = 0, tmir_node_work = 0, tmir_dense_rows = 0;
  TmirYieldTally tmir_yield;  // what became of those calls and their cuts (MILP_TMIR_YIELD > 0, T-1043; statistics)
  // Deterministic mode with the counted heap (SearchOptions::heap_base): the memory-limit stop came from the
  // resident-size safety net (not reproducible), not from the counted bytes.
  bool mem_resident_stop = false;
  double root_lp_work = 0.0;  // root LP iterations (incl. the cut loop) x (rows + columns)
  double root_time = 0.0;  // seconds to the end of the root node from the restart before it (else the search start)
  double root_bound = -kInf;
  bool root_lns_ran = false, root_lns_improved = false;  // root LNS rounds ran / found a better incumbent
  bool improved = false;  // the search found a better incumbent than its start (SearchOptions::start)
  int restarts = 0, tree_restarts = 0;  // restarts done in this solve (solver.cpp)
  // Root restart request: the problem with these column bounds and the extra
  // rows (root cuts, CSR) appended should be presolved and solved again.
  bool restart = false;
  bool tree_restart = false;  // the request comes from the tree (not the root)
  bool est_restart = false;   // ... from its size estimate (MILP_EST_RESTART)
  // ... from behind the first root LP (MILP_CENTRE_FIX, SearchOptions::allow_centre_fix): restart_lb and restart_ub fix the
  // columns that no point of that LP moves, and there are no cuts. status and the rest are as with sum_root below.
  bool centre_restart = false;
  FaceSampler::Counts face_samples{};  // MILP_FACE_STATS: the node samples so far (SearchOptions::face_samples too)
  LocalCutSampler::Counts localcut_samples{};  // MILP_LOCALCUT_STATS: the samples so far, earlier searches' included
  std::vector<double> restart_lb, restart_ub;
  std::vector<Index> cut_start{0}, cut_index;
  std::vector<double> cut_value, cut_lb, cut_ub;
  std::vector<double> debug_point;  // the debug point of this search (after canonicalization), for a restart
  PseudocostSnapshot pc;  // with a restart request: the pseudocosts (MILP_RESTART_PC=0: none)
  PresolveSummary presolve;  // solver.cpp: the first presolve of the problem solved
  // MILP_INT_SLACK=1 (T-0141): the best point the search refused because it holds only through its integers'
  // offsets (the rounded integers break the rows), and its objective (internal, incl. offset); empty if none.
  // In the searched problem's columns; solver.cpp checks it against the rows before presolve.
  std::vector<double> refused_x;
  double refused_objective = kInf;
  // MILP_OA_SIDE_EXACT (T-1302; a problem with a QuadRow::exact_miss only): of the LP points with integral integers that
  // the search refused because they miss the rows, the one that misses them least, and that miss (max_violation).
  std::vector<double> missed_x;
  double missed_violation = kInf;
  // solver.cpp, solve_presolved returning false after its search (the search's answer discarded, the problem to be
  // solved again without presolve): discarded is set, nodes and lp_iterations are that search's, and resolve_start is a
  // point of the problem solve_presolved was given, from that search, with its integers integral and its rows held
  // within 1e-6 (empty: none), for the re-solve to start from (T-0162).
  bool discarded = false;
  std::vector<double> resolve_start;
  // MILP_HOLDS_EXACT=2 (T-0673), with discarded: a point of that search, in the columns of the problem solve_presolved
  // was given, that only the rows' exact miss refuses (postsolve.hpp; the answer with the switch off; empty: none), and
  // the effort of that solve_presolved from its presolve on: the thread's work count and seconds. The re-solve is
  // bounded by them, and the point returned (NUMERIC) if the re-solve has no answer.
  std::vector<double> fallback;
  long long presolved_work = 0;
  double presolved_time = 0.0;
  // The search's final polish refused the exact point of its OPTIMAL answer because the answer's violations are beyond
  // their rounding (branch_and_bound.cpp, final_polish; MILP_FINAL_POLISH_EXACT): polish_refused is how far beyond (the
  // worst violation as a multiple of its rounding, > 1; 0: no such refusal), polish_x the refused point (x's integers,
  // its continuous columns re-solved at 1e-9; only with MILP_POLISH_RESOLVE=1, else empty) in the columns of x. Output
  // only; solver.cpp re-solves without presolve from it with MILP_POLISH_RESOLVE=1 (T-0358).
  double polish_refused = 0.0;
  std::vector<double> polish_x;
  // MILP_SOFT_GRID=2 (T-0734): the status OPTIMAL and the bound rest on the certificate (SearchOptions::soft_grid):
  // bound is soft_grid_value, and soft_grid_lower what the search proved without it (both incl. offset). solver.cpp
  // raises bound and soft_grid_lower where another solve of the problem proved more, and checks the returned point
  // against the three.
  bool soft_grid = false;
  double soft_grid_value = -kInf, soft_grid_lower = -kInf;
  bool refused_root_ray = false;  // the search ended at its root by SearchOptions::stop_refused_ray
  bool incumbent_refused = false;  // SearchOptions::incumbent_check refused a point (MILP_INC_ORIG)
  // MILP_SUM_COLS=2 to 4 (SearchOptions::allow_sum_cols): the search ended behind its first root LP because sums of
  // integer columns won there (4: or behind its cut loop, for the counts that won there again): the problem with them is
  // to be searched in its place, from here. Then status is Unknown, and x, objective, refused_x, bound and lp_iterations
  // are what there was by then. Else null.
  std::shared_ptr<const SumRoot> sum_root;
  bool band_ray = false;  // UNBOUNDED or INF_OR_UNBD by a ray that may gain less than the tolerance (MILP_NODE_BAND_RAY)
  bool ray_exact = false;  // solver.cpp: ... by a ray of the model itself, in exact arithmetic (MILP_UNBD_CONFIRM)
  bool ray_unsettled = false;  // solver.cpp: ... by a ray of the model that exact arithmetic could not judge for its size
  bool exact_ray = false;  // UNBOUNDED by a ray that improving_ray proved on the problem itself, products included
  // UNBOUNDED by the LP of a subproblem (every implication decided): its feasible point, where x may be another's; or empty.
  std::vector<double> claim_x;
  // The ray such an answer rests on, as the LP has it (in doubles), in the columns of the problem searched; or empty.
  std::vector<double> unbounded_ray;
  // MILP_LEVEL_CLIMB: the bound (incl. the offset) that empty objective levels have proved in this search or before it
  // (-inf: none), for the search after a restart (SearchOptions::level_floor).
  double level_floor = -kInf;
  // SearchOptions::keep_root_basis: the root LP's optimal basis, in the rows and columns of the problem searched, or from
  // solver.cpp in those of the problem that it presolved. Not set: not asked for, not kept or not to be mapped back (a
  // basis without rows and columns is one).
  std::optional<Basis> root_basis;
};

// MILP_LEVEL_CLIMB (T-1363): what a search asks SearchOptions::level_solve: a point of its problem, with the bounds and the
// extra rows of the MipResult that goes with it (as a restart request's), whose objective lies below the cutoff.
struct LevelRequest {
  double cutoff = kInf;   // incl. the offset
  long long work = 0;     // deterministic mode: at most this much work of the calling thread's count (core/work.hpp)
  double seconds = kInf;  // else: at most this long
  long long nodes = -1;   // what is left of the node limit (-1: none)
  int threads = 1;
  std::function<void()> progress;  // the asking search's progress line, if one is due
};

// Incumbent shared between concurrent (racing) searches.
struct SharedIncumbent {
  std::mutex mu;
  std::atomic<double> value{kInf};  // internal objective incl. offset
  std::vector<double> x;
};

struct SearchOptions {
  double cutoff = kInf;            // only solutions with internal objective (incl. offset) below this matter
  // The problem has the numbers of the user's model: no column shifted, folded or scaled, no reformulation, and no presolve
  // before this one (solver.cpp sets it for the first presolve only). PresolveOptions::copy_diff_last, exact_side_keep,
  // parity_infeas and near_rows need it.
  bool as_given = false;
  // The rows, columns and nonzeros of the solve's first presolved problem, the same after every restart (the size rules of
  // MILP_LP_LAZY_HARRIS and MILP_LP_PIVOT_MASK): set once by solver.cpp; a sub-MIP is a solve of its own (submip.cpp).
  // 0: no presolve.
  Index first_rows = 0;
  Index first_cols = 0;
  long long first_nnz = 0;
  bool sub_mip_heuristics = true;  // RENS/RINS; disabled inside sub-MIPs to avoid recursion
  // MILP_LOT_BOUNDS=1 (LotSizing, cuts/cut.hpp): whether the model counts as a lot-sizing one. Decided by this search where
  // it builds its cut data; a sub-MIP gets what the search that made it has decided (SubMipLimits::lot_sizing).
  LotSizing lot_sizing = LotSizing::Decide;
  bool allow_restart = false;      // may return a root restart request (MipResult::restart)
  int restarts_done = 0;           // root restarts before this search (solver.cpp)
  bool allow_tree_restart = false; // may stop the tree for a restart after many global fixings
  int tree_restarts_done = 0;      // in-tree restarts before this search
  bool allow_est_restart = false;  // may stop the tree for a restart when its size estimate is huge (once per solve)
  int est_restarts_done = 0;       // of the in-tree restarts, the estimation-driven ones
  bool restarted() const { return restarts_done + tree_restarts_done > 0; }
  FaceSampler::Counts face_samples{};  // MILP_FACE_STATS: the node samples of the searches before this one
  LocalCutSampler::Counts localcut_samples{};  // MILP_LOCALCUT_STATS: the samples of the searches before this one
  // Root restart rule (solver.cpp sets it per search): at least this share of the integer columns, and
  // at least restart_min_cols of them, newly fixed globally at the root.
  double restart_frac = 0.1;
  Index restart_min_cols = 20;
  // Restart budget, from the second root restart on (restarts_done >= 1): another one only if the
  // restarted roots so far plus this root's cost again stay within the budget: LP work (iterations x
  // (rows + columns), deterministic mode) or seconds (opportunistic mode) left of the first root's
  // (restart_work_left / restart_time_left = budget - restarted roots before this search); and only
  // if the presolve after the last restart removed at least restart_min_removed of the integer
  // columns (last_restart_removed).
  double restart_work_left = kInf, restart_time_left = kInf;
  double last_restart_removed = 1.0, restart_min_removed = 0.0;
  double restart_t0 = -1.0;  // timer when the restart before this search began (its root time counts from there)
  // Cheaper restarted roots: at most this many root cut-loop rounds (-1: no cap), and root dives /
  // RENS / root LNS only if root_heuristics (the feasibility pump and the LP sub-MIP, which run only
  // without an incumbent, stay).
  int root_cut_rounds = -1;
  bool root_heuristics = true;
  bool root_cuts = true;  // false: no root cut loop at all (sub-MIPs, MILP_SUB_CUTS)
  // Pseudocosts carried from the search before a restart (this problem's columns), counts capped.
  PseudocostSnapshot pc_init;
  std::atomic<bool>* stop_flag = nullptr;  // racing: stop when set (status Interrupted)
  SharedIncumbent* shared = nullptr;       // racing: exchange incumbents with other searches
  bool feasibility_jump = true;            // run FJ on a side thread (racing: first search only)
  // Known point (e.g. the incumbent before a restart), tried as the first incumbent. If it is
  // infeasible here (reductions may cut it off), its objective becomes the cutoff instead:
  // start_objective (with the offset) when set, the objective of `start` in this problem otherwise.
  // A caller that crushed the start through a presolve sets start_objective from the point before the
  // crush: a dual reduction may remove the point, and the crushed point's objective is then not the
  // start's (neos-3083819-nubu, deterministic, 2 threads, seed 4 on x86: the second root restart's
  // presolve crushed the incumbent 6315970 to a rejected point of objective 6307737, which became the
  // cutoff below the optimum 6307996, and 6315970 came back as optimal).
  std::vector<double> start;
  double start_objective = kInf;
  // MILP_START_CHECK: `start` is, or was before a crush, a point that a check of the caller's whole problem or a search of
  // it accepted, so its objective may bound a search that refuses its image. Set by the linear route (solve_plain), all of
  // whose starts passed prepare_start or a search. Left false, a refused start bounds nothing with the switch on.
  bool start_checked = false;
  // A restart's presolve (solver.cpp; PresolveOptions::obj_lower, obj_upper): the objective, with the offset, of the best
  // point that the searches before found, and their best bound.
  double presolve_cutoff = kInf, presolve_bound = -kInf;
  // A point a constructor of the solver made for the problem (MILP_PACK_REPAIR, MILP_PEAK_LOAD, MILP_PATTERN_BOUND, ...), in
  // this problem's columns, with the objective (incl. the offset) it had where it was made. Unlike `start` it is a guess: it
  // is offered to the search once, after the start and before the root LP, if it still holds this problem exactly
  // (candidate_fault) and keeps its objective. Otherwise it is dropped: no repair, no cutoff from its objective, nothing
  // fixed or bounded by it. For the first search of a solve only: restarts, re-solves and sub-MIPs do not get it.
  std::vector<double> candidate;
  double candidate_objective = kInf;
  const CandidateOrigin* candidate_origin = nullptr;  // who made it (null: MILP_PACK_REPAIR)
  // MILP_GROUP_LNS (T-0748): a restriction of a staged assignment model, in this problem's columns. The root's RENS step
  // spends a part of its allowance on it, once (Search::root_rens_group). For the first search of a solve only, as
  // `candidate`.
  GroupLnsPlan group_lns;
  // MILP_SUM_COLS=2 to 4 (T-1227; search/sum_cols.hpp), all set by solver.cpp only. allow_sum_cols: this search may end
  // behind its first root LP with MipResult::sum_root. sum_root: this problem is SumRoot::problem() of such a search,
  // which this one takes up from its root LP. sum_cols: the columns that are such sums, for the presolve of a restart
  // (PresolveOptions::keep_cols). defined_sums (4; T-1352): the counts, the integer columns that this problem's presolve
  // substituted out as sums of its integer columns, read when they are asked for; the seconds that may take, and the
  // work goes on the calling thread's count.
  bool allow_sum_cols = false;
  std::function<void(double seconds, std::vector<ColumnSum>* sums)> defined_sums;
  std::shared_ptr<const SumRoot> sum_root;
  std::vector<Index> sum_cols;
  // MILP_CENTRE_FIX (T-1373; search/centre_fix.hpp), both set by solver.cpp only. allow_centre_fix: this search may end
  // behind its first root LP with MipResult::centre_restart. centre_done: an earlier search of this solve did. That restart
  // is not one of restarts_done: the search behind it is the solve's first with a root node, cuts and heuristics.
  bool allow_centre_fix = false;
  bool centre_done = false;
  bool no_zerohalf = false;  // root cut loop without zero-half cuts
  bool root_lns = true;  // root LNS rounds allowed (restart: only if they improved before it)
  std::atomic<long long>* progress = nullptr;  // LP iterations of this search are added here as it goes
  long long iteration_limit = -1;  // stop (status IterationLimit) after this many LP iterations (-1: none)
  // Stop (status IterationLimit) once the root's and the tree's LPs have done this much work (DualSimplex::work()
  // units, ~1 ns each; -1: none). Checked after each node; deterministic in a single-threaded search (the sub-MIPs).
  long long work_limit = -1;
  // A sub-MIP of a deterministic search (SubMipLimits::deterministic): the clock caps of its heuristics and
  // fixed-integer re-solves are off, as in a deterministic search; the rest of the search is the opportunistic one.
  bool no_clock_caps = false;
  // SolverParams::work_limit (solver.cpp, deterministic mode): stop (status IterationLimit) once the work count
  // (core/work.hpp) of the thread running the search reaches this value (-1: none). Tested at the end of the root
  // and at the deterministic search's round barriers. Copied into restarts; sub-MIPs start from fresh options.
  long long work_stop = -1;
  int solution_limit = 0;         // stop (status Interrupted) after this many new incumbents (0: none)
  // Enforce the memory limit on the resident size of the whole process too. Off in sub-MIPs:
  // the process includes the main search, so a sub-MIP's small limit was always exceeded and
  // every sub-MIP of a large problem stopped after 2 nodes (the main search checks RSS).
  bool check_resident = true;
  long long mem_limit_bytes = -1;  // tests: memory cap in bytes instead of SolverParams::mem_limit_mb
  // Deterministic mode, MILP_DET_MEM_COUNT (default 1; 0: as before, T-0063): the counted heap (core/heap_count.hpp)
  // when the solve began; the memory limit is then tested on the counted bytes since (with check_resident; the
  // resident size only as a safety net at 1.2 times the limit). kNoHeapBase: off. Copied into restarts.
  static constexpr long long kNoHeapBase = -(1LL << 62);
  long long heap_base = kNoHeapBase;
  // MILP_FIXED_SIDE_EXACT: whether a search without presolve may fold fixed columns into the rows' sides first
  // (solver.cpp, solve_without_presolve). false: solve_plain solves again without the fold.
  bool fold_fixed = true;
  // Known optimal point in this problem's columns (debugging; MILP_DEBUG_SOL_ORIG crushed through presolve).
  std::vector<double> debug_point;
  // Symmetry-breaking rows were already considered for this problem (solver.cpp symmetry_rows).
  bool sst_done = false;
  // MILP_FOLD_INT was already considered for this problem (solver.cpp solve_int_folded).
  bool int_fold_done = false;
  // MILP_BLOCK_SPLIT: this problem is a block of a presolved one (solver/block_split.hpp), which is not split again.
  bool block_split_done = false;
  // MILP_NUMERIC_RESOLVE=2 with MILP_LP_RAY_VERIFY (T-0736, the defaults; solver.cpp sets it to search a presolved problem):
  // a root whose Unbounded claim was refused and that the recovery could not solve ends the search (NUMERIC,
  // MipResult::refused_root_ray) instead of being branched without its LP: the problem is solved again without presolve,
  // whose rounding may be what breaks the ray. Copied into restarts and racing searches, not into sub-MIPs.
  bool stop_refused_ray = false;
  // Called after each new incumbent (outside the search's locks, possibly from several threads at
  // once) with the point in this problem's columns and the current lower bound (internal, incl.
  // the offset). Deterministic mode: at the deterministic merge points. Not passed to sub-MIPs. An incumbent dropped
  // for its re-solved point (MILP_INC_BELOW_BOUND) is followed by the point taken in its place, which can be worse.
  std::function<void(const std::vector<double>& x, double bound)> on_incumbent;
  // SolverParams::offered in this problem's columns, if its key is below `key`, which it then replaces. A presolve
  // reduction may have cut it off. Not passed to sub-MIPs. Asked only where SolverParams::offered has a new key.
  std::function<bool(double& key, std::vector<double>& x)> take_offered;
  // Called for each incumbent the search accepts (under its incumbent lock, possibly from several
  // racing searches at once) with its objective in the user's sense (display_sense, offset
  // included), what found it and the timer's time: SolverParams::trace_incumbents. Copied with the
  // options into restarts and racing searches; sub-MIPs start from fresh options.
  std::function<void(double objective, const char* source, double time)> on_trace;
  // MILP_INT_SLACK_ORIG=1 (T-0161; solver.cpp sets it for the search of a presolved problem, postsolve.hpp's
  // refused_check): a point the search is about to refuse (MILP_INT_SLACK: it holds the rows only through its
  // integers' offsets) is offered here in this problem's columns. The answer is the objective (internal, incl. the
  // offset) of a point of the problem before presolve made from it (postsolved, its integers rounded, its continuous
  // columns re-solved, holding the rows within 1e-6), kInf if there is none. A presolved row can be stricter than
  // the rows it came from: substituting a column out of an equation drops that equation's tolerance, which the
  // original optimum may need. When the answer is within 1e-6 (relative) of the point's own objective, the search
  // takes the point as with the switch off. Called from several threads at once; the same answer for the same
  // point. Copied into restarts and racing searches; sub-MIPs start from fresh options.
  std::function<double(const std::vector<double>& x)> refused_check;
  // MILP_INC_ORIG (T-1021; on by default; solver.cpp sets it for the search of a presolved problem, postsolve.hpp's
  // incumbent_check): asked for every point that would become the incumbent, in this problem's columns, with its
  // objective (internal, incl. the offset): whether the problem before presolve holds it, as it is or repaired at that
  // objective. A point it refuses is no incumbent and closes no node (integral_point_closes, unsolved_branch), and goes
  // to MipResult::refused_x as the points MILP_INT_SLACK refuses do. Called from several threads at once; the same
  // answer for the same point. Copied into restarts and racing searches; sub-MIPs start from fresh options, and their
  // points are asked for when the main search is offered them. Empty: every point that this problem holds is taken.
  // better (may be null): emptied, and with MILP_INC_ORIG_TAKE=1 set, next to a yes, to a point in this problem's columns
  // with a lower objective that the problem before presolve holds, where the check has one. The search takes it in place
  // of x if this problem holds it too (Search::take_repaired).
  using IncumbentCheck = std::function<bool(const std::vector<double>& x, double objective, std::vector<double>* better)>;
  IncumbentCheck incumbent_check;
  // MILP_ANSWER_RETRY (T-0765; solver.cpp sets it for the one solve after a refused answer): an incumbent holds every row
  // and bound within 1e-6 in exact arithmetic, its integers integral (holds_exactly, search/exact_repair.hpp). A point
  // that does not is repaired (exact_repair) or not taken, so that the tree does not close on it; one that does is taken
  // although the plain sums miss. A node with every integer fixed whose LP point does not is decided by exact_repair's
  // bound: the LP's own value may be no point's. Linear models without implications only. Not copied into sub-MIPs,
  // whose points come back through the same test.
  bool answer_exact = false;
  // MILP_DUALS_BASIS (T-1387; solver.cpp sets it for an LP whose duals are asked for): MipResult::root_basis.
  bool keep_root_basis = false;
  // MILP_OA_SIDE_EXACT=2 (T-1326; solver.cpp): a node's rounds of tangents end once an incumbent has met the trivial bound,
  // and in deterministic mode the final polish's LPs stop at the work of its clock cap in default mode (1 ns a unit).
  bool oa_bounded = false;
  // Tests (T-0684): called for each node branched on after its LP, as its two children are made, with the node's id,
  // the column and the bounds assigned to the down and the up child (internal, without the offset). Called from
  // several threads at once in a search with several. Not copied into sub-MIPs.
  std::function<void(long long node, Index col, double down, double up)> on_children;
  // MILP_SOFT_GRID (T-0734; solver/soft_grid.hpp): the solve's certificate and the check of an incumbent in the model's
  // columns, asked at the checks that end the whole search (Search::soft_grid_closes). Empty with the switch off or a
  // model that has none. Copied into restarts and racing searches; sub-MIPs start from fresh options. check is called
  // from several threads at once.
  SoftGridHook soft_grid;
  // MILP_LEVEL_CLIMB (T-1363; Search::level_climb): the presolve and search of an objective level as a problem of its own.
  // solver.cpp sets it for the main search of a presolved problem with the switch on; empty: no climb. Called by the
  // search's thread (deterministic mode, at the end of a round) or by its first worker between two nodes. The answer is in
  // this problem's columns: Infeasible (no such point), a point, or a status that says nothing (a limit; an answer that
  // presolve or postsolve discarded). Not passed to sub-MIPs, racing searches or a level's own solve.
  std::function<MipResult(const MipResult& at, const LevelRequest& ask)> level_solve;
  // This search is such a level's solve, or part of one: its cutoff holds in its sub-MIPs from the start.
  bool level = false;
  std::function<void()> level_progress;  // LevelRequest::progress: printed in the short log where this search's would be
  // MipResult::level_floor of the search before a restart: this one's initial lower bound.
  double level_floor = -kInf;
};

// Root restart rule (thresholds and budget in SearchOptions, set by solver.cpp's RestartRule): the
// outcome for `newly_fixed` of the `ints` integer columns fixed globally at the root, with the root's
// cost so far (LP work = iterations x (rows + columns) in deterministic mode, seconds otherwise; the
// budget applies from the second restart on). The search decides with it at the end of the root, and
// root strong branching asks it first (MILP_RESTART_SKIP_SB): no probes in a root that restarts anyway.
struct RestartDecision {
  enum Outcome { TooFew, Refused, Restart };
  Outcome outcome = TooFew;
  Index need = 0;                 // newly fixed columns needed
  const char* refused = nullptr;  // Refused: the reason
};
RestartDecision root_restart_decision(const SearchOptions& o, bool deterministic, Index ints, Index newly_fixed,
                                      double root_work, double root_time);

// Prune evidence for the node cut pool (Search::pool_evidence re-solves a pruned node with the base rows
// only). The base LP solves of a worker may use 5% of its node LP iterations plus a floor: 5000, or 200
// with strict (MILP_POOL_EV_STRICT=1). The iteration limit of the next solve: -2 when the budget is spent
// (no solve), -1 none (the default rule checks the budget before the solve only), else (strict) what is
// left of the budget, at least 100.
long long pool_evidence_limit(long long base_iters, long long node_iters, bool strict);
// What a base LP solve says: 1 the prune needed the pool rows (the LP stays below the cutoff), 0 it did not
// (infeasible, or the cutoff reached), -1 nothing (stopped early: iteration or time limit, numerical trouble).
int pool_evidence_outcome(LpStatus st, double objective, double cutoff);

// MILP_INC_FINITE (T-0203; default 1, on; 0 restores the old behaviour; read at each call, so tests can set it):
// the search takes no incumbent, and the nonconvex solve's final check (solver.cpp, verify) keeps no solution,
// which has a value that is not finite or at the readers' infinity for bounds (1e30) or beyond, or whose objective
// is not finite; the search also refuses an objective that improves beyond -kIncumbentLimit (minimization) when
// the columns' bounds do not bound the objective (a cost on a column whose bound is open in the improving
// direction, whatever MILP_TRIVIAL_BOUND says). Nonconvex
// models with open bounds follow an improving ray by spatial branching, and the 'products' heuristic took its
// points at any magnitude: +-DBL_MAX counts as finite, so an incumbent there emptied the tree and an unbounded model
// answered OPTIMAL 1.797693134e+308 (nc_fuzz seed 9503 --open-bounds: nc160, and nc47 with MILP_INT_SLACK=2); a
// point at 5.99e307 that met the lifted rows only within MILP_INT_SLACK=3's allowance (which grows with sum |a x|)
// replaced a bounded model's optimum 8, and the final check then discarded it (nc49: NUMERIC, no point).
// A refused node LP point still closes its node, so its objective keeps limiting the bound: the search then
// answers neither OPTIMAL above it nor INFEASIBLE (NUMERIC; a model whose solutions all lie beyond the limit in an
// open improving direction). Worse objectives beyond 1e30, and any objective the bounds limit, are taken as before
// (review of T-0203: covering MILPs with costs of 1e29 answered INFEASIBLE when every objective beyond 1e30 was
// refused). On by evidence: the 240 set deterministic, off against on, no pair changed (94/94 solved; 228 runs
// identical in nodes, LP iterations and work, no objective or bound beyond 2e9: the refusals there could only have
// been of values, and none moved a run);
// the search fuzz (3 seeds x MILP_LMIP default/0) the same failures; nc_fuzz (4 seeds x 200) no mismatch, no
// OPTIMAL beyond 1e30, NUMERIC 11 -> 1.
inline constexpr double kIncumbentLimit = 1e30;
bool incumbent_finite_check();
// Whether the point x with the (minimization) objective obj is beyond those limits (whatever the switch): a value
// not finite or at kIncumbentLimit or beyond, an objective not finite, or, when open_objective (nothing bounds the
// objective from below), an objective below -kIncumbentLimit.
bool beyond_incumbent_limits(const std::vector<double>& x, double obj, bool open_objective);

// MILP_SPATIAL_RAY (T-0204; default 0, off; read when a search starts): a search with products (spatial branching,
// MipProblem::bilinear) whose new incumbent moved from the previous one along columns whose bounds are open that way,
// or improved by half the previous objective's magnitude, tests for an improving ray from it: the move on those
// columns, and each of the (at most 3) columns that moved most on its own, as d in improving_ray. One that holds ends
// the search with UNBOUNDED and the incumbent, as an unbounded root LP does. Nonconvex models with open bounds
// follow such a ray by spatial branching (the open domain cut at at + max(1, |at|): the column doubles), and their
// incumbents climbed until the time limit (nc_fuzz seed 9503 --open-bounds: nc47, nc160, nc175, nc6, nc58, nc86,
// nc32; T-0201's report).
bool spatial_ray_check();
// Whether x0 + t d is feasible in p for every large integral t and its objective falls without bound: each bound,
// row and quadratic row eventually within its sides by its value's polynomial in t (a leading coefficient within
// the rounding of its terms counts as 0; the constant within 1e-6 relative to max(1, its terms)), the objective's
// leading coefficient negative beyond its rounding, and the points at t = 1e4, 1e8 and 1e12 (over max |d|) feasible
// by max_violation_resolved with falling objectives below x0's. The product columns (Bilinear::w) are their factors'
// products and the epigraph columns (QuadRow::epigraph) their rows' values, whatever x0 and d hold there (the
// factors must be other columns, the polynomials of degree 2 at most). Integer columns: x0 within 1e-6 of an integer
// (rounded), d integral. False with implications or a quadratic objective (Q).
// after (integral): the three points come that many steps later, a step apart at least, and their objectives fall below the
// one at `after`: for a square that has to pass what is linear first. The coefficients stay those from x0: from a start far
// out the linear ones' terms hold the square's, and a real one is lost in their rounding.
bool improving_ray(const MipProblem& p, const std::vector<double>& x0, const std::vector<double>& d, double after = 0.0);

// MILP_ORB_FIX (T-0273): the searches' orbital fixings so far in this process (every search and thread, added when
// a search ends), for the tests: binaries fixed at the root (closure: those of them that root_rc_fixing fixed when
// it closed the global bounds under the root group's orbits), at nodes and in strong-branching probes, and the nodes
// pruned by an orbit with a 0 and a 1.
struct OrbitalFixingCounts {
  long long root = 0, closure = 0, node = 0, probe = 0, pruned = 0;
};
OrbitalFixingCounts orbital_fixing_counts();

// MILP_BARRIER_DIVE_OVERLAP (T-1049): the root's vector-length dives that their task left running so far in this
// process, for the tests: left (counted as the task returns), ended since, and of those the ones ended by the end of
// their search (stopped); lns: trees started beside one with the helper thread's early LNS on a second thread. Off, or
// where the switch does not act: all 0.
struct DiveOverlapCounts {
  long long left = 0, ended = 0, stopped = 0, lns = 0;
};
DiveOverlapCounts dive_overlap_counts();

// MILP_ROOT_TREE_EARLY (T-1249; 2 by default): the roots so far in this process that went on without their last
// heuristics, for the tests: tasks (one task of the first phase was left), rounds (the LNS rounds); ended: their
// heuristics' thread joined since, and of those the ones told to end where no tree started (stopped). Off, or where the
// switch does not act: all 0.
struct TreeEarlyCounts {
  long long tasks = 0, rounds = 0, ended = 0, stopped = 0;
};
TreeEarlyCounts tree_early_counts();

// MILP_LEVEL_CLIMB (T-1363): the climbs so far in this process (every search), for the tests. due: roots at whose end a
// climb was worth it; left: of those, given up when its time came (the tree had moved the bound itself, or the fixings no
// longer sufficed); climbs; solves: levels solved as problems of their own. What came of the levels asked: empty (proved by
// a solve, or by propagation alone), points (taken), refused (a point the search did not take), stopped (nothing learned),
// overtaken (empty, but another worker's point at the level came first: not used); raised: how often the bound rose.
// given_up: searches whose climbs MILP_LEVEL_CLIMB=2 ended, more of them having learned nothing than something (T-1403).
struct LevelClimbCounts {
  long long due = 0, left = 0, climbs = 0, solves = 0;
  long long empty = 0, points = 0, refused = 0, stopped = 0, overtaken = 0, raised = 0, given_up = 0;
};
LevelClimbCounts level_climb_counts();

// MILP_ACCEPT_EXACT (T-0547): the points the incumbent acceptance's exact row miss and the rows' rounding allowance
// (MILP_INT_SLACK's) judge differently so far in this process (every search and thread, counted as they happen;
// nothing is counted with the switch off), by the point judged: x_in (the point as found), its rounded point, a
// repair LP's point. refused: within the allowance and not by the exact miss; taken: the other way round.
// nodes (T-0663): the nodes given up on an integral LP point refused that way (no children, their bound lost);
// splits: those decided as without the switch, within a worker's budget (MILP_ACCEPT_EXACT_SPLITS).
// verdicts (T-0855, MILP_ACCEPT_EXACT_FIXED): the fixed-integer LPs found infeasible by the exact miss that the rounding
// allowance leaves without a verdict.
struct AcceptExactCounts {
  long long refused[3] = {0, 0, 0}, taken[3] = {0, 0, 0};
  long long nodes = 0, splits = 0, verdicts = 0;
};
AcceptExactCounts accept_exact_counts();

// MILP_FIXED_LP_SAFE (T-0698, after T-0694's M3; 2 by default since T-0723; read when a search starts): a node with
// every integer fixed whose LP was solved once more from scratch (linear models; every pure LP whose first optimum
// its safe bound did not confirm ends there) closes only at such an LP's safe bound: it reaches the cutoff, or the
// point's objective within what OPTIMAL claims (the final bound is then the safe bound where that lies below the pruning
// margin). Else the point is kept, the node's bound stays open at the best safe bound, and the search cannot end
// OPTIMAL above it (NUMERIC). The safe bound is DualSimplex::safe_objective's, strict but
// for dual infeasibilities within the tolerance on infinite sides, which it charges by an estimate: T-0694's case 2
// stays open at -0.00048827, its optimum -0.00051117.
// =2 (T-0848): also a node with every integer fixed whose integral LP point misses the model and is repaired by such an
// LP (MILP_INT_CLOSE_EXACT): it closes on the repaired point only where that LP proved it, by the same rule; else it
// goes on to the leaf above.
bool fixed_lp_safe_enabled();
int fixed_lp_safe_level();
// The nodes it judged so far in this process (every search and thread, sub-MIPs included, counted as they happen;
// nothing with the switch off): leaves: with a point the model takes (or one that reaches the cutoff over the model's
// bounds); second: those closed after the first such LP proved nothing; refused: those given up. With refused at 0
// and second at 0 every node closed where it closes without the switch (the final bound may be lower, as above).
// repaired (=2): repaired points judged before a node closed on one; repaired_open: those whose LP did not prove them.
// point, refined: MILP_FIXED_LP_POINT's, of the nodes closed.
struct FixedLpSafeCounts {
  long long leaves = 0, second = 0, refused = 0, repaired = 0, repaired_open = 0, point = 0, refined = 0;
};
FixedLpSafeCounts fixed_lp_safe_counts();
// MILP_FIXED_LP_POINT (T-0816; on by default since T-0723; read when a search starts; nothing without
// MILP_FIXED_LP_SAFE): two more ways for such a node to close, tried only where it would not.
//   refined: the bound of the LP's duals beyond double precision (DualSimplex::refined_bound), where the safe bound
//   proves less: at costs of 2^40 the duals are no doubles and the safe bound is -inf beside the exact optimum.
//   point: the point's objective summed error-free, where the plain sum, rounded, lies beyond the bound. The incumbent
//   then takes that value, so that the final bound is not the rounded one.
bool fixed_lp_point_enabled();

// MILP_ROUND_MISS (T-0890; 0, off by default; read when a search starts): a node (not the root) with fractional
// candidates is branched first on an integer inside the integrality tolerance whose rounding breaks a model row by more
// than 1e-6; where that integer lies past its node bound instead, the node's LP is solved again, cold (see
// Search::round_miss_ in branch_and_bound.cpp). branches, resolves: those so far in this process (every search and
// thread, sub-MIPs included; nothing with the switch off).
bool round_miss_enabled();
struct RoundMissCounts {
  long long branches = 0;
  long long resolves = 0;
};
RoundMissCounts round_miss_counts();

// MILP_NODE_BAND_RAY (T-0984; on by default since T-0993; read when a search starts): a search that branches on a node
// with children without a bound, as its LP is optimal without a proven one (MILP_LP_REFUSED_BOUND: an open column's
// reduced cost lies inside the dual tolerance) or gave none (it failed), asks once whether the problem has an improving
// ray, however little it gains, and ends UNBOUNDED with one; without, NUMERIC after 100 nodes of the first kind, if one
// path has split the same integer column 100 times on its open side and the LP lets it go on far beyond
// (Search::band_ray_judge and endless_split in branch_and_bound.cpp). A search with no node left open keeps its answer.
// nodes, sub_nodes: such nodes so far in this process, of the main searches (failed: of the second kind) and of the
// sub-MIPs, whatever the switch; asked, rays, stops: the searches that asked, had a ray, ended NUMERIC; work: the cones'.
bool node_band_ray_enabled();
struct NodeBandRayCounts {
  long long nodes = 0, failed = 0, sub_nodes = 0, asked = 0, rays = 0, stops = 0, work = 0;
};
NodeBandRayCounts node_band_ray_counts();

// MILP_SAFE_CONTOBJ (simplex.hpp, T-0776; on by default since T-0896): what the closing margin of a continuous
// objective did to integral LP points so far in this process (every search and thread, sub-MIPs included, counted as they happen;
// nothing with the switch off). points: node LPs whose integral optimum was taken but whose safe bound fell short of
// the cutoff by the margin alone, so that the node was solved once more from scratch instead of closed; splits: those
// where the second LP's did too and an integer column's domain was split; leaves: nodes with every integer fixed that
// closed on an LP whose safe bound leaves more below the point than OPTIMAL claims (MILP_FIXED_LP_SAFE gives them up).
struct ContObjCounts {
  long long points = 0, splits = 0, leaves = 0;
};
ContObjCounts contobj_counts();

// MILP_NODE_LP_CAP (T-0513; on by default since T-0591): the node LPs stopped so far in this process (every search
// and thread, sub-MIPs included, counted as they happen) at the relative cap (rel) and at a deterministic tree task's
// share of the work left (det), the nodes requeued after a stop and those branched without their LP after a second
// one, and the repair LPs stopped at the work left. A search's summary line prints the difference over the search.
// below: the points below the proven bound refused because their re-solve (MILP_INC_BELOW_BOUND) was such a repair LP
// stopped at the work left (the search's MILP_INC_BELOW_BOUND line counts them).
// polish: the final polishes stopped at their work allowance (MILP_FINAL_POLISH_WORK; their LPs count in repair too).
struct NodeLpCapCounts {
  long long rel = 0, det = 0, requeued = 0, unsolved = 0, repair = 0, below = 0, polish = 0;
};
NodeLpCapCounts node_lp_cap_counts();
// Tests: MILP_NODE_LP_CAP (rel: the cap's multiple of the root LP's work, 0 off) and MILP_NODE_LP_CAP_MIN (min: the
// cap's floor in work units) for the whole process, read when a search's tree starts; a value < 0 returns to the
// environment's (or the default's).
void set_node_lp_cap(double rel, double min);

// Incumbents that contradict a verdict the search proved (T-0589; counts only, the search's path does not depend on
// them): the main searches that ended so far in this process (a restart's search is one more; sub-MIPs are not
// counted, nor searches without an integer column), and of those the ones
//   root        whose incumbent is below the bound proven for the whole problem (MILP_INC_BELOW_BOUND's: the root LP's
//               safe bound, the root's bound, the tree's at its end) by more than the claimed tolerance;
//   tree        that took a point below the open nodes' least bound, or after the last node closed, by more than it
//               (below the cutoff of that moment too: pruned nodes promise nothing above it);
//   infeasible  that have an incumbent although the root LP over the problem's own column bounds was proven infeasible
//               (within: on a Farkas ray that proves nothing within the primal tolerance, MILP_FARKAS_TOL);
//   optimal     with any of the three that answered OPTIMAL.
// solve() prints the difference over the solve.
// With MILP_ROOT_CONTRADICT: of the searches with a contradiction that would have answered OPTIMAL, unbounded those
// that answered UNBOUNDED on a proven ray (unbounded_inc: a ray between incumbents, the rest the re-solved root LP's),
// numeric those that answered NUMERIC with nothing proven, numeric_lp_optimal those NUMERIC whose re-solved root LP
// read Optimal (the root is not reopened). The bound contradictions count there only beyond the gap tolerance by
// 1e-5 relative more; root, tree and optimal above keep their own test.
struct ContradictCounts {
  long long searches = 0, root = 0, tree = 0, infeasible = 0, within = 0, optimal = 0;
  long long unbounded = 0, unbounded_inc = 0, numeric = 0, numeric_lp_optimal = 0;
};
ContradictCounts contradict_counts();
// MILP_ROOT_CONTRADICT (T-0589; default 1 since T-0659, 0 as before; read once): a main search that would answer
// OPTIMAL although its root LP over the problem's own bounds was proven infeasible, or with an incumbent below the
// bound proven for the whole problem (tested only with MILP_INC_BELOW_BOUND on, its default) or a point taken below
// the tree's bound by more than the gap tolerance and 1e-5 relative, does not: it tests
// the rays between its incumbents and then re-solves the root LP by the primal simplex from the incumbent; a ray that
// improving_ray proves from the incumbent answers UNBOUNDED with it (unbounded within the primal tolerance, as the
// incumbent is feasible within it: the answer of the model relaxed by the tolerance), anything else NUMERIC with it.
bool root_contradict_enabled();

// MILP_START_CHECK (T-1357; on by default since T-1389, 0: off; read per call): the objective of a start that the search
// refuses is a cutoff only for a start whose maker vouches for it (SearchOptions::start_checked). Without the switch it is
// one for every start, also for a point that no check ever saw: on models with products or quadratic rows the user's start
// as given, and the point of the spatial search's own fix-and-solve. Such a cutoff below the optimum prunes the whole
// model: INFEASIBLE.
// The user's start of a quadratic model is measured before the routes divide as well (solver/start.hpp).
bool start_check_enabled();

// MILP_POLISH_POOL (T-0804; on by default since T-0938, 0 switches it off; read when a search starts): where the final
// polish takes its polished point, an earlier incumbent of the search that is better by more than the pruning margin and
// as feasible (no more violation, or, with other integers, at most 1e-9) is taken instead. The search itself is the same;
// only its result changes, and with a restart's result the start of the restarted search.
bool polish_pool_enabled();
// What it did so far in this process (every main search; sub-MIPs are not polished): the results that are an earlier
// incumbent, answers (an answer, or a restarted search's result) and restarts (the start handed to a restart), and of
// both those that had left the solution pool (kept: the last exact incumbent pushed out of its 10). solve() prints the
// difference over the solve.
struct PolishPoolCounts {
  long long answers = 0, restarts = 0, kept = 0;
};
PolishPoolCounts polish_pool_counts();

// MILP_SB_ABS_BOUND (T-0684; default 1 since T-0722, 0 as before; read when a search starts): a strong-branching probe
// solved to optimality hands on its child's safe bound z as the LP gave it. The children of the branching and the
// root's bound, max(parent, min(z_down, z_up)) over the candidates, take z; the gain max(z - obj, 0) over the parent's
// LP objective obj only ranks the candidates. At 0 the bound is rebuilt as obj + gain, which a large obj rounds:
// min -2^-8 x - 2^48 y with both integer choices forcing y = 0 has the children's bounds 0 and -2^-8, both rebuilt as
// 0, and answered OPTIMAL 0 (with presolve, cuts and heuristics off; since v0.17.1, whose error-free safe bound
// confirms such an obj). A probe stopped at its iteration limit gives a score and no bound, in both forms.
// With z the bound no longer needs obj: a child whose z lies between the parent's bound and obj is lifted to z
// (MILP_CUT_ROWTOL=128, where obj + 0 lifts nothing).
bool sb_abs_bound_enabled();
// What the switch decides, so far in this process (every search and thread, a restart's and the sub-MIPs' included;
// counted with the switch on or off, the other form computed beside the one used): children made by a branching whose
// bound can rest on a probe (the root's, MILP_SB_BOUNDS's), of those the ones whose two forms are different numbers
// (moved), differ by more than 1e-9 (sb_bounds_differ: differ) and differ so with parent plus gain the higher (above:
// off, a bound nothing proves); root: roots that one form of the root's bound closes and the other does not.
struct SbAbsCounts {
  long long children = 0, moved = 0, differ = 0, above = 0, root = 0;
};
SbAbsCounts sb_abs_counts();

// The root's neighbourhood searches near the root bound (T-0950; all off by default, read once per process):
//  - MILP_ROOT_LNS_SKIP_GAP = g (default 0.005, the skip as before): the root LNS rounds (RINS and mutation after the
//    dives and RENS) are skipped when the incumbent is within g x max(1, |incumbent|) of the root LP bound. Any other
//    value also skips them when the gap is closed by the solve's own tolerances (gap_closed_at); 0: only then.
//    neos-1171448: RENS reaches -307.5, 0.49% from the bound -309, and the rounds that find -309 in 0.03 s never ran.
//  - MILP_ROOT_RENS_SKIP_GAP = g (default 0.005): the same for RENS after the cut loop with the loop's record
//    (MILP_CUTLOOP_HEUR=2), which skips it at the rounds' gap.
//  - MILP_ROOT_LNS_FIRST = 2: with an incumbent at the start of the root heuristics, one LNS round runs before the
//    dives and the sub-MIPs; if it closes the gap the root heuristics end there, otherwise the dives and RENS run as
//    before (neos-960392: the FJ helper's mutation stream that finds its optimum runs while the root does) and the
//    usual rounds follow, the first of them counted as done (a failed first round is followed by the retry round).
//    1 (gozwei/popso#4, v0.9): every round before the dives, again after them only if they improved the incumbent.
// root_lns_enabled: one of them is set to a value other than its default. root_lns_counts: what they changed so far
// in this process (every search and thread, restarts and sub-MIPs included; counted with the switches on only):
// rounds that ran inside the 0.005 skip (lns_inside, of them lns_inside_won improved the incumbent) and rounds
// skipped outside it (lns_outside); RENS likewise (rens_inside, rens_inside_found with a point below its cutoff,
// rens_outside); MILP_ROOT_LNS_FIRST=2's rounds before the dives (first_rounds, first_won improved the incumbent,
// first_closed then closed the gap and ended the root heuristics).
bool root_lns_enabled();
double root_lns_skip_gap();
double root_rens_skip_gap();
int root_lns_first_mode();
struct RootLnsCounts {
  long long lns_inside = 0, lns_inside_won = 0, lns_outside = 0;
  long long rens_inside = 0, rens_inside_found = 0, rens_outside = 0;
  long long first_rounds = 0, first_won = 0, first_closed = 0;
};
RootLnsCounts root_lns_counts();

// MILP_RINS_FIXSET (T-1109; default 0: off; read once per process): the root's first RINS is skipped when it would fix
// exactly the integers of the RENS that has just finished with a point (RinsFixset in heuristics/submip.hpp).
// rins_fixset_counts: so far in this process (every search, restarts included; zero with the switch off): calls of the
// root heuristics whose RENS left a set (candidates), first RINS calls compared with one, and of those the skipped.
bool rins_fixset_enabled();
struct RinsFixsetCounts {
  long long candidates = 0, compared = 0, skipped = 0;
};
RinsFixsetCounts rins_fixset_counts();

// MILP_INC_DIVE_PACE (T-1121; 0 to 3, default 3, 0: off; read once per process): one root dive instead of four where
// the root has a point as its dives are set up, and with 1 and 2 a credit that keeps the tree's first sub-MIP from
// coming later for it (root_dive_pace.hpp). inc_dive_pace_counts: so far in this process (every search, restarts
// included; zero with the switch off): roots with one dive, dives that left a credit, and the first sub-MIPs (in
// deterministic mode of each virtual worker) that started before the interval test would have let them without it.
int inc_dive_pace();
struct IncDivePaceCounts {
  long long roots = 0, credits = 0, early = 0;
};
IncDivePaceCounts inc_dive_pace_counts();

// MILP_LNS_BRANCH_FIRST (T-1214; default 1 since T-1246, 0: off; read at each search): default mode with several
// threads, a tree sub-MIP runs after its node's branching instead of before it (Search::run_sub_after).
// lns_branch_first_counts: so far in this process (every search; zero with the switch off): such calls, nodes that
// queued both children first, and trees that ended while such a sub-MIP ran and stopped it (MILP_LNS_END_STOP).
struct LnsBranchFirstCounts {
  long long calls = 0, queued = 0, ended = 0;
};
LnsBranchFirstCounts lns_branch_first_counts();

// MILP_LNS_POOR=<share> (T-1294; default 0: off; read at each search): while the incumbent is far from the bound the
// tree's sub-MIPs may use that share of the work, and a call goes on with further neighbourhoods (lns_poor.hpp).
// lns_poor_counts: so far in this process (every search; zero with the switch off): such calls, and the further
// neighbourhoods they tried.
struct LnsPoorCounts {
  long long calls = 0, more = 0;
};
LnsPoorCounts lns_poor_counts();

// MILP_BRANCH_NET (T-1310; on by default since T-1317, 0: off; read at each search): where a few integer columns, once
// they have values, leave the other ones a network, those few are branched on first (branch_net.hpp).
// branch_net_counts: so far in this process (zero with the switch off): main searches that used the order, restarts
// included, and the branching choices that left out fractional columns of the network.
struct BranchNetCounts {
  long long searches = 0, choices = 0;
};
BranchNetCounts branch_net_counts();

// MILP_OA_LP_BACKUP (T-1128; default 0: off; read at each root): at a root without an incumbent in a model whose
// quadratic rows are all cones, the LP-guided sub-MIP waits for the other root heuristics and runs only if none of
// their points was accepted (lp_backup.hpp). lp_backup_counts: so far in this process (every search; zero with the
// switch off): sub-MIPs held back, those run after the others, those of them whose point was accepted, and those
// dropped because the search was over or its time or work spent. held back - run - dropped: not needed.
bool lp_backup_enabled();
struct LpBackupCounts {
  long long deferred = 0, rescues = 0, accepted = 0, no_budget = 0;
};
LpBackupCounts lp_backup_counts();

// MILP_OA_STALL (T-1124; default 1; 0: off; read when a search starts): the tangent rounds at a node's integral point end
// after three re-solves in a row that left the LP where it was (oa_stall.hpp). oa_stall_counts: so far in this process
// (restarts included; zero with the switch off), for the main searches and apart from them the sub-MIPs' (_sub): the
// re-solves that left an integral point in place, the nodes whose rounds ended for it, and the rounds that
// MILP_OA_INT_ROUNDS still allowed there (the most that can have been avoided: without the switch the point may move or
// the tangents run out before the limit).
bool oa_stall_enabled();
struct OaStallCounts {
  long long repeats = 0, repeats_sub = 0;
  long long exits = 0, exits_sub = 0;
  long long avoided = 0, avoided_sub = 0;
};
OaStallCounts oa_stall_counts();

// MILP_PIVOT_OUT_STOP (T-1184; default 1; 0: off): a node's own rows are pivoted out of the LP's basis only until a limit
// of the solve. pivot_out_counts: so far in this process (restarts and sub-MIPs included; zero with the switch off), the
// nodes that did it, the rows that left, and the nodes stopped at a limit.
struct PivotOutCounts {
  long long calls = 0, rows = 0, stops = 0;
};
PivotOutCounts pivot_out_counts();

// MILP_OA_HONEST (T-1142; default 1; 0: off; read when a search starts): in a model whose quadratic rows are all cones, a
// new incumbent and an integral point that would close its node are judged at the optimum of their fixed integers, not at
// what a violation within the model check's 1e-6 is worth (fixed_optima.hpp). oa_honest_counts: so far in this process
// (restarts included; zero with this switch and MILP_OA_LEAF_PROOF off), for the main searches and for the sub-MIPs: the
// assignments solved for, those without a usable optimum (their points are judged as without the switch), the times an
// assignment was known already, the points replaced, and the node LPs that got the tangents at such an optimum. An
// optimum's value is proven
// by the LP over the tangents (T-1174): conic, those whose point is the conic method's; rounds, those that took more
// tangents than the first solve's (the rest: the LP's own point at once). unproven: of `failed`, those with a point
// within the tolerance whose value has no proof.
bool oa_honest_enabled();
struct OaHonestCounts {
  struct Of {
    long long solves = 0, failed = 0, known = 0, replaced = 0, nodes = 0;
    long long conic = 0, rounds = 0, unproven = 0;
  };
  Of main, sub;
};
OaHonestCounts oa_honest_counts();

// MILP_OA_LEAF_PROOF (T-1175; default 1; 0: off; read when a search starts): in a model whose quadratic rows are all cones, a
// leaf with every integer fixed does not close on a point of the conic method, which is known to hold and not to be the
// optimum of these integers. It closes on their optimum with a proof of its value, or on what is proven for them alone
// (fixed_optima.hpp); else it is given up at that bound. oa_leaf_proof_counts: so far in this process (restarts included;
// zero with the switch off), for the main searches and for the sub-MIPs: the times such a point was to close a leaf (a leaf
// left open comes back up to three times), those closed at a proven optimum, those closed because no point with these
// integers is better than the cutoff, and the leaves given up. The solves count in oa_honest_counts too.
bool oa_leaf_proof_enabled();
struct OaLeafProofCounts {
  struct Of {
    long long asked = 0, optimum = 0, bound = 0, given_up = 0;
  };
  Of main, sub;
};
OaLeafProofCounts oa_leaf_proof_counts();

// MILP_INT_ROW_SIDE (T-0386; default 0, off; read when a search starts): the search reads an integral row's side
// with the row's tolerance. In a row whose columns are all integers and whose coefficients are all integral, every
// integer point's activity is an integer, and the search accepts a point that meets the row within kIntRowSideTol
// (1e-6 absolute, the model check of accepted points). A side b within that tolerance of an integer k therefore
// admits exactly the integer points that k admits, whichever side of k it lies on: a x <= k + d and a x <= k - d
// (0 < d <= 1e-6) both admit the activities up to k, a x >= k - d and a x >= k + d those from k. Read exactly, as
// the LP and the separators do, b = k - d (an upper side) or k + d (a lower side, or an equation) admits no point at
// activity k: knapsack covers (cover.cpp) complement on it and cut such points off. Scaled fuzz divisor 3000001
// #9566: presolve left c2 + 2 c3 + 3 c4 + 4 c5 + 5 c6 + 6 c7 = 6.0000001192092896 (2^-23 off 6, one ulp of a side at
// 6.7e8 before a shift), integer columns; the cover separator complemented its lower side to the capacity
// 14.99999988 instead of 15 and cut the optimum (activity 6): 2.000000318 for 0 at one thread and in deterministic
// mode (v0.16.1 too), the presolved model alone the same without presolve. With the switch on, the search runs on a
// copy of the problem with each such side set to k (round_integral_row_sides), so the LP and every separator,
// propagator and closure read it at k; the points the search accepts there meet the old side within d. Sides within
// the tolerance of no integer stay as they are: the exact reading admits the same integer points as the tolerance
// reading there (an upper side k + f, 1e-6 < f < 1 - 1e-6, admits activities up to k either way), and an equation
// on such a side has no integer point either way.
bool int_row_side();
constexpr double kIntRowSideTol = 1e-6;
// The sides of p's integral rows (integer columns only, integral coefficients, at least one nonzero entry, no
// lifted terms) that lie within tol of an integer but not on it, set to that integer in *out (a copy of p, written
// only when a side moves; out may be null to count). Returns how many sides moved (an equation's two sides count
// two).
Index round_integral_row_sides(const MipProblem& p, double tol, MipProblem* out);

MipResult branch_and_bound(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                           const SearchOptions& opts = {});

// MILP_INC_BELOW_BOUND (T-0399; T-0419): the search's test of a point below the proven bound, for a point from
// outside the search (solve(): a user's start better than the search's answer). x is a feasible point of p with the
// objective obj, bound the bound proved (both internal, incl. the offset). False: x was only tolerance-feasible (its
// re-solve over its integers is not below the bound, at a loss x's violations explain) and the bound stands; x and
// obj are as they were. True: x is as good as before, or not below the bound; where the re-solve is still below it,
// x and obj are the re-solved point's, as the search takes it. Always true, at no cost, with the switch off
// (MILP_INC_BELOW_BOUND=0; on by default since T-0574).
bool below_bound_point_holds(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                             double bound, std::vector<double>& x, double& obj);

}  // namespace milp
