#pragma once
// Large-neighbourhood heuristics that solve a restricted copy of the problem
// with a small branch-and-bound (no recursive sub-MIPs).

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "milp/lp/simplex.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// The options of a nested presolve: a sub-MIP's (solve_sub_mip) and lp_rens' check of its fixings
// (sub_mip_presolve_infeasible). They are the top-level presolve's (`parent`, PresolveOptions::from_env() at the
// call sites, as solver.cpp's), so that a switch set either way reaches every presolve that its default reaches,
// with the nested overrides in the function body, one line each with its reason (T-0289: the nested presolves
// were built from the struct's defaults, so a flipped default acted in them although the arm measured with the
// switch set by environment never had it there, and the switch set to its old value did not turn it off there).
// The callers set stop and time_limit afterwards.
PresolveOptions sub_mip_presolve_options(const PresolveOptions& parent);

// Presolve with sub_mip_presolve_options(PresolveOptions::from_env()) proves p restricted to [lb, ub] infeasible
// (lp_rens' check of a fixing; false for problems presolve does not handle: logical implications, nonlinear).
bool sub_mip_presolve_infeasible(const MipProblem& p, const std::vector<double>& lb, const std::vector<double>& ub);

// Outcome of the sub-MIPs solved by one heuristic call (accumulated over retries).
struct SubMipStats {
  int solves = 0;              // sub-MIPs actually solved (0: neighbourhood rejected)
  bool exhausted = false;      // last sub-MIP finished (optimal or infeasible): neighbourhood too small
  long long lp_iterations = 0, nodes = 0;
  long long lp_work = 0;  // LP work of the sub-MIPs and of lp_rens's dives (DualSimplex::work() units, ~1 ns)
  long long dive_iterations = 0, fp_iterations = 0;  // of lp_iterations: the sub-MIPs' dives and pumps
  int dive_wins = 0, fp_runs = 0, fp_wins = 0;       // their new incumbents in the sub-MIPs; pumps run
  Index fixed = 0, ints = 0;  // integer variables fixed / total in the last sub-MIP
  int presolve_infeasible = 0;  // of solves: proven infeasible by the sub-MIP's presolve (statistics; tests)
};

// The integer columns a neighbourhood fixes, with their values: (j, lb[j]) where lb[j] == ub[j], by column (so two
// sets compare whatever order fixed them; the values compare as numbers, -0.0 == 0.0). Columns fixed in p itself count.
using FixedInts = std::vector<std::pair<Index, double>>;
FixedInts fixed_ints(const MipProblem& p, const std::vector<double>& lb, const std::vector<double>& ub);

// A sub-MIP that is not solved when it fixes exactly the integers of *set (SubMipLimits::fixed_check).
struct FixedIntsCheck {
  const FixedInts* set = nullptr;
  bool compared = false;  // a sub-MIP reached the comparison
  bool matched = false;   // it fixed the same integers at the same values: not solved
};

struct SubMipLimits {
  long long node_limit = 500;
  double time_limit = 5.0;  // seconds
  double min_fixed_fraction = 0.3;  // skip if fewer integer variables are fixed
  SubMipStats* stats = nullptr;     // optional output
  std::atomic<bool>* stop = nullptr;           // optional: abort when set (result: whatever was found)
  std::atomic<long long>* progress = nullptr;  // optional: LP iterations so far are added here
  long long iteration_limit = -1;  // LP iterations per sub-MIP solve (-1: none); deterministic, unlike time
  // LP work per call (DualSimplex::work() units, ~1 ns each; -1: none): the deterministic counterpart of
  // time_limit (lp_rens: shared by its dives and sub-MIPs).
  long long work_limit = -1;
  // The caller is a deterministic search: the sub-MIP's own heuristics have no clock caps either
  // (SearchOptions::no_clock_caps; their iteration budgets bound them, as in the caller). The sub-MIP itself stays
  // an opportunistic search otherwise. T-0055: dano3_5's root RENS sub-MIP pumps 2.5 s against a 10 s cap, which
  // binds on a machine four times slower and changes the run's work count. lp_rens: with a work or iteration
  // limit, its attempts do not split the time left either (T-0072).
  bool deterministic = false;
  // MILP_LOT_BOUNDS=1: the search that makes the sub-MIP counts its model as a lot-sizing one, so the sub-MIP does too,
  // whatever its own columns say (SearchOptions::lot_sizing). false: it does not either, nor where no search has decided.
  bool lot_sizing = false;
  int mem_limit_mb = 256;          // search memory cap of the sub-MIP
  // lp_rens only: DomainPropagator::shared_rows of its problem, if the caller holds them (a row copy of its own
  // otherwise: 12 bytes per nonzero).
  std::shared_ptr<const SparseMatrix> prop_rows;
  int solution_limit = 0;          // stop after this many incumbents of the sub-MIP (0: none)
  // rens only: no retry with fewer fixings after a sub-MIP that searched (more than one node) or hit a limit;
  // one that was infeasible at once is still retried. The retries are meant for a neighbourhood without a
  // feasible point (air05: 5842 of 6103 fixed is infeasible at node 0, the retry with 4087 fixed finds the
  // root's best point); under an incumbent's cutoff a sub-MIP that searched and found nothing mostly means
  // "nothing better here", and the retries widen it up to the time limit (roll3000, cutoff 13132 from the cut
  // loop: 511 of 731 fixed infeasible after 9 nodes in 0.17 s, 357 fixed infeasible in 0.21 s, 204 fixed 2.36 s
  // to the time limit; with the helper's 16410 as the cutoff the first sub-MIP finds 13215 in 0.29 s).
  bool retry_empty_only = false;
  // Fixing neighbourhoods searched before: the sub-MIP's integer bounds are hashed into *fingerprint, and
  // one whose hash is in *skip is not solved (no solve counted). Only for neighbourhoods of p itself with
  // a cutoff that does not grow (an exhausted one holds no better point later either).
  std::uint64_t* fingerprint = nullptr;
  const std::vector<std::uint64_t>* skip = nullptr;
  // MILP_RINS_FIXSET (RinsFixset): each sub-MIP's fixed integers, the last one's stay in *fixed_out; and a sub-MIP
  // that fixes exactly fixed_check->set is not solved (a miss, no solve counted). Unlike the fingerprint's boxes, the
  // free columns' bounds may differ: a miss by this check says nothing about the neighbourhood.
  FixedInts* fixed_out = nullptr;
  FixedIntsCheck* fixed_check = nullptr;
  const char* label = nullptr;  // diagnostics: the caller's name for the line of sub_mip_debug_point
  const std::vector<double>* debug_redcost = nullptr;  // diagnostics (rins): reduced costs at its LP point
};

// MILP_RINS_FIXSET=1 (T-1109; default 0: off): the root's first RINS (round 0 of the LNS rounds) is not solved when a
// RENS that found a point and finished its last sub-MIP fixed exactly the same integers at the same values. RINS then
// searches mostly what RENS has just searched (n5-3: 23 nodes for the point RENS had found).
// A scheduling bet and nothing more: RENS holds the free general integers at floor/ceil, RINS does not, and a sub-MIP
// ends at a gap of 1e-3, so the skipped RINS could still have found a point. No bound, infeasibility, fixing or
// pruning may be derived from a match.
// One object per call of the root heuristics, so nothing outlives the call. The RENS task calls record() and
// finished(), publish() follows the join of its batch, and only then the LNS rounds read the set with check().
class RinsFixset {
 public:
  explicit RinsFixset(bool on) : on_(on) {}
  // Before rens(): lim records what each of its attempts fixes, the last attempt's staying.
  void record(SubMipLimits& lim);
  // After rens() with its result and statistics: keeps the last attempt's set if it found a point and finished.
  void finished(bool found, const SubMipStats& ss);
  // After the join of the batch RENS ran in. Returns whether there is a set to compare with.
  bool publish();
  // Before the rins() of an LNS round: lim skips it on a match (round 0 with a published set only).
  void check(SubMipLimits& lim, int round, FixedIntsCheck& c) const;

 private:
  bool on_;
  FixedInts attempt_, kept_, published_;
};

// Diagnostics (MILP_DEBUG_SOL): with a known optimal point of p set, every sub-MIP over p whose cutoff the point
// beats prints to stderr whether its bounds contain the point (how many integer / continuous bounds exclude
// it), what it fixed and how it ended. Returns the previous pointer (nullptr: off).
const std::vector<double>* sub_mip_debug_point(const std::vector<double>* x);

// MILP_SUBMIP_REPAIR (T-1292; 1 by default since T-1304, 0: off; read per call): a sub-MIP's point that misses its
// problem by more than 1e-6 once it is postsolved is repaired before it is given up, as postsolve_result repairs the
// main search's answer. First in the sub-MIP's reduced problem: the integers are fixed and the continuous columns solved
// again at 1e-9 (polish_point), and the point is kept if its postsolved form then holds within 1e-6. (The search does so
// for an integral node LP's point, not for a heuristic's, and a sub-MIP has no final polish.) If it does not, the same LP
// in the sub-MIP's unreduced problem at 1e-6, for a miss that the postsolve itself makes. transportmoment lost the only
// two points of its run (9.0e-6 and 7.4e-6 off) and ended without one. The LPs may take what is left of the sub-MIP's work
// or time limit; there is none after a limit has ended the sub-MIP, and the caller's stop flag and the thread's work stop
// end them at once. Nothing is accepted on the repair's word: the callers check the point as any other.
bool sub_mip_repair_enabled();
struct SubMipRepairCounts {
  long long off = 0;        // points more than 1e-6 off after their postsolve, with the switch on
  long long reduced = 0;    // of them, kept after the LP in the reduced problem
  long long unreduced = 0;  // ... after the LP in the unreduced problem (the others are dropped)
  long long late = 0;       // dropped without an LP: a limit had ended the sub-MIP
  long long work = 0;       // of the LPs
};
SubMipRepairCounts sub_mip_repair_counts();  // process-wide; solve() prints the solve's with the switch on

// Solves p restricted to column bounds [lb, ub]. Returns true if a solution
// with internal objective (incl. offset) below `cutoff` was found.
bool solve_sub_mip(const MipProblem& p, const std::vector<double>& lb, const std::vector<double>& ub, double cutoff,
                   const SubMipLimits& limits, std::vector<double>& sol);

// RENS: fix integers that are integral in the LP solution, restrict the rest to floor/ceil.
// With `redcost` given, an infeasible sub-MIP is retried fixing fewer variables
// (keeping those with the largest |reduced cost| fixed).
bool rens(const MipProblem& p, const double* lp_x, double cutoff, const SubMipLimits& limits,
          std::vector<double>& sol, const std::vector<double>* redcost = nullptr);

// Root-LP sub-MIP (RENS with LP-checked, relaxed fixing; as HiGHS' RENS): starting from the solved
// LP `root` (its columns = p's), fix integer columns at their integral LP values in batches, most
// certain first (largest |reduced cost|, then the longest columns), propagate, and re-solve the LP
// after each batch; a batch that makes the LP infeasible (or reach the cutoff) is undone and split,
// a single such column is left free. When no integral column is left, the least fractional one is
// rounded (a dive). Stops at `target` of the free integer columns fixed, then solves the sub-MIP on
// the remaining domain. Retries (up to `attempts` sub-MIPs, sharing the limits): fewer fixings when
// the sub-MIP was infeasible (exhausted), more when it hit its limits without a solution.
struct LpRensStats {
  int attempts = 0;           // sub-MIPs solved
  long long dive_iterations = 0;  // LP iterations of the fixing dives
  double last_rate = 0.0;     // fixing rate of the last sub-MIP
  int presolve_rejects = 0;   // fixing batches undone because presolve proved them infeasible
  bool stopped_blind = false;  // stop_blind ended the retries (below)
  int checks = 0;             // presolve checks made of a dive's fixings
  long long check_work = 0;   // the Work they counted
  // MILP_LP_RENS_LATE (below): checks left to the end of their dive, attempts done again with them, and the LP iterations
  // of the dives that were done again (not in dive_iterations, which sizes the budgets).
  int postponed = 0, again = 0;
  long long again_iterations = 0;
  std::function<void()> after_dive;  // called at the end of each dive (tests: a stop or a time limit that falls there)
};
// The checks (MILP_LP_RENS_NO_PRESOLVE=1: none): after each batch that the LP accepts, a copy of the restricted problem is
// presolved with light probing, at most 40 times a call, and a batch that this proves infeasible is undone like one that
// the LP refuses. On neos-1122047 they take half of the run's instructions and refuse nothing.
//
// MILP_LP_RENS_LATE (T-1428; 0, the default: off; read per call). 1: an attempt's dive first runs without the checks, and
// its final fixings are judged once: by the sub-MIP's own presolve where it has one, else by one check. Only if they are
// judged infeasible is the attempt done again from the root LP, with each check where it falls due: it is then the
// attempt of 0. So is the first one otherwise, as a rule: the bounds of a dive only tighten, so each box that it passed
// through holds the final one, and what presolve accepts at the end it would have accepted on the way (presolve is not
// monotone, so this is no proof; what it can change is which fixings a heuristic tries, no bound and no answer).
// - A check left out counts towards the 40, so the same batches are judged in the attempt done again.
// - The LP iterations and the work of a dive that is done again are counted (again_iterations; SubMipStats::lp_work and
//   the thread's count), but they use up no budget of this call or of later ones: the second dive has the limits that the
//   dive of 0 has. The clock sees both, and so does a work limit of the whole search: what follows the root's heuristics
//   has that much less left (misc07: 18,053 nodes against 18,046, by the limits of the level climb's questions).
// - The thread's work stop (work::StopScope; for the root's task the share of its lane in what the search may still do,
//   with a work limit in deterministic mode) is moved when an attempt is done again, by what the late one used and to the
//   end of the call: it can be passed by the work of the late dives done again and their judgements, and by no more. With
//   MILP_PRESOLVE_DEADLINE=2 a check obeys that stop and refuses nothing once it is reached: on misc07, in a question of
//   the level climb, the second dive made 34 checks without this, the dive of 0 makes 36.
// - No attempt is done again once the call has been stopped or its time or the thread's work stop has run out.
// `stop_blind`: no further attempt after a first sub-MIP that was exhausted (infeasible, or nothing below
// the cutoff): the dive's LP accepted fixings that are infeasible together, so it gives no signal and
// other rates are blind guesses (enlight_hard: first sub-MIP infeasible after 1-5 nodes, then 3 more
// down to rate 0.07 while the root waited 1 s; where the sub-MIP finds the first incumbent -- binkar10_1,
// cbs-cta, piperout-08, fiball -- the first attempt succeeds).
bool lp_rens(const MipProblem& p, const DualSimplex& root, double cutoff, const SubMipLimits& limits,
             std::vector<double>& sol, double target = 0.7, int attempts = 3, LpRensStats* out = nullptr,
             bool stop_blind = false);

// RINS: fix integers on which the LP solution and the incumbent agree. If that fixes less
// than `target_fixed` of the integers, more are fixed at their incumbent values, those
// whose LP value is closest to the incumbent first. If it fixes more than `max_fixed` of them
// (the agreement alone leaves too small a neighbourhood: nexp-150-20-8-5 95%, every sub-MIP solved
// in presolve), a random subset (`seed`) of the agreeing ones is left free down to that rate.
bool rins(const MipProblem& p, const double* lp_x, const std::vector<double>& incumbent, double cutoff,
          const SubMipLimits& limits, std::vector<double>& sol, double target_fixed = 0.0, double max_fixed = 1.0,
          unsigned seed = 0);

// Repair: fix the integers of an infeasible point x except those in its violated
// rows and in rows sharing variables with them (at most about half of the integers stay free).
bool repair(const MipProblem& p, const std::vector<double>& x, double cutoff, const SubMipLimits& limits,
            std::vector<double>& sol);

// Mutation: fix a random `fix_fraction` of the integer variables (that are not
// fixed already) to their incumbent values.
bool mutation(const MipProblem& p, const std::vector<double>& incumbent, double fix_fraction, unsigned seed,
              double cutoff, const SubMipLimits& limits, std::vector<double>& sol);

// Graph-induced mutation (GINS, SCIP 4.0; the generic fixing order of adaptive LNS, Hendel, MPC 14
// (2022)): leave free the 1 - `fix_fraction` of the (not fixed) integer variables closest to a random
// integer variable (`seed`) in the variable-row graph (breadth first, rows in index order; rows with
// more than `max_row` entries are not followed, a new random start is taken when the reachable part
// is used up), fix the others at their incumbent values.
bool graph_mutation(const MipProblem& p, const std::vector<double>& incumbent, double fix_fraction, unsigned seed,
                    double cutoff, const SubMipLimits& limits, std::vector<double>& sol, Index max_row = 0);

// Crossover: fix the integer variables on which all the given feasible points agree (their
// common value); the others keep their bounds. Needs at least two points.
bool crossover(const MipProblem& p, const std::vector<const std::vector<double>*>& points, double cutoff,
               const SubMipLimits& limits, std::vector<double>& sol);

}  // namespace milp
