#pragma once
// Root cutting-plane loop: repeatedly solves the LP, separates violated
// valid inequalities and appends them as rows to the LP.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

struct RltStage;  // CutLoopOptions::in_stage

struct CutLoopStats {
  int rounds = 0;
  int cuts_added = 0;
  int cuts_carried = 0;     // MILP_CUT_ROWTOL=64 (counting only): of cuts_added, those with Cut::tol > 0
  double max_carry = 0.0;   // and their largest tol
  double bound_before = -kInf;  // LP objective (without offset) before cuts
  double bound_after = -kInf;
  // The rounds' LP re-solves: dual simplex iterations and wall-clock seconds.
  long long resolve_iterations = 0;
  double resolve_time = 0.0;
  double initial_lp_time = 0.0;  // the loop's first LP solve
  bool initial_infeasible = false;  // the first LP solve ended Infeasible (the loop then returns at once)
  bool cut_off = false;  // a round's LP ended Infeasible or CutoffReached (bound_after is that of the round before)
  double sep_time = 0.0;         // all separators, wall-clock seconds
  long long global_fixed = 0;  // columns fixed by CutLoopOptions::fix_fn
  SepaCounts sepa;             // the separators' counts (Separator::add_counts)

  // The loop left the LP as it was: none of its rows is in it (`rows_left`), the bound did not move, and no LP of the
  // loop was infeasible or cut off (the cuts then prove something, whatever the bound says; MILP_FLAT_ROOT).
  bool flat(Index rows_left) const {
    return rows_left == 0 && !initial_infeasible && !cut_off &&
           bound_after <= bound_before + 1e-9 * std::max(1.0, std::abs(bound_before));
  }
};

// MILP_CUTLOOP_FRESH (T-0642; on by default since T-0647, 0: off): the loop's gap test and its reduced-cost fixing (MILP_CUTLOOP_RCFIX)
// read the LP's safe dual bound. Once slack cut rows have left the LP it has no factor of its basis, so no duals
// (DualSimplex::row_duals gives zeros, T-0640), and the bound is useless: the rounds go on with the gap closed
// (comp07-2idx: 9-12 rounds instead of 4-6). On, the basis is factorized first; a singular one leaves the gap open,
// the fixing undone and the basis as it is. Off: bit for bit the program before T-0642.
bool cutloop_fresh_enabled();
// Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
void set_cutloop_fresh(int mode);
// Statistics of the whole process, sub-MIPs and restarts included (nothing is counted with the switch off; where
// tests and fixings are 0 with it on, the solve is the one without it).
struct CutLoopFreshCounts {
  long long tests = 0, closed = 0;  // gap tests without a current factor, and those that then closed the gap
  long long fixings = 0;            // reduced-cost fixings that met one
  long long singular = 0;           // of tests and fixings, those whose basis was singular
};
CutLoopFreshCounts cutloop_fresh_counts();
// MILP_CUT_OFF_KEEP (T-1338; on by default since T-1389, 0: off). Off, a loop drops its rows when they did not move the
// bound, also when its last round left the LP infeasible (or cut off): the bound is that of the round before, and with a
// zero objective it never moves. The rows that prove the node infeasible are then gone and the tree has to find the proof
// again. On, they stay as long as the LP at the end of the loop is still infeasible or cut off with them.
// Statistics of the whole process, sub-MIPs and restarts included, also with the switch off.
struct CutOffKeepCounts {
  long long loops = 0;  // loops that ended so with the bound unmoved: where 0, the solve is the same on and off
  long long roots = 0;  // of them, those of a main search's root or restarted root
  long long kept = 0;   // of the loops, those whose rows stayed (0 with the switch off)
};
CutOffKeepCounts cut_off_keep_counts();
// The RLT stage (MILP_RLT=3 and 4, CutLoopOptions::rlt_stage) over the whole process, every cut loop that runs it (the
// main search's roots and restarted roots; sub-MIPs never do): stages that asked the RLT separator, those kept, and the
// seconds and work units of those undone. An undone stage leaves the loop as without it (T-0635), so where kept is 0
// the solve is the one without the stage.
struct RltStageCounts {
  long long tried = 0, kept = 0;
  long long extended = 0, in_vain = 0;  // rlt_budget: stages whose probe showed the sign, and those of them undone
  double undone_seconds = 0.0;
  long long undone_work = 0;
  double undone_share = 0.0;  // the largest work of one undone stage as a share of its root's (of the process so far)
};
RltStageCounts rlt_stage_counts();
bool rlt_stage_enabled();  // MILP_RLT=3 or 4

bool cuts_disabled();  // MILP_NO_CUTS, below

// `lp` holds the problem `p` (possibly with rows appended beyond p's rows).
// On return the LP contains the problem rows followed by the kept cuts.
// `cutoff` is the current incumbent value (without offset) or +inf.
// The loop does nothing when the environment variable MILP_NO_CUTS is set to a
// non-empty value other than "0" (cuts_disabled(), read on every call).
// `data` (optional): shared separator data built for p; probing results are added to it.
// `sub_mip`: the search is a sub-MIP heuristic (no zero-half cuts: they made RENS sub-MIPs on set
// packing slower without helping the heuristics).
// `dropped` (optional): receives the cuts removed from the LP for slack (globally valid; seed of
// the node cut pool).
// `cutoff_fn` (optional): the current cutoff for reduced-cost fixing in the LP between rounds.
// `max_rounds` >= 0: at most this many rounds (no cheap extra rounds; restarted roots).
// `gap_closed` (optional): true when an LP bound closes the gap to the current incumbent; no further
// round then (MILP_CUT_GAP_STOP=0: ignored).
// `lp_checkpoint` (optional): CutLoopOptions::initial_checkpoint, every `checkpoint_every` iterations.
// `threads`: CutLoopOptions::threads.
// `fix_fn` (optional): CutLoopOptions::fix_fn.
// `time_share` false: no share of the time left (CutLoopOptions::time_share), only the time limit (deterministic
// mode, where a share that binds on a slower machine changes the counts).
// `obj_integral`: CutLoopOptions::obj_integral (the cheap rounds' gap stop, MILP_CHEAP_GAP; `cutoff_fn` is its cutoff).
// `debug_point` (optional): CutLoopOptions::debug_point.
// `first_root`: CutLoopOptions::first_root.
// `obj_step`: CutLoopOptions::obj_step.
// `probe_threads` (optional): CutLoopOptions::probe_threads, used with MILP_CUT_PROBE_PAR and not in a sub-MIP.
// `restart_root`: CutLoopOptions::restart_root.
CutLoopStats root_cut_loop(const MipProblem& p, DualSimplex& lp, const SolverParams& params, const Logger& log,
                           const Timer& timer, double cutoff, CutData* data = nullptr, bool sub_mip = false,
                           std::vector<Cut>* dropped = nullptr,
                           const std::function<void(const DualSimplex&)>& on_lp = {},
                           const std::atomic<bool>* stop = nullptr,
                           const std::function<double()>& cutoff_fn = {}, int max_rounds = -1,
                           const std::function<bool(double)>& gap_closed = {}, long long prior_iterations = 0,
                           const std::function<bool(long long)>& lp_checkpoint = {}, long long checkpoint_every = 0,
                           int threads = 1,
                           const std::function<Index(std::vector<double>&, std::vector<double>&, std::vector<Index>&)>&
                               fix_fn = {},
                           bool time_share = true, bool obj_integral = false,
                           const std::vector<double>* debug_point = nullptr, bool first_root = false,
                           double obj_step = 1.0, const std::function<int()>& probe_threads = {},
                           const bool* quit = nullptr, long long prior_work = 0, bool restart_root = false);

// MILP_ROOT_METRIC=1 (diagnostics, off; read once per process): "ROOTMETRIC" lines at level 1 for the main search's
// first root cut loop: after its initial LP, after each round and at its end (before the RLT stage) the LP's objective
// and the safe bound of its duals, both as the user sees the objective and in full precision, with the work count, and
// the work count at the end of the root node. With MILP_MIR_RETRY also which of its cuts MILP_CANCEL_AGG's separator
// finds at the same point, and the cuts that the selection takes without them. The search is the one without it.
bool root_metric_enabled();

struct CutLoopOptions {
  int max_rounds = 30;
  int stall_rounds = 3;          // stop if the bound improved less than stall_rel over this many rounds
  double stall_rel = 1e-3;
  int degenerate_rounds = 12;    // extra rounds while the bound is flat on a dual degenerate LP
  // > 0: the flat extra rounds also stop once the loop (after the initial solve) took this multiple of the
  // initial solve's time (at least 1 s). Wall clock, so the root cut loop sets it in opportunistic mode only.
  double flat_time_factor = 0.0;
  // > 0: the same cap in work units instead of time, in both modes (flat_time_factor is then ignored): the
  // loop's work after the initial solve (LP iterations x (rows + columns) plus an estimate of the
  // separation, see cut_loop.cpp) up to max(flat_work_min, flat_work_factor x the initial solve's work).
  double flat_work_factor = 0.0;
  double flat_work_min = 2e8;
  // The loop's work counts the separators' own work counts (Separator::work()) instead of an estimate.
  bool sepa_work = true;
  // A plateau (rounds without bound change after the bound moved) ends the cheap rounds once its work
  // exceeds the flat rounds' cap (flat_work_factor x the initial solve's work, at least flat_work_min).
  bool plateau_work = true;
  // A separator none of whose cuts was selected skips the next 2^(k-1) - 1 rounds after the k-th such call
  // in a row (called every round again once a cut of it is selected). Only calls with at least backoff_work
  // work count (Separator::work(), at least a pass over the problem's matrix; 1e7 is ~10 ms): cheap calls are
  // not worth skipping, and skipping them changes the cuts of small models where cuts pay off (at 2e5, mc11's
  // ~1 ms network cut calls backed off: tree 10-22 s -> 33-36 s on 2 seeds; rococoC10-001000 lost a late
  // bound jump of its Gomory cuts).
  bool backoff = true;
  double backoff_work = 1e7;
  // Cheap rounds: while the loop's LP iterations stay below max(cheap_work x the initial solve's, 20000),
  // up to max_rounds_cheap rounds as long as the bound moved >= cheap_rel (relative) over the last 20.
  // (and at least cheap_min_rounds: the bound often stays flat for a few rounds first).
  // On LPs that are mostly not dual degenerate, only while the last 10 rounds gave at least cheap_recent of the
  // total bound gain: long flat tails there mostly add rows that slow the tree (mik-250-20-75-4).
  int max_rounds_cheap = 200;
  // > 0: the cheap rounds (those after max_rounds) also stop once their work (LP and separation, the loop's
  // work count) exceeds this multiple of the work of the rounds before them. Their LP iterations may be
  // cheap while the separation is not (app1-1: c-MIR ~60 ms per round, 200 rounds, bound -9.6 -> -8.5 over
  // the last 160).
  double cheap_sep_factor = 0.0;
  // > 0 (MILP_CHEAP_GAP: 0.02 by default since T-0583, set where the search builds these options, cut_loop.cpp;
  // 0 here: off; T-0278): with an incumbent (cheap_gap_cutoff_fn finite), the cheap rounds also stop
  // once the last cheap_gap_rounds rounds raised the bound by less than this share of the gap left to the cutoff
  // (cutoff - bound). app1-1: the optimum is known at 0.4 s, and its 200 cheap rounds of ~20 ms each (c-MIR) close
  // 0.1 to 3% of the gap per 20 rounds after round 40 to 70. neos-3381206-awhea's long cheap tail closes 6% to 60%
  // of it per 20 rounds (2% to 7% against a poor incumbent) and is what lifts its bound past 452 (optimum 453).
  // cheap_gap_step (MILP_CHEAP_GAP_STEP, default on) with obj_integral: the rounds go on while the gain of the last
  // cheap_gap_rounds rounds would carry the bound past the next integer (the step a pruning test can use).
  double cheap_gap = 0.0;
  int cheap_gap_rounds = 20;
  bool cheap_gap_step = true;
  // The optimum's c^T x (without the offset) is integral. At every integer point only where the costed columns are integer:
  // a continuous one that its rows hold takes such values at the optimal points.
  bool obj_integral = false;
  double obj_step = 1.0;      // MILP_OBJ_STEP (search/obj_step.hpp): with obj_integral, a multiple of this instead
  std::function<double()> cheap_gap_cutoff_fn;  // the search's cutoff (objective without offset; +inf: none)
  int cheap_min_rounds = 10;
  int cheap_work = 20;
  double cheap_rel = 1e-4;
  double cheap_recent = 0.1;
  double cheap_recent_rel = 1e-3;  // or while they moved the bound by this much relative to |bound|
  double time_limit = kInf;      // absolute time (timer) at which the loop stops
  double time_share = 0.0;       // > 0: also allow this share of the time left after the initial LP solve,
  double total_time_limit = kInf;  // up to this absolute time
  int max_cuts_per_round = -1;   // -1: chosen from the problem size
  bool keep_rows = false;        // never remove the rows the LP had on entry (only the loop's own cuts)
  int cut_age = 0;               // a slack cut row stays for this many further slack re-solves (cut_loop.cpp)
  // Dual simplex iterations the LP's optimal basis stands for when it was found before the loop by other
  // means (a barrier root: its warm initial solve takes ~0 iterations); counted as the initial solve's in the
  // budgets relative to it.
  long long prior_iterations = 0;
  long long prior_work = 0;  // the same in DualSimplex::work(): of an LP whose basis the initial solve starts from
  // > 0 (MILP_SLOW_ROOT=1, on trial): a round's LP re-solve ends once it has used max(resolve_work_min,
  // resolve_work_rel x the larger of the LP's work before the first round and the initial solve's iterations x
  // (rows + columns), prior_iterations included) simplex work units (DualSimplex::work(), about 1 ns each); the round is then discarded like one that hit the time limit, and the loop ends.
  double resolve_work_min = 0.0;
  double resolve_work_rel = 1.0;
  long long probe_work = -1;     // probing work limit (matrix entries; -1: from the problem size)
  bool gomory = true, cover = true, mir = true, clique = true, implied_bound = true, zerohalf = true;
  bool mcf = true;  // network cut-sets (MILP_MCF=0: off)
  bool row_hull = false;  // exact hulls of rows with few distinct coefficients (MILP_ROW_HULL, T-0976; row_hull.hpp)
  // Covers lifted a second time in rounds 2 to 4, when round 1 found violated cuts of the cover separator
  // (MILP_COVER_SEQ, cover_seq.hpp). The rounds, the separators' backoff and the selection keep their rules: the
  // backoff does not count these cuts.
  bool cover_seq = false;
  // Implied bounds combined over packing rows in rounds 2 to 4, when the implied bound separator's cuts of the first
  // completed round were violated (MILP_IMP_CLIQUE, imp_clique.hpp). The rounds, the separators' backoff and the
  // selection keep their rules: the first two do not count these cuts or their work.
  bool imp_clique = false;
  Tolerances tol;
  // Called with the LP after every optimal solve of the loop (the initial one and each round's):
  // the root search records reduced costs of all these LP optima for reduced-cost fixing.
  std::function<void(const DualSimplex&)> on_lp;
  // Optional: read after on_lp's call for the initial solve; set, the loop ends there (MILP_SUM_COLS).
  const bool* quit = nullptr;
  // Optional: LpOptions::checkpoint of the initial solve (every checkpoint_every iterations).
  std::function<bool(long long)> initial_checkpoint;
  long long checkpoint_every = 0;
  // Optional: no further round once set (a sub-MIP whose caller stops, e.g. the FJ thread's
  // mutation sub-MIPs when the root restarts; its join waited for a whole sub-MIP root before).
  const std::atomic<bool>* stop = nullptr;
  // Optional: the current cutoff (objective without offset, +inf none): reduced-cost fixing in the LP
  // between rounds (see cut_loop.cpp; the fixed bounds are restored at the end).
  std::function<double()> cutoff_fn;
  // Optional: true when the LP bound (without offset) closes the gap to the current incumbent: no further
  // round (cbs-cta: the incumbent 0 = the root bound arrived at 1.8 s, 13 more rounds took 6 s).
  std::function<bool(double)> gap_closed;
  // Optional: bound tightenings valid for every point better than the current cutoff (the search's objective
  // propagation with clique implications, search/obj_cliques.hpp): called with the LP's column bounds before
  // each round, tightens them in place, appends the changed columns and returns their number. The changes stay
  // in the LP (they are global bounds of the search, unlike the reduced-cost fixings above); the LP is re-solved.
  std::function<Index(std::vector<double>&, std::vector<double>&, std::vector<Index>&)> fix_fn;
  // SepaContext::threads of the rounds. More than one: a round's separators run as tasks on that many threads and
  // c-MIR's start rows on all of them (cut_loop.cpp, separate_round); the cuts and their order do not depend on it.
  int threads = 1;
  // The threads that are free for the cut probing, this one included, at the time of the call (CutData::probe; the
  // probing gives the same data for any number). None: this thread alone. MILP_CUT_PROBE_PAR.
  std::function<int()> probe_threads;
  // No probing, or no more of it, once the incumbent closes the gap (gap_closed; the first round would not run then).
  bool probe_gap_stop = false;
  // Degenerate moves (MILP_DEGEN_MOVES, default 0; root loops only, not sub-MIPs): on a dual degenerate LP,
  // primal pivots inside the optimal face towards the rounding of the LP point (DualSimplex::degenerate_moves)
  // after the initial solve (bit 1), after every round's re-solve (bit 2), or after the rounds only while the bound
  // has not moved (bit 4: flat loops, the case the moves are for). The bound does not change; the
  // point the cuts are separated from, and the vertex the tree starts from, has fewer fractional integer columns.
  // At most 4 x the initial solve's iterations (at least 1000) pivots and the initial solve's work (at least 1e9
  // units, about a second) over the loop; a pass that leaves more fractional columns is undone and ends the moves.
  int degen_moves = 0;
  // Flat cuts (MILP_FLAT_CUTS, default 0): bit 1: cuts that did not move the bound stay (those with a nonbasic
  // logical) when the LP point has at most flat_keep times the fractional integer columns of the initial LP and
  // they are at most flat_rows times the problem's rows; bit 2: the flat rounds go on past their work cap (up
  // to flat_more times it) while that count reached a new low within the last two rounds.
  int flat_cuts = 0;
  double flat_keep = 0.5;
  double flat_rows = 0.1;
  double flat_more = 4.0;
  // degen_moves bit 4 and flat_cuts need at least this share of the free integer columns fractional at the
  // initial LP (MILP_FLAT_FRAC; 0: no such test).
  double flat_frac = 0.15;
  // The RLT stage (MILP_RLT=3, T-0635, off; root_cut_loop sets it for the main search's root loops, not for
  // sub-MIPs): once the loop has ended as without it, up to rlt_rounds further rounds with the RLT separator added
  // (rlt.cpp) run on a copy of the LP. The copy replaces the LP when the bound rose by at least rlt_gain of the gap
  // left to the cutoff (rlt_cutoff_fn; without an incumbent: of what the loop gained), and its RLT rows with a basic
  // logical leave as with MILP_RLT=2. Otherwise the LP, the dropped cuts, the statistics and the thread's work
  // count are those of the loop without the stage, bit for bit.
  // The gain must also pay for the rows: its share of the loop's gain is at least rlt_row_share times the share of the
  // loop's cut rows that the stage adds. net12, seeds 1-6: 0.35-0.54 of the gain with 4.1-5.1 times the rows
  // (quotient 0.07-0.12), twice the LP iterations a node and 1.2-2.9 times the work; unitcal_7 0.66 and more.
  // The stage's work (LP and separators) is at most rlt_work times the root's so far (at least rlt_work_min): work
  // units, so that deterministic runs repeat. Once its gain is enough to be kept it goes on to rlt_rounds_kept rounds
  // and rlt_work_kept times the root's work (at least rlt_work_kept_min). rahue needs about 15 rounds and 5e9 units,
  // on seeds 2-5 five times the root's work: bound 0 -> 2.02, and it solves.
  bool rlt_stage = false;
  double rlt_gain = 0.02;          // MILP_RLT_GAIN
  double rlt_row_share = 0.25;     // MILP_RLT_ROWSHARE (0: no such test)
  int rlt_rounds = 10;             // MILP_RLT_ROUNDS
  double rlt_work = 1.0;           // MILP_RLT_WORK
  double rlt_work_min = 1e8;       // MILP_RLT_WORK_MIN
  int rlt_rounds_kept = 30;        // MILP_RLT_ROUNDS_KEPT
  double rlt_work_kept = 2.0;      // MILP_RLT_WORK_KEPT
  double rlt_work_kept_min = 1e10;  // MILP_RLT_WORK_KEPT_MIN
  bool rlt_only = false;           // MILP_RLT_ONLY: the stage's rounds without the other separators
  // > 0 (MILP_RLT=4, T-0680, off): the stage runs only after a probe within rlt_budget times the root's work so far has
  // shown its gain, rounds with the RLT separator alone on a copy of the LP. The bound counts in the middle of a
  // re-solve too (the dual simplex raises it all the way): at rlt_sign times the gain that keeps a stage the probe
  // stops and the stage runs as without a budget, from the loop's own LP. A probe without the sign ends at its
  // budget and everything is undone. rlt_sign < 0 (diagnostics): the probe uses its whole budget and the stage runs
  // whatever it showed, unless the probe found no violated cut or had no work left for a round.
  // MILP_RLT=4 sets 0.029: a tried and undone stage is to cost at most 3% of the root's work, and the last LP
  // iteration runs over (0.01 to 0.04% of the root's work). Roots, seeds 1 to 3: the sign came at 0.5 to 1.4%
  // (uct-subprob), 0.9 to 1.5% (seymour1), 1.2% (nidda) and 2.0 to 2.4% (unitcal_7), on 10 of 11 seeds of rahue at 0.3
  // to 2.6%; with 30% it did not come on neos-933966, satellites2-40 and -60-fs (nothing gained) and
  // irish-electricity (an eighth of it). The 3% hold for what the probe ends, not for a stage it lets through that is
  // then undone: 2 of 262 stages over the 240 set (det seed 1), istanbul-no-cutoff at 1.97% of the root's work and
  // drayage-25-23 at 48% (0.07 s; one full round is 7% of that root, and no RLT row is left after six).
  double rlt_budget = 0.0;         // MILP_RLT_BUDGET
  double rlt_sign = 1.0;           // MILP_RLT_SIGN
  std::function<double()> rlt_cutoff_fn;
  // Set by cut_loop for the stage's own call (the state it goes on from; cut_loop.cpp).
  RltStage* in_stage = nullptr;
  // false: no cycle and subtour cuts even with MILP_ORDER_CYCLE (the RLT stage of a loop whose trial of them was in vain).
  bool order_cycle = true;
  // The first root cut loop of the main search (no restart before it, no sub-MIP; not its RLT stage): what
  // MILP_MIR_RETRY, MILP_ZH_OVERLAP (cut.hpp), MILP_IMP_CLIQUE and MILP_ROOT_METRIC look at, and where
  // MILP_CUT_PROFILE=1 prints the bounds that the loop's LPs prove.
  bool first_root = false;
  // The root cut loop of a restarted main search (not its RLT stage): its initial solve is marked
  // LpOptions::restart_root (MILP_LP_PRIMAL2_RESTART). Never with first_root.
  bool restart_root = false;
  // MILP_MIR_RETRY (cut.hpp): c-MIR's calls in rounds 2 to 4 take up blocked paths again when it found a cut in the
  // first round that was completed. The rounds' stops and the separators' backoff go without that work and those cuts.
  bool mir_retry = false;
  // Diagnostics (MILP_DEBUG_SOL): the known optimal point the cuts are checked against, as the search holds it
  // (canonicalized for its orbitopes; empty when the search dropped it). nullptr: read from the file. The search
  // passes its own: cuts derived from bounds that the orbitopes fixed (root strong branching's global fixings)
  // are valid for the representative it keeps, not for the file's copy (search fuzz, symmetric, 2711003 #9708).
  const std::vector<double>* debug_point = nullptr;
};

// The loop behind root_cut_loop. If `all_cuts` is given, every cut added to
// the LP is also appended there (for testing).
CutLoopStats cut_loop(const MipProblem& p, DualSimplex& lp, const CutLoopOptions& opt, const Logger& log,
                      const Timer& timer, double cutoff, std::vector<Cut>* all_cuts = nullptr, CutData* data = nullptr,
                      std::vector<Cut>* dropped_out = nullptr);

}  // namespace milp
