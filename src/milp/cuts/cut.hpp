#pragma once
// Cutting-plane infrastructure: the cut representation, the separator plugin
// interface and the cut pool (numerical cleanup, efficacy, parallelism-based
// selection).

#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// A valid inequality sum_k val[k] * x[idx[k]] <= rhs over structural variables.
struct Cut {
  std::vector<Index> idx;
  std::vector<double> val;
  double rhs = 0.0;
  const char* origin = "";  // separator name
  double efficacy = 0.0;    // (a x* - rhs) / ||a||, set by the pool
  double score = 0.0;
  double objpar = 0.0, intsupport = 0.0;  // set by the pool
  int pool_id = -1;         // cut loop bookkeeping: index in the pool of dropped cuts
  int sepa = -1;            // cut loop bookkeeping: the separator that found it (this round); a node pool's tableau
                            // cut with MILP_TMIR_YIELD: -2 - class of its call (TmirYieldTally; statistics)
  // MILP_CUT_ROWTOL=64 (counting only, T-0258): the relaxation d_c that MILP_CUT_ROWTOL=1 would subtract from
  // the side (a x <= rhs + tol is valid for the model with its inexact rows widened by kCutRowTol); not applied.
  // 0 for cuts from exact rows and without the switch.
  double tol = 0.0;

  double activity(const double* x) const {
    double s = 0.0;
    for (size_t k = 0; k < idx.size(); ++k) s += val[k] * x[idx[k]];
    return s;
  }
  // The same entries as o with a side no tighter: nothing beside o.
  bool repeats(const Cut& o) const {
    return idx.size() == o.idx.size() && rhs >= o.rhs && idx == o.idx && val == o.val;
  }
};

// Variable bound x_j <= constant + coef * y (VUB) or x_j >= constant + coef * y
// (VLB) with x_j continuous (or a quantity, LotSizing below) and y integer, implied by a two-variable row.
struct VarBound {
  Index y = -1;
  double coef = 0.0, constant = 0.0;
};

// MILP_LOT_BOUNDS (T-1386, from T-1374; 0, the default: off; a bit for each of two rules, 3: both), for models where
// quantities are bought or made in lots: a general integer z beside a general integer count of lots x, z <= 50 x.
//  1: the aggregated c-MIR takes such a quantity for continuous where the LP has it at its bound on the lots, so that the
//     bound is substituted and the lots get a coefficient of their own (CutData::build finds the quantities, mir.cpp's
//     separate() uses them; why it is exact is said there).
//  2: the probe of sums of integer columns goes on past its Work limit while every sum wins
//     (SumProbeOptions::while_winning, search/sum_cols.hpp).
// lot_bounds_mode(): read once per process; set_lot_bounds(mode): a test's override, 0 to 3, -1 the environment.
int lot_bounds_mode();
void set_lot_bounds(int mode);
// Rule 1 acts in lot-sizing models only: the quantities are at least a tenth of the integer columns. A main search decides
// it where it builds its cut data (Decide; a restart, or the search with MILP_SUM_COLS' sums, is a main search of its own).
// Its sub-MIPs, and theirs, follow that decision whatever their own share is (SubMipLimits::lot_sizing,
// SearchOptions::lot_sizing): it belongs to one solve, as several may run in a process.
enum class LotSizing : signed char { Decide, No, Yes };
// Process-wide, for tests: the calls of CutData::build with rule 1 switched on that decided, those of them that found a
// lot-sizing model, and those that were told yes or no.
struct LotSizingCounts {
  long long decided = 0, acting = 0, told_yes = 0, told_no = 0;
};
LotSizingCounts lot_sizing_counts();

// Bounds on a general integer column x implied by fixing a binary y: x <= / >= v0 + (v1 - v0) y.
struct ProbeImplication {
  Index x, y;
  double v0, v1;  // bound on x when y = 0 / y = 1
  bool upper;
};

// How CutData::probe ran (log, tests).
struct ProbeRun {
  size_t probes = 0;      // binaries that the loop came to within its limits
  long long work = 0;     // matrix entries of those probed, one after the other
  size_t on_threads = 0;  // binaries probed in batches on several threads, those past the end of the loop included
  size_t beyond = 0;      // of these, past the end: probed for nothing
  int threads = 1;        // the most threads of a batch
};

// Problem data derived once per cut loop and shared by the separators.
struct CutData {
  std::vector<std::vector<VarBound>> vlb, vub;  // per column
  std::vector<char> row_vb;  // per column: has a variable bound from a two-variable row (x <= u y)
  // MILP_LOT_BOUNDS=1: per column, whether it is a quantity (LotSizing above). Its variable bounds are in vlb / vub like
  // those of a continuous column. Empty where the rule does not act. lot_sizing: what was decided, or handed in, for the
  // sub-MIPs. The counts are for the log: the quantities, the rows that make them quantities, the integer columns.
  std::vector<char> quantity;
  bool lot_sizing = false;
  Index num_quantities = 0, num_lot_rows = 0, num_int_cols = 0;
  // Probing on binaries (fix to 0 and to 1, propagate the rows): implied bounds on general
  // integers and conflicting binary literal pairs (literal 2j: x_j = 1, 2j + 1: x_j = 0), the
  // latter as adjacency lists (CSR over literals).
  std::vector<ProbeImplication> probe_imps;
  std::vector<Index> conflict_start, conflict_lit;
  bool probed = false;
  // Implied variable bounds of continuous columns on binaries (single longer rows in build(), probing
  // in probe()), stored in vlb / vub next to those of two-variable rows (MILP_NO_IMPLIED_VB=1 /
  // MILP_NO_PROBE_VB=1 off).
  bool implied_vbs = true, probe_vbs = true;
  size_t num_implied_vbs = 0;
  static constexpr size_t kMaxVbPerCol = 8;
  // Derived bounds (implied variable bounds, probing's implications) are kept only with both values (y = 0
  // and y = 1) within +-kMaxDerived. The cuts substitute them in double arithmetic (c-MIR, the aggregated
  // knapsack cover, implbd): a value V costs about 2.2e-16 V of absolute rounding error, 2e-7 at 1e9, below
  // the feasibility tolerance. Larger ones come from a propagation that diverged (a probe whose value is
  // infeasible without the propagator proving it pushes bounds up to 1e308): fuzz case 2419 stored
  // x >= 6e307 - 6e307 y, and the knapsack cover built on it lost the row's other terms (capacity 2.04
  // instead of 6.055) and cut off the optimum. (Two-variable model rows keep the model's own numbers.)
  static constexpr double kMaxDerived = 1e9;
  static bool derived_ok(double v0, double v1) { return std::abs(v0) <= kMaxDerived && std::abs(v1) <= kMaxDerived; }
  size_t num_huge_derived = 0;  // derived bound candidates left out for their magnitude (log; repeats count)
  // Adds x <= / >= constant + coef y (binary y) unless dominated by a stored bound on the same y or too large
  // (derived_ok).
  bool add_vb(Index x, const VarBound& vb, bool upper);
  void build(const MipProblem& p, LotSizing lots = LotSizing::Decide);
  // Probes binaries fractional in x first (x may be null), within `work_limit` matrix entries; stops early
  // (the results so far are valid) once `stop` returns true (checked every 64 probes, e.g. the time limit).
  // `free_threads` (MILP_CUT_PROBE_PAR; none: this thread alone): the threads that may probe now, this one included,
  // asked again as the probing goes on. The results do not depend on it, bit for bit. Both are called on this thread.
  ProbeRun probe(const MipProblem& p, const double* x, long long work_limit, const std::function<bool()>& stop = {},
                 const std::function<int()>& free_threads = {});
  // Back to what build(p) alone gives: no conflicts, no implied bounds, variable bounds from the rows only. `probed`
  // stays, so that no later cut loop probes again.
  void drop_probing(const MipProblem& p);
  // Matrix entries (some ns each): those probed on this thread before free_threads is asked, first and each time that it
  // gives none (they also tell the work of a probe), and the least estimated work left that is worth starting threads
  // for. Tests set both to 0.
  long long probe_serial_work = 100000, probe_par_work = 1000000;
};

struct OrbitClasses;  // orbit_proof.hpp

struct SepaContext {
  const MipProblem& p;
  DualSimplex& lp;      // solved to optimality; rows >= num_problem_rows are cuts
  const double* x;      // LP values of all n + m variables (structurals first)
  Index num_problem_rows;
  const CutData& data;
  int round = 0;
  Index max_nnz = 0;  // > 0: cuts with more nonzeros are rejected by the pool (separators may skip them)
  bool expensive = true;  // false: skip expensive separation variants (flat bound on a degenerate LP)
  double work_scale = 1.0;  // factor on the separators' per-call work budgets (node separation: MILP_NODE_SEP_WORK)
  // >= 0: the caller has this much work left for this call and the re-solve after it. The RLT separator takes a
  // part of it and makes its relations column by column (the probe of the RLT stage's budget, MILP_RLT=4); the order
  // cycle separator ends its search there (its trial, MILP_ORDER_CYCLE=1). No other separator reads it.
  long long max_work = -1;
  // >= 0: the tableau c-MIR separator skips a tableau row with more structural entries than this (those above its
  // drop level, 1e-11 of the row's largest) before it makes cuts of it, and counts the row in *tableau_dense_rows
  // when that is set (node separation with MILP_TMIR_DENSE, T-0945). -1: every row is taken.
  Index tableau_max_struct = -1;
  long long* tableau_dense_rows = nullptr;
  // Set: the tableau c-MIR separator stores the rows it had to look at and did not, its work budget being used up
  // (the statistics of MILP_TMIR_YIELD, T-1043).
  long long* tableau_rows_left = nullptr;
  // Threads a separator may use (the caller's included; the main search's root cut loops only). The cuts must
  // not depend on it (c-MIR's start rows, MirSeparator::separate_ordered).
  int threads = 1;
  // The cuts in the LP rows from row_cuts_first on, row by row (the root cut loops; null elsewhere): a separator
  // that builds on cut rows can tell their families (c-MIR, MILP_MIR_CUTROWS).
  const std::vector<Cut>* row_cuts = nullptr;
  Index row_cuts_first = 0;
  // The cover separator lifts its covers a second time (MILP_COVER_SEQ, cover_seq.hpp).
  bool cover_seq = false;
  // The implied bound separator (MILP_IMP_CLIQUE, imp_clique.hpp): 2: it also combines implied bounds over packing rows;
  // 1: it only keeps the rows they come from, for a later call; 0: neither.
  int imp_clique = 0;
  // The zero-half separator also rebuilds sums that its elimination discards for a slack it counted more than once
  // (MILP_ZH_OVERLAP below; the root cut loop sets it, in rounds 2 to 4 of the main search's first root only).
  bool zh_overlap = false;
  // c-MIR (MILP_MIR_RETRY): the paths that ended at a continuous column without a row to eliminate it go on through
  // another column after this call's paths. Set by the main search's first root cut loop only (CutLoopOptions::mir_retry).
  bool mir_retry = false;
  // Set in the cut loop of MILP_ORBIT_PROOF only (orbit_proof.hpp): the column orbits of the problem's group, on which x is
  // constant. A cut and its images are one cut there, so the clique separator starts from one column of each orbit, and it
  // also propagates pairs of literals (pair_probe.hpp). The zero-half separator counts its elimination's work.
  const OrbitClasses* orbits = nullptr;
};

// A separator's counts for its cut loop's statistics (CutLoopStats::sepa), added up over its calls.
struct SepaCounts {
  // MILP_GMI_REAGG (gomory.cpp): tableau rows recomputed (1: every row read; 3: those whose cut was checked); rows
  // whose cut was built from the recomputed row (1: those where it differs from the LP's; 3: those whose difference
  // the cut's margin does not cover); of these, rows given up (a residue on a column with no finite bound); the work
  // of the rows recomputed (DualSimplex::tableau_row_work) and of their recomputing pass (the multipliers' rows'
  // entries).
  long long gmi_rows = 0, gmi_replaced = 0, gmi_skipped = 0, gmi_row_work = 0, gmi_extra_work = 0;
};

class Separator {
 public:
  virtual ~Separator() = default;
  virtual const char* name() const = 0;
  // Appends candidate cuts (not necessarily cleaned or violated) to `out`.
  virtual void separate(const SepaContext& ctx, std::vector<Cut>& out) = 0;
  // Work of the last separate() call in deterministic units (about the matrix entries it touched; 0: not
  // counted, a cheap separator).
  virtual long long work() const { return 0; }
  // The part of work() that the cut loop's backoff and its stops leave out (MILP_MIR_RETRY's paths, MILP_COVER_SEQ's
  // second lifting, MILP_IMP_CLIQUE's combinations).
  virtual long long extra_work() const { return 0; }
  // Adds the separator's counts so far to `c` (default: none).
  virtual void add_counts(SepaCounts& c) const { (void)c; }
  // MILP_MCF_YIELD_STOP (mcf.hpp): the cut loop tells the network separator, after each completed round that called it,
  // how many of the round's new module cuts were selected and how many of those bind after the re-solve.
  virtual void note_module_yield(long long selected, long long binding) { (void)selected, (void)binding; }
  // A root cut loop with SepaContext::threads > 1 runs the separators of a round as tasks on its threads (each
  // separator's cuts as if called alone; added to the pool in the separators' order). Separators that read
  // simplex tableau rows (DualSimplex::tableau_row: the LP's scratch vectors, and a refactorization if the
  // factor is not current) run in one task, in their order, and before all others when the factor is not
  // current. A separator that uses SepaContext::threads itself runs after the others, alone.
  virtual bool uses_tableau() const { return false; }
  virtual bool uses_threads() const { return false; }
  // A tableau reader may split its call in two (cut_loop.cpp, separate_round): begin_tableau(ctx) does the part
  // before the first tableau row (reading the LP as separate() would) and returns true if separate() will read
  // one, its first thing then (the caller makes the factor current in between, as that row would); the next
  // separate(ctx, out) goes on from there. Default: no split, false (separate() does all).
  virtual bool begin_tableau(const SepaContext&) { return false; }
};

// MILP_TMIR_DROPVAL (2 by default since T-0771; 0 restores the old drop), at 1 (T-0188): the tableau c-MIR's base row
// leaves out an entry below its drop level whose relaxing-side bound is infinite only when |t_j| max(1, |x_j|) <= 1e-9
// (mir.cpp, separate_tableau). 2 (T-0763): it never does, as x_j's LP value says nothing about its values elsewhere;
// the entry stays, with the value that the row's multipliers give error-free, and clean_cut takes the cut's tiny
// coefficient to a bound or refuses the cut. Only the entries that 1 leaves out: one that 1 keeps too (x_j large at the
// LP point) can still lose its term in the fraction of its coefficient, which is MILP_CUT_FRAC_SAFE's to prevent.
// set_tmir_dropval(mode): a test's override, 0, 1 or 2, -1 the environment (read once per process; unset or any other
// value: 2).
int tmir_dropval_mode();
void set_tmir_dropval(int mode);
// What 2 did (statistics of the whole process, sub-MIPs included): the tableau rows whose base row it changed (an entry
// kept, or a value replaced), those of them with such an entry on a column (the others: logicals only), and of each the
// rows that still gave a cut which clean_cut takes (tmir or tcover, either sign). Without any, the search is the one
// with 1. solve() prints what one solve added (verbosity 2, when not 0).
struct TmirDropvalCounts {
  long long rows = 0, cuts = 0, col_rows = 0, col_cuts = 0;
};
TmirDropvalCounts tmir_dropval_counts();
void count_tmir_dropval(bool column, bool cut);
// MILP_TMIR_KEEPFREE (T-0517, on by default since T-0551; =0 restores the old drop; read once per process): that base
// row never leaves out an entry of a column with both bounds infinite, whose LP value says nothing about its values
// elsewhere; the row then gives no cut.
bool tmir_keepfree_enabled();
// Its reach (statistics of the whole process, sub-MIPs included; T-0551): the tableau rows where it decides (a
// tiny entry of a free column that the rule without it leaves out), and of them the rows that gave a cut (tmir or
// tcover, either sign). With the switch on those rows give none; with it off they are the cuts it would withhold.
// solve() prints what one solve added (verbosity 2, when not 0).
struct TmirKeepfreeCounts {
  long long rows = 0, cuts = 0;
};
TmirKeepfreeCounts tmir_keepfree_counts();
void count_tmir_keepfree(bool cut);
// MILP_TMIR_EXACT (T-0415, on by default since T-0422; 0 restores the old cuts): the tableau c-MIR cuts (mir.cpp,
// separate_tableau, where the reason is) cover their rounding: the base row takes its structural entries as accurate dot products of the row's
// multipliers and the model's columns where the LP's plain sums are off by more than the row affords, and the cut's
// side is relaxed by the error of its own arithmetic (beta, the side, the coefficients merged), computed error-free,
// when that exceeds half of clean_cut's margin (as MILP_GMI_ROUND for GMI). MILP_DEBUG_TMIR_EXACT=1: a line per row
// and per cut on stderr. set_tmir_exact(mode): as set_tmir_dropval.
bool tmir_exact_enabled();
void set_tmir_exact(int mode);
// MILP_GMI_REAGG (T-0548; 3 by default since T-0576; read once per process): the Gomory separator (gomory.cpp, where
// the reason is) takes the structural entries of each tableau row again from the row's multipliers, error-free. 1:
// the cut is built from the recomputed row; 3 (unset or empty): only where the LP's row differs from it by more than
// the cut's margin covers (elsewhere the cut is the one without the switch, bit for bit). 0 or any other value: off
// (the old cuts). MILP_DEBUG_GMI_REAGG=1: a line per row on stderr. set_gmi_reagg(mode): a test's override (0, 1 or
// 3), -1 the environment.
int gmi_reagg_mode();
void set_gmi_reagg(int mode);
// MILP_GMI_REAGG: SepaCounts' Gomory fields over every Gomory separator of the process since it started (every cut
// loop: roots, nodes, sub-MIPs, concurrent solves). A search's summary prints the difference since its start.
SepaCounts gmi_reagg_process_counts();
// MILP_IMPLBD_MARGIN (T-0188, on by default since T-0287; 0 restores the old bounds): the implied bounds of single rows
// (implbd's implications and CutData's implied variable-bound store) are relaxed outward by implied_bound_margin()
// before the division by the column's coefficient. It was off until MILP_INT_CLOSE (T-0211) was on: with the margin,
// the model of regression_t0162_resolve_keeps_polished_answer (gap 0) ran to the time limit instead of closing in 2
// nodes, because an integral node that only the safe bound's rounding term kept open was split again and again (T-0197).
// set_implbd_margin(mode): as set_tmir_dropval.
bool implbd_margin_enabled();
void set_implbd_margin(int mode);
// The rounding error bound of s = b - (minimal activity of the rest of a row) for a row of len entries,
// mag = |b| + sum_k |a_k bnd_k| over its minimal activity's terms: 2.3e-16 (len + 2) mag.
inline double implied_bound_margin(Index len, double mag) { return 2.3e-16 * static_cast<double>(len + 2) * mag; }

// MILP_MIR_CANCEL (mir.cpp, T-0352; on by default since T-0469): the relative size rel at which an integer coefficient of a
// c-MIR transformation counts as cancellation residue and is relaxed away at its bound. The variable's value is rel; 1
// (or any value of 1 or more) or unset means 1e-9; 0 or not a number: off (0 returned). set_mir_cancel(rel): a test's
// override, rel >= 0 as the variable's value (0 off, 1: 1e-9), < 0 the environment (read once per process).
double mir_cancel_rel();
void set_mir_cancel(double rel);
// MILP_MIR_CANCEL so far in this process (every separator and thread): integer coefficients relaxed away, and
// transformations given up because the relaxing bound was infinite. Printed on stderr at exit when the environment
// sets the switch ("MILP_MIR_CANCEL: ...", benchmarks/run.py reads it).
void mir_cancel_counts(long long* relaxed, long long* given_up);
// MILP_MIR_BETA_EXACT (mir.cpp, T-0900; off by default, =1 on; read once per process): the c-MIR cuts that
// MILP_TMIR_EXACT does not cover (the aggregation paths, the pairs, the network cut-sets; the tableau rows with
// MILP_TMIR_EXACT=0) cover the rounding of their beta: the terms that transform moves to the side (a bound times a
// coefficient, for the fixed columns, the columns at a bound and the integers' complementation) are summed again
// error-free, and the cut's side is relaxed by the error over 1 - f0 where that exceeds half of clean_cut's margin
// (as round_cut); a cut whose error is not covered is dropped. The reason and the case are at MirSeparator::beta_cover
// (mir.cpp). With MILP_TMIR_EXACT also the tableau rows' cuts that round_cut covers: the base's structural entries
// as used (exact_structurals' or the LP's) differ from their exact sums by up to half an ulp; that difference times
// the column (exact at a fixed column's value, the worst over the box otherwise) goes into round_cut's beta, which
// took the entries as exact (the reason at MirSeparator::tableau_residuals). MILP_DEBUG_MIR_BETA_EXACT=1: a line per
// cut it relaxes or drops on stderr, and per tableau cut whose entries' difference decides its relaxation.
// set_mir_beta_exact(mode): a test's override, 0 or 1, -1 the environment.
bool mir_beta_exact_enabled();
void set_mir_beta_exact(int mode);
// What it did (statistics of the whole process, every separator and thread, sub-MIPs included): the cuts it checked,
// those whose side it relaxed, of them those that were still made (efficacy 1e-4 with the relaxation), and the cuts it
// dropped (an error it cannot bound: an integer's variable-bound coefficient without the bound that matters); the
// tableau cuts: round_cut's with an entry's difference to its exact sum (tcuts), those relaxed for that difference
// (tdecided: without it round_cut keeps the cut as computed, or its part alone exceeds round_cut's margin), of them
// made, and those with a difference on a column without the bound that matters (tuncovered: that column's part is not
// covered, as round_cut's coefficients). With none relaxed, decided or dropped the search is the one without the
// switch. solve() prints what one solve added.
struct MirBetaCounts {
  long long cuts = 0, relaxed = 0, made = 0, dropped = 0;
  long long tcuts = 0, tdecided = 0, tmade = 0, tuncovered = 0;
};
MirBetaCounts mir_beta_counts();
// MILP_ZH_OVERLAP (zerohalf.cpp, where the reason is; off by default, =1 on; read once per process): the zero-half
// separator also rebuilds the sums that its elimination discards for a slack it counted more than once, in exact integer
// arithmetic from the model's rows. Only in rounds 2 to 4 of the first root cut loop of the main search, and only when
// that loop's first round put a zero-half cut into its pool. The cuts are appended to the ordinary ones, with the
// origin kZhOverlapOrigin. set_zh_overlap(mode): a test's override, 0 or 1, -1 the environment.
bool zh_overlap_enabled();
void set_zh_overlap(int mode);
constexpr const char* kZhOverlapOrigin = "zhoverlap";
bool zh_overlap_cut(const Cut& c);
// A stop (interrupt, the search solved, a deadline) seen here drops the cuts of this kind that are being made: polled
// before each is rebuilt and before a round's are added to the pool. set_zh_overlap_stop(k): a test's stop, seen from
// the k-th poll on (0: the first; -1: none).
bool zh_overlap_stopped();
void set_zh_overlap_stop(long long k);
// What it did (statistics of the whole process): root loops whose first round met the condition; calls; sums discarded
// by the elimination, of them those with a side in both rows, of these those that are odd and light enough with each
// slack counted once; cuts rebuilt; sums refused because their data is not exactly integral (inexact) or too large
// (range), or because no violated rounding is left (parity); sums not looked at for the work limit (left), calls that a
// stop ended (stopped); the work. In the cut loop: cuts the pool took (kept), of them those that repeat no other
// candidate of the round (fresh), of these those selected, those binding after the round's re-solve, and those in the
// LP and binding at the end of the loop. With no cut kept the search is the one without the switch, except for the
// work counted. solve() prints what one solve added.
struct ZhOverlapCounts {
  long long loops = 0, calls = 0, discarded = 0, shared = 0, light = 0, rebuilt = 0;
  long long inexact = 0, range = 0, parity = 0, left = 0, stopped = 0, work = 0;
  long long kept = 0, fresh = 0, selected = 0, binding = 0, end_rows = 0, end_binding = 0;
};
ZhOverlapCounts zh_overlap_counts();
void add_zh_overlap_counts(const ZhOverlapCounts& c);
// MILP_MIR_RETRY (mir.cpp, off by default, =1 on; read once per process): an aggregation path of the c-MIR separator
// ends when the continuous column farthest from its bounds has no tight row left to eliminate it. On, such a path that
// gave no cut and has depth left goes on after the call's other paths: the blocked column stays in the aggregation (the
// transformation takes it at a bound), the next two columns in the same order are tried instead, for at most two more
// rows, up to the first cut (origin kMirRetryOrigin). Each cut's aggregation is summed again error-free, its rounding
// goes into the base's side, or the cut is dropped (MirSeparator::cover_residuals). Rounds 2 to 4 of the main search's
// first root cut loop, when c-MIR found a cut in round 1; work at most 5% of the call's paths.
// set_mir_retry(mode): a test's override, 0 or 1, -1 the environment. set_mir_retry_stop(k), for tests: each call of
// it meets a stop when it looks at the stop flags for the time k + 1 (-1: never); set_mir_retry_percent(p), for tests:
// p% of the paths' work instead of 5 (-1).
inline constexpr const char* kMirRetryOrigin = "mirretry";
bool mir_retry_enabled();
void set_mir_retry(int mode);
void set_mir_retry_stop(long long looks);
void set_mir_retry_percent(int percent);
// What it did (statistics of the whole process). solve() prints what one solve added.
struct MirRetryCounts {
  long long calls = 0;         // separation calls that ran it
  long long blocked = 0;       // paths that ended without a cut at a continuous column, with depth left
  long long second = 0;        // of these, with another continuous column strictly inside its bounds
  long long replayed = 0;      // of these, taken up again within the work budget
  long long joins = 0;         // rows added
  long long joins_long = 0;    // of these, through a column in three or more problem rows
  long long cuts = 0;          // cuts made
  long long cuts_long = 0;     // of these, with such a row
  long long open = 0;          // cuts dropped: a residual on a column without the bound that covers it
  long long weak = 0;          // cuts dropped: not violated enough with the residuals in the side
  long long late = 0;          // cuts dropped: the budget or a stop came while they were made
  long long budget_stops = 0;  // calls that the budget ended
  long long work = 0;          // work, in the separators' units
  long long path_work = 0;     // the work of those calls' own paths
  // In the cut loop (CutPool, cut_loop.cpp): the cuts that the pool took, those that it held already (of them only by
  // MILP_CANCEL_AGG's separator), selected, other cuts not selected because of them, binding after their round's LP, in
  // the loop's last LP, binding there.
  long long pooled = 0, repeats = 0, repeats_cagg = 0, selected = 0, displaced = 0;
  long long binding = 0, kept = 0, kept_binding = 0;
  MirRetryCounts& operator+=(const MirRetryCounts& o);
  MirRetryCounts operator-(const MirRetryCounts& o) const;
};
MirRetryCounts mir_retry_counts();
void add_mir_retry_counts(const MirRetryCounts& c);
// MILP_MIR_SKIP_CHECK=1 (mir.cpp, T-0285): the c-MIR candidates skipped by the bound on the violation and verified in
// full so far in this process (every separator and thread), for the tests.
long long mir_skip_checked();
// MILP_MIR_KNAP_EXIT_CHECK=1 (mir.cpp, T-0297) so far in this process: try_knapsack calls the scan of the binaries
// would end (each walked and verified), and walks that reached two knapsack items.
void mir_knap_exit_checked(long long* exits, long long* kept_two);
// MILP_MIR_SKIP_REPEAT (mir.cpp, T-0296): the path aggregations met again within a separator call (and not tried for
// cuts again) so far in this process, for the tests.
long long mir_repeats_met();

std::unique_ptr<Separator> make_gomory_separator();
std::unique_ptr<Separator> make_cover_separator();
// flowcover: also lifted flow cover cuts on the aggregations (off for node separation by default).
std::unique_ptr<Separator> make_mir_separator(bool flowcover = true);
// c-MIR / lifted cover cuts from simplex tableau rows (globally valid, also at nodes).
std::unique_ptr<Separator> make_tableau_mir_separator();
// Network cut-set c-MIR cuts on detected multi-commodity flow structure (cuts/mcf.hpp; root only).
std::unique_ptr<Separator> make_mcf_separator();
// c-MIR and knapsack cover cuts on the row sums in which the continuous columns cancel (cuts/cancel_agg.hpp,
// MILP_CANCEL_AGG; root only).
std::unique_ptr<Separator> make_cancel_agg_separator();
std::unique_ptr<Separator> make_clique_separator();
std::unique_ptr<Separator> make_implied_bound_separator();
std::unique_ptr<Separator> make_zerohalf_separator();
// RLT cuts for products of a binary with another variable linearized by the model's rows (rlt.cpp; MILP_RLT=1 to 4).
std::unique_ptr<Separator> make_rlt_separator();
// Gradient cuts of MipProblem::quad_rows at the LP point (outer approximation; quad_oa.cpp).
std::unique_ptr<Separator> make_quad_oa_separator();
// Gradient cuts of the quadratic rows violated at x by more than tol (absolute, as max_violation): for a row with g
// convex in the direction of its finite side, g(x^) + grad g(x^) (x - x^) <= hi (>= lo), valid for every x. Returns
// the number appended to `out`. settle >= 0: x is a point the caller would take (its integers integral), and an exact
// epigraph row (QuadRow::exact) is held to this absolute distance in the objective, not to tol relative to |eta|, whose
// size may cancel in the objective: with eta = 210 and the objective 0.5, 1e-7 of |eta| is 2.1e-5 (T-0788).
int quad_oa_cuts(const MipProblem& p, const double* x, double tol, std::vector<Cut>& out, double settle = -1.0);

// Lifted cover inequality for the binary knapsack sum_k w_k z_k <= b (w_k > 0, LP values zs_k):
// a minimal cover C chosen greedily by (1 - zs) / w, lifted with the superadditive function of
// Gu, Nemhauser & Savelsbergh (sequence independent). On success coef (one per item, >= 0) and
// rhs = |C| - 1 give sum coef_k z_k <= rhs, violated by zs by more than 1e-6.
// Otherwise false is returned and rhs and coef are not to be read, but for `all`: then a minimal cover whose cut zs does
// not violate fills them too, and coef keeps its size where there is no such cover.
bool knapsack_cover_cut(const std::vector<double>& w, const std::vector<double>& zs, double b,
                        std::vector<double>& coef, double& rhs, bool all = false);

// MILP_CUT_JUDGE (T-1425; off by default, 0): knapsack_cover_cut and clean_cut look at a candidate before they sort it
// (the rules stand at the two functions, cover.cpp and cut.cpp). Every cut, Work charge and path is the old code's.
// 1: on; 2: on, beside the old code: the two results are compared bit for bit and the first difference aborts. Read from
// the environment at the program's start. A plain global, not a static of a function, whose guard alone cost 0.28 % of
// ic97_potential's instructions with the switch off. Tests write it, while no solve runs.
extern int g_cut_judge;

// Cuts valid at the row tolerance (T-0157, T-0178; MILP_CUT_ROWTOL: 128, the lazy form below, by default since
// T-0442; 0: off; cut_rowtol_env in lp/simplex.hpp reads it). The solver accepts a point
// that meets every model row within kCutRowTol (absolute, model units). Integer points meet an exact row (integer
// coefficients on integer columns, integral finite sides) exactly or miss it by 1 or more, but an inexact row only
// within that tolerance: a cut derived as if such a row held exactly can remove all its integer points (T-0157:
// GMI cuts from an equation with data about 1e9 that integer points miss by 5e-8 to 2.6e-7, violated there by 7e-8
// to 5.4e-7; the LP after the cut was infeasible and the answer INFEASIBLE). With the switch on, the cuts are
// derived for the model with each inexact source row's sides widened by its tolerance: GMI and c-MIR cuts are
// relaxed by the deviations carried through their rounding (GMI also by beta's rounding error), knapsack covers
// and row cliques need their excess above it. MILP_CUT_ROWTOL = 1: all; otherwise a mask of the parts (below).
enum : int {
  kRowTolGmi = 2,         // GMI: inexact equations' and inequalities' logicals
  kRowTolGmiRound = 4,    // GMI: beta's rounding (4 ulp of sum |alpha_j b_j|)
  kRowTolMir = 8,         // c-MIR (paths, tableau rows, network cut-sets) and the aggregated knapsack covers
  kRowTolCover = 16,      // knapsack covers of single rows (cover.cpp)
  kRowTolClique = 32,     // cliques from rows (clique.cpp)
  kRowTolAll = 62,
};
int cut_row_tol();  // the relaxing parts switched on (0: none, the default), read from the environment on every call
// MILP_CUT_ROWTOL bit 64 (T-0258, counting only, not in kRowTolAll): the separators compute each cut's d_c as =1
// would for all parts and store it in Cut::tol without relaxing the side; the LP keeps it per cut row
// (DualSimplex::set_row_carry) and the search counts the closing decisions whose margin is at most
// D = sum |y_c| d_c (the charge of carrying the tolerance in the bound). Read on every call; no path changes.
// True also under bit 128 (the separators' d_c is the lazy form's carry).
bool cut_row_carry();
constexpr int kRowTolCarry = 64;
// MILP_CUT_ROWTOL bit 128 (T-0262, the lazy form; the default; with no relaxing part): the cut stays tight in the LP
// and its d_c is carried wherever a closing decision rests on it, which keeps =1's guarantee (no closing decision rests on
// a cut that removes a point the solver would accept). a x <= b + d_c is valid for the widened model (=1's
// derivation), so every certificate is checked against those sides: the safe bound and the cutoff stop take them
// (the bound drops by D = sum |y_c| d_c, DualSimplex::set_row_carry); a Farkas proof must hold with them; where a
// certificate holds only at the tight sides the LP widens its carried rows to b + d_c and goes on, then decides
// (the LP =1 would have had for them). The search: a node that the bound without D would close but the bound with
// it does not, or whose LP point is integral with D > 0, is solved again with the carried rows widened; reduced-cost
// fixing takes the gap plus D; conflicts from LP proofs and propagation over cut rows take the sides b + d_c; rows
// widened in a node are tightened at the next node's start. Derived cuts let a carried row's logical lie d_c
// beyond its bound (gomory.cpp, mir.cpp, as under 64). Read on every call.
// MILP_CARRY_WAIVE (T-0483, off): a D of at most 1e-6 (=1), or 1e-6 max(1, |bound|) (=2), is not charged on
// objective bounds (DualSimplex::set_carry_waive).
bool cut_row_lazy();
constexpr int kRowTolLazy = 128;
constexpr double kCutRowTol = 1e-6;
// Exact model row i of the LP (see above); integer columns as the GMI and c-MIR round them: integers, and implied
// integers with integral bounds.
bool cut_row_exact(const MipProblem& p, const DualSimplex& lp, Index i);

// Numerical cleanup of a cut against global column bounds [lb, ub]:
// fixed variables are moved to the rhs, coefficients tiny relative to the
// largest one are removed while relaxing the rhs with the variable's bound
// (rejecting the cut if that bound is infinite), the cut is scaled by a power
// of two to max |a| ~ 1 and the rhs gets a tiny safety relaxation. Returns
// false if the cut is rejected (non-finite data, empty, too dense).
// A rejected cut may be left changed (MILP_CUT_JUDGE works in place): a caller that needs it afterwards cleans a copy.
// An accepted one may keep the capacity of the vectors it came with.
bool clean_cut(Cut& c, const std::vector<double>& lb, const std::vector<double>& ub, Index max_nnz);

struct CutPoolOptions {
  double min_efficacy = 1e-4;
  double min_violation = 1e-6;
  double max_parallelism = 0.98;  // reject cuts with cos(angle) above this to a selected cut
  int max_cuts = 100;
  Index max_nnz = 1 << 30;
  // Hybrid scoring (SCIP-like): score = efficacy / max efficacy + obj_weight * objective parallelism
  // + int_weight * integral support; cuts scoring below good_score x the best score must also be at
  // most max_parallelism_weak parallel to every selected cut. Off (hybrid = false): score =
  // efficacy (1 + 0.1 objective parallelism) and max_parallelism for all.
  bool hybrid = false;
  double obj_weight = 0.1, int_weight = 0.1;
  double good_score = 0.9;
  double max_parallelism_weak = 0.98;
  // Density rule (MILP_CUT_DENSE = x, default 8, off at 0): a cut with more than dense_len nonzeros competes with its score
  // times sqrt(dense_len / nonzeros), and is not selected when its efficacy scaled that way is below dense_share
  // of the round's best efficacy. Dense cut rows stay in the tree's LPs and make every basis solve denser.
  Index dense_len = 0;
  double dense_share = 0.5;
  bool dense_gomory_only = false;  // mode 3: the rule applies to tableau cuts (gomory, tmir, zerohalf) only
  bool dense_root = false;         // statistics: the pool belongs to a root cut loop
  // Sets dense_len from MILP_CUT_DENSE = x: max(MILP_CUT_DENSE_FLOOR (10), x times the model's average row length).
  // root: the pool of a root cut loop (else a node cut round). MILP_CUT_DENSE_MODE (default 6): 0 everywhere, 1 node rounds
  // only, 2 root loops only, 3 tableau cuts only, 4 as 0 but a root loop applies it only once its bound has
  // stopped moving (dense_mode() == 4: the loop switches dense_len per round), 5 as 0 with a length limit of at
  // least sqrt(columns). 6: tableau cuts always, the other families in a root loop only once its bound
  // has stopped moving (3 and 4 together).
  void set_dense(const MipProblem& p, bool root);
  static int dense_mode();
};

class CutPool {
 public:
  CutPool(const MipProblem& p, const CutPoolOptions& opt) : p_(p), opt_(opt) {}

  // Cleans the cut and keeps it if it is violated enough by x. Returns true if kept.
  bool add(Cut c, const double* x);
  // Picks up to max_cuts cuts by score, skipping near-parallel ones. Clears the pool.
  std::vector<Cut> select();
  size_t size() const { return cuts_.size(); }
  const std::vector<Cut>& cuts() const { return cuts_; }  // the candidates, as cleaned
  void remove(const std::vector<char>& marked);  // the candidates whose flag is set (one per candidate)
  // Leaves out the candidates for which `out` is true (diagnostics: what select() would pick without them).
  void remove_if(const std::function<bool(const Cut&)>& out);
  // Leaves out each candidate for which `extra` is true whose row another candidate has too (of equal extra ones the
  // first stays): without a new row the pool is what it was. Returns how many; *visits: entries looked at.
  size_t remove_repeats(const std::function<bool(const Cut&)>& extra, long long* visits);
  // Takes out the cuts of `origin` that say no more than another cut held: the same columns, coefficients equal up to
  // a factor (1e-9 relative) and a side no weaker. Of two such cuts of `origin` the first stays. Returns how many left;
  // *of_other (optional): those equal to a cut of the origin `other` and to none of a third one. Adds its work to *work.
  int drop_repeats(const char* origin, const char* other, int* of_other, long long* work);
  // Takes out every cut of `origin`.
  void drop_origin(const char* origin);
  // The last select(): candidates, rejected as too parallel, left over at the max_cuts limit.
  struct SelectStats {
    int candidates = 0, parallel = 0, over_limit = 0;
  };
  const SelectStats& select_stats() const { return sstats_; }

 private:
  const MipProblem& p_;
  CutPoolOptions opt_;
  std::vector<Cut> cuts_;
  double cnorm_ = -1.0;  // ||c||^2, computed on the first add
  SelectStats sstats_;
};

}  // namespace milp
