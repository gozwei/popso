#include "milp/cuts/cut_loop.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_set>

#include "milp/core/interrupt.hpp"
#include "milp/core/once_switch.hpp"
#include "milp/core/worker_pool.hpp"
#include "milp/core/work.hpp"
#include "milp/cuts/cancel_agg.hpp"
#include "milp/cuts/cover_seq.hpp"
#include "milp/cuts/imp_clique.hpp"
#include "milp/cuts/mcf.hpp"
#include "milp/cuts/order_cycle.hpp"
#include "milp/cuts/row_hull.hpp"
#include "milp/search/obj_step.hpp"

namespace milp {

namespace {

// MILP_CUTLOOP_FRESH (CutLoopFreshCounts) and its test override (-1: the environment).
std::atomic<long long> g_fresh_tests{0}, g_fresh_closed{0}, g_fresh_fixings{0}, g_fresh_singular{0};
std::atomic<int> g_fresh_override{-1};
// The RLT stage (RltStageCounts): stages that asked the separator, those kept, those extended past a budget and those
// of them undone; the microseconds and the work of those undone, their largest share of the root's work.
std::atomic<long long> g_rlt_tried{0}, g_rlt_kept{0}, g_rlt_extended{0}, g_rlt_in_vain{0};
std::atomic<long long> g_rlt_undone_us{0}, g_rlt_undone_work{0};
std::atomic<double> g_rlt_undone_share{0.0};
// MILP_CUT_OFF_KEEP (CutOffKeepCounts).
std::atomic<long long> g_cut_off_loops{0}, g_cut_off_roots{0}, g_cut_off_kept{0};

bool cuts_disabled_by_env() {
#ifdef _MSC_VER
#pragma warning(suppress : 4996)
#endif
  const char* v = std::getenv("MILP_NO_CUTS");
  return v && *v && std::strcmp(v, "0") != 0;
}

// MILP_RLT: 0 off; 1 the RLT separator in every round of every cut loop; 2 the same, and its rows with a basic logical
// leave at the end of the loop; 3 a second stage after the main search's root loops (CutLoopOptions::rlt_stage); 4 the
// same, entered only when a probe within a small share of the root's work shows its gain (rlt_budget); any other value
// as 1.
int rlt_mode() {
  static const int mode = [] {
#ifdef _MSC_VER
#pragma warning(suppress : 4996)
#endif
    const char* v = std::getenv("MILP_RLT");
    if (!v || !*v || *v == '0') return 0;
    const int k = std::atoi(v);
    return k >= 2 && k <= 4 ? k : 1;
  }();
  return mode;
}

// MILP_DEBUG_SOL: file with a known optimal point, one value per column.
std::vector<double> load_debug_solution(Index n) {
#ifdef _MSC_VER
#pragma warning(suppress : 4996)
#endif
  const char* f = std::getenv("MILP_DEBUG_SOL");
  std::vector<double> x;
  if (!f) return x;
#ifdef _MSC_VER
#pragma warning(suppress : 4996)
#endif
  std::FILE* fp = std::fopen(f, "r");
  if (!fp) return x;
  double v;
  while (std::fscanf(fp, "%lf", &v) == 1) x.push_back(v);
  std::fclose(fp);
  if (static_cast<Index>(x.size()) != n) x.clear();
  return x;
}

// The known point is only meaningful if it lies within the problem's column
// bounds (sub-MIPs restrict bounds, so the global optimum is usually outside).
void drop_if_outside(const MipProblem& p, std::vector<double>& x) {
  for (Index j = 0; j < static_cast<Index>(x.size()); ++j) {
    if (x[j] < p.col_lb[j] - 1e-6 || x[j] > p.col_ub[j] + 1e-6) {
      x.clear();
      return;
    }
  }
  // Sub-MIPs may also add rows (local branching) that exclude the point.
  if (!x.empty() && p.max_violation(x) > 1e-6) x.clear();
}

// A round's separation with ctx.threads > 1: seps[s]->separate(ctx, out[s]) for s in calls, its wall time in
// time[s], the same cuts as one after the other. Separators share only read-only state (problem, CutData, LP
// matrices, bounds, duals, ctx.x), except those that read tableau rows (Separator::uses_tableau). Those run in
// one task in their order. If the LP's factor is not current, their first tableau row borders or refactorizes
// it, and a refactorization of a singular basis replaces basis columns (it moves their values, ctx.x). When the
// first called separator reads the tableau, its part before the first tableau row runs here
// (Separator::begin_tableau) and then the factor is made current, as its first tableau row would; otherwise the
// called separators up to the last tableau reader run first on this thread, in order. c-MIR
// (Separator::uses_threads) runs after the tasks with all threads. Tasks: longest first by `last` (the times so
// far; the order of the tasks changes no cut). Work counted on the pool's threads (work::add: an LP
// refactorization) is added to this thread's count after the join.
void separate_round(const std::vector<std::unique_ptr<Separator>>& seps, const std::vector<size_t>& calls,
                    const SepaContext& ctx, std::unique_ptr<WorkerPool>& pool, const Timer& timer,
                    std::vector<std::vector<Cut>>& out, double* time, const double* last) {
  auto one = [&](size_t s) {
    const double ts = timer.elapsed();
    seps[s]->separate(ctx, out[s]);
    time[s] = timer.elapsed() - ts;
  };
  double begun = 0.0;  // the time of begin_tableau, added to the separator's time at the end
  if (!ctx.lp.factor_ready() && !calls.empty() && seps[calls[0]]->uses_tableau()) {
    const double ts = timer.elapsed();
    if (seps[calls[0]]->begin_tableau(ctx)) ctx.lp.make_factor_current();
    begun = timer.elapsed() - ts;
  }
  size_t first = 0;
  if (!ctx.lp.factor_ready()) {
    for (size_t k = 0; k < calls.size(); ++k) {
      if (seps[calls[k]]->uses_tableau()) first = k + 1;
    }
  }
  for (size_t k = 0; k < first; ++k) one(calls[k]);
  std::vector<std::vector<size_t>> tasks;
  std::vector<size_t> tableau, after;
  for (size_t k = first; k < calls.size(); ++k) {
    const size_t s = calls[k];
    if (seps[s]->uses_threads()) {
      after.push_back(s);
    } else if (seps[s]->uses_tableau()) {
      tableau.push_back(s);
    } else {
      tasks.push_back({s});
    }
  }
  if (!tableau.empty()) tasks.push_back(tableau);
  auto task_time = [&](const std::vector<size_t>& t) {
    double sum = 0.0;
    for (size_t s : t) sum += last[s];
    return sum;
  };
  std::stable_sort(tasks.begin(), tasks.end(),
                   [&](const std::vector<size_t>& a, const std::vector<size_t>& b) { return task_time(a) > task_time(b); });
  std::vector<long long> task_work(tasks.size(), 0);
  auto run = [&](int t) {
    work::Collect collect(&task_work[static_cast<size_t>(t)]);
    for (size_t s : tasks[static_cast<size_t>(t)]) one(s);
  };
  const int threads = std::max(1, ctx.threads);
  if (tasks.size() > 1) {
    if (!pool || pool->size() != threads) pool = std::make_unique<WorkerPool>(threads);
    pool->run(static_cast<int>(tasks.size()), run);
  } else if (!tasks.empty()) {
    run(0);
  }
  for (long long w : task_work) work::add(w);
  for (size_t s : after) one(s);
  if (begun > 0.0) time[calls[0]] += begun;
}

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// The first field in which two cuts differ (bitwise), or null.
const char* cut_difference(const Cut& a, const Cut& b) {
  if (a.idx != b.idx) return "indices";
  if (a.val.size() != b.val.size() ||
      (!a.val.empty() && std::memcmp(a.val.data(), b.val.data(), a.val.size() * sizeof(double)) != 0)) {
    return "coefficients";
  }
  if (!same_bits(a.rhs, b.rhs)) return "right-hand side";
  if (std::strcmp(a.origin, b.origin) != 0) return "origin";
  if (!same_bits(a.efficacy, b.efficacy) || !same_bits(a.score, b.score) || !same_bits(a.objpar, b.objpar) ||
      !same_bits(a.intsupport, b.intsupport)) {
    return "scores";
  }
  return nullptr;
}

// MILP_DEBUG_SEPA_PAR: the round's cuts and work counts from separate_round against those of the reference
// separators (called one after the other, one thread); aborts on the first difference.
void check_separation(const std::vector<std::unique_ptr<Separator>>& seps,
                      const std::vector<std::unique_ptr<Separator>>& ref, const std::vector<size_t>& calls,
                      const std::vector<std::vector<Cut>>& got, const std::vector<std::vector<Cut>>& want, int round,
                      bool factor_ready, const Logger& log) {
  size_t cuts = 0;
  for (size_t s : calls) {
    const std::vector<Cut>&a = got[s], &b = want[s];
    const char* what = nullptr;
    size_t k = 0;
    for (; k < a.size() && k < b.size() && !what; ++k) what = cut_difference(a[k], b[k]);
    if (what) {
      --k;
    } else if (a.size() != b.size()) {
      what = "number of cuts";
    } else if (seps[s]->work() != ref[s]->work()) {
      what = "work count";
    }
    if (what) {
      std::fprintf(stderr,
                   "MILP_DEBUG_SEPA_PAR: round %d, %s: %s differ (cut %zu; %zu cuts on the threads, %zu one after the "
                   "other; work %lld / %lld; LP factor %s at the round's start)\n",
                   round, seps[s]->name(), what, k, a.size(), b.size(), seps[s]->work(), ref[s]->work(),
                   factor_ready ? "current" : "not current");
      std::abort();
    }
    cuts += a.size();
  }
  log.log(2, "  MILP_DEBUG_SEPA_PAR: round %d: %zu separators, %zu cuts and the work counts the same (LP factor %s)\n",
          round, calls.size(), cuts, factor_ready ? "current" : "not current");
}

}  // namespace

// The RLT stage's call of cut_loop (CutLoopOptions::rlt_stage): the state of the loop it goes on from, and its result.
struct RltStage {
  std::vector<Cut> rows;            // the cuts in the LP's last rows
  std::vector<Cut> dropped;         // the loop's dropped cuts
  std::unique_ptr<Separator> sepa;  // the RLT separator, its relations built
  double need = 0.0;                // the gain of the bound that keeps the stage
  double loop_gain = 0.0;           // what the loop gained, with loop_rows cut rows (CutLoopOptions::rlt_row_share)
  size_t loop_rows = 0;
  bool degenerate = false;          // the loop's initial LP was dual degenerate (no expensive separation)
  long long work = 0, work_cap = 0;  // LP and separators, the work before this call included
  long long work_cap_kept = 0;       // the cap once the gain reached need
  // Results: the stage is to be kept; a round's LP was infeasible or cut off; its gain was enough, but not for the
  // rows it adds; RLT cuts among the LP's cut rows at the end of the rounds, and those of them with a nonbasic
  // logical; the cut rows it leaves.
  bool keep = false, cut_off = false, rows_too_many = false;
  int rlt_rows = 0, rlt_binding = 0;
  size_t rows_left = 0;
  // The probe before the stage (CutLoopOptions::rlt_budget): rounds of the RLT separator alone, `found` its cuts for
  // the first one. They end at the work cap or once the bound, read during the re-solves too, has risen by sign_at
  // (< 0: never): sign. best: the largest rise seen; marks: the work at which it first reached kMarks times need.
  static constexpr double kMarks[6] = {0.1, 0.25, 0.5, 1.0, 2.0, 4.0};
  bool probe = false, sign = false;
  double sign_at = -1.0, best = 0.0;
  std::vector<Cut> found;
  long long marks[6] = {-1, -1, -1, -1, -1, -1};
  void see(double rise, long long at) {
    if (!std::isfinite(rise)) return;
    best = std::max(best, rise);
    for (int k = 0; k < 6; ++k) {
      if (marks[k] < 0 && rise >= kMarks[k] * need) marks[k] = at;
    }
    if (sign_at >= 0.0 && rise >= sign_at) sign = true;
  }
};

bool cutloop_fresh_enabled() {
  static const bool env = [] {
    const char* v = std::getenv("MILP_CUTLOOP_FRESH");
    return !v || *v != '0';  // on by default (T-0647)
  }();
  const int o = g_fresh_override.load(std::memory_order_relaxed);
  return o < 0 ? env : o != 0;
}

void set_cutloop_fresh(int mode) { g_fresh_override.store(mode, std::memory_order_relaxed); }

CutLoopFreshCounts cutloop_fresh_counts() {
  CutLoopFreshCounts c;
  c.tests = g_fresh_tests.load(std::memory_order_relaxed);
  c.closed = g_fresh_closed.load(std::memory_order_relaxed);
  c.fixings = g_fresh_fixings.load(std::memory_order_relaxed);
  c.singular = g_fresh_singular.load(std::memory_order_relaxed);
  return c;
}

RltStageCounts rlt_stage_counts() {
  RltStageCounts c;
  c.tried = g_rlt_tried.load(std::memory_order_relaxed);
  c.kept = g_rlt_kept.load(std::memory_order_relaxed);
  c.extended = g_rlt_extended.load(std::memory_order_relaxed);
  c.in_vain = g_rlt_in_vain.load(std::memory_order_relaxed);
  c.undone_seconds = 1e-6 * static_cast<double>(g_rlt_undone_us.load(std::memory_order_relaxed));
  c.undone_work = g_rlt_undone_work.load(std::memory_order_relaxed);
  c.undone_share = g_rlt_undone_share.load(std::memory_order_relaxed);
  return c;
}

CutOffKeepCounts cut_off_keep_counts() {
  CutOffKeepCounts c;
  c.loops = g_cut_off_loops.load(std::memory_order_relaxed);
  c.roots = g_cut_off_roots.load(std::memory_order_relaxed);
  c.kept = g_cut_off_kept.load(std::memory_order_relaxed);
  return c;
}

bool rlt_stage_enabled() { return rlt_mode() == 3 || rlt_mode() == 4; }

bool root_metric_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("MILP_ROOT_METRIC");
    return v && *v && *v != '0';
  }();
  return on;
}

CutLoopStats root_cut_loop(const MipProblem& p, DualSimplex& lp, const SolverParams& params, const Logger& log,
                           const Timer& timer, double cutoff, CutData* data, bool sub_mip,
                           std::vector<Cut>* dropped, const std::function<void(const DualSimplex&)>& on_lp,
                           const std::atomic<bool>* stop, const std::function<double()>& cutoff_fn,
                           int max_rounds, const std::function<bool(double)>& gap_closed, long long prior_iterations,
                           const std::function<bool(long long)>& lp_checkpoint, long long checkpoint_every,
                           int threads,
                           const std::function<Index(std::vector<double>&, std::vector<double>&, std::vector<Index>&)>&
                               fix_fn,
                           bool time_share, bool obj_integral, const std::vector<double>* debug_point,
                           bool first_root, double obj_step, const std::function<int()>& probe_threads, const bool* quit,
                           long long prior_work, bool restart_root) {
  if (cuts_disabled_by_env()) return CutLoopStats{};
  CutLoopOptions opt;
  opt.debug_point = debug_point;
  opt.first_root = first_root;
  opt.restart_root = restart_root;
  opt.mir_retry = first_root && mir_retry_enabled();
  opt.threads = threads;
  opt.fix_fn = fix_fn;
  opt.on_lp = on_lp;
  opt.quit = quit;
  opt.prior_work = prior_work;
  opt.initial_checkpoint = lp_checkpoint;
  opt.checkpoint_every = checkpoint_every;
  opt.prior_iterations = prior_iterations;
  // Reduced-cost fixing between rounds: opt-in (MILP_CUTLOOP_RCFIX=1). Small root gains only
  // (mzzv42z, ns1830653), and Gomory cuts derived from the fixed bounds are valid below the cutoff
  // only, which root restarts (cut rows become model rows) would have to respect.
  static const bool rcfix = [] { const char* v = std::getenv("MILP_CUTLOOP_RCFIX"); return v && *v && *v != '0'; }();
  if (rcfix) opt.cutoff_fn = cutoff_fn;
  static const bool gap_stop = [] { const char* v = std::getenv("MILP_CUT_GAP_STOP"); return !v || *v != '0'; }();
  if (gap_stop) opt.gap_closed = gap_closed;
  opt.stop = stop;
  opt.zerohalf = !sub_mip;
  if (const char* v = std::getenv("MILP_MCF")) opt.mcf = *v != '0';
  opt.row_hull = row_hull_mode() == 2 || (row_hull_mode() == 1 && !sub_mip);
  opt.cover_seq = first_root && !sub_mip && max_rounds < 0 && cover_seq_enabled();
  opt.imp_clique = first_root && !sub_mip && max_rounds < 0 && imp_clique_enabled();
  opt.tol = params.tol;
  // Spend at most a fifth of the remaining time on cuts, not counting the initial LP solve
  // (needed anyway; on large models it can take most of that fifth).
  // time_share false (deterministic mode, MILP_DET_NO_CLOCK; T-0072): no share of the time left, only the time
  // limit, which stops the loop as it stops the search. A share binds at another round on a slower machine
  // (k1mushroom, -t 2400 at 4x the time per step: round 52's re-solve hit it, 98 rounds at normal speed). The loop's
  // own work rules bound it as they do without a time limit: max_rounds, the cheap rounds' LP iterations, the
  // re-solve cap (resolve_work_min), the flat and plateau work.
  if (is_finite(params.time_limit)) {
    if (time_share) {
      opt.time_limit = timer.elapsed() + 0.2 * (params.time_limit - timer.elapsed());
      opt.time_share = 0.2;
    } else {
      opt.time_limit = params.time_limit;
    }
    opt.total_time_limit = params.time_limit;
  }
  // Flat rounds on large models with expensive separation (neos-960392: 12 rounds of ~0.5-1 s, bound
  // never moved) are capped by time; the bin packing like models they are for have cheap rounds.
  if (!params.deterministic) opt.flat_time_factor = 3.0;
  if (const char* v = std::getenv("MILP_FLAT_TIME")) opt.flat_time_factor = std::atof(v);
  // MILP_FLAT_WORK = f (default 3; 0: the time cap above): that cap in work units, in both modes (a
  // wall-clock cap moves with the machine's load: neos-3381206-awhea's 7 flat rounds before its bound moves
  // take 0.4-0.8 s unloaded and more than the 1 s floor loaded, and then the tree cannot close 415 -> 453;
  // --deterministic had no cap: neos-960392 15 rounds, now 4). MILP_FLAT_WORK_MIN: the floor.
  opt.flat_work_factor = 3.0;
  if (const char* v = std::getenv("MILP_FLAT_WORK")) opt.flat_work_factor = std::atof(v);
  if (const char* v = std::getenv("MILP_FLAT_WORK_MIN")) opt.flat_work_min = std::atof(v);
  // MILP_SEPA_WORK=0: the loop's work estimates the separation as Gomory's (no Separator::work() counts);
  // MILP_PLATEAU_WORK=0: no work cap on plateaus after the bound moved; MILP_SEPA_BACKOFF=0: no separator
  // backoff, MILP_SEPA_BACKOFF_WORK: its minimum call work (CutLoopOptions).
  if (const char* v = std::getenv("MILP_SEPA_WORK")) opt.sepa_work = *v != '0';
  if (const char* v = std::getenv("MILP_PLATEAU_WORK")) opt.plateau_work = *v != '0';
  if (const char* v = std::getenv("MILP_SEPA_BACKOFF")) opt.backoff = *v != '0';
  if (const char* v = std::getenv("MILP_SEPA_BACKOFF_WORK")) opt.backoff_work = std::atof(v);
  if (const char* v = std::getenv("MILP_CHEAP_ROUNDS")) opt.max_rounds_cheap = std::atoi(v);
  // MILP_CHEAP_SEP = f (opt-in; 0: off): CutLoopOptions::cheap_sep_factor.
  if (const char* v = std::getenv("MILP_CHEAP_SEP")) opt.cheap_sep_factor = std::atof(v);
  // MILP_CHEAP_GAP = f (default 0.02 since T-0583, the root-time bundle; 0: off, as before; T-0278):
  // CutLoopOptions::cheap_gap against the search's cutoff (cutoff_fn:
  // in deterministic mode the one at the start of the loop). MILP_CHEAP_GAP_ROUNDS: cheap_gap_rounds (default 20),
  // MILP_CHEAP_GAP_STEP=0: no integer step exception (cheap_gap_step).
  static const double cheap_gap = [] { const char* v = std::getenv("MILP_CHEAP_GAP"); return v && *v ? std::atof(v) : 0.02; }();
  if (cheap_gap > 0.0 && cutoff_fn) {
    opt.cheap_gap = cheap_gap;
    opt.cheap_gap_cutoff_fn = cutoff_fn;
    opt.obj_integral = obj_integral;
    opt.obj_step = obj_step;
    if (const char* v = std::getenv("MILP_CHEAP_GAP_ROUNDS")) opt.cheap_gap_rounds = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("MILP_CHEAP_GAP_STEP")) opt.cheap_gap_step = *v != '0';
  }
  if (const char* v = std::getenv("MILP_MAX_CUTS")) opt.max_cuts_per_round = std::atoi(v);
  if (const char* v = std::getenv("MILP_CHEAP_RECENT_REL")) opt.cheap_recent_rel = std::atof(v);
  // MILP_CUT_AGE = k: slack cut rows stay for k further slack re-solves (0: removed at the first).
  if (const char* v = std::getenv("MILP_CUT_AGE")) opt.cut_age = std::atoi(v);
  // Slow roots (default; MILP_SLOW_ROOT=0 switches it off): CutLoopOptions::resolve_work_min
  // (MILP_SLOW_ROOT_CUT, default 5e9) and resolve_work_rel (MILP_SLOW_ROOT_CUT_REL, default 1). supportcase22
  // (259962 rows, ~240 iterations/s): the first round's re-solve ran 59 s into the loop's time limit and was
  // discarded.
  if (const char* v = std::getenv("MILP_SLOW_ROOT"); !v || !*v || *v != '0') {
    opt.resolve_work_min = 5e9;
    if (const char* c = std::getenv("MILP_SLOW_ROOT_CUT")) opt.resolve_work_min = std::atof(c);
    if (const char* c = std::getenv("MILP_SLOW_ROOT_CUT_REL")) opt.resolve_work_rel = std::atof(c);
  }
  if (!sub_mip) {
    // MILP_CUT_PROBE_PAR (1 by default; T-1193): 1 the cut probing on the threads that are free, the same data; 2 also
    // none of it once the incumbent closes the gap.
    if (const double par = once_switch(OnceSwitch::CutProbePar); par >= 1.0) {
      opt.probe_threads = probe_threads;
      opt.probe_gap_stop = par >= 2.0;
    }
    // Flat root loops (default; MILP_DEGEN_MOVES=0 MILP_FLAT_CUTS=0 switch them off): degenerate moves after the
    // rounds while the bound has not moved (bit 4), and the binding cuts of such a loop stay when the moves
    // at least halved the fractional count. Only on models with at least flat_frac of the free integer columns
    // fractional at the first LP (CMS750_4: 19%, 60-113 s and 34-126k nodes -> 3-6 s and 45-277 nodes).
    opt.degen_moves = 4;
    opt.flat_cuts = 1;
    if (const char* v = std::getenv("MILP_DEGEN_MOVES")) opt.degen_moves = std::atoi(v);
    if (const char* v = std::getenv("MILP_FLAT_CUTS")) opt.flat_cuts = std::atoi(v);
    if (const char* v = std::getenv("MILP_FLAT_KEEP")) opt.flat_keep = std::atof(v);
    if (const char* v = std::getenv("MILP_FLAT_MORE")) opt.flat_more = std::atof(v);
    if (const char* v = std::getenv("MILP_FLAT_ROWS")) opt.flat_rows = std::atof(v);
    if (const char* v = std::getenv("MILP_FLAT_FRAC")) opt.flat_frac = std::atof(v);
    if (rlt_stage_enabled()) {
      opt.rlt_stage = true;
      if (rlt_mode() == 4) {
        opt.rlt_budget = 0.029;
        if (const char* v = std::getenv("MILP_RLT_BUDGET")) opt.rlt_budget = std::atof(v);
        if (const char* v = std::getenv("MILP_RLT_SIGN")) opt.rlt_sign = std::atof(v);
      }
      opt.rlt_cutoff_fn = cutoff_fn;
      if (const char* v = std::getenv("MILP_RLT_GAIN")) opt.rlt_gain = std::atof(v);
      if (const char* v = std::getenv("MILP_RLT_ROUNDS")) opt.rlt_rounds = std::atoi(v);
      if (const char* v = std::getenv("MILP_RLT_WORK")) opt.rlt_work = std::atof(v);
      if (const char* v = std::getenv("MILP_RLT_WORK_MIN")) opt.rlt_work_min = std::atof(v);
      if (const char* v = std::getenv("MILP_RLT_ROUNDS_KEPT")) opt.rlt_rounds_kept = std::atoi(v);
      if (const char* v = std::getenv("MILP_RLT_WORK_KEPT")) opt.rlt_work_kept = std::atof(v);
      if (const char* v = std::getenv("MILP_RLT_WORK_KEPT_MIN")) opt.rlt_work_kept_min = std::atof(v);
      if (const char* v = std::getenv("MILP_RLT_ROWSHARE")) opt.rlt_row_share = std::atof(v);
      if (const char* v = std::getenv("MILP_RLT_ONLY")) opt.rlt_only = *v && *v != '0';
    }
  }
  if (max_rounds >= 0) {
    opt.max_rounds = std::min(opt.max_rounds, max_rounds);
    opt.max_rounds_cheap = 0;
  }
  return cut_loop(p, lp, opt, log, timer, cutoff, nullptr, data, dropped);
}

CutLoopStats cut_loop(const MipProblem& p, DualSimplex& lp, const CutLoopOptions& opt_in, const Logger& log,
                      const Timer& timer, double cutoff, std::vector<Cut>* all_cuts, CutData* shared_data,
                      std::vector<Cut>* dropped_out) {
  CutLoopOptions opt = opt_in;
  CutLoopStats stats;
  const Index n = p.num_cols(), m0 = p.num_rows();
  LpOptions lpo;
  lpo.tol = opt.tol;
  lpo.objective_cutoff = cutoff;
  auto solve = [&]() {
    lpo.time_limit = std::max(0.0, opt.time_limit - timer.elapsed());
    return lp.solve(lpo);
  };
  const long long iters_start = lp.iterations();
  const long long lp_work_start = lp.work();
  const double t_lp0 = timer.elapsed();
  lpo.checkpoint = opt.initial_checkpoint;
  lpo.checkpoint_every = opt.checkpoint_every;
  lpo.first_root = opt.first_root, lpo.restart_root = opt.restart_root;  // the initial solve only
  if (opt.time_share > 0.0 && is_finite(opt.total_time_limit)) {
    // The initial solve gets the whole remaining time; the share counts from its end.
    lpo.time_limit = std::max(0.0, opt.total_time_limit - timer.elapsed());
    const LpStatus st = lp.solve(lpo);
    stats.initial_infeasible = st == LpStatus::Infeasible;
    if (st != LpStatus::Optimal) return stats;
    const double now = timer.elapsed();
    opt.time_limit = std::max(opt.time_limit, now + opt.time_share * (opt.total_time_limit - now));
  } else if (const LpStatus st = solve(); st != LpStatus::Optimal) {
    stats.initial_infeasible = st == LpStatus::Infeasible;
    return stats;
  }
  lpo.checkpoint = nullptr;
  lpo.first_root = lpo.restart_root = false;
  const long long iters0 = lp.iterations();
  const long long lp_work_initial = lp.work() - lp_work_start + opt.prior_work;
  if (opt.on_lp) opt.on_lp(lp);
  if (opt.quit && *opt.quit) return stats;
  auto metric = [&](const char* at, int round) {  // MILP_ROOT_METRIC
    if (!opt.first_root || !root_metric_enabled()) return;
    const double z = lp.objective();
    const double safe = lp.factor_ready() ? lp.safe_bound(lp.row_duals(), opt.tol.dual_feas) : -kInf;
    log.log(1, "ROOTMETRIC at=%s round=%d lp=%.17g safe=%.17g work=%lld iters=%lld rows=%d\n", at, round,
            p.display_sense * (z + p.offset), p.display_sense * (safe + p.offset), work::now(), lp.iterations(),
            static_cast<int>(lp.num_rows()));
  };
  metric("initial", 0);
  const double t_lp_end = timer.elapsed(), initial_lp_time = t_lp_end - t_lp0;
  stats.initial_lp_time = initial_lp_time;
  log.log(2, "  initial LP: %lld iterations, %.2fs (%d rows, %d cols)\n", iters0 - iters_start, initial_lp_time,
          static_cast<int>(lp.num_rows()), static_cast<int>(lp.num_cols()));
  // Work of the loop after the initial solve (flat_work_factor): the cut probing budget (its time counts for
  // the time cap too), per round the re-solve's iterations x (rows + columns) plus the separation: the work
  // the separators count (Separator::work(): Gomory's tableau rows, c-MIR's aggregations), or with
  // sepa_work off estimated as Gomory's: a tableau row (a BTRAN and a pass over the row matrix) for each
  // fractional integer column, at most 500 (neos-960392: a flat round costs ~0.4x the initial solve, mostly
  // Gomory).
  const long long init_iters = iters0 - iters_start + std::max<long long>(0, opt.prior_iterations);
  const double initial_work = static_cast<double>(init_iters) * static_cast<double>(lp.num_rows() + n);
  int cap_retries = 0;  // MILP_CUT_RETRY
  const long long resolve_cap =
      opt.resolve_work_min > 0.0
          ? static_cast<long long>(std::max(opt.resolve_work_min, opt.resolve_work_rel * std::max(static_cast<double>(lp.work()), initial_work)))
          : 0;
  if (resolve_cap > 0) log.log(2, "  slow root: LP work so far %.3g (initial solve %.3g), re-solve cap %.3g\n", static_cast<double>(lp.work()), initial_work,
                               static_cast<double>(resolve_cap));
  double loop_work = 0.0;
  double plateau_work = 0.0;  // loop work of the rounds since the bound last moved
  double lp_time = 0.0;
  int extra_rounds = 0;
  double obj = lp.objective();
  stats.bound_before = stats.bound_after = obj;
  // Global bound tightenings against the cutoff (CutLoopOptions::fix_fn), after the initial solve and before
  // each round: kept in the LP, which is re-solved. 0: nothing changed, 1: changed (LP optimal again), 2: the LP
  // is not optimal any more (infeasible or cut off: no improving point is left; or a failure): no more rounds.
  std::vector<double> fx_lb, fx_ub;
  std::vector<Index> fx_cols;
  double fix_gain = 0.0;  // bound gained by these re-solves (not by cuts)
  std::vector<char> rc_changed(n, 0);  // reduced-cost fixing below
  std::vector<std::pair<Index, std::pair<double, double>>> rc_saved;  // column, original bounds
  auto global_fix = [&]() -> int {
    if (!opt.fix_fn) return 0;
    fx_lb.resize(n), fx_ub.resize(n);
    for (Index j = 0; j < n; ++j) fx_lb[j] = lp.col_lower(j), fx_ub[j] = lp.col_upper(j);
    fx_cols.clear();
    if (opt.fix_fn(fx_lb, fx_ub, fx_cols) == 0 || fx_cols.empty()) return 0;
    for (Index j : fx_cols) {
      lp.set_col_bounds(j, fx_lb[j], fx_ub[j]);
      if (!rc_changed[j]) continue;
      // Restored at the end only as far as the new bounds allow.
      for (auto& [c, b] : rc_saved) {
        if (c == j) b.first = std::max(b.first, fx_lb[j]), b.second = std::min(b.second, fx_ub[j]);
      }
    }
    stats.global_fixed += static_cast<long long>(fx_cols.size());
    const long long it0 = lp.iterations();
    const double before = lp.objective();
    const LpStatus st = solve();
    log.log(2, "  objective propagation with cliques: %zu columns fixed, LP %s %.10g -> %.10g, %lld iterations\n",
            fx_cols.size(), to_string(st), p.display_sense * (before + p.offset), p.display_sense * (lp.objective() + p.offset),
            lp.iterations() - it0);
    if (st != LpStatus::Optimal) return 2;
    if (opt.on_lp) opt.on_lp(lp);
    fix_gain += lp.objective() - before;
    obj = lp.objective();
    stats.bound_after = obj;
    return 1;
  };
  // MILP_SAFE_OBJINT (on by default; off, closing_tol is kInf): the LP's objective z ends the rounds only as far as its
  // safe bound closes the gap too, since the node is closed on that one (the rounds left out would have to make up
  // for it). MILP_SAFE_CONTOBJ (on by default): the same for a continuous objective, where the gap asked is below the
  // old trust.
  auto gap_closed_at = [&](double z) {
    if (!opt.gap_closed || !opt.gap_closed(z)) return false;
    if (!is_finite(lp.closing_tol(z))) return true;
    if (!cutloop_fresh_enabled() || lp.factor_ready()) return opt.gap_closed(lp.safe_objective(opt.tol.dual_feas));
    g_fresh_tests.fetch_add(1, std::memory_order_relaxed);
    if (!lp.refresh_factor()) {  // no duals of this basis: not closed
      g_fresh_singular.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (!opt.gap_closed(lp.safe_objective(opt.tol.dual_feas))) return false;
    g_fresh_closed.fetch_add(1, std::memory_order_relaxed);
    return true;
  };
  if (const int g = global_fix(); g == 2 || (g == 1 && gap_closed_at(obj))) {
    if (g == 1) log.log(2, "  gap closed by the incumbent, no round\n");
    return stats;
  }

  RltStage* const stage = opt.in_stage;  // this call is the RLT stage of another (below)
  long long order_detect = 0;  // MILP_ORDER_CYCLE: the detection's work (no separate() call counts it: added below, once)
  auto make_separators = [&] {
    std::vector<std::unique_ptr<Separator>> seps;
    if (stage && (opt.rlt_only || stage->probe)) {
      seps.push_back(std::move(stage->sepa));
      return seps;
    }
    if (opt.gomory) seps.push_back(make_gomory_separator());
    if (opt.cover) seps.push_back(make_cover_separator());
    if (opt.mir) seps.push_back(make_mir_separator());
    if (opt.mir && std::getenv("MILP_ROOT_TMIR")) seps.push_back(make_tableau_mir_separator());
    if (opt.mcf) seps.push_back(make_mcf_separator());
    if (opt.mir && cancel_agg_enabled()) seps.push_back(make_cancel_agg_separator());  // MILP_CANCEL_AGG
    if (opt.row_hull) seps.push_back(make_row_hull_separator());
    if (opt.clique) seps.push_back(make_clique_separator());
    if (opt.implied_bound && !std::getenv("MILP_NO_IMPLBD")) seps.push_back(make_implied_bound_separator());
    if (opt.zerohalf && !std::getenv("MILP_NO_ZEROHALF")) seps.push_back(make_zerohalf_separator());
    if (stage) seps.push_back(std::move(stage->sepa));
    else if (rlt_mode() == 1 || rlt_mode() == 2) seps.push_back(make_rlt_separator());
    if (!p.quad_rows.empty()) seps.push_back(make_quad_oa_separator());  // outer approximation of quadratic rows
    if (opt.order_cycle && order_cycle_enabled()) {  // MILP_ORDER_CYCLE: none where the order rows close no cycle
      if (std::unique_ptr<Separator> s = make_order_cycle_separator(p, &order_detect)) seps.push_back(std::move(s));
    }
    if (const char* only = std::getenv("MILP_ONLY_SEPA")) {
      // Diagnostics: keep only the named separators (comma list, e.g. "mir,implbd").
      const std::string list = std::string(",") + only + ",";
      seps.erase(std::remove_if(seps.begin(), seps.end(),
                                [&](const std::unique_ptr<Separator>& s) {
                                  return list.find(std::string(",") + s->name() + ",") == std::string::npos;
                                }),
                 seps.end());
    }
    return seps;
  };
  std::vector<std::unique_ptr<Separator>> seps = make_separators();
  if (seps.empty()) return stats;
  // MILP_COVER_SEQ: on once the first completed round had a violated cut of the cover separator.
  size_t cover_at = seps.size();
  for (size_t s = 0; s < seps.size(); ++s) {
    if (opt.cover_seq && std::strcmp(seps[s]->name(), "cover") == 0) cover_at = s;
  }
  // MILP_MCF_YIELD_STOP: the network separator, told its module cuts' yield after each round.
  size_t yield_at = seps.size();
  for (size_t s = 0; s < seps.size(); ++s) {
    if (mcf_yield_stop_enabled() && mcf_modules_enabled() && std::strcmp(seps[s]->name(), "mcf") == 0) yield_at = s;
  }
  int cover_seq_state = opt.cover_seq ? 0 : -1;  // 0: no round completed yet, 1: on, -1: off
  CoverSeqCounts seq_counts;
  // MILP_IMP_CLIQUE: on once the first completed round had a violated cut of the implied bound separator.
  size_t implbd_at = seps.size();
  for (size_t s = 0; s < seps.size(); ++s) {
    if (opt.imp_clique && std::strcmp(seps[s]->name(), "implbd") == 0) implbd_at = s;
  }
  int imp_clique_state = implbd_at < seps.size() ? 0 : -1;  // 0: no round completed yet, 1: on, -1: off
  ImpCliqueCounts imp_counts;
  // MILP_DEBUG_SEPA_PAR=1 (a diagnostic, off; root cut loops with threads): every round is also separated by a
  // second set of the same separators, one after the other on this thread with one thread, after the round's
  // own separation; the run aborts on the first cut (or work count) that differs (check_separation). Read per
  // loop (the unit test sets it).
  // (Not in the RLT stage: its RLT separator has been called before.)
  const char* sepa_env = opt.threads > 1 && !stage ? std::getenv("MILP_DEBUG_SEPA_PAR") : nullptr;
  const bool sepa_check = sepa_env && *sepa_env && *sepa_env != '0';
  std::vector<std::unique_ptr<Separator>> ref_seps;
  if (sepa_check && opt.threads > 1) ref_seps = make_separators();
  CutData local_data;
  if (!shared_data) local_data.build(p);
  CutData& data = shared_data ? *shared_data : local_data;
  if ((opt.clique || opt.implied_bound) && !data.probed) {
    const long long nnz = static_cast<long long>(p.A.index.size());
    static const char* env_work = std::getenv("MILP_PROBE_WORK");
    const long long work = opt.probe_work >= 0 ? opt.probe_work
                           : env_work           ? std::atoll(env_work)
                                                : std::clamp<long long>(2000 * nnz, 1000000LL, 500000000LL);
    const double t0 = timer.elapsed();
    if (opt.probe_gap_stop && gap_closed_at(lp.objective())) {
      log.log(2, "  gap closed by the incumbent, no cut probing\n");
    } else {
      // At the time limit the probing stops (its work budget alone took up to 6.5 s on fiball at 1 thread: a
      // 10 s limit overran by 10 s on a loaded machine).
      const ProbeRun run = data.probe(
          p, lp.x(), work,
          [&] { return timer.elapsed() > opt.total_time_limit || (opt.probe_gap_stop && gap_closed_at(lp.objective())); },
          opt.probe_threads);
      loop_work += static_cast<double>(work);  // its budget (counted by the time cap too)
      log.log(2, "  cut probing: %zu implied bounds, %zu literal conflicts, %zu implied variable bounds, %.2fs\n",
              data.probe_imps.size(), data.conflict_lit.size() / 2, data.num_implied_vbs, timer.elapsed() - t0);
      log.log(run.on_threads > 0 ? 2 : 3,
              "  cut probing: %zu binaries (%.3g entries), %zu of them on up to %d threads, %zu more past the end, %.4fs\n",
              run.probes, static_cast<double>(run.work), run.on_threads - run.beyond, run.threads, run.beyond,
              timer.elapsed() - t0);
      if (data.num_huge_derived > 0) {
        log.log(2, "  cut probing: %zu derived bound candidates beyond +-%g left out\n", data.num_huge_derived,
                CutData::kMaxDerived);
      }
    }
  }

  CutPoolOptions popt;
  // Cuts per round: a tenth of the columns, between 50 and MILP_CUT_CAP (default 500). buildingenergy (141835
  // columns) finds 25000 violated single-row c-MIR cuts per round: with 500 its bound stands still for four
  // rounds and the loop gives up at 33246.2; with 5000 two rounds reach 33273.1 (optimum 33283.85).
  static const int cut_cap = [] { const char* v = std::getenv("MILP_CUT_CAP"); return v ? std::max(50, std::atoi(v)) : 500; }();
  popt.max_cuts = opt.max_cuts_per_round > 0 ? opt.max_cuts_per_round : std::clamp<int>(n / 10, 50, cut_cap);
  // Density limit: a quarter of the columns, but at least twice the longest problem row.
  Index max_row = 0;
  {
    std::vector<Index> len(m0, 0);
    for (Index i : p.A.index) ++len[i];
    for (Index l : len) max_row = std::max(max_row, l);
  }
  popt.max_nnz = std::max<Index>({50, n / 4 + 20, 2 * max_row});
  popt.set_dense(p, true);
  const Index dense_len_set = popt.dense_len;
  if (const char* v = std::getenv("MILP_SEL_HYBRID")) popt.hybrid = *v && *v != '0';
  if (const char* v = std::getenv("MILP_SEL_PAR")) popt.max_parallelism_weak = std::atof(v);
  if (const char* v = std::getenv("MILP_SEL_PARGOOD")) popt.max_parallelism = std::atof(v);
  if (const char* v = std::getenv("MILP_SEL_GOOD")) popt.good_score = std::atof(v);
  if (const char* v = std::getenv("MILP_SEL_OBJW")) popt.obj_weight = std::atof(v);
  if (const char* v = std::getenv("MILP_SEL_INTW")) popt.int_weight = std::atof(v);
  // Cut rows: up to max(1000, 2 m0); sparse cuts up to twice that while their nonzeros
  // stay below twice those of the problem (degenerate models may need a cut per bin and pattern).
  const Index max_cut_rows = std::max<Index>(1000, 2 * m0);
  const long long max_cut_nnz = 2 * static_cast<long long>(p.A.index.size());
  std::vector<double> history{obj};
  const Index r0 = lp.num_rows() - (stage ? static_cast<Index>(stage->rows.size()) : 0);
  // Rows the loop may remove (slack or useless cuts): from the first cut row, or only its own.
  const Index first_removable = opt.keep_rows ? r0 : m0;
  const Basis basis0 = lp.get_basis();  // optimal for the rows before the loop (restored below)
  std::vector<Cut> row_cuts;  // the cut in LP row r0 + k
  std::vector<Cut> dropped;   // cuts removed for slack, candidates for re-adding
  const size_t max_dropped = 20000;
  // MILP_CUT_TRACE=1 (diagnostics, verbosity 2): per round, the cuts re-added from the dropped list,
  // fresh cuts with the coefficients of a cut that was in the LP before (re-separated), the
  // selection's rejections and the removed rows by their age in rounds.
  static const bool trace = [] { const char* v = std::getenv("MILP_CUT_TRACE"); return v && *v && *v != '0'; }();
  std::vector<int> row_round;  // trace: round in which row_cuts[k] entered the LP
  std::unordered_set<uint64_t> seen_rows;
  long long tr_added = 0, tr_readded = 0, tr_resep = 0, tr_removed = 0;
  auto cut_hash = [](const Cut& c) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    for (size_t k = 0; k < c.idx.size(); ++k) {
      uint64_t b;
      std::memcpy(&b, &c.val[k], sizeof b);
      mix(static_cast<uint64_t>(c.idx[k])), mix(b);
    }
    return h;
  };
  // Cut row aging (cut_age = k > 0): a cut row whose logical is basic with slack stays in the LP until
  // k + 1 re-solves in a row found it slack (SCIP / HiGHS keep slack rows for 10 LP solves). Removing
  // it at the first slack re-solve (k = 0) churns: on tr12-30 most removed rows were added in the same
  // round, and a fifth of the added cuts were re-adds or re-separations of removed ones. Aged rows give
  // way when a full round would not fit below max_cut_rows. At the end of the loop (keep_age < 0) every
  // cut row with a basic logical leaves, also at zero slack (the LP optimum stays): aging leaves many
  // degenerate rows behind (mzzv11 with k = 10: 1926 cut rows instead of 579), and the tree's LPs keep
  // the root's cut rows. With only set, just this loop's rows of that separator (Cut::origin) are considered.
  std::vector<int> row_age;  // per row_cuts: consecutive slack re-solves
  if (stage) {
    row_cuts = std::move(stage->rows), dropped = std::move(stage->dropped);
    row_age.assign(row_cuts.size(), 0);
    if (trace) row_round.assign(row_cuts.size(), 1);
  }
  // Work of the loop in the units of work(): the LP's and the separators' (the RLT stage's cap).
  long long sep_units = 0;
  auto stage_work = [&] { return stage->work + (lp.work() - lp_work_start) + sep_units; };
  // The RLT stage: its RLT rows, and whether its gain pays for the cut rows it would leave (rlt_row_share). Each is
  // compared with the loop's: the gain with what the loop gained, the added rows with the loop's rows (at least 1% of
  // the model's: a few rows more on a loop that left a few cost nothing).
  auto stage_rows = [&](double gain) {
    stage->rlt_rows = stage->rlt_binding = 0;
    for (size_t k = 0; k < row_cuts.size(); ++k) {
      if (std::strcmp(row_cuts[k].origin, "rlt") != 0) continue;
      ++stage->rlt_rows;
      stage->rlt_binding += !lp.row_is_basic(r0 + static_cast<Index>(k));
    }
    stage->rows_left = row_cuts.size() - static_cast<size_t>(stage->rlt_rows - stage->rlt_binding);
    if (!(stage->loop_gain > 0.0) || stage->rows_left <= stage->loop_rows) return true;
    const double added = static_cast<double>(stage->rows_left - stage->loop_rows);
    const double rows = std::max({1.0, 0.01 * m0, static_cast<double>(stage->loop_rows)});
    return gain / stage->loop_gain >= opt.rlt_row_share * added / rows;
  };
  bool cut_off = false;  // a round's LP was infeasible or cut off
  auto remove_slack = [&](int keep_age, int round, int* age_hist, const char* only = nullptr) {
    std::vector<Index> slack_rows;
    std::vector<char> slack(lp.num_rows(), 0);
    for (Index i = first_removable; i < lp.num_rows(); ++i) {
      if (only && (i < r0 || std::strcmp(row_cuts[i - r0].origin, only) != 0)) continue;
      if (!lp.row_is_basic(i)) {
        if (i >= r0) row_age[i - r0] = 0;
        continue;
      }
      const double act = -lp.var_value(n + i), ub = -lp.var_lower(n + i);
      const bool is_slack = ub - act > 1e-6 * std::max(1.0, std::abs(ub)) || (keep_age < 0 && i >= r0);
      if (i >= r0) row_age[i - r0] = is_slack ? row_age[i - r0] + 1 : 0;
      if (is_slack && (i < r0 || row_age[i - r0] > keep_age)) slack_rows.push_back(i), slack[i] = 1;
    }
    if (keep_age > 0 &&
        lp.num_rows() - m0 - static_cast<Index>(slack_rows.size()) > max_cut_rows - popt.max_cuts) {
      for (Index i = r0; i < lp.num_rows(); ++i) {  // no room for a full round: all slack rows go
        if (!slack[i] && row_age[i - r0] > 0) slack_rows.push_back(i), slack[i] = 1;
      }
      std::sort(slack_rows.begin(), slack_rows.end());
    }
    lp.remove_rows(slack_rows);
    size_t w = 0;
    for (size_t k = 0; k < row_cuts.size(); ++k) {
      if (slack[r0 + k]) {
        if (trace) {
          const int age = round - row_round[k] + 1;  // removed rows by rounds in the LP: 1, 2, 3-5, 6+
          ++age_hist[age <= 1 ? 0 : age == 2 ? 1 : age <= 5 ? 2 : 3];
        }
        if (dropped.size() < max_dropped) dropped.push_back(std::move(row_cuts[k]));
      } else {
        if (w != k) row_cuts[w] = std::move(row_cuts[k]), row_age[w] = row_age[k];
        if (trace && w != k) row_round[w] = row_round[k];
        ++w;
      }
    }
    row_cuts.resize(w);
    row_age.resize(w);
    if (trace) row_round.resize(w);
    return slack_rows.size();
  };
  const double itol = opt.tol.integrality;
  std::vector<double> debug_sol = opt.debug_point ? *opt.debug_point : load_debug_solution(n);
  if (static_cast<Index>(debug_sol.size()) != n) debug_sol.clear();
  drop_if_outside(p, debug_sol);
  int rc_fixed_total = 0;  // reduced-cost fixings in the LP (below)
  double rc_cutoff = kInf;
  const bool lazy = cut_row_lazy();
  auto record = [&](const std::vector<Cut>& cuts) {
    if (all_cuts) all_cuts->insert(all_cuts->end(), cuts.begin(), cuts.end());
    for (const Cut& c : cuts) {
      if (debug_sol.empty()) break;
      // Reduced-cost fixings below the cutoff may exclude the debug solution legitimately.
      if (rc_fixed_total > 0 && p.objective(debug_sol) - p.offset >= rc_cutoff - 1e-9) break;
      const double viol = c.activity(debug_sol.data()) - c.rhs;
      // MILP_CUT_ROWTOL=128: a cut is valid at rhs + d_c (the lazy form carries d_c wherever a decision rests on it).
      const double allow = lazy ? c.tol : 0.0;
      if (viol > allow + 1e-6 * std::max(1.0, std::abs(c.rhs))) {
        log.log(0, "DEBUG-SOL: %s cut violated by the debug solution (%g)\n", c.origin, viol);
        if (cut_row_carry())  // MILP_CUT_ROWTOL=64 (counting only): whether the cut's carried d_c covers it
          log.log(0, "CARRY-SOL: %s cut violated by the debug solution (%g): carried d_c %g%s\n", c.origin, viol,
                  c.tol, c.tol >= viol ? ", covered" : ", not covered");
      }
    }
  };

  // Reduced-cost fixing in the LP between rounds against the current cutoff (incumbents found
  // while the loop runs, e.g. by the FJ thread): nonbasic integers whose reduced cost exceeds the
  // slack are fixed in the LP for the rest of the loop (as SCIP does at the root), so later
  // rounds separate a tighter LP. Changing the opposite bound of a nonbasic column keeps the basis
  // optimal; the original bounds are restored at the end. Cuts derived from these bounds (Gomory)
  // are valid for solutions better than the cutoff, as the search's own reduced-cost fixings.
  auto rc_fix = [&]() {
    if (!opt.cutoff_fn) return;
    static const char* diag = std::getenv("MILP_CL_CUTOFF");  // diagnostics: a known cutoff (internal sense, no offset)
    const double co = diag ? std::min(std::atof(diag), opt.cutoff_fn()) : opt.cutoff_fn();
    const double z = lp.objective();
    double slack = co - z;
    if (!is_finite(co) || !(slack >= 0.0)) return;
    if (cutloop_fresh_enabled() && !lp.factor_ready()) {
      g_fresh_fixings.fetch_add(1, std::memory_order_relaxed);
      if (!lp.refresh_factor()) {
        g_fresh_singular.fetch_add(1, std::memory_order_relaxed);
        return;
      }
    }
    bool unsafe = false;  // z is not confirmed by the LP's safe dual bound: z + d bounds nothing
    lp.safe_objective(opt.tol.dual_feas, &unsafe);
    // The bound in plain arithmetic, as the reduced costs are (MILP_LP_SAFE_EXACT: the error-free one may confirm z
    // where it does not).
    const DualSimplex::SafeVerdict& rc = lp.safe_plain();
    if (rc.below && !rc.rounding_only) {
      if (!unsafe) DualSimplex::count_exact_unfixed();
      log.log(2, "  reduced-cost fixing skipped: LP objective %.10g above its safe bound\n", p.display_sense * (z + p.offset));
      return;
    }
    if (rc.below) slack = co - rc.uncarried;  // MILP_SAFE_OBJINT, MILP_SAFE_CONTOBJ: from the safe bound
    slack += rc.carry;  // MILP_CUT_ROWTOL=128: z - D bounds the widened model (0 otherwise)
    rc_cutoff = std::min(rc_cutoff, co);
    for (Index j = 0; j < n; ++j) {
      if (!p.is_int[j]) continue;
      const double lo = lp.col_lower(j), up = lp.col_upper(j);
      if (lo == up) continue;
      const VarStatus st = lp.status(j);
      const double d = lp.reduced_cost(j);
      double nlo = lo, nup = up;
      if (st == VarStatus::AtLower && d > 1e-7 && is_finite(lo)) {
        nup = std::min(up, lo + std::floor(slack / d + 1e-9));
      } else if (st == VarStatus::AtUpper && d < -1e-7 && is_finite(up)) {
        nlo = std::max(lo, up - std::floor(slack / -d + 1e-9));
      }
      if (nlo > lo + 0.5 || nup < up - 0.5) {
        if (!rc_changed[j]) rc_changed[j] = 1, rc_saved.push_back({j, {lo, up}});
        lp.set_col_bounds(j, nlo, nup);
        ++rc_fixed_total;
      }
    }
  };

  bool lp_optimal = true;     // the LP is at an optimum (the final slack cleanup needs its basis)
  // Fractional integer columns of the current LP point: the measure of progress while the bound is flat
  // (MILP_FLAT_CUTS, see the end of the loop).
  auto count_frac = [&]() {
    const double* xx = lp.x();
    Index k = 0;
    for (Index j = 0; j < n; ++j) k += p.is_int[j] && std::abs(xx[j] - std::round(xx[j])) > itol;
    return k;
  };
  int degenerate_rounds = 0;  // rounds that ended on a dual degenerate LP
  // Dual degeneracy: share of nonbasic structurals with zero reduced cost. On such LPs
  // cuts often only move the solution to an alternative optimum for several rounds
  // (bin packing like models with many identical bins) before the bound moves.
  auto is_dual_degenerate = [&]() {
    Index nonbasic = 0, degenerate = 0;
    for (Index j = 0; j < n; ++j) {
      if (lp.status(j) == VarStatus::Basic || lp.var_lower(j) == lp.var_upper(j)) continue;
      ++nonbasic;
      degenerate += std::abs(lp.reduced_cost(j)) <= 1e-9;
    }
    return nonbasic > 0 && degenerate >= 0.8 * nonbasic;
  };
  bool last_degenerate = is_dual_degenerate();
  const bool initial_degenerate = stage ? stage->degenerate : last_degenerate;
  log.log(2, "  initial LP %s dual degenerate\n", initial_degenerate ? "is" : "is not");
  // Degenerate moves (CutLoopOptions::degen_moves), repeated up to three times while the count of fractional
  // integer columns falls by a tenth. CMS750_4: the bound is 250 through every round and the first vertex has
  // 1391 fractional binaries; with the moves 1100, then 591, 402, ..., 56 after 14 rounds; kept
  // (flat_cuts), the 151 binding cuts and that vertex give a tree of 169 nodes
  // instead of 76,000.
  // Budget over the loop: 4 x the initial solve's iterations (at least 1000) pivots and the initial solve's work
  // (the LP's work counter; at least 1e9, about a second); 10 pivots per fractional column (at least 200) per
  // pass. A pass that leaves more fractional columns than it found is undone (the distance to the rounding can
  // fall while the count rises); the moves stop for the rest of the loop after two such calls in a row or a call
  // without any gain.
  long long move_pivots = 0, move_work = 0;
  const long long move_budget = std::max<long long>(1000, 4 * init_iters);
  const long long move_work_budget = std::max<long long>(1000000000LL, lp_work_initial);
  bool moves_off = false;
  int move_fails = 0;  // calls in a row whose last pass was undone
  int move_calls = 0;
  auto move_to_integral = [&](const char* when) {
    Index before = count_frac();
    if (before == 0 || moves_off || move_pivots >= move_budget || move_work >= move_work_budget) return;
    const Index first = before;
    long long pivots = 0;
    const double t0 = timer.elapsed();
    const double z0 = lp.objective();
    const long long w_before = lp.work();
    bool undone = false;
    // The loop's first call is a trial on a fifth of the work budget: unless it cuts the count by a fifth the
    // moves stop (cryptanalysiskb128n5obj14: 3.3 s of moves without a gain; CMS750_4's first call: 1623 -> 596
    // with 1.7e8 units).
    const bool trial = move_calls++ == 0;
    const long long call_work = trial ? std::min(move_work_budget, move_work + move_work_budget / 5) : move_work_budget;
    for (int pass = 0; pass < 3 && move_pivots < move_budget && move_work < call_work; ++pass) {
      const Basis keep = lp.get_basis();
      lpo.time_limit = std::max(0.0, opt.time_limit - timer.elapsed());
      const long long cap = std::min(move_budget - move_pivots, std::max<long long>(200, 10LL * before));
      const long long w0 = lp.work();
      const long long piv = lp.degenerate_moves(p.is_int, lpo, cap, call_work - move_work);
      move_work += lp.work() - w0;
      const LpStatus st = solve();
      pivots += piv;
      move_pivots += piv;
      const Index now = st == LpStatus::Optimal ? count_frac() : before + 1;
      if (st != LpStatus::Optimal || std::abs(lp.objective() - z0) > 1e-7 * std::max(1.0, std::abs(z0)) || now > before) {
        lp.set_basis(keep);  // numerical trouble or a worse point: back to the vertex before this pass
        solve();
        undone = true;
        moves_off = ++move_fails >= 2 || first == before;  // twice in a row, or a call without any gain
        break;
      }
      if (now < before) move_fails = 0;
      const bool go_on = piv > 0 && now * 10 <= before * 9;
      before = now;
      if (!go_on) break;
    }
    if (trial && before * 5 > first * 4) moves_off = true;
    log.log(2, "  degenerate moves %s: %d -> %d fractional integer columns, %lld pivots, %.2fs%s\n", when,
            static_cast<int>(first), static_cast<int>(count_frac()), pivots, timer.elapsed() - t0,
            moves_off ? " (last pass undone, no further moves)" : undone ? " (last pass undone)" : "");
    log.log(3, "  degenerate moves work %.3g (LP work counter), initial solve %.3g\n",
            static_cast<double>(lp.work() - w_before), static_cast<double>(lp_work_initial));
  };
  // The flat-loop rules (degen_moves bit 4, flat_cuts) apply only where at least flat_frac of the free integer
  // columns are fractional at the initial LP: the LP says little about the integers there (CMS750_4: 19%; the
  // instances where the moves bought nothing or cost a second have 1-13%).
  bool flat_lp = true;
  if (opt.flat_frac > 0.0) {
    Index free_ints = 0;
    for (Index j = 0; j < n; ++j) free_ints += p.is_int[j] && lp.col_lower(j) < lp.col_upper(j);
    flat_lp = static_cast<double>(count_frac()) >= opt.flat_frac * static_cast<double>(std::max<Index>(free_ints, 1));
  }
  if ((opt.degen_moves & 1) && initial_degenerate) move_to_integral("after the initial LP");
  const Index frac_initial = count_frac();
  Index frac_now = frac_initial, frac_best = frac_initial;
  int frac_best_round = 0;
  // MILP_ORDER_CYCLE=1: do the cycle and subtour cuts alone move the bound (order_cycle.hpp)? A few rounds of them on a
  // copy of the LP, within a share of the LP work so far; stops at the first rise. Nothing of it stays: if the bound
  // rises the loop below starts as without the trial, with the separator; if not, without it, and this thread's work
  // count is as before (the counter has the trial's).
  auto order_cuts_pay = [&](Separator& sepa) {
    constexpr int kRounds = 3;
    constexpr double kRise = 1e-4, kShare = 0.02, kLeast = 2e6;  // of max(1, |bound|); of the LP work so far
    const double z0 = lp.objective(), t0 = timer.elapsed();
    double cap = std::max(kLeast, kShare * std::max(static_cast<double>(lp.work()), initial_work)), rise = 0.0;
    if (const long long left = work::stop_left(); left >= 0) cap = std::min(cap, static_cast<double>(left));
    long long spent = 0;
    int rounds = 0;
    size_t added = 0;
    bool pays = false;
    {
      work::Collect collect(&spent);
      const long long start_count = work::now();
      auto left = [&] { return static_cast<long long>(cap) - (work::now() - start_count); };
      work::add(order_detect);
      std::unique_ptr<DualSimplex> trial;
      std::vector<Cut> cand;
      for (; rounds < kRounds && !pays && left() > 0; ++rounds) {
        DualSimplex& at = trial ? *trial : lp;
        SepaContext ctx{p, at, at.x(), m0, data, rounds + 1, popt.max_nnz};
        ctx.max_work = left();
        cand.clear();
        sepa.separate(ctx, cand);
        work::add(sepa.work());
        CutPool pool(p, popt);
        for (Cut& c : cand) pool.add(std::move(c), ctx.x);
        const std::vector<Cut> cuts = pool.select();
        if (cuts.empty() || left() <= 0) break;
        if (!trial) trial = std::make_unique<DualSimplex>(lp);
        std::vector<Index> start{0}, idx;
        std::vector<double> val, lo(cuts.size(), -kInf), up;
        for (const Cut& c : cuts) {
          idx.insert(idx.end(), c.idx.begin(), c.idx.end());
          val.insert(val.end(), c.val.begin(), c.val.end());
          start.push_back(static_cast<Index>(idx.size()));
          up.push_back(c.rhs);
        }
        added += cuts.size();
        trial->add_rows(static_cast<Index>(cuts.size()), start, idx, val, lo, up);
        const long long lim = trial->work() + left(), outer = trial->work_limit();
        trial->set_work_limit(outer >= 0 ? std::min(outer, lim) : lim);
        LpOptions to = lpo;
        to.farkas_tol_resolve = false;  // as in the rounds below
        to.time_limit = std::max(0.0, opt.time_limit - timer.elapsed());
        const LpStatus st = trial->solve(to);
        trial->set_work_limit(outer);
        if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) pays = true;
        else if (st == LpStatus::Optimal || st == LpStatus::TimeLimit) rise = trial->objective() - z0;  // a bound already
        pays = pays || rise > kRise * std::max(1.0, std::abs(z0));
        if (st != LpStatus::Optimal) break;
      }
    }
    if (pays) work::add(spent);
    count_order_cycle_trial(pays, spent);
    log.log(2, "  order cycle cuts, trial: %zu cuts in %d rounds, bound %.10g + %.4g, work %.3g of %.3g, %.2fs: %s\n", added,
            rounds, p.display_sense * (z0 + p.offset), rise, static_cast<double>(spent), cap, timer.elapsed() - t0,
            pays ? "kept" : "the loop does without them");
    return pays;
  };
  bool order_cuts = opt.order_cycle;
  auto is_order = [](const std::unique_ptr<Separator>& s) { return std::strcmp(s->name(), "ordcyc") == 0; };
  if (const auto it = std::find_if(seps.begin(), seps.end(), is_order); it != seps.end()) {
    if (!order_cycle_trial() || stage) {  // no trial, which counts the detection's work: here
      work::add(order_detect);
      sep_units += order_detect;
      if (opt.sepa_work) loop_work += static_cast<double>(order_detect);
    } else if (!order_cuts_pay(**it)) {
      order_cuts = false;
      seps.erase(it);
      ref_seps.erase(std::remove_if(ref_seps.begin(), ref_seps.end(), is_order), ref_seps.end());
    }
  }
  std::vector<double> sep_time(seps.size(), 0.0);
  // CutLoopOptions::threads > 1: the separators called in a round, their cuts (separate_round), its pool.
  std::vector<size_t> sep_calls;
  std::vector<std::vector<Cut>> sep_out(seps.size()), ref_out(ref_seps.size());
  std::unique_ptr<WorkerPool> sep_pool;
  // MILP_CUT_PROFILE=1 (diagnostics, verbosity 2): per round and separator the separation time, its
  // candidates, those the pool kept, those selected and those binding after the re-solve.
  static const bool profile = [] { const char* v = std::getenv("MILP_CUT_PROFILE"); return v && *v && *v != '0'; }();
  // The same in the main search's first root loop: the bounds that its LP proves, in full precision and in the
  // model's own objective, after the initial LP, after each round and at the end. On a copy of the LP and off the
  // work count, so that the loop is the one without it.
  const bool profile_root = profile && opt.first_root && !stage && log.verbosity() >= 2;
  auto profile_bound = [&](const char* where) {
    if (!profile_root) return;
    const long long at = work::now();
    long long uncounted = 0;
    work::Collect discard(&uncounted);
    DualSimplex copy(lp);
    const bool duals = copy.refresh_factor();
    const double trusted = duals ? copy.safe_objective(opt.tol.dual_feas) : -kInf;
    const double proved = duals ? copy.safe_bound(copy.row_duals(), opt.tol.dual_feas) : -kInf;
    log.log(2, "  root bound %s: rounds %d proved %.17g trusted %.17g lp %.17g work %lld lp work %lld iterations %lld rows %d\n",
            where, stats.rounds, p.display_sense * (proved + p.offset), p.display_sense * (trusted + p.offset),
            p.display_sense * (lp.objective() + p.offset), at, lp.work(), lp.iterations(), static_cast<int>(lp.num_rows()));
  };
  profile_bound("initial");
  // MILP_ZH_OVERLAP: in rounds 2 to 4, once the first finished round had put a zero-half cut into its pool.
  const bool zho_loop = opt.first_root && !stage && zh_overlap_enabled();
  bool zho_seen = false;
  ZhOverlapCounts zho;  // the loop's part of the counts
  auto is_zerohalf = [](const std::unique_ptr<Separator>& s) { return std::strcmp(s->name(), "zerohalf") == 0; };
  const size_t zh_sepa = static_cast<size_t>(std::find_if(seps.begin(), seps.end(), is_zerohalf) - seps.begin());
  std::unique_ptr<Separator> zho_plain;  // profile: the separator without the switch
  // Separator backoff (opt.backoff): on large models some separators run every round without a cut selected
  // (opm2-z10-s4: clique cuts, 2.4 s per round, none found; snp-02-004-104 and uccase12: c-MIR ~1 s per round
  // after round 3; proteindesign121hz512p9: Gomory cuts all too dense for the pool), over a third of the
  // separation time of the 41 large-LP MIPLIB roots. Per separator: failed calls in a row, next round to call.
  std::vector<int> sepa_fails(seps.size(), 0), sepa_next(seps.size(), 1);
  const double matrix_pass = static_cast<double>(p.A.index.size()) + static_cast<double>(n + m0);
  double work_std = -1.0;  // loop_work after the first max_rounds rounds (cheap_sep_factor)
  // MILP_MIR_RETRY (CutLoopOptions::mir_retry): whether a round was completed, and c-MIR found a cut in the first one;
  // MILP_CANCEL_AGG's separator for the counts of MILP_ROOT_METRIC. A cut of it: its origin.
  bool retry_seen = false, retry_on = false;
  MirRetryCounts retried;  // the round's (its cut loop part)
  std::unique_ptr<Separator> retry_other;
  auto is_retry = [](const Cut& c) { return std::strcmp(c.origin, kMirRetryOrigin) == 0; };
  auto cheap = [&]() {
    if (opt.cheap_sep_factor > 0.0 && work_std > 0.0 && loop_work - work_std > opt.cheap_sep_factor * work_std) {
      return false;
    }
    return lp.iterations() - iters0 <= std::max<long long>(opt.cheap_work * init_iters, 20000);
  };
  // CutLoopOptions::cheap_gap: true when the cheap rounds stop for their small gain against the gap to the cutoff.
  // history[0] is the initial LP's bound, history[k] the bound after round k.
  auto cheap_gap_stop = [&]() {
    if (opt.cheap_gap <= 0.0 || !opt.cheap_gap_cutoff_fn) return false;
    const size_t h = history.size(), w = static_cast<size_t>(opt.cheap_gap_rounds);
    if (h <= w) return false;
    const double co = opt.cheap_gap_cutoff_fn();
    if (!is_finite(co)) return false;  // no incumbent: as before
    const double gap = co - obj, gain = obj - history[h - 1 - w];
    if (!(gap > 0.0) || gain >= opt.cheap_gap * gap) return false;
    // Integral objective: a bound past the next integer is a whole step for the pruning tests (awhea: 451.8 -> 452.07
    // with the optimum 453). Go on while the last rounds' gain would carry it there.
    // MILP_OBJ_STEP: the next multiple of the step (1 without the switch).
    const double step = opt.obj_step, m = obj_step_margin(step);
    if (opt.cheap_gap_step && opt.obj_integral && std::ceil((obj - m) / step) * step + m - obj <= gain) return false;
    log.log(2, "  cheap rounds: the last %d rounds gained %.4g of the gap %.4g to the cutoff (share %.3g < %.3g), no further round\n",
            opt.cheap_gap_rounds, gain, gap, gain / gap, opt.cheap_gap);
    return true;
  };
  for (int round = 1; round <= std::max(opt.max_rounds, opt.max_rounds_cheap); ++round) {
    if (timer.elapsed() >= opt.time_limit) break;
    if ((opt.stop && opt.stop->load()) || interrupted()) break;
    if (work::stop_reached()) {  // the deterministic root's work stop, or its tasks' (work::StopScope, T-0315)
      log.log(2, "  work stop reached, no further round\n");
      break;
    }
    if (stage && stage_work() >= stage->work_cap) break;
    if (gap_closed_at(lp.objective())) {
      log.log(2, "  gap closed by the incumbent, no further round\n");
      break;
    }
    if (round > opt.max_rounds && !cheap()) break;
    if (round > opt.max_rounds && cheap_gap_stop()) break;
    rc_fix();
    if (const int g = global_fix(); g == 2) {
      lp_optimal = false;
      break;
    } else if (g == 1 && gap_closed_at(obj)) {
      log.log(2, "  gap closed by the incumbent, no further round\n");
      break;
    }
    const double* x = lp.x();
    bool frac = false;
    for (Index j = 0; j < n && !frac; ++j) {
      if (p.is_int[j]) frac = std::abs(x[j] - std::round(x[j])) > itol;
    }
    if (!frac) break;
    // MILP_CUT_DUMP=<round>:<file> (diagnostics): the problem with the cut rows of the LP at the start of that
    // round, as a free MPS file (rows r<i>, cut rows cut<k>_<origin>, columns x<j>). Sub-MIPs run this loop
    // too: MILP_CUT_DUMP_ROWS = the least number of problem rows of the loop that writes (the main root's).
    static const Index dump_rows = [] { const char* v = std::getenv("MILP_CUT_DUMP_ROWS"); return v ? std::atoi(v) : 0; }();
    if (static const char* dump = std::getenv("MILP_CUT_DUMP"); dump && std::atoi(dump) == round && m0 >= dump_rows) {
      if (const char* file = std::strchr(dump, ':')) {
        if (std::FILE* f = std::fopen(file + 1, "w")) {
          std::fprintf(f, "NAME cutdump\nROWS\n N obj\n");
          for (Index i = 0; i < m0; ++i) {
            const bool lo = is_finite(p.row_lb[i]), up = is_finite(p.row_ub[i]);
            std::fprintf(f, " %c r%d\n", lo && up && p.row_lb[i] == p.row_ub[i] ? 'E' : up ? 'L' : lo ? 'G' : 'N', i);
          }
          for (size_t k = 0; k < row_cuts.size(); ++k) std::fprintf(f, " L cut%zu_%s\n", k, row_cuts[k].origin);
          std::vector<std::vector<std::pair<size_t, double>>> cut_cols(static_cast<size_t>(n));
          for (size_t k = 0; k < row_cuts.size(); ++k) {
            for (size_t t = 0; t < row_cuts[k].idx.size(); ++t) {
              cut_cols[static_cast<size_t>(row_cuts[k].idx[t])].push_back({k, row_cuts[k].val[t]});
            }
          }
          std::fprintf(f, "COLUMNS\n");
          bool in_int = false;
          for (Index j = 0; j < n; ++j) {
            if ((p.is_int[j] != 0) != in_int) {
              in_int = !in_int;
              std::fprintf(f, " MARKER 'MARKER' '%s'\n", in_int ? "INTORG" : "INTEND");
            }
            std::fprintf(f, " x%d obj %.17g\n", j, p.cost[j]);
            for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
              std::fprintf(f, " x%d r%d %.17g\n", j, p.A.index[k], p.A.value[k]);
            }
            for (const auto& [k, v] : cut_cols[static_cast<size_t>(j)]) {
              std::fprintf(f, " x%d cut%zu_%s %.17g\n", j, k, row_cuts[k].origin, v);
            }
          }
          if (in_int) std::fprintf(f, " MARKER 'MARKER' 'INTEND'\n");
          std::fprintf(f, "RHS\n rhs obj %.17g\n", -p.offset);
          for (Index i = 0; i < m0; ++i) {
            const double v = is_finite(p.row_ub[i]) ? p.row_ub[i] : p.row_lb[i];
            if (is_finite(v) && v != 0.0) std::fprintf(f, " rhs r%d %.17g\n", i, v);
          }
          for (size_t k = 0; k < row_cuts.size(); ++k) {
            std::fprintf(f, " rhs cut%zu_%s %.17g\n", k, row_cuts[k].origin, row_cuts[k].rhs);
          }
          std::fprintf(f, "RANGES\n");
          for (Index i = 0; i < m0; ++i) {
            if (is_finite(p.row_lb[i]) && is_finite(p.row_ub[i]) && p.row_lb[i] < p.row_ub[i]) {
              std::fprintf(f, " rng r%d %.17g\n", i, p.row_ub[i] - p.row_lb[i]);
            }
          }
          std::fprintf(f, "BOUNDS\n");
          for (Index j = 0; j < n; ++j) {
            const double l = lp.var_lower(j), u = lp.var_upper(j);
            if (!is_finite(l) && !is_finite(u)) {
              std::fprintf(f, " FR bnd x%d\n", j);
              continue;
            }
            if (is_finite(l)) std::fprintf(f, " LO bnd x%d %.17g\n", j, l);
            else std::fprintf(f, " MI bnd x%d\n", j);
            if (is_finite(u)) std::fprintf(f, " UP bnd x%d %.17g\n", j, u);
            else if (p.is_int[j]) std::fprintf(f, " PL bnd x%d\n", j);
          }
          std::fprintf(f, "ENDATA\n");
          std::fclose(f);
          log.log(1, "  cut dump: round %d, %zu cut rows, LP objective %.10g -> %s\n", round, row_cuts.size(), obj, file + 1);
        }
      }
    }
    const double round_work0 = loop_work;
    if (opt.flat_work_factor > 0.0 && !opt.sepa_work) {
      Index nfrac = 0;
      for (Index j = 0; j < n; ++j) nfrac += p.is_int[j] && std::abs(x[j] - std::round(x[j])) > itol;
      loop_work += static_cast<double>(std::min<Index>(nfrac, 500)) *
                   static_cast<double>(lp.scaled_row_matrix().nnz() + lp.num_rows());
    }

    // Separate. Cuts dropped earlier for slack compete again when violated (on
    // degenerate LPs the solution otherwise cycles between alternative optima).
    SepaContext ctx{p, lp, x, m0, data, round, popt.max_nnz};
    ctx.threads = opt.threads;
    ctx.row_cuts = &row_cuts, ctx.row_cuts_first = r0;
    if (imp_clique_state >= 0) {
      ctx.imp_clique = imp_clique_state == 1 && round >= kImpCliqueFirstRound && round <= kImpCliqueLastRound ? 2 : 1;
    }
    ctx.mir_retry = retry_on && round >= 2 && round <= 4;
    if (opt.mir_retry) add_mir_retry_counts(retried);
    retried = {};
    ctx.cover_seq = cover_seq_state == 1 && round >= kCoverSeqFirstRound && round <= kCoverSeqLastRound;
    // On dual degenerate LPs (cuts mostly move the solution between alternative optima, many cheap
    // rounds are typical) separators skip their expensive variants (c-MIR paths through integer
    // columns): neos-3381206-awhea's flat rounds are capped by time, and once its bound moves the
    // extra cuts derail it (root 100% -> 84% closed, solve 10 s -> TL; mzzv11 is not degenerate).
    ctx.expensive = !initial_degenerate &&
                    !(last_degenerate && obj - stats.bound_before <= 1e-9 * std::max(1.0, std::abs(obj)));
    if (dense_len_set > 0 && CutPoolOptions::dense_mode() == 4) {
      // Long cuts compete unhindered while the bound moves: the last round gained at least a twentieth of
      // the loop's gain so far (the first round counts as moving).
      const size_t hh = history.size();
      const double total = obj - stats.bound_before, last = hh >= 2 ? history[hh - 1] - history[hh - 2] : kInf;
      const bool moving = hh < 2 || (total > 1e-9 * std::max(1.0, std::abs(obj)) && last >= 0.05 * total);
      popt.dense_len = moving ? 0 : dense_len_set;
    }
    if (dense_len_set > 0 && CutPoolOptions::dense_mode() == 6) {
      // Modes 3 and 4 together: tableau cuts always, the other families only once the bound has stopped moving.
      const size_t hh = history.size();
      const double total = obj - stats.bound_before, last = hh >= 2 ? history[hh - 1] - history[hh - 2] : kInf;
      popt.dense_gomory_only = hh < 2 || (total > 1e-9 * std::max(1.0, std::abs(obj)) && last >= 0.05 * total);
    }
    CutPool pool(p, popt);
    std::vector<Cut> cand;
    int found[16] = {0}, raw[16] = {0}, from_pool = 0;
    for (size_t k = 0; k < dropped.size(); ++k) {
      const Cut& c = dropped[k];
      if (c.activity(x) - c.rhs <= popt.min_violation * std::max(1.0, std::abs(c.rhs))) continue;
      Cut copy = c;
      copy.pool_id = static_cast<int>(k);
      from_pool += pool.add(std::move(copy), x);
    }
    double round_sep_time[16] = {0.0};
    bool called[16] = {false};
    ctx.zh_overlap = zho_seen && round >= 2 && round <= 4;
    const ZhOverlapCounts zho_before = ctx.zh_overlap && profile_root ? zh_overlap_counts() : ZhOverlapCounts{};
    size_t zho_ordinary = 0;  // profile: the ordinary cuts of the zero-half call, and whether they are those
    bool zho_same = true;     // without the switch
    // MILP_ZH_OVERLAP: a zero-half call's cuts just before they go to the pool. A stop seen now drops its rebuilt
    // sums, which are the last ones.
    auto zho_admit = [&](std::vector<Cut>& v) {
      const auto first = std::find_if(v.begin(), v.end(), zh_overlap_cut);
      if (profile_root) {
        long long uncounted = 0;
        work::Collect discard(&uncounted);
        SepaContext plain = ctx;
        plain.zh_overlap = false, plain.threads = 1;
        if (!zho_plain) zho_plain = make_zerohalf_separator();
        std::vector<Cut> ref;
        zho_plain->separate(plain, ref);
        zho_ordinary = static_cast<size_t>(first - v.begin());
        zho_same = ref.size() == zho_ordinary && std::equal(ref.begin(), ref.end(), v.begin(), [](const Cut& a, const Cut& b) {
                     return a.idx == b.idx && a.val == b.val && a.rhs == b.rhs;
                   });
      }
      if (first == v.end() || !zh_overlap_stopped()) return;
      v.erase(first, v.end());
      ++zho.stopped;
    };
    // A cut of separator s into the pool. MILP_MIR_RETRY's and MILP_IMP_CLIQUE's are not among those it found.
    auto pool_add = [&](size_t s, Cut& c) {
      const bool retry = is_retry(c), combined = is_imp_clique(c);
      c.sepa = static_cast<int>(s);
      const bool kept = pool.add(std::move(c), x);
      if (retry) retried.pooled += kept;
      else if (!combined) found[s] += kept;
    };
    if (opt.threads <= 1) {
      for (size_t s = 0; s < seps.size(); ++s) {
        if (opt.backoff && round < sepa_next[s]) continue;
        called[s] = true;
        cand.clear();
        const double ts = timer.elapsed();
        const bool given = stage && stage->probe && round == 1;  // the stage's caller has separated this point
        if (given) {
          cand = std::move(stage->found);
        } else {
          if (stage && stage->probe) ctx.max_work = std::max<long long>(0, stage->work_cap - stage_work());
          seps[s]->separate(ctx, cand);
        }
        round_sep_time[s] = timer.elapsed() - ts;
        sep_time[s] += round_sep_time[s];
        stats.sep_time += round_sep_time[s];
        raw[s] = static_cast<int>(cand.size());
        const long long own_work = seps[s]->work() - seps[s]->extra_work();
        if (!given) {
          work::add(seps[s]->work());
          sep_units += own_work;
        }
        if (opt.sepa_work) loop_work += static_cast<double>(own_work);
        if (ctx.zh_overlap && s == zh_sepa) zho_admit(cand);
        for (Cut& c : cand) pool_add(s, c);
      }
    } else {
      // The separators as tasks on the loop's threads (separate_round), then their cuts into the pool in the
      // separators' order: the pool and its order as above (no separator reads the pool or another's cuts).
      sep_calls.clear();
      for (size_t s = 0; s < seps.size(); ++s) {
        if (opt.backoff && round < sepa_next[s]) continue;
        called[s] = true;
        sep_calls.push_back(s);
      }
      const bool ready = lp.factor_ready();
      const double ts = timer.elapsed();
      separate_round(seps, sep_calls, ctx, sep_pool, timer, sep_out, round_sep_time, sep_time.data());
      stats.sep_time += timer.elapsed() - ts;
      if (!ref_seps.empty()) {
        // After the round's own separation, which ran as without the check (also when the factor was not
        // current); the reference's work (a refactorization) is left out of the count.
        long long ref_work = 0;
        work::Collect discard(&ref_work);
        SepaContext ref_ctx = ctx;
        ref_ctx.threads = 1;
        for (size_t s : sep_calls) {
          ref_out[s].clear();
          ref_seps[s]->separate(ref_ctx, ref_out[s]);
        }
        // A stop (interrupt, the search solved, a deadline) seen now may have cut either separation short at a
        // different point; none now means none during either (the flags are not reset).
        if (interrupted_or_expired()) {
          log.log(2, "  MILP_DEBUG_SEPA_PAR: round %d: stopped during the separation, not compared\n", round);
        } else {
          check_separation(seps, ref_seps, sep_calls, sep_out, ref_out, round, ready, log);
        }
      }
      for (size_t s : sep_calls) {
        sep_time[s] += round_sep_time[s];
        raw[s] = static_cast<int>(sep_out[s].size());
        const long long own_work = seps[s]->work() - seps[s]->extra_work();
        work::add(seps[s]->work());
        sep_units += own_work;
        if (opt.sepa_work) loop_work += static_cast<double>(own_work);
        if (ctx.zh_overlap && s == zh_sepa) zho_admit(sep_out[s]);
        for (Cut& c : sep_out[s]) pool_add(s, c);
        sep_out[s].clear();
      }
    }
    std::vector<Cut> without_retry;  // MILP_ROOT_METRIC: the selection without MILP_MIR_RETRY's cuts
    if (retried.pooled > 0) {
      long long w = 0;
      if (opt.first_root && root_metric_enabled()) {
        long long unused = 0;
        work::Collect discard(&unused);
        if (!retry_other) retry_other = make_cancel_agg_separator();
        SepaContext other_ctx = ctx;
        other_ctx.threads = 1, other_ctx.mir_retry = false;
        std::vector<Cut> other;
        retry_other->separate(other_ctx, other);
        CutPool both = pool, without = pool;
        for (Cut& c : other) both.add(std::move(c), x);
        int of_other = 0;
        both.drop_repeats(kMirRetryOrigin, "cagg", &of_other, &unused);
        retried.repeats_cagg = of_other;
        without.drop_origin(kMirRetryOrigin);
        without_retry = without.select();
      }
      retried.repeats = pool.drop_repeats(kMirRetryOrigin, "cagg", nullptr, &w);
      work::add(w);
    }
    auto zho_new = [](const Cut& c) { return c.pool_id < 0 && zh_overlap_cut(c); };  // not one of the dropped list
    long long zho_kept = 0, zho_fresh = 0, zho_selected = 0, zho_displaced = 0;
    std::vector<char> zho_row;  // per selected cut
    if (ctx.zh_overlap) zho_kept = std::count_if(pool.cuts().begin(), pool.cuts().end(), zho_new);
    if (zho_kept > 0) {
      // Those that repeat another candidate leave: with no new row the round is the one without the switch.
      long long visits = 0;
      zho_fresh = zho_kept - static_cast<long long>(pool.remove_repeats(zho_new, &visits));
      work::add(visits);
      sep_units += visits;
      if (opt.sepa_work) loop_work += static_cast<double>(visits);
    }
    // MILP_IMP_CLIQUE's cuts of this round: those that repeat another cut leave, so that the pool is the one without
    // them where they say nothing new.
    std::vector<uint64_t> imp_plain;  // statistics: the selection without them
    if (ctx.imp_clique == 2 && called[implbd_at]) {
      auto mine = [](const Cut& c) { return c.pool_id < 0 && is_imp_clique(c); };
      const long long admitted = std::count_if(pool.cuts().begin(), pool.cuts().end(), mine);
      if (admitted > 0) {
        long long units = 0;
        const std::vector<char> repeats = imp_clique_repeats(pool.cuts(), &units);
        const long long left = std::count(repeats.begin(), repeats.end(), 1);
        pool.remove(repeats);
        work::add(units);
        imp_counts.work += units, imp_counts.admitted += admitted, imp_counts.repeats += left;
        if (left < admitted) {
          CutPool plain = pool;
          plain.remove_if(mine);
          for (const Cut& c : plain.select()) imp_plain.push_back(cut_hash(c));
        }
      }
    }
    const int pool_candidates = static_cast<int>(pool.size());
    const bool seq_round = ctx.cover_seq && called[cover_at];
    std::vector<uint64_t> seq_plain;  // statistics: the selection without MILP_COVER_SEQ's cuts
    if (seq_round) {
      ++seq_counts.rounds;
      const long long before = seq_counts.admitted;
      count_cover_seq_pool(pool.cuts(), seq_counts);
      if (seq_counts.admitted > before) {
        CutPool plain = pool;
        plain.drop_origin(kCoverSeqOrigin);
        for (const Cut& c : plain.select()) seq_plain.push_back(cut_hash(c));
      }
    }
    std::vector<Cut> zho_without;  // profile: what the round selects without them
    if (zho_fresh > 0 && profile_root) {
      long long uncounted = 0;
      work::Collect discard(&uncounted);
      CutPool other = pool;
      other.remove_if(zho_new);
      zho_without = other.select();
    }
    std::vector<Cut> cuts = pool.select();
    if (!without_retry.empty()) {
      // Also when none of them was selected: a cut in the pool changes the order among equal scores.
      std::unordered_set<uint64_t> in;
      for (const Cut& c : cuts) in.insert(cut_hash(c));
      for (const Cut& c : without_retry) retried.displaced += !in.count(cut_hash(c));
    }
    if (!seq_plain.empty()) {  // likewise
      std::unordered_set<uint64_t> with;
      for (const Cut& c : cuts) with.insert(cut_hash(c));
      for (uint64_t h : seq_plain) seq_counts.displaced += with.count(h) == 0;
    }
    if (!imp_plain.empty()) {  // likewise
      std::unordered_set<uint64_t> with;
      for (const Cut& c : cuts) with.insert(cut_hash(c));
      for (uint64_t h : imp_plain) imp_counts.displaced += with.count(h) == 0;
    }
    {
      Index rows = lp.num_rows() - m0;
      long long nnz = 0;
      for (const Cut& c : row_cuts) nnz += static_cast<long long>(c.idx.size());
      size_t keep = 0;
      for (; keep < cuts.size(); ++keep, ++rows) {
        nnz += static_cast<long long>(cuts[keep].idx.size());
        if (rows >= max_cut_rows && (rows >= 2 * max_cut_rows || nnz > max_cut_nnz)) break;
      }
      cuts.resize(keep);
    }
    int tr_round_readd = 0, tr_round_resep = 0;
    if (trace) {
      for (const Cut& c : cuts) {
        const bool again = !seen_rows.insert(cut_hash(c)).second;
        tr_round_readd += c.pool_id >= 0;
        tr_round_resep += again && c.pool_id < 0;
      }
      tr_added += static_cast<long long>(cuts.size());
      tr_readded += tr_round_readd, tr_resep += tr_round_resep;
    }
    if (ctx.zh_overlap) {
      for (const Cut& c : cuts) zho_row.push_back(zho_new(c)), zho_selected += zho_row.back();
      for (const Cut& c : zho_without) {
        zho_displaced += std::none_of(cuts.begin(), cuts.end(), [&](const Cut& o) {
          return o.rhs == c.rhs && o.idx == c.idx && o.val == c.val;
        });
      }
      zho.kept += zho_kept, zho.fresh += zho_fresh, zho.selected += zho_selected;
    }
    int sel[16] = {0};  // selected fresh cuts per separator
    std::vector<int> cut_sepa;  // profile
    // The fresh cuts of MILP_MIR_RETRY, MILP_COVER_SEQ and MILP_IMP_CLIQUE among them (positions in cuts); not in sel:
    // the backoff goes without them.
    std::vector<Index> retry_rows, seq_rows, imp_rows;
    std::vector<Index> yield_rows;  // MILP_MCF_YIELD_STOP: the fresh module cuts among them
    const bool yield_round = yield_at < seps.size() && called[yield_at];
    for (const Cut& c : cuts) {
      if (yield_round && c.pool_id < 0 && std::strcmp(c.origin, "mcfmod") == 0) {
        yield_rows.push_back(static_cast<Index>(&c - cuts.data()));
      }
      const bool retry = ctx.mir_retry && c.pool_id < 0 && is_retry(c);
      const bool seq = seq_round && c.pool_id < 0 && is_cover_seq(c);
      const bool combined = c.pool_id < 0 && is_imp_clique(c);
      if (retry) retry_rows.push_back(static_cast<Index>(&c - cuts.data()));
      if (seq) seq_rows.push_back(static_cast<Index>(&c - cuts.data()));
      if (combined) imp_rows.push_back(static_cast<Index>(&c - cuts.data()));
      if (!retry && !seq && !combined && c.pool_id < 0 && c.sepa >= 0) ++sel[c.sepa];
      if (profile) cut_sepa.push_back(c.pool_id < 0 ? c.sepa : -1);
    }
    retried.selected = static_cast<long long>(retry_rows.size());
    for (size_t s = 0; s < seps.size(); ++s) {
      if (!called[s]) continue;
      const long long own_work = seps[s]->work() - seps[s]->extra_work();
      if (sel[s] > 0 || std::max(static_cast<double>(own_work), matrix_pass) < opt.backoff_work) {
        sepa_fails[s] = 0, sepa_next[s] = round + 1;
      } else {
        ++sepa_fails[s];
        sepa_next[s] = round + (1 << std::min(sepa_fails[s] - 1, 20));
      }
    }
    {
      // Selected pool cuts leave the pool (they become rows again).
      std::vector<char> taken(dropped.size(), 0);
      bool any = false;
      for (Cut& c : cuts) {
        if (c.pool_id >= 0) taken[c.pool_id] = 1, any = true;
        c.pool_id = -1;
        c.sepa = -1;
      }
      if (any) {
        size_t w = 0;
        for (size_t k = 0; k < dropped.size(); ++k) {
          if (taken[k]) continue;
          if (w != k) dropped[w] = std::move(dropped[k]);
          ++w;
        }
        dropped.resize(w);
      }
    }
    if (cuts.empty()) {
      if (log.verbosity() >= 3) {
        for (size_t s = 0; s < seps.size(); ++s) log.log(3, "  %s: %d candidates, none accepted\n", seps[s]->name(), raw[s]);
      }
      break;
    }

    // Add as rows -inf <= a x <= rhs.
    std::vector<Index> start{0}, idx;
    std::vector<double> val, lo, up;
    for (const Cut& c : cuts) {
      idx.insert(idx.end(), c.idx.begin(), c.idx.end());
      val.insert(val.end(), c.val.begin(), c.val.end());
      start.push_back(static_cast<Index>(idx.size()));
      lo.push_back(-kInf);
      up.push_back(c.rhs);
    }
    const long long round_iters = lp.iterations();
    const Index first_new = lp.num_rows();
    const Basis basis_before = lp.get_basis();
    lp.add_rows(static_cast<Index>(cuts.size()), start, idx, val, lo, up);
    // MILP_CUT_ROWTOL=64 (counting only): the rows carry their cuts' d_c (Cut::tol; 0 without the switch).
    int round_carried = 0;
    double round_max_carry = 0.0;
    for (size_t k = 0; k < cuts.size(); ++k) {
      if (!(cuts[k].tol > 0.0)) continue;
      lp.set_row_carry(first_new + static_cast<Index>(k), cuts[k].tol);
      ++round_carried;
      round_max_carry = std::max(round_max_carry, cuts[k].tol);
    }
    row_cuts.insert(row_cuts.end(), cuts.begin(), cuts.end());
    row_age.resize(row_cuts.size(), 0);
    if (trace) row_round.resize(row_cuts.size(), round);
    const double t_solve = timer.elapsed();
    const long long work_before = lp.work(), outer_limit = lp.work_limit();
    long long round_cap = resolve_cap;
    if (stage) {  // what is left to the stage
      const long long left = std::max<long long>(1, stage->work_cap - stage_work());
      round_cap = resolve_cap > 0 ? std::min(resolve_cap, left) : left;
    }
    if (round_cap > 0) {
      const long long lim = work_before + round_cap;
      lp.set_work_limit(outer_limit >= 0 ? std::min(outer_limit, lim) : lim);
    }
    // MILP_FARKAS_TOL=2 does not rescue this re-solve (LpOptions::farkas_tol_resolve): the LP was feasible before
    // the round, and valid cuts keep every exactly feasible integer point, so a round that leaves the LP empty
    // but for points within the tolerance either cut off every such point or holds cuts separated from rows that
    // integer points meet only within the tolerance (T-0157). The round then ends the loop as with the switch off
    // (Infeasible below; a loop that never moved the bound drops its cuts at the end, with MILP_CUT_OFF_KEEP only if the
    // LP is no longer infeasible with them there). Rescued, its cuts stayed
    // and cut off the optimum: search fuzz conflict 1350002 #3626 (MILP_LMIP=0), -9 for -10.
    lpo.farkas_tol_resolve = false;
    if (stage && stage->probe) {  // c^T x of a dual simplex basis is the dual's objective: a bound already
      lpo.checkpoint = [&](long long) {
        stage->see(lp.objective() - stats.bound_before, stage_work());
        return !stage->sign;
      };
      lpo.checkpoint_every = 10;
    }
    const LpStatus st = solve();
    lpo.farkas_tol_resolve = true;
    const bool capped = round_cap > 0 && lp.work() - work_before >= round_cap;
    if (round_cap > 0) {
      lp.set_work_limit(outer_limit);
      log.log(2, "  cut round %d: re-solve work %.3g (cap %.3g)%s\n", round, static_cast<double>(lp.work() - work_before),
              static_cast<double>(round_cap), lp.work() - work_before >= round_cap ? ", cap reached" : "");
    }
    const double round_lp_time = timer.elapsed() - t_solve;
    lp_time += round_lp_time;
    if (stage && stage->probe) {
      lpo.checkpoint = nullptr;
      if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) stage->sign = cut_off = true;
      else if (st == LpStatus::Optimal || st == LpStatus::TimeLimit) stage->see(lp.objective() - stats.bound_before, stage_work());
      if (stage->sign || st != LpStatus::Optimal) {  // the caller drops this LP as it is
        stats.rounds = round;
        break;
      }
    }
    // Expensive re-solves (mzzv11: 300-500 cuts per round took 11-24k iterations each, so only 6 rounds
    // fit in the time share; 250 cuts per round re-solve in ~1k): when a re-solve needs more than a
    // tenth of the initial solve's iterations (and > 5000), halve the cuts per round. Counted in
    // iterations, not time, so that deterministic runs stay reproducible.
    const long long resolve_iters = lp.iterations() - round_iters;
    loop_work += static_cast<double>(resolve_iters) * static_cast<double>(lp.num_rows() + n);
    stats.resolve_iterations += resolve_iters;
    stats.resolve_time += round_lp_time;
    if (resolve_iters > std::max<long long>(5000, init_iters / 10) && popt.max_cuts > 50) {
      popt.max_cuts = std::max(50, popt.max_cuts / 2);
      log.log(2, "  slow LP re-solve (%lld iterations): at most %d cuts per round\n", resolve_iters, popt.max_cuts);
    }
    if (st == LpStatus::Infeasible || st == LpStatus::CutoffReached) {
      lp_optimal = false;
      cut_off = true;
      // Valid cuts: the node is infeasible / cut off; keep the rows, B&B re-detects it. Where the bound has not moved
      // before this round the end of the loop drops them all the same, unless MILP_CUT_OFF_KEEP is on.
      stats.cuts_added += static_cast<int>(cuts.size());
      stats.cuts_carried += round_carried;
      stats.max_carry = std::max(stats.max_carry, round_max_carry);
      record(cuts);
      stats.rounds = round;
      log.log(2, "  cut round %d: LP %s\n", round, to_string(st));
      break;
    }
    if (st != LpStatus::Optimal) {
      // Numerical trouble or limits: drop this round's cuts and restore the LP.
      std::vector<Index> rows;
      for (Index i = first_new; i < lp.num_rows(); ++i) rows.push_back(i);
      lp.remove_rows(rows);
      row_cuts.resize(row_cuts.size() - rows.size());
      row_age.resize(row_cuts.size());
      if (trace) row_round.resize(row_cuts.size());
      lp.set_basis(basis_before);  // the optimal basis of the previous round (removing nonbasic rows breaks it)
      lp_optimal = solve() == LpStatus::Optimal;
      log.log(2, "  cut round %d: LP %s, round discarded\n", round, to_string(st));
      // MILP_CUT_RETRY=1 (off): a round whose re-solve ran into the slow root's work cap is tried again with a
      // fifth of its cuts (at least 25), twice at most, instead of ending the loop without it
      // (neos-3656078-kumeu: 500 cuts in round 1 reach the cap and the root keeps its LP bound -15745; with 100
      // per round 11 rounds pass and the bound is -14862).
      static const bool retry = [] { const char* v = std::getenv("MILP_CUT_RETRY"); return v && *v && *v != '0'; }();
      if (retry && capped && lp_optimal && cuts.size() > 50 && cap_retries < 2) {
        ++cap_retries;
        popt.max_cuts = std::max(25, static_cast<int>(cuts.size()) / 5);
        log.log(2, "  the re-solve reached its cap: again with at most %d cuts per round\n", popt.max_cuts);
        continue;
      }
      break;
    }
    stats.rounds = round;
    stats.cuts_added += static_cast<int>(cuts.size());
    stats.cuts_carried += round_carried;
    stats.max_carry = std::max(stats.max_carry, round_max_carry);
    record(cuts);
    if (opt.on_lp) opt.on_lp(lp);
    if (imp_clique_state == 0) {
      imp_clique_state = found[implbd_at] > 0 ? 1 : -1;
      imp_counts.loops += imp_clique_state == 1;
    }
    imp_counts.selected += static_cast<long long>(imp_rows.size());
    for (Index k : imp_rows) imp_counts.binding += !lp.row_is_basic(first_new + k);
    metric("round", round);
    if (opt.mir_retry) {
      if (!retry_seen) {  // the first completed round: whether c-MIR found a cut
        retry_seen = true;
        for (size_t s = 0; s < seps.size(); ++s) retry_on = retry_on || (found[s] > 0 && std::strcmp(seps[s]->name(), "mir") == 0);
      }
      for (Index k : retry_rows) retried.binding += !lp.row_is_basic(first_new + k);
      if (ctx.mir_retry) {
        log.log(2, "  c-MIR retry, round %d: %lld cuts in the pool, %lld repeats, %lld selected (%lld others left out), %lld "
                "binding\n", round, retried.pooled, retried.repeats, retried.selected, retried.displaced, retried.binding);
      }
    }
    if (cover_seq_state == 0) {  // the first completed round: whether the cover separator found a cut
      cover_seq_state = cover_at < seps.size() && found[cover_at] > 0 ? 1 : -1;
      seq_counts.loops += cover_seq_state == 1;
    }
    seq_counts.selected += static_cast<long long>(seq_rows.size());
    for (Index k : seq_rows) seq_counts.binding += !lp.row_is_basic(first_new + k);
    if (yield_round) {
      long long binding = 0;
      for (Index k : yield_rows) binding += !lp.row_is_basic(first_new + k);
      seps[yield_at]->note_module_yield(static_cast<long long>(yield_rows.size()), binding);
      if (!ref_seps.empty()) ref_seps[yield_at]->note_module_yield(static_cast<long long>(yield_rows.size()), binding);
    }
    obj = lp.objective();
    stats.bound_after = obj;
    if (zho_loop && history.size() == 1) zho_seen = zh_sepa < seps.size() && found[zh_sepa] > 0, zho.loops += zho_seen;
    if (ctx.zh_overlap) {
      long long binding = 0;
      for (size_t k = 0; k < cuts.size(); ++k) binding += zho_row[k] && !lp.row_is_basic(first_new + static_cast<Index>(k));
      zho.binding += binding;
      if (profile_root) {
        const ZhOverlapCounts c = zh_overlap_counts();
        log.log(2, "  zero-half overlap round %d: discarded %lld shared %lld light %lld rebuilt %lld inexact %lld range %lld "
                "parity %lld left %lld work %lld kept %lld fresh %lld selected %lld binding %lld displaced %lld ordinary %zu %s\n",
                round, c.discarded - zho_before.discarded, c.shared - zho_before.shared, c.light - zho_before.light,
                c.rebuilt - zho_before.rebuilt, c.inexact - zho_before.inexact, c.range - zho_before.range,
                c.parity - zho_before.parity, c.left - zho_before.left, c.work - zho_before.work, zho_kept, zho_fresh,
                zho_selected, binding, zho_displaced, zho_ordinary, zho_same ? "unchanged" : "CHANGED");
      }
    }
    profile_bound("round");
    if (obj - history.back() > 1e-9 * std::max(1.0, std::abs(obj))) {
      plateau_work = 0.0;
    } else {
      plateau_work += loop_work - round_work0;
    }

    if (profile && log.verbosity() >= 2) {
      int bind[16] = {0}, sel_pool = 0;
      long long sel_nnz[16] = {0};
      for (size_t k = 0; k < cuts.size(); ++k) {
        const int s = cut_sepa[k];
        if (s < 0) {
          ++sel_pool;
        } else {
          bind[s] += !lp.row_is_basic(first_new + static_cast<Index>(k));
          sel_nnz[s] += static_cast<long long>(cuts[k].idx.size());
        }
      }
      char buf[1000];
      int len = 0;
      double total = 0.0;
      for (size_t s = 0; s < seps.size(); ++s) {
        total += round_sep_time[s];
        if (!called[s]) {
          len += std::snprintf(buf + len, sizeof(buf) - len, " %s -", seps[s]->name());
          continue;
        }
        if (raw[s] == 0 && round_sep_time[s] < 0.005) continue;
        len += std::snprintf(buf + len, sizeof(buf) - len, " %s %.3fs %d/%d/%d/%d w=%.3g", seps[s]->name(),
                             round_sep_time[s], raw[s], found[s], sel[s], bind[s],
                             static_cast<double>(seps[s]->work()));
        if (sel[s] > 0) len += std::snprintf(buf + len, sizeof(buf) - len, " (nnz %lld)", sel_nnz[s] / sel[s]);
      }
      log.log(2, "  profile round %2d: separation %.3fs:%s (raw/kept/selected/binding)%s; re-solve %.3fs %lld iters "
              "w=%.3g; gain %.4g; init w=%.3g\n", round, total, buf, sel_pool ? " other" : "", round_lp_time,
              resolve_iters, static_cast<double>(resolve_iters) * static_cast<double>(lp.num_rows() + n),
              lp.objective() - history.back(), initial_work);
    }
    // Drop cuts that are no longer binding (basic logical with positive slack), after cut_age further slack
    // re-solves (see remove_slack).
    int tr_age[4] = {0, 0, 0, 0};
    const size_t removed = remove_slack(opt.cut_age, round, tr_age);
    if (trace) {
      const CutPool::SelectStats& ss = pool.select_stats();
      tr_removed += static_cast<long long>(removed);
      log.log(2, "  churn round %2d: %d candidates (%d from the dropped list), %d too parallel, %d over the limit; "
              "added %zu (%d re-added, %d re-separated); removed %zu (age 1: %d, 2: %d, 3-5: %d, 6+: %d)\n", round,
              pool_candidates, from_pool, ss.parallel, ss.over_limit, cuts.size(), tr_round_readd, tr_round_resep,
              removed, tr_age[0], tr_age[1], tr_age[2], tr_age[3]);
    }

    const bool dual_degenerate = is_dual_degenerate();
    last_degenerate = dual_degenerate;
    degenerate_rounds += dual_degenerate;
    // Bit 2: after every round of a dual degenerate LP; bit 4: only while the bound has not moved (flat loops).
    if (dual_degenerate && ((opt.degen_moves & 2) ||
                            ((opt.degen_moves & 4) && flat_lp &&
                             obj - stats.bound_before <= 1e-9 * std::max(1.0, std::abs(obj))))) {
      move_to_integral("after the round");
      obj = lp.objective();
    }
    frac_now = count_frac();
    if (frac_now < frac_best) frac_best = frac_now, frac_best_round = round;
    log.log(3, "  round %d: %d fractional integer columns (initial LP %d)\n", round, static_cast<int>(frac_now),
            static_cast<int>(frac_initial));

    if (log.verbosity() >= 2) {
      char buf[400];
      int len = 0;
      for (size_t s = 0; s < seps.size(); ++s) {
        len += std::snprintf(buf + len, sizeof(buf) - len, " %s %d", seps[s]->name(), found[s]);
      }
      if (from_pool > 0) len += std::snprintf(buf + len, sizeof(buf) - len, " pool %d", from_pool);
      log.log(2, "  cut round %2d: bound %.10g, added %zu (found%s), %d cut rows, %lld LP iters (%.2fs), %s%.2fs\n", round,
              p.display_sense * (obj + p.offset), cuts.size(), buf, static_cast<int>(lp.num_rows() - m0),
              lp.iterations() - round_iters, round_lp_time, dual_degenerate ? "degenerate, " : "", timer.elapsed());
    }

    history.push_back(obj);
    if (round == opt.max_rounds) work_std = loop_work;
    const size_t h = history.size();
    if (stage) {
      // Over the last three rounds less than a quarter of what keeps the stage: it ends.
      if (h > 3 && obj - history[h - 4] < 0.25 * stage->need) break;
      // The gain that keeps it is there, on an RLT row, and pays for its rows: it goes on with the larger budget
      // (CutLoopOptions::rlt_work).
      const double gain = obj - stats.bound_before;
      if (stage->work_cap < stage->work_cap_kept && gain >= stage->need && stage_rows(gain) && stage->rlt_binding > 0) {
        stage->work_cap = stage->work_cap_kept;
        opt.max_rounds = std::max(opt.max_rounds, opt.rlt_rounds_kept);
      }
      continue;
    }
    if (h > static_cast<size_t>(opt.stall_rounds)) {
      const double old = history[h - 1 - opt.stall_rounds];
      if (obj - old < opt.stall_rel * std::max(1.0, std::abs(obj))) {
        // While the bound has not moved at all on a degenerate LP, keep going for a few
        // extra rounds within an LP work budget (a multiple of the initial solve).
        const bool flat = obj - stats.bound_before <= 1e-9 * std::max(1.0, std::abs(obj));
        const bool flat_time_ok =
            opt.flat_work_factor > 0.0
                ? loop_work <= std::max(opt.flat_work_min, opt.flat_work_factor * initial_work)
                : opt.flat_time_factor <= 0.0 ||
                      timer.elapsed() - t_lp_end <= std::max(1.0, opt.flat_time_factor * initial_lp_time);
        if (opt.flat_work_factor > 0.0 && flat && dual_degenerate) {
          log.log(3, "  flat round %d: loop work %.3g of max(%.3g, %.3g x initial %.3g)\n", round, loop_work,
                  opt.flat_work_min, opt.flat_work_factor, initial_work);
        }
        // flat_cuts bit 2: the flat rounds go on past their work cap while the count of fractional integer columns
        // reached a new low within the last two rounds.
        const bool frac_falls = (opt.flat_cuts & 2) && round - frac_best_round <= 1 && opt.flat_work_factor > 0.0 &&
                                loop_work <= opt.flat_more * std::max(opt.flat_work_min, opt.flat_work_factor * initial_work);
        if (flat && dual_degenerate && !flat_time_ok && !frac_falls) break;
        if (flat && dual_degenerate && extra_rounds < opt.degenerate_rounds &&
            lp.iterations() - iters0 <= 5 * std::max<long long>(init_iters, 1000)) {
          ++extra_rounds;
        } else {
          // Cheap rounds. Mostly degenerate LPs: many weak rounds are typical (awhea), keep going
          // while the bound still moves. Otherwise only while the bound curve has not flattened:
          // the last 10 rounds gave at least cheap_recent of the total gain (gap instances).
          bool more;
          if (2 * degenerate_rounds >= round) {
            more = round < opt.cheap_min_rounds ||
                   obj - history[h > 20 ? h - 21 : 0] >= opt.cheap_rel * std::max(1.0, std::abs(obj));
          } else {
            const double recent = obj - (h > 10 ? history[h - 11] : stats.bound_before);
            more = recent >= opt.cheap_recent * (obj - stats.bound_before) && recent > 0.0;
            // Or while the last 10 rounds still moved the bound by cheap_recent_rel relative to its
            // magnitude (kasai, roll3000, beasleyC3: a long, steady tail that the tree needs).
            if (!more && opt.cheap_recent_rel > 0.0) {
              more = recent >= opt.cheap_recent_rel * std::max(1.0, std::abs(obj));
            }
          }
          if (!(more && cheap())) break;
          // A plateau after the bound moved gets the work budget of the flat rounds at the start
          // (lectsched-5-obj: bound 14 -> 15 in 4 rounds, then 19 rounds / 17 s without gain;
          // neos-3555904-turama: 20 rounds).
          if (opt.plateau_work && !flat && opt.flat_work_factor > 0.0 &&
              plateau_work > std::max(opt.flat_work_min, opt.flat_work_factor * initial_work)) {
            log.log(2, "  no bound change for %.3g work units (initial LP %.3g): no further round\n", plateau_work,
                    initial_work);
            break;
          }
        }
      }
    }
  }
  if (mcf_modules_enabled()) {
    McfCounts c;
    for (const Cut& r : row_cuts) c.lp_cuts += std::strcmp(r.origin, "mcfmod") == 0;
    if (c.lp_cuts > 0) count_mcf(c);
  }
  if (order_cycle_enabled()) {
    count_order_cycle_rows(std::count_if(row_cuts.begin(), row_cuts.end(),
                                         [](const Cut& c) { return std::strcmp(c.origin, "ordcyc") == 0; }));
  }
  if (log.verbosity() >= 2 && stats.rounds > 0) {
    char buf[400];
    int len = 0;
    for (size_t s = 0; s < seps.size(); ++s) {
      len += std::snprintf(buf + len, sizeof(buf) - len, " %s %.2fs", seps[s]->name(), sep_time[s]);
    }
    log.log(2, "  separation time:%s; LP re-solves %.2fs\n", buf, lp_time);
    // Cut rows left in the LP by separator (compare with other solvers' "cutting planes" statistics).
    std::vector<std::pair<std::string, int>> by_origin;
    for (const Cut& c : row_cuts) {
      auto it = std::find_if(by_origin.begin(), by_origin.end(), [&](const auto& e) { return e.first == c.origin; });
      if (it == by_origin.end()) by_origin.emplace_back(c.origin, 1);
      else ++it->second;
    }
    std::string s;
    for (const auto& [name, cnt] : by_origin) s += " " + name + " " + std::to_string(cnt);
    log.log(2, "  cut rows by separator:%s\n", s.c_str());
    if (trace) {
      log.log(2, "  churn: %lld cuts added (%lld re-added from the dropped list, %lld re-separated), %lld removed for "
              "slack, %zu distinct cuts in the LP at some point, %zu in the dropped list\n", tr_added, tr_readded,
              tr_resep, tr_removed, seen_rows.size(), dropped.size());
    }
  }
  if (stage && stage->probe) {
    stage->work = stage_work();
    return stats;
  }
  if (stage) {
    // A bound that did not move keeps nothing, also when a round's LP ended infeasible: such a loop drops its rows
    // (below). Nor does a vertex that rests on no RLT row: the gain is that of further rounds of the other
    // separators (supportcase33: -463.87 -> -460 by c-MIR, one RLT cut in round 1, none at the end).
    const double gain = stats.bound_after - stats.bound_before;
    const bool rows_pay = stage_rows(gain);
    stage->cut_off = cut_off;
    stage->keep = stats.rounds > 0 && stage->rlt_binding > 0 && gain > 1e-6 * std::max(1.0, std::abs(stats.bound_before)) &&
                  (cut_off || (lp_optimal && gain >= stage->need));
    if (stage->keep && !cut_off && !rows_pay) stage->keep = false, stage->rows_too_many = true;
    stage->work = stage_work();
    if (!stage->keep) return stats;  // the caller goes on with its own LP
  }
  // MILP_RLT=2: when the loop moved the bound (its rows stay), the RLT rows with a basic logical leave now, also at
  // zero slack, into the dropped list (the root loop's go to the node cut pool). The LP optimum stays, bound and
  // point, so the root's heuristics see what MILP_RLT=1 gives them (supportcase7's gain is that path: 6 RLT rows,
  // 54.5 -> 11.0 s); the tree's LPs keep only the RLT rows the vertex rests on. net12: RLT takes most of each
  // round's cuts and leaves 1445 of the 1590 cut rows, 735 of them basic at zero slack; with them the node LPs
  // take 2.7x the iterations (566 -> 1500 a node) and 120 s do not solve it; without them 118.9 s (off 110.0),
  // while rahue keeps its root gain (bound 0 -> 2.05) and solves (78.7 s; MILP_RLT=1 60.1, off unsolved).
  // The RLT stage ends the same way.
  if ((rlt_mode() == 2 || stage) && lp_optimal && stats.rounds > 0 &&
      stats.bound_after - stats.bound_before - fix_gain > 1e-6 * std::max(1.0, std::abs(stats.bound_before))) {
    int hist[4] = {0, 0, 0, 0};
    const size_t removed = remove_slack(-1, stats.rounds, hist, "rlt");
    if (removed > 0) log.log(2, "  %zu RLT rows with basic logicals removed at the end of the loop\n", removed);
  }
  if (opt.cut_age > 0 && lp_optimal && stats.rounds > 0) {
    // Cut rows with basic logicals leave now: the tree's LPs keep only the cuts the root LP vertex rests on.
    int hist[4] = {0, 0, 0, 0};
    const size_t removed = remove_slack(-1, stats.rounds, hist);
    log.log(2, "  %zu cut rows with basic logicals removed at the end of the loop\n", removed);
  }
  if (!rc_saved.empty()) {
    // Restore the bounds (boxed columns left at the wrong bound are flipped by the next solve).
    for (const auto& [j, b] : rc_saved) lp.set_col_bounds(j, b.first, b.second);
    log.log(2, "  cut loop reduced-cost fixing: %d bound changes on %zu columns\n", rc_fixed_total, rc_saved.size());
  }
  // flat_cuts bit 1: cuts that did not move the bound stay when they made the LP point more integral (at most
  // flat_keep times the fractional integer columns of the initial LP): only the rows with a basic logical leave.
  // Without it the tree's LPs start from the cut-free vertex again (CMS750_4).
  bool keep_flat = false;
  {
    if ((opt.flat_cuts & 1) && flat_lp && lp_optimal && stats.rounds > 0 && lp.num_rows() > first_removable &&
        stats.bound_after - stats.bound_before - fix_gain <= 1e-6 * std::max(1.0, std::abs(stats.bound_before)) &&
        static_cast<double>(frac_now) <= opt.flat_keep * static_cast<double>(frac_initial)) {
      // Counted first: at most flat_rows x the problem's rows may stay (cut rows that never moved the bound make
      // every node LP larger: fhnw-binpack4-4, 122 rows on 493, 65,000 nodes at twice the time).
      Index binding = 0;
      for (Index i = first_removable; i < lp.num_rows(); ++i) binding += !lp.row_is_basic(i) || i < r0;
      if (static_cast<double>(binding) <= opt.flat_rows * static_cast<double>(m0)) {
        int hist[4] = {0, 0, 0, 0};
        const size_t removed = remove_slack(-1, stats.rounds, hist);
        keep_flat = lp.num_rows() > first_removable;
        log.log(2, "  cuts did not improve the bound; %d fractional integer columns (initial LP %d): %d binding cut "
                "rows kept, %zu removed\n", static_cast<int>(frac_now), static_cast<int>(frac_initial),
                static_cast<int>(lp.num_rows() - first_removable), removed);
      }
    }
  }
  // Cuts that did not move the bound only make node LPs larger: drop them all.
  const bool flat_rows_go = !keep_flat && stats.rounds > 0 && lp.num_rows() > first_removable &&
      stats.bound_after - stats.bound_before - fix_gain <= 1e-6 * std::max(1.0, std::abs(stats.bound_before));
  auto drop_flat_rows = [&] {
    std::vector<Index> rows;
    for (Index i = first_removable; i < lp.num_rows(); ++i) rows.push_back(i);
    lp.remove_rows(rows);
    // Back to the rows of the initial LP: its optimal basis is optimal again. remove_rows drops the basis when a
    // removed row's logical is nonbasic, and the re-solve then started from the slack basis (triptim1: the root
    // LP took 36 s by barrier, and that dual simplex the remaining 245 s of a 300 s run).
    if (first_removable == r0) lp.set_basis(basis0);
    log.log(2, "  cuts did not improve the bound; removed\n");
  };
  // MILP_CUT_OFF_KEEP: a loop that ended on an infeasible or cut-off LP keeps the rows that made it so.
  const bool flat_cut_off = flat_rows_go && cut_off;
  const bool keep_cut_off = flat_cut_off && once_switch_on(OnceSwitch::CutOffKeep);
  if (flat_cut_off) {
    g_cut_off_loops.fetch_add(1, std::memory_order_relaxed);
    if (opt.first_root || opt.restart_root) g_cut_off_roots.fetch_add(1, std::memory_order_relaxed);
  }
  if (flat_rows_go && !keep_cut_off) drop_flat_rows();
  // Removing basic rows keeps the basis optimal; re-solve cheaply so that the
  // LP state is consistent for the caller.
  LpStatus end_status = LpStatus::Optimal;
  if (stats.rounds > 0 || !rc_saved.empty()) end_status = solve();
  if (keep_cut_off) {
    if (end_status == LpStatus::Infeasible || end_status == LpStatus::CutoffReached) {
      g_cut_off_kept.fetch_add(1, std::memory_order_relaxed);
      log.log(2, "  cuts did not improve the bound, but the LP is %s with them: %d cut rows kept\n",
              to_string(end_status), static_cast<int>(lp.num_rows() - first_removable));
    } else {  // the bounds restored above, a rescue within tolerance (farkas_tol_resolve) or a limit: no proof, as off
      drop_flat_rows();
      end_status = solve();
    }
  }
  if (cancel_agg_enabled() && lp.num_rows() == r0 + static_cast<Index>(row_cuts.size())) {  // else they have left
    CancelAggCounts c;
    for (const Cut& k : row_cuts) c.kept += std::strcmp(k.origin, "cagg") == 0;
    add_cancel_agg_counts(c);
  }
  if (opt.mir_retry && lp.num_rows() == r0 + static_cast<Index>(row_cuts.size())) {  // likewise
    for (size_t k = 0; k < row_cuts.size(); ++k) {
      if (!is_retry(row_cuts[k])) continue;
      ++retried.kept;
      retried.kept_binding += !lp.row_is_basic(r0 + static_cast<Index>(k));
    }
  }
  if (opt.mir_retry) add_mir_retry_counts(retried);
  metric(cut_off ? "end-cut-off" : "end", stats.rounds);
  // MILP_ROW_HULL's rows in this LP (none when the loop's cuts have all left; an RLT stage kept below may drop some).
  if (opt.row_hull && !stage && lp.num_rows() == r0 + static_cast<Index>(row_cuts.size())) {
    count_row_hull_final(std::count_if(row_cuts.begin(), row_cuts.end(),
                                       [](const Cut& c) { return std::strcmp(c.origin, "rowhull") == 0; }));
  }
  if (opt.cover_seq) {  // the rows of MILP_COVER_SEQ in this LP (none when the loop's cuts have all left)
    if (lp.num_rows() == r0 + static_cast<Index>(row_cuts.size())) {
      seq_counts.in_final_lp = std::count_if(row_cuts.begin(), row_cuts.end(), is_cover_seq);
    }
    add_cover_seq_counts(seq_counts);
  }
  if (opt.imp_clique) {  // MILP_IMP_CLIQUE's rows in this LP (likewise)
    if (end_status == LpStatus::Optimal && lp.num_rows() == r0 + static_cast<Index>(row_cuts.size())) {
      for (size_t k = 0; k < row_cuts.size(); ++k) {
        if (!is_imp_clique(row_cuts[k])) continue;
        ++imp_counts.in_final_lp;
        imp_counts.final_binding += !lp.row_is_basic(r0 + static_cast<Index>(k));
      }
    }
    add_imp_clique_counts(imp_counts);
  }
  if (zho_loop) {
    if (lp.num_rows() == r0 + static_cast<Index>(row_cuts.size())) {  // else they have left
      for (size_t k = 0; k < row_cuts.size(); ++k) {
        if (!zh_overlap_cut(row_cuts[k])) continue;
        ++zho.end_rows;
        zho.end_binding += end_status == LpStatus::Optimal && !lp.row_is_basic(r0 + static_cast<Index>(k));
      }
    }
    add_zh_overlap_counts(zho);
  }
  if (end_status == LpStatus::Optimal) profile_bound("end");
  // The RLT stage (CutLoopOptions::rlt_stage). The LP and everything the loop returns are as without it up to here and
  // stay so unless the stage is kept: it works on copies, calls none of the search's callbacks (on_lp records
  // global bounds, fix_fn fixes columns for good) and takes its work off this thread's count.
  auto rlt_second_stage = [&] {
    if (timer.elapsed() >= opt.time_limit || (opt.stop && opt.stop->load()) || interrupted() || work::stop_reached()) return;
    if (count_frac() == 0) return;
    const double z0 = lp.objective(), tiny = 1e-6 * std::max(1.0, std::abs(z0));
    const double co = opt.rlt_cutoff_fn ? std::min(cutoff, opt.rlt_cutoff_fn()) : cutoff;
    const double loop_gain = std::max(0.0, stats.bound_after - stats.bound_before - fix_gain);
    const double base = is_finite(co) ? co - z0 : loop_gain;
    if (is_finite(co) && !(base > tiny)) return;  // the gap is closed
    const double so_far = std::max(static_cast<double>(lp.work()), initial_work) + static_cast<double>(sep_units);
    long long cap = static_cast<long long>(std::max(opt.rlt_work_min, opt.rlt_work * so_far));
    long long cap_kept = std::max(cap, static_cast<long long>(std::max(opt.rlt_work_kept_min, opt.rlt_work_kept * so_far)));
    if (const long long left = work::stop_left(); left >= 0) cap = std::min(cap, left), cap_kept = std::min(cap_kept, left);
    const double t0 = timer.elapsed();
    long long spent = 0;
    const double shown = p.display_sense * (z0 + p.offset);
    // One try on a copy of the LP: the probe of a budget (rlt_budget), or the stage itself.
    struct Try {
      RltStage st;
      CutLoopStats ss;
      std::unique_ptr<DualSimplex> trial;  // null: no violated cut, or no work left for a round
      std::vector<Cut> dropped;
    };
    auto run = [&](Try& t, bool probe, long long work_cap, long long work_cap_kept) {
      RltStage& st = t.st;
      st.need = std::max(opt.rlt_gain * base, tiny);
      if (loop_gain > tiny) st.loop_gain = loop_gain;  // else no row count tells anything
      st.degenerate = initial_degenerate;
      st.work_cap = work_cap, st.work_cap_kept = work_cap_kept;
      st.sepa = make_rlt_separator();
      st.probe = probe;
      if (probe && opt.rlt_sign >= 0.0) st.sign_at = opt.rlt_sign * st.need;
      work::Collect collect(&spent);
      // First the separator alone at the loop's last point: without a violated cut there is nothing to copy for.
      const double* x = lp.x();
      SepaContext ctx{p, lp, x, m0, data, 1, popt.max_nnz};
      ctx.threads = opt.threads;
      if (probe) ctx.max_work = work_cap;
      std::vector<Cut> cand;
      st.sepa->separate(ctx, cand);
      work::add(st.sepa->work());
      st.work = st.sepa->work();
      CutPool pool(p, popt);
      int violated = 0;
      if (probe) st.found = cand;
      for (Cut& c : cand) violated += pool.add(std::move(c), x);
      if (violated == 0 || st.work >= work_cap) return;
      if (lp.num_rows() == r0 + static_cast<Index>(row_cuts.size())) st.rows = row_cuts;  // else they have left
      st.loop_rows = st.rows.size();
      st.dropped = dropped;
      CutLoopOptions so = opt;
      so.rlt_stage = false;
      so.order_cycle = order_cuts;
      so.first_root = so.restart_root = so.mir_retry = so.cover_seq = so.imp_clique = false;
      so.in_stage = &st;
      so.max_rounds = opt.rlt_rounds, so.max_rounds_cheap = 0;
      so.max_cuts_per_round = popt.max_cuts;
      so.time_share = 0.0;
      so.prior_iterations = init_iters;
      so.degen_moves = 0, so.flat_cuts = 0;
      so.cheap_gap = 0.0;
      so.on_lp = {}, so.initial_checkpoint = {}, so.cutoff_fn = {}, so.gap_closed = {}, so.fix_fn = {};
      so.debug_point = &debug_sol;
      if (probe) so.threads = 1;  // one separator
      t.trial = std::make_unique<DualSimplex>(lp);
      t.ss = cut_loop(p, *t.trial, so, log, timer, cutoff, all_cuts, &data, &t.dropped);
    };
    // Counted for the whole process (rlt_stage_counts): every stage that reached the separator, kept or not.
    auto count_undone = [&] {
      g_rlt_undone_us.fetch_add(static_cast<long long>(1e6 * (timer.elapsed() - t0)), std::memory_order_relaxed);
      g_rlt_undone_work.fetch_add(spent, std::memory_order_relaxed);
      const double share = static_cast<double>(spent) / std::max(1.0, so_far);
      double old = g_rlt_undone_share.load(std::memory_order_relaxed);
      while (share > old && !g_rlt_undone_share.compare_exchange_weak(old, share, std::memory_order_relaxed)) {
      }
    };
    g_rlt_tried.fetch_add(1, std::memory_order_relaxed);
    if (opt.rlt_budget > 0.0) {
      const long long left = work::stop_left();
      long long budget = std::max<long long>(1, static_cast<long long>(opt.rlt_budget * so_far));
      if (left >= 0) budget = std::min(budget, left);
      Try t;
      run(t, true, budget, budget);
      const bool go = t.trial && (t.st.sign || opt.rlt_sign < 0.0);
      char marks[200];
      int len = 0;
      marks[0] = '\0';
      for (int k = 0; k < 6; ++k) {
        if (t.st.marks[k] < 0) continue;
        len += std::snprintf(marks + len, sizeof(marks) - static_cast<size_t>(len), " %g@%.3f%%", RltStage::kMarks[k],
                             100.0 * static_cast<double>(t.st.marks[k]) / std::max(1.0, so_far));
      }
      log.log(1, "RLT probe: %d rounds at bound %.10g, %.3g of the gain that keeps the stage%s (reached:%s), work %.3g of %.3g, "
              "%.3f%% of the root's %.3g, %.3fs: %s\n", t.ss.rounds, shown, t.st.best / t.st.need,
              t.st.sign && !(t.st.best >= t.st.sign_at) ? " and cut off" : "", marks, static_cast<double>(spent),
              static_cast<double>(budget), 100.0 * static_cast<double>(spent) / std::max(1.0, so_far), so_far,
              timer.elapsed() - t0, go ? "extended" : "undone");
      if (!go) {
        count_undone();
        return;
      }
      g_rlt_extended.fetch_add(1, std::memory_order_relaxed);
      if (left >= 0) cap = std::min(cap, std::max<long long>(0, left - spent)), cap_kept = std::min(cap_kept, std::max<long long>(0, left - spent));
    }
    Try t;
    run(t, false, cap, cap_kept);
    RltStage& st = t.st;
    const CutLoopStats& ss = t.ss;
    if (t.trial && st.keep) {
      g_rlt_kept.fetch_add(1, std::memory_order_relaxed);
    } else {
      count_undone();
      if (opt.rlt_budget > 0.0) g_rlt_in_vain.fetch_add(1, std::memory_order_relaxed);
    }
    if (!t.trial) {
      log.log(1, "RLT stage: no violated cut at bound %.10g, work %.3g of %.3g, %.2fs: undone\n", shown,
              static_cast<double>(spent), static_cast<double>(cap), timer.elapsed() - t0);
      return;
    }
    const double gain = ss.rounds > 0 ? ss.bound_after - z0 : 0.0;
    log.log(1, "RLT stage: %d rounds, %d RLT rows (%d binding), cut rows %zu -> %zu, bound %.10g -> %.10g%s, %.3g of %s "
            "(needs %.3g), work %.3g of %.3g, %.2fs: %s\n", ss.rounds, st.rlt_rows, st.rlt_binding, st.loop_rows, st.rows_left,
            shown, p.display_sense * (z0 + gain + p.offset), st.cut_off ? " and cut off" : "", base > 0.0 ? gain / base : 0.0,
            is_finite(co) ? "the gap" : "the loop's gain", opt.rlt_gain, static_cast<double>(spent),
            static_cast<double>(st.work_cap), timer.elapsed() - t0,
            st.keep ? "kept" : st.rows_too_many ? "too many rows for the gain, undone" : "undone");
    if (!st.keep) return;
    work::add(spent);
    lp = std::move(*t.trial);
    dropped = std::move(t.dropped);
    stats.rounds += ss.rounds, stats.cuts_added += ss.cuts_added;
    stats.cuts_carried += ss.cuts_carried, stats.max_carry = std::max(stats.max_carry, ss.max_carry);
    stats.bound_after = ss.bound_after;
    stats.resolve_iterations += ss.resolve_iterations, stats.resolve_time += ss.resolve_time;
    stats.sep_time += ss.sep_time;
    stats.sepa = ss.sepa;  // the loop's own are added below
    if (!st.cut_off && opt.on_lp) opt.on_lp(lp);
  };
  if (opt.rlt_stage && lp_optimal && end_status == LpStatus::Optimal) rlt_second_stage();
  if (dropped_out) {
    for (Cut& c : dropped) c.pool_id = -1;
    *dropped_out = std::move(dropped);
  }
  for (const auto& s : seps) s->add_counts(stats.sepa);
  stats.cut_off = cut_off;
  return stats;
}

}  // namespace milp
