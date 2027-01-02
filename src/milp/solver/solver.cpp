#include "milp/solver/solver.hpp"
#include "milp/solver/multiobj.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

#include "milp/conic/infeasible.hpp"
#include "milp/conic/recentre.hpp"
#include "milp/conic/relaxation.hpp"
#include "milp/conic/socp.hpp"
#include "milp/core/heap_count.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/log.hpp"
#include "milp/core/once_switch.hpp"
#include "milp/core/step_stop.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/cuts/cancel_agg.hpp"
#include "milp/cuts/cover_seq.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/cuts/cut_frac.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/cuts/imp_clique.hpp"
#include "milp/cuts/mcf.hpp"
#include "milp/cuts/order_cycle.hpp"
#include "milp/cuts/row_hull.hpp"
#include "milp/heuristics/fpr.hpp"
#include "milp/heuristics/group_lns.hpp"
#include "milp/heuristics/lattice.hpp"
#include "milp/heuristics/lattice_eq.hpp"
#include "milp/heuristics/lmip.hpp"
#include "milp/heuristics/pack_repair.hpp"
#include "milp/heuristics/paired_patterns.hpp"
#include "milp/heuristics/stage_beam.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/io/solution.hpp"
#include "milp/lp/pivot_mask.hpp"
#include "milp/lp/recession.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/dicut_rows.hpp"
#include "milp/presolve/fixed_sides.hpp"
#include "milp/presolve/implied_int.hpp"
#include "milp/presolve/int_fold.hpp"
#include "milp/presolve/merge_items.hpp"
#include "milp/presolve/parity_fix.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/presolve/schedule_pred.hpp"
#include "milp/qp/miqp.hpp"
#include "milp/qp/qp.hpp"
#include "milp/qp/qp_presolve.hpp"
#include "milp/qp/qp_work.hpp"
#include "milp/qp/quad_ray.hpp"
#include "milp/search/band_ray.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/branch_net.hpp"
#include "milp/search/centre_fix.hpp"
#include "milp/search/exact_repair.hpp"
#include "milp/search/obj_step.hpp"
#include "milp/search/orbitope.hpp"
#include "milp/search/quad_fold.hpp"
#include "milp/search/sum_cols.hpp"
#include "milp/search/sb_proof.hpp"
#include "milp/search/sst.hpp"
#include "milp/search/symmetry.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/answer_repair.hpp"
#include "milp/solver/argmin_weights.hpp"
#include "milp/solver/assign_enum.hpp"
#include "milp/solver/block_color.hpp"
#include "milp/solver/block_split.hpp"
#include "milp/solver/col_unit.hpp"
#include "milp/solver/cumulative.hpp"
#include "milp/solver/cut_pack.hpp"
#include "milp/solver/gap_check.hpp"
#include "milp/solver/duals.hpp"
#include "milp/solver/exact_cover.hpp"
#include "milp/solver/fix_solve.hpp"
#include "milp/solver/fleet_agg.hpp"
#include "milp/solver/fold_early.hpp"
#include "milp/solver/itemset_enum.hpp"
#include "milp/solver/near_convex.hpp"
#include "milp/solver/obj_shift.hpp"
#include "milp/solver/partition_max.hpp"
#include "milp/solver/pattern_bound.hpp"
#include "milp/solver/peak_load.hpp"
#include "milp/solver/balance_split.hpp"
#include "milp/solver/postsolve.hpp"
#include "milp/solver/quad_answer.hpp"
#include "milp/solver/quad_point.hpp"
#include "milp/solver/quad_presolve.hpp"
#include "milp/solver/quad_subst.hpp"
#include "milp/solver/recogniser_log.hpp"
#include "milp/solver/reformulate.hpp"
#include "milp/solver/soft_grid.hpp"
#include "milp/solver/square_terms.hpp"
#include "milp/solver/start.hpp"
#include "milp/solver/start_replan.hpp"

namespace milp {

const char* to_string(Status s) {
  switch (s) {
    case Status::Unknown: return "UNKNOWN";
    case Status::Optimal: return "OPTIMAL";
    case Status::Infeasible: return "INFEASIBLE";
    case Status::Unbounded: return "UNBOUNDED";
    case Status::InfeasibleOrUnbounded: return "INF_OR_UNBD";
    case Status::TimeLimit: return "TIME_LIMIT";
    case Status::NodeLimit: return "NODE_LIMIT";
    case Status::MemoryLimit: return "MEMORY_LIMIT";
    case Status::IterationLimit: return "ITERATION_LIMIT";
    case Status::Interrupted: return "INTERRUPTED";
    case Status::NumericalError: return "NUMERIC";
    case Status::NonConvex: return "NONCONVEX";
  }
  return "UNKNOWN";
}

namespace {
std::atomic<long long> g_restart_worse{0}, g_restart_kept{0};  // restart_keep_inc_counts
std::atomic<long long> g_debug_restart_discards{0};            // debug_restart_discards

// refused_resolve_counts (resolve_beside_refused): RefusedResolveCounts' fields, process-wide.
struct RefusedResolveTally {
  std::atomic<long long> resolves{0}, optimal{0}, optimal_misses{0}, verdict{0}, bound{0}, limit{0}, numeric{0},
      returned{0};
};
RefusedResolveTally g_refused_resolves;

// MILP_ANSWER_RETRY: set while this thread solves a model again after a refused answer (retry_refused_answer), for
// the searches' SearchOptions::answer_exact.
thread_local bool t_answer_exact = false;
struct AnswerExactScope {
  AnswerExactScope() { t_answer_exact = true; }
  ~AnswerExactScope() { t_answer_exact = false; }
  AnswerExactScope(const AnswerExactScope&) = delete;
  AnswerExactScope& operator=(const AnswerExactScope&) = delete;
};

// unbounded_original_counts (judge_unbounded): UnboundedOriginalCounts' fields, process-wide.
struct UnboundedOriginalTally {
  std::atomic<long long> claims{0}, rays{0}, again{0}, numeric{0}, exact{0};
};
UnboundedOriginalTally g_unbd_orig;

// band_ray_counts (judge_band_ray): BandRayCounts' fields, process-wide.
struct BandRayTally {
  std::atomic<long long> checked{0}, columns{0}, exact{0}, lps{0}, rays{0}, unconfirmed{0}, work{0};
};
BandRayTally g_band_ray;

// unbounded_confirm_counts (confirm_unbounded): UnboundedConfirmCounts' fields, process-wide.
struct UnboundedConfirmTally {
  std::atomic<long long> asked{0}, columns{0}, claimed{0}, exact{0}, lps{0}, rays{0}, refuted{0}, work{0}, kept{0};
};
UnboundedConfirmTally g_unbd_confirm;
}  // namespace

UnboundedOriginalCounts unbounded_original_counts() {
  const UnboundedOriginalTally& n = g_unbd_orig;
  return {n.claims.load(), n.rays.load(), n.again.load(), n.numeric.load(), n.exact.load()};
}

BandRayCounts band_ray_counts() {
  const BandRayTally& n = g_band_ray;
  return {n.checked.load(), n.columns.load(),     n.exact.load(), n.lps.load(),
          n.rays.load(),    n.unconfirmed.load(), n.work.load()};
}

UnboundedConfirmCounts unbounded_confirm_counts() {
  const UnboundedConfirmTally& n = g_unbd_confirm;
  return {n.asked.load(), n.columns.load(), n.claimed.load(), n.exact.load(),
          n.lps.load(),   n.rays.load(),    n.refuted.load(), n.work.load(), n.kept.load()};
}

RestartKeepIncCounts restart_keep_inc_counts() { return {g_restart_worse.load(), g_restart_kept.load()}; }
long long debug_restart_discards() { return g_debug_restart_discards.load(); }

RefusedResolveCounts refused_resolve_counts() {
  const RefusedResolveTally& n = g_refused_resolves;
  return {n.resolves.load(), n.optimal.load(), n.optimal_misses.load(), n.verdict.load(),
          n.bound.load(),    n.limit.load(),   n.numeric.load(),        n.returned.load()};
}

bool settle_offered(const Model& model, std::vector<double>* x) {
  constexpr double kTol = 1e-6;
  if (model.violation(*x).max() > kTol) return false;
  RoundedPoint whole = round_integers(model, *x);
  if (whole.moved && !(model.violation(whole.x).max() > kTol)) *x = std::move(whole.x);
  return true;
}

const char* to_string(LpMethod m) {
  switch (m) {
    case LpMethod::Auto: return "auto";
    case LpMethod::Simplex: return "simplex";
    case LpMethod::Barrier: return "barrier";
  }
  return "auto";
}

namespace {

// The bound of mr that is proved without the certificate of MILP_SOFT_GRID=2 (MipResult::soft_grid).
double proven_bound(const MipResult& mr) { return mr.soft_grid ? std::min(mr.bound, mr.soft_grid_lower) : mr.bound; }

// mr's bound raised to b, proved by another solve of the same problem without the certificate. The certificate's own
// value stays: soft_grid_answer holds the returned point to it, and a point within the tolerances may lie below b.
void raise_bound(MipResult& mr, double b) {
  if (b > mr.bound) mr.bound = b;
  if (mr.soft_grid && b > mr.soft_grid_lower) mr.soft_grid_lower = b;
}

// The number of searches that search() runs beside each other.
int race_size(const SolverParams& params) {
  if (params.deterministic) return 1;
  const int threads = params.threads > 0 ? params.threads : static_cast<int>(std::thread::hardware_concurrency());
  return std::max(1, std::min(params.racing, std::max(1, threads)));
}

// Branch-and-bound, optionally as a race of differently seeded searches that
// share incumbents; the first search to finish stops the others.
MipResult search(const MipProblem& q, const SolverParams& params, const Logger& log, const Timer& timer,
                 const SearchOptions& opts) {
  const int threads = params.threads > 0 ? params.threads : static_cast<int>(std::thread::hardware_concurrency());
  const int K = race_size(params);
  if (K <= 1) return branch_and_bound(q, params, log, timer, opts);
  log.log(1, "Racing %d searches with %d threads each\n", K, std::max(1, threads / K));
  std::atomic<bool> stop{false};
  SharedIncumbent shared;
  std::atomic<int> winner{-1};
  std::vector<MipResult> res(K);
  std::vector<long long> race_work(static_cast<size_t>(K), 0);  // work counts (core/work.hpp), added after the join
  std::vector<std::thread> pool;
  for (int k = 0; k < K; ++k) {
    pool.emplace_back(inherit_interrupt([&, k] {
      work::Collect wc(&race_work[static_cast<size_t>(k)]);
      SolverParams pk = params;
      pk.threads = std::max(1, threads / K);
      pk.seed = params.seed + 7919u * static_cast<unsigned>(k);
      pk.verbosity = k == 0 ? params.verbosity : 0;
      Logger lk(pk.verbosity);
      SearchOptions ok = opts;
      ok.stop_flag = &stop;
      ok.shared = &shared;
      // Each of these would leave the race for a problem of its own.
      ok.allow_sum_cols = ok.allow_centre_fix = false, ok.defined_sums = {};
      ok.feasibility_jump = opts.feasibility_jump && k == 0;
      if (k > 0) ok.candidate.clear(), ok.group_lns.clear();  // offered once; the others get it as a shared incumbent
      res[k] = branch_and_bound(q, pk, k == 0 ? log : lk, timer, ok);
      if (res[k].status != Status::Interrupted) {
        int expected = -1;
        if (winner.compare_exchange_strong(expected, k)) stop = true;
      }
    }));
  }
  for (auto& t : pool) t.join();
  for (long long rw : race_work) work::add(rw);
  const int w = winner.load() >= 0 ? winner.load() : 0;
  MipResult out = std::move(res[w]);
  for (int k = 0; k < K; ++k) {
    if (k == w) continue;
    out.nodes += res[k].nodes;
    out.lp_iterations += res[k].lp_iterations;
    if (res[k].has_solution && (!out.has_solution || res[k].objective < out.objective)) {
      out.has_solution = true;
      out.x = res[k].x;
      out.objective = res[k].objective;
      out.polish_refused = res[k].polish_refused;  // of that answer (T-0358)
      out.polish_x = res[k].polish_x;
    }
    if (out.status != Status::Optimal && out.status != Status::Infeasible) raise_bound(out, proven_bound(res[k]));
  }
  if (out.has_solution) out.bound = std::min(out.bound, out.objective);
  return out;
}

// MILP_SUM_COLS=2 (search/sum_cols.hpp): the hooks of a search of q (SearchOptions) for a search of the problem with
// root's sums, whose points are q's with the sums' values behind them.
void hooks_with_sums(const std::shared_ptr<const SumRoot>& root, SearchOptions& o) {
  auto base = [root](const std::vector<double>& x) {
    std::vector<double> y = x;
    root->restrict(y);
    return y;
  };
  if (o.on_incumbent) {
    o.on_incumbent = [base, f = std::move(o.on_incumbent)](const std::vector<double>& x, double bound) { f(base(x), bound); };
  }
  o.take_offered = nullptr;  // it gives points of q
  if (o.refused_check) {
    o.refused_check = [base, f = std::move(o.refused_check)](const std::vector<double>& x) { return f(base(x)); };
  }
  if (o.incumbent_check) {
    o.incumbent_check = [base, root, f = std::move(o.incumbent_check)](const std::vector<double>& x, double objective,
                                                                       std::vector<double>* better) {
      const auto verdict = f(base(x), objective, better);
      if (better) root->extend(*better);
      return verdict;
    };
  }
  if (o.soft_grid) {
    o.soft_grid.check = [base, f = std::move(o.soft_grid.check)](const std::vector<double>& x) { return f(base(x)); };
  }
}

// MILP_SUM_COLS=4 (search/sum_cols.hpp): SearchOptions::defined_sums of a search of q = pre.reduced(). At most
// 2e7 + 20 nnz entries of pre's record, or what is left of the solve's work limit.
std::function<void(double, std::vector<ColumnSum>*)> defined_sums_of(const Presolver& pre, const MipProblem& q, const Logger& log) {
  return [&pre, &q, &log](double seconds, std::vector<ColumnSum>* sums) {
    long long limit = 20000000LL + 20LL * static_cast<long long>(q.A.nnz());
    if (const long long left = work::stop_left(); left >= 0) limit = std::min(limit, left);
    Presolver::DefinedIntegers d = pre.defined_integers(limit, seconds);
    work::add(d.work);
    log.log(2, "SUMCOLS stage=record found=%zu work=%lld limit=%lld%s\n", d.found.size(), d.work, limit,
            d.stopped ? " stopped" : "");
    sums->reserve(d.found.size());
    for (Presolver::DefinedInteger& f : d.found) {
      ColumnSum s;
      s.terms = std::move(f.terms);
      s.lb = f.lb - f.constant, s.ub = f.ub - f.constant;
      s.source = SumSource::Defined;
      sums->push_back(std::move(s));
    }
  };
}

// Then the search of that problem, `with`, after the search `first` of q with the options o ended for the sums. Its
// result, in the columns of `with`, stands for both: the work, points and bound of the first are in it.
MipResult search_with_sums(const MipProblem& with, MipResult first, const SolverParams& params, const Logger& log,
                           const Timer& timer, SearchOptions o) {
  const std::shared_ptr<const SumRoot> root = first.sum_root;
  long long entries = 0;
  for (const ColumnSum& s : root->sums) entries += static_cast<long long>(s.terms.size()) + 1;
  log.log(1, "Sum columns: %zu sums of integer columns in the model, %lld entries added to %lld (MILP_SUM_COLS)\n",
          root->sums.size(), entries, static_cast<long long>(root->base->A.nnz()));
  SumColCounts counts;
  counts.models = 1, counts.columns = static_cast<long long>(root->sums.size());
  for (const ColumnSum& s : root->sums) counts.defined_columns += s.source == SumSource::Defined ? 1 : 0;
  counts.defined_models = counts.defined_columns > 0 ? 1 : 0;
  add_sum_col_counts(counts);
  o.allow_sum_cols = false, o.defined_sums = {};
  o.sum_root = root;
  o.candidate.clear();  // offered to the first search
  hooks_with_sums(root, o);
  if (first.has_solution) root->extend(first.x);
  if (!first.refused_x.empty()) root->extend(first.refused_x);
  // The point to start from: the first search's incumbent, else the start it could not take. The cutoff is the better of
  // the two objectives.
  if (first.has_solution) {
    o.start = first.x;
    o.start_objective = std::min(first.objective, root->start_objective);
  } else {
    root->extend(o.start);
  }
  if (!o.debug_point.empty()) root->extend(o.debug_point);
  MipResult mr = search(with, params, log, timer, o);
  mr.nodes += first.nodes;
  mr.lp_iterations += first.lp_iterations;
  mr.incumbent_refused = mr.incumbent_refused || first.incumbent_refused;
  if (first.refused_objective < mr.refused_objective) {
    mr.refused_x = std::move(first.refused_x);
    mr.refused_objective = first.refused_objective;
  }
  // A point the second search did not take as it is, or one it did not better: as after a restart.
  if (first.has_solution && (!mr.has_solution || first.objective < mr.objective)) {
    mr.has_solution = true;
    mr.x = std::move(first.x);
    mr.objective = first.objective;
    mr.claimed = first.claimed;
    mr.polish_refused = 0.0;
    mr.polish_x.clear();
    if (mr.status == Status::Infeasible) {
      mr.status = Status::Optimal;
      mr.bound = mr.objective;
    }
  }
  if (mr.status != Status::Optimal && mr.status != Status::Infeasible && mr.status != Status::Unbounded &&
      mr.status != Status::InfeasibleOrUnbounded && is_finite(first.bound)) {
    raise_bound(mr, first.bound);
  }
  if (mr.has_solution) mr.bound = std::min(mr.bound, mr.objective);
  return mr;
}

// The limit of which a solve that has used `nodes` nodes has nothing left, as its status; Unknown: none.
Status limit_reached(const SolverParams& params, const Timer& timer, const SearchOptions& o, long long nodes) {
  if (timer.elapsed() >= params.time_limit) return Status::TimeLimit;
  if (params.deterministic && o.work_stop >= 0 && work::now() >= o.work_stop) {
    return Status::IterationLimit;  // SolverParams::work_limit, as the search reports it
  }
  if (params.node_limit >= 0 && nodes >= params.node_limit) return Status::NodeLimit;
  return Status::Unknown;
}

// What such a solve has left of its limits, for the log.
std::string limits_left(const SolverParams& params, const Timer& timer, const SearchOptions& o, long long nodes) {
  char left[160];
  int k = std::snprintf(left, sizeof left, "%.3gs", std::max(0.0, params.time_limit - timer.elapsed()));
  if (params.node_limit >= 0) {
    k += std::snprintf(left + k, sizeof left - static_cast<size_t>(k), ", %lld nodes",
                       std::max(0LL, params.node_limit - nodes));
  }
  if (params.deterministic && o.work_stop >= 0) {
    std::snprintf(left + k, sizeof left - static_cast<size_t>(k), ", work %lld", std::max(0LL, o.work_stop - work::now()));
  }
  return left;
}

MipResult resolve_beside_refused(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                                 SearchOptions o, MipResult first, bool race);

// The answer mr of the problem that `fold` made of p, for p (FixedColumnFold::restore_values).
void restore_folded_values(const FixedColumnFold& fold, const MipProblem& p, MipResult& mr) {
  if (!mr.has_solution || !fold.restore_values(p, mr.x)) return;
  mr.objective = p.objective(mr.x);
  if (mr.status != Status::Unbounded) mr.bound = std::min(mr.bound, mr.objective);
}

// The search of p without presolve after solve_presolved returned false, with its result `first` (racing as search()
// if `race`, else one branch_and_bound). When first.discarded (a presolved search ran and its answer was dropped:
// refused_point_holds, or a postsolved point that fails p), the re-solve continues that search instead of starting
// over (T-0162):
//  - its point (first.resolve_start) is the start when it is better than o.start, and the answer when the re-solve
//    ends with no solution (before, the re-solve started from the user's start only, and a time limit could leave
//    it with no solution where the presolved search had one). A re-solve with a solution keeps its own, even a
//    worse one: that point holds p within 1e-6 only, and the search's final polish may have traded it for the exact
//    point at what the tolerance bought (scaled fuzz, tight_row 1410002 #683: -235.0705 with a violation of 1.2e-7,
//    the exact optimum -235.0538);
//  - the re-solve gets what is left of the node limit (it had a new one: a node limit counted twice), and its nodes
//    and LP iterations include the first search's. The time limit and o.work_stop are absolute already;
//  - with nothing left of a limit the re-solve is not run, and its status is that limit's.
// MILP_DEBUG_RESOLVE_WAIT=<seconds> (development: tests of the time limit here) waits that long first.
// With first.fallback (MILP_HOLDS_EXACT=2) the re-solve runs beside that point: resolve_beside_refused.
// MILP_FIXED_SIDE_EXACT (presolve/fixed_sides.hpp): a problem whose fixed columns round in a row is searched with them
// folded into its sides. solve_plain folds the user's problem; what is left for here is a restart's (the columns that
// the first search fixed, when the restarted problem is not presolved). Points that miss the folded rows are dropped,
// except first.fallback: it is known to miss a row exactly, and is only returned as NUMERIC. The miss is the exact one:
// the plain sum of a row with terms of 3e13 put a restart's right point 2.0e-4 off (1.2e-7 exactly), and the search
// without it found no point in 144228 nodes (scaled_near_parallel 6831002 #9532).
MipResult solve_without_presolve(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                                 SearchOptions o, const MipResult& first, bool race) {
  if (fixed_side_exact_enabled() && o.fold_fixed && fixed_columns_round(p)) {
    MipProblem folded = p;
    const FixedColumnFold fold = fold_fixed_columns(folded, log);
    if (fold.active()) {
      const auto misses = [&](const std::vector<double>& x) {
        return !x.empty() && !(folded.max_violation_exact(x, 0.0) <= 1e-6);
      };
      MipResult before = first;
      if (misses(before.resolve_start)) before.resolve_start.clear();
      if (misses(o.start)) o.start.clear(), o.start_objective = SearchOptions().start_objective;
      MipResult mr = solve_without_presolve(folded, params, log, timer, std::move(o), before, race);
      restore_folded_values(fold, p, mr);
      return mr;
    }
  }
  if (!first.discarded) return race ? search(p, params, log, timer, o) : branch_and_bound(p, params, log, timer, o);
  if (!first.fallback.empty()) return resolve_beside_refused(p, params, log, timer, std::move(o), first, race);
  if (const char* v = std::getenv("MILP_DEBUG_RESOLVE_WAIT")) {
    std::this_thread::sleep_for(std::chrono::duration<double>(std::atof(v)));
  }
  const std::vector<double>& kept = first.resolve_start;
  const double kept_obj = kept.empty() ? kInf : p.objective(kept);
  const double start_obj =
      o.start.empty() ? kInf : is_finite(o.start_objective) ? o.start_objective : p.objective(o.start);
  const bool use_kept = !kept.empty() && kept_obj < start_obj;
  if (use_kept) {
    o.start = kept;
    o.start_objective = kept_obj;
  }
  SolverParams rp = params;
  if (params.node_limit >= 0) rp.node_limit = std::max(0LL, params.node_limit - first.nodes);
  const Status limit = limit_reached(params, timer, o, first.nodes);
  MipResult mr;
  if (limit == Status::Unknown) {
    mr = race ? search(p, rp, log, timer, o) : branch_and_bound(p, rp, log, timer, o);
  } else {
    mr.status = limit;
    log.log(1, "Re-solve without presolve: %s reached before it (%lld nodes so far); %s\n", to_string(limit),
            first.nodes, use_kept ? "the presolved search's point is the answer" : "no solution");
  }
  mr.nodes += first.nodes;
  mr.lp_iterations += first.lp_iterations;
  if (use_kept && !mr.has_solution) {
    // No re-solve, or one with no solution: the start is the answer. A search that ends infeasible had it as its
    // cutoff.
    mr.has_solution = true;
    mr.x = kept;
    mr.objective = kept_obj;
    if (mr.status == Status::Infeasible) {
      mr.status = Status::Optimal;
      mr.bound = kept_obj;
    } else if (mr.status == Status::InfeasibleOrUnbounded) {
      mr.status = Status::Unbounded;
    }
  }
  if (mr.has_solution && mr.status != Status::Unbounded) mr.bound = std::min(mr.bound, mr.objective);
  return mr;
}

// MILP_FOLD_SPLIT_EARLY (solver/fold_early.hpp): mr is the search of q that followed a search of its fold (solve_int_folded's
// result `first`). If it was stopped, or a limit left no room for it, what the fold's search has shown stands: its bound, and
// where mr has no point the point split beside that search (also when q's start was as good, so that it was not used).
// `late` (deterministic mode; else empty) is such a point that the search of q did not get, as it depends on the clock: it
// counts only where the clock or an interrupt ended that search.
void keep_fold_answer(const MipProblem& q, const MipResult& first, const heap::scratch_vector<double>& late, MipResult* mr) {
  if (first.resolve_start.empty() && late.empty() && !(first.bound > -kInf)) return;
  if (mr->status == Status::Optimal || mr->status == Status::Infeasible || mr->status == Status::Unbounded ||
      mr->status == Status::InfeasibleOrUnbounded) {
    return;
  }
  if (!mr->has_solution && !first.resolve_start.empty()) {
    mr->has_solution = true;
    mr->x = first.resolve_start;
    mr->objective = q.objective(mr->x);
  }
  if (!late.empty() && (mr->status == Status::TimeLimit || mr->status == Status::Interrupted)) {
    std::vector<double> x(late.begin(), late.end());
    if (const double value = q.objective(x); !mr->has_solution || value < mr->objective) {
      mr->has_solution = true;
      mr->x = std::move(x);
      mr->objective = value;
    }
  }
  raise_bound(*mr, first.bound);
  if (mr->has_solution) mr->bound = std::min(mr->bound, mr->objective);
}

// MILP_HOLDS_EXACT=2 (T-0673; off by default). `first` is a presolved solve whose answer, postsolved, only the rows'
// exact miss refuses (first.fallback: the point the solver returns with the switch off). p is solved again without
// presolve as with =1, but that solve may not cost the answer: it is bounded, and the refused point stands behind it.
// The bound is the presolved solve's effort (from its presolve to its postsolve) times kRefusedResolveFactor, at least
// a floor: in work units in deterministic mode (so that the answer stays a function of the computation), in seconds
// otherwise; the caller's limits hold as before. The answers, in the order they are tested:
//  - OPTIMAL with a point whose exact miss is within 1e-6: that answer;
//  - infeasible or unbounded: that verdict. The refused point is no point of p (its miss is measured without
//    rounding), so it says nothing against the proof;
//  - everything else proves nothing for a point of p: OPTIMAL with a point that misses p exactly by more than 1e-6
//    (the search takes points by its double sums: unscaled near_parallel 6550006 #11379, the refused point again),
//    NUMERIC, its bound or a limit reached, an interrupt. The refused point is returned, or the re-solve's where that
//    is no worse, as NUMERIC. Only a re-solve that one of the caller's limits stopped with such a point that holds p
//    keeps its status.
// The bound returned is the better of the two solves', at most the objective.
// Measured with the re-solve unbounded (scaled near_parallel 6600001-6600003: 1319 re-solves in 36000 cases): its work
// is 1.2 times the presolved solve's in the median, 5.6 times at 99%, at most 1.2e7 units. This bound stops one of
// them, whose point misses a row too; a floor of 3e6 units would stop 8 of the 64 whose point holds.
constexpr double kRefusedResolveFactor = 2.0;
constexpr double kRefusedResolveWork = 1e7;   // deterministic mode: the least bound, work units
constexpr double kRefusedResolveTime = 1.0;   // default mode: the least bound, seconds
constexpr double kResolvedTerm = 17179869184.0;  // 2^34: half an ulp of a smaller term is below 1e-6 (answer_check.cpp)

MipResult resolve_beside_refused(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                                 SearchOptions o, MipResult first, bool race) {
  const std::vector<double> refused = std::move(first.fallback);
  first.fallback.clear();
  const double refused_obj = p.objective(refused);
  const double refused_miss = p.max_violation_exact(refused, 0.0);
  const double presolved_bound = std::isnan(first.bound) ? -kInf : first.bound;
  SolverParams rp = params;
  SearchOptions ro = o;
  char bound[64];
  if (params.deterministic) {
    const double w = std::min(
        4e18, std::max(kRefusedResolveWork, kRefusedResolveFactor * static_cast<double>(first.presolved_work)));
    const long long stop = work::now() + static_cast<long long>(w);
    if (ro.work_stop < 0 || stop < ro.work_stop) ro.work_stop = stop;
    std::snprintf(bound, sizeof bound, "work %.4g", w);
  } else {
    const double s = std::max(kRefusedResolveTime, kRefusedResolveFactor * first.presolved_time);
    rp.time_limit = std::min(params.time_limit, timer.elapsed() + s);
    std::snprintf(bound, sizeof bound, "%.3g s", s);
  }
  log.log(1, "The refused point (objective %.12g, a row missed by %.3g exactly) is kept; the re-solve without presolve "
          "gets at most %s (MILP_HOLDS_EXACT=2)\n", p.display_sense * refused_obj, refused_miss, bound);
  MipResult re = solve_without_presolve(p, rp, log, timer, std::move(ro), first, race);
  const double miss = re.has_solution ? p.max_violation_exact(re.x, 0.0) : 0.0;
  const bool holds = re.has_solution && miss <= 1e-6;
  const bool verdict = re.status == Status::Infeasible || re.status == Status::Unbounded ||
                       re.status == Status::InfeasibleOrUnbounded;
  // Stopped: by a limit of the caller's (or an interrupt), or, with all of those left, by the bound.
  const bool at_bound = (re.status == Status::TimeLimit || re.status == Status::IterationLimit) &&
                        limit_reached(params, timer, o, re.nodes) == Status::Unknown;
  const bool at_limit = !at_bound && (re.status == Status::TimeLimit || re.status == Status::IterationLimit ||
                                      re.status == Status::NodeLimit || re.status == Status::MemoryLimit ||
                                      re.status == Status::Interrupted);
  char found[96] = "no point";
  if (re.has_solution) {
    std::snprintf(found, sizeof found, "objective %.12g%s", p.display_sense * re.objective,
                  holds ? "" : ", a point that misses a row too");
  }
  RefusedResolveTally& n = g_refused_resolves;
  ++n.resolves;
  ++(re.status == Status::Optimal ? holds ? n.optimal : n.optimal_misses
     : verdict ? n.verdict : at_bound ? n.bound : at_limit ? n.limit : n.numeric);
  if (verdict || (re.status == Status::Optimal && holds)) {
    log.log(1, "Re-solve beside the refused point: %s, %s; taken\n", to_string(re.status), found);
    return re;
  }
  const double margin = holds ? 1e-6 * std::max(1.0, std::abs(refused_obj)) : 0.0;
  const bool own = re.has_solution && re.objective <= refused_obj + margin;
  if (!own) ++n.returned;
  log.log(1, "Re-solve beside the refused point: %s%s, %s; %s\n", to_string(re.status), at_bound ? " (its bound)" : "",
          found, own && at_limit && holds ? "taken"
                 : own                    ? "taken as NUMERIC, not proven"
                                          : "the refused point is returned as NUMERIC");
  if (!own) {
    re.has_solution = true;
    re.x = refused;
    re.objective = refused_obj;
    re.polish_refused = 0.0;  // (of the re-solve's point)
    re.polish_x.clear();
  }
  if (!own || !holds || !at_limit) re.status = Status::NumericalError;
  raise_bound(re, presolved_bound);
  re.bound = std::min(re.bound, re.objective);
  return re;
}

// MILP_POLISH_RESOLVE=1 (T-0358; off by default; read per solve, so tests can set it). `first` is the presolved
// search's answer, postsolved into p's columns, whose final polish refused the exact point because the incumbent's
// violations are beyond their rounding (MipResult::polish_refused; branch_and_bound.cpp, final_polish,
// MILP_FINAL_POLISH_EXACT): the incumbent's objective may profit from them, and the exact optimum may lie between the
// bound and the polished point with other integers, so the answer is OPTIMAL within the feasibility tolerance only.
// With the switch p is solved again without presolve, as the postsolve check does when the postsolved point fails p
// (solve_without_presolve): its start is the refused polished point (first.polish_x, its integers rounded and
// repaired as postsolved_start does; none if it cannot be made to hold p), and it has what is left of the time, work
// and node limits, never a new budget. Its answer is taken when it is OPTIMAL (with the presolved bound where that is
// higher and not above the answer); otherwise (a limit reached before or during it, no solution, numerical trouble)
// the presolved search's answer stands, with its status (OPTIMAL) and bound, as without the switch, and the re-solve's
// nodes and LP iterations count. Scaled fuzz with MILP_REDUNDANT_ABS=1 (T-0356), the full pipeline: tight_row 2165003
// #5191 answered -6.0038697, the incumbent 9.5e-7 beyond a row at 975 times its rounding (polished -6.0008263, the
// optimum -6.000945 with other integers), and 2240003 #2802 -0.1090157 (1.8e-8 beyond, 18 times; the optimum
// -0.1090008); without presolve both are exact. Main answered them exactly only by accident: its presolve dropped a
// row there, and the postsolve check failed and re-solved.
MipResult resolve_polish_refusal(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                                 SearchOptions o, MipResult first) {
  const bool on = [] {
    const char* v = std::getenv("MILP_POLISH_RESOLVE");
    return v && std::atoi(v) > 0;
  }();
  if (!on) {
    log.log(2, "Polish refusal on the presolved search: violations up to %.3g times their rounding (no re-solve; "
            "MILP_POLISH_RESOLVE=1)\n", first.polish_refused);
    return first;
  }
  if (first.status != Status::Optimal || !first.has_solution) return first;  // (the refusal comes with OPTIMAL only)
  const std::string left = limits_left(params, timer, o, first.nodes);
  MipResult d;  // the presolved search, discarded for the re-solve (as solve_presolved's discard)
  d.discarded = true;
  d.nodes = first.nodes;
  d.lp_iterations = first.lp_iterations;
  d.resolve_start = start_of(p, timer, params.time_limit, first.polish_x);
  log.log(1, "Polish refusal on the presolved search (MILP_POLISH_RESOLVE): objective %.12g, violations up to %.3g times "
          "their rounding, the polished point %s; re-solving without presolve with what is left of the limits (%s)\n",
          p.display_sense * first.objective, first.polish_refused,
          d.resolve_start.empty() ? "misses the model (no start)" : "the start", left.c_str());
  MipResult re = solve_without_presolve(p, params, log, timer, std::move(o), d, false);
  if (re.status == Status::Optimal && re.has_solution) {
    log.log(1, "Polish refusal re-solve: OPTIMAL %.12g (the presolved search's %.12g); taken\n",
            p.display_sense * re.objective, p.display_sense * first.objective);
    re.presolve = first.presolve;
    if (const double bound = proven_bound(first); bound <= re.objective) raise_bound(re, bound);
    return re;
  }
  log.log(1, "Polish refusal re-solve: %s, not finished; the presolved search's answer %.12g is kept (OPTIMAL)\n",
          to_string(re.status), p.display_sense * first.objective);
  first.nodes = re.nodes;  // the re-solve's include the presolved search's
  first.lp_iterations = re.lp_iterations;
  return first;
}

// MILP_NUMERIC_RESOLVE=1 (T-0468; the default is 2, below; read per solve, so tests can set it). `first` is the presolved
// search's answer, postsolved into p's columns, with status NUMERIC: LPs failed, nodes were dropped, and the answer
// (a point of p, or none) is not proven. With the switch p is solved again without presolve, as the postsolve check
// does when the postsolved point fails p (solve_without_presolve): from the presolved search's point, its integers
// rounded and repaired (start_of), with what is left of the time, work and node limits, never a new budget; with
// nothing left of one of them, or interrupted, there is no re-solve. The re-solve's answer is the solve's:
//  - finished (OPTIMAL, INFEASIBLE, unbounded): its status, point and bound;
//  - stopped (a limit, an interrupt): its status, with the better of the two points and the better of the two bounds;
//  - NUMERIC too: NUMERIC, with the presolved search's bound and the better of the two points. The same where the
//    re-solve finds p infeasible although the presolved search has a point that holds p within the tolerance: one
//    that start_of could not round, else it was the re-solve's start and is its answer.
// Nodes and LP iterations are those of both. The scaled presolve fuzz (seeds 4680001-3 x 12000 cases): 67 full
// pipelines end NUMERIC; the switch answers the 26 that solve without presolve, all right, and leaves the 41 that do
// not. With MILP_REDUNDANT_ABS=1 MILP_POLISH_RESOLVE=1 (T-0447) it answers implint 4470001 #4229 and tight_row 4470001
// #10719 as the solver does without those two.
// MILP_NUMERIC_RESOLVE=2 (T-0736; the default, 0: never): only where the presolved search ended at its root because no ray of its unbounded LP
// held on the presolved data (MILP_LP_RAY_VERIFY; SearchOptions::stop_refused_ray, set with this value). Presolve's
// aggregations round the coefficients, and a ray that cancels exactly in the model's rows can miss the presolved ones.
// The search ends there at once: without its root LP it can use up the time limit (unbdroot 6812003 #9556). And, with
// MILP_INC_ORIG=1 (T-1021), where the search refused points that the model does not hold: a leaf it could not close
// without them makes it NUMERIC, and with that switch off such a point is found out by postsolve_result, which leads to
// the same re-solve.
int numeric_resolve_mode() {
  const char* v = std::getenv("MILP_NUMERIC_RESOLVE");
  return v && *v ? std::atoi(v) : 2;
}

// The re-solve itself. why: the log's name for `first`, whose status is NUMERIC.
MipResult resolve_unproven(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                           SearchOptions o, MipResult first, const char* why) {
  if (interrupted()) return first;
  MipResult d;  // the presolved search, discarded for the re-solve (as solve_presolved's discard)
  d.discarded = true;
  d.nodes = first.nodes;
  d.lp_iterations = first.lp_iterations;
  if (first.has_solution) d.resolve_start = start_of(p, timer, params.time_limit, first.x);
  if (const Status limit = limit_reached(params, timer, o, first.nodes); limit != Status::Unknown) {
    log.log(1, "%s: no re-solve without presolve, %s reached\n", why, to_string(limit));
    return first;
  }
  char point[64] = "no point";
  if (first.has_solution) std::snprintf(point, sizeof point, "objective %.12g", p.display_sense * first.objective);
  log.summary("%s, %s%s; re-solving without presolve with what is left of the limits (%s)\n", why, point,
              !first.has_solution          ? ""
              : d.resolve_start.empty() ? " (its rounded point misses the model: no start)"
                                        : " (the start)",
              limits_left(params, timer, o, first.nodes).c_str());
  MipResult re = solve_without_presolve(p, params, log, timer, std::move(o), d, false);
  re.presolve = first.presolve;
  const bool infeasible = re.status == Status::Infeasible || re.status == Status::InfeasibleOrUnbounded;
  const bool numeric = re.status == Status::NumericalError || re.status == Status::Unknown ||
                       (infeasible && first.has_solution && !re.has_solution);
  const bool finished = !numeric && (infeasible || re.status == Status::Optimal || re.status == Status::Unbounded);
  char again[64] = "";
  if (re.has_solution) std::snprintf(again, sizeof again, " %.12g", p.display_sense * re.objective);
  log.log(1, "NUMERIC re-solve: %s%s; %s\n", to_string(re.status), again,
          numeric ? "the status stays NUMERIC" : finished ? "taken" : "stopped");
  if (finished) return re;
  const double bound = proven_bound(first);
  if (numeric) re.status = Status::NumericalError, re.bound = bound;
  raise_bound(re, bound);
  if (first.has_solution && (!re.has_solution || first.objective < re.objective)) {
    re.has_solution = true;
    re.x = std::move(first.x);
    re.objective = first.objective;
  }
  if (re.has_solution) re.bound = std::min(re.bound, re.objective);
  return re;
}

MipResult resolve_numeric(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                          SearchOptions o, MipResult first) {
  const int mode = numeric_resolve_mode();
  if (mode <= 0 || (mode == 2 && !first.refused_root_ray && !first.incumbent_refused)) {
    log.log(2, "The presolved search ended NUMERIC (no re-solve; MILP_NUMERIC_RESOLVE=1 makes one)\n");
    return first;
  }
  const char* why = mode == 2 && !first.refused_root_ray
                        ? "The presolved search refused points that the model does not hold and ended NUMERIC (MILP_INC_ORIG)"
                        : "The presolved search ended NUMERIC (MILP_NUMERIC_RESOLVE)";
  return resolve_unproven(p, params, log, timer, std::move(o), std::move(first), why);
}

// MILP_UNBD_ORIG (T-0840; on by default since T-0850; 0: off; read per solve): an answer UNBOUNDED (or INF_OR_UNBD) of the presolved
// search needs a ray of p. `first` is that answer, postsolved into p's columns. MILP_LP_RAY_VERIFY proves the ray on the
// rows the LP has, the presolved ones, and these can have a ray that p has not: of two rows that are copies of each other
// but for the last bits one is dropped (parallel rows), or their difference is rounded away (an equation substituted),
// and with unbounded columns a difference of any size is all that bounds the model. No reduction has to be named here:
// what counts is whether p's own rows have a ray. A small recession cone says it in exact arithmetic, the LP over a larger
// one with a proven ray or none (lp/recession.hpp; T-0850: that LP alone missed 1 true ray in 1,000 of such models).
// Without a ray p is solved again without presolve, as after a NUMERIC end, and the claim is gone: that solve's answer is
// taken, or the answer is NUMERIC. If it is UNBOUNDED too, its ray is one of p's rows, and it is taken unless the exact
// cone has none. The points of both are points of p. Linear problems only: the cone of another says nothing.
bool unbounded_original_enabled() {
  const char* v = std::getenv("MILP_UNBD_ORIG");
  return !(v && *v) || std::atoi(v) > 0;
}

// MILP_UNBD_CONFIRM (T-0983; on by default since T-1304, 0: off; read per solve): an answer UNBOUNDED (or INF_OR_UNBD) of a
// linear problem needs a ray in exact arithmetic, whichever solve claims it; refused there, the answer is NUMERIC. A ray that
// cannot be judged, for its size (lp/ray_refine.hpp takes some thousands of columns) or for want of time, leaves the answer
// as it is without the switch, and the log says so (T-1296). Every proof in doubles takes a miss of up to 1e-22 of a row's
// terms for 0 (DualSimplex::ray_refined), and where the columns are unbounded such a miss may be all that bounds the model
// (tools/adversary, copy 7299 #608: 3.6e-25, the optimum -1.5e25). MILP_UNBD_ORIG judges the presolved search only: not a
// solve without presolve, whether asked for, after a presolve that says 'unbounded or infeasible' or after a NUMERIC end.
// With the switch the ray of its larger cone's LP is confirmed too.
bool unbounded_confirm_enabled() {
  const char* v = std::getenv("MILP_UNBD_CONFIRM");
  return !v || !*v || std::atoi(v) > 0;
}

// A claim that rests on a ray of any gain (MipResult::band_ray) is judged as it was made: the LP over the larger cone
// looks for a ray of any gain too, and exact arithmetic confirms it.
MipResult judge_unbounded(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                          SearchOptions o, MipResult first) {
  if (p.nonlinear() || p.quadratic() || !p.implications.empty()) return first;
  g_unbd_orig.claims.fetch_add(1);
  const double t0 = timer.elapsed();
  const bool confirmed = first.band_ray || unbounded_confirm_enabled();  // the LP's ray, if there is one
  const ModelCone own = model_cone(p, params, timer, confirmed, nullptr, unbounded_confirm_enabled());
  const RecessionResult& cone = own.cone;
  const bool exact = own.exact;
  if (exact) {
    g_unbd_orig.exact.fetch_add(1);
  } else {
    first.lp_iterations += cone.iterations;
  }
  log.log(1, "The presolved search ended %s; the model's own recession cone (MILP_UNBD_ORIG; %d rows, %d cols): %s (%s, %d LPs, "
             "%lld iterations, %.2fs)\n",
          to_string(first.status), cone.rows, cone.cols, to_string(cone.verdict), exact ? "exact" : "not exact", cone.rounds,
          cone.iterations, timer.elapsed() - t0);
  if (cone.verdict == RecessionResult::Verdict::Ray) {
    g_unbd_orig.rays.fetch_add(1);
    first.ray_exact = exact || confirmed;
    return first;
  }
  if (own.unsettled && !first.band_ray) {  // MILP_UNBD_CONFIRM: the LP's ray, which counts without the switch
    g_unbd_orig.rays.fetch_add(1);
    first.ray_unsettled = true;
    return first;
  }
  first.status = Status::NumericalError;
  first.bound = first.root_bound = -kInf;
  MipResult re = resolve_unproven(p, params, log, timer, std::move(o), std::move(first),
                                  "No ray of the presolved search is one of the model (MILP_UNBD_ORIG)");
  if (re.status == Status::Unbounded || re.status == Status::InfeasibleOrUnbounded) {
    g_unbd_orig.again.fetch_add(1);
    if (exact) {  // no ray is proven, and the search's own proof of one counts a last part in 1e22 as nothing
      log.log(1, "The search without presolve ended %s too; the model has no ray: NUMERIC\n", to_string(re.status));
      re.status = Status::NumericalError;
      re.bound = re.root_bound = -kInf;
    }
  }
  if (re.status == Status::NumericalError) g_unbd_orig.numeric.fetch_add(1);
  return re;
}

// MILP_LP_BAND_RAY (T-0957; on by default since T-0993, 0: off; read per solve):
// a solve that would end NUMERIC with a point of the model is
// asked whether the model has an improving ray, however little it gains. Every ray test of the LP asks for a gain beyond
// the dual tolerance per unit of the ray's largest entry, so a model whose rays all gain less is OPTIMAL there within that
// tolerance; where the LP's bound is taken away as unproven (MILP_LP_REFUSED_BOUND=3 with MILP_FIXED_LP_SAFE=2) the solve
// ends NUMERIC, though point and ray prove UNBOUNDED. First a single column by the signs of its entries, its cost and the
// open sides, at any size of the model; then the recession cone (model_cone, any gain). Either way the ray is one in exact
// arithmetic. An integer column may move too: the data is rational, so a ray has a multiple of whole steps. mr is the
// answer in the model's own columns and p the model as it was given. Linear problems only, and no relaxation of the
// caller's model: its ray says nothing of the model.
bool band_ray_enabled() {
  const char* v = std::getenv("MILP_LP_BAND_RAY");
  return !v || std::atoi(v) > 0;
}

void judge_band_ray(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer, MipResult& mr) {
  if (mr.status != Status::NumericalError || !mr.has_solution) return;
  if (p.nonlinear() || p.quadratic() || !p.implications.empty()) return;
  if (static_cast<Index>(mr.x.size()) != p.num_cols() || !(p.max_violation(mr.x) <= 1e-6)) return;
  g_band_ray.checked.fetch_add(1);
  const double t0 = timer.elapsed();
  char found[96] = "";
  const char* missed = "";
  if (const Index j = single_column_ray(p); j >= 0) {
    g_band_ray.columns.fetch_add(1);
    std::snprintf(found, sizeof found, "column %d alone", static_cast<int>(j));
  } else if (!interrupted() && timer.elapsed() < params.time_limit) {
    const ModelCone own = model_cone(p, params, timer, true);
    (own.exact ? g_band_ray.exact : g_band_ray.lps).fetch_add(1);
    g_band_ray.work.fetch_add(own.cone.work);
    if (!own.exact) mr.lp_iterations += own.cone.iterations;
    if (own.unconfirmed) g_band_ray.unconfirmed.fetch_add(1), missed = ", one of its LP not confirmed in exact arithmetic";
    if (own.cone.verdict == RecessionResult::Verdict::Ray) {
      g_band_ray.rays.fetch_add(1);
      std::snprintf(found, sizeof found, "of the recession cone (%s, %lld iterations)",
                    own.exact ? "exact" : "its LP, confirmed exactly", own.cone.iterations);
    }
  }
  if (!*found) {
    log.log(1, "The solve ends NUMERIC with a point; no ray of the model found%s (MILP_LP_BAND_RAY; %.2fs)\n", missed,
            timer.elapsed() - t0);
    return;
  }
  log.log(1, "The solve would end NUMERIC with a point, and the model has an improving ray, %s: UNBOUNDED (MILP_LP_BAND_RAY; "
             "%.2fs)\n", found, timer.elapsed() - t0);
  mr.status = Status::Unbounded;
  mr.ray_exact = true;
  mr.bound = mr.root_bound = -kInf;
}

// MILP_UNBD_CONFIRM: mr is the answer in p's columns, which no later step judges. Asked are a single column, the solve's
// own ray and the recession cone (judge_band_ray's questions but for the second). A refused answer keeps its point, and
// nothing is proven of the bound. It is refused where the exact cone has no ray, or where a ray was refused and there is no
// other that could not be judged.
void confirm_unbounded(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer, MipResult& mr) {
  if (mr.ray_exact || (mr.status != Status::Unbounded && mr.status != Status::InfeasibleOrUnbounded)) return;
  if (p.nonlinear() || p.quadratic() || !p.implications.empty()) return;
  g_unbd_confirm.asked.fetch_add(1);
  if (single_column_ray(p) >= 0) {
    g_unbd_confirm.columns.fetch_add(1);
    return;
  }
  const double t0 = timer.elapsed();
  // Keeps the answer: nothing exact speaks against it, and what would confirm it cannot be carried out.
  const auto keep = [&](const char* why) {
    g_unbd_confirm.kept.fetch_add(1);
    log.log(1, "The solve ends %s; its ray is not confirmed in exact arithmetic: %s. The answer stays (MILP_UNBD_CONFIRM; %.2fs)\n",
            to_string(mr.status), why, timer.elapsed() - t0);
  };
  const auto out_of_time = [&] { return interrupted() || timer.elapsed() >= params.time_limit; };
  if (mr.ray_unsettled) return keep("too large");  // judge_unbounded has asked
  if (out_of_time()) return keep("no time");
  const DeadlineScope deadline(params.time_limit - t0);
  bool refuted = false, unsettled = false;  // a ray that is none in exact arithmetic; one of which that cannot be told
  // The solve's own ray first: over the columns it moves alone, so in a model of any size, and where the LP over a large
  // cone sees none (a gain of 1e-9). Not one of p's columns, it is not confirmed, which costs a look and proves nothing.
  if (mr.unbounded_ray.size() == static_cast<size_t>(p.num_cols())) {
    const RecessionResult e = recession_ray_settle(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub, mr.unbounded_ray);
    g_unbd_confirm.work.fetch_add(e.work);
    if (e.verdict == RecessionResult::Verdict::Ray) {
      g_unbd_confirm.claimed.fetch_add(1);
      return;
    }
    (e.verdict == RecessionResult::Verdict::None ? refuted : unsettled) = true;
    if (out_of_time() && unsettled) return keep("no time");
  }
  const ModelCone own = model_cone(p, params, timer, true, nullptr, true);
  (own.exact ? g_unbd_confirm.exact : g_unbd_confirm.lps).fetch_add(1);
  g_unbd_confirm.work.fetch_add(own.cone.work);
  if (!own.exact) mr.lp_iterations += own.cone.iterations;
  if (own.cone.verdict == RecessionResult::Verdict::Ray) {
    g_unbd_confirm.rays.fetch_add(1);
    return;
  }
  if (own.exact) {
    g_unbd_confirm.refuted.fetch_add(1);
  } else {
    refuted = refuted || (own.unconfirmed && !own.unsettled);
    if (unsettled || own.unsettled) return keep(out_of_time() ? "no time" : "too large");
    if (!refuted) return keep(out_of_time() ? "no time" : "there is none at hand, and the cone is too large to be judged");
  }
  const char* why = own.exact         ? "the recession cone has none"
                    : own.unconfirmed ? "the ray of the cone's LP is none"
                                      : "the solve's ray is none, and the cone's LP has no other";
  log.log(1, "The solve would end %s, and no ray of the model is proven in exact arithmetic (%s): NUMERIC (MILP_UNBD_CONFIRM; "
             "%.2fs)\n", to_string(mr.status), why, timer.elapsed() - t0);
  mr.status = Status::NumericalError;
  mr.bound = mr.root_bound = -kInf;
}

// Whether symmetry_rows looks at p at all, or at what a presolve leaves of it.
bool symmetry_rows_allowed(const MipProblem& p, const SolverParams& params, const SearchOptions& opts) {
  const char* v = std::getenv("MILP_SST");
  return (v ? std::atoi(v) : 1) > 0 && params.symmetry && !opts.sst_done && opts.sub_mip_heuristics &&
         p.implications.empty() && !p.nonlinear() && std::getenv("MILP_NO_SYMMETRY") == nullptr;
}

// MILP_PRESOLVE_DEADLINE (PresolveOptions::deadline): the solve's limits, for the thread that presolves and for the object's
// lifetime: around a presolve and those that it runs itself and, at level 2, around each of the steps on the presolved
// problem before its search (the integer fold, the symmetry-breaking rows). Absolute, so that a second step gets what the
// first has left. In deterministic mode by the work count only, so that where a step stops is a function of the computation:
// at the solve's work limit, and at the time limit's worth of work, 1e9 units a second, from `work0`, the count at the
// presolve's start (not from the solve's: before a restart the count has the work of all the threads). `now`: the solve's
// time.
class PresolveLimits {
 public:
  PresolveLimits(const SolverParams& params, const SearchOptions& opts, double now, long long work0)
      : clock_(params.deterministic ? kInf : params.time_limit - now),
        limit_(params.deterministic ? opts.work_stop : -1),
        seconds_(params.deterministic && is_finite(params.time_limit)
                     ? work0 + static_cast<long long>(std::clamp(1e9 * params.time_limit, 0.0, 4e18))
                     : -1) {}

 private:
  const DeadlineScope clock_;
  const work::StopScope limit_, seconds_;
};

// Symmetry-breaking rows (search/sst.hpp) for the presolved problem q: detection, then SST rows
// and fixings for the generators not handled by packing orbitopes in the search. Returns false
// (and leaves *out alone) if nothing was added. Off with --symmetry off, MILP_NO_SYMMETRY=1 or
// MILP_SST=0. MILP_SST=1 (default): leaders with conflicts in their orbit only; 2: any orbit.
// MILP_SST_ROWS=0 keeps only the fixings; MILP_SST_MIN_FIX (default 0.1): minimum share of the
// columns fixed for the reductions to be used.
//
// MILP_PRESOLVE_DEADLINE=2 (T-1358): within the solve's limits (PresolveLimits; work0: the count at the presolve's start).
// The detection has at least a second otherwise, also with the limit passed, and what follows it looks at no clock. Each of
// the three parts gets the time that is left; once that is used up nothing is added, whatever was found: a search
// that has no time gains nothing from it, and its problem is q as it was.
bool symmetry_rows(const MipProblem& q, const SolverParams& params, const Timer& timer, const Logger& log,
                   const SearchOptions& opts, long long work0, MipProblem* out) {
  const int mode = [] {
    const char* v = std::getenv("MILP_SST");
    return v ? std::atoi(v) : 1;
  }();
  if (!symmetry_rows_allowed(q, params, opts)) return false;
  if (std::find(q.is_int.begin(), q.is_int.end(), 1) == q.is_int.end()) return false;
  const double t0 = timer.elapsed();
  SymmetryOptions so;
  // Deterministic mode: the work limit only (a binding time cap would be timing dependent).
  const double rem = std::max(0.0, params.time_limit - t0);
  so.time_limit = params.deterministic ? rem : std::max(1.0, 0.03 * rem);
  std::optional<PresolveLimits> limits;
  if (PresolveOptions::from_env().deadline >= 2) limits.emplace(params, opts, t0, work0);
  const auto past = [&limits] { return limits && (interrupted_or_expired() || work::stop_reached()); };
  // The smaller of a part's own work limit and what is left (only deterministic mode has a work stop); the work it did.
  const auto work_left = [](long long own) {
    const long long left = work::stop_left();
    return left >= 0 ? std::min(own, left) : own;
  };
  const auto count = [&limits](long long done) {
    if (limits) work::add(done);
  };
  const long long size = static_cast<long long>(q.num_cols()) + q.num_rows() + q.A.nnz();
  if (past()) return false;
  if (limits) {
    so.time_limit = std::min(so.time_limit, deadline_left());
    so.work_limit = work_left(symmetry_work_limit(size + q.A.nnz()));
  }
  const Symmetry sym = detect_symmetry(q, so);
  count(sym.work);
  if (sym.empty() || past()) return false;
  std::vector<char> used;
  if (std::getenv("MILP_NO_ORBITOPE") == nullptr) {
    long long hashed = 0;
    detect_packing_orbitopes(q, sym, &used, orbitope_full(), &hashed, limits ? deadline_left() : kInf);
    count(hashed);
    if (past()) return false;
  }
  SstOptions sst;
  sst.mode = mode;
  sst.seed = params.seed;
  const auto reductions = [&](SstOptions s) {
    if (limits) {
      s.time_limit = deadline_left();
      s.work_limit = work_left(sst_work_limit(size));
    }
    SstResult found = sst_reductions(q, sym, used, s);
    count(found.work);
    return found;
  };
  const bool rows = [] {
    const char* v = std::getenv("MILP_SST_ROWS");
    return v ? std::atoi(v) != 0 : true;
  }();
  sst.rows = rows;
  SstResult r = reductions(sst);
  if (past()) return false;
  // Only when the fixings shrink the problem substantially: a few fixings (and their rows) mostly
  // take symmetry away from orbital branching and change the root heuristics' luck (measured on
  // miplib_wide_core: neos-950242 / neos-960392 slower, decomp2 / krka / ns1208400 neutral).
  const double min_fix = [] {
    const char* v = std::getenv("MILP_SST_MIN_FIX");
    return v ? std::atof(v) : 0.1;
  }();
  bool use = !r.empty() && static_cast<double>(r.fixed_zero.size()) >= min_fix * q.num_cols();
  if (!use && !r.empty()) log.log(2, "Symmetry: %d leaders would fix %zu columns; not used\n", r.leaders, r.fixed_zero.size());
  // Otherwise SST rows on continuous / general integer orbits (SCIP's default leader types; binaries
  // stay with orbital branching and orbitopes in the search). fhnw-binpack4-4 (infeasible 2D packing,
  // identical items): rows x_l >= x_f on the positions of interchangeable items; orbital branching on
  // the binaries alone fixed 209 variables in 96k nodes and the tree did not close in 120 s; SCIP's
  // own ablations there: SST cuts only 13 s, without symmetry handling or with integer leaders only no
  // proof in 60-120 s (280-410k nodes). Not on every problem with an objective: on 10 core models
  // they take symmetry away from orbital branching as the integer SST rows did (neos-3381206-awhea
  // 97 leaders / 5029 rows, 1.9 s -> TL; neos-2978193-inde 17 -> 50 s; neos-4738912-atrato 45 -> 93 s;
  // n5-3, neos-1171448, neos5, seymour1, neos-827175 within +-15%; 1 seed, 120 s, 4 threads).
  // MILP_SST_CONT=1: all problems, 0: off, -1: zero-objective problems only. 2 (T-1385; the default since T-1422): with an
  // objective too, but only on the positions of interchangeable items that binary columns keep apart, along the longest
  // axis first (Sst::positions_orbit): there the order binaries' symmetry is that of the positions, and the rows end what
  // orbital branching leaves open (pigeon-13, pigeon-20). Of 448 public models it gives five with an objective such rows.
  const int cont_mode = sst_cont_mode();
  bool zero_obj = true;
  for (Index j = 0; j < q.num_cols() && zero_obj; ++j) zero_obj = q.cost[j] == 0.0;
  const bool cont = cont_mode > 0 || (cont_mode < 0 && zero_obj);
  bool positions = false;
  if (!use && cont) {
    SstOptions s3 = sst;
    s3.mode = 3;
    s3.rows = true;
    s3.positions = positions = cont_mode == 2 && !zero_obj;
    r = reductions(s3);
    use = !r.rows.empty();
  }
  if (!use || past()) return false;
  *out = apply_sst(q, r);
  if (positions) {
    log.log(1, "Positions of interchangeable items: the first %d along a range of %g; %d leaders, %zu rows "
            "(MILP_SST_CONT=2)\n", r.first_size, r.first_range, r.leaders, r.rows.size());
  }
  log.log(1, "Symmetry: %d generators, group order ~1e%.1f; %d leaders: %zu symmetry-breaking rows, %zu columns fixed "
          "(%.2fs%s)\n", sym.num_generators(), sym.log10_order(), r.leaders, r.rows.size(), r.fixed_zero.size(),
          timer.elapsed() - t0, r.budget ? ", budget" : "");
  return true;
}

// Restart rules (read per solve, so that tests can change them).
//  - Root restarts: the first one when at least MILP_RESTART_FRAC (10%) of the integer columns, and at
//    least MILP_RESTART_MIN (10) of them, are newly fixed globally at the root (reduced-cost fixing,
//    root strong branching, conflicts); further ones at MILP_RESTART_FRAC2 (10%), at most
//    MILP_MAX_RESTARTS (4) in all. From the second on, only if the presolve after the previous restart
//    removed at least MILP_RESTART_MINRED (5%) of the integer columns (SCIP's restartminred) and the
//    restarted roots so far plus the last one's cost again stay within MILP_RESTART_WORK (1) x the first
//    root's: LP work in deterministic mode, else seconds (the budget then at least 5% of the time limit).
//    Restarted roots from the second restart on are cheaper: at most MILP_RESTART_ROUNDS (5) cut rounds
//    (the earlier roots' cut rows are carried as rows), and root dives / RENS / root LNS only when the
//    search before the restart improved the incumbent. (The first restart at 5%, as in the 2026-11-03
//    design, cost time on quick roots: binkar10_1, neos-911970 and neos17, 8-9% fixed, restarted only
//    at 5% and were 0.4-1.4 s slower in both seeds of the core A/B.)
//  - In-tree restarts: at most MILP_MAX_TREE_RESTARTS (1) (rule in branch_and_bound.cpp), and one estimation-driven
//    one apart from them (opt-in MILP_EST_RESTART=1); 0: none of either.
//  - Opt-in MILP_RESTART_PC=1 / 2: restarted searches start from the pseudocosts of the search before
//    (1: as history, counts capped; 2: as estimates only; see kRestartPcDefault). Off by default: on
//    restarting core instances (deterministic, 2 threads) both modes needed ~15% more LP iterations.
// The rule before repeated restarts: MILP_MAX_RESTARTS=1 MILP_RESTART_MIN=20.
struct RestartRule {
  int max_restarts = 4, max_tree_restarts = 1;
  double frac = 0.10, frac2 = 0.10, min_removed = 0.05, work = 1.0;
  Index min_cols = 10;
  int cheap_rounds = 5;
  bool pc = true;
  static RestartRule from_env() {
    auto env = [](const char* name, double def) {
      const char* v = std::getenv(name);
      return v && *v ? std::atof(v) : def;
    };
    RestartRule r;
    r.max_restarts = static_cast<int>(env("MILP_MAX_RESTARTS", r.max_restarts));
    r.max_tree_restarts = static_cast<int>(env("MILP_MAX_TREE_RESTARTS", r.max_tree_restarts));
    r.frac = env("MILP_RESTART_FRAC", r.frac);
    r.frac2 = env("MILP_RESTART_FRAC2", r.frac2);
    r.min_cols = static_cast<Index>(env("MILP_RESTART_MIN", static_cast<double>(r.min_cols)));
    r.min_removed = env("MILP_RESTART_MINRED", r.min_removed);
    r.work = env("MILP_RESTART_WORK", r.work);
    r.cheap_rounds = static_cast<int>(env("MILP_RESTART_ROUNDS", r.cheap_rounds));
    r.pc = env("MILP_RESTART_PC", kRestartPcDefault) != 0.0;
    return r;
  }
};

Index count_ints(const MipProblem& q) {
  Index n = 0;
  for (char c : q.is_int) n += c != 0;
  return n;
}

// Solves the problem with presolve; returns false if the caller should solve
// the original problem instead (presolve gave up or postsolve failed).
// A problem's matrix on loan from the model it was built from (MipProblem::from_model copies it: square47, 27M
// nonzeros, 330 MB). While the presolved problem is searched nothing reads the outer problem's matrix (the
// presolver keeps its own data; incumbents are reported through the model) but MILP_INT_SLACK_ORIG's check of a
// refused point, so it is dropped after presolve and copied back when that check is first called (T-0874), before
// the postsolved point is checked, and whenever solve_presolved returns.
struct MatrixLoan {
  MipProblem* p = nullptr;
  const SparseMatrix* source = nullptr;  // equal to p->A
  bool out = false;
  void drop() {
    if (!p || out || source->nnz() < min_nnz()) return;
    p->A = SparseMatrix();  // move assignment: the old arrays are freed
    out = true;
  }
  void give_back() {
    if (!out) return;
    p->A = *source;
    out = false;
  }
  ~MatrixLoan() { give_back(); }
  static constexpr Index kMinNnz = 1000000;
  // The smallest matrix lent: kMinNnz nonzeros. MILP_DEBUG_LOAN_NNZ=k, a test knob (T-0874; read per call): from k
  // nonzeros on, so that a small model is searched with its matrix lent (tests/cli/test_regressions.py,
  // test_loan_refused_check), or a large one without the loan. It changes what the process holds in memory only.
  static Index min_nnz() {
    const char* v = std::getenv("MILP_DEBUG_LOAN_NNZ");
    return v ? static_cast<Index>(std::clamp<long long>(std::atoll(v), 0, std::numeric_limits<Index>::max()))
             : kMinNnz;
  }
};

// MILP_FOLD_INT (presolve/int_fold.hpp): the fold of q, a presolved problem, and its line in the log (recogniser_level).
std::optional<IntFold> fold_integers(const MipProblem& q, const Logger& log, const Timer& timer) {
  const double t0 = timer.elapsed();
  IntFoldStats st;
  IntFoldOptions options;
  if (fold_int_mode() >= 2) options.max_remain = 1.0;
  if (PresolveOptions::from_env().deadline >= 2) options.stop = StepStop::here();  // the caller's PresolveLimits
  std::optional<IntFold> fold = IntFold::make(q, options, &st);
  if (fold) {
    log.log(1, "Integer fold: %d classes of integer columns, %d tested, %d passed (%d columns), %d of them by "
            "rows; %d rows, %d cols, %d nnz -> %d rows, %d cols, %d nnz (work %lld, %.2fs) (MILP_FOLD_INT)\n", st.classes,
            st.tested, st.passed, st.passed_cols, st.by_rows, st.rows, st.cols, st.nnz, st.fold_rows, st.fold_cols,
            st.fold_nnz, st.work, timer.elapsed() - t0);
  } else if (st.would_remain > 0) {
    log.log(recogniser_level("MILP_FOLD_INT", false),
            "Integer fold: not folded: %.2f of the columns remain (%d of %d; at most %.2f); %d classes of integer columns, "
            "%d tested, %d passed (%d columns) (work %lld, %.2fs) (MILP_FOLD_INT)\n",
            static_cast<double>(st.would_remain) / st.cols, st.would_remain, st.cols, options.max_remain, st.classes, st.tested,
            st.passed, st.passed_cols, st.work, timer.elapsed() - t0);
  } else {
    log.log(recogniser_level("MILP_FOLD_INT", false),
            "Integer fold: none, %s; %d classes of integer columns, %d tested, %d passed (%d columns) (work %lld, "
            "%.2fs) (MILP_FOLD_INT)\n", st.why, st.classes, st.tested, st.passed, st.passed_cols, st.work,
            timer.elapsed() - t0);
  }
  return fold;
}

bool solve_int_folded(const MipProblem& q, const SolverParams& params, const Logger& log, const Timer& timer,
                      const SearchOptions& o, long long work0, MipResult* out, heap::scratch_vector<double>* late);

bool solve_by_blocks(const MipProblem& q, const SolverParams& params, const Logger& log, const Timer& timer,
                     const SearchOptions& o, MipResult* out);

bool solve_presolved(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                     MipResult* out, const SearchOptions& opts = {}, MatrixLoan loan = {}, bool own_rows = false);

// q inside the bounds restart_lb, restart_ub of a search's result and with its cuts as rows, as the root restart in
// solve_presolved builds its problem.
MipProblem with_root_rows(const MipProblem& q, const MipResult& at) {
  MipProblem ql = q;
  ql.col_lb = at.restart_lb, ql.col_ub = at.restart_ub;
  const Index m0 = q.num_rows(), extra = static_cast<Index>(at.cut_lb.size());
  if (extra == 0) return ql;
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < q.num_cols(); ++j) {
    for (Index k = q.A.begin(j); k < q.A.end(j); ++k) {
      J.push_back(j), I.push_back(q.A.index[k]), V.push_back(q.A.value[k]);
    }
  }
  for (Index r = 0; r < extra; ++r) {
    for (Index k = at.cut_start[r]; k < at.cut_start[r + 1]; ++k) {
      J.push_back(at.cut_index[k]), I.push_back(m0 + r), V.push_back(at.cut_value[k]);
    }
  }
  ql.A = SparseMatrix::from_triplets(q.num_cols(), m0 + extra, J, I, V);
  ql.row_lb.insert(ql.row_lb.end(), at.cut_lb.begin(), at.cut_lb.end());
  ql.row_ub.insert(ql.row_ub.end(), at.cut_ub.begin(), at.cut_ub.end());
  return ql;
}

// MILP_LEVEL_CLIMB: may the main search of a presolved problem ask objective levels (SearchOptions::level_solve)? Not in a
// level's own solve and not in a race, whose searches would each ask the same ones. A level's solve is a restart, so
// MILP_NO_RESTART stops it too. 0: off; 1: as long as the budgets allow; 2, the default since T-1422: until more climbs were
// in vain than not (Search::level_check). Read per call, for the tests.
bool level_climb_on(const SolverParams& params, const SearchOptions& opts) {
  const char* v = std::getenv("MILP_LEVEL_CLIMB");
  return (!(v && *v) || std::atoi(v) > 0) && !opts.level && race_size(params) == 1 && std::getenv("MILP_NO_RESTART") == nullptr;
}

// MILP_LEVEL_CLIMB: SearchOptions::level_solve for the search of q with the options o, all in q's columns: presolve and a
// search of the root's problem below the cutoff, restarts and all, which ends at its first point. The options are those of a
// search after a root restart, without what speaks of the main search (its start, hooks for its points, raised bound).
// q, params, log and timer must outlive the search.
std::function<MipResult(const MipResult&, const LevelRequest&)> level_solver(const MipProblem& q, const SolverParams& params,
                                                                             const Logger& log, const Timer& timer,
                                                                             const RestartRule& rule, SearchOptions o) {
  o.level_solve = {};
  o.level = true;
  o.level_floor = -kInf;
  o.solution_limit = 1;
  o.sst_done = o.int_fold_done = true;
  o.allow_sum_cols = o.allow_centre_fix = false, o.defined_sums = {};
  o.start.clear(), o.start_objective = kInf;
  o.candidate.clear(), o.group_lns.clear();
  o.pc_init = {};
  o.debug_point.clear();  // a level below the optimum cuts it off by design; Search::level_raise compares the two
  o.on_incumbent = {}, o.on_trace = {}, o.soft_grid = {};  // the main search reports the point, if it takes it
  o.take_offered = {};  // the main search asks for it itself
  o.feasibility_jump = false;
  ++o.restarts_done;
  o.allow_restart = o.restarts_done < rule.max_restarts;
  o.allow_est_restart = false;
  o.root_cut_rounds = -1;
  o.root_heuristics = o.root_lns = true;
  return [&q, &params, &log, &timer, rule, o = std::move(o)](const MipResult& at, const LevelRequest& ask) {
    SearchOptions ol = o;
    SolverParams pl = params;
    pl.threads = ask.threads;
    ol.cutoff = ask.cutoff;
    ol.presolve_cutoff = std::min(ol.presolve_cutoff, ask.cutoff);
    // The budget of its restarts' roots, from the main search's root (RestartRule).
    ol.restart_work_left = rule.work * at.root_lp_work;
    ol.restart_time_left =
        rule.work * (is_finite(params.time_limit) ? std::max(at.root_time, 0.05 * params.time_limit) : at.root_time);
    ol.restart_t0 = timer.elapsed();
    // What it may cost lies within the search's own limits (Search::level_climb).
    if (params.deterministic) {
      ol.work_stop = work::now() + ask.work;
    } else {
      pl.time_limit = std::min(pl.time_limit, timer.elapsed() + ask.seconds);
    }
    if (ask.nodes >= 0) pl.node_limit = ask.nodes;
    ol.level_progress = ask.progress;
    const Logger inner = log.inner();
    const MipProblem ql = with_root_rows(q, at);
    MipResult ml;
    if (!solve_presolved(ql, pl, inner, timer, &ml, ol)) {
      // Presolve gave up, or postsolve discarded the answer: neither a point of q nor a proof.
      ml.has_solution = false;
      ml.status = Status::Unknown;
    }
    return ml;
  };
}

// own_rows: p's rows and integer bounds are the user's model's, to the bit (rows_unchanged). MILP_PARITY_FIX needs them so;
// the calls for a restart, for the symmetry-breaking rows and for the integer fold leave it false.
bool solve_presolved(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                     MipResult* out, const SearchOptions& opts, MatrixLoan loan, bool own_rows) {
  const long long work0 = work::now();  // MipResult::presolved_work, presolved_time
  const double time0 = timer.elapsed();
  const RestartRule rule = RestartRule::from_env();
  Presolver pre;
  PresolveOptions popt = PresolveOptions::from_env();
  popt.threads = params.threads > 0 ? params.threads : static_cast<int>(std::thread::hardware_concurrency());
  popt.mem_limit_mb = params.mem_limit_mb;
  // They read the decimals of the user's numbers, parity_infeas and near_rows the numbers themselves.
  if (!opts.as_given) popt.copy_diff_last = popt.exact_side_keep = popt.near_rows = false, popt.parity_infeas = 0;
  popt.parity_fix = popt.parity_fix && own_rows;
  // The nested calls (a restart, the symmetry rows) presolve a problem whose items this one has merged.
  popt.merge_items = popt.merge_items && opts.restarts_done + opts.tree_restarts_done == 0 && !opts.sst_done;
  // ... and whose binary bounds it has scanned (T-1046).
  popt.vi_binary_early = popt.vi_binary_early && opts.restarts_done + opts.tree_restarts_done == 0 && !opts.sst_done;
  // They, and the integer fold's, have this one's product rows too.
  if (opts.restarts_done + opts.tree_restarts_done > 0 || opts.sst_done || opts.int_fold_done) popt.product_partition = 0;
  // The same holds for a block of a presolved problem (MILP_BLOCK_SPLIT).
  if (opts.block_split_done) popt.merge_items = popt.vi_binary_early = false, popt.product_partition = 0;
  if (!params.symmetry) popt.lift_sym = 0;  // --symmetry off: nothing uses the group that it keeps
  if (popt.lift_sym != 0) {
    popt.lift_sym_time = std::max(0.0, params.time_limit - time0);
    // A share that binds is timing dependent, as for symmetry_rows.
    popt.lift_sym_share = params.deterministic ? 1.0 : 0.03;
    popt.lift_sym_positions = sst_cont_mode() == 2 && symmetry_rows_allowed(p, params, opts);
  }
  popt.keep_cols = opts.sum_cols;  // a restart's: the sums that MILP_SUM_COLS=2 put in the model stay there
  popt.obj_upper = opts.presolve_cutoff;
  popt.obj_lower = std::min(opts.presolve_bound, opts.presolve_cutoff);
  const PresolveStatus ps = [&] {
    if (!popt.deadline) return pre.run(p, popt, log);
    const PresolveLimits limits(params, opts, time0, work0);
    return pre.run(p, popt, log);
  }();
  const PresolveStats& st = pre.stats();
  // (Behind MILP_CENTRE_FIX's restart only this line comes again: the search before it had no root node.)
  log.summary_if(!opts.restarted() && !opts.centre_done,
                 "Presolve: %d rows, %d cols, %d nnz -> %d rows, %d cols, %d nnz (%.2fs)\n",
                 st.rows_before, st.cols_before, st.nnz_before, st.rows_after, st.cols_after, st.nnz_after, st.time);
  // This presolve, for MipResult::presolve: the outermost call sets it last (restarts and the
  // symmetry-breaking rows presolve again in nested calls), so it is the first presolve's.
  PresolveSummary summary;
  summary.ran = true;
  summary.rows_before = st.rows_before, summary.cols_before = st.cols_before, summary.nnz_before = st.nnz_before;
  summary.rows = st.rows_after, summary.cols = st.cols_after, summary.nnz = st.nnz_after;
  summary.time = st.time;
  summary.singleton_out = st.singleton_out, summary.forcing_short = st.forcing_short;
  summary.subst_roundoff = st.subst_roundoff + st.subst_roundoff_value + st.subst_roundoff_side;
  if (ps == PresolveStatus::Infeasible) {
    // After a restart: nothing better than the incumbent is left.
    log.summary_if(!opts.restarted(), "Presolve: problem is infeasible\n");
    out->status = Status::Infeasible;
    out->bound = kInf;
    out->presolve = summary;
    return true;
  }
  // Unbounded-or-infeasible: let the full search classify it precisely.
  if (ps == PresolveStatus::Unbounded) {
    log.summary("Presolve: problem is unbounded or infeasible\n");
    summary.unbounded_or_infeasible = true;
    out->presolve = summary;
    return false;
  }
  const MipProblem& q = pre.reduced();
  // SearchOptions::first_rows, first_cols, first_nnz: q's, unless a presolve before this one set them.
  const Index first_rows = opts.first_cols > 0 ? opts.first_rows : q.num_rows();
  const Index first_cols = opts.first_cols > 0 ? opts.first_cols : q.num_cols();
  const long long first_nnz = opts.first_cols > 0 ? opts.first_nnz : q.A.nnz();
  loan.drop();  // p.A is not read again before give_back() (q_check below takes it back first)
  if (opts.sub_mip_heuristics && opts.restarts_done == 0 && opts.tree_restarts_done == 0 && !opts.sst_done &&
      local_search_bench(q)) {
    out->status = Status::Unknown;  // MILP_LS_BENCH: heuristic evaluation only
    return true;
  }
  if (const char* fb = std::getenv("MILP_FPR_BENCH")) {
    // Standalone heuristic comparison on the presolved problem (FPR vs FJ vs local MIP, same work
    // budget); no search.
    heuristic_bench(q, std::atoll(fb) > 0 ? std::atoll(fb) : 1000000000LL, params.seed, log);
    out->status = Status::Unknown;
    return true;
  }
  MipResult mr;
  std::function<void(const std::vector<double>&, double)> q_hook;  // opts.on_incumbent in q's columns
  std::function<bool(double&, std::vector<double>&)> q_offered;    // opts.take_offered likewise
  // MILP_INT_SLACK_ORIG (T-0161, the default since T-0253): SearchOptions::refused_check in q's columns; empty with
  // MILP_INT_SLACK_ORIG=0.
  std::function<double(const std::vector<double>&)> q_check;
  KeptPoint kept;  // MILP_HOLDS_EXACT=2: the best point q_check refused by its exact miss alone
  if (int_slack_orig()) q_check = refused_check(p, pre, timer, params.time_limit, opts.refused_check, &kept);
  // The check re-solves its points on p (polish_point: an LP on p's matrix, then p.max_violation), on whichever thread
  // of the search offers them, restarts included (their checks hand on to this one). With p's matrix lent (loan.drop
  // above: a million nonzeros or more) it first takes the matrix back, once, under a lock, and p keeps it from then
  // on; a search that never calls the check keeps the loan's saving. Before (T-0874) it read the empty matrix:
  // polish_point's LP had no columns and its point was copied from address 0 (SIGSEGV; neos-848589, 4 threads, on
  // the server: a root heuristic's point refused once its repair deadline had passed), or, with no continuous
  // column, max_violation read past the matrix's arrays.
  // MILP_INC_ORIG (T-1021): SearchOptions::incumbent_check in q's columns, and the best point of p it saw. It reads
  // p's matrix at the first incumbent: a loan ends there.
  SearchOptions::IncumbentCheck q_inc;
  KeptPoint held;
  if (inc_orig()) q_inc = incumbent_check(p, pre, params, timer, opts.incumbent_check, &held);
  if ((q_check || q_inc) && loan.out) {
    auto mu = std::make_shared<std::mutex>();
    auto take_back = [&loan, &log, &timer, mu](const char* what) {
      std::lock_guard<std::mutex> lk(*mu);
      if (loan.out) {
        loan.give_back();
        log.log(1, "Model matrix taken back from its loan for the check of %s: %lld nonzeros, %.2fs\n", what,
                static_cast<long long>(loan.source->nnz()), timer.elapsed());
      }
    };
    if (q_check) {
      q_check = [check = std::move(q_check), take_back](const std::vector<double>& x) {
        take_back("a refused point (MILP_INT_SLACK_ORIG)");
        return check(x);
      };
    }
    if (q_inc) {
      q_inc = [check = std::move(q_inc), take_back](const std::vector<double>& x, double objective,
                                                    std::vector<double>* better) {
        take_back("an incumbent (MILP_INC_ORIG)");
        return check(x, objective, better);
      };
    }
  }
  // MILP_SOFT_GRID (T-0734): opts.soft_grid in q's columns. q has p's optimal value (a presolve keeps one of p's optima,
  // a restart's also every point below the cutoff it was made with), so the certificate stays as it is.
  SoftGridHook q_grid = opts.soft_grid;
  if (q_grid) {
    q_grid.check = [&pre, outer = opts.soft_grid.check](const std::vector<double>& x) { return outer(pre.postsolve(x)); };
  }
  // The problem that is searched, and restarted: q, or with MILP_SUM_COLS=2 q and its sums (q_sums, from sum_root),
  // whose points lose the sums again before postsolve. q_hook, q_check, q_inc, q_grid and q_start are for its points then.
  const MipProblem* searched = &q;
  MipProblem q_sums;
  std::shared_ptr<const SumRoot> sum_root;
  MipResult blocks;                     // MILP_BLOCK_SPLIT: the solve by blocks, if it was given up (discarded)
  std::optional<SolverParams> left;     // ... and the limits that it left
  // opts.sum_cols, columns of p (a restart's problem): those that this presolve left, in q's columns.
  const auto sums_left = [&] {
    std::vector<Index> cols;
    for (Index j = 0; j < q.num_cols() && !opts.sum_cols.empty(); ++j) {
      if (std::binary_search(opts.sum_cols.begin(), opts.sum_cols.end(), pre.col_map()[j])) cols.push_back(j);
    }
    return cols;
  };
  std::vector<double> q_start;  // opts.start in q's columns
  double q_start_obj = kInf;    // its objective before the crush (SearchOptions::start_objective)
  if (q.num_cols() == 0) {
    // Everything was removed; remaining rows (if any) have no columns.
    for (Index i = 0; i < q.num_rows(); ++i) {
      if (q.row_lb[i] > params.tol.primal_feas || q.row_ub[i] < -params.tol.primal_feas) {
        if (st.singleton_int > 0) {  // MILP_SINGLETON_INT: no proof, as below (T-0809)
          out->presolve = summary;
          return false;
        }
        out->status = Status::Infeasible;
        out->bound = kInf;
        return true;
      }
    }
    mr.status = Status::Optimal;
    mr.has_solution = true;
    mr.objective = mr.bound = mr.root_bound = q.offset;
    if (opts.keep_root_basis) {
      mr.root_basis.emplace().status.assign(static_cast<size_t>(q.num_rows()), VarStatus::Basic);
    }
  } else {
    SearchOptions o = opts;
    o.keep_root_basis = false;  // the search of q itself keeps it (below), no solve of a part or a fold of q
    o.as_given = false;  // q is this presolve's
    o.first_rows = first_rows, o.first_cols = first_cols, o.first_nnz = first_nnz;
    if (opts.on_incumbent) {
      // Incumbents of q are reported in p's columns.
      o.on_incumbent = [&pre, outer = opts.on_incumbent](const std::vector<double>& x, double bound) {
        outer(pre.postsolve(x), bound);
      };
    }
    if (opts.take_offered) {
      o.take_offered = [&pre, outer = opts.take_offered](double& key, std::vector<double>& x) {
        if (!outer(key, x)) return false;
        x = pre.crush(x);
        return true;
      };
    }
    q_hook = o.on_incumbent;
    q_offered = o.take_offered;
    o.refused_check = q_check;
    o.incumbent_check = q_inc;
    o.soft_grid = q_grid;
    if (!o.start.empty() && static_cast<Index>(o.start.size()) != p.num_cols()) {
      // A start in other columns (a caller's bug; crush would read it as this problem's point) is dropped.
      log.log(1, "WARNING: start point with %zu values for %d columns ignored\n", o.start.size(), p.num_cols());
      o.start.clear();
    }
    if (!o.start.empty()) {
      // The start's own objective (its crushed point may differ). A start that already carries one keeps it:
      // after a restart whose search found nothing, the start handed on is the crushed point of the level
      // before, which that level's presolve may have moved below the incumbent's objective
      // (neos-3083819-nubu, x86, --deterministic --seed 76: the second restart's root was pruned against a
      // cutoff below the optimum and the incumbent 6313945 came back as optimal; the optimum is 6307996).
      if (!is_finite(o.start_objective)) o.start_objective = p.objective(o.start);
      o.start = pre.crush(o.start);
    }
    q_start = o.start;
    q_start_obj = o.start_objective;
    // SearchOptions::candidate in q's columns. The search judges the image (candidate_fault) and drops it if a
    // reduction moved it; its objective is never used in its place.
    if (!o.candidate.empty()) {
      o.candidate = pre.crush(o.candidate);
      if (pack_repair_hooks().projected) pack_repair_hooks().projected(o.candidate);
      if (stage_beam_hooks().projected) stage_beam_hooks().projected(o.candidate);
    }
    // SearchOptions::group_lns likewise: a plan whose choices presolve changed is dropped.
    if (!o.group_lns.empty()) {
      if (const char* fault = map_group_lns_plan(pre, o.group_lns)) {
        count_group_lns_lost();
        log.log(1, "Group LNS: the restriction is dropped, presolve changed its choices (%s)\n", fault);
      }
    }
    if (!o.pc_init.empty()) o.pc_init = o.pc_init.mapped(pre.col_map());
    if (!opts.sum_cols.empty()) {  // MILP_SUM_COLS=2: a restart of a model with sums
      SumColCounts counts;
      counts.restarts = 1, counts.before = static_cast<long long>(opts.sum_cols.size());
      for (size_t k = 0; k < pre.col_map().size(); ++k) {
        if (!std::binary_search(opts.sum_cols.begin(), opts.sum_cols.end(), pre.col_map()[k])) continue;
        ++counts.kept;
        counts.with_pc += 2 * k + 1 < o.pc_init.cnt.size() && o.pc_init.cnt[2 * k] + o.pc_init.cnt[2 * k + 1] > 0;
      }
      add_sum_col_counts(counts);
      log.log(2, "Sum columns: %lld of %lld left by the restart's presolve, %lld with pseudocosts\n", counts.kept,
              counts.before, counts.with_pc);
    }
    o.allow_restart = opts.allow_restart && opts.restarts_done < rule.max_restarts;
    o.restart_frac = opts.restarts_done == 0 ? rule.frac : rule.frac2;
    o.restart_min_cols = rule.min_cols;
    o.restart_min_removed = rule.min_removed;
    {
      // After a restart: the share of the integer columns this presolve removed (incl. the fixings).
      const Index before = count_ints(p), after = count_ints(q);
      o.last_restart_removed = before > 0 ? static_cast<double>(before - after) / static_cast<double>(before) : 1.0;
    }
    if (!o.debug_point.empty()) {
      o.debug_point = pre.crush(o.debug_point);
      if (q.max_violation(o.debug_point) > 1e-6) {
        log.log(0, "DEBUG-SOL: the debug point is cut off by presolve (violation %.3g)\n", q.max_violation(o.debug_point));
        o.debug_point.clear();
      }
    }
    MipProblem qs;
    heap::scratch_vector<double> late;  // keep_fold_answer; in the counted heap it would move deterministic mode's memory limit
    const bool by_blocks = solve_by_blocks(q, params, log, timer, o, &mr);
    if (!by_blocks && mr.discarded) {
      // Given up: q is solved whole with what is left of the limits, from the blocks' joined point.
      blocks = std::move(mr);
      mr = MipResult();
      if (params.node_limit >= 0) {
        left = params;
        left->node_limit = std::max(0LL, params.node_limit - blocks.nodes);
      }
      if (!blocks.resolve_start.empty()) {
        const double value = q.objective(blocks.resolve_start);
        if (o.start.empty() || value < o.start_objective) {
          q_start = o.start = blocks.resolve_start;
          q_start_obj = o.start_objective = value;
        }
      }
    }
    const SolverParams& params_q = left ? *left : params;
    if (by_blocks) {
      // Each block solved as a presolved problem of its own; mr is q's.
    } else if (solve_int_folded(q, params_q, log, timer, o, work0, &mr, &late)) {
      // Solved as a presolved problem of its own, symmetry-breaking rows and restarts included; mr is q's.
    } else if (mr.discarded) {
      // The fold's answer could not be split: q is searched with what is left of the limits.
      o.sst_done = o.int_fold_done = true;
      const MipResult first = std::move(mr);
      mr = solve_without_presolve(q, params_q, log, timer, o, first, true);
      keep_fold_answer(q, first, late, &mr);
    } else if (symmetry_rows(q, params_q, timer, log, opts, work0, &qs)) {
      // Solved as a presolved problem of its own (presolve uses the fixings and new rows); its
      // restarts happen inside, and its columns are q's.
      o.sst_done = true;
      if (!o.debug_point.empty() && qs.max_violation(o.debug_point) > 1e-6) {
        log.log(0, "DEBUG-SOL: the debug point is cut off by the symmetry-breaking rows (violation %.3g)\n",
                qs.max_violation(o.debug_point));
        o.debug_point.clear();
      }
      if (!solve_presolved(qs, params_q, log, timer, &mr, o)) {
        o.candidate.clear();  // not again
        o.group_lns.clear();
        mr = solve_without_presolve(qs, params_q, log, timer, o, mr, true);
      }
    } else {
      o.sst_done = true;
      o.allow_sum_cols = opts.restarts_done + opts.tree_restarts_done == 0;
      o.allow_centre_fix = o.allow_sum_cols && !opts.centre_done;
      if (level_climb_on(params_q, opts)) {
        SearchOptions ol = o;
        ol.sum_cols = sums_left();
        o.level_solve = level_solver(q, params_q, log, timer, rule, std::move(ol));
      }
      if (o.allow_sum_cols && sum_cols_mode() == 4) o.defined_sums = defined_sums_of(pre, q, log);
      o.keep_root_basis = opts.keep_root_basis;
      mr = search(q, params_q, log, timer, o);
      o.keep_root_basis = false;
      o.level_solve = {};  // q's: the search with sums below has other columns, and asks no levels
      if (mr.sum_root) {
        sum_root = mr.sum_root;
        q_sums = sum_root->problem();
        searched = &q_sums;
        mr = search_with_sums(q_sums, std::move(mr), params_q, log, timer, o);
        SearchOptions hooks;
        hooks.on_incumbent = std::move(q_hook), hooks.refused_check = std::move(q_check);
        hooks.incumbent_check = std::move(q_inc), hooks.soft_grid = std::move(q_grid);
        hooks_with_sums(sum_root, hooks);
        q_hook = std::move(hooks.on_incumbent), q_check = std::move(hooks.refused_check);
        q_inc = std::move(hooks.incumbent_check), q_grid = std::move(hooks.soft_grid);
        q_offered = nullptr;
        sum_root->extend(q_start);
      }
    }
  }
  if (mr.restart) {
    // Root restart: tightened bounds + root cuts, presolved again; the
    // incumbent found so far is the cutoff and the fallback answer.
    const double t_restart = timer.elapsed();
    const MipProblem& qr = *searched;  // q, or q and its sums (MILP_SUM_COLS=2): the columns of mr and q_start
    MipProblem q2 = qr;
    q2.col_lb = mr.restart_lb;
    q2.col_ub = mr.restart_ub;
    if (mr.has_solution) {
      // Keep the incumbent feasible (the fixings only matter for better points) so the
      // restarted search can start from it (RINS, guided dives, local branching).
      for (Index j = 0; j < qr.num_cols(); ++j) {
        q2.col_lb[j] = std::min(q2.col_lb[j], mr.x[j]);
        q2.col_ub[j] = std::max(q2.col_ub[j], mr.x[j]);
      }
    }
    const Index m0 = qr.num_rows(), extra = static_cast<Index>(mr.cut_lb.size());
    if (extra > 0) {
      std::vector<Index> J, I;
      std::vector<double> V;
      for (Index j = 0; j < qr.num_cols(); ++j) {
        for (Index k = qr.A.begin(j); k < qr.A.end(j); ++k) {
          J.push_back(j), I.push_back(qr.A.index[k]), V.push_back(qr.A.value[k]);
        }
      }
      for (Index r = 0; r < extra; ++r)
        for (Index k = mr.cut_start[r]; k < mr.cut_start[r + 1]; ++k)
          J.push_back(mr.cut_index[k]), I.push_back(m0 + r), V.push_back(mr.cut_value[k]);
      q2.A = SparseMatrix::from_triplets(qr.num_cols(), m0 + extra, J, I, V);
      q2.row_lb.insert(q2.row_lb.end(), mr.cut_lb.begin(), mr.cut_lb.end());
      q2.row_ub.insert(q2.row_ub.end(), mr.cut_ub.begin(), mr.cut_ub.end());
    }
    SearchOptions o2 = opts;
    o2.keep_root_basis = false;  // q2's rows are not q's
    o2.as_given = false;
    o2.first_rows = first_rows, o2.first_cols = first_cols, o2.first_nnz = first_nnz;
    o2.sum_cols.clear();
    if (sum_root) {
      for (Index j = q.num_cols(); j < qr.num_cols(); ++j) o2.sum_cols.push_back(j);
    } else {
      o2.sum_cols = sums_left();
    }
    o2.on_incumbent = q_hook;  // q2 has q's columns (those of qr)
    o2.take_offered = q_offered;
    o2.refused_check = q_check;
    o2.incumbent_check = q_inc;
    o2.soft_grid = q_grid;
    o2.sst_done = true;  // symmetry-breaking rows only before the first search
    o2.int_fold_done = true;  // the same
    o2.candidate.clear();  // offered to the first search only (and in p's columns here)
    o2.group_lns.clear();  // likewise
    // Root and in-tree restarts are counted separately (MILP_MAX_RESTARTS / MILP_MAX_TREE_RESTARTS).
    // The estimation-driven tree restart: once per solve, apart from the fixing-driven ones.
    // Neither is MILP_CENTRE_FIX's: it comes before the first search has had a root node (SearchOptions::centre_done).
    if (mr.centre_restart) {
      o2.centre_done = true;
      add_centre_fix_counts({0, 0, 0, 1});
      log.log(1, "Restart: the model presolved again with the columns that the root LP does not move fixed (MILP_CENTRE_FIX)\n");
    }
    o2.restarts_done = opts.restarts_done + (mr.tree_restart || mr.centre_restart ? 0 : 1);
    o2.tree_restarts_done = opts.tree_restarts_done + (mr.tree_restart ? 1 : 0);
    o2.est_restarts_done = opts.est_restarts_done + (mr.est_restart ? 1 : 0);
    o2.face_samples = mr.face_samples;
    o2.localcut_samples = mr.localcut_samples;
    o2.level_floor = std::max(opts.level_floor, mr.level_floor);  // MILP_LEVEL_CLIMB: q2 has every point that matters of q
    o2.allow_restart = o2.restarts_done < rule.max_restarts;
    o2.allow_tree_restart =
        opts.allow_tree_restart && o2.tree_restarts_done - o2.est_restarts_done < rule.max_tree_restarts;
    o2.allow_est_restart = opts.allow_est_restart && !mr.est_restart;
    o2.restart_frac = o2.restarts_done == 0 ? rule.frac : rule.frac2;
    o2.restart_min_cols = rule.min_cols;
    o2.restart_min_removed = rule.min_removed;
    {
      // Budget of the restarted roots (see RestartRule): the first root's cost, less the restarted roots.
      const bool first_root = opts.restarts_done == 0 && opts.tree_restarts_done == 0;
      if (first_root) {
        o2.restart_work_left = rule.work * mr.root_lp_work;
        o2.restart_time_left =
            rule.work * (is_finite(params.time_limit) ? std::max(mr.root_time, 0.05 * params.time_limit) : mr.root_time);
      } else {
        o2.restart_work_left = opts.restart_work_left - mr.root_lp_work;
        o2.restart_time_left = opts.restart_time_left - mr.root_time;
      }
    }
    o2.restart_t0 = t_restart;
    o2.root_cut_rounds = o2.restarts_done >= 2 ? rule.cheap_rounds : -1;
    o2.root_heuristics = o2.restarts_done < 2 || mr.improved;
    o2.pc_init = rule.pc ? std::move(mr.pc) : PseudocostSnapshot{};
    // The restarted problem has q's columns: the search's incumbent, else the start it was given (o2 is a copy of
    // opts, whose start is in p's columns: drayage-25-23 on x86 restarted a second time from a search that had
    // found nothing better than its start, the stale start was crushed through the wrong presolve, the
    // restarted root was pruned against it, and the incumbent 101344.27 came back as optimal; the optimum is
    // 101282.65).
    o2.start = mr.has_solution ? mr.x : q_start;
    o2.start_objective = mr.has_solution ? qr.objective(mr.x) : q_start_obj;
    // vi_prop: the restart's presolve needs the points between the bound and the incumbent alone, both of this search or
    // of one before it (a start that no search accepted gives none).
    if (mr.has_solution) o2.presolve_cutoff = std::min(o2.presolve_cutoff, o2.start_objective);
    if (is_finite(mr.bound)) o2.presolve_bound = std::max(o2.presolve_bound, mr.bound);
    o2.debug_point = mr.debug_point;
    o2.feasibility_jump = false;  // it already ran
    // After a restart from a quick root (set packing/covering: a few hundred LP iterations on a few hundred rows), a second
    // zero-half loop mostly costs time (setpack/setcover medium 0.1 -> 0.2 s); MILP_RESTART_ZEROHALF=1 keeps it.
    static const bool restart_zh = std::getenv("MILP_RESTART_ZEROHALF") != nullptr;
    o2.no_zerohalf = !restart_zh && mr.root_lp_work < 1e6;
    o2.root_lns = !mr.root_lns_ran || mr.root_lns_improved;
    if (mr.centre_restart) {  // none of these ran in that search but the local searches beside its root LP
      o2.feasibility_jump = opts.feasibility_jump;
      o2.no_zerohalf = opts.no_zerohalf;
      o2.root_lns = opts.root_lns;
    }
    const SolverParams& params_q = left ? *left : params;
    MipResult mr2;
    if (!solve_presolved(q2, params_q, log, timer, &mr2, o2)) {
      // This search is the last one: nothing below acts on another restart request, and a search that ends with one is
      // unfinished whatever its status says (T-0994: drayage-25-23 with the presolved answer discarded by force came
      // back OPTIMAL at the incumbent 101344.27; the optimum is 101282.65).
      o2.allow_restart = o2.allow_tree_restart = o2.allow_est_restart = false;
      mr2 = solve_without_presolve(q2, params_q, log, timer, o2, mr2, true);
    }
    if (!o2.sum_cols.empty() && mr.has_solution) {
      SumColCounts counts;
      counts.incumbents = 1, counts.incumbents_held = mr2.has_solution && mr2.objective <= mr.objective;
      add_sum_col_counts(counts);
    }
    mr2.nodes += mr.nodes;
    mr2.lp_iterations += mr.lp_iterations;
    mr2.presolve.singleton_out += mr.presolve.singleton_out;
    mr2.presolve.forcing_short += mr.presolve.forcing_short;
    mr2.presolve.subst_roundoff += mr.presolve.subst_roundoff;
    mr2.root_bound = mr.centre_restart ? std::max(mr2.root_bound, mr.root_bound) : mr.root_bound;
    mr2.restarts += mr.restarts + (mr.tree_restart ? 0 : 1);
    mr2.tree_restarts += mr.tree_restarts + (mr.tree_restart ? 1 : 0);
    // MILP_RESTART_KEEP_INC (T-0614; on since T-0620, =0 restores): the restarted search was pruned against the incumbent's objective
    // (o2.start_objective), but q2 need not hold the incumbent itself: its root cuts and the restart's bounds were
    // made for points better than the cutoff (the bounds are widened back to the incumbent, the cuts are not). The
    // restarted search may then hold only the crushed start's completion, worse than the incumbent, and report it
    // as optimal (scaled_vub 6020001 #6936 at --gap 0 --deterministic: cuts violated by 0.25 and 0.15 at the
    // incumbent 4, its crushed image completed to 7, the root pruned against 4). The better point is kept here; it
    // is a point of q (q2 has q's columns). Counted in either setting (the log line). Read where it fires (rare), so
    // that a test can set it. No tolerance (T-0620): the better of the two points is returned, also when the two
    // objectives differ by round-off only (neos-4532248-waihi, swath3, uccase12 on the 240 set).
    if (mr2.has_solution && mr.has_solution && mr.objective < mr2.objective) {
      const char* keep_env = std::getenv("MILP_RESTART_KEEP_INC");
      const bool keep_inc = !keep_env || !*keep_env || std::atoi(keep_env) > 0;
      log.log(keep_inc ? 1 : 2,
              "Restart: the restarted search's incumbent %.10g is worse than the one before the restart %.10g: %s "
              "(MILP_RESTART_KEEP_INC)\n",
              q.display_sense * mr2.objective, q.display_sense * mr.objective,
              keep_inc ? "kept the earlier" : "the restarted one stands");
      g_restart_worse.fetch_add(1);
      if (keep_inc) {
        g_restart_kept.fetch_add(1);
        mr2.has_solution = false;  // the fallback below takes mr's point, objective and claim
        mr2.polish_refused = 0.0;  // the final polish's refusal was of mr2's point
        mr2.polish_x.clear();
      }
    }
    if (!mr2.has_solution && mr.has_solution) {
      // Nothing better than the incumbent exists (or was found in time).
      mr2.has_solution = true;
      mr2.x = std::move(mr.x);
      mr2.objective = mr.objective;
      mr2.claimed = mr.claimed;
      if (mr2.status == Status::Infeasible) {
        mr2.status = Status::Optimal;
        mr2.bound = mr.objective;
      }
    }
    // A restarted search stopped at a limit (time, interrupt) may not have re-solved its root yet;
    // the bound before the restart is still valid (the restart only adds valid reductions).
    if (mr2.status != Status::Optimal && mr2.status != Status::Infeasible && is_finite(mr.bound))
      mr2.bound = std::max(mr2.bound, mr.bound);
    mr2.bound = std::min(mr2.bound, mr2.objective);
    if (mr.refused_objective < mr2.refused_objective) {
      mr2.refused_x = std::move(mr.refused_x);  // q2 has q's columns
      mr2.refused_objective = mr.refused_objective;
    }
    mr2.incumbent_refused = mr2.incumbent_refused || mr.incumbent_refused;  // MILP_INC_ORIG
    mr = std::move(mr2);
  }
  if (sum_root) {  // back to q's columns
    sum_root->restrict(mr.x);
    sum_root->restrict(mr.refused_x);
    sum_root->restrict(mr.polish_x);
  }
  if (blocks.discarded) {
    // What the blocks showed before the split was given up stands: the nodes, the bound at a limit, and the joined point,
    // which was the start of the search of q (no better point: it is the answer).
    mr.nodes += blocks.nodes;
    mr.lp_iterations += blocks.lp_iterations;
    if (mr.status == Status::Infeasible && !mr.has_solution && !blocks.resolve_start.empty()) {
      mr.status = Status::Optimal;
      mr.has_solution = true;
      mr.x = blocks.resolve_start;
      mr.objective = mr.bound = q.objective(mr.x);
    }
    keep_fold_answer(q, blocks, {}, &mr);
  }
  loan.give_back();
  summary.singleton_out += mr.presolve.singleton_out;  // the presolves made inside this one
  summary.forcing_short += mr.presolve.forcing_short;
  summary.subst_roundoff += mr.presolve.subst_roundoff;
  // The search's answer discarded: what the caller's re-solve without presolve continues from
  // (solve_without_presolve): the search's nodes and LP iterations, and a point of p from it; with MILP_HOLDS_EXACT=2
  // also the point that only the rows' exact miss refused and this solve's effort.
  auto discard = [&](std::vector<double> start) {
    out->presolve = summary;
    out->discarded = true;
    out->nodes = mr.nodes;
    out->lp_iterations = mr.lp_iterations;
    out->resolve_start = std::move(start);
    out->fallback = std::move(mr.fallback);
    out->presolved_work = work::now() - work0;
    out->presolved_time = timer.elapsed() - time0;
  };
  // MILP_DEBUG_DISCARD_RESTART=1, a test knob (T-0994; read in a restarted problem's solve only): the answer of the
  // solve's first restarted problem is discarded as if its point had failed.
  if (opts.restarts_done + opts.tree_restarts_done == 1 && std::getenv("MILP_DEBUG_DISCARD_RESTART")) {
    log.log(1, "Restart: the presolved answer is discarded (MILP_DEBUG_DISCARD_RESTART)\n");
    g_debug_restart_discards.fetch_add(1);
    discard({});
    out->bound = -kInf;
    return false;
  }
  // MILP_INC_ORIG: the best point of p that the search's check saw, as a re-solve's start (empty: none, or switch off).
  // MILP_ORIG_LP_WORK: a start may be all that a solve at its limit has to answer; its repair has the final check's grace.
  auto held_start = [&]() -> std::vector<double> {
    const work::LimitGrace grace(orig_lp_grace(params));
    return held.x.empty() ? held.x : start_of(p, timer, params.time_limit, held.x);
  };
  if (refused_point_holds(p, pre, params, timer, log, mr, &mr.fallback, &kept)) {
    // MILP_INT_SLACK=1: the reduced problem lost a point of p; its bound and verdict do not hold for p. Its incumbent
    // is still a point of p, if it holds p's rows once postsolved.
    const work::LimitGrace grace(orig_lp_grace(params));  // as held_start's
    std::vector<double> start =
        mr.has_solution ? postsolved_start(p, pre, timer, params.time_limit, mr.x) : std::vector<double>{};
    if (start.empty() || held.objective < p.objective(start)) {
      if (std::vector<double> x = held_start(); !x.empty()) start = std::move(x);
    }
    discard(std::move(start));
    out->bound = -kInf;
    return false;
  }
  if (mr.status == Status::Infeasible && !mr.has_solution && !held.x.empty()) {
    // MILP_INC_ORIG: the search's check found a point of p.
    log.log(1, "WARNING: the presolved search ends infeasible, but its check of an incumbent found a point of the "
            "original problem (MILP_INC_ORIG); re-solving without presolve\n");
    discard(held_start());
    out->bound = -kInf;
    return false;
  }
  if (mr.status == Status::InfeasibleOrUnbounded && !mr.has_solution && mr.incumbent_refused) {
    // MILP_INC_ORIG: the presolved problem is unbounded, but the point it has to show for it is none of p. With the switch
    // off postsolve_result finds that out; the same re-solve.
    log.log(1, "WARNING: the presolved problem is unbounded, but the point found for it violates the original problem "
            "(MILP_INC_ORIG); re-solving without presolve\n");
    discard(held_start());
    out->bound = -kInf;
    return false;
  }
  if (mr.status == Status::Infeasible && !mr.has_solution && st.singleton_int > 0) {
    // MILP_SINGLETON_INT (T-0809): presolve kept singleton rows that an integer misses by less than the tolerance the
    // steps carried into them; a point of p within its rows' tolerance may be there (PresolveOptions::singleton_int).
    log.log(1, "Presolve: the reduced problem is infeasible with %lld singleton rows kept (MILP_SINGLETON_INT); solving "
               "again without presolve\n", st.singleton_int);
    discard({});
    out->bound = -kInf;
    return false;
  }
  // Handed on in p's columns (a restart or the symmetry-breaking rows solve p as a presolved problem of its own).
  if (!mr.refused_x.empty()) mr.refused_x = pre.postsolve(mr.refused_x);
  if (!mr.polish_x.empty()) mr.polish_x = pre.postsolve(mr.polish_x);  // the same (T-0358, solve_plain)
  if (!postsolve_result(p, pre, params, timer, log, &mr, &kept, &held)) {
    if (mr.resolve_start.empty()) mr.resolve_start = held_start();
    discard(std::move(mr.resolve_start));  // a polished point of p, if any
    out->bound = proven_bound(mr);  // still a valid bound for the caller's re-solve
    return false;
  }
  if (held_beats_optimal(p, params, held, mr)) {
    // MILP_INC_ORIG: the search's check found a point of p better than OPTIMAL allows.
    log.log(1, "WARNING: the presolved search ends optimal at %.10g, but its check of an incumbent found a point of the "
            "original problem at %.10g (MILP_INC_ORIG); re-solving without presolve\n", p.display_sense * mr.objective,
            p.display_sense * held.objective);
    discard(held_start());
    out->bound = -kInf;
    return false;
  }
  answer_held(p, log, held, &mr);  // MILP_INC_ORIG
  mr.unbounded_ray.clear();  // in the presolved columns
  // MILP_INT_SLACK_ORIG=1, the problem before the first presolve: a point refused_check took has its integers
  // integral only within the tolerance; they are rounded here (the check found the rounded point holds).
  if (q_check && !opts.refused_check) round_postsolved(p, params, timer, log, &mr);
  if (mr.root_basis) {  // MILP_DUALS_BASIS
    Basis b = postsolve_basis(p, pre, *mr.root_basis);
    if (b.empty()) mr.root_basis.reset();
    else *mr.root_basis = std::move(b);
  }
  *out = std::move(mr);
  out->presolve = summary;
  return true;
}

// MILP_BLOCK_SPLIT: solves q, a presolved problem, by its independent blocks (solver/block_split.hpp; its solve_blocks says
// what is returned), each as a presolved problem of its own: presolve, integer fold, symmetry rows and restarts are the
// block's.
bool solve_by_blocks(const MipProblem& q, const SolverParams& params, const Logger& log, const Timer& timer,
                     const SearchOptions& o, MipResult* out) {
  if (block_split_mode() <= 0) return false;
  BlockSolver solver;
  solver.solve = [&timer](const MipProblem& b, const SolverParams& bp, const Logger& blog, const SearchOptions& bo) {
    MipResult mr;
    if (solve_presolved(b, bp, blog, timer, &mr, bo)) return mr;
    SearchOptions again = bo;
    again.candidate.clear();  // not again
    // The restarts of a block are made inside the call above; nobody makes one that this search asks for.
    again.allow_restart = again.allow_tree_restart = again.allow_est_restart = false;
    const MipResult first = std::move(mr);
    return solve_without_presolve(b, bp, blog, timer, again, first, true);
  };
  solver.limit = [&](long long nodes) { return limit_reached(params, timer, o, nodes); };
  return solve_blocks(q, params, log, timer, o, solver, out);
}

// MILP_FOLD_INT: solves q, a presolved problem, through its integer fold (presolve/int_fold.hpp), with the options o of
// q's search. True: *out is q's result. False: q is to be searched without the fold; if a search was made whose answer
// could not be split or was not finished, out->discarded is set, with its nodes and LP iterations; *late: see
// keep_fold_answer. Only before the first search of a solve. work0: the work count at the start of q's presolve
// (MILP_PRESOLVE_DEADLINE=2: PresolveLimits, for the making of the fold; its solve has limits of its own).
bool solve_int_folded(const MipProblem& q, const SolverParams& params, const Logger& log, const Timer& timer,
                      const SearchOptions& o, long long work0, MipResult* out, heap::scratch_vector<double>* late) {
  if (fold_int_mode() <= 0 || o.int_fold_done || o.sst_done || !o.sub_mip_heuristics || o.restarts_done > 0 ||
      o.tree_restarts_done > 0 || o.soft_grid) {
    return false;
  }
  const bool obey = PresolveOptions::from_env().deadline >= 2;
  const std::optional<IntFold> fold = [&] {
    std::optional<PresolveLimits> limits;
    if (obey) limits.emplace(params, o, timer.elapsed(), work0);
    return fold_integers(q, log, timer);
  }();
  if (!fold) return false;
  const MipProblem& qf = fold->problem();
  const auto left = [&params, &timer] { return std::max(1.0, params.time_limit - timer.elapsed()); };
  SearchOptions f = o;
  f.int_fold_done = true;
  f.pc_init = PseudocostSnapshot{};
  f.group_lns.clear();  // q's columns; group_lns_bounds would write past the end of the fold's
  if (!f.start.empty()) f.start = fold->sums(f.start);  // with the objective it had (start_objective)
  if (o.take_offered) {
    f.take_offered = [&fold, outer = o.take_offered](double& key, std::vector<double>& x) {
      if (!outer(key, x)) return false;
      x = fold->sums(x);
      return true;
    };
  }
  if (!f.candidate.empty()) f.candidate = fold->sums(f.candidate);
  if (!f.debug_point.empty()) {
    f.debug_point = fold->sums(f.debug_point);
    if (qf.max_violation(f.debug_point) > 1e-6) {
      log.log(0, "DEBUG-SOL: the debug point is cut off by the integer fold (violation %.3g)\n",
              qf.max_violation(f.debug_point));
      f.debug_point.clear();
    }
  }
  std::atomic<long long> points{0}, failures{0};  // split, and of them those without a point
  const auto split = [&](const std::vector<double>& y, double limit, std::vector<double>& x) {
    const bool ok = fold->split(y, limit, x);
    ++points, failures += !ok;
    return ok;
  };
  // What a split after the search gets at least: the time limit may be reached. MILP_PRESOLVE_DEADLINE=2: less of it under a
  // limit below 40 s, so that the solve ends within a second of it (neos-4984115-canche at 5 s, whose split fails: 2 s past).
  const double allowance = std::clamp(0.05 * params.time_limit, obey ? 0.75 : 2.0, 10.0);
  std::optional<EarlySplit> early;  // MILP_FOLD_SPLIT_EARLY; without a time limit the split has all the time it needs
  if (const int level = fold_split_early(); level > 0 && params.time_limit < 1e9) {
    early.emplace(*fold, timer, level == 1 ? 0.5 * params.time_limit : 0.0, params.time_limit + allowance);
  }
  if (o.on_incumbent || early) {
    f.on_incumbent = [&split, &early, left, outer = o.on_incumbent](const std::vector<double>& y, double bound) {
      std::vector<double> x;
      bool ok = false;
      if (outer) {
        // Not counted: the work count does not depend on whether somebody listens.
        long long uncounted = 0;
        work::Collect collect(&uncounted);
        ok = split(y, left(), x);
      }
      if (early) early->offer(y, ok ? &x : nullptr);
      if (ok) outer(x, bound);
    };
  }
  if (o.refused_check) {
    f.refused_check = [&split, left, outer = o.refused_check](const std::vector<double>& y) {
      std::vector<double> x;
      return split(y, left(), x) ? outer(x) : kInf;
    };
  }
  if (o.incumbent_check && inc_orig_fold_lazy()) {
    // The presolve of the fold makes its own check, against the folded problem; the answer is split below, and the caller
    // checks it (postsolve_result).
    f.incumbent_check = nullptr;
    log.log(1, "Integer fold: incumbents are checked on the folded problem, only the answer is split "
            "(MILP_INC_ORIG_FOLD_LAZY)\n");
  } else if (o.incumbent_check) {
    // MILP_INC_ORIG_TAKE: a better point is in the unfolded columns, and none is offered.
    f.incumbent_check = [&split, left, outer = o.incumbent_check](const std::vector<double>& y, double objective,
                                                                  std::vector<double>* better) {
      if (better) better->clear();
      std::vector<double> x;
      return split(y, left(), x) && outer(x, objective, nullptr);
    };
  }
  MipResult mr;
  bool answered = solve_presolved(qf, params, log, timer, &mr, f);
  const int debug_discard = fold_discard_debug();
  if (answered && debug_discard > 0) {
    log.log(1, "Integer fold: the presolved answer discarded (MILP_DEBUG_FOLD_DISCARD)\n");
    MipResult none;
    none.discarded = true;
    none.nodes = mr.nodes, none.lp_iterations = mr.lp_iterations;
    mr = std::move(none);
    answered = false;
  }
  if (!answered) {
    count_fold_again();
    f.candidate.clear();  // not again
    // The restarts of the fold are made inside the call above. Nobody makes one that this search asks for, so it must not.
    if (debug_discard < 2) f.allow_restart = f.allow_tree_restart = f.allow_est_restart = false;
    const MipResult first = std::move(mr);
    mr = solve_without_presolve(qf, params, log, timer, f, first, true);
  }
  if (mr.restart) {
    // The search stopped for a restart that was not made: its status and bound are not those of a finished one, and the
    // request (bounds, cuts) is in the fold's columns; the caller would apply it to q's (drayage-25-23 with an answer
    // discarded as above, --deterministic --seed 3: 101344.27 as optimal; the optimum is 101282.65).
    count_fold_open_restart();
    log.log(1, "WARNING: the integer fold's search ended with a restart left to make (%.2fs); solving without the fold "
            "(MILP_FOLD_INT)\n", timer.elapsed());
    out->discarded = true;
    out->nodes = mr.nodes;
    out->lp_iterations = mr.lp_iterations;
    return false;
  }
  // The points back in q's columns; also after an interrupt or at the time limit (the answer is there, a network LP away).
  const InterruptScope none(nullptr);
  const double t0 = timer.elapsed();
  const double limit = std::max(params.time_limit - t0, allowance);
  const auto replace = [&](std::vector<double>& y) {
    std::vector<double> x;
    const bool ok = split(y, limit, x);
    y = ok ? std::move(x) : std::vector<double>();
    return ok;
  };
  // MILP_FOLD_SPLIT_EARLY: the answer y, from the split made beside the search or by one now, in `limit` seconds together.
  // In deterministic mode by one now; `clock_free` is set if that failed with time left, so that the thread's point, which
  // depends on the clock, may not decide what follows.
  bool clock_free = false;
  const auto split_answer = [&](std::vector<double>& y) {
    const std::vector<double> answer = std::move(y);
    y.clear();
    const auto time_left = [&] { return params.deterministic && timer.elapsed() < params.time_limit; };
    const EarlySplit::Held& held = early->finish(
        answer, limit, time_left() ? 0.0 : allowance, params.deterministic,
        [&split](const std::vector<double>& z, double seconds, std::vector<double>& x) {
          return !fold_split_fails() && split(z, seconds, x);
        });
    clock_free = !held.own && time_left();
    if (clock_free || !early->answers(answer)) return false;
    if (!held.own) {
      log.log(1, "Integer fold: the answer was split during the search (at %.1fs, in %.2fs; MILP_FOLD_SPLIT_EARLY)\n",
              held.at, held.seconds);
    }
    y = held.point();
    return true;
  };
  if (!mr.refused_x.empty() && !replace(mr.refused_x)) mr.refused_objective = kInf;
  if (!mr.polish_x.empty()) replace(mr.polish_x);
  mr.fallback.clear();
  mr.debug_point.clear();
  mr.pc = PseudocostSnapshot{};
  if (mr.has_solution) {
    const double value = mr.objective;
    if (!(early ? split_answer(mr.x) : !fold_split_fails() && replace(mr.x))) {
      log.log(1, "WARNING: the integer fold's answer %.10g could not be split (%.2fs; %lld of %lld points failed); solving "
              "without the fold (MILP_FOLD_INT)\n", q.display_sense * value, timer.elapsed() - t0, failures.load(),
              points.load());
      out->discarded = true;
      out->nodes = mr.nodes;
      out->lp_iterations = mr.lp_iterations;
      if (early) {
        // What the search has shown for q all the same: the best point split beside it, and its bound (a relaxation's).
        // In deterministic mode with time left the search that follows is not told of the point (*late).
        const EarlySplit::Held& held = early->held();
        char point[64] = "no point was";
        if (!held.x.empty()) {
          std::snprintf(point, sizeof point, "the point %.10g was", q.display_sense * q.objective(held.point()));
        }
        if (clock_free) {
          *late = held.x;
        } else {
          out->resolve_start = held.point();
        }
        if (mr.status != Status::Unbounded && mr.status != Status::InfeasibleOrUnbounded) out->bound = proven_bound(mr);
        log.log(1, "Integer fold: its bound %.10g is kept; %s split during the search%s (MILP_FOLD_SPLIT_EARLY)\n",
                q.display_sense * out->bound, point,
                clock_free && !held.x.empty() ? ", kept for the time limit (deterministic mode)" : "");
      }
      return false;
    }
    mr.objective = q.objective(mr.x);
    if (mr.status != Status::Unbounded) mr.bound = std::min(mr.bound, mr.objective);
    log.log(1, "Integer fold: the answer %.10g split back into %d columns (%.2fs); %lld points split, %lld failed\n",
            q.display_sense * mr.objective, q.num_cols(), timer.elapsed() - t0, points.load(), failures.load());
  }
  *out = std::move(mr);
  return true;
}

// Reduced problem as a user model (columns c<j>, rows r<i>; minimization).
// With orig_names / col_map, columns keep their original names (diagnostics: diffs against other presolvers).
Model reduced_model(const MipProblem& q, const std::vector<std::string>* orig_names = nullptr,
                    const std::vector<Index>* col_map = nullptr) {
  Model m;
  m.name = "presolved";
  m.obj = q.cost;
  m.obj_offset = q.offset;
  m.col_lb = q.col_lb;
  m.col_ub = q.col_ub;
  m.row_lb = q.row_lb;
  m.row_ub = q.row_ub;
  m.A = q.A;
  for (Index j = 0; j < q.num_cols(); ++j) {
    m.col_type.push_back(q.is_int[j] ? VarType::Integer : VarType::Continuous);
    if (orig_names && col_map && (*col_map)[j] < static_cast<Index>(orig_names->size())) {
      m.col_names.push_back((*orig_names)[(*col_map)[j]]);
    } else {
      m.col_names.push_back("c" + std::to_string(j));
    }
  }
  for (Index i = 0; i < q.num_rows(); ++i) m.row_names.push_back("r" + std::to_string(i));
  return m;
}

// Are the bounds of p's integer columns the model's, not rounded by from_model (an integer column in [5e-7, 1] is read as
// [0, 1])? Its rows and matrix are, until a shift, a fold or a scaling. Asked for with MILP_PARITY_FIX only.
bool rows_unchanged(const Model& model, const MipProblem& p) {
  if (!PresolveOptions::from_env().parity_fix) return false;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j] && (p.col_lb[j] != model.col_lb[j] || p.col_ub[j] != model.col_ub[j])) return false;
  }
  return true;
}

// Presolve tooling (no search): MILP_PRESOLVE_ONLY=1 just presolves; MILP_PRESOLVE_DUMP=<file.mps> writes the
// reduced problem; MILP_PRESOLVE_CHECK=<file.sol> postsolves a solution of that dump and reports its violation
// and objective; MILP_PRESOLVE_ONLY=symmetry also reports symmetry detection. Returns false if no such variable is set.
// p's columns are the model's moved by `shift`, then scaled by `units`. as_given: SearchOptions::as_given. own_rows: as
// for solve_presolved.
bool presolve_tool(const Model& model, const MipProblem& p, const ObjectiveShift& shift, const ColumnUnits& units,
                   bool as_given, bool own_rows, long long mem_limit_mb, const Logger& log, SolveResult* r) {
  const char* only = std::getenv("MILP_PRESOLVE_ONLY");
  const char* dump = std::getenv("MILP_PRESOLVE_DUMP");
  const char* check = std::getenv("MILP_PRESOLVE_CHECK");
  if (!only && !dump && !check) return false;
  Presolver pre;
  PresolveOptions popt = PresolveOptions::from_env();
  popt.mem_limit_mb = mem_limit_mb;
  // As in solve_presolved.
  if (!as_given) popt.copy_diff_last = popt.exact_side_keep = popt.near_rows = false, popt.parity_infeas = 0;
  popt.parity_fix = popt.parity_fix && own_rows;
  const PresolveStatus ps = pre.run(p, popt, log);
  const PresolveStats& st = pre.stats();
  log.summary("Presolve: %d rows, %d cols, %d nnz -> %d rows, %d cols, %d nnz (%.2fs)\n", st.rows_before,
              st.cols_before, st.nnz_before, st.rows_after, st.cols_after, st.nnz_after, st.time);
  r->status = ps == PresolveStatus::Infeasible ? Status::Infeasible
              : ps == PresolveStatus::Unbounded ? Status::InfeasibleOrUnbounded : Status::Unknown;
  if (ps != PresolveStatus::Reduced) return true;
  // MILP_INT_ROW_SIDE (branch_and_bound.hpp; T-0386): the sides the search would read at an integer, counted in
  // the reduced problem (the surveys read this line).
  if (int_row_side()) {
    log.log(1, "Search model: %d sides of integral rows within %g of an integer (MILP_INT_ROW_SIDE)\n",
            round_integral_row_sides(pre.reduced(), kIntRowSideTol, nullptr), kIntRowSideTol);
  }
  // MILP_LATTICE_PAIR (T-0579): the near-parallel pairs the search would find in the reduced problem (its
  // "Lattice pairs" line; the count jobs read it).
  if (lattice_pair_mode() > 0) log_lattice_pairs(log, find_lattice_pairs(pre.reduced()));
  // MILP_LATTICE_EQ (T-1054): whether the search would take the reduced problem for a system of equality knapsacks.
  if (lattice_eq_mode() > 0) log_lattice_eq(log, scan_lattice_eq(pre.reduced()));
  // MILP_OBJ_STEP (T-0510): the step the search would find in the reduced problem.
  if (obj_step_mode() > 0) log_obj_step(log, find_obj_step(pre.reduced()));
  // MILP_BRANCH_NET (T-1310): the split the search would find in the reduced problem.
  if (branch_net_mode() > 0) log_net_columns(log, find_net_columns(pre.reduced()), 0);
  if (only && std::string(only) == "symmetry") {
    const Symmetry sym = detect_symmetry(pre.reduced());
    long long support = 0;
    for (const auto& g : sym.gens) support += static_cast<long long>(g.size());
    // Orbits of the generated group on the columns (those of two columns or more).
    std::vector<Index> uf(pre.reduced().num_cols());
    for (Index j = 0; j < static_cast<Index>(uf.size()); ++j) uf[j] = j;
    auto find = [&](Index j) {
      while (uf[j] != j) j = uf[j] = uf[uf[j]];
      return j;
    };
    for (const auto& g : sym.gens) {
      for (const auto& [a, b] : g) uf[find(a)] = find(b);
    }
    Index orbits = 0;
    for (Index j = 0; j < static_cast<Index>(uf.size()); ++j) orbits += find(j) == j && sym.mov_start[j + 1] > sym.mov_start[j];
    log.log(1, "Symmetry: %d generators, %d columns moved, %d orbits, support %lld, order ~1e%.1f, work %lld of %lld, "
            "%.3fs, %d images given up at the node cap%s\n", sym.num_generators(), sym.moved_cols, orbits, support,
            sym.log10_order(), sym.work, sym.work_limit, sym.seconds, sym.gave_up,
            !sym.aborted ? "" : sym.work_stop ? " (aborted at the work limit)" : " (aborted at the time limit)");
  }
  // MILP_FOLD_INT: the dump and the check are of the folded problem.
  std::optional<IntFold> fold;
  if (fold_int_mode() > 0) fold = fold_integers(pre.reduced(), log, Timer());
  const bool keep_names = std::getenv("MILP_PRESOLVE_NAMES") != nullptr;  // original column names in the dump
  const Model red = fold ? reduced_model(fold->problem())
                    : keep_names ? reduced_model(pre.reduced(), &model.col_names, &pre.col_map())
                                 : reduced_model(pre.reduced());
  if (dump) write_mps(red, dump);
  if (check) {
    std::vector<double> xr = read_solution(check, red);
    for (double& v : xr) {
      if (v != v) v = 0.0;
    }
    std::vector<double> xq = xr;
    if (fold && !fold->split(xr, kInf, xq)) {
      std::printf("Postsolve check: the point does not split (MILP_FOLD_INT)\n");
      return true;
    }
    std::vector<double> x = pre.postsolve(xq);
    const double viol = p.max_violation(x);
    units.to_model(x);
    shift.to_model(x);
    std::printf("Postsolve check: violation %.3g, objective %.17g (reduced objective %.17g)\n", viol,
                model.objective_value(x), red.objective_value(xr));
    r->has_solution = true;
    r->x = x;
    r->objective = model.objective_value(x);
  }
  return true;
}

// Reports new incumbents to SolverParams::on_incumbent: in the user model's columns (the first
// num_cols of the solved problem's), serialized, only strictly improving ones, and last the solution
// the solve returns. A callback that asks to stop (or throws) sets the interrupt flag.
//
// MILP_CB_CHECK (T-0434; default 2 since T-0436, 0: neither of these; read per solve). The search's points hold the
// presolved rows; postsolved, they can violate the user's, and postsolve_result then refuses the point after the
// search. Reported at once, such a point also kept every valid but worse one from being reported, the final one
// included.
//   1: a search point that violates the model is not reported and does not count as the best so far; a solve that the
//      callback stopped and that ends without a solution returns the point of that call.
//   2: and the solution the solve returns is reported whenever it is not the point last reported, also if it is worse
//      (the final polish can cost what the tolerances had bought) or equally good. Not after a stop.
class IncumbentReporter {
 public:
  IncumbentReporter(const Model& model, const SolverParams& params)
      : model_(model), sense_(model.sense == ObjSense::Maximize ? -1.0 : 1.0), fn_(params.on_incumbent),
        flag_(params.interrupt) {
    if (const char* v = std::getenv("MILP_CB_CHECK")) check_ = std::atoi(v);
  }
  // A point of the search.
  void report(const std::vector<double>& x, double bound) { report(x, bound, false); }
  // The solution the solve returns.
  void report_final(const std::vector<double>& x, double bound) { report(x, bound, true); }
  // MILP_CB_CHECK >= 1: the point the callback stopped on, if it did (empty: none). Read after the solve only.
  std::vector<double> stop_point() const { return stopped_ && check_ >= 1 ? last_x_ : std::vector<double>(); }

 private:
  // Whether x holds the model as far as a returned solution has to: postsolve_result's 1e-6, or the 1e-5 up to which
  // solve_model returns a solution of a model with logical constraints without a warning (through their big-M rows the
  // searched problem's 1e-6 can become more than that in the constraint itself).
  bool holds(const std::vector<double>& x) const {
    // Model::violation's maxima pass over NaNs.
    if (!std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); })) return false;
    return model_.violation(x).max() <= (model_.has_logical() ? 1e-5 : 1e-6);
  }
  void report(const std::vector<double>& x_in, double bound, bool final) {
    std::vector<double> x(x_in);
    x.resize(static_cast<size_t>(model_.num_cols()));
    if (check_ >= 1 && !final && !holds(x)) return;
    const double v = model_.objective_value(x);
    const double obj = model_.reported_objective(0, x, v);  // MILP_OBJ_EXACT, as the final result's; the bound by v
    std::lock_guard<std::mutex> lk(mu_);
    if (stopped_) return;
    const double key = sense_ * obj;
    if (!(key < best_ || (check_ >= 2 && final && x != last_x_))) return;
    best_ = key;
    last_x_ = x;
    bool stop = true;
    try {
      stop = fn_(x, obj, sense_ * std::min(bound, sense_ * v));
    } catch (...) {
    }
    if (stop) {
      stopped_ = true;  // no calls after a stop request
      if (flag_) flag_->store(true);
    }
  }

  const Model& model_;
  const double sense_;
  const std::function<bool(const std::vector<double>&, double, double)>& fn_;
  std::atomic<bool>* flag_;
  int check_ = 2;  // MILP_CB_CHECK
  std::vector<double> last_x_;  // the point of the last call
  std::mutex mu_;
  double best_ = kInf;
  bool stopped_ = false;
};

// Collects SolveResult::incumbent_trace (SolverParams::trace_incumbents) from the searches'
// SearchOptions::on_trace / MiqpOptions::on_trace: only incumbents better than every one before by
// more than a relative 1e-9 (a restarted search accepts its start again, possibly with an objective
// that differs in the last bits after the new presolve; racing searches report their own).
class IncumbentTracer {
 public:
  explicit IncumbentTracer(ObjSense sense) : sense_(sense == ObjSense::Maximize ? -1.0 : 1.0) {}
  void record(double objective, const char* source, double time) {
    const double v = sense_ * objective;
    std::lock_guard<std::mutex> lk(mu_);
    const double tol = is_finite(best_) ? 1e-9 * std::max(1.0, std::abs(best_)) : 0.0;
    if (!(v < best_ - tol)) return;
    best_ = v;
    const char* src = source ? source : "";
    if (!events_.empty()) {
      IncumbentEvent& e = events_.back();
      if (e.source == src && time - e.last_time <= std::max(0.01, 0.01 * e.last_time)) {
        ++e.count;
        e.last_time = time;
        e.last_objective = objective;
        return;
      }
    }
    IncumbentEvent e;
    e.time = e.last_time = time;
    e.objective = e.last_objective = objective;
    e.source = src;
    events_.push_back(std::move(e));
  }
  std::function<void(double, const char*, double)> hook() {
    return [this](double objective, const char* source, double time) { record(objective, source, time); };
  }
  std::vector<IncumbentEvent> take() {
    std::lock_guard<std::mutex> lk(mu_);
    return std::move(events_);
  }
  std::string last_source() const {  // "presolve": no search had an incumbent
    std::lock_guard<std::mutex> lk(mu_);
    return events_.empty() ? "presolve" : events_.back().source;
  }

 private:
  const double sense_;
  mutable std::mutex mu_;
  double best_ = kInf;
  std::vector<IncumbentEvent> events_;
};

// SolverParams::offered if its key is below *key, which it then replaces, and the model holds it (a changed copy of the
// caller's may not).
bool read_offered(OfferedSolution& offered, const Model& model, double* key, std::vector<double>* x) {
  if (!(offered.key.load() < *key)) return false;
  {
    std::lock_guard<std::mutex> lk(offered.mu);
    *key = offered.key;
    *x = offered.x;
    offered.read = true;
  }
  return x->size() == static_cast<size_t>(model.num_cols()) && settle_offered(model, x);
}

// The answer of a model class's own search (solve_model), which asks for no offered solution on its way: it takes the
// offer at its end if that is better, by more than rounding. A finished search can be worse than the offer by the gap
// that it was allowed (the fleet aggregation). The caller's solve reports it.
SolveResult with_offered(SolveResult r, const Model& model, const SolverParams& params, const Timer& timer,
                         const Logger& log, IncumbentTracer* tracer) {
  const bool at_limit = r.status == Status::TimeLimit || r.status == Status::NodeLimit ||
                        r.status == Status::MemoryLimit || r.status == Status::IterationLimit ||
                        r.status == Status::Interrupted;
  const bool finished = r.status == Status::Optimal && r.has_solution;
  if (!(at_limit || finished) || !params.offered || params.deterministic) return r;
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  const double own = sense * r.objective, bound = sense * r.bound;
  const double better = r.has_solution ? own - 1e-9 * std::max(1.0, std::abs(own)) : kInf;
  double key = better;
  std::vector<double> x;
  if (!read_offered(*params.offered, model, &key, &x)) return r;
  double obj = sense * model.objective_value(x);  // not the key's: a point that is settled may cost more
  if (!(obj < better)) return r;
  if (r.has_solution && obj < bound) {  // by the tolerance alone? The check of solve_plain's last look.
    MipProblem p;
    if (!MipProblem::from_model(model, &p) || !below_bound_point_holds(p, params, log, timer, bound, x, obj) ||
        !(obj < better) || model.violation(x).max() > 1e-6) {
      log.summary("Offered solution: within the tolerance but below the proven bound %.10g; the answer %.10g stands\n",
                  r.bound, r.objective);
      return r;
    }
  }
  r.has_solution = true;
  r.objective = model.objective_value(x);
  r.bound = sense * std::min(bound, sense * r.objective);
  r.x = std::move(x);
  log.summary("Offered solution: objective %.10g, better than the search's %s\n", r.objective,
              at_limit ? "at its limit" : "within the gap");
  if (tracer) tracer->record(r.objective, "offered", timer.elapsed());
  return r;
}

// LP duals of a pure LP (the solution is optimal) or the fixed-MIP duals of a MILP
// (SolverParams::duals >= 2), in the model's sense, with the basis they come from (solver/duals.hpp).
// p is the model's problem scaled by `units` (a basis and the rows' duals are the same in both). start: null, or a basis
// for the recovery of an LP's duals to start from (MILP_DUALS_BASIS).
void add_duals(const MipProblem& p, const ColumnUnits& units, const SolverParams& params, const Timer& timer,
               const Logger& log, const Basis* start, SolveResult& r) {
  const bool mip = std::find(p.is_int.begin(), p.is_int.end(), 1) != p.is_int.end();
  if (params.duals < (mip ? 2 : 1)) return;
  if (!mip && r.status != Status::Optimal) return;
  std::vector<double> lb, ub, x = r.x;
  units.to_scaled(x, p);
  if (mip) {
    lb = p.col_lb;
    ub = p.col_ub;
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (!p.is_int[j]) continue;
      x[j] = std::round(x[j]);
      lb[j] = ub[j] = std::clamp(x[j], p.col_lb[j], p.col_ub[j]);
    }
  }
  const double t0 = timer.elapsed();
  // Post-processing: at least a second even when the time limit is (nearly) used up.
  const LpDualResult d = recover_lp_duals(p, lb, ub, x, std::max(1.0, params.time_limit - t0), mip ? nullptr : start);
  log.log(1, "Duals%s: %s, %lld simplex iterations%s (%.2fs)\n", mip ? " (integers fixed)" : "",
          d.ok ? "recovered" : "failed", d.iterations, d.from_basis ? " from the presolved LP's basis" : "",
          timer.elapsed() - t0);
  r.stats.dual_iterations = d.iterations, r.stats.dual_pushes = d.pushes, r.stats.dual_work = d.work;
  r.stats.dual_from_basis = d.from_basis;
  if (!d.ok) return;
  // The basis the duals come from must reproduce the solution's objective (an LP: the same optimum;
  // fixed-MIP: the incumbent is feasible for the fixed LP, so its optimum is no worse). Otherwise
  // the recovery went wrong (numerics, a point that is not optimal) and the duals would be stale.
  const double obj = p.objective(x);
  const DualObjectiveCheck check = check_dual_objective(d.objective, obj, mip);
  if (check == DualObjectiveCheck::Mismatch) {
    log.summary("Duals: dropped (their basis has objective %.10g, the solution %.10g)\n", p.display_sense * d.objective,
                p.display_sense * obj);
    return;
  }
  if (check == DualObjectiveCheck::BetterThanSolution) {
    log.summary("Duals: the fixed LP's optimum %.10g is better than the incumbent's %.10g (its continuous part is not "
                "optimal): the duals are those of the fixed LP's optimum\n", p.display_sense * d.objective,
                p.display_sense * obj);
  }
  const double sense = p.display_sense;
  r.row_dual = d.row_dual;
  r.reduced_cost = d.reduced_cost;
  units.costs_to_model(r.reduced_cost);
  for (double& v : r.row_dual) v *= sense;
  for (double& v : r.reduced_cost) v *= sense;
  r.col_basis.resize(d.col_status.size());
  r.row_basis.resize(d.row_status.size());
  for (size_t j = 0; j < d.col_status.size(); ++j) r.col_basis[j] = static_cast<int8_t>(d.col_status[j]);
  for (size_t i = 0; i < d.row_status.size(); ++i) r.row_basis[i] = static_cast<int8_t>(d.row_status[i]);
  r.has_duals = true;
  r.fixed_mip_duals = mip;
  r.stats.time = timer.elapsed();
}

// MILP_DICUT (T-0974, on by default; presolve/dicut_rows.hpp): p with the dicut inequalities of its fixed-charge networks
// that bind at the end of a cutting loop on its LP relaxation; empty where it has no such network or they gain nothing. As
// with_sched_pred below: once per solve, for the problem that the first presolve reads. The loop reads p's rows and bounds
// as they are here, so shifted, scaled or folded columns are those of its rows too. Its work goes on this thread's count.
std::optional<MipProblem> with_dicuts(const MipProblem& p, const SolverParams& params, long long work_stop,
                                      const Timer& timer, const Logger& log, DicutLoopResult* found) {
  auto skip = [&](const char* why) {
    log.log(recogniser_level("MILP_DICUT", false), "Dicut rows (MILP_DICUT=%d): not tried: %s\n", dicut_mode(), why);
    return std::nullopt;
  };
  if (!params.presolve) return skip("no presolve");
  if (p.nonlinear() || p.quadratic() || !p.implications.empty()) return skip("not a linear model");
  const work::StopScope scope(work_stop);
  DicutLoopOptions opt;
  opt.detect.copies = opt.detect.lower_bounds = dicut_mode() >= 2;
  opt.detect.broken = opt.separate.broken = dicut_break();
  opt.time_limit = std::max(0.0, params.time_limit - timer.elapsed());
  opt.stop = [] { return interrupted_or_expired(); };
  opt.keep_all = std::getenv("MILP_DEBUG_SOL_ORIG") != nullptr;
  opt.on_round = [&](int round, double bound, int added, int rows) {
    log.log(2, "  dicut round %d: bound %.8g, %d rows added so far, %d in the LP, %.2f s\n", round, bound, added, rows,
            timer.elapsed());
  };
  *found = find_dicut_rows(p, opt);
  const DicutLoopResult& r = *found;
  std::optional<MipProblem> q;
  if (!r.rows.empty()) {
    q.emplace(with_dicut_rows(p, r.rows));
    work::add(q->A.nnz());
  }
  count_dicut(r);
  if (dicut_mode() >= 2) {
    log.log(recogniser_level("MILP_DICUT", false), "Dicut network (MILP_DICUT=%d): %d equations left out as copies of "
               "another, %d columns with a lower bound read as a demand\n", dicut_mode(), r.copies, r.bounds);
  }
  if (!r.found()) {
    log.log(recogniser_level("MILP_DICUT", false), "Dicut rows (MILP_DICUT=%d): no network (scan work %lld, %.3f ms)\n",
            dicut_mode(), r.detect_work, 1e3 * r.detect_seconds);
    return q;
  }
  log.log(1, "Dicut rows (MILP_DICUT=%d): %d networks with %d nodes, %d arcs, %d switched, %d sinks (scan work %lld, %.3f "
             "ms); %d rounds, bound %.8g -> %.8g, %d rows tried, %d bind, %zu added; ended: %s; %lld flows (%lld below 1), "
             "%lld sets, %lld cuts found; work: separation %lld, LP %lld (the first %lld; %lld iterations); %.2f s\n",
          dicut_mode(), r.components, r.nodes, r.arcs, r.switched, r.sinks, r.detect_work, 1e3 * r.detect_seconds, r.rounds,
          r.bound_before, r.bound_after, r.added, r.binding, r.rows.size(), r.ended, r.stats.flows, r.stats.below,
          r.stats.sets, r.stats.found, r.separate_work, r.lp_work, r.first_lp_work, r.lp_iterations, r.seconds);
  return q;
}

// MILP_SCHED_PRED (T-0730; on by default; presolve/schedule_pred.hpp): p, built from `model` with the same columns, with
// the rows that its sets of jobs give it; empty when there are none. Once per solve, for the problem that the first
// presolve reads: restarts, the symmetry-breaking rows and sub-MIPs work on what came of that one. work_stop:
// SearchOptions::work_stop, -1 without one. Its work goes on this thread's count, also where nothing is found.
// The rows have integer columns only, with the model's numbers: they hold beside MILP_COL_UNIT, which scales continuous
// columns, and MILP_FIXED_SIDE_EXACT's fold, which keeps a fixed column at its value.
std::optional<MipProblem> with_sched_pred(const Model& model, const MipProblem& p, const SolverParams& params,
                                          const ObjectiveShift& shift, long long work_stop, const Timer& timer,
                                          const Logger& log, SchedPredResult* found) {
  const int mode = sched_pred_mode();
  auto skip = [&](const char* why) {
    log.log(recogniser_level("MILP_SCHED_PRED", false), "Schedule rows (MILP_SCHED_PRED=%d): not tried: %s\n", mode, why);
    return std::nullopt;
  };
  if (!params.presolve) return skip("no presolve");
  if (shift.active()) return skip("shifted columns");  // the model's numbers are not p's
  const long long work0 = work::now();
  const double time0 = timer.elapsed();
  SchedPredOptions opt;
  opt.mode = mode;
  opt.broken = sched_pred_break();
  opt.stop = [&](long long work) {
    return interrupted_or_expired() || timer.elapsed() >= params.time_limit || (work_stop >= 0 && work0 + work >= work_stop);
  };
  *found = find_schedule_rows(model, opt);
  const SchedPredResult& r = *found;
  std::optional<MipProblem> q;
  if (!r.rows.empty()) q.emplace(with_schedule_rows(p, r.rows));
  work::add(r.work + (q ? q->A.nnz() : 0));
  count_sched_pred(r);
  std::string skipped;
  for (int k = 0; k < kSchedPredSkips; ++k) {
    if (r.skipped[k] > 0) {
      skipped += (skipped.empty() ? "; left alone: " : ", ") + std::to_string(r.skipped[k]) + " " +
                 sched_pred_skip_name(static_cast<SchedPredSkip>(k));
    }
  }
  int jobs = 0;
  for (const SchedPredComponent& c : r.components) jobs += c.jobs();
  log.log(recogniser_level("MILP_SCHED_PRED", !r.rows.empty()),
          "Schedule rows (MILP_SCHED_PRED=%d): %zu rows, %lld nonzeros for %zu of %d sets of jobs (%d jobs)%s%s; %d "
          "disjunctions, %d equations, %d repeated; scan work %lld, %.1f us\n", mode, r.rows.size(), r.nnz,
          r.components.size(), r.found, jobs, skipped.c_str(), r.stopped ? "; stopped by a limit" : "", r.disjunctions,
          r.equations, r.duplicates, r.work, 1e6 * (timer.elapsed() - time0));
  if (const char* v = std::getenv("MILP_DEBUG_SCHED_PRED"); v && std::atoi(v) > 0) print_schedule_rows(stderr, model, r);
  return q;
}

// MILP_PACK_REPAIR (T-0731; on by default): the constructor of heuristics/pack_repair.hpp on the model as read, within
// the limits of the solve (work_stop: SearchOptions::work_stop, -1 without one). Its work goes on this thread's count,
// also where the model is not of its form (the scan, at most a few times the model's entries).
PackRepairReport run_pack_repair(const MipProblem& p, const SolverParams& params, long long work_stop,
                                 const Timer& timer, const Logger& log) {
  const long long work0 = work::now();
  PackRepairReport r;
  PackRepairLimits lim;
  lim.stop = [&](long long work) {
    return interrupted() || timer.elapsed() >= params.time_limit || (work_stop >= 0 && work0 + work >= work_stop);
  };
  // The tables: one index per item and bin, a point, a few numbers per row; 4 MB covers the largest model taken.
  constexpr long long kTablesMb = 4;
  if (lim.stop(0) || params.mem_limit_mb < 8 * kTablesMb) {
    log.log(2, "Pack repair: not run (a limit of the solve)\n");
    return r;
  }
  r = pack_repair(p, pack_repair_mode(), lim);
  work::add(r.scan_work + r.work);
  count_pack_repair(r);
  if (!r.recognised) {
    log.log(2, "Pack repair: not a packing model (%s); scan work %lld, %.3g ms\n", r.reason, r.scan_work,
            1e3 * r.scan_seconds);
    return r;
  }
  log.log(1, "Pack repair: %d items in %d bins of %lld%s, total weight %lld; %d usable columns, %d duplicates, %d shared; "
             "scan work %lld, %.3g ms\n",
          r.items, r.bins, r.capacity, r.chain ? " (ordered)" : "", r.total_weight, r.usable, r.duplicates, r.shared,
          r.scan_work, 1e3 * r.scan_seconds);
  log.log(1, "Pack repair: best-fit decreasing %d packs, repacked %d (%d groups, %lld expansions%s); %d matchings, %d "
             "failed (%lld eligible pairs, %lld steps): %s%s; work %lld, %.3g ms\n",
          r.greedy, r.repaired, r.groups, r.expansions, r.exhausted ? ", at the limit" : "", r.mappings,
          r.mapping_failures, r.edges, r.match_steps, r.x.empty() ? "no point, " : "a point of ",
          r.x.empty() ? r.reason : std::to_string(static_cast<long long>(r.objective)).c_str(), r.work, 1e3 * r.seconds);
  if (log.verbosity() >= 2) {
    std::string loads;
    for (const long long v : r.loads) loads += " " + std::to_string(v);
    log.log(2, "Pack repair: loads%s\n", loads.c_str());
  }
  return r;
}

// MILP_PAIRED_PATTERNS (T-0739; on by default): the constructor of heuristics/paired_patterns.hpp on the model as read,
// within the limits of the solve (work_stop: SearchOptions::work_stop, -1 without one). The scan's and the pattern
// search's work go on this thread's count here, also where the model is not of its form; the master's search counts its
// own.
PairedPatternsReport run_paired_patterns(const MipProblem& p, const SolverParams& params, long long work_stop,
                                         const Timer& timer, const Logger& log) {
  const long long work0 = work::now();
  PairedPatternsReport r;
  PairedPatternsLimits lim;
  lim.stop = [&](long long work) {
    return interrupted() || timer.elapsed() >= params.time_limit || (work_stop >= 0 && work0 + work >= work_stop);
  };
  lim.work_left = work_stop >= 0 ? std::max(0LL, work_stop - work0) : -1;
  if (lim.stop(0) || params.mem_limit_mb < 64) {
    log.log(2, "Paired patterns: not run (a limit of the solve)\n");
    return r;
  }
  r = paired_patterns(p, paired_patterns_mode(), params, lim, timer, log);
  work::add(r.scan_work + r.work);
  count_paired_patterns(r);
  if (!r.recognised) {
    log.log(2, "Paired patterns: not repeated blocks under common ceilings (%s); scan work %lld, %.3g ms\n", r.reason,
            r.scan_work, 1e3 * r.scan_seconds);
    return r;
  }
  log.log(1, "Paired patterns: %d commodities with ceiling %d over %d blocks of %d rows (%d filled by the target)%s; "
             "scan work %lld, %.3g ms\n",
          r.commodities, r.ceiling, r.blocks, r.block_rows, r.tight_rows, r.deficit ? ", a deficit: not searched" : "",
          r.scan_work, 1e3 * r.scan_seconds);
  if (r.deficit) return r;
  std::string sizes;
  for (size_t k = 1; k < r.by_size.size(); ++k) sizes += (k > 1 ? "/" : "") + std::to_string(r.by_size[k]);
  log.log(1, "Paired patterns: %d patterns (%s by size) in %lld trials; master %d x %d, %lld nonzeros: %s, %lld nodes, "
             "work %lld, %.3g s; %s%s; work %lld, %.3g s\n",
          r.patterns, sizes.c_str(), r.trials, r.master_rows, r.master_cols, r.master_nnz,
          r.solved ? r.master_status : "not searched", r.master_nodes, r.master_work, r.master_seconds,
          r.x.empty() ? "no point, " : "a point of ",
          r.x.empty() ? r.reason : std::to_string(static_cast<long long>(r.objective)).c_str(), r.work + r.master_work,
          r.seconds);
  return r;
}

// MILP_PEAK_LOAD (T-0738): the bound and the point of solver/peak_load.hpp on the model as read, within the limits of
// the solve, as run_pack_repair. point: whether a point is wanted (not beside a user's start). The bound goes into p's
// height column here if it is above the one there, *given_lb.
PeakLoadReport run_peak_load(MipProblem& p, const SolverParams& params, bool point, long long work_stop,
                             const Timer& timer, const Logger& log, double* given_lb) {
  PeakLoadReport r;
  PeakLoadLimits lim;
  lim.time_limit = std::max(0.0, params.time_limit - timer.elapsed());
  lim.stop = [&](long long work) {
    return interrupted() || timer.elapsed() >= params.time_limit || (work_stop >= 0 && work::now() + work >= work_stop);
  };
  constexpr long long kTablesMb = 16;  // the rows of the placements, and the LP relaxation
  if (lim.stop(0) || params.mem_limit_mb < 8 * kTablesMb) {
    log.log(2, "Peak load: not run (a limit of the solve)\n");
    return r;
  }
  r = peak_load(p, peak_load_mode(), point, params.seed, work_stop, lim);
  work::add(r.scan_work + r.work);
  if (r.recognised) *given_lb = p.col_lb[r.height];
  const bool raised = r.bound > 0 && static_cast<double>(r.bound) > p.col_lb[r.height];
  if (raised) p.col_lb[r.height] = static_cast<double>(r.bound);
  count_peak_load(r, raised);
  if (!r.recognised) {
    log.log(2, "Peak load: not a peak-load model (%s); scan work %lld, %.3g ms\n", r.reason, r.scan_work,
            1e3 * r.scan_seconds);
    return r;
  }
  log.log(1, "Peak load: %d jobs of total demand %lld on %d resource rows, %d placements; scan work %lld, %.3g ms\n",
          r.jobs, r.total_demand, r.rows, r.placements, r.scan_work, 1e3 * r.scan_seconds);
  if (r.lp_ok) {
    log.log(1, "Peak load: LP relaxation %.10g, %lld iterations, work %lld, %.3g ms\n", r.lp_value, r.lp_iterations,
            r.lp_work, 1e3 * r.lp_seconds);
  } else if (r.tried_bound || r.tried_point || r.held_back) {
    log.log(1, "Peak load: no LP relaxation (%lld iterations, work %lld, %.3g ms)\n", r.lp_iterations, r.lp_work,
            1e3 * r.lp_seconds);
  }
  if (r.tried_bound) {
    const PeakLoadProof& q = r.proof;
    const std::string rest = q.reason ? std::string("; ended by ") + q.reason : q.capped ? "; divisors left out" : "";
    if (q.divisor > 0) {
      log.log(1, "Peak load: the peak is at least %lld: at a peak of %lld with divisor %d the jobs need %lld of %lld x %lld "
                 "= %lld (weights %d); %lld steps, %.3g ms%s\n",
              q.bound, q.capacity, q.divisor, q.sides.need, q.sides.weight, q.sides.most, q.sides.weight * q.sides.most,
              q.prices, q.steps, 1e3 * r.proof_seconds, rest.c_str());
    } else {
      log.log(1, "Peak load: the peak is at least %lld, the largest demand; %lld steps, %.3g ms%s\n", q.bound, q.steps,
              1e3 * r.proof_seconds, rest.c_str());
    }
  }
  if (r.held_back) {
    log.log(1, "Peak load: %s; the model is left as it is\n",
            r.tried_bound ? "not above the LP relaxation rounded up" : "no value to hold a bound against");
  }
  if (r.tried_point) {
    const PeakLoadPlacement& q = r.placed;
    log.log(1, "Peak load: %s%s; %lld attempts under %d height(s), the last %lld; %lld rows looked at, %.3g ms\n",
            r.x.empty() ? "no point, " : "a point of ",
            r.x.empty() ? q.reason : std::to_string(static_cast<long long>(r.objective)).c_str(), q.attempts, q.heights,
            q.height, q.visits, 1e3 * r.place_seconds);
  }
  if (r.contradiction) log.log(0, "WARNING: Peak load: the point lies below the proven bound; neither is used\n");
  return r;
}

// MILP_PATTERN_BOUND (T-1314): the bound and the point of solver/pattern_bound.hpp on the model as read, within the limits of
// the solve, as run_peak_load. point: whether a point is wanted (not beside a user's start or another point).
PatternReport run_pattern_bound(const MipProblem& p, const SolverParams& params, bool point, long long work_stop,
                                const Timer& timer, const Logger& log) {
  PatternLimits lim;
  lim.point = point;
  lim.table = std::min(lim.table, params.mem_limit_mb * (1LL << 20) / 8);
  lim.stop = [&](long long steps) {
    return interrupted() || timer.elapsed() >= params.time_limit || (work_stop >= 0 && work::now() + steps >= work_stop);
  };
  if (lim.stop(0)) {
    log.log(2, "Pattern bound: not run (a limit of the solve)\n");
    return {};
  }
  PatternReport r = pattern_bound(p, static_cast<std::uint64_t>(params.seed), lim);
  work::add(r.steps);
  if (!r.recognised) {
    log.log(recogniser_level("MILP_PATTERN_BOUND", false),
            "Pattern bound (MILP_PATTERN_BOUND): not a model of bins: %s (%d columns of one cost; %.3g ms)\n", r.reason,
            r.bins, 1e3 * r.seconds);
    return r;
  }
  log.log(1, "Pattern bound (MILP_PATTERN_BOUND=%d): %d bins of capacity %lld (%s), %d items of %d sizes, demand %lld; LP over "
             "the fillings %.6f after %d rounds%s%s: at least %lld bins; %s%lld bins%s%s after %d tries; %lld steps, %.3g ms\n",
          pattern_bound_mode(), r.bins, r.capacity, r.same ? "all the same" : "not all the same", r.items, r.sizes, r.demand,
          r.lp, r.rounds, *r.reason ? ", ended by " : "", r.reason, r.least,
          r.x.empty() ? "no point, " : "a point with ", r.used, *r.no_point ? ", " : "", r.no_point, r.tries, r.steps,
          1e3 * r.seconds);
  if (r.contradiction) log.log(0, "WARNING: Pattern bound: the point lies below the proven bound; neither is used\n");
  return r;
}

// MILP_BALANCE_SPLIT (T-0745; 3 by default): the proof and the point of solver/balance_split.hpp on the model as read, within the
// limits of the solve, as run_peak_load. point: whether a point is wanted (not beside a user's start or another point).
// The proven indicators' lower bounds go to 1 in p here; the caller sets them back after the searches.
BalanceSplitReport run_balance_split(MipProblem& p, const SolverParams& params, bool point, long long work_stop,
                                     const Timer& timer, const Logger& log) {
  BalanceSplitReport r;
  BalanceSplitLimits lim;
  lim.stop = [&](long long work) {
    return interrupted() || timer.elapsed() >= params.time_limit || (work_stop >= 0 && work::now() + work >= work_stop);
  };
  constexpr long long kTablesMb = 16;
  if (lim.stop(0) || params.mem_limit_mb < 8 * kTablesMb) {
    log.log(2, "Balance split: not run (a limit of the solve)\n");
    return r;
  }
  r = balance_split(p, balance_split_mode(), point, static_cast<std::uint64_t>(params.seed), lim);
  work::add(r.scan_work + r.work);
  count_balance_split(r);
  if (!r.recognised) {
    log.log(2, "Balance split: not items in bins under category quotas (%s); scan work %lld, %.3g ms\n", r.reason,
            r.scan_work, 1e3 * r.scan_seconds);
    return r;
  }
  log.log(1, "Balance split: %d items in %d bins, %d categories with an indicator and %d without; scan work %lld, "
             "%.3g ms\n",
          r.items, r.bins, r.paid, r.others, r.scan_work, 1e3 * r.scan_seconds);
  log.log(1, "Balance split: %d indicators proven 1 (%d by the sizes of their categories, %d by a count's bounds), %d "
             "of them already 1, %d fixed\n",
          r.by_size + r.by_bounds, r.by_size, r.by_bounds, r.already, r.fixed);
  if (!r.zeroed_cols.empty()) {
    log.log(0, "WARNING: Balance split: %zu indicators fixed to 0 (MILP_DEBUG_BALANCE_SPLIT=1, a broken proof)\n",
            r.zeroed_cols.size());
  }
  if (r.tried_point) {
    const BalanceSplitPlacement& q = r.placed;
    log.log(1, "Balance split: %s%s; %lld splits, %d shuffles, %lld iterations, %lld moves; work %lld, %.3g ms\n",
            r.x.empty() ? "no point, " : "a point of ",
            r.x.empty() ? q.reason : std::to_string(static_cast<long long>(r.objective)).c_str(), q.splits, q.shuffles,
            q.iterations, q.moves, r.work, 1e3 * r.seconds);
  }
  if (r.invalid) log.log(0, "WARNING: Balance split: its point does not hold the model; not used\n");
  return r;
}

// MILP_SOFT_GRID (T-0734): the model's certificate for this solve, null with the switch off or a model without one (the
// reason is logged at verbosity 2: nearly every model, now that the switch is on by default). The scan's entries count as
// work.
std::shared_ptr<SoftGridUse> soft_grid_start(const Model& model, const SolverParams& params, const Logger& log) {
  const int mode = soft_grid_mode();
  if (mode == 0) return nullptr;
  const Timer timer;
  const char* reason = "";
  long long scanned = 0;
  auto cert = SoftGridCertificate::recognize(model, params.tol.primal_feas, &reason, &scanned, soft_grid_break());
  work::add(scanned);
  const double us = 1e6 * timer.elapsed();
  soft_grid_count({.models = 1, .certified = cert ? 1 : 0});
  if (!cert) {
    log.log(recogniser_level("MILP_SOFT_GRID", false),
            "Soft grid (MILP_SOFT_GRID=%d): no certificate: %s; %lld columns, rows and entries looked at in %.1f us\n",
            mode, reason, scanned, us);
    return nullptr;
  }
  log.log(1, "Soft grid (MILP_SOFT_GRID=%d): certificate: %d penalties, %d binary entries, the data within %.4g of "
          "multiples of 1/%d, E %.6g; %lld columns, rows and entries looked at in %.1f us\n", mode, cert->penalties(),
          cert->entries(), cert->deviation(), SoftGridCertificate::kGrid, cert->allowance(), scanned, us);
  auto use = std::make_shared<SoftGridUse>();
  use->cert = std::move(cert);
  use->mode = mode;
  use->often = soft_grid_often();
  return use;
}

// MILP_SOFT_GRID=2: an OPTIMAL answer that rests on the certificate, judged once more as it is returned (postsolved,
// polished): the point holds the model, its objective is not below the bound, the gap between them is the one asked
// for. Else NUMERIC with the bound that the search proved without the certificate. The answer's bound is the
// certificate's, or the one proved without it where another solve of the problem put that higher (raise_bound); as a
// bound of the search it may round to an ulp above the point's objective as summed here.
void soft_grid_answer(const Model& model, const SolverParams& params, const SoftGridUse& use, const MipResult& mr,
                      const Logger& log, SolveResult* r) {
  const SoftGridPoint pt = r->has_solution ? soft_grid_point(model, r->x) : SoftGridPoint{};
  const double objective = std::min(pt.objective, r->objective), largest = std::max(pt.objective, r->objective);
  const double proved = std::max(mr.soft_grid_value, mr.soft_grid_lower);
  const char* why = r->status != Status::Optimal     ? "the status is not OPTIMAL"
                    : !pt.ok                         ? (*pt.reason ? pt.reason : "no point")
                    : mr.soft_grid_value > objective ? "its objective is below the certificate's bound"
                    : r->bound > proved              ? "its bound is above what was proved"
                    : !soft_grid_gap_closed(largest, std::min(r->bound, largest), params.mip_abs_gap, params.mip_rel_gap)
                        ? "the gap is open"
                        : nullptr;
  soft_grid_count({.answers = why ? 0 : 1, .refused = why ? 1 : 0});
  log.log(1, "Soft grid: the answer %.12g with the bound %.12g (the certificate's %.12g, without it %.12g, E %.4g): %s%s\n",
          pt.objective, r->bound, mr.soft_grid_value, mr.soft_grid_lower, use.cert->allowance(),
          why ? "refused, " : "checked", why ? why : "");
  if (why) {
    r->bound = std::min(r->bound, mr.soft_grid_lower);
    if (r->status == Status::Optimal) r->status = Status::NumericalError;
  }
}

// The calls of every search of the solve.
void soft_grid_report(const SoftGridUse& use, const Logger& log) {
  soft_grid_count({.calls = use.calls.load(), .closes = use.closes.load()});
  log.log(1, "Soft grid calls (MILP_SOFT_GRID=%d; every search of the solve): %lld (%lld without a bound, %lld not enough,"
          " %lld above the incumbent, %lld with the point refused, %lld closing the gap), %lld points checked, %.3g s\n",
          use.mode, use.calls.load(), use.no_bound.load(), use.below.load(), use.contradicts.load(),
          use.point_refused.load(), use.closes.load(), use.points.load(), 1e-9 * static_cast<double>(use.ns.load()));
}

// The columns of m that MILP_COL_UNIT leaves alone (1): those of a quadratic term, a semi-continuous column, an SOS set or
// an indicator constraint. m's reformulation writes them into rows and columns of its own, with values in these units
// (from MILP_COL_UNIT=2 on, m is scaled before its reformulation instead, see solve_logical; a product's columns stay out
// there too).
std::vector<char> unit_bound_columns(const Model& m) {
  std::vector<char> keep(static_cast<size_t>(m.num_cols()), 0);
  for (Index j = 0; j < m.num_cols(); ++j) keep[j] = is_semi_type(m.col_type[j]);
  for (const SosConstraint& s : m.sos) {
    for (const Index j : s.cols) keep[j] = 1;
  }
  for (const IndicatorConstraint& c : m.indicators) {
    for (const Index j : c.cols) keep[j] = 1;
  }
  for (size_t k = 0; k < m.q_val.size(); ++k) keep[m.q_row[k]] = keep[m.q_col[k]] = 1;
  for (size_t k = 0; k < m.qr_val.size(); ++k) keep[m.qr_i[k]] = keep[m.qr_j[k]] = 1;
  return keep;
}

std::vector<double> with_exact_zeros(const Model& model, const std::vector<double>& x);

// MILP_COL_UNIT >= 2: the LP optimum of p with its integer columns at the rounded values of x; empty if there is none. The
// search takes a point that uses the row tolerance up, or an integer 2e-8 off where a big-M of 50 makes it a row's 1e-6.
// Such a point misses its rows once a column goes to its bound, and this one has room for that.
std::vector<double> fixed_integers_point(MipProblem p, const std::vector<double>& x, const SolverParams& params,
                                         const Timer& timer, long long heap_base) {
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) p.col_lb[j] = p.col_ub[j] = std::min(std::max(std::round(x[j]), p.col_lb[j]), p.col_ub[j]);
  }
  SolverParams one = params;
  one.time_limit = std::max(params.time_limit, timer.elapsed() + 1.0);  // the limit may be what ended the search
  const QpRepairGrace grace;
  one.node_limit = -1;
  SearchOptions opts;
  opts.heap_base = heap_base;
  MipResult r = branch_and_bound(p, one, Logger(0), timer, opts);
  return r.has_solution ? std::move(r.x) : std::vector<double>{};
}

// MILP_COL_UNIT >= 2: may a repaired point, worse by this much than the one that the search ended with, take its place? What
// the tolerance was worth is 1e-6 times the rows' duals; farther from the bound OPTIMAL would not hold.
bool repair_holds(double worse, double objective, Status status) {
  return worse <= 1e-6 * std::max(1.0, std::abs(objective)) || (is_finite(worse) && status != Status::Optimal);
}

// MILP_COL_UNIT >= 2: r, the answer of the solve again without the scaling, claims no better bound than the scaled search
// proved (both as in a SolveResult: the user's sense, with the offset). That solve is the one whose verdicts are unreliable:
// it calls the start optimal, the repaired point that was refused for being worse than this bound. Example (T-0783, a
// schedule with near ties): the scaled search proves 4.20e-4, the start has 5.49e-4 and came back as the bound, the optimum
// is 4.58e-4. Status and point stay; gap_report (gap_check.hpp) says that the gap is open.
void keep_scaled_bound(SolveResult& r, double scaled_bound, bool maximize, const Logger& log) {
  if (r.status == Status::Infeasible || r.status == Status::InfeasibleOrUnbounded || std::isnan(scaled_bound)) return;
  if (!(maximize ? scaled_bound > r.bound : scaled_bound < r.bound)) return;
  log.log(1, "Column units: the bound %.10g of the solve without the scaling is better than the scaled search proved; "
             "that one's, %.10g, is kept\n", r.bound, scaled_bound);
  r.bound = scaled_bound;
}

// MILP_GROUP_LNS (T-0748, off): the scan of heuristics/group_lns.hpp on the model as read. Its work goes on this
// thread's count, also where the model is not of its form.
GroupLnsPlan run_group_lns_scan(const MipProblem& p, const SolverParams& params, long long work_stop, const Timer& timer,
                                const Logger& log) {
  // The tables, at most about 40 bytes per row and column and an entry's four numbers per choice.
  const long long tables_mb = (64LL * (static_cast<long long>(p.num_rows()) + p.num_cols()) >> 20) + 1;
  if (interrupted() || timer.elapsed() >= params.time_limit || (work_stop >= 0 && work::now() >= work_stop) ||
      params.mem_limit_mb < 8 * tables_mb) {
    log.log(2, "Group LNS: not run (a limit of the solve)\n");
    return {};
  }
  GroupLnsLimits lim;
  lim.immediate = group_lns_mode() == 2;
  GroupLnsReport r = group_lns_scan(p, lim);
  work::add(r.scan_work);
  count_group_lns_scan(r);
  if (!r.recognised) {
    log.log(2, "Group LNS: not a staged assignment with group penalties (%s); scan work %lld, %.3g ms\n", r.reason,
            r.scan_work, 1e3 * r.scan_seconds);
    return {};
  }
  log.log(1, "Group LNS: %d stages, %d open first choices of %d items in %d groups at %d places, at least %d of them; "
             "scan work %lld, %.3g ms\n",
          r.stages, r.live, r.items, r.groups, r.cliques, r.demand, r.scan_work, 1e3 * r.scan_seconds);
  if (r.reason) {
    log.log(1, "Group LNS: no restriction: %s\n", r.reason);
  } else {
    log.log(1, "Group LNS: one group a place, by its %d cheapest: %zu choices of %d items kept, %zu to close\n", r.quota,
            r.plan.keep.size(), r.covered, r.plan.close.size());
  }
  return std::move(r.plan);
}

// MILP_STAGE_BEAM (T-0733; on by default): the constructor of heuristics/stage_beam.hpp on the model as read, within the
// limits of the solve (work_stop: SearchOptions::work_stop, -1 without one). Its work goes on this thread's count, also
// where the model is not of its form (the scan, at most a few times the model's entries).
StageBeamReport run_stage_beam(const MipProblem& p, const SolverParams& params, long long work_stop, const Timer& timer,
                               const Logger& log) {
  const long long work0 = work::now();
  StageBeamReport r;
  StageBeamLimits lim;
  lim.stop = [&](long long work) {
    return interrupted() || timer.elapsed() >= params.time_limit || (work_stop >= 0 && work0 + work >= work_stop);
  };
  // The tables: a few numbers per row and column, the states of the beam, a point; 4 MB covers the largest model taken.
  constexpr long long kTablesMb = 4;
  if (lim.stop(0) || params.mem_limit_mb < 8 * kTablesMb) {
    log.log(2, "Stage beam: not run (a limit of the solve)\n");
    return r;
  }
  r = stage_beam(p, lim);
  work::add(r.scan_work + r.work);
  count_stage_beam(r);
  if (!r.recognised) {
    log.log(2, "Stage beam: not a transition model (%s); scan work %lld, %.3g ms\n", r.reason, r.scan_work,
            1e3 * r.scan_seconds);
    return r;
  }
  log.log(1, "Stage beam: %d states of %d binaries, %d actions (at most %d a stage), %d side rows; scan work %lld, %.3g ms\n",
          r.layers, r.components, r.actions, r.max_actions, r.side_rows, r.scan_work, 1e3 * r.scan_seconds);
  log.log(1, "Stage beam: %lld states expanded, %lld actions allowed, %lld different next states, %lld left out in %d "
             "layers, depth %d of %d; %lld pairs looked at%s; %lld sequences, %lld checked, %lld missed a side row: %s%s; "
             "work %lld, %.3g ms\n",
          r.expanded, r.legal, r.unique, r.dropped, r.narrowed, r.depth, r.layers - 1, r.tests,
          r.exhausted ? " (at the limit)" : "", r.finals, r.tried, r.misses, r.x.empty() ? "no point, " : "a point of ",
          r.x.empty() ? r.reason : std::to_string(static_cast<long long>(r.objective)).c_str(), r.work, 1e3 * r.seconds);
  return r;
}

// Solves a plain MILP; `implications` (logical constraints without a big-M form) go into the
// searched problem, and presolve is skipped when there are any. source: the model that `model` reformulates (its first
// columns are the source's), or null. allow_shift = false: without MILP_OBJ_SHIFT; allow_units: the same for MILP_COL_UNIT;
// allow_fold: without the fold of MILP_FIXED_SIDE_EXACT (presolve's part of the switch stays). source_units: the units
// that the source's columns were brought to before the reformulation (MILP_COL_UNIT >= 2), or null. The start and the result
// are in them; the points of the incumbent callback and the debug point are the user's. grid: MILP_SOFT_GRID's certificate
// of the model, or null. own_solve: the caller's model itself, for the first time (not a relaxation, a stage or a re-solve).
// own_model: the caller's model itself, also when solved again (MILP_SCHED_PRED: not a relaxation or a stage).
SolveResult solve_plain(const Model& model, const std::vector<Implication>& implications, const SolverParams& params_in,
                        const std::vector<double>& start, const Timer& timer, const Logger& log,
                        IncumbentReporter* reporter, IncumbentTracer* tracer, bool allow_duals,
                        const Model* source = nullptr, bool allow_shift = true, bool allow_units = true,
                        bool allow_fold = true, const ColumnUnits* source_units = nullptr,
                        const std::shared_ptr<SoftGridUse>& grid = nullptr, bool own_solve = false,
                        bool own_model = false) {
  const long long work_start = work::now();
  // Deterministic mode: the memory limit on the counted heap from here on (SearchOptions::heap_base, T-0063).
  static const bool mem_count = [] {
    const char* v = std::getenv("MILP_DET_MEM_COUNT");
    return !v || std::atoi(v) != 0;
  }();
  const long long heap_base = params_in.deterministic && mem_count && heap::enable() ? heap::counted()
                                                                                       : SearchOptions::kNoHeapBase;
  SolveResult r;
  MipProblem p;
  if (!MipProblem::from_model(model, &p)) {
    r.status = Status::Infeasible;
    return r;
  }
  p.implications = implications;
  SolverParams params = params_in;
  if (!implications.empty() && params.presolve) {
    log.summary("Presolve: skipped (%zu logical implications)\n", implications.size());
    params.presolve = false;
  }
  // MILP_OBJ_SHIFT (obj_shift.hpp). From here to its undo() below, p and every point of it are in shifted columns.
  ObjectiveShift shift;
  if (allow_shift && objective_shift_enabled()) {
    shift = shift_objective(p, log);
    // Not through the log: nested solves are silent.
    if (std::getenv("MILP_DEBUG_OBJ_SHIFT")) {
      std::fprintf(stderr, "OBJ-SHIFT: a problem with %d columns, %zu shifted\n", static_cast<int>(p.num_cols()),
                   shift.cols.size());
    }
  }
  // MILP_FIXED_SIDE_EXACT (presolve/fixed_sides.hpp): from here to its undo() below, the rows that the fixed columns'
  // rounding can reach are without them, their sides moved by the exact sum.
  FixedColumnFold fold;
  if (fixed_side_exact_enabled() && allow_fold) fold = fold_fixed_columns(p, log);
  // MILP_COL_UNIT (col_unit.hpp), on the shifted columns. From here to its undo() below, p and every point of it are in
  // scaled columns. The model's columns are then the scaled ones times their units, then moved by the shift. After the
  // fold and undone before it, whose undo() takes the model's matrix: a folded column is fixed and is never scaled.
  ColumnUnits units;
  if (allow_units && column_units_enabled()) {
    units = scale_tiny_columns(p, source ? unit_bound_columns(*source) : std::vector<char>{}, log,
                               column_units_mode());
  }
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  const bool own_rows = !shift.active() && !fold.active() && !units.active() && !source_units && rows_unchanged(model, p);
  MipResult mr;
  SearchOptions opts;
  // The starts of this route's searches: the point that prepare_start checked on p, and after a restart, a re-solve or a
  // solve by blocks the points that those searches took. Every copy of these options carries it.
  opts.start_checked = true;
  opts.allow_restart = true;
  // MILP_MAX_TREE_RESTARTS=0: no in-tree restart, the estimation-driven one (MILP_EST_RESTART) included. After a restart
  // solve_presolved reads the limit.
  opts.allow_tree_restart = opts.allow_est_restart = RestartRule::from_env().max_tree_restarts > 0;
  opts.heap_base = heap_base;
  opts.fold_fixed = allow_fold;
  opts.as_given = own_solve && !shift.active() && !fold.active() && !units.active();
  opts.keep_root_basis = allow_duals && params.duals >= 1 && implications.empty() && !p.nonlinear() && !p.quadratic() &&
                         duals_basis_enabled() && std::find(p.is_int.begin(), p.is_int.end(), 1) == p.is_int.end();
  // SolverParams::work_limit (deterministic mode): the searches stop at this thread's work count (the searches run on
  // it in deterministic mode; restarts copy the options, sub-MIPs do not).
  if (params.deterministic && params.work_limit >= 0.0) {
    opts.work_stop = work_start + static_cast<long long>(std::min(params.work_limit, 4e18));
  }
  opts.work_stop = qp_search_stop(opts.work_stop);  // a quadratic model solved as a MILP (qp_limit_on)
  // MILP_ORIG_LP_WORK: the same count for the LPs that check a point on the problem before presolve, in the search and in
  // all that follows it here.
  const work::LimitScope work_limit(orig_lp_work() ? opts.work_stop : -1);
  // MILP_PACK_REPAIR: once per solve, without a user start. Before the presolve tool, so that MILP_PRESOLVE_ONLY
  // counts the models it knows. Shifted, folded or scaled, p is not the model; a packing model has nothing to shift or
  // to scale.
  if (own_solve && start.empty() && !shift.active() && !fold.active() && !units.active() && pack_repair_mode() > 0) {
    PackRepairReport pack = run_pack_repair(p, params, opts.work_stop, timer, log);
    opts.candidate = std::move(pack.x);
    opts.candidate_objective = pack.objective;
  }
  // MILP_PAIRED_PATTERNS (T-0739): likewise, once per solve, without a user start or a point of the above.
  if (own_solve && start.empty() && opts.candidate.empty() && !shift.active() && !fold.active() && !units.active() &&
      paired_patterns_mode() > 0) {
    PairedPatternsReport pat = run_paired_patterns(p, params, opts.work_stop, timer, log);
    if (!pat.x.empty()) {
      opts.candidate = std::move(pat.x);
      opts.candidate_objective = pat.objective;
      opts.candidate_origin = &kPairedPatternsOrigin;
    }
  }
  // MILP_STAGE_BEAM (T-0733): likewise, once per solve, without a user start or a point of the above. A transition
  // model has nothing to shift or to scale.
  if (own_solve && start.empty() && opts.candidate.empty() && !shift.active() && !fold.active() && !units.active() &&
      stage_beam_mode() > 0) {
    StageBeamReport beam = run_stage_beam(p, params, opts.work_stop, timer, log);
    if (!beam.x.empty()) {
      opts.candidate = std::move(beam.x);
      opts.candidate_objective = beam.objective;
      opts.candidate_origin = &kStageBeamOrigin;
    }
  }
  // MILP_PEAK_LOAD: in the same place, with a user start for its bound alone. The bound stands in p's height column until
  // the searches are done: it holds at every point of the model, as one the user might have given.
  Index peak_column = -1;
  double peak_bound = -kInf, peak_column_lb = 0.0;
  if (own_solve && !shift.active() && !fold.active() && !units.active() && peak_load_mode() > 0) {
    PeakLoadReport peak = run_peak_load(p, params, start.empty(), opts.work_stop, timer, log, &peak_column_lb);
    if (peak.bound > 0) {
      peak_column = peak.height;
      peak_bound = static_cast<double>(peak.bound);
    }
    if (!peak.x.empty()) {
      opts.candidate = std::move(peak.x);
      opts.candidate_objective = peak.objective;
      opts.candidate_origin = &kPeakLoadOrigin;
    }
  }
  // MILP_BALANCE_SPLIT: likewise, with a user start or a point of the above for its proof alone. The proven indicators
  // stay at 1 in p until the searches are done: that holds at every point of the model, as a bound the user might give.
  std::vector<Index> balance_fixed, balance_zeroed;
  double balance_bound = -kInf;
  if (own_solve && !shift.active() && !fold.active() && !units.active() && balance_split_mode() > 0) {
    BalanceSplitReport bal =
        run_balance_split(p, params, start.empty() && opts.candidate.empty(), opts.work_stop, timer, log);
    balance_fixed = std::move(bal.fixed_cols);
    balance_zeroed = std::move(bal.zeroed_cols);
    if (!balance_fixed.empty()) {
      // Every cost is 0 but the indicators' 1, and they are at least their lower bounds.
      balance_bound = 0.0;
      for (Index j = 0; j < p.num_cols(); ++j) balance_bound += p.cost[j] * p.col_lb[j];
    }
    if (!bal.x.empty()) {
      opts.candidate = std::move(bal.x);
      opts.candidate_objective = bal.objective;
      opts.candidate_origin = &kBalanceSplitOrigin;
    }
  }
  // MILP_GROUP_LNS (T-0748): once per solve, without a user start; a point of the above does not matter to it. Before the
  // presolve tool, as MILP_PACK_REPAIR.
  if (own_solve && start.empty() && !shift.active() && !fold.active() && !units.active() && group_lns_mode() > 0) {
    opts.group_lns = run_group_lns_scan(p, params, opts.work_stop, timer, log);
  }
  // MILP_SCHED_PRED: what the presolved solve works on in the place of p, where the rows were added. p stays the model
  // for everything else: the start, the solves without presolve, the final checks and the duals. The presolve tool gets
  // the rows too: its counts and its dump (MILP_PRESOLVE_DUMP) are of the problem that a search would get.
  SchedPredResult sched;
  std::optional<MipProblem> stronger;
  if (own_model && sched_pred_mode() > 0) {
    stronger = with_sched_pred(model, p, params, shift, opts.work_stop, timer, log, &sched);
  }
  // MILP_DICUT: the same, on the problem with those rows.
  DicutLoopResult dicut;
  if (own_model && dicut_mode() > 0) {
    std::optional<MipProblem> q = with_dicuts(stronger ? *stronger : p, params, opts.work_stop, timer, log, &dicut);
    if (q) stronger = std::move(q);
  }
  // MILP_PATTERN_BOUND: the same with the one row of the fillings, and its point where there is no other. The bound stands
  // whatever ends the searches. A shifted, folded or scaled problem is not the model.
  std::vector<Index> pattern_y;
  long long pattern_least = 0;
  double pattern_value = -kInf;
  if (own_model && !shift.active() && !fold.active() && !units.active() && pattern_bound_mode() > 0) {
    PatternReport pat = run_pattern_bound(p, params, start.empty() && opts.candidate.empty(), opts.work_stop, timer, log);
    if (pat.least > 0) {
      pattern_y = std::move(pat.y);
      pattern_least = pat.least;
      pattern_value = pat.cost * static_cast<double>(pat.least) + p.offset;
      if (params.presolve) {
        DicutRow row;
        row.rhs = static_cast<double>(pat.least);
        for (const Index j : pattern_y) row.coef.emplace_back(j, 1.0);
        stronger = with_dicut_rows(stronger ? *stronger : p, {row});
      }
    }
    if (!pat.x.empty()) {
      opts.candidate_objective = p.objective(pat.x);
      opts.candidate = std::move(pat.x);
      opts.candidate_origin = &kPatternOrigin;
    }
  }
  // MILP_PARITY_FIX reads the model's own rows, to the bit (own_rows): not those of the stronger problem. Nor does
  // MILP_COPY_DIFF_LAST (SearchOptions::as_given): the stronger problem is a reformulation, its rows are not the file's.
  if (stronger) opts.as_given = false;
  if (params.presolve &&
      presolve_tool(model, stronger ? *stronger : p, shift, units, opts.as_given, own_rows && !stronger, params.mem_limit_mb,
                    log, &r)) {
    return r;
  }
  if (reporter) {
    opts.on_incumbent = [reporter, &shift, &units, source, source_units](const std::vector<double>& x, double bound) {
      if (!shift.active() && !units.active() && !source_units) return reporter->report(x, bound);
      std::vector<double> y = x;
      units.to_model(y);
      shift.to_model(y);
      if (source_units) {
        // As in solve_logical, but without its LP: the reporter leaves out a point that violates the user's model.
        y.resize(static_cast<size_t>(source->num_cols()));
        y = with_exact_zeros(*source, y);
        source_units->to_model(y);
      }
      reporter->report(y, bound);
    };
  }
  if (params.offered && !params.deterministic) {
    opts.take_offered = [offered = params.offered, &model, &shift, &units, &p](double& key, std::vector<double>& x) {
      if (!read_offered(*offered, model, &key, &x)) return false;
      shift.to_shifted(x);
      units.to_scaled(x, p);
      return true;
    };
  }
  if (tracer) opts.on_trace = tracer->hook();
  // MILP_SOFT_GRID (T-0734): the searches of this problem get the model's certificate (soft_grid.hpp). A certified model
  // has no cost that a shift would move, no fixed column to fold and no tiny column to scale (a penalty's entry is -1); with
  // one of them all the same there is none.
  if (grid && !shift.active() && !fold.active() && !units.active()) {
    opts.soft_grid.use = grid;
    opts.soft_grid.check = [&model](const std::vector<double>& x) { return soft_grid_point(model, x); };
  }
  if (const char* v = std::getenv("MILP_CUTOFF")) opts.cutoff = sense * std::atof(v);  // diagnostics: known bound
  if (const char* f = std::getenv("MILP_DEBUG_SOL_ORIG")) {
    // Debugging: a known optimal point of the user model (one value per column), followed through
    // presolve and restarts (MILP_DEBUG_SOL is in the columns of the searched problem instead).
    if (std::FILE* fp = std::fopen(f, "r")) {
      double v;
      while (std::fscanf(fp, "%lf", &v) == 1) opts.debug_point.push_back(v);
      std::fclose(fp);
    }
    if (static_cast<Index>(opts.debug_point.size()) != p.num_cols()) opts.debug_point.clear();
    // MILP_SCHED_PRED: a point of the model that one of its rows cuts off (every row is valid, so there is none).
    for (const SchedPredRow& row : sched.rows) {
      if (opts.debug_point.empty()) break;
      if (const long long s = schedule_row_slack(row, opts.debug_point); s < 0) {
        log.log(0, "DEBUG-SOL: a schedule row of job %s (t = %lld) cuts off the point by %lld\n",
                model.col_names[static_cast<size_t>(row.start)].c_str(), row.side, -s);
      }
    }
    if (!opts.debug_point.empty()) {
      if (source_units) source_units->to_scaled(opts.debug_point);
      shift.to_shifted(opts.debug_point);
      units.to_scaled(opts.debug_point, p);
      // MILP_DICUT: the same for every inequality it found, also those that did not become rows. They are in p's columns.
      double worst = -kInf;
      for (const DicutRow& row : dicut.all) {
        const double miss = row.rhs - row.activity(opts.debug_point.data());
        worst = std::max(worst, miss / std::max(1.0, row.rhs));
        if (miss > 1e-6 * std::max(1.0, row.rhs)) {
          log.log(0, "DEBUG-SOL: a dicut row (of node %d, right side %.10g) cuts off the point by %.3g\n",
                  static_cast<int>(row.sink), row.rhs, miss);
        }
      }
      if (!dicut.all.empty()) {
        log.log(1, "Dicut rows: the debug point against all %zu inequalities found: largest relative miss %.3g\n",
                dicut.all.size(), worst);
      }
      if (peak_column >= 0 && opts.debug_point[peak_column] < peak_bound - 1e-6) {
        log.log(0, "DEBUG-SOL: the debug point is cut off by the peak-load bound %.10g (its peak %.10g)\n", peak_bound,
                opts.debug_point[peak_column]);
      }
      for (const Index j : balance_fixed) {
        if (opts.debug_point[j] < 1.0 - 1e-6) {
          log.log(0, "DEBUG-SOL: the debug point has %.10g at the indicator %s that balance split fixed to 1\n",
                  opts.debug_point[j], model.col_names[static_cast<size_t>(j)].c_str());
        }
      }
      double bins = 0.0;
      for (const Index j : pattern_y) bins += opts.debug_point[j];
      if (bins < static_cast<double>(pattern_least) - 1e-6) {
        log.log(0, "DEBUG-SOL: the debug point has %.10g bins, the pattern bound asks for %lld\n", bins, pattern_least);
      }
    }
  }
  // User start: made feasible here (original columns), then followed through presolve as the first incumbent.
  std::vector<double> start_x;
  if (!start.empty()) {
    std::vector<double> given = start;
    if (static_cast<Index>(given.size()) == p.num_cols()) {
      shift.to_shifted(given);
      units.to_scaled(given, p);
    }
    // MILP_START_REPLAN: the caller's own linear model, in its own numbers, and once (no re-solve tries it again).
    const bool replan = own_solve && implications.empty() && !shift.active() && !fold.active() && !units.active() &&
                        start_replan_enabled();
    StartOutcome so = prepare_start(p, given, params, timer, t_answer_exact, replan, opts.work_stop);
    if (!so.replan.empty()) log.summary("%s\n", so.replan.c_str());
    log.summary("%s\n", so.message.c_str());
    start_x = std::move(so.x);  // a point of p, or none (SearchOptions::start_checked)
    opts.start = start_x;
  }
  MatrixLoan loan;
  // Folded or scaled, p.A is not the model's.
  if (!fold.active() && !units.active()) loan.p = &p, loan.source = &model.A;
  opts.stop_refused_ray = params.presolve && numeric_resolve_mode() == 2;  // resolve_numeric follows
  // The options of a search of p without presolve.
  auto plain_options = [&] {
    SearchOptions plain;
    plain.start = start_x;
    plain.start_checked = true;
    plain.on_incumbent = opts.on_incumbent;
    plain.take_offered = opts.take_offered;
    plain.on_trace = opts.on_trace;
    plain.work_stop = opts.work_stop;
    plain.heap_base = opts.heap_base;
    plain.soft_grid = opts.soft_grid;  // the same problem, in the model's columns
    plain.fold_fixed = opts.fold_fixed;
    plain.keep_root_basis = opts.keep_root_basis;
    plain.answer_exact = t_answer_exact && implications.empty();
    if (!params.presolve) {  // else the presolved search had it
      plain.candidate = opts.candidate;
      plain.candidate_objective = opts.candidate_objective;
      plain.candidate_origin = opts.candidate_origin;
      plain.group_lns = opts.group_lns;
    }
    return plain;
  };
  // With the schedule rows p is not read before the presolved solve has ended, so its matrix can go for that time; the
  // stronger problem keeps its own (the model's would lack the rows).
  auto run_presolved = [&] {
    if (!stronger) return solve_presolved(p, params, log, timer, &mr, opts, loan, own_rows);
    loan.drop();
    const bool done = solve_presolved(*stronger, params, log, timer, &mr, opts);
    loan.give_back();
    stronger.reset();
    if (mr.presolve.ran) mr.presolve.rows_before = p.num_rows(), mr.presolve.nnz_before = p.A.nnz();
    return done;
  };
  if (!params.presolve || !run_presolved()) {
    // A failed presolved solve may still leave a valid bound (postsolve failure).
    const double presolved_bound = params.presolve && is_finite(mr.bound) ? mr.bound : -kInf;
    const PresolveSummary presolved = mr.presolve;  // a presolve that gave up still ran
    mr = solve_without_presolve(p, params, log, timer, plain_options(), mr, false);
    mr.presolve = presolved;
    if (!(mr.has_solution && presolved_bound > mr.objective)) raise_bound(mr, presolved_bound);
  } else if (mr.status == Status::NumericalError) {
    mr = resolve_numeric(p, params, log, timer, plain_options(), std::move(mr));
  } else if ((mr.status == Status::Unbounded || mr.status == Status::InfeasibleOrUnbounded) &&
             unbounded_original_enabled()) {
    mr = judge_unbounded(p, params, log, timer, plain_options(), std::move(mr));
  } else if (mr.polish_refused > 0.0) {
    mr = resolve_polish_refusal(p, params, log, timer, plain_options(), std::move(mr));
  }
  if (peak_column >= 0) {
    // The proof holds whatever ended the searches, also before they had a bound of their own. A point within the
    // tolerances may lie below it.
    if (mr.status != Status::Infeasible && mr.status != Status::Unbounded && mr.status != Status::InfeasibleOrUnbounded) {
      raise_bound(mr, mr.has_solution ? std::min(peak_bound, mr.objective) : peak_bound);
    }
    p.col_lb[peak_column] = peak_column_lb;  // the duals are the model's
  }
  if (!balance_fixed.empty() || !balance_zeroed.empty()) {
    if (balance_bound > -kInf && mr.status != Status::Infeasible && mr.status != Status::Unbounded &&
        mr.status != Status::InfeasibleOrUnbounded) {
      raise_bound(mr, mr.has_solution ? std::min(balance_bound, mr.objective) : balance_bound);
    }
    for (const Index j : balance_fixed) p.col_lb[j] = 0.0;  // the duals are the model's
    for (const Index j : balance_zeroed) p.col_ub[j] = 1.0;
  }
  if (pattern_least > 0 && mr.status != Status::Infeasible && mr.status != Status::Unbounded &&
      mr.status != Status::InfeasibleOrUnbounded) {
    raise_bound(mr, mr.has_solution ? std::min(pattern_value, mr.objective) : pattern_value);
  }
  auto last_look = [&](std::vector<double>& point, bool offered) {
    // The start is feasible; the search may have lost it (presolve reductions can cut it off, and its
    // objective then only served as a cutoff). Nothing better found means it is the answer. The same for an offer.
    double so = p.objective(point);
    // MILP_INC_BELOW_BOUND (T-0419): a start below the proven bound is checked as the search checks its points. Only
    // tolerance-feasible, it lowered the answer and the bound beyond the optimum (T-0399's slack 1077002 #3871:
    // -0.00558, the optimum 0); the search's answer and bound stand then. Without an answer of the search the start
    // stays: its bound may come from the start's own cutoff.
    bool holds = true;
    if (mr.has_solution && so < mr.objective) {
      const double given = so;
      holds = below_bound_point_holds(p, params, log, timer, mr.bound, point, so);
      if (!holds) {
        log.summary("%s solution: objective %.10g is within the tolerance but below the proven bound %.10g; the "
                    "search's answer %.10g stands (MILP_INC_BELOW_BOUND)\n", offered ? "Offered" : "Start",
                    p.display_sense * given, p.display_sense * mr.bound, p.display_sense * mr.objective);
      }
    }
    if (holds && (!mr.has_solution || so < mr.objective)) {
      mr.has_solution = true;
      mr.objective = so;
      mr.x = point;
      if (mr.status == Status::Infeasible) {
        mr.status = Status::Optimal;
        mr.bound = so;
      } else if (mr.status == Status::InfeasibleOrUnbounded) {
        mr.status = Status::Unbounded;
      }
    }
    if (mr.status != Status::Unbounded) mr.bound = std::min(mr.bound, mr.objective);
  };
  if (opts.take_offered) {
    double key = kInf;
    std::vector<double> x;
    if (opts.take_offered(key, x) && (start_x.empty() || p.objective(x) < p.objective(start_x))) last_look(x, true);
  }
  if (!start_x.empty()) last_look(start_x, false);
  // params_in with what is left of the limits, for a solve again (the time is the timer's).
  auto remaining = [&] {
    SolverParams again = params_in;
    if (again.work_limit >= 0.0) {
      again.work_limit = std::max(0.0, again.work_limit - static_cast<double>(work::now() - work_start));
    }
    if (again.node_limit >= 0) again.node_limit = std::max(0LL, again.node_limit - mr.nodes);
    return again;
  };
  if (units.active()) {
    // Back to the user's units (the shift's columns). A value beyond its bound by the tolerance of the scaled column goes
    // to the bound, and the rows are judged again with it.
    const double scaled_viol = mr.has_solution ? p.max_violation(mr.x) : 0.0;
    units.undo(p);
    if (mr.has_solution) {
      const std::vector<double> searched = mr.x;
      units.to_model(mr.x);
      const double viol = p.max_violation(mr.x);
      bool holds = viol <= std::max(1e-6, scaled_viol);
      std::vector<double> known;  // a point of the model for the solve again
      if (!holds && column_units_mode() >= 2 && !interrupted()) {
        MipProblem q = p;
        units.apply(q);
        std::vector<double> y = fixed_integers_point(std::move(q), searched, params, timer, heap_base);
        if (!y.empty()) units.to_model(y);
        if (!y.empty() && p.max_violation(y) <= 1e-6) {
          const double worse = std::abs(p.objective(y) - p.objective(mr.x));
          holds = repair_holds(worse, p.display_sense * p.objective(mr.x), mr.status);
          if (holds) {
            log.log(1, "Column units: the point violates the model by %.3g (%.3g scaled); repaired, the objective moved by "
                       "%.3g\n", viol, scaled_viol, worse);
            mr.x = std::move(y);
          } else {
            shift.to_model(y);
            known = std::move(y);
          }
        }
      }
      if (!holds && !interrupted()) {
        // The unscaled problem may lose the optimum, which is why it was scaled. With a point that holds as its start it
        // cannot call the model infeasible or end above that point.
        log.log(1, "Column units: the point violates the model by %.3g (%.3g scaled); solved again without the scaling\n",
                viol, scaled_viol);
        count_column_unit_again();
        SolveResult s = solve_plain(model, implications, remaining(), known.empty() ? start : known, timer, log, reporter,
                                    tracer, allow_duals, source, allow_shift, false, allow_fold, source_units, grid, false,
                                    own_model);
        if (column_units_mode() >= 2) keep_scaled_bound(s, sense * mr.bound, model.sense == ObjSense::Maximize, log);
        return s;
      }
      // A value put on its bound may make the point better than the optimum the search proved; the Bound does not
      // exclude it.
      mr.bound = std::min(mr.bound, p.objective(mr.x));
    }
  }
  if (fold.active()) {
    const double folded_miss = mr.has_solution ? p.max_violation_exact(mr.x, 0.0) : 0.0;
    fold.undo(p, model.A);  // the rows as the shift left them
    restore_folded_values(fold, p, mr);
    const double miss = mr.has_solution ? p.max_violation_exact(mr.x, 0.0) : 0.0;
    // Two answers are compared with a solve of the problem with all its rows as they are, at what is left of the limits.
    // - A point that misses a row. The LPs moved a fixed column within the bound tolerance, and a row that was not
    //   folded needs that: no value of the column holds both (scaled_random 6832003 #5164, feasible only within the
    //   tolerance: 1.8e-5 at best with its integers and fixed column exact). The other solve may have a point that
    //   holds; it is taken if it misses by less. Or it has none: then that is the verdict, as with the switch off. The
    //   fold had let the column serve two rows with two values (scaled_random 6833003 #6200: 2.9e-6 at best).
    // - INFEASIBLE. A row with a continuous column folded could use that tolerance before: 58.6 x3 + 107 x5 = 2e9 is
    //   5.6e-6 off at x3's value and holds with x3 8.2e-8 from it (scaled_random 6833003 #9016). With integers folded
    //   the side is exact, but the row may hold within its tolerance only: 0.0041 x0 + 4 x1 = -2e9 is 1.1e-7 off with
    //   x0 at its bound, and what the fold leaves of it, 0.0041 x0 = -5.9, needs x0 2.8e-5 past the bound (6835003
    //   #375). A point that the other solve has is taken if every row holds it, also with the fixed integer columns at
    //   their values; so a point that only the rounding let through is not (by 1.07e-5 in case C's family).
    const bool misses = mr.status == Status::Optimal && miss > std::max(1e-6, folded_miss);
    const bool lost = mr.status == Status::Infeasible;
    if ((misses || lost) && !interrupted()) {
      if (misses) {
        log.log(1, "Fixed columns: the answer misses a row by %.3g with the folded columns back in it; solved again "
                "without folding them (MILP_FIXED_SIDE_EXACT)\n", miss);
      } else {
        log.log(1, "Fixed columns: infeasible with the folded columns at their values; solved again without folding "
                "them (MILP_FIXED_SIDE_EXACT)\n");
      }
      SolveResult s = solve_plain(model, implications, remaining(), start, timer, log, reporter, tracer, allow_duals,
                                  source, allow_shift, allow_units, false, source_units, grid, false,
                                  own_model);
      bool taken = misses && s.status == Status::Infeasible;
      if (s.has_solution) {
        std::vector<double> x = s.x;
        shift.to_shifted(x);
        const double other = p.max_violation_exact(x, 0.0);
        if (lost) {
          for (const Index c : fold.cols) {
            if (p.is_int[c]) x[c] = p.col_lb[c];
          }
          taken = std::max(other, p.max_violation_exact(x, 0.0)) <= 1e-6;
        } else {
          taken = other < miss;
        }
      }
      if (taken) {
        s.stats.nodes += mr.nodes;
        s.stats.lp_iterations += mr.lp_iterations;
        return s;
      }
    }
  }
  if (shift.active()) {
    // Back to the model's columns. x = s + x' rounds, so the rows are judged again; a point that only fails them
    // here is the shift's doing.
    const double shifted_viol = mr.has_solution ? p.max_violation(mr.x) : 0.0;
    shift.undo(p);
    if (mr.has_solution) {
      const double allowed = std::max(1e-6, shifted_viol);
      std::vector<double> x = mr.x;
      shift.to_model(x);
      double viol = p.max_violation(x);
      if (viol > allowed) {
        x = mr.x;
        shift.to_model(x, true);
        viol = p.max_violation(x);
      }
      mr.x = std::move(x);
      if (viol > allowed && !interrupted()) {
        log.log(1, "Objective shift: the point violates the model by %.3g (%.3g shifted); solved again without it\n",
                viol, shifted_viol);
        return solve_plain(model, implications, remaining(), start, timer, log, reporter, tracer, allow_duals, source,
                           false, allow_units, true, source_units, grid, false,
                           own_model);
      }
      // Rounded, the point may be better than the optimum the search proved (by up to half an ulp of its largest
      // term); the Bound does not exclude it.
      const double z = model.reported_objective(0, mr.x, model.objective_value(mr.x));
      mr.bound = std::min(mr.bound, sense * z);
    }
  }
  if (!source && band_ray_enabled()) judge_band_ray(p, params, log, timer, mr);
  if (unbounded_confirm_enabled()) confirm_unbounded(p, params, log, timer, mr);
  r.status = mr.status;
  r.has_solution = mr.has_solution;
  if (mr.has_solution) {
    r.x = std::move(mr.x);
    r.objective = model.objective_value(r.x);
  }
  // Internal bounds are for minimization; flip back for maximization.
  r.bound = sense * mr.bound;
  r.stats.time = timer.elapsed();
  r.stats.nodes = mr.nodes;
  r.stats.lp_iterations = mr.lp_iterations;
  r.stats.root_bound = sense * mr.root_bound;
  r.stats.restarts = mr.restarts;
  r.stats.tree_restarts = mr.tree_restarts;
  r.stats.presolve = mr.presolve;
  if (allow_duals && implications.empty() && r.has_solution && !interrupted()) {
    // A folded row's dual is the row's (MILP_FIXED_SIDE_EXACT): recovered on the model's rows, whose plain sums put the
    // LP's optimum elsewhere, the duals would not match the answer and be dropped.
    const bool refold = fold.active();
    if (refold) fold = fold_fixed_columns(p, Logger(0), false);
    units.apply(p);  // the LP of the duals meets the same tolerances; the duals come back in the model's units
    add_duals(p, units, params, timer, log, mr.root_basis ? &*mr.root_basis : nullptr, r);
    if (refold && r.has_duals) fold.complete_reduced_costs(p, model.A, r.row_dual, r.reduced_cost);
  }
  if (grid && mr.soft_grid) soft_grid_answer(model, params, *grid, mr, log, &r);
  return r;
}

// x with the values within the tolerance of zero that the logical constraints require to be zero (a semi-continuous
// column below its lower bound, SOS members outside the nonzero pattern) set to exactly 0.
std::vector<double> with_exact_zeros(const Model& model, const std::vector<double>& x) {
  constexpr double kSnap = 1e-5;
  std::vector<double> y = x;
  for (Index j = 0; j < model.num_cols(); ++j) {
    if (!is_semi_type(model.col_type[j]) || std::abs(y[j]) > kSnap) continue;
    if (y[j] < model.col_lb[j] || y[j] > model.col_ub[j]) y[j] = 0.0;
  }
  for (const SosConstraint& s : model.sos) {
    // Keep the largest member (SOS1) or the pair of neighbours with the largest values (SOS2).
    const size_t k = s.cols.size();
    std::vector<size_t> ord(k);
    for (size_t t = 0; t < k; ++t) ord[t] = t;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return s.weights[a] < s.weights[b]; });
    size_t keep = 0;
    double best = -1.0;
    const size_t span = s.type == 2 ? 2 : 1;
    for (size_t t = 0; t + span <= k; ++t) {
      double v = 0.0;
      for (size_t u = t; u < t + span; ++u) v = std::max(v, std::abs(y[s.cols[ord[u]]]));
      if (v > best) best = v, keep = t;
    }
    for (size_t t = 0; t < k; ++t) {
      const Index j = s.cols[ord[t]];
      if ((t < keep || t >= keep + span) && std::abs(y[j]) <= kSnap) y[j] = 0.0;
    }
  }
  return y;
}

// The same in x itself, if that does not make the point less feasible.
void snap_logical(const Model& model, std::vector<double>& x) {
  std::vector<double> y = with_exact_zeros(model, x);
  if (y != x && model.violation(y).max() <= std::max(1e-9, model.violation(x).max())) x = std::move(y);
}

SolveResult solve_quadratic(const Model& model, const SolverParams& params, const std::vector<double>& start,
                            const Timer& timer, const Logger& log, IncumbentTracer* tracer);
// solve_quadratic after its question for a direction of descent (MILP_QUAD_DESCENT). squares false: never by
// solve_square_milp, which solves its own continuous relaxation here (T-0742).
SolveResult quadratic_route(const Model& model, const SolverParams& params, const std::vector<double>& start,
                            const Timer& timer, const Logger& log, IncumbentTracer* tracer, bool squares = true);

// MILP_CONE_REST=1 (T-1367; the default since T-1422, 0: off): a row that is a second-order cone but for a constant H > 0
// on its larger side is not convex, and detect_cone takes it for the cone only where H is within 1e-12 of the row's side,
// as without the switch, and also within the rounding of its own sums. The first alone lets a whole 1 pass at a side of
// 1e12: x^2 <= (t - 1e6)^2 + 1 was solved as |x| <= t - 1e6, and a model in integers ended OPTIMAL 1 for 3. The second
// alone lets 20 pass at a side of 20 where both squares are shifted by 1e8. A refused row goes to the spatial search, as
// every row that is not convex.
bool cone_rest_enabled() {
  const char* e = std::getenv("MILP_CONE_REST");
  return !e || !*e || std::atoi(e) > 0;
}

// MILP_CONE_APEX_DUAL=1 (T-1375, off): which cone rows of a continuous model get the dual 0 because the optimum is at the
// cone's apex, where the row's gradient is 0 and no finite multiplier is right. Without the switch: the head is at most
// 1e-7 at the conic method's last point, and a method that stops at 6.7e-7 gives z0 / (2 head) = 7e5. With it also: the
// cone goes to its apex by its last steps (ConicResult::cone_to_apex). A limit on the head, or on the cone's value or its
// dual at the last point alone, does not do: each takes some cones on their surface for ones at the apex, or changes with
// the objective's scale.
bool cone_apex_dual_enabled() {
  const char* e = std::getenv("MILP_CONE_APEX_DUAL");
  return e && std::atoi(e) > 0;
}

// Convex quadratic rows (and with them, or with MILP_MIQP_OA=1, a convex quadratic objective as the epigraph row
// 1/2 x' Q x - eta <= 0): solved by outer approximation in the MILP search (MipProblem::quad_rows, gradient cuts in
// cuts/quad_oa.cpp), without presolve, symmetry handling or restarts, none of which knows the quadratic rows.
// A quadratic row whose quadratic part is not convex but which is a second-order cone over its columns' bounds
// (QuadRow::cone). In the row's <= direction, after completing the squares of the positive diagonal terms,
//   sum_k c_k (x_k + d_k)^2 + gamma <= c_t (t - s)^2   with t - s of one sign over t's bounds (a cone or, gamma > 0,
//                                                       one sheet of a hyperboloid), or
//   sum_k c_k (x_k + d_k)^2 + gamma <= c u v           with u, v >= 0 (rotated: c u v = c/4 ((u + v)^2 - (u - v)^2)),
// where c_k, c_t, c > 0, gamma >= 0, and no other linear terms. Fills the cone form and returns true, else false.
bool detect_cone(QuadRow& q, const std::vector<double>& lb, const std::vector<double>& ub) {
  const double dir = is_finite(q.hi) ? 1.0 : -1.0;
  const double side = dir * (dir > 0 ? q.hi : q.lo);
  std::map<std::pair<Index, Index>, double> mono;
  for (size_t k = 0; k < q.qc.size(); ++k) mono[{q.qi[k], q.qj[k]}] += dir * q.qc[k];
  std::map<Index, double> lin;
  for (size_t k = 0; k < q.idx.size(); ++k) lin[q.idx[k]] += dir * q.val[k];
  std::vector<std::pair<Index, double>> pos;
  Index t = -1, u = -1, v = -1;
  double ct = 0.0, cuv = 0.0;
  for (const auto& [key, c] : mono) {
    if (c == 0.0) continue;
    if (key.first == key.second) {
      if (c > 0.0) {
        pos.emplace_back(key.first, c);
      } else {
        if (t >= 0) return false;
        t = key.first, ct = -c;
      }
    } else {
      if (c > 0.0 || u >= 0) return false;
      u = key.first, v = key.second, cuv = -c;
    }
  }
  if ((t >= 0) == (u >= 0)) return false;  // exactly one negative square or one negative product
  double H = side;                           // sum c_k (x_k + d_k)^2 - (the cone's right side) <= H
  std::vector<std::vector<std::pair<Index, double>>> a;
  std::vector<double> b;
  for (const auto& [j, c] : pos) {
    if (j == u || j == v) return false;
    double bj = 0.0;
    if (auto it = lin.find(j); it != lin.end()) bj = it->second, lin.erase(it);
    H += bj * bj / (4.0 * c);
    a.push_back({{j, std::sqrt(c)}});
    b.push_back(std::sqrt(c) * bj / (2.0 * c));
  }
  std::vector<std::pair<Index, double>> h;
  double h0 = 0.0;
  if (t >= 0) {
    double bt = 0.0;
    if (auto it = lin.find(t); it != lin.end()) bt = it->second, lin.erase(it);
    const double sh = bt / (2.0 * ct), w = std::sqrt(ct);  // -c_t t^2 + b_t t = -c_t (t - sh)^2 + b_t^2 / (4 c_t)
    H -= bt * bt / (4.0 * ct);
    if (lb[t] >= sh) {
      h = {{t, w}}, h0 = -w * sh;
    } else if (ub[t] <= sh) {
      h = {{t, -w}}, h0 = w * sh;
    } else {
      return false;
    }
  } else {
    if (!(lb[u] >= 0.0 && lb[v] >= 0.0)) return false;
    const double w = 0.5 * std::sqrt(cuv);
    a.push_back({{u, w}, {v, -w}});
    b.push_back(0.0);
    h = {{u, w}, {v, w}};
  }
  for (const auto& [j, c] : lin) {
    if (c != 0.0) return false;
  }
  // H is a difference of completed squares: its rounding (1e-4 where they are 1e12).
  double squares = h0 * h0, rounding = 0.0;
  for (const double s : b) squares += s * s;
  if (squares > 0.0) {
    rounding = 2.0 * static_cast<double>(b.size() + 3) * std::numeric_limits<double>::epsilon() * (std::abs(side) + squares);
  }
  // Sum of squares <= (rhs)^2 + H, H > 0: not convex. The switch only ever refuses more.
  if (H > 1e-12 * std::max(1.0, std::abs(side)) || (cone_rest_enabled() && H > rounding)) return false;
  q.cone = true;
  q.cone_a = std::move(a);
  q.cone_b = std::move(b);
  q.cone_h = std::move(h);
  q.cone_h0 = h0;
  // The rounding taken for gamma keeps every point 1e-2 away from the apex: cone_slack is how much of gamma may be that
  // rounding. MILP_CONIC_INFEAS's proof pays for it, and after a refused claim the method runs once with gamma lowered by it
  // (lower_cone_constants); gamma itself is the row's.
  q.cone_gamma = std::max(0.0, -H);
  q.cone_slack = std::max(0.0, q.cone_gamma + H + rounding);
  return true;
}

// MILP_CONIC_INFEAS, after a refused claim: every cone's constant lowered by the rounding it may hold (detect_cone), which
// stops being slack. The cones then hold every point of their rows, and the method's point may miss a row by that rounding
// (the default's cones keep such points out: on them the method's claim was refused). False when no cone changes.
bool lower_cone_constants(MipProblem& p) {
  bool any = false;
  for (QuadRow& q : p.quad_rows) {
    if (!q.cone || !(q.cone_gamma > 0.0) || !(q.cone_slack > 0.0)) continue;
    const double g = std::max(0.0, q.cone_gamma - q.cone_slack);
    q.cone_slack = std::max(0.0, q.cone_slack - q.cone_gamma);
    q.cone_gamma = g;
    any = true;
  }
  return any;
}

// Products of binaries linearized exactly: a product of two binaries becomes a column y in [0, 1] with
// y >= x_i + x_j - 1, y <= x_i, y <= x_j; a product of a binary x and a column z in [l, u] (finite; with_bounded) a
// column y with l x <= y <= u x, z - u (1 - x) <= y <= z - l (1 - x); a binary square becomes x_i; a term with a fixed
// column becomes linear (or a constant). Only the side a product needs is written: in a row with a finite upper side
// (or a minimized objective) a positive coefficient needs y >= x_i x_j only (the lower rows), a negative one
// y <= x_i x_j; a ranged row both. A quadratic row qualifies when every term is of these kinds; it then leaves
// the outer approximation as a linear row of the MILP, whose propagation and cuts are much stronger on such rows than
// tangents of the convex function (QPLIB_10010, a quadratic knapsack over 262 binaries: the OA search 2.3% gap at
// 60 s, its bound stuck at the root's; linearized OPTIMAL in 10 s), and a nonconvex one becomes solvable. The
// objective's Q likewise when `objective` and every term qualifies. At most max_products new columns (QPLIB_10007's
// row has 9.5 million terms).
// MILP_QUAD_INT_SLACK (T-0864): not with a factor z beyond +-1e8. With x = 1 the rows above hold y to z only through
// u (1 - x), and their activities' rounding (MILP_INT_SLACK's allowance, 8 eps (|y| + |z| + u)) is beyond the tolerance
// from u = 2e8 on: a point with z = 4.925 passed beside y = 4.5e-2 at u = 1e16. Such a product stays one, and the search
// judges its row with x folded in (quad_fold.hpp).
struct BinaryProducts {
  const Model& m;
  bool with_bounded;
  double widest = quad_int_slack_enabled() ? 1e8 : kInf;
  bool fixed(Index j) const { return m.col_lb[j] == m.col_ub[j]; }
  bool binary(Index j) const {
    return (m.col_type[j] == VarType::Integer || m.col_type[j] == VarType::Binary) && m.col_lb[j] >= 0.0 &&
           m.col_ub[j] <= 1.0;
  }
  bool bounded(Index j) const {
    return with_bounded && is_finite(m.col_lb[j]) && is_finite(m.col_ub[j]) && m.col_lb[j] >= -widest &&
           m.col_ub[j] <= widest;
  }
  bool linearizable(Index a, Index b) const {
    if (fixed(a) || fixed(b)) return true;
    if (a == b) return binary(a);
    return (binary(a) && (binary(b) || bounded(b))) || (binary(b) && bounded(a));
  }
  // Every term of the objective's Q qualifies.
  bool objective_linearizable() const {
    for (size_t k = 0; k < m.q_val.size(); ++k) {
      if (m.q_val[k] != 0.0 && !linearizable(m.q_row[k], m.q_col[k])) return false;
    }
    return !m.q_val.empty();
  }
};

// The linearization of `in` into m (a copy of in with the new columns and rows appended; m is left alone when nothing
// qualifies). Returns the number of quadratic rows linearized (+ 1 when the objective was), 0 if none; products lists
// the new columns' (i, j).
Index linearize_binary_products(const Model& in, Model& m, size_t max_products, bool with_bounded, bool objective,
                                std::vector<std::pair<Index, Index>>* products) {
  const BinaryProducts bp{in, with_bounded};
  objective = objective && bp.objective_linearizable();
  if (in.qr_val.empty() && !objective) return 0;
  const Index n = in.num_cols(), nr = in.num_rows();
  std::vector<char> eligible(static_cast<size_t>(nr), 0);
  for (size_t k = 0; k < in.qr_val.size(); ++k) eligible[in.qr_row[k]] = 1;
  for (size_t k = 0; k < in.qr_val.size(); ++k) {
    if (!bp.linearizable(in.qr_i[k], in.qr_j[k])) eligible[in.qr_row[k]] = 0;
  }
  std::map<std::pair<Index, Index>, Index> prod;  // (i, j), i > j -> new column
  auto key = [](Index a, Index b) { return std::make_pair(std::max(a, b), std::min(a, b)); };
  auto product = [&](Index a, Index b) { return a != b && !bp.fixed(a) && !bp.fixed(b); };
  for (size_t k = 0; k < in.qr_val.size() && prod.size() <= max_products; ++k) {
    const Index a = in.qr_i[k], b = in.qr_j[k];
    if (eligible[in.qr_row[k]] && product(a, b)) prod.emplace(key(a, b), -1);
  }
  if (objective) {
    for (size_t k = 0; k < in.q_val.size() && prod.size() <= max_products; ++k) {
      if (in.q_val[k] != 0.0 && product(in.q_row[k], in.q_col[k])) prod.emplace(key(in.q_row[k], in.q_col[k]), -1);
    }
  }
  Index done = objective ? 1 : 0;
  for (Index i = 0; i < nr; ++i) done += eligible[i];
  if (done == 0 || prod.size() > max_products) return 0;
  m = in;
  // Triplets of A plus the linearized terms, the new columns and their rows.
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j) {
    for (Index k = m.A.begin(j); k < m.A.end(j); ++k) J.push_back(j), I.push_back(m.A.index[k]), V.push_back(m.A.value[k]);
  }
  // The sides each product needs: bit 1 y >= x_i x_j (y pushed down), bit 2 y <= x_i x_j.
  std::vector<char> need(prod.size(), 0);
  Index col = n;
  for (auto& [ab, c] : prod) {
    c = col++;
    const auto [a, b] = ab;
    const Index z = bp.binary(b) ? a : b;  // the other column of a binary-bounded product
    m.col_names.push_back("_y" + std::to_string(a) + "_" + std::to_string(b));
    m.obj.push_back(0.0);
    m.col_lb.push_back(std::min(0.0, m.col_lb[z]));
    m.col_ub.push_back(std::max(0.0, m.col_ub[z]));
    m.col_type.push_back(VarType::Continuous);
  }
  std::vector<Index> qr, qi, qj;
  std::vector<double> qv;
  for (size_t k = 0; k < m.qr_val.size(); ++k) {
    const Index row = m.qr_row[k], a = m.qr_i[k], b = m.qr_j[k];
    const double c = m.qr_val[k];
    if (!eligible[row]) {
      qr.push_back(row), qi.push_back(a), qj.push_back(b), qv.push_back(c);
      continue;
    }
    if (bp.fixed(a) && bp.fixed(b)) {
      const double v = c * m.col_lb[a] * m.col_lb[b];
      if (is_finite(m.row_lb[row])) m.row_lb[row] -= v;
      if (is_finite(m.row_ub[row])) m.row_ub[row] -= v;
    } else if (bp.fixed(a) || bp.fixed(b)) {
      const Index other = bp.fixed(a) ? b : a;
      J.push_back(other), I.push_back(row), V.push_back(c * m.col_lb[bp.fixed(a) ? a : b]);
    } else if (a == b) {
      J.push_back(a), I.push_back(row), V.push_back(c);
    } else {
      const Index y = prod.at(key(a, b));
      J.push_back(y), I.push_back(row), V.push_back(c);
      if (is_finite(m.row_ub[row])) need[y - n] |= c > 0 ? 1 : 2;
      if (is_finite(m.row_lb[row])) need[y - n] |= c > 0 ? 2 : 1;
    }
  }
  if (objective) {
    // 1/2 Q_jj x_j^2 and Q_ij x_i x_j (i > j).
    for (size_t k = 0; k < m.q_val.size(); ++k) {
      const Index a = m.q_row[k], b = m.q_col[k];
      const double c = a == b ? 0.5 * m.q_val[k] : m.q_val[k];
      if (bp.fixed(a) && bp.fixed(b)) m.obj_offset += c * m.col_lb[a] * m.col_lb[b];
      else if (bp.fixed(a) || bp.fixed(b)) m.obj[bp.fixed(a) ? b : a] += c * m.col_lb[bp.fixed(a) ? a : b];
      else if (a == b) m.obj[a] += c;
      else {
        const Index y = prod.at(key(a, b));
        m.obj[y] += c;
        need[y - n] |= (m.sense == ObjSense::Maximize ? -c : c) > 0 ? 1 : 2;
      }
    }
    m.q_row.clear(), m.q_col.clear(), m.q_val.clear();
  }
  Index row = nr;
  auto add_row = [&](const std::string& name, double lo, double hi, std::initializer_list<std::pair<Index, double>> t) {
    m.row_names.push_back(name);
    m.row_lb.push_back(lo), m.row_ub.push_back(hi);
    for (const auto& [j, v] : t) {
      if (v != 0.0) J.push_back(j), I.push_back(row), V.push_back(v);
    }
    ++row;
  };
  for (const auto& [ab, c] : prod) {
    const auto [a, b] = ab;
    const std::string tag = std::to_string(a) + "_" + std::to_string(b);
    const bool lo = need[c - n] & 1, hi = need[c - n] & 2;
    if (bp.binary(a) && bp.binary(b)) {
      // y - x_a - x_b >= -1 (y >= 0 by its bound); y - x_a <= 0, y - x_b <= 0
      if (lo) add_row("_mc" + tag, -1.0, kInf, {{c, 1.0}, {a, -1.0}, {b, -1.0}});
      if (hi) add_row("_ma" + tag, -kInf, 0.0, {{c, 1.0}, {a, -1.0}});
      if (hi) add_row("_mb" + tag, -kInf, 0.0, {{c, 1.0}, {b, -1.0}});
    } else {
      // y = x z, x binary, z in [l, u]: y - l x >= 0, y - z - u x >= -u; y - u x <= 0, y - z - l x <= -l
      const Index x = bp.binary(b) ? b : a, z = bp.binary(b) ? a : b;
      const double l = m.col_lb[z], u = m.col_ub[z];
      if (lo) add_row("_ml" + tag, 0.0, kInf, {{c, 1.0}, {x, -l}});
      if (lo) add_row("_mz" + tag, -u, kInf, {{c, 1.0}, {z, -1.0}, {x, -u}});
      if (hi) add_row("_mu" + tag, -kInf, 0.0, {{c, 1.0}, {x, -u}});
      if (hi) add_row("_mw" + tag, -kInf, -l, {{c, 1.0}, {z, -1.0}, {x, -l}});
    }
  }
  m.A = SparseMatrix::from_triplets(col, row, J, I, V);
  m.qr_row.swap(qr), m.qr_i.swap(qi), m.qr_j.swap(qj), m.qr_val.swap(qv);
  if (products) {
    products->clear();
    for (const auto& kv : prod) products->push_back(kv.first);
  }
  return done;
}

// The linearization's switches: MILP_QBIN_LINEARIZE (0: off; else at most that many product columns, default
// 200000), MILP_QBIN_CONT=0 (binary-bounded products stay quadratic), MILP_QBIN_OBJ (0: objectives stay quadratic;
// 1, the default: a nonconvex objective is linearized; 2: every qualifying objective).
struct LinearizeOptions {
  size_t max_products = 200000;
  bool bounded = true;
  int objective = 1;
  LinearizeOptions() {
    if (const char* e = std::getenv("MILP_QBIN_LINEARIZE")) max_products = static_cast<size_t>(std::max(0.0, std::atof(e)));
    if (const char* e = std::getenv("MILP_QBIN_CONT")) bounded = *e != '0';
    if (const char* e = std::getenv("MILP_QBIN_OBJ")) objective = std::atoi(e);
  }
};

// Whether the objective of `model` is to be linearized (MILP_QBIN_OBJ): every term qualifies and, by default, the
// objective is not convex (convex ones keep the MIQP routes).
bool linearize_objective(const Model& model, const LinearizeOptions& o) {
  if (o.objective <= 0 || !model.has_quadratic() || !BinaryProducts{model, o.bounded}.objective_linearizable()) {
    return false;
  }
  if (o.objective >= 2) return true;
  SparseMatrix Q = model.q_lower();
  if (model.sense == ObjSense::Maximize) {
    for (double& v : Q.value) v = -v;
  }
  return !check_convexity(Q).convex;
}

// Solves `model` through its linearization when one applies (nullopt: none did): `inner` solves the linearized model
// (still quadratic or not), the solution is cut back to the model's columns.
template <class Inner>
std::optional<SolveResult> solve_linearized(const Model& model, bool objective, const std::vector<double>& start,
                                            const Logger& log, Inner&& inner) {
  static const LinearizeOptions opts;
  if (opts.max_products == 0 || model.has_logical()) return std::nullopt;
  Model lm;
  std::vector<std::pair<Index, Index>> products;
  const Index done = linearize_binary_products(model, lm, opts.max_products, opts.bounded, objective, &products);
  if (done == 0) return std::nullopt;
  const bool obj_done = model.has_quadratic() && !lm.has_quadratic();
  log.summary("Products of binaries: %d quadratic rows%s linearized exactly (%zu product columns)\n",
              done - (obj_done ? 1 : 0), obj_done ? " and the objective" : "", products.size());
  std::vector<double> st;
  if (!start.empty() && static_cast<Index>(start.size()) == model.num_cols()) {
    st = start;
    for (const auto& [a, b] : products) st.push_back(start[a] * start[b]);
  }
  SolveResult r = inner(lm, st);
  if (r.has_solution) {
    r.x.resize(static_cast<size_t>(model.num_cols()));
    r.objective = model.objective_value(r.x);
  }
  if (r.has_duals) {
    r.row_dual.resize(static_cast<size_t>(model.num_rows()));
    r.reduced_cost.resize(static_cast<size_t>(model.num_cols()));
  }
  return r;
}

size_t quad_row_bounds(const Model& model, std::vector<double>& lo, std::vector<double>& hi);

SolveResult solve_oa_core(const Model& model, const SolverParams& params_in, const std::vector<double>& start,
                          const Timer& timer, const Logger& log, IncumbentTracer* tracer,
                          const std::vector<Bilinear>* products = nullptr,
                          const std::vector<MipProblem::LiftedRow>* lifted = nullptr, bool exact_products = false);

// A model found not convex: an error, unless spatial branch-and-bound takes it from there (solve_model sets the flag
// for the calling thread; the reason then goes to the debug log only).
thread_local bool t_spatial_next = false;
thread_local int t_spatial_fix_depth = 0;  // inside solve_spatial's fix-and-solve heuristic: no nesting
// MILP_QUAD_FIX_WORK=2, 3: that heuristic's budget in Work where a deterministic solve has no work limit. A constant, as
// the time limit may not decide it: about a fifth of a minute.
constexpr long long kFixSolveWork = 12'000'000'000;
std::atomic<long long> g_fix_solve_runs{0}, g_fix_solve_work{0}, g_fix_solve_solves{0}, g_fix_solve_points{0},
    g_fix_solve_first{0}, g_fix_solve_budget{0};  // FixSolveCounts
thread_local int t_spatial_depth = 0;  // inside solve_spatial: the point is corrected at its end (MILP_QC_POINT), not in its parts
void log_nonconvex(const Logger& log, const std::string& msg) {
  if (t_spatial_next) log.log(2, "Not convex: %s\n", msg.c_str());
  else log.log(1, "ERROR: %s\n", msg.c_str());
}

// MILP_OA_SIDE_EXACT (T-0973; 3 by default since T-1422, 2 since T-1389, 1 since T-1317, 0: off; read per call): the
// tangents of every quadratic row that is no cone have their side summed without rounding error and rounded up
// (QuadRow::exact_side), as the objective's epigraph row has with MILP_OA_EXACT. The side is g x - f(x) + the row's side,
// whose first two terms are about w x^2: far from 0 their plain difference is off by more than a small row side, the
// tangents cut feasible points off, and the first LP was infeasible. With them (T-1302) the search measures these rows by
// their exact miss relative to the side (QuadRow::exact_miss), and the conic relaxation of a continuous model runs again
// around a point of its own that misses a row, or where it stopped without one (recentred_conic). A search that ends
// without a point moves the LP point nearest to the rows onto them (MipResult::missed_x, bring_back_quad_point).
// 2 (T-1326): the same, and every proof that a conic claim of infeasibility holds on the model's rows (of those runs, of
// MILP_CONIC_INFEAS, MILP_OA_PROOF and MILP_QUAD_RAY_POINT, at the nodes and in sub-MIPs) has a bound on its work, and with
// it on its memory, that grows with the rows' entries (ProofWork; at 1 a chain of 4,097 columns took 200 LPs and a matrix of
// its columns squared: 3 s and 0.8 GB); the search's rounds of tangents end once it is solved, and its final polish has a
// work limit in deterministic mode too (SearchOptions::oa_bounded). No answer of 2 is of another kind than 1's: INFEASIBLE
// needs the same proof (one that ends sooner is open, as one that fails is), a point is judged by the same measure, and a
// polish that stops leaves the point as it was accepted. 2 may come to an answer where 1 ran into the time limit, or where
// 1's tests of convexity ran out of work (a bounded proof's take less: they keep to a row's entries).
// 3 (T-1360): 2, and where the model is refused the conic form (mostly for a row with cross terms and more than about
// 2,080 columns, unless MILP_CONIC_SPARSE is on; conic_relaxation has the other reasons), which leaves it to the tangents
// alone, each run of rounds of tangents in the search ends once it has taken the work of such a proof (QuadRow::no_conic,
// Search::oa_round_work_). Without a point the exact tangents go on for all 200 rounds, and again in each LP with the
// integers fixed that follows them: eight chains of 16,385 columns took 9 to over 30 s and 1.0 to 1.7 GB at 2, and take 0.7
// to 1.8 s and 0.1 to 0.6 GB at 3. The stop claims nothing: such a chain ends NUMERIC. Each run has its own bound, so a
// search with many nodes can still reach the time limit.
int oa_side_exact_level() {
  const char* e = std::getenv("MILP_OA_SIDE_EXACT");
  return !e || !*e ? 3 : std::atoi(e);
}
bool oa_side_exact_enabled() { return oa_side_exact_level() > 0; }
ProofWork oa_side_exact_proof() { return oa_side_exact_level() > 1 ? kFullProof : ProofWork{}; }

// What the outer approximation and the MIQP search take as convex. With MILP_NEAR_CONVEX=0 (near_convex.hpp) also a form
// that is so only with a raised diagonal, whose tangents and node bounds are then not valid. Else such a form has been
// rewritten before (solve_near_convex); one that a presolve's rounding brings back is refused here.
bool taken_as_convex(const ConvexityResult& cv) { return cv.convex && !(cv.perturbed && near_convex_enabled()); }

// The quadratic rows of `model` as the search's QuadRows (their linear parts, terms and sides; `quad` flags the
// rows), each checked for convexity or recognized as a cone (detect_cone). False, with the reason, if one is neither.
bool build_quad_rows(const Model& model, std::vector<char>& quad, std::vector<QuadRow>& rows, size_t& cones,
                     std::string& why, std::vector<char>* bad = nullptr) {
  if (bad) bad->assign(static_cast<size_t>(model.num_rows()), 0);
  const Index n = model.num_cols(), m = model.num_rows();
  quad.assign(static_cast<size_t>(m), 0);
  for (size_t k = 0; k < model.qr_val.size(); ++k) {
    if (model.qr_val[k] != 0.0) quad[model.qr_row[k]] = 1;
  }
  const SparseMatrix At = model.A.transpose();
  std::vector<Index> slot(static_cast<size_t>(m), -1);
  const bool exact_side = oa_side_exact_enabled();
  for (Index i = 0; i < m; ++i) {
    if (!quad[i]) continue;
    slot[i] = static_cast<Index>(rows.size());
    QuadRow q;
    q.exact_side = q.exact_miss = exact_side;
    q.lo = model.row_lb[i];
    q.hi = model.row_ub[i];
    for (Index k = At.begin(i); k < At.end(i); ++k) q.idx.push_back(At.index[k]), q.val.push_back(At.value[k]);
    rows.push_back(std::move(q));
  }
  for (size_t k = 0; k < model.qr_val.size(); ++k) {
    const Index s = slot[model.qr_row[k]];
    if (s < 0 || model.qr_val[k] == 0.0) continue;
    rows[s].qi.push_back(model.qr_i[k]);
    rows[s].qj.push_back(model.qr_j[k]);
    rows[s].qc.push_back(model.qr_val[k]);
  }
  // Convexity: the Hessian of each row (2c on the diagonal, c off it, as 1/2 x' H x) PSD towards a finite upper side,
  // NSD towards a finite lower side; a quadratic row with both sides finite is not convex.
  std::vector<Index> row_of;  // model row of rows[s]
  for (Index i = 0; i < m; ++i) {
    if (quad[i]) row_of.push_back(i);
  }
  bool all_convex = true;
  cones = 0;
  for (size_t s = 0; s < rows.size(); ++s) {
    // With `bad`: every row is judged and the rows that are not convex are marked; without: the first one ends it.
    auto nonconvex = [&](const std::string& msg) {
      if (all_convex) why = msg;
      all_convex = false;
      if (bad) (*bad)[row_of[s]] = 1;
      return bad != nullptr;
    };
    QuadRow& q = rows[s];
    if (is_finite(q.lo) && is_finite(q.hi)) {
      if (nonconvex("a quadratic constraint with two finite sides is not convex")) continue;
      return false;
    }
    const double dir = is_finite(q.hi) ? 1.0 : -1.0;
    std::vector<Index> I, J;
    std::vector<double> V;
    for (size_t k = 0; k < q.qc.size(); ++k) {
      J.push_back(q.qj[k]), I.push_back(q.qi[k]), V.push_back(dir * (q.qi[k] == q.qj[k] ? 2.0 : 1.0) * q.qc[k]);
    }
    const ConvexityResult cv = check_convexity(SparseMatrix::from_triplets(n, n, J, I, V));
    if (taken_as_convex(cv)) continue;
    if (!detect_cone(q, model.col_lb, model.col_ub)) {
      if (nonconvex("quadratic constraint not convex: " + cv.message)) continue;
      return false;
    }
    ++cones;
  }
  return all_convex;
}

SolveResult solve_oa_presolved(const Model& model, const SolverParams& params_in, const std::vector<double>& start,
                               const Timer& timer, const Logger& log, IncumbentTracer* tracer);

// MILP_QUAD_PRESOLVE (default 1; 0: off): mixed-integer models with quadratic rows go through quad_presolve
// (solver/quad_presolve.hpp) first. Its model has the same columns, so the solution needs only its alias
// columns recomputed; it is then checked against the model itself, and a point that fails (or a presolved
// model that is not convex where the model may be) sends the model through the search as it is.
SolveResult solve_oa_search(const Model& model, const SolverParams& params_in, const std::vector<double>& start,
                            const Timer& timer, const Logger& log, IncumbentTracer* tracer) {
  static const bool on = [] {
    const char* e = std::getenv("MILP_QUAD_PRESOLVE");
    return !(e && *e == '0');
  }();
  if (on && model.has_quadratic_rows() && model.num_integers() > 0 && !model.has_logical()) {
    Model pm;
    const QuadPresolve ps = quad_presolve(model, pm);
    if (ps.changed()) {
      log.log(1, "Quadratic presolve: %zu alias members replaced, %d fixed terms folded, %d perspective cones, %d bounds"
              " tightened\n", ps.aliases.size(), ps.fixed_terms, ps.perspective, ps.bounds);
      SolveResult r = solve_oa_presolved(pm, params_in, start, timer, log, tracer);
      bool ok = r.status != Status::NonConvex;
      if (ok && r.has_solution) {
        // The model's own rows by the search's measure (QuadRow::violation: a cone by its norm form, absolute
        // where it has no constants; a rewritten row can be a convex quadratic judged relative to its terms),
        // and its raw forms no worse than the presolved model's.
        const double pviol = pm.violation(r.x).max();
        ps.restore(r.x);
        double viol = model.violation(r.x).max();
        ok = viol <= std::max(1e-6, 2.0 * pviol + 1e-9);
        std::vector<char> oquad;
        std::vector<QuadRow> orows;
        size_t ocones = 0;
        std::string why;
        if (ok && build_quad_rows(model, oquad, orows, ocones, why)) {
          for (const QuadRow& q : orows) viol = std::max(viol, q.violation(r.x.data()));
          for (const QuadRow& q : orows) ok = ok && q.violation(r.x.data()) <= 1e-6;
        }
        if (!ok) log.log(1, "Quadratic presolve: its solution violates the model by %.3g; solving without it\n", viol);
        r.objective = model.objective_value(r.x);
      }
      if (ok) return r;
    }
  }
  return solve_oa_presolved(model, params_in, start, timer, log, tracer);
}

// A model with quadratic constraints, or a quadratic objective by its epigraph: the search above, and its point brought
// onto the quadratic rows where it misses them (MILP_QC_POINT, 0: off; quad_point.hpp).
SolveResult solve_oa(const Model& model, const SolverParams& params, const std::vector<double>& start, const Timer& timer,
                     const Logger& log, IncumbentTracer* tracer) {
  SolveResult r = solve_oa_search(model, params, start, timer, log, tracer);
  if (t_spatial_depth == 0) settle_quad_point(model, params, r, timer, log);
  return r;
}

SolveResult solve_oa_presolved(const Model& model, const SolverParams& params_in, const std::vector<double>& start,
                               const Timer& timer, const Logger& log, IncumbentTracer* tracer) {
  static const LinearizeOptions opts;
  if (!model.has_quadratic_rows() && !model.has_quadratic()) {  // every quadratic row became linear in the presolve
    return solve_plain(model, {}, params_in, start, timer, log, nullptr, tracer, true);
  }
  const auto lr = solve_linearized(model, linearize_objective(model, opts), start, log,
                                   [&](const Model& lm, const std::vector<double>& st) {
                                     if (lm.has_quadratic_rows()) return solve_oa_core(lm, params_in, st, timer, log, tracer);
                                     if (lm.has_quadratic()) return solve_quadratic(lm, params_in, st, timer, log, tracer);
                                     return solve_plain(lm, {}, params_in, st, timer, log, nullptr, tracer, true, &model);
                                   });
  if (lr) return *lr;
  return solve_oa_core(model, params_in, start, timer, log, tracer);
}

// MILP_OA_EXACT (T-0788): a quadratic objective's epigraph row in the outer approximation is summed without rounding
// error, every point the search takes has the objective of its own columns, and an answer whose gap is open is not
// OPTIMAL (QuadRow::exact, SolveResult::oa_exact). The default on every route that ends here since T-0792: MILP_MIQP_OA=1,
// race_miqp, the fallback of a root that the barrier cannot solve, quadratic rows beside a quadratic objective. 0: off.
bool oa_exact_enabled() {
  const char* e = std::getenv("MILP_OA_EXACT");
  return !(e && *e == '0');
}

// MILP_SPATIAL_GAP (T-0863; 1 by default since T-0883, 0: off): the nonconvex route's status follows its proven gap.
// The search values a point at its product columns, each allowed 1e-6 of max(1, |x y|) off its factors' product; the
// answer's objective is then recomputed from the factors, and where the products' terms are large and cancel it moved
// away from the bound the search had closed on: OPTIMAL with "the gap reached is ... above the requested" (T-0798's 511
// boxes: 47 at gap 1e-4, 155 at 1e-6, wrong answers among them). With the switch, a gap still open by the quadratic
// route's measure (T-0798's ruling 4: at most max(requested gap, 1e-6) times max(1, |objective|), or the absolute gap)
// sends the model to a second search that values every point at its recomputed products (MipProblem::exact_products)
// and splits the product whose error weighs most in the objective, from the first search's point, for at most
// kSpatialGapNodes nodes (and the time left). The answer is the better point of the two and the better bound that the
// point does not beat by more than the measure (a bound so beaten is disproved); OPTIMAL if their gap is within, else
// TIME_LIMIT at the time limit, NODE_LIMIT at the user's node limit and NUMERIC otherwise, with the proven gap printed
// (SolveResult::gap_ruled).
bool spatial_gap_enabled() {
  const char* e = std::getenv("MILP_SPATIAL_GAP");
  return !(e && *e == '0');
}
constexpr double kSpatialGapTol = 1e-6;         // the least gap OPTIMAL needs (relative to max(1, |objective|))
constexpr long long kSpatialGapNodes = 100000;  // the second search's nodes at most

// MILP_SPATIAL_POINT=1 (T-0881; 0 by default; read per call): the nonconvex route's check of its point (verify in
// solve_spatial) by the rule of the judges and of the returned point's check: every row and bound within 1e-6, absolute,
// and 4 ulp of the row's largest term at the point, the rows summed without rounding error (quad_point_miss). Without the
// switch a row passes within 1.5e-6 of max(1, its largest product term), so with terms of 1e10 a row may miss by 1e4
// (T-0798's nonconvex sets in small units, before its flip: OPTIMAL on points off by 5.6e-6 and 1.48e-5), and a point
// beyond that is refused, NUMERIC with none. With it, a point that misses is moved onto the rows first, as MILP_QC_POINT
// moves the outer approximation's (bring_back_quad_point: the least movement of the continuous columns, the integers at
// their rounded values), and refused only if that finds no point that holds. A point so moved has its own objective, and
// the status rule is MILP_QC_POINT's: OPTIMAL only if that objective is within the requested gap of the bound (a bound
// it beats by less than that becomes the objective), else NUMERIC with the point. Where MILP_SPATIAL_GAP rules the
// status after the check, that rule is its own, and the second search's point is only checked and moved.
bool spatial_point_enabled() {
  const char* e = std::getenv("MILP_SPATIAL_POINT");
  return e && std::atoi(e) > 0;
}
// The points the check judged with the switch (every call of solve_spatial, process-wide): checked, held as they were,
// brought back (`numeric`: of these, OPTIMAL no longer), refused; `relative`: of all, those that the check without the
// switch refuses (so a solve whose counts are all `held` and none `relative` went as it goes without the switch).
struct SpatialPointTally {
  std::atomic<long long> checked{0}, held{0}, brought{0}, numeric{0}, refused{0}, relative{0};
};
SpatialPointTally g_spatial_point;
struct SpatialPointCounts {
  long long checked = 0, held = 0, brought = 0, numeric = 0, refused = 0, relative = 0;
};
SpatialPointCounts spatial_point_counts() {
  SpatialPointCounts c;
  c.checked = g_spatial_point.checked.load(), c.held = g_spatial_point.held.load();
  c.brought = g_spatial_point.brought.load(), c.numeric = g_spatial_point.numeric.load();
  c.refused = g_spatial_point.refused.load(), c.relative = g_spatial_point.relative.load();
  return c;
}

// MILP_OA_PROOF=1 (T-0839; the default since T-0993, 0: off): the outer approximation closes nothing on an unproven
// "infeasible" of the conic method, neither the model here nor an assignment of the integers in the search
// (Search::oa_proof_).
bool oa_proof_enabled() {
  const char* e = std::getenv("MILP_OA_PROOF");
  return !e || std::atof(e) > 0.0;
}

// MILP_OA_START_HOLDS (T-1010; on by default since T-1304, 0: off; read per call): the outer approximation's INFEASIBLE
// while its start holds on the model (every row and bound within 1e-6, summed exactly, the integers integral) is a
// contradiction, not an answer. The search may refuse such a start (a tangent is off by more than its tolerance there) and
// still takes its objective as the cutoff; a relaxation whose bound is above it within the dual tolerance then closes the
// root with no point at all.
// freem-r993-231: the start has -2.3e-10 for the optimum 0, the root LP over free columns 3.6e-4. The search runs once more
// without the start. If that has no point as good as the start, within the requested gap, the start is the point: OPTIMAL
// only where the second search's bound proves it, NUMERIC after an INFEASIBLE again or a bound above it.
bool oa_start_holds_enabled() {
  const char* e = std::getenv("MILP_OA_START_HOLDS");
  return !e || !*e || std::atoi(e) > 0;
}

// MILP_QP_BOUND (T-0780; 3 by default since T-1016): what proves the bound of a continuous quadratic model. 0: nothing, the
// bound is a copy of the objective (QP route); 1: the duals (qp_dual_gap); 2: and the answer is OPTIMAL only where they prove
// it, also where the conic method ends at reduced accuracy on a model with quadratic rows (solve_oa_core). 2 was the default
// from T-0798 to T-1012, in no release: there the outer approximation has to prove what the duals do not, and on five convex
// QPLIB models (2468, 2784, 2862, 3185, 3312: OPTIMAL at 0 in 0.1 to 6 s) it has no bound at the time limit. 3 (T-1013): 2
// with a bound that those have (qc_priced_bound: the quadratic rows in the objective), and where the duals prove nothing the
// outer approximation gets a limited amount of work, then the answer is NUMERIC with the conic method's point.
// The default goes with MILP_COL_UNIT_QUAD, MILP_QP_SUBST, MILP_QP_DEFECT and MILP_QP_SHIFT_MARGIN (T-1015): without the last
// two 51 of 2,379 boxes whose Q is convex up to rounding go from right to NUMERIC at the gap 1e-4, with them 1.
// Of the conic method's iterates at reduced accuracy 3 takes one with small residuals (kHeldResidual times a residual counts
// like the gap): a residual costs the proof its size in every column, the gap costs its size once. QPLIB_2862: a gap of
// 5.6e-5 is proven from the iterate that the others take, 7e-8 from this one.
constexpr double kHeldWork = 1e9, kHeldWorkNonzero = 1e4, kHeldResidual = 100.0;  // solve_oa_core
int qp_bound_level() {
  const char* qb = std::getenv("MILP_QP_BOUND");
  return qb && *qb ? std::atoi(qb) : 3;
}

SolveResult solve_oa_core(const Model& model, const SolverParams& params_in, const std::vector<double>& start,
                          const Timer& timer, const Logger& log, IncumbentTracer* tracer,
                          const std::vector<Bilinear>* products, const std::vector<MipProblem::LiftedRow>* lifted,
                          bool exact_products) {
  SolveResult r;
  if (model.has_logical()) throw std::runtime_error("quadratic constraints with logical constraints are not supported yet");
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  const Index n = model.num_cols(), m = model.num_rows();
  std::vector<char> quad;
  std::vector<QuadRow> rows;
  size_t cones = 0;
  auto nonconvex = [&](const std::string& msg) {
    log_nonconvex(log, msg);
    r.status = Status::NonConvex;
    r.stats.time = timer.elapsed();
    return r;
  };
  {
    std::string why;
    if (!build_quad_rows(model, quad, rows, cones, why)) return nonconvex(why);
  }
  const SparseMatrix At = model.A.transpose();
  std::vector<Index> slot(static_cast<size_t>(m), -1);  // row -> its index in rows
  for (Index i = 0, k = 0; i < m; ++i) {
    if (quad[i]) slot[i] = k++;
  }
  Model lin = model;
  lin.q_row.clear(), lin.q_col.clear(), lin.q_val.clear();
  lin.remove_rows(quad);
  MipProblem p;
  if (!MipProblem::from_model(lin, &p)) {
    r.status = Status::Infeasible;
    r.bound = sense * kInf;
    r.stats.time = timer.elapsed();
    return r;
  }
  // The objective's epigraph: column eta with cost 1 and the row 1/2 x' Q x - eta <= 0 (Q of the minimization).
  if (model.has_quadratic()) {
    SparseMatrix Q = model.q_lower();
    for (double& v : Q.value) v *= sense;
    const ConvexityResult cv = check_convexity(Q);
    if (!taken_as_convex(cv)) return nonconvex(cv.message);
    const Index eta = p.num_cols();
    p.A.num_major += 1;
    p.A.start.push_back(p.A.start.back());
    p.cost.push_back(1.0);
    p.col_lb.push_back(-kInf);
    p.col_ub.push_back(kInf);
    p.is_int.push_back(0);
    QuadRow q;
    q.idx.push_back(eta);
    q.val.push_back(-1.0);
    q.hi = 0.0;
    q.epigraph = eta;
    q.exact = oa_exact_enabled();
    for (Index j = 0; j < Q.num_major; ++j) {
      for (Index k = Q.begin(j); k < Q.end(j); ++k) {
        q.qi.push_back(Q.index[k]), q.qj.push_back(j), q.qc.push_back((Q.index[k] == j ? 0.5 : 1.0) * Q.value[k]);
      }
    }
    rows.push_back(std::move(q));
  }
  // A rotated cone sum_k c_k x_k^2 <= c u z with a binary z: z = 0 forces every x_k to 0. The tangents say so only
  // in the limit (at z = 0 the cone has no interior: an integral point with z = 0 and x_k != 0 took 150 rounds of
  // tangents on CBLIB achtziger_stolpe06-6.2flowc and was still violated), and the columns' ranges give no
  // big-M there (u and x_k unbounded). The search takes it as an implication instead: x_k is fixed where z is
  // fixed at 0, and an integral point that violates it is branched on z (MipProblem::implications, as for
  // indicator constraints without a big-M). Not where a row x_k <= M z with x_k >= 0 says it already.
  // MILP_OA_CONE_IMPL=0: off.
  static const bool cone_impl = [] {
    const char* e = std::getenv("MILP_OA_CONE_IMPL");
    return !(e && *e == '0');
  }();
  if (cone_impl) {
    auto binary = [&](Index j) {
      return j < n && (model.col_type[j] == VarType::Binary || model.col_type[j] == VarType::Integer) &&
             model.col_lb[j] == 0.0 && model.col_ub[j] == 1.0;
    };
    auto linked = [&](Index x, Index z) {  // a row a x + b z <= 0 with a > 0 > b (or its mirror image) and x >= 0
      if (!(model.col_lb[x] >= 0.0)) return false;
      for (Index k = model.A.begin(x); k < model.A.end(x); ++k) {
        const Index i = model.A.index[k];
        if (quad[i] || At.end(i) - At.begin(i) != 2) continue;
        const Index k0 = At.begin(i), kz = At.index[k0] == x ? k0 + 1 : k0, kx = At.index[k0] == x ? k0 : k0 + 1;
        if (At.index[kz] != z) continue;
        if (model.row_ub[i] == 0.0 && At.value[kx] > 0.0 && At.value[kz] < 0.0) return true;
        if (model.row_lb[i] == 0.0 && At.value[kx] < 0.0 && At.value[kz] > 0.0) return true;
      }
      return false;
    };
    size_t added = 0;
    for (const QuadRow& q : rows) {
      if (!q.cone || q.cone_gamma != 0.0 || !q.idx.empty()) continue;
      Index u = -1, v = -1;
      bool ok = true;
      for (size_t k = 0; k < q.qc.size() && ok; ++k) {
        if (q.qc[k] == 0.0 || q.qi[k] == q.qj[k]) continue;
        ok = u < 0;
        u = q.qi[k], v = q.qj[k];
      }
      if (!ok || u < 0) continue;
      for (const Index z : {u, v}) {
        if (!binary(z)) continue;
        for (size_t k = 0; k < q.qc.size(); ++k) {
          const Index x = q.qi[k];
          if (q.qc[k] == 0.0 || q.qi[k] != q.qj[k] || x == u || x == v || linked(x, z)) continue;
          if (model.col_lb[x] > 0.0 || model.col_ub[x] < 0.0) continue;  // 0 outside the column's range: left to the cuts
          p.implications.push_back({z, 0.0, x});
          ++added;
        }
      }
    }
    if (added > 0) log.log(1, "Cones switched by binaries: %zu implications (binary 0: member 0)\n", added);
  }
  p.quad_rows = std::move(rows);
  if (products) {  // spatial branching (solve_spatial)
    p.bilinear = *products;
    for (Bilinear& b : p.bilinear) b.x_int = p.is_int[b.x] != 0, b.y_int = p.is_int[b.y] != 0;
    p.exact_products = exact_products;  // MILP_SPATIAL_GAP: solve_spatial's second search
  }
  if (lifted) {
    // The model's row indices become the search's: the quadratic rows left the linear part.
    std::vector<Index> pos(static_cast<size_t>(m), -1);
    for (Index i = 0, k = 0; i < m; ++i) {
      if (!quad[i]) pos[i] = k++;
    }
    for (const MipProblem::LiftedRow& lr : *lifted) {
      if (pos[lr.row] < 0) continue;
      p.lifted_rows.push_back(lr);
      p.lifted_rows.back().row = pos[lr.row];
    }
  }
  // MILP_QUAD_DESCENT (qp/quad_ray.hpp): an OPTIMAL on quadratic rows is asked whether a direction or a curve of the
  // model's own data falls without end. Signs first, on the linear rows alone; then quad_ray with what time is left.
  const Index model_rows = p.num_rows();
  const bool descent = quad_descent_enabled() && !products && model.has_quadratic_rows() &&
                       std::none_of(p.quad_rows.begin(), p.quad_rows.end(), [](const QuadRow& q) { return q.cone; });
  const auto descent_left = [&](const std::vector<double>& x, bool signs) {
    std::vector<double> lo, hi;
    const double t0 = timer.elapsed();
    if (signs && no_descent_by_signs(p, SparseMatrix{}, lo, hi, model_rows)) {
      log.log(1, "Direction of descent (MILP_QUAD_DESCENT): none, by signs (%.2fs)\n", timer.elapsed() - t0);
      return QuadRay::None;
    }
    const QuadRay ray = quad_ray(p, model_rows, nullptr, p.col_lb, p.col_ub, x, std::max(1.0, params_in.time_limit - t0));
    log.log(1, "Direction of descent (MILP_QUAD_DESCENT): %s (%.2fs)\n",
            ray.verdict == QuadRay::None ? "none" : ray.verdict == QuadRay::Unknown ? "not decided"
                                                  : ray.curve ? "proven, a curve" : "proven",
            timer.elapsed() - t0);
    return ray.verdict;
  };
  // The continuous relaxation by the conic interior-point method (conic/socp.hpp, MILP_CONIC=0: off): it solves a
  // continuous model outright (the outer approximation stays the fallback); with integers, its point gives tangents.
  std::vector<double> relax_x, round_start;
  std::vector<double> held;  // the conic point of reduced accuracy that holds, where the search starts from it (below)
  double held_bound = -sense * kInf;  // what its duals prove, which is not enough
  bool cone_claim = false;  // MILP_QUAD_RAY_POINT=3: the conic method claims a model with cones unbounded
  {
    bool any_int = false;
    for (Index j = 0; j < p.num_cols(); ++j) any_int = any_int || p.is_int[j];
    const char* env = std::getenv("MILP_CONIC");
    ConicProblem cp;
    std::string why;
    ConicMap cmap;
    // (Not with products: the relaxation's point says nothing about them, and its verdicts are for the search.)
    const bool built = !products && !(env && *env == '0') && conic_relaxation(p, cp, &why, &cmap);
    if (!built && !why.empty()) {
      log.log(1, "Conic relaxation skipped: %s\n", why.c_str());
      if (oa_side_exact_level() > 2) {
        for (QuadRow& q : p.quad_rows) q.no_conic = true;
      }
    }
    if (built && cmap.sparse) {
      for (QuadRow& q : p.quad_rows) q.exact_side = q.epigraph < 0;
    }
    if (built) {
      ConicOptions co;
      co.log = &log;
      // With integers the relaxation only seeds the search: at most a fifth of the time left.
      const double left = std::max(0.0, params_in.time_limit - timer.elapsed());
      co.time_limit = any_int ? 0.2 * left : left;
      co.threads = params_in.threads > 0 ? params_in.threads : 1;
      co.apex_trend = !any_int && cone_apex_dual_enabled();
      if (!any_int && qp_bound_level() > 2) co.residual_weight = kHeldResidual;
      ConicResult cr = solve_conic(cp, co);
      // MILP_OA_SIDE_EXACT (T-1302), a continuous model: the method's point is judged without rounding error, and where it
      // misses the model, or the method found none, the method runs again around it (conic/recentre.hpp). What holds then
      // is judged below as the first run's would be, its bound too.
      const bool recentred = !any_int && oa_side_exact_enabled();
      const auto conic_miss = [&](const std::vector<double>& x) {
        return quad_point_miss(model, {x.begin(), x.begin() + n}).miss;
      };
      if (!any_int && conic_infeas_enabled()) {
        // MILP_CONIC_INFEAS: an infeasibility claim is the model's only if its own rows prove it. Refused, the method once
        // more on cones whose constants are lowered by their rounding (where any is: lower_cone_constants; the cones of the
        // rest of the solve then), then once with its other column sizes; a claim of either kind after that counts as a
        // numerical failure unless it is that proof. Without a claim the method's run is the default's.
        bool lowered = false;
        while (cr.status == ConicStatus::PrimalInfeasible) {
          // (At most half of the time left: a claim that stays open needs the rest. In deterministic mode all of it, as the
          // method's own run has, so that the clock decides only where the solve ends at its time limit; the proof's other
          // limits, its LPs and the operations of its convexity tests, are counts.)
          const double left_now = params_in.time_limit - timer.elapsed();
          const InfeasProof proof =
              prove_infeasible(p, cp, cmap, cr.z, params_in.deterministic ? left_now : 0.5 * left_now,
                               Tolerances{}.primal_feas, oa_side_exact_proof());
          log.log(1, "  conic method: %s, %s on the model's rows (%d LPs, MILP_CONIC_INFEAS)\n", to_string(cr.status),
                  to_string(proof.verdict), proof.rounds);
          if (proof.verdict == InfeasProof::Proven) break;
          r.infeasible_refused = true;
          co.time_limit = params_in.time_limit - timer.elapsed();
          if (co.careful || !(co.time_limit > 0.0)) {
            cr.status = ConicStatus::NumericalError;
            break;
          }
          if (!lowered && lower_cone_constants(p)) {
            lowered = true;
            log.log(1, "  conic method again with the cones' constants lowered by their rounding (MILP_CONIC_INFEAS)\n");
            if (!conic_relaxation(p, cp, nullptr, &cmap)) {
              cr.status = ConicStatus::NumericalError;
              break;
            }
          } else {
            co.careful = true;
          }
          cr = solve_conic(cp, co);
        }
        // A second claim of the other kind: where MILP_QUAD_RAY takes it up below (no cones), it is no answer there either,
        // only a lead to a proof, and the answer that follows is checked as after any such claim (T-0857); a numerical
        // failure here would skip both. Elsewhere it would be UNBOUNDED as it stands.
        if (r.infeasible_refused && cr.status == ConicStatus::DualInfeasible && !(quad_ray_enabled() && cones == 0))
          cr.status = ConicStatus::NumericalError;
      }
      if (recentred && !r.infeasible_refused &&
          (cr.status == ConicStatus::NumericalError || cr.status == ConicStatus::IterationLimit ||
           (cr.status == ConicStatus::Optimal && conic_miss(cr.x) > 1e-6))) {
        if (cr.status == ConicStatus::Optimal) log.log(1, "  conic solution violates the model by %.2e\n", conic_miss(cr.x));
        co.time_limit = (params_in.deterministic ? 1.0 : 0.5) * (params_in.time_limit - timer.elapsed());
        RecentredConic near = recentred_conic(p, cr.x, co, conic_miss, 1e-6, log, oa_side_exact_level() > 1);
        if (near.infeasible) {
          r.status = Status::Infeasible;
          r.bound = sense * kInf;
          r.stats.time = timer.elapsed();
          return r;
        }
        if (!near.x.empty() && (cr.status != ConicStatus::Optimal || conic_miss(near.x) < conic_miss(cr.x))) {
          cr = std::move(near.cr), cp = std::move(near.cp), cmap = std::move(near.map);
        }
      }
      if (cr.status == ConicStatus::Optimal && any_int && start.empty()) {
        // Rounding heuristic: the relaxation's integers rounded and fixed, the continuous rest by the conic method;
        // a feasible point starts the search (MISOCP layouts and flows have no incumbent for a long time without it).
        // (Rounding upwards as a second attempt was tried for cones switched by binaries, CBLIB achtziger *flowc:
        // infeasible there as well, so only the nearest integers.)
        for (const bool up : {false}) {
          MipProblem q = p;
          for (Index j = 0; j < q.num_cols(); ++j) {
            if (!q.is_int[j]) continue;
            const double v = std::clamp(up ? std::ceil(cr.x[j] - 1e-6) : std::round(cr.x[j]), q.col_lb[j], q.col_ub[j]);
            q.col_lb[j] = q.col_ub[j] = v;
          }
          if (!q.implications.empty() && !q.apply_implications(q.col_lb, q.col_ub)) continue;
          ConicProblem cq;
          if (!flatten_fixed_cones(q) || !conic_relaxation(q, cq)) continue;
          ConicOptions co2;
          co2.time_limit = 0.1 * std::max(0.0, params_in.time_limit - timer.elapsed());
          co2.threads = co.threads;
          const ConicResult rr = solve_conic(cq, co2);
          log.log(2, "Conic rounding%s: %s, %d iterations\n", up ? " (upwards)" : "", to_string(rr.status), rr.iterations);
          if (rr.status != ConicStatus::Optimal) continue;
          std::vector<double> x(rr.x.begin(), rr.x.begin() + n);
          for (Index j = 0; j < n; ++j) {
            if (model.col_type[j] == VarType::Integer || model.col_type[j] == VarType::Binary) x[j] = std::round(x[j]);
            else if (q.col_lb[j] == q.col_ub[j]) x[j] = q.col_lb[j];
          }
          log.log(2, "Conic rounding%s: violation %.3g\n", up ? " (upwards)" : "", model.violation(x).max());
          if (model.violation(x).max() <= 1e-6) {
            log.log(1, "Conic rounding%s: a feasible point, objective %.10g\n", up ? " (upwards)" : "", model.objective_value(x));
            round_start = std::move(x);
            break;
          }
        }
      }
      if (cr.status == ConicStatus::Optimal) {
        relax_x = cr.x;
        // The epigraph column was fixed at 0 in the conic form (its row's quadratic part in P): its value is 1/2 x'Qx.
        for (const QuadRow& q : p.quad_rows) {
          if (q.epigraph >= 0 && !q.cone) relax_x[q.epigraph] += q.activity(relax_x.data());
        }
      }
      if (!any_int) {
        if (cr.status == ConicStatus::Optimal) {
          std::vector<double> x(cr.x.begin(), cr.x.begin() + n);
          const double viol = recentred ? conic_miss(x) : model.violation(x).max();
          // (Far out no double point may be within 1e-6 of a row: at 2^33 the columns are 2e-6 apart. A recentred point
          // then holds within 1e-6 of the row's side, as MILP_QC_SIDE_CAP asks, if the answer's check passes it too.)
          const bool by_side = recentred && viol > 1e-6 && p.max_violation(relax_x) <= 1e-6 && quad_point_miss(model, x).holds;
          if (viol <= 1e-6 || by_side) {
            SolveResult before = r;
            r.status = Status::Optimal;
            r.has_solution = true;
            r.x = std::move(x);
            r.objective = model.objective_value(r.x);
            const double bound = sense * std::min(cr.dobj, cr.pobj);  // minimization sense inside
            r.bound = sense > 0 ? std::min(bound, r.objective) : std::max(bound, r.objective);
            // Duals from the conic ones (ConicMap): rows -sign * (y or z); a quadratic row's multiplier (z0 + z1) / 2
            // of its rotated cone, a cone row's z0 / (2 (h x + h0)); the user's sense; reduced costs from the
            // Lagrangian's gradient d = c + Q x - A'y - sum_q y_q grad q(x).
            const auto lagrangian_gradient = [&](const std::vector<double>& y) {
              std::vector<double> d(model.obj.begin(), model.obj.end());
              const SparseMatrix Qm = model.q_lower();
              for (Index j = 0; j < Qm.num_major; ++j) {
                for (Index k = Qm.begin(j); k < Qm.end(j); ++k) {
                  const Index i = Qm.index[k];
                  d[i] += Qm.value[k] * r.x[j];
                  if (i != j) d[j] += Qm.value[k] * r.x[i];
                }
              }
              for (Index j = 0; j < n; ++j) {
                for (Index k = model.A.begin(j); k < model.A.end(j); ++k) d[j] -= model.A.value[k] * y[model.A.index[k]];
              }
              for (size_t k = 0; k < model.qr_val.size(); ++k) {
                const double yq = y[model.qr_row[k]], c = model.qr_val[k];
                const Index a = model.qr_i[k], b = model.qr_j[k];
                if (a == b) {
                  d[a] -= yq * 2.0 * c * r.x[a];
                } else {
                  d[a] -= yq * c * r.x[b];
                  d[b] -= yq * c * r.x[a];
                }
              }
              return d;
            };
            std::vector<Index> apex_rows;  // MILP_CONE_APEX_DUAL: their duals become 0 once the bound is proven
            {
              std::vector<Index> lin_row, quad_row(p.quad_rows.size(), -1);
              for (Index i = 0; i < m; ++i) {
                if (!quad[i]) lin_row.push_back(i);
                else if (slot[i] >= 0) quad_row[slot[i]] = i;
              }
              std::vector<double> y(static_cast<size_t>(m), 0.0);
              for (size_t k = 0; k < cmap.a_kind.size(); ++k) {
                if (cmap.a_kind[k] == 0) y[lin_row[cmap.a_index[k]]] -= cmap.a_sign[k] * cr.y[k];
              }
              for (Index k = 0; k < cp.l; ++k) {
                if (cmap.g_kind[k] == 0) y[lin_row[cmap.g_index[k]]] -= cmap.g_sign[k] * cr.z[k];
              }
              Index off = cp.l;
              for (size_t c = 0; c < cp.cones.size(); ++c) {
                const QuadRow& q = p.quad_rows[cmap.cone_quad[c]];
                double lambda = 0.5 * (cr.z[off] + cr.z[off + 1]);
                if (cmap.cone_norm[c]) {
                  double head = q.cone_h0;
                  for (const auto& [j, h] : q.cone_h) head += h * cr.x[j];
                  lambda = head > 1e-7 ? cr.z[off] / (2.0 * head) : 0.0;  // at the apex: no finite multiplier
                  if (lambda > 0.0 && c < cr.cone_to_apex.size() && cr.cone_to_apex[c] &&
                      quad_row[cmap.cone_quad[c]] >= 0) {
                    apex_rows.push_back(quad_row[cmap.cone_quad[c]]);
                  }
                }
                if (quad_row[cmap.cone_quad[c]] >= 0) y[quad_row[cmap.cone_quad[c]]] = -cmap.cone_dir[c] * lambda;
                off += cp.cones[c];
              }
              for (double& v : y) v *= sense;
              r.row_dual = std::move(y);
              r.reduced_cost = lagrangian_gradient(r.row_dual);
              r.has_duals = true;
            }
            // MILP_QP_BOUND=2 (T-0798): the bound of an iterate of reduced accuracy (the method stopped on a numerical error
            // or at its iteration limit) proves nothing. The duals prove one over the tangents at its point
            // (qc_tangent_bound), or the outer approximation solves the model from that point, which is its start.
            bool proven = !(cr.reduced_accuracy && qp_bound_level() > 1);
            if (!proven) {
              std::vector<const QuadRow*> rows_of(static_cast<size_t>(m), nullptr);
              for (Index i = 0; i < m; ++i) {
                if (quad[i]) rows_of[i] = &p.quad_rows[slot[i]];
              }
              const double size = std::max(1.0, std::abs(r.objective));
              const auto enough = [&](const QcTangentBound& b) {
                return b.proven && (b.gap / size <= std::max(params_in.mip_rel_gap, kQpGapTol) || b.gap <= params_in.mip_abs_gap);
              };
              QcTangentBound tb;
              bool priced = false;
              if (qp_bound_level() > 2) {
                std::vector<double> lo = model.col_lb, hi = model.col_ub;
                quad_row_bounds(model, lo, hi);
                tb = qc_priced_bound(model, rows_of, lo, hi, r.x, r.row_dual);
                priced = tb.proven;
              }
              if (!enough(tb)) {
                const QcTangentBound at = qc_tangent_bound(model, rows_of, r.x, r.row_dual);
                if (at.proven && (!tb.proven || at.gap < tb.gap)) tb = at, priced = false;
              }
              const double rel = tb.gap / size;
              proven = enough(tb);
              if (tb.proven) {
                log.log(1, "  conic method: reduced accuracy; the duals %s prove a gap of %.3g (relative %.3g%s): %s\n",
                        priced ? "with the quadratic rows in the objective" : "over the tangents at its point", tb.gap, rel,
                        tb.polished ? ", polished" : "",
                        proven ? "within the requested one" : "outer approximation from its point");
                if (!proven) held_bound = sense > 0 ? std::min(tb.bound, r.objective) : std::max(tb.bound, r.objective);
                if (proven) r.bound = sense > 0 ? std::min(tb.bound, r.objective) : std::max(tb.bound, r.objective);
              } else {
                log.log(1, "  conic method: reduced accuracy, and no bound from the duals: outer approximation from its point\n");
              }
            }
            if (proven) {
              if (!apex_rows.empty()) {
                for (const Index i : apex_rows) r.row_dual[i] = 0.0;
                r.reduced_cost = lagrangian_gradient(r.row_dual);
                log.log(1, "  duals: %zu cone rows at their apex, dual 0 (MILP_CONE_APEX_DUAL)\n", apex_rows.size());
              }
              // MILP_QUAD_DESCENT: "optimal (reduced accuracy)" at 7.5e8 on an unbounded model (T-0856's plant-a1-148).
              const QuadRay::Verdict v = descent ? descent_left(relax_x, true) : QuadRay::None;
              if (v == QuadRay::Proven) {
                // The point as MILP_QUAD_RAY_POINT asks of one where it is on (within 1e-6, summed exactly).
                const QuadPointMiss w = quad_point_miss(model, r.x);
                const bool point = w.holds && (!quad_ray_point_enabled() || w.miss <= 1e-6);
                r.status = point ? Status::Unbounded : Status::InfeasibleOrUnbounded;
                r.has_solution = point;
                r.bound = -sense * kInf;
                r.has_duals = false;
                r.row_dual.clear(), r.reduced_cost.clear();
              } else if (v == QuadRay::Unknown) {
                r.status = Status::NumericalError;
              }
              r.stats.time = timer.elapsed();
              return r;
            }
            if (start.empty()) round_start = r.x;  // the search's start
            held = r.x;
            r = std::move(before);
          } else {
            log.log(1, "  conic solution violates the model by %.2e: outer approximation from its point\n", viol);
          }
        } else if (cr.status == ConicStatus::PrimalInfeasible &&
                   (oa_proof_enabled() ? any_int || !conic_infeas_enabled() : cmap.sparse && !conic_infeas_enabled()) &&
                   !conic_claim_proven(p, cp, cmap, cr, params_in.tol.primal_feas,
                                       (params_in.deterministic ? 1.0 : 0.5) * (params_in.time_limit - timer.elapsed()),
                                       params_in.tol.primal_feas, oa_side_exact_proof())) {
          // (MILP_CONIC_INFEAS has proven the claim on a continuous model above, on free columns too, where
          // conic_infeasible_proven has no proof; with integers it is asked here.)
          log.log(1, "  the conic method's proof of infeasibility does not hold on the model's rows: outer approximation\n");
        } else if (cr.status == ConicStatus::PrimalInfeasible) {
          r.status = Status::Infeasible;
          r.bound = sense * kInf;
          r.stats.time = timer.elapsed();
          return r;
        } else if (cr.status == ConicStatus::DualInfeasible && quad_ray_enabled() && cones == 0) {
          // MILP_QUAD_RAY: a certificate within tolerances and no feasible point; the linear relaxation's ray decides.
          r.unbounded_refused = true;
          log.log(1, "  conic method: %s, to be proven (MILP_QUAD_RAY)\n", to_string(cr.status));
        } else if (cr.status == ConicStatus::DualInfeasible && cones > 0 && quad_ray_point_level() > 2) {
          // MILP_QUAD_RAY_POINT=3 (T-1323): the certificate is a way down and says nothing of a point; one is looked for
          // below, in place of the search.
          cone_claim = true;
          log.log(1, "  conic method: %s, UNBOUNDED only with a feasible point (MILP_QUAD_RAY_POINT=3)\n", to_string(cr.status));
        } else if (cr.status == ConicStatus::DualInfeasible) {
          r.status = Status::Unbounded;
          r.bound = -sense * kInf;
          r.stats.time = timer.elapsed();
          return r;
        }
      }
    }
  }
  // Initial cuts as rows (tangent planes, valid everywhere): each row's at the bounds' point nearest 0, and for a column
  // free in some direction at 1e3 along it, so that the first LP is bounded where the rows' curvature allows; at the
  // conic relaxation's point for each row nearly active there.
  const Index own_rows = p.num_rows();  // the model's; tangents follow
  {
    const Index nc = p.num_cols();
    std::vector<double> x0(static_cast<size_t>(nc), 0.0), grad(static_cast<size_t>(nc), 0.0);
    for (Index j = 0; j < nc; ++j) x0[j] = std::clamp(0.0, p.col_lb[j], p.col_ub[j]);
    std::vector<Index> J, I;
    std::vector<double> V, rlb, rub;
    std::vector<std::pair<Index, double>> g;
    Index row = p.num_rows();
    const bool tdebug = std::getenv("MILP_TANGENT_DEBUG") != nullptr;
    const char* tkind = "";
    double rhs = 0.0;  // outside the lambda: gcc 15 took the local for a dangling pointer in rub.push_back (-Werror)
    auto tangent = [&](const QuadRow& q, const std::vector<double>& pt) {
      rhs = 0.0;
      if (!q.linearize(pt.data(), grad, g, rhs)) return;
      if (tdebug) {
        log.log(0, "tangent row %d (%s, quad row %d, cone %d, gamma %g, h0 %g):", row, tkind,
                static_cast<int>(&q - p.quad_rows.data()), q.cone ? 1 : 0, q.cone_gamma, q.cone_h0);
        for (const auto& [j, v] : g) log.log(0, " %+.6g*x%d", v, j);
        log.log(0, " <= %.10g\n", rhs);
      }
      for (const auto& [j, v] : g) J.push_back(j), I.push_back(row), V.push_back(v);
      rlb.push_back(-kInf);
      rub.push_back(rhs);
      ++row;
    };
    for (const QuadRow& q : p.quad_rows) {
      if (!relax_x.empty()) {
        const double a = q.activity(relax_x.data()), side = is_finite(q.hi) ? q.hi : q.lo;
        tkind = "relax";
        if (std::abs(a - side) <= 1e-3 * std::max(1.0, q.magnitude(relax_x.data()))) tangent(q, relax_x);
      }
      tkind = "x0";
      tangent(q, x0);
      tkind = "far";
      std::vector<Index> cols(q.qi);
      cols.insert(cols.end(), q.qj.begin(), q.qj.end());
      std::sort(cols.begin(), cols.end());
      cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
      if (cols.size() > 50) continue;
      for (Index j : cols) {
        for (double d : {1e3, -1e3}) {
          if (is_finite(d > 0 ? p.col_ub[j] : p.col_lb[j])) continue;
          std::vector<double> pt = x0;
          pt[j] += d;
          tangent(q, pt);
        }
      }
    }
    if (!rlb.empty()) {
      for (Index j = 0; j < nc; ++j)
        for (Index k = p.A.begin(j); k < p.A.end(j); ++k) J.push_back(j), I.push_back(p.A.index[k]), V.push_back(p.A.value[k]);
      p.A = SparseMatrix::from_triplets(nc, row, J, I, V);
      p.row_lb.insert(p.row_lb.end(), rlb.begin(), rlb.end());
      p.row_ub.insert(p.row_ub.end(), rub.begin(), rub.end());
    }
  }
  log.summary("Quadratic constraints: %zu convex rows (%zu second-order cones) by outer approximation (gradient cuts)%s; "
              "presolve, symmetry handling and restarts off\n", p.quad_rows.size() - (model.has_quadratic() ? 1 : 0), cones,
              model.has_quadratic() ? ", the objective by its epigraph" : "");
  SolverParams params = params_in;
  params.symmetry = false;
  SearchOptions opts;
  opts.allow_restart = false;
  opts.allow_tree_restart = false;
  opts.allow_est_restart = false;
  opts.oa_bounded = oa_side_exact_level() > 1;
  if (tracer) opts.on_trace = tracer->hook();
  const std::vector<double>& st = start.empty() ? round_start : start;
  if (static_cast<Index>(st.size()) == n) {
    bool complete = true;
    for (double v : st) complete = complete && std::isfinite(v);
    if (complete) {
      opts.start = st;
      if (model.has_quadratic()) opts.start.push_back(sense * (model.objective_value(st) - model.obj_offset));
      for (Index j = 0; j < model.num_cols(); ++j) {
        if (model.obj[j] != 0.0 && model.has_quadratic()) opts.start.back() -= sense * model.obj[j] * st[j];
      }
      p.set_epigraph(opts.start);
    }
  }
  // MILP_QP_BOUND=3: from a conic point that holds the search only has to prove it, and where its linear relaxation has no
  // bound (free columns) it was still at its root at the time limit. It gets kHeldWork and kHeldWorkNonzero per nonzero of
  // the model (about 1 ns each), or the same in seconds where the work count is no limit (not deterministic).
  const bool limited = !held.empty() && qp_bound_level() > 2;
  if (limited) {
    const double allowance = kHeldWork + kHeldWorkNonzero * static_cast<double>(model.A.nnz() + model.qr_val.size());
    if (params.deterministic) opts.work_stop = work::now() + static_cast<long long>(allowance);
    else params.time_limit = std::min(params.time_limit, timer.elapsed() + 1e-9 * allowance);
  }
  // MILP_QP_WORK or MILP_OA_WORK_LIMIT: the caller's work limit (solve_ordinary), where it comes earlier.
  opts.work_stop = qp_search_stop(opts.work_stop);
  // (Held over the whole call: the final polish of the start is one more LP, which ran on QPLIB_2862 to the time limit.)
  MipResult mr = [&] {
    if (cone_claim) return MipResult{};  // the claim stands for the search's (unbounded_with_point below)
    const work::StopScope scope(opts.work_stop);
    return branch_and_bound(p, params, log, timer, opts);
  }();
  // MILP_OA_SIDE_EXACT (T-1302): the exact tangents ask the LP for points whose miss is small beside the side, and with
  // terms of 1e9 beside a side of 2e6 it failed on 200 nearly parallel ones: no point, with the optimum as its bound. The
  // LP point nearest to the rows is brought back onto them; OPTIMAL only if it is within the requested gap of what the
  // search had proven.
  if (!mr.missed_x.empty() && !products && mr.status == Status::NumericalError && !mr.has_solution && !model.has_quadratic() &&
      !model.has_logical() && !interrupted()) {
    std::vector<double> x(mr.missed_x.begin(), mr.missed_x.begin() + n);
    QuadPointFix fix;
    const bool found = bring_back_quad_point(model, x, std::max(1.0, params.time_limit - timer.elapsed()), &fix) &&
                       std::all_of(p.quad_rows.begin(), p.quad_rows.end(),
                                   [&](const QuadRow& q) { return q.violation(x.data()) <= 1e-6; });
    mr.lp_iterations += fix.pivots;
    if (found) {
      const double z = sense * model.objective_value(x);
      const double open = z - mr.bound, allowed = std::max(params.mip_abs_gap, params.mip_rel_gap * std::abs(z));
      mr.x = std::move(x);
      mr.has_solution = true;
      mr.objective = z;
      if (std::abs(open) <= allowed) mr.status = Status::Optimal, mr.bound = std::min(mr.bound, z);
      log.log(1, "The search has no point; its LP's nearest one, off by %.3g of a row's side, was brought back (%d rounds, %lld "
                 "pivots; MILP_OA_SIDE_EXACT): objective %.10g, bound %.10g, %s\n", mr.missed_violation, fix.rounds, fix.pivots,
              sense * z, sense * mr.bound, to_string(mr.status));
    } else {
      log.log(1, "The search has no point, and none that holds was found next to its LP's nearest one, off by %.3g of a row's "
                 "side (%d rounds, %lld pivots; MILP_OA_SIDE_EXACT)\n", mr.missed_violation, fix.rounds, fix.pivots);
    }
  }
  // MILP_QUAD_RAY: the search's UNBOUNDED is the linear relaxation's. The model's only on a direction of its own data;
  // without one, tangents that bound the relaxation, and the search again from the point it has.
  bool bounded_by_tangents = false;
  const auto holds = [&](const std::vector<double>& x) {
    return static_cast<Index>(x.size()) >= n && quad_point_miss(model, {x.begin(), x.begin() + n}).holds;
  };
  // With a way down proven any feasible point makes the model UNBOUNDED: a search without the objective, whose points need
  // not be far out, looks for one. It replaces mr; true if its point holds.
  // MILP_QUAD_RAY_POINT: such a point must miss no row or bound by more than 1e-6, summed exactly; holding within 4 ulp of
  // its rows' largest terms is not enough: far out those ulps hide an infeasible model's miss (T-0856's inf-a1-166,
  // infeasible by 1e-6: the search's point, x of 4e11 and terms of 1e23, missed its quadratic row by 110 and held). The
  // points of the planted unbounded models missed by 1.2e-7 at most, with x of 1e9. A point is moved onto the rows only
  // without logical constraints, which quad_point_miss does not see.
  const bool point_on = quad_ray_point_enabled();
  const bool point_fix = point_on && !model.has_logical();
  const auto near = [&](const std::vector<double>& x) {
    if (static_cast<Index>(x.size()) < n) return false;
    for (Index j = 0; j < n; ++j) {  // an integer column clamped to a fractional bound is none (T-1313)
      if (is_integral_type(model.col_type[j]) && !(std::abs(x[j] - std::round(x[j])) <= 1e-6)) return false;
    }
    const QuadPointMiss w = quad_point_miss(model, {x.begin(), x.begin() + n});
    return w.holds && w.miss <= 1e-6;
  };
  // What is left of the time limit for the switch's own steps, which take nothing past it (T-1313: with at least 1 s for
  // each, models of 950 to 1,400 columns ended up to 2.7 s after a limit of 2 s).
  const auto point_time = [&] { return params_in.time_limit - timer.elapsed(); };
  const auto feasible = [&](const std::vector<double>& x) { return point_on ? near(x) : holds(x); };
  // MILP_QP_BOUND=3 (limited): the conic method's point that holds is such a point, so no search is needed; one would run
  // with what the search above left of the allowance to prove it, and with nothing left the answer was INF_OR_UNBD (T-1016;
  // seen with the allowance forced to 0 only). Reached with MILP_QUAD_RAY_POINT (on by default since T-1317) or
  // MILP_QUAD_DESCENT=1: a claim of the conic method that the model is unbounded, the other way here, has no point to hold.
  const auto any_point = [&] {
    if (limited && feasible(held)) {
      mr.x = held;
      mr.x.resize(static_cast<size_t>(p.num_cols()), 0.0);
      p.set_epigraph(mr.x);
      mr.has_solution = true;
      return true;
    }
    if (limited) opts.work_stop = qp_search_stop(-1), params.time_limit = params_in.time_limit;
    std::fill(p.cost.begin(), p.cost.end(), 0.0);
    opts.start.clear();
    opts.on_trace = nullptr;  // its objective, 0, is not the model's
    MipResult any;
    {
      // (With the switch, a deadline that the steps inside a node see too: their minimums of 0.1 s added up to 0.4 s.)
      std::optional<DeadlineScope> deadline;
      if (point_on) deadline.emplace(point_time());
      any = branch_and_bound(p, params, log, timer, opts);
    }
    any.nodes += mr.nodes, any.lp_iterations += mr.lp_iterations;
    bool point = any.has_solution && feasible(any.x);
    // MILP_QUAD_RAY_POINT: the search takes a point within its row tolerance, relative to the row's terms (with a right
    // side of 1e8 the point of plant-v1large-40-row-c missed by 1.4e8); brought back onto the rows, it holds. Else, or
    // where the search has no point but did not prove the relaxation infeasible: from the bounds' point nearest 0
    // (plant-v4large-294-row-c: the root's point missed the quadratic row by 2e-6 of its terms, and the search ended there,
    // NUMERIC).
    if (!point && point_fix && (any.has_solution || any.status != Status::Infeasible)) {
      std::vector<double> full = any.has_solution ? any.x : std::vector<double>();
      full.resize(std::max(full.size(), static_cast<size_t>(p.num_cols())), 0.0);
      for (const bool from_zero : {false, true}) {
        if (!from_zero && !any.has_solution) continue;
        const double left = point_time();
        if (!(left > 0.0)) break;
        std::vector<double> x = from_zero ? std::vector<double>(static_cast<size_t>(n), 0.0)
                                          : std::vector<double>(full.begin(), full.begin() + n);
        for (Index j = 0; from_zero && j < n; ++j) x[j] = std::clamp(0.0, model.col_lb[j], model.col_ub[j]);
        const double miss = quad_point_miss(model, x).miss;
        QuadPointFix fix;
        point = bring_back_quad_point(model, x, left, &fix) && near(x);
        any.lp_iterations += fix.pivots;
        log.log(1, "The %s misses a row by %.3g: %s (MILP_QUAD_RAY_POINT; %d rounds, %lld pivots)\n",
                from_zero ? "bounds' point nearest 0" : "point of the search without the objective", miss,
                point ? "brought back" : "no point within 1e-6 was found next to it", fix.rounds, fix.pivots);
        if (point) {
          std::copy(x.begin(), x.end(), full.begin());
          p.set_epigraph(full);
          any.x = std::move(full);
          any.has_solution = true;
          break;
        }
      }
    }
    mr = std::move(any);
    return point;
  };
  // MILP_QUAD_RAY_POINT=2: no point was found: do the model's own rows (without the tangents, integrality dropped) have
  // none? The conic method without the objective says where to look, however it ends (on inf-r993-156 and -270 with a
  // numerical error), and prove_infeasible proves it from there on the rows, leaves it open or refutes it by a point of
  // them. That one is kept (T-1298): where the model is unbounded the searches above may have no point that holds.
  std::vector<double> refuting, conic_x;  // conic_x: the method's own point, wherever it ended
  const auto proven_empty = [&] {
    const char* conic = std::getenv("MILP_CONIC");
    if ((conic && *conic == '0') || !(point_time() > 0.0)) return false;
    MipProblem q = p;
    std::vector<Index> J, I;
    std::vector<double> V;
    for (Index j = 0; j < p.num_cols(); ++j) {
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
        if (p.A.index[k] < own_rows) J.push_back(j), I.push_back(p.A.index[k]), V.push_back(p.A.value[k]);
      }
    }
    q.A = SparseMatrix::from_triplets(p.num_cols(), own_rows, J, I, V);
    q.row_lb.resize(static_cast<size_t>(own_rows)), q.row_ub.resize(static_cast<size_t>(own_rows));
    std::fill(q.cost.begin(), q.cost.end(), 0.0);
    ConicProblem cp;
    ConicMap cmap;
    if (!conic_relaxation(q, cp, nullptr, &cmap)) return false;
    ConicOptions co;
    co.log = &log;
    co.time_limit = point_time();
    co.threads = params_in.threads > 0 ? params_in.threads : 1;
    const ConicResult cr = solve_conic(cp, co);
    const double left = point_time();
    conic_x = cr.x;
    if (cr.z.empty() || !(left > 0.0)) return false;
    const InfeasProof proof = prove_infeasible(q, cp, cmap, cr.z, left, Tolerances{}.primal_feas, oa_side_exact_proof());
    log.log(1, "Conic method without the objective (MILP_QUAD_RAY_POINT): %s, infeasibility %s\n", to_string(cr.status),
            to_string(proof.verdict));
    refuting = proof.x;
    return proof.verdict == InfeasProof::Proven;
  };
  // Not proven: the last way to a point, from the refuting one (of the rows within a tolerance relative to their terms, and
  // without integrality) or, where the proof was left open, from the search's. A model that is feasible only just has its
  // points where a quadratic row is least over the others, and bring_back_quad_point's tangents do not lead there.
  const auto least_point = [&] {
    const double left = point_time();
    if (!point_fix) return false;
    if (!(left > 0.0)) {
      log.log(1, "No time is left to look for a point where the quadratic row is least (MILP_QUAD_RAY_POINT)\n");
      return false;
    }
    std::vector<double> x = !refuting.empty() ? refuting : mr.x;
    const char* from = !refuting.empty() ? "point that refutes infeasibility" : mr.x.empty() ? "bounds' point nearest 0" : "search's point";
    x.resize(static_cast<size_t>(n), 0.0);
    for (Index j = 0; j < n; ++j) x[j] = std::clamp(x[j], model.col_lb[j], model.col_ub[j]);
    const double miss = quad_point_miss(model, x).miss;
    QuadPointFix fix;
    const bool point = least_miss_quad_point(model, x, left, &fix) && near(x);
    mr.lp_iterations += fix.pivots;
    log.log(1, "The %s misses a row by %.3g: %s where the quadratic row is least (MILP_QUAD_RAY_POINT; %d rounds, %lld "
               "iterations)\n",
            from, miss, point ? "a feasible point, so UNBOUNDED," : "no point within 1e-6", fix.rounds, fix.pivots);
    if (!point) return false;
    x.resize(static_cast<size_t>(p.num_cols()), 0.0);
    p.set_epigraph(x);
    mr.x = std::move(x);
    return true;
  };
  // MILP_QUAD_RAY_POINT=3, a cone's claim: least_point does not move along cones, but the conic method without the objective
  // ends inside them where it can. Its point, brought back onto the rows if it misses one (a disc and a row that have 1e-6
  // of the row's side in common: the tangents' LPs failed numerically and gave no point).
  const auto conic_point = [&] {
    const double left = point_time();
    if (!point_fix || static_cast<Index>(conic_x.size()) < n || !(left > 0.0)) return false;
    std::vector<double> x(conic_x.begin(), conic_x.begin() + n);
    for (Index j = 0; j < n; ++j) {
      if (!std::isfinite(x[j])) return false;
      x[j] = std::clamp(x[j], model.col_lb[j], model.col_ub[j]);
    }
    const double miss = quad_point_miss(model, x).miss;
    QuadPointFix fix;
    const bool point = near(x) || (bring_back_quad_point(model, x, left, &fix) && near(x));
    mr.lp_iterations += fix.pivots;
    log.log(1, "The conic method's point misses a row by %.3g: %s (MILP_QUAD_RAY_POINT=3; %d rounds, %lld pivots)\n", miss,
            point ? "a feasible point, so UNBOUNDED" : "no point within 1e-6 was found next to it", fix.rounds, fix.pivots);
    if (!point) return false;
    x.resize(static_cast<size_t>(p.num_cols()), 0.0);
    p.set_epigraph(x);
    mr.x = std::move(x);
    return true;
  };
  bool empty = false;  // it is proven
  // A way down is known (quad_ray's direction, or with MILP_QUAD_RAY_POINT=3 the conic method's certificate): mr becomes
  // UNBOUNDED with a feasible point only, INFEASIBLE with a proof only (from 2 on, `judged`), else INF_OR_UNBD.
  const auto unbounded_with_point = [&](bool judged) {
    bool point = any_point();
    log.log(1, "Search without the objective (MILP_QUAD_RAY_POINT): %s\n",
            point ? "a feasible point, so UNBOUNDED" : "no feasible point is known");
    empty = !point && judged && proven_empty();
    if (!point && !empty && cone_claim) point = conic_point();
    if (!point && !empty && judged) point = least_point();
    mr.status = point ? Status::Unbounded : empty ? Status::Infeasible : Status::InfeasibleOrUnbounded;
    mr.has_solution = point;
    mr.bound = empty ? kInf : -kInf;
  };
  // MILP_OA_START_HOLDS (above). Not with `limited`: the conic point that holds is taken at the end there.
  const auto start_refutes = [&] {
    if (products || limited || mr.status != Status::Infeasible || opts.start.empty() || !oa_start_holds_enabled()) return;
    std::vector<double> kept = opts.start;
    for (Index j = 0; j < n; ++j) {
      if (!p.is_int[j]) continue;
      if (std::abs(kept[j] - std::round(kept[j])) > 1e-6) return;
      kept[j] = std::round(kept[j]);
    }
    if (!near(kept)) return;
    p.set_epigraph(kept);
    const auto value = [&](const std::vector<double>& x) {
      return sense * model.objective_value({x.begin(), x.begin() + n});
    };
    const double z = value(kept);
    log.log(1, "The search closed as infeasible, but its start holds on the model (objective %.10g): the search again "
               "without the start (MILP_OA_START_HOLDS)\n", sense * z);
    opts.start.clear();
    const long long nodes = mr.nodes, iterations = mr.lp_iterations;
    mr = branch_and_bound(p, params, log, timer, opts);
    mr.nodes += nodes, mr.lp_iterations += iterations;
    if (mr.status == Status::Unbounded || mr.status == Status::InfeasibleOrUnbounded) return;  // MILP_QUAD_RAY's
    const double allowed =
        std::max({params.mip_abs_gap, params.mip_rel_gap * std::abs(z), 1e-9 * std::max(1.0, std::abs(z))});
    if (mr.has_solution && value(mr.x) <= z + allowed) return;
    // (A bound above the start's objective is refuted by it, so it says nothing.)
    const bool refuted = mr.status == Status::Infeasible || mr.bound > z + allowed;
    if (refuted) mr.bound = -kInf;
    if (refuted && (mr.status == Status::Infeasible || mr.status == Status::Optimal)) mr.status = Status::NumericalError;
    if (mr.status == Status::Optimal && z - mr.bound > allowed) mr.status = Status::NumericalError;
    log.log(1, "  no point as good as the start: the start is the solution, %s\n", to_string(mr.status));
    mr.x = std::move(kept);
    mr.has_solution = true;
    mr.bound = std::min(mr.bound, z);
  };
  start_refutes();
  // (quad_ray is not asked about the claim: it cannot prove every way down a cone, and right answers would be lost.)
  if (cone_claim) unbounded_with_point(true);
  // MILP_QUAD_RAY_PRODUCT: a model with products too, unless the search has proven its ray on them itself. (Without a
  // quadratic row its claim is right: there are no implications then, and a ray of the LP with every factor bounded lies in
  // the linear rows.)
  const bool product_rays = products && !p.quad_rows.empty() && quad_ray_product_enabled();
  // MILP_QUAD_RAY_SWITCHED: product_ray without products too, where there are cones and quad_ray has no proof.
  const bool cone_rays = !products && !cone_claim && quad_ray_switched_enabled() &&
                         std::any_of(p.quad_rows.begin(), p.quad_rows.end(), [](const QuadRow& q) { return q.cone; });
  const char* const ray_switch = products    ? "MILP_QUAD_RAY_PRODUCT"
                                 : cone_rays ? "MILP_QUAD_RAY_SWITCHED"
                                             : "MILP_QUAD_RAY";
  for (int round = 0; (products ? product_rays && !mr.exact_ray : !cone_claim && quad_ray_enabled()) &&
                      (mr.status == Status::Unbounded || mr.status == Status::InfeasibleOrUnbounded);
       ++round) {
    const double left = params.time_limit - timer.elapsed();
    const work::StopScope scope(products || cone_rays ? opts.work_stop : -1);  // the proof's LPs and the search again
    QuadRay ray = products ? product_ray(p, own_rows, {mr.claim_x, mr.has_solution ? mr.x : std::vector<double>()}, left)
                           : quad_ray(p, own_rows, nullptr, p.col_lb, p.col_ub, mr.x, std::max(1.0, left));
    if (cone_rays && ray.verdict != QuadRay::Proven) {
      // A way down with the switches of a point is the model's only if that point holds; it then stands for the answer.
      std::vector<std::vector<double>> hold;
      for (const std::vector<double>* x : {&mr.claim_x, &mr.x}) {
        if (near(*x)) hold.push_back(*x);
      }
      ray = product_ray(p, own_rows, hold, params.time_limit - timer.elapsed());
      if (ray.verdict == QuadRay::Proven && !ray.from.empty()) {
        if (!(mr.has_solution && near(mr.x))) {
          mr.x = ray.from;
          p.set_epigraph(mr.x);
        }
        mr.has_solution = true;
        mr.status = Status::Unbounded;
        mr.bound = -kInf;
      }
    }
    if (ray.verdict == QuadRay::Proven) {
      log.log(1, "Unbounded: a %s of the model's own rows and quadratic terms (%s)\n", ray.curve ? "curve" : "direction",
              ray_switch);
      if (products) break;  // (the steps to a point below know no products: the search's point stands, as without the switch)
      // MILP_QUAD_RAY_POINT (T-0868): the search has no point (its root's sub-MIP without the objective found none, or
      // was undecided): ask the search without the objective, as the late check below does.
      // At 2 (T-1010) also where it has one that misses the rows: "feasible" there is relative to their terms.
      const bool judged = quad_ray_point_level() > 1;
      const bool far_out = judged && mr.status == Status::Unbounded && !(mr.has_solution && near(mr.x));
      if (far_out && mr.has_solution) {
        log.log(1, "The search's point misses a row by %.3g: UNBOUNDED needs one that holds (MILP_QUAD_RAY_POINT)\n",
                quad_point_miss(model, {mr.x.begin(), mr.x.begin() + n}).miss);
      }
      if ((mr.status == Status::InfeasibleOrUnbounded && point_on) || far_out) unbounded_with_point(judged);
      break;
    }
    const char* what = ray.verdict == QuadRay::None ? "no direction or curve of the model falls without end"
                                                    : "no direction proven";
    if (round == kQuadRayRounds || !(left > 0.0)) {
      mr.status = left > 0.0 ? Status::NumericalError : Status::TimeLimit;
      mr.bound = -kInf;
      log.log(1, "Unbounded linear relaxation, %s (%s): not an answer\n", what, ray_switch);
      break;
    }
    std::vector<double> centre = mr.x;
    if (static_cast<Index>(centre.size()) != p.num_cols()) {
      centre.assign(static_cast<size_t>(p.num_cols()), 0.0);
      for (Index j = 0; j < p.num_cols(); ++j) centre[j] = std::clamp(0.0, p.col_lb[j], p.col_ub[j]);
    }
    // Here and in the search: the tangents are far out.
    for (QuadRow& q : p.quad_rows) q.cone_own_side = products || cone_rays;
    const int added = bounding_tangents(p, ray, centre, round);
    log.log(1, "Unbounded linear relaxation, %s (%s): %d tangents to bound it, the search again\n", what, ray_switch, added);
    // Tangents this far out have terms that cancel, and within tolerances the search would close on them (OPTIMAL with 4e13
    // for 1e-5): from here the epigraph row is exact and an open gap is no answer, as with MILP_OA_EXACT=1.
    for (QuadRow& q : p.quad_rows) q.exact = q.exact || q.epigraph >= 0;
    bounded_by_tangents = true;
    // The start's objective bounds the search even if the new tangents refuse the point, and the search's tolerance is
    // relative to a quadratic row's terms: with x of 1e9 a point of objective -8e9 passed where the optimum is 0, and
    // the answer was INFEASIBLE (T-0857). Only a point that holds starts the search again.
    if (mr.has_solution && holds(mr.x)) {
      opts.start = mr.x;
      p.set_epigraph(opts.start);
    } else if (!opts.start.empty() && !holds(opts.start)) {
      opts.start.clear();
    }
    const long long nodes = mr.nodes, iterations = mr.lp_iterations;
    mr = branch_and_bound(p, params, log, timer, opts);
    mr.nodes += nodes, mr.lp_iterations += iterations;
    start_refutes();
  }
  // The conic method's claim was put aside above, and the first tangents bound the relaxation, so no round asked whether it
  // is true: along a curve with x of 1e7 and terms of 1e15 the search closed within tolerances on a point of the way down
  // (OPTIMAL -4700, T-0857). Asked here. With a way down any feasible point makes the model UNBOUNDED: the search's, or one
  // of a search without the objective (any_point).
  // MILP_QUAD_DESCENT: an OPTIMAL is asked too, claim or not: 10 of T-0857's 553 models along a curve only closed on
  // tangents that bounded the relaxation (the conic method had failed, so nothing was claimed).
  const bool ask = descent && mr.status == Status::Optimal && !bounded_by_tangents;
  if ((r.unbounded_refused || ask) && !bounded_by_tangents && mr.status != Status::Infeasible &&
      mr.status != Status::Unbounded && mr.status != Status::InfeasibleOrUnbounded) {
    bool point = mr.has_solution && feasible(mr.x);
    const auto left = [&] { return std::max(1.0, params.time_limit - timer.elapsed()); };
    QuadRay::Verdict verdict = QuadRay::None;
    if (point || mr.status == Status::Optimal || mr.status == Status::NumericalError) {
      verdict = r.unbounded_refused ? quad_ray(p, own_rows, nullptr, p.col_lb, p.col_ub, mr.x, left()).verdict
                                    : descent_left(mr.x, true);
    }
    if (verdict == QuadRay::Unknown && ask) {
      log.log(1, "No answer whether a way down is left (MILP_QUAD_DESCENT): OPTIMAL is not one\n");
      mr.status = Status::NumericalError;
    }
    if (verdict == QuadRay::Proven) {
      if (!point) point = any_point();
      log.log(1, "%s: the model's own rows and quadratic terms leave a way down without end (%s)%s\n",
              r.unbounded_refused ? "The conic method's claim holds" : "Not OPTIMAL",
              r.unbounded_refused ? "MILP_QUAD_RAY" : "MILP_QUAD_DESCENT", point ? "" : ", but no feasible point is known");
      mr.status = point ? Status::Unbounded : Status::InfeasibleOrUnbounded;
      mr.has_solution = point;
      mr.bound = -kInf;
    }
  }
  if (r.infeasible_refused && !empty &&
      (mr.status == Status::Infeasible ||
       (!quad_ray_enabled() && (mr.status == Status::Unbounded || mr.status == Status::InfeasibleOrUnbounded)))) {
    // MILP_CONIC_INFEAS: in place of the refused claim another one without a proof. An unbounded linear relaxation's ray need
    // not be the model's, whose tangents end somewhere (with MILP_QUAD_RAY it has a proof); an infeasible one has tangents
    // within tolerances, and was INFEASIBLE where a point had refuted the claim. Nor after a claim left open: the point that
    // was not found may be there (where there is none, planted models lost their answer at margins of 1e-6 of the data only).
    // (After the MILP_QUAD_RAY block above: it answers INFEASIBLE only with a proof (`empty`), so the last word is this.)
    log.log(1, "%s linear relaxation after a refused infeasibility claim (MILP_CONIC_INFEAS): not an answer\n",
            mr.status == Status::Infeasible ? "Infeasible" : "Unbounded");
    mr.status = Status::NumericalError;
    mr.bound = -kInf;
  }
  r.status = mr.status;
  r.has_solution = mr.has_solution;
  if (mr.has_solution) {
    r.x.assign(mr.x.begin(), mr.x.begin() + n);
    r.objective = model.objective_value(r.x);
  }
  r.bound = sense * mr.bound;
  r.unbounded_refused = r.unbounded_refused || bounded_by_tangents;
  // MILP_QP_BOUND=2 (T-0798): the search began at a conic point of reduced accuracy that holds. Its tolerance on a
  // quadratic row is relative to the row's terms, so its own point can miss the row where the conic point did not (by
  // 0.06 with terms of 1e6 on T-0857's generator, and the point brought back then lay 0.06 from the bound). The conic
  // point is the answer where the search's bound proves it, by the measure of the duals' proof above.
  if (!held.empty() && r.status == Status::Optimal && r.has_solution && !r.unbounded_refused && !holds(r.x) &&
      holds(held)) {
    const double f = p.exact_epigraph() ? model.exact_objective_value(0, held) : model.objective_value(held);
    const double gap = sense * (f - r.bound);
    const double allowed =
        std::max(std::max(params_in.mip_rel_gap, kQpGapTol) * std::max(1.0, std::abs(f)), params_in.mip_abs_gap);
    if (std::isfinite(gap) && std::abs(gap) <= allowed) {
      log.log(1, "  the search's point misses a quadratic row by %.3g; the conic point holds, and the search's bound "
              "proves it within %.3g (MILP_QP_BOUND): objective %.10g, bound %.10g\n",
              quad_point_miss(model, r.x).miss, gap, f, r.bound);
      r.x = held;
      r.objective = f;
      if (gap < 0.0) r.bound = f;
    }
  }
  // MILP_QP_BOUND=3: the allowance above is used up (IterationLimit is opts.work_stop, set there, or the caller's work limit
  // (qp_limit_on), which stays the status; TimeLimit may be the caller's), or the search has no point where the conic
  // method's holds.
  const bool used_up = r.status == Status::IterationLimit ||
                       (r.status == Status::TimeLimit && timer.elapsed() < params_in.time_limit);
  const bool no_point = !r.has_solution && (r.status == Status::NumericalError || r.status == Status::Infeasible);
  if (limited && (used_up || no_point) && !interrupted()) {
    if (sense * (held_bound - r.bound) > 0.0) r.bound = held_bound;
    if (!r.has_solution || !holds(r.x) || sense * (model.objective_value(held) - r.objective) <= 0.0) {
      r.has_solution = true;
      r.x = held;
      r.objective = model.objective_value(held);
    }
    if (qp_work_stopped()) {
      r.status = Status::IterationLimit;
    } else {
      r.status = Status::NumericalError;
      log.log(1, "WARNING: neither the duals nor the outer approximation prove the conic method's point (MILP_QP_BOUND): the "
                 "status is numerical trouble, objective %.10g, bound %.10g\n",
              r.objective, r.bound);
    }
  }
  if (p.exact_epigraph()) {
    r.oa_exact = true;
    if (r.has_solution) r.objective = model.exact_objective_value(0, r.x);
    // Before a caller acts on the status: the race stops its other arm on an OPTIMAL.
    // A search repeated for MILP_QUAD_RAY: no LP over the tangents knows the objective better than its terms' rounding.
    if (bounded_by_tangents && r.has_solution) r.bound -= sense * objective_rounding(p, mr.x);
    refuse_open_gap(model, params_in, r, log);
  }
  r.stats.nodes = mr.nodes;
  r.stats.lp_iterations = mr.lp_iterations;
  r.stats.root_bound = sense * mr.root_bound;
  r.stats.time = timer.elapsed();
  // (With products the columns include theirs: solve_spatial asks, on its own model.)
  if (!products) start_beats_answer(model, params_in, st, false, r, log);
  return r;
}

// Bounds from the quadratic rows themselves (any convexity), for the columns with a square term: in a row
//   lo <= c x^2 + B x + R <= hi,  B = a_k + sum_j c_kj x_j,  R = the terms without x,
// with B and R in intervals from the other columns' bounds, c > 0 gives c x^2 - beta |x| <= hi - min R (beta =
// max |B|), so |x| <= (beta + sqrt(beta^2 + 4 c U)) / (2 c) with U = max(hi - min R, 0); c < 0 the same from the
// lower side. A few passes (a new bound makes other intervals finite). Returns the number of bounds tightened.
size_t quad_row_bounds(const Model& model, std::vector<double>& lo, std::vector<double>& hi) {
  const Index n = model.num_cols(), m = model.num_rows();
  const SparseMatrix At = model.A.transpose();
  std::vector<std::vector<size_t>> terms(static_cast<size_t>(m));
  for (size_t k = 0; k < model.qr_val.size(); ++k) {
    if (model.qr_val[k] != 0.0) terms[model.qr_row[k]].push_back(k);
  }
  auto mul = [](double a, double b) { return a == 0.0 || b == 0.0 ? 0.0 : a * b; };
  struct Iv {
    double l = 0.0, u = 0.0;
    void add(double a, double b) { l += a, u += b; }
  };
  // c * x_i * x_j over the bounds.
  auto term_iv = [&](double c, Index i, Index j) {
    double a, b;
    if (i == j) {
      a = lo[i] <= 0.0 && hi[i] >= 0.0 ? 0.0 : std::min(mul(lo[i], lo[i]), mul(hi[i], hi[i]));
      b = std::max(mul(lo[i], lo[i]), mul(hi[i], hi[i]));
    } else {
      const double v[4] = {mul(lo[i], lo[j]), mul(lo[i], hi[j]), mul(hi[i], lo[j]), mul(hi[i], hi[j])};
      a = *std::min_element(v, v + 4), b = *std::max_element(v, v + 4);
    }
    return c >= 0 ? Iv{mul(c, a), mul(c, b)} : Iv{mul(c, b), mul(c, a)};
  };
  size_t found = 0;
  for (int pass = 0; pass < 10; ++pass) {
    bool any = false;
    for (Index r = 0; r < m; ++r) {
      if (terms[r].empty() || terms[r].size() > 5000) continue;
      for (const size_t kk : terms[r]) {
        if (model.qr_i[kk] != model.qr_j[kk]) continue;
        const Index x = model.qr_i[kk];
        const double c = model.qr_val[kk];
        Iv B, R;
        for (Index p = At.begin(r); p < At.end(r); ++p) {
          const Index j = At.index[p];
          const double a = At.value[p];
          if (j == x) B.add(a, a);
          else R.add(a >= 0 ? mul(a, lo[j]) : mul(a, hi[j]), a >= 0 ? mul(a, hi[j]) : mul(a, lo[j]));
        }
        for (const size_t t : terms[r]) {
          if (t == kk) continue;
          const Index i = model.qr_i[t], j = model.qr_j[t];
          const double v = model.qr_val[t];
          if (i == x || j == x) {
            const Index o = i == x ? j : i;
            B.add(v >= 0 ? mul(v, lo[o]) : mul(v, hi[o]), v >= 0 ? mul(v, hi[o]) : mul(v, lo[o]));
          } else {
            const Iv iv = term_iv(v, i, j);
            R.add(iv.l, iv.u);
          }
        }
        if (std::isnan(B.l) || std::isnan(B.u) || !is_finite(B.l) || !is_finite(B.u)) continue;
        const double beta = std::max(std::abs(B.l), std::abs(B.u));
        // c x^2 + B x <= U (c > 0), or -c x^2 - B x <= U (c < 0).
        double U;
        if (c > 0) {
          if (!is_finite(model.row_ub[r]) || std::isnan(R.l) || !is_finite(R.l)) continue;
          U = model.row_ub[r] - R.l;
        } else {
          if (!is_finite(model.row_lb[r]) || std::isnan(R.u) || !is_finite(R.u)) continue;
          U = R.u - model.row_lb[r];
        }
        const double ac = std::abs(c);
        double bnd = (beta + std::sqrt(beta * beta + 4.0 * ac * std::max(U, 0.0))) / (2.0 * ac);
        bnd += 1e-9 * std::max(1.0, bnd);
        const bool integer = model.col_type[x] == VarType::Integer || model.col_type[x] == VarType::Binary;
        if (integer) bnd = std::floor(bnd + 1e-9);
        // Only clear gains: a bound that was infinite, or 0.1% of the domain.
        const double gain = is_finite(hi[x] - lo[x]) ? 1e-3 * (hi[x] - lo[x]) : 0.0;
        if (bnd < hi[x] - gain && bnd >= lo[x]) hi[x] = bnd, ++found, any = true;
        if (-bnd > lo[x] + gain && -bnd <= hi[x]) lo[x] = -bnd, ++found, any = true;
      }
    }
    if (!any) break;
  }
  (void)n;
  return found;
}

// Bounds of the columns `open` from the convex part of the model (its linear and convex quadratic rows, integers
// relaxed; `bad`: the rows that are not of it), by minimizing and maximizing the column there where lo or hi is infinite.
// A circle x^2 + y^2 <= 4 bounds x and y, and no linear row says so. At most 200 columns and a tenth of the time limit.
// Returns the number of bounds found.
size_t convex_part_bounds(const Model& model, const std::vector<char>& bad, const std::vector<Index>& open,
                          const SolverParams& params, const Timer& timer, std::vector<double>& lo, std::vector<double>& hi) {
  size_t found = 0;
  if (open.empty() || open.size() > 200) return found;
  Model R = model;
  R.q_row.clear(), R.q_col.clear(), R.q_val.clear();
  R.remove_rows(bad);
  R.compact_qrows();
  for (VarType& t : R.col_type) t = VarType::Continuous;
  R.col_lb = lo, R.col_ub = hi;
  R.sense = ObjSense::Minimize;
  R.obj_offset = 0.0;
  SolverParams rp = params;
  rp.verbosity = 0;
  rp.threads = 1;
  const double budget = timer.elapsed() + 0.1 * std::max(0.0, params.time_limit - timer.elapsed());
  for (const Index j : open) {
    for (const double dir : {1.0, -1.0}) {
      if (dir > 0 ? is_finite(lo[j]) : is_finite(hi[j])) continue;
      if (timer.elapsed() >= budget) break;
      std::fill(R.obj.begin(), R.obj.end(), 0.0);
      R.obj[j] = dir;
      rp.time_limit = budget - timer.elapsed();
      const SolveResult rr = solve(R, rp);
      if (rr.status != Status::Optimal || !std::isfinite(rr.bound)) continue;
      // The dual bound, widened by the solve's tolerance.
      const double b = rr.bound - 1e-6 * std::max(1.0, std::abs(rr.bound));
      if (dir > 0) lo[j] = b; else hi[j] = -b;
      R.col_lb[j] = lo[j], R.col_ub[j] = hi[j];
      ++found;
    }
  }
  return found;
}

// Nonconvex quadratic models (v0.10; MILP_SPATIAL=0: off, the model is then reported NONCONVEX as before): spatial
// branch-and-bound. Every product x_i x_j of a quadratic row that is not convex, and of the objective if that is not
// convex, becomes a column w with McCormick rows over the factors' bounds (a square: its secant and three tangents);
// the rows and the objective are then linear in the w. Convex quadratic rows and a convex objective stay as they
// are (outer approximation). The search keeps w = x_i x_j by McCormick rows of each node's bounds and by branching
// on the factors, continuous ones included (MipProblem::bilinear). A factor without finite bounds (the linear rows'
// implied bounds count) has only the McCormick rows its finite bounds give, until branching bounds it. nullopt with
// the reason if the model has logical constraints or nothing in it is nonconvex.
std::optional<SolveResult> solve_spatial(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                         const Timer& timer, const Logger& log, IncumbentTracer* tracer, std::string& why) {
  if (model.has_logical()) {
    why = "logical constraints";
    return std::nullopt;
  }
  const Index n = model.num_cols(), m = model.num_rows();
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  std::vector<char> quad, bad;
  bool obj_bad = false;
  {
    std::vector<QuadRow> rows;
    size_t cones = 0;
    std::string w;
    build_quad_rows(model, quad, rows, cones, w, &bad);
    if (model.has_quadratic()) {
      SparseMatrix Q = model.q_lower();
      for (double& v : Q.value) v *= sense;
      obj_bad = !taken_as_convex(check_convexity(Q));
    }
  }
  if (!obj_bad && std::find(bad.begin(), bad.end(), 1) == bad.end()) {
    why = "nothing nonconvex";
    return std::nullopt;
  }
  // The worst row violation of a point on the model as given, with its products computed from the factors: each row
  // relative to the size of its terms. Integer columns are set to their rounded values first (integral within the
  // tolerance is not enough when the other factor of a product is huge).
  auto rel_violation = [&](std::vector<double>& x) {
    for (Index j = 0; j < n; ++j) {
      if (model.col_type[j] != VarType::Continuous) x[j] = std::round(x[j]);
    }
    const std::vector<double> act = model.row_activity(x);
    std::vector<double> scale(static_cast<size_t>(m), 1.0);
    for (size_t k = 0; k < model.qr_val.size(); ++k) {
      double& sc = scale[model.qr_row[k]];
      sc = std::max(sc, std::abs(model.qr_val[k] * x[model.qr_i[k]] * x[model.qr_j[k]]));
    }
    double worst = 0.0;
    for (Index i = 0; i < m; ++i) {
      const double v = std::max((model.row_lb[i] - act[i]) / scale[i], (act[i] - model.row_ub[i]) / scale[i]);
      worst = v <= worst ? worst : std::isnan(v) ? kInf : v;
    }
    for (const double v : x) {
      if (!std::isfinite(v)) worst = kInf;
    }
    return worst;
  };
  // MILP_SPATIAL_POINT (see spatial_point_enabled): r's point (integers rounded, values finite) by the judges' rule,
  // moved onto the rows if it misses. settle: the status follows the moved point here (else the caller rules it). False
  // if the point is refused.
  auto verify_point = [&](SolveResult& r, bool settle) {
    g_spatial_point.checked.fetch_add(1);
    const QuadPointMiss before = quad_point_miss(model, r.x);
    if (before.holds) {
      g_spatial_point.held.fetch_add(1);
      return true;
    }
    const std::string where = before.row < 0                          ? "a bound"
                              : model.row_names[before.row].empty() ? "row " + std::to_string(before.row)
                                                                     : "row " + model.row_names[before.row];
    std::vector<double> x = r.x;
    QuadPointFix fix;
    // The time limit may be what ended the search: a second then, for a few pivots (as MILP_QC_POINT).
    const bool found = bring_back_quad_point(model, x, std::max(1.0, params.time_limit - timer.elapsed()), &fix);
    r.stats.lp_iterations += fix.pivots;
    const double objective = found ? model.objective_value(x) : kInf;
    if (!found || !std::isfinite(objective)) {
      log.log(1, "ERROR: the solution misses %s by %.3g (absolute, MILP_SPATIAL_POINT), and no point that holds was "
                 "found next to it (%d rounds, %lld pivots); discarded\n",
              where.c_str(), before.miss, fix.rounds, fix.pivots);
      g_spatial_point.refused.fetch_add(1);
      return false;
    }
    const double old = r.objective;
    r.x = std::move(x);
    r.objective = objective;
    g_spatial_point.brought.fetch_add(1);
    log.log(1, "The solution missed %s by %.3g and was brought back (MILP_SPATIAL_POINT): now %.3g, %d rounds, %lld "
               "pivots; the objective moved by %.3g to %.10g\n",
            where.c_str(), before.miss, quad_point_miss(model, r.x).miss, fix.rounds, fix.pivots,
            sense * (r.objective - old), r.objective);
    if (!settle) return true;
    // MILP_QC_POINT's rule (quad_point.cpp, correct_point): better than the bound by more than the gap, one of the two is
    // wrong; and a gap open after the move is one the search did not close.
    const double beyond = sense * (r.bound - r.objective), size = std::abs(r.objective);
    const bool contradicts = beyond > std::max({params.mip_abs_gap, params.mip_rel_gap * size, 1e-9 * std::max(1.0, size)});
    if (beyond > 0.0) r.bound = r.objective;
    if (r.status == Status::Optimal && (contradicts || gap_left_open(model, params, r))) {
      log.log(1, "WARNING: the moved point's objective %.10g is not within the requested gap of the bound %.10g: the "
                 "status is numerical trouble\n",
              r.objective, r.bound);
      r.status = Status::NumericalError;
      g_spatial_point.numeric.fetch_add(1);
    }
    return true;
  };
  // A solution against the model as given: no answer rather than a wrong one.
  auto verify = [&](SolveResult& r, bool settle) {
    const bool point = spatial_point_enabled();
    const double worst = point ? 0.0 : rel_violation(r.x);  // (it rounds the integers)
    if (point) {
      for (Index j = 0; j < n; ++j) {
        if (model.col_type[j] != VarType::Continuous) r.x[j] = std::round(r.x[j]);
      }
    }
    r.objective = model.objective_value(r.x);
    bool finite = std::isfinite(r.objective);
    for (const double v : r.x) finite = finite && std::isfinite(v);
    // MILP_INC_FINITE (T-0203): nor a value beyond 1e30 or an objective not finite (a point on an improving ray, e.g.
    // at DBL_MAX: no optimum). The objective's magnitude is the search's test (it knows the direction and the bounds).
    if (incumbent_finite_check() && beyond_incumbent_limits(r.x, r.objective, false)) {
      log.log(1, "ERROR: the solution's objective %.10g or a value is beyond %.0e (MILP_INC_FINITE); discarded\n",
              r.objective, kIncumbentLimit);
      r.has_solution = false;
      r.x.clear();
      r.status = Status::NumericalError;
    } else if (point) {
      if (!finite) log.log(1, "ERROR: the solution's objective or a value is not finite; discarded\n");
      std::vector<double> y = r.x;
      if (finite && !(rel_violation(y) <= 1.5e-6)) g_spatial_point.relative.fetch_add(1);  // refused without the switch
      if (!finite || !verify_point(r, settle)) {
        r.has_solution = false;
        r.x.clear();
        r.status = Status::NumericalError;
      }
    } else if (!(worst <= 1.5e-6) || !std::isfinite(r.objective)) {
      // The products' tolerances added up in some row.
      log.log(1, "ERROR: the solution violates a row of the model by %.2e (relative to the row's terms); discarded\n", worst);
      r.has_solution = false;
      r.x.clear();
      r.status = Status::NumericalError;
    }
  };
  // Bounds of the factors: the columns' own, tightened by the linear rows.
  std::vector<double> lo = model.col_lb, hi = model.col_ub;
  {
    Model lin = model;
    lin.q_row.clear(), lin.q_col.clear(), lin.q_val.clear();
    lin.qr_row.clear(), lin.qr_i.clear(), lin.qr_j.clear(), lin.qr_val.clear();
    lin.remove_rows(quad);
    implied_bounds(lin, lo, hi);
    for (Index j = 0; j < n; ++j) {
      lo[j] = std::max(lo[j], model.col_lb[j]), hi[j] = std::min(hi[j], model.col_ub[j]);
      if (lo[j] > hi[j]) lo[j] = hi[j] = model.col_lb[j] > hi[j] ? model.col_lb[j] : hi[j];  // crossed within rounding
    }
  }
  {
    const size_t found = quad_row_bounds(model, lo, hi);
    if (found > 0) log.log(1, "  %zu bounds from the quadratic rows' square terms\n", found);
  }
  // A factor still without a finite bound: the bound from the convex part of the model.
  {
    std::vector<char> factor(static_cast<size_t>(n), 0);
    for (size_t k = 0; k < model.qr_val.size(); ++k) {
      if (model.qr_val[k] != 0.0 && bad[model.qr_row[k]]) factor[model.qr_i[k]] = factor[model.qr_j[k]] = 1;
    }
    if (obj_bad) {
      for (size_t k = 0; k < model.q_val.size(); ++k) {
        if (model.q_val[k] != 0.0) factor[model.q_row[k]] = factor[model.q_col[k]] = 1;
      }
    }
    std::vector<Index> open;
    for (Index j = 0; j < n; ++j) {
      if (factor[j] && (!is_finite(lo[j]) || !is_finite(hi[j]))) open.push_back(j);
    }
    const size_t found = convex_part_bounds(model, bad, open, params, timer, lo, hi);
    if (found > 0) log.log(1, "  %zu bounds of unbounded factors from the convex part of the model\n", found);
  }
  quad_row_bounds(model, lo, hi);
  // With the bounds found, every nonconvex product may have a binary factor and a bounded other one: then the
  // products are linearized exactly and the model is a MILP (or a convex model) for the usual routes, with their
  // presolve and cuts. A general integer factor with a small range counts after its binary expansion
  // (x = l + sum c_k b_k, so z x = l z + sum c_k z b_k; QPLIB_3496: continuous columns, bounded only by linear
  // rows, times integers in [0, 4]). MILP_SPATIAL_LINEARIZE=0: off.
  {
    static const bool kOn = [] { const char* e = std::getenv("MILP_SPATIAL_LINEARIZE"); return !(e && e[0] == '0'); }();
    Model T = model;
    T.col_lb = lo, T.col_ub = hi;
    const BinaryProducts bp{T, true};
    auto bounded = [&](Index j) { return is_finite(lo[j]) && is_finite(hi[j]); };
    auto int_lo = [&](Index j) { return std::ceil(lo[j] - 1e-9); };
    auto range = [&](Index j) {  // of an integer column that can be expanded, else -1
      if (T.col_type[j] == VarType::Continuous || !bounded(j) || bp.binary(j) || bp.fixed(j)) return -1.0;
      const double r = std::floor(hi[j] + 1e-9) - int_lo(j);
      return r >= 1.0 && r <= 255.0 ? r : -1.0;
    };
    std::vector<char> expand(static_cast<size_t>(n), 0);
    bool all = kOn;
    size_t open_terms = 0;
    auto visit = [&](Index i, Index j) {
      if (!all || bp.linearizable(i, j)) return;
      ++open_terms;
      if (expand[i] || expand[j]) return;
      const double ri = bp.bounded(j) ? range(i) : -1.0, rj = bp.bounded(i) ? range(j) : -1.0;
      if (ri < 0.0 && rj < 0.0) all = false;
      else expand[(rj < 0.0 || (ri >= 0.0 && ri < rj)) ? i : j] = 1;
    };
    for (size_t k = 0; k < model.qr_val.size(); ++k) {
      if (model.qr_val[k] != 0.0 && bad[model.qr_row[k]]) visit(model.qr_i[k], model.qr_j[k]);
    }
    if (obj_bad) {
      for (size_t k = 0; k < model.q_val.size(); ++k) {
        if (model.q_val[k] != 0.0) visit(model.q_row[k], model.q_col[k]);
      }
    }
    const bool expanding = all && std::find(expand.begin(), expand.end(), 1) != expand.end();
    if (all && !expanding && lo == model.col_lb && hi == model.col_ub) all = false;  // nothing new: the routes had it
    if (std::getenv("MILP_SPATIAL_DEBUG")) {
      std::fprintf(stderr, "spatial linearize: %zu terms without a binary factor, expansion %d, applies %d\n", open_terms,
                   static_cast<int>(expanding), static_cast<int>(all));
    }
    if (all && expanding) {
      // The expansion columns and their defining rows; the terms of the nonconvex rows (and objective) rewritten.
      std::vector<Index> J, I;
      std::vector<double> V;
      for (Index j = 0; j < n; ++j) {
        for (Index k = T.A.begin(j); k < T.A.end(j); ++k) J.push_back(j), I.push_back(T.A.index[k]), V.push_back(T.A.value[k]);
      }
      std::vector<std::vector<std::pair<Index, double>>> bits(static_cast<size_t>(n));  // (column, coefficient)
      Index col = n, row = m;
      for (Index j = 0; j < n; ++j) {
        if (!expand[j]) continue;
        const double l = int_lo(j), r = range(j);
        T.col_lb[j] = l, T.col_ub[j] = l + r;
        T.row_names.push_back("_bx" + std::to_string(j));
        T.row_lb.push_back(l), T.row_ub.push_back(l);
        J.push_back(j), I.push_back(row), V.push_back(1.0);
        double sum = 0.0;
        for (double c = 1.0; sum < r; c *= 2.0) {
          const double ck = std::min(c, r - sum);
          sum += ck;
          bits[j].emplace_back(col, ck);
          T.col_names.push_back("_b" + std::to_string(j) + "_" + std::to_string(bits[j].size()));
          T.obj.push_back(0.0);
          T.col_lb.push_back(0.0), T.col_ub.push_back(1.0);
          T.col_type.push_back(VarType::Integer);
          J.push_back(col), I.push_back(row), V.push_back(-ck);
          ++col;
        }
        ++row;
      }
      std::vector<Index> qr, qi, qj;
      std::vector<double> qv;
      for (size_t k = 0; k < T.qr_val.size(); ++k) {
        const Index r = T.qr_row[k], i = T.qr_i[k], j = T.qr_j[k];
        const double c = T.qr_val[k];
        if (c == 0.0) continue;
        if (!bad[r] || (!expand[i] && !expand[j]) || bp.linearizable(i, j)) {
          qr.push_back(r), qi.push_back(i), qj.push_back(j), qv.push_back(c);
          continue;
        }
        const Index e = expand[j] ? j : i, o = expand[j] ? i : j;  // c x_o x_e = c l x_o + sum c c_k x_o b_k
        J.push_back(o), I.push_back(r), V.push_back(c * T.col_lb[e]);
        for (const auto& [bcol, ck] : bits[e]) qr.push_back(r), qi.push_back(bcol), qj.push_back(o), qv.push_back(c * ck);
      }
      T.qr_row.swap(qr), T.qr_i.swap(qi), T.qr_j.swap(qj), T.qr_val.swap(qv);
      if (obj_bad) {
        // 1/2 Q_jj x_j^2 and Q_ij x_i x_j (i > j).
        std::vector<Index> r2, c2;
        std::vector<double> v2;
        for (size_t k = 0; k < T.q_val.size(); ++k) {
          const Index i = T.q_row[k], j = T.q_col[k];
          if (T.q_val[k] == 0.0) continue;
          if ((!expand[i] && !expand[j]) || bp.linearizable(i, j)) {
            r2.push_back(i), c2.push_back(j), v2.push_back(T.q_val[k]);
            continue;
          }
          const double c = i == j ? 0.5 * T.q_val[k] : T.q_val[k];
          const Index e = expand[j] ? j : i, o = expand[j] ? i : j;
          T.obj[o] += c * T.col_lb[e];
          for (const auto& [bcol, ck] : bits[e]) r2.push_back(bcol), c2.push_back(o), v2.push_back(c * ck);
        }
        T.q_row.swap(r2), T.q_col.swap(c2), T.q_val.swap(v2);
      }
      T.A = SparseMatrix::from_triplets(col, row, J, I, V);
    }
    if (all) {
      log.log(1, "  with the implied bounds every nonconvex product has a binary factor%s: linearized\n",
              expanding ? " (small integers by their binary expansion)" : "");
      t_spatial_next = true;  // a row left nonconvex is no error here: the lifting below takes the model
      const std::vector<double> none;
      const std::vector<double>& st = expanding ? none : start;
      SolveResult r = T.has_quadratic_rows() ? solve_oa(T, params, st, timer, log, tracer)
                                             : solve_quadratic(T, params, st, timer, log, tracer);
      t_spatial_next = false;
      if (r.status != Status::NonConvex) {
        if (r.has_solution) {
          r.x.resize(static_cast<size_t>(n));
          r.objective = model.objective_value(r.x);
          verify(r, true);
        }
        if (r.has_duals) {
          r.row_dual.resize(static_cast<size_t>(m));
          r.reduced_cost.resize(static_cast<size_t>(n));
        }
        return r;
      }
    }
  }
  Model L = model;
  std::vector<Bilinear> terms;
  std::vector<MipProblem::LiftedRow> lifted;
  std::map<Index, size_t> lifted_of;  // model row -> its entry in lifted
  // With very many products their root McCormick rows are left out (the search adds a node's rows where a point
  // violates them): QPLIB_8758's 1,072,260 products would be 4.3 million rows, 6.9 GB.
  size_t product_terms = obj_bad ? model.q_val.size() : 0;
  for (size_t k = 0; k < model.qr_val.size(); ++k) product_terms += model.qr_val[k] != 0.0 && bad[model.qr_row[k]];
  const bool root_rows = product_terms <= 50000;
  std::map<std::pair<Index, Index>, Index> wcol;
  std::vector<Index> ti, tj;  // new matrix entries (row, column)
  std::vector<double> tv;
  Index rows_now = m;
  auto new_row = [&](double rlb, double rub, std::initializer_list<std::pair<Index, double>> coef) {
    for (const auto& [j, v] : coef) {
      if (v != 0.0) ti.push_back(rows_now), tj.push_back(j), tv.push_back(v);
    }
    L.row_lb.push_back(rlb);
    L.row_ub.push_back(rub);
    L.row_names.push_back("mc" + std::to_string(rows_now));
    ++rows_now;
  };
  size_t open_factors = 0;  // products with a factor that has an infinite bound
  // a * b for bounds: 0 * inf = 0.
  auto mul = [](double a, double b) { return a == 0.0 || b == 0.0 ? 0.0 : a * b; };
  auto product = [&](Index i, Index j) -> Index {
    if (i < j) std::swap(i, j);
    const auto it = wcol.find({i, j});
    if (it != wcol.end()) return it->second;
    const Index w = L.num_cols();
    const double lx = lo[i], ux = hi[i], ly = lo[j], uy = hi[j];
    const bool flx = is_finite(lx), fux = is_finite(ux), fly = is_finite(ly), fuy = is_finite(uy);
    open_factors += !(flx && fux && fly && fuy);
    double wl, wu;
    if (i == j) {
      wl = lx <= 0.0 && ux >= 0.0 ? 0.0 : std::min(mul(lx, lx), mul(ux, ux));
      wu = std::max(mul(lx, lx), mul(ux, ux));
    } else {
      wl = std::min({mul(lx, ly), mul(lx, uy), mul(ux, ly), mul(ux, uy)});
      wu = std::max({mul(lx, ly), mul(lx, uy), mul(ux, ly), mul(ux, uy)});
    }
    if (!is_finite(wl)) wl = -kInf;
    if (!is_finite(wu)) wu = kInf;
    L.obj.push_back(0.0);
    L.col_lb.push_back(wl);
    L.col_ub.push_back(wu);
    L.col_type.push_back(VarType::Continuous);
    L.col_names.push_back("w" + std::to_string(i) + "_" + std::to_string(j));
    // Each McCormick row needs two of the four bounds: only the rows whose bounds are finite exist (the search
    // adds the others once branching has made the bounds finite).
    if (!root_rows) {
    } else if (i == j) {
      // w <= secant; w >= the tangents at the ends and the middle (the search adds those at its points).
      if (flx && fux) new_row(-kInf, -lx * ux, {{w, 1.0}, {i, -(lx + ux)}});
      const double a = flx ? lx : fux ? ux - 1.0 : -1.0, b = fux ? ux : flx ? lx + 1.0 : 1.0;
      for (const double x0 : {a, 0.5 * (a + b), b}) new_row(-kInf, x0 * x0, {{w, -1.0}, {i, 2.0 * x0}});
    } else {
      if (flx && fly) new_row(-kInf, lx * ly, {{w, -1.0}, {i, ly}, {j, lx}});
      if (fux && fuy) new_row(-kInf, ux * uy, {{w, -1.0}, {i, uy}, {j, ux}});
      if (fux && fly) new_row(-kInf, -ux * ly, {{w, 1.0}, {i, -ly}, {j, -ux}});
      if (flx && fuy) new_row(-kInf, -lx * uy, {{w, 1.0}, {i, -uy}, {j, -lx}});
    }
    terms.push_back({w, i, j});
    wcol[{i, j}] = w;
    return w;
  };
  // The lifted model from the bounds lo / hi (again after the bounds have been tightened below).
  auto lift = [&]() {
  L = model;
  terms.clear(), lifted.clear(), lifted_of.clear(), wcol.clear();
  ti.clear(), tj.clear(), tv.clear();
  rows_now = m;
  open_factors = 0;
  // The rows that are not convex: their products by columns.
  {
    std::vector<Index> qr, qi, qj;
    std::vector<double> qv;
    for (size_t k = 0; k < model.qr_val.size(); ++k) {
      const Index row = model.qr_row[k];
      if (model.qr_val[k] == 0.0) continue;
      if (!bad[row]) {
        qr.push_back(row), qi.push_back(model.qr_i[k]), qj.push_back(model.qr_j[k]), qv.push_back(model.qr_val[k]);
        continue;
      }
      const Index w = product(model.qr_i[k], model.qr_j[k]);
      ti.push_back(row), tj.push_back(w), tv.push_back(model.qr_val[k]);
      const auto [it, fresh] = lifted_of.try_emplace(row, lifted.size());
      if (fresh) lifted.push_back({row, {}});
      lifted[it->second].terms.push_back({w - n, model.qr_val[k]});
    }
    L.qr_row = std::move(qr), L.qr_i = std::move(qi), L.qr_j = std::move(qj), L.qr_val = std::move(qv);
  }
  if (obj_bad) {
    for (size_t k = 0; k < model.q_val.size(); ++k) {
      if (model.q_val[k] == 0.0) continue;
      const Index w = product(model.q_row[k], model.q_col[k]);
      L.obj[w] += (model.q_row[k] == model.q_col[k] ? 0.5 : 1.0) * model.q_val[k];
    }
    L.q_row.clear(), L.q_col.clear(), L.q_val.clear();
  }
  // The bounds found (valid for every feasible point), as the McCormick rows use them.
  for (Index j = 0; j < n; ++j) L.col_lb[j] = lo[j], L.col_ub[j] = hi[j];
  {
    std::vector<Index> J, I;
    std::vector<double> V;
    for (Index j = 0; j < n; ++j) {
      for (Index k = model.A.begin(j); k < model.A.end(j); ++k) J.push_back(j), I.push_back(model.A.index[k]), V.push_back(model.A.value[k]);
    }
    J.insert(J.end(), tj.begin(), tj.end());
    I.insert(I.end(), ti.begin(), ti.end());
    V.insert(V.end(), tv.begin(), tv.end());
    L.A = SparseMatrix::from_triplets(L.num_cols(), rows_now, J, I, V);
  }
  };
  lift();
  size_t squares = 0;
  for (const Bilinear& b : terms) squares += b.x == b.y;
  log.summary("Nonconvex quadratic model: spatial branch-and-bound on %zu products (%zu squares) of %s%zu rows\n",
              terms.size(), squares, obj_bad ? "the objective and " : "",
              static_cast<size_t>(std::count(bad.begin(), bad.end(), 1)));
  if (open_factors > 0) {
    log.log(1, "  %zu products have a factor without finite bounds: no McCormick rows there until branching bounds it\n",
            open_factors);
  }
  // A first solution by fixing and solving (MILP_SPATIAL_FIX=0: off): the columns of a vertex cover of the products'
  // graph fixed at a point's values leave a model without nonconvex terms (every product has a fixed factor), which
  // the usual routes solve; its solution is a solution of the model. From there the cover changes (the columns
  // fixed before are freed first) and the solve repeats while the objective improves. The first point is the
  // optimum of the lifted model's continuous relaxation. A fifth of the time at most.
  // MILP_QUAD_FIX_WORK (T-1353; 3 by default since T-1422, 0: off). 1: the conic and QP kernels count their work in these
  // solves, which they otherwise do with MILP_QP_WORK only: most of the time where MILP_OA_SIDE_EXACT=1 solves the conic
  // relaxation again around its own point (QPLIB_10035: 60 s at a work limit of 2e10, that is 20 s). 2: and in
  // deterministic mode the budget is Work, not time, so that the run does not depend on the clock: a fifth of what is
  // left of the work limit, without one kFixSolveWork. The solves have the shares of it that they have of the time, and
  // all of the time that is left. 3 (T-1364): as 2, but each solve may use all that is left of the budget (QPLIB_8815:
  // the first two solves find a point with 1.9e9 of a budget of 4e9, their shares of it are 1e9 and 0.8e9).
  std::vector<double> found;
  // MILP_START_CHECK: a partial start (also what is left of one that failed) is none here, where nothing completes it.
  const bool given = static_cast<Index>(start.size()) == n && !(start_check_enabled() && !start_complete(start));
  static const bool kFix = [] { const char* e = std::getenv("MILP_SPATIAL_FIX"); return !(e && e[0] == '0'); }();
  if (kFix && t_spatial_fix_depth == 0 && !given) {
    ++t_spatial_fix_depth;
    const double t0 = timer.elapsed();
    const double budget = t0 + 0.2 * std::max(0.0, params.time_limit - t0);
    const int fix_work = static_cast<int>(once_switch(OnceSwitch::QuadFixWork));
    const work::KernelScope kernels(fix_work >= 1);
    const bool by_work = fix_work >= 2 && params.deterministic;
    const long long w0 = work::now(), w_left = work::stop_left();
    const long long work_budget = w_left >= 0 ? w_left / 5 : kFixSolveWork;
    auto in_budget = [&] {
      if (by_work) return work::now() - w0 < work_budget && timer.elapsed() < params.time_limit;
      return timer.elapsed() < budget;
    };
    SolverParams hp = params;
    hp.verbosity = 0;
    // by_work: a solve with at most this share of the budget (from 3 on: no share), and what is left of it. The thread's
    // stop beside the parameter, which a linear model's LP does not read.
    auto solve_by_work = [&](const Model& sub, double share) {
      const long long left = std::max(0LL, work_budget - (work::now() - w0));
      const long long own = fix_work >= 3 ? left : std::min(static_cast<long long>(share * static_cast<double>(work_budget)), left);
      hp.work_limit = static_cast<double>(own);
      hp.time_limit = std::max(0.0, params.time_limit - timer.elapsed());
      const work::StopScope stop(work::now() + own);
      return solve(sub, hp);
    };
    std::vector<double> point;
    long long solves = 1;
    {
      Model R = L;
      for (VarType& t : R.col_type) t = VarType::Continuous;
      hp.time_limit = 0.25 * (budget - t0);
      const SolveResult rr = by_work ? solve_by_work(R, 0.25) : solve(R, hp);
      if (rr.has_solution) point.assign(rr.x.begin(), rr.x.begin() + n);
    }
    const long long first_work = work::now() - w0;
    if (point.empty()) {
      point.resize(static_cast<size_t>(n));
      for (Index j = 0; j < n; ++j) {
        point[j] = is_finite(lo[j]) && is_finite(hi[j]) ? 0.5 * (lo[j] + hi[j]) : std::clamp(0.0, lo[j], hi[j]);
      }
    }
    std::vector<std::vector<Index>> adj(static_cast<size_t>(n));
    std::vector<char> self(static_cast<size_t>(n), 0), factor(static_cast<size_t>(n), 0);
    for (const Bilinear& b : terms) {
      factor[b.x] = factor[b.y] = 1;
      if (b.x == b.y) self[b.x] = 1;
      else adj[b.x].push_back(b.y), adj[b.y].push_back(b.x);
    }
    std::vector<Index> order;
    for (Index j = 0; j < n; ++j) {
      if (factor[j]) order.push_back(j);
    }
    std::vector<char> cover(static_cast<size_t>(n), 0);
    // The next cover: the free columns are an independent set of the graph, chosen greedily. Preferred: columns
    // fixed in the last round, then continuous ones, then those in few products (flip: in many).
    auto next_cover = [&](bool flip) {
      std::stable_sort(order.begin(), order.end(), [&](Index a, Index c) {
        if (cover[a] != cover[c]) return cover[a] > cover[c];
        const bool ia = model.col_type[a] != VarType::Continuous, ic = model.col_type[c] != VarType::Continuous;
        if (ia != ic) return ic;
        return flip ? adj[a].size() > adj[c].size() : adj[a].size() < adj[c].size();
      });
      std::vector<char> free_col(static_cast<size_t>(n), 0);
      for (const Index j : order) {
        if (self[j]) continue;
        bool ok = true;
        for (const Index k : adj[j]) ok = ok && !free_col[k];
        free_col[j] = ok;
      }
      for (Index j = 0; j < n; ++j) cover[j] = factor[j] && !free_col[j];
    };
    // The model with the cover fixed at the point. Elastic: the nonconvex rows get slack columns and the objective
    // is the sum of the slacks (the distance to a feasible point; `slack` returns it).
    bool all_rows = false;
    auto solve_fixed = [&](bool elastic, std::vector<double>& x, double& slack) {
      Model F = model;
      F.col_lb = lo, F.col_ub = hi;
      for (Index j = 0; j < n; ++j) {
        if (!cover[j]) continue;
        double v = std::clamp(point[j], lo[j], hi[j]);
        if (model.col_type[j] != VarType::Continuous) v = std::clamp(std::round(v), std::ceil(lo[j] - 1e-9), std::floor(hi[j] + 1e-9));
        F.col_lb[j] = F.col_ub[j] = v;
      }
      if (elastic) {
        std::vector<Index> J, I;
        std::vector<double> V;
        for (Index j = 0; j < n; ++j) {
          for (Index k = F.A.begin(j); k < F.A.end(j); ++k) J.push_back(j), I.push_back(F.A.index[k]), V.push_back(F.A.value[k]);
        }
        std::fill(F.obj.begin(), F.obj.end(), 0.0);
        F.q_row.clear(), F.q_col.clear(), F.q_val.clear();
        F.obj_offset = 0.0;
        F.sense = ObjSense::Minimize;
        Index col = n;
        for (Index i = 0; i < m; ++i) {
          if (!bad[i] && !all_rows) continue;
          for (const double sgn : {1.0, -1.0}) {
            if (sgn > 0 ? !is_finite(model.row_lb[i]) : !is_finite(model.row_ub[i])) continue;
            F.col_names.push_back("_e" + std::to_string(col));
            F.obj.push_back(1.0);
            F.col_lb.push_back(0.0), F.col_ub.push_back(kInf);
            F.col_type.push_back(VarType::Continuous);
            J.push_back(col), I.push_back(i), V.push_back(sgn);
            ++col;
          }
        }
        F.A = SparseMatrix::from_triplets(col, m, J, I, V);
      }
      hp.time_limit = std::max(0.0, std::min(0.2 * (budget - t0), budget - timer.elapsed()));
      SolveResult fr = by_work ? solve_by_work(F, 0.2) : solve(F, hp);
      ++solves;
      if (std::getenv("MILP_SPATIAL_DEBUG")) {
        std::fprintf(stderr, "fix-and-solve%s: status %d, solution %d, objective %g, %.2fs, work %lld\n",
                     elastic ? " (elastic)" : "", static_cast<int>(fr.status), static_cast<int>(fr.has_solution),
                     fr.objective, timer.elapsed() - t0, work::now() - w0);
      }
      if (!fr.has_solution || static_cast<Index>(fr.x.size()) < n) return false;
      slack = elastic ? fr.objective : 0.0;
      x.assign(fr.x.begin(), fr.x.begin() + n);
      return true;
    };
    double best = kInf;
    int rounds = 0;
    std::vector<double> x;
    // Up to four attempts while nothing is found: from the relaxation's point with slacks on the nonconvex rows,
    // the same with slacks on every row (the fixed columns may violate linear rows), then from the middle of the
    // bounds and from a random point.
    std::mt19937_64 rng(20261112);
    const std::vector<double> first = point;
    for (int attempt = 0; attempt < 4 && found.empty() && in_budget(); ++attempt) {
    all_rows = attempt >= 1;
    if (attempt <= 1) point = first;
    for (Index j = 0; attempt >= 2 && j < n; ++j) {
      const double l = is_finite(lo[j]) ? lo[j] : std::min(first[j], hi[j]) - 1.0;
      const double u = is_finite(hi[j]) ? hi[j] : std::max(first[j], lo[j]) + 1.0;
      point[j] = attempt == 2 ? 0.5 * (l + u) : l + (u - l) * std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    }
    std::fill(cover.begin(), cover.end(), 0);
    double slack = kInf, last_slack = kInf;
    int stalls = 0;
    for (int it = 0; it < 40 && in_budget(); ++it) {
      const bool feasible_before = !found.empty();
      if (it == 0 || slack <= 1e-7 || feasible_before) {
        // The model itself over the free columns (the first round; from a point without slack; improvement rounds).
        if (it == 0 || feasible_before) next_cover(false);
        bool improved = false;
        if (solve_fixed(false, x, slack)) {
          const double viol = rel_violation(x);
          const double obj = sense * model.objective_value(x);
          if (std::getenv("MILP_SPATIAL_DEBUG")) std::fprintf(stderr, "  point: violation %g objective %g best %g\n", viol, obj, best);
          if (viol <= 1e-6 && std::isfinite(obj) && (found.empty() || obj < best - 1e-9 * std::max(1.0, std::abs(best)))) {
            best = obj, found = x, point = x, improved = true;
            ++rounds;
          }
        }
        if (feasible_before && !improved) break;
        if (improved) continue;
        slack = kInf;
      }
      // No feasible point yet: the other side's columns move to where the nonconvex rows are violated least.
      if (it > 0) next_cover(stalls % 2 == 1);  // a stalled pair of covers: another one
      if (!solve_fixed(true, x, slack)) break;
      point = x;
      stalls = slack < 0.999 * last_slack ? 0 : stalls + 1;
      last_slack = std::min(last_slack, slack);
      if (stalls >= 6) break;
    }
    }
    --t_spatial_fix_depth;
    if (!found.empty()) {
      log.log(1, "  fix-and-solve: a solution with objective %.10g after %d rounds, %.1fs\n", sense * best, rounds,
              timer.elapsed() - t0);
    } else {
      log.log(2, "  fix-and-solve: no solution, %.1fs\n", timer.elapsed() - t0);
    }
    if (fix_work >= 1) {
      const long long w = work::now() - w0;
      if (by_work) log.log(2, "  fix-and-solve: work %lld of a budget of %lld (MILP_QUAD_FIX_WORK=%d)\n", w, work_budget, fix_work);
      else log.log(2, "  fix-and-solve: work %lld (MILP_QUAD_FIX_WORK=%d)\n", w, fix_work);
      ++g_fix_solve_runs, g_fix_solve_work += w, g_fix_solve_solves += solves, g_fix_solve_points += !found.empty();
      g_fix_solve_first = first_work;
      g_fix_solve_budget = by_work ? work_budget : 0;
    }
  }
  // Bounds of the factors from the relaxation (MILP_SPATIAL_OBBT=1; off by default: no gain on QPLIB's nonconvex
  // set, 23 proven with and without, times equal or a little longer): each factor minimized and maximized over
  // the lifted model's continuous relaxation, with the objective no worse than the solution in hand. Tighter
  // bounds give tighter McCormick rows, so the model is lifted again and the pass repeats (three passes, at most
  // 300 factors and a tenth of the time left). The bounds hold for every solution at least as good as the one in
  // hand, which is all the search looks for.
  static const bool kObbt = [] { const char* e = std::getenv("MILP_SPATIAL_OBBT"); return e && e[0] == '1'; }();
  if (kObbt && root_rows && t_spatial_fix_depth == 0) {
    ++t_spatial_fix_depth;
    const double t0 = timer.elapsed();
    const double budget = t0 + 0.1 * std::max(0.0, params.time_limit - t0);
    std::vector<char> factor(static_cast<size_t>(n), 0);
    for (const Bilinear& b : terms) factor[b.x] = factor[b.y] = 1;
    std::vector<Index> cols;
    for (Index j = 0; j < n; ++j) {
      if (factor[j] && lo[j] < hi[j]) cols.push_back(j);
    }
    // MILP_START_CHECK: a point of its own that misses the model limits nothing here either.
    const bool own = !found.empty() && (!start_check_enabled() || check_quad_answer_twice(model, found).holds());
    const std::vector<double> ref = own ? found : found.empty() && given ? start : std::vector<double>{};
    const bool linear_obj = L.q_val.empty();
    size_t tightened = 0;
    int passes = 0;
    SolverParams op = params;
    op.verbosity = 0;
    op.threads = 1;
    for (; passes < 3 && cols.size() <= 300 && timer.elapsed() < budget; ++passes) {
      Model R = L;
      for (VarType& t : R.col_type) t = VarType::Continuous;
      if (!ref.empty() && linear_obj && static_cast<Index>(ref.size()) == n) {
        // sense * objective <= that of the solution in hand (plus a margin), as a row.
        const double val = sense * (model.objective_value(ref) - model.obj_offset);
        const double rhs = val + 1e-6 * std::max(1.0, std::abs(val));
        std::vector<Index> J, I;
        std::vector<double> V;
        for (Index j = 0; j < R.num_cols(); ++j) {
          for (Index k = R.A.begin(j); k < R.A.end(j); ++k) J.push_back(j), I.push_back(R.A.index[k]), V.push_back(R.A.value[k]);
          if (R.obj[j] != 0.0) J.push_back(j), I.push_back(R.num_rows()), V.push_back(sense * R.obj[j]);
        }
        R.row_lb.push_back(-kInf), R.row_ub.push_back(rhs);
        R.row_names.push_back("_cutoff");
        R.A = SparseMatrix::from_triplets(R.num_cols(), R.num_rows() + 1, J, I, V);
      }
      R.q_row.clear(), R.q_col.clear(), R.q_val.clear();
      R.sense = ObjSense::Minimize;
      R.obj_offset = 0.0;
      std::fill(R.obj.begin(), R.obj.end(), 0.0);
      size_t now = 0;
      for (const Index j : cols) {
        for (const double dir : {1.0, -1.0}) {
          if (timer.elapsed() >= budget) break;
          R.obj[j] = dir;
          op.time_limit = budget - timer.elapsed();
          const SolveResult rr = solve(R, op);
          R.obj[j] = 0.0;
          if (rr.status != Status::Optimal || !std::isfinite(rr.bound)) continue;
          double b = rr.bound - 1e-6 * std::max(1.0, std::abs(rr.bound));  // widened by the solve's tolerance
          const bool integer = model.col_type[j] != VarType::Continuous;
          const double range = hi[j] - lo[j];
          if (dir > 0) {
            if (integer) b = std::ceil(b - 1e-6);
            if (!ref.empty()) b = std::min(b, ref[j]);
            if (b > lo[j] + (is_finite(range) ? 1e-3 * range : 0.0)) lo[j] = std::min(b, hi[j]), ++now;
          } else {
            b = -b;
            if (integer) b = std::floor(b + 1e-6);
            if (!ref.empty()) b = std::max(b, ref[j]);
            if (b < hi[j] - (is_finite(range) ? 1e-3 * range : 0.0)) hi[j] = std::max(b, lo[j]), ++now;
          }
          R.col_lb[j] = lo[j], R.col_ub[j] = hi[j];
        }
      }
      tightened += now;
      if (now == 0) break;
      quad_row_bounds(model, lo, hi);
      lift();
    }
    --t_spatial_fix_depth;
    if (tightened > 0) {
      log.log(1, "  %zu factor bounds tightened over the relaxation in %d passes, %.1fs\n", tightened, passes,
              timer.elapsed() - t0);
    }
  }
  std::vector<double> st;
  if (given || !found.empty()) {
    st = found.empty() ? start : found;
    for (const Bilinear& b : terms) st.push_back(st[b.x] * st[b.y]);
  }
  SolveResult r = solve_oa_core(L, params, st, timer, log, tracer, &terms, &lifted);
  const double searched = r.objective;  // the search's value of its point, at the product columns
  const bool gap_rules = spatial_gap_enabled() && t_spatial_fix_depth == 0 && model.objectives.empty();
  if (r.has_solution) {
    r.x.resize(static_cast<size_t>(n));
    r.objective = model.objective_value(r.x);
    verify(r, !gap_rules);
  }
  // MILP_SPATIAL_GAP (see spatial_gap_enabled): the status follows the gap proven for the point as recomputed.
  if (gap_rules && r.status == Status::Optimal && r.has_solution) {
    r.gap_ruled = true;
    const double tol = std::max(params.mip_rel_gap, kSpatialGapTol);
    auto gap = [&] { return sense * (r.objective - r.bound); };
    auto slack = [&] { return std::max(params.mip_abs_gap, tol * std::max(1.0, std::abs(r.objective))); };
    // A point that holds and beats a bound by more than that disproves the bound: no proof either way (the Mac Pro's
    // path of T-0798's 770914 #304 in small units: the first search closed on -98.80 at a bound of -98.80, and the
    // second found -100.0000949; the optimum is -100).
    auto holds = [&](double b) { return sense * (r.objective - b) >= -slack(); };
    auto within = [&] { return gap() <= slack() && holds(r.bound); };
    if (!within()) {
      const long long nodes1 = r.stats.nodes;
      const long long user = params.node_limit >= 0 ? std::max(0LL, params.node_limit - nodes1) : -1;
      static const long long cap = [] {
        const char* e = std::getenv("MILP_SPATIAL_GAP_NODES");
        return e && *e ? std::atoll(e) : kSpatialGapNodes;
      }();
      SolverParams p2 = params;
      p2.mip_rel_gap = tol;  // with the absolute gap: tol times max(1, |objective|), the measure above
      p2.mip_abs_gap = std::max(params.mip_abs_gap, tol);
      p2.node_limit = user >= 0 ? std::min(user, cap) : cap;
      log.summary("Spatial gap: the point's objective %.10g with its products recomputed (%.10g in the search) is %.3g from "
                  "the bound %.10g, %s max(requested gap, %g) of max(1, |objective|): a second search values every "
                  "point so (MILP_SPATIAL_GAP), at most %lld nodes\n",
                  r.objective, searched, gap(), r.bound, gap() > 0 ? "above" : "beyond", kSpatialGapTol, p2.node_limit);
      SolveResult r2;
      if (p2.node_limit > 0 && timer.elapsed() < params.time_limit) {
        std::vector<double> st2 = r.x;
        for (const Bilinear& b : terms) st2.push_back(st2[b.x] * st2[b.y]);
        r2 = solve_oa_core(L, p2, st2, timer, log, tracer, &terms, &lifted, true);
        if (r2.has_solution) {
          r2.x.resize(static_cast<size_t>(n));
          r2.objective = model.objective_value(r2.x);
          verify(r2, false);
        }
        r.stats.nodes += r2.stats.nodes;
        r.stats.lp_iterations += r2.stats.lp_iterations;
        r.stats.time = timer.elapsed();
        if (r2.has_solution && sense * r2.objective < sense * r.objective) r.x = std::move(r2.x), r.objective = r2.objective;
        const bool proved = r2.status == Status::Optimal || r2.status == Status::TimeLimit ||
                            r2.status == Status::NodeLimit || r2.status == Status::IterationLimit;
        if (proved && std::isfinite(r2.bound)) {
          // The larger of the two bounds that the answer does not beat; if it beats both, the larger (not within).
          const bool second_higher = sense * r2.bound > sense * r.bound;
          const double upper = second_higher ? r2.bound : r.bound, lower = second_higher ? r.bound : r2.bound;
          r.bound = holds(upper) || !holds(lower) ? upper : lower;
        }
      }
      if (!within()) {
        r.status = timer.elapsed() >= params.time_limit                   ? Status::TimeLimit
                   : qp_work_stopped()                                  ? Status::IterationLimit
                   : user >= 0 && user <= cap && r2.stats.nodes >= user ? Status::NodeLimit
                                                                        : Status::NumericalError;
      }
    }
    log.summary("Spatial gap: objective %.10g, bound %.10g: the proven gap is %.3g (relative to max(1, |objective|) "
                "%.3g), %s\n",
                r.objective, r.bound, gap(), gap() / std::max(1.0, std::abs(r.objective)),
                r.status == Status::Optimal              ? "within the requested one"
                : !holds(r.bound)                        ? "the point beats the bound: no proof, the status is not optimal"
                : r.status == Status::NumericalError     ? "more than requested: the status is numerical trouble"
                                                         : "more than requested at the limit");
  }
  if (!st.empty()) st.resize(static_cast<size_t>(n));
  start_beats_answer(model, params, st, true, r, log);
  return r;
}

// A separable convex objective on integer columns (square_terms.hpp) as a MILP: tangent rows of each square
// around the continuous relaxation's point, the MILP solved by the MILP pipeline, its solution scored with
// the exact objective, and tangent windows added where it falls outside them, until the solution is exact.
// Each MILP is a relaxation of the model, so its bound is the model's. MILP_SQ_WINDOW: the window (25);
// MILP_SQ_ROUNDS: at most that many MILPs (10); MILP_SQ_CENTER=0: no relaxation (centers at 0). A user's integer QP (141637 rows, 265 squared general
// integers): the MIQP search had no incumbent after 180 s (its root dive solves a barrier QP per step); as
// a MILP, OPTIMAL at the root in 4.6 s (root LP 9: the tangents give the convex hull of x^2 on the integers).
SolveResult solve_square_milp(const Model& model, SquareTerms& sq, const SolverParams& params,
                              const std::vector<double>& start, const Timer& timer, const Logger& log,
                              IncumbentTracer* tracer) {
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  const Index n = model.num_cols();
  log.summary("Quadratic objective: %zu squares of integer columns (%zu binary), solved as a MILP with tangent rows\n",
              sq.num_terms(), sq.num_terms() - sq.num_general());
  SolveResult r;
  const char* center_env = std::getenv("MILP_SQ_CENTER");  // 0: no relaxation, centers at 0 (in the bounds)
  if (sq.num_general() > 0 && !(center_env && *center_env == '0')) {
    // Centers: the continuous relaxation's point. Never by this route again (squares false): the relaxation can qualify
    // for it as the model did (a squared column alone in an equality row, x = 3, is implied integer when continuous
    // too), and the two functions called each other until the stack ran out (T-0742).
    Model rel = model;
    for (VarType& t : rel.col_type) {
      if (t == VarType::Integer || t == VarType::Binary) t = VarType::Continuous;
    }
    const Logger quiet(log.verbosity() >= 2 ? 1 : 0, true);
    const SolveResult rr = quadratic_route(rel, params, {}, timer, quiet, nullptr, false);
    if (rr.has_solution) sq.center_at(rr.x);
    log.log(1, "  relaxation %s %.10g (%.2fs); %zu tangent rows\n", to_string(rr.status), rr.objective,
            timer.elapsed(), sq.num_tangents());
  }
  const char* rounds_env = std::getenv("MILP_SQ_ROUNDS");
  const int max_rounds = rounds_env ? std::max(1, std::atoi(rounds_env)) : 10;
  std::vector<double> best;
  double best_obj = kInf;      // minimization sense
  double best_bound = -kInf;   // minimization sense, valid for the model
  bool converged = false, infeasible = false;
  Status last = Status::Unknown;
  long long nodes = 0, iters = 0;
  for (int round = 0; round < max_rounds; ++round) {
    const Model milp = sq.build();
    std::vector<double> st;
    if (!best.empty()) {
      st = sq.extend(best);
    } else if (!start.empty() && static_cast<Index>(start.size()) == n) {
      bool complete = true;
      for (double v : start) complete = complete && std::isfinite(v);
      st = complete ? sq.extend(start) : start;
      st.resize(static_cast<size_t>(milp.num_cols()), std::numeric_limits<double>::quiet_NaN());
    }
    const SolveResult s = solve_plain(milp, {}, params, st, timer, log, nullptr, tracer, false, &model);
    nodes += s.stats.nodes;
    iters += s.stats.lp_iterations;
    last = s.status;
    if (s.status == Status::Optimal || s.status == Status::TimeLimit || s.status == Status::NodeLimit ||
        s.status == Status::Interrupted || s.status == Status::IterationLimit || s.status == Status::MemoryLimit) {
      best_bound = std::max(best_bound, sense * s.bound);
    }
    if (s.status == Status::Infeasible) {
      infeasible = best.empty();
      converged = !best.empty();
      break;
    }
    if (!s.has_solution) break;
    std::vector<double> x(s.x.begin(), s.x.begin() + n);
    const double obj = sense * model.objective_value(x);
    if (obj < best_obj) best_obj = obj, best = std::move(x);
    if (s.status != Status::Optimal) break;
    const int missed = sq.refine(std::vector<double>(s.x.begin(), s.x.begin() + n));
    if (missed == 0) {
      converged = true;
      break;
    }
    log.summary("Tangent round %d: %d squares outside their tangents (MILP %.10g, exact %.10g); %zu tangent rows\n",
                round + 1, missed, s.objective, sense * obj, sq.num_tangents());
  }
  r.stats.nodes = nodes;
  r.stats.lp_iterations = iters;
  if (infeasible) {
    r.status = Status::Infeasible;
    r.bound = sense * kInf;
  } else {
    if (!best.empty()) {
      r.has_solution = true;
      r.x = std::move(best);
      r.objective = model.objective_value(r.x);
      best_bound = std::min(best_bound, best_obj);
    }
    const double tol = std::max(params.mip_abs_gap, params.mip_rel_gap * std::abs(best_obj));
    if (r.has_solution && (converged || best_obj - best_bound <= tol)) {
      r.status = Status::Optimal;
    } else {
      r.status = last == Status::Optimal ? Status::Unknown : last;
    }
    r.bound = sense * best_bound;
  }
  r.stats.root_bound = r.bound;
  r.stats.time = timer.elapsed();
  return r;
}

// A model with a quadratic objective: the QP presolve (qp/qp_presolve.hpp), the convexity test,
// then the barrier (continuous QP) or the MIQP branch-and-bound. A separable convex objective on integer
// columns goes to solve_square_milp (MILP_SQ_MILP=0: the MIQP search).
// The MIQP race's own thread runs quadratic_route without racing again (the MIQP branch-and-bound route).
thread_local bool t_in_race = false;

bool conclusive(Status s) {
  return s == Status::Optimal || s == Status::Infeasible || s == Status::Unbounded ||
         s == Status::InfeasibleOrUnbounded || s == Status::NonConvex;
}

// MILP_MIQP_RACE: the MIQP branch-and-bound (one thread) and the outer approximation in the MILP search (the other
// threads) on the same model; the first conclusive answer stops the other (LocalStopScope), else the better incumbent
// with the tighter of the two (valid) bounds.
SolveResult race_miqp(const Model& model, const SolverParams& params, const std::vector<double>& start,
                      const Timer& timer, const Logger& log, IncumbentTracer* tracer, int threads) {
  std::atomic<bool> stop_miqp{false}, stop_oa{false};
  SolveResult rm, ro;
  SolverParams pm = params, po = params;
  pm.threads = 1;
  po.threads = threads - 1;
  log.log(1, "MIQP race: the MIQP branch-and-bound (1 thread) against the outer approximation (%d threads)\n",
          po.threads);
  const Logger quiet(0);
  std::thread t(inherit_interrupt([&] {
    LocalStopScope scope(&stop_miqp);
    t_in_race = true;
    rm = quadratic_route(model, pm, start, timer, quiet, nullptr);
    if (conclusive(rm.status)) stop_oa = true;
  }));
  {
    LocalStopScope scope(&stop_oa);
    ro = solve_oa(model, po, start, timer, log, tracer);
    if (conclusive(ro.status)) stop_miqp = true;
  }
  t.join();
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  const bool cm = conclusive(rm.status), co = conclusive(ro.status);
  SolveResult r;
  bool won_m = false;
  if (cm != co) {
    won_m = cm;
    r = cm ? rm : ro;
  } else if (cm) {
    r = ro;
  } else {
    // Neither finished: the better incumbent, the tighter bound (both valid).
    const bool use_m = rm.has_solution && (!ro.has_solution || sense * rm.objective < sense * ro.objective);
    won_m = use_m;
    r = use_m ? rm : ro;
    const double bm = rm.bound, bo = ro.bound;
    if (std::isfinite(bm) && std::isfinite(bo)) r.bound = sense > 0 ? std::max(bm, bo) : std::min(bm, bo);
    else if (std::isfinite(bm) || std::isfinite(bo)) r.bound = std::isfinite(bm) ? bm : bo;
    if (r.status == Status::Interrupted) r.status = (use_m ? ro : rm).status;
  }
  log.log(1, "MIQP race: %s (MIQP search %s %.10g, outer approximation %s %.10g)\n",
          won_m ? "the MIQP search's result" : "the outer approximation's result", to_string(rm.status), rm.objective,
          to_string(ro.status), ro.objective);
  r.stats.time = timer.elapsed();
  return r;
}

// MILP_QP_DEFECT=1 (T-0862; the default since T-1016): a continuous QP whose Q is convex only up to the diagonal's increase
// s (check_convexity) is solved with Q + diag(s), and its bound is that of the objective less what the increase can be in
// the box (qp_dual_gap, qp_polish: at most s_j (u_j - l_j)^2 / 8 per column). In a box of width 100 or 1000 that is real:
// T-0798's boxes, 43 of 1,283 right answers NUMERIC at the default gap after its flip (93 at 1e-6), the proven gap
// 1.6e-4 to 3.2. Where the gap is above the requested one (MILP_QP_BOUND from 2 on), the box of the increased columns is
// split (qp_defect_branch) until it is closed: each part solved by this route again, its bound the larger of its own and
// its parent's, its point an incumbent. The increase that the bound loses falls with the square of the width.
// A part does not try the second methods (the conic method again, the barrier as well) when its gap stays open: what
// is left there is the box's share, which another method does not take off. MILP_QP_DEFECT=2: it does (as the model).
// The switch turns on MILP_QP_SHIFT_MARGIN as well (qp_shift_margin): without it qp_polish's bound of a narrowed box can be
// above the minimum, and a part's bound with it (73 #88 of T-0798's boxes: OPTIMAL, wrong).
bool qp_defect_enabled() { return qp_defect_level() > 0; }
// The parts solved at most (MILP_QP_DEFECT_NODES to change it): each is a QP solve of the whole model.
constexpr long long kQpDefectNodes = 1000;
thread_local int t_qp_defect_depth = 0;  // > 0: a part of the branch is solved (it does not branch again)

struct DefectAnswer {
  bool ran = false;       // false: no box to split (an increased column without finite bounds, implied ones included)
  Status status = Status::NumericalError;
  long long nodes = 0;    // the parts solved
  long long iterations = 0;
  bool improved = false;  // x / objective: a better point than the one given
  std::vector<double> x;
  double objective = 0.0;  // the model's sense
  double bound = 0.0;      // the minimization's (sense times the model's)
};

// The branch on the defect. `shift` is the diagonal's increase in the model's columns, `value` the given point's objective
// and `bound` its proven bound, both in the minimization's sense (sense times the model's); `p` the model as a MipProblem
// (a point holds if it violates it by at most 1e-6). Best first: the part with the least bound is split at the middle of the
// increased column whose increase can be largest there (s_j (u_j - l_j)^2), until the best point is within max(requested
// gap, kQpGapTol) of max(1, |objective|) of the least bound (or the absolute gap), the parts are kQpDefectNodes (or the
// user's node limit), or the time is up. A part without an answer keeps its parent's bound and is split in turn.
DefectAnswer qp_defect_branch(const Model& model, const MipProblem& p, const SolverParams& params, const Timer& timer,
                              const Logger& log, const std::vector<double>& shift, double value, double bound) {
  DefectAnswer out;
  const Index n = model.num_cols();
  std::vector<double> lo = model.col_lb, hi = model.col_ub;
  implied_bounds(model, lo, hi);
  std::vector<Index> cols;  // the increased columns: those split
  for (Index j = 0; j < n; ++j) {
    if (!(static_cast<size_t>(j) < shift.size() && shift[j] > 0.0)) continue;
    if (!std::isfinite(lo[j]) || !std::isfinite(hi[j])) return out;
    cols.push_back(j);
  }
  if (cols.empty()) return out;
  out.ran = true;
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  static const long long cap = [] {
    const char* e = std::getenv("MILP_QP_DEFECT_NODES");
    return e && *e ? std::atoll(e) : kQpDefectNodes;
  }();
  const bool user = params.node_limit >= 0 && params.node_limit < cap;
  const long long limit = user ? params.node_limit : cap;
  double best = value;  // the incumbent, the minimization's
  auto slack = [&] {
    return std::max(params.mip_abs_gap, std::max(params.mip_rel_gap, kQpGapTol) * std::max(1.0, std::abs(best)));
  };
  struct Part {
    double bound;
    std::vector<double> lo, hi;  // of cols
  };
  auto later = [](const Part& a, const Part& b) { return a.bound > b.bound; };  // a min-heap on the bound
  std::vector<Part> open;
  {
    Part root{bound, {}, {}};
    for (const Index j : cols) root.lo.push_back(lo[j]), root.hi.push_back(hi[j]);
    open.push_back(std::move(root));
  }
  std::vector<double> stuck;  // the bounds of parts that cannot be split
  log.log(1, "QP: the increased diagonal's share of the gap is split off in the box of %zu columns (MILP_QP_DEFECT), at "
             "most %lld parts\n", cols.size(), limit);
  Model part = model;
  SolverParams pp = params;
  pp.verbosity = 0;
  const Logger quiet(log.verbosity() >= 4 ? 1 : -1, true);
  struct Inside {
    Inside() { ++t_qp_defect_depth; }
    ~Inside() { --t_qp_defect_depth; }
  };
  std::optional<Inside> inside;
  inside.emplace();
  enum class End { Closed, Limit, Time, Work, Stuck } end = End::Stuck;
  while (!open.empty()) {
    std::pop_heap(open.begin(), open.end(), later);
    Part at = std::move(open.back());
    open.pop_back();
    if (best - at.bound <= slack()) {
      open.push_back(std::move(at));
      std::push_heap(open.begin(), open.end(), later);
      end = End::Closed;
      break;
    }
    const bool full = out.nodes + 2 > limit, late = !(timer.elapsed() < params.time_limit), stopped = qp_work_stopped();
    if (full || late || stopped) {
      open.push_back(std::move(at));
      std::push_heap(open.begin(), open.end(), later);
      end = stopped ? End::Work : late ? End::Time : End::Limit;
      break;
    }
    size_t k = cols.size();
    double widest = 0.0;
    for (size_t c = 0; c < cols.size(); ++c) {
      const double w = at.hi[c] - at.lo[c];
      if (!(w > 1e-9 * std::max(1.0, std::abs(at.lo[c])))) continue;
      const double weight = shift[cols[c]] * w * w;
      if (weight > widest) widest = weight, k = c;
    }
    if (k == cols.size()) {
      stuck.push_back(at.bound);
      continue;
    }
    const double mid = at.lo[k] + 0.5 * (at.hi[k] - at.lo[k]);
    bool timed_out = false;
    for (int side = 0; side < 2; ++side) {
      Part c{at.bound, at.lo, at.hi};
      (side == 0 ? c.hi[k] : c.lo[k]) = mid;
      for (size_t q = 0; q < cols.size(); ++q) part.col_lb[cols[q]] = c.lo[q], part.col_ub[cols[q]] = c.hi[q];
      // Not solve_quadratic: a direction of descent of the part is one of the model, which has been asked (MILP_QUAD_DESCENT).
      const SolveResult s = quadratic_route(part, pp, {}, timer, quiet, nullptr);
      ++out.nodes;
      out.iterations += s.stats.lp_iterations;
      if (s.status == Status::Infeasible) continue;  // nothing in this part
      if (s.has_solution) {
        if (sense * s.objective < best && p.max_violation(s.x) <= 1e-6) {
          best = sense * s.objective;
          out.improved = true, out.x = s.x, out.objective = s.objective;
        }
        if ((s.status == Status::Optimal || s.status == Status::NumericalError) && std::isfinite(s.bound)) {
          c.bound = std::max(c.bound, sense * s.bound);
        }
      }
      if (s.status == Status::TimeLimit) timed_out = true;
      open.push_back(std::move(c));
      std::push_heap(open.begin(), open.end(), later);
    }
    if (out.nodes % 100 == 0 || out.nodes == 2) {
      log.log(2, "QP: %lld parts, %zu open, the point %.10g, the least bound %.10g\n", out.nodes, open.size(),
              sense * best, open.empty() ? sense * best : sense * open.front().bound);
    }
    if (timed_out) {
      end = End::Time;
      break;
    }
  }
  inside.reset();
  double low = best;
  for (const Part& o : open) low = std::min(low, o.bound);
  for (const double b : stuck) low = std::min(low, b);
  out.bound = low;
  const double proven = best - low;
  if (proven <= slack()) {
    out.status = Status::Optimal;
  } else {
    out.status = end == End::Time    ? Status::TimeLimit
                 : end == End::Work  ? Status::IterationLimit
                 : end == End::Limit ? Status::NodeLimit
                                     : Status::NumericalError;
  }
  log.summary("QP: %lld parts: the bound %.10g proves the point %.10g to a gap of %.3g (relative %.3g), %s\n", out.nodes,
              sense * low, sense * best, proven, proven / std::max(1.0, std::abs(best)),
              out.status == Status::Optimal     ? "within the requested one"
              : out.status == Status::TimeLimit ? "more than requested at the time limit"
              : out.status == Status::IterationLimit ? "more than requested at the work limit"
              : out.status == Status::NodeLimit ? (user ? "more than requested at the node limit"
                                                        : "more than requested after the parts allowed")
                                                : "more than requested: no part left to split, the status is numerical trouble");
  return out;
}

// MILP_QUAD_DESCENT (qp/quad_ray.hpp): the model is asked for a direction along which its objective falls without end, on
// its own data, before any route solves it. quad_ray's LP gets a share of the time (dense least squares with 1000 free
// columns: 1.2 s, the solve 0.6 s); cut off there, it is asked again once the answer is OPTIMAL, with all that is left.
constexpr double kDescentShare = 0.1;

SolveResult solve_quadratic(const Model& model, const SolverParams& params, const std::vector<double>& start,
                            const Timer& timer, const Logger& log, IncumbentTracer* tracer) {
  MipProblem p;
  if (!quad_descent_enabled() || !MipProblem::from_model(model, &p)) {
    return quadratic_route(model, params, start, timer, log, tracer);
  }
  std::vector<double> lo, hi;
  const auto say = [&](QuadRay::Verdict v, const char* how, double t0) {
    log.log(1, "Direction of descent (MILP_QUAD_DESCENT): %s%s (%.2fs)\n",
            v == QuadRay::None ? "none" : v == QuadRay::Proven ? "proven" : "not decided", how, timer.elapsed() - t0);
    return v;
  };
  const auto ask = [&](double share) {
    const double t0 = timer.elapsed();
    return say(quad_ray(p, p.num_rows(), &p.Q, lo, hi, {}, share * (params.time_limit - t0)).verdict, "", t0);
  };
  const double begun = timer.elapsed();
  QuadRay::Verdict verdict = no_descent_by_signs(p, p.Q, lo, hi) ? say(QuadRay::None, ", by signs", begun) : ask(kDescentShare);
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  SolveResult r;
  if (verdict != QuadRay::Proven) {
    r = quadratic_route(model, params, start, timer, log, tracer);
    if (verdict == QuadRay::None || r.status != Status::Optimal) return r;
    verdict = ask(1.0);
    r.stats.time = timer.elapsed();
    if (verdict == QuadRay::None) return r;
    if (verdict == QuadRay::Unknown) {
      log.log(1, "The point %.10g is optimal only without such a direction: not proven\n", r.objective);
      r.status = qp_work_stopped() ? Status::IterationLimit : Status::NumericalError;
      return r;
    }
    r.row_dual.clear(), r.reduced_cost.clear();
    r.has_duals = false;
  } else {
    // Any feasible point will do: the direction leads from it without end (with integer columns too: the data is rational).
    Model points = model;
    points.obj.assign(points.obj.size(), 0.0);
    points.obj_offset = 0.0;
    points.q_row.clear(), points.q_col.clear(), points.q_val.clear();
    r = solve_plain(points, {}, params, start, timer, log, nullptr, nullptr, false);
  }
  r.bound = r.status == Status::Infeasible ? sense * kInf : -sense * kInf;
  r.stats.root_bound = r.bound;
  if (r.has_solution) {
    r.status = Status::Unbounded;
    r.objective = model.objective_value(r.x);
  }
  r.stats.time = timer.elapsed();
  return r;
}

SolveResult quadratic_route(const Model& model, const SolverParams& params, const std::vector<double>& start,
                            const Timer& timer, const Logger& log, IncumbentTracer* tracer, bool squares) {
  {
    const char* on = std::getenv("MILP_SQ_MILP");
    const char* w = std::getenv("MILP_SQ_WINDOW");
    SquareTerms sq;
    if (squares && !(on && *on == '0') && sq.init(model, w ? std::atoi(w) : 25)) {
      return solve_square_milp(model, sq, params, start, timer, log, tracer);
    }
    // A nonconvex objective over binaries (and bounded columns times binaries): its products linearized, a MILP.
    static const LinearizeOptions opts;
    const auto lr = solve_linearized(model, linearize_objective(model, opts), start, log,
                                     [&](const Model& lm, const std::vector<double>& st) {
                                       return solve_plain(lm, {}, params, st, timer, log, nullptr, tracer, true, &model);
                                     });
    if (lr) return *lr;
    // MILP_MIQP_OA=1 (opt-in until its A/B): other convex MIQPs by outer approximation in the MILP search (the
    // objective's epigraph row and gradient cuts, solve_oa) instead of the MIQP branch-and-bound.
    const char* oa = std::getenv("MILP_MIQP_OA");
    if (oa && *oa == '1' && model.num_integers() > 0 && !model.has_logical()) {
      return solve_oa(model, params, start, timer, log, tracer);
    }
    // Default mode, 2 threads or more: race_miqp (MILP_MIQP_RACE=0: off). Neither route wins everywhere (QPLIB_5577 /
    // 5924: the outer approximation; 3694 / 3708 and the generated families: the MIQP search). Server A/B (QPLIB MIQP +
    // generated MIQP families, 120 s): solved 19 = 19, sgm 1.003; incumbents where neither finishes: 5577 none ->
    // 7195003.6 (optimum 7193179.5), 5924 none -> 118886.3 (118609.8), 4270 105.3 -> 99.5, 3861 436.2 -> 431.8.
    const char* race = std::getenv("MILP_MIQP_RACE");
    const int threads = params.threads > 0 ? params.threads : static_cast<int>(std::thread::hardware_concurrency());
    if (!(race && *race == '0') && !t_in_race && model.num_integers() > 0 && !model.has_logical() &&
        !params.deterministic && threads >= 2) {
      return race_miqp(model, params, start, timer, log, tracer, threads);
    }
  }
  SolveResult r;
  MipProblem p;
  if (!MipProblem::from_model(model, &p)) {
    r.status = Status::Infeasible;
    r.stats.time = timer.elapsed();
    return r;
  }
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  log.summary("Quadratic objective: %d nonzeros in the lower triangle of Q\n", p.Q.nnz());
  QpPresolver pre;
  const MipProblem* sp = &p;  // the problem solved: p or the presolved one
  if (params.presolve && p.implications.empty()) {
    const double t0 = timer.elapsed();
    const QpPresolveStatus qps = pre.run(p, log);
    PresolveSummary& ps = r.stats.presolve;
    ps.ran = true;
    ps.rows_before = p.num_rows(), ps.cols_before = p.num_cols(), ps.nnz_before = p.A.nnz();
    if (qps != QpPresolveStatus::Infeasible) {
      ps.rows = pre.reduced().num_rows(), ps.cols = pre.reduced().num_cols(), ps.nnz = pre.reduced().A.nnz();
      ps.identity = pre.identity();
    }
    ps.time = timer.elapsed() - t0;
    if (qps == QpPresolveStatus::Infeasible) {
      r.status = Status::Infeasible;
      r.bound = sense * kInf;
      r.stats.root_bound = r.bound;
      r.stats.time = timer.elapsed();
      return r;
    }
    sp = &pre.reduced();
  }
  // Convexity of the problem solved (cross terms with fixed columns are linear terms).
  const int bound_level = qp_bound_level();
  // MILP_NEAR_CONVEX=2: a defect below 1e-10 of the diagonal is a perturbation too, which the proof of the bound takes off it.
  const bool proves = bound_level > 1 && model.num_integers() == 0;
  const ConvexityResult cv = check_convexity(sp->Q, proves, proves && near_convex_level() > 1);
  if (!cv.convex || (model.num_integers() > 0 && !taken_as_convex(cv))) {
    std::string msg = cv.message;
    if (model.sense == ObjSense::Maximize) msg += " (maximization needs a concave objective)";
    log_nonconvex(log, msg);
    r.status = Status::NonConvex;
    r.stats.time = timer.elapsed();
    return r;
  }
  if (cv.perturbed) log.log(1, "WARNING: %s\n", cv.message.c_str());
  const std::vector<double>& shift = cv.diag_shift;
  auto postsolve = [&](const std::vector<double>& x) { return sp == &p ? x : pre.postsolve(x); };
  const int threads = params.threads > 0 ? params.threads : static_cast<int>(std::thread::hardware_concurrency());
  if (model.num_integers() == 0) {
    if (!start.empty()) log.summary("QP: the start solution is not used (the barrier has no warm start)\n");
    QpSolution qs;
    bool no_duals = false;
    // MILP_QP_BOUND (T-0780; qp_bound_level). 0: the bound is a copy of the objective, and a wrong answer shows no gap. 1: the
    // bound that the duals prove (qp_dual_gap). 2, and 3, the default: and an answer is OPTIMAL only if that bound proves it. If
    // the gap is above kQpGapTol the point is polished (qp_polish), and the methods that have not run yet solve the problem too
    // (careful_conic, then the barrier, each polished as well) until it is below. The answer is the one with the smallest
    // gap, the bound the best of all. The status is OPTIMAL if that gap is within the requested one or kQpGapTol,
    // whichever is larger, else NUMERIC with the point and the bound, as the MIQP search ends.
    bool barrier_ran = false;
    auto run_barrier = [&] {
      barrier_ran = true;
      QpOptions qo;
      qo.time_limit = params.time_limit - timer.elapsed();
      qo.threads = std::max(1, threads);
      qo.log = &log;
      qo.ray_as_read = bound_level > 1;  // the shift's steps of MILP_QP_BOUND=2: never in place of a ray of the model as read
      qs = solve_qp(*sp, sp->col_lb, sp->col_ub, qo, shift);
    };
    ConicProblem cp;
    ConicMap cmap;
    ConicOptions co;
    bool conic_ran = false;
    // Takes the conic method's point if it satisfies the problem; `missed` is by how much it does not.
    double missed = 0.0;
    auto take = [&](const ConicResult& cr) {
      if (cr.status != ConicStatus::Optimal) return false;
      missed = sp->max_violation(cr.x);
      bool accept = missed <= 1e-6;
      if (conic_col_size() || co.careful || bound_level > 1) {
        // The point within the bounds, as it is returned below (T-0780). It can be better than the method's own: a bound of
        // 3e6 missed by 4e-5 is 1e-11 of it, and the barrier, which is not scaled, then failed (only if that does not
        // move the objective). It can be worse: a column moved by 5e-7 to its bound moved a row by 1.8e-6.
        std::vector<double> xb = cr.x;
        for (Index j = 0; j < sp->num_cols(); ++j) xb[j] = std::clamp(xb[j], sp->col_lb[j], sp->col_ub[j]);
        const double f = sp->objective(cr.x), fb = sp->objective(xb);
        missed = sp->max_violation(xb);
        accept = missed <= 1e-6 && (accept || (!cr.reduced_accuracy && std::abs(fb - f) <= 1e-6 * std::max(1.0, std::abs(f))));
      }
      if (!accept) return false;
      qs.status = QpStatus::Optimal;
      qs.x = cr.x;
      // Within the bounds exactly, as the barrier's point (a fixed column came back 3.0000000000000004 for 3).
      for (Index j = 0; j < sp->num_cols(); ++j) qs.x[j] = std::clamp(qs.x[j], sp->col_lb[j], sp->col_ub[j]);
      qs.approximate = cr.reduced_accuracy;
      // Row duals as the QP barrier's (p's minimization): A rows and orthant G rows are sign times a row.
      qs.y.assign(static_cast<size_t>(sp->num_rows()), 0.0);
      for (size_t k = 0; k < cmap.a_kind.size(); ++k) {
        if (cmap.a_kind[k] == 0) qs.y[cmap.a_index[k]] -= cmap.a_sign[k] * cr.y[k];
      }
      for (Index k = 0; k < cp.l; ++k) {
        if (cmap.g_kind[k] == 0) qs.y[cmap.g_index[k]] -= cmap.g_sign[k] * cr.z[k];
      }
      no_duals = false;
      return true;
    };
    // The conic method again, once, with ConicOptions::careful: the other column sizes; no stall test (it had stopped a
    // model that converges in 24 iterations after 17, in ordinary units too, where the barrier then solves it); a guard
    // against the cycles of its second-order correction. False (and qs as it was, but for the iterations) without a point.
    auto careful_conic = [&] {
      if (!conic_ran || co.careful || !(params.time_limit - timer.elapsed() > 0.0) || qp_work_stopped()) return false;
      co.careful = true;
      co.time_limit = params.time_limit - timer.elapsed();
      const ConicResult again = solve_conic(cp, co);
      qs.iterations += again.iterations;
      return take(again);
    };
    if (sp->num_cols() == 0) {
      // Presolve fixed every column (and removed every row).
      qs.status = QpStatus::Optimal;
    } else {
      // The conic interior-point method (homogeneous self-dual) with Q as its P, row duals from its A / G duals
      // through the ConicMap; the QP barrier on anything but an optimum or the time limit: its infeasibility
      // certificates are not trusted (Maros-Meszaros QFORPLAN / QGFRDXPN / QSHELL, objectives of 1e9 to 1e12: "primal
      // infeasible", the barrier's optimum in 0.0 s), nor its dual ones (unbounded or infeasible?). The barrier
      // stalls where the embedding does not (QPLIB_8559 / 8567: primal infeasibility -4% per iteration; conic 5 s).
      // MILP_QP_CONIC=0: the barrier only.
      const char* qc = std::getenv("MILP_QP_CONIC");
      bool done = false;
      if (!(qc && *qc == '0') && conic_relaxation(*sp, cp, nullptr, &cmap)) {
        if (!shift.empty()) {
          std::vector<Index> J, I;
          std::vector<double> V;
          for (Index j = 0; j < cp.P.num_major; ++j)
            for (Index k = cp.P.begin(j); k < cp.P.end(j); ++k) J.push_back(j), I.push_back(cp.P.index[k]), V.push_back(cp.P.value[k]);
          for (Index j = 0; j < sp->num_cols(); ++j)
            if (shift[j] != 0.0) J.push_back(j), I.push_back(j), V.push_back(shift[j]);
          cp.P = SparseMatrix::from_triplets(sp->num_cols(), sp->num_cols(), J, I, V);
        }
        co.log = &log;
        co.time_limit = std::max(0.0, params.time_limit - timer.elapsed());
        co.threads = std::max(1, threads);
        conic_ran = true;
        const ConicResult cr = solve_conic(cp, co);
        done = true;
        qs.iterations = cr.iterations;
        no_duals = true;
        if (take(cr)) {
          // qs is the conic method's point.
        } else if (cr.status == ConicStatus::Optimal) {
          // Residuals relative to large data norms can hide an absolute violation (QPLIB_10034 at reduced accuracy:
          // the objective 1.2e-3 off): the barrier decides.
          log.log(1, "QP: the conic point violates the problem by %.2e: the barrier instead\n", missed);
          done = false;
          no_duals = false;
        } else if (cr.status == ConicStatus::TimeLimit) {
          qs.status = QpStatus::TimeLimit;
        } else {
          done = false;
          no_duals = false;
        }
        if (!done) {
          run_barrier();
          done = true;
          if (qs.status == QpStatus::NumericalError && (conic_col_size() || bound_level > 1)) {
            qs.iterations += cr.iterations;
            careful_conic();
          }
        }
      }
      if (!done) run_barrier();
    }
    r.stats.barrier_iterations = qs.iterations;
    r.stats.lp_iterations = qs.iterations;
    switch (qs.status) {
      case QpStatus::Optimal: r.status = Status::Optimal; break;
      case QpStatus::Infeasible: r.status = Status::Infeasible; break;
      case QpStatus::Unbounded: r.status = Status::Unbounded; break;
      case QpStatus::InfeasibleOrUnbounded: r.status = Status::InfeasibleOrUnbounded; break;
      case QpStatus::TimeLimit: r.status = qp_work_stopped() ? Status::IterationLimit : Status::TimeLimit; break;
      case QpStatus::NumericalError: r.status = Status::NumericalError; break;
    }
    if (qs.status == QpStatus::Optimal) {
      // A method's point and row duals (those of p's minimization) in the model's columns and rows.
      struct Answer {
        std::vector<double> x, y, d;
        double objective = 0.0;
      };
      auto answer = [&](const QpSolution& q) {
        Answer a;
        a.x = postsolve(q.x);
        a.objective = model.reported_objective(0, a.x, model.objective_value(a.x));
        if (no_duals) return a;
        if (sp == &p) {
          a.y = q.y;
          a.d = qp_reduced_costs(p, a.x, a.y);
        } else {
          pre.postsolve_duals(a.x, q.y, a.y, a.d);
        }
        return a;
      };
      Answer a = answer(qs);
      r.has_solution = true;
      r.bound = a.objective;
      if (qs.approximate) log.summary("QP: solved only to about 1e-6 (numerical difficulties)\n");
      if (bound_level > 0 && !no_duals) {
        std::vector<double> perturbation;  // the shift in p's columns
        if (!shift.empty()) {
          perturbation.assign(static_cast<size_t>(p.num_cols()), 0.0);
          for (Index j = 0; j < sp->num_cols(); ++j) perturbation[sp == &p ? j : pre.col_map()[j]] = shift[j];
        }
        Index unlimited = 0;  // columns in which the bound is only that of the objective with twice the shift (qp_dual_gap)
        auto measured = [&](const Answer& b, const QpDualGap& g) {
          log.log(1, "QP: bound from the duals: gap %.3g (relative %.3g; rows %.3g, columns %.3g, column %d), free duals %.3g\n",
                  g.gap, std::max(0.0, g.gap) / std::max(1.0, std::abs(b.objective)), g.rows, g.cols, g.worst_col, g.free_dual);
          if (!shift.empty()) {
            log.log(1, "QP: the quadratic objective is convex only up to a perturbation: the bound is lowered by %.3g\n", g.perturbed);
            unlimited = std::max(unlimited, g.unlimited);
          }
          return std::max(0.0, g.gap);
        };
        double gap = measured(a, qp_dual_gap(p, a.x, a.y, perturbation));
        double bound = sense * a.objective - gap;  // p's minimization
        double lowest = sense * a.objective;       // of the points
        if (bound_level > 1) {
          auto within = [&](double tol) { return sense * a.objective - bound <= tol * std::max(1.0, std::abs(a.objective)); };
          auto open = [&] { return !within(kQpGapTol); };
          auto compare = [&](Answer b, const QpDualGap& g) {
            const double gap_b = measured(b, g);
            const bool holds = p.max_violation(b.x) <= 1e-6, better = gap_b < gap && holds;
            if (holds) lowest = std::min(lowest, sense * b.objective);
            if (unlimited == 0) bound = std::max(bound, sense * b.objective - gap_b);
            if (better) a = std::move(b), gap = gap_b;
            // Each pair's shifted objective is another one then, its bound no bound for the next pair's point. A point below it
            // shows that it is none for the model as read either.
            if (unlimited > 0) bound = std::min(sense * a.objective - gap, lowest);
          };
          auto missing = [&](const char* name) {
            log.summary("QP: the bound %.10g does not meet the objective %.10g: %s\n", sense * bound, a.objective, name);
          };
          // The gap that gap_report warns of: relative to the objective itself, so it can be far below kQpGapTol.
          auto warned = [&] {
            const double f = std::abs(a.objective);
            return sense * a.objective - bound > std::max({params.mip_abs_gap, params.mip_rel_gap * f, 1e-9 * std::max(1.0, f)});
          };
          auto polish = [&](const Answer& b) {
            if (!(open() || warned()) || !(params.time_limit - timer.elapsed() > 0.0) || qp_work_stopped()) return;
            missing("the active set's equations");
            Answer c;
            c.x = b.x, c.y = b.y;
            const QpDualGap g = qp_polish(p, c.x, c.y, perturbation);
            if (!(g.gap < kInf)) return;
            c.objective = model.reported_objective(0, c.x, model.objective_value(c.x));
            c.d = qp_reduced_costs(p, c.x, c.y);
            compare(std::move(c), g);
          };
          auto second = [&](const char* name, auto&& solve_again) {
            if (!open()) return;
            if (t_qp_defect_depth > 0 && qp_defect_level() < 2) return;  // a part of MILP_QP_DEFECT's branch
            missing(name);
            if (!solve_again()) return;
            const Answer b = answer(qs);
            compare(b, qp_dual_gap(p, b.x, b.y, perturbation));
            polish(b);
          };
          polish(Answer(a));
          second("the conic method again", careful_conic);
          second("the barrier as well", [&] {
            if (barrier_ran || sp->num_cols() == 0 || !(params.time_limit - timer.elapsed() > 0.0)) return false;
            if (qp_work_stopped()) return false;
            const int iterations = qs.iterations;
            run_barrier();
            qs.iterations += iterations;
            return qs.status == QpStatus::Optimal;
          });
          r.stats.barrier_iterations = r.stats.lp_iterations = qs.iterations;
          if (open()) {
            const double proven = sense * a.objective - bound;
            const bool enough = within(std::max(params.mip_rel_gap, kQpGapTol)) || proven <= params.mip_abs_gap;
            log.summary("QP: the bound %.10g proves the point %.10g to a gap of %.3g (relative %.3g), %s\n", sense * bound,
                        a.objective, proven, proven / std::max(1.0, std::abs(a.objective)),
                        enough ? "within the requested one" : "more than requested: the status is numerical trouble");
            if (!enough) r.status = qp_work_stopped() ? Status::IterationLimit : Status::NumericalError;
            // MILP_QP_DEFECT (see qp_defect_enabled): the gap of the increased diagonal closed by splitting its box.
            if (!enough && qp_defect_enabled() && t_qp_defect_depth == 0 && !shift.empty() && unlimited == 0 &&
                model.objectives.empty()) {
              const DefectAnswer d = qp_defect_branch(model, p, params, timer, log, perturbation, sense * a.objective, bound);
              if (d.ran) {
                if (d.improved) {
                  // The part's duals are those of its box: none for the model.
                  a.x = d.x, a.objective = d.objective, a.y.clear(), a.d.clear();
                  no_duals = true;
                }
                bound = d.bound;
                r.status = d.status;
                r.gap_ruled = true;
                r.stats.nodes = d.nodes;
                r.stats.lp_iterations += d.iterations;
              }
            }
          }
        }
        if (unlimited > 0) {
          log.log(1,
                  "WARNING: the bound is that of the objective with the increased diagonal (twice the increase that makes Q "
                  "convex; %d columns have no limits)\n",
                  unlimited);
          // That objective has an optimum along every direction. Where the model as read falls without end there is none, and
          // where the gap above allows for it (a slope of 1e-6 and an increase of 2e-6, twice the shift: -1/4) only the proof
          // tells.
          const double left = params.time_limit - timer.elapsed();
          const QuadRay ray = quad_ray(p, p.num_rows(), &p.Q, p.col_lb, p.col_ub, a.x, std::max(1.0, left));
          if (ray.verdict == QuadRay::Proven) {
            log.log(1, "Unbounded: a direction of the model's own rows and quadratic terms\n");
            r.status = Status::Unbounded;
            bound = -kInf;
            no_duals = true;
          } else if (ray.verdict == QuadRay::Unknown && r.status == Status::Optimal) {
            log.summary("QP: not known whether the objective falls without end: the status is %s\n",
                        qp_work_stopped() ? "the work limit" : "numerical trouble");
            r.status = qp_work_stopped() ? Status::IterationLimit : Status::NumericalError;
          }
        }
        // (One method's bound can be a rounding or a tolerance above the other's point.)
        r.bound = sense * std::min(bound, sense * a.objective);
      }
      r.x = std::move(a.x);
      r.objective = a.objective;
      // Duals in the model's sense (p minimizes sense * f).
      if (!no_duals) {
        r.row_dual = std::move(a.y);
        r.reduced_cost = std::move(a.d);
        r.has_duals = true;
        for (double& v : r.row_dual) v *= sense;
        for (double& v : r.reduced_cost) v *= sense;
      }
    } else if (qs.status == QpStatus::Infeasible) {
      r.bound = sense * kInf;
    }
    r.stats.root_bound = r.bound;
    r.stats.time = timer.elapsed();
    return r;
  }
  MiqpOptions mo;
  mo.threads = std::max(1, threads);
  mo.diag_shift = shift;
  if (tracer) mo.on_trace = tracer->hook();
  if (!start.empty()) mo.start = sp == &p ? start : pre.crush(start);
  MiqpResult mr;
  if (sp->num_cols() == 0) {
    mr.status = Status::Optimal;
    mr.has_solution = true;
    mr.bound = mr.root_bound = sp->offset;
  } else {
    mr = miqp_solve(*sp, params, log, timer, mo);
  }
  if (mr.status == Status::NumericalError && !mr.has_solution && !t_in_race && !model.has_logical() &&
      timer.elapsed() < params.time_limit) {
    // The MIQP search's QP relaxations failed (a nearly singular Q: QPLIB_10040 / 10057 / 10060, convex up to the
    // 1e-6 perturbation, NUMERIC in 0.1 s; by the outer approximation OPTIMAL in 0.1-0.4 s): the outer approximation
    // in the MILP search instead, its result if it has one.
    log.summary("MIQP: numerical failure, the outer approximation in the MILP search instead\n");
    SolveResult ro = solve_oa(model, params, start, timer, log, tracer);
    if (ro.has_solution || ro.status == Status::Optimal || ro.status == Status::Infeasible) return ro;
  }
  r.status = mr.status;
  r.has_solution = mr.has_solution;
  if (mr.has_solution) {
    r.x = postsolve(mr.x);
    r.objective = model.objective_value(r.x);
  }
  r.bound = sense * mr.bound;
  r.stats.nodes = mr.nodes;
  r.stats.barrier_iterations = mr.barrier_iterations;
  r.stats.lp_iterations = mr.barrier_iterations + mr.lp_iterations;
  r.stats.root_bound = sense * mr.root_bound;
  r.stats.time = timer.elapsed();
  return r;
}

}  // namespace

SolveResult solve(const Model& model, const SolverParams& params) { return solve(model, params, {}); }

namespace {

// MILP_COL_UNIT >= 2: the point x of R.model, the reformulation of `scaled`, in the user's units, with a violation of at most
// 1e-6 there; empty if it is not found. A zero that a logical constraint asks for is one within 1e-6 in the search, which is
// 2^45 times as much in the user's unit. So it has to be exact: set to 0 in x if the rows allow it, else by the LP
// with the integers of x and its zeros fixed. (Example: an SOS member at 1e-6, whose row is violated by 3e-6 without it.)
std::vector<double> exact_zeros_point(const Model& user, const Model& scaled, const ColumnUnits& units,
                                      const LogicalReformulation& R, const std::vector<double>& x,
                                      const SolverParams& params, const Timer& timer) {
  const size_t n = static_cast<size_t>(user.num_cols());
  auto holds = [&](std::vector<double>& y) {
    units.to_model(y);
    return user.violation(y).max() <= 1e-6;
  };
  const std::vector<double> zeros =
      with_exact_zeros(scaled, std::vector<double>(x.begin(), x.begin() + static_cast<long>(n)));
  std::vector<double> y = zeros;
  if (holds(y)) return y;
  Model lp = R.model;
  auto fix = [&](Index j, double v) { lp.col_lb[j] = lp.col_ub[j] = v; };
  for (Index j = 0; j < lp.num_cols(); ++j) {
    if (is_integral_type(lp.col_type[j])) fix(j, std::round(x[j]));
  }
  for (Index j = 0; j < user.num_cols(); ++j) {
    if (is_semi_type(scaled.col_type[j]) && zeros[j] == 0.0) fix(j, 0.0);
  }
  for (const SosConstraint& s : scaled.sos) {
    for (const Index j : s.cols) {
      if (zeros[j] == 0.0) fix(j, 0.0);
    }
  }
  for (const Implication& im : R.implications) {
    if (std::round(x[im.z]) == im.zval) fix(im.col, 0.0);
  }
  SolverParams one = params;
  one.time_limit = std::max(params.time_limit, timer.elapsed() + 1.0);  // the limit may be what ended the search
  const QpRepairGrace grace;
  one.node_limit = -1;
  const SolveResult r = solve_plain(lp, {}, one, {}, timer, Logger(0), nullptr, nullptr, false, &scaled, true, false);
  if (!r.has_solution) return {};
  y.assign(r.x.begin(), r.x.begin() + static_cast<long>(n));
  return holds(y) ? y : std::vector<double>{};
}

// A linear model with semi-continuous columns, SOS sets or indicator constraints: solved as a plain MILP with auxiliary
// binaries (reformulate.hpp). MILP_LOGIC_BIGM overrides params.logic_big_m (diagnostics). allow_units = false: without
// MILP_COL_UNIT.
SolveResult solve_logical(const Model& user, const SolverParams& params, const std::vector<double>& start,
                          const Timer& timer, const Logger& log, IncumbentReporter* reporter, IncumbentTracer* tracer,
                          bool allow_units = true) {
  const long long work_start = work::now();
  // MILP_COL_UNIT >= 2 (col_unit.hpp): from here to the point's way back below, the model is in scaled columns.
  Model scaled;
  ColumnUnits units;
  const bool whole = column_units_mode() >= 2;
  if (whole && allow_units) units = scale_tiny_columns(user, &scaled, log, column_units_mode());
  const Model& model = units.active() ? scaled : user;
  const char* env_big_m = std::getenv("MILP_LOGIC_BIGM");
  const LogicalReformulation R = reformulate_logical(model, env_big_m ? std::atof(env_big_m) : params.logic_big_m);
  log.summary("Logical constraints: %d semi-continuous, %zu SOS, %zu indicator -> %d auxiliary columns, %d rows (%d with big-M), "
              "%zu implications\n", model.num_semi(), model.sos.size(), model.indicators.size(), R.aux_cols, R.aux_rows,
              R.big_m, R.implications.size());
  std::vector<double> st = start;
  if (!st.empty()) {
    if (units.active()) {
      st.resize(static_cast<size_t>(user.num_cols()), std::numeric_limits<double>::quiet_NaN());
      units.to_scaled(st);
    }
    st = R.extend(st);
  }
  SolveResult r = solve_plain(R.model, R.implications, params, st, timer, log, reporter, tracer, false, &model, true,
                              allow_units && !whole, true, units.active() ? &units : nullptr);
  if (r.has_solution) {
    const std::vector<double> searched = r.x;
    r.x.resize(static_cast<size_t>(model.num_cols()));
    snap_logical(model, r.x);
    if (units.active()) {
      const double scaled_viol = model.violation(r.x).max();
      units.to_model(r.x);
      const double viol = user.violation(r.x).max();
      bool holds = viol <= std::max(1e-6, scaled_viol);
      std::vector<double> known;  // as in solve_plain
      if (!holds && !interrupted()) {
        std::vector<double> y = exact_zeros_point(user, model, units, R, searched, params, timer);
        const double worse = y.empty() ? kInf : std::abs(user.objective_value(y) - r.objective);
        holds = repair_holds(worse, r.objective, r.status);
        if (holds) {
          log.log(1, "Column units: the point violates the model by %.3g (%.3g scaled); repaired, the objective moved by "
                     "%.3g\n", viol, scaled_viol, worse);
          r.x = std::move(y);
        } else {
          known = std::move(y);
        }
      }
      if (!holds && !interrupted()) {
        log.log(1, "Column units: the point violates the model by %.3g (%.3g scaled); solved again without the scaling\n",
                viol, scaled_viol);
        count_column_unit_again();
        SolverParams again = params;  // with what is left of the limits (the time is the timer's)
        if (again.work_limit >= 0.0) {
          again.work_limit = std::max(0.0, again.work_limit - static_cast<double>(work::now() - work_start));
        }
        if (again.node_limit >= 0) again.node_limit = std::max(0LL, again.node_limit - r.stats.nodes);
        SolveResult s = solve_logical(user, again, known.empty() ? start : known, timer, log, reporter, tracer, false);
        keep_scaled_bound(s, r.bound, user.sense == ObjSense::Maximize, log);
        return s;
      }
    }
    r.objective = user.objective_value(r.x);
    if (units.active()) {
      // A value put on its bound may make the point better than the optimum the search proved, as in solve_plain.
      r.bound = user.sense == ObjSense::Maximize ? std::max(r.bound, r.objective) : std::min(r.bound, r.objective);
    }
    const double viol = user.violation(r.x).max();
    if (!(viol <= 1e-5)) log.log(1, "WARNING: solution violates the logical constraints by %.3g\n", viol);
  }
  r.stats.time = timer.elapsed();
  return r;
}

// A model with a quadratic objective or quadratic constraints, by the route that its convexity asks for.
SolveResult solve_quadratic_routes(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                   const Timer& timer, const Logger& log, IncumbentTracer* tracer) {
  // Quadratic constraints: outer approximation in the MILP search (solve_oa). A model these routes find not convex
  // goes on to spatial branch-and-bound (solve_spatial).
  if (!model.has_logical()) {
    const char* sp = std::getenv("MILP_SPATIAL");
    const bool spatial = !(sp && *sp == '0');
    t_spatial_next = spatial;
    SolveResult r = model.has_quadratic_rows() ? solve_oa(model, params, start, timer, log, tracer)
                                               : solve_quadratic(model, params, start, timer, log, tracer);
    t_spatial_next = false;
    if (r.status != Status::NonConvex || !spatial) return r;
    std::string why;
    ++t_spatial_depth;
    auto rs = [&] {
      struct Leave {
        ~Leave() { --t_spatial_depth; }
      } leave;
      return solve_spatial(model, params, start, timer, log, tracer, why);
    }();
    if (rs) {
      if (t_spatial_depth == 0) settle_quad_point(model, params, *rs, timer, log);
      rs->stats.presolve.identity = false;  // (its own solves; MILP_ANSWER_RETRY_SAME reads only the QP presolve's route)
      return *rs;
    }
    log.log(1, "ERROR: the model is not convex, and spatial branch-and-bound does not apply: %s\n", why.c_str());
    return r;
  }
  if (model.has_quadratic_rows()) return solve_oa(model, params, start, timer, log, tracer);
  const LogicalReformulation R = reformulate_logical(model, params.logic_big_m);
  if (!R.implications.empty()) {
    throw std::runtime_error("logical constraints without finite big-M bounds are not supported yet with a "
                             "quadratic objective");
  }
  log.summary("Logical constraints: %d semi-continuous, %zu SOS, %zu indicator -> %d auxiliary columns, %d rows\n",
              model.num_semi(), model.sos.size(), model.indicators.size(), R.aux_cols, R.aux_rows);
  SolveResult r = solve_quadratic(R.model, params, start.empty() ? start : R.extend(start), timer, log, tracer);
  if (r.has_solution) {
    r.x.resize(static_cast<size_t>(model.num_cols()));
    snap_logical(model, r.x);
    r.objective = model.objective_value(r.x);
  }
  return r;
}

// MILP_NEAR_CONVEX (near_convex.hpp): a model with forms that are convex only with a raised diagonal, solved as `near`
// rewrites it. The new model is a relaxation, so its bound and its INFEASIBLE are the model's. Its point is one of the
// model but for what the chords cost in a row (kNearRowTol of the side), and its objective is computed again from the
// model's own terms. The chords of the objective are paid by its gap, half of it, the search having the other half; where
// that leaves the gap open, a second solve splits the objective, and the better bound and point of the two are the answer's.
// Such an objective is known no better than its defect, and the gap is the nonconvex route's, no less than 1e-6 absolute
// (gap_ruled): QPLIB_10062 has the optimum 0, and 1e-10 below that was not proven in 700 nodes that began at -7e-8.
constexpr double kNearRowTol = 1e-7;
constexpr double kNearAbsGap = 1e-6;
SolveResult solve_near_convex(const Model& model, NearConvex& near, const SolverParams& params,
                              const std::vector<double>& start, const Timer& timer, const Logger& log,
                              IncumbentTracer* tracer) {
  const long long work_start = work::now();
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  std::vector<double> lo = model.col_lb, hi = model.col_ub;
  if (const std::vector<Index> wide = near.wide(model); !wide.empty() && !model.has_logical()) {
    std::vector<char> quad, bad;
    std::vector<QuadRow> rows;
    size_t cones = 0;
    std::string why;
    build_quad_rows(model, quad, rows, cones, why, &bad);
    {
      Model lin = model;
      lin.q_row.clear(), lin.q_col.clear(), lin.q_val.clear();
      lin.qr_row.clear(), lin.qr_i.clear(), lin.qr_j.clear(), lin.qr_val.clear();
      lin.remove_rows(quad);
      implied_bounds(lin, lo, hi);
    }
    quad_row_bounds(model, lo, hi);
    std::vector<Index> open;
    for (const Index j : wide) {
      if (!is_finite(lo[j]) || !is_finite(hi[j])) open.push_back(j);
    }
    if (convex_part_bounds(model, bad, open, params, timer, lo, hi) > 0) quad_row_bounds(model, lo, hi);
  }
  SolverParams asked = params;  // the gap that an answer is held to here
  if (near.objective()) asked.mip_abs_gap = std::max(asked.mip_abs_gap, kNearAbsGap);
  const auto open_gap = [&](SolveResult a) {
    a.gap_ruled = false;  // its measure allows the relative gap of 1 at any smaller objective
    return gap_left_open(model, asked, a);
  };
  SolveResult r, first;
  first.bound = -sense * kInf;
  long long nodes = 0, iterations = 0;
  std::vector<double> from = start;
  for (bool chords = true;; chords = false) {
    const Model changed = near.rewrite(model, lo, hi, kNearRowTol, chords ? 0.5 * std::max(params.mip_rel_gap, 1e-6) : 0.0);
    near.log_summary(log);
    if (near.split() > 0 && model.has_logical()) {
      log.log(1, "ERROR: a quadratic form that is convex only with a raised diagonal, on columns whose bounds do not pay "
                 "for the raise, beside logical constraints: not convex, and spatial branch-and-bound does not take "
                 "logical constraints\n");
      r = first;  // a point and a bound with a gap between them, if the chords were tried
      r.status = chords ? Status::NonConvex : Status::NumericalError;
      break;
    }
    SolverParams left = params;  // the limits less what is used (the time is the timer's)
    if (left.work_limit >= 0.0) left.work_limit = std::max(0.0, left.work_limit - static_cast<double>(work::now() - work_start));
    if (left.node_limit >= 0) left.node_limit = std::max(0LL, left.node_limit - nodes);
    left.mip_abs_gap = asked.mip_abs_gap;
    if (near.objective_charge() > 0.0) left.mip_rel_gap *= 0.5, left.mip_abs_gap *= 0.5;
    r = solve_quadratic_routes(changed, left, near.extend(from), timer, log, tracer);
    // A route that ends without a bound (NONCONVEX with MILP_SPATIAL=0) leaves -inf for either sense. For a maximization
    // that is a bound better than any, and the lines below would put it on the point: a gap of 0 that nothing proves.
    if (r.status != Status::Infeasible && r.bound == sense * kInf) r.bound = -sense * kInf;
    if (near.objective()) r.gap_ruled = true;
    nodes += r.stats.nodes, iterations += r.stats.lp_iterations;
    if (r.has_solution) {
      r.x.resize(static_cast<size_t>(model.num_cols()));
      r.objective = model.objective_value(r.x);
      if (sense * (r.bound - r.objective) > 0.0) r.bound = r.objective;
      if (t_spatial_depth == 0) settle_quad_point(model, params, r, timer, log);
    }
    if (r.has_duals) {
      r.row_dual.resize(static_cast<size_t>(model.num_rows()));
      r.reduced_cost.resize(static_cast<size_t>(model.num_cols()));
    }
    if (!chords) {
      // Both bounds are the model's, and so are both points: no solution contradicts the first one.
      if (r.status == Status::Infeasible && first.has_solution) r.status = Status::NumericalError, r.bound = first.bound;
      if (first.has_solution && (!r.has_solution || sense * (r.objective - first.objective) > 0.0)) {
        r.has_solution = true;
        r.x = first.x;
        r.objective = first.objective;
      }
      if (sense * (first.bound - r.bound) > 0.0) r.bound = first.bound;
      if (r.has_solution && sense * (r.bound - r.objective) > 0.0) r.bound = r.objective;
      if (gap_left_open(model, params, r)) r.status = Status::NumericalError;
      break;
    }
    // A tree that did not settle a node (NUMERIC) is one more reason: the form with its chords is all but flat along the
    // direction of its defect, and the split one is not solved by the same quadratic programs.
    if (!(near.objective_charge() > 0.0) || !(open_gap(r) || r.status == Status::NumericalError)) break;
    log.log(1, "With chords for the objective's squares the answer is %s (objective %.10g, bound %.10g), which leaves the gap "
               "open: the objective is split (MILP_NEAR_CONVEX)\n",
            to_string(r.status), r.has_solution ? r.objective : sense * kInf, r.bound);
    if (r.has_solution) from = r.x;
    first = r;
  }
  r.stats.nodes = nodes;
  r.stats.lp_iterations = iterations;
  r.stats.presolve.identity = false;  // the model solved is not the one given (MILP_ANSWER_RETRY_SAME)
  r.stats.time = timer.elapsed();
  return r;
}

// A model with a quadratic objective or quadratic constraints, in the units it has.
SolveResult solve_quadratic_model(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                  const Timer& timer, const Logger& log, IncumbentTracer* tracer) {
  if (near_convex_enabled()) {
    long long work = 0;
    std::optional<NearConvex> near;
    {
      const work::Collect tests(&work);  // a model whose forms are convex as they are is solved as without the switch
      near.emplace(model);
    }
    if (near->active()) {
      work::add(work);
      return solve_near_convex(model, *near, params, start, timer, log, tracer);
    }
  }
  return solve_quadratic_routes(model, params, start, timer, log, tracer);
}

// m with the choices that its point x makes: the integers at their rounded values, a semi-continuous column at 0 or within
// its bounds, the SOS members outside the nonzero pattern at 0, and the rows of the indicators that x switches on. What is
// left has neither integers nor logical constraints, and its points are points of m.
Model with_choices_of(const Model& m, const std::vector<double>& x) {
  Model f = m;
  f.sos.clear();
  f.indicators.clear();
  const auto fix = [&](Index j, double v) { f.col_lb[j] = f.col_ub[j] = v; };
  for (Index j = 0; j < m.num_cols(); ++j) {
    const double beyond = std::max(m.col_lb[j] - x[j], x[j] - m.col_ub[j]);
    if (is_semi_type(m.col_type[j]) && std::abs(x[j]) < beyond) {
      fix(j, 0.0);
    } else if (is_integral_type(m.col_type[j])) {
      fix(j, std::round(x[j]));
    }
    f.col_type[j] = VarType::Continuous;
  }
  for (const SosConstraint& s : m.sos) {
    const size_t k = s.cols.size(), span = static_cast<size_t>(s.type);
    if (k <= span) continue;
    std::vector<size_t> ord(k);
    for (size_t t = 0; t < k; ++t) ord[t] = t;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return s.weights[a] < s.weights[b]; });
    // The pattern with the least outside it. Of equals the one with the most inside: a pair of neighbours is the two
    // nonzeros, not the larger of them and a 1e-13 on its other side.
    size_t keep = 0;
    double least = kInf, most = 0.0;
    for (size_t t = 0; t + span <= k; ++t) {
      double in = 0.0, out = 0.0;
      for (size_t u = 0; u < k; ++u) {
        const double v = std::abs(x[s.cols[ord[u]]]);
        if (u >= t && u < t + span) in += v;
        else out = std::max(out, v);
      }
      if (out < least || (out == least && in > most)) least = out, most = in, keep = t;
    }
    for (size_t t = 0; t < k; ++t) {
      if (t < keep || t >= keep + span) fix(s.cols[ord[t]], 0.0);
    }
  }
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < m.num_cols(); ++j) {
    for (Index q = m.A.begin(j); q < m.A.end(j); ++q) J.push_back(j), I.push_back(m.A.index[q]), V.push_back(m.A.value[q]);
  }
  for (const IndicatorConstraint& c : m.indicators) {
    if (std::abs(x[c.binary] - c.value) >= 0.5) continue;
    const Index row = f.num_rows();
    f.row_lb.push_back(c.lb), f.row_ub.push_back(c.ub), f.row_names.push_back(c.name);
    for (size_t t = 0; t < c.cols.size(); ++t) J.push_back(c.cols[t]), I.push_back(row), V.push_back(c.coefs[t]);
  }
  f.A = SparseMatrix::from_triplets(f.num_cols(), f.num_rows(), J, I, V);
  return f;
}

// MILP_COL_UNIT_QUAD: the answer where the scaled solve's point fails in the user's units and the solve without the scaling
// gave none: it was refused (`again` is empty: logical constraints whose big-M is finite only in the scaled columns), or it
// ended NUMERIC or without a point. r: the scaled solve's answer, its point `searched` in scaled units.
// The choices of that point are kept and the rest is solved once more, with the zeros that the logical constraints ask
// for exact: a zero within 1e-6 in the scaled column is 2^30 times as much in the user's. (Example: an SOS2 member at 2e-10,
// whose row is violated by 0.0067.) A point that holds in the user's units is returned with the scaled search's bound: with
// its status if the objective is the one it ended with, else NUMERIC. Without one nothing proves the scaled answer: it is
// `again`'s, or, without that, the scaled search's bound alone.
SolveResult keep_scaled_answer(const Model& user, const Model& scaled, const ColumnUnits& units,
                               const std::vector<double>& searched, SolveResult r, std::optional<SolveResult> again,
                               const SolverParams& params, const Timer& timer, const Logger& log) {
  std::vector<double> y;
  if (!interrupted() && (user.has_logical() || user.num_integers() > 0)) {
    SolverParams one = params;
    one.time_limit = std::max(params.time_limit, timer.elapsed() + 1.0);  // the limit may be what ended the search
    const QpRepairGrace grace;
    one.work_limit = -1.0;
    one.node_limit = -1;
    SolveResult f = solve_quadratic_model(with_choices_of(scaled, searched), one, {}, timer, Logger(0), nullptr);
    if (f.has_solution) {
      units.to_model(f.x);
      if (user.violation(f.x).max() <= 1e-6) y = std::move(f.x);
    }
  }
  if (y.empty() && again) return *again;
  r.has_duals = false;
  r.row_dual.clear();
  r.reduced_cost.clear();
  if (y.empty()) {
    log.log(1, "Column units: no point that holds without the scaling; the scaled search's bound is kept\n");
    r.has_solution = false;
    r.x.clear();
    r.objective = SolveResult().objective;
    if (r.status == Status::Optimal) r.status = Status::NumericalError;
  } else {
    const double objective = user.objective_value(y), worse = std::abs(objective - r.objective);
    log.log(1, "Column units: the point repaired, the objective moved by %.3g\n", worse);
    if (!repair_holds(worse, r.objective, r.status)) r.status = Status::NumericalError;
    r.x = std::move(y);
    r.objective = objective;
    r.bound = user.sense == ObjSense::Maximize ? std::max(r.bound, objective) : std::min(r.bound, objective);
  }
  r.stats.time = timer.elapsed();
  return r;
}

// MILP_COL_UNIT_QUAD (col_unit.hpp): a quadratic model with its tiny columns brought to ordinary units, solved by the route
// it takes in those, and its answer in the user's units; in any other case solve_quadratic_model.
SolveResult solve_quadratic_units(const Model& user, const SolverParams& params, const std::vector<double>& start,
                                  const Timer& timer, const Logger& log, IncumbentTracer* tracer) {
  Model scaled;
  ColumnUnits units;
  if (quadratic_units_enabled()) units = scale_quadratic_columns(user, &scaled, log);
  if (!units.active()) return solve_quadratic_model(user, params, start, timer, log, tracer);
  const long long work_start = work::now();
  std::vector<double> st = start;
  if (!st.empty()) {
    st.resize(static_cast<size_t>(user.num_cols()), std::numeric_limits<double>::quiet_NaN());
    units.to_scaled(st);
  }
  SolveResult r = solve_quadratic_model(scaled, params, st, timer, log, tracer);
  if (r.has_duals) units.costs_to_model(r.reduced_cost);
  if (!r.has_solution) return r;
  const double scaled_viol = scaled.violation(r.x).max();
  const std::vector<double> searched = r.x;
  units.to_model(r.x);
  const double viol = user.violation(r.x).max();
  if (!(viol <= std::max(1e-6, scaled_viol)) && !interrupted()) {
    log.log(1, "Column units: the point violates the model by %.3g (%.3g scaled); solved again without the scaling\n",
            viol, scaled_viol);
    count_column_unit_again(true);
    SolverParams again = params;  // with what is left of the limits (the time is the timer's)
    if (again.work_limit >= 0.0) {
      again.work_limit = std::max(0.0, again.work_limit - static_cast<double>(work::now() - work_start));
    }
    if (again.node_limit >= 0) again.node_limit = std::max(0LL, again.node_limit - r.stats.nodes);
    std::optional<SolveResult> s;
    try {
      s = solve_quadratic_model(user, again, start, timer, log, tracer);
    } catch (const std::runtime_error& e) {
      // A logical constraint may have a finite big-M in the scaled columns only.
      log.log(1, "Column units: no solve without the scaling: %s\n", e.what());
    }
    // Two solves (and keep_scaled_answer's own): none of them is the identity of the chain (MILP_ANSWER_RETRY_SAME).
    if (s && s->has_solution && s->status != Status::NumericalError) {
      s->stats.presolve.identity = false;
      return *s;
    }
    SolveResult k = keep_scaled_answer(user, scaled, units, searched, std::move(r), std::move(s), params, timer, log);
    k.stats.presolve.identity = false;
    return k;
  }
  r.objective = user.objective_value(r.x);
  // A value put on its bound may make the point better than the optimum that was found, as in solve_plain.
  r.bound = user.sense == ObjSense::Maximize ? std::max(r.bound, r.objective) : std::min(r.bound, r.objective);
  r.stats.time = timer.elapsed();
  return r;
}

// MILP_QP_SUBST (quad_subst.hpp): an objective that is convex only on the rows, solved with the equations of its columns
// without a square put into their cross terms; in any other case solve_quadratic_units. The rows are the model's, so the
// point is one of the model; its objective is computed again from the model's own terms, and where a row's residual moved it
// out of the requested gap the model is solved again as it is.
SolveResult solve_quadratic_substituted(const Model& user, const SolverParams& params, const std::vector<double>& start,
                                        const Timer& timer, const Logger& log, IncumbentTracer* tracer) {
  Model changed;
  QuadSubstitution s;
  if (quad_subst_enabled()) s = substitute_cross_terms(user, &changed, log);
  if (!s.active()) return solve_quadratic_units(user, params, start, timer, log, tracer);
  const long long work_start = work::now();
  SolveResult r = solve_quadratic_units(changed, params, start, timer, log, tracer);
  if (!r.has_solution) return r;
  if (r.has_duals) s.row_duals(r.x, r.row_dual);
  const double sense = user.sense == ObjSense::Maximize ? -1.0 : 1.0;
  // Summed without rounding: the cross terms cancel the squares, and with x of 1e8 the plain sum was 2.6 off.
  const double objective = user.exact_objective_value(0, r.x), moved = sense * (objective - r.objective);
  const double allowed =
      std::max(std::max(params.mip_rel_gap, kQpGapTol) * std::max(1.0, std::abs(objective)), params.mip_abs_gap);
  if (r.status == Status::Optimal && !(std::abs(moved) <= allowed && sense * (objective - r.bound) <= allowed) &&
      !interrupted()) {
    log.log(1, "The model's own objective at the point is %.10g, %.3g from the one with the equations put in "
               "(MILP_QP_SUBST): solved again as it is\n",
            objective, moved);
    SolverParams again = params;  // with what is left of the limits (the time is the timer's)
    if (again.work_limit >= 0.0) {
      again.work_limit = std::max(0.0, again.work_limit - static_cast<double>(work::now() - work_start));
    }
    if (again.node_limit >= 0) again.node_limit = std::max(0LL, again.node_limit - r.stats.nodes);
    SolveResult own = solve_quadratic_units(user, again, start, timer, log, tracer);
    own.stats.presolve.identity = false;  // two solves (MILP_ANSWER_RETRY_SAME)
    // The second solve's answer where it is one, or where its point is the better one. As it is the model may be nonconvex to
    // popso, and that search can end at a limit without a point or with one far from the first (T-1016's x, y and u with
    // x >= 1000: NODE_LIMIT with 998001, the first point's objective and the optimum 0). The first solve's point is of the
    // same rows: where it holds it also refutes an INFEASIBLE. It is NUMERIC, as nothing proves it.
    const bool holds = quad_point_miss(user, r.x).holds;
    const bool finished = own.status == Status::Optimal || own.status == Status::Unbounded ||
                          own.status == Status::InfeasibleOrUnbounded || (own.status == Status::Infeasible && !holds);
    const bool better = own.has_solution && (!holds || (sense * (own.objective - objective) <= 0.0 &&
                                                        quad_point_miss(user, own.x).holds));
    if (finished || better) return own;
    char value[48] = "no point";
    if (own.has_solution) std::snprintf(value, sizeof value, "objective %.10g", own.objective);
    log.log(1, "Solved again as it is (MILP_QP_SUBST): %s, %s; the first solve's point is kept, the status is numerical "
               "trouble\n",
            to_string(own.status), value);
    r.status = Status::NumericalError;
    r.stats.presolve.identity = false;
    r.stats.nodes += own.stats.nodes;
    r.stats.lp_iterations += own.stats.lp_iterations;
  }
  r.objective = objective;
  if (sense * (r.bound - objective) > 0.0) r.bound = objective;
  r.stats.time = timer.elapsed();
  return r;
}

// MILP_ANSWER_EXACT_QUAD (T-0787, the default since T-0836; quad_answer.hpp): the caller's own solve of a quadratic model,
// solved once more without presolve when presolve took part and the OPTIMAL answer's point does not hold. The second
// answer is the solve's if it is finished (OPTIMAL with a point that holds; INFEASIBLE or unbounded) or stopped at a limit with a point that
// holds; else the one of the two whose point misses by less, for answer_exact_report to call NUMERIC. Nodes and LP
// iterations are those of both. An answer whose objective, as the route computes it, is not its point's is NUMERIC here:
// solve() replaces that value by the point's own.
SolveResult solve_quadratic_checked(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                    const Timer& timer, const Logger& log, IncumbentTracer* tracer) {
  const long long work_start = work::now();
  SolveResult r = solve_quadratic_substituted(model, params, start, timer, log, tracer);
  if (!answer_exact_quad() || !r.has_solution) return r;
  // The answer's misses as text: the point's, and the objective's if the route's value is not the point's.
  const auto judge = [&](const SolveResult& a, QuadAnswer& c) {
    c = check_quad_answer_twice(model, a.x);
    std::string text = c.text(model);
    if (const double d = quad_objective_miss(model, a.x, a.objective); d > 0.0) {
      char buf[96];
      std::snprintf(buf, sizeof buf, "its objective is not the %.10g found, by %.4g", a.objective, d);
      text += (text.empty() ? "" : "; ") + std::string(buf);
    }
    return text;
  };
  QuadAnswer c;
  const std::string missed = judge(r, c);
  if (missed.empty()) return r;
  // MILP_QP_BRING_BACK (quad_point.hpp): an OPTIMAL point that misses is moved onto the rows first, before the solve
  // without presolve and MILP_ANSWER_RETRY_SAME. Only where bring_back_quad_point works (no logical constraints) and the
  // objective is one (gap_left_open does not judge several).
  if (r.status == Status::Optimal && quad_bring_back_enabled() && !model.has_logical() && model.objectives.empty()) {
    const double t0 = timer.elapsed();
    std::vector<double> y = r.x;
    QuadPointFix fix;
    // The time limit may be what ended the solve: a second then, for a few pivots (as MILP_QC_POINT).
    const bool found = bring_back_quad_point(model, y, std::max(1.0, params.time_limit - timer.elapsed()), &fix);
    r.stats.lp_iterations += fix.pivots;
    char what[160];
    std::snprintf(what, sizeof what, "MILP_QP_BRING_BACK; %d rounds, %lld pivots, %.3gs", fix.rounds, fix.pivots,
                  timer.elapsed() - t0);
    if (!found) {
      log.log(1, "The returned point does not hold (MILP_ANSWER_EXACT_QUAD): %s; not brought back (%s): no point that "
                 "holds was found next to it\n",
              missed.c_str(), what);
    } else {
      SolveResult b = r;
      b.x = std::move(y);
      b.objective = r.oa_exact ? model.exact_objective_value(0, b.x) : model.objective_value(b.x);
      QuadAnswer d;
      const std::string still = judge(b, d);
      // MILP_QC_POINT's rule (quad_point.cpp, correct_point): better than the bound by more than the gap, one of the two
      // is wrong; a gap open after the move is one that nothing closed.
      const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
      const double beyond = sense * (b.bound - b.objective), size = std::abs(b.objective);
      const bool contradicts =
          beyond > std::max({params.mip_abs_gap, params.mip_rel_gap * size, 1e-9 * std::max(1.0, size)});
      if (beyond > 0.0) b.bound = b.objective;
      const bool taken = still.empty() && !contradicts && !gap_left_open(model, params, b);
      char moved[160];
      std::snprintf(moved, sizeof moved, "the objective moved by %.3g to %.10g, bound %.10g", sense * (b.objective - r.objective),
                    b.objective, b.bound);
      log.log(1, "The returned point does not hold (MILP_ANSWER_EXACT_QUAD): %s; brought back (%s): %s; %s%s\n",
              missed.c_str(), what, moved,
              !still.empty() ? "not taken, it still misses: "
              : taken        ? "taken"
                             : "not taken, the objective is not within the requested gap of the bound",
              still.c_str());
      if (taken) {
        b.stats.time = timer.elapsed();
        return b;
      }
    }
  }
  const auto numeric_objective = [&](SolveResult& a) {
    if (quad_objective_miss(model, a.x, a.objective) > 0.0 && a.status == Status::Optimal) {
      a.status = Status::NumericalError;
    }
  };
  SolverParams again = params;  // with what is left of the limits (the time is the timer's)
  again.presolve = false;
  if (again.work_limit >= 0.0) {
    again.work_limit = std::max(0.0, again.work_limit - static_cast<double>(work::now() - work_start));
  }
  if (again.node_limit >= 0) again.node_limit = std::max(0LL, again.node_limit - r.stats.nodes);
  if (r.status != Status::Optimal || !params.presolve || !r.stats.presolve.ran || interrupted() ||
      timer.elapsed() >= params.time_limit || again.work_limit == 0.0 || again.node_limit == 0) {
    log.log(1, "The returned point does not hold (MILP_ANSWER_EXACT_QUAD): %s; %s\n", missed.c_str(),
            r.status == Status::Optimal ? "no solve without presolve" : to_string(r.status));
    numeric_objective(r);
    return r;
  }
  if (r.stats.presolve.identity && answer_retry_same()) {
    // The solve without presolve is this one again (quad_answer.hpp): it ends at this point, which it does not take.
    log.log(1, "The returned point does not hold (MILP_ANSWER_EXACT_QUAD): %s; presolve changed nothing, no solve "
               "without presolve (MILP_ANSWER_RETRY_SAME): the status is NUMERIC\n", missed.c_str());
    r.status = Status::NumericalError;
    r.stats.time = timer.elapsed();
    return r;
  }
  log.log(1, "The returned point does not hold (MILP_ANSWER_EXACT_QUAD): %s; solved again without presolve\n",
          missed.c_str());
  SolveResult s;
  try {
    s = solve_quadratic_substituted(model, again, start, timer, log, tracer);
  } catch (const std::runtime_error& e) {
    log.log(1, "MILP_ANSWER_EXACT_QUAD: no solve without presolve: %s\n", e.what());
    s.status = Status::NumericalError;
  }
  s.stats.presolve = r.stats.presolve;
  s.stats.nodes += r.stats.nodes;
  s.stats.lp_iterations += r.stats.lp_iterations;
  QuadAnswer d;
  const std::string still = s.has_solution ? judge(s, d) : std::string();
  const bool finished = s.status == Status::Infeasible || s.status == Status::Unbounded ||
                        s.status == Status::InfeasibleOrUnbounded;
  const bool taken = finished || (s.has_solution && still.empty() && s.status != Status::NumericalError);
  char value[48] = "";
  if (s.has_solution) std::snprintf(value, sizeof value, " %.12g", s.objective);
  log.log(1, "Solved again without presolve (MILP_ANSWER_EXACT_QUAD): %s%s, %s%s; %s\n", to_string(s.status), value,
          !s.has_solution ? "no point" : still.empty() ? "its point holds" : d.holds() ? "" : "its point misses ",
          still.c_str(),
          taken ? "taken" : "not taken, the status is NUMERIC");
  if (!taken) {
    if (s.has_solution && d.worst() < c.worst()) {
      s.status = Status::NumericalError;
    } else {
      r.stats.nodes = s.stats.nodes, r.stats.lp_iterations = s.stats.lp_iterations;
      s = std::move(r);
      s.status = Status::NumericalError;
    }
  }
  s.stats.time = timer.elapsed();
  return s;
}

// MILP_EXACT_COVER (T-0732, exact_cover.hpp): what the attempt leaves. answer: the solve is over. Otherwise the ordinary
// solve goes on as it would have; rest: after a cap, with what is left of the work limit, and the best cover is kept aside
// for its end (exact_cover_keep).
struct ExactCoverAttempt {
  struct Rest {
    SolverParams params;
    ExactCoverPoint known;
  };
  std::optional<SolveResult> answer;
  std::optional<Rest> rest;
};

ExactCoverAttempt exact_cover_attempt(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                      const Timer& timer, const Logger& log, IncumbentReporter* reporter,
                                      IncumbentTracer* tracer, ExactCoverRecord& record) {
  const int mode = exact_cover_mode(), broken = exact_cover_break();
  const long long work_start = work::now();
  record.attempts = record.early_rejects = 1;
  ExactCoverAttempt out;
  ExactCoverInstance in;
  const char* reason = "";
  long long looked = 0;
  // What the attempt has no answer for goes to the ordinary solve, by name.
  const char* other = std::getenv("MILP_CUTOFF")                                         ? "MILP_CUTOFF is set"
                      : params.presolve && (std::getenv("MILP_PRESOLVE_ONLY") || std::getenv("MILP_PRESOLVE_DUMP") ||
                                            std::getenv("MILP_PRESOLVE_CHECK")) ? "a tool of the presolve is asked for"
                      : params.duals >= 2                                                ? "duals are asked for"
                      : params.node_limit >= 0 ? "a node limit, which partial covers have no count in"
                                               : nullptr;
  if (other) {
    log.log(recogniser_level("MILP_EXACT_COVER", false), "Exact cover (MILP_EXACT_COVER=%d): not tried: %s\n", mode, other);
    return out;
  }
  const Timer reading;
  const bool eligible = exact_cover_read(model, true, &in, &reason, &looked, broken);
  work::add(looked);
  record.scan_s = reading.elapsed();
  if (eligible) {
    record.early_rejects = 0, record.recognized = 1;
    record.peak_scratch_bytes = static_cast<long long>((in.cover.size() + in.cost.size()) * sizeof(uint64_t));
  }
  const double us = 1e6 * record.scan_s;
  ExactCoverCounts count{.looked = 1};
  ExactCoverOptions options;
  ExactCoverPoint best;  // of the best cover, the start included
  if (eligible && !start.empty()) {
    options.start = exact_cover_columns(in, start);
    for (const Index j : options.start) options.start_cost += in.cost[j];
    if (!options.start.empty()) {
      best = exact_cover_point(model, options.start, options.start_cost, in.exponent, broken);
      reason = best.reason ? best.reason : "";
    } else {
      reason = "a start that is not a cover";
    }
  }
  if (*reason) {
    record.fallbacks = record.recognized;
    exact_cover_count(count);
    log.log(recogniser_level("MILP_EXACT_COVER", eligible),
            "Exact cover (MILP_EXACT_COVER=%d): not tried: %s; %lld rows, columns and entries looked at in %.1f us\n",
            mode, reason, looked, us);
    return out;
  }
  log.log(1, "Exact cover (MILP_EXACT_COVER=%d): %d rows, %d columns, costs in units of 2^%d; %lld rows, columns and "
             "entries looked at in %.1f us\n", mode, in.rows, in.cols(), in.exponent, looked, us);
  if (!options.start.empty()) {
    log.summary("Start solution: feasible, objective %.10g\n", best.objective);
    if (tracer) tracer->record(best.objective, "start", timer.elapsed());
    if (reporter) reporter->report(best.x, -kInf);
  }
  const char* debug_point = std::getenv("MILP_DEBUG_SOL_ORIG");
  if (!debug_point && !params.presolve) debug_point = std::getenv("MILP_DEBUG_SOL");  // then a point of the model as read
  if (const char* f = debug_point) {
    std::vector<double> point;
    if (std::FILE* fp = std::fopen(f, "r")) {
      double v;
      while (std::fscanf(fp, "%lf", &v) == 1) point.push_back(v);
      std::fclose(fp);
    }
    options.witness = exact_cover_columns(in, point);
  }
  // The memory limit as the search reads it: deterministic mode by what the solve holds, not by what is resident.
  const long long limit = static_cast<long long>(params.mem_limit_mb) * (1LL << 20) / 20 * 19;
  options.limits.bytes = std::min(options.limits.bytes, limit - (params.deterministic ? 0 : resident_bytes()));
  if (const long long n = exact_cover_debug_states(); n > 0) options.limits.states = n;
  options.broken = broken;
  // The limits of the solve, in limit_reached's order.
  Status stopped = Status::Unknown;
  const double work_limit = params.deterministic && params.work_limit >= 0.0 ? params.work_limit : kInf;
  options.stop = [&] {
    stopped = interrupted()                              ? Status::Interrupted
              : timer.elapsed() >= params.time_limit     ? Status::TimeLimit
              : static_cast<double>(work::now() - work_start) >= work_limit ? Status::IterationLimit
                                                         : Status::Unknown;
    return stopped != Status::Unknown;
  };
  const char* refused = "";
  options.accept = [&](const std::vector<Index>& columns, uint64_t cost) {
    ExactCoverPoint p = exact_cover_point(model, columns, cost, in.exponent, broken);
    if (p.reason) {
      refused = p.reason;
      return false;
    }
    best = std::move(p);
    if (tracer) tracer->record(best.objective, "exact cover", timer.elapsed());
    if (reporter) reporter->report(best.x, -kInf);
    return true;
  };
  const Timer searching;
  const ExactCoverResult s = exact_cover_search(in, options);
  const double seconds = searching.elapsed();
  if (s.lost) log.log(0, "DEBUG-SOL: the debug point is cut off by the exact cover's %s\n", s.lost);
  count.tried = 1;
  const char* end = "";
  switch (s.end) {
    case ExactCoverEnd::Complete:
      (s.has_cover ? count.optimal : count.infeasible) = 1;
      end = s.has_cover ? "every cover enumerated, the best is optimal" : "every cover enumerated, there is none";
      break;
    case ExactCoverEnd::States: count.capped = 1, end = "the cap on partial covers, the ordinary solve goes on"; break;
    case ExactCoverEnd::Words: count.capped = 1, end = "the cap on word operations, the ordinary solve goes on"; break;
    case ExactCoverEnd::Memory: count.capped = 1, end = "not enough memory, the ordinary solve goes on"; break;
    case ExactCoverEnd::Stopped: count.stopped = 1, end = to_string(stopped); break;
    case ExactCoverEnd::Refused: count.refused = 1, end = "a cover that the model refuses, the ordinary solve goes on"; break;
  }
  exact_cover_count(count);
  record.accepted = s.end == ExactCoverEnd::Complete;
  record.constructed = record.accepted || s.has_cover;
  record.budget_exhausted = static_cast<int>(count.capped);
  record.fallbacks = static_cast<int>(count.capped + count.refused);
  record.peak_scratch_bytes += s.bytes;
  char value[40] = "none";
  if (s.has_cover) std::snprintf(value, sizeof value, "%.12g", best.objective);
  log.log(1, "Exact cover: %s%s%s; best cover %s, %lld partial covers, %lld word operations, %.1f MB, %.3g s\n", end,
          *refused ? ": " : "", refused, value, s.states, s.words, static_cast<double>(s.bytes) / 1048576.0, seconds);
  if (s.end != ExactCoverEnd::Complete && s.end != ExactCoverEnd::Stopped) {
    // Nothing is proven. The covers found are points of the model, each checked on its own.
    ExactCoverAttempt::Rest rest{params, std::move(best)};
    if (is_finite(work_limit)) {
      rest.params.work_limit = std::max(0.0, work_limit - static_cast<double>(work::now() - work_start));
    }
    out.rest = std::move(rest);
    return out;
  }
  SolveResult r;
  r.status = s.end == ExactCoverEnd::Stopped ? stopped : s.has_cover ? Status::Optimal : Status::Infeasible;
  if (s.has_cover) {
    r.has_solution = true;
    r.objective = best.objective;
    if (r.status == Status::Optimal) r.bound = r.stats.root_bound = std::min(best.lower, best.objective);
    r.x = std::move(best.x);
  }
  r.stats.time = timer.elapsed();
  out.answer = std::move(r);
  return out;
}

// top: the caller's solve, not one a solve makes itself (SolveDepth).
SolveResult solve_ordinary(const Model& model, const SolverParams& params, const std::vector<double>& start,
                           const Timer& timer, const Logger& log, IncumbentReporter* reporter, IncumbentTracer* tracer,
                           bool top) {
  if (top && sched_pred_mode() > 0 && (model.has_quadratic_rows() || model.has_quadratic() || model.has_logical())) {
    log.log(recogniser_level("MILP_SCHED_PRED", false), "Schedule rows (MILP_SCHED_PRED=%d): not tried: not a linear model\n",
            sched_pred_mode());
  }
  if (top && dicut_mode() > 0 && (model.has_quadratic_rows() || model.has_quadratic() || model.has_logical())) {
    log.log(recogniser_level("MILP_DICUT", false), "Dicut rows (MILP_DICUT=%d): not tried: not a linear model\n",
            dicut_mode());
  }
  if (model.has_quadratic_rows() || model.has_quadratic()) {
    // MILP_QP_WORK (off) or MILP_OA_WORK_LIMIT (on): SolverParams::work_limit for all of the quadratic routes' code on
    // this thread. Their searches take it from here (qp_search_stop), as do the solves that a route makes again. With
    // neither, outer approximation does not see the limit.
    const bool limited = qp_limit_on() && params.deterministic && params.work_limit >= 0.0;
    const work::StopScope scope(limited ? work::now() + static_cast<long long>(std::min(params.work_limit, 4e18)) : -1);
    // MILP_START_CHECK (start.hpp): the start measured on the whole model, here for every route below.
    QuadStart checked;
    const bool check = start_check_enabled();
    if (check) {
      checked = check_quad_start(model, start);
      if (!checked.message.empty()) log.summary("%s (MILP_START_CHECK)\n", checked.message.c_str());
    }
    const std::vector<double>& from = check ? checked.x : start;
    SolveResult r = top ? solve_quadratic_checked(model, params, from, timer, log, tracer)
                        : solve_quadratic_substituted(model, params, from, timer, log, tracer);
    start_beats_answer(model, params, from, true, r, log);  // MILP_START_BEATS: the user's start, for every route
    return r;
  }
  if (!model.has_logical()) {
    // MILP_SOFT_GRID (T-0734): in the caller's own solve only, not in one that a solve makes itself.
    const std::shared_ptr<SoftGridUse> grid = top ? soft_grid_start(model, params, log) : nullptr;
    SolveResult r = solve_plain(model, {}, params, start, timer, log, reporter, tracer, true, nullptr, true, true, true,
                                nullptr, grid, top, top);
    if (grid) soft_grid_report(*grid, log);
    return r;
  }
  return solve_logical(model, params, start, timer, log, reporter, tracer);
}

// MILP_DEBUG_ANSWER (T-0765): a line on stderr for an answer whose point the final check refuses: the status, what found
// the point, its objective, the incumbents before it and the best objective among those that the check passes.
void answer_debug(const Model& model, const SolveResult& r, const std::vector<std::vector<double>>& seen,
                  const IncumbentTracer& tracer) {
  if (!r.has_solution || model.has_quadratic_rows() || !answer_refused(model, r.x)) return;
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  int passing = 0;
  double best = kInf;
  for (const std::vector<double>& x : seen) {
    if (answer_refused(model, x)) continue;
    ++passing;
    best = std::min(best, sense * model.objective_value(x));
  }
  std::fprintf(stderr, "ANSWER-REFUSED %s source '%s' obj %.17g incumbents %zu passing %d best %.17g\n",
               to_string(r.status), tracer.last_source().c_str(), model.objective_value(r.x), seen.size(), passing,
               sense * best);
}

// MILP_ANSWER_RETRY=1 (T-0765; off by default, read per solve): `first` is the caller's solve's answer, after `seconds`
// and `work` units. Where the final check would make it NUMERIC (answer_refused: the point misses a row with a term of
// 2^34 or more), the point is repaired: its integers kept, its continuous columns chosen by the exact distances to the
// rows' sides (exact_repair).
//  - A status at a limit stays, with the repaired point if there is one. The bound stays too: it is at most the
//    refused point's objective already.
//  - OPTIMAL rests on the refused point: the tree closed on it, and better points with other integers may be left (24 of
//    the 2651 NUMERIC answers of T-0754's chain record hide a wrong one). So the model is solved once more, without
//    presolve, whose own arithmetic made most of those points, from the repaired point, by a search whose points hold the
//    rows exactly (SearchOptions::answer_exact). It is bounded as the re-solve beside a refused point
//    (resolve_beside_refused): kRefusedResolveFactor times the first solve's effort, at least a floor, within the
//    caller's limits. Its answer is taken if it is OPTIMAL with a point that holds (answer_holds); otherwise `first`
//    stays, and ends NUMERIC as without the switch.
//  - That second proof is made in the same double arithmetic, and it can lose what the first one saw: on 59 models of
//    the adversary (seed 7650011; 54 of them of its prod family) it was OPTIMAL at a wrong value, with a bound above what
//    the refused point's own integers allow. So it has to agree with exact_repair about those: its bound may not be
//    above theirs (ExactRepair::bound). Where nothing is proven about them (-inf) no second solve could be taken, and
//    none is made.
//  - Where they are proven infeasible there is no such bound. Then the model is solved again only if doubles resolve
//    1e-6 of its rows as the second solve has them, the fixed columns out (fixed_columns_out): each row's terms sum to
//    less than 2^34. Par #18907 of seed 7650013 was OPTIMAL -38 (optimum -43) while a fixed column's term of 4.2e11
//    stayed in a row of integer terms of 1.5e-5.
// Linear models without logical constraints only.
SolveResult retry_refused_answer(const Model& model, const SolverParams& params, SolveResult first, double seconds,
                                 long long work, IncumbentReporter* reporter, IncumbentTracer* tracer) {
  if (!first.has_solution || model.has_quadratic() || model.has_quadratic_rows() || model.has_logical()) return first;
  const bool optimal = first.status == Status::Optimal;
  const bool at_limit = first.status == Status::TimeLimit || first.status == Status::NodeLimit ||
                        first.status == Status::MemoryLimit || first.status == Status::IterationLimit;
  if (!(optimal || at_limit) || interrupted() || !answer_refused(model, first.x)) return first;
  MipProblem p;
  if (!MipProblem::from_model(model, &p)) return first;
  const Logger log(params.verbosity);
  const Timer timer;
  const long long work_start = work::now();
  AnswerRetryCounts n;
  n.refused = 1;
  ExactRepairLimits lim;
  // As the final polish: it may pass the time limit a little.
  if (!params.deterministic) {
    lim.time_limit = std::min(2.0, std::max(0.5, 0.01 * (is_finite(params.time_limit) ? params.time_limit : 200.0)));
  }
  const ExactRepair repair = exact_repair(p, first.x, p.col_lb, p.col_ub, lim);
  n.repaired = repair.holds;
  const double refused_obj = first.objective;
  char found[96];
  if (repair.holds) std::snprintf(found, sizeof found, "repaired to %.12g", p.display_sense * repair.objective);
  else std::snprintf(found, sizeof found, "not repaired");
  if (at_limit) {
    n.limit = repair.holds;
    count_answer_retry(n);
    log.log(1, "Refused answer (MILP_ANSWER_RETRY): the final check refuses the point with objective %.12g; %s; %s\n",
            refused_obj, found, repair.holds ? "taken, the status stays" : "kept");
    if (repair.holds) {
      first.x = repair.x;
      first.objective = model.objective_value(first.x);
      first.bound = p.display_sense * std::min(p.display_sense * first.bound, repair.objective);
      first.row_dual.clear(), first.reduced_cost.clear(), first.col_basis.clear(), first.row_basis.clear();
      first.has_duals = first.fixed_mip_duals = false;  // of the refused point
    }
    return first;
  }
  if (first.stats.presolve.unbounded_or_infeasible) {
    // With a feasible point that verdict says unbounded, and `first` is already a search's without presolve: a second one
    // that overlooks the ray again does not refute it (T-0754's ratio record, #6315: unbounded, both OPTIMAL -4096).
    count_answer_retry(n);
    log.log(1, "Refused answer (MILP_ANSWER_RETRY): the final check refuses the point with objective %.12g; %s; not solved "
               "again: presolve calls the model unbounded or infeasible\n", refused_obj, found);
    return first;
  }
  if (!repair.infeasible && !is_finite(repair.bound)) {
    n.unproven = 1;
    count_answer_retry(n);
    log.log(1, "Refused answer (MILP_ANSWER_RETRY): the final check refuses the point with objective %.12g; %s; not solved "
               "again: nothing is proven about its integers, which a second answer would have to agree with\n",
            refused_obj, found);
    return first;
  }
  const FixedColumnsOut rows = fixed_columns_out(model);
  if (repair.infeasible && !(rows.largest < kResolvedTerm)) {
    // No point has those integers, so there is nothing for a second bound to agree with.
    n.unproven = 1;
    count_answer_retry(n);
    log.log(1, "Refused answer (MILP_ANSWER_RETRY): the final check refuses the point with objective %.12g; %s; not solved "
               "again: no point has its integers, and with rows of up to %.3g a second proof cannot be checked\n",
            refused_obj, found, rows.largest);
    return first;
  }
  SolverParams again = params;
  again.presolve = false;
  const double time_left = params.time_limit - seconds - timer.elapsed();
  if (params.deterministic) {
    again.time_limit = time_left;
    again.work_limit = std::max(kRefusedResolveWork, kRefusedResolveFactor * static_cast<double>(work));
    if (params.work_limit >= 0.0) {
      again.work_limit = std::min(again.work_limit, params.work_limit - static_cast<double>(work) -
                                                        static_cast<double>(work::now() - work_start));
    }
  } else {
    again.time_limit = std::min(time_left, std::max(kRefusedResolveTime, kRefusedResolveFactor * seconds));
  }
  if (params.node_limit >= 0) again.node_limit = params.node_limit - first.stats.nodes;
  const bool left = again.time_limit > 0.0 && (again.work_limit > 0.0 || !params.deterministic) &&
                    (params.node_limit < 0 || again.node_limit > 0);
  log.log(1, "Refused answer (MILP_ANSWER_RETRY): the final check refuses the point with objective %.12g; %s; %s\n",
          refused_obj, found,
          left ? "solving again without presolve, points judged by the final check" : "nothing left of the limits");
  if (!left) {
    count_answer_retry(n);
    return first;
  }
  n.resolves = 1;
  SolveResult re;
  {
    const AnswerExactScope scope;
    // top = false: a solve that this one makes itself (no certificate of MILP_SOFT_GRID, no detector of a model class).
    re = solve_ordinary(rows.model, again, repair.holds ? repair.x : std::vector<double>{}, Timer(), log, reporter,
                        tracer, false);
  }
  if (re.has_duals) {  // the reduced costs of model's columns
    for (const FixedColumnsOut::Entry& e : rows.out) {
      re.reduced_cost[static_cast<size_t>(e.col)] -= e.value * re.row_dual[static_cast<size_t>(e.row)];
    }
  }
  const bool proven = re.status == Status::Optimal && re.has_solution && answer_holds(model, re.x);
  const bool agrees = repair.infeasible || p.display_sense * re.bound <=
                                               repair.bound + 1e-6 * std::max(1.0, std::abs(repair.bound));
  const bool taken = proven && agrees;
  n.taken = taken;
  n.refuted = proven && !agrees;
  count_answer_retry(n);
  char answer[64] = "", why[128] = "taken";
  if (re.has_solution) std::snprintf(answer, sizeof answer, " %.12g", re.objective);
  if (!proven) {
    std::snprintf(why, sizeof why, "not proven, the refused answer stays");
  } else if (!agrees) {
    std::snprintf(why, sizeof why, "not taken: the refused point's integers may allow %.12g; the refused answer stays",
                  p.display_sense * repair.bound);
  }
  log.log(1, "Refused answer (MILP_ANSWER_RETRY): solved again: %s%s; %s\n", to_string(re.status), answer, why);
  SolveResult& out = taken ? re : first;
  const SolveStats a = first.stats, b = re.stats;
  out.stats.time = seconds + timer.elapsed();
  out.stats.nodes = a.nodes + b.nodes;
  out.stats.lp_iterations = a.lp_iterations + b.lp_iterations;
  out.stats.presolve = a.presolve;
  return out;
}

SolveResult solve_model(const Model& model, const SolverParams& params, const std::vector<double>& start,
                        IncumbentReporter* reporter, IncumbentTracer* tracer, bool top, ExactCoverRecord& record,
                        AssignEnumRecord& assign, BlockColorRecord& coloring, PartitionRecord& partition,
                        CutPackRecord& pack, CumulativeRecord& cumulative, ArgminRecord& argmin,
                        ItemsetRecord& itemset, FleetRecord& fleet) {
  const Timer timer;
  const Logger log(params.verbosity);
  if (top && exact_cover_mode() > 0) {
    const long long work_start = work::now();
    ExactCoverAttempt cover = exact_cover_attempt(model, params, start, timer, log, reporter, tracer, record);
    record.action_s = timer.elapsed() - record.scan_s;
    record.work = work::now() - work_start;
    if (cover.answer) return with_offered(std::move(*cover.answer), model, params, timer, log, tracer);
    if (cover.rest) {
      SolveResult r = solve_ordinary(model, cover.rest->params, start, timer, log, reporter, tracer, top);
      const ExactCoverPoint& known = cover.rest->known;
      if (const char* what = exact_cover_keep(r, known)) {
        log.log(1, "Exact cover: the cover of %.12g %s\n", known.objective, what);
      }
      return r;
    }
  }
  // MILP_ASSIGN_ENUM (T-0740, assign_enum.hpp): in the caller's own solve only, on the model as read. No model is both an
  // exact cover, whose sides are all 1, and an assignment, whose linking equations have side 0.
  if (top && assign_enum_mode() > 0) {
    const auto found = [&](const std::vector<double>& x, double objective) {
      if (tracer) tracer->record(objective, "assignment enumeration", timer.elapsed());
      if (reporter) reporter->report(x, -kInf);
    };
    AssignEnumAttempt attempt = assign_enum_solve(model, params, start, timer, log, found, &assign);
    if (attempt.answer) return with_offered(std::move(*attempt.answer), model, params, timer, log, tracer);
    if (assign.fallbacks > 0) {
      SolverParams rest = params;
      rest.work_limit = attempt.work_limit;
      return solve_ordinary(model, rest, attempt.point, timer, log, reporter, tracer, top);
    }
  }
  // MILP_BLOCK_COLOR (T-0744, block_color.hpp): in the caller's own solve only, on the model as read. Its rows are no
  // equations with side 0, as an assignment's, and not all equations with side 1, as an exact cover's.
  if (top && block_color_mode() > 0) {
    const auto found = [&](const std::vector<double>& x, double objective) {
      if (tracer) tracer->record(objective, "block coloring", timer.elapsed());
      if (reporter) reporter->report(x, -kInf);
    };
    BlockColorAttempt attempt = block_color_solve(model, params, start, timer, log, found, &coloring);
    if (attempt.answer) return with_offered(std::move(*attempt.answer), model, params, timer, log, tracer);
    if (coloring.fallbacks > 0) {
      SolverParams rest = params;
      rest.work_limit = attempt.work_limit;
      return solve_ordinary(model, rest, start, timer, log, reporter, tracer, top);
    }
  }
  // MILP_PARTITION_MAX (T-0747, partition_max.hpp): the same for partitions. No model is one of the three above as well: its
  // rows have one side other than 0 or 1 at least, the bins' sizes, and its continuous columns a cost.
  if (top && partition_max_mode() > 0) {
    const auto found = [&](const std::vector<double>& x, double objective) {
      if (tracer) tracer->record(objective, "partition enumeration", timer.elapsed());
      if (reporter) reporter->report(x, -kInf);
    };
    PartitionAttempt attempt = partition_max_solve(model, params, start, timer, log, found, &partition);
    if (attempt.answer) return with_offered(std::move(*attempt.answer), model, params, timer, log, tracer);
    if (partition.fallbacks > 0) {
      SolverParams rest = params;
      rest.work_limit = attempt.work_limit;
      return solve_ordinary(model, rest, attempt.point, timer, log, reporter, tracer, top);
    }
  }
  // MILP_CUT_PACK (T-0741, cut_pack.hpp): the same, for disjoint cuts of a graph in interchangeable slots. Such a model
  // has inequalities and costs of -1: it is no exact cover, whose rows are equations with side 1, and no assignment,
  // whose costs are not negative; its columns are all binary, a partition's continuous columns have a cost.
  if (top && cut_pack_mode() > 0) {
    const auto found = [&](const std::vector<double>& x, double objective) {
      if (tracer) tracer->record(objective, "cut packing", timer.elapsed());
      if (reporter) reporter->report(x, -kInf);
    };
    CutPackAttempt attempt = cut_pack_solve(model, params, start, timer, log, found, &pack);
    if (attempt.answer) return with_offered(std::move(*attempt.answer), model, params, timer, log, tracer);
    if (pack.fallbacks > 0) {
      SolverParams rest = params;
      rest.work_limit = attempt.work_limit;
      return solve_ordinary(model, rest, attempt.point, timer, log, reporter, tracer, top);
    }
  }
  // MILP_CUMULATIVE (T-0746, cumulative.hpp): the same, for jobs on one resource and their makespan. Its one column with
  // a cost is continuous: the models of the four above whose columns are all binary are not one, and a partition's
  // continuous columns are several. A cap leaves the ordinary solve the makespan's lower bound that the deadlines
  // excluded proved, on a copy of the model.
  if (top && cumulative_mode() > 0) {
    const auto found = [&](const std::vector<double>& x, double objective) {
      if (tracer) tracer->record(objective, "cumulative schedule", timer.elapsed());
      if (reporter) reporter->report(x, -kInf);
    };
    CumulativeAttempt attempt = cumulative_solve(model, params, start, timer, log, found, &cumulative);
    if (attempt.answer) return with_offered(std::move(*attempt.answer), model, params, timer, log, tracer);
    if (cumulative.fallbacks > 0) {
      SolverParams rest = params;
      rest.work_limit = attempt.work_limit;
      if (attempt.lower) {
        Model raised = model;
        raised.col_lb[attempt.makespan] = *attempt.lower;
        return solve_ordinary(raised, rest, attempt.point, timer, log, reporter, tracer, top);
      }
      return solve_ordinary(model, rest, attempt.point, timer, log, reporter, tracer, top);
    }
  }
  // MILP_ARGMIN_WEIGHTS (T-0964, argmin_weights.hpp): the same, for groups of values over a few weights and their smallest
  // ones. Its costs are on binaries only and its weights continuous, so no model of the ones above is one. A cap leaves a
  // bound, which the answer of the ordinary solve gets where it is the better one.
  if (top && argmin_weights_mode() > 0) {
    const auto found = [&](const std::vector<double>& x, double objective) {
      if (tracer) tracer->record(objective, "weight search", timer.elapsed());
      if (reporter) reporter->report(x, -kInf);
    };
    ArgminAttempt attempt = argmin_weights_solve(model, params, start, timer, log, found, &argmin);
    if (attempt.answer) return with_offered(std::move(*attempt.answer), model, params, timer, log, tracer);
    if (argmin.fallbacks > 0) {
      SolverParams rest = params;
      rest.work_limit = attempt.work_limit;
      SolveResult r = solve_ordinary(model, rest, attempt.point.empty() ? start : attempt.point, timer, log, reporter,
                                     tracer, top);
      if (attempt.bound && argmin_weights_tighten(model, params, *attempt.bound, r)) {
        log.log(1, "Weight search: its bound %.12g is the better one: %s\n", *attempt.bound, to_string(r.status));
      }
      return r;
    }
  }
  // MILP_ITEMSET_ENUM (T-0963, itemset_enum.hpp): the same, for transactions decided by a few items. Its costs lie on 100
  // binaries or more that all but a tenth have a row pair over other binaries without a cost: an exact cover's rows are
  // equations, an assignment's linking equations have side 0, no row of a weight search's model says that one binary
  // excludes another, and in the others every binary with a cost is in rows with several of them. A finished search
  // leaves the ordinary solve its bound, on a copy of the model.
  if (top && itemset_enum_mode() > 0) {
    const auto found = [&](const std::vector<double>& x, double objective) {
      if (tracer) tracer->record(objective, "itemset enumeration", timer.elapsed());
      if (reporter) reporter->report(x, -kInf);
    };
    ItemsetAttempt attempt = itemset_enum_solve(model, params, start, timer, log, found, &itemset);
    if (attempt.answer) return with_offered(std::move(*attempt.answer), model, params, timer, log, tracer);
    if (itemset.fallbacks > 0) {
      SolverParams rest = params;
      rest.work_limit = attempt.work_limit;
      return solve_ordinary(attempt.raised ? *attempt.raised : model, rest, attempt.point, timer, log, reporter, tracer, top);
    }
  }
  // MILP_FLEET_AGG (T-1052, fleet_agg.hpp): equal vehicles added up into one flow. Last, as its copies of a flow with places
  // visited once are none of the classes above, and as it solves two models of its own: ordinary solves, which report nothing
  // to the caller. Its bound goes to the ordinary solve's answer as the weight search's does.
  if (top && fleet_agg_mode() > 0) {
    const auto found = [&](const std::vector<double>& x, double objective) {
      if (tracer) tracer->record(objective, "fleet aggregation", timer.elapsed());
      if (reporter) reporter->report(x, -kInf);
    };
    const auto inner = [](const Model& m, const SolverParams& p) {
      return solve_ordinary(m, p, {}, Timer(), Logger(p.verbosity, true), nullptr, nullptr, false);
    };
    FleetAttempt attempt = fleet_agg_solve(model, params, start, timer, log, inner, found, &fleet);
    if (attempt.answer) return with_offered(std::move(*attempt.answer), model, params, timer, log, tracer);
    if (fleet.fallbacks > 0) {
      SolverParams rest = params;
      rest.work_limit = attempt.work_limit;
      SolveResult r = solve_ordinary(model, rest, attempt.point, timer, log, reporter, tracer, top);
      if (attempt.bound && argmin_weights_tighten(model, params, *attempt.bound, r)) {
        log.log(1, "Fleet aggregation: its bound %.12g is the better one: %s\n", *attempt.bound, to_string(r.status));
      }
      r.stats.nodes += attempt.nodes;
      r.stats.lp_iterations += attempt.lp_iterations;
      return r;
    }
  }
  return solve_ordinary(model, params, start, timer, log, reporter, tracer, top);
}

}  // namespace

FixSolveCounts fix_solve_counts() {
  return {g_fix_solve_runs.load(),   g_fix_solve_work.load(),  g_fix_solve_solves.load(),
          g_fix_solve_points.load(), g_fix_solve_first.load(), g_fix_solve_budget.load()};
}

namespace {

// Nesting of solve() on this thread: 1 in the caller's solve, more in the solves it makes itself (the stages of
// several objectives, solve_spatial's bound and fix-and-solve solves). MILP_ANSWER_EXACT checks the caller's only.
thread_local int t_solve_depth = 0;
struct SolveDepth {
  SolveDepth() { ++t_solve_depth; }
  ~SolveDepth() { --t_solve_depth; }
  SolveDepth(const SolveDepth&) = delete;
  SolveDepth& operator=(const SolveDepth&) = delete;
  bool top() const { return t_solve_depth == 1; }
};

}  // namespace

// What MILP_PARITY_FIX did since c0 (parity_fix.hpp; T-0737): the counters of tools/regress_report.md, then its own.
// Printed whenever the switch is on, zeros included (recogniser_level; no attempt: a model without a presolve, or one
// changed before it). A nested solve prints its share first; the last line is the whole solve's.
static void parity_fix_report(const ParityFixCounts& c0, const SolverParams& params) {
  if (!PresolveOptions::from_env().parity_fix) return;
  const ParityFixCounts c = parity_fix_counts();
  const Logger log(params.verbosity);
  const int level = recogniser_level("MILP_PARITY_FIX", c.recognized > c0.recognized);
  const long long attempts = c.attempts - c0.attempts;
  log.log(level, "Detector MILP_PARITY_FIX=1 (whole solve): attempts %lld, early_rejects %lld, recognized %lld, constructed "
             "%lld, budget_exhausted %lld, accepted %lld, fallbacks %lld, scan_s %.7f, action_s %.7f, work %lld, "
             "peak_scratch_bytes %lld\n",
          attempts, c.early_rejects - c0.early_rejects, c.recognized - c0.recognized, c.constructed - c0.constructed,
          c.budget_exhausted - c0.budget_exhausted, c.accepted - c0.accepted, c.fallbacks - c0.fallbacks,
          c.scan_time - c0.scan_time, c.action_time - c0.action_time, c.work - c0.work, attempts > 0 ? c.scratch : 0);
  auto n = [&](ParityOutcome o) { return c.outcome[static_cast<int>(o)] - c0.outcome[static_cast<int>(o)]; };
  log.log(level, "Parity equations (MILP_PARITY_FIX): %lld over %lld binaries, %lld binaries fixed; components: %lld fixed, "
             "%lld underdetermined, %lld over the size limit, %lld over the work limit, %lld rank deficient, %lld "
             "inconsistent, %lld refused\n",
          c.rows - c0.rows, c.binaries - c0.binaries, c.fixed - c0.fixed, n(ParityOutcome::Fixed),
          n(ParityOutcome::Underdetermined), n(ParityOutcome::Capped), n(ParityOutcome::Budget),
          n(ParityOutcome::Deficient), n(ParityOutcome::Inconsistent), n(ParityOutcome::Refused));
}

// The same for MILP_MERGE_ITEMS (merge_items.hpp; T-0962). The passes of a solve: one on the model as read, one on the
// presolved model; more where a solve presolves its model again from the start.
static void merge_items_report(const MergeItemsCounts& c0, const SolverParams& params) {
  if (!PresolveOptions::from_env().merge_items) return;
  const MergeItemsCounts c = merge_items_counts();
  const Logger log(params.verbosity);
  const long long attempts = c.attempts - c0.attempts;
  const int level = recogniser_level("MILP_MERGE_ITEMS", c.recognized > c0.recognized);
  log.log(level, "Detector MILP_MERGE_ITEMS=1 (whole solve): attempts %lld, early_rejects %lld, recognized %lld, constructed "
             "%lld, budget_exhausted %lld, accepted %lld, fallbacks %lld, scan_s %.7f, action_s %.7f, work %lld, "
             "peak_scratch_bytes %lld\n",
          attempts, c.early_rejects - c0.early_rejects, c.recognized - c0.recognized, c.constructed - c0.constructed,
          c.budget_exhausted - c0.budget_exhausted, c.accepted - c0.accepted, c.fallbacks - c0.fallbacks,
          c.scan_time - c0.scan_time, c.action_time - c0.action_time, c.work - c0.work, attempts > 0 ? c.scratch : 0);
  MergeItemsCounts::At at[2];
  for (int k = 0; k < 2; ++k) {
    at[k].classes = c.at[k].classes - c0.at[k].classes, at[k].items = c.at[k].items - c0.at[k].items;
    at[k].before = c.at[k].before - c0.at[k].before, at[k].after = c.at[k].after - c0.at[k].after;
  }
  log.log(level, "Interchangeable items (MILP_MERGE_ITEMS): as read %lld classes, %lld items, integers %lld -> %lld; "
             "presolved %lld classes, %lld items, integers %lld -> %lld\n",
          at[0].classes, at[0].items, at[0].before, at[0].after, at[1].classes, at[1].items, at[1].before, at[1].after);
}

// The same for MILP_PRODUCT_PARTITION (product_partition.hpp; T-1050): one pass, on the model as read.
static void product_partition_report(const ProductPartitionCounts& c0, const SolverParams& params) {
  const int value = PresolveOptions::from_env().product_partition;
  if (value == 0) return;
  const ProductPartitionCounts c = product_partition_counts();
  const Logger log(params.verbosity);
  const long long attempts = c.attempts - c0.attempts;
  const int level = recogniser_level("MILP_PRODUCT_PARTITION", c.recognized > c0.recognized);
  log.log(level, "Detector MILP_PRODUCT_PARTITION=%d (whole solve): attempts %lld, early_rejects %lld, recognized %lld, "
             "constructed %lld, budget_exhausted %lld, accepted %lld, fallbacks %lld, scan_s %.7f, action_s %.7f, work %lld, "
             "peak_scratch_bytes %lld\n",
          value, attempts, c.early_rejects - c0.early_rejects, c.recognized - c0.recognized, c.constructed - c0.constructed,
          c.budget_exhausted - c0.budget_exhausted, c.accepted - c0.accepted, c.fallbacks - c0.fallbacks,
          c.scan_time - c0.scan_time, c.action_time - c0.action_time, c.work - c0.work, attempts > 0 ? c.scratch : 0);
  log.log(level, "Product groups (MILP_PRODUCT_PARTITION): %lld complete, %lld of them exact, %lld refused with members "
             "missing, %lld link rows refused by their scale; rows added: %lld equations, %lld inequalities, %lld pairs (%lld "
             "entries), %lld there already\n",
          c.groups - c0.groups, c.exact - c0.exact, c.partial - c0.partial, c.scaled - c0.scaled, c.equations - c0.equations,
          c.lower - c0.lower, c.pairs - c0.pairs, c.entries - c0.entries, c.present - c0.present);
}

SolveResult solve(const Model& model, const SolverParams& params_in, const std::vector<double>& start) {
  const SolveDepth depth;
  // Its default depends on the machine, so the log says what it was.
  if (depth.top()) Logger(params_in.verbosity).log(2, "Memory limit: %lld MB\n", params_in.mem_limit_mb);
  const ParityFixCounts parity0 = parity_fix_counts();
  const MergeItemsCounts items0 = merge_items_counts();
  const ProductPartitionCounts products0 = product_partition_counts();
  // Several objectives: a sequence of ordinary solves (each comes back here with one objective).
  if (!model.objectives.empty()) {
    SolveResult r = solve_multi_objective(model, params_in, start);
    if (depth.top()) answer_exact_report(model, params_in, r);  // MILP_ANSWER_EXACT (T-0665): the point of the last stage
    parity_fix_report(parity0, params_in);
    merge_items_report(items0, params_in);
    product_partition_report(products0, params_in);
    return r;
  }
  const TmirKeepfreeCounts keepfree0 = tmir_keepfree_counts();  // MILP_TMIR_KEEPFREE's reach in this solve (T-0551)
  const TmirYieldTally tmyield0 = tmir_yield_counts();          // MILP_TMIR_YIELD's (T-1043)
  const ImpliedIntCounts implint0 = implied_int_counts();       // what MILP_NO_IMPLINT would take away (T-0968)
  const TmirDropvalCounts dropval0 = tmir_dropval_counts();     // MILP_TMIR_DROPVAL=2's (T-0763)
  const CutFracCounts frac0 = cut_frac_counts();                // MILP_CUT_FRAC_SAFE's (T-0758)
  const MirBetaCounts beta0 = mir_beta_counts();                // MILP_MIR_BETA_EXACT's (T-0900)
  const ZhOverlapCounts zho0 = zh_overlap_counts();             // MILP_ZH_OVERLAP's (T-1073)
  const McfCounts mcf0 = mcf_counts();                          // the network separator's (T-0977)
  const MirRetryCounts mir_retry0 = mir_retry_counts();         // MILP_MIR_RETRY's (T-1068)
  const CancelAggCounts cagg0 = cancel_agg_counts();            // MILP_CANCEL_AGG's (T-0978)
  const OrderCycleCounts order0 = order_cycle_counts();         // MILP_ORDER_CYCLE's (T-0975)
  const RowHullCounts hull0 = row_hull_counts();                // MILP_ROW_HULL's (T-0976)
  const CoverSeqCounts cover_seq0 = cover_seq_counts();         // MILP_COVER_SEQ's (T-1070)
  const ImpCliqueCounts imp_clique0 = imp_clique_counts();      // MILP_IMP_CLIQUE's (T-1075)
  // The interrupt flags of this solve: the caller's (never written here) and a local one, set when
  // the incumbent callback asks to stop (so the caller's flag stays clear for its next solve).
  std::atomic<bool> local_flag{false};
  SolverParams params = params_in;
  params.interrupt = &local_flag;
  params.on_incumbent = nullptr;  // reported through the reporter only (not copied into sub-solves)
  // Their routes solve models with other columns (epigraphs, products, big-M binaries).
  if (model.has_quadratic() || model.has_quadratic_rows() || model.has_logical()) params.offered = nullptr;
  InterruptScope scope(&local_flag, params_in.interrupt);
  SolverParams cb_params = params;
  cb_params.on_incumbent = params_in.on_incumbent;
  std::optional<IncumbentReporter> reporter;
  // MILP_DEBUG_ANSWER=1 (development, T-0765): the caller's solve notes each incumbent as a callback gets it, and
  // answer_debug says after it how many of them the final check passes.
  std::vector<std::vector<double>> seen;
  const bool debug_answer = depth.top() && !model.has_quadratic() && std::getenv("MILP_DEBUG_ANSWER") != nullptr;
  if (debug_answer) {
    cb_params.on_incumbent = [&seen, user = params_in.on_incumbent](const std::vector<double>& x, double obj,
                                                                    double bound) {
      seen.push_back(x);
      return user ? user(x, obj, bound) : false;
    };
  }
  if (cb_params.on_incumbent && !model.has_quadratic()) reporter.emplace(model, cb_params);
  std::optional<IncumbentTracer> tracer;
  if (params_in.trace_incumbents || debug_answer) tracer.emplace(model.sense);
  const long long agg_round0 = Presolver::agg_round_total();
  const long long agg_round_vs10 = Presolver::agg_round_vs1_total();
  const long long agg_round_runs0 = Presolver::agg_round_exact_runs();
  const long long work_start = work::now();
  const long long sparsify_parallel0 = Presolver::sparsify_parallel_total();
  const long long agg_pivot_bound0 = Presolver::agg_pivot_bound_total();
  const long long probe_carry_round0 = Presolver::probe_carry_round_total();
  const long long parcol_round0 = Presolver::parcol_round_total();
  const long long side_nearest0 = Presolver::side_nearest_total();
  const long long dual_bound_err0 = Presolver::dual_bound_err_total();
  const long long parallel_equation0 = Presolver::parallel_equation_total();
  const long long parallel_carry_out0 = Presolver::parallel_carry_out_total();
  const long long singleton_out0 = Presolver::singleton_out_total();
  const long long singleton_int0 = Presolver::singleton_int_total();
  const long long dominated_carry0 = Presolver::dominated_carry_total();
  const long long dominated_carry_round0 = Presolver::dominated_carry_round_total();
  const long long forcing_exact0 = Presolver::forcing_exact_total();
  const long long row_infeas_abs0 = Presolver::row_infeas_abs_total();
  const long long fixed_value_err0 = Presolver::fixed_value_err_total();
  const long long coef_err_range0 = Presolver::coef_err_range_total();
  const long long implied_margin0 = Presolver::implied_margin_total();
  const long long subst_exact0 = Presolver::subst_exact_total();
  const long long subst_roundoff0 = Presolver::subst_roundoff_total();
  const long long cost_cancel_round0 = Presolver::cost_cancel_round_total();
  const long long free_pivots0 = Presolver::free_pivots_total();
  const long long free_pairs0 = Presolver::free_pairs_total();
  const long long coef_tight_round0 = Presolver::coef_tight_round_total();
  const long long exact_side_record0 = Presolver::exact_side_record_total();
  const long long copy_diff0 = Presolver::copy_diff_total();
  const long long copy_diff_last0 = Presolver::copy_diff_last_total();
  const long long clique_lost0 = Presolver::clique_lost_total();
  const ViCounts vi0 = Presolver::vi_total();
  const DualSimplex::CheckCounts checks0 = DualSimplex::check_counts();
  const RecessionCounts cones0 = recession_counts();
  const UnboundedOriginalCounts unbd_orig0 = unbounded_original_counts();
  const BandRayCounts band_ray0 = band_ray_counts();
  const UnboundedConfirmCounts unbd_confirm0 = unbounded_confirm_counts();
  const NodeBandRayCounts node_band0 = node_band_ray_counts();
  const ImpliedBoundsCounts implied0 = implied_bounds_counts();
  const CutLoopFreshCounts fresh0 = cutloop_fresh_counts();
  const RltStageCounts rlt0 = rlt_stage_counts();
  const CutOffKeepCounts cut_off0 = cut_off_keep_counts();
  const ContradictCounts contra0 = contradict_counts();
  const HoldsExactCounts holds0 = holds_exact_counts();
  const RepairRowsCounts repair0 = repair_rows_counts();
  const LocalMipExactCounts lmip_exact0 = lmip_exact_counts();
  const RefusedResolveCounts beside0 = refused_resolve_counts();
  const FixedSideCounts fixed0 = fixed_side_counts();
  const ColumnUnitCounts units0 = column_unit_counts(), quad_units0 = column_unit_counts(true);
  const QpPresolveRowCounts qp_rows0 = qp_presolve_row_counts();
  const SpatialPointCounts spatial_point0 = spatial_point_counts();
  const FixedLpSafeCounts fixed_safe0 = fixed_lp_safe_counts();
  const RoundMissCounts round_miss0 = round_miss_counts();
  const ContObjCounts contobj0 = contobj_counts();
  const SbAbsCounts sb_abs0 = sb_abs_counts();
  const SbProofCounts sb_proof0 = sb_proof_counts();
  const RootLnsCounts root_lns0 = root_lns_counts();
  const RinsFixsetCounts rins_fixset0 = rins_fixset_counts();
  const IncDivePaceCounts dive_pace0 = inc_dive_pace_counts();
  const LpBackupCounts lp_backup0 = lp_backup_counts();
  const OaStallCounts oa_stall0 = oa_stall_counts();
  const PivotOutCounts pivot_out0 = pivot_out_counts();
  const OaHonestCounts oa_honest0 = oa_honest_counts();
  const OaLeafProofCounts oa_leaf0 = oa_leaf_proof_counts();
  const AnswerRetryCounts retry0 = answer_retry_counts();
  const PolishPoolCounts polish_pool0 = polish_pool_counts();
  const PackRepairCounts pack0 = pack_repair_counts();
  const PairedPatternsCounts paired0 = paired_patterns_counts();
  const PeakLoadCounts peak0 = peak_load_counts();
  const BalanceSplitCounts balance0 = balance_split_counts();
  const StageBeamCounts beam0 = stage_beam_counts();
  const GroupLnsCounts group0 = group_lns_counts();
  const SubMipRepairCounts sub_repair0 = sub_mip_repair_counts();
  const DicutCounts dicut0 = dicut_counts();
  ExactCoverRecord cover;
  AssignEnumRecord assign;
  BlockColorRecord coloring;
  PartitionRecord partition;
  CutPackRecord cut_pack;
  CumulativeRecord cumulative;
  ArgminRecord argmin;
  ItemsetRecord itemset;
  FleetRecord fleet;
  const Timer solve_timer;
  SolveResult r = solve_model(model, params, start, reporter ? &*reporter : nullptr, tracer ? &*tracer : nullptr,
                              depth.top(), cover, assign, coloring, partition, cut_pack, cumulative, argmin, itemset, fleet);
  if (debug_answer) answer_debug(model, r, seen, *tracer);
  const bool retry = depth.top() && answer_retry();
  if (retry) {
    r = retry_refused_answer(model, params, std::move(r), solve_timer.elapsed(), work::now() - work_start,
                             reporter ? &*reporter : nullptr, tracer ? &*tracer : nullptr);
  }
  r.stats.work = work::now() - work_start;
  // MILP_ANSWER_RETRY (T-0765): as the next line. Nothing refused: the solve is that without the switch.
  if (retry) {
    const AnswerRetryCounts c = answer_retry_counts(), &o = retry0;
    Logger(params.verbosity).log(1, "Answers refused by the final check (MILP_ANSWER_RETRY): %lld, %lld repaired, %lld "
                                    "taken at a limit, %lld solved again, %lld taken from it; in those searches %lld "
                                    "points refused, %lld repaired, %lld nodes closed with every integer fixed; not "
                                    "solved again %lld with nothing proven about the integers, not taken %lld beyond "
                                    "what they may allow\n",
                                 c.refused - o.refused, c.repaired - o.repaired, c.limit - o.limit,
                                 c.resolves - o.resolves, c.taken - o.taken, c.points - o.points,
                                 c.points_repaired - o.points_repaired, c.leaves - o.leaves, c.unproven - o.unproven,
                                 c.refuted - o.refuted);
  }
  // MILP_FLEET_AGG (T-1052): the attempt of the caller's solve, the only one that makes any (the solves inside it never
  // do). Printed whenever the switch is on, zeros included (recogniser_level); tools/regress_report.md has the fields.
  if (depth.top() && fleet_agg_mode() > 0) {
    Logger(params.verbosity).log(recogniser_level("MILP_FLEET_AGG", fleet.recognized > 0),
                                 "Detector MILP_FLEET_AGG=%d (whole solve): attempts %d, early_rejects %d, recognized"
                                 " %d, constructed %d, budget_exhausted %d, accepted %d, fallbacks %d, scan_s %.7f,"
                                 " action_s %.7f, work %lld, peak_scratch_bytes %lld\n", fleet_agg_mode(),
                                 fleet.attempts, fleet.early_rejects, fleet.recognized, fleet.constructed,
                                 fleet.budget_exhausted, fleet.accepted, fleet.fallbacks, fleet.scan_s,
                                 fleet.action_s, fleet.work, fleet.peak_scratch_bytes);
  }
  // MILP_ITEMSET_ENUM (T-0963): the attempt of the caller's solve, the only one that makes any (the solves inside it never
  // do). Printed whenever the switch is on, zeros included (recogniser_level); tools/regress_report.md has the fields.
  if (depth.top() && itemset_enum_mode() > 0) {
    Logger(params.verbosity).log(recogniser_level("MILP_ITEMSET_ENUM", itemset.recognized > 0),
                                    "Detector MILP_ITEMSET_ENUM=%d (whole solve): attempts %d, early_rejects %d, recognized"
                                    " %d, constructed %d, budget_exhausted %d, accepted %d, fallbacks %d, scan_s %.7f,"
                                    " action_s %.7f, work %lld, peak_scratch_bytes %lld\n", itemset_enum_mode(),
                                 itemset.attempts, itemset.early_rejects, itemset.recognized, itemset.constructed,
                                 itemset.budget_exhausted, itemset.accepted, itemset.fallbacks, itemset.scan_s,
                                 itemset.action_s, itemset.work, itemset.peak_scratch_bytes);
  }
  // MILP_ARGMIN_WEIGHTS (T-0964): the attempt of the caller's solve, the only one that makes any (the solves inside it never
  // do). Printed whenever the switch is on, zeros included (recogniser_level); tools/regress_report.md has the fields.
  if (depth.top() && argmin_weights_mode() > 0) {
    Logger(params.verbosity).log(recogniser_level("MILP_ARGMIN_WEIGHTS", argmin.recognized > 0),
                                    "Detector MILP_ARGMIN_WEIGHTS=%d (whole solve): attempts %d, early_rejects %d, recognized"
                                    " %d, constructed %d, budget_exhausted %d, accepted %d, fallbacks %d, scan_s %.7f,"
                                    " action_s %.7f, work %lld, peak_scratch_bytes %lld\n", argmin_weights_mode(),
                                 argmin.attempts, argmin.early_rejects, argmin.recognized, argmin.constructed,
                                 argmin.budget_exhausted, argmin.accepted, argmin.fallbacks, argmin.scan_s,
                                 argmin.action_s, argmin.work, argmin.peak_scratch_bytes);
  }
  // MILP_CUMULATIVE (T-0746): the attempt of the caller's solve, the only one that makes any (the solves inside it never
  // do). Printed whenever the switch is on, zeros included (recogniser_level); tools/regress_report.md has the fields.
  if (depth.top() && cumulative_mode() > 0) {
    Logger(params.verbosity).log(recogniser_level("MILP_CUMULATIVE", cumulative.recognized > 0),
                                 "Detector MILP_CUMULATIVE=%d (whole solve): attempts %d, early_rejects %d, recognized"
                                 " %d, constructed %d, budget_exhausted %d, accepted %d, fallbacks %d, scan_s %.7f,"
                                 " action_s %.7f, work %lld, peak_scratch_bytes %lld\n", cumulative_mode(),
                                 cumulative.attempts, cumulative.early_rejects, cumulative.recognized,
                                 cumulative.constructed, cumulative.budget_exhausted, cumulative.accepted,
                                 cumulative.fallbacks, cumulative.scan_s, cumulative.action_s, cumulative.work,
                                 cumulative.peak_scratch_bytes);
  }
  // MILP_CUT_PACK (T-0741): the attempt of the caller's solve, the only one that makes any (the solves inside it never
  // do). Printed whenever the switch is on, zeros included (recogniser_level); tools/regress_report.md has the fields.
  if (depth.top() && cut_pack_mode() > 0) {
    Logger(params.verbosity).log(recogniser_level("MILP_CUT_PACK", cut_pack.recognized > 0),
                                 "Detector MILP_CUT_PACK=%d (whole solve): attempts %d, early_rejects %d, recognized"
                                 " %d, constructed %d, budget_exhausted %d, accepted %d, fallbacks %d, scan_s %.7f,"
                                 " action_s %.7f, work %lld, peak_scratch_bytes %lld\n", cut_pack_mode(),
                                 cut_pack.attempts, cut_pack.early_rejects, cut_pack.recognized, cut_pack.constructed,
                                 cut_pack.budget_exhausted, cut_pack.accepted, cut_pack.fallbacks, cut_pack.scan_s,
                                 cut_pack.action_s, cut_pack.work, cut_pack.peak_scratch_bytes);
  }
  // MILP_BLOCK_COLOR (T-0744): the attempt of the caller's solve, the only one that makes any (the solves inside it never
  // do). Printed whenever the switch is on, zeros included (recogniser_level); tools/regress_report.md has the fields.
  if (depth.top() && block_color_mode() > 0) {
    Logger(params.verbosity).log(recogniser_level("MILP_BLOCK_COLOR", coloring.recognized > 0),
                                 "Detector MILP_BLOCK_COLOR=%d (whole solve): attempts %d, early_rejects %d, recognized"
                                 " %d, constructed %d, budget_exhausted %d, accepted %d, fallbacks %d, scan_s %.7f,"
                                 " action_s %.7f, work %lld, peak_scratch_bytes %lld\n", block_color_mode(),
                                 coloring.attempts, coloring.early_rejects, coloring.recognized, coloring.constructed,
                                 coloring.budget_exhausted, coloring.accepted, coloring.fallbacks, coloring.scan_s,
                                 coloring.action_s, coloring.work, coloring.peak_scratch_bytes);
  }
  // MILP_ASSIGN_ENUM (T-0740): the attempt of the caller's solve, the only one that makes any (the solves inside it never
  // do). Printed whenever the switch is on, zeros included (recogniser_level); tools/regress_report.md has the fields.
  if (depth.top() && assign_enum_mode() > 0) {
    Logger(params.verbosity).log(recogniser_level("MILP_ASSIGN_ENUM", assign.recognized > 0),
                                 "Detector MILP_ASSIGN_ENUM=%d (whole solve): attempts %d, early_rejects %d, recognized"
                                 " %d, constructed %d, budget_exhausted %d, accepted %d, fallbacks %d, scan_s %.7f,"
                                 " action_s %.7f, work %lld, peak_scratch_bytes %lld\n", assign_enum_mode(),
                                 assign.attempts, assign.early_rejects, assign.recognized, assign.constructed,
                                 assign.budget_exhausted, assign.accepted, assign.fallbacks, assign.scan_s,
                                 assign.action_s, assign.work, assign.peak_scratch_bytes);
  }
  // MILP_PARTITION_MAX (T-0747): likewise.
  if (depth.top() && partition_max_mode() > 0) {
    Logger(params.verbosity).log(recogniser_level("MILP_PARTITION_MAX", partition.recognized > 0),
                                 "Detector MILP_PARTITION_MAX=%d (whole solve): attempts %d, early_rejects %d, recognized"
                                 " %d, constructed %d, budget_exhausted %d, accepted %d, fallbacks %d, scan_s %.7f,"
                                 " action_s %.7f, work %lld, peak_scratch_bytes %lld\n", partition_max_mode(),
                                 partition.attempts, partition.early_rejects, partition.recognized, partition.constructed,
                                 partition.budget_exhausted, partition.accepted, partition.fallbacks, partition.scan_s,
                                 partition.action_s, partition.work, partition.peak_scratch_bytes);
  }
  // MILP_EXACT_COVER (T-0732): the attempt of the caller's solve, the only one that makes any (the solves inside it never
  // do). Printed whenever the switch is on, zeros included (recogniser_level); tools/regress_report.md has the fields.
  if (depth.top() && exact_cover_mode() > 0) {
    Logger(params.verbosity).log(recogniser_level("MILP_EXACT_COVER", cover.recognized > 0),
                                 "Detector MILP_EXACT_COVER=%d (whole solve): attempts %d, early_rejects %d, recognized"
                                 " %d, constructed %d, budget_exhausted %d, accepted %d, fallbacks %d, scan_s %.7f,"
                                 " action_s %.7f, work %lld, peak_scratch_bytes %lld\n", exact_cover_mode(),
                                 cover.attempts, cover.early_rejects, cover.recognized, cover.constructed,
                                 cover.budget_exhausted, cover.accepted, cover.fallbacks, cover.scan_s, cover.action_s,
                                 cover.work, cover.peak_scratch_bytes);
  }
  // MILP_PACK_REPAIR (T-0731): what it did in this solve, at every level (process-wide: concurrent solves too). Printed
  // whenever the switch is on, zeros included (recogniser_level); in the caller's solve only, the one that can run it.
  if (pack_repair_mode() > 0 && depth.top()) {
    const PackRepairCounts c = pack_repair_counts(), &o = pack0;
    const int level = recogniser_level("MILP_PACK_REPAIR", c.recognised > o.recognised);
    Logger(params.verbosity).log(level, "Pack repair over the whole solve (MILP_PACK_REPAIR=%d): %lld models scanned, %lld "
                                    "recognised (work %lld, %.3g ms); %lld repacked, %lld at the search limit, %lld "
                                    "matchings failed, %lld points refused by the model (work %lld, %.3g ms); %lld points"
                                    " offered: %lld lost in presolve, %lld not taken, %lld taken\n",
                                 pack_repair_mode(), c.scans - o.scans, c.recognised - o.recognised,
                                 c.scan_work - o.scan_work, 1e-6 * static_cast<double>(c.scan_ns - o.scan_ns),
                                 c.improved - o.improved, c.exhausted - o.exhausted, c.map_failures - o.map_failures,
                                 c.invalid - o.invalid, c.work - o.work, 1e-6 * static_cast<double>(c.ns - o.ns),
                                 c.points - o.points, c.lost - o.lost, c.refused - o.refused, c.accepted - o.accepted);
    // The line of tools/regress_report.md. One scan a solve at most, so the sum of the tables is their peak.
    const long long scans = c.scans - o.scans, early = c.early - o.early, accepted = c.accepted - o.accepted;
    Logger(params.verbosity).log(level, "Detector MILP_PACK_REPAIR=%d (whole solve): attempts %lld, early_rejects %lld, "
                                    "recognized %lld, constructed %lld, budget_exhausted %lld, accepted %lld, fallbacks "
                                    "%lld, scan_s %.9f, action_s %.9f, work %lld, peak_scratch_bytes %lld\n",
                                 pack_repair_mode(), scans, early, c.recognised - o.recognised, c.points - o.points,
                                 c.limited - o.limited, accepted, scans - early - accepted,
                                 1e-9 * static_cast<double>(c.scan_ns - o.scan_ns),
                                 1e-9 * static_cast<double>(c.ns - o.ns),
                                 c.scan_work - o.scan_work + c.work - o.work, c.scratch_bytes - o.scratch_bytes);
  }
  // MILP_PAIRED_PATTERNS (T-0739): likewise (process-wide counts; one scan a solve at most, so the sum of the tables is
  // their peak). Printed whenever the switch is on, zeros included (recogniser_level); in the caller's solve only.
  if (paired_patterns_mode() > 0 && depth.top()) {
    const PairedPatternsCounts c = paired_patterns_counts(), &o = paired0;
    const int level = recogniser_level("MILP_PAIRED_PATTERNS", c.recognised > o.recognised);
    Logger(params.verbosity).log(level, "Paired patterns over the whole solve (MILP_PAIRED_PATTERNS=%d): %lld models scanned,"
                                    " %lld recognised (work %lld, %.3g ms), %lld refused by a deficit; %lld pattern "
                                    "searches, %lld masters, %lld without a point, %lld at a limit, %lld points refused"
                                    " by the model (work %lld, %.3g ms); %lld points offered: %lld lost in presolve, "
                                    "%lld not taken, %lld taken\n",
                                 paired_patterns_mode(), c.scans - o.scans, c.recognised - o.recognised,
                                 c.scan_work - o.scan_work, 1e-6 * static_cast<double>(c.scan_ns - o.scan_ns),
                                 c.deficits - o.deficits, c.searched - o.searched, c.masters - o.masters,
                                 c.failures - o.failures, c.capped - o.capped, c.invalid - o.invalid, c.work - o.work,
                                 1e-6 * static_cast<double>(c.ns - o.ns), c.points - o.points, c.lost - o.lost,
                                 c.refused - o.refused, c.accepted - o.accepted);
    const long long scans = c.scans - o.scans, early = c.early - o.early, accepted = c.accepted - o.accepted;
    Logger(params.verbosity).log(level, "Detector MILP_PAIRED_PATTERNS=%d (whole solve): attempts %lld, early_rejects %lld, "
                                    "recognized %lld, constructed %lld, budget_exhausted %lld, accepted %lld, fallbacks "
                                    "%lld, scan_s %.9f, action_s %.9f, work %lld, peak_scratch_bytes %lld\n",
                                 paired_patterns_mode(), scans, early, c.recognised - o.recognised,
                                 c.points - o.points, c.capped - o.capped, accepted, scans - early - accepted,
                                 1e-9 * static_cast<double>(c.scan_ns - o.scan_ns),
                                 1e-9 * static_cast<double>(c.ns - o.ns),
                                 c.scan_work - o.scan_work + c.work - o.work, c.scratch_bytes - o.scratch_bytes);
  }
  // MILP_PEAK_LOAD (T-0738): as for MILP_PACK_REPAIR, at recogniser_level.
  if (peak_load_mode() > 0 && depth.top()) {
    const PeakLoadCounts c = peak_load_counts(), &o = peak0;
    const int level = recogniser_level("MILP_PEAK_LOAD", c.recognised > o.recognised);
    Logger(params.verbosity).log(level, "Peak load over the whole solve (MILP_PEAK_LOAD=%d): %lld models scanned, %lld "
                                    "recognised (work %lld, %.3g ms); %lld bounds raised (%lld knapsack steps), %lld "
                                    "placements failed (%lld attempts, %lld rows looked at), %lld at a limit, %lld refused"
                                    " by the model (work %lld and %lld of the LP, %.3g ms); %lld points offered: %lld lost"
                                    " in presolve, %lld not taken, %lld taken\n",
                                 peak_load_mode(), c.scans - o.scans, c.recognised - o.recognised,
                                 c.scan_work - o.scan_work, 1e-6 * static_cast<double>(c.scan_ns - o.scan_ns),
                                 c.bounds - o.bounds, c.steps - o.steps, c.misses - o.misses, c.attempts - o.attempts,
                                 c.visits - o.visits, c.capped - o.capped, c.invalid - o.invalid, c.work - o.work,
                                 c.lp_work - o.lp_work, 1e-6 * static_cast<double>(c.ns - o.ns), c.points - o.points,
                                 c.lost - o.lost, c.refused - o.refused, c.accepted - o.accepted);
    // Every model it does not know it leaves before it allocates anything: an early reject. constructed: a bound above
    // the model's or a point; accepted: such a bound, or the point taken by the search.
    const long long scans = c.scans - o.scans, known = c.recognised - o.recognised, used = c.used - o.used;
    const long long accepted = std::min(used, std::max(c.bounds - o.bounds, c.accepted - o.accepted));
    Logger(params.verbosity).log(level, "Detector MILP_PEAK_LOAD=%d (whole solve): attempts %lld, early_rejects %lld, "
                                    "recognized %lld, constructed %lld, budget_exhausted %lld, accepted %lld, fallbacks "
                                    "%lld, scan_s %.9f, action_s %.9f, work %lld, peak_scratch_bytes %lld\n",
                                 peak_load_mode(), scans, scans - known, known, used, c.capped - o.capped, accepted,
                                 known - accepted, 1e-9 * static_cast<double>(c.scan_ns - o.scan_ns),
                                 1e-9 * static_cast<double>(c.ns - o.ns),
                                 c.scan_work - o.scan_work + c.work - o.work + c.lp_work - o.lp_work,
                                 c.scratch_bytes - o.scratch_bytes);
  }
  // MILP_BALANCE_SPLIT (T-0745): as for MILP_PEAK_LOAD, at recogniser_level.
  if (balance_split_mode() > 0 && depth.top()) {
    const BalanceSplitCounts c = balance_split_counts(), &o = balance0;
    const int level = recogniser_level("MILP_BALANCE_SPLIT", c.recognised > o.recognised);
    Logger(params.verbosity).log(level, "Balance split over the whole solve (MILP_BALANCE_SPLIT=%d): %lld models scanned, %lld "
                                    "refused at once, %lld recognised (work %lld, %.3g ms); %lld indicators fixed to 1 "
                                    "(%lld proven ones already 1) in %lld models; %lld constructions: %lld without a point"
                                    ", %lld at a limit, %lld refused by the model (work %lld, %.3g ms); %lld points "
                                    "offered: %lld lost in presolve, %lld not taken, %lld taken\n",
                                 balance_split_mode(), c.scans - o.scans, c.early - o.early, c.recognised - o.recognised,
                                 c.scan_work - o.scan_work, 1e-6 * static_cast<double>(c.scan_ns - o.scan_ns),
                                 c.fixed - o.fixed, c.already - o.already, c.proofs - o.proofs, c.tried - o.tried,
                                 c.misses - o.misses, c.capped - o.capped, c.invalid - o.invalid, c.work - o.work,
                                 1e-6 * static_cast<double>(c.ns - o.ns), c.points - o.points, c.lost - o.lost,
                                 c.refused - o.refused, c.accepted - o.accepted);
    // constructed: a fixing or a point; accepted: a fixing, or the point taken by the search.
    const long long known = c.recognised - o.recognised, used = c.used - o.used;
    const long long accepted = std::min(used, std::max(c.proofs - o.proofs, c.accepted - o.accepted));
    Logger(params.verbosity).log(level, "Detector MILP_BALANCE_SPLIT=%d (whole solve): attempts %lld, early_rejects %lld, "
                                    "recognized %lld, constructed %lld, budget_exhausted %lld, accepted %lld, fallbacks "
                                    "%lld, scan_s %.9f, action_s %.9f, work %lld, peak_scratch_bytes %lld\n",
                                 balance_split_mode(), c.scans - o.scans, c.early - o.early, known, used,
                                 c.capped - o.capped, accepted, known - accepted,
                                 1e-9 * static_cast<double>(c.scan_ns - o.scan_ns),
                                 1e-9 * static_cast<double>(c.ns - o.ns), c.scan_work - o.scan_work + c.work - o.work,
                                 c.scratch_bytes - o.scratch_bytes);
  }
  // MILP_SUBMIP_REPAIR (T-1292): over every sub-MIP of the solve; without a point that was off as recogniser_level says.
  if (sub_mip_repair_enabled() && depth.top()) {
    const SubMipRepairCounts c = sub_mip_repair_counts(), &o = sub_repair0;
    Logger(params.verbosity).log(recogniser_level("MILP_SUBMIP_REPAIR", c.off > o.off),
                                 "Sub-MIP points more than 1e-6 off after their postsolve (MILP_SUBMIP_REPAIR): %lld, "
                                    "%lld repaired in the reduced problem, %lld in the unreduced one, %lld dropped (%lld "
                                    "after a limit, not tried); work %lld\n",
                                 c.off - o.off, c.reduced - o.reduced, c.unreduced - o.unreduced,
                                 (c.off - o.off) - (c.reduced - o.reduced) - (c.unreduced - o.unreduced),
                                 c.late - o.late, c.work - o.work);
  }
  // MILP_GROUP_LNS (T-0748): as for MILP_STAGE_BEAM.
  if (group_lns_mode() > 0 && depth.top()) {
    const GroupLnsCounts c = group_lns_counts(), &o = group0;
    const Logger out(params.verbosity);
    out.log(1, "Group LNS over the whole solve (MILP_GROUP_LNS=%d): %lld models scanned, %lld refused at once, %lld "
               "recognised (work %lld, %.3g ms); %lld restrictions: %lld lost in presolve, %lld without the budget, %lld "
               "solved: %lld at a limit, %lld empty, %lld with a point (%lld nodes, LP work %lld, %.3g s); of the points "
               "%lld improved by RENS, %lld not taken, %lld taken\n",
            group_lns_mode(), c.scans - o.scans, c.early - o.early, c.recognised - o.recognised, c.scan_work - o.scan_work,
            1e-6 * static_cast<double>(c.scan_ns - o.scan_ns), c.plans - o.plans, c.lost - o.lost, c.shorts - o.shorts,
            c.attempts - o.attempts, c.capped - o.capped, c.empty - o.empty, c.found - o.found, c.nodes - o.nodes,
            c.lp_work - o.lp_work, 1e-9 * static_cast<double>(c.ns - o.ns), c.beaten - o.beaten, c.refused - o.refused,
            c.accepted - o.accepted);
    // The line of tools/regress_report.md. constructed: a sub-MIP's point; accepted: taken by the search.
    out.log(1, "Detector MILP_GROUP_LNS=%d (whole solve): attempts %lld, early_rejects %lld, recognized %lld, "
               "constructed %lld, budget_exhausted %lld, accepted %lld, fallbacks %lld, scan_s %.9f, action_s %.9f, "
               "work %lld, peak_scratch_bytes %lld\n",
            group_lns_mode(), c.scans - o.scans, c.early - o.early, c.recognised - o.recognised, c.found - o.found,
            c.capped - o.capped, c.accepted - o.accepted, c.recognised - o.recognised - (c.accepted - o.accepted),
            1e-9 * static_cast<double>(c.scan_ns - o.scan_ns), 1e-9 * static_cast<double>(c.ns - o.ns),
            c.scan_work - o.scan_work + c.lp_work - o.lp_work, c.scratch_bytes - o.scratch_bytes);
  }
  // MILP_STAGE_BEAM (T-0733): what it did in this solve, at every level (process-wide: concurrent solves too). Printed
  // whenever the switch is on, zeros included (recogniser_level); in the caller's solve only, the one that can run it.
  if (stage_beam_mode() > 0 && depth.top()) {
    const StageBeamCounts c = stage_beam_counts(), &o = beam0;
    const int level = recogniser_level("MILP_STAGE_BEAM", c.recognised > o.recognised);
    const Logger out(params.verbosity);
    out.log(level, "Stage beam over the whole solve (MILP_STAGE_BEAM=%d): %lld models scanned, %lld recognised (work %lld, "
               "%.3g ms); %lld states expanded, %lld found, %lld left out, %lld pairs, %lld searches at a limit, %lld "
               "sequences, %lld refused by the side rows (work %lld, %.3g ms); %lld points offered: %lld lost in "
               "presolve, %lld not taken, %lld taken\n",
            stage_beam_mode(), c.scans - o.scans, c.recognised - o.recognised, c.scan_work - o.scan_work,
            1e-6 * static_cast<double>(c.scan_ns - o.scan_ns), c.expanded - o.expanded, c.unique - o.unique,
            c.dropped - o.dropped, c.tests - o.tests, c.exhausted - o.exhausted, c.finals - o.finals, c.misses - o.misses,
            c.work - o.work, 1e-6 * static_cast<double>(c.ns - o.ns), c.points - o.points, c.lost - o.lost,
            c.refused - o.refused, c.accepted - o.accepted);
    // The line of tools/regress_report.md. One scan a solve at most, so the sum of the tables is their peak.
    const long long scans = c.scans - o.scans, early = c.early - o.early, accepted = c.accepted - o.accepted;
    out.log(level, "Detector MILP_STAGE_BEAM=%d (whole solve): attempts %lld, early_rejects %lld, recognized %lld, "
               "constructed %lld, budget_exhausted %lld, accepted %lld, fallbacks %lld, scan_s %.9f, action_s %.9f, "
               "work %lld, peak_scratch_bytes %lld\n",
            stage_beam_mode(), scans, early, c.recognised - o.recognised, c.points - o.points, c.exhausted - o.exhausted,
            accepted, scans - early - accepted, 1e-9 * static_cast<double>(c.scan_ns - o.scan_ns),
            1e-9 * static_cast<double>(c.ns - o.ns), c.scan_work - o.scan_work + c.work - o.work,
            c.scratch_bytes - o.scratch_bytes);
  }
  // MILP_DICUT (T-0974): what it did in this solve (process-wide: concurrent solves too). Printed whenever the switch is
  // on, zeros included (recogniser_level); in the caller's solve only, the one that can run it.
  if (dicut_mode() > 0 && depth.top()) {
    const DicutCounts c = dicut_counts(), &o = dicut0;
    const Logger out(params.verbosity);
    const int level = recogniser_level("MILP_DICUT", c.networks > o.networks);
    out.log(level, "Dicut rows over the whole solve (MILP_DICUT=%d): %lld models scanned, %lld with a network (%lld networks, "
               "%lld nodes, %lld arcs with a switch, %lld sinks); %lld rounds, %lld flows, %lld sets tested, %lld cuts "
               "found, %lld rows added; work: scan %lld, separation %lld, LP %lld\n",
            dicut_mode(), c.scans - o.scans, c.networks - o.networks, c.components - o.components, c.nodes - o.nodes,
            c.switched - o.switched, c.sinks - o.sinks, c.rounds - o.rounds, c.flows - o.flows, c.sets - o.sets,
            c.cuts - o.cuts, c.rows - o.rows, c.detect_work - o.detect_work, c.separate_work - o.separate_work,
            c.lp_work - o.lp_work);
    // The line of tools/regress_report.md.
    const long long scans = c.scans - o.scans, networks = c.networks - o.networks, used = c.with_rows - o.with_rows;
    out.log(level, "Detector MILP_DICUT=%d (whole solve): attempts %lld, early_rejects %lld, recognized %lld, constructed "
               "%lld, budget_exhausted %lld, accepted %lld, fallbacks %lld, scan_s %.9f, action_s %.9f, work %lld, "
               "peak_scratch_bytes %lld\n",
            dicut_mode(), scans, scans - networks, networks, c.with_cuts - o.with_cuts, c.exhausted - o.exhausted, used,
            networks - used, 1e-9 * static_cast<double>(c.detect_ns - o.detect_ns), 1e-9 * static_cast<double>(c.ns - o.ns),
            c.detect_work - o.detect_work + c.separate_work - o.separate_work + c.lp_work - o.lp_work,
            c.scratch_bytes - o.scratch_bytes);
  }
  // MILP_HOLDS_EXACT (T-0660): every check of the solve, its restarts', sub-MIPs' and re-solve's included
  // (process-wide: concurrent solves too). Printed whenever the switch is on, zeros included.
  if (holds_exact()) {
    const HoldsExactCounts h = holds_exact_counts();
    const long long a = h.polish - holds0.polish, b = h.postsolved - holds0.postsolved,
                    c = h.rounded - holds0.rounded, d = h.start - holds0.start;
    Logger(params.verbosity).log(1, "Points refused by the rows' exact miss (MILP_HOLDS_EXACT; every check of the solve):"
                                    " %lld that the plain sum takes (polish %lld, postsolved %lld, rounded %lld, start "
                                    "%lld)\n", a + b + c + d, a, b, c, d);
  }
  // MILP_REPAIR_ROWS (T-1370): the checks of the solve, its re-solve's included, as above. Printed whenever the switch is
  // on, zeros included.
  if (repair_rows() > 0) {
    const RepairRowsCounts c = repair_rows_counts();
    Logger(params.verbosity).log(1, "Points whose missed rows were added to the presolved problem's LP (MILP_REPAIR_ROWS=%d):"
                                    " %lld, %lld of them then held before presolve; %lld LPs, %lld left without one; "
                                    "Work %lld\n", repair_rows(), c.tried - repair0.tried, c.held - repair0.held,
                                 c.lps - repair0.lps, c.left - repair0.left, c.work - repair0.work);
  }
  // MILP_LMIP_EXACT (T-0760): every local MIP of the solve, as above. Printed whenever the switch is on, at verbosity 2
  // when 0 (the default since T-0771: no line in an ordinary log): the search is then the one without the switch.
  if (lmip_exact()) {
    const LocalMipExactCounts c = lmip_exact_counts();
    const long long refused = c.refused - lmip_exact0.refused;
    Logger(params.verbosity).log(refused > 0 ? 1 : 2,
                                 "Local MIP points refused by the rows' exact miss (MILP_LMIP_EXACT; every local MIP"
                                 " of the solve): %lld that the plain sum takes, in %lld runs\n",
                                 refused, c.runs - lmip_exact0.runs);
  }
  // MILP_FIXED_SIDE_EXACT (T-0683): printed in the same way, with every presolve of the solve, the sub-MIPs' and a
  // restart's included. All zero: the switch changed nothing in this solve. With the variable set, zeros included;
  // at the default (2 since T-0830, the variable not set) only a line with a count, as the other switches' lines.
  if (fixed_side_exact_enabled()) {
    const FixedSideCounts c = fixed_side_counts();
    const bool zeros = std::getenv("MILP_FIXED_SIDE_EXACT") != nullptr;
    const long long folded = c.folded - fixed0.folded, moved = c.moved - fixed0.moved,
                    rel = c.folded_rel - fixed0.folded_rel + c.moved_rel - fixed0.moved_rel,
                    carries = c.carries - fixed0.carries, early = c.early - fixed0.early;
    if (zeros || folded || moved || rel || carries || early) {
      Logger(params.verbosity).log(1, "Rows changed by their fixed columns' exact sum (MILP_FIXED_SIDE_EXACT; every "
                                      "presolve of the solve, sub-MIPs included): %lld folded, %lld moved, %lld by more "
                                      "than 1e-9 of the side, %lld carries, %lld fixed early\n", folded, moved, rel,
                                   carries, early);
    }
    // Value 2 (T-0724): how many of those rows value 1 leaves, or gives other sides. Zero: the solve is value 1's.
    if (fixed_side_exact_level() >= 2 && (zeros || c.scaled != fixed0.scaled)) {
      Logger(params.verbosity).log(1, "Rows changed for the least coefficient of their unfixed columns "
                                      "(MILP_FIXED_SIDE_EXACT=2; every presolve of the solve, sub-MIPs included): %lld\n",
                                   c.scaled - fixed0.scaled);
    }
  }
  // MILP_HOLDS_EXACT=2 (T-0673): the re-solves beside a refused point, at every level of the solve (as above).
  if (holds_exact_level() >= 2) {
    const RefusedResolveCounts n = refused_resolve_counts(), &m = beside0;
    Logger(params.verbosity).log(1, "Re-solves beside a refused point (MILP_HOLDS_EXACT=2; every level of the solve): %lld"
                                    " (optimum %lld, optimum whose point misses %lld, infeasible or unbounded %lld, at "
                                    "their bound %lld, at a limit %lld, numeric %lld); the refused point returned %lld\n",
                                 n.resolves - m.resolves, n.optimal - m.optimal, n.optimal_misses - m.optimal_misses,
                                 n.verdict - m.verdict, n.bound - m.bound, n.limit - m.limit, n.numeric - m.numeric,
                                 n.returned - m.returned);
  }
  // MILP_COL_UNIT (T-0762): the top problems of this solve, those of the solves made inside it included (process-wide, as
  // above). Printed whenever the switch is on, at verbosity 2 when 0: the solve then took the path it takes without it.
  if (column_units_enabled()) {
    const ColumnUnitCounts c = column_unit_counts();
    const long long cols = c.columns - units0.columns;
    Logger(params.verbosity).log(cols > 0 ? 1 : 2,
                                 "Continuous columns brought to ordinary units (MILP_COL_UNIT; every problem of the solve):"
                                 " %lld columns in %lld problems, %lld solved again without\n",
                                 cols, c.problems - units0.problems, c.again - units0.again);
  }
  // MILP_COL_UNIT_QUAD (T-0770): the same for quadratic models.
  if (quadratic_units_enabled()) {
    const ColumnUnitCounts c = column_unit_counts(true);
    const long long cols = c.columns - quad_units0.columns;
    Logger(params.verbosity).log(cols > 0 ? 1 : 2,
                                 "Continuous columns of quadratic models brought to ordinary units (MILP_COL_UNIT_QUAD; "
                                 "every problem of the solve): %lld columns in %lld problems, %lld solved again without\n",
                                 cols, c.problems - quad_units0.problems, c.again - quad_units0.again);
  }
  // MILP_SPATIAL_POINT (T-0881): every point the nonconvex route checked in the solve, as above. Printed whenever the
  // switch is on, at verbosity 2 when none was checked.
  if (spatial_point_enabled()) {
    const SpatialPointCounts c = spatial_point_counts(), &s = spatial_point0;
    Logger(params.verbosity).log(c.checked > s.checked ? 1 : 2,
                                 "Points of the nonconvex route checked by the judges' rule (MILP_SPATIAL_POINT; every "
                                 "check of the solve): %lld, %lld held as they were, %lld brought back (%lld of them no "
                                 "longer OPTIMAL), %lld refused; %lld refused by the check without the switch\n",
                                 c.checked - s.checked, c.held - s.held, c.brought - s.brought, c.numeric - s.numeric,
                                 c.refused - s.refused, c.relative - s.relative);
  }
  // MILP_QP_PRESOLVE_ROWS (T-0786): every quadratic presolve of the solve, as above.
  if (qp_presolve_rows_enabled()) {
    const QpPresolveRowCounts c = qp_presolve_row_counts();
    const long long problems = c.problems - qp_rows0.problems;
    Logger(params.verbosity).log(problems > 0 ? 1 : 2,
                                 "Quadratic presolve by the rows' own tolerance (MILP_QP_PRESOLVE_ROWS; every problem of the "
                                 "solve): %lld decisions changed in %lld problems, %lld left unreduced\n",
                                 c.decisions - qp_rows0.decisions, problems, c.given_up - qp_rows0.given_up);
  }
  // MILP_ROUND_MISS (T-0890): every search of the solve, as above. Printed whenever the switch is on, zeros included.
  if (round_miss_enabled()) {
    const RoundMissCounts rm = round_miss_counts();
    Logger(params.verbosity).log(1, "Nodes branched on an integer within its tolerance whose rounding breaks a row "
                                    "(MILP_ROUND_MISS; every search of the solve, sub-MIPs included): %lld; node LPs "
                                    "solved again for such an integer past its node bound: %lld\n",
                                 rm.branches - round_miss0.branches, rm.resolves - round_miss0.resolves);
  }
  // MILP_FIXED_LP_SAFE (T-0698, 2 by default since T-0723): every search of the solve, as above. Printed whenever the
  // switch is on, zeros included.
  if (fixed_lp_safe_enabled()) {
    const FixedLpSafeCounts c = fixed_lp_safe_counts();
    Logger(params.verbosity).log(1, "Nodes with every integer fixed judged by their LP's safe bound (MILP_FIXED_LP_SAFE;"
                                    " every search of the solve, sub-MIPs included): %lld, %lld closed by a later LP "
                                    "than the first, %lld given up\n",
                                 c.leaves - fixed_safe0.leaves, c.second - fixed_safe0.second,
                                 c.refused - fixed_safe0.refused);
    if (fixed_lp_point_enabled()) {
      Logger(params.verbosity).log(1, "Such nodes closed only by MILP_FIXED_LP_POINT (every search of the solve, sub-MIPs "
                                      "included): %lld by the refined duals, %lld by the point's error-free objective\n",
                                   c.refined - fixed_safe0.refined, c.point - fixed_safe0.point);
    }
    if (fixed_lp_safe_level() >= 2) {  // T-0848
      Logger(params.verbosity).log(1, "Repaired points of nodes with every integer fixed judged by their LP's safe bound "
                                      "(MILP_FIXED_LP_SAFE=2; every search of the solve, sub-MIPs included): %lld, "
                                      "%lld not closed on\n",
                                   c.repaired - fixed_safe0.repaired, c.repaired_open - fixed_safe0.repaired_open);
    }
  }
  // MILP_SAFE_CONTOBJ (T-0776; on by default since T-0896): every search of the solve, as above. Printed whenever the
  // switch is on, zeros included, at verbosity 2 when every count is 0: the solve is then the one without the switch.
  if (DualSimplex::safe_contobj_enabled()) {
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    const ContObjCounts c = contobj_counts();
    const long long tight = ck.contobj_tight - checks0.contobj_tight, fired = ck.contobj_fired - checks0.contobj_fired;
    const long long below = ck.contobj_below - checks0.contobj_below, round = ck.contobj_round - checks0.contobj_round;
    const long long points = c.points - contobj0.points, splits = c.splits - contobj0.splits;
    const long long leaves = c.leaves - contobj0.leaves;
    const long long coarse = ck.contobj_coarse - checks0.contobj_coarse;
    const long long coarse_ok = ck.contobj_coarse_ok - checks0.contobj_coarse_ok;
    const long long rays = ck.contobj_ray - checks0.contobj_ray;
    const bool acted = tight || fired || below || round || points || splits || leaves || coarse || rays;
    Logger(params.verbosity).log(acted ? 1 : 2, "Closing margin of a continuous objective (MILP_SAFE_CONTOBJ; every "
                                                "search of the solve, sub-MIPs included): narrower than the old trust "
                                                "%lld times; %lld range repairs fired by it; %lld safe bounds below "
                                                "their objective by it (%lld within the rounding); %lld integral points "
                                                "not closed, %lld domain splits; %lld leaves closed without a proof; "
                                                "%lld repairs ended Unbounded and tried again by the old pricing, %lld "
                                                "of them repaired; %lld rays proven before a repair fired by it\n",
                                 tight, fired, below, round, points, splits, leaves, coarse, coarse_ok, rays);
  }
  // Every presolve of this solve, the sub-MIPs' and a restart's included (process-wide: concurrent solves too; T-0549).
  if (const long long n = Presolver::agg_round_total() - agg_round0; n > 0) {
    Logger(params.verbosity).log(1, "Aggregation bounds loosened by their rounding (MILP_AGG_ROUND; every presolve of "
                                    "the solve, sub-MIPs included): %lld\n", n);
  }
  // MILP_AGG_ROUND=2 (T-0584): the line above counts the sides it formed otherwise than the plain translation (=0),
  // this one also those it formed otherwise than =1's widening (0: the same program as =1). Printed whenever a presolve
  // of the solve ran with it, zeros included, so that a log without it is a solve that did not reach its end.
  if (Presolver::agg_round_exact_runs() > agg_round_runs0) {
    Logger(params.verbosity).log(1, "Aggregation bounds by their true rounding (MILP_AGG_ROUND=2; every presolve of the "
                                    "solve, sub-MIPs included): %lld otherwise than =0, %lld otherwise than =1\n",
                                 Presolver::agg_round_total() - agg_round0,
                                 Presolver::agg_round_vs1_total() - agg_round_vs10);
  }
  // Every presolve of this solve, the sub-MIPs' and a restart's included (process-wide: concurrent solves too; T-0552).
  if (const long long n = Presolver::sparsify_parallel_total() - sparsify_parallel0; n > 0) {
    Logger(params.verbosity).log(1, "Sparsify combinations not made, the new row only round-off (MILP_SPARSIFY_PARALLEL;"
                                    " every presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The top presolve of this solve and a restart's: sub-MIP presolves switch agg_pivot off (sub_mip_presolve_options)
  // and never reach the bound (process-wide: concurrent solves too; T-0556).
  if (const long long n = Presolver::agg_pivot_bound_total() - agg_pivot_bound0; n > 0) {
    Logger(params.verbosity).log(1, "Aggregations decided by the error bound otherwise than by the limit (MILP_AGG_PIVOT"
                                    "=2; the top presolve and a restart's): %lld\n", n);
  }
  // The same for probe_carry_round (T-0570): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::probe_carry_round_total() - probe_carry_round0; n > 0) {
    Logger(params.verbosity).log(1, "Probing bounds from a row's rounding only (MILP_PROBE_CARRY_ROUND; every presolve of"
                                    " the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for parcol_round (T-0602): every merge it reached; none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::parcol_round_total() - parcol_round0; n > 0) {
    Logger(params.verbosity).log(1, "Parallel column merges with bounds widened by their rounding (MILP_PARCOL_ROUND;"
                                    " every presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for side_nearest (T-0603): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::side_nearest_total() - side_nearest0; n > 0) {
    Logger(params.verbosity).log(1, "Substituted sides stored nearest the exact side (MILP_SIDE_NEAREST; every presolve "
                                    "of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for dual_bound_err (T-0607): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::dual_bound_err_total() - dual_bound_err0; n > 0) {
    Logger(params.verbosity).log(1, "Dual bounds changed by the activity's rounding (MILP_DUALBD_ERR; every presolve of "
                                    "the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for parallel_equation (T-0708): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::parallel_equation_total() - parallel_equation0; n > 0) {
    Logger(params.verbosity).log(1, "Parallel rows merged otherwise for a dropped equation's rounding (MILP_PARALLEL_EQ; "
                                    "every presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for parallel_carry_out (T-0873): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::parallel_carry_out_total() - parallel_carry_out0; n > 0) {
    Logger(params.verbosity).log(1, "Parallel rows' given-back sides rounded outward (MILP_PARALLEL_CARRY_OUT; every "
                                    "presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for singleton_out (T-0705): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::singleton_out_total() - singleton_out0; n > 0) {
    Logger(params.verbosity).log(1, "Singleton rows' bounds rounded outward (MILP_SINGLETON_OUT; every presolve of the "
                                    "solve, sub-MIPs included): %lld\n", n);
  }
  // The same for singleton_int (T-0809): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::singleton_int_total() - singleton_int0; n > 0) {
    Logger(params.verbosity).log(1, "Singleton rows on integer columns kept, the domain misses them (MILP_SINGLETON_INT; "
                                    "every presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for dominated_carry (T-0703): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::dominated_carry_total() - dominated_carry0; n > 0) {
    Logger(params.verbosity).log(1, "Dominated columns decided otherwise by their rows' rounding (MILP_DOM_CARRY; every "
                                    "presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for dominated_carry_round (T-0858), against dominated_carry alone.
  if (const long long n = Presolver::dominated_carry_round_total() - dominated_carry_round0; n > 0) {
    Logger(params.verbosity).log(1, "Dominated columns decided without their fixed columns' tolerance "
                                    "(MILP_DOM_CARRY_ROUND; every presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for forcing_exact (T-0706): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::forcing_exact_total() - forcing_exact0; n > 0) {
    Logger(params.verbosity).log(1, "Forcing rows decided by the slack under their rounding (MILP_FORCING_EXACT; every "
                                    "presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for row_infeas_abs (T-0726): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::row_infeas_abs_total() - row_infeas_abs0; n > 0) {
    Logger(params.verbosity).log(1, "Rows infeasible by the absolute tolerance only (MILP_ROW_INFEAS_ABS; every presolve "
                                    "of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for subst_exact (T-0750): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::subst_exact_total() - subst_exact0; n > 0) {
    Logger(params.verbosity).log(1, "Cancelled coefficients and costs kept as data (MILP_SUBST_EXACT; every presolve of "
                                    "the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for subst_roundoff (T-0861; T-0867: the coefficients dropped or kept at their exact values, the sides of
  // the rows left with nothing else stored at theirs, and the points postsolved with them): none, and the switch
  // changed nothing in this solve.
  if (const long long n = Presolver::subst_roundoff_total() - subst_roundoff0; n > 0) {
    Logger(params.verbosity).log(1, "Cancelled coefficients taken at their exact values (MILP_SUBST_ROUNDOFF; such "
                                    "rows' sides and every presolve of the solve, sub-MIPs, included): %lld\n", n);
  }
  // The same for cost_cancel_round (T-0946): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::cost_cancel_round_total() - cost_cancel_round0; n > 0) {
    Logger(params.verbosity).log(1, "Costs cancelled or kept by their steps' rounding, not the 1e-14 band "
                                    "(MILP_COST_CANCEL_ROUND; every presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for free_cols (T-1369): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::free_pivots_total() - free_pivots0, k = Presolver::free_pairs_total() - free_pairs0;
      n + k > 0) {
    Logger(params.verbosity).log(1, "Free columns substituted beside a large integer coefficient and pairs of them merged "
                                    "(MILP_FREE_COLS; every presolve of the solve, sub-MIPs included): %lld, %lld\n", n, k);
  }
  // The same for coef_tight_round (T-1089): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::coef_tight_round_total() - coef_tight_round0; n > 0) {
    Logger(params.verbosity).log(1, "Coefficient tightenings kept from rounding below their gap (MILP_COEF_TIGHT_ROUND; "
                                    "every presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for exact_side_record (T-0926): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::exact_side_record_total() - exact_side_record0; n > 0) {
    Logger(params.verbosity).log(1, "Side records cut to the exact rows', sides moved back in and coefficients kept at "
                                    "their exact values (MILP_EXACT_SIDE_RECORD; every presolve of the solve, sub-MIPs "
                                    "included): %lld\n", n);
  }
  // The same for copy_diff (T-0851) and copy_diff_last (T-0860): none, and the switch changed nothing in this solve.
  // copy_diff_last acts only in the first presolve of the user's own model (SearchOptions::as_given), but its count, like
  // copy_diff's, would see any presolve of the solve.
  if (const long long n = Presolver::copy_diff_total() - copy_diff0; n > 0) {
    Logger(params.verbosity).log(1, "Near copies of an equation replaced by their exact difference (MILP_COPY_DIFF; every "
                                    "presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  if (const long long n = Presolver::copy_diff_last_total() - copy_diff_last0; n > 0) {
    Logger(params.verbosity).log(1, "Last-bit copies of an equation replaced by the one term they differ in "
                                    "(MILP_COPY_DIFF_LAST; every presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // What MILP_CLIQUE_MERGE_KEEP is for (T-1380), counted with it at 0: none with it on, the default.
  if (const long long n = Presolver::clique_lost_total() - clique_lost0; n > 0) {
    Logger(params.verbosity).log(2, "Pair rows the clique merging removed without a clique row that covers them (every "
                                    "presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for vi_agg and vi_prop (T-0967): no line, and the switch changed nothing in this solve.
  {
    const ViCounts vi = Presolver::vi_total();
    if (const long long n = vi.merged - vi0.merged, nb = vi.merged_binary - vi0.merged_binary; n + nb > 0) {
      Logger(params.verbosity).log(1, "Variable bounds merged over cliques (MILP_VI_AGG; every presolve of the solve, "
                                      "sub-MIPs included): %lld rows for %lld more, %lld of binaries for %lld more\n",
                                   n, vi.rows - vi0.rows, nb, vi.rows_binary - vi0.rows_binary);
    }
    if (const long long n = vi.early_merged - vi0.early_merged; n > 0) {
      Logger(params.verbosity).log(1, "Binary bounds merged over cliques before probing (MILP_VI_BINARY_EARLY; the first "
                                      "presolve alone): %lld rows for %lld more, %lld entries fewer, scan work %lld\n", n,
                                   vi.early_rows - vi0.early_rows, vi.early_entries - vi0.early_entries,
                                   vi.early_work - vi0.early_work);
    }
    if (const long long f = vi.fixed - vi0.fixed, b = vi.bounds - vi0.bounds, c = vi.conflicts - vi0.conflicts;
        f + b + c > 0) {
      Logger(params.verbosity).log(1, "Rows propagated with variable implications (MILP_VI_PROP; every presolve of the "
                                      "solve, sub-MIPs included): %lld binaries fixed, %lld integer bounds, %lld of these "
                                      "by the objective; %lld conflicts\n", f, b, vi.by_objective - vi0.by_objective, c);
    }
  }
  // The same for fixed_value_err (T-0756): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::fixed_value_err_total() - fixed_value_err0; n > 0) {
    Logger(params.verbosity).log(1, "Fixed columns' own rounding errors taken into their rows (MILP_FIXED_VALUE_ERR; every "
                                    "presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // The same for coef_err_range (T-0772): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::coef_err_range_total() - coef_err_range0; n > 0) {
    Logger(params.verbosity).log(1, "Rows' rounding errors less by their columns' present bounds (MILP_COEF_ERR_RANGE; "
                                    "every presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  parity_fix_report(parity0, params);
  merge_items_report(items0, params);
  product_partition_report(products0, params);
  // The same for implied_margin (T-0729): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::implied_margin_total() - implied_margin0; n > 0) {
    Logger(params.verbosity).log(1, "Implied bounds not taken at the integer next to them (MILP_IMPLIED_MARGIN; every "
                                    "presolve of the solve, sub-MIPs included): %lld\n", n);
  }
  // MILP_LP_RATIO_RANGE=2 (T-0568, the default since T-0586): every LP of this solve, the sub-MIPs' and those after the
  // search (postsolve's repair and polish) included (process-wide: concurrent solves too). At 0 and 1: never counted,
  // no line.
  if (const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
      ck.ratio_logical_checks > checks0.ratio_logical_checks) {
    Logger(params.verbosity)
        .log(1, "LP ratio steps of logicals (MILP_LP_RATIO_RANGE=2; every LP of the solve): %lld checks had %lld"
                " logicals to measure, skipped %lld and measured %lld, %lld with a step; %lld range repairs with a"
                " logical's step, %lld of those accepted; %lld repairs fired by the logicals' steps alone; %lld safe"
                " bounds below their objective by them alone\n",
             ck.ratio_logical_checks - checks0.ratio_logical_checks,
             ck.ratio_logical_cands - checks0.ratio_logical_cands,
             ck.ratio_logical_skipped - checks0.ratio_logical_skipped,
             ck.ratio_logical_cols - checks0.ratio_logical_cols, ck.ratio_logical_steps - checks0.ratio_logical_steps,
             ck.ratio_logical_repairs - checks0.ratio_logical_repairs,
             ck.ratio_logical_repaired - checks0.ratio_logical_repaired,
             ck.ratio_logical_fired - checks0.ratio_logical_fired,
             ck.ratio_logical_below - checks0.ratio_logical_below);
  }
  // MILP_LP_RATIO_DEGEN (T-0699, =2 by default since T-0723; off: never counted, no line), in every LP of this solve as
  // above. No column at the nominal step and no repair with a column that nothing blocks (no line), and the
  // solve is the one without the switch.
  if (const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
      ck.degen_cols > checks0.degen_cols || ck.degen_refused > checks0.degen_refused ||
      ck.degen_rays > checks0.degen_rays) {
    Logger(params.verbosity)
        .log(1, "LP nominal ratio steps (MILP_LP_RATIO_DEGEN; every LP of the solve): %lld columns given one; %lld range"
                " repairs started only by them, %lld of those accepted, %lld pivots in them; %lld repairs refused for a"
                " column that nothing blocks, %lld accepted with its ray proven\n",
             ck.degen_cols - checks0.degen_cols, ck.degen_fired - checks0.degen_fired,
             ck.degen_repaired - checks0.degen_repaired, ck.degen_iterations - checks0.degen_iterations,
             ck.degen_refused - checks0.degen_refused, ck.degen_rays - checks0.degen_rays);
  }
  // MILP_LP_REFUSED_BOUND (T-0806, =3 by default since T-0723; off: never counted, no line), in every LP of this solve as
  // above.
  if (const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
      ck.open_refused + ck.open_unrepaired > checks0.open_refused + checks0.open_unrepaired) {
    Logger(params.verbosity)
        .log(1, "LPs without a bound (MILP_LP_REFUSED_BOUND; every LP of the solve): %lld with their range repair refused,"
                " %lld others; %lld bounds asked of them; %lld with a column that only refined duals show (=3)\n",
             ck.open_refused - checks0.open_refused, ck.open_unrepaired - checks0.open_unrepaired,
             ck.open_bounds - checks0.open_bounds, ck.open_unseen - checks0.open_unseen);
  }
  // MILP_LP_STEP_FTRAN_SCALE (T-0752, on by default since T-0723; off: never counted, no line), in every LP of this
  // solve as above. No step found or changed (no line), and the solve is the one without the switch.
  if (const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
      ck.step_found > checks0.step_found || ck.step_changed > checks0.step_changed) {
    Logger(params.verbosity)
        .log(1, "LP ratio steps on a scaled column (MILP_LP_STEP_FTRAN_SCALE; every LP of the solve): %lld columns"
                " measured so, %lld steps found only so, %lld steps of another length\n",
             ck.step_cols - checks0.step_cols, ck.step_found - checks0.step_found,
             ck.step_changed - checks0.step_changed);
  }
  // MILP_LP_REFINE_STEPS (T-0846, 4 by default since T-0938), in every LP of this solve as above. Printed whenever the
  // switch is on, at verbosity 2 when no verdict took a second step or was given up: the solve is then the one without
  // the switch.
  if (DualSimplex::refine_steps() > 0) {
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    const long long again = ck.refine_again - checks0.refine_again, open = ck.refine_open - checks0.refine_open;
    Logger(params.verbosity)
        .log(again + open > 0 ? 1 : 2,
             "LP values refined again (MILP_LP_REFINE_STEPS=%d; every LP of the solve, sub-MIPs included): %lld of %lld"
             " refined verdicts took a second step, %lld a third, %lld steps after the first; %lld not settled; %lld"
             " verdicts whose first step raises the objective, not taken\n",
             DualSimplex::refine_steps(), again, ck.refine_applied - checks0.refine_applied,
             ck.refine_third - checks0.refine_third, ck.refine_steps - checks0.refine_steps, open,
             ck.refine_other - checks0.refine_other);
  }
  // MILP_LP_REFINE_SKIP (T-1392, off by default: never counted, no line), in every LP of this solve as above.
  if (DualSimplex::refine_skip() != 0) {
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    Logger(params.verbosity)
        .log(2, "LP refinement steps ruled out by a bound (MILP_LP_REFINE_SKIP=%d; every LP of the solve, sub-MIPs included):"
                " %lld of %lld optimal verdicts\n",
             DualSimplex::refine_skip(), ck.refine_small - checks0.refine_small, ck.refine_checked - checks0.refine_checked);
  }
  // MILP_FARKAS_TOL_VERIFY and MILP_FARKAS_TOL_MODEL (T-0562's line; T-0566 adds the last number): the widened
  // re-solves refused, those widened by the model's tolerance (and of them the optimal ones, the LPs kept open), and
  // the verdicts within the model's tolerance only (MILP_FARKAS_TOL_MODEL=2), in every LP of this solve, the
  // sub-MIPs', a restart's, the solve without presolve and postsolve's included (process-wide, as above; counts
  // only). MODEL acts only by a re-solve widened by the model's tolerance (a failed one keeps its pivots and work)
  // and VERIFY only by a refusal, each counted every time it happens: where all are 0 the solve is the one with both
  // off. The search's "Farkas within tolerance" line counts its own span only.
  {
    const DualSimplex::CheckCounts c = DualSimplex::check_counts();
    const long long refused = c.farkas_tol_unverified - checks0.farkas_tol_unverified;
    const long long widened = c.farkas_tol_model - checks0.farkas_tol_model;
    const long long within = c.farkas_tol_model_within - checks0.farkas_tol_model_within;
    if (refused > 0 || widened > 0 || within > 0) {
      Logger(params.verbosity).log(1, "Farkas within tolerance over the whole solve (MILP_FARKAS_TOL_VERIFY, "
                                      "MILP_FARKAS_TOL_MODEL; every LP of the solve, sub-MIPs included): %lld widened "
                                      "re-solves refused, %lld widened by the model's tolerance (%lld optimal), %lld "
                                      "within it only\n",
                                   refused, widened, c.farkas_tol_model_optimal - checks0.farkas_tol_model_optimal,
                                   within);
    }
  }
  // MILP_FARKAS_FREE_TOL: every use of its two rules in every LP of this solve, the sub-MIPs', a restart's, the solve
  // without presolve and postsolve's included (process-wide, as above; counts only; T-0592, T-0701). Printed whenever
  // the switch is on, at verbosity 2 when both are 0: the solve then took the path it takes with the switch at 0. The
  // search's "Farkas rays at free columns" line counts the rays of its own span only, not the widened sides.
  if (DualSimplex::farkas_free_tol_enabled()) {
    const DualSimplex::CheckCounts c = DualSimplex::check_counts();
    const long long sides = c.free_tol_sides - checks0.free_tol_sides;
    const long long certain = c.free_tol_certain - checks0.free_tol_certain;
    Logger(params.verbosity)
        .log(sides + certain > 0 ? 1 : 2,
             "Farkas free-column rules over the whole solve (MILP_FARKAS_FREE_TOL; every LP of the solve, sub-MIPs "
             "included): %lld LP spans took an implied side widened by the rows' tolerance, %lld ray columns certain "
             "by the rule alone\n",
             sides, certain);
  }
  // MILP_FARKAS_INF_FLOOR (T-0894): a ray's columns certain by their rounding bound alone (an evaluation's count: one
  // ray may be evaluated several times), in every LP of this solve, the sub-MIPs', a restart's, the solve without
  // presolve and postsolve's included (process-wide, as above; counts only). Printed whenever the switch is on, at
  // verbosity 2 when it is 0: the solve then took the path it takes with the switch at 0.
  if (DualSimplex::farkas_inf_floor_enabled()) {
    const DualSimplex::CheckCounts c = DualSimplex::check_counts();
    const long long certain = c.inf_floor_certain - checks0.inf_floor_certain;
    Logger(params.verbosity)
        .log(certain > 0 ? 1 : 2,
             "Farkas rays at infinite sides over the whole solve (MILP_FARKAS_INF_FLOOR; every LP of the solve, sub-MIPs "
             "included): %lld ray columns certain by their rounding bound alone\n",
             certain);
  }
  // MILP_FARKAS_RETRY_CAP: every LP of this solve, the root's, the tree's, a restart's, the sub-MIPs' and a pure LP's
  // (process-wide: concurrent solves too; T-0559). Printed whenever the switch is on, at verbosity 2 when 0: with both
  // counts 0 the solve took the path it takes without the switch.
  if (DualSimplex::farkas_retry_cap_enabled()) {
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    const long long retries = ck.farkas_retry_capped - checks0.farkas_retry_capped;
    const long long loops = ck.dinf_primal_capped - checks0.dinf_primal_capped;
    Logger(params.verbosity).log(retries + loops > 0 ? 1 : 2,
                                 "LP solves stopped at a cap of MILP_FARKAS_RETRY_CAP (every LP of the solve, sub-MIPs"
                                 " included): %lld Farkas retries, %lld primal loops after dual phase 1\n",
                                 retries, loops);
  }
  // MILP_DEBUG_LP_LAZY (T-1071): the dual ratio test's first divisions in every LP of this solve (process-wide as above),
  // with MILP_LP_LAZY_HARRIS on or off. "of the size": in the LPs that the switch may act on.
  if (DualSimplex::lazy_harris_debug() > 0) {
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    const long long cands = ck.lazy_cands - checks0.lazy_cands, left = ck.lazy_put_off - checks0.lazy_put_off;
    const long long settled = ck.lazy_settled - checks0.lazy_settled;
    Logger(params.verbosity).log(1,
                                 "Ratio test divisions (MILP_DEBUG_LP_LAZY; every LP of the solve, sub-MIPs included;"
                                 " MILP_LP_LAZY_HARRIS=%d): %lld tests, %lld row entries, %lld candidates; of the size"
                                 " %lld tests, %lld candidates; exponents read in %lld tests for %lld candidates, %lld"
                                 " divisions put off; %lld tests flipped their first group, %lld records read again, %lld"
                                 " divided then; %lld divisions made\n",
                                 DualSimplex::lazy_harris_enabled() ? 1 : 0, ck.lazy_tests - checks0.lazy_tests,
                                 ck.lazy_row - checks0.lazy_row, cands, ck.lazy_sized - checks0.lazy_sized,
                                 ck.lazy_sized_cands - checks0.lazy_sized_cands, ck.lazy_used - checks0.lazy_used,
                                 ck.lazy_used_cands - checks0.lazy_used_cands, left, ck.lazy_flips - checks0.lazy_flips,
                                 ck.lazy_tail - checks0.lazy_tail, settled, cands - left + settled);
  }
  // MILP_DEBUG_LP_PIVOT_MASK (T-1074): the structural entries of the simplex loops' pivot rows in every LP of this solve
  // (process-wide as above), with MILP_LP_PIVOT_MASK on or off. "of the size": in the LPs that the switch may act on.
  if (DualSimplex::pivot_mask_debug() > 0) {
    pivotmask::Counts c = DualSimplex::check_counts().mask;
    c.add(checks0.mask, -1);
    const Logger out(params.verbosity);
    out.log(1,
            "Pivot row masks (MILP_DEBUG_LP_PIVOT_MASK; every LP of the solve, sub-MIPs included; MILP_LP_PIVOT_MASK=%d):"
            " %lld rows scattered, %lld entries, %lld basic; %lld rows by columns, %lld entries; of the size %lld rows, %lld"
            " entries, %lld basic; %lld rows with masks, %lld words, %lld without a nonbasic column, %lld entries dropped,"
            " %lld added, %lld single; %lld updates made; %lld builds, %lld entries read, %lld bases read, %lld rows over"
            " the memory cap, %lld bytes\n",
            DualSimplex::pivot_mask_mode(), c.scattered.rows, c.scattered.entries, c.scattered.basics, c.dense,
            c.dense_entries, c.sized.rows, c.sized.entries, c.sized.basics, c.used, c.done.words, c.done.cleared,
            c.done.dropped, c.done.kept, c.done.singles, c.scattered.entries - c.done.dropped, c.builds, c.built_entries,
            c.basis_reads, c.over, c.bytes);
    char line[512];
    int at = 0;
    static const char* const kLength[] = {"1", "2", "3", "4-7", "8-15", "16-64"};
    static_assert(std::size(kLength) == pivotmask::Counts::kLengths);
    for (int k = 0; k < pivotmask::Counts::kLengths; ++k)
      at += std::snprintf(line + at, sizeof line - static_cast<size_t>(at), "%s %s: %lld %lld %lld %lld", k ? ";" : "",
                          kLength[k], c.length[k].strips, c.length[k].entries, c.length[k].basics, c.length[k].cleared);
    out.log(1, "Pivot row strips of the size, by length (strips, entries, basic entries, strips all basic):%s\n", line);
  }
  // MILP_PRIMAL_CYCLE_EXIT: every LP of this solve, the sub-MIPs' and a restart's included (process-wide: concurrent
  // solves too; T-0666). Printed whenever the switch is on, at verbosity 2 when 0: the solve then took the path it
  // takes without the switch.
  if (DualSimplex::primal_cycle_exit_enabled()) {
    const long long n = DualSimplex::check_counts().primal_cycle_exits - checks0.primal_cycle_exits;
    Logger(params.verbosity).log(n > 0 ? 1 : 2,
                                 "Primal simplex cycles stopped (MILP_PRIMAL_CYCLE_EXIT; every LP of the solve, sub-MIPs"
                                 " included): %lld\n", n);
  }
  // MILP_LP_COL_SCALE: every LP of this solve, the sub-MIPs', a restart's and a pure LP's included (process-wide:
  // concurrent solves too; T-0696). Printed whenever the switch is on, at verbosity 2 when 0: no LP had a column to
  // scale, and the solve took the path it takes without the switch. At 2 (T-0766) the line ends with the integer columns
  // among them.
  if (DualSimplex::col_scale_enabled()) {
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    const long long cols = ck.col_scale_cols - checks0.col_scale_cols;
    const std::string ints =
        DualSimplex::col_scale_mode() == 2
            ? ", " + std::to_string(ck.col_scale_int_cols - checks0.col_scale_int_cols) + " of the columns integer"
            : "";
    // T-0790: only where a refused ray (MILP_LP_RAY_VERIFY) took scales off.
    const long long off = ck.col_scale_off - checks0.col_scale_off;
    std::string taken = off > 0 ? "; taken off by a refused ray " + std::to_string(off) + " times, put back " +
                                      std::to_string(ck.col_scale_back - checks0.col_scale_back)
                                : "";
    // The same: only where rows that came or went (or such a ray) had the scales chosen again.
    const long long again = ck.col_scale_again - checks0.col_scale_again;
    if (again > 0)
      taken += "; chosen again in " + std::to_string(again) + " solves, changed in " +
               std::to_string(ck.col_scale_moved - checks0.col_scale_moved);
    Logger(params.verbosity).log(cols > 0 ? 1 : 2,
                                 "LP columns tiny in every row, scaled (MILP_LP_COL_SCALE; every LP of the solve,"
                                 " sub-MIPs included): %lld columns in %lld LPs, %lld solves%s%s\n",
                                 cols, ck.col_scale_lps - checks0.col_scale_lps,
                                 ck.col_scale_solves - checks0.col_scale_solves, ints.c_str(), taken.c_str());
  }
  // MILP_LP_OPEN_RAY=2 (T-0844, the default since T-0879; process-wide as above): at verbosity 2 when no row passed the
  // filter before the ftrans, and the solve took the path it takes at =1.
  if (DualSimplex::open_ray_mode() == 2) {
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    const long long lps = ck.open_row_solves - checks0.open_row_solves;
    Logger(params.verbosity).log(lps > 0 ? 1 : 2,
                                 "Row rays (MILP_LP_OPEN_RAY=2; every LP of the solve, sub-MIPs included): %lld optimal LPs"
                                 " with a candidate, %lld rows, %lld measured, %lld tested, %lld rays accepted (%lld after a"
                                 " margin), %lld refused; %lld node LPs below the root unbounded; %lld nonzeros read, work"
                                 " %lld\n",
                                 lps, ck.open_row_rows - checks0.open_row_rows,
                                 ck.open_row_ftrans - checks0.open_row_ftrans,
                                 ck.open_row_tested - checks0.open_row_tested,
                                 ck.open_row_accepted - checks0.open_row_accepted,
                                 ck.open_row_margin - checks0.open_row_margin,
                                 ck.open_row_refused - checks0.open_row_refused,
                                 ck.open_row_nodes - checks0.open_row_nodes,
                                 ck.open_row_scanned - checks0.open_row_scanned,
                                 ck.open_row_work - checks0.open_row_work);
  }
  // MILP_LP_RAY_VERIFY: every LP of this solve, the sub-MIPs', a restart's and a pure LP's included (process-wide:
  // concurrent solves too; T-0681). Printed whenever the switch is on, at verbosity 2 without a refused claim: then
  // the switch changed at most the ending of an LP that had given up on its ray (now Unbounded).
  if (DualSimplex::ray_verify_enabled()) {
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    const long long refused = ck.ray_verify_refused - checks0.ray_verify_refused;
    Logger(params.verbosity).log(refused > 0 ? 1 : 2,
                                 "Unbounded claims judged on the model's data (MILP_LP_RAY_VERIFY; every LP of the solve,"
                                 " sub-MIPs included): %lld claims, %lld proven, %lld refined, %lld held by a single"
                                 " column, %lld refused (%lld at the point); %lld solved again unscaled (%lld optimal,"
                                 " %lld infeasible, %lld unbounded, %lld numeric), %lld given up\n",
                                 ck.ray_verify_claims - checks0.ray_verify_claims,
                                 ck.ray_verify_proven - checks0.ray_verify_proven,
                                 ck.ray_verify_refined - checks0.ray_verify_refined,
                                 ck.ray_verify_column - checks0.ray_verify_column, refused,
                                 ck.ray_verify_point - checks0.ray_verify_point,
                                 ck.ray_verify_retries - checks0.ray_verify_retries,
                                 ck.ray_verify_optimal - checks0.ray_verify_optimal,
                                 ck.ray_verify_infeasible - checks0.ray_verify_infeasible,
                                 ck.ray_verify_unbounded - checks0.ray_verify_unbounded,
                                 ck.ray_verify_numeric - checks0.ray_verify_numeric,
                                 ck.ray_verify_final - checks0.ray_verify_final);
  }
  // MILP_LP_RAY_ZERO (T-0851; process-wide as above): at verbosity 2 when no ray was refused by it.
  if (DualSimplex::ray_zero_enabled()) {
    const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
    const long long refused = ck.ray_zero_refused - checks0.ray_zero_refused;
    Logger(params.verbosity).log(refused > 0 ? 1 : 2,
                                 "Small entries of refined rays (MILP_LP_RAY_ZERO; every LP of the solve, sub-MIPs"
                                 " included): %lld tested, %lld refused their ray, %lld not tested\n",
                                 ck.ray_zero_tested - checks0.ray_zero_tested, refused,
                                 ck.ray_zero_untested - checks0.ray_zero_untested);
  }
  // MILP_LP_RAY_CONE (T-0795; process-wide as above): at verbosity 2 when no root asked for its cone.
  if (ray_cone_enabled()) {
    const RecessionCounts rc = recession_counts();
    const long long calls = rc.calls - cones0.calls;
    Logger(params.verbosity).log(calls > 0 ? 1 : 2,
                                 "Recession cones after a refused ray at the root (MILP_LP_RAY_CONE): %lld (%lld with a"
                                 " ray, %lld without, %lld undecided), %lld LPs, %lld iterations, work %lld\n",
                                 calls, rc.rays - cones0.rays, rc.none - cones0.none, rc.undecided - cones0.undecided,
                                 rc.lps - cones0.lps, rc.iterations - cones0.iterations, rc.work - cones0.work);
  }
  // MILP_LP_CONE_SWAP (T-0877; process-wide as above): at verbosity 2 when no such basis was tried.
  if (ray_cone_enabled() && cone_swap_enabled()) {
    const RecessionCounts rc = recession_counts();
    const long long tried = rc.swaps - cones0.swaps;
    Logger(params.verbosity).log(tried > 0 ? 1 : 2,
                                 "Recession cones, tight lifted rows given back to their rows (MILP_LP_CONE_SWAP): %lld"
                                 " bases tried, %lld rays taken\n",
                                 tried, rc.swap_rays - cones0.swap_rays);
  }
  // MILP_UNBD_ORIG (T-0840; process-wide as above): at verbosity 2 when no presolved search claimed an unbounded model.
  if (unbounded_original_enabled()) {
    const UnboundedOriginalCounts u = unbounded_original_counts();
    const long long claims = u.claims - unbd_orig0.claims, rays = u.rays - unbd_orig0.rays;
    Logger(params.verbosity).log(claims > 0 ? 1 : 2,
                                 "Unbounded answers judged on the model before presolve (MILP_UNBD_ORIG): %lld, %lld with"
                                 " a ray, %lld without (%lld unbounded again without presolve, %lld ended numeric);"
                                 " %lld judged exactly\n",
                                 claims, rays, claims - rays, u.again - unbd_orig0.again, u.numeric - unbd_orig0.numeric,
                                 u.exact - unbd_orig0.exact);
  }
  // MILP_LP_BAND_RAY (T-0957; process-wide as above): at verbosity 2 when no solve ended NUMERIC with a point.
  if (band_ray_enabled()) {
    const BandRayCounts b = band_ray_counts();
    const long long checked = b.checked - band_ray0.checked;
    Logger(params.verbosity).log(checked > 0 ? 1 : 2,
                                 "Numeric answers with a point asked for a ray (MILP_LP_BAND_RAY): %lld, %lld with a single"
                                 " column; %lld cones judged exactly, %lld by their LP, %lld with a ray, work %lld; %lld"
                                 " rays of the LP not confirmed exactly\n",
                                 checked, b.columns - band_ray0.columns, b.exact - band_ray0.exact, b.lps - band_ray0.lps,
                                 b.rays - band_ray0.rays, b.work - band_ray0.work, b.unconfirmed - band_ray0.unconfirmed);
  }
  // MILP_UNBD_CONFIRM (T-0983; process-wide as above): at verbosity 2 when no answer was asked for its ray.
  if (unbounded_confirm_enabled()) {
    const UnboundedConfirmCounts c = unbounded_confirm_counts();
    const long long asked = c.asked - unbd_confirm0.asked, columns = c.columns - unbd_confirm0.columns;
    const long long kept = c.kept - unbd_confirm0.kept;
    const long long claimed = c.claimed - unbd_confirm0.claimed, rays = c.rays - unbd_confirm0.rays;
    Logger(params.verbosity).log(asked > 0 ? 1 : 2,
                                 "Unbounded answers asked for an exact ray (MILP_UNBD_CONFIRM): %lld, %lld with a single"
                                 " column, %lld by the solve's own ray; %lld cones judged exactly, %lld by their LP, %lld"
                                 " with a ray, work %lld; %lld ended numeric, %lld of them with an exact cone without a ray;"
                                 " %lld kept without a proof\n",
                                 asked, columns, claimed, c.exact - unbd_confirm0.exact, c.lps - unbd_confirm0.lps, rays,
                                 c.work - unbd_confirm0.work, asked - columns - claimed - rays - kept,
                                 c.refuted - unbd_confirm0.refuted, kept);
  }
  // MILP_NODE_BAND_RAY (T-0984; process-wide as above): the nodes are counted whatever the switch; at verbosity 2 when no
  // main search branched on one.
  {
    const NodeBandRayCounts b = node_band_ray_counts();
    const long long nodes = b.nodes - node_band0.nodes;
    Logger(params.verbosity).log(nodes > 0 ? 1 : 2,
                                 "Nodes without a bound branched on (MILP_NODE_BAND_RAY=%d): %lld (%lld by an LP that gave none),"
                                 " %lld in sub-MIPs; %lld searches asked for a ray, %lld with one, %lld ended numeric; work %lld\n",
                                 node_band_ray_enabled() ? 1 : 0, nodes, b.failed - node_band0.failed, b.sub_nodes - node_band0.sub_nodes,
                                 b.asked - node_band0.asked, b.rays - node_band0.rays, b.stops - node_band0.stops,
                                 b.work - node_band0.work);
  }
  // MILP_IMPLIED_HUGE (T-0918; process-wide as above, every implied_bounds of the solve: the products' factor bounds,
  // the logical reformulation's, the quadratic presolve's): printed whatever the switch, at verbosity 2 when both are
  // 0 (the switch then changes nothing; level 1 nothing without the first). A nested solve prints its share first; the
  // last line is the whole solve's.
  {
    const ImpliedBoundsCounts c = implied_bounds_counts();
    const long long huge = c.huge_terms - implied0.huge_terms, inexact = c.inexact_rests - implied0.inexact_rests;
    Logger(params.verbosity).log(huge > 0 || inexact > 0 ? 1 : 2,
                                 "Implied bounds of the rows (MILP_IMPLIED_HUGE=%d): %lld terms above 1e15, %lld"
                                 " residuals rounded off their exact value\n",
                                 implied_huge_level(), huge, inexact);
  }
  // Every LP of this solve, the sub-MIPs' included (process-wide: concurrent solves too; T-0640): how often the safe
  // bound was asked of an LP whose rows had changed since its factorization, mostly the cut loop's gap test.
  if (const long long n = DualSimplex::check_counts().stale_duals - checks0.stale_duals; n > 0) {
    Logger(params.verbosity).log(2, "LP duals asked without a factor of the basis, taken as 0 (every LP of the solve,"
                                    " sub-MIPs included): %lld\n", n);
  }
  // MILP_CUTLOOP_FRESH: every cut loop of this solve, the root's, a restart's and the sub-MIPs' (process-wide:
  // concurrent solves too; T-0642). Printed whenever the switch is on, at verbosity 2 when 0: the solve then took the
  // path it takes without the switch.
  if (cutloop_fresh_enabled()) {
    const CutLoopFreshCounts c = cutloop_fresh_counts();
    const long long tests = c.tests - fresh0.tests, fixings = c.fixings - fresh0.fixings;
    Logger(params.verbosity).log(tests + fixings > 0 ? 1 : 2,
                                 "Cut loop bounds on a stale factor (MILP_CUTLOOP_FRESH; every cut loop of the solve,"
                                 " sub-MIPs included): %lld gap tests refreshed, %lld of them closed the gap; %lld"
                                 " reduced-cost fixings refreshed; %lld singular bases\n",
                                 tests, c.closed - fresh0.closed, fixings, c.singular - fresh0.singular);
  }
  // MILP_CUT_OFF_KEEP: every cut loop of this solve, a restart's and the sub-MIPs' included (process-wide: concurrent
  // solves too; T-1338). Printed where a loop ended so, at verbosity 2 with the switch off; without the line the solve
  // is the same on and off.
  if (const CutOffKeepCounts c = cut_off_keep_counts(); c.loops > cut_off0.loops) {
    const bool on = once_switch_on(OnceSwitch::CutOffKeep);
    Logger(params.verbosity).log(on ? 1 : 2,
                                 "Cut loops that ended on an infeasible LP with the bound unmoved (MILP_CUT_OFF_KEEP=%d;"
                                 " every cut loop of the solve, sub-MIPs included): %lld, %lld of them at a root of the"
                                 " main search; %lld kept their rows\n",
                                 on ? 1 : 0, c.loops - cut_off0.loops, c.roots - cut_off0.roots, c.kept - cut_off0.kept);
  }
  // MILP_RLT=3 and 4 (T-0635, T-0657, T-0680): every RLT stage of this solve, a restarted root's included (process-wide:
  // concurrent solves too). Printed whenever the stage is on, zeros included; where kept is 0 the solve took the path it
  // takes without the stage.
  if (rlt_stage_enabled()) {
    const RltStageCounts c = rlt_stage_counts();
    const long long tried = c.tried - rlt0.tried, kept = c.kept - rlt0.kept;
    Logger(params.verbosity).log(1, "RLT stages (MILP_RLT=3 and 4; every root cut loop of the solve, restarts included): "
                                    "%lld tried, %lld kept, %lld undone; %lld let through by the probe, %lld of them in"
                                    " vain; undone: %.3fs, work %.3g, at most %.3f%% of the root's (largest of the"
                                    " process)\n",
                                 tried, kept, tried - kept, c.extended - rlt0.extended, c.in_vain - rlt0.in_vain,
                                 c.undone_seconds - rlt0.undone_seconds,
                                 static_cast<double>(c.undone_work - rlt0.undone_work), 100.0 * c.undone_share);
  }
  // Children's bounds from strong-branching probes in their two forms: every search of this solve, a restart's and the
  // sub-MIPs' included (process-wide: concurrent solves too; T-0684). Printed whenever the switch is on, at verbosity 2
  // when no two differ (the solve then took the path it takes without the switch). Without the switch: at verbosity 2,
  // when two differ.
  {
    const SbAbsCounts c = sb_abs_counts();
    const long long moved = c.moved - sb_abs0.moved, root = c.root - sb_abs0.root;
    const bool on = sb_abs_bound_enabled();
    if (on || moved + root > 0) {
      Logger(params.verbosity).log(on && moved + root > 0 ? 1 : 2,
                                   "Strong-branching child bounds (MILP_SB_ABS_BOUND=%d; every search of the solve, "
                                   "sub-MIPs included): %lld children, %lld with a bound that is not parent plus gain, "
                                   "%lld by more than 1e-9 relative (%lld with parent plus gain above it); %lld roots "
                                   "closed by one of the two only\n",
                                   on ? 1 : 0, c.children - sb_abs0.children, moved, c.differ - sb_abs0.differ,
                                   c.above - sb_abs0.above, root);
    }
  }
  // MILP_SB_PROOF=2 (T-1044, T-1085): the closed children of every search of this solve, a restart's and the sub-MIPs'
  // included (process-wide: concurrent solves too). Printed whenever the proofs are handed on, zeros included, in the
  // caller's solve only. 0 used: the solve took the path it takes without the switch.
  if ((sb_proof_mode() & kSbProofUse) && depth.top()) {
    const SbProofCounts c = sb_proof_counts(), &o = sb_proof0;
    const long long used = c.given - o.given, used_sub = c.given_sub - o.given_sub;
    const long long refused = c.refused - o.refused, refused_sub = c.refused_sub - o.refused_sub;
    Logger(params.verbosity).log(1, "Strong branching's closed children (MILP_SB_PROOF; every search of the solve, "
                                    "sub-MIPs included): %lld got the probe's cutoff as their bound (main search %lld, "
                                    "sub-MIPs %lld), %lld did not (main search %lld, sub-MIPs %lld)\n",
                                 used, used - used_sub, used_sub, refused, refused - refused_sub, refused_sub);
  }
  // MILP_ROOT_LNS_SKIP_GAP, MILP_ROOT_RENS_SKIP_GAP, MILP_ROOT_LNS_FIRST=2 (T-0950): where they changed the root
  // heuristics of this solve, every search's (a restart's and the sub-MIPs' included; process-wide: concurrent solves
  // too). Printed whenever one is on, zeros included (all zero: the solve took the path it takes without them); in the
  // caller's solve only.
  if (root_lns_enabled() && depth.top()) {
    const RootLnsCounts c = root_lns_counts(), &o = root_lns0;
    Logger(params.verbosity).log(1, "Root LNS near the bound (MILP_ROOT_LNS_SKIP_GAP=%g, MILP_ROOT_RENS_SKIP_GAP=%g, "
                                    "MILP_ROOT_LNS_FIRST=%d; every search of the solve): LNS rounds %lld run inside "
                                    "the 0.5%% skip (%lld improved), %lld skipped outside it; RENS %lld run inside it "
                                    "(%lld found), %lld skipped outside it; %lld rounds before the dives (%lld "
                                    "improved, %lld closed the gap)\n",
                                 root_lns_skip_gap(), root_rens_skip_gap(), root_lns_first_mode(),
                                 c.lns_inside - o.lns_inside, c.lns_inside_won - o.lns_inside_won,
                                 c.lns_outside - o.lns_outside, c.rens_inside - o.rens_inside,
                                 c.rens_inside_found - o.rens_inside_found, c.rens_outside - o.rens_outside,
                                 c.first_rounds - o.first_rounds, c.first_won - o.first_won,
                                 c.first_closed - o.first_closed);
  }
  // MILP_RINS_FIXSET (T-1109): the first RINS calls skipped in this solve, a restart's included (process-wide:
  // concurrent solves too). Printed whenever the switch is on, zeros included (0 skipped: the solve took the path it
  // takes without it); in the caller's solve only.
  if (rins_fixset_enabled() && depth.top()) {
    const RinsFixsetCounts c = rins_fixset_counts(), &o = rins_fixset0;
    Logger(params.verbosity).log(1, "First root RINS against a finished RENS (MILP_RINS_FIXSET; every search of the "
                                    "solve): %lld candidates, %lld compared, %lld skipped\n",
                                 c.candidates - o.candidates, c.compared - o.compared, c.skipped - o.skipped);
  }
  // MILP_INC_DIVE_PACE (T-1121): the roots of this solve with one dive, a restart's included, and the credit's use
  // (process-wide: concurrent solves too). Printed whenever the switch is on, zeros included (0 roots: the solve took
  // the path it takes without it); in the caller's solve only.
  if (inc_dive_pace() > 0 && depth.top()) {
    const IncDivePaceCounts c = inc_dive_pace_counts(), &o = dive_pace0;
    Logger(params.verbosity).log(1, "One root dive where the root has a point (MILP_INC_DIVE_PACE=%d; every search of "
                                    "the solve): %lld roots, %lld credits, %lld first tree sub-MIPs brought forward\n",
                                 inc_dive_pace(), c.roots - o.roots, c.credits - o.credits, c.early - o.early);
  }
  // MILP_OA_LP_BACKUP (T-1128): the LP-guided sub-MIPs of this solve that waited for the other root heuristics, and what
  // became of them (process-wide: concurrent solves too). Printed whenever the switch is on, zeros included (0 held
  // back: the solve took the path it takes without it); in the caller's solve only.
  if (lp_backup_enabled() && depth.top()) {
    const LpBackupCounts c = lp_backup_counts(), &o = lp_backup0;
    Logger(params.verbosity).log(1, "LP sub-MIP held back at a cone root (MILP_OA_LP_BACKUP; every search of the solve): "
                                    "%lld held back, %lld run after the others, %lld of them accepted, %lld without budget\n",
                                 c.deferred - o.deferred, c.rescues - o.rescues, c.accepted - o.accepted,
                                 c.no_budget - o.no_budget);
  }
  // MILP_OA_STALL (T-1124): the nodes of this solve whose tangent rounds ended at an integral point that stayed, a
  // restart's and the sub-MIPs' included (process-wide: concurrent solves too). Printed only when there was one (T-1143;
  // no line: the solve took the path it takes without the switch); in the caller's solve only.
  if (const OaStallCounts c = oa_stall_counts(), &o = oa_stall0;
      depth.top() && (c.exits > o.exits || c.exits_sub > o.exits_sub)) {
    Logger(params.verbosity).log(1, "Tangent rounds ended at an integral point that stays (MILP_OA_STALL; every search of "
                                    "the solve): main search %lld nodes, at most %lld rounds avoided, %lld re-solves in "
                                    "place; sub-MIPs %lld nodes, at most %lld rounds avoided, %lld re-solves in place\n",
                                 c.exits - o.exits, c.avoided - o.avoided, c.repeats - o.repeats,
                                 c.exits_sub - o.exits_sub, c.avoided_sub - o.avoided_sub,
                                 c.repeats_sub - o.repeats_sub);
  }
  // MILP_PIVOT_OUT_STOP (T-1184): the nodes of this solve that pivoted rows of their own out of the basis, a restart's and
  // the sub-MIPs' included (process-wide: concurrent solves too); only with the switch on, in the caller's solve only.
  if (const PivotOutCounts c = pivot_out_counts(), &o = pivot_out0; depth.top() && c.calls > o.calls) {
    Logger(params.verbosity).log(1, "Nodes' own rows pivoted out of the basis: %lld at %lld nodes, %lld of them stopped at a"
                                    " limit (MILP_PIVOT_OUT_STOP; every search of the solve)\n",
                                 c.rows - o.rows, c.calls - o.calls, c.stops - o.stops);
  }
  // MILP_OA_HONEST (T-1142): the integer assignments of this solve whose optimum judged a point, a restart's and the
  // sub-MIPs' included (process-wide: concurrent solves too). Printed only when a count is not zero (T-1182; no line: the
  // solve took the path it takes without the switch); in the caller's solve only.
  const auto judged = [](const OaHonestCounts::Of& a, const OaHonestCounts::Of& b) {  // the other counts are of `solves`
    return a.solves != b.solves || a.known != b.known || a.replaced != b.replaced || a.nodes != b.nodes;
  };
  if (const OaHonestCounts c = oa_honest_counts(), &o = oa_honest0;
      oa_honest_enabled() && depth.top() && (judged(c.main, o.main) || judged(c.sub, o.sub))) {
    Logger(params.verbosity).log(1, "Points judged at the optimum of their integers (MILP_OA_HONEST; every search of the "
                                    "solve): main search %lld replaced, %lld assignments solved (%lld without an optimum), "
                                    "%lld known, %lld node LPs with its tangents; sub-MIPs %lld replaced, %lld assignments "
                                    "solved (%lld without an optimum), %lld known, %lld node LPs with its tangents\n",
                                 c.main.replaced - o.main.replaced, c.main.solves - o.main.solves,
                                 c.main.failed - o.main.failed, c.main.known - o.main.known, c.main.nodes - o.main.nodes,
                                 c.sub.replaced - o.sub.replaced, c.sub.solves - o.sub.solves,
                                 c.sub.failed - o.sub.failed, c.sub.known - o.sub.known, c.sub.nodes - o.sub.nodes);
    // T-1174: how the optima came by the proof of their value, and the points that have none.
    const auto at_once = [](const OaHonestCounts::Of& a, const OaHonestCounts::Of& b) {
      return (a.solves - b.solves) - (a.failed - b.failed) - (a.conic - b.conic) - (a.rounds - b.rounds);
    };
    Logger(params.verbosity).log(1, "Proofs of those optima (MILP_OA_HONEST): main search %lld by the LP's own point, %lld by "
                                    "the conic method's, %lld after more tangents, %lld points without a proof; sub-MIPs "
                                    "%lld, %lld, %lld, %lld\n",
                                 at_once(c.main, o.main), c.main.conic - o.main.conic, c.main.rounds - o.main.rounds,
                                 c.main.unproven - o.main.unproven, at_once(c.sub, o.sub), c.sub.conic - o.sub.conic,
                                 c.sub.rounds - o.sub.rounds, c.sub.unproven - o.sub.unproven);
  }
  // MILP_OA_LEAF_PROOF (T-1175): the leaves of this solve that were to close on a point of the conic method. Printed only
  // when there was one (T-1182; every other count is of `asked`); in the caller's solve only.
  if (const OaLeafProofCounts c = oa_leaf_proof_counts(), &o = oa_leaf0;
      oa_leaf_proof_enabled() && depth.top() && (c.main.asked != o.main.asked || c.sub.asked != o.sub.asked)) {
    Logger(params.verbosity).log(1, "Leaves at a point of the conic method (MILP_OA_LEAF_PROOF; every search of the solve): "
                                    "main search asked for a proof %lld times, %lld closed at a proven optimum, %lld by the "
                                    "bound alone, %lld given up; sub-MIPs %lld, %lld, %lld, %lld\n",
                                 c.main.asked - o.main.asked, c.main.optimum - o.main.optimum, c.main.bound - o.main.bound,
                                 c.main.given_up - o.main.given_up, c.sub.asked - o.sub.asked, c.sub.optimum - o.sub.optimum,
                                 c.sub.bound - o.sub.bound, c.sub.given_up - o.sub.given_up);
  }
  // The final polishes of this solve that gave an earlier incumbent instead of the polished point (process-wide:
  // concurrent solves too; T-0804). Printed whenever the switch is on, at verbosity 2 when there was none (the solve then
  // took the path it takes without the switch).
  if (polish_pool_enabled()) {
    const PolishPoolCounts c = polish_pool_counts();
    const long long answers = c.answers - polish_pool0.answers, restarts = c.restarts - polish_pool0.restarts;
    Logger(params.verbosity).log(answers + restarts > 0 ? 1 : 2,
                                 "Earlier incumbents taken for the polished point (MILP_POLISH_POOL; every main search of"
                                 " the solve): %lld results, %lld starts of a restart, %lld of them no longer in the"
                                 " solution pool\n",
                                 answers, restarts, c.kept - polish_pool0.kept);
  }
  // Every main search of this solve, a restart's included (process-wide: concurrent solves too; T-0589). Always
  // printed, zeros included: a log without it is a solve that did not reach its end. 0 searches: no search with an
  // integer column ran (an LP, or presolve solved the model).
  {
    const ContradictCounts c = contradict_counts();
    Logger(params.verbosity).log(1, "Incumbents against a proven verdict (main searches of the solve): %lld searches, "
                                    "%lld with an incumbent beyond the proven bound, %lld beyond the tree's, %lld after"
                                    " an infeasible root LP (%lld within the tolerance only); %lld of them OPTIMAL\n",
                                 c.searches - contra0.searches, c.root - contra0.root, c.tree - contra0.tree,
                                 c.infeasible - contra0.infeasible, c.within - contra0.within,
                                 c.optimal - contra0.optimal);
    if (root_contradict_enabled()) {
      Logger(params.verbosity).log(1, "Contradictions decided (MILP_ROOT_CONTRADICT): %lld UNBOUNDED (%lld by a ray "
                                      "between incumbents), %lld NUMERIC with nothing proven, %lld NUMERIC with the "
                                      "re-solved root LP Optimal\n",
                                   c.unbounded - contra0.unbounded, c.unbounded_inc - contra0.unbounded_inc,
                                   c.numeric - contra0.numeric, c.numeric_lp_optimal - contra0.numeric_lp_optimal);
    }
  }
  // A callback that stopped the solve on a valid point leaves a solution (MILP_CB_CHECK): the search may have taken
  // one more point before it stopped, which postsolve refused, and the solve without presolve was then interrupted
  // with none (scaled_tight_row 1077001 #2385).
  if (reporter && !r.has_solution && !reporter->stop_point().empty() && r.status != Status::Infeasible &&
      r.status != Status::Unbounded && r.status != Status::InfeasibleOrUnbounded) {
    r.x = reporter->stop_point();
    r.objective = model.objective_value(r.x);
    r.bound = model.sense == ObjSense::Maximize ? std::max(r.bound, r.objective) : std::min(r.bound, r.objective);
    r.has_solution = true;
  }
  // Every tableau separation of this solve: the root's, the tree's, a restart's and the sub-MIPs' (process-wide:
  // concurrent solves too; T-0551). Only the rows where MILP_TMIR_KEEPFREE decides: without any, its two values
  // take the same path.
  if (const TmirKeepfreeCounts kf = tmir_keepfree_counts(); kf.rows > keepfree0.rows) {
    Logger(params.verbosity).log(2, "Tableau rows with a tiny entry of a free column (MILP_TMIR_KEEPFREE=%d decides;"
                                    " every search of the solve, sub-MIPs included): %lld, %lld of them with a cut\n",
                                 tmir_keepfree_enabled() ? 1 : 0, kf.rows - keepfree0.rows, kf.cuts - keepfree0.cuts);
  }
  // Likewise what became of the node tableau calls (counted with MILP_TMIR_YIELD > 0 only).
  if (TmirYieldTally ty = tmir_yield_counts(); ty.c[0].calls + ty.c[1].calls > tmyield0.c[0].calls + tmyield0.c[1].calls) {
    ty.add(tmyield0, -1);
    Logger(params.verbosity).log(2, "%s", tmir_yield_text(ty, "every search of the solve, sub-MIPs included").c_str());
  }
  // Likewise the implied integers found and the cuts built with them: without any found, the solve is the one with
  // MILP_NO_IMPLINT=1.
  if (const ImpliedIntCounts ic = implied_int_counts(); ic.calls > implint0.calls) {
    Logger(params.verbosity).log(2, "Implied integers (every presolve and search of the solve, sub-MIPs included): "
                                    "detections that found some %lld, columns in them %lld; cuts built with one: "
                                    "Gomory %lld, c-MIR %lld\n",
                                 ic.calls - implint0.calls, ic.cols - implint0.cols, ic.gomory - implint0.gomory,
                                 ic.mir - implint0.mir);
  }
  // Likewise the rows that MILP_TMIR_DROPVAL=2 changed: without any, the search is the one with 1.
  if (const TmirDropvalCounts dv = tmir_dropval_counts(); dv.rows > dropval0.rows) {
    Logger(params.verbosity).log(2, "Tableau rows that keep a tiny entry without a bound on its side (MILP_TMIR_DROPVAL=2;"
                                    " every search of the solve, sub-MIPs included): %lld, %lld of them with a cut; on a"
                                    " column, not a logical: %lld, %lld with a cut\n",
                                 dv.rows - dropval0.rows, dv.cuts - dropval0.cuts, dv.col_rows - dropval0.col_rows,
                                 dv.col_cuts - dropval0.col_cuts);
  }
  // Likewise the networks of the cut-set separator: without any, MILP_MCF_MODULES changes nothing; without one by the
  // second rule, neither does MILP_MCF_LONG.
  if (const McfCounts mc = mcf_counts(); mc.nets1 > mcf0.nets1 || mc.nets2 > mcf0.nets2) {
    Logger(params.verbosity).log(2, "Multi-commodity networks (every search of the solve, sub-MIPs included): %lld by rule 1,"
                                    " %lld by rule 2 (MILP_MCF_LONG); MILP_MCF_MODULES=%d: %lld node sets, cuts %lld by a"
                                    " module's size and %lld by a capacity in place, %lld of them with a flow term, %lld in"
                                    " a final LP, work %.4g\n",
                                 mc.nets1 - mcf0.nets1, mc.nets2 - mcf0.nets2, mcf_modules_enabled() ? 1 : 0,
                                 mc.sets - mcf0.sets, mc.cuts_module - mcf0.cuts_module, mc.cuts_place - mcf0.cuts_place,
                                 mc.cuts_flow - mcf0.cuts_flow, mc.lp_cuts - mcf0.lp_cuts,
                                 static_cast<double>(mc.work - mcf0.work));
    if (mcf_yield_stop_enabled()) {
      Logger(params.verbosity).log(2, "Module search's yield (MILP_MCF_YIELD_STOP): judged in %lld cut loops, stopped in %lld\n",
                                   mc.judged - mcf0.judged, mc.stops - mcf0.stops);
    }
  }
  // Likewise the c-MIR cuts whose beta MILP_MIR_BETA_EXACT checked, and the tmir cuts with their entries' rounding:
  // without any relaxed (for it) or dropped, the search is the one without the switch. At level 1 while the switch
  // is on, zeros included (benchmarks/run.py reads them; a nested solve prints its own share first: the last line is
  // the whole).
  if (const MirBetaCounts bc = mir_beta_counts();
      mir_beta_exact_enabled() || bc.cuts > beta0.cuts || bc.tcuts > beta0.tcuts) {
    Logger(params.verbosity).log(mir_beta_exact_enabled() ? 1 : 2,
                                 "c-MIR cuts checked against their exact beta (MILP_MIR_BETA_EXACT; every search of the"
                                    " solve, sub-MIPs included): %lld, side relaxed %lld (%lld of them made), dropped"
                                    " %lld\n",
                                 bc.cuts - beta0.cuts, bc.relaxed - beta0.relaxed, bc.made - beta0.made,
                                 bc.dropped - beta0.dropped);
    Logger(params.verbosity).log(mir_beta_exact_enabled() ? 1 : 2,
                                 "tmir cuts checked with their entries' rounding (MILP_MIR_BETA_EXACT with"
                                    " MILP_TMIR_EXACT): %lld, relaxed for it %lld (%lld of them made), not covered"
                                    " %lld\n",
                                 bc.tcuts - beta0.tcuts, bc.tdecided - beta0.tdecided, bc.tmade - beta0.tmade,
                                 bc.tuncovered - beta0.tuncovered);
  }
  // Likewise the zero-half sums that MILP_ZH_OVERLAP looked at again: with none fresh the search is the one without the
  // switch, but for the work counted. At level 1 while it is on, zeros included (as above).
  if (zh_overlap_enabled()) {
    const ZhOverlapCounts c = zh_overlap_counts();
    Logger(params.verbosity).log(1, "Zero-half sums with a slack counted twice (MILP_ZH_OVERLAP; rounds 2 to 4 of the"
                                    " first root cut loop): loops %lld, calls %lld; discarded %lld, with a common side"
                                    " %lld, light %lld, rebuilt %lld; refused: inexact %lld, range %lld, parity %lld;"
                                    " left %lld, stopped %lld, work %lld; kept %lld, fresh %lld, selected %lld, binding"
                                    " %lld; at the end rows %lld, binding %lld\n",
                                 c.loops - zho0.loops, c.calls - zho0.calls, c.discarded - zho0.discarded,
                                 c.shared - zho0.shared, c.light - zho0.light, c.rebuilt - zho0.rebuilt,
                                 c.inexact - zho0.inexact, c.range - zho0.range, c.parity - zho0.parity,
                                 c.left - zho0.left, c.stopped - zho0.stopped, c.work - zho0.work, c.kept - zho0.kept,
                                 c.fresh - zho0.fresh, c.selected - zho0.selected, c.binding - zho0.binding,
                                 c.end_rows - zho0.end_rows, c.end_binding - zho0.end_binding);
  }
  // Likewise the row sums of MILP_CANCEL_AGG: without a source row the search is the one without the switch. At
  // level 1 while it is on, zeros included (benchmarks/run.py reads it; the last line is the whole).
  if (cancel_agg_enabled()) {
    const CancelAggCounts c = cancel_agg_counts();
    Logger(params.verbosity).log(1, "Row sums without their continuous columns (MILP_CANCEL_AGG; every cut loop of the"
                                    " solve, sub-MIPs included): %lld of %lld problems with one, %lld row sets, %lld"
                                    " source rows from %lld rows, %lld columns cancelled; %lld cuts, %lld in the last"
                                    " LPs; work %lld to detect, %lld to separate, stopped %lld\n",
                                 c.fired - cagg0.fired, c.calls - cagg0.calls, c.components - cagg0.components,
                                 c.sources - cagg0.sources, c.rows - cagg0.rows, c.cancelled - cagg0.cancelled,
                                 c.cuts - cagg0.cuts, c.kept - cagg0.kept, c.detect_work - cagg0.detect_work,
                                 c.sepa_work - cagg0.sepa_work, c.stopped - cagg0.stopped);
  }
  // The paths of MILP_MIR_RETRY: without a cut in the pool only the work differs from the search without the switch.
  if (mir_retry_enabled()) {
    const MirRetryCounts c = mir_retry_counts() - mir_retry0;
    Logger(params.verbosity).log(1, "c-MIR paths taken up again (MILP_MIR_RETRY; the first root cut loop): %lld calls,"
                                    " %lld paths blocked, %lld with a second column, %lld taken up, %lld rows joined"
                                    " (%lld through columns in 3 or more rows); %lld cuts (%lld with such a row),"
                                    " dropped %lld open, %lld weak, %lld late; work %lld of the paths' %lld, budget"
                                    " reached %lld\n",
                                 c.calls, c.blocked, c.second, c.replayed, c.joins, c.joins_long, c.cuts, c.cuts_long,
                                 c.open, c.weak, c.late, c.work, c.path_work, c.budget_stops);
    Logger(params.verbosity).log(1, "c-MIR paths taken up again, their cuts: %lld in the pool, %lld repeats (%lld of"
                                    " MILP_CANCEL_AGG's separator only), %lld selected for %lld others, %lld binding;"
                                    " %lld in the loop's last LP, %lld binding\n",
                                 c.pooled, c.repeats, c.repeats_cagg, c.selected, c.displaced, c.binding, c.kept,
                                 c.kept_binding);
  }
  // Likewise the cycle and subtour cuts of MILP_ORDER_CYCLE: with 0 cut loops the search is the one without the switch.
  if (const OrderCycleCounts oc = order_cycle_counts(); order_cycle_enabled() || oc.loops > order0.loops) {
    Logger(params.verbosity).log(1, "Order cycles (MILP_ORDER_CYCLE; every search of the solve, sub-MIPs included): cut"
                                    " loops with a cycle %lld, arcs %lld, nodes %lld, components %lld, packing rows"
                                    " %lld; cuts found: cycle %lld, subtour %lld; rows left in the LPs %lld, work"
                                    " %.4g; trials %lld, kept %lld, work of the others %.4g\n",
                                 oc.loops - order0.loops, oc.arcs - order0.arcs, oc.nodes - order0.nodes,
                                 oc.components - order0.components, oc.pack_rows - order0.pack_rows,
                                 oc.cycle_cuts - order0.cycle_cuts, oc.subtour_cuts - order0.subtour_cuts,
                                 oc.rows_left - order0.rows_left, static_cast<double>(oc.work - order0.work),
                                 oc.trials - order0.trials, oc.kept - order0.kept,
                                 static_cast<double>(oc.undone_work - order0.undone_work));
  }
  // Likewise the rows that MILP_ROW_HULL takes: without any side, the search is the one without the switch. At
  // level 1 while the switch is on, zeros included.
  if (row_hull_mode() > 0) {
    const RowHullCounts h = row_hull_counts();
    Logger(params.verbosity).log(1, "Row hull cuts (MILP_ROW_HULL; every cut loop of the solve): %lld row sides (classes 2: %lld,"
                                    " 3: %lld, 4: %lld, 5: %lld, 6: %lld), %lld small problems with %lld points, %lld LPs,"
                                    " %lld cuts, %lld in the final LPs, work %lld\n",
                                 h.accepted() - hull0.accepted(), h.sides[2] - hull0.sides[2], h.sides[3] - hull0.sides[3],
                                 h.sides[4] - hull0.sides[4], h.sides[5] - hull0.sides[5], h.sides[6] - hull0.sides[6],
                                 h.patterns - hull0.patterns, h.points - hull0.points, h.lps - hull0.lps,
                                 h.cuts - hull0.cuts, h.final_cuts - hull0.final_cuts, h.work - hull0.work);
  }
  // Likewise the implied bounds that MILP_IMP_CLIQUE combines.
  if (imp_clique_enabled()) {
    const ImpCliqueCounts c = imp_clique_counts();
    const ImpCliqueCounts& o = imp_clique0;
    Logger(params.verbosity).log(1, "Implied bounds combined over packing rows (MILP_IMP_CLIQUE; the first root): %lld loops,"
                                    " %lld calls; packing rows %lld, implied bounds %lld, visits %lld, groups %lld;"
                                    " violated %lld (%lld beyond every single bound), refused %lld, weak %lld, made %lld;"
                                    " admitted %lld, repeats %lld, selected %lld (displaced %lld), binding %lld, in the"
                                    " final LP %lld, binding there %lld; budget %lld, stopped %lld, work %lld\n",
                                 c.loops - o.loops, c.calls - o.calls, c.packings - o.packings, c.implied - o.implied,
                                 c.visits - o.visits, c.groups - o.groups, c.violated - o.violated, c.beyond - o.beyond,
                                 c.refused - o.refused, c.weak - o.weak, c.made - o.made, c.admitted - o.admitted,
                                 c.repeats - o.repeats, c.selected - o.selected, c.displaced - o.displaced,
                                 c.binding - o.binding, c.in_final_lp - o.in_final_lp,
                                 c.final_binding - o.final_binding, c.budget - o.budget, c.stopped - o.stopped,
                                 c.work - o.work);
  }
  // Likewise the covers that MILP_COVER_SEQ lifts a second time.
  if (cover_seq_enabled()) {
    const CoverSeqCounts c = cover_seq_counts();
    const CoverSeqCounts& o = cover_seq0;
    Logger(params.verbosity).log(1, "Covers lifted in sequence (MILP_COVER_SEQ; the first root): %lld loops, %lld rounds; row"
                                    " sides %lld, exact %lld, with a cover %lld (%lld hopeless), lifted %lld;"
                                    " coefficients above 0: %lld, above the prefix lifting's: %lld; cuts: no stronger %lld"
                                    " (dominated and violated %lld), violated %lld, admitted %lld, unique %lld (equal to a cover cut %lld, clique %lld, row"
                                    " hull %lld, aggregated cover %lld, other %lld, own %lld), selected %lld (displaced"
                                    " %lld), binding %lld, in the final LP %lld; budget %lld, stopped %lld, transitions"
                                    " %lld, work %lld\n",
                                 c.loops - o.loops, c.rounds - o.rounds, c.sides - o.sides, c.exact - o.exact,
                                 c.covers - o.covers, c.hopeless - o.hopeless, c.lifted - o.lifted, c.positive - o.positive,
                                 c.raised - o.raised, c.weaker - o.weaker, c.weaker_violated - o.weaker_violated,
                                 c.violated - o.violated, c.admitted - o.admitted,
                                 c.unique - o.unique, c.same_cover - o.same_cover, c.same_clique - o.same_clique,
                                 c.same_hull - o.same_hull, c.same_aggregated - o.same_aggregated,
                                 c.same_other - o.same_other, c.same_self - o.same_self, c.selected - o.selected,
                                 c.displaced - o.displaced, c.binding - o.binding, c.in_final_lp - o.in_final_lp,
                                 c.budget - o.budget, c.stopped - o.stopped, c.transitions - o.transitions, c.work - o.work);
  }
  // Likewise the cuts that MILP_CUT_FRAC_SAFE built again: without any, the search is the one without the switch.
  {
    CutFracCounts f = cut_frac_counts();
    long long any = 0;
    for (int k = 0; k < 3; ++k) {
      any += f.again[k] -= frac0.again[k];
      f.lost[k] -= frac0.lost[k], f.refused[k] -= frac0.refused[k];
    }
    if (any > 0) {
      Logger(params.verbosity).log(2, "Cuts built again on the safe side of a rounded fraction (MILP_CUT_FRAC_SAFE; every"
                                      " search of the solve, sub-MIPs included), of them with a term lost, refused:"
                                      " Gomory %lld %lld %lld, MIR %lld %lld %lld, conflict %lld %lld %lld\n",
                                   f.again[0], f.lost[0], f.refused[0], f.again[1], f.lost[1], f.refused[1], f.again[2],
                                   f.lost[2], f.refused[2]);
    }
  }
  // MILP_ANSWER_REPAIR (T-0825; 1 by default since T-0938): a point that misses a row only by the double one of its wide
  // columns sits on is moved onto it; at 1 only where MILP_SINGLETON_OUT moved a bound of this solve. The caller's solve
  // only, before anything reads the point that is returned. Nothing at 0.
  if (depth.top()) answer_repair_step(model, params, r);
  // MILP_OBJ_EXACT: the point's objective, error-free. Here, where every route has ended: the bound and the status
  // stay as the search proved them, against the objective as it computes it.
  if (r.has_solution) r.objective = model.reported_objective(0, r.x, r.objective);
  if (tracer) {
    if (r.has_solution) tracer->record(r.objective, "final", r.stats.time);
    r.incumbent_trace = tracer->take();
  }
  // The final solution (postsolved and polished) if it is not the one last reported (MILP_CB_CHECK < 2: if better).
  if (reporter && r.has_solution) reporter->report_final(r.x, model.sense == ObjSense::Maximize ? -r.bound : r.bound);
  if (local_flag.load() || (params_in.interrupt && params_in.interrupt->load())) {
    switch (r.status) {
      case Status::TimeLimit:
      case Status::IterationLimit:
      case Status::Unknown:
      case Status::NumericalError:
        r.status = Status::Interrupted;
        break;
      default:
        break;
    }
  }
  // MILP_ANSWER_EXACT (T-0665; 3 by default since T-0670): the returned point measured error-free against the model as
  // read, last, so that nothing after it changes the point, and after the interrupt's status (an interrupted solve
  // stays INTERRUPTED if its point holds; a refused one is NUMERIC, as at a limit: T-1280). The caller's solve only, not
  // the solves made inside it. Nothing at 0.
  if (depth.top()) {
    answer_exact_report(model, params, r);
    gap_report(model, params, r);  // after it: only an answer still called OPTIMAL claims the gap (T-0707)
  }
  return r;
}

}  // namespace milp
