#include "milp/solver/solver.hpp"
#include "milp/solver/multiobj.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

#include "milp/conic/relaxation.hpp"
#include "milp/conic/socp.hpp"
#include "milp/core/heap_count.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/cuts/cut_frac.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/heuristics/fpr.hpp"
#include "milp/heuristics/lattice.hpp"
#include "milp/heuristics/lmip.hpp"
#include "milp/heuristics/pack_repair.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/io/solution.hpp"
#include "milp/lp/recession.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/fixed_sides.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/qp/miqp.hpp"
#include "milp/qp/qp.hpp"
#include "milp/qp/qp_presolve.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/orbitope.hpp"
#include "milp/search/sst.hpp"
#include "milp/search/symmetry.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/col_unit.hpp"
#include "milp/solver/gap_check.hpp"
#include "milp/solver/duals.hpp"
#include "milp/solver/exact_cover.hpp"
#include "milp/solver/obj_shift.hpp"
#include "milp/solver/postsolve.hpp"
#include "milp/solver/quad_answer.hpp"
#include "milp/solver/quad_point.hpp"
#include "milp/solver/quad_presolve.hpp"
#include "milp/solver/reformulate.hpp"
#include "milp/solver/soft_grid.hpp"
#include "milp/solver/square_terms.hpp"
#include "milp/solver/start.hpp"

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

// refused_resolve_counts (resolve_beside_refused): RefusedResolveCounts' fields, process-wide.
struct RefusedResolveTally {
  std::atomic<long long> resolves{0}, optimal{0}, optimal_misses{0}, verdict{0}, bound{0}, limit{0}, numeric{0},
      returned{0};
};
RefusedResolveTally g_refused_resolves;
}  // namespace

RestartKeepIncCounts restart_keep_inc_counts() { return {g_restart_worse.load(), g_restart_kept.load()}; }

RefusedResolveCounts refused_resolve_counts() {
  const RefusedResolveTally& n = g_refused_resolves;
  return {n.resolves.load(), n.optimal.load(), n.optimal_misses.load(), n.verdict.load(),
          n.bound.load(),    n.limit.load(),   n.numeric.load(),        n.returned.load()};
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

// Branch-and-bound, optionally as a race of differently seeded searches that
// share incumbents; the first search to finish stops the others.
MipResult search(const MipProblem& q, const SolverParams& params, const Logger& log, const Timer& timer,
                 const SearchOptions& opts) {
  const int threads = params.threads > 0 ? params.threads : static_cast<int>(std::thread::hardware_concurrency());
  const int K = std::min(params.racing, std::max(1, threads));
  if (K <= 1 || params.deterministic) return branch_and_bound(q, params, log, timer, opts);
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
      ok.feasibility_jump = opts.feasibility_jump && k == 0;
      if (k > 0) ok.candidate.clear();  // offered once; the others get it as a shared incumbent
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
// The search ends there at once: without its root LP it can use up the time limit (unbdroot 6812003 #9556).
int numeric_resolve_mode() {
  const char* v = std::getenv("MILP_NUMERIC_RESOLVE");
  return v && *v ? std::atoi(v) : 2;
}

MipResult resolve_numeric(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                          SearchOptions o, MipResult first) {
  const int mode = numeric_resolve_mode();
  if (mode <= 0 || (mode == 2 && !first.refused_root_ray)) {
    log.log(2, "The presolved search ended NUMERIC (no re-solve; MILP_NUMERIC_RESOLVE=1 makes one)\n");
    return first;
  }
  if (interrupted()) return first;
  MipResult d;  // the presolved search, discarded for the re-solve (as solve_presolved's discard)
  d.discarded = true;
  d.nodes = first.nodes;
  d.lp_iterations = first.lp_iterations;
  if (first.has_solution) d.resolve_start = start_of(p, timer, params.time_limit, first.x);
  if (const Status limit = limit_reached(params, timer, o, first.nodes); limit != Status::Unknown) {
    log.log(1, "The presolved search ended NUMERIC (MILP_NUMERIC_RESOLVE): no re-solve without presolve, %s reached\n",
            to_string(limit));
    return first;
  }
  char point[64] = "no point";
  if (first.has_solution) std::snprintf(point, sizeof point, "objective %.12g", p.display_sense * first.objective);
  log.log(1, "The presolved search ended NUMERIC (MILP_NUMERIC_RESOLVE), %s%s; re-solving without presolve with what is "
          "left of the limits (%s)\n", point,
          !first.has_solution ? "" : d.resolve_start.empty() ? " (its rounded point misses the model: no start)" : " (the start)",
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

// Symmetry-breaking rows (search/sst.hpp) for the presolved problem q: detection, then SST rows
// and fixings for the generators not handled by packing orbitopes in the search. Returns false
// (and leaves *out alone) if nothing was added. Off with --symmetry off, MILP_NO_SYMMETRY=1 or
// MILP_SST=0. MILP_SST=1 (default): leaders with conflicts in their orbit only; 2: any orbit.
// MILP_SST_ROWS=0 keeps only the fixings; MILP_SST_MIN_FIX (default 0.1): minimum share of the
// columns fixed for the reductions to be used.
bool symmetry_rows(const MipProblem& q, const SolverParams& params, const Timer& timer, const Logger& log,
                   const SearchOptions& opts, MipProblem* out) {
  const int mode = [] {
    const char* v = std::getenv("MILP_SST");
    return v ? std::atoi(v) : 1;
  }();
  if (mode <= 0 || !params.symmetry || opts.sst_done || !opts.sub_mip_heuristics || !q.implications.empty() ||
      q.nonlinear() ||
      std::getenv("MILP_NO_SYMMETRY") != nullptr) {
    return false;
  }
  if (std::find(q.is_int.begin(), q.is_int.end(), 1) == q.is_int.end()) return false;
  const double t0 = timer.elapsed();
  SymmetryOptions so;
  // Deterministic mode: the work limit only (a binding time cap would be timing dependent).
  const double rem = std::max(0.0, params.time_limit - t0);
  so.time_limit = params.deterministic ? rem : std::max(1.0, 0.03 * rem);
  const Symmetry sym = detect_symmetry(q, so);
  if (sym.empty()) return false;
  std::vector<char> used;
  if (std::getenv("MILP_NO_ORBITOPE") == nullptr) detect_packing_orbitopes(q, sym, &used, orbitope_full());
  SstOptions sst;
  sst.mode = mode;
  sst.seed = params.seed;
  const bool rows = [] {
    const char* v = std::getenv("MILP_SST_ROWS");
    return v ? std::atoi(v) != 0 : true;
  }();
  sst.rows = rows;
  SstResult r = sst_reductions(q, sym, used, sst);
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
  // proof in 60-120 s (280-410k nodes). By default on zero-objective problems only: on 10 core models
  // they take symmetry away from orbital branching as the integer SST rows did (neos-3381206-awhea
  // 97 leaders / 5029 rows, 1.9 s -> TL; neos-2978193-inde 17 -> 50 s; neos-4738912-atrato 45 -> 93 s;
  // n5-3, neos-1171448, neos5, seymour1, neos-827175 within +-15%; 1 seed, 120 s, 4 threads).
  // MILP_SST_CONT=1: all problems, 0: off.
  const int cont_mode = [] {
    const char* v = std::getenv("MILP_SST_CONT");
    return v ? std::atoi(v) : -1;
  }();
  bool zero_obj = true;
  for (Index j = 0; j < q.num_cols() && zero_obj; ++j) zero_obj = q.cost[j] == 0.0;
  const bool cont = cont_mode > 0 || (cont_mode < 0 && zero_obj);
  if (!use && cont) {
    SstOptions s3 = sst;
    s3.mode = 3;
    s3.rows = true;
    r = sst_reductions(q, sym, used, s3);
    use = !r.rows.empty();
  }
  if (!use) return false;
  *out = apply_sst(q, r);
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
//  - In-tree restarts: at most MILP_MAX_TREE_RESTARTS (1) (rule in branch_and_bound.cpp).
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

bool solve_presolved(const MipProblem& p, const SolverParams& params, const Logger& log, const Timer& timer,
                     MipResult* out, const SearchOptions& opts = {}, MatrixLoan loan = {}) {
  const long long work0 = work::now();  // MipResult::presolved_work, presolved_time
  const double time0 = timer.elapsed();
  const RestartRule rule = RestartRule::from_env();
  Presolver pre;
  PresolveOptions popt = PresolveOptions::from_env();
  popt.threads = params.threads > 0 ? params.threads : static_cast<int>(std::thread::hardware_concurrency());
  const PresolveStatus ps = pre.run(p, popt, log);
  const PresolveStats& st = pre.stats();
  log.log(1, "Presolve: %d rows, %d cols, %d nnz -> %d rows, %d cols, %d nnz (%.2fs)\n", st.rows_before,
          st.cols_before, st.nnz_before, st.rows_after, st.cols_after, st.nnz_after, st.time);
  // This presolve, for MipResult::presolve: the outermost call sets it last (restarts and the
  // symmetry-breaking rows presolve again in nested calls), so it is the first presolve's.
  PresolveSummary summary;
  summary.ran = true;
  summary.rows_before = st.rows_before, summary.cols_before = st.cols_before, summary.nnz_before = st.nnz_before;
  summary.rows = st.rows_after, summary.cols = st.cols_after, summary.nnz = st.nnz_after;
  summary.time = st.time;
  if (ps == PresolveStatus::Infeasible) {
    log.log(1, "Presolve: problem is infeasible\n");
    out->status = Status::Infeasible;
    out->bound = kInf;
    out->presolve = summary;
    return true;
  }
  // Unbounded-or-infeasible: let the full search classify it precisely.
  if (ps == PresolveStatus::Unbounded) {
    log.log(1, "Presolve: problem is unbounded or infeasible\n");
    out->presolve = summary;
    return false;
  }
  const MipProblem& q = pre.reduced();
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
  if (q_check && loan.out) {
    auto mu = std::make_shared<std::mutex>();
    q_check = [check = std::move(q_check), &loan, &log, &timer, mu](const std::vector<double>& x) {
      {
        std::lock_guard<std::mutex> lk(*mu);
        if (loan.out) {
          loan.give_back();
          log.log(1, "Model matrix taken back from its loan for the check of a refused point (MILP_INT_SLACK_ORIG): "
                  "%lld nonzeros, %.2fs\n", static_cast<long long>(loan.source->nnz()), timer.elapsed());
        }
      }
      return check(x);
    };
  }
  // MILP_SOFT_GRID (T-0734): opts.soft_grid in q's columns. q has p's optimal value (a presolve keeps one of p's optima,
  // a restart's also every point below the cutoff it was made with), so the certificate stays as it is.
  SoftGridHook q_grid = opts.soft_grid;
  if (q_grid) {
    q_grid.check = [&pre, outer = opts.soft_grid.check](const std::vector<double>& x) { return outer(pre.postsolve(x)); };
  }
  std::vector<double> q_start;  // opts.start in q's columns
  double q_start_obj = kInf;    // its objective before the crush (SearchOptions::start_objective)
  if (q.num_cols() == 0) {
    // Everything was removed; remaining rows (if any) have no columns.
    for (Index i = 0; i < q.num_rows(); ++i) {
      if (q.row_lb[i] > params.tol.primal_feas || q.row_ub[i] < -params.tol.primal_feas) {
        out->status = Status::Infeasible;
        out->bound = kInf;
        return true;
      }
    }
    mr.status = Status::Optimal;
    mr.has_solution = true;
    mr.objective = mr.bound = mr.root_bound = q.offset;
  } else {
    SearchOptions o = opts;
    if (opts.on_incumbent) {
      // Incumbents of q are reported in p's columns.
      o.on_incumbent = [&pre, outer = opts.on_incumbent](const std::vector<double>& x, double bound) {
        outer(pre.postsolve(x), bound);
      };
    }
    q_hook = o.on_incumbent;
    o.refused_check = q_check;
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
    }
    if (!o.pc_init.empty()) o.pc_init = o.pc_init.mapped(pre.col_map());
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
    if (symmetry_rows(q, params, timer, log, opts, &qs)) {
      // Solved as a presolved problem of its own (presolve uses the fixings and new rows); its
      // restarts happen inside, and its columns are q's.
      o.sst_done = true;
      if (!o.debug_point.empty() && qs.max_violation(o.debug_point) > 1e-6) {
        log.log(0, "DEBUG-SOL: the debug point is cut off by the symmetry-breaking rows (violation %.3g)\n",
                qs.max_violation(o.debug_point));
        o.debug_point.clear();
      }
      if (!solve_presolved(qs, params, log, timer, &mr, o)) {
        o.candidate.clear();  // not again
        mr = solve_without_presolve(qs, params, log, timer, o, mr, true);
      }
    } else {
      o.sst_done = true;
      mr = search(q, params, log, timer, o);
    }
  }
  if (mr.restart) {
    // Root restart: tightened bounds + root cuts, presolved again; the
    // incumbent found so far is the cutoff and the fallback answer.
    const double t_restart = timer.elapsed();
    MipProblem q2 = q;
    q2.col_lb = mr.restart_lb;
    q2.col_ub = mr.restart_ub;
    if (mr.has_solution) {
      // Keep the incumbent feasible (the fixings only matter for better points) so the
      // restarted search can start from it (RINS, guided dives, local branching).
      for (Index j = 0; j < q.num_cols(); ++j) {
        q2.col_lb[j] = std::min(q2.col_lb[j], mr.x[j]);
        q2.col_ub[j] = std::max(q2.col_ub[j], mr.x[j]);
      }
    }
    const Index m0 = q.num_rows(), extra = static_cast<Index>(mr.cut_lb.size());
    if (extra > 0) {
      std::vector<Index> J, I;
      std::vector<double> V;
      for (Index j = 0; j < q.num_cols(); ++j)
        for (Index k = q.A.begin(j); k < q.A.end(j); ++k) J.push_back(j), I.push_back(q.A.index[k]), V.push_back(q.A.value[k]);
      for (Index r = 0; r < extra; ++r)
        for (Index k = mr.cut_start[r]; k < mr.cut_start[r + 1]; ++k)
          J.push_back(mr.cut_index[k]), I.push_back(m0 + r), V.push_back(mr.cut_value[k]);
      q2.A = SparseMatrix::from_triplets(q.num_cols(), m0 + extra, J, I, V);
      q2.row_lb.insert(q2.row_lb.end(), mr.cut_lb.begin(), mr.cut_lb.end());
      q2.row_ub.insert(q2.row_ub.end(), mr.cut_ub.begin(), mr.cut_ub.end());
    }
    SearchOptions o2 = opts;
    o2.on_incumbent = q_hook;  // q2 has q's columns
    o2.refused_check = q_check;
    o2.soft_grid = q_grid;
    o2.sst_done = true;  // symmetry-breaking rows only before the first search
    o2.candidate.clear();  // offered to the first search only (and in p's columns here)
    // Root and in-tree restarts are counted separately (MILP_MAX_RESTARTS / MILP_MAX_TREE_RESTARTS).
    // The estimation-driven tree restart: once per solve, apart from the fixing-driven ones.
    o2.restarts_done = opts.restarts_done + (mr.tree_restart ? 0 : 1);
    o2.tree_restarts_done = opts.tree_restarts_done + (mr.tree_restart ? 1 : 0);
    o2.est_restarts_done = opts.est_restarts_done + (mr.est_restart ? 1 : 0);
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
    o2.start_objective = mr.has_solution ? q.objective(mr.x) : q_start_obj;
    o2.debug_point = mr.debug_point;
    o2.feasibility_jump = false;  // it already ran
    // After a restart from a quick root (set packing/covering: a few hundred LP iterations on a few hundred rows), a second
    // zero-half loop mostly costs time (setpack/setcover medium 0.1 -> 0.2 s); MILP_RESTART_ZEROHALF=1 keeps it.
    static const bool restart_zh = std::getenv("MILP_RESTART_ZEROHALF") != nullptr;
    o2.no_zerohalf = !restart_zh && mr.root_lp_work < 1e6;
    o2.root_lns = !mr.root_lns_ran || mr.root_lns_improved;
    MipResult mr2;
    if (!solve_presolved(q2, params, log, timer, &mr2, o2)) mr2 = solve_without_presolve(q2, params, log, timer, o2, mr2, true);
    mr2.nodes += mr.nodes;
    mr2.lp_iterations += mr.lp_iterations;
    mr2.root_bound = mr.root_bound;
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
    mr = std::move(mr2);
  }
  loan.give_back();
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
  if (refused_point_holds(p, pre, params, timer, log, mr, &mr.fallback, &kept)) {
    // MILP_INT_SLACK=1: the reduced problem lost a point of p; its bound and verdict do not hold for p. Its incumbent
    // is still a point of p, if it holds p's rows once postsolved.
    discard(mr.has_solution ? postsolved_start(p, pre, timer, params.time_limit, mr.x) : std::vector<double>{});
    out->bound = -kInf;
    return false;
  }
  // Handed on in p's columns (a restart or the symmetry-breaking rows solve p as a presolved problem of its own).
  if (!mr.refused_x.empty()) mr.refused_x = pre.postsolve(mr.refused_x);
  if (!mr.polish_x.empty()) mr.polish_x = pre.postsolve(mr.polish_x);  // the same (T-0358, solve_plain)
  if (!postsolve_result(p, pre, params, timer, log, &mr, &kept)) {
    discard(std::move(mr.resolve_start));  // a polished point of p, if any
    out->bound = proven_bound(mr);  // still a valid bound for the caller's re-solve
    return false;
  }
  // MILP_INT_SLACK_ORIG=1, the problem before the first presolve: a point refused_check took has its integers
  // integral only within the tolerance; they are rounded here (the check found the rounded point holds).
  if (q_check && !opts.refused_check) round_postsolved(p, params, timer, log, &mr);
  *out = std::move(mr);
  out->presolve = summary;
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

// Presolve tooling (no search): MILP_PRESOLVE_ONLY=1 just presolves; MILP_PRESOLVE_DUMP=<file.mps> writes the
// reduced problem; MILP_PRESOLVE_CHECK=<file.sol> postsolves a solution of that dump and reports its violation
// and objective; MILP_PRESOLVE_ONLY=symmetry also reports symmetry detection. Returns false if no such variable is set.
// p's columns are the model's moved by `shift`, then scaled by `units`.
bool presolve_tool(const Model& model, const MipProblem& p, const ObjectiveShift& shift, const ColumnUnits& units,
                   const Logger& log, SolveResult* r) {
  const char* only = std::getenv("MILP_PRESOLVE_ONLY");
  const char* dump = std::getenv("MILP_PRESOLVE_DUMP");
  const char* check = std::getenv("MILP_PRESOLVE_CHECK");
  if (!only && !dump && !check) return false;
  Presolver pre;
  const PresolveStatus ps = pre.run(p, PresolveOptions::from_env(), log);
  const PresolveStats& st = pre.stats();
  log.log(1, "Presolve: %d rows, %d cols, %d nnz -> %d rows, %d cols, %d nnz (%.2fs)\n", st.rows_before,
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
  const bool keep_names = std::getenv("MILP_PRESOLVE_NAMES") != nullptr;  // original column names in the dump
  const Model red = keep_names ? reduced_model(pre.reduced(), &model.col_names, &pre.col_map()) : reduced_model(pre.reduced());
  if (dump) write_mps(red, dump);
  if (check) {
    std::vector<double> xr = read_solution(check, red);
    for (double& v : xr) {
      if (v != v) v = 0.0;
    }
    std::vector<double> x = pre.postsolve(xr);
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

 private:
  const double sense_;
  std::mutex mu_;
  double best_ = kInf;
  std::vector<IncumbentEvent> events_;
};

// LP duals of a pure LP (the solution is optimal) or the fixed-MIP duals of a MILP
// (SolverParams::duals >= 2), in the model's sense, with the basis they come from (solver/duals.hpp).
// p is the model's problem scaled by `units` (a basis and the rows' duals are the same in both).
void add_duals(const MipProblem& p, const ColumnUnits& units, const SolverParams& params, const Timer& timer,
               const Logger& log, SolveResult& r) {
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
  const LpDualResult d = recover_lp_duals(p, lb, ub, x, std::max(1.0, params.time_limit - t0));
  log.log(1, "Duals%s: %s, %lld simplex iterations (%.2fs)\n", mip ? " (integers fixed)" : "",
          d.ok ? "recovered" : "failed", d.iterations, timer.elapsed() - t0);
  if (!d.ok) return;
  // The basis the duals come from must reproduce the solution's objective (an LP: the same optimum;
  // fixed-MIP: the incumbent is feasible for the fixed LP, so its optimum is no worse). Otherwise
  // the recovery went wrong (numerics, a point that is not optimal) and the duals would be stale.
  const double obj = p.objective(x);
  const DualObjectiveCheck check = check_dual_objective(d.objective, obj, mip);
  if (check == DualObjectiveCheck::Mismatch) {
    log.log(1, "Duals: dropped (their basis has objective %.10g, the solution %.10g)\n", p.display_sense * d.objective,
            p.display_sense * obj);
    return;
  }
  if (check == DualObjectiveCheck::BetterThanSolution) {
    log.log(1, "Duals: the fixed LP's optimum %.10g is better than the incumbent's %.10g (its continuous part is not "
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

// MILP_PACK_REPAIR (T-0731, off): the constructor of heuristics/pack_repair.hpp on the model as read, within the limits
// of the solve (work_stop: SearchOptions::work_stop, -1 without one). Its work goes on this thread's count, also where
// the model is not of its form (the scan, at most a few times the model's entries).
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

// MILP_SOFT_GRID (T-0734): the model's certificate for this solve, null with the switch off or a model without one (the
// reason is logged). The scan's entries count as work.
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
    log.log(1, "Soft grid (MILP_SOFT_GRID=%d): no certificate: %s; %lld columns, rows and entries looked at in %.1f us\n",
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
// (MILP_COL_UNIT=2 scales m before its reformulation instead, see solve_logical; a product's columns stay out there too).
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

// MILP_COL_UNIT=2: the LP optimum of p with its integer columns at the rounded values of x; empty if there is none. The
// search takes a point that uses the row tolerance up, or an integer 2e-8 off where a big-M of 50 makes it a row's 1e-6.
// Such a point misses its rows once a column goes to its bound, and this one has room for that.
std::vector<double> fixed_integers_point(MipProblem p, const std::vector<double>& x, const SolverParams& params,
                                         const Timer& timer, long long heap_base) {
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) p.col_lb[j] = p.col_ub[j] = std::min(std::max(std::round(x[j]), p.col_lb[j]), p.col_ub[j]);
  }
  SolverParams one = params;
  one.time_limit = std::max(params.time_limit, timer.elapsed() + 1.0);  // the limit may be what ended the search
  one.node_limit = -1;
  SearchOptions opts;
  opts.heap_base = heap_base;
  MipResult r = branch_and_bound(p, one, Logger(0), timer, opts);
  return r.has_solution ? std::move(r.x) : std::vector<double>{};
}

// MILP_COL_UNIT=2: may a repaired point, worse by this much than the one that the search ended with, take its place? What
// the tolerance was worth is 1e-6 times the rows' duals; farther from the bound OPTIMAL would not hold.
bool repair_holds(double worse, double objective, Status status) {
  return worse <= 1e-6 * std::max(1.0, std::abs(objective)) || (is_finite(worse) && status != Status::Optimal);
}

// MILP_COL_UNIT=2: r, the answer of the solve again without the scaling, claims no better bound than the scaled search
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

// Solves a plain MILP; `implications` (logical constraints without a big-M form) go into the
// searched problem, and presolve is skipped when there are any. source: the model that `model` reformulates (its first
// columns are the source's), or null. allow_shift = false: without MILP_OBJ_SHIFT; allow_units: the same for MILP_COL_UNIT;
// allow_fold: without the fold of MILP_FIXED_SIDE_EXACT (presolve's part of the switch stays). source_units: the units
// that the source's columns were brought to before the reformulation (MILP_COL_UNIT=2), or null. The start and the result
// are in them; the points of the incumbent callback and the debug point are the user's. grid: MILP_SOFT_GRID's certificate
// of the model, or null. own_solve: the caller's model itself, for the first time (not a relaxation, a stage or a re-solve).
SolveResult solve_plain(const Model& model, const std::vector<Implication>& implications, const SolverParams& params_in,
                        const std::vector<double>& start, const Timer& timer, const Logger& log,
                        IncumbentReporter* reporter, IncumbentTracer* tracer, bool allow_duals,
                        const Model* source = nullptr, bool allow_shift = true, bool allow_units = true,
                        bool allow_fold = true, const ColumnUnits* source_units = nullptr,
                        const std::shared_ptr<SoftGridUse>& grid = nullptr, bool own_solve = false) {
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
    log.log(1, "Presolve: skipped (%zu logical implications)\n", implications.size());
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
  MipResult mr;
  SearchOptions opts;
  opts.allow_restart = true;
  opts.allow_tree_restart = true;
  opts.allow_est_restart = true;
  opts.heap_base = heap_base;
  opts.fold_fixed = allow_fold;
  // SolverParams::work_limit (deterministic mode): the searches stop at this thread's work count (the searches run on
  // it in deterministic mode; restarts copy the options, sub-MIPs do not).
  if (params.deterministic && params.work_limit >= 0.0) {
    opts.work_stop = work_start + static_cast<long long>(std::min(params.work_limit, 4e18));
  }
  // MILP_PACK_REPAIR: once per solve, without a user start. Before the presolve tool, so that MILP_PRESOLVE_ONLY
  // counts the models it knows. Shifted, folded or scaled, p is not the model; a packing model has nothing to shift or
  // to scale.
  if (own_solve && start.empty() && !shift.active() && !fold.active() && !units.active() && pack_repair_mode() > 0) {
    PackRepairReport pack = run_pack_repair(p, params, opts.work_stop, timer, log);
    opts.candidate = std::move(pack.x);
    opts.candidate_objective = pack.objective;
  }
  if (params.presolve && presolve_tool(model, p, shift, units, log, &r)) return r;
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
    if (!opts.debug_point.empty()) {
      if (source_units) source_units->to_scaled(opts.debug_point);
      shift.to_shifted(opts.debug_point);
      units.to_scaled(opts.debug_point, p);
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
    StartOutcome so = prepare_start(p, given, params, timer);
    log.log(1, "%s\n", so.message.c_str());
    start_x = std::move(so.x);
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
    plain.on_incumbent = opts.on_incumbent;
    plain.on_trace = opts.on_trace;
    plain.work_stop = opts.work_stop;
    plain.heap_base = opts.heap_base;
    plain.soft_grid = opts.soft_grid;  // the same problem, in the model's columns
    plain.fold_fixed = opts.fold_fixed;
    if (!params.presolve) {  // else the presolved search had it
      plain.candidate = opts.candidate;
      plain.candidate_objective = opts.candidate_objective;
    }
    return plain;
  };
  if (!params.presolve || !solve_presolved(p, params, log, timer, &mr, opts, loan)) {
    // A failed presolved solve may still leave a valid bound (postsolve failure).
    const double presolved_bound = params.presolve && is_finite(mr.bound) ? mr.bound : -kInf;
    const PresolveSummary presolved = mr.presolve;  // a presolve that gave up still ran
    mr = solve_without_presolve(p, params, log, timer, plain_options(), mr, false);
    mr.presolve = presolved;
    if (!(mr.has_solution && presolved_bound > mr.objective)) raise_bound(mr, presolved_bound);
  } else if (mr.status == Status::NumericalError) {
    mr = resolve_numeric(p, params, log, timer, plain_options(), std::move(mr));
  } else if (mr.polish_refused > 0.0) {
    mr = resolve_polish_refusal(p, params, log, timer, plain_options(), std::move(mr));
  }
  if (!start_x.empty()) {
    // The start is feasible; the search may have lost it (presolve reductions can cut it off, and its
    // objective then only served as a cutoff). Nothing better found means it is the answer.
    double so = p.objective(start_x);
    // MILP_INC_BELOW_BOUND (T-0419): a start below the proven bound is checked as the search checks its points. Only
    // tolerance-feasible, it lowered the answer and the bound beyond the optimum (T-0399's slack 1077002 #3871:
    // -0.00558, the optimum 0); the search's answer and bound stand then. Without an answer of the search the start
    // stays: its bound may come from the start's own cutoff.
    bool holds = true;
    if (mr.has_solution && so < mr.objective) {
      const double given = so;
      holds = below_bound_point_holds(p, params, log, timer, mr.bound, start_x, so);
      if (!holds) {
        log.log(1, "Start solution: objective %.10g is within the tolerance but below the proven bound %.10g; the "
                "search's answer %.10g stands (MILP_INC_BELOW_BOUND)\n", p.display_sense * given,
                p.display_sense * mr.bound, p.display_sense * mr.objective);
      }
    }
    if (holds && (!mr.has_solution || so < mr.objective)) {
      mr.has_solution = true;
      mr.objective = so;
      mr.x = start_x;
      if (mr.status == Status::Infeasible) {
        mr.status = Status::Optimal;
        mr.bound = so;
      } else if (mr.status == Status::InfeasibleOrUnbounded) {
        mr.status = Status::Unbounded;
      }
    }
    if (mr.status != Status::Unbounded) mr.bound = std::min(mr.bound, mr.objective);
  }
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
                                    tracer, allow_duals, source, allow_shift, false, allow_fold, source_units, grid);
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
                                  source, allow_shift, allow_units, false, source_units, grid);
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
                           false, allow_units, true, source_units, grid);
      }
      // Rounded, the point may be better than the optimum the search proved (by up to half an ulp of its largest
      // term); the Bound does not exclude it.
      const double z = model.reported_objective(0, mr.x, model.objective_value(mr.x));
      mr.bound = std::min(mr.bound, sense * z);
    }
  }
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
    add_duals(p, units, params, timer, log, r);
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

// squares false: never by solve_square_milp, which solves its own continuous relaxation here (T-0742).
SolveResult solve_quadratic(const Model& model, const SolverParams& params, const std::vector<double>& start,
                            const Timer& timer, const Logger& log, IncumbentTracer* tracer, bool squares = true);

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
  if (H > 1e-12 * std::max(1.0, std::abs(side))) return false;  // sum of squares <= (rhs)^2 + H, H > 0: not convex
  q.cone = true;
  q.cone_a = std::move(a);
  q.cone_b = std::move(b);
  q.cone_h = std::move(h);
  q.cone_h0 = h0;
  q.cone_gamma = std::max(0.0, -H);
  return true;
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
struct BinaryProducts {
  const Model& m;
  bool with_bounded;
  bool fixed(Index j) const { return m.col_lb[j] == m.col_ub[j]; }
  bool binary(Index j) const {
    return (m.col_type[j] == VarType::Integer || m.col_type[j] == VarType::Binary) && m.col_lb[j] >= 0.0 &&
           m.col_ub[j] <= 1.0;
  }
  bool bounded(Index j) const { return with_bounded && is_finite(m.col_lb[j]) && is_finite(m.col_ub[j]); }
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
  log.log(1, "Products of binaries: %d quadratic rows%s linearized exactly (%zu product columns)\n",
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

SolveResult solve_oa_core(const Model& model, const SolverParams& params_in, const std::vector<double>& start,
                          const Timer& timer, const Logger& log, IncumbentTracer* tracer,
                          const std::vector<Bilinear>* products = nullptr,
                          const std::vector<MipProblem::LiftedRow>* lifted = nullptr);

// A model found not convex: an error, unless spatial branch-and-bound takes it from there (solve_model sets the flag
// for the calling thread; the reason then goes to the debug log only).
thread_local bool t_spatial_next = false;
thread_local int t_spatial_fix_depth = 0;  // inside solve_spatial's fix-and-solve heuristic: no nesting
void log_nonconvex(const Logger& log, const std::string& msg) {
  if (t_spatial_next) log.log(2, "Not convex: %s\n", msg.c_str());
  else log.log(1, "ERROR: %s\n", msg.c_str());
}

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
  for (Index i = 0; i < m; ++i) {
    if (!quad[i]) continue;
    slot[i] = static_cast<Index>(rows.size());
    QuadRow q;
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
    if (cv.convex) continue;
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
// onto the quadratic rows where it misses them (MILP_QC_POINT, off by default; quad_point.hpp).
SolveResult solve_oa(const Model& model, const SolverParams& params, const std::vector<double>& start, const Timer& timer,
                     const Logger& log, IncumbentTracer* tracer) {
  SolveResult r = solve_oa_search(model, params, start, timer, log, tracer);
  settle_quad_point(model, params, r, timer, log);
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

SolveResult solve_oa_core(const Model& model, const SolverParams& params_in, const std::vector<double>& start,
                          const Timer& timer, const Logger& log, IncumbentTracer* tracer,
                          const std::vector<Bilinear>* products, const std::vector<MipProblem::LiftedRow>* lifted) {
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
    if (!cv.convex) return nonconvex(cv.message);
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
  // The continuous relaxation by the conic interior-point method (conic/socp.hpp, MILP_CONIC=0: off): it solves a
  // continuous model outright (the outer approximation stays the fallback); with integers, its point gives tangents.
  std::vector<double> relax_x, round_start;
  {
    bool any_int = false;
    for (Index j = 0; j < p.num_cols(); ++j) any_int = any_int || p.is_int[j];
    const char* env = std::getenv("MILP_CONIC");
    ConicProblem cp;
    std::string why;
    ConicMap cmap;
    // (Not with products: the relaxation's point says nothing about them, and its verdicts are for the search.)
    const bool built = !products && !(env && *env == '0') && conic_relaxation(p, cp, &why, &cmap);
    if (!built && !why.empty()) log.log(1, "Conic relaxation skipped: %s\n", why.c_str());
    if (built) {
      ConicOptions co;
      co.log = &log;
      // With integers the relaxation only seeds the search: at most a fifth of the time left.
      const double left = std::max(0.0, params_in.time_limit - timer.elapsed());
      co.time_limit = any_int ? 0.2 * left : left;
      co.threads = params_in.threads > 0 ? params_in.threads : 1;
      const ConicResult cr = solve_conic(cp, co);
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
          const double viol = model.violation(x).max();
          if (viol <= 1e-6) {
            r.status = Status::Optimal;
            r.has_solution = true;
            r.x = std::move(x);
            r.objective = model.objective_value(r.x);
            const double bound = sense * std::min(cr.dobj, cr.pobj);  // minimization sense inside
            r.bound = sense > 0 ? std::min(bound, r.objective) : std::max(bound, r.objective);
            // Duals from the conic ones (ConicMap): rows -sign * (y or z); a quadratic row's multiplier (z0 + z1) / 2
            // of its rotated cone, a cone row's z0 / (2 (h x + h0)); the user's sense; reduced costs from the
            // Lagrangian's gradient d = c + Q x - A'y - sum_q y_q grad q(x).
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
                }
                if (quad_row[cmap.cone_quad[c]] >= 0) y[quad_row[cmap.cone_quad[c]]] = -cmap.cone_dir[c] * lambda;
                off += cp.cones[c];
              }
              for (double& v : y) v *= sense;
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
              r.row_dual = std::move(y);
              r.reduced_cost = std::move(d);
              r.has_duals = true;
            }
            r.stats.time = timer.elapsed();
            return r;
          }
          log.log(1, "  conic solution violates the model by %.2e: outer approximation from its point\n", viol);
        } else if (cr.status == ConicStatus::PrimalInfeasible) {
          r.status = Status::Infeasible;
          r.bound = sense * kInf;
          r.stats.time = timer.elapsed();
          return r;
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
  log.log(1, "Quadratic constraints: %zu convex rows (%zu second-order cones) by outer approximation (gradient cuts)%s; "
          "presolve, symmetry handling and restarts off\n", p.quad_rows.size() - (model.has_quadratic() ? 1 : 0), cones,
          model.has_quadratic() ? ", the objective by its epigraph" : "");
  SolverParams params = params_in;
  params.symmetry = false;
  SearchOptions opts;
  opts.allow_restart = false;
  opts.allow_tree_restart = false;
  opts.allow_est_restart = false;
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
  const MipResult mr = branch_and_bound(p, params, log, timer, opts);
  r.status = mr.status;
  r.has_solution = mr.has_solution;
  if (mr.has_solution) {
    r.x.assign(mr.x.begin(), mr.x.begin() + n);
    r.objective = model.objective_value(r.x);
  }
  r.bound = sense * mr.bound;
  if (p.exact_epigraph()) {
    r.oa_exact = true;
    if (r.has_solution) r.objective = model.exact_objective_value(0, r.x);
    // Before a caller acts on the status: the race stops its other arm on an OPTIMAL.
    refuse_open_gap(model, params_in, r, log);
  }
  r.stats.nodes = mr.nodes;
  r.stats.lp_iterations = mr.lp_iterations;
  r.stats.root_bound = sense * mr.root_bound;
  r.stats.time = timer.elapsed();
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
      obj_bad = !check_convexity(Q).convex;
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
  // A solution against the model as given: no answer rather than a wrong one.
  auto verify = [&](SolveResult& r) {
    const double worst = rel_violation(r.x);
    r.objective = model.objective_value(r.x);
    // MILP_INC_FINITE (T-0203): nor a value beyond 1e30 or an objective not finite (a point on an improving ray, e.g.
    // at DBL_MAX: no optimum). The objective's magnitude is the search's test (it knows the direction and the bounds).
    if (incumbent_finite_check() && beyond_incumbent_limits(r.x, r.objective, false)) {
      log.log(1, "ERROR: the solution's objective %.10g or a value is beyond %.0e (MILP_INC_FINITE); discarded\n",
              r.objective, kIncumbentLimit);
      r.has_solution = false;
      r.x.clear();
      r.status = Status::NumericalError;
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
  // A factor still without a finite bound: the bound from the convex part of the model (its linear and convex
  // quadratic rows, integers relaxed), by minimizing and maximizing the column there. A circle x^2 + y^2 <= 4
  // bounds x and y, and no linear row says so. At most 200 columns and a tenth of the time limit.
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
    if (!open.empty() && open.size() <= 200) {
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
      size_t found = 0;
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
      if (found > 0) log.log(1, "  %zu bounds of unbounded factors from the convex part of the model\n", found);
    }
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
      const double ri = bounded(j) ? range(i) : -1.0, rj = bounded(i) ? range(j) : -1.0;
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
          verify(r);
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
  log.log(1, "Nonconvex quadratic model: spatial branch-and-bound on %zu products (%zu squares) of %s%zu rows\n",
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
  std::vector<double> found;
  static const bool kFix = [] { const char* e = std::getenv("MILP_SPATIAL_FIX"); return !(e && e[0] == '0'); }();
  if (kFix && t_spatial_fix_depth == 0 && static_cast<Index>(start.size()) != n) {
    ++t_spatial_fix_depth;
    const double t0 = timer.elapsed();
    const double budget = t0 + 0.2 * std::max(0.0, params.time_limit - t0);
    SolverParams hp = params;
    hp.verbosity = 0;
    std::vector<double> point;
    {
      Model R = L;
      for (VarType& t : R.col_type) t = VarType::Continuous;
      hp.time_limit = 0.25 * (budget - t0);
      const SolveResult rr = solve(R, hp);
      if (rr.has_solution) point.assign(rr.x.begin(), rr.x.begin() + n);
    }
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
      SolveResult fr = solve(F, hp);
      if (std::getenv("MILP_SPATIAL_DEBUG")) {
        std::fprintf(stderr, "fix-and-solve%s: status %d, solution %d, objective %g, %.2fs\n", elastic ? " (elastic)" : "",
                     static_cast<int>(fr.status), static_cast<int>(fr.has_solution), fr.objective, timer.elapsed() - t0);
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
    for (int attempt = 0; attempt < 4 && found.empty() && timer.elapsed() < budget; ++attempt) {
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
    for (int it = 0; it < 40 && timer.elapsed() < budget; ++it) {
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
    const std::vector<double>& ref = found.empty() && static_cast<Index>(start.size()) == n ? start : found;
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
  if (static_cast<Index>(start.size()) == n || !found.empty()) {
    st = found.empty() ? start : found;
    for (const Bilinear& b : terms) st.push_back(st[b.x] * st[b.y]);
  }
  SolveResult r = solve_oa_core(L, params, st, timer, log, tracer, &terms, &lifted);
  if (r.has_solution) {
    r.x.resize(static_cast<size_t>(n));
    r.objective = model.objective_value(r.x);
    verify(r);
  }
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
  log.log(1, "Quadratic objective: %zu squares of integer columns (%zu binary), solved as a MILP with tangent rows\n",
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
    const Logger quiet(log.verbosity() >= 2 ? 1 : 0);
    const SolveResult rr = solve_quadratic(rel, params, {}, timer, quiet, nullptr, false);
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
    log.log(1, "Tangent round %d: %d squares outside their tangents (MILP %.10g, exact %.10g); %zu tangent rows\n",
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
// The MIQP race's own thread runs solve_quadratic without racing again (the MIQP branch-and-bound route).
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
    rm = solve_quadratic(model, pm, start, timer, quiet, nullptr);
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

SolveResult solve_quadratic(const Model& model, const SolverParams& params, const std::vector<double>& start,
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
  log.log(1, "Quadratic objective: %d nonzeros in the lower triangle of Q\n", p.Q.nnz());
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
  const ConvexityResult cv = check_convexity(sp->Q);
  if (!cv.convex) {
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
    if (!start.empty()) log.log(1, "QP: the start solution is not used (the barrier has no warm start)\n");
    QpSolution qs;
    bool no_duals = false;
    // MILP_QP_BOUND (T-0780; 0 by default: the bound is a copy of the objective, and a wrong answer shows no gap). 1: the bound
    // that the duals prove (qp_dual_gap). 2: and an answer is OPTIMAL only if that bound is within kQpGapTol of it. If not,
    // the methods that have not run yet solve the problem too (careful_conic, then the barrier) until a point is proved;
    // the answer is the one with the smallest gap, the bound the best of all, and if the gap is still open the status is
    // NUMERIC with the point and the bound, as the MIQP search ends.
    const char* qb = std::getenv("MILP_QP_BOUND");
    const int bound_level = qb && *qb ? std::atoi(qb) : 0;
    bool barrier_ran = false;
    auto run_barrier = [&] {
      barrier_ran = true;
      QpOptions qo;
      qo.time_limit = params.time_limit - timer.elapsed();
      qo.threads = std::max(1, threads);
      qo.log = &log;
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
      if (!conic_ran || co.careful || !(params.time_limit - timer.elapsed() > 0.0)) return false;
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
      case QpStatus::TimeLimit: r.status = Status::TimeLimit; break;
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
        a.objective = model.objective_value(a.x);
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
      if (qs.approximate) log.log(1, "QP: solved only to about 1e-6 (numerical difficulties)\n");
      if (bound_level > 0 && !no_duals) {
        auto measure = [&](const Answer& b) {
          const QpDualGap g = qp_dual_gap(p, b.x, b.y);
          log.log(1, "QP: bound from the duals: gap %.3g (relative %.3g; rows %.3g, columns %.3g, column %d), free duals %.3g\n",
                  g.gap, std::max(0.0, g.gap) / std::max(1.0, std::abs(b.objective)), g.rows, g.cols, g.worst_col, g.free_dual);
          return std::max(0.0, g.gap);
        };
        double gap = measure(a);
        double bound = sense * a.objective - gap;  // p's minimization
        if (!shift.empty()) {
          // Q is convex only with the test's shift: the bound can miss by 1/2 sum shift_j (t_j - x_j)^2.
          double miss = 0.0;
          for (Index j = 0; j < sp->num_cols(); ++j) {
            const double far = std::max(qs.x[j] - sp->col_lb[j], sp->col_ub[j] - qs.x[j]);
            if (shift[j] != 0.0) miss += 0.5 * shift[j] * far * far;
          }
          log.log(1, "QP: the quadratic objective is convex only up to a perturbation: the bound can miss by %.3g\n", miss);
        }
        if (bound_level > 1) {
          auto open = [&] { return !(sense * a.objective - bound <= kQpGapTol * std::max(1.0, std::abs(a.objective))); };
          auto second = [&](const char* name, auto&& solve_again) {
            if (!open()) return;
            log.log(1, "QP: the bound %.10g does not meet the objective %.10g: %s\n", sense * bound, a.objective, name);
            if (!solve_again()) return;
            Answer b = answer(qs);
            const double gap_b = measure(b);
            bound = std::max(bound, sense * b.objective - gap_b);
            if (gap_b < gap && p.max_violation(b.x) <= 1e-6) a = std::move(b), gap = gap_b;
          };
          second("the conic method again", careful_conic);
          second("the barrier as well", [&] {
            if (barrier_ran || sp->num_cols() == 0 || !(params.time_limit - timer.elapsed() > 0.0)) return false;
            const int iterations = qs.iterations;
            run_barrier();
            qs.iterations += iterations;
            return qs.status == QpStatus::Optimal;
          });
          r.stats.barrier_iterations = r.stats.lp_iterations = qs.iterations;
          if (open()) {
            log.log(1, "QP: the bound %.10g does not prove the point %.10g optimal\n", sense * bound, a.objective);
            r.status = Status::NumericalError;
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
    log.log(1, "MIQP: numerical failure, the outer approximation in the MILP search instead\n");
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

// MILP_COL_UNIT=2: the point x of R.model, the reformulation of `scaled`, in the user's units, with a violation of at most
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
  // MILP_COL_UNIT=2 (col_unit.hpp): from here to the point's way back below, the model is in scaled columns.
  Model scaled;
  ColumnUnits units;
  const bool whole = column_units_mode() >= 2;
  if (whole && allow_units) units = scale_tiny_columns(user, &scaled, log, column_units_mode());
  const Model& model = units.active() ? scaled : user;
  const char* env_big_m = std::getenv("MILP_LOGIC_BIGM");
  const LogicalReformulation R = reformulate_logical(model, env_big_m ? std::atof(env_big_m) : params.logic_big_m);
  log.log(1, "Logical constraints: %d semi-continuous, %zu SOS, %zu indicator -> %d auxiliary columns, %d rows (%d with big-M), "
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

// A model with a quadratic objective or quadratic constraints, in the units it has.
SolveResult solve_quadratic_model(const Model& model, const SolverParams& params, const std::vector<double>& start,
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
    if (auto rs = solve_spatial(model, params, start, timer, log, tracer, why)) return *rs;
    log.log(1, "ERROR: the model is not convex, and spatial branch-and-bound does not apply: %s\n", why.c_str());
    return r;
  }
  if (model.has_quadratic_rows()) return solve_oa(model, params, start, timer, log, tracer);
  const LogicalReformulation R = reformulate_logical(model, params.logic_big_m);
  if (!R.implications.empty()) {
    throw std::runtime_error("logical constraints without finite big-M bounds are not supported yet with a "
                             "quadratic objective");
  }
  log.log(1, "Logical constraints: %d semi-continuous, %zu SOS, %zu indicator -> %d auxiliary columns, %d rows\n",
          model.num_semi(), model.sos.size(), model.indicators.size(), R.aux_cols, R.aux_rows);
  SolveResult r = solve_quadratic(R.model, params, start.empty() ? start : R.extend(start), timer, log, tracer);
  if (r.has_solution) {
    r.x.resize(static_cast<size_t>(model.num_cols()));
    snap_logical(model, r.x);
    r.objective = model.objective_value(r.x);
  }
  return r;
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
    if (s && s->has_solution && s->status != Status::NumericalError) return *s;
    return keep_scaled_answer(user, scaled, units, searched, std::move(r), std::move(s), params, timer, log);
  }
  r.objective = user.objective_value(r.x);
  // A value put on its bound may make the point better than the optimum that was found, as in solve_plain.
  r.bound = user.sense == ObjSense::Maximize ? std::max(r.bound, r.objective) : std::min(r.bound, r.objective);
  r.stats.time = timer.elapsed();
  return r;
}

// MILP_ANSWER_EXACT_QUAD (T-0787, off; quad_answer.hpp): the caller's own solve of a quadratic model, solved once more
// without presolve when presolve took part and the OPTIMAL answer's point does not hold. The second answer is the solve's
// if it is finished (OPTIMAL with a point that holds; INFEASIBLE or unbounded) or stopped at a limit with a point that
// holds; else the one of the two whose point misses by less, for answer_exact_report to call NUMERIC. Nodes and LP
// iterations are those of both. An answer whose objective, as the route computes it, is not its point's is NUMERIC here:
// solve() replaces that value by the point's own.
SolveResult solve_quadratic_checked(const Model& model, const SolverParams& params, const std::vector<double>& start,
                                    const Timer& timer, const Logger& log, IncumbentTracer* tracer) {
  const long long work_start = work::now();
  SolveResult r = solve_quadratic_units(model, params, start, timer, log, tracer);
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
  log.log(1, "The returned point does not hold (MILP_ANSWER_EXACT_QUAD): %s; solved again without presolve\n",
          missed.c_str());
  SolveResult s;
  try {
    s = solve_quadratic_units(model, again, start, timer, log, tracer);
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
    log.log(1, "Exact cover (MILP_EXACT_COVER=%d): not tried: %s\n", mode, other);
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
    log.log(1, "Exact cover (MILP_EXACT_COVER=%d): not tried: %s; %lld rows, columns and entries looked at in %.1f us\n",
            mode, reason, looked, us);
    return out;
  }
  log.log(1, "Exact cover (MILP_EXACT_COVER=%d): %d rows, %d columns, costs in units of 2^%d; %lld rows, columns and "
             "entries looked at in %.1f us\n", mode, in.rows, in.cols(), in.exponent, looked, us);
  if (!options.start.empty()) {
    log.log(1, "Start solution: feasible, objective %.10g\n", best.objective);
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
  if (model.has_quadratic_rows() || model.has_quadratic()) {
    return top ? solve_quadratic_checked(model, params, start, timer, log, tracer)
               : solve_quadratic_units(model, params, start, timer, log, tracer);
  }
  if (!model.has_logical()) {
    // MILP_SOFT_GRID (T-0734): in the caller's own solve only, not in one that a solve makes itself.
    const std::shared_ptr<SoftGridUse> grid = top ? soft_grid_start(model, params, log) : nullptr;
    SolveResult r = solve_plain(model, {}, params, start, timer, log, reporter, tracer, true, nullptr, true, true, true,
                                nullptr, grid, top);
    if (grid) soft_grid_report(*grid, log);
    return r;
  }
  return solve_logical(model, params, start, timer, log, reporter, tracer);
}

SolveResult solve_model(const Model& model, const SolverParams& params, const std::vector<double>& start,
                        IncumbentReporter* reporter, IncumbentTracer* tracer, bool top, ExactCoverRecord& record) {
  const Timer timer;
  const Logger log(params.verbosity);
  if (top && exact_cover_mode() > 0) {
    const long long work_start = work::now();
    ExactCoverAttempt cover = exact_cover_attempt(model, params, start, timer, log, reporter, tracer, record);
    record.action_s = timer.elapsed() - record.scan_s;
    record.work = work::now() - work_start;
    if (cover.answer) return std::move(*cover.answer);
    if (cover.rest) {
      SolveResult r = solve_ordinary(model, cover.rest->params, start, timer, log, reporter, tracer, top);
      const ExactCoverPoint& known = cover.rest->known;
      if (const char* what = exact_cover_keep(r, known)) {
        log.log(1, "Exact cover: the cover of %.12g %s\n", known.objective, what);
      }
      return r;
    }
  }
  return solve_ordinary(model, params, start, timer, log, reporter, tracer, top);
}

}  // namespace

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

SolveResult solve(const Model& model, const SolverParams& params_in, const std::vector<double>& start) {
  const SolveDepth depth;
  // Several objectives: a sequence of ordinary solves (each comes back here with one objective).
  if (!model.objectives.empty()) {
    SolveResult r = solve_multi_objective(model, params_in, start);
    if (depth.top()) answer_exact_report(model, params_in, r);  // MILP_ANSWER_EXACT (T-0665): the point of the last stage
    return r;
  }
  const TmirKeepfreeCounts keepfree0 = tmir_keepfree_counts();  // MILP_TMIR_KEEPFREE's reach in this solve (T-0551)
  const TmirDropvalCounts dropval0 = tmir_dropval_counts();     // MILP_TMIR_DROPVAL=2's (T-0763)
  const CutFracCounts frac0 = cut_frac_counts();                // MILP_CUT_FRAC_SAFE's (T-0758)
  // The interrupt flags of this solve: the caller's (never written here) and a local one, set when
  // the incumbent callback asks to stop (so the caller's flag stays clear for its next solve).
  std::atomic<bool> local_flag{false};
  SolverParams params = params_in;
  params.interrupt = &local_flag;
  params.on_incumbent = nullptr;  // reported through the reporter only (not copied into sub-solves)
  InterruptScope scope(&local_flag, params_in.interrupt);
  SolverParams cb_params = params;
  cb_params.on_incumbent = params_in.on_incumbent;
  std::optional<IncumbentReporter> reporter;
  if (params_in.on_incumbent && !model.has_quadratic()) reporter.emplace(model, cb_params);
  std::optional<IncumbentTracer> tracer;
  if (params_in.trace_incumbents) tracer.emplace(model.sense);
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
  const long long singleton_out0 = Presolver::singleton_out_total();
  const long long dominated_carry0 = Presolver::dominated_carry_total();
  const long long forcing_exact0 = Presolver::forcing_exact_total();
  const long long row_infeas_abs0 = Presolver::row_infeas_abs_total();
  const long long fixed_value_err0 = Presolver::fixed_value_err_total();
  const long long coef_err_range0 = Presolver::coef_err_range_total();
  const long long implied_margin0 = Presolver::implied_margin_total();
  const long long subst_exact0 = Presolver::subst_exact_total();
  const DualSimplex::CheckCounts checks0 = DualSimplex::check_counts();
  const RecessionCounts cones0 = recession_counts();
  const CutLoopFreshCounts fresh0 = cutloop_fresh_counts();
  const RltStageCounts rlt0 = rlt_stage_counts();
  const ContradictCounts contra0 = contradict_counts();
  const HoldsExactCounts holds0 = holds_exact_counts();
  const LocalMipExactCounts lmip_exact0 = lmip_exact_counts();
  const RefusedResolveCounts beside0 = refused_resolve_counts();
  const FixedSideCounts fixed0 = fixed_side_counts();
  const ColumnUnitCounts units0 = column_unit_counts(), quad_units0 = column_unit_counts(true);
  const QpPresolveRowCounts qp_rows0 = qp_presolve_row_counts();
  const FixedLpSafeCounts fixed_safe0 = fixed_lp_safe_counts();
  const SbAbsCounts sb_abs0 = sb_abs_counts();
  const PackRepairCounts pack0 = pack_repair_counts();
  ExactCoverRecord cover;
  SolveResult r = solve_model(model, params, start, reporter ? &*reporter : nullptr, tracer ? &*tracer : nullptr,
                              depth.top(), cover);
  r.stats.work = work::now() - work_start;
  // MILP_EXACT_COVER (T-0732): the attempt of the caller's solve, the only one that makes any (the solves inside it never
  // do). Printed whenever the switch is on, zeros included; tools/regress_report.md has the fields.
  if (depth.top() && exact_cover_mode() > 0) {
    Logger(params.verbosity).log(1, "Detector MILP_EXACT_COVER=%d (whole solve): attempts %d, early_rejects %d, recognized"
                                    " %d, constructed %d, budget_exhausted %d, accepted %d, fallbacks %d, scan_s %.7f,"
                                    " action_s %.7f, work %lld, peak_scratch_bytes %lld\n", exact_cover_mode(),
                                 cover.attempts, cover.early_rejects, cover.recognized, cover.constructed,
                                 cover.budget_exhausted, cover.accepted, cover.fallbacks, cover.scan_s, cover.action_s,
                                 cover.work, cover.peak_scratch_bytes);
  }
  // MILP_PACK_REPAIR (T-0731): what it did in this solve, at every level (process-wide: concurrent solves too). Printed
  // whenever the switch is on, zeros included; in the caller's solve only, the one that can run it.
  if (pack_repair_mode() > 0 && depth.top()) {
    const PackRepairCounts c = pack_repair_counts(), &o = pack0;
    Logger(params.verbosity).log(1, "Pack repair over the whole solve (MILP_PACK_REPAIR=%d): %lld models scanned, %lld "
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
    Logger(params.verbosity).log(1, "Detector MILP_PACK_REPAIR=%d (whole solve): attempts %lld, early_rejects %lld, "
                                    "recognized %lld, constructed %lld, budget_exhausted %lld, accepted %lld, fallbacks "
                                    "%lld, scan_s %.9f, action_s %.9f, work %lld, peak_scratch_bytes %lld\n",
                                 pack_repair_mode(), scans, early, c.recognised - o.recognised, c.points - o.points,
                                 c.limited - o.limited, accepted, scans - early - accepted,
                                 1e-9 * static_cast<double>(c.scan_ns - o.scan_ns),
                                 1e-9 * static_cast<double>(c.ns - o.ns),
                                 c.scan_work - o.scan_work + c.work - o.work, c.scratch_bytes - o.scratch_bytes);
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
  // MILP_LMIP_EXACT (T-0760): every local MIP of the solve, as above. Printed whenever the switch is on, zeros included.
  if (lmip_exact()) {
    const LocalMipExactCounts c = lmip_exact_counts();
    Logger(params.verbosity).log(1, "Local MIP points refused by the rows' exact miss (MILP_LMIP_EXACT; every local MIP"
                                    " of the solve): %lld that the plain sum takes, in %lld runs\n",
                                 c.refused - lmip_exact0.refused, c.runs - lmip_exact0.runs);
  }
  // MILP_FIXED_SIDE_EXACT (T-0683): printed in the same way, with every presolve of the solve, the sub-MIPs' and a
  // restart's included. All zero: the switch changed nothing in this solve.
  if (fixed_side_exact_enabled()) {
    const FixedSideCounts c = fixed_side_counts();
    Logger(params.verbosity).log(1, "Rows changed by their fixed columns' exact sum (MILP_FIXED_SIDE_EXACT; every presolve "
                                    "of the solve, sub-MIPs included): %lld folded, %lld moved, %lld by more than 1e-9 of "
                                    "the side, %lld carries, %lld fixed early\n", c.folded - fixed0.folded,
                                 c.moved - fixed0.moved,
                                 c.folded_rel - fixed0.folded_rel + c.moved_rel - fixed0.moved_rel,
                                 c.carries - fixed0.carries, c.early - fixed0.early);
    // Value 2 (T-0724): how many of those rows value 1 leaves, or gives other sides. Zero: the solve is value 1's.
    if (fixed_side_exact_level() >= 2) {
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
  // MILP_QP_PRESOLVE_ROWS (T-0786): every quadratic presolve of the solve, as above.
  if (qp_presolve_rows_enabled()) {
    const QpPresolveRowCounts c = qp_presolve_row_counts();
    const long long problems = c.problems - qp_rows0.problems;
    Logger(params.verbosity).log(problems > 0 ? 1 : 2,
                                 "Quadratic presolve by the rows' own tolerance (MILP_QP_PRESOLVE_ROWS; every problem of the "
                                 "solve): %lld decisions changed in %lld problems, %lld left unreduced\n",
                                 c.decisions - qp_rows0.decisions, problems, c.given_up - qp_rows0.given_up);
  }
  // MILP_FIXED_LP_SAFE (T-0698): every search of the solve, as above. Printed whenever the switch is on, zeros included.
  if (fixed_lp_safe_enabled()) {
    const FixedLpSafeCounts c = fixed_lp_safe_counts();
    Logger(params.verbosity).log(1, "Nodes with every integer fixed judged by their LP's safe bound (MILP_FIXED_LP_SAFE;"
                                    " every search of the solve, sub-MIPs included): %lld, %lld closed by a later LP "
                                    "than the first, %lld given up\n",
                                 c.leaves - fixed_safe0.leaves, c.second - fixed_safe0.second,
                                 c.refused - fixed_safe0.refused);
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
  // The same for singleton_out (T-0705): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::singleton_out_total() - singleton_out0; n > 0) {
    Logger(params.verbosity).log(1, "Singleton rows' bounds rounded outward (MILP_SINGLETON_OUT; every presolve of the "
                                    "solve, sub-MIPs included): %lld\n", n);
  }
  // The same for dominated_carry (T-0703): none, and the switch changed nothing in this solve.
  if (const long long n = Presolver::dominated_carry_total() - dominated_carry0; n > 0) {
    Logger(params.verbosity).log(1, "Dominated columns decided otherwise by their rows' rounding (MILP_DOM_CARRY; every "
                                    "presolve of the solve, sub-MIPs included): %lld\n", n);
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
  // MILP_LP_RATIO_DEGEN (T-0699, off by default; off: never counted, no line), in every LP of this solve as above. No
  // column at the nominal step and no repair with a column that nothing blocks (no line), and the solve is the one without
  // the switch.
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
  // MILP_LP_STEP_FTRAN_SCALE (T-0752, off by default; off: never counted, no line), in every LP of this solve as above.
  // No step found or changed (no line), and the solve is the one without the switch.
  if (const DualSimplex::CheckCounts ck = DualSimplex::check_counts();
      ck.step_found > checks0.step_found || ck.step_changed > checks0.step_changed) {
    Logger(params.verbosity)
        .log(1, "LP ratio steps on a scaled column (MILP_LP_STEP_FTRAN_SCALE; every LP of the solve): %lld columns"
                " measured so, %lld steps found only so, %lld steps of another length\n",
             ck.step_cols - checks0.step_cols, ck.step_found - checks0.step_found,
             ck.step_changed - checks0.step_changed);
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
    Logger(params.verbosity).log(cols > 0 ? 1 : 2,
                                 "LP columns tiny in every row, scaled (MILP_LP_COL_SCALE; every LP of the solve,"
                                 " sub-MIPs included): %lld columns in %lld LPs, %lld solves%s\n",
                                 cols, ck.col_scale_lps - checks0.col_scale_lps,
                                 ck.col_scale_solves - checks0.col_scale_solves, ints.c_str());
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
  // Likewise the rows that MILP_TMIR_DROPVAL=2 changed: without any, the search is the one with 1.
  if (const TmirDropvalCounts dv = tmir_dropval_counts(); dv.rows > dropval0.rows) {
    Logger(params.verbosity).log(2, "Tableau rows that keep a tiny entry without a bound on its side (MILP_TMIR_DROPVAL=2;"
                                    " every search of the solve, sub-MIPs included): %lld, %lld of them with a cut; on a"
                                    " column, not a logical: %lld, %lld with a cut\n",
                                 dv.rows - dropval0.rows, dv.cuts - dropval0.cuts, dv.col_rows - dropval0.col_rows,
                                 dv.col_cuts - dropval0.col_cuts);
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
  // stays INTERRUPTED). The caller's solve only, not the solves made inside it. Nothing at 0.
  if (depth.top()) {
    answer_exact_report(model, params, r);
    gap_report(model, params, r);  // after it: only an answer still called OPTIMAL claims the gap (T-0707)
  }
  return r;
}

}  // namespace milp
