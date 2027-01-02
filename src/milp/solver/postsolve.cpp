#include "milp/solver/postsolve.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include "milp/core/interrupt.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/exact_dot.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/qp/qp_work.hpp"
#include "milp/search/quad_fold.hpp"

namespace milp {

int holds_exact_level() {
  const char* v = std::getenv("MILP_HOLDS_EXACT");
  return v ? std::clamp(std::atoi(v), 0, 2) : 0;
}

bool holds_exact() { return holds_exact_level() > 0; }

namespace {

// MILP_ACCEPT_EXACT (T-0547's switch; 0, the default: off; read per call, so tests can set it, and as the search's
// knob reads it): the search's measure for an incumbent, used by postsolve_result too (T-0663).
int accept_exact_level() {
  const char* v = std::getenv("MILP_ACCEPT_EXACT");
  return v ? static_cast<int>(std::atof(v)) : 0;
}

// The search's slack_k_ (MILP_INT_SLACK_K), for MILP_ACCEPT_EXACT=4.
double int_slack_k() {
  const char* v = std::getenv("MILP_INT_SLACK_K");
  return v ? std::atof(v) : 2.0;
}

// holds_exact_counts: the points each site's plain check took and the exact miss refused (process-wide).
enum HoldsSite { kHoldsPolish, kHoldsPostsolved, kHoldsRounded, kHoldsStart, kHoldsSites };
std::atomic<long long> g_holds_exact[kHoldsSites];

std::atomic<long long> g_orig_lp_stopped{0};  // orig_lp_stopped

// The violation of x in p that the checks below compare with 1e-6: p.max_violation, the plain double sum of each row.
// MILP_HOLDS_EXACT (see postsolve.hpp): where that is within 1e-6, the rows' miss computed error-free
// (max_violation_exact, no ulp allowance) instead when it is beyond 1e-6, so that the check refuses the point; site
// counts such refusals.
// MILP_QUAD_INT_SLACK: where the plain check takes x, the quadratic rows and the rows with products judged with the
// integers folded in (quad_fold.hpp), as the search judged its points.
// MILP_ACCEPT_EXACT=4 (T-0892): where the plain check takes x, the rows' miss with the integers rounded, as in the search.
double checked_violation(const MipProblem& p, const std::vector<double>& x, HoldsSite site) {
  const double v = p.max_violation(x);
  if (v <= 1e-6 && accept_exact_level() == 4) {
    if (const double r = p.max_row_miss(x, int_slack_k(), 1e-6); !(r <= 1e-6)) return r;
  }
  if (v <= 1e-6 && p.nonlinear() && quad_int_slack_enabled()) {
    if (const QuadFold f(p); !f.empty()) {
      if (const double w = f.violation(x, 0.0, 1e-6); !(w <= 1e-6)) return w;
    }
  }
  if (!(v <= 1e-6) || !holds_exact()) return v;
  const double e = p.max_violation_exact(x, 0.0);
  if (e <= 1e-6) return v;
  ++g_holds_exact[site];
  return std::isnan(e) ? kInf : e;
}

// MILP_HOLDS_EXACT=2: whether x, of checked violation v, is refused by the exact miss alone (the plain sum takes it).
bool refused_by_exact_alone(const MipProblem& p, const std::vector<double>& x, double v) {
  return !(v <= 1e-6) && holds_exact_level() >= 2 && p.max_violation(x) <= 1e-6;
}

}  // namespace

HoldsExactCounts holds_exact_counts() {
  HoldsExactCounts c;
  c.polish = g_holds_exact[kHoldsPolish].load();
  c.postsolved = g_holds_exact[kHoldsPostsolved].load();
  c.rounded = g_holds_exact[kHoldsRounded].load();
  c.start = g_holds_exact[kHoldsStart].load();
  return c;
}

bool orig_lp_work() {
  const char* v = std::getenv("MILP_ORIG_LP_WORK");
  return !v || !*v || std::atoi(v) != 0;  // on by default since T-1422
}

long long orig_lp_grace(const SolverParams& params) {
  if (const char* v = std::getenv("MILP_ORIG_LP_GRACE")) return std::atoll(v);
  return static_cast<long long>(std::clamp(0.01 * params.work_limit, 1e9, 1e10));
}

long long orig_lp_stopped() { return g_orig_lp_stopped.load(); }

bool polish_point(const MipProblem& p, const Timer& timer, double time_limit, std::vector<double>& x,
                  double primal_tol, std::vector<double>* refused, const std::atomic<bool>* stop,
                  std::unique_ptr<DualSimplex>* kept) {
  std::vector<double> lb = p.col_lb, ub = p.col_ub;
  std::unique_ptr<DualSimplex> own;
  bool any_cont = false;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) lb[j] = ub[j] = std::round(x[j]);
    else any_cont = true;
  }
  std::vector<double> y = x;
  if (any_cont) {
    // MILP_ORIG_LP_WORK: what is left of the solve's work limit (-1: no limit here, or the switch off). At it the LP
    // ends as at a time limit; the caller tells the two by work::limit_reached().
    const long long left = work::limit_left();
    if (left == 0) return false;
    const work::StopScope at_limit(left > 0 ? work::now() + left : -1);
    own = std::make_unique<DualSimplex>();
    DualSimplex& lp = *own;
    lp.load(p.A, p.cost, lb, ub, p.row_lb, p.row_ub);
    lp.set_integer_columns(p.is_int);  // MILP_FARKAS_TOL leaves the rounded integers exact (residue #4354)
    LpOptions opt;
    // With the cost perturbation, as every other LP solve (MILP_POLISH_PERTURB=0: without, as before). The
    // solve starts from the slack basis, and unperturbed that is slow on a degenerate LP with many continuous
    // columns: neos-3656078-kumeu's root relaxation as an LP (10590 rows), a vertex 2.4e-3 off after
    // postsolve, 11.5 s for each of the two repair LPs against 1.4 s and 2.4 s (the first solve takes 1.4 s).
    // The primal tolerance is the solve's own either way.
    static const bool kPerturb = [] { const char* v = std::getenv("MILP_POLISH_PERTURB"); return !(v && v[0] == '0'); }();
    opt.perturb = kPerturb;
    opt.tol.primal_feas = primal_tol;
    opt.time_limit = std::max(1.0, time_limit - timer.elapsed());
    opt.stop = stop;
    if (lp.solve(opt) != LpStatus::Optimal) {
      if (work::limit_reached()) ++g_orig_lp_stopped;
      return false;
    }
    y.assign(lp.x(), lp.x() + p.num_cols());
  } else {
    for (Index j = 0; j < p.num_cols(); ++j) y[j] = lb[j];
  }
  if (const double v = checked_violation(p, y, kHoldsPolish); !(v <= 1e-6)) {
    if (refused && refused_by_exact_alone(p, y, v)) *refused = std::move(y);
    return false;
  }
  x = std::move(y);
  if (kept && own) *kept = std::move(own);
  return true;
}

namespace {

// MILP_OBJ_MARGIN (T-0333; 1, the default since T-0337; 0, the old margins; read per call, so tests can set it; the
// search's sites: branch_and_bound.cpp, obj_margin_, with the same default). The margins below are 1e-6 max(1, |v|)
// of p's objective with its constant K: a postsolved point worse by up to 1e-6 |K| than the search's answer kept
// OPTIMAL (1e6 at K = 1e12), and a refused point better by as much was ignored; within the default gap (1e-4 of the
// same |v|), beyond the claim at --gap below 1e-6 (T-0330, flavour B). With the switch on, each test runs only where
// the old margin passes, so it can only refuse (a repair, a polished or rounded point) or act (a refused point
// re-solved without presolve): the larger of the two objectives' rounding and the smaller of 1e-6 relative to
// T-0111's scale, min(|v|, |v - K|), and what OPTIMAL claims at v (the gaps, the search's claimed_tol in
// mr.claimed). Both objectives carry K (p.objective, and the search's on the presolved problem), so the rounding
// counts it: (n + 2) eps (|K| + sum_j |c_j| max(|x_j|, |y_j|)), as the search's objective_noise. Where a point
// replaces an OPTIMAL answer (repair, polish, rounding), the claim is what the search's own gap left of it (used =
// objective - bound): the answer's objective stays within the claim of its bound.
// MILP_DEBUG_OBJ_MARGIN=1 prints each comparison the two margins judge differently (OBJ-MARGIN, stderr), with the
// switch on or off.
// Whether a (p's objective of x, with the constant) is within the margin above b (of y, or of x if y is empty) at the
// objective v, where the old margin old_margin passes it (the caller's test): true with the switch off. x and y are
// points of p (postsolved): any other length is the caller's error, and the old margin decides then.
bool obj_margin_switch() {
  const char* v = std::getenv("MILP_OBJ_MARGIN");
  return !v || std::atoi(v) > 0;  // unset: on (the default since T-0337)
}
bool obj_margin_debug() {
  const char* v = std::getenv("MILP_DEBUG_OBJ_MARGIN");
  return v && std::atoi(v) > 0;
}
bool obj_margin_holds(const MipProblem& p, const SolverParams& params, double claimed, double used, const char* site,
                      double a, double b, double v, double old_margin, const std::vector<double>& x,
                      const std::vector<double>& y) {
  const bool on = obj_margin_switch();
  const bool debug = obj_margin_debug();
  if (!on && !debug) return true;
  const size_t ncols = static_cast<size_t>(p.num_cols());
  if (x.size() != ncols || (!y.empty() && y.size() != ncols)) return true;
  double s = std::abs(p.offset), n = 0.0;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.cost[j] == 0.0) continue;
    const double xj = std::abs(x[static_cast<size_t>(j)]);
    s += std::abs(p.cost[j]) * (y.empty() ? xj : std::max(xj, std::abs(y[static_cast<size_t>(j)])));
    n += 1.0;
  }
  const double rounding = (n + 2.0) * std::numeric_limits<double>::epsilon() * s;
  const double scale = std::min(std::abs(v), std::abs(v - p.offset));
  const double claim = std::max({params.mip_abs_gap, params.mip_rel_gap * std::max(std::abs(v), 1e-10),
                                 std::max(1e-9, 1e-9 * scale), claimed});
  const double left = claim - std::max(0.0, used);
  const double margin = std::min(old_margin, std::max(rounding, std::min(1e-6 * std::max(1.0, scale), left)));
  if (a <= b + margin) return true;
  if (debug) {
    std::fprintf(stderr,
                 "OBJ-MARGIN %s %s obj %.17g ref %.17g diff %.6g old %.6g new %.6g (rounding %.3g, claim %.3g, used "
                 "%.3g) offset %.17g\n",
                 site, on ? "refused" : "taken", a, b, a - b, old_margin, margin, rounding, claim, used, p.offset);
  }
  return !on;
}

// The time limit of an LP without which the run returns no solution at all: from now at least a twentieth of the
// solve's limit (2-10 s; MILP_REPAIR_GRACE seconds), also past that limit.
double repair_limit(const SolverParams& params, const Timer& timer) {
  double grace = std::clamp(0.05 * params.time_limit, 2.0, 10.0);
  if (const char* v = std::getenv("MILP_REPAIR_GRACE")) grace = std::atof(v);
  return std::max(params.time_limit, timer.elapsed() + grace);
}

// MILP_ACCEPT_EXACT: the miss of a point whose double sums miss p by more than 1e-6, as postsolve_result takes it (see
// there); kInf with the switch off or where the double sums hold.
double accept_exact_miss(const MipProblem& p, const std::vector<double>& x) {
  const int ae = accept_exact_level();
  if (ae == 0 || p.max_violation(x) <= 1e-6) return kInf;
  if (ae == 4) return std::max(p.max_violation_exact(x, 0.0), p.max_row_miss(x, int_slack_k(), 1e-6));
  return p.max_violation_exact(x, ae == 1 ? 4.0 : 0.0);
}

// MILP_INC_ORIG (T-1087): whether x, whose double sums miss p by more than 1e-6, misses p by that in their rounding error
// alone. Row terms of 1e13 to 5e13 put the double sums 1e-4 off (near_parallel 10650101 #939). The rows summed without
// rounding error, at x as it is and with its integers rounded, and quadratic rows as checked_violation judges them. False
// where the double sums hold: a refusal by another measure of checked_violation stands.
bool misses_by_rounding_alone(const MipProblem& p, const std::vector<double>& x) {
  if (p.max_violation(x) <= 1e-6) return false;
  if (!(std::max(p.max_violation_exact(x, 0.0), p.max_row_miss(x, int_slack_k(), 1e-6)) <= 1e-6)) return false;
  if (p.nonlinear() && quad_int_slack_enabled()) {
    if (const QuadFold f(p); !f.empty()) return f.violation(x, 0.0, 1e-6) <= 1e-6;
  }
  return true;
}

// Whether kept (may be null) has a point, better than x (empty: none).
bool better_kept(const MipProblem& p, const KeptPoint* kept, const std::vector<double>& x) {
  return kept && !kept->x.empty() && (x.empty() || kept->objective < p.objective(x));
}

}  // namespace

bool postsolve_result(const MipProblem& p, const Presolver& pre, const SolverParams& params, const Timer& timer,
                      const Logger& log, MipResult* mr, const KeptPoint* kept, const KeptPoint* held) {
  if (!mr->has_solution) return true;
  const std::vector<double> reduced = mr->x;
  mr->x = pre.postsolve(mr->x);
  double viol = checked_violation(p, mr->x, kHoldsPostsolved);
  std::vector<double> refused;  // MILP_HOLDS_EXACT=2: the first point below that only the exact miss refuses
  if (refused_by_exact_alone(p, mr->x, viol)) refused = mr->x;
  const double scale = std::max(1.0, std::abs(mr->objective));
  if (const int ae = accept_exact_level(); ae != 0 && !(p.max_violation(mr->x) <= 1e-6)) {
    // MILP_ACCEPT_EXACT (T-0663): the search took its incumbent by the rows' exact miss, and so does postsolve: a
    // point that misses p's rows by more than 1e-6 only in their double sums, and by at most 1e-6 (=1: and 4 ulp of
    // the row's largest term) exactly, is kept as is. The repair and the polish below re-check the double sum, which
    // an all-integer model leaves as it was: scaled near_parallel 6550002 #5953 (T-0662), the exact optimum off by
    // 1.15e-4 in r1's double sum (terms of 8.6e13) and by 0 exactly, was dropped, and the re-solve without presolve
    // ran out of time with no answer. Only where the double sums miss (p.max_violation, not viol): a check that puts
    // the exact miss of a point whose sums are within 1e-6 in viol (MILP_HOLDS_EXACT, T-0660) refuses that point,
    // and the refusal stands, also under =1's allowance. =4: exactly within 1e-6, as it is and with its integers
    // rounded; without the allowance the search gives a row's continuous terms, which here kept points that are repaired
    // without the switch (adversary iint 8921 #499: continuous X1 = 768 + 6.6e-12 times 9.3e6, row R2 missed by 5.7e-6 in
    // the returned point; the LP over the continuous columns below finds one that holds, at the same objective).
    if (const double ex = accept_exact_miss(p, mr->x); ex <= 1e-6) {
      log.log(1, "Postsolved solution misses the original problem by %.3g in the rows' double sums and by %.3g "
              "exactly: kept (MILP_ACCEPT_EXACT=%d)\n", p.max_violation(mr->x), ex, ae);
      viol = ex;
    }
  }
  if (!(viol <= 1e-6) && pre.has_exact_steps()) {
    // MILP_SUBST_ROUNDOFF (T-0867): the same point with the substituted columns from their equations' exact
    // coefficients. The stored ones, rounded, put x at -2^28 + 2.4e-7 for -2^28: 1.19e-6 off, and the re-solve without
    // presolve below lost the optimum that the presolved problem had.
    std::vector<double> x2 = pre.postsolve(reduced, true);
    const double v2 = checked_violation(p, x2, kHoldsPostsolved);
    if (v2 <= 1e-6 && (mr->status != Status::Optimal ||
                       (p.objective(x2) <= mr->objective + 1e-6 * scale &&
                        obj_margin_holds(p, params, mr->claimed, mr->objective - mr->bound, "postsolve-exact",
                                         p.objective(x2), mr->objective, mr->objective, 1e-6 * scale, x2, mr->x)))) {
      log.log(2, "Postsolved solution violated the original problem by %.3g; with the substituted rows' exact "
              "coefficients by %.3g (MILP_SUBST_ROUNDOFF)\n", viol, v2);
      mr->x = std::move(x2);
      viol = v2;
    }
  }
  const QpRepairGrace grace;  // as repair_limit, for a work limit that ended the search
  // MILP_ORIG_LP_WORK: the same for the solve's own limit, but only where the LPs below decide on something: whether there
  // is an answer at all (no point held), or an OPTIMAL. Else the point held is the answer.
  const bool decides = !held || held->x.empty() || mr->status == Status::Optimal;
  const work::LimitGrace limit_grace(decides ? orig_lp_grace(params) : 0);
  bool unfinished = false;  // the re-optimization below was stopped at that limit
  if (!(viol <= 1e-6)) {
    // First in the reduced problem: the integers fixed, the continuous columns re-solved at a tight tolerance.
    // The postsolved point then misses the original rows by correspondingly less, and the LP is the small
    // one (supportcase12 at its time limit: a point 7e-6 off, the repair LP over the original 166781 x 799616
    // model had 1 s left and failed, and the run ended without any solution although the search held one).
    // The repair LP may run past the time limit (repair_limit).
    std::vector<double> xr = reduced;
    const double t0 = timer.elapsed();
    if (polish_point(pre.reduced(), timer, repair_limit(params, timer), xr, 1e-9)) {
      std::vector<double> x2 = pre.postsolve(xr);
      const double v2 = checked_violation(p, x2, kHoldsPostsolved);
      if (refused.empty() && refused_by_exact_alone(p, x2, v2)) refused = x2;
      if (v2 <= 1e-6 && (mr->status != Status::Optimal ||
                         (p.objective(x2) <= mr->objective + 1e-6 * scale &&
                          obj_margin_holds(p, params, mr->claimed, mr->objective - mr->bound, "postsolve-repair",
                                           p.objective(x2), mr->objective, mr->objective, 1e-6 * scale, x2, mr->x)))) {
        log.log(2, "Postsolved solution violated the original problem by %.3g; repaired in the presolved problem "
                "(%.3g, %.2fs)\n", viol, v2, timer.elapsed() - t0);
        mr->x = std::move(x2);
        viol = v2;
      } else {
        log.log(2, "Repair in the presolved problem: postsolved point still %.3g off (%.2fs)\n", v2, timer.elapsed() - t0);
      }
    } else {
      log.log(2, "Repair in the presolved problem: no LP point (%.2fs; reduced violation %.3g)\n", timer.elapsed() - t0,
              pre.reduced().max_violation(reduced));
    }
  }
  if (!(viol <= 1e-6) && held && !held->x.empty() &&
      (mr->status != Status::Optimal ||
       (held->objective <= mr->objective + 1e-6 * scale &&
        obj_margin_holds(p, params, mr->claimed, mr->objective - mr->bound, "postsolve-held", held->objective,
                         mr->objective, mr->objective, 1e-6 * scale, held->x, mr->x)))) {
    // MILP_INC_ORIG: the point of p that the search's check found for its incumbent, before an LP on p.
    log.log(1, "Postsolved solution violated the original problem by %.3g; the answer is the point of the original "
            "problem that the search checked, objective %.10g (MILP_INC_ORIG)\n", viol,
            p.display_sense * held->objective);
    mr->x = held->x;
    viol = 0.0;
  }
  if (!(viol <= 1e-6)) {
    // The polished point rounds the integers exactly, so its objective may differ from the
    // presolved one by round-off (n5-3: 8429 vs 8428.999991). Accept it within a relative 1e-6,
    // and at any objective when the search stopped at a limit (a feasible point beats none).
    std::vector<double> fixed = mr->x, fixed_refused;
    const bool polished = polish_point(p, timer, params.time_limit, fixed, 1e-6, &fixed_refused);
    if (refused.empty()) refused = std::move(fixed_refused);
    if (!polished || (mr->status == Status::Optimal &&
                      !(p.objective(fixed) <= mr->objective + 1e-6 * scale &&
                        obj_margin_holds(p, params, mr->claimed, mr->objective - mr->bound, "postsolve-polish",
                                         p.objective(fixed), mr->objective, mr->objective, 1e-6 * scale, fixed,
                                         mr->x)))) {
      log.log(1, "WARNING: postsolved solution violates the original problem by %.3g; re-solving without presolve\n",
              viol);
      mr->has_solution = false;
      mr->x.clear();
      // A polished point holds p, only worse than the search's objective: the re-solve starts from it (T-0162).
      if (polished) mr->resolve_start = std::move(fixed);
      if (!refused.empty() && better_kept(p, kept, refused)) refused = kept->x;
      mr->fallback = std::move(refused);
      return false;
    }
    log.log(1, "Postsolved solution violated the original problem by %.3g; repaired by an LP over the continuous "
            "columns\n", viol);
    mr->x = std::move(fixed);
  } else if (const double obj = p.objective(mr->x); obj > mr->objective + 1e-9 * scale) {
    // Postsolve keeps the objective up to round-off, except where it clamps a substituted column into
    // its bounds. The reduced point may violate the row that holds such a bound within the feasibility
    // tolerance, and the clamp moves that violation from the bound into the column's objective term:
    // with a large cost a lot (binkar10_1: penalty columns with cost 1e6 substituted out of their
    // equations, 2.5e-8 below their lower bound 0 in an LP point; the clamped point came out 0.0256
    // worse than the search's incumbent, beyond the gap 1e-6, and was reported as optimal). Re-optimize
    // the continuous columns, at a tight tolerance: that LP has the same costs.
    for (const double tol : {1e-9, 1e-7}) {
      std::vector<double> fixed = mr->x;
      if (!polish_point(p, timer, params.time_limit, fixed, tol)) {
        unfinished = work::limit_reached();
        continue;
      }
      if (p.objective(fixed) < obj) {
        log.log(2, "Postsolved solution: objective %.10g against %.10g in the presolved problem; continuous columns "
                "re-optimized: %.10g\n", p.display_sense * obj, p.display_sense * mr->objective,
                p.display_sense * p.objective(fixed));
        mr->x = std::move(fixed);
      }
      break;
    }
  }
  const double obj = p.objective(mr->x);
  if (obj > mr->objective + 1e-6 * scale) {
    // Still worse: the search's incumbent itself was better than its integer assignment allows, by
    // what the feasibility tolerance buys at large costs (binkar10_1 seeds 1 and 5 deterministic:
    // 6742.172882 in the presolved problem, re-optimized 6742.200024, the optimum). Its cutoff was
    // that much too optimistic. Re-solving without presolve to certify the gap cost 3-4x the time
    // there, for the same answer; not done.
    log.log(2, "Postsolved objective %.10g is %.3g worse than the search's %.10g\n", p.display_sense * obj,
            obj - mr->objective, p.display_sense * mr->objective);
    if (unfinished && mr->status == Status::Optimal) {
      log.log(1, "The work limit stopped the LP that re-optimizes this point (MILP_ORIG_LP_WORK): not OPTIMAL\n");
      mr->status = Status::IterationLimit;
    }
  }
  mr->objective = obj;
  mr->bound = std::min(mr->bound, obj);
  return true;
}

bool refused_point_holds(const MipProblem& p, const Presolver& pre, const SolverParams& params, const Timer& timer,
                         const Logger& log, const MipResult& mr, std::vector<double>* fallback,
                         const KeptPoint* kept) {
  if (mr.refused_x.empty()) return false;
  if (!mr.has_solution) {
    // No solution at all, though the reduced problem had points within its tolerance: the configuration p's
    // tolerance admits may be one the reduced rows exclude, and none of the refused points need be it
    // (near_integral 1077001/1633: the refused points miss p by 2.2e-4 rounded, the optimum within 1e-6 is
    // another configuration). Not after a time or memory limit (the re-solve would have nothing left). After the
    // node limit the re-solve has nothing left either and is not run (solver.cpp, solve_without_presolve), but the
    // reduced problem's bound is not reported for p.
    if (fallback && holds_exact_level() >= 2) {
      const std::vector<double> x0 = pre.postsolve(mr.refused_x);
      const double limit = repair_limit(params, timer);
      const QpRepairGrace grace;
      const work::LimitGrace limit_grace(orig_lp_grace(params));
      for (const double tol : {1e-9, 1e-6}) {  // as refused_check
        std::vector<double> x = x0;
        if (polish_point(p, timer, limit, x, tol, fallback) || !fallback->empty()) break;
      }
      if (better_kept(p, kept, *fallback)) *fallback = kept->x;
    }
    // With a fallback also after those limits: the re-solve is not run, and the fallback is the answer.
    if (mr.status != Status::Infeasible && mr.status != Status::NumericalError && mr.status != Status::NodeLimit &&
        !(fallback && !fallback->empty()))
      return false;
    log.log(1, "WARNING: the presolved search found no solution and refused points integral only within the "
            "tolerance (best objective %.10g); re-solving without presolve\n", p.display_sense * mr.refused_objective);
    return true;
  }
  const bool finished = mr.status == Status::Optimal || mr.status == Status::NumericalError;
  if (!finished) return false;  // a stopped search keeps its incumbent
  const double scale = std::max(1.0, std::abs(mr.refused_objective));
  // MILP_OBJ_MARGIN: a refused point better than the answer by more than its claim (and the two objectives'
  // rounding) is re-solved without presolve, also within 1e-6 |refused objective| (T-0333).
  // mr.x and mr.refused_x are points of the reduced problem here (postsolve_result runs after this): the margin's
  // rounding reads both in p's columns.
  const bool margin_on = obj_margin_switch() || obj_margin_debug();
  if (mr.has_solution && !(mr.refused_objective < mr.objective - 1e-6 * scale) && !margin_on) return false;
  const std::vector<double> answer = margin_on ? pre.postsolve(mr.x) : std::vector<double>{};
  const std::vector<double> x0 = pre.postsolve(mr.refused_x);
  if (mr.has_solution && !(mr.refused_objective < mr.objective - 1e-6 * scale) &&
      obj_margin_holds(p, params, mr.claimed, 0.0, "refused-point", mr.objective, mr.refused_objective,
                       mr.refused_objective, 1e-6 * scale, answer, x0))
    return false;
  const work::LimitGrace limit_grace(orig_lp_grace(params));  // MILP_ORIG_LP_WORK: the answer is OPTIMAL or NUMERIC
  for (const double tol : {1e-9, 1e-6}) {
    std::vector<double> x = x0;
    if (!polish_point(p, timer, params.time_limit, x, tol)) continue;
    const double obj = p.objective(x);
    if (mr.has_solution && !(obj < mr.objective - 1e-6 * scale) &&
        obj_margin_holds(p, params, mr.claimed, 0.0, "refused-point-polished", mr.objective, obj, obj, 1e-6 * scale,
                         answer, x))
      return false;
    log.log(1, "WARNING: a point the presolved search refused (integral only within the tolerance there) holds the "
            "original rows with its integers rounded (objective %.10g, violation %.3g); re-solving without presolve\n",
            p.display_sense * obj, p.max_violation(x));
    return true;
  }
  if (work::limit_reached()) {
    // MILP_ORIG_LP_WORK: the LPs did not end, and the refused point may be better than the answer. The caller's re-solve
    // has nothing left and reports the limit, with the search's point.
    log.log(1, "WARNING: the work limit stopped the check of a point that the presolved search refused (objective %.10g; "
            "MILP_ORIG_LP_WORK); the search's status is not kept\n", p.display_sense * mr.refused_objective);
    return true;
  }
  return false;
}

bool int_slack_orig() {
  const char* v = std::getenv("MILP_INT_SLACK_ORIG");
  return !v || std::atoi(v) != 0;  // the default since T-0253; =0 off
}

std::function<double(const std::vector<double>&)> refused_check(const MipProblem& p, const Presolver& pre,
                                                                const Timer& timer, double time_limit,
                                                                std::function<double(const std::vector<double>&)> outer,
                                                                KeptPoint* kept) {
  if (outer) {
    return [&pre, outer = std::move(outer)](const std::vector<double>& x) { return outer(pre.postsolve(x)); };
  }
  struct Cache {
    std::mutex mu;
    std::map<std::vector<double>, double> answers;
  };
  auto cache = std::make_shared<Cache>();
  return [&p, &pre, &timer, time_limit, cache, kept](const std::vector<double>& x_reduced) {
    std::vector<double> x0 = pre.postsolve(x_reduced);
    std::vector<double> key;
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (p.is_int[j]) key.push_back(std::round(x0[j]));
    }
    {
      std::lock_guard<std::mutex> lk(cache->mu);
      if (const auto it = cache->answers.find(key); it != cache->answers.end()) return it->second;
    }
    double ans = kInf;
    std::vector<double> refused;  // MILP_HOLDS_EXACT=2: the point that only the exact miss refuses
    for (const double tol : {1e-9, 1e-6}) {
      std::vector<double> x = x0;
      if (!polish_point(p, timer, time_limit, x, tol, kept && refused.empty() ? &refused : nullptr)) continue;
      ans = p.objective(x);
      break;
    }
    if (ans == kInf && !refused.empty()) {
      const double obj = p.objective(refused);
      std::lock_guard<std::mutex> lk(kept->mu);
      if (obj < kept->objective || (obj == kept->objective && refused < kept->x)) {
        kept->objective = obj;
        kept->x = std::move(refused);
      }
    }
    if (ans == kInf && work::limit_reached()) return kInf;  // MILP_ORIG_LP_WORK: no verdict to keep
    std::lock_guard<std::mutex> lk(cache->mu);
    if ((cache->answers.size() + 1) * (key.size() + 1) > (1u << 22)) cache->answers.clear();  // ~32 MB of keys
    cache->answers.emplace(std::move(key), ans);
    return ans;
  };
}

bool inc_orig() {
  const char* v = std::getenv("MILP_INC_ORIG");
  return !v || !*v || std::atoi(v) != 0;  // on by default since T-1092
}

bool inc_orig_take() {
  const char* v = std::getenv("MILP_INC_ORIG_TAKE");
  return !v || !*v || std::atoi(v) != 0;  // on by default since T-1092
}

bool inc_orig_fold_lazy() {
  const char* v = std::getenv("MILP_INC_ORIG_FOLD_LAZY");
  return !v || !*v || std::atoi(v) != 0;  // on by default since T-1092
}

int repair_rows() {
  const char* v = std::getenv("MILP_REPAIR_ROWS");
  return v && *v ? std::clamp(std::atoi(v), 0, 20) : 3;  // 3 by default since T-1422
}

namespace {

// repair_rows_counts, process-wide.
std::atomic<long long> g_repair_tried{0}, g_repair_held{0}, g_repair_left{0}, g_repair_lps{0}, g_repair_work{0};

// One point's repair by repair_missed_rows.
struct RowRepair {
  bool begun = false, held = false;
  int lps = 0;
  long long work = 0;
};

void count_repair(const RowRepair& r) {
  if (!r.begun) return;
  (r.lps > 0 ? g_repair_tried : g_repair_left).fetch_add(1, std::memory_order_relaxed);
  g_repair_held.fetch_add(r.held ? 1 : 0, std::memory_order_relaxed);
  g_repair_lps.fetch_add(r.lps, std::memory_order_relaxed);
  g_repair_work.fetch_add(r.work, std::memory_order_relaxed);
}

// MILP_REPAIR_ROWS (the steps: postsolve.hpp). y is the point of lp, polish_point's LP over pre.reduced() as it solved it,
// and x, y postsolved, misses p. Up to `rounds` times lp is solved on with the rows that x misses. held: y and x are the
// new point and its postsolved one, which `holds` takes and whose rows hold by their error-free sums; else y is as it was.
template <class Holds>
RowRepair repair_missed_rows(const MipProblem& p, const Presolver& pre, const Timer& timer, double time_limit, int rounds,
                             DualSimplex& lp, const Holds& holds, std::vector<double>& y, std::vector<double>& x) {
  constexpr size_t kMaxRows = 8;
  constexpr double kMiss = 2e-7;    // of a row: missed
  constexpr double kMargin = 5e-7;  // of the new rows' sides
  RowRepair res;
  res.begun = true;
  const long long before = work::now();
  const auto done = [&](bool held) {
    res.held = held;
    res.work = work::now() - before;
    return res;
  };
  // MILP_ORIG_LP_WORK, as in polish_point: no round begins at the solve's work limit, and the LPs stop there.
  const long long left = work::limit_left();
  if (left == 0) return done(false);
  const work::StopScope at_limit(left > 0 ? work::now() + left : -1);
  // The rows of p in lp, over the columns of y.
  struct Added {
    size_t row;
    Index at;
    std::vector<Index> index;
    std::vector<double> value;
  };
  std::vector<Added> added;
  LpOptions opt;
  opt.tol.primal_feas = 1e-9;
  const size_t m = static_cast<size_t>(p.num_rows()), n = static_cast<size_t>(p.num_cols());
  std::vector<double> z = y, hi(m), lo(m);
  for (;;) {
    std::fill(hi.begin(), hi.end(), 0.0);
    std::fill(lo.begin(), lo.end(), 0.0);
    for (size_t j = 0; j < n; ++j) {
      if (x[j] == 0.0) continue;
      for (Index k = p.A.begin(static_cast<Index>(j)); k < p.A.end(static_cast<Index>(j)); ++k) {
        const size_t i = static_cast<size_t>(p.A.index[k]);
        exact::dot2_add(hi[i], lo[i], p.A.value[k], x[j]);
      }
    }
    work::add(2 * static_cast<long long>(p.A.nnz()) + static_cast<long long>(m + n));
    std::vector<size_t> missed;
    bool rows_hold = true;
    for (size_t i = 0; i < m; ++i) {
      double below = -kInf, above = -kInf, low = 0.0;
      if (is_finite(p.row_lb[i])) exact::dot2_finish(p.row_lb[i], hi[i], lo[i], 0.0, 0.0, below, low);
      if (is_finite(p.row_ub[i])) {
        exact::dot2_finish(p.row_ub[i], hi[i], lo[i], 0.0, 0.0, above, low);
        above = -above;
      }
      // By comparisons that a sum that is no number fails.
      if (!(below <= kMiss && above <= kMiss)) missed.push_back(i);
      if (!(below <= 1e-6 && above <= 1e-6)) rows_hold = false;
    }
    if (res.lps > 0 && rows_hold && holds(x)) {
      y = std::move(z);
      return done(true);
    }
    if (res.lps >= rounds || missed.empty() || missed.size() > kMaxRows) return done(false);
    if (interrupted() || timer.elapsed() >= time_limit || work::limit_reached()) return done(false);

    // The rows that no earlier round added, over the columns of y.
    std::vector<size_t> fresh;
    for (const size_t i : missed) {
      if (std::none_of(added.begin(), added.end(), [&](const Added& a) { return a.row == i; })) fresh.push_back(i);
    }
    const size_t old = added.size();
    if (!fresh.empty()) {
      std::vector<std::vector<double>> g(fresh.size(), std::vector<double>(n, 0.0));
      for (size_t j = 0; j < n; ++j) {
        for (Index k = p.A.begin(static_cast<Index>(j)); k < p.A.end(static_cast<Index>(j)); ++k) {
          const auto it = std::lower_bound(fresh.begin(), fresh.end(), static_cast<size_t>(p.A.index[k]));
          if (it != fresh.end() && *it == static_cast<size_t>(p.A.index[k]))
            g[static_cast<size_t>(it - fresh.begin())][j] = p.A.value[k];
        }
      }
      work::add(static_cast<long long>(p.A.nnz()));
      std::vector<double> r;
      for (size_t f = 0; f < fresh.size(); ++f) {
        if (!pre.fold_row(g[f], &r)) return done(false);  // merged items
        double big = 0.0;
        for (const double a : r) big = std::max(big, std::abs(a));
        Added a{fresh[f], lp.num_rows() + static_cast<Index>(f), {}, {}};
        for (size_t k = 0; k < r.size(); ++k) {
          if (std::abs(r[k]) <= 1e-12 * big) continue;  // what the steps' rounding left of a cancelled coefficient
          a.index.push_back(static_cast<Index>(k));
          a.value.push_back(r[k]);
        }
        if (a.index.empty()) return done(false);  // no column of y moves the row
        added.push_back(std::move(a));
      }
    }
    std::vector<Index> start{0}, index;
    std::vector<double> value, lower, upper;
    for (size_t k = 0; k < added.size(); ++k) {
      const Added& a = added[k];
      const size_t i = a.row;
      if (!std::binary_search(missed.begin(), missed.end(), i)) continue;
      double h = 0.0, l = 0.0;
      for (size_t t = 0; t < a.index.size(); ++t) exact::dot2_add(h, l, a.value[t], z[static_cast<size_t>(a.index[t])]);
      const double shift = (h - hi[i]) + (l - lo[i]);
      if (!std::isfinite(shift)) return done(false);
      const double in = p.row_ub[i] - p.row_lb[i] > 4.0 * kMargin ? kMargin : 0.0;
      const double rl = is_finite(p.row_lb[i]) ? p.row_lb[i] + shift + in : -kInf;
      const double ru = is_finite(p.row_ub[i]) ? p.row_ub[i] + shift - in : kInf;
      if (k < old) {
        lp.set_row_bounds(a.at, rl, ru);
        continue;
      }
      index.insert(index.end(), a.index.begin(), a.index.end());
      value.insert(value.end(), a.value.begin(), a.value.end());
      start.push_back(static_cast<Index>(index.size()));
      lower.push_back(rl);
      upper.push_back(ru);
    }
    if (!lower.empty()) lp.add_rows(static_cast<Index>(lower.size()), start, index, value, lower, upper);
    opt.time_limit = std::max(1.0, time_limit - timer.elapsed());
    ++res.lps;
    if (lp.solve(opt) != LpStatus::Optimal) {
      if (work::limit_reached()) ++g_orig_lp_stopped;
      return done(false);
    }
    z.assign(lp.x(), lp.x() + z.size());
    x = pre.postsolve(z);
  }
}

}  // namespace

RepairRowsCounts repair_rows_counts() {
  RepairRowsCounts c;
  c.tried = g_repair_tried.load();
  c.held = g_repair_held.load();
  c.left = g_repair_left.load();
  c.lps = g_repair_lps.load();
  c.work = g_repair_work.load();
  return c;
}

SearchOptions::IncumbentCheck incumbent_check(const MipProblem& p, const Presolver& pre, const SolverParams& params,
                                              const Timer& timer, SearchOptions::IncumbentCheck outer, KeptPoint* held) {
  if (outer) {
    return [&pre, outer = std::move(outer)](const std::vector<double>& x, double objective, std::vector<double>* better) {
      if (better) better->clear();
      return outer(pre.postsolve(x), objective, nullptr);
    };
  }
  struct Answer {
    double objective = kInf;  // the LPs' point's in p, kInf: no point of p
    long long work = 0;       // the LPs'
    std::vector<double> y;    // MILP_INC_ORIG_TAKE: that point in the reduced problem's columns; empty: there is none
    RowRepair repair;         // MILP_REPAIR_ROWS; its work is in `work`
  };
  struct Cache {
    std::mutex mu;
    std::map<std::vector<double>, Answer> answers;
  };
  auto cache = std::make_shared<Cache>();
  return [&p, &pre, &params, &timer, held, cache, take = inc_orig_take(), rounds = p.nonlinear() ? 0 : repair_rows()](
             const std::vector<double>& x_reduced, double objective, std::vector<double>* better) {
    if (better) better->clear();
    const auto holds = [&](const std::vector<double>& x) {
      return checked_violation(p, x, kHoldsPostsolved) <= 1e-6 || accept_exact_miss(p, x) <= 1e-6 ||
             misses_by_rounding_alone(p, x);
    };
    const auto keep = [&](const std::vector<double>& x) {  // x holds p: its objective
      const double obj = p.objective(x);
      std::lock_guard<std::mutex> lk(held->mu);
      if (obj < held->objective || (obj == held->objective && x < held->x)) held->objective = obj, held->x = x;
      return obj;
    };
    const std::vector<double> x0 = pre.postsolve(x_reduced);
    const double old_margin = 1e-6 * std::max(1.0, std::abs(objective));
    const auto no_worse = [&](double obj) {
      return obj <= objective + old_margin && obj_margin_holds(p, params, 0.0, 0.0, "incumbent-check", obj, objective,
                                                               objective, old_margin, x0, {});
    };
    if (holds(x0)) {
      keep(x0);
      return true;
    }
    double exact_steps = kInf;
    if (pre.has_exact_steps()) {  // MILP_SUBST_ROUNDOFF, as postsolve_result
      const std::vector<double> x = pre.postsolve(x_reduced, true);
      if (holds(x)) exact_steps = keep(x);
      if (no_worse(exact_steps)) return true;
    }
    const auto verdict = [&](const Answer& a) {
      count_repair(a.repair);
      if (no_worse(a.objective)) {
        if (better && a.objective < objective - old_margin) *better = a.y;
        return true;
      }
      std::lock_guard<std::mutex> lk(held->mu);
      held->refused_objective = std::min({held->refused_objective, a.objective, exact_steps});
      return false;
    };
    const MipProblem& q = pre.reduced();
    std::vector<double> key;
    for (Index j = 0; j < q.num_cols(); ++j) {
      if (q.is_int[j]) key.push_back(std::round(x_reduced[static_cast<size_t>(j)]));
    }
    for (Index j = 0; j < p.num_cols(); ++j) {
      if (p.is_int[j]) key.push_back(std::round(x0[static_cast<size_t>(j)]));
    }
    {
      std::lock_guard<std::mutex> lk(cache->mu);
      if (const auto it = cache->answers.find(key); it != cache->answers.end()) {
        // MILP_ORIG_LP_WORK: LPs that would not have ended within what is left of this caller's work limit are run
        // again, up to it: its answer and its count do not depend on whether another thread asked first either.
        const long long left = work::limit_left();
        if (left < 0 || it->second.work < left) {
          work::add(it->second.work);  // whichever thread asked first: the count does not depend on it
          return verdict(it->second);
        }
      }
    }
    // Past the time limit or interrupted the LPs may end without a verdict. A last try while there is no point to answer
    // with (polish_point gives it a second), none after that.
    const auto late = [&] { return interrupted() || timer.elapsed() >= params.time_limit; };
    if (late()) {
      std::lock_guard<std::mutex> lk(held->mu);
      if (!held->x.empty()) return false;
    }
    Answer ans;
    const long long before = work::now();
    std::vector<double> y = x_reduced;
    std::unique_ptr<DualSimplex> small;  // MILP_REPAIR_ROWS: the LP that gave y
    if (polish_point(q, timer, params.time_limit, y, 1e-9, nullptr, nullptr, rounds > 0 ? &small : nullptr)) {
      std::vector<double> x = pre.postsolve(y);
      bool ok = holds(x);
      if (!ok && small) {
        ans.repair = repair_missed_rows(p, pre, timer, params.time_limit, rounds, *small, holds, y, x);
        ok = ans.repair.held;
      }
      small.reset();
      if (ok) ans.objective = keep(x);
      if (take && ans.objective < kInf) {
        // Not a point whose postsolved one costs more than it does itself: the search would claim its own objective.
        const double own = q.objective(y);
        if (ans.objective <= own + 1e-6 * std::max(1.0, std::abs(own))) ans.y = std::move(y);
      }
    }
    for (const double tol : {1e-9, 1e-6}) {  // as refused_check
      if (ans.objective < kInf) break;
      std::vector<double> x = x0;
      if (polish_point(p, timer, params.time_limit, x, tol)) ans.objective = keep(x);
    }
    if (ans.objective == kInf && (late() || work::limit_reached())) {  // no verdict to keep
      count_repair(ans.repair);
      return false;
    }
    ans.work = work::now() - before;
    std::lock_guard<std::mutex> lk(cache->mu);
    const size_t size = key.size() + (take ? static_cast<size_t>(q.num_cols()) : 0) + 1;
    if ((cache->answers.size() + 1) * size > (1u << 22)) cache->answers.clear();  // ~32 MB of keys and points
    return verdict(cache->answers.emplace(std::move(key), std::move(ans)).first->second);
  };
}

void answer_held(const MipProblem& p, const Logger& log, const KeptPoint& held, MipResult* mr) {
  if (held.x.empty() || mr->status == Status::Optimal || mr->status == Status::Infeasible ||
      mr->status == Status::Unbounded || (mr->has_solution && !(held.refused_objective < mr->objective)))
    return;
  if (mr->has_solution) {
    log.log(1, "The answer is the best point of the original problem that the search checked, objective %.10g against "
            "%.10g (MILP_INC_ORIG)\n", p.display_sense * held.objective, p.display_sense * mr->objective);
  } else {
    log.log(1, "The search has no solution; the answer is the best point of the original problem that it checked, "
            "objective %.10g (MILP_INC_ORIG)\n", p.display_sense * held.objective);
  }
  mr->has_solution = true;
  mr->x = held.x;
  mr->objective = held.objective;
  mr->bound = std::min(mr->bound, held.objective);
}

bool held_beats_optimal(const MipProblem& p, const SolverParams& params, const KeptPoint& held, const MipResult& mr) {
  const double best = held.refused_objective;
  if (!is_finite(best) || mr.status != Status::Optimal || !mr.has_solution) return false;
  const double margin = 1e-6 * std::max(1.0, std::abs(best));
  return mr.objective > best + margin ||
         !obj_margin_holds(p, params, mr.claimed, 0.0, "held-point", mr.objective, best, best, margin, mr.x, held.x);
}

void round_postsolved(const MipProblem& p, const SolverParams& params, const Timer& timer, const Logger& log,
                      MipResult* mr) {
  const double time_limit = params.time_limit;
  if (!mr->has_solution) return;
  std::vector<double> y = mr->x;
  bool moved = false;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j] && y[j] != std::round(y[j])) y[j] = std::round(y[j]), moved = true;
  }
  if (!moved) return;
  const double scale = std::max(1.0, std::abs(mr->objective));
  auto take = [&](std::vector<double>& z) {
    const double obj = p.objective(z);
    if (!(obj <= mr->objective + 1e-6 * scale)) return false;
    // MILP_OBJ_MARGIN: only where OPTIMAL claims something (a search stopped at a limit takes the rounded point as
    // before; its bound follows below).
    if (mr->status == Status::Optimal &&
        !obj_margin_holds(p, params, mr->claimed, mr->objective - mr->bound, "postsolve-round", obj, mr->objective,
                          mr->objective, 1e-6 * scale, z, mr->x))
      return false;
    log.log(2, "Postsolved solution: integers rounded (MILP_INT_SLACK_ORIG), objective %.10g against %.10g\n",
            p.display_sense * obj, p.display_sense * mr->objective);
    mr->x = std::move(z);
    mr->objective = obj;
    mr->bound = std::min(mr->bound, obj);
    return true;
  };
  if (checked_violation(p, y, kHoldsRounded) <= 1e-6 && take(y)) return;
  for (const double tol : {1e-9, 1e-6}) {
    std::vector<double> z = y;
    if (polish_point(p, timer, time_limit, z, tol)) {
      take(z);
      return;
    }
  }
}

std::vector<double> postsolved_start(const MipProblem& p, const Presolver& pre, const Timer& timer, double time_limit,
                                     const std::vector<double>& reduced_x) {
  return start_of(p, timer, time_limit, pre.postsolve(reduced_x));
}

std::vector<double> start_of(const MipProblem& p, const Timer& timer, double time_limit, std::vector<double> x) {
  if (static_cast<Index>(x.size()) != p.num_cols()) return {};
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) x[j] = std::round(x[j]);
  }
  if (checked_violation(p, x, kHoldsStart) <= 1e-6 || polish_point(p, timer, time_limit, x)) return x;
  return {};
}

}  // namespace milp
