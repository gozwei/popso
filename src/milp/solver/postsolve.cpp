#include "milp/solver/postsolve.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include "milp/lp/simplex.hpp"

namespace milp {

bool polish_point(const MipProblem& p, const Timer& timer, double time_limit, std::vector<double>& x,
                  double primal_tol) {
  std::vector<double> lb = p.col_lb, ub = p.col_ub;
  bool any_cont = false;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) lb[j] = ub[j] = std::round(x[j]);
    else any_cont = true;
  }
  std::vector<double> y = x;
  if (any_cont) {
    DualSimplex lp;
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
    if (lp.solve(opt) != LpStatus::Optimal) return false;
    y.assign(lp.x(), lp.x() + p.num_cols());
  } else {
    for (Index j = 0; j < p.num_cols(); ++j) y[j] = lb[j];
  }
  if (!(p.max_violation(y) <= 1e-6)) return false;
  x = std::move(y);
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

}  // namespace

bool postsolve_result(const MipProblem& p, const Presolver& pre, const SolverParams& params, const Timer& timer,
                      const Logger& log, MipResult* mr) {
  if (!mr->has_solution) return true;
  const std::vector<double> reduced = mr->x;
  mr->x = pre.postsolve(mr->x);
  double viol = p.max_violation(mr->x);
  const double scale = std::max(1.0, std::abs(mr->objective));
  if (!(viol <= 1e-6)) {
    // First in the reduced problem: the integers fixed, the continuous columns re-solved at a tight tolerance.
    // The postsolved point then misses the original rows by correspondingly less, and the LP is the small
    // one (supportcase12 at its time limit: a point 7e-6 off, the repair LP over the original 166781 x 799616
    // model had 1 s left and failed, and the run ended without any solution although the search held one).
    // The repair LP may run past the time limit by a twentieth of it (2-10 s; MILP_REPAIR_GRACE seconds):
    // without the repair the run returns no solution at all.
    std::vector<double> xr = reduced;
    const double t0 = timer.elapsed();
    double grace = std::clamp(0.05 * params.time_limit, 2.0, 10.0);
    if (const char* v = std::getenv("MILP_REPAIR_GRACE")) grace = std::atof(v);
    if (polish_point(pre.reduced(), timer, std::max(params.time_limit, t0 + grace), xr, 1e-9)) {
      std::vector<double> x2 = pre.postsolve(xr);
      const double v2 = p.max_violation(x2);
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
  if (!(viol <= 1e-6)) {
    // The polished point rounds the integers exactly, so its objective may differ from the
    // presolved one by round-off (n5-3: 8429 vs 8428.999991). Accept it within a relative 1e-6,
    // and at any objective when the search stopped at a limit (a feasible point beats none).
    std::vector<double> fixed = mr->x;
    const bool polished = polish_point(p, timer, params.time_limit, fixed);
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
      if (!polish_point(p, timer, params.time_limit, fixed, tol)) continue;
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
  }
  mr->objective = obj;
  mr->bound = std::min(mr->bound, obj);
  return true;
}

bool refused_point_holds(const MipProblem& p, const Presolver& pre, const SolverParams& params, const Timer& timer,
                         const Logger& log, const MipResult& mr) {
  if (mr.refused_x.empty()) return false;
  if (!mr.has_solution) {
    // No solution at all, though the reduced problem had points within its tolerance: the configuration p's
    // tolerance admits may be one the reduced rows exclude, and none of the refused points need be it
    // (near_integral 1077001/1633: the refused points miss p by 2.2e-4 rounded, the optimum within 1e-6 is
    // another configuration). Not after a time or memory limit (the re-solve would have nothing left). After the
    // node limit the re-solve has nothing left either and is not run (solver.cpp, solve_without_presolve), but the
    // reduced problem's bound is not reported for p.
    if (mr.status != Status::Infeasible && mr.status != Status::NumericalError && mr.status != Status::NodeLimit)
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
  return false;
}

bool int_slack_orig() {
  const char* v = std::getenv("MILP_INT_SLACK_ORIG");
  return !v || std::atoi(v) != 0;  // the default since T-0253; =0 off
}

std::function<double(const std::vector<double>&)> refused_check(const MipProblem& p, const Presolver& pre,
                                                                const Timer& timer, double time_limit,
                                                                std::function<double(const std::vector<double>&)> outer) {
  if (outer) {
    return [&pre, outer = std::move(outer)](const std::vector<double>& x) { return outer(pre.postsolve(x)); };
  }
  struct Cache {
    std::mutex mu;
    std::map<std::vector<double>, double> answers;
  };
  auto cache = std::make_shared<Cache>();
  return [&p, &pre, &timer, time_limit, cache](const std::vector<double>& x_reduced) {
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
    for (const double tol : {1e-9, 1e-6}) {
      std::vector<double> x = x0;
      if (!polish_point(p, timer, time_limit, x, tol)) continue;
      ans = p.objective(x);
      break;
    }
    std::lock_guard<std::mutex> lk(cache->mu);
    if ((cache->answers.size() + 1) * (key.size() + 1) > (1u << 22)) cache->answers.clear();  // ~32 MB of keys
    cache->answers.emplace(std::move(key), ans);
    return ans;
  };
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
  if (p.max_violation(y) <= 1e-6 && take(y)) return;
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
  if (p.max_violation(x) <= 1e-6 || polish_point(p, timer, time_limit, x)) return x;
  return {};
}

}  // namespace milp
