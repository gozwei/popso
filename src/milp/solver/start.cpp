#include "milp/solver/start.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "milp/core/interrupt.hpp"
#include "milp/core/work.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/solver/answer_check.hpp"
#include "milp/solver/quad_answer.hpp"
#include "milp/solver/quad_point.hpp"
#include "milp/solver/start_replan.hpp"

namespace milp {

namespace {

std::string format(const char* fmt, double a, double b = 0.0, double c = 0.0) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), fmt, a, b, c);
  return buf;
}

// MILP_START_REPLAN: one sub-MIP on the neighbourhood of the plan's violated rows (start_replan.hpp), after the
// completion `done` failed. `lim`: the completion's limits, begun at the timer's t0; the attempt has what is left of
// them. Only a point that p holds comes out of it (out->x), no bound and no fixing.
bool replan_start(const MipProblem& p, const std::vector<double>& start, SubMipLimits lim, const SubMipStats& done,
                  const Timer& timer, double t0, long long work_stop, StartOutcome* out) {
  constexpr double kTol = 1e-6;
  const long long work0 = work::now();
  const double begun = timer.elapsed();
  const work::StopScope stop(work_stop);
  ReplanHood h;
  SubMipStats sub;
  // Why no sub-MIP may start (null: it may). A completion that a limit ended may have a solution, and left no budget.
  auto spent = [&]() -> const char* {
    if (interrupted()) return "interrupted";
    if (!done.exhausted || done.nodes >= lim.node_limit || work::stop_reached() ||
        (lim.iteration_limit >= 0 && done.lp_iterations >= lim.iteration_limit) ||
        !(timer.elapsed() - t0 < lim.time_limit)) {
      return "the completion used up the start's limits";
    }
    return nullptr;
  };
  const char* why = spent();
  if (!why) {
    ReplanCaps caps;
    caps.work = work::stop_left();
    h = replan_hood(p, start, caps);
    why = h.refused ? h.refused : spent();
  }
  if (!why) {
    lim.node_limit -= done.nodes;
    if (lim.iteration_limit >= 0) lim.iteration_limit -= done.lp_iterations;
    lim.time_limit -= timer.elapsed() - t0;
    lim.solution_limit = 1;  // a plan soon: the search improves it
    lim.stats = &sub;
    std::vector<double> sol;
    if (!solve_sub_mip(p, h.lb, h.ub, kInf, lim, sol)) {
      why = sub.exhausted ? "no feasible plan in the neighborhood" : "its sub-MIP ended at a limit";
    } else if (!(p.max_violation(sol) <= kTol && p.max_violation_exact(sol, 0.0) <= kTol &&
                 std::isfinite(p.objective(sol)))) {
      why = "its point does not hold the model";
    } else {
      out->x = std::move(sol);
    }
  }
  char buf[512];
  std::snprintf(buf, sizeof buf,
                "Start replan: %s; %d violated rows, %d values outside their bounds; %d levels, %d of %d integers free; "
                "neighborhood work %lld; sub-MIPs %d, nodes %lld, LP iterations %lld; work %lld, %.3fs",
                why ? why : "repaired", static_cast<int>(h.violated_rows), static_cast<int>(h.moved), h.levels,
                static_cast<int>(h.free_ints), static_cast<int>(h.ints), h.work, static_cast<int>(sub.solves),
                static_cast<long long>(sub.nodes), static_cast<long long>(sub.lp_iterations), work::now() - work0,
                timer.elapsed() - begun);
  out->replan = buf;
  return !why;
}

}  // namespace

StartOutcome prepare_start(const MipProblem& p, const std::vector<double>& start, const SolverParams& params,
                           const Timer& timer, bool exact_rows, bool replan, long long work_stop) {
  StartOutcome out;
  const Index n = p.num_cols();
  if (static_cast<Index>(start.size()) != n) {
    out.message = "Start solution: wrong number of values; ignored";
    return out;
  }
  constexpr double kTol = 1e-6;
  Index given = 0, ints = 0, ints_given = 0;
  for (Index j = 0; j < n; ++j) {
    const bool g = !std::isnan(start[j]);
    given += g;
    if (p.is_int[j]) ++ints, ints_given += g;
  }
  if (given == 0) {
    out.message = "Start solution: no values given; ignored";
    return out;
  }
  std::string prefix;
  if (given == n) {
    const double viol = exact_rows ? p.max_violation_exact(start, 0.0) : p.max_violation(start);
    if (viol <= kTol) {
      out.x = start;
      out.message = format("Start solution: feasible, objective %.10g", p.display_sense * p.objective(start));
      return out;
    }
    prefix = format("Start solution: infeasible (violation %.3g)", viol);
  } else {
    prefix = format("Start solution: partial (%.0f of %.0f values)", given, n);
  }
  if (ints == 0) {
    out.message = prefix + "; ignored (the model has no integer variables)";
    return out;
  }
  if (ints_given == 0) {
    out.message = prefix + "; ignored (no integer values given)";
    return out;
  }
  // Fix the given integers (rounded, within bounds) and complete the rest.
  std::vector<double> lb = p.col_lb, ub = p.col_ub;
  for (Index j = 0; j < n; ++j) {
    if (!p.is_int[j] || std::isnan(start[j])) continue;
    const double v = std::clamp(std::round(start[j]), lb[j], ub[j]);
    lb[j] = ub[j] = v;
  }
  SubMipLimits lim;
  lim.node_limit = 1000;
  const double t0 = timer.elapsed();
  const double remaining = params.time_limit - t0;
  lim.time_limit = std::max(0.0, std::min(5.0, 0.1 * remaining));
  lim.mem_limit_mb = static_cast<int>(std::clamp<long long>(params.mem_limit_mb, 1, 256));
  // Deterministic mode: an iteration budget makes the outcome independent of timing. The time limit is the run's
  // deadline, and the sub-MIP's own heuristics have no clock caps (SubMipLimits::deterministic); MILP_DET_NO_CLOCK=0:
  // the 5 s cap above stays as a safeguard, as before (T-0055: a cap that binds on a slower machine only).
  if (params.deterministic) {
    lim.iteration_limit = 200000;
    static const bool no_clock = [] {
      const char* v = std::getenv("MILP_DET_NO_CLOCK");
      return !v || std::atof(v) > 0;
    }();
    if (no_clock) {
      lim.time_limit = std::max(0.0, remaining);
      lim.deterministic = true;
    }
  }
  SubMipStats done;
  lim.stats = &done;
  std::vector<double> sol;
  if (lim.time_limit > 0.0 && solve_sub_mip(p, lb, ub, kInf, lim, sol) && p.max_violation(sol) <= kTol) {
    out.x = std::move(sol);
    out.message = prefix + format("; completed with %.0f of %.0f integers fixed, objective %.10g", ints_given, ints,
                                  p.display_sense * p.objective(out.x));
    return out;
  }
  if (replan && given == n && replan_start(p, start, lim, done, timer, t0, work_stop, &out)) {
    out.replanned = true;
    out.message = prefix + format("; repaired by replanning its violated rows, objective %.10g (MILP_START_REPLAN)",
                                  p.display_sense * p.objective(out.x));
    return out;
  }
  out.message = prefix + "; could not be completed to a feasible solution, ignored";
  return out;
}

bool start_complete(const std::vector<double>& start) {
  return std::all_of(start.begin(), start.end(), [](double v) { return std::isfinite(v); });
}

QuadStart check_quad_start(const Model& model, const std::vector<double>& start) {
  QuadStart out;
  out.x = start;
  const Index n = model.num_cols();
  if (start.empty() || static_cast<Index>(start.size()) != n ||
      std::any_of(start.begin(), start.end(), [](double v) { return std::isnan(v); })) {
    return out;
  }
  // What it misses, as text; empty: it holds.
  const auto missed = [&](const std::vector<double>& x) {
    constexpr double kTol = 1e-6;
    std::string s = check_quad_answer_twice(model, x).text(model);
    const double logical = model.has_logical() && start_complete(x) ? model.violation(x).logical : 0.0;
    if (!(logical <= kTol)) s += (s.empty() ? "" : ", ") + format("a logical constraint by %.4g", logical);
    return s;
  };
  const std::string miss = missed(start);
  const std::string objective = format("%.10g", model.objective_value(start));
  if (miss.empty()) {
    out.verdict = QuadStart::Verdict::Holds;
    out.message = "Start solution: feasible, objective " + objective;
    return out;
  }
  const std::string prefix = "Start solution: infeasible, it misses " + miss + "; its objective " + objective + " bounds nothing";
  RoundedPoint whole = round_integers(model, start);
  if (whole.moved && missed(whole.x).empty()) {
    out.verdict = QuadStart::Verdict::Rounded;
    out.x = std::move(whole.x);
    out.message = prefix + format("; with its integers rounded it holds, objective %.10g", model.objective_value(out.x));
    return out;
  }
  Index kept = 0;
  for (Index j = 0; j < n; ++j) {
    if (is_integral_type(model.col_type[j]) && std::isfinite(start[j])) ++kept;
    else out.x[j] = std::numeric_limits<double>::quiet_NaN();
  }
  if (kept == 0 || kept == n) {
    out.verdict = QuadStart::Verdict::Dropped;
    out.x.clear();
    out.message = prefix + "; ignored";
    return out;
  }
  out.verdict = QuadStart::Verdict::Integers;
  out.message = prefix + format("; its integer values (%.0f) are kept as a partial start", kept);
  return out;
}

bool start_beats_enabled() {
  const char* e = std::getenv("MILP_START_BEATS");
  return !e || !*e || std::atoi(e) > 0;  // on by default since T-1422
}

bool start_beats_answer(const Model& model, const SolverParams& params, const std::vector<double>& start, bool absolute,
                        SolveResult& r, const Logger& log) {
  constexpr double kClosed = 1e-6;  // what a search closes within, as its tolerance on the objective's epigraph row
  constexpr double kExact = 1e-9;
  if (!start_beats_enabled() || !model.objectives.empty() || start.empty() ||
      static_cast<Index>(start.size()) != model.num_cols() || !start_complete(start)) {
    return false;
  }
  if (r.status == Status::Infeasible || r.status == Status::Unbounded || r.status == Status::InfeasibleOrUnbounded ||
      r.status == Status::NonConvex) {
    return false;
  }
  if (r.has_solution && r.x.size() != start.size()) return false;
  const double sense = model.sense == ObjSense::Maximize ? -1.0 : 1.0;
  const std::vector<double> x = round_integers(model, start).x;
  const auto largest_term = [&](const std::vector<double>& y) {
    double v = std::abs(model.obj_offset);
    for (size_t j = 0; j < y.size(); ++j) v = std::max(v, std::abs(model.obj[j] * y[j]));
    for (size_t k = 0; k < model.q_val.size(); ++k) {
      const size_t i = static_cast<size_t>(model.q_row[k]), j = static_cast<size_t>(model.q_col[k]);
      v = std::max(v, std::abs((i == j ? 0.5 : 1.0) * model.q_val[k] * y[i] * y[j]));
    }
    return v;
  };
  // In the minimization's sense: the start's objective, the answer's and its bound.
  const double z = sense * model.exact_objective_value(0, x), bound = sense * r.bound;
  const double own = r.has_solution ? sense * model.exact_objective_value(0, r.x) : kInf;
  if (!std::isfinite(z) || std::isnan(own)) return false;
  const double size = std::abs(r.has_solution ? own : z);
  const double term = r.has_solution ? std::max(largest_term(x), largest_term(r.x)) : largest_term(x);
  const double allowed = std::max({params.mip_abs_gap, params.mip_rel_gap * (absolute ? std::max(1.0, size) : size),
                                   kClosed * std::max(1.0, size)}) +
                         4.0 * (std::nextafter(term, kInf) - term);
  if (!(own - z > allowed)) return false;
  if (r.status != Status::Optimal && !(bound - z > allowed)) return false;  // the search had not come that far
  if (!check_quad_answer(model, x).holds() || !(quad_point_miss(model, x).miss <= kExact)) return false;
  if (model.has_logical() && !(model.violation(x).logical <= kExact)) return false;
  const std::string objective = r.has_solution ? format("%.10g", r.objective) : "none";
  log.log(1, "WARNING: the start holds on the model with objective %.10g, and the answer (%s, objective %s, bound %.10g) is "
             "worse by more than its tolerances (%.3g): the start is the solution, the status is numerical trouble "
             "(MILP_START_BEATS)\n",
          sense * z, to_string(r.status), objective.c_str(), r.bound, allowed);
  r.status = Status::NumericalError;
  r.has_solution = true;
  r.x = x;
  r.objective = sense * z;
  if (!(bound <= z)) r.bound = -sense * kInf;
  if (!(sense * r.stats.root_bound <= z)) r.stats.root_bound = -sense * kInf;
  r.row_dual.clear(), r.reduced_cost.clear();
  r.has_duals = false;
  return true;
}

}  // namespace milp
