#include "milp/solver/gap_check.hpp"

#include <algorithm>
#include <cmath>

#include "milp/core/log.hpp"
#include "milp/qp/miqp.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

double relative_gap(const SolveResult& r) {
  if (!r.has_solution || !std::isfinite(r.bound)) return kInf;
  const double diff = std::abs(r.objective - r.bound);
  if (r.gap_within_abs) return 0.0;
  return diff == 0.0 ? 0.0 : diff / std::max(std::abs(r.objective), 1e-10);
}

bool gap_left_open(const Model& model, const SolverParams& params, const SolveResult& r) {
  // Several objectives: the first objective's distance to its bound is the room the later stages used.
  if (r.status != Status::Optimal || !r.has_solution || !model.objectives.empty()) return false;
  if (!std::isfinite(r.objective)) return false;
  const double ahead = model.sense == ObjSense::Maximize ? r.bound - r.objective : r.objective - r.bound;
  if (std::isnan(ahead)) return true;
  const double v = std::abs(r.objective);
  // MILP_SPATIAL_GAP (T-0863): the nonconvex route's measure (SolveResult::gap_ruled), as its status follows it.
  if (r.gap_ruled) return ahead > std::max(params.mip_abs_gap, std::max(params.mip_rel_gap, 1e-6) * std::max(1.0, v));
  const double allowed =
      std::max({params.mip_abs_gap, params.mip_rel_gap * std::max(v, 1e-10), 1e-9 * std::max(1.0, v)});
  return ahead > allowed;
}

bool refuse_open_gap(const Model& model, const SolverParams& params, SolveResult& r, const Logger& log) {
  if (!r.oa_exact || !gap_left_open(model, params, r)) return false;
  log.log(1, "WARNING: the outer approximation left a gap of %.4g, above the requested %.4g: objective %.10g, bound %.10g. "
             "Not proven optimal: the status is numerical trouble\n",
          relative_gap(r), params.mip_rel_gap, r.objective, r.bound);
  r.status = Status::NumericalError;
  return true;
}

void gap_report(const Model& model, const SolverParams& params, SolveResult& r) {
  const Logger log(params.verbosity);
  refuse_open_gap(model, params, r, log);
  r.gap_open = gap_left_open(model, params, r);
  r.gap_within_abs = miqp_gap_bound_enabled() && model.has_quadratic() && model.num_integers() > 0 && r.has_solution &&
                     std::abs(r.objective - r.bound) <= params.mip_abs_gap;
  if (!r.gap_open) return;
  log.log(1, "WARNING: the gap reached is %.4g, above the requested %.4g: objective %.10g, bound %.10g. The final "
             "cleanup of the solution, or rounding in large sums, can move the objective after the search has closed its gap; "
             "status unchanged\n",
          relative_gap(r), params.mip_rel_gap, r.objective, r.bound);
}

}  // namespace milp
