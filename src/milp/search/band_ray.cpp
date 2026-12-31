#include "milp/search/band_ray.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "milp/core/interrupt.hpp"

namespace milp {

ModelCone model_cone(const MipProblem& p, const SolverParams& params, const Timer& timer, bool any_gain,
                     const std::atomic<bool>* stop, bool settle) {
  const DeadlineScope deadline(settle ? params.time_limit - timer.elapsed() : kInf);
  ModelCone c{recession_ray_exact(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub, settle)};
  c.exact = c.cone.verdict != RecessionResult::Verdict::Undecided;
  if (c.exact) return c;
  const long long work = c.cone.work;
  LpOptions lo;
  lo.tol = params.tol;
  lo.time_limit = std::max(0.0, params.time_limit - timer.elapsed());
  lo.iteration_limit = 10000 + 10 * (static_cast<long long>(p.num_rows()) + p.num_cols());  // as the search's own cone
  lo.stop = stop;
  c.cone = recession_ray(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub, lo, params.seed, any_gain);
  c.cone.work += work;
  if (any_gain && c.cone.verdict == RecessionResult::Verdict::Ray) {
    RecessionResult e = settle ? recession_ray_settle(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub, c.cone.ray)
                               : recession_ray_confirm(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub, c.cone.ray);
    c.unsettled = settle && e.verdict == RecessionResult::Verdict::Undecided;
    c.cone.work += e.work;
    c.unconfirmed = e.verdict != RecessionResult::Verdict::Ray;
    if (c.unconfirmed) c.cone.verdict = RecessionResult::Verdict::Undecided;
    c.cone.ray = std::move(e.ray);
  }
  return c;
}

Index single_column_ray(const MipProblem& p) {
  for (Index j = 0; j < p.num_cols(); ++j) {
    const double c = p.cost[j];
    if (c == 0.0 || !std::isfinite(c)) continue;
    const bool up = c < 0.0;
    if (is_finite(up ? p.col_ub[j] : p.col_lb[j])) continue;
    bool open = true;
    for (Index k = p.A.begin(j); k < p.A.end(j) && open; ++k) {
      const double a = p.A.value[k];
      const Index i = p.A.index[k];
      open = a == 0.0 || !is_finite((a > 0.0) == up ? p.row_ub[i] : p.row_lb[i]);
    }
    if (open) return j;
  }
  return -1;
}

}  // namespace milp
