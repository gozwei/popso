#pragma once
// Has a model an improving ray, however little it gains? Asked of the model's own data in exact arithmetic: by
// MILP_UNBD_ORIG and MILP_LP_BAND_RAY of the model as it was given (solver.cpp), by MILP_NODE_BAND_RAY of the problem a
// search solves (branch_and_bound.cpp). Linear problems only: the cone of another says nothing.

#include <atomic>

#include "milp/core/timer.hpp"
#include "milp/lp/recession.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

// The ray of p's own recession cone, if it has one: in exact arithmetic, or (exact false) by the LP over a cone that is
// too large for that. any_gain: recession_ray's, and then the LP's ray counts only as exact arithmetic confirms it over its
// own columns (else Undecided, and unconfirmed is set); the exact cone takes a ray of any gain. The work is that of all.
// settle (MILP_UNBD_CONFIRM, T-1296; with any_gain): it is confirmed by recession_ray_settle, at any length, the exact parts
// end at the time limit too, and unsettled is set where the ray is neither confirmed nor refuted.
struct ModelCone {
  RecessionResult cone;
  bool exact = false, unconfirmed = false, unsettled = false;
};
ModelCone model_cone(const MipProblem& p, const SolverParams& params, const Timer& timer, bool any_gain,
                     const std::atomic<bool>* stop = nullptr, bool settle = false);

// A column that is an improving ray by itself (by the signs of its entries, its cost and the open sides), or -1.
Index single_column_ray(const MipProblem& p);

}  // namespace milp
