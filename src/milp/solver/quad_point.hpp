#pragma once
// MILP_QC_POINT (T-0797; 1: on; unset or 0: off; read per call): the point that the outer approximation returns for a model
// with quadratic constraints.
//
// The search judges a quadratic row relative to the sum of its terms (QuadRow::violation), so with terms of 1e4 a point can
// be OPTIMAL and miss the row by 1e-3: 17 of 482 generated models, in ordinary units. Every other part of the solver (linear
// rows, bounds, the conic method's point, the check of the returned point) asks for 1e-6, absolute. With the switch on
// the returned point is measured so, without rounding error, and a point that misses is corrected:
//   Newton's method on the rows. Each round moves the point by the least that satisfies every row with the quadratic
//   ones replaced by their tangents at it (an LP in the movement; the integer columns stay at their rounded values). Of
//   two movements about as long it takes the one that costs the objective less. A convex row is missed by the square of
//   the movement after that, so one or two rounds do. A row that holds within the tolerance only is kept from getting
//   worse, not made exact.
// The objective of the corrected point is its own, and the bound stays the search's. The status OPTIMAL stays only if the
// point then holds and its objective is within the requested gap of that bound, also where the gap was open before;
// otherwise it is NUMERIC, with the point. A point that holds as it is stays as it is, to the last bit.
// The correction may take up to 1 s after the time limit. The route for models that are not convex (solve_spatial
// in solver.cpp: McCormick terms in the same search) does not come here: its points are not corrected.

#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/types.hpp"

namespace milp {

class Logger;
class Timer;
struct SolveResult;
struct SolverParams;

bool quad_point_enabled();

// The worst miss of a row (quadratic terms included) or a bound at x, the rows summed without rounding error. `holds`: no
// miss is above 1e-6 and 4 ulp of the row's largest term at x, the same rule as for linear rows (answer_check.hpp, value 4):
// a row with a term of 1e10 has no double point nearer than that.
struct QuadPointMiss {
  double miss = 0.0;
  Index row = -1;  // the row of the worst miss; -1: a bound, or none
  bool holds = true;
};
QuadPointMiss quad_point_miss(const Model& model, const std::vector<double>& x);

// Moves x onto model's rows and bounds as described above. False, and x as it was, if no point that holds was found. A
// model without logical constraints.
struct QuadPointFix {
  int rounds = 0;
  long long pivots = 0;
};
bool bring_back_quad_point(const Model& model, std::vector<double>& x, double time_limit, QuadPointFix* fix = nullptr);

// The switch's whole effect on an answer r for model: nothing without the switch, a solution or a miss.
void settle_quad_point(const Model& model, const SolverParams& params, SolveResult& r, const Timer& timer,
                       const Logger& log);

}  // namespace milp
