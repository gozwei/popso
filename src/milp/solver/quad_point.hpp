#pragma once
// MILP_QC_POINT (T-0797; the default since T-0798, 0: off; read per call): the point that the outer approximation returns
// for a model with quadratic constraints.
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
// in solver.cpp: McCormick terms in the same search) comes here once, with its final point (T-0798): a correction inside one
// of its parts moved a point that the last part then changed again.

#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/types.hpp"

namespace milp {

class Logger;
class Timer;
struct QuadRow;
struct SolveResult;
struct SolverParams;

bool quad_point_enabled();

// MILP_QP_BRING_BACK (T-0949; the default since T-0985, 0: off; read per call). Two parts, both for models with
// quadratic terms only (linear models reach neither: solve_ordinary sends only a model with a quadratic objective or
// quadratic rows to solve_quadratic_checked, and the users of quad_point_miss and bring_back_quad_point are the outer
// approximation's point, its ray and the nonconvex route's point):
//  - The miss of a row below is computed with its side subtracted inside the exact sum of its terms: row_lb - sum and
//    sum - row_ub, each rounded once. Without the switch the sum is rounded to a double first and the side subtracted
//    from that, which resolves a miss only to half an ulp of the side: 2.4e-4 at BOYD1's sides of 3.75e12, where the
//    answer's check (quad_answer.hpp, which subtracts inside the sum) refuses a miss of 1.5e-5. The point was then said
//    to hold here and not there: one round of bring_back_quad_point left 10 of BOYD1's 18 rows missed. With it "4 ulp"
//    below is 4 ulp of the term itself, the check's allowance; without it 4 eps times the term, which is 4 to 8 ulp of it,
//    so a point could hold here and not there again (a row of terms of 1.9e11 missed by 1.5e-4: 1.7e-4 allowed here, 1.2e-4
//    there). This part acts in every user of quad_point_miss and bring_back_quad_point (MILP_QC_POINT,
//    MILP_QUAD_RAY_POINT, MILP_SPATIAL_POINT).
//  - An OPTIMAL answer whose point the answer's check refuses (MILP_ANSWER_EXACT_QUAD, solve_quadratic_checked in
//    solver.cpp) is brought back onto the rows (bring_back_quad_point) before anything else is tried; the moved point is
//    taken if the check passes it and its own objective is within the requested gap of the bound (a bound it beats by
//    less than that becomes the objective), else the answer goes on as without the switch. The convex QPs BOYD1 and
//    BOYD2 (Maros-Meszaros) were OPTIMAL at points that miss rows by 0.0299 and 7.07e-4 (the barrier's residual is
//    relative to the sides, up to 3.75e12), and NUMERIC since the check: with the switch, OPTIMAL at points that hold.
bool quad_bring_back_enabled();

// MILP_QC_SIDE_CAP (T-0956; on by default since T-1304, 0: off; read per call; for the point settle_quad_point below returns,
// the outer approximation's and the nonconvex route's): the 4 ulp of a row's largest term that MILP_QC_POINT allows are
// allowed only up to 1e-6 (1 + |side|), for linear rows too. Far out those ulps excuse any miss: an infeasible model with a
// sum of two squares was OPTIMAL at a point 2.4e9 out that breaks the row by 1.2e4, a quarter of 1 + |side|. A point that
// holds only by its terms' rounding is brought back onto the rows by the same rule; if none is found, OPTIMAL becomes NUMERIC.
// It is the measure of T-0991 (see settle_quad_point), whether or not the conic method claimed the model infeasible.
bool quad_side_cap_enabled();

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

// MILP_QUAD_RAY_POINT=2 (T-1298): the same for a model that is feasible only just, its quadratic rows convex towards their
// finite side. Where a quadratic row's least value over the other rows is its side, its tangent at the points sought is
// parallel to the others, and the steps above stall (misses of 0.003 to 6e3 after twelve rounds). Here each round moves x by
// the QP that makes the most missed quadratic row least, its curvature kept, over the linear rows, the bounds and the other
// quadratic rows' tangents, the integer columns staying at the integer inside their bounds next to their values (none: no
// point). True, with x moved: no row or bound is missed by more than 1e-6, summed exactly (nothing allowed for the terms'
// size), and the integer columns are integers; else x is as it was. time_limit is a deadline for all of it, the QPs' own
// steps included (T-1313; also with --deterministic, as every time limit; the work counted is MILP_QP_WORK's).
bool least_miss_quad_point(const Model& model, std::vector<double>& x, double time_limit, QuadPointFix* fix = nullptr);

// The switch's whole effect on an answer r for model: nothing without the switch, a solution or a miss.
// An answer after MILP_QUAD_RAY refused an UNBOUNDED claim (SolveResult::unbounded_refused, T-0857) is treated so
// whatever the switch says: without it 77 of 450 such models were OPTIMAL below the optimum, by up to 1e13. OPTIMAL then
// also needs every quadratic row within 1e-6 as it is: with x of 1e9 the 4 ulp are 1000, and a point that missed by 33
// had -0.0012 for the optimum 0.
// And after MILP_CONIC_INFEAS left an infeasibility claim open (SolveResult::infeasible_refused, T-0991) OPTIMAL needs every
// row, linear ones included, within 1e-6 (1 + |side|): 8 of 2,050 infeasible low-rank models of small data were OPTIMAL with
// x of 1e13 at points that broke a row by 1.5 to 7e5 times that size, within 4 ulp of its terms (of 1e27).
void settle_quad_point(const Model& model, const SolverParams& params, SolveResult& r, const Timer& timer,
                       const Logger& log);

// MILP_QP_BOUND=2 (3 by default; qp_bound_level in solver.cpp, used in solve_oa_core): the bound that row duals y (the
// model's sense, as SolveResult::row_dual) prove for a continuous model at a point x, its quadratic rows convex towards
// their finite side or cones over the columns' bounds (rows[i]: model row i's QuadRow, null for a linear row). Each
// quadratic row is replaced by its tangent at x (QuadRow::linearize: valid everywhere, so the model with the tangents is a relaxation of it), with
// the part of y_i along the tangent's coefficients as its dual; qp_dual_gap bounds that relaxation's optimum, and
// qp_polish too if more than kQpGapTol is open. (The conic method's own bound, min(dobj, pobj), holds at convergence only:
// for an iterate of reduced accuracy it proves nothing. 798054 #70 in units of 2^-13: OPTIMAL 4779.734 with that bound,
// for 4779.643.)
struct QcTangentBound {
  bool proven = false;  // false: no bound (the objective not convex, or convex only with a shift and a column without limits)
  double bound = 0.0;   // the model's sense
  double gap = 0.0;     // the model's objective at x minus the bound, in the minimization (>= 0)
  bool polished = false;
};
QcTangentBound qc_tangent_bound(const Model& model, const std::vector<const QuadRow*>& rows, const std::vector<double>& x,
                                const std::vector<double>& y);

// MILP_QP_BOUND=3 (T-1013; the default since T-1016): the same from the Lagrangian of the quadratic rows. Each row
// g_i(x) <= 0 leaves the constraints and goes with its multiplier into the objective, which stays convex; the minimum of c'x + sum_i u_i g_i(x) over
// the linear rows is a bound for every u >= 0, and qp_dual_gap bounds it, qp_polish too if more than kQpGapTol is open. It is
// never below the tangents' bound with the same duals: the rows keep their curvature, so a reduced cost d in a column with
// the square q costs d^2 / (2 q) and not the distance to a bound.
// lo, hi: limits of the columns that the quadratic rows imply (quad_row_bounds in solver.cpp). In a row that is not active
// the multiplier is noise, 1e-12, and so is all that its columns' reduced costs are made of: for a column that is free as
// written that was no bound at all (QPLIB_2784: 1,448 of 4,501 columns, all in discs x^2 + y^2 <= 1, which hold them in
// [-1, 1]). For the free columns in no quadratic row the row duals are corrected by equations (qp_dual_gap's `equations`).
// proven = false with a cone row too (convex only over the columns' bounds): qc_tangent_bound takes those.
QcTangentBound qc_priced_bound(const Model& model, const std::vector<const QuadRow*>& rows, const std::vector<double>& lo,
                               const std::vector<double>& hi, const std::vector<double>& x, const std::vector<double>& y);

}  // namespace milp
