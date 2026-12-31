#pragma once
// When is a model with a convex quadratic objective (or convex quadratic rows) unbounded? (T-0800)
//
// Along x + t d the objective c^T x + 1/2 x^T Q x falls without end exactly if Q d = 0 and c^T d < 0, and the ray stays
// feasible exactly if d is in the recession cone of the bounds, the rows and the quadratic rows (S d = 0 and the linear part
// on its side). With linear rows only that is the one way to be unbounded; with quadratic rows there are curves too, below.
// The outer approximation holds Q by finitely many tangents: an unbounded LP there says only that they are too few, and its
// ray, checked error-free as it is (MILP_LP_RAY_VERIFY), is a ray of the LP and not of the model. A sum of squares with free
// columns was answered UNBOUNDED on it (13 of 600 random models, since v0.10.2).
//
// quad_ray asks the question on the model's own data, by the LP over the directions
//   min c^T d   s.t.  Q d = 0,  A d and d in the recession cones of the rows and the bounds,
// whose sides are all 0 or infinite: d = 0 is feasible, and the LP is unbounded exactly if there is such a direction. Its
// Unbounded passes the same error-free check as any linear model's, so the same numbers count as zero (kRayZero). As for a
// linear model, an integer column is no obstacle: the data is rational, so some multiple of d is integral.
//
// Without a direction the LP is optimal at 0, and its row duals say how to bound the outer approximation's LP: c = A^T y + Q w
// (y with the rows' signs, up to reduced costs of the bounds' signs) is c + Q v = A^T y at v = -w, so the tangent at v alone
// makes that LP dual feasible.
//
// Curves (T-0857): min x with x^2 <= y, y free, falls without end along (-t, t^2), and no straight direction does. Let e be
// in the recession cone above with c^T e <= 0 (so 0: no direction falls) and a row s gain along it: S_s e = 0, g_s^T e < 0.
// Then d need not have S_s d = 0: along x + t d + l t^2 e the row's 1/2 t^2 d^T S_s d is paid by l t^2 g_s^T e for a large l,
// and every other row is kept by d and by e. So quad_ray drops the rows S_s d = 0 of all s that gain along some e and asks
// for a direction again; rows that gain only then are dropped next (x^2 <= y, y^2 <= z: x + t d + l t^2 e + l' t^4 e'). Each
// e and the last d pass the linear check.

#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_QUAD_RAY (T-0800; on since T-0857, 0: off): a convex quadratic model is answered UNBOUNDED only on a direction that
// quad_ray proves and a feasible point. An outer approximation whose LP is unbounded without one gets tangents that bound it
// (bounding_tangents) and is solved again, with the epigraph row exact as under MILP_OA_EXACT=1 (whatever that switch
// says: without it 10 of the 13 turned from UNBOUNDED into a wrong OPTIMAL); still unbounded after kQuadRayRounds the
// answer is NUMERIC. The continuous QP and the MIQP search's root ask quad_ray too, in place of an LP over |d| <= 1 judged
// within tolerances. Not changed: models with products (spatial branching; not convex), and a continuous model with
// second-order cone rows, where the conic method's certificate stays the answer.
bool quad_ray_enabled();
inline constexpr int kQuadRayRounds = 3;

// MILP_QUAD_RAY_POINT (2 by default since T-1317, 0: off; read per call).
// 1 (T-0868): quad_ray proves the outer approximation's way down, and its search has no point (INF_OR_UNBD: the root's
// sub-MIP without the objective found none, 5 of 841 planted unbounded models with large data). A search without the
// objective then looks for one, as the late check of the conic method's claim does. Its point holds the rows only
// relative to their terms (it missed a quadratic row by 1e4 to 2e9 there), so a point that misses is brought back onto
// the rows (bring_back_quad_point); where that search has no point (its root's LP point was dropped, NUMERIC), the
// bounds' point nearest 0 is. A point that then misses no row or bound by more than 1e-6, summed exactly
// (quad_point_miss's miss; not the 4 ulp of the rows' largest terms, which far out hid an infeasible model's miss of
// 110) makes the model UNBOUNDED, else the answer stays INF_OR_UNBD. The late check uses the same, under the switch.
// 2 (T-1010): and where the search has a point (UNBOUNDED). It holds the rows relative to their terms only, and beside a
// proven direction nothing else asks: the infeasible inf-r993-156 and -270 were UNBOUNDED at points that miss their
// quadratic row by 6096 and 3.8e8 (terms of 2e10 and 1e15). A point that misses by more than 1e-6 counts as none, and the
// search without the objective is asked as at 1. Without a point the conic method then solves the model's own rows without
// the objective, and infeasibility proven on them from its multipliers (prove_infeasible) is INFEASIBLE.
// Without that proof the point nearest to it (the one that refutes it, else the search's) is moved to where the quadratic row
// is least over the others (least_miss_quad_point), and one that holds within 1e-6 makes the model UNBOUNDED (T-1298: 6 of 11
// unbounded models that are feasible only just lost the answer without this). Else INF_OR_UNBD.
int quad_ray_point_level();     // MILP_QUAD_RAY_POINT: 0, 1 or 2 (unset, or a larger number)
bool quad_ray_point_enabled();  // not 0

struct QuadRay {
  enum Verdict { None, Proven, Unknown };
  Verdict verdict = Unknown;
  std::vector<double> d;  // Proven: the direction over p's columns
  bool curve = false;     // Proven: along a curve that starts in d, with higher powers of t in other directions
  // None: for each of p.quad_rows the point v of its tangent above (empty: the row is not needed, or a cone row).
  std::vector<std::vector<double>> at;
};

// p's rows from `rows` on are left out (the tangents that solve_oa_core appended); lb / ub: the column bounds. Q: the
// quadratic objective (lower triangle; null: none, e.g. where an epigraph row of p.quad_rows stands for it). A
// second-order cone row ||a x + b|| <= h x + h0 is held as sum_m |a_m d| <= h d, which is enough but not necessary: None is
// Unknown then. x: a feasible point or empty; an implication's column may move where x has the implication open.
QuadRay quad_ray(const MipProblem& p, Index rows, const SparseMatrix* Q, const std::vector<double>& lb,
                 const std::vector<double>& ub, const std::vector<double>& x, double time_limit);

// MILP_QUAD_DESCENT (T-0818; off, 1: on): a model with a quadratic objective is asked for such a direction before it is
// solved, whatever the route (solve_quadratic). The routes ask only after a relaxation that failed, and one of an unbounded
// model can end "optimal": a free column's reduced cost of 1/8 is 0 to a tolerance relative to costs of 1e7, so the bound
// from the duals stays finite and the first point closes the search. Of 400 planted unbounded models 18 were OPTIMAL at the
// defaults before v0.18, and continuous ones are still. With a direction proven the model is UNBOUNDED if it has a feasible
// point, else INFEASIBLE; an OPTIMAL of a model for which the question stays open is NUMERIC, with its point and bound.
// A model with convex quadratic rows and no cone row (solve_oa_core) is asked after an OPTIMAL, its conic method's or its
// search's, for a direction or a curve (T-0857's proof): with no straight direction, min x with x^2 <= y, y free fell
// along (-t, t^2), and 10 of 553 such models closed on tangents that bounded the relaxation. Proven: UNBOUNDED at the
// answer's point; open: NUMERIC.
bool quad_descent_enabled();

// The cheap half of the question, by signs alone and so exact: lo and hi become the recession box of p's columns (0 or
// infinite), closed wherever a row of A d (in its sides' cone) or of Q d = 0 has no term, or one column's only, to make up
// for the rest. True: no open side lowers the cost, so there is no direction. False: quad_ray decides (lo and hi as lb, ub).
// rows: p's rows from there on are left out (-1: none). With p.quad_rows and an empty Q the screen is of the linear rows
// alone, which hold the model: True there means no curve falls either (its points lie in their polyhedron, whose LP is
// bounded); quad_ray then gets the column bounds, not lo and hi (a curve's first direction need not keep to them).
bool no_descent_by_signs(const MipProblem& p, const SparseMatrix& Q, std::vector<double>& lo, std::vector<double>& hi,
                         Index rows = -1);

// Appends to p's rows tangents of its quadratic rows (valid everywhere, whatever the points): at ray.at, or around `centre`
// for a row without one, and at 10^(3 round) max(1, |v_j|) to both sides of it along each column j of the row's quadratic
// part, so that a direction with Q d != 0 rises whatever the rounding in v. Returns the number added.
int bounding_tangents(MipProblem& p, const QuadRay& ray, const std::vector<double>& centre, int round);

// A double's rounding in the sum of the sizes of the objective's terms at x (p with the objective in an epigraph row). The
// bound of a search repeated on such tangents is reported lower by it: with terms of 1e20 the LPs' bound of a model with
// optimum 0 was 0.13, and the answer OPTIMAL at 0.13 (f91001-574).
double objective_rounding(const MipProblem& p, const std::vector<double>& x);

}  // namespace milp
