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
// within tolerances. Not changed: models with products (not convex; MILP_QUAD_RAY_PRODUCT), and a continuous model with
// second-order cone rows, where the conic method's certificate stays the proof of the way down (MILP_QUAD_RAY_POINT=3, the
// default, asks for a point beside it).
bool quad_ray_enabled();
inline constexpr int kQuadRayRounds = 3;

// MILP_QUAD_RAY_POINT (3 by default since T-1325, 2 since T-1317, 0: off; read per call).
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
// 3 (T-1323): and a continuous model with second-order cone rows, where the conic method's certificate is the answer below
// 3. It is a way down and says nothing of a point: min -x, x^2 <= y z beside w^2 + v^2 <= 1, w + v >= 1.5 is UNBOUNDED
// there. The same steps as at 2 look for the point or prove that there is none, and between them the conic method's own
// point without the objective is asked (least_miss_quad_point does not move along cones). The certificate stays the proof
// of the way down: one that is false, on a model that is feasible and bounded, still ends UNBOUNDED.
int quad_ray_point_level();     // MILP_QUAD_RAY_POINT: 0, 1, 2 or 3 (unset; a larger number too)
bool quad_ray_point_enabled();  // not 0

struct QuadRay {
  enum Verdict { None, Proven, Unknown };
  Verdict verdict = Unknown;
  std::vector<double> d;  // Proven: the direction over p's columns
  bool curve = false;     // Proven: along a curve that starts in d, with higher powers of t in other directions
  // None: for each of p.quad_rows the point v of its tangent above (empty: the row is not needed, or a cone row).
  std::vector<std::vector<double>> at;
  std::vector<double> from;  // product_ray without products, Proven: the point it starts in (empty: from any point)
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

// MILP_QUAD_RAY_PRODUCT (T-1330; 2 by default since T-1422, 1 since T-1389, 0: off; needs MILP_QUAD_RAY): the same for a
// model with products (spatial branching) that has convex quadratic rows. Its search claims UNBOUNDED on a ray of its LP
// too, and with cones switched by binaries (MILP_OA_CONE_IMPL) it asks for no more than a feasible point: min t - x + 7 b,
// x^2 <= 100 t b, u v <= 1/2 was UNBOUNDED at its optimum of -18. (So it does without a binary where a factor's bounds are
// closer than 1e-9 but not equal, T-1333.)
// The claim stands only on a direction or curve that product_ray proves on the whole model, or that the search proved itself
// (MipResult::exact_ray); else tangents bound the LP and the search runs again, as above.
// 2 (T-1365): product_ray also asks for a direction in which both factors of a product move. min t - x + 7 b - z with
// x^2 <= 100 t b and z <= u v, from a point with u = v = 0 or with a row u = v, falls no other way and ends NUMERIC at 1.
// From each point all that is asked at 1 is asked first. Still lost: z = u v as an equality with z in a column of its own
// (a direction moves z in a line, u v in a square), and most products that stand against each other in a row: the LP takes
// each at up to far times its factors, so it knows no proportion that pays (z <= 3 u v - u^2 - v^2) and does not see squares
// cancel (z <= u v - p q, u = v = p = q + 5).
int quad_ray_product_level();     // 0, 1 or 2 (a larger number too)
bool quad_ray_product_enabled();  // not 0

// MILP_QUAD_RAY_SWITCHED (T-1356; on by default since T-1389, 0: off; needs MILP_QUAD_RAY): the same two parts for a model
// without products that has second-order cone rows. There quad_ray is asked already, but it holds a cone by its straight
// directions only: a curve down a cone that a binary switches on is Unknown, and the tangents then added at 1e9 took their
// side as a value at that point, wrong by more than the row's small terms. min -x + b, x^2 <= t b, t >= 0 free of cost
// beside a second such cone was OPTIMAL at -4e7. With the switch product_ray is asked where quad_ray has no proof, from
// the search's points that hold within 1e-6 (its way down is theirs, at their binaries), and a cone's tangents take their
// side from its own constants (QuadRow::cone_own_side). A switch of its own: MILP_QUAD_RAY_PRODUCT is for models that this
// one never touches, and its higher values are about products.
bool quad_ray_switched_enabled();

// quad_ray for p with products. First without them, and with every cone sum c_k x_k^2 <= k u z whose z has bounds as the
// plain row with z at its upper bound: a relaxation of p, so its None is p's too, and its tangents (`at`, on the cones) bound
// p's LP whatever the binaries are. A way down there may not be p's. It is asked for again from each of the points (feasible
// ones of p, or empty), with z at the point's value: along the direction found improving_ray recomputes every product from
// its factors, and else quad_ray is asked where the products are linear, with the columns of all of them held, factors and
// products, then with one factor of each at its value in x (w = x_i y). Last the same from the first point with its factors
// moved to their bounds where it stays feasible. At level 2 each point is also asked for a direction in which both factors of
// products move, one way each, w at most a multiple of either: w grows with the square of the step and pays for what is
// linear, which improving_ray proves (the coefficients those from the point, the steps from where the square leads). Proven:
// a point of p stays feasible along it, so p is UNBOUNDED. Without a point only a way down from any point of p is asked for
// (the products held, the cones as they are): p is unbounded or infeasible. Unknown: none of these, or no time.
// Without products (MILP_QUAD_RAY_SWITCHED) the first direction or curve found from a point is the proof.
QuadRay product_ray(const MipProblem& p, Index rows, const std::vector<std::vector<double>>& points, double time_limit);

// Appends to p's rows tangents of its quadratic rows (valid everywhere, whatever the points): at ray.at, or around `centre`
// for a row without one, and at 10^(3 round) max(1, |v_j|) to both sides of it along each column j of the row's quadratic
// part, so that a direction with Q d != 0 rises whatever the rounding in v. Returns the number added.
int bounding_tangents(MipProblem& p, const QuadRay& ray, const std::vector<double>& centre, int round);

// A double's rounding in the sum of the sizes of the objective's terms at x (p with the objective in an epigraph row). The
// bound of a search repeated on such tangents is reported lower by it: with terms of 1e20 the LPs' bound of a model with
// optimum 0 was 0.13, and the answer OPTIMAL at 0.13 (f91001-574).
double objective_rounding(const MipProblem& p, const std::vector<double>& x);

}  // namespace milp
