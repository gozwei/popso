#pragma once
// Convex quadratic programming: convexity test of the Hessian and the QP solve
//
//   min c^T x + 1/2 x^T Q x + offset   s.t.  row_lb <= A x <= row_ub,  lb <= x <= ub
//
// by the barrier (interior-point) method, lp/barrier.hpp. There is no basis: the result is the
// primal point (and the objective); infeasibility and unboundedness reported by the barrier
// are confirmed by the dual simplex on auxiliary LPs (feasibility of the rows and bounds, and
// a recession direction d with Q d = 0, c^T d < 0), so they are never reported on a hunch.

#include <atomic>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/sparse.hpp"
#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

struct ConvexityResult {
  bool convex = true;
  // Q was positive semidefinite only up to a small tolerance: diag_shift (per column, may be
  // empty) is added to Q's diagonal for the solve to make the relaxation convex. The objective
  // reported is always computed with the original Q.
  bool perturbed = false;
  std::vector<double> diag_shift;
  std::string message;  // why the objective is not convex (or what was perturbed)
};

// Q: lower triangle (row >= column) of the Hessian of a minimization, CSC n x n. The test
// scales Q to a unit diagonal (D^-1/2 Q D^-1/2; a zero diagonal entry with a nonzero
// off-diagonal one in its column, or a negative diagonal entry, is nonconvex at once) and
// factors it plus 1e-10 I by the sparse Cholesky: a negative pivot means a negative eigenvalue.
// If only the shift 1e-6 I succeeds, the objective is accepted as convex with that relative
// perturbation of the diagonal (perturbed = true). fine: the steps 1e-9, 1e-8 and 1e-7 are tried before that one
// (Q = F F' written with 9 digits lacks about 1e-9).
// strict (MILP_NEAR_CONVEX=2, T-0961): what passes with 1e-10 I is tested again with less, down to the rounding of the
// factorization, r = 4 (c + 1) (c + 2) 2^-53 for blocks of at most c columns (5e-15 for a pair, 1e-10 from c = 474 on). A
// semidefinite Q, singular or not, passes with r: it is convex, not perturbed. Else perturbed is set, with the least of the
// shifts 1e-14, 1e-13, .. 1e-10 that passes, plus r: Q with it is semidefinite. A cross term of a column without a square
// is part of the shift however small it is.
ConvexityResult check_convexity(const SparseMatrix& Q, bool fine = false, bool strict = false);

enum class QpStatus { Optimal, Infeasible, Unbounded, InfeasibleOrUnbounded, TimeLimit, NumericalError };
const char* to_string(QpStatus s);

struct QpOptions {
  double tol = 1e-8;  // barrier tolerance (relative primal/dual infeasibility and gap)
  double time_limit = kInf;
  int threads = 1;
  const Logger* log = nullptr;  // barrier log (level 1 summary, 2 iterations)
  const std::atomic<bool>* stop = nullptr;
  bool confirm = true;  // confirm infeasibility / unboundedness by simplex LPs
  int max_iterations = 300;
  // The direction that confirms unboundedness is one of Q as read, without the diag_shift (T-0798; MILP_QP_BOUND=2 sets it):
  // the shifted objective has an optimum along every direction, and MILP_QUAD_RAY's proof then finds none.
  bool ray_as_read = false;
};

struct QpSolution {
  QpStatus status = QpStatus::NumericalError;
  std::vector<double> x;    // primal point (Optimal), clipped to the bounds
  // Row duals of the barrier's final iterate (Optimal): the reduced costs are
  // d = c + Q x - A^T y (qp_reduced_costs), y_i >= 0 at an active lower row bound, <= 0 at an upper one.
  std::vector<double> y;
  double objective = kInf;  // offset + c^T x + 1/2 x^T Q x of x
  double dual_bound = -kInf;  // barrier dual objective estimate (offset included)
  double primal_infeas = kInf;  // max row / bound violation of x
  int iterations = 0;          // barrier iterations (all attempts)
  bool approximate = false;    // optimal only to about 1e-6
};

// d = c + Q x - A^T y of p (Q from its lower triangle).
std::vector<double> qp_reduced_costs(const MipProblem& p, const std::vector<double>& x, const std::vector<double>& y);

// How far the objective f(x) is above the lower bound that the row duals y prove for p (integrality ignored). Q is convex, so
// 1/2 t'Qt >= x'Qt - 1/2 x'Qx for every t, and with d = c + Q x - A'y the Lagrangian gives, for any x and y,
//   f(x) - bound = sum_i y_i (a_i x - side_i) + sum_j d_j (x_j - t_j),
// side_i the row's lower side for y_i > 0 and its upper one for y_i < 0 (a y_i whose side is infinite is taken as 0), t_j the
// column's bound that d_j presses towards. Every term is the same in any unit of a row or column, and there is no
// difference of large sums. A column alone in Q (its diagonal entry only) keeps its square: then a missing bound is no
// obstacle. Otherwise a column without the bound it is pressed towards proves nothing unless d_j = 0: d_j counts as 0
// up to kQpDualTol of the terms it is the sum of (the dual tolerance; the only place where the bound is not strict, apart
// from rounding). Beyond that y is corrected until d_j is 0 (a method's duals leave noise, such as 1e-12 in the only row of
// a column without a cost; the bound holds for any y, and the correction's cost is in the gap). If that does not succeed the
// same is done with the point w whose tangent is used, in the columns with a square: d = c + Q w - A'y, and the gap has
// 1/2 (x - w)'Q(x - w) more (in `cols`). If that does not succeed either the gap is infinite.
constexpr double kQpDualTol = 1e-6;
struct QpDualGap {
  double gap = kInf;       // f(x) - bound; slightly negative if x misses a side within the tolerance
  double rows = 0.0;       // its part from the rows, and from the columns
  double cols = 0.0;
  Index worst_col = -1;    // the column with the largest term
  double free_dual = 0.0;  // the largest |d_j| of a column without that bound, relative to its terms
  double perturbed = 0.0;  // the part of `cols` that is there only because Q is convex up to a perturbation
  Index unlimited = 0;     // columns with a perturbation that neither their bounds nor the rows limit
};
// perturbation (a column's entry >= 0; empty: none): what has to be added to Q's diagonal to make it convex
// (ConvexityResult::diag_shift). The tangent at w can then be too high by 1/2 sum_j s_j (t_j - w_j)^2, and the bound is less
// by what that can be: column j's term is the largest d_j (x_j - t) + 1/2 s_j (t - w_j)^2 over the t in its bounds or, where it
// has none, in what the rows imply (x >= 0 with sum x = 1). A column that neither limits (`unlimited`) has no bound for
// the model as written, which may be unbounded by its last digits alone. There the bound is that of the objective with
// 1/2 s_j (t - w_j)^2 + 1/2 s_j (t - x_j)^2 more: Q's diagonal raised by twice the perturbation, 2 s_j (the
// perturbation is at most 1e-6 relative, so this is up to 2e-6), which is s_j (t - x_j)^2 where w_j = x_j. The first
// half makes the objective convex, so its tangent at w is below it, with nothing left over; the second is what bounds
// the column's term: the largest d_j (x_j - t) - 1/2 s_j (t - x_j)^2 is d_j^2 / (2 s_j), at t = x_j - d_j / s_j. (With
// the first half alone the term is the largest d_j (x_j - t) over every t: no bound.) Pressed towards infinity the
// column costs that, and |d_j| max(|x_j|, |w_j|) is added: what the objective gained on the way there. Along a true ray
// (Q r = 0, c'r < 0, no bound) that is all of the objective, wherever on the ray x is, so an unbounded model does not
// come out as bounded; at an optimum d_j is 0. The centre w is another one for another pair: with `unlimited` a gap
// holds for its own x only, and the bounds of two pairs must not be compared. A column without a perturbation has
// d_j = 0 up to 1e-12 of its terms then, not kQpDualTol.
// equations (MILP_QP_BOUND=3, T-1013): the duals are corrected by the least change that makes every open column's d_j 0 at
// once (one sparse factorization) before it is tried one column at a time.
QpDualGap qp_dual_gap(const MipProblem& p, const std::vector<double>& x, std::vector<double> y,
                      const std::vector<double>& perturbation = {}, bool equations = false);
// A better pair from the point x and the row duals y: the bounds and sides that they show as active are taken as equations
// with d_j = 0 for the other columns, solved (a regularized factorization and corrections by the residuals of the equations
// as they are), and the active set is mended where the solution contradicts it, at most ten times. What it removes is an
// interior-point method's noise: a reduced cost of 1e-10 in a column with the bound 1e9 is 0.1 in the gap. The gap is that
// of the solution in double-double arithmetic, so it can be smaller than qp_dual_gap's for the doubles in x and y. The best
// pair is kept; an infinite gap: no point that holds within 1e-6 and has a finite one came of it, x and y are as they were.
// With a perturbation the equations are those of the convex function that the bound is the minimum of: f + 1/2 s_j (x_j - l_j)
// (x_j - u_j) in a column with limits, which is at most s_j (u_j - l_j)^2 / 8 below f. If that leaves the gap open, the box
// is cut to what can hold a better point (a column with d_j > 0 is within gap / d_j of its lower bound), the perturbation
// is moved to the columns that are narrow then, and the pair of that model is next: the bound is the smaller of its own and
// the best objective. It is in y only in part, so qp_dual_gap(x, y) can be larger than the gap returned.
QpDualGap qp_polish(const MipProblem& p, std::vector<double>& x, std::vector<double>& y, const std::vector<double>& perturbation = {});
// MILP_QP_DEFECT (T-0862; 1 by default since T-1016): the level of the branch on the increased diagonal (solver.cpp,
// qp_defect_branch).
int qp_defect_level();
// MILP_QP_SHIFT_MARGIN=1 (T-0862; the default since T-1016; 0 is off only with MILP_QP_DEFECT=0, whose branch needs it):
// qp_polish's shift of a narrowed box is tested with a margin, so that Q + diag(shift) is positive semidefinite (see
// sparing_shift in qp.cpp).
bool qp_shift_margin();
// MILP_QP_BOUND at 2 and at 3, the default: the gap, relative to max(1, |objective|), above which a continuous QP is solved
// again. The answer is OPTIMAL up to the requested gap if that is larger.
constexpr double kQpGapTol = 1e-6;

// Solves the continuous relaxation of p (integrality ignored) with column bounds lb, ub and
// the Hessian p.Q plus the optional diagonal shift (size p.num_cols() or empty).
QpSolution solve_qp(const MipProblem& p, const std::vector<double>& lb, const std::vector<double>& ub,
                    const QpOptions& opt, const std::vector<double>& diag_shift = {});

}  // namespace milp
