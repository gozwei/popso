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
// perturbation of the diagonal (perturbed = true).
ConvexityResult check_convexity(const SparseMatrix& Q);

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
};
QpDualGap qp_dual_gap(const MipProblem& p, const std::vector<double>& x, std::vector<double> y);
// MILP_QP_BOUND=2: the gap, relative to max(1, |objective|), up to which a continuous QP's answer counts as proved.
constexpr double kQpGapTol = 1e-6;

// Solves the continuous relaxation of p (integrality ignored) with column bounds lb, ub and
// the Hessian p.Q plus the optional diagonal shift (size p.num_cols() or empty).
QpSolution solve_qp(const MipProblem& p, const std::vector<double>& lb, const std::vector<double>& ub,
                    const QpOptions& opt, const std::vector<double>& diag_shift = {});

}  // namespace milp
