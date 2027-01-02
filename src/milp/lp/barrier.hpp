#pragma once
// Interior-point (barrier) solver for
//
//   min c^T x + 1/2 x^T Q x   s.t.  row_lb <= A x <= row_ub,  col_lb <= x <= col_ub
//
// (Q = 0: an LP; else a convex QP, Q positive semidefinite).
//
// Mehrotra's predictor-corrector primal-dual method with Gondzio's multiple centrality
// correctors. The problem is brought to the form A' x' = b, l <= x' <= u (fixed columns are
// substituted, free rows dropped, every inequality row gets a slack column) and scaled
// (geometric scaling, powers of two). Lower and upper bounds have their own slacks and duals
// (x - x_l = l, x + x_u = u, x_l, x_u, z_l, z_u >= 0); free variables have none and are
// handled by primal regularization.
//
// Linear algebra: every iteration solves the regularized Newton (KKT) system
//
//   [ -(Q + H + rho I)   A^T     ] [dx]   [r1]
//   [   A              delta I   ] [dy] = [r2]
//
// with H = X_l^-1 Z_l + X_u^-1 Z_u diagonal. For LP (Q = 0) it is reduced to the normal
// equations (A Theta A^T + delta I) dy = r2 + A Theta r1, Theta = (H + rho I)^-1 (plus Q's
// diagonal when Q is diagonal), factored by the
// supernodal sparse Cholesky (cholesky.hpp, AMD ordering). Dense columns of A are left out of the
// factorization (only their diagonal enters it) and handled by preconditioned conjugate
// gradients on the full matrix, which also refines every solve. The KktSolver class in
// barrier.cpp is the only place that knows about the reduction: a QP with off-diagonal Hessian
// entries always uses the quasi-definite augmented system with Q in the (1,1) block, a diagonal
// Hessian either form. The QP iteration is the LP one with the dual residual
// c + Q x - A^T y - z_l + z_u and the objectives c^T x + 1/2 x^T Q x (primal) and
// b^T y + l^T z_l - u^T z_u - 1/2 x^T Q x (dual). Convexity is the caller's responsibility
// (see qp.hpp): an indefinite Q makes the (1,1) pivots change sign and the method fail.
//
// Infeasibility: the method is an infeasible-start IPM. Diverging iterates (dual or primal
// values growing without bound while the residuals stall) are reported as suspected primal or
// dual infeasibility; callers confirm such outcomes with the simplex method.

#include <atomic>
#include <functional>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/sparse.hpp"
#include "milp/core/types.hpp"

namespace milp {

enum class IpmStatus { Optimal, PrimalInfeasible, DualInfeasible, IterationLimit, TimeLimit, NumericalError };
const char* to_string(IpmStatus s);

struct IpmOptions {
  double tol = 1e-8;       // relative primal and dual infeasibility and duality gap
  int max_iterations = 300;
  double time_limit = kInf;  // seconds
  int max_correctors = 2;    // Gondzio centrality correctors per iteration
  bool scale = true;
  int threads = 1;  // for the Cholesky factorization of large normal equations
  int kkt = 0;      // Newton system: 0 the cheaper one, 1 normal equations, 2 augmented system
  const Logger* log = nullptr;  // level 1: summary, 2: one line per iteration
  const std::atomic<bool>* stop = nullptr;  // stops the method (status TimeLimit) once set
  // The log shows log_sense * (objective + log_offset) (the user's objective of a presolved problem).
  double log_offset = 0.0, log_sense = 1.0;
  // The relative duality gap is |pobj - dobj| / (1 + |objective|) with the objective including
  // this constant (and the fixed columns' part) when gap_with_offset is set: a QP whose objective
  // is a small difference of large terms is then solved to an absolute accuracy that matches it.
  bool gap_with_offset = false;
  // > 0: give up after the symbolic analysis (status NumericalError) when the chosen Newton system's factor
  // would have more nonzeros: a memory budget (a MIP root's concurrent barrier, see branch_and_bound.cpp).
  long long max_factor_nnz = 0;
  // > 0: the same where one numerical factorization would count more Work (IpmResult::factor_work), before the first one.
  // The symbolic analysis of a factor that is too large for it ends early as well.
  long long max_factor_work = 0;
  // A method that breaks down or reaches the iteration limit still returns its best iterate as Optimal (approximate)
  // when the largest of its relative measures (primal and dual infeasibility, gap) is at most this. For a caller
  // whose crossover and simplex end the LP exactly, a wider value costs simplex iterations, not accuracy.
  double near_optimal = 1e-6;
  // The method counts its work (core/work.hpp) and ends as at a time limit once the thread's work stop is reached
  // (MILP_QP_WORK: solve_qp sets it; an LP's barrier counts nothing, except in a race by Work, lp/work_race.hpp).
  bool count_work = false;
  // Called once per iteration, on the calling thread; false ends the method as at a time limit (lp/work_race.hpp).
  std::function<bool()> go_on;
};

struct IpmResult {
  IpmStatus status = IpmStatus::NumericalError;
  int iterations = 0;
  double objective = 0.0;  // c^T x (+ 1/2 x^T Q x) of the returned point
  // Of the returned point in the original problem: max violation of rows and bounds, max dual
  // infeasibility (reduced costs of the wrong sign), relative duality gap.
  double primal_infeas = kInf, dual_infeas = kInf, rel_gap = kInf;
  std::vector<double> x;  // per column
  std::vector<double> y;  // row duals, d = c - A^T y
  std::vector<double> d;  // reduced costs per column, d = c + Q x - A^T y
  double time = 0.0;
  double analysis_time = 0.0;  // orderings and symbolic factorizations
  double factor_time = 0.0;    // numerical factorizations
  long long factor_nnz = 0;
  long long factor_work = 0;  // of one numerical factorization, in Work; above max_factor_work: at least that
  Index dense_columns = 0;
  bool augmented = false;  // the augmented system was factored (else the normal equations)
  // Optimal only to about 1e-6, or IpmOptions::near_optimal (the method broke down before the requested
  // accuracy; the crossover and simplex cleanup still give an exact basis).
  bool approximate = false;
};

// A is CSC with cost.size() columns and row_lb.size() rows. Q (may be null): the lower triangle
// (row >= column) of a positive semidefinite Hessian, CSC, cost.size() x cost.size().
IpmResult ipm_solve(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                    const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                    const std::vector<double>& row_ub, const IpmOptions& opt, const SparseMatrix* Q = nullptr);

}  // namespace milp
