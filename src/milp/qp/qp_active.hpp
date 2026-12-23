#pragma once
// Dual active-set method for the convex QPs of MIQP branch-and-bound nodes, and a safe
// Lagrangian lower bound for any primal / dual estimate.
//
//   min c^T x + 1/2 x^T Q x   s.t.  row_lb <= A x <= row_ub,  lb <= x <= ub
//
// The method is Goldfarb and Idnani's dual algorithm written on the KKT system of the working
// set: columns held at a bound are eliminated, and every iteration factors the dense reduced
// Hessian of the free columns (Cholesky) and the Schur complement of the active rows from
// scratch (no updates), so it pays off when few columns are free at the solution or the
// problem is small, which is the typical MIQP node. A working set that is optimal for the
// parent node is dual feasible for the child (whose bounds are tighter), so a child usually
// needs a few iterations. Q may be singular: the Hessian is regularized by a small proximal
// term eps_j (x_j - center_j)^2 / 2 around the start point, so the method solves a slightly
// perturbed QP; the bound reported is the safe bound of the true QP at the solution found
// (qp_safe_bound), so the perturbation (and any inaccuracy) can only weaken it.
//
// Safe bound: for any x and row multipliers y, convexity gives for every feasible point v
//   f(v) >= f(x) + g^T (v - x),  g = c + Q x,
// and g^T v = y^T A v + d^T v with d = g - A^T y is bounded below over the rows and the box
// (y_i > 0 uses row_lb_i, y_i < 0 row_ub_i; d_j > 0 uses lb_j, d_j < 0 ub_j). No optimality or
// feasibility of (x, y) is needed; reduced-cost fixing follows from the same terms.

#include <cstdint>
#include <memory>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

// Working set entries: column j at its lower bound 4j, at its upper bound 4j+1; row i at its
// lower side 4i+2, at its upper side 4i+3.
using WorkingSet = std::vector<int32_t>;

struct SafeBound {
  double bound = -kInf;
  std::vector<double> d;  // reduced costs c + Q x - A^T y (y cleaned: no multiplier on an infinite side)
};

// MILP_MIQP_CHECK (T-0779; the default since T-0792, 0: off): the active-set method refines a KKT solution that misses a
// row of its working set, calls a point optimal only when those rows hold and no multiplier has the wrong sign, and the
// safe bound and the infeasibility proof allow for the rounding of the reduced costs (nearly dependent rows give
// multipliers of 1e8 and more). Over a wide box that allowance costs the bound its use (1e-10 times a box of 1e9 is
// 0.1): the bound is then evaluated at a point in double-double arithmetic, after Newton steps that take the reduced
// costs to 1e-18 and less. The barrier's own bound, an estimate, is not used where the safe bound can be had (up to 3000
// columns). The MIQP search solves a completion the method gets wrong again by the barrier, splits a node whose integral
// relaxation is better than its rounded point (a big-M row), and keeps the bound of a node that it could not settle.
// Read at each call.
bool miqp_check_enabled();

// MILP_MIQP_ROW_RULE (T-0831; the default since T-0836, 0 = off, and off with MILP_MIQP_CHECK=0): the active-set method also
// takes a row or a bound for violated when it is missed by more than 1e-7 plus 4 ulp of its largest term. MILP_MIQP_CHECK's
// own tolerance grows with the side times the row's norm, so that the plain big-M row x + 1e9 z <= 1e9 was held up to 1e5
// and the node's bound was that of a point outside it. And the MIQP search solves a node whose integers are all fixed once
// more in its box before it keeps the node's bound as not settled. Read at each call.
bool miqp_row_rule_enabled();

// MILP_MIQP_BOX_PROOF=1 (T-0838; off by default, and off with MILP_MIQP_CHECK=0): where the active-set method finds a box
// empty but its own test refuses the certificate, box_proven_empty decides. That test asks for a gap of 1e-9 times the
// largest terms: 2 for x1 + x2 + 1e9 z <= 1e9 at z = 1, where x1 >= 0.125 leaves a gap of 0.125, so that the node's bound
// was kept as not settled and the search ended NUMERIC at the optimum. Read at each call.
bool miqp_box_proof_enabled();

// Whether the row multipliers y (any: they need not be accurate) prove that no point of the box lb <= x <= ub holds the
// rows of p, and neither does one that uses up what the solver lets a point miss: 1e-6 plus 4 ulp of its largest term for
// a row, 1e-6 for the bound of a continuous column. An integer column is taken at its bounds exactly. y_i > 0 stands for
// row i's lower side, y_i < 0 for its upper one; a multiplier on an infinite side counts as 0. The sums are evaluated in
// twice the precision and their rounding is allowed for.
bool box_proven_empty(const MipProblem& p, const std::vector<double>& y, const std::vector<double>& lb,
                      const std::vector<double>& ub);

// Q: lower triangle of the Hessian (with any convexity shift already added), qx = Q x (full
// symmetric product). check (MILP_MIQP_CHECK): the bound is lowered by the rounding error of d over the box, and
// evaluated in double-double arithmetic where that error is not small; diag_shift: the shift that qx carries (may be
// empty).
SafeBound qp_safe_bound(const MipProblem& p, const std::vector<double>& qx, const std::vector<double>& x,
                        const std::vector<double>& y, const std::vector<double>& lb, const std::vector<double>& ub,
                        bool check = false, const std::vector<double>& diag_shift = {});

// The objective at x (offset included) evaluated in double-double arithmetic: with x_j = 1e8 the terms are 1e16 and
// cancel, and MipProblem::objective is off by 1 or more. diag_shift: added to Q's diagonal (may be empty).
double qp_objective_dd(const MipProblem& p, const std::vector<double>& x, const std::vector<double>& diag_shift = {});

struct ActiveSetResult {
  enum class Status { Optimal, Infeasible, Failed };
  Status status = Status::Failed;
  std::vector<double> x;  // Optimal: the point (bounded columns held at a bound exactly)
  std::vector<double> y;  // row multipliers, y_i >= 0 at an active lower side, <= 0 at an upper one
  SafeBound safe;         // safe bound of the true QP at (x, y)
  double objective = kInf;  // true objective of x (offset included, Q with shift)
  WorkingSet ws;
  uint64_t state = 0;  // id of the final factorization (kept for warm starts from ws), 0 if none
  int iterations = 0;
  long long flops = 0;
  const char* reason = "";  // why it failed
  int refined = 0;          // MILP_MIQP_CHECK: refinement steps taken
  int sharpened = 0;        // MILP_MIQP_CHECK: steps in double-double arithmetic for the safe bound
  int refactored = 0;       // MILP_MIQP_CHECK: 1 if a point was refused and its working set factored again
  int ruled = 0;            // MILP_MIQP_ROW_RULE: misses that only this rule refused
  int proven = 0;           // MILP_MIQP_BOX_PROOF: 1 if only box_proven_empty settled the box
  int restarted = 0;        // MILP_MIQP_BOX_PROOF: new factorizations where the method gave up without it
};

class ActiveSetQp {
 public:
  // diag_shift: added to Q's diagonal (may be empty). Builds a dense copy of Q (n x n).
  ActiveSetQp(const MipProblem& p, const std::vector<double>& diag_shift);
  ~ActiveSetQp();

  // start: working set to begin with (entries whose bound is infinite or that make the active
  // rows dependent are dropped, then constraints with a multiplier of the wrong sign); center:
  // the proximal center (size n; a parent's solution). flop_budget: the method gives up beyond.
  // start_state: the state id of the result whose ws is `start`; if that factorization is still
  // cached (the last few are), it is reused (the bound changes become borders) instead of
  // factoring the start working set again.
  ActiveSetResult solve(const std::vector<double>& lb, const std::vector<double>& ub, const WorkingSet& start,
                        const std::vector<double>& center, long long flop_budget, uint64_t start_state = 0);

  // Q x with Q including the shift (full symmetric product).
  void q_times(const std::vector<double>& x, std::vector<double>& out) const;
  // A working set guess from a primal point: bounds and row sides within tol (relative).
  WorkingSet guess(const std::vector<double>& x, const std::vector<double>& lb, const std::vector<double>& ub,
                   double tol = 1e-7) const;

 private:
  const MipProblem& p_;
  Index n_ = 0, m_ = 0;
  bool check_ = false;        // MILP_MIQP_CHECK
  bool rule_ = false;         // MILP_MIQP_ROW_RULE
  bool proof_ = false;        // MILP_MIQP_BOX_PROOF
  std::vector<double> shift_;  // diag_shift
  std::vector<double> Qd_;    // dense symmetric Q (+ shift), row-major n x n
  std::vector<double> eps_;   // proximal regularization per column
  SparseMatrix rows_;         // CSR copy of A
  std::vector<double> row_norm_;
  struct State;
  std::vector<std::unique_ptr<State>> cache_;  // most recent last
  uint64_t next_state_ = 1;
};

}  // namespace milp
