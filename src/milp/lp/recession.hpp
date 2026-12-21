#pragma once
// The LP over the recession cone of an LP (T-0795, MILP_LP_RAY_CONE): does min c^T x over l <= x <= u, L <= A x <= U
// have an improving ray at all?
//
// MILP_LP_RAY_VERIFY judges the one direction that the simplex names. Its tolerances can put that direction beside the
// ray: with x2 + 1e-9 x3 >= -1e6 among the rows, the ratio test takes the 1e-9 for zero and x3 falls alone; the row
// stops it, the claim is refused, and the ray x3 = -1, x2 = 1e-9 is never looked at. Or of two rows that are rounded
// copies of each other the wrong one is tight, and the direction misses the other, an equation, by 1e-16. The cone's LP
// looks for the ray itself:
//
//   find d:  c^T d = -1,  (A d)_i >= 0 (<= 0) where L_i (U_i) is finite,  d_j >= 0 (<= 0) where l_j (u_j) is finite.
//
// - Equilibrated: a cone has no units, so any row and any column may be scaled (by powers of two: exact), which the
//   LP itself may not do with its tolerances. A coefficient of 1e-9 becomes one that a ratio test sees.
// - Refined (Gleixner, Steffy and Wolter, "Iterative refinement for linear programming", INFORMS J. Comput. 28 (2016)):
//   the dual simplex solves it within its tolerances; the violations that are left, computed to twice the working
//   precision, are scaled up to size 1 as the sides of the next LP, which goes on from the same basis. So a violation of
//   1e-16 counts as one of 1 does, and the LP code settles it by its own pivots. A few rounds at most.
// - Lifted: in the basis with one of two rounded copies, the other's tableau row is all of size 1e-17, and no scaling of
//   the sides gives it a pivot. What the rounding says is in the difference of the two: the sum of rows and bounds that
//   the tableau row names, computed to twice the working precision and scaled up to size 1, holds on the cone too and
//   joins the LP. It guides the pivots and proves nothing: the proof is on the model's own rows.
// - Proven: the basis of each round gives one direction (every nonbasic variable 0, but for the cost row's logical), and
//   that goes through the same proofs as a claimed direction (DualSimplex::open_ray_proven, ray_refined). Nothing else
//   counts as a ray: the LP's own verdict does not.

#include <vector>

#include "milp/core/sparse.hpp"
#include "milp/core/types.hpp"
#include "milp/lp/simplex.hpp"

namespace milp {

// MILP_LP_RAY_CONE (T-0795; 0 by default, off; 1: on; read at every call): after a refused claim at the root
// (MILP_LP_RAY_VERIFY, without which it does nothing) the search solves the cone's LP, once, and takes a proven ray for
// the root's. Linear problems without implications only, and not in a sub-MIP. A presolved search that ends at such a
// root anyway (SearchOptions::stop_refused_ray) leaves it to the solve without presolve, on the model's own rows.
bool ray_cone_enabled();

struct RecessionResult {
  enum class Verdict {
    Ray,        // proven, in `ray`
    None,       // the LP, or one of its refinements, is infeasible: no ray as far as the LP can tell. Not a proof.
    Undecided,  // no basis was proven, the LP failed, or an entry would leave the double range in the scaling
    Limit,      // a limit of opt stopped it
  };
  Verdict verdict = Verdict::Undecided;
  std::vector<double> ray;   // in the model's columns, c^T ray < 0 (the proof is of the direction before its rounding)
  Index rows = 0, cols = 0;  // of the cone, without the cost row
  int rounds = 0;            // LPs solved: the first and its refinements
  long long iterations = 0, work = 0;
};
const char* to_string(RecessionResult::Verdict v);

// A: CSC (columns x rows). opt: the tolerances and the limits (of all rounds together). A ray whose gain is at most
// opt.tol.dual_feas times its largest entry, in the scaled units, is not taken: the LP would not price it either.
RecessionResult recession_ray(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                              const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                              const std::vector<double>& row_ub, const LpOptions& opt, unsigned seed = 0);

// The calls of this process so far (statistics): how they ended (the rest at a limit), the LPs solved, their iterations
// and work.
struct RecessionCounts {
  long long calls = 0, rays = 0, none = 0, undecided = 0, lps = 0, iterations = 0, work = 0;
};
RecessionCounts recession_counts();

}  // namespace milp
