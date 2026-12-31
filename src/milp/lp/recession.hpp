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

// MILP_LP_RAY_CONE (T-0795; 1 by default since T-0837; 0: off; read at every call): after a refused claim at the root
// (MILP_LP_RAY_VERIFY, without which it does nothing) the search solves the cone's LP, once, and takes a proven ray for
// the root's. Linear problems without implications only, and not in a sub-MIP. A presolved search that ends at such a
// root anyway (SearchOptions::stop_refused_ray) leaves it to the solve without presolve, on the model's own rows.
bool ray_cone_enabled();

// MILP_LP_CONE_SWAP (T-0877; off; 1: on; read at every call): a lifted row that is tight in a round's basis stands for
// the row it was lifted from, and the basis direction carries its rounding: it misses that row by some 1e-29 of the
// row's terms, which MILP_LP_RAY_ZERO refuses (10 true rays of 30,000 copy models of the adversary). With the switch a
// round whose basis proves no ray of enough gain (as without it) tries the same basis with every tight lifted row's place
// given back to its row, over the cone's own rows alone (the model's data only), through the same proofs and gain test.
bool cone_swap_enabled();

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
// any_gain: it is (MILP_LP_BAND_RAY, T-0957). The proof takes a miss of up to 1e-22 of a row's terms for 0
// (DualSimplex::ray_refined), and a ray that gains so little may be nothing but that miss: recession_ray_confirm judges it.
RecessionResult recession_ray(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                              const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                              const std::vector<double>& row_ub, const LpOptions& opt, unsigned seed = 0,
                              bool any_gain = false);

// The same question in exact arithmetic (lp/exact_cone.hpp, T-0850), for a small cone. Ray and None are proofs here, for
// the model's data as doubles, and a ray counts however little it gains; Undecided: an entry is not a normal double, or
// the cone takes more than a fixed amount of work (under a second; a dense tableau whose numbers grow with the pivots, so
// cones of up to some tens of rows and columns are settled, larger ones if few pivots do). iterations: the pivots.
// limits: Undecided also at the thread's deadline and at an interrupt (core/interrupt.hpp).
RecessionResult recession_ray_exact(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                                    const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                                    const std::vector<double>& row_ub, bool limits = false);

// A ray of recession_ray in exact arithmetic (T-0957): recession_ray_exact over the columns that it moves and the rows they
// are in, alone, so a few columns are judged in a cone of any size. Ray: these columns have one, which is one of the whole
// model (the exact one is returned). None and Undecided: this ray is not confirmed; they say nothing of the model.
RecessionResult recession_ray_confirm(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                                      const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                                      const std::vector<double>& row_ub, const std::vector<double>& ray,
                                      bool limits = false);

// recession_ray_confirm for a ray of any length (T-1296): over many columns first by lp/ray_refine.hpp, whose cost grows
// with their entries and not with their square, then as recession_ray_confirm. Within the limits. Ray: proven (`ray` is the
// given one where the refinement proved it); None: the ray's columns have none, exactly; Undecided: neither.
RecessionResult recession_ray_settle(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
                                     const std::vector<double>& col_ub, const std::vector<double>& row_lb,
                                     const std::vector<double>& row_ub, const std::vector<double>& ray);

// The calls of recession_ray in this process so far (statistics): how they ended (the rest at a limit), the LPs solved,
// their iterations and work; MILP_LP_CONE_SWAP: the bases with lifted rows given back that were tried, and those whose
// ray was taken.
struct RecessionCounts {
  long long calls = 0, rays = 0, none = 0, undecided = 0, lps = 0, iterations = 0, work = 0;
  long long swaps = 0, swap_rays = 0;
};
RecessionCounts recession_counts();

// For tests: called before each tight row that the lifting looks at, just before the limits are (nullptr: nothing).
void set_recession_lift_hook(void (*hook)());

}  // namespace milp
