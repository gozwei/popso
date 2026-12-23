#pragma once
// The continuous relaxation of a MipProblem with convex quadratic rows (MipProblem::quad_rows) as a second-order
// cone program (conic/socp.hpp), over the same columns (integrality dropped):
// - finite bounds and one-sided or ranged linear rows on the nonnegative orthant, equalities (and fixed columns)
//   in A;
// - a convex quadratic row a'x + x'Sx <= hi (S PSD; a finite lower side is negated) as the rotated cone
//   ||F x||^2 <= hi - a'x, written as the cone ((1 + u) / 2, (u - 1) / 2, F x) with u = hi - a'x, where
//   S = F'F by a pivoted Cholesky factorization of S on the row's columns (a diagonal S directly; on a dense matrix, or
//   on the nonzeros where that is too large: MILP_CONIC_SPARSE);
// - a cone row (QuadRow::cone) sqrt(gamma + sum (a_m x + b_m)^2) <= h x + h0 as the cone
//   (h x + h0, sqrt(gamma), a_1 x + b_1, ...);
// - the objective's quadratic part (MipProblem::Q, or the epigraph row of an outer approximation) as P; the epigraph
//   column is then fixed at 0 (the caller sets it to 1/2 x'Qx at the solution).

#include <string>

#include "milp/conic/socp.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// Where each row of the conic problem came from, to map its duals back: A rows and orthant G rows are sign times a
// MipProblem row (kind 0) or a column bound (kind 1), or neither (kind 2: the epigraph column fixed at 0); each cone
// is a quadratic row (its index in quad_rows, its direction: +1 for an upper side) of the rotated form (norm = false:
// the multiplier is (z0 + z1) / 2) or the norm form of a cone row (norm = true: z0 / (2 (h x + h0))).
struct ConicMap {
  std::vector<int8_t> a_kind, g_kind;
  std::vector<Index> a_index, g_index;
  std::vector<double> a_sign, g_sign;
  std::vector<Index> cone_quad;
  std::vector<double> cone_dir;
  std::vector<char> cone_norm;
  // MILP_CONIC_SPARSE: a row was factored on its nonzeros. Such a row is wider than any that "primal infeasible" was
  // trusted on, and planted feasible ones got that word: it counts only with conic_infeasible_proven. cone_gap: for these
  // rows (0 for others) at most |x'(F'F - S)x| over the columns' bounds.
  bool sparse = false;
  std::vector<double> cone_gap;
};

// False, with the reason in *why, if a row's factorization finds it not positive semidefinite.
bool conic_relaxation(const MipProblem& p, ConicProblem& out, std::string* why = nullptr, ConicMap* map = nullptr);

// Whether r, "primal infeasible" of out = conic_relaxation(p), is proven on the problem's data, each row, bound and
// quadratic row allowed tol. With (y, z) and z put into the cone, every feasible x has 0 <= b'y + h'z - (A'y + G'z)'x;
// the residual A'y + G'z, which the method only makes small relative to its scaled data, is charged over the columns'
// bounds (no proof where a column has none on that side). The row that holds the epigraph column at 0 is not the
// model's: its multiplier counts as 0. The sums are error-free; a cone's factor F of a dense row is taken as computed,
// that of a row factored on its nonzeros with its error (cone_gap: no proof where such a row has a free column).
bool conic_infeasible_proven(const MipProblem& p, const ConicProblem& cp, const ConicMap& map, const ConicResult& r,
                             double tol);

// Cones that fixed columns flatten: the head equal to a member (plus or minus) over the free columns and the
// constants, as in a rotated cone x^2 <= c u z with z fixed at 0, whose norm form is ||(x, w u)|| <= w u; or a head
// fixed at 0. Such a cone has no interior (the interior-point method fails on it: CBLIB
// achtziger_stolpe06-6.2flowc, "numerical error" for every integer assignment) and is linear: every other member
// is 0. Members over one free column are fixed that way and the row is removed from q; a row this does not settle
// stays as it is. False if a member cannot be 0 (the fixings are infeasible).
bool flatten_fixed_cones(MipProblem& q);

}  // namespace milp
