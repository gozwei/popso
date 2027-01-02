#pragma once
// The conic method's infeasibility claim proven on the model (MILP_CONIC_INFEAS, T-0856).
//
// solve_conic ends with PrimalInfeasible on a certificate (y, z) whose residual |A'y + G'z| is small relative to
// -(b'y + h'z) in its own scaled data. That is no proof where the data are large: T-0856's smallest model,
//   x^2 + 575000 x - t <= -82656250000, 0 <= x <= 100, t free,
// was INFEASIBLE with a residual of 1.2e-11 on the free t, which says only t >= 8.3e10: t = 82656250000 is feasible.
//
// Here the certificate only says where to look. The quadratic rows are replaced by linear inequalities that hold at
// each of their points whatever the certificate is worth (tangents with their sides rounded up), and the LP of those,
// the linear rows and the column bounds is solved without costs. It is infeasible only on a ray checked on that data
// (DualSimplex), and then so is the model.
//
// A row convex only within the tolerance (x^2 - 1e-13 y^2, or squares written out with a few digits) holds at points that its
// tangents cut off: what it lacks is paid for over its columns' bounds, and a row that this does not settle is left out.
// On a column's infinite side, what a tangent's coefficient or the ray's entry loses in rounding is charged at a finite
// distance (4 times the tangent's point; with MILP_FARKAS_FREE_TOL the ray's entry refuses the ray).

#include <vector>

#include "milp/conic/relaxation.hpp"

namespace milp {

// MILP_CONIC_INFEAS=1 (the default since T-0993, 0: off; read on every call).
bool conic_infeas_enabled();

struct InfeasProof {
  enum Verdict {
    Proven,   // the rows and bounds of p (integrality dropped) have no point
    Refuted,  // x is a point of them
    Open      // neither, within the limits
  };
  Verdict verdict = Open;
  std::vector<double> x;
  int rounds = 0;      // LPs solved
  bool spent = false;  // Open for want of work (ProofWork): with more it may be proven
};
const char* to_string(InfeasProof::Verdict v);

// The most work a proof may take: `least`, or per_entry for each entry of p's rows where that is more (MILP_OA_SIDE_EXACT=2,
// T-1326). A proof with such a bound keeps its memory to the rows' entries too, not to the square of a row's length; what it
// has not proven by then is open. As constructed: no bound but the 200 LPs and the time limit.
struct ProofWork {
  double least = kInf, per_entry = 0.0;
  bool bounded() const { return least < kInf; }
  double on(const MipProblem& p) const;  // the bound for p: its columns, linear entries and quadratic rows' terms counted
};
// The bound of every such proof but recentred_conic's first look, in units of about 3 ns: on rows of up to about 6,000
// entries enough for the tangents of all 200 LPs. (Small models with dense rows took up to 192.)
inline constexpr ProofWork kFullProof{2e8, 1000.0};

// cp and map: p's conic form (conic_relaxation); z: the certificate's multipliers of cp's G rows. Products
// (p.bilinear) are left out: the rest of p is a relaxation of p. feas_tol: the LP's primal tolerance. Proven at any of them
// says that p has no point; a looser one leaves open what is that close to a point. The model's INFEASIBLE asks the LP's
// own (1e-6). A node of the search only needs to have no point to be pruned and asks 1e-9: nc fuzz 85612-204's nodes of x1
// within 1e-7 of sqrt(5.5) miss a lifted row by 1.1e-6, which the LP at 1e-6 took for a point (the claims open, every
// node dropped, the result NUMERIC). With the switch off the claims are trusted. most: see ProofWork.
InfeasProof prove_infeasible(const MipProblem& p, const ConicProblem& cp, const ConicMap& map, const std::vector<double>& z,
                             double time_limit, double feas_tol = Tolerances{}.primal_feas, const ProofWork& most = {});

// A claim r where another switch asks for a proof (MILP_OA_PROOF, MILP_QUAD_INT_SLACK): conic_infeasible_proven at tol, or,
// with MILP_CONIC_INFEAS, prove_infeasible at feas_tol. The first has no proof on free columns (sum (x_i - x_{i+1})^2 <= r,
// x_0 = 0, the last at least 100), and nodes within its tolerance are left open (T-0993: with all three switches on, claims
// that MILP_CONIC_INFEAS proves ended NUMERIC). most: prove_infeasible's.
bool conic_claim_proven(const MipProblem& p, const ConicProblem& cp, const ConicMap& map, const ConicResult& r, double tol,
                        double time_limit, double feas_tol, const ProofWork& most = {});

}  // namespace milp
