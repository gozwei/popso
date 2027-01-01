#pragma once
// The conic relaxation once more around a point of its own (MILP_OA_SIDE_EXACT, T-1302): where the method stopped on a
// numerical error or its point misses the model.
//
// solve_conic ends "optimal" with residuals that are small relative to its data. Of a chain sum 64 (x_i - x_{i+1})^2 <= 0.004
// whose columns lie at 1.3e8 it called a point optimal that misses the row by 5e4, and no point of the row is near it: the
// model is infeasible. In y = x - c, c near that point, the same row's numbers are of the size of its misses, and the method
// ends with a certificate (or with a point that holds).
//
// The model in y is the same model: c has few enough digits that the quadratic rows' new linear parts are sums without
// rounding error (else `exact` is false), and every side and bound is the exact one or rounded outwards; an equation stays
// one, and `exact` is false where its side is not exact. So what prove_infeasible proves of an exact one is proven of the
// model. A point is only a point: the caller judges it.

#include <functional>
#include <vector>

#include "milp/conic/relaxation.hpp"
#include "milp/conic/socp.hpp"
#include "milp/core/log.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

// p (its integrality dropped) in the columns x - c, c = `at` rounded to a grid of 40 bits below its largest entry. False
// where it has parts this does not move: cones, an epigraph row, products, implications, a quadratic objective.
struct Recentred {
  MipProblem p;
  std::vector<double> centre;
  bool exact = false;  // every point of the model is one of p
};
bool recentre(const MipProblem& p, const std::vector<double>& at, Recentred& out);

struct RecentredConic {
  bool infeasible = false;  // p has no point (its integrality dropped), proven
  std::vector<double> x;    // else the best point found, by the caller's measure; empty: none
  double violation = 0.0;   // ... its miss
  // The run that x is of: the method's result with x in p's columns (reduced_accuracy also where the shifted model is not
  // exactly p, so that its bound is asked for a proof), its conic problem and where its rows came from.
  ConicResult cr;
  ConicProblem cp;
  ConicMap map;
};
// At most three runs, each around the last one's point (also one where a numerical error stopped it), until a point's miss is
// at most tol. miss: the caller's measure of a point in p's columns, by which it judges the result: a point within 1e-6 of
// a side of 100 may be 1e-4 off, and one more run around it brings that to rounding. co.time_limit: for all. bounded
// (MILP_OA_SIDE_EXACT=2): the proofs asked for are (ProofWork); one that ends sooner for it is open, the runs go on as after
// any open one, and it is asked for once more, with more work, where none of them found a point.
RecentredConic recentred_conic(const MipProblem& p, std::vector<double> at, ConicOptions co,
                               const std::function<double(const std::vector<double>&)>& miss, double tol, const Logger& log,
                               bool bounded = false);

}  // namespace milp
