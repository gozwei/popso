#pragma once
// MILP_QP_SUBST (T-1013; on by default since T-1016, 0: off; read per solve): a quadratic objective that is convex only on
// the rows. MILP_COL_UNIT_QUAD=1, the default too, needs it.
//
// A column u without a square that has a cross term v x u makes Q indefinite, however small v is: along x = t, u = -t^2 the
// objective falls. It may be convex all the same for the points that count, if an equation defines u. QPLIB_8515 is such a
// model, 8,001 times: a cross term x u / 128,000,000 beside squares 2 x^2, and the row
//   2 x_i - x_(i-1) - x_(i+1) = u_i / 64,000,000,
// so the term is x_i (2 x_i - x_(i-1) - x_(i+1)) / 2, and Q in x alone has 6 on its diagonal and -2 beside it. As written
// the convexity test (check_convexity in qp.cpp) lets Q pass as convex up to 1e-6 and adds the cross term to the diagonals,
// which costs a proof everything: u goes to 2.6e8, and the bound is lowered by 2e12 (MILP_QP_BOUND). With the columns in
// ordinary units (MILP_COL_UNIT_QUAD) the cross term is 0.5, the test says what is true, not convex, and the search for
// nonconvex models had found no point at the time limit.
//
// With the switch on the equation is put into the cross terms of u:
//   v x u = v x (b - sum_k a_k x_k) / a_u  for the row a_u u + sum_k a_k x_k = b.
// Only the objective changes, and only outside the rows: constraints, columns and feasible points are the model's, so there
// is nothing to undo but the objective value, which is computed again from the model's own terms, and the row's dual, which
// gets what the term gave (row_duals). A row that the point misses by r changes the objective by v x r / a_u; if that is
// more than the requested gap, the model is solved again as it is.
//
// Which columns: every one without a square and with cross terms, all of them or none. Each needs a linear equality row
// whose other columns are not of this kind; the one with the fewest entries is taken, among those the one with the largest
// a_u. The new objective is used only if the convexity test passes it without any increase of its diagonal. Left alone: a
// model with logical constraints, and one whose Q would grow beyond kFill times the entries of Q and A.

#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"

namespace milp {

bool quad_subst_enabled();

struct QuadSubstitution {
  struct Col {
    Index col, row;
    double coef;                                 // a_u
    std::vector<std::pair<Index, double>> with;  // x and v of its cross terms
  };
  std::vector<Col> cols;
  bool active() const { return !cols.empty(); }
  // The duals of the changed model's rows to the model's: at x the gradient of the changed objective is the model's less
  // sum (v x) / a_u times the row.
  void row_duals(const std::vector<double>& x, std::vector<double>& y) const;
};

// The model with the changed objective in *out. Not active(): *out is not set, and the model is to be solved as it is.
QuadSubstitution substitute_cross_terms(const Model& model, Model* out, const Logger& log);

}  // namespace milp
