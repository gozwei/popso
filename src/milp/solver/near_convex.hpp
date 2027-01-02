#pragma once
// MILP_NEAR_CONVEX (T-1361, T-0961; 2 by default since T-1422, 1 since T-1389, 0: off; read per solve): a quadratic form
// that is convex only up to an increase of its diagonal is not taken as convex.
//
// check_convexity (qp.cpp) passes a form f whose diagonal has to be raised by up to 1e-6 of itself, says so (`perturbed`)
// and gives the raise. The routes for convex models read `convex` alone. For a row f(x) <= b their tangents are then not
// valid: with x and y whole in 0 .. 10,000 the row x^2 - 2.000001 x y + y^2 <= -80 holds at x = y = 8,945, where its value
// is -80.01, and the tangent there cuts off points of the same row far from it. The answer was INFEASIBLE, for a model whose
// optimum is 17,890. As an objective the same form is -100 at x = y = 10,000, and the answer was OPTIMAL with 0.
//
// With the switch on such a form is rewritten before the routes see it. With p_j half the raise of the Hessian's diagonal
//   f(x) = G(x) - sum_j p_j x_j^2,  G convex,
// and each square is replaced by something not smaller, so that the new model is a relaxation:
//   - a column that is fixed, or whole with at most two values l and u: x^2 = (l + u) x - l u, exact, nothing is lost;
//   - a bounded column, as long as all of the form's together cost less than a tolerance: the same chord, which is above x^2
//     by at most (u - l)^2 / 4;
//   - what is left, and every column without bounds: one new column t for the form, with the row sum p_j x_j^2 - t >= 0.
//     This row is not convex and says so, and spatial branch-and-bound takes the model (solve_spatial); with
//     MILP_SPATIAL=0 or logical constraints that is NONCONVEX, no answer.
// The columns of the model come first in the new one, so its points are the first num_cols() values.
//
// Not touched: a form whose test needs no raise (then nothing changes at all), a row with two finite sides (nonconvex to
// every route), and the objective of a continuous model without quadratic rows, whose bound has a proof of its own
// (MILP_QP_BOUND, MILP_QP_DEFECT).
//
// 1: a form that misses convexity by less than 1e-10 of its diagonal passes without a raise and is taken as convex as before.
// 2 (T-0961): the same, and such a form is one of these too. In columns up to 1,000,000 a miss of 5e-11 is worth 100: the
// row x^2 - 2.0000000001 x y + y^2 <= 4 allows x - y = 10.198, and the answer was 2. The test is check_convexity's strict
// one, which a semidefinite form passes however singular it is, so that it is solved as before. The raise is twice the
// test's. A form whose miss cannot be worth more than 1e-7 of its side (1e-7 of the objective) in the columns' bounds is
// left as it is: a tangent or a node bound is wrong by no more than that. The objective of a continuous model with linear
// rows is tested the same way (quadratic_route), and its own proof takes the shift off the bound.

#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"

namespace milp {

int near_convex_level();
bool near_convex_enabled();

class NearConvex {
 public:
  // The forms of the model that are convex only with a raised diagonal.
  explicit NearConvex(const Model& model);
  bool active() const { return !forms_.empty(); }
  bool objective() const { return !forms_.empty() && forms_.front().row < 0; }  // the objective is one of them
  // The raised columns whose square is not linear on their own values, in ascending order: bounds of these pay.
  std::vector<Index> wide(const Model& model) const;

  // The new model, with lo and hi bounds that every feasible point of the model keeps. row_tol: what the chords of a row may
  // cost, relative to max(1, |side|). obj_gap: the relative gap that the objective's may use. Its value is not known here:
  // every column has a chord if they cost no more than the gap at a value of 1e4, for the caller to judge; else as many as
  // cost no more than the gap at 1. 0: no chord.
  Model rewrite(const Model& model, const std::vector<double>& lo, const std::vector<double>& hi, double row_tol,
                double obj_gap);
  // Of the last rewrite: the forms that got a column t, and the most that the objective's chords cost.
  Index split() const { return split_; }
  double objective_charge() const { return obj_charge_; }
  // A point of the model with the values of the columns t (NaN where one of its terms is).
  std::vector<double> extend(const std::vector<double>& x) const;
  void log_summary(const Logger& log) const;

 private:
  struct Form {
    Index row = -1;  // -1: the objective
    double dir = 1.0;  // dir times the form is the nearly convex one
    std::vector<std::pair<Index, double>> raise;  // column j and p_j > 0
    Index t = -1;  // its new column, of
    double scale = 1.0;  // scale times
    std::vector<std::pair<Index, double>> kept;  // sum p_j x_j^2 over these
  };
  void examine(const Model& model, Index row, double dir, const std::vector<Index>& I, const std::vector<Index>& J,
               std::vector<double> V);

  std::vector<Form> forms_;
  Index n_ = 0;
  Index split_ = 0, exact_ = 0, chords_ = 0;
  double row_charge_ = 0.0, obj_charge_ = 0.0;
};

}  // namespace milp
