#pragma once
// Quadratic and product rows with the integer columns' rounded values put into them (MILP_QUAD_INT_SLACK, T-0864).
//
// The search's measures of such a row are relative to the sum of its terms (QuadRow::violation), or allow the rounding
// error of that sum (MipProblem::max_violation_resolved on a lifted row). Both sums count terms that cancel once the
// integers are integers:
//   2 x2 (1 - x1) = 4, written 2 x2 - 2 x1 x2 = 4, at x1 = 1 and x2 = 5.6e14: terms of 1e15 for a row that reads 0 = 4,
//   whose miss of 4 passed as their rounding error (nc_fuzz --open-bounds 85602 #141: -2.25e15 for an optimum of 3);
//   x^2 + M z <= 4 + M at z = 1 and M = 1e9: a miss of 1000 within 1e-6 of the terms.
// Folded, an integer column's linear term and the products of two integers move into the sides, and the product of an
// integer and a continuous column adds to the continuous column's coefficient, all without rounding error. What is left
// is the row over the continuous columns: the tolerance is relative to that, as a linear row's is absolute.

#include <utility>
#include <vector>

#include "milp/search/mip_problem.hpp"

namespace milp {

// MILP_QUAD_INT_SLACK (1, the default since T-0993; 0: off; read per call, so tests can set it). The search (branch_and_bound.cpp,
// fold_) and postsolve's checks of a point (postsolve.cpp, checked_violation).
bool quad_int_slack_enabled();

class QuadFold {
 public:
  explicit QuadFold(const MipProblem& p);  // p must outlive this
  // Nothing to fold: no quadratic row but the epigraph, and no row with products, has an integer column.
  bool empty() const { return quads_.empty() && lifted_.empty() && !products_; }

  // MipProblem::max_violation (k = 0) or max_violation_resolved (k > 0, less the rows' allowances above tol) of x with
  // its integer columns rounded, the rows that have an integer column beside their quadratic part judged folded: a
  // quadratic row relative to max(1, the sum of its folded terms), a row with products by its exact miss, less the
  // rounding allowance of its folded terms where k > 0. A cone by its norm form, and by the folded row too where that is
  // convex (x^2 <= u z at z = 0 says x = 0; the norm form |(2 x, u - z)| <= u + z lets x reach sqrt(1e-6 u)).
  // lin_viol: the same without the quadratic rows.
  double violation(const std::vector<double>& x, double k, double tol, double* lin_viol = nullptr) const;
  // The folded miss of the row lifted_rows[r] at x, less its allowance (-kInf for a row without an integer column).
  double lifted_miss(size_t r, const std::vector<double>& x, double k, double tol) const;
  // The worst of the rows judged folded alone, as violation() measures them, at x with its integer columns rounded:
  // -kInf without such a row. Above tol: x is no point of the model, whatever the other rows say (Search::run, a start).
  double folded_miss(const std::vector<double>& x, double k, double tol) const;

  // The problem with the integer columns fixed (lb[j] == ub[j], an integer) and folded into its rows: the same columns,
  // the same rows and perhaps more; a product with an integer factor has no column left (its coefficients moved to the
  // other factor), and no products are kept in `out` (those of two continuous columns have their McCormick rows only).
  // slack: every side moved out by it. False: a row without a continuous column is missed by more than the feasibility
  // tolerance, so the integers have no point. *rounded (if given): the most that a row of `out` lost when its sides and
  // coefficients became doubles, over the columns' bounds.
  bool fold(const std::vector<double>& lb, const std::vector<double>& ub, double slack, MipProblem& out,
            double* rounded = nullptr) const;
  // The products with an integer factor set to their factors' product in a point of the folded problem.
  void unfold(std::vector<double>& x) const;

  // Branching on a point whose rounding breaks such a row. weight[j]: at least the largest coefficient that column j
  // has in the rows at x (a product's: its own times the other factor).
  void raise_weights(const std::vector<double>& x, std::vector<double>& weight) const;
  // The unfixed integer column with the largest such coefficient in a row that x misses by more than tol, -1 without one.
  Index missed_column(const std::vector<double>& x, const std::vector<double>& lb, const std::vector<double>& ub,
                      double tol) const;

 private:
  struct Row {
    Index source = -1;  // index into quad_rows or lifted_rows
    std::vector<std::pair<Index, double>> lin;
    std::vector<Index> qi, qj;
    std::vector<double> qc;
    double lo = -kInf, hi = kInf;
    bool convex = true;  // what is left over the continuous columns is convex (false only for cones)
  };
  struct Miss {
    double miss = 0.0;  // the distance beyond the side
    double scale = 0.0;  // sum of the folded terms' absolute values
    Index nnz = 0;
  };
  Miss measure(const Row& r, const std::vector<double>& x) const;
  double side_scale(const Row& r, const std::vector<double>& x) const;  // QuadRow::side_scale of the folded row, at most the row's own
  double quad_violation(const Row& r, const std::vector<double>& x) const;
  bool integer(Index j) const { return p_.is_int[static_cast<size_t>(j)] != 0; }

  const MipProblem& p_;
  std::vector<Row> quads_;   // quadratic rows with an integer column, without the epigraph
  std::vector<Row> lifted_;  // rows with products and an integer column (a factor or a term of their own)
  std::vector<int> quad_of_, lifted_of_;  // quad_rows / lifted_rows index -> index above, or -1
  std::vector<char> is_lifted_;           // per row of A
  std::vector<int> product_of_;           // per column: the product with an integer factor it holds, or -1
  static constexpr char kInteger = 1, kProduct = 2;
  std::vector<char> touched_;             // per row of A: holds an integer column (kInteger), such a product (kProduct)
  bool products_ = false;                 // some product has an integer factor
};

}  // namespace milp
