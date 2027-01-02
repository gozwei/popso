#pragma once
// Internal MIP representation used by the search: always minimization,
// integer bounds already rounded.

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/sparse.hpp"
#include "milp/core/types.hpp"

namespace milp {

// Logical implication kept out of the LP: x[z] == zval forces x[col] == 0. Used for logical
// constraints that have no finite big-M reformulation (solver/reformulate.hpp); the search
// branches on z when an integral LP point violates one, and fixes col at nodes where z is fixed.
struct Implication {
  Index z = -1;
  double zval = 1.0;
  Index col = -1;
};

// Convex quadratic row kept out of the LP (v0.8, outer approximation in the search): lo <= a x + sum_k c_k x_i x_j <= hi
// with one finite side, the quadratic part convex in its direction (PSD for a finite hi, NSD for a finite lo). The
// search represents it by gradient cuts (cuts/quad_oa.hpp) and checks every candidate point against it.
struct QuadRow {
  std::vector<Index> idx;  // linear part
  std::vector<double> val;
  std::vector<Index> qi, qj;  // monomials c x_i x_j (i >= j; no 1/2)
  std::vector<double> qc;
  double lo = -kInf, hi = kInf;
  Index epigraph = -1;  // >= 0: the objective's epigraph row 1/2 x' Q x - eta <= 0, eta this column
  // MILP_OA_EXACT (T-0788; an epigraph row only, set by solve_oa_core): activity, gradient and tangent are summed
  // without rounding error, and the search holds eta at 1/2 x' Q x at every point it takes (MipProblem::set_epigraph).
  // The terms of a flat direction cancel: (x0 - 3 x3 + x4)^2 at (9099, 333336361, 1e9) has terms of 1e18 (one ulp 128)
  // for a sum of 256, and the search took that point at the objective -12.38, below the optimum 0.0625, for its 39.0625.
  bool exact = false;
  // MILP_CONIC_SPARSE (T-0954; set by solve_oa_core where a row was factored on its nonzeros): the tangent's side is summed
  // without rounding error and rounded up. Plain sums at |x| = 2^30 miss by more than the 4 that a chain of 4,097 columns
  // has as its side: tangents at the conic method's point cut off its feasible points. MILP_OA_SIDE_EXACT (T-0973, set by
  // build_quad_rows): every quadratic row's; 110 columns around 2^20 are enough for the same fault. Not a cone row's, whose
  // tangents are of its norm form.
  bool exact_side = false;
  // MILP_OA_SIDE_EXACT (T-1302; beside exact_side, set by build_quad_rows): the violation is the row's miss, summed without
  // rounding error, relative to side_scale() and not to the terms. Valid tangents leave a point that misses the row by 1e5
  // outside, and relative to terms of 1e18 the search took it: as the cutoff of a model whose points are all worse
  // (INFEASIBLE, with a point), and as the feasible point beside a ray (UNBOUNDED, without one). Not a cone row's.
  bool exact_miss = false;
  // MILP_OA_SIDE_EXACT=3 (T-1360; set by solve_oa_core): a row of a problem that was refused the conic form, for whatever
  // reason conic_relaxation gives: a row or all rows' factors too large for it, a row not convex or not positive semidefinite
  // there. The search bounds its rounds of tangents by their work.
  bool no_conic = false;
  // Of a row whose integer columns were folded into its side (QuadFold::fold): the side_scale() of the row as it was, which
  // the folded side, with the integers' squares in it, may exceed by orders of magnitude.
  double side_cap = kInf;
  double side_scale() const;  // max(1, |the row's finite side|), at most side_cap
  double activity(const double* x) const;
  // Sum of the absolute values of the terms at x: the scale of the row's violation (separation and acceptance
  // tolerances are relative to max(1, it)). The epigraph row: |eta| instead, the objective's scale (its violation is
  // an objective error, which the node closing test measures against the objective; dense Q terms that cancel would
  // make the terms' sum far larger).
  double magnitude(const double* x) const;
  // The violation at x relative to the row's scale (<= 0: satisfied), as max_violation and the separation use it: a
  // cone row by its norm form g(x) (the squared form's tolerance lets a column reach sqrt(tol) at the cone's apex:
  // x^2 <= t^2 + 1e-9 at t = 0 allows |x| = 3e-5) relative to its constants only, max(1, |h0|, sqrt(gamma), |b|), as
  // a linear row is to its side (relative to the head h x + h0, a rotated cone x^2 <= u v written as
  // (u - v)^2 + 4 x^2 <= (u + v)^2 let x reach 1.5 at u = 0, v = 6575: CBLIB clay0304h 6% below its optimum); any
  // other row by the distance beyond its side relative to max(1, magnitude), or with exact_miss to side_scale().
  double violation(const double* x) const;
  // Gradient at x as (column, value) pairs, summed per column (`grad` is a dense scratch of num_cols zeros, left zero).
  void gradient(const double* x, std::vector<double>& grad, std::vector<std::pair<Index, double>>& out) const;
  // Second-order cone form (solve_oa sets it for a row whose quadratic part is not convex but which is a cone over its
  // columns' bounds, e.g. x^2 + y^2 <= t^2 with t >= 0, or x^2 <= u v with u, v >= 0): the row holds exactly where
  //   g(x) = sqrt(cone_gamma + sum_m (cone_a[m] x + cone_b[m])^2) - (cone_h x + cone_h0) <= 0,
  // and g is convex, so its tangents are the cuts (those of the indefinite quadratic would not be valid).
  bool cone = false;
  std::vector<std::vector<std::pair<Index, double>>> cone_a;
  std::vector<double> cone_b;
  std::vector<std::pair<Index, double>> cone_h;
  double cone_gamma = 0.0, cone_h0 = 0.0;
  // The row's own constant is at least cone_gamma - cone_slack (its tolerance and the rounding of completed squares): what a
  // proof on the cone form has to allow for (conic/infeasible.cpp).
  double cone_slack = 0.0;
  // MILP_QUAD_RAY_PRODUCT (T-1330) and MILP_QUAD_RAY_SWITCHED (T-1356; both set by solve_oa_core for its searches with
  // tangents): the side of the cone's tangent from cone_b, cone_gamma and cone_h0, which it is made of: with (u, v) of
  // length 1 along (cone_a x + cone_b, sqrt(cone_gamma)) at the point, sum_m u_m (cone_a[m] z + cone_b[m]) +
  // v sqrt(cone_gamma) <= cone_h z + cone_h0 for every z of the cone. As the tangent's value at a point of 1e9 it is 0 with
  // an error of 1e-7: beside a coefficient of 1e-9 (column t of x^2 <= t u far out) the row asked for t >= 199 where t = 0
  // holds, and leaves closed on that.
  bool cone_own_side = false;
  // A valid cut at x, sum coef x <= rhs: the tangent plane of the row's convex function (the row's own, or g of the cone
  // form). False where there is none (zero gradient, the cone's apex, values that are not finite).
  bool linearize(const double* x, std::vector<double>& grad, std::vector<std::pair<Index, double>>& coef,
                 double& rhs) const;
  // Work units (MILP_QP_WORK) of the row's violation at a point, and of its tangent there: by its terms.
  long long violation_work() const;
  long long tangent_work() const;
};

// A product kept exact by spatial branching (v0.10): w = x * y (x == y: a square). The LP holds McCormick rows of
// the product over the root's bounds as model rows; the search adds those of a node's bounds as rows of that node's
// LP and branches on x or y (continuous columns too) where an LP point still violates the product.
struct Bilinear {
  Index w = -1, x = -1, y = -1;
  // An integer factor counts at its rounded value: a binary at 1e-8 (integral within the tolerance) times a factor
  // at 5e8 is 0, not 5, and a point that needs the 5 in some row is no solution.
  bool x_int = false, y_int = false;
  // |w - x y| relative to max(1, |x y|).
  double violation(const double* v) const;
};

struct MipProblem {
  SparseMatrix A;  // CSC
  std::vector<double> cost, col_lb, col_ub, row_lb, row_ub;
  std::vector<char> is_int;
  // Implied integers (set by presolve, presolve/implied_int.hpp): continuous columns that are integral in
  // every feasible point with integral integers (primal rule), or that can be moved to an integral value in
  // any feasible point without loss (dual rule). Empty, or one flag per column (columns beyond its size have
  // none). Never branched on and not required for feasibility; used for objective integrality and treated
  // as integers by c-MIR / Gomory cuts. Their bounds are integral (or infinite) when presolve sets them.
  std::vector<char> implied_int;
  bool is_implied_int(Index j) const {
    return static_cast<size_t>(j) < implied_int.size() && implied_int[static_cast<size_t>(j)] != 0;
  }
  // Beside implied_int (same size, or empty): a bound on each flagged column's distance from an integer at the
  // point the rules describe (the data's fractions that the detection lets through, times the values they
  // multiply, carried through chains of implied integers; 0 for exactly integral data). The search takes the
  // objective as integral only if the costs times these stay at its prune tolerance. A flag without one counts
  // as infinitely far.
  std::vector<double> implied_frac;
  double implied_frac_of(Index j) const {
    return static_cast<size_t>(j) < implied_frac.size() ? implied_frac[static_cast<size_t>(j)]
                                                        : std::numeric_limits<double>::infinity();
  }
  double offset = 0.0;  // added to cost^T x
  double display_sense = 1.0;  // -1 if the user model maximizes (for logging only)
  std::vector<Implication> implications;  // usually empty; presolve and symmetry handling are off otherwise
  // Convex quadratic rows (outer approximation; usually empty): presolve, symmetry handling and restarts are off
  // otherwise, and max_violation counts them.
  std::vector<QuadRow> quad_rows;
  std::vector<Bilinear> bilinear;  // products enforced by spatial branching; usually empty
  // Rows that hold products as columns (a nonconvex quadratic row with each c x_i x_j replaced by c w): max_violation
  // judges them with the products recomputed from the factors, activity + sum c (x_i x_j - w), so the errors the
  // single products are allowed cannot add up past the row's tolerance (QPLIB_3816: 1.003e-6 on a row).
  struct LiftedRow {
    Index row = -1;
    std::vector<std::pair<Index, double>> terms;  // (index into bilinear, coefficient)
  };
  std::vector<LiftedRow> lifted_rows;
  // MILP_SPATIAL_GAP (T-0863; solve_spatial's second pass): the search values a point with every product column at its
  // factors' product (set_products), not at the value within its tolerance that the LP left. Each product may be off by
  // 1e-6 of max(1, |x y|) in a point that holds; in the objective those errors add up, and terms of 1e6 that cancel to
  // 0.1 left the incumbent 2.7 better than its point (indef boxes, T-0798's 511).
  bool exact_products = false;
  // Rows outside the LP or products: presolve, symmetry handling, restarts and conflict analysis are off.
  bool nonlinear() const { return !quad_rows.empty() || !bilinear.empty(); }
  // Quadratic objective 1/2 x^T Q x (lower triangle, CSC; sign-adjusted for minimization). Empty
  // (no entries) for a MILP; branch_and_bound() and presolve only handle that case (MIQPs are
  // solved by miqp_solve, see qp/miqp.hpp).
  SparseMatrix Q;
  bool quadratic() const { return Q.nnz() > 0; }

  Index num_cols() const { return static_cast<Index>(cost.size()); }
  Index num_rows() const { return static_cast<Index>(row_lb.size()); }

  // Build from a user model; returns false if integer bounds are inconsistent.
  static bool from_model(const Model& m, MipProblem* out);

  // offset + c^T x (+ 1/2 x^T Q x); with an exact epigraph row (QuadRow::exact) without rounding error.
  double objective(const std::vector<double>& x) const;
  // The objective's epigraph row where its values are exact (QuadRow::exact), else null.
  const QuadRow* exact_epigraph() const;
  // With such a row: eta set to the quadratic objective's value at x (both ways). Returns whether there is one.
  bool set_epigraph(std::vector<double>& x) const;
  // With exact_products: every product column set to its factors' product at x (integer factors rounded, as
  // Bilinear::violation counts them). Returns whether it did.
  bool set_products(std::vector<double>& x) const;
  // Max violation of bounds, rows, quadratic rows, integrality and implications (|x[col]| where x[z] rounds to zval).
  // lin_viol: the same without the quadratic rows.
  double max_violation(const std::vector<double>& x, double* int_viol = nullptr, double* lin_viol = nullptr) const;
  // max_violation for a caller that compares it with tol, each row allowed max(tol, k (nnz + 1) eps sum_j |a_ij x_j|)
  // instead of tol: the larger of the tolerance and the rounding error the row's computed activity may carry
  // (MILP_INT_SLACK=2, T-0164); what the row cannot tell from feasible counts as feasible. The row's violation is
  // returned less row_allowance(.., tol), so the result is <= tol exactly when each row's violation is within its
  // allowance.
  double max_violation_resolved(const std::vector<double>& x, double k, double tol) const;
  // max_violation_resolved's counterpart for MILP_ACCEPT_EXACT (T-0547): each linear row's miss computed error-free
  // (exact_dot.hpp's Dot2: every product split by an fma, every addition by TwoSum, the miss rounded once at the end;
  // a lifted row's bilinear terms are added plainly, as max_violation adds them), less ulps ulp of the row's largest
  // term |a_ij x_j| (ulps 0: nothing). So the result is <= tol exactly when each row misses by at most
  // tol + ulps ulp(max_j |a_ij x_j|), without the k (nnz + 1) eps sum_j |a_ij x_j| that max_violation_resolved allows
  // for a computed activity's rounding. Bounds, integrality, implications and quadratic rows as there.
  double max_violation_exact(const std::vector<double>& x, double ulps) const;
  // MILP_ACCEPT_EXACT=4 (T-0892): the largest miss of a linear row at x with its integers rounded, each computed
  // error-free as in max_violation_exact, less row_allowance(.., k, tol) over the row's continuous terms alone (a lifted
  // row's products count as such terms, and are taken at x as it is). A rounded integer is known exactly, so a row of
  // integers alone has no rounding error to allow for: it is held to tol. A continuous value is the LP's, known to its
  // rounding only. Rows only: the bounds, integrality and the other kinds of rows are max_violation's. rows: each row's
  // value (0 where it holds).
  double max_row_miss(const std::vector<double>& x, double k, double tol, std::vector<double>* rows = nullptr) const;
  // The part of a row's allowance above tol: max(0, k (nnz + 1) eps sabs - tol), sabs = sum_j |a_ij x_j| over its nnz
  // terms. tol + row_allowance(..) = max(tol, k (nnz + 1) eps sabs). The larger of the two, not their sum: a row
  // scaled by a constant (presolve halves or doubles rows) keeps its verdict where the rounding error dominates,
  // since its violation and its rounding error scale together. The sum 1e-6 + 2 r let the scaled fuzz's
  // timewindow 1430001 #8935 break a row by 4.53e-6 (r = 1.33e-6, refused) and, in the row presolve halved, by
  // 2.27e-6 (r = 0.67e-6, accepted): a point 182 below the optimum. With the larger, both refuse it up to k = 3.4.
  static double row_allowance(double sabs, Index nnz, double k, double tol) {
    return std::max(0.0, k * static_cast<double>(nnz + 1) * std::numeric_limits<double>::epsilon() * sabs - tol);
  }
  // Fixes col at 0 in [lb, ub] for every implication whose z is fixed at zval there, and z at the
  // other value where col's domain excludes 0 (until nothing changes). Returns false if the bounds
  // become contradictory. Changed columns are appended to `changed` if given.
  bool apply_implications(std::vector<double>& lb, std::vector<double>& ub, std::vector<Index>* changed = nullptr) const;
};

}  // namespace milp
