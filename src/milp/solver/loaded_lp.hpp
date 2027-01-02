#pragma once
// An LP kept loaded in the simplex between solves (popso_lp of the C API, include/popso.h): bounds and costs change, rows
// and columns come and go, and each solve goes on from the basis of the one before. For programs that solve nearly the
// same LP many times (decompositions, column generation, rolling plans). The MILP search does not use it.
//
// What solve() answers:
//  - Infeasible only with a ray that dual_ray_holds() has proven on the LP as given, or where a column's or a row's own
//    bounds leave nothing (no ray then). LpOptions::farkas_tol_resolve is off: an LP that is infeasible by less than the
//    feasibility tolerance is not stretched to Optimal, as a caller who cuts a plan off needs the ray.
//  - Unbounded only with a ray that primal_ray_holds() has checked and that exact arithmetic confirms on the LP as given
//    (confirm_primal_ray; one too large for that has the simplex's proof), and the feasible point it starts from.
//  - Optimal only with a point that point_holds() has checked, and with the duals of the final basis.
//  - A refused ray or point or a NumericalError of the simplex: again from the slack basis, then from a fresh load; for a
//    refused ray of unboundedness then the ray as an LP of its own (unbounded_by_cone); then from the basis of the
//    normal route (milp::solve), and only then NumericalError.
//
// The first solve starts from the slack basis at every size, not from the normal route's basis: on 72 relaxations of
// MIPLIB models (4,096 to 4 million rows and nonzeros) that was slower in every range of sizes, as milp::solve spends
// many times the LP's own time on the duals after its presolve.

#include <atomic>
#include <string>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

class LoadedLp {
 public:
  // Why m is no LP that can be loaded (quadratic terms, SOS sets, ...); empty: it can. Integer columns are no reason:
  // the relaxation is loaded.
  static std::string refusal(const Model& m);
  // m's LP relaxation (refusal(m) is empty, m.validate() has passed). m is not referred to afterwards.
  explicit LoadedLp(const Model& m);
  LoadedLp(const LoadedLp&) = delete;
  LoadedLp& operator=(const LoadedLp&) = delete;

  Index num_cols() const { return n_; }
  Index num_rows() const { return static_cast<Index>(row_lb_.size()); }
  Index num_nonzeros() const { return lp_.scaled_col_matrix().nnz(); }

  // Changes. The last result goes, the basis stays (but for delete_cols). Indices are in range, bounds are no NaN, costs and
  // entries are finite; lb > ub is allowed (the LP is infeasible then).
  void set_col_bounds(Index j, double lb, double ub);
  void set_row_bounds(Index i, double lb, double ub);
  double col_lower(Index j) const { return col_lb_[j]; }
  double col_upper(Index j) const { return col_ub_[j]; }
  double row_lower(Index i) const { return row_lb_[i]; }
  double row_upper(Index i) const { return row_ub_[i]; }
  // Rows in CSR form (count + 1 starts), each column at most once in a row, no zeros. They come after the rows there are.
  void add_rows(Index count, const std::vector<Index>& start, const std::vector<Index>& index,
                const std::vector<double>& value, const std::vector<double>& lb, const std::vector<double>& ub);
  // Each row at most once. The rows left keep their order. A row that holds the basis (nonbasic) is pivoted out first.
  void delete_rows(const std::vector<Index>& rows);
  // The model's cost of column j, whatever its sense.
  void set_cost(Index j, double c);
  // Columns in CSC form (count + 1 starts), each row at most once in a column, no zeros. They come after the columns there
  // are, nonbasic: at their lower bound, else at their upper one.
  void add_cols(Index count, const std::vector<Index>& start, const std::vector<Index>& index,
                const std::vector<double>& value, const std::vector<double>& cost, const std::vector<double>& lb,
                const std::vector<double>& ub);
  // Each column at most once. The columns left keep their order. A basic one is replaced by a row first.
  void delete_cols(const std::vector<Index>& cols);

  // The basis the next solve starts from. A row's status is its activity's (AtLower: at its lower bound).
  void get_basis(std::vector<VarStatus>& col, std::vector<VarStatus>& row) const;
  // Exactly num_rows() entries are Basic. The columns of a singular basis are replaced at the next solve.
  void set_basis(const std::vector<VarStatus>& col, const std::vector<VarStatus>& row);
  void reset_basis();  // all rows basic

  // time_limit: seconds of wall-clock time for all steps together. interrupt: ends the solve soon once set (Interrupted).
  Status solve(double time_limit, std::atomic<bool>* interrupt = nullptr);

  // The last solve's results; status() is Unknown before the first solve and after a change.
  Status status() const { return status_; }
  double objective() const { return objective_; }              // Optimal: the model's sense, with its constant
  const std::vector<double>& x() const { return x_; }          // Optimal, Unbounded; else empty
  const std::vector<double>& row_duals() const { return y_; }  // Optimal: signs as SolveResult::row_dual
  const std::vector<double>& reduced_costs() const { return d_; }
  // Infeasible with a ray: y (one entry a row) and d = -A^T y (one a column); empty: none. y_i > 0 takes row i's lower
  // side, y_i < 0 its upper, d_j > 0 column j's lower bound, d_j < 0 its upper, whatever the objective's sense, and
  //   sum_i y_i side_i + sum_j d_j bound_j > 0,
  // where every point of the LP gives at most 0.
  const std::vector<double>& dual_ray_rows() const { return ray_y_; }
  const std::vector<double>& dual_ray_cols() const { return ray_d_; }
  // Unbounded: x() + t primal_ray() is feasible for every t >= 0, and the objective improves with t.
  const std::vector<double>& primal_ray() const { return ray_x_; }
  long long iterations() const { return iterations_; }  // simplex iterations of the last solve, the normal route's too

  // How the last solve went (tests, statistics).
  struct Steps {
    int attempts = 0;     // runs of the simplex
    long long last = 0;   // the iterations of the last of them
    bool route = false;   // the normal route gave the last run's basis
    bool reload = false;  // the LP was loaded afresh
    bool cone = false;    // Unbounded by unbounded_by_cone
  };
  const Steps& steps() const { return steps_; }

  // Tests: the next k runs of the simplex count as NumericalError.
  void set_test_trouble(int k) { test_trouble_ = k; }
  DualSimplex& simplex() { return lp_; }

 private:
  void changed();
  void load();         // lp_ from its own matrix and the bounds here; slack basis
  void push_bounds();  // the bounds changed since the last call, those that leave nothing excepted
  bool no_room() const;
  SparseMatrix model_matrix() const;
  Status run(double left);
  Status solve_without_rows();
  bool point_holds() const;
  bool take_optimal();
  bool take_dual_ray();
  bool take_primal_ray();
  bool keep_primal_ray(std::vector<double> d, bool proven);
  bool confirm_primal_ray(bool proven);
  bool dual_ray_holds(std::vector<double>& y, std::vector<double>& d) const;
  bool primal_ray_holds(std::vector<double>& d) const;
  bool unbounded_by_cone(double left, long long& iterations);
  long long route_basis(double left, std::atomic<bool>* interrupt);

  DualSimplex lp_;
  Index n_ = 0;
  double sense_ = 1.0, offset_ = 0.0;
  std::vector<double> cost_;  // of the minimization
  std::vector<double> col_lb_, col_ub_, row_lb_, row_ub_;
  std::vector<char> col_moved_, row_moved_;  // bounds that lp_ does not have yet
  bool any_moved_ = false;
  bool costs_moved_ = false;  // costs that lp_ does not have yet
  bool reload_ = false;  // the last solve ended in NumericalError: a fresh load before the next
  bool ray_claimed_ = false;  // in this solve the simplex took the LP for unbounded, and the ray was refused

  Status status_ = Status::Unknown;
  double objective_ = 0.0;
  std::vector<double> x_, y_, d_, ray_y_, ray_d_, ray_x_;
  long long iterations_ = 0;
  Steps steps_;
  int test_trouble_ = 0;
};

}  // namespace milp
