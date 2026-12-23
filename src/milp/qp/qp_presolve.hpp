#pragma once
// Presolve for problems with a quadratic objective (QP and MIQP)
//
//   min c^T x + 1/2 x^T Q x + offset   s.t.  row_lb <= A x <= row_ub,  lb <= x <= ub
//
// The MILP presolve (presolve/presolve.hpp) assumes a linear objective; this one applies only
// reductions that stay valid with Q and keep the dual information recoverable:
//   - fixed columns: removed; their Hessian entries move into the costs of the other columns
//     (c_k += Q_kj v) and into the offset (c_j v + 1/2 Q_jj v^2), their rows' bounds are shifted;
//   - empty columns (no row entries and no off-diagonal Hessian entries): fixed at the minimizer
//     of c_j x + 1/2 Q_jj x^2 over their bounds (the better rounding for an integer column);
//   - columns without Hessian entries: dual fixing by locks (as for an LP column);
//   - empty rows: removed (or the problem is infeasible);
//   - singleton rows: turned into column bounds (rounded for integer columns);
//   - activity: rows that cannot be violated within the column bounds are removed (one side
//     at a time), rows that cannot be satisfied prove infeasibility; for MIQPs the bounds of
//     integer columns are tightened from the row activities.
// No column is substituted or aggregated (Q would have to be transformed), so the postsolve of
// x only restores the removed columns' values. Duals (continuous problems): the reduced
// problem's row duals are kept, removed rows get 0 except singleton rows whose bound is active
// in the final bounds of their column (the column's reduced cost moves to the row), and all
// reduced costs are recomputed from the original data, d = c + Q x - A^T y.
//
// MILP_QP_PRESOLVE_ROWS (T-0786; the default since T-0836, 0 = off): a row that this presolve drops holds within 1e-6 plus
// 4 ulp of its largest term at every point that meets what is left of it (bounds, fixed values). The solver may still miss
// such a bound within its own tolerance, times the row's coefficient: 3.4e-9 and 9000 in one of 7200 random models. Without
// the switch the tolerances are a column's or relative, which is a lot for a row of large numbers, and nothing checks the
// point afterwards (wrong since v0.5.0):
//   - x <= 9.33e8 z with x fixed at 20.75 gives the integer z the bound 2.2e-8, rounded down within 1e-6: z = 0, and the
//     row is missed by 20.75 (T-0779's six models). Now the rounding is checked in the row: z = 1. The other way round,
//     0.001 z = 1.0000005 is not infeasible: z = 1000 meets the row within 1e-6;
//   - two bounds that cross by up to 1e-6 (1 + |bound|), 1000 at 1e9, met in the middle. Now only at a value that all
//     the rows behind them accept;
//   - a side was redundant up to 1e-10 (1 + |side|), 0.1 at 1e9. Now up to a quarter of the row's tolerance, on exact sums.
// Infeasible: a row is missed by more than its tolerance and the rounding of the fixed values behind it. Where no value
// holds in every row and that is no proof, the rule without the switch decides if it says infeasible and no point meets
// the rows exactly; else the presolve gives up: the reduced problem is the original one.

#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/types.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

enum class QpPresolveStatus { Reduced, Infeasible };

struct QpPresolveStats {
  Index rows_before = 0, cols_before = 0, rows_after = 0, cols_after = 0;
  long long fixed_cols = 0, empty_cols = 0, dual_fixed = 0;
  long long empty_rows = 0, singleton_rows = 0, redundant_rows = 0, bound_changes = 0;
  long long sides_dropped = 0;  // redundant sides set to infinity (a row with both gone is in redundant_rows too)
  int rounds = 0;
};

bool qp_presolve_rows_enabled();  // MILP_QP_PRESOLVE_ROWS: not 0

// MILP_QP_PRESOLVE_ROWS, over all presolves of the process: problems with a decision that differs from the switch off,
// those decisions, and the problems given up. All 0: every reduced problem was the one of the switch off.
struct QpPresolveRowCounts {
  long long problems = 0, decisions = 0, given_up = 0;
};
QpPresolveRowCounts qp_presolve_row_counts();

class QpPresolver {
 public:
  // p: minimization form (MipProblem::from_model); p.implications must be empty.
  QpPresolveStatus run(const MipProblem& p, const Logger& log);

  const MipProblem& reduced() const { return reduced_; }
  const QpPresolveStats& stats() const { return stats_; }
  // The reduced problem is the original one, bit for bit (MILP_ANSWER_RETRY_SAME, T-0936): no column or row removed, no
  // side dropped, no bound, cost or offset moved, A and Q as they came, nothing of p that the reduced problem leaves out.
  // Also after a presolve that gave up. False after a proof of infeasibility.
  bool identity() const { return identity_; }
  // Original column of each reduced column / original row of each reduced row.
  const std::vector<Index>& col_map() const { return col_map_; }
  const std::vector<Index>& row_map() const { return row_map_; }

  // x of the reduced problem -> x of the original problem.
  std::vector<double> postsolve(const std::vector<double>& x_reduced) const;
  // Original x and the reduced problem's row duals y_reduced (min form: d = c + Q x - A^T y)
  // -> row duals y and reduced costs d of the original problem.
  void postsolve_duals(const std::vector<double>& x, const std::vector<double>& y_reduced, std::vector<double>& y,
                       std::vector<double>& d) const;
  // Original-space vector (e.g. a start, NaN allowed) restricted to the reduced columns.
  std::vector<double> crush(const std::vector<double>& x) const;

 private:
  MipProblem orig_;  // copy of the original problem (dual postsolve)
  MipProblem reduced_;
  QpPresolveStats stats_;
  bool identity_ = false;
  std::vector<Index> col_map_, row_map_;
  std::vector<double> fixed_val_;  // per original column: value if removed
  std::vector<char> col_removed_;
  // Singleton rows in removal order: row, column, coefficient.
  struct Singleton {
    Index row, col;
    double a;
  };
  std::vector<Singleton> singletons_;
  // Per original column: the singleton row whose bound is the column's final lower / upper bound (-1: none).
  std::vector<Index> lb_row_, ub_row_;
};

}  // namespace milp
