#pragma once
// Activity-based domain propagation on the rows of a MIP: tightens integer
// variable bounds implied by the current bounds of the other variables and
// detects infeasible nodes without solving the LP.

#include <cstdint>
#include <memory>
#include <vector>

#include "milp/search/mip_problem.hpp"
#include "milp/search/trail.hpp"

namespace milp {

// A bound on the rounding of the activity sum of a row of len entries, mag = the sum of |a_k bnd_k| over its terms.
inline double activity_rounding(double len, double mag) { return (len + 8.0) * 1e-15 * mag; }

// MILP_PROP_ROBUST (T-0459; on by default since T-0490, 0 off): the propagators whose failures close nodes or fix
// bounds globally (the search's node and global ones, the cuts' probing, the MIQP search's) run with
// DomainPropagator::robust, and
// conflict.cpp covers the same rounding in the conflicts' own propagation and in the clauses learned from a failure.
// Off, a row whose residual activity cancels huge terms can close the node that holds the optimum: search fuzz
// conflict 2305003 #4934, where a free column bounded by 8.9e11 from a coefficient of 2e-9 left a residual of -0.0028
// for 0. set_prop_robust(mode): a test's override, 0 off, 1 on, -1 the environment (read once per process).
bool prop_robust_enabled();
void set_prop_robust(int mode);

// MILP_PROP_ROBUST_DD (T-0569; off by default, 1 on): where a `robust` propagator's rounding term alone keeps an
// implied bound from tightening (the bound from kFeasTol's slack only is tighter), the residual activity of that side
// is computed again without rounding error in its terms (Dot2) and the bound taken from it, with a slack that covers
// the error left (propagation.cpp has the derivation). T-0567: near_parallel 1430005 #8885, where the robust slack
// (1.35) kept open nodes that are infeasible in exact arithmetic (by 0.035). set_prop_robust_dd(mode): a test's
// override, 0 off, 1 on, -1 the environment (read once per process).
bool prop_robust_dd_enabled();
void set_prop_robust_dd(int mode);
// MILP_PROP_ROBUST_DD's counts over the process (every propagator, sub-MIPs included): rechecks made (one per side of
// a column), those whose bound is tighter than the robust one, and the nonzeros they read (also in the propagators'
// work).
struct PropRobustDdStats {
  long long rechecks = 0, tighter = 0, work = 0;
};
PropRobustDdStats prop_robust_dd_stats();

class DomainPropagator {
 public:
  // rows: shared_rows(p), to share one row copy among the propagators of a problem (a worker each); else an own copy.
  explicit DomainPropagator(const MipProblem& p, std::shared_ptr<const SparseMatrix> rows = nullptr);
  // The rows of p (CSR) with the objective row appended when a cost is nonzero: what a propagator holds after
  // enable_objective. Read-only, so one copy serves any number of propagators (12 bytes per nonzero each before).
  static std::shared_ptr<const SparseMatrix> shared_rows(const MipProblem& p);

  // Propagates starting from the rows of the `seeds` columns. Bounds are
  // tightened in place; every tightened column is appended to `tightened`.
  // Returns false if some row is proven infeasible.
  bool propagate(std::vector<double>& lb, std::vector<double>& ub, const std::vector<Index>& seeds,
                 std::vector<Index>& tightened);

  long long work_limit = 0;  // max nonzeros touched per call (0 = 20 * nnz + 1000)
  long long last_work = 0;   // nonzeros touched by the last call
  bool continuous = false;   // also tighten continuous columns (by at least 1e-3 of their domain width)
  // The row's rounding too: the infeasibility test and the slack of the implied bounds also cover the rounding of
  // its activity sums, (length + 8) * 1e-15 of the sum of |a l| + |a u| over its finite bounds. Off: as before (a
  // residual activity that cancels large terms, as a free continuous column whose bounds came from coefficients of
  // 1e-11, can be off by more than the slack, and the row then "fails"). The implication store's probes set it: a
  // failed probe becomes a global fixing (MILP_IMPL_PROP, T-0322). The search's propagators: MILP_PROP_ROBUST.
  bool robust = false;
  // MILP_PROP_ROBUST_DD (with `robust`): this propagator's rechecks and those tighter than the robust bound so far.
  long long dd_rechecks = 0, dd_tighter = 0;
  // MILP_DEBUG_SOL (the search's node propagation sets it while the node holds the point): the first recheck that
  // bounds the point's column past it although the point lies in the bounds of the row's other columns and meets the
  // row's side to its tolerance (a recheck that drops the point: dd_debug_col >= 0; the caller resets it to -1).
  const double* debug_point = nullptr;
  Index dd_debug_col = -1, dd_debug_row = -1;
  double dd_debug_lb = 0.0, dd_debug_ub = 0.0;
  // With `continuous`: rows that failed or tightened an integer column using a continuous bound
  // tightened earlier in the same call (did the continuous propagation pay off?).
  long long last_cont_useful = 0;
  // With enable_objective: whether this call uses the objective row (it is dense on many models), and
  // whether it failed or tightened a bound (set by propagate, reset by the caller).
  bool objective = true;
  bool last_obj_useful = false;
  BoundTrail* trail = nullptr;  // if set: records each tightening with its row, and the reason of a failure

  // Rows as propagated: the model rows, plus the objective row (index num_rows(), see
  // enable_objective) when enabled. Conflict analysis explains bounds with these.
  const SparseMatrix& rows() const { return *rows_; }
  const std::vector<double>& row_lb() const { return row_lb_; }
  const std::vector<double>& row_ub() const { return row_ub_; }

  // Objective cutoff propagation: appends the row  c x <= cutoff  (c = the problem's costs, no offset)
  // with cutoff +inf (inactive) until set_objective_cutoff. Improving points satisfy it, so bounds it
  // implies hold for every point the search still has to find (like LP cutoff pruning).
  void enable_objective();
  void set_objective_cutoff(double cutoff);

 private:
  const MipProblem& p_;
  std::shared_ptr<const SparseMatrix> rows_;  // CSR copy of A (+ the objective row), possibly shared
  std::vector<double> row_lb_, row_ub_;
  Index obj_row_ = -1;
  std::vector<char> queued_;
  std::vector<char> cont_mark_;     // continuous column tightened in the current call
  std::vector<Index> cont_marked_;
  std::vector<Index> queue_;
  // Rows found idle in the current call and the room they have left: see propagate().
  std::vector<uint32_t> room_stamp_;
  std::vector<double> room_hi_, room_lo_;
  uint32_t room_call_ = 0;
};

}  // namespace milp
