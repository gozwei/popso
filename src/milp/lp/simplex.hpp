#pragma once
// Bounded dual simplex (with a primal simplex for cleanup) for
//
//   min c^T x   s.t.  row_lb <= A x <= row_ub,  col_lb <= x <= col_ub.
//
// Internally every row i gets a logical variable s_i = -a_i x with bounds
// [-row_ub_i, -row_lb_i], so the constraints read [A I] (x, s) = 0. Variables
// 0..n-1 are structural, n..n+m-1 logical.
//
// Designed for branch-and-bound: bounds can be changed and the solve warm
// started from the previous (dual feasible) basis.

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "milp/core/sparse.hpp"
#include "milp/core/types.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/lu.hpp"
#include "milp/lp/pivot_mask.hpp"

// Keeps a function out of its callers (the gnu attribute namespace is unknown to MSVC, which warns under /W4).
#if defined(__GNUC__) || defined(__clang__)
#define MILP_NOINLINE [[gnu::noinline]]
#elif defined(_MSC_VER)
#define MILP_NOINLINE __declspec(noinline)
#else
#define MILP_NOINLINE
#endif

namespace milp {

enum class LpStatus { Optimal, Infeasible, Unbounded, CutoffReached, IterationLimit, TimeLimit, NumericalError };
const char* to_string(LpStatus s);

enum class VarStatus : int8_t { Basic = 0, AtLower = 1, AtUpper = 2, AtZero = 3 };

struct Basis {
  std::vector<VarStatus> status;  // size n + m
  bool empty() const { return status.empty(); }
};

struct LpOptions {
  long long iteration_limit = -1;  // -1 = unlimited
  double time_limit = kInf;        // seconds for this solve
  double objective_cutoff = kInf;  // stop once the dual bound exceeds this
  bool perturb = true;
  Tolerances tol;
  int refactor_interval = 100;
  int verbosity = 0;
  // Crossover cleanup: if the starting basis is primal feasible but not dual feasible, run primal
  // simplex pivots first (instead of the dual phase 1, which would give up primal feasibility).
  bool primal_first = false;
  // Stops the solve (status TimeLimit) once set, e.g. when a concurrent method has finished.
  const std::atomic<bool>* stop = nullptr;
  // Called with the solve's iterations so far after every checkpoint_every iterations (points that depend on
  // the iteration count only); false stops the solve (status TimeLimit). Deterministic mode takes the
  // feasibility-jump helper's solutions there during a long root LP.
  std::function<bool(long long)> checkpoint;
  long long checkpoint_every = 0;
  // Threads for the exact dual steepest-edge weights of a new basis (set_basis: one unit btran per row; the
  // weights do not depend on the thread count). Used above 20000 rows; for a caller whose other threads idle.
  int weight_threads = 1;
  // MILP_FARKAS_TOL=2's re-solve (farkas_tol_resolve) for this solve; false: an infeasibility verdict on a ray
  // within the tolerance stays Infeasible, as with the switch off. Off where Infeasible prunes nothing or must
  // stay: the root cut loop's re-solve after a round's cuts (cut_loop.cpp), a dive's steps (dive(), the sub-MIP's
  // fixing dive).
  bool farkas_tol_resolve = true;
  // MILP_LP_REFINE's refinement of the basic values at the final optimality verdict (refine_primal) for this solve,
  // also where the switch is off: the final polish's re-solve under MILP_FINAL_POLISH_REFINE (T-0174).
  bool refine = false;
  // The main search's first root LP: with MILP_LP_PRIMAL2_ROOT the clean-up after the perturbation's removal is
  // primal2_loop's. Set by the root cut loop's initial solve (CutLoopOptions::first_root) and by the simplex's side
  // of the root race; not by sub-MIPs, restarted roots or the loop's re-solves.
  bool first_root = false;
  // The same for the first LP of a restarted root (after a root or an in-tree restart of the main search), with
  // MILP_LP_PRIMAL2_RESTART. Set in the same two places (CutLoopOptions::restart_root); never with first_root.
  bool restart_root = false;
};

// MILP_CUT_ROWTOL's value (its parts: cuts/cut.hpp): 128, the lazy form, when the variable is unset or empty (since
// T-0442); 0: off. Read from the environment on every call.
int cut_rowtol_env();

class DualSimplex {
 public:
  // A is CSC with n columns and m rows.
  void load(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
            const std::vector<double>& col_ub, const std::vector<double>& row_lb, const std::vector<double>& row_ub);

  Index num_cols() const { return n_; }
  Index num_rows() const { return m_; }

  void set_col_bounds(Index j, double lb, double ub);
  void set_row_bounds(Index i, double lb, double ub);
  double col_lower(Index j) const { return j < n_ ? lb_[j] * col_scale(j) : lb_[j]; }
  double col_upper(Index j) const { return j < n_ ? ub_[j] * col_scale(j) : ub_[j]; }

  void set_basis(const Basis& b);
  Basis get_basis() const;
  void reset_basis();  // slack basis
  void set_seed(unsigned seed);

  // Snapshot of the basis together with its factorization, so a caller can
  // return to a basis without refactorizing (strong branching, dives).
  // Bounds are not part of the state. Only valid while the rows are unchanged.
  // After an optimal solve the primal and dual values are kept too, so a solve
  // after restore_state (and bound changes) starts warm without recomputation.
  struct State {
    std::vector<VarStatus> status;
    std::vector<Index> basic;
    std::vector<double> dse;
    bool dse_ok = false;
    LuFactor lu;
    bool has_factor = false;
    std::vector<double> x, d;
    bool has_values = false;
    bool unscaled = false;  // saved after unscale_rows: restored across that, only the basis is taken
    std::vector<double> col_scale;  // the column scales it was saved under (empty: none): the same for other ones
  };
  void save_state(State& s) const;
  void restore_state(const State& s);

  // Append rows lb <= a x <= ub given in CSR form (start has count+1 entries).
  // Their logicals become basic, so a dual feasible basis stays dual feasible.
  void add_rows(Index count, const std::vector<Index>& start, const std::vector<Index>& index,
                const std::vector<double>& value, const std::vector<double>& lb, const std::vector<double>& ub);
  // Remove rows; rows whose logical is nonbasic are made basic first by
  // dropping the basis (callers normally remove only slack, i.e. basic, rows).
  void remove_rows(const std::vector<Index>& rows);
  // Exchanges the nonbasic logicals of `rows` into the basis (each against the basic variable with
  // the largest pivot element), so that the rows can be removed with the basis kept. The basis may
  // become primal and dual infeasible; the next solve repairs it. Returns how many entered.
  // stop (optional): asked on entry, before each refactorization and at every 16th row; once true, the logicals of the
  // rows left stay as they are (the basis is a valid one, and remove_rows of such a row drops it).
  Index pivot_out_rows(const std::vector<Index>& rows, const std::function<bool()>& stop = nullptr);

  // Costs and columns (LoadedLp; the search loads an LP anew for these). States saved before are not valid after a change
  // of the columns.
  // The costs of all columns. The basis, its factor and its weights stay: it is as primal feasible as before, maybe not
  // dual feasible.
  void set_costs(const std::vector<double>& cost);
  // Appends columns given in CSC form (start has count + 1 entries), each row at most once in a column. They are nonbasic
  // at a bound (the lower one if it is finite), so the basis, its factor and its weights stay. The rows keep their scales;
  // a row that had no entry gets one now.
  void add_cols(Index count, const std::vector<Index>& start, const std::vector<Index>& index,
                const std::vector<double>& value, const std::vector<double>& cost, const std::vector<double>& lb,
                const std::vector<double>& ub);
  // Removes columns (each listed once). Without a basic one among them the basis and its factor stay; with one the next
  // solve starts from the slack basis: see pivot_out_cols.
  void remove_cols(const std::vector<Index>& cols);
  // Exchanges the basic ones of `cols` for logicals (each for the one with the largest pivot element), so that the columns
  // can be removed with the basis kept. Such a logical always exists: row r of B^-1 is not zero, and its entries at the
  // basic logicals are. The basis may become primal and dual infeasible; a column at zero leaves the point where it is.
  // Returns how many left.
  Index pivot_out_cols(const std::vector<Index>& cols);
  // After an optimal solve: primal simplex pivots inside the optimal face (only nonbasic variables with a zero
  // reduced cost enter, the others stay where they are) that move the binary-like integer columns (range 1)
  // towards the rounding of the current point: one projection step of a feasibility pump restricted to the
  // optimal face. The objective value does not change. At most max_pivots pivots and max_work units of work()
  // (< 0: no work limit); returns the number of pivots. The next solve() re-establishes the solver's state (it is
  // optimal up to round-off).
  // target (optional, one value per structural): the point to move towards instead of the rounding of the
  // current one (a binary-like column is pushed to its lower bound where target is below the middle of its
  // range, else to its upper bound).
  // trace (optional, statistics: MILP_FACE_STATS): what the call did; the moves are the same with and without it.
  struct MoveTrace {
    enum Kind { kLogical, kContinuous, kInteger };
    struct Point {
      long long work = 0;          // from the start of the call
      long long pivots = 0;        // basis changes
      long long flips = 0;         // an entering variable that went to its other bound
      long long swaps[3][3] = {};  // the pivots by the Kind of the entering and of the leaving variable
      std::vector<double> x;       // the structurals
    };
    long long budget = 0;  // set by the caller
    long long setup = 0;   // the work before the first move (the refactorization)
    Point within;          // the last point reached with work <= budget (setup > budget: no moves, the start point)
    Point end;             // the call's last point
  };
  long long degenerate_moves(const std::vector<char>& is_int, const LpOptions& opt, long long max_pivots,
                             long long max_work = -1, const double* target = nullptr, MoveTrace* trace = nullptr);
  bool row_is_basic(Index i) const { return status_[n_ + i] == VarStatus::Basic; }
  VarStatus status(Index j) const { return status_[j]; }

  // Simplex tableau row for the basic variable at the position holding
  // structural/logical `basic_var`: out[j] = (B^{-1} [A I])_{r j} for all
  // n + m variables. Returns false if the variable is not basic.
  bool tableau_row(Index basic_var, std::vector<double>& out);
  // Sparse variant: `out` (size n + m) must be all zero on entry; only the positions listed in
  // `nz` (ascending) are written. The caller zeroes them again before the next call.
  bool tableau_row(Index basic_var, std::vector<double>& out, std::vector<Index>& nz);
  // Work of the last sparse tableau_row: the B^{-1} row's nonzeros, the row matrix entries passed over and the
  // entries of the index list (all n + m when the row was scanned densely).
  long long tableau_row_work() const { return tableau_work_; }
  // The factor covers the current basis and rows: tableau_row then neither borders nor refactorizes (it
  // writes the LP's scratch vectors only).
  bool factor_ready() const { return has_factor_ && lu_.dim() == m_; }
  // What tableau_row does first: border the factor with added rows, or refactorize (a singular basis has
  // columns replaced by logicals, moved to a bound). Afterwards factor_ready(): the next tableau_row does
  // neither.
  void make_factor_current() {
    settle_factor();
    if (!has_factor_) refactor(false);
  }
  // The same for a caller that wants only this basis's duals (row_duals and the safe bounds, which have none without a
  // factor: after remove_rows, say). A singular basis is left as it is, with no column replaced and no value moved,
  // and the result is false: there are no duals to read.
  bool refresh_factor() {
    settle_factor();
    return has_factor_ || refactor(false, true);
  }
  // The factor's absolute pivot tolerance (lu.hpp: smaller pivots are singular) from the next factorization on. For an
  // LP that only proves a ray (MILP_LP_CONE_SWAP, recession.cpp): ray_refined refines its direction to twice the
  // working precision and judges what it reaches, so an ill-conditioned basis can only cost a refusal.
  void set_pivot_tolerance(double t) { lu_.pivot_tolerance = t; }
  const std::vector<Index>& basic_vars() const { return basic_; }
  // Rows are scaled internally (row i by rscale_[i], a power of two). No unscaled copy of the matrix is kept
  // (12 bytes per nonzero each, in every LP copy): the CSR and CSC below hold each entry times its row's scale,
  // and entry * row_unscale(row) (= entry / row_scale(row)) is the model's coefficient, exactly. An LP with scaled
  // columns (MILP_LP_COL_SCALE) keeps such a pair beside its own matrix, for these two only.
  // CSR of all rows (incl. added)
  const SparseMatrix& scaled_row_matrix() const { return cscale_.empty() ? At_ : at_view_; }
  // CSC
  const SparseMatrix& scaled_col_matrix() const { return cscale_.empty() ? A_ : a_view_; }
  double row_scale(Index i) const { return rscale_[i]; }
  double row_unscale(Index i) const { return 1.0 / rscale_[i]; }
  // An unscaled CSR copy of all rows (diagnostics and one-off uses: it allocates the whole matrix).
  SparseMatrix unscaled_rows() const {
    SparseMatrix R = scaled_row_matrix();
    for (Index i = 0; i < m_; ++i) {
      const double us = 1.0 / rscale_[i];
      for (Index p = R.begin(i); p < R.end(i); ++p) R.value[p] *= us;
    }
    return R;
  }
  // Strict safe bounds (default off): a dual infeasibility inside the tolerance on a column or row whose range is
  // infinite on that side makes the safe bound -inf (unless it is at rounding level), instead of being charged at
  // the variable's current size. That charge is no proof: a product column near 2e8 with a reduced cost of -2e-8
  // gained 5e-3 by moving 0.1%, and the node's bound was above a feasible point (spatial branch-and-bound).
  // Rounding level: the old floors, about 1e-13; what only MILP_LP_DUAL_FLOOR_REL's calls certain is a hidden charge.
  void set_safe_strict(bool on);
  double var_lower(Index j) const { return j < n_ ? lb_[j] * col_scale(j) : lb_[j] / rscale_[j - n_]; }
  double var_upper(Index j) const { return j < n_ ? ub_[j] * col_scale(j) : ub_[j] / rscale_[j - n_]; }
  double var_value(Index j) const { return j < n_ ? x_[j] * col_scale(j) : x_[j] / rscale_[j - n_]; }
  // Reduced cost of variable j after an optimal solve (true costs, no perturbation).
  double reduced_cost(Index j) const { return j < n_ ? d_[j] / col_scale(j) : d_[j] * rscale_[j - n_]; }

  LpStatus solve(const LpOptions& opt);

  // Objective cutoff test of the dual phase 2 (LpOptions::objective_cutoff). Off (the default): c^T x is summed
  // every 10 iterations. On (MILP_CUTOFF_INC=1 for every new object, or this setter): c^T x is kept up to date
  // by each pivot and bound flip (the entering column's and the flip column's entries times the basic costs) and
  // tested every iteration. Either way a crossing is confirmed by the exact sum and then the Lagrangian bound
  // before the solve stops with CutoffReached; with the switch on, after a confirmation failed, further ones run
  // every 10 iterations only (as without it) until c^T x has been at or below the cutoff again. The pivots are
  // the same both ways: only where the solve stops can differ.
  void set_cutoff_inc(bool on) { cutoff_inc_ = on; }
  bool cutoff_inc() const { return cutoff_inc_; }
  static bool cutoff_inc_default();  // MILP_CUTOFF_INC (read once)
  // The running c^T x of the switch (tests): false when it is not current (none kept, or the values were
  // recomputed since).
  bool cutoff_objective(double* v) const {
    *v = cut_obj_;
    return cut_obj_ok_;
  }

  // Results of the last solve.
  double objective() const;  // c^T x (without any offset)
  std::vector<double> col_values() const;
  std::vector<double> row_activities() const;
  std::vector<double> row_duals() const;     // y, with d = c - A^T y
  // False, with zeros: the factor is not this basis's (factor_ready(): rows were removed or added, or a basis set, since
  // the last solve), so there are no duals to read and the factor is not touched (T-0640). Any multipliers give a valid
  // safe bound, these a useless one. A caller that needs the duals themselves checks the result.
  bool row_duals(std::vector<double>& y) const;
  // One step of iterative refinement on row_duals' y, the residual in twice the precision (LoadedLp).
  void refine_row_duals(std::vector<double>& y) const;
  std::vector<double> reduced_costs() const;  // d for structurals
  // Safe lower bound on the LP's optimum for any row multipliers y (Neumaier and Shcherbina, "Safe
  // bounds in linear and mixed-integer linear programming", Math. Program. 99 (2004)): the Lagrangian
  //   sum_i y_i b_i + sum_j min_{l_j <= x_j <= u_j} r_j x_j,   r = c - A^T y,
  // on the unscaled data (rows incl. added ones, current column bounds), minus an a posteriori bound
  // on its rounding errors, so it needs no directed rounding. y_i > 0 takes the row's lower side,
  // y_i < 0 the upper one; a y_i whose side is infinite is dropped (y_i = 0). A column whose needed
  // bound is infinite (or whose r_j has an uncertain sign next to an infinite bound) makes the bound
  // -inf unless |r_j| <= tau; such a r_j, and a dropped-side |y_i| <= tau (kept in r), count as zero
  // with |r_j| max(1, |x_j|) (|y_i| max(1, |a_i x|)) added to the error term: the bound is safe up to
  // dual infeasibilities of tau on unbounded variables, the LP's own dual tolerance.
  // MILP_CUT_ROWTOL=128: with each tight carried row's side at b + d_c (see set_row_carry).
  double safe_bound(const std::vector<double>& y, double tau) const;
  // After an optimal solve: objective(), or safe_bound(row_duals(), tau) if that is lower by more than
  // 1e-6 relative (*below set; a dual infeasibility hidden by row scaling or the tolerances makes the
  // objective an invalid bound), or after a solve whose range repair was rejected (the objective was above
  // the safe bound on the displayed magnitude, which the 1e-6 relative to |c^T x| misses on a large
  // objective constant). MILP_SAFE_BOUND=0: always objective(). MILP_SAFE_HIDDEN (see there): also below when
  // the charges hide certain wrong signs beyond the range repair's tolerance (the bound then less those charges).
  // MILP_CUT_ROWTOL=128: *below and the choice keep the LP's own test (its bound without the carry); the value
  // returned is then lowered by D (objective() - D rounded down, or the safe bound with the carry).
  double safe_objective(double tau, bool* below = nullptr) const;
  // MILP_FIXED_LP_POINT (T-0816): the Lagrangian bound of the basis's duals beyond double precision, after an optimal
  // solve; -inf where they prove nothing. A dual of 2^40 + 0.6 is no double: the reduced cost of its basic column is
  // off by up to 6e-4, and with an infinite bound on that column safe_objective is -inf at the exact optimum (the
  // adversary's family prod2). Here the duals are a sum of up to 6 doubles per row, each solved for with the LP's factor
  // from the exact residual of those before, and every reduced cost is summed exactly. Two doubles are not enough: a
  // dual of 0.3 that is the difference of two of 2^50 is then right to 1e-17 only. On an infinite side a wrong sign
  // within 2^-156 of the reduced cost's own terms is charged as 0 (exact zeros end there), any other, however small,
  // refuses the bound: stricter there than safe_objective. No implied sides, no carried rows (-inf with any).
  double refined_bound() const;
  // MILP_SAFE_OBJINT, MILP_SAFE_CONTOBJ (always false without them): the last safe_objective's *below comes from the
  // closing margin alone (safe_closing), and without its bound on the evaluation's rounding errors the safe bound would
  // support the objective within it (safe_rounding_only).
  // On a large objective that term alone exceeds the margin at most LPs. The value returned is the bound to close on
  // as after any *below, and a valid one for reduced costs to be added to: reduced-cost fixing counts from it.
  bool safe_closing() const { return safe_.closing; }
  bool safe_rounding_only() const { return safe_.rounding_only; }
  // safe_objective's result: the value returned, *below, and the rest of what it says.
  struct SafeVerdict {
    double value = 0.0;
    bool below = false;
    bool hidden = false;         // below for MILP_SAFE_HIDDEN's charges (the 1e-6 test)
    bool closing = false;        // below for MILP_SAFE_OBJINT's or MILP_SAFE_CONTOBJ's margin
    bool rounding_only = false;  // safe_rounding_only()
    double uncarried = 0.0;      // safe_uncarried()
    double carry = 0.0;          // safe_carry()
  };
  // The last safe_objective in plain arithmetic: its result, except where MILP_LP_SAFE_EXACT or MILP_SAFE_OFFSET_TOL
  // evaluated the bound once more (this one is then below). What is computed from the LP in plain arithmetic goes by it: reduced-cost fixing,
  // and the conflict of a node closed at the cutoff (T-0507; for rays: ray_rechecked()).
  const SafeVerdict& safe_plain() const { return plain_; }
  // The parts of the last safe bound's Lagrangian (safe_objective, safe_bound, farkas_bound, safe_excess): its value
  // before the error term (-inf after a -inf bound), and the part of the error term charged for dual infeasibilities
  // within tau. Read only.
  double safe_value() const { return sb_value_; }
  double safe_charge() const { return sb_charge_; }
  // The part of safe_charge() on nonbasic variables (structurals and logicals) whose r_j (y_i) has a sign that is
  // certain, beyond the strict test's 1e-13 relative (set_safe_strict), on the side where their bound is infinite:
  // the Lagrangian with these duals is -inf, and the charge, which equals the term dropped at the current value,
  // hides how far they can move (MILP_SAFE_HIDDEN). MILP_LP_RATIO_RANGE: such a structural's magnitude is at least its
  // measured ratio step here (not in safe_charge()); =2 a logical's too.
  double safe_hidden() const { return sb_hidden_; }
  // The last solve ended Optimal above what its duals prove and its range repair was rejected (safe_objective then
  // gives the safe bound however close it is). Every solve resets it; save_state / restore_state do not carry it.
  bool range_rejected() const { return range_rejected_; }
  // MILP_LP_REFUSED_BOUND: the last solve's duals bound nothing, and safe_objective gives -inf. Reset and not carried as
  // range_rejected() is: a caller that solves again and restores the state takes it right after the solve.
  bool no_bound() const { return no_bound_; }
  static bool safe_bound_enabled();
  // MILP_LP_SAFE_EXACT (T-0212; 1 by default since T-0530 with MILP_RAY_INT_TOL, 2 from T-0526 to then, 1 from T-0507
  // to T-0526, =0 is the solver as before): the safe bound (=2 and =1) and the Farkas check, which shares it (=1
  // only: ray_margin, farkas_bound; at 2 it is plain, as at 0) evaluated error-free: each product split exactly by an
  // fma, each reduced cost
  // summed by Dot2 and kept as a double-double (exact_dot.hpp), so its rounding term is about eps times the Lagrangian
  // instead of eps times its terms. T-0197: t0162_tight_row683's node LPs (|y_i b_i| up to 1e14, a column at 7.2e8 in
  // a box of width 0.0025, objective -235) had a safe bound 0.158 below the LP objective from the rounding term alone,
  // which kept integral nodes at the incumbent open; error-free the term is 1e-13. safe_objective evaluates the
  // plain bound first and the error-free one only when the plain one leaves the LP below (the clear test,
  // MILP_SAFE_HIDDEN's or MILP_SAFE_OBJINT's; it costs two to three times as much: 1.5 -> 4.3 us per check on mas74,
  // before that order). A solve's Farkas check does the same, and takes an error-free margin for a proof only where it
  // is above what the model's tolerance is worth on the ray (ray_margin; MILP_FARKAS_STRICT's check too, its charges
  // the plain ones); farkas_bound is the margin alone. The range repair's test (safe_excess) stays plain: with the
  // smaller term it re-solved LPs it leaves alone otherwise, to other vertices, and t0430_near_parallel436 and
  // t0477_near_parallel4189 went from 13 and 64 nodes to the time limit.
  // Why 2 was the default from T-0526 to T-0530 (T-0523): without MILP_RAY_INT_TOL the error-free rays, accepted at
  // 1.1 to 2.4 times ray_tolerance, closed every node holding the point the solver takes on near_parallel fuzz models
  // (no solution in 60 s where v0.17.0 takes 0.2 s); the bound alone keeps the cures (T-0507's near_parallel 4960
  // and 9358, T-0508's). With MILP_RAY_INT_TOL those rays are refused, and 1 finishes them (T-0524).
  static int safe_exact_mode();  // 0, 1 or 2 (the environment's value, or the test override)
  static bool safe_exact_enabled();  // the safe bound error-free: 1 and 2
  static bool safe_exact_rays();     // the Farkas check error-free too: 1
  // Tests: 0 / 1 / 2 override the environment for the whole process, -1 returns to it.
  static void set_safe_exact(int mode);
  // MILP_RAY_INT_TOL (T-0524, on by default since T-0530): ray_tolerance gives a MIP's integer columns
  // (set_integer_columns) the slack the points the solver takes have there, the integrality tolerance (at least the
  // rows' and continuous columns' tolerance), where without it they get none. It acts only where ray_tolerance is
  // asked: the rays that only
  // the error-free evaluation proves (MILP_LP_SAFE_EXACT=1, the default) and MILP_FARKAS_RECHECK. A larger
  // tolerance accepts fewer of those rays, never more. T-0523: near_parallel fuzz models whose equations (terms of
  // 1e13 to 1e14) the optimum meets only with an integer column fractional by about 6e-8 (1430005 #2768: c1 =
  // 68183050.00000006) had every node holding such a point closed by rays at 1.1 to 2.4 times the tolerance without
  // the integers; with them the tolerance is 2.7 to 35 times each ray's margin.
  static bool ray_int_tol_enabled();
  // Tests: 1 / 0 override the environment for the whole process, -1 returns to it.
  static void set_ray_int_tol(int mode);
  // MILP_SAFE_OFFSET_TOL (T-0145, off by default): safe_objective's trust in the LP objective where the objective's
  // constant (set_objective_offset) cancels part of c^T x. It is 1e-6 relative to |c^T x|, so at c^T x = 1e12 with
  // a constant of -1e12 the LP objective is taken for a bound up to 1e6 above what its duals prove, whatever the
  // displayed objective. With the switch the tolerance there is 1e-6 max(1, min(|c^T x|, |c^T x + constant|)), the
  // magnitude T-0111 gave the pruning margin and the range repair uses; a model whose constant cancels nothing is
  // solved as without it. The plain bound is tested first; where it does not support the objective within that (its
  // rounding term, about eps times the terms, is of the size of the tolerance on such models: T-0142), the
  // error-free evaluation (MILP_LP_SAFE_EXACT's, whether that is on or not) with the constant in its sums decides,
  // and its bound, taken down to the next double without the constant, is the value when the LP is below. An LP that
  // only the error-free bound supports is safe_plain().below, as with MILP_LP_SAFE_EXACT (T-0507): its node closes at
  // the cutoff, but nothing is learned and no reduced cost fixes anything.
  static bool safe_offset_tol_enabled();
  // Tests: 1 / 0 override the environment for the whole process, -1 returns to it.
  static void set_safe_offset_tol(int mode);
  // The last safe_bound / farkas_bound's rounding term (its error term less the charges for dual infeasibilities
  // within tau); inf after a -inf bound.
  double safe_round() const { return sb_round_; }
  // The model's objective constant (the search's offset): the tests below measure objectives against their
  // displayed magnitude, max(1, |c^T x + offset|). Not reset by load(); copies keep it.
  void set_objective_offset(double v) { obj_offset_ = v; }
  double objective_offset() const { return obj_offset_; }
  // MILP_SAFE_OBJINT (T-0458; on by default since T-0490, 0 off): an LP whose objective takes only integer values at
  // the model's integer points is closed against an absolute margin (the search's objint_margin, 1e-6), while
  // safe_objective trusts the LP objective up to 1e-6 relative above its safe bound and the range repair starts (and
  // accepts) at that too: any |objective| > 1 leaves room for an excess that closes a node holding the next integer.
  // With the switch the search gives the LP the margin, max(abs, rel |z|) at the objective z (none beyond max: no
  // integral rule there), and the two take the smaller of their own tolerance and a tenth of it; a tenth, so that the
  // rest is left for the other errors of the comparison. abs = 0 (the setter's default): no margin. Not reset by
  // load(); copies keep it. With the switch off nothing calls the setter: bit for bit as before T-0458.
  // T-0457's case (search fuzz conflict 2305002 #2041): a free column's reduced cost of 1.3e-8, inside the dual
  // tolerance, times its implied range of 98: the root LP stopped at -9.999998711, its safe bound -10.000000001, and
  // the incumbent -9 (threshold -9.999999) closed the root over the optimum -10.
  static bool safe_objint_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_safe_objint(int mode);
  void set_closing_margin(double abs, double rel, double max) {
    close_abs_ = abs;
    close_rel_ = rel;
    close_max_ = max;
    close_gap_ = false;
  }
  // MILP_SAFE_CONTOBJ (T-0776; on by default since T-0896, 0 off): the same for a continuous objective, whose boxes
  // are closed against the cutoff less 1e-9 relative (prune_threshold) while the LP objective was trusted up to 1e-6
  // relative above its safe bound: a box whose optimum is better than the incumbent by less than that was closed over
  // it, and at a gap of 0 or 1e-9 the answer was OPTIMAL at the worse point (T-0773: 5 columns, 2 rows, -53.58745399
  // for -53.58745700). With the switch the margin at the objective z is what OPTIMAL claims there: max(abs,
  // rel |z + offset|, prune min(|z|, |z + offset|)), rel the relative gap asked and prune the pruning margin's. A tenth
  // of it is trusted, but never less than abs itself, the absolute gap kept at every gap asked (T-0896: with a tenth of
  // abs, 1e-7, the margin near an objective of 0 was narrower than the old trust at every gap, the default included; two
  // outer approximations of objective 0 went OPTIMAL -> NUMERIC, t0788_4410_241 and 5521_151, and the dual floor's #154
  // was wrong). It follows the gap: where it is no narrower than the old trust of 1e-6 max(1, |z|) there is none
  // (closing_tol is kInf, every path as without the switch), so none for |z| <= 1. At the default gap of 1e-4 there is
  // none but where the constant cancels a |z| above 1 to less than a tenth of it, where the old trust is more than the
  // gap allows. The offset is the LP's (set_objective_offset). What is trusted is never less than 4 eps |z|, a few
  // roundings of z itself (more than abs above |z| of 1.1e9): where the constant cancels a large objective, one ulp of z
  // more than the margin leaves no bound in doubles that supports z within it, and every integral point was split down
  // to its last integer for a proof that cannot come (zerohalf 7760003 #1985 at gap 0, z near 8e8 with a margin of
  // 1e-7: 64225 nodes for 3, the same answer).
  static bool safe_contobj_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_safe_contobj(int mode);
  void set_closing_gap(double abs, double rel, double prune) {
    close_abs_ = abs;
    close_rel_ = rel;
    close_prune_ = prune;
    close_gap_ = true;
  }
  // The tolerance above for an LP at the objective z (without the offset); kInf where there is none.
  double closing_tol(double z) const;
  // objective() minus the safe bound's Lagrangian for the row duals of the last solve, without the bound's
  // rounding error term (its charges for dual infeasibilities within tau kept; not strict, see set_safe_strict);
  // kInf if the safe bound is -inf. How far the reported objective is above what its own duals prove.
  double safe_excess(double tau) const;
  // MILP_LP_RANGE_REPAIR (T-0124, on; =2 since T-0177): the guarded repair of solve() for the two results of the
  // absolute tolerances on large magnitudes. Both act only on an LP with a long variable: one whose dual tolerance
  // times its range is at least kRangeLong times the objective's tolerance, kRangeTol of max(1, |objective +
  // offset|) (T-0124's cases: 1e2 to 3e7 times; on the 240 set's roots the excess came mostly from ratios
  // below 16): that is MILP_LP_RANGE_REPAIR=1, the default until T-0177. MILP_LP_RANGE_REPAIR=2 (the default
  // since T-0177) is the wider form: every variable counts, every unverified proof is re-solved; =1 restores
  // the long variables only, =0 turns the repair off. The wider form's attempts are cheaper (T-0142): it gives
  // up before the copy when the clean-up's first pricing finds no variable to enter (the excess spread over
  // many small reduced costs: s250r10's root), does not attempt again an LP it rejected (range_signature), and
  // a proof re-solve that fails skips primal_cold's steepest-edge weights.
  // (a) Optimal, but the objective above what its own duals prove by more than the objective's tolerance
  // (safe_excess), and the long nonbasic variables' reduced costs inside the dual tolerance carry it
  // (range_gain): a primal clean-up that prices with the reduced cost times the range, accepted only if the
  // objective is then within kRangeTol of the safe bound's Lagrangian (and primal and dual feasible); else the
  // state before is restored. (b) NumericalError "unverified infeasibility proof" (the dual ratio test drops
  // pivots below 1e-9 that move a row by their range): the primal simplex, phase 1 and 2, from the basis at
  // hand with the same pricing, accepted as Optimal under the same tests; else the state before and the
  // NumericalError.
  static bool range_repair_enabled();
  static int range_repair_mode();  // MILP_LP_RANGE_REPAIR: 0 off, 1 long variables, 2 the wider form (default)
  // MILP_LP_IMPLIED_RANGE (T-0151, on by default; 0 restores the old measure): a nonbasic structural whose bound on
  // the side it would move to is infinite is measured up to the bound that one of its rows implies there (from the
  // other columns' bounds and the row's sides, with an outward bound on the rounding errors), where one exists.
  // Used (a) by move_range, so the range repair's trigger (range_gain) and its pricing see how far such a column can
  // really move; (b) by the safe bound's Lagrangian: a nonbasic column whose r_j is inside tau but beyond its
  // rounding error, on an infinite side, takes its term r_j times the implied bound (a proof) instead of the charge
  // |r_j| max(1, |x_j|), so safe_excess (the repair's trigger and acceptance) and safe_objective see the objective it
  // hides; (c) by the repair's primal clean-up: an entering structural whose implied bound on its move side is finite
  // has no ray, so entries below the ratio test's 1e-9 may block it instead of the clean-up ending Unbounded.
  // 0: none of this (bit for bit as before).
  // T-0148's cases: a reduced cost of -2.8e-8 inside the dual tolerance on a column at 0 that one equation lets move
  // to 4.9e5 hid 0.0139 of objective, and move_range's 1 kept the repair silent.
  // 2 (T-0167, the default): 1, and in proof repairs (primal_cold) (c) for every entering structural of the
  // clean-up, from its first ratio test (implied_block_); optimal repairs as under 1 (after an Unbounded end only).
  // 1: T-0151's form (v0.15.2's default), (c) only after an Unbounded end, in optimal repairs.
  static bool implied_range_enabled();
  static int implied_range_mode();  // 0, 1 or 2 (the default)
  // Tests: 0 / 1 / 2 override the environment for the whole process, -1 returns to it.
  static void set_implied_range(int mode);
  // MILP_LP_LOGICAL_RANGE (T-0357; on by default since T-0384, =0 restores the charge): MILP_LP_IMPLIED_RANGE's
  // rule for the logicals. A row whose dual
  // y_i is inside tau on the row's infinite side, its logical nonbasic, takes in the safe bound's Lagrangian (and the
  // Farkas check) the term y_i times the side that the row's activity over the column bounds implies there (its
  // least activity for y_i > 0, its largest for y_i < 0: logical_side, widened outward by its rounding errors), a
  // proof, instead of the charge |y_i| max(1, |activity|), a tolerance; and move_range measures a nonbasic logical
  // whose side it would move to is infinite up to that implied side. So safe_excess (the range repair's trigger and
  // acceptance), safe_objective and the repair's pricing see the objective such a dual hides. Where the implied side
  // is infinite (a column of the row unbounded on the side needed), the charge as before. Off: bit for bit as before.
  // T-0357's case (T-0356, presolve fuzz near_parallel 2165003 #10659, c10659/partb.mps): with perturbation on, the
  // dual simplex stopped 3.04 above the optimum -3.0972 with a G row (334.63 c7 + 0.0139 c6 >= 3.0997e10) at its
  // lower side and y = -1.1e-8; the charge, 342.03, was exactly the safe bound's sum less the objective, so the
  // excess read 0 and the repair stayed silent. The row's largest activity is 3.12774e10 (a range of 2.8e8), and
  // |y| times that range is the gap.
  static bool logical_range_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_logical_range(int mode);
  // MILP_LP_RATIO_RANGE (T-0435, on by default since T-0550, =2 since T-0586; =0 turns it off): a nonbasic structural whose reduced cost has a certain wrong sign
  // inside the dual tolerance on an infinite side, with no implied bound there (MILP_LP_IMPLIED_RANGE), is measured
  // by the ratio test of its column at the optimal basis (measure_ratio_ranges: one ftran, the step to the first
  // basic variable's bound) instead of by 1. At most kRatioCols columns per check, the largest reduced costs first,
  // without those that one row's basic variables prove too short a step for the repair's pricing (ratio_step_below);
  // where no basic variable blocks, or the step is shorter, the old measure. Used (a) by move_range, so by the range
  // repair's trigger (range_gain) and its pricing; (b) in the hidden charge (MILP_SAFE_HIDDEN, needed on), so by
  // safe_excess (the repair's trigger and acceptance) and safe_objective (*below, the value less that charge). The
  // step is one basis's estimate and no proof: it never enters the Lagrangian or its error term, and where it counts
  // it only lowers what is claimed. Off (=0): bit for bit as before T-0435.
  // T-0432's case (scaled_slack 4130002 #5126, lp2.mps): 1.7e-6 y2 - w1 >= -0.2245 with y2 >= 0 unbounded and free
  // of cost, w1 <= 4.34 at cost -0.05: y2's reduced cost -8.7e-8 over a step of 2.4e6 is 0.206 of objective, and the
  // measure 1 kept the repair silent (-0.0112 for -0.2171).
  static bool ratio_range_enabled();
  // MILP_LP_RATIO_RANGE=2 (T-0568): the logicals too, by the same tests, where MILP_LP_LOGICAL_RANGE gives their row
  // no implied side that way (its own measure in move_range); a logical's column is its unit column, its row the one
  // that ratio_step_below reads. Used as a structural's step in move_range, and in the safe bound's charge of a row
  // whose side is infinite (y_i within tau: the logical's reduced cost is -y_i), unscaled by 1 / rscale_i there. The
  // logicals compete with the structurals for the kRatioCols ftrans. The default since T-0586; =1 (the structurals
  // only, T-0550's default) and =0: bit for bit as before T-0568.
  // T-0565's case (scaled_slack 5640001 #8275, -7.3479 for -7.3748 since v0.11.0 or before): presolved to r0: y1 -
  // 0.204 w1 >= 0, r1: y1 - y2 >= -0.059, y2 in [0.059, 3.7e5] at cost -7.2e-8, y1 >= 0 free of cost. The repair's
  // clean-up ended with r0's logical (lb -inf, ub 0) at its ub with d = +3.6e-8, below the pricing's tolerance:
  // moving it down raises y1 and lets y2 rise to its ub, a step of 7.5e5, 0.027 of objective, and the measure 1 of
  // the logical (and of the row's charge) accepted the repair at -7.3479.
  static bool ratio_range_logicals();
  // Tests: 0 / 1 / 2 override the environment for the whole process, -1 returns to it.
  static void set_ratio_range(int mode);
  static constexpr Index kRatioCols = 16;
  // T-0503: the optimal repair's clean-up measures the steps again on its own optimal basis and goes on while a column
  // passes the pricing, at most kRatioRounds times (range_repair).
  static constexpr int kRatioRounds = 4;
  // MILP_LP_RATIO_DEGEN (T-0699, =2 by default since T-0723): a measured ratio step says how far a column moves before
  // the first basic variable blocks, not how far it goes once that one has left the basis (T-0694's mechanism M4). Where
  // the step is 0 the column was left out, and where it is short it looked harmless, though the loss lay behind a
  // degenerate pivot or several pivots away: nothing was repaired, and the safe bound's hidden charge did not show it.
  // =1: a column of certain wrong sign whose side is open (infinite, no implied side) and whose step is 0, or that a row
  // proves too short for the pricing, gets a nominal step instead: kDegenStep times the length at which its reduced cost
  // passes the pricing (g / |d_j|, g a tenth of the objective's tolerance). It then counts as ten times that tolerance,
  // so the repair starts and prices it, and its clean-up finds the true way. T-0694's 26 cases of the 136 wrong answers
  // without presolve, and 4 of the 5 that seed 11 keeps with the LP switches of T-0697, T-0681, T-0701 and T-0698 on.
  // =2: every such column that some basic variable blocks, however long its step, gets at least the nominal one; and a
  // repair that begins with a nominal step prices every open column (a basic one with an infinite side, too: it may
  // leave the basis) at its noise floor instead of g over a range that is only its first step: 1e-13 (1 + |c_j|), or with
  // MILP_LP_DUAL_FLOOR_REL the basis's own (dual_floor). The way goes through columns that the pricing by one step leaves
  // out. T-0694's 32 cases of a short step: 27 right, 30 with MILP_LP_DUAL_FLOOR_REL; the other two have values of 1e12
  // to 1e28. #1435: -58 for -154, the way two pivots long. A repair rejected at this pricing runs once more as at =1.
  // A column that nothing blocks keeps the old measure: it may be a ray (MILP_LP_OPEN_RAY). Or the ftran dropped the
  // entry that blocks it (1e-14, absolute), and such a column is in no part of the safe bound's charge: min -q, p = 2^47 q,
  // v = p - q, p - v <= 1 (optimum -1) ended at 0, where p has the reduced cost -2^-47 and blocks by 2^-47 (T-0781; at
  // =2 the repair ended Unbounded first, and the second try at =1's pricing was accepted). So a repair of an optimal solve
  // that ends with such a column, whether it began with a nominal step or not, is accepted only as a ray that
  // MILP_LP_OPEN_RAY's test proves there, and the solve is then Unbounded; else it is rejected. NUMERIC is the answer
  // (2^37 to 2^56 without presolve). Ratio 1 #3357, #16304 and #19112: wrong by a repair without a nominal step.
  // With MILP_LP_DUAL_FLOOR_REL the same holds for a column under the old noise floor and above the basis's own (T-0751):
  // T-0749's chain of two products of 2^22, optimum -1, where w = 2^44 q has the reduced cost -2^-44 and a step of 0.
  // The nominal step is no measure, so it is used only where the ratio steps are: the repair's trigger and pricing, and
  // the hidden charge (it never enters a bound's value or its error term; it only lowers what is claimed). The repair is
  // accepted by the same test as any other, with the steps of its own last basis, nominal ones included, and by the one
  // above: a column left with a certain wrong sign rejects it, and the solve then reports its safe bound.
  // check_counts().degen_*: degen_cols, degen_refused and degen_rays 0 and the solve is the one without the switch. The
  // log's "LP nominal ratio steps" counts every LP of the solve. With a trace: "mark nd", "mark nu".
  static int ratio_degen_mode();  // 0, 1 or 2 (the default)
  // Tests: 0 / 1 / 2 override the environment for the whole process, -1 returns to it.
  static void set_ratio_degen(int mode);
  static constexpr double kDegenStep = 100.0;
  // The pivots of a repair that only nominal steps started, its rounds included (others: 1000 + 2m). T-0694's cases
  // take 1 to 3.
  static constexpr long long kDegenPivots = 100;
  // MILP_LP_STEP_FTRAN_SCALE (T-0752, on by default since T-0723): the ftran of a ratio step drops entries below an
  // absolute 1e-14. A column that is tiny in every (scaled) row loses its entries there, and with them the basic
  // variable that ends the step: nothing blocks, no step is recorded, and the safe bound charges the column by 1
  // (T-0743's LP, private family "ratio" seed 1 #19112: a column of 2^-49, a step of 1.8e16 worth 0.00146 of objective,
  // the safe bound itself past the optimum). With the switch a column whose largest entry is below 1 is measured once
  // more, scaled by a power of two to a largest entry of 1 to 2 and the result scaled back, and that step counts. Only
  // the ratio steps: the solve's own ftrans and pivots keep the column as it is, so a repair may not find the way, and
  // the solve then reports its safe bound. It is a net for the claim, not the cure (that is MILP_LP_COL_SCALE).
  // check_counts().step_*: step_found and step_changed 0 and the solve is the one without the switch, its work included
  // (the second ftran is counted as work only where it gives another step). The log's "LP ratio steps on a scaled
  // column" counts every LP of the solve.
  static bool step_ftran_scale_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_step_ftran_scale(int mode);
  // MILP_LP_LAZY_HARRIS (T-1071, off): the dual ratio test does not divide for a candidate whose exponents show it past
  // the first Harris group, and makes up for it if bound flips pass that group (lazy_ratio.hpp). The same groups, flips,
  // pivots and values to the last bit, and the same work() (count_iteration_work knows nothing of the divisions). Only in
  // LPs marked by set_lazy_ratio: the search marks its own where the solve's first presolved problem has at least 1024
  // columns of 8 entries on average (lazyratio::eligible); copies keep the mark, load() does too.
  // MILP_DEBUG_LP_LAZY=1 counts (check_counts().lazy_*, one line in the log, with the switch off as well); =2 also runs
  // the ordinary test beside it and aborts at the first record that differs.
  static bool lazy_harris_enabled();
  static int lazy_harris_debug();
  // Tests: the switch and the debug level for the whole process, -1 returns to the environment.
  static void set_lazy_harris(int mode, int debug = -1);
  void set_lazy_ratio(bool on) { lazy_ratio_ = on; }
  bool lazy_ratio() const { return lazy_ratio_; }
  // MILP_LP_PIVOT_MASK (T-1074, off): the row-wise scatter of a pivot row that is read for the nonbasic columns only drops
  // the basic ones by whole words of 64 columns (pivot_mask.hpp). The same list, values, pivots and work() to the last
  // bit; the dense paths and the full tableau rows stay as they are. =1: in LPs marked by set_pivot_mask: the search marks
  // its own where the solve's first presolved problem passes pivotmask::eligible (at least 512 rows, at most twice as many
  // columns, 3 entries a column); copies keep the mark, load() does too. =2: in every LP (for tests). An LP whose masks
  // would take more than max_bytes keeps the ordinary scatter.
  // MILP_DEBUG_LP_PIVOT_MASK=1 counts (check_counts().mask, two lines in the log, with the switch off as well); =2 also
  // runs the ordinary scatter beside it, aborts at the first difference, and leaves NaN in the basic columns' entries.
  static int pivot_mask_mode();
  static int pivot_mask_debug();
  // Tests: the switch and the debug level for the whole process, -1 returns to the environment.
  static void set_pivot_mask_mode(int mode, int debug = -1);
  void set_pivot_mask(bool on, long long max_bytes = pivotmask::kMaxBytes) {
    pivot_mask_ = on;
    masks_.set_cap(max_bytes);
  }
  bool pivot_mask() const { return pivot_mask_; }
  long long pivot_mask_cap() const { return masks_.cap(); }
  // MILP_LP_OPEN_LIST (T-1173, found by T-1154; 1 by default, 0: off): what the check after every optimal solve reads. It passes
  // over all rows and columns several times (measure_ratio_ranges, range_gain, MILP_LP_OPEN_RAY's two tests) for the few
  // that can matter. With the switch one pass without branches lists the nonbasic variables with an infinite bound, and
  // those loops read the list; range_gain picks the wrong-signed reduced costs the same way. Same candidates in the same
  // order, so the same result bit for bit. =2 also runs the loops over all variables, compares and aborts at the first
  // difference.
  static int open_list_mode();
  // Tests: 0 to 2 for the whole process, -1 returns to the environment.
  static void set_open_list(int mode);
  // MILP_LP_DUALS_BY_ROW (T-1382, found by T-1368; 1 by default since T-1422, 0: off): the reduced costs recomputed from
  // scratch (compute_duals: after every refactorization, at cold starts) are formed over the rows with a nonzero dual, where
  // those hold less than half of the matrix, instead of over all columns (reduced_costs.hpp). The same values, so the same
  // pivots, work() and result. =2 also runs the loop over the columns, aborts at the first difference, and counts both
  // forms' uses (check_counts().duals_by_row, duals_by_col).
  static int duals_by_row_mode();
  // Tests: 0 to 2 for the whole process, -1 returns to the environment.
  static void set_duals_by_row(int mode);
  // MILP_LP_REFUSED_BOUND (T-0806, found by T-0781; =3 by default since T-0723): an optimal solve can keep a column whose
  // reduced cost still moves it toward an infinite side and that no ratio step measures ("open"): it stands at its nominal
  // step (MILP_LP_RATIO_DEGEN), its step is 0 or a row proves it too short, or nothing blocks it. The safe bound charges such a
  // column |d_j| max(1, |x_j|, |l_j|) and the nominal step, an estimate, so the bound may lie above the LP's optimum, and
  // the search closed nodes by it: min -q, p = 2^k q, v = p - q, p - v <= 3, q integer (optimum -3) was OPTIMAL 0 at its
  // root from 2^40 on without presolve, since p has the reduced cost -2^-k and 3 2^k to go.
  // =1: such a solve has no bound if its range repair was refused, or not tried again after a refusal. =2: also where no
  // repair began: a column that nothing blocks has no step at all, so its charge is too small to start one (the chain with
  // a binary beside it from 2^47 on, where the ftran drops the entry that blocks p). And after a refusal =2 asks no more
  // than a column with a measured step: the step ends at the first block, and the optimum can lie many pivots beyond it
  // (ratio seed 11 #18949: 50 charged, 5.9e8 to go).
  // "No bound": safe_objective gives -inf, as for an unsafe LP, and the search branches. A node with nothing left to
  // branch on, and so every pure LP, goes to the LP with its integers fixed, as any node whose LP is unsafe: the optimum
  // of that LP closes it unproven, or under MILP_FIXED_LP_SAFE only with its proof; else the node is dropped (NUMERIC).
  // It needs the switches that see the column: MILP_LP_DUAL_FLOOR_REL (from 2^44 the reduced cost is below the old noise
  // floor) and, for =1, MILP_LP_RATIO_DEGEN (without a nominal step few repairs begin, so few are refused). Alone it
  // turned a NUMERIC answer into a wrong OPTIMAL (t0723_prod7299_495.mps): on only together with them.
  // =3 (T-0852): as =2, and also a column whose computed reduced cost does not show it. The duals come from the factor the
  // solve ends with, and a Forrest-Tomlin update leaves out entries below 1e-14 (absolute, LuFactor::ft_update): a row dual
  // of -8.3e-15 was read as 0 after three updates, with it the reduced cost of a column 3.4e15 from its optimum, nothing was
  // open, and the LP's objective closed the node with the optimum (prod 7299 #2598: OPTIMAL -45.0077 for -64, where =0 and
  // =1 end NUMERIC). A fresh factor has that dual, and so has one refinement step on the old one, which measure_noise makes
  // (dy; only as the size of the noise for MILP_LP_DUAL_FLOOR_REL). At =3 a nonbasic column that the duals y + dy certainly
  // move to an infinite side goes through the same step tests and counts as open by them. Nothing else of the solve reads
  // it: no repair starts or prices by it, so the LP is the one of =2 but for its bound, and the model ends right or NUMERIC.
  // "Certainly": beyond what dy leaves and beyond a few roundings of the terms of d_j (noise_e_), its own and, by B^-1 a_j,
  // those of the basic columns: data that cancels in decimals and not in doubles leaves 1e-17 to 1e-15 on many columns of
  // ordinary models (at most some 10 roundings; the columns behind wrong answers stood at 3e12 of them and more). Not seen: a
  // basis on which dy does not bring the residual down to a tenth, and a column that dy moves by more than the dual
  // tolerance. Two btrans and two passes over the rows after an optimal solve with a column that dy could move at all (a
  // far side, and no reduced cost of the right sign beyond the dual tolerance), counted as work only where one is found
  // moved, and an ftran for each of these.
  // A remainder of the refinement itself is neither: where the true dual is 0, y + dy leaves some 1e-32 to 1e-37 of either
  // sign, 1e11 times noise_e_ (which is measured on that same nothing), and ordinary LPs of small integers lost their bound
  // by it after a warm start (T-0723). A column that could not gain the repair's threshold g in a step of kFarStep is not
  // counted.
  // Not counted as open: the columns past the measure's caps (kRatioCols ftrans, one pass over the rows); =3's come last.
  // check_counts().open_*: open_refused and open_unrepaired 0 and the solve is the one without the switch; open_unseen:
  // those of them with a column that only =3 shows. The log's "LPs without a bound" counts every LP of the solve.
  static int refused_bound_mode();  // 0 to 3 (the default)
  // Tests: 0 to 3 override the environment for the whole process, -1 returns to it.
  static void set_refused_bound(int mode);
  static constexpr double kFarStep = 1e20;  // in the model's units; the steps behind wrong answers were up to some 1e16
  // MILP_LP_DUAL_FLOOR_REL (T-0697, on by default since T-0723): when a nonbasic variable's reduced cost of the wrong
  // sign is noise. The repair's pricing calls it noise up to a millionth of the dual tolerance (1e-13), the ratio
  // steps' measure and the safe bound's hidden charge up to 1e-13 (1 + |c_j|): absolute floors, which a column of small
  // cost with a long step falls under. T-0694's case (default settings, a four-variable LP with entries from 2^-18 to
  // 2^6): a reduced cost of 8.5e-14 over a box of 2^32.6 is 5.5e-4 of objective, the clean-up found no variable to
  // enter, and -14.2476 was printed for -14.25. With the switch the floor is the smaller of the old one and the error
  // that the reduced cost at hand can have at this basis (measure_noise, dual_floor). With y the computed row duals,
  // r = c_B - B^T y summed error-free (exact_dot.hpp) and dy the solution of B^T dy = r, the basis's own duals are
  // y + dy up to the error of dy, so a reduced cost is off by a_j^T dy and by its own rounding; the floor is
  // 2 sum_i |a_ij dy_i| plus the rounding (measured: the difference to the error-free value) and stands only where dy
  // brings the residual down to a tenth. An estimate after the fact with a factor of two and that test, not a bound on
  // |B^-1|: a floor too low costs a repair in vain or a lower safe bound, never a wrong one. Where the basis is too
  // badly conditioned for it, the old floor stands.
  // Used wherever the old floors are: the pricing (range_price, for range_candidate and range_repair's two passes), the
  // ratio steps' candidates (measure_ratio_ranges), the hidden charges on columns and rows (lagrangian_safe, with the
  // costs and the LP's own duals only: a Farkas ray's rules are as before). Strict safe bounds (set_safe_strict) take a
  // sign that only the new floor calls certain as a hidden charge too; -inf stays for what the old floor calls certain.
  // The work of a measure (two btrans, two passes over the rows) is not counted unless it lets a column into the ratio
  // steps, so that the deterministic clock of a solve where the new floor does nothing is the one without the switch; a
  // timed comparison carries it.
  // A rejected repair that only the new floor started (floor_only), or whose clean-up entered a column by it, is not
  // tried again while the excess is the same (kFloorSame, the last kFloorKept such excesses): a search's node LPs differ
  // in a bound somewhere else, so range_signature's test does not know them. The first kind then ends as a rejected one,
  // with the safe bound; the second runs with the old floors, as without the switch.
  // check_counts().floor_*: where floor_cols, floor_steps, floor_charges and floor_repairs are 0 the solve is the one
  // without the switch.
  static bool dual_floor_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_dual_floor(int mode);
  static constexpr double kFloorSame = 1e-6;
  static constexpr size_t kFloorKept = 4;
  // MILP_REPAIR_TINY_BLOCK (T-0380; on by default since T-0381, =0 switches it off): in the optimal range repair's
  // primal clean-up only (primal_loop while tiny_block_ is set: not in proof repairs, not in any other
  // primal_loop), an entry of the entering column at or below the ratio test's floor (0 < |alpha| <= 1e-9) blocks
  // when the step (the entering variable's range or Harris's theta_max, the smaller) would push its basic variable
  // past its bound by more than its tolerance (ptol ftol_j). The first such entry by its ratio with the tolerance
  // leaves, at its exact ratio. Otherwise the ratio test is as before. Off: bit for bit as before.
  // T-0376's case (scaled timewindow 2240003 #4507, wrong 552.878 for 545.169 since the MILP_AGG_PIVOT flip): the dual
  // simplex stopped with t3's reduced cost -6e-8 inside the dual tolerance over its range of 2.7e8, 7.71 above the
  // safe bound. The repair's clean-up entered t3; r4's logical had the entry -9.155e-10 and blocked 2795 units of t3
  // before c1's bound, but under the floor it did not block, the step overshot r4 by 0.042 in row units, and the
  // repair was rejected primal infeasible. With the rule, r4 leaves and the repair is accepted at the optimum.
  static bool repair_tiny_block_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_repair_tiny_block(int mode);
  // MILP_RANGE_REPAIR_STOP (T-1200): a tiny pivot can leave a basis that is singular to the factorization, which puts a
  // logical in place of a column; the clean-up then goes on from another basis than the one it priced, and can come
  // back to the same tiny pivot until its cap of 1000 + 2 m pivots (neos-5018451-chiese: 34440 of the 34595
  // factorizations of one clean-up). At this many such bases the clean-up ends and the repair is rejected.
  static constexpr int kTinySingular = 10;
  // MILP_LP_IMPLIED_PROP (T-0166, off by default): where no single row bounds a column's infinite side (implied_side
  // infinite), the bound that the rows imply together: bound propagation over all rows from the columns' and rows'
  // bounds (prop_side), each step widened outward by a bound on its rounding errors, so valid for every point of the
  // LP's feasible set. implied_side then returns it, and all of MILP_LP_IMPLIED_RANGE's uses see it (move_range, the
  // safe bound's Lagrangian and the Farkas check, the repair's clean-up). Only while MILP_LP_IMPLIED_RANGE is on.
  // T-0166's cases: min -f, y - 5 f = 0, z - 1e9 f = 0, f >= 0, y in [0, 1], z free stopped at 0 (optimum -0.2) with
  // z nonbasic at 0 and d_z = -1e-9 inside the dual tolerance: z <= 2e8 needs both rows (f <= 0.2 from the first).
  static bool implied_prop_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_implied_prop(int mode);
  // MILP_SAFE_HIDDEN (T-0367; on by default since T-0381, =0 switches it off): where neither an implied bound
  // (MILP_LP_IMPLIED_RANGE, one row) nor an implied side (MILP_LP_LOGICAL_RANGE) takes a nonbasic variable's term
  // and its r_j (y_i) is inside tau with a certain sign on its infinite side, the charge |r_j| max(1, |x_j|, finite
  // bounds) equals the term dropped at the current value, so safe_excess read 0 and the repair stayed silent however
  // far the variable can move. With the switch (a) safe_excess adds those charges (safe_hidden: the variable moved
  // by move_range's measure, as range_gain counts it), so the range repair fires on them and accepts only an LP
  // without them beyond its tolerance; (b) safe_objective gives an LP whose hidden charges still exceed that
  // tolerance (the repair did not run, was rejected, or left them) as below its objective, at the safe bound less
  // those charges: the search's users of *below (reduced-cost fixing at the root, the nodes, the cut loop and the
  // lurking bounds; the integral closure; strong branching's adoption) refuse it. Off: bit for bit as before.
  // T-0367's case (presolve fuzz timewindow 3370002 #9892): the presolved root LP stopped at 431.2122666 (optimum
  // 430.838) with c0 at its lower bound 1.55e9, no upper bound, r0 = -1.4e-8; c0's finite upper bound needs two
  // rows (MILP_LP_IMPLIED_PROP finds it), the charge 21.86 hid the term, and root reduced-cost fixing then fixed a
  // binary of the optimum to 0 (447.85).
  static bool safe_hidden_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_safe_hidden(int mode);
  // MILP_LP_LAGR_RANGE (T-0180, on by default; 0 restores the shortcut as before): the objective cutoff's Lagrangian
  // (lagrangian_bound) charges a column with |d_j| < 1e-11 (|d_j| + e_j) max(1, |x_j|, its finite bounds), which
  // bounds d_j x_j only where the side d_j's sign points to is finite. With the switch, a column whose sign is
  // certain (|d_j| above its rounding error e_j) and whose bound on that side is infinite takes the term d_j b at
  // the bound b that one of its rows implies there (lagr_side: structurals as implied_side, logicals from their row's
  // activity), and the Lagrangian is -inf (no stop) where none does. T-0177's cases: a free column with
  // d_j = -1.6e-13 and 7.7e-12 at x_j = 0 that its rows put at 1e7..1e10 and -1e9: the charge hid 2e-3 and 7.7e-3,
  // the root closed at -9 over the optimum -10.
  // =2 (T-0186, off by default): where no single row bounds that side (lagr_side infinite), and on a column with
  // |d_j| >= 1e-11 (sign certain) whose bound on that side is infinite, the bound there that propagation over the
  // rows and the objective row c^T x <= cutoff implies (cut_side). Valid for the cutoff test only: every point of the
  // LP's feasible set with c^T x <= cutoff lies in the propagated box, so a Lagrangian over that box above the cutoff
  // still proves that none exists. pk1: [0, inf) deviation columns bounded by x_k <= t (one row) and t <= cutoff (the
  // objective); under =1 96361 of 117890 cutoff Lagrangians were -inf and its stops fell from 106951 to 21527.
  static bool lagr_range_enabled();
  static int lagr_range_mode();  // 0, 1 (the default) or 2
  // Tests: 0 / 1 / 2 override the environment for the whole process, -1 returns to it.
  static void set_lagr_range(int mode);
  static constexpr double kRangeTol = 1e-6;
  // The default relative gap (SolverParams::mip_rel_gap, 1e-4) over the objective's tolerance: from there on
  // one variable inside the dual tolerance can move the LP value by more than the gap the search promises.
  // Below it the value stays inside the gap unless many variables add up (the wider form's case).
  static constexpr double kRangeLong = 1e-4 / kRangeTol;
  // After a solve that returned Infeasible: row multipliers y (size num_rows)
  // proving it, i.e. y^T A x has no value in the range implied by the row
  // bounds over the column box (the sign of y is not normalized). Returns
  // false if the last solve did not end with such a proof.
  bool farkas_proof(std::vector<double>& y) const;
  // farkas_bound of the ray the last Infeasible result was verified with (MILP_FARKAS_CHECK).
  double farkas_margin() const { return farkas_margin_; }
  // The Lagrangian bound that confirmed the last CutoffReached (the stop needs it above the cutoff).
  double cutoff_lagrangian() const { return cutoff_lagr_; }
  // MILP_CUT_ROWTOL=64 (T-0258, counting only): per row, the relaxation d_c of its side that the cut in it would
  // carry (Cut::tol, in the unscaled row's units; 0 for model rows and cuts from exact rows). Kept through
  // add_rows (new rows 0 until set) and remove_rows; load clears it; empty unless a carry was set. Not used by
  // any solve under 64 alone.
  // MILP_CUT_ROWTOL=128 (T-0262, the lazy form; the default, read when an LP gets its first carry): the cut
  // stays tight in the LP and its carry is charged where a decision rests on the row. The safe bound and the
  // Farkas check (lagrangian_safe) and the cutoff stop's Lagrangian (lagrangian_bound) take each carried row's side
  // at b + d_c: they drop by D = sum |y_c| d_c (bounded above for its rounding). Where a certificate holds only
  // without D (a cutoff stop, a ray), solve() widens the carried rows' sides by their carries (widen_carried_rows)
  // and continues the dual simplex from the basis it has, then decides on that LP: what MILP_CUT_ROWTOL=1's LP would
  // have had for those rows. The rows stay widened until tighten_carried_rows (the search: each node's start) or
  // set_row_bounds on the row. A widened row carries nothing more (lazy_carry 0; row_carry keeps its d_c).
  void set_row_carry(Index i, double d);
  double row_carry(Index i) const { return i < static_cast<Index>(carry_.size()) ? std::abs(carry_[i]) : 0.0; }
  bool has_carry() const { return !carry_.empty(); }
  Index carried_rows() const;  // rows with a carry > 0
  bool carry_lazy() const { return carry_lazy_; }
  // The carry still charged on row i: its d_c while its sides are tight under the lazy form, else 0.
  double lazy_carry(Index i) const {
    return carry_lazy_ && i < static_cast<Index>(carry_.size()) && carry_[i] > 0.0 ? carry_[i] : 0.0;
  }
  // Row i's activity sides as the implied bounds (row_side, lagr_side, prop_rounds, so build_prop and
  // build_cut_prop) take them, scaled: [-ub_[n_ + i], -lb_[n_ + i]]. MILP_CUT_ROWTOL=128: a tight carried row's
  // finite sides moved out by its carry (d_c rscale_i, rounded outward), so that a bound derived from a cut holds for
  // the model with the cut at b + d_c, as the safe bound's own terms do; the logical's bounds otherwise.
  double side_hi(Index i) const;  // the upper side, -lb_[n_ + i]
  double side_lo(Index i) const;  // the lower side, -ub_[n_ + i]
  // Widens every tight carried row (lazy form only): each finite side moves out by its carry (rounded outward).
  // Returns the number of rows widened. Between solves only.
  Index widen_carried_rows();
  // Restores the tight sides of the widened rows (the sides they had when widened).
  void tighten_carried_rows();
  bool carry_widened() const { return carry_wide_; }
  // After safe_objective under the lazy form: the upper bound on D it subtracted (0: none), and the bound it would
  // have returned without it (the LP's own: objective() where its safe bound confirms it, else that safe bound).
  double safe_carry() const { return safe_.carry; }
  double safe_uncarried() const { return safe_.uncarried; }
  // MILP_CARRY_WAIVE (T-0483, off by default): under the lazy form an objective bound is not charged a D of at most d
  // (0, the default: every D is charged, bit for bit as without this), with relative at most d max(1, |the bound|)
  // (the bound with the objective's offset, what the user sees). Only the two objective bounds: safe_objective
  // (safe_carry is then 0) and the cutoff stop's Lagrangian. Farkas proofs, conflicts, the implied sides and
  // safe_bound itself stay charged. The search sets kCarryWaive on its root LP when the objective is not integral
  // (there d below the cutoff is a whole unit: set_closing_margin's LPs are never waived); copies keep it, load()
  // does not reset it. MILP_SAFE_CONTOBJ: no D beyond closing_tol is waived, as no excess beyond it is trusted.
  // Against the rows relaxed by their tolerance such a bound is up to that much (in the
  // objective's units: presolve does not scale the objective) too high, so a closure can lose points better than
  // the cutoff by at most that; every closure measures against the cutoff, so this does not add up over the tree
  // (relative: a bound far above the cutoff has a larger tolerance, but closes the node by far more than it).
  // neos-3402294-bobin: D = 3e-7 held the bound below the gap test with the optimum 0.06725 in hand, and the search
  // worked through thousands of open nodes at that bound.
  static constexpr double kCarryWaive = 1e-6;
  void set_carry_waive(double d, bool relative = false) { carry_waive_ = d, carry_waive_rel_ = relative; }
  double carry_waive() const { return carry_waive_; }
  bool carry_waive_relative() const { return carry_waive_rel_; }
  // D = sum_i |y_i| carry_i for unscaled row multipliers y (row_duals, farkas_proof): how much lower the
  // Lagrangian of y is with each carried row's side widened by its carry.
  double carried_charge(const std::vector<double>& y) const;
  // A debug diagnostic (MILP_CUT_ROWTOL=64 with a debug solution): for a point x (size num_cols) and unscaled row
  // multipliers y with d = c - A^T y, the terms of c x - Lagrangian(y) = sum_i y_i (a_i x - side_i) + sum_j d_j
  // (x_j - bound_j) that are below 0, as positive sums: out[0] rows before first_cut, out[1] later rows without a
  // carry, out[2] carried rows beyond their carry, out[3] carried rows within it, out[4] columns. The terms whose
  // side is infinite (y_i or d_j of the wrong sign, within the dual tolerance): out[5] sum y_i a_i x over such rows,
  // out[6] sum d_j x_j over such columns; out[7] the Lagrangian's finite part (sum y_i side_i + d_j bound_j over
  // the rest), out[8] c x with the LP's costs: c x = out[7] + (the terms) exactly up to rounding. Rounded to nearest.
  void wrong_side(const std::vector<double>& x, const std::vector<double>& y, Index first_cut, double out[9]) const;
  // safe_bound(y, tau) with zero costs: a lower bound on 0 over the LP's feasible set, so > 0 proves the LP
  // infeasible (Neumaier and Shcherbina's certificate for a ray y: the rows' sides y_i b_i minus the largest
  // (A^T y)^T x over the column box, with the same rounding error terms).
  double farkas_bound(const std::vector<double>& y, double tau) const;
  // Infeasible is only returned with a ray that passes farkas_bound > 0 on the unscaled data (rows incl. added
  // ones, current column bounds; tau 1e-9 relative to the largest |y_i|). A ray that fails is retried once from a
  // fresh factorization, then the solve returns NumericalError ("unverified infeasibility proof"), which callers
  // treat as an unsolved LP (no pruning). MILP_FARKAS_CHECK=0: rays are not verified.
  static bool farkas_check_enabled();
  // MILP_FARKAS_STRICT (T-0428; on by default since T-0473): a ray is a proof only without the charges for infinite
  // bounds. The ray's entries on a column's infinite side (|r_j| up to tau, beyond its rounding error, no implied
  // bound: MILP_LP_IMPLIED_RANGE) are charged |r_j| max(1, |x_j|, the finite bound), which holds only while the column
  // stays near its current value: one that moves further pays for the row. T-0428's cases: scaled timewindow 2381003
  // #6329's root probe (r = -1.16e-10 on a column at its lower bound 1.03e9 with no upper one; value 0.361, charge
  // 0.120, called a proof; a point has the column at 3.83e9), slack 1077003 #11484's root (-4.2e-10 on a column at
  // 7.07e7: INFEASIBLE, a point exists). With the switch:
  // (a) the Farkas check refuses such a ray (a row multiplier on an infinite side counts as 0, which is exact, unless
  //     MILP_LP_LOGICAL_RANGE takes the implied side);
  // (b) the dual simplex, where its ratio test finds no pivot and the check refuses the ray, pivots on a column that
  //     the test's floor of 1e-9 left out: one whose bound the way it would move is infinite (no implied one) and
  //     whose entry is at least 1e-11 (tiny_entry; from a fresh factorization, which is made first; at most
  //     kTinyTries a solve). #11484's column has all its scaled entries near 4e-10, so nothing else lets it enter;
  // (c) a ray that still fails ends as any unverified proof (NumericalError, not pruned), with ray_charged() true
  //     (the search counts it, and branches on the node without its LP: the root too, MILP_ROOT_UNSOLVED).
  // MILP_FARKAS_STRICT=0: bit for bit as before.
  static bool farkas_strict_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_farkas_strict(int mode);
  // The last solve failed on a ray that MILP_FARKAS_STRICT refused and that is a proof with its charges.
  bool ray_charged() const { return ray_charged_; }
  // MILP_FARKAS_RETRY_CAP (T-0559; on by default since T-0591, 0: off): verify_infeasible's retry from a fresh
  // factorization has the charged retry's iteration cap (its iterations so far + 1000 + 2m) when the refused ray was
  // not charged as well, and at the cap the solve ends as an unverified proof (NumericalError). Without it such a
  // retry has no limit: a tree worker's LP has no work limit, and momentum1's retry ran 554 s of 600 (T-0558). Below
  // the cap the retry takes the path it takes without the switch (the dual loop's cycle watch stays on):
  // check_counts().farkas_retry_capped counts the retries the cap stopped, so a solve that counts none is the one
  // without the switch.
  // The same switch caps run()'s primal loop after dual phase 1 (the basis dual infeasible with the true costs) at
  // its iterations so far + 1000 + 2m, and the solve fails there (NumericalError): momentum1's node LP, re-solved by
  // the search's recover_lp after a capped retry, ran in that loop to the clock (T-0559). check_counts()
  // .dinf_primal_capped counts those; with both counts 0 the solve is the one without the switch.
  static bool farkas_retry_cap_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_farkas_retry_cap(int mode);
  // MILP_FARKAS_RECHECK (T-0477; on by default since T-0473; acts with MILP_FARKAS_STRICT only). T-0473's fuzz lost
  // two answers to MILP_FARKAS_STRICT alone: an LP whose charged ray came after one that only the check's rounding term
  // refused, and a pivot of (b) on a ray that no charge keeps from being a proof (T-0475). With the switch:
  // (1) where the charges would close the LP, its rays (the refused one, the one before the retry) are evaluated once
  //     more error-free (exact_dot.hpp) by the same strict rule; one is a proof if its margin is more than the model's
  //     primal tolerance of 1e-6 can be worth (with less the LP may have points within it, and the ray stays
  //     refused). So an LP closed here is one closed without MILP_FARKAS_STRICT as well;
  // (2) the pivot (b) is made only where the refused ray is a proof with its charges.
  static bool farkas_recheck_enabled();
  // The last solve ended Infeasible on a ray that only the error-free evaluation accepted (this switch's or
  // MILP_LP_SAFE_EXACT=1's; farkas_margin() is that margin). The LP is infeasible, but plain arithmetic cannot judge the
  // ray: no caller aggregates rows with it (farkas_proof) to learn a constraint (T-0495: such a conflict was invalid
  // by 25 times its tolerance).
  bool ray_rechecked() const { return has_farkas_ && ray_rechecked_; }
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_farkas_recheck(int mode);
  // MILP_FARKAS_TOL (2 by default since T-0171; 0: nothing is computed, as before). 1 counts the verified rays
  // that prove the LP infeasible exactly but not with every row and column widened by the primal tolerance of the
  // solve's feasibility tests:
  // farkas_bound at most sum_i |y_i| t_i + sum_j |(A^T y)_j| t_j (t in unscaled terms: ptol on a column,
  // ptol min(1, s_i) / s_i on a row scaled by s_i). Such an LP may have points within the tolerance (a model
  // feasible only inside it: the search lost them at the root, T-0135). 1 counts only (check_counts: farkas_tol_*).
  // 2 also acts: such a verdict is re-solved by the dual simplex on the LP with every bound widened by a share of
  // its tolerance (farkas_tol_resolve); an optimum with every variable within its tolerance of the true bounds
  // is returned as Optimal (its point and objective are the widened LP's: a relaxation, so a valid bound),
  // anything else restores the solver and returns Infeasible as before (NumericalError only with
  // MILP_FARKAS_TOL_VERIFY, below: the widened LP Infeasible on a ray that does not verify). In the solve
  // itself, so every caller has it: node LPs, node cut rounds, strong branching, heuristics' leaf LPs, sub-MIPs;
  // not where a caller turns it off (LpOptions::farkas_tol_resolve: the root cut loop's rounds, dive steps).
  static int farkas_tol_mode();
  // Tests: a mode >= 0 overrides the environment for the whole process, -1 returns to it.
  static void set_farkas_tol(int mode);
  // primal_loop's rules in the clean-up after the perturbation's removal (all off by default; simplex.cpp,
  // g_cleanup_rules): the zero steps in all after which it hands over to primal2_loop (MILP_LP_PRIMAL2_TOTAL; 0:
  // never), the share of the entering column's largest entry up to which entries do not block
  // (MILP_LP_CLEANUP_PIVOT), no negative limit in the ratio test's first pass (MILP_LP_CLEANUP_RATIO).
  struct CleanupRules {
    long long total = 0;
    double pivot = 0.0;
    bool ratio = false;
  };
  // Tests: other rules for the whole process (no solve may run meanwhile); returns the ones they replace.
  static CleanupRules set_cleanup_rules(const CleanupRules& rules);
  // MILP_LP_PRIMAL2_ROOT (T-1133, off): the clean-up of a solve marked LpOptions::first_root runs primal2_loop from its
  // first pivot, as every clean-up does with MILP_LP_PRIMAL2=1 (check_counts: cleanup_root).
  static bool primal2_root_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_primal2_root(int mode);
  // MILP_LP_PRIMAL2_RESTART (T-1251, on by default): the same for a solve marked LpOptions::restart_root (check_counts:
  // cleanup_restart). Neither switch acts on the other's solves.
  static bool primal2_restart_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_primal2_restart(int mode);
  // MILP_LP_PERT_NNZ_ROOT (T-1140, off): the cost perturbation of a solve marked LpOptions::first_root is weighted by
  // the columns' nonzero counts, with MILP_LP_PERT_NNZ's weights at divisor 1, when its LP is large and has short rows
  // (check_counts: root_pert). The perturbation's boost (boost_perturbation) stays unweighted. Large degenerate root
  // LPs need fewer iterations then (T-1135: first-LP work 0.51 on 10 models). In the default mode, with the barrier
  // beside it and counted from the solve's start, the root LP of five of them ended 25 % earlier on two only
  // (supportcase10, neos-3402454-bohle; T-1140). On other shapes the weights lose (supportcase22, rows of 2280: 2.6
  // to 3.5 times the work).
  struct RootPertRule {
    int mode = -1;  // 0 / 1 override the environment, -1: the environment
    long long min_nnz = 350000;
    Index max_row = 1500;
  };
  static bool root_pert_enabled();
  static bool root_pert_shape(long long nnz, Index longest_row);  // the rule's trigger
  // Tests: another rule for the whole process (no solve may run meanwhile); returns the one it replaces.
  static RootPertRule set_root_pert_rule(const RootPertRule& rule);
  // MILP_FARKAS_TOL_VERIFY (T-0554, off): with MILP_FARKAS_TOL=2, a re-solve whose widened LP ends Infeasible closes
  // the LP only if that LP's ray verifies (farkas_verified on the widened bounds); otherwise the solver is restored and
  // the solve ends NumericalError with an unverified proof (check_counts: farkas_tol_unverified). T-0553: search fuzz
  // conflict 4900005 #8193 and 4900006 #6411, a strong-branching child closed on widened rays that proved nothing.
  static bool farkas_tol_verify_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_farkas_tol_verify(int mode);
  // MILP_FARKAS_TOL_VERIFY_EXACT (T-0575, off; acts only with MILP_FARKAS_TOL_VERIFY): 1, a widened LP's ray that
  // farkas_verified refuses is evaluated error-free on the widened bounds (lagrangian_safe, as ray_margin does), and
  // closes the LP Infeasible where that margin is above 0, as without MILP_FARKAS_TOL_VERIFY (check_counts:
  // farkas_tol_exact). T-0571: in 35 of T-0562's 37 presolve-fuzz answers lost to the switch, and in lift_round
  // #10332, every refused ray proved its widened LP empty exactly; the plain margin was negative only by its rounding.
  // 2: also the search's leaves with every integer fixed whose LP is still unsettled are decided by the LP with rows
  // and continuous bounds relaxed by 1e-6 (the band; Search::unsolved_branch).
  static int farkas_tol_verify_exact_mode();  // 0, 1 or 2 (any other value set but 0 is 1)
  // Tests: 0 / 1 / 2 override the environment for the whole process, -1 returns to it.
  static void set_farkas_tol_verify_exact(int mode);
  // MILP_FARKAS_TOL_MODEL (T-0561; 2 by default since T-0566, 0 turns it off): with MILP_FARKAS_TOL=2, a re-solve whose
  // widened LP still ends Infeasible goes
  // on once more (twice where the first needs it) with the bounds widened by a share of the model's tolerance, ptol on
  // a row in its own units, instead of the solve's (ptol min(1, s_i) / s_i on a row scaled by s_i: on a row scaled up,
  // less). Where the ray's rows are scaled up, only that LP may hold the points within the model's tolerance (T-0560:
  // scaled_sparsify 1430006 #3706's root, rows scaled by 8 and 128). Its optimum is returned as Optimal if every
  // variable is within the model's tolerance of its true bounds (check_counts: farkas_tol_model,
  // farkas_tol_model_optimal).
  // MILP_FARKAS_TOL_MODEL=2 (T-0564; the default since T-0566): 1, and the verdict's test of the ray itself takes the
  // model's tolerance as well: a ray beyond the solve's budget but within the model's (its rows scaled up) is re-solved
  // too, widened by the model's tolerance at once (check_counts: farkas_tol_model_within). T-0563: scaled substitution
  // 5610001 #4735's presolved model, whose LP holding the optimum (rows scaled by 256 to 2048) was closed on a ray that
  // needs 0.6% of the model's budget and 2.5 times the solve's.
  static int farkas_tol_model_mode();       // 0, 1 or 2 (2 when not set; any other value set but 0 is 1)
  static bool farkas_tol_model_enabled();  // farkas_tol_model_mode() != 0
  // Tests: 0 / 1 / 2 override the environment for the whole process, -1 returns to it.
  static void set_farkas_tol_model(int mode);
  // MILP_FARKAS_FREE_TOL (T-0555; on by default since T-0938, 0: off): a Farkas proof keeps the points feasible within
  // the primal tolerance through a column whose side is infinite (a free column), in two places:
  // (1) a ray's (zero-cost) Lagrangian (lagrangian_safe without the costs) calls such a column's reduced cost certain
  //     when it is above its rounding error and 1e-13 of its own terms, without the absolute floor of 1e-13 (a ray
  //     has no scale; the floor is for the LP's own reduced costs), so MILP_FARKAS_STRICT's rule refuses the ray
  //     instead of charging the column for its current value;
  // (2) the implied side a row gives a column (row_side, and build_prop's sides under MILP_LP_IMPLIED_PROP) is taken
  //     from the row's side widened by the row's primal tolerance (the last solve's LpOptions::tol.primal_feas times
  //     the logical's factor), not the exact side: a tolerance on a row whose entry in the column is tiny lets the
  //     column move by that tolerance over the entry. Every use of the implied side sees it (the safe bound and the
  //     Farkas check alike, move_range, the clean-ups).
  // A ray whose verdict the switch's rules may have changed (they acted on it, and it is refused, or MILP_FARKAS_TOL
  // finds it within the primal tolerance) is evaluated again by the old rules and counted where those prove it
  // (check_counts: free_tol_rays, refused; free_tol_within, beyond the tolerance's budget by the old rules; the
  // solves with either, free_tol_solves, and of those the ones that ended Infeasible all the same,
  // free_tol_closed). #5626's ray is of the second kind. Off: bit for bit as before. T-0553: search fuzz conflict
  // 4900006 #5626, def 35006645.53 y2 - 1.2423e-6 f = 86.19 and kn0 17 y0 + 2 y1 + 17 y2 - 5.547e-18 f <= 19, f free; the
  // optimum misses kn0 by 3.85e-10 at f = -6.938e7. Root strong branching's up child of y0 was closed on a ray of
  // margin 2.462e-6 that left out r_f = -3.549e-14 (error bound 3e-29, under the floor) or, with the implied range,
  // took f at the implied side -7605 (scaled) that kn0's exact side gives, while its tolerance lets f move by 1.8e8.
  // T-0694 (M6): five tiny LPs with a feasible point are answered INFEASIBLE by rule (1)'s floor; with the switch they
  // end NumericalError (tests/cli/test_regressions.py, test_farkas_free_tol_tiny_lps). The default only beside
  // MILP_LP_COL_SCALE=2 (T-0771): with the integer columns unscaled, where an unbounded one has tiny entries, a refused
  // root ray leaves a tree whose LPs cannot pivot on it either, and of 1018 such models (T-0764) 33 lose a right
  // UNBOUNDED, one of them to a wrong OPTIMAL (#2524; T-0701).
  // T-0849: MILP_LP_DUAL_FLOOR_REL has no part in a ray (the costs' Lagrangian only), so with it and the LP switches
  // beside it a node LP that holds the optimum could still be closed by rule (1)'s floor: x3 = 2^-44 x0 through a chain
  // of rows, x0 without an upper bound, 4.1e13 in the node and 5.3e13 at the optimum; r_x0 = -2^-44 (error 4e-29) was
  // charged at the 4.1e13. Four such MIPs, OPTIMAL -17 for -19 and the like, are right or NUMERIC with this switch
  // (tests/cli/test_regressions.py, test_farkas_free_tol_chains).
  static bool farkas_free_tol_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_farkas_free_tol(int mode);
  // MILP_FARKAS_INF_FLOOR (T-0894, off): a ray's (zero-cost) Lagrangian (lagrangian_safe without the costs) calls a
  // column's r_j certain when |r_j| is above its own rounding bound (ej: the error bound of the computed A^T y for the
  // stored y), whatever the noise floor 1e-13 (1 + sum |a y|) + 10 ek says; on an infinite side a certain sign makes the
  // ray prove nothing, so MILP_FARKAS_STRICT's rule refuses it instead of charging the column at max(1, |x|, |l|, |u|).
  // A ray has no scale for the floor to stand for: a ray over two near-copy equations leaves a residue as large as the
  // floor that is not rounding (check_counts: inf_floor_certain, the columns the rule alone calls certain; it acts in
  // every evaluation of a ray: farkas_verified, the charged proof, farkas_recheck, the exact margin, farkas_bound).
  // T-0880: adversary copyb 8510011 without presolve, #1924 (r = +1.9995e-13 exact on X2 in [0, inf), floor 3e-13,
  // margin 1.89e-7) and #8388 (r = +5.28e-11 on [0, inf), floor 5.3e-11, margin 2e-5), feasible LPs answered INFEASIBLE.
  static bool farkas_inf_floor_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_farkas_inf_floor(int mode);
  // The last solve returned Infeasible on such a ray (MILP_FARKAS_TOL set; with 2, after its re-solve failed).
  bool farkas_within_tol() const { return farkas_tol_within_; }
  // A MIP's integer columns (one entry per structural column; shorter or empty: none). MILP_FARKAS_TOL holds their
  // bounds exactly: they count in neither a ray's budget nor the re-solve's widening. A widened integer column
  // stands up to 0.9e-6 off its integral bound, and a large cost turns that into objective: residue tight_row
  // 1077001 #4354, a fixed binary 2.4e-7 below 0 (a row coefficient of 28427, a cost of 3.4e8) in a RENS sub-MIP's
  // leaf LP and in the postsolve repair, a point 80 better than the optimum, accepted within the tolerance since its
  // rounded integers have no repair. Set on the search's LPs (the root LP and its copies, solve_fixed_ints), the
  // postsolve repair and the duals' LP.
  void set_integer_columns(const std::vector<char>& is_int) { int_cols_ = is_int; }
  // Statistics only: the search closed a node as infeasible on such a verdict (CheckCounts::farkas_tol_nodes),
  // or a strong-branching child (farkas_tol_children).
  static void count_farkas_tol_node();
  static void count_farkas_tol_child();
  // Unbounded is only returned with a primal ray that passes a check on the true problem (unbounded_verified):
  // from a fresh factorization and fresh values, the basis is primal feasible and the entering column's
  // direction d (structurals and logicals, scaled rows) satisfies [A I] d = 0 up to 1e-9 relative, moves no
  // variable towards a finite bound by more than 1e-9 of its largest entry, and has c^T d below minus the dual
  // tolerance. The entries up to that 1e-9 that move towards a finite bound count as zero (and are zero in the
  // ray) only if none of them moves a row by more than 1e-9 of the row's terms sum_j |a_ij d_j| plus 1e-9 of the
  // largest row's, and c^T d stays below the tolerance without them (T-0147: y0's entry 2.7e-10 x 2e9 was a
  // whole row; MILP_UNB_RAY_OLD=1, the old rule, counts them as zero by size). A primal loop's Unbounded that
  // fails is not returned: the solve goes on from the fresh values as after any unfinished primal loop (when
  // held entries refused it, the next ratio test of the same entering variable takes them as blockers); the
  // third failure in a solve returns NumericalError ("unverified unbounded ray"). MILP_UNBOUNDED_CHECK=0: not
  // verified.
  static bool unbounded_check_enabled();
  // MILP_LP_OPEN_RAY (T-0588, on by default since T-0599; 0: off): an Optimal verdict (after range_repair) is
  // tested for an improving ray along an open column (open_ray_check). A candidate is a nonbasic structural q whose improving direction has no finite
  // bound and whose reduced cost, on the column scaled by the power of two sigma that brings its largest entry into
  // [1, 2), is beyond the dual tolerance (sigma |d_q| > dual_feas dftol_q): the pricing reads the unscaled |d_q|,
  // which a column of tiny entries keeps within the tolerance (T-0585: scaled_random 5680001 #3723, entries 0.0049,
  // d_q = 8.5e-8 on an unbounded LP). At most kOpenRayCands candidates per solve, by sigma |d_q|; no candidate, no
  // work. Each is solved with the current factor (no refactorization, no change to the solver's state) and accepted
  // only on an error-free proof (open_ray_proven); then the solve returns Unbounded with the ray in primal_ray().
  static bool open_ray_enabled();
  // =2 (T-0844, the default since T-0879; 1: the columns only): where no column's ray is proven, the rows too
  // (open_row_check): a nonbasic logical q whose improving direction has no finite bound and whose reduced cost, on the
  // basis direction of q scaled by the power of two sigma
  // that brings its largest structural entry into [1, 2), is beyond the dual tolerance. The pricing reads |d_q| per unit
  // of the row, which is small where a whole unit of the row takes only a small step of the columns (T-0841: steps of
  // 0.0075 and less, gains of 6e-7 to 5e-6 per unit of the largest column, answered Optimal on unbounded LPs). That
  // entry is known only after an ftran, but the row itself bounds it from below: a row with
  // 2 |d_q| S <= dual_feas dftol_q cannot pass, S the sum of its entries on basic structurals that may move the way that
  // moves the row (no bound there). Of the rows left, the kOpenRowFtrans with the largest bound are measured, one ftran
  // each, and the best kOpenRayCands that pass are tested as a column is, by the same error-free proof. No row left: no
  // work is counted and the solve is the one at =1 (check_counts().open_row_solves).
  static int open_ray_mode();
  // Tests: 0 / 1 / 2 override the environment for the whole process, -1 returns to it.
  static void set_open_ray(int mode);
  // Statistics only: the search found a node LP below the root Unbounded by the check, by a column's ray or by a row's
  // (CheckCounts::open_ray_nodes, open_row_nodes).
  static void count_open_ray_node(bool row);
  // The last solve returned Unbounded by open_ray_check; by the basis direction of a row's logical.
  bool open_ray_hit() const { return open_ray_hit_; }
  bool open_row_hit() const { return open_ray_hit_ && ray_sigma_ > 0.0; }
  // MILP_LP_RAY_CONE (T-0795; lp/recession.hpp): whether the basis direction of a row's logical (it moves by dir, every
  // other nonbasic variable stays, the row's own sides do not count) is a ray of this LP that improves the given costs,
  // by MILP_LP_RAY_VERIFY's two proofs (open_ray_proven, ray_refined). True: primal_ray has it. After a solve; the LP and
  // its basis are left as they are.
  bool row_ray_proven(Index row, double dir, const std::vector<double>& cost, const LpOptions& opt);
  // MILP_LP_RAY_VERIFY (T-0681; on since T-0736, 0: off): no solve returns Unbounded without a ray checked on the model's data. The
  // check is no exact proof in one place: ray_refined counts a sum of at most 1e-22 of a row's terms (kRayZero) as zero.
  // A blocker smaller than that beside its row's terms is not seen (a chain of products with factors of 2^37 and above,
  // without presolve: bounded, and answered Unbounded with the switch off and on); MILP_LP_RAY_ZERO sees it.
  // unbounded_verified drops a direction's small entries by their size on the scaled rows, and the ftran those up to
  // 1e-14: y - M x <= 0, y + M x <= M with M = 2^48 is scaled by 1 / M, y's column (2^-48, 2^-48) comes back empty and
  // its ray "nothing holds y" passed (since v0.6.1). With the switch every Unbounded claim (unbounded_verified's, also
  // one it gave up on as "unverified unbounded ray", open_ray_check's, and an unchecked one with
  // MILP_UNBOUNDED_CHECK=0) is judged again (ray_confirmed): the point is feasible, the entering column is solved
  // scaled to size 1, and the direction is proven by error-free sums against every column bound, every finite row side
  // and the objective (open_ray_proven, the signs being those of the unscaled rows: the scales are powers of two; or
  // ray_refined, where an equation's sum over a rounded ray cannot be exactly 0). Where the claimed direction is not
  // proven, the claim still holds if some single column is a ray (ray_single_column). A claim that is not confirmed proves
  // nothing: the row scaling is taken off until the next load() (unscale_rows; the dual tolerances stay as strict as the
  // scaled rows had them) and the LP is solved once more within what is left of the solve's limits; a second claim that is
  // not confirmed ends NumericalError ("unverified unbounded ray"). Where columns are scaled too (MILP_LP_COL_SCALE), the
  // scales of both are off until the next solve() only.
  static bool ray_verify_enabled();
  // Tests: 0 / 1 override the environment for the whole process, -1 returns to it.
  static void set_ray_verify(int mode);
  // MILP_LP_RAY_ZERO (T-0851, off; 1: on): what ray_refined takes for a zero (at most kRayZero of the terms) and what
  // moves towards a finite bound or side is measured against the error that the refined direction can have there. A
  // blocker of 1e-27 of its row's terms then stops the ray: the claim is refused, and ends as any refused claim does.
  static bool ray_zero_enabled();
  // Tests: as set_ray_verify.
  static void set_ray_zero(int mode);
  // MILP_LP_COL_SCALE (T-0696; 2 by default since T-0771, 0: off): a column whose entries are tiny in every row is
  // scaled too, not the rows only. The row scaling leaves such a column as small as it is beside its rows' other entries,
  // and absolute floors then take it for zero: the ftran's 1e-14, the ratio tests' 1e-9, the LU's pivot of 1e-11 (T-0694:
  // 15 of 55 wrong answers of tiny LPs with a wide range). With the switch the first solve() after load() looks at each
  // column (1: the continuous ones only, one of set_integer_columns keeps scale 1): where every entry is below
  // kColTiny times the largest one of its row, x_j = s_j x'_j with the power of two s_j > 1 that brings the column's
  // largest row-scaled entry to about 1. Inside the solver the column is x'_j: entries and cost times s_j, bounds over
  // s_j, all exact; c^T x, the rows' activities and the duals are the same numbers. Everything that the class gives out
  // or takes is in the model's units. The primal tolerance on x'_j is the model's (1 / s_j of it), the dual one holds for
  // the scaled reduced cost d_j s_j: 1 / s_j of it on the model's, the stricter of the two as for the rows
  // (dual_tol_factor). Rows that come and go may change the choice: the next solve() makes it again, as a fresh load() of
  // the same LP would, and moves only the columns whose scale differs (T-0790; until then a column tiny in every row only
  // after a change, empty at load() or ordinary in a row since removed, was not looked at, and was lost). Rows without a
  // tiny entry do not change it. An LP without a tiny column is solved bit for bit as without the switch.
  // A refused ray (MILP_LP_RAY_VERIFY) takes these scales off with the rows' for the rest of its solve(): the caller reads
  // that solve's answer from the unscaled LP. The next solve() puts all back (rescale_rows, T-0790). Left off until load(),
  // as the rows' are where no column is scaled, the column was lost again: an unbounded LP ended Optimal at -44.53.
  //
  // 2 (T-0766): integer columns by the same rule. The LP knows no lattice: the search branches, rounds and tests
  // integrality on the model's x_j, which the accessors give. An integer column of 2^-47 beside ordinary ones was lost
  // like a continuous one, and a feasible MIP ended INFEASIBLE (T-0764: 53 of 1018 small models wrong). Meant to go with
  // MILP_CUT_FRAC_SAFE=1 (cut_frac.hpp; the default too): the cuts see the model's coefficients, and lose such a column's
  // without it. Not covered, at 1 or 2: a column alone in a row is no smaller than that row's largest entry, and keeps
  // scale 1.
  static int col_scale_mode();  // 0, 1 or 2
  static bool col_scale_enabled() { return col_scale_mode() != 0; }
  // Tests: 0 / 1 / 2 override the environment for the whole process, -1 returns to it.
  static void set_col_scale(int mode);
  // The model's x_j over the solver's: s_j of a scaled column, else 1.
  double col_scale(Index j) const { return cscale_.empty() ? 1.0 : cscale_[j]; }
  static constexpr double kColTiny = 0x1p-20;
  // The row scaling is off since a refused ray: until load(), or, where it took column scales off too, the next solve().
  bool rows_unscaled() const { return unscaled_; }
  // After a solve that returned Unbounded with the check on: the checked direction over the structurals (the
  // entering variable's entry is +-1; +-sigma for open_ray_check's). False if the last solve did not end with such a ray.
  bool primal_ray(std::vector<double>& d) const;
  // Tests only: the next k primal ratio tests of an entering variable without a finite range report that no
  // row blocks (a wrong Unbounded, as from a bad factorization). 0 (the default): off.
  void set_test_unbounded(int k) { test_unbounded_ = k; }
  int test_unbounded_left() const { return test_unbounded_; }
  // Process-wide counts: rays checked, failed (NumericalError) and passed after the retry; solves that went on
  // because only the unscaled dual feasibility test (kUnscaledDual) found dual infeasibilities, and their
  // iterations from that point on (what the scaled test would have saved).
  struct CheckCounts {
    long long farkas_checked = 0, farkas_failed = 0, farkas_retried_ok = 0;
    // MILP_FARKAS_RETRY_CAP: retries of a ray that was not charged stopped at the cap (ended unverified).
    long long farkas_retry_capped = 0;
    // MILP_FARKAS_RETRY_CAP: solves failed at the cap of run()'s primal loop after dual phase 1.
    long long dinf_primal_capped = 0;
    // MILP_FARKAS_TOL: Infeasible verdicts examined, those whose ray proves nothing within the primal tolerance,
    // and the search's nodes and strong-branching children closed on such a verdict; with 2 the re-solves, those
    // returned as Optimal, and their pivots.
    long long farkas_tol_checked = 0, farkas_tol_within = 0, farkas_tol_nodes = 0, farkas_tol_children = 0;
    long long farkas_tol_resolves = 0, farkas_tol_optimal = 0, farkas_tol_iterations = 0;
    // MILP_FARKAS_TOL_VERIFY: the re-solves that ended Infeasible on a ray that does not verify (NumericalError).
    long long farkas_tol_unverified = 0;
    // MILP_FARKAS_TOL_VERIFY_EXACT: the re-solves closed Infeasible on a ray that verifies only error-free (above 0).
    long long farkas_tol_exact = 0;
    // MILP_FARKAS_TOL_MODEL: the re-solves that went on widened by the model's tolerance, and those that became Optimal
    // (the LPs the switch keeps open).
    long long farkas_tol_model = 0, farkas_tol_model_optimal = 0;
    // MILP_FARKAS_TOL_MODEL=2: the verdicts within the model's tolerance and not within the solve's (in farkas_tol_within).
    long long farkas_tol_model_within = 0;
    // MILP_FARKAS_FREE_TOL: rays refused by its rules that the old rules prove (farkas_verified, farkas_recheck),
    // rays its rules put within MILP_FARKAS_TOL's budget (or the model's, MILP_FARKAS_TOL_MODEL=2) that the old rules
    // prove beyond it, the solves with either, and of those the ones that ended Infeasible all the same.
    long long free_tol_rays = 0, free_tol_within = 0, free_tol_solves = 0, free_tol_closed = 0;
    // MILP_FARKAS_FREE_TOL (T-0592, T-0701): every use of its rules, not the rays' alone. free_tol_sides: the spans of an
    // LP (from one solve() to the next, its safe bounds and range queries included) in which an implied side widened by
    // the rows' tolerance was taken; free_tol_certain: a ray's columns that only the rule without the absolute floor
    // calls certain. Both 0: the solve took the path it takes with the switch at 0.
    long long free_tol_sides = 0, free_tol_certain = 0;
    // MILP_FARKAS_INF_FLOOR (T-0894): a ray's columns certain by their rounding bound alone (the noise floor said not;
    // an evaluation's count, not a verdict's). 0: the solve took the path it takes with the switch at 0.
    long long inf_floor_certain = 0;
    long long unbounded_checked = 0, unbounded_failed = 0;  // primal rays checked, rejected (unbounded_verified)
    // Of the rejected: those with entries counted as zero that hold a row (T-0147), and the pivots on such entries.
    long long unbounded_held = 0, unbounded_held_pivots = 0;
    // MILP_LP_OPEN_RAY (T-0588): Optimal verdicts with at least one candidate, the candidates, those tested (at most
    // kOpenRayCands per solve), the rays accepted (the solves turned Unbounded), of those the ones accepted after a
    // margin round, the candidates refused; the search's node LPs below the root turned Unbounded.
    long long open_ray_solves = 0, open_ray_candidates = 0, open_ray_tested = 0, open_ray_accepted = 0,
              open_ray_margin = 0, open_ray_refused = 0, open_ray_nodes = 0;
    // MILP_LP_OPEN_RAY=2 (T-0844, the default since T-0879; 0 at =0 and =1): Optimal verdicts with a row that the
    // bound S leaves, those rows, the ones measured (an ftran each; at most kOpenRowFtrans per solve), the ones tested
    // (kOpenRayCands), then as open_ray_*.
    // _scanned: nonzeros read for S over all LPs (not in the work where no row is left); _work: the work counted for it.
    long long open_row_solves = 0, open_row_rows = 0, open_row_ftrans = 0, open_row_tested = 0, open_row_accepted = 0,
              open_row_margin = 0, open_row_refused = 0, open_row_nodes = 0, open_row_scanned = 0, open_row_work = 0;
    // MILP_LP_RAY_VERIFY (T-0681): claims judged = proven (open_ray_proven) + refined (ray_refined) + held by another,
    // single column (_column, ray_single_column) + refused; of the refused those whose point was not feasible (_point);
    // refused = solved again unscaled (_retries) + given up (_final: the second refusal, or no row scale to take off).
    // How the retries ended: Optimal, Infeasible, Unbounded with a confirmed ray, NumericalError; the rest at a limit.
    long long ray_verify_claims = 0, ray_verify_proven = 0, ray_verify_refined = 0, ray_verify_column = 0,
              ray_verify_refused = 0, ray_verify_point = 0, ray_verify_retries = 0, ray_verify_optimal = 0, ray_verify_infeasible = 0,
              ray_verify_unbounded = 0, ray_verify_numeric = 0, ray_verify_final = 0;
    // MILP_LP_RAY_ZERO (T-0851; 0 without it): entries of refined rays that were tested, those that are no zero (each
    // refuses its ray), and those beyond the tests of a proof, taken for zero as without the switch.
    long long ray_zero_tested = 0, ray_zero_refused = 0, ray_zero_untested = 0;
    // MILP_LP_COL_SCALE (T-0696; 0 without it): LPs (loads) with a column scaled, the columns scaled in them (an LP whose
    // scales add_rows or a refused ray took off counts again when they are back), and the solves of such LPs and their
    // copies. _int_cols: the integer ones among the columns (MILP_LP_COL_SCALE=2, T-0766). _off: the refused rays that
    // took the scales off; _back: the solves that began by putting them back; _again: the solves that made the choice again
    // (after such a ray or a change of rows), _moved: of these the ones that changed a scale in force (T-0790).
    long long col_scale_lps = 0, col_scale_cols = 0, col_scale_int_cols = 0, col_scale_solves = 0;
    long long col_scale_off = 0, col_scale_back = 0, col_scale_again = 0, col_scale_moved = 0;
    long long unscaled_solves = 0, unscaled_iterations = 0;
    long long cleanups = 0, cleanup_iterations = 0, cleanup_run20 = 0, cleanup_run50 = 0, cleanup_run200 = 0, cleanup_handed = 0;
    // All clean-ups (primal_loop or primal2_loop) and their pivots, those that began with at least
    // MILP_UNPERTURB_MIN dual infeasibilities and their pivots, those that reached their cap; returns to the dual
    // simplex after the perturbation's removal (MILP_UNPERTURB_DUAL), the dual iterations of the rounds that
    // followed them, and the returns declined (the flips would have left too many rows primal infeasible).
    long long cleanup_all = 0, cleanup_all_iterations = 0, cleanup_big = 0, cleanup_big_iterations = 0, cleanup_capped = 0;
    long long unpert_returns = 0, unpert_iterations = 0, unpert_declined = 0;
    // The clean-ups that MILP_LP_PRIMAL2_ROOT gave to primal2_loop, and their pivots (counted in cleanup_all too).
    long long cleanup_root = 0, cleanup_root_iterations = 0;
    long long cleanup_restart = 0, cleanup_restart_iterations = 0;  // the same of MILP_LP_PRIMAL2_RESTART
    long long restart_roots = 0;  // solves marked LpOptions::restart_root, whatever the switch
    long long root_pert = 0;  // solves whose perturbation MILP_LP_PERT_NNZ_ROOT weighted
    // All LPs of the process: solves, those that began without a factorization, refactorizations, row edits.
    long long solves = 0, cold_solves = 0, refactors = 0, row_adds = 0, row_removes = 0;
    // Recomputations of all steepest-edge weights (one solve per row, after a basis was set) and their time.
    long long weight_calls = 0, weight_ns = 0, weight_given = 0;
    // MILP_LU_BORDER: rows added to a kept factorization (bordered), additions that fell back to a
    // refactorization; rows removed from a kept factorization, removals that fell back; refactorizations of
    // a factor with such edits (whatever the reason), and those of them before any column replacement.
    long long border_rows = 0, border_fallbacks = 0, reduce_rows = 0, reduce_fallbacks = 0;
    long long edited_refactors = 0, edited_refactors_unupdated = 0;
    // Weights of single basic logicals computed at a solve's start (one solve each: rows added, rows not covered
    // by the weights given with a basis).
    long long row_weight_solves = 0;
    // Objective cutoff tests of the dual phase 2: solves stopped at the cutoff and their iterations, Lagrangian
    // bounds computed by the test and those at or below the cutoff (no stop).
    long long cutoff_stops = 0, cutoff_stop_iterations = 0, cutoff_bounds = 0, cutoff_bounds_failed = 0;
    // Their time (ns, T-0261): all Lagrangian bounds of the test, those at or below the cutoff; the Farkas proofs'
    // verification and the solves again after a refactorization (verify_infeasible); the re-solves within
    // tolerance (MILP_FARKAS_TOL=2), and of that their copy and restore of the solver.
    long long cutoff_bound_ns = 0, cutoff_failed_ns = 0, farkas_ns = 0, farkas_retry_ns = 0;
    long long farkas_tol_ns = 0, farkas_tol_copy_ns = 0;
    // MILP_LP_RANGE_REPAIR: optimal solves checked against their safe bound (range_gain past the cheap test),
    // those above it (repair started), those repaired, and the pivots of all repairs; unverified infeasibility
    // proofs re-solved, those that ended Optimal, their pivots.
    long long range_checked = 0, range_fired = 0, range_repaired = 0, range_iterations = 0;
    long long proof_resolves = 0, proof_optimal = 0, proof_iterations = 0;
    // MILP_LP_RANGE_REPAIR=2 only (T-0142): optimal solves above their safe bound given up before the copy (no
    // variable to enter at the clean-up's pricing), solves not attempted again (optimal ones and proofs: the
    // state of an attempt rejected before), and the attempts rejected after the copy (optimal, proofs).
    long long range_gaveup = 0, range_repeats = 0, proof_repeats = 0, range_rejected = 0, proof_rejected = 0;
    // MILP_LP_IMPLIED_RANGE: Lagrangians (lagrangian_safe calls) with a term taken at an implied bound, such terms;
    // the clean-up's pivots on an entry below the ratio test's floor that an implied bound let block (after an
    // Unbounded verdict in optimal repairs; =2 also implied_block_ in proof repairs).
    long long implied_bounds = 0, implied_terms = 0, implied_pivots = 0;
    // MILP_LP_LOGICAL_RANGE: Lagrangians (lagrangian_safe calls) with a row term taken at an implied side, such terms.
    long long logical_bounds = 0, logical_terms = 0;
    // MILP_LP_RATIO_RANGE: checks (an optimal solve's, a repair's end) with at least one such column, the columns
    // skipped (a row proves the step too short), the columns measured (one ftran each), the checks that stopped at a
    // cap; the range repairs fired only by the measured steps, and those of them accepted. At =2 (the default since
    // T-0586) each of these counts the logicals with the structurals (a check with only logicals among its
    // candidates, a logical skipped or measured, a repair fired by steps that include a logical's); ratio_logical_*
    // below gives the logicals' share.
    long long ratio_solves = 0, ratio_skipped = 0, ratio_cols = 0, ratio_capped = 0, ratio_fired = 0,
              ratio_repaired = 0;
    // MILP_LP_RATIO_RANGE (T-0503): the optimal repairs' clean-up rounds after a measure on their own optimal basis.
    long long ratio_rounds = 0;
    // MILP_LP_RATIO_RANGE=2 (T-0568, the default since T-0586; never counted at 0 and 1): checks with at least one
    // logical among their candidates, those logicals, the ones a row proved short (no ftran), the ones measured (one
    // ftran each) and those of them with a step (a basic variable blocks); the optimal range repairs (past the copy)
    // during which a logical had a step, those of them accepted, and the range repairs fired only by the logicals'
    // steps; safe_objective calls that gave an LP as below its objective only by the logicals' steps.
    long long ratio_logical_checks = 0, ratio_logical_cands = 0, ratio_logical_skipped = 0, ratio_logical_cols = 0,
              ratio_logical_steps = 0, ratio_logical_repairs = 0, ratio_logical_repaired = 0, ratio_logical_fired = 0,
              ratio_logical_below = 0;
    // MILP_REPAIR_TINY_BLOCK: the clean-up's pivots on an entry at or below the floor that the rule let block, the
    // optimal repairs with at least one such pivot, and those of them accepted.
    long long tiny_blocks = 0, tiny_repairs = 0, tiny_repaired = 0;
    // MILP_RANGE_REPAIR_STOP (T-1200): the factorizations after such a pivot that found the basis singular (counted
    // without the switch too), the clean-ups it ended at kTinySingular of them, the factorizations with an index of a
    // long kernel row, those charged what they did (kFactorOver), and that work above the usual.
    long long tiny_singular = 0, tiny_ended = 0, row_index_refactors = 0, row_index_charged = 0, row_index_extra = 0;
    // MILP_LP_DUAL_FLOOR_REL (never counted without it): measures of a basis's noise (two btrans and two passes over
    // the rows each); the columns that entered in a repair's clean-up and that only the new floor prices, those that only
    // it lets into the ratio steps' measure, and those that only it charges in a safe bound; the repairs, and the further
    // rounds of a clean-up, that only the new floor started, the repairs of them accepted, and the ones not tried, or
    // tried with the old floors, because their excess was rejected before.
    long long floor_measures = 0, floor_cols = 0, floor_steps = 0, floor_charges = 0, floor_repairs = 0,
              floor_repaired = 0, floor_skipped = 0;
    // MILP_LP_RATIO_DEGEN (never counted without it): columns given the nominal step; the range repairs that only such
    // steps started, those of them accepted, and their pivots; the repairs, nominal steps or not, that ended at a basis
    // with an open column that nothing blocks: refused, and accepted as a proven ray.
    long long degen_cols = 0, degen_fired = 0, degen_repaired = 0, degen_iterations = 0, degen_refused = 0, degen_rays = 0;
    // MILP_LP_STEP_FTRAN_SCALE (never counted without it): columns measured a second time, scaled; of those the ones
    // with a step only so (nothing blocked the column as it is), and the ones whose step got another length.
    long long step_cols = 0, step_found = 0, step_changed = 0;
    // MILP_DEBUG_LP_LAZY (never counted without it): the dual loops' ratio tests, the pivot row's entries over the
    // nonbasic columns and the candidates among them, which is the divisions of the ordinary test's first pass; the tests
    // and candidates in the LPs that pass the size rule. With MILP_LP_LAZY_HARRIS: the tests that could put divisions off
    // and their candidates (one look at the exponents each), the divisions put off; the tests of those whose first group
    // flipped, the records read again for it and the divisions made then. First divisions with the switch:
    // lazy_cands - lazy_put_off + lazy_settled.
    long long lazy_tests = 0, lazy_row = 0, lazy_cands = 0, lazy_sized = 0, lazy_sized_cands = 0;
    long long lazy_used = 0, lazy_used_cands = 0, lazy_put_off = 0, lazy_flips = 0, lazy_tail = 0, lazy_settled = 0;
    pivotmask::Counts mask;  // MILP_DEBUG_LP_PIVOT_MASK (never counted without it)
    // MILP_LP_REFUSED_BOUND (never counted without it): optimal solves without a bound, their repair refused, and (=2)
    // with no repair refused; the safe bounds asked of them; =3: the solves with a column that only the refined duals show.
    long long open_refused = 0, open_unrepaired = 0, open_bounds = 0, open_unseen = 0;
    // MILP_LP_IMPLIED_PROP: bound propagations run (one per state of the bounds and rows that needed one), their
    // rounds, and the finite bounds they gave where no single row bounds the column (implied_side's calls).
    long long prop_builds = 0, prop_rounds = 0, prop_bounds = 0;
    // MILP_LP_DUALS_BY_ROW=2 (never counted below it): reduced costs recomputed over the rows, and over the columns.
    long long duals_by_row = 0, duals_by_col = 0;
    // MILP_SAFE_HIDDEN: range repairs that fired only by the hidden charges (optimal solves), safe_objective calls
    // that gave an LP as below its objective for them.
    long long hidden_fired = 0, hidden_below = 0;
    // MILP_SAFE_OBJINT: range repairs that fired only by the closing margin's tolerance (optimal solves), and
    // safe_objective calls that gave an LP as below its objective only by it; of those, the ones whose excess is
    // within the bound on the Lagrangian's rounding errors.
    long long objint_fired = 0, objint_below = 0, objint_round = 0;
    // MILP_SAFE_CONTOBJ: the same three for a continuous objective's margin; tight: closing_tol's calls where that
    // margin was narrower than the old trust (0: nothing is solved otherwise than without the switch); coarse: optimal
    // repairs whose clean-up, priced by the margin, ended Unbounded and that were tried again priced by the old trust
    // (T-0896), coarse_ok: those whose second try passed the margin's test; ray: repairs fired only by the margin that
    // were not made because MILP_LP_OPEN_RAY proved a ray at the basis they would have started from (T-0896).
    long long contobj_fired = 0, contobj_below = 0, contobj_round = 0, contobj_tight = 0;
    long long contobj_coarse = 0, contobj_coarse_ok = 0, contobj_ray = 0;
    // MILP_SAFE_OFFSET_TOL: safe_objective calls where the constant cancels part of the objective, those evaluated
    // error-free, and of these the ones that gave an LP as below its objective that 1e-6 |c^T x| would have trusted.
    long long offset_tests = 0, offset_exact = 0, offset_below = 0;
    // MILP_LP_LAGR_RANGE: the cutoff Lagrangians' terms taken at an implied bound, and those Lagrangians made -inf
    // because a column needed one and its rows imply none.
    long long lagr_terms = 0, lagr_none = 0;
    // MILP_LP_LAGR_RANGE=2: of those terms, the ones at a bound propagated with the objective row (cut_side); the
    // propagations run (build_cut_prop) and their rounds.
    long long lagr_cut_terms = 0, lagr_cut_builds = 0, lagr_cut_rounds = 0;
    // MILP_LP_CYCLE_EXIT: dual loops stopped because they came back to a state they had been in (cycle_exit_enabled).
    long long cycle_exits = 0;
    // MILP_PRIMAL_CYCLE_EXIT: primal loops stopped for the same reason (primal_cycle_exit_enabled).
    long long primal_cycle_exits = 0;
    // MILP_LP_REFINE: optimal verdicts whose basic values were checked, those refined, and of those the ones whose
    // refined values left a bound (the dual simplex went on from them).
    long long refine_checked = 0, refine_applied = 0, refine_infeasible = 0;
    // MILP_LP_REFINE_SKIP (never counted without it): of the verdicts checked those whose step the bound ruled out.
    long long refine_small = 0;
    // MILP_LP_REFINE_STEPS (never counted without it): of the refined verdicts those that took a second step, those that
    // took a third, the steps after the first in all, and the verdicts given up as not settled; and the verdicts whose
    // first step would raise the objective by more than kRefineTol (not taken, with or without the switch).
    long long refine_again = 0, refine_third = 0, refine_steps = 0, refine_open = 0, refine_other = 0;
    // MILP_CUT_ROWTOL=128 (the lazy form): cutoff stops that held only without the carry and rays that proved the
    // LP infeasible only without it (both: the carried rows widened and the dual simplex went on), the rows widened
    // by them and by the callers (widen_carried_rows), and the iterations after those widenings in solve().
    long long carry_stops = 0, carry_rays = 0, carry_rows = 0, carry_iterations = 0;
    // MILP_CARRY_WAIVE (0 without it): safe_objective calls and cutoff Lagrangians whose D was waived, those of both
    // whose D was larger and charged; the largest D waived (since the process started).
    long long waive_bounds = 0, waive_lagr = 0, waive_charged = 0;
    double waive_max = 0.0;
    // MILP_FARKAS_STRICT: rays refused that are proofs with their charges, so that the switch refused them (a ray
    // that fails with its charges too is refused without it): at the first check, at the retry, and where the dual
    // loop tries a column under the ratio test's floor (tiny_entry; again when the fresh factorization gives the same
    // ray); the pivots on such columns; the solves with a ray refused or such a try, and of those the ones that ended
    // infeasible on another ray (proofs), optimal or at the cutoff (points), unproven (NumericalError), the rest at a
    // limit; the nodes branched on without their LP for it, roots among them.
    long long strict_rays = 0, strict_pivots = 0, strict_solves = 0, strict_proofs = 0, strict_points = 0;
    long long strict_unproven = 0, strict_nodes = 0, strict_roots = 0;
    // MILP_FARKAS_RECHECK: refused rays evaluated once more error-free, those that are proofs beyond the primal
    // tolerance (accepted), those that are proofs only within it (refused); LPs closed on an accepted one that the
    // search learned no conflict from (T-0495).
    long long recheck_rays = 0, recheck_proofs = 0, recheck_within = 0, recheck_unlearned = 0;
    // MILP_LP_SAFE_EXACT: safe_objective's bounds evaluated once more error-free, those that confirmed the LP so (not
    // below); nodes closed at the cutoff that no conflict was learned from and LPs without reduced-cost fixing, as
    // plain arithmetic does not confirm them (safe_plain); refused rays evaluated once more.
    long long exact_bounds = 0, exact_confirmed = 0, exact_unlearned = 0, exact_unfixed = 0, exact_rays = 0;
    // MILP_RAY_INT_TOL (T-0524; 0 without it): rays whose error-free margin is above ray_tolerance without the
    // integer columns' share and not above it with that share, so refused for it (ray_margin, farkas_recheck).
    long long ray_int_refused = 0;
    // row_duals calls that found no factor of the LP's basis and gave zeros (T-0640).
    long long stale_duals = 0;
  };
  // Statistics only: the search learned no conflict as the ray was ray_rechecked().
  static void count_recheck_unlearned();
  // Statistics only: no conflict learned, no reduced-cost fixing for safe_plain() alone.
  static void count_exact_unlearned();
  static void count_exact_unfixed();
  // Statistics only: the search branches on a node (the root) without its LP, ray_charged().
  static void count_strict_node(bool root);
  // MILP_LP_CYCLE_EXIT (1, the default since T-0191; =0 restores the loop as before). A dual loop that comes back,
  // bit for bit, to the state it had after an earlier refactorization of its own (the basis, the statuses, the primal and dual
  // values, the working costs and bounds, the ratio test's directions, the density estimates that choose the
  // solves' paths, the cutoff test's state and the iteration count modulo its period), and does so again at the
  // same period kCycleConfirm times in a row, returns NumericalError ("dual simplex cycles"), which every caller
  // already handles (the search's recovery ladder, then branching without the LP), instead of running until a
  // limit stops it or for ever. T-0191: scaled fuzz near_parallel 1410003 #10186, a node LP that alternated two
  // pivots for two hours without an iteration limit (q3 at its branched bound 2^22 leaves 1.1e-4 above it, the
  // logical of a cut row with coefficients of 754356 enters on a pivot flagged unstable; the refactorization's
  // values put that logical 0.19 below its bound, it leaves, q3 enters, and so on). The steepest-edge weights are
  // not in the state: they drift by rounding along such a cycle (2e-8 relative per million pivots there) and choose
  // between the rows infeasible at a pricing, so a drift could in principle end a cycle after very many turns
  // (with them in the state no cycle is ever found); hence off at first, and on by default only after the 240 set
  // (deterministic, off against on) changed no pair through an exit (swath3's pair also differs between repeat
  // runs without it) and the fuzz no case. The test runs only where no
  // limit of the solve ends such a loop deterministically (no iteration or work limit: those end it as before),
  // and not while a larger perturbation is pending (the cold or stalled solve's boost changes the costs once); it
  // starts after kCycleWatchFrom iterations of the loop and compares at most one saved state per sample (Brent's
  // cycle finding over the samples).
  static bool cycle_exit_enabled();
  // Tests: 1 / 0 override the environment for the whole process, -1 returns to it.
  static void set_cycle_exit(int mode);
  // MILP_PRIMAL_CYCLE_EXIT (T-0666; 1, the default since T-0672; =0 restores the solver as before): the same test in
  // primal_loop, where no iteration limit ends the call. The loop takes pivots down to 1e-9, so it can reach a basis
  // that the LU factorization finds singular. The refactorization then throws the entered column out, a logical takes
  // its place, and the loop is back at the basis it came from. With zero steps in between the same pivots follow for ever, and Bland's rule does not help: the
  // factorization undoes the basis, not a pivot. With the switch the loop samples its state after each refactorization
  // once Bland's rule is on (5000 + 5 (n + m) pivots into the call; the rule is then the same at every pivot) and
  // returns NumericalError ("primal simplex cycles") where the dual loop would. A work limit does not turn it off: the
  // stop depends on the state alone, so it is deterministic too.
  // T-0666: scaled near_parallel 6650001 #6939 (6 rows, 11 columns), the first LP of the root cut loop. After two
  // clean-ups at their cap, run()'s last primal loop let b0 in for r0's logical (pivot 1.9e-7) and s3 for b0 (1.3e-5),
  // and the factorization threw s3 out again: 8.6 million zero steps in 5 s, and no end but the time limit.
  // MILP_LP_CYCLE_EXIT watches the dual loop only, MILP_FARKAS_RETRY_CAP the loop after dual phase 1 and
  // MILP_NODE_LP_CAP the tree's LPs. A solve whose check_counts().primal_cycle_exits stays 0 is the one without the
  // switch.
  static bool primal_cycle_exit_enabled();
  // MILP_LP_REFINE (T-0206; 1, the default since T-0214; =0 restores the solver as before): at the final optimality
  // verdict of a solve, after the existing residual test (primal_residuals_small, relative to each row's terms), one
  // step of iterative
  // refinement of the basic values: the residual of [A I] x = 0 per row computed exactly (fma products, error-free
  // sums), dx_B = B^-1 r on the current factorization, and x_B += dx_B when that lowers the objective by more than
  // kRefineTol relative (c_B^T dx_B = -y^T r: the objective error the values carry). A refined point that leaves a
  // bound goes back to the dual simplex like any primal infeasible verdict. T-0206: lp1937 (scaled_tight_row 1430001
  // #1937's LP), basic values from the loop's updates put aj2 at 4.47e-6 instead of 0 (a residual of 4.3e-7 in a
  // row whose terms are 4.8e9: within the test), which through r0 took 3.2e-3 from av2 (cost -5093), and the LP
  // returned -65.75 over its optimum -82.14 (a dual-feasible basis, exact optimum); the safe bound's rounding
  // allowance there is 569, so it cannot see it. The search closed the root above the MIP optimum.
  static bool refine_enabled();
  // Tests: 1 / 0 override the environment for the whole process, -1 returns to it.
  static void set_refine(int mode);
  // MILP_LP_REFINE_STEPS=<n> (T-0846; 4, the default since T-0938; 0: off): where MILP_LP_REFINE took its step, up to n
  // more of either sign, each with the residual of the values before it, until one is small: its objective move within
  // kRefineTol relative, or within the rounding of the basic values' own objective terms. A verdict whose steps are not
  // small after n more, or stop halving, is NumericalError (the search solves the LP again), not Optimal. 4 is plenty:
  // each step keeps the factorization's relative error of the one before. A solve whose check_counts().refine_steps and
  // refine_open stay 0 is the one without the switch.
  // T-0845: the adversary's copy 4 #1099 (two rows 5e-13 apart in the optimal basis): the step of 4.46e7 left 1377 of
  // itself, and the LP was OPTIMAL -125784786.1 for -125786163.52; the second step gives that optimum.
  static int refine_steps();
  // Tests: n >= 0 overrides the environment for the whole process, -1 returns to it.
  static void set_refine_steps(int steps);
  // MILP_LP_REFINE_SKIP (T-1392; 0, off by default; 1: on): MILP_LP_REFINE's first step (its double-double residual and its
  // FTRAN) is computed only where a bound on its objective move, from the residuals that primal_residuals_small has formed
  // and from the reduced costs, lets it act (refine_cannot_act). The same pivots, values and Work: the step it leaves out
  // would not have been taken. The bound has a safety factor of 10 against the factorization's rounding, no proof: 2
  // computes every step all the same and aborts where one that the bound ruled out would be taken or counted. Nothing
  // with MILP_LP_REFINE=0. Two arrays of a double per row in every LP object and its copies: off for that (T-1422:
  // snp-02-004-104 with 4 threads holds about 20 MB more, and ends at its memory limit for it).
  static int refine_skip();
  // Tests: 0 to 2 override the environment for the whole process, -1 returns to it.
  static void set_refine_skip(int mode);
  // MILP_LP_DUALCOUNT_BLOCK (T-1392; 1, on by default since T-1422; 0: off): the dual infeasibilities at the end of a solve
  // are looked for in blocks of 128 variables, in vector code, and counted one by one only in a block that holds one. The
  // same count, flips and Work.
  static bool dualcount_block();
  // Tests: 1 / 0 override the environment for the whole process, -1 returns to it.
  static void set_dualcount_block(int mode);
  // Tests only: count_dual_infeasibilities on the solver's basis with the statuses and values of the nonbasic variables, the
  // reduced costs, bounds and tolerance factors given (n + m each; a basic variable keeps its status and value).
  struct DualCountState {
    std::vector<VarStatus> status;
    std::vector<double> x, d, lb, ub, dftol;
    long long unscaled_from = -1;
  };
  Index test_dual_count(DualCountState& s, bool flip_boxed, bool unscaled);  // s: also the state after it
  static constexpr double kRefineTol = 1e-9;
  static constexpr long long kCycleWatchFrom = 1000;  // iterations of a dual loop before its first sample
  static constexpr long long kCycleConfirm = 100;     // matches at one period before the loop stops
  // Tests only: dual_loop's cycle test (cycle_sample, one watch) over `samples` samples of the solver's current
  // state, with the loop's flags at sample k (from 0) given by flags(k), the only part that changes between them.
  // Returns the sample at which the cycle is confirmed (the loop would stop there), or -1.
  template <class F>
  long long test_cycle_samples(long long samples, F flags) {
    CycleWatch w;
    for (long long k = 0; k < samples; ++k)
      if (cycle_sample(w, flags(k))) return k;
    return -1;
  }
  // MILP_LU_BORDER=1: add_rows / remove_rows keep the factorization (LuFactor::add_rows / remove_rows; rows
  // added are bordered on at the next use of the factor) instead of dropping it.
  static bool lu_border();
  // Tests: 1 / 0 override the environment for the whole process, -1 returns to it.
  static void set_lu_border(int mode);
  static CheckCounts check_counts();
  // The Work of the factorization that lu has just made: `usual`, an estimate from the entries of the basis and the
  // factor, or what it did where that is known (LuFactor::row_index_work: only with MILP_RANGE_REPAIR_STOP) and more
  // than kFactorOver times as much. dano3_5's 2271 factorizations with an index did 0.8 to 2.3 times the estimate, and
  // charging them would only move where its LPs' limits fall; neos-5018451-chiese's did 22 times it in the median and
  // up to 106 (T-1200). Counts it (CheckCounts::row_index_*): once each.
  static constexpr long long kFactorOver = 4;
  static long long factor_charge(long long usual, const LuFactor& lu);
  // Threads for the recomputation of all steepest-edge weights on large bases (at least 20000 rows), used
  // when LpOptions::weight_threads asks for fewer. The result does not depend on the thread count. Copies
  // keep the setting.
  void set_weight_threads(int t) { weight_threads_ = t; }
  // Steepest-edge weights of the basic variables with index < nvars, in ascending variable order (single
  // precision). False if the weights at hand are not those of the current basis (kept exact from a basis
  // whose weights were exact).
  bool basic_weights(Index nvars, std::vector<float>& out) const;
  // Right after set_basis with the basis basic_weights() was read for: installs these weights in place of
  // the recomputation for all rows; rows whose basic variable is >= nvars (basic logicals of rows added
  // since) are computed at the next solve. False (nothing changed) if the count does not fit.
  bool set_basic_weights(Index nvars, const float* w, Index count);
  // Steepest-edge weights of the basic logicals of rows first.. (out[i - first]; 0 where the logical is nonbasic or
  // its weight is not known yet: rows added since the last solve). False (out empty) if the weights at hand are not
  // those of the current basis.
  bool row_weights(Index first, std::vector<float>& out) const;
  // Basic logicals of rows i >= first whose weight would be computed at the next solve (added rows, rows that
  // set_basic_weights did not cover) take w[i - first] instead where it is > 0 (at least 1, the weight of a basic
  // logical). MILP_POOLROW_W: a pool row's weight stored with a node's basis (exact: a weight of a basic logical
  // depends only on the rows with nonbasic logicals and the basic structurals) or kept from the LP before (that of
  // a nearby basis). Returns how many were installed.
  Index set_row_weights(Index first, const float* w, Index count);
  // Basic logicals whose weight is computed at the next solve.
  Index pending_row_weights() const { return static_cast<Index>(dse_new_.size()); }
  // Values of all n + m variables (structurals first, logicals unscaled).
  const double* x() const;
  long long iterations() const { return total_iterations_; }
  // Deterministic work count of all solves so far: elementary operations estimated from the sizes each
  // iteration touches (rows, pivot row and column nonzeros, the factor's nonzeros reached by the three
  // solves) and each refactorization. About 1 ns per unit; unlike iterations x (rows + columns) it follows
  // the cost of dense cut rows and of hypersparse solves. A counter only: nothing in the solver's path
  // depends on it.
  long long work() const { return work_; }
  // iterations() and work() go on from here: an LP that takes over from another one (MILP_SUM_COLS, SumRoot). Nothing
  // goes on the thread's count.
  void set_counts(long long iterations, long long work) {
    total_iterations_ = iterations;
    work_ = work;
  }
  // Solves return TimeLimit once work() has reached this (-1: no limit): the deterministic stand-in for a
  // time limit (a sub-MIP's budget, SearchOptions::work_limit). Copies of the LP keep the count and the limit.
  void set_work_limit(long long limit) { work_limit_ = limit; }
  long long work_limit() const { return work_limit_; }
  // MILP_NODE_LP_CAP (T-0513, on by default since T-0591): the search's cap on one tree node's LP. Solves return
  // TimeLimit once work() has reached `at` (-1: none) and capped() is then true. Unlike set_work_limit it leaves the
  // dual loop's cycle watch on, so a solve that ends below the cap takes the path it takes without one. With `poll`,
  // the loops also read the clock at the first iteration after each refactorization (otherwise every 16th iteration
  // only: a loop that refactors at every pivot ran 16 refactorizations between readings). Copies of the LP keep both.
  void set_node_cap(long long at, bool poll) {
    cap_at_ = at;
    cap_poll_ = poll;
  }
  // What this LP holds does not depend on how the helper threads of its solves were scheduled (its results never do):
  // the factor's bound forests, which count the solves of one thread, start again after solves shared with others.
  // A race by Work sets it (lp/work_race.hpp); copies of the LP keep it.
  void set_schedule_free() { schedule_free_ = true; }
  void forget_reach_forests() { lu_.forget_reach_forests(); }
  // The last solve stopped at set_node_cap's count (its status is TimeLimit).
  bool capped() const { return capped_; }
  // Why the last solve returned NumericalError ("" otherwise).
  const char* fail_reason() const { return fail_reason_; }
  // ... because the Unbounded claim it ended with has no ray that holds on the model's data (MILP_LP_RAY_VERIFY, or
  // unbounded_verified's last refusal).
  bool ray_refused() const;

 private:
  LpStatus run(const LpOptions& opt);
  LpStatus dual_loop(const LpOptions& opt, bool phase1);
  LpStatus primal_loop(const LpOptions& opt, const CleanupRules* rules = nullptr);  // rules: the clean-up only
  // MILP_LP_PRIMAL2: devex pricing, degenerate vertices by a virtual problem. mode 0: the clean-up; 1 and 2:
  // the two phases of primal_cold (no dual steepest-edge weights kept; 1: p2_p1_ marks the infeasible basics).
  LpStatus primal2_loop(const LpOptions& opt, int mode = 0);
  LpStatus primal_cold(const LpOptions& opt);  // MILP_LP_PRIMAL_COLD: the primal simplex from the slack basis
  // Records the Farkas proof: rho_ with the leaving variable below its lower bound (sign 1) or above its upper
  // bound (-1).
  LpStatus infeasible(bool phase1, double sign);
  LpStatus verify_infeasible(const LpOptions& opt);  // farkas_bound check of an Infeasible result, one retry
  // ptol: the solve's primal tolerance (ray_tolerance, for the rays evaluated error-free).
  bool farkas_verified(double ptol) const;  // sets farkas_margin_, farkas_tau_, ray_rechecked_ (and farkas_unc_)
  bool farkas_recheck(double ptol) const;  // MILP_FARKAS_RECHECK: the ray farkas_verified refused, error-free
  // MILP_FARKAS_FREE_TOL (statistics only): the margin of the ray sb_y_ by the old rules (free_old_), as the last
  // evaluation of it computed it (free_recheck_: farkas_recheck's, error-free; else farkas_verified's, ray_margin),
  // which is then repeated by the new rules, so that every member is as it left it (both quiet: no counter moves).
  double free_old_margin(double ptol) const;
  // farkas_verified / farkas_recheck refused the ray: counted (free_tol_rays, free_refused_) where the switch's rules
  // acted on it and the old rules prove it (farkas_recheck's: beyond ray_tolerance).
  void free_tol_refused(double ptol) const;
  // MILP_FARKAS_FREE_TOL: its rules apply (the switch, outside free_old_margin's evaluation by the old rules).
  bool free_rules() const { return !free_old_ && farkas_free_tol_enabled(); }
  // The primal tolerance by which row_side and build_prop widen the rows' sides (times the logicals' ftol_): the last
  // solve's under free_rules(), else 0.
  double side_widen() const { return free_rules() ? free_ptol_ : 0.0; }
  double free_ptol_ = Tolerances{}.primal_feas;  // solve() sets it (LpOptions::tol.primal_feas)
  mutable bool free_old_ = false;    // free_old_margin: the evaluation by the old rules
  mutable bool free_quiet_ = false;  // free_old_margin: no counter moves (lagrangian_safe, ray_margin, implied_side)
  mutable bool free_acted_ = false;  // a ray evaluation since the last reset took a column by the switch's rules
  mutable bool free_recheck_ = false;  // the last reset was farkas_recheck's (else farkas_verified's)
  mutable bool free_refused_ = false;  // this solve refused a ray that the old rules prove (or within the budget)
  mutable bool free_side_taken_ = false;  // free_tol_sides counted this span (since the last solve() began)
  void count_free_side() const;  // implied_side gave a finite side: free_tol_sides, once a span, if it was widened
  // MILP_FARKAS_STRICT: the ray farkas_verified just refused (sb_y_, farkas_tau_) is a proof with its charges.
  bool charged_proof(double ptol) const;
  double ray_margin(bool strict, double ptol, double* unc, bool* exact) const;
  // *ints (if given): the integer columns' share of the result (MILP_RAY_INT_TOL; 0 without it).
  double ray_tolerance(double ptol, bool rounding, double* ints = nullptr) const;
  // MILP_FARKAS_STRICT: the column to enter where the dual ratio test of the pivot row (arow_, sign s) found none: of
  // those it left out under its floor, at or above kTinyFloor, whose bound the way they would move is infinite (and
  // no implied one, MILP_LP_IMPLIED_RANGE), the largest entry within the Harris bound of their ratios; -1 if none.
  Index tiny_entry(double s, double dtol) const;
  void count_strict(LpStatus st);  // MILP_FARKAS_STRICT: how a solve with a ray refused ended (CheckCounts::strict_*)
  // MILP_CUT_ROWTOL=128: the last ray checked proves the LP infeasible at the carried rows' tight sides but not at
  // b + d_c: the rows are widened and the dual simplex goes on (then verify_infeasible again on a new ray).
  bool carry_ray_widens() const { return carry_lazy_ && farkas_unc_ > 0.0 && !(farkas_margin_ > 0.0); }
  LpStatus carry_widen_ray(const LpOptions& opt);
  // A verified ray (MILP_FARKAS_TOL set): counts it, and those within the tolerance (farkas_tol_mode); with 2
  // re-solves those (MILP_FARKAS_TOL_MODEL=2: also those within the model's tolerance only, model_only).
  LpStatus farkas_tol_verdict(const LpOptions& opt);
  LpStatus farkas_tol_resolve(const LpOptions& opt, double need, bool model_only = false);
  // A primal loop's Unbounded (entering variable unb_q_, direction unb_dir_): refactorizes (if updated),
  // recomputes the values and the column, and checks the ray (unbounded_check_enabled). True: ray_ holds it.
  bool unbounded_verified(const LpOptions& opt);
  bool test_unbounded() { return test_unbounded_ > 0 && test_unbounded_-- > 0; }
  // MILP_UNB_RAY_OLD=1: the ray check's old rule (entries up to tau towards a finite bound count as zero whatever
  // they move in the rows; T-0147).
  static bool unb_ray_old();
  Index unb_q_ = -1;
  double unb_dir_ = 0.0;
  // A ray refused because entries it counted as zero hold a row (unbounded_verified): those basic variables, the
  // entering variable and direction, and total_iterations_ then. The next primal ratio test of that variable in
  // that direction from that basis counts their entries as blocking whatever their size.
  std::vector<Index> unb_drop_;      // positions of the entries counted as zero (unbounded_verified)
  std::vector<Index> unb_held_;      // the held basic variables
  std::vector<Index> unb_held_pos_;  // their positions now (unb_held_now)
  Index unb_held_q_ = -1;
  double unb_held_dir_ = 0.0;
  long long unb_held_it_ = -1;
  // True if the held entries apply to entering variable q in direction dir now, their positions in unb_held_pos_;
  // false (and unb_held_ cleared) if there are none or they are stale.
  bool unb_held_now(Index q, double dir);
  int test_unbounded_ = 0;
  std::vector<double> ray_;  // primal_ray()
  bool has_ray_ = false;
  // MILP_LP_OPEN_RAY (T-0588): see open_ray_enabled. open_ray_check returns st unless a candidate's ray is proven.
  static constexpr int kOpenRayCands = 3;
  static constexpr int kOpenRowFtrans = 8;
  LpStatus open_ray_check(const LpOptions& opt, LpStatus st);
  LpStatus open_column_check(const LpOptions& opt, LpStatus st);
  LpStatus open_row_check(const LpOptions& opt, LpStatus st);  // MILP_LP_OPEN_RAY=2 (T-0844)
  // MILP_LP_OPEN_LIST: the nonbasic variables (structurals, then logicals) with a bound that is not finite, ascending.
  // It holds while basis, statuses and bounds stand: dropped where a solve or a repair's clean-up starts, and a copy of the
  // LP starts without one. A move takes the buffer: race_by_work frees the loser's arrays so, whose sizes depend on where
  // it stopped, and the counted heap (core/heap_count.hpp) must not see that.
  struct OpenList {
    std::vector<Index> vars;  // the first `size`; as long as the LP has variables, and one
    Index size = 0;
    bool ok = false;
    OpenList() = default;
    OpenList(const OpenList&) noexcept {}
    OpenList& operator=(const OpenList&) noexcept {
      ok = false;
      return *this;
    }
    OpenList(OpenList&& o) noexcept : vars(std::move(o.vars)) { o.ok = false; }
    OpenList& operator=(OpenList&& o) noexcept {
      vars = std::move(o.vars);
      ok = o.ok = false;
      return *this;
    }
  } open_list_;
  void list_open();
  // What a loop over the variables [first, last) visits: all of them, or the listed ones among them.
  struct Visit {
    const Index* list;  // nullptr: all
    Index first, count;
    Index operator[](Index k) const { return list != nullptr ? list[k] : first + k; }
    Index place(Index j) const {  // of a visited variable: operator[] of it is j
      return list != nullptr ? static_cast<Index>(std::lower_bound(list, list + count, j) - list) : j - first;
    }
  };
  // By the switch (the list is made if there is none; =2: a held one is compared with a new one).
  Visit visit_open(Index first, Index last);
  bool open_ray_point(const LpOptions& opt);  // the verdict's point: every basic variable within the primal tolerance
  // Candidate q in direction dir (+-1), its column scaled by sigma (a power of two): true if the ray is proven
  // (ray_ holds it); *margin: proven after a round with margins on the tight rows.
  bool open_ray_proven(const LpOptions& opt, Index q, double dir, double sigma, bool* margin);
  bool open_ray_hit_ = false;
  HVector ory_col_;                                    // the candidate's column, then B^-1 of it
  std::vector<double> ory_d_;                          // the ray over the structurals (n_)
  std::vector<Index> ory_dnz_;                         // its nonzero positions
  std::vector<double> ory_hi_, ory_lo_, ory_abs_;      // per row: Dot2 of (A d)_i (exact_dot.hpp)
  std::vector<double> ory_t_;                          // per row: the margin's direction of the row's logical
  std::vector<int> ory_cnt_;                           // per row: the products
  std::vector<char> ory_inexact_;                      // per row: a product or an addition was rounded
  std::vector<Index> ory_rows_, ory_trows_;            // the rows touched; the rows with a margin
  void ory_resize();
  // MILP_LP_RAY_VERIFY (T-0681): see ray_verify_enabled. run_checked: run and the checks of its verdict.
  LpStatus run_checked(const LpOptions& opt);
  bool unbounded_claim(LpStatus st) const;  // Unbounded, or NumericalError after refused rays
  LpStatus ray_verify(const LpOptions& opt, LpStatus st);
  bool ray_confirmed(const LpOptions& opt);  // the claim of ray_q_ in direction ray_dir_; true: ray_ holds its ray
  bool ray_point_feasible(const LpOptions& opt);
  bool ray_refined(const LpOptions& opt, Index q, double dir, double sigma);
  // T-0736, after both proofs failed: a structural column that improves the objective, scaled to size 1, by more than the
  // dual tolerance and that neither its bound nor any row's side stops, whatever its length: signs only, no solve. The
  // claim of a direction that a tiny entry does stop is then still the LP's verdict. True: ray_ holds the column.
  bool ray_single_column(const LpOptions& opt);
  // The LP on the model's own rows and columns (every rscale_ 1, no cscale_) from the same basis, the factor and the
  // weights dropped. False: nothing is scaled, or a scaled number has lost bits (below the normal range); then nothing
  // changed.
  bool unscale_rows();
  // MILP_LP_COL_SCALE: the way back, at the first solve() where a choice of the columns' scales is due (cscale_due_): the
  // rows get their scales of load() and add_rows again, which the choice is made by.
  void rescale_rows();
  Index ray_q_ = -1;  // the last claim's entering variable and direction
  double ray_dir_ = 0.0;
  // The scale open_row_check proved the claim with (ray_confirmed takes the same); 0: any other claim (every other place
  // that sets ray_q_ sets it to 0).
  double ray_sigma_ = 0.0;
  bool unscaled_ = false;  // unscale_rows since load(), and no rescale_rows since
  // MILP_LP_COL_SCALE (T-0696): see col_scale_enabled.
  // A solve() with cscale_due_ set: chooses the scales by the model's columns and carries the LP over to them from those
  // in force (none after load(); after a change of rows there may be some). True: not the first choice since load(), and it
  // changed a scale.
  bool scale_columns();
  void unscale_columns();  // every column's scale off (the rows stay scaled), from the same basis
  void move_columns(const std::vector<double>& f);  // column j times f_j (its cost too, its bounds over f_j)
  void make_col_views();   // at_view_, a_view_ from At_, A_
  // True if val[0..len), a row, holds a nonzero below kColTiny times its largest entry; that goes to *row_max.
  static bool tiny_entry(const double* val, Index len, double* row_max);
  int cscale_mode_ = 0;  // load(): col_scale_mode
  // Set by load(), by unscale_rows when it takes the scales off, by add_rows when a new row holds a tiny entry or a scaled
  // column that is not tiny in it, and by remove_rows while some row holds a tiny entry; the next solve() takes it. Also by
  // add_cols, by remove_cols as by remove_rows, and by set_costs where a cost is too large for its column's scale.
  bool cscale_due_ = false;
  bool cscale_chosen_ = false;  // a choice was made since load()
  bool cscale_tiny_ = false;    // some row held a tiny entry at the last choice, or a row added since
  std::vector<double> cscale_;     // per structural: s_j; empty: no column is scaled
  SparseMatrix at_view_, a_view_;  // At_, A_ with the columns' scales taken off (only where cscale_ is not empty)
  std::vector<double> ory_dl_;   // ray_refined: the low parts of ory_d_
  std::vector<char> ory_in_;     // ray_refined: in ory_dnz_
  std::vector<char> ory_held_;   // ray_refined, MILP_LP_RAY_ZERO: columns, then rows, not 0 when the rows were first tight
  // safe_bound / farkas_bound: the Lagrangian with the LP's costs or with zero costs; strict: safe_strict_'s
  // tests (safe_excess measures without them).
  // MILP_CUT_ROWTOL=128: bound - D rounded down, D (*d_up) bounding from above the exact sum of terms products
  // |y| d_c whose rounded sum is sum.
  static double carried_down(double bound, double sum, long long terms, double* d_up);
  static double down_by(double a, double d);  // at or below a - d
  // MILP_SAFE_OFFSET_TOL: the largest double at or below a - c (-inf if that is not finite).
  static double minus_down(double a, double c);
  bool carry_waived(double d, double bound) const;  // MILP_CARRY_WAIVE: the bound's D = d is not charged (counts it)
  // carry (MILP_CUT_ROWTOL=128): each tight carried row's side at b + d_c; sb_unc_ gets the bound without that.
  // drop (MILP_FARKAS_STRICT): y_i on an infinite side of its row within tau counts as 0, as one beyond tau does
  // (unless MILP_LP_LOGICAL_RANGE takes the side its activity implies).
  // exact: evaluated error-free (MILP_LP_SAFE_EXACT, T-0212; MILP_FARKAS_RECHECK). With drop the charges on a column's
  // infinite side stay those of plain arithmetic.
  double lagrangian_safe(const std::vector<double>& y, double tau, bool with_cost, bool strict,
                         bool carry = false, bool drop = false, bool exact = false) const;
  // MILP_LP_RANGE_REPAIR (range_repair_enabled): solve()'s repair of an Optimal result above its safe bound
  // or of an unverified infeasibility proof; returns the solve's status (st if not repaired, state restored; Unbounded
  // only with a ray proven by open_ray_check, MILP_LP_RATIO_DEGEN).
  // degen: the level of MILP_LP_RATIO_DEGEN it runs at. A rejected repair at 2 calls it once more at 1, with `repaired`
  // (no one else passes it), which is set if that one is accepted.
  LpStatus range_repair(const LpOptions& opt, LpStatus st, int degen, bool* repaired = nullptr);
  // What safe_objective makes of the Lagrangian just evaluated (sb its bound, the parts lagrangian_safe left; exact:
  // it was evaluated error-free).
  SafeVerdict safe_verdict(double sb, bool exact) const;
  // MILP_SAFE_OFFSET_TOL is on, and the constant cancels part of the LP objective obj.
  bool offset_cancels(double obj) const;
  // MILP_LP_REFINE (refine_enabled): one refinement step of the basic values, with MILP_LP_REFINE_STEPS more. No: they
  // are as they were; Yes: changed; Open: changed, and the last step was not small (refine_steps).
  enum class Refined { No, Yes, Open };
  Refined refine_primal();
  // One step: dx_B into ref_s_ and its objective move into dz (false: no residual, nothing to add); refine_take adds it.
  bool refine_step(double& dz);
  void refine_take(double dz);
  std::vector<double> ref_s_, ref_c_;  // refine_step's row sums and their error terms (then r and dx_B)
  // MILP_LP_RANGE_REPAIR=2: whether the clean-up's first pricing pass (primal_loop's, with the thresholds
  // range_repair sets: reduced cost times range above g) finds a variable to enter.
  bool range_candidate(double dtol, double g, bool rel) const;
  // The reduced cost from which the repair prices j: g over its range, not below the noise floor (a millionth of the
  // dual tolerance; with rel dual_floor's).
  double range_price(Index j, double g, double dtol, bool rel) const;
  // MILP_LP_DUAL_FLOOR_REL: the noise of the reduced costs at the current basis and factor, in noise_ (per variable, the
  // logicals' scaled as d_), with the error-free reduced costs in noise_d_. False where it cannot be had (no factor, or
  // dy does not bring the residual down). Kept for the same basis and duals (noise_basic_, noise_y_).
  bool measure_noise() const;
  // The floor of j's reduced cost dj: the smaller of old_floor and its noise. Only after measure_noise() gave true.
  double dual_floor(Index j, double dj, double old_floor) const {
    return std::min(old_floor, noise_[j] + std::abs(dj - noise_d_[j]));
  }
  // MILP_LP_REFUSED_BOUND=3: the reduced costs at the duals y + dy, and the size above which their sign is certain. Only after
  // measure_noise() gave true.
  mutable std::vector<double> noise_r_, noise_e_;
  mutable std::vector<double> noise_, noise_d_, noise_y_;
  mutable std::vector<Index> noise_basic_;
  mutable bool noise_ok_ = false;
  mutable double sb_floor_ = 0.0;  // lagrangian_safe: the part of sb_hidden_ that only the new floor calls certain
  std::vector<double> floor_rejected_;  // the excesses of the last rejected repairs that the new floor had a part in
  // During a repair's clean-up with the new floor: per variable that it prices lower, dftol_ as the old floor sets it
  // (else 0; empty: none), and the columns that entered only for that.
  std::vector<double> floor_old_;
  long long floor_entered_ = 0;
  // MILP_LP_RANGE_REPAIR=2: a hash of what decides a repair's outcome (sizes, objective, statuses, bounds and
  // costs); range_reject_sig_ holds the one of the last attempt rejected (0: none). A collision only skips a
  // repair (the solve then reports its safe bound, as after a rejection).
  uint64_t range_signature(bool proof) const;
  // The distance a nonbasic variable can move for the repair's pricing: u - l if boxed, else as the safe
  // bound's charge, max(1, |x|, |l|, |u|) over the finite ones. MILP_LP_IMPLIED_RANGE: a nonbasic structural whose
  // side it would move to (by its status, a free one by the sign of d_j) is infinite: the distance from x_j to the
  // implied bound there (implied_side), where one is finite. MILP_LP_LOGICAL_RANGE: the same for a nonbasic logical,
  // up to its row's implied side (logical_side). MILP_LP_RATIO_RANGE: at least a structural's measured ratio step
  // (=2: a logical's too).
  double move_range(Index j) const;
  // MILP_LP_RATIO_RANGE: the columns measured at the current optimal basis, ascending, and their ratio steps (> 0:
  // up, < 0: down). Empty when off, and from the next solve, change of basis, bounds or rows on. =2: logicals
  // (j >= n_) too, so they come last (rr_logicals).
  std::vector<Index> rr_col_;
  std::vector<double> rr_step_;
  bool rr_logicals() const { return !rr_col_.empty() && rr_col_.back() >= n_; }
  // MILP_LP_RATIO_RANGE=2: the logicals' steps found by this object's measures, ever (range_repair's count).
  long long rr_logical_steps_ = 0;
  // MILP_LP_RATIO_DEGEN: the columns of the last measure that stand at their nominal step, and per entry of rr_col_ the
  // length of the step measured there (0: none, or a row proved it short; empty: no nominal step, rr_step_ has it).
  Index rr_nominal_ = 0;
  // MILP_LP_RATIO_DEGEN: the columns of the last measure that nothing blocked (no step).
  Index rr_unblocked_ = 0;
  // MILP_LP_REFUSED_BOUND: the columns of the last measure whose steps say nothing: at the nominal one, a step of 0 (or
  // too short by a row), or nothing blocks.
  Index rr_open_ = 0;
  Index rr_unseen_ = 0;  // =3: those of rr_open_ that only the duals y + dy show
  std::vector<double> rr_real_;
  double measured_step(Index j) const;
  // MILP_LP_RATIO_DEGEN=2, during a repair that began with a nominal step: range_price prices an open column at its
  // noise floor.
  bool degen_fine_ = false;
  // MILP_SAFE_CONTOBJ (T-0896), during range_repair's second try: the clean-up prices by the old trust, not by the
  // margin (closing_tol), which still tests its result.
  bool rr_coarse_ = false;
  // The side that j moves to by its reduced cost (a basic one: either side) is infinite, and no row bounds it there.
  bool open_side(Index j) const;
  void measure_ratio_ranges(const LpOptions& opt, int degen);  // degen: the level of MILP_LP_RATIO_DEGEN
  double ratio_step(Index j, bool up) const;  // 0 if not measured, or in the other direction
  // A row proves that x_j's ratio step is at most `need`; *scanned: the row entries read, added. A logical (j >= n_):
  // its own row, of entry 1.
  bool ratio_step_below(Index j, bool up, double need, double ptol, long long* scanned) const;
  // MILP_LP_IMPLIED_RANGE: the bound on structural j's upper (up) or lower side that one of its rows implies from the
  // other columns' true bounds and the row's sides (a x_j <= side - the others' least activity, or >= side - their
  // largest), the tightest over its rows, widened outward by a bound on the rounding errors of the sums, the
  // subtraction and the division: valid for every point of the LP's feasible set. +-inf if no row bounds it (every
  // row has an infinite side or another column unbounded on the side needed). Costs the lengths of j's rows.
  // MILP_LP_IMPLIED_PROP: where no row does, prop_side's bound (+-inf if that too is infinite).
  double implied_side(Index j, bool up) const;
  // The one-row bound alone (implied_side without MILP_LP_IMPLIED_PROP).
  double row_side(Index j, bool up) const;
  // MILP_LP_LOGICAL_RANGE: the bound on row i's logical s_i = -(row i's activity) (scaled, as lb_[n_ + i]) on its
  // upper (up: -(the least activity)) or lower side (-(the largest)) over the columns' true bounds, widened outward by
  // a bound on the rounding errors of the sum (as lagr_side's for a logical, computed here without its cache). +-inf
  // if a column of the row is unbounded on the side needed. Costs the row's length.
  double logical_side(Index i, bool up) const;
  // MILP_LP_IMPLIED_PROP: the bound on structural j's upper (up) or lower side that bound propagation over all rows
  // implies (build_prop), +-inf if none. The propagation runs at the first call after the bounds or the rows changed
  // (prop_ok_ false: load, set_col_bounds, set_row_bounds, add_rows, remove_rows, farkas_tol_resolve), and costs
  // up to kPropRounds passes over the matrix; the calls after it read its result.
  double prop_side(Index j, bool up) const;
  // Rounds of bound propagation over all rows (Gauss-Seidel, in row order) from the true bounds, at most kPropRounds,
  // until a round gives no column a first finite bound nor tightens one by more than kPropGain of its magnitude
  // (smaller tightenings are kept). Each bound: as lagr_side's from a row's least or largest activity over the
  // current bounds (the finite terms' sum, or that sum without the column's own term), widened outward by the
  // bound on the rounding errors of the sum, the subtractions and the quotient: a bound valid for every point of the
  // LP's feasible set makes the next one valid too.
  void build_prop() const;
  // build_prop's rounds on the bounds L and U (structurals; entries past n_ are not read): over all rows and then,
  // when on > 0, the row sum_k ov[k] x_{oi[k]} <= ohi, in each round. Returns the number of rounds run.
  // widen (MILP_FARKAS_FREE_TOL, build_prop's only; 0 otherwise): each row's finite sides moved out by widen times
  // its logical's ftol_.
  int prop_rounds(std::vector<double>& L, std::vector<double>& U, const Index* oi, const double* ov, Index on,
                  double ohi, double widen = 0.0) const;
  static constexpr int kPropRounds = 10;
  static constexpr double kPropGain = 1e-3;
  mutable std::vector<double> prop_lb_, prop_ub_;  // build_prop's bounds on the structurals
  mutable bool prop_ok_ = false;
  mutable double prop_widen_ = 0.0;  // the side_widen() build_prop ran with (another rebuilds it)
  // MILP_LP_LAGR_RANGE: implied_side's bound for a structural (the same rows and sides, from the rows' activities
  // that lagrangian_bound builds once per call when a column first needs them, with j's term taken out of the sum;
  // the rounding bound counts j's term too), and for a logical n + i the bound that row i's activity over the
  // column bounds implies (s_i = -activity). +-inf if none.
  double lagr_side(Index j, bool up);
  bool lr_built_ = false;
  std::vector<double> lr_lo_, lr_hi_, lr_alo_, lr_ahi_;
  std::vector<int> lr_nlo_, lr_nhi_, lr_k_;
  // MILP_LP_LAGR_RANGE=2: the bound on column j's (a structural's or a logical's) upper (up) or lower side in
  // build_cut_prop's box for that cutoff, +-inf if none. Valid only for the points with c^T x <= cutoff.
  double cut_side(Index j, bool up, double cutoff);
  // The box that bound propagation over the rows and the objective row sum_j c_j x_j <= cutoff gives (prop_rounds
  // from the true bounds), and each logical's bounds from its row's least and largest activity over it (widened by
  // their rounding errors, as lagr_side's). Every point of the LP's feasible set with c^T x <= cutoff lies in it. It
  // runs at the first call after the bounds or the rows changed (cp_ok_ false where prop_ok_ is) or for another
  // cutoff; the calls after it read its result.
  void build_cut_prop(double cutoff);
  std::vector<double> cp_lb_, cp_ub_;  // n_ + m_
  std::vector<Index> cp_oi_;           // the objective row: the structurals with c_j != 0, and c_j
  std::vector<double> cp_ov_;
  bool cp_ok_ = false;
  double cp_cutoff_ = 0.0;
  // MILP_LP_IMPLIED_RANGE, the range repair's clean-up: its Unbounded along a structural whose implied side in that
  // direction is finite is no ray (an entry below primal_loop's 1e-9 holds the row that implies the bound). Then
  // the next ratio test of that column in that direction (one-shot) lets entries of any size block, and the clean-up
  // goes on. implied_q_ = -1: none. (Optimal repairs only.)
  Index implied_q_ = -1;
  double implied_dir_ = 0.0;
  // MILP_LP_IMPLIED_RANGE=2, set during a proof repair's clean-up (primal_cold) only: an entering variable that
  // implied_entering accepts has entries of any size block in primal2_loop's ratio test (its floor, 1e-9 of the
  // column's largest, does not apply to it). Its step is as long as its implied range, and an entry below the floor
  // moves a row by that step times the entry: past its bound (scaled timewindow 1430001 #1: the proof repair stepped
  // t2 by 1.3e8 past an entry of 1.4e-10, a primal infeasible end). Harris' first pass still keeps an entry whose
  // ratio, with the tolerance, is beyond the step from blocking.
  bool implied_block_ = false;
  // MILP_REPAIR_TINY_BLOCK, set during an optimal range repair's clean-up (primal_loop, with its implied retries)
  // only: primal_loop's ratio test lets an entry at or below its floor block where the step would push its variable
  // past its bound by more than its tolerance (repair_tiny_block_enabled). tiny_blocked_ counts those pivots.
  bool tiny_block_ = false;
  long long tiny_blocked_ = 0;
  // Of a repair's clean-up: a tiny pivot since the last factorization, and the factorizations after one that found the
  // basis singular. MILP_RANGE_REPAIR_STOP ends the clean-up at kTinySingular of them.
  bool tiny_open_ = false;
  int tiny_singular_ = 0;
  // A structural q entering in direction dir (> 0: up) whose side that way is infinite and its implied side
  // (implied_side) finite.
  bool implied_entering(Index q, double dir) const;
  // A long variable: its dual tolerance (dtol, times its factor) times move_range(j) (range) is at least kRangeLong
  // times tol (the objective's tolerance): its absolute tolerance can hide that much objective.
  bool long_range(Index j, double dtol, double tol, double range) const;
  // Sum over the long nonbasic variables of the wrong-signed part of d_j times move_range(j): what the safe
  // bound's Lagrangian loses against the objective by them (the cheap test before safe_excess).
  double range_gain(double dtol, double tol) const;
  double range_gain_over(const Visit& vars, double dtol, double tol) const;
  // Whether a variable with two finite bounds, not fixed, is long.
  bool has_long_box(double dtol, double tol) const;
  LpStatus fail(const char* why);    // NumericalError with fail_reason_ set
  const char* fail_reason_ = "";
  long long dbg_shifts_ = 0, dbg_degen_ = 0, dbg_flips_ = 0;  // verbosity 3 trace
  long long dbg_pzero_ = 0;  // primal pivots with a zero step (MILP_LP_TRACE)
  // MILP_LP_TRACE, primal_loop: leaving variables set onto their bound from outside it (count, largest and total
  // distance), and refactorizations after which the recomputed basic values were further outside their bounds
  // than the updated ones (count, largest infeasibility after one).
  long long dbg_snaps_ = 0, dbg_refac_worse_ = 0;
  double dbg_snap_max_ = 0.0, dbg_snap_sum_ = 0.0, dbg_refac_max_ = 0.0;
  // Basic variables outside their true bounds by more than the primal tolerance: count, largest and total
  // distance (scaled terms).
  void primal_infeasibility(double ptol, Index& count, double& worst, double& sum) const;
  // primal2_loop (sized at its first call): devex weights and reference framework of all variables; the
  // virtual problem of a degenerate vertex (displacements and their bounds); the variables whose working
  // bounds were moved onto their values.
  std::vector<double> p2_w_, p2_y_, p2_ylo_, p2_yhi_;
  std::vector<char> p2_ref_, p2_is_moved_;
  std::vector<char> p2_p1_;  // primal phase 1: 1 a basic variable below its lower bound, 2 above its upper bound
  std::vector<Index> p2_moved_;
  bool limits_hit(const LpOptions& opt, LpStatus* st) const;
  double lagrangian_bound(double cutoff);
  // dual_loop's cycle test (cycle_exit_enabled), and primal_loop's (primal_cycle_exit_enabled): the loop's state at a
  // sample (after a refactorization of its own; in dual_loop the infeasibility list rebuilt), and Brent's cycle finding
  // over the samples of one call.
  struct CycleState {
    std::vector<Index> basic;
    std::vector<VarStatus> status;
    std::vector<double> x, d, wcost, wlb, wub;
    std::vector<int8_t> move;
    double dens[4] = {0.0, 0.0, 0.0, 0.0};
    double cut_obj = 0.0;  // compared only while current (flags)
    long long flags = 0;   // the loop's flags and counters (dual_loop; 0 in primal_loop)
  };
  struct CycleWatch {
    CycleState saved;  // Brent's tortoise
    bool have = false;
    long long power = 1, lam = 0;
    long long period = 0, hits = 0;  // the samples between the matches, and the matches in a row at that period
  };
  // One sample: true once the state has matched the saved one kCycleConfirm times in a row at one period.
  bool cycle_sample(CycleWatch& w, long long flags);

  // renumber: let basis positions follow the factorization's pivot rows (saves a permutation in
  // every solve); callers that hold positions across the call pass false.
  // keep_singular: a singular basis stays as it is, without a factor (refresh_factor), instead of having columns
  // replaced by logicals. The result is false for a singular basis, either way.
  bool refactor(bool renumber = true, bool keep_singular = false);
  // MILP_LU_BORDER: the rows added since the factorization (the last m_ - lu_.dim(), their logicals basic at
  // their own positions) are bordered onto the factor (with the DSE weights asked for in dse_new_); if
  // that is refused, has_factor_ becomes false.
  void settle_factor();
  // The factor is not a fresh factorization (column replacements, rows added or removed).
  bool factor_updated() const { return lu_.num_updates() > 0 || lu_.edits() > 0; }
  void compute_row_scale(Index i, const Index* idx, const double* val, Index len);
  double tol(Index j) const { return ftol_[j]; }  // relative primal tolerance factor of variable j
  void compute_primal();
  bool compute_duals(bool check = false);  // check: basic reduced costs vanish (fresh-factor level)
  std::vector<double> row_sc_, row_d_;     // its scratch: MILP_LP_DUALS_BY_ROW with check, and =2
  // ptol: read on an LP with scaled columns only. keep: the residuals stay for refine_cannot_act if the test passes.
  bool primal_residuals_small(double ptol, bool keep = false);
  // MILP_LP_REFINE_SKIP: the bound on refine_primal's first step rules it out.
  bool refine_cannot_act() const;
  std::vector<double> res_r_, res_s_;        // per row the residual and the sum of its terms' sizes, as last kept
  long long primal_seq_ = 0, res_seq_ = -1;  // the number of the present basic values (compute_primal), and of those kept
  void note_move(Index j, double old_x);
  void rebuild_infeasible(double ptol);
  void update_infeasible(Index p, double ptol);  // position p's membership in infeas_list_
  void update_infeasible_at(Index p, double v);  // the same, with v the value of p's basic variable
  void apply_moves();
  void place_nonbasic(Index j);
  void place_all_nonbasic();  // place_nonbasic(j) for all j
  void place_by_dual(Index j);
  // unscaled: the tolerance times dftol_ (the tests at the end of a solve), else in scaled terms.
  Index count_dual_infeasibilities(bool flip_boxed, bool unscaled);
  Index count_dual_infeasibilities_by_blocks(bool flip_boxed, bool unscaled);  // MILP_LP_DUALCOUNT_BLOCK
  long long unscaled_from_ = -1;  // iteration at which only the unscaled test found dual infeasibilities (-1: none)
  void perturb_costs(double mul);
  bool root_pert_acts(const LpOptions& opt) const;  // MILP_LP_PERT_NNZ_ROOT: switch, mark and shape
  bool pert_weighted_ = false;                      // the current solve's answer
  void boost_perturbation(double extra);
  void perturb_rows(double b, bool add);  // nonbasic logicals by b (1 + rand) (MILP_LP_PERTURB_ROWS)
  long long boost_at_ = -1;  // cold solves: iteration at which the perturbation grows (-1: never)
  double boost_mul_ = 0.0;
  // The current solve's cost perturbation in units of perturb_costs(1) (with the boost; read by MILP_UNPERTURB_DUAL).
  double pert_mul_ = 0.0;
  // MILP_UNPERTURB_DUAL: back to the dual simplex after the perturbation's removal left many dual infeasibilities
  // (boxed ones flipped, a new perturbation of `mul`, the others' costs shifted to a zero reduced cost). Declines
  // (returns false, nothing changed) when the flips would leave more than MILP_UNPERTURB_FLIPMAX of the rows
  // primal infeasible.
  bool unperturb_return(double mul, double ptol);
  // MILP_LP_COLD_STALL / MILP_LP_WARM_STALL: iterations without objective progress that bring the boost
  // forward (-1: off), and where the current flat stretch started.
  long long stall_window_ = -1, stall_ref_it_ = 0;
  double stall_ref_obj_ = 0.0;
  uint64_t pert_seed_ = 0;
  // MILP_CUTOFF_INC (see set_cutoff_inc): cut_obj_ is c^T x while cut_obj_ok_ (the dual loop's pivots and flips
  // update it; compute_primal and the start of a dual loop invalidate it); cut_failed_: a confirmation failed
  // since c^T x last was at or below the cutoff.
  bool cutoff_inc_ = cutoff_inc_default();
  bool cut_obj_ok_ = false, cut_failed_ = false;
  double cut_obj_ = 0.0;
  LpStatus cutoff_stop(double lagrangian);  // counts the stop; keeps the Lagrangian bound that confirmed it
  double cutoff_lagr_ = -kInf;              // cutoff_lagrangian()
  std::vector<double> carry_;               // set_row_carry (empty: none); < 0: the row is widened (lazy form)
  // MILP_CUT_ROWTOL=128: the lazy form (read at the first carry); some row widened; the widened rows' tight
  // logical bounds (lb_, ub_ when widened; sized on the first widening); a cutoff stop that held only without the
  // carry (solve() widens and goes on); lagrangian_bound's value without the carry (-inf: no carry charged).
  bool carry_lazy_ = false, carry_wide_ = false, carry_stop_ = false;
  double carry_waive_ = 0.0;  // set_carry_waive
  bool carry_waive_rel_ = false;
  std::vector<std::pair<double, double>> wide_;
  double lagr_unc_ = -kInf;
  double pert_col(Index j) const;  // pert_col_'s entry from the column's entries
  std::vector<double> pert_col_;  // MILP_LP_PERTURB_COLSCALE: per-column magnitude factor (empty: 1)
  // From the costs and bounds at load() and at a change of costs or columns (row and bound changes keep it).
  void compute_pert_scale();
  void forget_solves();  // what solves leave for the next one and costs or columns decide, the basis and its factor excepted
  void column(Index j, HVector& v) const;  // a_j scattered into v (row space)
  // rho_ = row r of B^{-1}; keep_row_eta: for the update of position r (LuFactor::eta_from_btran, the dual loop)
  void unit_btran(Index r, bool keep_row_eta = false);
  // MILP_DEBUG_DSE_NEW (off): the new rows' weights by the joint btran (LuFactor::btran_unit_weights) and by one
  // unit_btran per row, every weight, result and the last rho_ compared bit for bit; aborts at the first difference.
  static bool dse_new_check();
  void dse_new_compare(const Index* ps, Index k, double* w);
  // arow_ = rho^T [A I] (all variables, or only nonbasic ones if nonbasic_only).
  void pivot_row(const HVector& rho, bool nonbasic_only = false);
  // MILP_DEBUG_LP_TRACE (lp_trace.hpp): a solve's input and result, an iteration (and every n-th one's full state),
  // a refactorization's reason, a pivot row (path 0: col_dots' lanes, 1: short columns one at a time, 2: row-wise).
  void trace_solve_begin(const LpOptions& opt) const;
  void trace_solve_end(LpStatus st) const;
  void trace_iteration(const char* loop, Index r, Index q, Index jl, double theta_p, double theta_d, double alpha,
                       long long flips) const;
  void trace_refactor(const LpOptions& opt) const;
  void trace_pivot_row(int path) const;
  void col_dots(const double* r);  // arow_[j] = a_j^T r for the nonbasic structurals (pivot_row's dense case)
  void replace_basic(Index r, Index q, Index leaving_status_hint);

  Index n_ = 0, m_ = 0;
  SparseMatrix A_, At_;  // CSC and CSR (as transpose)
  // A_'s columns are in row order (as a transpose of At_ gives them): then rows are added and removed in place
  // (add_rows / remove_rows), with the same result as the transpose they used to make.
  bool a_sorted_ = false;
  std::vector<Index> a_count_;  // scratch of add_rows
  std::vector<double> cost_, lb_, ub_;     // true data, size n + m
  std::vector<double> wcost_, wlb_, wub_;  // working data (perturbed / phase 1)
  std::vector<VarStatus> status_;
  std::vector<Index> basic_;  // position -> variable
  std::vector<double> x_, d_, dse_;
  // Updates between factorizations. MILP_LP_REFACTOR = N (experiment): N instead of LpOptions::refactor_interval;
  // N < 0: max(interval, rows / -N). LuFactor::wants_refactor (update work above the factorization's) still
  // applies.
  int refactor_interval(const LpOptions& opt) const {
    static const int knob = [] { const char* v = std::getenv("MILP_LP_REFACTOR"); return v ? std::atoi(v) : 0; }();
    if (knob > 0) return knob;
    if (knob < 0) return std::max(opt.refactor_interval, static_cast<int>(m_ / -knob));
    return opt.refactor_interval;
  }
  int dse_exact_ = 0;      // recompute all DSE weights at the next solve (set_basis, MILP_LP_DSE_KEEP=2)
  std::vector<Index> dse_new_;  // basis positions of added rows whose DSE weight is computed at the next solve
  bool dse_ok_ = false;         // dse_ holds the current basis's weights, exact up to update drift
  int weight_threads_ = 1;
  // Warm start: after an optimal solve x_ and d_ (true costs) stay valid while
  // only bounds change; nonbasic value changes are queued in moves_ and applied
  // to x_B with one ftran at the next solve.
  bool values_ok_ = false;
  std::vector<std::pair<Index, double>> moves_;
  std::vector<double> perturb_rand_;  // per-column cost perturbation factors
  double pert_scale_ = 1.0;           // cost scale of the perturbation (see perturb_costs)
  // Dual pricing candidates: basis positions whose value violates its bounds.
  std::vector<Index> infeas_list_, infeas_pos_;  // infeas_pos_[p]: index in the list or -1
  // Beside infeas_list_, for the pricing pass: the largest score (infeasibility squared over the weight, at
  // least 0) of every block of kScoreBlock entries, valid for a block that is not marked dirty. A block is
  // marked when an entry of it changes (value, weight, membership), and the pass recomputes the marked blocks
  // only. After a dense entering or flip column nothing is marked entry-wise: infeas_flat_ asks for one plain
  // pass over the list (the pass before the blocks existed), which leaves the blocks stale (infeas_stale_: all
  // of them are recomputed by the next pass that uses them).
  std::vector<double> infeas_bmax_;
  std::vector<char> infeas_bdirty_;
  bool infeas_flat_ = false, infeas_stale_ = false;
  static constexpr Index kScoreShift = 6, kScoreBlock = Index{1} << kScoreShift;
  bool infeas_dirty_ = true;
  // The working bounds of the basic variable at each position, with its tolerance applied (lo - tol, up + tol:
  // the values the test computed inline) for the infeasibility test: one cache line per position.
  struct BasicBounds {
    double lo_t, up_t, lo, up;
  };
  std::vector<BasicBounds> bbd_;
  void set_bbd(Index p, double lo, double up, double tol) { bbd_[p] = {lo - tol, up + tol, lo, up}; }
  char infeas_sink_ = 0;  // fused_update's dirty mark for an entry that marks no block
  std::vector<double> arow_;
  // arow_ entry j is part of the current row iff arow_mark_[j] == arow_gen_ (no clearing pass);
  // other entries of arow_ hold stale values and are never read.
  std::vector<uint32_t> arow_mark_;
  uint32_t arow_gen_ = 1;
  std::vector<Index> arow_nz_;  // nonzero positions of arow_: the first arow_count_
  Index arow_count_ = 0;
  Index arow_all_ = 0;  // entries of the row including basic columns (the work count; pivot_row lists nonbasic ones)
  double rho_sq_ = 0.0;  // pivot_row: sum of rho's squares in the order of its list (the DSE |rho|^2)
  // Parts of dual_loop's iteration, not inlined: in a function of their own the loops keep their pointers in
  // registers (T-0058).
  MILP_NOINLINE Index price_dse();
  MILP_NOINLINE size_t ratio_candidates(double s, double dtol, double& theta0, size_t* left);
  bool lazy_ratio_ = false;  // set_lazy_ratio
  // MILP_LP_PIVOT_MASK: a simplex loop holds a MaskScope; outside of one every row is made by the ordinary paths.
  struct MaskScope {
    DualSimplex& lp;
    const bool outer_use;
    pivotmask::Counts* const outer_counts;
    std::unique_ptr<pivotmask::Counts> counts;  // MILP_DEBUG_LP_PIVOT_MASK: this loop's
    explicit MaskScope(DualSimplex& s);
    ~MaskScope();
    MaskScope(const MaskScope&) = delete;
    MaskScope& operator=(const MaskScope&) = delete;
  };
  MILP_NOINLINE bool masked_pivot_row(const HVector& rho);
  template <bool Count>
  void masked_scatter(const HVector& rho);
  MILP_NOINLINE void count_pivot_row(const HVector& rho);
  MILP_NOINLINE void check_pivot_row(const HVector& rho);
  bool pivot_mask_ = false;  // set_pivot_mask
  bool mask_use_ = false;
  pivotmask::Counts* mask_counts_ = nullptr;
  pivotmask::RowMasks masks_;
  enum class LazyCheck { Start, Group, Tail };
  MILP_NOINLINE void check_lazy_ratio(LazyCheck stage, double s, double dtol, double theta0, size_t nc, size_t g_end);
  MILP_NOINLINE void fused_update(Index r, double xq, double theta_p, double alpha_rq, double wr, bool flat);
  LuFactor lu_;
  std::vector<double> rscale_;    // per row
  std::vector<double> ftol_;      // per variable: primal tolerance factor (min(1, rscale) for logicals)
  std::vector<double> dftol_;     // per variable: dual tolerance factor (min(1, 1 / rscale) for logicals)
  mutable std::vector<double> xout_;
  bool safe_strict_ = false;
  mutable std::vector<double> sb_y_, sb_r_, sb_a_;  // safe_bound scratch
  mutable std::vector<double> sb_lo_;  // exact (lagrangian_safe): the low parts of A^T y (exact::dot2_add)
  mutable std::vector<int> sb_cnt_;
  // lagrangian_safe's last Lagrangian before its error term, the part of that term charged for dual
  // infeasibilities within tau, and the rest (its bound on the rounding errors); sb_value_ is -inf (sb_round_
  // inf) after a -inf bound; sb_hidden_: the part of the charge on nonbasic variables whose sign is certain
  // (MILP_SAFE_HIDDEN; 0 after a -inf bound).
  // sb_ratio_: the part of sb_hidden_ (beyond the charge) from the columns' ratio steps (MILP_LP_RATIO_RANGE);
  // sb_ratio_rows_: the part of sb_ratio_ from the logicals' (=2); sb_nominal_: the part that the nominal steps add to
  // the measured ones (MILP_LP_RATIO_DEGEN).
  mutable double sb_value_ = 0.0, sb_charge_ = 0.0, sb_round_ = 0.0, sb_hidden_ = 0.0, sb_ratio_ = 0.0;
  mutable double sb_ratio_rows_ = 0.0, sb_nominal_ = 0.0;
  // MILP_CUT_ROWTOL=128: lagrangian_safe's last bound without the carry and the upper bound on D it subtracted.
  mutable double sb_unc_ = -kInf, sb_carry_ = 0.0;
  mutable SafeVerdict safe_, plain_;  // the last safe_objective; safe_plain()
  // lagrangian_safe's last error-free bound with obj_offset_ added to the Lagrangian, without the carry, and its
  // rounding term (MILP_SAFE_OFFSET_TOL; -inf / inf after a plain or a -inf one).
  mutable double sb_off_bound_ = -kInf, sb_off_round_ = kInf;
  double obj_offset_ = 0.0;  // set_objective_offset
  double close_abs_ = 0.0, close_rel_ = 0.0, close_max_ = 0.0;  // set_closing_margin
  double close_prune_ = 0.0;                                    // set_closing_gap, with the first two
  bool close_gap_ = false;                                      // the margin is set_closing_gap's
  mutable double sb_bound_ = -kInf;  // lagrangian_safe's last bound without the carry (-inf after a -inf bound)
  bool range_rejected_ = false;  // the last solve: Optimal above its safe bound, the range repair rejected
  bool no_bound_ = false;  // MILP_LP_REFUSED_BOUND: the last solve's duals bound nothing (as range_rejected_: until the next)
  uint64_t range_reject_sig_ = 0;  // range_signature of the last rejected attempt (MILP_LP_RANGE_REPAIR=2)
  bool cold_weights_ = true;  // primal_cold computes the steepest-edge weights also when it fails
  bool has_factor_ = false;
  long long total_iterations_ = 0;
  long long work_ = 0;  // work()
  long long work_limit_ = -1;  // set_work_limit()
  long long cap_at_ = -1;      // set_node_cap()
  bool cap_poll_ = false;      // set_node_cap()
  bool schedule_free_ = false;  // set_schedule_free()
  mutable bool capped_ = false;  // capped(); reset by solve()
  // refactor() calls so far, and their count when limits_hit last read the clock under cap_poll_.
  long long refactors_ = 0;
  mutable long long refactors_polled_ = 0;
  // Adds to work() and to the solve's work count (core/work.hpp) of the thread running the solve.
  void add_work(long long w) {
    work_ += w;
    work::add(w);
  }
  Index primal_window_ = 0, primal_pos_ = 0;  // primal_loop: partial pricing (degenerate_moves); 0: full scans
  // degenerate_moves with a trace: set during its primal_loop only, so a copy never carries it. trace_move: a move of
  // primal_loop, after its work was counted; leaving < 0: a bound flip.
  MoveTrace* move_trace_ = nullptr;
  const char* move_is_int_ = nullptr;
  long long move_work0_ = 0;  // work_ at the start of the call
  void trace_move(Index entering, Index leaving);
  // primal_loop: with primal_stall_ > 0 it returns IterationLimit and sets primal_stalled_ after that many
  // pivots in a row with a zero step (MILP_LP_PRIMAL2=2: the clean-up hands over to primal2_loop), and so after
  // CleanupRules::total zero steps of the call in all.
  long long primal_stall_ = 0, primal_zero_run_ = 0;  // primal_zero_run_: the longest such run since it was reset
  bool primal_stalled_ = false;
  long long refactor_work() const;  // of the factorization just made (factor_charge)
  void count_iteration_work(Index rho_count, Index col_count);
  std::vector<double> farkas_;  // row of B^{-1} proving infeasibility of the last solve
  double farkas_sign_ = 1.0;    // see infeasible()
  bool has_farkas_ = false;
  mutable double farkas_margin_ = 0.0;  // farkas_bound of the last ray farkas_verified checked
  mutable double farkas_tau_ = 0.0;     // the tau of that check
  mutable double farkas_unc_ = -kInf;   // MILP_CUT_ROWTOL=128: that margin without the carry (-inf: none charged)
  bool farkas_tol_within_ = false;      // farkas_within_tol()
  // MILP_FARKAS_STRICT: ray_charged(); the solve had a ray refused; the attempts with tiny_entry left to the solve (a
  // refactorization or a pivot each; 0 without the switch).
  static constexpr int kTinyTries = 20;
  static constexpr double kTinyFloor = 1e-11;  // the dual loop's and the LU's smallest pivot
  bool ray_charged_ = false;
  mutable bool ray_rechecked_ = false;  // MILP_FARKAS_RECHECK, MILP_LP_SAFE_EXACT: ray_rechecked()
  bool strict_hit_ = false;
  // MILP_FARKAS_RETRY_CAP: the iteration limit verify_infeasible gave its retry where the solve had none (-1
  // outside it); dual_loop's cycle watch treats that limit as none.
  long long retry_cap_ = -1;
  int tiny_left_ = 0;
  std::vector<char> int_cols_;          // set_integer_columns
  bool int_col(Index j) const { return j < n_ && j < static_cast<Index>(int_cols_.size()) && int_cols_[j]; }
  long long iter_start_ = 0;
  mutable long long next_checkpoint_ = 0;  // LpOptions::checkpoint: iterations of the solve at the next call
  // The limit that limits_hit() last stopped a solve by with TimeLimit: 0 the clock or the stop flag, 1 the work
  // limit, 2 the checkpoint, 3 the node cap (set_node_cap) (the last three deterministic: the trace's end line names
  // them, MILP_DEBUG_LP_TRACE).
  mutable signed char lim_kind_ = 0;
  double solve_start_ = 0.0;
  std::mt19937 rng_{12345};
  // Running averages of the result densities of the solves (hyper-sparse switch in the LU).
  double dens_rho_ = 0.0, dens_col_ = 0.0, dens_tau_ = 0.0, dens_flip_ = 0.0;
  long long tableau_work_ = 0;  // tableau_row_work()
  void note_density(double& avg, const HVector& v) const {
    avg = 0.95 * avg + 0.05 * (m_ > 0 ? static_cast<double>(v.count) / m_ : 0.0);
  }
  std::vector<Index> renum_old_, renum_new_;
  // Dual ratio test: per variable the direction it may move from its bound (+1 at lower, -1 at
  // upper, 2 free, 0 basic or fixed), built when a dual loop starts iterating and kept up to date by
  // its pivots and flips. One byte per variable instead of status and both bounds.
  std::vector<int8_t> move_;
  void build_move();
  int8_t move_of(Index j) const {
    const VarStatus st = status_[j];
    if (st == VarStatus::Basic || wlb_[j] == wub_[j]) return 0;
    return st == VarStatus::AtLower ? 1 : st == VarStatus::AtUpper ? -1 : 2;
  }
  std::vector<double> renum_dse_;
  // scratch
  HVector rho_, alpha_, tau_, flipcol_;
  struct Candidate {
    Index j;
    double ratio, abs_alpha;
  };
  std::vector<Candidate> cands_;
  std::vector<Candidate> cand_heap_;  // BFRT: candidates beyond the first group
  std::vector<Index> fac_start_, fac_index_;  // refactor(): basis matrix
  std::vector<double> fac_value_;
  std::vector<std::pair<Index, Index>> fac_replaced_;
  std::vector<Index> brd_pos_, brd_start_, brd_index_;  // settle_factor(): positions of the basic structurals, C
  std::vector<double> brd_value_, brd_weight_;
};

}  // namespace milp
