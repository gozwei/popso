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

#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

#include "milp/core/sparse.hpp"
#include "milp/core/types.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/lu.hpp"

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
};

class DualSimplex {
 public:
  // A is CSC with n columns and m rows.
  void load(const SparseMatrix& A, const std::vector<double>& cost, const std::vector<double>& col_lb,
            const std::vector<double>& col_ub, const std::vector<double>& row_lb, const std::vector<double>& row_ub);

  Index num_cols() const { return n_; }
  Index num_rows() const { return m_; }

  void set_col_bounds(Index j, double lb, double ub);
  void set_row_bounds(Index i, double lb, double ub);
  double col_lower(Index j) const { return lb_[j]; }
  double col_upper(Index j) const { return ub_[j]; }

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
  Index pivot_out_rows(const std::vector<Index>& rows);
  // After an optimal solve: primal simplex pivots inside the optimal face (only nonbasic variables with a zero
  // reduced cost enter, the others stay where they are) that move the binary-like integer columns (range 1)
  // towards the rounding of the current point: one projection step of a feasibility pump restricted to the
  // optimal face. The objective value does not change. At most max_pivots pivots and max_work units of work()
  // (< 0: no work limit); returns the number of pivots. The next solve() re-establishes the solver's state (it is
  // optimal up to round-off).
  // target (optional, one value per structural): the point to move towards instead of the rounding of the
  // current one (a binary-like column is pushed to its lower bound where target is below the middle of its
  // range, else to its upper bound).
  long long degenerate_moves(const std::vector<char>& is_int, const LpOptions& opt, long long max_pivots,
                             long long max_work = -1, const double* target = nullptr);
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
  const std::vector<Index>& basic_vars() const { return basic_; }
  // Rows are scaled internally (row i by rscale_[i], a power of two). No unscaled copy of the matrix is kept
  // (12 bytes per nonzero each, in every LP copy): the CSR and CSC below hold each entry times its row's scale,
  // and entry * row_unscale(row) (= entry / row_scale(row)) is the model's coefficient, exactly.
  const SparseMatrix& scaled_row_matrix() const { return At_; }  // CSR of all rows (incl. added)
  const SparseMatrix& scaled_col_matrix() const { return A_; }   // CSC
  double row_scale(Index i) const { return rscale_[i]; }
  double row_unscale(Index i) const { return 1.0 / rscale_[i]; }
  // An unscaled CSR copy of all rows (diagnostics and one-off uses: it allocates the whole matrix).
  SparseMatrix unscaled_rows() const {
    SparseMatrix R = At_;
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
  void set_safe_strict(bool on);
  double var_lower(Index j) const { return j < n_ ? lb_[j] : lb_[j] / rscale_[j - n_]; }
  double var_upper(Index j) const { return j < n_ ? ub_[j] : ub_[j] / rscale_[j - n_]; }
  double var_value(Index j) const { return j < n_ ? x_[j] : x_[j] / rscale_[j - n_]; }
  // Reduced cost of variable j after an optimal solve (true costs, no perturbation).
  double reduced_cost(Index j) const { return j < n_ ? d_[j] : d_[j] * rscale_[j - n_]; }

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
  void row_duals(std::vector<double>& y) const;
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
  double safe_bound(const std::vector<double>& y, double tau) const;
  // After an optimal solve: objective(), or safe_bound(row_duals(), tau) if that is lower by more than
  // 1e-6 relative (*below set; a dual infeasibility hidden by row scaling or the tolerances makes the
  // objective an invalid bound). MILP_SAFE_BOUND=0: always objective().
  double safe_objective(double tau, bool* below = nullptr) const;
  static bool safe_bound_enabled();
  // After a solve that returned Infeasible: row multipliers y (size num_rows)
  // proving it, i.e. y^T A x has no value in the range implied by the row
  // bounds over the column box (the sign of y is not normalized). Returns
  // false if the last solve did not end with such a proof.
  bool farkas_proof(std::vector<double>& y) const;
  // safe_bound(y, tau) with zero costs: a lower bound on 0 over the LP's feasible set, so > 0 proves the LP
  // infeasible (Neumaier and Shcherbina's certificate for a ray y: the rows' sides y_i b_i minus the largest
  // (A^T y)^T x over the column box, with the same rounding error terms).
  double farkas_bound(const std::vector<double>& y, double tau) const;
  // Infeasible is only returned with a ray that passes farkas_bound > 0 on the unscaled data (rows incl. added
  // ones, current column bounds; tau 1e-9 relative to the largest |y_i|). A ray that fails is retried once from a
  // fresh factorization, then the solve returns NumericalError ("unverified infeasibility proof"), which callers
  // treat as an unsolved LP (no pruning). MILP_FARKAS_CHECK=0: rays are not verified.
  static bool farkas_check_enabled();
  // Unbounded is only returned with a primal ray that passes a check on the true problem (unbounded_verified):
  // from a fresh factorization and fresh values, the basis is primal feasible and the entering column's
  // direction d (structurals and logicals, scaled rows) satisfies [A I] d = 0 up to 1e-9 relative, moves no
  // variable towards a finite bound by more than 1e-9 of its largest entry, and has c^T d below minus the dual
  // tolerance. A primal loop's Unbounded that fails is not returned: the solve goes on from the fresh values as
  // after any unfinished primal loop; the third failure in a solve returns NumericalError ("unverified
  // unbounded ray"). MILP_UNBOUNDED_CHECK=0: not verified.
  static bool unbounded_check_enabled();
  // After a solve that returned Unbounded with the check on: the checked direction over the structurals (the
  // entering variable's entry is +-1). False if the last solve did not end with such a ray.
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
    long long unbounded_checked = 0, unbounded_failed = 0;  // primal rays checked, rejected (unbounded_verified)
    long long unscaled_solves = 0, unscaled_iterations = 0;
    long long cleanups = 0, cleanup_iterations = 0, cleanup_run20 = 0, cleanup_run50 = 0, cleanup_run200 = 0, cleanup_handed = 0;
    // All clean-ups (primal_loop or primal2_loop) and their pivots, those that began with at least
    // MILP_UNPERTURB_MIN dual infeasibilities and their pivots, those that reached their cap; returns to the dual
    // simplex after the perturbation's removal (MILP_UNPERTURB_DUAL), the dual iterations of the rounds that
    // followed them, and the returns declined (the flips would have left too many rows primal infeasible).
    long long cleanup_all = 0, cleanup_all_iterations = 0, cleanup_big = 0, cleanup_big_iterations = 0, cleanup_capped = 0;
    long long unpert_returns = 0, unpert_iterations = 0, unpert_declined = 0;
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
  };
  // MILP_LU_BORDER=1: add_rows / remove_rows keep the factorization (LuFactor::add_rows / remove_rows; rows
  // added are bordered on at the next use of the factor) instead of dropping it.
  static bool lu_border();
  // Tests: 1 / 0 override the environment for the whole process, -1 returns to it.
  static void set_lu_border(int mode);
  static CheckCounts check_counts();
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
  // Solves return TimeLimit once work() has reached this (-1: no limit): the deterministic stand-in for a
  // time limit (a sub-MIP's budget, SearchOptions::work_limit). Copies of the LP keep the count and the limit.
  void set_work_limit(long long limit) { work_limit_ = limit; }
  long long work_limit() const { return work_limit_; }
  // Why the last solve returned NumericalError ("" otherwise).
  const char* fail_reason() const { return fail_reason_; }

 private:
  LpStatus run(const LpOptions& opt);
  LpStatus dual_loop(const LpOptions& opt, bool phase1);
  LpStatus primal_loop(const LpOptions& opt);
  // MILP_LP_PRIMAL2: devex pricing, degenerate vertices by a virtual problem. mode 0: the clean-up; 1 and 2:
  // the two phases of primal_cold (no dual steepest-edge weights kept; 1: p2_p1_ marks the infeasible basics).
  LpStatus primal2_loop(const LpOptions& opt, int mode = 0);
  LpStatus primal_cold(const LpOptions& opt);  // MILP_LP_PRIMAL_COLD: the primal simplex from the slack basis
  // Records the Farkas proof: rho_ with the leaving variable below its lower bound (sign 1) or above its upper
  // bound (-1).
  LpStatus infeasible(bool phase1, double sign);
  LpStatus verify_infeasible(const LpOptions& opt);  // farkas_bound check of an Infeasible result, one retry
  bool farkas_verified() const;
  // A primal loop's Unbounded (entering variable unb_q_, direction unb_dir_): refactorizes (if updated),
  // recomputes the values and the column, and checks the ray (unbounded_check_enabled). True: ray_ holds it.
  bool unbounded_verified(const LpOptions& opt);
  bool test_unbounded() { return test_unbounded_ > 0 && test_unbounded_-- > 0; }
  Index unb_q_ = -1;
  double unb_dir_ = 0.0;
  int test_unbounded_ = 0;
  std::vector<double> ray_;  // primal_ray()
  bool has_ray_ = false;
  // safe_bound / farkas_bound: the Lagrangian with the LP's costs or with zero costs.
  double lagrangian_safe(const std::vector<double>& y, double tau, bool with_cost) const;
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
  double lagrangian_bound();

  // renumber: let basis positions follow the factorization's pivot rows (saves a permutation in
  // every solve); callers that hold positions across the call pass false.
  bool refactor(bool renumber = true);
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
  bool primal_residuals_small();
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
  long long unscaled_from_ = -1;  // iteration at which only the unscaled test found dual infeasibilities (-1: none)
  void perturb_costs(double mul);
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
  LpStatus cutoff_stop();  // counts the stop
  std::vector<double> pert_col_;  // MILP_LP_PERTURB_COLSCALE: per-column magnitude factor (empty: 1)
  void compute_pert_scale();  // from the costs and bounds at load (row and bound changes keep it)
  void column(Index j, HVector& v) const;  // a_j scattered into v (row space)
  void unit_btran(Index r);                // rho_ = row r of B^{-1}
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
  MILP_NOINLINE size_t ratio_candidates(double s, double dtol, double& theta0);
  MILP_NOINLINE void fused_update(Index r, double xq, double theta_p, double alpha_rq, double wr, bool flat);
  LuFactor lu_;
  std::vector<double> rscale_;    // per row
  std::vector<double> ftol_;      // per variable: primal tolerance factor (min(1, rscale) for logicals)
  std::vector<double> dftol_;     // per variable: dual tolerance factor (min(1, 1 / rscale) for logicals)
  mutable std::vector<double> xout_;
  bool safe_strict_ = false;
  mutable std::vector<double> sb_y_, sb_r_, sb_a_;  // safe_bound scratch
  mutable std::vector<int> sb_cnt_;
  bool has_factor_ = false;
  long long total_iterations_ = 0;
  long long work_ = 0;  // work()
  long long work_limit_ = -1;  // set_work_limit()
  // Adds to work() and to the solve's work count (core/work.hpp) of the thread running the solve.
  void add_work(long long w) {
    work_ += w;
    work::add(w);
  }
  Index primal_window_ = 0, primal_pos_ = 0;  // primal_loop: partial pricing (degenerate_moves); 0: full scans
  // primal_loop: with primal_stall_ > 0 it returns IterationLimit and sets primal_stalled_ after that many
  // pivots in a row with a zero step (MILP_LP_PRIMAL2=2: the clean-up hands over to primal2_loop).
  long long primal_stall_ = 0, primal_zero_run_ = 0;  // primal_zero_run_: the longest such run since it was reset
  bool primal_stalled_ = false;
  void count_iteration_work(Index rho_count, Index col_count);
  std::vector<double> farkas_;  // row of B^{-1} proving infeasibility of the last solve
  double farkas_sign_ = 1.0;    // see infeasible()
  bool has_farkas_ = false;
  long long iter_start_ = 0;
  mutable long long next_checkpoint_ = 0;  // LpOptions::checkpoint: iterations of the solve at the next call
  // The limit that limits_hit() last stopped a solve by with TimeLimit: 0 the clock or the stop flag, 1 the work
  // limit, 2 the checkpoint (the last two deterministic: the trace's end line names them, MILP_DEBUG_LP_TRACE).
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
