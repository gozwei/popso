#pragma once
// Sparse LU factorization of a simplex basis matrix B (m x m) with
// Markowitz pivoting and Forrest-Tomlin updates (product-form etas as fallback).
//
// Index spaces: B's columns are "basis positions" 0..m-1, its rows are the
// constraint rows 0..m-1.
//   ftran: solves B y = a   (a indexed by rows -> y indexed by positions)
//   btran: solves B^T z = e (e indexed by positions -> z indexed by rows)
//
// Factorization: a triangular phase pivots column and row singletons with
// count queues (no numerical updates needed), then the remaining kernel is
// eliminated with Markowitz pivoting (threshold relative to the row maximum)
// on compact row-wise storage with a column-wise index.
// MILP_LU_STATS=1 prints per-factorization statistics to stderr.

#include <atomic>
#include <thread>
#include <utility>
#include <vector>

#include "milp/core/sparse.hpp"
#include "milp/core/types.hpp"

namespace milp {

class LuFactor {
 public:
  // Factorize the matrix whose column p is index/value[start[p]..start[p+1]).
  // Returns the number of (numerically) dependent columns. For each such
  // column, `replaced` receives (position, row): the column at `position`
  // was replaced by the unit column e_row so that the factorization is
  // nonsingular; the caller must update its basis accordingly.
  Index factorize(Index m, const std::vector<Index>& start, const std::vector<Index>& index,
                  const std::vector<double>& value, std::vector<std::pair<Index, Index>>* replaced = nullptr);
  // With interruptible set, factorize() gives up (aborted() true, the factors unusable) once the solve is interrupted
  // or the thread's deadline passes (core/interrupt.hpp), checked every 64 pivots: a large basis can take minutes
  // (crossover of a 49800-row root LP ran 3 minutes past the time limit). Only for callers that stop then.
  bool interruptible = false;
  // factorize() also gives up once this is set (the concurrent root LP's flag: the thread that waits for the
  // crossover has no other way to end a factorization in progress).
  const std::atomic<bool>* stop = nullptr;
  bool aborted() const { return aborted_; }
  // factorize() also gives up (aborted() and over_storage()) before the elimination's storage would pass this many bytes
  // (0: no bound). Counted by the sizes of its arrays, not by the memory in use, so that the same basis ends the same
  // way in every run: 20 bytes per slot of the kernel's row lists (an index and a value, the values twice, since the old
  // and the new array are held together while it grows), 4 per slot of its column lists, 24 per entry of L and U. The
  // dense phase's block (18 MB at most) is not in it.
  long long storage_limit = 0;
  bool over_storage() const { return over_storage_; }
  // The largest storage, so counted, that the last factorization came to (0 without a bound or without a kernel).
  long long storage_peak() const { return storage_peak_; }

  // In-place solves on dense vectors of size m.
  void ftran(std::vector<double>& v) const;
  void btran(std::vector<double>& v) const;
  // Same on an HVector; on return v.nz lists the nonzeros of the result (|v| > 1e-14; smaller values
  // are zeroed). The input index list must be valid. `density` is the caller's prediction of the
  // result's density (fraction of m, e.g. a running average of earlier results; < 0: unknown): when
  // both the right-hand side and the prediction are sparse, the solve works hyper-sparsely (a
  // symbolic depth-first search over the factors finds the entries to touch, so its cost follows the
  // nonzeros instead of m), otherwise it runs the dense loops.
  // spike = false: the result is not kept as the Forrest-Tomlin spike (a solve between the entering
  // column's ftran and the update).
  void ftran(HVector& v, double density = -1.0, bool spike = true) const;
  // keep_row_eta (with eta_from_btran, on the unit vector of a position p, on a factor without product-form
  // etas): the U stage's result is kept for the next update(p) (see eta_from_btran).
  void btran(HVector& v, double density = -1.0, bool keep_row_eta = false) const;
  // The DSE weights of basic logicals of new rows (T-0074). unit_dense(density): btran(v, density) of a unit
  // vector takes the dense loops. Then btran_unit_weights gives w[i] = the sum of squares, in ascending row
  // order, of the entries above 1e-14 in magnitude of B^-T e_pos[i] (i < k): the same bits as btran of the unit
  // vector at position pos[i] with that density followed by the sum over its index list, from joint dense solves
  // of up to 8 vectors (each vector's operations as btran's, in the same order; the factor's indices read once).
  // last (if given): the last vector's result as that btran leaves it; hash / cnt (if given): each result's
  // lptrace::hvec and count (MILP_DEBUG_DSE_NEW).
  bool unit_dense(double density) const { return !use_hyper(1, density); }
  void btran_unit_weights(const Index* pos, Index k, double* w, HVector* last = nullptr, uint64_t* hash = nullptr,
                          Index* cnt = nullptr) const;
  // Several ftrans; the dense ones share one pass over the factors.
  // b_count_only: the caller reads b's values and b.count, never b.nz (the DSE vector); when b goes through the
  // dense loops with at least a quarter of its values nonzero, its index list is left invalid and its values of
  // magnitude <= 1e-14 as they are, to be read as +0 (b.count is exact, the next b.clear() zeroes all of b).
  // Only when sink_solves is on (else b is normalized as usual).
  void ftran(HVector& a, HVector& b, double da = -1.0, double db = -1.0, bool b_count_only = false) const;
  void ftran(HVector& a, HVector& b, HVector& c, double da = -1.0, double db = -1.0, double dc = -1.0,
             bool b_count_only = false) const;

  // Basis positions in the order of the factorization's pivot rows: after this call, position p of
  // the factorized matrix is the column pivoted in row p, which saves the permutation of every
  // ftran/btran result. old_pos[p] receives the previous position of the column now at p; the
  // caller must permute its own position-indexed data the same way.
  void renumber_positions(std::vector<Index>& old_pos);

  // 0: automatic hyper-sparse switch, 1: dense loops only, 2: hyper-sparse whenever possible (tests).
  int hyper_mode = 0;
  // Cheaper U solves of the ftran on bases with many "sink" steps (sparse steps with an empty U column: the
  // logical columns of a tall LP's basis, whose rows receive nearly all of U's entries). The dense U loop
  // computes the other steps first and then each sink row in one pass over its entries (same operations,
  // same order: the results are bit for bit those of the column loop); the hyper-sparse U search leaves the
  // sinks out of its depth-first search. false: the plain loops (tests compare both).
  bool sink_solves = true;
  // The dense U loop's sink rows only on bases of at least this many rows: on smaller ones the column loop is
  // as fast (the vectors stay in cache) and building them costs (node LPs of 1.5k-3.4k rows: 1-3% per node;
  // the tall LPs that gain have 105k-547k). Tests lower it.
  Index sink_min_rows = 10000;
  // Failed hyper-sparse searches decided by a lower bound of the closure (see reach in lu.cpp): 0 off, 1 the forest
  // is built once the failed searches paid for it, 2 built at the first search that may use it (tests). The same
  // verdicts: the results are bit for bit the same.
  int reach_forests = 1;
  // btran's dense U^T loops only on the steps that its input reaches (see btran_rows); false: the plain loops (tests).
  bool btran_reached_steps = true;
  long long reach_forest_decisions() const { return rf_[0].decided + rf_[1].decided; }  // tests
  // The forests as before the first factorization, this thread their owner and without a failed search so far. Which
  // of them were built can depend on the schedule: where the owner shares solves with other threads, only its own count.
  void forget_reach_forests();
  static long long reached_steps_solves();  // tests: this thread's btran U^T solves through the step bitmap
  bool sink_rows_in_use() const { return snk_use_; }  // tests: the sink rows were built for this factorization
  // tests: dense U solves by the sink row sweep (0), the column copy (1), the column loop counting (2)
  long long sink_path_count(int path) const { return snk_paths_[path]; }

  // Replace the column at basis position p; `alpha` must be ftran(a_new)
  // computed with the current factorization, and that ftran (of a_new as the
  // first argument) must be the last ftran call: Forrest-Tomlin uses its
  // partially transformed column.
  void update(Index p, const std::vector<double>& alpha);
  void update(Index p, const HVector& alpha);

  // Column replacements since the factorization (rows added by add_rows() are not counted).
  Index num_updates() const { return static_cast<Index>(eta_pos_.size() + ft_row_.size()) - border_steps_; }
  // Rows added or removed (add_rows / remove_rows) since the factorization.
  Index edits() const { return edits_; }
  Index dim() const { return m_; }

  // Bordered rows (MILP_LU_BORDER): appends `count` rows to B together with as many positions holding
  // their unit columns (the basic logicals of new constraint rows),
  //   B' = [B 0; C I],
  // row k of C at the positions pos[start[k]..start[k+1]) with values val[...] (positions of B). Row m+k
  // and position m+k (m = dim() before the call) are the new ones; the factor gains, per row, a
  // Forrest-Tomlin row eta mu = U^-T C_k^T (one triangular solve) and a step with pivot 1 and an empty U
  // column. weight (if given) receives the DSE weights of the new positions, ||e_{m+k}^T B'^-1||^2 =
  // 1 + ||B^-T C_k^T||^2 (the second half of the same solve). Returns false, the factor unchanged, when
  // it would be inaccurate or long (a row eta entry beyond the limit of the updates, the update file
  // longer than the factorization's work, a factor already asking for a refactorization, more rows
  // than the fresh factorization had): the caller refactorizes then.
  bool add_rows(Index count, const Index* start, const Index* pos, const double* val, double* weight);
  // Removes the pairs (rows[k], positions[k]): the column at positions[k] must be the unit column of
  // rows[k] (a basic logical). The remaining rows and positions keep their order (renumbered densely).
  // Exact without any solve when the factor never reads the value of such a row (its step pivots that
  // row and has an empty U column, no L multipliers, no row eta or product-form eta reads it, outside
  // the dense block): the row and the column are then deleted from every part of the factor. Returns
  // false, the factor unchanged, when a pair does not qualify: the caller refactorizes then.
  bool remove_rows(const std::vector<Index>& rows, const std::vector<Index>& positions);
  Index eta_nnz() const { return static_cast<Index>(eta_index_.size() + ft_col_index_.size() + r_index_.size()); }
  Index factor_nnz() const {
    return static_cast<Index>(l_index_.size() + u_row_index_.size() + dense_lu_.size());
  }
  // Refactoring pays off once the extra solve work caused by the updates
  // (accumulated since the last factorization) exceeds the factorization work.
  bool wants_refactor() const { return eta_work_ > factor_work_ || ft_unstable_; }
  // MILP_RANGE_REPAIR_STOP: the work of the last factorization, its pivot search included, where a kernel row was
  // long enough and asked often enough for an index (else 0). factor_nnz() says nothing about them:
  // neos-5018451-chiese's kernels (T-1200) touch hundreds of times the entries that they leave in the factor.
  long long row_index_work() const { return row_index_work_; }
  bool update_unstable() const { return ft_unstable_; }  // a Forrest-Tomlin update asked for the refactorization

  bool forrest_tomlin = true;  // false: product-form updates only
  // Forrest-Tomlin updates also for a position whose step lies in the dense kernel block (default: the
  // environment's MILP_LU_FT_DENSE=1, else off: such a pivot switches the factor to product-form etas).
  bool ft_dense = ft_dense_default();
  static bool ft_dense_default();
  // The Forrest-Tomlin row eta of update(p) from the unit btran of position p instead of a triangular solve inside
  // the update (T-0257). The row eta is mu with U22^T mu = u_r (u_r: the old step's U row right of the diagonal,
  // U22: the later steps); the unit btran's U stage solves U^T y = e_r, whose part over the later steps is
  // -mu / u_ss (u_ss: the pivot of p's step s). A btran(v, density, true) of the unit vector of p keeps y (before
  // the row etas and L) when its U stage found the nonzeros on the way (the reach's list, or the steps the bitmap
  // took: no scan of all rows), not after the dense loops; the next update(p), if nothing changed the factor in
  // between, writes the eta as -y * u_ss, else it solves. Not bit-identical to the solve (the scaling rounds
  // differently). Default: the environment's MILP_LU_ETA_BTRAN=1, else off.
  // MILP_DEBUG_LU_ETA_BTRAN=1: such an update also solves for the eta and reports the largest difference at exit;
  // =2: the btran keeps, the update solves and does not use it (the path of the switch off, with the keep's cost).
  bool eta_from_btran = eta_btran_default();
  static bool eta_btran_default();
  long long eta_btran_count() const { return ueta_used_; }  // tests: updates whose row eta came from a btran
  // tests: the unit btrans asked to keep (with the switch) by how their nonzeros were found: 0 not kept (the dense
  // loops ran), 1 the reach's list, 2 the bitmap's record.
  long long eta_btran_kept(int path) const { return ueta_paths_[path]; }
  // tests: the dense steps made dead by an earlier update (ft_dense) that the bitmap's record passed over (their row
  // is recorded once, by the Forrest-Tomlin step that replaced them).
  long long eta_btran_dead_dense() const { return ueta_dead_dense_; }
  // tests: the last Forrest-Tomlin row eta (its row r and the entries of mu, in the order stored), or row -1.
  Index last_row_eta(std::vector<std::pair<Index, double>>& entries) const {
    entries.clear();
    if (r_row_.empty()) return -1;
    const size_t e = r_row_.size() - 1;
    for (Index q = r_start_[e]; q < r_start_[e + 1]; ++q) entries.push_back({r_index_[q], r_value_[q]});
    return r_row_[e];
  }
  Index num_row_etas() const { return static_cast<Index>(r_row_.size()); }  // tests
  // Forget the kept U stage (the dual loop at its end: the other loops' updates solve for their row etas).
  void drop_kept_row_eta() { ueta_pos_ = -1; }
  Index dense_dim() const { return dense_n_; }  // size of the dense kernel block of the last factorization
  bool product_form() const { return ft_off_; }  // a product-form eta exists (no more Forrest-Tomlin updates)

  double pivot_threshold = 0.1;   // Markowitz threshold (relative to the row maximum)
  double pivot_tolerance = 1e-11; // absolute: smaller pivots are singular

 private:
  // Internally every vector lives in row space: the value of basis position p is kept at row
  // row_of_pos_[p] (the pivot row of the step owning p; Forrest-Tomlin keeps it), so the triangular
  // solves run in place. U's row-wise copy, the etas and the Forrest-Tomlin data are row-indexed.
  void finish(Index num_replaced, Index kernel_dim, Index kernel_nnz, Index dense_dim, Index basis_nnz, double t0);
  template <int K>
  // normalized: the caller rebuilds the index of every result (rebuild_index: values of magnitude <= 1e-14
  // become +0), so the sign of a zero result does not reach it.
  // site: the kind of solve, for the dense U loop's choice of path (snk_low_; ftran_multi).
  void ftran_dense(double* const* v, bool spike, bool normalized = false, int site = 0) const;
  // The same on the vectors as a lane type W gives them (lu.cpp's SepLanes: the K arrays as they are).
  template <class W>
  void ftran_dense_w(const W& w, bool spike, bool normalized, int site) const;
  void ftran_hyper(HVector& v, bool spike, int site) const;
  // btran in row space; count < 0: no index list (dense loops). Returns whether list[0..count) is a
  // valid index list of the result (else the dense loops ran).
  // part 1: only PF etas and U^T (with the Forrest-Tomlin steps); part 2: only R^T and L^T.
  // nin >= 0 (count < 0): x is zero outside the rows list[0..nin), and list has room for m_ entries; the dense U^T
  // loops then leave out steps that cannot change a value. Those would only divide zeros, whose sign may then differ:
  // for callers that drop tiny values (btran(HVector&), add_rows).
  // keep_u: the nonzeros after the U stage (the U^T solve with the Forrest-Tomlin steps) are copied to ueta_*, from
  // the reach's list or the rows the bitmap and the steps after it recorded; when the dense loops ran, none
  // (ueta_count_ -1).
  bool btran_rows(double* x, Index* list, Index& count, int part = 0, Index nin = -1, bool keep_u = false) const;
  // btran_unit_weights on k <= B vectors (row r's B values interleaved in a scratch block).
  template <int B>
  void btran_unit_block(const Index* pos, int k, double* w, HVector* last, uint64_t* hash, Index* cnt) const;
  Index first_step(const Index* rows, Index count) const;
  bool use_hyper(Index count, double density) const;
  Index hyper_limit() const { return hyper_mode == 2 ? m_ : m_ / 5; }
  // count_only_mask: bit i set: vs[i]'s index list is not needed (see ftran(a, b, ..., b_count_only)).
  void ftran_multi(HVector* const* vs, const double* dens, int k, bool keep_spike = true, int count_only_mask = 0) const;
  // The dense U loop of the sparse steps of the fresh factorization (ucol_steps_, ucol_div_steps_), K vectors.
  template <int K>
  void ftran_dense_u(double* const* v, bool normalized, int site) const;
  template <class W>
  void ftran_dense_u_w(const W& w, bool normalized, int site) const;
  void build_sinks() const;
  void to_positions(HVector& v) const;    // row space -> position space (no-op if identity)
  void from_positions(HVector& v) const;  // position space -> row space
  // Symbolic reach for the hyper-sparse solves: see lu.cpp.
  bool reach(const Index* gmap, const Index* start, const Index* index, Index* list, Index& count, Index limit) const;
  // Lower bounds of the closure sizes of reach()'s searches on the U graph of the ftran (rf_[0]) and on the L^T graph
  // of the btran (rf_[1]): a spanning forest of the graph (par: a parent with an edge to the row, or -1; size: the
  // rows of the row's subtree that it still reaches; tree: the root of its tree). Built by build_reach_forest() for
  // the factorization once the failed searches it did not decide have cost about as much as a build (spent, in rows;
  // again after Forrest-Tomlin updates took rows out of the U graph, kills), at once where the last factorization's
  // forests paid (eager: saved >= cost); dropped by drop_reach_forests() (factorize, remove_rows). Rows added later
  // are not in it (leaves of their own). Only the thread that factorized (rf_owner_) builds, reads or counts them:
  // the solves are const and other threads may run them at the same time (the dual simplex's exact DSE weights);
  // those count as before (same verdicts).
  struct ReachForest {
    bool built = false, eager = false;
    long long spent = 0, saved = 0, cost = 0, decided = 0;
    Index kills = 0;
    std::vector<Index> par, size, tree;
  };
  mutable ReachForest rf_[2];
  std::thread::id rf_owner_;
  void drop_reach_forests();
  bool build_reach_forest(ReachForest& F, const Index* gmap, const Index* start, const Index* index) const;
  bool forest_over(const ReachForest& F, const Index* list, Index count, Index thr) const;
  bool ft_update(Index p, double alpha_p);
  // MILP_DEBUG_LU_ETA_BTRAN (its level: 0 off, 1 the check, 2 keep only): the solved row eta (u over
  // list[0..count), row r excluded; u is zeroed) against the kept one (ueta_* times f), recorded for the report at exit.
  static int eta_btran_debug();
  // The debug report's count of the unit btrans by ueta_path_, and of the bitmap's that passed over a dead dense
  // step (ft_dense) in their record.
  static void eta_btran_note_path(int path, bool dead_dense);
  void eta_btran_compare(double* u, const Index* list, Index count, Index r, double f) const;
  // MILP_DEBUG_LP_TRACE (lp_trace.hpp): the events of a factorization, an update (why: see pf_why) and a solve.
  void trace_factor(Index num_replaced, Index kernel_dim) const;
  int pf_why(Index p) const;
  void trace_update(Index p, int why, bool from_btran = false) const;
  void trace_solve(const char* kind, const HVector& v, unsigned path) const;
  bool step_in_dense(Index s) const { return dense_n_ > 0 && s >= dense_begin_ && s < dense_begin_ + dense_n_; }
  bool row_in_dense(Index r) const { return step_in_dense(orig_step_of_row_[r]); }

  Index m_ = 0;
  // Steps of the fresh factorization (Forrest-Tomlin step t is m0_ + t); m_ differs once rows were
  // added or removed.
  Index m0_ = 0;
  Index border_steps_ = 0;  // Forrest-Tomlin steps made by add_rows (not column replacements)
  Index edits_ = 0;         // rows added or removed since the factorization
  // Pivot sequence (by step).
  std::vector<Index> piv_row_, piv_col_;
  std::vector<double> piv_val_;
  std::vector<Index> row_of_pos_, pos_of_row_;
  bool identity_ = false;  // row_of_pos_[p] == p
  // L etas: step l_step_[g] eliminates multiples of its pivot row from rows
  // l_index_ with multipliers l_value_ in [l_start_[g], l_start_[g+1]).
  std::vector<Index> l_step_, l_start_, l_index_;
  std::vector<double> l_value_;
  std::vector<Index> lgrp_of_row_;  // row -> its L group (pivot row of l_step_[g]) or -1
  // The same entries grouped by eliminated row (for L^T solves): row
  // lr_row_[g] contributes to the pivot rows lr_index_ in [lr_start_[g], lr_start_[g+1]).
  std::vector<Index> lr_row_, lr_start_, lr_index_;
  std::vector<double> lr_value_;
  std::vector<Index> lrgrp_of_row_;  // row -> lr group or -1
  // U (off-diagonal), row-wise by step: rows (of the steps owning the columns) + values.
  std::vector<Index> u_row_start_, u_row_index_;
  std::vector<double> u_row_value_;
  // U column-wise by step: rows (pivot rows of earlier steps) + values.
  std::vector<Index> u_col_start_, u_col_index_;
  std::vector<double> u_col_value_;
  // row -> its step in the fresh factorization while that step is live and sparse (not in the dense
  // block, not replaced by a Forrest-Tomlin step), else -1. Node map of the hyper-sparse U solves.
  std::vector<Index> ustep_of_row_;
  // Sparse steps with a nonempty U column / U row, and those without but with a pivot other than 1
  // (ascending; the dense loops skip all other steps).
  std::vector<Index> ucol_steps_, ucol_div_steps_, urow_steps_, urow_div_steps_;
  // Node map of the hyper-sparse U search of the ftran: ustep_of_row_ without the sink steps (empty U column),
  // which have no edges: -2 for a live sink with a pivot other than 1 (divided after the search's loop, the only
  // work a sink needs), -1 for the other sinks and the rows that are no node of ustep_of_row_.
  std::vector<Index> ucol_gmap_;
  // Sink rows for the dense U loop, built by build_sinks() at the first dense ftran of a factorization (snk_built_)
  // when the sinks hold most of U's entries, at least 1.6 per sink row (snk_use_). Internal steps: the steps of
  // ucol_steps_, indexed by their place j there. Per internal step, the u_col_* positions of its entries in rows
  // of internal steps (uci_pos_[uci_start_[j]..uci_start_[j+1])), and the number of its entries in sink rows
  // (snk_cnt_). Per sink row with entries (snk_row_, by entry count 1, 2, 3, 4, more (snk_grp_), ascending
  // within a group), its entries (internal step j, value) by descending j: the order in which the column loop
  // applies them (snk_start_, snk_j_, snk_u_). snk_of_ucol_: u_col_* position -> its sink entry, or -1
  // (Forrest-Tomlin zeroes U entries in place: ft_update zeroes the copies too).
  mutable bool snk_built_ = false, snk_use_ = false;
  mutable long long snk_total_ = 0;
  mutable Index snk_grp_[6] = {};  // snk_row_ ranges of the rows with 1, 2, 3, 4 and more entries
  mutable std::vector<Index> uci_start_, uci_pos_, snk_cnt_, snk_row_, snk_start_, snk_j_, snk_of_ucol_;
  mutable std::vector<double> snk_u_;
  // The same entries by columns (internal step j's at snk_c_start_[j]..), in the column's order; snk_c_of_e_:
  // CSR entry -> its place here.
  mutable std::vector<Index> snk_c_start_, snk_c_row_, snk_c_of_e_;
  mutable std::vector<double> snk_c_u_;
  // Per kind of solve (site: in ftran_multi's call with k vectors, which of them take the joint dense solve
  // ((k - 1) * 8 + bit mask), or which one falls back from the hyper-sparse search (24 + (k - 1) * 3 + i)):
  // whether its last solve with sink rows applied too few sink entries for the sweep. The next solve of that kind
  // then runs the plain column loop, counting them (see ftran_dense_u). snk_paths_: solves by the sweep, the
  // column copy and the counting column loop (for tests).
  static constexpr int kSinkSites = 33;
  mutable bool snk_low_[kSinkSites] = {};
  mutable long long snk_paths_[3] = {};
  // Dense trailing block: steps [dense_begin_, dense_begin_ + dense_n_) factored
  // densely; column-major n x n with L multipliers below and U above the
  // diagonal (pivots in piv_val_). Their U rows hold no sparse entries; their U
  // columns hold only entries in rows of earlier (sparse) steps.
  Index dense_begin_ = 0, dense_n_ = 0;
  std::vector<double> dense_lu_;
  // Forrest-Tomlin updates. Replacing position p kills its step and appends a
  // new last step (same row, position p, pivot in piv_val_) whose U column
  // is kept column-wise only (rows of earlier steps); killed entries of the
  // original U are zeroed in place. Row etas R_k (ftran: v[r] -= sum mu_i v[i]
  // after L) eliminate the old U row of the killed step.
  std::vector<char> step_dead_;          // by step (original m, then appended)
  std::vector<Index> step_of_pos_;       // live step owning each position
  std::vector<Index> orig_step_of_row_;  // step of each row in the fresh factorization
  std::vector<Index> orig_step_of_pos_;
  std::vector<Index> ft_row_, ft_col_start_, ft_col_len_, ft_col_index_;
  std::vector<double> ft_col_value_;
  std::vector<Index> r_row_, r_start_{0}, r_index_;
  std::vector<double> r_value_;
  // eta_from_btran: the U stage's result y = U^-T e_r of the last btran(v, density, true) of position ueta_pos_
  // (row space, its nonzeros: ueta_index_/ueta_value_[0..ueta_count_)), or ueta_pos_ -1 (none, or the factor
  // changed since: every change resets it). ueta_path_: how the last keep found the nonzeros (0: not kept, the dense
  // loops ran; 1: the reach's list; 2: the bitmap's record).
  mutable Index ueta_pos_ = -1;
  mutable Index ueta_count_ = -1;
  mutable int ueta_path_ = 0;
  mutable long long ueta_paths_[3] = {};  // the unit btrans asked to keep, by ueta_path_ (tests)
  mutable long long ueta_dead_dense_ = 0;  // dead dense steps the bitmap's record left to their FT step (tests)
  mutable std::vector<Index> ueta_index_;
  mutable std::vector<double> ueta_value_;
  long long ueta_used_ = 0;
  // Last ftran's first rhs after L and R (row space): its nonzeros are spike_idx_ unless
  // spike_all_ (then any row may be nonzero).
  mutable std::vector<double> spike_;
  mutable std::vector<Index> spike_idx_;
  mutable bool spike_all_ = true;
  mutable bool spike_ok_ = false;
  bool ft_off_ = false;  // a product-form eta exists: no more FT updates
  bool ft_unstable_ = false;
  // Product-form etas (applied after all FT updates), row-indexed.
  std::vector<Index> eta_pos_, eta_start_{0}, eta_index_;
  std::vector<double> eta_pivot_, eta_value_;
  double factor_work_ = 0.0, eta_work_ = 0.0;
  bool aborted_ = false, over_storage_ = false;
  long long storage_peak_ = 0;
  long long row_index_work_ = 0;
};

}  // namespace milp
