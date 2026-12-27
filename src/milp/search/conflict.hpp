#pragma once
// Conflict analysis by dual proofs (Witzig, Berthold, Heinz): when a node LP
// is infeasible or exceeds the cutoff, the LP multipliers that prove it are
// aggregated into one constraint over the problem rows (and globally valid
// cut rows). The constraint is valid for every solution better than the
// cutoff, so it is stored in a conflict pool and propagated at other nodes,
// pruning subtrees that fail for the same reason without an LP solve.

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/trail.hpp"

namespace milp {

// A conflict constraint sum_k val[k] * x[idx[k]] <= rhs (indices sorted), or,
// if `upper` is nonempty, a clause over integer bound literals: not all of
// (upper[k] ? x[idx[k]] <= val[k] : x[idx[k]] >= val[k]) hold (rhs unused).
struct Conflict {
  std::vector<Index> idx;
  std::vector<double> val;
  std::vector<char> upper;
  double rhs = 0.0;
  double cutoff = kInf;  // objective cutoff it relies on (kInf: none)
  int owner = -1;        // worker that found it
  bool sb_closed = false;  // MILP_SB_PROOF: learned at a child strong branching had closed (a count)
  bool replayed = false;   // MILP_CONFLICT_REPLAY: a clause shortened after the analysis (a count)
  bool is_clause() const { return !upper.empty(); }
  // Whether point x violates it (by more than tol in the linear case).
  bool violated_by(const std::vector<double>& x, double tol = 1e-6) const;
};

struct ConflictOptions {
  Index max_nnz = 1 << 30;
  bool relax_ints = false;      // replace all variables at their global bound (sparsest proof)
  double min_violation = 1e-6;  // the proof must exceed the rhs by this (relative) amount
  // T-0185 (on by default; MILP_CONFLICT_FREEDROP=0 in the search turns it off): a tiny term (|g_j| <= 1e-11
  // max|g|) on a column whose bound relevant for the proof is infinite globally is dropped only when it is a
  // cancellation residue, |g_j| <= 1e-13 times the sum of its summands' magnitudes (lambda |c_j| + sum_i
  // |mu_i a_ij|); otherwise it is kept, and clean_cut keeps it or rejects the proof. Off: every such term is
  // dropped, which is invalid when g_j is a real reduced cost and the column takes large values (T-0181: search
  // fuzz conflict 1780003 #11382).
  bool free_drop_residue = true;
  int* free_kept = nullptr;  // if set (with free_drop_residue): incremented by the number of such terms kept
};

// Derives a conflict from multipliers mu of the rows of `lp` (all rows,
// including cut rows, must be valid for the solutions of interest) and an
// objective weight lambda >= 0 (with the objective bound c^T x <= cutoff):
//
//   (lambda c + sum_i mu_i a_i) x <= lambda cutoff + sum_i (mu_i > 0 ? mu_i row_ub_i : mu_i row_lb_i).
//
// Continuous variables whose local bound in `lp` equals their global bound are
// replaced by that bound; the result is cleaned like a cut against the global
// bounds [glb, gub]. Returns false unless the constraint is infeasible under the
// local column bounds of `lp` (i.e. it really proves the node can be pruned).
bool derive_conflict(const DualSimplex& lp, const std::vector<double>& mu, double lambda, const std::vector<double>& cost,
                     double cutoff, const std::vector<char>& is_int, const std::vector<double>& glb,
                     const std::vector<double>& gub, const ConflictOptions& opt, Conflict& out);

// Proof for an infeasible LP from its Farkas multipliers (tries both signs).
bool infeasibility_conflict(const DualSimplex& lp, const std::vector<double>& y, const std::vector<double>& cost,
                            const std::vector<char>& is_int, const std::vector<double>& glb,
                            const std::vector<double>& gub, const ConflictOptions& opt, Conflict& out);

// Activity-based propagation of a single conflict over bounds [lb, ub]:
// tightens integer bounds in place (appending tightened columns to `tightened`
// if given) and returns false if the conflict is infeasible.
bool propagate_conflict(const Conflict& c, const std::vector<char>& is_int, std::vector<double>& lb,
                        std::vector<double>& ub, std::vector<Index>* tightened, bool* changed,
                        BoundTrail* trail = nullptr,
                        double idle_room = kInf);

struct ConflictReplay;

// Conflict analysis of a node proved infeasible by domain propagation (the
// failure recorded in `trail`): walks the implication graph (reasons: rows of
// `rows` with sides [row_lb, row_ub], and conflicts) backwards and appends to
// `out` up to max_clauses clauses "not all of these bounds": the first-UIP
// cut of the deepest decision level, then those of the next lower levels.
// Bounds are relaxed towards the global bounds [glb, gub] as far as the
// reasons allow. Clauses with a literal on a continuous column or more than
// max_lits literals are skipped (first_only: the analysis then ends instead of going on to the lower levels).
// minimize: the first clause is minimized (literals implied by its other literals are dropped). stats (two
// counters, or null): the entries read and the number of dropped literals are added to stats[0] and [1].
// replay: the first clause appended is replaced by a shorter one where replay_clause (conflict_replay.hpp) gives one;
// the other clauses and the number of clauses are the same without it.
// Returns the number of clauses appended.
int analyze_propagation_conflict(const BoundTrail& trail, const SparseMatrix& rows, const std::vector<double>& row_lb,
                                 const std::vector<double>& row_ub, const std::vector<char>& is_int,
                                 const std::vector<double>& glb, const std::vector<double>& gub, Index max_lits,
                                 int max_clauses, std::vector<Conflict>& out, bool first_only = false,
                                 long long* stats = nullptr, bool minimize = false, ConflictReplay* replay = nullptr);

// Per-worker pool of conflicts with column occurrence lists for propagation.
// Bounded size: conflicts that have not propagated anything for the longest
// time are dropped first.
class ConflictPool {
 public:
  // layout (T-0388, MILP_CONF_ARENA; -1 reads that variable, default 1 since T-0406): where propagation reads a conflict from.
  // 0: the Conflict's own vectors (each visit touches the pool entry, the shared Conflict object and two or three
  // heap blocks); 1: one record per conflict in a contiguous arena of the pool (header, values, columns), with the
  // clause watches' keys in a dense array, compacted when the pool shrinks; 2: 1, run beside a pool of layout 0 on
  // copies of the bounds at every propagate() and compared with it (aborts on the first difference; a check).
  // The layouts give the same bounds, work and hits bit for bit.
  ConflictPool(Index num_cols, size_t capacity, int layout = -1);

  void add(std::shared_ptr<const Conflict> c, long long now);
  // Propagates the conflicts that contain a seed column (and, transitively,
  // columns they tighten). Returns false if some conflict is infeasible.
  // Columns whose bounds equal the global bounds [glb, gub] do not trigger propagation.
  bool propagate(const std::vector<char>& is_int, const std::vector<double>& glb, const std::vector<double>& gub,
                 std::vector<double>& lb, std::vector<double>& ub, const std::vector<Index>& seeds,
                 std::vector<Index>& tightened, long long now, BoundTrail* trail = nullptr);
  size_t size() const { return alive_; }
  void set_capacity(size_t capacity) {  // from the next add() on
    capacity_ = capacity;
    if (shadow_) shadow_->capacity_ = capacity;
  }
  long long work_limit = 0;         // linear conflicts: nonzeros touched per call (0 = 2e5, < 0: skip them)
  long long clause_work_limit = 0;  // clauses: literals touched per call (0 = 2e5, < 0: skip them)
  long long last_work() const { return last_work_; }
  long long last_clause_work() const { return last_clause_work_; }
  long long last_clause_hits() const { return last_clause_hits_; }  // bounds implied / failures by clauses
  long long last_hits() const { return last_hits_; }  // conflicts (linear and clauses) that tightened or failed
  long long last_closed_hits() const { return last_closed_hits_; }  // of last_hits(), those with sb_closed
  long long last_replayed_hits() const { return last_replayed_hits_; }  // of last_hits(), those with replayed
  const Conflict* culprit() const { return culprit_; }  // conflict that failed in the last propagate()
  int layout() const { return layout_; }

 private:
  struct Entry {
    std::shared_ptr<const Conflict> c;
    long long last_used = 0;
    int w0 = 0, w1 = 0;        // clauses: positions of the watched literals (layout 0)
    Index wk0 = -1, wk1 = -1;  // and their bound keys 2 * column + (literal is x <= v) (layout 0)
    double idle_room = -1.0;   // linear: the slack from which nothing can be tightened (-1: not computed yet; layout 0)
  };
  // Layout 1: where entry id's record starts in arena_ (in 8-byte cells), its number of literals or terms, and
  // whether it is a clause. Record: a linear conflict's rhs and idle_room (8 bytes each), or a clause's watched
  // positions w0 and w1 (4 bytes each); then the n values (8 bytes each); then the n columns, for a clause the
  // keys 2 * column + (literal is x <= v) (4 bytes each). Cells are read and written with memcpy.
  struct Slot {
    size_t off = 0;
    int n = 0;
    int clause = 0;
  };
  template <bool kArena>
  bool propagate_impl(const std::vector<char>& is_int, const std::vector<double>& glb, const std::vector<double>& gub,
                      std::vector<double>& lb, std::vector<double>& ub, const std::vector<Index>& seeds,
                      std::vector<Index>& tightened, long long now, BoundTrail* trail);
  void shrink();
  void add_occ(Index id);
  void put_record(Index id);
  bool watches(const Entry& e, Index j, int bit) const;
  bool propagate_watched(Index id, std::vector<double>& lb, std::vector<double>& ub, std::vector<Index>& tightened,
                         bool& changed, BoundTrail* trail, long long& work);
  int layout_ = 0;
  std::vector<Entry> entries_;  // null c: removed
  std::vector<Slot> slot_;                // layout 1: per entry
  std::vector<std::array<Index, 2>> wk_;  // layout 1: per entry, the clause watches' keys (Entry::wk0, wk1)
  std::vector<uint64_t> arena_;           // layout 1: the records
  std::unique_ptr<ConflictPool> shadow_;  // layout 2: the pool of layout 0 it is compared with
  // Linear conflicts: at 2 * column the entries triggered by its lower bound, at 2 * column + 1 by its upper.
  std::vector<std::vector<Index>> occ_;
  std::vector<std::vector<Index>> wocc_;  // clause watches, per column: 2 * entry + (literal is x <= v)
  std::vector<char> queued_;
  std::vector<Index> queue_;
  size_t capacity_ = 0, alive_ = 0;
  long long last_work_ = 0, last_clause_work_ = 0, last_clause_hits_ = 0, last_hits_ = 0, last_closed_hits_ = 0;
  long long last_replayed_hits_ = 0;
  const Conflict* culprit_ = nullptr;
};

}  // namespace milp
