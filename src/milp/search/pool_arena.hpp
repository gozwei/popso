#pragma once
// MILP_POOL_ARENA=1 (T-0389): the scan copy of a worker's view of the node cut pool, the rows of its cuts in
// one CSR arena by pool id.
//
// Search::pool_separate evaluates every pooled cut that is neither in the LP nor deleted against the LP point
// at every separation round. In the worker's view (a shared Cut per id) a cut's row is three heap blocks: the
// Cut object, its idx vector and its val vector, wherever the separator allocated them. T-0236 put the scan at
// 7.5% of L2 misses (timtab1 38%, gap_large_1 19%) for 3-4% of cycles; T-0389 counted 4.5-12.4 cache lines
// per scanned cut (timtab1 4.54 at 6.5 entries a cut), 1.3-3.7 times what the entries take, in heap order.
//
// Here the rows lie in id order in two arrays (column indices, values), so a round reads them as sequential
// streams; rhs and the tableau flag are dense by id. A deleted cut is killed when the scan first meets it
// (its entries become garbage, never read again); the arena compacts in place, keeping the id order, when the
// garbage outweighs the live entries. row_activity sums in the order of Cut::activity, with the same
// expression, so activities are bit-identical (MILP_POOL_ARENA=2 checks that on every scanned cut).

#include <cstddef>
#include <vector>

#include "milp/core/types.hpp"
#include "milp/cuts/cut.hpp"

namespace milp {

// sum_k val[k] * x[idx[k]] in the order and form of Cut::activity.
inline double row_activity(const Index* idx, const double* val, size_t n, const double* x) {
  double s = 0.0;
  for (size_t k = 0; k < n; ++k) s += val[k] * x[idx[k]];
  return s;
}

class PoolArena {
 public:
  struct Row {
    const Index* idx;
    const double* val;
    size_t n;
    double rhs;
  };

  size_t size() const { return rhs_.size(); }
  size_t entries() const { return idx_.size(); }  // stored entries, garbage included
  size_t garbage() const { return garbage_; }

  // Appends the next id (size()): the cut's row, or an empty killed one for a deleted cut (nullptr).
  void append(const Cut* c) {
    if (c) {
      idx_.insert(idx_.end(), c->idx.begin(), c->idx.end());
      val_.insert(val_.end(), c->val.begin(), c->val.end());
    }
    start_.push_back(idx_.size());
    rhs_.push_back(c ? c->rhs : 0.0);
    tab_.push_back(c && c->origin && c->origin[0] == 't' ? 1 : 0);
    dead_.push_back(c ? 0 : 1);
  }

  // The cut was deleted from the pool: its entries are garbage from now on. Repeats do nothing.
  void kill(size_t id) {
    if (dead_[id]) return;
    dead_[id] = 1;
    garbage_ += start_[id + 1] - start_[id];
  }

  bool dead(size_t id) const { return dead_[id] != 0; }
  bool tableau(size_t id) const { return tab_[id] != 0; }  // a tableau cut ("tmir", "tcover")
  size_t len(size_t id) const { return start_[id + 1] - start_[id]; }
  Row row(size_t id) const {
    const size_t s = start_[id];
    return Row{idx_.data() + s, val_.data() + s, start_[id + 1] - s, rhs_[id]};
  }

  // Compacts when the garbage is more than the live entries (and at least kMinGarbage): the live rows move
  // down in id order, killed ids keep empty rows. Returns whether it did.
  bool maybe_compact() {
    if (garbage_ < kMinGarbage || garbage_ <= idx_.size() - garbage_) return false;
    size_t to = 0;
    for (size_t id = 0; id < rhs_.size(); ++id) {
      const size_t from = start_[id], end = start_[id + 1];
      start_[id] = to;
      if (dead_[id]) continue;
      for (size_t k = from; k < end; ++k, ++to) {
        idx_[to] = idx_[k];
        val_[to] = val_[k];
      }
    }
    start_[rhs_.size()] = to;
    idx_.resize(to);
    val_.resize(to);
    garbage_ = 0;
    return true;
  }

  static constexpr size_t kMinGarbage = 4096;

 private:
  std::vector<size_t> start_{0};  // per id + 1: the row's first entry
  std::vector<Index> idx_;
  std::vector<double> val_;
  std::vector<double> rhs_;
  std::vector<char> tab_, dead_;
  size_t garbage_ = 0;  // entries of killed rows
};

}  // namespace milp
