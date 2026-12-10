#pragma once
// Probing implications for node propagation (MILP_IMPL_PROP, off by default; T-0264 counted them, T-0322 applies
// them). Each 0-1 literal x_j = v of the model is probed once before the tree: the row propagator runs to its
// fixpoint from the global bounds with x_j = v, and a bound it gives another column is kept only where no single
// row gives it in one step from x_j = v alone (the node's own row propagation finds those). The contrapositives
// between binaries of the kept implications are added. A literal whose probe fails is infeasible: x_j = 1 - v
// globally. The search applies the stored bounds of a binary once it is fixed at a node (search/branch_and_bound).
//
// The implications hold for every point within the bounds the store was built from (the global bounds at the
// start of the tree, which may rest on the cutoff of that time through reduced-cost fixing), so for every point
// the search still has to find.

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "milp/core/sparse.hpp"
#include "milp/search/mip_problem.hpp"

namespace milp {

struct ImplStoreOptions {
  long long work_limit = 0;      // matrix entries visited in all (probes, one-step tests, contrapositives)
  size_t max_entries = 0;        // the store's size cap (16 bytes an entry); the build stops there
  bool keep_continuous = false;  // also keep bounds on continuous columns (else integer columns only)
};

struct ImplStore {
  struct Entry {
    Index col;
    bool upper;  // col <= bound (else col >= bound)
    double bound;
  };
  // The binary columns (0-1 integers not fixed in the bounds the store was built from) and, per column, its
  // position among them (-1: not a store binary).
  std::vector<Index> bins;
  std::vector<Index> bin_of;
  // Literal L = 2 b + v (x_{bins[b]} = v): its entries are e[start[L] .. start[L + 1]).
  std::vector<size_t> start;
  std::vector<Entry> e;
  std::vector<size_t> infeasible_lits;  // literals whose probe failed (the binary takes the other value)
  // Statistics.
  long long literals = 0, probed = 0;  // literals in all, probed within the limits
  long long raw = 0;            // implied bounds found by the probes (other columns, tighter than the global ones)
  long long direct = 0;         // of those, given by one row in one step (not kept)
  long long dropped_cont = 0;   // of those, on continuous columns and not kept (keep_continuous off)
  long long kept_probe = 0;     // kept from the probes
  long long kept_contra = 0;    // kept contrapositives (binary to binary)
  long long kept_bin = 0, kept_int = 0, kept_cont = 0;  // kept entries by target column type
  long long work = 0;
  bool truncated_work = false, truncated_size = false;  // the work limit or the size cap ended the build
  double seconds = 0.0;

  size_t size() const { return e.size(); }
  size_t bytes() const {
    return start.capacity() * sizeof(size_t) + e.capacity() * sizeof(Entry) +
           (bins.capacity() + bin_of.capacity()) * sizeof(Index) + infeasible_lits.capacity() * sizeof(size_t);
  }
  // Entries of x_j = v for a store binary j (bin_of[j] >= 0).
  const Entry* begin(Index j, int v) const { return e.data() + start[2 * static_cast<size_t>(bin_of[j]) + v]; }
  const Entry* end(Index j, int v) const { return e.data() + start[2 * static_cast<size_t>(bin_of[j]) + v + 1]; }
};

// Built from the bounds lb / ub on the rows `rows` (the CSR form of p.A, as DomainPropagator::shared_rows gives
// it; an objective row past p.num_rows() is not used). stop: polled between probes (the solve's time limit), may
// be empty.
ImplStore build_impl_store(const MipProblem& p, std::shared_ptr<const SparseMatrix> rows, const std::vector<double>& lb,
                           const std::vector<double>& ub, const ImplStoreOptions& opt,
                           const std::function<bool()>& stop);

}  // namespace milp
