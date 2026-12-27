#include "milp/lp/lu.hpp"
#include "milp/core/heap_count.hpp"

#include "milp/core/interrupt.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/once_switch.hpp"
#include "milp/lp/lp_trace.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <utility>

namespace milp {

namespace {

// Debug and sanitizer builds (T-0640): a vector solved with, or a column put into, a factor of another dimension (an LP
// whose rows changed since its factorization). Elsewhere no test.
#if !defined(NDEBUG) || defined(__SANITIZE_ADDRESS__)
#define MILP_LU_CHECK_DIM 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(undefined_behavior_sanitizer)
#define MILP_LU_CHECK_DIM 1
#endif
#endif
inline void check_dim([[maybe_unused]] size_t size, [[maybe_unused]] Index m, [[maybe_unused]] const char* what) {
#ifdef MILP_LU_CHECK_DIM
  if (size == static_cast<size_t>(m)) return;
  std::fprintf(stderr, "LuFactor::%s: a vector of %zu entries, a factor of %lld rows\n", what, size,
               static_cast<long long>(m));
  std::abort();
#endif
}

// Doubly linked lists of items bucketed by their (nonzero) count.
class CountBuckets {
 public:
  // Only items inserted since init() may be removed or moved (insert() sets all their fields).
  void init(Index n) {
    head_.assign(n + 2, -1);
    next_.resize(n);
    prev_.resize(n);
    count_.resize(n);
  }
  void insert(Index i, Index c) {
    count_[i] = c;
    prev_[i] = -1;
    next_[i] = head_[c];
    if (head_[c] >= 0) prev_[head_[c]] = i;
    head_[c] = i;
  }
  void remove(Index i) {
    Index c = count_[i];
    if (c < 0) return;
    if (prev_[i] >= 0) next_[prev_[i]] = next_[i]; else head_[c] = next_[i];
    if (next_[i] >= 0) prev_[next_[i]] = prev_[i];
    count_[i] = -1;
  }
  void move(Index i, Index c) {
    if (count_[i] == c) return;
    remove(i);
    insert(i, c);
  }
  Index head(Index c) const { return head_[c]; }
  Index next(Index i) const { return next_[i]; }

 private:
  heap::scratch_vector<Index> head_, next_, prev_, count_;  // thread_local (FactorWork): past the counted heap
};

constexpr int kSearch = 4;  // Markowitz search: candidate rows+columns examined per pivot

// Work one update adds to every later iteration's solves, per update nonzero (wants_refactor: refactorize
// once the accumulated extra work passes the factorization's). 4 assumes four solves per iteration that
// each pass over all update entries. MILP_LU_ETA_WORK (experiment): another factor.
double eta_work_factor() {
  static const double f = [] {
    const char* s = std::getenv("MILP_LU_ETA_WORK");
    return s && *s ? std::atof(s) : 4.0;
  }();
  return f;
}

bool lu_stats_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("MILP_LU_STATS");
    return s && *s && *s != '0';
  }();
  return on;
}

// Dot products with independent partial sums (FP reductions are not vectorized
// or reordered by the compiler otherwise, leaving a latency-bound chain).
double dot(const double* a, const double* b, Index n) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  Index i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  for (; i < n; ++i) s0 += a[i] * b[i];
  return (s0 + s1) + (s2 + s3);
}

double dot_gather(const double* val, const Index* idx, const double* v, Index n) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  Index i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += val[i] * v[idx[i]];
    s1 += val[i + 1] * v[idx[i + 1]];
    s2 += val[i + 2] * v[idx[i + 2]];
    s3 += val[i + 3] * v[idx[i + 3]];
  }
  for (; i < n; ++i) s0 += val[i] * v[idx[i]];
  return (s0 + s1) + (s2 + s3);
}

double now_seconds() {
  return std::chrono::duration<double>(clock_now().time_since_epoch()).count();
}

// Process-wide totals, printed at exit with MILP_LU_STATS=1.
struct LuTotals {
  std::atomic<long long> factors{0}, updates{0}, factor_us{0};
  std::atomic<long long> pf_dense{0}, pf_other{0}, pf_updates{0}, pf_entries{0}, ft_updates{0}, ft_spike{0}, ft_eta{0},
      ft_in_dense{0}, dense_factors{0};
  // Symbolic passes of the hypersparse solves per stage (L ftran, U ftran, U btran, L btran): calls, calls
  // that stayed below the limit, rows at the start, rows at the end, rows with edges, edges of those.
  std::atomic<long long> rc[4]{}, rok[4]{}, rin[4]{}, rout[4]{}, rord[4]{}, redge[4]{};
  ~LuTotals() {
    if (!lu_stats_enabled() || factors == 0) return;
    for (int k = 0; k < 4; ++k) {
      if (rc[k] == 0) continue;
      static const char* nm[4] = {"L ftran", "U ftran", "U btran", "L btran"};
      const double n = static_cast<double>(std::max<long long>(1, rok[k].load()));
      std::fprintf(stderr, "[lu] reach %s: %lld calls, %lld below the limit; per such call %.1f rows in, %.1f out, "
                   "%.1f with edges, %.1f edges\n", nm[k], rc[k].load(), rok[k].load(), rin[k] / n, rout[k] / n,
                   rord[k] / n, redge[k] / n);
    }
    std::fprintf(stderr, "[lu] total: %lld factorizations, %.3f s (avg %.2f ms), %lld updates\n", factors.load(),
                 factor_us * 1e-6, factor_us * 1e-3 / factors, updates.load());
    std::fprintf(stderr,
                 "[lu] fallbacks to product form: %lld at a dense-block position, %lld other; %lld product-form "
                 "updates (%lld entries) against %lld Forrest-Tomlin (%lld spike + %lld row eta entries, %lld of "
                 "them at dense-block positions); factorizations with a dense block %lld\n",
                 pf_dense.load(), pf_other.load(), pf_updates.load(), pf_entries.load(), ft_updates.load(),
                 ft_spike.load(), ft_eta.load(), ft_in_dense.load(), dense_factors.load());
  }
};
LuTotals g_totals;

// Allocator whose value-less construct() leaves the element uninitialized: resize() of the kernel's slot arrays
// then does not clear the new places (each is written before it is read). Past the counted heap: the kernel is
// thread_local scratch (FactorWork; core/heap_count.hpp).
template <class T>
struct NoInitAlloc : heap::Uncounted<T> {
  NoInitAlloc() = default;
  template <class U>
  NoInitAlloc(const NoInitAlloc<U>&) noexcept {}
  template <class U>
  void construct(U* p) noexcept {
    ::new (static_cast<void*>(p)) U;
  }
  template <class U, class... A>
  void construct(U* p, A&&... a) {
    ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
  }
};
using SlotIdx = std::vector<Index, NoInitAlloc<Index>>;
using SlotVal = std::vector<double, NoInitAlloc<double>>;

// Active kernel submatrix: rows hold (column, value) pairs, columns hold row
// indices only. Each row/column owns a slot range [beg, beg+cap) in a shared
// array; a list that outgrows its slot is moved to the end of the array, and
// the array is compacted when too much space is wasted.
struct Kernel {
  heap::scratch_vector<Index> rbeg, rlen, rcap;
  SlotIdx ridx;
  SlotVal rval;
  heap::scratch_vector<double> rmax;  // rmax < 0: row maximum unknown
  heap::scratch_vector<Index> cbeg, clen, ccap;
  SlotIdx cidx;
  Index rwaste = 0, cwaste = 0;
  Index row_packs = 0, col_packs = 0;  // compactions (statistics)
  // The kernel's rows and columns (ascending; the per-row and per-column fields are set for these only, a
  // pivoted one has capacity 0).
  heap::scratch_vector<Index> rows, cols;
  Index nrows = 0, ncols = 0;

  // The slots of the row arrays once reserve_row(i, need) has moved row i (rcap[i] < need).
  size_t row_slots_after(Index need) const {
    const size_t now = ridx.size(), waste = static_cast<size_t>(rwaste);
    return (rwaste > static_cast<Index>(now) / 2 ? now - waste : now) + static_cast<size_t>(need + need / 2 + 4);
  }
  void reserve_row(Index i, Index need) {
    if (rcap[i] >= need) return;
    if (rwaste > static_cast<Index>(ridx.size()) / 2) compact_rows();
    const Index cap = need + need / 2 + 4, nb = static_cast<Index>(ridx.size());
    ridx.resize(nb + cap);
    rval.resize(nb + cap);
    std::copy_n(ridx.begin() + rbeg[i], rlen[i], ridx.begin() + nb);
    std::copy_n(rval.begin() + rbeg[i], rlen[i], rval.begin() + nb);
    rwaste += rcap[i];
    rbeg[i] = nb;
    rcap[i] = cap;
  }
  void reserve_col(Index j, Index need) {
    if (ccap[j] >= need) return;
    if (cwaste > static_cast<Index>(cidx.size()) / 2) compact_cols();
    const Index cap = need + need / 2 + 4, nb = static_cast<Index>(cidx.size());
    cidx.resize(nb + cap);
    std::copy_n(cidx.begin() + cbeg[j], clen[j], cidx.begin() + nb);
    cwaste += ccap[j];
    cbeg[j] = nb;
    ccap[j] = cap;
  }
  void compact_rows() {
    SlotIdx ni;
    SlotVal nv;
    ni.reserve(ridx.size() - rwaste);
    nv.reserve(ridx.size() - rwaste);
    for (Index a = 0; a < nrows; ++a) {
      const Index i = rows[a];
      if (rcap[i] == 0) continue;
      const Index nb = static_cast<Index>(ni.size());
      ni.insert(ni.end(), ridx.begin() + rbeg[i], ridx.begin() + rbeg[i] + rcap[i]);
      nv.insert(nv.end(), rval.begin() + rbeg[i], rval.begin() + rbeg[i] + rcap[i]);
      rbeg[i] = nb;
    }
    ridx.swap(ni);
    rval.swap(nv);
    rwaste = 0;
    ++row_packs;
  }
  void compact_cols() {
    SlotIdx ni;
    ni.reserve(cidx.size() - cwaste);
    for (Index a = 0; a < ncols; ++a) {
      const Index j = cols[a];
      if (ccap[j] == 0) continue;
      const Index nb = static_cast<Index>(ni.size());
      ni.insert(ni.end(), cidx.begin() + cbeg[j], cidx.begin() + cbeg[j] + ccap[j]);
      cbeg[j] = nb;
    }
    cidx.swap(ni);
    cwaste = 0;
    ++col_packs;
  }
  Index find_in_row(Index i, Index c) const {
    for (Index k = rbeg[i], e = rbeg[i] + rlen[i]; k < e; ++k)
      if (ridx[k] == c) return k;
    return -1;
  }

  // MILP_RANGE_REPAIR_STOP: find_in_row for the pivot search, which asks a row for many of its columns. A kernel row
  // that holds nearly all columns is updated by nearly every pivot, which clears the reject marks of all its columns
  // (creject): the next search asks for them again, a scan of that row each. neos-5018451-chiese's root (T-1200):
  // 1.1e10 slots read in the factorization of a kernel of 20905 nonzeros, whose elimination touches 1.7e7.
  // A row of kIndexMin entries or more whose scans since it last changed have read as many slots as it holds gets an
  // index: the offset of each column's entry. An offset is a hint, tested against the row (a stale one costs a scan),
  // so the answer is find_in_row's, whatever changed since. At most kIndexRows rows have one at a time.
  static constexpr Index kIndexMin = 64;
  static constexpr int kIndexRows = 8;
  bool indexing = false;
  heap::scratch_vector<signed char> ix_of;  // the row's index, -1: none
  heap::scratch_vector<Index> ix_debt;      // the slots its scans read since it last changed
  heap::scratch_vector<Index> ix_pos[kIndexRows];
  Index ix_row[kIndexRows];
  int ix_next = 0;
  Index ix_built = 0;      // indexes built
  long long ix_slots = 0;  // slots read by the scans and written by the indexes

  void start_index(Index m, bool on) {
    indexing = on;
    ix_built = 0;
    ix_slots = 0;
    if (!on) return;
    ix_of.assign(m, -1);
    ix_debt.assign(m, 0);
    std::fill_n(ix_row, kIndexRows, -1);
    ix_next = 0;
  }
  Index find(Index i, Index c) {
    if (!indexing || rlen[i] < kIndexMin) return find_in_row(i, c);
    if (ix_of[i] < 0 && ix_debt[i] >= rlen[i]) build_index(i);
    const Index b = rbeg[i];
    if (ix_of[i] >= 0) {
      Index& at = ix_pos[static_cast<size_t>(ix_of[i])][c];
      if (at < rlen[i] && ridx[b + at] == c) return b + at;
      const Index k = find_in_row(i, c);
      ix_slots += k - b + 1;
      at = k - b;
      return k;
    }
    const Index k = find_in_row(i, c);
    ix_slots += k - b + 1;
    ix_debt[i] += k - b + 1;
    return k;
  }
  void build_index(Index i) {
    const int s = ix_next;
    ix_next = (s + 1) % kIndexRows;
    if (ix_row[s] >= 0) ix_of[ix_row[s]] = -1, ix_debt[ix_row[s]] = 0;
    ix_row[s] = i;
    ix_of[i] = static_cast<signed char>(s);
    if (ix_pos[s].size() < ix_of.size()) ix_pos[s].resize(ix_of.size());
    index_entries(i, 0);
    ++ix_built;
  }
  // The offsets of row i's entries from offset `from` on.
  void index_entries(Index i, Index from) {
    Index* const pos = ix_pos[static_cast<size_t>(ix_of[i])].data();
    const Index* const c = ridx.data() + rbeg[i];
    for (Index k = from; k < rlen[i]; ++k) pos[c[k]] = k;
    ix_slots += rlen[i] - from;
  }
  // Row i after a pivot: the entry at offset `moved` came from its end, those from offset `from` on are new.
  void row_changed(Index i, Index moved, Index from) {
    if (!indexing) return;
    ix_debt[i] = 0;
    if (ix_of[i] < 0) return;
    if (moved < rlen[i]) ix_pos[static_cast<size_t>(ix_of[i])][ridx[rbeg[i] + moved]] = moved;
    index_entries(i, from);
  }
  // Row i left the kernel: its index is free.
  void row_left(Index i) {
    if (!indexing || ix_of[i] < 0) return;
    ix_row[static_cast<size_t>(ix_of[i])] = -1;
    ix_next = ix_of[i];
    ix_of[i] = -1;
  }
  void remove_from_col(Index j, Index i) {
    Index* p = cidx.data() + cbeg[j];
    const Index n = clen[j];
    for (Index k = 0; k < n; ++k) {
      if (p[k] == i) {
        p[k] = p[n - 1];
        --clen[j];
        return;
      }
    }
  }
  double row_max(Index i) {
    if (rmax[i] < 0.0) {
      double mx = 0.0;
      for (Index k = rbeg[i], e = rbeg[i] + rlen[i]; k < e; ++k) mx = std::max(mx, std::abs(rval[k]));
      rmax[i] = mx;
    }
    return rmax[i];
  }
};

// Column state of the triangular phase: active entries (rows not pivoted), and the XOR of their rows and of
// their positions in the row-wise copy (with one active entry left, its row and position).
struct ColState {
  Index cnt, xrow, xpos, pad;
};
// Per-thread scratch of factorize()/finish(): node LPs refactor small bases very
// often, so the buffers are reused instead of reallocated.
struct FactorWork {
  // thread_local: past the counted heap (core/heap_count.hpp)
  heap::scratch_vector<ColState> cst;
  heap::scratch_vector<Index> cs, ci, rs, ri, rcnt, queue, pidx, seen, prj, colc;
  heap::scratch_vector<double> cv, rv, prv;
  heap::scratch_vector<char> row_done, col_done, creject;
  heap::scratch_vector<Index> cnt, grp_pos, gsteps, stl;
  heap::scratch_vector<Index> drow, dcol, dcmap;  // dense phase
  heap::scratch_vector<double> dmat;
  heap::scratch_vector<size_t> dprow, drank, dact;
  Kernel K;
  CountBuckets rbuck, cbuck;
};
FactorWork& factor_work() {
  thread_local FactorWork w;
  return w;
}

}  // namespace

Index LuFactor::factorize(Index m, const std::vector<Index>& start, const std::vector<Index>& index,
                          const std::vector<double>& value, std::vector<std::pair<Index, Index>>* replaced) {
  aborted_ = over_storage_ = false;
  storage_peak_ = 0;
  row_index_work_ = 0;
  ueta_pos_ = -1;
  const double t0 = lu_stats_enabled() ? now_seconds() : 0.0;
  m_ = m0_ = m;
  border_steps_ = edits_ = 0;
  drop_reach_forests();
  // A factorization has m steps: the pivots and the U row starts are written in place (step counter nst),
  // without clearing first. The triangular phase also writes its U and L entries in place, into the arrays
  // as they were left (their size serves as the room; sized to the entries written at the end of the phase).
  piv_row_.resize(m);
  piv_col_.resize(m);
  piv_val_.resize(m);
  u_row_start_.resize(m + 1);
  u_row_start_[0] = 0;
  Index nst = 0;
  l_step_.clear();
  dense_begin_ = dense_n_ = 0;
  dense_lu_.clear();
  l_start_.assign(1, 0);
  eta_pos_.clear();
  eta_start_.assign(1, 0);
  eta_index_.clear();
  eta_value_.clear();
  eta_pivot_.clear();
  ft_row_.clear();
  ft_col_start_.clear();
  ft_col_len_.clear();
  ft_col_index_.clear();
  ft_col_value_.clear();
  r_row_.clear();
  r_start_.assign(1, 0);
  r_index_.clear();
  r_value_.clear();
  spike_ok_ = ft_off_ = ft_unstable_ = false;
  spike_all_ = false;  // spike_ is zeroed in finish()
  spike_idx_.clear();
  if (replaced) replaced->clear();

  // Column-wise and row-wise copies of B without explicit zeros.
  FactorWork& W = factor_work();
  auto &rs = W.rs, &ri = W.ri;
  auto& rv = W.rv;
  // Row counts go to rs[i + 2]: after the prefix sum rs[i + 1] is row i's first position and serves as its fill
  // pointer, so after the scatter rs[0..m] are the row starts.
  rs.assign(m + 2, 0);
  // The caller's arrays serve as the column-wise copy unless they hold an explicit zero (then a copy
  // without the zeros is made, as before; one pass less over the basis in the usual case).
  const Index* cs = start.data();
  const Index* ci = index.data();
  const double* cv = value.data();
  bool zeros = start[0] != 0;
  for (Index p = start[0], e = start[m]; p < e; ++p) {
    zeros = zeros || value[p] == 0.0;
    ++rs[index[p] + 2];
  }
  if (zeros) {
    W.cs.assign(m + 1, 0);
    rs.assign(m + 2, 0);
    W.ci.clear();
    W.cv.clear();
    for (Index c = 0; c < m; ++c) {
      for (Index p = start[c]; p < start[c + 1]; ++p) {
        if (value[p] == 0.0) continue;
        W.ci.push_back(index[p]);
        W.cv.push_back(value[p]);
        ++rs[index[p] + 2];
      }
      W.cs[c + 1] = static_cast<Index>(W.ci.size());
    }
    cs = W.cs.data(), ci = W.ci.data(), cv = W.cv.data();
  }
  const Index basis_nnz = cs[m];
  double work = 4.0 * basis_nnz + 8.0 * m;  // factorization work estimate (refactor heuristic)
  for (Index k = 2; k <= m; ++k) rs[k] += rs[k - 1];
  if (static_cast<Index>(ri.size()) < basis_nnz) {
    ri.resize(basis_nnz);
    rv.resize(basis_nnz);
  }
  const Index* const rsp = rs.data();
  const Index* const rip = ri.data();
  const double* const rvp = rv.data();
  // The scatter also sets each column's state and queues the column singletons (ascending). The queue (a
  // stack) gets at most m pushes per phase of the triangular part, and has a slot of room for writes that do
  // not count.
  auto& queue = W.queue;
  if (static_cast<Index>(queue.size()) < m + 1) queue.resize(m + 1);
  Index* const qb = queue.data();
  Index qn = 0;
  W.cst.resize(m);
  ColState* const cst = W.cst.data();
  {
    Index* const fp = rs.data() + 1;
    Index* const ri_w = ri.data();
    double* const rv_w = rv.data();
    for (Index c = 0; c < m; ++c) {
      const Index b = cs[c], e = cs[c + 1];
      Index xrow = 0, xpos = 0;
      for (Index p = b; p < e; ++p) {
        const Index i = ci[p];
        const Index q = fp[i]++;
        ri_w[q] = c;
        rv_w[q] = cv[p];
        xrow ^= i;
        xpos ^= q;
      }
      cst[c] = ColState{e - b, xrow, xpos, 0};
      qb[qn] = c;
      qn += e - b == 1;
    }
  }
  auto& rcnt = W.rcnt;
  rcnt.resize(m);  // set by the row recount for the rows still active (the only ones read)
  auto &row_done = W.row_done, &col_done = W.col_done;
  row_done.assign(m, 0);
  col_done.assign(m, 0);
  char* const rdone = row_done.data();
  char* const cdone = col_done.data();
  Index* const prw = piv_row_.data();
  Index* const pcl = piv_col_.data();
  double* const pvl = piv_val_.data();
  Index* const urs = u_row_start_.data();

  auto push_pivot = [&](Index r, Index c, double pv) {
    prw[nst] = r;
    pcl[nst] = c;
    pvl[nst] = pv;
    ++nst;
    rdone[r] = 1;
    cdone[c] = 1;
  };
  auto end_l = [&]() {
    if (static_cast<Index>(l_index_.size()) > l_start_.back()) {
      l_step_.push_back(nst - 1);
      l_start_.push_back(static_cast<Index>(l_index_.size()));
    }
  };
  // An aborted factorization leaves the pivots and U row starts of the steps taken (the factors are unusable).
  auto abort_now = [&] {
    aborted_ = true;
    piv_row_.resize(nst);
    piv_col_.resize(nst);
    piv_val_.resize(nst);
    u_row_start_.resize(nst + 1);
    return 0;
  };

  // ---- Triangular phase ----
  // Column singleton (r, c): no other active row has an entry in column c, so
  // the step needs no elimination; row r's active entries become the U row.
  // Row singleton (r, c): row r has no other active entry, so eliminating
  // column c changes nothing else; the column entries become L multipliers.
  // Active entries therefore keep their original values throughout.
  // The counts are exact (cst[c].cnt: entries of column c in active rows while c is active; rcnt[r] likewise), so
  // a singleton has exactly one active entry: a column singleton's row and position are its XORs, a row
  // singleton's column is found by a scan without branches on the data, and the updates write every entry,
  // advancing the output only for the active ones (outputs have one slot of room beyond the entries kept).
  Index* const rc = rcnt.data();
  Index nu = 0, nl = 0;
  Index* ux = u_row_index_.data();
  double* uv = u_row_value_.data();
  while (qn > 0) {
    const Index c = qb[--qn];
    if (cdone[c] || cst[c].cnt != 1) continue;
    const Index r = cst[c].xrow;
    const double pv = rvp[cst[c].xpos];
    if (std::abs(pv) <= pivot_tolerance) continue;  // left to the kernel
    push_pivot(r, c, pv);
    const Index rb = rsp[r], re = rsp[r + 1];
    if (nu + (re - rb) >= static_cast<Index>(u_row_index_.size())) {
      const size_t room = std::max<size_t>(2 * u_row_index_.size(), static_cast<size_t>(nu + (re - rb) + 1));
      u_row_index_.resize(room);
      u_row_value_.resize(room);
      ux = u_row_index_.data();
      uv = u_row_value_.data();
    }
    for (Index p = rb; p < re; ++p) {
      const Index j = rip[p];
      const bool live = !cdone[j];
      const Index on = -static_cast<Index>(live);  // all ones for an active entry
      ux[nu] = j;
      uv[nu] = rvp[p];
      nu += live;
      ColState& s = cst[j];
      const Index n = s.cnt - live;
      s.cnt = n;
      s.xrow ^= r & on;
      s.xpos ^= p & on;
      qb[qn] = j;
      qn += live & (n == 1);
    }
    urs[nst] = nu;
  }
  for (Index i = 0; i < m; ++i) {
    // Recount rows: column singleton steps removed columns.
    if (rdone[i]) continue;
    Index cnt = 0;
    for (Index p = rsp[i], e = rsp[i + 1]; p < e; ++p) cnt += !cdone[rip[p]];
    rc[i] = cnt;
    qb[qn] = i;
    qn += cnt == 1;
  }
  Index* lx = l_index_.data();
  double* lv = l_value_.data();
  while (qn > 0) {
    const Index r = qb[--qn];
    if (rdone[r] || rc[r] != 1) continue;
    Index c = -1;
    double pv = 0.0;
    for (Index p = rsp[r], e = rsp[r + 1]; p < e; ++p) {
      const Index j = rip[p];
      const bool live = !cdone[j];
      c = live ? j : c;
      pv = live ? rvp[p] : pv;
    }
    if (std::abs(pv) <= pivot_tolerance) continue;
    push_pivot(r, c, pv);
    const Index cb = cs[c], ce = cs[c + 1];
    if (nl + (ce - cb) >= static_cast<Index>(l_index_.size())) {
      const size_t room = std::max<size_t>(2 * l_index_.size(), static_cast<size_t>(nl + (ce - cb) + 1));
      l_index_.resize(room);
      l_value_.resize(room);
      lx = l_index_.data();
      lv = l_value_.data();
    }
    const Index l0 = nl;
    for (Index p = cb; p < ce; ++p) {
      const Index i = ci[p];
      const bool live = !rdone[i];
      lx[nl] = i;
      lv[nl] = cv[p] / pv;
      nl += live;
      const Index n = rc[i] - live;
      rc[i] = n;
      qb[qn] = i;
      qn += live & (n == 1);
    }
    if (nl > l0) {
      l_step_.push_back(nst - 1);
      l_start_.push_back(nl);
    }
    urs[nst] = nu;
  }
  u_row_index_.resize(nu);
  u_row_value_.resize(nu);
  l_index_.resize(nl);
  l_value_.resize(nl);
  const Index tri_steps = nst;

  // ---- Markowitz kernel ----
  Kernel& K = W.K;
  Index kernel_dim = 0, kernel_nnz = 0, dense_kernel = 0;
  long long looked = 0;        // entries that the pivot search asked for one by one
  long long row_max_read = 0;  // entries of the rows that it read for their largest
  if (tri_steps < m) {
    // Rows and columns of the kernel, then their lists: each row's slot holds its active entries in the order of
    // the row-wise copy plus 4 free places, each column's its rows ascending plus 4 (the arrays are sized to the
    // slots exactly; only the kernel's fields are set).
    K.rwaste = K.cwaste = 0;
    K.row_packs = K.col_packs = 0;
    K.rows.resize(m + 1);
    K.cols.resize(m + 1);
    K.rbeg.resize(m);
    K.rlen.resize(m);
    K.rcap.resize(m);
    K.rmax.resize(m);
    K.cbeg.resize(m);
    K.clen.resize(m);
    K.ccap.resize(m);
    Index* const krows = K.rows.data();
    Index* const kcols = K.cols.data();
    Index nkr = 0, nkc = 0;
    for (Index i = 0; i < m; ++i) {
      krows[nkr] = i;
      nkr += !rdone[i];
      kcols[nkc] = i;
      nkc += !cdone[i];
    }
    K.nrows = nkr;
    K.ncols = nkc;
    kernel_dim = nkr;
    {
      Index* const rlen = K.rlen.data();
      Index* const clen = K.clen.data();
      for (Index a = 0; a < nkc; ++a) clen[kcols[a]] = 0;
      Index rtot = 0;
      for (Index a = 0; a < nkr; ++a) {
        const Index i = krows[a];
        Index len = 0;
        for (Index p = rsp[i], e = rsp[i + 1]; p < e; ++p) {
          const Index j = rip[p];
          const bool live = !cdone[j];
          len += live;
          clen[j] += live;
        }
        rlen[i] = len;
        rtot += len + 4;
        kernel_nnz += len;
      }
      Index ctot = 0;
      for (Index a = 0; a < nkc; ++a) ctot += clen[kcols[a]] + 4;
      K.ridx.resize(rtot);
      K.rval.resize(rtot);
      K.cidx.resize(ctot);
      Index* const rbeg = K.rbeg.data();
      Index* const rcap = K.rcap.data();
      double* const rmax = K.rmax.data();
      Index* const kri = K.ridx.data();
      double* const krv = K.rval.data();
      Index off = 0;
      for (Index a = 0; a < nkr; ++a) {
        const Index i = krows[a];
        rbeg[i] = off;
        rcap[i] = rlen[i] + 4;
        rmax[i] = -1.0;
        Index w = off;  // stays below off + rlen[i] + 1, inside the slot
        for (Index p = rsp[i], e = rsp[i + 1]; p < e; ++p) {
          const Index j = rip[p];
          kri[w] = j;
          krv[w] = rvp[p];
          w += !cdone[j];
        }
        off += rcap[i];
      }
      Index* const cbeg = K.cbeg.data();
      Index* const ccap = K.ccap.data();
      Index* const kci = K.cidx.data();
      off = 0;
      for (Index a = 0; a < nkc; ++a) {
        const Index j = kcols[a];
        cbeg[j] = off;
        ccap[j] = clen[j] + 4;
        off += ccap[j];
        clen[j] = 0;
      }
      for (Index a = 0; a < nkr; ++a) {
        const Index i = krows[a];
        for (Index k = rbeg[i], e = rbeg[i] + rlen[i]; k < e; ++k) {
          const Index j = kri[k];
          kci[cbeg[j] + clen[j]++] = i;
        }
      }
    }

    CountBuckets &rbuck = W.rbuck, &cbuck = W.cbuck;
    rbuck.init(m);
    cbuck.init(m);
    for (Index a = 0; a < nkr; ++a) rbuck.insert(krows[a], K.rlen[krows[a]]);
    for (Index a = 0; a < nkc; ++a) cbuck.insert(kcols[a], K.clen[kcols[a]]);
    auto &pidx = W.pidx, &seen = W.seen, &prj = W.prj, &colc = W.colc;
    auto& prv = W.prv;
    pidx.assign(m, -1);
    seen.assign(m, -1);
    Index stamp = 0;
    // creject[c]: every entry of kernel column c failed the stability test when the search last looked at it,
    // and neither those entries nor their rows have changed since (an updated row clears the mark of all its
    // columns, as does a new entry). The search counts such a column as examined without looking at it again:
    // the same pivots as without the marks. irish-electricity's root LP: 290 columns examined per pivot, 99.9%
    // of the candidates rejected, the same ones at every pivot (17% of the LP time).
    auto& creject = W.creject;
    creject.assign(m, 0);
    K.start_index(m, once_switch_on(OnceSwitch::RangeRepairStop));

    // Dense LU with partial pivoting (in place) for a remaining kernel that has
    // filled in. Empty rows/columns are left out (they end up replaced). A
    // nonsingular block is kept as a dense matrix for the solves; otherwise its
    // factors are emitted into the sparse structures.
    auto dense_phase = [&]() {
      // Work arrays kept across factorizations; cmap is set for the dense columns, the only ones the dense rows
      // hold.
      auto &drow = W.drow, &dcol = W.dcol, &cmap = W.dcmap;
      drow.clear();
      dcol.clear();
      if (static_cast<Index>(cmap.size()) < m) cmap.resize(m);
      for (Index a = 0; a < nkr; ++a) {
        const Index i = krows[a];
        if (!rdone[i] && K.rlen[i] > 0) drow.push_back(i);
      }
      for (Index a = 0; a < nkc; ++a) {
        const Index j = kcols[a];
        if (!cdone[j] && K.clen[j] > 0) cmap[j] = static_cast<Index>(dcol.size()), dcol.push_back(j);
      }
      const size_t nr = drow.size(), nc = dcol.size();
      W.dmat.assign(nr * nc, 0.0);
      double* const D = W.dmat.data();
      for (size_t a = 0; a < nr; ++a) {
        const Index i = drow[a];
        for (Index k = K.rbeg[i], e = K.rbeg[i] + K.rlen[i]; k < e; ++k) D[a * nc + cmap[K.ridx[k]]] = K.rval[k];
      }
      // Blocked right-looking elimination: panels of kPanel columns are factored
      // with partial pivoting, then the pivot rows' remaining parts (U12) and the
      // trailing rows are updated panel-wise (each row stays in cache).
      constexpr size_t kPanel = 32;
      auto &prow_of = W.dprow, &rank = W.drank, &act = W.dact;
      std::vector<size_t> ppiv, pcol;
      prow_of.assign(nc, nr);
      rank.assign(nr, nc);
      // act: the rows not pivoted yet (rank nc), ascending, as the loops over all rows met them.
      act.resize(nr);
      for (size_t a = 0; a < nr; ++a) act[a] = a;
      size_t nact = nr;
      size_t npiv = 0;
      auto axpy = [](double* dst, const double* src, double l, size_t from, size_t to) {
        for (size_t j = from; j < to; ++j) dst[j] -= l * src[j];
      };
      for (size_t b0 = 0; b0 < nc; b0 += kPanel) {
        const size_t b1 = std::min(nc, b0 + kPanel);
        ppiv.clear();
        pcol.clear();
        for (size_t b = b0; b < b1; ++b) {
          size_t pa = nr;
          double mx = pivot_tolerance;
          for (size_t t = 0; t < nact; ++t) {
            const size_t a = act[t];
            if (std::abs(D[a * nc + b]) > mx) mx = std::abs(D[a * nc + b]), pa = a;
          }
          work += static_cast<double>(nr);
          if (pa == nr) continue;  // dependent column: replaced below
          rank[pa] = b;
          prow_of[b] = pa;
          ++npiv;
          ppiv.push_back(pa);
          pcol.push_back(b);
          const double* prow = &D[pa * nc];
          const double pv = prow[b];
          size_t w = 0;
          for (size_t t = 0; t < nact; ++t) {
            const size_t a = act[t];
            if (a == pa) continue;
            act[w++] = a;
            if (D[a * nc + b] == 0.0) continue;
            double* row = &D[a * nc];
            const double l = row[b] / pv;
            row[b] = l;  // multiplier stored in place
            axpy(row, prow, l, b + 1, b1);
          }
          nact = w;
        }
        if (b1 == nc || ppiv.empty()) continue;
        // A row's part right of the panel takes the updates of the panel's pivot rows j with a nonzero multiplier
        // (read from the panel part, which they do not change), in pivot order: entry by entry, in blocks of 8
        // kept in registers, each entry gets the same operations in the same order as one axpy per pivot row.
        double tl[kPanel];
        const double* tp[kPanel];
        auto update_right = [&](double* row, size_t nq) {
          size_t x = b1;
          for (; x + 8 <= nc; x += 8) {
            double v[8];
            for (int u = 0; u < 8; ++u) v[u] = row[x + u];
            for (size_t q = 0; q < nq; ++q) {
              const double l = tl[q];
              const double* s = tp[q] + x;
              for (int u = 0; u < 8; ++u) v[u] -= l * s[u];
            }
            for (int u = 0; u < 8; ++u) row[x + u] = v[u];
          }
          for (; x < nc; ++x) {
            double v = row[x];
            for (size_t q = 0; q < nq; ++q) v -= tl[q] * tp[q][x];
            row[x] = v;
          }
        };
        // U12: pivot rows of this panel, in pivot order.
        for (size_t k = 0; k < ppiv.size(); ++k) {
          double* row = &D[ppiv[k] * nc];
          size_t nq = 0;
          for (size_t j = 0; j < k; ++j) {
            const double l = row[pcol[j]];
            if (l == 0.0) continue;
            tl[nq] = l;
            tp[nq++] = &D[ppiv[j] * nc];
          }
          if (nq > 0) update_right(row, nq);
        }
        // Trailing update of the rows not pivoted yet.
        for (size_t t = 0; t < nact; ++t) {
          double* row = &D[act[t] * nc];
          size_t nq = 0;
          for (size_t j = 0; j < ppiv.size(); ++j) {
            const double l = row[pcol[j]];
            if (l == 0.0) continue;
            tl[nq] = l;
            tp[nq++] = &D[ppiv[j] * nc];
            work += static_cast<double>(nc - b1);
          }
          if (nq > 0) update_right(row, nq);
        }
      }
      if (npiv == nr && npiv == nc) {
        const size_t n = nc;
        dense_begin_ = nst;
        dense_n_ = static_cast<Index>(n);
        dense_lu_.assign(n * n, 0.0);
        for (size_t b = 0; b < n; ++b) {
          push_pivot(drow[prow_of[b]], dcol[b], D[prow_of[b] * nc + b]);
          urs[nst] = static_cast<Index>(u_row_index_.size());
          double* col = &dense_lu_[b * n];
          for (size_t a = 0; a < n; ++a)
            if (a != b) col[a] = D[prow_of[a] * nc + b];
        }
        return;
      }
      for (size_t b = 0; b < nc; ++b) {
        const size_t pa = prow_of[b];
        if (pa == nr) continue;
        push_pivot(drow[pa], dcol[b], D[pa * nc + b]);
        for (size_t b2 = b + 1; b2 < nc; ++b2) {
          const double u = D[pa * nc + b2];
          if (u == 0.0 || prow_of[b2] == nr) continue;
          u_row_index_.push_back(dcol[b2]);
          u_row_value_.push_back(u);
        }
        urs[nst] = static_cast<Index>(u_row_index_.size());
        for (size_t a = 0; a < nr; ++a) {
          const double l = D[a * nc + b];
          if (rank[a] <= b || l == 0.0) continue;
          l_index_.push_back(drow[a]);
          l_value_.push_back(l);
        }
        end_l();
      }
    };

    // Live (nonempty) kernel rows/columns: the dense switch looks at their density.
    Index active_nnz = kernel_nnz, live_rows = 0, live_cols = 0;
    for (Index a = 0; a < nkr; ++a) live_rows += K.rlen[krows[a]] > 0;
    for (Index a = 0; a < nkc; ++a) live_cols += K.clen[kcols[a]] > 0;
    // Polled every 16 steps, at every step once the kernel is large, and within a step every 256 rows of a long
    // pivot row: a kernel that fills in makes one step cost seconds (highschool1-aigio's crossover basis,
    // 49800 rows: the factorization ran 140 s past a 600 s limit with a poll every 16 steps only).
    auto stop_now = [&] {
      return (stop && stop->load(std::memory_order_relaxed)) || (interruptible && interrupted_or_expired());
    };
    // Smallest remaining kernel that is finished densely (MILP_LU_DENSE_MIN, default 50). A basis position whose
    // step lies in the dense block cannot take a Forrest-Tomlin update: the first such pivot switches the factor
    // to product-form etas (dense columns) until the next refactorization, which then comes early. On roll3000
    // (blocks of 50-150) a run without the dense phase needs 35% fewer factorizations and 23% less time for the
    // same number of nodes and about the same LP iterations; the search changes with the pivot order, so the
    // default stays until a benchmark decides.
    static const double kDenseMin = [] {
      const char* e = std::getenv("MILP_LU_DENSE_MIN");
      return e ? std::atof(e) : 50.0;
    }();
    // MILP_LU_STATS=1: the kernel's storage each time its row slots have grown by a quarter (from 2^22 slots, 48 MB,
    // on), and where a factorization is given up.
    const bool stats = lu_stats_enabled();
    size_t next_note = size_t{1} << 22;
    auto note_storage = [&](const char* when, Index step) {
      const double mb = 1.0 / 1048576.0;
      std::fprintf(stderr,
                   "[lu] storage %s: step %d of %d, %.1f s; kernel %d x %d, %d nonzeros; row slots %zu (%.0f MB, waste %d, "
                   "room for %zu, %d compactions); column slots %zu (%.0f MB, waste %d, room for %zu, %d compactions); "
                   "L %zu U %zu; resident %.0f MB\n",
                   when, step, m, now_seconds() - t0, live_rows, live_cols, active_nnz, K.ridx.size(),
                   12.0 * mb * static_cast<double>(K.ridx.size()), K.rwaste, K.ridx.capacity(), K.row_packs, K.cidx.size(),
                   4.0 * mb * static_cast<double>(K.cidx.size()), K.cwaste, K.cidx.capacity(), K.col_packs, l_index_.size(),
                   u_row_index_.size(), mb * static_cast<double>(resident_bytes()));
    };
    // storage_limit (lu.hpp): true where the storage passes it with the row arrays at `slots` slots. Asked before a row
    // moves, and at every step for the columns, whose slots are a small part.
    const bool bounded = storage_limit > 0;
    auto over_limit = [&](size_t slots) {
      const long long bytes = 20 * static_cast<long long>(slots) + 4 * static_cast<long long>(K.cidx.size()) +
                              24 * static_cast<long long>(l_index_.size() + u_row_index_.size());
      if (bytes > storage_limit) return over_storage_ = true;
      storage_peak_ = std::max(storage_peak_, bytes);
      return false;
    };
    for (Index step = tri_steps; step < m; ++step) {
      if (stats && K.ridx.size() >= next_note) [[unlikely]] {
        note_storage("grows", step);
        next_note = K.ridx.size() + K.ridx.size() / 4;
      }
      if (bounded && over_limit(K.ridx.size())) {
        if (stats) note_storage("at its bound", step);
        return abort_now();
      }
      if (((step & 15) == 0 || active_nnz > 200000) && stop_now()) {
        if (stats) note_storage("at the stop", step);
        return abort_now();
      }
      const double lr = live_rows, lc = live_cols;
      if (std::min(lr, lc) >= kDenseMin && std::max(lr, lc) <= 1500 && active_nnz >= 0.5 * lr * lc) {
        dense_kernel = live_cols;
        dense_phase();
        break;
      }
      // ---- Markowitz pivot search over the sparsest columns and rows ----
      Index best_r = -1, best_c = -1;
      double best_cost = 1e300, best_abs = 0.0;
      int searched = 0;
      const Index remaining = m - step;
      for (Index cnt = 1; cnt <= remaining; ++cnt) {
        if (best_r >= 0 && (searched >= kSearch || best_cost <= static_cast<double>(cnt - 1) * (cnt - 1))) break;
        for (Index c = cbuck.head(cnt); c >= 0; c = cbuck.next(c)) {
          if (!creject[c]) {
            bool open = false;  // an entry that passed the stability test or was not looked at
            for (Index k = K.cbeg[c], e = K.cbeg[c] + cnt; k < e; ++k) {
              const Index r = K.cidx[k];
              const double cost = static_cast<double>(K.rlen[r] - 1) * (cnt - 1);
              if (best_r >= 0 && cost > best_cost) {  // cannot replace the best: its value is not needed
                open = true;
                continue;
              }
              const Index kr = K.find(r, c);
              const double v = std::abs(K.rval[kr]);
              ++looked;
              if (K.rmax[r] < 0.0) row_max_read += K.rlen[r];
              if (v <= pivot_tolerance || v < pivot_threshold * K.row_max(r)) continue;
              open = true;
              if (cost < best_cost || (cost == best_cost && v > best_abs)) {
                best_cost = cost, best_abs = v, best_r = r, best_c = c;
              }
            }
            if (!open) creject[c] = 1;
          }
          if (++searched >= kSearch && best_r >= 0) break;
        }
        if (best_r >= 0 && (searched >= kSearch || best_cost <= static_cast<double>(cnt - 1) * cnt)) break;
        for (Index r = rbuck.head(cnt); r >= 0; r = rbuck.next(r)) {
          looked += cnt;
          const double thr = std::max(pivot_threshold * K.row_max(r), pivot_tolerance);
          for (Index k = K.rbeg[r], e = K.rbeg[r] + cnt; k < e; ++k) {
            const double v = std::abs(K.rval[k]);
            if (v <= pivot_tolerance || v < thr) continue;
            const Index c = K.ridx[k];
            const double cost = static_cast<double>(cnt - 1) * (K.clen[c] - 1);
            if (cost < best_cost || (cost == best_cost && v > best_abs)) {
              best_cost = cost, best_abs = v, best_r = r, best_c = c;
            }
          }
          if (++searched >= kSearch && best_r >= 0) break;
        }
      }
      if (best_r < 0) break;  // singular remainder

      const Index r = best_r, c = best_c;
      const double pv = K.rval[K.find_in_row(r, c)];
      rbuck.remove(r);
      cbuck.remove(c);
      push_pivot(r, c, pv);

      // Pivot row -> U; detach it from the column lists. The row holds c, so it gives rlen - 1 U entries.
      const Index rl = K.rlen[r];
      if (static_cast<Index>(prj.size()) < rl) {
        prj.resize(rl);
        prv.resize(rl);
      }
      Index* const pj = prj.data();
      double* const pw = prv.data();
      Index* const pid = pidx.data();
      Index plen = 0;
      {
        const size_t u0 = u_row_index_.size();
        u_row_index_.resize(u0 + rl - 1);
        u_row_value_.resize(u0 + rl - 1);
        Index* const ui = u_row_index_.data() + u0;
        double* const uw = u_row_value_.data() + u0;
        const Index* const kri = K.ridx.data() + K.rbeg[r];
        const double* const krv = K.rval.data() + K.rbeg[r];
        for (Index k = 0; k < rl; ++k) {
          const Index j = kri[k];
          if (j == c) continue;
          const double v = krv[k];
          pid[j] = plen;
          pj[plen] = j;
          pw[plen] = v;
          ui[plen] = j;
          uw[plen] = v;
          ++plen;
          K.remove_from_col(j, r);
        }
      }
      urs[nst] = static_cast<Index>(u_row_index_.size());
      active_nnz -= K.rlen[r];
      K.row_left(r);
      --live_rows;
      --live_cols;
      K.rlen[r] = 0;
      K.rwaste += K.rcap[r];
      K.rcap[r] = 0;

      // Eliminate column c from the other rows (each gives one L entry: the column holds r besides them).
      colc.assign(K.cidx.begin() + K.cbeg[c], K.cidx.begin() + K.cbeg[c] + K.clen[c]);
      K.clen[c] = 0;
      K.cwaste += K.ccap[c];
      K.ccap[c] = 0;
      size_t nlk = l_index_.size();
      l_index_.resize(nlk + colc.size() - 1);
      l_value_.resize(nlk + colc.size() - 1);
      Index* const lxk = l_index_.data();
      double* const lvk = l_value_.data();
      char* const crj = creject.data();
      Index* const sn = seen.data();
      Index rows_done = 0;
      for (Index i : colc) {
        if (i == r) continue;
        if (plen >= 256 && (++rows_done & 255) == 0 && stop_now()) {
          l_index_.resize(nlk);
          l_value_.resize(nlk);
          if (stats) note_storage("at the stop", step);
          return abort_now();
        }
        Index ki = K.find_in_row(i, c);
        const double l = K.rval[ki] / pv;
        const Index last = K.rbeg[i] + K.rlen[i] - 1;
        K.ridx[ki] = K.ridx[last];
        K.rval[ki] = K.rval[last];
        --K.rlen[i];
        --active_nnz;
        lxk[nlk] = i;
        lvk[nlk] = l;
        ++nlk;
        K.rmax[i] = -1.0;
        const Index moved = ki - K.rbeg[i], old_len = K.rlen[i];
        if (plen == 0) {
          K.row_changed(i, moved, old_len);
          for (Index k = K.rbeg[i], e = K.rbeg[i] + K.rlen[i]; k < e; ++k) crj[K.ridx[k]] = 0;  // the row's largest
          if (K.rlen[i] == 0) --live_rows;
          rbuck.move(i, K.rlen[i]);
          continue;
        }
        if (bounded && K.rcap[i] < K.rlen[i] + plen && over_limit(K.row_slots_after(K.rlen[i] + plen))) {
          l_index_.resize(nlk);
          l_value_.resize(nlk);
          if (stats) note_storage("at its bound", step);
          return abort_now();
        }
        K.reserve_row(i, K.rlen[i] + plen);
        Index len = K.rlen[i];
        work += len + 2 * plen;
        ++stamp;
        Index* const ri_i = K.ridx.data() + K.rbeg[i];
        double* const rv_i = K.rval.data() + K.rbeg[i];
        // Every entry's column loses its reject mark and is marked seen (only the pivot row's columns are looked
        // up below); an entry in a pivot-row column is updated, the others are stored back unchanged.
        for (Index k = 0; k < len; ++k) {
          const Index j = ri_i[k];
          crj[j] = 0;
          sn[j] = stamp;
          const Index t = pid[j];
          const double x = rv_i[k];
          const double y = x - l * pw[t < 0 ? 0 : t];
          rv_i[k] = t < 0 ? x : y;
        }
        for (Index t = 0; t < plen; ++t) {
          const Index j = pj[t];
          if (sn[j] == stamp) continue;
          const Index w = len++;
          ++active_nnz;
          ri_i[w] = j;
          rv_i[w] = -l * pw[t];
          crj[j] = 0;
          K.reserve_col(j, K.clen[j] + 1);
          K.cidx[K.cbeg[j] + K.clen[j]++] = i;
        }
        K.rlen[i] = len;
        K.row_changed(i, moved, old_len);
        rbuck.move(i, len);
      }
      end_l();
      for (Index t = 0; t < plen; ++t) {
        pid[pj[t]] = -1;
        cbuck.move(pj[t], K.clen[pj[t]]);
        if (K.clen[pj[t]] == 0) --live_cols;
      }
    }
    if (K.ix_built > 0) {
      // A row read from end to end costs far less per entry than one asked for: one factorization of rail01's crossover
      // reads 6.7e9 such entries in 1 s, where the solver's Work runs at 0.7 per ns (T-1200).
      constexpr long long kReadsPerWork = 8;
      row_index_work_ = static_cast<long long>(work) + looked + (row_max_read + K.ix_slots) / kReadsPerWork;
      if (lptrace::on()) [[unlikely]]
        lptrace::line("mark li");
    }
  }

  // Handle a singular remainder by substituting unit columns.
  Index num_replaced = 0;
  const Index done = nst;
  if (done < m) {
    std::vector<Index> rem_rows, rem_cols;
    for (Index i = 0; i < m; ++i) {
      if (!row_done[i]) rem_rows.push_back(i);
      if (!col_done[i]) rem_cols.push_back(i);
    }
    // Drop U entries that referenced the replaced columns (the row starts rewritten in place).
    Index w = 0, b = urs[0];
    for (Index k = 0; k < done; ++k) {
      const Index e = urs[k + 1];
      for (Index p = b; p < e; ++p) {
        if (!col_done[u_row_index_[p]]) continue;
        u_row_index_[w] = u_row_index_[p];
        u_row_value_[w] = u_row_value_[p];
        ++w;
      }
      urs[k + 1] = w;
      b = e;
    }
    u_row_index_.resize(w);
    u_row_value_.resize(w);
    for (size_t k = 0; k < rem_cols.size(); ++k) {
      prw[nst] = rem_rows[k];
      pcl[nst] = rem_cols[k];
      pvl[nst] = 1.0;
      ++nst;
      urs[nst] = w;
      if (replaced) replaced->emplace_back(rem_cols[k], rem_rows[k]);
      ++num_replaced;
    }
  }
  // Calibrated (x3) so the operation count matches measured factorization time
  // relative to solve work on randlp/timeidx instances.
  factor_work_ = 3.0 * (work + 3.0 * factor_nnz() + 20.0 * m);
  eta_work_ = 0.0;
  finish(num_replaced, kernel_dim, kernel_nnz, dense_kernel, basis_nnz, t0);
  step_of_pos_ = orig_step_of_pos_;
  if (lptrace::on()) [[unlikely]]
    trace_factor(num_replaced, kernel_dim);
  return num_replaced;
}

void LuFactor::finish(Index num_replaced, Index kernel_dim, Index kernel_nnz, Index dense_dim, Index basis_nnz,
                      double t0) {
  const Index m = m_;
  FactorWork& W = factor_work();
  std::vector<Index>&step_of_row = orig_step_of_row_, &step_of_col = orig_step_of_pos_;
  step_of_row.resize(m);
  step_of_col.resize(m);
  step_dead_.assign(m, 0);
  spike_.assign(m, 0.0);
  row_of_pos_.resize(m);
  pos_of_row_.resize(m);
  ustep_of_row_.resize(m);
  const Index* const prw = piv_row_.data();
  const double* const pvl = piv_val_.data();
  // Steps <-> rows and columns, and the position <-> row maps (position c is pivoted with row r at the same
  // step), in one pass. The dense block's rows have no sparse U step (fixed below).
  {
    const Index* const pcl = piv_col_.data();
    Index *const sor = step_of_row.data(), *const soc = step_of_col.data();
    Index *const rop = row_of_pos_.data(), *const por = pos_of_row_.data(), *const usr = ustep_of_row_.data();
    bool ident = true;
    for (Index k = 0; k < m; ++k) {
      const Index r = prw[k], c = pcl[k];
      sor[r] = k;
      soc[c] = k;
      rop[c] = r;
      por[r] = c;
      usr[r] = k;
      ident &= r == c;
    }
    identity_ = ident;
    for (Index k = dense_begin_; k < dense_begin_ + dense_n_; ++k) usr[prw[k]] = -1;
  }
  // Column-wise copy of U: entry (step k, column c') goes to the step that pivoted c', keyed by the pivot row
  // of step k. Counts go to u_col_start_[s + 2], so that u_col_start_[s + 1] serves as the fill pointer of step
  // s. U's row-wise copy switches to rows in the same pass (the value of a position lives at its row in the
  // solves).
  const Index nu = static_cast<Index>(u_row_index_.size());
  u_col_start_.assign(m + 2, 0);
  u_col_index_.resize(nu);
  u_col_value_.resize(nu);
  {
    Index* const ucs = u_col_start_.data();
    const Index* const soc = step_of_col.data();
    const Index* const urs = u_row_start_.data();
    Index* const uri = u_row_index_.data();
    const double* const urv = u_row_value_.data();
    Index* const uci = u_col_index_.data();
    double* const ucv = u_col_value_.data();
    for (Index p = 0; p < nu; ++p) ++ucs[soc[uri[p]] + 2];
    for (Index k = 2; k <= m; ++k) ucs[k] += ucs[k - 1];
    for (Index k = 0; k < m; ++k) {
      const Index r = prw[k];
      for (Index p = urs[k], e = urs[k + 1]; p < e; ++p) {
        const Index s = soc[uri[p]];
        const Index q = ucs[s + 1]++;
        uci[q] = r;
        ucv[q] = urv[p];
        uri[p] = prw[s];
      }
    }
  }
  u_col_start_.resize(m + 1);
  // Row-wise copy of L, grouped by the step of the eliminated row (groups in step order). The steps with
  // entries are found from the entries (sorted) when they are few, else by a pass over the steps.
  const Index nl = static_cast<Index>(l_index_.size());
  lr_row_.clear();
  lr_start_.assign(1, 0);
  lrgrp_of_row_.assign(m, -1);
  lr_index_.resize(nl);
  lr_value_.resize(nl);
  if (nl > 0) {
    auto& cnt = W.cnt;
    auto& grp_pos = W.grp_pos;  // set for the steps with entries (the only ones read)
    auto& gsteps = W.gsteps;
    cnt.assign(m + 1, 0);
    grp_pos.resize(m);
    gsteps.clear();
    const Index* const sor = step_of_row.data();
    const Index* const lxi = l_index_.data();
    const bool few = nl * 16 <= m;
    if (few) {
      for (Index p = 0; p < nl; ++p) {
        const Index s = sor[lxi[p]];
        if (cnt[s + 1]++ == 0) gsteps.push_back(s);
      }
    } else {
      for (Index p = 0; p < nl; ++p) ++cnt[sor[lxi[p]] + 1];
    }
    auto group = [&](Index k) {
      grp_pos[k] = lr_start_.back();
      lrgrp_of_row_[prw[k]] = static_cast<Index>(lr_row_.size());
      lr_row_.push_back(prw[k]);
      lr_start_.push_back(lr_start_.back() + cnt[k + 1]);
    };
    if (few) {
      std::sort(gsteps.begin(), gsteps.end());
      for (Index k : gsteps) group(k);
    } else {
      for (Index k = 0; k < m; ++k)
        if (cnt[k + 1] != 0) group(k);
    }
    for (size_t g = 0; g < l_step_.size(); ++g) {
      const Index target = prw[l_step_[g]];
      for (Index p = l_start_[g]; p < l_start_[g + 1]; ++p) {
        const Index q = grp_pos[sor[lxi[p]]]++;
        lr_index_[q] = target;
        lr_value_[q] = l_value_[p];
      }
    }
  }
  lgrp_of_row_.assign(m, -1);
  for (size_t g = 0; g < l_step_.size(); ++g) lgrp_of_row_[prw[l_step_[g]]] = static_cast<Index>(g);
  // Sparse steps that need work in the dense U / U^T loops (ascending): a nonempty U column / row,
  // or else a pivot other than 1 (division only; most slack steps need nothing). Written without branches into
  // four segments of scratch, then copied. ucol_gmap_ per row: its step when the U column is nonempty, else -2
  // for a pivot other than 1 and -1 for 1 (a dense block row: -1).
  {
    auto& stl = W.stl;
    if (static_cast<Index>(stl.size()) < 4 * (m + 1)) stl.resize(4 * (m + 1));
    Index *const s0 = stl.data(), *const s1 = s0 + (m + 1), *const s2 = s1 + (m + 1), *const s3 = s2 + (m + 1);
    Index n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    ucol_gmap_.resize(m);
    Index* const gm = ucol_gmap_.data();
    const Index* const ucs = u_col_start_.data();
    const Index* const urs = u_row_start_.data();
    auto run = [&](Index k0, Index k1) {
      for (Index k = k0; k < k1; ++k) {
        const bool col = ucs[k + 1] > ucs[k], row = urs[k + 1] > urs[k], div = pvl[k] != 1.0;
        s0[n0] = k;
        n0 += col;
        s1[n1] = k;
        n1 += !col & div;
        s2[n2] = k;
        n2 += row;
        s3[n3] = k;
        n3 += !row & div;
        gm[prw[k]] = col ? k : div ? -2 : -1;
      }
    };
    if (dense_n_ > 0) {
      run(0, dense_begin_);
      for (Index k = dense_begin_; k < dense_begin_ + dense_n_; ++k) gm[prw[k]] = -1;
      run(dense_begin_ + dense_n_, m);
    } else {
      run(0, m);
    }
    ucol_steps_.assign(s0, s0 + n0);
    ucol_div_steps_.assign(s1, s1 + n1);
    urow_steps_.assign(s2, s2 + n2);
    urow_div_steps_.assign(s3, s3 + n3);
  }
  snk_built_ = snk_use_ = false;
  if (lu_stats_enabled()) {
    g_totals.factors++;
    if (dense_n_ > 0) g_totals.dense_factors++;
    g_totals.factor_us += static_cast<long long>((now_seconds() - t0) * 1e6);
    std::fprintf(stderr,
                 "[lu] m %d basis_nnz %d kernel %d (nnz %d, dense %d) L %zu U %zu replaced %d time %.2f ms\n",
                 m, basis_nnz, kernel_dim, kernel_nnz, dense_dim, l_index_.size(), u_row_index_.size(), num_replaced,
                 (now_seconds() - t0) * 1e3);
  }
}


// ---------------------------------------------------------------------------
// Solves.
//
// Every solve works in row space and in place: the pivot of step s sits in row piv_row_[s], and the
// value of the basis position p is held at row row_of_pos_[p] (identity after renumber_positions).
//
// Hyper-sparse solves (HVector API): each triangular stage first finds the rows it will touch by a
// depth-first search from the current nonzeros along the stage's dependency graph (node = row,
// edges = the row's L group / U column / U row / L^T group), then processes them in topological
// order (reverse postorder). The cost then follows the touched entries instead of m. The index list
// of the vector is kept valid through all stages (every row that may become nonzero is appended once,
// tracked by a generation-stamped mark array). If a search reaches more than a fifth of the rows the
// solve continues with the dense loops and rebuilds the index list at the end.
// ---------------------------------------------------------------------------

namespace {

struct SolveScratch {  // thread_local: past the counted heap (core/heap_count.hpp)
  heap::scratch_vector<uint32_t> inlist, visit;
  uint32_t in_gen = 0, vis_gen = 0;
  heap::scratch_vector<Index> stk_node, stk_pos, order;
  std::vector<Index> idx;
  int fail_hint[4] = {0, 0, 0, 0};  // per stage: recent searches passed the limit (see LuFactor::reach)
  Index norder = 0;  // rows written to `order` by the last reach()
  heap::scratch_vector<double> dense_x;
  // tmp: all zero between uses. tmp and idx (above) stay std::vector: ft_update swaps them with a local HVector's
  // and back; they grow only in ensure(), past the counted heap there.
  std::vector<double> tmp;
  // A bit per step (LuFactor::btran_rows' U^T; sized there: m0_ steps), all zero between uses; the solves done so.
  heap::scratch_vector<uint64_t> step_bits;
  long long reached_solves = 0;
  // The dense U loop with sink rows (LuFactor::ftran_dense_u): per internal step its K values (+0 if not applied).
  heap::scratch_vector<double> snk_x;
  void ensure_sink(size_t nu) {
    if (snk_x.size() < 3 * nu) snk_x.resize(3 * nu);
  }
  // LuFactor::btran_unit_block: the vectors' values by row (B per row; all zero between uses) and the rows that may
  // be nonzero in any of them.
  heap::scratch_vector<double> unit_x;
  heap::scratch_vector<Index> unit_rows;
  void ensure_units(size_t nx, size_t nr) {
    if (unit_x.size() < nx) unit_x.assign(nx, 0.0);
    if (unit_rows.size() < nr) unit_rows.resize(nr);
  }
  Index size = 0;
  void ensure(Index m, Index dense_n) {
    if (size < m) {
      // tmp and idx are std::vector (they swap with HVector's in ft_update and back): their growth, here only,
      // goes past the counted heap too (core/heap_count.hpp).
      static std::atomic<long long> uncounted{0};
      heap::Redirect hr(&uncounted);
      size = m;
      inlist.assign(m, 0);
      visit.assign(m, 0);
      in_gen = vis_gen = 0;
      stk_node.resize(m);
      stk_pos.resize(m);
      order.resize(m);
      idx.resize(m);
      tmp.assign(m, 0.0);
    }
    if (dense_x.size() < 3 * static_cast<size_t>(dense_n)) dense_x.assign(3 * static_cast<size_t>(dense_n), 0.0);
  }
  uint32_t new_in() {
    if (++in_gen == 0) {
      std::fill(inlist.begin(), inlist.end(), 0u);
      in_gen = 1;
    }
    return in_gen;
  }
  uint32_t new_vis() {
    if (++vis_gen == 0) {
      std::fill(visit.begin(), visit.end(), 0u);
      vis_gen = 1;
    }
    return vis_gen;
  }
};
SolveScratch& scratch() {
  thread_local SolveScratch s;
  return s;
}

constexpr double kDrop = 1e-14;
// Largest Forrest-Tomlin row eta entry accepted without asking for a refactorization (relative error
// of the later solves ~ 2.2e-16 * 1e7 = 2e-9).
constexpr double kMaxRowEta = 1e7;

// Index list of a vector being solved hyper-sparsely; `valid` false once a stage ran dense.
struct NzList {
  Index* list;
  Index count;
  bool valid;
  uint32_t* inl;
  uint32_t gen;
  void add(Index r) {
    if (valid && inl[r] != gen) inl[r] = gen, list[count++] = r;
  }
};

}  // namespace

bool LuFactor::use_hyper(Index count, double density) const {
  static const int env_mode = [] {
    const char* e = std::getenv("MILP_LU_HYPER");  // 1: dense loops only, 2: always hyper-sparse
    return e ? std::atoi(e) : 0;
  }();
  const int mode = hyper_mode != 0 ? hyper_mode : env_mode;
  if (mode == 1) return false;
  if (mode == 2) return true;
  if (count > m_ / 10) return false;
  if (density >= 0.0) return density < 0.1;
  return count < m_ / 20;
}

// Depth-first search from the rows list[0..count) along r -> index[start[g]..start[g+1]) with
// g = gmap[r] (rows with g < 0 have no edges and need no processing). Rows reached for the first
// time are appended to the list (inlist marks of the current generation). The rows with g >= 0 are
// written to scratch().order in postorder (so the reverse is a topological order), their number to
// scratch().norder. Returns false (values untouched) if the list grows beyond `limit`.
//
// A search that passes the limit is wasted, and on large factors it costs more than the dense loops that follow
// (neos-5104907-jarama, 260k rows: a quarter of the U searches of the ftran, 0.4 ms each, 13-16% of the LP time).
// Where the stage's recent searches failed, the reach is therefore counted first, breadth-first: the same rows and
// the same verdict (the size of the closure does not depend on the order), but its loads do not wait for each other
// as the depth-first chain's do. Only the time changes: the verdict, and with it every result, is the same.
//
// Before that count, where the stage has a spanning forest of its graph (U of the ftran, L^T of the btran: the two
// with most failed searches), its lower bound of the closure's size often decides the failure alone (mc11: about
// four failed counts in five; each of them visits about as many rows as the limit).
bool LuFactor::reach(const Index* gmap, const Index* start, const Index* index, Index* list, Index& count,
                     Index limit) const {
  SolveScratch& S = scratch();
  const int stage = start == l_start_.data() ? 0 : start == u_col_start_.data() ? 1 : start == u_row_start_.data() ? 2 : 3;
  int& hint = S.fail_hint[stage];
  const Index count0 = count;
  if (lu_stats_enabled()) ++g_totals.rc[stage];
  // (Only on the thread that factorized: see ReachForest.)
  ReachForest* F = nullptr;
  if (hint >= 2 && reach_forests > 0 && (stage == 1 || stage == 3) && std::this_thread::get_id() == rf_owner_)
    F = &rf_[stage == 1 ? 0 : 1];
  if (F) {
    // A spanning forest of the graph: a row's subtree is part of its closure, the subtrees of rows in different
    // trees are disjoint, so the sum over the trees of the largest subtree of a row of the list is a lower bound of
    // the list's closure. Past the limit, the search fails, as the count below would find (no rows, no values touched,
    // the same hint). Built once the failed counts cost a build (again after Forrest-Tomlin updates shrank it).
    const bool paid = F->spent >= m_ + (stage == 1 ? u_col_start_.back() : lr_start_.back());
    if (F->spent >= 0 && (F->built ? F->kills > 0 && paid : F->eager || paid || reach_forests == 2))
      build_reach_forest(*F, gmap, start, index);
    if (F->built && forest_over(*F, list, count, std::max(limit, count0))) {
      F->saved += std::max(limit, count0);
      ++F->decided;
      hint = std::min(hint + 1, 3);
      return false;
    }
  }
  if (hint >= 2) {
    // The list holds exactly the rows marked in the list's generation, so once all of them are marked visited,
    // every newly visited row is a new list entry: no look at the list marks. Rows are queued unseen (their
    // group is read when they are taken, prefetched a few places ahead).
    const uint32_t vg = S.new_vis();
    uint32_t* vis = S.visit.data();
    Index* queue = S.order.data();
    for (Index k = 0; k < count; ++k) {
      vis[list[k]] = vg;
      queue[k] = list[k];
    }
    Index tail = count;  // also the list's size after the search
    bool over = false;
    for (Index head = 0; head < tail && !over; ++head) {
#if defined(__GNUC__) || defined(__clang__)
      if (head + 16 < tail) __builtin_prefetch(&gmap[queue[head + 16]]);
      if (head + 6 < tail) {
        const Index g2 = gmap[queue[head + 6]];
        if (g2 >= 0) __builtin_prefetch(&index[start[g2]]);
      }
#endif
      const Index g = gmap[queue[head]];
      if (g < 0) continue;
      for (Index p = start[g], e = start[g + 1]; p < e; ++p) {
        const Index c = index[p];
        if (vis[c] == vg) continue;
        vis[c] = vg;
        if (tail >= limit) {
          over = true;
          break;
        }
        queue[tail++] = c;
      }
    }
    if (over) {
      if (F && F->spent >= 0) F->spent += tail;
      hint = std::min(hint + 1, 3);
      return false;
    }
  }
  const uint32_t vg = S.new_vis(), ig = S.in_gen;
  uint32_t* vis = S.visit.data();
  uint32_t* inl = S.inlist.data();
  Index* sn = S.stk_node.data();
  Index* sp = S.stk_pos.data();
  Index* order = S.order.data();
  Index no = 0;
  const Index nroots = count;
  for (Index k = 0; k < nroots; ++k) {
    const Index r0 = list[k];
    if (vis[r0] == vg) continue;
    vis[r0] = vg;
    const Index g0 = gmap[r0];
    if (g0 < 0) continue;
    Index top = 0;
    sn[0] = r0;
    sp[0] = start[g0];
    while (top >= 0) {
      const Index r = sn[top];
      Index p = sp[top];
      const Index e = start[gmap[r] + 1];
      bool pushed = false;
      while (p < e) {
        const Index c = index[p++];
        if (vis[c] == vg) continue;
        vis[c] = vg;
        if (inl[c] != ig) {
          inl[c] = ig;
          list[count++] = c;
          if (count > limit) {
            hint = std::min(hint + 1, 3);
            return false;
          }
        }
        const Index gc = gmap[c];
        if (gc < 0) continue;
        sp[top] = p;
        ++top;
        sn[top] = c;
        sp[top] = start[gc];
        pushed = true;
        break;
      }
      if (pushed) continue;
      order[no++] = r;
      --top;
    }
  }
  S.norder = no;
  hint = std::max(hint - 1, 0);
  if (lu_stats_enabled()) {
    long long edges = 0;
    for (Index k = 0; k < no; ++k) edges += start[gmap[order[k]] + 1] - start[gmap[order[k]]];
    ++g_totals.rok[stage], g_totals.rin[stage] += count0, g_totals.rout[stage] += count, g_totals.rord[stage] += no,
        g_totals.redge[stage] += edges;
  }
  return true;
}

void LuFactor::drop_reach_forests() {
  rf_owner_ = std::this_thread::get_id();
  for (ReachForest& F : rf_) {
    F.eager = F.cost > 0 && F.saved >= F.cost;
    F.built = false;
    F.spent = F.saved = F.cost = 0;
    F.kills = 0;
  }
}

void LuFactor::forget_reach_forests() {
  rf_[0] = rf_[1] = ReachForest();
  rf_owner_ = std::this_thread::get_id();
  for (int& h : scratch().fail_hint) h = 0;
}

// The forest of reach()'s lower bound, for the graph as it is now (a triangular factor's: no cycles). Rows adopt
// children in a depth-first postorder, which gives deeper trees, whose subtrees bound more closures well, than the
// order of the steps.
bool LuFactor::build_reach_forest(ReachForest& F, const Index* gmap, const Index* start, const Index* index) const {
  const Index m = m_;
  F.par.assign(m, -1);
  F.size.assign(m, 1);
  F.tree.resize(m);
  Index* par = F.par.data();
  Index* size = F.size.data();
  SolveScratch& S = scratch();
  uint32_t* vis = S.visit.data();
  Index* sn = S.stk_node.data();
  Index* sp = S.stk_pos.data();
  Index* post = S.order.data();
  // The postorder of a depth-first search from every row in turn (edges in their order).
  const uint32_t vg = S.new_vis();
  Index np = 0;
  for (Index r0 = 0; r0 < m; ++r0) {
    if (vis[r0] == vg) continue;
    vis[r0] = vg;
    Index top = 0;
    sn[0] = r0;
    sp[0] = gmap[r0] >= 0 ? start[gmap[r0]] : 0;
    while (top >= 0) {
      const Index u = sn[top], g = gmap[u];
      if (g >= 0 && sp[top] < start[g + 1]) {
        const Index c = index[sp[top]++];
        if (vis[c] == vg) continue;
        vis[c] = vg;
        ++top;
        sn[top] = c;
        sp[top] = gmap[c] >= 0 ? start[gmap[c]] : 0;
      } else {
        post[np++] = u;
        --top;
      }
    }
  }
  // In that order (children first) each row adopts its children that no row adopted yet. A child not done before its
  // parent is a cycle: no forest for this factorization.
  const uint32_t done = S.new_vis();
  for (Index k = 0; k < np; ++k) {
    const Index u = post[k], g = gmap[u];
    if (g >= 0) {
      for (Index p = start[g], e = start[g + 1]; p < e; ++p) {
        const Index c = index[p];
        if (vis[c] != done) {
          F.built = F.eager = false;
          F.spent = -(1LL << 60);
          return false;
        }
        if (par[c] >= 0) continue;
        par[c] = u;
        size[u] += size[c];
      }
    }
    vis[u] = done;
  }
  // Trees named top down.
  Index* tree = F.tree.data();
  for (Index k = np - 1; k >= 0; --k) {
    const Index u = post[k];
    tree[u] = par[u] < 0 ? u : tree[par[u]];
  }
  F.built = true;
  F.spent = 0;
  F.kills = 0;
  F.cost += m + (start == u_col_start_.data() ? u_col_start_.back() : lr_start_.back());
  return true;
}

// Whether the closure of list[0..count) has more than thr rows by the forest's bound: the sum over the trees of the
// largest subtree of a row of the list (rows added after the build count nothing).
bool LuFactor::forest_over(const ReachForest& F, const Index* list, Index count, Index thr) const {
  SolveScratch& S = scratch();
  const uint32_t vg = S.new_vis();
  uint32_t* seen = S.visit.data();  // per tree
  Index* best = S.stk_pos.data();   // per tree: its largest subtree so far (the search's stack comes later)
  const Index n = static_cast<Index>(F.size.size());
  const Index* size = F.size.data();
  const Index* tree = F.tree.data();
  Index lb = 0;
  for (Index k = 0; k < count; ++k) {
    const Index r = list[k];
    if (r >= n) continue;
    const Index t = tree[r], s = size[r];
    if (seen[t] != vg) {
      seen[t] = vg;
      best[t] = s;
      lb += s;
    } else if (s > best[t]) {
      lb += s - best[t];
      best[t] = s;
    }
    if (lb > thr) return true;
  }
  return false;
}

// ---- Sink rows of the dense U loop ----
// A sink step (sparse, empty U column) passes nothing on: its row only collects the U entries of later steps.
// On a tall LP's basis the logical columns are sinks and their rows hold nearly all of U (supportcase10: 194k of
// 201k entries, ns1760995 114k of 117k, opm2 all but 14), so the column loop's work is a scatter over m rows
// (21% of supportcase10's dual simplex). ftran_dense_u instead runs the column loop over the internal entries
// only, keeping each internal step's values, and then sweeps the sink rows in ascending order, each applying its
// entries in the column loop's order (descending step, steps the column loop skipped skipped): the same
// operations in the same order, so the same bits, with sequential access to the rows and the values of the
// internal steps in a small array.
void LuFactor::build_sinks() const {
  snk_built_ = true;
  snk_use_ = false;
  if (m_ < sink_min_rows) return;
  const Index m = m_;
  const Index nu = static_cast<Index>(ucol_steps_.size());
  const Index* cs = u_col_start_.data();
  const Index* ci = u_col_index_.data();
  // cnt[r]: -1 for an internal row (the pivot row of a sparse step with a nonempty U column), else its count of
  // sink entries. (The rows in these columns are those of earlier sparse steps: no dense-block row.) A step whose
  // row remove_rows took out has row -1 and an empty column.
  auto& cnt = factor_work().cnt;
  cnt.assign(static_cast<size_t>(m), 0);
  for (Index j = 0; j < nu; ++j)
    if (const Index r = piv_row_[ucol_steps_[j]]; r >= 0) cnt[r] = -1;
  uci_start_.assign(static_cast<size_t>(nu) + 1, 0);
  uci_pos_.clear();
  snk_cnt_.assign(nu, 0);
  long long total = 0;
  for (Index j = 0; j < nu; ++j) {
    const Index s = ucol_steps_[j];
    total += cs[s + 1] - cs[s];
    for (Index p = cs[s]; p < cs[s + 1]; ++p) {
      const Index r = ci[p];
      if (cnt[r] < 0) {
        uci_pos_.push_back(p);
      } else {
        ++cnt[r];
        ++snk_cnt_[j];
      }
    }
    uci_start_[j + 1] = static_cast<Index>(uci_pos_.size());
  }
  const long long sink = total - static_cast<long long>(uci_pos_.size());
  // Worth it only when the sinks hold most of the entries (the sweep visits every sink entry, the column loop
  // only those of the steps it applies).
  if (sink < 2048 || 4 * sink < 3 * total) return;
  // The sink rows with entries grouped by their count (1, 2, 3, 4, more), ascending within a group; then cnt[r]
  // becomes the start of row r's entries.
  const auto bucket = [](Index c) { return std::min<Index>(c, 5) - 1; };
  Index fill[5] = {};
  for (Index r = 0; r < m; ++r)
    if (cnt[r] > 0) ++fill[bucket(cnt[r])];
  // The sweep saves a load and a store of the row per entry after a row's first, and costs a few loads per
  // entry: with fewer than 1.6 entries per sink row the column loop is faster (ns1760995: 1.53, 87% of the sink
  // rows with one entry; opm2 1.69, supportcase10 2.47).
  const long long nsr_all = static_cast<long long>(fill[0]) + fill[1] + fill[2] + fill[3] + fill[4];
  if (5 * sink < 8 * nsr_all) return;
  snk_use_ = true;
  snk_total_ = sink;
  snk_grp_[0] = 0;
  for (int g = 0; g < 5; ++g) {
    snk_grp_[g + 1] = snk_grp_[g] + fill[g];
    fill[g] = snk_grp_[g];
  }
  const Index nsr = snk_grp_[5];
  snk_row_.resize(nsr);
  for (Index r = 0; r < m; ++r)
    if (cnt[r] > 0) snk_row_[fill[bucket(cnt[r])]++] = r;
  snk_start_.resize(static_cast<size_t>(nsr) + 1);
  Index off = 0;
  for (Index i = 0; i < nsr; ++i) {
    const Index r = snk_row_[i];
    snk_start_[i] = off;
    const Index c = cnt[r];
    cnt[r] = off;
    off += c;
  }
  snk_start_[nsr] = off;
  snk_j_.resize(off);
  snk_u_.resize(off);
  snk_of_ucol_.assign(u_col_index_.size(), -1);
  // And by columns: each internal step's sink entries in its column's order.
  snk_c_start_.resize(static_cast<size_t>(nu) + 1);
  snk_c_start_[0] = 0;
  for (Index j = 0; j < nu; ++j) snk_c_start_[j + 1] = snk_c_start_[j] + snk_cnt_[j];
  snk_c_row_.resize(off);
  snk_c_u_.resize(off);
  snk_c_of_e_.resize(off);
  for (Index j = nu - 1; j >= 0; --j) {
    const Index s = ucol_steps_[j];
    Index q = snk_c_start_[j];
    for (Index p = cs[s]; p < cs[s + 1]; ++p) {
      const Index r = ci[p];
      if (cnt[r] < 0) continue;  // internal
      const Index e = cnt[r]++;
      const double u = u_col_value_[p];
      snk_j_[e] = j;
      snk_u_[e] = u;
      snk_of_ucol_[p] = e;
      snk_c_row_[q] = r;
      snk_c_u_[q] = u;
      snk_c_of_e_[e] = q;
      ++q;
    }
  }
}

// ---- The K vectors of the dense solves, as the loops see them ----
// The dense solves (ftran_dense_w, ftran_dense_u_w) run on K vectors at once through a type W like this one: per
// row r a value of each vector (V), and the operations of the loops, each the same per vector: load, store, any
// (some value is nonzero), axpy (w[r] -= u * b), fms (acc -= u * x), div_nz (each nonzero value divided, a zero
// keeps its sign), div_all, dot_sub. The loads of all K values come before the stores (the vectors are distinct).
namespace {

// K separate arrays (the callers' vectors as they are).
template <int K>
struct SepLanes {
  static constexpr int kK = K;
  double* w[K];
  struct V {
    double x[K];
  };
  V load(Index r) const {
    V b;
    for (int k = 0; k < K; ++k) b.x[k] = w[k][r];
    return b;
  }
  void store(Index r, const V& b) const {
    for (int k = 0; k < K; ++k) w[k][r] = b.x[k];
  }
  double get(Index r, int k) const { return w[k][r]; }
  void set(Index r, int k, double x) const { w[k][r] = x; }
  static V make(const double* a) {
    V b;
    for (int k = 0; k < K; ++k) b.x[k] = a[k];
    return b;
  }
  static V loadx(const double* x) { return make(x); }
  static void storex(double* x, const V& b) {
    for (int k = 0; k < K; ++k) x[k] = b.x[k];
  }
  static bool any(const V& b) {
    bool a = false;
    for (int k = 0; k < K; ++k) a |= b.x[k] != 0.0;
    return a;
  }
  static void div_nz(V& b, double d) {
    for (int k = 0; k < K; ++k)
      if (b.x[k] != 0.0) b.x[k] /= d;
  }
  void div_all(Index r, double d) const {
    for (int k = 0; k < K; ++k) w[k][r] /= d;
  }
  void axpy(Index r, double u, const V& b) const {
    for (int k = 0; k < K; ++k) w[k][r] -= u * b.x[k];
  }
  static void fms(V& acc, double u, const V& x) {
    for (int k = 0; k < K; ++k) acc.x[k] -= u * x.x[k];
  }
  // w[r] -= the dot product of (val, idx) with w, per vector.
  void dot_sub(Index r, const double* val, const Index* idx, Index n) const {
    for (int k = 0; k < K; ++k) w[k][r] -= dot_gather(val, idx, w[k], n);
  }
};

}  // namespace

template <int K>
void LuFactor::ftran_dense_u(double* const* v, bool normalized, int site) const {
  SepLanes<K> w;
  for (int k = 0; k < K; ++k) w.w[k] = v[k];
  ftran_dense_u_w(w, normalized, site);
}

template <class W>
void LuFactor::ftran_dense_u_w(const W& w, bool normalized, int site) const {
  constexpr int K = W::kK;
  using V = typename W::V;
  const char* dead = step_dead_.data();
  const Index nu = static_cast<Index>(ucol_steps_.size());
  // The arrays as locals: a store into the vectors cannot change these pointers, so the loops keep them in
  // registers (read through the members, every pointer was loaded again after each store, the vectors' too).
  const Index* const ucs = ucol_steps_.data();
  const Index* const prow = piv_row_.data();
  const double* const pval = piv_val_.data();
  const Index* const ucst = u_col_start_.data();
  const Index* const uci = u_col_index_.data();
  const double* const ucv = u_col_value_.data();
  // Step s of the column loop: the values at its pivot row, each nonzero one divided by the pivot and stored
  // (a zero keeps its sign and is not divided), then the column applied to every vector, +-0 ones included.
  // False if all are zero. (The vectors are distinct: reading all of them before the stores reads the same
  // values as the order load, store, load.)
  const auto pivot = [&](Index s, V& b) {
    const Index pr = prow[s];
    b = w.load(pr);
    if (!W::any(b)) return false;
    W::div_nz(b, pval[s]);
    w.store(pr, b);
    return true;
  };
  // The sink paths leave the sign of a zero result open (see below): only for normalized callers.
  bool sinks = normalized && sink_solves;
  if (sinks && !snk_built_) build_sinks();
  sinks = sinks && snk_use_;
  // The sweep visits every sink entry, the column copy only those of the steps applied: the sweep when most
  // apply (its cost per entry is about 0.6 of the column loop's for one vector, 0.5 for two or three;
  // thresholds from opm2, supportcase10 and ns1760995 by tenths of the applied share). The column copy is the
  // column loop's work in two passes over the steps: it only saves the solve that turns out to fall short. A
  // kind of solve whose last solve fell short runs the column loop, counting the sink entries applied, and takes
  // the sink path again once one reaches the threshold (mc11's node LPs: 85% of the dense U solves fell short,
  // nearly every one after one that had; one kind alternating with another of the same K, as dano3_5's, needs
  // the site).
  const int thr = K == 1 ? 85 : 40;
  // A column's entries (pos(q), q in [q, qe)) applied with values b: its rows are distinct (one entry per row of
  // U), so the loads of four rows may precede their stores; each row gets the same one operation.
  const auto scatter = [&](Index q, Index qe, const auto& pos, const V& b) {
    for (; q + 4 <= qe; q += 4) {
      const Index p0 = pos(q), p1 = pos(q + 1), p2 = pos(q + 2), p3 = pos(q + 3);
      const Index r0 = uci[p0], r1 = uci[p1], r2 = uci[p2], r3 = uci[p3];
      V x0 = w.load(r0), x1 = w.load(r1), x2 = w.load(r2), x3 = w.load(r3);
      W::fms(x0, ucv[p0], b);
      W::fms(x1, ucv[p1], b);
      W::fms(x2, ucv[p2], b);
      W::fms(x3, ucv[p3], b);
      w.store(r0, x0);
      w.store(r1, x1);
      w.store(r2, x2);
      w.store(r3, x3);
    }
    for (; q < qe; ++q) {
      const Index p = pos(q);
      w.axpy(uci[p], ucv[p], b);
    }
  };
  const auto column_loop = [&]<bool Count>() {
    const Index* sc = snk_cnt_.data();
    long long applied = 0;
    for (Index t = nu - 1; t >= 0; --t) {
      const Index s = ucs[t];
      V b;
      if (dead[s] || !pivot(s, b)) continue;
      if constexpr (Count) applied += sc[t];
      scatter(ucst[s], ucst[s + 1], [](Index p) { return p; }, b);
    }
    return applied;
  };
  if (lptrace::on(2)) [[unlikely]]
    lptrace::t_path |= !sinks ? unsigned{lptrace::kUCol} : snk_low_[site] ? unsigned{lptrace::kUCount} : 0u;
  if (!sinks) {
    column_loop.template operator()<false>();
  } else if (snk_low_[site]) {
    const long long applied = column_loop.template operator()<true>();
    snk_low_[site] = 100 * applied < thr * snk_total_;
    ++snk_paths_[2];
  } else {
    // The column loop on the internal entries; xs[t]: step t's values if it was applied, else +0.
    SolveScratch& S = scratch();
    S.ensure_sink(static_cast<size_t>(nu));
    double* xs = S.snk_x.data();
    long long applied = 0;  // the sink entries of the steps applied
    const Index* const sc = snk_cnt_.data();
    const Index* const ist = uci_start_.data();
    const Index* const ipos = uci_pos_.data();
    const double zero[K] = {};
    for (Index t = nu - 1; t >= 0; --t) {
      const Index s = ucs[t];
      double* const xt = xs + static_cast<size_t>(t) * K;
      W::storex(xt, W::make(zero));
      V b;
      if (dead[s] || !pivot(s, b)) continue;
      applied += sc[t];
      W::storex(xt, b);
      scatter(ist[t], ist[t + 1], [ipos](Index q) { return ipos[q]; }, b);
    }
    const bool sweep = 100 * applied >= thr * snk_total_;
    snk_low_[site] = !sweep;
    ++snk_paths_[sweep ? 0 : 1];
    if (lptrace::on(2)) [[unlikely]]
      lptrace::t_path |= sweep ? lptrace::kUSweep : lptrace::kUCopy;
    if (sweep) {
      // The sink rows, each in one pass in the column loop's order. Branch-free: the steps not applied have values
      // +0 here (u * +0 leaves a sum unchanged, up to the sign of a zero result, which the normalizing caller
      // turns into +0).
      const Index nsr = static_cast<Index>(snk_row_.size());
      const Index* st = snk_start_.data();
      const Index* sj = snk_j_.data();
      const double* su = snk_u_.data();
      const Index* sr = snk_row_.data();
      // The rows with 1-4 entries: a fixed count per group, no branch per row.
      const auto group = [&]<int C>(Index g0, Index g1) {
        const Index e0 = g0 < g1 ? st[g0] : 0;
        for (Index i = g0; i < g1; ++i) {
          const Index r = sr[i];
          const Index e = e0 + (i - g0) * C;
          V acc = w.load(r);
          for (int c = 0; c < C; ++c) W::fms(acc, su[e + c], W::loadx(xs + static_cast<size_t>(sj[e + c]) * K));
          w.store(r, acc);
        }
      };
      group.template operator()<1>(snk_grp_[0], snk_grp_[1]);
      group.template operator()<2>(snk_grp_[1], snk_grp_[2]);
      group.template operator()<3>(snk_grp_[2], snk_grp_[3]);
      group.template operator()<4>(snk_grp_[3], snk_grp_[4]);
      for (Index i = snk_grp_[4]; i < nsr; ++i) {
        const Index r = sr[i];
        V acc = w.load(r);
        for (Index e = st[i], ee = st[i + 1]; e < ee; ++e)
          W::fms(acc, su[e], W::loadx(xs + static_cast<size_t>(sj[e]) * K));
        w.store(r, acc);
      }
    } else {
      // The column loop on the sink entries of the steps applied (a copy without the internal entries): exactly
      // the column loop's operations on these rows.
      const Index* cst = snk_c_start_.data();
      const Index* crow = snk_c_row_.data();
      const double* cu = snk_c_u_.data();
      for (Index t = nu - 1; t >= 0; --t) {
        const V b = W::loadx(xs + static_cast<size_t>(t) * K);  // in registers: the stores below cannot change it
        if (!W::any(b)) continue;  // also a dead step (its values stay +0)
        for (Index q = cst[t], qe = cst[t + 1]; q < qe; ++q) w.axpy(crow[q], cu[q], b);
      }
    }
  }
  for (const Index s : ucol_div_steps_) {
    if (dead[s]) continue;
    w.div_all(prow[s], pval[s]);
  }
}

// ---- Dense joint ftran of K right-hand sides (row space, in place) ----
template <int K>
void LuFactor::ftran_dense(double* const* v, bool spike, bool normalized, int site) const {
  SepLanes<K> w;
  for (int k = 0; k < K; ++k) w.w[k] = v[k];
  ftran_dense_w(w, spike, normalized, site);
}

template <class W>
void LuFactor::ftran_dense_w(const W& w, bool spike, bool normalized, int site) const {
  constexpr int K = W::kK;
  using V = typename W::V;
  SolveScratch& S = scratch();
  double a[K];
  // The arrays as locals, as in ftran_dense_u_w.
  const Index* const prow = piv_row_.data();
  const double* const pval = piv_val_.data();
  // L etas.
  {
    const Index ng = static_cast<Index>(l_step_.size());
    const Index* const lstep = l_step_.data();
    const Index* const lst = l_start_.data();
    const Index* const li = l_index_.data();
    const double* const lv = l_value_.data();
    for (Index g = 0; g < ng; ++g) {
      const V b = w.load(prow[lstep[g]]);
      if (!W::any(b)) continue;
      for (Index p = lst[g], pe = lst[g + 1]; p < pe; ++p) w.axpy(li[p], lv[p], b);
    }
  }
  const Index n = dense_n_, db = dense_begin_;
  double* x[K];
  for (int k = 0; k < K; ++k) x[k] = S.dense_x.data() + static_cast<size_t>(k) * n;
  if (n > 0) {
    // Dense L block (its rows are only touched by earlier steps).
    const Index* rows = prow + db;
    bool any = false;
    for (int k = 0; k < K; ++k)
      for (Index i = 0; i < n; ++i) any |= (x[k][i] = w.get(rows[i], k)) != 0.0;
    if (any) {
      for (Index b = 0; b < n; ++b) {
        bool nz = false;
        for (int k = 0; k < K; ++k) nz |= (a[k] = x[k][b]) != 0.0;
        if (!nz) continue;
        const double* col = &dense_lu_[static_cast<size_t>(b) * n];
        for (int k = 0; k < K; ++k) {
          if (a[k] == 0.0) continue;
          double* xk = x[k];
          const double ak = a[k];
          for (Index i = b + 1; i < n; ++i) xk[i] -= col[i] * ak;
        }
      }
      for (int k = 0; k < K; ++k)
        for (Index i = 0; i < n; ++i) w.set(rows[i], k, x[k][i]);
    }
  }
  // Forrest-Tomlin row etas.
  {
    const Index nr = static_cast<Index>(r_row_.size());
    const Index* const rr = r_row_.data();
    const Index* const rst = r_start_.data();
    const Index* const ri = r_index_.data();
    const double* const rv = r_value_.data();
    for (Index e = 0; e < nr; ++e) {
      const Index q0 = rst[e];
      w.dot_sub(rr[e], rv + q0, ri + q0, rst[e + 1] - q0);
    }
  }
  if (spike && forrest_tomlin && !ft_off_) {
    // An exact copy of v[0], kept sparse: blocks of 8 rows with a nonzero are copied and listed in
    // ascending order (zero elsewhere), so the update reads only those (same entries, same order as
    // a scan of all m rows). The list is written into the scratch (m entries) and copied once.
    if (spike_all_) std::fill(spike_.begin(), spike_.end(), 0.0);
    else for (Index i : spike_idx_) spike_[i] = 0.0;
    double* sp = spike_.data();
    Index* const out = S.idx.data();
    const Index m = m_;
    Index cnt = 0, i = 0;
    for (; i + 8 <= m; i += 8) {
      bool any = false;
      for (int k = 0; k < 8; ++k) any |= w.get(i + k, 0) != 0.0;
      if (!any) continue;
      for (int k = 0; k < 8; ++k) sp[i + k] = w.get(i + k, 0), out[cnt + k] = i + k;
      cnt += 8;
    }
    for (; i < m; ++i) {
      const double x0 = w.get(i, 0);
      if (x0 == 0.0) continue;
      sp[i] = x0;
      out[cnt++] = i;
    }
    spike_idx_.assign(out, out + cnt);
    spike_all_ = false;
    spike_ok_ = true;
  }
  // The steps of U with a column of their own (and the product-form etas): the values at the pivot row, each
  // nonzero one divided by the pivot and stored (a zero keeps its sign and is not divided), false if all are
  // zero (the vectors are distinct: reading all of them before the stores reads the same values as load, store,
  // load).
  const auto pivot = [&](Index pr, double d, V& b) {
    b = w.load(pr);
    if (!W::any(b)) return false;
    W::div_nz(b, d);
    w.store(pr, b);
    return true;
  };
  // U back substitution in place. Forrest-Tomlin steps come last (column-wise),
  // then the live steps of the fresh factorization.
  const char* dead = step_dead_.data();
  {
    const Index* const fst = ft_col_start_.data();
    const Index* const flen = ft_col_len_.data();
    const Index* const fi = ft_col_index_.data();
    const double* const fv = ft_col_value_.data();
    const Index s0 = m0_;
    for (Index t = static_cast<Index>(ft_row_.size()) - 1; t >= 0; --t) {
      const Index s = s0 + t;
      V b;
      if (dead[s] || !pivot(prow[s], pval[s], b)) continue;
      for (Index p = fst[t], e = p + flen[t]; p < e; ++p) w.axpy(fi[p], fv[p], b);
    }
  }
  // The dense block (its steps come after all sparse ones), then the sparse steps with a nonempty U
  // column backward, then the divisions of the steps with an empty column (nothing reads them).
  if (n > 0) {
    const Index* const rows = prow + db;
    const double* const piv = pval + db;
    const Index* const ucst = u_col_start_.data() + db;
    const Index* const uci = u_col_index_.data();
    const double* const ucv = u_col_value_.data();
    for (int k = 0; k < K; ++k)
      for (Index i = 0; i < n; ++i) x[k][i] = w.get(rows[i], k);
    for (Index i = n - 1; i >= 0; --i) {
      bool nz = false;
      for (int k = 0; k < K; ++k) {
        a[k] = x[k][i] / piv[i];
        w.set(rows[i], k, a[k]);
        nz |= a[k] != 0.0;
      }
      if (!nz) continue;
      const double* col = &dense_lu_[static_cast<size_t>(i) * n];
      for (int k = 0; k < K; ++k) {
        if (a[k] == 0.0) continue;
        double* xk = x[k];
        const double ak = a[k];
        for (Index b = 0; b < i; ++b) xk[b] -= col[b] * ak;
      }
      const V ab = W::make(a);
      for (Index p = ucst[i], pe = ucst[i + 1]; p < pe; ++p) w.axpy(uci[p], ucv[p], ab);
    }
  }
  ftran_dense_u_w(w, normalized, site);
  // Product-form etas.
  {
    const Index ne = static_cast<Index>(eta_pos_.size());
    const Index* const ep = eta_pos_.data();
    const double* const epiv = eta_pivot_.data();
    const Index* const est = eta_start_.data();
    const Index* const ei = eta_index_.data();
    const double* const evl = eta_value_.data();
    for (Index e = 0; e < ne; ++e) {
      V b;
      if (!pivot(ep[e], epiv[e], b)) continue;
      for (Index q = est[e], qe = est[e + 1]; q < qe; ++q) w.axpy(ei[q], evl[q], b);
    }
  }
}

// ---- Single right-hand side ftran, hyper-sparse where possible (row space, in place) ----
void LuFactor::ftran_hyper(HVector& v, bool spike, int site) const {
  SolveScratch& S = scratch();
  double* x = v.dense.data();
  NzList L{v.nz.data(), 0, true, S.inlist.data(), S.new_in()};
  for (Index k = 0; k < v.count; ++k) L.add(v.nz[k]);  // also drops duplicates
  const Index limit = hyper_limit();
  // L etas.
  if (reach(lgrp_of_row_.data(), l_start_.data(), l_index_.data(), L.list, L.count, limit)) {
    const Index* order = S.order.data();
    for (Index k = S.norder - 1; k >= 0; --k) {
      const Index pr = order[k];
      const double a = x[pr];
      if (a == 0.0) continue;
      const Index g = lgrp_of_row_[pr];
      for (Index p = l_start_[g]; p < l_start_[g + 1]; ++p) x[l_index_[p]] -= l_value_[p] * a;
    }
  } else {
    if (lptrace::on(2)) [[unlikely]]
      lptrace::t_path |= lptrace::kFail1;
    L.valid = false;
    const Index ng = static_cast<Index>(l_step_.size());
    for (Index g = 0; g < ng; ++g) {
      const double a = x[piv_row_[l_step_[g]]];
      if (a == 0.0) continue;
      for (Index p = l_start_[g]; p < l_start_[g + 1]; ++p) x[l_index_[p]] -= l_value_[p] * a;
    }
  }
  const Index n = dense_n_, db = dense_begin_;
  if (n > 0) {
    const Index* rows = piv_row_.data() + db;
    double* d = S.dense_x.data();
    bool any = false;
    for (Index i = 0; i < n; ++i) any |= (d[i] = x[rows[i]]) != 0.0;
    if (any) {
      for (Index b = 0; b < n; ++b) {
        const double a = d[b];
        if (a == 0.0) continue;
        const double* col = &dense_lu_[static_cast<size_t>(b) * n];
        for (Index i = b + 1; i < n; ++i) d[i] -= col[i] * a;
      }
      for (Index i = 0; i < n; ++i) {
        x[rows[i]] = d[i];
        L.add(rows[i]);
      }
    }
  }
  const Index nr = static_cast<Index>(r_row_.size());
  for (Index e = 0; e < nr; ++e) {
    const Index q0 = r_start_[e], len = r_start_[e + 1] - q0;
    const double dv = dot_gather(r_value_.data() + q0, r_index_.data() + q0, x, len);
    if (dv == 0.0) continue;
    x[r_row_[e]] -= dv;
    L.add(r_row_[e]);
  }
  if (spike && forrest_tomlin && !ft_off_) {
    if (spike_all_) {
      std::fill(spike_.begin(), spike_.end(), 0.0);
    } else {
      for (Index i : spike_idx_) spike_[i] = 0.0;
    }
    if (L.valid) {
      spike_idx_.assign(L.list, L.list + L.count);
      for (Index i : spike_idx_) spike_[i] = x[i];
      spike_all_ = false;
    } else {
      std::copy_n(x, m_, spike_.data());
      spike_all_ = true;
    }
    spike_ok_ = true;
  }
  // U: Forrest-Tomlin steps (last), the dense block, then the sparse steps of the fresh factorization.
  const char* dead = step_dead_.data();
  for (Index t = static_cast<Index>(ft_row_.size()) - 1; t >= 0; --t) {
    const Index s = m0_ + t;
    if (dead[s]) continue;
    const Index pr = piv_row_[s];
    double a = x[pr];
    if (a == 0.0) continue;
    a /= piv_val_[s];
    x[pr] = a;
    for (Index p = ft_col_start_[t], e = p + ft_col_len_[t]; p < e; ++p) {
      const Index r = ft_col_index_[p];
      x[r] -= ft_col_value_[p] * a;
      L.add(r);
    }
  }
  if (n > 0) {
    double* d = S.dense_x.data();
    bool any = false;
    for (Index i = 0; i < n; ++i) any |= (d[i] = x[piv_row_[db + i]]) != 0.0;
    if (any) {
      for (Index i = n - 1; i >= 0; --i) {
        const double a = d[i] / piv_val_[db + i];
        x[piv_row_[db + i]] = a;
        L.add(piv_row_[db + i]);
        if (a == 0.0) continue;
        const double* col = &dense_lu_[static_cast<size_t>(i) * n];
        for (Index b = 0; b < i; ++b) d[b] -= col[b] * a;
        for (Index p = u_col_start_[db + i]; p < u_col_start_[db + i + 1]; ++p) {
          x[u_col_index_[p]] -= u_col_value_[p] * a;
          L.add(u_col_index_[p]);
        }
      }
    }
  }
  // With sink_solves the search leaves out the sinks (no edges: the same rows reached, appended to the list in the
  // same order, and the same order of the other nodes). A sink's processing, a division by its pivot, needs only
  // the U entries of the nodes before it in that order, which are all U entries in its row: it is done after the
  // loop (every row reached is in the list), on the same value.
  const Index* ugmap = sink_solves ? ucol_gmap_.data() : ustep_of_row_.data();
  if (L.valid && reach(ugmap, u_col_start_.data(), u_col_index_.data(), L.list, L.count, limit)) {
    const Index* order = S.order.data();
    for (Index k = S.norder - 1; k >= 0; --k) {
      const Index pr = order[k];
      double a = x[pr];
      if (a == 0.0) continue;
      const Index s = ustep_of_row_[pr];
      a /= piv_val_[s];
      x[pr] = a;
      for (Index p = u_col_start_[s]; p < u_col_start_[s + 1]; ++p) x[u_col_index_[p]] -= u_col_value_[p] * a;
    }
    if (sink_solves) {
      for (Index k = 0; k < L.count; ++k) {
        const Index r = L.list[k];
        if (ugmap[r] == -2 && x[r] != 0.0) x[r] /= piv_val_[ustep_of_row_[r]];
      }
    }
  } else {
    if (lptrace::on(2) && L.valid) [[unlikely]]
      lptrace::t_path |= lptrace::kFail2;
    L.valid = false;
    double* const vx[1] = {x};
    ftran_dense_u<1>(vx, true, site);  // the list is rebuilt below
  }
  const Index ne = static_cast<Index>(eta_pos_.size());
  for (Index e = 0; e < ne; ++e) {
    const Index p = eta_pos_[e];
    double a = x[p];
    if (a == 0.0) continue;
    a /= eta_pivot_[e];
    x[p] = a;
    for (Index q = eta_start_[e]; q < eta_start_[e + 1]; ++q) {
      x[eta_index_[q]] -= eta_value_[q] * a;
      L.add(eta_index_[q]);
    }
  }
  if (L.valid) {
    Index c = 0;
    for (Index k = 0; k < L.count; ++k) {
      const Index i = L.list[k];
      if (std::abs(x[i]) > kDrop) {
        L.list[c++] = i;
      } else {
        x[i] = 0.0;
      }
    }
    v.count = c;
  } else {
    v.rebuild_index();
  }
}

// ---- btran (row space, in place): PF etas, U^T, Forrest-Tomlin steps, R^T, L^T ----
// part 1: only the first half (PF etas, U^T, Forrest-Tomlin steps); part 2: only the second (R^T, L^T).
long long LuFactor::reached_steps_solves() { return scratch().reached_solves; }

Index LuFactor::first_step(const Index* rows, Index count) const {
  Index s = m_;
  for (Index k = 0; k < count; ++k) s = std::min(s, orig_step_of_row_[rows[k]]);
  return s;
}

bool LuFactor::btran_rows(double* x, Index* list, Index& count, int part, Index nin, bool keep_u) const {
  SolveScratch& S = scratch();
  const bool listed = count >= 0;
  NzList L{list, 0, listed, S.inlist.data(), S.new_in()};
  if (L.valid) {
    const Index c0 = count;
    for (Index k = 0; k < c0; ++k) L.add(list[k]);
  }
  if (listed || part == 2 || !btran_reached_steps) nin = -1;
  // Without a list: the first step of a row that may be nonzero (with nin), else 0.
  Index ufrom = nin >= 0 ? first_step(list, nin) : 0;
  const Index limit = hyper_limit();
  const Index n = dense_n_, db = dense_begin_;
  if (part != 2) {
    for (Index e = static_cast<Index>(eta_pos_.size()) - 1; e >= 0; --e) {
      const Index p = eta_pos_[e];
      const Index q0 = eta_start_[e];
      const double a = (x[p] - dot_gather(eta_value_.data() + q0, eta_index_.data() + q0, x, eta_start_[e + 1] - q0)) /
                       eta_pivot_[e];
      x[p] = a;
      if (a != 0.0) {
        L.add(p);
        ufrom = std::min(ufrom, orig_step_of_row_[p]);
        if (nin >= 0) {
          if (nin < m_) list[nin++] = p;
          else nin = -1;
        }
      }
    }
    // keep_u without a list: the rows of the steps the U stage gives a value, rec[0..nrec), as the bitmap below and
    // the dense block and Forrest-Tomlin steps take them (one entry per step: at most piv_row_.size(); with a list
    // at most m_). The dense loops leave out the sparse steps without U row entries and pivot 1, whose rows may
    // still be nonzero: there nrec becomes -1 (nothing kept).
    Index* rec = nullptr;
    Index nrec = -1;
    if (keep_u) [[unlikely]] {
      const size_t cap = std::max(piv_row_.size(), static_cast<size_t>(m_));
      if (ueta_index_.size() < cap) {
        ueta_index_.resize(cap);
        ueta_value_.resize(cap);
      }
      rec = ueta_index_.data();
      nrec = 0;
    }
    // U^T: sparse steps of the fresh factorization in order (each scatters its U row into later steps).
    const Index lin = L.count;  // the rows that may be nonzero (with a list)
    if (L.valid && reach(ustep_of_row_.data(), u_row_start_.data(), u_row_index_.data(), L.list, L.count, limit)) {
      const Index* order = S.order.data();
      for (Index k = S.norder - 1; k >= 0; --k) {
        const Index pr = order[k];
        double a = x[pr];
        if (a == 0.0) continue;
        const Index s = ustep_of_row_[pr];
        a /= piv_val_[s];
        x[pr] = a;
        for (Index p = u_row_start_[s]; p < u_row_start_[s + 1]; ++p) x[u_row_index_[p]] -= u_row_value_[p] * a;
      }
    } else {
      if (lptrace::on(2) && L.valid) [[unlikely]]
        lptrace::t_path |= lptrace::kFail1;
      L.valid = false;
      // The dense loops, on the steps that can change a value (the others would skip their zero, or divide it, whose
      // sign then may differ: for callers that drop tiny values, see btran_rows' declaration). A step's U row reaches
      // only rows of later steps: before the first step of a row that may be nonzero, every row stays zero.
      if (listed && btran_reached_steps) ufrom = first_step(list, lin);
      const char* dead = step_dead_.data();
      const auto it0 = std::lower_bound(urow_steps_.begin(), urow_steps_.end(), ufrom);
      const Index swept = static_cast<Index>(urow_steps_.end() - it0);
      // Usually (a unit vector: a DSE weight, the row of the leaving variable) only a few of those steps are reached
      // from the rows that may be nonzero. Their steps get a bit in a bitmap that is read from the front, smallest
      // step first, as the loops would take them (the same operations in the same order: a step's U row reaches only
      // later steps, so a row's value is final when its step comes up). Past an eighth of the steps done, the loops
      // take over after the last one.
      bool done = false;
      if (nin >= 0 && swept >= 128) {
        const size_t nw = static_cast<size_t>(m0_) / 64 + 1;  // m0_ >= m_ after remove_rows
        if (S.step_bits.size() < nw) S.step_bits.assign(nw, 0);
        ++S.reached_solves;
        uint64_t* W = S.step_bits.data();
        const Index* ustep = ustep_of_row_.data();
        Index smin = m0_;
        auto mark = [&](Index r) {
          const Index s = ustep[r];  // -1: not a sparse step of U (dense block, Forrest-Tomlin, added row)
          if (s >= 0 && !dead[s]) W[s >> 6] |= uint64_t{1} << (s & 63);
          return s;
        };
        for (Index k = 0; k < nin; ++k) {
          const Index s = mark(list[k]);
          if (s >= 0) smin = std::min(smin, s);
        }
        Index budget = swept / 8;
        size_t w = static_cast<size_t>(smin) >> 6;
        for (; w < nw; ++w) {
          while (W[w] != 0 && budget > 0) {
            --budget;
            const Index s = static_cast<Index>(w * 64 + static_cast<size_t>(std::countr_zero(W[w])));
            W[w] &= W[w] - 1;
            ufrom = s + 1;
            const Index pr = piv_row_[s];
            double a = x[pr];
            if (a == 0.0) continue;
            a /= piv_val_[s];  // a step without U row entries: the division of the second loop below
            x[pr] = a;
            if (nrec >= 0) [[unlikely]]
              rec[nrec++] = pr;
            for (Index p = u_row_start_[s]; p < u_row_start_[s + 1]; ++p) {
              const Index c = u_row_index_[p];
              x[c] -= u_row_value_[p] * a;  // keep the form of the loop below: one fused multiply-subtract (fmsub)
              mark(c);
            }
          }
          if (W[w] != 0) break;  // budget spent: the bits left are all of steps after ufrom
        }
        done = w >= nw;
        if (!done) std::fill(W + w, W + nw, uint64_t{0});
      }
      if (!done) {
        nrec = -1;
        for (auto it = std::lower_bound(it0, urow_steps_.end(), ufrom); it != urow_steps_.end(); ++it) {
          const Index k = *it;
          if (dead[k]) continue;
          const Index pr = piv_row_[k];
          double a = x[pr];
          if (a == 0.0) continue;
          a /= piv_val_[k];
          x[pr] = a;
          for (Index p = u_row_start_[k]; p < u_row_start_[k + 1]; ++p) x[u_row_index_[p]] -= u_row_value_[p] * a;
        }
        for (auto it = std::lower_bound(urow_div_steps_.begin(), urow_div_steps_.end(), ufrom);
             it != urow_div_steps_.end(); ++it)
          if (!dead[*it]) x[piv_row_[*it]] /= piv_val_[*it];
      }
    }
    // Dense block (no sparse U row entries: nothing to scatter).
    if (n > 0) {
      double* d = S.dense_x.data();
      bool any = false;
      for (Index a = 0; a < n; ++a) any |= (d[a] = x[piv_row_[db + a]]) != 0.0;
      if (any) {
        for (Index a = 0; a < n; ++a) {
          const double* col = &dense_lu_[static_cast<size_t>(a) * n];
          d[a] = (d[a] - dot(col, d, a)) / piv_val_[db + a];
        }
        for (Index a = 0; a < n; ++a) {
          x[piv_row_[db + a]] = d[a];
          L.add(piv_row_[db + a]);
          // A dead step of the block (ft_dense) passes its row's value through: the row belongs to the Forrest-Tomlin
          // step that replaced it, which records it below when its value is nonzero (recording it here too would
          // list it twice: T-0257's review). The reach's list (L) holds each row once anyway.
          if (nrec >= 0) [[unlikely]] {
            if (!step_dead_[db + a]) rec[nrec++] = piv_row_[db + a];
            else ueta_dead_dense_ += !L.valid;
          }
        }
      }
    }
    // Forrest-Tomlin steps: their U columns hold rows of earlier steps.
    const Index na = static_cast<Index>(ft_row_.size());
    for (Index t = 0; t < na; ++t) {
      const Index k = m0_ + t;
      if (step_dead_[k]) continue;
      const Index q0 = ft_col_start_[t], pr = piv_row_[k];
      const double a =
          (x[pr] - dot_gather(ft_col_value_.data() + q0, ft_col_index_.data() + q0, x, ft_col_len_[t])) / piv_val_[k];
      x[pr] = a;
      if (a != 0.0) {
        L.add(pr);
        if (nrec >= 0) [[unlikely]]
          rec[nrec++] = pr;
      }
    }
    if (keep_u) [[unlikely]] {
      // y = U^-T x for eta_from_btran: its nonzeros, from the list of rows that may be nonzero (the reach) or the
      // recorded rows (the bitmap; compacted in place), else none (ueta_count_ -1: the dense loops ran).
      ueta_path_ = L.valid ? 1 : nrec >= 0 ? 2 : 0;
      const Index* src = L.valid ? L.list : rec;
      const Index nk = L.valid ? L.count : nrec;
      Index c = 0;
      for (Index k = 0; k < nk; ++k) {
        const Index i = src[k];
        const double a = x[i];
        if (a == 0.0) continue;
        ueta_index_[c] = i;
        ueta_value_[c] = a;
        ++c;
      }
      ueta_count_ = nk >= 0 ? c : -1;
    }
  }
  if (part == 1) {
    count = L.count;
    return L.valid;
  }
  // Forrest-Tomlin row etas transposed, in reverse order.
  for (Index e = static_cast<Index>(r_row_.size()) - 1; e >= 0; --e) {
    const double a = x[r_row_[e]];
    if (a == 0.0) continue;
    for (Index q = r_start_[e]; q < r_start_[e + 1]; ++q) {
      x[r_index_[q]] -= r_value_[q] * a;
      L.add(r_index_[q]);
    }
  }
  // L^T: the dense block first (its rows receive contributions only from each other), then the groups.
  if (n > 0) {
    const Index* rows = piv_row_.data() + db;
    double* d = S.dense_x.data();
    bool any = false;
    for (Index a = 0; a < n; ++a) any |= (d[a] = x[rows[a]]) != 0.0;
    if (any) {
      for (Index b = n - 1; b >= 0; --b) {
        const double* col = &dense_lu_[static_cast<size_t>(b) * n];
        d[b] -= dot(col + b + 1, d + b + 1, n - b - 1);
      }
      for (Index a = 0; a < n; ++a) {
        x[rows[a]] = d[a];
        L.add(rows[a]);
      }
    }
  }
  if (L.valid && reach(lrgrp_of_row_.data(), lr_start_.data(), lr_index_.data(), L.list, L.count, limit)) {
    const Index* order = S.order.data();
    for (Index k = S.norder - 1; k >= 0; --k) {
      const Index r = order[k];
      const double a = x[r];
      if (a == 0.0) continue;
      const Index g = lrgrp_of_row_[r];
      for (Index p = lr_start_[g]; p < lr_start_[g + 1]; ++p) x[lr_index_[p]] -= lr_value_[p] * a;
    }
  } else {
    if (lptrace::on(2) && L.valid) [[unlikely]]
      lptrace::t_path |= lptrace::kFail2;
    L.valid = false;
    for (Index g = static_cast<Index>(lr_row_.size()) - 1; g >= 0; --g) {
      const double a = x[lr_row_[g]];
      if (a == 0.0) continue;
      for (Index p = lr_start_[g]; p < lr_start_[g + 1]; ++p) x[lr_index_[p]] -= lr_value_[p] * a;
    }
  }
  count = L.count;
  return L.valid;
}

// Row space -> position space for a vector with a valid index list.
void LuFactor::to_positions(HVector& v) const {
  if (identity_) return;
  double* t = scratch().tmp.data();
  double* x = v.dense.data();
  for (Index k = 0; k < v.count; ++k) {
    const Index r = v.nz[k], p = pos_of_row_[r];
    t[p] = x[r];
    x[r] = 0.0;
    v.nz[k] = p;
  }
  for (Index k = 0; k < v.count; ++k) {
    const Index p = v.nz[k];
    x[p] = t[p];
    t[p] = 0.0;
  }
}

void LuFactor::from_positions(HVector& v) const {
  if (identity_) return;
  double* t = scratch().tmp.data();
  double* x = v.dense.data();
  for (Index k = 0; k < v.count; ++k) {
    const Index p = v.nz[k], r = row_of_pos_[p];
    t[r] = x[p];
    x[p] = 0.0;
    v.nz[k] = r;
  }
  for (Index k = 0; k < v.count; ++k) {
    const Index r = v.nz[k];
    x[r] = t[r];
    t[r] = 0.0;
  }
}

void LuFactor::ftran(std::vector<double>& v) const {
  check_dim(v.size(), m_, "ftran");
  scratch().ensure(m_, dense_n_);
  if (lptrace::on(2)) [[unlikely]]
    lptrace::t_path = 0;
  double* vs[1] = {v.data()};
  ftran_dense<1>(vs, true);
  if (!identity_) {
    std::vector<double>& t = scratch().tmp;
    for (Index p = 0; p < m_; ++p) t[p] = v[row_of_pos_[p]];
    std::copy_n(t.data(), m_, v.data());
    std::fill_n(t.data(), m_, 0.0);
  }
  if (lptrace::on(2)) [[unlikely]] {
    Index c = 0;
    const uint64_t h = lptrace::dvec(v.data(), m_, &c);
    lptrace::line("ftd p=%s c=%d h=%016llx", lptrace::path_name(lptrace::t_path), c, static_cast<unsigned long long>(h));
  }
}

void LuFactor::btran(std::vector<double>& v) const {
  check_dim(v.size(), m_, "btran");
  SolveScratch& S = scratch();
  S.ensure(m_, dense_n_);
  if (!identity_) {
    std::vector<double>& t = S.tmp;
    for (Index p = 0; p < m_; ++p) t[row_of_pos_[p]] = v[p];
    std::copy_n(t.data(), m_, v.data());
    std::fill_n(t.data(), m_, 0.0);
  }
  Index count = -1;  // no index list: dense loops
  btran_rows(v.data(), nullptr, count);
  if (lptrace::on(2)) [[unlikely]] {
    Index c = 0;
    const uint64_t h = lptrace::dvec(v.data(), m_, &c);
    lptrace::line("btd c=%d h=%016llx", c, static_cast<unsigned long long>(h));
  }
}

// The count of rebuild_index(), without the index list and without its stores: one read-only pass the compiler
// vectorizes. The values of magnitude <= drop stay as they are (the reader treats them as +0, the value
// rebuild_index would leave). The list is built only when HVector::clear() would read it (count * 4 < size;
// rebuild_index then also sets those values to +0); otherwise it is left as it is, and clear() zeroes the whole
// vector.
static void rebuild_count(HVector& v, double drop = 1e-14) {
  const double* d = v.dense.data();
  const Index len = static_cast<Index>(v.dense.size());
  int64_t c = 0;
  for (Index i = 0; i < len; ++i) c += std::abs(d[i]) > drop;
  if (c * 4 < len) v.rebuild_index(drop);
  else v.count = static_cast<Index>(c);
}

void LuFactor::ftran_multi(HVector* const* vs, const double* dens, int k, bool keep_spike, int count_only_mask) const {
  for (int i = 0; i < k; ++i) check_dim(vs[i]->dense.size(), m_, "ftran");
  scratch().ensure(m_, dense_n_);
  double* dv[3];
  HVector* dh[3];
  bool donly[3];
  int nd = 0, dmask = 0;
  const bool trace = lptrace::on(2);
  unsigned tpath[3] = {0, 0, 0};
  for (int i = 0; i < k; ++i) {
    if (use_hyper(vs[i]->count, dens[i])) {
      if (trace) [[unlikely]]
        lptrace::t_path = lptrace::kHyper;
      ftran_hyper(*vs[i], keep_spike && i == 0, 24 + (k - 1) * 3 + i);
      if (trace) [[unlikely]]
        tpath[i] = lptrace::t_path;
      to_positions(*vs[i]);
    } else {
      dh[nd] = vs[i];
      donly[nd] = (count_only_mask >> i) & 1;
      dv[nd++] = vs[i]->dense.data();
      dmask |= 1 << i;
    }
  }
  const auto emit = [&] {
    static const char* const kNames[3][3] = {{"ft", "", ""}, {"ft2a", "ft2b", ""}, {"ft3a", "ft3b", "ft3c"}};
    for (int i = 0; i < k; ++i) trace_solve(kNames[k - 1][i], *vs[i], tpath[i]);
  };
  if (nd == 0) {
    if (trace) [[unlikely]]
      emit();
    return;
  }
  const bool spike = keep_spike && dh[0] == vs[0];
  const int site = (k - 1) * 8 + dmask;  // see snk_low_
  if (trace) [[unlikely]]
    lptrace::t_path = 0;
  if (nd == 1) ftran_dense<1>(dv, spike, true, site);
  else if (nd == 2) ftran_dense<2>(dv, spike, true, site);
  else ftran_dense<3>(dv, spike, true, site);
  for (int i = 0; i < nd; ++i) {
    // to_positions needs the list unless positions are rows.
    if (donly[i] && identity_) {
      rebuild_count(*dh[i]);
    } else {
      dh[i]->rebuild_index();
      to_positions(*dh[i]);
    }
  }
  if (trace) [[unlikely]] {
    for (int i = 0; i < k; ++i)
      if ((dmask >> i) & 1) tpath[i] = lptrace::t_path;
    emit();
  }
}

void LuFactor::ftran(HVector& v, double density, bool spike) const {
  HVector* vs[1] = {&v};
  ftran_multi(vs, &density, 1, spike);
}

void LuFactor::ftran(HVector& a, HVector& b, double da, double db, bool b_count_only) const {
  HVector* vs[2] = {&a, &b};
  const double d[2] = {da, db};
  ftran_multi(vs, d, 2, true, b_count_only && sink_solves ? 2 : 0);
}

void LuFactor::ftran(HVector& a, HVector& b, HVector& c, double da, double db, double dc, bool b_count_only) const {
  HVector* vs[3] = {&a, &b, &c};
  const double d[3] = {da, db, dc};
  ftran_multi(vs, d, 3, true, b_count_only && sink_solves ? 2 : 0);
}

void LuFactor::btran(HVector& v, double density, bool keep_row_eta) const {
  check_dim(v.dense.size(), m_, "btran");
  scratch().ensure(m_, dense_n_);
  // eta_from_btran: the unit vector of position p on a factor without product-form etas (btran applies those
  // before the U stage: its result would not be U^-T e_r then).
  Index keep = -1;
  if (keep_row_eta && eta_from_btran) [[unlikely]] {
    ueta_pos_ = -1;
    if (eta_pos_.empty() && v.count == 1 && v.dense[v.nz[0]] == 1.0) keep = v.nz[0];
  }
  from_positions(v);
  Index count = use_hyper(v.count, density) ? v.count : -1;  // -1: dense loops
  const Index nin = static_cast<Index>(v.nz.size()) >= m_ ? v.count : -1;  // tiny values are dropped below
  if (lptrace::on(2)) [[unlikely]]
    lptrace::t_path = count >= 0 ? unsigned{lptrace::kHyper} : 0u;
  const long long dead0 = ueta_dead_dense_;
  const bool valid = btran_rows(v.dense.data(), v.nz.data(), count, 0, nin, keep >= 0);
  if (keep >= 0) [[unlikely]] {
    if (ueta_count_ >= 0) ueta_pos_ = keep;
    ++ueta_paths_[ueta_path_];
    if (eta_btran_debug() != 0) eta_btran_note_path(ueta_path_, ueta_dead_dense_ != dead0);
  }
  if (valid) {
    Index c = 0;
    double* x = v.dense.data();
    for (Index k = 0; k < count; ++k) {
      const Index i = v.nz[k];
      if (std::abs(x[i]) > kDrop) {
        v.nz[c++] = i;
      } else {
        x[i] = 0.0;
      }
    }
    v.count = c;
  } else {
    v.rebuild_index();
  }
  if (lptrace::on(2)) [[unlikely]]
    trace_solve("bt", v, lptrace::t_path);
}

// ---- Joint btran of unit vectors (the new-row DSE weights, T-0074) ----
// B vectors side by side: row r's values at X[r * B + lane]. Every lane gets exactly the operations btran_rows'
// dense loops do on that vector, in the same order; a lane whose value is zero where the vector's own solve would
// skip it gets the operation too, with a zero (x - u * 0 is x, but for the sign of a zero x; btran's callers drop
// values of magnitude <= 1e-14, so no result read differs: see btran_rows' declaration). The factor's indices and
// values are read once per step for the B vectors, and the result pass is one sweep over the block.
namespace {

// On a loop that sums per lane over rows (x += u * y in a fixed order): clang's loop vectorizer would turn it into
// an ordered reduction, a multiply and an add, where the vector's own solve has one fused multiply-add (seen with two
// lanes); without it the lanes are packed side by side and each keeps the fused form.
#if defined(__clang__)
#define POPSO_LANE_SUM _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
#define POPSO_LANE_SUM
#endif

template <int B>
inline bool lanes_any(const double* x) {
  bool a = false;
  for (int v = 0; v < B; ++v) a |= x[v] != 0.0;
  return a;
}
// x -= u * a per lane: the form of btran_rows' x[c] -= u * a (one fused multiply-subtract where the compiler fuses
// that one).
template <int B>
inline void lanes_fms(double* x, double u, const double* a) {
  for (int v = 0; v < B; ++v) x[v] -= u * a[v];
}
// dot_gather per lane over the block's rows idx[i]: the same partial sums in the same order.
template <int B>
inline void lanes_dot_gather(const double* val, const Index* idx, const double* X, Index n, double* out) {
  double s0[B] = {}, s1[B] = {}, s2[B] = {}, s3[B] = {};
  Index i = 0;
  POPSO_LANE_SUM
  for (; i + 4 <= n; i += 4) {
    const double* x0 = X + static_cast<size_t>(idx[i]) * B;
    const double* x1 = X + static_cast<size_t>(idx[i + 1]) * B;
    const double* x2 = X + static_cast<size_t>(idx[i + 2]) * B;
    const double* x3 = X + static_cast<size_t>(idx[i + 3]) * B;
    for (int v = 0; v < B; ++v) {
      s0[v] += val[i] * x0[v];
      s1[v] += val[i + 1] * x1[v];
      s2[v] += val[i + 2] * x2[v];
      s3[v] += val[i + 3] * x3[v];
    }
  }
  POPSO_LANE_SUM
  for (; i < n; ++i) {
    const double* x0 = X + static_cast<size_t>(idx[i]) * B;
    for (int v = 0; v < B; ++v) s0[v] += val[i] * x0[v];
  }
  for (int v = 0; v < B; ++v) out[v] = (s0[v] + s1[v]) + (s2[v] + s3[v]);
}

}  // namespace

void LuFactor::btran_unit_weights(const Index* pos, Index k, double* w, HVector* last, uint64_t* hash,
                                  Index* cnt) const {
  if (last) check_dim(last->dense.size(), m_, "btran_unit_weights");
  scratch().ensure(m_, dense_n_);
  for (Index b = 0; b < k; b += 8) {
    const int n = static_cast<int>(std::min<Index>(8, k - b));
    HVector* l = b + n == k ? last : nullptr;
    uint64_t* h = hash ? hash + b : nullptr;
    Index* c = cnt ? cnt + b : nullptr;
    if (n <= 2) btran_unit_block<2>(pos + b, n, w + b, l, h, c);
    else if (n <= 4) btran_unit_block<4>(pos + b, n, w + b, l, h, c);
    else btran_unit_block<8>(pos + b, n, w + b, l, h, c);
  }
}

template <int B>
void LuFactor::btran_unit_block(const Index* pos, int k, double* w, HVector* last, uint64_t* hash, Index* cnt) const {
  SolveScratch& S = scratch();
  const Index m = m_;
  const Index cap = m + B;
  S.ensure_units(static_cast<size_t>(m) * B, static_cast<size_t>(cap));
  double* const X = S.unit_x.data();
  Index* const rows = S.unit_rows.data();
  const auto at = [X](Index r) { return X + static_cast<size_t>(r) * B; };
  const bool trace = lptrace::on(2);
  if (trace) [[unlikely]]
    lptrace::line("mark bu k=%d", k);
  // The unit vectors in row space (from_positions), and the rows that may be nonzero in any lane (with nin >= 0;
  // -1: too many, no step bitmap).
  Index nin = 0;
  for (int v = 0; v < k; ++v) {
    const Index r = identity_ ? pos[v] : row_of_pos_[pos[v]];
    at(r)[v] = 1.0;
    rows[nin++] = r;
  }
  if (!btran_reached_steps) nin = -1;
  Index ufrom = first_step(rows, k);
  const Index n = dense_n_, db = dense_begin_;
  double a[B];
  // Product-form etas, last first.
  for (Index e = static_cast<Index>(eta_pos_.size()) - 1; e >= 0; --e) {
    const Index p = eta_pos_[e];
    const Index q0 = eta_start_[e];
    double s[B];
    lanes_dot_gather<B>(eta_value_.data() + q0, eta_index_.data() + q0, X, eta_start_[e + 1] - q0, s);
    double* xp = at(p);
    bool nz = false;
    for (int v = 0; v < B; ++v) {
      const double t = (xp[v] - s[v]) / eta_pivot_[e];
      xp[v] = t;
      nz |= t != 0.0;
    }
    if (nz) {
      ufrom = std::min(ufrom, orig_step_of_row_[p]);
      if (nin >= 0) {
        if (nin < cap) rows[nin++] = p;
        else nin = -1;
      }
    }
  }
  // U^T: the steps from the first one of a row that may be nonzero; through the step bitmap as btran_rows does it
  // (the steps reached from any lane), the plain loops past an eighth of the steps.
  const char* dead = step_dead_.data();
  const Index* const prow = piv_row_.data();
  const double* const pval = piv_val_.data();
  const Index* const urs = u_row_start_.data();
  const Index* const uri = u_row_index_.data();
  const double* const urv = u_row_value_.data();
  // Step s's values divided by its pivot (the nonzero ones) and its U row applied; false if all are zero.
  const auto step = [&](Index s, Index pr, auto&& each) {
    double* xp = at(pr);
    if (!lanes_any<B>(xp)) return false;
    const double d = pval[s];
    for (int v = 0; v < B; ++v) {
      a[v] = xp[v] != 0.0 ? xp[v] / d : xp[v];
      xp[v] = a[v];
    }
    for (Index p = urs[s]; p < urs[s + 1]; ++p) {
      const Index c = uri[p];
      lanes_fms<B>(at(c), urv[p], a);
      each(c);
    }
    return true;
  };
  const auto it0 = std::lower_bound(urow_steps_.begin(), urow_steps_.end(), ufrom);
  const Index swept = static_cast<Index>(urow_steps_.end() - it0);
  bool done = false;
  if (nin >= 0 && swept >= 128) {
    const size_t nw = static_cast<size_t>(m0_) / 64 + 1;
    if (S.step_bits.size() < nw) S.step_bits.assign(nw, 0);
    uint64_t* W = S.step_bits.data();
    const Index* ustep = ustep_of_row_.data();
    Index smin = m0_;
    const auto mark = [&](Index r) {
      const Index s = ustep[r];
      if (s >= 0 && !dead[s]) W[s >> 6] |= uint64_t{1} << (s & 63);
      return s;
    };
    for (Index q = 0; q < nin; ++q) {
      const Index s = mark(rows[q]);
      if (s >= 0) smin = std::min(smin, s);
    }
    Index budget = swept / 8;
    size_t wi = static_cast<size_t>(smin) >> 6;
    for (; wi < nw; ++wi) {
      while (W[wi] != 0 && budget > 0) {
        --budget;
        const Index s = static_cast<Index>(wi * 64 + static_cast<size_t>(std::countr_zero(W[wi])));
        W[wi] &= W[wi] - 1;
        ufrom = s + 1;
        step(s, prow[s], mark);
      }
      if (W[wi] != 0) break;
    }
    done = wi >= nw;
    if (!done) std::fill(W + wi, W + nw, uint64_t{0});
  }
  if (!done) {
    const auto none = [](Index) {};
    for (auto it = std::lower_bound(it0, urow_steps_.end(), ufrom); it != urow_steps_.end(); ++it) {
      const Index s = *it;
      if (!dead[s]) step(s, prow[s], none);
    }
    for (auto it = std::lower_bound(urow_div_steps_.begin(), urow_div_steps_.end(), ufrom);
         it != urow_div_steps_.end(); ++it) {
      if (dead[*it]) continue;
      double* xp = at(prow[*it]);
      const double d = pval[*it];
      for (int v = 0; v < B; ++v) xp[v] /= d;
    }
  }
  // Dense block, per vector as btran_rows does it.
  if (n > 0) {
    double* d = S.dense_x.data();
    for (int v = 0; v < k; ++v) {
      bool any = false;
      for (Index c = 0; c < n; ++c) any |= (d[c] = at(prow[db + c])[v]) != 0.0;
      if (!any) continue;
      for (Index c = 0; c < n; ++c) {
        const double* col = &dense_lu_[static_cast<size_t>(c) * n];
        d[c] = (d[c] - dot(col, d, c)) / pval[db + c];
      }
      for (Index c = 0; c < n; ++c) at(prow[db + c])[v] = d[c];
    }
  }
  // Forrest-Tomlin steps.
  const Index na = static_cast<Index>(ft_row_.size());
  for (Index t = 0; t < na; ++t) {
    const Index s = m0_ + t;
    if (step_dead_[s]) continue;
    const Index q0 = ft_col_start_[t];
    double g[B];
    lanes_dot_gather<B>(ft_col_value_.data() + q0, ft_col_index_.data() + q0, X, ft_col_len_[t], g);
    double* xp = at(prow[s]);
    for (int v = 0; v < B; ++v) xp[v] = (xp[v] - g[v]) / pval[s];
  }
  // Forrest-Tomlin row etas transposed, in reverse order.
  for (Index e = static_cast<Index>(r_row_.size()) - 1; e >= 0; --e) {
    const double* xr = at(r_row_[e]);
    if (!lanes_any<B>(xr)) continue;
    for (int v = 0; v < B; ++v) a[v] = xr[v];
    for (Index q = r_start_[e]; q < r_start_[e + 1]; ++q) lanes_fms<B>(at(r_index_[q]), r_value_[q], a);
  }
  // L^T: the dense block, per vector, then the groups.
  if (n > 0) {
    const Index* rws = prow + db;
    double* d = S.dense_x.data();
    for (int v = 0; v < k; ++v) {
      bool any = false;
      for (Index c = 0; c < n; ++c) any |= (d[c] = at(rws[c])[v]) != 0.0;
      if (!any) continue;
      for (Index b = n - 1; b >= 0; --b) {
        const double* col = &dense_lu_[static_cast<size_t>(b) * n];
        d[b] -= dot(col + b + 1, d + b + 1, n - b - 1);
      }
      for (Index c = 0; c < n; ++c) at(rws[c])[v] = d[c];
    }
  }
  {
    const Index* const lrr = lr_row_.data();
    const Index* const lrs = lr_start_.data();
    const Index* const lri = lr_index_.data();
    const double* const lrv = lr_value_.data();
    for (Index g = static_cast<Index>(lr_row_.size()) - 1; g >= 0; --g) {
      const double* xr = at(lrr[g]);
      if (!lanes_any<B>(xr)) continue;
      for (int v = 0; v < B; ++v) a[v] = xr[v];
      for (Index p = lrs[g]; p < lrs[g + 1]; ++p) lanes_fms<B>(at(lri[p]), lrv[p], a);
    }
  }
  // The results as btran(HVector&) leaves them (rebuild_index: values of magnitude <= 1e-14 dropped, ascending
  // rows): their hashes and counts, the last one's, then the sums of squares in one pass that zeroes the block.
  if (trace || hash || cnt) [[unlikely]] {
    for (int v = 0; v < k; ++v) {
      uint64_t h = 0;
      Index c = 0;
      for (Index i = 0; i < m; ++i) {
        const double x = at(i)[v];
        if (!(std::abs(x) > kDrop)) continue;
        h += lptrace::entry(i, x);
        ++c;
      }
      if (hash) hash[v] = h;
      if (cnt) cnt[v] = c;
      if (trace) lptrace::line("bt p=%s c=%d h=%016llx", lptrace::path_name(0), c, static_cast<unsigned long long>(h));
    }
  }
  if (last) {
    HVector& o = *last;
    o.clear();
    Index c = 0;
    for (Index i = 0; i < m; ++i) {
      const double x = at(i)[k - 1];
      if (std::abs(x) > kDrop) {
        o.dense[i] = x;
        o.nz[c++] = i;
      }
    }
    o.count = c;
  }
  double ws[B] = {};
  POPSO_LANE_SUM
  for (Index i = 0; i < m; ++i) {
    double* xi = at(i);
    for (int v = 0; v < B; ++v) {
      const double t = std::abs(xi[v]) > kDrop ? xi[v] : 0.0;
      ws[v] += t * t;  // the form of the caller's w += x * x
      xi[v] = 0.0;
    }
  }
  for (int v = 0; v < k; ++v) w[v] = ws[v];
}

void LuFactor::renumber_positions(std::vector<Index>& old_pos) {
  ueta_pos_ = -1;
  old_pos = pos_of_row_;
  if (identity_) return;
  const Index m = m_;
  for (Index k = 0; k < static_cast<Index>(piv_row_.size()); ++k) piv_col_[k] = piv_row_[k];
  orig_step_of_pos_ = orig_step_of_row_;
  step_of_pos_.resize(m);
  for (Index r = 0; r < m; ++r) step_of_pos_[r] = orig_step_of_row_[r];
  // Forrest-Tomlin steps keep their row: the position of a replaced column is its row too.
  for (Index t = 0; t < static_cast<Index>(ft_row_.size()); ++t)
    if (!step_dead_[m0_ + t]) step_of_pos_[ft_row_[t]] = m0_ + t;
  for (Index p = 0; p < m; ++p) row_of_pos_[p] = pos_of_row_[p] = p;
  identity_ = true;
}

bool LuFactor::ft_dense_default() {
  static const bool on = [] {
    const char* e = std::getenv("MILP_LU_FT_DENSE");
    return e && *e && *e != '0';
  }();
  return on;
}

bool LuFactor::ft_update(Index p, double alpha_p) {
  if (!forrest_tomlin || ft_off_ || !spike_ok_) return false;
  spike_ok_ = false;
  const Index s = step_of_pos_[p];
  const bool in_dense = step_in_dense(s);
  if (in_dense && !ft_dense) return false;
  const Index r = piv_row_[s], na = static_cast<Index>(ft_row_.size());
  SolveScratch& S = scratch();
  S.ensure(m_, dense_n_);
  // eta_from_btran: the row eta from the kept U stage of the unit btran of p on this factor (update() resets
  // ueta_pos_ after every update; so do factorize, renumber_positions, add_rows, remove_rows); else the solve below.
  // With the debug check (MILP_DEBUG_LU_ETA_BTRAN=1) both: the kept one is used; =2: kept but not used (the solve).
  const int debug = eta_from_btran ? eta_btran_debug() : 0;
  const bool kept = eta_from_btran && ueta_pos_ == p && debug != 2;
  const bool check = kept && debug == 1;
  // Row r of U right of the diagonal (row space), removed from the column-wise copies; it is the
  // right-hand side of U^T mu = u_r (solved in place in the zeroed scratch vector).
  HVector h;
  h.dense.swap(S.tmp);
  h.nz.swap(S.idx);
  h.count = 0;
  double* u = h.dense.data();
  if (s < m0_) {
    for (Index q = u_row_start_[s]; q < u_row_start_[s + 1]; ++q) {
      const double val = u_row_value_[q];
      if (val == 0.0) continue;
      const Index c = u_row_index_[q], t = orig_step_of_row_[c];
      u[c] = val;
      h.nz[h.count++] = c;
      for (Index k = u_col_start_[t]; k < u_col_start_[t + 1]; ++k) {
        if (u_col_index_[k] == r) {
          u_col_value_[k] = 0.0;
          if (snk_use_ && snk_of_ucol_[k] >= 0) {
            const Index e = snk_of_ucol_[k];
            snk_u_[e] = 0.0;
            snk_c_u_[snk_c_of_e_[e]] = 0.0;
          }
          break;
        }
      }
    }
  }
  if (in_dense) {
    // A step of the dense block: its U row lies in the block (the columns of the later block steps), stored in
    // the block's upper triangle; it is taken out of there.
    const Index n = dense_n_, db = dense_begin_, a = s - db;
    for (Index i = a + 1; i < n; ++i) {
      double& e = dense_lu_[static_cast<size_t>(i) * n + a];
      if (e == 0.0) continue;
      const Index c = piv_row_[db + i];
      u[c] = e;
      h.nz[h.count++] = c;
      e = 0.0;
    }
  }
  for (Index t = 0; t < na; ++t) {
    if (step_dead_[m0_ + t]) continue;
    const Index q0 = ft_col_start_[t];
    for (Index q = q0; q < q0 + ft_col_len_[t]; ++q) {
      if (ft_col_index_[q] != r) continue;
      const Index pr = piv_row_[m0_ + t];
      if (u[pr] == 0.0) h.nz[h.count++] = pr;
      u[pr] = ft_col_value_[q];
      const Index last = q0 + --ft_col_len_[t];
      ft_col_index_[q] = ft_col_index_[last];
      ft_col_value_[q] = ft_col_value_[last];
      break;
    }
  }
  // mu = U^-T u: the steps after s only (u is zero in the rows of s and earlier steps). The PF etas
  // and L parts of btran do not apply; run the U^T part on a factor view without them.
  if (kept && !check) {
    for (Index k = 0; k < h.count; ++k) u[h.nz[k]] = 0.0;  // u_r is not needed
    h.count = 0;
  } else {
    // U^T of the original sparse steps.
    NzList L{h.nz.data(), 0, true, S.inlist.data(), S.new_in()};
    const Index cnt0 = h.count;
    for (Index k = 0; k < cnt0; ++k) L.add(h.nz[k]);
    const Index limit = m_ / 5;
    if (reach(ustep_of_row_.data(), u_row_start_.data(), u_row_index_.data(), L.list, L.count, limit)) {
      const Index* order = S.order.data();
      for (Index k = S.norder - 1; k >= 0; --k) {
        const Index pr = order[k];
        double a = u[pr];
        if (a == 0.0) continue;
        const Index st = ustep_of_row_[pr];
        a /= piv_val_[st];
        u[pr] = a;
        for (Index q = u_row_start_[st]; q < u_row_start_[st + 1]; ++q) u[u_row_index_[q]] -= u_row_value_[q] * a;
      }
    } else {
      L.valid = false;
      for (Index k = std::min(s, m0_); k < m0_; ++k) {
        if (step_in_dense(k) || step_dead_[k]) continue;
        const Index pr = piv_row_[k];
        double a = u[pr];
        if (a == 0.0) continue;
        a /= piv_val_[k];
        u[pr] = a;
        for (Index q = u_row_start_[k]; q < u_row_start_[k + 1]; ++q) u[u_row_index_[q]] -= u_row_value_[q] * a;
      }
    }
    if (dense_n_ > 0) {
      const Index n = dense_n_, db = dense_begin_;
      double* d = S.dense_x.data();
      bool any = false;
      for (Index a = 0; a < n; ++a) any |= (d[a] = u[piv_row_[db + a]]) != 0.0;
      if (any) {
        for (Index a = 0; a < n; ++a) {
          const double* col = &dense_lu_[static_cast<size_t>(a) * n];
          d[a] = (d[a] - dot(col, d, a)) / piv_val_[db + a];
        }
        for (Index a = 0; a < n; ++a) {
          u[piv_row_[db + a]] = d[a];
          L.add(piv_row_[db + a]);
        }
      }
    }
    for (Index t = std::max<Index>(s - m0_ + 1, 0); t < na; ++t) {
      const Index k = m0_ + t;
      if (step_dead_[k]) continue;
      const Index q0 = ft_col_start_[t], pr = piv_row_[k];
      const double a =
          (u[pr] - dot_gather(ft_col_value_.data() + q0, ft_col_index_.data() + q0, u, ft_col_len_[t])) / piv_val_[k];
      u[pr] = a;
      if (a != 0.0) L.add(pr);
    }
    if (L.valid) {
      h.count = L.count;
    } else {
      // Dense fallback: list every row (zeros are skipped below).
      for (Index i = 0; i < m_; ++i) h.nz[i] = i;
      h.count = m_;
    }
  }
  // Row eta R = I - e_r mu^T, and the new pivot (row r of R times the spike).
  double piv = spike_[r], mu_max = 0.0;
  if (kept) {
    // mu = -y * u_ss over the later steps (y over row r is 1 / u_ss, over earlier steps 0).
    const double f = -piv_val_[s];
    if (check) [[unlikely]]
      eta_btran_compare(u, h.nz.data(), h.count, r, f);  // zeroes u
    const Index nk = ueta_count_;
    for (Index k = 0; k < nk; ++k) {
      const Index i = ueta_index_[k];
      const double v = ueta_value_[k] * f;
      if (i == r || std::abs(v) < 1e-14) continue;
      piv -= v * spike_[i];
      mu_max = std::max(mu_max, std::abs(v));
      r_index_.push_back(i);
      r_value_.push_back(v);
    }
    ++ueta_used_;
  } else {
    for (Index k = 0; k < h.count; ++k) {
      const Index i = h.nz[k];
      const double v = u[i];
      if (v == 0.0) continue;
      u[i] = 0.0;
      if (i == r || std::abs(v) < 1e-14) continue;
      piv -= v * spike_[i];
      mu_max = std::max(mu_max, std::abs(v));
      r_index_.push_back(i);
      r_value_.push_back(v);
    }
  }
  h.dense.swap(S.tmp);  // all zero again
  h.nz.swap(S.idx);
  r_row_.push_back(r);
  r_start_.push_back(static_cast<Index>(r_index_.size()));
  const double expected = piv_val_[s] * alpha_p;
  // Besides a new pivot that disagrees with the ftran's, a large row eta makes the factorization
  // inaccurate: every later solve applies it, with rounding errors of about eps * max|mu| relative to
  // the solution (on ill-conditioned bases while the pivots still agree).
  if (!(std::abs(piv - expected) <= 1e-8 * std::max(1.0, std::abs(expected))) || std::abs(piv) < pivot_tolerance ||
      mu_max > kMaxRowEta)
    ft_unstable_ = true;
  // Column p of U leaves the rows of earlier (original) steps.
  if (s < m0_) {
    for (Index q = u_col_start_[s]; q < u_col_start_[s + 1]; ++q) {
      if (u_col_value_[q] == 0.0) continue;
      const Index t = orig_step_of_row_[u_col_index_[q]];
      for (Index k = u_row_start_[t]; k < u_row_start_[t + 1]; ++k) {
        if (u_row_index_[k] == r) {
          u_row_value_[k] = 0.0;
          break;
        }
      }
    }
    ustep_of_row_[r] = -1;
    ucol_gmap_[r] = -1;
    // Row r loses its edges in the U graph: its subtree in the forest shrinks to r, and so do the sizes of its
    // ancestors up to the first one that lost its own edges before (whose subtree no longer holds r).
    ReachForest& F = rf_[0];
    if (F.built && r < static_cast<Index>(F.size.size())) {
      const Index d = F.size[r] - 1;
      if (d > 0) {
        ++F.kills;
        F.size[r] = 1;
        for (Index a = F.par[r]; a >= 0 && ustep_of_row_[a] >= 0; a = F.par[a]) F.size[a] -= d;
      }
    }
  }
  if (in_dense) {
    // The dense loops do not look at step_dead_: the dead step becomes the identity there (row taken out above,
    // column cleared here in the block and in the rows of the sparse steps, pivot 1), so they pass the value of
    // row r through unchanged; that value now belongs to the new last step.
    const Index n = dense_n_, a = s - dense_begin_;
    double* col = &dense_lu_[static_cast<size_t>(a) * n];
    for (Index b = 0; b < a; ++b) col[b] = 0.0;
    for (Index q = u_col_start_[s]; q < u_col_start_[s + 1]; ++q) u_col_value_[q] = 0.0;
    piv_val_[s] = 1.0;
  }
  // The spike becomes the U column of a new last step.
  step_dead_[s] = 1;
  const Index ns = static_cast<Index>(piv_row_.size());
  piv_row_.push_back(r);
  piv_col_.push_back(p);
  piv_val_.push_back(piv);
  step_dead_.push_back(0);
  step_of_pos_[p] = ns;
  ft_row_.push_back(r);
  ft_col_start_.push_back(static_cast<Index>(ft_col_index_.size()));
  auto take = [&](Index i) {
    const double v = spike_[i];
    if (i == r || std::abs(v) < 1e-14) return;
    ft_col_index_.push_back(i);
    ft_col_value_.push_back(v);
  };
  if (spike_all_) {
    // Dense spike (from a dense ftran): mostly zeros on sparse bases; blocks of 8 entries that are
    // all below the drop tolerance are skipped with one vectorizable test (same entries, same order).
    const double* sp = spike_.data();
    Index i = 0;
    for (; i + 8 <= m_; i += 8) {
      bool any = false;
      for (int k = 0; k < 8; ++k) any |= !(std::abs(sp[i + k]) < 1e-14);
      if (!any) continue;
      for (int k = 0; k < 8; ++k) take(i + k);
    }
    for (; i < m_; ++i) take(i);
  } else {
    for (Index i : spike_idx_) take(i);
  }
  ft_col_len_.push_back(static_cast<Index>(ft_col_index_.size()) - ft_col_start_.back());
  eta_work_ += eta_work_factor() * eta_nnz();
  if (lu_stats_enabled()) {
    g_totals.updates++;
    g_totals.ft_updates++;
    g_totals.ft_in_dense += in_dense;
    g_totals.ft_spike += ft_col_len_.back();
    g_totals.ft_eta += r_start_.back() - r_start_[r_start_.size() - 2];
  }
  return true;
}

bool LuFactor::eta_btran_default() {
  static const bool on = [] {
    const char* e = std::getenv("MILP_LU_ETA_BTRAN");
    return e && *e && *e != '0';
  }();
  return on;
}

int LuFactor::eta_btran_debug() {
  static const int level = [] {
    const char* e = std::getenv("MILP_DEBUG_LU_ETA_BTRAN");
    return e && *e ? std::atoi(e) : 0;
  }();
  return level;
}

namespace {
// MILP_DEBUG_LU_ETA_BTRAN's totals, printed at exit.
struct EtaBtranCheck {
  std::mutex mu;
  long long updates = 0, entries = 0, one_side = 0, over_1e12 = 0, over_1e8 = 0, piv_over_1e8 = 0;
  long long keeps[3] = {};  // the unit btrans asked to keep: by ueta_path_ (none: the dense loops; reach; bitmap)
  long long dead[3] = {};   // of those, the ones whose record passed over a dead dense step (the bitmap's only)
  // max_piv: relative to the solve's pivot; max_piv_terms: relative to the scale of the dot product that forms it
  // (|u_rr| + sum |mu_i spike_i|), which a pivot formed by cancellation is much smaller than; piv_cancel: that
  // scale over the pivot, on the update with the largest max_piv.
  double max_rel = 0.0, max_piv = 0.0, max_piv_terms = 0.0, piv_cancel = 0.0;
  ~EtaBtranCheck() {
    if (updates == 0 && keeps[0] + keeps[1] + keeps[2] == 0) return;
    std::fprintf(stderr,
                 "MILP_DEBUG_LU_ETA_BTRAN: %lld row etas from the btran checked against the solve (%lld entries): "
                 "largest difference %.3g relative to the eta's largest entry (%lld above 1e-12, %lld above 1e-8), "
                 "%lld entries above the drop tolerance in one of them only; new pivots: largest relative "
                 "difference %.3g (%lld above 1e-8; terms over pivot there %.3g), largest relative to the terms "
                 "%.3g; unit btrans kept by the reach %lld, by the bitmap %lld (%lld past a dead dense step), not "
                 "kept (dense loops) %lld\n",
                 updates, entries, max_rel, over_1e12, over_1e8, one_side, max_piv, piv_over_1e8, piv_cancel,
                 max_piv_terms, keeps[1], keeps[2], dead[2], keeps[0]);
  }
};
EtaBtranCheck g_eta_check;
}  // namespace

void LuFactor::eta_btran_note_path(int path, bool dead_dense) {
  std::lock_guard<std::mutex> lk(g_eta_check.mu);
  ++g_eta_check.keeps[path];
  g_eta_check.dead[path] += dead_dense;
}

void LuFactor::eta_btran_compare(double* u, const Index* list, Index count, Index r, double f) const {
  // The solve's eta and new pivot as ft_update forms them (its list order), and its largest entry.
  double big = 0.0, piv_s = spike_[r], piv_k = spike_[r], terms = std::abs(spike_[r]);
  for (Index k = 0; k < count; ++k) {
    const Index i = list[k];
    const double v = u[i];
    if (i == r || v == 0.0) continue;
    big = std::max(big, std::abs(v));
    if (std::abs(v) >= 1e-14) {
      piv_s -= v * spike_[i];
      terms += std::abs(v * spike_[i]);
    }
  }
  // Kept against solved entry by entry; a solved entry is zeroed once compared, what is left was not kept.
  double diff = 0.0;
  long long one = 0, n = 0;
  const Index nk = ueta_count_;
  for (Index k = 0; k < nk; ++k) {
    const Index i = ueta_index_[k];
    if (i == r) continue;
    const double a = u[i], b = ueta_value_[k] * f;
    diff = std::max(diff, std::abs(a - b));
    one += (std::abs(a) >= 1e-14) != (std::abs(b) >= 1e-14);
    if (std::abs(b) >= 1e-14) piv_k -= b * spike_[i];
    u[i] = 0.0;
    ++n;
  }
  for (Index k = 0; k < count; ++k) {
    const Index i = list[k];
    const double v = u[i];
    u[i] = 0.0;
    if (i == r || v == 0.0) continue;
    diff = std::max(diff, std::abs(v));
    one += std::abs(v) >= 1e-14;
    ++n;
  }
  const double rel = big > 0.0 ? diff / big : (diff > 0.0 ? 1.0 : 0.0);
  const double pdiff = std::abs(piv_k - piv_s);
  const double prel = pdiff / std::max(std::abs(piv_s), 1e-300);
  const double pterms = pdiff / std::max(terms, 1e-300);
  std::lock_guard<std::mutex> lk(g_eta_check.mu);
  ++g_eta_check.updates;
  g_eta_check.entries += n;
  g_eta_check.one_side += one;
  g_eta_check.over_1e12 += rel > 1e-12;
  g_eta_check.over_1e8 += rel > 1e-8;
  g_eta_check.piv_over_1e8 += prel > 1e-8;
  g_eta_check.max_rel = std::max(g_eta_check.max_rel, rel);
  if (prel > g_eta_check.max_piv) {
    g_eta_check.max_piv = prel;
    g_eta_check.piv_cancel = terms / std::max(std::abs(piv_s), 1e-300);
  }
  g_eta_check.max_piv_terms = std::max(g_eta_check.max_piv_terms, pterms);
}

void LuFactor::update(Index p, const std::vector<double>& alpha) {
  check_dim(alpha.size(), m_, "update");
  const int why = lptrace::on() ? pf_why(p) : 0;
  const long long used = ueta_used_;
  const bool ft = ft_update(p, alpha[p]);
  ueta_pos_ = -1;
  if (ft) {
    if (lptrace::on()) [[unlikely]]
      trace_update(p, 0, ueta_used_ != used);
    return;
  }
  if (lu_stats_enabled() && forrest_tomlin && !ft_off_) (step_in_dense(step_of_pos_[p]) ? g_totals.pf_dense : g_totals.pf_other)++;
  const size_t eta0 = eta_index_.size();
  ft_off_ = true;
  eta_pos_.push_back(row_of_pos_[p]);
  eta_pivot_.push_back(alpha[p]);
  for (Index i = 0; i < m_; ++i) {
    if (i == p || alpha[i] == 0.0 || std::abs(alpha[i]) < 1e-14) continue;
    eta_index_.push_back(row_of_pos_[i]);
    eta_value_.push_back(alpha[i]);
  }
  eta_start_.push_back(static_cast<Index>(eta_index_.size()));
  eta_work_ += eta_work_factor() * eta_nnz();
  if (lu_stats_enabled()) g_totals.updates++, g_totals.pf_updates++, g_totals.pf_entries += eta_index_.size() - eta0;
  if (lptrace::on()) [[unlikely]]
    trace_update(p, why);
}

void LuFactor::update(Index p, const HVector& alpha) {
  check_dim(alpha.dense.size(), m_, "update");
  const int why = lptrace::on() ? pf_why(p) : 0;
  const long long used = ueta_used_;
  const bool ft = ft_update(p, alpha.dense[p]);
  ueta_pos_ = -1;
  if (ft) {
    if (lptrace::on()) [[unlikely]]
      trace_update(p, 0, ueta_used_ != used);
    return;
  }
  if (lu_stats_enabled() && forrest_tomlin && !ft_off_) (step_in_dense(step_of_pos_[p]) ? g_totals.pf_dense : g_totals.pf_other)++;
  const size_t eta0 = eta_index_.size();
  ft_off_ = true;
  eta_pos_.push_back(row_of_pos_[p]);
  eta_pivot_.push_back(alpha.dense[p]);
  for (Index k = 0; k < alpha.count; ++k) {
    const Index i = alpha.nz[k];
    const double a = alpha.dense[i];
    if (i == p || std::abs(a) < 1e-14) continue;
    eta_index_.push_back(row_of_pos_[i]);
    eta_value_.push_back(a);
  }
  eta_start_.push_back(static_cast<Index>(eta_index_.size()));
  eta_work_ += eta_work_factor() * eta_nnz();
  if (lu_stats_enabled()) g_totals.updates++, g_totals.pf_updates++, g_totals.pf_entries += eta_index_.size() - eta0;
  if (lptrace::on()) [[unlikely]]
    trace_update(p, why);
}

// ---- MILP_DEBUG_LP_TRACE (lp_trace.hpp) ----

void LuFactor::trace_factor(Index num_replaced, Index kernel_dim) const {
  lptrace::Seq h;
  h.add_ints(piv_row_.data(), piv_row_.size());
  h.add_ints(piv_col_.data(), piv_col_.size());
  h.add_doubles(piv_val_.data(), piv_val_.size());
  h.add_ints(l_step_.data(), l_step_.size());
  h.add_ints(l_start_.data(), l_start_.size());
  h.add_ints(l_index_.data(), l_index_.size());
  h.add_doubles(l_value_.data(), l_value_.size());
  h.add_ints(lr_start_.data(), lr_start_.size());
  h.add_ints(lr_index_.data(), lr_index_.size());
  h.add_doubles(lr_value_.data(), lr_value_.size());
  h.add_ints(u_row_start_.data(), u_row_start_.size());
  h.add_ints(u_row_index_.data(), u_row_index_.size());
  h.add_doubles(u_row_value_.data(), u_row_value_.size());
  h.add_ints(u_col_start_.data(), u_col_start_.size());
  h.add_ints(u_col_index_.data(), u_col_index_.size());
  h.add_doubles(u_col_value_.data(), u_col_value_.size());
  h.add_index(dense_begin_);
  h.add_doubles(dense_lu_.data(), dense_lu_.size());
  lptrace::line("fac m=%d rep=%d kern=%d dn=%d nnz=%d h=%016llx", m_, num_replaced, kernel_dim, dense_n_, factor_nnz(),
                static_cast<unsigned long long>(h.h));
}

// Why an update of position p would not be a Forrest-Tomlin update (before ft_update changes the state): 0 it would
// be one, 1 Forrest-Tomlin is off, 2 the factor is in product form already, 3 the last ftran kept no spike, 4 the
// position's step is in the dense block (the fall-back).
int LuFactor::pf_why(Index p) const {
  if (!forrest_tomlin) return 1;
  if (ft_off_) return 2;
  if (!spike_ok_) return 3;
  if (step_in_dense(step_of_pos_[p]) && !ft_dense) return 4;
  return 0;
}

void LuFactor::trace_update(Index p, int why, bool from_btran) const {
  lptrace::Seq h;
  if (why == 0 && !ft_row_.empty()) {
    // The new last step: its row, pivot and U column, and the row eta.
    const Index t = static_cast<Index>(ft_row_.size()) - 1;
    h.add_index(ft_row_[t]);
    h.add(piv_val_.back());
    const Index b = ft_col_start_[t], e = b + ft_col_len_[t];
    h.add_ints(ft_col_index_.data() + b, static_cast<size_t>(e - b));
    h.add_doubles(ft_col_value_.data() + b, static_cast<size_t>(e - b));
    const size_t nr = r_start_.size();
    const Index rb = r_start_[nr - 2], re = r_start_[nr - 1];
    h.add_ints(r_index_.data() + rb, static_cast<size_t>(re - rb));
    h.add_doubles(r_value_.data() + rb, static_cast<size_t>(re - rb));
    // ftb: the row eta came from the btran (eta_from_btran), its nonzeros found by the reach or the bitmap.
    if (from_btran)
      lptrace::line("upd ftb p=%d len=%d eta=%d unst=%d h=%016llx via=%s", p, e - b, re - rb, ft_unstable_ ? 1 : 0,
                    static_cast<unsigned long long>(h.h), ueta_path_ == 1 ? "reach" : "bitmap");
    else
      lptrace::line("upd ft p=%d len=%d eta=%d unst=%d h=%016llx", p, e - b, re - rb, ft_unstable_ ? 1 : 0,
                    static_cast<unsigned long long>(h.h));
    return;
  }
  static const char* const kWhy[] = {"ft", "noft", "pf", "nospike", "dense"};
  const size_t ne = eta_start_.size();
  const Index b = eta_start_[ne - 2], e = eta_start_[ne - 1];
  h.add_index(eta_pos_.back());
  h.add(eta_pivot_.back());
  h.add_ints(eta_index_.data() + b, static_cast<size_t>(e - b));
  h.add_doubles(eta_value_.data() + b, static_cast<size_t>(e - b));
  lptrace::line("upd pf p=%d why=%s len=%d h=%016llx", p, kWhy[why], e - b, static_cast<unsigned long long>(h.h));
}

void LuFactor::trace_solve(const char* kind, const HVector& v, unsigned path) const {
  Index c = 0;
  const uint64_t h = lptrace::hvec(v, &c);
  lptrace::line("%s p=%s c=%d h=%016llx", kind, lptrace::path_name(path), c, static_cast<unsigned long long>(h));
}

// ---------------------------------------------------------------------------
// Rows added and removed without a refactorization (MILP_LU_BORDER).
//
// Added rows (basic logicals): B' = [B 0; C I]. With B = L R^-1 U (row space; F = the Forrest-Tomlin
// factor, E the product-form etas, B = F E), B' = [L 0; 0 I] [R^-1 0; M I] [U 0; 0 I] [E 0; 0 I] with
// M U = C E^-1, i.e. M^T = U^-T E^-T C^T: the first half of a btran (PF etas, U^T with the
// Forrest-Tomlin steps). Row k of M becomes a Forrest-Tomlin row eta of the new row (v[m+k] -= M_k v,
// applied after all earlier etas, as the inverse of [R^-1 0; M I] requires), and the new row a step
// with pivot 1 and an empty U column, appended like a Forrest-Tomlin step. The second half of the same
// btran (R^T, L^T) gives B^-T C_k^T, whose squared norm plus 1 is the new row's DSE weight.
//
// Removed rows (basic logicals): with the column at p the unit column of row r, B = [B~ 0; a 1] (row r
// and position p last), so B~^-1 y is the top of B^-1 [y; 0] and B~^-T e the top of B^-T [e; 0] (whose
// row r is 0). When no stage of the solves reads the value of row r (see remove_rows) every operation
// on it only writes there, so deleting row r and position p from all parts of the factor leaves the
// solves of B~, unchanged otherwise (no rounding difference either).
// ---------------------------------------------------------------------------

bool LuFactor::add_rows(Index count, const Index* start, const Index* pos, const double* val, double* weight) {
  ueta_pos_ = -1;
  if (count <= 0) return true;
  if (aborted_ || m0_ == 0 || wants_refactor() || edits_ + count > m0_) return false;
  const Index m = m_;
  SolveScratch& S = scratch();
  S.ensure(m + count, dense_n_);
  thread_local heap::scratch_vector<double> x;  // all zero between uses; past the counted heap (core/heap_count.hpp)
  thread_local heap::scratch_vector<Index> list, mu_start, mu_index;
  thread_local heap::scratch_vector<double> mu_value;
  if (static_cast<Index>(x.size()) < m) x.assign(m, 0.0);
  if (static_cast<Index>(list.size()) < m) list.resize(m);
  mu_start.assign(1, 0);
  mu_index.clear();
  mu_value.clear();
  double mu_max = 0.0;
  double* xv = x.data();
  for (Index k = 0; k < count; ++k) {
    // C_k at the rows of its positions (row space).
    Index c = 0;
    for (Index q = start[k]; q < start[k + 1]; ++q) {
      if (val[q] == 0.0) continue;
      const Index r = row_of_pos_[pos[q]];
      if (xv[r] == 0.0) list[c++] = r;
      xv[r] += val[q];
    }
    Index cnt = use_hyper(c, -1.0) ? c : -1;
    bool valid = btran_rows(xv, list.data(), cnt, 1, c);  // take() drops tiny values
    auto take = [&](Index i) {
      const double v = xv[i];
      if (std::abs(v) < kDrop) return;
      mu_index.push_back(i);
      mu_value.push_back(v);
      mu_max = std::max(mu_max, std::abs(v));
    };
    if (valid) {
      for (Index t = 0; t < cnt; ++t) take(list[t]);
    } else {
      for (Index i = 0; i < m; ++i) take(i);
    }
    mu_start.push_back(static_cast<Index>(mu_index.size()));
    if (weight) {
      Index cnt2 = valid ? cnt : -1;
      valid = btran_rows(xv, list.data(), cnt2, 2);
      cnt = cnt2;
      double w = 1.0;
      if (valid) {
        for (Index t = 0; t < cnt; ++t) w += xv[list[t]] * xv[list[t]];
      } else {
        for (Index i = 0; i < m; ++i) w += xv[i] * xv[i];
      }
      weight[k] = w;
    }
    if (valid) {
      for (Index t = 0; t < cnt; ++t) xv[list[t]] = 0.0;
    } else {
      std::fill_n(xv, m, 0.0);
    }
  }
  // As for a Forrest-Tomlin update: a large row eta makes every later solve inaccurate; and an update
  // file that would already ask for a refactorization is not kept either.
  if (mu_max > kMaxRowEta) return false;
  if (eta_work_factor() * static_cast<double>(eta_nnz() + static_cast<Index>(mu_index.size())) > factor_work_)
    return false;
  for (Index k = 0; k < count; ++k) {
    const Index r = m + k, s = static_cast<Index>(piv_row_.size());
    piv_row_.push_back(r);
    piv_col_.push_back(r);
    piv_val_.push_back(1.0);
    step_dead_.push_back(0);
    ft_row_.push_back(r);
    ft_col_start_.push_back(static_cast<Index>(ft_col_index_.size()));
    ft_col_len_.push_back(0);
    r_row_.push_back(r);
    r_index_.insert(r_index_.end(), mu_index.begin() + mu_start[k], mu_index.begin() + mu_start[k + 1]);
    r_value_.insert(r_value_.end(), mu_value.begin() + mu_start[k], mu_value.begin() + mu_start[k + 1]);
    r_start_.push_back(static_cast<Index>(r_index_.size()));
    row_of_pos_.push_back(r);
    pos_of_row_.push_back(r);
    step_of_pos_.push_back(s);
    orig_step_of_pos_.push_back(s);
    orig_step_of_row_.push_back(s);
    ustep_of_row_.push_back(-1);
    ucol_gmap_.push_back(-1);
    lgrp_of_row_.push_back(-1);
    lrgrp_of_row_.push_back(-1);
  }
  spike_.resize(m + count, 0.0);
  spike_ok_ = false;
  m_ = m + count;
  border_steps_ += count;
  edits_ += count;
  return true;
}

bool LuFactor::remove_rows(const std::vector<Index>& rows, const std::vector<Index>& positions) {
  ueta_pos_ = -1;
  const Index nd = static_cast<Index>(rows.size());
  if (nd == 0) return true;
  if (aborted_ || static_cast<Index>(positions.size()) != nd) return false;
  drop_reach_forests();  // rows are renumbered
  const Index m = m_;
  // rmap / pmap: -1 for the removed rows / positions, then the new index of the others.
  std::vector<Index> rmap(m, 0), pmap(m, 0);
  for (Index k = 0; k < nd; ++k) {
    const Index r = rows[k], p = positions[k];
    if (r < 0 || r >= m || p < 0 || p >= m || rmap[r] < 0 || pmap[p] < 0) return false;
    const Index s = step_of_pos_[p];
    // The step of p pivots row r, outside the dense block, with an empty U column (column p is e_r
    // after L and R: nothing above its pivot), and row r has no L multipliers (L^-1 e_r = e_r).
    if (s < 0 || step_dead_[s] || piv_row_[s] != r || step_in_dense(s) || row_in_dense(r)) return false;
    if (s < m0_) {
      for (Index q = u_col_start_[s]; q < u_col_start_[s + 1]; ++q)
        if (u_col_value_[q] != 0.0) return false;
    } else {
      const Index t = s - m0_;
      for (Index q = ft_col_start_[t]; q < ft_col_start_[t] + ft_col_len_[t]; ++q)
        if (ft_col_value_[q] != 0.0) return false;
    }
    if (const Index g = lgrp_of_row_[r]; g >= 0) {
      for (Index q = l_start_[g]; q < l_start_[g + 1]; ++q)
        if (l_value_[q] != 0.0) return false;
    }
    rmap[r] = pmap[p] = -1;
  }
  // No row eta reads a removed row, no product-form eta pivots on one.
  for (size_t q = 0; q < r_index_.size(); ++q)
    if (rmap[r_index_[q]] < 0 && r_value_[q] != 0.0) return false;
  for (Index e : eta_pos_)
    if (rmap[e] < 0) return false;

  const Index mn = m - nd;
  for (Index i = 0, c = 0; i < m; ++i)
    if (rmap[i] >= 0) rmap[i] = c++;
  for (Index p = 0, c = 0; p < m; ++p)
    if (pmap[p] >= 0) pmap[p] = c++;
  for (Index k = 0; k < nd; ++k) step_dead_[step_of_pos_[positions[k]]] = 1;
  // Steps keep their numbers; those of the removed rows (dead) get row and position -1.
  for (Index& r : piv_row_) r = r >= 0 ? rmap[r] : -1;
  for (Index& p : piv_col_) p = p >= 0 ? pmap[p] : -1;
  for (Index& r : ft_row_) r = r >= 0 ? rmap[r] : -1;
  // U, row-wise and column-wise (steps of the fresh factorization): entries in removed rows go, and
  // the rows and columns of the steps of removed rows.
  auto compact_u = [&](std::vector<Index>& st, std::vector<Index>& ix, std::vector<double>& vx) {
    Index w = 0, b = st[0];
    for (Index k = 0; k < m0_; ++k) {
      const Index e = st[k + 1];
      if (piv_row_[k] >= 0) {
        for (Index q = b; q < e; ++q) {
          const Index r = rmap[ix[q]];
          if (r < 0) continue;
          ix[w] = r;
          vx[w++] = vx[q];
        }
      }
      b = e;
      st[k + 1] = w;
    }
    ix.resize(w);
    vx.resize(w);
  };
  compact_u(u_row_start_, u_row_index_, u_row_value_);
  compact_u(u_col_start_, u_col_index_, u_col_value_);
  // L: groups of removed pivot rows (all zero) and entries in removed rows go; so do groups left empty.
  {
    Index w = 0, ng = 0, b = l_start_[0];
    for (size_t g = 0; g < l_step_.size(); ++g) {
      const Index e = l_start_[g + 1], w0 = w;
      if (piv_row_[l_step_[g]] >= 0) {
        for (Index q = b; q < e; ++q) {
          const Index r = rmap[l_index_[q]];
          if (r < 0) continue;
          l_index_[w] = r;
          l_value_[w++] = l_value_[q];
        }
      }
      b = e;
      if (w > w0) {
        l_step_[ng] = l_step_[g];
        l_start_[++ng] = w;
      }
    }
    l_step_.resize(ng);
    l_start_.resize(ng + 1);
    l_index_.resize(w);
    l_value_.resize(w);
    lgrp_of_row_.assign(mn, -1);
    for (Index g = 0; g < ng; ++g) lgrp_of_row_[piv_row_[l_step_[g]]] = g;
  }
  {
    Index w = 0, ng = 0, b = lr_start_[0];
    for (size_t g = 0; g < lr_row_.size(); ++g) {
      const Index e = lr_start_[g + 1], w0 = w, rr = rmap[lr_row_[g]];
      if (rr >= 0) {
        for (Index q = b; q < e; ++q) {
          const Index r = rmap[lr_index_[q]];
          if (r < 0) continue;
          lr_index_[w] = r;
          lr_value_[w++] = lr_value_[q];
        }
      }
      b = e;
      if (w > w0) {
        lr_row_[ng] = rr;
        lr_start_[++ng] = w;
      }
    }
    lr_row_.resize(ng);
    lr_start_.resize(ng + 1);
    lr_index_.resize(w);
    lr_value_.resize(w);
    lrgrp_of_row_.assign(mn, -1);
    for (Index g = 0; g < ng; ++g) lrgrp_of_row_[lr_row_[g]] = g;
  }
  // Forrest-Tomlin columns: entries in removed rows go (in place within each column).
  for (size_t t = 0; t < ft_row_.size(); ++t) {
    const Index q0 = ft_col_start_[t];
    Index w = q0;
    for (Index q = q0; q < q0 + ft_col_len_[t]; ++q) {
      const Index r = rmap[ft_col_index_[q]];
      if (r < 0) continue;
      ft_col_index_[w] = r;
      ft_col_value_[w++] = ft_col_value_[q];
    }
    ft_col_len_[t] = w - q0;
  }
  // Row etas: those of removed rows go (they only wrote there).
  {
    Index w = 0, ne = 0, b = r_start_[0];
    for (size_t e = 0; e < r_row_.size(); ++e) {
      const Index end = r_start_[e + 1], rr = rmap[r_row_[e]], beg = std::exchange(b, end);
      if (rr < 0) continue;
      for (Index q = beg; q < end; ++q) {
        const Index r = rmap[r_index_[q]];
        if (r < 0) continue;
        r_index_[w] = r;
        r_value_[w++] = r_value_[q];
      }
      r_row_[ne] = rr;
      r_start_[++ne] = w;
    }
    r_row_.resize(ne);
    r_start_.resize(ne + 1);
    r_index_.resize(w);
    r_value_.resize(w);
  }
  // Product-form etas: entries in removed rows go.
  {
    Index w = 0, b = eta_start_[0];
    for (size_t e = 0; e < eta_pos_.size(); ++e) {
      const Index end = eta_start_[e + 1];
      eta_pos_[e] = rmap[eta_pos_[e]];
      for (Index q = b; q < end; ++q) {
        const Index r = rmap[eta_index_[q]];
        if (r < 0) continue;
        eta_index_[w] = r;
        eta_value_[w++] = eta_value_[q];
      }
      b = end;
      eta_start_[e + 1] = w;
    }
    eta_index_.resize(w);
    eta_value_.resize(w);
  }
  // Row- and position-indexed maps.
  for (Index i = 0; i < m; ++i) {
    const Index r = rmap[i];
    if (r < 0) continue;
    pos_of_row_[r] = pmap[pos_of_row_[i]];
    orig_step_of_row_[r] = orig_step_of_row_[i];
    ustep_of_row_[r] = ustep_of_row_[i];
    // (A step whose U column the compaction emptied stays a node there: no edges, as in ustep_of_row_.)
    ucol_gmap_[r] = ucol_gmap_[i];
  }
  for (Index p = 0; p < m; ++p) {
    const Index c = pmap[p];
    if (c < 0) continue;
    row_of_pos_[c] = rmap[row_of_pos_[p]];
    step_of_pos_[c] = step_of_pos_[p];
    orig_step_of_pos_[c] = orig_step_of_pos_[p];
  }
  pos_of_row_.resize(mn);
  orig_step_of_row_.resize(mn);
  ustep_of_row_.resize(mn);
  ucol_gmap_.resize(mn);
  // The sink rows hold row numbers and positions in u_col_*: built again from the compacted U when needed.
  snk_built_ = snk_use_ = false;
  row_of_pos_.resize(mn);
  step_of_pos_.resize(mn);
  orig_step_of_pos_.resize(mn);
  identity_ = true;
  for (Index p = 0; p < mn && identity_; ++p) identity_ = row_of_pos_[p] == p;
  spike_.assign(mn, 0.0);
  spike_idx_.clear();
  spike_all_ = false;
  spike_ok_ = false;
  m_ = mn;
  edits_ += nd;
  return true;
}

}  // namespace milp
