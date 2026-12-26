#include "milp/lp/cholesky.hpp"
#include "milp/core/heap_count.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "milp/core/work.hpp"
#include "milp/core/worker_pool.hpp"
#include "milp/lp/ordering.hpp"

namespace milp {

namespace {

// Strictly lower pattern of P M P^T row by row: for row i the columns j < i.
void permuted_rows(Index n, const std::vector<Index>& start, const std::vector<Index>& index,
                   const std::vector<Index>& pinv, std::vector<Index>& rstart, std::vector<Index>& rcols) {
  rstart.assign(static_cast<size_t>(n) + 1, 0);
  for (Index c = 0; c < n; ++c) {
    for (Index k = start[c]; k < start[c + 1]; ++k) {
      const Index pr = pinv[index[k]], pc = pinv[c];
      if (pr != pc) ++rstart[std::max(pr, pc) + 1];
    }
  }
  for (Index i = 0; i < n; ++i) rstart[i + 1] += rstart[i];
  rcols.resize(static_cast<size_t>(rstart[n]));
  std::vector<Index> fill(rstart.begin(), rstart.end() - 1);
  for (Index c = 0; c < n; ++c) {
    for (Index k = start[c]; k < start[c + 1]; ++k) {
      const Index pr = pinv[index[k]], pc = pinv[c];
      if (pr != pc) rcols[fill[std::max(pr, pc)]++] = std::min(pr, pc);
    }
  }
}

// T[r + c * ldT] = sum_{k < kw} X[k * ld + r] * X[k * ld + c] for 0 <= c < nc and the rows r in
// [r0, r1) with r >= (c rounded down to a multiple of 4): the lower part of X X^T (and a few entries
// above the diagonal, which callers ignore). Blocks of 8 rows x 4 columns are accumulated in
// registers.
// Returns false if it stopped part-way (the stop flag; interrupt or deadline, only when interruptible): the
// factorization is then discarded. Checked about every 2e7 multiply-adds, not every so many columns: one
// block of 4 columns costs 4 kw (r1 - c0), seconds on the dense supernodes of a large factor
// (highschool1-aigio ran 8 s past a 40 s limit here, more than 60 s past 300 s on a loaded machine).
bool syrk_lower(const double* X, size_t ld, Index kw, Index nc, Index r0, Index r1, double* T, size_t ldT,
                const double* S, bool interruptible, const std::atomic<bool>* stop) {
  double since_check = 0.0;
  for (Index c0 = 0; c0 < nc; c0 += 4) {
    if (since_check >= 2e7 || c0 == 0) {
      since_check = 0.0;
      if (stop && stop->load(std::memory_order_relaxed)) return false;
      if (interruptible && interrupted_or_expired()) return false;
    }
    since_check += 4.0 * static_cast<double>(kw) * static_cast<double>(r1 - std::min(r1, std::max(r0, c0)));
    const Index cw = std::min<Index>(4, nc - c0);
    Index rb = std::max(r0, c0);
    if (cw == 4) {
      for (; rb + 8 <= r1; rb += 8) {
        double acc[4][8] = {};
        for (Index k = 0; k < kw; ++k) {
          const double* xk = X + static_cast<size_t>(k) * ld;
          double a[8], b[4];
          for (int i = 0; i < 8; ++i) a[i] = xk[rb + i];
          const double sk = S ? S[k] : 1.0;
          for (int j = 0; j < 4; ++j) b[j] = xk[c0 + j] * sk;
          for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 8; ++i) acc[j][i] += a[i] * b[j];
        }
        for (int j = 0; j < 4; ++j)
          for (int i = 0; i < 8; ++i) T[static_cast<size_t>(c0 + j) * ldT + rb + i] = acc[j][i];
      }
    }
    for (; rb < r1; ++rb) {
      for (Index c = c0; c < c0 + cw; ++c) {
        double s = 0.0;
        for (Index k = 0; k < kw; ++k) {
          const double* xk = X + static_cast<size_t>(k) * ld;
          s += xk[rb] * xk[c] * (S ? S[k] : 1.0);
        }
        T[static_cast<size_t>(c) * ldT + rb] = s;
      }
    }
  }
  return true;
}

// MILP_CHOL_PACK (T-0043): 1 factors through syrk_lower_packed, the updates applied by the threads that computed
// them and panel_rows_below (the same factor bit for bit). On by default (T-1182), but not with MSVC, where a packed
// factorization of the unit test returned false (T-0078, not understood).
int chol_pack_env() {
  static const int v = [] {
#if defined(_MSC_VER)
    constexpr int by_default = 0;
#else
    constexpr int by_default = 1;
#endif
    const char* e = std::getenv("MILP_CHOL_PACK");
    return e ? std::atoi(e) : by_default;
  }();
  return v;
}

// syrk_lower with k blocks and packed columns (MILP_CHOL_PACK, T-0043), the same results bit for bit: every entry
// of T gets the same sequence of operations as in syrk_lower (k ascending from 0; the 8 x 4 blocks at the same
// rows; the same per-entry sums for the rows and columns outside them); only the memory traffic differs.
// syrk_lower runs each 8 x 4 block over all of k, reading one strided cache line of rows and one of columns per
// k from the whole supernode (61-96% of the barrier's time on large roots, 15-34 GF/s on 4 threads, T-0041).
// Here, per block of kPackK steps of k, the columns (scaled by S) are copied into [k][4] panels, kPackColGroup
// columns at a time (1 MB, the core's second-level cache), and the 8 x 4 blocks go stripe of 8 rows by stripe:
// a stripe's rows of the k block (16 KB) stay in the first-level cache while all column panels pass over them.
// From the second k block on, a block continues from the partial sums the previous k block stored in T (a
// store and a load are exact). Same contract as syrk_lower. (Packing the rows too, into [k][4] panels of 512
// rows, was as fast on wide products and half as fast on the 32-column panel products.)
constexpr Index kPackK = 256;
constexpr Index kPackColGroup = 512;  // a multiple of 4
constexpr Index kPackMinCols = 8, kPackMinK = 8;

// Columns per panel of a supernode's own factorization (factor_supernode).
constexpr Index kPanel = 32;

// One 8 x 4 register block of syrk_lower over a k block: rows a1[k * lda + i], a2[k * lda + i] (i < 4), the columns
// (scaled) b[k * 4 + j]; continues T's partial sums unless first. (Written as syrk_lower's block is, copies into
// a[8] and b[4] first: the compilers then keep the block in vector registers, 16 two-wide multiply-adds per k on
// arm64, where per-panel loops came out as a mix of vector and scalar operations at half the rate.)
void syrk_block_8x4(const double* a1, const double* a2, size_t lda, const double* b, Index kc, double* Tb, size_t ldT,
                    bool first) {
  double acc[4][8];
  for (int j = 0; j < 4; ++j)
    for (int i = 0; i < 8; ++i) acc[j][i] = first ? 0.0 : Tb[static_cast<size_t>(j) * ldT + i];
  for (Index k = 0; k < kc; ++k) {
    double a[8], bk[4];
    for (int i = 0; i < 4; ++i) a[i] = a1[static_cast<size_t>(k) * lda + i];
    for (int i = 0; i < 4; ++i) a[4 + i] = a2[static_cast<size_t>(k) * lda + i];
    for (int j = 0; j < 4; ++j) bk[j] = b[static_cast<size_t>(k) * 4 + j];
    for (int j = 0; j < 4; ++j)
      for (int i = 0; i < 8; ++i) acc[j][i] += a[i] * bk[j];
  }
  for (int j = 0; j < 4; ++j)
    for (int i = 0; i < 8; ++i) Tb[static_cast<size_t>(j) * ldT + i] = acc[j][i];
}

// The per-entry sums of syrk_lower's remainder loop, sum_k (x_r x_c) s_k, over a k block for the rows [ra, rz) (Xk:
// the k block's first column of X) and the columns [c0, c0 + cw) (unscaled, xc[k * 4 + j]); S: the k block's
// signs (null: all +1). Continues T's partial sums unless first.
void syrk_remainder(const double* Xk, size_t ld, Index kc, Index ra, Index rz, const double* xc, Index c0, Index cw,
                    const double* S, double* T, size_t ldT, bool first) {
  for (Index r = ra; r < rz; ++r) {
    double s[4] = {};
    if (!first)
      for (Index j = 0; j < cw; ++j) s[j] = T[static_cast<size_t>(c0 + j) * ldT + r];
    for (Index k = 0; k < kc; ++k) {
      const double a = Xk[static_cast<size_t>(k) * ld + r];
      const double* ck = xc + static_cast<size_t>(k) * 4;
      for (int j = 0; j < 4; ++j) s[j] += a * ck[j] * (S ? S[k] : 1.0);
    }
    for (Index j = 0; j < cw; ++j) T[static_cast<size_t>(c0 + j) * ldT + r] = s[j];
  }
}

bool syrk_lower_packed(const double* X, size_t ld, Index kw, Index nc, Index r0, Index r1, double* T, size_t ldT,
                       const double* S, bool interruptible, const std::atomic<bool>* stop) {
  // Per thread, grown as needed: the column panels of a group (1 MB) and one unscaled [k][4] panel.
  thread_local heap::scratch_vector<double> bp, cp;  // past the counted heap (core/heap_count.hpp)
  const Index ncu = std::min(nc, r1);                        // columns at or past r1 have no entries in these rows
  const Index nfull = 4 * std::min((ncu + 3) / 4, nc / 4);  // the full column blocks start in [0, nfull)
  double since_check = 0.0;
  for (Index k0 = 0; k0 < kw; k0 += kPackK) {
    const Index kc = std::min(kPackK, kw - k0);
    const bool first = k0 == 0;
    const double* Sk = S ? S + k0 : nullptr;
    const double* Xk = X + static_cast<size_t>(k0) * ld;
    const size_t panel = static_cast<size_t>(kc) * 4;
    cp.resize(panel);
    for (Index g0 = 0; g0 < nfull; g0 += kPackColGroup) {
      const Index g1 = std::min(nfull, g0 + kPackColGroup);
      if (stop && stop->load(std::memory_order_relaxed)) return false;
      if (interruptible && interrupted_or_expired()) return false;
      bp.resize(static_cast<size_t>(g1 - g0) / 4 * panel);
      for (Index k = 0; k < kc; ++k) {
        const double* xk = Xk + static_cast<size_t>(k) * ld;
        const double sk = Sk ? Sk[k] : 1.0;
        double* dst = bp.data() + static_cast<size_t>(k) * 4;
        for (Index c0 = g0; c0 < g1; c0 += 4, dst += panel)
          for (int j = 0; j < 4; ++j) dst[j] = xk[c0 + j] * sk;
      }
      // Row stripes of 8 from max(r0, g0) rounded down to r0's phase: column block c0 has its 8-row blocks at
      // s + 8t, s = max(r0, c0), so in stripe rs at rs + ((s - r0) & 7) once that is >= s.
      for (Index rs = r0 + (std::max(r0, g0) - r0) / 8 * 8; rs < r1; rs += 8) {
        for (Index c0 = g0; c0 < g1; c0 += 4) {
          const Index s = std::max(r0, c0);
          const Index rb = rs + ((s - r0) & 7);
          if (rb < s) break;  // s grows with c0
          if (rb + 8 > r1) continue;
          syrk_block_8x4(Xk + rb, Xk + rb + 4, ld, bp.data() + static_cast<size_t>((c0 - g0) / 4) * panel, kc,
                         T + static_cast<size_t>(c0) * ldT + rb, ldT, first);
        }
        since_check += 8.0 * kc * (g1 - g0);
        if (since_check >= 2e7) {
          since_check = 0.0;
          if (stop && stop->load(std::memory_order_relaxed)) return false;
          if (interruptible && interrupted_or_expired()) return false;
        }
      }
      // Rows after each column block's last 8-row block.
      for (Index c0 = g0; c0 < g1; c0 += 4) {
        const Index s = std::max(r0, c0);
        if (s >= r1 || (r1 - s) % 8 == 0) continue;
        for (Index k = 0; k < kc; ++k)
          for (int j = 0; j < 4; ++j) cp[static_cast<size_t>(k) * 4 + j] = Xk[static_cast<size_t>(k) * ld + c0 + j];
        syrk_remainder(Xk, ld, kc, s + (r1 - s) / 8 * 8, r1, cp.data(), c0, 4, Sk, T, ldT, first);
      }
    }
    if (nc % 4 != 0 && nc / 4 * 4 < ncu) {
      // A partial column block: every row through the per-entry sums.
      const Index c0 = nc / 4 * 4, cw = nc - c0;
      for (Index k = 0; k < kc; ++k)
        for (int j = 0; j < 4; ++j)
          cp[static_cast<size_t>(k) * 4 + j] = j < cw ? Xk[static_cast<size_t>(k) * ld + c0 + j] : 0.0;
      syrk_remainder(Xk, ld, kc, std::max(r0, c0), r1, cp.data(), c0, cw, Sk, T, ldT, first);
    }
  }
  return true;
}

// Elimination tree from the row lists (Liu's algorithm with path compression).
std::vector<Index> etree(Index n, const std::vector<Index>& rstart, const std::vector<Index>& rcols) {
  std::vector<Index> parent(static_cast<size_t>(n), -1), anc(static_cast<size_t>(n), -1);
  for (Index i = 0; i < n; ++i) {
    for (Index k = rstart[i]; k < rstart[i + 1]; ++k) {
      Index r = rcols[k];
      while (anc[r] != -1 && anc[r] != i) {
        const Index t = anc[r];
        anc[r] = i;
        r = t;
      }
      if (anc[r] == -1) {
        anc[r] = i;
        parent[r] = i;
      }
    }
  }
  return parent;
}

}  // namespace

SparseCholesky::SparseCholesky() = default;
SparseCholesky::~SparseCholesky() = default;
SparseCholesky::SparseCholesky(SparseCholesky&&) noexcept = default;
SparseCholesky& SparseCholesky::operator=(SparseCholesky&&) noexcept = default;

bool SparseCholesky::syrk_rows(const double* X, size_t ld, Index kw, Index nc, Index nr, double* T, size_t ldT,
                               const double* S, RowsDone rows_done, void* ctx) {
  const double work = static_cast<double>(kw) * nc * nr;
  const bool pack_on = (pack < 0 ? chol_pack_env() : pack) > 0;
  // The packed panels pay when the products reuse them: at least two column blocks and a few steps of k.
  const bool packed = pack_on && nc >= kPackMinCols && kw >= kPackMinK;
  auto syrk = packed ? syrk_lower_packed : syrk_lower;
  if (!pool_ || work < 4e5 || nr < 64) {
    // MILP_CHOL_PACK: the callers check stop requests before products of less than kCheckWork multiply-adds.
    const bool checks = !pack_on || work >= kCheckWork;
    if (!syrk(X, ld, kw, nc, 0, nr, T, ldT, S, interruptible && checks, checks ? stop : nullptr)) return false;
    if (rows_done) rows_done(ctx, 0, nr);
    return true;
  }
  // Row chunks (multiples of 8 rows); the rows above the first columns cost less, so use more
  // chunks than threads.
  const Index chunks = std::min<Index>(4 * pool_->size(), nr / 32);
  const Index step = ((nr + chunks - 1) / chunks + 7) / 8 * 8;
  const int tasks = static_cast<int>((nr + step - 1) / step);
  std::atomic<bool> complete{true};
  // The pool's threads see this thread's interrupt flags and deadline for the task (they are thread-local).
  const detail::InterruptState caller = detail::t_interrupt;
  pool_->run(tasks, [&](int t) {
    const detail::InterruptState saved = detail::t_interrupt;
    detail::t_interrupt = caller;
    const Index r0 = static_cast<Index>(t) * step, r1 = std::min(nr, r0 + step);
    if (complete.load(std::memory_order_relaxed)) {
      if (!syrk(X, ld, kw, nc, r0, r1, T, ldT, S, interruptible, stop)) {
        complete.store(false);
      } else if (rows_done) {
        rows_done(ctx, r0, r1);
      }
    }
    detail::t_interrupt = saved;
  });
  return complete.load();
}

void SparseCholesky::panel_rows_below(double* P, size_t ld, Index pw, Index ra, Index rz, const double* lmul,
                                      const double* scale) {
  // Row by row, the entry (r, j) gets what the column loop gives it: minus P[r, k] * lmul[j][k] for k = 0, ...,
  // j - 1 in turn (P[r, k] final by then), then times scale[j]. Groups of 8 rows keep their part of the panel
  // in the first-level cache and in registers, where the column loop streams each column once per k.
  auto rows = [&](Index r0, Index r1) {
    Index rb = r0;
    for (; rb + 8 <= r1; rb += 8) {
      for (Index j = 0; j < pw; ++j) {
        double* cj = P + static_cast<size_t>(j) * ld + rb;
        double acc[8];
        for (int i = 0; i < 8; ++i) acc[i] = cj[i];
        for (Index k = 0; k < j; ++k) {
          const double l = lmul[j * kPanel + k];
          if (l == 0.0) continue;
          const double* ck = P + static_cast<size_t>(k) * ld + rb;
          for (int i = 0; i < 8; ++i) acc[i] -= ck[i] * l;
        }
        const double m = scale[j];
        for (int i = 0; i < 8; ++i) cj[i] = acc[i] * m;
      }
    }
    if (rb == r1) return;
    for (Index j = 0; j < pw; ++j) {
      double* cj = P + static_cast<size_t>(j) * ld;
      for (Index k = 0; k < j; ++k) {
        const double l = lmul[j * kPanel + k];
        if (l == 0.0) continue;
        const double* ck = P + static_cast<size_t>(k) * ld;
        for (Index r = rb; r < r1; ++r) cj[r] -= ck[r] * l;
      }
      for (Index r = rb; r < r1; ++r) cj[r] *= scale[j];
    }
  };
  const Index nr = rz - ra;
  if (!pool_ || 0.5 * nr * pw * pw < 4e5 || nr < 64) {
    rows(ra, rz);
    return;
  }
  const Index chunks = std::min<Index>(pool_->size(), nr / 32);
  const Index step = ((nr + chunks - 1) / chunks + 7) / 8 * 8;
  pool_->run(static_cast<int>((nr + step - 1) / step), [&](int t) {
    const Index r0 = ra + static_cast<Index>(t) * step;
    rows(r0, std::min(rz, r0 + step));
  });
}

bool SparseCholesky::analyze(Index n, const std::vector<Index>& start, const std::vector<Index>& index,
                             const std::vector<Index>* perm, const std::vector<int8_t>* signs) {
  n_ = n;
  if (n < 0 || static_cast<Index>(start.size()) != n + 1) return false;
  nnz_in_ = start[n];
  if (static_cast<Index>(index.size()) < nnz_in_) return false;
  std::vector<Index> diag_entry(static_cast<size_t>(n), -1);
  for (Index c = 0; c < n; ++c) {
    for (Index k = start[c]; k < start[c + 1]; ++k) {
      if (index[k] < c || index[k] >= n) return false;
      if (index[k] == c && diag_entry[c] < 0) diag_entry[c] = k;
    }
  }
  for (Index c = 0; c < n; ++c) {
    if (diag_entry[c] < 0) return false;
  }
  if (perm) {
    perm_ = *perm;
    if (static_cast<Index>(perm_.size()) != n) return false;
  } else {
    perm_ = amd_order(n, start, index, stop);
    if (static_cast<Index>(perm_.size()) != n) return false;
  }
  pinv_.assign(static_cast<size_t>(n), -1);
  for (Index k = 0; k < n; ++k) {
    if (perm_[k] < 0 || perm_[k] >= n || pinv_[perm_[k]] >= 0) return false;
    pinv_[perm_[k]] = k;
  }

  // Postorder the elimination tree (supernodes become contiguous), then recompute it.
  std::vector<Index> rstart, rcols;
  permuted_rows(n, start, index, pinv_, rstart, rcols);
  std::vector<Index> parent = etree(n, rstart, rcols);
  {
    std::vector<Index> head(static_cast<size_t>(n), -1), nxt(static_cast<size_t>(n), -1);
    for (Index j = n - 1; j >= 0; --j) {
      if (parent[j] >= 0) {
        nxt[j] = head[parent[j]];
        head[parent[j]] = j;
      }
    }
    std::vector<Index> post;
    post.reserve(static_cast<size_t>(n));
    std::vector<Index> stack;
    for (Index r = 0; r < n; ++r) {
      if (parent[r] >= 0) continue;
      stack.push_back(r);
      while (!stack.empty()) {
        const Index v = stack.back();
        if (head[v] >= 0) {
          const Index c = head[v];
          head[v] = nxt[c];
          stack.push_back(c);
        } else {
          stack.pop_back();
          post.push_back(v);
        }
      }
    }
    std::vector<Index> p2(static_cast<size_t>(n));
    for (Index k = 0; k < n; ++k) p2[k] = perm_[post[k]];
    perm_ = std::move(p2);
    for (Index k = 0; k < n; ++k) pinv_[perm_[k]] = k;
  }
  permuted_rows(n, start, index, pinv_, rstart, rcols);
  parent = etree(n, rstart, rcols);

  // Column counts of L from the row subtrees.
  std::vector<long long> cnt(static_cast<size_t>(n), 1);
  too_large_ = false;
  {
    std::vector<Index> visited(static_cast<size_t>(n), -1);
    long long total = n;
    for (Index i = 0; i < n; ++i) {
      visited[i] = i;
      for (Index k = rstart[i]; k < rstart[i + 1]; ++k) {
        for (Index j = rcols[k]; visited[j] != i; j = parent[j]) {
          visited[j] = i;
          ++cnt[j];
          ++total;
        }
      }
      if (nnz_limit > 0 && total > nnz_limit) {
        too_large_ = true;
        if (count_work) work::add(12 * (static_cast<long long>(nnz_in_) + total));  // analyze_work() so far
        return false;
      }
    }
  }
  flops_ = 0.0;
  for (Index j = 0; j < n; ++j) flops_ += static_cast<double>(cnt[j]) * static_cast<double>(cnt[j]);

  // Fundamental supernodes, then relaxed amalgamation of a child into its adjacent parent.
  struct Group {
    Index first, last;  // columns [first, last]
    long long rows, nnz;
  };
  std::vector<Group> groups;
  {
    std::vector<Group> fund;
    for (Index j = 0; j < n; ++j) {
      if (j > 0 && parent[j - 1] == j && cnt[j - 1] == cnt[j] + 1) {
        fund.back().last = j;
        fund.back().nnz += cnt[j];
      } else {
        fund.push_back({j, j, cnt[j], cnt[j]});
      }
    }
    auto stored = [](long long w, long long rows) { return w * rows - w * (w - 1) / 2; };
    for (const Group& g : fund) {
      if (!groups.empty()) {
        Group& cur = groups.back();
        if (parent[cur.last] == g.first) {
          const long long w = g.last - cur.first + 1;
          const long long rows = (cur.last - cur.first + 1) + g.rows;
          const long long st = stored(w, rows), nz = cur.nnz + g.nnz;
          if (w <= relax_small || (w <= relax_cols && static_cast<double>(st - nz) <= relax_zeros * static_cast<double>(st))) {
            cur.last = g.last;
            cur.rows = rows;
            cur.nnz = nz;
            continue;
          }
        }
      }
      groups.push_back(g);
    }
  }
  const Index ns = static_cast<Index>(groups.size());
  sn_first_.assign(static_cast<size_t>(ns) + 1, n);
  sn_of_col_.assign(static_cast<size_t>(n), 0);
  for (Index s = 0; s < ns; ++s) {
    sn_first_[s] = groups[s].first;
    for (Index j = groups[s].first; j <= groups[s].last; ++j) sn_of_col_[j] = s;
  }

  // Row structures: own columns, rows of P M P^T below the supernode, and the rows of the child
  // supernodes below it.
  std::vector<Index> cstart(static_cast<size_t>(n) + 1, 0), crows;  // strictly lower, column-wise
  for (Index i = 0; i < n; ++i)
    for (Index k = rstart[i]; k < rstart[i + 1]; ++k) ++cstart[rcols[k] + 1];
  for (Index j = 0; j < n; ++j) cstart[j + 1] += cstart[j];
  crows.resize(static_cast<size_t>(cstart[n]));
  {
    std::vector<Index> fill(cstart.begin(), cstart.end() - 1);
    for (Index i = 0; i < n; ++i)
      for (Index k = rstart[i]; k < rstart[i + 1]; ++k) crows[fill[rcols[k]]++] = i;
  }
  std::vector<Index> child_head(static_cast<size_t>(ns), -1), child_next(static_cast<size_t>(ns), -1);
  std::vector<Index> mark(static_cast<size_t>(n), -1);
  sn_rstart_.assign(1, 0);
  sn_rows_.clear();
  std::vector<Index> off;
  for (Index s = 0; s < ns; ++s) {
    const Index f = sn_first_[s], e = sn_first_[s + 1];
    off.clear();
    for (Index j = f; j < e; ++j) {
      for (Index k = cstart[j]; k < cstart[j + 1]; ++k) {
        const Index r = crows[k];
        if (r >= e && mark[r] != s) {
          mark[r] = s;
          off.push_back(r);
        }
      }
    }
    for (Index c = child_head[s]; c >= 0; c = child_next[c]) {
      for (Index k = sn_rstart_[c] + (sn_first_[c + 1] - sn_first_[c]); k < sn_rstart_[c + 1]; ++k) {
        const Index r = sn_rows_[k];
        if (r >= e && mark[r] != s) {
          mark[r] = s;
          off.push_back(r);
        }
      }
    }
    std::sort(off.begin(), off.end());
    for (Index j = f; j < e; ++j) sn_rows_.push_back(j);
    sn_rows_.insert(sn_rows_.end(), off.begin(), off.end());
    sn_rstart_.push_back(static_cast<Index>(sn_rows_.size()));
    if (!off.empty()) {
      const Index p = sn_of_col_[off[0]];
      child_next[s] = child_head[p];
      child_head[p] = s;
    }
  }
  sn_xstart_.assign(static_cast<size_t>(ns) + 1, 0);
  factor_nnz_ = 0;
  for (Index s = 0; s < ns; ++s) {
    const size_t w = static_cast<size_t>(sn_first_[s + 1] - sn_first_[s]);
    const size_t rows = static_cast<size_t>(sn_rstart_[s + 1] - sn_rstart_[s]);
    sn_xstart_[s + 1] = sn_xstart_[s] + w * rows;
    factor_nnz_ += static_cast<long long>(w * rows - w * (w - 1) / 2);
  }
  // The factor's values are allocated by the first factorize(): an analysis that only serves a comparison or a
  // budget check (the barrier analyzes two systems and keeps one; neos-5104907-jarama: 4.2 GB zero-filled here
  // for the system not used, 10.5 GB peak under an 8 GB limit) costs no factor memory.
  std::vector<double>().swap(lx_);

  // Where each input entry goes.
  entry_pos_.assign(static_cast<size_t>(nnz_in_), 0);
  diag_entry_.assign(static_cast<size_t>(n), -1);
  for (Index c = 0; c < n; ++c) {
    for (Index k = start[c]; k < start[c + 1]; ++k) {
      const Index pr = pinv_[index[k]], pc = pinv_[c];
      const Index i = std::max(pr, pc), j = std::min(pr, pc);
      const Index s = sn_of_col_[j];
      const Index* rb = sn_rows_.data() + sn_rstart_[s];
      const Index* re = sn_rows_.data() + sn_rstart_[s + 1];
      const Index lr = static_cast<Index>(std::lower_bound(rb, re, i) - rb);
      const size_t rows = static_cast<size_t>(re - rb);
      entry_pos_[k] = sn_xstart_[s] + static_cast<size_t>(j - sn_first_[s]) * rows + static_cast<size_t>(lr);
    }
  }
  diag_.assign(static_cast<size_t>(n), 0.0);
  psign_.clear();
  if (signs) {
    psign_.assign(static_cast<size_t>(n), 1.0);
    for (Index k = 0; k < n; ++k) psign_[k] = (*signs)[perm_[k]] < 0 ? -1.0 : 1.0;
  }
  if (count_work) work::add(analyze_work());
  return true;
}

bool SparseCholesky::factorize(const std::vector<double>& value) {
  if (count_work) work::add(factorize_work());
  if (threads > 1 && (!pool_ || pool_->size() != threads) && flops_ > 1e7) pool_ = std::make_unique<WorkerPool>(threads);
  if (threads <= 1) pool_.reset();
  lx_.assign(sn_xstart_.back(), 0.0);
  for (Index k = 0; k < nnz_in_; ++k) lx_[entry_pos_[k]] += value[k];
  const Index ns = num_supernodes();
  for (Index s = 0; s < ns; ++s) {
    const size_t rows = static_cast<size_t>(sn_rstart_[s + 1] - sn_rstart_[s]);
    for (Index j = sn_first_[s]; j < sn_first_[s + 1]; ++j) {
      const size_t c = static_cast<size_t>(j - sn_first_[s]);
      diag_[j] = lx_[sn_xstart_[s] + c * rows + c];
    }
  }
  dropped_ = 0;
  wrong_sign_ = 0;
  std::vector<Index> relmap(static_cast<size_t>(n_), 0), link_head(static_cast<size_t>(ns), -1),
      link_next(static_cast<size_t>(ns), -1), kpos(static_cast<size_t>(ns), 0), rowmap;
  std::vector<double> work;
  const bool packed = (pack < 0 ? chol_pack_env() : pack) > 0;
  check_work_ = kCheckWork;  // the first stop_due() checks
  for (Index s = 0; s < ns; ++s) {
    if (packed ? stop_due(0.0) : stop_requested()) return false;
    if (!factor_supernode(s, relmap, work, link_head, link_next, kpos, rowmap)) return false;
  }
  for (double v : lx_) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

bool SparseCholesky::stop_due(double work) {
  // At least 1e3 per call: a check at least every 2e4 calls, about a millisecond of products of a few columns.
  check_work_ += std::max(work, 1e3);
  if (check_work_ < kCheckWork) return false;
  check_work_ = 0.0;
  return stop_requested();
}

bool SparseCholesky::factor_supernode(Index J, std::vector<Index>& relmap, std::vector<double>& work,
                                      std::vector<Index>& link_head, std::vector<Index>& link_next,
                                      std::vector<Index>& kpos, std::vector<Index>& rowmap) {
  const Index fJ = sn_first_[J], eJ = sn_first_[J + 1];
  const Index wJ = eJ - fJ;
  const Index* RJ = sn_rows_.data() + sn_rstart_[J];
  const Index nrJ = sn_rstart_[J + 1] - sn_rstart_[J];
  double* LJ = lx_.data() + sn_xstart_[J];
  for (Index r = 0; r < nrJ; ++r) relmap[RJ[r]] = r;
  // MILP_CHOL_PACK: packed products (syrk_rows), the updates applied by the threads that computed them, the rows
  // below each panel's diagonal block in groups (panel_rows_below); the same factor bit for bit.
  const bool packed = (pack < 0 ? chol_pack_env() : pack) > 0;

  // Updates from the descendant supernodes K with rows in [fJ, eJ).
  Index K = link_head[J];
  link_head[J] = -1;
  while (K >= 0) {
    if (!packed && stop_requested()) return false;
    const Index nextK = link_next[K];
    const Index* RK = sn_rows_.data() + sn_rstart_[K];
    const Index nrK = sn_rstart_[K + 1] - sn_rstart_[K];
    const Index wK = sn_first_[K + 1] - sn_first_[K];
    const double* LK = lx_.data() + sn_xstart_[K];
    const Index p = kpos[K];
    Index q = p;
    while (q < nrK && RK[q] < eJ) ++q;
    const Index nc = q - p, nr = nrK - p;
    // MILP_CHOL_PACK: stop requests once per kCheckWork multiply-adds, not per product (a clock read each, 40% of
    // the factorization on ns1760995: 1.6 million products of one to three columns per factorization).
    if (packed && stop_due(static_cast<double>(wK) * nc * nr)) return false;
    // T = LK[p:nrK, :] * LK[p:q, :]^T (nr x nc, lower part).
    work.resize(static_cast<size_t>(nr) * static_cast<size_t>(nc));
    // T's rows [r0, r1) into J (each entry of J once). MILP_CHOL_PACK: by the thread that computed the rows; from 4
    // columns on, the rows' positions in J looked up once (rowmap), not once per column.
    const bool mapped = packed && nc >= 4;
    if (mapped) {
      rowmap.resize(static_cast<size_t>(nr));
      for (Index r = 0; r < nr; ++r) rowmap[r] = relmap[RK[p + r]];
    }
    auto scatter = [&](Index r0, Index r1) {
      for (Index c = 0; c < std::min(nc, r1); ++c) {
        double* dst = LJ + static_cast<size_t>(RK[p + c] - fJ) * nrJ;
        const double* T0 = work.data() + static_cast<size_t>(c) * nr;
        if (mapped) {
          for (Index r = std::max(c, r0); r < r1; ++r) dst[rowmap[r]] -= T0[r];
        } else {
          for (Index r = std::max(c, r0); r < r1; ++r) dst[relmap[RK[p + r]]] -= T0[r];
        }
      }
    };
    const RowsDone scatter_rows = [](void* f, Index r0, Index r1) { (*static_cast<decltype(scatter)*>(f))(r0, r1); };
    if (!syrk_rows(LK + p, static_cast<size_t>(nrK), wK, nc, nr, work.data(), static_cast<size_t>(nr),
                   psign_.empty() ? nullptr : psign_.data() + sn_first_[K], packed ? scatter_rows : nullptr, &scatter)) {
      return false;  // stopped part-way
    }
    if (!packed) scatter(0, nr);
    kpos[K] = q;
    if (q < nrK) {
      const Index S2 = sn_of_col_[RK[q]];
      link_next[K] = link_head[S2];
      link_head[S2] = K;
    }
    K = nextK;
  }

  // Dense factorization of the supernode's trapezoid: panels of kPanel columns; each panel is
  // first updated by all columns left of it (one blocked product), then factored column by column.
  for (Index j0 = 0; j0 < wJ; j0 += kPanel) {
    const Index j1 = std::min(wJ, j0 + kPanel), pw = j1 - j0, nr = nrJ - j0;
    // Large dense supernodes take seconds: stop requests are checked per panel.
    if (j0 > 0 && stop_requested()) return false;
    if (j0 > 0) {
      work.resize(static_cast<size_t>(nr) * static_cast<size_t>(pw));
      auto subtract = [&](Index r0, Index r1) {
        for (Index c = 0; c < std::min(pw, r1); ++c) {
          double* dst = LJ + static_cast<size_t>(j0 + c) * nrJ + j0;
          const double* T0 = work.data() + static_cast<size_t>(c) * nr;
          for (Index r = std::max(c, r0); r < r1; ++r) dst[r] -= T0[r];
        }
      };
      const RowsDone subtract_rows = [](void* f, Index r0, Index r1) {
        (*static_cast<decltype(subtract)*>(f))(r0, r1);
      };
      if (!syrk_rows(LJ + j0, static_cast<size_t>(nrJ), j0, pw, nr, work.data(), static_cast<size_t>(nr),
                     psign_.empty() ? nullptr : psign_.data() + fJ, packed ? subtract_rows : nullptr, &subtract)) {
        return false;  // stopped part-way
      }
      if (!packed) subtract(0, nr);
    }
    // MILP_CHOL_PACK: the column loop covers only the panel's diagonal block (rows < j1); the rows below follow
    // in groups of 8 (panel_rows_below), with the same operations per entry.
    const Index rend = packed ? j1 : nrJ;
    double lmul[kPanel * kPanel], scale[kPanel];  // lmul[j * kPanel + k]: column k's factor in column j's update
    for (Index j = j0; j < j1; ++j) {
      double* cj = LJ + static_cast<size_t>(j) * nrJ;
      for (Index k = j0; k < j; ++k) {
        const double* ck = LJ + static_cast<size_t>(k) * nrJ;
        const double l = psign_.empty() ? ck[j] : ck[j] * psign_[fJ + k];
        lmul[(j - j0) * kPanel + (k - j0)] = l;
        if (l == 0.0) continue;
        for (Index r = j; r < rend; ++r) cj[r] -= ck[r] * l;
      }
      const double sgn = psign_.empty() ? 1.0 : psign_[fJ + j];
      const double d = sgn * cj[j];
      double mult;  // the rows below the pivot are multiplied by this
      if (!(d > pivot_tol * std::abs(diag_[fJ + j])) || !(d > 1e-300)) {
        ++dropped_;
        if (d < 0.0) ++wrong_sign_;
        if (dynamic_reg > 0.0) {
          // Dynamic regularization: the pivot becomes dynamic_reg with its sign (callers refine the solution).
          const double sd = std::sqrt(dynamic_reg);
          mult = sgn / sd;
          cj[j] = sd;
        } else {
          // Dropped pivot: a huge diagonal makes this component of the solution ~0.
          cj[j] = 1e64;
          mult = 1e-64;
        }
      } else {
        const double sd = std::sqrt(d);  // L_rj = K_rj / (s_j L_jj)
        mult = sgn / sd;
        cj[j] = sd;
      }
      scale[j - j0] = mult;
      for (Index r = j + 1; r < rend; ++r) cj[r] *= mult;
    }
    if (packed && j1 < nrJ) panel_rows_below(LJ + static_cast<size_t>(j0) * nrJ, nrJ, pw, j1, nrJ, lmul, scale);
  }
  if (nrJ > wJ) {
    kpos[J] = wJ;
    const Index S2 = sn_of_col_[RJ[wJ]];
    link_next[J] = link_head[S2];
    link_head[S2] = J;
  }
  return true;
}

void SparseCholesky::solve(std::vector<double>& b) const { solve(b.data()); }

void SparseCholesky::solve(double* b) const {
  if (count_work) work::add(solve_work());
  std::vector<double> x(static_cast<size_t>(n_));
  for (Index k = 0; k < n_; ++k) x[k] = b[perm_[k]];
  const Index ns = num_supernodes();
  for (Index J = 0; J < ns; ++J) {
    const Index fJ = sn_first_[J], wJ = sn_first_[J + 1] - fJ;
    const Index* RJ = sn_rows_.data() + sn_rstart_[J];
    const Index nrJ = sn_rstart_[J + 1] - sn_rstart_[J];
    const double* LJ = lx_.data() + sn_xstart_[J];
    for (Index j = 0; j < wJ; ++j) {
      const double* cj = LJ + static_cast<size_t>(j) * nrJ;
      const double xj = x[fJ + j] / cj[j];
      x[fJ + j] = xj;
      if (xj == 0.0) continue;
      for (Index r = j + 1; r < nrJ; ++r) x[RJ[r]] -= cj[r] * xj;
    }
  }
  if (!psign_.empty()) {
    for (Index k = 0; k < n_; ++k) x[k] *= psign_[k];
  }
  for (Index J = ns - 1; J >= 0; --J) {
    const Index fJ = sn_first_[J], wJ = sn_first_[J + 1] - fJ;
    const Index* RJ = sn_rows_.data() + sn_rstart_[J];
    const Index nrJ = sn_rstart_[J + 1] - sn_rstart_[J];
    const double* LJ = lx_.data() + sn_xstart_[J];
    for (Index j = wJ - 1; j >= 0; --j) {
      const double* cj = LJ + static_cast<size_t>(j) * nrJ;
      double s = x[fJ + j];
      for (Index r = j + 1; r < nrJ; ++r) s -= cj[r] * x[RJ[r]];
      x[fJ + j] = s / cj[j];
    }
  }
  for (Index k = 0; k < n_; ++k) b[perm_[k]] = x[k];
}

}  // namespace milp
