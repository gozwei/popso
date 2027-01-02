#include "milp/heuristics/paired_patterns.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>

#include "milp/core/log.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/heuristics/pack_repair.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/solver/solver.hpp"

namespace milp {

namespace {

std::atomic<int> g_mode_override{-1};

// The model's integers are taken up to 2^40. A block row has at most 2 * 64 entries, an amount is at most 14 and the
// ceiling at most 15 (the limits' maximum is 64 too): every activity, total and product below stays under 2^52, so the
// sums of the pattern search and of the deficit test need no overflow checks. The point itself is checked by
// integer_point_holds, whose sums are checked.
constexpr double kMaxInt = 1099511627776.0;  // 2^40
constexpr Index kMaxCeiling = 64;
constexpr long long kPollSteps = 4096;  // steps between two looks at the solve's limits
constexpr long long kNoLo = std::numeric_limits<long long>::min(), kNoHi = std::numeric_limits<long long>::max();

bool is_integer(double v) { return std::abs(v) <= kMaxInt && v == std::floor(v); }

enum ColType : char { kOther = 0, kQuantity = 1, kActivation = 2 };

ColType col_type(const MipProblem& p, Index j) {
  if (p.col_lb[j] != 0.0) return kOther;
  if (p.cost[j] == -1.0 && p.col_ub[j] >= 1.0 && (p.col_ub[j] == kInf || is_integer(p.col_ub[j]))) return kQuantity;
  if (p.cost[j] == 0.0 && p.is_int[j] && p.col_ub[j] == 1.0) return kActivation;
  return kOther;
}

struct Steps {
  const PairedPatternsLimits& lim;
  long long base;  // the recognition's
  long long done = 0, next_poll = 0;
  bool stopped = false;
  bool step(long long k = 1) {
    done += k;
    if (!stopped && done >= next_poll) {
      next_poll = done + kPollSteps;
      stopped = lim.stop && lim.stop(base + done);
    }
    return !stopped;
  }
};

// The recognised model. Local indices of a block: c for the quantity of commodity c, C + c for its activation.
struct Blocks {
  Index C = 0, B = 0;
  long long D = 0;
  std::vector<Index> qcol;     // B x C: the quantity column of commodity c in block b
  std::vector<Index> partner;  // per column: a quantity's activation (-1 for the others)
  std::vector<long long> qub;  // per commodity: the quantities' upper bound, rounded down (kNoHi: none)
  // The block rows (block 0's, in their canonical order), CSR over local indices, and their sides; the sides of the
  // rows the target fills exactly are set to that side.
  std::vector<Index> rstart{0}, ridx;
  std::vector<long long> rval, rlo, rhi;
  std::vector<char> tight;
  Index rows() const { return static_cast<Index>(rlo.size()); }
};

long long side(double v, long long none) { return v == kInf || v == -kInf ? none : static_cast<long long>(v); }

// The first pass: sizes, the columns' domains and costs, the rows' sides, then the coefficients, up to the first that
// does not fit. No memory.
const char* first_pass(const MipProblem& p, const PairedPatternsLimits& lim, long long& work) {
  if (!p.implications.empty() || p.nonlinear() || p.quadratic()) return "more than linear rows";
  if (p.display_sense < 0.0) return "a maximization";
  if (p.offset != 0.0) return "an objective offset";
  const Index n = p.num_cols(), m = p.num_rows();
  if (n < 8 || n > lim.max_cols || m > lim.max_rows || p.A.nnz() > lim.max_nnz) return "the size";
  Index nq = 0, na = 0;
  for (Index j = 0; j < n; ++j) {
    ++work;
    const ColType t = col_type(p, j);
    if (t == kOther) return "a column that is neither a quantity nor an activation";
    ++(t == kQuantity ? nq : na);
  }
  if (nq != na) return "unequal numbers of quantities and activations";
  for (Index i = 0; i < m; ++i) {
    ++work;
    const double lb = p.row_lb[i], ub = p.row_ub[i];
    if ((lb != -kInf && !is_integer(lb)) || (ub != kInf && !is_integer(ub))) return "a row side that is not an integer";
  }
  for (Index k = 0; k < p.A.nnz(); ++k) {
    ++work;
    if (!is_integer(p.A.value[k])) return "a coefficient that is not an integer";
  }
  return nullptr;
}

Index find(std::vector<Index>& parent, Index a) {
  while (parent[a] != a) a = parent[a] = parent[parent[a]];
  return a;
}

// The recognition after the first pass. Sets M and the report's sizes; r.deficit when a repeated row refuses the target.
const char* recognise(const MipProblem& p, const PairedPatternsLimits& lim, Blocks& M, PairedPatternsReport& r) {
  long long& work = r.scan_work;
  if (const char* why = first_pass(p, lim, work)) {
    r.early = true;
    return why;
  }
  const Index n = p.num_cols(), m = p.num_rows(), nnz = p.A.nnz();
  // The tables of the recognition, by their sizes (the largest of them all live at once).
  r.scratch_bytes = 3LL * 8 * nnz + 6LL * 8 * n + 4LL * 8 * m;
  if (r.scratch_bytes > lim.max_scratch_bytes) return "the size of the tables";
  // Rows by their entries.
  std::vector<Index> rs(static_cast<size_t>(m) + 1, 0), rc(static_cast<size_t>(nnz));
  std::vector<long long> rv(static_cast<size_t>(nnz));
  for (Index k = 0; k < nnz; ++k) ++rs[p.A.index[k] + 1];
  for (Index i = 0; i < m; ++i) rs[i + 1] += rs[i];
  {
    std::vector<Index> pos(rs.begin(), rs.end() - 1);
    for (Index j = 0; j < n; ++j) {
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
        const Index q = pos[p.A.index[k]]++;
        rc[q] = j;
        rv[q] = static_cast<long long>(p.A.value[k]);
      }
    }
  }
  work += 2LL * nnz + m;
  std::vector<char> type(static_cast<size_t>(n));
  for (Index j = 0; j < n; ++j) type[j] = col_type(p, j);
  // The ceilings: rows of quantities with unit coefficients and a finite upper side; of their sides, the one whose rows
  // hold every quantity once.
  std::vector<char> unit(static_cast<size_t>(m), 0);
  std::vector<double> sides;
  for (Index i = 0; i < m; ++i) {
    if (p.row_ub[i] == kInf || rs[i + 1] == rs[i]) continue;
    bool ok = true;
    for (Index q = rs[i]; q < rs[i + 1] && ok; ++q) ok = type[rc[q]] == kQuantity && rv[q] == 1;
    work += rs[i + 1] - rs[i];
    if (!ok) continue;
    unit[i] = 1;
    if (std::find(sides.begin(), sides.end(), p.row_ub[i]) == sides.end()) {
      if (static_cast<int>(sides.size()) >= lim.max_distinct_sides) return "too many sides of unit rows";
      sides.push_back(p.row_ub[i]);
    }
  }
  std::sort(sides.begin(), sides.end());
  Index nq = 0;
  for (Index j = 0; j < n; ++j) nq += type[j] == kQuantity;
  double ceiling = kInf;
  std::vector<Index> cover(static_cast<size_t>(n), 0);
  for (const double s : sides) {
    Index total = 0;
    for (Index i = 0; i < m; ++i) total += unit[i] && p.row_ub[i] == s ? rs[i + 1] - rs[i] : 0;
    work += m;
    if (total != nq) continue;
    std::fill(cover.begin(), cover.end(), 0);
    for (Index i = 0; i < m; ++i) {
      if (!unit[i] || p.row_ub[i] != s) continue;
      for (Index q = rs[i]; q < rs[i + 1]; ++q) ++cover[rc[q]];
    }
    work += n + total;
    bool partition = true;
    for (Index j = 0; j < n && partition; ++j) partition = type[j] != kQuantity || cover[j] == 1;
    if (!partition) continue;
    if (ceiling != kInf) return "two sides whose unit rows each hold every quantity once";
    ceiling = s;
  }
  if (ceiling == kInf) return "no unit rows that hold every quantity once";
  // Commodities: the ceiling rows, in row order.
  std::vector<Index> commodity(static_cast<size_t>(n), -1);
  std::vector<char> global(static_cast<size_t>(m), 0);
  Index C = 0, B = -1;
  double ceiling_lb = 0.0;
  for (Index i = 0; i < m; ++i) {
    if (!unit[i] || p.row_ub[i] != ceiling) continue;
    const Index len = rs[i + 1] - rs[i];
    if (B < 0) B = len, ceiling_lb = p.row_lb[i];
    if (len != B) return "ceilings of different lengths";
    if (p.row_lb[i] != ceiling_lb) return "ceilings of different lower sides";
    global[i] = 1;
    for (Index q = rs[i]; q < rs[i + 1]; ++q) commodity[rc[q]] = C;
    ++C;
  }
  work += m;
  if (C < 2 || C > lim.max_commodities) return "the number of commodities";
  if (B < 2 || B > lim.max_blocks) return "the number of blocks";
  // Activations: one row a x - b y <= 0 (a, b > 0) per quantity, a different activation for each.
  M.partner.assign(static_cast<size_t>(n), -1);
  std::vector<Index> owner(static_cast<size_t>(n), -1);
  for (Index i = 0; i < m; ++i) {
    if (global[i] || rs[i + 1] - rs[i] != 2 || p.row_lb[i] != -kInf || p.row_ub[i] != 0.0) continue;
    Index x = rc[rs[i]], y = rc[rs[i] + 1];
    long long a = rv[rs[i]], b = rv[rs[i] + 1];
    if (type[x] != kQuantity) std::swap(x, y), std::swap(a, b);
    if (type[x] != kQuantity || type[y] != kActivation || a <= 0 || b >= 0) continue;
    if (M.partner[x] >= 0 && M.partner[x] != y) return "a quantity with two activations";
    if (owner[y] >= 0 && owner[y] != x) return "an activation of two quantities";
    M.partner[x] = y;
    owner[y] = x;
  }
  work += m;
  for (Index j = 0; j < n; ++j) {
    if (type[j] == kQuantity && M.partner[j] < 0) return "a quantity without an activation";
  }
  // Blocks: the components of the other rows, numbered by their first column.
  std::vector<Index> parent(static_cast<size_t>(n));
  std::iota(parent.begin(), parent.end(), Index{0});
  for (Index i = 0; i < m; ++i) {
    if (global[i] || rs[i + 1] == rs[i]) continue;
    const Index a = find(parent, rc[rs[i]]);
    for (Index q = rs[i] + 1; q < rs[i + 1]; ++q) {
      const Index b = find(parent, rc[q]);
      if (a != b) parent[b] = a;
    }
  }
  work += nnz;
  std::vector<Index> block(static_cast<size_t>(n), -1), id(static_cast<size_t>(n), -1);
  Index blocks = 0;
  for (Index j = 0; j < n; ++j) {
    const Index root = find(parent, j);
    if (id[root] < 0) {
      if (blocks == B) return "more components than blocks";
      id[root] = blocks++;
    }
    block[j] = id[root];
  }
  work += n;
  if (blocks != B) return "fewer components than blocks";
  M.qcol.assign(static_cast<size_t>(B) * C, -1);
  for (Index j = 0; j < n; ++j) {
    if (type[j] != kQuantity) continue;
    Index& slot = M.qcol[static_cast<size_t>(block[j]) * C + commodity[j]];
    if (slot >= 0) return "two quantities of a commodity in a block";
    slot = j;
  }
  work += n;
  // Local indices (the activation by its quantity's commodity).
  std::vector<Index> local(static_cast<size_t>(n), -1);
  for (Index j = 0; j < n; ++j) {
    if (type[j] == kQuantity) local[j] = commodity[j], local[M.partner[j]] = C + commodity[j];
  }
  // Domains: the quantities of a commodity alike in every block.
  M.qub.assign(static_cast<size_t>(C), kNoHi);
  for (Index c = 0; c < C; ++c) {
    const Index j0 = M.qcol[c];
    for (Index b = 1; b < B; ++b) {
      const Index j = M.qcol[static_cast<size_t>(b) * C + c];
      if (p.col_ub[j] != p.col_ub[j0] || p.is_int[j] != p.is_int[j0]) return "blocks that differ in a bound";
    }
    if (p.col_ub[j0] != kInf) M.qub[c] = static_cast<long long>(p.col_ub[j0]);
  }
  work += n;
  // Block rows in local indices, entries sorted; each block's rows sorted; every block's equal to block 0's.
  std::vector<std::vector<Index>> by_block(static_cast<size_t>(B));
  std::vector<std::pair<Index, long long>> canon(static_cast<size_t>(nnz));
  for (Index i = 0; i < m; ++i) {
    if (global[i]) continue;
    if (rs[i + 1] == rs[i]) {
      if (p.row_lb[i] > 0.0 || p.row_ub[i] < 0.0) return "an empty row that no point holds";
      continue;
    }
    by_block[block[rc[rs[i]]]].push_back(i);
    for (Index q = rs[i]; q < rs[i + 1]; ++q) canon[q] = {local[rc[q]], rv[q]};
    std::sort(canon.begin() + rs[i], canon.begin() + rs[i + 1]);
    work += 4LL * (rs[i + 1] - rs[i]);
  }
  const auto less = [&](Index a, Index b) {
    const Index la = rs[a + 1] - rs[a], lb = rs[b + 1] - rs[b];
    if (la != lb) return la < lb;
    if (p.row_lb[a] != p.row_lb[b]) return p.row_lb[a] < p.row_lb[b];
    if (p.row_ub[a] != p.row_ub[b]) return p.row_ub[a] < p.row_ub[b];
    return std::lexicographical_compare(canon.begin() + rs[a], canon.begin() + rs[a + 1], canon.begin() + rs[b],
                                        canon.begin() + rs[b + 1]);
  };
  const Index R = static_cast<Index>(by_block[0].size());
  for (Index b = 0; b < B; ++b) {
    std::vector<Index>& rows = by_block[b];
    if (static_cast<Index>(rows.size()) != R) return "blocks with different numbers of rows";
    std::sort(rows.begin(), rows.end(), less);
    work += 8LL * R + (rows.empty() ? 0 : rs[rows.back() + 1] - rs[rows.back()]) * R;
    if (b == 0) continue;
    for (Index t = 0; t < R; ++t) {
      if (less(rows[t], by_block[0][t]) || less(by_block[0][t], rows[t])) return "blocks that differ in a row";
    }
    work += 2LL * R;
  }
  r.commodities = C, r.blocks = B, r.block_rows = R;
  if (ceiling < 1.0 || ceiling > static_cast<double>(kMaxCeiling)) return "the ceiling";  // before it is an integer
  r.ceiling = static_cast<Index>(ceiling);
  // The template: block 0's rows.
  M.C = C, M.B = B, M.D = static_cast<long long>(ceiling);
  for (const Index i : by_block[0]) {
    for (Index q = rs[i]; q < rs[i + 1]; ++q) M.ridx.push_back(canon[q].first), M.rval.push_back(canon[q].second);
    M.rstart.push_back(static_cast<Index>(M.ridx.size()));
    M.rlo.push_back(side(p.row_lb[i], kNoLo));
    M.rhi.push_back(side(p.row_ub[i], kNoHi));
  }
  M.tight.assign(static_cast<size_t>(R), 0);
  // The deficit test. At the target every ceiling is met, each commodity's quantities sum to D. A block row of
  // quantities with positive coefficients a then sums over the blocks to D sum a, which B times a side must allow; at
  // equality every block meets that side (the target search requires it; nothing else does).
  for (Index t = 0; t < R; ++t) {
    bool repeated = true;
    long long total = 0;
    for (Index q = M.rstart[t]; q < M.rstart[t + 1] && repeated; ++q) {
      repeated = M.ridx[q] < C && M.rval[q] > 0;
      total += M.rval[q];
    }
    work += M.rstart[t + 1] - M.rstart[t];
    if (!repeated) continue;
    total *= M.D;
    if (M.rhi[t] != kNoHi) {
      if (total > B * M.rhi[t]) {
        r.deficit = true;
        return "a repeated row cannot hold the ceilings' total";
      }
      if (total == B * M.rhi[t]) M.tight[t] = 1, M.rlo[t] = M.rhi[t];
    }
    if (M.rlo[t] != kNoLo) {
      if (total < B * M.rlo[t]) {
        r.deficit = true;
        return "a repeated row cannot reach the ceilings' total";
      }
      if (total == B * M.rlo[t]) M.tight[t] = 1, M.rhi[t] = M.rlo[t];
    }
    r.tight_rows += M.tight[t];
  }
  if (M.D < lim.min_ceiling || M.D > lim.max_ceiling) return "the ceiling";
  return nullptr;
}

// The pattern search: one to K commodities in increasing order, amounts from `amounts`, the activations of the positive
// quantities at 1 and the others at 0, every block row within its sides (the tight ones at theirs).
struct PatternSearch {
  const Blocks& M;
  const PairedPatternsLimits& lim;
  Steps& steps;
  PairedPatternsReport& r;
  int K;
  std::vector<long long> amounts;
  // Columns of the template (local index -> rows).
  std::vector<Index> cstart, crow;
  std::vector<long long> cval;
  std::vector<long long> act;
  std::vector<char> monotone;  // all coefficients >= 0: an activity above its upper side stays above
  Index violated = 0, over = 0;
  // Rows with a lower side, all coefficients >= 0: suffix maxima over commodities of what one more can add.
  std::vector<Index> need;
  std::vector<long long> reach;  // need.size() x (C + 1)
  std::vector<Index> stack_c;
  std::vector<long long> stack_q;
  // The patterns found.
  std::vector<Index> pstart{0}, pc;
  std::vector<long long> pq;
  bool capped = false;
  long long max_trials;  // the limits', 8 times for the control of mode 3 (patterns of up to eight commodities)

  PatternSearch(const Blocks& m, const PairedPatternsLimits& l, Steps& s, PairedPatternsReport& rep, int k,
                std::vector<long long> am)
      : M(m), lim(l), steps(s), r(rep), K(k), amounts(std::move(am)), max_trials(l.max_trials * (k > 3 ? 8 : 1)) {
    const Index C = M.C, R = M.rows(), L = 2 * C;
    cstart.assign(static_cast<size_t>(L) + 1, 0);
    for (const Index c : M.ridx) ++cstart[c + 1];
    for (Index c = 0; c < L; ++c) cstart[c + 1] += cstart[c];
    crow.resize(M.ridx.size());
    cval.resize(M.ridx.size());
    std::vector<Index> pos(cstart.begin(), cstart.end() - 1);
    monotone.assign(static_cast<size_t>(R), 1);
    for (Index t = 0; t < R; ++t) {
      for (Index q = M.rstart[t]; q < M.rstart[t + 1]; ++q) {
        const Index at = pos[M.ridx[q]]++;
        crow[at] = t;
        cval[at] = M.rval[q];
        if (M.rval[q] < 0) monotone[t] = 0;
      }
    }
    act.assign(static_cast<size_t>(R), 0);
    for (Index t = 0; t < R; ++t) violated += out(t);
    const long long top = amounts.empty() ? 0 : amounts.back();
    for (Index t = 0; t < R; ++t) {
      if (!monotone[t] || M.rlo[t] == kNoLo || M.rlo[t] <= 0) continue;
      need.push_back(t);
    }
    reach.assign(need.size() * (static_cast<size_t>(C) + 1), 0);
    for (size_t u = 0; u < need.size(); ++u) {
      const Index t = need[u];
      long long* row = &reach[u * (static_cast<size_t>(C) + 1)];
      for (Index q = M.rstart[t]; q < M.rstart[t + 1]; ++q) {
        const Index c = M.ridx[q] < C ? M.ridx[q] : M.ridx[q] - C;
        const long long amt = M.ridx[q] < C ? std::min(top, M.qub[c]) : 1;
        row[c] += M.rval[q] * amt;
      }
      for (Index c = C - 1; c >= 0; --c) row[c] = std::max(row[c], row[c + 1]);
    }
    steps.step(static_cast<long long>(M.ridx.size()) * 3 + need.size() * (static_cast<size_t>(C) + 1));
  }

  bool out(Index t) const { return act[t] < M.rlo[t] || act[t] > M.rhi[t]; }

  // Local column k moves by d (x by an amount, y by +-1).
  void move(Index k, long long d) {
    for (Index e = cstart[k]; e < cstart[k + 1]; ++e) {
      const Index t = crow[e];
      const bool was = out(t), was_over = monotone[t] && act[t] > M.rhi[t];
      act[t] += cval[e] * d;
      violated += static_cast<Index>(out(t)) - static_cast<Index>(was);
      over += static_cast<Index>(monotone[t] && act[t] > M.rhi[t]) - static_cast<Index>(was_over);
    }
    steps.step(1 + cstart[k + 1] - cstart[k]);
  }

  // Whether `left` more commodities from `from` on can still lift every lower side.
  bool reachable(Index from, int left) {
    const size_t w = static_cast<size_t>(M.C) + 1;
    for (size_t u = 0; u < need.size(); ++u) {
      const Index t = need[u];
      if (act[t] < M.rlo[t] && act[t] + left * reach[u * w + from] < M.rlo[t]) return false;
    }
    steps.step(static_cast<long long>(need.size()));
    return true;
  }

  void record() {
    pc.insert(pc.end(), stack_c.begin(), stack_c.end());
    pq.insert(pq.end(), stack_q.begin(), stack_q.end());
    pstart.push_back(static_cast<Index>(pc.size()));
    ++r.by_size[stack_c.size()];
    if (static_cast<long long>(pstart.size()) - 1 > lim.max_patterns) capped = true;
  }

  void run(Index from, int depth) {
    for (Index c = from; c < M.C && !capped && !steps.stopped; ++c) {
      move(M.C + c, 1);
      long long at = 0;
      for (const long long q : amounts) {
        if (q > M.qub[c] || capped || steps.stopped) break;
        move(c, q - at);
        at = q;
        if (++r.trials > max_trials) capped = true;
        if (capped) break;
        if (over > 0) continue;
        stack_c.push_back(c);
        stack_q.push_back(q);
        if (violated == 0) record();
        if (depth + 1 < K && c + 1 < M.C && reachable(c + 1, K - depth - 1)) run(c + 1, depth + 1);
        stack_c.pop_back();
        stack_q.pop_back();
      }
      move(c, -at);
      move(M.C + c, -1);
    }
  }
};

// The master: one binary column per pattern, no objective. Rows (mode 1, 2), for each commodity c: N_q(c) = N_{D-q}(c)
// for 1 <= q < D/2, and sum_{q < D/2} N_q(c) = 1 (D even: 2 sum_{q < D/2} N_q(c) + N_{D/2}(c) = 2), where N_q(c) is the
// number of chosen patterns that give c the amount q; (mode 3) sum_q q N_q(c) = D. And one row: B patterns chosen.
// Null, or why no master can have a point (a commodity no pattern supplies).
const char* build_master(const Blocks& M, const PatternSearch& S, int mode, MipProblem& Q, Steps& steps) {
  const Index C = M.C, P = static_cast<Index>(S.pstart.size()) - 1;
  const long long D = M.D, half = (D - 1) / 2;  // amounts q < D - q: 1..half
  const bool paired = mode != 3;
  // Row numbers: paired, per commodity `half` pairing rows then its sum row; mode 3, one row per commodity. Last: count.
  const Index per = paired ? static_cast<Index>(half) + 1 : 1;
  const Index rows = C * per + 1;
  std::vector<Index> major, minor;
  std::vector<double> val;
  std::vector<char> supplied(static_cast<size_t>(C), 0);
  for (Index h = 0; h < P; ++h) {
    for (Index e = S.pstart[h]; e < S.pstart[h + 1]; ++e) {
      const Index c = S.pc[e];
      const long long q = S.pq[e];
      const Index base = c * per;
      if (!paired) {
        major.push_back(h), minor.push_back(base), val.push_back(static_cast<double>(q));
        supplied[c] = 1;
        continue;
      }
      if (2 * q < D) {
        major.push_back(h), minor.push_back(base + static_cast<Index>(q) - 1), val.push_back(1.0);
        major.push_back(h), minor.push_back(base + per - 1), val.push_back(D % 2 == 0 ? 2.0 : 1.0);
        supplied[c] = 1;
      } else if (2 * q > D) {
        major.push_back(h), minor.push_back(base + static_cast<Index>(D - q) - 1), val.push_back(-1.0);
      } else {
        major.push_back(h), minor.push_back(base + per - 1), val.push_back(1.0);
        supplied[c] = 1;
      }
    }
    major.push_back(h), minor.push_back(rows - 1), val.push_back(1.0);
    steps.step(2 + 2LL * (S.pstart[h + 1] - S.pstart[h]));
  }
  for (Index c = 0; c < C; ++c) {
    if (!supplied[c]) return "a commodity that no pattern can supply";
  }
  Q.A = SparseMatrix::from_triplets(P, rows, major, minor, val);
  Q.cost.assign(static_cast<size_t>(P), 0.0);
  Q.col_lb.assign(static_cast<size_t>(P), 0.0);
  Q.col_ub.assign(static_cast<size_t>(P), 1.0);
  Q.is_int.assign(static_cast<size_t>(P), 1);
  Q.row_lb.assign(static_cast<size_t>(rows), 0.0);
  for (Index c = 0; c < C; ++c) {
    Q.row_lb[c * per + per - 1] = paired ? (D % 2 == 0 ? 2.0 : 1.0) : static_cast<double>(D);
  }
  Q.row_lb[rows - 1] = static_cast<double>(M.B);
  Q.row_ub = Q.row_lb;
  // A pairing row no pattern enters is 0 = 0: kept (its index is its commodity's and amount's), and harmless.
  steps.step(static_cast<long long>(major.size()) * 3 + rows);
  return nullptr;
}

const char* construct(const MipProblem& p, int mode, const SolverParams& params, const PairedPatternsLimits& lim,
                      const Timer& timer, const Blocks& M, PairedPatternsReport& r, Steps& steps) {
  const Index C = M.C, B = M.B;
  const long long D = M.D;
  std::vector<long long> amounts;
  if (mode == 2) {
    amounts.push_back(1);
    if (D - 1 > 1) amounts.push_back(D - 1);
  } else {
    for (long long q = 1; q < D; ++q) amounts.push_back(q);
  }
  const int K = mode == 3 ? 8 : 3;
  r.by_size.assign(static_cast<size_t>(K) + 1, 0);
  PatternSearch S(M, lim, steps, r, K, amounts);
  S.run(0, 0);
  r.patterns = static_cast<Index>(S.pstart.size()) - 1;
  r.scratch_bytes = std::max(r.scratch_bytes, 16LL * static_cast<long long>(S.cval.size() + S.pc.size()) +
                                                  8LL * static_cast<long long>(S.act.size() + S.reach.size()));
  if (steps.stopped) return "a limit of the solve";
  if (S.capped) {
    r.capped = true;
    return r.trials > S.max_trials ? "the pattern search's limit" : "the number of patterns";
  }
  r.searched = true;
  if (r.patterns == 0) return "no pattern";
  // The master, if the solve leaves room for it.
  MipProblem Q;
  if (const char* why = build_master(M, S, mode, Q, steps)) return why;
  r.master_rows = Q.num_rows(), r.master_cols = Q.num_cols(), r.master_nnz = Q.A.nnz();
  if (r.master_nnz > lim.max_master_nnz) {
    r.capped = true;
    return "the master's size";
  }
  r.scratch_bytes += 24LL * r.master_nnz + 40LL * r.master_cols + 24LL * r.master_rows;
  if (r.scratch_bytes > lim.max_scratch_bytes) {
    r.capped = true;
    return "the size of the tables";
  }
  if (steps.stopped) return "a limit of the solve";
  const double time_left = params.time_limit - timer.elapsed();
  const long long work_left = lim.work_left < 0 ? -1 : lim.work_left - r.scan_work - steps.done;
  const long long mem_mb = std::min(lim.master_mem_mb, params.mem_limit_mb / 4);
  if (time_left < lim.min_master_seconds || (lim.work_left >= 0 && work_left < lim.min_master_work) || mem_mb < 16) {
    r.capped = true;
    return "too little of the solve's limits left for the master";
  }
  // One search of the master, on this thread, isolated from the solve: its own parameters (one thread, no sub-MIPs or
  // helper, no cutoff, no callbacks, no start), stopped at its first point. Its work goes on this thread's count.
  SolverParams sp;
  sp.threads = 1;
  sp.verbosity = 0;
  // A deterministic solve's master has no clock cap of its own: on a slower or busier machine it would end where a
  // faster one finds the point (T-0055's lesson for sub-MIPs); its work and node limits bound it.
  sp.time_limit = params.deterministic ? time_left : std::min(lim.master_seconds, time_left);
  sp.node_limit = lim.master_nodes;
  sp.mem_limit_mb = mem_mb;
  sp.seed = params.seed;
  SearchOptions so;
  so.sub_mip_heuristics = false;
  so.lot_sizing = LotSizing::No;  // a problem over binary patterns, not the solve's model
  so.no_clock_caps = params.deterministic;
  so.work_limit = work_left >= 0 ? std::min(lim.master_work, work_left) : lim.master_work;
  so.solution_limit = 1;
  so.check_resident = false;
  const Logger quiet(0);
  const Timer master_timer;
  const long long work0 = work::now();
  MipResult mr = branch_and_bound(Q, sp, quiet, master_timer, so);
  r.solved = true;
  r.master_work = work::now() - work0;
  r.master_seconds = master_timer.elapsed();
  r.master_nodes = mr.nodes;
  r.master_status = to_string(mr.status);
  if (!mr.has_solution) {
    if (mr.status != Status::Infeasible) r.capped = true;
    return mr.status == Status::Infeasible ? "the master has no point" : "the master's limits";
  }
  std::vector<double> h = std::move(mr.x);
  if (paired_patterns_hooks().master) paired_patterns_hooks().master(h);
  // The chosen patterns, one per block in block order.
  std::vector<Index> chosen;
  for (Index k = 0; k < static_cast<Index>(h.size()); ++k) {
    if (std::abs(h[k] - std::round(h[k])) > 1e-6) return "the master's point is not binary";
    if (h[k] > 0.5) chosen.push_back(k);
  }
  if (static_cast<Index>(chosen.size()) != B || static_cast<Index>(h.size()) != r.patterns) {
    return "the master's point does not choose a pattern per block";
  }
  std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
  for (Index b = 0; b < B; ++b) {
    const Index h_at = chosen[b];
    for (Index e = S.pstart[h_at]; e < S.pstart[h_at + 1]; ++e) {
      const Index j = M.qcol[static_cast<size_t>(b) * C + S.pc[e]];
      x[j] = static_cast<double>(S.pq[e]);
      x[M.partner[j]] = 1.0;
    }
  }
  if (paired_patterns_hooks().constructed) paired_patterns_hooks().constructed(x);
  steps.step(static_cast<long long>(p.num_cols()) + p.num_rows() + p.A.nnz());
  long long obj = 0;
  if (!integer_point_holds(p, x, &obj)) {
    r.invalid = true;
    return "the point does not hold the model";
  }
  r.x = std::move(x);
  r.objective = static_cast<double>(obj);
  return nullptr;
}

// Process-wide counts.
struct AtomicCounts {
  std::atomic<long long> scans{0}, early{0}, recognised{0}, deficits{0}, searched{0}, masters{0}, failures{0},
      capped{0}, invalid{0}, points{0}, lost{0}, refused{0}, accepted{0}, scan_work{0}, work{0}, scan_ns{0}, ns{0},
      scratch{0};
};
AtomicCounts g_counts;

}  // namespace

int paired_patterns_mode() {
  static const int mode = [] {
    const char* v = std::getenv("MILP_PAIRED_PATTERNS");
    return !v || !*v ? 1 : std::atoi(v);
  }();
  const int o = g_mode_override.load(std::memory_order_relaxed);
  return o >= 0 ? o : mode;
}

void set_paired_patterns_mode(int mode) { g_mode_override.store(mode, std::memory_order_relaxed); }

PairedPatternsHooks& paired_patterns_hooks() {
  static PairedPatternsHooks hooks;
  return hooks;
}

PairedPatternsReport paired_patterns(const MipProblem& p, int mode, const SolverParams& params,
                                     const PairedPatternsLimits& limits, const Timer& timer, const Logger& log) {
  (void)log;
  const Timer own;
  PairedPatternsReport r;
  Blocks M;
  r.reason = recognise(p, limits, M, r);
  r.scan_seconds = own.elapsed();
  if (r.reason && !r.deficit) return r;
  r.recognised = true;
  if (r.deficit) return r;
  Steps steps{limits, r.scan_work};
  r.reason = construct(p, mode, params, limits, timer, M, r, steps);
  r.work = steps.done;
  r.seconds = own.elapsed() - r.scan_seconds;
  return r;
}

PairedPatternsCounts paired_patterns_counts() {
  const AtomicCounts& g = g_counts;
  PairedPatternsCounts c;
  c.scans = g.scans, c.early = g.early, c.recognised = g.recognised, c.deficits = g.deficits;
  c.searched = g.searched, c.masters = g.masters, c.failures = g.failures, c.capped = g.capped;
  c.invalid = g.invalid, c.points = g.points, c.lost = g.lost, c.refused = g.refused, c.accepted = g.accepted;
  c.scan_work = g.scan_work, c.work = g.work, c.scan_ns = g.scan_ns, c.ns = g.ns, c.scratch_bytes = g.scratch;
  return c;
}

void count_paired_patterns(const PairedPatternsReport& r) {
  AtomicCounts& g = g_counts;
  ++g.scans;
  g.early += r.early;
  g.recognised += r.recognised;
  g.deficits += r.deficit;
  g.searched += r.searched;
  g.masters += r.solved;
  g.failures += r.solved && r.x.empty();
  g.capped += r.capped;
  g.invalid += r.invalid;
  g.points += !r.x.empty();
  g.scan_work += r.scan_work;
  g.work += r.work + r.master_work;
  g.scan_ns += static_cast<long long>(1e9 * r.scan_seconds);
  g.ns += static_cast<long long>(1e9 * r.seconds);
  g.scratch += r.scratch_bytes;
}

namespace {
void count_paired_candidate(CandidateOutcome o) {
  ++(o == CandidateOutcome::Lost ? g_counts.lost : o == CandidateOutcome::Refused ? g_counts.refused : g_counts.accepted);
}
}  // namespace

const CandidateOrigin kPairedPatternsOrigin{"Paired patterns", "paired patterns", count_paired_candidate};

}  // namespace milp
