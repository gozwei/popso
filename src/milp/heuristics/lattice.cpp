#include "milp/heuristics/lattice.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <utility>

#include "milp/core/exact_sum.hpp"
#include "milp/core/timer.hpp"

namespace milp {

namespace {

constexpr double kRel = 1e-9;      // |d| <= kRel |a_j|; the rest's multiples of G within kRel
constexpr int kMaxRowTests = 64;   // coefficient pairs tested per row (a row of many near-equal magnitudes)
constexpr int kSpan = 200;         // multiples of G on each side of rest(x)
constexpr double kMaxValue = 1e15;  // candidates beyond are not exact integers in a double's arithmetic

// p with x_j = xj and x_k = xk fixed, the two columns' entries removed and their terms moved to the row sides,
// error-free: a side becomes the double nearest side - a_ij xj - a_ik xk (ExactSum; a side that is infinite stays).
MipProblem fold_pair(const MipProblem& p, Index j, Index k, double xj, double xk) {
  MipProblem q = p;
  struct Term {
    Index row;
    int which;  // 0: column j, 1: column k (the order of the additions: j's term first)
    double a, v;
  };
  std::vector<Term> terms;
  for (Index col : {j, k}) {
    const double v = col == j ? xj : xk;
    for (Index e = p.A.begin(col); e < p.A.end(col); ++e) terms.push_back({p.A.index[e], col == j ? 0 : 1, p.A.value[e], v});
  }
  std::sort(terms.begin(), terms.end(),
            [](const Term& a, const Term& b) { return a.row < b.row || (a.row == b.row && a.which < b.which); });
  for (size_t t = 0; t < terms.size();) {
    const Index i = terms[t].row;
    ExactSum lo(p.row_lb[i]), up(p.row_ub[i]);
    for (; t < terms.size() && terms[t].row == i; ++t) {
      lo.add_product(-terms[t].a, terms[t].v);
      up.add_product(-terms[t].a, terms[t].v);
    }
    if (std::isfinite(p.row_lb[i])) q.row_lb[i] = lo.value();
    if (std::isfinite(p.row_ub[i])) q.row_ub[i] = up.value();
  }
  // The matrix without the two columns (compacted in place; the other columns' order and entries as in p).
  SparseMatrix& A = q.A;
  const Index n = p.num_cols();
  Index w = 0;
  std::vector<Index> start(static_cast<size_t>(n) + 1, 0);
  for (Index col = 0; col < n; ++col) {
    if (col != j && col != k) {
      for (Index e = p.A.begin(col); e < p.A.end(col); ++e) {
        A.index[w] = p.A.index[e];
        A.value[w] = p.A.value[e];
        ++w;
      }
    }
    start[col + 1] = w;
  }
  A.index.resize(w);
  A.value.resize(w);
  A.start = std::move(start);
  q.col_lb[j] = q.col_ub[j] = xj;
  q.col_lb[k] = q.col_ub[k] = xk;
  return q;
}

}  // namespace

namespace {
std::atomic<int> g_lattice_override{-1};
}  // namespace

int lattice_pair_mode() {
  // Default 1 since T-0590 (T-0579's evidence); MILP_LATTICE_PAIR=0 restores the search without the step.
  static const int mode = [] {
    const char* v = std::getenv("MILP_LATTICE_PAIR");
    return v ? std::atoi(v) : 1;
  }();
  const int o = g_lattice_override.load(std::memory_order_relaxed);
  return o >= 0 ? o : mode;
}

void set_lattice_pair_mode(int mode) { g_lattice_override.store(mode, std::memory_order_relaxed); }

LatticePairs find_lattice_pairs(const MipProblem& p) {
  Timer timer;
  LatticePairs out;
  if (!p.implications.empty() || p.nonlinear() || p.quadratic()) return out;
  const Index n = p.num_cols(), m = p.num_rows();
  // The rows scanned: equations (finite equal sides) whose columns are all integer, with two nonzero entries or more.
  std::vector<char> ok(static_cast<size_t>(m), 0);
  std::vector<Index> cnt(static_cast<size_t>(m), 0);
  for (Index i = 0; i < m; ++i) ok[i] = p.row_lb[i] == p.row_ub[i] && std::isfinite(p.row_lb[i]);
  for (Index j = 0; j < n; ++j) {
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      const Index i = p.A.index[e];
      if (!ok[i]) continue;
      const double a = p.A.value[e];
      if (!p.is_int[j] || !std::isfinite(a)) ok[i] = 0;
      else if (a != 0.0) ++cnt[i];
    }
  }
  // Their entries, row-wise in column order.
  std::vector<Index> start(static_cast<size_t>(m) + 1, 0);
  for (Index i = 0; i < m; ++i) start[i + 1] = start[i] + (ok[i] && cnt[i] >= 2 ? cnt[i] : 0);
  std::vector<Index> col(static_cast<size_t>(start[m]));
  std::vector<double> val(static_cast<size_t>(start[m]));
  {
    std::vector<Index> pos(start.begin(), start.end() - 1);
    for (Index j = 0; j < n; ++j) {
      for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
        const Index i = p.A.index[e];
        if (!ok[i] || cnt[i] < 2 || p.A.value[e] == 0.0) continue;
        col[pos[i]] = j;
        val[pos[i]++] = p.A.value[e];
      }
    }
  }
  std::vector<Index> ord;
  for (Index i = 0; i < m; ++i) {
    const Index b = start[i], len = start[i + 1] - start[i];
    if (len < 2) continue;
    ++out.eq_rows;
    out.entries += len;
    const double* a = val.data() + b;
    ord.resize(static_cast<size_t>(len));
    std::iota(ord.begin(), ord.end(), Index{0});
    // By |a|, then column (the entries are in column order).
    std::sort(ord.begin(), ord.end(), [&](Index u, Index v) {
      const double x = std::abs(a[u]), y = std::abs(a[v]);
      return x < y || (x == y && u < v);
    });
    int tests = 0;
    bool row_has = false;
    Index nd = 0;  // the first place after u with a larger magnitude (equal magnitudes cancel exactly: d = 0)
    for (Index u = 0; u < len && tests < kMaxRowTests; ++u) {
      const double au = std::abs(a[ord[u]]);
      nd = std::max(nd, u + 1);
      while (nd < len && std::abs(a[ord[nd]]) == au) ++nd;
      for (Index v = nd; v < len && tests < kMaxRowTests; ++v) {
        const double av = std::abs(a[ord[v]]);
        if (av - au > kRel * av) break;  // a superset of |d| <= kRel |a_j| for either column as j
        ++tests;
        Index uj = ord[u], uk = ord[v];
        if (uj > uk) std::swap(uj, uk);  // j: the smaller column
        const double aj = a[uj], ak = a[uk];
        const double sg = (aj < 0) != (ak < 0) ? 1.0 : -1.0;
        const double d = sg * aj + ak;
        if (d == 0.0 || std::abs(d) > kRel * std::abs(aj) || std::abs(aj) < 1.0) continue;
        // The rest: coefficients integer multiples of the smallest, G (all its columns are integer).
        double G = kInf;
        for (Index l = 0; l < len; ++l) {
          if (l != uj && l != uk) G = std::min(G, std::abs(a[l]));
        }
        bool mult = true;
        for (Index l = 0; l < len && mult && G < kInf; ++l) {
          if (l == uj || l == uk) continue;
          const double r = std::abs(a[l]) / G;
          mult = std::abs(r - std::round(r)) <= kRel * r;
        }
        if (!mult) continue;
        if (!row_has) {
          row_has = true;
          for (Index l = 0; l < len; ++l) out.row_col.push_back(col[b + l]), out.row_val.push_back(a[l]);
          out.row_start.push_back(static_cast<Index>(out.row_col.size()));
          ++out.rows;
        }
        LatticePair pr;
        pr.row = i;
        pr.j = col[b + uj];
        pr.k = col[b + uk];
        pr.aj = aj;
        pr.sg = sg;
        pr.d = d;
        pr.G = G;
        out.pairs.push_back(pr);
        out.pair_row.push_back(out.rows - 1);
      }
    }
    out.examined += tests;
  }
  out.seconds = timer.elapsed();
  return out;
}

void log_lattice_pairs(const Logger& log, const LatticePairs& lp) {
  log.log(1, "Lattice pairs: %d rows, %d pairs (MILP_LATTICE_PAIR; %d equation rows of integers scanned, %lld entries, "
          "%lld coefficient pairs tested, %.3fs)\n", static_cast<int>(lp.rows), static_cast<int>(lp.pairs.size()),
          static_cast<int>(lp.eq_rows), lp.entries, lp.examined, lp.seconds);
}

bool lattice_pair_step(const MipProblem& p, const LatticePairs& lp, const double* x, double cutoff,
                       const SubMipLimits& limits, int max_tries, std::vector<double>& sol, LatticeStats* st) {
  Timer timer;
  struct Cand {
    double dist;
    Index j, k;
    double xj, xk;
  };
  auto nearer = [](const Cand& a, const Cand& b) { return a.dist < b.dist; };
  std::vector<Cand> cands, mine;
  int ncand = 0;
  const size_t keep = static_cast<size_t>(std::max(max_tries, 0));
  for (size_t q = 0; q < lp.pairs.size(); ++q) {
    const LatticePair& pr = lp.pairs[q];
    const Index r = lp.pair_row[q];
    double rest = 0.0;
    for (Index e = lp.row_start[r]; e < lp.row_start[r + 1]; ++e) {
      const Index l = lp.row_col[e];
      if (l != pr.j && l != pr.k) rest += lp.row_val[e] * x[l];
    }
    const bool alone = !(pr.G < kInf);  // the row is the pair alone: the rest is 0
    const double delta = std::round(x[pr.j] - pr.sg * x[pr.k]);
    const double base = p.row_lb[pr.row] - pr.aj * delta;
    const int span = alone ? 0 : kSpan;
    const double c0 = alone ? 0.0 : pr.G * std::round(rest / pr.G);
    mine.clear();
    for (int s = -span; s <= span; ++s) {
      const double c = alone ? 0.0 : c0 + pr.G * s;
      const double xk = std::round((base - c) / pr.d), xj = delta + pr.sg * xk;
      if (!(std::abs(xk) <= kMaxValue) || !(std::abs(xj) <= kMaxValue)) continue;  // also NaN
      if (xk < p.col_lb[pr.k] || xk > p.col_ub[pr.k] || xj < p.col_lb[pr.j] || xj > p.col_ub[pr.j]) continue;
      mine.push_back({std::abs(xk - x[pr.k]), pr.j, pr.k, xj, xk});
    }
    ncand += static_cast<int>(mine.size());
    // The pair's own nearest max_tries (ties in s order) hold every candidate of it that the nearest max_tries of
    // all pairs can take.
    std::stable_sort(mine.begin(), mine.end(), nearer);
    if (mine.size() > keep) mine.resize(keep);
    cands.insert(cands.end(), mine.begin(), mine.end());
  }
  std::stable_sort(cands.begin(), cands.end(), nearer);
  int tried = 0;
  long long work = 0, nodes = 0;
  bool found = false;
  std::vector<const Cand*> done;
  for (const Cand& c : cands) {
    if (tried >= max_tries) break;
    bool dup = false;
    for (const Cand* o : done) dup = dup || (o->j == c.j && o->k == c.k && o->xj == c.xj && o->xk == c.xk);
    if (dup) continue;
    SubMipLimits lim = limits;
    if (limits.work_limit >= 0) {
      if (work >= limits.work_limit) break;
      lim.work_limit = limits.work_limit - work;
    }
    lim.time_limit = limits.time_limit - timer.elapsed();
    if (!(lim.time_limit > 0.0)) break;
    SubMipStats ss;
    lim.stats = &ss;
    done.push_back(&c);
    ++tried;
    const MipProblem q = fold_pair(p, c.j, c.k, c.xj, c.xk);
    const bool ok = solve_sub_mip(q, q.col_lb, q.col_ub, cutoff, lim, sol);
    work += ss.lp_work;
    nodes += ss.nodes;
    if (limits.stats) {
      SubMipStats& t = *limits.stats;
      t.solves += ss.solves, t.exhausted = ss.exhausted, t.lp_iterations += ss.lp_iterations, t.nodes += ss.nodes;
      t.lp_work += ss.lp_work, t.dive_iterations += ss.dive_iterations, t.fp_iterations += ss.fp_iterations;
    }
    if (ok) {
      // The point in p's columns: the pair at the candidate's values (fixed in q, where their columns are empty).
      sol[static_cast<size_t>(c.j)] = c.xj;
      sol[static_cast<size_t>(c.k)] = c.xk;
      found = true;
      break;
    }
  }
  if (st) {
    st->candidates = ncand;
    st->tried = tried;
    st->nodes = nodes;
    st->lp_work = work;
  }
  return found;
}

}  // namespace milp
