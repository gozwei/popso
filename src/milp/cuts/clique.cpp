// Clique cuts from a conflict graph on binary literals (x_j = 1 or x_j = 0).
//
// Each problem row side is relaxed to a knapsack over literals with positive
// weights (as for cover cuts). With weights sorted a_1 >= a_2 >= ..., the
// longest prefix whose two smallest weights already exceed the capacity is a
// clique: any two of its literals cannot both be 1. Two literals conflict if
// they share such a clique; greedy maximal cliques over the fractional
// literals give cuts sum_{literals in K} l <= 1. Literal pairs that conflict by
// probing (CutData::probe) are further edges of the graph. So are, in the cut loop
// of MILP_ORBIT_PROOF, pairs that fail when both are fixed (pair_probe.hpp).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <utility>

#include "milp/cuts/cut.hpp"
#include "milp/cuts/orbit_proof.hpp"
#include "milp/cuts/pair_probe.hpp"

namespace milp {

namespace {

class CliqueSeparator : public Separator {
 public:
  const char* name() const override { return "clique"; }
  void separate(const SepaContext& ctx, std::vector<Cut>& out) override;
  long long work() const override { return work_; }

 private:
  long long work_ = 0;  // literals and graph entries scanned by the last call
  void build(const MipProblem& p, const DualSimplex& lp, Index m0);
  bool built_ = false;
  std::vector<std::vector<Index>> cliques_;    // literal lists (2j: x_j, 2j+1: 1 - x_j)
  std::vector<std::vector<Index>> lit_cliques_;  // literal -> clique ids
  // MILP_CUT_ROWTOL=64 (counting only): per clique, whether its weakest pair no longer conflicts with the row's
  // capacity widened by kCutRowTol (an inexact row; as MILP_CUT_ROWTOL=1 would test it). A cut whose clique has a
  // pair that conflicts only through such cliques carries d_c = |K| - 1 (the trivial bound), else 0.
  std::vector<char> clique_weak_;
  bool any_weak_ = false;
  std::unique_ptr<PairProber> pair_;  // SepaContext::orbits
  long long add_pairs(const SepaContext& ctx, std::vector<Cut>& out);
  std::vector<int> carry_stamp_;
  int carry_gen_ = 0;
  double clique_carry(const std::vector<Index>& K, bool probed, const std::vector<Index>& cs,
                      const std::vector<Index>& cl);
};

bool binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }

void CliqueSeparator::build(const MipProblem& p, const DualSimplex& lp, Index m0) {
  const SparseMatrix& R = lp.scaled_row_matrix();  // entry * row_unscale(row): the model's coefficient, exactly
  built_ = true;
  lit_cliques_.assign(2 * static_cast<size_t>(p.num_cols()), {});
  std::vector<std::pair<double, Index>> items;
  // MILP_CUT_ROWTOL (cut.hpp): integer points meet an inexact row only within kCutRowTol, so two literals of it
  // conflict only when their weights exceed the capacity by more than that.
  const bool rowtol = (cut_row_tol() & kRowTolClique) != 0;
  const bool carry = cut_row_carry();
  clique_weak_.clear();
  any_weak_ = false;
  for (Index i = 0; i < m0; ++i) {
    const double tol = rowtol && !cut_row_exact(p, lp, i) ? kCutRowTol : 0.0;
    const double carry_t = carry && !cut_row_exact(p, lp, i) ? kCutRowTol : 0.0;
    for (double sign : {1.0, -1.0}) {
      const double side = sign > 0 ? p.row_ub[i] : -p.row_lb[i];
      if (!is_finite(side)) continue;
      double b = side;
      items.clear();
      bool ok = true;
      const double us = lp.row_unscale(i);
      for (Index k = R.begin(i); k < R.end(i) && ok; ++k) {
        const Index j = R.index[k];
        const double a = sign * (R.value[k] * us);
        if (binary(p, j)) {
          if (a > 0) {
            items.emplace_back(a, 2 * j);
          } else {
            items.emplace_back(-a, 2 * j + 1);
            b -= a;
          }
        } else {
          const double bound = a > 0 ? p.col_lb[j] : p.col_ub[j];
          ok = is_finite(bound);
          b -= a * bound;
        }
      }
      if (!ok || items.size() < 2) continue;
      std::sort(items.begin(), items.end(), [](const auto& u, const auto& v) { return u.first > v.first; });
      const double eps = std::max(1e-9 * std::max(1.0, std::abs(b)), tol);
      size_t len = 1;
      while (len < items.size() && items[len - 1].first + items[len].first > b + eps) ++len;
      if (len < 2) continue;
      std::vector<Index> cl;
      for (size_t k = 0; k < len; ++k) cl.push_back(items[k].second);
      const Index id = static_cast<Index>(cliques_.size());
      for (Index l : cl) lit_cliques_[l].push_back(id);
      cliques_.push_back(std::move(cl));
      if (carry) {
        // The weakest pair (the two lightest items) at the capacity b + T.
        const double eps_t = std::max(1e-9 * std::max(1.0, std::abs(b)), carry_t);
        const bool weak = carry_t > 0.0 && !(items[len - 2].first + items[len - 1].first > b + eps_t);
        clique_weak_.push_back(weak ? 1 : 0);
        any_weak_ = any_weak_ || weak;
      }
    }
  }
}

// The pairs of literals that fail together at this point (MILP_ORBIT_PROOF): cliques of two for this call and the later ones,
// and a cut each, because the greedy cliques, which start from one column of each orbit, need not hold them. Returns the work.
long long CliqueSeparator::add_pairs(const SepaContext& ctx, std::vector<Cut>& out) {
  if (!pair_) pair_ = std::make_unique<PairProber>(ctx.p);
  std::vector<std::pair<Index, Index>> edges;
  PairProbeStats st;
  const long long limit = std::clamp<long long>(20 * static_cast<long long>(ctx.p.A.index.size()), 100000LL, 100000000LL);
  pair_->find(ctx.x, ctx.orbits->first, limit, edges, st);
  for (const auto& [a, b] : edges) {
    const Index id = static_cast<Index>(cliques_.size());
    lit_cliques_[a].push_back(id), lit_cliques_[b].push_back(id);
    cliques_.push_back({a, b});
    if (!clique_weak_.empty()) clique_weak_.push_back(0);
    if (a / 2 == b / 2) continue;
    Cut c;
    c.origin = "clique", c.rhs = 1.0;
    for (const Index l : {a, b}) {
      c.idx.push_back(l / 2), c.val.push_back((l & 1) ? -1.0 : 1.0);
      if (l & 1) c.rhs -= 1.0;
    }
    out.push_back(std::move(c));
  }
  return st.work;
}

void CliqueSeparator::separate(const SepaContext& ctx, std::vector<Cut>& out) {
  const MipProblem& p = ctx.p;
  work_ = 0;
  if (!built_) build(p, ctx.lp, ctx.num_problem_rows);
  const long long pair_work = ctx.orbits ? add_pairs(ctx, out) : 0;
  work_ = pair_work;
  const std::vector<Index>& cs = ctx.data.conflict_start;
  const std::vector<Index>& cl = ctx.data.conflict_lit;
  const bool probed = !cs.empty() && !cl.empty();
  if (cliques_.empty() && !probed) return;
  const Index n = p.num_cols();
  auto has_edges = [&](Index l) { return !lit_cliques_[l].empty() || (probed && cs[l + 1] > cs[l]); };
  auto value = [&](Index l) { return (l & 1) ? 1.0 - ctx.x[l / 2] : ctx.x[l / 2]; };
  // Literals with positive LP value (a violated clique may contain literals
  // at 1, e.g. one pigeon fully in a hole plus fractional others).
  std::vector<Index> frac;
  std::vector<char> is_frac(2 * static_cast<size_t>(n), 0);
  bool any_fractional = false;
  for (Index j = 0; j < n; ++j) {
    if (!binary(p, j)) continue;
    any_fractional = any_fractional || (ctx.x[j] > 1e-6 && ctx.x[j] < 1 - 1e-6);
    for (Index l : {2 * j, 2 * j + 1}) {
      if (has_edges(l) && value(l) > 1e-6) frac.push_back(l), is_frac[l] = 1;
    }
  }
  work_ = pair_work + 2 * static_cast<long long>(n);
  if (std::getenv("MILP_CLIQUE_DEBUG")) std::fprintf(stderr, "clique: %zu cliques, %zu candidate literals, frac %d\n", cliques_.size(), frac.size(), (int)any_fractional);
  if (!any_fractional) return;
  if (frac.size() < 2) return;
  std::sort(frac.begin(), frac.end(), [&](Index u, Index v) { return value(u) > value(v); });
  std::vector<Index> mark(2 * static_cast<size_t>(n), -1);  // neighbour stamp
  std::vector<std::vector<Index>> nbrs(2 * static_cast<size_t>(n));
  auto neighbours = [&](Index u) -> const std::vector<Index>& {
    std::vector<Index>& nb = nbrs[u];
    if (!nb.empty()) return nb;
    for (Index c : lit_cliques_[u]) {
      work_ += static_cast<long long>(cliques_[c].size());
      for (Index v : cliques_[c]) {
        if (v != u && is_frac[v] && mark[v] != u) mark[v] = u, nb.push_back(v);
      }
    }
    if (probed) {
      work_ += cs[u + 1] - cs[u];
      for (Index k = cs[u]; k < cs[u + 1]; ++k) {
        const Index v = cl[k];
        if (is_frac[v] && mark[v] != u) mark[v] = u, nb.push_back(v);
      }
    }
    std::sort(nb.begin(), nb.end(), [&](Index a, Index b) { return value(a) > value(b); });
    return nb;
  };
  std::vector<Index> adj_stamp(2 * static_cast<size_t>(n), -1);
  std::vector<std::vector<Index>> seen;  // sorted cliques already emitted
  // Maximal cliques: a violated clique over the positive literals is extended by literals at
  // value 0 adjacent to all its members (same violation, a stronger cut: SCIP's clique separator
  // also returns maximal cliques). Full adjacency over the row cliques and probing conflicts,
  // under a work budget per call.
  static const bool extend = [] { const char* v = std::getenv("MILP_CLIQUE_EXTEND"); return !(v && *v == '0'); }();
  const long long nnz = static_cast<long long>(p.A.index.size());
  long long ext_work = 0;
  const long long ext_budget = std::clamp<long long>(10 * nnz, 200000LL, 20000000LL);
  std::vector<int> ext_stamp(2 * static_cast<size_t>(n), 0);
  int ext_gen = 0;
  auto degree = [&](Index u) {
    long long d = probed ? cs[u + 1] - cs[u] : 0;
    for (Index c : lit_cliques_[u]) d += static_cast<long long>(cliques_[c].size());
    return d;
  };
  auto for_each_nbr = [&](Index u, auto&& fn) {
    for (Index c : lit_cliques_[u]) {
      for (Index v : cliques_[c]) {
        if (v != u) fn(v);
      }
    }
    if (probed) {
      for (Index k = cs[u]; k < cs[u + 1]; ++k) fn(cl[k]);
    }
  };
  constexpr long long kMaxExtDegree = 20000;
  std::vector<Index> ext_cand, in_k;
  auto extend_clique = [&](std::vector<Index>& K) {
    if (ext_work >= ext_budget) return;
    Index k0 = K[0];
    long long d0 = degree(k0);
    for (Index k : K) {
      const long long d = degree(k);
      if (d < d0) k0 = k, d0 = d;
    }
    if (d0 > kMaxExtDegree) return;
    ext_work += d0;
    // Candidates: neighbours of k0 not in K and not positive in x (those were tried by the greedy).
    ++ext_gen;
    for (Index k : K) ext_stamp[k] = ext_gen;
    ext_cand.clear();
    for_each_nbr(k0, [&](Index v) {
      if (ext_stamp[v] == ext_gen || is_frac[v]) return;
      ext_stamp[v] = ext_gen;
      ext_cand.push_back(v);
    });
    std::sort(ext_cand.begin(), ext_cand.end());
    for (Index w : ext_cand) {
      if (ext_work >= ext_budget) break;
      const long long dw = degree(w);
      if (dw > kMaxExtDegree) continue;
      ext_work += dw + static_cast<long long>(K.size());
      ++ext_gen;
      for_each_nbr(w, [&](Index v) { ext_stamp[v] = ext_gen; });
      bool all = true;
      for (Index k : K) all = all && (k == k0 || ext_stamp[k] == ext_gen);
      if (all) K.push_back(w);
    }
  };
  int made = 0;
  // kc[w]: members of the clique K being grown that w is adjacent to (valid where kc_gen[w] == gen). A
  // candidate joins when it is adjacent to all of K; only the members' neighbour lists are scanned (testing
  // each candidate against its own list cost qap10 ~1-2.5 s per round). MILP_CLIQUE_COUNT=0: that test.
  static const bool count_adj = [] { const char* v = std::getenv("MILP_CLIQUE_COUNT"); return !(v && *v == '0'); }();
  std::vector<int> kc(count_adj ? 2 * static_cast<size_t>(n) : 0, 0), kc_gen(kc.size(), 0);
  int gen = 0;
  auto bump = [&](Index x) {
    work_ += static_cast<long long>(neighbours(x).size());
    for (Index w : neighbours(x)) {
      if (kc_gen[w] != gen) kc_gen[w] = gen, kc[w] = 0;
      ++kc[w];
    }
  };
  // Greedy growth depends on the start, so seed it with every pair {u, v}
  // (u's strongest neighbours first) and keep the distinct violated cliques.
  for (Index u : frac) {
    if (made >= 200) break;
    if (ctx.orbits && ctx.orbits->first[ctx.orbits->of[u / 2]] != u / 2) continue;
    const std::vector<Index>& nu = neighbours(u);
    const size_t seeds = std::min<size_t>(nu.size(), 16);
    for (size_t s0 = 0; s0 < seeds && made < 200; ++s0) {
      std::vector<Index> K{u, nu[s0]};
      double sum = value(u) + value(nu[s0]);
      if (count_adj) {
        ++gen;
        bump(u);
        bump(nu[s0]);
      }
      for (Index v : nu) {
        if (v == nu[s0]) continue;
        // v must be adjacent to every member of K.
        if (count_adj) {
          if (kc_gen[v] != gen || kc[v] != static_cast<int>(K.size())) continue;
          K.push_back(v);
          sum += value(v);
          bump(v);
          continue;
        }
        const std::vector<Index>& nv = neighbours(v);
        work_ += static_cast<long long>(nv.size() + K.size());
        for (Index w : nv) adj_stamp[w] = v;
        bool all = true;
        for (Index k : K) all = all && adj_stamp[k] == v;
        if (!all) continue;
        K.push_back(v);
        sum += value(v);
      }
      if (sum <= 1.0 + 1e-6) continue;
      std::sort(K.begin(), K.end());
      if (std::find(seen.begin(), seen.end(), K) != seen.end()) continue;
      seen.push_back(K);
      if (extend) extend_clique(K);
      Cut c;
      c.origin = "clique";
      c.rhs = 1.0;
      if (any_weak_) c.tol = clique_carry(K, probed, cs, cl);  // MILP_CUT_ROWTOL=64 (counting only)
      for (Index l : K) {
        c.idx.push_back(l / 2);
        if (l & 1) {
          c.val.push_back(-1.0);
          c.rhs -= 1.0;
        } else {
          c.val.push_back(1.0);
        }
      }
      out.push_back(std::move(c));
      ++made;
    }
  }
  work_ += ext_work;
}

double CliqueSeparator::clique_carry(const std::vector<Index>& K, bool probed, const std::vector<Index>& cs,
                                     const std::vector<Index>& cl) {
  // Not counted in work_: the switch only counts.
  bool touched = false;
  for (Index l : K) {
    for (Index c : lit_cliques_[l]) touched = touched || clique_weak_[c];
  }
  if (!touched) return 0.0;
  carry_stamp_.resize(lit_cliques_.size(), 0);
  for (size_t a = 0; a + 1 < K.size(); ++a) {
    const Index u = K[a];
    ++carry_gen_;
    for (Index c : lit_cliques_[u]) {
      if (clique_weak_[c]) continue;
      for (Index v : cliques_[c]) carry_stamp_[v] = carry_gen_;
    }
    if (probed) {
      for (Index k = cs[u]; k < cs[u + 1]; ++k) carry_stamp_[cl[k]] = carry_gen_;
    }
    for (size_t b = a + 1; b < K.size(); ++b) {
      if (K[b] != u && carry_stamp_[K[b]] != carry_gen_) return static_cast<double>(K.size()) - 1.0;
    }
  }
  return 0.0;
}

}  // namespace

std::unique_ptr<Separator> make_clique_separator() { return std::make_unique<CliqueSeparator>(); }

}  // namespace milp
