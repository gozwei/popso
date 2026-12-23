#include "milp/conic/relaxation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <utility>

#include "milp/core/exact_sum.hpp"

namespace milp {

namespace {

// Rows of F with S = F'F for the symmetric PSD matrix S (k x k, dense row-major) by Cholesky with diagonal pivoting,
// stopping when the largest remaining diagonal is below tol * the largest initial one. Each row of F is a dense
// vector over the k columns. False if a remaining diagonal is clearly negative (S not PSD).
bool pivoted_factor(std::vector<double> S, Index k, std::vector<std::vector<double>>& F) {
  F.clear();
  double dmax0 = 0.0;
  for (Index i = 0; i < k; ++i) dmax0 = std::max(dmax0, S[static_cast<size_t>(i) * k + i]);
  if (dmax0 <= 0.0) {
    for (Index i = 0; i < k; ++i) {
      if (S[static_cast<size_t>(i) * k + i] < -1e-9) return false;
    }
    return true;
  }
  const double tol = 1e-12 * dmax0;
  std::vector<char> done(static_cast<size_t>(k), 0);
  for (Index step = 0; step < k; ++step) {
    Index piv = -1;
    double d = tol;
    for (Index i = 0; i < k; ++i) {
      if (!done[i] && S[static_cast<size_t>(i) * k + i] > d) d = S[static_cast<size_t>(i) * k + i], piv = i;
    }
    if (piv < 0) break;
    // The column of L at the pivot: L(:, step) = S(:, piv) / sqrt(d); F's row is that column.
    std::vector<double> col(static_cast<size_t>(k), 0.0);
    const double sd = std::sqrt(d);
    for (Index i = 0; i < k; ++i) {
      if (!done[i]) col[i] = S[static_cast<size_t>(i) * k + piv] / sd;
    }
    done[piv] = 1;
    for (Index i = 0; i < k; ++i) {
      if (done[i] || col[i] == 0.0) continue;
      for (Index j = 0; j < k; ++j) {
        if (!done[j]) S[static_cast<size_t>(i) * k + j] -= col[i] * col[j];
      }
    }
    F.push_back(std::move(col));
  }
  for (Index i = 0; i < k; ++i) {
    if (!done[i] && S[static_cast<size_t>(i) * k + i] < -1e-7 * dmax0) return false;
  }
  return true;
}

using SparseRow = std::vector<std::pair<Index, double>>;

// MILP_CONIC_SPARSE=1 (T-0954; 0 by default; read per call): a quadratic row that the dense factorization's work limit
// refuses (one of more than 2080 columns, or the row that passes it) is factored on its nonzeros instead. 2: every row
// with products is (for tests: the two factorizations on the same models).
int conic_sparse_rows() {
  const char* e = std::getenv("MILP_CONIC_SPARSE");
  return e ? std::atoi(e) : 0;
}

enum class Factored { Done, NotPsd, TooLarge };

// pivoted_factor on the nonzeros: diag and off (each row's off-diagonal entries by column, both triangles) hold S, F gets
// sparse rows by column. The pivot is the row with the fewest entries among those whose diagonal kept 1e-4 of its first
// value (little cancelled: its digits are good), then the largest diagonal; it ends as the dense one does, with every
// diagonal left below 1e-12 of the largest first one. What is left must be nothing off the diagonal either: a row of S that
// is not PSD can hide there. `work` counts the entries touched, over all rows of the model; TooLarge past its limit, or with
// more than max_nnz entries in F.
Factored sparse_factor(std::vector<double> diag, std::vector<SparseRow> off, double& work, double max_work,
                       long long max_nnz, std::vector<SparseRow>& F) {
  F.clear();
  const Index k = static_cast<Index>(diag.size());
  const double dmax0 = k > 0 ? *std::max_element(diag.begin(), diag.end()) : 0.0;
  const double tol = 1e-12 * std::max(dmax0, 0.0);
  std::vector<double> first = diag;
  std::vector<char> done(static_cast<size_t>(k), 0);
  std::set<std::pair<size_t, Index>> good;     // (entries, row): the pivots to take first
  std::set<std::pair<double, Index>> reduced;  // (-diagonal, row): those of which little is left
  auto enter = [&](Index i) {
    if (!(diag[i] > tol)) return;
    if (diag[i] >= 1e-4 * first[i]) good.emplace(off[i].size(), i);
    else reduced.emplace(-diag[i], i);
  };
  auto leave = [&](Index i) { good.erase({off[i].size(), i}), reduced.erase({-diag[i], i}); };
  for (Index i = 0; i < k; ++i) enter(i);
  long long nnz = 0;
  SparseRow merged;
  while (!good.empty() || !reduced.empty()) {
    const Index piv = !good.empty() ? good.begin()->second : reduced.begin()->second;
    leave(piv);
    done[piv] = 1;
    const double sd = std::sqrt(diag[piv]);
    SparseRow col = std::move(off[piv]);
    off[piv].clear();
    for (auto& e : col) e.second /= sd;
    nnz += static_cast<long long>(col.size()) + 1;
    for (const auto& [i, ci] : col) work += static_cast<double>(off[i].size() + col.size());
    if (work > max_work || nnz > max_nnz) return Factored::TooLarge;
    for (const auto& [i, ci] : col) {
      leave(i);
      merged.clear();
      const SparseRow& a = off[i];
      size_t s = 0, t = 0;
      while (s < a.size() || t < col.size()) {
        if (t == col.size() || (s < a.size() && a[s].first < col[t].first)) {
          if (a[s].first != piv) merged.push_back(a[s]);
          ++s;
        } else if (s == a.size() || col[t].first < a[s].first) {
          if (col[t].first != i) merged.emplace_back(col[t].first, -ci * col[t].second);
          ++t;
        } else {
          const double v = a[s].second - ci * col[t].second;
          if (v != 0.0) merged.emplace_back(a[s].first, v);
          ++s, ++t;
        }
      }
      off[i] = merged;
      diag[i] -= ci * ci;
      enter(i);
    }
    col.insert(std::lower_bound(col.begin(), col.end(), piv, [](const auto& e, Index j) { return e.first < j; }), {piv, sd});
    F.push_back(std::move(col));
  }
  for (Index i = 0; i < k; ++i) {
    if (done[i]) continue;
    if (diag[i] < -1e-7 * dmax0) return Factored::NotPsd;
    for (const auto& e : off[i]) {
      if (std::abs(e.second) > 1e-7 * dmax0) return Factored::NotPsd;
    }
  }
  return Factored::Done;
}

// At most |x'(F'F - S)x| over |x_i| <= reach_i (S as sparse_factor takes it): each entry's difference with its rounding.
// Infinite where a column that can go anywhere meets one that is not fixed at 0.
double factor_gap(const std::vector<double>& diag, const std::vector<SparseRow>& off, const std::vector<SparseRow>& F,
                  const std::vector<double>& reach) {
  const size_t k = diag.size();
  std::vector<SparseRow> by_col(k);
  for (size_t r = 0; r < F.size(); ++r) {
    for (const auto& [j, v] : F[r]) by_col[j].emplace_back(static_cast<Index>(r), v);
  }
  std::vector<double> d(k, 0.0), size(k, 0.0), terms(k, 0.0);
  std::vector<Index> seen;
  double gap = 0.0;
  auto add = [&](Index j, double v) {
    if (terms[j] == 0.0) seen.push_back(j);
    d[j] += v, size[j] += std::abs(v), terms[j] += 1.0;
  };
  for (size_t i = 0; i < k; ++i) {
    const Index at = static_cast<Index>(i);
    if (reach[i] == 0.0) continue;
    seen.clear();
    add(at, -diag[i]);
    for (const auto& [j, v] : off[i]) {
      if (j > at) add(j, -v);
    }
    for (const auto& [r, a] : by_col[i]) {
      for (const auto& [j, b] : F[r]) {
        if (j >= at) add(j, a * b);
      }
    }
    for (const Index j : seen) {
      const double e = std::abs(d[j]) + (terms[j] + 1.0) * std::numeric_limits<double>::epsilon() * size[j];
      if (e > 0.0 && reach[j] > 0.0) gap += (j == at ? 1.0 : 2.0) * e * reach[i] * reach[j];
      d[j] = size[j] = terms[j] = 0.0;
    }
  }
  return gap * (1.0 + 1e-8);
}

// sparse_factor on the quadratic part of q, sgn times it, over the row's columns (local: their places). gap: factor_gap
// over the columns' reach.
Factored sparse_row_factor(const QuadRow& q, double sgn, const std::map<Index, Index>& local,
                           const std::vector<double>& reach, double& work, long long max_nnz, std::vector<SparseRow>& F,
                           double& gap) {
  constexpr double kMaxWork = 5e8;  // about a second
  if (static_cast<double>(q.qc.size()) > 0.02 * kMaxWork) return Factored::TooLarge;
  std::vector<double> diag(local.size(), 0.0);
  std::vector<SparseRow> off(local.size());
  for (size_t t = 0; t < q.qc.size(); ++t) {
    const Index a = local.at(q.qi[t]), b = local.at(q.qj[t]);
    if (a == b) diag[a] += sgn * q.qc[t];
    else off[a].emplace_back(b, 0.5 * sgn * q.qc[t]), off[b].emplace_back(a, 0.5 * sgn * q.qc[t]);
  }
  for (SparseRow& r : off) {  // by column, a pair written more than once summed
    std::stable_sort(r.begin(), r.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    size_t w = 0;
    for (size_t t = 0; t < r.size(); ++t) {
      if (w > 0 && r[w - 1].first == r[t].first) r[w - 1].second += r[t].second;
      else r[w++] = r[t];
    }
    r.resize(w);
  }
  const Factored done = sparse_factor(diag, off, work, kMaxWork, max_nnz, F);
  if (done == Factored::Done) gap = factor_gap(diag, off, F, reach);
  return done;
}

}  // namespace

bool conic_relaxation(const MipProblem& p, ConicProblem& out, std::string* why, ConicMap* map) {
  const Index n = p.num_cols();
  out = ConicProblem{};
  out.n = n;
  out.c = p.cost;
  out.offset = p.offset;
  // Rows as (column, value) lists: equalities, orthant rows (G v <= h), then cones.
  std::vector<std::vector<std::pair<Index, double>>> eq, orth;
  std::vector<double> eq_rhs, orth_rhs;
  ConicMap mp;
  auto org = [&](bool is_eq, int8_t kind, Index idx, double sign) {
    (is_eq ? mp.a_kind : mp.g_kind).push_back(kind);
    (is_eq ? mp.a_index : mp.g_index).push_back(idx);
    (is_eq ? mp.a_sign : mp.g_sign).push_back(sign);
  };
  struct ConeRows {
    std::vector<std::vector<std::pair<Index, double>>> rows;
    std::vector<double> rhs;
  };
  std::vector<ConeRows> cones;
  // Work limits: the dense factorizations (k^3 / 3 flops per non-diagonal row of k columns) and the factors' size
  // (a dense k x k matrix of full rank gives a dense cone block in every KKT factorization).
  double flops = 0.0, sparse_work = 0.0;
  long long factor_nnz = 0;
  const int sparse_rows = conic_sparse_rows();
  constexpr long long kMaxFactorNnz = 5000000;
  for (Index j = 0; j < n; ++j) {
    const double lb = p.col_lb[j], ub = p.col_ub[j];
    if (lb == ub) {
      eq.push_back({{j, 1.0}}), eq_rhs.push_back(lb), org(true, 1, j, 1.0);
      continue;
    }
    if (is_finite(lb)) orth.push_back({{j, -1.0}}), orth_rhs.push_back(-lb), org(false, 1, j, -1.0);
    if (is_finite(ub)) orth.push_back({{j, 1.0}}), orth_rhs.push_back(ub), org(false, 1, j, 1.0);
  }
  {
    const SparseMatrix At = p.A.transpose();
    for (Index i = 0; i < p.num_rows(); ++i) {
      std::vector<std::pair<Index, double>> r;
      for (Index k = At.begin(i); k < At.end(i); ++k) r.emplace_back(At.index[k], At.value[k]);
      const double lo = p.row_lb[i], hi = p.row_ub[i];
      if (lo == hi) {
        eq.push_back(r), eq_rhs.push_back(lo), org(true, 0, i, 1.0);
        continue;
      }
      if (is_finite(hi)) orth.push_back(r), orth_rhs.push_back(hi), org(false, 0, i, 1.0);
      if (is_finite(lo)) {
        for (auto& e : r) e.second = -e.second;
        orth.push_back(std::move(r)), orth_rhs.push_back(-lo), org(false, 0, i, -1.0);
      }
    }
  }
  // The objective's quadratic part goes to P (1/2 x'Px, lower triangle): the MipProblem's own Q (an MIQP), and the
  // epigraph row 1/2 x'Qx - eta <= 0 of an outer approximation (eta's cost moves to P; eta is fixed at 0 here and
  // set to 1/2 x'Qx by the caller).
  std::vector<Index> PJ, PI;
  std::vector<double> PV;
  if (p.quadratic()) {
    for (Index j = 0; j < p.Q.num_major; ++j) {
      for (Index k = p.Q.begin(j); k < p.Q.end(j); ++k) PJ.push_back(j), PI.push_back(p.Q.index[k]), PV.push_back(p.Q.value[k]);
    }
  }
  for (const QuadRow& q : p.quad_rows) {
    ConeRows cr;
    if (q.epigraph >= 0 && !q.cone) {
      // Monomials c x_i x_j of 1/2 x'Qx: P_ii = 2 c, P_ij = c.
      for (size_t t = 0; t < q.qc.size(); ++t) {
        PJ.push_back(q.qj[t]), PI.push_back(q.qi[t]), PV.push_back(q.qi[t] == q.qj[t] ? 2.0 * q.qc[t] : q.qc[t]);
      }
      out.c[q.epigraph] = 0.0;
      eq.push_back({{q.epigraph, 1.0}}), eq_rhs.push_back(0.0), org(true, 2, q.epigraph, 1.0);
      continue;
    }
    if (q.cone) {
      // s = (h0 + h x, sqrt(gamma), b_m + a_m x) = h_vec - G x.
      std::vector<std::pair<Index, double>> r0;
      for (const auto& [j, v] : q.cone_h) r0.emplace_back(j, -v);
      cr.rows.push_back(std::move(r0)), cr.rhs.push_back(q.cone_h0);
      if (q.cone_gamma > 0.0) cr.rows.push_back({}), cr.rhs.push_back(std::sqrt(q.cone_gamma));
      for (size_t m = 0; m < q.cone_a.size(); ++m) {
        std::vector<std::pair<Index, double>> r;
        for (const auto& [j, v] : q.cone_a[m]) r.emplace_back(j, -v);
        cr.rows.push_back(std::move(r)), cr.rhs.push_back(q.cone_b[m]);
      }
      cones.push_back(std::move(cr));
      mp.cone_quad.push_back(static_cast<Index>(&q - p.quad_rows.data()));
      mp.cone_dir.push_back(is_finite(q.hi) ? 1.0 : -1.0);
      mp.cone_norm.push_back(1);
      mp.cone_gap.push_back(0.0);
      continue;
    }
    // a'x + x'Sx <= hi in the row's direction (a lower side negated).
    const double sgn = is_finite(q.hi) ? 1.0 : -1.0;
    const double hi = sgn * (sgn > 0 ? q.hi : q.lo);
    std::map<Index, Index> local;
    std::vector<Index> cols;
    auto loc = [&](Index j) {
      auto [it, added] = local.emplace(j, static_cast<Index>(cols.size()));
      if (added) cols.push_back(j);
      return it->second;
    };
    for (size_t k = 0; k < q.qc.size(); ++k) loc(q.qi[k]), loc(q.qj[k]);
    const Index k = static_cast<Index>(cols.size());
    std::vector<SparseRow> F;  // over the row's columns (local)
    double gap = 0.0;
    bool diagonal = true;
    for (size_t t = 0; t < q.qc.size(); ++t) diagonal = diagonal && q.qi[t] == q.qj[t];
    if (diagonal) {
      std::vector<double> d(static_cast<size_t>(k), 0.0);
      for (size_t t = 0; t < q.qc.size(); ++t) d[local[q.qi[t]]] += sgn * q.qc[t];
      for (Index i = 0; i < k; ++i) {
        if (d[i] < -1e-12) {
          if (why) *why = "a quadratic row is not convex";
          return false;
        }
        if (d[i] > 0.0) F.push_back({{i, std::sqrt(d[i])}});
      }
    } else {
      const double dense = static_cast<double>(k) * k * k / 3.0;
      const bool too_large = flops + dense > 3e9;
      if (too_large && sparse_rows <= 0) {
        if (why) *why = "a dense quadratic row is too large for the conic form";
        return false;
      }
      if (too_large || sparse_rows > 1) {
        std::vector<double> reach;
        for (const Index j : cols) reach.push_back(std::max(std::abs(p.col_lb[j]), std::abs(p.col_ub[j])));
        const Factored done = sparse_row_factor(q, sgn, local, reach, sparse_work, kMaxFactorNnz - factor_nnz, F, gap);
        if (done != Factored::Done) {
          if (why) {
            *why = done == Factored::NotPsd ? "a quadratic row is not positive semidefinite"
                                            : "a quadratic row is too large for the conic form, on its nonzeros too";
          }
          return false;
        }
        mp.sparse = true;
      } else {
        flops += dense;
        std::vector<double> S(static_cast<size_t>(k) * k, 0.0);
        for (size_t t = 0; t < q.qc.size(); ++t) {
          const Index a = local[q.qi[t]], b = local[q.qj[t]];
          if (a == b) {
            S[static_cast<size_t>(a) * k + a] += sgn * q.qc[t];
          } else {
            S[static_cast<size_t>(a) * k + b] += 0.5 * sgn * q.qc[t];
            S[static_cast<size_t>(b) * k + a] += 0.5 * sgn * q.qc[t];
          }
        }
        std::vector<std::vector<double>> D;
        if (!pivoted_factor(std::move(S), k, D)) {
          if (why) *why = "a quadratic row is not positive semidefinite";
          return false;
        }
        for (const std::vector<double>& f : D) {
          F.emplace_back();
          for (Index i = 0; i < k; ++i) {
            if (f[i] != 0.0) F.back().emplace_back(i, f[i]);
          }
        }
      }
    }
    for (const SparseRow& f : F) factor_nnz += static_cast<long long>(f.size());
    if (factor_nnz > kMaxFactorNnz) {
      if (why) *why = "the quadratic rows' factors are too large for the conic form";
      return false;
    }
    // u = hi - a'x: s0 = (1 + hi)/2 - a'x/2, s1 = (hi - 1)/2 - a'x/2, s_r = (F x)_r.
    std::vector<std::pair<Index, double>> ra;
    for (size_t t = 0; t < q.idx.size(); ++t) ra.emplace_back(q.idx[t], 0.5 * sgn * q.val[t]);
    cr.rows.push_back(ra), cr.rhs.push_back(0.5 * (1.0 + hi));
    cr.rows.push_back(ra), cr.rhs.push_back(0.5 * (hi - 1.0));
    for (const SparseRow& f : F) {
      std::vector<std::pair<Index, double>> r;
      for (const auto& [i, v] : f) r.emplace_back(cols[i], -v);
      cr.rows.push_back(std::move(r)), cr.rhs.push_back(0.0);
    }
    cones.push_back(std::move(cr));
    mp.cone_quad.push_back(static_cast<Index>(&q - p.quad_rows.data()));
    mp.cone_dir.push_back(sgn);
    mp.cone_norm.push_back(0);
    mp.cone_gap.push_back(gap);
  }
  // Assemble A (equalities) and G (orthant rows, then the cones).
  auto assemble = [&](const std::vector<std::vector<std::pair<Index, double>>>& rows, SparseMatrix& M) {
    std::vector<Index> J, I;
    std::vector<double> V;
    for (size_t i = 0; i < rows.size(); ++i) {
      for (const auto& [j, v] : rows[i]) J.push_back(j), I.push_back(static_cast<Index>(i)), V.push_back(v);
    }
    M = SparseMatrix::from_triplets(n, static_cast<Index>(rows.size()), J, I, V);
  };
  assemble(eq, out.A);
  out.b = eq_rhs;
  std::vector<std::vector<std::pair<Index, double>>> g = orth;
  out.h = orth_rhs;
  out.l = static_cast<Index>(orth.size());
  for (ConeRows& cr : cones) {
    out.cones.push_back(static_cast<Index>(cr.rows.size()));
    for (size_t t = 0; t < cr.rows.size(); ++t) g.push_back(std::move(cr.rows[t])), out.h.push_back(cr.rhs[t]);
  }
  assemble(g, out.G);
  if (!PV.empty()) out.P = SparseMatrix::from_triplets(n, n, PJ, PI, PV);
  if (map) *map = std::move(mp);
  return true;
}

bool conic_infeasible_proven(const MipProblem& p, const ConicProblem& cp, const ConicMap& map, const ConicResult& r,
                             double tol) {
  const size_t n = static_cast<size_t>(p.num_cols()), me = cp.b.size(), mi = cp.h.size();
  if (static_cast<size_t>(cp.n) != n || r.y.size() != me || r.z.size() != mi || map.a_kind.size() != me) return false;
  constexpr double eps = std::numeric_limits<double>::epsilon();
  std::vector<double> y = r.y, z = r.z;
  if (map.sparse) {
    // The method stops at the first certificate it sees: on a chain of 5,000 columns in [0, 1e4] its small multipliers of
    // all the bounds take 0.9999 of what the row proves. The charge of the residual over a column's two bounds, below, is
    // never more than their multipliers' own, so those are left to it.
    auto two = [&](Index j) { return is_finite(p.col_lb[j]) && is_finite(p.col_ub[j]); };
    for (size_t i = 0; i < me; ++i) {
      if (map.a_kind[i] == 1 && two(map.a_index[i])) y[i] = 0.0;
    }
    for (size_t i = 0; i < static_cast<size_t>(cp.l); ++i) {
      if (map.g_kind[i] == 1 && two(map.g_index[i])) z[i] = 0.0;
    }
  }
  double budget = 0.0;
  for (size_t i = 0; i < me; ++i) {
    if (map.a_kind[i] == 2) y[i] = 0.0;
    budget += tol * std::abs(y[i]);
  }
  const size_t l = static_cast<size_t>(cp.l);
  for (size_t i = 0; i < l; ++i) {
    z[i] = std::max(z[i], 0.0);
    budget += tol * z[i];
  }
  for (size_t k = 0, row = l; k < cp.cones.size(); row += static_cast<size_t>(cp.cones[k]), ++k) {
    const size_t q = static_cast<size_t>(cp.cones[k]);
    double tail = 0.0;
    for (size_t i = 1; i < q; ++i) tail += z[row + i] * z[row + i];
    z[row] = std::max(z[row], std::sqrt(tail) * (1.0 + static_cast<double>(q + 4) * eps));
    budget += tol * z[row];  // the row's side by tol: both heads of the rotated form by tol / 2, the norm form's by tol
    if (map.sparse && q > 1 && z[row] > 0.0) {
      // The row's side by its gap: both heads by half of it, so its multiplier (z0 + z1) / 2 pays. The heads' constants are
      // rounded one by one.
      if (map.cone_gap[k] > 0.0) budget += map.cone_gap[k] * 0.5 * (z[row] + z[row + 1]) * (1.0 + 4.0 * eps);
      budget += eps * (std::abs(cp.h[row]) + std::abs(cp.h[row + 1])) * z[row];
    }
  }
  ExactSum value(0.0);
  double mag = 0.0;
  size_t terms = me + mi;
  for (size_t i = 0; i < me; ++i) value.add_product(cp.b[i], y[i]), mag += std::abs(cp.b[i] * y[i]);
  for (size_t i = 0; i < mi; ++i) value.add_product(cp.h[i], z[i]), mag += std::abs(cp.h[i] * z[i]);
  for (size_t j = 0; j < n; ++j) {
    const Index c = static_cast<Index>(j);
    ExactSum res(0.0);
    double rmag = 0.0;
    size_t cnt = 0;
    for (Index k = cp.A.begin(c); k < cp.A.end(c); ++k, ++cnt) {
      res.add_product(cp.A.value[k], y[cp.A.index[k]]), rmag += std::abs(cp.A.value[k] * y[cp.A.index[k]]);
    }
    for (Index k = cp.G.begin(c); k < cp.G.end(c); ++k, ++cnt) {
      res.add_product(cp.G.value[k], z[cp.G.index[k]]), rmag += std::abs(cp.G.value[k] * z[cp.G.index[k]]);
    }
    if (rmag == 0.0) continue;
    // What the sum may be off by: its last rounding, and the second order of the others (Ogita, Rump, Oishi).
    const double d = res.value(), cn = static_cast<double>(cnt + 2);
    const double err = eps * std::abs(d) + cn * cn * eps * eps * rmag;
    const double lo = p.col_lb[j], hi = p.col_ub[j];
    // max of -d x over [lo, hi], for every d within err.
    if (d + err > 0.0 && !is_finite(lo)) return false;
    if (d - err < 0.0 && !is_finite(hi)) return false;
    const double at = d > 0.0 ? lo : hi;
    if (d != 0.0) value.add_product(-d, at), mag += std::abs(d * at), ++terms;
    budget += err * std::max(is_finite(lo) ? std::abs(lo) : 0.0, is_finite(hi) ? std::abs(hi) : 0.0);
    budget += std::abs(d) * tol;
  }
  const double cn = static_cast<double>(terms + 2);
  budget += cn * cn * eps * eps * mag;
  const double v = value.value();
  return std::isfinite(v) && std::isfinite(budget) && v < -budget * (1.0 + 1e-9);
}

// Cones that fixed columns flatten: the head equal to a member (plus or minus) over the free columns and the
// constants, as in a rotated cone x^2 <= c u z with z fixed at 0, whose norm form is ||(x, w u)|| <= w u; or a head
// fixed at 0. Such a cone has no interior (the interior-point method fails on it: CBLIB
// achtziger_stolpe06-6.2flowc, "numerical error" for every integer assignment) and is linear: every other member
// is 0. Members over one free column are fixed that way and the row is removed from q; a row this does not settle
// stays as it is. False if a member cannot be 0 (the fixings are infeasible).
bool flatten_fixed_cones(MipProblem& q) {
  auto fixed = [&](Index j) { return q.col_lb[j] == q.col_ub[j]; };
  // expr = constant + its free terms (merged by column); returns the constant.
  auto split = [&](const std::vector<std::pair<Index, double>>& e, double c0, std::map<Index, double>& free_terms) {
    for (const auto& [j, v] : e) {
      if (fixed(j)) c0 += v * q.col_lb[j];
      else free_terms[j] += v;
    }
    for (auto it = free_terms.begin(); it != free_terms.end();) it = it->second == 0.0 ? free_terms.erase(it) : std::next(it);
    return c0;
  };
  std::vector<QuadRow> kept;
  for (QuadRow& r : q.quad_rows) {
    bool flat = false, settled = false;
    if (r.cone && r.cone_gamma == 0.0) {
      std::map<Index, double> hf;
      const double hc = split(r.cone_h, r.cone_h0, hf);
      size_t same = r.cone_a.size();
      for (size_t m = 0; m < r.cone_a.size() && same == r.cone_a.size(); ++m) {
        for (const double sg : {1.0, -1.0}) {
          std::map<Index, double> d = hf;
          double dc = hc;
          for (const auto& [j, v] : r.cone_a[m]) {
            if (fixed(j)) dc -= sg * v * q.col_lb[j];
            else d[j] -= sg * v;
          }
          dc -= sg * r.cone_b[m];
          bool zero = std::abs(dc) <= 1e-12;
          for (const auto& [j, v] : d) zero = zero && std::abs(v) <= 1e-12;
          if (zero) same = m;
        }
      }
      if (hf.empty() && std::abs(hc) <= 1e-12) same = r.cone_a.size() + 1;  // the head itself is 0: every member is
      flat = same != r.cone_a.size();
      if (flat) {
        settled = true;
        std::vector<std::pair<Index, double>> fixes;
        for (size_t m = 0; m < r.cone_a.size() && settled; ++m) {
          if (m == same) continue;
          std::map<Index, double> mf;
          const double mc = split(r.cone_a[m], r.cone_b[m], mf);
          if (mf.empty()) {
            if (std::abs(mc) > 1e-9) return false;
          } else if (mf.size() == 1) {
            fixes.emplace_back(mf.begin()->first, -mc / mf.begin()->second);
          } else {
            settled = false;
          }
        }
        for (size_t k = 0; k < fixes.size() && settled; ++k) {
          const auto [j, v] = fixes[k];
          if (fixed(j)) settled = std::abs(q.col_lb[j] - v) <= 1e-9;  // fixed by an earlier member or row
          else if (v < q.col_lb[j] - 1e-9 || v > q.col_ub[j] + 1e-9) return false;
          else q.col_lb[j] = q.col_ub[j] = std::clamp(v, q.col_lb[j], q.col_ub[j]);
        }
      }
    }
    if (!(flat && settled)) kept.push_back(std::move(r));
  }
  q.quad_rows = std::move(kept);
  return true;
}

}  // namespace milp
