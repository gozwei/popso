// Tests for the LU factorization: hyper-sparse solves against the dense loops on random sparse
// bases (with Forrest-Tomlin / product-form updates, dense kernels, singular bases, renumbered
// positions).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "milp/lp/lu.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Col = std::vector<std::pair<Index, double>>;

// LP-like basis: unit columns, short structural columns, optionally a dense block (dense kernel
// path of the factorization), a duplicated and an empty column (replaced as singular).
std::vector<Col> random_basis(std::mt19937& rng, Index m, bool dense_block) {
  std::vector<Col> cols(m);
  const int slack_pct = static_cast<int>(rng() % 90), len = 1 + static_cast<int>(rng() % 6);
  for (Index c = 0; c < m; ++c) {
    if (static_cast<int>(rng() % 100) < slack_pct) {
      cols[c].push_back({static_cast<Index>(rng() % m), rng() % 3 ? 1.0 : -2.5});
      continue;
    }
    std::vector<char> used(m, 0);
    for (int k = 0; k < len; ++k) {
      const Index r = static_cast<Index>(rng() % m);
      if (used[r]) continue;
      used[r] = 1;
      // Two draws: sequenced explicitly (the operands of + are not; MSVC drew them in the other
      // order and so built different matrices).
      const int whole = static_cast<int>(rng() % 19) - 9;
      const double frac = (rng() % 4) ? 0.0 : 0.37;
      cols[c].push_back({r, static_cast<double>(whole) + frac});
    }
  }
  if (dense_block && m >= 120) {
    const Index k = 60 + static_cast<Index>(rng() % 20), r0 = static_cast<Index>(rng() % (m - k));
    for (Index c = 0; c < k; ++c) {
      Col col;
      for (Index i = 0; i < k; ++i)
        if (rng() % 10 < 7 || i == c) col.push_back({r0 + i, 0.5 + static_cast<double>(rng() % 100) / 37.0});
      cols[m - 1 - c] = col;
    }
  }
  if (rng() % 4 == 0 && m > 4) cols[2] = cols[1];
  if (rng() % 5 == 0 && m > 4) cols[3].clear();
  return cols;
}

void factorize(LuFactor& lu, std::vector<Col>& cols) {
  const Index m = static_cast<Index>(cols.size());
  std::vector<Index> st{0}, ix;
  std::vector<double> vv;
  for (const Col& c : cols) {
    for (auto [r, v] : c) ix.push_back(r), vv.push_back(v);
    st.push_back(static_cast<Index>(ix.size()));
  }
  std::vector<std::pair<Index, Index>> rep;
  lu.factorize(m, st, ix, vv, &rep);
  for (auto [p, r] : rep) cols[p] = {{r, 1.0}};
}

HVector sparse_rhs(std::mt19937& rng, Index m, int nnz) {
  HVector h;
  h.resize(m);
  for (int k = 0; k < nnz; ++k) {
    const Index i = static_cast<Index>(rng() % m);
    if (h.dense[i] == 0.0) h.nz[h.count++] = i;
    h.dense[i] += static_cast<double>(static_cast<int>(rng() % 9) - 4) + 0.25;
    if (h.dense[i] == 0.0) h.dense[i] = 1.0;
  }
  return h;
}

// FNV-1a over the columns (instance fingerprint for diagnostics across platforms).
uint64_t fingerprint(const std::vector<Col>& cols) {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; };
  for (const Col& c : cols) {
    mix(c.size());
    for (auto [r, v] : c) {
      mix(static_cast<uint64_t>(r));
      mix(static_cast<uint64_t>(static_cast<int64_t>(v * 1024.0)));
    }
  }
  return h;
}

// a and b agree to rounding and both index lists are exact (every nonzero listed once).
bool same(const HVector& a, const HVector& b, double* err) {
  const Index m = static_cast<Index>(a.dense.size());
  double mx = 0.0, e = 0.0;
  for (Index i = 0; i < m; ++i) {
    mx = std::max(mx, std::abs(a.dense[i]));
    e = std::max(e, std::abs(a.dense[i] - b.dense[i]));
  }
  *err = e / (1.0 + mx);
  for (const HVector* v : {&a, &b}) {
    std::vector<int> listed(m, 0);
    for (Index k = 0; k < v->count; ++k) ++listed[v->nz[k]];
    for (Index i = 0; i < m; ++i) {
      if (listed[i] > 1 || (v->dense[i] != 0.0 && !listed[i])) {
        std::fprintf(stderr, "  index list of the %s solve is invalid at %d (listed %d, value %.17g)\n",
                     v == &a ? "dense" : "hyper-sparse", static_cast<int>(i), listed[i], v->dense[i]);
        return false;
      }
    }
  }
  if (*err > 1e-11) {
    Index worst_i = 0;
    for (Index i = 0; i < m; ++i)
      if (std::abs(a.dense[i] - b.dense[i]) > std::abs(a.dense[worst_i] - b.dense[worst_i])) worst_i = i;
    std::fprintf(stderr, "  relative discrepancy %.3g (max |x| %.3g) at %d: dense %.17g, hyper-sparse %.17g\n", *err, mx,
                 static_cast<int>(worst_i), a.dense[worst_i], b.dense[worst_i]);
    return false;
  }
  return true;
}

}  // namespace

TEST(lu_hyper_sparse_solves_match_dense) {
  std::mt19937 rng(17);
  double worst = 0.0;
  int compared = 0;
  for (int trial = 0; trial < 120; ++trial) {
    const Index m = 20 + static_cast<Index>(rng() % (trial % 3 == 0 ? 700 : 250));
    std::vector<Col> cols = random_basis(rng, m, trial % 4 == 1);
    const uint64_t fp = fingerprint(cols);
    LuFactor lu;
    if (trial % 5 == 4) lu.forrest_tomlin = false;
    factorize(lu, cols);
    auto where = [&](int u, const char* what) {
      std::fprintf(stderr, "  (trial %d, m %d, instance %016llx, update %d, %s)\n", trial, static_cast<int>(m),
                   static_cast<unsigned long long>(fp), u, what);
    };
    if (trial % 2 == 0) {
      std::vector<Index> old_pos;
      lu.renumber_positions(old_pos);
      std::vector<Col> perm(m);
      for (Index p = 0; p < m; ++p) perm[p] = cols[old_pos[p]];
      cols.swap(perm);
    }
    LuFactor dense = lu, hyper = lu;
    dense.hyper_mode = 1;
    hyper.hyper_mode = 2;
    const int updates = static_cast<int>(rng() % 60);
    for (int u = 0; u <= updates; ++u) {
      // Compare solves on sparse and denser right-hand sides.
      for (int s = 0; s < 3; ++s) {
        const int nnz = s == 2 ? static_cast<int>(m / 3) : 1 + static_cast<int>(rng() % 4);
        HVector f1 = sparse_rhs(rng, m, nnz), f2 = f1, b1 = sparse_rhs(rng, m, nnz), b2 = b1;
        dense.ftran(f1);
        hyper.ftran(f2);
        dense.btran(b1);
        hyper.btran(b2);
        double e1, e2;
        if (!CHECK(same(f1, f2, &e1))) where(u, s == 2 ? "ftran, denser rhs" : "ftran");
        if (!CHECK(same(b1, b2, &e2))) where(u, s == 2 ? "btran, denser rhs" : "btran");
        worst = std::max({worst, e1, e2});
        compared += 2;
      }
      if (u == updates) break;
      // Replace a column: the ftran of the new column (hyper-sparse or dense, alternating) is the
      // last ftran before the update of both copies, as the update requires.
      Col a;
      for (int k = 0; k < 1 + static_cast<int>(rng() % 4); ++k)
        a.push_back({static_cast<Index>(rng() % m), static_cast<double>(static_cast<int>(rng() % 7) - 3)});
      HVector h1, h2;
      h1.resize(m);
      for (auto [r, v] : a) {
        if (h1.dense[r] == 0.0) h1.nz[h1.count++] = r;
        h1.dense[r] += v;
      }
      h2 = h1;
      dense.ftran(h1);
      hyper.ftran(h2);
      double e;
      if (!CHECK(same(h1, h2, &e))) where(u, "ftran of the entering column");
      const Index p = static_cast<Index>(rng() % m);
      double amax = 0.0;
      for (Index i = 0; i < m; ++i) amax = std::max(amax, std::abs(h1.dense[i]));
      if (std::abs(h1.dense[p]) < std::max(0.1 * amax, 1e-3)) {
        // Unsuitable pivot: still keep the copies in step (their next update needs a fresh ftran).
        continue;
      }
      dense.update(p, h1);
      hyper.update(p, h2);
      Col ac;
      for (Index r = 0; r < m; ++r) {
        double v = 0.0;
        for (auto [rr, vv] : a)
          if (rr == r) v += vv;
        if (v != 0.0) ac.push_back({r, v});
      }
      cols[p] = ac;
      // Refactorize when the update asks for it (as the simplex does): an inaccurate update (large
      // Forrest-Tomlin row eta on an ill-conditioned basis) makes both solves inaccurate, and their
      // difference is then rounding amplified by the eta, not a defect of either solve.
      if (dense.wants_refactor() || hyper.wants_refactor()) {
        CHECK(dense.wants_refactor() == hyper.wants_refactor());
        LuFactor fresh;
        fresh.forrest_tomlin = lu.forrest_tomlin;
        factorize(fresh, cols);
        dense = fresh;
        hyper = fresh;
        dense.hyper_mode = 1;
        hyper.hyper_mode = 2;
      }
    }
    // Residual of the hyper-sparse solve against the basis: B x = b.
    HVector b = sparse_rhs(rng, m, 3), x = b;
    hyper.ftran(x);
    std::vector<double> bx(m, 0.0);
    for (Index c = 0; c < m; ++c)
      for (auto [r, v] : cols[c]) bx[r] += v * x.dense[c];
    double res = 0.0, scale = 1.0;
    for (Index i = 0; i < m; ++i) {
      res = std::max(res, std::abs(bx[i] - b.dense[i]));
      scale = std::max(scale, std::abs(b.dense[i]));
    }
    if (!CHECK(res <= 1e-7 * scale)) where(updates, "residual");
  }
  CHECK(compared > 1000);
  if (!CHECK(worst <= 1e-11)) std::fprintf(stderr, "  worst relative discrepancy %.3g\n", worst);
}

TEST(lu_ft_update_in_dense_block) {
  // Forrest-Tomlin updates of positions whose step lies in the dense kernel block (ft_dense): after every
  // update the solves of the updated factor (dense loops and hyper-sparse) agree with a fresh factorization of
  // the current basis, and the factor never falls back to product-form etas.
  std::mt19937 rng(23);
  int in_block = 0, with_block = 0;
  double worst = 0.0;
  for (int trial = 0; trial < 60; ++trial) {
    const Index m = 130 + static_cast<Index>(rng() % 300);
    // Nonsingular by construction (the block of a random_basis is often rank deficient and then not kept
    // as a dense block): a diagonal with a few off-diagonal entries, and k columns that are 70% dense in k rows.
    std::vector<Col> cols(m);
    for (Index c = 0; c < m; ++c) {
      cols[c].push_back({c, 2.0 + static_cast<double>(rng() % 5)});
      for (int k = static_cast<int>(rng() % 3); k > 0; --k) {
        const Index r = static_cast<Index>(rng() % m);
        if (r != c) cols[c].push_back({r, static_cast<double>(static_cast<int>(rng() % 5) - 2) + 0.25});
      }
    }
    {
      const Index k = 60 + static_cast<Index>(rng() % 40), r0 = static_cast<Index>(rng() % (m - k));
      for (Index c = 0; c < k; ++c) {
        Col col;
        for (Index i = 0; i < k; ++i) {
          if (i == c) col.push_back({r0 + i, 9.0 + static_cast<double>(rng() % 7)});
          else if (rng() % 10 < 7) col.push_back({r0 + i, 0.5 + static_cast<double>(rng() % 100) / 37.0});
        }
        cols[r0 + c] = col;
      }
    }
    LuFactor lu;
    lu.ft_dense = true;
    factorize(lu, cols);
    if (trial % 2 == 0) {
      std::vector<Index> old_pos;
      lu.renumber_positions(old_pos);
      std::vector<Col> perm(m);
      for (Index p = 0; p < m; ++p) perm[p] = cols[old_pos[p]];
      cols.swap(perm);
    }
    if (lu.dense_dim() == 0) continue;
    ++with_block;
    // Positions of the block's columns: those with at least 30 entries.
    std::vector<Index> block;
    for (Index p = 0; p < m; ++p)
      if (cols[p].size() >= 30) block.push_back(p);
    if (!CHECK(!block.empty())) continue;
    LuFactor dense = lu, hyper = lu;
    dense.hyper_mode = 1;
    hyper.hyper_mode = 2;
    const int updates = 10 + static_cast<int>(rng() % 50);
    for (int u = 0; u < updates; ++u) {
      // Entering column: a few entries, half of the time inside the block's rows (denser spike in the block).
      Col a;
      const Index base = cols[block[0]][0].first;
      for (int k = 0; k < 1 + static_cast<int>(rng() % 5); ++k) {
        const Index r = (rng() % 2) ? std::min<Index>(m - 1, base + static_cast<Index>(rng() % 50))
                                    : static_cast<Index>(rng() % m);
        a.push_back({r, static_cast<double>(static_cast<int>(rng() % 7) - 3) + 0.5});
      }
      HVector h1, h2;
      h1.resize(m);
      for (auto [r, v] : a) {
        if (h1.dense[r] == 0.0) h1.nz[h1.count++] = r;
        h1.dense[r] += v;
      }
      h2 = h1;
      dense.ftran(h1);
      hyper.ftran(h2);
      // Two of three updates replace a block column (a block position replaced earlier is an ordinary
      // Forrest-Tomlin step by then, also covered).
      const Index p = (rng() % 3) ? block[rng() % block.size()] : static_cast<Index>(rng() % m);
      double amax = 0.0;
      for (Index i = 0; i < m; ++i) amax = std::max(amax, std::abs(h1.dense[i]));
      if (std::abs(h1.dense[p]) < std::max(0.1 * amax, 1e-3)) continue;
      dense.update(p, h1);
      hyper.update(p, h2);
      in_block += cols[p].size() >= 30;
      CHECK(!dense.product_form());
      CHECK(!hyper.product_form());
      Col ac;
      for (Index r = 0; r < m; ++r) {
        double v = 0.0;
        for (auto [rr, vv] : a)
          if (rr == r) v += vv;
        if (v != 0.0) ac.push_back({r, v});
      }
      cols[p] = ac;
      LuFactor fresh;
      {
        std::vector<Col> copy = cols;
        factorize(fresh, copy);
      }
      if (dense.wants_refactor() || hyper.wants_refactor()) {
        CHECK(dense.wants_refactor() == hyper.wants_refactor());
        dense = fresh;
        hyper = fresh;
        dense.ft_dense = hyper.ft_dense = true;
        dense.hyper_mode = 1;
        hyper.hyper_mode = 2;
        block.clear();
        if (fresh.dense_dim() > 0)
          for (Index q = 0; q < m; ++q)
            if (cols[q].size() >= 30) block.push_back(q);
        if (block.empty()) break;
        continue;
      }
      fresh.hyper_mode = 1;
      for (int s = 0; s < 3; ++s) {
        const int nnz = s == 2 ? static_cast<int>(m / 3) : 1 + static_cast<int>(rng() % 4);
        HVector f0 = sparse_rhs(rng, m, nnz), f1 = f0, f2 = f0, b0 = sparse_rhs(rng, m, nnz), b1 = b0, b2 = b0;
        const HVector rf = f0, rb = b0;
        fresh.ftran(f0);
        dense.ftran(f1, -1.0, false);
        hyper.ftran(f2, -1.0, false);
        fresh.btran(b0);
        dense.btran(b1);
        hyper.btran(b2);
        // Residuals against the basis itself (B x = f, B^T z = b), relative to the size of the terms: on an
        // ill-conditioned basis the solutions of two factorizations differ by more than rounding, their
        // residuals do not. The fresh factorization gives the scale of what is attainable.
        auto residuals = [&](const HVector& x, const HVector& z, const HVector& rf, const HVector& rb, double& ef,
                             double& eb) {
          std::vector<double> bx(m, 0.0), ax(m, 0.0);
          eb = 0.0;
          for (Index c = 0; c < m; ++c) {
            double dotv = 0.0, mag = 0.0;
            for (auto [r, v] : cols[c]) {
              bx[r] += v * x.dense[c];
              ax[r] += std::abs(v * x.dense[c]);
              dotv += v * z.dense[r];
              mag += std::abs(v * z.dense[r]);
            }
            eb = std::max(eb, std::abs(dotv - rb.dense[c]) / (1.0 + mag));
          }
          ef = 0.0;
          for (Index i = 0; i < m; ++i) ef = std::max(ef, std::abs(bx[i] - rf.dense[i]) / (1.0 + ax[i]));
        };
        double ef, eb, ef2, eb2, ef0, eb0;
        residuals(f1, b1, rf, rb, ef, eb);
        residuals(f2, b2, rf, rb, ef2, eb2);
        residuals(f0, b0, rf, rb, ef0, eb0);
        ef = std::max(ef, ef2);
        eb = std::max(eb, eb2);
        worst = std::max({worst, ef, eb});
        if (!CHECK(ef <= 1e-9 + 1e3 * ef0 && eb <= 1e-9 + 1e3 * eb0))
          std::fprintf(stderr, "  (trial %d, m %d, update %d: ftran %.3g (fresh %.3g), btran %.3g (fresh %.3g))\n", trial,
                       static_cast<int>(m), u, ef, ef0, eb, eb0);
        double e;
        CHECK(same(f1, f2, &e));
        CHECK(same(b1, b2, &e));
      }
    }
  }
  CHECK(with_block >= 20);
  CHECK(in_block >= 200);
  if (!CHECK(worst <= 1e-9)) std::fprintf(stderr, "  worst relative residual %.3g\n", worst);
}

TEST(lu_multi_ftran_mixed_modes) {
  // ftran(a, b, c) with some right-hand sides solved hyper-sparsely and the others in one dense pass.
  std::mt19937 rng(5);
  for (int trial = 0; trial < 40; ++trial) {
    const Index m = 50 + static_cast<Index>(rng() % 400);
    std::vector<Col> cols = random_basis(rng, m, trial % 3 == 0);
    LuFactor lu;
    factorize(lu, cols);
    HVector a = sparse_rhs(rng, m, 2), b = sparse_rhs(rng, m, static_cast<int>(m / 2)), c = sparse_rhs(rng, m, 3);
    HVector a1 = a, b1 = b, c1 = c;
    lu.ftran(a, b, c, 0.0, 0.9, 0.0);  // a, c hyper-sparse, b dense
    lu.hyper_mode = 1;
    lu.ftran(a1);
    lu.ftran(b1);
    lu.ftran(c1);
    double e;
    CHECK(same(a, a1, &e));
    CHECK(same(b, b1, &e));
    CHECK(same(c, c1, &e));
  }
}

TEST(lu_ft_update_flags_large_row_eta) {
  // B = [[1, -K, 0], [0, 1, -K], [0, 0, 1]]; replacing column 0 (by itself) eliminates row 0 of U,
  // -K e_1, with the row eta mu = (-K, -K^2): accurate pivots, but the eta amplifies rounding by K^2.
  for (const double K : {10.0, 1e4}) {
    std::vector<Col> cols = {{{0, 1.0}}, {{0, -K}, {1, 1.0}}, {{1, -K}, {2, 1.0}}};
    LuFactor lu;
    factorize(lu, cols);
    CHECK(!lu.wants_refactor());
    HVector a;
    a.resize(3);
    a.dense[0] = 1.0;
    a.nz[a.count++] = 0;
    lu.ftran(a);
    CHECK_NEAR(a.dense[0], 1.0, 1e-15);
    lu.update(0, a);
    CHECK_EQ(lu.num_updates(), 1);
    CHECK_EQ(lu.wants_refactor(), K > 100.0);
  }
}

TEST(lu_ftran_without_spike_keeps_the_update) {
  // The primal simplex keeping DSE weights solves B tau = rho between the entering column's ftran and
  // the update: with spike = false that solve must leave the column's Forrest-Tomlin spike in place.
  std::mt19937 rng(23);
  for (int trial = 0; trial < 60; ++trial) {
    const Index m = 30 + static_cast<Index>(rng() % 300);
    std::vector<Col> cols = random_basis(rng, m, trial % 3 == 0);
    LuFactor lu;
    lu.hyper_mode = trial % 2 ? 2 : 1;
    factorize(lu, cols);
    for (int u = 0; u < 20; ++u) {
      Col a;
      for (int k = 0; k < 1 + static_cast<int>(rng() % 4); ++k)
        a.push_back({static_cast<Index>(rng() % m), static_cast<double>(static_cast<int>(rng() % 7) - 3)});
      HVector h;
      h.resize(m);
      for (auto [r, v] : a) {
        if (h.dense[r] == 0.0) h.nz[h.count++] = r;
        h.dense[r] += v;
      }
      lu.ftran(h);
      HVector other = sparse_rhs(rng, m, 1 + static_cast<int>(rng() % 5));
      lu.ftran(other, -1.0, false);
      const Index p = static_cast<Index>(rng() % m);
      double amax = 0.0;
      for (Index i = 0; i < m; ++i) amax = std::max(amax, std::abs(h.dense[i]));
      if (std::abs(h.dense[p]) < std::max(0.1 * amax, 1e-3)) continue;
      lu.update(p, h);
      Col ac;
      for (Index r = 0; r < m; ++r) {
        double v = 0.0;
        for (auto [rr, vv] : a)
          if (rr == r) v += vv;
        if (v != 0.0) ac.push_back({r, v});
      }
      cols[p] = ac;
      if (lu.wants_refactor()) break;
    }
    HVector b = sparse_rhs(rng, m, 3), x = b;
    lu.ftran(x);
    std::vector<double> bx(m, 0.0);
    for (Index c = 0; c < m; ++c)
      for (auto [r, v] : cols[c]) bx[r] += v * x.dense[c];
    double res = 0.0, scale = 1.0;
    for (Index i = 0; i < m; ++i) {
      res = std::max(res, std::abs(bx[i] - b.dense[i]));
      scale = std::max(scale, std::abs(b.dense[i]));
    }
    CHECK(res <= 1e-7 * scale);
  }
}

namespace {

// a and b hold the same bits: values (signed zeros included), count, and the index list when list_too.
// On a difference, its size on stderr: the entries whose bits differ, those of them only in the sign of a zero,
// the zero patterns' agreement and the largest difference relative to the larger magnitude (T-0078).
void report_difference(const HVector& a, const HVector& b, bool list_too) {
  if (a.dense.size() != b.dense.size()) {
    std::fprintf(stderr, "  sizes %zu and %zu\n", a.dense.size(), b.dense.size());
    return;
  }
  long long bits = 0, zero_sign = 0, pattern = 0;
  double maxrel = 0.0, maxabs = 0.0;
  for (size_t i = 0; i < a.dense.size(); ++i) {
    const double x = a.dense[i], y = b.dense[i];
    if (std::memcmp(&x, &y, sizeof(double)) == 0) continue;
    ++bits;
    if (x == 0.0 && y == 0.0) {
      ++zero_sign;
      continue;
    }
    if ((x == 0.0) != (y == 0.0)) ++pattern;
    const double d = std::abs(x - y);
    maxabs = std::max(maxabs, d);
    maxrel = std::max(maxrel, d / std::max(std::abs(x), std::abs(y)));
  }
  const bool list_same =
      a.count == b.count &&
      std::memcmp(a.nz.data(), b.nz.data(), static_cast<size_t>(a.count) * sizeof(Index)) == 0;
  std::fprintf(stderr,
               "  differ: %lld entries (%lld only the sign of a zero, %lld zero against nonzero), max rel %.3g, "
               "max abs %.3g, count %d/%d, list %s\n",
               bits, zero_sign, pattern, maxrel, maxabs, static_cast<int>(a.count), static_cast<int>(b.count),
               list_too ? (list_same ? "same" : "differs") : "not compared");
}

bool identical(const HVector& a, const HVector& b, bool list_too) {
  bool same = a.count == b.count && a.dense.size() == b.dense.size() &&
              std::memcmp(a.dense.data(), b.dense.data(), a.dense.size() * sizeof(double)) == 0;
  same = same && (!list_too || std::memcmp(a.nz.data(), b.nz.data(), static_cast<size_t>(a.count) * sizeof(Index)) == 0);
  if (!same) report_difference(a, b, list_too);
  return same;
}

// The DSE vector as the dual simplex reads it: values of magnitude <= 1e-14 (the drop of rebuild_index) as +0.
HVector as_read(const HVector& v) {
  HVector c = v;
  for (double& x : c.dense) x = std::abs(x) > 1e-14 ? x : 0.0;
  return c;
}

// The last Forrest-Tomlin row etas of a (solved) and b (from the btran, eta_from_btran), entry by entry: the largest
// difference relative to max(1, a's largest entry); an entry in one of them only counts with its value. *dup: a row
// listed twice in b's eta (each copy is applied: a wrong eta). A different row r: infinity.
double row_eta_difference(const LuFactor& a, const LuFactor& b, bool* dup) {
  std::vector<std::pair<Index, double>> ea, eb;
  const Index ra = a.last_row_eta(ea), rb = b.last_row_eta(eb);
  *dup = false;
  if (ra != rb) return INFINITY;
  std::sort(ea.begin(), ea.end());
  std::sort(eb.begin(), eb.end());
  for (size_t k = 1; k < eb.size(); ++k) *dup = *dup || eb[k].first == eb[k - 1].first;
  double big = 1.0, diff = 0.0;
  for (auto [i, v] : ea) big = std::max(big, std::abs(v));
  size_t ia = 0, ib = 0;
  while (ia < ea.size() || ib < eb.size()) {
    if (ib == eb.size() || (ia < ea.size() && ea[ia].first < eb[ib].first)) {
      diff = std::max(diff, std::abs(ea[ia++].second));
    } else if (ia == ea.size() || eb[ib].first < ea[ia].first) {
      diff = std::max(diff, std::abs(eb[ib++].second));
    } else {
      diff = std::max(diff, std::abs(ea[ia++].second - eb[ib++].second));
    }
  }
  return diff / big;
}

// A tall LP's basis: mostly logical columns (unit or -2.5 at their own row: the sink steps of the factor), the
// structural ones with 2 to max_len entries (integers, some with a fraction: exact cancellations, signed zeros),
// and optionally a dense block (the dense kernel).
std::vector<Col> tall_basis(std::mt19937& rng, Index m, bool dense_block, int max_len) {
  std::vector<Col> cols(m);
  const int struct_pct = 3 + static_cast<int>(rng() % 12);
  for (Index c = 0; c < m; ++c) {
    if (static_cast<int>(rng() % 100) >= struct_pct) {
      cols[c].push_back({c, rng() % 4 ? 1.0 : -2.5});
      continue;
    }
    const int len = 2 + static_cast<int>(rng() % static_cast<unsigned>(max_len - 1));
    std::vector<char> used(m, 0);
    for (int k = 0; k < len; ++k) {
      const Index r = static_cast<Index>(rng() % m);
      if (used[r]) continue;
      used[r] = 1;
      const int whole = static_cast<int>(rng() % 9) - 4;
      const double frac = (rng() % 4) ? 0.0 : 0.37;
      cols[c].push_back({r, whole == 0 && frac == 0.0 ? 1.0 : static_cast<double>(whole) + frac});
    }
  }
  if (dense_block) {
    const Index k = 60 + static_cast<Index>(rng() % 20), r0 = static_cast<Index>(rng() % (m - k));
    for (Index c = 0; c < k; ++c) {
      Col col;
      for (Index i = 0; i < k; ++i)
        if (rng() % 10 < 7 || i == c) col.push_back({r0 + i, 0.5 + static_cast<double>(rng() % 100) / 37.0});
      // Three entries outside the block (distinct rows).
      const Index r1 = (r0 + k + static_cast<Index>(rng() % (m - k - 3))) % m;
      for (int e = 0; e < 3; ++e) col.push_back({(r1 + e) % m, 1.0 + static_cast<double>(e)});
      cols[r0 + c] = col;
    }
  }
  return cols;
}

// Largest residual of the solves of `lu` against the basis `cols` (ftran: B x = b; btran: B^T z = e),
// relative to max |B| |x| and max |b|, over a few random right-hand sides, and the same for a fresh factorization of
// `cols`; also the largest difference between the two (relative to 1 + max |x|; 0 if the fresh one
// replaced columns).
void edited_solve_errors(const LuFactor& lu, const std::vector<Col>& cols, std::mt19937& rng, double* res_worst,
                         double* fresh_res_worst, double* diff_worst) {
  const Index m = static_cast<Index>(cols.size());
  LuFactor fresh;
  std::vector<Col> fc = cols;
  factorize(fresh, fc);
  bool compare = true;
  for (Index p = 0; p < m && compare; ++p) compare = fc[p] == cols[p];
  for (int s = 0; s < 4; ++s) {
    const int nnz = s == 3 ? static_cast<int>(m / 3) + 1 : 1 + static_cast<int>(rng() % 4);
    for (const bool transposed : {false, true}) {
      HVector b = sparse_rhs(rng, m, nnz), x = b, y = b;
      if (transposed) {
        lu.btran(x);
        fresh.btran(y);
      } else {
        lu.ftran(x);
        fresh.ftran(y);
      }
      auto residual = [&](const HVector& sol) {
        std::vector<double> bx(m, 0.0), mag(m, 0.0);
        for (Index c = 0; c < m; ++c) {
          for (auto [r, v] : cols[c]) {
            if (transposed) {
              bx[c] += v * sol.dense[r];
              mag[c] += std::abs(v * sol.dense[r]);
            } else {
              bx[r] += v * sol.dense[c];
              mag[r] += std::abs(v * sol.dense[c]);
            }
          }
        }
        // Normwise: max |B x - b| / (max |B| |x| + max |b|).
        double res = 0.0, scale = 1.0;
        for (Index i = 0; i < m; ++i) {
          res = std::max(res, std::abs(bx[i] - b.dense[i]));
          scale = std::max({scale, mag[i], std::abs(b.dense[i])});
        }
        return res / scale;
      };
      *res_worst = std::max(*res_worst, residual(x));
      if (compare) *fresh_res_worst = std::max(*fresh_res_worst, residual(y));
      double xmax = 0.0;
      for (Index i = 0; i < m; ++i) xmax = std::max(xmax, std::abs(x.dense[i]));
      // The index list is exact.
      std::vector<int> listed(m, 0);
      for (Index k = 0; k < x.count; ++k) ++listed[x.nz[k]];
      for (Index i = 0; i < m; ++i) {
        if (listed[i] > 1 || (x.dense[i] != 0.0 && !listed[i])) {
          *res_worst = std::max(*res_worst, 1.0);
          break;
        }
      }
      if (!compare) continue;
      for (Index i = 0; i < m; ++i)
        *diff_worst = std::max(*diff_worst, std::abs(x.dense[i] - y.dense[i]) / (1.0 + xmax));
    }
  }
}

}  // namespace

TEST(lu_sink_solves_bit_identical) {
  // The ftran's sink solves (sink_solves, on by default: the dense U loop's sink rows, the hyper-sparse U search
  // without the sinks, the count-only index of the DSE vector) against the plain loops, on tall bases through
  // Forrest-Tomlin and product-form updates: every result the same bits, in the dense loops, the hyper-sparse
  // solves and the automatic choice, single and joint (two and three vectors).
  std::mt19937 rng(53);
  int built = 0, compared = 0, count_only = 0, updated = 0, floor_low = 0;
  // The dense U solves with sink rows by path: the sweep, the column copy, the column loop counting (the kind of
  // solve fell short the last time).
  long long paths[3] = {};
  const auto tally = [&](const LuFactor& f) {
    built += f.sink_rows_in_use();
    for (int k = 0; k < 3; ++k) paths[k] += f.sink_path_count(k);
  };
  for (int trial = 0; trial < 16; ++trial) {
    const Index m = 2500 + static_cast<Index>(rng() % 3000);
    // Up to 25 entries per structural column: mostly one or two per sink row (the plain loops); up to 70: more
    // (the sink rows).
    std::vector<Col> cols = tall_basis(rng, m, trial % 3 == 1, trial % 2 ? 25 : 70);
    LuFactor lu;
    if (trial % 5 == 4) lu.forrest_tomlin = false;
    factorize(lu, cols);
    if (trial % 4 != 3) {
      std::vector<Index> old_pos;
      lu.renumber_positions(old_pos);
      std::vector<Col> perm(m);
      for (Index p = 0; p < m; ++p) perm[p] = cols[old_pos[p]];
      cols.swap(perm);
    }
    {
      // The default sink_min_rows keeps the sink rows off on these bases; the same solve with it lowered builds
      // them where the other gates pass.
      std::mt19937 r2(trial);
      HVector f1 = sparse_rhs(r2, m, static_cast<int>(m / 3)), f2 = f1;
      LuFactor dflt = lu, low = lu;
      low.sink_min_rows = 0;
      dflt.ftran(f1, -1.0, false);
      low.ftran(f2, -1.0, false);
      CHECK(!dflt.sink_rows_in_use());
      floor_low += low.sink_rows_in_use();
    }
    // new[i], old[i]: hyper_mode i, sink solves on and off; the sink rows on these small bases.
    LuFactor nw[3] = {lu, lu, lu}, od[3] = {lu, lu, lu};
    for (int i = 0; i < 3; ++i) {
      nw[i].hyper_mode = od[i].hyper_mode = i, od[i].sink_solves = false;
      nw[i].sink_min_rows = 0;
    }
    auto where = [&](int u, int mode, const char* what) {
      std::fprintf(stderr, "  (trial %d, m %d, update %d, hyper_mode %d, %s)\n", trial, static_cast<int>(m), u, mode,
                   what);
    };
    const int updates = 10 + static_cast<int>(rng() % 40);
    for (int u = 0; u <= updates; ++u) {
      for (int i = 0; i < 3; ++i) {
        for (int s = 0; s < 3; ++s) {
          const int nnz = s == 0 ? 1 + static_cast<int>(rng() % 4) : s == 1 ? static_cast<int>(m / 40) : static_cast<int>(m / 3);
          HVector f1 = sparse_rhs(rng, m, nnz), f2 = f1;
          nw[i].ftran(f1, -1.0, false);
          od[i].ftran(f2, -1.0, false);
          if (!CHECK(identical(f1, f2, true))) where(u, i, "ftran");
          ++compared;
        }
      }
      if (u == updates) break;
      // The dual simplex's joint solve: the entering column, the DSE vector (count only) and sometimes the bound
      // flips; the column's spike then updates the factor.
      Col a;
      for (int k = 0; k < 1 + static_cast<int>(rng() % 12); ++k)
        a.push_back({static_cast<Index>(rng() % m), static_cast<double>(static_cast<int>(rng() % 7) - 3)});
      HVector col;
      col.resize(m);
      for (auto [r, v] : a) {
        if (col.dense[r] == 0.0) col.nz[col.count++] = r;
        col.dense[r] += v;
      }
      const int tnnz = rng() % 2 ? static_cast<int>(m / 4) : 1 + static_cast<int>(rng() % 30);
      const HVector tau = sparse_rhs(rng, m, tnnz), flip = sparse_rhs(rng, m, static_cast<int>(rng() % 3 ? 3 : m / 5));
      const bool with_flip = rng() % 2;
      HVector h[3];
      for (int i = 0; i < 3; ++i) {
        HVector a1 = col, a2 = col, t1 = tau, t2 = tau, f1 = flip, f2 = flip;
        if (with_flip) {
          nw[i].ftran(a1, t1, f1, -1.0, -1.0, -1.0, true);
          od[i].ftran(a2, t2, f2, -1.0, -1.0, -1.0, false);
          if (!CHECK(identical(f1, f2, true))) where(u, i, "joint ftran: flips");
        } else {
          nw[i].ftran(a1, t1, -1.0, -1.0, true);
          od[i].ftran(a2, t2, -1.0, -1.0, false);
        }
        if (!CHECK(identical(a1, a2, true))) where(u, i, "joint ftran: column");
        // The DSE vector: values as the dual simplex reads them (magnitude <= 1e-14 as +0) and count; its list
        // only where clear() reads it.
        if (!CHECK(identical(as_read(t1), as_read(t2), 4 * t1.count < m))) where(u, i, "joint ftran: DSE vector");
        count_only += 4 * t1.count >= m;
        t1.clear();
        bool zero = true;
        for (const double v : t1.dense) zero = zero && v == 0.0;
        if (!CHECK(zero)) where(u, i, "clear() after a count-only solve");
        h[i] = a1;
        compared += 3;
      }
      // The leaving position: one of the column's large entries (a random position is almost never one).
      double amax = 0.0;
      for (Index r = 0; r < m; ++r) amax = std::max(amax, std::abs(h[0].dense[r]));
      std::vector<Index> cand;
      for (Index r = 0; r < m; ++r)
        if (std::abs(h[0].dense[r]) >= std::max(0.1 * amax, 1e-3)) cand.push_back(r);
      if (cand.empty()) continue;
      const Index p = cand[rng() % cand.size()];
      ++updated;
      for (int i = 0; i < 3; ++i) {
        nw[i].update(p, h[i]);
        od[i].update(p, h[i]);
      }
      Col ac;
      for (Index r = 0; r < m; ++r) {
        double v = 0.0;
        for (auto [rr, vv] : a)
          if (rr == r) v += vv;
        if (v != 0.0) ac.push_back({r, v});
      }
      cols[p] = ac;
      if (nw[0].wants_refactor()) {
        for (int i = 0; i < 3; ++i) CHECK(nw[i].wants_refactor() && od[i].wants_refactor());
        LuFactor fresh;
        fresh.forrest_tomlin = lu.forrest_tomlin;
        factorize(fresh, cols);
        for (int i = 0; i < 3; ++i) {
          tally(nw[i]);
          nw[i] = od[i] = fresh;
          nw[i].hyper_mode = od[i].hyper_mode = i, od[i].sink_solves = false, nw[i].sink_min_rows = 0;
        }
      }
    }
    for (int i = 0; i < 3; ++i) tally(nw[i]);
  }
  CHECK(compared > 1000);
  if (!CHECK(updated > 200)) std::fprintf(stderr, "  %d updates\n", updated);
  if (!CHECK(built > 10)) std::fprintf(stderr, "  sink rows built %d times\n", built);
  if (!CHECK(count_only > 50)) std::fprintf(stderr, "  %d count-only DSE vectors\n", count_only);
  if (!CHECK(floor_low > 3)) std::fprintf(stderr, "  sink rows with sink_min_rows 0: %d trials\n", floor_low);
  if (!CHECK(paths[0] > 50 && paths[1] > 50 && paths[2] > 50))
    std::fprintf(stderr, "  dense U solves with sink rows: sweep %lld, column copy %lld, column loop %lld\n", paths[0],
                 paths[1], paths[2]);
}

TEST(lu_sink_solves_after_row_edits) {
  // remove_rows renumbers the rows and compacts U (the sink rows are built again from it), add_rows appends rows
  // (the hyper-sparse search's node map grows along): the sink solves against the plain loops on tall bases,
  // bit for bit, through rows removed (logicals at sink rows with entries) and added and column replacements.
  std::mt19937 rng(3253);
  int rebuilt = 0, removed = 0, added = 0, compared = 0, updated = 0;
  for (int trial = 0; trial < 9; ++trial) {
    std::vector<Col> cols = tall_basis(rng, 2500 + static_cast<Index>(rng() % 1500), trial % 4 == 1, 70);
    LuFactor lu;
    factorize(lu, cols);
    if (trial % 2 == 0) {
      std::vector<Index> old_pos;
      lu.renumber_positions(old_pos);
      std::vector<Col> perm(cols.size());
      for (size_t p = 0; p < cols.size(); ++p) perm[p] = cols[old_pos[p]];
      cols.swap(perm);
    }
    const int mode = trial % 3;
    LuFactor nw = lu, od = lu;
    nw.hyper_mode = od.hyper_mode = mode, od.sink_solves = false, nw.sink_min_rows = 0;
    auto where = [&](int op, const char* what) {
      std::fprintf(stderr, "  (trial %d, op %d, m %d, hyper_mode %d, %s)\n", trial, op, static_cast<int>(cols.size()),
                   mode, what);
    };
    auto compare_solves = [&](int op) {
      const Index m = static_cast<Index>(cols.size());
      for (int s = 0; s < 3; ++s) {
        const int nnz = s == 0 ? 1 + static_cast<int>(rng() % 4) : s == 1 ? static_cast<int>(m / 40) : static_cast<int>(m / 3);
        HVector f1 = sparse_rhs(rng, m, nnz), f2 = f1;
        nw.ftran(f1, -1.0, false);
        od.ftran(f2, -1.0, false);
        if (!CHECK(identical(f1, f2, true))) where(op, "ftran");
        ++compared;
      }
    };
    compare_solves(-1);
    for (int op = 0; op < 40; ++op) {
      const Index m = static_cast<Index>(cols.size());
      const int kind = static_cast<int>(rng() % 3);
      if (kind == 0) {
        // A column replacement after the dual simplex's joint solve (column and count-only DSE vector).
        Col a;
        std::vector<char> used(m, 0);
        for (int k = 0; k < 1 + static_cast<int>(rng() % 12); ++k) {
          const Index r = static_cast<Index>(rng() % m);
          if (used[r]) continue;
          used[r] = 1;
          a.push_back({r, static_cast<double>(static_cast<int>(rng() % 7) - 3)});
        }
        HVector a1;
        a1.resize(m);
        for (auto [r, v] : a) {
          if (v == 0.0) continue;
          a1.dense[r] = v;
          a1.nz[a1.count++] = r;
        }
        HVector a2 = a1, t1 = sparse_rhs(rng, m, rng() % 2 ? static_cast<int>(m / 4) : 5), t2 = t1;
        nw.ftran(a1, t1, -1.0, -1.0, true);
        od.ftran(a2, t2, -1.0, -1.0, false);
        if (!CHECK(identical(a1, a2, true))) where(op, "joint ftran: column");
        if (!CHECK(identical(as_read(t1), as_read(t2), 4 * t1.count < m))) where(op, "joint ftran: DSE vector");
        double amax = 0.0;
        Index p = 0;
        for (Index r = 0; r < m; ++r)
          if (std::abs(a1.dense[r]) > amax) amax = std::abs(a1.dense[r]), p = r;
        if (amax < 1e-3) continue;
        nw.update(p, a1);
        od.update(p, a2);
        Col ac;
        for (auto [r, v] : a)
          if (v != 0.0) ac.push_back({r, v});
        cols[p] = ac;
        ++updated;
        if (nw.wants_refactor() || od.wants_refactor()) {
          CHECK(nw.wants_refactor() && od.wants_refactor());
          LuFactor fresh;
          factorize(fresh, cols);
          nw = od = fresh;
          nw.hyper_mode = od.hyper_mode = mode, od.sink_solves = false, nw.sink_min_rows = 0;
        }
      } else if (kind == 1) {
        // Add 1-4 rows with basic logicals.
        const Index k = 1 + static_cast<Index>(rng() % 4);
        std::vector<Index> start{0}, pos;
        std::vector<double> val;
        for (Index r = 0; r < k; ++r) {
          std::vector<char> used(m, 0);
          for (int e = 0; e < 1 + static_cast<int>(rng() % 30); ++e) {
            const Index p = static_cast<Index>(rng() % m);
            if (used[p]) continue;
            used[p] = 1;
            pos.push_back(p);
            val.push_back(static_cast<double>(static_cast<int>(rng() % 11) - 5) + ((rng() % 3) ? 0.0 : 0.5));
          }
          start.push_back(static_cast<Index>(pos.size()));
        }
        std::vector<double> w1(k, -1.0), w2(k, -1.0);
        const bool ok = nw.add_rows(k, start.data(), pos.data(), val.data(), w1.data());
        if (!CHECK_EQ(ok, od.add_rows(k, start.data(), pos.data(), val.data(), w2.data()))) where(op, "add_rows");
        if (!ok) continue;
        if (!CHECK(std::memcmp(w1.data(), w2.data(), k * sizeof(double)) == 0)) where(op, "add_rows: weights");
        for (Index r = 0; r < k; ++r) {
          for (Index q = start[r]; q < start[r + 1]; ++q)
            if (val[q] != 0.0) cols[pos[q]].push_back({m + r, val[q]});
          cols.push_back({{m + r, 1.0}});
        }
        added += static_cast<int>(k);
      } else {
        // Remove up to 8 rows of basic logicals (unit columns).
        std::vector<Index> cand;
        for (Index p = 0; p < m; ++p)
          if (cols[p].size() == 1) cand.push_back(p);
        std::vector<Index> rows, positions;
        std::vector<char> row_used(m, 0), pos_used(m, 0);
        for (int t = 0; t < 8 && !cand.empty(); ++t) {
          const Index p = cand[rng() % cand.size()], r = cols[p][0].first;
          if (row_used[r] || pos_used[p]) continue;
          row_used[r] = pos_used[p] = 1;
          rows.push_back(r);
          positions.push_back(p);
        }
        const bool ok = nw.remove_rows(rows, positions);
        if (!CHECK_EQ(ok, od.remove_rows(rows, positions))) where(op, "remove_rows");
        if (!ok) continue;
        std::vector<Index> rmap(m, 0);
        for (Index i = 0, c = 0; i < m; ++i) rmap[i] = row_used[i] ? -1 : c++;
        std::vector<Col> nc;
        for (Index p = 0; p < m; ++p) {
          if (pos_used[p]) continue;
          Col c;
          for (auto [r, v] : cols[p])
            if (rmap[r] >= 0) c.push_back({rmap[r], v});
          nc.push_back(c);
        }
        cols.swap(nc);
        removed += static_cast<int>(rows.size());
        CHECK(!nw.sink_rows_in_use());
        compare_solves(op);
        rebuilt += nw.sink_rows_in_use();
      }
      compare_solves(op);
    }
  }
  if (!CHECK(compared > 1000)) std::fprintf(stderr, "  %d solves compared\n", compared);
  if (!CHECK(removed > 100 && added > 100 && updated > 50))
    std::fprintf(stderr, "  %d rows removed, %d added, %d updates\n", removed, added, updated);
  if (!CHECK(rebuilt > 10)) std::fprintf(stderr, "  sink rows built again %d times\n", rebuilt);
}

TEST(lu_border_and_remove_rows_match_fresh) {
  // Rows added with basic logicals (add_rows: B' = [B 0; C I]) and rows of basic logicals removed
  // (remove_rows), mixed with column replacements (Forrest-Tomlin and product-form updates): after every
  // step the solves of the edited factor (dense loops, hyper-sparse, automatic) solve the current basis,
  // agree with a fresh factorization of it, and add_rows' weights are the squared norms of the new
  // rows of B'^-1 computed from the fresh factorization.
  std::mt19937 rng(41);
  int added = 0, refused_add = 0, removed = 0, refused_remove = 0, updates = 0, steps = 0;
  double res_worst = 0.0, diff_worst = 0.0, weight_worst = 0.0;
  for (int trial = 0; trial < 90; ++trial) {
    const Index m0 = 20 + static_cast<Index>(rng() % (trial % 3 == 0 ? 400 : 150));
    std::vector<Col> cols = random_basis(rng, m0, trial % 4 == 1);
    LuFactor lu;
    if (trial % 7 == 6) lu.forrest_tomlin = false;
    lu.hyper_mode = trial % 3;
    factorize(lu, cols);
    if (trial % 2 == 0) {
      std::vector<Index> old_pos;
      lu.renumber_positions(old_pos);
      std::vector<Col> perm(m0);
      for (Index p = 0; p < m0; ++p) perm[p] = cols[old_pos[p]];
      cols.swap(perm);
    }
    for (int op = 0; op < 40; ++op) {
      Index m = static_cast<Index>(cols.size());
      const int kind = static_cast<int>(rng() % 3);
      if (kind == 0) {
        // Replace a column (the ftran of the new column is the last one before the update).
        Col a;
        std::vector<char> used(m, 0);
        for (int k = 0; k < 1 + static_cast<int>(rng() % 4); ++k) {
          const Index r = static_cast<Index>(rng() % m);
          if (used[r]) continue;
          used[r] = 1;
          a.push_back({r, static_cast<double>(static_cast<int>(rng() % 7) - 3)});
        }
        // Now and then a logical enters (unit column), to be removed later.
        if (rng() % 3 == 0) a = {{static_cast<Index>(rng() % m), 1.0}};
        HVector h;
        h.resize(m);
        for (auto [r, v] : a) {
          if (v == 0.0) continue;
          h.dense[r] = v;
          h.nz[h.count++] = r;
        }
        lu.ftran(h);
        Index p = static_cast<Index>(rng() % m);
        double amax = 0.0;
        Index pmax = 0;
        for (Index i = 0; i < m; ++i)
          if (std::abs(h.dense[i]) > amax) amax = std::abs(h.dense[i]), pmax = i;
        if (std::abs(h.dense[p]) < std::max(0.1 * amax, 1e-3)) p = pmax;  // the largest entry instead
        if (std::abs(h.dense[p]) < 1e-3) continue;
        lu.update(p, h);
        Col ac;
        for (auto [r, v] : a)
          if (v != 0.0) ac.push_back({r, v});
        cols[p] = ac;
        ++updates;
        if (lu.wants_refactor()) {
          LuFactor fresh;
          fresh.forrest_tomlin = lu.forrest_tomlin;
          fresh.hyper_mode = lu.hyper_mode;
          factorize(fresh, cols);
          lu = fresh;
        }
      } else if (kind == 1) {
        // Add 1-4 rows with basic logicals: B' = [B 0; C I].
        const Index k = 1 + static_cast<Index>(rng() % 4);
        std::vector<Index> start{0}, pos;
        std::vector<double> val;
        for (Index r = 0; r < k; ++r) {
          std::vector<char> used(m, 0);
          const int len = 1 + static_cast<int>(rng() % (rng() % 4 == 0 ? 30 : 6));
          for (int e = 0; e < len; ++e) {
            const Index p = static_cast<Index>(rng() % m);
            if (used[p]) continue;
            used[p] = 1;
            pos.push_back(p);
            val.push_back(static_cast<double>(static_cast<int>(rng() % 11) - 5) + ((rng() % 3) ? 0.0 : 0.5));
          }
          start.push_back(static_cast<Index>(pos.size()));
        }
        std::vector<double> w(k, -1.0);
        if (!lu.add_rows(k, start.data(), pos.data(), val.data(), &w[0])) {
          ++refused_add;
          continue;
        }
        CHECK_EQ(lu.dim(), m + k);
        for (Index r = 0; r < k; ++r) {
          for (Index q = start[r]; q < start[r + 1]; ++q)
            if (val[q] != 0.0) cols[pos[q]].push_back({m + r, val[q]});
          cols.push_back({{m + r, 1.0}});
        }
        added += static_cast<int>(k);
        // Weights: ||e_{m+r}^T B'^-1||^2 from a fresh factorization.
        LuFactor fresh;
        std::vector<Col> fc = cols;
        factorize(fresh, fc);
        bool same_basis = true;
        for (Index p = 0; p < m + k && same_basis; ++p) same_basis = fc[p] == cols[p];
        if (same_basis) {
          for (Index r = 0; r < k; ++r) {
            std::vector<double> e(m + k, 0.0);
            e[m + r] = 1.0;
            fresh.btran(e);
            double ww = 0.0;
            for (double v : e) ww += v * v;
            weight_worst = std::max(weight_worst, std::abs(w[r] - ww) / ww);
          }
        }
      } else {
        // Remove 1-3 rows whose column is a unit column (positions with a single entry).
        std::vector<Index> cand;
        for (Index p = 0; p < m; ++p)
          if (cols[p].size() == 1) cand.push_back(p);
        if (cand.empty() || m < 4) continue;
        std::vector<Index> rows, positions;
        std::vector<char> row_used(m, 0);
        const int want = 1 + static_cast<int>(rng() % 3);
        for (int t = 0; t < want; ++t) {
          const Index p = cand[rng() % cand.size()];
          const Index r = cols[p][0].first;
          if (row_used[r]) continue;
          bool dup = false;
          for (Index q : positions) dup = dup || q == p;
          if (dup) continue;
          row_used[r] = 1;
          rows.push_back(r);
          positions.push_back(p);
        }
        if (!lu.remove_rows(rows, positions)) {
          ++refused_remove;
          CHECK_EQ(lu.dim(), m);
        } else {
          std::vector<Index> rmap(m, 0);
          std::vector<char> pdel(m, 0);
          for (Index r : rows) rmap[r] = -1;
          for (Index p : positions) pdel[p] = 1;
          for (Index i = 0, c = 0; i < m; ++i)
            if (rmap[i] >= 0) rmap[i] = c++;
          std::vector<Col> nc;
          for (Index p = 0; p < m; ++p) {
            if (pdel[p]) continue;
            Col c;
            for (auto [r, v] : cols[p])
              if (rmap[r] >= 0) c.push_back({rmap[r], v});
            nc.push_back(c);
          }
          cols.swap(nc);
          removed += static_cast<int>(rows.size());
          CHECK_EQ(lu.dim(), static_cast<Index>(cols.size()));
        }
      }
      // The residual about as small as a fresh factorization's.
      double res = 0.0, fres = 0.0, diff = 0.0;
      edited_solve_errors(lu, cols, rng, &res, &fres, &diff);
      if (!CHECK(res <= std::max(1e-11, 100.0 * fres)) || !CHECK(diff <= 1e-7))
        std::fprintf(stderr,
                     "  trial %d step %d (op %d, m %d): residual %.3g (fresh factorization %.3g), difference to the "
                     "fresh factorization %.3g\n",
                     trial, op, kind, static_cast<int>(cols.size()), res, fres, diff);
      res_worst = std::max(res_worst, res);
      diff_worst = std::max(diff_worst, diff);
      ++steps;
    }
  }
  std::fprintf(stderr,
               "  border/remove: %d rows added (%d refusals), %d removed (%d refusals), %d updates, %d steps; worst "
               "residual %.3g, difference %.3g, weight %.3g\n",
               added, refused_add, removed, refused_remove, updates, steps, res_worst, diff_worst, weight_worst);
  CHECK(added > 500);
  CHECK(removed > 200);
  CHECK(updates > 500);
  CHECK(refused_remove > 50);
  CHECK(weight_worst <= 1e-8);
}

TEST(lu_reach_forests_and_reached_steps_bit_identical) {
  // The failed hyper-sparse searches decided by the forests' lower bound (reach_forests; built at once here) and
  // btran's dense U^T on the reached steps only (btran_reached_steps) against the plain searches and loops, through
  // column replacements (Forrest-Tomlin's kills shrink the forest), added rows (add_rows' btran with its input rows)
  // and removed rows (m0_ then above m_): every ftran, btran and weight the same bits. Now and then btrans of the
  // same factor run on four threads at once (the forests are the factorizing thread's only).
  std::mt19937 rng(60), wrng(61);  // wrng: the joint unit weights' draws (rng's sequence as before)
  long long decided = 0, compared = 0, weights = 0;
  const long long reached0 = LuFactor::reached_steps_solves();
  int added = 0, removed = 0, updates = 0, threaded = 0;
  const double dens[3] = {-1.0, 0.05, 1.0};  // 1.0: the dense loops (the reached steps)
  for (int trial = 0; trial < 24; ++trial) {
    const Index m0 = 400 + static_cast<Index>(rng() % 1200);
    std::vector<Col> cols = random_basis(rng, m0, trial % 3 == 1);
    LuFactor lu;
    if (trial % 7 == 6) lu.forrest_tomlin = false;
    factorize(lu, cols);
    LuFactor nw = lu, od = lu;
    nw.reach_forests = 2;
    od.reach_forests = 0, od.btran_reached_steps = false;
    auto where = [&](int op, const char* what) {
      std::fprintf(stderr, "  (trial %d, op %d, m %d: %s)\n", trial, op, static_cast<int>(cols.size()), what);
    };
    for (int op = 0; op < 40; ++op) {
      const Index m = static_cast<Index>(cols.size());
      if (op == 20) {  // forgotten in the middle of the updates: the next searches build them again
        decided += nw.reach_forest_decisions();
        nw.forget_reach_forests();
        CHECK_EQ(nw.reach_forest_decisions(), 0LL);
      }
      for (int s = 0; s < 6; ++s) {
        HVector b1;
        if (s < 3) {
          b1.resize(m);
          const Index r = static_cast<Index>(rng() % m);
          b1.dense[r] = 1.0;
          b1.nz[b1.count++] = r;
        } else {
          b1 = sparse_rhs(rng, m, 1 + static_cast<int>(rng() % std::max<Index>(1, m / 20)));
        }
        HVector b2 = b1, f1 = b1, f2 = b1;
        nw.btran(b1, dens[s % 3]);
        od.btran(b2, dens[s % 3]);
        if (!CHECK(identical(b1, b2, true))) where(op, "btran");
        nw.ftran(f1, dens[s % 3], false);
        od.ftran(f2, dens[s % 3], false);
        if (!CHECK(identical(f1, f2, true))) where(op, "ftran");
        compared += 2;
      }
      // The new rows' DSE weights (T-0074): 1 to 20 unit vectors at random positions (repeats too) solved together
      // by btran_unit_weights against one btran each (the dense loops) and the sum of squares over its index list;
      // every weight, and the last vector's result, the same bits. Both factors: with and without the reached steps.
      for (LuFactor* f : {&nw, &od}) {
        const double d = op % 2 ? 1.0 : 0.05;
        if (!f->unit_dense(d)) continue;
        const Index k = 1 + static_cast<Index>(wrng() % 20);
        std::vector<Index> ps(k);
        for (Index& p : ps) p = static_cast<Index>(wrng() % m);
        std::vector<double> w(k, -1.0);
        HVector last;
        last.resize(m);
        f->btran_unit_weights(ps.data(), k, w.data(), &last);
        for (Index i = 0; i < k; ++i) {
          HVector u;
          u.resize(m);
          u.dense[ps[i]] = 1.0;
          u.nz[u.count++] = ps[i];
          f->btran(u, d);
          double s = 0.0;
          for (Index e = 0; e < u.count; ++e) s += u.dense[u.nz[e]] * u.dense[u.nz[e]];
          if (!CHECK(std::memcmp(&s, &w[i], sizeof s) == 0)) where(op, "btran_unit_weights weight");
          if (i == k - 1 && !CHECK(identical(u, last, true))) where(op, "btran_unit_weights last");
        }
        weights += k;
      }
      if (op % 10 == 5 && trial % 3 == 0) {
        // Unit btrans on four threads at once (this one, which may build and use the forests, and three others)
        // against od's, one after the other.
        std::vector<HVector> got(4 * 8), want(4 * 8);
        std::vector<Index> rows(got.size());
        for (size_t k = 0; k < got.size(); ++k) {
          rows[k] = static_cast<Index>(rng() % m);
          want[k].resize(m);
          want[k].dense[rows[k]] = 1.0;
          want[k].nz[want[k].count++] = rows[k];
          got[k] = want[k];
          od.btran(want[k], dens[k % 3]);
        }
        auto work = [&](int t) {
          for (int k = t; k < static_cast<int>(got.size()); k += 4) nw.btran(got[k], dens[k % 3]);
        };
        std::vector<std::thread> pool;
        for (int t = 1; t < 4; ++t) pool.emplace_back(work, t);
        work(0);
        for (std::thread& t : pool) t.join();
        for (size_t k = 0; k < got.size(); ++k)
          if (!CHECK(identical(got[k], want[k], true))) where(op, "btran on four threads");
        ++threaded;
      }
      const int kind = static_cast<int>(rng() % 4);
      if (kind <= 1) {
        // Replace a column by a short one, at one of its larger entries.
        HVector h1;
        h1.resize(m);
        Col a;
        for (int k = 0; k < 1 + static_cast<int>(rng() % 4); ++k) {
          const Index r = static_cast<Index>(rng() % m);
          const double v = static_cast<double>(static_cast<int>(rng() % 7) - 3);
          if (v == 0.0 || h1.dense[r] != 0.0) continue;
          h1.dense[r] = v;
          h1.nz[h1.count++] = r;
          a.push_back({r, v});
        }
        if (rng() % 3 == 0 || a.empty()) {
          for (Index i = 0; i < h1.count; ++i) h1.dense[h1.nz[i]] = 0.0;
          const Index r = static_cast<Index>(rng() % m);
          h1.count = 0;
          h1.dense[r] = 1.0;
          h1.nz[h1.count++] = r;
          a = {{r, 1.0}};
        }
        HVector h2 = h1;
        nw.ftran(h1);
        od.ftran(h2);
        if (!CHECK(identical(h1, h2, true))) where(op, "ftran of the entering column");
        Index p = static_cast<Index>(rng() % m);
        double amax = 0.0;
        Index pmax = 0;
        for (Index i = 0; i < m; ++i)
          if (std::abs(h1.dense[i]) > amax) amax = std::abs(h1.dense[i]), pmax = i;
        if (std::abs(h1.dense[p]) < std::max(0.1 * amax, 1e-3)) p = pmax;
        if (std::abs(h1.dense[p]) < 1e-3) continue;
        nw.update(p, h1);
        od.update(p, h2);
        cols[p] = a;
        ++updates;
        CHECK_EQ(nw.wants_refactor(), od.wants_refactor());
        if (nw.wants_refactor()) break;
      } else if (kind == 2) {
        // Add 1-4 rows with basic logicals: B' = [B 0; C I]; the weights the same bits.
        const Index k = 1 + static_cast<Index>(rng() % 4);
        std::vector<Index> start{0}, pos;
        std::vector<double> val;
        for (Index r = 0; r < k; ++r) {
          std::vector<char> used(m, 0);
          const int len = 1 + static_cast<int>(rng() % (rng() % 4 == 0 ? 30 : 6));
          for (int e = 0; e < len; ++e) {
            const Index p = static_cast<Index>(rng() % m);
            if (used[p]) continue;
            used[p] = 1;
            pos.push_back(p);
            val.push_back(static_cast<double>(static_cast<int>(rng() % 11) - 5) + ((rng() % 3) ? 0.0 : 0.5));
          }
          start.push_back(static_cast<Index>(pos.size()));
        }
        std::vector<double> w1(k, -1.0), w2(k, -1.0);
        const bool ok1 = nw.add_rows(k, start.data(), pos.data(), val.data(), w1.data());
        const bool ok2 = od.add_rows(k, start.data(), pos.data(), val.data(), w2.data());
        CHECK_EQ(ok1, ok2);
        if (!ok1) continue;
        if (!CHECK(std::memcmp(w1.data(), w2.data(), w1.size() * sizeof(double)) == 0)) where(op, "add_rows weights");
        for (Index r = 0; r < k; ++r) {
          for (Index q = start[r]; q < start[r + 1]; ++q)
            if (val[q] != 0.0) cols[pos[q]].push_back({m + r, val[q]});
          cols.push_back({{m + r, 1.0}});
        }
        added += static_cast<int>(k);
      } else {
        // Remove 1-3 rows whose column is a unit column.
        std::vector<Index> cand;
        for (Index p = 0; p < m; ++p)
          if (cols[p].size() == 1) cand.push_back(p);
        if (cand.empty() || m < 4) continue;
        std::vector<Index> rows, positions;
        std::vector<char> row_used(m, 0);
        for (int t = 0; t < 1 + static_cast<int>(rng() % 3); ++t) {
          const Index p = cand[rng() % cand.size()];
          const Index r = cols[p][0].first;
          bool dup = row_used[r] != 0;
          for (Index q : positions) dup = dup || q == p;
          if (dup) continue;
          row_used[r] = 1;
          rows.push_back(r);
          positions.push_back(p);
        }
        const bool ok1 = nw.remove_rows(rows, positions), ok2 = od.remove_rows(rows, positions);
        CHECK_EQ(ok1, ok2);
        if (!ok1) continue;
        std::vector<Index> rmap(m, 0);
        std::vector<char> pdel(m, 0);
        for (Index r : rows) rmap[r] = -1;
        for (Index p : positions) pdel[p] = 1;
        for (Index i = 0, c = 0; i < m; ++i)
          if (rmap[i] >= 0) rmap[i] = c++;
        std::vector<Col> nc;
        for (Index p = 0; p < m; ++p) {
          if (pdel[p]) continue;
          Col c;
          for (auto [r, v] : cols[p])
            if (rmap[r] >= 0) c.push_back({rmap[r], v});
          nc.push_back(c);
        }
        cols.swap(nc);
        removed += static_cast<int>(rows.size());
      }
    }
    decided += nw.reach_forest_decisions();
    CHECK_EQ(od.reach_forest_decisions(), 0LL);
  }
  const long long reached = LuFactor::reached_steps_solves() - reached0;
  std::fprintf(stderr,
               "  reach forests: %lld searches decided, %lld btrans through the reached steps, %lld solves compared, "
               "%d updates, %d rows added, %d removed, %d threaded rounds, %lld joint unit weights\n",
               decided, reached, compared, updates, added, removed, threaded, weights);
  CHECK(weights > 1000);
  CHECK(decided > 100);
  CHECK(reached > 100);
  CHECK(updates > 200);
  CHECK(added > 100);
  CHECK(removed > 50);
}

TEST(lu_ft_row_eta_from_btran) {
  // MILP_LU_ETA_BTRAN (eta_from_btran) in the dual simplex's order: the unit btran of the leaving position with
  // keep_row_eta, the ftran of the entering column, the update of that position. Three copies of each factor:
  // without the switch, passing keep_row_eta changes nothing (bit for bit against a factor never asked to keep);
  // with it the updates take their row etas from the btran and the solves agree with the solving factor to
  // rounding. A kept vector is not used by the update of another position or after a refactorization.
  // The btran keeps by the reach's list (hyper-sparse) or by the bitmap's record (no list, a unit vector on a long
  // enough factor); after the dense loops nothing is kept and the update solves.
  std::mt19937 rng(41);
  long long from_btran = 0, kept_by[3] = {};
  int updates = 0, other_position = 0, refactored_between = 0, trials_ft_dense = 0, etas_compared = 0;
  double worst = 0.0, worst_res = 0.0, worst_eta = 0.0;
  for (int trial = 0; trial < 80; ++trial) {
    const Index m = 30 + static_cast<Index>(rng() % (trial % 3 != 2 ? 600 : 250));
    std::vector<Col> cols = random_basis(rng, m, trial % 4 == 1);
    const uint64_t fp = fingerprint(cols);
    const int mode = trial % 3;  // hyper_mode: 0 the solves choose, 1 dense loops (and the bitmap), 2 hyper-sparse
    const bool ft_dense = trial % 5 == 3;
    trials_ft_dense += ft_dense;
    LuFactor ref, off, on;
    auto tally = [&] {
      from_btran += on.eta_btran_count();
      for (int k = 0; k < 3; ++k) kept_by[k] += on.eta_btran_kept(k);
    };
    auto refactor = [&] {
      tally();
      LuFactor fresh;
      fresh.ft_dense = ft_dense;
      fresh.hyper_mode = mode;
      factorize(fresh, cols);
      ref = off = on = fresh;
      ref.eta_from_btran = off.eta_from_btran = false;
      on.eta_from_btran = true;
    };
    refactor();
    auto where = [&](int u, const char* what) {
      std::fprintf(stderr, "  (trial %d, m %d, instance %016llx, update %d, %s)\n", trial, static_cast<int>(m),
                   static_cast<unsigned long long>(fp), u, what);
    };
    // Largest difference of on's solve from ref's, relative to the larger of 1 and ref's largest entry.
    auto rel = [&](const HVector& a, const HVector& b) {
      double mx = 1.0, e = 0.0;
      for (Index i = 0; i < m; ++i) {
        mx = std::max(mx, std::abs(a.dense[i]));
        e = std::max(e, std::abs(a.dense[i] - b.dense[i]));
      }
      return e / mx;
    };
    for (int u = 0; u < 60; ++u) {
      // The entering column and the positions where it is a usable pivot (a probe ftran without the spike, on
      // all three copies to keep them in step).
      Col a;
      for (int k = 0; k < 1 + static_cast<int>(rng() % 4); ++k)
        a.push_back({static_cast<Index>(rng() % m), static_cast<double>(static_cast<int>(rng() % 7) - 3)});
      HVector h0;
      h0.resize(m);
      for (auto [r, v] : a) {
        if (h0.dense[r] == 0.0) h0.nz[h0.count++] = r;
        h0.dense[r] += v;
      }
      HVector h1 = h0, h2 = h0;
      std::vector<Index> pivots;
      {
        HVector t0 = h0, t1 = h0, t2 = h0;
        ref.ftran(t0, -1.0, false);
        off.ftran(t1, -1.0, false);
        on.ftran(t2, -1.0, false);
        double amax = 0.0;
        for (Index i = 0; i < m; ++i) amax = std::max(amax, std::abs(t0.dense[i]));
        for (Index i = 0; i < m; ++i)
          if (std::abs(t0.dense[i]) >= std::max(0.1 * amax, 1e-3)) pivots.push_back(i);
      }
      if (pivots.empty()) continue;
      const Index p = pivots[rng() % pivots.size()];
      HVector r0;
      r0.resize(m);
      r0.dense[p] = 1.0;
      r0.nz[r0.count++] = p;
      HVector r1 = r0, r2 = r0;
      ref.btran(r0);
      off.btran(r1, -1.0, true);
      on.btran(r2, -1.0, true);
      if (!CHECK(identical(r0, r1, true))) where(u, "btran, switch off");
      worst = std::max(worst, rel(r0, r2));
      // One in eight: the update replaces another position; one in ten: a refactorization comes between.
      const int kind = static_cast<int>(rng() % 40);
      const bool other = kind < 5 && pivots.size() > 1, refac = kind >= 36;
      Index q = p;
      while (other && q == p) q = pivots[rng() % pivots.size()];
      if (refac) {
        refactor();
        ++refactored_between;
      }
      ref.ftran(h0);
      off.ftran(h1);
      on.ftran(h2);
      if (!CHECK(identical(h0, h1, true))) where(u, "ftran, switch off");
      worst = std::max(worst, rel(h0, h2));
      double amax = 0.0;
      for (Index i = 0; i < m; ++i) amax = std::max(amax, std::abs(h0.dense[i]));
      if (std::abs(h0.dense[q]) < std::max(0.1 * amax, 1e-3) || std::abs(h2.dense[q]) < std::max(0.1 * amax, 1e-3))
        continue;
      const long long used = on.eta_btran_count();
      const Index etas_ref = ref.num_row_etas(), etas_on = on.num_row_etas();
      ref.update(q, h0);
      off.update(q, h1);
      on.update(q, h2);
      ++updates;
      CHECK_EQ(off.eta_btran_count(), 0LL);
      if (other || refac) {
        if (!CHECK_EQ(on.eta_btran_count(), used)) where(u, other ? "kept vector used for another position"
                                                                  : "kept vector used after a refactorization");
        other_position += other;
      } else {
        CHECK(on.eta_btran_count() <= used + 1);
      }
      // This update's row eta (from the btran or solved) against the solving factor's.
      if (ref.num_row_etas() == etas_ref + 1 && on.num_row_etas() == etas_on + 1) {
        bool dup = false;
        const double d = row_eta_difference(ref, on, &dup);
        ++etas_compared;
        worst_eta = std::max(worst_eta, d);
        if (!CHECK(!dup && d <= 1e-8)) where(u, dup ? "a row twice in the row eta" : "row eta differs");
      }
      Col ac;
      for (Index r = 0; r < m; ++r) {
        double v = 0.0;
        for (auto [rr, vv] : a)
          if (rr == r) v += vv;
        if (v != 0.0) ac.push_back({r, v});
      }
      cols[q] = ac;
      CHECK_EQ(off.wants_refactor(), ref.wants_refactor());
      if (ref.wants_refactor() || on.wants_refactor()) refactor();
    }
    tally();
    // Solves of the updated factors: off bit for bit as ref, on to rounding; on's residual against the basis.
    for (int s = 0; s < 3; ++s) {
      const int nnz = s == 2 ? static_cast<int>(m / 3) : 1 + static_cast<int>(rng() % 4);
      HVector f0 = sparse_rhs(rng, m, nnz), b0 = sparse_rhs(rng, m, nnz);
      const HVector rhs = f0;
      HVector f1 = f0, f2 = f0, b1 = b0, b2 = b0;
      ref.ftran(f0);
      off.ftran(f1);
      on.ftran(f2);
      ref.btran(b0);
      off.btran(b1);
      on.btran(b2);
      if (!CHECK(identical(f0, f1, true) && identical(b0, b1, true))) where(60, "solves, switch off");
      worst = std::max({worst, rel(f0, f2), rel(b0, b2)});
      std::vector<double> bx(m, 0.0);
      for (Index c = 0; c < m; ++c)
        for (auto [r, v] : cols[c]) bx[r] += v * f2.dense[c];
      double res = 0.0, scale = 1.0;
      for (Index i = 0; i < m; ++i) {
        res = std::max(res, std::abs(bx[i] - rhs.dense[i]));
        scale = std::max(scale, std::abs(rhs.dense[i]));
      }
      worst_res = std::max(worst_res, res / scale);
      if (!CHECK(res <= 1e-7 * scale)) where(60, "residual, switch on");
    }
  }
  std::fprintf(stderr,
               "  row etas from the btran: %lld of %d updates (%d of another position, %d after a refactorization), "
               "largest difference from the solving factor %.3g, largest residual %.3g; row etas compared %d, largest "
               "difference %.3g; unit btrans kept by the reach %lld, by the bitmap %lld, not kept (dense loops) %lld\n",
               from_btran, updates, other_position, refactored_between, worst, worst_res, etas_compared, worst_eta,
               kept_by[1], kept_by[2], kept_by[0]);
  CHECK(trials_ft_dense > 10);
  CHECK(updates > 1500);
  CHECK(etas_compared > 1500);
  CHECK(from_btran > 1000);
  CHECK(kept_by[1] > 300);
  CHECK(kept_by[2] > 150);
  CHECK(kept_by[0] > 100);
  CHECK(other_position > 100);
  CHECK(refactored_between > 50);
  if (!CHECK(worst <= 1e-8)) std::fprintf(stderr, "  worst relative difference %.3g\n", worst);
}

TEST(lu_ft_row_eta_from_btran_dense_block) {
  // MILP_LU_ETA_BTRAN with ft_dense (MILP_LU_FT_DENSE): positions of the dense kernel block leave, and leave again
  // after their update. Their old block step is then dead (pivot 1, its row and column cleared) and passes the unit
  // row's value through; the row belongs to the Forrest-Tomlin step that replaced it, so the kept vector must list
  // it once (T-0257's review: the bitmap's record listed it twice, the eta then held the entry twice). Every
  // update's row eta against the solving factor's, entry by entry, and the solves of the updated factors.
  std::mt19937 rng(57);
  long long dead_dense = 0, from_btran = 0, bitmap = 0, reach = 0;
  int with_block = 0, compared = 0, leave_again = 0;
  double worst = 0.0, worst_solve = 0.0;
  for (int trial = 0; trial < 40; ++trial) {
    const Index m = 400 + static_cast<Index>(rng() % 400);
    // Nonsingular by construction: k columns that are 70% dense in k rows (the dense kernel block), the others upper
    // triangular outside the block's rows (a diagonal and one or two entries in earlier rows, none of the block),
    // so the triangular phase takes them as column singletons, steps with U rows before the block: unit btrans of
    // their positions take the bitmap. Half of the block's columns also have an entry in an earlier row outside the
    // block: the U rows of those steps reach the block.
    const Index k = 60 + static_cast<Index>(rng() % 40), r0 = 100 + static_cast<Index>(rng() % (m - k - 100));
    auto outside = [&](Index below) {  // a row before `below` outside the block's rows, or -1
      for (int tries = 0; tries < 4 && below > 0; ++tries) {
        const Index r = static_cast<Index>(rng() % below);
        if (r < r0 || r >= r0 + k) return r;
      }
      return Index{-1};
    };
    std::vector<Col> cols(m);
    for (Index c = 0; c < m; ++c) {
      if (c >= r0 && c < r0 + k) {
        for (Index i = 0; i < k; ++i) {
          if (i == c - r0) cols[c].push_back({c, 9.0 + static_cast<double>(rng() % 7)});
          else if (rng() % 10 < 7) cols[c].push_back({r0 + i, 0.5 + static_cast<double>(rng() % 100) / 37.0});
        }
        const Index r = rng() % 2 ? outside(r0) : Index{-1};
        if (r >= 0) cols[c].push_back({r, static_cast<double>(static_cast<int>(rng() % 5) - 2) + 0.5});
        continue;
      }
      cols[c].push_back({c, 2.0 + static_cast<double>(rng() % 5)});
      Index last = -1;
      for (int e = 1 + static_cast<int>(rng() % 2); e > 0; --e) {
        const Index r = outside(c);
        if (r >= 0 && r != last) cols[c].push_back({r, static_cast<double>(static_cast<int>(rng() % 5) - 2) + 0.25});
        last = r;
      }
    }
    const int mode = trial % 4 == 3 ? 0 : 1;  // hyper_mode: 1 the dense loops (the bitmap for unit vectors), 0 auto
    LuFactor ref, on;
    std::vector<Index> block, again;  // the block's positions; those replaced since the last refactorization
    auto refactor = [&] {
      from_btran += on.eta_btran_count();
      reach += on.eta_btran_kept(1);
      bitmap += on.eta_btran_kept(2);
      dead_dense += on.eta_btran_dead_dense();
      LuFactor fresh;
      fresh.ft_dense = true;
      fresh.hyper_mode = mode;
      std::vector<Col> copy = cols;
      factorize(fresh, copy);
      ref = on = fresh;
      ref.eta_from_btran = false;
      on.eta_from_btran = true;
      block.clear();
      again.clear();
      if (fresh.dense_dim() > 0)
        for (Index p = 0; p < m; ++p)
          if (cols[p].size() >= 30) block.push_back(p);
    };
    refactor();
    if (block.empty()) continue;
    ++with_block;
    for (int u = 0; u < 80 && !block.empty(); ++u) {
      Col a;
      const Index base = cols[block[0]][0].first;
      for (int k = 0; k < 1 + static_cast<int>(rng() % 5); ++k) {
        const Index r = (rng() % 2) ? std::min<Index>(m - 1, base + static_cast<Index>(rng() % 50))
                                    : static_cast<Index>(rng() % m);
        a.push_back({r, static_cast<double>(static_cast<int>(rng() % 7) - 3) + 0.5});
      }
      HVector h0;
      h0.resize(m);
      for (auto [r, v] : a) {
        if (h0.dense[r] == 0.0) h0.nz[h0.count++] = r;
        h0.dense[r] += v;
      }
      HVector h1 = h0;
      double amax = 0.0;
      {
        HVector t0 = h0, t1 = h0;
        ref.ftran(t0, -1.0, false);
        on.ftran(t1, -1.0, false);
        for (Index i = 0; i < m; ++i) amax = std::max(amax, std::abs(t0.dense[i]));
        // The leaving position, among the usable pivots: one replaced before (its old block step is dead), one of
        // the block (makes dead steps), or another (an ordinary step: its unit btran may reach the block's rows,
        // dead ones included, through the bitmap).
        std::vector<Index> usable[3];  // replaced before, the block, other
        for (Index c = 0; c < m; ++c) {
          if (std::abs(t0.dense[c]) < std::max(0.1 * amax, 1e-3) || std::abs(t1.dense[c]) < std::max(0.1 * amax, 1e-3))
            continue;
          const bool replaced = std::find(again.begin(), again.end(), c) != again.end();
          usable[replaced ? 0 : std::find(block.begin(), block.end(), c) != block.end() ? 1 : 2].push_back(c);
        }
        const int pick = static_cast<int>(rng() % 6);
        int want = pick < 1 ? 0 : pick < 3 ? 1 : 2;
        for (int t = 0; t < 3 && usable[want].empty(); ++t) want = (want + 1) % 3;
        if (usable[want].empty()) continue;
        const Index p = usable[want][rng() % usable[want].size()];
        leave_again += std::find(again.begin(), again.end(), p) != again.end();
        // The dual loop's order: the unit btran of the leaving position (kept), the entering column's ftran, the update.
        HVector r0;
        r0.resize(m);
        r0.dense[p] = 1.0;
        r0.nz[r0.count++] = p;
        HVector r1 = r0;
        ref.btran(r0);
        on.btran(r1, -1.0, true);
        ref.ftran(h0);
        on.ftran(h1);
        const Index etas_ref = ref.num_row_etas(), etas_on = on.num_row_etas();
        ref.update(p, h0);
        on.update(p, h1);
        CHECK(!ref.product_form());
        CHECK(!on.product_form());
        if (ref.num_row_etas() == etas_ref + 1 && on.num_row_etas() == etas_on + 1) {
          bool dup = false;
          const double d = row_eta_difference(ref, on, &dup);
          ++compared;
          worst = std::max(worst, d);
          if (!CHECK(!dup && d <= 1e-8))
            std::fprintf(stderr, "  (trial %d, m %d, update %d, position %d: %s, difference %.3g)\n", trial,
                         static_cast<int>(m), u, static_cast<int>(p), dup ? "a row twice" : "differs", d);
        }
        if (std::find(block.begin(), block.end(), p) != block.end() &&
            std::find(again.begin(), again.end(), p) == again.end())
          again.push_back(p);
        Col ac;
        for (Index r = 0; r < m; ++r) {
          double v = 0.0;
          for (auto [rr, vv] : a)
            if (rr == r) v += vv;
          if (v != 0.0) ac.push_back({r, v});
        }
        cols[p] = ac;
        if (ref.wants_refactor() || on.wants_refactor()) refactor();
      }
    }
    // Solves of the updated factors agree to rounding.
    for (int s = 0; s < 3 && !block.empty(); ++s) {
      const int nnz = s == 2 ? static_cast<int>(m / 3) : 1 + static_cast<int>(rng() % 4);
      HVector f0 = sparse_rhs(rng, m, nnz), b0 = sparse_rhs(rng, m, nnz);
      HVector f1 = f0, b1 = b0;
      ref.ftran(f0);
      on.ftran(f1);
      ref.btran(b0);
      on.btran(b1);
      double mx = 1.0, e = 0.0;
      for (Index i = 0; i < m; ++i) {
        mx = std::max({mx, std::abs(f0.dense[i]), std::abs(b0.dense[i])});
        e = std::max({e, std::abs(f0.dense[i] - f1.dense[i]), std::abs(b0.dense[i] - b1.dense[i])});
      }
      worst_solve = std::max(worst_solve, e / mx);
    }
    from_btran += on.eta_btran_count();
    reach += on.eta_btran_kept(1);
    bitmap += on.eta_btran_kept(2);
    dead_dense += on.eta_btran_dead_dense();
  }
  std::fprintf(stderr,
               "  %d trials with a dense block: %d row etas compared (%lld from the btran; leaving again %d), largest "
               "difference %.3g, solves %.3g; unit btrans kept by the reach %lld, by the bitmap %lld; dead block "
               "steps passed through %lld\n",
               with_block, compared, from_btran, leave_again, worst, worst_solve, reach, bitmap, dead_dense);
  CHECK(with_block > 20);
  CHECK(compared > 1000);
  CHECK(from_btran > 500);
  CHECK(bitmap > 200);
  CHECK(dead_dense > 100);
  if (!CHECK(worst_solve <= 1e-8)) std::fprintf(stderr, "  worst solve difference %.3g\n", worst_solve);
}

// storage_limit (T-1157): a bound that the elimination's storage stays under changes nothing, one byte less than it needs
// gives the factorization up, and what it needs does not depend on the thread's buffers.
TEST(lu_storage_limit) {
  std::mt19937 rng(1157);
  int with_kernel = 0;
  long long largest = 0;
  for (int t = 0; t < 40; ++t) {
    const Index m = 100 + static_cast<Index>(rng() % 500);
    std::vector<Col> cols = random_basis(rng, m, t % 3 != 0);
    LuFactor ref, lu;
    factorize(ref, cols);  // replaces the dependent columns
    factorize(ref, cols);
    CHECK(!ref.aborted() && ref.storage_peak() == 0);
    lu.storage_limit = 1LL << 40;
    factorize(lu, cols);
    CHECK(!lu.aborted() && !lu.over_storage());
    const long long need = lu.storage_peak();
    if (need == 0) continue;  // no kernel: triangular
    ++with_kernel;
    largest = std::max(largest, need);
    const HVector rhs = sparse_rhs(rng, m, 5);
    const auto same_as_ref = [&](const LuFactor& f) {
      HVector a = rhs, b = rhs;
      ref.ftran(a);
      f.ftran(b);
      HVector c = rhs, d = rhs;
      ref.btran(c);
      f.btran(d);
      return f.factor_nnz() == ref.factor_nnz() && a.dense == b.dense && c.dense == d.dense;
    };
    CHECK(same_as_ref(lu));
    const auto at_the_bound = [&] {
      LuFactor f;
      f.storage_limit = need;
      factorize(f, cols);
      CHECK(!f.aborted() && f.storage_peak() == need && same_as_ref(f));
      f.storage_limit = need - 1;
      factorize(f, cols);
      CHECK(f.aborted() && f.over_storage());
      f.storage_limit = 0;  // the same object without a bound again
      factorize(f, cols);
      CHECK(!f.aborted() && !f.over_storage() && f.storage_peak() == 0 && same_as_ref(f));
    };
    at_the_bound();
    std::thread(at_the_bound).join();  // buffers that start empty
  }
  std::fprintf(stderr, "  %d of 40 bases with a kernel, largest storage %lld bytes\n", with_kernel, largest);
  CHECK(with_kernel >= 20);
  CHECK(largest > 100000);
}
