// Tests for the dual simplex: warm starts, bound changes, row addition/removal.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

#include "milp/lp/simplex.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct RandomLp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
};

// Bounded, feasible-ish random LP (all columns boxed so it is never unbounded).
RandomLp random_lp(std::mt19937& rng, Index m, Index n) {
  RandomLp lp;
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index j = 0; j < n; ++j)
    for (Index i = 0; i < m; ++i)
      if (rng() % 100 < 30) J.push_back(j), I.push_back(i), V.push_back(static_cast<int>(rng() % 21) - 10);
  lp.A = SparseMatrix::from_triplets(n, m, J, I, V);
  for (Index j = 0; j < n; ++j) {
    lp.c.push_back(static_cast<int>(rng() % 21) - 10);
    lp.cl.push_back(-static_cast<double>(rng() % 5));
    lp.cu.push_back(static_cast<double>(rng() % 5));
  }
  for (Index i = 0; i < m; ++i) {
    lp.rl.push_back(-static_cast<double>(rng() % 30));
    lp.ru.push_back(static_cast<double>(rng() % 30));
  }
  return lp;
}

LpStatus cold_solve(const RandomLp& lp, double* obj) {
  DualSimplex s;
  s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
  LpStatus st = s.solve(LpOptions{});
  *obj = s.objective();
  return st;
}

}  // namespace

TEST(lp_warm_start_after_bound_changes) {
  std::mt19937 rng(3);
  for (int t = 0; t < 200; ++t) {
    RandomLp lp = random_lp(rng, 1 + rng() % 20, 1 + rng() % 30);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    // Tighten a few bounds and resolve warm; compare with a cold solve.
    for (int k = 0; k < 3; ++k) {
      Index j = rng() % lp.c.size();
      double v = s.x()[j];
      if (rng() % 2) lp.cu[j] = std::max(lp.cl[j], std::floor(v));
      else lp.cl[j] = std::min(lp.cu[j], std::ceil(v));
      s.set_col_bounds(j, lp.cl[j], lp.cu[j]);
    }
    LpStatus warm = s.solve(LpOptions{});
    double cold_obj;
    LpStatus cold = cold_solve(lp, &cold_obj);
    CHECK(warm == cold);
    if (warm == LpStatus::Optimal && cold == LpStatus::Optimal) CHECK_NEAR(s.objective(), cold_obj, 1e-6);
  }
}

TEST(lp_add_and_remove_rows) {
  std::mt19937 rng(5);
  for (int t = 0; t < 200; ++t) {
    const Index m = 1 + rng() % 15, n = 1 + rng() % 25;
    RandomLp lp = random_lp(rng, m, n);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    // Add two random rows (as a "cut"), compare with cold solve of the extended LP.
    std::vector<Index> start{0}, idx;
    std::vector<double> val, lb, ub;
    std::vector<Index> J(lp.A.index.size()), I;
    for (Index j = 0; j < n; ++j)
      for (Index p = lp.A.begin(j); p < lp.A.end(j); ++p) J[p] = j;
    I = lp.A.index;
    std::vector<double> V = lp.A.value;
    for (int r = 0; r < 2; ++r) {
      for (Index j = 0; j < n; ++j) {
        if (rng() % 3) continue;
        double a = static_cast<int>(rng() % 11) - 5;
        if (a == 0) continue;
        idx.push_back(j), val.push_back(a);
        J.push_back(j), I.push_back(m + r), V.push_back(a);
      }
      start.push_back(static_cast<Index>(idx.size()));
      double act = 0;
      for (Index k = start[r]; k < start[r + 1]; ++k) act += val[k] * s.x()[idx[k]];
      lb.push_back(-kInf);
      ub.push_back(std::floor(act) - 1.0);  // cuts off the current point
      lp.rl.push_back(lb.back());
      lp.ru.push_back(ub.back());
    }
    s.add_rows(2, start, idx, val, lb, ub);
    LpStatus warm = s.solve(LpOptions{});
    RandomLp ext = lp;
    ext.A = SparseMatrix::from_triplets(n, m + 2, J, I, V);
    double cold_obj;
    LpStatus cold = cold_solve(ext, &cold_obj);
    CHECK(warm == cold);
    if (warm != LpStatus::Optimal || cold != LpStatus::Optimal) continue;
    CHECK_NEAR(s.objective(), cold_obj, 1e-6);
    // Remove basic (slack) rows and resolve: objective must not increase.
    std::vector<Index> slack;
    for (Index i = 0; i < m + 2; ++i)
      if (s.row_is_basic(i)) slack.push_back(i);
    const double before = s.objective();
    s.remove_rows(slack);
    CHECK(s.num_rows() == m + 2 - static_cast<Index>(slack.size()));
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    CHECK_NEAR(s.objective(), before, 1e-6);
  }
}

// Steepest-edge weights carried with a basis (basic_weights / set_basic_weights): the weights the dual
// simplex maintains by updates equal the ones recomputed for the same basis, installing them does not
// change the results of later solves, also with rows added after the basis was taken, and a count that
// does not fit the basis is refused.
TEST(lp_basic_weights_carry) {
  std::mt19937 rng(11);
  int carried = 0;
  for (int t = 0; t < 300; ++t) {
    const Index m = 2 + rng() % 20, n = 2 + rng() % 30;
    RandomLp lp = random_lp(rng, m, n);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    if (s.solve(LpOptions{}) != LpStatus::Optimal) continue;
    const Basis b = s.get_basis();
    std::vector<float> w, exact;
    if (!s.basic_weights(n + m, w)) continue;  // e.g. after a primal cleanup
    ++carried;
    CHECK_EQ(static_cast<Index>(w.size()), m);
    // Recomputed for the same basis (set_basis asks for exact weights at the next solve).
    DualSimplex e = s;
    e.set_basis(b);
    REQUIRE(e.solve(LpOptions{}) == LpStatus::Optimal);
    REQUIRE(e.basic_weights(n + m, exact));
    REQUIRE(exact.size() == w.size());
    for (size_t k = 0; k < w.size(); ++k) CHECK(std::abs(w[k] - exact[k]) <= 1e-3 * std::max(1.0f, exact[k]));
    // A wrong count is refused; so is a call that does not follow set_basis.
    DualSimplex r = s;
    CHECK(!r.set_basic_weights(n + m, w.data(), static_cast<Index>(w.size())));
    r.set_basis(b);
    CHECK(!r.set_basic_weights(n + m, w.data(), static_cast<Index>(w.size()) - 1));
    // Installed weights, then bound changes: same result as a cold solve.
    DualSimplex u = s;
    u.set_basis(b);
    CHECK(u.set_basic_weights(n + m, w.data(), static_cast<Index>(w.size())));
    RandomLp mod = lp;
    for (int k = 0; k < 3; ++k) {
      const Index j = rng() % n;
      const double v = s.x()[j];
      if (rng() % 2) mod.cu[j] = std::max(mod.cl[j], std::floor(v));
      else mod.cl[j] = std::min(mod.cu[j], std::ceil(v));
      u.set_col_bounds(j, mod.cl[j], mod.cu[j]);
    }
    const LpStatus warm = u.solve(LpOptions{});
    double cold_obj;
    const LpStatus cold = cold_solve(mod, &cold_obj);
    CHECK(warm == cold);
    if (warm == LpStatus::Optimal && cold == LpStatus::Optimal) CHECK_NEAR(u.objective(), cold_obj, 1e-6);
    // Rows added since (basic logicals, not covered by the weights): accepted, same result as a cold solve.
    DualSimplex x = s;
    std::vector<Index> start{0}, idx, J(lp.A.index.size()), I = lp.A.index;
    std::vector<double> val, rlb, rub, V = lp.A.value;
    for (Index j = 0; j < n; ++j)
      for (Index q = lp.A.begin(j); q < lp.A.end(j); ++q) J[q] = j;
    RandomLp ext = lp;
    for (int rr = 0; rr < 2; ++rr) {
      for (Index j = 0; j < n; ++j) {
        if (rng() % 3) continue;
        const double a = static_cast<int>(rng() % 11) - 5;
        if (a == 0) continue;
        idx.push_back(j), val.push_back(a);
        J.push_back(j), I.push_back(m + rr), V.push_back(a);
      }
      start.push_back(static_cast<Index>(idx.size()));
      double act = 0;
      for (Index k = start[rr]; k < start[rr + 1]; ++k) act += val[k] * s.x()[idx[k]];
      rlb.push_back(-kInf);
      rub.push_back(std::floor(act) - 1.0);
      ext.rl.push_back(rlb.back());
      ext.ru.push_back(rub.back());
    }
    x.add_rows(2, start, idx, val, rlb, rub);
    Basis bx = b;
    bx.status.resize(static_cast<size_t>(n + m + 2), VarStatus::Basic);
    x.set_basis(bx);
    CHECK(x.set_basic_weights(n + m, w.data(), static_cast<Index>(w.size())));
    const LpStatus xs = x.solve(LpOptions{});
    ext.A = SparseMatrix::from_triplets(n, m + 2, J, I, V);
    const LpStatus xc = cold_solve(ext, &cold_obj);
    CHECK(xs == xc);
    if (xs == LpStatus::Optimal && xc == LpStatus::Optimal) CHECK_NEAR(x.objective(), cold_obj, 1e-6);
  }
  CHECK(carried > 100);
}

// Weights of basic logicals carried by row (row_weights / set_row_weights, MILP_POOLROW_W): the weight of a cut
// row's basic logical depends only on the rows with nonbasic logicals and the basic structurals, so the one read
// from an LP is exact for the same basis in an LP with other basic-logical rows added or removed; only rows whose
// weight is pending take one; rows added since the last solve report none; any positive weights leave the results
// of later solves as a cold solve's.
TEST(lp_row_weights_carry) {
  std::mt19937 rng(17);
  int compared = 0, installed = 0;
  // count random rows over n columns: tight (at the current point minus one) or loose (slack at x).
  auto rows = [&](DualSimplex& s, Index n, int count, bool tight, RandomLp* ext) {
    std::vector<Index> start{0}, idx;
    std::vector<double> val, rlb, rub;
    const Index m0 = s.num_rows();
    for (int r = 0; r < count; ++r) {
      for (Index j = 0; j < n; ++j) {
        if (rng() % 3) continue;
        const double a = static_cast<int>(rng() % 11) - 5;
        if (a == 0) continue;
        idx.push_back(j), val.push_back(a);
      }
      start.push_back(static_cast<Index>(idx.size()));
      double act = 0;
      for (Index k = start[r]; k < start[r + 1]; ++k) act += val[k] * s.x()[idx[k]];
      rlb.push_back(-kInf);
      rub.push_back(tight ? std::floor(act) - 1.0 : act + 1.0 + static_cast<double>(rng() % 5));
    }
    if (ext) {
      std::vector<Index> J, I;
      std::vector<double> V;
      for (Index j = 0; j < n; ++j)
        for (Index q = ext->A.begin(j); q < ext->A.end(j); ++q) J.push_back(j), I.push_back(ext->A.index[q]), V.push_back(ext->A.value[q]);
      for (int r = 0; r < count; ++r)
        for (Index k = start[r]; k < start[r + 1]; ++k) J.push_back(idx[k]), I.push_back(m0 + r), V.push_back(val[k]);
      ext->A = SparseMatrix::from_triplets(n, m0 + count, J, I, V);
      ext->rl.insert(ext->rl.end(), rlb.begin(), rlb.end());
      ext->ru.insert(ext->ru.end(), rub.begin(), rub.end());
    }
    s.add_rows(count, start, idx, val, rlb, rub);
  };
  for (int t = 0; t < 300; ++t) {
    const Index m = 2 + rng() % 15, n = 2 + rng() % 25;
    RandomLp lp = random_lp(rng, m, n);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    if (s.solve(LpOptions{}) != LpStatus::Optimal) continue;
    // Five cuts (two cut off the point, three do not), re-solved: some of their logicals basic, some not.
    const int nc = 5;
    rows(s, n, 2, true, &lp);
    rows(s, n, 3, false, &lp);
    std::vector<float> rw;
    if (s.row_weights(m, rw)) {  // pending until the next solve
      CHECK_EQ(static_cast<int>(rw.size()), nc);
      for (float v : rw) CHECK_EQ(v, 0.0f);
    }
    if (s.solve(LpOptions{}) != LpStatus::Optimal) continue;
    const Basis b = s.get_basis();
    std::vector<float> w;
    if (!s.basic_weights(n + m, w) || !s.row_weights(m, rw)) continue;
    REQUIRE(static_cast<int>(rw.size()) == nc);
    for (int k = 0; k < nc; ++k) CHECK_EQ(rw[k] > 0.0f, s.row_is_basic(m + k));
    // The same basis in an LP without the first basic cut row and with two new slack rows (basic logicals).
    int drop = -1;
    for (int k = 0; k < nc && drop < 0; ++k)
      if (rw[k] > 0.0f) drop = k;
    DualSimplex x = s;
    RandomLp ext = lp;
    Basis bx = b;
    std::vector<float> kept(rw.begin(), rw.end());
    if (drop >= 0) {
      x.remove_rows({m + drop});
      bx.status.erase(bx.status.begin() + n + m + drop);
      kept.erase(kept.begin() + drop);
      std::vector<Index> J, I;
      std::vector<double> V;
      for (Index j = 0; j < n; ++j)
        for (Index q = ext.A.begin(j); q < ext.A.end(j); ++q) {
          const Index i = ext.A.index[q];
          if (i == m + drop) continue;
          J.push_back(j), I.push_back(i > m + drop ? i - 1 : i), V.push_back(ext.A.value[q]);
        }
      ext.A = SparseMatrix::from_triplets(n, m + nc - 1, J, I, V);
      ext.rl.erase(ext.rl.begin() + m + drop);
      ext.ru.erase(ext.ru.begin() + m + drop);
    }
    rows(x, n, 2, false, &ext);
    const Index mx = x.num_rows();
    bx.status.resize(static_cast<size_t>(n + mx), VarStatus::Basic);
    kept.resize(static_cast<size_t>(mx - m), 0.0f);
    DualSimplex y = x;
    // Not after set_basic_weights (all weights are recomputed): refused.
    x.set_basis(bx);
    CHECK_EQ(x.set_row_weights(m, kept.data(), static_cast<Index>(kept.size())), 0);
    x.set_basis(bx);
    REQUIRE(x.set_basic_weights(n + m, w.data(), static_cast<Index>(w.size())));
    const Index pend = x.pending_row_weights();
    const Index got = x.set_row_weights(m, kept.data(), static_cast<Index>(kept.size()));
    Index basic_kept = 0;
    for (float v : kept) basic_kept += v > 0.0f;
    CHECK_EQ(got, basic_kept);
    CHECK_EQ(x.pending_row_weights(), pend - got);
    CHECK_EQ(x.pending_row_weights(), 2);  // the new rows
    installed += got;
    // Against the exact weights of that basis in that LP.
    y.set_basis(bx);
    const long long it0 = y.iterations();
    REQUIRE(y.solve(LpOptions{}) == LpStatus::Optimal);
    std::vector<float> exact, mine;
    if (y.iterations() == it0 && y.row_weights(m, exact) && x.row_weights(m, mine)) {
      REQUIRE(exact.size() == mine.size());
      for (size_t k = 0; k < kept.size(); ++k) {
        if (kept[k] <= 0.0f) continue;
        CHECK(std::abs(mine[k] - exact[k]) <= 1e-3 * std::max(1.0f, exact[k]));
        ++compared;
      }
    }
    // Arbitrary positive weights for the new rows, then bound changes: the result of a cold solve.
    std::vector<float> any(static_cast<size_t>(mx - m), 0.0f);
    for (float& v : any) v = 1.0f + static_cast<float>(rng() % 1000);
    CHECK_EQ(x.set_row_weights(m, any.data(), static_cast<Index>(any.size())), 2);
    CHECK_EQ(x.pending_row_weights(), 0);
    for (int k = 0; k < 2; ++k) {
      const Index j = rng() % n;
      const double v = s.x()[j];
      if (rng() % 2) ext.cu[j] = std::max(ext.cl[j], std::floor(v));
      else ext.cl[j] = std::min(ext.cu[j], std::ceil(v));
      x.set_col_bounds(j, ext.cl[j], ext.cu[j]);
    }
    const LpStatus warm = x.solve(LpOptions{});
    double cold_obj;
    const LpStatus cold = cold_solve(ext, &cold_obj);
    CHECK(warm == cold);
    if (warm == LpStatus::Optimal && cold == LpStatus::Optimal) CHECK_NEAR(x.objective(), cold_obj, 1e-6);
  }
  CHECK(compared > 200);
  CHECK(installed > 200);
}

TEST(lp_tableau_row_consistency) {
  std::mt19937 rng(11);
  for (int t = 0; t < 50; ++t) {
    RandomLp lp = random_lp(rng, 2 + rng() % 10, 2 + rng() % 15);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    const Index N = s.num_cols() + s.num_rows();
    for (Index b : std::vector<Index>(s.basic_vars())) {
      std::vector<double> row;
      REQUIRE(s.tableau_row(b, row));
      // x_b + sum_{nonbasic} row_j x_j = 0 (since [A I] x = 0).
      double v = s.var_value(b);
      for (Index j = 0; j < N; ++j)
        if (s.status(j) != VarStatus::Basic) v += row[j] * s.var_value(j);
      CHECK_NEAR(v, 0.0, 1e-7);
      CHECK_NEAR(row[b], 1.0, 1e-9);
    }
  }
}

TEST(lp_tableau_row_sparse_matches_dense) {
  std::mt19937 rng(12);
  for (int t = 0; t < 50; ++t) {
    RandomLp lp = random_lp(rng, 2 + rng() % 12, 2 + rng() % 20);
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    const Index N = s.num_cols() + s.num_rows();
    std::vector<double> sparse(N, 0.0);
    std::vector<Index> nz;
    for (Index b : std::vector<Index>(s.basic_vars())) {
      std::vector<double> dense;
      REQUIRE(s.tableau_row(b, dense));
      for (Index j : nz) sparse[j] = 0.0;
      REQUIRE(s.tableau_row(b, sparse, nz));
      CHECK(s.tableau_row_work() >= static_cast<long long>(nz.size()));  // at least the listed entries
      for (size_t k = 1; k < nz.size(); ++k) CHECK(nz[k - 1] < nz[k]);
      std::vector<char> listed(N, 0);
      for (Index j : nz) listed[j] = 1;
      for (Index j = 0; j < N; ++j) {
        CHECK(sparse[j] == dense[j]);  // bit-identical
        if (!listed[j]) CHECK(dense[j] == 0.0);
      }
    }
  }
}

TEST(lp_negligible_entries_do_not_skew_row_scaling) {
  // Min-max LPs (min t s.t. t + sum_k a_ik x_k >= 0, x in [0, 1], sum_k x_k = K) as in var-smallemery-m6j6, where a
  // coefficient of 8.9e-16 next to ~100 in a row scaled it by 2^22 and the dual tolerance on its logical let the
  // root LP stop 16 units above the optimum. The same LPs with such entries added must have the same optimum.
  std::mt19937 rng(97);
  int checked = 0;
  for (int t = 0; t < 60; ++t) {
    const Index rows = 5 + static_cast<Index>(rng() % 20), nx = 8 + static_cast<Index>(rng() % 30);
    const Index n = nx + 1, m = rows + 1;
    std::vector<Index> J, I, Jt, It;
    std::vector<double> V, Vt;
    for (Index i = 0; i < rows; ++i) {
      J.push_back(0), I.push_back(i), V.push_back(1.0);  // t
      for (Index k = 0; k < nx; ++k) {
        if (rng() % 100 < 60) J.push_back(1 + k), I.push_back(i), V.push_back(static_cast<double>(static_cast<int>(rng() % 4001) - 2000) / 32.0);
      }
    }
    for (Index k = 0; k < nx; ++k) J.push_back(1 + k), I.push_back(rows), V.push_back(1.0);
    Jt = J, It = I, Vt = V;
    for (Index i = 0; i < rows; ++i) {  // a negligible entry in every min-max row, on a column not in it yet
      Index k = 1 + static_cast<Index>(rng() % nx);
      bool present = false;
      for (size_t e = 0; e < J.size(); ++e) present = present || (I[e] == i && J[e] == k);
      if (present) continue;
      Jt.push_back(k), It.push_back(i), Vt.push_back(8.881784197001252e-16);
    }
    std::vector<double> c(n, 0.0), cl(n, 0.0), cu(n, 1.0), rl(m, 0.0), ru(m, kInf);
    c[0] = 1.0, cl[0] = -kInf, cu[0] = kInf;
    rl[rows] = ru[rows] = static_cast<double>(1 + rng() % (nx / 2));
    DualSimplex a, b;
    a.load(SparseMatrix::from_triplets(n, m, J, I, V), c, cl, cu, rl, ru);
    b.load(SparseMatrix::from_triplets(n, m, Jt, It, Vt), c, cl, cu, rl, ru);
    const LpStatus sa = a.solve(LpOptions{}), sb = b.solve(LpOptions{});
    REQUIRE(sa == LpStatus::Optimal);
    REQUIRE(sb == LpStatus::Optimal);
    if (!CHECK_NEAR(a.objective(), b.objective(), 1e-6 * (1.0 + std::abs(a.objective())))) {
      std::printf("  case %d: %.10g without, %.10g with the negligible entries\n", t, a.objective(), b.objective());
    }
    ++checked;
  }
  CHECK(checked == 60);
}


TEST(lp_degenerate_moves_stay_optimal_and_move_towards_the_rounding) {
  // LPs with mostly zero costs (large optimal faces) over columns in [0, 1]: after the moves the LP is still
  // optimal at the same objective, the point is feasible, and the distance of the columns to the rounding of the
  // point before the moves has not grown.
  std::mt19937 rng(11);
  int moved = 0, closer = 0;
  for (int t = 0; t < 300; ++t) {
    const Index m = 2 + rng() % 15, n = 3 + rng() % 30;
    std::vector<Index> J, I;
    std::vector<double> V, c, cl(n, 0.0), cu(n, 1.0), rl, ru;
    for (Index j = 0; j < n; ++j)
      for (Index i = 0; i < m; ++i)
        if (rng() % 100 < 35) J.push_back(j), I.push_back(i), V.push_back(static_cast<int>(rng() % 9) - 3);
    const SparseMatrix A = SparseMatrix::from_triplets(n, m, J, I, V);
    for (Index j = 0; j < n; ++j) c.push_back(rng() % 4 == 0 ? static_cast<int>(rng() % 7) - 3 : 0);
    for (Index i = 0; i < m; ++i) {
      rl.push_back(rng() % 3 == 0 ? -kInf : -static_cast<double>(rng() % 3));
      ru.push_back(0.5 + static_cast<double>(rng() % 6) * 0.5);
    }
    std::vector<char> is_int(n, 1);
    for (Index j = 0; j < n; ++j) is_int[j] = rng() % 5 != 0;
    DualSimplex s;
    s.load(A, c, cl, cu, rl, ru);
    if (s.solve(LpOptions{}) != LpStatus::Optimal) continue;
    const double z0 = s.objective();
    const std::vector<double> x0(s.x(), s.x() + n);
    auto dist = [&](const double* x) {
      double d = 0.0;
      for (Index j = 0; j < n; ++j) {
        if (is_int[j]) d += std::abs(x[j] - std::round(x0[j]));
      }
      return d;
    };
    const double d0 = dist(x0.data());
    // A column at 0.5 has no definite rounding (the moves decide on recomputed values): no distance check then.
    bool halves = false;
    for (Index j = 0; j < n; ++j) halves = halves || (is_int[j] && std::abs(x0[j] - 0.5) < 1e-6);
    const long long pivots = s.degenerate_moves(is_int, LpOptions{}, 1000);
    REQUIRE(s.solve(LpOptions{}) == LpStatus::Optimal);
    CHECK_NEAR(s.objective(), z0, 1e-7 * std::max(1.0, std::abs(z0)));
    const double* x = s.x();
    for (Index j = 0; j < n; ++j) CHECK(x[j] >= -1e-7 && x[j] <= 1.0 + 1e-7);
    std::vector<double> act(m, 0.0);
    for (Index j = 0; j < n; ++j)
      for (Index k = A.begin(j); k < A.end(j); ++k) act[A.index[k]] += A.value[k] * x[j];
    for (Index i = 0; i < m; ++i) CHECK(act[i] >= rl[i] - 1e-6 && act[i] <= ru[i] + 1e-6);
    const double d1 = dist(x);
    if (!halves) CHECK(d1 <= d0 + 1e-6);
    moved += pivots > 0;
    closer += !halves && d1 < d0 - 1e-6;
  }
  CHECK(moved > 30);
  CHECK(closer > 20);
}

// MILP_LU_BORDER: cycles of rows added (cuts that cut off the current point) and rows removed (those whose
// logicals are basic, now and then one that is not) between warm solves, with bound changes, tableau rows
// and a saved state in between. With the factorization kept (rows bordered on, removed rows' logicals taken
// out) every solve ends as a cold solve of the same LP does (the sequence with the switch off too; the two
// part ways where a cut goes through another one of several optimal points).
TEST(lp_border_keeps_the_factorization) {
  struct Row {
    std::vector<Index> idx;
    std::vector<double> val;
    double lb, ub;
  };
  auto cold = [](Index n, const RandomLp& base, const std::vector<Row>& rows, double* obj) {
    std::vector<Index> J, I;
    std::vector<double> V, rl, ru;
    for (Index i = 0; i < static_cast<Index>(rows.size()); ++i) {
      for (size_t k = 0; k < rows[i].idx.size(); ++k) J.push_back(rows[i].idx[k]), I.push_back(i), V.push_back(rows[i].val[k]);
      rl.push_back(rows[i].lb);
      ru.push_back(rows[i].ub);
    }
    DualSimplex c;
    c.load(SparseMatrix::from_triplets(n, static_cast<Index>(rows.size()), J, I, V), base.c, base.cl, base.cu, rl, ru);
    const LpStatus st = c.solve(LpOptions{});
    *obj = c.objective();
    return st;
  };
  long long solves = 0;
  auto sequence = [&](unsigned seed) {
    std::mt19937 rng(seed);
    const Index m = 5 + rng() % 30, n = 5 + rng() % 40;
    RandomLp lp = random_lp(rng, m, n);
    std::vector<Row> rows(m);
    for (Index j = 0; j < n; ++j)
      for (Index p = lp.A.begin(j); p < lp.A.end(j); ++p) rows[lp.A.index[p]].idx.push_back(j), rows[lp.A.index[p]].val.push_back(lp.A.value[p]);
    for (Index i = 0; i < m; ++i) rows[i].lb = lp.rl[i], rows[i].ub = lp.ru[i];
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    auto record = [&](LpStatus st) {
      double obj = 0.0;
      const LpStatus c = cold(n, lp, rows, &obj);
      CHECK(st == c);
      ++solves;
      if (st == LpStatus::Optimal && c == LpStatus::Optimal) CHECK_NEAR(s.objective(), obj, 1e-6 * std::max(1.0, std::abs(obj)));
    };
    record(s.solve(LpOptions{}));
    for (int round = 0; round < 25; ++round) {
      // Rows added: 1-4 cuts through the current point (some of them dense).
      const Index add = 1 + rng() % 4;
      std::vector<Index> start{0}, idx;
      std::vector<double> val, lb, ub;
      for (Index r = 0; r < add; ++r) {
        Row row;
        const unsigned dens = rng() % 4 == 0 ? 1 : 3;
        for (Index j = 0; j < n; ++j) {
          if (rng() % dens) continue;
          const double a = static_cast<int>(rng() % 11) - 5;
          if (a != 0) row.idx.push_back(j), row.val.push_back(a);
        }
        double act = 0;
        for (size_t k = 0; k < row.idx.size(); ++k) act += row.val[k] * s.x()[row.idx[k]];
        row.lb = -kInf;
        row.ub = std::floor(act) - (rng() % 3 == 0 ? 0.0 : 1.0);
        idx.insert(idx.end(), row.idx.begin(), row.idx.end());
        val.insert(val.end(), row.val.begin(), row.val.end());
        start.push_back(static_cast<Index>(idx.size()));
        lb.push_back(row.lb), ub.push_back(row.ub);
        rows.push_back(row);
      }
      s.add_rows(add, start, idx, val, lb, ub);
      if (rng() % 4 == 0) {
        // A tableau row before the solve (the rows are bordered on there), and a state saved with them pending.
        std::vector<double> t;
        for (Index j = 0; j < n + s.num_rows(); ++j)
          if (j < n ? s.x()[j] > lp.cl[j] && s.x()[j] < lp.cu[j] : s.row_is_basic(j - n)) {
            if (j >= n || rng() % 2) {
              s.tableau_row(j, t);
              break;
            }
          }
      }
      DualSimplex::State saved;
      const bool use_state = rng() % 5 == 0;
      if (use_state) s.save_state(saved);
      LpStatus st = s.solve(LpOptions{});
      record(st);
      if (use_state) {
        s.restore_state(saved);
        record(s.solve(LpOptions{}));
      }
      if (rng() % 3 == 0) {
        const Index j = rng() % n;
        const double v = s.x()[j];
        if (rng() % 2) lp.cu[j] = std::max(lp.cl[j], std::floor(v));
        else lp.cl[j] = std::min(lp.cu[j], std::ceil(v));
        s.set_col_bounds(j, lp.cl[j], lp.cu[j]);
        record(s.solve(LpOptions{}));
      }
      // Rows removed: some of those whose logicals are basic, now and then one that is not.
      std::vector<Index> del;
      for (Index i = 0; i < s.num_rows(); ++i)
        if (s.row_is_basic(i) && rng() % 2) del.push_back(i);
      if (rng() % 8 == 0 && s.num_rows() > 1) {
        const Index i = rng() % s.num_rows();
        if (std::find(del.begin(), del.end(), i) == del.end()) del.push_back(i);
      }
      std::sort(del.begin(), del.end());
      if (static_cast<Index>(del.size()) >= s.num_rows()) del.pop_back();
      s.remove_rows(del);
      for (Index k = static_cast<Index>(del.size()) - 1; k >= 0; --k) rows.erase(rows.begin() + del[k]);
      CHECK(s.num_rows() == static_cast<Index>(rows.size()));
      record(s.solve(LpOptions{}));
    }
  };
  const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
  DualSimplex::set_lu_border(0);
  for (unsigned seed = 1; seed <= 30; ++seed) sequence(seed);
  const DualSimplex::CheckCounts c1 = DualSimplex::check_counts();
  CHECK(c1.border_rows == c0.border_rows && c1.reduce_rows == c0.reduce_rows && c1.reduce_fallbacks == c0.reduce_fallbacks);
  DualSimplex::set_lu_border(1);
  for (unsigned seed = 1; seed <= 60; ++seed) sequence(seed);
  DualSimplex::set_lu_border(-1);
  const DualSimplex::CheckCounts c2 = DualSimplex::check_counts();
  std::printf("  border: %lld solves; switch on: %lld rows bordered on (%lld fallbacks), %lld removed (%lld fallbacks), %lld edited refactorizations\n",
              solves, c2.border_rows - c1.border_rows, c2.border_fallbacks - c1.border_fallbacks, c2.reduce_rows - c1.reduce_rows,
              c2.reduce_fallbacks - c1.reduce_fallbacks, c2.edited_refactors - c1.edited_refactors);
  CHECK(c2.border_rows - c1.border_rows > 1000);
  CHECK(c2.reduce_rows - c1.reduce_rows > 300);
  CHECK(c2.reduce_fallbacks - c1.reduce_fallbacks > 10);
}

// MILP_CUTOFF_INC (DualSimplex::set_cutoff_inc): c^T x kept up to date by the dual loop's pivots and bound flips.
TEST(lp_cutoff_inc_running_objective_matches_the_sum) {
  // Stopped by an iteration limit at every point of the solve (a finite cutoff no LP reaches keeps the running
  // objective on), the running value equals the exact sum: entering columns, flips and the leaving variable set
  // to its bound all counted.
  std::mt19937 rng(41);
  int compared = 0, flipped_lps = 0;
  for (int t = 0; t < 60; ++t) {
    RandomLp lp = random_lp(rng, 10 + rng() % 30, 20 + rng() % 40);
    DualSimplex full;
    full.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    if (full.solve(LpOptions{}) != LpStatus::Optimal) continue;
    const long long its = full.iterations();
    flipped_lps += its > 0;
    for (long long k = 1; k < its; ++k) {
      DualSimplex s;
      s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
      s.set_cutoff_inc(true);
      LpOptions o;
      o.objective_cutoff = 1e30;
      o.iteration_limit = k;
      if (s.solve(o) != LpStatus::IterationLimit) continue;
      double v;
      if (!s.cutoff_objective(&v)) continue;
      const double z = s.objective();
      CHECK_NEAR(v, z, 1e-9 * (1.0 + std::abs(z)));
      ++compared;
    }
  }
  CHECK(compared > 300);
  CHECK(flipped_lps > 30);
}

TEST(lp_cutoff_inc_same_pivots_and_never_a_later_stop) {
  // The switch changes where a solve stops, nothing else: with a cutoff above the optimum both ways give the
  // same iterations and objective; below it, the switch stops whenever the test every 10 iterations does, never
  // later, and stops only when the optimum is above the cutoff. Cold solves and warm re-solves after bound
  // changes (the branch-and-bound use), each pair of objects with the same history.
  std::mt19937 rng(43);
  int stops = 0, earlier = 0, same = 0;
  for (int t = 0; t < 150; ++t) {
    RandomLp lp = random_lp(rng, 5 + rng() % 30, 10 + rng() % 40);
    DualSimplex ref;
    ref.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    if (ref.solve(LpOptions{}) != LpStatus::Optimal) continue;
    const double opt = ref.objective();
    const int kind = static_cast<int>(rng() % 4);
    // The parent LP of the warm cases, solved to optimality by both objects.
    DualSimplex off, on;
    off.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    on.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    off.set_cutoff_inc(false);  // whatever MILP_CUTOFF_INC says
    on.set_cutoff_inc(true);
    double ref_obj = opt;
    if (kind >= 2) {
      REQUIRE(off.solve(LpOptions{}) == LpStatus::Optimal);
      REQUIRE(on.solve(LpOptions{}) == LpStatus::Optimal);
      for (int k = 0; k < 2; ++k) {
        const Index j = rng() % lp.c.size();
        const double v = off.x()[j];
        if (rng() % 2) lp.cu[j] = std::max(lp.cl[j], std::floor(v) - (v == std::floor(v) ? 1.0 : 0.0));
        else lp.cl[j] = std::min(lp.cu[j], std::ceil(v) + (v == std::ceil(v) ? 1.0 : 0.0));
        off.set_col_bounds(j, lp.cl[j], lp.cu[j]);
        on.set_col_bounds(j, lp.cl[j], lp.cu[j]);
      }
      double cold_obj;
      if (cold_solve(lp, &cold_obj) != LpStatus::Optimal) continue;
      ref_obj = cold_obj;
    }
    const double delta = kind % 2 == 0 ? 1.0 + static_cast<double>(rng() % 3) : -(1e-3 + static_cast<double>(rng() % 5));
    LpOptions o;
    o.objective_cutoff = ref_obj + delta;
    const long long i0_off = off.iterations(), i0_on = on.iterations();
    const LpStatus s_off = off.solve(o), s_on = on.solve(o);
    const long long it_off = off.iterations() - i0_off, it_on = on.iterations() - i0_on;
    if (delta > 0) {
      CHECK(s_off == LpStatus::Optimal);
      CHECK(s_on == LpStatus::Optimal);
      CHECK(it_on == it_off);
      CHECK(on.objective() == off.objective());
      ++same;
      continue;
    }
    if (s_on == LpStatus::CutoffReached) CHECK(ref_obj > o.objective_cutoff - 1e-7 * (1.0 + std::abs(ref_obj)));
    if (s_off == LpStatus::CutoffReached) {
      CHECK(s_on == LpStatus::CutoffReached);
      CHECK(it_on <= it_off);
    } else if (s_on == LpStatus::Optimal) {
      CHECK(s_off == LpStatus::Optimal);
      CHECK(it_on == it_off);
    }
    stops += s_on == LpStatus::CutoffReached;
    earlier += s_on == LpStatus::CutoffReached && (s_off != LpStatus::CutoffReached || it_on < it_off);
  }
  CHECK(same > 30);
  CHECK(stops > 30);
  CHECK(earlier > 10);
  std::printf("  cutoff_inc: %d same, %d stops, %d earlier\n", same, stops, earlier);
}

// MILP_LP_CYCLE_EXIT (T-0191): dual_loop's cycle test on a solved LP's state, the loop's flags being the part
// that changes between samples. The numerical cycle of T-0191's model is the arithmetic of one platform (macOS
// arm64; on Linux x86-64 that model solves without it), so this test checks the test itself on every platform: a
// state that comes back at one period stops the loop after kCycleConfirm matches in a row, a state that never
// comes back or comes back at changing intervals never does.
TEST(lp_cycle_exit_samples) {
  std::mt19937 rng(11);
  DualSimplex s;
  for (int t = 0;; ++t) {
    REQUIRE(t < 100);
    const RandomLp lp = random_lp(rng, 12, 20);
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    if (s.solve(LpOptions{}) == LpStatus::Optimal) break;
  }
  const long long kC = DualSimplex::kCycleConfirm;
  // The same state at every sample (period 1): the first sample is saved, the next kC match it.
  CHECK(s.test_cycle_samples(100000, [](long long) { return 0LL; }) == kC);
  // Period 3: Brent's saved sample moves at samples 1 and 3; the first match is at 6, the kC-th at 6 + 3 (kC - 1).
  CHECK(s.test_cycle_samples(100000, [](long long k) { return k % 3; }) == 6 + 3 * (kC - 1));
  // A period-3 cycle that changes after kC - 2 matches: not confirmed then, but later on the new cycle.
  const long long r = s.test_cycle_samples(100000, [](long long k) { return k < 300 ? k % 3 : 1000 + k % 3; });
  CHECK(r > 300);
  CHECK(r < 300 + 3 * kC + 64);
  // Never the same state twice.
  CHECK(s.test_cycle_samples(100000, [](long long k) { return k; }) == -1);
  // Back to a state at intervals 2, 3, 2, 3, ... (the state does not decide what follows it): never confirmed.
  CHECK(s.test_cycle_samples(100000, [](long long k) {
          static constexpr long long p[5] = {0, 1, 0, 2, 3};
          return p[k % 5];
        }) == -1);
}
