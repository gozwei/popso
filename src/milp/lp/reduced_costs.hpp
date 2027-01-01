#pragma once
// The structurals' reduced costs from scratch, d_j = c_j - y^T a_j, over the columns or over the rows with y_i != 0
// (MILP_LP_DUALS_BY_ROW, T-1382; DualSimplex::compute_duals).
//
// Most y_i are zero: a row whose logical is basic has a zero dual. Both forms give the same d_j. The rows are visited in
// ascending order and every column is stored in row order, so each d_j is the same chain of subtractions in the same
// order, without the terms a_ij * 0. Such a term changes a partial sum only in the sign of a zero, which nothing reads.
// (The entries are finite; an infinite or NaN y_i is not zero and is not skipped.) In both forms the product is a statement
// of its own, so it is not fused into the subtraction.
//
// `check`: a basic column's d_j must vanish to a fresh-factor level, 1e-9 (1 + |c_j| + sum_i |a_ij y_i|).
//
// Without a branch on the status (whether a column is basic is unpredictable, and the mispredictions were most of this
// pass; T-0066): every column's sum is formed, and a basic one's d_j is set to zero by a bit select.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

#include "milp/core/sparse.hpp"
#include "milp/core/types.hpp"
#include "milp/lp/simplex.hpp"

namespace milp::redcost {

// c ? +0.0 : x by a bit mask (a plain select of a computed value or zero was compiled back into a branch).
inline double zero_if(bool c, double x) {
  return std::bit_cast<double>(std::bit_cast<uint64_t>(x) & (static_cast<uint64_t>(c) - 1));
}

struct Input {
  const SparseMatrix& A;   // by columns
  const SparseMatrix& At;  // the same by rows
  const double* y;         // by rows
  const double* cost;      // by columns, as status
  const VarStatus* status;
};

// The rule: the rows with y_i != 0 hold less than half of the matrix. A scattered update (load, subtract, store) costs up
// to about twice a gathered one, so below one half the row form cannot lose. `sorted`: every column of A is in row order.
inline bool by_rows_applies(const Input& in, bool sorted) {
  if (!sorted) return false;
  const Index* rs = in.At.start.data();
  long long entries = 0;
  for (Index i = 0; i < in.At.num_major; ++i) entries += in.y[i] != 0.0 ? rs[i + 1] - rs[i] : 0;
  return 2 * entries < static_cast<long long>(in.A.nnz());
}

// Fills d[0..n). With `check`, false if a basic column's reduced cost does not vanish; else true.
inline bool by_columns(const Input& in, bool check, double* d) {
  const Index n = in.A.num_major;
  const Index* cs = in.A.start.data();
  const Index* ai = in.A.index.data();
  const double* av = in.A.value.data();
  const double *y = in.y, *cost = in.cost;
  const VarStatus* st = in.status;
  if (!check) {
    for (Index j = 0; j < n; ++j) {
      double dj = cost[j];
      for (Index p = cs[j], pe = cs[j + 1]; p < pe; ++p) {
        const double t = av[p] * y[ai[p]];
        dj -= t;
      }
      d[j] = zero_if(st[j] == VarStatus::Basic, dj);
    }
    return true;
  }
  bool bad = false;
  for (Index j = 0; j < n; ++j) {
    double dj = cost[j], sc = std::abs(dj);
    for (Index p = cs[j], pe = cs[j + 1]; p < pe; ++p) {
      const double t = av[p] * y[ai[p]];
      dj -= t;
      sc += std::abs(t);
    }
    const bool basic = st[j] == VarStatus::Basic;
    bad |= basic & !(std::abs(dj) <= 1e-9 * (1.0 + sc));
    d[j] = zero_if(basic, dj);
  }
  return !bad;
}

// The same over the rows with y_i != 0. sc[0..n): scratch, with `check` only. Like the form above it charges no Work (a
// charge would change every deterministic path), and it reads less than half of the entries that one reads.
inline bool by_rows(const Input& in, bool check, double* d, double* sc) {
  const Index n = in.A.num_major, m = in.At.num_major;
  const Index* rs = in.At.start.data();
  const Index* rj = in.At.index.data();
  const double* rv = in.At.value.data();
  const double *y = in.y, *cost = in.cost;
  const VarStatus* st = in.status;
  std::copy_n(cost, n, d);
  if (!check) {
    for (Index i = 0; i < m; ++i) {
      const double yi = y[i];
      if (yi == 0.0) continue;
      for (Index p = rs[i], pe = rs[i + 1]; p < pe; ++p) {
        const double t = rv[p] * yi;
        d[rj[p]] -= t;
      }
    }
    for (Index j = 0; j < n; ++j) d[j] = zero_if(st[j] == VarStatus::Basic, d[j]);
    return true;
  }
  for (Index j = 0; j < n; ++j) sc[j] = std::abs(cost[j]);
  for (Index i = 0; i < m; ++i) {
    const double yi = y[i];
    if (yi == 0.0) continue;
    for (Index p = rs[i], pe = rs[i + 1]; p < pe; ++p) {
      const double t = rv[p] * yi;
      d[rj[p]] -= t;
      sc[rj[p]] += std::abs(t);
    }
  }
  bool bad = false;
  for (Index j = 0; j < n; ++j) {
    const bool basic = st[j] == VarStatus::Basic;
    bad |= basic & !(std::abs(d[j]) <= 1e-9 * (1.0 + sc[j]));
    d[j] = zero_if(basic, d[j]);
  }
  return !bad;
}

// The same value: equal (zeros of either sign are), or both NaN.
inline bool same_value(double a, double b) { return a == b || (std::isnan(a) && std::isnan(b)); }

}  // namespace milp::redcost
