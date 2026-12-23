#include "milp/presolve/literal_cliques.hpp"

#include <algorithm>
#include <cmath>

namespace milp {

namespace {

constexpr double kBigSide = 1e9;  // sides and bounds beyond it are left alone

bool binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }

}  // namespace

bool LiteralCliques::together(Index u, Index v, long long& work) const {
  size_t a = of_start[u], b = of_start[v];
  const size_t ae = of_start[u + 1], be = of_start[v + 1];
  while (a < ae && b < be) {
    ++work;
    if (of[a] == of[b]) return true;
    if (of[a] < of[b]) {
      ++a;
    } else {
      ++b;
    }
  }
  return false;
}

bool collect_literal_cliques(const MipProblem& p, const SparseMatrix& rows, const std::vector<char>* need,
                             const std::vector<double>* carry, const std::vector<std::pair<Index, Index>>* conflicts,
                             long long limit, long long& work, LiteralCliques& out) {
  const Index n = p.num_cols(), m = p.num_rows();
  const auto wanted = [&](Index l) { return !need || (*need)[l]; };
  out = LiteralCliques();
  bool complete = true;
  std::vector<std::pair<double, Index>> pos;
  for (Index i = 0; i < m; ++i) {
    const Index rb = rows.begin(i), re = rows.end(i);
    if (re - rb < 2) continue;
    if (work > limit) {
      complete = false;
      break;
    }
    work += re - rb;
    Index marked = 0;
    for (Index k = rb; k < re; ++k) {
      const Index j = rows.index[k];
      marked += wanted(2 * j) || wanted(2 * j + 1);
    }
    if (marked < 2) continue;
    for (int side = 0; side < 2; ++side) {
      const double s = side == 0 ? 1.0 : -1.0;
      const double b = side == 0 ? p.row_ub[i] : -p.row_lb[i];
      if (!is_finite(b) || std::abs(b) > kBigSide) continue;
      double minact = 0.0, size = 0.0;
      bool ok = true;
      pos.clear();
      for (Index k = rb; k < re && ok; ++k) {
        const Index j = rows.index[k];
        const double a = s * rows.value[k];
        const double lo = a > 0.0 ? p.col_lb[j] : p.col_ub[j];
        ok = is_finite(lo) && std::abs(lo) <= kBigSide;
        minact += a * lo;
        size += std::abs(a * lo);
        const Index lit = 2 * j + (a > 0.0 ? 1 : 0);
        if (a != 0.0 && wanted(lit) && binary(p, j)) pos.push_back({std::abs(a), lit});
      }
      if (!ok || pos.size() < 2) continue;
      const double slack = b - minact;
      // Two literals conflict where together they miss the side by more than the tolerance.
      const double tol = 1e-6 * (1.0 + std::abs(b)) + 1e-9 * size + (carry ? (*carry)[i] : 0.0);
      work += 4 * static_cast<long long>(pos.size());
      std::sort(pos.begin(), pos.end(), [](const auto& u, const auto& v) {
        return u.first > v.first || (u.first == v.first && u.second < v.second);
      });
      size_t t = 0;
      while (t + 1 < pos.size() && pos[t].first + pos[t + 1].first > slack + tol) ++t;
      if (t == 0) continue;
      for (size_t q = 0; q <= t; ++q) out.lits.push_back(pos[q].second);
      out.start.push_back(out.lits.size());
    }
  }
  if (conflicts) {
    for (const auto& [u, v] : *conflicts) {
      ++work;
      if ((u >> 1) == (v >> 1) || !wanted(u) || !wanted(v) || !binary(p, u >> 1) || !binary(p, v >> 1)) continue;
      out.lits.push_back(u), out.lits.push_back(v);
      out.start.push_back(out.lits.size());
    }
  }
  // Literal -> cliques.
  out.of_start.assign(2 * static_cast<size_t>(n) + 1, 0);
  out.of.resize(out.lits.size());
  for (const Index l : out.lits) ++out.of_start[l + 1];
  for (size_t l = 0; l + 1 < out.of_start.size(); ++l) out.of_start[l + 1] += out.of_start[l];
  std::vector<size_t> fill(out.of_start.begin(), out.of_start.end() - 1);
  for (size_t q = 0; q < out.size(); ++q) {
    for (size_t k = out.start[q]; k < out.start[q + 1]; ++k) out.of[fill[out.lits[k]]++] = q;
  }
  work += 2 * static_cast<long long>(out.lits.size());
  return complete;
}

}  // namespace milp
