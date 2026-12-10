#include "milp/search/impl_store.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <tuple>

#include "milp/search/propagation.hpp"

namespace milp {

namespace {
constexpr double kFeasTol = 1e-6;
constexpr double kBigBound = 1e12;

// Bounds that single rows give the other columns in one step from lb / ub with x_j = v (the propagator's rule:
// rounded for integers, the same slack). Tightens olb / oub (which start equal to lb / ub) and lists the
// columns touched. Returns the matrix entries visited.
long long one_step(const MipProblem& p, const SparseMatrix& rows, const std::vector<double>& lb, const std::vector<double>& ub,
                   Index j, double v, std::vector<double>& olb, std::vector<double>& oub, std::vector<char>& mark,
                   std::vector<Index>& touched) {
  long long work = p.A.end(j) - p.A.begin(j);
  auto bnd = [&](Index c, bool upper) {
    if (c == j) return v;
    const double b = upper ? ub[c] : lb[c];
    return upper ? (b > kBigBound ? kInf : b) : (b < -kBigBound ? -kInf : b);
  };
  for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
    const Index i = p.A.index[k];
    const Index rb = rows.begin(i), re = rows.end(i);
    work += 2 * (re - rb);
    double minact = 0.0, maxact = 0.0;
    int mininf = 0, maxinf = 0;
    for (Index q = rb; q < re; ++q) {
      const Index c = rows.index[q];
      const double a = rows.value[q];
      const double l = bnd(c, false), u = bnd(c, true);
      if (a > 0) {
        if (is_finite(l)) minact += a * l; else ++mininf;
        if (is_finite(u)) maxact += a * u; else ++maxinf;
      } else {
        if (is_finite(u)) minact += a * u; else ++mininf;
        if (is_finite(l)) maxact += a * l; else ++maxinf;
      }
    }
    const double rlo = p.row_lb[i], rhi = p.row_ub[i];
    for (Index q = rb; q < re; ++q) {
      const Index c = rows.index[q];
      if (c == j) continue;
      const double a = rows.value[q];
      const bool is_int = p.is_int[c];
      const double l = bnd(c, false), u = bnd(c, true);
      double rmin, rmax;
      bool rmin_ok, rmax_ok;
      if (a > 0) {
        rmin_ok = mininf - (is_finite(l) ? 0 : 1) == 0;
        rmin = is_finite(l) ? minact - a * l : minact;
        rmax_ok = maxinf - (is_finite(u) ? 0 : 1) == 0;
        rmax = is_finite(u) ? maxact - a * u : maxact;
      } else {
        rmin_ok = mininf - (is_finite(u) ? 0 : 1) == 0;
        rmin = is_finite(u) ? minact - a * u : minact;
        rmax_ok = maxinf - (is_finite(l) ? 0 : 1) == 0;
        rmax = is_finite(l) ? maxact - a * l : maxact;
      }
      double new_lb = -kInf, new_ub = kInf;
      const double slack = kFeasTol * (1.0 + std::abs(rmin) + std::abs(rmax));
      auto down = [&](double x) { return is_int ? std::floor(x + 1e-9) : x; };
      auto up = [&](double x) { return is_int ? std::ceil(x - 1e-9) : x; };
      if (is_finite(rhi) && rmin_ok) {
        const double b = (rhi - rmin) / a;
        if (a > 0) new_ub = std::min(new_ub, down(b + slack / a));
        else new_lb = std::max(new_lb, up(b - slack / -a));
      }
      if (is_finite(rlo) && rmax_ok) {
        const double b = (rlo - rmax) / a;
        if (a > 0) new_lb = std::max(new_lb, up(b - slack / a));
        else new_ub = std::min(new_ub, down(b + slack / -a));
      }
      if (new_lb > olb[c] || new_ub < oub[c]) {
        if (!mark[c]) mark[c] = 1, touched.push_back(c);
        olb[c] = std::max(olb[c], new_lb);
        oub[c] = std::min(oub[c], new_ub);
      }
    }
  }
  return work;
}

bool tighter(double b, double ref, bool upper) {
  const double tol = 1e-9 * (1.0 + std::abs(b));
  return upper ? b < ref - tol : b > ref + tol;
}
}  // namespace

ImplStore build_impl_store(const MipProblem& p, std::shared_ptr<const SparseMatrix> rows_ptr, const std::vector<double>& lb,
                           const std::vector<double>& ub, const ImplStoreOptions& opt,
                           const std::function<bool()>& stop) {
  const auto t0 = std::chrono::steady_clock::now();
  ImplStore s;
  const Index n = p.num_cols();
  const SparseMatrix& rows = *rows_ptr;
  s.bin_of.assign(static_cast<size_t>(n), -1);
  for (Index j = 0; j < n; ++j) {
    if (p.is_int[j] && lb[j] == 0.0 && ub[j] == 1.0) s.bin_of[j] = static_cast<Index>(s.bins.size()), s.bins.push_back(j);
  }
  const size_t nb = s.bins.size();
  s.literals = 2 * static_cast<long long>(nb);
  if (nb == 0) {  // nothing to probe: no work (the search's counts as without the store)
    s.start.assign(1, 0);
    return s;
  }
  std::vector<std::vector<ImplStore::Entry>> lists(2 * nb);
  std::vector<char> lit_infeasible(2 * nb, 0);
  DomainPropagator prop(p, rows_ptr);  // no objective row: the implications hold for every point in the bounds
  prop.continuous = true;              // continuous chains find integer implications too
  // ... and the rows' rounding: a failed probe fixes its binary globally. The fuzz (search_random_scaled_conflict,
  // seed 3220001, MILP_LMIP=0, #520): a free continuous column got bounds near 1e11 from rows with coefficients of
  // 1e-11, its residual activity in an equality row then cancelled terms of 9e11 to 5e-5, the implied bounds crossed,
  // and 11 of 20 literals "failed", among them the optimum's.
  prop.robust = true;
  std::vector<double> cl = lb, cu = ub, olb = lb, oub = ub;
  std::vector<char> mark(n, 0), omark(n, 0);
  std::vector<Index> seeds(1), tightened, touched, uniq;
  size_t kept = 0;
  auto reset_one_step = [&] {
    for (Index c : touched) olb[c] = lb[c], oub[c] = ub[c], omark[c] = 0;
    touched.clear();
  };
  auto col_len = [&](Index c) -> long long { return p.A.end(c) - p.A.begin(c); };
  bool done = false;
  for (size_t b = 0; b < nb && !done; ++b) {
    const Index j = s.bins[b];
    for (int v = 0; v < 2; ++v) {
      if (s.work > opt.work_limit) {
        s.truncated_work = done = true;
        break;
      }
      if (kept >= opt.max_entries) {
        s.truncated_size = done = true;
        break;
      }
      if ((b & 63) == 0 && v == 0 && stop && stop()) {
        s.truncated_work = done = true;
        break;
      }
      const size_t L = 2 * b + static_cast<size_t>(v);
      ++s.probed;
      cl[j] = cu[j] = v;
      seeds[0] = j;
      tightened.clear();
      const bool ok = prop.propagate(cl, cu, seeds, tightened);
      // The propagator counts row entries; the column scans of the queue and the resets below count too.
      s.work += prop.last_work + col_len(j);
      for (Index c : tightened) s.work += col_len(c) + 1;
      if (!ok) {
        lit_infeasible[L] = 1;
        s.infeasible_lits.push_back(L);
      } else {
        s.work += one_step(p, rows, lb, ub, j, v, olb, oub, omark, touched);
        uniq.clear();
        for (Index c : tightened) {
          if (c != j && !mark[c]) mark[c] = 1, uniq.push_back(c);
        }
        std::sort(uniq.begin(), uniq.end());
        for (Index c : uniq) {
          mark[c] = 0;
          for (int side = 0; side < 2; ++side) {
            const bool upper = side == 1;
            const double bnd = upper ? cu[c] : cl[c];
            if (!tighter(bnd, upper ? ub[c] : lb[c], upper)) continue;
            ++s.raw;
            if (!tighter(bnd, upper ? oub[c] : olb[c], upper)) {
              ++s.direct;
              continue;
            }
            if (!p.is_int[c] && !opt.keep_continuous) {
              ++s.dropped_cont;
              continue;
            }
            lists[L].push_back({c, upper, bnd});
            ++s.kept_probe;
            ++kept;
          }
        }
        reset_one_step();
      }
      for (Index c : tightened) cl[c] = lb[c], cu[c] = ub[c], mark[c] = 0;
      cl[j] = lb[j], cu[j] = ub[j];
    }
  }
  // Contrapositives between binaries of the kept implications: x_j = v => y = w gives y = 1 - w => x_j = 1 - v.
  std::vector<std::tuple<size_t, Index, double>> contra;  // (target literal, column j, value 1 - v)
  for (size_t L = 0; L < 2 * nb; ++L) {
    const Index j = s.bins[L / 2];
    const double v = static_cast<double>(L % 2);
    for (const ImplStore::Entry& en : lists[L]) {
      const Index by = s.bin_of[en.col];
      if (by < 0) continue;
      int w;  // the implied value of y
      if (en.upper && en.bound <= 0.5) w = 0;
      else if (!en.upper && en.bound >= 0.5) w = 1;
      else continue;
      contra.emplace_back(2 * static_cast<size_t>(by) + static_cast<size_t>(1 - w), j, 1.0 - v);
    }
    s.work += static_cast<long long>(lists[L].size());
  }
  std::sort(contra.begin(), contra.end());
  s.work += static_cast<long long>(contra.size());
  for (size_t a = 0; a < contra.size();) {
    if (kept >= opt.max_entries) {
      s.truncated_size = true;
      break;
    }
    const size_t T = std::get<0>(contra[a]);
    size_t e = a;
    while (e < contra.size() && std::get<0>(contra[e]) == T) ++e;
    if (!lit_infeasible[T]) {
      const Index y = s.bins[T / 2];
      s.work += one_step(p, rows, lb, ub, y, static_cast<double>(T % 2), olb, oub, omark, touched);
      for (const ImplStore::Entry& en : lists[T]) mark[en.col] = 1;  // already implied by the probe of T
      for (size_t q = a; q < e && kept < opt.max_entries; ++q) {
        const Index j = std::get<1>(contra[q]);
        const double val = std::get<2>(contra[q]);
        if (mark[j] || (val == 0.0 ? oub[j] <= 0.0 : olb[j] >= 1.0)) continue;
        mark[j] = 1;
        lists[T].push_back({j, val == 0.0, val});
        ++s.kept_contra;
        ++kept;
      }
      for (const ImplStore::Entry& en : lists[T]) mark[en.col] = 0;
      s.work += 2 * static_cast<long long>(lists[T].size());
      reset_one_step();
    }
    a = e;
  }
  s.start.assign(2 * nb + 1, 0);
  for (size_t L = 0; L < 2 * nb; ++L) s.start[L + 1] = s.start[L] + lists[L].size();
  s.e.reserve(s.start[2 * nb]);
  for (size_t L = 0; L < 2 * nb; ++L) {
    for (const ImplStore::Entry& en : lists[L]) {
      s.e.push_back(en);
      if (s.bin_of[en.col] >= 0) ++s.kept_bin;
      else if (p.is_int[en.col]) ++s.kept_int;
      else ++s.kept_cont;
    }
    std::vector<ImplStore::Entry>().swap(lists[L]);
  }
  s.work += static_cast<long long>(s.e.size() + s.start.size());
  s.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return s;
}

}  // namespace milp
