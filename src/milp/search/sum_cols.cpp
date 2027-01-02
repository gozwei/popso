#include "milp/search/sum_cols.hpp"

#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iterator>
#include <map>
#include <unordered_map>

namespace milp {

int sum_cols_mode() {
  const char* v = std::getenv("MILP_SUM_COLS");
  return v && *v ? std::atoi(v) : 4;  // 4 by default since T-1389, 3 since T-1317
}

int sum_cols_sources() {
  const char* v = std::getenv("MILP_SUM_COLS_SRC");
  if (v && *v) return std::atoi(v) & 7;
  const int mode = sum_cols_mode();
  return mode == 3 || mode == 4 ? 1 : 7;
}

namespace {

using Terms = std::vector<std::pair<Index, double>>;

// Sums by their terms: a hash finds the ones to compare. Two sums that differ by their sign are the same here.
class SeenSums {
 public:
  // False if the terms (sorted by column) are there already.
  bool insert(const Terms& t) {
    if (t.empty()) return false;
    const double sign = t.front().second < 0.0 ? -1.0 : 1.0;
    unsigned long long h = 1469598103934665603ULL;
    for (const auto& [j, a] : t) {
      h ^= static_cast<unsigned long long>(j) * 2654435761ULL +
           static_cast<unsigned long long>(static_cast<long long>(sign * a) + (1LL << 40));
      h *= 1099511628211ULL;
    }
    std::vector<Terms>& at = by_hash_[h];
    for (const Terms& s : at) {
      if (s.size() != t.size()) continue;
      const double ss = s.front().second < 0.0 ? -1.0 : 1.0;
      bool same = true;
      for (size_t k = 0; k < t.size() && same; ++k) {
        same = s[k].first == t[k].first && ss * s[k].second == sign * t[k].second;
      }
      if (same) return false;
    }
    at.push_back(t);
    return true;
  }

 private:
  std::unordered_map<unsigned long long, std::vector<Terms>> by_hash_;
};

// The greatest common divisor of the positive distances d (increasing), each up to eps; 0 if they have none above eps.
double common_divisor(const std::vector<double>& d, double eps) {
  double g = 0.0;
  for (double a : d) {
    double b = g;
    while (a > eps) {
      const double r = std::fmod(b, a);
      b = a;
      a = r < eps || b - r < eps ? 0.0 : r;
    }
    g = b;
  }
  return g;
}

// A bound of a sum from a quotient of a row's data: rounded to the whole number on its inner side, with the row's
// tolerance and the rounding of the quotient allowed for.
double inner_floor(double v) { return std::floor(v + 1e-6 * std::max(1.0, std::abs(v))); }

}  // namespace

SumCandidates collect_sums(const MipProblem& p, const SumCollectOptions& opt) {
  SumCandidates res;
  const Index n = p.num_cols(), m = p.num_rows();
  const long long nnz = static_cast<long long>(p.A.nnz());
  const long long limit = opt.work_limit > 0 ? opt.work_limit : 20000000LL + 20LL * nnz;
  const SparseMatrix R = p.A.transpose();
  res.work += 2 * nnz + n + m;
  SeenSums seen;

  // Equations that make a sum a constant, or a column of the model up to a constant.
  for (Index i = 0; i < m && res.work < limit; ++i) {
    if (p.row_lb[i] != p.row_ub[i]) continue;
    const Index b = R.begin(i), e = R.end(i);
    if (e - b < 2) continue;
    // One coefficient a for all columns, but for at most one, which has -a: that one is the others' sum. It is the first,
    // the second, or behind them; the first three entries say what a is.
    double a = R.value[b];
    if (e - b >= 3 && R.value[b + 1] != a) a = R.value[b + 2];
    Index odd = -1, others = 0;
    bool ok = true;
    for (Index k = b; k < e && ok; ++k) {
      if (R.value[k] == a) continue;
      ok = ++others == 1 && R.value[k] == -a && p.is_int[R.index[k]];
      odd = k;
    }
    res.work += e - b;
    if (!ok) continue;
    Terms t;
    for (Index k = b; k < e; ++k) {
      if (k != odd) t.push_back({R.index[k], 1.0});
    }
    std::sort(t.begin(), t.end());
    seen.insert(t);
  }

  // t: the terms, by column; row: the row they are from, its side of sign `sign` (0: no bound from the row).
  auto add = [&](Terms t, SumSource source, Index row, const double* row_lb, const double* row_ub) {
    res.work += static_cast<long long>(t.size());
    if (t.size() < 2) return;
    double lo = 0.0, up = 0.0;
    for (const auto& [j, a] : t) {
      lo += a * (a > 0.0 ? p.col_lb[j] : p.col_ub[j]);
      up += a * (a > 0.0 ? p.col_ub[j] : p.col_lb[j]);
    }
    if (row_lb) lo = std::max(lo, *row_lb);
    if (row_ub) up = std::min(up, *row_ub);
    if (!(std::abs(lo) < opt.max_bound) || !(std::abs(up) < opt.max_bound) ||
        (opt.max_terms > 0 && static_cast<long long>(t.size()) > opt.max_terms)) {
      ++res.wide;
      return;
    }
    lo = std::round(lo), up = std::round(up);
    if (lo >= up) {  // constant (or the model is infeasible, which is not found out here)
      ++res.known;
      return;
    }
    if (!seen.insert(t)) {
      ++res.repeated;
      return;
    }
    ColumnSum s;
    s.terms = std::move(t);
    s.lb = lo, s.ub = up;
    s.source = source;
    s.row = row;
    ++res.by_source[static_cast<size_t>(source)];
    res.sums.push_back(std::move(s));
  };
  auto full = [&] {
    if (res.sums.size() < opt.max_sums && res.work < limit) return false;
    res.stopped = true;
    return true;
  };

  // The counts. Their columns' bounds say only how many values they have: those of the sum are its terms' own.
  if (opt.defined) {
    for (const ColumnSum& s : *opt.defined) {
      if (full()) break;
      if (!(s.ub - s.lb > 1.5) || s.terms.size() < static_cast<size_t>(std::max<Index>(0, opt.min_cols))) continue;
      const bool whole = std::all_of(s.terms.begin(), s.terms.end(), [&](const std::pair<Index, double>& t) {
        return t.first < n && p.is_int[t.first] && t.second == std::round(t.second);
      });
      if (whole) add(s.terms, SumSource::Defined, -1, nullptr, nullptr);
    }
    if (opt.sources == 0) return res;
  }

  // (c) The costs.
  if (opt.sources & 4) {
    Terms all;
    std::map<double, Index> values;  // by cost: columns
    constexpr size_t kMaxValues = 2000;
    for (Index j = 0; j < n; ++j) {
      if (!p.is_int[j] || p.cost[j] == 0.0) continue;
      all.push_back({j, 1.0});
      if (values.size() < kMaxValues) ++values[p.cost[j]];
    }
    if (static_cast<Index>(all.size()) >= opt.min_cols && values.size() > 1 && !full()) {
      add(all, SumSource::Cost, -1, nullptr, nullptr);
      if (values.size() > 2 && values.size() < kMaxValues) {
        const double c0 = values.begin()->first, range = values.rbegin()->first - c0;
        std::vector<double> dist;
        for (const auto& v : values) dist.push_back(v.first - c0);
        const double g = common_divisor(dist, 1e-7 * (1.0 + std::abs(c0)));
        if (g > 0.0 && range / g < 1e5) {
          Terms t;
          bool whole = true;
          for (const auto& [j, one] : all) {
            const double k = (p.cost[j] - c0) / g;
            whole = whole && std::abs(k - std::round(k)) < 1e-6;
            if (std::round(k) != 0.0) t.push_back({j, std::round(k)});
          }
          if (whole) add(std::move(t), SumSource::Cost, -1, nullptr, nullptr);
        }
      }
      if (static_cast<int>(values.size()) <= opt.max_classes) {
        for (const auto& v : values) {
          Terms t;
          for (const auto& e : all) {
            if (p.cost[e.first] == v.first) t.push_back(e);
          }
          res.work += static_cast<long long>(all.size());
          add(std::move(t), SumSource::Cost, -1, nullptr, nullptr);
        }
      }
    }
  }

  // (a), (b) The rows, the longest first.
  std::vector<Index> order;
  for (Index i = 0; i < m; ++i) {
    if (R.end(i) - R.begin(i) >= std::max<Index>(3, opt.min_cols)) order.push_back(i);
  }
  std::stable_sort(order.begin(), order.end(),
                   [&](Index a, Index b) { return R.end(a) - R.begin(a) > R.end(b) - R.begin(b); });
  for (Index i : order) {
    if (full()) break;
    const Index b = R.begin(i), e = R.end(i);
    res.work += e - b;
    Terms pos, neg;
    std::map<double, Terms> by_coef;  // up to one class too many
    bool all_int = true;
    // The least and the largest activity, as a finite part and the number of infinite terms: what the row leaves to a part
    // of its columns is its side less the rest's activity.
    double least = 0.0, most = 0.0;
    Index least_inf = 0, most_inf = 0;
    for (Index k = b; k < e; ++k) {
      const Index j = R.index[k];
      const double a = R.value[k];
      if (a == 0.0) continue;
      const double at_least = a > 0.0 ? a * p.col_lb[j] : a * p.col_ub[j];
      const double at_most = a > 0.0 ? a * p.col_ub[j] : a * p.col_lb[j];
      if (is_finite(at_least)) least += at_least; else ++least_inf;
      if (is_finite(at_most)) most += at_most; else ++most_inf;
      if (!p.is_int[j]) {
        all_int = false;
        continue;
      }
      (a > 0.0 ? pos : neg).push_back({j, a});
      if (static_cast<int>(by_coef.size()) <= opt.max_classes) by_coef[a].push_back({j, a});
    }
    if (!(opt.sources & (all_int ? 2 : 1))) continue;
    if (static_cast<Index>(pos.size() + neg.size()) < opt.min_cols) continue;
    // The part's columns with coefficient 1 each. Its bounds: with the row's a_j of one sign, y = sum a_j x_j is between
    // the row's sides less the rest's activity, and sum |a_j| (x_j - l_j) = |y - y at the l_j| spread over the columns gives
    // at most that by the smallest |a_j|, at least that by the largest.
    auto from_row = [&](const Terms& part, SumSource source) {
      if (part.size() < 2) return;
      Terms t;
      double a_min = kInf, a_max = 0.0, base = 0.0, base_sum = 0.0, scale = 1.0;
      double part_least = 0.0, part_most = 0.0;
      Index part_least_inf = 0, part_most_inf = 0;
      const double sign = part.front().second > 0.0 ? 1.0 : -1.0;
      bool finite = true;
      for (const auto& [j, a] : part) {
        t.push_back({j, 1.0});
        a_min = std::min(a_min, std::abs(a)), a_max = std::max(a_max, std::abs(a));
        finite = finite && is_finite(p.col_lb[j]);
        if (finite) base += std::abs(a) * p.col_lb[j], base_sum += p.col_lb[j];
        const double lo = a > 0.0 ? a * p.col_lb[j] : a * p.col_ub[j], up = a > 0.0 ? a * p.col_ub[j] : a * p.col_lb[j];
        if (is_finite(lo)) part_least += lo; else ++part_least_inf;
        if (is_finite(up)) part_most += up; else ++part_most_inf;
      }
      std::sort(t.begin(), t.end());
      double lb = -kInf, ub = kInf;
      if (finite) {
        // y in [y_lo, y_up]; |y| = sign y.
        const double y_lo = is_finite(p.row_lb[i]) && most_inf == part_most_inf ? p.row_lb[i] - (most - part_most) : -kInf;
        const double y_up = is_finite(p.row_ub[i]) && least_inf == part_least_inf ? p.row_ub[i] - (least - part_least) : kInf;
        scale = std::max({1.0, std::abs(base), std::abs(most - part_most), std::abs(least - part_least),
                          is_finite(p.row_lb[i]) ? std::abs(p.row_lb[i]) : 0.0, is_finite(p.row_ub[i]) ? std::abs(p.row_ub[i]) : 0.0});
        const double abs_up = sign > 0.0 ? y_up : -y_lo, abs_lo = sign > 0.0 ? y_lo : -y_up;
        const double slack = 2e-6 + 1e-9 * scale;  // the row's tolerance, and what the sums above were rounded by
        if (is_finite(abs_up)) ub = base_sum + inner_floor((abs_up - base + slack) / a_min);
        if (is_finite(abs_lo)) lb = base_sum - inner_floor(-(abs_lo - base - slack) / a_max);
      }
      add(std::move(t), source, i, &lb, &ub);
    };
    if (!all_int) {
      from_row(pos, SumSource::MixedRow);
      from_row(neg, SumSource::MixedRow);
      continue;
    }
    if (by_coef.size() < 2) continue;  // the sum is the row's activity
    // An equation of coefficients +-a ties its two halves to each other: one is enough.
    const bool tied = p.row_lb[i] == p.row_ub[i] && by_coef.size() == 2 && by_coef.begin()->first == -by_coef.rbegin()->first;
    from_row(pos, SumSource::IntegerRow);
    if (tied && pos.size() >= 2 && neg.size() >= 2) {
      for (auto& t : neg) t.second = 1.0;
      std::sort(neg.begin(), neg.end());
      seen.insert(neg);  // the same sum from another row is a repetition too
      ++res.repeated;
      continue;
    }
    from_row(neg, SumSource::IntegerRow);
    if (static_cast<int>(by_coef.size()) <= opt.max_classes) {
      for (const auto& c : by_coef) {
        if (static_cast<Index>(c.second.size()) >= opt.min_cols) from_row(c.second, SumSource::IntegerRow);
      }
    }
  }
  return res;
}

double sum_probe_score(double down, double up, double z) {
  const double most = 1e6 * (1.0 + std::abs(z));
  return std::max(std::min(down, most), 1e-6) * std::max(std::min(up, most), 1e-6);
}

long long sum_probe_work_limit(long long root_work) {
  // MILP_SUM_COLS_WORK: a factor on the limit (default 1), to measure what a wider or a narrower one gives.
  const char* v = std::getenv("MILP_SUM_COLS_WORK");
  const double factor = v && *v ? std::max(0.0, std::atof(v)) : 1.0;
  const int mode = sum_cols_mode();
  const double root = mode == 3 || mode == 4 ? 0.0 : static_cast<double>(root_work);
  return static_cast<long long>(std::min(factor * std::max(kSumProbeWorkMin, root), 4e18));
}

SumProbe probe_sums(const DualSimplex& root, const MipProblem& p, const std::vector<ColumnSum>& sums,
                    const SumProbeOptions& opt) {
  SumProbe res;
  res.candidates = static_cast<Index>(sums.size());
  const long long begun = work::now();
  const Index n = p.num_cols(), m = root.num_rows();
  const double z = root.objective();
  std::vector<double> x(static_cast<size_t>(n));
  for (Index j = 0; j < n; ++j) x[j] = root.var_value(j);
  long long read = n;

  // The most fractional sums; the columns by the prototype's rule (the note of 12-25): the distance from an integer, up to
  // three times as much for a cost and a long column.
  std::vector<std::pair<double, Index>> cols, picked;
  for (Index s = 0; s < res.candidates; ++s) {
    const double v = sums[s].value(x.data()), g = std::min(v - std::floor(v), std::ceil(v) - v);
    read += static_cast<long long>(sums[s].terms.size());
    if (g > opt.min_sum_frac) picked.push_back({-g, s});
  }
  res.fractional = static_cast<Index>(picked.size());
  if (picked.empty()) {
    work::add(read);
    res.work = work::now() - begun;
    return res;
  }
  for (Index j = 0; j < n; ++j) {
    if (!p.is_int[j]) continue;
    const double f = x[j] - std::floor(x[j]), g = std::min(f, 1.0 - f);
    if (g <= opt.min_col_frac) continue;
    const Index len = p.A.end(j) - p.A.begin(j);
    cols.push_back({-g * (1.0 + (p.cost[j] != 0.0 ? 1.0 : 0.0) + 0.1 * static_cast<double>(std::min<Index>(10, len))), j});
  }
  std::sort(cols.begin(), cols.end());
  std::sort(picked.begin(), picked.end());
  if (cols.size() > static_cast<size_t>(opt.max_cols)) cols.resize(static_cast<size_t>(opt.max_cols));
  if (picked.size() > static_cast<size_t>(opt.max_sums)) picked.resize(static_cast<size_t>(opt.max_sums));

  DualSimplex lp = root;
  lp.set_weight_threads(1);
  read += 2 * static_cast<long long>(p.A.nnz()) + n + m;
  const long long limit = opt.work_limit > 0 ? opt.work_limit : sum_probe_work_limit(root.work());
  // The probe's own limit, on the LP's count: what is done around the LP is taken off it. What the caller had set is on
  // the original.
  lp.set_node_cap(-1, false);
  lp.set_work_limit(lp.work() + limit);
  long long due = lp.work_limit();  // the probe's limit; the LP's own is a later one while every sum wins (while_winning)
  const auto charge = [&](long long w) {
    work::add(w);
    due = std::max(0LL, due - w);
    lp.set_work_limit(std::max(0LL, lp.work_limit() - w));
  };
  charge(read);
  const long long it0 = lp.iterations();
  const auto done = [&]() -> SumProbe& {
    res.iterations = lp.iterations() - it0;
    res.work = work::now() - begun;
    return res;
  };
  LpOptions child_opt;
  child_opt.tol = opt.tol;
  child_opt.iteration_limit = opt.iterations;
  const Timer timer;

  // One child, its bound set: the gain, kInf if it is infeasible. False: a limit other than the iterations' ended it.
  // The time is what the children before it left: an LP counts from its own start, and a small one never looks.
  DualSimplex::State state;
  long long state_size = 0;
  auto child = [&](double* gain) {
    child_opt.time_limit = opt.time_limit - timer.elapsed();
    if (!(child_opt.time_limit > 0.0)) {
      res.cut_short = true;
      return false;
    }
    lp.restore_state(state);
    charge(state_size);
    const LpStatus st = lp.solve(child_opt);
    *gain = 0.0;
    if (st == LpStatus::Infeasible) *gain = kInf;
    else if (st == LpStatus::Optimal || st == LpStatus::IterationLimit) *gain = std::max(0.0, lp.objective() - z);
    else if (st == LpStatus::TimeLimit) {
      if (lp.work() >= lp.work_limit()) res.work_out = true;
      else res.cut_short = true;
      return false;
    }
    return true;  // a numerical failure: no gain
  };
  auto save = [&] {
    lp.save_state(state);
    state_size = 4LL * (lp.num_rows() + lp.num_cols());
  };

  save();
  const double least = 1e-8 * (1.0 + std::abs(z + p.offset));  // a gain above it raises the bound
  bool whole = true;
  for (const auto& [key, j] : cols) {
    const double lb = lp.col_lower(j), ub = lp.col_upper(j);
    double g[2] = {0.0, 0.0};
    for (int up = 0; up < 2 && whole; ++up) {
      lp.set_col_bounds(j, up ? std::ceil(x[j]) : lb, up ? ub : std::floor(x[j]));
      whole = child(&g[up]);
    }
    lp.set_col_bounds(j, lb, ub);
    if (!whole) break;
    ++res.probed_cols;
    if (!is_finite(g[0]) || !is_finite(g[1])) {
      ++res.fixed_cols;
      continue;
    }
    if (std::min(g[0], g[1]) > least) ++res.both_cols;
    const double score = sum_probe_score(g[0], g[1], z);
    if (res.best_col < 0 || score > res.best_col_score) {
      res.best_col = j, res.best_col_score = score;
      res.best_down = g[0], res.best_up = g[1];
    }
    if (opt.alone && res.both_cols > 0) break;  // no sum can win any more
  }
  res.work_cols = work::now() - begun;
  if (!whole || (opt.alone && res.both_cols > 0)) return done();

  // The sums as free rows behind the LP's: a branch on a sum sets one side of its row.
  {
    std::vector<Index> start{0}, index;
    std::vector<double> value;
    for (const auto& [key, s] : picked) {
      for (const auto& [j, a] : sums[s].terms) index.push_back(j), value.push_back(a);
      start.push_back(static_cast<Index>(index.size()));
    }
    const std::vector<double> lo(picked.size(), -kInf), up(picked.size(), kInf);
    lp.restore_state(state);
    lp.add_rows(static_cast<Index>(picked.size()), start, index, value, lo, up);
    charge(2 * static_cast<long long>(index.size()) + static_cast<long long>(p.A.nnz()));
    LpOptions again = child_opt;
    again.iteration_limit = -1;
    again.time_limit = std::max(0.0, opt.time_limit - timer.elapsed());
    if (const LpStatus st = lp.solve(again); st != LpStatus::Optimal) {  // the same optimum: free rows
      if (st == LpStatus::TimeLimit && lp.work() >= lp.work_limit()) res.work_out = true;
      else res.cut_short = true;
      return done();
    }
    save();
  }
  for (size_t r = 0; r < picked.size() && whole; ++r) {
    if (opt.while_winning) {
      const bool all_won = res.probed > 0 && res.winners.size() == static_cast<size_t>(res.probed);
      // Past the limit: over at the first sum that has not won, or with as many winners as go into the model. A sum that
      // lost within the limit leaves the end to child(), as without while_winning.
      if (lp.work() >= due && (all_won ? res.winners.size() >= kMaxSumColumns : res.went_on > 0)) {
        res.work_out = true;
        break;
      }
      lp.set_work_limit(all_won ? std::max(due, lp.work() + limit) : due);
    }
    const Index s = picked[r].second, row = m + static_cast<Index>(r);
    const double v = sums[s].value(x.data());
    double g[2] = {0.0, 0.0};
    for (int up = 0; up < 2 && whole; ++up) {
      lp.set_row_bounds(row, up ? std::ceil(v) : -kInf, up ? kInf : std::floor(v));
      whole = child(&g[up]);
    }
    lp.set_row_bounds(row, -kInf, kInf);
    if (!whole) break;
    ++res.probed;
    res.went_on += opt.while_winning && lp.work() > due;
    const double score = sum_probe_score(g[0], g[1], z);
    res.best_sum_score = std::max(res.best_sum_score, score);
    if (opt.trace) opt.trace(s, g[0], g[1], work::now() - begun);
    if (std::min(g[0], g[1]) > least && score > opt.ratio * opt.ratio * res.best_col_score) {
      res.winners.push_back({s, g[0], g[1], score});
    }
  }
  if (res.cut_short) res.winners.clear();
  std::stable_sort(res.winners.begin(), res.winners.end(),
                   [](const SumWinner& a, const SumWinner& b) { return a.score > b.score; });
  return done();
}

long long sum_fill_limit(long long nnz) {
  const char* v = std::getenv("MILP_SUM_COLS_FILL");
  const double share = v && *v ? std::atof(v) : 0.25;
  return std::max(kSumFillMin, static_cast<long long>(share * static_cast<double>(nnz)));
}

std::vector<ColumnSum> select_sums(const MipProblem& p, const std::vector<ColumnSum>& sums, const SumProbe& probe,
                                   long long fill_limit) {
  std::vector<ColumnSum> out;
  if (probe.cut_short) return out;
  long long entries = 0;
  for (const SumWinner& w : probe.winners) {
    if (out.size() >= kMaxSumColumns) break;
    const ColumnSum& s = sums[static_cast<size_t>(w.sum)];
    const long long add = static_cast<long long>(s.terms.size()) + 1;
    if (entries + add > fill_limit) continue;
    if (s.terms.empty() || s.terms.back().first >= p.num_cols()) continue;
    entries += add;
    out.push_back(s);
  }
  return out;
}

MipProblem SumRoot::problem() const {
  MipProblem q = *base;
  const Index n = q.num_cols(), m = q.num_rows(), k = static_cast<Index>(sums.size());
  std::vector<Index> cols, rows;
  std::vector<double> vals;
  const size_t nnz = static_cast<size_t>(q.A.nnz());
  cols.reserve(nnz), rows.reserve(nnz), vals.reserve(nnz);
  for (Index j = 0; j < n; ++j) {
    for (Index t = q.A.begin(j); t < q.A.end(j); ++t) {
      cols.push_back(j), rows.push_back(q.A.index[t]), vals.push_back(q.A.value[t]);
    }
  }
  for (Index i = 0; i < k; ++i) {
    const ColumnSum& s = sums[static_cast<size_t>(i)];
    for (const auto& [j, a] : s.terms) cols.push_back(j), rows.push_back(m + i), vals.push_back(a);
    cols.push_back(n + i), rows.push_back(m + i), vals.push_back(-1.0);
    q.cost.push_back(0.0);
    q.col_lb.push_back(s.lb), q.col_ub.push_back(s.ub);
    q.is_int.push_back(1);
    if (!q.implied_int.empty()) q.implied_int.push_back(0);
    if (!q.implied_frac.empty()) q.implied_frac.push_back(kInf);
    q.row_lb.push_back(0.0), q.row_ub.push_back(0.0);
  }
  q.A = SparseMatrix::from_triplets(n + k, m + k, cols, rows, vals);
  return q;
}

Basis SumRoot::extended_basis() const {
  const size_t n = static_cast<size_t>(base->num_cols()), m = static_cast<size_t>(base->num_rows());
  Basis b;
  if (basis.status.size() != n + m) return b;
  b.status.reserve(n + m + 2 * sums.size());
  b.status.assign(basis.status.begin(), basis.status.begin() + static_cast<std::ptrdiff_t>(n));
  b.status.insert(b.status.end(), sums.size(), VarStatus::Basic);
  b.status.insert(b.status.end(), basis.status.begin() + static_cast<std::ptrdiff_t>(n), basis.status.end());
  b.status.insert(b.status.end(), sums.size(), VarStatus::AtLower);
  return b;
}

void SumRoot::extend(std::vector<double>& x) const {
  if (static_cast<Index>(x.size()) != base->num_cols()) return;
  std::vector<double> v;
  v.reserve(sums.size());
  for (const ColumnSum& s : sums) {
    double t = 0.0;
    for (const auto& [j, a] : s.terms) t += a * std::round(x[static_cast<size_t>(j)]);
    v.push_back(t);
  }
  x.insert(x.end(), v.begin(), v.end());
}

void SumRoot::restrict(std::vector<double>& x) const {
  if (static_cast<Index>(x.size()) > base->num_cols()) x.resize(static_cast<size_t>(base->num_cols()));
}

namespace {
// The members of SumColCounts, each with a count of the process at its place.
constexpr long long SumColCounts::* kCounts[] = {
    &SumColCounts::models,       &SumColCounts::columns,      &SumColCounts::restarts,       &SumColCounts::before,
    &SumColCounts::kept,         &SumColCounts::with_pc,      &SumColCounts::incumbents,     &SumColCounts::incumbents_held,
    &SumColCounts::record_reads, &SumColCounts::record_found, &SumColCounts::defined_won,    &SumColCounts::defined_models,
    &SumColCounts::defined_columns, &SumColCounts::winning_probes, &SumColCounts::went_on, &SumColCounts::went_on_sums};
std::atomic<long long> g_counts[std::size(kCounts)];
}  // namespace

SumColCounts sum_col_counts() {
  SumColCounts c;
  for (size_t k = 0; k < std::size(kCounts); ++k) c.*kCounts[k] = g_counts[k].load();
  return c;
}

void add_sum_col_counts(const SumColCounts& c) {
  for (size_t k = 0; k < std::size(kCounts); ++k) g_counts[k].fetch_add(c.*kCounts[k]);
}

}  // namespace milp
