#include "milp/cuts/pair_probe.hpp"

#include <algorithm>
#include <cmath>

#include "milp/core/interrupt.hpp"

namespace milp {

namespace {

constexpr double kFrac = 1e-6;             // a value this far from 0 and 1 is fractional
constexpr double kMinSum = 1.0 + 1e-5;     // the values of a pair worth a propagation add up to more

bool binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }

}  // namespace

PairProber::PairProber(const MipProblem& p)
    : p_(p), rows_(std::make_shared<const SparseMatrix>(p.A.transpose())), prop_(p, rows_), l1_(p.col_lb), u1_(p.col_ub),
      l2_(p.col_lb), u2_(p.col_ub), seed_(1), row_stamp_(static_cast<size_t>(p.num_rows()), 0),
      col_stamp_(2 * static_cast<size_t>(p.num_cols()), 0) {
  prop_.work_limit = std::max<long long>(2 * static_cast<long long>(p.A.index.size()), 100000);
  prop_.continuous = true;
  prop_.robust = prop_robust_enabled();
  const Index m = p.num_rows();
  const size_t rows = static_cast<size_t>(m);
  min_act_.assign(rows, 0.0), max_act_.assign(rows, 0.0), top_.assign(rows, 0.0);
  dmin_.assign(rows, 0.0), dmax_.assign(rows, 0.0);
  const SparseMatrix& R = *rows_;
  for (Index i = 0; i < m; ++i) {
    for (Index r = R.begin(i); r < R.end(i); ++r) {
      const Index j = R.index[r];
      const double a = R.value[r], lo = p.col_lb[j], hi = p.col_ub[j];
      min_act_[i] += a > 0 ? a * lo : a * hi;
      max_act_[i] += a > 0 ? a * hi : a * lo;
      top_[i] = std::max(top_[i], std::abs(a) * (hi - lo));
    }
  }
}

// The literals that, if true, make a row changed by the first literal tighten or fail: with the slack s that the bounds l1_
// and u1_ leave the row and the weights w = |a| (u - l), those of weight w_b with w_b + (the largest other weight) > s. Only
// a choice of what to propagate: the propagation decides.
void PairProber::firing(Index i, bool upper, std::vector<Index>& out, PairProbeStats& st) {
  const SparseMatrix& R = *rows_;
  const double s = upper ? p_.row_ub[i] - (min_act_[i] + dmin_[i]) : (max_act_[i] + dmax_[i]) - p_.row_lb[i];
  if (!(s < 2.0 * top_[i] * (1.0 + 1e-9))) return;  // also where s or an activity is not finite
  double w1 = 0.0, w2 = 0.0;
  Index at = -1;
  st.work += R.end(i) - R.begin(i);
  for (Index r = R.begin(i); r < R.end(i); ++r) {
    const Index j = R.index[r];
    const double w = std::abs(R.value[r]) * (u1_[j] - l1_[j]);
    if (w > w1) {
      w2 = w1, w1 = w, at = j;
    } else {
      w2 = std::max(w2, w);
    }
  }
  if (!(w1 + w2 > s)) return;
  for (Index r = R.begin(i); r < R.end(i); ++r) {
    const Index j = R.index[r];
    if (!binary(p_, j) || l1_[j] == u1_[j]) continue;
    if (!(std::abs(R.value[r]) + (j == at ? w2 : w1) > s + 1e-9 * (1.0 + std::abs(s)))) continue;
    const Index b = (R.value[r] > 0) == upper ? 2 * j : 2 * j + 1;
    if (col_stamp_[b] == gen_) continue;
    col_stamp_[b] = gen_;
    out.push_back(b);
  }
}

void PairProber::find(const double* x, const std::vector<Index>& firsts, long long work_limit,
                      std::vector<std::pair<Index, Index>>& out, PairProbeStats& st) {
  const auto value = [&](Index l) { return (l & 1) ? 1.0 - x[l / 2] : x[l / 2]; };
  // The larger values first. At least one literal of a pair is fractional unless both are at 1, and then the point itself
  // breaks a row under propagation.
  std::vector<Index> first;
  for (const Index j : firsts) {
    if (binary(p_, j) && x[j] > kFrac && x[j] < 1.0 - kFrac) first.push_back(2 * j), first.push_back(2 * j + 1);
  }
  std::stable_sort(first.begin(), first.end(), [&](Index a, Index b) { return value(a) > value(b); });
  st.work += 2 * static_cast<long long>(p_.num_cols());
  const long long end = st.work + work_limit;
  const auto set = [](std::vector<double>& lo, std::vector<double>& hi, Index l) { lo[l / 2] = hi[l / 2] = (l & 1) ? 0.0 : 1.0; };
  for (const Index a : first) {
    if (st.work > end || interrupted()) {
      st.capped = true;
      break;
    }
    const Index ja = a / 2;
    ++st.firsts;
    t1_.clear();
    seed_[0] = ja;
    set(l1_, u1_, a);
    const bool ok = prop_.propagate(l1_, u1_, seed_, t1_);
    st.work += prop_.last_work + 1;
    t1_.push_back(ja);
    std::sort(t1_.begin(), t1_.end());
    t1_.erase(std::unique(t1_.begin(), t1_.end()), t1_.end());
    if (ok) {  // else the literal fails alone: a fixing, which this loop has no use for
      for (const Index j : t1_) l2_[j] = l1_[j], u2_[j] = u1_[j];
      // The rows that the first literal changed, with their activities now.
      ++gen_;
      changed_.clear(), near_.clear();
      for (const Index j : t1_) {
        st.work += p_.A.end(j) - p_.A.begin(j);
        for (Index q = p_.A.begin(j); q < p_.A.end(j); ++q) {
          const Index i = p_.A.index[q];
          const double c = p_.A.value[q];
          if (row_stamp_[i] != gen_) row_stamp_[i] = gen_, dmin_[i] = dmax_[i] = 0.0, changed_.push_back(i);
          const double dl = l1_[j] - p_.col_lb[j], du = u1_[j] - p_.col_ub[j];
          dmin_[i] += c > 0 ? c * dl : c * du;
          dmax_[i] += c > 0 ? c * du : c * dl;
        }
      }
      for (const Index i : changed_) {
        if (is_finite(p_.row_ub[i])) firing(i, true, near_, st);
        if (is_finite(p_.row_lb[i])) firing(i, false, near_, st);
      }
      near_.erase(std::remove_if(near_.begin(), near_.end(), [&](Index b) { return !(value(a) + value(b) > kMinSum); }),
                  near_.end());
      std::stable_sort(near_.begin(), near_.end(), [&](Index u, Index v) { return value(u) > value(v); });
      for (const Index b : near_) {
        if (st.work > end) break;
        const Index jb = b / 2;
        const uint64_t key = static_cast<uint64_t>(std::min(a, b)) << 32 | static_cast<uint64_t>(std::max(a, b));
        if (!tried_.insert(key).second) continue;
        ++st.pairs;
        t2_.clear();
        seed_[0] = jb;
        set(l2_, u2_, b);
        const bool both = prop_.propagate(l2_, u2_, seed_, t2_);
        st.work += prop_.last_work + 1;
        t2_.push_back(jb);
        for (const Index j : t2_) l2_[j] = l1_[j], u2_[j] = u1_[j];
        if (!both) out.emplace_back(std::min(a, b), std::max(a, b));
      }
      for (const Index j : t1_) l2_[j] = p_.col_lb[j], u2_[j] = p_.col_ub[j];
    }
    for (const Index j : t1_) l1_[j] = p_.col_lb[j], u1_[j] = p_.col_ub[j];
  }
}

}  // namespace milp
