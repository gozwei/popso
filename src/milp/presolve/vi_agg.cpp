#include "milp/presolve/vi_agg.hpp"

#include "milp/presolve/literal_cliques.hpp"
#include "milp/presolve/vi_prop.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace milp {

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kBigSide = 1e9;     // sides and bounds beyond it are left alone
constexpr double kMaxSpread = 1e3;   // of y's coefficients in the rows of one merge

bool binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }

// "Literal lit is true, so y >= bound" from the row  a y + d x >= b, a > 0 (y mirrored for an upper bound).
struct Imp {
  Index y;      // 2 column + (upper)
  Index lit;
  double gain;  // bound - c
  double at;    // the row's side less x's term where the literal is true: bound = at / a
  double a;
  Index row;
  bool goes;    // the row has no other side
};

}  // namespace

ViAggResult find_vi_merges(const MipProblem& p, const ViAggOptions& opt) {
  ViAggResult res;
  const Index n = p.num_cols(), m = p.num_rows();
  const SparseMatrix R = p.A.transpose();
  long long limit = opt.work_limit > 0 ? opt.work_limit : 20000000LL + 100LL * p.A.nnz();
  long long& work = res.work;
  if (opt.row_worth > 0) work += static_cast<long long>(p.A.nnz()) + m;  // the copy by rows and the pass over it
  const bool broken = (vi_debug_broken() & 1) != 0;
  auto carry = [&](Index i) { return opt.carry ? (*opt.carry)[i] : 0.0; };

  // The implications of the rows with two entries.
  std::vector<Imp> imps;
  auto add_row = [&](Index i, Index y, double ay, Index x, double ax) {
    bool any = false;
    for (int side = 0; side < 2; ++side) {
      const double b0 = side == 0 ? p.row_lb[i] : p.row_ub[i];
      if (!is_finite(b0) || std::abs(b0) > kBigSide) continue;
      // Lower bound of y from a lower side with a positive coefficient or an upper side with a negative one.
      const bool lower = (side == 0) == (ay > 0.0);
      const double c = lower ? p.col_lb[y] : -p.col_ub[y];
      if (!is_finite(c) || std::abs(c) > kBigSide) continue;
      // s (ay y + ax x) >= s b0, and y = -y' for an upper bound: a = |ay|.
      const double s = side == 0 ? 1.0 : -1.0;
      const double a = std::abs(ay), d = s * ax, b = s * b0;
      const double v0 = b / a, v1 = (b - d) / a;
      const double size = std::max({1.0, std::abs(c), std::abs(v0), std::abs(v1)});
      const double low = c + 8.0 * kEps * size;  // the value that the other literal may have
      const double gain_min = c + 1e-9 * size;
      const bool one = v1 > gain_min && v0 <= low, zero = v0 > gain_min && v1 <= low;
      if (one == zero) continue;
      double v = one ? v1 : v0;
      // An integer y: the bound rounded up, past the tolerance the row is read with.
      if (p.is_int[y] && std::abs(v) < kBigSide) v = std::max(v, std::ceil(v - std::max(1e-6, (1e-6 + carry(i)) / a)));
      const double other = side == 0 ? p.row_ub[i] : p.row_lb[i];
      imps.push_back({2 * y + (lower ? 0 : 1), 2 * x + (one ? 1 : 0), v - c, v == (one ? v1 : v0) ? (one ? b - d : b) : v * a,
                      a, i, !is_finite(other)});
      any = true;
    }
    return any;
  };
  for (Index i = 0; i < m; ++i) {
    if (R.end(i) - R.begin(i) != 2) continue;
    work += 2;
    const Index k = R.begin(i);
    const Index u = R.index[k], v = R.index[k + 1];
    const double au = R.value[k], av = R.value[k + 1];
    if (au == 0.0 || av == 0.0 || p.col_lb[u] == p.col_ub[u] || p.col_lb[v] == p.col_ub[v]) continue;
    if (p.row_lb[i] == p.row_ub[i]) continue;
    const bool bu = binary(p, u), bv = binary(p, v);
    bool any = false;
    if (opt.binary_targets) {
      if (bu && bv) {
        any = add_row(i, u, au, v, av);
        any = add_row(i, v, av, u, au) || any;
      }
    } else if (bu != bv) {
      any = bv ? add_row(i, u, au, v, av) : add_row(i, v, av, u, au);
    }
    res.bound_rows += any;
  }
  // By column side, largest gain first.
  std::sort(imps.begin(), imps.end(), [](const Imp& s, const Imp& t) {
    if (s.y != t.y) return s.y < t.y;
    if (s.gain != t.gain) return s.gain > t.gain;
    return s.row < t.row;
  });
  work += 4 * static_cast<long long>(imps.size());

  // The literals that matter: those of column sides with two implications or more.
  std::vector<char> need(2 * static_cast<size_t>(n), 0);
  for (size_t s = 0, e = 0; s < imps.size(); s = e) {
    while (e < imps.size() && imps[e].y == imps[s].y) ++e;
    if (e - s < 2) continue;
    ++res.sides;
    for (size_t k = s; k < e; ++k) need[imps[k].lit] = 1;
  }
  if (res.sides == 0) return res;
  if (opt.row_worth > 0) {
    // At best every row at such a column side goes, each merge putting one back, and no merge is larger than its side.
    std::vector<char> usable(static_cast<size_t>(m), 0);
    Index rows = 0, longest = 0;
    for (size_t s = 0, e = 0; s < imps.size(); s = e) {
      while (e < imps.size() && imps[e].y == imps[s].y) ++e;
      if (e - s < 2) continue;
      longest = std::max(longest, static_cast<Index>(e - s));
      for (size_t k = s; k < e; ++k) {
        if (imps[k].goes && !usable[imps[k].row]) usable[imps[k].row] = 1, ++rows;
      }
    }
    work += static_cast<long long>(imps.size());
    res.best_rows = rows - (rows + longest - 1) / longest;
    limit = std::min(limit, opt.row_worth * res.best_rows);
    if (work + p.A.nnz() > limit) {
      res.too_dear = true;
      return res;
    }
  }

  // The cliques among them.
  LiteralCliques cl;
  if (!collect_literal_cliques(p, R, &need, opt.carry, opt.conflicts, limit, work, cl)) res.stopped = true;
  const std::vector<size_t>&cstart = cl.start, &lstart = cl.of_start, &lq = cl.of;
  const std::vector<Index>& clit = cl.lits;
  const size_t nq = cl.size();
  res.cliques = static_cast<long long>(nq);
  if (nq == 0) return res;

  // Per column side the greedy cover. state: an implication is left (0), in the present merge (1) or done (2).
  std::vector<Index> left(nq, 0);                               // per clique: the column side's implications left
  std::vector<Index> of(2 * static_cast<size_t>(n), -1);        // literal -> its first implication of the column side
  std::vector<char> state;
  std::vector<size_t> in, again;
  // grow: per literal the last join that met it, and how many of the present merge's did.
  std::vector<size_t> seen_at(opt.grow ? 2 * static_cast<size_t>(n) : 0, 0), near(seen_at.size(), 0);
  std::vector<char> row_used(opt.binary_targets ? static_cast<size_t>(m) : 0, 0);
  size_t tick = 0;
  for (size_t s = 0, e = 0; s < imps.size() && !res.stopped; s = e) {
    while (e < imps.size() && imps[e].y == imps[s].y) ++e;
    if (e - s < 2) continue;
    state.assign(e - s, 0);
    again.clear();
    auto count = [&](size_t k, Index by) {
      const Index l = imps[k].lit;
      work += 1 + static_cast<long long>(lstart[l + 1] - lstart[l]);
      for (size_t t = lstart[l]; t < lstart[l + 1]; ++t) left[lq[t]] += by;
    };
    for (size_t k = s; k < e; ++k) {
      if (!row_used.empty() && row_used[imps[k].row]) {
        state[k - s] = 2;
        continue;
      }
      if (of[imps[k].lit] >= 0) {
        // A second row with the same literal, no stronger than the first: it goes with that one (below).
        state[k - s] = 2;
        again.push_back(k);
        continue;
      }
      of[imps[k].lit] = static_cast<Index>(k - s);
      count(k, 1);
    }
    bool merged = false;
    for (size_t k = s; k < e; ++k) {
      if (state[k - s] != 0) continue;
      if (work > limit) {
        res.stopped = true;
        break;
      }
      const Index l = imps[k].lit;
      size_t best = nq;
      for (size_t t = lstart[l]; t < lstart[l + 1]; ++t) {
        const size_t q = lq[t];
        if (left[q] >= 2 && (best == nq || left[q] > left[best])) best = q;
      }
      if (best == nq) {
        state[k - s] = 2;
        count(k, -1);
        continue;
      }
      in.clear();
      work += static_cast<long long>(cstart[best + 1] - cstart[best]);
      for (size_t t = cstart[best]; t < cstart[best + 1]; ++t) {
        const Index o = of[clit[t]];
        if (o >= 0 && state[o] == 0) state[o] = 1, in.push_back(s + static_cast<size_t>(o));
      }
      if (opt.grow) {
        // Further implications left, largest gain first, whose literal shares a clique with every member's: per literal
        // the members that it shares one with are counted as they join. The limit is looked at before each clique read: a
        // join that it cuts short, or leaves out, counts too few, so that nothing more joins.
        const size_t base = ++tick;
        const auto join = [&](Index lv) {
          ++tick;
          work += static_cast<long long>(lstart[lv + 1] - lstart[lv]);
          for (size_t t = lstart[lv]; t < lstart[lv + 1] && work <= limit; ++t) {
            const size_t q = lq[t];
            if (left[q] < 2) continue;
            work += static_cast<long long>(cstart[q + 1] - cstart[q]);
            for (size_t w = cstart[q]; w < cstart[q + 1]; ++w) {
              const Index l2 = clit[w], o = of[l2];
              if (o < 0 || state[o] != 0 || seen_at[l2] == tick) continue;
              if (seen_at[l2] < base) near[l2] = 0;
              seen_at[l2] = tick, ++near[l2];
            }
          }
        };
        for (const size_t u : in) {
          if (work > limit) break;
          join(imps[u].lit);
        }
        work += static_cast<long long>(e - s);
        for (size_t u = s; u < e && work <= limit; ++u) {
          const Index lu = imps[u].lit;
          if (state[u - s] != 0 || seen_at[lu] < base || near[lu] != in.size()) continue;
          state[u - s] = 1, in.push_back(u);
          join(lu);
        }
        if (work > limit) res.stopped = true;  // this merge is still made: a clique, if not the largest
      }
      std::sort(in.begin(), in.end());
      // y's coefficient: the largest of the members'. Rows whose coefficients are far apart do not share a row: one far
      // above the first member's waits for a merge of its own, and so does one far below the largest that is left.
      double scale = 0.0;
      const auto leave = [&](auto&& far) {
        in.erase(std::remove_if(in.begin(), in.end(),
                                [&](size_t u) {
                                  if (!far(imps[u].a)) return false;
                                  state[u - s] = 0;
                                  return true;
                                }),
                 in.end());
      };
      leave([&](double a) { return a > imps[k].a * kMaxSpread; });
      for (const size_t u : in) scale = std::max(scale, imps[u].a);
      leave([&](double a) { return a * kMaxSpread < scale; });  // never the first member
      ViMerge mg;
      const Index y = imps[s].y >> 1;
      mg.col = y;
      mg.lower = !(imps[s].y & 1);
      const double c = mg.lower ? p.col_lb[y] : -p.col_ub[y];
      double side = scale * c, size = std::abs(scale * c);
      for (const size_t u : in) {
        state[u - s] = 2;
        count(u, -1);
        const Imp& im = imps[u];
        // scale (bound - c), exact where the row has this scale and c is 0.
        double w = (im.a == scale ? im.at : scale * (im.at / im.a)) - scale * c;
        if (broken) w *= 1.5;
        size = std::max(size, std::abs(im.at) * (scale / im.a));
        if (im.lit & 1) {
          mg.terms.push_back({im.lit >> 1, -w});
        } else {
          mg.terms.push_back({im.lit >> 1, w});
          side += w;
        }
        mg.rows.push_back(im.row);
        mg.gone += im.goes;
        mg.carry = std::max(mg.carry, carry(im.row) * (scale / im.a));
        mg.stretch = std::max(mg.stretch, scale / im.a);
      }
      // Second rows with a member's literal.
      for (const size_t u : again) {
        const Index o = of[imps[u].lit];
        if (imps[u].a > scale || imps[u].a * kMaxSpread < scale) continue;
        if (!std::binary_search(in.begin(), in.end(), s + static_cast<size_t>(o))) continue;
        if (!row_used.empty() && row_used[imps[u].row]) continue;
        mg.rows.push_back(imps[u].row);
        mg.gone += imps[u].goes;
        mg.carry = std::max(mg.carry, carry(imps[u].row) * (scale / imps[u].a));
        mg.stretch = std::max(mg.stretch, scale / imps[u].a);
      }
      work += static_cast<long long>(e - k + again.size());
      if (in.size() < 2 || mg.gone < 2) continue;
      // The rows that go have two entries each; one of them comes back with y and a term per member.
      const long long fewer = 2LL * mg.gone - static_cast<long long>(in.size()) - 1;
      if (opt.row_worth > 0 && fewer < 0) {
        ++res.adding;
        continue;
      }
      res.entries += fewer;
      mg.scale = scale;
      mg.side = side;
      mg.round = 4.0 * kEps * static_cast<double>(in.size() + 1) * size;
      if (!mg.lower) {  // y mirrored back:  scale (-y) + terms >= side
        mg.side = -mg.side;
        for (auto& [x, v] : mg.terms) v = -v;
      }
      merged = true;
      res.replaced += static_cast<long long>(mg.rows.size());
      res.gone += mg.gone;
      res.largest = std::max(res.largest, static_cast<Index>(in.size()));
      if (!row_used.empty()) {
        for (const Index i : mg.rows) row_used[i] = 1;
      }
      res.merges.push_back(std::move(mg));
    }
    if (merged) ++((imps[s].y & 1) ? res.merged_upper : res.merged_lower);
    for (size_t k = s; k < e; ++k) {
      if (state[k - s] != 2) state[k - s] = 2, count(k, -1);
      of[imps[k].lit] = -1;
    }
  }
  if (opt.row_worth > 0 && opt.row_worth * (res.gone - static_cast<long long>(res.merges.size())) < work) {
    res.unpaid = static_cast<Index>(res.merges.size());
    res.merges.clear();
    res.merged_lower = res.merged_upper = res.largest = 0;
    res.replaced = res.gone = res.entries = 0;
  }
  return res;
}

}  // namespace milp
