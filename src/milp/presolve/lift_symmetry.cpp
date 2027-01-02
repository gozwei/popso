#include "milp/presolve/lift_symmetry.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>

#include "milp/core/interrupt.hpp"
#include "milp/core/timer.hpp"
#include "milp/search/orbitope.hpp"
#include "milp/search/sst.hpp"
#include "milp/search/symmetry.hpp"

namespace milp {

namespace {

constexpr double kMinOrder = 2.0;  // log10 of the smallest group looked at
constexpr double kLoss = 1.0;      // log10 of the factor that counts as losing it
constexpr int kColourRounds = 3;   // column_colours
// The least that a generator costs a detection, per column, row and entry (3.0 to 9.8 on the 13 models of T-1322's trace).
constexpr long long kGeneratorWork = 3;

uint64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
uint64_t hash_double(double v) { return mix64(std::bit_cast<uint64_t>(v == 0.0 ? 0.0 : v)); }  // -0 is 0

bool binary(const MipProblem& p, Index j) { return p.is_int[j] && p.col_lb[j] == 0.0 && p.col_ub[j] == 1.0; }
bool zero_objective(const MipProblem& p) {
  return std::all_of(p.cost.begin(), p.cost.end(), [](double c) { return c == 0.0; });
}

// The symmetry-breaking rows that symmetry_rows (solver.cpp) has for columns of p that are not binary: on any orbit where p
// has no objective; with one none, or with MILP_SST_CONT=2 those on orbits of positions.
enum class Breaking { None, Positions, Any };
Breaking breaking_rows(const MipProblem& p, bool positions) {
  return zero_objective(p) ? Breaking::Any : positions ? Breaking::Positions : Breaking::None;
}

// What the search makes of a group g of p besides orbital branching: the entries of its packing orbitopes and those rows.
struct GroupUse {
  long long entries = 0, rows = 0;
  bool any() const { return entries > 0 || rows > 0; }
  bool more_than(const GroupUse& o) const { return entries > o.entries || rows > o.rows; }
};
// After time_left seconds *clock_stop is set, and the use is what was found until then.
GroupUse group_use(const MipProblem& p, const Symmetry& g, bool positions, double time_left, long long* work,
                   bool* clock_stop) {
  const Timer timer;
  GroupUse u;
  std::vector<char> used;
  for (const Orbitope& o : detect_packing_orbitopes(p, g, &used, false, work, time_left, clock_stop)) {
    u.entries += static_cast<long long>(o.rows) * o.cols;
  }
  const Breaking breaking = breaking_rows(p, positions);
  if (!*clock_stop && breaking != Breaking::None) {
    SstOptions so;
    so.mode = 3;
    so.positions = breaking == Breaking::Positions;
    so.time_limit = time_left - timer.elapsed();
    const SstResult r = sst_reductions(p, g, used, so);
    u.rows = static_cast<long long>(r.rows.size());
    *work += r.work;
    *clock_stop = r.clock_stop;
  }
  return u;
}

// A few rounds of colour refinement: a class of columns of one colour is a union of orbits of p's group.
std::vector<uint64_t> column_colours(const MipProblem& p, long long* work) {
  const Index n = p.num_cols(), m = p.num_rows();
  std::vector<uint64_t> col(n), row(m), sum(m);
  for (Index j = 0; j < n; ++j) {
    col[j] = mix64(hash_double(p.cost[j]) + 3 * hash_double(p.col_lb[j]) + 5 * hash_double(p.col_ub[j]) + (p.is_int[j] != 0));
  }
  for (Index i = 0; i < m; ++i) row[i] = mix64(hash_double(p.row_lb[i]) + 3 * hash_double(p.row_ub[i]));
  const long long nnz = p.A.nnz();
  for (int round = 0; round < kColourRounds; ++round) {
    std::fill(sum.begin(), sum.end(), 0);
    for (Index j = 0; j < n; ++j) {
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) sum[p.A.index[k]] += mix64(col[j] ^ hash_double(p.A.value[k]));
    }
    for (Index i = 0; i < m; ++i) row[i] = mix64(row[i] + sum[i]);
    for (Index j = 0; j < n; ++j) {
      uint64_t s = 0;
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) s += mix64(row[p.A.index[k]] ^ hash_double(p.A.value[k]));
      col[j] = mix64(col[j] + s);
    }
    *work += 3 * nnz + n + m;
  }
  return col;
}

// The columns whose classes could give the search such a use of p's group.
struct Useful {
  std::vector<Index> cls;  // by column its class (-1: of no use)
  bool rows = false;       // some of them for symmetry-breaking rows
  Index cols = 0;          // the others: the most columns that their orbitopes can have (0: none, else at least 2)
  bool any() const { return rows || cols > 0; }
};

// By the colours of column_colours.
//
// An orbitope's rows are orbits in packing rows of p (is_packing in orbitope.cpp), so there is a packing row with two
// entries of one class. All of them have the orbitope's number of columns, and the detection takes the columns that its
// generators move together for one orbitope, which in general are all: the sizes of the classes with two entries in a
// packing row have a common divisor. (Orbitopes of 5 and 7 columns side by side are missed, as they mostly are there.)
// A symmetry-breaking row needs a class of columns that are not binary; one on positions also an order row, so a row with a
// binary column and entries of both signs from the class.
Useful useful_classes(const MipProblem& p, const std::vector<uint64_t>& col, bool positions, long long* work) {
  const Index n = p.num_cols(), m = p.num_rows();
  Useful u;
  std::vector<Index>& cls = u.cls;
  cls.assign(n, -1);
  std::vector<Index> by(n), size;
  std::iota(by.begin(), by.end(), Index{0});
  std::sort(by.begin(), by.end(), [&](Index a, Index b) { return col[a] != col[b] ? col[a] < col[b] : a < b; });
  for (Index a = 0, e = 0; a < n; a = e) {
    for (e = a + 1; e < n && col[by[e]] == col[by[a]];) ++e;
    if (e - a < 2) continue;
    for (Index k = a; k < e; ++k) cls[by[k]] = static_cast<Index>(size.size());
    size.push_back(e - a);
  }
  const SparseMatrix R = p.A.transpose();
  std::vector<char> packs(size.size(), 0);
  Index most = 0;         // entries of one class in one packing row: an orbitope has one in each of its columns there
  std::vector<Index> in;  // the classes of the row's entries of which no two can be at 1
  for (Index i = 0; i < m; ++i) {
    if (!is_finite(p.row_ub[i])) continue;
    in.clear();
    bool nonneg = true;
    for (Index k = R.begin(i); k < R.end(i) && nonneg; ++k) {
      const Index j = R.index[k];
      nonneg = R.value[k] >= 0.0 && p.col_lb[j] >= 0.0;
      if (cls[j] >= 0 && p.is_int[j] && p.col_ub[j] <= 1.0 &&
          2.0 * R.value[k] > p.row_ub[i] + 1e-9 * (1.0 + std::abs(p.row_ub[i]))) {
        in.push_back(cls[j]);
      }
    }
    if (!nonneg) continue;
    std::sort(in.begin(), in.end());
    for (size_t k = 1, run = 1; k < in.size(); ++k) {
      run = in[k] == in[k - 1] ? run + 1 : 1;
      if (run >= 2) packs[in[k]] = 1, most = std::max(most, static_cast<Index>(run));
    }
  }
  Index divisor = 0;
  for (size_t c = 0; c < size.size(); ++c) {
    if (packs[c]) divisor = std::gcd(divisor, size[c]);
  }
  if (divisor >= 2) {
    for (u.cols = std::min(most, divisor); divisor % u.cols != 0;) --u.cols;
    u.cols = std::max(u.cols, Index{2});
  }
  const Breaking rows = breaking_rows(p, positions);
  std::vector<char> ordered(size.size(), rows == Breaking::Any);
  if (rows == Breaking::Positions) {
    std::vector<Index> up(size.size(), -1), down(size.size(), -1);  // by class the last row with such an entry
    for (Index i = 0; i < m; ++i) {
      in.clear();
      bool switched = false;
      for (Index k = R.begin(i); k < R.end(i); ++k) {
        const Index j = R.index[k];
        if (R.value[k] == 0.0) continue;
        if (binary(p, j)) {
          switched = true;
        } else if (cls[j] >= 0) {
          (R.value[k] > 0.0 ? up : down)[cls[j]] = i;
          if (up[cls[j]] == down[cls[j]]) in.push_back(cls[j]);
        }
      }
      for (Index c : in) ordered[c] = ordered[c] || switched;
    }
    *work += p.A.nnz() + m;
  }
  for (Index j = 0; j < n; ++j) {
    if (cls[j] < 0) continue;
    const bool breaking = ordered[cls[j]] && !binary(p, j);
    u.rows = u.rows || breaking;
    if (!breaking && !(divisor >= 2 && packs[cls[j]])) cls[j] = -1;
  }
  *work += 5 * p.A.nnz() + n * std::bit_width(static_cast<uint64_t>(n)) + m;
  return u;
}

// Value 3's first test: useful_classes' own, on the classes that half a round of those colours leaves (a column's data with
// the sides and coefficients of its rows), in one pass over the entries and with an end at the first class that settles it.
// False: they give the search no use. They are unions of the classes of column_colours, so one that joins columns of different
// kinds can hide a divisor that value 2 finds; it did on no model that value 2 acts on.
bool may_have_use(const MipProblem& p, bool positions, long long* work) {
  const Index n = p.num_cols(), m = p.num_rows();
  std::vector<uint64_t> side(m), col(n);
  std::vector<char> packing(m);  // an upper side, and no entry or lower bound below 0
  for (Index i = 0; i < m; ++i) {
    side[i] = mix64(hash_double(p.row_lb[i]) + 3 * hash_double(p.row_ub[i]));
    packing[i] = is_finite(p.row_ub[i]);
  }
  uint64_t own = 0, coef = hash_double(0.0);
  double last = 0.0;  // coef: its hash
  for (Index j = 0; j < n; ++j) {
    if (j == 0 || p.cost[j] != p.cost[j - 1] || p.col_lb[j] != p.col_lb[j - 1] || p.col_ub[j] != p.col_ub[j - 1] ||
        p.is_int[j] != p.is_int[j - 1]) {
      own = mix64(hash_double(p.cost[j]) + 3 * hash_double(p.col_lb[j]) + 5 * hash_double(p.col_ub[j]) + (p.is_int[j] != 0));
    }
    uint64_t s = own;
    for (Index k = p.A.begin(j); k < p.A.end(j); ++k) {
      const double v = p.A.value[k];
      if (v != last) last = v, coef = hash_double(v);
      s += mix64(side[p.A.index[k]] ^ coef);
      if (v < 0.0 || p.col_lb[j] < 0.0) packing[p.A.index[k]] = 0;
    }
    col[j] = mix64(s);
  }
  *work += 2 * p.A.nnz() + 6 * static_cast<long long>(n) + 4 * static_cast<long long>(m);

  std::vector<Index> table(std::bit_ceil(2 * static_cast<size_t>(n) + 1), -1), cls(n), first, size;
  for (Index j = 0; j < n; ++j) {
    size_t h = col[j] & (table.size() - 1);
    while (table[h] >= 0 && col[first[table[h]]] != col[j]) h = (h + 1) & (table.size() - 1);
    if (table[h] < 0) table[h] = static_cast<Index>(first.size()), first.push_back(j), size.push_back(0);
    cls[j] = table[h], ++size[cls[j]];
  }
  const Index classes = static_cast<Index>(first.size());
  const Breaking rows = breaking_rows(p, positions);
  if (rows == Breaking::Any) {
    for (Index c = 0; c < classes; ++c) {
      if (size[c] >= 2 && !binary(p, first[c])) return true;
    }
  }
  std::vector<Index> start(classes + 1, 0), by(n), seen(m, -1);
  std::partial_sum(size.begin(), size.end(), start.begin() + 1);
  for (Index j = 0; j < n; ++j) by[start[cls[j]]++] = j;  // start[c] is now the end of class c
  if (rows == Breaking::Positions) {
    std::vector<Index> down(m, -1);  // as seen, of the entries below 0
    std::vector<char> switched;      // the rows with a binary column
    for (Index c = 0; c < classes; ++c) {
      if (size[c] < 2 || binary(p, first[c])) continue;
      for (Index a = start[c] - size[c]; a < start[c]; ++a) {
        for (Index k = p.A.begin(by[a]); k < p.A.end(by[a]); ++k) {
          const Index i = p.A.index[k];
          ++*work;
          if (p.A.value[k] == 0.0) continue;
          (p.A.value[k] > 0.0 ? seen : down)[i] = c;
          if (seen[i] != down[i]) continue;
          if (switched.empty()) {
            switched.assign(m, 0);
            for (Index j = 0; j < n; ++j) {
              for (Index e = p.A.begin(j); e < p.A.end(j) && binary(p, j); ++e) switched[p.A.index[e]] = 1;
            }
            *work += p.A.nnz() + n;
          }
          if (switched[i]) return true;
        }
      }
    }
    std::fill(seen.begin(), seen.end(), -1);
  }
  Index divisor = 0;
  for (Index c = 0; c < classes && divisor != 1; ++c) {
    if (size[c] < 2 || !p.is_int[first[c]] || p.col_ub[first[c]] > 1.0) continue;
    bool packs = false;
    for (Index a = start[c] - size[c]; a < start[c] && !packs; ++a) {
      for (Index k = p.A.begin(by[a]); k < p.A.end(by[a]) && !packs; ++k) {
        const Index i = p.A.index[k];
        ++*work;
        if (!packing[i] || !(2.0 * p.A.value[k] > p.row_ub[i] + 1e-9 * (1.0 + std::abs(p.row_ub[i])))) continue;
        packs = seen[i] == c;
        seen[i] = c;
      }
    }
    if (packs) divisor = std::gcd(divisor, size[c]);
  }
  return divisor >= 2;
}

// Whether two columns of one class have different colours.
bool splits(const std::vector<Index>& cls, const std::vector<uint64_t>& colour) {
  std::vector<Index> first(cls.size(), -1);
  for (Index j = 0; j < static_cast<Index>(cls.size()); ++j) {
    if (cls[j] < 0) continue;
    Index& f = first[cls[j]];
    if (f < 0) f = j;
    if (colour[j] != colour[f]) return true;
  }
  return false;
}

}  // namespace

std::vector<size_t> lift_order(const ProbingResult& pr) {
  std::vector<size_t> order(pr.lifts.size());
  for (size_t t = 0; t < order.size(); ++t) order[t] = t;
  std::stable_sort(order.begin(), order.end(), [&](size_t u, size_t v) {
    const ProbingResult::Lift &a = pr.lifts[u], &b = pr.lifts[v];
    return a.fill != b.fill ? !a.fill : (a.fill && a.score > b.score);
  });
  return order;
}

MipProblem with_lifts(const MipProblem& q, const ProbingResult& pr, const std::vector<size_t>& order, size_t count) {
  const Index m = q.num_rows();
  std::vector<const ProbingResult::Lift*> lift(m, nullptr);  // the row's lifting (at most one)
  for (size_t k = 0; k < count; ++k) lift[pr.lifts[order[k]].row] = &pr.lifts[order[k]];
  std::vector<double> coef(m, 0.0), amax(m, 0.0);  // of the lifted rows: the lifted column's entry, the largest one
  std::vector<Index> tc, tr;
  std::vector<double> tv;
  for (Index j = 0; j < q.num_cols(); ++j) {
    for (Index p = q.A.begin(j); p < q.A.end(j); ++p) {
      const Index i = q.A.index[p];
      if (lift[i]) amax[i] = std::max(amax[i], std::abs(q.A.value[p]));
      if (lift[i] && lift[i]->col == j) {
        coef[i] = q.A.value[p];
      } else {
        tc.push_back(j), tr.push_back(i), tv.push_back(q.A.value[p]);
      }
    }
  }
  MipProblem l = q;
  for (Index i = 0; i < m; ++i) {
    if (!lift[i]) continue;
    // As PresolveWork::apply_lifts, in <= form: c x + ... <= b.
    const ProbingResult::Lift& f = *lift[i];
    const double s = f.upper ? 1.0 : -1.0;
    double& side = f.upper ? l.row_ub[i] : l.row_lb[i];
    double c = s * coef[i] + (f.one ? f.delta : -f.delta), b = s * side - (f.one ? 0.0 : f.delta);
    if (std::abs(c) <= 1e-9 * amax[i]) {
      if (c < 0.0) b -= c;
      c = 0.0;
    }
    side = s * b;
    if (c != 0.0) tc.push_back(f.col), tr.push_back(i), tv.push_back(s * c);
  }
  l.A = SparseMatrix::from_triplets(q.num_cols(), m, tc, tr, tv);
  return l;
}

LiftChoice choose_lifts(const MipProblem& q, const ProbingResult& pr, const std::vector<size_t>& order, long long max_fill,
                        double time_left, int value, bool positions) {
  const Timer timer;
  const bool used_only = value >= 2;
  LiftChoice r;
  for (; r.under_cap < order.size(); ++r.under_cap) {
    const bool fill = pr.lifts[order[r.under_cap]].fill;
    if (fill && max_fill <= 0) break;
    max_fill -= fill;
  }
  r.take = r.under_cap;
  if (order.empty() || !(time_left > 0.0)) return r;
  auto late = [&] {
    r.clock_stop = r.clock_stop || (is_finite(time_left) && (timer.elapsed() > time_left || interrupted()));
    return r.clock_stop;
  };
  if (value == 3) {  // 2 an entry, and up to 1 more
    r.no_use = !may_have_use(q, positions, &r.work);
    if (r.no_use || late()) return r;
  }
  if (used_only) {  // whether a detection could lead to anything: 14 an entry, and 13 more with the liftings under the cap
    const Useful useful = useful_classes(q, column_colours(q, &r.work), positions, &r.work);
    r.no_use = !useful.any();
    if (r.no_use || late()) return r;
    const long long size = static_cast<long long>(q.num_cols()) + q.num_rows() + q.A.nnz();
    if (value == 3 && !useful.rows &&
        (useful.cols - 1) * kGeneratorWork * size > symmetry_work_limit(size + q.A.nnz())) {
      r.too_large = true;
      return r;
    }
    r.work += 4 * q.A.nnz();
    if (r.under_cap == 0 || !splits(useful.cls, column_colours(with_lifts(q, pr, order, r.under_cap), &r.work))) return r;
    if (late()) return r;
  }
  struct Order {
    double log10 = 0.0;
    bool partial = false;  // the detection stopped early: the group's order is at least this
    GroupUse use;          // used_only: of the groups that count
  };
  auto detect = [&](const MipProblem& p, bool with_use) {
    SymmetryOptions so;
    so.time_limit = std::max(0.0, time_left - timer.elapsed());
    const Symmetry g = detect_symmetry(p, so);
    r.work += g.work;
    r.clock_stop = r.clock_stop || (g.aborted && !g.work_stop);
    Order o{g.log10_order(), g.aborted, {}};
    if (with_use && !r.clock_stop) {
      o.use = group_use(p, g, positions, time_left - timer.elapsed(), &r.work, &r.clock_stop);
    }
    return o;
  };
  // A partial group of q serves as it is: what is lost of it is lost of the whole group.
  const Order before = detect(q, used_only);
  r.order_before = r.order_capped = r.order_taken = before.log10;
  if (r.clock_stop) return r;
  if (r.order_before < kMinOrder) {
    r.no_group = true;
    return r;
  }
  if (used_only && !before.use.any()) {
    r.no_use = true;
    return r;
  }
  auto order_with = [&](size_t count) { return count == 0 ? before : detect(with_lifts(q, pr, order, count), used_only); };
  auto lost = [&](const Order& after) { return !after.partial && after.log10 <= r.order_before - kLoss; };
  const Order capped = order_with(r.under_cap);
  r.order_capped = r.order_taken = capped.log10;
  if (r.clock_stop || !lost(capped)) return r;
  if (used_only && !before.use.more_than(capped.use)) return r;
  r.acts = true;
  auto tied = [&](size_t k) {  // the cap's order cannot tell liftings k - 1 and k apart
    const ProbingResult::Lift &a = pr.lifts[order[k - 1]], &b = pr.lifts[order[k]];
    return a.fill && b.fill && std::abs(a.score - b.score) <= 1e-9 * std::abs(a.score);
  };
  if (r.take < order.size()) {
    while (r.take > 0 && tied(r.take)) --r.take;
  }
  Order taken = capped;
  if (r.take < r.under_cap) taken = order_with(r.take);
  r.order_taken = taken.log10;
  // used_only: none also where this detection stopped before it showed more use than there is under the cap (choose_lifts in
  // the header).
  if (lost(taken) || (used_only && !taken.use.more_than(capped.use))) r.take = 0, r.order_taken = r.order_before;
  return r;
}

}  // namespace milp
