// MILP_LP_PIVOT_MASK (T-1074): the row-wise scatter of a pivot row that is read for the nonbasic columns only drops the
// basic ones by whole words of 64 columns. Nothing else may change: the list of nonbasic columns in the order of their
// first touch, their values, the number of columns touched (the work count) and the norm of rho are compared bit for bit
// with the ordinary scatter, on rows made here (with variants that are wrong on purpose and must be caught) and in whole
// LPs and searches.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/memory.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/lp/pivot_mask.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

uint64_t bits(double v) { return std::bit_cast<uint64_t>(v); }
std::size_t at(Index i) { return static_cast<std::size_t>(i); }

// Rows of n structural columns; row i has the logical column n + i.
struct Rows {
  Index n = 0;
  std::vector<Index> start{0}, index;
  std::vector<double> value;
  Index m() const { return static_cast<Index>(start.size()) - 1; }
  void add(const std::vector<std::pair<Index, double>>& row) {
    for (const auto& [j, v] : row) index.push_back(j), value.push_back(v);
    start.push_back(static_cast<Index>(index.size()));
  }
};

using Rho = std::vector<std::pair<Index, double>>;  // rows and multipliers, in their order

struct Outcome {
  std::vector<Index> list;       // nonbasic columns in the order of their first touch
  std::vector<uint64_t> values;  // of the list, by bits
  Index all = 0;                 // columns touched
  double sq = 0.0;
  bool same(const Outcome& o) const {
    return list == o.list && values == o.values && all == o.all && bits(sq) == bits(o.sq);
  }
  // As a ratio test with equal ratios does it: the largest entry, the first of equal ones in the list.
  Index pick() const {
    Index best = -1;
    double most = 0.0;
    for (std::size_t t = 0; t < list.size(); ++t) {
      const double a = std::abs(std::bit_cast<double>(values[t]));
      if (a > most) most = a, best = list[t];
    }
    return best;
  }
};

// The definition, with sets instead of marks. ZeroIsNew takes a column whose sum is zero for one not touched yet (it is
// listed again), ZeroIsGone leaves the sums that cancel out of the list: both wrong.
enum class Plain { Right, ZeroIsNew, ZeroIsGone };

Outcome ordinary(const Rows& a, const std::vector<char>& basic, const Rho& rho, Plain kind = Plain::Right) {
  Outcome o;
  std::vector<double> row(at(a.n + a.m()), 0.0);
  std::vector<char> seen(row.size(), 0);
  std::vector<Index> list;
  const auto touch = [&](Index j) {
    const bool fresh = kind == Plain::ZeroIsNew ? row[at(j)] == 0.0 : !seen[at(j)];
    if (fresh) {
      ++o.all;
      if (!basic[at(j)]) list.push_back(j);
    }
    seen[at(j)] = 1;
  };
  for (const auto& [i, r] : rho) {
    if (r == 0.0) continue;
    o.sq += r * r;
    for (Index p = a.start[at(i)]; p < a.start[at(i) + 1]; ++p) {
      const Index j = a.index[at(p)];
      touch(j);
      row[at(j)] = row[at(j)] + r * a.value[at(p)];
    }
    touch(a.n + i);
    row[at(a.n + i)] = r;
  }
  for (const Index j : list) {
    if (kind == Plain::ZeroIsGone && row[at(j)] == 0.0) continue;
    o.list.push_back(j), o.values.push_back(bits(row[at(j)]));
  }
  return o;
}

// The scatter with masks as DualSimplex::masked_pivot_row runs it, one generation after another on the same arrays.
struct Masked {
  pivotmask::RowMasks masks;
  std::vector<double> row;
  std::vector<uint32_t> mark;
  std::vector<Index> list;
  uint32_t gen = 0;
  pivotmask::Tally tally;
  bool ran = false;  // the last row was made with masks

  template <pivotmask::Variant V = pivotmask::Variant::Right>
  Outcome operator()(const Rows& a, const std::vector<char>& basic, const Rho& rho) {
    const std::size_t total = at(a.n + a.m());
    if (row.size() != total) {
      // Old values are garbage for a new row: NaN shows any that is read.
      row.assign(total, std::numeric_limits<double>::quiet_NaN());
      mark.assign(total, 0);
      list.assign(total + 1, -1);
      gen = 0;
      masks.new_stamps();
    }
    ++gen;
    ran = masks.ready(a.m(), a.n, a.start.data(), a.index.data(), [&](Index j) { return basic[at(j)] != 0; });
    if (!ran) return ordinary(a, basic, rho);
    Outcome o;
    Index listed = 0;
    for (const auto& [i, r] : rho) {
      if (r == 0.0) continue;
      o.sq += r * r;
      masks.scatter<true, V>(i, r, gen, a.index.data(), a.value.data(), row.data(), mark.data(), list.data(), listed, o.all,
                             &tally);
      row[at(a.n + i)] = r;
      mark[at(a.n + i)] = gen;
      list[at(listed)] = a.n + i;
      listed += !basic[at(a.n + i)];
      ++o.all;
    }
    for (Index t = 0; t < listed; ++t) {
      const Index j = list[at(t)];
      o.list.push_back(j), o.values.push_back(bits(row[at(j)]));
      CHECK_EQ(mark[at(j)], gen);
    }
    return o;
  }
};

// Rows of strips, short pieces, repeated columns and columns out of order over a few words; small values that cancel, zeros
// of both signs among them.
std::vector<std::pair<Index, double>> random_row(std::mt19937_64& rng, Index n) {
  static constexpr double kValues[] = {1.0, -1.0, 1.0, -1.0, 2.0, -2.0, 0.5, 0.1, -0.3, 0.0, -0.0, 4.9e-324};
  const auto upto = [&](Index k) { return static_cast<Index>(rng() % static_cast<uint64_t>(k)); };
  std::vector<std::pair<Index, double>> row;
  const auto put = [&](Index j) { row.emplace_back(j, kValues[rng() % std::size(kValues)]); };
  const Index pieces = upto(6);
  for (Index k = 0; k < pieces; ++k) {
    Index j = upto(n);
    switch (rng() % 5) {
      case 0:  // next to each other, over the end of a word too
        for (Index left = 1 + upto(40); left > 0 && j < n; --left) put(j++);
        break;
      case 1:  // increasing with gaps
        for (Index left = 1 + upto(20); left > 0 && j < n; --left) put(j), j += 1 + upto(5);
        break;
      case 2:  // decreasing
        for (Index left = 1 + upto(8); left > 0 && j >= 0; --left) put(j--);
        break;
      case 3:  // one column again and again, inside a strip
        for (Index left = 1 + upto(6); left > 0 && j + 5 < n; --left) put(j), put(j + 2), put(j + 3), put(j + 5);
        break;
      default: put(j);
    }
  }
  return row;
}

// The switch (and the counts, or the check beside the ordinary scatter) for the scope.
struct Switch {
  Switch(int mode, int debug) { DualSimplex::set_pivot_mask_mode(mode, debug); }
  ~Switch() { DualSimplex::set_pivot_mask_mode(-1, -1); }
};

pivotmask::Counts counts() { return DualSimplex::check_counts().mask; }
pivotmask::Counts since(const pivotmask::Counts& a) {
  pivotmask::Counts c = counts();
  c.add(a, -1);
  return c;
}

// Blocks of columns next to each other, each with its own covering rows, and a few rows with one column of every block: a
// row of the basis' inverse stays in a few blocks, so the pivot rows are made by the scatter. ties: costs and entries are
// equal, so that ratios are.
struct Blocks {
  Index n = 0, m = 0;
  std::vector<double> cost, lb, ub, lo, hi, value;
  std::vector<Index> col, row;
  SparseMatrix matrix() const { return SparseMatrix::from_triplets(n, m, col, row, value); }
};

Blocks blocks(uint64_t seed, Index count, Index rows, Index cols, Index links, bool ties) {
  std::mt19937_64 rng(seed);
  Blocks b;
  b.n = count * cols, b.m = count * rows + links;
  for (Index j = 0; j < b.n; ++j) {
    b.cost.push_back(ties ? 1.0 : static_cast<double>(1 + rng() % 50));
    b.lb.push_back(0.0), b.ub.push_back(static_cast<double>(1 + rng() % 3));
  }
  std::vector<double> sum(at(b.m), 0.0);
  const auto put = [&](Index i, Index j, double v) {
    b.row.push_back(i), b.col.push_back(j), b.value.push_back(v);
    sum[at(i)] += v * b.ub[at(j)];
  };
  for (Index k = 0; k < count; ++k) {
    for (Index i = 0; i < rows; ++i)
      for (Index j = 0; j < cols; ++j)
        if (rng() % 10 < 6) put(k * rows + i, k * cols + j, ties ? 1.0 : static_cast<double>(1 + rng() % 7));
    for (Index i = 0; i < links; ++i)
      put(count * rows + i, k * cols + static_cast<Index>(rng() % static_cast<uint64_t>(cols)), 1.0);
  }
  for (Index i = 0; i < b.m; ++i) b.lo.push_back(std::floor(0.45 * sum[at(i)])), b.hi.push_back(kInf);
  return b;
}

struct LpRun {
  std::vector<LpStatus> st;
  std::vector<long long> iterations, work;
  std::vector<std::vector<double>> vectors;  // points, duals, reduced costs, a tableau row
  std::vector<std::vector<VarStatus>> basis;
  bool same(const LpRun& o) const {
    if (st != o.st || iterations != o.iterations || work != o.work || basis != o.basis || vectors.size() != o.vectors.size())
      return false;
    for (std::size_t k = 0; k < vectors.size(); ++k)
      if (!std::equal(vectors[k].begin(), vectors[k].end(), o.vectors[k].begin(), o.vectors[k].end(),
                      [](double x, double y) { return bits(x) == bits(y); }))
        return false;
    return true;
  }
};

// The life of a node's LP: a cold solve, new bounds on a copy, rows added, a state saved and restored, rows removed, a
// basis given; and after each solve a tableau row, which reads the basic columns too.
LpRun solve_lp(const Blocks& b, bool marked, unsigned seed, long long cap = pivotmask::kMaxBytes) {
  DualSimplex lp;
  lp.set_pivot_mask(marked, cap);
  lp.load(b.matrix(), b.cost, b.lb, b.ub, b.lo, b.hi);  // keeps the mark
  CHECK_EQ(lp.pivot_mask(), marked);
  lp.set_seed(seed);
  LpRun r;
  const auto solve = [&](DualSimplex& s) {
    const LpOptions o;
    r.st.push_back(s.solve(o));
    r.iterations.push_back(s.iterations()), r.work.push_back(s.work());
    r.vectors.push_back(s.col_values()), r.vectors.push_back(s.reduced_costs()), r.vectors.push_back(s.row_duals());
    r.basis.push_back(s.get_basis().status);
    for (Index j = static_cast<Index>(seed % 5); j < s.num_cols(); ++j) {
      if (s.status(j) != VarStatus::Basic) continue;
      std::vector<double> row;
      CHECK(s.tableau_row(j, row));
      for (const double v : row) CHECK(v == v);
      r.vectors.push_back(std::move(row));
      break;
    }
  };
  solve(lp);
  CHECK(r.st[0] == LpStatus::Optimal);
  DualSimplex node = lp;
  CHECK_EQ(node.pivot_mask(), marked);
  CHECK_EQ(node.pivot_mask_cap(), cap);
  for (Index j = static_cast<Index>(seed % 7); j < b.n; j += 23) {
    const double v = j % 2 ? b.ub[at(j)] : 0.0;
    node.set_col_bounds(j, v, v);
  }
  solve(node);
  // Two rows over columns next to each other.
  std::vector<Index> start{0}, index;
  std::vector<double> value;
  for (Index i = 0; i < 2; ++i) {
    for (Index j = 0; j < 12; ++j) index.push_back(40 * (i + 1) + j), value.push_back(1.0);
    start.push_back(static_cast<Index>(index.size()));
  }
  DualSimplex::State state;
  lp.add_rows(2, start, index, value, {5.0, 6.0}, {kInf, kInf});
  solve(lp);
  lp.save_state(state);
  for (Index j = 3; j < b.n; j += 31) lp.set_col_bounds(j, 0.0, 0.0);
  solve(lp);
  lp.restore_state(state);
  for (Index j = 3; j < b.n; j += 31) lp.set_col_bounds(j, 0.0, b.ub[at(j)]);
  for (Index j = 5; j < b.n; j += 37) lp.set_col_bounds(j, b.ub[at(j)], b.ub[at(j)]);
  solve(lp);
  lp.remove_rows({1, b.m});
  solve(lp);
  lp.reset_basis();
  solve(lp);
  return r;
}

Model integer_blocks(uint64_t seed, Index count, Index rows, Index cols, Index links) {
  const Blocks b = blocks(seed, count, rows, cols, links, false);
  ModelBuilder mb;
  for (Index j = 0; j < b.n; ++j)
    mb.add_col("x" + std::to_string(j), b.cost[at(j)], 0.0, b.ub[at(j)], VarType::Integer);
  for (Index i = 0; i < b.m; ++i) mb.add_row("r" + std::to_string(i), b.lo[at(i)], kInf);
  for (std::size_t k = 0; k < b.col.size(); ++k) mb.add_coef(b.row[k], b.col[k], b.value[k]);
  return mb.build();
}

}  // namespace

// Two rows with overlapping strips, column 5 basic, the entries of column 2 cancel; then 5 leaves the basis for 9.
TEST(pivot_mask_fixture) {
  Rows a;
  a.n = 64;
  a.add({{2, 1.0}, {5, 3.0}, {9, 1.0}, {63, 2.0}});
  a.add({{2, -1.0}, {5, 1.0}, {30, 4.0}, {63, 1.0}});
  a.add({{40, 1.0}, {2, 3.0}});  // no strip
  std::vector<char> basic(at(a.n + a.m()), 0);
  basic[5] = 1;
  const Rho rho = {{0, 1.0}, {1, 1.0}};

  Masked masked, uncounted, stale;
  const Outcome one = masked(a, basic, rho);
  CHECK(masked.ran);
  CHECK_EQ(masked.masks.strips(), 2LL);
  CHECK(one.list == (std::vector<Index>{2, 9, 63, 64, 30, 65}));  // 2 stays first though its sum is zero
  CHECK_EQ(one.values[0], bits(0.0));
  CHECK_EQ(std::bit_cast<double>(one.values[2]), 3.0);
  CHECK_EQ(one.all, 7);  // 2, 5, 9, 63, 30 and the logicals: 5 once
  CHECK(one.same(ordinary(a, basic, rho)));
  CHECK_EQ(masked.tally.words, 2LL);
  CHECK_EQ(masked.tally.dropped, 2LL);
  CHECK_EQ(masked.tally.kept, 6LL);
  CHECK_EQ(masked.tally.singles, 0LL);
  // The wrong variants: a skipped basic column that is not counted, a sum of zero that is dropped or taken for new.
  const Outcome wrong = uncounted.operator()<pivotmask::Variant::SkippedUncounted>(a, basic, rho);
  CHECK(!wrong.same(one));
  CHECK(wrong.list == one.list);
  CHECK_EQ(wrong.all, 6);
  CHECK(!ordinary(a, basic, rho, Plain::ZeroIsGone).same(one));
  const Rho again = {{0, 1.0}, {1, 1.0}, {2, 1.0}};  // column 2 a third time, after its sum was zero
  const Outcome third = masked(a, basic, again);
  CHECK(third.list == (std::vector<Index>{2, 9, 63, 64, 30, 65, 40, 66}));
  CHECK_EQ(std::bit_cast<double>(third.values[0]), 3.0);
  CHECK_EQ(third.all, 9);
  CHECK(third.same(ordinary(a, basic, again)));
  CHECK(!ordinary(a, basic, again, Plain::ZeroIsNew).same(third));

  stale(a, basic, rho);
  basic[5] = 0, basic[9] = 1;
  masked.masks.swap(9, 5);
  const Outcome two = masked(a, basic, rho);
  CHECK(two.list == (std::vector<Index>{2, 5, 63, 64, 30, 65}));
  CHECK_EQ(std::bit_cast<double>(two.values[1]), 4.0);
  CHECK_EQ(two.all, 7);
  CHECK(two.same(ordinary(a, basic, rho)));
  CHECK_EQ(masked.masks.basis_reads(), 1LL);
  CHECK(!stale(a, basic, rho).same(two));  // no swap told
  stale.masks.basis_changed();
  CHECK(stale(a, basic, rho).same(two));
  // A logical column has no bit.
  masked.masks.swap(64, 9);
  basic[9] = 0, basic[64] = 1;
  const Outcome three = masked(a, basic, rho);
  CHECK(three.list == (std::vector<Index>{2, 5, 9, 63, 30, 65}));
  CHECK(three.same(ordinary(a, basic, rho)));
}

// Single entries and a strip of one word in one row, and in two rows: a column that both have is touched once, a strip's
// basic column too, and one the strip dropped keeps nothing of an older row. The order of equal entries decides the pivot.
TEST(pivot_mask_mixed_word) {
  Rows a;
  a.n = 130;
  a.add({{70, 1.0}, {66, 1.0}, {67, 1.0}, {68, 1.0}, {69, 1.0}, {67, 1.0}, {3, 1.0}});  // 70 | 66 to 69 | 67, 3
  a.add({{68, -1.0}, {129, 1.0}, {66, 2.0}, {64, 1.0}});                                // four single entries
  a.add({{64, 1.0}, {65, 1.0}, {66, 1.0}, {67, 1.0}, {68, 1.0}});
  std::vector<char> basic(at(a.n + a.m()), 0);
  basic[67] = basic[68] = 1;
  Masked masked, reordered;
  for (const Rho& rho : {Rho{{0, 1.0}, {1, 1.0}, {2, 1.0}}, Rho{{2, 1.0}, {1, -1.0}, {0, 1.0}},
                         Rho{{1, 1.0}, {0, 0.0}, {2, -1.0}}, Rho{{0, 1.0}}}) {
    const Outcome o = masked(a, basic, rho);
    CHECK(masked.ran);
    CHECK(o.same(ordinary(a, basic, rho)));
  }
  CHECK_EQ(masked.masks.strips(), 2LL);
  const Rho first = {{0, 1.0}};
  const Outcome right = masked(a, basic, first);
  CHECK(right.list == (std::vector<Index>{70, 66, 69, 3, 130}));
  CHECK_EQ(right.all, 7);
  const Outcome wrong = reordered.operator()<pivotmask::Variant::StripsFirst>(a, basic, first);
  CHECK(!wrong.same(right));
  CHECK_EQ(wrong.all, right.all);
  CHECK_EQ(right.pick(), 70);
  CHECK_EQ(wrong.pick(), 66);
  // A first touch adds to +0.0, whatever the older row left there: -0.0 becomes +0.0, in a strip and alone.
  Rows z;
  z.n = 64;
  z.add({{1, -0.0}, {2, 0.0}, {3, 1.0}, {4, -0.0}, {3, -1.0}, {0, -0.0}});
  const std::vector<char> none(at(z.n + z.m()), 0);
  Masked signs;
  for (const double r : {1.0, -1.0, 1.0}) {
    const Outcome o = signs(z, none, {{0, r}});
    CHECK(o.list == (std::vector<Index>{1, 2, 3, 4, 0, 64}));
    for (std::size_t t = 0; t < 5; ++t) CHECK_EQ(o.values[t], bits(0.0));
    CHECK(o.same(ordinary(z, none, {{0, r}})));
  }
}

// The strips of a row: where they end, and that every entry is in one, in its order.
TEST(pivot_mask_strips) {
  const std::vector<Index> index = {1, 2, 3, 3, 4, 63, 64, 65, 10, 9, 200};
  std::vector<std::pair<Index, Index>> got;
  pivotmask::for_each_strip(index.data(), 0, static_cast<Index>(index.size()),
                            [&](Index b, Index e) { got.emplace_back(b, e); });
  const std::vector<std::pair<Index, Index>> want = {{0, 3}, {3, 6}, {6, 8}, {8, 9}, {9, 10}, {10, 11}};
  CHECK(got == want);
  pivotmask::for_each_strip(index.data(), 4, 4, [&](Index, Index) { CHECK(false); });
  CHECK_EQ(pivotmask::Counts::length_class(1), 0);
  CHECK_EQ(pivotmask::Counts::length_class(3), 2);
  CHECK_EQ(pivotmask::Counts::length_class(7), 3);
  CHECK_EQ(pivotmask::Counts::length_class(15), 4);
  CHECK_EQ(pivotmask::Counts::length_class(64), 5);
}

// Where the switch may act, and what its memory may be.
TEST(pivot_mask_where) {
  using pivotmask::eligible, pivotmask::kMaxBytes, pivotmask::memory_cap;
  CHECK(eligible(512, 1024, 3072));
  CHECK(!eligible(511, 1022, 100000));
  CHECK(!eligible(512, 1025, 100000));
  CHECK(!eligible(512, 1024, 3071));
  CHECK(!eligible(512, 0, 0));
  CHECK(!eligible(0, 0, 0));
  CHECK(eligible(1500000000, 2147483647, 6442450941LL));
  CHECK(!eligible(1500000000, 2147483647, 6442450940LL));
  CHECK_EQ(memory_cap(0, 1LL << 40, 4), kMaxBytes);
  CHECK_EQ(memory_cap(4LL << 30, 1LL << 30, 4), kMaxBytes);
  CHECK_EQ(memory_cap(1LL << 30, (1LL << 30) - (32LL << 20), 4), 1LL << 20);
  CHECK_EQ(memory_cap(1LL << 30, 1LL << 30, 4), 0LL);
  CHECK_EQ(memory_cap(1LL << 30, 2LL << 30, 4), 0LL);

  Rows a;
  a.n = 256;
  std::vector<std::pair<Index, double>> row;
  for (Index j = 0; j < 200; ++j) row.emplace_back(j, 1.0);
  for (int i = 0; i < 20; ++i) a.add(row);
  std::vector<char> basic(at(a.n + a.m() + 1), 0);
  const Rho rho = {{3, 1.0}, {7, -1.0}};
  Masked masked;
  CHECK(masked(a, basic, rho).same(ordinary(a, basic, rho)));
  CHECK(masked.ran);
  const long long bytes = masked.masks.bytes();
  CHECK(bytes > 0);
  // One byte too few: the ordinary scatter, until the rows change.
  Masked tight;
  long long least = 0;
  for (long long cap = 1; cap <= bytes; ++cap) {
    tight.masks.set_cap(cap);
    CHECK(tight(a, basic, rho).same(ordinary(a, basic, rho)));
    CHECK_EQ(tight.ran, !tight.masks.over());
    CHECK(tight.masks.bytes() <= cap);
    if (tight.ran) {
      least = cap;
      break;
    }
  }
  CHECK(least > 1);
  a.add(row);
  CHECK(tight(a, basic, rho).same(ordinary(a, basic, rho)));
  CHECK(!tight.ran);
  CHECK(tight.masks.over());
  CHECK_EQ(tight.masks.bytes(), 0LL);
  a.start.pop_back(), a.index.resize(at(a.start.back())), a.value.resize(at(a.start.back()));
  tight.masks.clear();
  CHECK(tight(a, basic, rho).same(ordinary(a, basic, rho)));
  CHECK(tight.ran);
  // Rows without a strip need no masks.
  Rows thin;
  thin.n = 256;
  for (Index i = 0; i < 20; ++i) thin.add({{i, 1.0}, {100 + i, 1.0}, {200 + i, 1.0}});
  Masked none;
  CHECK(none(thin, basic, rho).same(ordinary(thin, basic, rho)));
  CHECK(!none.ran);
  CHECK(!none.masks.over());
}

// Random rows and rhos through a life of pivots, new and deleted rows, permuted rows and columns, and new generations: the
// ordinary scatter each time. The wrong variants, and the updates left out, are caught.
TEST(pivot_mask_same_scatter) {
  std::mt19937_64 rng(1074);
  const auto upto = [&](Index k) { return static_cast<Index>(rng() % static_cast<uint64_t>(k)); };
  long long wrong = 0, uncounted_wrong = 0, reordered_wrong = 0, other_pivot = 0, stale_wrong = 0, wrap_wrong = 0;
  long long gone = 0, relisted = 0, cancelled = 0, ran = 0, dropped = 0, cleared = 0, singles = 0;
  const int count = milp_test::sanitized_count(400, 10);
  for (int model = 0; model < count; ++model) {
    Rows a;
    a.n = 1 + upto(300);
    for (Index i = 2 + upto(20); i > 0; --i) a.add(random_row(rng, a.n));
    std::vector<char> basic(at(a.n + a.m()));
    const Index most = 1 + upto(4);  // a quarter, a half, ... of the columns
    for (char& b : basic) b = upto(4) < most;
    Masked masked, uncounted, reordered, stale, wrapped;
    for (int pivot = 0; pivot < 40; ++pivot) {
      switch (rng() % 12) {
        case 0: {  // new rows, their logicals basic
          std::vector<char> logicals(basic.begin() + a.n, basic.end());
          basic.resize(at(a.n));
          for (Index i = 1 + upto(4); i > 0; --i) a.add(random_row(rng, a.n)), logicals.push_back(1);
          basic.insert(basic.end(), logicals.begin(), logicals.end());
          break;
        }
        case 1: {  // rows deleted, the others and the columns in another order
          std::vector<Index> order(at(a.m())), name(at(a.n));
          std::iota(order.begin(), order.end(), Index{0});
          std::iota(name.begin(), name.end(), Index{0});
          std::shuffle(order.begin(), order.end(), rng);
          if (pivot % 2) std::shuffle(name.begin(), name.end(), rng);
          if (order.size() > 4) order.resize(order.size() - 2);
          Rows c;
          c.n = a.n;
          std::vector<char> to(at(a.n));
          for (Index j = 0; j < a.n; ++j) to[at(name[at(j)])] = basic[at(j)];
          for (const Index i : order) {
            std::vector<std::pair<Index, double>> row;
            for (Index p = a.start[at(i)]; p < a.start[at(i) + 1]; ++p)
              row.emplace_back(name[at(a.index[at(p)])], a.value[at(p)]);
            c.add(row);
            to.push_back(basic[at(a.n + i)]);
          }
          a = std::move(c), basic = std::move(to);
          for (Masked* k : {&masked, &uncounted, &reordered, &stale, &wrapped}) k->masks.clear();
          break;
        }
        case 2:  // the generations start again; `wrapped` is not told
          for (Masked* k : {&masked, &uncounted, &reordered, &stale, &wrapped}) {
            k->gen = 0;
            std::fill(k->mark.begin(), k->mark.end(), 0u);
            if (k != &wrapped) k->masks.new_stamps();
          }
          break;
        case 3:  // another basis
          for (char& b : basic) b = upto(4) < most;
          for (Masked* k : {&masked, &uncounted, &reordered, &stale, &wrapped}) k->masks.basis_changed();
          break;
        default: {  // a pivot; `stale` is not told
          const Index in = upto(a.n + a.m()), out = upto(a.n + a.m());
          if (basic[at(in)] || !basic[at(out)]) break;
          basic[at(in)] = 1, basic[at(out)] = 0;
          for (Masked* k : {&masked, &uncounted, &reordered, &wrapped}) k->masks.swap(in, out);
        }
      }
      std::vector<Index> rows(at(a.m()));
      std::iota(rows.begin(), rows.end(), Index{0});
      std::shuffle(rows.begin(), rows.end(), rng);
      rows.resize(at(1 + upto(a.m())));
      Rho rho;
      for (const Index i : rows) {
        const double size = rng() % 6 == 0 ? 0.0 : rng() % 4 ? 1.0 : 0.7;
        rho.emplace_back(i, rng() % 2 ? size : -size);
      }
      const Outcome want = ordinary(a, basic, rho);
      wrong += !masked(a, basic, rho).same(want);
      ran += masked.ran;
      const Outcome mixed = reordered.operator()<pivotmask::Variant::StripsFirst>(a, basic, rho);
      reordered_wrong += !mixed.same(want), other_pivot += mixed.pick() != want.pick();
      uncounted_wrong += !uncounted.operator()<pivotmask::Variant::SkippedUncounted>(a, basic, rho).same(want);
      stale_wrong += !stale(a, basic, rho).same(want);
      wrap_wrong += !wrapped(a, basic, rho).same(want);
      relisted += !ordinary(a, basic, rho, Plain::ZeroIsNew).same(want);
      gone += !ordinary(a, basic, rho, Plain::ZeroIsGone).same(want);
      cancelled += std::count(want.values.begin(), want.values.end(), bits(0.0)) > 0;
    }
    dropped += masked.tally.dropped, cleared += masked.tally.cleared, singles += masked.tally.singles;
  }
  CHECK_EQ(wrong, 0LL);
  CHECK(cancelled > count);
  CHECK(ran > 20LL * count);
  CHECK(dropped > 100LL * count);
  CHECK(cleared > 0);
  CHECK(singles > 0);
  CHECK(uncounted_wrong > count);
  CHECK(reordered_wrong > count);
  CHECK(other_pivot > 0);
  CHECK(stale_wrong > count);
  CHECK(wrap_wrong > 0);
  CHECK(relisted > 0);
  CHECK(gone > count);
}

// Whole LPs through solves, new bounds, rows added and removed, states and bases: the switch changes no bit of a point, a
// dual, a basis or a tableau row, no iteration and no work, with equal ratios as well. At debug level 2 every pivot row runs
// beside the ordinary scatter (a difference aborts) and the entries of basic columns are NaN afterwards.
TEST(pivot_mask_same_lp) {
  for (unsigned seed = 1; seed <= 4; ++seed) {
    const Blocks b = blocks(seed, 30, 7, 12, 3, seed % 2 == 0);
    LpRun off, on, every, unmarked, capped;
    const auto run = [&](LpRun& r, int mode, int debug, bool marked, long long cap = pivotmask::kMaxBytes) {
      const Switch s(mode, debug);
      const pivotmask::Counts c0 = counts();
      r = solve_lp(b, marked, seed, cap);
      return since(c0);
    };
    const pivotmask::Counts c_off = run(off, 0, 1, true), c_on = run(on, 1, 2, true), c_every = run(every, 2, 2, false);
    const pivotmask::Counts c_unmarked = run(unmarked, 1, 1, false), c_capped = run(capped, 1, 1, true, 100);
    CHECK(on.same(off));
    CHECK(every.same(off));
    CHECK(unmarked.same(off));
    CHECK(capped.same(off));
    for (const pivotmask::Counts* c : {&c_on, &c_every, &c_unmarked, &c_capped}) {
      CHECK_EQ(c->scattered.rows, c_off.scattered.rows);
      CHECK_EQ(c->scattered.entries, c_off.scattered.entries);
      CHECK_EQ(c->scattered.basics, c_off.scattered.basics);
      CHECK_EQ(c->dense, c_off.dense);
    }
    CHECK(c_off.scattered.rows > 100);
    CHECK_EQ(c_off.sized.rows, c_off.scattered.rows);
    CHECK_EQ(c_off.used + c_unmarked.used + c_capped.used, 0LL);
    CHECK_EQ(c_unmarked.sized.rows, 0LL);
    CHECK_EQ(c_capped.over, c_off.scattered.rows);
    for (const pivotmask::Counts* c : {&c_on, &c_every}) {
      CHECK_EQ(c->used, c_off.scattered.rows);
      CHECK_EQ(c->updates() + c->done.dropped, c_off.scattered.entries);
      CHECK(c->done.dropped > 0);
      CHECK(c->done.dropped <= c_off.scattered.basics);
      CHECK(c->builds > 0);
      CHECK(c->bytes > 0);
    }
    // The strips by length are the entries, and the longer ones what the masks take.
    long long entries = 0, basics = 0, words = 0, cleared = 0, in_strips = 0;
    for (int k = 0; k < pivotmask::Counts::kLengths; ++k) {
      entries += c_off.length[k].entries, basics += c_off.length[k].basics;
      if (k < pivotmask::Counts::length_class(pivotmask::kMinStrip)) continue;
      words += c_off.length[k].strips, cleared += c_off.length[k].cleared, in_strips += c_off.length[k].basics;
    }
    CHECK_EQ(entries, c_off.sized.entries);
    CHECK_EQ(basics, c_off.sized.basics);
    CHECK_EQ(words, c_on.done.words);
    CHECK_EQ(cleared, c_on.done.cleared);
    CHECK_EQ(in_strips, c_on.done.dropped);
  }
}

// A search is the same with the switch, and its LPs are marked by the size of the solve's first presolved problem.
TEST(pivot_mask_search) {
  const Model m = integer_blocks(3, 75, 8, 10, 3);
  SolverParams p;
  p.verbosity = 0;
  p.threads = 2;
  p.deterministic = true;
  p.node_limit = 5;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  SolveResult off, on;
  pivotmask::Counts c0 = counts();
  {
    const Switch s(0, 1);
    off = solve(m, p);
  }
  CHECK_EQ(since(c0).used, 0LL);
  CHECK(since(c0).sized.rows > 0);
  c0 = counts();
  {
    const Switch s(1, 2);
    on = solve(m, p);
  }
  CHECK(since(c0).done.dropped > 0);
  CHECK(on.status == off.status);
  CHECK_EQ(on.stats.nodes, off.stats.nodes);
  CHECK_EQ(on.stats.lp_iterations, off.stats.lp_iterations);
  CHECK_EQ(on.stats.work, off.stats.work);
  CHECK_EQ(bits(on.objective), bits(off.objective));
  CHECK_EQ(bits(on.bound), bits(off.bound));
  CHECK(std::equal(on.x.begin(), on.x.end(), off.x.begin(), off.x.end(),
                   [](double x, double y) { return bits(x) == bits(y); }));

  MipProblem q;
  REQUIRE(MipProblem::from_model(integer_blocks(4, 30, 7, 12, 3), &q));
  p.node_limit = 1;
  const auto sized = [&](Index rows, Index cols, long long nnz) {
    const Switch s(1, 1);
    SearchOptions o;
    o.check_resident = false;
    o.sub_mip_heuristics = false;
    o.root_heuristics = false;
    o.first_rows = rows, o.first_cols = cols, o.first_nnz = nnz;
    const pivotmask::Counts before = counts();
    branch_and_bound(q, p, Logger(0), Timer(), o);
    const pivotmask::Counts c = since(before);
    CHECK(c.scattered.rows > 0);
    CHECK_EQ(c.sized.rows > 0, c.used > 0);
    return c.sized.rows > 0;
  };
  CHECK(sized(512, 1024, 3072));
  CHECK(!sized(511, 1000, 3072));
  CHECK(!sized(512, 1025, 4000));
  CHECK(!sized(512, 1024, 3071));
  CHECK(!sized(0, 0, 0));  // no presolve: not known

  // A sub-MIP's limit is an allowance of its own: what the whole process holds is not taken from it.
  const std::vector<char> held(size_t{64} << 20, 1);
  SearchOptions sub;
  sub.check_resident = false;
  sub.sub_mip_heuristics = false;
  sub.root_heuristics = false;
  sub.first_rows = 512, sub.first_cols = 1024, sub.first_nnz = 3072;
  sub.mem_limit_bytes = 16LL << 20;
  const long long resident = resident_bytes();
  CHECK(resident == 0 || resident > sub.mem_limit_bytes);  // 0: not measured on this system
  const Switch s(1, 1);
  c0 = counts();
  branch_and_bound(q, p, Logger(0), Timer(), sub);
  CHECK(since(c0).used > 0);
  CHECK_EQ(since(c0).over, 0LL);
  CHECK_EQ(std::count(held.begin(), held.end(), 1), static_cast<std::ptrdiff_t>(held.size()));
}
