// MILP_LP_LAZY_HARRIS (T-1071): the dual ratio test puts off the division of a candidate whose exponents show it past the
// first Harris group, and makes up for it if bound flips pass that group. Nothing else may change: the group's bound, the
// order of the records, the flips, the entering column and every ratio read later are compared bit for bit with the
// ordinary test, on records made here (with variants that are wrong on purpose and must be caught) and in whole LPs and
// searches.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/lp/lazy_ratio.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

uint64_t bits(double v) { return std::bit_cast<uint64_t>(v); }
double up(double v) { return std::nextafter(v, kInfinity); }
double down(double v) { return std::nextafter(v, -kInfinity); }

struct Record {
  Index j;
  double ratio, abs_alpha;
};

// One ratio test's data: per column the move (1, -1, 2 free, 0 none), reduced cost, pivot row entry and range.
struct Test {
  std::vector<int8_t> move;
  std::vector<double> d, a, range;
  double slope = 1.0;
  double dtol = 0.0;
  void add(int mv, double dj, double aj, double r) {
    move.push_back(static_cast<int8_t>(mv)), d.push_back(dj), a.push_back(aj), range.push_back(r);
  }
};

// Wrong on purpose: MarginOne takes an exponent gap of 1 for enough, NoSettle leaves the infinities in the records of the
// heap, SettleByColumn makes the divisions in the columns' order and leaves the records in it.
enum class Kind { Ordinary, Lazy, MarginOne, NoSettle, SettleByColumn };

struct Outcome {
  double bound = 0.0;         // of the first group
  std::vector<Index> flips;   // in their order
  std::vector<std::pair<Index, uint64_t>> heap;  // as built
  Index q = -1;
  uint64_t theta = 0;         // the entering column's ratio
  uint64_t slope = 0;
  bool trouble = false;
  int groups = 0;
  std::size_t candidates = 0, put_off = 0, settled = 0;
  std::size_t divisions() const { return candidates - put_off + settled; }
  bool same(const Outcome& o) const {
    return bits(bound) == bits(o.bound) && flips == o.flips && heap == o.heap && q == o.q && theta == o.theta &&
           slope == o.slope && trouble == o.trouble && groups == o.groups;
  }
};

// The ratio test of DualSimplex::dual_loop (leaving variable above its bound: s = -1) on t's columns.
Outcome ratio_test(const Test& t, Kind kind) {
  Outcome out;
  std::vector<Record> cd;
  for (std::size_t j = 0; j < t.d.size(); ++j) {
    const int mv = t.move[j];
    const bool fr = mv == 2;
    const double aa = fr ? std::abs(t.a[j]) : mv * t.a[j];
    if (mv == 0 || aa < 1e-9) continue;
    cd.push_back({static_cast<Index>(j), fr ? 0.0 : mv * t.d[j], aa});
  }
  std::size_t nc = cd.size();
  out.candidates = nc;
  double h = kInfinity;
  if (kind != Kind::Ordinary && lazyratio::applies(t.dtol, nc)) {
    h = kind == Kind::MarginOne ? lazyratio::first_pass<1>(cd.data(), nc, t.dtol, h, &out.put_off)
                                : lazyratio::first_pass(cd.data(), nc, t.dtol, h, &out.put_off);
  } else {
    const bool all = t.dtol < 0.0;
    for (Record& c : cd) {
      const double ratio = std::max(c.ratio, 0.0) / c.abs_alpha;
      c.ratio = ratio;
      if (ratio < h || all) h = std::min(h, ratio + t.dtol / c.abs_alpha);
    }
  }
  out.bound = h;
  double slope = t.slope;
  std::vector<Record> heap;
  std::size_t k = 0;
  bool heap_mode = false;
  const auto later = [](const Record& x, const Record& y) { return x.ratio > y.ratio; };
  const auto pop = [&] {
    std::pop_heap(heap.begin(), heap.end(), later);
    cd[nc++] = heap.back();
    heap.pop_back();
    return cd[nc - 1].ratio + t.dtol / cd[nc - 1].abs_alpha;
  };
  for (;;) {
    std::size_t end;
    if (!heap_mode) {
      if (k >= nc) break;
      end = static_cast<std::size_t>(
          std::partition(cd.begin(), cd.end(), [&](const Record& c) { return c.ratio <= h; }) - cd.begin());
      if (end == 0) {
        out.trouble = true;
        break;
      }
    } else {
      if (heap.empty()) break;
      double theta = pop();
      while (!heap.empty() && heap.front().ratio <= theta) theta = std::min(theta, pop());
      end = nc;
    }
    ++out.groups;
    double best = -1.0, total = 0.0;
    Index gq = -1;
    for (std::size_t i = k; i < end; ++i) {
      if (cd[i].abs_alpha > best) best = cd[i].abs_alpha, gq = cd[i].j;
      total += cd[i].abs_alpha * t.range[static_cast<std::size_t>(cd[i].j)];
    }
    if (slope - total > 1e-9 && std::isfinite(total)) {
      slope -= total;
      for (std::size_t i = k; i < end; ++i) out.flips.push_back(cd[i].j);
      k = end;
      if (!heap_mode && k < nc) {
        if (kind == Kind::SettleByColumn)
          std::sort(cd.begin() + static_cast<std::ptrdiff_t>(k), cd.end(),
                    [](const Record& x, const Record& y) { return x.j < y.j; });
        if (out.put_off > 0 && kind != Kind::NoSettle)
          out.settled = lazyratio::settle(cd.data() + k, nc - k, t.move.data(), t.d.data());
        for (std::size_t i = k; i < nc; ++i) out.trouble |= std::isnan(cd[i].ratio);
        if (out.trouble) break;
        heap.assign(cd.begin() + static_cast<std::ptrdiff_t>(k), cd.end());
        nc = k;
        std::make_heap(heap.begin(), heap.end(), later);
        for (const Record& c : heap) out.heap.emplace_back(c.j, bits(c.ratio));
        heap_mode = true;
      }
      continue;
    }
    out.q = gq;
    break;
  }
  if (out.q >= 0) {
    const auto q = static_cast<std::size_t>(out.q);
    out.theta = bits(t.d[q] / t.a[q]);
  }
  out.slope = bits(slope);
  return out;
}

// Columns whose ratios tie, touch or straddle the bound, with the exceptional values among them.
Test random_test(std::mt19937_64& rng, bool exceptional) {
  const auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<uint64_t>(n)); };
  static const double kTol[] = {0.0, 1e-9, 1e-7, 1e-6, 0.25};
  Test t;
  t.dtol = kTol[pick(5)];
  const int n = 20 + pick(120);
  const int span = 1 + pick(12);  // of the exponents: few values, many ties
  const int base = pick(3) == 0 ? pick(200) - 100 : 0;
  const bool boxed = pick(4) != 0;  // every range finite: only the slope ends the flips
  const int zeros = pick(2) ? 10 : 60;
  double total = 0.0;
  for (int j = 0; j < n; ++j) {
    const int mv = pick(12) == 0 ? 2 : pick(2) ? 1 : -1;
    double u = std::ldexp(1.0 + 0.25 * pick(4), base + pick(span));
    double a = std::ldexp(1.0 + 0.25 * pick(4), pick(4) - 2);
    if (pick(4) == 0) u = pick(2) ? up(u) : down(u);
    if (pick(4) == 0) a = pick(2) ? up(a) : down(a);
    if (pick(zeros) == 0) u = 0.0;
    if (pick(12) == 0) u = -u;
    if (exceptional && pick(12) == 0) {
      static const double kOdd[] = {4.9e-324, 1e-310, 2.2250738585072014e-308, 1.7976931348623157e308, kInfinity, kNaN};
      u = kOdd[pick(6)];
    }
    if (exceptional && pick(20) == 0) {
      static const double kOdd[] = {1e-9, 1.0000001e-9, 1.7976931348623157e308, kInfinity, kNaN};
      a = kOdd[pick(5)];
    }
    const double r = !boxed && pick(15) == 0 ? kInfinity : 0.25 * (1 + pick(8));
    if (std::isfinite(a) && std::isfinite(r)) total += a * r;
    t.add(mv, mv == 2 ? 0.0 : mv * u, mv == 2 ? (pick(2) ? a : -a) : mv * a, r);
  }
  t.slope = total * 0.125 * pick(10);  // from no flip at all to past the last group
  return t;
}

// The switch (and the counts, or the check beside the ordinary test) for the scope.
struct Switch {
  Switch(int mode, int debug) { DualSimplex::set_lazy_harris(mode, debug); }
  ~Switch() { DualSimplex::set_lazy_harris(-1, -1); }
};

DualSimplex::CheckCounts since(const DualSimplex::CheckCounts& a) {
  DualSimplex::CheckCounts c = DualSimplex::check_counts();
  c.lazy_tests -= a.lazy_tests, c.lazy_cands -= a.lazy_cands, c.lazy_sized -= a.lazy_sized;
  c.lazy_sized_cands -= a.lazy_sized_cands, c.lazy_used -= a.lazy_used, c.lazy_used_cands -= a.lazy_used_cands;
  c.lazy_put_off -= a.lazy_put_off, c.lazy_flips -= a.lazy_flips, c.lazy_tail -= a.lazy_tail;
  c.lazy_settled -= a.lazy_settled;
  return c;
}

// A covering model: boxed columns with per_col entries, some free ones, demands that only many columns meet, so that
// most ratio tests of the dual simplex pass groups by flips.
struct Cover {
  std::vector<double> cost, lb, ub, lo, hi;
  std::vector<Index> col, row;
  std::vector<double> value;
  Index n, m;
  SparseMatrix matrix() const { return SparseMatrix::from_triplets(n, m, col, row, value); }
};

Cover cover(uint64_t seed, Index n, Index m, int per_col, double demand, int free_cols) {
  std::mt19937_64 rng(seed);
  const auto unit = [&] { return static_cast<double>(rng() >> 11) * 0x1p-53; };
  Cover c;
  c.n = n, c.m = m;
  std::vector<double> sum(static_cast<std::size_t>(m), 0.0);
  std::vector<Index> rows(static_cast<std::size_t>(m));
  for (Index i = 0; i < m; ++i) rows[static_cast<std::size_t>(i)] = i;
  for (Index j = 0; j < n; ++j) {
    const bool fr = j < free_cols;
    c.cost.push_back(fr ? 0.0 : std::ldexp(1.0 + unit(), static_cast<int>(rng() % 8)));
    c.lb.push_back(fr ? -kInf : 0.0);
    c.ub.push_back(fr ? kInf : 1.0);
    for (int k = 0; k < per_col; ++k) {
      std::swap(rows[static_cast<std::size_t>(k)], rows[static_cast<std::size_t>(k) + rng() % static_cast<uint64_t>(m - k)]);
      const Index i = rows[static_cast<std::size_t>(k)];
      const double v = fr ? (k % 2 ? -1.0 : 1.0) : 1.0 + static_cast<double>(rng() % 4);
      c.col.push_back(j), c.row.push_back(i), c.value.push_back(v);
      if (!fr) sum[static_cast<std::size_t>(i)] += v;
    }
  }
  for (Index i = 0; i < m; ++i) {
    c.lo.push_back(std::floor(demand * sum[static_cast<std::size_t>(i)]));
    c.hi.push_back(kInf);
  }
  return c;
}

struct LpRun {
  LpStatus st;
  long long iterations, work;
  std::vector<double> x, d, y;
  std::vector<VarStatus> basis;
};

LpRun solve_lp(const Cover& c, bool marked, unsigned seed) {
  DualSimplex lp;
  lp.set_lazy_ratio(marked);
  lp.load(c.matrix(), c.cost, c.lb, c.ub, c.lo, c.hi);  // keeps the mark
  CHECK_EQ(lp.lazy_ratio(), marked);
  lp.set_seed(seed);
  LpOptions o;
  LpRun r;
  r.st = lp.solve(o);
  // Then as a node does it: bounds of a few columns changed, from the basis at hand, on a copy.
  DualSimplex node = lp;
  CHECK_EQ(node.lazy_ratio(), marked);
  for (Index j = static_cast<Index>(seed % 7); j < c.n; j += 41)
    if (c.ub[static_cast<std::size_t>(j)] == 1.0) node.set_col_bounds(j, j % 2 ? 1.0 : 0.0, j % 2 ? 1.0 : 0.0);
  const LpStatus again = node.solve(o);
  CHECK(r.st == LpStatus::Optimal);
  CHECK(again == LpStatus::Optimal);
  r.iterations = node.iterations(), r.work = node.work();
  r.x = node.col_values(), r.d = node.reduced_costs(), r.y = node.row_duals();
  r.basis = node.get_basis().status;
  return r;
}

bool equal_bits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         std::equal(a.begin(), a.end(), b.begin(), [](double x, double y) { return bits(x) == bits(y); });
}

Model binary_cover(uint64_t seed, Index n, Index m, int per_col) {
  const Cover c = cover(seed, n, m, per_col, 0.05, 0);
  ModelBuilder b;
  for (Index j = 0; j < n; ++j)
    b.add_col("x" + std::to_string(j), std::floor(8.0 * c.cost[static_cast<std::size_t>(j)]), 0.0, 1.0, VarType::Integer);
  for (Index i = 0; i < m; ++i) b.add_row("r" + std::to_string(i), c.lo[static_cast<std::size_t>(i)], kInf);
  for (std::size_t k = 0; k < c.col.size(); ++k) b.add_coef(c.row[k], c.col[k], c.value[k]);
  return b.build();
}

}  // namespace

// h = 1, a = 1: u = 8 waits, the number below it does not, nor does one below 1.
TEST(lazy_harris_fixture) {
  const unsigned one = lazyratio::bound_field(1.0);
  CHECK(lazyratio::beyond(8.0, 1.0, one));
  CHECK(!lazyratio::beyond(down(8.0), 1.0, one));
  CHECK(!lazyratio::beyond(down(1.0), 1.0, one));
  // 40 columns with the entry 1: the first sets the bound 1, the second is put off, the third lowers the bound.
  std::vector<Record> cd(40, Record{0, 8.0, 1.0});
  for (std::size_t t = 0; t < cd.size(); ++t) cd[t].j = static_cast<Index>(t);
  cd[0].ratio = 1.0;
  cd[2].ratio = down(1.0);
  std::size_t left = 0;
  const double h = lazyratio::first_pass(cd.data(), cd.size(), 0.0, kInfinity, &left);
  CHECK_EQ(bits(h), bits(down(1.0)));
  CHECK_EQ(left, std::size_t{38});
  CHECK_EQ(bits(cd[1].ratio), bits(kInfinity));
  CHECK_EQ(bits(cd[2].ratio), bits(down(1.0)));
}

// The whole first group flips: the heap, its ties and the rest of the test are the ordinary ones, and the divisions made
// for the flip count.
TEST(lazy_harris_full_flip) {
  Test t;
  t.dtol = 1e-9;
  // Ratios: 1 (three times, the first group), then 9 columns each of 8, 12, 8 (as 16 / 2), 24 and 8: many equal ones.
  for (int k = 0; k < 3; ++k) t.add(1, 1.0, 1.0, 1.0);
  for (int k = 0; k < 9; ++k) {
    t.add(1, 8.0, 1.0, 0.5), t.add(-1, -12.0, -1.0, 0.5), t.add(1, 16.0, 2.0, 0.25);
    t.add(-1, -24.0, -1.0, 0.5), t.add(1, 8.0, 1.0, 0.5);
  }
  t.slope = 20.0;  // 3 for the first group, 13.5 for the ratio 8, the rest ends in the group of 12
  const Outcome a = ratio_test(t, Kind::Ordinary), b = ratio_test(t, Kind::Lazy);
  CHECK(a.same(b));
  CHECK_EQ(a.groups, 3);
  CHECK_EQ(a.flips.size(), std::size_t{30});
  CHECK_EQ(a.heap.size(), std::size_t{45});
  CHECK_EQ(a.divisions(), std::size_t{48});
  CHECK_EQ(b.put_off, std::size_t{45});
  CHECK_EQ(b.settled, std::size_t{45});
  CHECK_EQ(b.divisions(), std::size_t{48});  // nothing saved here
  // The same without a flip: three divisions.
  t.slope = 2.0;
  const Outcome c = ratio_test(t, Kind::Ordinary), e = ratio_test(t, Kind::Lazy);
  CHECK(c.same(e));
  CHECK_EQ(e.settled, std::size_t{0});
  CHECK_EQ(e.divisions(), std::size_t{3});
}

// The exponents decide only what the division confirms, at the ends of the binades and of the range; a gap of 2 would do,
// a gap of 1 would not.
TEST(lazy_harris_guard) {
  std::mt19937_64 rng(1071);
  const auto mantissa = [&] {
    switch (rng() % 5) {
      case 0: return 1.0;
      case 1: return up(1.0);
      case 2: return down(2.0);
      case 3: return 1.5;
      default: return 1.0 + static_cast<double>(rng() >> 12) * 0x1p-52;
    }
  };
  long long shown = 0, wrong = 0, wrong2 = 0, wrong1 = 0;
  for (int k = 0; k < 200000; ++k) {
    const int ea = static_cast<int>(rng() % 60) - 30;
    const int eh = rng() % 8 == 0 ? static_cast<int>(rng() % 2046) - 1022 : static_cast<int>(rng() % 80) - 60;
    const int eu = std::clamp(ea + eh + static_cast<int>(rng() % 8) - 1, -1022, 1023);
    const double a = std::ldexp(mantissa(), ea), h = std::ldexp(mantissa(), eh), u = std::ldexp(mantissa(), eu);
    const bool above = u / a > h;
    const unsigned f = lazyratio::bound_field(h);
    shown += lazyratio::beyond(u, a, f);
    wrong += lazyratio::beyond(u, a, f) && !above;
    wrong2 += lazyratio::beyond<2>(u, a, f) && !above;
    wrong1 += lazyratio::beyond<1>(u, a, f) && !above;
  }
  CHECK(shown > 50000);
  CHECK_EQ(wrong, 0LL);
  CHECK_EQ(wrong2, 0LL);
  CHECK(wrong1 > 0);
  CHECK(lazyratio::beyond<1>(2.0, 1.5, lazyratio::bound_field(1.5)));  // 1.33 is not above 1.5
  CHECK(!lazyratio::beyond(2.0, 1.5, lazyratio::bound_field(1.5)));
  // An overflow of the ratio is above any bound.
  CHECK(lazyratio::beyond(1.7e308, 1e-9, lazyratio::bound_field(1e300)));
}

// Nothing but positive normal numbers waits, whatever the bound; the bound itself has to be one.
TEST(lazy_harris_exceptional_values) {
  const double tiny = 2.2250738585072014e-308;  // the least normal number
  const double odd[] = {0.0, -0.0, -1.0, -1e300, down(tiny), 4.9e-324, kInfinity, -kInfinity, kNaN, -kNaN};
  for (const double v : odd) {
    for (const double h : {1e-300, 1e-9, 1.0}) {
      CHECK(!lazyratio::beyond(v, 1.0, lazyratio::bound_field(h)));
      CHECK(!lazyratio::beyond(1e300, v, lazyratio::bound_field(h)));
    }
    CHECK_EQ(lazyratio::bound_field(v), lazyratio::kNever);
    CHECK(!lazyratio::beyond(1.7e308, 1e-9, lazyratio::bound_field(v)));
  }
  CHECK(lazyratio::bound_field(tiny) == 1u);
  CHECK(lazyratio::bound_field(1.7976931348623157e308) == 2046u);
  // The records keep the ordinary ratio, to the bit.
  std::vector<Record> cd;
  std::vector<int8_t> move;
  std::vector<double> d;
  for (int k = 0; k < 5; ++k) {
    for (const double v : odd) {
      cd.push_back({static_cast<Index>(cd.size()), v, 1.0 + k});
      move.push_back(1), d.push_back(v);
    }
  }
  cd[0].ratio = d[0] = 0.5;  // a bound that would let others wait
  std::vector<Record> plain = cd;
  std::size_t left = 0;
  lazyratio::first_pass(cd.data(), cd.size(), 1e-9, kInfinity, &left);
  CHECK_EQ(left, std::size_t{0});
  for (std::size_t t = 0; t < cd.size(); ++t) CHECK_EQ(bits(cd[t].ratio), bits(std::max(plain[t].ratio, 0.0) / plain[t].abs_alpha));
  // A ratio that is infinite when computed is divided again to the same one.
  const std::size_t infinite = static_cast<std::size_t>(
      std::count_if(cd.begin(), cd.end(), [](const Record& c) { return c.ratio == kInfinity; }));
  const std::vector<Record> before = cd;
  CHECK_EQ(lazyratio::settle(cd.data(), cd.size(), move.data(), d.data()), infinite);
  for (std::size_t t = 0; t < cd.size(); ++t) CHECK_EQ(bits(cd[t].ratio), bits(before[t].ratio));
}

// The modes and sizes that keep the ordinary pass.
TEST(lazy_harris_where) {
  CHECK(lazyratio::applies(0.0, 32));
  CHECK(lazyratio::applies(1e-9, 32));
  CHECK(!lazyratio::applies(1e-9, 31));
  CHECK(!lazyratio::applies(-1e-9, 1000));
  CHECK(!lazyratio::applies(kInfinity, 1000));
  CHECK(!lazyratio::applies(kNaN, 1000));
  CHECK(lazyratio::eligible(1024, 8192));
  CHECK(!lazyratio::eligible(1023, 1000000));
  CHECK(!lazyratio::eligible(1024, 8191));
  CHECK(!lazyratio::eligible(0, 0));
  CHECK(lazyratio::eligible(300000000, 2400000000LL));
  CHECK(!lazyratio::eligible(300000000, 2399999999LL));
}

// Ties, neighbours of the bound, zeros, free columns, several groups of flips: the ordinary test, bit for bit. The wrong
// variants are caught.
TEST(lazy_harris_same_test) {
  std::mt19937_64 rng(20261223);
  const int count = milp_test::sanitized_count(40000, 10);
  long long differ[5] = {};
  long long flipped = 0, several = 0, trouble = 0, saved = 0, settled = 0, over = 0;
  for (int k = 0; k < count; ++k) {
    const Test t = random_test(rng, k % 2 == 1);
    const Outcome a = ratio_test(t, Kind::Ordinary), b = ratio_test(t, Kind::Lazy);
    if (!a.same(b)) ++differ[1];
    over += b.settled < b.put_off && b.settled > 0;  // a flip needs every division put off
    flipped += b.settled > 0, several += b.settled > 0 && b.groups > 3, trouble += a.trouble, settled += b.settled > 0;
    saved += b.divisions() < a.divisions();
    differ[2] += !a.same(ratio_test(t, Kind::MarginOne));
    differ[3] += !a.same(ratio_test(t, Kind::NoSettle));
    differ[4] += !a.same(ratio_test(t, Kind::SettleByColumn));
  }
  CHECK_EQ(differ[1], 0LL);
  CHECK_EQ(over, 0LL);
  CHECK(flipped > count / 10);
  CHECK(several > count / 50);
  CHECK(trouble > 0);
  CHECK(saved > count / 10);
  CHECK(differ[2] > 0);
  CHECK(differ[3] > 0);
  CHECK(differ[4] > 0);
}

// Whole LPs, a cold solve and a warm one after it: the switch changes no bit of the point, the duals, the basis, the
// iterations or the work. At debug level 2 every ratio test runs beside the ordinary one (a difference aborts).
TEST(lazy_harris_same_lp) {
  long long put_off = 0, settled = 0, made = 0, ordinary = 0;
  for (unsigned seed = 1; seed <= 6; ++seed) {
    const Cover c = cover(seed, 1500, 60, 10, seed % 2 ? 0.05 : 0.3, seed % 3 == 0 ? 4 : 0);
    LpRun off, on, unmarked;
    DualSimplex::CheckCounts n0 = DualSimplex::check_counts();
    {
      const Switch s(0, 1);
      off = solve_lp(c, true, seed);
    }
    const DualSimplex::CheckCounts coff = since(n0);
    n0 = DualSimplex::check_counts();
    {
      const Switch s(1, 2);
      on = solve_lp(c, true, seed);
    }
    const DualSimplex::CheckCounts con = since(n0);
    n0 = DualSimplex::check_counts();
    {
      const Switch s(1, 1);
      unmarked = solve_lp(c, false, seed);
    }
    const DualSimplex::CheckCounts cno = since(n0);
    for (const LpRun* r : {&on, &unmarked}) {
      CHECK_EQ(r->iterations, off.iterations);
      CHECK_EQ(r->work, off.work);
      CHECK(r->basis == off.basis);
      CHECK(equal_bits(r->x, off.x));
      CHECK(equal_bits(r->d, off.d));
      CHECK(equal_bits(r->y, off.y));
    }
    CHECK(coff.lazy_cands > 0);
    CHECK_EQ(coff.lazy_cands, coff.lazy_sized_cands);
    CHECK_EQ(coff.lazy_used, 0LL);
    CHECK_EQ(coff.lazy_put_off, 0LL);
    CHECK_EQ(con.lazy_cands, coff.lazy_cands);
    CHECK(con.lazy_used > 0);
    CHECK(con.lazy_settled <= con.lazy_put_off);
    CHECK_EQ(cno.lazy_cands, coff.lazy_cands);
    CHECK_EQ(cno.lazy_sized + cno.lazy_used, 0LL);
    put_off += con.lazy_put_off, settled += con.lazy_settled;
    ordinary += coff.lazy_cands, made += con.lazy_cands - con.lazy_put_off + con.lazy_settled;
  }
  CHECK(settled > 0);
  CHECK(put_off > settled);
  CHECK(made < ordinary);
}

// A search is the same with the switch, and its LPs are marked by the size of the solve's first presolved problem, not by
// their own.
TEST(lazy_harris_search) {
  const Model m = binary_cover(5, 1300, 24, 10);
  SolverParams p;
  p.verbosity = 0;
  p.threads = 2;
  p.deterministic = true;
  p.node_limit = 10;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  SolveResult off, on;
  DualSimplex::CheckCounts n0 = DualSimplex::check_counts();
  {
    const Switch s(0, 1);
    off = solve(m, p);
  }
  CHECK_EQ(since(n0).lazy_used, 0LL);
  CHECK(since(n0).lazy_sized > 0);
  n0 = DualSimplex::check_counts();
  {
    const Switch s(1, 2);
    on = solve(m, p);
  }
  CHECK(since(n0).lazy_put_off > 0);
  CHECK(on.status == off.status);
  CHECK_EQ(on.stats.nodes, off.stats.nodes);
  CHECK_EQ(on.stats.lp_iterations, off.stats.lp_iterations);
  CHECK_EQ(on.stats.work, off.stats.work);
  CHECK_EQ(bits(on.objective), bits(off.objective));
  CHECK_EQ(bits(on.bound), bits(off.bound));
  CHECK(equal_bits(on.x, off.x));

  MipProblem q;
  REQUIRE(MipProblem::from_model(m, &q));
  p.node_limit = 1;
  const auto sized = [&](Index cols, long long nnz) {
    const Switch s(1, 1);
    SearchOptions o;
    o.check_resident = false;
    o.sub_mip_heuristics = false;
    o.root_heuristics = false;
    o.first_cols = cols, o.first_nnz = nnz;
    const DualSimplex::CheckCounts c0 = DualSimplex::check_counts();
    branch_and_bound(q, p, Logger(0), Timer(), o);
    const DualSimplex::CheckCounts c = since(c0);
    CHECK(c.lazy_tests > 0);
    CHECK_EQ(c.lazy_sized > 0, c.lazy_used > 0);
    return c.lazy_sized > 0;
  };
  CHECK(sized(1024, 8192));
  CHECK(!sized(1024, 8191));
  CHECK(!sized(1000, 16000));
  CHECK(!sized(0, 0));  // no presolve: not known
}
