// T-1070: MILP_COVER_SEQ (cuts/cover_seq.hpp; off by default): the covers of the cover separator lifted a second time,
// one item after the other, against the capacity left beside each. The key test is validity: every inequality is held
// against all binary points of its row, in integers or in exact arithmetic (no tolerance). Three controls leave out one
// step of the proof each (the capacity off by one, a lifted item missing in the table, a complemented item put back
// with its sign unchanged) and must give inequalities that cut points off; so must an inequality lifted at one
// capacity and held against the row with one more.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/model.hpp"
#include "milp/cuts/cover_seq.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ExactSum;
using milp_test::sanitized_count;
using Ints = std::vector<std::int64_t>;

namespace {

constexpr CoverSeqBreak kNone = CoverSeqBreak::None;

struct Switch {
  explicit Switch(int mode, CoverSeqBreak brk = kNone) {
    set_cover_seq(mode);
    set_cover_seq_break(brk);
  }
  ~Switch() {
    set_cover_seq(-1);
    set_cover_seq_break(kNone);
    set_cover_seq_interrupt(0);
  }
};

// The same numbers with every standard library.
struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed) {}
  std::uint64_t next() {
    std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  int pick(int lo, int hi) { return lo + static_cast<int>(next() % static_cast<std::uint64_t>(hi - lo + 1)); }
  double unit() { return static_cast<double>(next() % 1000001) / 1e6; }
};

MipProblem make_problem(const Model& m) {
  MipProblem p;
  CHECK(MipProblem::from_model(m, &p));
  return p;
}

// Binary points of w z <= cap with coef z > rhs.
long long cut_off(const Ints& w, std::int64_t cap, const Ints& coef, std::int64_t rhs) {
  long long bad = 0;
  for (std::uint32_t s = 0; s < (1u << w.size()); ++s) {
    std::int64_t weight = 0, lhs = 0;
    for (size_t k = 0; k < w.size(); ++k) {
      if (s >> k & 1u) weight += w[k], lhs += coef[k];
    }
    bad += weight <= cap && lhs > rhs;
  }
  return bad;
}

// A minimal cover of the knapsack, the items taken in a random order; false: there is none of two items or more.
bool random_cover(Rng& rng, const Ints& w, std::int64_t cap, std::vector<char>& in) {
  in.assign(w.size(), 0);
  std::vector<size_t> order;
  for (size_t k = 0; k < w.size(); ++k) order.push_back(k);
  for (size_t k = order.size(); k > 1; --k) std::swap(order[k - 1], order[static_cast<size_t>(rng.pick(0, static_cast<int>(k) - 1))]);
  std::int64_t sum = 0;
  size_t taken = 0;
  for (; taken < order.size() && sum <= cap; ++taken) in[order[taken]] = 1, sum += w[order[taken]];
  if (sum <= cap) return false;
  int members = static_cast<int>(taken);
  for (size_t k = taken; k-- > 0;) {
    if (sum - w[order[k]] > cap) sum -= w[order[k]], in[order[k]] = 0, --members;
  }
  return members >= 2;
}

using Items = std::vector<CoverSeqLifter::Item>;

// One call of the lifter on one row side.
std::vector<Cut> lift_row(const Items& items, double b, bool exact = true) {
  CoverSeqLifter l;
  l.begin();
  l.offer(items, b, exact);
  std::vector<Cut> out;
  l.finish(out);
  return out;
}

// The specification's row: 8 x0 + 7 x1 + 6 x2 + 4 x3 <= b at (.6, .6, .6, .55), the first three the cover. The prefix
// lifting gives x3 nothing (4 < 8).
Items fixture() { return {{0, 8.0, 0.6, true, 1.0}, {1, 7.0, 0.6, true, 1.0}, {2, 6.0, 0.6, true, 1.0}, {3, 4.0, 0.55, false, 0.0}}; }

double violation(const Cut& c, const std::vector<double>& x) { return c.activity(x.data()) - c.rhs; }

// Random rows on binaries with integers, both signs, repeated weights and sides that some choices meet exactly, and a
// row of another kind now and then: with a continuous column, or with fractions. Either sense.
Model random_model(Rng& rng) {
  ModelBuilder b;
  const int n = rng.pick(6, 11);
  const bool maximize = rng.pick(0, 1) == 1, cont = rng.pick(0, 2) == 0;
  std::vector<double> worth;
  for (int j = 0; j < n; ++j) {
    worth.push_back(rng.pick(3, 30) * (rng.pick(0, 3) ? 1.0 : -1.0));
    b.add_col("x" + std::to_string(j), maximize ? worth.back() : -worth.back(), 0.0, 1.0, VarType::Binary);
  }
  if (cont) b.add_col("y", maximize ? -1.0 : 1.0, 0.0, 50.0);
  const int rows = rng.pick(1, 3);
  for (int r = 0; r < rows; ++r) {
    const int top = rng.pick(0, 1) ? 9 : 40;
    const double unit = cont && r > 0 && rng.pick(0, 1) ? 0.5 : 1.0;
    std::vector<std::pair<Index, double>> terms;
    double some = 0.0;  // the weight of a random choice of the columns the objective wants
    for (int j = 0; j < n; ++j) {
      if (rng.pick(0, 6) == 0) continue;
      const double sign = worth[static_cast<size_t>(j)] > 0.0 ? 1.0 : -1.0;  // the row works against the objective
      terms.emplace_back(j, sign * unit * rng.pick(1, top));
      if (sign > 0.0 ? rng.pick(0, 1) : rng.pick(0, 1) == 0) some += terms.back().second;
    }
    if (terms.size() < 3) continue;
    if (cont && r == 0) terms.emplace_back(n, -static_cast<double>(rng.pick(1, 3)));
    const bool flip = rng.pick(0, 3) == 0;  // the same row times -1
    const Index row = flip ? b.add_row("k" + std::to_string(r), -some, kInf) : b.add_row("k" + std::to_string(r), -kInf, some);
    for (const auto& [j, a] : terms) b.add_coef(row, j, flip ? -a : a);
  }
  b.model().sense = maximize ? ObjSense::Maximize : ObjSense::Minimize;
  return b.build();
}

// Calls f(x) for every binary point that meets all rows without a continuous column (exactly); continuous entries 0.
template <class F>
void for_points(const MipProblem& p, F&& f) {
  const SparseMatrix R = p.A.transpose();
  std::vector<Index> bin;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) bin.push_back(j);
  }
  std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
  for (std::uint32_t s = 0; s < (1u << bin.size()); ++s) {
    for (size_t k = 0; k < bin.size(); ++k) x[static_cast<size_t>(bin[k])] = s >> k & 1u ? 1.0 : 0.0;
    bool ok = true;
    for (Index i = 0; i < p.num_rows() && ok; ++i) {
      ExactSum act;
      bool binaries = true;
      for (Index q = R.begin(i); q < R.end(i); ++q) {
        binaries = binaries && p.is_int[R.index[q]];
        act.add(R.value[q], x[static_cast<size_t>(R.index[q])]);
      }
      if (!binaries) continue;
      ExactSum low = act;
      act.add(-p.row_ub[i]), low.add(-p.row_lb[i]);
      ok = !(is_finite(p.row_ub[i]) && act.sign() > 0) && !(is_finite(p.row_lb[i]) && low.sign() < 0);
    }
    if (ok) f(x);
  }
}

// The lifted cuts among `cuts` that cut off such a point (they have binaries only, so the continuous columns do not
// matter), in exact arithmetic.
void judge(const MipProblem& p, const std::vector<Cut>& cuts, long long& lifted, long long& wrong) {
  for (const Cut& c : cuts) {
    if (!is_cover_seq(c)) continue;
    ++lifted;
    bool bad = false;
    for (Index j : c.idx) bad = bad || !p.is_int[j];
    for_points(p, [&](const std::vector<double>& x) {
      ExactSum act;
      act.add(-c.rhs);
      for (size_t k = 0; k < c.idx.size(); ++k) act.add(c.val[k], x[static_cast<size_t>(c.idx[k])]);
      bad = bad || act.sign() > 0;
    });
    wrong += bad;
  }
}

std::vector<Cut> loop_cuts(const MipProblem& p, bool seq, int threads = 1, CutLoopStats* stats = nullptr) {
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  CutLoopOptions o;
  o.gomory = o.mir = o.clique = o.mcf = o.zerohalf = o.implied_bound = false;
  o.cover_seq = seq;
  o.max_rounds = 10, o.stall_rounds = 100;
  o.threads = threads;
  std::vector<Cut> made;
  const CutLoopStats st = cut_loop(p, lp, o, Logger(0), Timer(), kInf, &made);
  if (stats) *stats = st;
  return made;
}

SolverParams quiet() {
  SolverParams s;
  s.verbosity = 0;
  s.threads = 1;
  s.deterministic = true;
  s.time_limit = 60.0;
  s.mem_limit_mb = milp_test::kTestMemLimitMb;
  s.mip_rel_gap = 1e-9;
  s.mip_abs_gap = 1e-9;
  return s;
}

bool same_cuts(const std::vector<Cut>& a, const std::vector<Cut>& b) {
  if (a.size() != b.size()) return false;
  for (size_t k = 0; k < a.size(); ++k) {
    if (a[k].idx != b[k].idx || a[k].val != b[k].val || a[k].rhs != b[k].rhs || std::string(a[k].origin) != b[k].origin) return false;
  }
  return true;
}

}  // namespace

TEST(cover_seq_fixture) {
  // Beside x3 (weight 4) a capacity of 16 leaves 12, where one item of the cover fits: q = 1, coefficient 2 - 1.
  const Ints w = {8, 7, 6, 4};
  const std::vector<char> in = {1, 1, 1, 0};
  Ints coef;
  std::int64_t rhs = 0;
  long long left = kCoverSeqTransitions;
  REQUIRE(cover_seq_lift(w, 16, in, coef, rhs, left) == CoverLift::Done);
  CHECK(coef == Ints({1, 1, 1, 1}));
  CHECK_EQ(rhs, 2);
  CHECK_EQ(cut_off(w, 16, coef, rhs), 0LL);
  // With 17 the items 7 + 6 + 4 fit: the coefficient must be 0, and the inequality of 16 is wrong.
  CHECK_EQ(cut_off(w, 17, coef, rhs), 1LL);
  left = kCoverSeqTransitions;
  REQUIRE(cover_seq_lift(w, 17, in, coef, rhs, left) == CoverLift::Done);
  CHECK(coef == Ints({1, 1, 1, 0}));
  // The control: 17 lifted as if it were 16 gives that wrong inequality, and the oracle sees it.
  left = kCoverSeqTransitions;
  REQUIRE(cover_seq_lift(w, 17, in, coef, rhs, left, kCoverSeqLifted, {}, CoverSeqBreak::Capacity) == CoverLift::Done);
  CHECK(coef == Ints({1, 1, 1, 1}));
  CHECK_EQ(cut_off(w, 17, coef, rhs), 1LL);

  const std::vector<double> x = {0.6, 0.6, 0.6, 0.55};
  const std::vector<Cut> cuts = lift_row(fixture(), 16.0);
  REQUIRE(cuts.size() == 1);
  CHECK(is_cover_seq(cuts[0]));
  CHECK_NEAR(violation(cuts[0], x), 0.35, 1e-12);
  CHECK_EQ(cuts[0].rhs, 2.0);
  CHECK(lift_row(fixture(), 17.0).empty());
  // The same row with x1 and x3 complemented: 8 x0 - 7 x1 + 6 x2 - 4 x3 <= 5 at (.6, .4, .6, .45).
  Items signs = fixture();
  signs[1].a = -7.0, signs[3].a = -4.0;
  const std::vector<Cut> turned = lift_row(signs, 5.0);
  REQUIRE(turned.size() == 1);
  CHECK(turned[0].val == std::vector<double>({1.0, -1.0, 1.0, -1.0}));
  CHECK_EQ(turned[0].rhs, 0.0);
  CHECK_NEAR(violation(turned[0], {0.6, 0.4, 0.6, 0.45}), 0.35, 1e-12);
  CHECK(lift_row(signs, 6.0).empty());
}

TEST(cover_seq_lifting_against_enumeration) {
  Rng rng(10700001);
  long long covers = 0, positive = 0, exact_fits = 0, wrong = 0, loose = 0, over_one = 0;
  long long capacity = 0, stale = 0, perturbed = 0;
  const int n_rows = sanitized_count(20000, 10);
  for (int t = 0; t < n_rows; ++t) {
    const int n = rng.pick(3, 10), top = rng.pick(0, 2) == 0 ? 5 : rng.pick(0, 1) ? 12 : 60;  // 5: repeated weights
    Ints w;
    std::int64_t total = 0;
    for (int k = 0; k < n; ++k) w.push_back(rng.pick(1, top)), total += w.back();
    std::int64_t cap = total * rng.pick(20, 80) / 100;
    if (rng.pick(0, 1)) {  // a side that a choice meets exactly
      cap = 0;
      for (std::int64_t v : w) cap += rng.pick(0, 1) ? v : 0;
    }
    std::vector<char> in;
    if (!random_cover(rng, w, cap, in)) continue;
    Ints coef;
    std::int64_t rhs = 0;
    long long left = kCoverSeqTransitions;
    REQUIRE(cover_seq_lift(w, cap, in, coef, rhs, left) == CoverLift::Done);
    ++covers;
    wrong += cut_off(w, cap, coef, rhs) > 0;
    perturbed += cut_off(w, cap + 1, coef, rhs) > 0;
    for (size_t k = 0; k < w.size(); ++k) {
      if (in[k]) continue;
      positive += coef[k] > 0, over_one += coef[k] > 1;
      if (w[k] > cap) continue;
      // The coefficient is the largest one: with it alone among the later items, a point meets the side.
      std::int64_t best = -1;
      for (std::uint32_t s = 0; s < (1u << w.size()); ++s) {
        if (!(s >> k & 1u)) continue;
        std::int64_t weight = 0, lhs = 0;
        bool later = false;
        for (size_t i = 0; i < w.size(); ++i) {
          if (!(s >> i & 1u)) continue;
          weight += w[i], lhs += coef[i], later = later || (i > k && !in[i]);
        }
        if (later || weight > cap) continue;
        best = std::max(best, lhs);
        exact_fits += weight == cap && lhs == rhs;
      }
      loose += best != rhs;
    }
    left = kCoverSeqTransitions;
    REQUIRE(cover_seq_lift(w, cap, in, coef, rhs, left, kCoverSeqLifted, {}, CoverSeqBreak::Capacity) == CoverLift::Done);
    capacity += cut_off(w, cap, coef, rhs) > 0;
    left = kCoverSeqTransitions;
    REQUIRE(cover_seq_lift(w, cap, in, coef, rhs, left, kCoverSeqLifted, {}, CoverSeqBreak::StaleTable) == CoverLift::Done);
    stale += cut_off(w, cap, coef, rhs) > 0;
  }
  std::printf("  %lld covers, %lld coefficients above 0 (%lld above 1), %lld exact fits, %lld wrong, %lld not the largest;"
              " controls: capacity off by one %lld wrong, stale table %lld, held at one more %lld\n", covers, positive, over_one,
              exact_fits, wrong, loose, capacity, stale, perturbed);
  CHECK(covers > n_rows / 2);
  CHECK(positive > n_rows / 10);
  CHECK(over_one > 0);
  CHECK(exact_fits > 0);
  CHECK_EQ(wrong, 0LL);
  CHECK_EQ(loose, 0LL);
  CHECK(capacity > 0);
  CHECK(stale > 0);
  CHECK(perturbed > 0);
}

TEST(cover_seq_signed_rows_against_enumeration) {
  long long cuts[4] = {0, 0, 0, 0}, wrong[4] = {0, 0, 0, 0}, off_value = 0;
  for (const CoverSeqBreak brk : {kNone, CoverSeqBreak::Capacity, CoverSeqBreak::StaleTable, CoverSeqBreak::Complement}) {
    Switch on(1, brk);
    const size_t at = static_cast<size_t>(brk);
    Rng rng(10700002);
    for (int t = 0; t < sanitized_count(20000, 10); ++t) {
      const int n = rng.pick(3, 10), top = rng.pick(0, 1) ? 6 : 40;
      Items items;
      Ints w;
      std::int64_t some = 0;
      for (int k = 0; k < n; ++k) {
        const int a = rng.pick(1, top) * (rng.pick(0, 1) ? 1 : -1);
        items.push_back({static_cast<Index>(3 * k), static_cast<double>(a), 0.0, false, 0.0});
        w.push_back(std::abs(a));
        if (rng.pick(0, 1)) some += a;
      }
      std::int64_t cap = some;
      for (const auto& it : items) cap += it.a < 0.0 ? static_cast<std::int64_t>(-it.a) : 0;
      std::vector<char> in;
      if (!random_cover(rng, w, cap, in)) continue;
      const double r = static_cast<double>(std::count(in.begin(), in.end(), 1)) - 1.0;
      std::vector<double> x(static_cast<size_t>(3 * n), 0.0);
      for (size_t k = 0; k < items.size(); ++k) {
        items[k].in = in[k] != 0;
        items[k].z = in[k] ? r / (r + 1.0) : rng.unit();
        items[k].prefix = in[k] ? 1.0 : 0.0;
        x[static_cast<size_t>(items[k].j)] = items[k].a > 0.0 ? items[k].z : 1.0 - items[k].z;
      }
      for (const Cut& c : lift_row(items, static_cast<double>(some))) {
        ++cuts[at];
        off_value += brk == kNone && !(violation(c, x) > 0.0);
        bool bad = false;
        for (std::uint32_t s = 0; s < (1u << items.size()); ++s) {
          std::int64_t act = 0;
          double lhs = 0.0;  // integers far below 2^53: exact
          for (size_t k = 0; k < items.size(); ++k) act += s >> k & 1u ? static_cast<std::int64_t>(items[k].a) : 0;
          if (act > some) continue;
          for (size_t q = 0; q < c.idx.size(); ++q) lhs += s >> (c.idx[q] / 3) & 1u ? c.val[q] : 0.0;
          bad = bad || lhs > c.rhs;
        }
        wrong[at] += bad;
      }
    }
  }
  std::printf("  %lld cuts, %lld wrong; controls: capacity off by one %lld of %lld, stale table %lld of %lld, sign not"
              " changed %lld of %lld\n", cuts[0], wrong[0], wrong[1], cuts[1], wrong[2], cuts[2], wrong[3], cuts[3]);
  CHECK(cuts[0] > 200);
  CHECK_EQ(wrong[0], 0LL);
  CHECK_EQ(off_value, 0LL);
  for (int k = 1; k < 4; ++k) CHECK(wrong[k] > 0);
}

TEST(cover_seq_refuses) {
  const double big = 9007199254740992.0;  // 2^53
  Ints w;
  std::int64_t cap = 0;
  CHECK(cover_seq_knapsack({3.0, -2.0}, 1.0, w, cap) && w == Ints({3, 2}) && cap == 3);
  CHECK(cover_seq_knapsack({big - 1.0, 1.0}, big - 1.0, w, cap));
  CHECK(!cover_seq_knapsack({3.5, 2.0}, 4.0, w, cap));
  CHECK(!cover_seq_knapsack({3.0, 2.0}, 4.5, w, cap));
  CHECK(!cover_seq_knapsack({3.0, 2.0 + 1e-12}, 4.0, w, cap));  // no rounding
  CHECK(!cover_seq_knapsack({3.0, 0.0}, 4.0, w, cap));
  CHECK(!cover_seq_knapsack({big, 2.0}, 4.0, w, cap));
  CHECK(!cover_seq_knapsack({3.0, 2.0}, big, w, cap));
  CHECK(!cover_seq_knapsack({3.0, 2.0}, kInf, w, cap));
  CHECK(!cover_seq_knapsack({3.0, std::numeric_limits<double>::quiet_NaN()}, 4.0, w, cap));
  CHECK(!cover_seq_knapsack(std::vector<double>(1100, 1.0 - big), big - 1.0, w, cap));  // the capacity passes 2^63

  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
  Ints coef;
  std::int64_t rhs = 0;
  auto lift = [&](const Ints& ws, std::int64_t c, const std::vector<char>& in) {
    long long left = kCoverSeqTransitions;
    return cover_seq_lift(ws, c, in, coef, rhs, left);
  };
  CHECK(lift({5, 5, 3}, 9, {1, 1, 0}) == CoverLift::Done);
  CHECK(lift({5, 4, 3}, 9, {1, 1, 0}) == CoverLift::NoCover);      // no cover
  CHECK(lift({5, 5, 3}, 7, {1, 1, 1}) == CoverLift::NoCover);      // not minimal
  CHECK(lift({5, 5, 3}, 4, {1, 0, 0}) == CoverLift::NoCover);      // one item
  CHECK(lift({5, 5, 3}, 9, {0, 0, 0}) == CoverLift::NoCover);      // none
  CHECK(lift({5, 5, 3}, 9, {1, 1}) == CoverLift::NoCover);
  CHECK(lift({5, 5, 0}, 9, {1, 1, 0}) == CoverLift::NoCover);      // a weight of 0
  CHECK(lift({5, 5, -1}, 9, {1, 1, 0}) == CoverLift::NoCover);
  CHECK(lift({5, 5, 3}, -1, {1, 1, 0}) == CoverLift::NoCover);
  CHECK(lift({kMax, kMax, 3}, 9, {1, 1, 0}) == CoverLift::NoCover);  // the cover's weight overflows
  CHECK(lift({5, 5, 3}, kMax, {1, 1, 0}) == CoverLift::NoCover);
  CHECK(lift({kMax / 2, kMax / 2, kMax}, kMax - 2, {1, 1, 0}) == CoverLift::Done);  // no sum in the table overflows
  CHECK_EQ(coef[2], 0);  // heavier than the capacity: passed over
  CHECK(lift({kMax / 2, kMax / 2, kMax / 2}, kMax - 2, {1, 1, 0}) == CoverLift::Done);
  CHECK_EQ(coef[2], 1);  // no two of the three fit

  // The lifter: rows it does not take, and the counts that say so.
  const CoverSeqCounts c0 = cover_seq_counts();
  CHECK(lift_row(fixture(), 16.0, false).empty());  // a row that is not exact
  CHECK_EQ(cover_seq_counts().exact, c0.exact);
  Items twice = fixture();
  twice[3].j = 2;
  CHECK(lift_row(twice, 16.0).empty());
  Items frac = fixture();
  frac[3].a = 4.25;
  CHECK(lift_row(frac, 16.0).empty());
  CHECK(lift_row(fixture(), 16.25).empty());
  CHECK_EQ(cover_seq_counts().exact, c0.exact);
  CHECK(lift_row(fixture(), -1.0).empty());
  CHECK_EQ(cover_seq_counts().covers, c0.covers);
  const long long sides = cover_seq_counts().sides;
  Items longer = fixture();
  for (Index j = 4; j < 65; ++j) longer.push_back({j, 1.0, 0.0, false, 0.0});
  CHECK(lift_row(longer, 16.0).empty());  // 65 items
  CHECK_EQ(cover_seq_counts().sides, sides);
  longer.pop_back();
  CHECK_EQ(lift_row(longer, 16.0).size(), static_cast<size_t>(1));  // 64
  CHECK_EQ(cover_seq_counts().sides, sides + 1);
}

TEST(cover_seq_limits) {
  // At most 16 items are lifted, those heavier than the capacity not counted.
  Ints w = {10, 10, 10};
  std::vector<char> in = {1, 1, 1};
  for (int k = 0; k < 20; ++k) w.push_back(k == 0 ? 30 : 9), in.push_back(0);
  Ints coef;
  std::int64_t rhs = 0;
  long long left = kCoverSeqTransitions;
  REQUIRE(cover_seq_lift(w, 20, in, coef, rhs, left) == CoverLift::Done);
  CHECK_EQ(coef[3], 0);
  for (size_t k = 4; k < 20; ++k) CHECK_EQ(coef[k], 1);
  for (size_t k = 20; k < 23; ++k) CHECK_EQ(coef[k], 0);
  // Every shorter allowance ends without a result and is never overdrawn; the exact one suffices.
  const long long need = kCoverSeqTransitions - left;
  CHECK(need > 0);
  for (long long have = 0; have <= need; ++have) {
    left = have;
    const CoverLift how = cover_seq_lift(w, 20, in, coef, rhs, left);
    CHECK(how == (have < need ? CoverLift::Budget : CoverLift::Done));
    CHECK(left >= 0);
  }
  CHECK_EQ(left, 0LL);
  // So does a stop at any look.
  for (int at = 1;; ++at) {
    int looks = 0;
    left = kCoverSeqTransitions;
    const CoverLift how = cover_seq_lift(w, 20, in, coef, rhs, left, kCoverSeqLifted, [&] { return ++looks == at; });
    if (how == CoverLift::Done) {
      CHECK_EQ(at, 3 + 16 + 1);
      break;
    }
    REQUIRE(how == CoverLift::Stopped);
  }

  // The allowance is that of a call: 64-item rows until it runs out, each cut made before that complete and valid.
  CoverSeqLifter l;
  l.begin();
  constexpr int kRows = 40;
  for (Index r = 0; r < kRows; ++r) {
    Items items;
    for (Index k = 0; k < 62; ++k) items.push_back({64 * r + k, 10.0, 0.98, true, 1.0});
    for (Index k = 62; k < 64; ++k) items.push_back({64 * r + k, 7.0, 0.9, false, 0.0});
    l.offer(items, 615.0, true);
  }
  const CoverSeqCounts c0 = cover_seq_counts();
  std::vector<Cut> cuts;
  l.finish(cuts);
  const CoverSeqCounts c1 = cover_seq_counts();
  CHECK_EQ(c1.budget - c0.budget, 1LL);
  CHECK(c1.transitions - c0.transitions <= kCoverSeqTransitions);
  CHECK(!cuts.empty() && cuts.size() < static_cast<size_t>(kRows));
  CHECK_EQ(c1.lifted - c0.lifted, static_cast<long long>(cuts.size()));
  for (const Cut& c : cuts) {
    CHECK_EQ(c.rhs, 61.0);
    CHECK_EQ(c.idx.size(), static_cast<size_t>(63));  // the first outsider gets 1, the second nothing
  }
}

TEST(cover_seq_order_of_rows) {
  // The covers with the least slack come first, whatever the order in which their rows are offered.
  auto run = [](bool backwards) {
    std::vector<Items> rows;
    for (Index r = 0; r < 5; ++r) {
      Items it = fixture();
      for (auto& i : it) i.j += 4 * r, i.z -= i.in ? 0.01 * static_cast<double>((3 * r) % 5) : 0.0;
      rows.push_back(it);
    }
    if (backwards) std::reverse(rows.begin(), rows.end());
    CoverSeqLifter l;
    l.begin();
    for (const Items& it : rows) l.offer(it, 16.0, true);
    std::vector<Cut> out;
    l.finish(out);
    return out;
  };
  const std::vector<Cut> a = run(false), b = run(true);
  CHECK_EQ(a.size(), static_cast<size_t>(5));
  CHECK(same_cuts(a, b));
}

TEST(cover_seq_interrupt_drops_the_call) {
  Switch on(1);
  auto two_rows = [] {
    CoverSeqLifter l;
    l.begin();
    Items second = fixture();
    for (auto& i : second) i.j += 4;
    l.offer(fixture(), 16.0, true);
    l.offer(second, 16.0, true);
    std::vector<Cut> out;
    l.finish(out);
    return out.size();
  };
  CHECK_EQ(two_rows(), static_cast<size_t>(2));
  // At every look: before a cover, before each of its items, and last just before the cuts are handed over.
  const CoverSeqCounts c0 = cover_seq_counts();
  long long looks = 1;
  for (;; ++looks) {
    set_cover_seq_interrupt(looks);
    const size_t n = two_rows();
    if (n == 2) break;
    REQUIRE(n == 0 && looks < 100);
  }
  set_cover_seq_interrupt(0);
  CHECK_EQ(looks, 2LL * (1 + 3 + 1) + 1 + 1);
  CHECK_EQ(cover_seq_counts().stopped - c0.stopped, looks - 1);
  // The solver's own flag.
  std::atomic<bool> flag{true};
  {
    InterruptScope scope(&flag);
    CHECK_EQ(two_rows(), static_cast<size_t>(0));
  }
  CHECK_EQ(two_rows(), static_cast<size_t>(2));
}

TEST(cover_seq_cut_loop_against_enumeration) {
  long long lifted[4] = {0, 0, 0, 0}, wrong[4] = {0, 0, 0, 0}, better = 0, threads = 0;
  const CoverSeqCounts c0 = cover_seq_counts();
  CoverSeqCounts c1 = c0;
  for (const CoverSeqBreak brk : {kNone, CoverSeqBreak::Capacity, CoverSeqBreak::StaleTable, CoverSeqBreak::Complement}) {
    Switch on(1, brk);
    const size_t at = static_cast<size_t>(brk);
    Rng rng(10700003);
    for (int t = 0; t < sanitized_count(3000, 10); ++t) {
      const MipProblem p = make_problem(random_model(rng));
      CutLoopStats with, without;
      const std::vector<Cut> cuts = loop_cuts(p, true, 1, &with);
      judge(p, cuts, lifted[at], wrong[at]);
      if (brk != kNone) continue;
      const std::vector<Cut> plain = loop_cuts(p, false, 1, &without);
      CHECK(std::none_of(plain.begin(), plain.end(), is_cover_seq));
      better += with.bound_after > without.bound_after + 1e-6;
      if (t % 10 == 0) {  // the separators on threads, checked against one thread within each round (an abort)
        const milp_test::ScopedEnv check("MILP_DEBUG_SEPA_PAR", "1");
        CHECK(same_cuts(cuts, loop_cuts(p, true, 3)));
        ++threads;
      }
    }
    if (brk == kNone) c1 = cover_seq_counts();
  }
  std::printf("  %lld lifted cuts in the loops, %lld wrong, bound better in %lld; %lld loops on threads; controls: %lld of"
              " %lld, %lld of %lld, %lld of %lld wrong\n  counts: loops %lld, rounds %lld, sides %lld, exact %lld, covers %lld,"
              " hopeless %lld, violated %lld, admitted %lld, unique %lld, selected %lld, displaced %lld, binding %lld, final"
              " %lld\n", lifted[0], wrong[0], better, threads, wrong[1], lifted[1], wrong[2], lifted[2], wrong[3], lifted[3],
              c1.loops - c0.loops, c1.rounds - c0.rounds, c1.sides - c0.sides, c1.exact - c0.exact, c1.covers - c0.covers,
              c1.hopeless - c0.hopeless, c1.violated - c0.violated, c1.admitted - c0.admitted, c1.unique - c0.unique,
              c1.selected - c0.selected, c1.displaced - c0.displaced, c1.binding - c0.binding, c1.in_final_lp - c0.in_final_lp);
  CHECK(lifted[0] > 20);
  CHECK_EQ(wrong[0], 0LL);
  CHECK(better > 0);
  CHECK(wrong[1] > 0);
  CHECK(wrong[3] > 0);
  // The counts fit together.
  CHECK(c1.exact - c0.exact < c1.sides - c0.sides);  // rows with fractions
  CHECK(c1.unique - c0.unique > 0);
  CHECK(c1.admitted - c0.admitted <= c1.violated - c0.violated);
  CHECK(c1.selected - c0.selected <= c1.admitted - c0.admitted);
  CHECK(c1.binding - c0.binding > 0);
}

TEST(cover_seq_separator_own_part) {
  // The cut loop's backoff and stops go by a separator's work() - extra_work() and by its own cuts: with the second
  // lifting the cover separator's are those without it, in the same order, and the lifted cuts come after them.
  Switch on(1);
  Rng rng(10700007);
  long long own = 0, lifted = 0, work = 0;
  for (int t = 0; t < sanitized_count(2000, 10); ++t) {
    const MipProblem p = make_problem(random_model(rng));
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    CutData data;
    data.build(p);
    std::vector<double> x;
    for (Index j = 0; j < p.num_cols(); ++j) x.push_back(p.is_int[j] ? rng.unit() : p.col_lb[j]);
    SepaContext ctx{p, lp, x.data(), p.num_rows(), data, 2};
    std::vector<Cut> cuts[2];
    for (const bool seq : {false, true}) {
      ctx.cover_seq = seq;
      const std::unique_ptr<Separator> sep = make_cover_separator();
      sep->separate(ctx, cuts[seq]);
      CHECK_EQ(sep->work(), sep->extra_work());
      CHECK(seq || sep->work() == 0);
      work += sep->work();
    }
    const auto first = std::find_if(cuts[1].begin(), cuts[1].end(), is_cover_seq);
    CHECK(std::all_of(first, cuts[1].end(), is_cover_seq));
    CHECK(same_cuts(std::vector<Cut>(cuts[1].begin(), first), cuts[0]));
    own += first - cuts[1].begin(), lifted += cuts[1].end() - first;
  }
  std::printf("  %lld cuts of the separator's own, %lld lifted a second time; work %lld\n", own, lifted, work);
  CHECK(own > 0);
  CHECK(lifted > 0);
  CHECK(work > 0);
}

TEST(cover_seq_first_round_and_later_rounds) {
  // No lifted cut in round 1, and none at all when that round's cover cuts are not violated.
  Switch on(1);
  Rng rng(10700004);
  int silent = 0, active = 0;
  for (int t = 0; t < sanitized_count(400, 4); ++t) {
    const MipProblem p = make_problem(random_model(rng));
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    CutLoopOptions o;
    o.gomory = o.mir = o.clique = o.mcf = o.zerohalf = o.implied_bound = false;
    o.cover_seq = true;
    o.max_rounds = 1, o.max_rounds_cheap = 0;
    const long long sides = cover_seq_counts().sides;
    std::vector<Cut> first;
    cut_loop(p, lp, o, Logger(0), Timer(), kInf, &first);
    const CoverSeqCounts c0 = cover_seq_counts();
    CHECK_EQ(c0.sides, sides);
    const std::vector<Cut> all = loop_cuts(p, true);
    const CoverSeqCounts c1 = cover_seq_counts();
    if (first.empty()) {
      ++silent;
      CHECK_EQ(c1.sides, c0.sides);
      CHECK(all.empty());
    } else {
      active += c1.rounds > c0.rounds;
      CHECK(c1.rounds - c0.rounds <= 3);
    }
  }
  std::printf("  %d loops without a cover cut in round 1, %d with later rounds\n", silent, active);
  CHECK(silent > 0);
  CHECK(active > 0);
}

TEST(cover_seq_solve_against_enumeration) {
  Rng rng(10700005);
  const CoverSeqCounts c0 = cover_seq_counts();
  long long solves = 0, interrupted_calls = 0, wrong = 0, limited = 0;
  const int models = sanitized_count(40, 4);
  for (int t = 0, drawn = 0; t < models && drawn < 100 * models; ++drawn) {
    const Model m = random_model(rng);
    {  // models where the cut loop alone finds such cuts
      Switch on(1);
      const std::vector<Cut> cuts = loop_cuts(make_problem(m), true);
      if (std::none_of(cuts.begin(), cuts.end(), is_cover_seq)) continue;
    }
    ++t;
    const double sign = m.sense == ObjSense::Maximize ? -1.0 : 1.0;
    Model least = m;  // the enumeration takes the objective as a minimum
    for (double& v : least.obj) v *= sign;
    least.obj_offset *= sign, least.sense = ObjSense::Minimize;
    const milp_test::ExactOptimum opt = milp_test::ExactEnumeration(least).run();
    if (!opt.why.empty()) continue;
    const double best = opt.high;
    for (const double gap : {0.0, 1e-6, 0.01, 0.1}) {
      for (const long long nodes : {0LL, 1LL, -1LL}) {
        for (const int look : {0, 1 + t % 12}) {
          Switch on(1);
          set_cover_seq_interrupt(look);
          SolverParams params = quiet();
          params.presolve = t % 2 == 0;
          params.mip_rel_gap = gap, params.mip_abs_gap = 0.0;
          params.node_limit = nodes;
          const long long stopped = cover_seq_counts().stopped;
          const SolveResult r = solve(m, params);
          interrupted_calls += cover_seq_counts().stopped - stopped;
          ++solves;
          const double tol = 1e-6 * std::max(1.0, std::abs(best));
          bool ok = true;
          if (best == kInf) {
            ok = !r.has_solution;
          } else {
            ok = r.status != Status::Infeasible && sign * r.bound <= best + tol;
            if (r.has_solution) ok = ok && sign * r.objective >= best - tol;
            if (nodes < 0) {
              ok = ok && r.status == Status::Optimal && sign * r.objective <= best + tol + gap * std::max(1.0, std::abs(sign * r.objective));
            } else {
              limited += r.status != Status::Optimal;
            }
          }
          wrong += !ok;
        }
      }
    }
  }
  const CoverSeqCounts c1 = cover_seq_counts();
  std::printf("  %lld solves (%lld stopped at a node limit), %lld wrong; %lld calls interrupted; %lld loops, %lld cuts selected\n",
              solves, limited, wrong, interrupted_calls, c1.loops - c0.loops, c1.selected - c0.selected);
  CHECK(solves > 200);
  CHECK_EQ(wrong, 0LL);
  CHECK(c1.loops > c0.loops);
  CHECK(c1.selected > c0.selected);
  CHECK(interrupted_calls > 0);
}

TEST(cover_seq_off_and_long_rows_change_nothing) {
  // Off, nothing is counted; and rows of more than 64 binaries are not taken: the search is the one without the switch,
  // to the work count. At most one loop per solve, sub-MIPs and restarts included.
  CHECK(!cover_seq_enabled() || std::getenv("MILP_COVER_SEQ") != nullptr);
  Rng rng(10700006);
  long long nodes = 0, taken = 0;
  for (int t = 0; t < 12; ++t) {
    ModelBuilder b;
    const int n = t < 3 ? 70 : 40;
    for (int j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), 20.0 + rng.pick(0, 30), 0.0, 1.0, VarType::Binary);
    for (int r = 0; r < 4; ++r) {
      const Index row = b.add_row("r" + std::to_string(r), -kInf, rng.pick(200, 300));
      for (int j = 0; j < n; ++j) b.add_coef(row, j, rng.pick(15, 45));
    }
    b.model().sense = ObjSense::Maximize;
    const Model m = b.build();
    SolverParams params = quiet();
    params.presolve = false;
    params.node_limit = 2000;
    SolveResult r[2];
    CoverSeqCounts c[3];
    for (int mode = 0; mode < 2; ++mode) {
      Switch set(mode);
      c[mode] = cover_seq_counts();
      r[mode] = solve(m, params);
    }
    c[2] = cover_seq_counts();
    CHECK_EQ(c[1].loops + c[1].sides + c[1].work, c[0].loops + c[0].sides + c[0].work);
    CHECK(c[2].loops - c[1].loops <= 1);
    if (t >= 3) {
      taken += c[2].sides - c[1].sides;
      CHECK(r[0].status != Status::Optimal || r[1].status != Status::Optimal || std::abs(r[0].objective - r[1].objective) < 1e-6);
      continue;
    }
    CHECK_EQ(c[2].sides, c[1].sides);
    CHECK_EQ(r[0].objective, r[1].objective);
    CHECK_EQ(r[0].bound, r[1].bound);
    CHECK_EQ(r[0].stats.nodes, r[1].stats.nodes);
    CHECK_EQ(r[0].stats.lp_iterations, r[1].stats.lp_iterations);
    CHECK_EQ(r[0].stats.work, r[1].stats.work);
    nodes += r[0].stats.nodes;
  }
  std::printf("  %lld nodes in both arms; %lld sides of the shorter rows taken\n", nodes, taken);
  CHECK(nodes > 10);
  CHECK(taken > 0);
}
