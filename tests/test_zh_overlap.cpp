// T-1073: MILP_ZH_OVERLAP (cuts/zerohalf.cpp, off by default): the zero-half sums that the elimination discards for a
// slack it counted more than once, rebuilt in exact integer arithmetic. The separator is called at given points, its
// rebuilt cuts are checked against every integer point of small models in exact arithmetic, and against the sums of all
// subsets of the row sides; the cut loop and the solver run with it on models whose optimum is enumerated.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct SwitchOverride {
  ~SwitchOverride() { set_zh_overlap(-1), set_zh_overlap_stop(-1); }
};

MipProblem problem(const Model& m) {
  MipProblem p;
  CHECK(MipProblem::from_model(m, &p));
  return p;
}

// The zero-half separator's cuts at x, without (overlap false) or with the rebuilt sums.
std::vector<Cut> separate_at(const MipProblem& p, std::vector<double> x, bool overlap, long long* work = nullptr) {
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  x.resize(static_cast<size_t>(p.num_cols()) + static_cast<size_t>(p.num_rows()), 0.0);
  CutData data;
  data.build(p);
  SepaContext ctx{p, lp, x.data(), p.num_rows(), data, 2};
  ctx.zh_overlap = overlap;
  std::vector<Cut> cuts;
  const auto sep = make_zerohalf_separator();
  sep->separate(ctx, cuts);
  if (work) *work = sep->work();
  return cuts;
}

bool same_row(const Cut& a, const Cut& b) { return a.idx == b.idx && a.val == b.val && a.rhs == b.rhs; }

size_t rebuilt_in(const std::vector<Cut>& cuts) {
  return static_cast<size_t>(std::count_if(cuts.begin(), cuts.end(), zh_overlap_cut));
}

// `on` is `off` followed by rebuilt cuts only.
bool ordinary_first(const std::vector<Cut>& off, const std::vector<Cut>& on) {
  if (rebuilt_in(off) != 0 || on.size() != off.size() + rebuilt_in(on)) return false;
  for (size_t k = 0; k < on.size(); ++k) {
    if (k < off.size() ? !same_row(off[k], on[k]) : !zh_overlap_cut(on[k])) return false;
  }
  return true;
}

// The cut as dense coefficients.
std::vector<double> dense(const Cut& c, Index n) {
  std::vector<double> a(static_cast<size_t>(n), 0.0);
  for (size_t k = 0; k < c.idx.size(); ++k) a[static_cast<size_t>(c.idx[k])] += c.val[k];
  return a;
}

// The largest violation of `cut` over the integer points, in exact arithmetic. A continuous column takes, in each row
// and in the cut on its own, the value of its box that is best there: no feasible point is missed. A free integer
// column is enumerated in [-window, window]. points: assignments that satisfy the rows (none: worst is -kInf).
struct Worst {
  double worst = -kInf;
  long long points = 0;
};
Worst exact_worst(const MipProblem& p, const Cut& cut, double window = 3.0) {
  const size_t n = static_cast<size_t>(p.num_cols()), m = static_cast<size_t>(p.num_rows());
  std::vector<double> lo(n), up(n), x(n, 0.0);
  for (size_t j = 0; j < n; ++j) {
    lo[j] = is_finite(p.col_lb[j]) ? std::ceil(p.col_lb[j]) : is_finite(p.col_ub[j]) ? std::floor(p.col_ub[j]) - window : -window;
    up[j] = is_finite(p.col_ub[j]) ? std::floor(p.col_ub[j]) : lo[j] + 2 * window;
    if (p.is_int[j]) x[j] = lo[j];
  }
  // sum of a x with every continuous term at its largest (dir 1) or smallest (dir -1) value, minus side
  auto excess = [&](const std::vector<std::pair<size_t, double>>& terms, double side, int dir) {
    milp_test::ExactSum s;
    for (const auto& [j, a] : terms) {
      if (p.is_int[j]) s.add(a, x[j]);
      else s.add(a, (a > 0.0) == (dir > 0) ? p.col_ub[j] : p.col_lb[j]);
    }
    s.add(-side);
    return s;
  };
  std::vector<std::vector<std::pair<size_t, double>>> rows(m);
  for (size_t j = 0; j < n; ++j) {
    for (Index k = p.A.begin(static_cast<Index>(j)); k < p.A.end(static_cast<Index>(j)); ++k) {
      rows[static_cast<size_t>(p.A.index[k])].emplace_back(j, p.A.value[k]);
    }
  }
  std::vector<std::pair<size_t, double>> terms;
  for (size_t k = 0; k < cut.idx.size(); ++k) terms.emplace_back(static_cast<size_t>(cut.idx[k]), cut.val[k]);
  Worst w;
  for (;;) {
    bool ok = true;
    for (size_t i = 0; i < m && ok; ++i) {
      ok = (!is_finite(p.row_ub[i]) || excess(rows[i], p.row_ub[i], -1).sign() <= 0) &&
           (!is_finite(p.row_lb[i]) || excess(rows[i], p.row_lb[i], 1).sign() >= 0);
    }
    if (ok) ++w.points, w.worst = std::max(w.worst, excess(terms, cut.rhs, 1).value());
    size_t j = 0;
    for (; j < n; ++j) {
      if (!p.is_int[j]) continue;
      if (x[j] < up[j]) {
        x[j] += 1.0;
        break;
      }
      x[j] = lo[j];
    }
    if (j == n) return w;
  }
}

// The fixture: the sides A, B, C over x1..x4 in {0, 1} at (.45, .44, .19, .14). The sum B + C has the slack .74 and
// gives -x1 + x2 + x4 <= 0, violated by .13; the elimination charges it 1.04 (A's slack twice).
constexpr long long kA[3][4] = {{-1, 1, 0, -1}, {-1, 0, -1, 2}, {-1, 2, 1, 0}}, kB[3] = {0, 0, 1};
constexpr double kX[4] = {0.45, 0.44, 0.19, 0.14};
constexpr long long kCut[4] = {-1, 1, 0, 1};

// The same in other coordinates: x_j = y_j - shift[j], or shift[j] + 1 - y_j where bit j of `flip` is set; y_j is in
// [shift, shift + 1]. rows: 0 the sides as <= rows, 1 as >= rows of the negated sums, 2 and 3 as 0 and 1 with a second
// side that is far away, 4 as 0 with a second side one below. order: the columns' places.
struct Fixture {
  MipProblem p;
  std::vector<double> x;
  std::vector<double> cut;  // the expected cut
  double cut_rhs = 0.0;
};
Fixture fixture(const std::array<long long, 4>& shift, int flip, int rows, const std::array<int, 4>& order,
                const std::array<int, 3>& row_order) {
  Fixture f;
  ModelBuilder b;
  f.x.assign(4, 0.0), f.cut.assign(4, 0.0);
  std::array<Index, 4> at{};  // the column of x_j
  for (int place = 0; place < 4; ++place) {
    const int j = order[static_cast<size_t>(place)];
    const double s = static_cast<double>(shift[static_cast<size_t>(j)]);
    at[static_cast<size_t>(j)] = b.add_col("y" + std::to_string(j), 1.0, s, s + 1.0, VarType::Integer);
  }
  // sum a_j x_j <= rhs in y
  auto turned = [&](const long long (&a)[4], long long rhs, std::vector<double>& c) {
    for (size_t j = 0; j < 4; ++j) {
      const bool fl = (flip >> j) & 1;
      c[static_cast<size_t>(at[j])] = static_cast<double>(fl ? -a[j] : a[j]);
      rhs += fl ? -a[j] * (shift[j] + 1) : a[j] * shift[j];
    }
    return static_cast<double>(rhs);
  };
  for (int r : row_order) {
    std::vector<double> c(4, 0.0);
    const double rhs = turned(kA[r], kB[r], c), sign = rows == 1 || rows == 3 ? -1.0 : 1.0;
    const double other = rows == 2 || rows == 3 ? rhs - 20.0 : rows == 4 ? rhs - 1.0 : -kInf;
    const Index row = b.add_row("r" + std::to_string(r), sign > 0 ? other : -rhs, sign > 0 ? rhs : -other);
    for (size_t j = 0; j < 4; ++j) {
      if (c[j] != 0.0) b.add_coef(row, static_cast<Index>(j), sign * c[j]);
    }
  }
  f.p = problem(b.build());
  f.cut_rhs = turned(kCut, 0, f.cut);
  for (size_t j = 0; j < 4; ++j) {
    const double s = static_cast<double>(shift[j]);
    f.x[static_cast<size_t>(at[j])] = (flip >> j) & 1 ? s + 1.0 - kX[j] : s + kX[j];
  }
  return f;
}

bool has_cut(const std::vector<Cut>& cuts, const std::vector<double>& a, double rhs, bool rebuilt) {
  return std::any_of(cuts.begin(), cuts.end(), [&](const Cut& c) {
    return zh_overlap_cut(c) == rebuilt && c.rhs == rhs && dense(c, static_cast<Index>(a.size())) == a;
  });
}

// Small models with integral rows around a fractional point x (hundredths), each with a slack below .45 there: what the
// fixture is, at random. continuous: a last column that is no integer, in some rows. pull: the objective is the distance
// to x (a column t_j >= |100 (x_j - x*_j)| each), so that x is where the first LP ends.
struct Near {
  Model m;
  std::vector<double> x;
};
Near near_rows(std::mt19937& rng, bool continuous, bool pull) {
  Near out;
  ModelBuilder b;
  const int n = 5 + static_cast<int>(rng() % 3), m = 6 + static_cast<int>(rng() % 5);
  const double sense = rng() % 2 ? 1.0 : -1.0;
  std::vector<int> x100;
  for (int j = 0; j < n; ++j) {
    const int lo = rng() % 3 ? 0 : static_cast<int>(rng() % 5) - 3, width = rng() % 3 ? 1 : 2;
    b.add_col("x" + std::to_string(j), 0.0, lo, lo + width, VarType::Integer);
    x100.push_back(100 * (lo + static_cast<int>(rng() % static_cast<unsigned>(width))) + 1 + static_cast<int>(rng() % 99));
    out.x.push_back(x100.back() / 100.0);
  }
  if (continuous) b.add_col("c", 0.0, 0.0, 1.5), out.x.push_back(0.0);
  for (int i = 0, tries = 0; i < m && tries < 200; ++tries) {
    int act = 0;
    std::vector<std::pair<Index, double>> terms;
    for (int j = 0; j < n; ++j) {
      if (rng() % 2) continue;
      const int a = (rng() % 2 ? 1 : -1) * (rng() % 3 ? 1 : 2);
      terms.emplace_back(j, a), act += a * x100[static_cast<size_t>(j)];
    }
    const int up = act >= 0 ? (act + 99) / 100 : -(-act / 100);
    if (terms.size() < 2 || 100 * up - act >= 45) continue;
    ++i;
    if (continuous && rng() % 4 == 0) terms.emplace_back(n, 0.5);
    const int kind = static_cast<int>(rng() % 6);
    const Index row = kind == 0   ? b.add_row("r", -up, kInf)
                      : kind == 1 ? b.add_row("r", up - 1 - static_cast<int>(rng() % 3), up)
                                  : b.add_row("r", -kInf, up);
    for (const auto& [j, a] : terms) b.add_coef(row, j, kind == 0 ? -a : a);
  }
  for (int j = 0; j < n && pull; ++j) {
    const Index t = b.add_col("t" + std::to_string(j), sense, 0.0, 300.0);
    out.x.push_back(0.0);
    for (double s : {1.0, -1.0}) {
      const Index row = b.add_row("d", -kInf, s * x100[static_cast<size_t>(j)]);
      b.add_coef(row, j, 100.0 * s), b.add_coef(row, t, -1.0);
    }
  }
  b.model().sense = sense > 0 ? ObjSense::Minimize : ObjSense::Maximize;
  out.m = b.build();
  return out;
}

// The cuts that a root cut loop adds to the LP, and its last round that added any.
std::vector<Cut> loop_cuts(const MipProblem& p, bool first_root, int threads, int* rounds = nullptr) {
  CutLoopOptions o;
  o.zerohalf = true, o.first_root = first_root, o.threads = threads;
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  std::vector<Cut> cuts;
  const CutLoopStats stats = cut_loop(p, lp, o, Logger(0), Timer(), kInf, &cuts);
  if (rounds) *rounds = stats.rounds;
  return cuts;
}

}  // namespace

TEST(zh_overlap_fixture) {
  const Fixture f = fixture({0, 0, 0, 0}, 0, 0, {0, 1, 2, 3}, {0, 1, 2});
  const ZhOverlapCounts c0 = zh_overlap_counts();
  const std::vector<Cut> off = separate_at(f.p, f.x, false), on = separate_at(f.p, f.x, true);
  const ZhOverlapCounts c1 = zh_overlap_counts();
  CHECK(!has_cut(off, f.cut, f.cut_rhs, false));
  CHECK(ordinary_first(off, on));
  if (!CHECK_EQ(rebuilt_in(on), static_cast<size_t>(1))) return;
  const Cut& cut = on.back();
  CHECK(has_cut(on, {-1.0, 1.0, 0.0, 1.0}, 0.0, true));
  CHECK_NEAR(cut.activity(f.x.data()) - cut.rhs, 0.13, 1e-12);
  CHECK_EQ(cut.tol, 0.0);
  const Worst w = exact_worst(f.p, cut);
  CHECK_EQ(w.points, 6LL);
  CHECK_EQ(w.worst, 0.0);
  CHECK_EQ(c1.calls - c0.calls, 1LL);
  CHECK_EQ(c1.light - c0.light, 1LL);
  CHECK_EQ(c1.rebuilt - c0.rebuilt, 1LL);
  CHECK(c1.discarded - c0.discarded >= c1.shared - c0.shared);
  // The oracle must refuse invalid cuts: the same one a unit tighter, and the even sum A + B "rounded" as an odd one.
  Cut tighter = cut;
  tighter.rhs -= 1.0;
  CHECK_EQ(exact_worst(f.p, tighter).worst, 1.0);
  Cut even;  // A + B is -2 x1 + x2 - x3 + x4 <= 0
  even.idx = {0, 2}, even.val = {-1.0, -1.0}, even.rhs = -1.0;
  CHECK(exact_worst(f.p, even).worst > 0.0);
}

TEST(zh_overlap_coordinates) {
  // The fixture with its columns shifted and complemented (sides negative and odd, or large), its rows turned over or
  // ranged, and its rows and columns in another order: the same cut every time, and valid.
  const std::vector<std::array<long long, 4>> shifts = {
      {0, 0, 0, 0}, {-1, -1, -1, -1}, {3, -5, 7, -2}, {-7, 4, -3, 9}, {1000001, -999999, 5, 1000003},
      {-100000000001LL, 0, 0, 0}, {100000000001LL, 100000000001LL, 100000000001LL, 1}};
  int made = 0, negative = 0;
  for (const auto& shift : shifts) {
    for (int flip = 0; flip < 16; ++flip) {
      for (int rows = 0; rows < 5; ++rows) {
        const Fixture f = fixture(shift, flip, rows, {0, 1, 2, 3}, {0, 1, 2});
        const std::vector<Cut> off = separate_at(f.p, f.x, false), on = separate_at(f.p, f.x, true);
        CHECK(ordinary_first(off, on));
        CHECK(has_cut(on, f.cut, f.cut_rhs, true));
        for (const Cut& c : on) CHECK(!zh_overlap_cut(c) || exact_worst(f.p, c).worst <= 0.0);
        negative += f.p.row_ub[2] < 0.0 && std::fmod(f.p.row_ub[2], 2.0) != 0.0;
        ++made;
      }
    }
  }
  CHECK(negative > 0);
  std::array<int, 4> order = {0, 1, 2, 3};
  do {
    std::array<int, 3> row_order = {0, 1, 2};
    do {
      const Fixture f = fixture({2, -3, 0, 1}, 5, 0, order, row_order);
      CHECK(has_cut(separate_at(f.p, f.x, true), f.cut, f.cut_rhs, true));
      ++made;
    } while (std::next_permutation(row_order.begin(), row_order.end()));
  } while (std::next_permutation(order.begin(), order.end()));
  std::printf("  zero-half overlap: %d forms of the fixture, %d with a negative odd side\n", made, negative);
}

TEST(zh_overlap_repeated_ancestry) {
  // P1 = -u + 2 q <= 0 and P2 = -v + 2 q <= 0 (slack .1 each) are pivots of both B = -u - v + w + 2 r <= 0 and
  // C = u - v + w + 2 r <= 1 (slack .3 each) before those two meet in w: charged 1.0 with P1 and P2 twice each, B + C
  // has the slack .6 and gives -v + w + 2 r <= 0, violated by .2.
  ModelBuilder b;
  for (const char* name : {"u", "v", "w", "q", "r"}) b.add_col(name, -1.0, 0.0, 1.0, VarType::Binary);
  const std::vector<std::vector<double>> a = {{-1, 0, 0, 2, 0}, {0, -1, 0, 2, 0}, {-1, -1, 1, 0, 2}, {1, -1, 1, 0, 2}};
  const std::vector<double> rhs = {0.0, 0.0, 0.0, 1.0};
  for (size_t i = 0; i < a.size(); ++i) {
    const Index row = b.add_row("r", -kInf, rhs[i]);
    for (size_t j = 0; j < 5; ++j) {
      if (a[i][j] != 0.0) b.add_coef(row, static_cast<Index>(j), a[i][j]);
    }
  }
  const MipProblem p = problem(b.build());
  const std::vector<double> x = {0.5, 0.5, 0.3, 0.2, 0.2};
  const std::vector<Cut> off = separate_at(p, x, false), on = separate_at(p, x, true);
  CHECK(ordinary_first(off, on));
  CHECK_EQ(rebuilt_in(on), static_cast<size_t>(1));
  CHECK(has_cut(on, {0.0, -1.0, 1.0, 0.0, 2.0}, 0.0, true));
  CHECK_NEAR(on.back().activity(x.data()) - on.back().rhs, 0.2, 1e-12);
  CHECK(exact_worst(p, on.back()).worst <= 0.0);
}

TEST(zh_overlap_refusals) {
  // What the ordinary cuts allow and the rebuilt ones must not: the fixture with one thing changed that is not exactly
  // an integer, or too large. Each time the sum is still found, and refused.
  enum class What { Nothing, Coefficient, Side, Scaled, Continuous, Bound, Large, FreeEven, FreeOdd };
  struct Out {
    std::vector<Cut> off, on;
    ZhOverlapCounts d;
    Worst worst;
  };
  auto run = [](What what) {
    ModelBuilder b;
    // Large: x2 and x4 around 4e11, so that the sides of B and C are 8e11 each and their sum is beyond 1e12.
    const double big = what == What::Large ? 4e11 : 0.0;
    std::vector<double> x(kX, kX + 4);
    x[1] += big, x[3] += big;
    for (int j = 0; j < 4; ++j) {
      const double lo = j % 2 ? big : 0.0;
      b.add_col("x" + std::to_string(j), -1.0, lo, lo + 1.0, VarType::Integer);
    }
    if (what == What::Continuous) b.add_col("c", 0.0, 0.0, 1.0), x.push_back(0.0);
    const bool free_col = what == What::FreeEven || what == What::FreeOdd;
    if (free_col) b.add_col("w", 0.0, -kInf, kInf, VarType::Integer), x.push_back(0.0);
    for (int r = 0; r < 3; ++r) {
      double side = static_cast<double>(kB[r]);
      for (int j = 0; j < 4; ++j) side += j % 2 ? static_cast<double>(kA[r][j]) * big : 0.0;
      const double scale = what == What::Scaled && r == 1 ? 0.5 : 1.0;
      if (what == What::Side && r == 2) side += 1e-10;
      const Index row = b.add_row("r", -kInf, scale * side);
      for (int j = 0; j < 4; ++j) {
        double v = static_cast<double>(kA[r][j]);
        if (what == What::Coefficient && r == 1 && j == 3) v += 1e-10;
        if (v != 0.0) b.add_coef(row, j, scale * v);
      }
      if (what == What::Continuous && r == 1) b.add_coef(row, 4, 1.0);
      if (free_col && r == 1) b.add_coef(row, 4, what == What::FreeEven ? 2.0 : 1.0);
    }
    MipProblem p = problem(b.build());
    if (what == What::Bound) p.col_ub[0] = 1.5, p.col_lb[3] = -1e-13;
    Out o;
    o.off = separate_at(p, x, false);
    const ZhOverlapCounts c0 = zh_overlap_counts();
    o.on = separate_at(p, x, true);
    const ZhOverlapCounts c1 = zh_overlap_counts();
    o.d.light = c1.light - c0.light, o.d.rebuilt = c1.rebuilt - c0.rebuilt, o.d.inexact = c1.inexact - c0.inexact;
    o.d.range = c1.range - c0.range, o.d.parity = c1.parity - c0.parity;
    if (rebuilt_in(o.on) > 0) o.worst = exact_worst(p, o.on.back());
    if (what == What::FreeOdd) {
      // The invalid variant, the coefficient 1 of w halved to 0 as if w had a bound: w = -1 violates it.
      Cut halved;
      halved.idx = {0, 1, 3}, halved.val = {-1.0, 1.0, 1.0}, halved.rhs = 0.0;
      o.worst = exact_worst(p, halved);
    }
    CHECK(ordinary_first(o.off, o.on));
    CHECK_EQ(o.d.rebuilt, static_cast<long long>(rebuilt_in(o.on)));
    CHECK_EQ(o.d.light, o.d.rebuilt + o.d.inexact + o.d.range + o.d.parity);
    return o;
  };
  CHECK_EQ(run(What::Nothing).d.rebuilt, 1LL);
  for (What what : {What::Coefficient, What::Side, What::Scaled, What::Continuous}) {
    const Out o = run(what);
    CHECK_EQ(o.d.inexact, 1LL);
    CHECK_EQ(o.d.rebuilt, 0LL);
  }
  // A bound that is not an integer: the elimination does not take the parity of such a row for odd, or the sum is
  // refused; no cut either way.
  CHECK_EQ(run(What::Bound).d.rebuilt, 0LL);
  const Out large = run(What::Large);
  CHECK_EQ(large.d.range, 1LL);
  CHECK_EQ(large.d.rebuilt, 0LL);
  // A free integer has no bound to shift to: with an even coefficient in the sum it is halved as it is (2 w -> w), with
  // an odd one there is no cut of that sum.
  const Out even = run(What::FreeEven);
  CHECK(has_cut(even.on, {-1.0, 1.0, 0.0, 1.0, 1.0}, 0.0, true));
  CHECK(even.worst.points > 6);
  CHECK_EQ(even.worst.worst, 0.0);
  const Out odd = run(What::FreeOdd);
  CHECK_EQ(odd.d.rebuilt, 0LL);
  CHECK(odd.worst.worst > 0.0);
}

TEST(zh_overlap_pool_repeats) {
  // remove_repeats: a candidate for which `extra` holds leaves when another has its row, the first of equal extra ones
  // stays, the others stay in their order.
  ModelBuilder b;
  for (int j = 0; j < 4; ++j) b.add_col("x" + std::to_string(j), -1.0, 0.0, 1.0, VarType::Binary);
  const Index row = b.add_row("r", -kInf, 3.0);
  for (int j = 0; j < 4; ++j) b.add_coef(row, j, 1.0);
  const MipProblem p = problem(b.build());
  const std::vector<double> x = {0.9, 0.9, 0.9, 0.9};
  CutPool pool(p, CutPoolOptions());
  auto add = [&](std::vector<Index> idx, std::vector<double> val, double rhs, const char* origin) {
    Cut c;
    c.idx = std::move(idx), c.val = std::move(val), c.rhs = rhs, c.origin = origin;
    CHECK(pool.add(std::move(c), x.data()));
  };
  add({0, 1}, {1, 1}, 1.0, "zerohalf");
  add({0, 1}, {1, 1}, 1.0, "clique");           // the ordinary cuts are not looked at
  add({1, 0}, {1, 1}, 1.0, kZhOverlapOrigin);   // out: as the first
  add({0, 1, 2}, {1, 1, 1}, 1.0, kZhOverlapOrigin);
  add({0, 1, 2}, {1, 1, 1}, 1.0, kZhOverlapOrigin);  // out: as the one before
  add({0, 1, 2}, {1, 1, 1}, 2.0, kZhOverlapOrigin);  // another side
  add({0, 1, 3}, {1, 1, 1}, 1.0, "zerohalf");
  add({0, 1, 3}, {1, 1, 1}, 1.0, kZhOverlapOrigin);  // out: the other comes before or after it
  add({0, 2}, {1, 1}, 1.0, kZhOverlapOrigin);        // out: the ordinary one comes after it
  add({0, 2}, {1, 1}, 1.0, "zerohalf");
  long long visits = 0;
  CHECK_EQ(pool.remove_repeats(zh_overlap_cut, &visits), static_cast<size_t>(4));
  CHECK(visits > 0);
  std::string left;
  for (const Cut& c : pool.cuts()) left += (zh_overlap_cut(c) ? "e" : "o") + std::to_string(c.idx.size());
  CHECK_EQ(left, std::string("o2o2e3e3o3o2"));
  CHECK_EQ(pool.remove_repeats(zh_overlap_cut, &visits), static_cast<size_t>(0));
  pool.remove_if(zh_overlap_cut);
  CHECK_EQ(pool.size(), static_cast<size_t>(4));
}

TEST(zh_overlap_random_sums) {
  // Every rebuilt cut is the zero-half cut of a sum of different row sides, each once (found among all subsets), its
  // weight is below the limit, and it holds at every integer point; the ordinary cuts are those without the switch, and
  // their number and order do not change.
  std::mt19937 rng(1073);
  int models = 0, rebuilt = 0, invalid = 0, unknown = 0, sums3 = 0, sums4 = 0, tight = 0, caught = 0, changed = 0, ranged = 0;
  for (int t = 0; t < milp_test::sanitized_count(6000, 6); ++t) {
    const bool continuous = t % 5 == 0;
    const Near near = near_rows(rng, continuous, false);
    const MipProblem p = problem(near.m);
    const size_t n = static_cast<size_t>(p.num_cols());
    const std::vector<double>& x = near.x;
    ++models;
    const std::vector<Cut> off = separate_at(p, x, false), on = separate_at(p, x, true);
    changed += !ordinary_first(off, on);
    if (rebuilt_in(on) == 0) continue;
    // The sides of the rows without the continuous column, as integers.
    struct Side {
      std::vector<long long> a;
      long long b;
      double slack;
      Index row;
    };
    std::vector<Side> sides;
    const SparseMatrix R = p.A.transpose();
    for (Index i = 0; i < p.num_rows(); ++i) {
      if (continuous && R.end(i) > R.begin(i) && R.index[R.end(i) - 1] == static_cast<Index>(n) - 1) continue;
      for (int sign : {1, -1}) {
        const double side = sign > 0 ? p.row_ub[i] : -p.row_lb[i];
        if (!is_finite(side)) continue;
        Side s{std::vector<long long>(n, 0), std::llround(side), side, i};
        for (Index k = R.begin(i); k < R.end(i); ++k) {
          s.a[static_cast<size_t>(R.index[k])] = sign * std::llround(R.value[k]);
          s.slack -= sign * R.value[k] * x[static_cast<size_t>(R.index[k])];
        }
        s.slack = std::max(0.0, s.slack);
        if (s.slack < 0.9) sides.push_back(s);
      }
    }
    std::vector<std::vector<double>> want;  // the rebuilt cuts, their sides last
    for (const Cut& c : on) {
      if (!zh_overlap_cut(c)) continue;
      ++rebuilt;
      const Worst w = exact_worst(p, c);
      invalid += w.worst > 0.0;
      tight += w.worst == 0.0;
      Cut mutant = c;
      mutant.rhs -= 1.0;
      caught += exact_worst(p, mutant).worst > 0.0;
      want.push_back(dense(c, p.num_cols()));
      want.back().push_back(c.rhs);
    }
    std::vector<size_t> fewest(want.size(), 0);
    if (sides.size() > 14) continue;  // does not happen with at most 9 rows, few of them ranged
    for (unsigned set = 1; set < (1u << sides.size()); ++set) {
      std::vector<long long> a(n, 0);
      long long b = 0;
      double weight = 0.0;
      size_t count = 0;
      for (size_t s = 0; s < sides.size(); ++s) {
        if (!((set >> s) & 1u)) continue;
        for (size_t j = 0; j < n; ++j) a[j] += sides[s].a[j];
        b += sides[s].b, weight += sides[s].slack, ++count;
      }
      std::vector<double> cut(n + 1, 0.0);
      std::vector<long long> q(n, 0), bound(n, 0);
      for (size_t j = 0; j < n; ++j) {
        const bool lower = x[j] - p.col_lb[j] <= p.col_ub[j] - x[j];
        bound[j] = std::llround(lower ? p.col_lb[j] : p.col_ub[j]);
        b -= a[j] * bound[j];
        // floor(a / 2) at the lower bound, -floor(-a / 2) at the upper one
        const long long half = a[j] / 2, odd = a[j] % 2;
        q[j] = half + (lower ? (odd < 0 ? -1 : 0) : (odd > 0 ? 1 : 0));
        if (odd != 0) weight += std::abs(x[j] - static_cast<double>(bound[j]));
      }
      if (b % 2 == 0 || !(weight < 0.9 + 1e-9)) continue;
      long long rhs = (b - (b % 2 > 0 ? 1 : -1)) / 2 - (b < 0 ? 1 : 0);  // floor(b / 2)
      for (size_t j = 0; j < n; ++j) rhs += q[j] * bound[j], cut[j] = static_cast<double>(q[j]);
      cut[n] = static_cast<double>(rhs);
      for (size_t k = 0; k < want.size(); ++k) {
        if (cut == want[k] && (fewest[k] == 0 || count < fewest[k])) {
          fewest[k] = count;
          for (size_t s = 0; s < sides.size(); ++s) {
            ranged += ((set >> s) & 1u) && is_finite(p.row_lb[sides[s].row]) && is_finite(p.row_ub[sides[s].row]);
          }
        }
      }
    }
    for (size_t f : fewest) unknown += f == 0, sums3 += f >= 3, sums4 += f >= 4;
  }
  std::printf("  zero-half overlap: %d models, %d rebuilt cuts (%d of 3 and more sides, %d of 4 and more, %d sides of ranged "
              "rows; %d tight at an integer point), a unit tighter %d are caught\n",
              models, rebuilt, sums3, sums4, ranged, tight, caught);
  CHECK_EQ(changed, 0);
  CHECK_EQ(invalid, 0);
  CHECK_EQ(unknown, 0);
  CHECK(rebuilt > models / 20);  // 604 of 6000 models, 93 of the sanitizer builds' 1000
  CHECK(sums3 > 10);
  CHECK(ranged > 0);
  CHECK(caught >= tight && caught > rebuilt / 2);
}

TEST(zh_overlap_stopped_anywhere) {
  // A stop seen at any poll, or an interrupt, leaves the ordinary cuts of the call and nothing else.
  SwitchOverride restore;
  std::mt19937 rng(7);
  int calls = 0, stops = 0;
  for (int t = 0; t < 400; ++t) {
    const Near near = near_rows(rng, false, false);
    const MipProblem p = problem(near.m);
    const std::vector<double>& x = near.x;
    set_zh_overlap_stop(-1);
    const ZhOverlapCounts c0 = zh_overlap_counts();
    const std::vector<Cut> all = separate_at(p, x, true);
    const long long light = zh_overlap_counts().light - c0.light;
    if (light == 0) continue;
    ++calls;
    const std::vector<Cut> off = separate_at(p, x, false);
    for (long long k = 0; k < light; ++k) {
      set_zh_overlap_stop(k);
      const std::vector<Cut> on = separate_at(p, x, true);
      CHECK(on.size() == off.size() && ordinary_first(off, on));
      ++stops;
    }
    set_zh_overlap_stop(light);  // past the last poll
    CHECK_EQ(separate_at(p, x, true).size(), all.size());
    set_zh_overlap_stop(-1);
    const std::atomic<bool> flag{true};
    const InterruptScope scope(&flag);
    CHECK_EQ(rebuilt_in(separate_at(p, x, true)), static_cast<size_t>(0));
  }
  std::printf("  zero-half overlap: %d calls stopped at %d polls\n", calls, stops);
  CHECK(calls > 10);
}

TEST(zh_overlap_work_limit) {
  // Many nearly tight rows over few columns: the extra visits stop at a twentieth of the elimination's work limit (here
  // its least value, 1e6), are what work() returns, and are 0 without the switch. The point is in 64ths: every slack and
  // sum is exact, so that ties between them are ties on every platform.
  std::mt19937 rng(11);
  ModelBuilder b;
  const int n = 60;
  std::vector<double> x;
  for (int j = 0; j < n; ++j) {
    b.add_col("x" + std::to_string(j), -1.0, 0.0, 1.0, VarType::Binary);
    x.push_back((3 + j % 29) / 64.0);
  }
  for (int i = 0; i < 4000; ++i) {
    double act = 0.0;
    std::vector<std::pair<Index, double>> terms;
    for (int j = 0; j < n; ++j) {
      if (rng() % 12) continue;
      const double a = rng() % 2 ? 1.0 : -1.0;
      terms.emplace_back(j, a), act += a * x[static_cast<size_t>(j)];
    }
    if (std::ceil(act) == act) continue;  // a pivot row without slack has nothing dropped
    const Index row = b.add_row("r", -kInf, std::ceil(act));
    for (const auto& [j, a] : terms) b.add_coef(row, j, a);
  }
  const MipProblem p = problem(b.build());
  long long work_off = -1, work_on = -1;
  const ZhOverlapCounts c0 = zh_overlap_counts();
  const std::vector<Cut> off = separate_at(p, x, false, &work_off), on = separate_at(p, x, true, &work_on);
  const ZhOverlapCounts c1 = zh_overlap_counts();
  std::printf("  zero-half overlap: %zu ordinary cuts, %zu rebuilt; work %lld; %lld discarded, %lld not looked at\n", off.size(),
              rebuilt_in(on), work_on, c1.discarded - c0.discarded, c1.left - c0.left);
  CHECK(ordinary_first(off, on));
  CHECK_EQ(work_off, 0LL);
  CHECK(work_on > 0 && work_on <= 50000);
  CHECK_EQ(work_on, c1.work - c0.work);
  CHECK(c1.left - c0.left > 0);
  CHECK(on.size() <= 1000);
}

TEST(zh_overlap_cut_loop) {
  // The root cut loop: without the main search's first root, or stopped at the first poll, its cuts are those without the
  // switch; with it every cut holds at every integer point. The loop on one thread and on two gives the same. The
  // separator looks for the sums in rounds 2 to 4 and no others, and only when the first round had a zero-half cut. A
  // stop first seen between a sum's rebuilding and the pool leaves the loop without the switch too.
  SwitchOverride restore;
  std::mt19937 rng(3);
  struct Run {
    std::vector<Cut> cuts;
    int rounds = 0;
    ZhOverlapCounts did;  // calls, loops, light, rebuilt, kept, fresh, selected, binding, stopped
  };
  ZhOverlapCounts sum;  // of the runs with the switch, on one thread and without a stop
  int loops = 0, bad = 0, other = 0, calls = 0, met = 0, fewer = 0, idle = 0, longer = 0, admission = 0, unadmitted = 0;
  for (int t = 0; t < 1500; ++t) {  // in the sanitizer builds too: few loops have a new row, fewer a repeated one
    const MipProblem p = problem(near_rows(rng, t % 4 == 0, true).m);
    auto run = [&](int mode, bool first_root, int threads, long long stop) {
      set_zh_overlap(mode), set_zh_overlap_stop(stop);
      Run r;
      const ZhOverlapCounts c0 = zh_overlap_counts();
      r.cuts = loop_cuts(p, first_root, threads, &r.rounds);
      const ZhOverlapCounts c1 = zh_overlap_counts();
      for (auto f : {&ZhOverlapCounts::calls, &ZhOverlapCounts::loops, &ZhOverlapCounts::light, &ZhOverlapCounts::rebuilt,
                     &ZhOverlapCounts::kept, &ZhOverlapCounts::fresh, &ZhOverlapCounts::selected,
                     &ZhOverlapCounts::binding, &ZhOverlapCounts::stopped}) {
        r.did.*f = c1.*f - c0.*f;
      }
      return r;
    };
    auto equal = [](const Run& a, const Run& b) {
      return a.cuts.size() == b.cuts.size() && std::equal(a.cuts.begin(), a.cuts.end(), b.cuts.begin(), same_row);
    };
    const Run base = run(0, true, 1, -1), later = run(1, false, 1, -1), on = run(1, true, 1, -1);
    other += !equal(base, later);
    calls += base.did.calls != 0 || base.did.loops != 0 || later.did.calls != 0 || later.did.loops != 0;
    // One call for each of the rounds 2 to 4. The round after the last that added cuts may have looked for some: one
    // more. A call that finds no row of small slack ends before it is counted: rarely, one less.
    const long long most = on.did.loops == 0 ? 0 : std::min(on.rounds, 3);
    calls += on.did.calls > most;
    met += on.did.loops == 1, fewer += on.did.loops == 1 && on.did.calls < std::min(on.rounds, 4) - 1;
    idle += on.did.loops == 0 && on.rounds >= 2, longer += on.did.calls == 3 && on.rounds >= 5;
    for (auto f : {&ZhOverlapCounts::kept, &ZhOverlapCounts::fresh, &ZhOverlapCounts::selected, &ZhOverlapCounts::binding}) {
      sum.*f += on.did.*f;
    }
    if (on.did.fresh == 0) {  // no new row: the same loop
      other += !equal(base, on);
      continue;
    }
    ++loops;
    other += !equal(base, run(1, true, 1, 0));
    other += !equal(on, run(1, true, 2, -1));
    for (long long stop : {1, 2, 3}) {
      const Run r = run(1, true, 1, stop);
      for (const Cut& c : r.cuts) bad += zh_overlap_cut(c) && exact_worst(p, c).worst > 0.0;
      if (stop != 1 || r.did.light != 1 || r.did.rebuilt != 1) continue;
      // Its one sum was rebuilt after the first poll; the second is the one before the pool.
      admission += !equal(base, on);
      unadmitted += !equal(base, r) || r.did.stopped != 1 || r.did.kept != 0;
    }
    for (const Cut& c : on.cuts) bad += zh_overlap_cut(c) && exact_worst(p, c).worst > 0.0;
  }
  std::printf("  zero-half overlap: %d cut loops with a new row; %lld in the pool, %lld fresh, %lld selected, %lld binding; "
              "%d loops met the condition (%d with a call less, %d of 5 rounds and more), %d did not; %d stopped before the "
              "pool\n",
              loops, sum.kept, sum.fresh, sum.selected, sum.binding, met, fewer, longer, idle, admission);
  CHECK_EQ(bad, 0);
  CHECK_EQ(other, 0);
  CHECK_EQ(calls, 0);
  CHECK_EQ(unadmitted, 0);
  CHECK(loops > 0);
  CHECK(sum.selected > 0);
  CHECK(sum.fresh < sum.kept);  // repeats of other candidates left the pool
  CHECK(longer > 0 && idle > 0);
  CHECK(fewer <= met / 50);
  CHECK(admission > 0);
}

TEST(zh_overlap_answers) {
  // Whole solves with the switch on, of models whose cut loop makes such cuts: the enumerated optimum within the gap asked
  // for, never better, in both senses, with and without a node limit, a presolve and a stop in the middle.
  SwitchOverride restore;
  set_zh_overlap(1);
  std::mt19937 rng(21);
  ZhOverlapCounts sum;  // of the solves
  int models = 0, maxima = 0, solves = 0, wrong = 0;
  for (int t = 0; t < milp_test::sanitized_count(3000, 5); ++t) {
    const Model m = near_rows(rng, t % 4 == 0, true).m;
    const long long fresh = zh_overlap_counts().fresh;
    loop_cuts(problem(m), true, 1);
    if (zh_overlap_counts().fresh == fresh) continue;
    const double sense = m.sense == ObjSense::Maximize ? -1.0 : 1.0;
    Model least = m;  // the enumeration minimizes
    least.sense = ObjSense::Minimize;
    for (double& c : least.obj) c *= sense;
    const milp_test::ExactOptimum best = milp_test::ExactEnumeration(least).run();
    if (!best.why.empty()) continue;
    ++models, maxima += sense < 0.0;
    for (int run = 0; run < 24; ++run) {
      const double gap = std::array<double, 4>{0.0, 1e-6, 0.01, 0.1}[static_cast<size_t>(run % 4)];
      const long long nodes = std::array<long long, 3>{-1, 0, 1}[static_cast<size_t>(run / 4 % 3)];
      SolverParams sp;
      sp.verbosity = 0, sp.threads = 1, sp.deterministic = true, sp.time_limit = 60.0;
      sp.mip_rel_gap = gap, sp.node_limit = nodes, sp.seed = t, sp.presolve = run >= 12 && run % 4 != 0;
      set_zh_overlap_stop(run >= 12 && run % 4 == 0 ? run / 4 - 3 : -1);
      const ZhOverlapCounts c0 = zh_overlap_counts();
      const SolveResult r = solve(m, sp);
      const ZhOverlapCounts c1 = zh_overlap_counts();
      set_zh_overlap_stop(-1);
      sum.loops += c1.loops - c0.loops, sum.rebuilt += c1.rebuilt - c0.rebuilt, sum.stopped += c1.stopped - c0.stopped;
      sum.selected += c1.selected - c0.selected, sum.binding += c1.binding - c0.binding;
      ++solves;
      const double opt = best.high, tol = is_finite(opt) ? 1e-6 * std::max(1.0, std::abs(opt)) : 0.0;
      bool ok = true;
      if (!is_finite(best.high)) {
        ok = r.x.empty();
      } else {
        const double lower = sense * r.bound;  // a bound on the optimum in every status
        ok = r.status != Status::Infeasible && !(lower > opt + tol);
        if (!r.x.empty()) ok = ok && sense * r.objective >= opt - tol;
        if (r.status == Status::Optimal) ok = ok && sense * r.objective <= opt + gap * std::max(1.0, std::abs(r.objective)) + tol;
      }
      if (!ok) {
        ++wrong;
        std::printf("   model %d, gap %g, node limit %lld: %s %.17g (bound %.17g), optimum %.17g\n", t, gap, nodes,
                    to_string(r.status), r.objective, r.bound, sense * opt);
      }
    }
  }
  std::printf("  zero-half overlap: %d models (%d maxima), %d solves; %lld loops, %lld sums rebuilt, %lld selected, "
              "%lld binding, %lld stopped\n",
              models, maxima, solves, sum.loops, sum.rebuilt, sum.selected, sum.binding, sum.stopped);
  CHECK_EQ(wrong, 0);
  CHECK(maxima > 0 && maxima < models);
  CHECK(sum.selected > 0);
  CHECK(sum.stopped > 0);
}
