// T-1068: MILP_MIR_RETRY (cuts/mir.cpp; off by default), the c-MIR paths that ended at a continuous column without a row
// to eliminate it, taken up again through another column.
//  - The mechanism on problems by hand: the cut it is for, one that no path without the switch finds, and no cut where
//    the blocked column has no bound to take it at. A cut of the wrong problem (the blocked column left out) is refused.
//  - Every cut holds at every feasible point of random small problems: each integer assignment, and for it every vertex
//    of the continuous part, in exact arithmetic. The problems have ranged rows, columns that cancel up to a residue,
//    multipliers from 1e-7 to 1e7 and infinite bounds.
//  - The other cuts, their order and their work are those without the switch, at any thread count; a stop at any point
//    leaves a prefix of its cuts.
//  - solve() finds the enumerated optimum: both senses, gaps from 0 to 10%, node limits, stops, an interrupt.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/model.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ExactSum;

namespace {

int iters(int base) {
#ifdef _MSC_VER
#pragma warning(suppress : 4996)
#endif
  const char* v = std::getenv("MILP_TEST_SCALE");
  return v ? base * std::max(1, std::atoi(v)) : base;
}

struct SwitchOverride {
  ~SwitchOverride() { set_mir_retry(-1), set_mir_retry_stop(-1), set_mir_retry_percent(-1); }
};

bool of_retry(const Cut& c) { return std::strcmp(c.origin, kMirRetryOrigin) == 0; }

// ---------------------------------------------------------------------------------------------------------------------
// The exact check.

// A small problem by its columns and rows (dense), the continuous columns first.
struct Small {
  struct Row {
    std::vector<double> a;
    double lo, hi;
  };
  size_t d = 0;  // continuous columns
  std::vector<double> lb, ub;
  std::vector<Row> rows;
};

// Adds f v s to sum, v an integer (error-free: by v's binary digits).
void add_times(ExactSum& sum, const ExactSum& s, double f, double v) {
  long long k = static_cast<long long>(std::abs(v));
  for (double p = v < 0.0 ? -1.0 : 1.0; k != 0; k >>= 1, p *= 2.0) {
    if (k & 1) sum.add(s, f * p);
  }
}

// The feasible points that decide whether a linear inequality holds: for every integer assignment every vertex of the
// continuous part, its coordinates num[k] / den with den > 0. An infinite bound is replaced by +-box, which makes the
// part bounded, so the largest violation is at one of them.
struct Vertices {
  struct Point {
    std::vector<double> ints;
    std::vector<ExactSum> num;
    ExactSum den;
  };
  std::vector<Point> points;
};

// The determinant of the rows `rows` (bit mask) over the columns from k on, cofactor `skip` left out (d: none).
ExactSum determinant(const std::vector<const double*>& g, unsigned rows, size_t k, size_t skip, size_t d) {
  ExactSum s;
  if (k == skip) ++k;
  if (k >= d) {
    s.add(1.0);
    return s;
  }
  double sign = 1.0;
  for (size_t r = 0; r < g.size(); ++r) {
    if ((rows >> r & 1) == 0) continue;
    if (g[r][k] != 0.0) s.add(determinant(g, rows & ~(1u << r), k + 1, skip, d), sign * g[r][k]);
    sign = -sign;
  }
  return s;
}

Vertices vertices_of(const Small& p, double box) {
  // g x + (row's integer part) <= side, as sg (row) <= sg side.
  struct Side {
    std::vector<double> g;
    double side;
    const Small::Row* row;  // null: a bound
    double sg;
  };
  const size_t d = p.d, n = p.lb.size();
  std::vector<Side> sides;
  for (size_t j = 0; j < d; ++j) {
    for (const double sg : {-1.0, 1.0}) {
      std::vector<double> g(d, 0.0);
      g[j] = sg;
      const double b = sg < 0.0 ? p.lb[j] : p.ub[j];
      sides.push_back({g, is_finite(b) ? sg * b : box, nullptr, sg});
    }
  }
  for (const Small::Row& r : p.rows) {
    for (const double sg : {-1.0, 1.0}) {
      const double b = sg < 0.0 ? r.lo : r.hi;
      if (!is_finite(b)) continue;
      std::vector<double> g(d);
      for (size_t j = 0; j < d; ++j) g[j] = sg * r.a[j];
      sides.push_back({g, sg * b, &r, sg});
    }
  }
  Vertices out;
  std::vector<double> v(p.lb.begin() + static_cast<std::ptrdiff_t>(d), p.lb.end());
  std::vector<size_t> pick(d);
  // side q's right part times s, into sum with the factor f.
  auto add_side = [&](ExactSum& sum, const Side& q, const ExactSum& s, double f) {
    sum.add(s, f * q.side);
    for (size_t j = d; q.row && j < n; ++j) {
      if (q.row->a[j] != 0.0 && v[j - d] != 0.0) add_times(sum, s, -f * q.sg * q.row->a[j], v[j - d]);
    }
  };
  auto visit = [&] {
    std::vector<const double*> g(d);
    for (size_t r = 0; r < d; ++r) g[r] = sides[pick[r]].g.data();
    ExactSum den = determinant(g, (1u << d) - 1, 0, d, d);
    const double s = den.sign();
    if (s == 0.0) return;
    if (s < 0.0) {
      ExactSum t;
      t.add(den, -1.0);
      den = t;
    }
    std::vector<ExactSum> num(d);
    for (size_t k = 0; k < d; ++k) {
      for (size_t r = 0; r < d; ++r) {
        const ExactSum c = determinant(g, ((1u << d) - 1) & ~(1u << r), 0, k, d);
        if (c.sign() != 0) add_side(num[k], sides[pick[r]], c, (r + k) % 2 ? -s : s);
      }
    }
    // In doubles first: a side missed by far more than any rounding.
    std::vector<double> x(d);
    for (size_t k = 0; k < d; ++k) x[k] = num[k].value() / den.value();
    for (const Side& q : sides) {
      double act = -q.side, mag = std::abs(q.side);
      for (size_t k = 0; k < d; ++k) act += q.g[k] * x[k], mag += std::abs(q.g[k] * x[k]);
      for (size_t j = d; q.row && j < n; ++j) {
        const double t = q.sg * q.row->a[j] * v[j - d];
        act += t, mag += std::abs(t);
      }
      if (act > 1e-6 * mag) return;
    }
    for (size_t i = 0; i < sides.size(); ++i) {
      if (std::find(pick.begin(), pick.end(), i) != pick.end()) continue;
      ExactSum over;
      for (size_t k = 0; k < d; ++k) {
        if (sides[i].g[k] != 0.0) over.add(num[k], sides[i].g[k]);
      }
      add_side(over, sides[i], den, -1.0);
      if (over.sign() > 0) return;
    }
    out.points.push_back({v, std::move(num), std::move(den)});
  };
  for (;;) {
    // Every choice of d sides.
    for (size_t r = 0; r < d; ++r) pick[r] = r;
    for (bool more = sides.size() >= d; more;) {
      visit();
      size_t r = d;
      while (r > 0 && pick[r - 1] == sides.size() - d + r - 1) --r;
      more = r > 0;
      if (more) {
        ++pick[r - 1];
        for (size_t t = r; t < d; ++t) pick[t] = pick[t - 1] + 1;
      }
    }
    size_t j = v.size();
    while (j > 0 && v[j - 1] == p.ub[d + j - 1]) --j;
    if (j == 0) return out;
    v[j - 1] += 1.0;
    for (size_t t = j; t < v.size(); ++t) v[t] = p.lb[d + t];
  }
}

// The largest violation of the cut (its columns shifted by `base`) over the points; *cut_off: some violation is
// positive, decided exactly. -kInf without points.
double worst_violation(const Vertices& pts, const Small& p, const Cut& c, Index base, bool* cut_off) {
  double worst = -kInf;
  *cut_off = false;
  for (const Vertices::Point& t : pts.points) {
    ExactSum over;
    over.add(t.den, -c.rhs);
    for (size_t k = 0; k < c.idx.size(); ++k) {
      const size_t j = static_cast<size_t>(c.idx[k] - base);
      if (j < p.d) over.add(t.num[j], c.val[k]);
      else add_times(over, t.den, c.val[k], t.ints[j - p.d]);
    }
    *cut_off = *cut_off || over.sign() > 0;
    worst = std::max(worst, over.value() / t.den.value());
  }
  return worst;
}

// ---------------------------------------------------------------------------------------------------------------------
// The separator on a small problem.

// The small problem with other rows beside it, on binaries of their own, which give the call's paths work: the replay
// may take a part of it only. `first`: the small problem's columns and rows stand before those.
struct Padded {
  MipProblem p;
  Index col0 = 0;           // its first column
  std::vector<double> xs;   // the point: the structurals, then the logicals
};

Padded padded(const Small& s, const std::vector<double>& x, bool first, int pad_rows = 60) {
  std::mt19937 rng(7);
  const Index n = static_cast<Index>(s.lb.size()), pads = 40;
  ModelBuilder b;
  auto small_cols = [&] {
    for (Index j = 0; j < n; ++j) {
      const bool integral = static_cast<size_t>(j) >= s.d;
      b.add_col("x", 0.0, s.lb[static_cast<size_t>(j)], s.ub[static_cast<size_t>(j)],
                integral ? VarType::Integer : VarType::Continuous);
    }
  };
  auto small_rows = [&](Index base) {
    for (const Small::Row& r : s.rows) {
      const Index i = b.add_row("r", r.lo, r.hi);
      for (Index j = 0; j < n; ++j) {
        if (r.a[static_cast<size_t>(j)] != 0.0) b.add_coef(i, base + j, r.a[static_cast<size_t>(j)]);
      }
    }
  };
  Padded out;
  out.col0 = first ? 0 : pads;
  if (first) small_cols(), small_rows(0);
  std::vector<double> px;
  for (Index j = 0; j < pads; ++j) {
    b.add_col("p", 0.0, 0.0, 1.0, VarType::Binary);
    px.push_back(0.25 * static_cast<double>(1 + rng() % 3));
  }
  for (int i = 0; i < pad_rows; ++i) {
    const Index r = b.add_row("q", -kInf, 0.0);
    double act = 0.0;
    for (int k = 0; k < 14; ++k) {
      const Index j = static_cast<Index>((static_cast<unsigned>(i) * 7u + static_cast<unsigned>(k) * 3u) % 40u);
      const double a = static_cast<double>(2 + rng() % 9);
      b.add_coef(r, first ? n + j : j, a);
      act += a * px[static_cast<size_t>(j)];
    }
    b.model().row_ub.back() = act;
  }
  if (!first) small_cols(), small_rows(pads);
  CHECK(MipProblem::from_model(b.build(), &out.p));
  out.xs = first ? x : px;
  out.xs.insert(out.xs.end(), (first ? px : x).begin(), (first ? px : x).end());
  std::vector<double> act(static_cast<size_t>(out.p.num_rows()), 0.0);
  for (Index j = 0; j < out.p.num_cols(); ++j) {
    for (Index k = out.p.A.begin(j); k < out.p.A.end(j); ++k) {
      act[static_cast<size_t>(out.p.A.index[k])] += out.p.A.value[k] * out.xs[static_cast<size_t>(j)];
    }
  }
  for (const double a : act) out.xs.push_back(-a);
  return out;
}

struct Made {
  std::vector<Cut> own, retry;  // the cuts of the call's own work, the retried paths'
  long long own_work = 0, extra_work = 0;
  bool in_order = true;  // the retried paths' cuts come last
};

struct Caller {
  const Padded& in;
  DualSimplex lp;
  CutData data;
  explicit Caller(const Padded& p, bool derived_bounds) : in(p) {
    lp.load(p.p.A, p.p.cost, p.p.col_lb, p.p.col_ub, p.p.row_lb, p.p.row_ub);
    data.implied_vbs = data.probe_vbs = derived_bounds;
    data.build(p.p);
  }
  Made run(bool retry, int threads = 1, const char* par = nullptr) {
    const milp_test::ScopedEnv env("MILP_MIR_PAR", par);
    const std::unique_ptr<Separator> sep = make_mir_separator();
    SepaContext ctx{in.p, lp, in.xs.data(), in.p.num_rows(), data, 2};
    ctx.threads = threads;
    ctx.mir_retry = retry;
    std::vector<Cut> cuts;
    sep->separate(ctx, cuts);
    Made m;
    m.extra_work = sep->extra_work();
    m.own_work = sep->work() - m.extra_work;
    for (Cut& c : cuts) {
      if (!of_retry(c)) m.in_order = m.in_order && m.retry.empty();
      (of_retry(c) ? m.retry : m.own).push_back(std::move(c));
    }
    return m;
  }
};

bool same_cuts(const std::vector<Cut>& a, const std::vector<Cut>& b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const Cut& c, const Cut& o) {
    return c.idx == o.idx && c.val == o.val && c.rhs == o.rhs && c.tol == o.tol && std::strcmp(c.origin, o.origin) == 0;
  });
}

// Whether some cut says at least -(x_i + x_j) <= -2 in the small problem's columns i and j (and has no others).
bool has_pair_cut(const std::vector<Cut>& cuts, const Padded& p, Index i, Index j) {
  return std::any_of(cuts.begin(), cuts.end(), [&](Cut c) {
    if (!clean_cut(c, p.p.col_lb, p.p.col_ub, 1 << 30) || c.idx.size() != 2) return false;
    if (c.idx[0] != p.col0 + i || c.idx[1] != p.col0 + j || !(c.val[0] < 0.0) || !(c.val[1] < 0.0)) return false;
    // x_i, x_j in [0, 1]: a cut that only (1, 1) meets.
    return std::max(c.val[0], c.val[1]) > c.rhs + 1e-9 && c.val[0] + c.val[1] <= c.rhs + 1e-9;
  });
}

// 0.001 x + y + 2 b >= 2.2, y <= z + w, z + w <= 2 d over x, y, z, w | b, d: x has no other row and is farthest from
// its bounds. At x <= 100 and through both rows 2 b + 2 d >= 2.1, so b + d >= 2.
Small by_hand(double x_ub) {
  Small s;
  s.d = 4;
  s.lb = {0, 0, 0, 0, 0, 0};
  s.ub = {x_ub, 100, 100, 100, 1, 1};
  s.rows = {{{0.001, 1, 0, 0, 2, 0}, 2.2, kInf}, {{0, 1, -1, -1, 0, 0}, -kInf, 0.0}, {{0, 0, 1, 1, 0, -2}, -kInf, 0.0}};
  return s;
}
// Points where all three rows are tight. x halfway between its bounds: c-MIR takes the lower one at equal distances, so
// its cut keeps x (2 b + 2 d + 0.01 x >= 4, weaker than b + d >= 2). Nearer to the upper one: b + d >= 2.
const std::vector<double> kHalfway = {50, 1.15, 0.50, 0.65, 0.50, 0.575};
const std::vector<double> kByHandPoint = {51, 1.149, 0.50, 0.649, 0.50, 0.5745};

}  // namespace

// The cut that the switch is for. With the other end of the chain blocked as well (a column v of its own in the last
// row) no path without the switch finds it.
TEST(mir_retry_by_hand) {
  const Small s = by_hand(100.0);
  const Vertices pts = vertices_of(s, 0x1p13);
  CHECK(!pts.points.empty());
  Small two = s;  // z + w <= 2 d + 0.001 v, v <= 40: 2 b + 2 d >= 2.06
  two.d = 5;
  two.lb.insert(two.lb.begin() + 4, 0.0), two.ub.insert(two.ub.begin() + 4, 40.0);
  for (Small::Row& r : two.rows) r.a.insert(r.a.begin() + 4, 0.0);
  two.rows[2].a[4] = -0.001;
  std::vector<double> x2 = kByHandPoint;
  x2.insert(x2.begin() + 4, 21.0);
  x2.back() = 0.564;
  for (const bool first : {true, false}) {
    for (const bool halfway : {false, true}) {
      const Padded p = padded(s, halfway ? kHalfway : kByHandPoint, first);
      Caller call(p, false);
      const MirRetryCounts c0 = mir_retry_counts();
      const Made off = call.run(false), on = call.run(true);
      const MirRetryCounts c = mir_retry_counts() - c0;
      CHECK(off.retry.empty() && off.extra_work == 0);
      CHECK(same_cuts(off.own, on.own) && off.own_work == on.own_work && on.in_order);
      CHECK_EQ(c.calls, 1);
      CHECK(c.blocked >= 1 && c.second >= 1 && c.joins >= 2 && c.cuts == static_cast<long long>(on.retry.size()));
      CHECK(c.work == on.extra_work && c.path_work > 0 && c.work <= c.path_work / 20 + 200);
      CHECK(!on.retry.empty());
      CHECK(has_pair_cut(on.retry, p, 4, 5) == !halfway);
      for (Cut k : on.retry) {
        CHECK(k.activity(p.xs.data()) > k.rhs + 0.5);
        if (!clean_cut(k, p.p.col_lb, p.p.col_ub, 1 << 30)) continue;
        bool cut_off = false;
        CHECK(worst_violation(pts, s, k, p.col0, &cut_off) <= 0.0);
        CHECK(!cut_off);
      }
    }
    const Padded q = padded(two, x2, first);
    Caller call2(q, false);
    CHECK(!has_pair_cut(call2.run(false).own, q, 5, 6));
    CHECK(has_pair_cut(call2.run(true).retry, q, 5, 6));
  }
}

// x without an upper bound: b + d >= 2 is wrong (x = 2200 alone meets the row), and the switch does not make it. The
// separator on the problem with x left out (the mutant) does, and the exact check refuses that cut.
TEST(mir_retry_blocked_column_kept) {
  const Small open = by_hand(kInf);
  Small mutant = open;
  mutant.rows[0].a[0] = 0.0;
  const Vertices pts = vertices_of(open, 0x1p13);
  for (const bool first : {true, false}) {
    const Padded p = padded(open, kByHandPoint, first), m = padded(mutant, kByHandPoint, first);
    CHECK(!has_pair_cut(Caller(p, false).run(true).retry, p, 4, 5));
    const Made wrong = Caller(m, false).run(true);
    std::vector<Cut> all = wrong.own;
    all.insert(all.end(), wrong.retry.begin(), wrong.retry.end());
    CHECK(has_pair_cut(all, m, 4, 5));
    int refused = 0;
    for (Cut k : all) {
      if (!has_pair_cut({k}, m, 4, 5) || !clean_cut(k, m.p.col_lb, m.p.col_ub, 1 << 30)) continue;
      bool cut_off = false;
      refused += worst_violation(pts, open, k, m.col0, &cut_off) > 0.5 && cut_off;
    }
    CHECK(refused > 0);
  }
}

namespace {

struct Instance {
  Small s;
  std::vector<double> x;
  bool infinite = false;
};

// Chains start row - row - row through y and z, with a column x (and maybe others) that only the start row or a loose row
// has and that is farthest from its bounds. The point is made first, the rows' sides from it.
Instance make_instance(std::mt19937& rng) {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  auto pick = [&](std::initializer_list<double> v) { return v.begin()[rng() % v.size()]; };
  Instance out;
  Small& s = out.s;
  s.d = rng() % 3 == 0 ? 2 : 3;
  const size_t nb = 2 + rng() % 3, n = s.d + nb, d = s.d;
  const int data = static_cast<int>(rng() % 4);  // 0: small integers, 1: decimals, 2: thirds, 3: residues
  auto coef = [&] {
    if (data == 0) return pick({1, 1, 2, 3, 0.5});
    if (data == 1) return pick({0.1, 0.3, 0.7, 1.1, 2.9, 1.0});
    if (data == 2) return pick({1.0 / 3.0, 2.0 / 3.0, 1.0 / 7.0, 5.0 / 3.0});
    return pick({1, 2, 3}) * (1.0 + pick({0x1p-52, -0x1p-52, 0x1p-45, -0x1p-40, 0x1p-33, 1e-9}));
  };
  s.lb.assign(n, 0.0), s.ub.assign(n, 1.0);
  out.x.assign(n, 0.0);
  s.ub[0] = pick({100, 50, 1000});
  out.x[0] = s.ub[0] * (0.25 + 0.5 * U(rng));
  for (size_t j = 1; j < d; ++j) s.ub[j] = pick({20, 40, 100});
  for (size_t j = d; j < n; ++j) {
    if (rng() % 6 == 0) s.ub[j] = 2.0;
    out.x[j] = s.ub[j] * (rng() % 5 == 0 ? static_cast<double>(rng() % 2) : 0.1 + 0.8 * U(rng));
  }
  auto fresh = [&] { return Small::Row{std::vector<double>(n, 0.0), -kInf, kInf}; };
  auto any_int = [&] { return d + rng() % nb; };
  // The last row bounds the last chain column by integers, the one before it y by z and an integer.
  std::vector<Small::Row> chain;
  const size_t last = d - 1;
  {
    Small::Row r = fresh();
    r.a[last] = coef();
    r.a[any_int()] = -coef() * pick({2, 3, 5});
    if (rng() % 3 == 0) r.a[any_int()] -= coef();
    double act = 0.0;
    for (size_t j = d; j < n; ++j) act -= r.a[j] * out.x[j];
    out.x[last] = std::max(0.0, act) / r.a[last];
    r.hi = 0.0;
    chain.push_back(r);
  }
  if (d == 3) {
    Small::Row r = fresh();
    r.a[1] = coef(), r.a[2] = -coef();
    if (rng() % 2) r.a[any_int()] = -coef() * pick({1, 2, 4});
    double act = 0.0;
    for (size_t j = 2; j < n; ++j) act -= r.a[j] * out.x[j];
    out.x[1] = std::max(0.0, act) / r.a[1];
    r.hi = 0.0;
    chain.push_back(r);
  }
  {
    Small::Row r = fresh();
    r.a[0] = -pick({1e-3, 1e-2, 3e-3, 1e-5, 1e-7});
    r.a[1] = -coef();
    if (d == 3 && rng() % 3 == 0) r.a[2] = pick({-1, 1}) * coef();  // cancels, or nearly, with the row before
    for (size_t k = 1 + rng() % 2; k > 0; --k) r.a[any_int()] = -coef() * pick({1, 2, 3});
    double act = 0.0;
    for (size_t j = 0; j < n; ++j) act += r.a[j] * out.x[j];
    r.hi = act + (rng() % 6 == 0 ? 0.01 * U(rng) : 0.0);
    chain.push_back(r);
  }
  s.rows = std::move(chain);
  if (rng() % 2) {  // one more row through a chain column: tight or not, with x or not
    Small::Row r = fresh();
    r.a[1 + rng() % (d - 1)] = pick({-1, 1}) * coef();
    if (rng() % 3 == 0) r.a[0] = pick({-1, 1}) * 1e-2;
    r.a[any_int()] = pick({-1, 1}) * coef();
    double act = 0.0;
    for (size_t j = 0; j < n; ++j) act += r.a[j] * out.x[j];
    r.hi = act + (rng() % 2 ? 0.0 : 0.5 + U(rng));
    s.rows.push_back(r);
  }
  for (Small::Row& r : s.rows) {
    if (rng() % 4 == 0) r.lo = r.hi - pick({0.5, 3, 20});                             // ranged
    const double f = rng() % 3 ? 1.0 : pick({1e-5, 1e-7, 1e4, 1e7, 0.1, 1.0 / 3.0});  // multipliers far from 1
    for (double& a : r.a) a *= f;
    r.lo *= f, r.hi *= f;
    if (rng() % 2) {
      for (double& a : r.a) a = -a;
      std::swap(r.lo, r.hi), r.lo = -r.lo, r.hi = -r.hi;
    }
  }
  // Mirrored columns (x -> ub - x), then infinite bounds.
  for (size_t j = 0; j < d; ++j) {
    if (rng() % 3) continue;
    for (Small::Row& r : s.rows) {
      const double t = r.a[j] * s.ub[j];
      r.a[j] = -r.a[j], r.lo -= t, r.hi -= t;
    }
    out.x[j] = s.ub[j] - out.x[j];
  }
  for (size_t j = 0; j < d; ++j) {
    const unsigned k = rng() % 8;
    if (k == 0 || k == 2) s.lb[j] = -kInf, out.infinite = true;
    if (k == 1 || k == 2) s.ub[j] = kInf, out.infinite = true;
  }
  // The order of the columns within the continuous and the integer ones, and that of the rows.
  std::shuffle(s.rows.begin(), s.rows.end(), rng);
  for (const auto& [from, to] : {std::pair<size_t, size_t>{0, d}, {d, n}}) {
    std::vector<size_t> order;
    for (size_t j = from; j < to; ++j) order.push_back(j);
    std::shuffle(order.begin(), order.end(), rng);
    auto permute = [&](std::vector<double>& v) {
      const std::vector<double> old = v;
      for (size_t k = 0; k < order.size(); ++k) v[from + k] = old[order[k]];
    };
    permute(s.lb), permute(s.ub), permute(out.x);
    for (Small::Row& r : s.rows) permute(r.a);
  }
  return out;
}

}  // namespace

TEST(mir_retry_cuts_exact) {
  std::mt19937 rng(1068);
  int with_cut = 0, cuts = 0, checked = 0, invalid = 0, far = 0, infinite = 0, empty = 0, differ = 0;
  int tightened = 0, caught = 0, dropped_x = 0;
  const MirRetryCounts c0 = mir_retry_counts();
  const int count = iters(milp_test::sanitized_count(3000, 15));
  for (int t = 0; t < count; ++t) {
    const Instance f = make_instance(rng);
    const Padded p = padded(f.s, f.x, t % 2 == 0);
    Caller call(p, t % 3 == 0);
    const char* par = t % 5 == 4 ? "1" : nullptr;
    const Made off = call.run(false, 1, par), on = call.run(true, 1, par);
    bool same = same_cuts(off.own, on.own) && off.own_work == on.own_work && on.in_order && off.retry.empty();
    if (t % 4 == 0 || !on.retry.empty()) {
      for (const int threads : {2, 4}) {
        const Made m = call.run(true, threads, par);
        same = same && same_cuts(m.own, on.own) && same_cuts(m.retry, on.retry) && m.own_work == on.own_work &&
               m.extra_work == on.extra_work && m.in_order;
      }
    }
    if (!same && ++differ <= 5) std::fprintf(stderr, "  problem %d: the cuts or the work differ\n", t);
    if (on.retry.empty()) continue;
    ++with_cut, infinite += f.infinite;
    const Vertices pts = vertices_of(f.s, 0x1p13);
    if (pts.points.empty()) {
      ++empty;
      continue;
    }
    const Vertices out = f.infinite ? vertices_of(f.s, 0x1p40) : Vertices{};
    for (Cut c : on.retry) {
      ++cuts;
      if (!clean_cut(c, p.p.col_lb, p.p.col_ub, 1 << 30)) continue;
      CHECK(std::all_of(c.idx.begin(), c.idx.end(), [&](Index j) {
        return j >= p.col0 && j < p.col0 + static_cast<Index>(f.s.lb.size());
      }));
      ++checked;
      bool cut_off = false;
      const double v = worst_violation(pts, f.s, c, p.col0, &cut_off);
      if ((cut_off || v > 0.0) && ++invalid <= 5) std::fprintf(stderr, "  problem %d: a point cut off by %g\n", t, v);
      // Far out the cut's own coefficients, rounded, may miss a point by their rounding times its distance.
      if (f.infinite && worst_violation(out, f.s, c, p.col0, &cut_off) > 0x1p40 * 1e-14 && ++far <= 5) {
        std::fprintf(stderr, "  problem %d: a far point cut off\n", t);
      }
      // Controls: the side moved past the point nearest to the cut, and a continuous term left out (invalid or not).
      Cut w = c;
      w.rhs += v - 1e-9;
      ++tightened;
      worst_violation(pts, f.s, w, p.col0, &cut_off);
      caught += cut_off;
      for (size_t k = 0; k < c.idx.size(); ++k) {
        if (static_cast<size_t>(c.idx[k] - p.col0) >= f.s.d) continue;
        w = c;
        w.idx.erase(w.idx.begin() + static_cast<std::ptrdiff_t>(k));
        w.val.erase(w.val.begin() + static_cast<std::ptrdiff_t>(k));
        worst_violation(pts, f.s, w, p.col0, &cut_off);
        dropped_x += cut_off;
      }
    }
  }
  const MirRetryCounts c = mir_retry_counts() - c0;
  std::printf("  retried paths: %d problems, %d with a cut (%d with infinite bounds, %d without a feasible point), %d "
              "cuts, %d checked, %d invalid, %d far out; %d calls differ\n  controls: %d of %d sides moved in refused, "
              "%d cuts without a term refused\n  %lld blocked, %lld with a second column, %lld taken up, %lld rows "
              "(%lld long), dropped %lld open, %lld weak, %lld late, %lld budget stops\n",
              count, with_cut, infinite, empty, cuts, checked, invalid, far, differ, caught, tightened, dropped_x,
              c.blocked, c.second, c.replayed, c.joins, c.joins_long, c.open, c.weak, c.late, c.budget_stops);
  CHECK_EQ(invalid, 0);
  CHECK_EQ(far, 0);
  CHECK_EQ(differ, 0);
  CHECK_EQ(caught, tightened);
  CHECK(checked > milp_test::sanitized_count(200, 30));
  CHECK(infinite > milp_test::sanitized_count(40, 40));
  CHECK(dropped_x > milp_test::sanitized_count(20, 20));
  CHECK(c.joins_long > 0);
}

// A stop at any look at the flags: the cuts made so far, the call's own cuts whole. An interrupt from the start: none.
TEST(mir_retry_stops) {
  SwitchOverride restore;
  std::mt19937 rng(77);
  int with_cut = 0, bad = 0, partial = 0;
  const MirRetryCounts c0 = mir_retry_counts();
  for (int t = 0; t < iters(milp_test::sanitized_count(400, 10)); ++t) {
    // Two problems side by side in one call: more than one cut.
    const Instance f = make_instance(rng);
    const Padded p = padded(f.s, f.x, true);
    Caller call(p, false);
    set_mir_retry_stop(-1);
    const Made whole = call.run(true);
    if (whole.retry.empty()) continue;
    ++with_cut;
    size_t before = 0;
    bool ok = true;
    for (long long k = 0; k < 60 && before < whole.retry.size(); ++k) {
      set_mir_retry_stop(k);
      const Made m = call.run(true, k % 2 ? 3 : 1);
      ok = ok && same_cuts(m.own, whole.own) && m.own_work == whole.own_work && m.extra_work <= whole.extra_work;
      ok = ok && m.retry.size() >= before && m.retry.size() <= whole.retry.size() &&
           same_cuts(m.retry, {whole.retry.begin(), whole.retry.begin() + static_cast<std::ptrdiff_t>(m.retry.size())});
      partial += m.retry.size() < whole.retry.size();
      before = m.retry.size();
    }
    ok = ok && before == whole.retry.size();
    set_mir_retry_stop(-1);
    const std::atomic<bool> flag{true};
    const InterruptScope scope(&flag);
    ok = ok && call.run(true).retry.empty();
    if (!ok && ++bad <= 5) std::fprintf(stderr, "  problem %d: a stopped call's cuts are no prefix\n", t);
  }
  const MirRetryCounts c = mir_retry_counts() - c0;
  std::printf("  stops: %d problems with a cut, %d stopped calls, %lld cuts dropped by a stop while they were made; %d "
              "wrong\n",
              with_cut, partial, c.late, bad);
  CHECK_EQ(bad, 0);
  CHECK(with_cut > milp_test::sanitized_count(20, 20));
  CHECK(c.late > 0);
}

// CutPool::drop_repeats: only cuts of the origin that say no more than another one.
TEST(mir_retry_repeats) {
  const std::vector<double> x = {0.9, 0.9, 0.9};
  ModelBuilder b;
  for (int j = 0; j < 3; ++j) b.add_col("x", 0.0, 0.0, 1.0, VarType::Binary);
  MipProblem p;
  CHECK(MipProblem::from_model(b.build(), &p));
  auto cut = [](std::vector<Index> idx, std::vector<double> val, double rhs, const char* origin) {
    Cut c;
    c.idx = std::move(idx), c.val = std::move(val), c.rhs = rhs, c.origin = origin;
    return c;
  };
  struct Case {
    std::vector<Cut> cuts;
    int dropped, of_other;
    size_t left;
  };
  const char* const R = kMirRetryOrigin;
  const std::vector<Case> cases = {
      {{cut({0, 1}, {1, 1}, 1, "mir"), cut({0, 1}, {2, 2}, 2, R)}, 1, 0, 1},                  // the same, scaled
      {{cut({0, 1}, {1, 1}, 1, "mir"), cut({0, 1}, {1, 1}, 1.2, R)}, 1, 0, 1},                // weaker
      {{cut({0, 1}, {1, 1}, 1, "mir"), cut({0, 1}, {1, 1}, 0.8, R)}, 0, 0, 2},                // stronger
      {{cut({0, 1}, {1, 1}, 1, "mir"), cut({0, 1}, {1, 0.9}, 1, R)}, 0, 0, 2},                // other coefficients
      {{cut({0, 1}, {1, 1}, 1, "mir"), cut({0, 1, 2}, {1, 1, 1}, 2, R)}, 0, 0, 2},            // other columns
      {{cut({0, 1}, {1, 1}, 1, "cagg"), cut({0, 1}, {1, 1}, 1, R)}, 1, 1, 1},                 // the other separator's
      {{cut({0, 1}, {1, 1}, 1, "cagg"), cut({0, 1}, {1, 1}, 1, "mir"), cut({0, 1}, {1, 1}, 1, R)}, 1, 0, 2},
      {{cut({0, 1}, {1, 1}, 1, R), cut({0, 1}, {3, 3}, 3, R)}, 1, 0, 1},                      // two of its own
      {{cut({0, 1}, {1, 1}, 1, "mir"), cut({0, 1}, {1, 1}, 1, "cover")}, 0, 0, 2},            // none of its own
  };
  for (const Case& c : cases) {
    CutPool pool(p, CutPoolOptions());
    size_t held = 0;
    for (Cut k : c.cuts) held += pool.add(std::move(k), x.data());
    if (!CHECK_EQ(held, c.cuts.size())) continue;
    int of_other = -1;
    long long work = 0;
    CHECK_EQ(pool.drop_repeats(R, "cagg", &of_other, &work), c.dropped);
    CHECK_EQ(of_other, c.of_other);
    CHECK_EQ(pool.size(), c.left);
    size_t mine = 0;
    for (const Cut& k : c.cuts) mine += of_retry(k);
    pool.drop_origin(R);
    CHECK_EQ(pool.size(), c.cuts.size() - mine);
  }
}

namespace {

// Fixed-charge chains: demand rows sum_i y_ki + 0.001 x_k + 2 b_k >= D_k, y_ki <= z_ki + w_ki, z_ki + w_ki <= u_ki d_i.
// Once the d_i are fixed the demands are problems of their own, so the optimum takes few small LPs.
struct Planted {
  Model m;
  double optimum = kInf;  // by enumeration, in the model's sense; kInf: infeasible
};

struct Demand {
  struct Arc {
    size_t source;
    double cap, cy, cz, cw;
  };
  double need, x_ub, cx, cb;
  std::vector<Arc> arcs;
};

void add_demand(ModelBuilder& b, const Demand& q, const std::vector<Index>& open, double sg) {
  const Index r = b.add_row("demand", q.need, kInf);
  b.add_coef(r, b.add_col("x", sg * q.cx, 0.0, q.x_ub), 0.001);
  b.add_coef(r, b.add_col("b", sg * q.cb, 0.0, 1.0, VarType::Binary), 2.0);
  for (const Demand::Arc& a : q.arcs) {
    const Index y = b.add_col("y", sg * a.cy, 0.0, 100.0), z = b.add_col("z", sg * a.cz, 0.0, 100.0);
    const Index w = b.add_col("w", sg * a.cw, 0.0, 100.0);
    const Index link = b.add_row("link", -kInf, 0.0), use = b.add_row("use", -kInf, 0.0);
    b.add_coef(r, y, 1.0), b.add_coef(link, y, 1.0), b.add_coef(link, z, -1.0), b.add_coef(link, w, -1.0);
    b.add_coef(use, z, 1.0), b.add_coef(use, w, 1.0), b.add_coef(use, open[a.source], -a.cap);
  }
}

Planted make_planted(std::mt19937& rng) {
  auto range = [&](int lo, int hi) {
    return static_cast<double>(lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)));
  };
  constexpr size_t kSources = 5;
  const bool maximize = rng() % 2;
  const double sg = maximize ? -1.0 : 1.0, offset = range(-50, 50);
  std::vector<double> fixed;
  for (size_t i = 0; i < kSources; ++i) fixed.push_back(range(5, 40));
  std::vector<Demand> demands(8 + rng() % 5);
  for (Demand& q : demands) {
    q.need = range(3, 9) + 0.1 * range(1, 9), q.x_ub = range(1, 4) * 25.0;
    q.cx = 0.001 * range(0, 9), q.cb = range(4, 30);
    for (size_t i = 0; i < kSources; ++i) {
      if (rng() % 3) q.arcs.push_back({i, 0.1 * range(15, 60), 0.1 * range(0, 9), 0.1 * range(0, 9), 0.1 * range(0, 9)});
    }
  }
  auto columns = [&](ModelBuilder& b, bool cost) {
    std::vector<Index> open;
    for (const double c : fixed) open.push_back(b.add_col("d", cost ? sg * c : 0.0, 0.0, 1.0, VarType::Binary));
    return open;
  };
  Planted out;
  ModelBuilder b;
  b.model().sense = maximize ? ObjSense::Maximize : ObjSense::Minimize;
  b.model().obj_offset = offset;
  const std::vector<Index> open = columns(b, true);
  for (const Demand& q : demands) add_demand(b, q, open, sg);
  out.m = b.build();
  // The least cost at each choice of the d_i: each demand alone, at both values of its b.
  std::vector<double> cost(1u << kSources, 0.0);
  for (unsigned a = 0; a < cost.size(); ++a) {
    for (size_t i = 0; i < kSources; ++i) cost[a] += a >> i & 1 ? fixed[i] : 0.0;
  }
  for (const Demand& q : demands) {
    ModelBuilder one;
    add_demand(one, q, columns(one, false), 1.0);
    MipProblem p;
    CHECK(MipProblem::from_model(one.build(), &p));
    std::vector<size_t> ints;
    for (size_t j = 0; j < static_cast<size_t>(p.num_cols()); ++j) {
      if (p.is_int[j]) ints.push_back(j);
    }
    if (!CHECK_EQ(ints.size(), kSources + 1)) return out;
    for (unsigned a = 0; a < cost.size(); ++a) {
      double best = kInf;
      for (const double v : {0.0, 1.0}) {
        std::vector<double> lb = p.col_lb, ub = p.col_ub;
        for (size_t i = 0; i < kSources; ++i) lb[ints[i]] = ub[ints[i]] = a >> i & 1;
        lb[ints[kSources]] = ub[ints[kSources]] = v;
        DualSimplex lp;
        lp.load(p.A, p.cost, lb, ub, p.row_lb, p.row_ub);
        if (lp.solve(LpOptions()) == LpStatus::Optimal) best = std::min(best, lp.objective());
      }
      cost[a] += best;
    }
  }
  const double best = *std::min_element(cost.begin(), cost.end());
  if (is_finite(best)) out.optimum = sg * best + offset;
  return out;
}

// Why r is wrong for a problem with that optimum (kInf: infeasible); empty: it is right.
std::string wrong(const Planted& f, const SolveResult& r, const SolverParams& params, bool stopped) {
  const double sg = f.m.sense == ObjSense::Maximize ? -1.0 : 1.0, tol = 1e-6 * std::max(1.0, std::abs(f.optimum));
  if (!is_finite(f.optimum)) return r.has_solution ? "a solution" : r.status == Status::Optimal ? "OPTIMAL" : "";
  if (r.status == Status::Infeasible || r.status == Status::InfeasibleOrUnbounded) return "INFEASIBLE";
  if (is_finite(r.bound) && sg * (r.bound - f.optimum) > tol) return "the bound";
  if (r.has_solution && (f.m.violation(r.x).max() > 1e-5 || sg * (r.objective - f.optimum) < -tol)) return "the solution";
  if (r.status == Status::Optimal) {
    const double gap = std::max(params.mip_abs_gap, params.mip_rel_gap * std::abs(r.objective));
    if (!r.has_solution || sg * (r.objective - f.optimum) > gap + tol) return "the gap";
  } else if (!stopped && params.node_limit < 0) {
    return "the status";
  }
  return "";
}

}  // namespace

TEST(mir_retry_solve_enumerated) {
  SwitchOverride restore;
  std::mt19937 rng(20261223);
  int solves = 0, bad = 0, with_cut = 0, maximized = 0;
  const MirRetryCounts c0 = mir_retry_counts();
  for (int t = 0; t < iters(milp_test::sanitized_count(300, 6)); ++t) {
    const Planted f = make_planted(rng);
    set_mir_retry_percent(t % 6 == 0 ? -1 : 100);  // at 5% these small models' calls take up few paths
    const MirRetryCounts before = mir_retry_counts();
    auto run = [&](double gap, long long nodes, bool presolve, int threads, long long stop, std::atomic<bool>* interrupt) {
      SolverParams params;
      params.verbosity = 0;
      params.threads = threads;
      params.deterministic = true;
      params.presolve = presolve;
      params.mip_rel_gap = gap, params.mip_abs_gap = gap > 0.0 ? 1e-10 : 0.0;
      params.node_limit = nodes;
      params.interrupt = interrupt;
      set_mir_retry(1), set_mir_retry_stop(stop);
      const SolveResult r = solve(f.m, params);
      ++solves;
      const std::string why = wrong(f, r, params, interrupt != nullptr);
      if (!why.empty() && ++bad <= 5) {
        std::fprintf(stderr, "  model %d (gap %g, nodes %lld, presolve %d, stop %lld): %s; status %s, objective %.10g, "
                     "bound %.10g for %.10g\n",
                     t, gap, nodes, presolve, stop, why.c_str(), to_string(r.status), r.objective, r.bound, f.optimum);
      }
    };
    // One solve of every model; the others where retried paths gave it a cut.
    run(1e-6, -1, false, 1, -1, nullptr);
    if ((mir_retry_counts() - before).pooled == 0) continue;
    ++with_cut;
    maximized += f.m.sense == ObjSense::Maximize;
    for (const double gap : {0.0, 1e-6, 0.01, 0.1}) {
      for (const long long nodes : {0LL, 1LL, -1LL}) {
        for (const bool presolve : {false, true}) run(gap, nodes, presolve, 1, -1, nullptr);
      }
    }
    for (const long long stop : {0LL, 1LL, 2LL, 3LL, 5LL, 9LL}) run(1e-9, -1, stop % 2 == 0, 1, stop, nullptr);
    run(1e-9, -1, false, 4, -1, nullptr);
    std::atomic<bool> flag{true};
    run(1e-9, -1, false, 1, -1, &flag);
  }
  const MirRetryCounts c = mir_retry_counts() - c0;
  std::printf("  solves with retried paths: %d, %d wrong; %lld calls, %lld paths blocked, %lld taken up, %lld cuts; %d "
              "models with a cut in the pool (%d maximized): %lld cuts, %lld repeats, %lld selected, %lld binding, %lld in "
              "the last LP\n",
              solves, bad, c.calls, c.blocked, c.replayed, c.cuts, with_cut, maximized, c.pooled, c.repeats, c.selected,
              c.binding, c.kept);
  CHECK_EQ(bad, 0);
  CHECK(with_cut > milp_test::sanitized_count(5, 40));
  CHECK(c.selected > 0);
}
