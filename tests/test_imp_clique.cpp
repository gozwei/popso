// T-1075: MILP_IMP_CLIQUE (cuts/imp_clique.hpp; off by default): implied bounds of one column combined over binaries of
// which at most one is 1. The key test is validity: for every assignment of the integer columns the cut is held against
// all values of the continuous ones, in exact arithmetic (no tolerance). Three controls leave out one step of the proof
// each (any row taken for a packing row, a complemented literal put back with its sign unchanged, a reduction that the
// row does not give) and must give cuts that cut points off.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/model.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/cuts/imp_clique.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ExactSum;
using milp_test::sanitized_count;
using Terms = std::vector<std::pair<Index, double>>;

namespace {

constexpr ImpCliqueBreak kNone = ImpCliqueBreak::None;

struct Switch {
  explicit Switch(int mode, ImpCliqueBreak brk = kNone) {
    set_imp_clique(mode);
    set_imp_clique_break(brk);
  }
  ~Switch() {
    set_imp_clique(-1);
    set_imp_clique_break(kNone);
    set_imp_clique_interrupt(0);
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

// A model written row by row.
struct Rows {
  ModelBuilder b;
  int rows = 0, cols = 0;
  Index bin() { return b.add_col("y" + std::to_string(cols++), 0.0, 0.0, 1.0, VarType::Binary); }
  Index col(double lb, double ub, bool integer = false) {
    return b.add_col("x" + std::to_string(cols++), 0.0, lb, ub, integer ? VarType::Integer : VarType::Continuous);
  }
  void row(double lb, const Terms& terms, double ub) {
    const Index i = b.add_row("r" + std::to_string(rows++), lb, ub);
    for (const auto& [j, a] : terms) b.add_coef(i, j, a);
  }
  void le(const Terms& terms, double ub) { row(-kInf, terms, ub); }
  MipProblem problem() { return make_problem(b.build()); }
};

// One separation of the implied bound separator at the point x (the columns' values) with the combinations: `all`
// every cut it makes, `mine` those combined.
struct Separation {
  std::vector<Cut> all, mine;
  ImpCliqueCounts n;  // what the call counted
};

Separation separate(const MipProblem& p, std::vector<double> x, int calls = 1) {
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  x.resize(static_cast<size_t>(p.num_cols() + p.num_rows()), 0.0);
  const CutData data;
  SepaContext ctx{p, lp, x.data(), p.num_rows(), data, 2};
  ctx.imp_clique = 2;
  const std::unique_ptr<Separator> sep = make_implied_bound_separator();
  Separation s;
  const ImpCliqueCounts a = imp_clique_counts();
  for (int k = 0; k < calls; ++k) {
    s.all.clear();
    sep->separate(ctx, s.all);
  }
  const ImpCliqueCounts b = imp_clique_counts();
  CHECK(sep->work() >= sep->extra_work() && sep->extra_work() >= 0);
  s.n.calls = b.calls - a.calls, s.n.packings = b.packings - a.packings, s.n.implied = b.implied - a.implied;
  s.n.visits = b.visits - a.visits, s.n.groups = b.groups - a.groups, s.n.violated = b.violated - a.violated;
  s.n.beyond = b.beyond - a.beyond, s.n.refused = b.refused - a.refused, s.n.weak = b.weak - a.weak;
  s.n.made = b.made - a.made, s.n.budget = b.budget - a.budget, s.n.stopped = b.stopped - a.stopped;
  s.n.work = b.work - a.work;
  bool first = true;  // the combined ones come last
  for (const Cut& c : s.all) {
    if (is_imp_clique(c)) s.mine.push_back(c), first = false;
    CHECK(first || is_imp_clique(c));
  }
  CHECK_EQ(s.n.made, static_cast<long long>(s.mine.size()) + (calls - 1) * static_cast<long long>(s.mine.size()));
  return s;
}

double coef(const Cut& c, Index j) {
  for (size_t k = 0; k < c.idx.size(); ++k) {
    if (c.idx[k] == j) return c.val[k];
  }
  return 0.0;
}

// ---- The oracle. A line sum_f a[f] x_f <= b (or < b) over the continuous columns, the integer ones being set.
struct Line {
  std::vector<double> a;
  ExactSum b;
  bool strict = false;
};

// Whether the lines have a common point: one column after the other eliminated (Fourier-Motzkin) without rounding, as
// long as the products of coefficients of two eliminations fit a double (the last one's products are not formed).
bool common_point(std::vector<Line> lines, size_t columns) {
  for (size_t f = columns; f-- > 0;) {
    std::vector<Line> next;
    std::vector<const Line*> up, down;
    for (const Line& l : lines) {
      if (l.a[f] == 0.0) {
        next.push_back(l);
      } else {
        (l.a[f] > 0.0 ? up : down).push_back(&l);
      }
    }
    for (const Line* u : up) {
      for (const Line* d : down) {
        Line l;
        l.a.assign(columns, 0.0);
        for (size_t g = 0; g < f; ++g) l.a[g] = u->a[g] * -d->a[f] + d->a[g] * u->a[f];
        l.b.add(u->b, -d->a[f]);
        l.b.add(d->b, u->a[f]);
        l.strict = u->strict || d->strict;
        next.push_back(std::move(l));
      }
    }
    lines = std::move(next);
  }
  return std::all_of(lines.begin(), lines.end(), [](const Line& l) { return l.b.sign() > 0 || (!l.strict && l.b.sign() == 0); });
}

// Whether the model has a point that violates the cut. wide: the rows with fractional data or continuous columns are
// widened by kCutRowTol, and the cut by what it carries for that (Cut::tol).
bool cuts_off(const MipProblem& p, const Cut& cut, bool wide = false) {
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  const SparseMatrix R = p.A.transpose();
  std::vector<Index> ints, free_of(static_cast<size_t>(p.num_cols()), -1);
  size_t nfree = 0;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) {
      ints.push_back(j);
    } else {
      free_of[static_cast<size_t>(j)] = static_cast<Index>(nfree++);
    }
  }
  std::vector<double> x(static_cast<size_t>(p.num_cols()), 0.0);
  for (Index j : ints) x[static_cast<size_t>(j)] = p.col_lb[j];
  // sign * (sum of the terms) <= side
  auto line = [&](auto&& each, double sign, double side) {
    Line l;
    l.a.assign(nfree, 0.0);
    l.b.add(sign * side);
    each([&](Index j, double a) {
      const Index f = free_of[static_cast<size_t>(j)];
      if (f >= 0) {
        l.a[static_cast<size_t>(f)] += sign * a;
      } else {
        l.b.add(-sign * a, x[static_cast<size_t>(j)]);
      }
    });
    return l;
  };
  for (;;) {
    std::vector<Line> lines;
    bool ok = true;
    for (Index i = 0; i < p.num_rows() && ok; ++i) {
      auto terms = [&](auto&& f) {
        for (Index k = R.begin(i); k < R.end(i); ++k) f(R.index[k], R.value[k]);
      };
      const double give = wide && !cut_row_exact(p, lp, i) ? kCutRowTol : 0.0;
      for (const bool upper : {true, false}) {
        const double side = upper ? p.row_ub[i] : p.row_lb[i];
        if (!is_finite(side)) continue;
        lines.push_back(line(terms, upper ? 1.0 : -1.0, side));
        lines.back().b.add(give);
        // A row on integer columns alone: decided here.
        const Line& l = lines.back();
        if (std::all_of(l.a.begin(), l.a.end(), [](double a) { return a == 0.0; })) {
          ok = ok && l.b.sign() >= 0;
          lines.pop_back();
        }
      }
    }
    if (ok) {
      for (Index j = 0; j < p.num_cols(); ++j) {
        if (free_of[static_cast<size_t>(j)] < 0) continue;
        auto one = [&](auto&& f) { f(j, 1.0); };
        if (is_finite(p.col_ub[j])) lines.push_back(line(one, 1.0, p.col_ub[j]));
        if (is_finite(p.col_lb[j])) lines.push_back(line(one, -1.0, p.col_lb[j]));
      }
      auto entries = [&](auto&& f) {
        for (size_t k = 0; k < cut.idx.size(); ++k) f(cut.idx[k], cut.val[k]);
      };
      lines.push_back(line(entries, -1.0, cut.rhs));  // cut > rhs
      if (wide) lines.back().b.add(-cut.tol);
      lines.back().strict = true;
      if (common_point(std::move(lines), nfree)) return true;
    }
    size_t k = 0;
    for (; k < ints.size(); ++k) {
      double& v = x[static_cast<size_t>(ints[k])];
      if (v < p.col_ub[ints[k]]) {
        v += 1.0;
        break;
      }
      v = p.col_lb[ints[k]];
    }
    if (k == ints.size()) return false;
  }
}

// ---- Models. The specification's: y + z <= side, 0 <= x <= 10, x + 6 y <= 10, x + 4 z <= 10. A set bit of `flip`
// complements y (1) or z (2), mirrors x to [-10, 0] (4), or multiplies the rows by -1 (8).
struct Fixture {
  MipProblem p;
  std::vector<double> x;  // the point (7, .5, .5)
};

Fixture fixture(int flip = 0, double side = 1.0) {
  Rows m;
  const bool fy = flip & 1, fz = flip & 2, fx = flip & 4, neg = flip & 8;
  const double sy = fy ? -1.0 : 1.0, sz = fz ? -1.0 : 1.0, sx = fx ? -1.0 : 1.0;
  const Index x = fx ? m.col(-10.0, 0.0) : m.col(0.0, 10.0), y = m.bin(), z = m.bin();
  auto put = [&](Terms t, double ub) {
    if (neg) {
      for (auto& e : t) e.second = -e.second;
      m.row(-ub, t, kInf);
    } else {
      m.le(t, ub);
    }
  };
  put({{y, sy}, {z, sz}}, side - fy - fz);
  put({{x, sx}, {y, 6.0 * sy}}, 10.0 - (fy ? 6.0 : 0.0));
  put({{x, sx}, {z, 4.0 * sz}}, 10.0 - (fz ? 4.0 : 0.0));
  return {m.problem(), {7.0 * sx, 0.5, 0.5}};
}

struct Style {
  bool scaled = false;   // decimal data over several magnitudes, large offsets, one continuous column
  bool pair = true;      // a second continuous column, also beside the first in a row
  bool near = true;      // coefficients off by 1e-9 (whole solves accept points that miss such a row by that)
};

// Rows over few binaries of which some are packing rows, some nearly (another side, a coefficient of 2, or one off by
// 1e-9), and rows where a literal at 1 takes something from a column that is no binary. Either sense; the objective
// wants what the rows forbid.
Model random_model(Rng& rng, const Style& st) {
  ModelBuilder b;
  const int n = rng.pick(3, 6);
  const bool maximize = rng.pick(0, 1) == 1;
  std::vector<double> want;  // of each binary's value 1
  for (int j = 0; j < n; ++j) {
    want.push_back(rng.pick(1, 12) * (rng.pick(0, 2) ? 1.0 : -1.0));
    b.add_col("y" + std::to_string(j), maximize ? want.back() : -want.back(), 0.0, 1.0, VarType::Binary);
  }
  struct Target {
    Index j;
    double lb, ub, up;  // up: 1: the objective wants it large
    bool continuous;
  };
  std::vector<Target> targets;
  const int conts = st.pair ? rng.pick(1, 2) : 1, ints = rng.pick(0, 2) == 0;
  for (int k = 0; k < conts + ints; ++k) {
    const bool integer = k >= conts;
    const double width = integer ? rng.pick(2, 3) : st.scaled ? 0.7 * rng.pick(1, 300) : rng.pick(4, 20);
    const double base = integer ? rng.pick(-2, 1) : st.scaled ? 0.3 * rng.pick(-1000, 1000) * (rng.pick(0, 1) ? 1.0 : 1e4) : rng.pick(-9, 3);
    const double up = rng.pick(0, 1) ? 1.0 : -1.0;
    const double cost = up * rng.pick(1, 6) * (maximize ? 1.0 : -1.0);
    targets.push_back({b.add_col("x" + std::to_string(k), cost, base, base + width, integer ? VarType::Integer : VarType::Continuous),
                       base, base + width, up, !integer});
  }
  int rows = 0;
  auto put = [&](const Terms& t, double ub, int form) {  // form 0: <=, 1: the same times -1, 2: =
    const std::string name = "r" + std::to_string(rows++);
    const Index i = form == 1 ? b.add_row(name, -ub, kInf) : b.add_row(name, form == 2 ? ub : -kInf, ub);
    for (const auto& [j, a] : t) b.add_coef(i, j, form == 1 ? -a : a);
  };
  std::vector<double> lit(static_cast<size_t>(n));  // 1: the literal is y, -1: 1 - y (one sign per binary, mostly)
  for (int j = 0; j < n; ++j) lit[static_cast<size_t>(j)] = want[static_cast<size_t>(j)] > 0.0 ? 1.0 : -1.0;
  const int packings = rng.pick(1, 3);
  for (int r = 0; r < packings; ++r) {
    Terms t;
    double side = 1.0;
    for (int j = 0; j < n; ++j) {
      if (rng.pick(0, 3) == 0) continue;
      const double s = lit[static_cast<size_t>(j)] * (rng.pick(0, 9) ? 1.0 : -1.0);
      t.emplace_back(j, s);
      side -= s < 0.0;
    }
    if (t.size() < 2) continue;
    const int odd = rng.pick(0, 11);  // no packing row
    if (odd < 2) side += 1.0;
    if (odd == 2) t[0].second *= 2.0;
    if (odd == 3 && st.near) t[0].second *= 1.0 - 1e-9;
    put(t, side, odd < 4 ? rng.pick(0, 1) : rng.pick(0, 5) == 0 ? 2 : rng.pick(0, 1));
  }
  const int links = rng.pick(2, 7);
  for (int r = 0; r < links; ++r) {
    const Target& x = targets[static_cast<size_t>(rng.pick(0, static_cast<int>(targets.size()) - 1))];
    const double width = x.ub - x.lb, dir = rng.pick(0, 5) ? x.up : -x.up;
    const double scale = st.scaled ? std::pow(10.0, rng.pick(-2, 3)) * 0.1 * rng.pick(3, 30) : rng.pick(1, 3);
    Terms t = {{x.j, dir * scale}};
    double side = scale * (dir > 0.0 ? x.ub : -x.lb);  // the largest value of its term
    const int m = rng.pick(1, 2), first = rng.pick(0, n - 1);
    for (int k = 0; k < m; ++k) {
      const int j = (first + k) % n;
      const double s = lit[static_cast<size_t>(j)] * (rng.pick(0, 9) ? 1.0 : -1.0);
      const double takes = st.scaled ? scale * width * 0.01 * rng.pick(5, 100) : rng.pick(1, static_cast<int>(scale * width));
      t.emplace_back(j, s * takes);
      if (s < 0.0) side -= takes;
    }
    side += st.scaled ? 0.0 : rng.pick(0, 2);
    if (st.pair && rng.pick(0, 2) == 0) {  // another column, at its least where the implied bound is read
      const Target& w = targets[static_cast<size_t>(rng.pick(0, static_cast<int>(targets.size()) - 1))];
      if (w.j != x.j) {
        const double a = rng.pick(1, 3) * (rng.pick(0, 1) ? 1.0 : -1.0);
        t.emplace_back(w.j, a);
        side += a > 0.0 ? a * w.lb : a * w.ub;
      }
    }
    put(t, side, rng.pick(0, 3) == 0);
  }
  b.model().sense = maximize ? ObjSense::Maximize : ObjSense::Minimize;
  return b.build();
}

// A point for the separation: any values of the binaries, the other columns near the bound the objective wants.
std::vector<double> random_point(Rng& rng, const MipProblem& p) {
  std::vector<double> x;
  for (Index j = 0; j < p.num_cols(); ++j) {
    const double part = 0.2 * rng.unit();
    if (p.is_int[j] && p.col_ub[j] == 1.0 && p.col_lb[j] == 0.0) {
      x.push_back(rng.unit());
    } else {
      x.push_back(p.cost[j] < 0.0 ? p.col_ub[j] - part * (p.col_ub[j] - p.col_lb[j]) : p.col_lb[j] + part * (p.col_ub[j] - p.col_lb[j]));
    }
  }
  return x;
}

std::vector<Cut> loop_cuts(const MipProblem& p, bool combine, int threads = 1, CutLoopStats* stats = nullptr, int rounds = 10,
                           bool mir = false, bool strict_backoff = false) {  // of calls however cheap, and no cheap rounds
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  CutLoopOptions o;
  o.gomory = o.mir = o.clique = o.mcf = o.zerohalf = o.cover = false;
  o.mir = mir;
  o.imp_clique = combine;
  o.max_rounds = rounds, o.max_rounds_cheap = rounds > 1 ? o.max_rounds_cheap : 0;
  if (strict_backoff) o.backoff_work = 0.0, o.max_rounds_cheap = 0;
  o.stall_rounds = 100;
  o.threads = threads;
  std::vector<Cut> made;
  const CutLoopStats st = cut_loop(p, lp, o, Logger(0), Timer(), kInf, &made);
  if (stats) *stats = st;
  return made;
}

bool same_cuts(const std::vector<Cut>& a, const std::vector<Cut>& b) {
  if (a.size() != b.size()) return false;
  for (size_t k = 0; k < a.size(); ++k) {
    if (a[k].idx != b[k].idx || a[k].val != b[k].val || a[k].rhs != b[k].rhs || std::string(a[k].origin) != b[k].origin) return false;
  }
  return true;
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

}  // namespace

TEST(imp_clique_fixture) {
  const Fixture f = fixture();
  const Separation s = separate(f.p, f.x);
  // The point meets every row, and each implied bound: x <= 10 - 6 y = 7, x <= 10 - 4 z = 8.
  CHECK_EQ(s.all.size(), static_cast<size_t>(1));
  REQUIRE(s.mine.size() == 1);
  const Cut& c = s.mine[0];
  CHECK_NEAR(coef(c, 0), 1.0, 0.0);
  CHECK_NEAR(coef(c, 1), 6.0, 1e-12);
  CHECK_NEAR(coef(c, 2), 4.0, 1e-12);
  CHECK(coef(c, 1) < 6.0 && coef(c, 2) < 4.0);  // rounded down
  CHECK_EQ(c.rhs, 10.0);                        // x <= 10 - 3 - 2 = 5
  CHECK_NEAR(c.activity(f.x.data()) - c.rhs, 2.0, 1e-9);
  CHECK(!cuts_off(f.p, c));
  CHECK_EQ(s.n.packings, 1LL);
  CHECK_EQ(s.n.implied, 2LL);
  CHECK_EQ(s.n.visits, 2LL);
  CHECK_EQ(s.n.groups, 1LL);
  CHECK_EQ(s.n.violated, 1LL);
  CHECK_EQ(s.n.beyond, 1LL);
  CHECK_EQ(s.n.budget + s.n.stopped + s.n.refused + s.n.weak, 0LL);
  CHECK(s.n.work > 0);
  // At x = 5 it holds with equality, and nothing is made.
  CHECK(separate(f.p, {5.0, 0.5, 0.5}).mine.empty());

  // Both binaries at 1 allowed: (4, 1, 1) is a point, so no combination. The control makes it, and the oracle sees it.
  const Fixture g = fixture(0, 2.0);
  const Separation none = separate(g.p, g.x);
  CHECK(none.all.empty());
  CHECK_EQ(none.n.packings, 0LL);
  {
    Switch on(1, ImpCliqueBreak::Exclusive);
    const Separation bad = separate(g.p, g.x);
    REQUIRE(bad.mine.size() == 1);
    const std::vector<double> point = {4.0, 1.0, 1.0};
    CHECK(bad.mine[0].activity(point.data()) > bad.mine[0].rhs + 3.0);
    CHECK(cuts_off(g.p, bad.mine[0]));
  }
  // So it does for a reduction twice too large.
  Switch on(1, ImpCliqueBreak::Endpoint);
  const Separation twice = separate(f.p, f.x);
  REQUIRE(twice.mine.size() == 1);
  CHECK(cuts_off(f.p, twice.mine[0]));
}

TEST(imp_clique_signs) {
  // The fixture with y, z complemented, x mirrored (a lower bound) and the rows as >= rows: the same cut each time.
  int wrong = 0;
  for (int flip = 0; flip < 16; ++flip) {
    const Fixture f = fixture(flip);
    const Separation s = separate(f.p, f.x);
    CHECK_EQ(s.all.size(), static_cast<size_t>(1));
    REQUIRE(s.mine.size() == 1);
    const Cut& c = s.mine[0];
    CHECK_EQ(coef(c, 0), flip & 4 ? -1.0 : 1.0);
    CHECK_NEAR(coef(c, 1), flip & 1 ? -6.0 : 6.0, 1e-12);
    CHECK_NEAR(coef(c, 2), flip & 2 ? -4.0 : 4.0, 1e-12);
    CHECK_NEAR(c.rhs, 10.0 - (flip & 1 ? 6.0 : 0.0) - (flip & 2 ? 4.0 : 0.0), 1e-12);
    CHECK_NEAR(c.activity(f.x.data()) - c.rhs, 2.0, 1e-9);
    CHECK(!cuts_off(f.p, c));
    CHECK(separate(fixture(flip, 2.0).p, f.x).mine.empty());
    // The control: y in place of a literal 1 - y, x + 6 y <= 10 where y = 1 leaves x alone.
    Switch on(1, ImpCliqueBreak::Complement);
    const Separation bad = separate(f.p, f.x);
    REQUIRE(bad.mine.size() == 1);
    CHECK_EQ(cuts_off(f.p, bad.mine[0]), (flip & 3) != 0);
    wrong += (flip & 3) != 0;
  }
  CHECK_EQ(wrong, 12);
}

TEST(imp_clique_evidence_counts_once) {
  // Two rows bound x by the same literal (the stronger one counts), and the packing row is there twice (one cut).
  Rows m;
  const Index x = m.col(0.0, 10.0), y = m.bin(), z = m.bin();
  m.le({{y, 1.0}, {z, 1.0}}, 1.0);
  m.le({{y, 1.0}, {z, 1.0}}, 1.0);
  m.le({{x, 1.0}, {y, 5.0}}, 10.0);
  m.le({{x, 1.0}, {y, 6.0}}, 10.0);
  m.le({{x, 2.0}, {y, 11.0}}, 20.0);
  m.le({{x, 1.0}, {z, 4.0}}, 10.0);
  const MipProblem p = m.problem();
  const Separation s = separate(p, {7.0, 0.5, 0.5});
  REQUIRE(s.mine.size() == 1);
  CHECK_EQ(s.mine[0].idx.size(), static_cast<size_t>(3));
  CHECK_NEAR(coef(s.mine[0], y), 6.0, 1e-12);
  CHECK_NEAR(coef(s.mine[0], z), 4.0, 1e-12);
  CHECK_EQ(s.n.groups, 2LL);
  CHECK(!cuts_off(p, s.mine[0]));

  // One literal alone, however often its bound is there, is no combination.
  Rows one;
  const Index x1 = one.col(0.0, 10.0), y1 = one.bin(), z1 = one.bin();
  one.le({{y1, 1.0}, {z1, 1.0}}, 1.0);
  one.le({{x1, 1.0}, {y1, 5.0}}, 10.0);
  one.le({{x1, 1.0}, {y1, 6.0}}, 10.0);
  const Separation t = separate(one.problem(), {9.5, 0.5, 0.5});
  CHECK(t.mine.empty());
  CHECK_EQ(t.n.groups, 0LL);

  // A binary is no target.
  Rows bins;
  const Index u = bins.bin(), v = bins.bin(), w = bins.bin();
  bins.le({{v, 1.0}, {w, 1.0}}, 1.0);
  bins.le({{u, 1.0}, {v, 1.0}}, 1.0);
  bins.le({{u, 1.0}, {w, 1.0}}, 1.0);
  const Separation n = separate(bins.problem(), {0.5, 0.5, 0.5});
  CHECK(n.mine.empty());
  CHECK_EQ(n.n.implied, 0LL);
}

TEST(imp_clique_overlapping_rows_and_a_missing_edge) {
  // y + z <= 1 and z + w <= 1: y and w can both be 1, so there are two cuts of two literals and none of three.
  auto model = [](int edges) {
    Rows m;
    const Index x = m.col(0.0, 10.0), y = m.bin(), z = m.bin(), w = m.bin();
    m.le({{x, 1.0}, {y, 6.0}}, 10.0);
    m.le({{x, 1.0}, {z, 4.0}}, 10.0);
    m.le({{x, 1.0}, {w, 5.0}}, 10.0);
    if (edges & 1) m.le({{y, 1.0}, {z, 1.0}}, 1.0);
    if (edges & 2) m.le({{z, 1.0}, {w, 1.0}}, 1.0);
    if (edges & 4) m.le({{y, 1.0}, {w, 1.0}}, 1.0);
    if (edges & 8) m.le({{y, 1.0}, {z, 1.0}, {w, 1.0}}, 1.0);
    return m.problem();
  };
  const std::vector<double> at = {8.0, 0.33, 0.33, 0.33};  // only all three together are violated much: 13.0 - 10
  for (int edges = 0; edges < 16; ++edges) {
    const MipProblem p = model(edges);
    const Separation s = separate(p, at);
    const int pairs = (edges & 1) + (edges >> 1 & 1) + (edges >> 2 & 1);
    CHECK_EQ(static_cast<int>(s.mine.size()), pairs + (edges >> 3));
    int triples = 0;
    for (const Cut& c : s.mine) {
      triples += c.idx.size() == 4;
      CHECK(!cuts_off(p, c));
    }
    CHECK_EQ(triples, edges >> 3);  // all three pairs are not put together to a packing row
    if (edges >> 3) CHECK_EQ(s.mine[0].idx.size(), static_cast<size_t>(4));  // the most violated first
  }
  // What a cut over y, z and w would do without the pair (y, w): (4, 1, 0, 1) is a point.
  Cut all;
  all.idx = {0, 1, 2, 3}, all.val = {1.0, 6.0, 4.0, 5.0}, all.rhs = 10.0;
  CHECK(cuts_off(model(3), all));
  CHECK(!cuts_off(model(7), all));
}

TEST(imp_clique_packing_rows_read) {
  auto packings = [](const Terms& t, double lb, double ub, int bins, bool wide = false) {
    Rows m;
    for (int k = 0; k < bins; ++k) wide && k == 0 ? m.col(0.0, 2.0, true) : m.bin();
    const Index x = m.col(0.0, 10.0);
    m.row(lb, t, ub);
    for (Index j = 0; j < bins; ++j) m.le({{x, 1.0}, {j, 5.0}}, 10.0);
    std::vector<double> at(static_cast<size_t>(bins), 0.5);
    at.push_back(9.0);
    return separate(m.problem(), at).n.packings;
  };
  CHECK_EQ(packings({{0, 1.0}, {1, 1.0}}, -kInf, 1.0, 2), 1LL);
  CHECK_EQ(packings({{0, 1.0}, {1, 1.0}}, 1.0, 1.0, 2), 2LL);  // y + z = 1: both sides, the second (1 - y) + (1 - z) <= 1
  CHECK_EQ(packings({{0, 1.0}, {1, 1.0}, {2, 1.0}}, 1.0, 1.0, 3), 1LL);
  CHECK_EQ(packings({{0, 1.0}, {1, 1.0}, {2, 1.0}}, 2.0, kInf, 3), 1LL);  // at least two of three
  CHECK_EQ(packings({{0, 1.0}, {1, -1.0}}, -kInf, 0.0, 2), 1LL);
  CHECK_EQ(packings({{0, 1.0}, {1, -1.0}}, -kInf, 1.0, 2), 0LL);
  CHECK_EQ(packings({{0, 1.0}, {1, 1.0}}, -kInf, 1.5, 2), 0LL);
  CHECK_EQ(packings({{0, 1.0}, {1, 1.0}}, -kInf, 1.0 + 1e-12, 2), 0LL);
  CHECK_EQ(packings({{0, 1.0}, {1, 1.0 + 1e-12}}, -kInf, 1.0, 2), 0LL);
  CHECK_EQ(packings({{0, 2.0}, {1, 2.0}}, -kInf, 2.0, 2), 0LL);  // read as it is
  CHECK_EQ(packings({{0, 1.0}, {1, 1.0}}, -kInf, 1.0, 2, true), 0LL);  // a general integer in it
  CHECK_EQ(packings({{0, 1.0}, {2, 1.0}}, -kInf, 1.0, 2), 0LL);  // the continuous column in it
  Terms t;
  for (Index j = 0; j < 65; ++j) t.emplace_back(j, 1.0);
  CHECK_EQ(packings(t, -kInf, 1.0, 65), 0LL);  // 65 entries
  t.pop_back();
  CHECK_EQ(packings(t, -kInf, 1.0, 65), 1LL);
}

TEST(imp_clique_implied_end) {
  // What one row gives, computed again: never below the exact value, and no value where the rounding or the row's
  // tolerance would count.
  auto end = [](const Terms& t, double side, double ub, bool integer, double* e, double* carry) {
    Rows m;
    const Index x = m.col(0.0, ub, integer);
    m.bin();
    m.col(1.0, 3.0);
    m.le(t, side);
    const MipProblem p = m.problem();
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    long long work = 0;
    return ImpCliqueCombiner::implied_end(p, lp, 0, x, 1, 2, e, carry, &work);
  };
  double e = 0.0, carry = -1.0;
  REQUIRE(end({{0, 1.0}, {1, 6.0}}, 10.0, 10.0, true, &e, &carry));
  CHECK(e > 4.0);
  CHECK_NEAR(e, 4.0, 1e-13);
  CHECK_EQ(carry, 0.0);  // integers on integer columns
  REQUIRE(end({{0, 1.0}, {1, 6.0}}, 10.0, 10.0, false, &e, &carry));
  CHECK(carry > kCutRowTol);
  CHECK_NEAR(carry, kCutRowTol, 1e-18);
  REQUIRE(end({{0, 0.5}, {1, 3.0}, {2, 2.0}}, 10.0, 10.0, false, &e, &carry));  // the third column at 1
  CHECK_NEAR(e, 10.0, 1e-13);
  CHECK_NEAR(carry, 2.0 * kCutRowTol, 1e-18);
  REQUIRE(end({{0, 1.0}, {1, 6.0}, {2, -2.0}}, 4.0, 10.0, false, &e, &carry));  // and at 3
  CHECK_NEAR(e, 4.0, 1e-13);
  CHECK(!end({{0, -1.0}, {1, 6.0}}, 10.0, 10.0, true, &e, &carry));  // a lower bound of x
  CHECK(!end({{0, 1.0}, {2, 6.0}}, 10.0, 10.0, true, &e, &carry));   // not the literal's row
  CHECK(!end({{0, 1.0}, {1, 6.0}}, kInf, 10.0, true, &e, &carry));
  CHECK(!end({{0, 1e-4}, {1, 6e-4}}, 1e-3, 10.0, false, &e, &carry));  // the row's tolerance is 1e-2 of x
  CHECK(!end({{0, 1e-9}, {1, 1.0}}, 1.0 + 4e-9, 10.0, false, &e, &carry));
  CHECK(!end({{0, 1.0}, {1, 1e9}}, 1e9 + 4.0, 10.0, true, &e, &carry));  // 4 = 1e9 + 4 - 1e9: rounding of 1e-6
  REQUIRE(end({{0, 1.0}, {1, 1e7}}, 1e7 + 4.0, 10.0, true, &e, &carry));
  CHECK(e >= 4.0 && e < 4.0 + 1e-6);

  // Offsets: x in [1e7, 1e7 + 10] has the fixture's cut, [2e8, 2e8 + 10] is above the limit.
  for (const double base : {1e7, -1e7, 2e8}) {
    Rows m;
    const Index x = m.col(base, base + 10.0), y = m.bin(), z = m.bin();
    m.le({{y, 1.0}, {z, 1.0}}, 1.0);
    m.le({{x, 1.0}, {y, 6.0}}, base + 10.0);
    m.le({{x, 1.0}, {z, 4.0}}, base + 10.0);
    const MipProblem p = m.problem();
    const Separation s = separate(p, {base + 7.0, 0.5, 0.5});
    CHECK_EQ(s.mine.size(), static_cast<size_t>(base < 1e8));
    for (const Cut& c : s.mine) CHECK(!cuts_off(p, c) && c.activity((std::vector<double>{base + 7.0, 0.5, 0.5}).data()) - c.rhs > 1.99);
  }
  // Tiny coefficients of x: the ordinary separator reads the rows, the combination is refused.
  Rows m;
  const Index x = m.col(0.0, 10.0), y = m.bin(), z = m.bin();
  m.le({{y, 1.0}, {z, 1.0}}, 1.0);
  m.le({{x, 1e-5}, {y, 6e-5}}, 1e-4);
  m.le({{x, 1e-5}, {z, 4e-5}}, 1e-4);
  const Separation s = separate(m.problem(), {7.0, 0.5, 0.5});
  CHECK(s.mine.empty());
  CHECK_EQ(s.n.violated, 1LL);
  CHECK_EQ(s.n.refused, 1LL);
  // Reductions beyond 1e6 are refused as well.
  Rows big;
  const Index v = big.col(0.0, 1e7), f = big.bin(), g = big.bin();
  big.le({{f, 1.0}, {g, 1.0}}, 1.0);
  big.le({{v, 1.0}, {f, 1e7}}, 1e7);
  big.le({{v, 1.0}, {g, 1e7}}, 1e7);
  CHECK(separate(big.problem(), {7e6, 0.3, 0.3}).mine.empty());
}

TEST(imp_clique_against_enumeration) {
  long long cuts[4] = {0, 0, 0, 0}, wrong[4] = {0, 0, 0, 0}, carried = 0, wrong_wide = 0, models = 0, longer = 0, relaxed = 0;
  ImpCliqueCounts n;
  for (const ImpCliqueBreak brk : {kNone, ImpCliqueBreak::Exclusive, ImpCliqueBreak::Complement, ImpCliqueBreak::Endpoint}) {
    Switch on(1, brk);
    const size_t at = static_cast<size_t>(brk);
    Rng rng(10750001);
    for (int t = 0; t < sanitized_count(brk == kNone ? 12000 : 3000, 10); ++t) {
      Style st;
      st.scaled = t % 3 == 0, st.pair = !st.scaled;
      const MipProblem p = make_problem(random_model(rng, st));
      const std::vector<double> x = random_point(rng, p);
      const Separation s = separate(p, x);
      ++models;
      for (const Cut& c : s.mine) {
        ++cuts[at];
        wrong[at] += cuts_off(p, c);
        if (brk != kNone) continue;
        carried += c.tol > 0.0;
        wrong_wide += cuts_off(p, c, true);
        longer += c.idx.size() > 3;
        CHECK(c.activity(x.data()) - c.rhs > 1e-6);
      }
      if (brk != kNone) continue;
      n.packings += s.n.packings, n.groups += s.n.groups, n.violated += s.n.violated, n.beyond += s.n.beyond;
      n.refused += s.n.refused, n.weak += s.n.weak;
      if (t % 8 == 0 && !s.mine.empty()) {  // the relaxing form: the side holds at the tolerance, nothing is carried
        const milp_test::ScopedEnv env("MILP_CUT_ROWTOL", "1");
        for (const Cut& c : separate(p, x).mine) relaxed += c.tol == 0.0 && !cuts_off(p, c, true) ? 1 : -1000000;
      }
    }
  }
  std::printf("  %lld models, %lld cuts (%lld with three literals or more, %lld that carry a tolerance), %lld wrong, %lld"
              " wrong at the rows' tolerance, %lld relaxed ones right;\n  %lld packing sides, %lld groups, %lld violated, %lld"
              " beyond every single bound, %lld refused, %lld weak;\n  controls: any row %lld of %lld wrong, sign unchanged"
              " %lld of %lld, reduction doubled %lld of %lld\n", models, cuts[0], longer, carried, wrong[0], wrong_wide, relaxed,
              n.packings, n.groups, n.violated, n.beyond, n.refused, n.weak, wrong[1], cuts[1], wrong[2], cuts[2], wrong[3],
              cuts[3]);
  CHECK(cuts[0] > sanitized_count(1000, 10));
  CHECK(longer > 0);
  CHECK(carried > 0);
  CHECK(relaxed > 0);
  CHECK(n.beyond > 0);
  CHECK_EQ(wrong[0], 0LL);
  CHECK_EQ(wrong_wide, 0LL);
  for (int k = 1; k < 4; ++k) CHECK(wrong[k] > 0);
}

TEST(imp_clique_order_of_rows_and_columns) {
  // The same model with its rows and columns in another order has the same cuts up to the last digits.
  Rng rng(10750002);
  long long cuts = 0;
  for (int t = 0; t < sanitized_count(1500, 10); ++t) {
    Style st;
    st.scaled = t % 3 == 0, st.pair = !st.scaled;
    const Model m = random_model(rng, st);
    const Index n = m.num_cols(), rows = m.num_rows();
    auto shuffled = [&](Index size) {
      std::vector<Index> v;
      for (Index k = 0; k < size; ++k) v.push_back(k);
      for (Index k = size; k > 1; --k) std::swap(v[static_cast<size_t>(k - 1)], v[static_cast<size_t>(rng.pick(0, k - 1))]);
      return v;
    };
    const std::vector<Index> col = shuffled(n), row = shuffled(rows);  // new position -> old
    std::vector<Index> at(static_cast<size_t>(n));
    ModelBuilder b;
    for (Index k = 0; k < n; ++k) {
      const Index j = col[static_cast<size_t>(k)];
      at[static_cast<size_t>(j)] = k;
      b.add_col("c" + std::to_string(k), m.obj[j], m.col_lb[j], m.col_ub[j], m.col_type[j]);
    }
    const SparseMatrix R = m.A.transpose();
    for (Index k = 0; k < rows; ++k) {
      const Index i = row[static_cast<size_t>(k)], r = b.add_row("r" + std::to_string(k), m.row_lb[i], m.row_ub[i]);
      for (Index q = R.begin(i); q < R.end(i); ++q) b.add_coef(r, at[static_cast<size_t>(R.index[q])], R.value[q]);
    }
    b.model().sense = m.sense;
    const MipProblem p = make_problem(m), q = make_problem(b.build());
    const std::vector<double> x = random_point(rng, p);
    std::vector<double> y;
    for (Index k = 0; k < n; ++k) y.push_back(x[static_cast<size_t>(col[static_cast<size_t>(k)])]);
    const std::vector<Cut> a = separate(p, x).mine, c = separate(q, y).mine;
    CHECK_EQ(a.size(), c.size());
    for (const Cut& u : a) {
      const bool found = std::any_of(c.begin(), c.end(), [&](const Cut& v) {
        if (u.idx.size() != v.idx.size() || std::abs(u.rhs - v.rhs) > 1e-6) return false;
        return std::all_of(u.idx.begin(), u.idx.end(), [&](Index j) { return std::abs(coef(u, j) - coef(v, at[static_cast<size_t>(j)])) < 1e-6; });
      });
      CHECK(found);
      ++cuts;
    }
  }
  CHECK(cuts > 50);
}

TEST(imp_clique_limits) {
  // 100 columns with a bound from each of 40 binaries, and 100 equal packing rows over these: 400,000 pairs.
  constexpr int kBins = 40, kCols = 100;
  auto model = [](int cols, int packings) {
    Rows m;
    for (int k = 0; k < kBins; ++k) m.bin();
    for (int r = 0; r < packings; ++r) {
      Terms t;
      for (Index j = 0; j < kBins; ++j) t.emplace_back(j, 1.0);
      m.le(t, 1.0);
    }
    for (int k = 0; k < cols; ++k) {
      const Index x = m.col(0.0, 10.0);
      for (Index j = 0; j < kBins; ++j) m.le({{x, 1.0}, {j, 5.0 + 0.01 * k}}, 10.0);
    }
    return m.problem();
  };
  std::vector<double> x(kBins, 1.0 / kBins);
  x.resize(kBins + kCols, 9.0);  // the combinations: x + 5 <= 10
  const Separation s = separate(model(kCols, 100), x);
  CHECK_EQ(s.n.visits, kImpCliqueVisits);
  CHECK_EQ(s.n.budget, 2LL);  // the pairs, and the combinations computed again
  CHECK(!s.mine.empty() && static_cast<int>(s.mine.size()) <= kImpCliqueCuts);
  // Without the copies nothing but the number of cuts is limited: the 32 most violated ones.
  const MipProblem p = model(kCols, 1);
  const Separation t = separate(p, x);
  CHECK_EQ(t.n.visits, 1LL * kBins * kCols);
  CHECK_EQ(t.n.groups, 1LL * kCols);
  CHECK_EQ(t.n.violated, 1LL * kCols);
  CHECK_EQ(t.n.budget, 1LL);
  REQUIRE(static_cast<int>(t.mine.size()) == kImpCliqueCuts);
  for (int k = 0; k < kImpCliqueCuts; ++k) CHECK_EQ(t.mine[static_cast<size_t>(k)].idx[0], static_cast<Index>(kBins + kCols - 1 - k));
  // A second call of the same separator uses the groups again: the same cuts for less work.
  const Separation u = separate(p, x, 2);
  CHECK(same_cuts(t.mine, u.mine));
  CHECK(u.n.work < 2 * t.n.work);
  CHECK_EQ(u.n.visits, t.n.visits);

  // An index beyond the memory allowance: no combinations at all.
  Rows wide;
  for (int k = 0; k < 66; ++k) wide.bin();
  const Index v = wide.col(0.0, 10.0);
  for (Index j = 0; j < 66; ++j) wide.le({{v, 1.0}, {j, 5.0}}, 10.0);
  const int rows = static_cast<int>(kImpCliqueScratch / (64 * (sizeof(Index) + 2 * sizeof(Index)))) + 1;
  for (int r = 0; r < rows; ++r) {
    Terms row;
    for (Index j = 0; j < 64; ++j) row.emplace_back((j + r) % 66, 1.0);
    wide.le(row, 1.0);
  }
  std::vector<double> at(66, 1.0 / 66);
  at.push_back(9.0);
  const Separation w = separate(wide.problem(), at);
  CHECK(w.mine.empty());
  CHECK_EQ(w.n.budget, 1LL);
  CHECK_EQ(w.n.packings + w.n.visits + w.n.groups, 0LL);
}

TEST(imp_clique_interrupt_drops_the_call) {
  // Two columns, two cuts. An interrupt at any look, the last one just before the cuts are handed over, leaves none.
  Rows m;
  const Index y = m.bin(), z = m.bin();
  m.le({{y, 1.0}, {z, 1.0}}, 1.0);
  for (int k = 0; k < 2; ++k) {
    const Index x = m.col(0.0, 10.0);
    m.le({{x, 1.0}, {y, 6.0}}, 10.0);
    m.le({{x, 1.0}, {z, 4.0}}, 10.0);
  }
  const MipProblem p = m.problem();
  const std::vector<double> x = {0.5, 0.5, 7.0, 7.0};
  Switch on(1);
  CHECK_EQ(separate(p, x).mine.size(), static_cast<size_t>(2));
  long long looks = 1;
  for (;; ++looks) {
    set_imp_clique_interrupt(looks);
    const Separation s = separate(p, x);
    if (s.mine.size() == 2) break;
    CHECK_EQ(s.n.stopped, 1LL);
    REQUIRE(s.mine.empty() && looks < 100);
  }
  set_imp_clique_interrupt(0);
  CHECK_EQ(looks, 1LL + 2 + 1 + 1);  // the rows, each combination, the end
  // The solver's own flag.
  std::atomic<bool> flag{true};
  {
    InterruptScope scope(&flag);
    CHECK(separate(p, x).mine.empty());
  }
  CHECK_EQ(separate(p, x).mine.size(), static_cast<size_t>(2));
}

TEST(imp_clique_repeats_leave) {
  auto cut = [](std::vector<Index> idx, std::vector<double> val, double rhs, const char* origin, int id = -1) {
    Cut c;
    c.idx = std::move(idx), c.val = std::move(val), c.rhs = rhs, c.origin = origin, c.pool_id = id;
    return c;
  };
  const char* mine = kImpCliqueOrigin;
  const std::vector<Cut> pool = {
      cut({0, 1, 2}, {0.5, 0.25, 1.0}, 1.0, "mir"),
      cut({0, 1, 2}, {1.0, 0.5, 2.0}, 2.0, mine),         // the first one times 2
      cut({0, 1, 2}, {0.5, 0.25, 1.0}, 0.9, mine),        // stronger
      cut({0, 1, 2}, {0.5, 0.25, 0.9}, 1.0, mine),        // another coefficient
      cut({0, 1, 3}, {0.5, 0.25, 1.0}, 1.0, mine),        // another column
      cut({0, 1, 3}, {0.5, 0.25, 1.0}, 1.0, mine),        // the one before again
      cut({0, 1, 2}, {-0.5, -0.25, -1.0}, 1.0, mine),     // the other direction
      cut({0, 1, 2}, {0.5, 0.25, 1.0}, 0.95, mine, 3),    // from the pool of dropped cuts: never marked
      cut({0, 1, 2}, {0.5, 0.25, 1.0}, 0.9, "implbd"),    // of another origin: never marked
  };
  long long work = 0;
  CHECK(imp_clique_repeats(pool, &work) == std::vector<char>({0, 1, 1, 0, 0, 1, 0, 0, 0}));
  CHECK(work > 0);
  work = 0;
  CHECK(imp_clique_repeats({pool[0], pool[8]}, &work) == std::vector<char>({0, 0}));
  CHECK_EQ(work, 0LL);
}

TEST(imp_clique_cut_loop_against_enumeration) {
  long long cuts[4] = {0, 0, 0, 0}, wrong[4] = {0, 0, 0, 0}, better = 0, worse = 0, threads = 0;
  const ImpCliqueCounts c0 = imp_clique_counts();
  ImpCliqueCounts c1 = c0;
  for (const ImpCliqueBreak brk : {kNone, ImpCliqueBreak::Exclusive, ImpCliqueBreak::Endpoint}) {
    Switch on(1, brk);
    const size_t at = static_cast<size_t>(brk);
    Rng rng(10750003);
    for (int t = 0; t < sanitized_count(6000, 10); ++t) {
      Style st;
      st.scaled = t % 4 == 0, st.pair = !st.scaled;
      const MipProblem p = make_problem(random_model(rng, st));
      CutLoopStats with, without;
      const std::vector<Cut> made = loop_cuts(p, true, 1, &with);
      for (const Cut& c : made) {
        if (!is_imp_clique(c)) continue;
        ++cuts[at];
        wrong[at] += cuts_off(p, c) || cuts_off(p, c, true);
      }
      if (brk != kNone) continue;
      const std::vector<Cut> plain = loop_cuts(p, false, 1, &without);
      CHECK(std::none_of(plain.begin(), plain.end(), is_imp_clique));
      better += with.bound_after > without.bound_after + 1e-6;
      worse += with.bound_after < without.bound_after - 1e-6;
      if (t % 20 == 0) {  // the separators on threads, checked against one thread within each round (an abort)
        const milp_test::ScopedEnv check("MILP_DEBUG_SEPA_PAR", "1");
        CHECK(same_cuts(made, loop_cuts(p, true, 3)));
        ++threads;
      }
    }
    if (brk == kNone) c1 = imp_clique_counts();
  }
  std::printf("  %lld combined cuts in the loops, %lld wrong, bound better in %lld, worse in %lld; %lld loops on threads;"
              " controls: %lld of %lld, %lld of %lld wrong\n  counts: loops %lld, calls %lld, violated %lld, beyond %lld, made"
              " %lld, admitted %lld, repeats %lld, selected %lld, displaced %lld, binding %lld, final %lld, binding there %lld\n",
              cuts[0], wrong[0], better, worse, threads, wrong[1], cuts[1], wrong[3], cuts[3], c1.loops - c0.loops, c1.calls - c0.calls,
              c1.violated - c0.violated, c1.beyond - c0.beyond, c1.made - c0.made, c1.admitted - c0.admitted,
              c1.repeats - c0.repeats, c1.selected - c0.selected, c1.displaced - c0.displaced, c1.binding - c0.binding,
              c1.in_final_lp - c0.in_final_lp, c1.final_binding - c0.final_binding);
  CHECK(cuts[0] > 10);
  CHECK_EQ(wrong[0], 0LL);
  CHECK(better > 0);
  CHECK(wrong[1] > 0);
  CHECK(wrong[3] > 0);
  // The counts fit together.
  CHECK(c1.admitted - c0.admitted <= c1.made - c0.made);
  CHECK(c1.selected - c0.selected <= c1.admitted - c0.admitted - (c1.repeats - c0.repeats));
  CHECK(c1.binding - c0.binding > 0);
  CHECK(c1.final_binding - c0.final_binding <= c1.in_final_lp - c0.in_final_lp);
}

TEST(imp_clique_first_round_and_later_rounds) {
  // No call in round 1, none at all when that round has no violated implied bound, and at most three (rounds 2 to 4).
  Switch on(1);
  Rng rng(10750004);
  int silent = 0, active = 0;
  for (int t = 0; t < sanitized_count(1500, 5); ++t) {
    const MipProblem p = make_problem(random_model(rng, {}));
    const long long calls = imp_clique_counts().calls;
    const std::vector<Cut> first = loop_cuts(p, true, 1, nullptr, 1);
    const ImpCliqueCounts c0 = imp_clique_counts();
    CHECK_EQ(c0.calls, calls);
    const std::vector<Cut> all = loop_cuts(p, true);
    const ImpCliqueCounts c1 = imp_clique_counts();
    CHECK(c1.calls - c0.calls <= 3);
    if (first.empty()) {
      ++silent;
      CHECK_EQ(c1.calls + c1.loops + c1.work, c0.calls + c0.loops + c0.work);
      CHECK(same_cuts(all, loop_cuts(p, false)));
    } else {
      active += c1.calls > c0.calls;
    }
  }
  std::printf("  %d loops without a violated implied bound in round 1, %d with calls\n", silent, active);
  CHECK(silent > 0);
  CHECK(active > 0);
}

TEST(imp_clique_loop_last_round_repeats_and_stop) {
  // Beside the c-MIR separator, whose cuts make longer loops and now and then the same cut. The calls end with round 4
  // where the loop goes on, and there are none where round 1 had no violated implied bound; combined cuts that only
  // repeat others leave the loop as it is without the switch; and so does an interrupt of the first call at any look,
  // the one before its cuts are handed over included.
  Switch on(1);
  Rng rng(10750102);
  int longer = 0, without = 0, repeated = 0, stopped = 0;
  for (int t = 0; t < sanitized_count(20000, 4); ++t) {
    Style st;
    st.pair = false;
    const MipProblem p = make_problem(random_model(rng, st));
    CutLoopStats stats;
    const ImpCliqueCounts c0 = imp_clique_counts();
    const std::vector<Cut> with = loop_cuts(p, true, 1, &stats, 10, true);
    const ImpCliqueCounts c1 = imp_clique_counts();
    const long long calls = c1.calls - c0.calls, admitted = c1.admitted - c0.admitted;
    CHECK(calls <= kImpCliqueLastRound - kImpCliqueFirstRound + 1);
    longer += calls == 3 && stats.rounds > kImpCliqueLastRound;
    if (stats.rounds > 1 && loop_cuts(p, false, 1, nullptr, 1).empty()) {  // round 1 had cuts, but no implied bound
      ++without;
      CHECK_EQ(c1.calls + c1.loops + c1.work, c0.calls + c0.loops + c0.work);
    }
    if (admitted == 0) continue;
    const std::vector<Cut> plain = loop_cuts(p, false, 1, nullptr, 10, true);
    if (c1.repeats - c0.repeats == admitted) {
      ++repeated;
      CHECK(same_cuts(with, plain));
    }
    if (stopped >= sanitized_count(200, 4)) continue;
    // The looks of the first call that makes a cut: those up to the first one that leaves the loop another.
    int looks = 1;
    for (;; ++looks) {
      set_imp_clique_interrupt(looks);
      const ImpCliqueCounts s0 = imp_clique_counts();
      const std::vector<Cut> cut_short = loop_cuts(p, true, 1, nullptr, 10, true);
      const ImpCliqueCounts s1 = imp_clique_counts();
      if (s1.admitted > s0.admitted) break;
      CHECK(s1.stopped > s0.stopped);
      CHECK(same_cuts(cut_short, plain));
      REQUIRE(looks < 1000);
    }
    set_imp_clique_interrupt(0);
    CHECK(looks > 3);  // the rows, a combination, the end
    ++stopped;
  }
  std::printf("  %d loops with three calls and more than four rounds, %d without an implied bound in round 1, %d with repeated"
              " cuts alone, %d interrupted\n", longer, without, repeated, stopped);
  CHECK(longer > 0);
  CHECK(without > 0);
  CHECK(repeated > 0);
  CHECK(stopped > 0);
}

TEST(imp_clique_backoff_without_the_combined_cuts) {
  // A selected combined cut does not keep the implied bound separator called: its backoff goes by its other cuts. The
  // calls of rounds 2 to 4 are worked out here from the cuts that each round added (the same loop ended after it).
  Switch on(1);
  Rng rng(10750104);
  int loops = 0, skipped = 0;
  for (int t = 0; t < sanitized_count(40000, 2); ++t) {
    Style st;
    st.pair = false;
    const MipProblem p = make_problem(random_model(rng, st));
    CutLoopStats stats;
    const ImpCliqueCounts c0 = imp_clique_counts();
    const std::vector<Cut> all = loop_cuts(p, true, 1, &stats, kImpCliqueLastRound, true, true);
    const ImpCliqueCounts c1 = imp_clique_counts();
    if (stats.rounds != kImpCliqueLastRound || c1.loops == c0.loops || c1.admitted == c0.admitted) continue;
    ++loops;
    long long calls = 0;
    int fails = 0, next = 1;
    bool combined_alone = false, skip = false;
    size_t from = 0;
    for (int round = 1; round <= kImpCliqueLastRound; ++round) {
      const size_t to = round < kImpCliqueLastRound ? loop_cuts(p, true, 1, nullptr, round, true, true).size() : all.size();
      REQUIRE(from <= to && to <= all.size());
      bool own = false, combined = false;
      for (size_t k = from; k < to; ++k) {
        own = own || std::string(all[k].origin) == "implbd";
        combined = combined || is_imp_clique(all[k]);
      }
      from = to;
      if (round < next) {
        skip = skip || combined_alone;
        continue;
      }
      calls += round >= kImpCliqueFirstRound;
      combined_alone = combined && !own;
      fails = own ? 0 : fails + 1;
      next = round + (own ? 1 : 1 << (fails - 1));
    }
    CHECK_EQ(c1.calls - c0.calls, calls);
    skipped += skip;
  }
  std::printf("  %d loops of four rounds with a combined cut in the pool, %d where one was selected alone and a call left out\n",
              loops, skipped);
  CHECK(skipped > 0);
}

TEST(imp_clique_only_in_the_first_root_loop) {
  // root_cut_loop switches it on for the main search's first root alone: no restart, no sub-MIP, no bounded number of
  // rounds.
  Switch on(1);
  Rng rng(10750103);
  long long loops[4] = {0, 0, 0, 0};
  for (int t = 0; t < 200; ++t) {
    const MipProblem p = make_problem(random_model(rng, {}));
    for (int k = 0; k < 4; ++k) {
      DualSimplex lp;
      lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
      const ImpCliqueCounts c0 = imp_clique_counts();
      root_cut_loop(p, lp, quiet(), Logger(0), Timer(), kInf, nullptr, k == 1, nullptr, {}, nullptr, {}, k == 2 ? 5 : -1, {}, 0, {}, 0,
                    1, {}, false, false, nullptr, k != 3);
      const ImpCliqueCounts c1 = imp_clique_counts();
      loops[k] += c1.loops - c0.loops;
      if (k > 0) CHECK_EQ(c1.calls + c1.work, c0.calls + c0.work);
    }
  }
  std::printf("  %lld loops switched on\n", loops[0]);
  CHECK(loops[0] > 0);
  CHECK_EQ(loops[1] + loops[2] + loops[3], 0LL);
}

TEST(imp_clique_solve_against_enumeration) {
  Rng rng(10750005);
  const ImpCliqueCounts c0 = imp_clique_counts();
  long long solves = 0, stopped_calls = 0, wrong = 0, limited = 0, unscored = 0;
  const int models = sanitized_count(40, 4);
  for (int t = 0, drawn = 0; t < models && drawn < 500 * models; ++drawn) {
    Style st;
    st.scaled = drawn % 4 == 0, st.pair = st.near = false;
    const Model m = random_model(rng, st);
    {  // models where the cut loop alone finds such cuts
      Switch on(1);
      const std::vector<Cut> cuts = loop_cuts(make_problem(m), true);
      if (std::none_of(cuts.begin(), cuts.end(), is_imp_clique)) continue;
    }
    ++t;
    const double sign = m.sense == ObjSense::Maximize ? -1.0 : 1.0;
    Model least = m;  // the enumeration takes the objective as a minimum
    for (double& v : least.obj) v *= sign;
    least.obj_offset *= sign, least.sense = ObjSense::Minimize;
    const milp_test::ExactOptimum opt = milp_test::ExactEnumeration(least).run();
    if (!opt.why.empty()) {
      ++unscored;
      continue;
    }
    const double best = opt.high, least_best = opt.low;
    for (const double gap : {0.0, 1e-6, 0.01, 0.1}) {
      for (const long long nodes : {0LL, 1LL, -1LL}) {
        for (const int look : {0, 1 + t % 4}) {
          Switch on(1);
          set_imp_clique_interrupt(look);
          SolverParams params = quiet();
          params.presolve = t % 2 == 0;
          params.mip_rel_gap = gap, params.mip_abs_gap = 0.0;
          params.node_limit = nodes;
          const long long stopped = imp_clique_counts().stopped;
          const SolveResult r = solve(m, params);
          stopped_calls += imp_clique_counts().stopped - stopped;
          ++solves;
          const double tol = 1e-6 * std::max(1.0, std::abs(best));
          bool ok = true;
          if (best == kInf) {
            ok = !r.has_solution || least_best < kInf;
          } else {
            ok = r.status != Status::Infeasible && sign * r.bound <= best + tol;
            if (r.has_solution) ok = ok && sign * r.objective >= least_best - tol;
            if (nodes < 0) {
              ok = ok && r.status == Status::Optimal && sign * r.objective <= best + tol + gap * std::max(1.0, std::abs(r.objective));
            } else {
              limited += r.status != Status::Optimal;
            }
          }
          wrong += !ok;
          if (!ok) {
            set_imp_clique(0);
            const SolveResult q = solve(m, params);
            std::printf("  drawn %d: %s, exact [%.17g, %.17g], gap %g, nodes %lld, look %d: on %s %.17g bound %.17g, off %s %.17g bound"
                        " %.17g\n", drawn, sign > 0 ? "min" : "max", opt.low, best, gap, nodes, look, to_string(r.status), sign * r.objective,
                        sign * r.bound, to_string(q.status), sign * q.objective, sign * q.bound);
          }
        }
      }
    }
  }
  const ImpCliqueCounts c1 = imp_clique_counts();
  std::printf("  %lld solves (%lld stopped at a node limit), %lld wrong; %lld models without a reference; %lld calls"
              " interrupted; %lld loops, %lld cuts selected\n", solves, limited, wrong, unscored, stopped_calls,
              c1.loops - c0.loops, c1.selected - c0.selected);
  CHECK(solves > 12 * models);  // at least half of the models have a reference
  CHECK_EQ(wrong, 0LL);
  CHECK(c1.loops > c0.loops);
  CHECK(c1.selected > c0.selected);
  CHECK(stopped_calls > 0);
}

TEST(imp_clique_off_and_no_target_change_nothing) {
  // Off, nothing is counted; and on models of binaries alone the search is the one without the switch. At most one loop
  // per solve, sub-MIPs and restarts included.
  CHECK(!imp_clique_enabled() || std::getenv("MILP_IMP_CLIQUE") != nullptr);
  Rng rng(10750006);
  long long nodes = 0, loops = 0;
  for (int t = 0; t < 8; ++t) {
    ModelBuilder b;
    const int n = 40;
    for (int j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), 20.0 + rng.pick(0, 30), 0.0, 1.0, VarType::Binary);
    for (int r = 0; r < 4; ++r) {
      const Index row = b.add_row("r" + std::to_string(r), -kInf, rng.pick(200, 300));
      for (int j = 0; j < n; ++j) b.add_coef(row, j, rng.pick(15, 45));
    }
    for (int r = 0; r < 10; ++r) {
      const Index row = b.add_row("p" + std::to_string(r), -kInf, 1.0);
      for (int k = 0; k < 4; ++k) b.add_coef(row, (7 * r + 9 * k) % n, 1.0);
    }
    for (int r = 0; r < 5; ++r) {  // eight of them only with a further binary: violated implied bounds, all on binaries
      const Index open = b.add_col("f" + std::to_string(r), -40.0 - rng.pick(0, 20), 0.0, 1.0, VarType::Binary);
      const Index row = b.add_row("s" + std::to_string(r), -kInf, 0.0);
      for (int k = 0; k < 8; ++k) b.add_coef(row, 8 * r + k, 1.0);
      b.add_coef(row, open, -8.0);
    }
    b.model().sense = ObjSense::Maximize;
    const Model m = b.build();
    SolverParams params = quiet();
    params.presolve = false;
    params.node_limit = 1000;
    SolveResult r[2];
    ImpCliqueCounts c[3];
    for (int mode = 0; mode < 2; ++mode) {
      Switch set(mode);
      c[mode] = imp_clique_counts();
      r[mode] = solve(m, params);
    }
    c[2] = imp_clique_counts();
    CHECK_EQ(c[1].loops + c[1].calls + c[1].work, c[0].loops + c[0].calls + c[0].work);
    CHECK(c[2].loops - c[1].loops <= 1);
    CHECK_EQ(c[2].implied, c[1].implied);
    CHECK_EQ(r[0].objective, r[1].objective);
    CHECK_EQ(r[0].bound, r[1].bound);
    CHECK_EQ(r[0].stats.nodes, r[1].stats.nodes);
    CHECK_EQ(r[0].stats.lp_iterations, r[1].stats.lp_iterations);
    loops += c[2].loops - c[1].loops;
    nodes += r[0].stats.nodes;
  }
  std::printf("  %lld nodes in both arms, %lld loops switched on\n", nodes, loops);
  CHECK(nodes > 10);
  CHECK(loops > 0);
}
