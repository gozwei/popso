// T-0976: MILP_ROW_HULL (cuts/row_hull.hpp; off by default): cuts from the exact hull of a row whose integer columns
// take two to six different coefficients. The key test is validity: every cut is held against the full list of the
// integer points of its row, in exact arithmetic (ExactSum: no tolerance). Three controls break the separator on
// purpose and must give cuts that cut points off: a minimal point left out of the list, the side of the small LP taken
// as it is (not recomputed over the list), and an integer column with a negative lower bound accepted.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "exact_optimum.hpp"
#include "milp/core/model.hpp"
#include "milp/cuts/cut_loop.hpp"
#include "milp/cuts/row_hull.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ExactSum;

namespace {

struct HullOverride {
  explicit HullOverride(int mode) { set_row_hull(mode); }
  ~HullOverride() { set_row_hull(-1); }
};

// Number of random instances; scaled by MILP_TEST_SCALE for long stress runs.
int iters(int base) {
#ifdef _MSC_VER
#pragma warning(suppress : 4996)
#endif
  const char* v = std::getenv("MILP_TEST_SCALE");
  return v ? base * std::max(1, std::atoi(v)) : base;
}

int pick(std::mt19937& rng, int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); }
double unit(std::mt19937& rng) { return static_cast<double>(rng() % 1000001) / 1e6; }

MipProblem make_problem(const Model& m) {
  MipProblem p;
  CHECK(MipProblem::from_model(m, &p));
  return p;
}

// Calls f(y) for every integer point 0 <= y <= n.
template <class F>
void for_box(const std::vector<double>& n, F&& f) {
  std::vector<double> y(n.size(), 0.0);
  for (;;) {
    f(y);
    size_t i = 0;
    for (; i < n.size(); ++i) {
      if ((y[i] += 1.0) <= n[i]) break;
      y[i] = 0.0;
    }
    if (i == n.size()) return;
  }
}

// ---------------------------------------------------------------- the small problem alone

HullRow random_row(std::mt19937& rng) {
  HullRow r;
  r.cover = rng() % 2 == 0;
  r.slack = r.cover && rng() % 2 == 0;
  r.tol = rng() % 2 ? 1e-6 : 0.0;
  const int k = pick(rng, 2, rng() % 3 == 0 ? 6 : 3);
  const int kind = pick(rng, 0, 2);
  double top = 0.0;
  while (static_cast<int>(r.c.size()) < k) {
    const double v = kind == 0 ? pick(rng, 1, 40) : kind == 1 ? pick(rng, 1, 90) / 10.0 : 0.5 + 30.0 * unit(rng);
    if (std::find(r.c.begin(), r.c.end(), v) != r.c.end()) continue;
    r.c.push_back(v);
    r.ub.push_back(k <= 3 && rng() % 3 == 0 ? kInf : pick(rng, 1, k <= 3 ? 6 : 3));
    top += v * std::min(r.ub.back(), 6.0);
  }
  r.b = top * (0.15 + 0.7 * unit(rng));
  if (kind == 0) r.b = std::max(1.0, std::round(r.b));
  if (kind == 1) r.b = std::max(1.0, std::round(10.0 * r.b)) / 10.0;
  return r;
}

// Integer points of the row that the inequality cuts off, in exact arithmetic (a cover row's slack at its least).
long long cut_off(const HullRow& r, const HullCut& h) {
  std::vector<double> n;
  for (size_t i = 0; i < r.c.size(); ++i) n.push_back(std::min(r.ub[i], std::ceil(r.b / r.c[i]) + 1.0));
  long long bad = 0;
  for_box(n, [&](const std::vector<double>& y) {
    ExactSum need;  // b - c y
    need.add(r.b);
    ExactSum act;
    act.add(-h.side);
    for (size_t i = 0; i < y.size(); ++i) need.add(-r.c[i], y[i]), act.add(h.pi[i], y[i]);
    if (r.cover) {
      if (need.sign() > 0 && r.slack) act.add(need, h.pi.back());
      ExactSum miss = need;
      miss.add(-r.tol);
      if (need.sign() > 0 && !r.slack && miss.sign() > 0) return;  // infeasible
      bad += act.sign() < 0;
    } else {
      ExactSum miss = need;
      miss.add(r.tol);
      if (miss.sign() < 0) return;
      bad += act.sign() > 0;
    }
  });
  return bad;
}

// A point near the row: the row's LP relaxation, moved a little.
std::vector<double> random_point(std::mt19937& rng, const HullRow& r) {
  std::vector<double> y(r.c.size() + (r.slack ? 1 : 0), 0.0);
  double act = 0.0;
  for (size_t i = 0; i < r.c.size(); ++i) {
    if (rng() % 3 == 0) continue;
    y[i] = unit(rng) * std::min(r.ub[i], r.b / r.c[i]);
    if (rng() % 3 == 0) y[i] = std::round(y[i]);
    act += r.c[i] * y[i];
  }
  if (act <= 0.0) {
    y[0] = std::min(r.ub[0], r.b / r.c[0]);
    act = r.c[0] * y[0];
  }
  const double f = (r.b / act) * (rng() % 4 ? 1.0 : 0.9 + 0.2 * unit(rng));
  if (r.slack && rng() % 2) {
    y.back() = std::max(0.0, r.b - act);
  } else {
    for (size_t i = 0; i < r.c.size(); ++i) y[i] = std::min(r.ub[i], y[i] * f);
  }
  return y;
}

// The small LP by the house simplex: min pi y, pi p >= 1 on the list (cover); max pi y, pi p <= 1 (pack); pi >= 0.
double reference(const HullRow& r, const HullPoints& P, const std::vector<double>& y) {
  ModelBuilder b;
  const double sg = r.cover ? 1.0 : -1.0;
  for (int i = 0; i < P.dim; ++i) b.add_col("pi" + std::to_string(i), sg * y[static_cast<size_t>(i)], 0.0, kInf);
  for (size_t t = 0; t < P.count(); ++t) {
    const Index row = b.add_row("p" + std::to_string(t), r.cover ? 1.0 : -kInf, r.cover ? kInf : 1.0);
    for (int i = 0; i < P.dim; ++i) {
      const double v = P.pt[t * static_cast<size_t>(P.dim) + static_cast<size_t>(i)];
      if (v != 0.0) b.add_coef(row, i, v);
    }
  }
  b.model().sense = ObjSense::Minimize;
  const MipProblem p = make_problem(b.build());
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  LpOptions o;
  o.perturb = false;
  if (lp.solve(o) != LpStatus::Optimal) return kInf;
  return sg * lp.objective();
}

// ---------------------------------------------------------------- rows of a model

// One to four rows with two to six different coefficients on integer columns with small bounds (some with a
// continuous part, some with lower bounds above 0), and up to three further random rows.
// negative: some integer columns have a negative lower bound (rows that must be refused). wide: more columns, and rows
// that use every one of their classes (too many points for the enumeration of the whole model).
Model random_model(std::mt19937& rng, bool negative = false, bool wide = false) {
  ModelBuilder b;
  const bool frac = rng() % 3 == 0;
  auto coef = [&](int top) { return frac ? pick(rng, 5, 10 * top) / 10.0 : static_cast<double>(pick(rng, 1, top)); };
  const int ni = wide ? pick(rng, 7, 9) : pick(rng, 4, 7), nc = rng() % 2 ? pick(rng, 1, 2) : 0;
  std::vector<double> lo, up;
  double size = 1.0;
  for (int j = 0; j < ni; ++j) {
    const double l = negative && rng() % 2 ? -pick(rng, 1, 2) : rng() % 8 == 0 ? 1.0 : 0.0;
    const int w = size > 200.0 ? 1 : pick(rng, 1, 3);
    size *= w + 1.0;
    lo.push_back(l), up.push_back(l + w);
    b.add_col("i" + std::to_string(j), coef(9), l, l + w, l == 0.0 && w == 1 ? VarType::Binary : VarType::Integer);
  }
  for (int j = 0; j < nc; ++j) {
    lo.push_back(rng() % 4 == 0 ? 1.0 : 0.0), up.push_back(lo.back() + pick(rng, 5, 40));
    b.add_col("s" + std::to_string(j), coef(3) / 4.0, lo.back(), up.back());
  }
  const int rows = pick(rng, 1, 4);
  for (int r = 0; r < rows; ++r) {
    const int classes = pick(rng, 2, 6);
    std::vector<double> c;
    for (int k = 0; k < classes; ++k) c.push_back(coef(30));
    const bool cover = rng() % 3 != 0;
    std::vector<std::pair<Index, double>> terms;
    double least = 0.0, most = 0.0;
    for (int j = 0; j < ni; ++j) {
      if (rng() % 6 == 0) continue;
      const size_t at = wide && terms.size() < c.size() ? terms.size() : rng() % c.size();
      terms.emplace_back(j, c[at]);
      least += terms.back().second * lo[static_cast<size_t>(j)], most += terms.back().second * up[static_cast<size_t>(j)];
    }
    double cont = 0.0;
    for (int j = ni; j < ni + nc; ++j) {
      if (rng() % 2) continue;
      const double back = rng() % 5 == 0 ? -1.0 : 1.0, a = back * coef(4);
      terms.emplace_back(j, a), cont += a * lo[static_cast<size_t>(j)];
    }
    double side = least + (most - least) * (0.25 + 0.5 * unit(rng)) + cont;
    side = frac ? std::round(10.0 * side) / 10.0 : std::round(side);
    const bool flip = rng() % 4 == 0;  // the same row times -1
    const Index row = cover != flip ? b.add_row("h" + std::to_string(r), flip ? -side : side, kInf)
                                    : b.add_row("h" + std::to_string(r), -kInf, flip ? -side : side);
    for (const auto& [j, a] : terms) b.add_coef(row, j, flip ? -a : a);
  }
  const int more = pick(rng, 0, 3);
  for (int r = 0; r < more; ++r) {
    std::vector<std::pair<Index, double>> terms;
    double mid = 0.0;
    for (int j = 0; j < ni + nc; ++j) {
      if (rng() % 2) continue;
      const double sign = rng() % 2 ? 1.0 : -1.0;
      terms.emplace_back(j, sign * coef(9));
      mid += terms.back().second * 0.5 * (lo[static_cast<size_t>(j)] + up[static_cast<size_t>(j)]);
    }
    if (terms.size() < 2) continue;
    const double side = std::round(mid);
    const Index row = rng() % 2 ? b.add_row("r" + std::to_string(r), side - pick(rng, 0, 3), kInf)
                                : b.add_row("r" + std::to_string(r), -kInf, side + pick(rng, 0, 3));
    for (const auto& [j, a] : terms) b.add_coef(row, j, a);
  }
  b.model().sense = ObjSense::Minimize;
  return b.build();
}

// Integer points of the row (within the columns' bounds, the other rows ignored) that the cut cuts off, in exact
// arithmetic. The continuous columns stand where they help the row most and the cut least.
long long cut_off(const MipProblem& p, const HullSide& s, bool cover, const Cut& c) {
  const SparseMatrix R = p.A.transpose();
  std::vector<double> cv(static_cast<size_t>(p.num_cols()), 0.0);
  for (size_t k = 0; k < c.idx.size(); ++k) cv[static_cast<size_t>(c.idx[k])] += c.val[k];
  double sign = 0.0;
  for (Index q = R.begin(s.row); q < R.end(s.row); ++q) {
    if (p.is_int[R.index[q]]) sign = R.value[q] > 0.0 ? 1.0 : -1.0;
  }
  std::vector<Index> col, cont;
  std::vector<double> a, ca, n;
  ExactSum rest, base;  // the side less the continuous columns at their lower bounds; the cut's activity less its side
  rest.add(sign * (cover == (sign > 0.0) ? p.row_lb[s.row] : p.row_ub[s.row]));
  base.add(-c.rhs);
  for (Index q = R.begin(s.row); q < R.end(s.row); ++q) {
    const Index j = R.index[q];
    const double v = sign * R.value[q];
    if (p.is_int[j]) {
      col.push_back(j), a.push_back(v), n.push_back(p.col_ub[j] - p.col_lb[j]);
      continue;
    }
    rest.add(-v, p.col_lb[j]), base.add(cv[static_cast<size_t>(j)], p.col_lb[j]);
    if (cover && v > 0.0) cont.push_back(j), ca.push_back(v);
  }
  long long bad = 0;
  for_box(n, [&](const std::vector<double>& y) {
    ExactSum need = rest, act = base;
    for (size_t k = 0; k < col.size(); ++k) {
      const double x = p.col_lb[col[k]] + y[k];
      need.add(-a[k], x), act.add(cv[static_cast<size_t>(col[k])], x);
    }
    if (cover && need.sign() > 0) {
      // Each continuous column alone carries the need: the cut's worst point is one of these.
      for (size_t k = 0; k < cont.size(); ++k) {
        ExactSum v;
        v.add(act, ca[k]), v.add(need, cv[static_cast<size_t>(cont[k])]);
        if (v.sign() > 0) {
          ++bad;
          break;
        }
      }
    } else if (cover || need.sign() >= 0) {
      bad += act.sign() > 0;
    }
  });
  return bad;
}

// Points for the separator: optimal vertices of the LP relaxation under random costs.
std::vector<std::vector<double>> vertices(std::mt19937& rng, const MipProblem& p, int count) {
  std::vector<std::vector<double>> out;
  for (int t = 0; t < count; ++t) {
    std::vector<double> cost(static_cast<size_t>(p.num_cols()));
    for (double& v : cost) v = pick(rng, -4, 9);
    DualSimplex lp;
    lp.load(p.A, t == 0 ? p.cost : cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    if (lp.solve(LpOptions()) != LpStatus::Optimal) return out;
    out.emplace_back(lp.x(), lp.x() + p.num_cols());
  }
  return out;
}

struct Tally {
  long long sides = 0, lps = 0, cuts = 0, wrong_cuts = 0, slack_cuts = 0;
  long long classes[HullRow::kMaxClasses + 1] = {0, 0, 0, 0, 0, 0, 0};
};

// Separates every point with the rows' small problems and holds each cut against its row's list.
void check_model(const MipProblem& p, const HullRows& rows, const std::vector<std::vector<double>>& xs, Tally& t) {
  for (const HullSide& s : rows.sides) {
    const HullPattern& pat = rows.patterns[s.pattern];
    ++t.sides, ++t.classes[pat.row.c.size()];
    for (const std::vector<double>& x : xs) {
      std::vector<double> y(static_cast<size_t>(pat.points.dim), 0.0);
      for (size_t q = 0; q < s.col.size(); ++q) y[s.cls[q]] += x[static_cast<size_t>(s.col[q])] - s.lo[q];
      for (size_t q = 0; q < s.scol.size(); ++q) y.back() += s.sval[q] * (x[static_cast<size_t>(s.scol[q])] - s.slo[q]);
      HullCut h;
      ++t.lps;
      if (!hull_separate(pat.row, pat.points, y.data(), 1e-6, h, nullptr)) continue;
      const Cut c = hull_model_cut(rows, s, h);
      ++t.cuts, t.slack_cuts += pat.row.slack;
      t.wrong_cuts += cut_off(p, s, pat.row.cover, c) > 0;
    }
  }
}

// Calls f(x) for every assignment of the integer columns (continuous entries at 0).
template <class F>
void enumerate_ints(const MipProblem& p, F&& f) {
  std::vector<double> n(static_cast<size_t>(p.num_cols()), 0.0), x(n.size(), 0.0);
  for (size_t j = 0; j < n.size(); ++j) {
    if (p.is_int[static_cast<Index>(j)]) n[j] = p.col_ub[j] - p.col_lb[j];
  }
  for_box(n, [&](const std::vector<double>& y) {
    for (size_t j = 0; j < n.size(); ++j) x[j] = p.is_int[static_cast<Index>(j)] ? p.col_lb[j] + y[j] : 0.0;
    f(x);
  });
}

// min cost x over the continuous columns with the integers fixed at x; +inf if infeasible.
double solve_fixed(const MipProblem& p, const std::vector<double>& x, const std::vector<double>& cost) {
  std::vector<double> lb = p.col_lb, ub = p.col_ub;
  for (Index j = 0; j < p.num_cols(); ++j) {
    if (p.is_int[j]) lb[static_cast<size_t>(j)] = ub[static_cast<size_t>(j)] = x[static_cast<size_t>(j)];
  }
  DualSimplex lp;
  lp.load(p.A, cost, lb, ub, p.row_lb, p.row_ub);
  LpOptions o;
  o.perturb = false;
  return lp.solve(o) == LpStatus::Optimal ? lp.objective() : kInf;
}

double enumerate_optimum(const MipProblem& p) {
  double best = kInf;
  enumerate_ints(p, [&](const std::vector<double>& x) { best = std::min(best, solve_fixed(p, x, p.cost)); });
  return best == kInf ? best : best + p.offset;
}

SolverParams quiet() {
  SolverParams s;
  s.verbosity = 0;
  s.threads = 1;
  s.deterministic = true;
  s.mip_rel_gap = 1e-9;
  s.mip_abs_gap = 1e-9;
  return s;
}

}  // namespace

TEST(row_hull_small_problem_known_facet) {
  // 3 Y1 + 5 Y2 >= 7 has the minimal points (3, 0), (1, 1) and (0, 2); at (7/3, 0) the hull's facet Y1 + 2 Y2 >= 3.
  HullRow r;
  r.c = {3.0, 5.0}, r.ub = {kInf, kInf}, r.b = 7.0;
  HullPoints P;
  REQUIRE(hull_points(r, 1000.0, P));
  CHECK_EQ(P.count(), static_cast<size_t>(3));
  const double y[2] = {7.0 / 3.0, 0.0};
  HullCut h;
  REQUIRE(hull_separate(r, P, y, 1e-6, h, nullptr));
  CHECK_EQ(h.pi[0], 1.0);
  CHECK_EQ(h.pi[1], 2.0);
  CHECK_EQ(h.side, 3.0);
  // The same row as a <= side: (2, 0) and (0, 1) are maximal, and at (7/3, 0) the hull's facet is Y1 + 2 Y2 <= 2.
  r.cover = false;
  REQUIRE(hull_points(r, 1000.0, P));
  CHECK_EQ(P.count(), static_cast<size_t>(2));
  REQUIRE(hull_separate(r, P, y, 1e-6, h, nullptr));
  CHECK_EQ(h.pi[0], 1.0);
  CHECK_EQ(h.pi[1], 2.0);
  CHECK_EQ(h.side, 2.0);
}

TEST(row_hull_small_problem_valid_and_most_violated) {
  std::mt19937 rng(9760001);
  long long rows = 0, cuts = 0, wrong = 0, off = 0, none = 0;
  long long control_point = 0, control_side = 0;
  for (int t = 0; t < iters(1500); ++t) {
    const HullRow r = random_row(rng);
    HullPoints P;
    if (!hull_points(r, 5000.0, P)) continue;
    ++rows;
    // Control: a list without one of its points.
    HullPoints less = P;
    const size_t d = static_cast<size_t>(P.dim), gone = rng() % P.count();
    less.pt.erase(less.pt.begin() + static_cast<std::ptrdiff_t>(gone * d), less.pt.begin() + static_cast<std::ptrdiff_t>((gone + 1) * d));
    for (int q = 0; q < 6; ++q) {
      const std::vector<double> y = random_point(rng, r);
      HullCut h;
      const bool found = hull_separate(r, P, y.data(), 1e-6, h, nullptr);
      const double z = reference(r, P, y);  // no cut: 1 or beyond
      const double viol = r.cover ? 1.0 - z : z - 1.0;
      if (found) {
        ++cuts;
        wrong += cut_off(r, h) > 0;
        off += !(std::abs(h.violation - viol) <= 1e-5 * std::max(1.0, std::abs(viol)));
      } else {
        ++none;
        off += viol > 1e-5;
      }
      if (less.count() > 0 && hull_separate(r, less, y.data(), 1e-6, h, nullptr)) control_point += cut_off(r, h) > 0;
      if (hull_separate(r, P, y.data(), 1e-6, h, nullptr, false)) control_side += cut_off(r, h) > 0;
    }
  }
  std::printf("  %lld rows, %lld cuts (%lld wrong), %lld points inside, %lld not the most violated; controls: %lld wrong cuts "
              "without one point of the list, %lld with the LP's own side\n", rows, cuts, wrong, none, off, control_point, control_side);
  CHECK(rows > 500);
  CHECK(cuts > 1000);
  CHECK(none > 50);
  CHECK_EQ(wrong, 0LL);
  CHECK_EQ(off, 0LL);
  CHECK(control_point > 0);
  CHECK(control_side > 0);
}

TEST(row_hull_detection) {
  ModelBuilder b;
  std::vector<Index> x;
  for (int j = 0; j < 8; ++j) x.push_back(b.add_col("x" + std::to_string(j), 1.0, 0.0, 3.0, VarType::Integer));
  const Index neg = b.add_col("neg", 1.0, -1.0, 3.0, VarType::Integer);
  const Index s = b.add_col("s", 1.0, 0.0, 100.0), f = b.add_col("free", 1.0, -kInf, kInf);
  auto row = [&](const char* name, double lo, double up, std::vector<std::pair<Index, double>> terms) {
    const Index i = b.add_row(name, lo, up);
    for (const auto& [j, a] : terms) b.add_coef(i, j, a);
    return i;
  };
  std::vector<Index> cover, pack;
  cover.push_back(row("cover", 7.0, kInf, {{x[0], 3.0}, {x[1], 3.0}, {x[2], 5.0}}));
  cover.push_back(row("negated", -kInf, -7.0, {{x[3], -3.0}, {x[4], -3.0}, {x[5], -5.0}}));  // the same small problem
  cover.push_back(row("slack", 7.0, kInf, {{x[0], 3.0}, {x[1], 3.0}, {x[2], 5.0}, {s, 2.0}}));
  pack.push_back(row("pack", -kInf, 7.0, {{x[0], 3.0}, {x[1], 3.0}, {x[2], 5.0}}));
  pack.push_back(row("pack_loose_cont", -kInf, 7.0, {{x[0], 3.0}, {x[1], 3.0}, {x[2], 5.0}, {s, 1.0}}));
  row("pack_cont", -kInf, 7.0, {{x[0], 3.0}, {x[1], 3.0}, {x[2], 5.0}, {s, -1.0}});
  row("mixed_signs", 7.0, kInf, {{x[0], 3.0}, {x[1], 3.0}, {x[2], -5.0}});
  row("one_class", 7.0, kInf, {{x[0], 3.0}, {x[1], 3.0}, {x[2], 3.0}});
  row("no_pair", 7.0, kInf, {{x[0], 3.0}, {x[1], 4.0}, {x[2], 5.0}});
  row("seven", 20.0, kInf, {{x[0], 3.0}, {x[1], 4.0}, {x[2], 5.0}, {x[3], 6.0}, {x[4], 7.0}, {x[5], 8.0}, {x[6], 9.0}, {x[7], 9.0}});
  const Index low = row("negative_bound", 7.0, kInf, {{x[0], 3.0}, {x[1], 3.0}, {neg, 5.0}});
  row("free_cont", 7.0, kInf, {{x[0], 3.0}, {x[1], 3.0}, {x[2], 5.0}, {f, 1.0}});
  row("redundant", 0.0, kInf, {{x[0], 3.0}, {x[1], 3.0}, {x[2], 5.0}});
  row("infeasible", 100.0, kInf, {{x[0], 3.0}, {x[1], 3.0}, {x[2], 5.0}});
  b.model().sense = ObjSense::Minimize;
  const MipProblem p = make_problem(b.build());
  const HullRows rows = find_hull_rows(p);
  std::vector<Index> got_cover, got_pack;
  for (const HullSide& h : rows.sides) (rows.patterns[h.pattern].row.cover ? got_cover : got_pack).push_back(h.row);
  CHECK(got_cover == cover);
  CHECK(got_pack == pack);
  CHECK_EQ(rows.patterns.size(), static_cast<size_t>(3));  // the pack rows and the first two cover rows share theirs
  CHECK(find_hull_rows(p, 4.0).sides.empty());             // boxes above the limit
  bool accepted = false;
  for (const HullSide& h : find_hull_rows(p, kHullMaxBox, true).sides) accepted = accepted || h.row == low;
  CHECK(accepted);  // the control of the next test does what it says
}

TEST(row_hull_model_cuts_valid) {
  std::mt19937 rng(9760002);
  Tally good, control;
  for (int t = 0; t < iters(1500); ++t) {
    const MipProblem p = make_problem(random_model(rng, false, t % 3 == 0));
    check_model(p, find_hull_rows(p), vertices(rng, p, 4), good);
    const MipProblem q = make_problem(random_model(rng, true));
    check_model(q, find_hull_rows(q), vertices(rng, q, 4), good);
    check_model(q, find_hull_rows(q, kHullMaxBox, true), vertices(rng, q, 4), control);
  }
  std::printf("  %lld row sides (classes 2: %lld, 3: %lld, 4: %lld, 5: %lld, 6: %lld), %lld small LPs, %lld cuts (%lld with a slack "
              "part), %lld wrong; control with negative lower bounds: %lld cuts, %lld wrong\n",
              good.sides, good.classes[2], good.classes[3], good.classes[4], good.classes[5], good.classes[6], good.lps, good.cuts,
              good.slack_cuts, good.wrong_cuts, control.cuts, control.wrong_cuts);
  for (int k = 2; k <= HullRow::kMaxClasses; ++k) CHECK(good.classes[k] > 50);
  CHECK(good.cuts > 500);
  CHECK(good.slack_cuts > 100);
  CHECK_EQ(good.wrong_cuts, 0LL);
  CHECK(control.wrong_cuts > 0);
}

TEST(row_hull_cut_loop_and_solve_against_enumeration) {
  HullOverride on(1);
  std::mt19937 rng(9760003);
  const RowHullCounts before = row_hull_counts();
  int cuts = 0, hull = 0, bad = 0, optimal = 0, infeasible = 0;
  for (int t = 0; t < iters(150); ++t) {
    const Model m = random_model(rng);
    const MipProblem p = make_problem(m);
    const double best = enumerate_optimum(p);
    // The cut loop with this separator alone: its cuts over the rounds (on their own LP points).
    DualSimplex lp;
    lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
    CutLoopOptions o;
    o.gomory = o.cover = o.mir = o.clique = o.mcf = false;
    o.row_hull = true;
    o.stall_rounds = 100;
    Logger log(0);
    Timer timer;
    std::vector<Cut> made;
    cut_loop(p, lp, o, log, timer, kInf, &made);
    for (const Cut& c : made) {
      ++cuts;
      hull += std::string(c.origin) == "rowhull";
      std::vector<double> cost(static_cast<size_t>(p.num_cols()), 0.0);
      for (size_t k = 0; k < c.idx.size(); ++k) cost[static_cast<size_t>(c.idx[k])] -= c.val[k];
      double worst = -kInf;
      enumerate_ints(p, [&](const std::vector<double>& x) {
        const double v = solve_fixed(p, x, cost);
        if (v < kInf) worst = std::max(worst, -v - c.rhs);
      });
      bad += worst > 1e-6 * std::max(1.0, std::abs(c.rhs));
    }
    for (const bool presolve : {false, true}) {
      SolverParams params = quiet();
      params.presolve = presolve;
      const SolveResult r = solve(m, params);
      if (best == kInf) {
        CHECK(r.status == Status::Infeasible);
        ++infeasible;
      } else {
        CHECK(r.status == Status::Optimal);
        CHECK_NEAR(r.objective, best, 1e-6 * std::max(1.0, std::abs(best)));
        ++optimal;
      }
    }
  }
  const RowHullCounts after = row_hull_counts();
  std::printf("  %d cuts from the loops (%d of this separator), %d wrong; %d solves optimal, %d infeasible; all loops: %lld row "
              "sides, %lld cuts, %lld in the final LPs\n", cuts, hull, bad, optimal, infeasible, after.accepted() - before.accepted(),
              after.cuts - before.cuts, after.final_cuts - before.final_cuts);
  CHECK(hull > 50);
  CHECK_EQ(bad, 0);
  CHECK(optimal > 100);
  CHECK(after.final_cuts > before.final_cuts);
}

TEST(row_hull_no_row_no_change) {
  // Seven different coefficients or both signs in every row: nothing qualifies, and the search is the one without the
  // switch.
  std::mt19937 rng(9760004);
  long long nodes = 0;
  for (int t = 0; t < iters(6); ++t) {
    ModelBuilder b;
    const int n = 35;
    for (int j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), -(20.0 + j + pick(rng, 0, 6)), 0.0, 1.0, VarType::Binary);
    for (int r = 0; r < 5; ++r) {
      const Index row = b.add_row("r" + std::to_string(r), -kInf, r < 3 ? pick(rng, 300, 400) : pick(rng, 15, 30));
      for (int j = 0; j < n; ++j) b.add_coef(row, j, r < 3 ? 15.0 + (j * (r + 3)) % n + pick(rng, 0, 9) / 10.0 : (j % 2 ? -3.0 : 4.0 + 3 * (j % 3)));
    }
    b.model().sense = ObjSense::Minimize;
    const Model m = b.build();
    SolverParams params = quiet();
    params.presolve = false;  // which could turn a row into one that qualifies
    const RowHullCounts c0 = row_hull_counts();
    SolveResult r[2];
    for (int mode = 0; mode < 2; ++mode) {
      HullOverride set(mode);
      r[mode] = solve(m, params);
    }
    CHECK_EQ(row_hull_counts().accepted(), c0.accepted());
    CHECK(r[0].status == Status::Optimal && r[1].status == Status::Optimal);
    CHECK_EQ(r[0].objective, r[1].objective);
    CHECK_EQ(r[0].stats.nodes, r[1].stats.nodes);
    CHECK_EQ(r[0].stats.lp_iterations, r[1].stats.lp_iterations);
    CHECK_EQ(r[0].stats.work, r[1].stats.work);
    nodes += r[0].stats.nodes;
  }
  std::printf("  %lld nodes in both arms\n", nodes);
  CHECK(nodes > 100);
}
