// MILP_VI_AGG and MILP_VI_PROP (T-0967; 1 since T-1210, and off): variable bounds merged over cliques (presolve/vi_agg.hpp)
// and rows propagated with variable implications (presolve/vi_prop.hpp). Small cases by hand, small generated models against every
// point they have, and the presolve and the solver around them with the switches on and off. The controls
// (MILP_DEBUG_VI) make the merged row, or what an implication adds to a row, too strong: the same checks then fail.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/heuristics/submip.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/presolve/vi_agg.hpp"
#include "milp/presolve/vi_prop.hpp"
#include "milp/search/branch_and_bound.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Terms = std::vector<std::pair<int, double>>;

// A model by its columns and rows, so that a test can enumerate it.
struct Sys {
  struct Col {
    double cost = 0.0, lb = 0.0, ub = 1.0;
    bool integer = true;
  };
  struct Row {
    double lb = 0.0, ub = 0.0;
    Terms a;
  };
  std::vector<Col> cols;
  std::vector<Row> rows;

  int col(double cost, double lb, double ub, bool integer = true) {
    cols.push_back({cost, lb, ub, integer});
    return static_cast<int>(cols.size()) - 1;
  }
  int binary(double cost = 1.0) { return col(cost, 0.0, 1.0); }
  int row(double lb, double ub, Terms a) {
    rows.push_back({lb, ub, std::move(a)});
    return static_cast<int>(rows.size()) - 1;
  }
  Model model() const {
    ModelBuilder b;
    for (size_t j = 0; j < cols.size(); ++j) {
      b.add_col("c" + std::to_string(j), cols[j].cost, cols[j].lb, cols[j].ub,
                cols[j].integer ? VarType::Integer : VarType::Continuous);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      b.add_row("r" + std::to_string(i), rows[i].lb, rows[i].ub);
      for (const auto& [j, v] : rows[i].a) b.add_coef(static_cast<Index>(i), j, v);
    }
    return b.build();
  }
  double objective(const std::vector<double>& x) const {
    double z = 0.0;
    for (size_t j = 0; j < cols.size(); ++j) z += cols[j].cost * x[j];
    return z;
  }
};

MipProblem problem(const Sys& s) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(s.model(), &p));
  return p;
}

double activity(const Terms& a, const std::vector<double>& x) {
  double sum = 0.0;
  for (const auto& [j, v] : a) sum += v * x[j];
  return sum;
}

bool feasible(const Sys& s, const std::vector<double>& x) {
  return std::all_of(s.rows.begin(), s.rows.end(), [&](const Sys::Row& r) {
    const double v = activity(r.a, x);
    return v >= r.lb - 1e-9 && v <= r.ub + 1e-9;
  });
}

// Every point of the box in the given steps, by column kind: a binary, another integer, a continuous column.
template <class F>
void grid(const Sys& s, double binary_step, double integer_step, double continuous_step, F&& f) {
  std::vector<double> x(s.cols.size()), step(s.cols.size());
  for (size_t j = 0; j < s.cols.size(); ++j) {
    const Sys::Col& c = s.cols[j];
    x[j] = c.lb;
    step[j] = !c.integer ? continuous_step : (c.lb == 0.0 && c.ub == 1.0 ? binary_step : integer_step);
  }
  for (;;) {
    f(x);
    size_t k = 0;
    while (k < x.size() && x[k] + step[k] > s.cols[k].ub + 1e-9) x[k] = s.cols[k].lb, ++k;
    if (k == x.size()) return;
    x[k] += step[k];
  }
}

struct Rng {
  std::mt19937 g;
  explicit Rng(unsigned seed) : g(seed) {}
  int pick(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(g); }
  double sign() { return pick(0, 1) ? 1.0 : -1.0; }
};

// 3 to 5 binaries of which some conflict, 1 or 2 further columns y that they bound (now and then a binary y), and one to
// three rows over all of them. Integer data, so that the points of the grid say all. continuous: y may be one.
Sys random_system(Rng& r, bool continuous) {
  Sys s;
  const int n = r.pick(3, 5), k = r.pick(1, 2);
  std::vector<char> up(n);  // x_j takes part in the cliques at this value
  for (int j = 0; j < n; ++j) s.binary(r.pick(-4, 4)), up[j] = r.pick(0, 4) > 0;
  // Literal j true counts +1: x_j, or 1 - x_j.
  const auto lit = [&](int j, double v, Terms& a, double& side) {
    a.push_back({j, up[j] ? v : -v});
    if (!up[j]) side -= v;
  };
  const int cliques = r.pick(1, 2);
  for (int q = 0; q < cliques; ++q) {
    Terms a;
    double side = 1.0;
    const double w = r.pick(0, 3) ? 1.0 : 3.0;
    if (w > 1.0) side = 5.0;  // 3 t_1 + 3 t_2 <= 5
    for (int j = 0; j < n; ++j) {
      if (r.pick(0, 3)) lit(j, w, a, side);
    }
    if (a.size() > 1) s.row(r.pick(0, 5) || w > 1.0 ? -kInf : side, side, a);
  }
  for (int t = 0; t < k; ++t) {
    const int kind = r.pick(0, 5);
    const bool bin = kind == 0;
    const double lo = bin ? 0.0 : r.pick(-2, 2), hi = bin ? 1.0 : lo + r.pick(2, 5);
    const int y = s.col(r.pick(-4, 4), lo, hi, bin || !continuous || r.pick(0, 1));
    for (const bool lower : {true, false}) {
      if (r.pick(0, 3) == 0) continue;
      for (int j = 0; j < n; ++j) {
        if (r.pick(0, 4) == 0) continue;
        // y >= lo + (rise) t, or y <= hi - (rise) t, times a scale of either sign.
        const double rise = r.pick(1, static_cast<int>(hi - lo) + (r.pick(0, 7) == 0 ? 1 : 0));
        const bool t1 = r.pick(0, 7) ? up[j] != 0 : up[j] == 0;
        const double sc = r.sign() * r.pick(1, 3);
        const double coef = (lower ? -rise : rise) * (t1 ? 1.0 : -1.0);
        const double side = (lower ? lo : hi) + (t1 ? 0.0 : (lower ? rise : -rise));
        double rl = lower ? side : -kInf, ru = lower ? kInf : side;
        if (r.pick(0, 9) == 0) (lower ? ru : rl) = side + (lower ? 1.0 : -1.0) * r.pick(1, 6);  // a second side
        if (sc < 0.0) std::swap(rl, ru);
        s.row(rl * sc, ru * sc, {{y, sc}, {j, coef * sc}});
      }
    }
  }
  const int m = r.pick(1, 3), all = static_cast<int>(s.cols.size());
  for (int i = 0; i < m; ++i) {
    Terms a;
    double least = 0.0, most = 0.0;
    for (int j = 0; j < all; ++j) {
      if (r.pick(0, 4) == 0) continue;
      const double v = r.sign() * r.pick(1, 5);
      a.push_back({j, v});
      least += std::min(v * s.cols[j].lb, v * s.cols[j].ub);
      most += std::max(v * s.cols[j].lb, v * s.cols[j].ub);
    }
    const double b = std::floor(least + (most - least) * r.pick(1, 7) / 10.0);
    if (r.pick(0, 1)) {
      s.row(-kInf, b, a);
    } else {
      s.row(least + most - b, kInf, a);
    }
  }
  return s;
}

SolverParams quiet(unsigned seed = 1) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.seed = seed;
  p.time_limit = 60.0;
  p.mip_rel_gap = 0.0;
  p.mip_abs_gap = 1e-9;
  return p;
}

// The merged row as a Sys::Row.
Sys::Row merged_row(const ViMerge& g) {
  Sys::Row r;
  r.lb = g.lower ? g.side : -kInf;
  r.ub = g.lower ? kInf : g.side;
  r.a.push_back({g.col, g.scale});
  for (const auto& [j, v] : g.terms) r.a.push_back({j, v});
  return r;
}

bool holds(const Sys::Row& r, const std::vector<double>& x, double tol = 1e-9) {
  const double v = activity(r.a, x);
  return v >= r.lb - tol && v <= r.ub + tol;
}

// The coefficient of column j in a merge's row.
double term(const ViMerge& g, int j) {
  for (const auto& [k, v] : g.terms) {
    if (k == j) return v;
  }
  return 0.0;
}

// The side of row i that merge g replaces: the row's lower one?
bool replaces_lower(const Sys& s, const ViMerge& g, Index i) {
  double ay = 0.0;
  for (const auto& [j, v] : s.rows[i].a) {
    if (j == g.col) ay = v;
  }
  return (ay > 0.0) == g.lower;
}

// Points of the LP relaxation, over the merge's columns alone, that meet the merged row and not a side that it replaces.
long long missed_sides(const Sys& s, const ViMerge& g) {
  Sys t;
  std::map<int, int> at;
  Sys::Row in = merged_row(g);
  for (auto& [j, v] : in.a) j = at[j] = t.col(0.0, s.cols[j].lb, s.cols[j].ub, s.cols[j].integer);
  std::vector<Sys::Row> old;
  for (const Index i : g.rows) {
    Sys::Row o1 = s.rows[i];
    const bool lower = replaces_lower(s, g, i);
    (lower ? o1.ub : o1.lb) = lower ? kInf : -kInf;  // the replaced side alone
    for (auto& [j, v] : o1.a) j = at.at(j);
    old.push_back(o1);
  }
  long long miss = 0;
  grid(t, 0.5, s.cols[g.col].integer && s.cols[g.col].ub - s.cols[g.col].lb > 1.0 ? 0.25 : 0.5, 0.25,
       [&](const std::vector<double>& x) {
         if (!holds(in, x)) return;
         for (const Sys::Row& o1 : old) miss += !holds(o1, x);
       });
  return miss;
}

// s with the merges made: the replaced sides gone, the merged rows added.
Sys with_merges(const Sys& s, const std::vector<ViMerge>& merges) {
  Sys t = s;
  for (const ViMerge& g : merges) {
    for (const Index i : g.rows) {
      const bool lower = replaces_lower(s, g, i);
      (lower ? t.rows[i].lb : t.rows[i].ub) = lower ? -kInf : kInf;
    }
    t.rows.push_back(merged_row(g));
  }
  return t;
}

// 4 to 6 binaries of which some conflict (one or two cliques over some of them each, now and then rows of two), and 1 or 2
// targets y that they imply: rows t_j <= u with literals t_j and u of either value. Some rows are none of the admitted
// kind: another coefficient, a side moved by half or all of it, a second side, an equation, a scale; and some y are no
// binary: an integer up to 2 or, with `continuous`, a continuous column. One or two rows over all of them.
Sys binary_system(Rng& r, bool continuous) {
  Sys s;
  const int n = r.pick(4, 6), k = r.pick(1, 2);
  std::vector<char> up(n);
  for (int j = 0; j < n; ++j) s.binary(r.pick(-4, 4)), up[j] = r.pick(0, 4) > 0;
  const auto clique = [&](const std::vector<int>& of) {
    Terms a;
    double side = 1.0;
    for (const int j : of) a.push_back({j, up[j] ? 1.0 : -1.0}), side -= up[j] ? 0.0 : 1.0;
    if (a.size() > 1) s.row(-kInf, side, a);
  };
  const int cliques = r.pick(1, 2);
  for (int q = 0; q < cliques; ++q) {
    std::vector<int> of;
    for (int j = 0; j < n; ++j) {
      if (r.pick(0, 4)) of.push_back(j);
    }
    if (r.pick(0, 2)) {
      clique(of);
    } else {  // pair by pair, now and then with one missing
      for (size_t u = 0; u < of.size(); ++u) {
        for (size_t v = u + 1; v < of.size(); ++v) {
          if (r.pick(0, 9)) clique({of[u], of[v]});
        }
      }
    }
  }
  for (int t = 0; t < k; ++t) {
    const int kind = r.pick(0, 9);
    const int y = s.col(r.pick(-1, 6), 0.0, kind == 0 ? 2.0 : 1.0, !continuous || kind != 1);
    const bool yup = r.pick(0, 3) > 0, sides = r.pick(0, 3) == 0;  // sides: half its rows have a second one
    for (int j = 0; j < n; ++j) {
      if (r.pick(0, 5) == 0) continue;
      const bool t1 = r.pick(0, 11) ? up[j] != 0 : up[j] == 0;
      // u - w t >= lo, u = y or 1 - y, t = x or 1 - x
      double w = 1.0, lo = 0.0, hi = kInf;
      switch (r.pick(0, 11)) {
        case 0: w = 0.5; break;
        case 1: w = 1.5; break;
        case 2: lo = -0.5; break;
        case 3: lo = -1.0; break;
        case 4: hi = r.pick(0, 1); break;
        default: hi = sides && r.pick(0, 1) ? 1.0 : kInf; break;
      }
      const double sc = r.sign() * r.pick(1, 3), moved = (yup ? 0.0 : 1.0) - (t1 ? 0.0 : w);
      double rl = (lo - moved) * sc, ru = hi == kInf ? sc * kInf : (hi - moved) * sc;
      if (sc < 0.0) std::swap(rl, ru);
      s.row(rl, ru, {{y, yup ? sc : -sc}, {j, (t1 ? -w : w) * sc}});
    }
  }
  const int m = r.pick(1, 2), all = static_cast<int>(s.cols.size());
  for (int i = 0; i < m; ++i) {
    Terms a;
    double most = 0.0;
    for (int j = 0; j < all; ++j) {
      if (r.pick(0, 3) == 0) continue;
      a.push_back({j, static_cast<double>(r.pick(1, 5))});
      most += a.back().second;
    }
    if (a.size() > 1) s.row(std::floor(most * r.pick(1, 4) / 10.0), kInf, a);
  }
  return s;
}

// The options of the early step (T-1046) as the presolve sets them, but for what it knows of the model.
ViAggOptions early_options() {
  ViAggOptions o;
  o.binary_targets = o.grow = true;
  o.row_worth = 2400;
  return o;
}

ViAggResult merges(const Sys& s, ViAggOptions o = {}) { return find_vi_merges(problem(s), o); }
ViPropResult propagated(const Sys& s, ViPropOptions o = {}) { return vi_propagate(problem(s), o); }

}  // namespace

TEST(vi_agg_by_hand) {
  // y >= 3 x0, y >= 5 x1, y >= 2 x2 with x0 + x1 + x2 <= 1:  y - 3 x0 - 5 x1 - 2 x2 >= 0.
  const auto base = [](double clique = 1.0) {
    Sys s;
    for (int j = 0; j < 3; ++j) s.binary();
    s.col(1.0, 0.0, 10.0, false);
    s.row(-kInf, clique, {{0, 1.0}, {1, 1.0}, {2, 1.0}});
    s.row(0.0, kInf, {{3, 1.0}, {0, -3.0}});
    s.row(0.0, kInf, {{3, 1.0}, {1, -5.0}});
    s.row(0.0, kInf, {{3, 1.0}, {2, -2.0}});
    return s;
  };
  {
    const ViAggResult r = merges(base());
    REQUIRE(r.merges.size() == 1);
    const ViMerge& g = r.merges[0];
    CHECK(g.col == 3 && g.lower && g.scale == 1.0 && g.side == 0.0);
    CHECK(term(g, 0) == -3.0 && term(g, 1) == -5.0 && term(g, 2) == -2.0);
    CHECK(g.gone == 3 && g.rows == (std::vector<Index>{2, 1, 3}));  // by what they ask, the largest first
    CHECK(r.bound_rows == 3 && r.sides == 1 && r.merged_lower == 1 && r.merged_upper == 0 && r.gone == 3);
  }
  CHECK(merges(base(2.0)).merges.empty());  // no two of them conflict
  {  // the clique from the caller, x0 and x1 alone: the third row stays
    const std::vector<std::pair<Index, Index>> pair{{1, 3}};
    ViAggOptions o;
    o.conflicts = &pair;
    const ViAggResult r = merges(base(2.0), o);
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].rows == (std::vector<Index>{2, 1}) && r.merges[0].terms.size() == 2);
  }
  {  // y's own bound inside the implied ones: 1 + 2 x0 + 4 x1 + 1 x2
    Sys s = base();
    s.cols[3].lb = 1.0;
    const ViAggResult r = merges(s);
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].side == 1.0 && term(r.merges[0], 0) == -2.0 && term(r.merges[0], 1) == -4.0 &&
          term(r.merges[0], 2) == -1.0);
    s.cols[3].lb = 3.0;  // x0's and x2's rows ask for nothing beyond it: one row is left, no merge
    CHECK(merges(s).merges.empty());
    s.cols[3].lb = -kInf;  // without a bound the other value of x has none either
    CHECK(merges(s).merges.empty());
    s = base();
    s.cols[3].lb = -1.0;  // y >= 0 at x = 0 is more than y >= -1: these rows are no implications
    CHECK(merges(s).merges.empty());
  }
  {  // upper bounds, one row negated and scaled: y <= 10 - 4 x0, -2 y >= -20 + 12 x1; in the second row's units
    Sys s;
    s.binary(), s.binary(), s.col(-1.0, 0.0, 10.0, false);
    s.row(-kInf, 1.0, {{0, 1.0}, {1, 1.0}});
    s.row(-kInf, 10.0, {{2, 1.0}, {0, 4.0}});
    s.row(-20.0, kInf, {{2, -2.0}, {1, -12.0}});
    const ViAggResult r = merges(s);
    REQUIRE(r.merges.size() == 1);
    const ViMerge& g = r.merges[0];
    CHECK(!g.lower && g.scale == 2.0 && g.side == 20.0 && term(g, 0) == 8.0 && term(g, 1) == 12.0);
    CHECK(g.stretch == 2.0 && r.merged_upper == 1);
  }
  {  // a literal at 0: y >= 4 (1 - x1), and x0 <= x1 says x0 and 1 - x1 conflict:  y - 3 x0 + 4 x1 >= 4
    Sys s;
    s.binary(), s.binary(), s.col(1.0, 0.0, 10.0, false);
    s.row(-kInf, 0.0, {{0, 1.0}, {1, -1.0}});
    s.row(0.0, kInf, {{2, 1.0}, {0, -3.0}});
    s.row(4.0, kInf, {{2, 1.0}, {1, 4.0}});
    const ViAggResult r = merges(s);
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].side == 4.0 && term(r.merges[0], 0) == -3.0 && term(r.merges[0], 1) == 4.0);
  }
  {  // an integer y: 2 y >= 3 x0 is y >= 2 x0
    Sys s = base();
    s.cols[3].integer = true;
    s.rows[1].a = {{3, 2.0}, {0, -3.0}};
    const ViAggResult r = merges(s);
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].scale == 2.0 && term(r.merges[0], 0) == -4.0 && term(r.merges[0], 1) == -10.0);
  }
  {  // a row with another side does not go; an equation is left alone; with one row to go there is no merge
    Sys s = base();
    s.rows[2].ub = 7.0;
    const ViAggResult r = merges(s);
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].rows.size() == 3 && r.merges[0].gone == 2);
    s.rows[1].ub = 7.0;
    CHECK(merges(s).merges.empty());
    s = base();
    s.rows[1].ub = 0.0;
    CHECK(merges(s).merges.size() == 1 && merges(s).merges[0].rows.size() == 2);
  }
  {  // coefficients of y a factor of 1e4 apart: not in one row
    Sys s = base();
    s.rows[1].a = {{3, 1e4}, {0, -3e4}};
    const ViAggResult r = merges(s);
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].rows == (std::vector<Index>{2, 3}));
  }
  {  // a second, weaker row with a member's literal goes with it
    Sys s = base();
    s.row(0.0, kInf, {{3, 1.0}, {1, -4.0}});
    const ViAggResult r = merges(s);
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].gone == 4 && term(r.merges[0], 1) == -5.0 && r.merges[0].terms.size() == 3);
  }
  {  // binaries: x0 <= x3, x1 <= x3, x2 <= x3 with a clique: x0 + x1 + x2 <= x3, on the second level alone
    Sys s = base();
    s.cols[3] = {1.0, 0.0, 1.0, true};
    for (int i = 1; i <= 3; ++i) s.rows[i].a[1].second = -1.0;
    CHECK(merges(s).merges.empty());
    ViAggOptions o;
    o.binary_targets = true;
    CHECK(merges(base(), o).merges.empty());
    const ViAggResult r = merges(s, o);
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].col == 3 && r.merges[0].gone == 3 && r.merges[0].terms.size() == 3);
  }
  {  // the allowances go on in the new row's units
    Sys s = base();
    s.rows[2].a = {{3, 2.0}, {1, -10.0}};
    const std::vector<double> carry{0.0, 3e-7, 1e-7, 0.0};
    ViAggOptions o;
    o.carry = &carry;
    const ViAggResult r = merges(s, o);
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].carry == 6e-7 && r.merges[0].stretch == 2.0 && r.merges[0].round < 1e-13);
  }
  {  // a limit of no work: nothing, and it says so
    ViAggOptions o;
    o.work_limit = 1;
    const ViAggResult r = merges(base(), o);
    CHECK(r.stopped && r.merges.empty());
  }
}

// Every feasible point meets every merged row, and a point of the LP relaxation that meets a merged row and y's bound meets
// the sides it replaces. The control: with the row made too strong the first fails.
TEST(vi_agg_enumeration) {
  long long merged = 0, binary = 0, wrong[2] = {}, points = 0;
  for (int it = 0; it < 4000; ++it) {
    Rng rng(9670000u + static_cast<unsigned>(it));
    const Sys s = random_system(rng, true);
    std::vector<std::vector<double>> good;
    for (int broken = 0; broken < 2; ++broken) {
      const milp_test::ScopedEnv env("MILP_DEBUG_VI", broken ? "1" : "0");
      for (const bool targets : {false, true}) {
        ViAggOptions o;
        o.binary_targets = targets;
        o.grow = it % 3 == 0;
        const ViAggResult r = merges(s, o);
        if (r.merges.empty()) continue;
        if (good.empty()) {
          grid(s, 1.0, 1.0, 0.5, [&](const std::vector<double>& x) {
            if (feasible(s, x)) good.push_back(x);
          });
        }
        points += static_cast<long long>(good.size());
        for (const ViMerge& g : r.merges) {
          const Sys::Row row = merged_row(g);
          const bool bad = std::any_of(good.begin(), good.end(), [&](const std::vector<double>& x) { return !holds(row, x); });
          wrong[broken] += bad;
          if (broken) continue;
          CHECK(!bad);
          CHECK(g.gone >= 2);
          ++(targets ? binary : merged);
          CHECK_EQ(missed_sides(s, g), 0);
        }
      }
    }
  }
  std::printf("  %lld merged rows, %lld of binaries, %lld points; wrong as it is %lld, with the row too strong %lld\n", merged,
              binary, points, wrong[0], wrong[1]);
  CHECK(merged > 500 && binary > 50);
  CHECK_EQ(wrong[0], 0);
  CHECK(wrong[1] > 200);
}

// MILP_VI_BINARY_EARLY (T-1046): the priced scan of the rows of two binaries.
TEST(vi_binary_early_by_hand) {
  // x0, x1, x2 <= y (column n) with x0 + ... <= 1, for n literals.
  const auto base = [](int n = 3, double clique = 1.0) {
    Sys s;
    Terms all;
    for (int j = 0; j < n; ++j) s.binary(), all.push_back({j, 1.0});
    s.binary();
    s.row(-kInf, clique, all);
    for (int j = 0; j < n; ++j) s.row(0.0, kInf, {{n, 1.0}, {j, -1.0}});
    return s;
  };
  {  // 3 rows of two entries for one of four
    const ViAggResult r = merges(base(), early_options());
    REQUIRE(r.merges.size() == 1);
    const ViMerge& g = r.merges[0];
    CHECK(g.col == 3 && g.lower && g.scale == 1.0 && g.side == 0.0 && g.terms.size() == 3 && g.gone == 3);
    CHECK(term(g, 0) == -1.0 && term(g, 1) == -1.0 && term(g, 2) == -1.0);
    CHECK(r.best_rows == 2 && r.gone == 3 && r.entries == 2 && r.adding == 0 && r.unpaid == 0);
    CHECK(!r.too_dear && !r.stopped && r.work > 0 && r.work <= 2 * 2400);
  }
  {  // what a row is worth: nothing scanned below a pass over the entries, and what the scan cost is paid back or dropped
    ViAggOptions o = early_options();
    o.row_worth = 1;
    ViAggResult r = merges(base(), o);
    CHECK(r.too_dear && r.merges.empty() && r.cliques == 0 && r.best_rows == 2 && r.gone == 0);
    // The clique is missing x2: one row fewer where two were the best case.
    Sys s = base();
    s.rows[0].a.pop_back();
    r = merges(s, early_options());
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].terms.size() == 2 && r.gone == 2 && r.best_rows == 2 && r.entries == 1);
    const long long scan = r.work;
    o.row_worth = scan;
    CHECK(merges(s, o).merges.size() == 1);
    o.row_worth = scan - 1;
    r = merges(s, o);
    CHECK(r.merges.empty() && r.unpaid == 1 && r.gone == 0 && r.entries == 0 && r.replaced == 0 && r.work == scan);
  }
  {  // five rows of which three have another side that stays: the merged row has six entries, the two that go four
    Sys s = base(5);
    for (int i = 1; i <= 3; ++i) s.rows[i].ub = 0.5;
    const ViAggResult r = merges(s, early_options());
    CHECK(r.merges.empty() && r.adding == 1 && r.unpaid == 0 && r.entries == 0);
    ViAggOptions o = early_options();
    o.row_worth = 0;
    CHECK(merges(s, o).merges.size() == 1);
  }
  {  // cliques that are not complete: two apart, then x0 - x1 - x2 where x0 and x2 may both be 1
    // x_a and x_b conflict, in a row of three: a row of the two alone would be one of the rows that merge.
    const auto pair = [](Sys& s, int a, int b) {
      const int z = s.binary();
      return s.row(-kInf, 1.0, {{a, 1.0}, {b, 1.0}, {z, 1.0}});
    };
    Sys s = base(4);
    s.rows[0].ub = 4.0;
    pair(s, 0, 1), pair(s, 2, 3);
    ViAggResult r = merges(s, early_options());
    CHECK(r.merges.size() == 2 && r.gone == 4 && r.largest == 2 && r.best_rows == 3);
    s = base();
    s.rows[0].ub = 3.0;
    pair(s, 0, 1), pair(s, 1, 2);
    r = merges(s, early_options());
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].terms.size() == 2 && term(r.merges[0], 1) == -1.0);
    // The third pair makes the clique, and breaking it (at most two of the row) takes it away.
    const int edge = pair(s, 0, 2);
    r = merges(s, early_options());
    CHECK(r.merges.size() == 1 && r.largest == 3 && r.gone == 3);
    s.rows[edge].ub = 2.0;
    r = merges(s, early_options());
    CHECK(r.merges.size() == 1 && r.largest == 2);
    CHECK(merges(base(3, 2.0), early_options()).merges.empty());
  }
  {  // literals at 0: x0 <= y, 1 - x1 <= y and x0 <= x1;  then x0 + y <= 1, x1 + y <= 1 and x0 + x1 <= 1
    Sys s;
    s.binary(), s.binary(), s.binary();
    s.row(-kInf, 0.0, {{0, 1.0}, {1, -1.0}});
    s.row(0.0, kInf, {{2, 1.0}, {0, -1.0}});
    s.row(1.0, kInf, {{2, 1.0}, {1, 1.0}});
    ViAggResult r = merges(s, early_options());
    REQUIRE(r.merges.size() == 1);
    CHECK(r.gone == 2 && missed_sides(s, r.merges[0]) == 0);
    s.rows = {{-kInf, 1.0, {{0, 1.0}, {1, 1.0}}}, {-kInf, 1.0, {{0, 1.0}, {2, 1.0}}}, {-kInf, 1.0, {{1, 1.0}, {2, 1.0}}}};
    r = merges(s, early_options());
    REQUIRE(r.merges.size() == 1);
    const Sys::Row row = merged_row(r.merges[0]);
    CHECK(holds(row, {1.0, 0.0, 0.0}) && holds(row, {0.0, 1.0, 0.0}) && holds(row, {0.0, 0.0, 1.0}));
    CHECK(!holds(row, {0.5, 0.5, 0.5}));
  }
  {  // coefficients next to 1: x0 <= 1.001 y still says y = 1, y >= x0 - 1 says nothing, 2 x0 <= y says x0 = 0
    Sys s = base();
    s.rows[1].a = {{3, 1.001}, {0, -1.0}};
    ViAggResult r = merges(s, early_options());
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].gone == 3 && missed_sides(s, r.merges[0]) == 0);
    s = base();
    s.rows[1].lb = -1.0;
    r = merges(s, early_options());
    REQUIRE(r.merges.size() == 1);
    CHECK(r.merges[0].gone == 2 && term(r.merges[0], 0) == 0.0);
    s = base();
    s.rows[1].a[1].second = -2.0;
    r = merges(s, early_options());
    REQUIRE(r.merges.size() == 1);
    CHECK(term(r.merges[0], 0) == -2.0 && missed_sides(s, r.merges[0]) == 0);
  }
  {  // domains next to a binary's: nothing
    const auto with = [&](auto&& change) {
      MipProblem p = problem(base());
      change(p);
      return find_vi_merges(p, early_options()).merges.size();
    };
    CHECK_EQ(with([](MipProblem&) {}), 1u);
    CHECK_EQ(with([](MipProblem& p) { p.col_ub[3] = 2.0; }), 0u);
    CHECK_EQ(with([](MipProblem& p) { p.col_ub[3] = 1.0 - 1e-9; }), 0u);
    CHECK_EQ(with([](MipProblem& p) { p.col_ub[3] = 1.0 + 1e-9; }), 0u);
    CHECK_EQ(with([](MipProblem& p) { p.col_lb[3] = 1e-9; }), 0u);
    CHECK_EQ(with([](MipProblem& p) { p.col_lb[3] = -1.0; }), 0u);
    CHECK_EQ(with([](MipProblem& p) { p.is_int[3] = 0; }), 0u);
    CHECK_EQ(with([](MipProblem& p) { p.is_int[0] = p.is_int[1] = 0; }), 0u);
  }
}

// The scan's ceiling where it is hard to keep: every literal is in many long cliques, so that growing a merge would read
// most of the table once for each member (12 times the limit here before the growth looked at it, 215 times on 10000
// columns).
TEST(vi_binary_early_scan_ceiling) {
  const int n = 1000, sets = 200;
  Rng rng(1);
  Sys s;
  for (int j = 0; j <= n; ++j) s.binary();
  std::vector<std::vector<char>> has(sets, std::vector<char>(n, 0));
  for (int q = 0; q < sets; ++q) {
    Terms a;
    for (int j = 0; j < n; ++j) {
      if (rng.pick(0, 1)) a.push_back({j, 1.0}), has[q][j] = 1;
    }
    s.row(-kInf, 1.0, a);
  }
  for (int j = 0; j < n; ++j) s.row(0.0, kInf, {{n, 1.0}, {j, -1.0}});
  const MipProblem p = problem(s);
  ViAggOptions o = early_options();
  {  // the ceiling by the rows: reached, kept, and by then no merge can be worth the scan
    const ViAggResult r = find_vi_merges(p, o);
    const long long limit = o.row_worth * r.best_rows;
    std::printf("  ceiling by the rows %lld: work %lld, %d merges dropped\n", limit, r.work, r.unpaid);
    CHECK(r.best_rows == n - 1 && r.stopped && r.work > limit && r.work <= limit + limit / 4);
    CHECK(r.merges.empty() && r.unpaid > 0);
  }
  {  // a lower one of the caller's: kept too, and what was found so far stays, a clique although its growth was cut short
    o.work_limit = 1000000;
    const ViAggResult r = find_vi_merges(p, o);
    std::printf("  ceiling of the caller's %lld: work %lld, %d merges\n", o.work_limit, r.work, static_cast<int>(r.merges.size()));
    CHECK(r.stopped && r.work > o.work_limit && r.work <= o.work_limit + o.work_limit / 4);
    REQUIRE(r.merges.size() == 1);
    const auto& t = r.merges[0].terms;
    CHECK(t.size() > static_cast<size_t>(n / 3) && r.unpaid == 0);
    long long apart = 0;
    for (size_t u = 0; u < t.size(); ++u) {
      for (size_t v = u + 1; v < t.size(); ++v) {
        bool both = false;
        for (int q = 0; q < sets && !both; ++q) both = has[q][t[u].first] && has[q][t[v].first];
        apart += !both;
      }
    }
    CHECK_EQ(apart, 0);
  }
}

// The merges of the priced scan on small systems, at any limit: the system with them made has the points of the system
// without, each merged row says what the sides it replaces say in the LP relaxation too, and the counts are those of the
// rows. The control: with the merged row too strong points are lost.
TEST(vi_binary_early_enumeration) {
  long long seen[5] = {}, points = 0, wrong[2] = {};
  for (int it = 0; it < 4000; ++it) {
    Rng rng(10460000u + static_cast<unsigned>(it));
    const Sys s = binary_system(rng, true);
    ViAggOptions o = early_options();
    if (it % 4 == 1) o.work_limit = rng.pick(50, 400);
    if (it % 4 == 2) o.row_worth = rng.pick(20, 300);
    for (int broken = 0; broken < 2; ++broken) {
      const milp_test::ScopedEnv env("MILP_DEBUG_VI", broken ? "1" : "0");
      const ViAggResult r = merges(s, o);
      if (!broken) seen[1] += r.too_dear, seen[2] += r.stopped, seen[3] += r.adding, seen[4] += r.unpaid;
      if (r.merges.empty()) continue;
      const Sys t = with_merges(s, r.merges);
      long long lost = 0, added = 0;
      grid(s, 1.0, 1.0, 0.5, [&](const std::vector<double>& x) {
        const bool a = feasible(s, x), b = feasible(t, x);
        lost += a && !b, added += b && !a, points += a;
      });
      wrong[broken] += lost > 0;
      if (broken) continue;
      CHECK_EQ(lost, 0);
      CHECK_EQ(added, 0);
      long long gone = 0, entries = 0;
      std::vector<char> used(s.rows.size(), 0);
      for (const ViMerge& g : r.merges) {
        const Sys::Col& y = s.cols[g.col];
        CHECK(y.integer && y.lb == 0.0 && y.ub == 1.0);
        CHECK_EQ(missed_sides(s, g), 0);
        long long away = 0;
        for (const Index i : g.rows) {
          CHECK(!used[i]);
          used[i] = 1;
          away += s.rows[i].lb == -kInf || s.rows[i].ub == kInf;
        }
        const long long fewer = 2 * away - static_cast<long long>(g.terms.size()) - 1;
        CHECK(away >= 2 && away == g.gone && fewer >= 0);
        gone += away, entries += fewer;
      }
      CHECK(gone == r.gone && entries == r.entries);
      const long long net = gone - static_cast<long long>(r.merges.size());
      CHECK(net <= r.best_rows && o.row_worth * net >= r.work);
      seen[0] += static_cast<long long>(r.merges.size());
    }
  }
  std::printf("  %lld merged rows, %lld points; no scan %lld, stopped %lld, more entries %lld, not paid %lld; systems wrong as "
              "it is %lld, with the row too strong %lld\n", seen[0], points, seen[1], seen[2], seen[3], seen[4], wrong[0],
              wrong[1]);
  CHECK(seen[0] > 1000 && seen[1] > 20 && seen[2] > 20 && seen[3] > 20 && seen[4] > 20);
  CHECK_EQ(wrong[0], 0);
  CHECK(wrong[1] > 200);
}

// The presolve with the step and a random mix of others: the optimum stays, its point goes back to a point of the model,
// and the step runs once at most, never beside MILP_VI_AGG=2.
TEST(vi_binary_early_presolve) {
  const Logger log(0);
  long long solved = 0, ran = 0, merged = 0, wrong[2] = {};
  for (int it = 0; it < 1500; ++it) {
    Rng rng(10461000u + static_cast<unsigned>(it));
    const Sys s = binary_system(rng, false);
    double best = kInf;
    grid(s, 1.0, 1.0, 1.0, [&](const std::vector<double>& x) {
      if (feasible(s, x)) best = std::min(best, s.objective(x));
    });
    const MipProblem p = problem(s);
    PresolveOptions o;
    o.vi_binary_early = true;
    o.vi_agg = it % 8 == 7 ? 2 : it % 2;
    o.vi_prop = it % 5 == 0 ? 3 : 0;
    o.clique_extension = rng.pick(0, 3) > 0;
    o.probing = rng.pick(0, 1) == 1;
    o.sparsify = rng.pick(0, 1) == 1;
    o.group_prop = rng.pick(0, 1) == 1;
    o.merge_items = rng.pick(0, 1) == 1;
    // Without these most of the small systems are gone before the step.
    o.dual_fixing = rng.pick(0, 2) == 0;
    o.dominated_cols = rng.pick(0, 2) == 0;
    for (int broken = 0; broken < 2; ++broken) {
      const milp_test::ScopedEnv env("MILP_DEBUG_VI", broken ? "1" : "0");
      const ViCounts c0 = Presolver::vi_total();
      Presolver pre;
      const PresolveStatus st = pre.run(p, o, log);
      REQUIRE(st != PresolveStatus::Unbounded);
      const ViCounts c1 = Presolver::vi_total();
      double got = kInf;
      if (st == PresolveStatus::Reduced) {
        SearchOptions so;
        so.check_resident = false;
        Timer timer;
        const MipResult r = branch_and_bound(pre.reduced(), quiet(), log, timer, so);
        if (r.has_solution) {
          const std::vector<double> x = pre.postsolve(r.x);
          got = s.objective(x);
          if (!broken) CHECK(p.max_violation(x) <= 1e-6);
        }
      }
      const bool bad = best == kInf ? got != kInf : !(std::abs(got - best) <= 1e-6);
      wrong[broken] += bad;
      if (broken) continue;
      CHECK(!bad);
      const long long runs = c1.early_runs - c0.early_runs;
      CHECK(runs <= (o.vi_agg == 2 ? 0 : 1));
      ran += runs, merged += c1.early_merged - c0.early_merged, solved += best < kInf;
    }
  }
  std::printf("  %lld with a point: %lld runs, %lld merged rows; wrong as it is %lld, with the row too strong %lld\n", solved,
              ran, merged, wrong[0], wrong[1]);
  CHECK(solved > 500 && ran > 200 && merged > 100);
  CHECK_EQ(wrong[0], 0);
  CHECK(wrong[1] > 20);
}

// The solver with the switch, alone and beside MILP_VI_AGG=1: the best point's objective, with one scan a solve. A sub-MIP's
// presolve has none.
TEST(vi_binary_early_solver) {
  long long merged = 0, wrong = 0;
  milp_test::ScopedEnv env;
  env.set("MILP_VI_PROP", "0").set("MILP_SUBMIP_PRESOLVE_NNZ", nullptr).set("MILP_DEBUG_VI", "0");
  for (int it = 0; it < 400; ++it) {
    Rng rng(10462000u + static_cast<unsigned>(it));
    const Sys s = binary_system(rng, false);
    const Model m = s.model();
    double best = kInf;
    grid(s, 1.0, 1.0, 1.0, [&](const std::vector<double>& x) {
      if (feasible(s, x)) best = std::min(best, s.objective(x));
    });
    const auto differs = [&](const char* agg, const char* early) {
      milp_test::ScopedEnv on("MILP_VI_AGG", agg);
      on.set("MILP_VI_BINARY_EARLY", early);
      const SolveResult r = solve(m, quiet());
      return r.status != (best == kInf ? Status::Infeasible : Status::Optimal) ||
             (best < kInf && !(std::abs(r.objective - best) <= 1e-6));
    };
    const ViCounts c0 = Presolver::vi_total();
    CHECK(!differs("1", "0"));
    CHECK_EQ(Presolver::vi_total().early_runs, c0.early_runs);
    for (const char* agg : {"0", "1"}) {
      const ViCounts c1 = Presolver::vi_total();
      CHECK(!differs(agg, "1"));
      const ViCounts c2 = Presolver::vi_total();
      CHECK(c2.early_runs <= c1.early_runs + 1);
      merged += c2.early_merged - c1.early_merged;
    }
    {
      const milp_test::ScopedEnv broken("MILP_DEBUG_VI", "1");
      wrong += differs("0", "1");
    }
    if (it >= 10 || best == kInf) continue;
    Sys big = s;
    Terms pad;
    for (int k = 0; k < 20000; ++k) pad.push_back({big.col(0.0, 0.0, 1.0, false), 1.0});
    big.row(-kInf, 1e8, std::move(pad));
    const MipProblem p = problem(big);
    const milp_test::ScopedEnv on("MILP_VI_BINARY_EARLY", "1");
    const ViCounts c3 = Presolver::vi_total();
    std::vector<double> x;
    REQUIRE(solve_sub_mip(p, p.col_lb, p.col_ub, best + 0.5, SubMipLimits{}, x));
    CHECK_NEAR(p.objective(x), best, 1e-6);
    CHECK_EQ(Presolver::vi_total().early_runs, c3.early_runs);
  }
  std::printf("  %lld merged rows; wrong with the row too strong %lld of 400\n", merged, wrong);
  CHECK(merged > 20);
  CHECK(wrong > 5);
}

// MILP_PRESOLVE_OFF=all leaves the rows that the two steps merge as they are, whatever their own switches say; each has a
// name of its own on that list (T-1213).
TEST(vi_presolve_off) {
  Sys s;
  const int x0 = s.binary(-3.0), x1 = s.binary(-4.0), x2 = s.binary(-5.0);
  const int y = s.col(1.0, 0.0, 10.0, false), b = s.binary(2.0);
  s.row(-kInf, 1.0, {{x0, 1.0}, {x1, 1.0}, {x2, 1.0}});
  s.row(0.0, kInf, {{y, 1.0}, {x0, -2.0}});
  s.row(0.0, kInf, {{y, 1.0}, {x1, -3.0}});
  s.row(0.0, kInf, {{y, 1.0}, {x2, -4.0}});
  s.row(0.0, kInf, {{b, 1.0}, {x0, -1.0}});
  s.row(0.0, kInf, {{b, 1.0}, {x1, -1.0}});
  s.row(0.0, kInf, {{b, 1.0}, {x2, -1.0}});
  const MipProblem p = problem(s);
  struct Case {
    const char* off;
    const char* own;  // the value of the two switches
    bool agg, early;
  };
  // Without the other reductions the small model still has its rows when the early step comes.
  const std::string others = "dual,dual_agg,dominated,aggregation,substitution,sparsify";
  const std::string no_agg = others + ",vi_agg", no_early = others + ",vi_binary_early";
  const Case cases[] = {{others.c_str(), nullptr, true, true},    {no_agg.c_str(), nullptr, false, true},
                        {no_early.c_str(), nullptr, true, false}, {"all", nullptr, false, false},
                        {"all", "1", false, false}};
  for (const Case& c : cases) {
    milp_test::ScopedEnv env("MILP_PRESOLVE_OFF", c.off);
    env.set("MILP_VI_AGG", c.own).set("MILP_VI_BINARY_EARLY", c.own).set("MILP_VI_PROP", nullptr);
    env.set("MILP_DEBUG_VI", nullptr);
    Presolver pre;
    REQUIRE(pre.run(p, PresolveOptions::from_env(), Logger(0)) == PresolveStatus::Reduced);
    const ViCounts& vi = pre.stats().vi;
    if (!CHECK((vi.merged > 0) == c.agg && (vi.early_merged > 0) == c.early)) {
      std::printf("  off %s: %lld merged, %lld early\n", c.off, vi.merged, vi.early_merged);
    }
    if (c.agg || c.early) {
      CHECK(pre.reduced().num_rows() < p.num_rows());
    } else {
      CHECK(pre.reduced().num_rows() == p.num_rows() && pre.reduced().A.nnz() == p.A.nnz());
    }
  }
}

TEST(vi_prop_by_hand) {
  // y1, y2 in [0, 10] with y1 >= 6 x0, y2 >= 6 x0.
  const auto base = [] {
    Sys s;
    s.binary(), s.binary(), s.col(1.0, 0.0, 10.0, false), s.col(1.0, 0.0, 10.0, false);
    s.row(0.0, kInf, {{2, 1.0}, {0, -6.0}});
    s.row(0.0, kInf, {{3, 1.0}, {0, -6.0}});
    return s;
  };
  CHECK(propagated(base()).vis == 2);
  {  // y1 + y2 <= 11: x0 = 1 asks for 12, although x0 is not in the row
    Sys s = base();
    s.row(-kInf, 11.0, {{2, 1.0}, {3, 1.0}});
    ViPropResult r = propagated(s);
    CHECK(!r.infeasible && r.ub[0] == 0.0 && r.fixed == 1 && r.tightened == 0);
    s.rows[2].ub = 12.0;
    r = propagated(s);
    CHECK(r.ub[0] == 1.0 && r.fixed == 0);
    s.rows[2].ub = 12.0 - 1e-6;  // within the rows' tolerance
    CHECK(propagated(s).ub[0] == 1.0);
    s.rows[2].ub = 11.99;
    CHECK(propagated(s).ub[0] == 0.0);
    std::vector<double> carry(3, 0.0);
    carry[2] = 0.02;  // a row that may be missed by more
    ViPropOptions o;
    o.carry = &carry;
    CHECK(propagated(s, o).ub[0] == 1.0);
    carry = {0.0, 0.02, 0.0};  // the implication's row
    CHECK(propagated(s, o).ub[0] == 1.0);
  }
  {  // -8 x0 + y1 + y2 + 3 x1 <= 1: x0's cheap value costs 12 through its columns, so the row's least is 0, not -8, and x1
     // cannot be 1 (plain: -8 + 3 <= 1)
    Sys s = base();
    s.row(-kInf, 1.0, {{0, -8.0}, {2, 1.0}, {3, 1.0}, {1, 3.0}});
    const ViPropResult r = propagated(s);
    CHECK(r.joint_rows > 0 && r.ub[1] == 0.0 && r.ub[0] == 0.0);
    s.rows[2].ub = -1.0;  // below that least
    CHECK(propagated(s).infeasible);
  }
  {  // an integer z in x1's place: 3 z <= 7 gives z <= 2
    Sys s = base();
    s.cols[1] = {1.0, 0.0, 5.0, true};
    s.row(-kInf, 7.0, {{0, -8.0}, {2, 1.0}, {3, 1.0}, {1, 3.0}});
    const ViPropResult r = propagated(s);
    CHECK(r.ub[1] == 2.0 && r.tightened == 1 && r.fixed == 0);
  }
  {  // the objective y1 + y2 + x0 + x1 below 12.5: on the second level alone
    const Sys s = base();
    ViPropOptions o;
    o.obj_upper = 12.5;
    CHECK(propagated(s, o).ub[0] == 1.0);
    o.level = 2;
    const ViPropResult r = propagated(s, o);
    CHECK(r.ub[0] == 0.0 && r.by_objective == 1);
    o.obj_upper = 13.0;
    CHECK(propagated(s, o).ub[0] == 1.0);
    MipProblem p = problem(s);  // the offset counts
    p.offset = 1.0;
    CHECK(vi_propagate(p, o).ub[0] == 0.0);
    o.obj_upper = kInf;
    CHECK(propagated(s, o).ub[0] == 1.0);
  }
  {  // a lower bound on a maximum: -y3 with y3 <= 10 - 6 x0 and the objective at least -5 ... x0 = 0 is what is refuted
    Sys s;
    s.binary(0.0), s.col(1.0, 0.0, 10.0, false);
    s.row(-kInf, 4.0, {{1, 1.0}, {0, -6.0}});  // y <= 4 + 6 x0
    ViPropOptions o;
    o.level = 2;
    o.obj_lower = 5.0;
    CHECK(propagated(s, o).lb[0] == 1.0);
    o.obj_lower = 4.0;
    CHECK(propagated(s, o).lb[0] == 0.0);
  }
  {  // pairs: y1 >= 6 x0, y2 >= 6 x1, y1 + y2 <= 11
    Sys s = base();
    s.rows[1].a = {{3, 1.0}, {1, -6.0}};
    s.row(-kInf, 11.0, {{2, 1.0}, {3, 1.0}});
    ViPropOptions o;
    o.level = 2;
    CHECK(propagated(s, o).conflicts.empty());
    o.level = 3;
    const std::vector<std::pair<Index, Index>> both{{1, 3}};
    ViPropResult r = propagated(s, o);
    CHECK(r.conflicts == both && r.fixed == 0);
    o.known = &both;
    CHECK(propagated(s, o).conflicts.empty());
    o.known = nullptr;
    s.row(-kInf, 1.0, {{0, 1.0}, {1, 1.0}});  // a row says it
    CHECK(propagated(s, o).conflicts.empty());
    s.rows.pop_back();
    s.rows[1].a = {{2, 1.0}, {1, -6.0}};  // both move the one column: the larger counts, 6 and not 12
    CHECK(propagated(s, o).conflicts.empty());
  }
}

// Bounds, conflicts and infeasibility against every point, with the objective's range on the second level. The control:
// with what the implications add made too large they fail.
TEST(vi_prop_enumeration) {
  long long found[3] = {}, by_objective = 0, pairs = 0, dead = 0, wrong[2] = {};
  for (int it = 0; it < 4000; ++it) {
    Rng rng(9671000u + static_cast<unsigned>(it));
    const Sys s = random_system(rng, true);
    std::vector<std::vector<double>> good;
    std::vector<double> value;
    grid(s, 1.0, 1.0, 0.5, [&](const std::vector<double>& x) {
      if (feasible(s, x)) good.push_back(x), value.push_back(s.objective(x));
    });
    const double best = value.empty() ? 0.0 : *std::min_element(value.begin(), value.end());
    const double span = value.empty() ? 5.0 : *std::max_element(value.begin(), value.end()) - best;
    ViPropOptions o;
    o.level = 1 + it % 3;
    o.obj_lower = best + std::floor(span * rng.pick(-1, 2) / 4.0);
    o.obj_upper = o.obj_lower + std::floor(span * rng.pick(0, 2) / 4.0);
    for (int broken = 0; broken < 2; ++broken) {
      const milp_test::ScopedEnv env("MILP_DEBUG_VI", broken ? "2" : "0");
      const ViPropResult r = propagated(s, o);
      long long bad = 0;
      for (size_t k = 0; k < good.size(); ++k) {
        if (o.level >= 2 && (value[k] < o.obj_lower || value[k] > o.obj_upper)) continue;
        bad += r.infeasible;
        for (size_t j = 0; j < good[k].size(); ++j) bad += good[k][j] < r.lb[j] || good[k][j] > r.ub[j];
        for (const auto& [a, b] : r.conflicts) bad += good[k][a >> 1] == (a & 1) && good[k][b >> 1] == (b & 1);
      }
      wrong[broken] += bad > 0;
      if (broken) continue;
      CHECK_EQ(bad, 0);
      found[0] += r.fixed, found[1] += r.tightened, found[2] += r.joint_rows;
      by_objective += r.by_objective, pairs += static_cast<long long>(r.conflicts.size()), dead += r.infeasible;
    }
  }
  std::printf("  %lld binaries fixed, %lld integer bounds, %lld by the objective, %lld row sides raised, %lld conflicts, %lld "
              "infeasible; models wrong as it is %lld, with the implications too large %lld\n",
              found[0], found[1], by_objective, found[2], pairs, dead, wrong[0], wrong[1]);
  CHECK(found[0] > 300 && found[1] > 30 && found[2] > 300 && by_objective > 30 && pairs > 50 && dead > 30);
  CHECK_EQ(wrong[0], 0);
  CHECK(wrong[1] > 200);
}

// The presolve with every level, a range for the objective about the optimum, and a random mix of its other steps: the
// reduced problem has the model's optimum, and its point goes back to a point of the model.
TEST(vi_presolve_with_a_cutoff) {
  const Logger log(0);
  long long solved = 0, wrong[2] = {};
  ViCounts seen;
  for (int it = 0; it < 1500; ++it) {
    Rng rng(9672000u + static_cast<unsigned>(it));
    const Sys s = random_system(rng, false);
    double best = kInf;
    grid(s, 1.0, 1.0, 1.0, [&](const std::vector<double>& x) {
      if (feasible(s, x)) best = std::min(best, s.objective(x));
    });
    const MipProblem p = problem(s);
    PresolveOptions o;
    o.vi_agg = it % 3;
    o.vi_prop = 1 + it / 3 % 3;
    o.clique_extension = rng.pick(0, 3) > 0;
    o.probing = rng.pick(0, 1) == 1;
    o.probing_cliques = rng.pick(0, 3) == 0;
    o.sparsify = rng.pick(0, 1) == 1;
    o.group_prop = rng.pick(0, 1) == 1;
    if (best < kInf && it % 4) {
      o.obj_lower = best - rng.pick(0, 3);
      o.obj_upper = best + rng.pick(0, 3);
    }
    for (int broken = 0; broken < 2; ++broken) {
      const milp_test::ScopedEnv env("MILP_DEBUG_VI", broken ? "3" : "0");
      Presolver pre;
      const PresolveStatus st = pre.run(p, o, log);
      REQUIRE(st != PresolveStatus::Unbounded);
      double got = kInf;
      if (st == PresolveStatus::Reduced) {
        SearchOptions so;
        so.check_resident = false;
        Timer timer;
        const MipResult r = branch_and_bound(pre.reduced(), quiet(), log, timer, so);
        if (r.has_solution) {
          const std::vector<double> x = pre.postsolve(r.x);
          got = s.objective(x);
          if (!broken) CHECK(p.max_violation(x) <= 1e-6);
        }
      }
      const bool bad = best == kInf ? got != kInf : !(std::abs(got - best) <= 1e-6);
      wrong[broken] += bad;
      if (broken) continue;
      CHECK(!bad);
      const ViCounts& c = pre.stats().vi;
      seen.merged += c.merged, seen.merged_binary += c.merged_binary, seen.fixed += c.fixed, seen.bounds += c.bounds;
      seen.by_objective += c.by_objective, seen.conflicts += c.conflicts;
      solved += best < kInf;
    }
  }
  std::printf("  %lld with a point: %lld and %lld rows merged, %lld binaries, %lld bounds, %lld by the objective, %lld "
              "conflicts; wrong as it is %lld, broken %lld\n", solved, seen.merged, seen.merged_binary, seen.fixed, seen.bounds,
              seen.by_objective, seen.conflicts, wrong[0], wrong[1]);
  CHECK(seen.merged > 50 && seen.fixed > 50 && seen.by_objective > 5 && seen.conflicts > 5);
  CHECK_EQ(wrong[0], 0);
  CHECK(wrong[1] > 50);
}

// The solver with the switches: the answer is the one it gives without them and, over integers, the best point's. The
// controls give wrong answers on the same models.
TEST(vi_solver_on_and_off) {
  long long acted[2] = {}, wrong[3] = {};
  for (int it = 0; it < 600; ++it) {
    Rng rng(9673000u + static_cast<unsigned>(it));
    const bool continuous = it % 2 == 1;
    const Sys s = random_system(rng, continuous);
    const Model m = s.model();
    SolveResult off;
    {
      milp_test::ScopedEnv env("MILP_VI_AGG", "0");  // off also where the whole suite runs with a switch on
      env.set("MILP_VI_PROP", "0").set("MILP_VI_BINARY_EARLY", "0");
      off = solve(m, quiet());
    }
    if (!continuous) {
      double best = kInf;
      grid(s, 1.0, 1.0, 1.0, [&](const std::vector<double>& x) {
        if (feasible(s, x)) best = std::min(best, s.objective(x));
      });
      CHECK(off.status == (best == kInf ? Status::Infeasible : Status::Optimal));
      if (best < kInf) CHECK_NEAR(off.objective, best, 1e-6);
    }
    const auto differs = [&](const char* agg, const char* prop, const char* broken) {
      milp_test::ScopedEnv env;
      env.set("MILP_VI_AGG", agg).set("MILP_VI_PROP", prop).set("MILP_DEBUG_VI", broken);
      const SolveResult r = solve(m, quiet());
      return r.status != off.status || (off.status == Status::Optimal && !(std::abs(r.objective - off.objective) <= 1e-6));
    };
    const ViCounts c0 = Presolver::vi_total();
    CHECK(!differs("1", "0", "0"));
    CHECK(!differs("2", "0", "0"));
    const ViCounts c1 = Presolver::vi_total();
    CHECK(!differs("0", "1", "0"));
    CHECK(!differs("0", "3", "0"));
    CHECK(!differs("2", "3", "0"));
    const ViCounts c2 = Presolver::vi_total();
    acted[0] += c1.merged > c0.merged || c1.merged_binary > c0.merged_binary;
    acted[1] += c2.fixed + c2.bounds + c2.conflicts > c1.fixed + c1.bounds + c1.conflicts;
    wrong[1] += differs("2", "0", "1");
    wrong[2] += differs("0", "3", "2");
  }
  std::printf("  acted on %lld (merges) and %lld (propagation) of 600; wrong with a merged row too strong %lld, with the "
              "implications too large %lld\n", acted[0], acted[1], wrong[1], wrong[2]);
  CHECK(acted[0] > 50 && acted[1] > 50);
  CHECK(wrong[1] > 20 && wrong[2] > 20);
}

// A sub-MIP hands its cutoff to its presolve (MILP_VI_PROP=2): it finds a point below the cutoff where there is one, and
// none where there is not.
TEST(vi_prop_sub_mip_cutoff) {
  milp_test::ScopedEnv env("MILP_SUBMIP_PRESOLVE_NNZ", nullptr);
  long long by_objective = 0;
  for (int it = 0; it < 40; ++it) {
    Rng rng(9674000u + static_cast<unsigned>(it));
    // One of the small systems beside enough loose columns that the sub-MIP presolves (20000 entries).
    Sys s = random_system(rng, false);
    double best = kInf;
    grid(s, 1.0, 1.0, 1.0, [&](const std::vector<double>& x) {
      if (feasible(s, x)) best = std::min(best, s.objective(x));
    });
    if (best == kInf) continue;
    Terms pad;
    for (int k = 0; k < 20000; ++k) pad.push_back({s.col(0.0, 0.0, 1.0, false), 1.0});
    s.row(-kInf, 1e8, std::move(pad));
    const MipProblem p = problem(s);
    const SubMipLimits lim;
    for (const char* level : {"0", "2"}) {
      milp_test::ScopedEnv on("MILP_VI_PROP", level);
      const long long before = Presolver::vi_total().by_objective;
      std::vector<double> x;
      REQUIRE(solve_sub_mip(p, p.col_lb, p.col_ub, best + 0.5, lim, x));
      CHECK_NEAR(p.objective(x), best, 1e-6);
      x.clear();
      CHECK(!solve_sub_mip(p, p.col_lb, p.col_ub, best - 0.5, lim, x));
      if (level[0] == '2') {
        by_objective += Presolver::vi_total().by_objective - before;
      } else {
        CHECK_EQ(Presolver::vi_total().by_objective, before);
      }
    }
  }
  std::printf("  %lld bounds by the objective\n", by_objective);
  CHECK(by_objective > 0);
}
