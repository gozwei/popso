// MILP_SUM_COLS (T-1227; 3 by default since T-1317): sums of integer columns, probed at the root LP
// (search/sum_cols.hpp). The collection from each of its three sources, the bounds of a sum against every integer point
// of small models, what is not collected; the probe's gains against LPs solved from scratch, its work limit, the LP it
// reads left as it was; the search with the switch at 1 is the search without it. At 2: which winners go into the
// model, the model with them, its LP's basis and its points; a restart keeps the sums, their pseudocosts and the best
// solution; whole solves against the switch off, their answers in the model's own columns. At 3 (T-1300): the sums of
// rows with continuous columns only, the probe's flat limit, and the same checks of the model, the restarts and the
// solves.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/search/sum_cols.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Terms = std::vector<std::pair<Index, double>>;

// A model by its columns and rows.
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

  Index col(double cost, double lb = 0.0, double ub = 1.0, bool integer = true) {
    cols.push_back({cost, lb, ub, integer});
    return static_cast<Index>(cols.size()) - 1;
  }
  void row(double lb, double ub, Terms a) { rows.push_back({lb, ub, std::move(a)}); }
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
  MipProblem problem() const {
    MipProblem p;
    REQUIRE(MipProblem::from_model(model(), &p));
    return p;
  }
};

// The columns from..to-1 with coefficient 1 each.
Terms ones(Index from, Index to) {
  Terms t;
  for (Index j = from; j < to; ++j) t.push_back({j, 1.0});
  return t;
}

const ColumnSum* find(const SumCandidates& c, const Terms& t) {
  for (const ColumnSum& s : c.sums) {
    if (s.terms == t) return &s;
  }
  return nullptr;
}

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// Machines of nearly equal output over `periods` demands with a bought remainder: a branch on one machine is dodged by
// the next, one on their number is not.
Sys machines(std::mt19937& rng, Index count, Index periods) {
  Sys s;
  for (Index t = 0; t < periods; ++t) {
    const Index first = static_cast<Index>(s.cols.size());
    Terms a;
    double all = 0.0;
    for (Index k = 0; k < count; ++k) {
      const double size = 20.0 + static_cast<double>(rng() % 5);
      s.col(100.0 + static_cast<double>(rng() % 7));
      a.push_back({first + k, size});
      all += size;
    }
    a.push_back({s.col(9.0, 0.0, 1000.0, false), 1.0});
    s.row(std::floor(0.37 * all) + 0.5, kInf, a);
  }
  // One row over all periods, so that they do not fall apart.
  Terms link;
  for (Index j = 0; j < static_cast<Index>(s.cols.size()); ++j) {
    if (s.cols[static_cast<size_t>(j)].integer && j % 2 == 0) link.push_back({j, 1.0 + static_cast<double>(j % 3)});
  }
  s.row(-kInf, 0.9 * static_cast<double>(link.size()), link);
  return s;
}

// A knapsack problem in `rows` dimensions with values close to the weights: a good solution fixes many columns at the root.
// mixed: each row may be exceeded, by a continuous column at a price, so that level 3 reads sums off it.
Sys knapsacks(std::mt19937& rng, Index n, Index rows, bool mixed = false) {
  Sys s;
  for (Index j = 0; j < n; ++j) s.col(0.0);
  for (Index i = 0; i < rows; ++i) {
    Terms a;
    double all = 0.0;
    for (Index j = 0; j < n; ++j) {
      const double v = 10.0 + static_cast<double>(rng() % 91);
      a.push_back({j, v});
      all += v;
      s.cols[static_cast<size_t>(j)].cost -= v / static_cast<double>(rows);
    }
    s.row(-kInf, std::floor(0.4 * all), a);
  }
  for (Sys::Col& c : s.cols) c.cost = std::round(c.cost) - static_cast<double>(rng() % 41);
  for (Index i = 0; mixed && i < rows; ++i) s.rows[static_cast<size_t>(i)].a.push_back({s.col(20.0, 0.0, 50.0, false), -1.0});
  return s;
}

DualSimplex solved_lp(const MipProblem& p) {
  DualSimplex lp;
  lp.load(p.A, p.cost, p.col_lb, p.col_ub, p.row_lb, p.row_ub);
  REQUIRE(lp.solve(LpOptions{}) == LpStatus::Optimal);
  return lp;
}

}  // namespace

// (a) A row with a continuous column: its integer columns by sign, whatever their coefficients.
TEST(sum_cols_collect_mixed_row) {
  Sys s;
  for (int j = 0; j < 10; ++j) s.col(0.0, 0.0, 3.0);
  const Index y = s.col(1.0, 0.0, 50.0, false);
  Terms a;
  for (Index j = 0; j < 10; ++j) a.push_back({j, j < 6 ? 2.0 + 0.25 * j : -1.5 - 0.25 * j});
  a.push_back({y, 1.0});
  s.row(-kInf, 7.0, a);
  const SumCandidates c = collect_sums(s.problem());
  CHECK_EQ(c.sums.size(), size_t{2});
  CHECK_EQ(c.by_source[static_cast<size_t>(SumSource::MixedRow)], 2);
  const ColumnSum* pos = find(c, ones(0, 6));
  const ColumnSum* neg = find(c, ones(6, 10));
  REQUIRE(pos && neg);
  CHECK_EQ(pos->row, 0);
  CHECK(pos->source == SumSource::MixedRow);
  // sum a_j x_j <= 7 + (3 + 3.25 + 3.5 + 3.75) 3 = 47.5, by the smallest coefficient 2: 23, more than 6 x 3.
  CHECK_EQ(pos->lb, 0.0);
  CHECK_EQ(pos->ub, 18.0);
  CHECK_EQ(neg->ub, 12.0);

  // Seven integer columns are too few.
  Sys t;
  for (int j = 0; j < 7; ++j) t.col(0.0, 0.0, 3.0);
  Terms b;
  for (Index j = 0; j < 7; ++j) b.push_back({j, 1.0 + j});
  for (int k = 0; k < 4; ++k) b.push_back({t.col(0.0, 0.0, 9.0, false), 1.0});
  t.row(-kInf, 7.0, b);
  CHECK(collect_sums(t.problem()).sums.empty());
}

// (b) A row of integer columns only: by sign, and by equal coefficient; nothing where all have the same.
TEST(sum_cols_collect_integer_row) {
  Sys s;
  for (int j = 0; j < 24; ++j) s.col(0.0);
  Terms a;
  for (Index j = 0; j < 24; ++j) a.push_back({j, j < 8 ? 3.0 : j < 16 ? 5.0 : -2.0});
  s.row(-kInf, 11.0, a);
  const SumCandidates c = collect_sums(s.problem());
  // Positive ones; negative ones, which are also the class of -2; the classes of 3 and 5.
  CHECK_EQ(c.sums.size(), size_t{4});
  CHECK_EQ(c.by_source[static_cast<size_t>(SumSource::IntegerRow)], 4);
  CHECK_EQ(c.repeated, 1);
  const ColumnSum* pos = find(c, ones(0, 16));
  const ColumnSum* threes = find(c, ones(0, 8));
  const ColumnSum* fives = find(c, ones(8, 16));
  REQUIRE(pos && threes && fives && find(c, ones(16, 24)));
  CHECK_EQ(pos->ub, 9.0);     // (11 + 2 x 8) / 3
  CHECK_EQ(threes->ub, 8.0);  // 27 / 3 = 9, more than there are
  CHECK_EQ(fives->ub, 5.0);   // 27 / 5

  Sys t;  // one coefficient: the sum is the row
  for (int j = 0; j < 12; ++j) t.col(0.0);
  Terms b = ones(0, 12);
  for (auto& e : b) e.second = 4.0;
  t.row(3.0, 21.0, b);
  CHECK(collect_sums(t.problem()).sums.empty());

  Sys u;  // nine different coefficients: by sign only
  for (int j = 0; j < 18; ++j) u.col(0.0);
  Terms d;
  for (Index j = 0; j < 18; ++j) d.push_back({j, 1.0 + static_cast<double>(j / 2)});
  u.row(-kInf, 30.0, d);
  const SumCandidates one = collect_sums(u.problem());
  CHECK_EQ(one.sums.size(), size_t{1});
  CHECK(find(one, ones(0, 18)) != nullptr);
}

// (c) The costs: plain, weighted by the distance from the smallest cost, and by equal cost.
TEST(sum_cols_collect_costs) {
  Sys s;
  for (int j = 0; j < 12; ++j) s.col(j < 4 ? 1.25 : j < 8 ? 2.0 : 3.5, 0.0, 2.0);
  s.col(0.0);                      // no cost
  s.col(7.0, 0.0, 9.0, false);     // continuous
  const SumCandidates c = collect_sums(s.problem());
  CHECK_EQ(c.by_source[static_cast<size_t>(SumSource::Cost)], static_cast<Index>(c.sums.size()));
  CHECK_EQ(c.sums.size(), size_t{5});
  const ColumnSum* plain = find(c, ones(0, 12));
  REQUIRE(plain);
  CHECK(plain->source == SumSource::Cost);
  CHECK_EQ(plain->row, -1);
  CHECK_EQ(plain->ub, 24.0);
  Terms w;  // (2 - 1.25) / 0.75 = 1, (3.5 - 1.25) / 0.75 = 3
  for (Index j = 4; j < 12; ++j) w.push_back({j, j < 8 ? 1.0 : 3.0});
  const ColumnSum* weighted = find(c, w);
  REQUIRE(weighted);
  CHECK_EQ(weighted->ub, 32.0);
  CHECK(find(c, ones(0, 4)) && find(c, ones(4, 8)) && find(c, ones(8, 12)));

  Sys same;  // one cost: the sum is the objective
  for (int j = 0; j < 12; ++j) same.col(3.0);
  CHECK(collect_sums(same.problem()).sums.empty());
}

// MILP_SUM_COLS_SRC: each bit alone collects its own source's sums only; a sum that two sources have is the other's where
// the first is off.
TEST(sum_cols_collect_by_source) {
  Sys s;
  for (int j = 0; j < 30; ++j) s.col(j < 10 ? 1.0 + j % 2 : 0.0);
  s.col(0.0, 0.0, 9.0, false);  // 30
  Terms mixed, same, whole;
  for (Index j = 10; j < 20; ++j) mixed.push_back({j, 2.0 + j % 3});
  for (Index j = 0; j < 10; ++j) same.push_back({j, 3.0 + j % 2});  // the columns with a cost
  mixed.push_back({30, 1.0});
  same.push_back({30, 1.0});
  for (Index j = 20; j < 30; ++j) whole.push_back({j, j < 29 ? 4.0 : 6.0});
  s.row(-kInf, 12.0, mixed);
  s.row(-kInf, 14.0, same);
  s.row(-kInf, 21.0, whole);
  const MipProblem p = s.problem();
  const SumCandidates all = collect_sums(p);
  for (int k = 0; k < 3; ++k) CHECK(all.by_source[static_cast<size_t>(k)] > 0);
  REQUIRE(find(all, ones(0, 10)));
  CHECK(find(all, ones(0, 10))->source == SumSource::Cost);
  const SumSource of_bit[] = {SumSource::MixedRow, SumSource::IntegerRow, SumSource::Cost};
  for (int bit = 0; bit < 3; ++bit) {
    SumCollectOptions o;
    o.sources = 1 << bit;
    const SumCandidates c = collect_sums(p, o);
    CHECK(!c.sums.empty());
    for (const ColumnSum& t : c.sums) CHECK(t.source == of_bit[bit]);
    CHECK_EQ(find(c, ones(10, 20)) != nullptr, bit == 0);
    CHECK_EQ(find(c, ones(20, 30)) != nullptr, bit == 1);
    CHECK_EQ(find(c, ones(0, 10)) != nullptr, bit != 1);
  }
  SumCollectOptions none;
  none.sources = 0;
  CHECK(collect_sums(p, none).sums.empty());

  milp_test::ScopedEnv env("MILP_SUM_COLS_SRC", nullptr);
  env.set("MILP_SUM_COLS", "2");
  CHECK_EQ(sum_cols_sources(), 7);
  env.set("MILP_SUM_COLS", nullptr);  // the default is 3
  CHECK_EQ(sum_cols_sources(), 1);
  env.set("MILP_SUM_COLS_SRC", "3");
  CHECK_EQ(sum_cols_sources(), 3);

  // Level 3: the rows with continuous columns only, unless MILP_SUM_COLS_SRC says otherwise.
  auto by_env = [&] {
    SumCollectOptions o;
    o.sources = sum_cols_sources();
    return collect_sums(p, o);
  };
  env.set("MILP_SUM_COLS_SRC", nullptr);
  for (const char* level : {"1", "2"}) {
    env.set("MILP_SUM_COLS", level);
    CHECK_EQ(by_env().sums.size(), all.sums.size());
  }
  env.set("MILP_SUM_COLS", "3");
  const SumCandidates three = by_env();
  CHECK_EQ(three.sums.size(), size_t{2});
  CHECK(find(three, ones(0, 10)) && find(three, ones(10, 20)));
  for (const ColumnSum& t : three.sums) CHECK(t.source == SumSource::MixedRow);
  env.set("MILP_SUM_COLS_SRC", "7");
  CHECK_EQ(by_env().sums.size(), all.sums.size());
  env.set("MILP_SUM_COLS_SRC", "2");
  const SumCandidates two = by_env();
  CHECK(!two.sums.empty());
  for (const ColumnSum& t : two.sums) CHECK(t.source == SumSource::IntegerRow);
}

// A sum that a column is already, one that an equation fixes, the other half of an equation, a sum found twice, a bound or
// a length out of range; the limits on their number and on the work.
TEST(sum_cols_collect_leaves_out) {
  auto two_rows = [](double lb, double ub, Terms extra) {
    Sys s;
    for (int j = 0; j < 10; ++j) s.col(0.0, 0.0, 2.0);
    s.col(0.0, 0.0, 30.0);         // 10
    s.col(0.0, 0.0, 9.0, false);   // 11
    Terms a;
    for (Index j = 0; j < 10; ++j) a.push_back({j, 2.0 + 0.5 * (j % 4)});
    a.push_back({11, -1.0});
    s.row(-kInf, 30.0, a);
    Terms b = ones(0, 10);
    b.insert(b.end(), extra.begin(), extra.end());
    s.row(lb, ub, b);
    return s.problem();
  };
  CHECK_EQ(collect_sums(two_rows(-kInf, 15.0, {})).sums.size(), size_t{1});
  CHECK_EQ(collect_sums(two_rows(5.0, 5.0, {})).sums.size(), size_t{0});             // fixed
  const SumCandidates merged = collect_sums(two_rows(0.0, 0.0, {{10, -1.0}}));       // column 10 is the sum
  CHECK_EQ(merged.sums.size(), size_t{0});
  CHECK(merged.repeated > 0);
  CHECK_EQ(collect_sums(two_rows(0.0, 0.0, {{11, -1.0}})).sums.size(), size_t{1});   // a continuous one does not count

  Sys halves;  // x0..x4 against x5..x9, equal: one of the two
  for (int j = 0; j < 10; ++j) halves.col(0.0);
  Terms h = ones(0, 10);
  for (size_t k = 5; k < 10; ++k) h[k].second = -1.0;
  halves.row(1.0, 1.0, h);
  CHECK_EQ(collect_sums(halves.problem()).sums.size(), size_t{1});

  Sys many;
  for (int j = 0; j < 60; ++j) many.col(0.0, 0.0, j % 2 ? 1.0 : 1e9);
  many.col(0.0, 0.0, 9.0, false);
  for (Index i = 0; i < 6; ++i) {
    Terms a;
    for (Index j = 0; j < 10; ++j) a.push_back({10 * i + j, 2.0 + j});
    a.push_back({60, 1.0});
    many.row(i == 5 ? -40.0 : -kInf, i == 5 ? kInf : 40.0, a);  // the last one leaves its sum without an upper bound
  }
  const MipProblem p = many.problem();
  const SumCandidates all = collect_sums(p);
  CHECK_EQ(all.sums.size(), size_t{5});
  CHECK_EQ(all.wide, 1);
  CHECK(!all.stopped && all.work > 0);
  SumCollectOptions o;
  o.max_sums = 3;
  const SumCandidates few = collect_sums(p, o);
  CHECK(few.stopped && few.sums.size() == 3);
  o = {};
  o.max_terms = 9;
  CHECK_EQ(collect_sums(p, o).sums.size(), size_t{0});
  o = {};
  o.work_limit = all.work / 2;
  const SumCandidates cut = collect_sums(p, o);
  CHECK(cut.stopped && cut.sums.size() < 5 && cut.work < all.work);
}

// Every integer point that small random rows allow keeps the bounds of every sum.
TEST(sum_cols_bounds_hold) {
  std::mt19937 rng(12271);
  int tight = 0, seen = 0;
  for (int it = 0; it < 300; ++it) {
    Sys s;
    const Index n = 8 + static_cast<Index>(rng() % 2);
    for (Index j = 0; j < n; ++j) {
      const double lb = -static_cast<double>(rng() % 2);
      s.col(rng() % 2 ? static_cast<double>(rng() % 5) : 0.0, lb, lb + 1.0 + static_cast<double>(rng() % 2));
    }
    const bool mixed = rng() % 2;
    if (mixed) s.col(0.0, -0.75, 1.5, false);
    Terms a;
    for (Index j = 0; j < n; ++j) {
      const double v = static_cast<double>(1 + rng() % 4) * (mixed ? 0.75 : 1.0);
      a.push_back({j, rng() % 3 == 0 ? -v : v});
    }
    if (mixed) a.push_back({n, rng() % 2 ? 1.0 : -2.0});
    const double side = static_cast<double>(rng() % 9) - 4.0;
    const int kind = static_cast<int>(rng() % 3);
    s.row(kind == 1 ? -kInf : side, kind == 0 ? kInf : side + (kind == 2 ? static_cast<double>(rng() % 4) : 0.0), a);
    const MipProblem p = s.problem();
    const SumCandidates c = collect_sums(p);
    if (c.sums.empty()) continue;
    std::vector<double> x(static_cast<size_t>(n));
    std::vector<double> lo(c.sums.size(), kInf), up(c.sums.size(), -kInf);
    const auto& r = s.rows[0];
    const std::function<void(Index)> go = [&](Index j) {
      if (j < n) {
        for (double v = p.col_lb[j]; v <= p.col_ub[j]; v += 1.0) x[static_cast<size_t>(j)] = v, go(j + 1);
        return;
      }
      double act = 0.0;
      for (Index k = 0; k < n; ++k) act += r.a[static_cast<size_t>(k)].second * x[static_cast<size_t>(k)];
      double least = act, most = act;
      if (mixed) {
        const double v = r.a.back().second;
        least += std::min(-0.75 * v, 1.5 * v), most += std::max(-0.75 * v, 1.5 * v);
      }
      if (most < r.lb - 1e-9 || least > r.ub + 1e-9) return;
      for (size_t k = 0; k < c.sums.size(); ++k) {
        lo[k] = std::min(lo[k], c.sums[k].value(x.data()));
        up[k] = std::max(up[k], c.sums[k].value(x.data()));
      }
    };
    go(0);
    for (size_t k = 0; k < c.sums.size(); ++k) {
      if (up[k] < lo[k]) continue;  // no point at all
      CHECK(c.sums[k].lb <= lo[k] && up[k] <= c.sums[k].ub);
      double box = 0.0;
      for (const auto& [j, v] : c.sums[k].terms) box += v * (v > 0.0 ? p.col_ub[j] : p.col_lb[j]);
      ++seen;
      tight += c.sums[k].ub < box;
    }
  }
  CHECK(seen > 300 && tight > 30);
}

// The gains are those of the children solved from scratch, a winner beats the best column, and the LP that was read is as
// it was: its next solve does the same work as without the probe.
TEST(sum_cols_probe) {
  std::mt19937 rng(12272);
  int winners = 0;
  for (int it = 0; it < 20; ++it) {
    const Sys s = machines(rng, 12, 3);
    const MipProblem p = s.problem();
    const SumCandidates c = collect_sums(p);
    REQUIRE(!c.sums.empty());
    DualSimplex lp = solved_lp(p), twin = lp;
    const double z = lp.objective();
    SumProbeOptions o;
    o.iterations = 100000;
    std::vector<std::pair<double, double>> gains(c.sums.size(), {-1.0, -1.0});
    o.trace = [&](Index k, double down, double up, long long) { gains[static_cast<size_t>(k)] = {down, up}; };
    const long long w0 = work::now();
    const SumProbe r = probe_sums(lp, p, c.sums, o);
    CHECK_EQ(work::now() - w0, r.work);
    CHECK(!r.work_out && !r.cut_short);
    CHECK_EQ(r.probed, r.fractional);
    CHECK(r.work_cols > 0 && r.work_cols < r.work);
    std::vector<double> x(static_cast<size_t>(p.num_cols()));
    for (Index j = 0; j < p.num_cols(); ++j) x[static_cast<size_t>(j)] = lp.var_value(j);
    for (size_t k = 0; k < c.sums.size(); ++k) {
      if (gains[k].first < 0.0) continue;
      const double v = c.sums[k].value(x.data());
      for (int up = 0; up < 2; ++up) {
        Sys child = s;
        child.row(up ? std::ceil(v) : -kInf, up ? kInf : std::floor(v), c.sums[k].terms);
        const MipProblem q = child.problem();
        DualSimplex fresh;
        fresh.load(q.A, q.cost, q.col_lb, q.col_ub, q.row_lb, q.row_ub);
        const LpStatus st = fresh.solve(LpOptions{});
        const double got = up ? gains[k].second : gains[k].first;
        if (st == LpStatus::Infeasible) CHECK_EQ(got, kInf);
        else CHECK_NEAR(got, fresh.objective() - z, 1e-6 * (1.0 + std::abs(z)));
      }
    }
    for (size_t k = 0; k < r.winners.size(); ++k) {
      const SumWinner& w = r.winners[k];
      CHECK(w.score > r.best_col_score && std::min(w.down, w.up) > 0.0);
      CHECK_EQ(w.score, sum_probe_score(w.down, w.up, z));
      CHECK(k == 0 || w.score <= r.winners[k - 1].score);
    }
    winners += !r.winners.empty();
    // Again: the same probe.
    const SumProbe again = probe_sums(lp, p, c.sums, o);
    CHECK(again.work == r.work && again.iterations == r.iterations && again.winners.size() == r.winners.size());
    // The LP has not moved.
    CHECK(lp.work() == twin.work() && lp.get_basis().status == twin.get_basis().status);
    lp.set_col_bounds(0, 1.0, 1.0);
    twin.set_col_bounds(0, 1.0, 1.0);
    CHECK(lp.solve(LpOptions{}) == twin.solve(LpOptions{}));
    CHECK(lp.work() == twin.work() && lp.iterations() == twin.iterations() && lp.objective() == twin.objective());
  }
  CHECK(winners >= 15);
}

// The work limit: a probe that reaches it stops within a few iterations' work, with no winners if the columns were not
// all measured; the caller's work stop ends it without winners.
TEST(sum_cols_probe_work_limit) {
  std::mt19937 rng(12273);
  const MipProblem p = machines(rng, 40, 12).problem();
  const SumCandidates c = collect_sums(p);
  const DualSimplex lp = solved_lp(p);
  const SumProbe all = probe_sums(lp, p, c.sums);
  REQUIRE(!all.work_out && all.probed > 5 && !all.winners.empty());
  long long before = 0;
  for (int part = 1; part <= 10; ++part) {
    SumProbeOptions o;
    o.work_limit = all.work * part / 12;
    const SumProbe r = probe_sums(lp, p, c.sums, o);
    CHECK(r.work_out && !r.cut_short);
    CHECK(r.work >= before && r.work < all.work);
    CHECK(r.work <= o.work_limit + all.work / 6);
    if (r.probed_cols < all.probed_cols) CHECK(r.winners.empty() && r.probed == 0);
    CHECK(r.winners.size() <= all.winners.size());
    const SumProbe twice = probe_sums(lp, p, c.sums, o);
    CHECK(twice.work == r.work && twice.probed == r.probed && twice.winners.size() == r.winners.size());
    before = r.work;
  }
  {
    const work::StopScope stop(work::now() + all.work / 2);
    const SumProbe r = probe_sums(lp, p, c.sums);
    CHECK(r.cut_short && !r.work_out && r.winners.empty());
  }
  milp_test::ScopedEnv env("MILP_SUM_COLS", "0");
  for (const char* level : {"0", "2"}) {
    env.set("MILP_SUM_COLS", level);
    CHECK_EQ(sum_probe_work_limit(0), static_cast<long long>(kSumProbeWorkMin));
    CHECK_EQ(sum_probe_work_limit(5000000000LL), 5000000000LL);
  }
  for (const char* level : {"3", static_cast<const char*>(nullptr)}) {  // 3 is the default
    env.set("MILP_SUM_COLS", level);
    CHECK_EQ(sum_probe_work_limit(0), 100000000LL);
    CHECK_EQ(sum_probe_work_limit(5000000000LL), 100000000LL);
  }
}

// The switch at 1 counts only: the same nodes, iterations and answer, and more work by the probe.
TEST(sum_cols_statistics_only) {
  std::mt19937 rng(12274);
  for (int it = 0; it < 3; ++it) {
    const Model m = machines(rng, 14, 4).model();
    SolverParams p = quiet();
    p.deterministic = true;
    p.node_limit = 300;
    milp_test::ScopedEnv env("MILP_SUM_COLS", nullptr);
    CHECK_EQ(sum_cols_mode(), 3);  // the default since T-1317
    env.set("MILP_SUM_COLS", "0");
    CHECK_EQ(sum_cols_mode(), 0);
    const SolveResult off = solve(m, p);
    env.set("MILP_SUM_COLS", "1");
    CHECK_EQ(sum_cols_mode(), 1);
    const SolveResult on = solve(m, p), twice = solve(m, p);
    CHECK(on.status == off.status && on.objective == off.objective && on.bound == off.bound && on.x == off.x);
    CHECK(on.stats.nodes == off.stats.nodes && on.stats.lp_iterations == off.stats.lp_iterations);
    CHECK(on.stats.work > off.stats.work);
    CHECK_EQ(on.stats.work, twice.stats.work);
  }
}

// The winners that go into the model: by decreasing score, not more than kMaxSumColumns, one whose equation would exceed
// the entries allowed passed over, none from a probe that was cut short.
TEST(sum_cols_select) {
  Sys s;
  for (int j = 0; j < 200; ++j) s.col(1.0);
  s.row(1.0, kInf, ones(0, 200));
  const MipProblem p = s.problem();
  std::vector<ColumnSum> sums(60);
  SumProbe probe;
  for (Index k = 0; k < 60; ++k) {
    sums[static_cast<size_t>(k)].terms = ones(0, k == 1 ? 150 : 9);  // 10 entries, the second 151
    probe.winners.push_back({k, 1.0, 1.0, 100.0 - k});
  }
  const std::vector<ColumnSum> all = select_sums(p, sums, probe, 1000000);
  CHECK_EQ(all.size(), kMaxSumColumns);
  CHECK(all[1].terms.size() == 150);
  CHECK_EQ(select_sums(p, sums, probe, 161).size(), size_t{2});
  const std::vector<ColumnSum> few = select_sums(p, sums, probe, 100);
  CHECK_EQ(few.size(), size_t{10});
  for (const ColumnSum& c : few) CHECK_EQ(c.terms.size(), size_t{9});
  CHECK(select_sums(p, sums, probe, 9).empty());
  probe.cut_short = true;
  CHECK(select_sums(p, sums, probe, 1000000).empty());
  milp_test::ScopedEnv env("MILP_SUM_COLS_FILL", nullptr);
  CHECK_EQ(sum_fill_limit(100), kSumFillMin);
  CHECK_EQ(sum_fill_limit(1000000), 250000);
  env.set("MILP_SUM_COLS_FILL", "0.5");
  CHECK_EQ(sum_fill_limit(1000000), 500000);
}

// The model with the sums: its points are the model's with the sums' values behind them, its LP is at its optimum in the
// extended basis (no iteration), and that optimum is the LP's without them.
static void check_model(const char* level) {
  milp_test::ScopedEnv env("MILP_SUM_COLS", level);
  const bool mixed = sum_cols_mode() == 3;
  SumCollectOptions collect;
  collect.sources = sum_cols_sources();
  std::mt19937 rng(12275);
  for (int it = 0; it < 20; ++it) {
    const Sys s = it % 2 == 0 ? machines(rng, 10, 3) : knapsacks(rng, 40, 3, mixed);
    const MipProblem p = s.problem();
    DualSimplex lp = solved_lp(p);
    SumRoot root;
    root.base = &p;
    root.sums = collect_sums(p, collect).sums;
    root.basis = lp.get_basis();
    REQUIRE(!root.sums.empty());
    const Index n = p.num_cols(), m = p.num_rows(), k = static_cast<Index>(root.sums.size());
    const MipProblem q = root.problem();
    REQUIRE(q.num_cols() == n + k && q.num_rows() == m + k);
    REQUIRE(q.is_int.size() == static_cast<size_t>(n + k) && q.cost.size() == static_cast<size_t>(n + k));
    DualSimplex with;
    with.load(q.A, q.cost, q.col_lb, q.col_ub, q.row_lb, q.row_ub);
    with.set_basis(root.extended_basis());
    REQUIRE(with.solve(LpOptions{}) == LpStatus::Optimal);
    CHECK_EQ(with.iterations(), 0);
    CHECK_NEAR(with.objective(), lp.objective(), 1e-7 * (1.0 + std::abs(lp.objective())));
    std::vector<double> x(static_cast<size_t>(n));
    for (Index j = 0; j < n; ++j) x[static_cast<size_t>(j)] = p.is_int[j] ? static_cast<double>(rng() % 2) : 17.25;
    std::vector<double> y = x;
    root.extend(y);
    REQUIRE(y.size() == static_cast<size_t>(n + k));
    for (Index i = 0; i < k; ++i) {
      CHECK_EQ(y[static_cast<size_t>(n + i)], root.sums[static_cast<size_t>(i)].value(x.data()));
      double act = 0.0;
      for (Index j = 0; j < n + k; ++j) {
        for (Index e = q.A.begin(j); e < q.A.end(j); ++e) {
          if (q.A.index[e] == m + i) act += q.A.value[e] * y[static_cast<size_t>(j)];
        }
      }
      CHECK(q.row_lb[m + i] == 0.0 && q.row_ub[m + i] == 0.0 && act == 0.0 && q.is_int[n + i]);
    }
    CHECK_NEAR(q.objective(y), p.objective(x), 1e-9 * (1.0 + std::abs(p.objective(x))));
    std::vector<double> back = y;
    root.extend(back);  // a point of the model with the sums already
    CHECK(back == y);
    root.restrict(back);
    CHECK(back == x);
    root.restrict(back);
    CHECK(back == x);
    std::vector<double> none;
    root.extend(none);
    root.restrict(none);
    CHECK(none.empty());
  }
}
TEST(sum_cols_model) { check_model("2"); }
TEST(sum_cols_model_level3) { check_model("3"); }

// Presolve takes a sum out again by its equation, unless it is told to keep it (PresolveOptions::keep_cols): a restart's
// presolve. The point it gives back is one of the model with the sums either way.
TEST(sum_cols_presolve_keeps) {
  std::mt19937 rng(12276);
  Index kept = 0, there = 0, sums = 0;
  for (int it = 0; it < 20; ++it) {
    const Sys s = it % 2 == 0 ? machines(rng, 10, 3) : knapsacks(rng, 40, 3);
    const MipProblem p = s.problem();
    SumRoot root;
    root.base = &p;
    root.sums = collect_sums(p).sums;
    const MipProblem q = root.problem();
    for (const bool keep : {false, true}) {
      PresolveOptions o;
      if (keep) {
        for (Index j = p.num_cols(); j < q.num_cols(); ++j) o.keep_cols.push_back(j);
        sums += static_cast<Index>(o.keep_cols.size());
      }
      Presolver pre;
      REQUIRE(pre.run(q, o, Logger(0)) == PresolveStatus::Reduced);
      Index n = 0;
      for (const Index j : pre.col_map()) n += j >= p.num_cols();
      (keep ? kept : there) += n;
      DualSimplex lp = solved_lp(pre.reduced());
      std::vector<double> x(static_cast<size_t>(pre.reduced().num_cols()));
      for (Index j = 0; j < pre.reduced().num_cols(); ++j) x[static_cast<size_t>(j)] = lp.var_value(j);
      std::vector<double> y = pre.postsolve(x);
      REQUIRE(y.size() == static_cast<size_t>(q.num_cols()));
      for (size_t k = 0; k < root.sums.size(); ++k) {
        CHECK_NEAR(y[static_cast<size_t>(p.num_cols()) + k], root.sums[k].value(y.data()), 1e-6);
      }
    }
  }
  std::printf("  %d sums: %d there after presolve, %d if kept\n", sums, there, kept);
  CHECK(kept >= sums * 9 / 10 && there < kept / 2);
}

// Restarts of a model with sums: the restarted model has them, with their pseudocosts, and its search ends with a solution
// no worse than the best before; the optimum is that of the solve without sums.
static void check_restart(const std::string& level) {
  std::mt19937 rng(12277);
  const SumColCounts c0 = sum_col_counts();
  int restarted = 0;
  for (int it = 0; it < 8; ++it) {
    const Model m = (it < 5 ? knapsacks(rng, 60, 3, level == "3") : machines(rng, 14, 4)).model();
    SolverParams p = quiet();
    p.mip_rel_gap = 0.0;
    p.threads = 1 + it % 2;
    p.deterministic = true;
    milp_test::ScopedEnv env("MILP_SUM_COLS", "0");
    env.set("MILP_RESTART_FRAC", "0.001").set("MILP_RESTART_FRAC2", "0.001").set("MILP_RESTART_MIN", "1");
    env.set("MILP_RESTART_MINRED", "0").set("MILP_RESTART_WORK", "1e9").set("MILP_RESTART_PC", "1");
    const SolveResult off = solve(m, p);
    env.set("MILP_SUM_COLS", level.c_str());
    const SumColCounts before = sum_col_counts();
    double best = kInf;
    int events = 0;
    p.on_incumbent = [&](const std::vector<double>& x, double objective, double) {
      CHECK_EQ(x.size(), static_cast<size_t>(m.num_cols()));
      CHECK(m.violation(x).max() <= 1e-6);
      best = std::min(best, objective);
      ++events;
      return false;  // go on
    };
    const SolveResult on = solve(m, p);
    p.on_incumbent = nullptr;
    const SumColCounts after = sum_col_counts();
    REQUIRE(off.status == Status::Optimal && on.status == Status::Optimal);
    CHECK_NEAR(on.objective, off.objective, 1e-6);
    REQUIRE(on.x.size() == static_cast<size_t>(m.num_cols()));
    CHECK(m.violation(on.x).max() <= 1e-6);
    CHECK(events > 0 && on.objective <= best + 1e-6);
    restarted += after.models > before.models && on.stats.restarts > 0;
    const SolveResult again = solve(m, p);
    CHECK(again.stats.nodes == on.stats.nodes && again.stats.work == on.stats.work && again.x == on.x);
  }
  const SumColCounts c = sum_col_counts();
  std::printf("  %d of 8 restarted with sums: %lld restarts, %lld sums before, %lld after, %lld with pseudocosts; "
              "%lld with a solution, %lld held\n",
              restarted, c.restarts - c0.restarts, c.before - c0.before, c.kept - c0.kept, c.with_pc - c0.with_pc,
              c.incumbents - c0.incumbents, c.incumbents_held - c0.incumbents_held);
  CHECK(restarted >= 4);
  CHECK(c.kept - c0.kept > 0 && c.with_pc - c0.with_pc > 0);
  CHECK(c.incumbents > c0.incumbents && c.incumbents_held - c0.incumbents_held == c.incumbents - c0.incumbents);
}
TEST(sum_cols_restart) { check_restart("2"); }
TEST(sum_cols_restart_level3) { check_restart("3"); }

// Whole solves, the switch at 2 or 3 against off: the same status and objective, the answer a point of the model as given, in
// its columns; with a start, which is not lost.
static void check_solves(const std::string& level) {
  std::mt19937 rng(12278);
  const SumColCounts c0 = sum_col_counts();
  const int count = milp_test::sanitized_count(60, 6);
  for (int it = 0; it < count; ++it) {
    Sys s = it % 3 == 0 ? knapsacks(rng, 25, 3, level == "3") : machines(rng, 8 + static_cast<Index>(rng() % 5), 3);
    if (it % 3 == 1) {
      for (Sys::Col& c : s.cols) c.ub = c.integer ? 1.0 + static_cast<double>(rng() % 3) : c.ub;
    }
    // Something for presolve and postsolve to do: a fixed column, one that an equation gives, one that only costs.
    const Index fixed = s.col(3.0, 2.0, 2.0), copy = s.col(1.0, 0.0, 10.0), idle = s.col(2.0, 1.0, 5.0);
    s.row(0.0, 0.0, {{0, 1.0}, {1, 1.0}, {copy, -1.0}});
    s.rows[0].a.push_back({fixed, 1.0});
    if (it % 10 == 9) s.row(1e4, kInf, ones(0, static_cast<Index>(s.cols.size()) - 3));  // no solution
    const Model m = s.model();
    SolverParams p = quiet();
    p.mip_rel_gap = 0.0;
    p.threads = 1 + it % 2;
    p.deterministic = it % 4 < 2;
    milp_test::ScopedEnv env("MILP_SUM_COLS", "0");
    const SolveResult off = solve(m, p);
    env.set("MILP_SUM_COLS", level.c_str());
    const SolveResult on = solve(m, p);
    CHECK(on.status == off.status && on.has_solution == off.has_solution);
    if (!off.has_solution || !on.has_solution) continue;
    CHECK_NEAR(on.objective, off.objective, 1e-6 * (1.0 + std::abs(off.objective)));
    REQUIRE(on.x.size() == static_cast<size_t>(m.num_cols()));
    CHECK(m.violation(on.x).max() <= 1e-6);
    CHECK_EQ(on.x[static_cast<size_t>(idle)], 1.0);
    CHECK_EQ(on.x[static_cast<size_t>(copy)], on.x[0] + on.x[1]);
    SolverParams one = p;
    one.node_limit = 1;
    const SolveResult started = solve(m, one, off.x);
    CHECK(started.has_solution && started.x.size() == static_cast<size_t>(m.num_cols()));
    CHECK_NEAR(started.objective, off.objective, 1e-6 * (1.0 + std::abs(off.objective)));
  }
  const SumColCounts c = sum_col_counts();
  std::printf("  %lld searches with %lld sums in %d solves\n", c.models - c0.models, c.columns - c0.columns, 2 * count);
  CHECK(c.models - c0.models >= count / 2);
}
TEST(sum_cols_solves) { check_solves("2"); }
TEST(sum_cols_solves_level3) { check_solves("3"); }
