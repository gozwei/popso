// MILP_SUM_COLS (T-1227; 4 by default since T-1389): sums of integer columns, probed at the root LP
// (search/sum_cols.hpp). The collection from each of its three sources, the bounds of a sum against every integer point
// of small models, what is not collected; the probe's gains against LPs solved from scratch, its work limit, the LP it
// reads left as it was; the search with the switch at 1 is the search without it. At 2: which winners go into the
// model, the model with them, its LP's basis and its points; a restart keeps the sums, their pseudocosts and the best
// solution; whole solves against the switch off, their answers in the model's own columns. At 3 (T-1300): the sums of
// rows with continuous columns only, the probe's flat limit, and the same checks of the model, the restarts and the
// solves. At 4 (T-1352): those checks again, and the counts that presolve substituted out, read back from its record,
// which of them are candidates, when they win, when they are dropped again and where they are not asked for; their
// limits; 300 models against their enumerated optimum. With MILP_LOT_BOUNDS=2 (T-1386): the probe goes on past its limit
// while every sum wins, up to the caller's limits, and only at the levels 3 and 4 and for level 3's own sums.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/cuts/cut.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/presolve/merge_items.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/branch_and_bound.hpp"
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

// `kinds` integer columns n_t, the first of the model, each the number of its `count` machines that are on. Only the n_t
// cost something and stand in the `rows` joint rows, wide enough that nothing but the machines bounds an n_t: presolve
// takes them out. count + more pairs of a kind's machines exclude each other, so no two columns are equal, and another
// machine takes the place of one that a branch sets: the branch on the number alone moves the LP. best: the optimum.
// Every number up to the largest set without such a pair is possible, so it is the best of all combinations of the n_t.
Sys counted(std::mt19937& rng, Index kinds, Index count, Index rows, Index more = 3, double* best = nullptr) {
  Sys s;
  for (Index t = 0; t < kinds; ++t) s.col(-20.0 - static_cast<double>(rng() % 11), 0.0, static_cast<double>(count));
  std::vector<int> most(static_cast<size_t>(kinds), 0);
  for (Index t = 0; t < kinds; ++t) {
    const Index first = static_cast<Index>(s.cols.size());
    for (Index k = 0; k < count; ++k) s.col(0.0);
    Terms number = {{t, -1.0}};
    for (Index k = 0; k < count; ++k) number.push_back({first + k, 1.0});
    s.row(0.0, 0.0, number);
    std::vector<unsigned> pairs;  // as sets of two machines
    for (Index k = 0; k < count + more; ++k) {
      const Index u = k < count ? k : static_cast<Index>(rng() % static_cast<unsigned>(count));
      const Index step = k < count ? 1 : 2 + static_cast<Index>(rng() % static_cast<unsigned>(count - 3));
      const Index v = (u + step) % count;
      s.row(-kInf, 1.0, {{first + u, 1.0}, {first + v, 1.0}});
      pairs.push_back(1U << u | 1U << v);
    }
    for (unsigned set = 0; set < 1U << count; ++set) {
      if (std::any_of(pairs.begin(), pairs.end(), [&](unsigned both) { return (set & both) == both; })) continue;
      int on = 0;
      for (unsigned rest = set; rest; rest &= rest - 1) ++on;
      most[static_cast<size_t>(t)] = std::max(most[static_cast<size_t>(t)], on);
    }
  }
  const size_t joint = s.rows.size();
  for (Index i = 0; i < rows; ++i) {
    Terms a;
    double widest = 0.0;
    for (Index t = 0; t < kinds; ++t) {
      a.push_back({t, 20.0 + static_cast<double>(rng() % 11)});
      widest = std::max(widest, a.back().second);
    }
    s.row(-kInf, widest * static_cast<double>(count) + static_cast<double>(rng() % 50), a);
  }
  if (!best) return s;
  *best = kInf;
  std::vector<int> n(static_cast<size_t>(kinds), 0);
  for (;;) {
    double z = 0.0;
    bool fits = true;
    for (size_t t = 0; t < n.size(); ++t) z += s.cols[t].cost * n[t];
    for (size_t i = joint; i < s.rows.size(); ++i) {
      double used = 0.0;
      for (const auto& [t, a] : s.rows[i].a) used += a * n[static_cast<size_t>(t)];
      fits = fits && used <= s.rows[i].ub;
    }
    if (fits) *best = std::min(*best, z);
    size_t t = 0;
    while (t < n.size() && n[t] == most[t]) n[t++] = 0;
    if (t == n.size()) return s;
    ++n[t];
  }
}

// One of 16 more columns, dear ones that widen a joint row a little: what they cost over the cheapest fixes them at the
// root, and the search restarts.
void add_choice(Sys& s, Index rows) {
  const Index first = static_cast<Index>(s.cols.size()), joint = static_cast<Index>(s.rows.size()) - rows;
  for (Index k = 0; k < 16; ++k) {
    s.col(40.0 + 12.0 * static_cast<double>(k));
    s.rows[static_cast<size_t>(joint + k % rows)].a.push_back({first + k, -1.0 - static_cast<double>(k)});
  }
  s.row(1.0, kInf, ones(first, first + 16));
}

// Two integer columns more, one of them in the last joint row: the LP leaves one at 1.5, and a branch on it raises the
// bound on both sides.
void add_mover(Sys& s) {
  const Index u = s.col(-5.0, 0.0, 10.0), v = s.col(-4.0, 0.0, 10.0);
  s.rows.back().a.push_back({u, 1.0});
  s.row(-kInf, 24.0, {{u, 6.0}, {v, 4.0}});
  s.row(-kInf, 6.0, {{u, 1.0}, {v, 2.0}});
}

// presolve's record as the solver hands it to the search.
std::vector<ColumnSum> defined_of(const Presolver& pre) {
  std::vector<ColumnSum> sums;
  for (const Presolver::DefinedInteger& d : pre.defined_integers(1000000000).found) {
    ColumnSum s;
    s.terms = d.terms;
    s.lb = d.lb - d.constant, s.ub = d.ub - d.constant;
    s.source = SumSource::Defined;
    sums.push_back(std::move(s));
  }
  return sums;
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
  env.set("MILP_SUM_COLS", nullptr);  // the default is 4
  CHECK_EQ(sum_cols_sources(), 1);
  env.set("MILP_SUM_COLS_SRC", "3");
  CHECK_EQ(sum_cols_sources(), 3);

  // Levels 3 and 4: the rows with continuous columns only, unless MILP_SUM_COLS_SRC says otherwise.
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
  for (const char* level : {"4", "3"}) {
    env.set("MILP_SUM_COLS", level);
    const SumCandidates three = by_env();
    CHECK_EQ(three.sums.size(), size_t{2});
    CHECK(find(three, ones(0, 10)) && find(three, ones(10, 20)));
    for (const ColumnSum& t : three.sums) CHECK(t.source == SumSource::MixedRow);
  }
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
  for (const char* level : {"3", "4", static_cast<const char*>(nullptr)}) {  // 4 is the default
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
    CHECK_EQ(sum_cols_mode(), 4);  // the default since T-1389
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
  const bool mixed = sum_cols_mode() >= 3, counts = sum_cols_mode() == 4;
  SumCollectOptions collect;
  collect.sources = sum_cols_sources();
  std::mt19937 rng(12275);
  for (int it = 0; it < 20; ++it) {
    MipProblem p = (it % 2 == 0 ? machines(rng, 10, 3) : knapsacks(rng, 40, 3, mixed)).problem();
    Presolver pre;
    std::vector<ColumnSum> defined;
    if (counts && it % 4 > 1) {  // the counts that presolve took out of a model without mixed rows
      REQUIRE(pre.run(counted(rng, 4, 10, 2).problem(), PresolveOptions{}, Logger(0)) == PresolveStatus::Reduced);
      p = pre.reduced();
      defined = defined_of(pre);
    }
    collect.defined = &defined;
    DualSimplex lp = solved_lp(p);
    SumRoot root;
    root.base = &p;
    root.sums = collect_sums(p, collect).sums;
    for (const ColumnSum& t : root.sums) CHECK_EQ(t.source == SumSource::Defined, !defined.empty());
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
TEST(sum_cols_model_level4) { check_model("4"); }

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
  std::mt19937 rng(12277), counts(777);
  const SumColCounts c0 = sum_col_counts();
  int restarted = 0, with_counts = 0;
  const int count = level == "4" ? 16 : 8;  // from the ninth on only the counts can go in
  for (int it = 0; it < count; ++it) {
    Sys s = it >= 8  ? counted(counts, 3, 10, 3, 2)
            : it < 5 ? knapsacks(rng, 60, 3, level != "2")
                     : machines(rng, 14, 4);
    if (it >= 8) add_choice(s, 3);
    const Model m = s.model();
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
    with_counts += after.defined_models > before.defined_models && on.stats.restarts > 0;
    const SolveResult again = solve(m, p);
    CHECK(again.stats.nodes == on.stats.nodes && again.stats.work == on.stats.work && again.x == on.x);
  }
  const SumColCounts c = sum_col_counts();
  std::printf("  %d of %d restarted with sums, %d of them with counts: %lld restarts, %lld sums before, %lld after, "
              "%lld with pseudocosts; %lld with a solution, %lld held\n",
              restarted, count, with_counts, c.restarts - c0.restarts, c.before - c0.before, c.kept - c0.kept,
              c.with_pc - c0.with_pc, c.incumbents - c0.incumbents, c.incumbents_held - c0.incumbents_held);
  CHECK(restarted >= 4 && (level == "4" ? with_counts >= 2 : with_counts == 0));
  CHECK(c.kept - c0.kept > 0 && c.with_pc - c0.with_pc > 0);
  CHECK(c.incumbents > c0.incumbents && c.incumbents_held - c0.incumbents_held == c.incumbents - c0.incumbents);
}
TEST(sum_cols_restart) { check_restart("2"); }
TEST(sum_cols_restart_level3) { check_restart("3"); }
TEST(sum_cols_restart_level4) { check_restart("4"); }

// Whole solves, the switch at 2, 3 or 4 against off: the same status and objective, the answer a point of the model as
// given, in its columns; with a start, which is not lost.
static void check_solves(const std::string& level) {
  std::mt19937 rng(12278);
  const SumColCounts c0 = sum_col_counts();
  const int count = milp_test::sanitized_count(60, 6);
  for (int it = 0; it < count; ++it) {
    const bool counts = level == "4" && it % 3 == 1;
    Sys s = counts        ? counted(rng, 3, 10, 3, 2)
            : it % 3 == 0 ? knapsacks(rng, 25, 3, level != "2")
                          : machines(rng, 8 + static_cast<Index>(rng() % 5), 3);
    if (it % 3 == 1 && !counts) {
      for (Sys::Col& c : s.cols) c.ub = c.integer ? 1.0 + static_cast<double>(rng() % 3) : c.ub;
    }
    // Something for presolve and postsolve to do: a fixed column, one that an equation gives, one that only costs.
    const Index fixed = s.col(3.0, 2.0, 2.0), copy = s.col(1.0, 0.0, 10.0), idle = s.col(2.0, 1.0, 5.0);
    const Index of = counts ? 3 : 0;  // two machines, and a joint row: the numbers stay as they are
    s.rows[counts ? s.rows.size() - 1 : 0].a.push_back({fixed, 1.0});
    s.row(0.0, 0.0, {{of, 1.0}, {of + 1, 1.0}, {copy, -1.0}});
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
    CHECK_EQ(on.x[static_cast<size_t>(copy)], on.x[static_cast<size_t>(of)] + on.x[static_cast<size_t>(of) + 1]);
    SolverParams one = p;
    one.node_limit = 1;
    const SolveResult started = solve(m, one, off.x);
    CHECK(started.has_solution && started.x.size() == static_cast<size_t>(m.num_cols()));
    CHECK_NEAR(started.objective, off.objective, 1e-6 * (1.0 + std::abs(off.objective)));
  }
  const SumColCounts c = sum_col_counts();
  const long long with_counts = c.defined_models - c0.defined_models;
  std::printf("  %lld searches with %lld sums in %d solves, %lld with counts\n", c.models - c0.models,
              c.columns - c0.columns, 2 * count, with_counts);
  CHECK(c.models - c0.models >= count / 2);
  CHECK(level == "4" ? with_counts > 0 || milp_test::kSanitized : with_counts == 0);
}
TEST(sum_cols_solves) { check_solves("2"); }
TEST(sum_cols_solves_level3) { check_solves("3"); }
TEST(sum_cols_solves_level4) { check_solves("4"); }

// ---- Level 4 (T-1352): the counts, integer columns that presolve substituted out as sums of others.

namespace {

// A solve at a level, and what it added to the process's counts.
struct Counted {
  SolveResult r;
  SumColCounts d;
};
Counted solve_at(const Model& m, const SolverParams& p, const char* level) {
  const milp_test::ScopedEnv env("MILP_SUM_COLS", level);
  const SumColCounts a = sum_col_counts();
  Counted c;
  c.r = solve(m, p);
  c.d = sum_col_counts();
  c.d.models -= a.models, c.d.columns -= a.columns, c.d.restarts -= a.restarts;
  c.d.record_reads -= a.record_reads, c.d.defined_won -= a.defined_won;
  c.d.defined_models -= a.defined_models, c.d.defined_columns -= a.defined_columns;
  c.d.winning_probes -= a.winning_probes, c.d.went_on -= a.went_on, c.d.went_on_sums -= a.went_on_sums;
  return c;
}

SolverParams exact(int threads = 1) {
  SolverParams p = quiet();
  p.mip_rel_gap = 0.0;
  p.deterministic = true;
  p.threads = threads;
  p.node_limit = 2000;
  return p;
}

// The same search: its nodes, iterations, point and bound.
bool same_tree(const SolveResult& a, const SolveResult& b) {
  return a.status == b.status && a.objective == b.objective && a.bound == b.bound && a.x == b.x &&
         a.stats.nodes == b.stats.nodes && a.stats.lp_iterations == b.stats.lp_iterations;
}

}  // namespace

// Presolver::defined_integers: every column found is the constant and the sum over the reduced columns, at random points
// of the reduced problem taken back by postsolve; among them numbers of numbers, and one with a machine that is always
// on. A work limit leaves the columns found by then, the last ones substituted; no time, none.
TEST(sum_cols_counts_read_back) {
  std::mt19937 rng(13520);
  long long found = 0, chained = 0, shifted = 0, taken_out = 0, points = 0;
  for (int it = 0; it < 60; ++it) {
    const Index kinds = 3 + it % 3, count = 8 + it % 5;
    Sys s = counted(rng, kinds, count, 1 + it % 2);
    if (it % 3 == 0) {  // the number of the first two kinds' machines together
      const Index both = s.col(-3.0, 0.0, 2.0 * static_cast<double>(count));
      s.row(0.0, 0.0, {{0, 1.0}, {1, 1.0}, {both, -1.0}});
    }
    if (it % 3 == 1) s.cols[static_cast<size_t>(kinds)].lb = 1.0;  // the first kind's first machine
    const MipProblem p = s.problem();
    PresolveOptions o;
    o.merge_items = false;  // the steps are then the input's
    Presolver pre;
    REQUIRE(pre.run(p, o, Logger(0)) == PresolveStatus::Reduced);
    const MipProblem& q = pre.reduced();
    const Presolver::DefinedIntegers all = pre.defined_integers(1000000000);
    CHECK(!all.stopped);
    std::vector<char> stayed(static_cast<size_t>(p.num_cols()), 0);
    for (const Index j : pre.col_map()) stayed[static_cast<size_t>(j)] = 1;
    for (const Presolver::DefinedInteger& d : all.found) {
      CHECK(p.is_int[d.col] && !stayed[static_cast<size_t>(d.col)] && d.terms.size() >= 2);
      for (size_t k = 0; k < d.terms.size(); ++k) {
        const auto& [j, a] = d.terms[k];
        CHECK(j >= 0 && j < q.num_cols() && q.is_int[j] && a == std::round(a) && a != 0.0);
        CHECK(k == 0 || d.terms[k - 1].first < j);
      }
      chained += static_cast<Index>(d.terms.size()) > count;
      shifted += d.constant == 1.0 && d.col == 0;
      taken_out += d.col < kinds;
    }
    found += static_cast<long long>(all.found.size());
    for (int point = 0; point < 5; ++point) {
      std::vector<double> y(static_cast<size_t>(q.num_cols()));
      for (Index j = 0; j < q.num_cols(); ++j) {
        const double lb = std::max(q.col_lb[j], -20.0), ub = std::min(q.col_ub[j], 20.0);
        y[static_cast<size_t>(j)] = lb + static_cast<double>(rng() % static_cast<unsigned>(ub - lb + 1.0));
      }
      std::vector<double> value;
      bool within = true;  // or a row does not hold, and postsolve takes the column to its bound
      for (const Presolver::DefinedInteger& d : all.found) {
        value.push_back(d.constant);
        for (const auto& [j, a] : d.terms) value.back() += a * y[static_cast<size_t>(j)];
        within = within && value.back() >= d.lb && value.back() <= d.ub;
      }
      if (!within) continue;
      ++points;
      const std::vector<double> x = pre.postsolve(y);
      for (size_t k = 0; k < value.size(); ++k) CHECK_EQ(x[static_cast<size_t>(all.found[k].col)], value[k]);
    }
    // The limits.
    for (int part = 0; part < 8; ++part) {
      const long long limit = all.work * part / 8;
      const Presolver::DefinedIntegers few = pre.defined_integers(limit);
      CHECK(few.stopped && few.found.size() <= all.found.size());
      CHECK(few.work <= limit + 5 * static_cast<long long>(p.num_cols()));
      const size_t skip = all.found.size() - few.found.size();
      for (size_t k = 0; k < few.found.size(); ++k) {
        CHECK(few.found[k].col == all.found[skip + k].col && few.found[k].terms == all.found[skip + k].terms);
      }
      if (part == 0) CHECK(few.found.empty() && few.work == 0);
    }
    const Presolver::DefinedIntegers no_time = pre.defined_integers(1000000000, 0.0);
    CHECK(no_time.stopped && no_time.found.empty() && no_time.work == 0);
  }
  std::printf("  %lld columns found: %lld of the numbers, %lld numbers of numbers, %lld with a constant; %lld points\n",
              found, taken_out, chained, shifted, points);
  CHECK(taken_out > 60 && chained > 0 && shifted > 0 && points > 200);
}

// Items in bins and the number n_b of each bin's items: merged as read, or, where a row of its own for each column hides
// that the items are equal, only behind the first presolve, for whose substitutions the numbers' equations are too long.
// The sums are over the columns that the search gets either way: at random assignments they have the n_b's values.
TEST(sum_cols_counts_second_pass) {
  std::mt19937 rng(13521);
  constexpr Index kKinds = 12, kItems = 4, kBins = 3;
  for (int it = 0; it < 6; ++it) {
    const bool hidden = it % 2 == 1;
    Sys s;
    std::vector<Terms> number(kBins), load(kBins);
    Terms link;
    for (Index b = 0; b < kBins; ++b) {
      s.col(5.0 + static_cast<double>(rng() % 10), 0.0, kKinds * kItems);
      number[static_cast<size_t>(b)].push_back({b, -1.0});
      link.push_back({b, 1.0 + b});
    }
    for (Index k = 0; k < kKinds; ++k) {
      const double weight = 17.0 + static_cast<double>(rng() % 30);
      double cost[kBins];
      for (double& c : cost) c = static_cast<double>(rng() % 5);
      for (Index i = 0; i < kItems; ++i) {
        const Index first = static_cast<Index>(s.cols.size());
        for (Index b = 0; b < kBins; ++b) {
          s.col(cost[b]);
          number[static_cast<size_t>(b)].push_back({first + b, 1.0});
          load[static_cast<size_t>(b)].push_back({first + b, weight});
        }
        s.row(1.0, 1.0, ones(first, first + kBins));
      }
    }
    for (const Terms& a : number) s.row(0.0, 0.0, a);
    for (const Terms& a : load) s.row(-kInf, 13.0 * kKinds * kItems, a);
    s.row(-kInf, 3.0 * kKinds * kItems, link);
    const Index n = static_cast<Index>(s.cols.size());
    for (Index j = kBins; hidden && j < n; ++j) {
      s.row(-kInf, 50.0 + j, {{j, 1.0}, {j + 1 < n ? j + 1 : kBins, 1.0}});
    }
    const MipProblem p = s.problem();
    const MergeItemsCounts c0 = merge_items_counts();
    Presolver pre;
    REQUIRE(pre.run(p, PresolveOptions{}, Logger(0)) == PresolveStatus::Reduced);
    CHECK_EQ(merge_items_counts().at[hidden ? 1 : 0].classes - c0.at[hidden ? 1 : 0].classes, kKinds);
    const MipProblem& q = pre.reduced();
    const Presolver::DefinedIntegers d = pre.defined_integers(1000000000);
    std::vector<std::vector<char>> is(kBins, std::vector<char>(d.found.size(), 1));  // may be the bin's number
    for (int point = 0; point < 20; ++point) {
      std::vector<double> x(static_cast<size_t>(n), 0.0);
      for (Index first = kBins; first < n; first += kBins) {
        const Index b = static_cast<Index>(rng() % kBins);
        x[static_cast<size_t>(first + b)] = 1.0, x[static_cast<size_t>(b)] += 1.0;
      }
      const std::vector<double> y = pre.crush(x);
      REQUIRE(y.size() == static_cast<size_t>(q.num_cols()));
      for (size_t f = 0; f < d.found.size(); ++f) {
        double v = d.found[f].constant;
        for (const auto& [j, a] : d.found[f].terms) {
          REQUIRE(j >= 0 && j < q.num_cols() && q.is_int[j]);
          v += a * y[static_cast<size_t>(j)];
        }
        for (Index b = 0; b < kBins; ++b) {
          if (v != x[static_cast<size_t>(b)]) is[static_cast<size_t>(b)][f] = 0;
        }
      }
    }
    for (const std::vector<char>& bin : is) CHECK_EQ(std::count(bin.begin(), bin.end(), 1), 1);
    // The candidates: these numbers among them, of columns with more than two values.
    SumCollectOptions o;
    o.sources = 0;
    const std::vector<ColumnSum> defined = defined_of(pre);
    o.defined = &defined;
    const SumCandidates c = collect_sums(q, o);
    CHECK(c.sums.size() >= static_cast<size_t>(kBins));
    CHECK_EQ(c.by_source[static_cast<size_t>(SumSource::Defined)], static_cast<Index>(c.sums.size()));
  }
}

// Which of presolve's columns are candidates: at least 8 terms, more than two values, whole coefficients, integer
// columns. The bounds are those of the terms, whatever the record says.
TEST(sum_cols_counts_collected) {
  Sys s;
  for (int j = 0; j < 12; ++j) s.col(0.0, 0.0, j < 10 ? 1.0 : 3.0);
  s.col(0.0, 0.0, 9.0, false);  // 12
  Terms row = ones(0, 12);
  for (auto& t : row) t.second = 2.0 + t.first % 3;
  row.push_back({12, 1.0});
  s.row(-kInf, 30.0, row);  // level 3's sum: the columns 0 to 11
  const MipProblem p = s.problem();
  const auto collect = [&](Terms terms, double lb, double ub, int sources = 0) {
    ColumnSum d;
    d.terms = std::move(terms), d.lb = lb, d.ub = ub, d.source = SumSource::Defined;
    const std::vector<ColumnSum> defined = {d};
    SumCollectOptions o;
    o.sources = sources;
    o.defined = &defined;
    return collect_sums(p, o);
  };
  const SumCandidates eight = collect(ones(0, 8), 0.0, 5.0);
  REQUIRE(eight.sums.size() == 1);
  CHECK(eight.sums[0].source == SumSource::Defined && eight.sums[0].row == -1);
  CHECK(eight.sums[0].terms == ones(0, 8) && eight.sums[0].lb == 0.0 && eight.sums[0].ub == 8.0);
  CHECK_EQ(eight.by_source[static_cast<size_t>(SumSource::Defined)], 1);
  Terms mixed = ones(3, 12);
  mixed[0].second = -2.0;
  const SumCandidates nine = collect(mixed, -kInf, kInf);
  REQUIRE(nine.sums.size() == 1);
  CHECK(nine.sums[0].lb == -2.0 && nine.sums[0].ub == 12.0);
  CHECK(collect(ones(0, 7), 0.0, 7.0).sums.empty());  // seven terms
  CHECK(collect(ones(0, 8), 2.0, 3.0).sums.empty());  // two values
  CHECK_EQ(collect(ones(0, 8), 2.0, 4.0).sums.size(), size_t{1});
  Terms part = ones(0, 8);
  part[5].second = 1.5;
  CHECK(collect(part, 0.0, 8.0).sums.empty());                         // a fractional coefficient
  CHECK(collect(ones(5, 13), 0.0, 8.0).sums.empty());                  // column 12 is continuous
  CHECK_EQ(collect(ones(0, 8), 0.0, 8.0, 1).sums.size(), size_t{2});   // beside the row's, where that is asked for
  CHECK_EQ(collect(ones(0, 12), 0.0, 8.0, 1).sums.size(), size_t{1});  // the same sum
}

// SumProbeOptions::alone: where a branch on one column raises the bound on both sides no sum wins, and the probe ends
// there. Without time there are no winners.
TEST(sum_cols_counts_alone) {
  std::mt19937 rng(13522);
  int won = 0;
  for (int it = 0; it < 40; ++it) {
    const Sys s = counted(rng, 4, 10, 2);
    Sys t = s;
    add_mover(t);
    std::vector<SumProbe> plain, alone;
    for (const Sys* m : {&s, static_cast<const Sys*>(&t)}) {
      // The numbers are columns here; without their integrality they are the LP's own.
      MipProblem p = m->problem();
      for (Index n = 0; n < 4; ++n) p.is_int[n] = 0;
      std::vector<ColumnSum> sums(4);
      for (Index n = 0; n < 4; ++n) {
        ColumnSum& c = sums[static_cast<size_t>(n)];
        c.terms = ones(4 + 10 * n, 14 + 10 * n), c.ub = 10.0;
      }
      const DualSimplex lp = solved_lp(p);
      SumProbeOptions o;
      plain.push_back(probe_sums(lp, p, sums, o));
      o.alone = true;
      alone.push_back(probe_sums(lp, p, sums, o));
      o.time_limit = 0.0;
      const SumProbe none = probe_sums(lp, p, sums, o);
      CHECK(none.winners.empty() && (none.fractional == 0 || none.cut_short));
    }
    if (plain[0].fractional == 0) continue;
    for (size_t k = 0; k < 2; ++k) {
      if (alone[k].both_cols > 0) {
        CHECK(alone[k].winners.empty() && alone[k].probed == 0 && alone[k].work < plain[k].work);
      } else {
        CHECK(alone[k].work == plain[k].work && alone[k].winners.size() == plain[k].winners.size());
      }
    }
    CHECK(alone[1].both_cols > 0);
    won += alone[0].both_cols == 0 && !alone[0].winners.empty() && !plain[1].winners.empty();
  }
  std::printf("  the sums win on %d of 40 models, on none beside a column that moves the bound\n", won);
  CHECK(won >= 5);
}

// Whole solves at level 4 against level 3. Where the counts do not win, or win at the first root LP and not behind the
// cuts, the search is level 3's; where a column moves the bound on both sides they never win.
TEST(sum_cols_counts_dropped) {
  std::mt19937 rng(13523);
  int dropped = 0, lost = 0, in = 0;
  const int count = milp_test::sanitized_count(60, 3);
  for (int it = 0; it < count; ++it) {
    Sys s = counted(rng, 3, 10, 1 + it % 3);
    const bool mover = it % 4 == 3;
    if (mover) add_mover(s);
    const Model m = s.model();
    const SolverParams p = exact(1 + it % 2);
    const Counted three = solve_at(m, p, "3"), four = solve_at(m, p, "4");
    CHECK(three.d.record_reads == 0 && three.d.models == 0);  // no row with a continuous column
    CHECK(four.d.record_reads <= 1 && four.d.defined_models <= four.d.defined_won);
    if (mover) CHECK_EQ(four.d.defined_won, 0);
    in += four.d.defined_models > 0;
    if (four.d.defined_models > 0) continue;
    CHECK_EQ(four.d.models, 0);
    CHECK(same_tree(three.r, four.r));
    CHECK(four.r.stats.work >= three.r.stats.work);
    if (four.d.record_reads > 0) CHECK(four.r.stats.work > three.r.stats.work);
    (four.d.defined_won > 0 ? dropped : lost) += 1;
  }
  std::printf("  the counts went in on %d models, were dropped behind the cuts on %d, won nothing on %d\n", in, dropped,
              lost);
  CHECK((dropped >= count / 10 || milp_test::kSanitized) && lost > 0);
}

namespace {

// Periods of machines of nearly equal output and cost, a demand each with a bought remainder, and the numbers n_t of
// machines that are on, with a cost of their own, in one row over all periods. Level 3 reads its sums off the demands.
// twins: two kinds of machines, equal inside a kind but for random pairs that exclude each other. best: the optimum,
// from the best cost of every n_t over all sets of its machines and all combinations of the n_t.
Sys numbered(std::mt19937& rng, bool twins, double* best) {
  const auto in = [&rng](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  const int count = twins ? in(10, 13) : in(8, 12), periods = in(2, 3);
  Sys s;
  // [t][n]: with n machines on in period t.
  std::vector<std::vector<double>> cheapest(static_cast<size_t>(periods),
                                            std::vector<double>(static_cast<size_t>(count) + 1, kInf));
  Terms link;
  std::vector<double> fee;
  double cap = 0.0;
  for (int t = 0; t < periods; ++t) {
    const Index first = static_cast<Index>(s.cols.size());
    std::vector<double> size, cost;
    double all = 0.0;
    for (size_t k = 0; k < static_cast<size_t>(count); ++k) {
      size.push_back(twins && k > 1 ? size[k - 2] : 20.0 + in(0, 4));
      cost.push_back(twins && k > 1 ? cost[k - 2] : 100.0 + in(0, 6));
      all += size.back();
      s.col(cost.back());
    }
    const double demand = std::floor(0.01 * (twins ? in(20, 40) : in(30, 60)) * all) + 0.5;
    const Index buy = s.col(9.0, 0.0, 1000.0, false);
    fee.push_back(in(-20, 20));
    const Index number = s.col(fee.back(), 0.0, count);
    Terms need, sum = ones(first, first + count);
    for (Index k = 0; k < count; ++k) need.push_back({first + k, size[static_cast<size_t>(k)]});
    need.push_back({buy, 1.0});
    sum.push_back({number, -1.0});
    s.row(demand, kInf, need);
    s.row(0.0, 0.0, sum);
    std::vector<int> pairs;  // as sets of two machines
    for (int l = 0; twins && l < count + 2; ++l) {
      const int k1 = in(0, count - 1), k2 = in(0, count - 1), both = 1 << k1 | 1 << k2;
      if (k1 == k2 || std::find(pairs.begin(), pairs.end(), both) != pairs.end()) continue;
      s.row(-kInf, 1.0, {{first + k1, 1.0}, {first + k2, 1.0}});
      pairs.push_back(both);
    }
    link.push_back({number, static_cast<double>(in(1, 5))});
    cap += link.back().second * demand / 22.0;
    for (int set = 0; set < 1 << count; ++set) {
      if (std::any_of(pairs.begin(), pairs.end(), [&](int both) { return (set & both) == both; })) continue;
      double have = 0.0, z = 0.0;
      size_t on = 0;
      for (int k = 0; k < count; ++k) {
        if (set >> k & 1) have += size[static_cast<size_t>(k)], z += cost[static_cast<size_t>(k)], ++on;
      }
      double& at = cheapest[static_cast<size_t>(t)][on];
      at = std::min(at, z + 9.0 * std::max(0.0, demand - have));
    }
  }
  cap = std::floor(cap * 0.1 * in(8, 11));
  s.row(-kInf, cap, link);
  *best = kInf;
  std::vector<size_t> n(static_cast<size_t>(periods), 0);
  for (;;) {
    double used = 0.0, z = 0.0;
    for (size_t t = 0; t < n.size(); ++t) {
      used += link[t].second * static_cast<double>(n[t]);
      z += fee[t] * static_cast<double>(n[t]) + cheapest[t][n[t]];
    }
    if (used <= cap) *best = std::min(*best, z);
    size_t t = 0;
    while (t < n.size() && n[t] == static_cast<size_t>(count)) n[t++] = 0;
    if (t == n.size()) return s;
    ++n[t];
  }
}

}  // namespace

// Where a sum of a mixed row wins, level 4 is level 3: the record is not read.
TEST(sum_cols_counts_after_level3) {
  std::mt19937 rng(13524);
  int level3 = 0, read = 0;
  for (int it = 0; it < 20; ++it) {
    double best = 0.0;
    const Model m = numbered(rng, it % 2 == 1, &best).model();
    const SolverParams p = exact();
    const Counted three = solve_at(m, p, "3"), four = solve_at(m, p, "4");
    CHECK_EQ(three.d.record_reads, 0);
    if (three.d.models == 0) {
      read += four.d.record_reads > 0;
      continue;
    }
    ++level3;
    CHECK(four.d.models == 1 && four.d.columns == three.d.columns);
    CHECK(four.d.record_reads == 0 && four.d.defined_won == 0 && four.d.defined_models == 0);
    CHECK(same_tree(three.r, four.r) && three.r.stats.work == four.r.stats.work);
  }
  std::printf("  level 3's own sums in %d of 20 models, the record read in %d\n", level3, read);
  CHECK(level3 >= 5);
}

// No counts without presolve's record, without the cut loop, in a race, in a restart and in a sub-MIP; the models are
// such that they go in otherwise. Where nothing is read the work is level 3's too.
TEST(sum_cols_counts_need) {
  std::mt19937 rng(13525);
  int in = 0, restarted = 0, asked = 0;
  for (int it = 0; it < 60 && in < 5; ++it) {
    Sys s = counted(rng, 3, 10, 3, 2);
    add_choice(s, 3);
    const Model m = s.model();
    SolverParams p = exact();
    p.node_limit = 200;
    const Counted with = solve_at(m, p, "4");
    if (with.d.defined_models == 0) continue;
    ++in;
    CHECK(with.d.record_reads == 1 && with.d.defined_won == 1 && with.d.models == 1);
    CHECK(with.d.columns == with.d.defined_columns && with.d.defined_columns > 0);
    const auto none = [&](const SolverParams& how) {
      const Counted three = solve_at(m, how, "3"), four = solve_at(m, how, "4");
      CHECK(four.d.record_reads == 0 && four.d.defined_won == 0 && four.d.models == 0);
      if (how.deterministic) CHECK(same_tree(three.r, four.r) && three.r.stats.work == four.r.stats.work);
    };
    SolverParams raw = p;
    raw.presolve = false;
    none(raw);
    SolverParams raced = p;
    raced.deterministic = false;
    raced.threads = raced.racing = 2;
    none(raced);
    {
      const milp_test::ScopedEnv env("MILP_NO_CUTS", "1");
      none(p);
    }
    {
      milp_test::ScopedEnv env("MILP_RESTART_FRAC", "0.001");
      env.set("MILP_RESTART_FRAC2", "0.001").set("MILP_RESTART_MIN", "1").set("MILP_RESTART_MINRED", "0");
      const Counted again = solve_at(m, p, "4");
      CHECK(again.d.record_reads == 1 && again.d.models <= 1);  // the first search alone reads it
      restarted += again.d.defined_models > 0 && again.d.restarts > 0;
    }
    // The search itself: it asks for the counts once, and as a sub-MIP not at all.
    Presolver pre;
    REQUIRE(pre.run(s.problem(), PresolveOptions{}, Logger(0)) == PresolveStatus::Reduced);
    const std::vector<ColumnSum> defined = defined_of(pre);
    const milp_test::ScopedEnv env("MILP_SUM_COLS", "4");
    for (const bool sub : {false, true}) {
      SearchOptions o;
      int calls = 0;
      o.allow_sum_cols = true;
      o.sub_mip_heuristics = !sub;
      o.defined_sums = [&](double seconds, std::vector<ColumnSum>* sums) {
        CHECK(seconds > 0.0);
        *sums = defined;
        ++calls;
      };
      const MipResult r = branch_and_bound(pre.reduced(), p, Logger(0), Timer(), o);
      CHECK_EQ(calls, sub ? 0 : 1);
      if (sub) CHECK(!r.sum_root);
      asked += r.sum_root != nullptr;
    }
  }
  std::printf("  %d models with the counts, %d of them restarted, %d searches ended for them\n", in, restarted, asked);
  CHECK(in == 5 && restarted > 0 && asked > 0);
}

// The limits: a tiny limit on the probes' work leaves level 3's search; the solve's own limit on its work or its time
// ends it as it ends level 3's, whatever it is at then.
TEST(sum_cols_counts_limits) {
  std::mt19937 rng(13526);
  int in = 0;
  for (int it = 0; it < 60 && in < 2; ++it) {
    const Sys s = counted(rng, 3, 10, 3, 2);
    const Model m = s.model();
    SolverParams p = exact();
    p.node_limit = 100;
    const Counted with = solve_at(m, p, "4");
    if (with.d.defined_models == 0) continue;
    ++in;
    {
      const milp_test::ScopedEnv env("MILP_SUM_COLS_WORK", "1e-6");  // 100
      const Counted three = solve_at(m, p, "3"), four = solve_at(m, p, "4");
      CHECK(four.d.record_reads == 1 && four.d.defined_won == 0 && four.d.models == 0);
      CHECK(same_tree(three.r, four.r));
    }
    long long over3 = 0, over4 = 0;
    for (int part = 1; part <= 10; ++part) {
      SolverParams few = p;
      few.work_limit = static_cast<double>(with.r.stats.work) * part / 10;
      const Counted three = solve_at(m, few, "3"), four = solve_at(m, few, "4");
      over3 = std::max(over3, three.r.stats.work - static_cast<long long>(few.work_limit));
      over4 = std::max(over4, four.r.stats.work - static_cast<long long>(few.work_limit));
      CHECK(four.r.bound <= with.r.objective + 1e-6);
      if (four.r.has_solution) CHECK(m.violation(four.r.x).max() <= 1e-6);
    }
    std::printf("  work %lld, over its limit by at most %lld at level 3, %lld at level 4\n", with.r.stats.work, over3,
                over4);
    CHECK(over4 <= 1000000);
    SolverParams none = p;
    none.time_limit = 0.0;
    const Counted no_time = solve_at(m, none, "4");
    CHECK(no_time.d.defined_won == 0 && no_time.d.models == 0 && no_time.r.bound <= with.r.objective + 1e-6);
    // The time runs out while the record is read: no counts, and the search ends at its limit.
    Presolver pre;
    REQUIRE(pre.run(s.problem(), PresolveOptions{}, Logger(0)) == PresolveStatus::Reduced);
    const std::vector<ColumnSum> defined = defined_of(pre);
    const milp_test::ScopedEnv env("MILP_SUM_COLS", "4");
    SolverParams late = p;
    late.time_limit = 0.2;
    SearchOptions o;
    o.allow_sum_cols = true;
    o.defined_sums = [&](double seconds, std::vector<ColumnSum>* sums) {
      std::this_thread::sleep_for(std::chrono::duration<double>(seconds + 0.01));
      *sums = defined;
    };
    const MipResult r = branch_and_bound(pre.reduced(), late, Logger(0), Timer(), o);
    CHECK(!r.sum_root && r.status != Status::Infeasible);
  }
  CHECK_EQ(in, 2);
}

// Small models whose optimum is known by enumeration, with the switch off, at level 4, and at level 4 with the counts
// alone (MILP_SUM_COLS_SRC=0: no sum of level 3's comes first).
TEST(sum_cols_counts_enumerated) {
  std::mt19937 rng(13527);
  const int count = milp_test::sanitized_count(300, 10);
  int in = 0, wrong = 0, open = 0;
  long long nodes[3] = {0, 0, 0};
  for (int it = 0; it < count; ++it) {
    double best = 0.0;
    const Sys s = it % 3 == 0 ? counted(rng, 3, 8 + it % 5, 1 + it % 4, 2, &best) : numbered(rng, it % 3 == 1, &best);
    const Model m = s.model();
    const SolverParams p = exact(1 + it % 2);
    for (int arm = 0; arm < 3; ++arm) {
      const milp_test::ScopedEnv env("MILP_SUM_COLS_SRC", arm == 2 ? "0" : nullptr);
      const Counted c = solve_at(m, p, arm == 0 ? "0" : "4");
      const double tol = 1e-6 * std::max(1.0, std::abs(best));
      const bool done = c.r.status == Status::Optimal;
      const bool ok = (done || c.r.status == Status::NodeLimit) && c.r.has_solution && c.r.bound <= best + tol &&
                      c.r.objective >= best - tol && (!done || c.r.objective <= best + tol) &&
                      m.violation(c.r.x).max() <= 1e-6;
      if (!CHECK(ok)) {
        ++wrong;
        std::printf("  model %d arm %d: %s %.12g, bound %.12g, optimum %.12g\n", it, arm, to_string(c.r.status),
                    c.r.objective, c.r.bound, best);
      }
      open += !done;
      in += c.d.defined_models > 0;
      nodes[arm] += c.r.stats.nodes;
    }
  }
  std::printf("  %d models: %d wrong, %d runs at their node limit, the counts in %d; nodes %lld off, %lld at 4, %lld with "
              "the counts alone\n",
              count, wrong, open, in, nodes[0], nodes[1], nodes[2]);
  CHECK(in > 0 || milp_test::kSanitized);
}

// ---- MILP_LOT_BOUNDS=2 (T-1386, off by default): level 3's probe goes on past its limit while every sum wins
// (SumProbeOptions::while_winning).

namespace {

struct LotBounds {
  explicit LotBounds(int mode) { set_lot_bounds(mode); }
  ~LotBounds() { set_lot_bounds(-1); }
};

// machines() with one size a period and costs less than 1 apart, where every sum wins; in `mixed` periods the costs are
// farther apart, and the sums over columns of one cost there mostly lose.
Sys alike(std::mt19937& rng, Index count, Index periods, Index mixed = 0) {
  Sys s;
  const Index all = s.col(8.0 * periods, 0.0, 1000.0, false);  // in every row, so that the periods do not fall apart
  for (Index t = 0; t < periods; ++t) {
    const Index first = static_cast<Index>(s.cols.size());
    const double size = 20.0 + static_cast<double>(rng() % 5), cost = 100.0 + static_cast<double>(rng() % 40);
    Terms a;
    for (Index k = 0; k < count; ++k) {
      s.col(cost + (t < mixed ? 1.0 : 0.1) * static_cast<double>(rng() % 7));
      a.push_back({first + k, size});
    }
    a.push_back({s.col(9.0, 0.0, 1000.0, false), 1.0});
    a.push_back({all, 1.0});
    const double need = 2.3 + static_cast<double>(rng() % static_cast<unsigned>(count - 4)) + 0.1 * static_cast<double>(rng() % 5);
    s.row(size * need, kInf, a);
  }
  return s;
}

// The sums of a probe in its order, and what its winners are.
struct Traced {
  SumProbe r;
  std::vector<Index> order;
  bool won(Index sum) const {
    return std::any_of(r.winners.begin(), r.winners.end(), [&](const SumWinner& w) { return w.sum == sum; });
  }
  // How many of the first sums win, up to the first that does not.
  Index wins() const {
    size_t k = 0;
    while (k < order.size() && won(order[k])) ++k;
    return static_cast<Index>(k);
  }
};
Traced traced(const DualSimplex& lp, const MipProblem& p, const std::vector<ColumnSum>& sums, long long limit, bool winning) {
  Traced t;
  SumProbeOptions o;
  o.work_limit = limit;
  o.while_winning = winning;
  o.trace = [&](Index s, double, double, long long) { t.order.push_back(s); };
  t.r = probe_sums(lp, p, sums, o);
  return t;
}

bool same_probe(const Traced& a, const Traced& b) {
  return a.order == b.order && a.r.work == b.r.work && a.r.iterations == b.r.iterations && a.r.work_out == b.r.work_out &&
         a.r.cut_short == b.r.cut_short && a.r.probed == b.r.probed && a.r.probed_cols == b.r.probed_cols &&
         a.r.winners.size() == b.r.winners.size() && a.r.best_sum_score == b.r.best_sum_score;
}

}  // namespace

// Past the limit the probe tries sums up to the first that does not win. Where one lost within the limit, where none was
// tried by then, and where the limit is not reached, it is the probe without the switch, to the unit of Work.
TEST(sum_cols_while_winning) {
  std::mt19937 rng(13864);
  int none_tried = 0, lost_before = 0, lost_after = 0, all_won = 0, in_time = 0;
  for (int it = 0; it < 40; ++it) {
    const MipProblem p = alike(rng, 12, 9, it % 4).problem();
    const SumCandidates c = collect_sums(p);
    const DualSimplex lp = solved_lp(p);
    const Traced all = traced(lp, p, c.sums, 0, false);
    REQUIRE(!all.r.work_out && !all.r.cut_short);
    const Index total = all.r.probed, wins = all.wins();
    if (total == 0) continue;
    CHECK(same_probe(all, traced(lp, p, c.sums, 0, true)));  // 1e8, far above its need
    for (int part = -1; part <= 10; ++part) {
      const long long limit = part < 0 ? all.r.work_cols / 2 : all.r.work_cols + (all.r.work - all.r.work_cols) * part / 9;
      const Traced off = traced(lp, p, c.sums, limit, false), on = traced(lp, p, c.sums, limit, true);
      CHECK_EQ(off.r.went_on, 0);
      const Index tried = off.r.probed;
      if (!off.r.work_out || tried == 0 || tried > wins) {
        CHECK(same_probe(off, on) && on.r.went_on == 0);
        (!off.r.work_out ? in_time : tried == 0 ? none_tried : lost_before) += 1;
        continue;
      }
      const Index expected = std::min<Index>(wins + 1, total);
      CHECK_EQ(on.r.probed, expected);
      CHECK((on.r.went_on > 0) == (on.r.work > limit) && on.r.went_on <= expected && !on.r.cut_short);
      CHECK_EQ(on.r.work_out, expected < total);
      CHECK_EQ(on.r.winners.size(), static_cast<size_t>(wins));
      CHECK(std::equal(on.order.begin(), on.order.end(), all.order.begin()));
      CHECK(on.r.work >= off.r.work && on.r.work <= all.r.work);
      if (expected == total) CHECK(on.r.work == all.r.work && on.r.iterations == all.r.iterations);
      for (const SumWinner& w : on.r.winners) {
        CHECK(std::any_of(all.r.winners.begin(), all.r.winners.end(), [&](const SumWinner& a) {
          return a.sum == w.sum && a.down == w.down && a.up == w.up && a.score == w.score;
        }));
      }
      (wins < total ? lost_after : all_won) += 1;
    }
  }
  std::printf("  past the limit: %d probes to a sum that loses, %d to the last sum; as without: %d with none tried, %d with "
              "one lost, %d within the limit\n", lost_after, all_won, none_tried, lost_before, in_time);
  CHECK(lost_after >= 10 && all_won >= 10 && none_tried >= 10 && lost_before >= 10 && in_time >= 10);
}

// A model where more than kMaxSumColumns sums win: past the limit the probe ends with that many, within it as without.
TEST(sum_cols_while_winning_most) {
  std::mt19937 rng(13865);
  int found = 0;
  for (int it = 0; it < 20 && found < 3; ++it) {
    const MipProblem p = alike(rng, 12, 60).problem();
    const SumCandidates c = collect_sums(p);
    const DualSimplex lp = solved_lp(p);
    const Traced all = traced(lp, p, c.sums, 4000000000LL, false);
    REQUIRE(!all.r.work_out);
    const Index most = static_cast<Index>(kMaxSumColumns);
    if (all.wins() <= most) continue;
    ++found;
    CHECK(all.r.winners.size() > kMaxSumColumns);
    const long long limit = all.r.work_cols + (all.r.work - all.r.work_cols) / 6;
    const Traced off = traced(lp, p, c.sums, limit, false), on = traced(lp, p, c.sums, limit, true);
    CHECK(off.r.work_out && off.r.probed > 0 && off.r.probed < most);
    CHECK(on.r.work_out && !on.r.cut_short && on.r.probed == most && on.r.winners.size() == kMaxSumColumns);
    CHECK_EQ(select_sums(p, c.sums, on.r, 1000000).size(), kMaxSumColumns);
    CHECK(same_probe(all, traced(lp, p, c.sums, 4000000000LL, true)));
  }
  CHECK(found > 0);
}

// The caller's limits hold past the probe's own: its Work stop and its time end the probe without winners.
TEST(sum_cols_while_winning_limits) {
  std::mt19937 rng(13866);
  int found = 0;
  for (int it = 0; it < 20 && found < 2; ++it) {
    const MipProblem p = alike(rng, 40, 12).problem();
    const SumCandidates c = collect_sums(p);
    const DualSimplex lp = solved_lp(p);
    const Traced all = traced(lp, p, c.sums, 0, false);
    if (all.wins() < all.r.probed || all.r.probed < 6) continue;
    const long long limit = all.r.work_cols + (all.r.work - all.r.work_cols) / 5;
    const Traced off = traced(lp, p, c.sums, limit, false), on = traced(lp, p, c.sums, limit, true);
    if (off.r.probed == 0) continue;
    ++found;
    CHECK(on.r.probed == all.r.probed && on.r.work == all.r.work && !on.r.cut_short);
    for (int part = 1; part <= 4; ++part) {
      const long long most = off.r.work + (on.r.work - off.r.work) * part / 5, w0 = work::now();
      const work::StopScope stop(w0 + most);
      const Traced cut = traced(lp, p, c.sums, limit, true);
      CHECK(cut.r.cut_short && cut.r.winners.empty() && cut.r.probed >= off.r.probed && cut.r.probed < on.r.probed);
      CHECK(work::now() - w0 <= most + on.r.work / 6);
    }
    if (found > 1) continue;
    // The time runs out behind the second sum past the limit.
    SumProbeOptions o;
    o.work_limit = limit;
    o.while_winning = true;
    o.time_limit = 2.0;
    Index tried = 0;
    o.trace = [&](Index, double, double, long long) {
      if (++tried == off.r.probed + 2) std::this_thread::sleep_for(std::chrono::milliseconds(2050));
    };
    const SumProbe late = probe_sums(lp, p, c.sums, o);
    CHECK(late.cut_short && late.winners.empty() && late.probed <= off.r.probed + 2);
    CHECK(select_sums(p, c.sums, late, 1000000).empty());
  }
  CHECK_EQ(found, 2);
}

// Whole solves at level 3 with a probe's limit below its need: the answers are those without sums, the solve ends no later
// past its own limit on the Work than without the switch, and where no probe went on it is the search without it.
TEST(sum_cols_while_winning_solves) {
  std::mt19937 rng(13867);
  int went_on = 0, more = 0, whole = 0, same = 0;
  long long over = 0, further = 0;  // past the Work limit, and more than without the switch
  const int count = milp_test::sanitized_count(24, 6);
  for (int it = 0; it < count; ++it) {
    const Model m = machines(rng, 8 + it % 3 * 2, 4 + it % 4).model();
    SolverParams p = exact(1 + it % 2);
    p.node_limit = -1;
    const Counted none = solve_at(m, p, "0"), wide = solve_at(m, p, "3");
    REQUIRE(none.r.status == Status::Optimal);
    for (const char* factor : {"4e-5", "7e-5", "1e-4"}) {
      const milp_test::ScopedEnv env("MILP_SUM_COLS_WORK", factor);
      const Counted off = solve_at(m, p, "3");
      const LotBounds scope(2);
      const Counted on = solve_at(m, p, "3");
      CHECK(off.d.winning_probes == 0 && off.d.went_on == 0 && on.d.winning_probes > 0);
      for (const Counted* c : {&off, &on}) {
        CHECK(c->r.status == Status::Optimal);
        CHECK_NEAR(c->r.objective, none.r.objective, 1e-6 * (1.0 + std::abs(none.r.objective)));
        CHECK(m.violation(c->r.x).max() <= 1e-6);
      }
      if (on.d.went_on == 0) {
        ++same;
        CHECK(same_tree(off.r, on.r) && off.r.stats.work == on.r.stats.work);
        continue;
      }
      ++went_on;
      more += on.d.columns > off.d.columns;
      if (on.d.columns == wide.d.columns) {  // to its last winner: the search with a limit far above the probe's need
        ++whole;
        CHECK(same_tree(wide.r, on.r));
      }
      if (it % 4 != 0) continue;
      for (int part = 1; part <= 6; ++part) {
        SolverParams few = p;
        few.work_limit = static_cast<double>(on.r.stats.work) * part / 8;
        const Counted c = solve_at(m, few, "3"), plain = [&] {
          const LotBounds without(0);
          return solve_at(m, few, "3");
        }();
        over = std::max(over, c.r.stats.work - static_cast<long long>(few.work_limit));
        further = std::max(further, c.r.stats.work - std::max(plain.r.stats.work, static_cast<long long>(few.work_limit)));
        CHECK(c.r.bound <= none.r.objective + 1e-6 * (1.0 + std::abs(none.r.objective)));
        if (c.r.has_solution) CHECK(m.violation(c.r.x).max() <= 1e-6);
      }
    }
  }
  std::printf("  %d solves whose probe went on, %d of them with more sums, %d with all that win; %d as without; past the Work "
              "limit by at most %lld, by %lld more than without\n", went_on, more, whole, same, over, further);
  CHECK((went_on >= 10 && more >= 10 && whole >= 10 && same >= 10) || milp_test::kSanitized);
  CHECK(further <= 100000);
}

// Switched off with the machinery: at the levels 0, 1 and 2, without the cut loop and in a race no probe goes on, and the
// deterministic runs are those without the switch, to their Work.
TEST(sum_cols_while_winning_needs) {
  std::mt19937 rng(13868);
  int in = 0;
  for (int it = 0; it < 6; ++it) {
    const Model m = machines(rng, 12, 6).model();
    SolverParams p = exact();
    p.node_limit = 100;
    const milp_test::ScopedEnv env("MILP_SUM_COLS_WORK", "1e-4");
    const auto at = [&](const SolverParams& how, const char* level, int mode) {
      const LotBounds scope(mode);
      return solve_at(m, how, level);
    };
    in += at(p, "3", 2).d.went_on > 0;
    CHECK(at(p, "3", 1).d.winning_probes == 0);  // the other rule
    for (const char* level : {"0", "1", "2"}) {
      const Counted off = at(p, level, 0), on = at(p, level, 2);
      CHECK_EQ(on.d.winning_probes, 0);
      CHECK(same_tree(off.r, on.r) && off.r.stats.work == on.r.stats.work);
    }
    {
      const milp_test::ScopedEnv no_cuts("MILP_NO_CUTS", "1");
      const Counted off = at(p, "3", 0), on = at(p, "3", 2);
      CHECK_EQ(on.d.winning_probes, 0);
      CHECK(same_tree(off.r, on.r) && off.r.stats.work == on.r.stats.work);
    }
    SolverParams raced = p;
    raced.deterministic = false;
    raced.threads = raced.racing = 2;
    const Counted race = at(raced, "3", 2);
    CHECK(race.d.winning_probes == 0 && race.d.went_on == 0 && race.d.models == 0);
  }
  std::printf("  the probe goes on in %d of 6 models\n", in);
  CHECK(in >= 3);
}

// Level 4's probe of the counts keeps its limit: with the switch the same search, to its Work, also where the limit ends
// that probe while every count has won.
TEST(sum_cols_while_winning_counts) {
  std::mt19937 rng(13869);
  int in = 0, limited = 0;
  for (int it = 0; it < 40 && limited < 5; ++it) {
    const Model m = counted(rng, 4, 10, 3, 2).model();
    SolverParams p = exact();
    p.node_limit = 60;
    const Counted full = solve_at(m, p, "4");
    if (full.d.defined_models == 0) continue;
    for (const char* factor : {"1", "2e-3", "1e-3", "5e-4", "2.5e-4"}) {
      const milp_test::ScopedEnv env("MILP_SUM_COLS_WORK", factor);
      const Counted off = solve_at(m, p, "4");
      const LotBounds scope(2);
      const Counted on = solve_at(m, p, "4");
      CHECK(on.d.went_on == 0);  // level 3 has no sums of its own here
      CHECK(same_tree(off.r, on.r) && off.r.stats.work == on.r.stats.work);
      CHECK(off.d.record_reads == on.d.record_reads && off.d.defined_won == on.d.defined_won &&
            off.d.defined_columns == on.d.defined_columns);
      ++in;
      limited += off.d.defined_won > 0 && off.d.defined_columns < full.d.defined_columns;
    }
  }
  std::printf("  %d pairs of runs with counts, in %d the limit left out some that win\n", in, limited);
  CHECK(in > 0 && limited > 0);
}
