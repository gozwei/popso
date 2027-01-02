// MILP_MERGE_ITEMS (T-0962; on by default since T-0993): interchangeable items merged into integer counts (presolve/merge_items.hpp). Small models
// against every integer point they have, the split on its own, what must keep a row out of a class, a step of the proof
// left out, the limits, and the presolver and the solver around it.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/presolve/merge_items.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Terms = std::vector<std::pair<int, double>>;
using Point = std::vector<double>;

// A model by its columns and rows, so that a test can mutate, permute and enumerate it.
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
  int row(double lb, double ub, Terms a = {}) {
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
};

MipProblem problem(const Model& m) {
  MipProblem p;
  REQUIRE(MipProblem::from_model(m, &p));
  return p;
}
MipProblem problem(const Sys& s) { return problem(s.model()); }

// Every class that there is, however few columns it saves.
MergeItemsOptions all_of_them(int broken = 0) {
  MergeItemsOptions o;
  o.min_share = 0.0;
  o.broken = broken;
  return o;
}

double cost_of(const MipProblem& p, const Point& x) {
  double z = p.offset;
  for (size_t j = 0; j < x.size(); ++j) z += p.cost[j] * x[j];
  return z;
}

// The largest miss of a row or a bound, and of an integer column's integrality.
double miss(const MipProblem& p, const Point& x) {
  Point act(static_cast<size_t>(p.num_rows()), 0.0);
  double worst = 0.0;
  for (Index j = 0; j < p.num_cols(); ++j) {
    worst = std::max({worst, p.col_lb[j] - x[j], x[j] - p.col_ub[j]});
    if (p.is_int[j]) worst = std::max(worst, std::abs(x[j] - std::round(x[j])));
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) act[p.A.index[e]] += p.A.value[e] * x[j];
  }
  for (Index i = 0; i < p.num_rows(); ++i) worst = std::max({worst, p.row_lb[i] - act[i], act[i] - p.row_ub[i]});
  return worst;
}

// Every feasible point of a problem over integers with finite bounds, a row missed by at most tol. f(point).
template <class F>
void enumerate(const MipProblem& p, F&& f, double tol = 0.0) {
  Point x = p.col_lb;
  for (;;) {
    if (miss(p, x) <= tol) f(x);
    size_t k = 0;
    while (k < x.size() && x[k] == p.col_ub[k]) x[k] = p.col_lb[k], ++k;
    if (k == x.size()) return;
    x[k] += 1.0;
  }
}

std::function<int(int, int)> picker(std::mt19937& rng) {
  return [&rng](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
}

// A random model with one or two classes of items beside shared rows; at most `most` columns. Its rows and columns come
// in a random order, so that the items' columns do not match by their numbers. Bounds may be negative; a class may have
// two equal columns in each item, and one item may differ from the others in one thing.
Sys random_items(std::mt19937& rng, int most) {
  auto pick = picker(rng);
  Sys s;
  const int shared = pick(1, 3);
  for (int r = 0; r < shared; ++r) s.row(-kInf, kInf);
  int left = most;
  for (int c = 0; c < 2 && left >= 4; ++c) {
    const int len = pick(2, std::min(3, left / 2)), items = pick(2, std::min(5, left / len));
    left -= len * items;
    std::vector<Sys::Col> col;
    std::vector<int> sign;
    std::vector<std::vector<double>> entry(static_cast<size_t>(shared), std::vector<double>(static_cast<size_t>(len), 0.0));
    for (int j = 0; j < len; ++j) {
      const double lb = pick(0, 4) == 0 ? -1.0 : 0.0;
      col.push_back({static_cast<double>(pick(-9, 9)), lb, lb + pick(1, most <= 8 ? 2 : 1)});
      sign.push_back(pick(0, 3) == 0 ? -1 : 1);
      for (std::vector<double>& e : entry) e[static_cast<size_t>(j)] = pick(0, 4) < 3 ? pick(-3, 7) : 0;
    }
    if (pick(0, 4) == 0) {  // two equal columns
      col[1] = col[0], sign[1] = sign[0];
      for (std::vector<double>& e : entry) e[1] = e[0];
    }
    const double lo = pick(-1, 1), up = lo + (pick(0, 2) == 0 ? 1 : 0);
    const int kind = pick(0, 5);
    const int odd = pick(0, 3) == 0 ? pick(0, items - 1) : -1, what = pick(0, 7);
    for (int i = 0; i < items; ++i) {
      const int r = s.row(kind == 0 ? -kInf : lo, kind == 1 ? kInf : up);
      if (i == odd && what == 0) s.rows[static_cast<size_t>(r)].ub += 1.0;
      for (int j = 0; j < len; ++j) {
        Sys::Col own = col[static_cast<size_t>(j)];
        if (i == odd && j == 0 && what == 1) own.cost += 1.0;
        if (i == odd && j == 0 && what == 2) own.ub += 1.0;
        const int x = s.col(own.cost, own.lb, own.ub);
        s.rows[static_cast<size_t>(r)].a.push_back({x, static_cast<double>(sign[static_cast<size_t>(j)])});
        for (int q = 0; q < shared; ++q) {
          double v = entry[static_cast<size_t>(q)][static_cast<size_t>(j)];
          if (i == odd && j == 0 && q == 0 && what >= 3) v += pick(1, 5);
          if (v != 0.0) s.rows[static_cast<size_t>(q)].a.push_back({x, v});
        }
      }
    }
  }
  for (int r = 0; r < shared; ++r) {
    Sys::Row& row = s.rows[static_cast<size_t>(r)];
    double low = 0.0, high = 0.0;
    for (const auto& [j, v] : row.a) {
      const Sys::Col& c = s.cols[static_cast<size_t>(j)];
      low += std::min(v * c.lb, v * c.ub), high += std::max(v * c.lb, v * c.ub);
    }
    row.ub = std::floor(low + (high - low) * pick(20, 60) / 100.0);
    if (pick(0, 3) == 0) row.lb = std::floor(low + (high - low) * pick(5, 25) / 100.0);
    if (row.lb > row.ub) row.lb = row.ub;
  }
  // In a random order.
  std::vector<int> at(s.cols.size());
  std::iota(at.begin(), at.end(), 0);
  std::shuffle(at.begin(), at.end(), rng);
  Sys t;
  t.cols.resize(s.cols.size());
  for (size_t j = 0; j < at.size(); ++j) t.cols[static_cast<size_t>(at[j])] = s.cols[j];
  t.rows = s.rows;
  for (Sys::Row& r : t.rows) {
    for (auto& [j, v] : r.a) j = at[static_cast<size_t>(j)];
  }
  std::shuffle(t.rows.begin(), t.rows.end(), rng);
  return t;
}

// Is the merged problem of p the same problem? Its points are the sums of p's points, every one of them, and the split of
// each is one of p's points with these sums and this objective. Returns what is wrong, "" if nothing.
std::string compare(const MipProblem& p, const MergeItemsResult& r) {
  std::set<Point> sums, points;
  bool cost = true;
  enumerate(p, [&](const Point& x) {
    const Point y = r.map.sum(x);
    cost = cost && std::abs(cost_of(p, x) - cost_of(r.problem, y)) < 1e-9;
    sums.insert(y);
  });
  if (!cost) return "the objective of a sum";
  std::string wrong;
  enumerate(r.problem, [&](const Point& y) {
    points.insert(y);
    const Point x = r.map.split(y);
    if (miss(p, x) != 0.0) wrong = "a split that is no point";
    else if (r.map.sum(x) != y) wrong = "a split with other sums";
    else if (std::abs(cost_of(p, x) - cost_of(r.problem, y)) >= 1e-9) wrong = "the objective of a split";
  });
  if (!wrong.empty()) return wrong;
  return sums == points ? "" : "other points";
}

// A model with one class: `items` equal rows over `len` columns, in two capacity rows, with a continuous column beside.
Sys trucks(int items = 4, int len = 3) {
  Sys s;
  const int cap0 = s.row(-kInf, 9.0), cap1 = s.row(2.0, 20.0);
  for (int i = 0; i < items; ++i) {
    const int r = s.row(1.0, 1.0);
    for (int j = 0; j < len; ++j) {
      const int x = s.col(-3.0 + j, 0.0, 1.0);
      s.rows[static_cast<size_t>(r)].a.push_back({x, 1.0});
      s.rows[static_cast<size_t>(cap0)].a.push_back({x, 2.0 + j});
      s.rows[static_cast<size_t>(cap1)].a.push_back({x, 5.0 - j});
    }
  }
  s.rows[static_cast<size_t>(cap0)].a.push_back({s.col(1.5, 0.0, 4.0, false), -1.0});
  return s;
}

SolverParams quiet() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// The cases of a randomized test, n of them (n / part under a sanitizer), or of a long run: MILP_FUZZ_ITERS cases from
// MILP_FUZZ_SEED on.
int cases(int n, int part) {
  const char* v = std::getenv("MILP_FUZZ_ITERS");
  return v ? std::atoi(v) : milp_test::sanitized_count(n, part);
}
std::mt19937 random_case(unsigned seed, int it) {
  const char* v = std::getenv("MILP_FUZZ_SEED");
  return std::mt19937((v ? static_cast<unsigned>(std::atoi(v)) : seed) + static_cast<unsigned>(it));
}

}  // namespace

TEST(merge_items_enumeration) {
  long long merged = 0, items = 0, feasible = 0;
  const int count = cases(1500, 5);
  for (int it = 0; it < count; ++it) {
    std::mt19937 rng = random_case(9620000u, it);
    const MipProblem p = problem(random_items(rng, it % 3 == 0 ? 12 : 8));
    const MergeItemsResult r = merge_items(p, all_of_them());
    CHECK_EQ(r.merged, r.classes > 0);
    if (!r.merged) continue;
    ++merged, items += r.items;
    CHECK_EQ(r.problem.num_cols(), p.num_cols() - r.saved);
    CHECK_EQ(r.problem.num_rows(), p.num_rows() - r.saved_rows);
    const std::string wrong = compare(p, r);
    CHECK_EQ(wrong, std::string());
    enumerate(r.problem, [&](const Point&) { ++feasible; });
    if (!wrong.empty()) std::fprintf(stderr, "  case %d: %s\n", it, wrong.c_str());
  }
  std::printf("  merged %lld models, %lld items, %lld points\n", merged, items, feasible);
  CHECK(merged > count * 3 / 5);
  CHECK(feasible > merged);
}

// The enumeration sees a step of the proof left out: the entries elsewhere not compared; a merged side of k - 1 items.
TEST(merge_items_broken_proof) {
  for (int broken : {1, 2}) {
    int wrong = 0, merged = 0;
    const int count = cases(800, 2);
    for (int it = 0; it < count; ++it) {
      std::mt19937 rng = random_case(9620000u, it);
      const MipProblem p = problem(random_items(rng, 8));
      const MergeItemsResult r = merge_items(p, all_of_them(broken));
      if (!r.merged) continue;
      ++merged;
      wrong += !compare(p, r).empty();
    }
    std::printf("  broken %d: %d of %d merged models wrong\n", broken, wrong, merged);
    CHECK(wrong > count / 40);
  }
}

// The split alone, on classes too large to enumerate: large values, negative and infinite bounds, both signs, and values
// off their integers by less than the integrality tolerance.
TEST(merge_items_split) {
  const int count = cases(3000, 1);
  for (int it = 0; it < count; ++it) {
    std::mt19937 rng = random_case(9621000u, it);
    auto pick = picker(rng);
    const int items = pick(2, 40), len = pick(1, 12);
    ItemMerge m;
    ItemClass c;
    c.items = items, c.cols = len, c.row = 0;
    m.model_cols = items * len;
    m.classes.push_back(c);
    Point x;  // a point of the merged problem, made from one of the model
    std::vector<int> sum(static_cast<size_t>(items), 0);
    const bool wide = pick(0, 3) == 0;
    for (int j = 0; j < len; ++j) {
      const int lb = pick(-2, 1), range = wide ? pick(0, 100000) : pick(0, 3), s = pick(0, 2) == 0 ? -1 : 1;
      m.sign.push_back(static_cast<signed char>(s));
      m.lb.push_back(pick(0, 9) == 0 ? -kInf : lb);
      m.ub.push_back(pick(0, 9) == 0 ? kInf : lb + range);
      m.target.push_back(j);
      double total = 0.0;
      for (int i = 0; i < items; ++i) {
        const int v = lb + pick(0, range);
        total += v;
        sum[static_cast<size_t>(i)] += s * v;
      }
      x.push_back(total);
    }
    const int side = pick(0, 3);
    m.classes[0].lo = side == 0 ? -kInf : *std::min_element(sum.begin(), sum.end());
    m.classes[0].up = side == 1 ? kInf : *std::max_element(sum.begin(), sum.end());
    double all = 0.0;
    for (int v : sum) all += v;
    if (side == 2) {  // the tightest sides that the sums allow
      m.classes[0].lo = std::floor(all / items), m.classes[0].up = std::ceil(all / items);
    }
    for (int i = 0; i < items; ++i) {
      for (int j = 0; j < len; ++j) m.columns.push_back(i * len + j);
    }
    for (int j = 0; j < len; ++j) m.kept.push_back(j);
    const bool off = pick(0, 1) == 1;
    double most = 0.0;
    if (off) {
      for (size_t j = 0; j < x.size(); ++j) {
        const double d = 1e-7 * pick(-9, 9);
        if (x[j] + d < items * m.lb[j] || x[j] + d > items * m.ub[j]) continue;
        x[j] += d, most += std::abs(d);
      }
    }
    const Point y = m.split(x);
    const Point back = m.sum(y);
    for (size_t j = 0; j < x.size(); ++j) CHECK_NEAR(back[j], x[j], off ? 1e-9 * std::max(1.0, std::abs(x[j])) : 0.0);
    double miss_row = 0.0, miss_bound = 0.0, miss_int = 0.0;
    for (int i = 0; i < items; ++i) {
      double a = 0.0;
      for (int j = 0; j < len; ++j) {
        const double v = y[static_cast<size_t>(i * len + j)];
        a += m.sign[static_cast<size_t>(j)] * v;
        miss_bound = std::max({miss_bound, m.lb[static_cast<size_t>(j)] - v, v - m.ub[static_cast<size_t>(j)]});
        miss_int = std::max(miss_int, std::abs(v - std::round(v)));
      }
      miss_row = std::max({miss_row, m.classes[0].lo - a, a - m.classes[0].up});
    }
    CHECK_EQ(miss_bound, 0.0);
    CHECK(miss_row <= (off ? most + 1e-9 : 0.0));
    CHECK(miss_int <= (off ? 1e-6 : 0.0));
  }
}

// Values that are not integral at all (an LP's point): a fractional point of every row and bound.
TEST(merge_items_split_fractional) {
  const Sys s = trucks();
  const MipProblem p = problem(s);
  const MergeItemsResult r = merge_items(p, all_of_them());
  REQUIRE(r.merged);
  REQUIRE(r.problem.num_cols() == 4);
  const Point y = {1.5, 1.25, 1.25, 3.0};
  const Point x = r.map.split(y);
  CHECK(r.map.sum(x) == y);
  for (size_t j = 0; j < 12; ++j) CHECK(x[j] == y[j % 3] / 4.0);
  // Beyond its bounds a sum is taken at them.
  const Point z = r.map.split({5.0, -1.0, 0.0, 3.0});
  CHECK(r.map.sum(z) == (Point{4.0, 0.0, 0.0, 3.0}));
}

TEST(merge_items_shapes) {
  auto run = [](const Sys& s) { return merge_items(problem(s), all_of_them()); };
  const Sys base = trucks();
  {
    const MergeItemsResult r = run(base);
    CHECK(r.merged && r.classes == 1 && r.items == 4 && r.saved == 9 && r.saved_rows == 3);
    CHECK_EQ(r.integers, 12);
    CHECK_EQ(r.problem.num_rows(), 3);
    CHECK(r.problem.row_lb[2] == 4.0 && r.problem.row_ub[2] == 4.0);
    CHECK(r.problem.col_ub[0] == 4.0 && r.problem.cost[1] == -2.0 && r.problem.is_int[0] && !r.problem.is_int[3]);
  }
  auto items_after = [&](const std::function<void(Sys&)>& change) {
    Sys s = base;
    change(s);
    const MergeItemsResult r = run(s);
    return r.classes == 0 ? 0 : static_cast<int>(r.items);
  };
  // One thing changed in one item: that item stays out, the other three are merged.
  CHECK_EQ(items_after([](Sys& s) { s.rows[0].a[4].second += 1.0; }), 3);         // a capacity entry
  CHECK_EQ(items_after([](Sys& s) { s.rows[0].a[4].second *= 1.0 + 1e-15; }), 3);  // by its last bit
  CHECK_EQ(items_after([](Sys& s) { s.rows[1].a.erase(s.rows[1].a.begin() + 4); }), 3);
  CHECK_EQ(items_after([](Sys& s) { s.cols[4].cost += 1.0; }), 3);
  CHECK_EQ(items_after([](Sys& s) { s.cols[4].ub = 2.0; }), 3);
  CHECK_EQ(items_after([](Sys& s) { s.cols[4].lb = -1.0; }), 3);
  CHECK_EQ(items_after([](Sys& s) { s.rows[3].ub = 2.0; }), 3);
  CHECK_EQ(items_after([](Sys& s) { s.rows[3].lb = 0.0; }), 3);
  CHECK_EQ(items_after([](Sys& s) { s.rows[3].a[1].second = -1.0; }), 3);
  CHECK_EQ(items_after([](Sys& s) { s.rows[3].a[1].second = 2.0; }), 3);
  CHECK_EQ(items_after([](Sys& s) { s.cols[4].integer = false; }), 3);
  CHECK_EQ(items_after([](Sys& s) { s.rows[3].a.push_back({12, 1.0}); }), 3);  // the continuous column in the row
  CHECK_EQ(items_after([](Sys& s) { s.row(-kInf, 1.0, {{4, 1.0}, {12, 1.0}}); }), 3);  // a row that only it is in
  // Something that breaks every item: nothing is merged.
  auto each = [](const std::function<void(Sys&, size_t)>& f) {
    return [f](Sys& s) { for (size_t i = 2; i < 6; ++i) f(s, i); };
  };
  CHECK_EQ(items_after(each([](Sys& s, size_t i) { s.rows[i].ub = 1.5; })), 0);  // sides that are no integers
  CHECK_EQ(items_after(each([](Sys& s, size_t i) { s.rows[i].lb = 0.5; })), 0);
  CHECK_EQ(items_after(each([](Sys& s, size_t i) { s.rows[i].a[0].second = 2.0; })), 0);
  CHECK_EQ(items_after(each([](Sys& s, size_t i) { s.cols[3 * (i - 2) + 1].integer = false; })), 0);
  CHECK_EQ(items_after(each([](Sys& s, size_t i) { s.rows[i].lb = -kInf, s.rows[i].ub = kInf; })), 0);
  {
    // The point of 1/2: four items x <= 1/2 over binaries have no 1 at all, one row X <= 2 would allow two.
    MipProblem p = problem(base);
    for (Index i = 2; i < 6; ++i) p.row_lb[i] = 0.0, p.row_ub[i] = 0.5;
    CHECK_EQ(merge_items(p, all_of_them()).classes, 0);
    // Bounds of 1/2 (from_model rounds them; a caller's problem may have them).
    p = problem(base);
    for (Index j = 0; j < 12; ++j) p.col_ub[j] = 1.5;
    CHECK_EQ(merge_items(p, all_of_them()).classes, 0);
  }
  // Sides that are infinite, and -0.0, are sides like others.
  CHECK_EQ(items_after(each([](Sys& s, size_t i) { s.rows[i].lb = -kInf; })), 4);
  CHECK_EQ(items_after(each([](Sys& s, size_t i) { s.rows[i].lb = i == 3 ? -0.0 : 0.0; })), 4);
  CHECK_EQ(items_after(each([](Sys& s, size_t i) { s.cols[3 * (i - 2)].ub = kInf; })), 4);
}

// A column belongs to one item only. In an assignment every row of a side may be an item, over the same columns.
TEST(merge_items_shared_columns) {
  Sys s;
  const int n = 3, k = 4;
  std::vector<std::vector<int>> x(static_cast<size_t>(n), std::vector<int>(static_cast<size_t>(k)));
  for (auto& line : x) {
    for (int& j : line) j = s.col(-1.0, 0.0, 1.0);
  }
  for (const auto& line : x) {
    Terms a;
    for (int j : line) a.push_back({j, 1.0});
    s.row(-kInf, 2.0, a);
  }
  for (int t = 0; t < k; ++t) {
    Terms a;
    for (const auto& line : x) a.push_back({line[static_cast<size_t>(t)], 1.0});
    s.row(1.0, 1.0, a);
  }
  const MipProblem p = problem(s);
  const MergeItemsResult r = merge_items(p, all_of_them());
  // Three rows of four columns save 8, four rows of three save 9: the second class is taken, the first one shares.
  CHECK(r.merged && r.classes == 1 && r.items == 4 && r.saved == 9);
  CHECK_EQ(compare(p, r), std::string());
  // The merged rows again: columns that are equal but for the row that they are in.
  const MergeItemsResult again = merge_items(r.problem, all_of_them());
  CHECK_EQ(again.classes, 0);
  {
    // Two classes that share one column of one item each: both rows that hold it are changed by it.
    Sys t = trucks(3, 2);
    const int first = static_cast<int>(t.cols.size());
    for (int i = 0; i < 3; ++i) {
      const int a = t.col(-1.0, 0.0, 1.0), b = t.col(-2.0, 0.0, 1.0);
      t.row(0.0, 1.0, {{a, 1.0}, {b, 1.0}});
      t.rows[0].a.push_back({a, 1.0}), t.rows[0].a.push_back({b, 3.0});
    }
    const MergeItemsResult two = merge_items(problem(t), all_of_them());
    CHECK(two.classes == 2 && two.items == 6);
    t.rows[2].a.push_back({first, 1.0});
    const MipProblem q = problem(t);
    const MergeItemsResult one = merge_items(q, all_of_them());
    CHECK(one.classes == 2 && one.items == 4);
    // The rows with the shared column are as they were.
    CHECK_EQ(one.problem.num_rows(), q.num_rows() - 2);
  }
}

TEST(merge_items_limits) {
  const MipProblem p = problem(trucks());
  {  // 9 of 12 integer columns
    MergeItemsOptions o;
    CHECK(merge_items(p, o).merged);
    o.min_share = 0.75;
    CHECK(merge_items(p, o).merged);
    o.min_share = 0.76;
    const MergeItemsResult r = merge_items(p, o);
    CHECK(!r.merged && r.classes == 1 && r.saved == 9 && r.problem.num_cols() == 0 && r.map.empty());
  }
  {  // the merged bounds and sides
    MipProblem q = p;
    for (Index j = 0; j < 12; ++j) q.col_ub[j] = 0x1p29;
    CHECK(merge_items(q, all_of_them()).merged);
    q.col_ub[2] = q.col_ub[5] = q.col_ub[8] = q.col_ub[11] = 0x1p29 + 1.0;
    CHECK_EQ(merge_items(q, all_of_them()).classes, 0);
    q = p;
    for (Index i = 2; i < 6; ++i) q.row_lb[i] = -0x1p30, q.row_ub[i] = 1.0;
    CHECK_EQ(merge_items(q, all_of_them()).classes, 0);
  }
  {  // the comparison: what is found before the limit is merged
    MergeItemsOptions o = all_of_them();
    o.min_compare = 20, o.compare_factor = 0;
    const MipProblem q = problem(trucks(9, 3));
    const MergeItemsResult r = merge_items(q, o);
    CHECK(r.budget && r.merged && r.items >= 2 && r.items < 9);
    CHECK_EQ(r.saved, 3 * (r.items - 1));
  }
  {  // parts of a problem that name columns outside the rows
    using Reject = MergeItemsResult::Reject;
    MipProblem q = p;
    q.implications.push_back({0, 1.0, 1});
    CHECK(merge_items(q, all_of_them()).reject == Reject::Shape);
    q = p;
    q.Q = SparseMatrix::from_triplets(p.num_cols(), p.num_cols(), {0}, {0}, {1.0});
    CHECK(merge_items(q, all_of_them()).reject == Reject::Shape);
    q = p;
    q.quad_rows.emplace_back();
    CHECK(merge_items(q, all_of_them()).reject == Reject::Shape);
    q = p;
    std::fill(q.is_int.begin(), q.is_int.end(), 0);  // an LP
    CHECK(merge_items(q, all_of_them()).reject == Reject::Shape);
    q = p;
    for (Index i = 2; i < 6; ++i) q.row_lb[i] = 0.5;
    CHECK(merge_items(q, all_of_them()).reject == Reject::Rows);
    CHECK(merge_items(MipProblem{}, all_of_them()).reject == Reject::Shape);
  }
}

// The presolver with the switch: the same optimum, a point of the model, and the way back.
TEST(merge_items_presolver) {
  int read = 0, presolved = 0;
  const int count = cases(1200, 4);
  for (int it = 0; it < count; ++it) {
    std::mt19937 rng = random_case(9622000u, it);
    Sys s = random_items(rng, 8);
    if (it % 2) {
      // A row of its own for each column, that says nothing: no two columns are equal until the presolve has dropped
      // these rows. The second place.
      const int n = static_cast<int>(s.cols.size());
      for (int j = 0; j < n; ++j) s.row(-kInf, 50.0 + j, {{j, 1.0}, {(j + 1) % n, 1.0}});
    }
    const MipProblem p = problem(s);
    double best = kInf;
    enumerate(p, [&](const Point& x) { best = std::min(best, cost_of(p, x)); });
    PresolveOptions opt;
    opt.merge_items = true;
    Presolver pre;
    const MergeItemsCounts c0 = merge_items_counts();
    const PresolveStatus st = pre.run(p, opt, Logger(0));
    const MergeItemsCounts c = merge_items_counts();
    read += c.at[0].classes > c0.at[0].classes, presolved += c.at[1].classes > c0.at[1].classes;
    CHECK_EQ(pre.stats().merged_items, c.at[0].items + c.at[1].items - c0.at[0].items - c0.at[1].items);
    if (st != PresolveStatus::Reduced) {
      CHECK(st == PresolveStatus::Infeasible && best == kInf);
      continue;
    }
    const MipProblem& q = pre.reduced();
    REQUIRE(static_cast<Index>(pre.col_map().size()) == q.num_cols());
    CHECK_EQ(pre.stats().cols_after, q.num_cols());
    double least = kInf;
    enumerate(q, [&](const Point& y) {
      least = std::min(least, cost_of(q, y));
      const Point x = pre.postsolve(y);
      CHECK(static_cast<Index>(x.size()) == p.num_cols() && miss(p, x) <= 1e-9);
      CHECK_NEAR(cost_of(p, x), cost_of(q, y), 1e-9);
      const Point z = pre.crush(x);  // and back
      for (size_t j = 0; j < z.size(); ++j) CHECK_NEAR(z[j], y[j], 1e-9);
    }, 1e-9);  // a side of the presolve's may be 5.6e-17 for a 0
    CHECK(best == kInf ? least == kInf : std::abs(least - best) <= 1e-9);
  }
  std::printf("  merged as read in %d models, presolved in %d\n", read, presolved);
  CHECK(read > count / 4);
  CHECK(presolved > 0);
}

// The solver, against every point.
TEST(merge_items_solver) {
  const milp_test::ScopedEnv proof("MILP_PARITY_INFEAS", "0");  // it would end the presolve of a model before the merge
  const int count = cases(300, 4);
  for (int it = 0; it < count; ++it) {
    std::mt19937 rng = random_case(9623000u, it);
    Model m = random_items(rng, 8).model();
    if (it % 3 == 2) m.sense = ObjSense::Maximize;
    const MipProblem p = problem(m);
    double best = kInf;
    Point at;
    enumerate(p, [&](const Point& x) {
      if (cost_of(p, x) < best) best = cost_of(p, x), at = x;
    });
    for (const char* set : {"0", static_cast<const char*>(nullptr)}) {  // not set: on
      const milp_test::ScopedEnv env("MILP_MERGE_ITEMS", set);
      const MergeItemsCounts c0 = merge_items_counts();
      const SolveResult r = solve(m, quiet(), it % 2 ? at : Point{});
      CHECK_EQ(merge_items_counts().attempts > c0.attempts, set == nullptr);
      if (best == kInf) {
        CHECK(r.status == Status::Infeasible);
        continue;
      }
      REQUIRE(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, it % 3 == 2 ? -best : best, 1e-6);
      CHECK(miss(p, r.x) <= 1e-6);
    }
  }
}

namespace {

// Bins with a capacity row each and `kinds` kinds of items, each item in one bin.
Sys bins(std::mt19937& rng, int kinds, int items, int count) {
  auto pick = picker(rng);
  Sys s;
  std::vector<int> use, cap;
  double weight = 0.0;
  for (int b = 0; b < count; ++b) use.push_back(s.col(10.0 + b % 3, 0.0, 1.0)), cap.push_back(s.row(-kInf, 0.0));
  for (int t = 0; t < kinds; ++t) {
    const int w = pick(17, 49);
    std::vector<double> cost;
    for (int b = 0; b < count; ++b) cost.push_back(pick(0, 4));
    for (int i = 0; i < items; ++i) {
      const int r = s.row(1.0, 1.0);
      weight += w;
      for (int b = 0; b < count; ++b) {
        const int x = s.col(cost[static_cast<size_t>(b)], 0.0, 1.0);
        s.rows[static_cast<size_t>(r)].a.push_back({x, 1.0});
        s.rows[static_cast<size_t>(cap[static_cast<size_t>(b)])].a.push_back({x, static_cast<double>(w)});
      }
    }
  }
  const double size = std::ceil(1.35 * weight / count);
  for (int b = 0; b < count; ++b) {
    s.rows[static_cast<size_t>(cap[static_cast<size_t>(b)])].a.push_back({use[static_cast<size_t>(b)], -size});
  }
  return s;
}

}  // namespace

// Off at 0; the passes are the first presolve's only, not a restart's, not a sub-MIP's; without a presolve none.
TEST(merge_items_once) {
  CHECK(PresolveOptions{}.merge_items);
  std::mt19937 rng(962);
  const Model m = bins(rng, 5, 4, 7).model();
  SolverParams p = quiet();
  p.node_limit = 400;
  const MergeItemsCounts c0 = merge_items_counts();
  milp_test::ScopedEnv env("MILP_MERGE_ITEMS", "0");
  const SolveResult off = solve(m, p);
  CHECK_EQ(merge_items_counts().attempts, c0.attempts);
  env.set("MILP_MERGE_ITEMS", nullptr);
  CHECK(PresolveOptions::from_env().merge_items);
  const SolveResult r = solve(m, p);
  const MergeItemsCounts c = merge_items_counts();
  CHECK_EQ(c.attempts - c0.attempts, 2);
  CHECK_EQ(c.at[0].classes - c0.at[0].classes, 5);
  CHECK_EQ(c.at[0].items - c0.at[0].items, 20);
  CHECK_EQ(c.at[0].before - c0.at[0].before, 147);
  CHECK_EQ(c.at[0].after - c0.at[0].after, 42);
  REQUIRE(r.has_solution);
  CHECK(miss(problem(m), r.x) <= 1e-6);
  CHECK(off.bound <= r.objective + 1e-6 && r.bound <= off.objective + 1e-6);
  p.presolve = false;
  solve(m, p);
  CHECK_EQ(merge_items_counts().attempts, c.attempts);
}

// A point given to start from comes through the sums.
TEST(merge_items_start) {
  std::mt19937 rng(9624);
  const Model m = bins(rng, 4, 5, 6).model();
  const MipProblem p = problem(m);
  SolverParams q = quiet();
  q.node_limit = 1;
  milp_test::ScopedEnv env("MILP_MERGE_ITEMS", "0");
  const SolveResult first = solve(m, q);
  REQUIRE(first.has_solution);
  REQUIRE(miss(p, first.x) <= 1e-6);
  env.set("MILP_MERGE_ITEMS", "1");
  q.node_limit = 0;
  const SolveResult r = solve(m, q, first.x);
  REQUIRE(r.has_solution);
  CHECK(r.objective <= first.objective + 1e-6);
  CHECK(miss(p, r.x) <= 1e-6);
}
