// MILP_PRODUCT_PARTITION (T-1050; 3 by default since T-1317): rows for the products of a column with every member of an
// exactly-one row (presolve/product_partition.hpp). Small models point by point with and without the rows, each thing
// that must keep a group out, a step of the proof left out, the limits, and the presolver and the solver around it.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/model.hpp"
#include "milp/presolve/int_fold.hpp"
#include "milp/presolve/presolve.hpp"
#include "milp/presolve/product_partition.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Terms = std::vector<std::pair<int, double>>;
using Point = std::vector<double>;

// A model by its columns and rows, so that a test can change, permute and enumerate it.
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

  int col(double cost, double lb = 0.0, double ub = 1.0, bool integer = true) {
    cols.push_back({cost, lb, ub, integer});
    return static_cast<int>(cols.size()) - 1;
  }
  int row(double lb, double ub, Terms a = {}) {
    rows.push_back({lb, ub, std::move(a)});
    return static_cast<int>(rows.size()) - 1;
  }
  // f times the row; a negative f turns its sides.
  void scale(int i, double f) {
    Row& r = rows[static_cast<size_t>(i)];
    for (auto& [j, v] : r.a) v *= f;
    r.lb *= f, r.ub *= f;
    if (f < 0.0) std::swap(r.lb, r.ub);
  }
  void drop(int i) { rows[static_cast<size_t>(i)] = {-kInf, 1000.0, {{0, 1.0}}}; }  // (keeps the numbers of the others)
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

// Every feasible point with the continuous columns at multiples of 1/2 (exact in every row here). f(point).
template <class F>
void enumerate(const MipProblem& p, F&& f) {
  Point x = p.col_lb;
  for (;;) {
    if (miss(p, x) == 0.0) f(x);
    size_t k = 0;
    while (k < x.size() && x[k] == p.col_ub[k]) x[k] = p.col_lb[k], ++k;
    if (k == x.size()) return;
    x[k] += p.is_int[k] ? 1.0 : 0.5;
  }
}

std::function<int(int, int)> picker(std::mt19937& rng) {
  return [&rng](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
}

ProductPartitionOptions options(bool pairs = true, int broken = 0) {
  ProductPartitionOptions o;
  o.pairs = pairs;
  o.broken = broken;
  return o;
}
ProductPartitionOptions level3(int broken = 0) {
  ProductPartitionOptions o = options(false, broken);
  o.exact_only = true;
  return o;
}

// The products y[b][i] of the bases x[b] with the members z[i] of a partition, each by its three rows.
struct Block {
  int partition = -1;
  std::vector<int> z, x;
  std::vector<std::vector<int>> y, low, zero, up;  // columns, then rows
};

Block block(Sys& s, int bases, int members, bool integer_base = true, bool integer_product = true) {
  Block b;
  Terms one;
  for (int i = 0; i < members; ++i) b.z.push_back(s.col(0.0)), one.push_back({b.z.back(), 1.0});
  b.partition = s.row(1.0, 1.0, one);
  for (int k = 0; k < bases; ++k) {
    const int x = s.col(0.0, 0.0, 1.0, integer_base);
    b.x.push_back(x);
    b.y.emplace_back(), b.low.emplace_back(), b.zero.emplace_back(), b.up.emplace_back();
    for (const int z : b.z) {
      const int y = s.col(0.0, 0.0, 1.0, integer_product);
      b.y.back().push_back(y);
      b.low.back().push_back(s.row(-kInf, 1.0, {{x, 1.0}, {y, -1.0}, {z, 1.0}}));
      b.zero.back().push_back(s.row(-kInf, 0.0, {{y, 1.0}, {z, -1.0}}));
      b.up.back().push_back(s.row(-kInf, 0.0, {{y, 1.0}, {x, -1.0}}));
    }
  }
  return b;
}

// Rows and columns in a random order. perm[j]: the new number of column j.
Sys shuffled(const Sys& s, std::mt19937& rng, std::vector<int>* perm = nullptr) {
  std::vector<int> p(s.cols.size()), q(s.rows.size());
  for (size_t j = 0; j < p.size(); ++j) p[j] = static_cast<int>(j);
  for (size_t i = 0; i < q.size(); ++i) q[i] = static_cast<int>(i);
  for (size_t k = p.size(); k > 1; --k) std::swap(p[k - 1], p[rng() % k]);
  for (size_t k = q.size(); k > 1; --k) std::swap(q[k - 1], q[rng() % k]);
  Sys t;
  t.cols.resize(s.cols.size()), t.rows.resize(s.rows.size());
  for (size_t j = 0; j < p.size(); ++j) t.cols[static_cast<size_t>(p[j])] = s.cols[j];
  for (size_t i = 0; i < q.size(); ++i) {
    Sys::Row r = s.rows[i];
    for (auto& [j, v] : r.a) j = p[static_cast<size_t>(j)];
    t.rows[static_cast<size_t>(q[i])] = r;
  }
  if (perm) *perm = p;
  return t;
}

// A random block in one of its writings, beside other rows; with `change`, one thing of it is no longer so (and it may be
// a model of something else, or a wrong one: the rows added have to hold at its points all the same).
Sys random_block(std::mt19937& rng, bool change, bool integer) {
  auto pick = picker(rng);
  Sys s;
  const int bases = pick(1, 2), members = pick(2, 3);
  const bool integer_base = integer || pick(0, 1) == 0;
  Block b = block(s, bases, members, integer_base, integer || integer_base || members == 3 || pick(0, 1) == 0);
  auto rows = [&](int i) -> Sys::Row& { return s.rows[static_cast<size_t>(i)]; };
  if (bases == 2) {
    const int kind = pick(0, 4);  // exclusive bases (twice as often), at least one of them, a row that says nothing, none
    const double sides[][2] = {{-kInf, 1.0}, {-kInf, 1.0}, {1.0, kInf}, {-kInf, 2.0}};
    if (kind < 4) s.row(sides[kind][0], sides[kind][1], {{b.x[0], 1.0}, {b.x[1], 1.0}});
  }
  for (int k = 0; k < bases; ++k) {
    for (int i = 0; i < members; ++i) {
      const int x = b.x[k], y = b.y[k][i], z = b.z[i];
      if (pick(0, 3) == 0) {  // a larger M in the low side
        const double big = pick(2, 3);
        rows(b.low[k][i]) = {-kInf, big, {{x, 1.0}, {y, -1.0}, {z, big}}};
      }
      if (pick(0, 3) == 0) rows(b.up[k][i]) = {-kInf, 1.0, {{y, 1.0}, {x, -1.0}, {z, 1.0}}};
      if (pick(0, 5) == 0) s.drop(b.up[k][i]);  // the side that the cost does not ask for is not written
      if (pick(0, 7) == 0) s.drop(b.zero[k][i]);
    }
    if (pick(0, 4) == 0) {  // one row for all members: sum_i y_i <= x
      Terms a{{b.x[k], -1.0}};
      for (int i = 0; i < members; ++i) a.push_back({b.y[k][i], 1.0}), s.drop(b.up[k][i]);
      s.row(-kInf, 0.0, a);
    }
  }
  if (bases == 2 && pick(0, 3) == 0) {  // one row for both bases: y + y' <= 2 z
    const int i = pick(0, members - 1);
    s.drop(b.zero[0][i]), s.drop(b.zero[1][i]);
    s.row(-kInf, 0.0, {{b.y[0][i], 1.0}, {b.y[1][i], 1.0}, {b.z[i], -2.0}});
  }
  if (change) {
    const int k = pick(0, bases - 1), i = pick(0, members - 1);
    Sys::Row &low = rows(b.low[k][i]), &part = rows(b.partition);
    switch (pick(0, 12)) {
      case 0: s.drop(b.low[k][i]); break;
      case 1: s.drop(b.zero[k][i]); break;
      case 2: s.drop(b.up[k][i]); break;
      case 3: part.lb = pick(0, 1) ? -kInf : 0.0; break;                // at most one member
      case 4: part.ub = members; break;                                // at least one
      case 5: part.a[static_cast<size_t>(i)].second = 2.0; break;
      case 6: part.lb = part.ub = 2.0; break;
      case 7: low.ub += 0.5; break;                                    // the side is not z's coefficient
      case 8: low.a[1].second = -2.0; break;                           // 2 y >= x where z = 1
      case 9: s.cols[static_cast<size_t>(b.y[k][i])].lb = -1.0; break;
      case 10: s.cols[static_cast<size_t>(b.z[i])].integer = false; break;
      case 11: part.a.push_back({s.col(1.0), 1.0}); break;             // a choice without a product
      case 12: rows(b.up[k][i]) = {-kInf, 0.0, {{b.y[k][i], 1.0}, {b.x[k], -2.0}}}; break;  // y <= 2 x
    }
  }
  if (pick(0, 5) == 0) {  // the group's row is there
    Terms a{{b.x[0], -1.0}};
    for (const int y : b.y[0]) a.push_back({y, 1.0});
    s.row(0.0, pick(0, 1) ? 0.0 : kInf, a);
  }
  for (size_t i = 0; i < s.rows.size(); ++i) {
    const double f[] = {1.0, 1.0, 2.0, 0.5, 4.0, -1.0, -2.0};
    s.scale(static_cast<int>(i), f[pick(0, 6)]);
  }
  // Rows and a column that have nothing to do with the products.
  if (pick(0, 2) == 0) s.col(0.0, 0.0, pick(1, 2));
  for (int r = pick(1, 2); r > 0; --r) {
    Terms a;
    for (size_t j = 0; j < s.cols.size(); ++j) {
      if (pick(0, 2) == 0) a.push_back({static_cast<int>(j), static_cast<double>(pick(-4, 6))});
    }
    s.row(pick(0, 2) == 0 ? -4.0 : -kInf, pick(2, 9), a);
  }
  for (Sys::Col& c : s.cols) c.cost = pick(-9, 9);
  return shuffled(s, rng);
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

// The model of r is p with rows after its own: everything else to the bit.
bool only_rows_added(const MipProblem& p, const ProductPartitionResult& r) {
  const MipProblem& q = r.problem;
  bool same = q.cost == p.cost && q.col_lb == p.col_lb && q.col_ub == p.col_ub && q.is_int == p.is_int &&
              q.implied_int == p.implied_int && q.offset == p.offset && q.display_sense == p.display_sense;
  const Index m = p.num_rows();
  same = same && q.num_rows() == m + r.equations + r.lower + r.pairs && q.A.num_minor == q.num_rows();
  same = same && q.A.nnz() == p.A.nnz() + r.entries && static_cast<Index>(q.A.value.size()) == q.A.nnz();
  for (Index i = 0; same && i < m; ++i) same = q.row_lb[i] == p.row_lb[i] && q.row_ub[i] == p.row_ub[i];
  for (Index j = 0; same && j < p.num_cols(); ++j) {
    Index k = q.A.begin(j);
    for (Index e = p.A.begin(j); same && e < p.A.end(j); ++e, ++k) {
      same = q.A.index[k] == p.A.index[e] && q.A.value[k] == p.A.value[e];
    }
    for (; same && k < q.A.end(j); ++k) same = q.A.index[k] >= m && (k == q.A.begin(j) || q.A.index[k] > q.A.index[k - 1]);
  }
  return same;
}

// Points of p that a row of r cuts off.
int lost(const MipProblem& p, const ProductPartitionResult& r, long long* points = nullptr) {
  int n = 0;
  enumerate(p, [&](const Point& x) {
    n += miss(r.problem, x) != 0.0;
    if (points) ++*points;
  });
  return n;
}

// Whether a and b are the same model in rows, sides and entries.
bool same_rows(const MipProblem& a, const MipProblem& b) {
  return a.row_lb == b.row_lb && a.row_ub == b.row_ub && a.A.start == b.A.start && a.A.index == b.A.index &&
         a.A.value == b.A.value;
}

// The optimum of the LP relaxation.
double relaxation(const MipProblem& p) {
  Sys s;
  for (Index j = 0; j < p.num_cols(); ++j) s.col(p.cost[j], p.col_lb[j], p.col_ub[j], false);
  for (Index i = 0; i < p.num_rows(); ++i) s.row(p.row_lb[i], p.row_ub[i]);
  for (Index j = 0; j < p.num_cols(); ++j) {
    for (Index e = p.A.begin(j); e < p.A.end(j); ++e) {
      s.rows[static_cast<size_t>(p.A.index[e])].a.push_back({j, p.A.value[e]});
    }
  }
  const SolveResult r = solve(s.model(), quiet());
  REQUIRE(r.status == Status::Optimal);
  return r.objective;
}

}  // namespace

// No point is lost by any row, whatever one thing of the group is not so; and groups that are whole are found.
TEST(product_partition_enumeration) {
  long long points = 0, equations = 0, lower = 0, pairs = 0, present = 0, partial = 0, only = 0;
  int whole = 0, changed = 0, all_exact = 0;
  const int count = cases(1500, 5);
  for (int it = 0; it < count; ++it) {
    std::mt19937 rng = random_case(10500000u, it);
    const bool change = it % 3 == 2;
    const MipProblem p = problem(random_block(rng, change, it % 2 == 0));
    const ProductPartitionResult r = product_partition(p, options());
    if (!change) CHECK(r.groups > 0);
    CHECK_EQ(r.added, r.equations + r.lower + r.pairs > 0);
    present += r.present, partial += r.partial;
    // Level 3: level 1's equations and nothing else (no coefficient here is near a limit).
    const ProductPartitionResult one = product_partition(p, options(false)), three = product_partition(p, level3());
    CHECK_EQ(three.equations, one.equations);
    CHECK_EQ(three.exact, one.exact);
    CHECK_EQ(three.lower + three.pairs, 0);
    CHECK_EQ(three.added, three.equations > 0);
    only += three.equations;
    if (three.added) {
      CHECK(only_rows_added(p, three));
      if (!CHECK_EQ(lost(p, three), 0)) std::fprintf(stderr, "  case %d at level 3\n", it);
      if (one.exact == one.groups) {
        ++all_exact;
        CHECK(same_rows(one.problem, three.problem));
      }
    }
    if (!r.added) continue;
    ++(change ? changed : whole);
    equations += r.equations, lower += r.lower, pairs += r.pairs;
    CHECK(only_rows_added(p, r));
    const int n = lost(p, r, &points);
    if (!CHECK_EQ(n, 0)) std::fprintf(stderr, "  case %d: %d points lost\n", it, n);
  }
  std::printf("  rows added in %d whole and %d changed models: %lld equations, %lld inequalities, %lld pairs; %lld there "
              "already, %lld groups short of a member; %lld points\n",
              whole, changed, equations, lower, pairs, present, partial, points);
  std::printf("  level 3: %lld equations; %d models with exact groups only\n", only, all_exact);
  CHECK(only > count / 5 && all_exact > count / 20);
  CHECK(whole > count / 2);
  CHECK(changed > count / 20);
  CHECK(equations > count / 5 && lower > count / 5 && pairs > count / 20);
  CHECK(present > count / 40 && partial > count / 40);
}

// The enumeration sees a step of the proof left out (ProductPartitionOptions::broken).
TEST(product_partition_broken_proof) {
  // (Step 4 is the pair rows', which level 3 has not.)
  for (const auto& [level, broken] : {std::pair{2, 1}, {2, 2}, {2, 3}, {2, 4}, {3, 1}, {3, 2}, {3, 3}}) {
    int wrong = 0, added = 0;
    const int count = cases(900, 3);
    for (int it = 0; it < count; ++it) {
      std::mt19937 rng = random_case(10500000u, it);
      const MipProblem p = problem(random_block(rng, it % 3 == 2, it % 2 == 0));
      const ProductPartitionResult r = product_partition(p, level == 3 ? level3(broken) : options(true, broken));
      if (!r.added) continue;
      ++added;
      wrong += lost(p, r) > 0;
    }
    std::printf("  level %d, broken %d: %d of %d models wrong\n", level, broken, wrong, added);
    CHECK(wrong >= std::max(3, count / 300));
  }
}

// What makes a group and what does not, one change at a time. Two exclusive bases, three members.
TEST(product_partition_shapes) {
  struct Case {
    const char* what;
    std::function<void(Sys&, Block&)> change;
    int equations, lower, pairs;
  };
  auto low = [](Sys& s, const Block& b) -> Sys::Row& { return s.rows[static_cast<size_t>(b.low[0][1])]; };
  auto part = [](Sys& s, const Block& b) -> Sys::Row& { return s.rows[static_cast<size_t>(b.partition)]; };
  const Case all[] = {
      {"whole", [](Sys&, Block&) {}, 2, 0, 3},
      {"scaled and mirrored", [](Sys& s, Block& b) {
         s.scale(b.low[0][1], -8.0), s.scale(b.partition, -2.0), s.scale(b.up[0][0], 3.0);
       }, 2, 0, 3},
      {"a base without the bound 1", [](Sys& s, Block& b) { s.cols[static_cast<size_t>(b.x[0])].ub = kInf; }, 2, 0, 3},
      {"a continuous base", [](Sys& s, Block& b) { s.cols[static_cast<size_t>(b.x[0])].integer = false; }, 2, 0, 3},
      {"a member fixed at 0", [](Sys& s, Block& b) { s.cols[static_cast<size_t>(b.z[0])].ub = 0.0; }, 2, 0, 3},
      // A product whole on one side only: the inequality, and no pair rows.
      {"no y <= x", [](Sys& s, Block& b) { s.drop(b.up[0][1]); }, 1, 1, 0},
      {"no y <= z", [](Sys& s, Block& b) { s.drop(b.zero[0][1]); }, 1, 1, 0},
      {"y <= 2 x", [](Sys& s, Block& b) { s.rows[static_cast<size_t>(b.up[0][1])].a[1].second = -2.0; }, 1, 1, 0},
      {"y <= x by z", [](Sys& s, Block& b) {
         s.rows[static_cast<size_t>(b.up[0][1])] = {-kInf, 1.0, {{b.y[0][1], 1.0}, {b.x[0], -1.0}, {b.z[1], 1.0}}};
       }, 2, 0, 3},
      {"y + v <= 2 z", [](Sys& s, Block& b) {
         s.rows[static_cast<size_t>(b.zero[0][1])] = {-kInf, 0.0, {{b.y[0][1], 1.0}, {s.col(0.0), 1.0}, {b.z[1], -2.0}}};
       }, 2, 0, 3},
      {"y + v <= 2 z, v from -1", [](Sys& s, Block& b) {
         const int v = s.col(0.0, -1.0);
         s.rows[static_cast<size_t>(b.zero[0][1])] = {-kInf, 0.0, {{b.y[0][1], 1.0}, {v, 1.0}, {b.z[1], -2.0}}};
       }, 1, 1, 0},
      {"y - v <= z", [](Sys& s, Block& b) {
         s.rows[static_cast<size_t>(b.zero[0][1])] = {-kInf, 0.0, {{b.y[0][1], 1.0}, {s.col(0.0), -1.0}, {b.z[1], -1.0}}};
       }, 1, 1, 0},
      // A link missing: no group of the first base.
      {"no y >= x + z - 1", [](Sys& s, Block& b) { s.drop(b.low[0][1]); }, 1, 0, 0},
      {"the low side of 1.5", [&](Sys& s, Block& b) { low(s, b).ub = 1.5; }, 1, 0, 0},
      {"the low side one ulp off", [&](Sys& s, Block& b) { low(s, b).ub = std::nextafter(1.0, 2.0); }, 1, 0, 0},
      {"2 y >= x + z - 1", [&](Sys& s, Block& b) { low(s, b).a[1].second = -2.0; }, 1, 0, 0},
      {"y one ulp off", [&](Sys& s, Block& b) { low(s, b).a[1].second = -std::nextafter(1.0, 0.0); }, 1, 0, 0},
      {"a fourth column in the low row", [&](Sys& s, Block& b) { low(s, b).a.push_back({s.col(0.0), 1.0}); }, 1, 0, 0},
      {"y from -1", [](Sys& s, Block& b) { s.cols[static_cast<size_t>(b.y[0][1])].lb = -1.0; }, 1, 0, 0},
      {"x from -1", [](Sys& s, Block& b) { s.cols[static_cast<size_t>(b.x[0])].lb = -1.0; }, 1, 0, 0},
      // No partition: no group at all.
      {"at most one member", [&](Sys& s, Block& b) { part(s, b).lb = -kInf; }, 0, 0, 0},
      {"at most one member, 0 written", [&](Sys& s, Block& b) { part(s, b).lb = 0.0; }, 0, 0, 0},
      {"at least one member", [&](Sys& s, Block& b) { part(s, b).ub = kInf; }, 0, 0, 0},
      {"near an equation", [&](Sys& s, Block& b) { part(s, b).lb = 1.0 - 1e-9; }, 0, 0, 0},
      {"near a coefficient of 1", [&](Sys& s, Block& b) { part(s, b).a[0].second = 1.0 + 1e-9; }, 0, 0, 0},
      {"the partition in two rows", [&](Sys& s, Block& b) {  // it is one, but not read (product_partition.hpp)
         s.row(1.0, kInf, part(s, b).a);
         part(s, b).lb = -kInf;
       }, 0, 0, 0},
      {"two members", [&](Sys& s, Block& b) { part(s, b).lb = part(s, b).ub = 2.0; }, 0, 0, 0},
      {"a member up to 2", [](Sys& s, Block& b) { s.cols[static_cast<size_t>(b.z[0])].ub = 2.0; }, 0, 0, 0},
      {"a continuous member", [](Sys& s, Block& b) { s.cols[static_cast<size_t>(b.z[0])].integer = false; }, 0, 0, 0},
      {"another choice", [&](Sys& s, Block& b) { part(s, b).a.push_back({s.col(0.0), 1.0}); }, 0, 0, 0},
      {"a slack", [&](Sys& s, Block& b) { part(s, b).a.push_back({s.col(0.0, 0.0, 1.0, false), 1.0}); }, 0, 0, 0},
      // The bases are not exclusive: no pair rows.
      {"x + x' <= 2", [](Sys& s, Block&) { s.rows.back().ub = 2.0; }, 2, 0, 0},
      {"x + x' <= 1 + 1e-9", [](Sys& s, Block&) { s.rows.back().ub = 1.0 + 1e-9; }, 2, 0, 0},
      {"x + x' >= 1", [](Sys& s, Block&) { s.rows.back().lb = 1.0, s.rows.back().ub = kInf; }, 2, 0, 0},
      {"x - x' <= 1", [](Sys& s, Block&) { s.rows.back().a[1].second = -1.0; }, 2, 0, 0},
      {"x + x' + v <= 1", [](Sys& s, Block&) { s.rows.back().a.push_back({s.col(0.0), 1.0}); }, 2, 0, 0},
  };
  for (const Case& c : all) {
    Sys s;
    Block b = block(s, 2, 3);
    s.row(-kInf, 1.0, {{b.x[0], 1.0}, {b.x[1], 1.0}});
    c.change(s, b);
    for (const int turn : {0, 1, 2}) {  // the order of rows and columns decides nothing
      std::mt19937 rng(1050u + static_cast<unsigned>(turn));
      const MipProblem p = problem(turn == 0 ? s : shuffled(s, rng));
      const ProductPartitionResult r = product_partition(p, options());
      if (!(CHECK_EQ(r.equations, c.equations) && CHECK_EQ(r.lower, c.lower) && CHECK_EQ(r.pairs, c.pairs))) {
        std::fprintf(stderr, "  %s (order %d): %lld %lld %lld\n", c.what, turn, r.equations, r.lower, r.pairs);
      }
      CHECK(!product_partition(p, options(false)).pairs);
      const ProductPartitionResult three = product_partition(p, level3());
      if (!(CHECK_EQ(three.equations, c.equations) && CHECK_EQ(three.lower + three.pairs, 0))) {
        std::fprintf(stderr, "  %s (order %d) at level 3\n", c.what, turn);
      }
    }
  }
}

// The scale: a link with M / c beyond max_ratio or c below min_coef is refused and counted.
TEST(product_partition_scale) {
  for (const auto& [c, big, found] : {std::tuple{1.0, 1000.0, true}, {1.0, 1001.0, false}, {1e-3, 1e-3, true},
                                      {9e-4, 9e-4, false}, {1e6, 1e6, true}, {1e-2, 100.0, false}}) {
    Sys s;
    Block b = block(s, 1, 2);
    s.rows[static_cast<size_t>(b.low[0][0])] = {-kInf, big, {{b.x[0], c}, {b.y[0][0], -c}, {b.z[0], big}}};
    const ProductPartitionResult r = product_partition(problem(s), options());
    CHECK_EQ(r.equations, found ? 1 : 0);
    CHECK_EQ(r.scaled > 0, !found);
  }
}

// Level 3 reads the (zero) side with M / a up to max_ratio and a from min_coef on, and the (up) side with a from min_coef
// on; level 1 has no such limits. Each case at both orientations.
TEST(product_partition_exact_scale) {
  struct Case {
    bool zero;      // the row a y <= big z, else a y <= big x
    double a, big;
    bool found;
  };
  for (const Case& c : {Case{true, 1.0, 1000.0, true}, {true, 1.0, 1001.0, false}, {true, 1e-2, 9.0, true},
                        {true, 1e-2, 11.0, false}, {true, 1e-3, 1e-3, true}, {true, 9e-4, 9e-4, false},
                        {true, 1e3, 1e6, true}, {false, 1e-3, 1e-3, true}, {false, 9e-4, 9e-4, false},
                        {false, 1.0, 0.5, true}, {false, 1.0, 1.0 + 1e-9, false}}) {
    for (const double f : {1.0, -1.0}) {
      Sys s;
      Block b = block(s, 1, 2);
      const int i = c.zero ? b.zero[0][0] : b.up[0][0], by = c.zero ? b.z[0] : b.x[0];
      s.rows[static_cast<size_t>(i)] = {-kInf, 0.0, {{b.y[0][0], c.a}, {by, -c.big}}};
      s.scale(i, f);
      const ProductPartitionResult three = product_partition(problem(s), level3());
      const ProductPartitionResult one = product_partition(problem(s), options(false));
      if (!CHECK_EQ(three.equations, c.found ? 1 : 0)) std::fprintf(stderr, "  %d %g %g %g\n", c.zero, c.a, c.big, f);
      CHECK_EQ(three.lower + three.pairs, 0);
      CHECK_EQ(one.equations, c.zero || c.big <= c.a ? 1 : 0);
    }
  }
}

// Level 3 on a model that writes one side of its products only: no row where level 1 has its inequality, and without any
// (zero) row not even a link.
TEST(product_partition_exact_one_sided) {
  Sys s;
  Block b = block(s, 2, 3);
  s.drop(b.zero[0][1]), s.drop(b.up[0][1]);
  const ProductPartitionResult one = product_partition(problem(s), options(false));
  const ProductPartitionResult three = product_partition(problem(s), level3());
  CHECK(one.equations == 1 && one.lower == 1);
  CHECK(three.equations == 1 && three.lower == 0 && three.entries == 4);
  for (int k = 0; k < 2; ++k) {
    for (int i = 0; i < 3; ++i) s.drop(b.zero[k][i]);
  }
  for (int i = 0; i < 3; ++i) s.drop(b.up[0][i]), s.drop(b.up[1][i]);
  const ProductPartitionResult low = product_partition(problem(s), options(false));
  const ProductPartitionResult none = product_partition(problem(s), level3());
  CHECK(low.links == 6 && low.lower == 2);
  CHECK(!none.added && none.links == 0 && none.groups == 0 && !none.budget);
  CHECK(none.work < low.work);
  // (up) by links alone: y <= x where z = 1.
  Sys t;
  b = block(t, 1, 3);
  for (int i = 0; i < 3; ++i) {
    t.rows[static_cast<size_t>(b.up[0][i])] = {-kInf, 1.0, {{b.y[0][i], 1.0}, {b.x[0], -1.0}, {b.z[i], 1.0}}};
  }
  const ProductPartitionResult by_link = product_partition(problem(t), level3());
  CHECK(by_link.equations == 1 && by_link.links == 6);
}

// A row that is there already is not added again: the group's equation, its inequality, both at another scale and
// orientation, and the same group by two partitions.
TEST(product_partition_present) {
  auto run = [](const Terms& sign, double lb, double ub, bool drop_up) {
    Sys s;
    Block b = block(s, 1, 3);
    if (drop_up) s.drop(b.up[0][0]);
    Terms a{{b.x[0], sign[0].second}};
    for (const int y : b.y[0]) a.push_back({y, sign[1].second});
    s.row(lb, ub, a);
    return product_partition(problem(s), options());
  };
  CHECK_EQ(run({{0, -1.0}, {0, 1.0}}, 0.0, 0.0, false).equations, 0);
  CHECK_EQ(run({{0, 3.0}, {0, -3.0}}, 0.0, 0.0, false).equations, 0);
  CHECK_EQ(run({{0, -1.0}, {0, 1.0}}, 0.0, 0.0, false).present, 1);
  CHECK_EQ(run({{0, -1.0}, {0, 1.0}}, 0.0, kInf, false).equations, 1);  // half of it
  CHECK_EQ(run({{0, -1.0}, {0, 1.0}}, 0.0, kInf, true).lower, 0);
  CHECK_EQ(run({{0, 2.0}, {0, -2.0}}, -kInf, 0.0, true).lower, 0);
  CHECK_EQ(run({{0, -1.0}, {0, 1.0}}, -kInf, 0.0, true).equations, 1);  // the other half: it proves every y <= x
  CHECK_EQ(run({{0, -1.0}, {0, 2.0}}, 0.0, 0.0, true).equations, 1);  // 2 sum y = x is another row (and proves y <= x)
  Sys s;
  Block b = block(s, 1, 3);
  s.row(2.0, 2.0, {{b.z[2], 2.0}, {b.z[0], 2.0}, {b.z[1], 2.0}});
  const ProductPartitionResult r = product_partition(problem(s), options());
  CHECK_EQ(r.groups, 2);
  CHECK_EQ(r.equations, 1);
  CHECK_EQ(r.present, 1);
  // A second pass finds the rows of the first.
  const ProductPartitionResult again = product_partition(r.problem, options());
  CHECK_EQ(again.groups, 2);
  CHECK(!again.added);
}

// The limits add nothing rather than some; the early rejects; a base that is a member of another partition (as the
// binaries of a quadratic assignment are).
TEST(product_partition_limits) {
  Sys s;
  Block b = block(s, 2, 3);
  s.row(-kInf, 1.0, {{b.x[0], 1.0}, {b.x[1], 1.0}});
  const MipProblem p = problem(s);
  ProductPartitionOptions o = options();
  o.max_fill = 0.0, o.min_fill = 17;
  const ProductPartitionResult whole = product_partition(p, o);
  CHECK_EQ(whole.entries, 17);  // two equations of 4 and three pairs of 3
  CHECK(whole.added && !whole.budget);
  o.min_fill = 16;
  const ProductPartitionResult none = product_partition(p, o);
  CHECK(!none.added && none.budget && none.entries == 0 && none.problem.num_cols() == 0);
  o = options();
  o.min_pairs = 6, o.pairs_factor = 0;
  CHECK(product_partition(p, o).added);
  o.min_pairs = 5;
  CHECK(!product_partition(p, o).added && product_partition(p, o).budget);

  using Reject = ProductPartitionResult::Reject;
  Sys rows;
  rows.row(1.0, 1.0, {{rows.col(0.0), 1.0}, {rows.col(0.0), 1.0}});
  CHECK(product_partition(problem(rows), options()).reject == Reject::Rows);
  Sys no_part = s;
  no_part.rows[static_cast<size_t>(b.partition)].lb = -kInf;
  CHECK(product_partition(problem(no_part), options()).reject == Reject::Rows);
  MipProblem q = p;
  q.implications.push_back({0, 1.0, 1});
  CHECK(product_partition(q, options()).reject == Reject::Shape);
  CHECK(product_partition(p, options()).reject == Reject::None);

  // Both factors in partitions of 3: a group for each of the 6.
  Sys two;
  std::vector<int> u, v;
  Terms one, other;
  for (int i = 0; i < 3; ++i) u.push_back(two.col(0.0)), one.push_back({u.back(), 1.0});
  for (int i = 0; i < 3; ++i) v.push_back(two.col(0.0)), other.push_back({v.back(), 1.0});
  two.row(1.0, 1.0, one), two.row(1.0, 1.0, other);
  for (const int x : u) {
    for (const int z : v) two.row(-1.0, kInf, {{two.col(1.0), 1.0}, {x, -1.0}, {z, -1.0}});
  }
  const ProductPartitionResult r = product_partition(problem(two), options());
  CHECK_EQ(r.groups, 6);
  CHECK_EQ(r.lower, 6);
  CHECK_EQ(lost(problem(two), r), 0);
  CHECK_NEAR(relaxation(problem(two)), 0.0, 1e-9);
  CHECK_NEAR(relaxation(r.problem), 1.0, 1e-9);
}

// Two applications written by hand, with their own rows around the products: the rows raise the LP's bound, and the
// solver has the same optimum with and without them.
TEST(product_partition_applications) {
  int raised = 0;
  const int count = milp_test::sanitized_count(24, 4);
  for (int it = 0; it < count; ++it) {
    std::mt19937 rng(10502000u + static_cast<unsigned>(it));
    auto pick = picker(rng);
    Sys s;
    if (it % 2 == 0) {
      // Modes: each machine runs in one mode; a job on a machine costs and loads by its mode.
      const int machines = 2, jobs = 4, modes = 3;
      std::vector<Terms> on(static_cast<size_t>(jobs));
      for (int k = 0; k < machines; ++k) {
        Block b = block(s, jobs, modes);
        Terms load;
        for (int j = 0; j < jobs; ++j) {
          on[static_cast<size_t>(j)].push_back({b.x[j], 1.0});
          for (int i = 0; i < modes; ++i) {
            s.cols[static_cast<size_t>(b.y[j][i])].cost = pick(2, 20);
            load.push_back({b.y[j][i], static_cast<double>(pick(1, 5))});
          }
        }
        s.row(-kInf, 12.0, load);
      }
      for (const Terms& a : on) s.row(1.0, 1.0, a);
    } else {
      // Allocation: a share of each of two plans, one level; a share at a level earns by the level and uses a budget.
      Block b = block(s, 2, 3, false, false);
      Terms use, need;
      for (int k = 0; k < 2; ++k) {
        need.push_back({b.x[k], 1.0});
        for (int i = 0; i < 3; ++i) {
          s.cols[static_cast<size_t>(b.y[k][i])].cost = pick(3, 12);
          use.push_back({b.y[k][i], static_cast<double>(pick(1, 4))});
        }
      }
      s.row(0.75, 1.0, need);
      s.row(-kInf, 3.0, use);
    }
    const Model m = s.model();
    const MipProblem p = problem(m);
    const ProductPartitionResult r = product_partition(p, options());
    CHECK_EQ(r.equations, it % 2 == 0 ? 8 : 2);
    raised += relaxation(r.problem) > relaxation(p) + 1e-6;
    double value[4];
    for (int level = 0; level < 4; ++level) {
      const milp_test::ScopedEnv env("MILP_PRODUCT_PARTITION", std::to_string(level).c_str());
      const SolveResult a = solve(m, quiet());
      REQUIRE(a.status == Status::Optimal || a.status == Status::Infeasible);
      value[level] = a.status == Status::Optimal ? a.objective : kInf;
      if (a.status == Status::Optimal) CHECK(miss(p, a.x) <= 1e-6);
    }
    CHECK(value[0] == value[1] || std::abs(value[0] - value[1]) <= 1e-6);
    CHECK(value[0] == value[2] || std::abs(value[0] - value[2]) <= 1e-6);
    CHECK(value[0] == value[3] || std::abs(value[0] - value[3]) <= 1e-6);
  }
  std::printf("  the LP's bound rose in %d of %d models\n", raised, count);
  CHECK(raised > count / 2);
}

// The presolver with the pass: a feasible point of the presolved model is one of the model at the same cost, and the
// optimum stays. Then the solver, against every point, with a start and both senses.
TEST(product_partition_solver) {
  const int count = cases(400, 5);
  int added = 0;
  for (int it = 0; it < count; ++it) {
    std::mt19937 rng = random_case(10503000u, it);
    Model m = random_block(rng, it % 4 == 3, true).model();
    if (it % 3 == 2) m.sense = ObjSense::Maximize;
    const MipProblem p = problem(m);
    double best = kInf;
    Point at;
    enumerate(p, [&](const Point& x) {
      if (cost_of(p, x) < best) best = cost_of(p, x), at = x;
    });
    PresolveOptions opt;
    opt.product_partition = 2;
    Presolver pre;
    const PresolveStatus st = pre.run(p, opt, Logger(0));
    added += pre.stats().product_rows > 0;
    CHECK_EQ(pre.stats().rows_before, p.num_rows());
    CHECK_EQ(pre.stats().nnz_before, p.A.nnz());
    if (st == PresolveStatus::Infeasible) CHECK(best == kInf);
    for (const std::string set : {"1", "2", "3", "0"}) {
      const milp_test::ScopedEnv env("MILP_PRODUCT_PARTITION", set.c_str());
      const ProductPartitionCounts c0 = product_partition_counts();
      const SolveResult r = solve(m, quiet(), it % 2 ? at : Point{});
      CHECK_EQ(product_partition_counts().attempts > c0.attempts, set != "0");
      if (best == kInf) {
        CHECK(r.status == Status::Infeasible);
        continue;
      }
      REQUIRE(r.status == Status::Optimal);
      if (!CHECK_NEAR(r.objective, it % 3 == 2 ? -best : best, 1e-6)) std::fprintf(stderr, "  case %d\n", it);
      CHECK(miss(p, r.x) <= 1e-6);
    }
  }
  std::printf("  rows added in %d of %d models\n", added, count);
  CHECK(added > count / 2);
}

// A quadratic objective over binaries in exactly-one rows: the solver writes the products as rows itself, only the side
// that the cost asks for, and the pass finds the groups there.
TEST(product_partition_quadratic) {
  long long lower = 0;
  const int count = milp_test::sanitized_count(20, 4);
  for (int it = 0; it < count; ++it) {
    std::mt19937 rng(10504000u + static_cast<unsigned>(it));
    auto pick = picker(rng);
    Sys s;
    for (int g = 0; g < 3; ++g) {
      Terms one;
      for (int i = 0; i < 3; ++i) one.push_back({s.col(pick(0, 5)), 1.0});
      s.row(1.0, 1.0, one);
    }
    Model m = s.model();
    for (Index j = 0; j < 9; ++j) {
      for (Index i = 0; i < j; ++i) {
        if (i / 3 != j / 3) m.add_q(j, i, pick(1, 9));
      }
    }
    double best = kInf;
    enumerate(problem(s), [&](const Point& x) { best = std::min(best, m.objective_value(x)); });
    for (const char* set : {"0", "1", "2"}) {
      const milp_test::ScopedEnv env("MILP_PRODUCT_PARTITION", set);
      const ProductPartitionCounts c0 = product_partition_counts();
      const SolveResult r = solve(m, quiet());
      REQUIRE(r.status == Status::Optimal);
      CHECK_NEAR(r.objective, best, 1e-6);
      CHECK_NEAR(m.objective_value(r.x), best, 1e-6);
      lower += product_partition_counts().lower - c0.lower;
    }
  }
  std::printf("  %lld inequalities\n", lower);
  CHECK(lower > 0);
}

// On by default (3); one pass in a solve: not in a restart, not in a sub-MIP, none without a presolve or at 0. Incumbents
// reach the callback in the model's own columns; a callback may stop the solve.
TEST(product_partition_once) {
  CHECK_EQ(PresolveOptions{}.product_partition, 3);
  std::mt19937 rng(1050);
  auto pick = picker(rng);
  Sys s;
  Terms budget;
  for (int g = 0; g < 4; ++g) {
    Block b = block(s, 4, 4);
    Terms cover;
    for (int k = 0; k < 4; ++k) {
      cover.push_back({b.x[k], 1.0});
      for (int i = 0; i < 4; ++i) {
        s.cols[static_cast<size_t>(b.y[k][i])].cost = pick(5, 40);
        budget.push_back({b.y[k][i], static_cast<double>(pick(3, 17))});
      }
    }
    s.row(2.0, kInf, cover);
  }
  s.row(-kInf, 60.0, budget);
  const Model m = s.model();
  const MipProblem p = problem(m);
  SolverParams q = quiet();
  int seen = 0;
  q.on_incumbent = [&](const Point& x, double, double) {
    ++seen;
    CHECK(static_cast<Index>(x.size()) == p.num_cols() && miss(p, x) <= 1e-6);
    return false;
  };
  milp_test::ScopedEnv env("MILP_PRODUCT_PARTITION", "0");
  CHECK_EQ(PresolveOptions::from_env().product_partition, 0);
  const ProductPartitionCounts c0 = product_partition_counts();
  const SolveResult off = solve(m, q);
  CHECK_EQ(product_partition_counts().attempts, c0.attempts);
  env.set("MILP_PRODUCT_PARTITION", "1");
  CHECK_EQ(PresolveOptions::from_env().product_partition, 1);
  const SolveResult on = solve(m, q);
  const ProductPartitionCounts c = product_partition_counts();
  CHECK_EQ(c.attempts - c0.attempts, 1);
  CHECK_EQ(c.accepted - c0.accepted, 1);
  CHECK_EQ(c.equations - c0.equations, 16);
  CHECK(seen > 0);
  REQUIRE(off.status == Status::Optimal && on.status == Status::Optimal);
  CHECK_NEAR(off.objective, on.objective, 1e-6);
  env.set("MILP_PRODUCT_PARTITION", nullptr);
  CHECK_EQ(PresolveOptions::from_env().product_partition, 3);
  const SolveResult three = solve(m, q);
  CHECK_EQ(product_partition_counts().equations - c.equations, 16);
  CHECK(three.status == Status::Optimal);
  CHECK_NEAR(three.objective, off.objective, 1e-6);
  q.on_incumbent = [](const Point&, double, double) { return true; };  // stop
  const SolveResult stopped = solve(m, q);
  CHECK(stopped.status == Status::Interrupted || stopped.status == Status::Optimal);
  CHECK(stopped.has_solution && miss(p, stopped.x) <= 1e-6);
  q.on_incumbent = nullptr;
  q.presolve = false;
  const long long attempts = product_partition_counts().attempts;
  solve(m, q);
  CHECK_EQ(product_partition_counts().attempts, attempts);
}

// A solve with restarts still does one pass, two deterministic runs are the same, and the optimum is that without the
// rows: a knapsack whose root fixes columns, beside two groups that share its rows.
TEST(product_partition_restart) {
  int restarted = 0;
  const int count = milp_test::sanitized_count(3, 3);
  for (int it = 0; it < count; ++it) {
    std::mt19937 rng(10505000u + static_cast<unsigned>(it));
    auto pick = picker(rng);
    Sys s;
    Block b = block(s, 2, 3);
    for (int k = 0; k < 2; ++k) {
      for (const int y : b.y[k]) s.cols[static_cast<size_t>(y)].cost = pick(40, 90);
    }
    for (int j = 0; j < 100; ++j) s.col(0.0);
    for (int i = 0; i < 3; ++i) {
      Terms a;
      double sum = 0.0;
      auto put = [&](int j) {
        const int v = pick(10, 100);
        a.push_back({j, static_cast<double>(v)}), sum += v;
        s.cols[static_cast<size_t>(j)].cost += v / 3.0;
      };
      for (int k = 0; k < 2; ++k) {
        for (const int y : b.y[k]) put(y);
      }
      for (int j = static_cast<int>(s.cols.size()) - 100; j < static_cast<int>(s.cols.size()); ++j) put(j);
      s.row(-kInf, std::floor(0.4 * sum), a);
    }
    for (size_t j = s.cols.size() - 100; j < s.cols.size(); ++j) s.cols[j].cost += pick(0, 40);
    for (Sys::Col& c : s.cols) c.cost = std::round(c.cost);
    Model m = s.model();
    m.sense = ObjSense::Maximize;
    SolverParams q = quiet();
    q.threads = 2;
    q.deterministic = true;
    milp_test::ScopedEnv env("MILP_PRODUCT_PARTITION", "0");
    const SolveResult off = solve(m, q);
    env.set("MILP_PRODUCT_PARTITION", "2");
    env.set("MILP_RESTART_FRAC", "0.001").set("MILP_RESTART_FRAC2", "0.001").set("MILP_RESTART_MIN", "1");
    env.set("MILP_RESTART_MINRED", "0").set("MILP_RESTART_WORK", "1e9");
    const ProductPartitionCounts c0 = product_partition_counts();
    const SolveResult on = solve(m, q), again = solve(m, q);
    const ProductPartitionCounts c = product_partition_counts();
    CHECK_EQ(c.attempts - c0.attempts, 2);  // one for each solve
    CHECK_EQ(c.equations - c0.equations, 4);
    REQUIRE(off.status == Status::Optimal && on.status == Status::Optimal);
    CHECK_NEAR(on.objective, off.objective, 1e-6);
    CHECK(miss(problem(m), on.x) <= 1e-6);
    CHECK_EQ(on.stats.nodes, again.stats.nodes);
    CHECK_EQ(on.stats.restarts, again.stats.restarts);
    CHECK(on.x == again.x);
    restarted += on.stats.restarts > 0;
  }
  std::printf("  restarts in %d of %d solves\n", restarted, count);
  CHECK(restarted > 0);
}

// The integer fold's problem (MILP_FOLD_INT, on by default) is presolved in a nested call: no second pass there. Items of
// three sizes in five bins, which fold, beside one group.
TEST(product_partition_int_fold) {
  const milp_test::ScopedEnv merge("MILP_MERGE_ITEMS", "0"), fold("MILP_FOLD_INT", "1");  // merge_items would take the items
  const int items = 24, bins = 5;
  Sys s;
  const Block b = block(s, 2, 3);
  for (int k = 0; k < 2; ++k) {
    s.row(1.0, kInf, {{b.x[k], 1.0}});
    for (int i = 0; i < 3; ++i) s.cols[static_cast<size_t>(b.y[k][i])].cost = 3 + (4 * k + 5 * i) % 7;
  }
  std::vector<Terms> load(static_cast<size_t>(bins));
  for (int i = 0; i < items; ++i) {
    Terms one;
    for (int c = 0; c < bins; ++c) {
      one.push_back({s.col(1 + (i / 8 * 5 + c * 7) % 11), 1.0});
      load[static_cast<size_t>(c)].push_back({one.back().first, 7.0 + 4 * (i / 8)});
    }
    s.row(1.0, 1.0, one);
  }
  for (int c = 0; c < bins; ++c) s.row(-kInf, 61.0 + c, load[static_cast<size_t>(c)]);
  const Model m = s.model();
  milp_test::ScopedEnv env("MILP_PRODUCT_PARTITION", "0");
  const SolveResult off = solve(m, quiet());
  env.set("MILP_PRODUCT_PARTITION", "2");
  const IntFoldCounts folds = int_fold_counts();
  const ProductPartitionCounts c0 = product_partition_counts();
  const SolveResult on = solve(m, quiet());
  const ProductPartitionCounts c = product_partition_counts();
  CHECK_EQ(int_fold_counts().folds - folds.folds, 1);
  CHECK_EQ(c.attempts - c0.attempts, 1);
  CHECK_EQ(c.equations - c0.equations, 2);
  REQUIRE(off.status == Status::Optimal && on.status == Status::Optimal);
  CHECK_NEAR(on.objective, off.objective, 1e-6);
  CHECK(miss(problem(m), on.x) <= 1e-6);
}
