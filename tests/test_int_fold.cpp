// MILP_FOLD_INT (T-0989; presolve/int_fold.hpp; 1 by default since T-0993): classes of interchangeable integer columns folded into their
// sums. The first tests are small problems whose folded size is known by hand, among them those that must not fold; the next
// ones take random problems made of copies of a block and go through every integer point of the folded problem: each one that
// satisfies it must split into a point of the problem with these sums, which is what the fold claims. The last ones compare
// whole solves with the switch on and off.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "milp/core/log.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/model.hpp"
#include "milp/core/step_stop.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"
#include "milp/presolve/int_fold.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/fold_early.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}

struct Col {
  double cost, lb, ub;
  bool integer = true;
};
struct Row {
  double lb, ub;
  std::map<Index, double> terms;
};

MipProblem problem(const std::vector<Col>& cols, const std::vector<Row>& rows) {
  MipProblem q;
  for (const Col& c : cols) {
    q.cost.push_back(c.cost), q.col_lb.push_back(c.lb), q.col_ub.push_back(c.ub), q.is_int.push_back(c.integer);
  }
  std::vector<Index> major, minor;
  std::vector<double> value;
  for (const Row& r : rows) {
    for (const auto& [j, v] : r.terms) major.push_back(j), minor.push_back(q.num_rows()), value.push_back(v);
    q.row_lb.push_back(r.lb), q.row_ub.push_back(r.ub);
  }
  q.A = SparseMatrix::from_triplets(q.num_cols(), q.num_rows(), major, minor, value);
  return q;
}

Model model_of(const MipProblem& q) {
  Model m;
  m.obj = q.cost, m.obj_offset = q.offset;
  m.col_lb = q.col_lb, m.col_ub = q.col_ub, m.row_lb = q.row_lb, m.row_ub = q.row_ub;
  m.A = q.A;
  for (Index j = 0; j < q.num_cols(); ++j) {
    m.col_type.push_back(q.is_int[j] ? VarType::Integer : VarType::Continuous);
    m.col_names.push_back("x" + std::to_string(j));
  }
  for (Index i = 0; i < q.num_rows(); ++i) m.row_names.push_back("r" + std::to_string(i));
  return m;
}

// Options that fold however many columns remain, if a tenth go (MILP_FOLD_INT=2).
IntFoldOptions any_size() {
  IntFoldOptions o;
  o.max_remain = 1.0;
  return o;
}

// The columns of the fold; the problem's own if there is none.
Index folded_cols(const MipProblem& q, IntFoldStats* stats = nullptr) {
  IntFoldStats st;
  const std::optional<IntFold> f = IntFold::make(q, any_size(), &st);
  if (stats) *stats = st;
  return f ? f->problem().num_cols() : q.num_cols();
}

// A generalized assignment problem with interchangeable items: sizes 3 / unit, a capacity per bin.
MipProblem assignment(int items, int bins, double unit = 1.0) {
  std::vector<Col> cols;
  std::vector<Row> rows;
  for (int i = 0; i < items; ++i) {
    for (int b = 0; b < bins; ++b) cols.push_back({1.0 + b, 0, 1});
  }
  for (int i = 0; i < items; ++i) {
    Row r{1, 1, {}};
    for (int b = 0; b < bins; ++b) r.terms[bins * i + b] = 1;
    rows.push_back(r);
  }
  for (int b = 0; b < bins; ++b) {
    Row r{-kInf, (7 + 4 * b) * unit, {}};
    for (int i = 0; i < items; ++i) r.terms[bins * i + b] = 3 * unit;
    rows.push_back(r);
  }
  return problem(cols, rows);
}

// x_i + x_i+1 <= 1 around a cycle of n.
MipProblem cycle(int n, bool integer) {
  std::vector<Row> rows;
  for (Index i = 0; i < n; ++i) rows.push_back({-kInf, 1, {{i, 1}, {(i + 1) % n, 1}}});
  return problem(std::vector<Col>(static_cast<size_t>(n), Col{-1, 0, 1, integer}), rows);
}

// a x_i + b x_j <= side for each edge (i, j) of a graph; the columns cost[i], in [0, ub].
MipProblem edges(const std::vector<double>& cost, const std::vector<std::pair<Index, Index>>& graph, double a, double b,
                 double side, double ub = 1) {
  std::vector<Col> cols;
  std::vector<Row> rows;
  for (const double c : cost) cols.push_back({c, 0, ub});
  for (const auto& [i, j] : graph) rows.push_back({-kInf, side, {{i, a}, {j, b}}});
  return problem(cols, rows);
}

// p and q side by side.
MipProblem beside(const MipProblem& p, const MipProblem& q) {
  std::vector<Col> cols;
  std::vector<Row> rows;
  for (const MipProblem* s : {&p, &q}) {
    const Index first = static_cast<Index>(cols.size()), row = static_cast<Index>(rows.size());
    for (Index j = 0; j < s->num_cols(); ++j) cols.push_back({s->cost[j], s->col_lb[j], s->col_ub[j], s->is_int[j] != 0});
    for (Index i = 0; i < s->num_rows(); ++i) rows.push_back({s->row_lb[i], s->row_ub[i], {}});
    for (Index j = 0; j < s->num_cols(); ++j) {
      for (Index k = s->A.begin(j); k < s->A.end(j); ++k) {
        rows[static_cast<size_t>(row + s->A.index[k])].terms[first + j] = s->A.value[k];
      }
    }
  }
  return problem(cols, rows);
}

// Copies of x_1 + ... + x_choices = 1 with a z_i for each x_i: z_i <= x_i, and x_i <= z_i + 1 or so (parallel), or
// x_i + z_i <= 1 (not parallel: together with the first no matrix of a network).
MipProblem choices(int copies, int of, bool parallel) {
  std::vector<Col> cols;
  std::vector<Row> rows;
  for (int t = 0; t < copies; ++t) {
    Row one{1, 1, {}};
    for (int i = 0; i < of; ++i) {
      const Index x = static_cast<Index>(cols.size()), z = x + 1;
      cols.push_back({1.0 + i, 0, 1}), cols.push_back({-3.0 - i, 0, 1});
      one.terms[x] = 1;
      rows.push_back({-kInf, 0, {{x, -1}, {z, 1}}});
      if (parallel) rows.push_back({-1, kInf, {{x, -1}, {z, 1}}});
      else rows.push_back({-kInf, 1, {{x, 1}, {z, 1}}});
    }
    rows.push_back(one);
  }
  return problem(cols, rows);
}

// The columns c of each of k copies of a block, joined by rows with two of them, a copy t with the copy t + s: many rows per
// column. Beside them rows within a copy (one of its columns each, or some), doubled rows, and at times one over all copies.
MipProblem joined(Rng& rng, bool large) {
  const Index n = large ? draw(rng, 2, 4) : draw(rng, 1, 3), k = large ? draw(rng, 4, 8) : draw(rng, 2, n == 1 ? 8 : n == 2 ? 5 : 3);
  std::vector<Col> cols;
  std::vector<Row> rows;
  std::vector<Col> block;
  for (Index c = 0; c < n; ++c) block.push_back({static_cast<double>(draw(rng, -5, 5)), 0, static_cast<double>(draw(rng, 1, 2))});
  for (Index t = 0; t < k; ++t) cols.insert(cols.end(), block.begin(), block.end());
  for (int r = draw(rng, 1, large ? 5 : 4); r-- > 0;) {
    const Index c = draw(rng, 0, n - 1), d = draw(rng, 0, n - 1), s = draw(rng, c == d ? 1 : 0, k - 1);
    const double b = draw(rng, 0, 2) == 0 ? 1.0 : -1.0, side = draw(rng, 0, 2), u = draw(rng, 0, 4) == 0 ? 0.5 : 1.0;
    const int times = draw(rng, 0, 3) == 0 ? 2 : 1;
    for (Index t = 0; t < k; ++t) {
      Row row{-kInf, side * u, {}};
      row.terms[t * n + c] += u, row.terms[(t + s) % k * n + d] += b * u;
      rows.push_back(row);
      if (times == 2) rows.push_back({-kInf, side + 1, {{t * n + c, -1.0}, {(t + s) % k * n + d, -b}}});
    }
  }
  if (draw(rng, 0, 1) == 0) {
    const double side = draw(rng, 1, 2), low = draw(rng, 0, 1) == 0 ? side : -kInf;
    for (Index t = 0; t < k; ++t) {
      Row own{low, side, {}};
      for (Index c = 0; c < n; ++c) own.terms[t * n + c] = 1;
      rows.push_back(own);
    }
  }
  if (draw(rng, 0, 2) == 0) {
    Row all{-kInf, static_cast<double>(draw(rng, 2, 3 * k)), {}};
    const Index c = draw(rng, 0, n - 1);
    for (Index t = 0; t < k; ++t) all.terms[t * n + c] = 3;
    rows.push_back(all);
  }
  for (Row& r : rows) std::erase_if(r.terms, [](const auto& term) { return term.second == 0.0; });
  return problem(cols, rows);
}

// Copies of a block: its columns with random bounds, costs and types, rows of its own, rows that all copies share with the same
// coefficients, and rows that join a copy with the next one around the ring. In a random order. large: for whole solves,
// so that presolve leaves something.
MipProblem copies(Rng& rng, bool continuous, bool large) {
  std::vector<Col> cols;
  std::vector<Row> rows;
  std::vector<Row> shared;
  for (int s = draw(rng, 1, 3); s-- > 0;) shared.push_back({-kInf, kInf, {}});
  const int blocks = draw(rng, 1, 2);
  // Mostly +-1, and at times the row's own multiple of them.
  auto unit = [&] { return draw(rng, 0, 3) != 0 ? 1.0 : draw(rng, 0, 1) != 0 ? 0.25 : 3.0; };
  auto coef = [&] { return draw(rng, 0, 9) == 0 ? 2.0 : draw(rng, 0, 3) == 0 ? -1.0 : 1.0; };
  for (int b = 0; b < blocks; ++b) {
    const Index n = large ? draw(rng, 2, 5) : draw(rng, 1, blocks == 2 ? 2 : 3);
    const Index k = large ? draw(rng, 4, 9) : draw(rng, 2, n == 1 ? 5 : n == 2 ? 4 : 3);
    const Index first = static_cast<Index>(cols.size());
    std::vector<Col> block;
    for (Index c = 0; c < n; ++c) {
      block.push_back({static_cast<double>(draw(rng, -5, 5)), 0.0, static_cast<double>(draw(rng, 1, 2)),
                       !continuous || draw(rng, 0, 2) != 0});
    }
    for (Index t = 0; t < k; ++t) cols.insert(cols.end(), block.begin(), block.end());
    for (int r = draw(rng, 0, 2); r-- > 0;) {
      const double u = unit(), side = u * draw(rng, 0, 3);
      Row own{draw(rng, 0, 4) == 0 ? side : -kInf, side, {}};
      std::map<Index, double> terms;
      for (Index c = 0; c < n; ++c) {
        if (draw(rng, 0, 3) != 0) terms[c] = u * coef();
      }
      for (Index t = 0; t < k; ++t) {
        own.terms.clear();
        for (const auto& [c, v] : terms) own.terms[first + t * n + c] = v;
        rows.push_back(own);
      }
    }
    if (draw(rng, 0, 2) != 0) {
      const Index c = draw(rng, 0, n - 1), d = draw(rng, 0, n - 1);
      const double u = coef(), v = coef(), side = draw(rng, 0, 2);
      for (Index t = 0; t < k; ++t) {
        Row ring{-kInf, side, {}};
        ring.terms[first + t * n + c] += u;
        ring.terms[first + (t + 1) % k * n + d] += v;
        rows.push_back(ring);
      }
    }
    for (Row& s : shared) {
      for (Index c = 0; c < n; ++c) {
        const double v = draw(rng, 0, 2) == 0 ? 0.0 : draw(rng, 1, 7);
        for (Index t = 0; t < k && v != 0.0; ++t) s.terms[first + t * n + c] = v;
      }
    }
  }
  for (Row& s : shared) {
    double most = 0.0;
    for (const auto& [j, v] : s.terms) most += v * cols[static_cast<size_t>(j)].ub;
    s.ub = std::floor(most * draw(rng, 3, 8) / 10.0);
    if (draw(rng, 0, 2) == 0) s.lb = std::floor(s.ub / 2);
    rows.push_back(s);
  }
  // The order.
  std::vector<Index> to(cols.size());
  std::iota(to.begin(), to.end(), 0);
  for (size_t i = to.size(); i > 1; --i) std::swap(to[i - 1], to[static_cast<size_t>(draw(rng, 0, static_cast<int>(i) - 1))]);
  std::vector<Col> cols2(cols);
  for (size_t j = 0; j < cols.size(); ++j) cols2[static_cast<size_t>(to[j])] = cols[j];
  for (Row& r : rows) {
    std::map<Index, double> terms;
    for (const auto& [j, v] : r.terms) {
      if (v != 0.0) terms[to[static_cast<size_t>(j)]] = v;
    }
    r.terms = std::move(terms);
  }
  for (size_t i = rows.size(); i > 1; --i) std::swap(rows[i - 1], rows[static_cast<size_t>(draw(rng, 0, static_cast<int>(i) - 1))]);
  return problem(cols2, rows);
}

// Groups of equal items into bins with tight capacities: a cost per group and bin, a size per group. For whole solves whose
// fold needs a search.
// `hard`: more of them, their sizes farther apart and almost no room left, for a search that a node limit ends.
MipProblem groups(Rng& rng, bool hard = false) {
  const Index kinds = hard ? 15 : draw(rng, 6, 9), bins = hard ? 7 : draw(rng, 3, 5);
  std::vector<Col> cols;
  std::vector<Row> rows, bin(static_cast<size_t>(bins), Row{-kInf, 0, {}});
  double total = 0.0;
  for (Index g = 0; g < kinds; ++g) {
    const int items = hard ? draw(rng, 4, 8) : draw(rng, 3, 6), size = draw(rng, 5, hard ? 97 : 25);
    std::vector<double> cost;
    for (Index b = 0; b < bins; ++b) cost.push_back(draw(rng, 10, 60));
    for (int i = 0; i < items; ++i) {
      Row one{1, 1, {}};
      for (Index b = 0; b < bins; ++b) {
        const Index j = static_cast<Index>(cols.size());
        cols.push_back({cost[static_cast<size_t>(b)], 0, 1});
        one.terms[j] = 1, bin[static_cast<size_t>(b)].terms[j] = size;
      }
      rows.push_back(one);
      total += size;
    }
  }
  for (Row& r : bin) {
    r.ub = std::ceil((hard ? 1.003 : 1.04) * total / bins) + draw(rng, 0, 3);
    rows.push_back(r);
  }
  return problem(cols, rows);
}

// Ten groups of four equal items into three bins, with eight weighted sums over the groups' numbers that are to meet a target;
// what they miss it by is the cost. Any assignment is a point, the relaxation costs 0, and with 15^10 assignments against
// about 1000^8 values of the sums none does: open for as long as anyone waits.
MipProblem split_targets(Rng& rng) {
  const Index kinds = 10, items = 4, bins = 3, sums = 8;
  std::vector<Col> cols;
  std::vector<Row> rows, target(static_cast<size_t>(sums), Row{0, 0, {}});
  std::vector<double> total(static_cast<size_t>(sums), 0.0);
  for (Index g = 0; g < kinds; ++g) {
    std::vector<double> weight;
    for (Index k = 0; k < sums * bins; ++k) weight.push_back(draw(rng, 0, 99));
    for (Index i = 0; i < items; ++i) {
      Row one{1, 1, {}};
      for (Index b = 0; b < bins; ++b) {
        const Index j = static_cast<Index>(cols.size());
        cols.push_back({0, 0, 1});
        one.terms[j] = 1;
        for (Index r = 0; r < sums; ++r) {
          const double w = weight[static_cast<size_t>(r * bins + b)];
          target[static_cast<size_t>(r)].terms[j] = w, total[static_cast<size_t>(r)] += w;
        }
      }
      rows.push_back(one);
    }
  }
  for (Index r = 0; r < sums; ++r) {
    Row& row = target[static_cast<size_t>(r)];
    row.lb = row.ub = std::floor(total[static_cast<size_t>(r)] / bins);
    for (const double sign : {1.0, -1.0}) {
      row.terms[static_cast<Index>(cols.size())] = sign;
      cols.push_back({1, 0, 100000, false});
    }
    rows.push_back(row);
  }
  return problem(cols, rows);
}

// Every integer point within q's bounds, if they are at most `most`; false otherwise.
template <class F>
bool each_point(const MipProblem& q, double most, const F& f) {
  double points = 1.0;
  for (Index j = 0; j < q.num_cols(); ++j) points *= q.col_ub[j] - q.col_lb[j] + 1.0;
  if (!(points <= most)) return false;
  std::vector<double> x = q.col_lb;
  for (;;) {
    f(x);
    size_t j = 0;
    for (; j < x.size() && x[j] == q.col_ub[j]; ++j) x[j] = q.col_lb[j];
    if (j == x.size()) return true;
    x[j] += 1.0;
  }
}

SolveResult solve_with(const MipProblem& q, const char* fold) {
  milp_test::ScopedEnv env("MILP_FOLD_INT", fold);
  SolverParams params;
  params.time_limit = 60;
  params.mem_limit_mb = milp_test::kTestMemLimitMb;
  params.verbosity = 0;
  params.threads = 1;
  params.mip_rel_gap = 0.0;
  return solve(model_of(q), params);
}

}  // namespace

// The cases of T-0971's tool, with the sizes known by hand.
TEST(int_fold_known_sizes) {
  // Items per bin are interchangeable, an item's row joins its columns: a network with the sums.
  IntFoldStats st;
  CHECK(folded_cols(assignment(6, 3), &st) == 3);
  CHECK(st.classes == 3 && st.passed == 3 && st.passed_cols == 18 && st.fold_rows == 4 && st.fold_nnz == 6);
  CHECK(folded_cols(assignment(6, 3, 0.1)) == 3);  // 0.3 x: read as x, the sides rounded
  // 3 x <= 4 is x <= 1.
  CHECK(folded_cols(problem({{1, 0, 5}, {1, 0, 5}}, {{-kInf, 4, {{0, 3}}}, {-kInf, 4, {{1, 3}}}})) == 1);
  // 2 x + 3 z <= 4 twice: entries other than +-1.
  CHECK(folded_cols(problem({{-1, 0, 5}, {-1, 0, 5}, {-2, 0, 5}, {-2, 0, 5}},
                            {{-kInf, 4, {{0, 2}, {2, 3}}}, {-kInf, 4, {{1, 2}, {3, 3}}}})) == 4);
  // Cycles: the odd ones have a half-integral vertex.
  CHECK(folded_cols(cycle(5, true), &st) == 5);
  CHECK(st.tested == 1 && st.passed == 0);
  CHECK(folded_cols(cycle(4, true)) == 1);
  CHECK(folded_cols(cycle(7, true)) == 7);
  CHECK(folded_cols(cycle(8, true)) == 1);
  // A continuous column with a fractional coefficient in the row of an integer one.
  CHECK(folded_cols(problem({{1, 0, 3}, {1, 0, 3}, {1, 0, 9, false}, {1, 0, 9, false}},
                            {{2.5, kInf, {{0, 1}, {2, 0.3}}}, {2.5, kInf, {{1, 1}, {3, 0.3}}}})) == 4);
}

// Columns with three rows of two entries each: a network by its rows, if the graph has no odd cycle.
TEST(int_fold_by_rows) {
  using Graph = std::vector<std::pair<Index, Index>>;
  Graph k33, cube;
  for (Index i = 0; i < 3; ++i) {
    for (Index j = 3; j < 6; ++j) k33.push_back({i, j});
  }
  for (Index i = 0; i < 8; ++i) {
    for (const Index b : {1, 2, 4}) {
      if (!(i & b)) cube.push_back({i, i | b});
    }
  }
  const std::vector<double> sides{1, 1, 1, -2, -2, -2};
  IntFoldStats st;
  CHECK(folded_cols(edges(sides, k33, 1, 1, 1), &st) == 2);
  CHECK(st.passed == 2 && st.by_rows == 2 && st.fold_rows == 1);
  CHECK(folded_cols(edges(sides, k33, 1, -1, 0)) == 2);
  CHECK(folded_cols(edges(std::vector<double>(6, -1), k33, 1, 1, 3, 2)) == 1);
  CHECK(folded_cols(edges(std::vector<double>(8, -1), cube, 1, 1, 1), &st) == 1);
  CHECK(st.by_rows == 1);
  // Triangles in it: x = 1/2 everywhere is a vertex.
  const Graph k4{{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
  CHECK(folded_cols(edges(std::vector<double>(4, -1), k4, 1, 1, 1), &st) == 4);
  CHECK(st.tested == 1 && st.passed == 0);
  // Each component by its own test.
  CHECK(folded_cols(beside(assignment(6, 3), edges(sides, k33, 1, 1, 1)), &st) == 5);
  CHECK(st.passed == 5 && st.by_rows == 2);
  // One component that needs both: x_1 + x_2 <= 1 takes the sum of two columns that each have two rows x_i <= y_j. With
  // x = (1/2, 1/2) and y = (1/2, 1/2) for the sums 1 and 1 there is no integral point. Alone, the y fold.
  std::vector<Col> cols{{-9, 0, 1}, {-9, 0, 1}, {4, 0, 1}, {4, 0, 1}};
  std::vector<Row> rows{{-kInf, 1, {{0, 1}, {1, 1}}}};
  for (Index i = 0; i < 2; ++i) {
    for (Index j = 2; j < 4; ++j) rows.push_back({-kInf, 0, {{i, 1}, {j, -1}}});
  }
  CHECK(folded_cols(problem(cols, rows), &st) == 3);
  CHECK(st.tested == 2 && st.passed == 1);
  // A class that fails leaves nothing behind: y_i + z_j + x_ij <= 1 with triangles among the x_ij of each i. Without the x, the
  // y and z pass by rows.
  cols.assign(9, Col{-1, 0, 1}), cols.insert(cols.end(), 3, Col{-2, 0, 1}), cols.insert(cols.end(), 3, Col{-3, 0, 1});
  rows.clear();
  for (Index i = 0; i < 3; ++i) {
    for (Index j = 0; j < 3; ++j) {
      rows.push_back({-kInf, 1, {{3 * i + j, 1}, {9 + i, 1}, {12 + j, 1}}});
      rows.push_back({-kInf, 1, {{3 * i + j, 1}, {3 * i + (j + 1) % 3, 1}}});
    }
  }
  CHECK(folded_cols(problem(cols, rows), &st) == 15);
  CHECK(st.tested == 3 && st.passed == 2 && st.by_rows == 2);
  // Two copies of x_i <= y_j (by rows only) and a transportation problem w (by columns only), each column a class of its own.
  // Beside each other they fold; joined by a column v, with x_1 + v <= 1 and in a row of w, they do not, whatever the order
  // that the classes come in.
  Rng rng(34);
  for (int t = 0; t < 60; ++t) {
    const Index a = t % 2 != 0 ? 4 : 3, b = 7 - a, each = 3 + a + 3 * b + 1;  // x, y, w = 3 b, v
    std::vector<Index> at(static_cast<size_t>(each));
    std::iota(at.begin(), at.end(), 0);
    for (size_t i = at.size(); i > 1; --i) std::swap(at[i - 1], at[static_cast<size_t>(draw(rng, 0, static_cast<int>(i) - 1))]);
    for (const bool join : {false, true}) {
      cols.clear(), rows.clear();
      for (Index c = 0; c < 2; ++c) {
        const auto col = [&](Index j) { return c * each + at[static_cast<size_t>(j)]; };
        for (Index j = 0; j < each; ++j) cols.push_back({-1.0 - j, 0, 1});
        for (Index i = 0; i < 3; ++i) {
          for (Index j = 0; j < a; ++j) rows.push_back({-kInf, 0, {{col(i), 1}, {col(3 + j), -1}}});
        }
        for (Index i = 0; i < 3; ++i) {
          Row r{-kInf, 1, {}};
          for (Index j = 0; j < b; ++j) r.terms[col(3 + a + i * b + j)] = 1;
          if (join && i == 0) r.terms[col(each - 1)] = 1;
          rows.push_back(r);
        }
        if (join) rows.push_back({-kInf, 1, {{col(0), 1}, {col(each - 1), 1}}});
        for (Index j = 0; j < b; ++j) {
          Row r{-kInf, 1, {}};
          for (Index i = 0; i < 3; ++i) r.terms[col(3 + a + i * b + j)] = 1;
          rows.push_back(r);
        }
      }
      CHECK(folded_cols(problem(cols, rows), &st) == (join ? 2 * each : each));
      CHECK(st.tested == each && (st.passed == each) == !join && (join || st.by_rows == 3 + a));
    }
  }
}

// Rows and columns that make no difference are left out before the tests.
TEST(int_fold_reduction) {
  // Three entries per column and three to five per row: folds because the z go with their doubled rows.
  IntFoldStats st;
  CHECK(folded_cols(choices(4, 3, true), &st) == 6);
  CHECK(st.passed == 6 && st.by_rows == 0);
  CHECK(folded_cols(choices(3, 5, true)) == 10);
  // The two rows of a pair x, z differ in one sign, which is no scaling: [-1 1; 1 1] has determinant -2.
  CHECK(folded_cols(choices(4, 3, false)) == 24);
  std::vector<Col> cols;
  std::vector<Row> rows;
  for (Index t = 0; t < 4; ++t) {
    cols.push_back({-1, 0, 1}), cols.push_back({-2, 0, 1});
    rows.push_back({-kInf, 1, {{2 * t, 1}, {2 * t + 1, 1}}});
    rows.push_back({-kInf, 0, {{2 * t, 1}, {2 * t + 1, -1}}});
  }
  CHECK(folded_cols(problem(cols, rows), &st) == 8);
  CHECK(st.tested == 2 && st.passed == 1);
  // An odd cycle with such columns z_i hanging on it stays, and they with it.
  cols.assign(5, Col{-1, 0, 1}), cols.insert(cols.end(), 5, Col{-2, 0, 1});
  rows.clear();
  for (Index i = 0; i < 5; ++i) {
    rows.push_back({-kInf, 1, {{i, 1}, {(i + 1) % 5, 1}}});
    rows.push_back({-kInf, 0, {{i, -1}, {5 + i, 1}}});
    rows.push_back({-1, kInf, {{i, -1}, {5 + i, 1}}});
  }
  CHECK(folded_cols(problem(cols, rows), &st) == 10);
  CHECK(st.tested == 2 && st.passed == 1);
}

TEST(int_fold_continuous_columns) {
  // The odd cycle of continuous columns folds; the integer column beside it stays.
  std::vector<Row> rows;
  std::vector<Col> cols(5, Col{-1, 0, 1, false});
  for (Index i = 0; i < 5; ++i) rows.push_back({-kInf, 1, {{i, 1}, {(i + 1) % 5, 1}}});
  cols.push_back({-1, 0, 3});
  rows.push_back({-kInf, 6.5, {{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 2}}});
  const MipProblem q = problem(cols, rows);
  const std::optional<IntFold> f = IntFold::make(q, IntFoldOptions(), nullptr);
  REQUIRE(f.has_value());
  CHECK(f->problem().num_cols() == 2);
  std::vector<double> y(2), x;
  y[static_cast<size_t>(f->classes()[0])] = 2.5, y[static_cast<size_t>(f->classes()[5])] = 2.0;
  CHECK(f->problem().max_violation(y) <= 1e-9);
  REQUIRE(f->split(y, 10.0, x));
  CHECK_NEAR(x[0] + x[1] + x[2] + x[3] + x[4], 2.5, 1e-6);
  CHECK(x[5] == 2.0);
  // Integer columns in the odd cycle's rows: the cycle is no network, so its rows cannot split them. x_i + z_i <= 1.
  cols.assign(5, Col{-1, 0, 1, false});
  cols.insert(cols.end(), 5, Col{-2, 0, 1});
  rows.resize(5);
  for (Index i = 0; i < 5; ++i) rows[static_cast<size_t>(i)].terms[5 + i] = 1;
  CHECK(folded_cols(problem(cols, rows)) == 10);  // the integers stay, so the rows and the cycle's columns differ as well
}

TEST(int_fold_limits) {
  const MipProblem q = assignment(6, 3);
  IntFoldStats st;
  IntFoldOptions o;
  o.work_limit = 0;
  CHECK(!IntFold::make(q, o, &st).has_value());
  CHECK(std::string(st.why) == "the work limit");
  o = IntFoldOptions();
  o.min_share = 0.9;  // 15 of the 18 columns go
  CHECK(!IntFold::make(q, o, &st).has_value());
  o.min_share = 0.8;
  CHECK(IntFold::make(q, o, &st).has_value());
  // The work is the thread's.
  const long long before = work::now();
  CHECK(IntFold::make(q, o, &st).has_value());
  CHECK(st.work > 0 && work::now() - before == st.work);
  // A side that the tolerance rounds up: 1.9999985 takes x + y = 2 for a point that holds.
  auto sides = [](double side) {
    std::vector<Row> rows;
    for (Index i = 0; i < 4; ++i) rows.push_back({-kInf, side, {{i, 1}, {(i + 1) % 4, 1}}});
    return problem(std::vector<Col>(4, Col{-1, 0, 3}), rows);
  };
  CHECK(folded_cols(sides(2.0)) == 1);
  CHECK(folded_cols(sides(1.9999985)) == 4);
  CHECK(folded_cols(sides(1.99)) == 1);
}

// IntFoldOptions::stop (MILP_PRESOLVE_DEADLINE=2; T-1358): a fold is made whole or not at all, wherever the stop comes.
TEST(int_fold_stopped_leaves_nothing) {
  Rng rng(1358);
  int folds = 0, stops = 0;
  std::vector<MipProblem> qs = {assignment(6, 3), choices(4, 3, true), cycle(8, true)};
  for (int t = 0; t < 40; ++t) qs.push_back(t % 2 != 0 ? joined(rng, true) : copies(rng, true, true));
  for (const MipProblem& q : qs) {
    const MipProblem before = q;
    IntFoldStats st;
    const std::optional<IntFold> whole = IntFold::make(q, any_size(), &st);
    const std::string why = st.why;
    const long long work = st.work;
    folds += whole.has_value();
    bool ended = false;
    long long after = 0;  // stops at which it still ended as without one
    for (long long w = 0; !ended && w < 100 * (work + 100); w += 1 + work / 150) {
      const work::StopScope stop(work::now() + w);
      IntFoldOptions o = any_size();
      o.stop = StepStop::here();
      const long long count = work::now();
      const std::optional<IntFold> f = IntFold::make(q, o, &st);
      CHECK_EQ(work::now() - count, st.work);
      if (std::string(st.why) == "the solve's limit") {
        CHECK(!f.has_value());
        CHECK(st.work <= work);
        ++stops;
        continue;
      }
      // Not stopped: the fold it is without a stop, or none for the same reason.
      CHECK_EQ(f.has_value(), whole.has_value());
      CHECK(std::string(st.why) == why);
      CHECK_EQ(st.work, work);
      if (f && whole) CHECK(f->classes() == whole->classes() && f->problem().A.value == whole->problem().A.value);
      ended = ++after > 3;
    }
    CHECK(ended);
    CHECK(q.A.value == before.A.value && q.col_lb == before.col_lb && q.col_ub == before.col_ub && q.row_lb == before.row_lb);
  }
  CHECK(folds > 10);
  CHECK(stops > 1000);
  // The clock: a deadline that has passed, before any work.
  const DeadlineScope past(0.0);
  IntFoldStats st;
  IntFoldOptions o = any_size();
  CHECK(IntFold::make(qs[0], o, &st).has_value());
  o.stop = StepStop::here();
  CHECK(!IntFold::make(qs[0], o, &st).has_value());
  CHECK(std::string(st.why) == "the solve's limit" && st.work == 0);
}

// Level 1 folds when at most half of the columns remain, level 2 when at least a tenth go.
TEST(int_fold_threshold) {
  // Four interchangeable columns, and `others` that are alone (each its own cost): 1 + others of 4 + others remain.
  const auto beside_four = [](int others) {
    std::vector<Col> cols(4, Col{-1, 0, 3});
    for (int i = 0; i < others; ++i) cols.push_back({-2.0 - i, 0, 3});
    Row all{-kInf, 7, {}};
    for (Index j = 0; j < static_cast<Index>(cols.size()); ++j) all.terms[j] = j < 4 ? 2 : 3;
    return problem(cols, {all});
  };
  IntFoldStats st;
  const std::optional<IntFold> half = IntFold::make(beside_four(2), IntFoldOptions(), &st);  // 3 of 6: just folds
  REQUIRE(half.has_value());
  CHECK(half->problem().num_cols() == 3 && st.would_remain == 0);
  CHECK(!IntFold::make(beside_four(3), IntFoldOptions(), &st).has_value());  // 4 of 7
  CHECK(st.would_remain == 4 && st.cols == 7 && st.fold_cols == 0);
  CHECK(std::string(st.why) == "too many columns remain");
  CHECK(IntFold::make(beside_four(3), any_size(), &st).has_value());
  CHECK(st.fold_cols == 4 && st.would_remain == 0);
  // Less than a tenth goes (3 of 34): neither, and the work stops before the size is known.
  CHECK(!IntFold::make(beside_four(30), any_size(), &st).has_value());
  CHECK(!IntFold::make(beside_four(30), IntFoldOptions(), &st).has_value());
  CHECK(st.would_remain == 0);
}

// Sums equal in doubles but not in the reals are different classes.
TEST(int_fold_exact_sums) {
  // Two rows over five continuous columns of one class and an integer pair: 1e16 + 1 - 1e16 against 1e16 - 1e16.
  std::vector<Col> cols(6, Col{0, 0, 1, false});
  cols.push_back({-1, 0, 1}), cols.push_back({-1, 0, 1}), cols.push_back({-1, 0, 1}), cols.push_back({-1, 0, 1});
  const MipProblem q = problem(cols, {{-kInf, 1, {{0, 1e16}, {1, 1}, {2, -1e16}, {6, 1}, {7, 1}}},
                                      {-kInf, 1, {{3, 1e16}, {5, -1e16}, {8, 1}, {9, 1}}}});
  const std::optional<IntFold> f = IntFold::make(q, any_size(), nullptr);
  if (f) {
    CHECK(f->classes()[6] != f->classes()[8]);
    CHECK(f->classes()[0] != f->classes()[3]);
  }
}

// The claim of the fold on random problems: every point of the folded problem splits.
TEST(int_fold_every_point_splits) {
  Rng rng(989);
  int folds = 0, partly = 0, by_rows = 0, points = 0;
  for (int t = 0; t < milp_test::sanitized_count(3000, 20); ++t) {
    const MipProblem q = t % 2 != 0 ? joined(rng, false) : copies(rng, false, false);
    IntFoldOptions o = any_size();
    o.min_share = 0.01;
    IntFoldStats st;
    const std::optional<IntFold> f = IntFold::make(q, o, &st);
    if (!f) continue;
    ++folds;
    partly += st.passed < st.tested, by_rows += st.by_rows > 0;
    const MipProblem& p = f->problem();
    int here = 0;
    double folded_best = kInf;
    std::string bad;
    each_point(p, 3000, [&](const std::vector<double>& y) {
      if (p.max_violation(y) > 1e-9) return;
      folded_best = std::min(folded_best, p.objective(y));
      if (++here > 60 || !bad.empty()) return;
      std::vector<double> x;
      if (!f->split(y, 10.0, x)) bad = "a point does not split";
      else if (q.max_violation(x) > 1e-9) bad = "the split point does not hold";
      else if (q.objective(x) > p.objective(y) + 1e-9) bad = "the split point costs more";
    });
    points += here;
    // And the other way: every point of the problem is one of the folded problem, at the same cost.
    double best = kInf;
    const bool all = each_point(q, 5000, [&](const std::vector<double>& x) {
      if (q.max_violation(x) > 1e-9) return;
      best = std::min(best, q.objective(x));
      const std::vector<double> y = f->sums(x);
      if (p.max_violation(y) > 1e-9) bad = "a point is cut off";
      if (std::abs(p.objective(y) - q.objective(x)) > 1e-9) bad = "another cost";
    });
    if (all && best != folded_best && std::abs(best - folded_best) > 1e-9) bad = "another optimum";
    if (!bad.empty()) std::printf("  problem %d: %s\n", t, bad.c_str());
    CHECK(bad.empty());
  }
  std::printf("  %d folds, %d with classes that failed, %d with classes by rows, %d points\n", folds, partly, by_rows, points);
  if (!milp_test::kSanitized) CHECK(folds >= 600 && partly >= 60 && by_rows >= 100 && points >= 4000);
}

// Whole solves, on against off.
TEST(int_fold_solves) {
  Rng rng(9890);
  const IntFoldCounts before = int_fold_counts();
  for (int t = 0; t < milp_test::sanitized_count(2000, 20); ++t) {
    const MipProblem q = t % 4 == 3 ? joined(rng, true) : copies(rng, t % 2 != 0, true);
    const SolveResult off = solve_with(q, "0"), on = solve_with(q, t % 3 == 0 ? "1" : "2");
    const bool same = on.status == off.status && on.has_solution == off.has_solution &&
                      (!off.has_solution || (std::abs(on.objective - off.objective) <= 1e-6 * std::max(1.0, std::abs(off.objective)) &&
                                             model_of(q).violation(on.x).max() <= 1e-6));
    if (!same) {
      std::printf("  problem %d: off %s %.10g, on %s %.10g\n", t, to_string(off.status), off.objective, to_string(on.status),
                  on.objective);
    }
    CHECK(same);
  }
  const IntFoldCounts after = int_fold_counts();
  if (!milp_test::kSanitized) CHECK(after.folds >= before.folds + 40 && after.splits >= before.splits + 40);
  CHECK(after.failures == before.failures);
}

// What follows when the presolved answer of the fold is refused (MILP_DEBUG_FOLD_DISCARD, as no known model does it by itself):
// the fold is solved again without presolve. Nobody makes a restart that this search asks for, and its request (bounds and
// cuts) is in the fold's columns. Level 1: it does not ask. Level 2: it does, and its answer is not used. Before, the bounds
// were put on the problem's columns, and an unfinished search's answer came back as optimal.
TEST(int_fold_discarded_answer) {
  // A restart as soon as the root fixes a column; no cuts, so that it is not closed.
  const milp_test::ScopedEnv frac("MILP_RESTART_FRAC", "0.01"), frac2("MILP_RESTART_FRAC2", "0.01"), few("MILP_RESTART_MIN", "1");
  const milp_test::ScopedEnv removed("MILP_RESTART_MINRED", "0"), work("MILP_RESTART_WORK", "1000"), no_cuts("MILP_NO_CUTS", "1");
  const milp_test::ScopedEnv items("MILP_MERGE_ITEMS", "0");  // it would take these groups in presolve (T-0962)
  const auto answer = [](const MipProblem& q, const char* fold, const char* discard) {
    const milp_test::ScopedEnv on("MILP_FOLD_INT", fold), debug("MILP_DEBUG_FOLD_DISCARD", discard);
    SolverParams params;
    params.time_limit = 60;
    params.mem_limit_mb = milp_test::kTestMemLimitMb;
    params.verbosity = 0;
    params.threads = 1;
    params.mip_rel_gap = 0.0;
    params.deterministic = true;
    return solve(model_of(q), params);
  };
  Rng rng(9891);
  long long open = 0;
  int wrong = 0;
  for (int t = 0; t < 60; ++t) {
    const MipProblem q = groups(rng);
    const SolveResult off = answer(q, "0", "0");
    for (const char* level : {"1", "2"}) {
      const IntFoldCounts before = int_fold_counts();
      const SolveResult on = answer(q, "1", level);
      const IntFoldCounts after = int_fold_counts();
      const bool same = on.status == off.status && on.has_solution == off.has_solution &&
                        (!off.has_solution || (std::abs(on.objective - off.objective) <= 1e-6 * std::max(1.0, std::abs(off.objective)) &&
                                               model_of(q).violation(on.x).max() <= 1e-6));
      if (!same) {
        std::printf("  problem %d, level %s: off %s %.10g, on %s %.10g\n", t, level, to_string(off.status), off.objective,
                    to_string(on.status), on.objective);
      }
      wrong += !same;
      CHECK(after.folds == before.folds + 1 && after.again == before.again + 1);
      if (level[0] == '1') CHECK(after.open_restarts == before.open_restarts);
      else open += after.open_restarts - before.open_restarts;
    }
  }
  std::printf("  %lld answers with a restart left to make, %d wrong\n", open, wrong);
  CHECK(wrong == 0);
  CHECK(open >= 20);
}

// MILP_FOLD_SPLIT_EARLY (T-1103): a limit ends the search on the fold, and the split of its answer does not end within its
// allowance (MILP_DEBUG_FOLD_SPLIT; neos-631710 does it by its size). With the switch at 0 the solve has no solution and no
// bound. With it the answer is the point split beside the search: the search's own, or an older one if there was no time for
// that; and the bound is the search's, also when no point was split. In deterministic mode (T-1117) the point counts at a time
// limit only, as the clock decides how far the thread gets: at a node limit there is the bound, and the solve is the one
// without the switch. First with a node limit, then solves to their time limit. Level 1 is run as the default, not set.
TEST(int_fold_split_early) {
  const milp_test::ScopedEnv items("MILP_MERGE_ITEMS", "0");  // it would take these groups in presolve (T-0962)
  struct Arm {
    int threads;
    bool det;
    long long nodes;
    double seconds;
  };
  const auto run = [](const MipProblem& q, const Arm& arm, const char* early, const char* debug,
                      const std::vector<double>& start = {}, bool listen = false) {
    const milp_test::ScopedEnv on("MILP_FOLD_INT", "1"), sw("MILP_FOLD_SPLIT_EARLY", early);
    const milp_test::ScopedEnv fail("MILP_DEBUG_FOLD_SPLIT", debug);
    SolverParams params;
    params.time_limit = arm.seconds;
    params.node_limit = arm.nodes;
    params.mem_limit_mb = milp_test::kTestMemLimitMb;
    params.verbosity = 0;
    params.threads = arm.threads;
    params.mip_rel_gap = 0.0;
    params.deterministic = arm.det;
    if (listen) params.on_incumbent = [](const std::vector<double>&, double, double) { return false; };
    return start.empty() ? solve(model_of(q), params) : solve(model_of(q), params, start);
  };
  const auto print = [](const char* name, const SolveResult& r) {
    std::printf("    %s: %s, solution %d, %.10g, bound %.10g, %lld nodes\n", name, to_string(r.status), r.has_solution ? 1 : 0,
                r.objective, r.bound, static_cast<long long>(r.stats.nodes));
  };
  const auto holds = [](const MipProblem& q, const SolveResult& r) {
    return r.has_solution && model_of(q).violation(r.x).max() <= 1e-6 && r.bound > -kInf && r.bound <= r.objective;
  };
  Rng rng(9892);
  int stopped = 0, older = 0;
  for (int t = 0; t < milp_test::sanitized_count(3, 2); ++t) {
    const MipProblem q = groups(rng, true);
    for (const Arm& arm : {Arm{1, true, 10, 60.0}, Arm{2, true, 10, 60.0}, Arm{1, false, 10, 60.0}, Arm{2, false, 10, 60.0}}) {
      const SolveResult off = run(q, arm, "0", nullptr), on = run(q, arm, "2", nullptr);
      bool ok = CHECK(on.has_solution == off.has_solution);
      if (arm.det) {  // the thread changes no count
        ok = CHECK(on.status == off.status && on.objective == off.objective && on.bound == off.bound) && ok;
        ok = CHECK(on.stats.work == off.stats.work && on.stats.nodes == off.stats.nodes) && ok;
      }
      const SolveResult lost = run(q, arm, "0", "1"), kept = run(q, arm, "2", "1"), first = run(q, arm, "2", "2");
      const SolveResult none = run(q, arm, "2", "3"), heard = run(q, arm, "2", "1", {}, true);
      const SolveResult late = run(q, arm, nullptr, "1");
      const SolveResult hangs = arm.det ? run(q, arm, "2", "4") : off;  // else it may be the answer's split that is waited for
      const std::pair<const char*, const SolveResult*> all[] = {{"off", &off},     {"on", &on},     {"lost", &lost},
                                                                {"kept", &kept},   {"first", &first}, {"none", &none},
                                                                {"heard", &heard}, {"late", &late}, {"hangs", &hangs}};
      // Two threads that share no rounds may solve a problem within the limit.
      const bool limit = std::all_of(std::begin(all), std::end(all), [](const auto& a) { return a.second->status == Status::NodeLimit; });
      if (limit && off.has_solution) {
        ++stopped;
        ok = CHECK(!lost.has_solution && !(lost.bound > -kInf)) && ok;
        ok = CHECK(!none.has_solution && none.bound > -kInf) && ok;
        // The thread's split of an older point does not end: the answer's own does.
        ok = CHECK(holds(q, hangs)) && ok;
        if (arm.det) {
          ok = CHECK(hangs.objective == off.objective && hangs.stats.work == off.stats.work) && ok;
          for (const SolveResult* r : {&kept, &first, &none, &heard, &late}) {
            ok = CHECK(!r->has_solution && r->bound == off.bound) && ok;
            ok = CHECK(r->stats.work == lost.stats.work && r->stats.nodes == lost.stats.nodes) && ok;
          }
        } else {
          ok = CHECK(holds(q, kept) && holds(q, first) && holds(q, heard)) && ok;
          older += first.objective > kept.objective;
        }
        if (first.has_solution) {
          // From a start, which the thread splits as the first incumbent: a point no better than the start is an answer too.
          const SolveResult begun = run(q, arm, "2", "2", first.x);
          if (!CHECK(begun.status != Status::NodeLimit || (holds(q, begun) && begun.objective <= first.objective))) {
            ok = false;
            print("begun", begun);
          }
        }
      }
      if (!ok) {
        std::printf("  problem %d, %d threads, deterministic %d:\n", t, arm.threads, arm.det ? 1 : 0);
        for (const auto& [name, r] : all) print(name, *r);
      }
    }
  }
  std::printf("  %d solves stopped at the limit, %d answered with an older incumbent\n", stopped, older);
  CHECK(stopped >= 4 && older >= 1);
  // Level 1, from half of the time limit on; in both modes the limit makes the split point the answer.
  const MipProblem open = split_targets(rng);
  for (const bool det : {false, true}) {
    const Arm timed{2, det, -1, milp_test::kSanitized ? 4.0 : 1.0};
    const SolveResult lost = run(open, timed, "0", "1"), kept = run(open, timed, nullptr, "1");
    bool ok = CHECK(lost.status == Status::TimeLimit && !lost.has_solution && !(lost.bound > -kInf));
    ok = CHECK(kept.status == Status::TimeLimit && holds(open, kept)) && ok;
    if (!ok) print("lost", lost), print("kept", kept);
  }
}

// The end of the search (EarlySplit::finish, T-1117) while the thread splits an older point than the answer, which would take
// longer than the allowance (MILP_DEBUG_FOLD_SPLIT=4): the allowance is the answer's, and the older point only the fall-back.
TEST(int_fold_split_early_end) {
  const MipProblem q = assignment(6, 3);
  const Timer timer;
  IntFoldStats stats;
  const std::optional<IntFold> fold = IntFold::make(q, any_size(), &stats);
  REQUIRE(fold.has_value());
  const MipProblem& qf = fold->problem();
  // The sums of the point with so many items in each bin; at most 2, 3 and 5 fit, at 1, 2 and 3 each.
  const auto items_in = [&](const std::vector<int>& bins) {
    std::vector<double> x(static_cast<size_t>(q.num_cols()), 0.0);
    int item = 0;
    for (int b = 0; b < 3; ++b) {
      for (int k = 0; k < bins[static_cast<size_t>(b)]; ++k) x[static_cast<size_t>(3 * item++ + b)] = 1.0;
    }
    CHECK(q.max_violation(x) == 0.0);
    return fold->sums(x);
  };
  const std::vector<double> answer = items_in({2, 3, 1}), older = items_in({1, 1, 4});
  REQUIRE(qf.objective(answer) == 11.0 && qf.objective(older) == 15.0);
  int calls = 0;
  const EarlySplit::Split split = [&](const std::vector<double>& y, double limit, std::vector<double>& x) {
    ++calls;
    return fold->split(y, limit, x);
  };
  const EarlySplit::Split fails = [&](const std::vector<double>&, double, std::vector<double>&) { return ++calls, false; };
  const auto wait_for = [&](const auto& done) {
    for (const double t0 = timer.elapsed(); !done() && timer.elapsed() - t0 < 20.0;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return done();
  };
  for (const bool own_first : {false, true}) {
    {  // An older split that does not end: the answer's point all the same, and well within the 30 s.
      const milp_test::ScopedEnv hang("MILP_DEBUG_FOLD_SPLIT", "4");
      EarlySplit early(*fold, timer, 0.0, 1e6);
      early.offer(older);
      REQUIRE(wait_for([&] { return early.splitting() == qf.objective(older); }));
      early.offer(answer);
      const double t0 = timer.elapsed();
      calls = 0;
      const EarlySplit::Held& held = early.finish(answer, 30.0, 30.0, own_first, split);
      REQUIRE(calls == 1 && held.own && early.answers(answer) && held.value == qf.objective(answer));
      CHECK(q.max_violation(held.point()) <= 1e-9 && fold->sums(held.point()) == answer);
      CHECK(timer.elapsed() - t0 < 15.0);
    }
    {  // The answer's split fails too: the older one gets the fall-back's time and no more.
      const milp_test::ScopedEnv hang("MILP_DEBUG_FOLD_SPLIT", "4");
      EarlySplit early(*fold, timer, 0.0, 1e6);
      early.offer(older);
      REQUIRE(wait_for([&] { return early.splitting() == qf.objective(older); }));
      const double t0 = timer.elapsed();
      CHECK(early.finish(answer, 30.0, 0.2, own_first, fails).x.empty() && !early.answers(answer));
      CHECK(timer.elapsed() - t0 >= 0.2 && timer.elapsed() - t0 < 15.0);
    }
    {  // An older point held: the answer replaces it; if its split fails the older point stays, and is not the answer.
      const milp_test::ScopedEnv first("MILP_DEBUG_FOLD_SPLIT", "2");  // the thread takes no other point
      for (const bool works : {true, false}) {
        EarlySplit early(*fold, timer, 0.0, 1e6);
        const std::vector<double> x = [&] {
          std::vector<double> z;
          CHECK(fold->split(older, 30.0, z));
          return z;
        }();
        early.offer(older, &x);
        calls = 0;
        const EarlySplit::Held& held = early.finish(answer, 30.0, 30.0, own_first, works ? split : fails);
        REQUIRE(calls == 1 && held.own == works && early.answers(answer) == works && !held.x.empty());
        CHECK(held.value == qf.objective(works ? answer : older) && fold->sums(held.point()) == (works ? answer : older));
      }
    }
    {  // The thread has the answer's point: no other split, but in deterministic mode, whose own point it is then.
      EarlySplit early(*fold, timer, 0.0, 1e6);
      std::vector<double> x;
      CHECK(fold->split(answer, 30.0, x));
      early.offer(answer, &x);
      calls = 0;
      const EarlySplit::Held& held = early.finish(answer, 30.0, 30.0, own_first, split);
      CHECK(calls == (own_first ? 1 : 0) && held.own == own_first && early.answers(answer));
    }
  }
}

// A larger one, with a listener and a start: the points come in the model's columns.
TEST(int_fold_listener_and_start) {
  const milp_test::ScopedEnv merge("MILP_MERGE_ITEMS", "0");  // it would take these items in presolve (T-0962)
  std::vector<Col> cols;
  std::vector<Row> rows;
  const int items = 24, bins = 5;
  for (int i = 0; i < items; ++i) {
    for (int b = 0; b < bins; ++b) cols.push_back({static_cast<double>(1 + (i / 8 * 5 + b * 7) % 11), 0, 1});
  }
  for (int i = 0; i < items; ++i) {
    Row r{1, 1, {}};
    for (int b = 0; b < bins; ++b) r.terms[bins * i + b] = 1;
    rows.push_back(r);
  }
  for (int b = 0; b < bins; ++b) {
    Row r{-kInf, 61.0 + b, {}};
    for (int i = 0; i < items; ++i) r.terms[bins * i + b] = 7 + 4 * (i / 8);
    rows.push_back(r);
  }
  const MipProblem q = problem(cols, rows);
  const SolveResult off = solve_with(q, "0");
  REQUIRE(off.status == Status::Optimal);
  milp_test::ScopedEnv env("MILP_FOLD_INT", nullptr);  // not set: 1
  const Model m = model_of(q);
  SolverParams params;
  params.time_limit = 60;
  params.mem_limit_mb = milp_test::kTestMemLimitMb;
  params.verbosity = 0;
  params.threads = 1;
  params.mip_rel_gap = 0.0;
  params.deterministic = true;
  const IntFoldCounts before = int_fold_counts();
  const SolveResult quiet = solve(m, params);
  int calls = 0;
  bool hold = true;
  params.on_incumbent = [&](const std::vector<double>& x, double, double) {
    ++calls;
    hold = hold && static_cast<Index>(x.size()) == m.num_cols() && m.violation(x).max() <= 1e-6;
    return false;
  };
  const SolveResult heard = solve(m, params);
  const IntFoldCounts after = int_fold_counts();
  CHECK(after.folds == before.folds + 2);
  CHECK(after.failures == before.failures);
  CHECK(quiet.status == Status::Optimal && heard.status == Status::Optimal);
  CHECK_NEAR(quiet.objective, off.objective, 1e-6);
  CHECK_NEAR(heard.objective, off.objective, 1e-6);
  CHECK(calls > 0 && hold);
  // Deterministic: a listener changes no count.
  CHECK(quiet.stats.work == heard.stats.work);
  params.on_incumbent = nullptr;
  const SolveResult started = solve(m, params, off.x);
  CHECK(started.status == Status::Optimal);
  CHECK_NEAR(started.objective, off.objective, 1e-6);
  // A solution offered from outside goes the way of a start (not in deterministic mode).
  OfferedSolution offered;
  offered.key = off.objective, offered.x = off.x;
  SolverParams beside = params;
  beside.deterministic = false;
  beside.trace_incumbents = true;
  beside.offered = &offered;
  const long long folds = int_fold_counts().folds;
  const SolveResult given = solve(m, beside);
  CHECK(int_fold_counts().folds == folds + 1);
  REQUIRE(!given.incumbent_trace.empty());
  CHECK_EQ(given.incumbent_trace.front().source, std::string("offered"));
  // MILP_INC_ORIG=1 splits each incumbent to check it, with MILP_INC_ORIG_FOLD_LAZY=1 (T-1096, the default) the answer
  // alone, and the work is that of MILP_INC_ORIG=0. (test_inc_orig.cpp has a model that the split point misses.)
  const auto checked = [&](const char* check, const char* lazy, long long* splits) {
    const milp_test::ScopedEnv inc("MILP_INC_ORIG", check), only("MILP_INC_ORIG_FOLD_LAZY", lazy);
    const long long first = int_fold_counts().splits;
    const SolveResult r = solve(m, params);
    *splits = int_fold_counts().splits - first;
    return r;
  };
  long long none_splits = 0, lazy_splits = 0, each_splits = 0;
  const SolveResult none = checked("0", nullptr, &none_splits), lazy = checked("1", nullptr, &lazy_splits);
  const SolveResult each = checked("1", "0", &each_splits);
  for (const SolveResult* r : {&none, &lazy, &each}) {
    CHECK(r->status == Status::Optimal);
    CHECK_NEAR(r->objective, off.objective, 1e-6);
    CHECK(r->stats.nodes == none.stats.nodes);
  }
  CHECK(lazy.stats.work == none.stats.work);
  CHECK(each.stats.work > none.stats.work);
  CHECK(lazy_splits == none_splits && each_splits > none_splits);
}
