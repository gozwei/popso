// MILP_SCHED_PRED (src/milp/presolve/schedule_pred.hpp): the rows s_i - sum p_j b_ji >= t of a set of jobs of which no
// two overlap. The models here are written as a list of rows (Draft); the oracle reads that list, not the recogniser's
// result: it goes through the values of the binaries (or the orders of the jobs), finds the earliest starts for each,
// and checks every generated row at these points, and at later ones, in integer arithmetic.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/io/mps_reader.hpp"
#include "milp/presolve/schedule_pred.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

struct Col {
  std::string name;
  double cost, lb, ub;
  VarType type;
};

struct Row {
  double lo, hi;
  std::vector<std::pair<int, double>> a;
};

// n jobs. start[i] is job i's column; binary[i * n + j] is 0 only if i starts after j is done, -1 without one; its row
// and the pair's equation are dis and eq at the same place (rows' numbers, -1: none).
struct Draft {
  std::vector<Col> col;
  std::vector<Row> row;
  int n = 0;
  std::vector<int> start, p, binary, dis, eq;
  bool maximize = false;

  int add_col(std::string name, double cost, double lb, double ub, VarType t) {
    col.push_back({std::move(name), cost, lb, ub, t});
    return static_cast<int>(col.size()) - 1;
  }
  int add_row(double lo, double hi, std::vector<std::pair<int, double>> a) {
    row.push_back({lo, hi, std::move(a)});
    return static_cast<int>(row.size()) - 1;
  }
  int at(int i, int j) const { return i * n + j; }
};

struct Job {
  int r, p;
  double ub = kInf;
  int cost = 1;
};

// Jobs of which those with the same machine do not overlap. big(i, j): M of the row of i after j.
Draft jobs_model(const std::vector<Job>& jobs, const std::vector<int>& machine, const std::function<int(int, int)>& big) {
  Draft d;
  const int n = d.n = static_cast<int>(jobs.size());
  d.binary.assign(static_cast<size_t>(n * n), -1);
  d.dis = d.eq = d.binary;
  for (int i = 0; i < n; ++i) {
    d.start.push_back(d.add_col("s" + std::to_string(i), jobs[i].cost, jobs[i].r, jobs[i].ub, VarType::Integer));
    d.p.push_back(jobs[i].p);
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (i == j || machine[i] != machine[j]) continue;
      d.binary[d.at(i, j)] = d.add_col("b" + std::to_string(i) + "_" + std::to_string(j), 0, 0, 1, VarType::Binary);
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const int b = d.binary[d.at(i, j)];
      if (b < 0) continue;
      d.dis[d.at(i, j)] = d.add_row(jobs[j].p, kInf, {{d.start[i], 1}, {d.start[j], -1}, {b, big(i, j)}});
      if (i < j) d.eq[d.at(i, j)] = d.eq[d.at(j, i)] = d.add_row(1, 1, {{b, 1}, {d.binary[d.at(j, i)], 1}});
    }
  }
  return d;
}

Draft one_machine(const std::vector<Job>& jobs, int big = 1000) {
  return jobs_model(jobs, std::vector<int>(jobs.size(), 0), [big](int, int) { return big; });
}

// The model, with rows, columns and entries shuffled and rows negated at random with an rng. where: the model's column
// of each of the draft's.
Model build(const Draft& d, std::vector<int>* where = nullptr, std::mt19937* rng = nullptr) {
  std::vector<int> cols(d.col.size()), rows(d.row.size());
  std::iota(cols.begin(), cols.end(), 0);
  std::iota(rows.begin(), rows.end(), 0);
  if (rng) {
    std::shuffle(cols.begin(), cols.end(), *rng);
    std::shuffle(rows.begin(), rows.end(), *rng);
  }
  ModelBuilder b;
  std::vector<int> to(d.col.size());
  const double sense = d.maximize ? -1.0 : 1.0;
  for (const int c : cols) {
    const Col& q = d.col[c];
    to[c] = static_cast<int>(b.add_col(rng ? "x" + std::to_string(b.model().num_cols()) : q.name, sense * q.cost, q.lb, q.ub, q.type));
  }
  for (const int r : rows) {
    const Row& q = d.row[r];
    const double s = rng && (*rng)() % 2 ? -1.0 : 1.0;
    const Index i = b.add_row("r" + std::to_string(r), s > 0 ? q.lo : -q.hi, s > 0 ? q.hi : -q.lo);
    for (const auto& [c, v] : q.a) b.add_coef(i, to[c], s * v);
  }
  if (d.maximize) b.model().sense = ObjSense::Maximize;
  if (where) *where = to;
  return b.build();
}

using Point = std::vector<long long>;

long long whole(double v) {
  REQUIRE(std::abs(v) < 1e15 && v == std::floor(v));
  return static_cast<long long>(v);
}

// The oracle. Its models: 0/1 columns, and others of which a row has at most one with a positive and one with a negative
// coefficient, both units (per finite side). Binary values given, such rows say x_i >= x_j + w, x_i >= w or x_j <= w, so
// the feasible points have a least one, which the repeated use of the first two finds.
struct Oracle {
  const Draft& d;
  std::vector<int> bins;  // the 0/1 columns
  struct Ge {             // sum a x >= c
    long long c;
    std::vector<std::pair<int, long long>> bin;
    int plus = -1, minus = -1;
  };
  std::vector<Ge> ge;
  std::vector<char> is_bin;

  explicit Oracle(const Draft& draft) : d(draft), is_bin(draft.col.size(), 0) {
    for (size_t c = 0; c < d.col.size(); ++c) {
      is_bin[c] = d.col[c].type == VarType::Binary;
      if (is_bin[c]) bins.push_back(static_cast<int>(c));
    }
    for (const Row& r : d.row) {
      for (const int side : {1, -1}) {
        const double v = side > 0 ? r.lo : -r.hi;
        if (std::isinf(v)) continue;
        Ge g{whole(v), {}};
        for (const auto& [c, a] : r.a) {
          const long long w = side * whole(a);
          if (w == 0) continue;
          if (is_bin[c]) g.bin.emplace_back(c, w);
          else if (w == 1 && g.plus < 0) g.plus = c;
          else if (w == -1 && g.minus < 0) g.minus = c;
          else REQUIRE(false);
        }
        ge.push_back(g);
      }
    }
  }

  // The least point with x's binaries and every other column at least `from`; false: none.
  bool least(Point& x, const Point& from) const {
    for (size_t c = 0; c < d.col.size(); ++c) {
      if (!is_bin[c]) x[c] = std::max(from[c], whole(d.col[c].lb));
      else if (static_cast<double>(x[c]) < d.col[c].lb || static_cast<double>(x[c]) > d.col[c].ub) return false;
    }
    for (size_t round = 0;; ++round) {
      bool moved = false;
      for (const Ge& g : ge) {
        if (g.plus < 0) continue;
        long long need = g.c + (g.minus >= 0 ? x[g.minus] : 0);
        for (const auto& [c, w] : g.bin) need -= w * x[c];
        if (need > x[g.plus]) x[g.plus] = need, moved = true;
      }
      if (!moved) break;
      if (round > d.col.size()) return false;  // a cycle of jobs, each after the one before
    }
    return holds(x);
  }

  bool holds(const Point& x) const {
    for (size_t c = 0; c < d.col.size(); ++c) {
      if (static_cast<double>(x[c]) < d.col[c].lb || static_cast<double>(x[c]) > d.col[c].ub) return false;
    }
    return std::all_of(ge.begin(), ge.end(), [&](const Ge& g) {
      long long s = (g.plus >= 0 ? x[g.plus] : 0) - (g.minus >= 0 ? x[g.minus] : 0);
      for (const auto& [c, w] : g.bin) s += w * x[c];
      return s >= g.c;
    });
  }

  // visit(x) for the binaries' values of every feasible point, at the least such point. By all values of the binaries,
  // or (orders) by the orders of the jobs; other binaries than the pairs' then stay at 0.
  void each(bool orders, const std::function<void(Point&)>& visit) const {
    Point x(d.col.size(), 0);
    const Point from(d.col.size(), -1000000000LL);
    if (!orders) {
      REQUIRE(bins.size() <= 16);
      for (unsigned mask = 0; mask < 1u << bins.size(); ++mask) {
        for (size_t k = 0; k < bins.size(); ++k) x[bins[k]] = mask >> k & 1;
        // Rows of binaries only, before the starts.
        const bool ok = std::all_of(ge.begin(), ge.end(), [&](const Ge& g) {
          if (g.plus >= 0 || g.minus >= 0) return true;
          long long s = 0;
          for (const auto& [c, w] : g.bin) s += w * x[c];
          return s >= g.c;
        });
        if (ok && least(x, from)) visit(x);
      }
      return;
    }
    std::vector<int> order(static_cast<size_t>(d.n));
    std::iota(order.begin(), order.end(), 0);
    do {
      for (int a = 0; a < d.n; ++a) {
        for (int b = a + 1; b < d.n; ++b) {
          const int i = order[a], j = order[b];  // i before j
          if (d.binary[d.at(i, j)] >= 0) x[d.binary[d.at(i, j)]] = 1;
          if (d.binary[d.at(j, i)] >= 0) x[d.binary[d.at(j, i)]] = 0;
        }
      }
      if (least(x, from)) visit(x);
    } while (std::next_permutation(order.begin(), order.end()));
  }

  // The least cost (no column but a 0/1 one has a negative one), none without a feasible point.
  std::optional<long long> optimum(bool orders) const {
    std::optional<long long> best;
    each(orders, [&](Point& x) {
      long long v = 0;
      for (size_t c = 0; c < x.size(); ++c) v += whole(d.col[c].cost) * x[c];
      if (!best || v < *best) best = v;
    });
    return best;
  }
};

// Points of the draft that a row cuts off, among the least points and, for each, `later` points with some starts moved
// up. points: how many were looked at.
long long cut_off(const Draft& d, const std::vector<SchedPredRow>& rows, const std::vector<int>& where, bool orders,
                  std::mt19937& rng, long long* points = nullptr, int later = 2) {
  const Oracle o(d);
  std::vector<int> back(where.size());
  for (size_t c = 0; c < where.size(); ++c) back[where[c]] = static_cast<int>(c);
  long long cut = 0;
  auto look = [&](const Point& x) {
    if (points) ++*points;
    bool bad = false;
    for (const SchedPredRow& r : rows) {
      long long s = -r.side;
      for (const auto& [c, v] : r.coef) s += v * x[back[c]];
      bad = bad || s < 0;
    }
    cut += bad;
  };
  o.each(orders, [&](Point& x) {
    look(x);
    for (int k = 0; k < later; ++k) {
      Point from = x, y = x;
      for (const int s : d.start) {
        if (rng() % 2) from[s] += static_cast<long long>(rng() % 7);
      }
      if (o.least(y, from)) look(y);
    }
  });
  return cut;
}

// The rows that the definition gives, from the jobs themselves, in the model's columns.
using RowKey = std::pair<long long, std::vector<std::pair<Index, long long>>>;
std::set<RowKey> expected_rows(const Draft& d, const std::vector<int>& machine, const std::vector<int>& where, int mode) {
  std::set<RowKey> out;
  for (int i = 0; i < d.n; ++i) {
    const auto release = [&](int j) { return whole(d.col[d.start[j]].lb); };
    long long first = release(i);
    for (int k = 0; k < d.n; ++k) {
      if (machine[k] == machine[i]) first = std::min(first, release(k));
    }
    if (std::count(machine.begin(), machine.end(), machine[i]) < 3) continue;
    for (int k = 0; k < d.n; ++k) {
      const long long t = release(k);
      if (machine[k] != machine[i] || t > release(i) || (mode == 1 && t != first)) continue;
      RowKey r{t, {}};
      for (int j = 0; j < d.n; ++j) {
        if (j != i && machine[j] == machine[i] && release(j) >= t) r.second.emplace_back(where[d.binary[d.at(j, i)]], -d.p[j]);
      }
      if (r.second.empty()) continue;
      r.second.emplace_back(where[d.start[i]], 1);
      std::sort(r.second.begin(), r.second.end());
      out.insert(r);
    }
  }
  return out;
}

std::set<RowKey> keys(const SchedPredResult& r) {
  std::set<RowKey> out;
  for (const SchedPredRow& s : r.rows) out.insert({s.side, s.coef});
  return out;
}

SchedPredResult find(const Model& m, int mode = 2, SchedPredBreak broken = SchedPredBreak::None) {
  SchedPredOptions o;
  o.mode = mode;
  o.broken = broken;
  return find_schedule_rows(m, o);
}

Index skipped(const SchedPredResult& r, SchedPredSkip s) { return r.skipped[static_cast<size_t>(s)]; }

SolverParams exact_params() {
  SolverParams p;
  p.verbosity = 0;
  p.threads = 1;
  p.deterministic = true;
  p.mip_rel_gap = 1e-9;
  p.time_limit = 120;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// Three jobs released at 0, of duration 2, A and B before C, and A and B free to overlap.
Draft star() {
  Draft d = one_machine({{0, 2}, {0, 2}, {0, 2}});
  for (const int at : {d.at(0, 1), d.at(1, 0)}) d.row[d.dis[at]] = {-kInf, kInf, {{d.binary[at], 1}}};
  d.col[d.binary[d.at(2, 0)]].ub = d.col[d.binary[d.at(2, 1)]].ub = 0;  // C after A, C after B
  return d;
}

std::vector<Job> four_jobs() { return {{4, 5}, {0, 3}, {7, 2}, {-3, 4}}; }

int fuzz_int(const char* name, int def) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : def;
}

}  // namespace

TEST(schedule_pred_rows_of_one_machine) {
  // By hand: releases 0, 2, 2 and durations 3, 4, 5.
  const Draft d = one_machine({{0, 3}, {2, 4}, {2, 5}});
  std::vector<int> w;
  const Model m = build(d, &w);
  const SchedPredResult r = find(m);
  REQUIRE(r.components.size() == 1);
  CHECK(r.found == 1 && r.disjunctions == 6 && r.equations == 3 && r.duplicates == 0 && !r.stopped);
  const SchedPredComponent& c = r.components[0];
  CHECK(c.start == (std::vector<Index>{0, 1, 2}));
  CHECK(c.release == (std::vector<long long>{0, 2, 2}));
  CHECK(c.duration == (std::vector<long long>{3, 4, 5}));
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const int at = d.at(i, j);
      CHECK(c.binary[at] == d.binary[at] && c.row[at] == d.dis[at] && c.equation[at] == d.eq[at]);
    }
  }
  auto b = [&](int i, int j) { return static_cast<Index>(d.binary[d.at(i, j)]); };
  // s0 >= 4 b10 + 5 b20; s1 >= 3 b01 + 5 b21, s1 >= 2 + 5 b21; s2 >= 3 b02 + 4 b12, s2 >= 2 + 4 b12.
  REQUIRE(r.rows.size() == 5);
  const std::vector<SchedPredRow> want{{0, 0, 0, {{0, 1}, {b(1, 0), -4}, {b(2, 0), -5}}},
                                       {0, 1, 0, {{1, 1}, {b(0, 1), -3}, {b(2, 1), -5}}},
                                       {0, 1, 2, {{1, 1}, {b(2, 1), -5}}},
                                       {0, 2, 0, {{2, 1}, {b(0, 2), -3}, {b(1, 2), -4}}},
                                       {0, 2, 2, {{2, 1}, {b(1, 2), -4}}}};
  for (size_t k = 0; k < 5; ++k) {
    CHECK(r.rows[k].start == want[k].start && r.rows[k].side == want[k].side && r.rows[k].coef == want[k].coef);
  }
  CHECK(r.nnz == 13);
  const SchedPredResult one = find(m, 1);
  CHECK(one.rows.size() == 3);
  CHECK(std::all_of(one.rows.begin(), one.rows.end(), [](const SchedPredRow& s) { return s.side == 0; }));
  // The slack at a point: s = (0, 3, 7) with the order 0, 1, 2.
  std::vector<double> x(static_cast<size_t>(m.num_cols()), 0.0);
  x[1] = 3, x[2] = 7, x[b(0, 1)] = x[b(0, 2)] = x[b(1, 2)] = 1;
  for (const SchedPredRow& s : r.rows) CHECK(schedule_row_slack(s, x) >= 0);
  x[2] = 6;
  CHECK(schedule_row_slack(r.rows[3], x) == -1);
}

TEST(schedule_pred_random_rows_hold_at_every_schedule) {
  // Orders of 3 to 7 jobs, and all values of the binaries up to 4 jobs: no point is cut off, and the rows are exactly
  // the definition's. Shuffled and negated rows, renamed columns, repeated rows, M that bind, deadlines, fixed starts,
  // orders given for some pairs, negative and equal releases, side rows, idle time.
  std::mt19937 rng(static_cast<unsigned>(fuzz_int("MILP_FUZZ_SEED", 7300)));
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  const int iters = std::min(fuzz_int("MILP_FUZZ_ITERS", milp_test::sanitized_count(240, 4)), 3000);
  long long points = 0, rows = 0, with_points = 0;
  for (int it = 0; it < iters; ++it) {
    const int n = it % 40 == 0 ? 7 : it % 20 == 1 ? 6 : uni(3, 5);
    std::vector<Job> jobs;
    const int spread = uni(0, 12), low = uni(-6, 4);
    for (int i = 0; i < n; ++i) {
      jobs.push_back({low + uni(0, spread), uni(1, 9)});
      if (uni(0, 5) == 0) jobs.back().ub = jobs.back().r + uni(0, 30);
    }
    Draft d = jobs_model(jobs, std::vector<int>(static_cast<size_t>(n), 0), [&](int, int j) {
      return uni(0, 7) == 0 ? jobs[j].p + uni(0, 25) : uni(60, 5000);
    });
    for (int k = uni(0, 3); k > 0; --k) {  // a repeated row, an order, or a row that does not matter to the structure
      const int i = uni(0, n - 1), j = (i + uni(1, n - 1)) % n, kind = uni(0, 3);
      if (kind == 0) d.row.push_back(d.row[d.eq[d.at(i, j)]]);
      if (kind == 1) d.row.push_back(d.row[d.dis[d.at(i, j)]]);
      if (kind == 2) d.col[d.binary[d.at(i, j)]].lb = uni(0, 1), d.col[d.binary[d.at(i, j)]].ub = 1;
      if (kind == 3) d.add_row(uni(-9, 5), kInf, {{d.start[i], 1}, {d.start[j], -1}});
    }
    std::vector<int> w;
    const Model m = build(d, &w, &rng);
    for (const int mode : {1, 2}) {
      const SchedPredResult r = find(m, mode);
      CHECK(r.components.size() == 1);
      if (!CHECK(keys(r) == expected_rows(d, std::vector<int>(static_cast<size_t>(n), 0), w, mode))) {
        std::fprintf(stderr, "  case %d mode %d: other rows than the definition's\n", it, mode);
      }
      CHECK(keys(r).size() == r.rows.size());  // no two alike
      rows += static_cast<long long>(r.rows.size());
      const long long before = points;
      if (!CHECK(cut_off(d, r.rows, w, true, rng, &points, n > 5 ? 0 : 2) == 0) ||
          (n <= 4 && !CHECK(cut_off(d, r.rows, w, false, rng, &points) == 0))) {
        std::fprintf(stderr, "  case %d mode %d (%d jobs): a row cuts off a schedule\n", it, mode, n);
      }
      with_points += points > before;
      if (n <= 4) CHECK(Oracle(d).optimum(true) == Oracle(d).optimum(false));
    }
  }
  std::printf("  %lld rows, %lld points, %lld of %d cases and modes with a schedule\n", rows, points, with_points, 2 * iters);
  CHECK(with_points > iters);
}

TEST(schedule_pred_broken_steps_cut_off_schedules) {
  // The oracle finds each step of the proof left out (MILP_DEBUG_SCHED_PRED_BREAK), and nothing with none left out.
  std::mt19937 rng(11);
  Draft conflicting = one_machine(four_jobs());  // job 1 is 3 long, but 9 for job 0
  conflicting.row[conflicting.dis[conflicting.at(0, 1)]].lo = 9;
  Draft untied = one_machine({{0, 2}, {0, 2}, {0, 2}});
  for (Row& r : untied.row) {
    if (r.lo == 1 && r.hi == 1) r.hi = 2;  // both may be 1: the two jobs overlap
  }
  const std::vector<std::pair<SchedPredBreak, Draft>> cases{{SchedPredBreak::Reversed, one_machine(four_jobs())},
                                                            {SchedPredBreak::Star, star()},
                                                            {SchedPredBreak::Release, one_machine(four_jobs())},
                                                            {SchedPredBreak::Duration, conflicting},
                                                            {SchedPredBreak::Complement, untied}};
  for (const auto& [broken, d] : cases) {
    std::vector<int> w;
    const Model m = build(d, &w);
    const SchedPredResult bad = find(m, 2, broken), good = find(m);
    if (!CHECK(!bad.rows.empty() && cut_off(d, bad.rows, w, false, rng) > 0)) {
      std::fprintf(stderr, "  step %d left out: nothing found\n", static_cast<int>(broken));
    }
    CHECK(cut_off(d, good.rows, w, false, rng) == 0);
  }
}

TEST(schedule_pred_a_star_has_no_rows) {
  const Draft d = star();
  std::vector<int> w;
  const Model m = build(d, &w);
  CHECK(find(m).rows.empty());  // too few rows of the form to look any further
  // Beside a complete set, in one model, the star is looked at and left alone.
  Draft both = jobs_model({{0, 2}, {0, 2}, {0, 2}, {0, 1}, {1, 2}, {2, 3}}, {0, 0, 0, 1, 1, 1}, [](int, int) { return 1000; });
  for (const int at : {both.at(0, 1), both.at(1, 0)}) both.row[both.dis[at]] = {-kInf, kInf, {{both.binary[at], 1}}};
  const SchedPredResult r = find(build(both));
  CHECK(r.found == 2 && r.components.size() == 1 && skipped(r, SchedPredSkip::Missing) == 1);
  CHECK(std::all_of(r.rows.begin(), r.rows.end(), [](const SchedPredRow& s) { return s.start >= 3; }));
  // A = B = 0, C = 2 is a schedule; the sum over A and B would ask for C >= 4.
  CHECK(Oracle(d).optimum(false) == 2);
  for (const char* mode : {"0", "1", "2"}) {
    const milp_test::ScopedEnv env("MILP_SCHED_PRED", mode);
    const SolveResult s = solve(m, exact_params());
    CHECK(s.status == Status::Optimal);
    CHECK_NEAR(s.objective, 2.0, 1e-9);
  }
}

TEST(schedule_pred_mutations_are_left_alone) {
  // One change to a complete model of three jobs each: no row, for the reason given.
  struct Case {
    const char* what;
    SchedPredSkip why;
    std::function<void(Draft&)> change;
  };
  const int at = 1;  // the pair (0, 1): job 0 after job 1
  auto dis = [at](Draft& d) -> Row& { return d.row[d.dis[at]]; };
  auto eq = [at](Draft& d) -> Row& { return d.row[d.eq[at]]; };
  const std::vector<Case> cases{
      {"no equation", SchedPredSkip::Complement, [&](Draft& d) { eq(d).lo = -kInf, eq(d).hi = kInf; }},
      {"an equation that is <=", SchedPredSkip::Complement, [&](Draft& d) { eq(d).lo = -kInf; }},
      {"an equation of 2", SchedPredSkip::Complement, [&](Draft& d) { eq(d).lo = eq(d).hi = 2; }},
      {"an equation with a 2", SchedPredSkip::Complement, [&](Draft& d) { eq(d).a[0].second = 2; }},
      {"b - b' = 1", SchedPredSkip::Complement, [&](Draft& d) { eq(d).a[0].second = -1; }},
      {"an equation of three", SchedPredSkip::Complement, [&](Draft& d) { eq(d).a.emplace_back(d.binary[2], 1); }},
      {"another equation", SchedPredSkip::Complement,
       [&](Draft& d) { d.add_row(1, 1, {{d.binary[at], 1}, {d.add_col("z", 0, 0, 1, VarType::Binary), 1}}); }},
      {"equations across two pairs", SchedPredSkip::Complement,
       [&](Draft& d) { std::swap(eq(d).a[0].first, d.row[d.eq[2]].a[0].first); }},
      {"a sign of the starts", SchedPredSkip::Missing, [&](Draft& d) { dis(d).a[0].second = -1; }},
      {"the other direction", SchedPredSkip::Conflict, [&](Draft& d) { dis(d).a[0].second = -1, dis(d).a[1].second = 1; }},
      {"a negative M", SchedPredSkip::Missing, [&](Draft& d) { dis(d).a[2].second = -1000; }},
      {"M of 1000.5", SchedPredSkip::Missing, [&](Draft& d) { dis(d).a[2].second = 1000.5; }},
      {"M too large", SchedPredSkip::Missing, [&](Draft& d) { dis(d).a[2].second = 1e6 + 1; }},
      {"M not a number's size", SchedPredSkip::Missing, [&](Draft& d) { dis(d).a[2].second = 1e300; }},
      {"another term", SchedPredSkip::Missing, [&](Draft& d) { dis(d).a.emplace_back(d.start[2], 1); }},
      {"a coefficient off by an ulp", SchedPredSkip::Missing, [&](Draft& d) { dis(d).a[0].second = std::nextafter(1.0, 2.0); }},
      {"a fractional duration", SchedPredSkip::Missing, [&](Draft& d) { dis(d).lo = 2.5; }},
      {"a duration of 0", SchedPredSkip::Missing, [&](Draft& d) { dis(d).lo = 0; }},
      {"a ranged row", SchedPredSkip::Missing, [&](Draft& d) { dis(d).hi = 2000; }},
      {"another duration", SchedPredSkip::Duration, [&](Draft& d) { dis(d).lo += 1; }},
      {"the pair again with another M", SchedPredSkip::Conflict,
       [&](Draft& d) { d.row.push_back(dis(d)), d.row.back().a[2].second = 999; }},
      {"the pair again with another binary", SchedPredSkip::Conflict,
       [&](Draft& d) { d.row.push_back(dis(d)), d.row.back().a[2].first = d.add_col("z", 0, 0, 1, VarType::Binary); }},
      {"a binary of another pair", SchedPredSkip::Reused, [&](Draft& d) { dis(d).a[2].first = d.binary[2]; }},
      {"a binary that may be 2", SchedPredSkip::Missing,
       [&](Draft& d) { d.col[d.binary[at]].type = VarType::Integer, d.col[d.binary[at]].ub = 2; }},
      {"a continuous binary", SchedPredSkip::Missing, [&](Draft& d) { d.col[d.binary[at]].type = VarType::Continuous; }},
      {"a continuous start", SchedPredSkip::Small, [&](Draft& d) { d.col[d.start[0]].type = VarType::Continuous; }},
      {"a semi-integer start", SchedPredSkip::Small, [&](Draft& d) { d.col[d.start[0]].type = VarType::SemiInteger; }},
      {"no release", SchedPredSkip::Release, [&](Draft& d) { d.col[d.start[0]].lb = -kInf; }},
      {"a fractional release", SchedPredSkip::Release, [&](Draft& d) { d.col[d.start[0]].lb = 0.5; }},
      {"a release too large", SchedPredSkip::Release, [&](Draft& d) { d.col[d.start[0]].lb = 1e6 + 1; }},
  };
  const std::vector<Job> jobs{{1, 2}, {0, 3}, {2, 4}};
  CHECK(find(build(one_machine(jobs))).rows.size() == 5);
  std::mt19937 rng(5);
  for (const Case& c : cases) {
    Draft d = one_machine(jobs);
    c.change(d);
    for (std::mt19937* shuffle : {static_cast<std::mt19937*>(nullptr), &rng}) {
      const SchedPredResult r = find(build(d, nullptr, shuffle));
      const bool ok = r.rows.empty() && r.components.empty() && skipped(r, c.why) == 1;
      // Too few rows of a form left for a set of three: not looked at any further.
      const bool early = r.rows.empty() && r.found == 0 && (r.equations < 3 || r.disjunctions < 6);
      if (!CHECK(ok || early)) std::fprintf(stderr, "  %s: %zu rows\n", c.what, r.rows.size());
    }
    // With a second, complete machine beside it there are enough of them, and that machine has its rows.
    Draft two = jobs_model({{1, 2}, {0, 3}, {2, 4}, {0, 1}, {1, 1}, {2, 1}, {3, 1}}, {0, 0, 0, 1, 1, 1, 1},
                           [](int, int) { return 1000; });
    c.change(two);
    const SchedPredResult r = find(build(two, nullptr, &rng));
    if (!CHECK(r.components.size() == 1 && skipped(r, c.why) == 1)) {
      std::fprintf(stderr, "  %s beside a complete set: %zu accepted of %d\n", c.what, r.components.size(), r.found);
      for (int k = 0; k < kSchedPredSkips; ++k) {
        if (r.skipped[k]) std::fprintf(stderr, "    %s\n", sched_pred_skip_name(static_cast<SchedPredSkip>(k)));
      }
    }
  }
}

TEST(schedule_pred_the_rest_of_a_set_may_still_be_one) {
  // A continuous start takes its job out; the other three are a complete set, whose rows hold.
  Draft d = one_machine(four_jobs());
  d.col[d.start[2]].type = VarType::Continuous;
  std::vector<int> w;
  const SchedPredResult r = find(build(d, &w));
  REQUIRE(r.components.size() == 1);
  CHECK(r.components[0].jobs() == 3);
  std::mt19937 rng(3);
  long long points = 0;
  CHECK(cut_off(d, r.rows, w, false, rng, &points) == 0);
  CHECK(points > 24);
}

TEST(schedule_pred_sizes_limits_and_other_models) {
  auto machine = [](int n) {
    std::vector<Job> jobs;
    for (int i = 0; i < n; ++i) jobs.push_back({i, 1 + i % 3});
    return build(one_machine(jobs));
  };
  CHECK(skipped(find(machine(2)), SchedPredSkip::Small) + (find(machine(2)).found == 0) == 1);
  const SchedPredResult most = find(machine(32));
  CHECK(most.components.size() == 1);
  CHECK(most.rows.size() == 32 * 33 / 2 - 1);  // all t <= r_i but the last job's own
  CHECK(skipped(find(machine(33)), SchedPredSkip::Large) == 1);
  const Model m = machine(5);
  SchedPredOptions o;
  o.max_nnz = find(m).nnz;
  CHECK(find_schedule_rows(m, o).components.size() == 1);
  --o.max_nnz;
  CHECK(skipped(find_schedule_rows(m, o), SchedPredSkip::Cap) == 1);
  CHECK(find_schedule_rows(m, o).rows.empty());
  // A limit, at any question: nothing.
  for (int after = 0; after < 2; ++after) {
    SchedPredOptions s;
    int asked = 0;
    s.stop = [&](long long) { return asked++ >= after; };
    const SchedPredResult r = find_schedule_rows(m, s);
    CHECK(asked > after ? r.stopped && r.rows.empty() : !r.stopped);
  }
  // Two sets, and a disjunction between them that makes them one incomplete set.
  Draft two = jobs_model({{0, 2}, {1, 3}, {2, 1}, {5, 2}, {0, 4}, {3, 3}, {4, 1}}, {0, 0, 0, 1, 1, 1, 1},
                         [](int, int) { return 500; });
  const SchedPredResult r = find(build(two));
  CHECK(r.components.size() == 2 && r.found == 2);
  CHECK(std::is_sorted(r.rows.begin(), r.rows.end(), [](const auto& a, const auto& b) { return a.component < b.component; }));
  two.add_row(2, kInf, {{two.start[3], 1}, {two.start[0], -1}, {two.add_col("z", 0, 0, 1, VarType::Binary), 500}});
  CHECK(find(build(two)).rows.empty());
  CHECK(skipped(find(build(two)), SchedPredSkip::Missing) == 1);
  // s_i - s_j + b >= 1 with 0/1 starts and M = 1: two columns could be the binary.
  Draft unit;
  std::vector<int> c;
  for (int k = 0; k < 9; ++k) c.push_back(unit.add_col("c" + std::to_string(k), 1, 0, 1, VarType::Binary));
  for (int k = 0; k < 7; ++k) unit.add_row(1, kInf, {{c[k], 1}, {c[k + 1], -1}, {c[k + 2], 1}});
  for (int k = 0; k < 4; ++k) unit.add_row(1, 1, {{c[k], 1}, {c[k + 4], 1}});
  const SchedPredResult u = find(build(unit));
  CHECK(u.disjunctions == 0 && u.equations == 4 && u.rows.empty());
  // Nothing in a model without rows or columns.
  CHECK(find(Model{}).rows.empty());
}

TEST(schedule_pred_rows_join_the_matrix) {
  std::mt19937 rng(9);
  for (int it = 0; it < 20; ++it) {
    Draft d = one_machine(four_jobs());
    const Model m = build(d, nullptr, &rng);
    MipProblem p;
    REQUIRE(MipProblem::from_model(m, &p));
    const SchedPredResult r = find(m);
    const MipProblem q = with_schedule_rows(p, r.rows);
    const Index m0 = p.num_rows(), extra = static_cast<Index>(r.rows.size());
    REQUIRE(q.num_rows() == m0 + extra && static_cast<Index>(q.row_ub.size()) == m0 + extra);
    CHECK(q.A.num_minor == m0 + extra && q.A.num_major == p.A.num_major && q.A.nnz() == p.A.nnz() + r.nnz);
    CHECK(q.cost == p.cost && q.col_lb == p.col_lb && q.col_ub == p.col_ub && q.is_int == p.is_int);
    std::map<std::pair<Index, Index>, double> want, got;
    for (Index j = 0; j < p.num_cols(); ++j) {
      for (Index k = p.A.begin(j); k < p.A.end(j); ++k) want[{p.A.index[k], j}] = p.A.value[k];
      for (Index k = q.A.begin(j); k < q.A.end(j); ++k) {
        got[{q.A.index[k], j}] = q.A.value[k];
        CHECK(k == q.A.begin(j) || q.A.index[k - 1] < q.A.index[k]);
      }
    }
    for (Index i = 0; i < extra; ++i) {
      for (const auto& [j, v] : r.rows[i].coef) want[{m0 + i, j}] = static_cast<double>(v);
      CHECK(q.row_lb[m0 + i] == static_cast<double>(r.rows[i].side) && q.row_ub[m0 + i] == kInf);
    }
    CHECK(got == want);
  }
}

namespace {

// A model for the whole solver: one or two sets of 3 to 5 jobs with weights, due dates (a column for the lateness), a
// last job's end, lags, orders and deadlines. Some have no schedule.
Draft random_schedule(std::mt19937& rng, std::vector<int>* machine) {
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  const int scale = uni(0, 5) == 0 ? uni(100, 5000) : 1;  // also numbers with many digits
  // Most have a horizon that no schedule needs: with open-ended starts probing lets three jobs, each after the one
  // before, climb to its limits (0.1 s a model).
  const double horizon = uni(0, 4) ? 120.0 * scale : kInf;
  std::vector<Job> jobs;
  machine->clear();
  for (int k = uni(0, 3) == 0 ? 2 : 1; k > 0; --k) {
    const int n = k > 1 || !jobs.empty() ? 3 : uni(3, 5), spread = uni(0, 15), low = uni(-5, 5);
    for (int i = 0; i < n; ++i) {
      const int from = (low + uni(0, spread)) * scale;
      jobs.push_back({from + (scale > 1 ? uni(0, 9) : 0), uni(1, 9) * scale, horizon, uni(0, 4)});
      if (uni(0, 9) == 0) jobs.back().ub = jobs.back().r + uni(0, 3) * 10 * scale;
      machine->push_back(k);
    }
  }
  const int loose = 80 * scale;
  Draft d = jobs_model(jobs, *machine, [&](int, int) { return uni(0, 3) ? loose : loose + uni(0, 100 * scale); });
  for (int i = 0; i < d.n; ++i) {
    if (uni(0, 2)) continue;
    const int pay = uni(1, 5);
    const int late = d.add_col("t" + std::to_string(i), pay, 0, kInf, uni(0, 1) ? VarType::Integer : VarType::Continuous);
    d.add_row(-kInf, jobs[i].r + uni(0, 15) * scale, {{d.start[i], 1}, {late, -1}});
  }
  if (uni(0, 2) == 0) {
    const int last = d.add_col("end", uni(1, 6), -1000, kInf, VarType::Continuous);
    for (int i = 0; i < d.n; ++i) d.add_row(jobs[i].p, kInf, {{last, 1}, {d.start[i], -1}});
  }
  for (int k = uni(0, 2); k > 0; --k) {
    const int i = uni(0, d.n - 1), j = (i + uni(1, d.n - 1)) % d.n;
    const int b = d.binary[d.at(i, j)];
    if (uni(0, 1)) d.add_row(uni(-3, 12) * scale, kInf, {{d.start[i], 1}, {d.start[j], -1}});
    else if (b >= 0) d.col[b].lb = 1;
  }
  d.maximize = uni(0, 1) != 0;
  return d;
}

}  // namespace

TEST(schedule_pred_random_schedules_match_the_enumeration) {
  // solve() with the switch at 0, 1 and 2 against the enumeration: status, objective, bound and point. A solve with a
  // step of the proof left out is found by the same comparison.
  const int seed = fuzz_int("MILP_FUZZ_SEED", 730), iters = fuzz_int("MILP_FUZZ_ITERS", milp_test::sanitized_count(150, 6));
  std::mt19937 rng(static_cast<unsigned>(seed));
  long long optimal = 0, infeasible = 0, rows = 0, numeric = 0, controls = 0, found = 0, nodes[3] = {0, 0, 0}, work[3] = {0, 0, 0};
  for (int it = 0; it < iters; ++it) {
    std::vector<int> machine, w;
    const Draft d = random_schedule(rng, &machine);
    const Model m = build(d, &w, &rng);
    const Oracle oracle(d);
    // Two sets have too many binaries for the second way; their orders are part of the orders of all jobs.
    const std::optional<long long> best = oracle.optimum(true);
    best ? ++optimal : ++infeasible;
    const double want = best ? static_cast<double>(d.maximize ? -*best : *best) : 0.0, size = std::max(1.0, std::abs(want));
    auto right = [&](const SolveResult& r) {
      if (!best) return r.status == Status::Infeasible;
      if (r.status != Status::Optimal || !r.has_solution || std::abs(r.objective - want) > 1e-6 * size) return false;
      const double beyond = d.maximize ? want - r.bound : r.bound - want;  // > 0: the bound cuts the optimum off
      return beyond <= 1e-6 * size && m.violation(r.x).max() <= 1e-6;
    };
    for (int mode = 0; mode <= 2; ++mode) {
      const milp_test::ScopedEnv env("MILP_SCHED_PRED", std::to_string(mode).c_str());
      const SchedPredCounts before = sched_pred_counts();
      const SolveResult r = solve(m, exact_params());
      const SchedPredCounts after = sched_pred_counts();
      CHECK(after.scans - before.scans == (mode > 0));  // once, whatever the solve restarts or solves again
      const long long made = after.rows - before.rows;
      CHECK(made == (mode > 0 ? static_cast<long long>(expected_rows(d, machine, w, mode).size()) : 0));
      rows += made;
      nodes[mode] += r.stats.nodes, work[mode] += r.stats.work;
      if (r.status == Status::NumericalError) {
        ++numeric;
        std::printf("  case %d seed %d mode %d: NUMERIC\n", it, seed, mode);
      } else if (!CHECK(right(r))) {
        std::fprintf(stderr, "  case %d seed %d mode %d: %s %.12g, enumeration %s %.12g\n", it, seed, mode,
                     to_string(r.status), r.objective, best ? "optimal" : "infeasible", want);
        if (const char* dir = std::getenv("MILP_FUZZ_DUMP")) {
          write_mps(m, std::string(dir) + "/sched" + std::to_string(seed) + "_" + std::to_string(it) + ".mps");
        }
      }
    }
    if (it % 5 == 0 && best) {
      const milp_test::ScopedEnv env("MILP_SCHED_PRED", "2"), broken("MILP_DEBUG_SCHED_PRED_BREAK", "1");
      ++controls;
      found += !right(solve(m, exact_params()));
    }
  }
  std::printf("  %d models (seed %d): %lld with an optimum, %lld without a schedule, %lld rows, nodes %lld / %lld / %lld, "
              "work %.1f / %.1f / %.1f million, %lld NUMERIC; "
              "reversed binaries: wrong in %lld of %lld\n", iters, seed, optimal, infeasible, rows, nodes[0], nodes[1], nodes[2],
              1e-6 * static_cast<double>(work[0]), 1e-6 * static_cast<double>(work[1]), 1e-6 * static_cast<double>(work[2]),
              numeric, found, controls);
  CHECK(optimal > iters / 2 && infeasible > 0);
  CHECK(numeric == 0);
  CHECK(found > controls / 4);
}

// Nothing set, or set to nothing, is 2 (T-0898): the same solve in every field; 0 is off, without even a look.
TEST(schedule_pred_default) {
  const Draft d = one_machine({{4, 5, kInf, 3}, {0, 3, kInf, 1}, {7, 2, kInf, 6}, {2, 4, kInf, 2}});
  const Model m = build(d);
  milp_test::ScopedEnv env("MILP_SCHED_PRED", "2");
  const SchedPredCounts c0 = sched_pred_counts();
  const SolveResult set = solve(m, exact_params());
  const SchedPredCounts c1 = sched_pred_counts();
  CHECK(set.status == Status::Optimal && c1.scans == c0.scans + 1 && c1.rows > c0.rows);
  env.set("MILP_SCHED_PRED", "1");  // fewer rows than 2: the comparison below tells the two apart
  solve(m, exact_params());
  CHECK(sched_pred_counts().rows - c1.rows < c1.rows - c0.rows);
  for (const char* value : {static_cast<const char*>(nullptr), ""}) {
    env.set("MILP_SCHED_PRED", value);
    CHECK_EQ(sched_pred_mode(), 2);
    const SchedPredCounts before = sched_pred_counts();
    const SolveResult r = solve(m, exact_params());
    const SchedPredCounts after = sched_pred_counts();
    CHECK(after.scans == before.scans + 1 && after.rows - before.rows == c1.rows - c0.rows);
    CHECK(r.status == set.status && r.objective == set.objective && r.bound == set.bound && r.x == set.x);
    CHECK(r.stats.nodes == set.stats.nodes && r.stats.work == set.stats.work);
  }
  env.set("MILP_SCHED_PRED", "0");
  const SchedPredCounts before = sched_pred_counts();
  CHECK_NEAR(solve(m, exact_params()).objective, set.objective, 1e-9);
  CHECK_EQ(sched_pred_counts().scans, before.scans);
}

TEST(schedule_pred_start_and_other_paths) {
  const Draft d = one_machine({{4, 5, kInf, 3}, {0, 3, kInf, 1}, {7, 2, kInf, 6}, {2, 4, kInf, 2}});
  const Model m = build(d);
  const double want = static_cast<double>(*Oracle(d).optimum(false));
  const milp_test::ScopedEnv env("MILP_SCHED_PRED", "2");
  auto scans = [] { return sched_pred_counts().scans; };
  auto rows = [] { return sched_pred_counts().rows; };
  // The sizes told are the model's own, and the point and the duals are in its rows.
  SolverParams p = exact_params();
  p.duals = 2;
  long long s0 = scans(), r0 = rows();
  const SolveResult a = solve(m, p);
  CHECK(a.status == Status::Optimal && scans() == s0 + 1 && rows() > r0);
  CHECK_NEAR(a.objective, want, 1e-9);
  CHECK(a.stats.presolve.ran && a.stats.presolve.rows_before == m.num_rows() && a.stats.presolve.nnz_before == m.A.nnz());
  CHECK(a.row_dual.empty() || static_cast<Index>(a.row_dual.size()) == m.num_rows());
  // A start: the optimum, and a schedule with idle time.
  for (const double later : {0.0, 25.0}) {
    std::vector<double> x = a.x;
    for (const int s : d.start) x[s] += later;
    CHECK(m.violation(x).max() == 0.0);
    const SolveResult b = solve(m, exact_params(), x);
    CHECK(b.status == Status::Optimal);
    CHECK_NEAR(b.objective, want, 1e-9);
  }
  // Every incumbent is told in the model's columns.
  p = exact_params();
  double worst = 0.0;
  int told = 0;
  p.on_incumbent = [&](const std::vector<double>& x, double, double) {
    ++told, worst = std::max(worst, m.violation(x).max());
    return false;
  };
  solve(m, p);
  CHECK(told > 0 && worst <= 1e-6);
  // Not tried: no presolve, a quadratic objective, several objectives.
  s0 = scans();
  p = exact_params();
  p.presolve = false;
  CHECK_NEAR(solve(m, p).objective, want, 1e-9);
  Model q = m;
  q.add_q(d.start[0], d.start[0], 2.0);
  CHECK(solve(q, exact_params()).status == Status::Optimal);
  Model two = m;
  two.objectives.push_back({"second", {d.start[0]}, {1.0}});
  CHECK(solve(two, exact_params()).status == Status::Optimal);
  CHECK(scans() == s0);
}

TEST(schedule_pred_an_ordinary_model_is_searched_as_before) {
  // A knapsack-like model with equations and one-sided rows of three, enough of them for the pass over the matrix.
  std::mt19937 rng(17);
  auto uni = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  for (int it = 0; it < 10; ++it) {
    ModelBuilder b;
    const int n = 30;
    for (int j = 0; j < n; ++j) b.add_col("x" + std::to_string(j), uni(-20, -1), 0, j % 3 ? 1 : 4, j % 3 ? VarType::Binary : VarType::Integer);
    for (int k = 0; k < 12; ++k) {
      const Index r = b.add_row("c" + std::to_string(k), -kInf, uni(5, 40));
      for (int j = 0; j < n; ++j) {
        if (uni(0, 2) == 0) b.add_coef(r, j, uni(1, 9));
      }
    }
    for (int k = 0; k < 8; ++k) {
      const Index r = b.add_row("d" + std::to_string(k), uni(-3, 1), kInf);
      b.add_coef(r, 3 * k, 1), b.add_coef(r, 3 * k + 3, -1), b.add_coef(r, 3 * k + 1, uni(2, 5));
    }
    for (int k = 0; k < 4; ++k) {
      const Index r = b.add_row("e" + std::to_string(k), 1, 1);
      b.add_coef(r, 6 * k + 1, 1), b.add_coef(r, 6 * k + 2, 1);
    }
    const Model m = b.build();
    SolveResult r[2];
    for (int on = 0; on < 2; ++on) {
      const milp_test::ScopedEnv env("MILP_SCHED_PRED", on ? "2" : "0");
      const SchedPredCounts before = sched_pred_counts();
      r[on] = solve(m, exact_params());
      CHECK(sched_pred_counts().rows == before.rows && sched_pred_counts().scans == before.scans + on);
    }
    CHECK(r[0].status == r[1].status && r[0].objective == r[1].objective && r[0].x == r[1].x);
    CHECK(r[0].stats.nodes == r[1].stats.nodes && r[0].stats.lp_iterations == r[1].stats.lp_iterations);
    CHECK(r[1].stats.work >= r[0].stats.work);
  }
}
