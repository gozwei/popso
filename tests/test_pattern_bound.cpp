// MILP_PATTERN_BOUND (T-1314; solver/pattern_bound.hpp) against full enumeration: the row and the point, sizes a hair beside an
// integer, models that only look like bins, what is refused, a limit at any step, and solve() with the switch. The row goes
// into the model, so one bin too many would be a wrong answer.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "milp/core/model.hpp"
#include "milp/search/mip_problem.hpp"
#include "milp/solver/pattern_bound.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::kTestMemLimitMb;
using milp_test::sanitized_count;

namespace {

// Items of sizes s, needs d and at most u per bin, into K bins of capacity C.
struct Cut {
  std::vector<long long> s;
  std::vector<int> d, u;
  long long capacity = 0;
  int bins = 0;
  double unit = 1.0;   // the model's sizes and capacity are these times unit
  double cost = 1.0;
  bool equal = false;  // demand rows as equations
  bool order = false;  // y_k >= y_k+1
  bool link = false;   // x_ik <= u_i y_k
  int uneven = 0;      // the last bins have so much less capacity
};

// The fewest bins, by the states of the needs left; -1: none fit, or more than K.
int fewest(const Cut& c) {
  std::vector<std::vector<int>> fill;
  std::vector<int> a(c.s.size(), 0);
  for (;;) {  // every filling, as an odometer
    long long size = 0;
    for (size_t i = 0; i < a.size(); ++i) size += a[i] * c.s[i];
    if (size > 0 && size <= c.capacity) fill.push_back(a);
    size_t i = 0;
    while (i < a.size() && a[i] == std::min(c.u[i], c.d[i])) a[i++] = 0;
    if (i == a.size()) break;
    ++a[i];
  }
  std::map<std::vector<int>, int> at;
  std::vector<std::vector<int>> level{c.d};
  at[c.d] = 0;
  const std::vector<int> none(c.d.size(), 0);
  for (int n = 0; !level.empty(); ++n) {
    if (at.count(none)) return at[none] <= c.bins ? at[none] : -1;
    std::vector<std::vector<int>> next;
    for (const auto& need : level) {
      for (const auto& f : fill) {
        std::vector<int> left(need);
        for (size_t i = 0; i < left.size(); ++i) left[i] = std::max(0, left[i] - f[i]);
        if (at.emplace(left, n + 1).second) next.push_back(left);
      }
    }
    level = std::move(next);
  }
  return -1;
}

// A model by its rows, for what is no Cut.
struct Rows {
  struct Row {
    double lb, ub;
    std::vector<std::pair<int, double>> terms;  // each column once
  };
  std::vector<double> obj, lb, ub;
  std::vector<Row> rows;
  int col(double cost, double low, double high) {
    obj.push_back(cost), lb.push_back(low), ub.push_back(high);
    return static_cast<int>(obj.size()) - 1;
  }
};

Model model_of(const Rows& r) {
  Model m;
  m.obj = r.obj, m.col_lb = r.lb, m.col_ub = r.ub;
  for (size_t j = 0; j < r.obj.size(); ++j) {
    m.col_type.push_back(VarType::Integer), m.col_names.push_back("c" + std::to_string(j));
  }
  std::vector<Index> col, row;
  std::vector<double> val;
  for (size_t i = 0; i < r.rows.size(); ++i) {
    m.row_lb.push_back(r.rows[i].lb), m.row_ub.push_back(r.rows[i].ub), m.row_names.push_back("r" + std::to_string(i));
    for (const auto& [j, v] : r.rows[i].terms) col.push_back(j), row.push_back(static_cast<Index>(i)), val.push_back(v);
  }
  m.A = SparseMatrix::from_triplets(static_cast<Index>(m.obj.size()), static_cast<Index>(m.row_lb.size()), col, row, val);
  return m;
}

Rows rows_of(const Cut& c) {
  Rows m;
  const int items = static_cast<int>(c.s.size());
  std::vector<int> y;
  std::vector<std::vector<int>> x(static_cast<size_t>(c.bins));
  for (int k = 0; k < c.bins; ++k) {
    y.push_back(m.col(c.cost, 0.0, 1.0));
    for (int i = 0; i < items; ++i) x[k].push_back(m.col(0.0, 0.0, c.u[i]));
  }
  for (int k = 0; k < c.bins; ++k) {
    Rows::Row cap{-kInf, 0.0, {{y[k], -c.unit * static_cast<double>(c.capacity - (k + 2 >= c.bins ? c.uneven : 0))}}};
    for (int i = 0; i < items; ++i) cap.terms.push_back({x[k][i], c.unit * static_cast<double>(c.s[i])});
    m.rows.push_back(cap);
    if (c.link) {
      for (int i = 0; i < items; ++i) m.rows.push_back({-kInf, 0.0, {{x[k][i], 1.0}, {y[k], -static_cast<double>(c.u[i])}}});
    }
    if (c.order && k > 0) m.rows.push_back({0.0, kInf, {{y[k - 1], 1.0}, {y[k], -1.0}}});
  }
  for (int i = 0; i < items; ++i) {
    Rows::Row need{static_cast<double>(c.d[i]), c.equal ? static_cast<double>(c.d[i]) : kInf, {}};
    for (int k = 0; k < c.bins; ++k) need.terms.push_back({x[k][i], 1.0});
    m.rows.push_back(need);
  }
  return m;
}

Model model_of(const Cut& c) { return model_of(rows_of(c)); }

// The least objective over every integer point of the box that `also` allows; kInf: none.
double least_objective(const Rows& m, const std::function<bool(const std::vector<double>&)>& also = {}) {
  const size_t n = m.obj.size();
  std::vector<std::vector<std::pair<size_t, double>>> in(n);
  std::vector<double> x = m.lb, act(m.rows.size(), 0.0);
  for (size_t i = 0; i < m.rows.size(); ++i) {
    for (const auto& [j, v] : m.rows[i].terms) {
      in[static_cast<size_t>(j)].push_back({i, v});
      act[i] += v * x[static_cast<size_t>(j)];
    }
  }
  auto to = [&](size_t j, double v) {
    for (const auto& [i, a] : in[j]) act[i] += a * (v - x[j]);
    x[j] = v;
  };
  double best = kInf;
  for (;;) {
    bool ok = true;
    for (size_t i = 0; ok && i < m.rows.size(); ++i) ok = act[i] >= m.rows[i].lb - 1e-7 && act[i] <= m.rows[i].ub + 1e-7;
    if (ok && (!also || also(x))) {
      double z = 0.0;
      for (size_t j = 0; j < n; ++j) z += m.obj[j] * x[j];
      best = std::min(best, z);
    }
    size_t j = 0;
    while (j < n && x[j] >= m.ub[j]) to(j, m.lb[j]), ++j;
    if (j == n) return best;
    to(j, x[j] + 1.0);
  }
}

using Pick = std::function<int(int, int)>;
Pick picker(std::mt19937_64& rng) {
  return [&rng](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<std::uint64_t>(hi - lo + 1)); };
}

Cut random_cut(std::mt19937_64& rng, int t) {
  const Pick pick = picker(rng);
  Cut c;
  const int items = pick(1, 4);
  c.capacity = pick(8, 40);
  for (int i = 0; i < items; ++i) {
    c.s.push_back(pick(1, static_cast<int>(c.capacity))), c.d.push_back(pick(1, items <= 2 ? 6 : 3)), c.u.push_back(pick(1, 3));
    if (i > 0 && pick(0, 5) == 0) c.s[i] = c.s[i - 1];  // two items of one size
  }
  c.bins = pick(2, 7);
  c.unit = t % 5 == 1 ? 0.25 : t % 5 == 2 ? 0.1 : 1.0;
  c.cost = t % 3 == 0 ? 7.5 : 1.0;
  c.equal = pick(0, 1) != 0, c.order = pick(0, 2) == 0, c.link = pick(0, 2) == 0;
  c.uneven = pick(0, 4) == 0 ? pick(1, 4) : 0;
  return c;
}

constexpr int kTwists = 22;

// A small model of bins with one thing changed, by the number of the twist. Each column's range is small enough to enumerate.
Rows twisted(std::mt19937_64& rng, int twist) {
  const Pick pick = picker(rng);
  const int bins = pick(2, 3), items = twist == 10 || twist == 14 || twist == 16 ? 2 : pick(1, bins == 3 ? 2 : 3);
  const double units[] = {1.0, 0.25, 0.1, 0.01, 1e-4};
  const double unit = units[pick(0, 4)], cost = pick(0, 1) != 0 ? 1.0 : 2.5;
  const int capacity = pick(4, 12);
  Rows m;
  std::vector<int> y, base, need;
  std::vector<std::vector<int>> x(static_cast<size_t>(bins));
  for (int i = 0; i < items; ++i) {
    base.push_back(pick(1, twist == 20 ? capacity + 2 : capacity - 1));
    need.push_back(pick(1, 4));
  }
  for (int k = 0; k < bins; ++k) {
    y.push_back(m.col(cost, 0.0, 1.0));
    for (int i = 0; i < items; ++i) x[k].push_back(m.col(0.0, 0.0, pick(1, 2)));
  }
  const int z = twist == 5 || twist == 9 ? m.col(0.0, 0.0, 2.0) : -1;
  const int odd = pick(0, bins - 1), item = pick(0, items - 1);
  for (int k = 0; k < bins; ++k) {
    const double factor = pick(0, 2) == 0 ? 2.0 : 1.0, sign = pick(0, 1) != 0 ? 1.0 : -1.0;
    auto capacity_row = [&](const std::vector<std::pair<int, double>>& load, double most, double side) {
      Rows::Row r{-kInf, kInf, {{y[k], -sign * factor * most}}};
      (sign > 0.0 ? r.ub : r.lb) = sign * factor * side;
      for (const auto& [j, v] : load) r.terms.push_back({j, sign * factor * v});
      m.rows.push_back(r);
    };
    std::vector<std::pair<int, double>> load;
    for (int i = 0; i < items; ++i) {
      if (twist == 7 && k == odd && i == item) continue;  // an item that takes no room in one bin
      load.push_back({x[k][i], unit * (base[i] + (twist == 1 ? pick(0, 2) : 0))});
    }
    if (twist == 9 && k == odd) load.push_back({z, -2.0 * unit});  // room to be had for nothing
    capacity_row(load, unit * (capacity + (twist == 2 ? pick(0, 3) : 0)), twist == 12 && k == odd ? 2.0 * unit : 0.0);
    if (twist == 4 || (twist == 5 && k == odd)) {  // a second capacity; with z the longer row
      load.clear();
      for (int i = 0; i < items; ++i) load.push_back({x[k][i], static_cast<double>(pick(1, 5))});
      if (z >= 0) load.push_back({z, 1.0});
      capacity_row(load, pick(4, 12), 0.0);
    }
  }
  for (int i = 0; i < items; ++i) {
    const double coefs[] = {1.0, 2.0, 0.5, -1.0, -3.0};
    const double c = twist == 3 ? coefs[pick(0, 4)] : 1.0;
    const double side = c * (need[i] - (twist == 3 ? 0.25 * pick(0, 3) : 0.0));
    Rows::Row r{c > 0.0 ? side : -kInf, c > 0.0 ? kInf : side, {}};
    if (twist == 18 && i == item) r.lb = -kInf, r.ub = need[i];  // no demand, a limit
    for (int k = 0; k < bins; ++k) {
      if (twist == 6 && k == odd && i == item) continue;
      // 10: over columns of different items; 21: a piece of one bin counts twice.
      r.terms.push_back({x[k][twist == 10 ? (i + k) % items : i], twist == 21 && k == odd && i == item ? 2.0 : c});
      if (twist == 16) {
        if (i == 0) r.terms.push_back({x[k][1], c});  // two columns of each bin
      }
    }
    m.rows.push_back(r);
  }
  switch (twist) {
    case 8: m.lb[static_cast<size_t>(x[odd][item])] = 1.0; break;
    case 11: m.ub[static_cast<size_t>(y[odd])] = 2.0; break;
    case 13: m.lb[static_cast<size_t>(x[odd][item])] = -1.0; break;
    case 14: m.rows.push_back({1.0, kInf, {{x[0][0], 1.0}, {x[1][1], 1.0}}}); break;
    case 15: m.lb[static_cast<size_t>(y[odd])] = 1.0; break;
    case 17: m.obj[static_cast<size_t>(y[odd])] = 0.0; break;
    case 19: m.rows.push_back({-kInf, 1.0, {{y[0], 1.0}, {y[1], 1.0}}}); break;
    default: break;
  }
  return m;
}

SolverParams small_solve(int t) {
  SolverParams params;
  params.threads = 1;
  params.verbosity = 0;
  params.mip_rel_gap = 0.0;
  params.mem_limit_mb = kTestMemLimitMb;
  params.presolve = t % 4 != 3;
  return params;
}

SolveResult solve_with_switch(const Model& m, const SolverParams& params) {
  set_pattern_bound_mode(1);
  SolveResult s = solve(m, params);
  set_pattern_bound_mode(-1);
  return s;
}

// Whether s is the answer: `best` proved, or INFEASIBLE where it is kInf.
bool is_answer(const SolveResult& s, double best) {
  if (best == kInf) return s.status == Status::Infeasible;
  return s.status == Status::Optimal && std::abs(s.objective - best) < 1e-6 && std::abs(s.bound - best) < 1e-6;
}

#ifdef _WIN32
int fd_dup(int fd) { return _dup(fd); }
int fd_dup2(int a, int b) { return _dup2(a, b); }
int fd_close(int fd) { return _close(fd); }
int fd_of(std::FILE* f) { return _fileno(f); }
#else
int fd_dup(int fd) { return dup(fd); }
int fd_dup2(int a, int b) { return dup2(a, b); }
int fd_close(int fd) { return close(fd); }
int fd_of(std::FILE* f) { return fileno(f); }
#endif

// What f printed to stdout (the logger's lines).
std::string stdout_of(const std::function<void()>& f) {
  std::fflush(stdout);
  std::FILE* file = std::tmpfile();
  if (!file) return {};
  const int saved = fd_dup(fd_of(stdout));
  if (saved < 0 || fd_dup2(fd_of(file), fd_of(stdout)) < 0) {
    if (saved >= 0) fd_close(saved);
    std::fclose(file);
    return {};
  }
  f();
  std::fflush(stdout);
  fd_dup2(saved, fd_of(stdout));
  fd_close(saved);
  std::string s;
  std::rewind(file);
  char buf[4096];
  size_t k;
  while ((k = std::fread(buf, 1, sizeof buf, file)) > 0) s.append(buf, k);
  std::fclose(file);
  return s;
}

}  // namespace

// The bound never exceeds the enumerated number of bins, and a point is one of the model with the bins it says. Also where a
// limit ends the reader at some step: what is proved by then holds.
TEST(pattern_bound_enumerated) {
  std::mt19937_64 rng(1293);
  int read = 0, known = 0, tight = 0, points = 0, best = 0, wrong = 0, stopped = 0;
  const int count = sanitized_count(6000, 4);
  for (int t = 0; t < count; ++t) {
    const Cut c = random_cut(rng, t);
    const Model m = model_of(c);
    MipProblem p;
    if (!MipProblem::from_model(m, &p)) continue;
    const PatternReport r = pattern_bound(p, static_cast<std::uint64_t>(t));
    if (!r.recognised) continue;
    ++read;
    CHECK(static_cast<int>(r.y.size()) == c.bins);
    CHECK(!r.contradiction);
    if (!r.x.empty()) {
      ++points;
      CHECK(std::abs(p.objective(r.x) - c.cost * static_cast<double>(r.used)) < 1e-9);
      CHECK(p.max_violation(r.x) <= 1e-9);
      CHECK(r.used >= r.least);
    }
    PatternLimits cut_short;
    const long long until = r.steps * (t % 10) / 10;
    cut_short.stop = [&](long long steps) { return steps > until; };
    const PatternReport early = pattern_bound(p, static_cast<std::uint64_t>(t), cut_short);
    stopped += early.steps < r.steps;
    CHECK(early.least <= r.least);
    PatternLimits row_only;
    row_only.point = false;
    const PatternReport row = pattern_bound(p, static_cast<std::uint64_t>(t), row_only);
    CHECK(row.least == r.least && row.x.empty() && row.tries == 0);
    Cut largest = c;  // bins that all have the largest capacity: with uneven bins the model needs as many or more
    if (c.bins <= 2) largest.capacity -= c.uneven;  // both are the last ones
    const int n = fewest(largest);
    if (n < 0) {
      if (c.uneven == 0) CHECK(r.x.empty());
      continue;
    }
    ++known;
    wrong += r.least > n;
    tight += r.least == n;
    best += !r.x.empty() && r.used == n;
  }
  std::printf("  %d models read, %d with a solution: the bound is the optimum of %d, %d wrong; %d points, %d of them optimal; "
              "%d ended early\n", read, known, tight, wrong, points, best, stopped);
  CHECK_EQ(wrong, 0);
  CHECK(read > count * 2 / 3 && tight > known * 9 / 10 && best > known * 8 / 10 && stopped > read / 2);
}

// Sizes and capacities a hair beside an integer (all of them exact multiples of 1/1024, so the enumeration is exact): what is
// taken for an integer must not lose a filling that fits.
TEST(pattern_bound_sizes_beside_integers) {
  std::mt19937_64 rng(77);
  int read = 0, known = 0, wrong = 0;
  for (int t = 0; t < 4000; ++t) {
    auto pick = [&](long long lo, long long hi) {
      return lo + static_cast<long long>(rng() % static_cast<std::uint64_t>(hi - lo + 1));
    };
    long long big = 1024;  // one unit of 1/1024
    for (long long e = pick(3, 8); e > 0; --e) big *= 10;
    const long long reach = pick(0, 3) == 0 ? 1 : std::max<long long>(1, big / 1200000000);  // of the error, per unit of size
    Cut c;
    const int items = static_cast<int>(pick(1, 3));
    const long long cap = pick(3, 10);
    c.capacity = cap * big + pick(-cap * reach, cap * reach);
    for (int i = 0; i < items; ++i) {
      const long long k = pick(1, cap);
      c.s.push_back(k * big + pick(-k * reach, k * reach));
      c.d.push_back(static_cast<int>(pick(1, items == 1 ? 12 : 4))), c.u.push_back(static_cast<int>(pick(1, 12)));
    }
    if (t % 2 == 0) {  // a filling that takes the whole capacity, or all but 1/1024 of it
      long long full = 0;
      for (int i = 0; i < items; ++i) full += pick(0, std::min(c.d[i], c.u[i])) * c.s[i];
      if (full >= *std::max_element(c.s.begin(), c.s.end())) c.capacity = full + pick(0, 1);
    }
    c.bins = static_cast<int>(pick(2, 6));
    c.unit = 1.0 / 1024.0;
    const Model m = model_of(c);
    MipProblem p;
    if (!MipProblem::from_model(m, &p)) continue;
    const PatternReport r = pattern_bound(p, static_cast<std::uint64_t>(t));
    read += r.recognised;
    const int n = fewest(c);
    if (n < 0) continue;
    ++known;
    wrong += r.least > n;
  }
  std::printf("  %d of the models read, %d with a solution, the bound above the optimum on %d\n", read, known, wrong);
  CHECK(known > 1500);
  CHECK_EQ(wrong, 0);
}

// Models that only look like bins, each with one thing changed (twisted): whatever of them is read, the bound holds, a point
// is a point, and solve() gives the enumerated answer.
TEST(pattern_bound_twisted_enumerated) {
  std::mt19937_64 rng(1314);
  int read[kTwists] = {}, bound = 0, tight = 0, points = 0, wrong = 0, solved = 0, wrong_answers = 0;
  const int count = sanitized_count(4400, 10);
  for (int t = 0; t < count; ++t) {
    const int twist = t % kTwists;
    const Rows rows = twisted(rng, twist);
    const Model m = model_of(rows);
    const double best = least_objective(rows);
    MipProblem p;
    if (!MipProblem::from_model(m, &p)) continue;
    const PatternReport r = pattern_bound(p, static_cast<std::uint64_t>(t));
    CHECK(!r.contradiction);
    read[twist] += r.recognised;
    if (r.least > 0 && best < kInf) {
      ++bound;
      const double need = r.cost * static_cast<double>(r.least);
      if (need > best + 1e-7) {
        ++wrong;
        std::printf("  twist %d, model %d: %lld bins, the enumeration has %g\n", twist, t, r.least, best / r.cost);
      }
      tight += std::abs(need - best) < 1e-7;
    }
    if (!r.x.empty()) {
      ++points;
      CHECK(p.max_violation(r.x) <= 1e-9 && p.objective(r.x) >= best - 1e-7);
    }
    if (t % 3 == 0) {
      const SolveResult s = solve_with_switch(m, small_solve(t / 3));
      ++solved;
      if (!is_answer(s, best)) {
        ++wrong_answers;
        std::printf("  twist %d, model %d: %s %g, the enumeration has %g\n", twist, t, to_string(s.status), s.objective, best);
      }
    }
  }
  std::printf("  read by twist:");
  for (const int k : read) std::printf(" %d", k);
  std::printf(" of %d each; %d bounds, %d of them the optimum, %d wrong; %d points; %d solved, %d wrong\n",
              count / kTwists, bound, tight, wrong, points, solved, wrong_answers);
  CHECK_EQ(wrong, 0);
  CHECK_EQ(wrong_answers, 0);
  CHECK(bound > count / 4 && tight > count / 6 && points > count / 8);
  // A bin that can be opened twice, a capacity row with a side, a column below 0, and room from a column of the other sign.
  for (const int twist : {9, 11, 12, 13}) CHECK_EQ(read[twist], 0);
}

// What must be refused, each for its own reason: one change to a model that is read.
TEST(pattern_bound_refused) {
  Cut c;  // columns: y0 x00 x01 y1 x10 x11 y2 x20 x21; rows: a capacity per bin, then the two demands
  c.s = {3, 4}, c.d = {4, 2}, c.u = {4, 2}, c.capacity = 10, c.bins = 3;
  auto look = [](const Model& m) {
    MipProblem p;
    CHECK(MipProblem::from_model(m, &p));
    return pattern_bound(p, 1);
  };
  const Rows base = rows_of(c);
  const PatternReport r = look(model_of(base));
  CHECK(r.recognised && r.least == 2 && r.used == 2 && r.same);
  CHECK(r.bins == 3 && r.items == 2 && r.capacity == 10 && r.demand == 6);
  auto refused = [&](const char* why, const Model& m) {
    const PatternReport q = look(m);
    CHECK(!q.recognised && q.least == 0 && q.x.empty());
    CHECK_EQ(std::string(q.reason), std::string(why));
  };
  auto changed = [&](const std::function<void(Rows&)>& change) {
    Rows m = base;
    change(m);
    return model_of(m);
  };
  refused("bins of different costs", changed([](Rows& m) { m.obj[3] = 2.0; }));
  refused("a cost on a column that is no bin", changed([](Rows& m) { m.obj[1] = 1.0; }));
  refused("a cost on a column that is no bin", changed([](Rows& m) { m.obj[3] = -1.0; }));
  refused("a cost on a column that is no bin", changed([](Rows& m) { m.ub[3] = 2.0; }));  // a general integer
  refused("a column in two bins", changed([](Rows& m) { m.rows[1].terms.push_back({1, 3.0}); }));
  refused("a bin without a capacity row", changed([](Rows& m) { m.rows[1].ub = 1.0; }));
  refused("a bin without a capacity row", changed([](Rows& m) { m.rows[1].ub = -1.0; }));
  refused("a bin without a capacity row", changed([](Rows& m) { m.lb[1] = -1.0; }));
  refused("sizes that are no integers", changed([](Rows& m) { m.rows[0].terms[1].second = 3.00001; }));
  refused("sizes that are no integers", changed([](Rows& m) { m.rows[2].terms[0].second = -10.0 / 3.0; }));
  refused("sizes that are no integers", changed([](Rows& m) { m.rows[2].terms[0].second = -10.0 - 1e-12; }));
  refused("an item that fits no bin", changed([](Rows& m) { for (int k = 0; k < 3; ++k) m.rows[k].terms[1].second = 11.0; }));
  refused("no demand rows", changed([](Rows& m) { for (int i = 3; i < 5; ++i) m.rows[i].lb = -kInf, m.rows[i].ub = 9.0; }));
  refused("no demand rows", changed([](Rows& m) {  // both items take no room in one bin
    m.rows[0].terms.resize(1), m.rows[0].terms.push_back({m.col(0.0, 0.0, 1.0), 1.0});
  }));
  Model relaxed = model_of(base);
  relaxed.col_type[1] = VarType::Continuous;
  refused("a bin without a capacity row", relaxed);
  // Sizes and capacities in hundredths are integers after a power of ten; a column that is in no bin leaves its item out.
  const PatternReport cents = look(changed([](Rows& m) {
    for (int k = 0; k < 3; ++k) m.rows[k].terms = {{3 * k, -0.7}, {3 * k + 1, 0.21}, {3 * k + 2, 0.28}};
  }));
  CHECK(cents.recognised && cents.capacity == 10 && cents.least == 2);
  const PatternReport left_out = look(changed([](Rows& m) { m.rows[4].terms.push_back({m.col(0.0, 0.0, 1.0), 1.0}); }));
  CHECK(left_out.recognised && left_out.items == 1 && left_out.demand == 4);
  // No room for the table of one knapsack.
  MipProblem p;
  CHECK(MipProblem::from_model(model_of(base), &p));
  PatternLimits small;
  small.table = 10;
  const PatternReport none = pattern_bound(p, 1, small);
  CHECK(none.recognised && none.least == 0 && none.x.empty());
}

// The solver's answer with the switch is the enumerated one.
TEST(pattern_bound_solve_enumerated) {
  std::mt19937_64 rng(7);
  int optimal = 0, infeasible = 0, wrong = 0;
  const int count = sanitized_count(1200, 6);
  for (int t = 0; t < count; ++t) {
    Cut c = random_cut(rng, t);
    c.uneven = 0;
    const int n = fewest(c);
    const bool ok = is_answer(solve_with_switch(model_of(c), small_solve(t)), n < 0 ? kInf : c.cost * n);
    wrong += !ok;
    optimal += ok && n >= 0;
    infeasible += ok && n < 0;
  }
  std::printf("  %d optimal and %d infeasible as enumerated, %d wrong\n", optimal, infeasible, wrong);
  CHECK_EQ(wrong, 0);
}

// On by default (T-1325): a solve with nothing set has the reader's line, one with the switch at 0 has none.
TEST(pattern_bound_is_the_default) {
  if (const char* set = std::getenv("MILP_PATTERN_BOUND"); set && *set) return;
  CHECK_EQ(pattern_bound_mode(), 1);
  Cut c;
  c.s = {6}, c.d = {6}, c.u = {6}, c.capacity = 10, c.bins = 8;
  for (const int mode : {-1, 0}) {
    SolverParams params = small_solve(0);
    params.verbosity = 2;  // the counters
    set_pattern_bound_mode(mode);
    SolveResult s;
    const std::string log = stdout_of([&] { s = solve(model_of(c), params); });
    set_pattern_bound_mode(-1);
    CHECK(is_answer(s, 6.0));
    CHECK_EQ(log.find("Pattern bound") != std::string::npos, mode == -1);
  }
}

// The row stands in the reported bound where a limit ends the solve before the root LP.
TEST(pattern_bound_at_a_limit) {
  Cut c;  // 6 pieces of 6 in bins of 10: one in each, where the LP relaxation has 3.6 bins
  c.s = {6}, c.d = {6}, c.u = {6}, c.capacity = 10, c.bins = 8;
  const Model m = model_of(c);
  MipProblem p;
  CHECK(MipProblem::from_model(m, &p));
  const PatternReport r = pattern_bound(p, 0);
  CHECK(r.recognised && r.least == 6 && r.used == 6);
  for (const bool presolve : {true, false}) {
    SolverParams params = small_solve(0);
    params.presolve = presolve;
    params.deterministic = true;
    // With presolve two other readers work before this one, so its limit is larger; presolve then stops at it
    // (MILP_PRESOLVE_DEADLINE, on since T-1389) and does not solve the model itself.
    params.work_limit = static_cast<double>(r.steps) + (presolve ? 1000.0 : 1.0);
    const SolveResult s = solve_with_switch(m, params);
    CHECK(!presolve || s.status == Status::IterationLimit);
    CHECK(s.bound >= 6.0 - 1e-9 && s.bound <= 6.0 + 1e-9);
    CHECK(!s.has_solution || std::abs(s.objective - 6.0) < 1e-9);
  }
}

// A model with an indicator constraint never gets to the reader: its reformulation is not the model. The answers are the
// enumerated ones, and the log has no line of it; without the indicator it has one.
TEST(pattern_bound_not_with_indicators) {
  std::mt19937_64 rng(41);
  const Pick pick = picker(rng);
  int wrong = 0, lines = 0, bare = 0, moved = 0;
  const int count = sanitized_count(120, 4);
  for (int t = 0; t < count; ++t) {
    Rows rows = twisted(rng, 0);
    const std::string without = stdout_of([&] {
      SolverParams params = small_solve(t);
      params.verbosity = 2;
      solve_with_switch(model_of(rows), params);
    });
    bare += without.find("Pattern bound") != std::string::npos;
    // y_k = 1 (or 0) asks for a limit on the bin's x, or on the next bin's.
    const std::vector<std::pair<int, double>> load = rows.rows[0].terms;  // bin 0: y first
    IndicatorConstraint ind;
    ind.name = "i0", ind.binary = static_cast<Index>(load[0].first), ind.value = pick(0, 3) == 0 ? 0 : 1;
    for (size_t j = 1; j < load.size(); ++j) ind.cols.push_back(static_cast<Index>(load[j].first)), ind.coefs.push_back(1.0);
    ind.ub = pick(0, 1);
    Model m = model_of(rows);
    m.indicators.push_back(ind);
    const double best = least_objective(rows, [&](const std::vector<double>& x) {
      if (std::lround(x[static_cast<size_t>(ind.binary)]) != ind.value) return true;
      double s = 0.0;
      for (const Index j : ind.cols) s += x[static_cast<size_t>(j)];
      return s <= ind.ub + 1e-9;
    });
    moved += best != least_objective(rows);
    SolveResult s;
    const std::string log = stdout_of([&] {
      SolverParams params = small_solve(t);
      params.verbosity = 2;
      if (t % 3 == 2) params.logic_big_m = 0.0;  // enforced by branching
      s = solve_with_switch(m, params);
    });
    CHECK(!log.empty());
    lines += log.find("Pattern bound") != std::string::npos;
    wrong += !is_answer(s, best);
  }
  std::printf("  %d models, the indicator changes the answer of %d: %d wrong; a line of the reader in %d logs, without the "
              "indicator in %d\n", count, moved, wrong, lines, bare);
  CHECK_EQ(wrong, 0);
  CHECK_EQ(lines, 0);
  CHECK_EQ(bare, count);
  CHECK(moved > 0);
}
