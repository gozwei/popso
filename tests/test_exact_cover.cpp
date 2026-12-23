// MILP_EXACT_COVER (T-0732; solver/exact_cover.hpp; on by default since T-0802): set partitions solved by enumeration,
// against two oracles that share nothing with it: every subset of the columns, and for more columns a table over every
// set of rows, filled one column at a time. Both count in the integer units that the generator drew the costs in, so
// neither converts a cost. The first tests look at the enumeration alone (its answers, its proof broken on purpose as
// their control, each of its exits at every place it can fall), the next at what is read from a model, the others at
// whole solves.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/exact_cover.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// ---- models and oracles -------------------------------------------------------------------------------------------

constexpr long long kNone = std::numeric_limits<long long>::max();

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}

// A set partition with costs of units[j] * 2^exponent.
struct Cover {
  int rows = 0;
  std::vector<uint32_t> cols;  // the rows of each column
  std::vector<long long> units;
  int exponent = 0;
  Model m;
  double value(long long u) const { return std::ldexp(static_cast<double>(u), exponent); }
};

void finish(Cover& c) {
  ModelBuilder b;
  for (int i = 0; i < c.rows; ++i) b.add_row("r" + std::to_string(i), 1.0, 1.0);
  for (size_t j = 0; j < c.cols.size(); ++j) {
    const Index col = b.add_col("x" + std::to_string(j), c.value(c.units[j]), 0.0, 1.0,
                                j % 2 ? VarType::Binary : VarType::Integer);
    for (int i = 0; i < c.rows; ++i) {
      if (c.cols[j] >> i & 1) b.add_coef(i, col, 1.0);
    }
  }
  c.m = b.build();
}

// Every subset of the columns (at most 16).
long long best_of_subsets(const Cover& c) {
  const size_t n = c.cols.size();
  const uint32_t all = (uint32_t{1} << c.rows) - 1;
  std::vector<uint32_t> rows(size_t{1} << n, 0);
  std::vector<long long> cost(size_t{1} << n, 0);  // kNone: a row twice
  long long best = kNone;
  for (size_t s = 1; s < rows.size(); ++s) {
    size_t j = 0;
    while (!(s >> j & 1)) ++j;
    const size_t rest = s & (s - 1);
    rows[s] = rows[rest] | c.cols[j];
    cost[s] = cost[rest] == kNone || (rows[rest] & c.cols[j]) ? kNone : cost[rest] + c.units[j];
    if (rows[s] == all) best = std::min(best, cost[s]);
  }
  return best;
}

// The least cost of each set of rows, over the columns so far (at most 20 rows).
long long best_by_rows(const Cover& c) {
  std::vector<long long> best(size_t{1} << c.rows, kNone);
  best[0] = 0;
  for (size_t j = 0; j < c.cols.size(); ++j) {
    for (size_t r = best.size(); r-- > 0;) {
      if (best[r] == kNone || (r & c.cols[j])) continue;
      long long& b = best[r | c.cols[j]];
      b = std::min(b, best[r] + c.units[j]);
    }
  }
  return best.back();
}

// The cost of a set of columns that covers every row once; kNone for any other.
long long cost_of(const Cover& c, const std::vector<Index>& columns) {
  uint32_t rows = 0;
  long long units = 0;
  for (const Index j : columns) {
    if (j < 0 || j >= static_cast<Index>(c.cols.size()) || (rows & c.cols[static_cast<size_t>(j)])) return kNone;
    rows |= c.cols[static_cast<size_t>(j)];
    units += c.units[static_cast<size_t>(j)];
  }
  return rows == (uint32_t{1} << c.rows) - 1 ? units : kNone;
}

uint32_t some_rows(Rng& rng, int rows, int k) {
  uint32_t s = 0;
  while (k > 0) {
    const uint32_t bit = uint32_t{1} << draw(rng, 0, rows - 1);
    if (!(s & bit)) s |= bit, --k;
  }
  return s;
}

// Small matrices of every kind: without a cover, in two independent blocks, with rows that repeat another, rows without a
// column, equal columns, equal and zero costs, costs that differ by 2^-36 (1.5e-11) only.
Cover arbitrary(Rng& rng, int kind, int rows, int cols) {
  Cover c;
  c.rows = rows;
  const int widest = std::max(1, rows / (1 + draw(rng, 0, 2)));
  for (int j = 0; j < cols; ++j) {
    uint32_t s = some_rows(rng, rows, draw(rng, 1, widest));
    if (kind % 8 == 1 && rows >= 2) {  // two blocks
      const uint32_t low = (uint32_t{1} << (rows / 2)) - 1, part = j % 2 ? low : ~low & ((uint32_t{1} << rows) - 1);
      s = s & part ? s & part : part;
    }
    if (kind % 8 == 2 && rows >= 2) s = (s & ~2u) | (s & 1u) << 1, s = s ? s : 3u;  // row 1 repeats row 0
    if (kind % 8 == 3 && rows >= 2) s = s & ~1u ? s & ~1u : 2u;                     // row 0 has no column
    if (kind % 8 == 4 && j % 3 == 2) s = c.cols[static_cast<size_t>(j - 1)];        // equal columns
    c.cols.push_back(s);
  }
  if (kind % 8 == 5) {  // a cover for sure
    for (int i = 0; i < rows && i < cols; ++i) c.cols[static_cast<size_t>(i)] = uint32_t{1} << i;
  }
  const int costs = draw(rng, 0, 4);
  c.exponent = costs == 1 ? -36 : draw(rng, -3, 3);
  for (int j = 0; j < cols; ++j) {
    c.units.push_back(costs == 0   ? 7
                      : costs == 1 ? (1LL << 36) * draw(rng, 1, 3) + draw(rng, -2, 2)
                      : costs == 2 ? draw(rng, 0, 1)
                      : costs == 3 ? draw(rng, 0, 1000000)
                                   : draw(rng, 1, 9) * static_cast<long long>(std::popcount(c.cols[static_cast<size_t>(j)])));
  }
  finish(c);
  return c;
}

// What the guard lets through: single rows so that there is a cover, the other columns in three rows or more.
Cover dense(Rng& rng, int rows, int cols, int exponent, bool singles = true) {
  Cover c;
  c.rows = rows;
  c.exponent = exponent;
  for (int j = 0; j < cols; ++j) {
    const bool one = singles && j < rows;
    const int k = one ? 1 : draw(rng, std::min(3, rows), std::max(3, rows / 2));
    c.cols.push_back(one ? uint32_t{1} << j : some_rows(rng, rows, k));
    c.units.push_back(one ? draw(rng, 50, 130) : draw(rng, 70, 160) + 10 * k);
  }
  finish(c);
  return c;
}

ExactCoverInstance read(const Cover& c, int broken = 0) {
  ExactCoverInstance in;
  const char* reason = "";
  long long looked = 0;
  const bool ok = exact_cover_read(c.m, false, &in, &reason, &looked, broken);
  if (!ok) std::printf("  not read: %s\n", reason);
  REQUIRE(ok);
  return in;
}

// The module's cost of a cover against the generator's.
bool same_cost(const Cover& c, const ExactCoverInstance& in, uint64_t cost, long long units) {
  return std::ldexp(static_cast<double>(cost), in.exponent) == c.value(units);  // both below 2^53 here
}

// Whether the whole enumeration gave the optimum of the oracle.
bool right(const Cover& c, const ExactCoverInstance& in, const ExactCoverResult& r, long long best) {
  if (r.end != ExactCoverEnd::Complete || r.has_cover != (best != kNone)) return false;
  return !r.has_cover || (cost_of(c, r.columns) == best && same_cost(c, in, r.cost, best));
}

ExactCoverCounts since(const ExactCoverCounts& c0) {
  ExactCoverCounts c = exact_cover_counts();
  c.looked -= c0.looked, c.tried -= c0.tried, c.optimal -= c0.optimal, c.infeasible -= c0.infeasible;
  c.capped -= c0.capped, c.stopped -= c0.stopped, c.refused -= c0.refused;
  return c;
}

}  // namespace

// ---- the enumeration ----------------------------------------------------------------------------------------------

TEST(exact_cover_against_every_subset) {
  Rng rng(1);
  int infeasible = 0;
  const int count = 4000;
  for (int i = 0; i < count; ++i) {
    const Cover c = arbitrary(rng, i, draw(rng, 1, 9), draw(rng, 1, 12));
    const long long best = best_of_subsets(c);
    CHECK_EQ(best, best_by_rows(c));  // the oracles agree
    infeasible += best == kNone;
    const ExactCoverInstance in = read(c);
    uint64_t last = std::numeric_limits<uint64_t>::max();
    ExactCoverOptions o;
    o.accept = [&](const std::vector<Index>& columns, uint64_t cost) {
      CHECK(cost < last);
      last = cost;
      const long long units = cost_of(c, columns);
      CHECK(units != kNone && same_cost(c, in, cost, units));
      const ExactCoverPoint p = exact_cover_point(c.m, columns, cost, in.exponent);
      CHECK(!p.reason && p.objective == c.value(units) && p.lower == p.objective);
      CHECK_EQ(c.m.violation(p.x).max(), 0.0);
      return true;
    };
    const ExactCoverResult r = exact_cover_search(in, o);
    CHECK(right(c, in, r, best));
    CHECK(r.states > 0 && r.words > 0 && r.bytes > 0);
  }
  std::printf("  %d models, %d without a cover\n", count, infeasible);
  CHECK(infeasible > count / 20 && infeasible < count * 19 / 20);
}

// The last word of the bitsets full, one short and one over.
TEST(exact_cover_word_ends) {
  Rng rng(2);
  const int count = milp_test::sanitized_count(12, 6);
  for (const int cols : {1, 2, 63, 64, 65, 127, 128, 129, 191, 192, 193}) {
    for (int i = 0; i < count; ++i) {
      const Cover c = arbitrary(rng, i, draw(rng, 2, 12), cols);
      const ExactCoverInstance in = read(c);
      CHECK(right(c, in, exact_cover_search(in, {}), best_by_rows(c)));
    }
  }
}

// 63 rows, the most there can be, and 64, which are refused: the last bit of the rows' masks.
TEST(exact_cover_most_rows) {
  for (const int rows : {62, 63, 64}) {
    ModelBuilder b;
    for (int i = 0; i < rows; ++i) b.add_row("r" + std::to_string(i), 1.0, 1.0);
    auto column = [&](int from, int to, double cost) {
      const Index j = b.add_col("x" + std::to_string(b.model().num_cols()), cost, 0.0, 1.0, VarType::Binary);
      for (int i = from; i < to; ++i) b.add_coef(i, j, 1.0);
    };
    // Four blocks of rows, each by one column of cost 5 or by two halves, of cost 3 each in blocks 0 and 2, 2 in the others.
    const int ends[] = {0, 16, 32, 48, rows};
    for (int k = 0; k < 4; ++k) {
      const int middle = (ends[k] + ends[k + 1]) / 2;
      column(ends[k], ends[k + 1], 5.0);
      column(ends[k], middle, k % 2 ? 2.0 : 3.0);
      column(middle, ends[k + 1], k % 2 ? 2.0 : 3.0);
    }
    column(0, rows, 19.0);
    const Model m = b.build();
    ExactCoverInstance in;
    const char* reason = "";
    long long looked = 0;
    CHECK_EQ(exact_cover_read(m, false, &in, &reason, &looked), rows <= 63);
    if (rows > 63) {
      CHECK_EQ(looked, 0);
      continue;
    }
    const ExactCoverResult r = exact_cover_search(in, {});
    CHECK(r.end == ExactCoverEnd::Complete && r.columns == (std::vector<Index>{0, 4, 5, 6, 10, 11}));
    const ExactCoverPoint p = exact_cover_point(m, r.columns, r.cost, in.exponent);
    CHECK(!p.reason);
    CHECK_EQ(p.objective, 18.0);
  }
}

// The control of the tests above: each step of the proof left out must give a wrong answer that they see.
TEST(exact_cover_broken_proofs_are_seen) {
  for (int broken = 0; broken <= 4; ++broken) {
    Rng rng(3);
    int wrong = 0, lost = 0;
    const int count = 800;
    for (int i = 0; i < count; ++i) {
      const Cover c = arbitrary(rng, i, draw(rng, 3, 9), draw(rng, 6, 12));
      const long long best = best_of_subsets(c);
      const ExactCoverInstance in = read(c, broken);
      ExactCoverOptions o;
      o.broken = broken;
      if (broken == 4) o.limits.states = 5;
      // The optimum as the witness: named exactly when a step drops it.
      for (uint32_t s = 1; s < uint32_t{1} << c.cols.size() && o.witness.empty() && best != kNone; ++s) {
        std::vector<Index> columns;
        for (size_t j = 0; j < c.cols.size(); ++j) {
          if (s >> j & 1) columns.push_back(static_cast<Index>(j));
        }
        if (cost_of(c, columns) == best) o.witness = columns;
      }
      const ExactCoverResult r = exact_cover_search(in, o);
      const bool ok = broken == 2 ? r.has_cover == (best != kNone) && (!r.has_cover || cost_of(c, r.columns) == best)
                                  : right(c, in, r, best);
      wrong += !ok;
      lost += r.lost != nullptr;
      if (broken == 0) CHECK(ok && !r.lost);
      if (broken == 1 || broken == 3) CHECK_EQ(r.lost != nullptr, !ok);
    }
    std::printf("  proof step %d left out: %d of %d wrong, the optimum seen to be dropped in %d\n", broken, wrong, count, lost);
    CHECK_EQ(wrong > 0, broken != 0);
  }
}

// ---- costs --------------------------------------------------------------------------------------------------------

TEST(exact_cover_costs_are_exact) {
  std::vector<uint64_t> u;
  int e = 0;
  // 0.1 is 3602879701896397 * 2^-55, 0.3 is 5404319552844595 * 2^-54, 1 + 2^-52 the next double above 1.
  CHECK(!exact_cover_costs({0.1, 0.3, 0.0, 1.0}, 3, &u, &e));
  CHECK_EQ(e, -55);
  CHECK(u == (std::vector<uint64_t>{3602879701896397u, 10808639105689190u, 0u, uint64_t{1} << 55}));
  CHECK(!exact_cover_costs({1.0, 1.0 + 0x1p-52}, 2, &u, &e));
  CHECK(e == -52 && u[1] == u[0] + 1);
  CHECK(!exact_cover_costs({0.0, 0.0}, 2, &u, &e));
  CHECK(e == 0 && u == (std::vector<uint64_t>{0, 0}));
  CHECK(!exact_cover_costs({48.0, 80.0}, 2, &u, &e));
  CHECK(e == 4 && u == (std::vector<uint64_t>{3, 5}));
  CHECK(!exact_cover_costs({0x1p400, 0x3p400}, 2, &u, &e));
  CHECK(e == 400 && u == (std::vector<uint64_t>{1, 3}));
  // The largest cost times the rows stays below 2^63.
  const double big = 0x1p62;
  CHECK(!exact_cover_costs({1.0, big}, 1, &u, &e) && u[1] == uint64_t{1} << 62);
  CHECK(exact_cover_costs({1.0, big}, 2, &u, &e));
  CHECK(!exact_cover_costs({1.0, 0x1p61}, 3, &u, &e));
  CHECK(exact_cover_costs({1.0, 0x1p61}, 4, &u, &e));
  CHECK(exact_cover_costs({1.0, 0x1p63}, 1, &u, &e));
  CHECK(!exact_cover_costs({big}, 63, &u, &e) && e == 62);  // alone it is one unit
  // No unit in 64 bits, no normal number, no cost at all.
  CHECK(!exact_cover_costs({0.1, 100.0}, 1, &u, &e));
  CHECK(exact_cover_costs({0.1, 1e6}, 1, &u, &e));  // a unit of 2^-55, and 1e6 is above 2^63 of those
  CHECK(exact_cover_costs({1e-300, 1.0}, 1, &u, &e));
  CHECK(exact_cover_costs({1e-300}, 1, &u, &e));
  CHECK(exact_cover_costs({1e300}, 1, &u, &e));
  CHECK(exact_cover_costs({5e-324}, 1, &u, &e));
  CHECK(exact_cover_costs({-1.0}, 1, &u, &e));
  CHECK(exact_cover_costs({kInf}, 1, &u, &e));
  CHECK(exact_cover_costs({std::nan("")}, 1, &u, &e));
  CHECK(!exact_cover_costs({-0.0}, 1, &u, &e) && u[0] == 0);
  // The bound is rounded down, never up: 2^53 + 1 and + 3 lie between two doubles, 2^63 - 1 below one.
  CHECK_EQ(exact_cover_lower((uint64_t{1} << 53) + 1, 0), 0x1p53);
  CHECK_EQ(exact_cover_lower((uint64_t{1} << 53) + 3, 0), 0x1p53 + 2.0);
  CHECK_EQ(exact_cover_lower((uint64_t{1} << 63) - 1, 0), 0x1p63 - 1024.0);
  CHECK_EQ(exact_cover_lower(0, -40), 0.0);
  CHECK_EQ(exact_cover_lower(3, -1), 1.5);
}

// Two covers 2^-40 (9.1e-13) apart, the dearer one first in every order but that of the exact cost.
TEST(exact_cover_near_tie) {
  for (const int better : {0, 1}) {
    Cover c;
    c.rows = 6;
    c.exponent = -40;
    c.cols = {7, 56, 7, 56, 63, 63};
    const long long one = 1LL << 40;
    c.units = {one, one, one, one, 2 * one, 2 * one};
    c.units[better ? 5 : 3] -= 1;
    finish(c);
    CHECK_EQ(best_of_subsets(c), 2 * one - 1);
    const ExactCoverInstance in = read(c);
    CHECK(right(c, in, exact_cover_search(in, {}), 2 * one - 1));
    const milp_test::ScopedEnv env("MILP_EXACT_COVER", "1");
    SolverParams p;
    p.verbosity = 0;
    p.time_limit = 20.0;
    const SolveResult r = solve(c.m, p);
    CHECK(r.status == Status::Optimal);
    CHECK_EQ(r.objective, c.value(2 * one - 1));
    CHECK_EQ(r.bound, c.value(2 * one - 1));
  }
}

// ---- every early exit ---------------------------------------------------------------------------------------------

TEST(exact_cover_stops_at_every_place) {
  Rng rng(4);
  for (int i = 0; i < 12; ++i) {
    const Cover c = i % 3 == 2 ? arbitrary(rng, 3, 8, 70) : dense(rng, 10, 70 + i, 0);
    const long long best = best_by_rows(c);
    const ExactCoverInstance in = read(c);
    const ExactCoverResult whole = exact_cover_search(in, {});
    CHECK(right(c, in, whole, best));
    // Whatever ends it early: never Complete, at most a cover, and that one no better than the optimum.
    auto partial = [&](const ExactCoverResult& r, ExactCoverEnd end) {
      CHECK(r.end == end);
      if (r.has_cover) CHECK(cost_of(c, r.columns) >= best && cost_of(c, r.columns) != kNone && best != kNone);
      else CHECK(r.columns.empty());
    };
    const long long step = std::max(1LL, whole.states / milp_test::sanitized_count(200, 10));
    for (long long n = 1; n < whole.states; n += step) {
      ExactCoverOptions o;
      o.limits.states = n;
      const ExactCoverResult r = exact_cover_search(in, o);
      partial(r, ExactCoverEnd::States);
      CHECK_EQ(r.states, n);
    }
    ExactCoverOptions o;
    o.limits.states = whole.states;
    CHECK(right(c, in, exact_cover_search(in, o), best));
    for (long long w = 0; w < whole.words; w += 1 + whole.words / 50) {  // the set-up's included
      o = {};
      o.limits.words = w;
      const ExactCoverResult r = exact_cover_search(in, o);
      if (r.end != ExactCoverEnd::Complete) partial(r, ExactCoverEnd::Words);
      else CHECK(right(c, in, r, best));
      if (w < whole.words / 2) CHECK(r.end == ExactCoverEnd::Words);
    }
    o = {};
    o.limits.bytes = whole.bytes - 1;
    const ExactCoverResult none = exact_cover_search(in, o);
    partial(none, ExactCoverEnd::Memory);
    CHECK(none.bytes == 0 && none.states == 0 && none.words == 0);
    o.limits.bytes = whole.bytes;
    CHECK(right(c, in, exact_cover_search(in, o), best));
    // The caller's stop at its k-th question, until there is no k-th question.
    long long asked = 0;
    for (long long k = 1;; ++k) {
      asked = 0;
      o = {};
      o.stop = [&] { return ++asked == k; };
      const ExactCoverResult r = exact_cover_search(in, o);
      if (asked < k) {
        CHECK(right(c, in, r, best));
        break;
      }
      partial(r, ExactCoverEnd::Stopped);
    }
    CHECK(asked >= 1 + whole.states / ExactCoverOptions::kPoll);
    // A cover that the caller refuses is none, and nothing is proven.
    if (best == kNone) continue;
    int covers = 0;
    o = {};
    o.accept = [&](const std::vector<Index>&, uint64_t) { return ++covers < 2; };
    const ExactCoverResult r = exact_cover_search(in, o);
    if (covers == 2) partial(r, ExactCoverEnd::Refused);
    covers = 1;
    partial(exact_cover_search(in, o), ExactCoverEnd::Refused);
  }
}

TEST(exact_cover_work_is_counted) {
  Rng rng(5);
  const Cover c = dense(rng, 12, 300, 0);
  const ExactCoverInstance in = read(c);
  const long long w0 = work::now();
  const ExactCoverResult r = exact_cover_search(in, {});
  const long long w = work::now() - w0;
  CHECK(w >= r.states && w <= r.states + r.words);
  CHECK_EQ(exact_cover_search(in, {}).words, r.words);
}

TEST(exact_cover_known_covers) {
  Rng rng(6);
  for (int i = 0; i < 40; ++i) {
    const Cover c = dense(rng, 9, 80, 0);
    const ExactCoverInstance in = read(c);
    const long long best = best_by_rows(c);
    const ExactCoverResult whole = exact_cover_search(in, {});
    // The single rows, and the optimum itself: nothing better is found, and it stays.
    ExactCoverOptions o;
    for (Index j = 0; j < 9; ++j) o.start.push_back(j), o.start_cost += in.cost[static_cast<size_t>(j)];
    CHECK(right(c, in, exact_cover_search(in, o), best));
    o.start = whole.columns;
    o.start_cost = whole.cost;
    o.accept = [](const std::vector<Index>&, uint64_t) { return false; };
    const ExactCoverResult r = exact_cover_search(in, o);
    CHECK(right(c, in, r, best) && r.columns == whole.columns && r.states <= whole.states);
  }
}

// A point's columns: ones and zeros within 1e-6, every row once, else none.
TEST(exact_cover_columns_of_a_point) {
  Cover c;
  c.rows = 4;
  c.cols = {3, 12, 15, 1, 6};
  c.units = {1, 1, 3, 1, 1};
  finish(c);
  const ExactCoverInstance in = read(c);
  CHECK(exact_cover_columns(in, {1, 1, 0, 0, 0}) == (std::vector<Index>{0, 1}));
  CHECK(exact_cover_columns(in, {1 - 1e-7, 1 + 1e-7, 1e-7, -1e-7, 0}) == (std::vector<Index>{0, 1}));
  for (const std::vector<double>& x :
       {std::vector<double>{}, {1, 1}, {1, 1, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}, {1, 1, 1, 0, 0}, {1, 1, 0, 1, 0},
        {1, 1 - 1e-4, 0, 0, 0}, {1, 1, 1e-4, 0, 0}, {1, 1, std::nan(""), 0, 0}, {std::nan(""), 1, 0, 0, 0}, {1, kInf, 0, 0, 0}}) {
    CHECK(exact_cover_columns(in, x).empty());
  }
  // What the model itself refuses: no cover, a column twice or unknown, another cost.
  const uint64_t two = in.cost[0] + in.cost[1];
  CHECK(!exact_cover_point(c.m, {0, 1}, two, in.exponent).reason);
  CHECK(exact_cover_point(c.m, {0, 1}, two + 1, in.exponent).reason);
  CHECK(exact_cover_point(c.m, {0}, in.cost[0], in.exponent).reason);
  CHECK(exact_cover_point(c.m, {0, 1, 3}, two + in.cost[3], in.exponent).reason);
  CHECK(exact_cover_point(c.m, {0, 0}, 2 * in.cost[0], in.exponent).reason);
  CHECK(exact_cover_point(c.m, {0, 7}, two, in.exponent).reason);
}

// ---- what is read from a model ------------------------------------------------------------------------------------

TEST(exact_cover_reads_set_partitions_only) {
  Rng rng(7);
  const Cover c = dense(rng, 8, 40, -2);
  auto reads = [](const Model& m, bool guard = true) {
    ExactCoverInstance in;
    const char* reason = "";
    long long looked = 0;
    const bool ok = exact_cover_read(m, guard, &in, &reason, &looked);
    CHECK_EQ(ok, *reason == '\0');
    if (!ok) CHECK_EQ(in.cols(), 0);
    return ok;
  };
  CHECK(reads(c.m));
  const double up = std::nextafter(1.0, 2.0), down = std::nextafter(1.0, 0.0);
  const std::vector<std::pair<const char*, std::function<void(Model&)>>> changes = {
      {"maximize", [](Model& m) { m.sense = ObjSense::Maximize; }},
      {"constant", [](Model& m) { m.obj_offset = 1e-300; }},
      {"side above", [&](Model& m) { m.row_ub[3] = up; }},
      {"side below", [&](Model& m) { m.row_lb[3] = down; }},
      {"at most one", [](Model& m) { m.row_lb[3] = -kInf; }},
      {"at least one", [](Model& m) { m.row_ub[3] = kInf; }},
      {"two", [](Model& m) { m.row_lb[3] = m.row_ub[3] = 2.0; }},
      {"NaN side", [](Model& m) { m.row_lb[3] = std::nan(""); }},
      {"upper bound", [](Model& m) { m.col_ub[5] = 2.0; }},
      {"upper bound near 1", [&](Model& m) { m.col_ub[5] = down; }},
      {"lower bound", [](Model& m) { m.col_lb[5] = -1.0; }},
      {"lower bound near 0", [](Model& m) { m.col_lb[5] = 1e-300; }},
      {"fixed at 1", [](Model& m) { m.col_lb[5] = 1.0; }},
      {"fixed at 0", [](Model& m) { m.col_ub[5] = 0.0; }},
      {"continuous", [](Model& m) { m.col_type[5] = VarType::Continuous; }},
      {"semi-continuous", [](Model& m) { m.col_type[5] = VarType::SemiContinuous; }},
      {"semi-integer", [](Model& m) { m.col_type[5] = VarType::SemiInteger; }},
      {"cost", [](Model& m) { m.obj[5] = -1e-300; }},
      {"no cost", [](Model& m) { m.obj[5] = std::nan(""); }},
      {"infinite cost", [](Model& m) { m.obj[5] = kInf; }},
      {"tiny cost", [](Model& m) { m.obj[5] = 1e-310; }},
      {"entry above", [&](Model& m) { m.A.value[20] = up; }},
      {"entry below", [&](Model& m) { m.A.value[20] = down; }},
      {"entry -1", [](Model& m) { m.A.value[20] = -1.0; }},
      {"stored zero", [](Model& m) { m.A.value[20] = 0.0; }},
      {"entry twice", [](Model& m) { m.A.index[20] = m.A.index[21]; }},
      {"entry outside", [](Model& m) { m.A.index[20] = 8; }},
      {"negative row", [](Model& m) { m.A.index[20] = -1; }},
      {"objectives", [](Model& m) { m.objectives.emplace_back(); }},
      {"quadratic", [](Model& m) { m.add_q(1, 0, 1.0); }},
      {"quadratic row", [](Model& m) { m.add_qrow(0, 1, 0, 1.0); }},
      {"SOS", [](Model& m) { m.sos.emplace_back(); }},
      {"indicator", [](Model& m) { m.indicators.emplace_back(); }},
  };
  const Index j = 12;  // the column of entries 20 and 21 (columns 0 to 7 are single rows, the others three or four)
  CHECK(c.m.A.begin(j - 2) <= 20 && c.m.A.end(j) > 21);
  for (const auto& [name, change] : changes) {
    for (const bool guard : {false, true}) {
      Model m = c.m;
      change(m);
      if (reads(m, guard)) std::printf("  read with another %s\n", name);
      CHECK(!reads(m, guard));
    }
  }
  // Another row; a column without a row; no rows; no columns.
  ModelBuilder b;
  for (int i = 0; i < 4; ++i) b.add_row("r" + std::to_string(i), 1.0, 1.0);
  for (int k = 0; k < 5; ++k) {
    b.add_col("x" + std::to_string(k), 1.0, 0.0, 1.0, VarType::Binary);
    for (int i = 0; i < 3; ++i) b.add_coef((i + k) % 4, k, 1.0);
  }
  ModelBuilder more = b, empty = b;
  CHECK(reads(b.build()));
  const Index row = more.add_row("knapsack", -kInf, 3.0);
  more.add_coef(row, 0, 1.0);
  CHECK(!reads(more.build()));
  empty.add_col("y", 1.0, 0.0, 1.0, VarType::Binary);
  CHECK(!reads(empty.build()));
  CHECK(!reads(Model{}));
}

// The guard: sizes before anything is looked at, then the share of columns in three rows or more. Without it they are read.
TEST(exact_cover_guard) {
  auto shape = [](int cols, int wide) {  // the first `wide` columns in three rows, the others in two
    ModelBuilder b;
    for (int i = 0; i < 12; ++i) b.add_row("r" + std::to_string(i), 1.0, 1.0);
    for (int j = 0; j < cols; ++j) {
      b.add_col("x" + std::to_string(j), 1.0 + j % 7, 0.0, 1.0, VarType::Binary);
      for (int k = 0; k < (j < wide ? 3 : 2); ++k) b.add_coef((j + k * (1 + j % 3)) % 12, j, 1.0);
    }
    return b.build();
  };
  auto looked = [](const Model& m, bool guard) {
    ExactCoverInstance in;
    const char* reason = "";
    long long n = -1;
    return exact_cover_read(m, guard, &in, &reason, &n) ? -1 : n;
  };
  CHECK_EQ(looked(shape(6400, 6400), true), -1);
  CHECK_EQ(looked(shape(6401, 6401), true), 0);
  CHECK_EQ(looked(shape(6401, 6401), false), -1);
  CHECK_EQ(looked(shape(100, 50), true), -1);
  CHECK_EQ(looked(shape(101, 51), true), -1);
  CHECK_EQ(looked(shape(101, 50), true), 12 + 101);  // no entry looked at
  CHECK_EQ(looked(shape(101, 50), false), -1);
}

// ---- whole solves -------------------------------------------------------------------------------------------------

namespace {

SolverParams quiet(int threads = 1, bool det = true) {
  SolverParams p;
  p.verbosity = 0;
  p.threads = threads;
  p.deterministic = det;
  p.time_limit = 60.0;
  p.mem_limit_mb = milp_test::kTestMemLimitMb;
  return p;
}

// A result that may be returned, judged by the optimum: a point of the model, a bound that holds, a verdict that is so.
bool holds(const Cover& c, const SolveResult& r, long long best, const SolverParams& p) {
  const double v = best == kNone ? kInf : c.value(best);
  if (r.status == Status::Infeasible) return best == kNone && !r.has_solution;
  if (r.has_solution) {
    if (best == kNone || c.m.violation(r.x).max() > 1e-6 || r.objective < v - 1e-6 * (1.0 + v)) return false;
  }
  if (is_finite(r.bound) && r.bound > v + 1e-9 * (1.0 + std::abs(v))) return false;
  if (r.status != Status::Optimal) return true;
  return r.has_solution && r.objective - v <= std::max(p.mip_abs_gap, p.mip_rel_gap * std::abs(v)) + 1e-6 * (1.0 + v);
}

}  // namespace

TEST(exact_cover_solves_against_the_optimum) {
  Rng rng(8);
  const ExactCoverCounts c0 = exact_cover_counts();
  const int count = milp_test::sanitized_count(60, 6);
  int infeasible = 0;
  for (int i = 0; i < count; ++i) {
    // One in four without the single rows and with few columns: most of those have no cover.
    const Cover c = i % 4 == 3 ? dense(rng, draw(rng, 9, 14), draw(rng, 20, 45), draw(rng, -20, 4), false)
                               : dense(rng, draw(rng, 6, 14), draw(rng, 30, 200), draw(rng, -20, 4));
    const long long best = best_by_rows(c);
    infeasible += best == kNone;
    const SolverParams p = quiet(1 + i % 3, i % 2 == 0);
    const ExactCoverCounts before = exact_cover_counts();
    milp_test::ScopedEnv env("MILP_EXACT_COVER", "0");
    const SolveResult off = solve(c.m, p);
    CHECK(holds(c, off, best, p));
    CHECK_EQ(since(before).looked, 0);  // off: not even a look
    env.set("MILP_EXACT_COVER", "1");
    const SolveResult r = solve(c.m, p);
    const ExactCoverCounts n = since(before);
    CHECK(n.looked == 1 && n.tried == 1 && n.optimal == (best != kNone) && n.infeasible == (best == kNone));
    CHECK(r.status == (best == kNone ? Status::Infeasible : Status::Optimal));
    CHECK_EQ(r.stats.nodes, 0);
    CHECK_EQ(r.stats.lp_iterations, 0);
    CHECK(r.stats.work > 0);
    if (best == kNone) {
      CHECK(!r.has_solution);
      continue;
    }
    CHECK(r.has_solution && !r.gap_open);
    CHECK_EQ(c.m.violation(r.x).max(), 0.0);
    CHECK_EQ(r.objective, c.value(best));
    CHECK_EQ(r.bound, c.value(best));
  }
  const ExactCoverCounts n = since(c0);
  std::printf("  %d models, %d without a cover; %lld optimal, %lld infeasible\n", count, infeasible, n.optimal, n.infeasible);
  CHECK(n.optimal > count / 4 && n.infeasible > count / 12);
}

// Nothing set, or set to nothing, is 1 (T-0802): the same solve in every field, the answer the enumeration's; 0 is off,
// without even a look at the model.
TEST(exact_cover_default) {
  Rng rng(802);
  for (int i = 0; i < 12; ++i) {
    const Cover c = dense(rng, 12, 160, -3, i % 4 != 3);
    const long long best = best_by_rows(c);
    const SolverParams p = quiet();
    milp_test::ScopedEnv env("MILP_EXACT_COVER", "1");
    const SolveResult set = solve(c.m, p);
    for (const char* value : {static_cast<const char*>(nullptr), ""}) {
      env.set("MILP_EXACT_COVER", value);
      const ExactCoverCounts before = exact_cover_counts();
      const SolveResult r = solve(c.m, p);
      const ExactCoverCounts n = since(before);
      CHECK(n.looked == 1 && n.tried == 1 && n.optimal + n.infeasible == 1);
      CHECK(r.status == (best == kNone ? Status::Infeasible : Status::Optimal) && holds(c, r, best, p));
      CHECK(r.status == set.status && r.objective == set.objective && r.bound == set.bound && r.x == set.x);
      CHECK_EQ(r.stats.nodes, 0);
      CHECK_EQ(r.stats.work, set.stats.work);
    }
    env.set("MILP_EXACT_COVER", "0");
    const ExactCoverCounts before = exact_cover_counts();
    CHECK(holds(c, solve(c.m, p), best, p));
    CHECK_EQ(since(before).looked, 0);
  }
}

// The control of the whole solves: the proof broken on purpose must give answers that the oracle calls wrong.
TEST(exact_cover_broken_proofs_give_wrong_answers) {
  const milp_test::ScopedEnv env("MILP_EXACT_COVER", "1");
  for (int broken = 0; broken <= 4; ++broken) {
    const milp_test::ScopedEnv how("MILP_DEBUG_EXACT_COVER", std::to_string(broken).c_str());
    milp_test::ScopedEnv cap;
    if (broken == 4) cap.set("MILP_DEBUG_EXACT_COVER_STATES", "20");
    Rng rng(9);
    int wrong = 0;
    const int count = 60;
    for (int i = 0; i < count; ++i) {
      // Costs in thousandths of a thousandth: what rounding to 1/1000 loses is more than the gap asked for.
      Cover c = dense(rng, 10, 80, 0);
      if (broken == 2) {
        c.exponent = -14;
        for (long long& u : c.units) u = draw(rng, 1, 12);
        finish(c);
      }
      const long long best = best_by_rows(c);
      SolverParams p = quiet();
      p.mip_rel_gap = 0.0;
      const SolveResult r = solve(c.m, p);
      wrong += r.status == Status::Infeasible || (r.status == Status::Optimal && r.objective > c.value(best) + 1e-9);
    }
    std::printf("  proof step %d left out: %d of %d wrong\n", broken, wrong, count);
    CHECK_EQ(wrong > 0, broken != 0);
  }
}

// Past a cap the ordinary solve answers, and its search is the one without the attempt: nothing of the enumeration is kept
// as proven, and the search is not told of the cover found.
TEST(exact_cover_cap_goes_on) {
  Rng rng(10);
  int capped = 0;
  for (int i = 0; i < 16; ++i) {
    const Cover c = dense(rng, 12, 160, -3, i % 4 != 3);
    const long long best = best_by_rows(c);
    const SolverParams p = quiet(1 + i % 2, i % 4 < 2);
    milp_test::ScopedEnv env("MILP_EXACT_COVER", "0");
    const SolveResult off = solve(c.m, p);
    env.set("MILP_EXACT_COVER", "1");
    for (const char* states : {"1", "3", "14", "40"}) {
      const milp_test::ScopedEnv cap("MILP_DEBUG_EXACT_COVER_STATES", states);
      const ExactCoverCounts before = exact_cover_counts();
      const SolveResult r = solve(c.m, p);
      const ExactCoverCounts n = since(before);
      CHECK(n.tried == 1 && n.optimal + n.infeasible + n.capped == 1);
      CHECK(holds(c, r, best, p));
      CHECK(r.status == (best == kNone ? Status::Infeasible : Status::Optimal));
      if (n.capped == 0 || !p.deterministic) continue;
      ++capped;
      CHECK(r.stats.nodes == off.stats.nodes && r.stats.lp_iterations == off.stats.lp_iterations);
      CHECK(r.stats.work > off.stats.work);
    }
  }
  std::printf("  %d deterministic solves past a cap\n", capped);
  CHECK(capped > 10);
}

// The cover found before a cap is not lost where the ordinary solve ends with a worse point or with none. The cap is one
// partial cover short of the whole enumeration: its cover is then a good one, and nothing is proven.
TEST(exact_cover_cap_keeps_the_cover) {
  Rng rng(15);
  const milp_test::ScopedEnv env("MILP_EXACT_COVER", "1");
  int kept = 0, capped = 0;
  for (int i = 0; i < 6; ++i) {
    const Cover c = dense(rng, 14, 300, -3);
    const long long best = best_by_rows(c);
    const ExactCoverInstance in = read(c);
    ExactCoverOptions options;
    options.limits.states = exact_cover_search(in, options).states - 1;
    const ExactCoverResult part = exact_cover_search(in, options);
    CHECK(part.end == ExactCoverEnd::States && part.has_cover);
    const double left = std::ldexp(static_cast<double>(part.cost), in.exponent);
    const milp_test::ScopedEnv cap("MILP_DEBUG_EXACT_COVER_STATES", std::to_string(options.limits.states).c_str());
    SolverParams p = quiet();
    const SolveResult whole = solve(c.m, p);
    CHECK(whole.status == Status::Optimal && holds(c, whole, best, p));
    for (int k = 2; k < 12; ++k) {
      p.work_limit = std::ldexp(static_cast<double>(whole.stats.work), -k);
      const ExactCoverCounts before = exact_cover_counts();
      const SolveResult r = solve(c.m, p);
      CHECK(holds(c, r, best, p));
      if (since(before).capped == 0) continue;  // the limit fell in the enumeration
      ++capped;
      CHECK(r.has_solution && r.objective <= left && r.bound <= r.objective);
      CHECK_EQ(c.m.objective_value(r.x), r.objective);
      CHECK_EQ(c.m.violation(r.x).max(), 0.0);
      const milp_test::ScopedEnv off("MILP_EXACT_COVER", "0");
      const SolveResult without = solve(c.m, p);
      kept += !without.has_solution || without.objective > r.objective;
    }
  }
  std::printf("  %d solves past a cap, %d of them better than the ordinary solve\n", capped, kept);
  CHECK(kept > 0);
}

// exact_cover_keep alone: which point and which bound are returned, and what a cover says of a verdict it refutes.
TEST(exact_cover_keep_cases) {
  ExactCoverPoint known;
  known.x = {1.0, 0.0};
  known.objective = 10.0;
  known.lower = 10.0;
  const auto result = [](Status status, double objective, double bound) {
    SolveResult r;
    r.status = status;
    r.has_solution = is_finite(objective);
    r.objective = objective;
    r.bound = bound;
    if (r.has_solution) r.x = {0.0, 1.0};
    return r;
  };
  // A point as good as the cover stays, and so does all else.
  for (const double objective : {9.0, 10.0}) {
    SolveResult r = result(Status::TimeLimit, objective, 8.0);
    CHECK(!exact_cover_keep(r, known) && r.x[1] == 1.0 && r.objective == objective && r.bound == 8.0);
  }
  SolveResult r = result(Status::Infeasible, kInf, kInf);
  CHECK(!exact_cover_keep(r, ExactCoverPoint{}) && r.status == Status::Infeasible && !r.has_solution);
  // A worse one, or none: the cover, with the status and the bound of the solve.
  for (const double objective : {11.0, kInf}) {
    r = result(Status::TimeLimit, objective, 8.0);
    CHECK(exact_cover_keep(r, known) && r.status == Status::TimeLimit && r.has_solution);
    CHECK(r.x == known.x && r.objective == 10.0 && r.bound == 8.0);
  }
  // Optimal within the gap asked for, and the cover a little better: the bound does not exclude it.
  r = result(Status::Optimal, 10.0 + 4e-9, 10.0 + 2e-9);
  CHECK(exact_cover_keep(r, known) && r.status == Status::Optimal && r.objective == 10.0 && r.bound == 10.0);
  // A verdict that the cover refutes.
  for (const Status status : {Status::Infeasible, Status::InfeasibleOrUnbounded, Status::Unbounded}) {
    r = result(status, kInf, kInf);
    CHECK(exact_cover_keep(r, known) && r.status == Status::NumericalError && r.x == known.x && !is_finite(r.bound));
  }
  r = result(Status::Optimal, 11.0, 11.0);
  CHECK(exact_cover_keep(r, known) && r.status == Status::NumericalError && r.objective == 10.0 && !is_finite(r.bound));
}

// The limits of the solve: the status of the limit, at most a cover, and no bound.
TEST(exact_cover_limits_of_the_solve) {
  Rng rng(11);
  const milp_test::ScopedEnv env("MILP_EXACT_COVER", "1");
  const Cover c = dense(rng, 14, 400, 0);
  const long long best = best_by_rows(c);
  SolverParams p = quiet();
  const SolveResult whole = solve(c.m, p);
  CHECK(whole.status == Status::Optimal);
  p.time_limit = 0.0;
  SolveResult r = solve(c.m, p);
  CHECK(r.status == Status::TimeLimit && !is_finite(r.bound) && holds(c, r, best, p));
  std::atomic<bool> flag{true};
  p = quiet();
  p.interrupt = &flag;
  r = solve(c.m, p);
  CHECK(r.status == Status::Interrupted && !is_finite(r.bound) && holds(c, r, best, p));
  // The work limit, anywhere: reached, the solve ends with it, and the same limit gives the same end.
  int stopped = 0;
  for (int k = 0; k < 40; ++k) {
    p = quiet();
    p.work_limit = static_cast<double>(whole.stats.work) * k / 40.0;
    const ExactCoverCounts before = exact_cover_counts();
    r = solve(c.m, p);
    CHECK(holds(c, r, best, p));
    CHECK(r.status == Status::IterationLimit || r.status == Status::Optimal);
    CHECK_EQ(since(before).stopped, r.status == Status::IterationLimit);
    if (r.status == Status::IterationLimit) CHECK(!is_finite(r.bound));
    stopped += r.status == Status::IterationLimit;
    const SolveResult again = solve(c.m, p);
    CHECK(again.status == r.status && again.x == r.x && again.stats.work == r.stats.work);
  }
  std::printf("  %d of 40 work limits reached\n", stopped);
  CHECK(stopped > 0);
  // Without deterministic mode the work limit is none, as documented.
  p = quiet(1, false);
  p.work_limit = 0.0;
  CHECK(solve(c.m, p).status == Status::Optimal);
  // A memory limit too low for the tables: not tried to the end, nothing allocated, the ordinary solve has its say.
  p = quiet();
  p.mem_limit_mb = 0;
  const ExactCoverCounts before = exact_cover_counts();
  r = solve(c.m, p);
  CHECK(holds(c, r, best, p));
  CHECK_EQ(since(before).capped, 1);
}

// The callback and the trace see each better cover; a callback that stops keeps the point it stopped on.
TEST(exact_cover_callback_and_trace) {
  Rng rng(12);
  const milp_test::ScopedEnv env("MILP_EXACT_COVER", "1");
  int covers = 0;
  for (int i = 0; i < 10; ++i) {
    const Cover c = dense(rng, 12, 150, -4);
    const long long best = best_by_rows(c);
    SolverParams p = quiet();
    p.trace_incumbents = true;
    double last = kInf;
    int calls = 0;
    std::vector<double> x;
    p.on_incumbent = [&](const std::vector<double>& point, double objective, double bound) {
      CHECK(objective < last && bound <= c.value(best) && c.m.violation(point).max() == 0.0);
      last = objective;
      x = point;
      ++calls;
      return false;
    };
    const SolveResult r = solve(c.m, p);
    CHECK(r.status == Status::Optimal && last == r.objective && x == r.x);
    CHECK(!r.incumbent_trace.empty() && r.incumbent_trace.back().last_objective == r.objective);
    CHECK_EQ(r.incumbent_trace.front().source, std::string("exact cover"));
    covers += calls;
    if (calls < 2) continue;
    int before_stop = 0;
    p.on_incumbent = [&](const std::vector<double>& point, double, double) {
      x = point;
      return ++before_stop >= 2;
    };
    const SolveResult s = solve(c.m, p);
    CHECK(s.status == Status::Interrupted && before_stop == 2 && s.has_solution && s.x == x);
    CHECK(holds(c, s, best, p) && !is_finite(s.bound));
  }
  std::printf("  %d covers reported by 10 solves\n", covers);
  CHECK(covers > 10);
}

TEST(exact_cover_starts) {
  Rng rng(13);
  const milp_test::ScopedEnv env("MILP_EXACT_COVER", "1");
  const Cover c = dense(rng, 10, 120, 0);
  const long long best = best_by_rows(c);
  std::vector<double> start(120, 0.0);
  std::fill_n(start.begin(), 10, 1.0);  // the single rows
  for (int kind = 0; kind < 4; ++kind) {
    std::vector<double> x = start;
    if (kind == 1) x = solve(c.m, quiet()).x;                              // the optimum
    if (kind == 2) x[0] = 0.0;                                             // no cover
    if (kind == 3) std::fill(x.begin() + 5, x.end(), std::nan(""));        // a part of one
    const ExactCoverCounts before = exact_cover_counts();
    const SolverParams p = quiet();
    const SolveResult r = solve(c.m, p, x);
    CHECK(r.status == Status::Optimal && holds(c, r, best, p));
    CHECK_EQ(since(before).tried, kind < 2);  // the others are completed by the ordinary solve
    if (kind == 1) CHECK(r.x == x);
    // A limit at once: the start is the answer.
    SolverParams now = quiet();
    now.time_limit = 0.0;
    const SolveResult s = solve(c.m, now, x);
    if (kind < 2) CHECK(s.status == Status::TimeLimit && s.has_solution && s.x == x && !is_finite(s.bound));
  }
}

// What the attempt does not handle goes to the ordinary solve before the model is looked at.
TEST(exact_cover_leaves_to_the_ordinary_solve) {
  Rng rng(14);
  const milp_test::ScopedEnv env("MILP_EXACT_COVER", "1");
  const Cover c = dense(rng, 10, 80, 0);
  const long long best = best_by_rows(c);
  const ExactCoverCounts c0 = exact_cover_counts();
  SolverParams p = quiet();
  p.duals = 2;
  SolveResult r = solve(c.m, p);
  CHECK(r.status == Status::Optimal && holds(c, r, best, p) && r.has_duals);
  p = quiet();
  p.node_limit = 0;
  CHECK(holds(c, solve(c.m, p), best, p));
  {
    const milp_test::ScopedEnv cutoff("MILP_CUTOFF", "1e9");
    p = quiet();
    CHECK(holds(c, solve(c.m, p), best, p));
  }
  {
    const milp_test::ScopedEnv only("MILP_PRESOLVE_ONLY", "1");
    CHECK(solve(c.m, quiet()).status == Status::Unknown);
  }
  CHECK_EQ(since(c0).looked, 0);
  // The stages of several objectives are solves of a solve.
  Model two = c.m;
  Objective o;
  o.cols = {0};
  o.coefs = {1.0};
  o.priority = -1;
  two.objectives.push_back(o);
  CHECK(solve(two, quiet()).status == Status::Optimal);
  CHECK_EQ(since(c0).looked, 0);
}

// Edges and single rows, an odd number of rows: one single row at 100 and a perfect matching of the others at 1 each. The
// LP with its cuts settles it; the enumeration does not within its cap, so the guard keeps it away.
TEST(exact_cover_odd_matchings) {
  const milp_test::ScopedEnv env("MILP_EXACT_COVER", "1");
  for (const int n : {15, 19, 21}) {
    ModelBuilder b;
    for (int i = 0; i < n; ++i) b.add_row("r" + std::to_string(i), 1.0, 1.0);
    for (int i = 0; i < n; ++i) b.add_coef(i, b.add_col("s" + std::to_string(i), 100.0, 0.0, 1.0, VarType::Binary), 1.0);
    for (int i = 0; i < n; ++i) {
      for (int k = i + 1; k < n; ++k) {
        const Index col = b.add_col("e" + std::to_string(i) + "_" + std::to_string(k), 1.0, 0.0, 1.0, VarType::Binary);
        b.add_coef(i, col, 1.0);
        b.add_coef(k, col, 1.0);
      }
    }
    const Model m = b.build();
    const ExactCoverCounts before = exact_cover_counts();
    const SolveResult r = solve(m, quiet());
    CHECK(r.status == Status::Optimal);
    CHECK_NEAR(r.objective, 100.0 + (n - 1) / 2, 1e-6);
    CHECK(since(before).looked == 1 && since(before).tried == 0);
    ExactCoverInstance in;
    const char* reason = "";
    long long looked = 0;
    REQUIRE(exact_cover_read(m, false, &in, &reason, &looked));
    ExactCoverOptions o;
    o.limits.states = milp_test::sanitized_count(1000000, 20);
    const ExactCoverResult s = exact_cover_search(in, o);
    CHECK(s.end == ExactCoverEnd::States);
    CHECK_EQ(s.states, o.limits.states);
  }
}

// Solves side by side give what they give alone.
TEST(exact_cover_solves_side_by_side) {
  Rng rng(15);
  const Cover c[3] = {dense(rng, 12, 200, 0), dense(rng, 13, 150, -5), dense(rng, 9, 100, 2)};
  const milp_test::ScopedEnv env("MILP_EXACT_COVER", "1");
  const SolverParams p = quiet();
  std::vector<SolveResult> alone, both(6);
  for (const Cover& q : c) alone.push_back(solve(q.m, p));
  std::vector<std::thread> t;
  for (size_t i = 0; i < 6; ++i) t.emplace_back([&, i] { both[i] = solve(c[i % 3].m, p); });
  for (std::thread& q : t) q.join();
  for (size_t i = 0; i < 6; ++i) {
    const SolveResult& a = alone[i % 3];
    CHECK(a.status == both[i].status && a.x == both[i].x && a.bound == both[i].bound);
    CHECK_EQ(a.stats.work, both[i].stats.work);
  }
}
