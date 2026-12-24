// The spacing of costly node tableau c-MIR calls (MILP_TMIR_YIELD, search/tmir_yield.hpp): what counts as a useful
// call, the guard, the costly misses, the intervals, the samples and the reset. The search-level checks (counting
// changes nothing, the acting rule keeps deterministic results) are deterministic_tmir_yield's in
// test_deterministic.cpp.

#include <algorithm>

#include "milp/cuts/cut.hpp"
#include "milp/search/tmir_yield.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// The calls of a worker without a useful one that all run.
constexpr int kFull = std::max(TmirYield::kGuard, TmirYield::kStreak);
static_assert(TmirYield::kGuard >= 20);

TmirOutcome outcome(long long made, long long refused, long long dup, long long fresh) {
  TmirOutcome o;
  o.made = made, o.refused = refused, o.dup = dup, o.fresh = fresh;
  return o;
}
const TmirOutcome kEmpty = outcome(0, 0, 0, 0), kRefused = outcome(90, 90, 0, 0), kUseful = outcome(90, 80, 1, 2);

// A worker whose calls each cost `cost` against 1000 units of other node work between two eligible calls.
struct Sim {
  TmirYield y;
  long long node = 0, cost = 100;
  int ran = 0, skipped = 0;
  // `n` eligible calls with this outcome; returns how many ran.
  int feed(int n, TmirOutcome o) {
    const int before = ran;
    o.work = cost;
    for (int k = 0; k < n; ++k) {
      node += 1000;
      if (y.skip()) {
        ++skipped;
        continue;
      }
      y.record(o, node);
      ++ran;
    }
    return ran - before;
  }
};

}  // namespace

TEST(tmir_yield_guard_runs_the_first_calls) {
  for (const TmirOutcome& miss : {kEmpty, kRefused}) {  // an empty call is a miss like one whose cuts are refused
    Sim s;
    CHECK_EQ(s.feed(kFull, miss), kFull);
    CHECK_EQ(s.skipped, 0);
    CHECK_EQ(s.y.interval, 2);
    CHECK_EQ(s.feed(1, miss), 0);
    CHECK_EQ(s.feed(1, miss), 1);
  }
}

TEST(tmir_yield_pool_hits_are_misses) {
  // Cuts selected again that the pool has already do not keep the separator going: the pool's scan adds them.
  Sim s;
  s.feed(kFull, outcome(5, 0, 5, 0));
  CHECK_EQ(s.y.interval, 2);
  Cut a, b;
  a.idx = b.idx = {1, 4}, a.val = b.val = {2.0, -1.0}, a.rhs = b.rhs = 3.0;
  CHECK(b.repeats(a));
  b.rhs = 4.0;  // weaker
  CHECK(b.repeats(a));
  b.rhs = 2.0;  // tighter: a new cut
  CHECK(!b.repeats(a));
  b.rhs = 3.0, b.val[1] = -1.5;
  CHECK(!b.repeats(a));
  b.val[1] = -1.0, b.idx[1] = 5;
  CHECK(!b.repeats(a));
}

TEST(tmir_yield_does_not_need_a_gap) {
  // Without an incumbent a selected cut is as useful, and a miss as much a miss.
  TmirOutcome hit = kUseful, miss = kRefused;
  hit.finite_gap = miss.finite_gap = false;
  Sim s;
  s.feed(kFull, miss);
  CHECK_EQ(s.y.interval, 2);
  s.feed(2, hit);
  CHECK_EQ(s.y.interval, 1);
}

TEST(tmir_yield_intervals_2_4_8_and_samples) {
  Sim s;
  s.feed(kFull, kRefused);
  CHECK_EQ(s.y.interval, 2);
  CHECK_EQ(s.feed(2 * TmirYield::kStep, kRefused), TmirYield::kStep);
  CHECK_EQ(s.y.interval, 4);
  CHECK_EQ(s.feed(4 * TmirYield::kStep, kRefused), TmirYield::kStep);
  CHECK_EQ(s.y.interval, 8);
  // Never fewer than every 8th: the recovery samples go on.
  CHECK_EQ(s.feed(8 * 100, kRefused), 100);
  CHECK_EQ(s.y.interval, TmirYield::kMaxInterval);
}

TEST(tmir_yield_useful_call_restores_every_call) {
  Sim s;
  s.feed(kFull + 6 * TmirYield::kStep, kRefused);
  CHECK_EQ(s.y.interval, 8);
  s.feed(7, kRefused);
  CHECK_EQ(s.feed(1, kUseful), 1);  // the sample finds a cut
  CHECK_EQ(s.y.interval, 1);
  // The streak starts again: full frequency until kStreak costly misses in a row.
  CHECK_EQ(s.feed(TmirYield::kStreak, kRefused), TmirYield::kStreak);
  CHECK_EQ(s.y.interval, 2);
}

TEST(tmir_yield_late_first_hit) {
  // The first useful call comes long after the guard: a sample must still meet it within 8 eligible calls.
  Sim s;
  s.feed(500, kEmpty);
  CHECK_EQ(s.y.interval, TmirYield::kMaxInterval);
  const int ran = s.feed(TmirYield::kMaxInterval, kUseful);
  CHECK(ran >= 1);
  CHECK_EQ(s.y.interval, 1);
  CHECK_EQ(s.y.hits, static_cast<long long>(ran));
}

TEST(tmir_yield_regular_hits_never_skip) {
  Sim s;
  for (int k = 0; k < 100; ++k) {
    s.feed(TmirYield::kStreak - 1, kRefused);
    s.feed(1, kUseful);
  }
  CHECK_EQ(s.skipped, 0);
}

TEST(tmir_yield_cheap_misses_never_skip) {
  // Misses below kShare of the node work are not costly, however many.
  Sim s;
  s.cost = 9;  // 0.9% of 1000
  CHECK_EQ(s.feed(1000, kRefused), 1000);
  CHECK_EQ(s.skipped, 0);
}

TEST(tmir_yield_new_search_starts_afresh) {
  // The rule lives in the search's worker: a restart or a sub-MIP makes a new one.
  Sim a;
  a.feed(500, kRefused);
  CHECK(a.skipped > 0);
  Sim b;
  CHECK_EQ(b.feed(kFull, kRefused), kFull);
}

TEST(tmir_yield_tally) {
  TmirYieldTally t;
  TmirOutcome o = outcome(10, 4, 1, 2);
  o.work = 50, o.rows_left = 3, o.finite_gap = false;
  t.count(0, o);
  t.count(0, kEmpty);
  t.count(1, kRefused);
  CHECK_EQ(t.c[0].calls, 2LL);
  CHECK_EQ(t.c[0].work, 50LL);
  CHECK_EQ(t.c[0].budget, 1LL);
  CHECK_EQ(t.c[0].rows_left, 3LL);
  CHECK_EQ(t.c[0].empty, 1LL);
  CHECK_EQ(t.c[0].dropped, 3LL);
  CHECK_EQ(t.c[0].dup, 1LL);
  CHECK_EQ(t.c[0].selected, 2LL);
  CHECK_EQ(t.c[0].useful, 1LL);
  CHECK_EQ(t.c[1].refused, 90LL);
  CHECK_EQ(t.c[1].useful, 0LL);
  CHECK_EQ(t.no_gap, 1LL);
  TmirYieldTally sum = t;
  sum.add(t);
  CHECK_EQ(sum.c[0].calls, 4LL);
  CHECK_EQ(sum.no_gap, 2LL);
  sum.add(t, -1);
  CHECK_EQ(sum.c[0].calls, 2LL);
  CHECK_EQ(sum.c[1].made, 90LL);
  CHECK_EQ(sum.no_gap, 1LL);
}
