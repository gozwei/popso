// MILP_CUMULATIVE (T-0746; solver/cumulative.hpp; on by default since T-0898): the least makespan of jobs that share one
// resource, proven deadline by deadline. The oracles share nothing with it: every schedule of the jobs (a plain backtracking over the
// starts in the order given, the load of each slot summed as a job is put on it), and for models whose rows were changed,
// the ordinary solve with the switch off. The first tests look at the search alone (its answers, its steps broken on
// purpose as their control, its exits at every place it can fall), the next at what is read from a model, the others at
// whole solves.

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/solver/cumulative.hpp"
#include "milp/solver/solver.hpp"
#include "test_framework.hpp"

using namespace milp;

namespace {

// ---- jobs and oracles ---------------------------------------------------------------------------------------------

using Rng = std::mt19937;
int draw(Rng& rng, int lo, int hi) {  // the same on every platform
  return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
}
template <class T>
void shuffle(Rng& rng, std::vector<T>& v) {
  for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[static_cast<size_t>(draw(rng, 0, static_cast<int>(i) - 1))]);
}
size_t at(int i) { return static_cast<size_t>(i); }

bool before(const CumulJob& x, const CumulJob& y) {
  return std::tie(x.release, x.latest, x.duration, x.demand) < std::tie(y.release, y.latest, y.duration, y.demand);
}
bool same(const std::vector<CumulJob>& x, const std::vector<CumulJob>& y) {
  return std::equal(x.begin(), x.end(), y.begin(), y.end(), [](const CumulJob& p, const CumulJob& q) {
    return std::tie(p.release, p.latest, p.duration, p.demand) == std::tie(q.release, q.latest, q.duration, q.demand);
  });
}

// The jobs, in the order in which a model's reading gives them, with their horizon (each job's last end at most).
CumulInstance jobs_of(long long capacity, int horizon, std::vector<CumulJob> jobs) {
  std::stable_sort(jobs.begin(), jobs.end(), before);
  for (const CumulJob& j : jobs) REQUIRE(j.release <= j.latest && j.latest + j.duration <= horizon);
  return cumulative_instance(capacity, horizon, std::move(jobs));
}

// The jobs of a small instance, starts from 1 (a model's first time link is at 1), with at most `most` start vectors in
// their windows. kind 1, loose: short jobs whose windows are all about the span their load needs on the capacity, so
// that a deadline below their least makespan leaves no compulsory load for the propagation to see (the search must
// exclude it), and the load alone may not fit at all. The others hide a schedule (each job in turn at its first start
// that fits from a random offset) and draw the windows around its starts; now and then one job is made heavier and
// longer afterwards, so that some have no schedule at all. kind 0 tight (demands of half the capacity or more: few jobs
// at a time), 2 long (long jobs in narrow windows: much compulsory load), 3 any. lag: room after the horizon's last end.
CumulInstance family(Rng& rng, int kind, long long most = 20000, int lag = 0) {
  while (kind == 1) {
    const int n = draw(rng, 3, 6), capacity = draw(rng, 1, 3);
    std::vector<CumulJob> jobs(at(n));
    long long area = 0, product = 1;
    int longest = 0, horizon = 0;
    for (CumulJob& j : jobs) {
      const int base = draw(rng, 1, 2);
      j.duration = base + (draw(rng, 0, 3) == 0);
      j.demand = draw(rng, 1, capacity);
      area += j.duration * j.demand;
      longest = std::max(longest, j.duration);
    }
    const int span = std::max(longest, static_cast<int>((area + capacity - 1) / capacity)) + draw(rng, 0, 1);
    for (CumulJob& j : jobs) {
      j.release = 1 + (draw(rng, 0, 3) == 0);
      j.latest = std::max(j.release, span + 1 - j.duration + draw(rng, 0, 1));
      product *= j.latest - j.release + 1;
      horizon = std::max(horizon, j.latest + j.duration);
    }
    if (product <= most) return jobs_of(capacity, horizon + lag + draw(rng, 0, 1), jobs);
  }
  for (;;) {
    const int n = draw(rng, 2, 6), capacity = draw(rng, 1, 6);
    std::vector<CumulJob> jobs(at(n));
    std::vector<long long> load(64, 0);
    for (CumulJob& j : jobs) {
      j.duration = kind == 2 ? draw(rng, 2, 5) : draw(rng, 1, 4);
      j.demand = kind == 0 ? draw(rng, (capacity + 1) / 2, capacity) : draw(rng, 1, capacity);
      for (int s = 1 + draw(rng, 0, kind == 1 ? 3 : 1);; ++s) {
        bool fits = true;
        for (int t = s; t < s + j.duration; ++t) fits = fits && load[at(t)] + j.demand <= capacity;
        if (!fits) continue;
        for (int t = s; t < s + j.duration; ++t) load[at(t)] += j.demand;
        j.release = j.latest = s;
        break;
      }
    }
    long long product = 1;
    int horizon = 0;
    for (CumulJob& j : jobs) {
      const int wide = kind == 2 ? 1 : 3;
      j.release = std::max(1, j.release - draw(rng, 0, wide));
      j.latest += draw(rng, 0, wide);
      product *= j.latest - j.release + 1;
    }
    if (draw(rng, 0, 5) == 0) {
      CumulJob& j = jobs[at(draw(rng, 0, n - 1))];
      j.demand = capacity;
      j.duration += draw(rng, 1, 2);
    }
    for (const CumulJob& j : jobs) horizon = std::max(horizon, j.latest + j.duration);
    if (product > most) continue;
    return jobs_of(capacity, horizon + lag + draw(rng, 0, 1), jobs);
  }
}

// A deadline of the jobs' own range, near their least makespan when they have one: most often just below it (the
// hardest to exclude), else two below, at it, one above, or anywhere.
int some_deadline(Rng& rng, const CumulInstance& in, int least) {
  static constexpr int kStep[] = {0, -1, -1, -1, -2, 0, 0, 1};
  const int k = draw(rng, 0, 7);
  if (least == INT_MAX || k == 0) return draw(rng, in.lower(), in.upper());
  return std::clamp(least + kStep[k], in.lower(), in.upper());
}

// Every schedule within the windows [a_i, b_i] whose ends are at most the deadline, by backtracking in the order of the
// jobs: visit(start) for each, false stops. The number visited.
long long every_schedule(const CumulInstance& in, int deadline, const std::vector<int>& a, const std::vector<int>& b,
                         const std::function<bool(const std::vector<int>&)>& visit) {
  const int n = in.jobs_count();
  std::vector<int> start(at(n), 0);
  std::vector<long long> load(at(in.horizon), 0);  // slot t: [t, t + 1)
  long long count = 0;
  bool stop = false;
  const std::function<void(int)> go = [&](int k) {
    if (k == n) {
      ++count;
      stop = !visit(start);
      return;
    }
    const CumulJob& j = in.jobs[at(k)];
    for (int s = a[at(k)]; s <= b[at(k)] && !stop; ++s) {
      if (s < j.release || s > j.latest || s + j.duration > deadline || s + j.duration > in.horizon) continue;
      bool fits = true;
      for (int t = s; t < s + j.duration; ++t) fits = fits && load[at(t)] + j.demand <= in.capacity;
      if (!fits) continue;
      for (int t = s; t < s + j.duration; ++t) load[at(t)] += j.demand;
      start[at(k)] = s;
      go(k + 1);
      for (int t = s; t < s + j.duration; ++t) load[at(t)] -= j.demand;
    }
  };
  go(0);
  return count;
}

std::vector<int> releases(const CumulInstance& in) {
  std::vector<int> a;
  for (const CumulJob& j : in.jobs) a.push_back(j.release);
  return a;
}
std::vector<int> latests(const CumulInstance& in) {
  std::vector<int> b;
  for (const CumulJob& j : in.jobs) b.push_back(j.latest);
  return b;
}

// A schedule that ends by the deadline, or none (empty).
std::vector<int> some_schedule(const CumulInstance& in, int deadline) {
  std::vector<int> found;
  every_schedule(in, deadline, releases(in), latests(in), [&](const std::vector<int>& s) {
    found = s;
    return false;
  });
  return found;
}

constexpr int kNone = INT_MAX;
// The least makespan of any schedule (kNone: there is none), and one schedule with it.
int optimum(const CumulInstance& in, std::vector<int>* best = nullptr) {
  int least = kNone;
  every_schedule(in, in.horizon, releases(in), latests(in), [&](const std::vector<int>& s) {
    int end = 0;
    for (int i = 0; i < in.jobs_count(); ++i) end = std::max(end, s[at(i)] + in.jobs[at(i)].duration);
    if (end < least) {
      least = end;
      if (best) *best = s;
    }
    return true;
  });
  return least;
}

// A schedule as the oracle sees one: each start in its window, each end by the deadline, the load of each slot summed.
bool schedule_holds(const CumulInstance& in, const std::vector<int>& start, int deadline) {
  if (start.size() != in.jobs.size()) return false;
  for (int t = 0; t < in.horizon; ++t) {
    long long load = 0;
    for (int i = 0; i < in.jobs_count(); ++i) {
      const CumulJob& j = in.jobs[at(i)];
      const int s = start[at(i)];
      if (s < j.release || s > j.latest || s + j.duration > deadline || s + j.duration > in.horizon) return false;
      if (s <= t && t < s + j.duration) load += j.demand;
    }
    if (load > in.capacity) return false;
  }
  return true;
}
long long peak(const CumulInstance& in, const std::vector<int>& start) {
  long long most = 0;
  for (int t = 0; t <= in.horizon + 1; ++t) {
    long long load = 0;
    for (int i = 0; i < in.jobs_count(); ++i) {
      if (start[at(i)] <= t && t < start[at(i)] + in.jobs[at(i)].duration) load += in.jobs[at(i)].demand;
    }
    most = std::max(most, load);
  }
  return most;
}

// The jobs of a resource of capacity 1 (any two apart) that just fit by H_0 + slack: a deadline before that has a long
// search, the propagation having nothing to say about wide windows.
CumulInstance chain(Rng& rng, int n, int slack) {
  std::vector<CumulJob> jobs;
  int total = 0;
  for (int i = 0; i < n; ++i) {
    jobs.push_back({1, 1, draw(rng, 1, 3), 1});
    total += jobs.back().duration;
  }
  for (CumulJob& j : jobs) j.latest = 1 + total - j.duration + slack;
  return jobs_of(1, 1 + total + slack, jobs);
}

}  // namespace

// The searches of single deadlines and of all of them against every schedule, on deadlines drawn from the jobs' own
// range (most near the least makespan): a deadline is excluded exactly when no schedule ends by it, and what is found
// holds. One instance in ten is a chain of up to 6 jobs (whose deadlines below the least makespan only the search
// excludes). The shares checked at the end are those of all 1,000 draws, which the sanitizer build runs too (in under a
// second there).
TEST(cumulative_against_every_schedule) {
  Rng rng(1);
  const int count = 1000;
  int feasible = 0, infeasible = 0, at_root = 0, none = 0;
  long long most = 0;
  const auto random_chain = [&] {
    const int n = draw(rng, 3, 6);
    return chain(rng, n, draw(rng, 0, 2));
  };
  for (int i = 0; i < count; ++i) {
    const CumulInstance in = i % 10 == 9 ? random_chain() : family(rng, i % 4);
    std::vector<int> best;
    const int least = optimum(in, &best);
    const int deadline = some_deadline(rng, in, least);
    const bool fits = !some_schedule(in, deadline).empty();
    CHECK_EQ(fits, least <= deadline);
    const CumulDeadline d = cumulative_deadline(in, deadline, {});
    if (fits) {
      CHECK(d.end == CumulEnd::Found && schedule_holds(in, d.start, deadline) && !cumulative_check(in, d.start, deadline));
      ++feasible;
    } else {
      CHECK(d.end == CumulEnd::Excluded && d.start.empty());
      ++infeasible;
      at_root += d.states == 1;
    }
    most = std::max(most, d.states);
    none += least == kNone;
    for (const int mode : {2, 1}) {
      CumulRunOptions o;
      o.mode = mode;
      o.seed = static_cast<uint64_t>(i);
      o.deadline_moves = 2000;
      o.moves = 8000;
      o.witness = best;
      const CumulRun r = cumulative_run(in, o);
      CHECK(!r.lost && !r.refused);
      if (least == kNone) {
        CHECK(r.end == CumulRunEnd::Exhausted && r.lower == in.upper() + 1 && r.start.empty());
      } else {
        CHECK(r.end == CumulRunEnd::Optimal && r.deadline == least && r.makespan == least && r.lower == least);
        CHECK(schedule_holds(in, r.start, least));
      }
    }
  }
  std::printf("  %d deadlines: %d with a schedule, %d without (%d of them at the root); %d instances without any; at most "
              "%lld states\n",
              count, feasible, infeasible, at_root, none, most);
  CHECK(feasible > count / 10 && infeasible > count / 10 && at_root < infeasible * 3 / 4 && none > 0);
}

// The propagation at the root of a deadline and at windows cut at random (as the search's nodes are) against every schedule
// in those windows: each window it leaves holds every start of every one, it fails only where there is none, and it only
// narrows. Its steps broken on purpose (1: a job's own compulsory load counted against it; 4: a start too many removed)
// must lose some.
TEST(cumulative_propagation_keeps_every_completion) {
  for (const int broken : {0, 1, 4}) {
    Rng rng(2);
    const int count = milp_test::sanitized_count(1500, 5);
    int failed = 0, narrowed = 0, lost = 0, nodes = 0;
    for (int i = 0; i < count; ++i) {
      const CumulInstance in = family(rng, i % 4);
      const int n = in.jobs_count(), deadline = some_deadline(rng, in, optimum(in));
      std::vector<int> a = releases(in), b = latests(in);
      for (int k = 0; k < n; ++k) b[at(k)] = std::min(b[at(k)], deadline - in.jobs[at(k)].duration);
      if (i % 2 == 1) {
        for (int k = 0; k < n; ++k) {
          if (a[at(k)] >= b[at(k)] || draw(rng, 0, 1)) continue;
          a[at(k)] = draw(rng, a[at(k)], b[at(k)]);
          b[at(k)] = draw(rng, a[at(k)], b[at(k)]);
        }
      }
      ++nodes;
      std::vector<int> lo(at(n), INT_MAX), hi(at(n), INT_MIN);
      const long long schedules = every_schedule(in, deadline, a, b, [&](const std::vector<int>& s) {
        for (int k = 0; k < n; ++k) lo[at(k)] = std::min(lo[at(k)], s[at(k)]), hi[at(k)] = std::max(hi[at(k)], s[at(k)]);
        return true;
      });
      std::vector<int> pa = a, pb = b;
      long long work = 0;
      const bool ok = cumulative_propagate(in, pa, pb, &work, broken);
      CHECK(work > 0);
      bool kept = schedules == 0 || ok;
      for (int k = 0; k < n && ok && schedules > 0; ++k) kept = kept && pa[at(k)] <= lo[at(k)] && hi[at(k)] <= pb[at(k)];
      if (ok) {
        for (int k = 0; k < n; ++k) CHECK(a[at(k)] <= pa[at(k)] && pb[at(k)] <= b[at(k)] && pa[at(k)] <= pb[at(k)]);
        narrowed += pa != a || pb != b;
      }
      failed += !ok;
      lost += !kept;
      if (broken == 0) CHECK(kept);
    }
    std::printf("  step %d %s: %d nodes, %d failed, %d narrowed, %d lost a schedule\n", broken,
                broken ? "broken" : "whole", nodes, failed, narrowed, lost);
    CHECK_EQ(lost > 0, broken != 0);
    if (broken == 0) CHECK(failed > count / 10 && narrowed > count / 10);
  }
}

// Every schedule that ends by a deadline as the debug witness of its search: it is never lost by a whole search, and where a
// broken one excludes the deadline, the witness names the step.
TEST(cumulative_search_keeps_every_schedule) {
  for (const int broken : {0, 1, 4}) {
    Rng rng(3);
    int searches = 0, wrong = 0, named = 0;
    const int count = milp_test::sanitized_count(300, 5);
    for (int i = 0; i < count; ++i) {
      const CumulInstance in = family(rng, i % 4);
      const int deadline = some_deadline(rng, in, optimum(in));
      std::vector<std::vector<int>> witnesses;
      every_schedule(in, deadline, releases(in), latests(in), [&](const std::vector<int>& s) {
        witnesses.push_back(s);
        return witnesses.size() < 25;
      });
      for (const std::vector<int>& w : witnesses) {
        CumulSearchOptions o;
        o.witness = w;
        o.broken = broken;
        const CumulDeadline d = cumulative_deadline(in, deadline, o);
        ++searches;
        const bool ok = d.end == CumulEnd::Found && schedule_holds(in, d.start, deadline);
        wrong += !ok;
        named += d.lost != nullptr;
        if (broken == 0) CHECK(ok && !d.lost);
        else CHECK(ok || d.lost);
      }
    }
    std::printf("  step %d %s: %d searches with a witness, %d wrong, %d named the step\n", broken,
                broken ? "broken" : "whole", searches, wrong, named);
    CHECK_EQ(wrong > 0, broken != 0);
  }
}

// The prototype's mistake (MILP_DEBUG_CUMULATIVE=2): a pivot chosen against a sentinel that no score passes, a leaf taken
// without its checks. Every deadline without a schedule whose root holds is then "found" (the root's windows taken as a
// schedule), with loads over the capacity that a schedule's check from nothing sees; the whole search excludes each.
TEST(cumulative_sentinel_is_seen) {
  Rng rng(4);
  int escaped = 0, deadlines = 0, root_holds = 0;
  double worst = 0.0;
  const int count = milp_test::sanitized_count(600, 5);
  for (int i = 0; i < count; ++i) {
    const CumulInstance in = family(rng, i % 4);
    const int deadline = some_deadline(rng, in, optimum(in));
    if (!some_schedule(in, deadline).empty()) continue;
    ++deadlines;
    CHECK(cumulative_deadline(in, deadline, {}).end == CumulEnd::Excluded);
    std::vector<int> a = releases(in), b = latests(in);
    for (int k = 0; k < in.jobs_count(); ++k) b[at(k)] = std::min(b[at(k)], deadline - in.jobs[at(k)].duration);
    const bool holds_at_root = cumulative_propagate(in, a, b, nullptr);
    root_holds += holds_at_root;
    CumulSearchOptions o;
    o.broken = 2;
    const CumulDeadline d = cumulative_deadline(in, deadline, o);
    CHECK_EQ(d.end == CumulEnd::Found, holds_at_root);
    if (d.end != CumulEnd::Found) continue;
    ++escaped;
    CHECK(!schedule_holds(in, d.start, deadline));
    CHECK(cumulative_check(in, d.start, deadline) != nullptr);
    worst = std::max(worst, static_cast<double>(peak(in, d.start)) / static_cast<double>(in.capacity));
  }
  std::printf("  %d deadlines without a schedule, %d of them hold at the root, %d escaped the broken pivot; the worst peak "
              "%.2f times the capacity\n",
              deadlines, root_holds, escaped, worst);
  CHECK(escaped > deadlines / 5 && worst > 1.5);
}

// Cases one at a time: jobs that touch, a job's own compulsory part, windows of one start, jobs that cannot be placed.
TEST(cumulative_small_cases) {
  CumulRunOptions o;
  o.mode = 2;
  {  // Two jobs of the whole capacity: the second starts where the first ends.
    const CumulInstance in = jobs_of(3, 8, {{0, 5, 3, 3}, {0, 5, 3, 3}});
    CHECK(cumulative_deadline(in, 5, {}).end == CumulEnd::Excluded);
    const CumulDeadline d = cumulative_deadline(in, 6, {});
    REQUIRE(d.end == CumulEnd::Found);
    CHECK(std::min(d.start[0], d.start[1]) == 0 && std::max(d.start[0], d.start[1]) == 3);
    const CumulRun r = cumulative_run(in, o);
    CHECK(r.end == CumulRunEnd::Optimal && r.deadline == 6 && r.excluded == 3);
  }
  {  // A job of the whole capacity with a window of two starts: [1, 3) is its own compulsory part, never a reason to move it.
    const CumulInstance in = jobs_of(2, 6, {{0, 1, 3, 2}});
    std::vector<int> a = {0}, b = {1};
    CHECK(cumulative_propagate(in, a, b, nullptr) && a[0] == 0 && b[0] == 1);
    a = {0}, b = {1};
    CHECK(!cumulative_propagate(in, a, b, nullptr, 1));
    const CumulRun r = cumulative_run(in, o);
    CHECK(r.end == CumulRunEnd::Optimal && r.deadline == 3);
  }
  {  // Two jobs of the whole capacity, one fixed in the middle of the other's window: the other goes to either side of it.
    const CumulInstance in = jobs_of(1, 9, {{3, 3, 2, 1}, {1, 6, 2, 1}});
    std::vector<int> a = {1, 3}, b = {6, 3};
    CHECK(cumulative_propagate(in, a, b, nullptr) && a[0] == 1 && b[0] == 6);
    a = {1, 3}, b = {6, 3};
    CHECK(cumulative_propagate(in, a, b, nullptr, 4) && a[0] == 1);
    const CumulRun r = cumulative_run(in, o);
    CHECK(r.end == CumulRunEnd::Optimal && r.deadline == 5 && r.start == std::vector<int>({1, 3}));
  }
  {  // Windows of one start: the root is a leaf.
    const CumulInstance in = jobs_of(2, 6, {{0, 0, 1, 2}, {1, 1, 2, 1}, {2, 2, 2, 1}});
    const CumulDeadline d = cumulative_deadline(in, 4, {});
    CHECK(d.end == CumulEnd::Found && d.states == 1 && d.depth == 0);
    const CumulRun r = cumulative_run(in, o);
    CHECK(r.end == CumulRunEnd::Optimal && r.deadline == 4 && r.excluded == 0);
    // The same with one more unit of demand: over the capacity at 2, at every deadline from the root alone.
    const CumulInstance over = jobs_of(2, 6, {{0, 0, 1, 2}, {1, 1, 2, 2}, {2, 2, 2, 1}});
    const CumulRun q = cumulative_run(over, o);
    CHECK(q.end == CumulRunEnd::Exhausted && q.by_root == q.excluded && q.excluded == over.upper() - over.lower() + 1);
  }
  {  // A demand above the capacity, and more load than the horizon holds.
    const CumulInstance big = jobs_of(3, 8, {{0, 4, 2, 4}, {0, 6, 1, 1}});
    CHECK(cumulative_run(big, o).end == CumulRunEnd::Exhausted);
    const CumulInstance many = jobs_of(1, 5, {{0, 3, 2, 1}, {0, 3, 2, 1}, {0, 3, 2, 1}});
    const CumulRun r = cumulative_run(many, o);
    CHECK(r.end == CumulRunEnd::Exhausted && r.start.empty());
    CumulRunOptions p = o;
    p.mode = 3;
    p.moves = 3000;
    CHECK(cumulative_run(many, p).end == CumulRunEnd::Capped);
  }
}

// The local search: what it finds holds, it finds nothing where there is nothing, and its seed fixes its moves.
TEST(cumulative_placement) {
  Rng rng(5);
  int found = 0, feasible = 0;
  const int count = milp_test::sanitized_count(300, 5);
  for (int i = 0; i < count; ++i) {
    const CumulInstance in = family(rng, i % 4);
    const int deadline = some_deadline(rng, in, optimum(in));
    std::vector<int> a = releases(in), b = latests(in);
    for (int k = 0; k < in.jobs_count(); ++k) b[at(k)] = std::min(b[at(k)], deadline - in.jobs[at(k)].duration);
    if (!cumulative_propagate(in, a, b, nullptr)) continue;
    const bool fits = !some_schedule(in, deadline).empty();
    feasible += fits;
    const CumulPlacement p = cumulative_place(in, deadline, a, b, static_cast<uint64_t>(i), 5000, {});
    CHECK(!p.refused && !p.stopped && p.moves <= 5000);
    CHECK_EQ(p.found, p.found && fits);
    if (p.found) CHECK(schedule_holds(in, p.start, deadline));
    found += p.found;
    const CumulPlacement q = cumulative_place(in, deadline, a, b, static_cast<uint64_t>(i), 5000, {});
    CHECK(q.found == p.found && q.start == p.start && q.moves == p.moves && q.work == p.work);
  }
  std::printf("  %d of %d deadlines with a schedule placed\n", found, feasible);
  CHECK(found > feasible * 9 / 10);
}

// The caps at every place, between the two children of a node included: below what the search needs nothing is concluded,
// from there on its answer; and the cap of the whole run raises the least deadline only past searches that were exhausted.
TEST(cumulative_caps_at_every_place) {
  Rng rng(6);
  for (int i = 0; i < 6; ++i) {
    const CumulInstance in = chain(rng, 4 + i % 2, i % 3);
    const int least = optimum(in);
    for (const int deadline : {least - 1, least}) {
      const CumulDeadline whole = cumulative_deadline(in, deadline, {});
      CHECK(whole.end == (deadline < least ? CumulEnd::Excluded : CumulEnd::Found));
      for (long long cap = 1; cap <= whole.states + 1; ++cap) {
        CumulSearchOptions o;
        o.states = cap;
        const CumulDeadline d = cumulative_deadline(in, deadline, o);
        CHECK(d.states <= cap);
        if (cap < whole.states) CHECK(d.end == CumulEnd::Capped && d.start.empty());
        else CHECK(d.end == whole.end && d.states == whole.states && d.start == whole.start);
      }
    }
    CumulRunOptions o;
    o.mode = 2;
    const CumulRun whole = cumulative_run(in, o);
    CHECK(whole.end == CumulRunEnd::Optimal && whole.deadline == least);
    for (long long cap = 1; cap <= whole.states + 1; ++cap) {
      o.states = cap;
      const CumulRun r = cumulative_run(in, o);
      CHECK(r.states <= cap && r.lower <= least);
      if (cap < whole.states) CHECK(r.end == CumulRunEnd::Capped && r.start.empty());
      else CHECK(r.end == CumulRunEnd::Optimal && r.deadline == least && r.states == whole.states);
    }
    std::printf("  %d jobs, least makespan %d: %lld states in all, %lld at its deadline\n", in.jobs_count(), least,
                whole.states, whole.most_states);
  }
}

// A stop at each place where it is asked for: the search's, every kPoll states, and the run's at each deadline and every
// kPoll moves of the local search. Nothing is found after a stop.
TEST(cumulative_stops_at_every_place) {
  Rng rng(7);
  const CumulInstance in = chain(rng, 7, 0);
  const int least = optimum(in);
  int asked = 0;
  CumulSearchOptions o;
  o.stop = [&] { return ++asked < 0; };
  const CumulDeadline whole = cumulative_deadline(in, least - 1, o);
  const int places = asked;
  CHECK(whole.end == CumulEnd::Excluded);
  CHECK_EQ(places, 1 + static_cast<int>(whole.states / CumulSearchOptions::kPoll));
  CHECK(whole.states > 4 * CumulSearchOptions::kPoll);
  for (int k = 1; k <= places; ++k) {
    asked = 0;
    o.stop = [&] { return ++asked == k; };
    const CumulDeadline d = cumulative_deadline(in, least - 1, o);
    CHECK(d.end == CumulEnd::Stopped && asked == k && d.start.empty());
  }
  std::printf("  %d places to stop in %lld states\n", places, whole.states);
  for (const int mode : {1, 2, 3}) {
    CumulRunOptions r;
    r.mode = mode;
    r.deadline_moves = 3000;
    asked = 0;
    r.stop = [&] { return ++asked < 0; };
    const CumulRun all = cumulative_run(in, r);
    CHECK(all.end == (mode == 3 ? CumulRunEnd::Incumbent : CumulRunEnd::Optimal));
    const int run_places = asked;
    for (int k = 1; k <= run_places; ++k) {
      asked = 0;
      r.stop = [&] { return ++asked == k; };
      const CumulRun s = cumulative_run(in, r);
      CHECK(s.end == CumulRunEnd::Stopped && asked == k && s.start.empty() && s.lower <= least);
    }
  }
}

// With the proof and the local search both (mode 1), a deadline's first kCumulativeFirstStates states come before any
// move: no move where they settle every deadline, and the states of the proof alone; past them the local search has its
// turn and then the whole search, which begins again.
TEST(cumulative_a_short_proof_comes_first) {
  Rng rng(18);
  int settled = 0, open = 0;
  for (int i = 0; i < 12; ++i) {
    const CumulInstance in = i % 3 == 2 ? chain(rng, 7, 0) : family(rng, i % 4);
    CumulRunOptions o;
    o.mode = 2;
    const CumulRun alone = cumulative_run(in, o);
    o.mode = 1;
    o.deadline_moves = 3000;
    const CumulRun both = cumulative_run(in, o);
    CHECK(both.end == alone.end && both.deadline == alone.deadline && both.lower == alone.lower);
    CHECK_EQ(both.excluded, alone.excluded);
    CHECK_EQ(both.searched, alone.searched);
    if (alone.most_states <= kCumulativeFirstStates) {
      CHECK(both.moves == 0 && both.placed == 0);
      CHECK(both.states == alone.states && both.work == alone.work && both.start == alone.start);
      ++settled;
    } else {
      CHECK(both.moves > 0 && both.states >= kCumulativeFirstStates);
      if (both.end == CumulRunEnd::Optimal) CHECK(schedule_holds(in, both.start, both.deadline));
      // A cap of the deadline below the first states: they are the whole search, and nothing is searched twice.
      o.deadline_states = 500;
      const CumulRun capped = cumulative_run(in, o);
      CHECK(capped.most_states <= 500 && capped.states <= 500LL * capped.searched);
      CHECK(capped.lower <= both.lower);
      ++open;
    }
  }
  std::printf("  %d settled by the first states, %d with moves\n", settled, open);
  CHECK(settled > 0 && open > 0);
}

TEST(cumulative_work_is_counted) {
  Rng rng(8);
  const CumulInstance in = chain(rng, 6, 0);
  const long long before = work::now();
  CumulRunOptions o;
  o.deadline_moves = 5000;
  const CumulRun r = cumulative_run(in, o);
  const long long used = work::now() - before;
  CHECK(r.end == CumulRunEnd::Optimal && used == r.work && used >= r.states + r.moves);
  const long long again = work::now();
  const CumulRun q = cumulative_run(in, o);
  CHECK_EQ(work::now() - again, used);
  CHECK(q.start == r.start && q.states == r.states && q.moves == r.moves);
}

// ---- models -------------------------------------------------------------------------------------------------------

namespace {

// The time-indexed model of jobs, as hpp's comment writes it.
struct Draft {
  struct Col {
    double cost = 0.0, lb = 0.0, ub = 1.0;
    VarType type = VarType::Binary;
  };
  struct Row {
    double lb = 0.0, ub = 0.0;
    std::vector<std::pair<int, double>> a;  // column, value
  };
  int n = 0, horizon = 0;
  std::vector<Col> cols;  // M, then s_i at 1 + i, z_t at 1 + n + t, then job i's starts from first[i] (r_i, r_i + 1, ..)
  std::vector<Row> rows;  // z_0 = 0, the time links at t = 1 .. T, then for each job: its s_i's, M's, its assignment
  std::vector<int> first;
  int s(int i) const { return 1 + i; }
  int z(int t) const { return 1 + n + t; }
  int def(int i) const { return 1 + horizon + i; }
  int span(int i) const { return 1 + horizon + n + i; }
  int assign(int i) const { return 1 + horizon + 2 * n + i; }
  Row& row(int i) { return rows[at(i)]; }
};

// lag: each job's end events lag slots after its duration (0: the model of the jobs).
Draft draft(const CumulInstance& in, int lag = 0) {
  Draft d;
  d.n = in.jobs_count();
  d.horizon = in.horizon;
  const double cap = static_cast<double>(in.capacity);
  d.cols.push_back({1.0, 0.0, kInf, VarType::Continuous});
  for (const CumulJob& j : in.jobs) d.cols.push_back({0.0, double(j.release), double(j.latest), VarType::Continuous});
  for (int t = 0; t <= in.horizon; ++t) d.cols.push_back({0.0, 0.0, cap, VarType::Continuous});
  d.rows.resize(at(1 + in.horizon + 3 * d.n));
  d.row(0).a = {{d.z(0), 1.0}};
  for (int t = 1; t <= in.horizon; ++t) d.row(t).a = {{d.z(t), 1.0}, {d.z(t - 1), -1.0}};
  for (int i = 0; i < d.n; ++i) {
    const CumulJob& j = in.jobs[at(i)];
    d.row(d.def(i)).a = {{d.s(i), 1.0}};
    d.row(d.span(i)) = {double(j.duration), kInf, {{0, 1.0}, {d.s(i), -1.0}}};
    d.row(d.assign(i)) = {1.0, 1.0, {}};
    d.first.push_back(static_cast<int>(d.cols.size()));
    for (int t = j.release; t <= j.latest; ++t) {
      const int c = static_cast<int>(d.cols.size()), end = t + j.duration + lag;
      REQUIRE(t >= 1 && end > t && end <= in.horizon);
      const double w = static_cast<double>(j.demand);
      d.cols.push_back({});
      d.row(d.assign(i)).a.push_back({c, 1.0});
      d.row(d.def(i)).a.push_back({c, -double(t)});
      d.row(t).a.push_back({c, -w});
      d.row(end).a.push_back({c, w});
    }
  }
  return d;
}

// The model: as written, or with the rows, the columns and the entries of each row in a random order, and random names
// that end in the draft's number.
Model build(const Draft& d, Rng* rng = nullptr) {
  std::vector<int> cols(d.cols.size()), rows(d.rows.size());
  for (size_t k = 0; k < cols.size(); ++k) cols[k] = static_cast<int>(k);
  for (size_t k = 0; k < rows.size(); ++k) rows[k] = static_cast<int>(k);
  if (rng) shuffle(*rng, cols), shuffle(*rng, rows);
  std::vector<int> col_at(cols.size());
  ModelBuilder b;
  for (const int j : cols) {
    const Draft::Col& c = d.cols[at(j)];
    const std::string name = rng ? "v" + std::to_string((*rng)()) + "_" + std::to_string(j) : "x" + std::to_string(j);
    col_at[at(j)] = static_cast<int>(b.add_col(name, c.cost, c.lb, c.ub, c.type));
  }
  for (const int i : rows) {
    Draft::Row r = d.rows[at(i)];
    if (rng) shuffle(*rng, r.a);
    const Index row = b.add_row((rng ? "c" + std::to_string((*rng)()) + "_" : "r") + std::to_string(i), r.lb, r.ub);
    for (const auto& [j, v] : r.a) b.add_coef(row, col_at[at(j)], v);
  }
  return b.build();
}

CumulInstance read(const Model& m, int broken = 0) {
  CumulInstance in;
  const char* reason = nullptr;
  long long looked = 0, scratch = 0;
  const bool ok = cumulative_read(m, &in, &reason, &looked, &scratch, 1LL << 40, broken);
  if (!ok) std::printf("  not read: %s\n", reason);
  REQUIRE(ok);
  CHECK(looked > 0 && looked <= 4LL * (m.num_rows() + m.num_cols() + m.A.nnz()) && scratch > 0);
  return in;
}

// Changes of a model of jobs that make it another model; false where the change does not apply.
enum Change {
  kSign,         // a start's event at its start with the other sign
  kEnd,          // a start's end event one link later or earlier
  kCoefficient,  // a start's coefficient in the equation of s_i its time + 1
  kCapacity,     // one load's upper bound one more
  kCost,         // M's cost 2
  kDelay,        // the sum of the start times minimized, not M
  kWindow,       // s_i's upper bound one less
  kDuration,     // M's row of a job one more than its duration
  kInit,         // z_0's equation with side 1
  kExtra,        // a start in another job's assignment too
  kGap,          // a start in the middle of a window left out
  kChain,        // a time link's -1 of the load before it +1
  kOffset,       // a constant in the objective
  kBinaryM,      // M integer
  kChanges
};
const char* const kChangeNames[kChanges] = {"sign",     "end",  "coefficient", "capacity", "cost",   "delay",  "window",
                                            "duration", "init", "extra",       "gap",      "chain",  "offset", "binary M"};

// The entry of column c in row r.
double& entry(Draft& d, int r, int c) {
  for (auto& [j, v] : d.row(r).a) {
    if (j == c) return v;
  }
  REQUIRE(false);
  return d.row(r).a.front().second;
}

bool change(Rng& rng, const CumulInstance& in, Draft& d, int kind, double* offset) {
  const int i = draw(rng, 0, d.n - 1);
  const CumulJob& j = in.jobs[at(i)];
  const int t = draw(rng, j.release, j.latest), c = d.first[at(i)] + t - j.release;
  switch (kind) {
    case kSign: entry(d, t, c) = -entry(d, t, c); return true;
    case kEnd: {
      const int end = t + j.duration, to = end + 1 <= d.horizon ? end + 1 : end - 1;
      if (to <= t) return false;
      auto& a = d.row(end).a;
      a.erase(std::find_if(a.begin(), a.end(), [&](const auto& e) { return e.first == c; }));
      d.row(to).a.push_back({c, static_cast<double>(j.demand)});
      return true;
    }
    case kCoefficient: entry(d, d.def(i), c) -= 1.0; return true;
    case kCapacity: d.cols[at(d.z(draw(rng, 0, d.horizon)))].ub += 1.0; return true;
    case kCost: d.cols[0].cost = 2.0; return true;
    case kDelay:
      d.cols[0].cost = 0.0;
      for (int k = 0; k < d.n; ++k) d.cols[at(d.s(k))].cost = 1.0;
      return true;
    case kWindow:
      if (j.latest == j.release) return false;
      d.cols[at(d.s(i))].ub -= 1.0;
      return true;
    case kDuration: d.row(d.span(i)).lb += 1.0; return true;
    case kInit: d.row(0).lb = d.row(0).ub = 1.0; return true;
    case kExtra: {
      if (d.n < 2) return false;
      const int other = (i + 1) % d.n;
      d.row(d.assign(other)).a.push_back({c, 1.0});
      return true;
    }
    case kGap: {
      if (t == j.release || t == j.latest) return false;
      for (Draft::Row& r : d.rows) {
        r.a.erase(std::remove_if(r.a.begin(), r.a.end(), [&](const auto& e) { return e.first == c; }), r.a.end());
      }
      d.cols[at(c)].type = VarType::Continuous;  // left in no row: a load too many
      d.cols[at(c)].ub = static_cast<double>(in.capacity);
      return true;
    }
    case kChain: {
      const int u = draw(rng, 1, d.horizon);
      entry(d, u, d.z(u - 1)) = 1.0;
      return true;
    }
    case kOffset: *offset = 1.0; return true;
    case kBinaryM: d.cols[0].type = VarType::Integer; return true;
  }
  return false;
}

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
bool holds(const Model& m, const SolveResult& r, double best, const SolverParams& p) {
  if (r.status == Status::Infeasible) return best == kInf && !r.has_solution;
  if (r.has_solution && (m.violation(r.x).max() > 1e-6 || r.objective < best - 1e-6 * (1.0 + best))) return false;
  if (is_finite(r.bound) && r.bound > best + 1e-9 * (1.0 + best)) return false;
  if (r.status != Status::Optimal) return true;
  return r.has_solution && r.objective - best <= std::max(p.mip_abs_gap, p.mip_rel_gap * best) + 1e-6 * (1.0 + best);
}

CumulativeCounts since(const CumulativeCounts& c) {
  const CumulativeCounts n = cumulative_counts();
  return {n.looked - c.looked,     n.recognized - c.recognized, n.tried - c.tried,
          n.proven - c.proven,     n.capped - c.capped,         n.stopped - c.stopped,
          n.incumbent - c.incumbent, n.refused - c.refused,     n.raised - c.raised};
}

double best_of(const CumulInstance& in) {
  const int least = optimum(in);
  return least == kNone ? kInf : static_cast<double>(least);
}

}  // namespace

// The reading of models of jobs, in any order of rows, columns and entries: the jobs as written (in the reading's order), a
// point of each schedule that holds on the model's rows with the schedule's makespan as its cost, and a search that is the
// same whatever the order.
TEST(cumulative_reads_the_jobs) {
  Rng rng(9);
  const int count = milp_test::sanitized_count(200, 5);
  for (int i = 0; i < count; ++i) {
    const CumulInstance in = family(rng, i % 4, 600);
    const Draft d = draft(in);
    const Model plain = build(d), m = build(d, &rng), other = build(d, &rng);
    const CumulInstance r = read(m), q = read(other), p = read(plain);
    CHECK(same(r.jobs, in.jobs) && same(q.jobs, in.jobs) && same(p.jobs, in.jobs));
    CHECK(r.capacity == in.capacity && r.horizon == in.horizon && r.cols == m.num_cols());
    CHECK_EQ(m.obj[r.makespan], 1.0);
    int schedules = 0;
    every_schedule(in, in.horizon, releases(in), latests(in), [&](const std::vector<int>& s) {
      const std::vector<double> x = cumulative_point(r, s);
      long long makespan = 0;
      REQUIRE(!x.empty() && !cumulative_check(r, s, in.horizon, &makespan));
      CHECK_EQ(m.violation(x).max(), 0.0);
      CHECK_EQ(m.objective_value(x), static_cast<double>(makespan));
      CHECK(cumulative_starts(r, x) == s);
      return ++schedules < 20;
    });
    const int deadline = some_deadline(rng, in, optimum(in));
    const CumulDeadline a = cumulative_deadline(r, deadline, {}), b = cumulative_deadline(q, deadline, {});
    CHECK(a.end == b.end && a.states == b.states && a.start == b.start);
  }
}

// Every change of a model of jobs is another model: not read, whatever the order; and the solve with the switch on is
// the one with it off, up to the work of the look. Every build runs all 12 rounds: some changes apply to few draws (a
// gap in a window), and each must be refused at least once.
TEST(cumulative_reads_nothing_else) {
  Rng rng(10);
  std::vector<int> refused(kChanges, 0);
  int solved = 0;
  for (int round = 0; round < 12; ++round) {
    for (int kind = 0; kind < kChanges; ++kind) {
      const CumulInstance in = family(rng, (round + kind) % 4, 200);
      Draft d = draft(in);
      double offset = 0.0;
      if (!change(rng, in, d, kind, &offset)) continue;
      Model m = build(d, &rng);
      m.obj_offset = offset;
      CumulInstance r;
      const char* reason = nullptr;
      long long looked = 0, scratch = 0;
      const bool read_it = cumulative_read(m, &r, &reason, &looked, &scratch, 1LL << 40);
      CHECK(!read_it && reason);
      if (read_it) std::printf("  change %s read\n", kChangeNames[kind]);
      CHECK(looked <= 4LL * (m.num_rows() + m.num_cols() + m.A.nnz()));
      refused[at(kind)] += !read_it;
      if (round % 3 != 0) continue;
      const SolverParams p = quiet();
      const milp_test::ScopedEnv env("MILP_CUMULATIVE", "1");
      const CumulativeCounts before = cumulative_counts();
      const SolveResult on = solve(m, p);
      CHECK(since(before).looked == 1 && since(before).recognized == 0);
      const milp_test::ScopedEnv none("MILP_CUMULATIVE", "0");
      const SolveResult off = solve(m, p);
      CHECK(off.status == on.status && off.x == on.x && off.stats.nodes == on.stats.nodes);
      CHECK_EQ(off.stats.lp_iterations, on.stats.lp_iterations);
      // The look's work alone (none for a change seen before anything is looked at, such as the offset).
      CHECK_EQ(on.stats.work, off.stats.work + looked);
      ++solved;
    }
  }
  for (int kind = 0; kind < kChanges; ++kind) {
    std::printf("  %-12s %d refused\n", kChangeNames[kind], refused[at(kind)]);
    CHECK(refused[at(kind)] > 0);
  }
  std::printf("  %d changed models solved with the switch on and off\n", solved);
}

// Models of other kinds and sizes: the reading stops at the first thing that is not so, having looked at no more than the
// model has, and the memory it would hold is known before it holds any.
TEST(cumulative_reads_linear_models_only) {
  Rng rng(11);
  const CumulInstance in = family(rng, 3);
  const Model m = build(draft(in), &rng);
  CumulInstance r;
  const char* reason = nullptr;
  long long looked = 0, scratch = 0;
  REQUIRE(cumulative_read(m, &r, &reason, &looked, &scratch, 1LL << 40));
  const long long needed = scratch;
  CHECK(!cumulative_read(m, &r, &reason, &looked, &scratch, needed - 1) && reason == kCumulativeMemory);
  CHECK(scratch == needed && looked <= 2LL * m.num_cols());
  Model most = m;
  most.sense = ObjSense::Maximize;
  CHECK(!cumulative_read(most, &r, &reason, &looked, &scratch, 1LL << 40) && looked == 0);
  Model two = m;
  Objective o;
  o.cols = {0};
  o.coefs = {1.0};
  o.priority = -1;
  two.objectives.push_back(o);
  CHECK(!cumulative_read(two, &r, &reason, &looked, &scratch, 1LL << 40) && looked == 0);
  // An LP: the same model without its binaries' integrality.
  Model lp = m;
  for (VarType& t : lp.col_type) t = VarType::Continuous;
  CHECK(!cumulative_read(lp, &r, &reason, &looked, &scratch, 1LL << 40));
  // Semi-continuous starts.
  Model semi = m;
  for (VarType& t : semi.col_type) {
    if (t == VarType::Binary) t = VarType::SemiContinuous;
  }
  CHECK(!cumulative_read(semi, &r, &reason, &looked, &scratch, 1LL << 40));
  // Demands of 2^40: read while durations times demands stay within 2^53 in sum, where every sum of loads is exact.
  const long long large = 1LL << 40;
  for (const int last : {4095, 4096}) {
    const CumulInstance heavy = jobs_of(large, 8200, {{1, 2, 4096, large}, {1, 2, last, large}, {1, 2, 1, large}});
    CHECK_EQ(cumulative_read(build(draft(heavy)), &r, &reason, &looked, &scratch, 1LL << 40), last == 4095);
  }
}

TEST(cumulative_solves_against_the_optimum) {
  Rng rng(12);
  const CumulativeCounts c0 = cumulative_counts();
  const milp_test::ScopedEnv moves("MILP_DEBUG_CUMULATIVE_MOVES", "2000");
  const int count = 40;  // in every build: the first models without any schedule come late in the draws
  int proven = 0, infeasible = 0, placed = 0;
  for (int i = 0; i < count; ++i) {
    const CumulInstance in = family(rng, i % 4, 400);
    const Model m = build(draft(in), &rng);
    const double best = best_of(in);
    const SolverParams p = quiet(1 + i % 3, i % 2 == 0);
    const CumulativeCounts before = cumulative_counts();
    milp_test::ScopedEnv env("MILP_CUMULATIVE", "0");
    const SolveResult off = solve(m, p);
    CHECK(holds(m, off, best, p) && off.status == (best == kInf ? Status::Infeasible : Status::Optimal));
    CHECK_EQ(since(before).looked, 0);  // off: not even a look
    for (const char* mode : {"1", "2", "3"}) {
      env.set("MILP_CUMULATIVE", mode);
      const CumulativeCounts was = cumulative_counts();
      const SolveResult r = solve(m, p);
      const CumulativeCounts n = since(was);
      CHECK(n.looked == 1 && n.recognized == 1 && n.tried == 1);
      CHECK(holds(m, r, best, p));
      if (best == kInf) {
        // No schedule at all: nothing concluded, the ordinary solve proves that there is no point.
        CHECK(r.status == Status::Infeasible && n.proven == 0);
        infeasible += *mode == '1';
        continue;
      }
      CHECK(r.status == Status::Optimal);
      if (*mode == '3') {  // the ordinary solve's point, from the schedule placed: within its tolerances
        CHECK_NEAR(r.objective, best, 1e-6);
        CHECK(n.proven == 0 && n.incumbent + n.capped == 1);
        placed += static_cast<int>(n.incumbent);
        continue;
      }
      CHECK(n.proven == 1);
      CHECK(r.has_solution && !r.gap_open && r.objective == best && r.bound == best);
      CHECK_EQ(r.stats.nodes, 0);
      CHECK_EQ(r.stats.lp_iterations, 0);
      CHECK(r.stats.work > 0);
      CHECK_EQ(m.violation(r.x).max(), 0.0);
      proven += *mode == '1';
    }
  }
  std::printf("  %d models, %d proven, %d without a point, %d placed alone\n", count, proven, infeasible, placed);
  CHECK_EQ(since(c0).proven, 2 * proven);
  CHECK(proven > count / 2 && infeasible > 0 && placed > 0);
}

// Nothing set, or set to nothing, is 1 (T-0898): the same solve in every field, the answer the makespan proven; 0 is off,
// without even a look at the model.
TEST(cumulative_default) {
  Rng rng(898);
  int proven = 0;
  for (int i = 0; i < 12; ++i) {
    const CumulInstance in = family(rng, i % 4, 400);
    const Model m = build(draft(in), &rng);
    const double best = best_of(in);
    if (best == kInf) continue;  // nothing concluded: the ordinary solve's (the test above)
    const SolverParams p = quiet();
    milp_test::ScopedEnv env("MILP_CUMULATIVE", "1");
    const SolveResult set = solve(m, p);
    for (const char* value : {static_cast<const char*>(nullptr), ""}) {
      env.set("MILP_CUMULATIVE", value);
      const CumulativeCounts before = cumulative_counts();
      const SolveResult r = solve(m, p);
      CHECK(since(before).looked == 1 && since(before).proven == 1);
      CHECK(r.status == Status::Optimal && r.objective == best && r.bound == best);
      CHECK(r.status == set.status && r.objective == set.objective && r.bound == set.bound && r.x == set.x);
      CHECK_EQ(r.stats.nodes, 0);
      CHECK_EQ(r.stats.work, set.stats.work);
    }
    env.set("MILP_CUMULATIVE", "0");
    const CumulativeCounts before = cumulative_counts();
    CHECK(holds(m, solve(m, p), best, p));
    CHECK_EQ(since(before).looked, 0);
    ++proven;
  }
  CHECK(proven > 6);
}

// The control of the whole solves: a step of the proof broken on purpose must give answers that the oracle calls wrong, on
// models where it matters, with the proof alone (MILP_CUMULATIVE=2; a schedule placed before the proof hides some). 3 (a
// capped search raising M's bound) with a small cap; 5 (the durations of M's rows, not those of the events, and the point
// unchecked) on models whose events end a slot later or earlier. Whole, the same models with the same caps are answered
// right.
TEST(cumulative_broken_proofs_give_wrong_answers) {
  const milp_test::ScopedEnv env("MILP_CUMULATIVE", "2");
  for (const int broken : {1, 2, 3, 4, 5}) {
    for (const bool control : {true, false}) {
      const milp_test::ScopedEnv how("MILP_DEBUG_CUMULATIVE", control ? std::to_string(broken).c_str() : "0");
      milp_test::ScopedEnv cap;
      if (broken == 3) cap.set("MILP_DEBUG_CUMULATIVE_STATES", "3");
      Rng rng(13);
      int wrong = 0;
      // A broken step whose mistake the run's own checks mostly catch (a schedule that ends before a deadline excluded is
      // refused, and no deadline left is no answer) needs more models to show one that gets through.
      const int count = broken == 1 || broken == 3 ? 160 : 40;
      for (int i = 0; i < count; ++i) {
        const int lag = broken == 5 ? (i % 2 ? 1 : -1) : 0;
        CumulInstance in = family(rng, i % 4, 300, lag > 0 ? 1 : 0);
        if (lag < 0) {
          for (CumulJob& j : in.jobs) j.duration = std::max(j.duration, 2);
          in = jobs_of(in.capacity, std::max(in.horizon, in.upper()), in.jobs);
        }
        const Model m = build(draft(in, lag), &rng);
        // The jobs of the model: with lagged events their occupation is lag slots more, the makespan as written.
        double best = best_of(in);
        if (lag != 0) {
          Model plain = m;
          const milp_test::ScopedEnv off("MILP_CUMULATIVE", "0");
          SolverParams p = quiet();
          p.mip_rel_gap = 0.0;
          const SolveResult r = solve(plain, p);
          REQUIRE(r.status == Status::Optimal || r.status == Status::Infeasible);
          best = r.status == Status::Optimal ? r.objective : kInf;
        }
        SolverParams p = quiet();
        p.mip_rel_gap = 0.0;
        const SolveResult r = solve(m, p);
        wrong += !holds(m, r, best, p);
      }
      std::printf("  proof step %d %s: %d of %d wrong\n", broken, control ? "left out" : "whole", wrong, count);
      CHECK_EQ(wrong > 0, control);
    }
  }
}

// Past a cap nothing more is proven: the ordinary solve answers, with M's lower bound the least deadline not excluded.
TEST(cumulative_cap_goes_on) {
  Rng rng(14);
  const milp_test::ScopedEnv env("MILP_CUMULATIVE", "2");
  int capped = 0, raised = 0;
  for (int i = 0; i < 6; ++i) {
    const CumulInstance in = chain(rng, 4, i % 2);
    const Model m = build(draft(in), &rng);
    const double best = best_of(in);
    const CumulInstance r = read(m);
    CumulRunOptions o;
    o.mode = 2;
    const CumulRun whole = cumulative_run(r, o);
    REQUIRE(whole.end == CumulRunEnd::Optimal);
    for (const long long states : {1LL, 2LL, whole.most_states / 2, whole.most_states - 1, whole.most_states}) {
      if (states < 1) continue;
      const milp_test::ScopedEnv cap("MILP_DEBUG_CUMULATIVE_STATES", std::to_string(states).c_str());
      const CumulativeCounts before = cumulative_counts();
      const SolverParams p = quiet(1 + i % 2, i % 4 < 2);
      const SolveResult s = solve(m, p);
      const CumulativeCounts n = since(before);
      CHECK(n.tried == 1 && n.capped == (states < whole.most_states) && n.proven == (states >= whole.most_states));
      CHECK(s.status == Status::Optimal && holds(m, s, best, p));
      if (n.capped) CHECK(s.stats.lp_iterations > 0 || s.stats.nodes > 0);
      capped += static_cast<int>(n.capped);
      raised += static_cast<int>(n.raised);
    }
  }
  std::printf("  %d solves past a cap, %d with M's bound raised\n", capped, raised);
  CHECK(capped >= 12 && raised > 0);
}

// The limits of the solve: the status of the limit, no point, and a bound only from deadlines whose search was exhausted.
TEST(cumulative_limits_of_the_solve) {
  Rng rng(15);
  const milp_test::ScopedEnv env("MILP_CUMULATIVE", "1");
  const milp_test::ScopedEnv moves("MILP_DEBUG_CUMULATIVE_MOVES", "20000");
  const CumulInstance in = chain(rng, 7, 0);
  const Model m = build(draft(in), &rng);
  const double best = static_cast<double>(optimum(in));
  SolverParams p = quiet();
  const SolveResult whole = solve(m, p);
  CHECK(whole.status == Status::Optimal && whole.objective == best && whole.bound == best);
  p.time_limit = 0.0;
  SolveResult r = solve(m, p);
  CHECK(r.status == Status::TimeLimit && !is_finite(r.bound) && !r.has_solution);
  std::atomic<bool> flag{true};
  p = quiet();
  p.interrupt = &flag;
  r = solve(m, p);
  CHECK(r.status == Status::Interrupted && !is_finite(r.bound) && !r.has_solution);
  // The work limit, anywhere: reached, the solve ends with it, and the same limit gives the same end. The look at the
  // model comes before the first time the run asks; then at most the work of kPoll states or moves passes the limit.
  p = quiet();
  p.work_limit = 0.0;
  const double look = static_cast<double>(solve(m, p).stats.work);
  int stopped = 0, bounded = 0;
  for (int k = 0; k <= 40; ++k) {
    p = quiet();
    p.work_limit = static_cast<double>(whole.stats.work) * k / 40.0;
    const CumulativeCounts before = cumulative_counts();
    r = solve(m, p);
    CHECK(r.status == Status::IterationLimit || r.status == Status::Optimal);
    CHECK(holds(m, r, best, p));
    CHECK_EQ(since(before).stopped, r.status == Status::IterationLimit);
    if (r.status == Status::IterationLimit) {
      CHECK(!r.has_solution && (!is_finite(r.bound) || r.bound < best));
      CHECK(static_cast<double>(r.stats.work) <= std::max(p.work_limit, look) + 200000.0);
      bounded += is_finite(r.bound);
      ++stopped;
    }
    const SolveResult again = solve(m, p);
    CHECK(again.status == r.status && again.x == r.x && again.stats.work == r.stats.work && again.bound == r.bound);
  }
  std::printf("  %d of 41 work limits reached, %d with a bound\n", stopped, bounded);
  CHECK(stopped > 5 && bounded > 0);
  // Without deterministic mode the work limit is none, as documented.
  p = quiet(1, false);
  p.work_limit = 0.0;
  CHECK(solve(m, p).status == Status::Optimal);
  // A memory limit too low for the tables: not tried, nothing allocated, the ordinary solve has its say.
  const CumulInstance small = jobs_of(3, 8, {{1, 4, 3, 3}, {1, 4, 3, 3}});
  const Model s = build(draft(small));
  p = quiet();
  p.mem_limit_mb = 0;
  const CumulativeCounts before = cumulative_counts();
  r = solve(s, p);
  CHECK(holds(s, r, 7.0, p));
  CHECK(since(before).looked == 1 && since(before).recognized == 0);
}

// The callback and the trace see the point once; a callback that asks to stop on it still has the proof's answer.
TEST(cumulative_callback_and_trace) {
  Rng rng(16);
  const milp_test::ScopedEnv env("MILP_CUMULATIVE", "1");
  const milp_test::ScopedEnv moves("MILP_DEBUG_CUMULATIVE_MOVES", "2000");
  for (int i = 0; i < 6; ++i) {
    const CumulInstance in = family(rng, i % 4, 300);
    const double best = best_of(in);
    if (best == kInf) continue;
    const Model m = build(draft(in), &rng);
    SolverParams p = quiet();
    p.trace_incumbents = true;
    int calls = 0;
    std::vector<double> x;
    p.on_incumbent = [&](const std::vector<double>& point, double objective, double bound) {
      CHECK(objective == best && bound <= best && m.violation(point).max() == 0.0);
      x = point;
      ++calls;
      return i % 2 == 1;
    };
    const SolveResult r = solve(m, p);
    CHECK(r.status == Status::Optimal && r.objective == best && r.bound == best && x == r.x && calls == 1);
    REQUIRE(!r.incumbent_trace.empty());
    CHECK_EQ(r.incumbent_trace.front().source, std::string("cumulative schedule"));
  }
}

// What the attempt does not handle goes to the ordinary solve before the model is looked at.
TEST(cumulative_leaves_to_the_ordinary_solve) {
  const milp_test::ScopedEnv env("MILP_CUMULATIVE", "1");
  const CumulInstance in = jobs_of(3, 8, {{1, 4, 3, 3}, {1, 4, 2, 2}, {2, 3, 1, 1}});
  const Model m = build(draft(in));
  const double best = best_of(in);
  const CumulativeCounts c0 = cumulative_counts();
  // A start: a schedule's point, and no point at all.
  const CumulInstance r = read(m);
  std::vector<int> s;
  optimum(r, &s);
  const std::vector<double> start = cumulative_point(r, s);
  CHECK_EQ(m.violation(start).max(), 0.0);
  for (int kind = 0; kind < 2; ++kind) {
    const std::vector<double> x = kind ? std::vector<double>(start.size(), 0.0) : start;
    const SolverParams p = quiet();
    CHECK(holds(m, solve(m, p, x), best, p));
  }
  SolverParams p = quiet();
  p.duals = 2;
  SolveResult q = solve(m, p);
  CHECK(q.status == Status::Optimal && holds(m, q, best, p) && q.has_duals);
  p = quiet();
  p.node_limit = 0;
  CHECK(holds(m, solve(m, p), best, p));
  {
    const milp_test::ScopedEnv cutoff("MILP_CUTOFF", "1e9");
    p = quiet();
    CHECK(holds(m, solve(m, p), best, p));
  }
  {
    const milp_test::ScopedEnv only("MILP_PRESOLVE_ONLY", "1");
    CHECK(solve(m, quiet()).status == Status::Unknown);
  }
  CHECK_EQ(since(c0).looked, 0);
  // The stages of several objectives are solves of a solve.
  Model two = m;
  Objective o;
  o.cols = {0};
  o.coefs = {1.0};
  o.priority = -1;
  two.objectives.push_back(o);
  CHECK(solve(two, quiet()).status == Status::Optimal);
  CHECK_EQ(since(c0).tried, 0);
  // The mirrored model is another one: solved by the ordinary solve.
  Model most = m;
  most.sense = ObjSense::Maximize;
  for (double& c : most.obj) c = -c;
  const SolveResult mirrored = solve(most, quiet());
  CHECK(mirrored.status == Status::Optimal);
  CHECK_NEAR(mirrored.objective, -best, 1e-6);
  CHECK_EQ(since(c0).tried, 0);
}

// Solves side by side give what they give alone.
TEST(cumulative_solves_side_by_side) {
  Rng rng(17);
  const milp_test::ScopedEnv env("MILP_CUMULATIVE", "1");
  const milp_test::ScopedEnv moves("MILP_DEBUG_CUMULATIVE_MOVES", "20000");
  std::vector<Model> m;
  for (const int n : {5, 6, 7}) m.push_back(build(draft(chain(rng, n, 0)), &rng));
  const SolverParams p = quiet();
  std::vector<SolveResult> alone, both(6);
  for (const Model& q : m) alone.push_back(solve(q, p));
  std::vector<std::thread> t;
  for (size_t i = 0; i < 6; ++i) t.emplace_back([&, i] { both[i] = solve(m[i % 3], p); });
  for (std::thread& q : t) q.join();
  for (size_t i = 0; i < 6; ++i) {
    const SolveResult& a = alone[i % 3];
    CHECK(a.status == Status::Optimal && a.status == both[i].status && a.x == both[i].x && a.bound == both[i].bound);
    CHECK_EQ(a.stats.work, both[i].stats.work);
  }
}
