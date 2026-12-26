// The race of the dual simplex and the barrier decided by Work (lp/work_race.hpp) and the root LP that uses it in
// deterministic mode (MILP_DET_ROOT_RACE): the same outcome whichever thread the clock favours.

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "milp/core/heap_count.hpp"
#include "milp/core/model.hpp"
#include "milp/core/work.hpp"
#include "milp/lp/crossover.hpp"
#include "milp/lp/simplex.hpp"
#include "milp/lp/work_race.hpp"
#include "milp/solver/solver.hpp"
#include "scoped_switch.hpp"
#include "test_framework.hpp"

using namespace milp;
using milp_test::ScopedSwitch;

namespace {

struct Lp {
  SparseMatrix A;
  std::vector<double> c, cl, cu, rl, ru;
};

// min c'x, every row a sum of `per_row` columns >= 1, 0 <= x <= 1 (a covering relaxation: many pivots, optimal and
// bounded). The numbers are the generator's own output: the standard's distributions differ between libraries.
Lp cover_lp(Index m, Index n, Index per_row, unsigned seed) {
  std::mt19937 rng(seed);
  Lp lp;
  std::vector<Index> J, I;
  std::vector<double> V;
  for (Index i = 0; i < m; ++i) {
    std::vector<char> in(static_cast<size_t>(n), 0);
    for (Index k = 0; k < per_row; ++k) {
      const Index j = static_cast<Index>(rng() % static_cast<unsigned>(n));
      if (in[static_cast<size_t>(j)]) continue;
      in[static_cast<size_t>(j)] = 1;
      J.push_back(j), I.push_back(i), V.push_back(1.0);
    }
  }
  lp.A = SparseMatrix::from_triplets(n, m, J, I, V);
  for (Index j = 0; j < n; ++j) lp.c.push_back(1.0 + static_cast<double>(rng() % 1000) / 1000.0);
  lp.cl.assign(static_cast<size_t>(n), 0.0);
  lp.cu.assign(static_cast<size_t>(n), 1.0);
  lp.rl.assign(static_cast<size_t>(m), 1.0);
  lp.ru.assign(static_cast<size_t>(m), kInf);
  return lp;
}

// The same with the first `integers` columns binary (few of them: a large root LP and a small tree).
Model cover_mip(Index m, Index n, Index per_row, Index integers, unsigned seed) {
  const Lp lp = cover_lp(m, n, per_row, seed);
  ModelBuilder b;
  for (Index j = 0; j < n; ++j) {
    b.add_col("x" + std::to_string(j), lp.c[j], 0.0, 1.0, j < integers ? VarType::Binary : VarType::Continuous);
  }
  for (Index i = 0; i < m; ++i) b.add_row("r" + std::to_string(i), 1.0, kInf);
  for (Index j = 0; j < n; ++j)
    for (Index k = lp.A.begin(j); k < lp.A.end(j); ++k) b.add_coef(lp.A.index[k], j, 1.0);
  return b.build();
}

enum class Slow { None, Simplex, Barrier };

struct Outcome {
  WorkRaceResult r;
  long long counted = 0;  // what the race added to this thread's count
  long long heap = 0;     // and to the counted heap (core/heap_count.hpp), the simplex object it returns included
  long long iterations = 0;
  double objective = 0.0;
  Basis basis;
  std::vector<long long> syncs;  // the iterations at which the race called `sync`
};

// The race on lp; `slow` puts one thread to sleep at each of its polls, `simplex_work` is added to the simplex's count
// at each of its iterations (an LP that is hard for it). `limit` >= 0: this thread's work stop, from the race's start.
Outcome race(const Lp& lp, WorkRaceOptions o, Slow slow, long long simplex_work = 0, long long limit = -1) {
  o.debug_poll = [slow, simplex_work](bool barrier) {
    if (!barrier) work::add(simplex_work);
    if (slow == (barrier ? Slow::Barrier : Slow::Simplex)) std::this_thread::sleep_for(std::chrono::microseconds(300));
  };
  DualSimplex s;
  s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
  Outcome out;
  out.syncs.reserve(10000);  // not in the heap counted below
  if (o.sync) {
    o.sync = [&out, sync = o.sync](long long iterations) {
      out.syncs.push_back(iterations);
      return sync(iterations);
    };
  }
  heap::enable();
  const long long before = work::now(), heap_before = heap::counted();
  {
    const work::StopScope stop(limit >= 0 ? before + limit : -1);
    out.r = race_by_work(s, lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru, o);
  }
  out.heap = heap::counted() - heap_before;
  out.counted = work::now() - before;
  out.iterations = s.iterations();
  out.objective = s.objective();
  out.basis = s.get_basis();
  return out;
}

// How far the counted heap of two equal races may be apart. The count is of the blocks' usable sizes, and glibc hands
// out a block 16 bytes larger where the rest of the free one is too small to be a block of its own, so there it depends
// on what was freed before: 0 to 48 bytes in 111 pairs of these races, whose sizes asked for were equal (T-1141).
#if defined(__GLIBC__)
constexpr long long kHeapApart = 256;
#else
constexpr long long kHeapApart = 0;
#endif

void check_same(const Outcome& a, const Outcome& b) {
  CHECK(a.r.winner == b.r.winner);
  CHECK(a.r.status == b.r.status);
  CHECK(a.r.sync_stopped == b.r.sync_stopped);
  CHECK(a.syncs == b.syncs);
  CHECK(a.r.work == b.r.work);
  CHECK(a.r.simplex_work == b.r.simplex_work);
  CHECK(a.r.simplex_iterations == b.r.simplex_iterations);
  CHECK(a.r.barrier_work == b.r.barrier_work);
  CHECK(a.r.barrier_ended == b.r.barrier_ended);
  CHECK(a.r.barrier_start == b.r.barrier_start);
  CHECK(a.r.barrier.ipm.iterations == b.r.barrier.ipm.iterations);
  CHECK(a.r.barrier.cleanup_iterations == b.r.barrier.cleanup_iterations);
  CHECK(a.counted == b.counted);
  CHECK(std::llabs(a.heap - b.heap) <= kHeapApart);
  CHECK(a.iterations == b.iterations);
  CHECK(a.objective == b.objective);
  CHECK(a.basis.status == b.basis.status);
}

// The outcome with neither thread, the simplex's and the barrier's held up.
Outcome check_race(const Lp& lp, const WorkRaceOptions& o, long long simplex_work = 0, long long limit = -1) {
  race(lp, o, Slow::None, simplex_work, limit);  // this thread's scratch buffers have their size from here on
  const Outcome a = race(lp, o, Slow::None, simplex_work, limit);
  check_same(a, race(lp, o, Slow::Simplex, simplex_work, limit));
  check_same(a, race(lp, o, Slow::Barrier, simplex_work, limit));
  return a;
}

double simplex_optimum(const Lp& lp, long long* work = nullptr) {
  DualSimplex s;
  s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
  const long long before = work::now();
  CHECK(s.solve(LpOptions{}) == LpStatus::Optimal);
  if (work) *work = work::now() - before;
  return s.objective();
}

WorkRaceOptions options(long long delay = 0) {
  WorkRaceOptions o;
  o.slice = 20000;
  o.delay = delay;
  o.barrier.ipm.threads = 1;
  return o;
}

struct Run {
  Status status;
  double obj, bound;
  long long nodes, iters, work;
};

Run solve_root_race(const Model& m, int threads, double race_switch, double delay, bool busy, long long mem_limit_mb = 0) {
  const ScopedSwitch on(OnceSwitch::DetRootRace, race_switch), at(OnceSwitch::DetRootRaceDelay, delay);
  std::atomic<bool> stop{false};
  std::vector<std::thread> burn;
  for (int k = 0; busy && k < 2; ++k) {
    burn.emplace_back([&stop] {
      volatile double x = 1.0;
      while (!stop.load(std::memory_order_relaxed)) x = x * 1.0000001 + 1e-9;
    });
  }
  SolverParams sp;
  sp.verbosity = 0;
  sp.threads = threads;
  sp.deterministic = true;
  sp.node_limit = 200;
  sp.time_limit = 300.0;
  if (mem_limit_mb > 0) sp.mem_limit_mb = mem_limit_mb;
  const SolveResult r = solve(m, sp);
  stop = true;
  for (std::thread& t : burn) t.join();
  return {r.status, r.has_solution ? r.objective : kInf, r.bound, r.stats.nodes, r.stats.lp_iterations, r.stats.work};
}

bool same(const Run& a, const Run& b) {
  return a.status == b.status && a.obj == b.obj && a.bound == b.bound && a.nodes == b.nodes && a.iters == b.iters &&
         a.work == b.work;
}

}  // namespace

TEST(work_race_simplex_wins) {
  const Lp lp = cover_lp(60, 200, 8, 1);
  long long alone = 0;
  const double ref = simplex_optimum(lp, &alone);
  const Outcome o = check_race(lp, options());
  CHECK(o.r.winner == RaceWinner::Simplex);
  CHECK(o.r.status == LpStatus::Optimal);
  CHECK_NEAR(o.objective, ref, 1e-7);
  // The simplex's solve is the one without a race; the barrier's Work is what it had done at the end, not after it.
  CHECK(o.r.work == alone);
  CHECK(o.r.simplex_work == alone);
  CHECK(o.counted == alone);
  CHECK(o.r.simplex_iterations == o.iterations);
  CHECK(o.r.barrier_start == 0);
  CHECK(o.r.barrier_work >= o.r.work);
  CHECK(!o.r.barrier_ended);
}

TEST(work_race_barrier_wins) {
  const Lp lp = cover_lp(60, 200, 8, 1);
  const double ref = simplex_optimum(lp);
  const long long hard = 5000000;  // per simplex iteration
  for (const long long delay : {0LL, 12000000LL}) {
    const Outcome o = check_race(lp, options(delay), hard);
    CHECK(o.r.winner == RaceWinner::Barrier);
    CHECK(o.r.status == LpStatus::Optimal);
    CHECK_NEAR(o.objective, ref, 1e-7);
    CHECK(o.r.barrier.used);
    CHECK(o.r.barrier.ipm_work > 0);
    CHECK(o.r.barrier.crossover_work > 0);
    // The delay ends at the first iteration past it and is part of the elapsed Work.
    CHECK(o.r.barrier_start >= delay && o.r.barrier_start < delay + 2 * hard);
    CHECK(o.r.work == o.r.barrier_work);
    CHECK(o.r.work >= o.r.barrier_start + o.r.barrier.ipm_work + o.r.barrier.crossover_work + o.r.barrier.cleanup_work);
    CHECK(o.counted == o.r.work);
    CHECK(o.r.simplex_work > o.r.work);
    CHECK(o.r.simplex_iterations > 0);
    CHECK(o.iterations == o.r.barrier.cleanup_iterations);
  }
}

// The result where the two ends are close: the winner is the one with less Work on either side of the tie.
TEST(work_race_close_ends) {
  const Lp lp = cover_lp(60, 200, 8, 1);
  int simplex = 0, barrier = 0;
  long long last = -1;
  for (long long hard = 1000; hard <= 10000000; hard *= 3) {
    const Outcome o = check_race(lp, options(), hard);
    if (o.r.winner == RaceWinner::Simplex) {
      ++simplex;
      CHECK(barrier == 0);
      CHECK(o.r.barrier_work >= o.r.work);
    } else {
      ++barrier;
      CHECK(o.r.simplex_work > o.r.work);
      CHECK(last < 0 || o.r.work == last);  // the barrier's own Work, whatever the simplex's
      last = o.r.work;
    }
  }
  CHECK(simplex > 0 && barrier > 0);
}

TEST(work_race_barrier_absent) {
  const Lp lp = cover_lp(60, 200, 8, 2);
  long long alone = 0;
  simplex_optimum(lp, &alone);
  // Not started: the simplex ends before the delay, or the memory rule forbids it.
  Outcome o = check_race(lp, options(1000000000000LL));
  CHECK(o.r.winner == RaceWinner::Simplex && o.r.work == alone);
  CHECK(o.r.barrier_start == -1 && o.r.barrier_work == 0);
  WorkRaceOptions no = options();
  no.run_barrier = false;
  o = check_race(lp, no);
  CHECK(o.r.winner == RaceWinner::Simplex && o.r.work == alone);
  CHECK(o.r.barrier_start == -1);
  // Gives up at its factor's budget: the simplex goes on, however slow.
  no = options();
  no.barrier.ipm.max_factor_nnz = 1;
  o = check_race(lp, no, 1000000);
  CHECK(o.r.winner == RaceWinner::Simplex);
  CHECK(o.r.barrier_ended && o.r.barrier_work < o.r.work);
}

// The bound of the crossover's LU storage (T-1157): one that every factorization would pass ends the barrier's side, and
// the simplex goes on, however slow; one that none passes changes nothing.
TEST(work_race_lu_storage_limit) {
  const Lp lp = cover_lp(60, 200, 8, 2);
  const Outcome free = check_race(lp, options(), 1000000);
  CHECK(free.r.winner == RaceWinner::Barrier);
  CHECK(!free.r.barrier.crossover.lu_over_storage && free.r.barrier.crossover.lu_storage_peak == 0);
  WorkRaceOptions o = options();
  o.barrier.lu_storage_limit = 1LL << 40;
  const Outcome wide = check_race(lp, o, 1000000);
  check_same(free, wide);
  const long long peak = wide.r.barrier.crossover.lu_storage_peak;
  CHECK(peak > 0);
  o.barrier.lu_storage_limit = peak;
  check_same(free, check_race(lp, o, 1000000));
  for (const long long limit : {1LL, peak - 1}) {
    o.barrier.lu_storage_limit = limit;
    const Outcome tight = check_race(lp, o, 1000000);
    CHECK(tight.r.winner == RaceWinner::Simplex);
    CHECK(tight.r.barrier_ended && tight.r.barrier_over_storage);
    CHECK(tight.r.barrier_work < tight.r.work);
    CHECK_NEAR(tight.objective, free.objective, 1e-7);
  }
}

// An infeasible LP is the simplex's to end; its work stop ends both at the same Work.
TEST(work_race_infeasible_and_work_stop) {
  Lp lp = cover_lp(40, 120, 6, 3);
  lp.cu.assign(lp.cu.size(), 0.1);
  Outcome o = check_race(lp, options());
  CHECK(o.r.winner == RaceWinner::Simplex);
  CHECK(o.r.status == LpStatus::Infeasible);

  lp = cover_lp(60, 200, 8, 1);
  std::vector<Outcome> runs;
  for (const Slow slow : {Slow::None, Slow::Simplex, Slow::Barrier}) {
    const work::StopScope stop(work::now() + 50000);
    runs.push_back(race(lp, options(), slow));
  }
  CHECK(runs[0].r.winner == RaceWinner::None);
  CHECK(runs[0].r.status == LpStatus::TimeLimit);
  CHECK(runs[0].r.work >= 50000);
  for (const Outcome& r : runs) check_same(runs[0], r);
}

// The caller's checkpoint, its own work outside the race; a starting basis inside it.
TEST(work_race_sync_and_prepare) {
  const Lp lp = cover_lp(60, 200, 8, 1);
  long long alone = 0;
  simplex_optimum(lp, &alone);
  WorkRaceOptions o = options(alone / 2);
  o.sync_every = 5;
  o.sync = [](long long) {
    work::add(1000000);
    return true;
  };
  o.prepare = [](DualSimplex&, const std::function<bool(long long)>& sync) {
    work::add(7);
    CHECK(sync(0));
  };
  const Outcome a = check_race(lp, o);
  CHECK(a.r.winner == RaceWinner::Simplex);
  CHECK(a.r.work == alone + 7);
  CHECK(a.r.barrier_start >= alone / 2 && a.r.barrier_start < alone);
  CHECK(a.counted == a.r.work + 1000000LL * static_cast<long long>(a.syncs.size()));
  // The barrier beside it changes no sync: they are those of the simplex alone.
  o.run_barrier = false;
  const Outcome b = check_race(lp, o);
  CHECK(b.r.barrier_start == -1);
  CHECK(a.syncs.size() > 3 && a.syncs == b.syncs);
}

// Syncs while the barrier runs: those up to its end take place, none after it, whichever thread is ahead.
TEST(work_race_sync_beside_the_barrier) {
  const Lp lp = cover_lp(60, 200, 8, 1);
  WorkRaceOptions o = options();
  o.sync_every = 1;
  o.sync = [](long long) { return true; };
  size_t last = 0;
  int wins = 0;
  for (const long long hard : {160000LL, 80000LL, 40000LL, 20000LL}) {  // the barrier's end: about 600000
    const Outcome a = check_race(lp, o, hard);
    if (a.r.winner != RaceWinner::Barrier) continue;
    ++wins;
    // A sync an iteration, each with `hard` Work and a little of the pivot's own before it.
    CHECK(static_cast<long long>(a.syncs.size()) <= a.r.work / hard);
    CHECK(static_cast<long long>(a.syncs.size()) >= a.r.work / (hard + 10000) - 1);
    CHECK(a.syncs.size() > last);
    last = a.syncs.size();
  }
  CHECK(wins >= 3);
}

// A sync that stops the simplex ends the race at its Work, unless the barrier has ended at less.
TEST(work_race_sync_stops) {
  const Lp lp = cover_lp(60, 200, 8, 1);
  const double ref = simplex_optimum(lp);
  const long long hard = 20000;
  WorkRaceOptions o = options();
  o.sync_every = 1;
  int stopped = 0, barrier = 0;
  for (long long at = 1; at <= 40; at += 3) {
    o.sync = [at](long long iterations) { return iterations < at; };
    const Outcome a = check_race(lp, o, hard);
    if (a.r.sync_stopped) {
      ++stopped;
      CHECK(barrier == 0);
      CHECK(a.r.winner == RaceWinner::None);
      CHECK(a.syncs.back() == at);
      CHECK(a.r.work >= at * hard && a.counted == a.r.work);
      CHECK(a.r.barrier_start == 0 && a.r.barrier_work >= a.r.work && !a.r.barrier_ended);
    } else {
      ++barrier;
      CHECK(a.r.winner == RaceWinner::Barrier);
      CHECK_NEAR(a.objective, ref, 1e-7);
      CHECK(a.syncs.back() < at);
      CHECK(a.r.work < at * (hard + 10000));
    }
  }
  CHECK(stopped > 0 && barrier > 0);

  // In the starting basis: the simplex does not go on from it.
  o.prepare = [](DualSimplex&, const std::function<bool(long long)>& sync) {
    work::add(7);
    sync(0);
  };
  o.sync = [](long long) { return false; };
  Outcome a = check_race(lp, o, hard);
  CHECK(a.r.sync_stopped && a.r.work == 7 && a.syncs.size() == 1);
  // Before the barrier has started.
  o = options(1000000000000LL);
  o.sync_every = 5;
  o.sync = [](long long) { return false; };
  a = check_race(lp, o);
  CHECK(a.r.sync_stopped && a.r.winner == RaceWinner::None);
  CHECK(a.r.barrier_start == -1 && a.syncs.size() == 1);
}

// The run's limit is reached through the Work of the syncs (the feasibility-jump helper's) while the barrier runs: the
// race ends there, though the barrier's thread started with more Work left (T-1164: neos-2075418-temuka counted
// 2.89e11 of a limit of 2e11). A barrier that ends at less Work than the simplex had at the limit wins as without one.
TEST(work_race_run_limit_through_syncs) {
  const Lp lp = cover_lp(60, 200, 8, 1);
  const long long hard = 20000, helper = 50000;  // an iteration and a sync; the barrier's end: about 600000
  WorkRaceOptions o = options();
  o.sync_every = 1;
  o.sync = [](long long) {
    work::add(helper);
    return true;
  };
  const Outcome free = check_race(lp, o, hard);
  CHECK(free.r.winner == RaceWinner::Barrier);
  int stopped = 0, barrier = 0;
  for (long long limit = 300000; limit <= 3000000; limit += 300000) {
    const Outcome a = check_race(lp, o, hard, limit);
    if (a.r.winner == RaceWinner::Barrier) {
      ++barrier;
      check_same(a, free);
      CHECK(a.counted < limit);
      continue;
    }
    ++stopped;
    CHECK(barrier == 0);
    CHECK(a.r.winner == RaceWinner::None && !a.r.sync_stopped);
    CHECK(a.r.status == LpStatus::TimeLimit);
    // Within a sync and an iteration of the limit; the barrier had not ended there.
    CHECK(a.counted >= limit && a.counted < limit + helper + hard + 10000);
    CHECK(a.r.work == a.r.simplex_work && a.r.work < free.r.work);
    CHECK(a.counted == a.r.work + helper * static_cast<long long>(a.syncs.size()));
    CHECK(a.r.barrier_work >= a.r.work && a.r.barrier_work < a.r.work + o.slice + 200000);
  }
  CHECK(stopped >= 3 && barrier >= 2);
}

// The simplex drops out before the limit: the barrier has what the syncs up to there have left of it, and no more.
TEST(work_race_run_limit_of_the_barrier_alone) {
  const Lp lp = cover_lp(60, 200, 8, 1);
  const long long hard = 20000, helper = 50000;
  WorkRaceOptions o = options();
  o.simplex.iteration_limit = 5;
  o.sync_every = 1;
  o.sync = [](long long) {
    work::add(helper);
    return true;
  };
  const Outcome free = check_race(lp, o, hard);
  CHECK(free.r.winner == RaceWinner::Barrier);
  const long long synced = helper * static_cast<long long>(free.syncs.size());
  CHECK(synced > 0 && free.counted == free.r.work + synced);
  // Below, at and above the Work the barrier needs: at its end it has reached the limit, as the simplex would have.
  for (const long long more : {-100000LL, -1LL, 0LL, 1LL, 100000LL}) {
    const Outcome a = check_race(lp, o, hard, free.counted + more);
    if (more > 0) {
      check_same(a, free);
    } else {
      CHECK(a.r.winner == RaceWinner::None);
      CHECK(a.counted == free.counted + more);
      CHECK(a.r.barrier_work >= a.r.work);
    }
  }
}

TEST(work_race_memory_rule) {
  CHECK(race_factor_budget(8900000, 1450000, 1450000, 0.0) == 0);        // no limit
  CHECK(race_factor_budget(8900000, 1450000, 1450000, 8192.0) == -1);    // more than 40% held
  CHECK(race_factor_budget(8900000, 1450000, 1450000, 65536.0) > 0);
  const long long a = race_factor_budget(1000000, 100000, 100000, 4096.0);
  const long long b = race_factor_budget(1000000, 100000, 100000, 8192.0);
  CHECK(a > 0 && b == a + 2048LL * 1048576 / 32);
  // The crossover's LU storage: off, the factor's share in bytes, a part of it; no bound without a memory limit.
  {
    const ScopedSwitch off(OnceSwitch::RaceLuBound, 0.0);
    CHECK(race_lu_storage_limit(a) == 0);
  }
  {
    const ScopedSwitch on(OnceSwitch::RaceLuBound, 1.0);
    CHECK(race_lu_storage_limit(a) == 32 * a);
    CHECK(race_lu_storage_limit(0) == 0 && race_lu_storage_limit(-1) == 0);
  }
  const ScopedSwitch half(OnceSwitch::RaceLuBound, 0.5);
  CHECK(race_lu_storage_limit(a) == 16 * a);
}

// A thread given a counter counts there to its very end (its thread_local buffers are freed after its function), and so
// do the helpers that take the counter over; a Redirect inside such a thread ends at the thread's counter.
TEST(heap_count_redirected_thread) {
  if (!heap::enable()) return;
  const auto kept = []() -> std::vector<double>& {
    thread_local std::vector<double> v;
    return v;
  };
  std::atomic<long long> own{0}, inner{0};
  CHECK(heap::thread_redirect() == nullptr);
  long long before = 0;
  {
    std::thread t;
    {
      const heap::Redirect r(&own);  // the thread object's own block
      before = heap::counted();
      t = std::thread([&own, &inner, kept] {
        heap::redirect_thread(&own);
        kept().assign(100000, 1.0);
        {
          const heap::Redirect r2(&inner);
          kept().assign(200000, 1.0);  // allocated in the inner count, freed in the thread's
        }
        std::thread helper([kept, to = heap::thread_redirect()] {
          heap::redirect_thread(to);
          kept().assign(50000, 1.0);
        });
        helper.join();
      });
    }
    t.join();
  }
  CHECK(heap::counted() == before);
  CHECK(inner.load() >= 100000 * 8 - 65536);  // 200000 values less 100000, each block rounded to whole pages
  CHECK(own.load() == -inner.load());
  heap::redirect_thread(nullptr);
  CHECK(heap::thread_redirect() == nullptr);
}

// Crossover and barrier outside the race count what they did before: the simplex's part only.
TEST(work_race_barrier_counts_only_in_the_race) {
  const Lp lp = cover_lp(60, 200, 8, 1);
  long long counted[2];
  for (const bool on : {false, true}) {
    DualSimplex s;
    s.load(lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru);
    BarrierOptions bo;
    bo.count_work = on;
    BarrierStats bs;
    const long long before = work::now();
    CHECK(barrier_solve(s, lp.A, lp.c, lp.cl, lp.cu, lp.rl, lp.ru, bo, &bs) == LpStatus::Optimal);
    counted[on ? 1 : 0] = work::now() - before;
    if (!on) CHECK(bs.ipm_work == 0 && counted[0] == s.work());
  }
  CHECK(counted[1] > counted[0]);
}

TEST(det_root_race_reproducible) {
  if (std::getenv("MILP_DET_ROOT_RACE") == nullptr) CHECK(once_switch(OnceSwitch::DetRootRace) == 1.0);  // the default
  // The simplex wins the first root LP, the barrier the second, the race from the start (0) or from the middle of the
  // simplex's solve.
  for (const bool barrier : {false, true}) {
    const Model m = barrier ? cover_mip(400, 1200, 30, 8, 1) : cover_mip(120, 400, 10, 30, 1);
    const Run off = solve_root_race(m, 3, 0.0, 0.0, false);
    CHECK(off.status == Status::Optimal);
    long long work0 = 0;
    for (const double delay : {0.0, 300000.0}) {
      const Run a = solve_root_race(m, 3, 2.0, delay, false);
      CHECK(a.status == Status::Optimal);
      CHECK_NEAR(a.obj, off.obj, 1e-6);
      CHECK(same(a, solve_root_race(m, 3, 2.0, delay, true)));
      if (barrier) {
        CHECK(a.iters < off.iters);  // the simplex's iterations are not in it
        if (delay > 0.0) CHECK(a.work > work0);  // the delay is
      }
      work0 = a.work;
    }
    // At the default mode's sizes these models have no race: the switch changes nothing.
    CHECK(same(off, solve_root_race(m, 3, 1.0, 0.0, false)));
  }
}

// MILP_RACE_LU_BOUND at the root: a bound past which no factorization of the crossover goes changes nothing; one that
// the first would pass leaves the root LP to the simplex, the same in every run.
TEST(det_root_race_lu_bound) {
  const Model m = cover_mip(400, 1200, 30, 8, 1);
  const auto run = [&m](double bound, bool busy) {
    const ScopedSwitch lu(OnceSwitch::RaceLuBound, bound);
    return solve_root_race(m, 3, 2.0, 0.0, busy, 4096);
  };
  const Run off = run(0.0, false), wide = run(1.0, false), tight = run(1e-9, false);
  CHECK(off.status == Status::Optimal);
  CHECK(same(off, wide));
  CHECK(tight.status == Status::Optimal);
  CHECK_NEAR(tight.obj, off.obj, 1e-6);
  CHECK(tight.iters > off.iters);  // the simplex's iterations are in it
  CHECK(same(tight, run(1e-9, true)));
}
