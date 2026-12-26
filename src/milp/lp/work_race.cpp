#include "milp/lp/work_race.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

#include "milp/core/heap_count.hpp"
#include "milp/core/interrupt.hpp"
#include "milp/core/once_switch.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"

namespace milp {

namespace {

constexpr long long kNoEnd = std::numeric_limits<long long>::max();

// One method's elapsed Work: its record, a mark at the first poll in every slice, and its end. poll and finish are
// called on the method's thread, begin before it runs, end and wait_past by the other method's too, the rest once both
// threads are done.
class Side {
 public:
  struct Mark {
    long long work = 0, iterations = 0;
  };

  Side(long long slice, bool wins_ties) : slice_(std::max(1LL, slice)), wins_ties_(wins_ties) {}

  // False: this method has lost to one that ended at `other_end` (kNoEnd: none has yet) and stops. Only a poll that is
  // recorded says so.
  bool poll(long long work, long long iterations, long long other_end) {
    if (stopped_) return false;
    if (work < next_) return true;
    next_ = (work / slice_ + 1) * slice_;
    marks_.push_back({work, iterations});
    stopped_ = lost_at(work, other_end);
    pass(work, false);
    return !stopped_;
  }
  void finish(long long work, long long iterations, bool result) {
    last_ = {work, iterations};
    if (result) end_.store(work, std::memory_order_release);
    pass(work, true);
  }
  void begin(long long work) { pass(work, false); }

  // Waits until this method has ended or its Work has come to `work`: from then on end() tells for good whether it
  // ended below that. False: give_up ended the wait.
  template <class GiveUp>
  bool wait_past(long long work, const GiveUp& give_up) {
    std::unique_lock<std::mutex> lk(mu_);
    while (!done_ && passed_ < work) {
      if (give_up()) return false;
      cv_.wait_for(lk, std::chrono::milliseconds(100));
    }
    return true;
  }
  long long end() const { return end_.load(std::memory_order_acquire); }  // kNoEnd: no result (yet)
  const Mark& last() const { return last_; }

  // The state to report for a method that lost to one that ended at `end`.
  const Mark& at(long long end) const {
    for (const Mark& m : marks_) {
      if (lost_at(m.work, end)) return m;
    }
    return last_;
  }
  void drop_marks() { std::vector<Mark>().swap(marks_); }

 private:
  bool lost_at(long long work, long long other_end) const { return wins_ties_ ? work > other_end : work >= other_end; }
  void pass(long long work, bool done) {
    {
      const std::lock_guard<std::mutex> lk(mu_);
      passed_ = work;
      done_ = done;
    }
    cv_.notify_all();
  }

  const long long slice_;
  const bool wins_ties_;
  long long next_ = 0;
  bool stopped_ = false;
  std::vector<Mark> marks_;
  Mark last_;
  std::atomic<long long> end_{kNoEnd};
  std::mutex mu_;
  std::condition_variable cv_;
  long long passed_ = 0;  // under mu_, as done_: the Work of the last mark
  bool done_ = false;
};

// The barrier's thread; joined (told to stop first) when an exception leaves the race.
struct BarrierThread {
  std::atomic<bool> stop{false};
  std::thread thread;
  ~BarrierThread() {
    stop.store(true);
    if (thread.joinable()) thread.join();
  }
};

}  // namespace

WorkRaceResult race_by_work(DualSimplex& lp, const SparseMatrix& A, const std::vector<double>& cost,
                            const std::vector<double>& col_lb, const std::vector<double>& col_ub,
                            const std::vector<double>& row_lb, const std::vector<double>& row_ub,
                            const WorkRaceOptions& opt) {
  WorkRaceResult res;
  const Timer timer;
  Side simplex(opt.slice, true), barrier(opt.slice, false);
  // The counted heap (core/heap_count.hpp; the tree's memory limit reads it) must not see how far the loser came or which
  // of the barrier's helper threads had work. So whatever the barrier's side holds is allocated and freed under a
  // count of its own, which nobody reads, and what it hands over is copied on this thread.
  lp.set_schedule_free();
  std::atomic<long long> aside{0};
  std::optional<DualSimplex> blp;
  BarrierStats bs;
  if (opt.run_barrier) {
    // Copied here and not when the barrier starts: the simplex is in the middle of its solve then.
    const heap::Redirect to_aside(&aside);
    blp.emplace(lp);
  }
  LpStatus bst = LpStatus::NumericalError;

  const long long w0 = work::now();
  long long outside = 0;  // of this thread's count since w0: added by sync
  const auto elapsed = [&] { return work::now() - w0 - outside; };
  // The elapsed Work at which the run's work stop ends the race for the barrier, known once the simplex has ended without
  // a result (kNoEnd: not yet, or no stop): syncs bring it down until then.
  std::atomic<long long> run_end{kNoEnd};

  BarrierThread bt;
  const auto start_barrier = [&](long long start) {
    res.barrier_start = start;
    barrier.begin(start);
    // At this thread's work stop as it is now the barrier stops by itself; run_end is never later.
    const long long left = work::stop_left();
    const heap::Redirect to_aside(&aside);
    bt.thread = std::thread(inherit_interrupt([&, start, left] {
      heap::redirect_thread(&aside);
      const long long b0 = work::now();
      const work::StopScope work_stop(left >= 0 ? b0 + left : -1);
      const auto now = [&] { return start + work::now() - b0; };
      BarrierOptions bo = opt.barrier;
      bo.stop = &bt.stop;
      bo.count_work = true;
      bo.go_on = [&] {
        if (opt.debug_poll) opt.debug_poll(true);
        return barrier.poll(now(), 0, std::min(simplex.end(), run_end.load(std::memory_order_acquire)));
      };
      bst = barrier_solve(*blp, A, cost, col_lb, col_ub, row_lb, row_ub, bo, &bs);
      barrier.finish(now(), 0, bst == LpStatus::Optimal && bs.used);
    }));
  };

  const auto clock_ended = [&] { return interrupted_or_expired() || timer.elapsed() >= opt.simplex.time_limit; };
  long long sync_stop = -1;  // the simplex's Work where sync stopped it
  std::function<bool(long long)> sync;
  if (opt.sync) {
    sync = [&](long long iterations) {
      // A sync belongs to the race if the barrier has not ended at less Work. One that does not is left out, and the
      // simplex goes on to its next recorded poll, which stops it.
      if (res.barrier_start >= 0 && (!barrier.wait_past(elapsed(), clock_ended) || elapsed() > barrier.end())) return true;
      const long long before = work::now();
      const bool go_on = opt.sync(iterations);
      outside += work::now() - before;
      if (!go_on && sync_stop < 0) sync_stop = elapsed();
      return go_on;
    };
  }
  if (blp && opt.delay <= 0) start_barrier(0);
  if (opt.prepare) opt.prepare(lp, sync);

  LpOptions so = opt.simplex;
  long long next_sync = opt.sync_every;
  so.checkpoint = [&](long long iterations) {
    if (sync_stop >= 0) return false;  // in prepare
    if (opt.debug_poll) opt.debug_poll(false);
    if (blp && res.barrier_start < 0 && elapsed() >= opt.delay) start_barrier(elapsed());
    if (sync && opt.sync_every > 0 && iterations >= next_sync) {
      next_sync = iterations + opt.sync_every;
      if (!sync(iterations)) return false;
    }
    return simplex.poll(elapsed(), iterations, barrier.end());
  };
  so.checkpoint_every = 1;
  if (opt.prepare) so.time_limit -= timer.elapsed();  // both limits are from the race's start
  const long long it0 = lp.iterations();
  const LpStatus sst = lp.solve(so);
  const bool result = sst == LpStatus::Optimal || sst == LpStatus::Infeasible || sst == LpStatus::Unbounded;
  res.sync_stopped = !result && sync_stop >= 0;  // that ends the race as a result would
  // No sync comes any more. Where the work stop ended the simplex, nothing is left and this is the simplex's own Work.
  const long long left = work::stop_left();
  const long long limit = !result && !res.sync_stopped && left >= 0 ? elapsed() + left : kNoEnd;
  run_end.store(limit, std::memory_order_release);
  simplex.finish(res.sync_stopped ? sync_stop : elapsed(), lp.iterations() - it0, result || res.sync_stopped);
  // The clock ended the simplex (or the user): the barrier too, whose LU factorizations see this flag only.
  if (simplex.end() == kNoEnd && clock_ended()) bt.stop.store(true);
  if (bt.thread.joinable()) bt.thread.join();

  const bool started = res.barrier_start >= 0;
  res.status = sst;
  const bool by_simplex = simplex.end() != kNoEnd && simplex.end() <= barrier.end();
  if (by_simplex) {
    if (result) res.winner = RaceWinner::Simplex;
    res.work = simplex.end();
  } else if (barrier.end() < limit) {
    res.winner = RaceWinner::Barrier;
    res.work = barrier.end();
    res.status = bst;
    res.barrier = bs;
    // The simplex's arrays go first (their capacity depends on where it stopped, and an assignment would keep it).
    // So does this thread's memory of failed searches, which the call below clears.
    { const DualSimplex loser(std::move(lp)); }
    {
      const heap::Redirect to_aside(&aside);
      blp->forget_reach_forests();
    }
    lp = DualSimplex(*blp);
  } else {
    res.work = std::min(limit, std::max(simplex.last().work, started ? barrier.last().work : 0LL));
  }
  const Side::Mark s = res.winner == RaceWinner::Barrier ? simplex.at(res.work) : simplex.last();
  res.simplex_work = s.work;
  res.simplex_iterations = s.iterations;
  if (started) {
    res.barrier_work = res.winner == RaceWinner::Barrier ? res.work : barrier.at(by_simplex ? res.work : limit).work;
    res.barrier_ended = by_simplex && res.barrier_work < res.work;
    if (res.winner == RaceWinner::Barrier || res.barrier_ended) res.barrier_status = bst;
    res.barrier_over_storage = res.barrier_ended && bs.crossover.lu_over_storage;
  }
  work::add(res.work - elapsed());
  const heap::Redirect to_aside(&aside);  // allocated there
  blp.reset();
  bs = BarrierStats();
  barrier.drop_marks();
  return res;
}

long long race_held_bytes(long long nnz, long long rows, long long cols) {
  // Two simplex copies (their matrix by rows and by columns, a factorization, some twenty arrays over all variables: see
  // lp/row_seed.cpp), the problem itself and the model it came from. neos-3402454-bohle, 8.9 million nonzeros and 2.9
  // million rows: 3739 MB, 3342 MB resident in the default mode's race.
  return 2 * (72 * nnz + 320 * (rows + cols)) + 24 * nnz + 200 * (rows + cols);
}

long long race_factor_budget(long long nnz, long long rows, long long cols, double limit_mb) {
  if (!(limit_mb > 0.0)) return 0;
  const double limit = limit_mb * 1048576.0;
  const double held = static_cast<double>(race_held_bytes(nnz, rows, cols));
  if (held > 0.4 * limit) return -1;
  return std::max(1LL, static_cast<long long>((0.5 * limit - held) / 32.0));
}

long long race_lu_storage_limit(long long factor_budget) {
  const double f = once_switch(OnceSwitch::RaceLuBound);
  if (!(f > 0.0) || factor_budget <= 0) return 0;
  return std::max(1LL, static_cast<long long>(f * 32.0 * static_cast<double>(factor_budget)));
}

}  // namespace milp
