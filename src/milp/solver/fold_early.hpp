#pragma once
// MILP_FOLD_SPLIT_EARLY (T-1103; default 1; 0: off; read once per solve): the incumbents of a search on the integer fold
// (MILP_FOLD_INT, presolve/int_fold.hpp) are split back into the unfolded columns while the search runs.
//
// The search's answer is a point of the folded problem, and the split that makes it one of the problem is an LP over all
// the unfolded columns. It is made after the search, so at the time limit it gets an allowance only (5 % of the limit, 2 to
// 10 s). neos-631710 (167052 columns, 9433 folded; 4 threads, 120 s) needs 3 to more than 6 s of its 6: 5 of 9 runs ended
// without a solution, and without a bound, though the search had held its incumbent since second 14.
//
// With the switch a thread beside the search splits its best incumbent, from half of the time limit on (level 1), or from
// the first incumbent on (level 2). One split at a time, of the best point there is when it starts, so it makes one split
// after the last improvement and then sleeps. A solve that ends in the first half of its limit pays nothing at level 1.
// At the end (solver.cpp, solve_int_folded) the allowance is the answer's:
//  - a split point as good as the answer is the answer. No other split is made. A split of it under way is waited for
//    within the allowance;
//  - otherwise the answer is split as without the switch, with the whole allowance (what is left of it, if the thread was
//    waited for in vain). No split of an older point is begun any more. One under way goes on beside the answer's while there
//    is no point at all, as the fall-back: at a limit of 60 s the allowance is 3 s, and a split of neos-631710's answer made
//    after the search needs 3 to more than 6. With a point held it is cancelled;
//  - if the answer's split fails, the search without the fold that follows starts from the best point split, and where a limit
//    leaves no room for that search the point is the answer. The bound of the folded search holds for the problem (the fold
//    is a relaxation at the same cost) and is kept too, also when no point was split.
//
// Deterministic mode (T-1117): how far the thread got, and at level 1 whether it began, is up to the clock. So the answer is
// split as without the switch in every case, and if that fails with time left the search without the fold is the one there is
// without the switch: it does not start from the thread's point, nor is that the answer. The point is kept for the end of
// that search, and is taken only where the time limit or an interrupt ended it, which are no function of the input anyway.
// The bound is the folded search's own and is always kept.
//
// The thread changes nothing the search computes: its work is not counted (core/work.hpp), nor its memory (heap_count.hpp;
// the resident size has it; the points that change hands between threads are in memory past the count), and only the time it
// takes from the search's threads shows. The end of the search stops it.

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "milp/core/heap_count.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/types.hpp"
#include "milp/presolve/int_fold.hpp"

namespace milp {

// MILP_FOLD_SPLIT_EARLY: 0 (off), 1 (the default) or 2.
int fold_split_early();

// MILP_DEBUG_FOLD_SPLIT (development; 0, the default, does nothing), for tests of what follows when the split of the answer
// after the search does not end within its allowance, which takes a problem too large for a test. 1: that split fails.
// 2: and the thread beside the search takes the first incumbent only. 3: and it finds no point for any. 4: the split after
// the search works, but the thread's first one does not end by itself (a split that takes longer than the search).
int fold_split_debug();
// The split of the answer after the search fails (1 to 3).
bool fold_split_fails();

class EarlySplit {
 public:
  // Splits points of `fold` from the time `from` on, each until the time `until` at the latest (seconds of `timer`). Both
  // objects must outlive this one.
  EarlySplit(const IntFold& fold, const Timer& timer, double from, double until);
  ~EarlySplit();  // stops a split under way
  EarlySplit(const EarlySplit&) = delete;
  EarlySplit& operator=(const EarlySplit&) = delete;

  // A point of the folded problem that the search found, and its split point if the caller has it already. From any
  // thread. A point that is no better than an earlier one is dropped.
  void offer(const std::vector<double>& y, const std::vector<double>* x = nullptr);

  struct Held {
    heap::scratch_vector<double> x;  // the best point split, in the unfolded columns; empty: none
    double value = kInf;             // what the folded point costs
    double at = 0.0, seconds = 0.0;  // when its split ended, and what it took
    bool own = false;                // finish() split it
    std::vector<double> point() const { return {x.begin(), x.end()}; }
  };
  // Splits y in at most `limit` seconds: a point in x, or false.
  using Split = std::function<bool(const std::vector<double>& y, double limit, std::vector<double>& x)>;
  // Ends the thread, with a point for y, the search's answer, if one can be had in `limit` seconds: the thread's, if it holds
  // one as good as y, is splitting one or has just been given one; else by a call of `split` on this thread. With `own_first`
  // that call is made in every case, and its point is the one held. If it fails and no point is held, a split of an older one
  // that is under way gets what is left of `limit`, `fallback` seconds at most.
  const Held& finish(const std::vector<double>& y, double limit, double fallback, bool own_first, const Split& split);
  // After finish: the same point, and whether it is as good as y.
  const Held& held() const { return held_; }
  bool answers(const std::vector<double>& y) const;
  // The value of the point the thread is splitting now; kInf: none (tests).
  double splitting() const;

 private:
  void run();
  double value_of(const std::vector<double>& y) const;  // its integers rounded, as the split takes them

  const IntFold& fold_;
  const Timer& timer_;
  const double from_, until_;
  const int debug_;

  mutable std::mutex mu_;  // of all below but the atomics
  std::condition_variable cv_;
  heap::scratch_vector<double> next_;  // the best point offered, until its split starts
  double next_value_ = kInf;  // of the best point offered, also after that
  long long offered_ = 0;
  bool busy_ = false;  // a split is under way, of a point of this value:
  double busy_value_ = kInf;
  Held held_;

  std::atomic<bool> stop_{false}, skip_{false};  // the thread ends; the split under way ends
  std::atomic<long long> heap_{0};               // the thread's memory, kept out of the search's count
  std::thread thread_;
};

}  // namespace milp
