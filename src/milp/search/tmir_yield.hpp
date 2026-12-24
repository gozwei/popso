#pragma once
// MILP_TMIR_YIELD (T-1043; default 0, off): the node tableau c-MIR separator's calls of a worker are spaced out
// while they cost a share of the tree's work and the node pool takes no cut of theirs.
//
// The existing control (Search::tmir_result) reads the bound's movement after the re-solve, so it never sees a
// call that added no row, a call without a finite gap, or any call of the deterministic mode: a separator whose
// cuts the pool always refuses keeps running at every fresh separation round.
//
//   0  off (nothing below runs)
//   1  count only: every call runs and nothing else changes; the rule is followed beside it on the calls it would
//      have run, and the outcome of those it would have skipped is recorded (TmirYieldTally, class 1)
//   2  the rule decides
//
// The rule, per worker and by counted work only (deterministic mode keeps its results):
//  - an eligible call is one that would run without the switch;
//  - a call is useful when the node pool selects a tableau cut of it that is not already a pool cut;
//  - a call that is not useful is a costly miss when the calls since the last useful one (or the start) took at
//    least kShare of the worker's other node work in the same time;
//  - the first kGuard calls always run. After kStreak costly misses the worker runs every 2nd eligible call, after
//    kStep further ones every 4th, then every 8th (kMaxInterval) and no fewer: these are the samples that find out
//    whether the separator has become useful;
//  - a useful call restores every call and starts the count again.
// The state is the Worker's, so a new search (a restart, a sub-MIP) starts afresh. The comparison of the selected
// tableau cuts with the pool (a few cuts a call, by length first) is not charged as work, so that a deterministic
// search in which the rule skips no call is the one without the switch.
//
// Measured (T-1043; deterministic, 2 threads, work limit 5e11) and left off. n3div36, two seeds: 21828 calls, 18 to
// 20% of the tree's counted work, no cut selected; the rule skips 86% of them and the tree gets 24 to 27% more nodes
// for the same work, but its bound is better with one seed (126325 for 126092) and worse with the other (125328 for
// 126486). fast0507 and rail507: 12 to 35% of the separator's work skipped, the same bound. supportcase33 and
// dano3_5: no call skipped. cflp_large_1, three seeds: useful calls are skipped, the trees have 1.3, 2.2 and 1.7
// times the nodes and 1.15, 1.00 and 0.86 times the work. Replayed on the same calls, a streak of 100 would skip none
// on cflp_large_1 and rail507 and still 84% on n3div36: a rule for a separator that never gives a cut, to be tried on
// other models than these.

#include <algorithm>
#include <string>

namespace milp {

// What one tableau call gave. Of the cuts made, `refused` never entered the node's selection, `fresh` were selected
// and are new to the pool, `dup` were selected and are pool cuts already.
struct TmirOutcome {
  long long work = 0, rows_left = 0;  // rows_left > 0: stopped by the separator's work budget
  long long made = 0, refused = 0, fresh = 0, dup = 0;
  bool finite_gap = true;  // statistics only: the rule does not need a gap
  bool useful() const { return fresh > 0; }
};

struct TmirYield {
  // Chosen on count-only traces of six models (deterministic, 2 threads, one seed; T-1043), before the models it is
  // judged on ran: on cflp_large_1 the useful calls come in groups, a worker's first after 3 to 66 misses in a row (0
  // of 452 calls empty, 29 useful). A streak of 8 (step 4) skipped 18 of the 29 with 59% of the calls' work there,
  // and useful calls on cflp_medium_1, gap_medium_1 and kasai; one of 30 (step 10) 4 of the 29 with 24% of the work,
  // and nothing on the other three. The share: a unit of the separator's work takes several times as long as one of a
  // node's (T-0945), so 1% of the work is already some percent of the time; kasai, where half of the calls are useful,
  // is at 0.9%.
  static constexpr int kGuard = 20, kStreak = 30, kStep = 10, kMaxInterval = 8;
  static constexpr double kShare = 0.01;

  long long calls = 0;  // calls that ran under the rule
  long long hits = 0;   // useful ones of them
  int interval = 1;    // every interval-th eligible call runs
  int wait = 0;         // eligible calls still to skip
  int misses = 0;       // costly misses since the last useful call or the last change of the interval
  long long work = 0;   // the calls' work since the last useful call
  long long node0 = 0;  // the worker's other node work at the last useful call

  // An eligible call is due: true if the rule skips it.
  bool skip() {
    if (wait == 0) return false;
    --wait;
    return true;
  }

  // A call that ran, and the worker's node work so far without its tableau calls.
  void record(const TmirOutcome& o, long long node_work) {
    ++calls;
    if (o.useful()) {
      ++hits;
      interval = 1;
      wait = misses = 0;
      work = 0;
      node0 = node_work;
      return;
    }
    work += o.work;
    if (static_cast<double>(work) >= kShare * static_cast<double>(node_work - node0)) ++misses;
    if (calls >= kGuard && interval < kMaxInterval && misses >= (interval == 1 ? kStreak : kStep)) {
      interval *= 2;
      misses = 0;
    }
    wait = interval - 1;
  }
};

// What became of the tableau calls and their cuts (MILP_TMIR_YIELD > 0). Class 0: calls the rule runs, class 1:
// calls it skips (at 1 they run all the same; at 2 only `calls` counts them).
struct TmirYieldTally {
  struct Class {
    long long calls = 0, work = 0;
    long long budget = 0, rows_left = 0;  // calls stopped by the separator's work budget, tableau rows not tried then
    long long empty = 0;                  // calls that made no cut
    long long made = 0;                   // cuts made; each is one of the next four
    long long refused = 0;                // by CutPool::add: too dense, not violated enough
    long long dropped = 0;                // by CutPool::select: the density rule, parallel to a better one, over the limit
    long long dup = 0;                    // selected, but a pool cut already (pool_separate adds that one by itself)
    long long selected = 0;               // selected and new
    long long useful = 0;                 // calls with a selected new cut
    long long applied = 0;                // selected cuts that were rows of the re-solve after the call itself
    // Of the pool's tableau cuts from node calls: added by a pool scan for the first time in a worker, added again
    // later, and rows (of either kind, and the applied ones) that were binding after a node LP.
    long long first = 0, again = 0, bound = 0;
    void add(const Class& o, int sign = 1) {
      for (long long Class::* f : {&Class::calls, &Class::work, &Class::budget, &Class::rows_left, &Class::empty,
                                   &Class::made, &Class::refused, &Class::dropped, &Class::dup, &Class::selected,
                                   &Class::useful, &Class::applied, &Class::first, &Class::again, &Class::bound}) {
        this->*f += sign * (o.*f);
      }
    }
  };
  Class c[2];
  long long no_gap = 0;      // calls at a node without a finite gap (no feedback to tmir_result)
  long long late_first = 0;  // workers whose first useful call came after the guard
  int max_interval = 1, mode = 0;  // mode: the switch's value where something was counted
  // One call of class k that ran.
  void count(int k, const TmirOutcome& o) {
    Class& r = c[k];
    ++r.calls;
    r.work += o.work, r.budget += o.rows_left > 0, r.rows_left += o.rows_left;
    r.empty += o.made == 0, r.made += o.made, r.refused += o.refused, r.dup += o.dup, r.selected += o.fresh;
    r.dropped += o.made - o.refused - o.fresh - o.dup;
    r.useful += o.useful();
    no_gap += !o.finite_gap;
  }
  void add(const TmirYieldTally& o, int sign = 1) {
    mode = std::max(mode, o.mode);
    c[0].add(o.c[0], sign), c[1].add(o.c[1], sign);
    no_gap += sign * o.no_gap, late_first += sign * o.late_first;
    max_interval = std::max(max_interval, o.max_interval);
  }
};

// The statistics lines for a tally (`of`: what was counted).
std::string tmir_yield_text(const TmirYieldTally& t, const char* of);

// Every search of the process (restarts and sub-MIPs too), added when a search ends; the solver prints the difference
// over a solve.
TmirYieldTally tmir_yield_counts();
void count_tmir_yield(const TmirYieldTally& t);

}  // namespace milp
