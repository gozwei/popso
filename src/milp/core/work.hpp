#pragma once
// Work count of a solve (SolveStats::work, SolverParams::work_limit): elementary operations estimated from
// quantities the code already counts, about 1 ns each (the simplex's DualSimplex::work() units, the
// separators' Separator::work(), entries touched by propagation and conflict analysis, cut pool scans,
// presolve passes, the feasibility-jump helper's effort (its local searches and conflict search) and sub-MIPs, as
// far as the deterministic search has synchronized with it).
//
// MILP_QP_WORK (OnceSwitch::QpWork, off; T-1130) adds the kernels of the quadratic routes, which otherwise count
// nothing: the factorizations and solves of the QP barrier, the conic method and the QP checks (SparseCholesky::
// count_work), the matrix products and vectors around them, the active-set method's operations, and the MIQP tree's
// propagation and feasibility jump. With it these loops also poll stop_reached(), and SolverParams::work_limit stops
// the quadratic routes in deterministic mode. They count what the algorithm does, not what the threads of a
// factorization do: the same count for any number of threads. A factorization is counted as a whole when it starts, so
// a stop comes at most one iteration late. The repair of the point found may go on past the stop, by kQpRepairWork at
// most (StopGrace, qp/qp_work.hpp). A part of a solve can have them counted without the switch (KernelScope).
//
// Each thread keeps a running count (now()); counted code adds to it (add()). The work of a region is the
// difference of the counts at its ends on one thread. Work a thread hands to other threads is collected:
// each helper (or task) moves what it did into a counter of its own (Collect), and the thread that waits
// for it adds that counter to its count (add) at a point where the search's result does not depend on the
// scheduling: the deterministic search's round barriers and job entries, the join of a pool. In
// deterministic mode the count of a solve is then a function of the computation only. Work on threads whose
// count nobody collects is not counted (the feasibility-jump thread's steps after the last point where the search
// synchronized with it: BranchAndBound's fj_sync).
//
// A thread may also carry a work stop (StopScope): a count at which the loops that poll stop_reached() (the
// simplex's iterations, the cut loop's rounds, the root's phases) stop as at a time limit. The deterministic
// search's root sets it (SearchOptions::work_stop, T-0315): the root's sequential code runs on the search thread,
// so the count at each poll, and with it the point where the root stops, is a function of the computation
// only. Inside a Collect the stop is off: such a task may run on any thread, and which tasks the calling
// thread runs (and with them its count within a task) depends on the scheduling. Where the root hands work to
// such a task, it gives the task a stop of its own relative to the task's start (a lane of root heuristic tasks, the
// feasibility-jump helper's sub-MIPs, a sub-MIP's one-thread tree: stop_left). Without SearchOptions::work_stop
// no stop is ever set, except by the solver around a quadratic model with a work limit, unless both MILP_QP_WORK and
// MILP_OA_WORK_LIMIT are off (solve_ordinary).
//
// MILP_ORIG_LP_WORK (T-1372; on since T-1422) also gives the thread the count at which the solve's own work limit falls
// (LimitScope), beside the stop: the LPs that check or repair a point on the problem before presolve (polish_point) are
// meant to outlive a stop, which may be a heuristic's share or a tree's end, but not that limit. Only they poll it. As
// the stop, it is off inside a Collect (a task's result may not depend on the thread that runs it); what runs there and
// makes such LPs sets it again from the work left at the task's start (limit_left).

#include <limits>

namespace milp::work {

namespace detail {
inline thread_local long long count = 0;
inline thread_local long long stop = std::numeric_limits<long long>::max();   // StopScope
inline thread_local long long limit = std::numeric_limits<long long>::max();  // LimitScope
inline thread_local bool kernels = false;                                     // KernelScope
}  // namespace detail

inline void add(long long w) { detail::count += w; }
inline long long now() { return detail::count; }

// True once this thread's count has reached its work stop (StopScope; never without one).
inline bool stop_reached() { return detail::count >= detail::stop; }

// The work left to this thread's work stop (0 once reached; -1: no stop), for a thread that continues this one's
// computation alone (a search's single tree thread).
inline long long stop_left() {
  if (detail::stop == std::numeric_limits<long long>::max()) return -1;
  return detail::count >= detail::stop ? 0 : detail::stop - detail::count;
}

// Sets this thread's work stop to the count `at` for the object's lifetime (at < 0: none; an enclosing stop that
// comes earlier is kept).
class StopScope {
 public:
  explicit StopScope(long long at) : saved_(detail::stop) {
    if (at >= 0 && at < detail::stop) detail::stop = at;
  }
  ~StopScope() { detail::stop = saved_; }
  StopScope(const StopScope&) = delete;
  StopScope& operator=(const StopScope&) = delete;

 private:
  long long saved_;
};

// Moves a work stop of this thread that would leave less than `units` from here out to that, for the object's lifetime
// (units <= 0, or no stop: nothing changes): what follows a stop and may not be left out, as a solve's time limit leaves
// a second for the repair of its point.
class StopGrace {
 public:
  explicit StopGrace(long long units) : saved_(detail::stop) {
    if (units > 0 && saved_ != std::numeric_limits<long long>::max() && saved_ - detail::count < units) {
      detail::stop = detail::count + units;
    }
  }
  ~StopGrace() { detail::stop = saved_; }
  StopGrace(const StopGrace&) = delete;
  StopGrace& operator=(const StopGrace&) = delete;

 private:
  long long saved_;
};

// The solve's work limit on this thread (MILP_ORIG_LP_WORK; none with the switch off), as the three above for the stop.
inline bool limit_reached() { return detail::count >= detail::limit; }
inline long long limit_left() {
  if (detail::limit == std::numeric_limits<long long>::max()) return -1;
  return detail::count >= detail::limit ? 0 : detail::limit - detail::count;
}

// Sets the count `at` as this thread's work limit for the object's lifetime (at < 0: none; an enclosing limit that comes
// earlier is kept).
class LimitScope {
 public:
  explicit LimitScope(long long at) : saved_(detail::limit) {
    if (at >= 0 && at < detail::limit) detail::limit = at;
  }
  ~LimitScope() { detail::limit = saved_; }
  LimitScope(const LimitScope&) = delete;
  LimitScope& operator=(const LimitScope&) = delete;

 private:
  long long saved_;
};

// StopGrace for the limit: a limit that would leave less than `units` from here moved out to that (units <= 0, or no
// limit: nothing changes).
class LimitGrace {
 public:
  explicit LimitGrace(long long units) : saved_(detail::limit) {
    if (units > 0 && saved_ != std::numeric_limits<long long>::max() && saved_ - detail::count < units) {
      detail::limit = detail::count + units;
    }
  }
  ~LimitGrace() { detail::limit = saved_; }
  LimitGrace(const LimitGrace&) = delete;
  LimitGrace& operator=(const LimitGrace&) = delete;

 private:
  long long saved_;
};

// The kernels of the quadratic routes count their work here also without MILP_QP_WORK (qp_work_on).
inline bool kernels_counted() { return detail::kernels; }

// Sets that (if `on`; an enclosing scope's is kept) for this thread and for the threads started from it
// (inherit_interrupt), for the object's lifetime. All of them, since a task's count may not depend on the thread it runs on.
class KernelScope {
 public:
  explicit KernelScope(bool on) : saved_(detail::kernels) { detail::kernels = saved_ || on; }
  ~KernelScope() { detail::kernels = saved_; }
  KernelScope(const KernelScope&) = delete;
  KernelScope& operator=(const KernelScope&) = delete;

 private:
  bool saved_;
};

// Moves the work done on this thread during the object's lifetime into *dst (added there, taken off this
// thread's count): a task that may run on any thread, its work added by whoever collects dst. No work stop and no
// work limit meanwhile (see above).
class Collect {
 public:
  explicit Collect(long long* dst) : dst_(dst), start_(now()), stop_(detail::stop), limit_(detail::limit) {
    detail::stop = detail::limit = std::numeric_limits<long long>::max();
  }
  ~Collect() {
    const long long d = now() - start_;
    detail::count -= d;
    *dst_ += d;
    detail::stop = stop_;
    detail::limit = limit_;
  }
  Collect(const Collect&) = delete;
  Collect& operator=(const Collect&) = delete;

 private:
  long long* dst_;
  long long start_;
  long long stop_;
  long long limit_;
};

}  // namespace milp::work
