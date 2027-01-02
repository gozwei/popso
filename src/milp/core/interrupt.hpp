#pragma once
// User interrupts of a running solve.
//
// solve() (solver/solver.hpp) installs the solve's interrupt flags (SolverParams::interrupt and its
// own, set by the incumbent callback) as the calling thread's current flags; every thread the
// solver starts inherits them (wrap the thread body in inherit_interrupt). Long-running
// loops (simplex and barrier iterations, the branch-and-bound loop, presolve rounds, heuristics)
// poll interrupted() and stop as if a time limit had been reached; solve() then reports
// Status::Interrupted. Setting the flag is a single atomic store, so it may be done from any
// thread or a signal handler (std::atomic<bool> is lock-free on every supported platform).
//
// The flag is per solve (thread-local pointer), so separate models solved concurrently in
// different threads do not interrupt each other.
//
// A third flag belongs to the running branch-and-bound search (SearchStopScope): the search sets it
// once it has solved the problem (an incumbent meets the trivial objective bound), which stops the
// LPs, cut loop and heuristics still running for it the same way.

#include <atomic>
#include <chrono>
#include <limits>
#include <utility>

#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"

namespace milp {

namespace detail {
// The current thread's stop state: up to two interrupt flags (solve() combines the caller's flag
// with its own, which the incumbent callback sets), the search's flag (see SearchStopScope) and a
// deadline (see DeadlineScope).
struct InterruptState {
  const std::atomic<bool>* flag = nullptr;
  const std::atomic<bool>* flag2 = nullptr;
  const std::atomic<bool>* search = nullptr;
  const std::atomic<bool>* local = nullptr;  // see LocalStopScope
  std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max();
};
inline thread_local InterruptState t_interrupt;

inline bool interrupted(const InterruptState& s) {
  return (s.flag != nullptr && s.flag->load(std::memory_order_relaxed)) ||
         (s.flag2 != nullptr && s.flag2->load(std::memory_order_relaxed)) ||
         (s.search != nullptr && s.search->load(std::memory_order_relaxed)) ||
         (s.local != nullptr && s.local->load(std::memory_order_relaxed));
}

// Called with true when a thread started through inherit_interrupt begins, and with false when it ends (null: not
// called). The popso program sets it under MILP_CRASH_TRACE=1 (apps/crash_trace.cpp: each thread's alternate
// signal stack, so that its crash report survives a stack overflow). It changes nothing the solver computes.
using ThreadHook = void (*)(bool start);
inline std::atomic<ThreadHook> thread_hook{nullptr};
}  // namespace detail

// True once the current solve has been interrupted (cheap: thread-local loads and relaxed atomic
// loads). Ignores the deadline.
inline bool interrupted() { return detail::interrupted(detail::t_interrupt); }

// True once the current deadline (DeadlineScope) has passed; reads the clock only when a deadline
// is set.
inline bool deadline_passed() {
  const auto d = detail::t_interrupt.deadline;
  return d != std::chrono::steady_clock::time_point::max() && clock_now() >= d;
}

// Seconds until the current deadline (negative once it has passed); infinity without one, and then the clock is not read.
inline double deadline_left() {
  const auto d = detail::t_interrupt.deadline;
  if (d == std::chrono::steady_clock::time_point::max()) return std::numeric_limits<double>::infinity();
  return std::chrono::duration<double>(d - clock_now()).count();
}

// interrupted() or deadline_passed(): for loops that poll interrupts at a fine grain (inside a
// factorization) and should honour a time limit just as fast.
inline bool interrupted_or_expired() { return interrupted() || deadline_passed(); }

// Makes `flag` (and `flag2`, if any) the current thread's interrupt flags for the scope's
// lifetime. The search flag and the deadline are kept.
class InterruptScope {
 public:
  explicit InterruptScope(const std::atomic<bool>* flag, const std::atomic<bool>* flag2 = nullptr)
      : saved_(detail::t_interrupt) {
    detail::t_interrupt.flag = flag;
    detail::t_interrupt.flag2 = flag2;
  }
  ~InterruptScope() { detail::t_interrupt = saved_; }
  InterruptScope(const InterruptScope&) = delete;
  InterruptScope& operator=(const InterruptScope&) = delete;

 private:
  detail::InterruptState saved_;
};

// Makes `flag` the current thread's search flag for the scope's lifetime, unless one is set already
// (a search inside another one, e.g. a sub-MIP, keeps the outer search's flag, which stops it too).
// The other flags and the deadline are kept.
class SearchStopScope {
 public:
  explicit SearchStopScope(const std::atomic<bool>* flag) : saved_(detail::t_interrupt.search) {
    if (saved_ == nullptr) detail::t_interrupt.search = flag;
  }
  ~SearchStopScope() { detail::t_interrupt.search = saved_; }
  SearchStopScope(const SearchStopScope&) = delete;
  SearchStopScope& operator=(const SearchStopScope&) = delete;

 private:
  const std::atomic<bool>* saved_;
};

// Makes `flag` the current thread's local stop flag for the scope's lifetime (also inside a search
// that has a search flag already): stops work a search runs beside its tree (the root heuristics in
// the background) once the tree has ended. The other flags and the deadline are kept.
class LocalStopScope {
 public:
  explicit LocalStopScope(const std::atomic<bool>* flag) : saved_(detail::t_interrupt.local) {
    detail::t_interrupt.local = flag;
  }
  ~LocalStopScope() { detail::t_interrupt.local = saved_; }
  LocalStopScope(const LocalStopScope&) = delete;
  LocalStopScope& operator=(const LocalStopScope&) = delete;

 private:
  const std::atomic<bool>* saved_;
};

// Lifts the current thread's search and local stop flags for the scope's lifetime: a short computation that decides
// on a point the search has found and that the search's end must not cut short (an interrupted LP reports a time
// limit). The user's interrupt flags and the deadline are kept.
class SearchStopLift {
 public:
  SearchStopLift() : search_(detail::t_interrupt.search), local_(detail::t_interrupt.local) {
    detail::t_interrupt.search = nullptr;
    detail::t_interrupt.local = nullptr;
  }
  ~SearchStopLift() {
    detail::t_interrupt.search = search_;
    detail::t_interrupt.local = local_;
  }
  SearchStopLift(const SearchStopLift&) = delete;
  SearchStopLift& operator=(const SearchStopLift&) = delete;

 private:
  const std::atomic<bool>* search_;
  const std::atomic<bool>* local_;
};

// Sets the current thread's deadline to `seconds` from now (no later than an enclosing one; an
// infinite or NaN value keeps the enclosing deadline) for the scope's lifetime. Threads started
// with inherit_interrupt inside the scope inherit it.
class DeadlineScope {
 public:
  explicit DeadlineScope(double seconds) : saved_(detail::t_interrupt.deadline) {
    using clock = std::chrono::steady_clock;
    if (!(seconds < 1e9)) return;  // ~30 years: no deadline (also NaN)
    const auto d = clock_now() + std::chrono::duration_cast<clock::duration>(
                                      std::chrono::duration<double>(seconds > 0.0 ? seconds : 0.0));
    if (d < saved_) detail::t_interrupt.deadline = d;
  }
  ~DeadlineScope() { detail::t_interrupt.deadline = saved_; }
  DeadlineScope(const DeadlineScope&) = delete;
  DeadlineScope& operator=(const DeadlineScope&) = delete;

 private:
  std::chrono::steady_clock::time_point saved_;
};

// Wraps a thread body so that it runs with the creating thread's interrupt flags and deadline, and counts the quadratic
// kernels' work where that thread does (work::KernelScope):
// std::thread t(inherit_interrupt([&] { ... }));
template <class F>
auto inherit_interrupt(F f) {
  return [state = detail::t_interrupt, kernels = work::kernels_counted(), f = std::move(f)]() mutable {
    const detail::ThreadHook hook = detail::thread_hook.load(std::memory_order_acquire);
    if (hook) hook(true);
    const detail::InterruptState saved = detail::t_interrupt;
    detail::t_interrupt = state;
    {
      const work::KernelScope count(kernels);
      f();
    }
    detail::t_interrupt = saved;
    if (hook) hook(false);
  };
}

}  // namespace milp
