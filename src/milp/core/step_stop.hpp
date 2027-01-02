#pragma once
// A stop test for one step that counts its own work and brings it to the thread's count (work.hpp) only at its end:
// probing, the clique extension and the integer fold under MILP_PRESOLVE_DEADLINE=2 (T-1358).
//
// Made at the step's start (StepStop::here()), it takes the calling thread's stop state with it: the interrupt flags and
// the deadline (interrupt.hpp), and what is left to the work stop (work.hpp). A loop then asks stop(work) with the
// step's work so far, at places where it can end. True once the solve is interrupted, the deadline has passed or `work` has
// used what was left; from then on it stays true. The flags and the clock are looked at once per kEvery units, so that
// a call costs one comparison otherwise. In deterministic mode the solver sets a work stop and no deadline (solver.cpp:
// solve_presolved), so the answer is a function of the work alone.
//
// The state is a copy: a helper thread of the step may ask its own copy (after()), whatever its own flags are.
//
// A default-made StepStop never stops and reads nothing: the steps are what they were.

#include <algorithm>
#include <chrono>
#include <limits>

#include "milp/core/interrupt.hpp"
#include "milp/core/timer.hpp"
#include "milp/core/work.hpp"

namespace milp {

class StepStop {
 public:
  StepStop() = default;

  // With the calling thread's flags, deadline and work stop.
  static StepStop here() {
    StepStop s;
    s.state_ = detail::t_interrupt;
    const long long left = work::stop_left();
    if (left >= 0) s.left_ = left;
    s.next_ = std::numeric_limits<long long>::min();  // the first call looks
    return s;
  }

  // Whether the step is to end, `work` being its work so far (it does not fall from one call to the next).
  bool operator()(long long work) { return work >= next_ && look(work); }

  // Whether it has said so.
  bool stopped() const { return stopped_; }

  // The same stop for a part of the step that counts its work from 0, `used` being what the step has done before.
  StepStop after(long long used) const {
    StepStop s = *this;
    if (next_ == kNever) return s;
    if (s.left_ != kNever) s.left_ = std::max(0LL, s.left_ - used);
    s.next_ = std::numeric_limits<long long>::min();
    return s;
  }

 private:
  static constexpr long long kNever = std::numeric_limits<long long>::max();
  static constexpr long long kEvery = 100000;

  bool look(long long work) {
    if (stopped_) return true;
    if (work >= left_ || detail::interrupted(state_) ||
        (state_.deadline != std::chrono::steady_clock::time_point::max() && clock_now() >= state_.deadline)) {
      next_ = std::numeric_limits<long long>::min();
      return stopped_ = true;
    }
    next_ = std::min(left_, work > kNever - kEvery ? kNever : work + kEvery);
    return false;
  }

  detail::InterruptState state_;
  long long left_ = kNever;  // the work after which the step ends
  long long next_ = kNever;  // the next look at the flags, the clock and left_
  bool stopped_ = false;
};

}  // namespace milp
