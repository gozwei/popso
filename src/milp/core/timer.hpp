#pragma once

#include <chrono>
#include <cmath>
#include <cstdlib>

namespace milp {

// MILP_DEBUG_CLOCK_SCALE = f (development only; unset or 1: off): the solver's clock runs f times as fast as
// the real one, so f = 4 behaves like a machine four times slower (every piece of work takes four times as long
// on the solver's clock) without being one. Every time the solver reads (Timer, clock_now(), the deadlines of
// interrupt.hpp) goes through it. Its use: a deterministic run must give the same counts at any f, so a count
// that moves with f is a decision the clock makes (T-0055). Read once per process.
inline double debug_clock_scale() {
  static const double scale = [] {
    const char* e = std::getenv("MILP_DEBUG_CLOCK_SCALE");
    if (e == nullptr) return 1.0;
    const double v = std::strtod(e, nullptr);
    return v > 0.0 && std::isfinite(v) ? v : 1.0;
  }();
  return scale;
}

// The solver's clock: std::chrono::steady_clock, scaled by debug_clock_scale() from the first reading on.
// Its time points are steady_clock's, so they mix with code that keeps steady_clock::time_point; do not mix
// its readings with steady_clock::now() (nor give its time points to a condition variable's wait_until: wait
// for a real duration instead).
struct SolverClock {
  using base = std::chrono::steady_clock;
  using rep = base::rep;
  using period = base::period;
  using duration = base::duration;
  using time_point = base::time_point;
  static constexpr bool is_steady = true;
  static time_point now() noexcept {
    const time_point t = base::now();
    const double s = debug_clock_scale();
    if (s == 1.0) return t;
    static const time_point epoch = t;
    return epoch + std::chrono::duration_cast<duration>(std::chrono::duration<double, period>(
                       static_cast<double>((t - epoch).count()) * s));
  }
};

inline SolverClock::time_point clock_now() noexcept { return SolverClock::now(); }

class Timer {
 public:
  Timer() : start_(Clock::now()) {}
  void reset() { start_ = Clock::now(); }
  double elapsed() const { return std::chrono::duration<double>(Clock::now() - start_).count(); }

 private:
  using Clock = SolverClock;
  Clock::time_point start_;
};

}  // namespace milp
