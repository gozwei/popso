#include "milp/solver/fold_early.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <new>
#include <utility>

#include "milp/core/heap_count.hpp"
#include "milp/core/interrupt.hpp"

namespace milp {

int fold_split_early() {
  const char* v = std::getenv("MILP_FOLD_SPLIT_EARLY");
  return v ? std::clamp(std::atoi(v), 0, 2) : 1;
}

int fold_split_debug() {
  const char* v = std::getenv("MILP_DEBUG_FOLD_SPLIT");
  return v ? std::clamp(std::atoi(v), 0, 4) : 0;
}

bool fold_split_fails() {
  const int debug = fold_split_debug();
  return debug >= 1 && debug <= 3;
}

namespace {

// Values of folded points, both computed by value_of: equal but for rounding.
bool as_good(double value, double answer) { return value <= answer + 1e-9 * std::max(1.0, std::abs(answer)); }

// Real seconds in which the solver's clock (core/timer.hpp) moves by `seconds`, at most a minute: the waits are repeated.
std::chrono::duration<double> real_time(double seconds) {
  return std::chrono::duration<double>(std::clamp(seconds, 0.0, 60.0) / debug_clock_scale());
}

}  // namespace

EarlySplit::EarlySplit(const IntFold& fold, const Timer& timer, double from, double until)
    : fold_(fold), timer_(timer), from_(from), until_(until), debug_(fold_split_debug()) {
  thread_ = std::thread(inherit_interrupt([this] { run(); }));
}

EarlySplit::~EarlySplit() {
  if (!thread_.joinable()) return;
  {
    const std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  thread_.join();
}

double EarlySplit::value_of(const std::vector<double>& y) const {
  const MipProblem& p = fold_.problem();
  std::vector<double> z = y;
  for (Index c = 0; c < p.num_cols(); ++c) {
    if (p.is_int[c]) z[c] = std::round(z[c]);
  }
  return p.objective(z);
}

void EarlySplit::offer(const std::vector<double>& y, const std::vector<double>* x) {
  if (static_cast<Index>(y.size()) != fold_.problem().num_cols()) return;
  const heap::Redirect aside(&heap_);
  const double value = value_of(y);
  {
    const std::lock_guard<std::mutex> lk(mu_);
    if (!(value < next_value_) || ((debug_ == 2 || debug_ == 3) && offered_ > 0)) return;
    ++offered_;
    next_value_ = value;
    if (x) {
      next_.clear();
      held_ = Held{{x->begin(), x->end()}, value, timer_.elapsed(), 0.0, false};
    } else {
      next_.assign(y.begin(), y.end());
    }
  }
  cv_.notify_all();
}

void EarlySplit::run() {
  // Its own flags alone: a split goes on after an interrupt or at the end of the search until finish() says so.
  const InterruptScope own(&stop_, &skip_);
  const SearchStopLift lift;
  const heap::Redirect aside(&heap_);
  bool hang = debug_ == 4;
  std::unique_lock<std::mutex> lk(mu_);
  while (!stop_) {
    if (next_.empty()) {
      cv_.wait(lk);
      continue;
    }
    if (const double early = from_ - timer_.elapsed(); early > 0.0) {
      cv_.wait_for(lk, real_time(early));
      continue;
    }
    std::vector<double> y;
    try {
      y.assign(next_.begin(), next_.end());
    } catch (const std::bad_alloc&) {
      // Left empty: as a split that fails (below).
    }
    next_.clear();
    const double value = next_value_, t0 = timer_.elapsed();
    busy_ = true, busy_value_ = value;
    skip_ = false;
    lk.unlock();
    std::vector<double> x;
    bool ok = false;
    try {
      while (hang && !stop_ && !skip_ && timer_.elapsed() < until_) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      ok = !y.empty() && !hang && debug_ != 3 && until_ > t0 && fold_.split(y, until_ - t0, x);
    } catch (const std::bad_alloc&) {
      // No point: the answer is split after the search, when the search's memory is free.
    }
    hang = false;
    lk.lock();
    busy_ = false;
    // Once finish() has the answer's point (stop_), that one stays.
    if (ok && value < held_.value && (!stop_ || held_.x.empty())) {
      const double t = timer_.elapsed();
      try {
        held_ = Held{{x.begin(), x.end()}, value, t, t - t0, false};
      } catch (const std::bad_alloc&) {
      }
    }
    cv_.notify_all();
  }
}

const EarlySplit::Held& EarlySplit::finish(const std::vector<double>& y, double limit, double fallback, bool own_first,
                                           const Split& split) {
  if (!thread_.joinable()) return held_;
  const double answer = value_of(y), t0 = timer_.elapsed();
  const bool due = t0 >= from_;
  const auto rest = [&] { return limit - (timer_.elapsed() - t0); };
  {
    std::unique_lock<std::mutex> lk(mu_);
    // The thread is splitting a point as good as the answer, or is idle and begins one now.
    const auto theirs = [&] {
      return busy_ ? as_good(busy_value_, answer) : due && !next_.empty() && as_good(next_value_, answer);
    };
    while (!own_first && !as_good(held_.value, answer) && theirs() && rest() > 0.0) cv_.wait_for(lk, real_time(0.02));
    next_.clear();  // nothing more is begun
    if ((own_first || !as_good(held_.value, answer)) && rest() > 0.0) {
      if (busy_ && !theirs() && !held_.x.empty()) skip_ = true;  // an older point than the answer, and there is one
      lk.unlock();
      std::vector<double> x;
      const double t1 = timer_.elapsed();
      const bool ok = split(y, rest(), x);
      lk.lock();
      if (ok) {
        const double t = timer_.elapsed();
        held_ = Held{{x.begin(), x.end()}, answer, t, t - t1, true};
      } else {
        const double t2 = timer_.elapsed();
        while (held_.x.empty() && busy_ && rest() > 0.0 && timer_.elapsed() - t2 < fallback) cv_.wait_for(lk, real_time(0.02));
      }
    }
    stop_ = true;
  }
  cv_.notify_all();
  thread_.join();
  return held_;
}

double EarlySplit::splitting() const {
  const std::lock_guard<std::mutex> lk(mu_);
  return busy_ ? busy_value_ : kInf;
}

bool EarlySplit::answers(const std::vector<double>& y) const {
  return !held_.x.empty() && as_good(held_.value, value_of(y));
}

}  // namespace milp
