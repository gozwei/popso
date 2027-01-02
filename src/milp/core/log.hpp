#pragma once
// Minimal thread-safe logger writing to stdout.
//
// Verbosity 0: silent. 1: the short log, for a user: the lines of summary() (the model's and the presolved size, the
// root LP, the cuts, the search's progress, a limit reached, the answer) and every warning and error. 2: also the
// lines of level 1, the counters of the solver's parts, and of level 2. 3: debug output.
// A new counter is a line of log(1, ...); summary() is for what every user needs.

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace milp {

class Logger {
 public:
  // counters: at verbosity 1 the lines of level 1 as well. For the solves inside a solve that log one level below it:
  // with the user's 2 they are at 1 and still print their counters.
  explicit Logger(int verbosity = 1, bool counters = false)
      : verbosity_(verbosity), short_(verbosity == 1 && !counters) {}
  int verbosity() const { return verbosity_; }

  // This log for a search of another problem inside the search (a level climb's), whose nodes and bounds are not the
  // solve's: in the short log only its warnings and errors. At the user's 2 it is the same log.
  Logger inner() const { return Logger(verbosity_, short_, short_); }
  bool quiet() const { return quiet_; }

  // A line of the short log.
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((format(printf, 2, 3)))
#endif
  void summary(const char* fmt, ...) const {
    if (verbosity_ < 1 || quiet_) return;
    va_list args;
    va_start(args, fmt);
    print(fmt, args);
    va_end(args);
  }

  // A line of the short log if `first`, else a counter's: what a restarted search prints again.
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((format(printf, 3, 4)))
#endif
  void summary_if(bool first, const char* fmt, ...) const {
    if (verbosity_ < 1 || quiet_ || (short_ && !first)) return;
    va_list args;
    va_start(args, fmt);
    print(fmt, args);
    va_end(args);
  }

#if defined(__GNUC__) || defined(__clang__)
  __attribute__((format(printf, 3, 4)))
#endif
  void log(int level, const char* fmt, ...) const {
    if (level > verbosity_ || (level == 1 && short_ && !is_warning(fmt))) return;
    va_list args;
    va_start(args, fmt);
    print(fmt, args);
    va_end(args);
  }

 private:
  Logger(int verbosity, bool is_short, bool quiet) : verbosity_(verbosity), short_(is_short), quiet_(quiet) {}
  static bool is_warning(const char* fmt) {
    return std::strncmp(fmt, "WARNING", 7) == 0 || std::strncmp(fmt, "Warning", 7) == 0 ||
           std::strncmp(fmt, "ERROR", 5) == 0;
  }
  void print(const char* fmt, va_list args) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vfprintf(stdout, fmt, args);
    std::fflush(stdout);
  }

  int verbosity_;
  bool short_;          // the user's verbosity 1
  bool quiet_ = false;  // inner() of a short log
  mutable std::mutex mutex_;
};

}  // namespace milp
