#include "milp/core/debug_crash.hpp"

#include <cstdlib>
#include <cstring>
#include <string>

namespace milp {

namespace {

// The value of MILP_DEBUG_CRASH when MILP_CRASH_TRACE=1 is set too, else empty (read once).
const std::string& crash_request() {
  static const std::string value = [] {
    const char* trace = std::getenv("MILP_CRASH_TRACE");
    const char* crash = std::getenv("MILP_DEBUG_CRASH");
    return trace && std::strcmp(trace, "1") == 0 && crash ? std::string(crash) : std::string();
  }();
  return value;
}

// Volatile so that the compiler can neither see the null pointer (it would emit a trap, another signal) nor the end
// of the recursion.
int* volatile g_null = nullptr;
volatile long g_depth_limit = -1;

#if defined(_MSC_VER)
#define POPSO_NOINLINE __declspec(noinline)
#else
#define POPSO_NOINLINE __attribute__((noinline))
#endif

POPSO_NOINLINE long recurse(long depth) {
  volatile char frame[4096];
  frame[0] = static_cast<char>(depth);
  if (depth == g_depth_limit) return frame[0];
  return recurse(depth + 1) + frame[0];  // not a tail call: every level keeps its frame
}

}  // namespace

void debug_crash(const char* phase) {
  const std::string& want = crash_request();
  if (want.empty()) return;
  const std::size_t n = std::strlen(phase);
  if (want.compare(0, n, phase) != 0) return;
  // <phase>_nested[_segv]: the null write too; the crash report then aborts (or writes through null) inside itself
  // (apps/crash_trace.cpp).
  if (want.size() == n || want.compare(n, std::string::npos, "_nested") == 0 ||
      want.compare(n, std::string::npos, "_nested_segv") == 0) {
    *g_null = 1;
  } else if (want.compare(n, std::string::npos, "_stack") == 0) {
    g_depth_limit = recurse(0);
  }
}

}  // namespace milp
