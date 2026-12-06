#include "milp/lp/lp_trace.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace milp::lptrace {

namespace {

std::mutex g_mu;
FILE* g_file = nullptr;
bool g_failed = false;
std::string g_path;
std::atomic<int> g_threads{0};

int read_level() {
  const char* v = std::getenv("MILP_DEBUG_LP_TRACE");
  if (!v || !*v) return 0;
  std::string s(v);
  int level = 2;
  const size_t c = s.rfind(':');
  if (c != std::string::npos && c + 1 < s.size() && s.find_first_not_of("0123456789", c + 1) == std::string::npos) {
    level = std::atoi(s.c_str() + c + 1);
    s.resize(c);
  }
  if (level <= 0 || s.empty()) return 0;
  g_path = s;
  return level;
}

// Called with g_mu held.
FILE* file() {
  if (!g_file && !g_failed) {
    g_file = std::fopen(g_path.c_str(), "w");
    if (!g_file) {
      g_failed = true;
      std::fprintf(stderr, "MILP_DEBUG_LP_TRACE: cannot open %s\n", g_path.c_str());
    }
  }
  return g_file;
}

struct Buffer {
  std::string s;
  int tag = -1;
  ~Buffer() { write(); }
  void write() {
    if (s.empty()) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (FILE* f = file()) {
      std::fwrite(s.data(), 1, s.size(), f);
      std::fflush(f);
    }
    s.clear();
  }
};

thread_local Buffer t_buf;
thread_local char t_name[48];

}  // namespace

extern const int g_level = read_level();
thread_local unsigned t_path = 0;
thread_local int t_mute = 0;

int state_every() { return g_level >= 3 ? 1 : g_level == 2 ? 20 : 100; }

uint64_t hvec(const HVector& v, Index* count) {
  const Index n = static_cast<Index>(v.dense.size());
  const double* d = v.dense.data();
  uint64_t h = 0;
  Index c = 0;
  if (v.count >= 0 && static_cast<int64_t>(v.count) * 4 < n) {
    // A valid list (the dense loops' count-only results are left without one only at a quarter or more of n).
    for (Index k = 0; k < v.count; ++k) {
      const Index i = v.nz[k];
      if (!(std::abs(d[i]) > 1e-14)) continue;
      h += entry(i, d[i]);
      ++c;
    }
  } else {
    for (Index i = 0; i < n; ++i) {
      if (!(std::abs(d[i]) > 1e-14)) continue;
      h += entry(i, d[i]);
      ++c;
    }
  }
  if (count) *count = c;
  return h;
}

uint64_t dvec(const double* v, Index n, Index* count) {
  uint64_t h = 0;
  Index c = 0;
  for (Index i = 0; i < n; ++i) {
    if (v[i] == 0.0) continue;
    h += entry(i, v[i]);
    ++c;
  }
  if (count) *count = c;
  return h;
}

void line(const char* fmt, ...) {
  if (g_level <= 0 || t_mute > 0) return;
  Buffer& b = t_buf;
  if (b.tag < 0) b.tag = g_threads.fetch_add(1);
  char tmp[512];
  int off = 0;
  if (b.tag > 0) off = std::snprintf(tmp, sizeof tmp, "T%d ", b.tag);
  va_list ap;
  va_start(ap, fmt);
  const int n = std::vsnprintf(tmp + off, sizeof tmp - static_cast<size_t>(off), fmt, ap);
  va_end(ap);
  if (n < 0) return;
  b.s.append(tmp, std::min(static_cast<size_t>(off + n), sizeof tmp - 1));
  b.s.push_back('\n');
  if (b.s.size() >= (size_t{1} << 20)) b.write();
}

void flush() {
  if (g_level > 0) t_buf.write();
}

const char* path_name(unsigned bits) {
  char* p = t_name;
  *p++ = (bits & kHyper) ? 'h' : 'd';
  const auto add = [&](unsigned bit, const char* s) {
    if (!(bits & bit)) return;
    *p++ = '.';
    while (*s) *p++ = *s++;
  };
  add(kFail1, "f1");
  add(kFail2, "f2");
  add(kUCol, "uc");
  add(kUCount, "un");
  add(kUSweep, "us");
  add(kUCopy, "up");
  *p = '\0';
  return t_name;
}

}  // namespace milp::lptrace
