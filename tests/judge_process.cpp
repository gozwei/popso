// The process of a fuzz test's judge (judge_process.hpp).

#include "judge_process.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "fuzz_limit.hpp"

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

extern char** environ;
#endif

using namespace milp;

namespace milp_test {

#ifdef _WIN32

bool judge_apart() { return false; }
SolveResult judge_solve(const Model& m, const SolverParams& p) { return solve_unchecked(m, p); }
std::vector<std::string> judge_environment() { return {}; }
void judge_stop() {}
int judge_main() { return 1; }

#else

namespace {

// The helper's budgets of the scaled tests (tests/test_presolve.cpp, ScaledHelperBudget), whatever the run's own are;
// and the checks of the program's answer off (T-0670): a NUMERIC by the answer check on the LP of an answer with terms
// of 2^34 would take the judge's verdict away, and both arms of a pair across those defaults' flip have one judge.
const char* const kJudgeEnv[] = {"MILP_ANSWER_EXACT=0", "MILP_CDS_FIRST=1e6", "MILP_FJ_FIRST_RELEASE=1e5",
                                 "MILP_HOLDS_EXACT=0"};

enum class Request : uint8_t { Solve, Environment };

// A message: its length (8 bytes), then plain values and arrays (a length and the elements), in the byte order of the
// machine: both ends are one program.
struct Writer {
  std::string buf;
  template <class T>
  void put(const T& v) {
    static_assert(std::is_trivially_copyable<T>::value);
    buf.append(reinterpret_cast<const char*>(&v), sizeof v);
  }
  template <class T>
  void put_all(const std::vector<T>& v) {
    static_assert(std::is_trivially_copyable<T>::value);
    put(static_cast<uint64_t>(v.size()));
    if (!v.empty()) buf.append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
  }
  void put_text(const std::string& s) { put_all(std::vector<char>(s.begin(), s.end())); }
};

struct Reader {
  std::string buf;
  size_t at = 0;
  const char* take(size_t n) {
    if (n > buf.size() - at) throw std::runtime_error("the judge's process: a message is too short");
    const char* p = buf.data() + at;
    at += n;
    return p;
  }
  template <class T>
  void get(T& v) {
    std::memcpy(&v, take(sizeof v), sizeof v);
  }
  template <class T>
  void get_all(std::vector<T>& v) {
    uint64_t n = 0;
    get(n);
    if (n > (buf.size() - at) / sizeof(T)) throw std::runtime_error("the judge's process: a message is too short");
    v.resize(static_cast<size_t>(n));
    if (n > 0) std::memcpy(v.data(), take(static_cast<size_t>(n) * sizeof(T)), static_cast<size_t>(n) * sizeof(T));
  }
  std::string get_text() {
    std::vector<char> c;
    get_all(c);
    return std::string(c.begin(), c.end());
  }
};

bool write_all(int fd, const char* p, size_t n) {
  while (n > 0) {
    const ssize_t k = ::write(fd, p, n);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) return false;
    p += k;
    n -= static_cast<size_t>(k);
  }
  return true;
}

bool read_all(int fd, char* p, size_t n) {
  while (n > 0) {
    const ssize_t k = ::read(fd, p, n);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) return false;
    p += k;
    n -= static_cast<size_t>(k);
  }
  return true;
}

bool send(int fd, const Writer& w) {
  const uint64_t n = w.buf.size();
  char head[sizeof n];
  std::memcpy(head, &n, sizeof n);
  return write_all(fd, head, sizeof head) && write_all(fd, w.buf.data(), w.buf.size());
}

bool receive(int fd, Reader& r) {
  uint64_t n = 0;
  char head[sizeof n];
  if (!read_all(fd, head, sizeof head)) return false;
  std::memcpy(&n, head, sizeof n);
  r.buf.resize(static_cast<size_t>(n));
  r.at = 0;
  return read_all(fd, r.buf.data(), r.buf.size());
}

// The model without its names (Model::validate wants as many as there are columns and rows: empty ones).
void put_model(Writer& w, const Model& m) {
  if (m.has_logical() || !m.q_val.empty() || !m.qr_val.empty() || !m.objectives.empty()) {
    throw std::logic_error("the judge's process takes linear models only");
  }
  w.put(m.sense), w.put(m.obj_offset);
  w.put_all(m.obj), w.put_all(m.col_lb), w.put_all(m.col_ub), w.put_all(m.col_type);
  w.put_all(m.row_lb), w.put_all(m.row_ub);
  w.put(m.A.num_major), w.put(m.A.num_minor);
  w.put_all(m.A.start), w.put_all(m.A.index), w.put_all(m.A.value);
}

void get_model(Reader& r, Model& m) {
  r.get(m.sense), r.get(m.obj_offset);
  r.get_all(m.obj), r.get_all(m.col_lb), r.get_all(m.col_ub), r.get_all(m.col_type);
  r.get_all(m.row_lb), r.get_all(m.row_ub);
  r.get(m.A.num_major), r.get(m.A.num_minor);
  r.get_all(m.A.start), r.get_all(m.A.index), r.get_all(m.A.value);
  m.col_names.resize(m.obj.size());
  m.row_names.resize(m.row_lb.size());
}

void put_params(Writer& w, const SolverParams& p) {
  w.put(p.threads), w.put(p.presolve), w.put(p.deterministic), w.put(p.duals);
  w.put(p.mip_rel_gap), w.put(p.mip_abs_gap), w.put(p.node_limit), w.put(p.time_limit);
}

void get_params(Reader& r, SolverParams& p) {
  p.verbosity = 0;
  r.get(p.threads), r.get(p.presolve), r.get(p.deterministic), r.get(p.duals);
  r.get(p.mip_rel_gap), r.get(p.mip_abs_gap), r.get(p.node_limit), r.get(p.time_limit);
}

void put_result(Writer& w, const SolveResult& s) {
  w.put(s.status), w.put(s.has_solution), w.put(s.objective), w.put(s.bound), w.put(s.has_duals);
  w.put_all(s.x), w.put_all(s.row_dual), w.put_all(s.reduced_cost);
}

void get_result(Reader& r, SolveResult& s) {
  r.get(s.status), r.get(s.has_solution), r.get(s.objective), r.get(s.bound), r.get(s.has_duals);
  r.get_all(s.x), r.get_all(s.row_dual), r.get_all(s.reduced_cost);
}

// The test program's own path ("" if not known here: the judge then runs in the test's process).
std::string own_path() {
#ifdef __APPLE__
  char buf[4096];
  uint32_t n = sizeof buf;
  return _NSGetExecutablePath(buf, &n) == 0 ? buf : "";
#else
  char buf[4096];
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof buf - 1);
  return n > 0 ? std::string(buf, static_cast<size_t>(n)) : "";
#endif
}

// A descriptor above the standard three that a started program does not inherit.
int own_fd(int fd) {
  const int f = ::fcntl(fd, F_DUPFD_CLOEXEC, 3);
  ::close(fd);
  if (f < 0) throw std::runtime_error("the judge's process: no descriptor");
  return f;
}

struct Judge {
  pid_t pid = -1;
  int to = -1, from = -1;

  ~Judge() { stop(); }

  void start() {
    if (pid > 0) return;
    int a[2], b[2];  // requests, replies
    if (::pipe(a) != 0 || ::pipe(b) != 0) throw std::runtime_error("the judge's process: no pipe");
    for (int* p : {a, b}) {
      for (int k = 0; k < 2; ++k) p[k] = own_fd(p[k]);
    }
    std::vector<std::string> env;
    for (char** e = environ; e && *e; ++e) {
      if (std::strncmp(*e, "MILP_", 5) != 0) env.push_back(*e);
    }
    for (const char* e : kJudgeEnv) env.push_back(e);
    std::vector<char*> envp;
    for (std::string& e : env) envp.push_back(e.data());
    envp.push_back(nullptr);
    std::string path = own_path(), flag = "--judge-process";
    char* argv[] = {path.data(), flag.data(), nullptr};
    posix_spawn_file_actions_t act;
    ::posix_spawn_file_actions_init(&act);
    ::posix_spawn_file_actions_adddup2(&act, a[0], 0);
    ::posix_spawn_file_actions_adddup2(&act, b[1], 1);
    pid_t started = -1;
    const int err = ::posix_spawn(&started, path.c_str(), &act, nullptr, argv, envp.data());
    ::posix_spawn_file_actions_destroy(&act);
    ::close(a[0]);
    ::close(b[1]);
    if (err != 0) {
      ::close(a[1]);
      ::close(b[0]);
      throw std::runtime_error(std::string("the judge's process did not start: ") + std::strerror(err));
    }
    pid = started;
    to = a[1];
    from = b[0];
  }

  // It ends at the end of its stdin.
  void stop() {
    if (pid <= 0) return;
    ::close(to);
    ::close(from);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    pid = -1;
  }

  // The reply to w: an error text (empty: none), then the request's own values.
  Reader ask(const Writer& w) {
    start();
    Reader r;
    if (!send(to, w) || !receive(from, r)) {
      stop();
      throw std::runtime_error("the judge's process ended (a crash in one of the judge's solves?)");
    }
    const std::string error = r.get_text();
    if (!error.empty()) throw std::runtime_error("the judge's solve: " + error);
    return r;
  }
};

Judge& judge() {
  static Judge j;
  return j;
}

}  // namespace

bool judge_apart() {
  static const bool on = [] {
    const char* v = std::getenv("MILP_FUZZ_JUDGE_INPROC");
    return !(v && std::atoi(v) != 0) && !own_path().empty();
  }();
  return on;
}

SolveResult judge_solve(const Model& m, const SolverParams& p) {
  if (!judge_apart()) return solve_unchecked(m, p);
  Writer w;
  w.put(Request::Solve);
  put_params(w, p);
  put_model(w, m);
  Reader r = judge().ask(w);
  SolveResult s;
  get_result(r, s);
  return s;
}

std::vector<std::string> judge_environment() {
  if (!judge_apart()) return {};
  Writer w;
  w.put(Request::Environment);
  Reader r = judge().ask(w);
  uint64_t n = 0;
  r.get(n);
  std::vector<std::string> env;
  for (uint64_t k = 0; k < n; ++k) env.push_back(r.get_text());
  return env;
}

void judge_stop() { judge().stop(); }

int judge_main() {
  // Replies go to the pipe that stdout is; anything printed here goes to stderr.
  const int out = ::fcntl(1, F_DUPFD_CLOEXEC, 3);
  if (out < 0 || ::dup2(2, 1) < 0) return 1;
  Reader r;
  while (receive(0, r)) {
    Writer w;
    try {
      Request what{};
      r.get(what);
      Writer body;
      if (what == Request::Environment) {
        std::vector<std::string> env;
        for (char** e = environ; e && *e; ++e) {
          if (std::strncmp(*e, "MILP_", 5) == 0) env.push_back(*e);
        }
        std::sort(env.begin(), env.end());
        body.put(static_cast<uint64_t>(env.size()));
        for (const std::string& e : env) body.put_text(e);
      } else {
        SolverParams p;
        Model m;
        get_params(r, p);
        get_model(r, m);
        put_result(body, solve(m, p));
      }
      w.put_text("");
      w.buf += body.buf;
    } catch (const std::exception& e) {
      w = Writer();
      w.put_text(*e.what() ? e.what() : "an exception");
    }
    if (!send(out, w)) return 1;
  }
  return 0;
}

#endif

}  // namespace milp_test
