// MILP_CRASH_TRACE=1 (T-0630; off by default, benchmarks/run.py sets it for the runs it starts): when popso dies of
// SIGSEGV, SIGBUS, SIGFPE, SIGILL or SIGABRT it first writes a report to stderr, so that a crash in an unattended run
// brings its trace in the run's log (a queued run's crash once left only "died: SIGSEGV", T-0629):
//
//   popso: fatal signal 11 (SIGSEGV, code 1) at address 0x0, thread 1234
//   popso: popso 0.17.5, executable /path/to/popso, load base 0x100000000, named in the frames ./popso
//   popso: thread stack [0x16f000000, 0x16f080000), 512 KB; the fault address is not in it
//   popso: backtrace, 12 frames:
//   <backtrace_symbols_fd's lines, one per frame>
//   popso: end of the crash report
//
// A fault address just below the thread's stack is a stack overflow, and the report says so. benchmarks/run.py
// resolves the frames inside the executable with addr2line (Linux) or atos (macOS) from the load base and puts the
// function names in the run's record. The handler then re-raises the signal with the default action, so that the
// process ends as it would have (exit code -11 for run.py).
//
// The handler runs on an alternate signal stack, so that it also reports a stack overflow: one for the main thread
// and one for each thread the solver starts through inherit_interrupt (milp::detail::thread_hook; src/milp/core/
// interrupt.hpp), which covers the search's workers, the root heuristic lanes, the LNS and racing pools and the
// worker pool. Threads started otherwise (presolve probing's crew, the LP's pricing threads, the node store's
// helpers) report on their own stack: any fault but an overflow. It writes with write(2) only, and the per-thread
// facts (stack bounds) are taken when the thread starts, not in the handler.
//
// With MILP_CRASH_TRACE unset (or not 1) nothing is installed. POSIX only; on Windows install_crash_trace does
// nothing. Without <execinfo.h> the report has no frames.

#include "crash_trace.hpp"

#if !defined(_WIN32)

#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__has_include)
#if __has_include(<execinfo.h>)
#include <execinfo.h>
#define POPSO_HAVE_BACKTRACE 1
#endif
#endif

#if defined(__linux__)
#include <sys/syscall.h>
#endif

#include "milp/core/interrupt.hpp"

namespace popso {

namespace {

constexpr std::size_t kAltStack = 64 * 1024;

// What the handler reports about a thread, taken when the thread starts (pthread_getattr_np allocates).
struct ThreadInfo {
  std::uintptr_t stack_lo = 0, stack_hi = 0;  // the thread's stack, [lo, hi); 0, 0: unknown
  void* alt = nullptr;                         // the alternate signal stack this code installed (freed at the end)
};

pthread_key_t g_key;
char g_exe[1024];
char g_version[64];
std::uintptr_t g_base = 0;
std::atomic<int> g_reporting{0};  // lock-free: usable in the handler
std::atomic<int> g_reporter_set{0};
pthread_t g_reporter;   // the reporting thread (valid once g_reporter_set is 1)
// MILP_DEBUG_CRASH=root_heur_nested (1: abort) / root_heur_nested_segv (2: a null write): the tests of a fatal
// signal inside the report.
int g_nested = 0;
int* volatile g_nested_null = nullptr;  // volatile: a real write, not a trap the compiler emits
char g_name[1024];      // the program's name in the frames (dladdr's dli_fname: argv[0] with glibc)
#if defined(POPSO_HAVE_BACKTRACE)
constexpr int kFrames = 8192, kEnds = 40;
void* g_frames[kFrames];  // the one reporting thread's (g_reporting), not on the small alternate stack
#endif

void put(const char* s) {
  std::size_t n = std::strlen(s);
  while (n > 0) {
    const ssize_t w = write(2, s, n);
    if (w <= 0) return;
    s += w;
    n -= static_cast<std::size_t>(w);
  }
}

void put_dec(std::uintmax_t v) {
  char buf[24];
  char* p = buf + sizeof(buf) - 1;
  *p = '\0';
  do {
    *--p = static_cast<char>('0' + v % 10);
    v /= 10;
  } while (v != 0);
  put(p);
}

void put_hex(std::uintptr_t v) {
  char buf[24];
  char* p = buf + sizeof(buf) - 1;
  *p = '\0';
  do {
    *--p = "0123456789abcdef"[v & 15];
    v >>= 4;
  } while (v != 0);
  put("0x");
  put(p);
}

const char* signal_name(int sig) {
  switch (sig) {
    case SIGSEGV: return "SIGSEGV";
    case SIGBUS: return "SIGBUS";
    case SIGFPE: return "SIGFPE";
    case SIGILL: return "SIGILL";
    case SIGABRT: return "SIGABRT";
    default: return "?";
  }
}

std::uintmax_t thread_id() {
#if defined(__APPLE__)
  std::uint64_t tid = 0;
  pthread_threadid_np(nullptr, &tid);
  return tid;
#elif defined(__linux__)
  return static_cast<std::uintmax_t>(syscall(SYS_gettid));
#else
  return 0;
#endif
}

// The calling thread's stack bounds (0, 0 when they cannot be read).
void stack_bounds(std::uintptr_t& lo, std::uintptr_t& hi) {
  lo = hi = 0;
#if defined(__APPLE__)
  const pthread_t self = pthread_self();
  hi = reinterpret_cast<std::uintptr_t>(pthread_get_stackaddr_np(self));
  lo = hi - pthread_get_stacksize_np(self);
#elif defined(__linux__)
  pthread_attr_t attr;
  if (pthread_getattr_np(pthread_self(), &attr) != 0) return;
  void* addr = nullptr;
  std::size_t size = 0;
  if (pthread_attr_getstack(&attr, &addr, &size) == 0) {
    lo = reinterpret_cast<std::uintptr_t>(addr);
    hi = lo + size;
  }
  pthread_attr_destroy(&attr);
#endif
}

// Ends the process with `sig` at once: its default action, the signal unblocked (abort() unblocks SIGABRT, but a
// fault inside the handler may come while its signal is blocked), and _exit if it still returns.
[[noreturn]] void die_now(int sig) {
  struct sigaction dfl{};
  dfl.sa_handler = SIG_DFL;
  sigemptyset(&dfl.sa_mask);
  sigaction(sig, &dfl, nullptr);
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, sig);
  pthread_sigmask(SIG_UNBLOCK, &set, nullptr);
  raise(sig);
  _exit(128 + sig);
}

void on_fatal(int sig, siginfo_t* info, void*) {
  // One report: a thread that faults while another reports waits for the process to end (with SA_RESETHAND its
  // fault would end the process in the middle of the first report). A fatal signal inside the report, on the
  // reporting thread itself (a fault in backtrace() on a corrupted heap, an abort), ends the process: waiting there
  // would hang it for ever, the only thread that could end it being the one that waits.
  if (g_reporting.exchange(1) != 0) {
    if (g_reporter_set.load(std::memory_order_acquire) != 0 && pthread_equal(g_reporter, pthread_self())) {
      put("\npopso: fatal signal ");
      put_dec(static_cast<std::uintmax_t>(sig));
      put(" (");
      put(signal_name(sig));
      put(") inside the crash report; the report ends here\n");
      die_now(sig);
    }
    for (;;) pause();
  }
  g_reporter = pthread_self();
  g_reporter_set.store(1, std::memory_order_release);
  const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(info ? info->si_addr : nullptr);
  put("\npopso: fatal signal ");
  put_dec(static_cast<std::uintmax_t>(sig));
  put(" (");
  put(signal_name(sig));
  put(", code ");
  const int code = info ? info->si_code : 0;  // negative for a signal sent by the process (abort: SI_TKILL on Linux)
  if (code < 0) put("-");
  put_dec(static_cast<std::uintmax_t>(code < 0 ? -static_cast<long long>(code) : code));
  put(") at address ");
  put_hex(addr);
  put(", thread ");
  put_dec(thread_id());
  put("\npopso: popso ");
  put(g_version);
  put(", executable ");
  put(g_exe);
  put(", load base ");
  put_hex(g_base);
  put(", named in the frames ");
  put(g_name);
  put("\n");
  const auto* ti = static_cast<const ThreadInfo*>(pthread_getspecific(g_key));
  if (ti && ti->stack_hi > ti->stack_lo) {
    put("popso: thread stack [");
    put_hex(ti->stack_lo);
    put(", ");
    put_hex(ti->stack_hi);
    put("), ");
    put_dec((ti->stack_hi - ti->stack_lo) >> 10);
    put(" KB; the fault address is ");
    if (sig != SIGSEGV && sig != SIGBUS) {
      put("not a memory access's");
    } else if (addr >= ti->stack_lo && addr < ti->stack_hi) {
      put("in it");
    } else if (addr < ti->stack_lo && ti->stack_lo - addr <= 1024 * 1024) {
      put_dec(ti->stack_lo - addr);
      put(" bytes below it: a stack overflow");
    } else {
      put("not in it");
    }
    put("\n");
  } else {
    put("popso: thread stack unknown (a thread not started through the solver's pools)\n");
  }
  // The tests: a second fatal signal on the reporting thread, another one or the same, must end the process.
  if (g_nested == 1) abort();
  if (g_nested == 2) *g_nested_null = 1;
#if defined(POPSO_HAVE_BACKTRACE)
  // A stack overflow has thousands of frames: the innermost and the outermost (which thread, which task) are kept.
  // A walk that does not end within kFrames (on macOS an overflowed stack's frame chain can loop) gives the
  // innermost frames only.
  const int n = backtrace(g_frames, kFrames);
  put("popso: backtrace, ");
  put_dec(static_cast<std::uintmax_t>(n > 0 ? n : 0));
  put(n >= kFrames ? " frames, the walk did not end (a loop in the frame chain?); the innermost:\n" : " frames:\n");
  if (n >= kFrames) {
    backtrace_symbols_fd(g_frames, 2 * kEnds, 2);
  } else if (n > 2 * kEnds) {
    backtrace_symbols_fd(g_frames, kEnds, 2);
    put("popso: ... ");
    put_dec(static_cast<std::uintmax_t>(n - 2 * kEnds));
    put(" frames left out ...\n");
    backtrace_symbols_fd(g_frames + (n - kEnds), kEnds, 2);
  } else if (n > 0) {
    backtrace_symbols_fd(g_frames, n, 2);
  }
#else
  put("popso: no backtrace on this platform\n");
#endif
  put("popso: end of the crash report\n");
  // The default action again: the signal ends the process as it would have without the handler (pending until the
  // handler returns, as it is blocked here; a fault also re-occurs on return).
  struct sigaction dfl{};
  dfl.sa_handler = SIG_DFL;
  sigemptyset(&dfl.sa_mask);
  sigaction(sig, &dfl, nullptr);
  raise(sig);
}

// Gives the calling thread an alternate signal stack unless it has one, and records its stack bounds.
void thread_start() {
  if (pthread_getspecific(g_key)) return;
  auto* ti = new ThreadInfo;
  stack_bounds(ti->stack_lo, ti->stack_hi);
  stack_t cur;
  if (sigaltstack(nullptr, &cur) == 0 && (cur.ss_flags & SS_DISABLE)) {
    void* mem = std::malloc(kAltStack);
    if (mem) {
      stack_t ss{};
      ss.ss_sp = mem;
      ss.ss_size = kAltStack;
      ss.ss_flags = 0;
      if (sigaltstack(&ss, nullptr) == 0) ti->alt = mem;
      else std::free(mem);
    }
  }
  pthread_setspecific(g_key, ti);
}

void thread_end() {
  auto* ti = static_cast<ThreadInfo*>(pthread_getspecific(g_key));
  if (!ti) return;
  pthread_setspecific(g_key, nullptr);
  if (ti->alt) {
    stack_t ss{};
    ss.ss_flags = SS_DISABLE;
    sigaltstack(&ss, nullptr);
    std::free(ti->alt);
  }
  delete ti;
}

void thread_hook(bool start) {
  if (start) thread_start();
  else thread_end();
}

}  // namespace

void install_crash_trace(const char* version) {
  const char* env = std::getenv("MILP_CRASH_TRACE");
  if (!env || std::strcmp(env, "1") != 0) return;
  if (pthread_key_create(&g_key, nullptr) != 0) return;
  std::strncpy(g_version, version, sizeof(g_version) - 1);
  Dl_info dl{};
  if (dladdr(reinterpret_cast<void*>(&install_crash_trace), &dl) != 0) {
    g_base = reinterpret_cast<std::uintptr_t>(dl.dli_fbase);
    if (dl.dli_fname) {
      std::strncpy(g_exe, dl.dli_fname, sizeof(g_exe) - 1);
      std::strncpy(g_name, dl.dli_fname, sizeof(g_name) - 1);
    }
  }
#if defined(__linux__)
  // dladdr names the program as it was started (argv[0], possibly a relative path; backtrace_symbols_fd names its
  // frames so, g_name): the kernel's path is the one to resolve the frames with (also the x86-64-v3 copy's, which
  // runs in the launcher's place with the launcher's argv[0]).
  const ssize_t len = readlink("/proc/self/exe", g_exe, sizeof(g_exe) - 1);
  if (len > 0) g_exe[len] = '\0';
#endif
  const char* crash = std::getenv("MILP_DEBUG_CRASH");
  g_nested = !crash ? 0
             : std::strcmp(crash, "root_heur_nested") == 0 ? 1
             : std::strcmp(crash, "root_heur_nested_segv") == 0 ? 2 : 0;
#if defined(POPSO_HAVE_BACKTRACE)
  void* warm[4];
  backtrace(warm, 4);  // the first call may load the unwinder (and allocate): not in the handler
#endif
  thread_start();
  milp::detail::thread_hook.store(&thread_hook, std::memory_order_release);
  struct sigaction sa{};
  sa.sa_sigaction = on_fatal;
  // Not SA_RESETHAND: the handler restores the default itself (on_fatal). SA_NODEFER: the same signal inside the
  // report (a fault in backtrace() while reporting a fault) re-enters on_fatal, which ends the process; blocked, the
  // faulting instruction would repeat for ever on macOS.
  sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
  sigemptyset(&sa.sa_mask);
  for (const int sig : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT}) sigaction(sig, &sa, nullptr);
}

}  // namespace popso

#else  // _WIN32

namespace popso {
void install_crash_trace(const char*) {}
}  // namespace popso

#endif
