"""Run a subprocess with a wall-clock timeout and a memory (RSS) cap.

The machine is shared (24 GB, other users/agents), so every solver process
started by the benchmark tooling is memory-capped:

* In-process (worker side): `limit_self(mb)` sets RLIMIT_AS / RLIMIT_DATA
  where the OS enforces them (Linux; macOS largely ignores them).
* Parent side (portable, also macOS): `run_capped` polls the child's resident
  set size via `ps` every 0.5 s and kills it when it exceeds the cap. On
  Windows it uses psutil if installed and otherwise only the wall-clock limit.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time


def limit_self(mb):
    if not mb:
        return
    try:
        import resource
    except ImportError:  # Windows
        return
    lim = int(mb) * 1024 * 1024
    for name in ("RLIMIT_AS", "RLIMIT_DATA"):
        r = getattr(resource, name, None)
        if r is None:
            continue
        try:
            _, hard = resource.getrlimit(r)
            soft = lim if hard == resource.RLIM_INFINITY else min(lim, hard)
            resource.setrlimit(r, (soft, hard))
        except (ValueError, OSError):
            pass


# The exit codes popso documents: 0 (finished: any status, the limits included), 1 (a failure it reports itself:
# an unreadable model, a file it cannot write), 2 (a usage error). Anything else is a death.
DOCUMENTED_EXIT = (0, 1, 2)


def crash_of(rc):
    """A solver's exit status that says it died (T-0120): a signal (a negative code from subprocess on POSIX),
    128 + a signal (through a shell), or any code the solver does not document (on Windows an exception such as
    0xC0000005). Returns a short description ("SIGSEGV (exit code -11)"), or None for a documented code and for
    None (run_capped's own kills at the time or memory limit return None: they are not crashes)."""
    if rc is None or rc in DOCUMENTED_EXIT:
        return None
    import signal

    def name(n):
        try:
            return signal.Signals(n).name
        except ValueError:
            return f"signal {n}"
    if rc < 0:
        return f"{name(-rc)} (exit code {rc})"
    if 128 < rc <= 128 + 64:
        return f"exit code {rc} (128 + {name(rc - 128)}: killed through a shell?)"
    if rc > 0xFFFF:
        return f"exit code {rc} ({rc & 0xFFFFFFFF:#010x})"
    return f"undocumented exit code {rc}"


def children_cpu():
    """Processor seconds of this process's children that have ended and of theirs (None on Windows). The difference
    around a run_capped is that run's, with the little its watchdog's `ps` takes, when no other child ran meanwhile."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return u.ru_utime + u.ru_stime


def _rss_mb_psutil(pid):
    import psutil  # optional; only used where `ps` is missing (Windows)
    try:
        p = psutil.Process(pid)
        return sum(q.memory_info().rss for q in [p] + p.children()) / (1024.0 * 1024.0)
    except psutil.Error:
        return 0.0


def _rss_mb(pid):
    """Resident set size (MB) of pid plus its direct children."""
    if os.name == "nt":
        # No `ps` / `pgrep`: use psutil if it is installed, otherwise no watchdog (the solver
        # still gets --mem-limit and enforces it itself).
        try:
            return _rss_mb_psutil(pid)
        except ImportError:
            return 0.0
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True,
                             text=True, timeout=5).stdout.split()
        kids = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True,
                              timeout=5).stdout.split()
        total = sum(int(x) for x in out if x.isdigit())
        for k in kids:
            o = subprocess.run(["ps", "-o", "rss=", "-p", k], capture_output=True, text=True,
                               timeout=5).stdout.split()
            total += sum(int(x) for x in o if x.isdigit())
        return total / 1024.0
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0.0


_live = set()  # running children of run_capped (killed by kill_all on interruption)
_live_lock = threading.Lock()


def _kill_tree(p):
    if os.name != "nt":  # no pgrep on Windows; the solver starts no child processes
        try:
            for k in subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True,
                                    text=True).stdout.split():
                os.kill(int(k), 9)
        except (OSError, ValueError):
            pass
    try:
        p.kill()
    except OSError:
        pass
    p.wait()


def kill_all():
    """Kill every process started by run_capped that is still running (e.g. from other
    threads when the runner is interrupted), so no solver outlives the runner."""
    with _live_lock:
        procs = list(_live)
    for p in procs:
        _kill_tree(p)


def run_capped(cmd, timeout, mem_mb=None, stdout=None, stderr=None, poll=0.5):
    """Run cmd. Returns (returncode or None, reason, wall_seconds, peak_rss_mb)
    where reason is None, 'timeout' or 'memlimit'.  If the caller is interrupted
    (KeyboardInterrupt, SIGTERM turned into an exception, ...) the child is killed."""
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=stdout, stderr=stderr)
    with _live_lock:
        _live.add(p)
    try:
        return _watch(p, t0, timeout, mem_mb, poll)
    except BaseException:
        _kill_tree(p)
        raise
    finally:
        with _live_lock:
            _live.discard(p)


def _watch(p, t0, timeout, mem_mb, poll):
    reason = None
    peak = 0.0
    while True:
        try:
            rc = p.wait(timeout=poll)
            break
        except subprocess.TimeoutExpired:
            pass
        if mem_mb:
            rss = _rss_mb(p.pid)
            peak = max(peak, rss)
            if rss > mem_mb:
                reason = "memlimit"
        if time.perf_counter() - t0 > timeout:
            reason = "timeout"
        if reason:
            _kill_tree(p)
            rc = None
            break
    return rc, reason, time.perf_counter() - t0, peak
