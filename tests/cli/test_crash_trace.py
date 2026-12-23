"""popso's crash report (MILP_CRASH_TRACE=1, apps/crash_trace.cpp; T-0630), ctest "cli_crash_trace": a forced crash
in a root heuristic lane (MILP_DEBUG_CRASH) writes the signal, the thread's stack and its frames into the log, which
benchmarks/lib/crash_trace.py resolves to the crashing function; without MILP_CRASH_TRACE=1 nothing is installed and
MILP_DEBUG_CRASH does nothing. POSIX only.

usage: python3 test_crash_trace.py <popso executable> <source dir>
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest

POPSO = None
SOURCE = None
MODEL = None


def run(switches, exe=None, timeout=180):
    """(exit code, stdout + stderr) of popso on cflp_small_1 (its root heuristics run in lanes) with 4 threads."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MILP_")}
    env.update(switches)
    r = subprocess.run([exe or POPSO, MODEL, "--threads", "4", "--time-limit", "60", "--mem-limit", "2000"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout, env=env)
    return r.returncode, r.stdout


def can_resolve():
    return bool(shutil.which("atos") if sys.platform == "darwin" else shutil.which("addr2line"))


@unittest.skipIf(os.name == "nt", "POSIX only")
class CrashTrace(unittest.TestCase):
    def test_frame_lines(self):
        """The frame lines of every backtrace_symbols_fd are read: glibc 2.39 writes no space before the address,
        glibc 2.43 one, macOS another form (T-0834)."""
        report = ("popso: fatal signal 11 (SIGSEGV, code 1) at address 0x0, thread 7\n"
                  "popso: popso 0.17.8, executable /b/popso, load base 0x1000\n%s\npopso: end of the crash report\n")
        for line, module in (("/b/popso(+0x234)[0x1234]", "/b/popso"), ("/b/popso(+0x234) [0x1234]", "/b/popso"),
                             ("/b (2)/popso(main+0x4)[0x1234]", "/b (2)/popso"),
                             ("3   popso      0x0000000000001234 main + 4", "popso")):
            with self.subTest(line=line):
                self.assertEqual(crash_trace.find_report(report % line)["frames"], [(module, 0x1234)])

    def test_null_write(self):
        rc, out = run({"MILP_CRASH_TRACE": "1", "MILP_DEBUG_CRASH": "root_heur"})
        self.assertEqual(rc, -signal.SIGSEGV, out[-2000:])
        rep = crash_trace.find_report(out)
        self.assertIsNotNone(rep, out[-2000:])
        self.assertRegex(rep["signal"], r"^fatal signal 11 \(SIGSEGV, code \d+\) at address 0x0, thread \d+$")
        self.assertIn("popso: end of the crash report", out)
        self.assertTrue(rep["frames"], out[-3000:])
        self.assertTrue(os.path.exists(rep["exe"]), rep["exe"])
        if rep["stack"] is not None:
            self.assertNotIn("stack overflow", rep["stack"])
        if not can_resolve():
            self.skipTest("no atos / addr2line")
        frames = crash_trace.resolve(rep)
        self.assertTrue(frames, out[-3000:])
        self.assertIn("debug_crash", frames[0], frames)
        self.assertTrue(any("root_heuristics" in f for f in frames), frames)

    def test_stack_overflow(self):
        rc, out = run({"MILP_CRASH_TRACE": "1", "MILP_DEBUG_CRASH": "root_heur_stack"})
        self.assertIn(rc, (-signal.SIGSEGV, -signal.SIGBUS), out[-2000:])
        rep = crash_trace.find_report(out)
        self.assertIsNotNone(rep, out[-2000:])
        self.assertIsNotNone(rep["stack"], out[-3000:])
        self.assertIn("a stack overflow", rep["stack"])
        self.assertIn("popso: end of the crash report", out)
        if not can_resolve():
            self.skipTest("no atos / addr2line")
        frames = crash_trace.resolve(rep)
        self.assertTrue(frames and "recurse" in frames[0], frames[:3])

    def test_signal_inside_the_report(self):
        """A second fatal signal on the reporting thread (here an abort after the stack line) ends the process
        instead of leaving it waiting for ever."""
        rc, out = run({"MILP_CRASH_TRACE": "1", "MILP_DEBUG_CRASH": "root_heur_nested"}, timeout=60)
        self.assertEqual(rc, -signal.SIGABRT, out[-2000:])
        self.assertIn("popso: fatal signal 6 (SIGABRT) inside the crash report; the report ends here", out)
        self.assertNotIn("popso: end of the crash report", out)

    def test_same_signal_inside_the_report(self):
        """The same signal inside the report (a null write while reporting a null write) ends the process too: it is
        not blocked while the handler runs (SA_NODEFER), so the fault does not repeat for ever."""
        rc, out = run({"MILP_CRASH_TRACE": "1", "MILP_DEBUG_CRASH": "root_heur_nested_segv"}, timeout=60)
        self.assertEqual(rc, -signal.SIGSEGV, out[-2000:])
        self.assertIn("popso: fatal signal 11 (SIGSEGV) inside the crash report; the report ends here", out)
        self.assertNotIn("popso: end of the crash report", out)

    def test_symlink(self):
        """Started through a link of another name (as the x86-64-v3 copy keeps the launcher's argv[0]), the frames
        still resolve."""
        if not can_resolve():
            self.skipTest("no atos / addr2line")
        with tempfile.TemporaryDirectory() as tmp:
            link = os.path.join(tmp, "popso-link")
            os.symlink(os.path.abspath(POPSO), link)
            rc, out = run({"MILP_CRASH_TRACE": "1", "MILP_DEBUG_CRASH": "root_heur"}, exe=link)
        self.assertEqual(rc, -signal.SIGSEGV, out[-2000:])
        rep = crash_trace.find_report(out)
        self.assertIsNotNone(rep, out[-2000:])
        frames = crash_trace.resolve(rep)
        self.assertTrue(frames and "debug_crash" in frames[0], (frames[:3], out[-3000:]))

    def test_off(self):
        """MILP_DEBUG_CRASH alone crashes nothing; MILP_CRASH_TRACE=0 is off too."""
        for trace in ({}, {"MILP_CRASH_TRACE": "0"}):
            with self.subTest(trace=trace):
                rc, out = run({"MILP_DEBUG_CRASH": "root_heur", **trace})
                self.assertEqual(rc, 0, out[-2000:])
                self.assertRegex(out, r"(?m)^Status: OPTIMAL$")
                self.assertNotIn("popso: fatal signal", out)


if __name__ == "__main__":
    POPSO, SOURCE = sys.argv[1], sys.argv[2]
    MODEL = os.path.join(SOURCE, "benchmarks", "instances", "cflp_small_1.mps")
    sys.path.insert(0, os.path.join(SOURCE, "benchmarks"))
    from lib import crash_trace  # noqa: E402
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # gate_order.py; PYTHONSAFEPATH=1 leaves it out (T-0913)
    import gate_order
    unittest.main(argv=sys.argv[:1], **gate_order.options())
