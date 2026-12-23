#!/usr/bin/env python3
"""ctest for the gate (tools/gate.sh), over its two workers: stops at the first test that fails, the likeliest first.

usage: python3 tools/gate_ctest.py [--serial] <build dir> <dir>

<dir> has the gate's order of this run (tools/gate_record.py plan): `suites`, ctest's tests in order; `tests`, the
single tests that popso_tests and tests/cli run first (POPSO_TESTS_FIRST); `unit_seconds` and `beside`, the recorded
seconds of popso_tests' tests and of all other suites together.

`unit` is four fifths of ctest's time, so it runs in two parts (T-0813), each one process (popso_tests --exact ...)
with a TMPDIR of its own. One worker starts with part 1, the other runs the other suites one after the other and then
part 2; a worker that is free takes what is left. How unit is cut:
- The tests of `tests` run first, each in a process of its own (tests/test_main.cpp): in part 1, where they start at
  once, and in part 2 only what is beyond half of the whole time.
- The rest keeps its order and is cut once, between two test files, where the longer worker's time is the shortest (by
  the recorded seconds; without them, by the number of tests). The solver reads many switches once in a process, so a
  test can see what an earlier one left: part 1 sees what it sees in one process, and a file's tests stay together.
Every test of popso_tests --list must have run exactly once, or unit has failed.

The first failure ends what still runs, this program's own descendants and nothing else, and so does a signal or the
end of the gate (GATE_PID). It prints what ctest prints, with unit as one test, and leaves ctest's LastTest.log with
every suite that ended by itself, for tools/ctest_failures.py and tools/gate_record.py. Exit status: 0, or ctest's 8.

--serial (GATE_SERIAL=1 tools/gate.sh; also where ctest has no `unit` that can be cut): a plain `ctest -j 2`, all of
unit in one process, to check the parts against (T-0803). `unit` starts at once and the others run beside it: ctest
starts the tests with the highest cost first, so the order goes in as costs. `ctest --stop-on-failure` starts nothing
new after a failure but waits for the tests that run (unit: minutes). So this program ends them and leaves them out of
the report: their names go to <dir>/ended.
"""
import collections
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time

# "***Skipped" and "***Not Run (Disabled)" are no failures.
LINE = re.compile(r"^\s*\d+/(\d+) Test\s+#\d+: (\S+) [ .]*(.*)$")
FAILED = re.compile(r"\*\*\*(?!Skipped|Not Run \(Disabled\))")
RESULT = re.compile(r"^\[(?: OK |FAIL)\] (\w+)\b", re.M)
COUNTS = re.compile(r"^(\d+) tests, (\d+) passed, (\d+) failed \((\d+) checks, (\d+) failed\)$", re.M)
RULE = "-" * 58


def read_lines(*path):
    try:
        with open(os.path.join(*path), errors="replace") as f:
            return f.read().splitlines()
    except OSError:
        return []


# ------------------------------------------------------------------------------------------- ending what runs
def descendants(root):
    children = {}
    for line in subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout.splitlines():
        pid, parent = map(int, line.split())
        children.setdefault(parent, []).append(pid)
    found, todo = [], [root]
    while todo:
        kids = children.get(todo.pop(), [])
        found += kids
        todo += kids
    return found


def kill(pids):
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def end_tests(ctest):
    for _ in range(20):  # again for a process that was started meanwhile
        pids = descendants(ctest.pid)
        if not pids:
            return
        kill(pids)
        try:
            ctest.wait(0.1)
            return
        except subprocess.TimeoutExpired:
            pass


def end_all(processes):
    """Ends the processes that still run, with all they started (first, so that nothing is left without a parent)."""
    for p in processes:
        if p.poll() is None:
            kill(descendants(p.pid))
            kill([p.pid])
            p.wait()


def on_signal(number, frame):
    sys.exit(128 + number)  # through the `finally` that ends the tests


# ------------------------------------------------------------------------------------------------- the two parts
def files_of_tests():
    """Test -> its source file, from tests/*.cpp of this checkout."""
    found = {}
    for path in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "*.cpp")):
        for line in read_lines(path):
            m = re.match(r"^TEST\((\w+)\)", line)
            if m:
                found[m.group(1)] = path
    return found


def cut(names, files, first, seconds, beside):
    """The two parts of `names`; first: the tests that run first; beside: the seconds of the other suites."""
    if not seconds:
        seconds, beside = dict.fromkeys(names, 1.0), 0.0
    known = set(names)
    first = [t for t in dict.fromkeys(first) if t in known]
    half = (sum(seconds.get(t, 0.0) for t in names) + beside) / 2
    parts, spent = ([], []), [0.0, beside]
    for t in first:
        k = 0 if spent[0] + seconds.get(t, 0.0) <= half else 1
        parts[k].append(t)
        spent[k] += seconds.get(t, 0.0)
    groups, chosen, file = [], set(first), None  # the other tests, file by file
    for t in names:
        if t in chosen:
            continue
        if not groups or files.get(t, file) != file:
            groups.append([])
            file = files.get(t, file)
        groups[-1].append(t)
    weight = [sum(seconds.get(t, 0.0) for t in g) for g in groups]
    at = min(range(len(groups) + 1), key=lambda i: max(spent[0] + sum(weight[:i]), spent[1] + sum(weight[i:])))
    return parts[0] + sum(groups[:at], []), parts[1] + sum(groups[at:], [])


# ------------------------------------------------------------------------------------------------------ the run
class Job:
    """One process of a worker: a suite (run by ctest) or a part of unit (names: its tests)."""

    def __init__(self, command, build, plan, label, env, names=None):
        self.command, self.build, self.env, self.names = command, build, env, names
        self.label, self.path = label, os.path.join(plan, "out." + label)
        self.process = self.begun = self.seconds = None

    def start(self):
        self.begun = time.monotonic()
        with open(self.path, "wb") as out:
            self.process = subprocess.Popen(self.command, cwd=self.build, env=self.env, stdin=subprocess.DEVNULL,
                                            stdout=out, stderr=subprocess.STDOUT)

    def ended(self):
        if self.process.poll() is None:
            return False
        self.seconds = time.monotonic() - self.begun
        return True

    def output(self):
        with open(self.path, errors="replace") as f:
            return f.read()


def part_failure(job):
    """What is wrong with a part of unit that has ended, as ctest would say it; None: nothing."""
    rc, text = job.process.returncode, job.output()
    if rc < 0:
        return f"Exception: {signal.Signals(-rc).name}"
    if rc != 0:
        return "Failed"
    ran, want = collections.Counter(RESULT.findall(text)), collections.Counter(job.names)
    counts = COUNTS.findall(text)
    if ran == want and len(counts) == 1 and counts[0][:3] == (str(len(job.names)), str(len(job.names)), "0"):
        return None
    with open(job.path, "a") as f:
        f.write(f"{job.label}: {len(job.names)} tests to run once each; its summary: {counts[:1] or 'none'}\n")
        for t in sorted(set(ran) | set(want)):
            if ran[t] != want[t]:
                f.write(f"{job.label}: {t} ran {ran[t]} times, not {want[t]}\n")
    return "Failed"


def unit_block(number, total, jobs, passed, build):
    """unit as ctest writes a test into LastTest.log; jobs: both parts, or the one that failed."""
    out = [job.output() for job in jobs]
    if passed and len(jobs) > 1:
        counts = [list(map(int, COUNTS.search(text).groups())) for text in out]
        out = [COUNTS.sub("", text).rstrip("\n") + "\n" for text in out]
        out.append("\n%d tests, %d passed, %d failed (%d checks, %d failed)\n" % tuple(map(sum, zip(*counts))))
    how = ", ".join(f"{len(job.names)} tests in {job.seconds:.2f} s" for job in jobs)
    return (f"{number}/{total} Testing: unit\n{number}/{total} Test: unit\n"
            f'Command: "{jobs[0].command[0]}" ({"two parts" if passed else jobs[0].label}: {how})\n'
            f"Directory: {build}\nOutput:\n{RULE}\n" + "".join(out).rstrip("\n") +
            f"\n<end of output>\nTest time = {sum(job.seconds for job in jobs):6.2f} sec\n{RULE}\n"
            f"Test {'Passed' if passed else 'Failed'}.\n{RULE}\n\n")


def ctest_line(number, total, index, name, result, seconds):
    return f"{number}/{total} Test #{index}: {name} {'.' * max(3, 32 - len(name))}{result} {seconds:7.2f} sec"


def in_parts(build, plan, tests):
    """unit in two parts beside the other suites. tests: ctest's, name -> its number. Returns the exit status."""
    build = os.path.abspath(build)
    program = os.path.join(build, "popso_tests")
    listed = subprocess.run([program, "--list"], cwd=build, capture_output=True, text=True)
    names = listed.stdout.split()
    if listed.returncode != 0 or not names:
        print(f"gate: popso_tests --list: exit status {listed.returncode}, {len(names)} tests")
        return 8
    seconds = {t: float(s) for t, s in (line.split() for line in read_lines(plan, "unit_seconds"))}
    beside = float((read_lines(plan, "beside") or ["0"])[0])
    env = {**os.environ, "POPSO_TESTS_STOP": "1", "POPSO_TESTS_FIRST": os.path.join(plan, "tests")}
    parts = []
    for k, part in enumerate(cut(names, files_of_tests(), read_lines(plan, "tests"), seconds, beside), 1):
        if part:
            folder = os.path.join(plan, f"tmp{k}")
            os.makedirs(folder, exist_ok=True)
            parts.append(Job([program, "--exact", *part], build, plan, f"part{k}", {**env, "TMPDIR": folder}, part))
    order = [s for s in read_lines(plan, "suites") if s in tests and s != "unit"]
    order += [s for s in tests if s not in order and s != "unit"]
    suites = [Job(["ctest", "-R", f"^{re.escape(s)}$"], build, plan, s, env) for s in order]
    waiting, running = parts[:1] + suites + parts[1:], []
    state = os.path.join(build, "Testing", "Temporary")
    last_log, log, number, total, summary = os.path.join(state, "LastTest.log"), [], 0, len(tests), None
    gate = int(os.environ.get("GATE_PID") or 0)
    os.makedirs(state, exist_ok=True)
    for old in ("LastTestsFailed.log", "LastTest.log"):
        if os.path.exists(os.path.join(state, old)):
            os.remove(os.path.join(state, old))

    def failure(name, result, secs):
        print(ctest_line(number, total, tests[name], name, result, secs))
        print(f"stopped: {number - 1} tests passed, 1 failed ({name}) out of {total}")
        return 8

    try:
        while waiting or running:
            while len(running) < 2:
                # One suite at a time: ctest writes its log to one place.
                busy = any(j.names is None for j in running)
                job = next((j for j in waiting if j.names or not busy), None)
                if job is None:
                    break
                waiting.remove(job)
                running.append(job)
                job.start()
            job = next((j for j in running if j.ended()), None)
            if job is None:
                time.sleep(0.05)
                if gate:
                    try:
                        os.kill(gate, 0)
                    except ProcessLookupError:
                        return 8  # the gate is gone: so are its tests
                continue
            running.remove(job)
            if job.names is None:  # a suite: ctest has judged it, and has written its log
                number += 1
                text = job.output()
                log.append("\n".join(read_lines(last_log)) + "\n\n")
                count = re.search(r"^.*tests passed.* out of 1$", text, re.M)
                if job.process.returncode != 0 or not count:
                    line = next((m.group(3) for m in map(LINE.match, text.splitlines()) if m), "")
                    result = re.sub(r"\s+[0-9.]+ sec.*$", "", line)
                    return failure(job.label, result if FAILED.search(result) else "***Failed", job.seconds)
                summary = re.sub(r"1$", str(total), count.group(0))
                continue
            wrong = part_failure(job)
            if wrong:
                number += 1
                log.append(unit_block(number, total, [job], False, build))
                return failure("unit", "***" + wrong, job.seconds)
            if all(p.seconds is not None for p in parts):
                number += 1
                log.append(unit_block(number, total, parts, True, build))
        print(summary or f"100% tests passed out of {total}")
        return 0
    finally:
        end_all([j.process for j in running if j.process])  # first: a ctest that still runs writes to the log's place
        with open(last_log, "w") as f:
            f.write("".join(log))
        costs = os.path.join(state, "CTestCostData.txt")
        if os.path.exists(costs):
            os.remove(costs)  # it has the suites without unit, which a later plain ctest -j 2 would then start last


def in_one(build, plan):
    """The plain ctest -j 2, with unit in one process. Returns the exit status."""
    state = os.path.join(build, "Testing", "Temporary")
    costs = os.path.join(state, "CTestCostData.txt")
    suites = ["unit"] + [s for s in read_lines(plan, "suites") if s != "unit"]
    os.makedirs(state, exist_ok=True)
    with open(costs, "w") as f:
        f.writelines(f"{s} 1 {1000 - i}\n" for i, s in enumerate(suites))
        f.write("---\n")
    for old in ("LastTestsFailed.log", "LastTest.log"):  # ctest starts the last run's failures first
        if os.path.exists(os.path.join(state, old)):
            os.remove(os.path.join(state, old))
    env = {**os.environ, "POPSO_TESTS_STOP": "1", "POPSO_TESTS_FIRST": os.path.join(plan, "tests")}
    ctest = subprocess.Popen(["ctest", "-j", "2", "--stop-on-failure"], cwd=build, env=env, text=True, errors="replace",
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    failed, total, passed = None, 0, 0
    try:
        for line in ctest.stdout:
            m = LINE.match(line)
            if failed:
                if m and "Passed" in m.group(3):
                    passed += 1
                elif m:
                    with open(os.path.join(plan, "ended"), "a") as f:
                        f.write(m.group(2) + "\n")
                continue
            sys.stdout.write(line)
            sys.stdout.flush()
            if m:
                total = int(m.group(1))
                if FAILED.search(m.group(3)):
                    failed = m.group(2)
                    end_tests(ctest)
                else:
                    passed += 1
        rc = ctest.wait()
    finally:
        end_all([ctest])
    if failed:
        print(f"stopped: {passed} tests passed, 1 failed ({failed}) out of {total}")
    if os.path.exists(costs):
        os.remove(costs)  # the order of this run is none of the next one's
    return rc


def tests_to_cut(build):
    """ctest's tests, name -> number, when `unit` is popso_tests and nothing more, so that it can be cut; else {}."""
    shown = subprocess.run(["ctest", "--show-only=json-v1"], cwd=build, capture_output=True, text=True).stdout
    try:
        tests = json.loads(shown)["tests"]
        unit = next(t for t in tests if t["name"] == "unit")
        plain = [os.path.basename(c) for c in unit["command"]] == ["popso_tests"]
        if plain and {p["name"] for p in unit.get("properties", [])} <= {"WORKING_DIRECTORY"}:
            return {t["name"]: i for i, t in enumerate(tests, 1)}
    except (ValueError, KeyError, TypeError, StopIteration):
        pass
    print("gate: ctest has no test `unit` that is popso_tests alone: ctest runs as it is")
    return {}


def main():
    args = [a for a in sys.argv[1:] if a != "--serial"]
    if len(args) != 2:
        sys.exit(__doc__)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, on_signal)
    build, plan = args[0], os.path.abspath(args[1])
    tests = {} if "--serial" in sys.argv[1:] else tests_to_cut(build)
    sys.exit(in_parts(build, plan, tests) if tests else in_one(build, plan))


if __name__ == "__main__":
    main()
