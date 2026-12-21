#!/usr/bin/env python3
"""ctest -j 2 for the gate (tools/gate.sh, T-0803): stops at the first test that fails, the likeliest first.

usage: python3 tools/gate_ctest.py <build dir> <dir>

<dir> has the gate's order of this run (tools/gate_record.py plan): `suites`, ctest's tests in order; `tests`, the
single tests that popso_tests and tests/cli run first (POPSO_TESTS_FIRST). `unit`, two thirds of the gate, always
starts at once, and the others run one after the other beside it, as in a plain `ctest -j 2`: ctest starts the tests
with the highest cost first, so the order goes in as costs.

`ctest --stop-on-failure` starts nothing new after a failure but waits for the tests that run (unit: minutes). So this
program ends them, ctest's own descendants and nothing else, and leaves them out of the report: their names go to
<dir>/ended. A passing run prints what ctest prints. Exit status: ctest's.
"""
import os
import re
import signal
import subprocess
import sys

# "***Skipped" and "***Not Run (Disabled)" are no failures.
LINE = re.compile(r"^\s*\d+/(\d+) Test\s+#\d+: (\S+) [ .]*(.*)$")
FAILED = re.compile(r"\*\*\*(?!Skipped|Not Run \(Disabled\))")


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


def end_tests(ctest):
    for _ in range(20):  # again for a process that was started meanwhile
        pids = descendants(ctest.pid)
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        try:
            ctest.wait(0.1)
            return
        except subprocess.TimeoutExpired:
            pass


def main():
    build, plan = sys.argv[1], os.path.abspath(sys.argv[2])
    state = os.path.join(build, "Testing", "Temporary")
    costs = os.path.join(state, "CTestCostData.txt")
    with open(os.path.join(plan, "suites")) as f:
        suites = ["unit"] + [s for s in f.read().split() if s != "unit"]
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
    if failed:
        print(f"stopped: {passed} tests passed, 1 failed ({failed}) out of {total}")
    if os.path.exists(costs):
        os.remove(costs)  # the order of this run is none of the next one's
    sys.exit(rc)


if __name__ == "__main__":
    main()
