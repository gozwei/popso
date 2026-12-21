#!/usr/bin/env python3
"""The failed tests of ctest's last run, by name and subtest, with their output (tools/gate.sh, T-0615).

usage: python3 tools/ctest_failures.py <build dir> [--max-lines N] [--stopped "<tests>"]

Reads <build dir>/Testing/Temporary/LastTest.log (ctest writes every test's whole output there) and prints, for each
test that failed, one line naming it and its failing subtests:
    ctest failed: cli_regressions: FAIL test_x (__main__.Regressions.test_x) (lmip={}, mode=[], threads='2')
(Python unittest's FAIL / ERROR headers, GoogleTest's [  FAILED  ] lines; "no subtest named" when the output has
neither, as after a crash or a time-out), then the test's output, each line prefixed with "| " so that nothing in it
reads as one of the gate's own lines. Outputs longer than --max-lines (default 400) keep their first 50 and last
lines. Prints nothing when every test passed; exits 0 in every case (the gate's verdict is ctest's summary line).
--stopped: the run ended at its first failure (tools/gate_ctest.py, T-0803): the tests named, which the gate itself
ended, are left out, and the failing tests of popso_tests ("[FAIL] <test>" lines) are named too.
"""
import os
import re
import sys


def blocks(log):
    """(name, passed, output) for each test in a LastTest.log."""
    name, out, inside = None, [], False
    for line in log.splitlines():
        m = re.match(r"^\d+/\d+ Test: (.+)$", line)
        if m:
            name, out, inside = m.group(1).strip(), [], False
            continue
        if name is None:
            continue
        if not inside and line.startswith("Output:"):
            inside = True
            continue
        if inside:
            if line.startswith("<end of output>"):
                inside = False
                continue
            if line.startswith("-" * 20) and not out:
                continue  # the rule under "Output:"
            out.append(line)
            continue
        if line.startswith("Test Passed") or line.startswith("Test Failed") or line.startswith("Test Fail"):
            yield name, line.startswith("Test Passed"), out
            name = None
        elif re.match(r"^Test (Not Run|Skipped)", line):
            name = None


def subtests(out, unit=False):
    """The failing subtests named in a test's output, in order, without repeats (unit: popso_tests' too)."""
    seen = []
    for line in out:
        m = re.match(r"^(FAIL|ERROR): (.+)$", line)  # unittest
        if not m and unit:
            m = re.match(r"^\[(FAIL)\] (\w+)", line)
        if not m:
            m = re.match(r"^\[  FAILED  \] ((?!\d+ tests?,)\S+)", line)  # GoogleTest (not its count line)
            item = m and "FAILED " + m.group(1)
        else:
            item = m.group(1) + " " + m.group(2)
        if item and item not in seen:
            seen.append(item)
    return seen


def main():
    args = sys.argv[1:]
    max_lines = 400
    if "--max-lines" in args:
        i = args.index("--max-lines")
        max_lines = int(args[i + 1])
        del args[i:i + 2]
    stopped, ended = "--stopped" in args, []
    if stopped:
        i = args.index("--stopped")
        ended = args[i + 1].split()
        del args[i:i + 2]
    if len(args) != 1:
        sys.exit(__doc__)
    path = os.path.join(args[0], "Testing", "Temporary", "LastTest.log")
    try:
        with open(path, errors="replace") as f:
            log = f.read()
    except OSError as e:
        print(f"ctest failed: (no log of the last run: {e})")
        return
    for name, passed, out in blocks(log):
        if passed or name in ended:
            continue
        named = subtests(out, unit=stopped)
        if not named:
            print(f"ctest failed: {name}: no subtest named (see its output)")
        for s in named:
            print(f"ctest failed: {name}: {s}")
        if len(out) > max_lines:
            head = 50
            tail = max_lines - head
            out = out[:head] + [f"[... {len(out) - head - tail} lines left out ...]"] + out[-tail:]
        print(f"| ---- output of {name} ----")
        for line in out:
            print("| " + line)
        print(f"| ---- end of {name} ----")


if __name__ == "__main__":
    main()
