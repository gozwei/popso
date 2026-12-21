"""The development gate's two rules for these test programs (tools/gate.sh, T-0803), from the variables that popso_tests
reads too (tests/test_main.cpp): POPSO_TESTS_STOP=1 ends a run at the first failure (unittest's failfast);
POPSO_TESTS_FIRST=<file> runs the test methods named in the file, one per line, before the others. With neither set,
options() is empty and the programs run as they are written.
"""
import os
import unittest


def flat(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from flat(t)
        else:
            yield t


class NamedFirst(unittest.TestLoader):
    def __init__(self, names):
        super().__init__()
        self.place = {n: i for i, n in reversed(list(enumerate(names)))}

    def loadTestsFromModule(self, *args, **kw):
        tests = flat(super().loadTestsFromModule(*args, **kw))
        return self.suiteClass(sorted(tests, key=lambda t: self.place.get(t.id().rsplit(".", 1)[-1], len(self.place))))


def options():
    """Keyword arguments for unittest.main."""
    kw = {}
    if os.environ.get("POPSO_TESTS_STOP") == "1":
        kw["failfast"] = True
    path = os.environ.get("POPSO_TESTS_FIRST")
    if path:
        try:
            with open(path) as f:
                kw["testLoader"] = NamedFirst(f.read().split())
        except OSError:
            pass  # the written order
    return kw
