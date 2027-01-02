"""Tests of benchmarks/tools/infeasible32.py (ctest "infeasible32") on two stored logs of popso 7805fdca (4 threads,
--deterministic, --work-limit 1e11): stein9inf proved, no-ip-64999 at the Work limit. Standard library only; no solver
is run.

usage: python3 test_infeasible32.py <source dir>
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = None
tool = None  # benchmarks/tools/infeasible32.py, imported in main()


class Reader(unittest.TestCase):
    def setUp(self):
        self.data = SOURCE / "tests" / "data" / "infeasible32"
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def read(self, *paths):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = tool.main(["read", *map(str, paths)])
        return code, out.getvalue()

    def row(self, out, model):
        return next(ln.split() for ln in out.splitlines() if ln.startswith(model + " "))

    def test_the_set(self):
        names = tool.models()
        self.assertEqual(len(names), 32)
        self.assertEqual(len(set(names)), 32)
        ref = json.loads((SOURCE / "benchmarks" / "reference" / "miplib_solu.json").read_text())
        self.assertEqual(ref["sets"]["infeasible32"], names)
        for m in names:
            self.assertEqual(ref["instances"][m]["status"], "infeasible", m)
            self.assertGreater(ref["instances"][m]["gz_bytes"], 0, m)
        self.assertEqual([u["label"] for u in tool.units()], names)

    def test_proved_and_at_the_limit(self):
        code, out = self.read(self.data)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.row(out, "stein9inf"), ["stein9inf", "INFEASIBLE", "no", "log", "no", "log"])
        self.assertEqual(self.row(out, "no-ip-64999")[1], "ITERATION_LIMIT")
        self.assertIn("proved: 1 of 96 runs\n", out)
        self.assertIn("no point reported", out)
        self.assertNotIn("WRONG", out)

    def test_a_point_is_wrong(self):
        text = (self.data / "no-ip-64999.s1.log").read_text().replace("\nObjective: -\n", "\nObjective: 0\n")
        (self.tmp / "no-ip-64999.s1.log").write_text(text)
        code, out = self.read(self.tmp)
        self.assertEqual(code, 1, out)
        self.assertIn("WRONG: no-ip-64999 seed 1: status ITERATION_LIMIT, objective 0", out)
        self.assertEqual(self.row(out, "no-ip-64999")[1], "WRONG")
        # a later log of the same run replaces the table's entry, not the finding
        code, out = self.read(self.tmp, self.data)
        self.assertEqual(code, 1, out)
        self.assertIn("WRONG: no-ip-64999 seed 1", out)

    def test_arms_are_counted_apart(self):
        for arm in "AB":
            shutil.copy(self.data / "stein9inf.s1.log", self.tmp / f"stein9inf.{arm}.s1.log")
        (self.tmp / "stein9inf.B.s2.log").write_text("killed before the summary\n")
        code, out = self.read(self.tmp)
        self.assertEqual(code, 0, out)
        self.assertIn("proved: 1 of 96 runs (arm A)", out)
        self.assertIn("proved: 1 of 96 runs (arm B)", out)
        self.assertIn("no status", out)

    def test_no_logs(self):
        self.assertEqual(self.read(self.tmp)[0], 2)


def main():
    global SOURCE, tool
    SOURCE = Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0, str(SOURCE / "benchmarks" / "tools"))
    import infeasible32
    tool = infeasible32
    unittest.main()


if __name__ == "__main__":
    main()
