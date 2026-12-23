"""Tests of benchmarks/reference.py's options (ctest "reference_options"): --rel-gap / --abs-gap
(parsing, POPSO_REF_GAP, the worker's command, the settings recorded in the meta, --resume's key) and
--merge. Standard library only; no solver is run.

usage: python3 test_reference_options.py <source dir>
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SOURCE = None
ref = None  # benchmarks/reference.py, imported in main() with POPSO_REF_GAP unset


def part(path, instances, **meta):
    """A result file of a partial run: {name: {solver: result}}."""
    m = {"generated": "2026-12-09T10:00:00", "time_limit": 120.0, "threads": 4, "jobs": 1,
         "mem_limit_mb": 8192, "rel_gap": 1e-6, "abs_gap": 1e-9,
         "settings": ref.solver_settings(["highs", "scip"], 120.0, 4, 8192, 1e-6, 1e-9),
         "versions": {"highs": "1.15.1", "scip": "10.0"}}
    m.update(meta)
    data = {"meta": m, "instances": {
        n: {"file": f"benchmarks/miplib/{n}.mps.gz", "num_vars": 3, "sense": "min", "status": "x",
            "objective": None, "bound": None, "agree": True, "notes": [], "solvers": ss}
        for n, ss in instances.items()}}
    Path(path).write_text(json.dumps(data))
    return str(path)


def opt(z, t=1.0):
    return {"status": "optimal", "objective": z, "bound": z, "time": t, "raw_status": "optimal", "gap": 0.0}


class GapOptions(unittest.TestCase):
    def test_defaults(self):
        a = ref.build_parser().parse_args([])
        self.assertEqual(a.rel_gap, 1e-9)
        self.assertEqual(a.abs_gap, 1e-9)

    def test_values(self):
        a = ref.build_parser().parse_args(["--rel-gap", "1e-6"])
        self.assertEqual(a.rel_gap, 1e-6)
        self.assertEqual(a.abs_gap, 1e-9)
        a = ref.build_parser().parse_args(["--rel-gap", "0.0001", "--abs-gap", "0"])
        self.assertEqual((a.rel_gap, a.abs_gap), (1e-4, 0.0))

    def test_refused(self):
        for bad in ("-1e-6", "x", "nan", "inf", ""):
            with self.subTest(bad=bad), open(os.devnull, "w") as null:
                old, sys.stderr = sys.stderr, null
                try:
                    with self.assertRaises(SystemExit):
                        ref.build_parser().parse_args(["--rel-gap", bad])
                    with self.assertRaises(SystemExit):
                        ref.build_parser().parse_args(["--abs-gap", bad])
                finally:
                    sys.stderr = old

    def test_env_default(self):
        # POPSO_REF_GAP (read when lib/refsolvers.py is imported) sets both defaults; the options win
        code = ("import sys; sys.path.insert(0, 'benchmarks'); import reference as r; "
                "a = r.build_parser().parse_args(sys.argv[1:]); print(repr(a.rel_gap), repr(a.abs_gap))")
        env = {**os.environ, "POPSO_REF_GAP": "1e-4"}
        for argv, want in (([], "0.0001 0.0001"), (["--rel-gap", "1e-6"], "1e-06 0.0001")):
            out = subprocess.run([sys.executable, "-c", code, *argv], cwd=SOURCE, env=env, capture_output=True,
                                 text=True, check=True).stdout.split()
            self.assertEqual(" ".join(out), want)

    def test_worker_command(self):
        # the parent passes the gaps to each solve's subprocess, which reads back the same values
        for rel, ab in ((1e-6, 1e-9), (1e-9, 1e-9), (0.1 + 0.2, 0.0)):
            cmd = ref.worker_cmd("scip", "x.mps", 120.0, 4, 8192, rel, ab)
            self.assertEqual(cmd[2:5], ["--worker", "scip", "x.mps"])
            a = ref.build_parser().parse_args(cmd[2:])
            self.assertEqual(a.worker, ["scip", "x.mps"])
            self.assertEqual((a.rel_gap, a.abs_gap, a.time_limit, a.threads, a.mem_limit),
                             (rel, ab, 120.0, 4, 8192))

    def test_settings(self):
        s = ref.solver_settings(["highs", "scip"], 120.0, 4, 8192, 1e-6, 1e-9)
        self.assertEqual(s["highs"], {"output_flag": False, "time_limit": 120.0, "mip_rel_gap": 1e-6,
                                      "mip_abs_gap": 1e-9, "threads": 4})
        self.assertEqual(s["scip"], {"limits/time": 120.0, "limits/gap": 1e-6, "limits/absgap": 1e-9,
                                     "randomization/randomseedshift": 0, "limits/memory": 8192 * 0.8})
        self.assertNotIn("limits/memory", ref.solver_settings(["scip"], 60, 1, 0, 1e-9, 1e-9)["scip"])

    def test_resume_key(self):
        old = {"time_limit": 120.0, "threads": 4, "solvers": ["highs"]}  # a record from before the option: 1e-9
        self.assertTrue(ref.run_done(old, 120.0, 4, 1e-9, 1e-9))
        self.assertFalse(ref.run_done(old, 120.0, 4, 1e-6, 1e-9))
        new = {**old, "rel_gap": 1e-6, "abs_gap": 1e-9}
        self.assertTrue(ref.run_done(new, 120.0, 4, 1e-6, 1e-9))
        self.assertFalse(ref.run_done(new, 120.0, 4, 1e-6, 0.0))
        self.assertFalse(ref.run_done(new, 600.0, 4, 1e-6, 1e-9))


class Merge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.null = open(os.devnull, "w")
        self.old = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = self.null

    def tearDown(self):
        sys.stdout, sys.stderr = self.old
        self.null.close()
        self.tmp.cleanup()

    def test_merge(self):
        a = part(self.d / "a.json", {"toy1": {"highs": opt(5.0)}, "toy2": {"highs": opt(7.0)}})
        b = part(self.d / "b.json", {"toy1": {"scip": opt(5.0)}}, generated="2026-12-09T09:00:00")
        c = part(self.d / "c.json", {"toy2": {"scip": {"status": "timelimit", "objective": 8.0, "bound": 6.0,
                                                       "time": 120.0, "raw_status": "timelimit"}}})
        out = self.d / "all.json"
        self.assertEqual(ref.merge(out, [a, b, c], note="queue units"), 0)
        d = json.loads(out.read_text())
        self.assertEqual(sorted(d["instances"]), ["toy1", "toy2"])
        t1, t2 = d["instances"]["toy1"], d["instances"]["toy2"]
        self.assertEqual(sorted(t1["solvers"]), ["highs", "scip"])
        self.assertEqual((t1["status"], t1["objective"], t1["agree"]), ("optimal", 5.0, True))
        self.assertEqual((t2["status"], t2["objective"], t2["agree"]), ("optimal", 7.0, True))
        m = d["meta"]
        self.assertEqual((m["rel_gap"], m["abs_gap"], m["time_limit"], m["threads"]), (1e-6, 1e-9, 120.0, 4))
        self.assertEqual(m["settings"]["scip"]["limits/gap"], 1e-6)
        self.assertEqual(m["generated"], "2026-12-09T09:00:00")
        self.assertEqual((m["merged"]["parts"], m["merged"]["note"]), (3, "queue units"))

    def test_judged_again(self):
        # a part's stale verdict is not kept: two optima that disagree make the merged entry disagree
        a = part(self.d / "a.json", {"toy": {"highs": opt(5.0)}})
        b = part(self.d / "b.json", {"toy": {"scip": opt(6.0)}})
        out = self.d / "all.json"
        self.assertEqual(ref.merge(out, [a, b]), 2)
        self.assertFalse(json.loads(out.read_text())["instances"]["toy"]["agree"])

    def test_refusals(self):
        a = part(self.d / "a.json", {"toy": {"highs": opt(5.0)}})
        out = self.d / "all.json"
        for name, kw in (("gap", {"rel_gap": 1e-9}), ("abs", {"abs_gap": 0.0}), ("threads", {"threads": 1}),
                         ("version", {"versions": {"highs": "1.14.0", "scip": "10.0"}}),
                         ("updated", {"updates": [{"date": "2026-12-09"}]})):
            with self.subTest(name=name):
                b = part(self.d / f"b_{name}.json", {"toy": {"scip": opt(5.0)}}, **kw)
                self.assertEqual(ref.merge(out, [a, b]), 1)
        dup = part(self.d / "dup.json", {"toy": {"highs": opt(5.0)}})
        self.assertEqual(ref.merge(out, [a, dup]), 1)
        self.assertFalse(out.exists())


class Paths(unittest.TestCase):
    def test_file_on_another_drive(self):
        # Windows: os.path.relpath raises between drives (T-0793); the path is then absolute
        with tempfile.TemporaryDirectory() as td, \
                mock.patch("os.path.relpath", side_effect=ValueError("path is on mount 'C:', start on mount 'D:'")):
            self.assertEqual(ref.repo_rel(Path(td) / "toy.mps"), os.path.abspath(Path(td) / "toy.mps"))
            self.assertEqual(ref.repo_rel(ref.BENCH / "run.py"), "benchmarks/run.py")


def main():
    global SOURCE, ref
    SOURCE = os.path.abspath(sys.argv.pop(1))
    os.environ.pop("POPSO_REF_GAP", None)
    sys.path.insert(0, os.path.join(SOURCE, "benchmarks"))
    import reference
    ref = reference
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # gate_order.py; PYTHONSAFEPATH=1 leaves it out (T-0913)
    import gate_order
    unittest.main(**gate_order.options())


if __name__ == "__main__":
    main()
