"""Tests of benchmarks/reference.py's options (ctest "reference_options"): --rel-gap / --abs-gap
(parsing, POPSO_REF_GAP, the worker's command, the settings recorded in the meta), what --resume takes as
done, the cores a solver used and the warning, the versions, and --merge. Standard library only; no solver
is run.

usage: python3 test_reference_options.py <source dir>
"""
import io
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
                                      "mip_abs_gap": 1e-9, "threads": 4, "parallel": "on"})
        self.assertEqual(s["scip"], {"limits/time": 120.0, "limits/gap": 1e-6, "limits/absgap": 1e-9,
                                     "randomization/randomseedshift": 0, "limits/memory": 8192 * 0.8,
                                     "numerics/feastol (quadratic models)": "1e-9"})
        self.assertNotIn("limits/memory", ref.solver_settings(["scip"], 60, 1, 0, 1e-9, 1e-9)["scip"])

    def test_parallel_only_with_threads(self):
        # one thread: `parallel` stays at HiGHS's default, as in every stored one-thread run
        self.assertNotIn("parallel", ref.solver_settings(["highs"], 60, 1, 0, 1e-9, 1e-9)["highs"])
        self.assertEqual(ref.solver_settings(["highs"], 60, 2, 0, 1e-9, 1e-9)["highs"]["parallel"], "on")


def record(solvers=("highs", "scip"), time_limit=120.0, threads=4, mem=8192, rel=1e-6, ab=1e-9, highs="1.15.1",
           scip="10.0.2"):
    """A ref_runs record as main() writes it."""
    versions = {"highs": highs, "scip": scip}
    return {"date": "2026-12-30", "time_limit": time_limit, "threads": threads, "jobs": 1, "mem_limit_mb": mem,
            "rel_gap": rel, "abs_gap": ab, "solvers": list(solvers),
            "settings": ref.solver_settings(solvers, time_limit, threads, mem, rel, ab),
            "versions": {s: versions[s] for s in solvers}}


class Resume(unittest.TestCase):
    def test_same_run(self):
        now = record()
        for s in ("highs", "scip"):
            self.assertTrue(ref.run_done(json.loads(json.dumps(record())), s, now))

    def test_other_run(self):
        now = record()
        for kw in ({"time_limit": 600.0}, {"threads": 1}, {"rel": 1e-9}, {"ab": 0.0}, {"highs": "1.16.1", "scip": "10.1.1"}):
            for s in ("highs", "scip"):
                with self.subTest(kw=kw, solver=s):
                    self.assertFalse(ref.run_done(record(**kw), s, now))
        # an option only one of them gets: the memory limit is SCIP's
        self.assertTrue(ref.run_done(record(mem=4096), "highs", now))
        self.assertFalse(ref.run_done(record(mem=4096), "scip", now))
        with mock.patch.dict(os.environ, {"POPSO_REF_SCIP_FEASTOL": "default"}):
            other = record()
        self.assertTrue(ref.run_done(other, "highs", now))
        self.assertFalse(ref.run_done(other, "scip", now))

    def test_options_compared(self):
        # HiGHS 1.15.1 with threads=4 and without parallel: the published runs (T-1331)
        old = record()
        del old["settings"]["highs"]["parallel"]
        self.assertFalse(ref.run_done(old, "highs", record()))

    def test_old_record(self):
        # a record from before T-1332 says neither the version nor the options
        old = {k: v for k, v in record().items() if k not in ("settings", "versions")}
        for s in ("highs", "scip"):
            self.assertFalse(ref.run_done(old, s, record()))
            self.assertFalse(ref.run_done({**old, "settings": record()["settings"]}, s, record()))
            self.assertFalse(ref.run_done({**old, "versions": record()["versions"]}, s, record()))
        # an unknown version now is equal to nothing
        self.assertFalse(ref.run_done(old, "highs", {**record(), "versions": {}}))

    def test_done_solvers(self):
        now = record()
        both = {"highs": opt(5.0), "scip": opt(5.0)}
        self.assertEqual(ref.done_solvers({}, now), set())
        self.assertEqual(ref.done_solvers({"solvers": both}, now), set())
        self.assertEqual(ref.done_solvers({"solvers": both, "ref_runs": [record()]}, now), {"highs", "scip"})
        self.assertEqual(ref.done_solvers({"solvers": {"scip": opt(5.0)}, "ref_runs": [record()]}, now), {"scip"})
        # the stored result is the last run's: an earlier record that fits does not make it done
        runs = [record(), record(solvers=("highs",), threads=1)]
        self.assertEqual(ref.done_solvers({"solvers": both, "ref_runs": runs}, now), {"scip"})
        self.assertEqual(ref.done_solvers({"solvers": both, "ref_runs": runs[::-1]}, now), {"highs", "scip"})

    def test_main(self):
        # the whole of --resume with the solvers replaced: what a run stores, the next one takes as done
        model = os.path.join(SOURCE, "benchmarks", "instances", "lpsanity_feasible_0.mps")
        self.assertTrue(os.path.exists(model))
        calls = []

        def solve(solver, path, *_):
            calls.append(solver)
            return {**opt(5.0), "_model": {"stats": {"num_vars": 2}, "sense": "min"}}

        def run(out, highs="1.15.1", **kw):
            calls.clear()
            opts = {"--time-limit": "120", "--threads": "4", "--jobs": "1", **kw}
            # no solver runs, so --threads takes nothing of the machine: localcap.refuse would end main() where the
            # tests hold fewer threads (tools/local_cap.py -- ctest)
            with mock.patch.object(ref, "run_task", solve), mock.patch("lib.refsolvers.available_solvers",
                                                                       return_value=["highs", "scip"]), \
                    mock.patch.object(ref, "versions", return_value={"highs": highs, "scip": "10.0.2"}), \
                    mock.patch.object(ref, "judge", return_value=({"status": "optimal", "objective": 5.0, "bound": 5.0},
                                                                  True, [])), \
                    mock.patch.object(ref.localcap, "refuse"), \
                    mock.patch("signal.signal"), open(os.devnull, "w") as null, mock.patch("sys.stdout", null):
                self.assertEqual(ref.main([model, "--out", str(out), "--resume", *(x for kv in opts.items() for x in kv)]), 0)
            return sorted(calls)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            self.assertEqual(run(out), ["highs", "scip"])
            self.assertEqual(run(out), [])
            self.assertEqual(run(out, highs="1.16.1"), ["highs"])
            self.assertEqual(run(out, highs="1.16.1"), [])
            self.assertEqual(run(out, highs="1.16.1", **{"--threads": "1"}), ["highs", "scip"])
            # a file from before T-1332
            d = json.loads(out.read_text())
            for e in d["instances"].values():
                for r in e["ref_runs"]:
                    del r["settings"], r["versions"]
            out.write_text(json.dumps(d))
            self.assertEqual(run(out, highs="1.16.1", **{"--threads": "1"}), ["highs", "scip"])


def at_limit(cores, options=None, time=120.0):
    r = {"status": "timelimit", "objective": None, "bound": None, "time": time, "cpu_time": cores * time}
    return {**r, "thread_options": options} if options else r


class Cores(unittest.TestCase):
    def report(self, solver, results, threads=4):
        return ref.cores_report([{"solvers": {solver: r}} for r in results], [solver], threads)

    def test_mean(self):
        killed = {"status": "timelimit", "objective": None, "bound": None, "time": 480.0, "error": "hard timeout (killed)"}
        cores, unknown = ref.cores_used([at_limit(1.0), at_limit(2.0, time=60.0), {**opt(5.0), "cpu_time": 9.0}, killed])
        self.assertEqual([round(c, 9) for c in cores], [1.0, 2.0])  # not the solved one
        self.assertEqual(unknown, 1)

    def test_warns_at_one_core(self):
        # T-1331's four models: HiGHS 1.15.1 without parallel, and with it
        lines, warnings = self.report("highs", [at_limit(c, {"threads": 4, "parallel": "choose"})
                                                for c in (1.32, 1.01, 1.05, 0.98)])
        self.assertIn("mean 1.09 (0.98 to 1.32), --threads 4", lines[0])
        self.assertIn("threads=4, parallel=choose", lines[0])
        self.assertEqual(len(warnings), 1)
        self.assertIn("highs used about one core (mean 1.09) although 4 threads", warnings[0])
        lines, warnings = self.report("highs", [at_limit(c) for c in (2.60, 1.20, 1.91, 1.21)])
        self.assertIn("mean 1.73", lines[0])
        self.assertEqual(warnings, [])

    def test_no_warning(self):
        self.assertEqual(self.report("highs", [at_limit(1.0)], threads=1)[1], [])  # one was asked for
        lines, warnings = self.report("scip", [at_limit(1.0)])  # one whatever is asked for
        self.assertIn("its search has one thread", lines[0])
        self.assertEqual(warnings, [])

    def test_not_known(self):
        # nothing at the time limit, or stored without a processor time: said, not passed over
        lines, warnings = self.report("highs", [{**opt(5.0), "cpu_time": 1.0}])
        self.assertIn("not known", lines[0])
        old = {"status": "timelimit", "objective": None, "bound": None, "time": 120.0}
        self.assertIn("1 more without a processor time", self.report("highs", [old])[0][0])
        self.assertEqual((warnings, self.report("highs", [], threads=4)), ([], ([], [])))


class Versions(unittest.TestCase):
    def test_scip(self):
        from lib import refsolvers

        def model(*v):
            return mock.Mock(**{"getMajorVersion.return_value": v[0], "getMinorVersion.return_value": v[1],
                                "getTechVersion.return_value": v[2]})
        self.assertEqual(refsolvers.scip_version(model(10, 1, 1)), "10.1.1")  # version() says 10.01
        self.assertEqual(refsolvers.scip_version(model(10, 0, 2)), "10.0.2")  # version() says 10.0

    def test_requirements_pinned(self):
        lines = [ln.split("#")[0].strip() for ln in
                 Path(SOURCE, "benchmarks", "requirements.txt").read_text().splitlines()]
        pins = dict(ln.split("==") for ln in lines if ln)
        self.assertEqual(sorted(pins), ["highspy", "numpy", "pyscipopt"])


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

    def test_cores(self):
        # the parts are one model each: only --merge sees the mean
        a = part(self.d / "a.json", {"toy1": {"highs": at_limit(1.1)}})
        b = part(self.d / "b.json", {"toy2": {"highs": at_limit(1.3)}})
        with mock.patch("sys.stderr", io.StringIO()) as err:
            self.assertEqual(ref.merge(self.d / "all.json", [a, b]), 0)
        self.assertIn("warning: highs used about one core (mean 1.20)", err.getvalue())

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
    for v in ("POPSO_REF_GAP", "POPSO_REF_SCIP_FEASTOL"):
        os.environ.pop(v, None)
    sys.path.insert(0, os.path.join(SOURCE, "benchmarks"))
    import reference
    ref = reference
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # gate_order.py; PYTHONSAFEPATH=1 leaves it out (T-0913)
    import gate_order
    unittest.main(**gate_order.options())


if __name__ == "__main__":
    main()
