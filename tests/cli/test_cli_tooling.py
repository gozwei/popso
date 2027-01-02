"""CLI tests of the user-model tooling: popso --write-anon / --anon-map / --anon-seed /
--anon-keep-order / --solve and --profile, and of the default log (ctest "cli_tooling").

usage: python3 test_cli_tooling.py <popso executable> <source dir>
"""
import itertools
import json
import os
import pathlib
import platform
import random
import re
import subprocess
import sys
import tempfile
import unittest

POPSO = None
SOURCE = None


def run(*args):
    return subprocess.run([POPSO, *args], capture_output=True, text=True, timeout=120)


def read(path):
    with open(path) as f:
        return f.read()


def instance(name):
    return os.path.join(SOURCE, "benchmarks", "instances", name + ".mps")


def mps_names(path):
    """Row (other than N rows) and column names of an MPS file."""
    rows, cols, section = set(), set(), None
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("*"):
                continue
            if not line[0].isspace():
                section = line.split()[0]
                continue
            tok = line.split()
            if section == "ROWS" and tok[0].upper() != "N":
                rows.add(tok[1])
            elif section == "COLUMNS" and "'MARKER'" not in tok:
                cols.add(tok[0])
    return rows, cols


class CliTooling(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_write_anon_exits_without_solving(self):
        src = instance("pwlnet_tiny_1")
        out, mp = self.path("a.mps"), self.path("a.map")
        r = run(src, "--write-anon", out, "--anon-map", mp)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("Status:", r.stdout)
        text = read(out)
        tokens = set(text.split())
        rows, cols = mps_names(src)
        generic = re.compile(r"^[xcsi]\d+$")
        for name in rows | cols:
            if not generic.match(name):
                self.assertNotIn(name, tokens)
        self.assertTrue(text.startswith("NAME anon\n"))
        # The map: a comment line, then "<new> <original>" for every column, row, SOS set and indicator.
        lines = read(mp).splitlines()
        self.assertTrue(lines[0].startswith("#"))
        pairs = [line.split() for line in lines[1:]]
        self.assertTrue(all(len(p) == 2 for p in pairs))
        originals = {p[1] for p in pairs}
        self.assertTrue(rows <= originals)
        self.assertTrue(cols <= originals)
        new_cols = [p[0] for p in pairs if p[0].startswith("x")]
        self.assertEqual(len(new_cols), len(cols))

    def test_seed_and_keep_order(self):
        src = instance("setcover_tiny_1")
        a, b, c, k = (self.path(n) for n in ("a.mps", "b.mps", "c.mps", "k.mps"))
        self.assertEqual(run(src, "--write-anon", a, "--verbosity", "0").returncode, 0)
        self.assertEqual(run(src, "--write-anon", b, "--verbosity", "0").returncode, 0)
        self.assertEqual(run(src, "--write-anon", c, "--anon-seed", "17", "--verbosity", "0").returncode, 0)
        kmap = self.path("k.map")
        self.assertEqual(run(src, "--write-anon", k, "--anon-keep-order", "--anon-map", kmap).returncode, 0)
        self.assertEqual(read(a), read(b))
        self.assertNotEqual(read(a), read(c))
        # Keep order: x<j> is the j-th column of the original.
        _, cols = mps_names(src)
        with open(src) as f:
            order = []
            section = None
            for line in f:
                if line.strip() and not line[0].isspace():
                    section = line.split()[0]
                elif section == "COLUMNS" and "'MARKER'" not in line and line.split()[0] not in order:
                    order.append(line.split()[0])
        pairs = [line.split() for line in read(kmap).splitlines()[1:]]
        self.assertEqual([p[1] for p in pairs if p[0].startswith("x")], order)

    def test_option_rules(self):
        src = instance("knapsack_tiny_1")
        r = run(src, "--write-anon", self.path("a.mps"), "--profile", self.path("p.json"))
        self.assertEqual(r.returncode, 2)  # needs --solve
        self.assertIn("--solve", r.stderr)
        r = run(src, "--anon-map", self.path("m"))
        self.assertEqual(r.returncode, 2)  # needs --write-anon
        r = run(src, "--write-anon", self.path("a.mps"), "--solve", "--profile", self.path("p.json"),
                "--threads", "1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Status: OPTIMAL", r.stdout)
        self.assertTrue(os.path.exists(self.path("a.mps")))
        json.loads(read(self.path("p.json")))

    def test_bad_command_line_is_short(self):
        """A bad command line: the error, one line that names --help, exit status 2; not the help text (T-1378)."""
        src = instance("knapsack_tiny_1")
        hint = "Try 'popso --help'."
        cases = [
            ((src, "--no-such-option"), "unknown option --no-such-option"),
            ((src, "--sol"), "missing value for --sol"),
            ((src, "--gap", "abc"), "invalid value for --gap: 'abc'"),
            ((src, "--threads", "2x"), "invalid value for --threads: '2x'"),
            ((src, "--time-limit", "-1"), "time limit must be nonnegative"),
            ((src, "--threads", "5000"), "threads must be in [0, 4096]"),
            ((src, "--format", "xyz"), "format must be 'mps', 'lp' or 'cbf'"),
            ((src, "--symmetry", "maybe"), "symmetry must be 'on' or 'off'"),
            ((src, "--lp-method", "magic"), "lp-method must be 'auto', 'simplex' or 'barrier'"),
            ((src, "second.mps"), "unexpected argument second.mps"),
            ((), "no model file given"),
            (("--threads", "1"), "no model file given"),
            ((src, "--solve"), "--anon-map, --anon-seed, --anon-keep-order and --solve go with --write-anon"),
            ((src, "--write-anon", self.path("a.mps"), "--sol", self.path("a.sol")),
             "--write-anon exits without solving; add --solve for --sol, --duals, --start or --profile"),
        ]
        for args, error in cases:
            with self.subTest(error=error, args=args):
                r = run(*args)
                self.assertEqual(r.returncode, 2)
                self.assertEqual(r.stdout, "")
                self.assertEqual(r.stderr.splitlines(), ["popso: " + error, hint])
        # The longest output: a warning comes before the error.
        r = run(src, "--work-limit", "5", "--solve")
        self.assertEqual(r.returncode, 2)
        lines = r.stderr.splitlines()
        self.assertEqual(len(lines), 3, r.stderr)
        self.assertTrue(lines[0].startswith("popso: warning: --work-limit"), r.stderr)
        self.assertEqual(lines[2], hint)

    def test_help_is_whole(self):
        for option in ("--help", "-h"):
            r = run(option)
            self.assertEqual(r.returncode, 0)
            self.assertEqual(r.stderr, "")
            self.assertTrue(r.stdout.startswith("usage: popso "), r.stdout[:200])
            self.assertIn("  --help                show this message\n", r.stdout)

    def check_profile(self, src, *extra):
        out = self.path("p.json")
        r = run(src, "--profile", out, "--threads", "1", "--verbosity", "0", *extra)
        self.assertEqual(r.returncode, 0, r.stderr)
        text = read(out)
        js = json.loads(text)
        self.assertEqual(js["profile_version"], 1)
        for key in ("solver", "model", "numerics", "presolve", "run"):
            self.assertIn(key, js)
        self.assertEqual(sum(js["model"]["row_classes"].values()), js["model"]["rows"])
        self.assertNotIn(os.path.basename(src), text)
        rows, cols = mps_names(src)
        strings = set()

        def walk(v):
            if isinstance(v, str):
                strings.add(v)
            elif isinstance(v, list):
                for x in v:
                    walk(x)
            elif isinstance(v, dict):
                for k, x in v.items():
                    strings.add(k)
                    walk(x)
        walk(js)
        self.assertFalse((rows | cols) & strings)
        return js

    def test_profile_milp_lp_qp(self):
        js = self.check_profile(instance("gap_tiny_1"))
        self.assertEqual(js["run"]["status"], "OPTIMAL")
        self.assertTrue(js["run"]["incumbents"])
        self.assertTrue(all(e["source"] for e in js["run"]["incumbents"]))
        js = self.check_profile(instance("lpsanity_ranges_0"))
        self.assertEqual(js["run"]["status"], "OPTIMAL")
        js = self.check_profile(os.path.join(SOURCE, "tests", "data", "maros_meszaros", "HS35.mps"))
        self.assertGreater(js["model"]["quadratic"]["nonzeros"], 0)

    def test_profile_on_time_limit(self):
        js = self.check_profile(instance("cflp_medium_1"), "--time-limit", "0.05")
        self.assertEqual(js["run"]["status"], "TIME_LIMIT")
        self.assertEqual(js["solver"]["time_limit"], 0.05)


class DefaultLog(unittest.TestCase):
    """T-1344: the default log is a short one for a user; --verbosity 2 prints every line of it and the counters of the
    solver's parts, which benchmarks/run.py keeps."""

    PROGRESS = re.compile(r"^ *\d+ nodes +\d+ open  bound ")  # a line of the search's progress
    # Starts of lines that the default log had before T-1344 on each model of test_short_and_full.
    COUNTERS = ("ROOTSTAT ", "Farkas within tolerance: ", "Order cycles ", "Strong branching's closed children ",
                "Incumbents against a proven verdict ")
    # What run.py read from the default log of gap_small_1 before T-1344, by the start of the names.
    RECORD = {"": "nodes lp_iterations work presolved root_bound node_time sub_time carry_lazy",
              "farkas_tol_": "checked within nodes children resolves optimal pivots model model_optimal model_within",
              "open_ray_": "solves candidates tested accepted margin refused nodes",
              "sb_proof_": "given given_sub refused refused_sub",
              "contra_": "searches root tree infeasible within optimal",
              "cancel_agg_": "fired calls components sources rows cancelled cuts kept detect_work sepa_work stopped",
              "order_cycle_": "loops arcs nodes components pack_rows cycle_cuts subtour_cuts left work trials kept "
                              "undone_work"}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def log(self, model, *args, **switches):
        env = {k: v for k, v in os.environ.items() if not k.startswith("MILP_")}
        env.update(switches)
        r = subprocess.run([POPSO, model, "--time-limit", "60", "--mem-limit", "2000", *args], capture_output=True,
                           text=True, timeout=120, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.splitlines()

    @staticmethod
    def untimed(line):
        return re.sub(r" *\b\d+(?:\.\d+)?(?:e[-+]?\d+)? ?s\b", " <time>", line)

    def test_short_and_full(self):
        """Line for line on three models, seconds apart: the log at 1 is what the default prints, and it is in the one at
        2 in its order; the counters are at 2 only."""
        for name in ("gap_small_1", "cflp_small_1", "knapsack_small_1"):
            with self.subTest(model=name):
                args = (instance(name), "--threads", "1", "--deterministic")
                short, one, full = ([self.untimed(x) for x in self.log(*args, *v)]
                                    for v in ((), ("--verbosity", "1"), ("--verbosity", "2")))
                self.assertEqual(short, one)
                rest = iter(full)
                for line in short:
                    self.assertTrue(any(line == x for x in rest), f"not at verbosity 2, or not at its place: {line}")
                for start in self.COUNTERS:
                    self.assertTrue(any(x.startswith(start) for x in full), start)
                    self.assertFalse(any(x.startswith(start) for x in short), start)
                self.assertEqual([x for x in short if "MILP_" in x], [])
                for start in ("Presolve: ", "Root LP: ", "Status: ", "Objective: ", "Bound: ", "Gap: ", "Nodes: ",
                              "LP iterations: ", "Work: ", "Time: "):
                    self.assertTrue(any(x.startswith(start) for x in short), start)

    def test_length(self):
        """Also with a root restart, which at more threads happens in some runs: its lines are at 2."""
        for args in ((), ("--threads", "1"), ("--threads", "2", "--deterministic")):
            with self.subTest(args=args):
                lines = [x for x in self.log(instance("knapsack_small_1"), *args) if not self.PROGRESS.match(x)]
                self.assertLessEqual(len(lines), 12, "\n".join(lines))

    def test_solves_inside_a_solve(self):
        """Twelve independent blocks: the first pass logs what the blocks' searches say one level up, so at 2 their
        logger is at 1 and must still print the counters (Logger's second argument); the default has a line a block."""
        r = random.Random(1344)
        cost, rows, cols = [], [], []
        for block in range(12):
            x = [f"x{block}_{i}" for i in range(12)]
            cols += x
            cost += [f"{r.randint(20, 60)} {v}" for v in x]
            for _ in range(3):
                w = [r.randint(15, 50) for _ in x]
                rows.append(" + ".join(f"{a} {v}" for a, v in zip(w, x)) + f" <= {sum(w) // 2}")
        model = os.path.join(self.tmp.name, "blocks.lp")
        with open(model, "w") as f:
            f.write("Maximize\n obj: " + "\n + ".join(cost) + "\nSubject To\n " + "\n ".join(rows) + "\nBinary\n " +
                    "\n ".join(cols) + "\nEnd\n")
        for verbosity, stats in ("1", 0), ("2", 12):
            with self.subTest(verbosity=verbosity):
                log = self.log(model, "--threads", "1", "--deterministic", "--verbosity", verbosity)
                self.assertEqual(sum(bool(re.match(r"Block \d+ of 12 ", x)) for x in log), 12)
                self.assertEqual(sum(x.startswith("ROOTSTAT ") for x in log), stats)

    def test_search_inside_the_search(self):
        """A level climb (MILP_LEVEL_CLIMB, test_regressions.py's test_level_climb_switched_off) searches a problem of its
        own, here to a work limit of its own. At 2 its lines are among the solve's as they were; the short log has none
        of them, its progress lines are the solve's."""
        points = list(itertools.product(range(3), repeat=3))
        rows = sorted({tuple(sorted((a, b, tuple(-(x + y) % 3 for x, y in zip(a, b)))))
                       for a, b in itertools.combinations(points, 2)})
        name = {p: f"x{j}" for j, p in enumerate(points)}
        model = os.path.join(self.tmp.name, "lines.lp")
        with open(model, "w") as f:
            f.write("minimize\n obj: " + " + ".join(name.values()) + "\nsubject to\n" +
                    "".join(" " + " + ".join(name[p] for p in row) + " >= 1\n" for row in rows) +
                    "binary\n " + " ".join(name.values()) + "\nend\n")
        early = {"MILP_LEVEL_DELAY": "0", "MILP_RESTART_FRAC": "0", "MILP_RESTART_MIN": "0", "MILP_MAX_RESTARTS": "0"}
        asked = limits = 0
        for seed in range(1, 41):  # some seeds ask no level, and few levels reach their limit
            args = (model, "--threads", "1", "--deterministic", "--gap", "0", "--seed", str(seed))
            full = self.log(*args, "--verbosity", "2", **early)
            climb = any(x.startswith("Level climb: a point of objective") for x in full)
            limit = "Work limit reached" in full
            if not climb or (asked and not limit):
                continue
            asked += 1
            limits += limit
            short = self.log(*args, **early)
            self.assertEqual([x for x in short if x.startswith(("Level climb", "Work limit"))], [])
            nodes = [int(x.split()[0]) for x in short if self.PROGRESS.match(x)]
            self.assertEqual(nodes, sorted(nodes), "\n".join(short))
            self.assertEqual([x for x in short if x.startswith("Status: ")], ["Status: OPTIMAL"])
            if limits:
                break
        self.assertGreater(asked, 0)
        self.assertGreater(limits, 0)

    def test_warnings_stay(self):
        """The model of test_answer_repair_chain (test_regressions.py), whose point misses a row without the repair."""
        model = os.path.join(SOURCE, "tests", "data", "regression", "t0825_chain820.mps")
        logs = [self.log(model, "--threads", "1", "--deterministic", *v, MILP_ANSWER_REPAIR="0")
                for v in ((), ("--verbosity", "2"))]
        short, full = ([x for x in log if re.match("warning|error", x, re.I)] for log in logs)
        self.assertEqual(short, full)
        if platform.machine() in ("arm64", "aarch64"):  # as there: other arithmetic may give another point
            self.assertTrue(short)

    def test_run_py_counts(self):
        """run.py asks for verbosity 2, so its record has every count that it had, with the values of that log."""
        sys.path.insert(0, os.path.join(SOURCE, "benchmarks"))
        try:
            import run as bench
        finally:
            del sys.path[0]
        self.assertEqual(bench.counters_flag(["build/popso"]), ["--verbosity", "2"])
        self.assertEqual(bench.counters_flag(["build/popso", "--verbosity", "3"]), [])
        self.assertEqual(bench.counters_flag(["python3", "benchmarks/tools/highs_cli.py"]), [])
        res = os.path.join(self.tmp.name, "res")
        solver = f'"{pathlib.Path(POPSO).as_posix()}" --deterministic'
        r = subprocess.run([sys.executable, os.path.join(SOURCE, "benchmarks", "run.py"), "--solver", solver,
                            instance("gap_small_1"), "-t", "60", "--threads", "1", "--out-dir", res],
                           capture_output=True, text=True, timeout=240)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        (record,), = [json.loads(read(os.path.join(res, x)))["results"] for x in os.listdir(res) if x.endswith(".json")]
        names = [start + end for start, ends in self.RECORD.items() for end in ends.split()]
        self.assertEqual([x for x in names if x not in record], [])
        log = pathlib.Path(self.tmp.name) / "log"
        log.write_text("\n".join(self.log(instance("gap_small_1"), "--threads", "1", "--deterministic", "--verbosity", "2")))

        def untimed(x):  # without the seconds, also the detectors' (scan_s, action_s)
            return {k: untimed(v) for k, v in x.items() if not k.endswith(("_time", "_s"))} if isinstance(x, dict) else x

        direct = untimed(bench.log_stats(log))
        self.assertEqual({k: v for k, v in untimed(record).items() if k in direct}, direct)


if __name__ == "__main__":
    POPSO, SOURCE = sys.argv[1], sys.argv[2]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # gate_order.py; PYTHONSAFEPATH=1 leaves it out (T-0913)
    import gate_order
    unittest.main(argv=sys.argv[:1], **gate_order.options())
