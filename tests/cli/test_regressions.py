"""Regressions that need switches read once per process: each case runs popso in a process of its own (ctest
"cli_regressions").

usage: python3 test_regressions.py <popso executable> <source dir>
"""
import hashlib
import itertools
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


def with_counters(args):
    """args with --verbosity 2, unless they set one: the default log is a short one without the counters (T-1344), so a
    check there that a line is absent would test nothing."""
    return [*args] if "--verbosity" in args else [*args, "--verbosity", "2"]


def run(model, args, switches):
    """The output of popso on tests/data/regression/<model> with its counters (with_counters), the environment's MILP_*
    left out."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MILP_")}
    env.update(switches)
    r = subprocess.run([POPSO, os.path.join(SOURCE, "tests", "data", "regression", model), "--time-limit", "60",
                        "--mem-limit", "3000", *with_counters(args)], capture_output=True, text=True, timeout=120, env=env)
    return r.stdout


# The defaults before T-0771 of the four switches that it turned on as one group: the controls of their tests run with
# these and, where a test is about one of them, that one set; and without MILP_COL_UNIT (3 since T-0938), as UNSCALED.
TINY_COLUMNS_OFF = {"MILP_CUT_FRAC_SAFE": "0", "MILP_TMIR_DROPVAL": "1", "MILP_LP_COL_SCALE": "0", "MILP_LMIP_EXACT": "0",
                    "MILP_COL_UNIT": "0"}
# The tests of another switch whose models have a tiny column: the column's scaling, in the LP (2 by default since
# T-0771) or in the whole problem (MILP_COL_UNIT, 3 by default since T-0938), answers them right before the tested rule
# has anything to do, so the rule is tested without both.
UNSCALED = {"MILP_LP_COL_SCALE": "0", "MILP_COL_UNIT": "0"}
# The defaults before T-0830, which turned seven presolve switches on (MILP_FIXED_SIDE_EXACT to 2): the control arm of
# the cases written before it, which pin the answer with the switch off. MILP_SINGLETON_OUT, which cures some of them
# too, came on with T-0938.
BEFORE_T0830 = {"MILP_FIXED_SIDE_EXACT": "0", "MILP_DOM_CARRY": "0", "MILP_DOM_CARRY_ROUND": "0",
                "MILP_FORCING_EXACT": "0", "MILP_PARALLEL_EQ": "0", "MILP_FIXED_VALUE_ERR": "0",
                "MILP_COEF_ERR_RANGE": "0", "MILP_SINGLETON_OUT": "0"}


# MILP_ANSWER_EXACT=4's own part of the count line when its class is empty (a regular expression).
ANSWER_EXACT_4_NONE = r", 0 rows and 0 column bounds without a term of 2\^34 missed by more than 1e-6 plus 4 ulp"


def answer(out):
    """(status, objective) in popso's output; the objective is None without one ('Objective: -')."""
    status = re.search(r"^Status: (\S+)", out, re.M)
    objective = re.search(r"^Objective: (\S+)", out, re.M)
    if objective is None or objective.group(1) == "-":
        return status and status.group(1), None
    return status and status.group(1), float(objective.group(1))


def solved_without_presolve(out):
    """Whether the log says that the model was solved again without presolve. (At verbosity 2 the line of MILP_UNBD_ORIG
    has these words too, with a count of 0.)"""
    return re.search(r"(?<!unbounded again )without presolve", out) is not None


def solve(model, args, switches):
    return answer(run(model, args, switches))


def search_answer(out):
    """answer(out) with the status that the search ended with, where the answer check (MILP_ANSWER_EXACT, on by default
    since T-0670) made it NUMERIC: for the tests of the search on models whose points miss a row of huge terms."""
    status, objective = answer(out)
    before = re.search(r"^Exact check of the returned point .*; status (\S+) -> NUMERIC;", out, re.M)
    return before.group(1) if before and status == "NUMERIC" else status, objective


# The LP correctness switches that T-0723 turned on together, at their old values.
OLD_LP = {"MILP_LP_DUAL_FLOOR_REL": "0", "MILP_FIXED_LP_SAFE": "0", "MILP_LP_RATIO_DEGEN": "0",
          "MILP_LP_STEP_FTRAN_SCALE": "0", "MILP_LP_REFUSED_BOUND": "0", "MILP_FIXED_LP_POINT": "0"}

# Models of the private family "prod" (seeds 7299 and 7300; tests/data/regression/t0723_prod<case>.mps) whose root bound is
# false without presolve and without MILP_LP_REFUSED_BOUND, with their optima.
PROD_FALSE_BOUND = (("7299_267", -28.0), ("7299_495", -53.0), ("7299_1163", -30.0), ("7300_2847", -64.0),
                    ("7300_4536", -10.0), ("7300_5813", -19.0))


class Regressions(unittest.TestCase):
    def test_prop_robust_conflict4934(self):
        """T-0459 (tests/test_prop_robust.cpp): -3 with MILP_PROP_ROBUST=0 on arm64, MILP_LMIP=0, in both modes; the
        default since T-0490, so it runs with nothing set."""
        for lmip in ({}, {"MILP_LMIP": "0"}):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "2"):
                    with self.subTest(lmip=lmip, mode=mode, threads=threads):
                        status, objective = solve("t0459_conflict4934.mps", ["--no-presolve", "--threads", threads, *mode],
                                                  dict(lmip))
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, -6.0, places=6)

    def test_tmir_keepfree_conflict1595(self):
        """T-0517 (search fuzz, conflict 5070022 #1595): a tableau c-MIR row that left out a tiny entry of a free
        column cut off the optimum -5.99995872421 (its point: the .sol). With MILP_TMIR_KEEPFREE=0 (the default
        before T-0551), on arm64 with MILP_LMIP=0: OPTIMAL -3.82234568919, in these settings (the fuzz's) and in
        both modes. The default is checked here (no switch set)."""
        for lmip in ({}, {"MILP_LMIP": "0"}):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "2"):
                    with self.subTest(lmip=lmip, mode=mode, threads=threads):
                        status, objective = solve("t0517_conflict1595.mps",
                                                  ["--no-presolve", "--node-limit", "20000", "--threads", threads, *mode],
                                                  {"MILP_FJ_FIRST_RELEASE": "1e5", "MILP_CDS_FIRST": "1e6", **lmip})
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, -5.99995872421, places=6)

    def test_cut_frac_safe_pinned(self):
        """T-0758 (MILP_CUT_FRAC_SAFE, on since T-0771; tests/test_cut_frac.cpp has the mechanism): a c-MIR cut that lost
        the term of a tiny column worth 1 or more. m81 needs MILP_LMIP=0 (read once per process): -19 on arm64 without
        the switch. The other two were wrong at the old defaults. With the switch alone all are right, and the line that
        counts the cuts built again is there; off: no such line. And all are right with nothing set, where the column
        scales and the tableau rule act too (no count asserted: the cuts are others)."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        cases = (("t0758_m81.mps", {"MILP_LMIP": "0"}, -20.0, -19.0), ("t0758_tiny70.mps", {}, -35.5, -35.0),
                 ("t0758_tiny674.mps", {}, -7.5, -6.0))
        for model, env, optimum, lost in cases:
            for mode in (["--verbosity", "2", "--threads", "1"],
                         ["--verbosity", "2", "--threads", "2", "--deterministic"]):
                with self.subTest(model=model, mode=mode):
                    status, objective = solve(model, mode, env)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-5)
                    out = run(model, mode, {**TINY_COLUMNS_OFF, "MILP_CUT_FRAC_SAFE": "1", **env})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-5)
                    if arm64:
                        self.assertRegex(out, r"(?m)^Cuts built again on the safe side of a rounded fraction .*, MIR "
                                              r"[1-9]\d* [1-9]\d* \d+, conflict \d+ \d+ \d+$")
                    out = run(model, mode, {**TINY_COLUMNS_OFF, **OLD_LP, **env})
                    self.assertNotIn("MILP_CUT_FRAC_SAFE", out)
                    if arm64:  # the control, with the LP of before T-0723 (m81 ends NUMERIC with today's)
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, lost, places=6)

    def test_detector_line_of_pack_repair(self):
        """T-0731 (MILP_PACK_REPAIR, 2 by default since T-0802; tests/test_pack_repair.cpp has the heuristic): the line of
        tools/regress_report.md is there whenever the switch is set, also where nothing was done, with counts that hold
        together, and benchmarks/run.py keeps what that report reads. Off: no line. With nothing set the line is there too,
        and the recognisers say nothing in the default log, whether they know the model or not (T-1344). MILP_MERGE_ITEMS=0: it
        knows binpack_tiny_1's equal items (on by default since T-0993) and has its own line. The report is a
        development tool that the public tree leaves out: there the test is skipped (T-0870)."""
        sys.path[:0] = [os.path.join(SOURCE, "benchmarks"), os.path.join(SOURCE, "tools")]
        try:
            try:
                import regress_report
            except ImportError:
                self.skipTest("tools/regress_report.py is not in this tree (a development tool, left out of the "
                              "public one)")
            import run as bench
        finally:
            del sys.path[:2]
        for name, verdict in (("binpack_tiny_1", "accepted"), ("knapsack_tiny_1", "early reject")):
            with self.subTest(model=name):
                model = os.path.abspath(os.path.join(SOURCE, "benchmarks", "instances", name + ".mps"))
                items = {"MILP_MERGE_ITEMS": "0"}
                off = run(model, ["--threads", "1"], {"MILP_PACK_REPAIR": "0", **items})
                self.assertNotIn("MILP_PACK_REPAIR", off)
                self.assertIn("Detector MILP_", off)  # another one's: the log has such lines
                out = run(model, ["--threads", "1"], {"MILP_PACK_REPAIR": "2", **items})
                self.assertEqual(answer(out)[0], "OPTIMAL")
                self.assertEqual(answer(out), answer(off))
                counts = regress_report.detector_lines(out)["MILP_PACK_REPAIR"]
                self.assertEqual(counts["value"], "2")
                self.assertEqual(counts["attempts"], 1)
                self.assertEqual(regress_report.contract(counts), [])
                self.assertEqual(regress_report.classify(counts), verdict)
                unset = run(model, ["--threads", "1"], items)
                self.assertEqual(answer(unset), answer(off))
                every = regress_report.detector_lines(unset)
                self.assertEqual({k: every["MILP_PACK_REPAIR"][k] for k in ("value", "accepted", "work")},
                                 {k: counts[k] for k in ("value", "accepted", "work")})
                self.assertEqual([k for k, c in every.items() if c["accepted"]],
                                 ["MILP_PACK_REPAIR"] if verdict == "accepted" else [])
                short = run(model, ["--threads", "1", "--verbosity", "1"], items)
                self.assertEqual(answer(short), answer(off))
                self.assertNotIn("Detector", short)
                self.assertNotIn("Pack repair", short)
                if verdict != "accepted":
                    loud = run(model, ["--threads", "1"], {})
                    for word in ("Detector", "Pack repair", "Exact cover", "Assignment enumeration", "Soft grid",
                                 "Partition enumeration", "Block coloring", "Cut packing", "Cumulative schedule",
                                 "Paired patterns", "Stage beam", "Schedule rows", "Parity equations"):
                        self.assertIn(word, loud)
                        self.assertNotIn(word, short)
                    every = regress_report.detector_lines(loud)
                    self.assertTrue({"MILP_PACK_REPAIR", "MILP_EXACT_COVER", "MILP_ASSIGN_ENUM", "MILP_PARTITION_MAX",
                                     "MILP_BLOCK_COLOR", "MILP_CUT_PACK", "MILP_CUMULATIVE", "MILP_PAIRED_PATTERNS",
                                     "MILP_STAGE_BEAM", "MILP_PARITY_FIX"} <= set(every), every)
                    self.assertIn("Schedule rows (MILP_SCHED_PRED=2): ", loud)
                for k in ("scan_s", "action_s", "work", "peak_scratch_bytes"):
                    self.assertIsNotNone(counts[k])
                with tempfile.TemporaryDirectory() as tmp:
                    log = pathlib.Path(tmp) / "log"
                    log.write_text(out)
                    kept = bench.log_stats(log)["detectors"]
                    self.assertEqual(kept["MILP_PACK_REPAIR"], counts)
                    self.assertEqual(kept, regress_report.detector_lines(out))

    def test_root_rens_beside_tree(self):
        """T-0921 (MILP_ROOT_RENS_ASYNC, off): the root RENS left running once it is the last root heuristic. On the
        first four models the tree starts beside it, on the last three the solve ends (or the root restarts) without a
        tree and waits for it. The optima are HiGHS 1.15's. Whether RENS outlasts the other heuristics is up to the
        clock, so one run may not leave it, but some run of the 42 does; each RENS left is ended and reported once. The
        switch does nothing with one thread, in deterministic mode or when it is off (there with MILP_ROOT_TREE_EARLY=0,
        whose default leaves the last heuristic beside the tree too)."""
        left = r"(?m)^\s*root RENS goes on beside the tree \("
        ended = r"(?m)^\s*root RENS beside the tree: (?:improved|found|failed),"
        releases = 0
        for model, optimum in (("intclose3.mps", -1550.807143), ("t0159_near_integral8318.mps", -139.5964772),
                               ("t0164_near_integral2327.mps", -61.20511961),
                               ("t0366_sparsify11559_presolved.mps", -36.75), ("t0161_implint5104.mps", 10.0),
                               ("t0446_sparsify505.mps", -13.59374999), ("t0570_structured5370.mps", 6.0)):
            for threads, seed in itertools.product(("2", "4"), ("1", "2", "3")):
                with self.subTest(model=model, threads=threads, seed=seed):
                    out = run(model, ["--verbosity", "2", "--threads", threads, "--seed", seed],
                              {"MILP_ROOT_RENS_ASYNC": "1"})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-6 * max(1.0, abs(optimum)))
                    self.assertEqual(len(re.findall(ended, out)), len(re.findall(left, out)))
                    releases += len(re.findall(left, out))
            for mode, switches in ((["--threads", "1"], {"MILP_ROOT_RENS_ASYNC": "1"}),
                                   (["--threads", "4", "--deterministic"], {"MILP_ROOT_RENS_ASYNC": "1"}),
                                   (["--threads", "4"], {"MILP_ROOT_TREE_EARLY": "0"})):
                with self.subTest(model=model, mode=mode, switches=switches):
                    out = run(model, ["--verbosity", "2", *mode], switches)
                    self.assertEqual(answer(out)[0], "OPTIMAL")
                    self.assertNotIn("beside the tree", out)
        self.assertGreater(releases, 0)

    def test_root_tree_early(self):
        """T-1249 (MILP_ROOT_TREE_EARLY, 2 by default since T-1255; tests/test_tree_early.cpp has each end of the search):
        the root that goes on without its last heuristic, with 1 and with nothing set, on test_root_rens_beside_tree's
        models: the optima, and each task the root left is reported once. How often the root goes on is up to the clock:
        on a loaded machine the last task can end before the root's thread wakes up, in all of the runs (T-1376). So that
        the root goes on by default is asserted on the runs with MILP_DEBUG_TREE_EARLY_HOLD, which keeps the last task
        there for 5 s more or until the search ends; MILP_RESTART_MIN rules out a root restart, for which the root would
        wait. The same runs with MILP_ROOT_TREE_EARLY=0 leave nothing beside the tree."""
        left = r"(?m)^\s*root early tree: the root goes on beside the last heuristic, "
        ended = r"(?m)^\s*root \S.* beside the tree: (?:improved|found|failed|stopped|left out), ended at "
        held = {"MILP_DEBUG_TREE_EARLY_HOLD": "5", "MILP_RESTART_MIN": "1000"}
        off = {**held, "MILP_ROOT_TREE_EARLY": "0"}
        releases = 0
        for model, optimum in (("intclose3.mps", -1550.807143), ("t0159_near_integral8318.mps", -139.5964772),
                               ("t0164_near_integral2327.mps", -61.20511961),
                               ("t0366_sparsify11559_presolved.mps", -36.75), ("t0161_implint5104.mps", 10.0),
                               ("t0446_sparsify505.mps", -13.59374999), ("t0570_structured5370.mps", 6.0)):
            for threads, switches in (("2", {"MILP_ROOT_TREE_EARLY": "1"}), ("4", {}), ("4", held), ("4", off)):
                with self.subTest(model=model, threads=threads, switches=switches):
                    out = run(model, ["--verbosity", "2", "--threads", threads], switches)
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-6 * max(1.0, abs(optimum)))
                    self.assertEqual(len(re.findall(ended, out)), len(re.findall(left, out)))
                    if switches is held:
                        releases += len(re.findall(left, out))
                    elif switches is off:
                        self.assertNotIn("root early tree", out)
                        self.assertNotIn("beside the tree", out)
        self.assertGreater(releases, 0)

    def test_tmir_dropval_case13644(self):
        """T-0763 (T-0758's generator, seed 7633): a column in units of 2^-56 without an upper bound, whose tiny entry the
        tableau c-MIR's base row left out, and the cut removed the optimum -21. With MILP_CUT_FRAC_SAFE=1, so that the
        fraction's fault has no part in it: right with MILP_TMIR_DROPVAL=2, OPTIMAL -19 with 1 (the control, arm64). And
        right with nothing set (T-0771), at 1 and 4 threads."""
        for mode in (["--threads", "1"], ["--threads", "1", "--deterministic"]):
            with self.subTest(mode=mode):
                frac = {**TINY_COLUMNS_OFF, "MILP_CUT_FRAC_SAFE": "1"}
                for args, env in ((mode, {}), (["--threads", "4", *mode[2:]], {}), (mode, {**frac, "MILP_TMIR_DROPVAL": "2"})):
                    status, objective = solve("t0763_case13644.mps", args, env)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, -21.0, delta=1e-5)
                if platform.machine() in ("arm64", "aarch64"):
                    status, objective = solve("t0763_case13644.mps", mode, frac)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, -19.0, places=6)

    def test_tmir_dropval_count_line(self):
        """T-0763 (MILP_TMIR_DROPVAL=2, the default since T-0771; tests/test_cut_frac.cpp has the mechanism, the counter where the cut is
        made and the cuts that removed integer points): the line that counts the tableau rows the value changes is there
        where it acts, and not at 1; the answers are right with both. The line is asserted in deterministic
        mode only (T-0842): in the default mode the helper thread's incumbent may come during or after the root's cut
        loop, and then root RENS can solve conflict6411 before any tableau row with a tiny entry is read. Its rows are
        those of the solve again without presolve, which MILP_INC_ORIG=1 (the default since T-1092) spares: 0 here."""
        line = (r"(?m)^Tableau rows that keep a tiny entry without a bound on its side .*: [1-9]\d*, \d+ of them with a "
                r"cut; on a column, not a logical: [1-9]\d*, \d+ with a cut$")
        for model, optimum, mode in (("t0734_presolved_bound.mps", 0.15, ["--deterministic"]),
                                     ("t0554_conflict6411.mps", -6.0, []),
                                     ("t0149_conflict1110003_9530.mps", -20.0, []),
                                     ("t0763_case149.mps", 0.0, [])):
            for value in (None, "1"):
                with self.subTest(model=model, value=value):
                    out = run(model, ["--verbosity", "2", "--threads", "1", *mode],
                              {"MILP_INC_ORIG": "0", **({"MILP_TMIR_DROPVAL": value} if value else {})})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-5)
                    if value == "1":
                        self.assertNotIn("MILP_TMIR_DROPVAL", out)
                    elif mode:
                        self.assertRegex(out, line)

    def test_mir_beta_exact_par4571(self):
        """T-0900 (MILP_MIR_BETA_EXACT, off; tests/test_mir_beta_exact.cpp has the cut): par 7650013 #4571 with
        MILP_FIXED_SIDE_EXACT=0 and without the helper thread. transform's b rounds the fixed columns' terms of 4.2e11 to
        -32 2^-16 for -30 2^-16, f0 0.8 for 0, and the node c-MIR x2 + x3 >= 3 cuts off the only feasible point (0, 2):
        INFEASIBLE (the control, arm64). With the switch the side is relaxed by one delta, the cut is not made, and the
        answer is -6 (NUMERIC: the answer check's, on rows of 4.2e11). Without the switch no count line."""
        line = (r"(?m)^c-MIR cuts checked against their exact beta \(MILP_MIR_BETA_EXACT; every search of the solve, "
                r"sub-MIPs included\): [1-9]\d*, side relaxed [1-9]\d* \(\d+ of them made\), dropped \d+$")
        for mode in ([], ["--deterministic"], ["--no-presolve"]):
            for value in ("1", None):
                with self.subTest(mode=mode, value=value):
                    switches = {"MILP_FIXED_SIDE_EXACT": "0", "MILP_NO_FJ": "1"}
                    if value:
                        switches["MILP_MIR_BETA_EXACT"] = value
                    out = run("t0900_par4571.mps", ["--threads", "1", *mode], switches)
                    status, objective = answer(out)
                    if value is None:
                        self.assertNotIn("MILP_MIR_BETA_EXACT", out)
                        if platform.machine() in ("arm64", "aarch64"):
                            self.assertEqual(status, "INFEASIBLE")
                        continue
                    self.assertRegex(out, line)
                    self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                    self.assertAlmostEqual(objective, -6.0, delta=1e-6)

    def test_cancel_agg_row_sum(self):
        """T-0978 (MILP_CANCEL_AGG, on by default since T-0993; tests/test_cancel_agg.cpp has the rows and the cuts):
        pg5_34's structure, 14 items with a least and a largest load over 4 capacities. The sum of all rows is a knapsack
        over the binaries, and its covers are made (at least one cut, one set of 18 rows, 56 columns cancelled). The
        optimum, by enumeration of the binaries, is -589 with the switch and at 0; at 0 no count line. All data are
        integers, so every choice of binaries has an integer optimum and a wrong one is -588 or more; the answer may
        miss -589 by what the rows' 1e-6 allows (-589.0000014 on x86-64 without presolve)."""
        line = (r"(?m)^Row sums without their continuous columns \(MILP_CANCEL_AGG; every cut loop of the solve, "
                r"sub-MIPs included\): [1-9]\d* of [1-9]\d* problems with one, [1-9]\d* row sets, [1-9]\d* source rows "
                r"from [1-9]\d* rows, [1-9]\d* columns cancelled; [1-9]\d* cuts, \d+ in the last LPs; work [1-9]\d* to "
                r"detect, [1-9]\d* to separate, stopped \d+$")
        for mode in ([], ["--deterministic"], ["--no-presolve"]):
            for value in (None, "0"):
                with self.subTest(mode=mode, value=value):
                    switches = {"MILP_CANCEL_AGG": value} if value else {}
                    out = run("t0978_row_sum.mps", ["--threads", "1", *mode], switches)
                    if value is None:
                        self.assertRegex(out, line)
                    else:
                        self.assertNotIn("MILP_CANCEL_AGG", out)
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, -589.0, delta=1e-6 * 589)

    def test_mir_beta_exact_tmir_par10358(self):
        """T-0900, the tableau part (MILP_MIR_BETA_EXACT with MILP_TMIR_EXACT; tests/test_mir_beta_exact.cpp has the
        cut): the adversary's par 9001 #10358 in its bare mode. A tableau row holds the fixed X4 (196.33) at an entry of
        -1.09e9 whose exact sum is 6.06e-8 away; round_cut took the entry as exact, and with the aggregation cover alone
        (e977e5c9) a node tmir cut lost the optimum by 1.2e-5: INFEASIBLE in every run. With the entries' rounding in
        beta the cut is relaxed (E 3.6e-5 for 1.2e-5) and the answer is -4. Without the switch no count line. The cut
        needs MILP_FIXED_SIDE_EXACT=0: as shipped (=2 since T-0830) X4 is folded into the row's side exactly and the
        model closes at the root, at -4 with and without the switch."""
        line = (r"(?m)^tmir cuts checked with their entries' rounding \(MILP_MIR_BETA_EXACT with MILP_TMIR_EXACT\): "
                r"[1-9]\d*, relaxed for it [1-9]\d* \(\d+ of them made\), not covered \d+$")
        bare = {k: "1" for k in ("MILP_NO_DIVE", "MILP_NO_FP", "MILP_NO_SUBMIP", "MILP_NO_FJ", "MILP_NO_ROOT_LNS",
                                 "MILP_NO_LOCALSEARCH")}
        for mode in (["--no-presolve"], ["--no-presolve", "--deterministic"]):
            for value in ("1", None):
                for folded in (False, True):
                    with self.subTest(mode=mode, value=value, folded=folded):
                        switches = dict(bare)
                        if value:
                            switches["MILP_MIR_BETA_EXACT"] = value
                        if not folded:
                            switches["MILP_FIXED_SIDE_EXACT"] = "0"
                        out = run("t0900_par10358.mps", ["--threads", "1", *mode], switches)
                        if value is None:
                            self.assertNotIn("MILP_MIR_BETA_EXACT", out)
                            if not folded:
                                continue
                        elif not folded:
                            self.assertRegex(out, line)
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, -4.0, delta=1e-6)

    def test_farkas_recheck_learns_nothing(self):
        """T-0495 (#4189 of tests/test_farkas_strict.cpp, perturbed): a strong-branching child's ray that only the
        error-free recheck accepts. Plain arithmetic made of it 0.617 y4 - 9.5e-7 s9 - 7.6e-6 p12 <= -189.68989,
        which points of the LP relaxation exceed by 0.0047. The ray closes the child, and nothing is learned. Only the
        arm64 search has such a ray in that model; t0495_recheck_child.mps has one on every platform (the LP of
        farkas_recheck_charged_lp with 1 + d replaced by d + B, B binary at cost -10: the child B = 1 is infeasible,
        and B = 0 has -5 + d + 5e = -4.999991999). MILP_LP_SAFE_EXACT=0: else the check accepts it before the
        recheck (the next test)."""
        for model, optimum, reached in (("t0495_near_parallel4189_perturbed.mps", -17.2562254, False),
                                        ("t0495_recheck_child.mps", -4.999991999, True)):
            for seed in ("0", "1", "2"):
                with self.subTest(model=model, seed=seed):
                    out = run(model, ["--no-presolve", "--threads", "1", "--deterministic", "--seed", seed],
                              {"MILP_FARKAS_STRICT": "1", "MILP_FARKAS_RECHECK": "1", "MILP_SB_CONFLICT": "1",
                               "MILP_LP_SAFE_EXACT": "0"})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-4 if model.startswith("t0495_near") else 1e-7)
                    m = re.search(r"^Farkas rays checked error-free .*, (\d+) proofs beyond the primal tolerance, "
                                  r"\d+ only within it; (\d+) not learned from", out, re.M)
                    if reached:
                        self.assertIsNotNone(m, "the recheck accepted no ray: the case is not reached")
                    if m and int(m.group(1)) > 0:
                        self.assertGreater(int(m.group(2)), 0)
                    if reached:
                        self.assertGreater(int(m.group(1)), 0)

    def test_safe_exact_learns_nothing(self):
        """The same models with MILP_LP_SAFE_EXACT=1 (T-0212; the default from T-0507 to T-0526, which made it
        2: the safe bound alone), whose Farkas check accepts such a ray at once. The near-parallel model keeps
        MILP_PROP_ROBUST=0 (the default before T-0490), the search this test was written on: with it on, in these
        settings (no presolve, MILP_SB_CONFLICT=1), the search finds no solution in 60 s on seeds 0-2 (arm64). At
        default settings both values end alike: without presolve neither finds a solution in 60 s, with it both
        give the optimum (1 thread, deterministic). The near-parallel model's point misses r2 by 2.3e-6 (a term of
        5.9e13), so since T-0670 the answer check makes the search's OPTIMAL a NUMERIC."""
        for model, optimum, reached, more in (
                ("t0495_near_parallel4189_perturbed.mps", -17.2562254, False, {"MILP_PROP_ROBUST": "0"}),
                ("t0495_recheck_child.mps", -4.999991999, True, {})):
            for seed in ("0", "1", "2"):
                with self.subTest(model=model, seed=seed):
                    out = run(model, ["--no-presolve", "--threads", "1", "--deterministic", "--seed", seed],
                              {"MILP_FARKAS_STRICT": "1", "MILP_LP_SAFE_EXACT": "1", "MILP_SB_CONFLICT": "1", **more})
                    status, objective = search_answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-4 if model.startswith("t0495_near") else 1e-7)
                    m = re.search(r"^Farkas rays that only the error-free check accepts .*: (\d+) not learned from",
                                  out, re.M)
                    if reached:
                        self.assertIsNotNone(m, "no ray that only the error-free check accepts: not reached")

    def test_sparsify_parallel_lift_round(self):
        """T-0540 (MILP_SPARSIFY_PARALLEL, the default since T-0552; T-0539): probing's lift makes a row parallel to
        an equation up to 1e-10, and sparsify's combination of the two kept only their round-off. In scaled_lift_round
        4270009 #9856 that is 7.38e-11 x >= 2.98e-8, which the LP's row scaling reads as x >= 403.6: root strong
        branching closes the child that holds the optimum. #7305 (4350003) and t0362's #6683 combine near-parallel
        rows too. The default mode is right when the helper thread's local MIP finds the optimum first; MILP_LMIP=0
        leaves the search's own answer, which with the switch off (=0) and MILP_FARKAS_TOL_MODEL=0 is 0.7431393074 /
        10.31787205 / 58.74537853 (arm64 in both modes at 1 and 4 threads; x86-64 not pinned). With the switch off and
        MILP_FARKAS_TOL_MODEL at its default (2, T-0566) the search keeps open the LPs that the round-off row closed
        (their points are within the model's tolerance of it) and finds the optima as well (pinned on arm64). With
        nothing set and with =1: the optima, and the line that counts the combinations not made. #6683 has a tiny column
        too, and the LP's scaling of it alone (MILP_LP_COL_SCALE, the default since T-0771) finds the optimum: both old
        answers are pinned without it."""
        cases = (("t0522_lift_round9856.mps", -8.071701489, 0.7431393074),
                 ("t0540_lift_round7305.mps", 6.362322925, 10.31787205),
                 ("t0362_lift_round6683.mps", 33.91797402, 58.74537853))
        arm64 = platform.machine() in ("arm64", "aarch64")
        for model, optimum, wrong in cases:
            for on in (None, "1", "0", "0, model 0"):
                switches = {"MILP_LMIP": "0"} | ({} if on is None else {"MILP_SPARSIFY_PARALLEL": on[0]})
                if on == "0, model 0":
                    switches |= {"MILP_FARKAS_TOL_MODEL": "0", **UNSCALED}
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(model=model, switch=on, mode=mode, threads=threads):
                            out = run(model, ["--gap", "0", "--abs-gap", "1e-9", "--verbosity", "2", "--threads",
                                              threads, *mode], switches)
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            if on in (None, "1"):
                                self.assertAlmostEqual(objective, optimum, delta=1e-6 * max(1.0, abs(optimum)))
                                self.assertRegex(out, r"(?m)^Presolve sparsify: [1-9]\d* combinations not made, the "
                                                      r"new row only round-off")
                            else:
                                self.assertNotIn("MILP_SPARSIFY_PARALLEL", out)
                                if arm64:
                                    expected = optimum if on == "0" else wrong
                                    self.assertAlmostEqual(objective, expected, delta=1e-6 * max(1.0, abs(expected)))
        switches = {"MILP_LMIP": "0", "MILP_SPARSIFY_PARALLEL": "0", "MILP_FARKAS_TOL_MODEL": "0"}
        for threads in ("1", "4"):  # the scaling alone
            status, objective = solve(cases[2][0], ["--gap", "0", "--abs-gap", "1e-9", "--threads", threads,
                                                    "--deterministic"], switches)
            self.assertEqual(status, "OPTIMAL")
            self.assertAlmostEqual(objective, cases[2][1], delta=1e-6 * cases[2][1])

    def test_farkas_tol_verify_conflict8193_6411(self):
        """T-0554 (MILP_FARKAS_TOL_VERIFY, off; T-0553): search fuzz conflict 4900005 #8193 and 4900006 #6411 (the
        planted points: the .sol files). Root strong branching's up child of y0 ends Infeasible on a ray whose margin
        is within the primal tolerance; MILP_FARKAS_TOL=2's re-solve on the widened LP ends Infeasible after 0 pivots
        on rays that do not verify (a free column's entry of 1.1e-15 is under the dual ratio test's floor), and the
        child, which holds the optimum within the tolerance, was closed. MILP_LMIP=0 leaves the search's own answer,
        which without the switch is -4 for -9 and -2 for -6 (arm64 and x86-64 alike, in both modes at 1 and 4
        threads; pinned on arm64 in deterministic mode). With the switch: the optima in every mode, and refused
        re-solves in deterministic mode. Only there: at 4 threads in default mode the root can find the optimum before
        the search reaches the child (#6411 on the Linux check of 7174e4a4: -6 at the root, 0 refused). All of that
        UNSCALED: the defaults since T-0771 and T-0938 scale the free column, and the child's LP is solved right:
        the optima in every mode without the switch."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for model, optimum, wrong in (("t0554_conflict8193.mps", -9.0, -4.0), ("t0554_conflict6411.mps", -6.0, -2.0)):
            for on in ("1", "0"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(model=model, switch=on, mode=mode, threads=threads):
                            out = run(model, ["--no-presolve", "--threads", threads, *mode],
                                      {"MILP_LMIP": "0", "MILP_FARKAS_TOL_VERIFY": on, **UNSCALED})
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            if on == "1":
                                self.assertAlmostEqual(objective, optimum, delta=1e-6)
                                if mode:
                                    self.assertRegex(out, r"(?m)^Farkas within tolerance: .* pivots, [1-9]\d* refused "
                                                          r"\(the widened LP's ray does not verify\)")
                            else:
                                self.assertNotIn("refused (the widened LP's ray", out)
                                if arm64 and mode:
                                    self.assertAlmostEqual(objective, wrong, delta=1e-6)
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    with self.subTest(model=model, switch="scaled", mode=mode, threads=threads):
                        status, objective = solve(model, ["--no-presolve", "--threads", threads, *mode], {"MILP_LMIP": "0"})
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, optimum, delta=1e-6)

    def test_farkas_free_tol_conflict5626(self):
        """T-0555 (MILP_FARKAS_FREE_TOL, on since T-0938; T-0553): search fuzz conflict 4900006 #5626 (its point: the .sol
        file; it misses kn0 by 3.85e-10 at f = -6.938e7, f free, kn0's entry in f -5.547e-18). Root strong branching's
        up child of y0 ends Infeasible on a ray of margin 2.462e-6 that took f at the implied side kn0's exact side
        gives (or, without MILP_LP_IMPLIED_RANGE, dropped r_f = -3.549e-14 as under the absolute floor although its
        error bound is 3e-29). The child holds the optimum within the tolerance. MILP_LMIP=0 leaves the search's own
        answer, -7.803835716 for -11.000000483 with MILP_FARKAS_TOL_VERIFY=1 alone (since v0.7.1 at least; pinned on
        arm64 in deterministic mode). With both switches the side is widened by kn0's tolerance, the ray falls within
        MILP_FARKAS_TOL's budget and its re-solve's ray does not verify: the optimum in every mode, and the line that
        counts such rays. All of that UNSCALED: the defaults since T-0771 and T-0938 scale f, and the optimum comes
        out in every mode with nothing else set, and so with MILP_FARKAS_FREE_TOL=0."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for on in ("1", "0"):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    with self.subTest(switch=on, mode=mode, threads=threads):
                        out = run("t0555_conflict5626.mps", ["--no-presolve", "--threads", threads, *mode],
                                  {"MILP_LMIP": "0", "MILP_FARKAS_TOL_VERIFY": "1", "MILP_FARKAS_FREE_TOL": on, **UNSCALED})
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        if on == "1":
                            self.assertAlmostEqual(objective, -11.000000483, delta=1e-6)
                            if mode:
                                self.assertRegex(out, r"(?m)^Farkas rays at free columns \(MILP_FARKAS_FREE_TOL\): "
                                                      r"\d+ rays refused that the old rules prove, [1-9]\d* within")
                                self.assertRegex(out, r"(?m)^Farkas free-column rules over the whole solve "
                                                      r"\(MILP_FARKAS_FREE_TOL; .*\): [1-9]\d* LP spans took")
                        else:
                            self.assertNotIn("MILP_FARKAS_FREE_TOL", out)
                            if arm64 and mode:
                                self.assertAlmostEqual(objective, -7.803835716, delta=1e-6)
        for off in ({}, {"MILP_FARKAS_FREE_TOL": "0"}):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    with self.subTest(switch="scaled", off=off, mode=mode, threads=threads):
                        status, objective = solve("t0555_conflict5626.mps", ["--no-presolve", "--threads", threads, *mode],
                                                  {"MILP_LMIP": "0", **off})
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, -11.000000483, delta=1e-6)

    def test_farkas_free_tol_tiny_lps(self):
        """T-0701 (MILP_FARKAS_FREE_TOL, on by default since T-0938; T-0694's mechanism M6): five LPs of at most six
        columns, each with a feasible point by exact arithmetic (2715 and 7707 have an optimum, 6479, 15274 and 15671 are
        unbounded), that are answered INFEASIBLE with the switch at 0: the ray's reduced cost at a free column is certain
        but below an absolute 1e-13, and the proof drops the column. Their solutions need values of 2^46 or more, or the
        rows' ranges are 2^47 and more. With the switch no ray is accepted and the answer is NUMERIC: no claim, and not
        yet the right answer. A change that answers them right is welcome to change the expected status; INFEASIBLE is
        wrong in any case. The wrong answer is pinned on arm64 in deterministic mode with the switch at 0: of all five
        without the scaling of tiny columns, and of 15274 and 15671 with it. The scaling makes 6479 UNBOUNDED (the LP's,
        MILP_LP_COL_SCALE, the default since T-0771) and 2715 OPTIMAL (the problem's, MILP_COL_UNIT, 3 by default since
        T-0938), both right, and 7707 NUMERIC, with the switch and without it."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        off = {"MILP_FARKAS_FREE_TOL": "0"}
        scaled = {"2715": ("OPTIMAL", 6.917522430571276e19), "6479": ("UNBOUNDED", None)}
        for case in ("2715", "6479", "7707", "15274", "15671"):
            model = f"t0701_ratio{case}.mps"
            for args in ([], ["--no-presolve"]):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(case=case, args=args, mode=mode, threads=threads, switch="default"):
                            self.assertEqual(solve(model, ["--threads", threads, *args, *mode], UNSCALED)[0], "NUMERIC")
                            status, objective = solve(model, ["--threads", threads, *args, *mode], {})
                            expected, optimum = scaled.get(case, ("NUMERIC", None))
                            self.assertEqual(status, expected)
                            if optimum is not None:
                                self.assertAlmostEqual(objective, optimum, delta=1e-6 * optimum)
                if arm64:  # the wrong answer, and what the scaling makes of it
                    with self.subTest(case=case, args=args, switch="0"):
                        det = ["--threads", "1", "--deterministic", *args]
                        self.assertEqual(solve(model, det, {**off, **UNSCALED})[0], "INFEASIBLE")
                        self.assertEqual(solve(model, det, off)[0],
                                         {"2715": "OPTIMAL", "6479": "UNBOUNDED", "7707": "NUMERIC"}.get(case, "INFEASIBLE"))

    def test_farkas_free_tol_chains(self):
        """T-0849 (MILP_FARKAS_FREE_TOL, on by default since T-0938; found by T-0848): four product chains (variants of
        prod 7300 #5813) without presolve. The LP of the node that holds the optimum is called infeasible on a ray whose
        only negative reduced cost is at a chain column without an upper bound: -2^-44 or -2^-45, exact, but under the
        absolute 1e-13. The ray's check charges the column at its current value (4e13 to 4e14), and the optimum lies
        further out. So the LP switches set here (T-0723's group as T-0849 had it) answer OPTIMAL -17, -56, -38 and -42
        with MILP_FARKAS_FREE_TOL=0. With the switch the ray is refused, the line counts it, and the answer is right or
        NUMERIC, with the group as set here and with nothing set. Deterministic runs only: in ordinary ones at 4 threads
        3_618 ends at -17 in about 1 of 100 by another way, a leaf closed on an unproven repair LP (T-0848)."""
        group = {"MILP_LP_RATIO_DEGEN": "2", "MILP_LP_DUAL_FLOOR_REL": "1", "MILP_FIXED_LP_SAFE": "1",
                 "MILP_LP_STEP_FTRAN_SCALE": "1", "MILP_LP_REFUSED_BOUND": "2"}
        for case, optimum in (("3_618", -19.0), ("3_2662", -60.0), ("3_4362", -40.0), ("4_3264", -44.0)):
            for switches in (group, {}):
                for threads in ("1", "4"):
                    with self.subTest(case=case, switches=switches, threads=threads):
                        out = run(f"t0849_chain{case}.mps", ["--no-presolve", "--deterministic", "--threads", threads],
                                  switches)
                        status, objective = answer(out)
                        self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                        if status == "OPTIMAL":
                            self.assertAlmostEqual(objective, optimum, delta=1e-4)
                        if switches and threads == "1":  # at 4 the search may take a path without such a ray
                            self.assertRegex(out, r"(?m)^Farkas rays at free columns \(MILP_FARKAS_FREE_TOL\): "
                                                  r"[1-9]\d* rays refused that the old rules prove")

    def test_lp_dual_floor_ratio_cases(self):
        """T-0697 (MILP_LP_DUAL_FLOOR_REL, on by default since T-0723; T-0694's mechanism M1): LPs of T-0693's family
        "ratio" whose optimum was lost because a reduced cost below about 1e-13 counts as noise whatever the column's
        range: T-0694's three and the five smallest of the 29 cured at default settings (T-0717). The floor is the error
        measured at the basis: right with nothing set, at 1 and 4 threads and in deterministic mode, and the line that
        counts what only the new floor let in. At 0: no such line."""
        cases = (("t0697_case154.mps", -0.0005111694267774941), ("t0697_case314.mps", -7.000011424232752),
                 ("t0697_case10516.mps", -14.250000000098225), ("t0717_ratio2675.mps", -8.500022888183594),
                 ("t0717_ratio9597.mps", -87.0003662109375), ("t0717_ratio13879.mps", -46.25054931640625),
                 ("t0717_ratio14039.mps", -177.759765625), ("t0717_ratio11359.mps", -140.005859375))
        for model, optimum in cases:
            for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                with self.subTest(model=model, mode=mode):
                    out = run(model, mode, {})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-6)
                    self.assertRegex(out, r"(?m)^LP noise floor of the reduced costs \(MILP_LP_DUAL_FLOOR_REL\): only "
                                          r"under it \d+ columns entered in a range repair, \d+ let into the ratio steps")
                    self.assertNotIn("MILP_LP_DUAL_FLOOR_REL", run(model, mode, {"MILP_LP_DUAL_FLOOR_REL": "0"}))

    def test_lp_correctness_switches_off(self):
        """T-0723: the six LP correctness switches set back to 0 give the old program: none of their lines. With nothing
        set the lines of MILP_FIXED_LP_SAFE and MILP_FIXED_LP_POINT are there in every solve with a search."""
        for model in ("t0699_le3_m24.mps", "t0717_ratio2675.mps", "t0723_ratio1_19916.mps", "t0752_ratio1_19112.mps"):
            with self.subTest(model=model):
                out = run(model, ["--threads", "1", "--deterministic", "--no-presolve"], OLD_LP)
                for switch in OLD_LP:
                    self.assertNotIn(switch, out)
                out = run(model, ["--threads", "1", "--deterministic", "--no-presolve"], {})
                self.assertIn("(MILP_FIXED_LP_SAFE; every search of the solve", out)
                self.assertIn("closed only by MILP_FIXED_LP_POINT (every search of the solve", out)
                self.assertIn("(MILP_FIXED_LP_SAFE=2; every search of the solve", out)

    def test_lp_dual_floor_needs_fixed_lp_safe(self):
        """T-0723 (found by T-0743): an LP of two rows of the private family "ratio" (seed 1, #19916), optimum
        -67.20002136352704 (exact), that MILP_LP_DUAL_FLOOR_REL alone turns from NUMERIC into OPTIMAL -1.28e-09: why the
        switches are on by default together. With nothing set the safe bound holds the claim back: NUMERIC, or right."""
        model, optimum = "t0723_ratio1_19916.mps", -67.20002136352704
        for presolve in ([], ["--no-presolve"]):
            for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                with self.subTest(presolve=presolve, mode=mode):
                    out = run(model, presolve + mode, {})
                    status, objective = answer(out)
                    self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                    if status == "OPTIMAL":
                        self.assertAlmostEqual(objective, optimum, delta=1e-4)
                    bound = float(re.search(r"(?m)^Bound: (\S+)", out).group(1))
                    self.assertLessEqual(bound, optimum + 1e-4)

    def test_fixed_lp_safe_two_close_rows(self):
        """T-0845 (found by T-0840: the private family "copy", seed 4, #1099): an LP whose optimal basis holds two rows that
        are multiples of each other up to 5e-13. The basis is right, the values computed through it are not: one step of
        refinement takes 4.46e7 of error out of the objective and leaves 1377. The point is feasible, so MILP_ANSWER_EXACT
        has nothing to refuse; OPTIMAL -125784786.1 since v0.17.2. With nothing set the safe bound does not confirm the
        claim (MILP_FIXED_LP_SAFE): NUMERIC, or right."""
        model, optimum = "t0845_copy4_1099.mps", -125786163.52201258
        for presolve in ([], ["--no-presolve"]):
            for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                with self.subTest(presolve=presolve, mode=mode):
                    status, objective = solve(model, presolve + mode, {})
                    self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                    if status == "OPTIMAL":
                        self.assertAlmostEqual(objective, optimum, delta=126.0)  # 1e-6 relative, the judge's rule

    def test_lp_switches_false_root_bound(self):
        """T-0723's review: six models of the private family "prod" (seeds 7299 and 7300) whose root bound without presolve
        is false (T-0806's fault). Four of the switches on turn them from NUMERIC into a wrong OPTIMAL (-20.0024 for -28),
        which is why MILP_LP_REFUSED_BOUND went on with them: with nothing set the answer is right or NUMERIC. At one
        thread and in deterministic mode; ordinary runs of 7300 #5813 at 4 threads: test_fixed_lp_safe_point_prod5813."""
        for case, optimum in PROD_FALSE_BOUND:
            for presolve in ([], ["--no-presolve"]):
                for mode in (["--threads", "1"], ["--threads", "1", "--deterministic"],
                             ["--threads", "4", "--deterministic"]):
                    with self.subTest(case=case, presolve=presolve, mode=mode):
                        status, objective = solve(f"t0723_prod{case}.mps", presolve + mode, {})
                        self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                        if status == "OPTIMAL":
                            self.assertAlmostEqual(objective, optimum, delta=1e-4)

    def test_lp_switches_are_one_group(self):
        """T-0723: the LP correctness switches are on by default together, and setting some of them back is no cure. On
        the prod models without presolve (the test above) MILP_LP_REFUSED_BOUND at 0 beside the others is wrong, and so is
        7299 #495 (-41.0045 for -53) with MILP_LP_REFUSED_BOUND=2 and the others at 0. All six at 0 give the old program:
        NUMERIC on arm64. With x86-64's rounding (no fused multiply-add) it answers three of them wrong, OPTIMAL -41.0004,
        -36.0018 and -4.00004 for 7299 #495, 7300 #2847 and #4536: the fault the group cures, there already. If one of the
        partial settings below is right one day, the LP was repaired another way; what must hold is that the defaults are
        the whole group (the lines of the log) and that no claim of theirs is wrong."""
        mode = ["--no-presolve", "--threads", "1", "--deterministic"]
        optima = dict(PROD_FALSE_BOUND)
        wrong = {"without": 0, "alone": 0}
        old = []
        for case, optimum in PROD_FALSE_BOUND:
            with self.subTest(case=case):
                old.append(solve(f"t0723_prod{case}.mps", mode, OLD_LP)[0])
                status, objective = solve(f"t0723_prod{case}.mps", mode, {"MILP_LP_REFUSED_BOUND": "0"})
                wrong["without"] += status == "OPTIMAL" and abs(objective - optimum) > 1e-4
        status, objective = solve("t0723_prod7299_495.mps", mode, {**OLD_LP, "MILP_LP_REFUSED_BOUND": "2"})
        wrong["alone"] = status == "OPTIMAL" and abs(objective - optima["7299_495"]) > 1e-4
        if platform.machine() == "arm64":  # the paths are the LP's, and x86-64 rounds otherwise
            self.assertEqual(old, ["NUMERIC"] * len(PROD_FALSE_BOUND))
            self.assertGreater(wrong["without"], 0)
            self.assertTrue(wrong["alone"])
        out = run("t0723_prod7299_495.mps", mode, {})
        for line in (r"^LP nominal ratio steps \(MILP_LP_RATIO_DEGEN; ", r"\(MILP_FIXED_LP_SAFE; every search of",
                     r"closed only by MILP_FIXED_LP_POINT \(every search of", r"^LPs without a bound \(MILP_LP_REFUSED_BOUND; "):
            self.assertRegex(out, "(?m)" + line)

    def test_lp_ratio_degen_cases(self):
        """T-0699 (MILP_LP_RATIO_DEGEN, =2 by default since T-0723; T-0694's mechanism M4): LPs of the private family
        "ratio" whose loss lay behind a degenerate pivot (right from =1) or two pivots away (right at =2), two of them
        only together with MILP_LP_DUAL_FLOOR_REL. Right at 1 and 4 threads and in deterministic mode, with the line that
        counts the nominal steps, also with nothing set. At 0: no such line. le3_m24 and chain2_k12 are T-0749's: three
        and four rows, ordinary values, optimum -1, the first answered 0 at default settings until T-0723. An unbounded
        LP stays UNBOUNDED at every value. All of that at MILP_COL_UNIT=0: at 3, the default since T-0938, 11 #11639's
        tiny column is in ordinary units after presolve and no step needs a nominal value: right, asserted alone."""
        cases = (("t0699_le3_m24.mps", -1.0, "1", "0", []),
                 ("t0699_chain2_k12.mps", -1.0, "1", "0", ["--no-presolve"]),
                 ("t0699_ratio1_1253.mps", 35.7499994635582, "1", "0", ["--no-presolve"]),
                 ("t0699_ratio1_1435.mps", -154.0, "2", "0", ["--no-presolve"]),
                 ("t0699_ratio1_6811.mps", -46.500057220458984, "2", "0", ["--no-presolve"]),
                 ("t0699_ratio11_2757.mps", -9.000011444091797, "1", "0", []),
                 ("t0699_ratio11_10072.mps", -28.500000004773028, "1", "0", []),
                 ("t0699_ratio11_11639.mps", -152.75, "1", "1", []),
                 ("t0699_ratio11_15876.mps", -15.753662109375, "1", "1", []))
        for model, optimum, least, floor, args in cases:
            for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                runs = [{"MILP_LP_RATIO_DEGEN": v, "MILP_LP_DUAL_FLOOR_REL": floor} for v in sorted({least, "2"})]
                for switches in (*({**r, "MILP_COL_UNIT": "0"} for r in runs), {"MILP_COL_UNIT": "0"}, {}):
                    with self.subTest(model=model, mode=mode, switches=switches):
                        out = run(model, [*mode, *args], switches)
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, optimum, delta=1e-6 * max(1.0, abs(optimum)))
                        if switches:
                            self.assertRegex(out, r"(?m)^LP nominal ratio steps \(MILP_LP_RATIO_DEGEN; every LP of the "
                                                  r"solve\): [1-9]\d* columns given one; ")
            off = run(model, ["--threads", "1", *args], {"MILP_LP_RATIO_DEGEN": "0", "MILP_LP_DUAL_FLOOR_REL": floor})
            self.assertNotIn("MILP_LP_RATIO_DEGEN", off)
        for args in ([], ["--no-presolve"]):
            for value in ("0", "1", "2"):
                with self.subTest(model="t0699_ratio11_18450.mps", args=args, value=value):
                    out = run("t0699_ratio11_18450.mps", ["--threads", "1", *args], {"MILP_LP_RATIO_DEGEN": value})
                    self.assertEqual(answer(out)[0], "UNBOUNDED")

    def test_contobj_repair_ray(self):
        """T-0896 (MILP_SAFE_CONTOBJ): ratio 11 #18450 above, an unbounded LP whose costs (1e-13 to 6e-8) put its
        objective near 0, where a closing margin of a tenth of the absolute gap (1e-7, T-0776's) narrowed the range
        repair's pricing at the default gap too. So priced, the repair's clean-up took the ray itself and ended
        Unbounded, was rejected, and the answer was OPTIMAL; tried again by the old pricing it ends where
        MILP_LP_OPEN_RAY proves the ray (the unit test safe_contobj_repair_ray). The margin is now never below the
        absolute gap, so nothing is narrowed or tried again here. Without the switch there is no line."""
        for args in ([], ["--no-presolve"]):
            for value in ("0", "2"):
                with self.subTest(args=args, value=value):
                    out = run("t0699_ratio11_18450.mps", ["--threads", "1", *args],
                              {"MILP_SAFE_CONTOBJ": "1", "MILP_LP_RATIO_DEGEN": value})
                    self.assertEqual(answer(out)[0], "UNBOUNDED")
                    self.assertRegex(out, r"(?m)^Closing margin of a continuous objective \(MILP_SAFE_CONTOBJ; .*; "
                                          r"0 repairs ended Unbounded and tried again")
        off = run("t0699_ratio11_18450.mps", ["--threads", "1"], {"MILP_SAFE_CONTOBJ": "0"})
        self.assertEqual(answer(off)[0], "UNBOUNDED")
        self.assertNotIn("MILP_SAFE_CONTOBJ", off)

    def test_lp_ratio_degen_under_the_floor(self):
        """T-0751 (MILP_LP_RATIO_DEGEN with MILP_LP_DUAL_FLOOR_REL, both on by default since T-0723; found by T-0749):
        two chains of products of 2^44 and 2^46, optimum -1, without presolve. The reduced cost that hides the loss is
        under the old noise floor and its step is 0. With both switches and MILP_FIXED_LP_SAFE the old answer 0 is no
        longer called OPTIMAL."""
        for model in ("t0751_chain2_k22.mps", "t0751_chain2_k23.mps"):
            for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                for switches in ({"MILP_LP_RATIO_DEGEN": "1"}, {}):
                    with self.subTest(model=model, mode=mode, switches=switches):
                        out = run(model, ["--no-presolve", *mode], switches)
                        self.assertRegex(out, r"(?m)^LP nominal ratio steps \(MILP_LP_RATIO_DEGEN; every LP of the "
                                              r"solve\): [1-9]\d* columns given one; ")
                        status, objective = answer(out)
                        self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                        if status == "OPTIMAL":
                            self.assertAlmostEqual(objective, -1.0, delta=1e-6)

    def test_lp_ratio_degen_dropped_block(self):
        """T-0781 (MILP_LP_RATIO_DEGEN with MILP_LP_DUAL_FLOOR_REL, both on by default since T-0723; found by T-0749): a
        chain of one product of 2^47, optimum -1, without presolve. The entry that blocks the last column is under the
        ftran's 1e-14: nothing blocked the column, and the repair's value 0 was called OPTIMAL at both levels with
        MILP_FIXED_LP_SAFE on. Such a repair is refused now, and the line says so. With presolve the answer is right."""
        model = "t0781_chain_k47.mps"
        for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
            for switches in ({"MILP_LP_RATIO_DEGEN": "1"}, {}):
                with self.subTest(mode=mode, switches=switches):
                    out = run(model, ["--no-presolve", *mode], switches)
                    self.assertEqual(re.search(r"(?m)^Status: (\S+)", out).group(1), "NUMERIC")
                    self.assertRegex(out, r"(?m)^LP nominal ratio steps \(MILP_LP_RATIO_DEGEN; every LP of the solve\): .*; "
                                          r"[1-9]\d* repairs refused for a column that nothing blocks, 0 accepted with "
                                          r"its ray proven$")
                    status, objective = answer(run(model, mode, switches))
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, -1.0, delta=1e-6)

    def test_lp_refused_bound(self):
        """T-0806 (MILP_LP_REFUSED_BOUND, =3 by default since T-0723 with MILP_LP_RATIO_DEGEN, MILP_LP_DUAL_FLOOR_REL and
        MILP_FIXED_LP_SAFE): the chain of one product, 2^40 with an integer variable and 2^47 beside a binary, optimum -3,
        and ratio 11 #18949, a pure LP, without presolve. The LP's bound 0 (0.5, -50) is an estimate, and the search closed
        the root by it. At 2 and 3 the answer is right or NUMERIC, its bound is one, and the line counts the LPs without a bound;
        at 1 the first model is. At 0: no such line, with the other switches at their defaults and at 0. Ratio 11 #18949 has
        a tiny column: all of this without MILP_LP_COL_SCALE and MILP_COL_UNIT (the defaults since T-0771 and T-0938 scale
        it, and the optimum comes out with nothing set and with the group)."""
        group = {"MILP_LP_RATIO_DEGEN": "2", "MILP_LP_DUAL_FLOOR_REL": "1", "MILP_FIXED_LP_SAFE": "1"}
        for model, values, optimum in (("t0806_int_k40.mps", ("1", "2", "3"), -3.0), ("t0806_link_k47.mps", ("2", "3"), -3.0),
                                       ("t0806_ratio11_18949.mps", ("2", "3"), -587202610.0156249)):
            tol = 1e-6 * max(10.0, abs(optimum))
            for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                for value in values:
                    with self.subTest(model=model, mode=mode, value=value):
                        out = run(model, ["--no-presolve", *mode], {**group, "MILP_LP_REFUSED_BOUND": value, **UNSCALED})
                        status = re.search(r"(?m)^Status: (\S+)", out).group(1)
                        self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                        if status == "OPTIMAL":
                            self.assertAlmostEqual(answer(out)[1], optimum, delta=tol)
                        bound = re.search(r"(?m)^Bound: (\S+)", out).group(1)
                        self.assertLessEqual(float(bound), optimum + tol)
                        self.assertRegex(out, r"(?m)^LPs without a bound \(MILP_LP_REFUSED_BOUND; every LP of the solve\): "
                                              r"[1-9]\d* with their range repair refused, \d+ others; [1-9]\d* bounds asked")
            for env in ({}, {"MILP_LP_RATIO_DEGEN": "0", "MILP_LP_DUAL_FLOOR_REL": "0"}):
                self.assertNotIn("MILP_LP_REFUSED_BOUND", run(model, ["--no-presolve", "--threads", "1"],
                                                              {**env, "MILP_LP_REFUSED_BOUND": "0"}))
        for env in ({}, {**group, "MILP_LP_REFUSED_BOUND": "2"}):  # the last model, scaled
            for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                with self.subTest(model=model, mode=mode, scaled=env):
                    status, objective = solve(model, ["--no-presolve", *mode], env)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=tol)

    def test_lp_refused_bound_prod(self):
        """T-0806, found by T-0723's review: six models of the private family "prod" (seeds 7299 and 7300) that four LP
        switches turn from NUMERIC into a wrong OPTIMAL without presolve (-20.0024 for -28), by a false bound of the root.
        With MILP_LP_REFUSED_BOUND at 1 to 3 beside them the answer is right or NUMERIC. Deterministic runs only: 7300
        #5813 is still wrong in some ordinary runs at 4 threads or more (-17 for -19) with MILP_FIXED_LP_SAFE=1, as here:
        test_fixed_lp_safe_point_prod5813."""
        group = {"MILP_LP_RATIO_DEGEN": "2", "MILP_LP_DUAL_FLOOR_REL": "1", "MILP_FIXED_LP_SAFE": "1",
                 "MILP_LP_STEP_FTRAN_SCALE": "1"}
        for case, optimum in PROD_FALSE_BOUND:
            for value in ("1", "2", "3"):
                for threads in ("1", "4"):
                    with self.subTest(case=case, value=value, threads=threads):
                        status, objective = answer(run(f"t0723_prod{case}.mps",
                                                       ["--no-presolve", "--threads", threads, "--deterministic"],
                                                       {**group, "MILP_LP_REFUSED_BOUND": value}))
                        self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                        if status == "OPTIMAL":
                            self.assertAlmostEqual(objective, optimum, delta=1e-4)

    def test_lp_refused_bound_unseen(self):
        """T-0852 (MILP_LP_REFUSED_BOUND=3, the default since T-0723; found by T-0849 and T-0806): three models of the private
        family "prod" in which the LP that closes the node with the optimum reads the reduced cost of a column with the whole
        way to go as 0: its row dual, about -8e-15, is lost in an update of the factor. At 2 with MILP_LP_DUAL_FLOOR_REL the first two are OPTIMAL at
        -45.0077 for -64 and -22.0089 for -27.5, the third -37 for -45 with every switch before. At 3 the answer is right or
        NUMERIC, its bound is one, and the line counts such LPs, with nothing set too. At 2 the line counts none.
        MILP_FIXED_LP_SAFE is part of the cure: without it a leaf closes on its LP's point, bound or none."""
        two = {"MILP_LP_DUAL_FLOOR_REL": "1", "MILP_FIXED_LP_SAFE": "1"}
        group = {**two, "MILP_LP_RATIO_DEGEN": "2", "MILP_LP_STEP_FTRAN_SCALE": "1"}
        line = r"(?m)^LPs without a bound \(MILP_LP_REFUSED_BOUND; .*; (\d+) with a column that only refined duals show \(=3\)$"
        for case, optimum in (("7299_2598", -64.0), ("7300_1254", -27.5), ("71801_4221", -45.0)):
            for env in ({}, two, group):
                for presolve in ([], ["--no-presolve"]):
                    for threads in ("1", "4"):
                        with self.subTest(case=case, env=env, presolve=presolve, threads=threads):
                            args = [*presolve, "--threads", threads, "--deterministic"]
                            out = run(f"t0852_prod{case}.mps", args, {**env, "MILP_LP_REFUSED_BOUND": "3"} if env else {})
                            status, objective = answer(out)
                            self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                            if status == "OPTIMAL":
                                self.assertAlmostEqual(objective, optimum, delta=1e-4)
                            if presolve:  # with it 7299 #2598 reports the bound of the presolved model's search, -63.15
                                self.assertLessEqual(float(re.search(r"(?m)^Bound: (\S+)", out).group(1)), optimum + 1e-4)
                                self.assertGreater(int(re.search(line, out).group(1)), 0)
                                seen = re.search(line, run(f"t0852_prod{case}.mps", args, {**env, "MILP_LP_REFUSED_BOUND": "2"}))
                                self.assertIn(seen and seen.group(1), (None, "0"))

    def test_lp_step_ftran_scale(self):
        """T-0752 (MILP_LP_STEP_FTRAN_SCALE with MILP_LP_DUAL_FLOOR_REL, both on by default since T-0723; found by T-0743):
        a five-row LP of the private family "ratio", optimum -0.00146484375 (exact). The relative noise floor alone ends it
        OPTIMAL at -3e-08: the ratio step of a column of 2^-49 was lost in the ftran, and the safe bound with it. With the
        step measured on the scaled column the bound holds and the claim is gone, or the answer is right, with
        MILP_FIXED_LP_SAFE at its default and at 0; the line counts the step (without presolve; with it x86 ends the solve
        on presolve's point, before any LP). At 0: no such line. Without MILP_LP_COL_SCALE and MILP_COL_UNIT: the defaults
        since T-0771 and T-0938 scale that column before the LP, and no step needs the measure."""
        model, optimum = "t0752_ratio1_19112.mps", -0.00146484375
        for presolve in ([], ["--no-presolve"]):
            for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                for env in ({"MILP_FIXED_LP_SAFE": "0", **UNSCALED}, UNSCALED):
                    with self.subTest(presolve=presolve, mode=mode, env=env):
                        out = run(model, presolve + mode, env)
                        status = re.search(r"(?m)^Status: (\S+)", out).group(1)
                        self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                        if status == "OPTIMAL":
                            self.assertAlmostEqual(answer(out)[1], optimum, delta=1e-6)
                        bound = float(re.search(r"(?m)^Bound: (\S+)", out).group(1))
                        self.assertLessEqual(bound, optimum + 1e-6)
                        if presolve:
                            self.assertRegex(out, r"(?m)^LP ratio steps on a scaled column \(MILP_LP_STEP_FTRAN_SCALE; "
                                                  r"every LP of the solve\): [1-9]\d* columns measured so, ")
                        self.assertNotIn("MILP_LP_STEP_FTRAN_SCALE",
                                         run(model, presolve + mode, {**env, "MILP_LP_STEP_FTRAN_SCALE": "0"}))

    def test_fixed_lp_safe_point_prod5813(self):
        """T-0848 (MILP_FIXED_LP_SAFE=2, the default since T-0723): prod 7300 #5813, optimum -19, is OPTIMAL -17 without
        presolve in 7 to 16% of the ordinary runs at 4 threads with MILP_FIXED_LP_SAFE=1: a node with every integer fixed
        closes on a repaired point that its LP did not prove. Which worker solves that node decides, so the model is run
        150 times: at 5% one wrong run would be missed with probability 0.0005."""
        line = re.compile(r"(?m)^Repaired points of nodes with every integer fixed .*MILP_FIXED_LP_SAFE=2.*: (\d+), (\d+) "
                          r"not closed on$")
        answers = {}
        for _ in range(150):
            out = run("t0723_prod7300_5813.mps", ["--no-presolve", "--threads", "4"], {})
            self.assertRegex(out, line)
            answers[answer(out)] = answers.get(answer(out), 0) + 1
        for (status, objective), count in answers.items():
            with self.subTest(status=status, objective=objective, count=count):
                self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                if status == "OPTIMAL":
                    self.assertAlmostEqual(objective, -19.0, delta=1e-4)

    def test_lp_col_scale_ratio_cases(self):
        """T-0696 (MILP_LP_COL_SCALE, on since T-0771; T-0694's mechanism M2): three LPs of T-0693's family "ratio" whose optimum is
        lost because a column's entries are tiny in every row: below the absolute floors of the ratio test and the
        factorization. With the switch the column is scaled: right with and without presolve, at 1 and 4 threads and in
        deterministic mode, and the line that counts the columns. Off: no such line. Run at 1 and at the default 2, both
        with MILP_COL_UNIT=0; and with nothing set, where the problem itself is in ordinary units (3 by default since
        T-0938) and the LP finds no such column in two of the three: the answers alone."""
        counted = r"(?m)^LP columns tiny in every row, scaled \(MILP_LP_COL_SCALE; .*\): [1-9]\d* columns in "
        cases = (("t0696_case116.mps", -960.0000000223517), ("t0696_case275.mps", -687104.0),
                 ("t0696_case16984.mps", -76444.61420514352))
        for model, optimum in cases:
            for presolve in ([], ["--no-presolve"]):
                for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                    with self.subTest(model=model, presolve=presolve, mode=mode):
                        for env in ({}, {"MILP_COL_UNIT": "0"}, {"MILP_COL_UNIT": "0", "MILP_LP_COL_SCALE": "1"}):
                            out = run(model, presolve + mode, env)
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            self.assertAlmostEqual(objective, optimum, delta=1e-6 * abs(optimum))
                            # Presolve leaves #275 without such a column.
                            if env and (presolve or model != "t0696_case275.mps"):
                                self.assertRegex(out, counted)
                        self.assertNotIn("MILP_LP_COL_SCALE", run(model, presolve + mode, {"MILP_LP_COL_SCALE": "0"}))

    def test_lp_col_scale_integer_column(self):
        """T-0766 (MILP_LP_COL_SCALE=2, the default since T-0771; T-0764): two small models of integers only, one column
        tiny in every row and without an upper bound. At the old defaults INFEASIBLE for the optimum 2 and OPTIMAL -5 for an
        unbounded model. With the value 2 the column is scaled as a continuous one is: right with and without presolve, at 1 and 4 threads and in
        deterministic mode, and the count line says how many of the columns are integer (benchmarks/run.py reads it as
        col_scale_int_cols). The line goes on where the scales were chosen again after a change of rows (T-0790), which at 4
        threads differs from run to run. At 1 no column is scaled: the line counts 0, asserted in deterministic mode only
        (T-0842): the feasibility pump's LP is not told the integer columns and scales this one, and whether a helper
        thread gets to the pump before the root ends depends on time."""
        counted = (r"(?m)^LP columns tiny in every row, scaled \(MILP_LP_COL_SCALE; .*\): [1-9]\d* columns in \d+ LPs, "
                   r"\d+ solves, [1-9]\d* of the columns integer"
                   r"(?:; taken off by a refused ray [1-9]\d* times, put back \d+)?"
                   r"(?:; chosen again in [1-9]\d* solves, changed in \d+)?$")
        for model, status, optimum in (("t0766_case215.mps", "OPTIMAL", 2.0), ("t0766_case284.mps", "UNBOUNDED", None)):
            for presolve in ([], ["--no-presolve"]):
                for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                    with self.subTest(model=model, presolve=presolve, mode=mode):
                        out = run(model, presolve + mode, {})
                        got, objective = answer(out)
                        self.assertEqual(got, status)
                        if optimum is not None:
                            self.assertAlmostEqual(objective, optimum, delta=1e-6)
                        self.assertRegex(out, counted)
                        if "--deterministic" in mode:
                            ones = run(model, presolve + mode, {"MILP_LP_COL_SCALE": "1"})
                            self.assertRegex(ones, r"(?m)^LP columns tiny in every row, scaled \(MILP_LP_COL_SCALE; .*\): "
                                                   r"0 columns in ")

    def test_col_unit_tiny_column(self):
        """T-0762 (MILP_COL_UNIT, 3 by default since T-0938; T-0696's m131 and T-0759's tiny1_70, tests/test_col_unit.cpp):
        a continuous column with entries of about 2^-50 and a range of 1e16 and more. The answers were wrong with the status
        OPTIMAL (before T-0723 and T-0771 at 0). With nothing set the column is brought to ordinary units before presolve:
        right with and without presolve, at 1 and 4 threads and in deterministic mode, and the line that counts the columns
        (benchmarks/run.py reads it as col_unit_cols); the same at 1. At 0: no such line."""
        counted = (r"(?m)^Continuous columns brought to ordinary units \(MILP_COL_UNIT; every problem of the solve\): 1 "
                   r"columns in 1 problems, 0 solved again without$")
        for model, optimum in (("t0762_m131.mps", -10.75), ("t0762_tiny70.mps", -35.5)):
            for presolve in ([], ["--no-presolve"]):
                for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                    for value in ({}, {"MILP_COL_UNIT": "1"}):
                        with self.subTest(model=model, presolve=presolve, mode=mode, value=value):
                            out = run(model, presolve + mode, value)
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            self.assertAlmostEqual(objective, optimum, delta=1e-6 * abs(optimum))
                            self.assertRegex(out, counted)
                    with self.subTest(model=model, presolve=presolve, mode=mode, value="0"):
                        self.assertNotIn("(MILP_COL_UNIT;", run(model, presolve + mode, {"MILP_COL_UNIT": "0"}))

    def test_col_unit_quadratic(self):
        """T-0770 (MILP_COL_UNIT_QUAD, the default since T-1016): two convex QPs with 4 variables, 3 of them in units of
        2^-33 in the first and all in units of 2^-26 to 2^-33 in the second. With nothing set the answer is the one in
        ordinary units, with and without presolve, at 1 and 4 threads and in deterministic mode, and the line that counts
        the columns is there (benchmarks/run.py reads it as quad_unit_cols). At 0 MILP_COL_UNIT=2 leaves a quadratic model
        alone: its line counts 0 and the quadratic one is not there (up to v0.18.0 the answers were wrong OPTIMAL, -0.33
        for -1.50 and 24.77 for 24.12, which is not asserted)."""
        for model, optimum, columns in (("t0770_qp179.mps", -1.495553571, 3), ("t0770_qp212.mps", 24.12109375, 4)):
            counted = (r"(?m)^Continuous columns of quadratic models brought to ordinary units \(MILP_COL_UNIT_QUAD; every "
                       rf"problem of the solve\): {columns} columns in 1 problems, 0 solved again without$")
            for presolve in ([], ["--no-presolve"]):
                for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                    with self.subTest(model=model, presolve=presolve, mode=mode):
                        out = run(model, presolve + mode, {})
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, optimum, delta=1e-6 * abs(optimum))
                        self.assertRegex(out, counted)
                        off = {"MILP_COL_UNIT": "2", "MILP_COL_UNIT_QUAD": "0"}
                        out = run(model, presolve + mode, off)
                        self.assertNotIn("MILP_COL_UNIT_QUAD", out)
                        self.assertRegex(out, r"(?m)^Continuous columns brought to ordinary units \(MILP_COL_UNIT; every "
                                              r"problem of the solve\): 0 columns in 0 problems, ")
        # Nonconvex, two quadratic constraints, all three variables tiny. With one of them left in its unit the spatial
        # search answered INFEASIBLE. (Without the switch it takes about 2 s, T-1012; it ran to the time limit before.)
        for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--no-presolve"]):
            with self.subTest(model="t0770_nc256.mps", mode=mode):
                status, objective = answer(run("t0770_nc256.mps", mode, {}))
                self.assertEqual(status, "OPTIMAL")
                self.assertAlmostEqual(objective, 0.821756, delta=1e-4)

    def test_qp_presolve_rows(self):
        """T-0786 (MILP_QP_PRESOLVE_ROWS, the default since T-0836): T-0779's 77941-71, a convex MIQP with rows x <= M z, M
        to 1e9. The presolve of quadratic models rounded z >= 2.2e-8 to z >= 0 and dropped the row (OPTIMAL 3.515625 with
        x0 = 20.75 and z0 = 0; since v0.5.0). With nothing set the answer is the one of --no-presolve at 1 and 4 threads and
        in deterministic mode, with the line that counts the decisions (benchmarks/run.py reads it as qp_rows_changed); it
        counts 0 without presolve, and with the switch at 0 it is not there (the wrong answer then is not asserted)."""
        counted = (r"(?m)^Quadratic presolve by the rows' own tolerance \(MILP_QP_PRESOLVE_ROWS; every problem of the "
                   r"solve\): [1-9]\d* decisions changed in 1 problems, 0 left unreduced$")
        for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
            for presolve in ([], ["--no-presolve"]):
                with self.subTest(mode=mode, presolve=presolve):
                    out = run("t0786_bigm71.mps", presolve + mode, {})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, 10.140625, delta=1e-5)
                    if presolve:
                        self.assertRegex(out, r"(?m)^Quadratic presolve by the rows' own tolerance \(MILP_QP_PRESOLVE_ROWS; "
                                              r"every problem of the solve\): 0 decisions changed in 0 problems, ")
                    else:
                        self.assertRegex(out, counted)
            self.assertNotIn("MILP_QP_PRESOLVE_ROWS", run("t0786_bigm71.mps", mode, {"MILP_QP_PRESOLVE_ROWS": "0"}))

    def test_answer_exact_quad(self):
        """T-0787 (MILP_ANSWER_EXACT_QUAD, the default since T-0836): the same model with the presolve of
        MILP_QP_PRESOLVE_ROWS=0 (its old value). The returned point misses a row by 20.75; with the check (nothing set)
        the model is solved again without presolve (10.140625), at 1 and 4 threads and in deterministic mode, with the
        line that benchmarks/run.py reads. Where the point holds there is no second solve (with nothing set at all, and
        at 4 threads when the outer approximation ends the race first: its point is right), and with the switch at 0 the
        log says that the check is not made."""
        again = r"(?m)^The returned point does not hold \(MILP_ANSWER_EXACT_QUAD\): .*; solved again without presolve$"
        line = (r"(?m)^Exact check of the returned point \(MILP_ANSWER_EXACT_QUAD\): 0 linear rows, 0 quadratic rows, "
                r"0 column bounds, 0 integer columns missed, .*; status OPTIMAL; ")
        for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
            for rows in ("0", None):
                with self.subTest(mode=mode, rows=rows):
                    out = run("t0786_bigm71.mps", mode, {} if rows is None else {"MILP_QP_PRESOLVE_ROWS": rows})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, 10.140625, delta=1e-5)
                    self.assertRegex(out, line)
                    if rows is None:
                        self.assertNotRegex(out, again)
                    elif "4" not in mode:
                        self.assertRegex(out, again)
            out = run("t0786_bigm71.mps", mode, {"MILP_ANSWER_EXACT_QUAD": "0"})
            self.assertNotIn("MILP_ANSWER_EXACT_QUAD", out)
            self.assertIn("not made (quadratic model)", out)

    def test_farkas_tol_model_sparsify3706(self):
        """T-0561 (MILP_FARKAS_TOL_MODEL; 2 by default since T-0566; T-0560): scaled sparsify 1430006 #3706 at default
        settings (with presolve; optimum -8.99000033; wrong since v0.17.1). After the substitution of x2 the root LP
        holds points only within the model's tolerance: its ray, on rows scaled by 8 and 128 inside the solver, proves
        it empty within the solve's scaled tolerance, and the LP was closed (INFEASIBLE, and NUMERIC 25.75 with
        MILP_FARKAS_TOL_VERIFY=1, on arm64 and x86-64 alike: pinned on arm64; the switch at 0). With the switch (nothing
        set, 2 or 1) the re-solve widened by the model's tolerance keeps the root open and the answer is -8.99, with
        MILP_FARKAS_TOL_VERIFY 0 and 1, both modes, 1 and 4 threads. That is the program of MILP_SIDE_NEAREST=0 (the
        default until T-0611). With MILP_SIDE_NEAREST on (the default since T-0611; 5 substituted sides stored nearest
        the exact side) the answer is -8.99 with MILP_FARKAS_TOL_MODEL unset or 2 (43 nodes on arm64, not 1); at 1 and 0
        node LPs fail numerically and the search ends NUMERIC 5.51 on arm64 (scaled sparsify 5560003 #3798's class),
        and MILP_NUMERIC_RESOLVE=1 answers -8.99 there (T-0611)."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for nearest in (None, "0"):
            for on in (None, "2", "1", "0"):
                for verify in ("0", "1"):
                    for mode in ([], ["--deterministic"]):
                        for threads in ("1", "4"):
                            with self.subTest(nearest=nearest, switch=on, verify=verify, mode=mode, threads=threads):
                                switches = {"MILP_FARKAS_TOL_VERIFY": verify}
                                if nearest is not None:
                                    switches["MILP_SIDE_NEAREST"] = nearest
                                if on is not None:
                                    switches["MILP_FARKAS_TOL_MODEL"] = on
                                out = run("t0561_sparsify3706.mps", ["--threads", threads, *mode], switches)
                                status, objective = answer(out)
                                if nearest is None and on in ("1", "0"):
                                    if arm64:
                                        self.assertEqual(status, "NUMERIC")
                                    if status != "NUMERIC":
                                        self.assertEqual(status, "OPTIMAL")
                                        self.assertAlmostEqual(objective, -8.99, delta=2e-6)
                                    if mode and verify == "0":
                                        resolved = dict(switches, MILP_NUMERIC_RESOLVE="1")
                                        status, objective = solve("t0561_sparsify3706.mps", ["--threads", threads,
                                                                                             *mode], resolved)
                                        self.assertEqual(status, "OPTIMAL")
                                        self.assertAlmostEqual(objective, -8.99, delta=2e-6)
                                elif on != "0":
                                    self.assertEqual(status, "OPTIMAL")
                                    self.assertAlmostEqual(objective, -8.99, delta=2e-6)
                                    if mode:  # the count depends on time without --deterministic (T-0842)
                                        self.assertRegex(out, r"(?m)^Farkas within tolerance: .*, [1-9]\d* widened by the "
                                                              r"model's tolerance \([1-9]\d* optimal\)")
                                else:  # INFEASIBLE prints "Objective: -"; the whole solve's line counts 0 with VERIFY=1
                                    self.assertNotRegex(out, r"\b[1-9]\d* widened by the model's tolerance")
                                    if arm64:
                                        self.assertRegex(out, r"(?m)^Status: " + ("NUMERIC" if verify == "1" else
                                                                                  "INFEASIBLE"))

    def test_farkas_tol_model_within_substitution4735(self):
        """T-0564 (MILP_FARKAS_TOL_MODEL=2, the default since T-0566; T-0563): scaled substitution 5610001 #4735 at
        default settings (with presolve; optimum 0, objective 0.5 x2 + 695434). After the substitutions the LP with the
        integer at the optimum's value has no exact point (it misses by 9.7e-9), and its ray, on rows scaled by 256 to
        2048 inside the solver, is beyond the solve's scaled budget (margin 3.49e-6, budget 1.38e-6): the LP was closed
        without a re-solve and the answer was 0.5 (switch at 0 or 1, VERIFY 0 or 1, arm64 and x86-64 alike: pinned on
        arm64), or, without --deterministic, at times INFEASIBLE (x86-64, more often under load: the 0.5 point is not
        found either). At 2 (or nothing set) the verdict takes the model's tolerance (budget 5.6e-4): the re-solve
        widened by it keeps the LP open and the answer is 0, with MILP_FARKAS_TOL_VERIFY 0 and 1, both modes, 1 and 4
        threads. At 0 or 1 the 0.5 answer is OPTIMAL only with MILP_ROOT_CONTRADICT=0 (T-0659's default: NUMERIC,
        as the root LP was proven infeasible)."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for on in (None, "2", "1", "0"):
            for verify in ("0", "1"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(switch=on, verify=verify, mode=mode, threads=threads):
                            switches = {"MILP_FARKAS_TOL_VERIFY": verify}
                            if on is not None:
                                switches["MILP_FARKAS_TOL_MODEL"] = on
                            out = run("t0564_substitution4735.mps", ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            if on in (None, "2"):
                                self.assertEqual(status, "OPTIMAL")
                                self.assertAlmostEqual(objective, 0.0, delta=1e-6)
                                self.assertRegex(out, r"(?m)^Farkas within tolerance: .*, [1-9]\d* widened by the "
                                                      r"model's tolerance \([1-9]\d* optimal\), [1-9]\d* within it only")
                            else:
                                # MILP_ROOT_CONTRADICT (the default since T-0659): the 0.5 incumbent stands although
                                # the root LP was proven infeasible, so no OPTIMAL: the re-solved root LP reads
                                # Optimal, NUMERIC with the point (or, without --deterministic, INFEASIBLE as before)
                                self.assertNotRegex(out, r"\b[1-9]\d* within it only")
                                self.assertIn(status, ("NUMERIC",) if mode else ("NUMERIC", "INFEASIBLE"))
                                if arm64 and status == "NUMERIC":
                                    self.assertAlmostEqual(objective, 0.5, delta=1e-6)
                                switches["MILP_ROOT_CONTRADICT"] = "0"  # the old answers
                                out = run("t0564_substitution4735.mps", ["--threads", threads, *mode], switches)
                                status, objective = answer(out)
                                self.assertIn(status, ("OPTIMAL",) if mode else ("OPTIMAL", "INFEASIBLE"))
                                if arm64 and status == "OPTIMAL":
                                    self.assertAlmostEqual(objective, 0.5, delta=1e-6)

    def test_farkas_tol_verify_exact_lift_round10332(self):
        """T-0575 (MILP_FARKAS_TOL_VERIFY_EXACT, off; T-0571): lift_round #10332 (exact optimum 1.026309285; the
        model of tests/test_regression.cpp's regression_int_slack_optimum). With MILP_FARKAS_TOL_VERIFY=1 (and
        MILP_FARKAS_TOL_MODEL=2, T-0566's default) the widened re-solves of a leaf with every integer fixed end
        Infeasible on rays whose plain margin is negative by rounding (-1.4e-11), refused; the leaf is dropped and the
        answer is NUMERIC with the optimum as its point (arm64 and x86-64, T-0562: pinned on arm64). The ray is
        positive error-free on the widened bounds (+1.6e-11): with the switch at 1 or 2 the LP closes on it and the
        answer is OPTIMAL, with and without presolve, both modes, 1 and 4 threads, and the count of such closes."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for exact in ("1", "2", "0"):
            for presolve in ([], ["--no-presolve"]):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(exact=exact, presolve=presolve, mode=mode, threads=threads):
                            out = run("t0164_lift_round10332.mps", ["--threads", threads, *presolve, *mode],
                                      {"MILP_FARKAS_TOL_VERIFY": "1", "MILP_FARKAS_TOL_MODEL": "2",
                                       "MILP_FARKAS_TOL_VERIFY_EXACT": exact})
                            status, objective = answer(out)
                            self.assertAlmostEqual(objective, 1.026309285, delta=1e-6)
                            if exact != "0":
                                self.assertEqual(status, "OPTIMAL")
                                if mode:  # the count depends on time without --deterministic (T-0842)
                                    self.assertRegex(out, r"(?m)^Farkas within tolerance: .* refused \(the widened LP's "
                                                          r"ray does not verify\), [1-9]\d* closed on the ray's error-free "
                                                          r"margin")
                            else:
                                self.assertNotIn("closed on the ray's error-free margin", out)
                                if arm64:
                                    self.assertEqual(status, "NUMERIC")

    def test_farkas_tol_verify_exact_conflict8193_6411(self):
        """T-0575 (MILP_FARKAS_TOL_VERIFY_EXACT, off): the rays that MILP_FARKAS_TOL_VERIFY=1 refuses on the search
        fuzz's conflict #8193 and #6411 (test_farkas_tol_verify_conflict8193_6411) are negative error-free as well
        (-1.4e-7 and -2.8e-8 at worst; the child holds the optimum within the tolerance) and stay refused with the
        switch at 1 and 2: the optima in every mode, and in deterministic mode refused re-solves and none closed on
        the error-free margin. UNSCALED, as that test."""
        for model, optimum in (("t0554_conflict8193.mps", -9.0), ("t0554_conflict6411.mps", -6.0)):
            for exact in ("1", "2"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(model=model, exact=exact, mode=mode, threads=threads):
                            out = run(model, ["--no-presolve", "--threads", threads, *mode],
                                      {"MILP_LMIP": "0", "MILP_FARKAS_TOL_VERIFY": "1", "MILP_FARKAS_TOL_MODEL": "2",
                                       "MILP_FARKAS_TOL_VERIFY_EXACT": exact, **UNSCALED})
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            self.assertAlmostEqual(objective, optimum, delta=1e-6)
                            if mode:
                                self.assertRegex(out, r"(?m)^Farkas within tolerance: .* pivots, [1-9]\d* refused "
                                                      r"\(the widened LP's ray does not verify\), 0 closed on the "
                                                      r"ray's error-free margin")

    def test_farkas_tol_model_default_t0566(self):
        """T-0566 (MILP_FARKAS_TOL_MODEL=2 the default): three more models whose LP holding the optimum was closed on a
        ray within the model's tolerance but beyond the solve's scaled one (T-0565), right at default settings now:
        scaled sparsify 5640002 #4462 (maximize, optimum 0.5; INFEASIBLE since v0.17.0), scaled substitution 5620002
        #9779 (optimum 5; INFEASIBLE in every release back to v0.7.1) and T-0521's linear program (T-0518's reduced
        model, two continuous columns with points within 1e-6 of the model's rows only: OPTIMAL 0, INFEASIBLE before).
        Each re-solve widened by the model's tolerance is optimal, both modes, 1 and 4 threads; with the switch at 0
        all three are INFEASIBLE on arm64 (pinned there). Since T-0830 (MILP_FIXED_SIDE_EXACT=2 the default) #9779's
        rows hold their fixed columns' exact sum and the LP holding the optimum is not infeasible: OPTIMAL 5 with no
        ray widened. #9779's two arms run with the defaults before T-0830 and without MILP_COL_UNIT (3 by default since
        T-0938: in ordinary units no ray needs widening and both arms are right); the default is an arm of its own."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for mode in ([], ["--deterministic"]):
            for threads in ("1", "4"):
                with self.subTest(model="t0566_substitution9779.mps", switch="T-0830", mode=mode, threads=threads):
                    out = run("t0566_substitution9779.mps", ["--threads", threads, *mode], {})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, 5.0, delta=1e-6)
                    self.assertNotRegex(out, r"\b[1-9]\d* widened by the model's tolerance")
        for model, optimum, before in (("t0566_sparsify4462.mps", 0.5, {}),
                                       ("t0566_substitution9779.mps", 5.0, {**BEFORE_T0830, "MILP_COL_UNIT": "0"}),
                                       ("t0566_t0521_reduced.mps", 0.0, {})):
            for on in (None, "0"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(model=model, switch=on, mode=mode, threads=threads):
                            out = run(model, ["--threads", threads, *mode],
                                      {**before, **({} if on is None else {"MILP_FARKAS_TOL_MODEL": on})})
                            status, objective = answer(out)
                            if on is None:
                                self.assertEqual(status, "OPTIMAL")
                                self.assertAlmostEqual(objective, optimum, delta=1e-6)
                                self.assertRegex(out, r"(?m)^Farkas within tolerance: .*, [1-9]\d* widened by the "
                                                      r"model's tolerance \([1-9]\d* optimal\), [1-9]\d* within it only")
                            else:
                                self.assertNotRegex(out, r"\b[1-9]\d* widened by the model's tolerance")
                                if arm64:
                                    self.assertEqual(status, "INFEASIBLE")

    def test_conf_global_empty_near_parallel10011(self):
        """T-0529 (near_parallel 1430004 #10011, T-0525): a learned conflict that the global bounds cannot meet ends
        the search under MILP_CONF_GLOBAL_EMPTY=1 (the default since T-0530; nothing set and =1 alike): OPTIMAL
        -34.28844811 with the bound closed, in a few nodes, and the line that says so. Off (=0) it ran to its time
        limit (630k nodes in 10 s); here a node limit stands for it. In-process cases (INFEASIBLE without an
        incumbent, a limit after the event): tests/test_conf_global_empty.cpp. The point misses r2 by 0.007 (a term
        of 1.2e14), so since T-0670 the answer check makes the search's OPTIMAL a NUMERIC."""
        cases = [(switches, mode, threads) for switches in ({}, {"MILP_CONF_GLOBAL_EMPTY": "1"})
                 for mode in ([], ["--deterministic"]) for threads in ("1", "4")]
        for switches, mode, threads in cases:
            with self.subTest(switches=switches, mode=mode, threads=threads):
                out = run("t0529_near_parallel10011.mps", ["--threads", threads, *mode], switches)
                status, objective = search_answer(out)
                self.assertEqual(status, "OPTIMAL")
                self.assertAlmostEqual(objective, -34.28844811, delta=1e-6)
                bound = re.search(r"^Bound: (\S+)", out, re.M)
                self.assertIsNotNone(bound)
                self.assertAlmostEqual(float(bound.group(1)), objective, delta=1e-9)
                if mode:  # the count depends on time without --deterministic (T-0842)
                    self.assertRegex(out, r"(?m)^Learned conflict empties the global domain \(MILP_CONF_GLOBAL_EMPTY\)"
                                     r": 1 nonzeros, .*no better point is left, the search ends")
                    self.assertRegex(out, r"(?m)^  nodes closed by the empty global domain \(MILP_CONF_GLOBAL_EMPTY\): \d+")
        out = run("t0529_near_parallel10011.mps", ["--threads", "1", "--node-limit", "20000"],
                  {"MILP_CONF_GLOBAL_EMPTY": "0"})
        self.assertEqual(search_answer(out)[0], "NODE_LIMIT")
        self.assertNotIn("MILP_CONF_GLOBAL_EMPTY", out)

    def test_lp_open_ray_random3723(self):
        """T-0588 (MILP_LP_OPEN_RAY, on by default since T-0599; T-0585): scaled_random 5680001 #3723 is unbounded
        (maximize; x5 open below at cost 0 with entries of 1.5e-4 and less, its reduced cost 8.5e-8 inside the dual
        tolerance only by them). Without the check its root LP and its LP relaxation are read as optimal, and
        deterministic mode answers OPTIMAL (since v0.7.1). With it (the default, and =1) the Optimal verdict's open
        column is tested as a ray, accepted on an error-free proof: the LP relaxation and the MILP UNBOUNDED in every
        mode (default 1 and 4 threads and without presolve, deterministic 1 and 4 threads and without presolve), with
        the count of rays accepted. =0: the old answers, no count line (with MILP_ROOT_CONTRADICT=0; on by default
        since T-0659, that switch answers UNBOUNDED there instead of the old OPTIMAL: test_root_contradict; and with
        MILP_FIXED_LP_SAFE=0 and MILP_LP_REFUSED_BOUND=0: on by default since T-0723, the first's safe bound makes the LP
        relaxation's old answer NUMERIC, the second takes the false bound from the MILP's root LP: UNBOUNDED; and with
        MILP_LP_BAND_RAY=0: on by default since T-0993, it takes x5 as a ray where the LP relaxation's old answer is
        NUMERIC: UNBOUNDED). x5 is a tiny column: all of that UNSCALED. With its scaling (the default
        since T-0771 and T-0938) the LP itself sees the ray, and the answer is UNBOUNDED with the check and without
        it."""
        for switches in (UNSCALED, {"MILP_LP_OPEN_RAY": "1", **UNSCALED}):
            with self.subTest(switches=switches, model="lprelax"):
                lp = run("t0588_random3723_lprelax.mps", ["--threads", "1"], switches)
                self.assertEqual(answer(lp)[0], "UNBOUNDED")
                self.assertRegex(lp, r"(?m)^Open-column rays \(MILP_LP_OPEN_RAY\): [1-9]\d* optimal LPs with a "
                                     r"candidate, \d+ candidates, \d+ tested, [1-9]\d* rays accepted")
            for args in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--no-presolve"],
                         ["--threads", "1", "--deterministic"], ["--threads", "4", "--deterministic"],
                         ["--threads", "1", "--no-presolve", "--deterministic"]):
                with self.subTest(switches=switches, args=args):
                    out = run("t0588_random3723.mps", args, switches)
                    self.assertEqual(answer(out)[0], "UNBOUNDED")
                    self.assertRegex(out, r"(?m)^Open-column rays \(MILP_LP_OPEN_RAY\): .* [1-9]\d* rays accepted")
        for switches in ({}, {"MILP_LP_OPEN_RAY": "0"}):
            with self.subTest(scaled=switches):
                self.assertEqual(solve("t0588_random3723_lprelax.mps", ["--threads", "1"], switches)[0], "UNBOUNDED")
                for args in ([], ["--deterministic"], ["--no-presolve"], ["--no-presolve", "--deterministic"]):
                    self.assertEqual(solve("t0588_random3723.mps", ["--threads", "1", *args], switches)[0], "UNBOUNDED")
        off = {"MILP_LP_OPEN_RAY": "0", "MILP_ROOT_CONTRADICT": "0", **UNSCALED}
        lp = run("t0588_random3723_lprelax.mps", ["--threads", "1"], off)
        self.assertEqual(answer(lp)[0], "UNBOUNDED")
        off["MILP_LP_BAND_RAY"] = "0"
        lp = run("t0588_random3723_lprelax.mps", ["--threads", "1"], off)
        self.assertEqual(answer(lp)[0], "NUMERIC")
        off["MILP_FIXED_LP_SAFE"] = "0"
        lp = run("t0588_random3723_lprelax.mps", ["--threads", "1"], off)
        self.assertEqual(answer(lp)[0], "OPTIMAL")
        out = run("t0588_random3723.mps", ["--threads", "1", "--deterministic"], off)
        self.assertEqual(answer(out)[0], "UNBOUNDED")
        off["MILP_LP_REFUSED_BOUND"] = "0"
        out = run("t0588_random3723.mps", ["--threads", "1", "--deterministic"], off)
        self.assertEqual(answer(out)[0], "OPTIMAL")
        self.assertNotIn("MILP_LP_OPEN_RAY", out)

    def test_contradiction_counts(self):
        """T-0589: the line that counts incumbents against a verdict the search proved, printed by every solve.
        scaled_random 5680001 #3723 with MILP_LP_OPEN_RAY=0 (its root LP wrongly optimal at 51.59): an incumbent beyond
        the proven bound; deterministic mode answers OPTIMAL on it, default mode UNBOUNDED. scaled_implint 1260004
        #6565 (unscaled: unbounded): incumbents although the root LP is proven infeasible, within the primal tolerance
        only, OPTIMAL in every mode. Both models as the solver stands: the counts, not the answers, are what is tested
        as right. #3723 with the default switches (its root LP unbounded): none. Its LP relaxation: no search.
        Both models sit at the tolerance, so their paths differ by platform (Linux gcc/clang: #3723 may answer UNBOUNDED
        before the contradiction in the default modes, #6565 may find no incumbent, INFEASIBLE): what holds everywhere
        is tested exactly, the rest as "an OPTIMAL there is always counted". The counts of an OPTIMAL are those of the
        old behaviour: MILP_ROOT_CONTRADICT=0 (on by default since T-0659), and for #3723 MILP_LP_REFUSED_BOUND=0 (on by
        default since T-0723: the root LP gives no bound, so there is no contradiction and the answer is UNBOUNDED) and
        UNSCALED (with the scaling, on by default since T-0771 and T-0938, that root LP is unbounded again)."""
        line = (r"(?m)^Incumbents against a proven verdict \(main searches of the solve\): (\d+) searches, (\d+) with "
                r"an incumbent beyond the proven bound, (\d+) beyond the tree's, (\d+) after an infeasible root LP "
                r"\((\d+) within the tolerance only\); (\d+) of them OPTIMAL$")

        def counts(model, args, switches):
            out = run(model, args, switches)
            found = re.findall(line, out)
            self.assertEqual(len(found), 1, out)
            return answer(out)[0], tuple(int(v) for v in found[0])

        random3723, implint6565 = "t0588_random3723.mps", "t0589_implint6565.mps"
        old = {"MILP_ROOT_CONTRADICT": "0"}
        off = {"MILP_LP_OPEN_RAY": "0", "MILP_LP_REFUSED_BOUND": "0", **old, **UNSCALED}
        modes = (["--threads", "1", "--deterministic"], ["--threads", "4", "--deterministic"],
                 ["--threads", "1", "--deterministic", "--no-presolve"], ["--threads", "1"],
                 ["--threads", "1", "--no-presolve"])
        for args in modes:
            with self.subTest(args=args):
                status, c = counts(random3723, args, off)
                self.assertIn(c, ((1, 1, 0, 0, 0, 1 if status == "OPTIMAL" else 0), (1, 0, 0, 0, 0, 0)))
                self.assertTrue(status != "OPTIMAL" or c[1] == 1, c)
                status, c = counts(implint6565, args, old)
                self.assertIn(c, ((1, 0, 0, 1, 1, 1 if status == "OPTIMAL" else 0), (1, 0, 0, 0, 0, 0)))
                self.assertTrue(status != "OPTIMAL" or c[3] == 1, c)
                if "--deterministic" in args:
                    self.assertEqual((status, c), ("OPTIMAL", (1, 0, 0, 1, 1, 1)))
                self.assertEqual(counts(random3723, args, {}), ("UNBOUNDED", (1, 0, 0, 0, 0, 0)))
        self.assertEqual(counts(random3723, modes[0], off)[0], "OPTIMAL")
        self.assertEqual(counts("t0588_random3723_lprelax.mps", ["--threads", "1"], {}), ("UNBOUNDED", (0,) * 6))

    def test_root_contradict(self):
        """T-0589, MILP_ROOT_CONTRADICT=1 (the default since T-0659; =0 the old OPTIMAL, tested last): an OPTIMAL
        against a verdict of the search is not given. #6565 (root LP
        proven infeasible, incumbents within the tolerance): UNBOUNDED in the five modes, on a ray between incumbents
        that improving_ray proves. #3723 with MILP_LP_OPEN_RAY=0, MILP_LP_REFUSED_BOUND=0 (on by default since T-0723: no
        bound from that root LP, UNBOUNDED in every mode) and UNSCALED (its scaling, the default since T-0771 and T-0938,
        makes that root LP unbounded again: the same answer) (bound beaten far): UNBOUNDED where the search ends
        on the contradiction with a ray between incumbents; deterministic without presolve (macOS; on Linux also with
        presolve) the ray test finds none and the re-solved root LP reads Optimal (the open-ray defect that switch
        brings back), so NUMERIC, not OPTIMAL (with MILP_LP_BAND_RAY=0: on by default since T-0993, it proves a ray
        where that answer would be NUMERIC: UNBOUNDED in every mode). The default modes may answer
        UNBOUNDED there before any contradiction.
        Paths at the tolerance differ by platform (Linux, default modes: #6565 may find no incumbent and answer
        INFEASIBLE, with no contradiction to decide): exact where every platform agrees, else the rule itself: never
        OPTIMAL, and the answer is the decision the line reports."""
        decided = (r"(?m)^Contradictions decided \(MILP_ROOT_CONTRADICT\): (\d+) UNBOUNDED \((\d+) by a ray between "
                   r"incumbents\), (\d+) NUMERIC with nothing proven, (\d+) NUMERIC with the re-solved root LP Optimal$")
        modes = (["--threads", "1", "--deterministic"], ["--threads", "4", "--deterministic"],
                 ["--threads", "1", "--deterministic", "--no-presolve"], ["--threads", "1"],
                 ["--threads", "1", "--no-presolve"])

        def decision(out):
            found = re.findall(decided, out)
            self.assertEqual(len(found), 1, out)
            u, _, n, n_opt = map(int, found[0])
            status = answer(out)[0]
            self.assertNotEqual(status, "OPTIMAL", out)
            self.assertLessEqual(u + n + n_opt, 1, out)  # an UNBOUNDED may come before any contradiction
            self.assertTrue(status == ("UNBOUNDED" if u else "NUMERIC") if u + n + n_opt else True, out)
            return status, found[0]

        for args in modes:
            with self.subTest(args=args):
                out = run("t0589_implint6565.mps", args, {})
                status, d = decision(out)
                if "--deterministic" in args:
                    self.assertEqual((status, d), ("UNBOUNDED", ("1", "1", "0", "0")), out)
                else:
                    self.assertIn(status, ("UNBOUNDED", "INFEASIBLE"), out)
                for env in ({}, UNSCALED):
                    out = run("t0588_random3723.mps", args, {"MILP_LP_OPEN_RAY": "0", **env})
                    self.assertEqual(answer(out)[0], "UNBOUNDED")
                old = {"MILP_LP_OPEN_RAY": "0", "MILP_LP_REFUSED_BOUND": "0", **UNSCALED}
                self.assertEqual(solve("t0588_random3723.mps", args, old)[0], "UNBOUNDED")
                out = run("t0588_random3723.mps", args, {"MILP_LP_BAND_RAY": "0", **old})
                status, d = decision(out)
                self.assertIn(status, ("UNBOUNDED", "NUMERIC"), out)
                if args == modes[2]:
                    self.assertEqual(status, "NUMERIC", out)
        out = run("t0589_implint6565.mps", modes[0], {"MILP_ROOT_CONTRADICT": "0"})
        self.assertEqual(answer(out)[0], "OPTIMAL", out)
        self.assertNotIn("MILP_ROOT_CONTRADICT", out)

    def test_root_contradict_offset(self):
        """T-0589, MILP_ROOT_CONTRADICT=1 (the search fuzz's margin family: margin 5890001 #2834, optimum 6.3024):
        the objective's offset is 4.87e12, so the values the search compares are rounded at 2^-10 = 9.8e-4. With the
        margin taken from the objective as shown (6.3), an incumbent one ulp below the root LP's bound read as a
        contradiction and a right answer became NUMERIC (macOS: three of the five modes). The margin is 1e-5 of the
        objective's terms (offset included): no decision, the answer as without the switch, in every mode."""
        decided = (r"(?m)^Contradictions decided \(MILP_ROOT_CONTRADICT\): (\d+) UNBOUNDED \((\d+) by a ray between "
                   r"incumbents\), (\d+) NUMERIC with nothing proven, (\d+) NUMERIC with the re-solved root LP Optimal$")
        for args in (["--threads", "1", "--deterministic"], ["--threads", "4", "--deterministic"],
                     ["--threads", "1", "--deterministic", "--no-presolve"], ["--threads", "1"],
                     ["--threads", "1", "--no-presolve"]):
            with self.subTest(args=args):
                out = run("t0589_margin2834.mps", args, {})
                self.assertEqual(re.findall(decided, out), [("0", "0", "0", "0")], out)
                self.assertEqual(answer(out)[0], "OPTIMAL", out)
                self.assertEqual(answer(run("t0589_margin2834.mps", args, {"MILP_ROOT_CONTRADICT": "0"}))[0], "OPTIMAL")

    def test_probe_carry_round_structured5370(self):
        """T-0570 (MILP_PROBE_CARRY_ROUND=1 the default; found by T-0574's presolve fuzz: scaled_structured 5740003
        #5370, maximize, optimum 6 at b3 = p2 = 1, b4 = p1 = 0). With the whole carry (=0) probing's upper bound on c0
        (coefficient 1.47e-5 in four rows) lay 1e-6 / 1.47e-5 = 0.068 further past its row (-687818017.700 for the
        exact -687818017.774), and the lift of r3 on p1 came out 1e-6 smaller. The row sparsify then made of it and the
        equation exceeded its side by 3.1e-6, past its carry of 3e-6, so MILP_LIFT_CARRY let a second lift through, and
        the next sparsify step cancelled c0 and left only round-off: -4.05e-9 b4 + 4.05e-9 p1 <= -6.8e-13, which the
        optimum misses by 6.8e-13. With MILP_FARKAS_TOL_MODEL at 0 or 1 the search's proofs of infeasibility read that
        row exactly and the answer was OPTIMAL 3 with the bound 3 (arm64, both modes, 1, 2 and 4 threads, with and
        without MILP_LMIP=0); at its default (2) the optimum. With the rounding alone the lift is refused
        and the row is not made: the optimum in every mode, and the line that counts where the switch acted.
        The old rule's value is pinned with --deterministic only (arm64; T-1083): in the default mode its wrong answer
        follows the thread order (2 for 3 in 1 of 10000 solves at 2 threads on a loaded machine), and one thread has
        the feasibility jump's thread beside it. There it is only no better than the optimum."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for carry in (None, "0"):
            for model_tol in (None, "0", "1"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "2", "4"):
                        switches = {} if carry is None else {"MILP_PROBE_CARRY_ROUND": carry}
                        if model_tol is not None:
                            switches["MILP_FARKAS_TOL_MODEL"] = model_tol
                        with self.subTest(switches=switches, mode=mode, threads=threads):
                            out = run("t0570_structured5370.mps", ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            if carry is None:
                                self.assertAlmostEqual(objective, 6.0, delta=1e-6)
                                self.assertRegex(out, r"(?m)^Probing bounds from a row's rounding only "
                                                      r"\(MILP_PROBE_CARRY_ROUND; .*\): [1-9]\d*$")
                            else:
                                self.assertNotIn("MILP_PROBE_CARRY_ROUND", out)
                                self.assertLessEqual(objective, 6.0 + 1e-6)
                                if arm64 and mode:
                                    self.assertAlmostEqual(objective, 6.0 if model_tol is None else 3.0, delta=1e-6)

    def test_side_nearest_near_parallel11610(self):
        """T-0603 (MILP_SIDE_NEAREST, on since T-0611; T-0600): scaled near_parallel 5560003 #11610 at default
        settings (optimum -117.931211754; wrong from v0.17.1 until T-0611 on arm64). Probing's equivalence substitutes
        p4 = -134217772 + 2160 b0 into row r2, whose side was stored as fl(s - fl(f rhs)) (MILP_SIDE_RECORD's bit 1,
        the default before T-0611, and with MILP_SIDE_NEAREST=0), 5.28e-6 tighter than the exact side: the optimum's
        point misses it by 1.59e-6 and strong branching closed the root on a Farkas verdict within tolerance
        (INFEASIBLE at 1 thread, both modes, arm64: pinned there for =0; x86-64 and 4 threads find the optimum on
        other paths). With the switch (unset or 1) the side is the double nearest the exact one, on every platform,
        and the answer is the optimum at 1 and 4 threads, both modes, with the line that counts the side moved."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for on in (None, "1", "0"):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    switches = {} if on is None else {"MILP_SIDE_NEAREST": on}
                    with self.subTest(switches=switches, mode=mode, threads=threads):
                        out = run("t0603_near_parallel11610.mps", ["--threads", threads, *mode], switches)
                        status, objective = answer(out)
                        if on != "0":
                            self.assertEqual(status, "OPTIMAL")
                            self.assertAlmostEqual(objective, -117.931211754, delta=1e-6)
                            self.assertRegex(out, r"(?m)^Substituted sides stored nearest the exact side "
                                                  r"\(MILP_SIDE_NEAREST; .*\): [1-9]\d*$")
                        else:
                            self.assertNotIn("MILP_SIDE_NEAREST", out)
                            if arm64 and threads == "1":
                                self.assertEqual(status, "INFEASIBLE")

    def test_singleton_out_chain(self):
        """T-0705 (MILP_SINGLETON_OUT, on by default since T-0938; T-0693's chain family, seed 7, reduced): a continuous
        column's bound from a singleton row, rounded to the nearest double, lies inside the exact quotient; dual fixing
        (the substitution in 982) puts the column there and the optimum is cut off: OPTIMAL 1 (386: 0.3125) for the
        exact optimum 0 (arm64; from v0.7.1 on). With the switch (nothing set, or 1) the answer is the optimum at 1 and
        4 threads, both modes, with the line that counts the bounds moved. 1640's optimum 326.25 (326.5199498 without
        the switch) hangs on one ulp of a row's side at 3e7, 0.4 in the objective: the answer lies between the optimum
        and that of its rows relaxed by 1e-6 (1e-6 / 2.086e-7 in X0 at 22.5 each: 107.9 below). With the switch at 0 and
        the other defaults as shipped, MILP_FIXED_VALUE_ERR (T-0830) answers all but 982 within those bounds (982 still
        1, arm64): the arm that pins the wrong answers of all seven runs with the defaults before T-0830."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        arms = (("default", {}), ("=1", {"MILP_SINGLETON_OUT": "1"}), ("=0", {"MILP_SINGLETON_OUT": "0"}),
                ("before T-0830", BEFORE_T0830))
        for case, opt, below, wrong in ((144, 0.0, 0.0, 1.0), (386, 0.0, 0.0, 0.3125), (720, 0.0, 0.0, 1.0),
                                        (967, 0.0, 0.0, 1.0), (982, 0.0, 0.0, 1.0), (1021, 0.0, 0.0, 1.0),
                                        (1640, 326.25, 107.9, 326.5199498)):
            for arm, switches in arms:
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(case=case, arm=arm, mode=mode, threads=threads):
                            out = run(f"t0705_chain{case}.mps", ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            on = arm in ("default", "=1")
                            if on or (arm == "=0" and case != 982):
                                self.assertLessEqual(objective, opt + 1e-6 * max(1.0, opt))
                                self.assertGreaterEqual(objective, opt - below - 1e-6)
                            if on:
                                self.assertRegex(out, r"(?m)^Singleton rows' bounds rounded outward "
                                                      r"\(MILP_SINGLETON_OUT; .*\): [1-9]\d*$")
                            else:
                                self.assertNotIn("(MILP_SINGLETON_OUT;", out)
                                if arm64 and (arm != "=0" or case == 982):  # documents the case
                                    self.assertAlmostEqual(objective, wrong, delta=1e-6 * max(1.0, wrong))

    def test_singleton_int_lift_round(self):
        """T-0809 (MILP_SINGLETON_INT, off; scaled lift_round 8040002 #691, 8040003 #33 and 77299 #1217): presolve
        drops a singleton row on a binary whose rounded bound misses the row by 7e-6 to 1.4e-4; the presolved optimum is
        wrong, the postsolve check sees it and the model is solved again without presolve. With the switch and
        MILP_REDUNDANT_ABS=1 (#33: with the switch alone) the presolved answer is the optimum, with the line that counts
        the rows (benchmarks/run.py reads it as singleton_int). 8040003 #4050 is feasible only within the rows'
        tolerance: infeasible with the row kept, which is no proof, so solved again without presolve. The answer is the
        same everywhere, at 1 and 4 threads, both modes. #33 has a tiny column and runs with MILP_COL_UNIT=0: at 3, the
        default since T-0938, its presolved answer is right without the switch."""
        line = r"(?m)^Singleton rows on integer columns kept, .* \(MILP_SINGLETON_INT; .*\): [1-9]\d*$"
        arm64 = platform.machine() in ("arm64", "aarch64")
        for case, opt, alone in ((691, 8.36955268452, False), (33, 1.39827474928, True), (1217, 7.16943557537, False),
                                 (4050, 0.4947210169, None)):
            for on in (None, "0", "1"):
                for redundant in ("0", "1"):
                    for mode in ([], ["--deterministic"]):
                        for threads in ("1", "4"):
                            switches = {"MILP_REDUNDANT_ABS": redundant, **({"MILP_COL_UNIT": "0"} if case == 33 else {})}
                            if on is not None:
                                switches["MILP_SINGLETON_INT"] = on
                            with self.subTest(case=case, switches=switches, mode=mode, threads=threads):
                                out = run(f"t0809_lift_round{case}.mps", ["--threads", threads, *mode], switches)
                                status, objective = answer(out)
                                self.assertEqual(status, "OPTIMAL")
                                self.assertAlmostEqual(objective, opt, delta=2e-6 * max(1.0, abs(opt)))
                                if on != "1":
                                    self.assertNotIn("MILP_SINGLETON_INT", out)
                                    if arm64:  # documents the case: a later cure elsewhere may drop it
                                        self.assertEqual(solved_without_presolve(out), case != 4050)
                                elif case == 4050:
                                    self.assertRegex(out, line)
                                    self.assertIn("solving again without presolve", out)
                                elif redundant == "1" or alone:
                                    self.assertRegex(out, line)
                                    self.assertFalse(solved_without_presolve(out))

    def test_parallel_carry_out_slack4620(self):
        """T-0873 (MILP_PARALLEL_CARRY_OUT, on by default since T-0938; presolve fuzz scaled_slack 8670201 #4620): the
        parallel-row merge gives the dropped row's lower side back its rounding, but with the switch off (0) stores the
        sum rounded to nearest, 2.4e-8 inside the exact side; the presolved optimum 8.49e-6 (exact 4.12e-6) comes back
        OPTIMAL, with no WARNING. With the switch (nothing set, or 1) the side is the next double out: an optimum within
        the tolerance band, with the line that counts the sides (benchmarks/run.py reads it as parallel_carry_out). The
        same at 1 and 4 threads, both modes."""
        line = r"(?m)^Parallel rows' given-back sides rounded outward \(MILP_PARALLEL_CARRY_OUT; .*\): [1-9]\d*$"
        opt, band = 4.116997679169752e-06, -6.729689474295254e-05  # exact optimum; exact optimum with rows relaxed 1e-6
        arm64 = platform.machine() in ("arm64", "aarch64")
        for on in (None, "0", "1"):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    switches = {} if on is None else {"MILP_PARALLEL_CARRY_OUT": on}
                    with self.subTest(switches=switches, mode=mode, threads=threads):
                        out = run("t0873_slack4620.mps", ["--threads", threads, *mode], switches)
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        if on != "0":
                            self.assertGreaterEqual(objective, band - 1e-9)
                            self.assertLessEqual(objective, opt + 1e-6)
                            self.assertRegex(out, line)
                        else:
                            self.assertNotIn("MILP_PARALLEL_CARRY_OUT", out)
                            if arm64:  # documents the case: a later cure elsewhere may drop it
                                self.assertAlmostEqual(objective, 8.489909723e-06, delta=1e-12)

    def test_farkas_inf_floor_copyb(self):
        """T-0894 (MILP_FARKAS_INF_FLOOR, off; T-0880): adversary copyb 8510011 #1924, #8388 and #9796, feasible LPs of
        two near-copy equations answered INFEASIBLE without presolve (#8388 and #9796 with it too). The ray's A^T y on a
        column with an infinite side is above its rounding bound but under the noise floor 1e-13 (1 + sum |a y|)
        (#1924: +1.9995e-13, exact, floor 3e-13; #8388: 5.28e-11, floor 5.3e-11), so the check charges the column at
        max(1, |x|) and accepts the ray; on #1924 and #9796 the widened re-solve of MILP_FARKAS_TOL ends UNBOUNDED and is
        closed as infeasible all the same. MILP_FARKAS_INF_FLOOR refuses such a ray: right (#8388: OPTIMAL in the band of
        the 1e-6 tolerance) or NUMERIC, with the line that counts it (benchmarks/run.py: inf_floor_certain). #1924 with
        presolve is UNBOUNDED, another fault (T-0880), and is left out here."""
        line = (r"(?m)^Farkas rays at infinite sides over the whole solve \(MILP_FARKAS_INF_FLOOR; every LP of the solve, "
                r"sub-MIPs included\): (\d+) ray columns certain by their rounding bound alone$")
        # exact optimum, and the optimum with rows and bounds relaxed by 1e-6 (tools/adversary's oracle)
        cases = {"1924": (-4.7605728821218744e16, -4.760619481153766e16), "8388": (3052896.2255464518, 2147175.5615791674),
                 "9796": (-652962184253.3639, -17756380335783.027)}
        floor = {"MILP_FARKAS_INF_FLOOR": "1"}
        arm64 = platform.machine() in ("arm64", "aarch64")
        for case, (opt, band) in cases.items():
            for args in (["--no-presolve"],) if case == "1924" else (["--no-presolve"], []):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(case=case, args=args, mode=mode, threads=threads):
                            out = run(f"t0894_copyb{case}.mps", ["--threads", threads, *args, *mode], floor)
                            status, objective = answer(out)
                            self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                            if status == "OPTIMAL":
                                self.assertGreaterEqual(objective, band - 1e-9 * abs(band))
                                self.assertLessEqual(objective, opt + 1e-6 * abs(opt))
                            m = re.search(line, out)
                            self.assertIsNotNone(m)
                            self.assertGreater(int(m.group(1)), 0)
        for case in cases:
            with self.subTest(case=case, switches="none"):
                out = run(f"t0894_copyb{case}.mps", ["--threads", "1", "--deterministic", "--no-presolve"], {})
                self.assertNotIn("MILP_FARKAS_INF_FLOOR", out)
                if arm64:  # the wrong answer with the switch off; a later cure elsewhere may drop it
                    self.assertEqual(answer(out)[0], "INFEASIBLE")

    def test_answer_repair_chain(self):
        """T-0825 (MILP_ANSWER_REPAIR, 1 by default since T-0938 with MILP_SINGLETON_OUT=1; T-0718's chain 71803 #820 and
        7242 #1128): with MILP_SINGLETON_OUT=1 the wide column of a singleton row comes back on the double outside the
        row's quotient and misses the row by 1.2e-6, in terms below 2^34: OPTIMAL with a WARNING without the repair (0).
        With the repair (nothing set, 1, 2) the point is moved to the double inside: OPTIMAL, the same optimum, no
        WARNING, and the line that counts it (benchmarks/run.py reads it as answer_repair)."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for case, opt in ((820, -1331250.1807408708), (1128, -539882.7524038461)):
            for repair in (None, "0", "1", "2"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        switches = {} if repair is None else {"MILP_ANSWER_REPAIR": repair}
                        with self.subTest(case=case, switches=switches, mode=mode, threads=threads):
                            out = run(f"t0825_chain{case}.mps", ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            self.assertAlmostEqual(objective, opt, delta=1e-6 * abs(opt))
                            if repair != "0":
                                self.assertNotIn("WARNING: the returned point misses", out)
                                if arm64:
                                    self.assertRegex(out, r"(?m)^Repair of the returned point \(MILP_ANSWER_REPAIR\): "
                                                          r"1 tried, 1 taken; ")
                            else:
                                self.assertNotIn("MILP_ANSWER_REPAIR", out)
                                if arm64:  # documents the case: a later cure elsewhere may drop it
                                    self.assertRegex(out, r"WARNING: the returned point misses [12] rows? by more than 1e-6")

    def test_answer_repair_lost_optimum(self):
        """T-0825 (MILP_ANSWER_REPAIR, 1 by default since T-0938; the chain family, seed 8251 #2044): the presolved search
        has lost the optimum and ends with a bound above it, and only the row that its point misses makes the answer
        NUMERIC (arm64). No singleton row's bound was moved, so the value 1 leaves the point alone: the wrong optimum is
        not returned as OPTIMAL. (The value 2, a measuring aid, mends the point and returns it.)"""
        opt = -503951.60625
        for switches in ({}, {"MILP_SINGLETON_OUT": "0"}, {"MILP_ANSWER_REPAIR": "1", "MILP_SINGLETON_OUT": "1"}):
            with self.subTest(switches=switches):
                out = run("t0825_chain2044.mps", ["--threads", "1", "--deterministic", "--verbosity", "2"], switches)
                status, objective = answer(out)
                if status == "OPTIMAL":  # a later cure of the presolve's fault
                    self.assertAlmostEqual(objective, opt, delta=1e-6 * abs(opt))
                else:
                    self.assertEqual(status, "NUMERIC")
                self.assertIn("(MILP_ANSWER_REPAIR): 0 tried, 0 taken", out)

    def test_answer_repair_forced_row(self):
        """T-0825 (MILP_ANSWER_REPAIR, 1 by default since T-0938; the chain family, seed 8256 #5194): presolve forces a row
        whose slack is under the rounding of its activity (T-0706) and loses the optimum, OPTIMAL -14028991.14 for
        -14029024.14 (arm64, default settings before T-0830). With MILP_SINGLETON_OUT=1 the point misses a row as well:
        NUMERIC. The value 1 leaves such a point alone, also where a singleton row's bound was moved. With
        MILP_FORCING_EXACT=1 the optimum is not lost, and the repair returns it. The arms "0" and "1" hold the other
        switches of T-0830 at their defaults before it; None is the program as shipped, nothing set."""
        opt, switches = -14029024.1359127, {"MILP_ANSWER_REPAIR": "1", "MILP_SINGLETON_OUT": "1"}
        arm64 = platform.machine() in ("arm64", "aarch64")
        for exact in (None, "0", "1"):
            with self.subTest(forcing_exact=exact):
                arm = {} if exact is None else {**BEFORE_T0830, **switches, "MILP_FORCING_EXACT": exact}
                out = run("t0825_chain5194.mps", ["--threads", "1", "--deterministic", "--verbosity", "2"], arm)
                status, objective = answer(out)
                if exact != "0" or status == "OPTIMAL":  # (OPTIMAL without it: a later cure of the presolve's fault)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, opt, delta=1e-6 * abs(opt))
                else:
                    self.assertEqual(status, "NUMERIC")
                if arm64 and exact is not None:  # documents the case
                    self.assertIn("1 tried, 1 taken; " if exact == "1" else
                                  "0 tried, 0 taken; presolve forced 1 row only by the slack in doubles", out)

    def test_forcing_exact_chain(self):
        """T-0706 (MILP_FORCING_EXACT, on by default since T-0830; T-0693's chain family, seed 7, reduced): a row's
        slack is under the rounding of its own activity (a side of 7e8 to 9e9), the row reads as forcing and presolve
        fixes its columns where one of them has room: INFEASIBLE for the optimum 0 (911), OPTIMAL 1 for 0 (981) and
        -5901367.417 for -5901374.4169 (1742) at the defaults before T-0830 (arm64; v0.7.1 and later). With the switch
        the answer is the optimum at 1 and 4 threads, both modes, with the line that counts the rows decided otherwise
        (benchmarks/run.py reads it as forcing_exact). The arms "0" and "1" hold the other switches of T-0830 at their
        defaults before it; unset (None) is the program as shipped since T-0830."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for case, opt, wrong in ((911, 0.0, None), (981, 0.0, 1.0), (1742, -5901374.4169324, -5901367.4169324)):
            for on in (None, "0", "1"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        switches = {} if on is None else {**BEFORE_T0830, "MILP_FORCING_EXACT": on}
                        with self.subTest(case=case, switches=switches, mode=mode, threads=threads):
                            out = run(f"t0706_chain{case}.mps", ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            if on != "0":
                                self.assertEqual(status, "OPTIMAL")
                                self.assertAlmostEqual(objective, opt, delta=1e-6 * max(1.0, abs(opt)))
                                self.assertRegex(out, r"(?m)^Forcing rows decided by the slack under their rounding "
                                                      r"\(MILP_FORCING_EXACT; .*\): [1-9]\d*$")
                            else:
                                self.assertNotIn("MILP_FORCING_EXACT", out)
                                if arm64:  # documents the case: a later cure elsewhere may drop it
                                    self.assertEqual(status, "INFEASIBLE" if wrong is None else "OPTIMAL")
                                    if wrong is not None:
                                        self.assertAlmostEqual(objective, wrong, delta=1e-6 * max(1.0, abs(wrong)))

    def test_row_infeas_abs_forced(self):
        """T-0726 (MILP_ROW_INFEAS_ABS, on by default since T-0938; T-0683's presolve fuzz, reduced, and a model built
        on it): a row missed by 5 at a side of 6.3e6 passes propagation's infeasibility test (1e-6 of the side), reads
        as forcing and is removed. Without the switch (0) presolve alone then gives no right verdict
        (MILP_PRESOLVE_ONLY); the full solve is INFEASIBLE all the same, for `ray` after a second solve without
        presolve. With nothing set, or 1, presolve finds the row infeasible: no second solve, and the line that counts
        the rows (benchmarks/run.py reads it as row_infeas_abs)."""
        second = "re-solving without presolve"
        for model in ("t0726_forced.mps", "t0726_ray.mps"):
            for on in (None, "0", "1"):
                switches = {} if on is None else {"MILP_ROW_INFEAS_ABS": on}
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(model=model, switches=switches, mode=mode, threads=threads):
                            out = run(model, ["--threads", threads, *mode], switches)
                            self.assertEqual(answer(out), ("INFEASIBLE", None))
                            if on != "0":
                                self.assertNotIn(second, out)
                                self.assertRegex(out, r"(?m)^Rows infeasible by the absolute tolerance only "
                                                      r"\(MILP_ROW_INFEAS_ABS; .*\): 1$")
                            else:
                                self.assertNotIn("MILP_ROW_INFEAS_ABS", out)
                                self.assertEqual(second in out, model == "t0726_ray.mps")
                alone = answer(run(model, ["--threads", "1"], {**switches, "MILP_PRESOLVE_ONLY": "1"}))[0]
                self.assertEqual(alone == "INFEASIBLE", on != "0", (model, on, alone))

    def test_subst_exact_cancelled_data(self):
        """T-0750 (MILP_SUBST_EXACT, off): T-0749's chain of equations with P = 2^25 leaves a coefficient of 2^-50, and
        x = 3 v a cost of 2^-44, each the only thing that bounds or prices its column. Presolve takes both as round-off
        and the answer was OPTIMAL 0. With the switch they stay, and a line counts them (benchmarks/run.py reads it as
        subst_exact). Without it the chain ends NUMERIC since T-0723 (no LP proves the 0), the cost's case OPTIMAL 0."""
        for model, opt in (("t0750_chain2_k25.mps", -1.0), ("t0750_cost44.mps", -1.5)):
            for on in (None, "0", "1"):
                switches = {} if on is None else {"MILP_SUBST_EXACT": on}
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(model=model, switches=switches, mode=mode, threads=threads):
                            out = run(model, ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            chain_off = model == "t0750_chain2_k25.mps" and on != "1"
                            self.assertEqual(status, "NUMERIC" if chain_off else "OPTIMAL")
                            if on == "1":
                                self.assertAlmostEqual(objective, opt, delta=1e-6)
                                self.assertRegex(out, r"(?m)^Cancelled coefficients and costs kept as data "
                                                      r"\(MILP_SUBST_EXACT; .*\): 1$")
                            else:
                                self.assertNotIn("MILP_SUBST_EXACT", out)
                                self.assertEqual(objective, 0.0)  # documents the case: a later cure may drop it

    def test_subst_roundoff_near_ray(self):
        """T-0861 (MILP_SUBST_ROUNDOFF, on by default since T-0867; unbounded_random_near_rays 8510101 #2156): a second
        substitution leaves 1.1e-13 c3 of 29.5 - 29.5, round-off that the first one made and a cancellation magnified to
        some 17 ulps. Kept as data (MILP_SUBST_ROUNDOFF=0) the row reads c3 = 0, and the answer is OPTIMAL 0 for -2^46
        (arm64). With the switch it goes, and a line counts it (benchmarks/run.py reads it as subst_roundoff)."""
        sys.path[:0] = [os.path.join(SOURCE, "benchmarks")]
        try:
            import run as bench
        finally:
            del sys.path[:1]
        line = r"(?m)^Cancelled coefficients taken at their exact values \(MILP_SUBST_ROUNDOFF; .*\): ([1-9]\d*)$"
        opt = -2.0 ** 46
        for on in (None, "0", "1"):
            switches = {} if on is None else {"MILP_SUBST_ROUNDOFF": on}
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    with self.subTest(switches=switches, mode=mode, threads=threads):
                        out = run("t0861_near_ray2156.mps", ["--threads", threads, *mode], switches)
                        status, objective = answer(out)
                        if on != "0":
                            self.assertEqual(status, "OPTIMAL")
                            self.assertAlmostEqual(objective, opt, delta=-1e-6 * opt)
                            m = re.search(line, out)
                            self.assertIsNotNone(m)
                            with tempfile.TemporaryDirectory() as tmp:
                                log = pathlib.Path(tmp) / "log"
                                log.write_text(out)
                                self.assertEqual(bench.log_stats(log).get("subst_roundoff"), int(m.group(1)))
                        else:
                            self.assertNotIn("(MILP_SUBST_ROUNDOFF;", out)

    def test_cost_cancel_round_prod2_23(self):
        """T-0946 (MILP_COST_CANCEL_ROUND, off; the adversary's prod2:1:23): two aggregations leave a cost of -0.2 out of
        terms of 2^45 as -0.203125, within the 1e-14 band, and it goes: OPTIMAL -20 for -25. With the switch it stays (the
        steps' rounding is 0.0031), at MILP_SUBST_EXACT 0 and 1, with the line that counts it (benchmarks/run.py reads it
        as cost_cancel_round)."""
        sys.path[:0] = [os.path.join(SOURCE, "benchmarks")]
        try:
            import run as bench
        finally:
            del sys.path[:1]
        line = (r"(?m)^Costs cancelled or kept by their steps' rounding, not the 1e-14 band \(MILP_COST_CANCEL_ROUND; "
                r"every presolve of the solve, sub-MIPs included\): ([1-9]\d*)$")
        for exact in (None, "1"):
            for on in (None, "0", "1"):
                switches = {} if on is None else {"MILP_COST_CANCEL_ROUND": on}
                if exact is not None:
                    switches["MILP_SUBST_EXACT"] = exact
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(switches=switches, mode=mode, threads=threads):
                            out = run("t0946_prod2_23.mps", ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            if on != "1":
                                self.assertEqual(objective, -20.0)
                                self.assertNotIn("MILP_COST_CANCEL_ROUND", out)
                                continue
                            self.assertAlmostEqual(objective, -25.0, delta=1e-6)
                            m = re.search(line, out)
                            self.assertIsNotNone(m)
                            with tempfile.TemporaryDirectory() as tmp:
                                log = pathlib.Path(tmp) / "log"
                                log.write_text(out)
                                self.assertEqual(bench.log_stats(log).get("cost_cancel_round"), int(m.group(1)))

    def test_free_cols(self):
        """T-1369 (MILP_FREE_COLS, 3 since T-1389): two free columns f and g with the same rows whose costs agree in the
        decimals (-99.9 + 100.2 and 0.3) and differ by 2.8e-15 in the doubles, a ray of the stored model, and an equation
        x - y - 1000 z = 0 with x and y free. No OPTIMAL at 0 or with bit 1 alone; with bit 2 the optimum 5.55
        (0.3 and 5.25), with the line that counts both rules (benchmarks/run.py reads it as free_pivots and free_pairs).
        Without presolve neither rule acts, whatever the switch; the LP's tolerance decides the answer there."""
        sys.path[:0] = [os.path.join(SOURCE, "benchmarks")]
        try:
            import run as bench
        finally:
            del sys.path[:1]
        for value, pivots, pairs in ((None, 1, 1), ("0", 0, 0), ("1", 1, 0), ("2", 0, 1), ("3", 1, 1)):
            switches = {} if value is None else {"MILP_FREE_COLS": value}
            for mode in ([], ["--deterministic"], ["--no-presolve"]):
                for threads in ("1", "4"):
                    with self.subTest(switches=switches, mode=mode, threads=threads):
                        out = run("t1369_free_cols.mps", ["--threads", threads, *mode], switches)
                        status, objective = answer(out)
                        off = mode == ["--no-presolve"]
                        if off:
                            pass
                        elif pairs:
                            self.assertEqual(status, "OPTIMAL")
                            self.assertAlmostEqual(objective, 5.55, delta=1e-6)
                        else:
                            self.assertNotEqual(status, "OPTIMAL")
                        if off or not pivots + pairs:
                            self.assertNotIn("MILP_FREE_COLS", out)
                            continue
                        with tempfile.TemporaryDirectory() as tmp:
                            log = pathlib.Path(tmp) / "log"
                            log.write_text(out)
                            stats = bench.log_stats(log)
                        self.assertEqual((stats.get("free_pivots"), stats.get("free_pairs")), (pivots, pairs))

    def test_coef_tight_round_cover(self):
        """T-1089 (MILP_COEF_TIGHT_ROUND, on since T-1092; T-1086's witness, two binaries): with 0 y's coefficient 2^37 is
        tightened to 1.37e-6 less than the gap: OPTIMAL 14 for 5. By default 5, the row written as >= or negated as <=,
        with the line that counts the steps (benchmarks/run.py reads it as coef_tight_round).
        tests/test_coef_tight_round.cpp has the rest."""
        sys.path[:0] = [os.path.join(SOURCE, "benchmarks")]
        try:
            import run as bench
        finally:
            del sys.path[:1]
        line = (r"(?m)^Coefficient tightenings kept from rounding below their gap \(MILP_COEF_TIGHT_ROUND; every presolve "
                r"of the solve, sub-MIPs included\): ([1-9]\d*)$")
        with tempfile.TemporaryDirectory() as tmp:
            for sense, sign in (("G", ""), ("L", "-")):
                model = os.path.join(tmp, f"cover_{sense}.mps")
                pathlib.Path(model).write_text(
                    f"NAME cover\nROWS\n N OBJ\n {sense} r\nCOLUMNS\n M0 'MARKER' 'INTORG'\n y OBJ 5\n"
                    f" y r {sign}137438953472.0\n x OBJ 9\n x r {sign}4.04\n M1 'MARKER' 'INTEND'\n"
                    f"RHS\n RHS r {sign}4.05323929\nBOUNDS\n BV BND y\n BV BND x\nENDATA\n")
                for on in (None, "0", "1"):
                    with self.subTest(sense=sense, on=on):
                        out = run(model, ["--threads", "1"], {} if on is None else {"MILP_COEF_TIGHT_ROUND": on})
                        if on == "0":
                            self.assertEqual(answer(out), ("OPTIMAL", 14.0))
                            self.assertNotIn("MILP_COEF_TIGHT_ROUND", out)
                            continue
                        self.assertEqual(answer(out), ("OPTIMAL", 5.0))
                        m = re.search(line, out)
                        self.assertIsNotNone(m)
                        log = pathlib.Path(tmp) / "log"
                        log.write_text(out)
                        self.assertEqual(bench.log_stats(log).get("coef_tight_round"), int(m.group(1)))

    def test_copy_diff_count_lines(self):
        """T-0860 (MILP_COPY_DIFF, T-0851, and MILP_COPY_DIFF_LAST, both off): the solve-level lines that count the rows
        each step replaced over every presolve of the solve, which a flip's evidence reads (planner, 12-20), and
        benchmarks/run.py's keys copy_diff and copy_diff_last. A line is there only where its step acted. The answers are
        tests/test_unbounded_original.cpp's."""
        sys.path[:0] = [os.path.join(SOURCE, "benchmarks")]
        try:
            import run as bench
        finally:
            del sys.path[:1]
        lines = {"MILP_COPY_DIFF": r"(?m)^Near copies of an equation replaced by their exact difference "
                                   r"\(MILP_COPY_DIFF; every presolve of the solve, sub-MIPs included\): ([1-9]\d*)$",
                 "MILP_COPY_DIFF_LAST": r"(?m)^Last-bit copies of an equation replaced by the one term they differ in "
                                        r"\(MILP_COPY_DIFF_LAST; every presolve of the solve, sub-MIPs included\): "
                                        r"([1-9]\d*)$"}
        keys = {"MILP_COPY_DIFF": "copy_diff", "MILP_COPY_DIFF_LAST": "copy_diff_last"}
        for model, switch in (("t0860_copy_diff_1200.lp", "MILP_COPY_DIFF"),
                              ("t0860_copy_last_1245.lp", "MILP_COPY_DIFF_LAST")):
            for on in (None, "0", "1"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        switches = {} if on is None else {switch: on}
                        with self.subTest(model=model, switches=switches, mode=mode, threads=threads):
                            out = run(model, ["--threads", threads, *mode], switches)
                            other = "MILP_COPY_DIFF" if switch == "MILP_COPY_DIFF_LAST" else "MILP_COPY_DIFF_LAST"
                            self.assertIsNone(re.search(lines[other], out))
                            if on != "1":
                                self.assertIsNone(re.search(lines[switch], out))
                                continue
                            m = re.search(lines[switch], out)
                            self.assertIsNotNone(m)
                            with tempfile.TemporaryDirectory() as tmp:
                                log = pathlib.Path(tmp) / "log"
                                log.write_text(out)
                                stats = bench.log_stats(log)
                            self.assertEqual(stats.get(keys[switch]), int(m.group(1)))
                            self.assertNotIn(keys[other], stats)

    def test_vi_count_lines(self):
        """T-0967 (MILP_VI_AGG, 1 by default since T-1210, and MILP_VI_PROP, off): the solve-level lines that count what
        merged variable bounds and the propagation with variable implications did over every presolve of the solve, per
        level, and benchmarks/run.py's keys for them. The model's optimum is by enumeration. A line is there only with its
        switch: each alone is run with the two that are on by default (MILP_VI_BINARY_EARLY too, T-1210) at 0."""
        sys.path[:0] = [os.path.join(SOURCE, "benchmarks")]
        try:
            import run as bench
        finally:
            del sys.path[:1]
        agg = ("vi_agg_rows", "vi_agg_gone", "vi_agg_bin_rows", "vi_agg_bin_gone")
        prop = ("vi_prop_fixed", "vi_prop_bounds", "vi_prop_obj", "vi_prop_conflicts")
        early = ("vi_early_rows", "vi_early_gone", "vi_early_entries")  # T-1046, the same model's b0 and b1
        off = {"MILP_VI_AGG": "0", "MILP_VI_BINARY_EARLY": "0"}
        for switches, keys, first, want in (
                ({}, (*agg, *early), "vi_agg_first", (5, 10, 0, 0, 2, 2, 2)),
                (off, (), None, ()), ({**off, "MILP_VI_PROP": "0"}, (), None, ()),
                ({**off, "MILP_VI_AGG": "1"}, agg, "vi_agg_first", (5, 10, 0, 0)),
                ({**off, "MILP_VI_AGG": "2"}, agg, "vi_agg_first", (5, 10, 2, 2)),
                ({**off, "MILP_VI_BINARY_EARLY": "1"}, early, None, (2, 2, 2)),  # twice two rows of two entries for one of 3
                ({"MILP_VI_BINARY_EARLY": "1", "MILP_VI_AGG": "2"}, agg, "vi_agg_first", (5, 10, 2, 2)),
                ({**off, "MILP_VI_PROP": "1"}, prop, "vi_prop_first", (3, 0, 0, 0)),
                ({**off, "MILP_VI_PROP": "3"}, prop, "vi_prop_first", (3, 0, 0, 4))):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    with self.subTest(switches=switches, mode=mode, threads=threads):
                        out = run("t0967_vi_bounds.lp", ["--threads", threads, *mode], switches)
                        self.assertEqual(answer(out), ("OPTIMAL", -8.0))
                        with tempfile.TemporaryDirectory() as tmp:
                            log = pathlib.Path(tmp) / "log"
                            log.write_text(out)
                            stats = bench.log_stats(log)
                        got = {k: v for k, v in stats.items() if k.startswith("vi_")}
                        self.assertEqual(got, {**dict(zip(keys, want)), **({first: list(want[:4])} if first else {})})

    def test_fixed_value_err_iint(self):
        """T-0756 (MILP_FIXED_VALUE_ERR, on by default since T-0830; the adversary's family iint, seed 6839, T-0683's
        round 12): a continuous column is fixed at a rounded value, the row it leaves becomes a singleton, and its
        column's bound cuts the optimum off, which the rounding is worth there: OPTIMAL -15703 for -15727 (2447) and
        -7131 for -7152 (6724) at the defaults before T-0830, -3313 for -3330 (7199) with MILP_FIXED_SIDE_EXACT=1
        (arm64). With the switch the answer is the optimum, 7199's NUMERIC as without either switch (its point misses a
        row in doubles), with the line that counts the fixed columns (benchmarks/run.py reads it as fixed_value_err).
        The arms "0" and "1" hold the other switches of T-0830 at their defaults before it; unset (None) has them at
        today's."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for case, opt, wrong in ((2447, -15727.0, {"0": -15703.0, "1": -15703.0}), (6724, -7152.0, {"0": -7131.0, "1": -7131.0}),
                                 (7199, -3330.0, {"0": -3330.0, "1": -3313.0})):
            for on in (None, "0", "1"):
                for early in ("0", "1"):
                    for mode in ([], ["--deterministic"]):
                        for threads in ("1", "4"):
                            switches = {} if on is None else {**BEFORE_T0830, "MILP_FIXED_VALUE_ERR": on}
                            switches["MILP_FIXED_SIDE_EXACT"] = early
                            with self.subTest(case=case, switches=switches, mode=mode, threads=threads):
                                out = run(f"t0756_iint{case}.mps", ["--threads", threads, *mode], switches)
                                status, objective = answer(out)
                                if on != "0":
                                    self.assertIn(status, ("OPTIMAL", "NUMERIC") if case == 7199 else ("OPTIMAL",))
                                    self.assertAlmostEqual(objective, opt, delta=1e-6 * abs(opt))
                                    self.assertRegex(out, r"(?m)^Fixed columns' own rounding errors taken into their rows "
                                                          r"\(MILP_FIXED_VALUE_ERR; .*\): [1-9]\d*$")
                                else:
                                    self.assertNotIn("MILP_FIXED_VALUE_ERR", out)
                                    if arm64:  # documents the case: a later cure elsewhere may drop it
                                        self.assertAlmostEqual(objective, wrong[early], delta=1e-6 * abs(opt))

    def test_coef_err_range_ratio(self):
        """T-0772 (MILP_COEF_ERR_RANGE, on by default since T-0830; T-0756's adversary run, family ratio, seed 7562,
        #6025): a substitution
        rounds a coefficient while its column has its whole range, 2^28, and the row keeps 1.9e-7 for it after it has
        fixed the column at -698.6, where it is 5e-13. MILP_FIXED_VALUE_ERR=1 takes that into row 0, 2^24 times: a side
        0.255 too far out, a point that misses the row, and the solve without presolve that follows says INFEASIBLE
        (arm64). With both switches the answer is the optimum, as without either, with the line that counts the records
        (benchmarks/run.py reads it as coef_err_range), and nothing is solved again. The arms "0" and "1" hold the other
        switches of T-0830 at their defaults before it; unset (None) has them at today's, and there
        MILP_SINGLETON_OUT=1 (the default since T-0938) moves a bound outward, the presolved point misses the row by
        2.4e-6 and the solve without presolve ends NUMERIC: INFEASIBLE, wrong, without MILP_FARKAS_FREE_TOL=1."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        opt = 4915970552628356.0
        for value in ("0", "1"):
            for on in (None, "0", "1"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        switches = {} if on is None else {**BEFORE_T0830, "MILP_COEF_ERR_RANGE": on}
                        switches["MILP_FIXED_VALUE_ERR"] = value
                        with self.subTest(switches=switches, mode=mode, threads=threads):
                            out = run("t0772_ratio6025.mps", ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            if on != "0":
                                self.assertRegex(out, r"(?m)^Rows' rounding errors less by their columns' present bounds "
                                                      r"\(MILP_COEF_ERR_RANGE; .*\): [1-9]\d*$")
                            else:
                                self.assertNotIn("MILP_COEF_ERR_RANGE", out)
                            if on is None and value == "1":
                                self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                                switches["MILP_SINGLETON_OUT"] = "0"
                                out = run("t0772_ratio6025.mps", ["--threads", threads, *mode], switches)
                                status, objective = answer(out)
                            if on != "0" or value == "0":
                                self.assertEqual(status, "OPTIMAL")
                                self.assertAlmostEqual(objective, opt, delta=1e-9 * opt)
                                self.assertFalse(solved_without_presolve(out))
                            elif arm64:  # documents the case; T-0701's cure, on since T-0938, leaves no claim
                                self.assertEqual(status, "NUMERIC")
                                switches["MILP_FARKAS_FREE_TOL"] = "0"
                                self.assertEqual(solve("t0772_ratio6025.mps", ["--threads", threads, *mode], switches)[0],
                                                 "INFEASIBLE")

    def test_implied_margin_integer(self):
        """T-0729 (MILP_IMPLIED_MARGIN, off; T-0728's ratio family, seed 11, #19235, and T-0683's iint family, seed
        6839, #5471): propagation's bound of a continuous column is taken at an integer next to it and loses its
        rounding margin, 5e-5 and 5.7e4 here. The exact bound lies beyond the integer and the optimum is cut off:
        OPTIMAL -168 for -24576 and -12962 for -12991 at default settings (arm64). With the switch the answer is the
        optimum at 1 and 4 threads, both modes, with the line that counts the bounds (benchmarks/run.py reads it as
        implied_margin)."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for model, opt, wrong in (("t0729_ratio19235.mps", -24576.0, -168.0), ("t0729_iint5471.mps", -12991.0, -12962.0)):
            for on in (None, "0", "1"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        switches = {} if on is None else {"MILP_IMPLIED_MARGIN": on}
                        with self.subTest(model=model, switches=switches, mode=mode, threads=threads):
                            out = run(model, ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            if on == "1":
                                self.assertAlmostEqual(objective, opt, delta=1e-6 * abs(opt))
                                self.assertRegex(out, r"(?m)^Implied bounds not taken at the integer next to them "
                                                      r"\(MILP_IMPLIED_MARGIN; .*\): [1-9]\d*$")
                            else:
                                self.assertNotIn("MILP_IMPLIED_MARGIN", out)
                                if arm64:  # documents the case: a later cure elsewhere may drop it
                                    self.assertAlmostEqual(objective, wrong, delta=1e-6 * abs(wrong))

    def test_node_lp_cap_farkas_tol_resolve_conflict239(self):
        """T-0591 (search fuzz conflict 5910005 #239, the forced-cap arm: MILP_NODE_LP_CAP=1e-9,
        MILP_NODE_LP_CAP_MIN=2000, MILP_LMIP=0). Node 2's LP ended on a ray that proves infeasibility only within the
        tolerance; its widened re-solve (DualSimplex::farkas_tol_resolve) stopped at the node cap after 0 iterations,
        was taken as Infeasible, and the node holding the optimum -8.00000068061 was closed: OPTIMAL -4.933542991 at
        1 thread, seed 0, both modes (arm64). A re-solve stopped at the cap now stops the LP at the cap (requeued,
        then branched without it). Seed 0 reaches the capped paths (the count line); seed 1 may close at the root.
        The count is asserted in deterministic mode only (T-0679): in the default mode at 2 threads the threads' timing
        decides whether the optimum, which meets the root bound and ends the search, is found before an LP is capped."""
        for mode in ([], ["--deterministic"]):
            for threads in ("1", "2"):
                for seed in ("0", "1"):
                    with self.subTest(mode=mode, threads=threads, seed=seed):
                        args = ["--no-presolve", "--node-limit", "20000", "--threads", threads, "--seed", seed, *mode]
                        out = run("t0591_conflict239.mps", args,
                                  {"MILP_LMIP": "0", "MILP_NODE_LP_CAP": "1e-9", "MILP_NODE_LP_CAP_MIN": "2000"})
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, -8.00000068061, delta=1e-6)
                        if seed == "0" and mode:
                            self.assertRegex(out, r"(?m)^Node LP caps \(MILP_NODE_LP_CAP, sub-MIPs included\): capped "
                                                  r"[1-9]")

    def test_side_nearest_tight_row9309(self):
        """T-0611 (MILP_SIDE_NEAREST, on): scaled tight_row 6030003 #9309 (T-0603's fuzz pair; T-0610), a row r0 at
        1.5e6 whose side a substitution moves (the count line: 1). SCIP exact on this model (presolve off): optimum
        -0.0248466590917, band optimum (rows and bounds relaxed by 1e-6) -0.0252538845426, which av1 (cost -406.9)
        reaches through r0's 1e-6. With the switch (unset or 1) the answer is -0.02484870077 in the default mode (in
        band, 2.04e-6 below the optimum) and -0.02484670077 deterministic (right); with =0, -0.02485174628 in every mode
        (in band, 5.1e-6 below), on arm64. Each point meets every row within 2.5e-8 (exact arithmetic), so every arm is
        asserted in band: OPTIMAL, no better than the band's optimum and no worse than the optimum (2e-6 relative)."""
        opt, band = -0.0248466590917, -0.0252538845426
        for on in (None, "1", "0"):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    switches = {} if on is None else {"MILP_SIDE_NEAREST": on}
                    with self.subTest(switches=switches, mode=mode, threads=threads):
                        out = run("t0611_tight_row9309.mps", ["--threads", threads, *mode], switches)
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        self.assertGreaterEqual(objective, band - 1e-12)
                        self.assertLessEqual(objective, opt + 2e-6 * abs(opt))
                        if on != "0":
                            self.assertRegex(out, r"(?m)^Substituted sides stored nearest the exact side "
                                                  r"\(MILP_SIDE_NEAREST; .*\): [1-9]\d*$")
                        else:
                            self.assertNotIn("MILP_SIDE_NEAREST", out)

    def test_holds_exact_near_parallel(self):
        """T-0660 (MILP_HOLDS_EXACT, off): two generated models with nearly parallel rows, all integers.
        t0660_near_parallel4381: the unscaled model of near_parallel 6550002 #4381 (T-0658). Exact optimum and band
        optimum (rows and bounds relaxed by 1e-6; SCIP exact) 144.2587983. At default settings the presolved search's
        root vertex, refused there (integers within 1.3e-7), is taken by MILP_INT_SLACK_ORIG's check of the original
        rows, whose plain sum puts r5 exactly on its side -53185928706.66474; its exact miss is 1.10e-6, and the answer
        138.2561049 is WRONG by the band (arm64: both modes, 1 and 4 threads, seeds 1-5).
        t0660_near_parallel5716: the scaled model of near_parallel 6600003 #5716 (the presolve fuzz). Exact optimum and
        band optimum -73.2562934778; at default settings -78.2562935 from a point that misses r2 by 2.9e-6 (the plain
        sum: 0).
        With the switch on the checks measure the miss error-free too: the optimum, OPTIMAL, and refusals counted.
        Pinned on arm64: the old answer with the switch off, NUMERIC since T-0670 (the answer check sees the miss) and
        OPTIMAL before, and the count with it on; the optimum with the switch on everywhere."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for model, optimum, old in (("t0660_near_parallel4381.mps", 144.2587983, 138.2561049),
                                    ("t0660_near_parallel5716.mps", -73.2562935, -78.2562935)):
            for on in (None, "1"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        switches = {} if on is None else {"MILP_HOLDS_EXACT": on}
                        with self.subTest(model=model, switches=switches, mode=mode, threads=threads):
                            out = run(model, ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            if on or arm64:
                                self.assertEqual(status, "OPTIMAL" if on else "NUMERIC")
                            self.assertEqual(search_answer(out)[0], "OPTIMAL")
                            if on:
                                self.assertAlmostEqual(objective, optimum, delta=1e-6)
                                if arm64 and mode:  # the count depends on time without --deterministic (T-0842)
                                    self.assertRegex(out, r"(?m)^Points refused by the rows' exact miss \("
                                                          r"MILP_HOLDS_EXACT; .*\): [1-9]\d* that the plain sum takes")
                            else:
                                self.assertNotIn("MILP_HOLDS_EXACT", out)
                                if arm64:
                                    self.assertAlmostEqual(objective, old, delta=1e-6)

    def test_holds_exact_keeps_refused_point(self):
        """T-0673 (MILP_HOLDS_EXACT=2, off): the point postsolve refuses by the rows' exact miss stands behind a bounded
        re-solve without presolve. t0495_near_parallel4189_perturbed: the presolved search finds the optimum -17.2562254
        in 161 nodes (deterministic, 1 thread), its point misses r2 by 2.98e-3 exactly, and with MILP_HOLDS_EXACT=1 the
        re-solve ran to the time limit with no point. With =2: that objective as NUMERIC within seconds (or proven).
        Not at 2 and 4 deterministic threads: there the presolved search refuses its points itself (a row missed by
        0.378) and ends at the time limit with no point, whatever the switch.
        The two models of test_holds_exact_near_parallel keep their optima with =2."""
        line = (r"(?m)^Re-solves beside a refused point \(MILP_HOLDS_EXACT=2; .*\): (\d+) \(optimum (\d+), .*\); the "
                r"refused point returned (\d+)$")
        arm64 = platform.machine() in ("arm64", "aarch64")
        for mode, threads in (([], "1"), ([], "2"), ([], "4"), (["--deterministic"], "1")):
            with self.subTest(mode=mode, threads=threads):
                out = run("t0495_near_parallel4189_perturbed.mps", ["--threads", threads, *mode],
                          {"MILP_HOLDS_EXACT": "2"})
                status, objective = answer(out)
                self.assertIn(status, ("NUMERIC", "OPTIMAL"))
                self.assertIsNotNone(objective)
                self.assertAlmostEqual(objective, -17.2562254, delta=1e-5)
                self.assertRegex(out, line)
                if arm64 and mode:
                    self.assertGreaterEqual(int(re.search(line, out).group(1)), 1)
        for model, optimum in (("t0660_near_parallel4381.mps", 144.2587983),
                               ("t0660_near_parallel5716.mps", -73.2562935)):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    with self.subTest(model=model, mode=mode, threads=threads):
                        status, objective = solve(model, ["--threads", threads, *mode], {"MILP_HOLDS_EXACT": "2"})
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, optimum, delta=1e-6)

    def test_accept_exact_near_parallel5953(self):
        """T-0663 (MILP_ACCEPT_EXACT=3; T-0662's scaled near_parallel 6550002 #5953): exact optimum -12.8276973118
        (s 66 525239 75, p 671104128, q 671073086, y 94), which the lattice pair finds at the root. Its r1 sum has
        terms of 8.6e13 and misses by 1.15e-4 in double arithmetic, by 0 exactly. Before T-0663, postsolve judged it by
        the double sum and dropped it, and the re-solve without presolve had no answer before the limit. The node LP
        points (p and q at their bounds, y 96) miss r1 exactly by 2.1e-3, and the search refused them over and over.
        Now postsolve keeps the point, and each such node is split as before only within its worker's budget
        (MILP_ACCEPT_EXACT_SPLITS, 100) and given up after it, so the run stops at its node limit with the optimum
        (only exact integrality of 2^-27 p rules out the LP's region, so no LP bound proves it). With nothing
        set (or =1) the answer is -17.95877624 on arm64 (wrong; tests/data/fuzz_known_wrong.txt), NUMERIC since T-0670
        (test_answer_exact_known_wrong below), OPTIMAL before. Here we check only that the switch's log lines do not
        appear then. Linux x86-64 answers -12.82769735: the same point with y at 94 + 1.5e-8 (within the integrality
        tolerance; the objective is -2.5655 y + 228.33), so the objective is checked to 1e-6, which tells it from every
        wrong answer (-17.96, -20.52)."""
        for mode in ([], ["--deterministic"]):
            for threads in ("1", "2"):
                with self.subTest(mode=mode, threads=threads):
                    out = run("t0663_near_parallel5953.mps", ["--node-limit", "2000", "--threads", threads, *mode],
                              {"MILP_ACCEPT_EXACT": "3"})
                    status, objective = answer(out)
                    self.assertIn(status, ("NODE_LIMIT", "OPTIMAL", "NUMERIC"))
                    self.assertAlmostEqual(objective, -12.8276973118, delta=1e-6)
                    if mode:  # the count depends on time without --deterministic (T-0842)
                        self.assertRegex(out, r"(?m)^Postsolved solution misses the original problem by .* exactly: kept "
                                              r"\(MILP_ACCEPT_EXACT=3\)$")
                        self.assertRegex(out, r"(?m); [1-9]\d* nodes split on such a point within their worker's budget "
                                              r"\(MILP_ACCEPT_EXACT_SPLITS\); [1-9]\d* nodes given up on such a point$")
        out = run("t0663_near_parallel5953.mps", ["--node-limit", "2000", "--threads", "1", "--deterministic"], {})
        self.assertNotIn("MILP_ACCEPT_EXACT", out)

    def test_answer_exact_known_wrong(self):
        """T-0665 (MILP_ANSWER_EXACT, 3 by default since T-0670; T-0664): two known wrong answers whose points the
        solver accepts by its double sums (within their rounding allowance) and that miss a row by more than 1e-6
        exactly, at the fuzz's settings (1 thread, deterministic). Scaled near_parallel 6550002 #5953 (with presolve):
        with =0 OPTIMAL -17.95877624 on arm64, its point misses r1 (largest term 1.38e14) by 2.15e-3 exactly and by
        1.15e-4 in double arithmetic (exact optimum -12.8276973118; tests/data/fuzz_known_wrong.txt). Scaled
        near_parallel 6600003 #7051 without presolve (T-0660): with =0 OPTIMAL -5.579207395, r12 (largest term 6.32e11)
        missed by 5.72e-6 exactly, by 0 in double arithmetic. With =1 the warning names the row and the status stays;
        with =2, and with =3 or nothing set (T-0668: the row has a term of 2^34 or more), the status is NUMERIC; the
        objective printed, Work and Nodes are those of =0. =4 (T-0682) is as =3, its own class empty."""
        for model, args, row, miss in (("t0663_near_parallel5953.mps", [], "r1", 2.15e-3),
                                       ("t0665_near_parallel7051.mps", ["--no-presolve"], "r12", 5.72e-6)):
            base = ["--threads", "1", "--deterministic", *args]
            off = run(model, base, {"MILP_ANSWER_EXACT": "0"})
            self.assertNotIn("MILP_ANSWER_EXACT", off)
            status0 = answer(off)[0]
            objective0 = re.search(r"(?m)^Objective: (\S+)$", off).group(1)
            for value, switches in (("3", {}), *((v, {"MILP_ANSWER_EXACT": v}) for v in ("1", "2", "3", "4"))):
                with self.subTest(model=model, value=value, switches=switches):
                    out = run(model, base, switches)
                    others = (", none of the others by more than 1e-6 plus 4 ulp of its largest term"
                              if value == "4" else "")
                    warn = re.search(r"(?m)^WARNING: the returned point misses 1 row by more than 1e-6 in exact "
                                     r"arithmetic \(MILP_ANSWER_EXACT\): worst (\S+) by (\S+), by \S+ in double "
                                     r"arithmetic, largest term ([^\s;]+)%s$"
                                     % (r"; 1 of them with a term of 2\^34 or more" + others if value >= "3" else ""),
                                     out)
                    self.assertIsNotNone(warn)
                    self.assertEqual(warn.group(1), row)
                    self.assertAlmostEqual(float(warn.group(2)), miss, delta=0.01 * miss)
                    self.assertGreaterEqual(float(warn.group(3)), 2.0 ** 34)
                    self.assertEqual(answer(out)[0], status0 if value == "1" else "NUMERIC")
                    self.assertEqual(re.search(r"(?m)^Objective: (\S+)$", out).group(1), objective0)
                    for line in ("Work", "Nodes"):
                        self.assertEqual(re.search(r"(?m)^%s: .*$" % line, out).group(0),
                                         re.search(r"(?m)^%s: .*$" % line, off).group(0))
                    status = "%s -> NUMERIC" % status0 if value != "1" and status0 != "NUMERIC" else status0
                    self.assertRegex(out, r"(?m)^Exact check of the returned point \(MILP_ANSWER_EXACT=%s\): \d+ rows? "
                                          r"with a term of 2\^34 or more, 1 row and 0 column bounds missed by more "
                                          r"than 1e-6, worst row miss [^\s;,]+%s; integer columns rounded "
                                          r"\(MILP_ANSWER_EXACT_ROUND\): [^;]*; status %s; \S+s$"
                                     % (value, ANSWER_EXACT_4_NONE if value == "4" else "", status))
            self.assertEqual(status0, "OPTIMAL")

    def test_answer_exact_large_term(self):
        """T-0668 (MILP_ANSWER_EXACT=3, the default since T-0670): NUMERIC only where a missed row has a term of 2^34
        or more at the point. The known wrong answers of near_parallel (T-0665; #5953 and #7051 without presolve: the
        test above) have one: NUMERIC as with =2. Five right or in-band answers of the residue miss a row by 1.00e-6 to
        1.08e-6, its largest term at most 2e9: NUMERIC with =2, OPTIMAL with the warning with =3. MILP_ANSWER_EXACT=4
        (T-0682) gives =3's status on all of them: the five misses are within 1e-6 plus 4 ulp of that term. Objective,
        Nodes and Work are those of =0. On arm64 each case is as listed; elsewhere the search may return another point,
        and the status has to agree with what the warning says of it. #3709 runs on arm64 only: on x86 its solve runs to the
        time limit, and a solve the clock stops does not repeat its Work. #5985 has its bad point with MILP_INC_ORIG=0 and
        MILP_CUT_OFF_KEEP=0 only: with either default (since T-1092, since T-1389) the answer is a point at the same
        objective that misses nothing. #7051 has its bad point with MILP_BLOCK_SPLIT=0 only: solved block by block (the
        default since T-1289) its point misses nothing."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        residue = ["--gap", "0", "--abs-gap", "1e-9", "--node-limit", "20000", "--no-presolve"]
        for model, args, large in (("t0660_near_parallel4381.mps", [], True),
                                   ("t0660_near_parallel5716.mps", [], True),
                                   ("t0665_near_parallel7051.mps", [], True),
                                   ("t0668_near_parallel3709.mps", [], True),
                                   ("t0668_near_parallel11379.mps", [], True),
                                   ("t0668_near_parallel5985.mps", ["--threads", "4"], True),
                                   ("t0668_lift_round296.mps", residue, False),
                                   ("t0668_lift_round5863.mps", residue, False),
                                   ("t0668_sparsify6453.mps", residue, False),
                                   ("t0668_sparsify9031.mps", residue, False),
                                   ("t0668_substitution11088.mps", residue, False)):
            if "3709" in model and not arm64:
                continue
            with self.subTest(model=model):
                base = ["--threads", "1", "--deterministic", *args]
                plain = ({"MILP_INC_ORIG": "0", "MILP_CUT_OFF_KEEP": "0"} if "5985" in model else
                         {"MILP_BLOCK_SPLIT": "0"} if "7051" in model else {})
                off, two, three, four = (run(model, base, {**plain, **env}) for env in (
                    {"MILP_ANSWER_EXACT": "0"}, {"MILP_ANSWER_EXACT": "2"}, {}, {"MILP_ANSWER_EXACT": "4"}))
                if plain and arm64:
                    held = run(model, base, {})
                    self.assertEqual(answer(held)[0], "OPTIMAL")
                    self.assertAlmostEqual(answer(held)[1], -1.76704286 if "5985" in model else -4.1271439, delta=1e-7)
                    self.assertNotIn("WARNING", held)
                for line in ("Objective", "Work", "Nodes"):
                    want = re.search(r"(?m)^%s: .*$" % line, off).group(0)
                    self.assertEqual(re.search(r"(?m)^%s: .*$" % line, two).group(0), want)
                    self.assertEqual(re.search(r"(?m)^%s: .*$" % line, three).group(0), want)
                    self.assertEqual(re.search(r"(?m)^%s: .*$" % line, four).group(0), want)
                warn = re.search(r"(?m)^WARNING: the returned point misses \d+ rows? by more than 1e-6 in exact "
                                 r"arithmetic \(MILP_ANSWER_EXACT\): .*; (\d+|none) of them with a term of 2\^34 or "
                                 r"more$", three)
                status = [answer(out)[0] for out in (off, two, three)]
                if arm64:
                    self.assertIsNotNone(warn)
                    self.assertEqual(warn.group(1), "1" if large else "none")
                    self.assertEqual(status, ["OPTIMAL", "NUMERIC", "NUMERIC" if large else "OPTIMAL"])
                    self.assertEqual(answer(four)[0], status[2])
                else:  # the rounded point's warnings count too (MILP_ANSWER_EXACT_ROUND, on since T-0675)
                    warns = re.findall(r"(?m)^WARNING: .*\(MILP_ANSWER_EXACT(?:_ROUND)?\): .*; (\d+|none) of them with a "
                                       r"term of 2\^34 or more$", three)
                    self.assertEqual(status[1], "NUMERIC" if warns else status[0])
                    self.assertEqual(status[2], "NUMERIC" if any(w != "none" for w in warns) else status[0])

    def test_answer_exact_rounded_products(self):
        """T-0682 (MILP_ANSWER_EXACT=4, off): 12 pairs of fixed integers, (10 + 2^-30) (2^30 + 960) - 10737427841 each,
        and a binary Z in one row <= 0; min Z is 1. Every product is 10737427841 in doubles and 8.94e-7 more exactly, so
        the double sum of the row at Z = 0 is 0 and the exact one 1.0729e-5. Its terms (1.07e10) are below 2^34: with
        nothing set (3) the status stays OPTIMAL 0 with the warning; the miss is above 1e-6 plus 4 ulp of the largest
        term (8.63e-6): with 4 NUMERIC, the objective 0 and the search unchanged, the row named. Since T-0830
        (MILP_FIXED_SIDE_EXACT=2 the default; 1 alike) the row's side is the fixed columns' exact sum and the answer is
        the optimum 1 with no warning, with and without presolve: the three arms run with the defaults before T-0830,
        and the default is an arm of its own."""
        model = "t0682_rounded_products.mps"
        for args in ([], ["--no-presolve"]):
            with self.subTest(args=args):
                base = ["--threads", "1", "--deterministic", *args]
                now = run(model, base, {})
                self.assertEqual(answer(now), ("OPTIMAL", 1.0))
                self.assertNotIn("WARNING: the returned point misses", now)
                off, three, four = (run(model, base, {**BEFORE_T0830, **env}) for env in (
                    {"MILP_ANSWER_EXACT": "0"}, {}, {"MILP_ANSWER_EXACT": "4"}))
                for line in ("Objective", "Work", "Nodes"):
                    want = re.search(r"(?m)^%s: .*$" % line, off).group(0)
                    self.assertEqual(re.search(r"(?m)^%s: .*$" % line, three).group(0), want)
                    self.assertEqual(re.search(r"(?m)^%s: .*$" % line, four).group(0), want)
                self.assertEqual([answer(out) for out in (off, three, four)],
                                 [("OPTIMAL", 0.0), ("OPTIMAL", 0.0), ("NUMERIC", 0.0)])
                warning = (r"(?m)^WARNING: the returned point misses 1 row by more than 1e-6 in exact arithmetic "
                           r"\(MILP_ANSWER_EXACT\): worst R by 1\.073e-05, by 0 in double arithmetic, largest term "
                           r"1\.07e\+10; none of them with a term of 2\^34 or more")
                self.assertRegex(three, warning + r"$")
                self.assertRegex(four, warning + r", 1 of the others by more than 1e-6 plus 4 ulp of its largest term "
                                                 r"\(worst R by 1\.073e-05\)$")
                self.assertRegex(four, r"(?m)^Exact check of the returned point \(MILP_ANSWER_EXACT=4\): 0 rows with a "
                                       r"term of 2\^34 or more, 1 row and 0 column bounds missed by more than 1e-6, worst "
                                       r"row miss 1\.073e-05, 1 row and 0 column bounds without a term of 2\^34 missed by "
                                       r"more than 1e-6 plus 4 ulp(; integer columns rounded [^;]*)?; status OPTIMAL -> "
                                       r"NUMERIC; \S+s$")

    def test_answer_exact_round(self):
        """T-0671 (MILP_ANSWER_EXACT_ROUND, on by default since T-0675): scaled near_parallel 6600002 #6744 without
        presolve, a wrong answer whose point meets every row because integer p3 is 5.4e-7 off its integer; with it
        rounded r2, a row of integer columns only with terms of 4.8e10, is missed by 9.1e-5. With nothing set: NUMERIC;
        with the switch at 0 (MILP_ANSWER_EXACT=3 alone): OPTIMAL, the objective, Work and Nodes the same. With
        MILP_ANSWER_EXACT=0 the switch prints nothing. On arm64 as listed; elsewhere the search may return another
        point, and the status has to agree with the warning."""
        base = ["--threads", "1", "--deterministic", "--no-presolve"]
        model = "t0671_near_parallel6744.mps"
        off, alone, three, both = (run(model, base, env) for env in (
            {"MILP_ANSWER_EXACT": "0"}, {"MILP_ANSWER_EXACT": "0", "MILP_ANSWER_EXACT_ROUND": "1"},
            {"MILP_ANSWER_EXACT_ROUND": "0"}, {}))
        self.assertNotIn("MILP_ANSWER_EXACT", off)
        self.assertNotIn("MILP_ANSWER_EXACT", alone)
        self.assertNotIn("MILP_ANSWER_EXACT_ROUND", three)
        self.assertEqual(answer(alone)[0], answer(off)[0])
        if answer(off)[0] != "TIME_LIMIT":  # a solve the clock stops does not repeat its Work
            for line in ("Objective", "Work", "Nodes"):
                want = re.search(r"(?m)^%s: .*$" % line, off).group(0)
                for out in (alone, three, both):
                    self.assertEqual(re.search(r"(?m)^%s: .*$" % line, out).group(0), want)
        count = re.search(r"(?m)^Exact check of the returned point \(MILP_ANSWER_EXACT=3\): .*; integer columns rounded "
                          r"\(MILP_ANSWER_EXACT_ROUND\): (\d+) off by more than 1e-9, the largest distance (\S+), (\d+) "
                          r"rows? and \d+ column bounds? missed by more than 1e-6, worst row miss (\S+), its largest term "
                          r"\S+; status (.*); \S+s$", both)
        self.assertIsNotNone(count)
        warn = re.search(r"(?m)^WARNING: with its integer columns rounded the returned point misses 1 row by more than "
                         r"1e-6 in exact arithmetic \(MILP_ANSWER_EXACT_ROUND\): worst (\S+) by (\S+), largest term "
                         r"(\S+), moved most by (\S+) \((\S+) off its integer\); 1 of them with a term of 2\^34 or more$",
                         both)
        if platform.machine() in ("arm64", "aarch64"):
            self.assertEqual([answer(out)[0] for out in (off, three, both)], ["OPTIMAL", "OPTIMAL", "NUMERIC"])
            self.assertIsNotNone(warn)
            self.assertEqual((warn.group(1), warn.group(4)), ("r2", "p3"))
            self.assertAlmostEqual(float(warn.group(2)), 9.1e-5, delta=2e-6)
            self.assertAlmostEqual(float(warn.group(5)), 5.4e-7, delta=1e-8)
            self.assertEqual(count.group(5), "OPTIMAL -> NUMERIC")
        elif warn:
            self.assertEqual(answer(both)[0], "NUMERIC")

    def test_answer_exact_gate_models(self):
        """T-0665: the gate's models (2 threads, deterministic, 300 nodes) meet every row and bound exactly within
        1e-6 and have no term of 2^34 at the point: with nothing set (3) or MILP_ANSWER_EXACT=1 to 4 only the count
        line, the status and every other line as with =0."""
        for model in ("cflp_medium_1.mps", "gap_medium_1.mps"):
            path = os.path.join("..", "..", "..", "benchmarks", "instances", model)
            base = ["--threads", "2", "--deterministic", "--node-limit", "300"]
            off = run(path, base, {"MILP_ANSWER_EXACT": "0"})
            for value, switches in (("3", {}), *((v, {"MILP_ANSWER_EXACT": v}) for v in ("1", "2", "3", "4"))):
                with self.subTest(model=model, value=value, switches=switches):
                    out = run(path, base, switches)
                    lines = [l for l in out.splitlines() if "MILP_ANSWER_EXACT" in l]
                    self.assertEqual(len(lines), 1)
                    self.assertRegex(lines[0], r"^Exact check of the returned point \(MILP_ANSWER_EXACT=%s\): 0 rows "
                                               r"with a term of 2\^34 or more, 0 rows and 0 column bounds missed by "
                                               r"more than 1e-6, worst row miss 0%s; integer columns rounded "
                                               r"\(MILP_ANSWER_EXACT_ROUND\): \d+ off by more than 1e-9, the largest "
                                               r"distance \S+, 0 rows and 0 column bounds missed by more than 1e-6, "
                                               r"worst row miss 0, its largest term 0%s; status \S+; \S+s$"
                                     % (value, *[ANSWER_EXACT_4_NONE if value == "4" else ""] * 2))
                    for line in ("Status", "Objective", "Bound", "Nodes", "LP iterations", "Work"):
                        self.assertEqual(re.search(r"(?m)^%s: .*$" % line, out).group(0),
                                         re.search(r"(?m)^%s: .*$" % line, off).group(0))

    def test_sb_abs_bound_case_b(self):
        """T-0722 (MILP_SB_ABS_BOUND=1, the default since then, so it runs with nothing set): an outside review's model,
        min -2^-8 x - 2^48 y with y <= 2 x and y <= 2 - 2 x (binaries), and three siblings with other costs, one of
        them maximized. The optimum is x = 1, y = 0. With the switch at 0 both children of the root got the bound 0,
        parent plus gain rounded at the size of y's cost, and the first point, 0, was called OPTIMAL (arm64; since
        v0.17.1). It takes --no-presolve, no cuts and no heuristics, each switched off once per process."""
        bare = {"MILP_NO_" + k: "1" for k in ("CUTS", "DIVE", "FP", "SUBMIP", "FJ", "ROOT_LNS", "LOCALSEARCH")}
        with tempfile.TemporaryDirectory() as tmp:
            for y_exp, x_exp, sense in ((48, -8, 1), (50, -4, -1), (52, -2, 1), (44, -14, 1)):
                path = os.path.join(tmp, "case_%d_%d.lp" % (y_exp, -x_exp))
                with open(path, "w") as f:
                    f.write("%s\n obj: %+.17g x %+.17g y\nSubject To\n a: y - 2 x <= 0\n b: y + 2 x <= 2\nBounds\n"
                            " 0 <= x <= 1\n 0 <= y <= 1\nGeneral\n x y\nEnd\n"
                            % ("Minimize" if sense > 0 else "Maximize", -sense * 2.0 ** x_exp, -sense * 2.0 ** y_exp))
                for mode in ([], ["--deterministic"]):
                    with self.subTest(y_exp=y_exp, x_exp=x_exp, mode=mode):
                        args = ["--no-presolve", "--threads", "1", *mode]
                        self.assertEqual(solve(path, args, bare), ("OPTIMAL", -sense * 2.0 ** x_exp))
                        if platform.machine() in ("arm64", "aarch64"):  # the old behaviour
                            self.assertEqual(solve(path, args, {**bare, "MILP_SB_ABS_BOUND": "0"}), ("OPTIMAL", 0.0))

    def test_primal_cycle_exit_near_parallel6939(self):
        """T-0666 (MILP_PRIMAL_CYCLE_EXIT, the default since T-0672, so it runs with nothing set): scaled near_parallel
        6650001 #6939, exact optimum 125.364134888 (tests/exact_optimum.hpp). After presolve's coefficient
        tightening, the primal simplex cycles in the first LP of the root cut loop: two pivots with zero steps, the
        second into a basis that the factorization finds singular and takes back. With the switch at 0 only a limit
        ends it (arm64: at any time limit). By default the LP is given up and the search finds the optimum in about a second. Other platforms may not reach the cycle: the count line is
        asserted on arm64 only, the answer everywhere."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        model = "t0666_near_parallel6939.mps"
        for mode in ([], ["--deterministic"]):
            for threads in ("1", "2", "4"):
                with self.subTest(mode=mode, threads=threads):
                    out = run(model, ["--threads", threads, *mode], {})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, 125.364134888, delta=1e-6)
                    if arm64 and mode:  # the count depends on time without --deterministic (T-0842)
                        self.assertRegex(out, r"(?m)^Primal simplex cycles stopped \(MILP_PRIMAL_CYCLE_EXIT; .*\): "
                                              r"[1-9]\d*$")
        out = run(model, ["--threads", "1", "--deterministic", "--work-limit", "2e8"],
                  {"MILP_PRIMAL_CYCLE_EXIT": "0", "MILP_BLOCK_SPLIT": "0"})
        self.assertNotIn("MILP_PRIMAL_CYCLE_EXIT", out)
        if arm64:  # the old behaviour: the LP cycles into the work limit (the block split would leave its point)
            self.assertEqual(answer(out), ("ITERATION_LIMIT", None))

    def test_gap_open_tight_row683(self):
        """T-0707: the final polish moves the objective by 0.0167 after the search has closed its gap: at a requested
        1e-6 the answer stays OPTIMAL at a gap of 7.1e-5, with a warning and the gap reached in the Gap line; at 1e-2
        neither is there. Other platforms may end at another gap: the lines must say what the numbers say."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for gap in (1e-6, 1e-2):
            with self.subTest(gap=gap):
                out = run("t0162_tight_row683.mps", ["--threads", "1", "--deterministic", "--gap", str(gap)], {})
                status, objective = answer(out)
                self.assertEqual(status, "OPTIMAL")
                bound = float(re.search(r"^Bound: (\S+)", out, re.M).group(1))
                reached = abs(objective - bound) / abs(objective)
                warn = re.search(r"(?m)^WARNING: the gap reached is (\S+), above the requested (\S+):", out)
                line = re.search(r"(?m)^Gap: \d+\.\d{4}%(?: \((\S+), above the requested (\S+)\))?$", out)
                self.assertIsNotNone(line)
                self.assertEqual(warn is not None, reached > gap)
                self.assertEqual(line.group(1) is not None, reached > gap)
                if warn:
                    self.assertEqual(warn.groups(), line.groups())
                    self.assertAlmostEqual(float(warn.group(1)), reached, delta=1e-3 * reached + 1e-10)
                    self.assertEqual(float(warn.group(2)), gap)
                if arm64:
                    self.assertEqual(warn is not None, gap == 1e-6)

    def test_soft_grid_presolved_bound(self):
        """T-0734: the presolved search proves the optimum 0.15, its point misses the model by 8.2e-6, and the solve
        again without presolve ends on the certificate of MILP_SOFT_GRID=2 (the default since T-0802, so it runs with
        nothing set too) with the bound 0.149994. The answer, with the higher of the two bounds, was refused as
        NUMERIC. With MILP_SB_PROOF=2 or MILP_OBJ_STEP=4 (the step 0.01) the second solve closes before it asks the
        certificate, and with MILP_INC_ORIG=1 the first one refuses the point and there is no second (the defaults since
        T-1092 and T-1317): all 0 here."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        plain = {f"MILP_NO_{k}": "1" for k in ("CUTS", "NODECUTS", "DIVE", "FP", "SUBMIP", "FJ", "ROOT_LNS", "LOCALSEARCH")}
        plain.update(MILP_SB_PROOF="0", MILP_INC_ORIG="0", MILP_OBJ_STEP="0")
        for mode in ("0", "2", None):
            with self.subTest(soft_grid=mode):
                out = run("t0734_presolved_bound.mps", ["--threads", "1", "--deterministic", "--gap", "1e-4"],
                          {**plain, **({} if mode is None else {"MILP_SOFT_GRID": mode})})
                status, objective = answer(out)
                self.assertEqual(status, "OPTIMAL")
                self.assertAlmostEqual(objective, 0.15, delta=1e-6)
                bound = float(re.search(r"^Bound: (\S+)", out, re.M).group(1))
                self.assertTrue(0.15 * (1 - 1e-4) - 1e-9 <= bound <= 0.15 + 1e-9, bound)
                if arm64:  # elsewhere the search may take another way
                    self.assertIn("re-solving without presolve", out)
                    raised = re.search(r"^Soft grid: the answer .*\(the certificate's 0\.149994, without it 0\.15, .*: checked$",
                                       out, re.M)
                    self.assertEqual(raised is not None, mode != "0")

    def test_assign_enum_generated(self):
        """T-0740: fully linked assignments of 5 to 8 with costs of 0 to 100, the rows and columns in a random order. The
        optima are from the price of every permutation. MILP_ASSIGN_ENUM=1 (the default since T-0802, so it runs with
        nothing set too) enumerates the permutations: no node, no LP. With 0 there is no word of it."""
        def model(n, seed):
            rng = random.Random(seed)
            cells = list(itertools.product(range(n), repeat=2))
            pairs = [(p, q) for p, q in itertools.combinations(cells, 2) if p[0] != q[0] and p[1] != q[1]]
            cost = {c: rng.randint(0, 100) for c in [*cells, *pairs]}
            rows = [([c for c in cells if c[k] == v], None) for k in (0, 1) for v in range(n)]
            rows += [([(min(x, z), max(x, z)) for z in cells if z[k] == v and z[1 - k] != x[1 - k]], x)
                     for x in cells for k in (0, 1) for v in range(n) if v != x[k]]
            columns = list(cost)
            rng.shuffle(rows)
            rng.shuffle(columns)
            entries = {c: [] for c in columns}
            for i, (terms, x) in enumerate(rows):
                for c in terms:
                    entries[c].append((i, 1))
                if x is not None:
                    entries[x].append((i, -1))
            text = ["NAME assign", "ROWS", " N OBJ", *(f" E R{i}" for i in range(len(rows))), "COLUMNS", " M 'MARKER' 'INTORG'"]
            for j, c in enumerate(columns):
                text += [f" X{j} OBJ {cost[c]}", *(f" X{j} R{i} {v}" for i, v in entries[c])]
            text += [" N 'MARKER' 'INTEND'", "RHS", *(f" b R{i} 1" for i, (_, x) in enumerate(rows) if x is None), "BOUNDS"]
            return "\n".join([*text, *(f" UP b X{j} 1" for j in range(len(columns))), "ENDATA", ""])

        for n, seed, optimum, data in ((5, 131, 479, "371adca56179"), (6, 137, 695, "d81720f7e571"),
                                       (7, 139, 808, "5c65d1581efe"), (8, 149, 1128, "d5e12378da8d")):
            text = model(n, seed)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest()[:12], data, "this Python's random draws another model")
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "assign.mps")
                with open(path, "w") as f:
                    f.write(text)
                for mode in (["--threads", "1", "--deterministic"], ["--threads", "2"]):
                    with self.subTest(n=n, mode=mode):
                        out = run(path, mode, {"MILP_ASSIGN_ENUM": "1"})
                        self.assertEqual(answer(out), ("OPTIMAL", optimum))
                        self.assertEqual(float(re.search(r"^Bound: (\S+)", out, re.M).group(1)), optimum)
                        self.assertIn("Detector MILP_ASSIGN_ENUM=1 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                                      "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", out)
                        self.assertRegex(out, r"(?m)^Nodes: 0\nLP iterations: 0$")
                        self.assertNotIn("\nRoot LP: ", out)
                if n == 5:  # at a cap nothing is proven: the ordinary solve goes on and proves the optimum
                    out = run(path, ["--threads", "1", "--deterministic"],
                              {"MILP_ASSIGN_ENUM": "1", "MILP_DEBUG_ASSIGN_ENUM_STATES": "20"})
                    self.assertEqual(answer(out), ("OPTIMAL", optimum))
                    self.assertIn("recognized 1, constructed 1, budget_exhausted 1, accepted 0, fallbacks 1, ", out)
                    self.assertIn("\nRoot LP: ", out)
                unset = run(path, ["--threads", "1", "--deterministic"], {})
                self.assertEqual(answer(unset), ("OPTIMAL", optimum))
                self.assertIn("Detector MILP_ASSIGN_ENUM=1 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                              "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", unset)
                off = run(path, ["--time-limit", "0.2"], {"MILP_ASSIGN_ENUM": "0"})
                self.assertNotIn("ssignment enumeration", off)
                self.assertNotIn("ASSIGN_ENUM", off)
        out = run("t0734_presolved_bound.mps", [], {"MILP_ASSIGN_ENUM": "1"})  # not such a model: said so, and no more
        self.assertIn("Detector MILP_ASSIGN_ENUM=1 (whole solve): attempts 1, early_rejects 1, recognized 0, constructed 0, "
                      "budget_exhausted 0, accepted 0, fallbacks 0, ", out)

    def test_cut_pack_generated(self):
        """T-0741: the most disjoint nonempty cuts of a graph, in S interchangeable slots: per slot a paid column x <= the
        sum of its edge columns, y = u XOR v by four rows for each edge, a vertex fixed at 0; per edge the equation sum of
        its y + slack = 1. Each slot names the vertices its own way, the rows and columns are in a random order, half of the
        rows times -1. The optima are from every side of the vertices and a recursion edge by edge, at most S. With
        MILP_CUT_PACK=1 (the default since T-0898, so it runs with nothing set too) the search over the cuts proves them:
        no node, no LP. A cap goes to the ordinary solve with the best packing as its start. With 0 there is no word of
        it."""
        def model(n, edges, slots, seed):
            rng = random.Random(seed)
            cost, rows = {}, []  # rows: (lower side or None, upper side or None, {column: coefficient})

            def le(terms, side):  # sum of terms <= side, as it is or times -1
                rows.append((None, side, terms) if rng.random() < 0.5 else (-side, None, {c: -v for c, v in terms.items()}))

            for s in range(slots):
                name = rng.sample(range(n), n)
                cost[("x", s)] = -1
                for v in range(n):
                    cost[("v", s, name[v])] = 0
                rows.append((0, 0, {("v", s, name[rng.randrange(n)]): 1}))
                act = {("x", s): 1}
                for e, (a, b) in enumerate(edges):
                    y, u, w = ("y", s, e), ("v", s, name[a]), ("v", s, name[b])
                    cost[y], act[y] = 0, -1
                    for cy, cu, cw, side in ((-1, 1, -1, 0), (-1, -1, 1, 0), (1, -1, -1, 0), (1, 1, 1, 2)):
                        le({y: cy, u: cu, w: cw}, side)
                le(act, 0)
            for e in range(len(edges)):
                cost[("s", e)] = 0
                rows.append((1, 1, {("s", e): 1, **{("y", s, e): 1 for s in range(slots)}}))
            columns = list(cost)
            rng.shuffle(columns)
            rng.shuffle(rows)
            entries = {c: [] for c in columns}
            for i, (_, _, terms) in enumerate(rows):
                for c, v in terms.items():
                    entries[c].append((i, v))
            kind = lambda lo, hi: "E" if lo == hi else "L" if lo is None else "G"  # noqa: E731
            text = ["NAME cutpack", "ROWS", " N OBJ", *(f" {kind(lo, hi)} R{i}" for i, (lo, hi, _) in enumerate(rows)),
                    "COLUMNS", " M 'MARKER' 'INTORG'"]
            for j, c in enumerate(columns):
                text += [f" X{j} OBJ {cost[c]}", *(f" X{j} R{i} {v}" for i, v in sorted(entries[c]))]
            text += [" N 'MARKER' 'INTEND'", "RHS", *(f" b R{i} {hi if lo is None else lo}" for i, (lo, hi, _) in
                                                     enumerate(rows) if (hi if lo is None else lo)), "BOUNDS"]
            return "\n".join([*text, *(f" UP b X{j} 1" for j in range(len(columns))), "ENDATA", ""])

        def most(n, edges, slots):
            cuts = {sum(1 << e for e, (a, b) in enumerate(edges) if (a in w) != (b in w))
                    for k in range(n + 1) for w in itertools.combinations(range(n), k)} - {0}
            memo = {}

            def best(left):  # the lowest edge left: in no cut, or in one that only edges left make
                if left not in memo:
                    low = left & -left
                    memo[left] = 0 if not left else max([best(left & ~low)] +
                                                        [1 + best(left & ~c) for c in cuts if c & low and c & left == c])
                return memo[left]
            return min(slots, best((1 << len(edges)) - 1))

        petersen = [(i, (i + 1) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)] + \
                   [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
        grid = [(4 * r + c, 4 * r + c + 1) for r in range(3) for c in range(3)] + \
               [(4 * r + c, 4 * r + c + 4) for r in range(2) for c in range(4)]
        multi = [(0, 2), (4, 8), (4, 8), (4, 7), (2, 7), (0, 3), (0, 5), (2, 4), (2, 8), (0, 1), (4, 6), (7, 8), (4, 7), (6, 8)]
        for name, n, edges, slots, seed, optimum, data in (
                ("petersen", 10, petersen, 6, 7411, 4, "201c3d31a252"),
                ("cycle", 7, [(i, (i + 1) % 7) for i in range(7)], 4, 7412, 3, "2b3fb8d10921"),
                ("two triangles", 6, [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)], 4, 7413, 2, "5a96f1419fd8"),
                ("grid", 12, grid, 8, 7414, 6, "f97943930cb2"),
                ("parallel edges, few slots", 9, multi, 6, 7416, 6, "ffc5b907e57e")):
            text = model(n, edges, slots, seed)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest()[:12], data, "this Python's random draws another model")
            self.assertEqual(most(n, edges, slots), optimum)
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "cutpack.mps")
                with open(path, "w") as f:
                    f.write(text)
                for mode in (["--threads", "1", "--deterministic"], ["--threads", "2"]):
                    with self.subTest(graph=name, mode=mode):
                        out = run(path, mode, {"MILP_CUT_PACK": "1"})
                        self.assertEqual(answer(out), ("OPTIMAL", -optimum))
                        self.assertEqual(float(re.search(r"^Bound: (\S+)", out, re.M).group(1)), -optimum)
                        self.assertIn("Detector MILP_CUT_PACK=1 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                                      "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", out)
                        self.assertRegex(out, r"(?m)^Nodes: 0\nLP iterations: 0$")
                        self.assertNotIn("\nRoot LP: ", out)
                if name == "two triangles":  # at a cap nothing is proven: the ordinary solve goes on and proves the optimum
                    out = run(path, ["--threads", "1", "--deterministic"],
                              {"MILP_CUT_PACK": "1", "MILP_DEBUG_CUT_PACK_SCANS": "1"})
                    self.assertEqual(answer(out), ("OPTIMAL", -optimum))
                    self.assertIn("recognized 1, constructed 1, budget_exhausted 1, accepted 0, fallbacks 1, ", out)
                    self.assertIn("\nRoot LP: ", out)
                unset = run(path, ["--threads", "1", "--deterministic"], {})
                self.assertEqual(answer(unset), ("OPTIMAL", -optimum))
                self.assertIn("Detector MILP_CUT_PACK=1 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                              "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", unset)
                off = run(path, ["--time-limit", "0.2"], {"MILP_CUT_PACK": "0"})
                self.assertNotIn("ut packing", off)
                self.assertNotIn("CUT_PACK", off)
        # Eight triangles at one vertex in nine slots: eight disjoint cuts (two edges of each triangle), and the search for
        # nine reaches the cap as shipped. The ordinary solve goes on from the greedy packing's point, within the limit.
        text = model(17, [e for i in range(8) for e in ((0, 2 * i + 1), (0, 2 * i + 2), (2 * i + 1, 2 * i + 2))], 9, 7417)
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest()[:12], "0a9a9ea5981a")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "windmill.mps")
            with open(path, "w") as f:
                f.write(text)
            out = run(path, ["--threads", "1", "--deterministic", "--time-limit", "1"], {"MILP_CUT_PACK": "1"})
            self.assertIn("Cut packing: the cap on cuts looked at, the ordinary solve goes on; best -8 (greedy 8), 65535 cuts, "
                          "2065535 looked at, ", out)
            self.assertIn("recognized 1, constructed 1, budget_exhausted 1, accepted 0, fallbacks 1, ", out)
            self.assertIn("\nRoot LP: ", out)
            status, objective = answer(out)
            self.assertIn(status, ("TIME_LIMIT", "OPTIMAL"))
            self.assertEqual(objective, -8)
            self.assertLessEqual(float(re.search(r"^Bound: (\S+)", out, re.M).group(1)), -8)
        out = run("t0734_presolved_bound.mps", [], {"MILP_CUT_PACK": "1"})  # not such a model: said so, and no more
        self.assertIn("Detector MILP_CUT_PACK=1 (whole solve): attempts 1, early_rejects 1, recognized 0, constructed 0, "
                      "budget_exhausted 0, accepted 0, fallbacks 0, ", out)

    def test_partition_max_generated(self):
        """T-0747: 7 to 17 items of a few types for bins of one size, one bin of another size in all models but one; the
        cost of an item is the load of its row over 5 in the bin where that is most. The rows and columns are in a random
        order. The optima are from all partitions, cut only where the cost so far reaches the best.
        MILP_PARTITION_MAX=1 (the default since T-0898, so it runs with nothing set too) enumerates the partitions: no
        node, no LP. With 0 there is no word of it."""
        def model(sizes, types, seed):
            rng = random.Random(seed)
            n, q = sum(sizes), len(sizes)
            kind = [rng.randrange(types) for _ in range(n)]
            between = [[rng.randint(0, 4) for _ in range(types)] for _ in range(types)]
            load = [[5 if i == j else between[kind[i]][kind[j]] for j in range(n)] for i in range(n)]
            cells = list(itertools.product(range(n), range(q)))
            rows = [("E", {(j, t): 1 for t in range(q)}, 1) for j in range(n)]
            rows += [("E", {(j, t): 1 for j in range(n)}, sizes[t]) for t in range(q)]
            rows += [("G", {i: 1, **{(j, t): -load[i][j] for j in range(n) if load[i][j]}}, -5) for i, t in cells]
            columns = [*cells, *range(n)]
            rng.shuffle(rows)
            rng.shuffle(columns)
            text = ["NAME bins", "ROWS", " N OBJ", *(f" {s} R{i}" for i, (s, _, _) in enumerate(rows)), "COLUMNS",
                    " M 'MARKER' 'INTORG'"]
            for real in (False, True):
                for j, c in enumerate(columns):
                    if real == isinstance(c, int):
                        text += [f" X{j} OBJ 1"] * real + [f" X{j} R{i} {r[c]}" for i, (_, r, _) in enumerate(rows) if c in r]
                text += [" N 'MARKER' 'INTEND'"] * (not real)
            text += ["RHS", *(f" b R{i} {b}" for i, (_, _, b) in enumerate(rows)), "BOUNDS"]
            return "\n".join([*text, *(f" UP b X{j} {20 if isinstance(c, int) else 1}" for j, c in enumerate(columns)),
                              "ENDATA", ""])

        for sizes, types, seed, optimum, data in (((3, 2, 2), 3, 211, 34, "6f6e35f78bd8"),
                                                  ((3, 3, 4, 3), 5, 223, 50, "be1bbe8e03be"),
                                                  ((4, 4, 4, 4), 6, 227, 78, "edd24943bead"),
                                                  ((4, 5, 4, 4), 7, 229, 114, "b6047b1d100c")):
            text = model(sizes, types, seed)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest()[:12], data, "this Python's random draws another model")
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "bins.mps")
                with open(path, "w") as f:
                    f.write(text)
                for mode in (["--threads", "1", "--deterministic"], ["--threads", "2"]):
                    with self.subTest(sizes=sizes, mode=mode):
                        out = run(path, mode, {"MILP_PARTITION_MAX": "1"})
                        self.assertEqual(answer(out), ("OPTIMAL", optimum))
                        self.assertEqual(float(re.search(r"^Bound: (\S+)", out, re.M).group(1)), optimum)
                        self.assertIn("Detector MILP_PARTITION_MAX=1 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                                      "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", out)
                        self.assertRegex(out, r"(?m)^Nodes: 0\nLP iterations: 0$")
                        self.assertNotIn("\nRoot LP: ", out)
                if len(sizes) == 3:  # at a cap nothing is proven: the ordinary solve goes on and proves the optimum
                    out = run(path, ["--threads", "1", "--deterministic"],
                              {"MILP_PARTITION_MAX": "1", "MILP_DEBUG_PARTITION_MAX_TRIALS": "10"})
                    self.assertEqual(answer(out), ("OPTIMAL", optimum))
                    self.assertIn("recognized 1, constructed 1, budget_exhausted 1, accepted 0, fallbacks 1, ", out)
                    self.assertIn("\nRoot LP: ", out)
                unset = run(path, ["--threads", "1", "--deterministic"], {})
                self.assertEqual(answer(unset), ("OPTIMAL", optimum))
                self.assertIn("Detector MILP_PARTITION_MAX=1 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                              "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", unset)
                off = run(path, ["--time-limit", "0.2"], {"MILP_PARTITION_MAX": "0"})
                self.assertNotIn("artition enumeration", off)
                self.assertNotIn("PARTITION_MAX", off)
        out = run("t0734_presolved_bound.mps", [], {"MILP_PARTITION_MAX": "1"})  # not such a model: said so, and no more
        self.assertIn("Detector MILP_PARTITION_MAX=1 (whole solve): attempts 1, early_rejects 1, recognized 0, constructed 0, "
                      "budget_exhausted 0, accepted 0, fallbacks 0, ", out)

    def test_argmin_weights_generated(self):
        """T-0964: groups of 4 to 8 values over 2, 3 or 5 weights of sum 1, a gain where a group's marked value is its smallest
        one (sign -1: its largest); at one point of the weights a third of the values tie with that. The rows and columns are
        in a random order. The optima are from all corners of the planes "two values are equal" and "a gap apart" in
        integers (the last one, over 5 weights, from the ordinary search and another solver).
        MILP_ARGMIN_WEIGHTS=2, the default since T-0993, searches over the weights: no node, no LP of the tree. At 0 there is no
        word of it."""
        def model(k, groups, days, sign, seed):
            rng = random.Random(seed)
            plan = [rng.randint(1, 4) for _ in range(k)]
            rows, cost = [("E", {("w", i): 1 for i in range(k)}, 1)], {}
            for g in range(groups):
                value = [[rng.randint(200, 900) for _ in range(k)] for _ in range(days)]
                at = [sum(p * v for p, v in zip(plan, r)) for r in value]
                best = at.index(min(sign * v for v in at) * sign)
                for t in rng.sample([t for t in range(days) if t != best], days // 3):
                    i, j = rng.sample(range(k), 2)
                    value[t] = [v + (plan[j] if x == i else -plan[i] if x == j else 0) * 9 for x, v in enumerate(value[best])]
                cost["z", g, best if rng.random() < 0.6 else rng.randrange(days)] = -rng.randint(1, 3)
                for t, r in enumerate(value):
                    above = {("P", g, t): sign, ("M", g): -sign}
                    rows += [("E", {("P", g, t): -1, **{("w", i): v / 1000 for i, v in enumerate(r)}}, 0), ("G", above, 0),
                             ("L", {("z", g, t): 1, **above}, 1), ("G", {("z", g, t): 0.002, **above}, 0.002)]
                rows.append(("G", {("z", g, t): 1 for t in range(days)}, 1))
            columns = sorted({c for _, r, _ in rows for c in r}, key=str)
            rng.shuffle(rows)
            rng.shuffle(columns)
            named = [("OBJ", cost), *((f"R{i}", r) for i, (_, r, _) in enumerate(rows))]
            text = ["NAME smallest", "ROWS", " N OBJ", *(f" {s} R{i}" for i, (s, _, _) in enumerate(rows)), "COLUMNS",
                    " M 'MARKER' 'INTORG'"]
            for real in (False, True):
                for j, c in enumerate(columns):
                    if real == (c[0] != "z"):
                        text += [f" X{j} {name} {r[c]}" for name, r in named if c in r]
                text += [" N 'MARKER' 'INTEND'"] * (not real)
            text += ["RHS", *(f" b R{i} {b}" for i, (_, _, b) in enumerate(rows)), "BOUNDS"]
            return "\n".join([*text, *(f" UP b X{j} 1" for j, c in enumerate(columns) if c[0] == "z"), "ENDATA", ""])

        for shape, optimum, data in (((2, 12, 6, 1, 311), -15, "d3a4003fcd5e"), ((2, 16, 8, -1, 313), -9, "a456aadc7bc4"),
                                     ((3, 6, 4, 1, 317), -12, "515289fecbe1"), ((3, 7, 4, -1, 331), -11, "4eb9ef64b641"),
                                     ((5, 10, 5, 1, 337), -12, "5bf8765723af")):
            text = model(*shape)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest()[:12], data, "this Python's random draws another model")
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "smallest.mps")
                with open(path, "w") as f:
                    f.write(text)
                for mode in (["--threads", "1", "--deterministic"], ["--threads", "2"]):
                    with self.subTest(shape=shape, mode=mode):
                        out = run(path, mode, {})
                        self.assertEqual(answer(out), ("OPTIMAL", optimum))
                        self.assertEqual(float(re.search(r"^Bound: (\S+)", out, re.M).group(1)), optimum)
                        self.assertIn("Detector MILP_ARGMIN_WEIGHTS=2 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                                      "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", out)
                        self.assertRegex(out, r"(?m)^Nodes: 0\nLP iterations: 0$")
                        self.assertNotIn("\nRoot LP: ", out)
                if shape[:3] == (3, 7, 4):  # a point alone, or a cap: the ordinary solve goes on and proves the optimum
                    for env, told in (({"MILP_ARGMIN_WEIGHTS": "1"}, "budget_exhausted 0, accepted 0, fallbacks 1, "),
                                      ({"MILP_ARGMIN_WEIGHTS": "2", "MILP_DEBUG_ARGMIN_WEIGHTS_REGIONS": "10"},
                                       "budget_exhausted 1, accepted 0, fallbacks 1, ")):
                        out = run(path, ["--threads", "1", "--deterministic"], env)
                        self.assertEqual(answer(out), ("OPTIMAL", optimum))
                        self.assertIn("recognized 1, constructed 1, " + told, out)
                        self.assertIn("\nRoot LP: ", out)
                off = run(path, ["--time-limit", "0.2"], {"MILP_ARGMIN_WEIGHTS": "0"})
                self.assertNotIn("eight search", off)
                self.assertNotIn("ARGMIN_WEIGHTS", off)
        out = run("t0734_presolved_bound.mps", [], {"MILP_ARGMIN_WEIGHTS": "2"})  # not such a model: said so, and no more
        self.assertIn("Detector MILP_ARGMIN_WEIGHTS=2 (whole solve): attempts 1, early_rejects 1, recognized 0, constructed 0, "
                      "budget_exhausted 0, accepted 0, fallbacks 0, ", out)

    def test_exact_cover_generated(self):
        """T-0732: set partitions with a column of its own for each row and the others in n/5 to n/2 of the n rows. The
        optima are from a recursion over the rows in a fixed order, without a bound. MILP_EXACT_COVER=1 (the default since
        T-0802, so it runs with nothing set too) enumerates the covers: no node, no LP. With 0 there is no word of it."""
        def model(n, cols, seed):
            rng = random.Random(seed)
            columns = [([i], rng.randint(50, 130)) for i in range(n)]
            for _ in range(cols - n):
                k = rng.randint(max(2, n // 5), n // 2)
                columns.append((rng.sample(range(n), k), rng.randint(70, 160) + 10 * k))
            text = ["NAME cover", "ROWS", " N OBJ", *(f" E R{i}" for i in range(n)), "COLUMNS", " M 'MARKER' 'INTORG'"]
            for j, (rows, cost) in enumerate(columns):
                text += [f" X{j} OBJ {cost}", *(f" X{j} R{i} 1" for i in rows)]
            text += [" N 'MARKER' 'INTEND'", "RHS", *(f" b R{i} 1" for i in range(n)), "BOUNDS"]
            return "\n".join([*text, *(f" UP b X{j} 1" for j in range(cols)), "ENDATA", ""])

        for n, cols, seed, optimum, data in ((20, 400, 32, 513, "ca00dba9fd11"), (24, 800, 73, 546, "611ccd0fc0d6"),
                                             (28, 1200, 99, 619, "1803b36fffd3"), (32, 2200, 158, 704, "01c1fe5cf10b")):
            text = model(n, cols, seed)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest()[:12], data, "this Python's random draws another model")
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "cover.mps")
                with open(path, "w") as f:
                    f.write(text)
                for mode in (["--threads", "1", "--deterministic"], ["--threads", "2"]):
                    with self.subTest(rows=n, mode=mode):
                        out = run(path, mode, {"MILP_EXACT_COVER": "1"})
                        self.assertEqual(answer(out), ("OPTIMAL", optimum))
                        self.assertEqual(float(re.search(r"^Bound: (\S+)", out, re.M).group(1)), optimum)
                        self.assertIn("Detector MILP_EXACT_COVER=1 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                                      "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", out)
                        self.assertRegex(out, r"(?m)^Nodes: 0\nLP iterations: 0$")
                if n == 20:  # at a cap nothing is proven: the ordinary search goes on and proves the optimum
                    out = run(path, ["--threads", "1", "--deterministic"],
                              {"MILP_EXACT_COVER": "1", "MILP_DEBUG_EXACT_COVER_STATES": "200"})
                    self.assertEqual(answer(out), ("OPTIMAL", optimum))
                    self.assertIn("recognized 1, constructed 1, budget_exhausted 1, accepted 0, fallbacks 1, ", out)
                    self.assertNotIn("\nLP iterations: 0\n", out)
                unset = run(path, ["--threads", "1", "--deterministic"], {})
                self.assertEqual(answer(unset), ("OPTIMAL", optimum))
                self.assertIn("Detector MILP_EXACT_COVER=1 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                              "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", unset)
                off = run(path, ["--time-limit", "0.2"], {"MILP_EXACT_COVER": "0"})
                self.assertNotIn("xact cover", off)
                self.assertNotIn("EXACT_COVER", off)
        out = run("t0734_presolved_bound.mps", [], {"MILP_EXACT_COVER": "1"})  # not such a model: said so, and no more
        self.assertIn("Detector MILP_EXACT_COVER=1 (whole solve): attempts 1, early_rejects 1, recognized 0, constructed 0, "
                      "budget_exhausted 0, accepted 0, fallbacks 0, ", out)

    def test_peak_load_generated(self):
        """T-0738 (MILP_PEAK_LOAD, 4 by default since T-1304; tests/test_peak_load.cpp has the certificate and the
        placement): jobs of a window and a demand each, the largest load of a row minimized. The optima are from a branch and
        bound over the jobs, without an LP. The certificate's bound is the optimum in three models, well above the LP's, and
        stays below it in the fourth. The lines of the switch are there in every mode and with nothing set, and the one of
        tools/regress_report.md holds together; at 0 there is no word of it, nor in the default log.
        The report is a development tool that the public tree leaves out: there the test is skipped (T-0903)."""
        sys.path[:0] = [os.path.join(SOURCE, "tools")]
        try:
            try:
                import regress_report
            except ImportError:
                self.skipTest("tools/regress_report.py is not in this tree (a development tool, left out of the "
                              "public one)")
        finally:
            del sys.path[:1]

        def model(jobs, rows, seed):
            rng = random.Random(seed)
            columns = []
            for i in range(jobs):
                n, w = rng.randint(rows // 5, rows // 2), rng.randint(3, 30)
                a = rng.randint(0, rows - n)
                columns += [(i, w, t, t + n) for t in range(a, min(a + rng.randint(2, 8), rows - n + 1))]
            text = ["NAME peak", "ROWS", " N OBJ", *(f" E J{i}" for i in range(jobs)), *(f" L T{t}" for t in range(rows)),
                    "COLUMNS", " H OBJ 1", *(f" H T{t} -1" for t in range(rows)), " M 'MARKER' 'INTORG'"]
            for j, (i, w, a, b) in enumerate(columns):
                text += [f" X{j} J{i} 1", *(f" X{j} T{t} {w}" for t in range(a, b))]
            text += [" N 'MARKER' 'INTEND'", "RHS", *(f" b J{i} 1" for i in range(jobs)), "BOUNDS"]
            return "\n".join([*text, *(f" UP b X{j} 1" for j in range(len(columns))), "ENDATA", ""])

        def check(out, optimum):  # the height is continuous
            status, objective = answer(out)
            self.assertEqual(status, "OPTIMAL")
            self.assertAlmostEqual(objective, optimum, delta=1e-5)

        arm64 = platform.machine() in ("arm64", "aarch64")  # elsewhere the LP may end at other duals, so other weights
        models = ((8, 10, 174, 73, 73, "e7bbb6966e67"), (10, 14, 107, 60, 60, "494aa93394c2"),
                  (14, 24, 289, 106, 106, "0094fa7bac3a"), (10, 14, 34, 61, 54, "08831b8bbefa"))
        for jobs, rows, seed, optimum, bound, data in models:
            text = model(jobs, rows, seed)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest()[:12], data, "this Python's random draws another model")
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "peak.mps")
                with open(path, "w") as f:
                    f.write(text)
                for mode in (["--threads", "1", "--deterministic"], ["--threads", "2"]):
                    off = run(path, mode, {"MILP_PEAK_LOAD": "0"})
                    check(off, optimum)
                    self.assertNotIn("eak load", off)
                    self.assertNotIn("PEAK_LOAD", off)
                    for value in ("1", "2", "3", "4", None):  # None: nothing set
                        with self.subTest(jobs=jobs, seed=seed, mode=mode, value=value):
                            out = run(path, mode, {"MILP_PEAK_LOAD": value} if value else {})
                            value = value or "4"
                            check(out, optimum)
                            self.assertNotIn("WARNING", out)
                            counts = regress_report.detector_lines(out)["MILP_PEAK_LOAD"]
                            self.assertEqual(regress_report.contract(counts), [])
                            self.assertEqual([counts[k] for k in ("value", "attempts", "early_rejects", "recognized")],
                                             [value, 1, 0, 1])
                            proven = re.search(r"^Peak load: the peak is at least (\d+)", out, re.M)
                            self.assertEqual(proven is not None, value != "3")
                            if proven:
                                self.assertLessEqual(int(proven.group(1)), optimum)
                                if arm64:
                                    self.assertEqual(int(proven.group(1)), bound)
                            if arm64 and value in ("2", "4") and bound == optimum:  # the point meets the bound
                                self.assertRegex(out, r"(?m)^Nodes: 0$")
        # Not such a model: said so, and no more.
        out = run("t0734_presolved_bound.mps", [], {"MILP_PEAK_LOAD": "2"})
        self.assertIn("Detector MILP_PEAK_LOAD=2 (whole solve): attempts 1, early_rejects 1, recognized 0, constructed 0, "
                      "budget_exhausted 0, accepted 0, fallbacks 0, ", out)
        self.assertEqual(re.findall(r"(?m)^Peak load: ([^(]*)", out), ["not a peak-load model "])
        self.assertIn("Detector MILP_PEAK_LOAD=", run("t0734_presolved_bound.mps", [], {}))
        short = run("t0734_presolved_bound.mps", ["--verbosity", "1"], {"MILP_PEAK_LOAD": "2"})
        self.assertNotIn("PEAK_LOAD", short)  # the default log (T-1344)
        self.assertNotIn("eak load", short)

    def test_block_color_generated(self):
        """T-0744 (MILP_BLOCK_COLOR, 1 by default since T-0898, so it runs with nothing set too; with 0 there is no word of
        it; tests/test_block_color.cpp has the search and the reader): the chromatic index of a chain of parts, each a cycle with chords between vertices of two edges and a bridge to a part before, as a
        model of K unit-cost activations, one exact-one row an edge and a row a color and a vertex, rows and columns in a
        random order. The optima are from backtracking edge colorings outside popso: a coloring of the whole graph checked
        edge by edge, and a part with no 3-coloring (three of the models). The switch proves them: no node, no LP. At a cap
        nothing is concluded and the ordinary solve goes on."""
        def graph(parts, size, seed):
            rng = random.Random(seed)
            edges, degree = [], []
            for p in range(parts):
                m = rng.randint(3, size)
                first = len(degree)
                degree += [2] * m
                part = [(first + i, first + (i + 1) % m) for i in range(m)]
                for _ in range(rng.randint(0, m // 2)):  # chords between vertices of two edges, no edge twice
                    two = [v for v in range(first, first + m) if degree[v] == 2]
                    if len(two) < 2:
                        break
                    a, b = rng.sample(two, 2)
                    if (a, b) not in part and (b, a) not in part:
                        part.append((a, b))
                        degree[a] += 1
                        degree[b] += 1
                before = [v for v in range(first) if degree[v] == 2]
                now = [v for v in range(first, first + m) if degree[v] == 2]
                if p > 0 and before and now:
                    a, b = rng.choice(before), rng.choice(now)
                    part.append((a, b))
                    degree[a] += 1
                    degree[b] += 1
                edges += part
            return rng, len(degree), edges

        def model(parts, size, colors, seed):
            rng, n, edges = graph(parts, size, seed)
            rows = [("E", [(("x", i, c), 1) for c in range(colors)]) for i in range(len(edges))]
            rows += [("L", [(("x", i, c), 1) for i, e in enumerate(edges) if v in e] + [(("y", c), -1)])
                     for c in range(colors) for v in range(n)]
            columns = [("y", c) for c in range(colors)] + [("x", i, c) for i in range(len(edges)) for c in range(colors)]
            rng.shuffle(rows)
            rng.shuffle(columns)
            entries = {col: [] for col in columns}
            for r, (_, terms) in enumerate(rows):
                for col, v in terms:
                    entries[col].append((r, v))
            text = ["NAME color", "ROWS", " N OBJ", *(f" {s} R{r}" for r, (s, _) in enumerate(rows)), "COLUMNS",
                    " M 'MARKER' 'INTORG'"]
            for j, col in enumerate(columns):
                text += [f" X{j} OBJ 1"] * (col[0] == "y") + [f" X{j} R{r} {v}" for r, v in entries[col]]
            text += [" N 'MARKER' 'INTEND'", "RHS", *(f" b R{r} 1" for r, (s, _) in enumerate(rows) if s == "E"), "BOUNDS"]
            return "\n".join([*text, *(f" UP b X{j} 1" for j in range(len(columns))), "ENDATA", ""])

        models = ((6, 7, 4, 11, 3, "44489ba08152"), (6, 7, 4, 14, 4, "e797918d4706"), (12, 9, 4, 37, 3, "06590b596a90"),
                  (30, 6, 4, 4, 4, "be6a7e85e837"), (60, 7, 5, 1, 4, "94e2afbb0d33"))
        for parts, size, colors, seed, optimum, data in models:
            text = model(parts, size, colors, seed)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest()[:12], data, "this Python's random draws another model")
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "color.mps")
                with open(path, "w") as f:
                    f.write(text)
                for mode in (["--threads", "1", "--deterministic"], ["--threads", "2"]):
                    with self.subTest(parts=parts, seed=seed, mode=mode):
                        out = run(path, mode, {"MILP_BLOCK_COLOR": "1"})
                        self.assertEqual(answer(out), ("OPTIMAL", optimum))
                        self.assertEqual(float(re.search(r"^Bound: (\S+)", out, re.M).group(1)), optimum)
                        self.assertIn("Detector MILP_BLOCK_COLOR=1 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                                      "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", out)
                        self.assertIn(f"\nBlock coloring: every block colored, {optimum} colors are optimal\n", out)
                        self.assertRegex(out, rf"(?m)^Block coloring: {parts} blocks .*, raised {optimum - 3} times;")
                        self.assertRegex(out, r"(?m)^Nodes: 0\nLP iterations: 0$")
                        self.assertNotIn("\nRoot LP: ", out)
                if parts == 6:  # at a cap nothing is concluded: the ordinary solve goes on and proves the optimum
                    out = run(path, ["--threads", "1", "--deterministic"],
                              {"MILP_BLOCK_COLOR": "1", "MILP_DEBUG_BLOCK_COLOR_CALLS": "5"})
                    self.assertEqual(answer(out), ("OPTIMAL", optimum))
                    self.assertIn("recognized 1, constructed 0, budget_exhausted 1, accepted 0, fallbacks 1, ", out)
                    self.assertIn("\nBlock coloring: a cap on the calls of the search, nothing is concluded, the ordinary "
                                  "solve goes on\n", out)
                    out = run(path, ["--node-limit", "100"], {"MILP_BLOCK_COLOR": "1"})  # a limit it has no count in
                    self.assertEqual(answer(out), ("OPTIMAL", optimum))
                    self.assertIn("\nBlock coloring (MILP_BLOCK_COLOR=1): not tried: a node limit,", out)
                unset = run(path, ["--threads", "1", "--deterministic"], {})
                self.assertEqual(answer(unset), ("OPTIMAL", optimum))
                self.assertIn("Detector MILP_BLOCK_COLOR=1 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                              "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", unset)
                off = run(path, [], {"MILP_BLOCK_COLOR": "0"})
                self.assertEqual(answer(off), ("OPTIMAL", optimum))
                self.assertNotIn("lock coloring", off)
                self.assertNotIn("BLOCK_COLOR", off)
        out = run("t0734_presolved_bound.mps", [], {"MILP_BLOCK_COLOR": "1"})  # not such a model: said so, and no more
        self.assertIn("Detector MILP_BLOCK_COLOR=1 (whole solve): attempts 1, early_rejects 1, recognized 0, constructed 0, "
                      "budget_exhausted 0, accepted 0, fallbacks 0, ", out)
        self.assertNotIn("\nBlock coloring: ", out)

    def test_balance_split_generated(self):
        """T-0745 (MILP_BALANCE_SPLIT, 3 by default since T-0993; tests/test_balance_split.cpp has the proof and the
        construction): items that each choose one of three bins, categories with a target per bin and an indicator of cost 1 that any deviation
        sets. A planted assignment: two attributes of four levels, three items of each level in each bin; two levels of
        each kept so, the other two a pair, one item moved from the second to the first in one or two bins, so their sizes
        are not three targets and their indicators are forced; one kept level of the second attribute left out. The
        planted bins keep the others at their targets: the optimum is the 4 forced. The lines of the switch are there in
        every mode, and the one of tools/regress_report.md holds together; off: no word. The report is a development tool
        that the public tree leaves out: there the test is skipped (as T-0903 did for test_peak_load_generated)."""
        sys.path[:0] = [os.path.join(SOURCE, "tools")]
        try:
            try:
                import regress_report
            except ImportError:
                self.skipTest("tools/regress_report.py is not in this tree (a development tool, left out of the "
                              "public one)")
        finally:
            del sys.path[:1]

        def model(seed, K=3, q=12, levels=4):
            rng = random.Random(seed)
            level = [[0, 0] for _ in range(K * q)]
            for a in range(2):
                for k in range(K):
                    v = [s * levels // q for s in range(q)]
                    rng.shuffle(v)
                    for s in range(q):
                        level[k * q + s][a] = v[s]
            cats = []
            for a in range(2):
                lv = rng.sample(range(levels), levels)
                for k in rng.sample(range(K), rng.randint(1, 2)):
                    level[rng.choice([i for i in range(k * q, (k + 1) * q) if level[i][a] == lv[3]])][a] = lv[2]
                cats += [[i for i in range(K * q) if level[i][a] == lev] for lev in lv if not (a == 1 and lev == lv[0])]
            t, n = q // levels, K * q
            text = ["NAME balance", "ROWS", " N OBJ", *(f" E ONE{i}" for i in range(n))]
            for g in range(len(cats)):
                text += [r for k in range(K) for r in (f" E CNT{g}_{k}", f" L UP{g}_{k}", f" G DN{g}_{k}")]
            text += [*(f" E TOT{k}" for k in range(K)), "COLUMNS", " M 'MARKER' 'INTORG'"]
            for i in range(n):
                for k in range(K):
                    text += [f" X{i}_{k} ONE{i} 1", f" X{i}_{k} TOT{k} -1",
                             *(f" X{i}_{k} CNT{g}_{k} -1" for g, c in enumerate(cats) if i in c)]
            for g in range(len(cats)):
                text += [r for k in range(K) for r in (f" F{g}_{k} CNT{g}_{k} 1", f" F{g}_{k} UP{g}_{k} 1",
                                                       f" F{g}_{k} DN{g}_{k} 1")]
                text += [f" A{g} OBJ 1", *(r for k in range(K) for r in (f" A{g} UP{g}_{k} -1", f" A{g} DN{g}_{k} 1"))]
            text += [*(f" T{k} TOT{k} 1" for k in range(K)), " M 'MARKER' 'INTEND'", "RHS", *(f" b ONE{i} 1" for i in range(n))]
            text += [r for g in range(len(cats)) for k in range(K) for r in (f" b UP{g}_{k} {t}", f" b DN{g}_{k} {t}")]
            text += ["BOUNDS", *(f" UP b X{i}_{k} 1" for i in range(n) for k in range(K))]
            text += [*(f" UP b F{g}_{k} {q}" for g in range(len(cats)) for k in range(K)),
                     *(f" UP b A{g} 1" for g in range(len(cats)))]
            return "\n".join([*text, *(f" FX b T{k} {q}" for k in range(K)), "ENDATA", ""])

        for seed, data in ((7451, "fb1472973eb3"), (7452, "0c0f05855e73")):
            text = model(seed)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest()[:12], data, "this Python's random draws another model")
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "balance.mps")
                with open(path, "w") as f:
                    f.write(text)
                for mode in (["--threads", "1", "--deterministic"], ["--threads", "2"]):
                    off = run(path, mode, {"MILP_BALANCE_SPLIT": "0"})
                    self.assertEqual(answer(off), ("OPTIMAL", 4.0))
                    self.assertNotIn("alance split", off)
                    self.assertNotIn("BALANCE_SPLIT", off)
                    for value in ("1", "2", "3"):
                        with self.subTest(seed=seed, mode=mode, value=value):
                            out = run(path, mode, {"MILP_BALANCE_SPLIT": value} if value != "3" else {})
                            self.assertEqual(answer(out), ("OPTIMAL", 4.0))
                            self.assertNotIn("WARNING", out)
                            counts = regress_report.detector_lines(out)["MILP_BALANCE_SPLIT"]
                            self.assertEqual(regress_report.contract(counts), [])
                            self.assertEqual([counts[k] for k in ("value", "attempts", "early_rejects", "recognized",
                                                                  "constructed", "accepted")], [value, 1, 0, 1, 1, 1])
                            proven = re.search(r"^Balance split: (\d+) indicators proven 1", out, re.M)
                            self.assertEqual(int(proven.group(1)), 4)
                            point = re.search(r"^Balance split: a point of (\d+);", out, re.M)
                            self.assertEqual(point and int(point.group(1)), None if value == "1" else 4)
                            if value == "3":  # the fixings make the bound, the point the answer
                                self.assertRegex(out, r"(?m)^Nodes: 0$")
        # Not such a model: said so, and no more.
        out = run("t0734_presolved_bound.mps", [], {"MILP_BALANCE_SPLIT": "3"})
        self.assertIn("Detector MILP_BALANCE_SPLIT=3 (whole solve): attempts 1, early_rejects 1, recognized 0, "
                      "constructed 0, budget_exhausted 0, accepted 0, fallbacks 0, ", out)
        self.assertEqual(re.findall(r"(?m)^Balance split: ([^(]*)", out), ["not items in bins under category quotas "])

    def test_cumulative_generated(self):
        """T-0746 (MILP_CUMULATIVE, 1 by default since T-0898, so it runs with nothing set too; with 0 there is no word of
        it; tests/test_cumulative.cpp has the search, the placement and the reader): the least makespan of jobs on one resource, as a model of csched's form (a makespan column, each job's start between
        its bounds, the load of each slot between 0 and the capacity, a time link a slot, one binary start a job), rows,
        columns and each column's entries in a random order. The jobs are drawn around a hidden schedule, or are a chain
        on a capacity of 1 whose deadlines below the optimum only the search excludes. The optima are from backtracking
        outside popso, deadline after deadline. The switch proves them: no node, no LP; a known optimal point is kept
        (MILP_DEBUG_SOL_ORIG), and cut off when a step of the proof is broken. At a cap nothing more is concluded and
        the ordinary solve goes on."""
        def jobs(n, capacity, seed):
            rng = random.Random(seed)
            if capacity == 1:
                ps = [rng.randint(1, 3) for _ in range(n)]
                return rng, [(1, 1 + sum(ps) - p, p, 1) for p in ps]
            load, out = [0] * 400, []
            for _ in range(n):  # each job at the first start where it fits from a random offset, its window around it
                p, w = rng.randint(1, 4), rng.randint(1, capacity)
                s = 1 + rng.randint(0, 2)
                while any(load[t] + w > capacity for t in range(s, s + p)):
                    s += 1
                for t in range(s, s + p):
                    load[t] += w
                out.append((max(1, s - rng.randint(0, 3)), s + rng.randint(0, 3), p, w))
            return rng, out

        def least(capacity, js):  # the least deadline with a schedule, and the starts of the first one found
            horizon = max(l + p for r, l, p, w in js)
            load, starts = [0] * (horizon + 1), [0] * len(js)

            def fits(k, deadline):
                if k == len(js):
                    return True
                r, l, p, w = js[k]
                for s in range(r, min(l, deadline - p) + 1):
                    if all(load[t] + w <= capacity for t in range(s, s + p)):
                        for t in range(s, s + p):
                            load[t] += w
                        starts[k] = s
                        ok = fits(k + 1, deadline)
                        for t in range(s, s + p):
                            load[t] -= w
                        if ok:
                            return True
                return False

            return next(d for d in range(max(r + p for r, l, p, w in js), horizon + 1) if fits(0, d)), starts

        def model(n, capacity, seed):
            rng, js = jobs(n, capacity, seed)
            horizon = max(l + p for r, l, p, w in js) + rng.randint(0, 1)
            rows = [("E", 0, [(("z", 0), 1)])] + [("E", 0, [(("z", t), 1), (("z", t - 1), -1)]) for t in range(1, horizon + 1)]
            for i, (r, l, p, w) in enumerate(js):
                rows.append(("E", 0, [(("s", i), 1)] + [(("x", i, t), -t) for t in range(r, l + 1)]))
                rows.append(("G", p, [(("M",), 1), (("s", i), -1)]))
                rows.append(("E", 1, [(("x", i, t), 1) for t in range(r, l + 1)]))
                for t in range(r, l + 1):
                    rows[t][2].append((("x", i, t), -w))
                    rows[t + p][2].append((("x", i, t), w))
            columns = [("M",)] + [("s", i) for i in range(n)] + [("z", t) for t in range(horizon + 1)]
            columns += [("x", i, t) for i, (r, l, p, w) in enumerate(js) for t in range(r, l + 1)]
            rng.shuffle(rows)
            rng.shuffle(columns)
            entries = {col: [] for col in columns}
            for k, (_, _, terms) in enumerate(rows):
                for col, v in terms:
                    entries[col].append((k, v))
            text = ["NAME cumul", "ROWS", " N OBJ", *(f" {s} R{k}" for k, (s, _, _) in enumerate(rows)), "COLUMNS"]
            bounds, marked = [], False
            for j, col in enumerate(columns):
                if (col[0] == "x") != marked:
                    marked = not marked
                    text.append(" M 'MARKER' 'INTORG'" if marked else " N 'MARKER' 'INTEND'")
                rng.shuffle(entries[col])
                text += [f" X{j} OBJ 1"] * (col[0] == "M") + [f" X{j} R{k} {v}" for k, v in entries[col]]
                if col[0] == "s":
                    bounds += [f" LO b X{j} {js[col[1]][0]}", f" UP b X{j} {js[col[1]][1]}"]
                elif col[0] != "M":
                    bounds.append(f" UP b X{j} {capacity if col[0] == 'z' else 1}")
            text += [" N 'MARKER' 'INTEND'"] * marked
            text += ["RHS", *(f" b R{k} {b}" for k, (_, b, _) in enumerate(rows) if b != 0), "BOUNDS", *bounds, "ENDATA"]
            optimum, starts = least(capacity, js)
            value = {("M",): optimum}  # an optimal point, one value a column in the columns' order (MILP_DEBUG_SOL_ORIG)
            for i, ((r, l, p, w), s) in enumerate(zip(js, starts)):
                value[("s", i)], value[("x", i, s)] = s, 1
                for t in range(s, s + p):
                    value[("z", t)] = value.get(("z", t), 0) + w
            return "\n".join([*text, ""]), optimum, "".join(f"{value.get(col, 0)}\n" for col in columns)

        models = ((8, 5, 3, 25, "bc10dda83d17"), (9, 2, 4, 18, "58a6ffc35117"), (13, 2, 8, 28, "fddb361a3acc"),
                  (7, 1, 7, 14, "26a474f80788"))
        for n, capacity, seed, optimum, data in models:
            text, backtracked, point = model(n, capacity, seed)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest()[:12], data, "this Python's random draws another model")
            self.assertEqual(backtracked, optimum)
            with tempfile.TemporaryDirectory() as d:
                path, known = os.path.join(d, "cumul.mps"), os.path.join(d, "known.txt")
                with open(path, "w") as f:
                    f.write(text)
                with open(known, "w") as f:
                    f.write(point)
                for mode, switch in itertools.product((["--threads", "1", "--deterministic"], ["--threads", "2"]),
                                                      ("1", "2")):
                    with self.subTest(n=n, seed=seed, mode=mode, switch=switch):
                        out = run(path, mode, {"MILP_CUMULATIVE": switch})
                        self.assertEqual(answer(out), ("OPTIMAL", optimum))
                        self.assertEqual(float(re.search(r"^Bound: (\S+)", out, re.M).group(1)), optimum)
                        self.assertIn(f"Detector MILP_CUMULATIVE={switch} (whole solve): attempts 1, early_rejects 0, "
                                      "recognized 1, constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", out)
                        self.assertIn(f"\nCumulative schedule (MILP_CUMULATIVE={switch}): {n} jobs on a capacity of "
                                      f"{capacity}, ", out)
                        self.assertIn(f"\nCumulative schedule: every deadline below {optimum} excluded, the makespan "
                                      f"{optimum} is optimal\n", out)
                        self.assertRegex(out, r"(?m)^Nodes: 0\nLP iterations: 0$")
                        self.assertNotIn("\nRoot LP: ", out)
                # The witness check: a known optimal point is kept by every deadline at or above its makespan; with the
                # propagation broken (its scans count the job's own compulsory part) it is cut off, and said so.
                for broken, lost in (("0", False), ("1", True)):
                    out = run(path, ["--threads", "1", "--deterministic"],
                              {"MILP_CUMULATIVE": "2", "MILP_DEBUG_CUMULATIVE": broken, "MILP_DEBUG_SOL_ORIG": known})
                    (self.assertIn if lost else self.assertNotIn)(
                        "DEBUG-SOL: the debug point is cut off by the cumulative schedule, in the propagation ", out)
                # The ordinary solve's answers: its point within its tolerances.
                def ordinary(out):
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-5)

                # The local search alone proves nothing: its schedule starts the ordinary solve. On the chain its moves
                # are used up on the deadlines below the optimum that only a search excludes.
                out = run(path, ["--threads", "1", "--deterministic"], {"MILP_CUMULATIVE": "3"})
                ordinary(out)
                self.assertIn("recognized 1, constructed 1, budget_exhausted 0, accepted 0, fallbacks 1, " if capacity > 1
                              else "recognized 1, constructed 0, budget_exhausted 1, accepted 0, fallbacks 1, ", out)
                if capacity == 1:  # at a cap: the deadlines excluded before it raise M's bound, the ordinary solve goes on
                    out = run(path, ["--threads", "1", "--deterministic"],
                              {"MILP_CUMULATIVE": "2", "MILP_DEBUG_CUMULATIVE_STATES": "100"})
                    ordinary(out)
                    self.assertIn("recognized 1, constructed 0, budget_exhausted 1, accepted 0, fallbacks 1, ", out)
                    self.assertRegex(out, r"(?m)^Cumulative schedule: a cap; \d+ deadlines excluded .*, the least not "
                                          r"excluded (\d+);")
                    self.assertIn("\nCumulative schedule: a cap on the states of the search, every deadline below the "
                                  "least not excluded is proven, the ordinary solve goes on\n", out)
                    out = run(path, ["--node-limit", "100"], {"MILP_CUMULATIVE": "1"})  # a limit it has no count in
                    ordinary(out)
                    self.assertIn("\nCumulative schedule (MILP_CUMULATIVE=1): not tried: a node limit,", out)
                unset = run(path, ["--threads", "1", "--deterministic"], {})
                self.assertEqual(answer(unset), ("OPTIMAL", optimum))
                self.assertIn("Detector MILP_CUMULATIVE=1 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                              "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", unset)
                off = run(path, [], {"MILP_CUMULATIVE": "0"})
                ordinary(off)
                self.assertNotIn("umulative", off)
                self.assertNotIn("CUMULATIVE", off)
        out = run("t0734_presolved_bound.mps", [], {"MILP_CUMULATIVE": "1"})  # not such a model: said so, and no more
        self.assertIn("Detector MILP_CUMULATIVE=1 (whole solve): attempts 1, early_rejects 1, recognized 0, constructed 0, "
                      "budget_exhausted 0, accepted 0, fallbacks 0, ", out)
        self.assertIn("\nCumulative schedule (MILP_CUMULATIVE=1): not tried: two columns with a cost; ", out)

    def test_itemset_generated(self):
        """T-0963 (MILP_ITEMSET_ENUM=2, the default since T-0993; tests/test_itemset_enum.cpp has the search): weighted
        transactions over a few items, each counted exactly when none of its items is chosen, as a model of splice1k1's
        form: the costs on a z of one equation or on the transactions, a row pair a transaction, rows and columns in a
        random order; in two a row on the number of items chosen that the best set of items breaks. The optima are from
        every set of items, outside popso. The search proves them: no node, no LP; a known optimal point is kept
        (MILP_DEBUG_SOL_ORIG), and cut off when the search's bound is broken. Where the best set breaks a row, and at a cap
        on the search, the ordinary solve goes on; at 0 there is no word of it."""
        def model(items, count, seed, on_z, most):
            rng = random.Random(seed)
            ts = [(sorted(rng.sample(range(items), rng.randint(1, 3))), rng.choice((-2, -1, 1, 2))) for _ in range(count)]

            def cover(chosen):
                return [int(not set(s) & chosen) for s, _ in ts]

            def value(chosen):
                return sum(w * t for (_, w), t in zip(ts, cover(chosen)))

            sets = [set(c) for r in range(items + 1) for c in itertools.combinations(range(items), r)]
            best = max((c for c in sets if len(c) <= most), key=value)
            rows = []
            for k, (s, _) in enumerate(ts):
                rows.append(("L", len(s), [(("t", k), len(s))] + [(("y", i), 1) for i in s]))
                rows.append(("G", 1, [(("t", k), 1)] + [(("y", i), 1) for i in s]))
            if most < items:
                rows.append(("L", most, [(("y", i), 1) for i in range(items)]))
            if on_z:  # z = - sum w T, minimized
                rows.append(("E", 0, [(("z",), 1)] + [(("t", k), w) for k, (_, w) in enumerate(ts)]))
            columns = [("y", i) for i in range(items)] + [("t", k) for k in range(count)] + [("z",)] * on_z
            rng.shuffle(rows)
            rng.shuffle(columns)
            entries = {col: [] for col in columns}
            for r, (_, _, terms) in enumerate(rows):
                for col, v in terms:
                    entries[col].append((r, v))
            text = ["NAME itemset", "ROWS", " N OBJ", *(f" {s} R{r}" for r, (s, _, _) in enumerate(rows)), "COLUMNS"]
            bounds, marked = [], False
            for j, col in enumerate(columns):
                if (col[0] != "z") != marked:
                    marked = not marked
                    text.append(" M 'MARKER' 'INTORG'" if marked else " N 'MARKER' 'INTEND'")
                if col[0] == "z" or (col[0] == "t" and not on_z):
                    text.append(f" X{j} OBJ {1 if col[0] == 'z' else -ts[col[1]][1]}")
                text += [f" X{j} R{r} {v}" for r, v in entries[col]]
                bounds.append(f" FR b X{j}" if col[0] == "z" else f" UP b X{j} 1")
            text += [" N 'MARKER' 'INTEND'"] * marked
            text += ["RHS", *(f" b R{r} {b}" for r, (_, b, _) in enumerate(rows) if b != 0), "BOUNDS", *bounds, "ENDATA"]
            at = {("z",): -value(best), **{("y", i): 1 for i in best}, **{("t", k): t for k, t in enumerate(cover(best))}}
            relaxed = -max(map(value, sets))  # without the row on the number
            return "\n".join([*text, ""]), -value(best), relaxed, "".join(f"{at.get(col, 0)}\n" for col in columns)

        one = ["--threads", "1", "--deterministic"]
        # The number of the best sets' points found: 0 where all that are tried (8) break the row on the items' number.
        models = ((8, 120, 4, True, 8, 1, "09bd67aa5a2f"), (7, 110, 2, False, 7, 1, "023f7924e976"),
                  (8, 120, 6, True, 2, 1, "8f1e4a5c7b76"), (8, 120, 7, False, 2, 0, "a085e0b29985"))
        for items, count, seed, on_z, most, points, data in models:
            text, optimum, relaxed, point = model(items, count, seed, on_z, most)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest()[:12], data, "this Python's random draws another model")
            self.assertEqual(relaxed < optimum, most < items)
            with tempfile.TemporaryDirectory() as d:
                path, known = os.path.join(d, "itemset.mps"), os.path.join(d, "known.txt")
                with open(path, "w") as f:
                    f.write(text)
                with open(known, "w") as f:
                    f.write(point)

                def ordinary(out):  # the ordinary solve's answers: its point within its tolerances
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-5)

                for mode in (one, ["--threads", "2"]):
                    with self.subTest(seed=seed, mode=mode):
                        out = run(path, mode, {})
                        self.assertIn(f"\nItemset enumeration (MILP_ITEMSET_ENUM=2): {count} transactions ({count} paired) in ",
                                      out)
                        self.assertIn("\nItemset enumeration: every set of items is covered; the best set of items "
                                      f"{relaxed}, ", out)
                        if most < items:  # the best set breaks the row: the bound is right, not the optimum
                            ordinary(out)
                            self.assertIn(f"recognized 1, constructed {points}, budget_exhausted 0, accepted 0, fallbacks 1, ",
                                          out)
                            self.assertRegex(out, r"(?m)^Itemset enumeration: " + ("a point of [-0-9]+" if points else
                                                  "no point of the model found") +
                                             r" \(\d completions\), with the bound, the ordinary solve goes on; ")
                            continue
                        self.assertEqual(answer(out), ("OPTIMAL", optimum))
                        self.assertEqual(float(re.search(r"^Bound: (\S+)", out, re.M).group(1)), optimum)
                        self.assertIn("Detector MILP_ITEMSET_ENUM=2 (whole solve): attempts 1, early_rejects 0, recognized 1, "
                                      "constructed 1, budget_exhausted 0, accepted 1, fallbacks 0, ", out)
                        self.assertIn(f"\nItemset enumeration: a point of {optimum} (1 completions), it is optimal; ", out)
                        self.assertRegex(out, r"(?m)^Nodes: 0\nLP iterations: 0$")
                        self.assertNotIn("\nRoot LP: ", out)
                # The witness check: a known optimal point is within the bound; with the bound of a state broken (the
                # negative weights counted in) the search leaves out the best set, and that is said.
                for broken, lost in (("0", False), ("1", True)):
                    out = run(path, one, {"MILP_ITEMSET_ENUM": "2", "MILP_DEBUG_ITEMSET_ENUM": broken,
                                          "MILP_DEBUG_SOL_ORIG": known})
                    (self.assertIn if lost else self.assertNotIn)(
                        "DEBUG-SOL: the debug point is cut off by the itemset enumeration's search\n", out)
                out = run(path, one, {"MILP_ITEMSET_ENUM": "1"})  # the point alone
                ordinary(out)
                self.assertIn(f"recognized 1, constructed {points}, budget_exhausted 0, accepted 0, fallbacks 1, ", out)
                self.assertNotIn("with the bound", out)
                out = run(path, one, {"MILP_ITEMSET_ENUM": "2", "MILP_DEBUG_ITEMSET_ENUM_WORK": "1"})  # a cap: no bound
                ordinary(out)
                self.assertIn("budget_exhausted 1, accepted 0, fallbacks 1, ", out)
                self.assertIn("\nItemset enumeration: the cap on the work, no bound; ", out)
                self.assertNotIn("with the bound", out)
                out = run(path, ["--node-limit", "100000"], {"MILP_ITEMSET_ENUM": "2"})  # a limit it has no count in
                ordinary(out)
                self.assertIn("\nItemset enumeration (MILP_ITEMSET_ENUM=2): not tried: a node limit,", out)
                off = run(path, [], {"MILP_ITEMSET_ENUM": "0"})
                ordinary(off)
                self.assertNotIn("temset enumeration", off)
                self.assertNotIn("ITEMSET", off)
        out = run("t0734_presolved_bound.mps", [], {"MILP_ITEMSET_ENUM": "2"})  # not such a model: said so, and no more
        self.assertIn("Detector MILP_ITEMSET_ENUM=2 (whole solve): attempts 1, early_rejects 1, recognized 0, constructed 0, "
                      "budget_exhausted 0, accepted 0, fallbacks 0, ", out)
        self.assertIn("\nItemset enumeration (MILP_ITEMSET_ENUM=2): not tried: costs on more than one column, ", out)
        self.assertIn("Detector MILP_ITEMSET_ENUM=", run("t0734_presolved_bound.mps", [], {}))
        short = run("t0734_presolved_bound.mps", ["--verbosity", "1"], {"MILP_ITEMSET_ENUM": "2"})
        self.assertNotIn("ITEMSET", short)  # the default log (T-1344)

    def test_square_milp_relaxation_not_again(self):
        """T-0742: two nonconvex models of nc_fuzz.py (7172001 #208, 7172003 #262; infeasible by SCIP) whose squared
        integer column ends alone in an equality row: the tangent MILP's continuous relaxation took the same route again
        until the stack ran out (a crash at default settings, v0.10.2 to v0.17.7)."""
        for model in ("t0742_nc208.lp", "t0742_nc262.lp"):
            for presolve in ([], ["--no-presolve"]):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(model=model, presolve=presolve, mode=mode, threads=threads):
                            self.assertEqual(solve(model, ["--threads", threads, *presolve, *mode], {}),
                                             ("INFEASIBLE", None))

    def test_loan_refused_check(self):
        """T-0874: a model of a million nonzeros or more is searched with its matrix lent (solver.cpp, MatrixLoan: dropped
        after presolve), but MILP_INT_SLACK_ORIG's check of a refused point re-solves the point on that matrix. Empty,
        polish_point's LP had no columns and its point was copied from address 0 (SIGSEGV: neos-848589, 4 threads, on
        the server; v0.17.5's and v0.17.9's candidates), or, with no continuous column, max_violation read past the
        matrix's arrays: v0.17.0 to v0.17.8. MILP_DEBUG_LOAN_NNZ=0 (a test knob) lends the matrix of two small models
        whose searches call the check (t0162_implint5104 has continuous columns, t0660_near_parallel4381 none); both
        crashed in every setting below. The check now takes the matrix back first: the run ends, says so, and gives
        the answer it gives without the loan. With MILP_INC_ORIG=1 (the default since T-1092) that switch's check of the
        first incumbent takes the matrix back, unless a point is refused before there is one (t0660 on an FMA build).
        MILP_BLOCK_SPLIT=0: t0660's blocks (split by default since T-1289) are searched on models of their own."""
        refused = r"a refused point \(MILP_INT_SLACK_ORIG\)"
        whose = {None: rf"(an incumbent \(MILP_INC_ORIG\)|{refused})", "0": refused}
        for model, inc in itertools.product(("t0162_implint5104.mps", "t0660_near_parallel4381.mps"), whose):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    with self.subTest(model=model, inc_orig=inc, mode=mode, threads=threads):
                        args = ["--threads", threads, *mode]
                        switch = {"MILP_BLOCK_SPLIT": "0", **({"MILP_INC_ORIG": inc} if inc else {})}
                        env = {k: v for k, v in os.environ.items() if not k.startswith("MILP_")}
                        env.update(switch, MILP_DEBUG_LOAN_NNZ="0")
                        r = subprocess.run([POPSO, os.path.join(SOURCE, "tests", "data", "regression", model),
                                            "--time-limit", "60", "--mem-limit", "3000", *with_counters(args)],
                                           capture_output=True, text=True, timeout=120, env=env)
                        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                        self.assertRegex(r.stdout, r"(?m)^Model matrix taken back from its loan for the check of "
                                                   + whose[inc] + r": \d+ nonzeros")
                        self.assertEqual(answer(r.stdout), solve(model, args, switch))

    def test_spatial_gap_follows_proven_gap(self):
        """T-0863 (MILP_SPATIAL_GAP, the default since T-0883; tests/test_spatial.cpp): two indefinite boxes of T-0798's
        511 (seed 71, #1 and #58). Spatial branch-and-bound values its points at the product columns, each within 1e-6 of
        its factors' product; the objective is recomputed with the true products at the end, and was answered OPTIMAL
        with the WARNING that the gap reached is above the requested one (#1 at gap 1e-6: 1.8e-6; #58, terms of 1e6 that
        cancel to 0.1: objective -0.1316, bound -2.864). With the switch the status follows the proven gap: OPTIMAL only
        within max(requested gap, 1e-6) of max(1, |objective|), after a second search that values every point with its
        products recomputed; else the limit's status or NUMERIC, and a line says which. MILP_SPATIAL_GAP=0: the old
        behaviour."""
        def bound(out):
            return float(re.search(r"^Bound: (\S+)", out, re.M).group(1))
        for off in (True, False):
            switches = {"MILP_SPATIAL_GAP": "0"} if off else {}
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    with self.subTest(switches=switches, mode=mode, threads=threads):
                        args = ["--threads", threads, *mode]
                        one = run("t0863_indef_71_1.mps", ["--gap", "1e-6", *args], switches)
                        if off:
                            self.assertEqual(answer(one)[0], "OPTIMAL")
                            self.assertNotIn("Spatial gap", one)
                            continue
                        many = run("t0863_indef_71_58.mps", ["--node-limit", "60000", *args], switches)
                        status, objective = answer(one)
                        self.assertEqual(status, "OPTIMAL")
                        self.assertLessEqual(objective - bound(one), 1e-6 * max(1.0, abs(objective)))
                        self.assertRegex(one, r"(?m)^Spatial gap: objective \S+, bound \S+: the proven gap is \S+ \(relative "
                                              r"to max\(1, \|objective\|\) \S+\), within the requested one$")
                        status, objective = answer(many)
                        self.assertIn(status, ("OPTIMAL", "NODE_LIMIT", "NUMERIC"))
                        self.assertLessEqual(bound(many), -0.1341104507446289)  # the best point known
                        if status == "OPTIMAL":
                            self.assertLessEqual(objective - bound(many), 1e-4 * max(1.0, abs(objective)))
                        else:
                            self.assertRegex(many, r"(?m)^Spatial gap: objective \S+, bound \S+: the proven gap is \S+ "
                                                   r"\(relative to max\(1, \|objective\|\) \S+\), more than requested")
                        self.assertNotIn("WARNING: the gap reached", one + many)

    def test_spatial_gap_bound_beaten_by_point(self):
        """T-0863 (MILP_SPATIAL_GAP, the default since T-0883): T-0798's nonconvex model 770914 #304 in small units (x1
        scaled by 2^31; the optimum is -100, x0 = 9, x1 = 59/12 2^31). On x86-64 (the Mac Pro, and an x86-64 build under Rosetta) the first
        search closed on -98.80156 at a bound of -98.80169, and the second search found -100.0000949: the switch kept the
        larger bound and answered OPTIMAL with the point 1.2 below it. A bound the point beats by more than the gap's
        measure is disproved: the answer keeps the second search's bound, or is not OPTIMAL. (Other paths close on a
        wrong bound with a point that agrees, e.g. -99.3206 on arm64 at 4 threads, deterministic, or on points that miss
        r1 by up to the route's 1.5e-6 of the row's terms, -100.0002 with or without the switch: the small units' own
        faults, which the switch does not see.)"""
        for mode in ([], ["--deterministic"]):
            for threads in ("1", "4"):
                with self.subTest(mode=mode, threads=threads):
                    out = run("t0863_nc_770914_304t.mps", ["--gap", "1e-6", "--threads", threads, *mode], {})
                    status, objective = answer(out)
                    self.assertIn(status, ("OPTIMAL", "NUMERIC"))
                    self.assertNotIn("WARNING: the gap reached", out)
                    if status == "OPTIMAL":
                        bound = float(re.search(r"^Bound: (\S+)", out, re.M).group(1))
                        self.assertLessEqual(abs(objective - bound), 1e-6 * max(1.0, abs(objective)))

    def test_spatial_point_moved_onto_the_row(self):
        """T-0881 (MILP_SPATIAL_POINT, off): T-0798's nonconvex model 22 #27 (gap 1e-6; the optimum is 34, SCIP
        34.000000001). In default mode the route's search closes on a point whose row r0 (-1.5 x0 + 3.5 x2 + 3 x3 + 3 x4
        - 2 x1 x2 <= -14.625) is missed by 2.3e-6: without the switch verify() discards it ('violates a row of the model
        by 2.32e-06 (relative ...)'), and the answer is NUMERIC with no point (on 18e2dacc, arm64, 1 thread). With the
        switch the point is checked by the judges' absolute rule (1e-6 plus 4 ulp of the row's largest term), moved onto
        the rows (1 pivot), and the answer is OPTIMAL 33.99999942 on a point that holds every row and bound exactly, with
        the count line. (Deterministic at 1 thread the search ends on a point that holds: OPTIMAL 34.)"""
        sys.path[:0] = [os.path.join(SOURCE, "benchmarks"), os.path.join(SOURCE, "benchmarks", "tools")]
        try:
            import nc_fuzz
        finally:
            del sys.path[:2]
        path = os.path.join(SOURCE, "tests", "data", "regression", "t0881_nc_22_27.mps")
        line = (r"(?m)^Points of the nonconvex route checked by the judges' rule \(MILP_SPATIAL_POINT; every check of "
                r"the solve\): ([1-9]\d*), (\d+) held as they were, (\d+) brought back \((\d+) of them no longer "
                r"OPTIMAL\), (\d+) refused; (\d+) refused by the check without the switch$")
        with tempfile.TemporaryDirectory() as tmp:
            copy = os.path.join(tmp, "nc_22_27.mps")  # anon_model writes its files next to the model
            with open(path) as src, open(copy, "w") as dst:
                dst.write(src.read())
            model, names = nc_fuzz.anon_model(POPSO, copy)
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    with self.subTest(mode=mode, threads=threads):
                        sol = os.path.join(tmp, f"p{threads}{len(mode)}.sol")
                        out = run(path, ["--gap", "1e-6", "--threads", threads, "--sol", sol, *mode],
                                  {"MILP_SPATIAL_POINT": "1"})
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        self.assertLessEqual(abs(objective - 34.0), 1e-6 * 34.0)
                        counts = re.search(line, out)
                        self.assertIsNotNone(counts, out)
                        checked, held, brought, numeric, refused, relative = map(int, counts.groups())
                        self.assertEqual(checked, held + brought + refused)
                        self.assertLessEqual(numeric, brought)
                        _, vals = nc_fuzz.read_sol(sol)
                        x = [0.0] * len(model.col_names)
                        for name, v in vals.items():
                            x[model.col_index[names[name]]] = v
                        miss, where = nc_fuzz.point_miss(model, x)
                        self.assertLessEqual(miss, 1e-6, where)
                        self.assertAlmostEqual(nc_fuzz.point_objective(model, x), objective, places=6)
        out = run(path, ["--gap", "1e-6", "--threads", "1"], {})
        self.assertNotIn("MILP_SPATIAL_POINT", out)

    def test_round_miss_near_parallel10687(self):
        """T-0890 (MILP_ROUND_MISS, off): scaled near_parallel 8730001 #10687 (T-0888), the fuzz's model. Presolved, t3
        sits at 1 - 9.66e-10 in every node LP, holding r1 (terms 8440) exactly, and t3 = 1 misses r1 by 8.15e-6; the
        other block's integers stay fractional at every node, so t3 is never branched and the node never reaches the
        integral-point check. Since MILP_AGG_PIVOT=2 the bound stays at -8.286 beside the incumbent -7.743 and the search
        reaches the fuzz's node limit (2000). With the switch it branches on t3 and ends OPTIMAL at 1 and 4 threads in
        both modes, at the exact optimum -7.74319510029 or the band optimum -8.28613882693. (In the default mode at 4
        threads the child t3 >= 1 kept t3 at 1 - 9.66e-10, past its new bound inside the LP's tolerance: that node's LP
        is solved again, and the child is infeasible. In about 4 runs of 10 that LP's ray does not verify and the
        child's subtree is split without its LP until propagation closes it, 150 to 555 nodes in 90 runs: the runs
        with the switch have a node limit of 20000.) Every point of the search misses r12 (terms 5.5e13) by about
        1e-3 in exact arithmetic (T-0875), so the answer check may make the status NUMERIC: the search's own status is
        checked (search_answer). All this with MILP_BLOCK_SPLIT=0: split into its two blocks (the default since T-1289)
        the model is solved in a few nodes without the switch, at one of the same two optima. With MILP_CUT_OFF_KEEP=1
        (the default since T-1389) the sub-MIPs of the split solve keep six sets of cuts and the search takes another path:
        --deterministic it ends in about 10 nodes, in the default mode at 1 thread it has the band optimum's bound at once
        and needs about 550,000 nodes (15 s) to the point, t3 at 1 - 9.66e-10 again. So "off, split" runs without it."""
        model = "t0890_near_parallel10687.mps"
        count = r"(?m)^Nodes branched on an integer within its tolerance whose rounding breaks a row \(MILP_ROUND_MISS; " \
                r"every search of the solve, sub-MIPs included\): (\d+); node LPs solved again for such an integer " \
                r"past its node bound: (\d+)$"
        for mode in ([], ["--deterministic"]):
            with self.subTest(switch="off", mode=mode):
                out = run(model, ["--node-limit", "2000", "--threads", "1", *mode], {"MILP_BLOCK_SPLIT": "0"})
                self.assertEqual(search_answer(out)[0], "NODE_LIMIT")
                self.assertNotIn("MILP_ROUND_MISS", out)
            with self.subTest(switch="off, split", mode=mode):
                status, objective = search_answer(run(model, ["--node-limit", "2000", "--threads", "1", *mode],
                                                      {"MILP_CUT_OFF_KEEP": "0"}))
                self.assertEqual(status, "OPTIMAL")
                self.assertLess(min(abs(objective + 7.74319510029), abs(objective + 8.28613882693)), 1e-6)
            with self.subTest(switch="off, split, cuts kept", mode=mode):
                status, objective = search_answer(run(model, ["--node-limit", "2000", "--threads", "1", *mode], {}))
                self.assertIn(status, ("OPTIMAL",) if mode else ("OPTIMAL", "NODE_LIMIT"))
                self.assertLess(min(abs(objective + 7.74319510029), abs(objective + 8.28613882693)), 1e-6)
            for threads in ("1", "4"):
                with self.subTest(switch="on", mode=mode, threads=threads):
                    out = run(model, ["--node-limit", "20000", "--threads", threads, *mode],
                              {"MILP_ROUND_MISS": "1", "MILP_BLOCK_SPLIT": "0"})
                    status, objective = search_answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertLess(min(abs(objective + 7.74319510029), abs(objective + 8.28613882693)), 1e-6)
                    counts = re.search(count, out)
                    self.assertIsNotNone(counts)
                    self.assertGreater(int(counts.group(1)), 0)

    def test_prop_int_abs_pre1(self):
        """T-0876 (MILP_PROP_INT_ABS, off; tests/test_prop_int_abs.cpp has the mechanism): T-0809's np8090002-1111
        pre1.mps without presolve. Row r2, 703879609.042392 c0 <= 703879609.0416212 on a binary, implied c0 <= 1 -
        1.1e-12, which the propagator rounded to 1; the node LPs kept c0 there, and the search ran to its node limit with
        the bound -6.8954616 (NODE_LIMIT at 1000 nodes, on 4c4a2cb5). With the switch: OPTIMAL -6.851707133 at the root,
        and the count line; off: no such line."""
        line = r"(?m)^Integer bounds rounded in row units \(MILP_PROP_INT_ABS\): [1-9]\d* one step tighter"
        for mode in ([], ["--deterministic"]):
            for threads in ("1", "2"):
                with self.subTest(mode=mode, threads=threads):
                    out = run("t0876_np1111_pre1.mps", ["--no-presolve", "--node-limit", "1000", "--threads", threads,
                                                         *mode], {"MILP_PROP_INT_ABS": "1"})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, -6.851707133, places=6)
                    self.assertRegex(out, line)
        out = run("t0876_np1111_pre1.mps", ["--no-presolve", "--node-limit", "1000", "--threads", "1"], {})
        self.assertNotIn("MILP_PROP_INT_ABS", out)

    def test_root_heur_rule_budget(self):
        """T-0955 (MILP_ROOT_HEUR_RULE_BUDGET, off): a generated set cover whose first root is within reach of a restart
        at 4 threads, so its root heuristics run before the tree. With a budget of nothing the wait is cut at once and
        the heuristics, none of which started, run beside the tree; with a budget past the time limit none is left. The
        optimum stays 984. Off, and with --deterministic (where the rule never acts): no such line.
        No machine's speed decides which lines come (T-1009): the threads whose points reach the root at a time of
        their own (the FJ / local-MIP helper, the cut loop's RINS) are off, so the root's incumbent is always its own
        rounding's; and 1e-300 s added to a clock's reading is that reading, so every task comes after the wait's end."""
        model, budget = "t0955_cover1.lp", {"MILP_ROOT_HEUR_RULE_BUDGET": "1e-300", "MILP_ROOT_HEUR_RULE_BUDGET_MIN": "1e-300"}
        alone = {"MILP_NO_FJ": "1", "MILP_CUTLOOP_HEUR": "0"}
        args = ["--threads", "4", "--verbosity", "2"]
        reach = "root heuristics rule: before the tree (a restart within reach)"
        with self.subTest(budget="nothing"):
            out = run(model, args, {**budget, **alone})
            self.assertEqual(answer(out), ("OPTIMAL", 984.0))
            self.assertIn(reach, out)
            left = re.findall(r"(?m)^  root heuristic task (\d+) of (\d+) left for beside the tree", out)
            self.assertTrue(left, out[-3000:])
            self.assertEqual(sorted(int(k) for k, _ in left), list(range(1, int(left[0][1]) + 1)))
            self.assertRegex(out, r"(?m)^Root heuristics rule: .* ended at its budget, .*: tasks\b.* beside the tree$")
            self.assertIn("root heuristics beside the tree on 1 of 4 threads", out)
        with self.subTest(budget="past the time limit"):
            out = run(model, args, {**budget, **alone, "MILP_ROOT_HEUR_RULE_BUDGET_MIN": "1e6"})
            self.assertEqual(answer(out), ("OPTIMAL", 984.0))
            self.assertIn(reach, out)
            self.assertIn("ended within its budget", out)
            self.assertNotIn("ended at its budget", out)
            self.assertNotIn("left for beside the tree", out)
        with self.subTest(budget="nothing", threads="all"):  # which lines come depends on the timing, the answer not
            self.assertEqual(solve(model, args, budget), ("OPTIMAL", 984.0))
        for switches, mode in (({}, []), (budget, ["--deterministic"])):
            with self.subTest(switches=switches, mode=mode):
                out = run(model, [*args, *mode], switches)
                self.assertEqual(answer(out), ("OPTIMAL", 984.0))
                self.assertNotIn("MILP_ROOT_HEUR_RULE_BUDGET", out)

    def test_root_lns_first_round(self):
        """T-0950 (MILP_ROOT_LNS_FIRST=2, off): with an incumbent at the start of the root heuristics, one LNS round
        runs before the dives and RENS; a round that does not close the gap leaves them to run after it (neos-960392:
        the FJ helper's mutation stream that finds its optimum runs while the root does, T-0923), and the rounds go on
        after them as one sequence. jobshop_medium_1, deterministic, one thread (root bound about 556, optimum 611):
        with the optimum as the start the round before the dives fails, and as the root after a start the rounds stop
        there (no second round); without a start the local MIP's point enters, the round improves it, and the rounds
        go on after the dives. How many rounds follow, and whether a restarted root has the 2000 LP iterations for a
        round of its own (the count line has every search's), depends on the path, so on the compiler: the counts are
        held against the log's lines. The count line is there with the switch, also where nothing was counted (the
        skip gaps set to the default, 0.005); off: no line, the round after the dives as before."""
        model = os.path.abspath(os.path.join(SOURCE, "benchmarks", "instances", "jobshop_medium_1.mps"))
        args = ["--threads", "1", "--deterministic", "--verbosity", "3"]
        line = (r"(?m)^Root LNS near the bound \(MILP_ROOT_LNS_SKIP_GAP=([\d.e-]+), "
                r"MILP_ROOT_RENS_SKIP_GAP=([\d.e-]+), MILP_ROOT_LNS_FIRST=2; every search of the solve\): LNS rounds "
                r"(\d+) run inside the 0\.5% skip \((\d+) improved\), (\d+) skipped outside it; RENS (\d+) run inside "
                r"it \((\d+) found\), (\d+) skipped outside it; (\d+) rounds before the dives \((\d+) improved, (\d+) "
                r"closed the gap\)$")
        first_root = re.compile(r"(?s)^.*?(?=^Restart 1:|^Branch-and-bound with)", re.M)

        def events(out):
            """The first root's LNS rounds, RENS and dives, in the order of the log."""
            root = first_root.match(out)
            self.assertIsNotNone(root)
            return re.findall(r"(?m)^  root (LNS round \d+: \w+|RENS|[\w-]+ diving)\b", root.group(0))

        with tempfile.TemporaryDirectory() as tmp:
            start = os.path.join(tmp, "start.sol")
            out = run(model, ["--threads", "1", "--sol", start], {})
            self.assertEqual(answer(out), ("OPTIMAL", 611.0))
            for given in ([], ["--start", start]):
                with self.subTest(start=bool(given)):
                    off = run(model, [*args, *given], {})
                    self.assertEqual(answer(off), ("OPTIMAL", 611.0))
                    self.assertNotIn("Root LNS near the bound", off)
                    seen = events(off)
                    self.assertIn("RENS", seen)
                    self.assertTrue(seen[-1].startswith("LNS round"), seen)  # after the dives and RENS
                    out = run(model, [*args, *given], {"MILP_ROOT_LNS_FIRST": "2"})
                    self.assertEqual(answer(out), ("OPTIMAL", 611.0))
                    seen = events(out)
                    dives = [e for e in seen if e.endswith("diving")]
                    self.assertGreaterEqual(len(dives), 1, seen)  # MILP_INC_DIVE_PACE=3 (T-1210) leaves one
                    # With the optimum as the start a round can only "improve" it by a rounding error.
                    self.assertIn(seen[0], ["LNS round 0: improved"] + ["LNS round 0: no"] * bool(given))
                    self.assertIn("RENS", seen[1:])
                    rest = seen[1 + max(seen.index("RENS"), *(seen.index(d) for d in dives)):]
                    self.assertEqual(bool(rest), seen[0] == "LNS round 0: improved", seen)
                    self.assertEqual([e.split(":")[0] for e in rest],
                                     [f"LNS round {k}" for k in range(1, len(rest) + 1)])
                    counts = re.search(line, out)
                    self.assertIsNotNone(counts, out[-3000:])
                    self.assertEqual(float(counts.group(1)), 0.005)
                    self.assertEqual(float(counts.group(2)), 0.005)
                    self.assertEqual([int(g) for g in counts.groups()[2:8]], [0] * 6)
                    # A search's round 0 is the one before its dives, as it has an incumbent by then.
                    first = re.findall(r"(?m)^  root LNS round 0: (\w+)", out)
                    closed = re.findall(r"(?m)^  root LNS before the dives closed the gap", out)
                    self.assertEqual([int(g) for g in counts.groups()[8:]],
                                     [len(first), first.count("improved"), len(closed)])
        # The skip gaps alone (MILP_ROOT_LNS_SKIP_GAP, MILP_ROOT_RENS_SKIP_GAP): the line with the values set, no round
        # before the dives.
        out = run(model, args, {"MILP_ROOT_LNS_SKIP_GAP": "0", "MILP_ROOT_RENS_SKIP_GAP": "0.01"})
        self.assertEqual(answer(out), ("OPTIMAL", 611.0))
        self.assertRegex(out, r"(?m)^Root LNS near the bound \(MILP_ROOT_LNS_SKIP_GAP=0, "
                              r"MILP_ROOT_RENS_SKIP_GAP=0\.01, MILP_ROOT_LNS_FIRST=0; .*; 0 rounds before the dives "
                              r"\(0 improved, 0 closed the gap\)$")
        self.assertEqual(events(out)[0], "RENS")

    def test_rins_fixset_skips_first_rins(self):
        """T-1109 (MILP_RINS_FIXSET=1, off; tests/test_heuristics.cpp has the rule itself): the first root RINS is not
        solved where the finished RENS fixed the same integers. jobshop_medium_1, deterministic, one thread: up to the
        first LNS round the solve is the one without the switch, and that round's mutation is the same sub-MIP (its
        slot and seed do not move). Whether a seed has a match depends on the path, so on the compiler: one of three
        must. Off, unset and 0: the same solve, no line."""
        model = os.path.abspath(os.path.join(SOURCE, "benchmarks", "instances", "jobshop_medium_1.mps"))

        def debug_run(seed, switches):
            env = {k: v for k, v in os.environ.items() if not k.startswith("MILP_")}
            env.update(switches, MILP_SUBMIP_DEBUG="1")
            r = subprocess.run([POPSO, model, "--time-limit", "60", "--mem-limit", "3000", "--threads", "1",
                                "--deterministic", "--seed", str(seed), "--verbosity", "3"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120, env=env)
            self.assertEqual(answer(r.stdout), ("OPTIMAL", 611.0))
            return r.stdout

        def sub_mips(out):
            """The sub-MIPs up to the end of the first LNS round, without their times."""
            head = re.match(r"(?s).*?^  root LNS round 0:", out, re.M)
            self.assertIsNotNone(head)
            return re.findall(r"(?m)^(sub-MIP: fixed .*), [\d.]+s \(presolve", head.group(0))

        def counts(out):
            return re.findall(r"(?m)^(Work|Nodes|LP iterations): (\d+)", out)

        skips = 0
        for seed in (1, 2, 3):
            with self.subTest(seed=seed):
                off = debug_run(seed, {})
                self.assertNotIn("MILP_RINS_FIXSET", off)
                self.assertNotIn("root RINS skipped", off)
                on = debug_run(seed, {"MILP_RINS_FIXSET": "1"})
                line = re.search(r"(?m)^First root RINS against a finished RENS \(MILP_RINS_FIXSET; every search of the "
                                 r"solve\): (\d+) candidates, (\d+) compared, (\d+) skipped$", on)
                self.assertIsNotNone(line, on[-3000:])
                candidates, compared, skipped = (int(g) for g in line.groups())
                self.assertGreaterEqual(candidates, compared)
                self.assertGreaterEqual(compared, skipped)
                self.assertEqual(skipped, len(re.findall(r"(?m)^  root RINS skipped: ", on)))
                skips += skipped
                if skipped == 0:
                    self.assertEqual(counts(on), counts(off))
                elif "root RINS skipped" in on[:on.index("  root LNS round 0:")]:
                    before, after = sub_mips(off), sub_mips(on)
                    self.assertEqual(len(after), len(before) - 1)
                    self.assertEqual(after, before[:-2] + before[-1:])  # RENS, (RINS,) mutation
                if seed == 1:
                    zero = debug_run(seed, {"MILP_RINS_FIXSET": "0"})
                    self.assertNotIn("MILP_RINS_FIXSET", zero)
                    self.assertEqual(counts(zero), counts(off))
                    self.assertEqual(counts(debug_run(seed, {"MILP_RINS_FIXSET": "1"})), counts(on))
        self.assertGreater(skips, 0)

    def test_detector_line_of_stage_beam(self):
        """T-0733 (MILP_STAGE_BEAM, 1 by default since T-0898; tests/test_stage_beam.cpp has the heuristic): the line of
        tools/regress_report.md is there whenever the switch is set, also where nothing was done, with counts that hold
        together, and benchmarks/run.py keeps what that report reads. Off: no line. With nothing set it is there for the
        model that the beam knows. The first model is a row of four holes, 1 0 1 1, and two jumps that leave one peg; in
        the second one transition is written the other way round. The report is a development tool that the public tree
        leaves out: there the test is skipped, as test_detector_line_of_pack_repair is."""
        sys.path[:0] = [os.path.join(SOURCE, "benchmarks"), os.path.join(SOURCE, "tools")]
        try:
            try:
                import regress_report
            except ImportError:
                self.skipTest("tools/regress_report.py is not in this tree (a development tool, left out of the "
                              "public one)")
            import run as bench
        finally:
            del sys.path[:2]

        def jumps(turned):
            """The model as MPS: x<t>_<i> the holes after t jumps, y<t>_<a> the jumps."""
            start, acts, stages = (1, 0, 1, 1), ((0, 1, 2), (1, 2, 3), (2, 1, 0), (3, 2, 1)), 2
            rows, cols, ones = [], {}, []
            for t in range(stages + 1):
                for i in range(4):
                    cols[f"x{t}_{i}"] = [("obj", 1)] if t == stages else []
            for t in range(stages):
                for a in range(len(acts)):
                    cols[f"y{t}_{a}"] = []
            for i in range(4):
                rows.append(f"s{i}")
                cols[f"x0_{i}"].append((f"s{i}", 1))
                ones += [f"s{i}"] * start[i]
            for t in range(stages):
                rows.append(f"c{t}")
                ones.append(f"c{t}")
                for a in range(len(acts)):
                    cols[f"y{t}_{a}"].append((f"c{t}", 1))
                for i in range(4):
                    sign = -1 if turned and (t, i) == (1, 2) else 1
                    rows.append(f"t{t}_{i}")
                    cols[f"x{t}_{i}"].append((f"t{t}_{i}", -sign))
                    cols[f"x{t + 1}_{i}"].append((f"t{t}_{i}", sign))
                    for a, (p, q, r) in enumerate(acts):
                        if i in (p, q, r):
                            cols[f"y{t}_{a}"].append((f"t{t}_{i}", sign * (-1 if i == r else 1)))
            return "\n".join(["NAME jumps", "ROWS", " N obj", *(f" E {r}" for r in rows), "COLUMNS",
                              *(f" {c} {r} {v}" for c, e in cols.items() for r, v in e),
                              "RHS", *(f" rhs {r} 1" for r in ones),
                              "BOUNDS", *(f" BV bnd {c}" for c in cols), "ENDATA", ""])

        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (("jumps", jumps(False)), ("turned", jumps(True))):
                (pathlib.Path(tmp) / (name + ".mps")).write_text(text)
            early = os.path.abspath(os.path.join(SOURCE, "benchmarks", "instances", "knapsack_tiny_1.mps"))
            for model, verdict in ((os.path.join(tmp, "jumps.mps"), "accepted"),
                                   (os.path.join(tmp, "turned.mps"), "near miss"), (early, "early reject")):
                with self.subTest(model=os.path.basename(model)):
                    args = ["--threads", "1", "--no-presolve"]
                    off = run(model, args, {"MILP_STAGE_BEAM": "0"})
                    self.assertNotIn("MILP_STAGE_BEAM", off)
                    out = run(model, args, {"MILP_STAGE_BEAM": "1"})
                    self.assertEqual(answer(out)[0], "OPTIMAL")
                    self.assertEqual(answer(out), answer(off))
                    counts = regress_report.detector_lines(out)["MILP_STAGE_BEAM"]
                    self.assertEqual(counts["value"], "1")
                    self.assertEqual(counts["attempts"], 1)
                    self.assertEqual(regress_report.contract(counts), [])
                    self.assertEqual(regress_report.classify(counts), verdict)
                    unset = run(model, args, {})
                    self.assertEqual(answer(unset), answer(off))
                    every = regress_report.detector_lines(unset)
                    self.assertEqual({k: every["MILP_STAGE_BEAM"][k] for k in ("value", "accepted", "work")},
                                     {k: counts[k] for k in ("value", "accepted", "work")})
                    self.assertEqual([k for k, c in every.items() if c["accepted"]],
                                     ["MILP_STAGE_BEAM"] if verdict == "accepted" else [])
                    short = run(model, [*args, "--verbosity", "1"], {})  # the default log (T-1344)
                    self.assertNotIn("Detector", short)
                    self.assertNotIn("Stage beam", short)
                    for k in ("scan_s", "action_s", "work", "peak_scratch_bytes"):
                        self.assertIsNotNone(counts[k])
                    log = pathlib.Path(tmp) / "log"
                    log.write_text(out)
                    self.assertEqual(bench.log_stats(log)["detectors"]["MILP_STAGE_BEAM"], counts)

    @staticmethod
    def root_dives(out):
        """(the root dives that ran, by rule; the thread counts on MILP_ROOT_DIVE_ONE's lines) in a -v3 log."""
        return (re.findall(r"(?m)^  root (fractional|coefficient|guided|vector-length) diving: ", out),
                re.findall(r"(?m)^Root dives: the vector-length dive alone at (\d+) threads? \(MILP_ROOT_DIVE_ONE=", out))

    def test_root_dive_one(self):
        """T-0986 (MILP_ROOT_DIVE_ONE=k, off): a solve with fewer than k threads runs the vector-length dive alone at the
        root, and says so once for each root; with k threads or more it is the solve without the switch. Both without
        MILP_INC_DIVE_PACE (3 by default since T-1210), which leaves this root one dive."""
        path = os.path.join("..", "..", "..", "benchmarks", "instances", "cflp_medium_1.mps")
        for threads in (1, 2, 4):
            args = ["--threads", str(threads), "--deterministic", "--node-limit", "300", "--verbosity", "3"]
            off = run(path, args, {"MILP_INC_DIVE_PACE": "0"})
            dives, acted = self.root_dives(off)
            self.assertIn("fractional", dives)
            self.assertIn("vector-length", dives)
            self.assertEqual(acted, [])
            for k in (0, 2, 3):
                with self.subTest(threads=threads, k=k):
                    out = run(path, args, {"MILP_INC_DIVE_PACE": "0", "MILP_ROOT_DIVE_ONE": str(k)})
                    dives, acted = self.root_dives(out)
                    if threads < k:
                        self.assertEqual(set(dives), {"vector-length"})
                        self.assertEqual(acted, [str(threads)] * len(dives))
                        continue
                    self.assertEqual(acted, [])
                    for line in ("Status", "Objective", "Bound", "Nodes", "LP iterations", "Work"):
                        self.assertEqual(re.search(r"(?m)^%s: .*$" % line, out).group(0),
                                         re.search(r"(?m)^%s: .*$" % line, off).group(0))

    def test_root_dive_one_beside_the_tree(self):
        """T-0986: at 4 threads the root heuristics may run beside the tree on one thread (MILP_ROOT_HEUR_RULE by its
        rule; MILP_ROOT_HEUR_ASYNC=4 always, which this test sets): the switch counts the solve's threads, not theirs,
        and leaves all the dives."""
        path = os.path.join("..", "..", "..", "benchmarks", "instances", "cflp_medium_1.mps")
        out = run(path, ["--threads", "4", "--verbosity", "3"], {"MILP_ROOT_DIVE_ONE": "3", "MILP_ROOT_HEUR_ASYNC": "4"})
        self.assertIn("  root heuristics beside the tree on 1 of 4 threads", out)
        dives, acted = self.root_dives(out)
        self.assertIn("fractional", dives)
        self.assertEqual(acted, [])
        self.assertEqual(answer(out)[0], "OPTIMAL")

    def dive_pace(self, out, value):
        """MILP_INC_DIVE_PACE=value in a -v3 log: (the kept dive of each root where it acted, the counts of the last
        line: roots, credits, first tree sub-MIPs brought forward), the lines checked against each other."""
        kept = re.findall(r"(?m)^Root dives: the (guided|vector-length) dive alone, the root has a point "
                          r"\(MILP_INC_DIVE_PACE=%d\)$" % value, out)
        line = re.findall(r"(?m)^One root dive where the root has a point \(MILP_INC_DIVE_PACE=%d; every search of the "
                          r"solve\): (\d+) roots, (\d+) credits, (\d+) first tree sub-MIPs brought forward$" % value, out)
        self.assertEqual(len(line), 1, out[-3000:])
        roots, credits, early = (int(g) for g in line[0])
        self.assertEqual(roots, len(kept))
        self.assertLessEqual(credits, roots)
        self.assertEqual(early, len(re.findall(r"(?m)^  first tree sub-MIP brought forward by the root dive's credit: ",
                                               out)))
        if value == 3 or credits == 0:
            self.assertEqual((credits, early), (0, 0))
        return kept, (roots, credits, early)

    @staticmethod
    def counts(out):
        return re.findall(r"(?m)^(Status|Objective|Bound|Nodes|LP iterations|Work): (.*)$", out)

    def test_inc_dive_pace(self):
        """T-1121 (MILP_INC_DIVE_PACE, 3 by default since T-1210; tests/test_root_dive_pace.cpp has the rules): a root that
        has a point as its dives are set up runs one of them, the vector-length dive (1) or the guided one (2, 3), and
        says so once for each root. 0: several dives, no line. Unset: 3. A solve repeats itself, and 2 is 3 where no
        first sub-MIP came by the credit: it enters no count."""
        path = os.path.join("..", "..", "..", "benchmarks", "instances", "cflp_medium_1.mps")
        for threads in (1, 4):
            args = ["--threads", str(threads), "--deterministic", "--node-limit", "300", "--verbosity", "3"]
            off = run(path, args, {"MILP_INC_DIVE_PACE": "0"})
            self.assertNotIn("MILP_INC_DIVE_PACE", off)
            self.assertLess(1, len(set(self.root_dives(off)[0])))
            on = {}
            for value in (1, 2, 3):
                with self.subTest(threads=threads, value=value):
                    on[value] = run(path, args, {"MILP_INC_DIVE_PACE": str(value)})
                    kept, (roots, _, _) = self.dive_pace(on[value], value)
                    self.assertGreater(roots, 0)
                    self.assertEqual(set(kept), {"vector-length" if value == 1 else "guided"})
                    self.assertEqual(self.root_dives(on[value])[0], kept)
                    again = run(path, args, {"MILP_INC_DIVE_PACE": str(value)})
                    self.assertEqual(self.counts(again), self.counts(on[value]))
            unset = run(path, args, {})
            self.assertEqual(self.dive_pace(unset, 3), self.dive_pace(on[3], 3))
            self.assertEqual(self.counts(unset), self.counts(on[3]))
            if self.dive_pace(on[2], 2)[1][2] == 0:
                self.assertEqual(self.counts(on[2]), self.counts(on[3]))

    def test_inc_dive_pace_needs_a_point(self):
        """T-1121: without a point at the root as its dives are set up (no feasibility jump, MILP_NO_FJ) all of them run
        and the solve is the one without the switch; jobshop_medium_1's restarted root has the point that the first one
        found, and only it runs one dive. Where the first root's heuristics run beside the tree (MILP_ROOT_HEUR_ASYNC=4)
        the switch leaves them alone."""
        def model(name):
            return os.path.join("..", "..", "..", "benchmarks", "instances", name + ".mps")

        args = ["--threads", "1", "--deterministic", "--node-limit", "100", "--verbosity", "3"]
        off = run(model("cflp_medium_1"), args, {"MILP_NO_FJ": "1", "MILP_INC_DIVE_PACE": "0"})
        for value in (1, 2, 3):
            with self.subTest(value=value):
                out = run(model("cflp_medium_1"), args, {"MILP_NO_FJ": "1", "MILP_INC_DIVE_PACE": str(value)})
                self.assertEqual(self.dive_pace(out, value), ([], (0, 0, 0)))
                self.assertEqual(self.counts(out), self.counts(off))
                out = run(model("jobshop_medium_1"), args, {"MILP_NO_FJ": "1", "MILP_INC_DIVE_PACE": str(value)})
                self.assertEqual(answer(out), ("OPTIMAL", 611.0))
                kept, _ = self.dive_pace(out, value)
                dives = self.root_dives(out)[0]
                self.assertIn("fractional", dives)
                self.assertEqual(len(kept), 1)
                self.assertEqual(dives[-1:], kept)
                self.assertEqual(dives.count("fractional"), 1)
        out = run(model("cflp_medium_1"), ["--threads", "4", "--verbosity", "3"],
                  {"MILP_INC_DIVE_PACE": "1", "MILP_ROOT_HEUR_ASYNC": "4"})
        self.assertIn("  root heuristics beside the tree on 1 of 4 threads", out)
        self.dive_pace(out, 1)
        first = re.split(r"(?m)^Restart\b", out)[0]  # a restarted root's heuristics run before its tree again
        self.assertNotIn("Root dives: ", first)
        self.assertIn("fractional", self.root_dives(first)[0])
        self.assertEqual(answer(out)[0], "OPTIMAL")

    def test_inc_dive_pace_credit(self):
        """T-1121: a kept dive that fails at its limit (5000 iterations here) counts three times in the interval test of
        the tree's first sub-MIP, and in no later one. cflp_hard_1 has about 9000 of the 20000 iterations set here at node
        10: with 1 and 2 the credit brings the first sub-MIP forward, with 3 there is none; with MILP_LNS_ITER_GAP=0 the
        spacing is by nodes alone and the credit does nothing. One root: with the restarts on, x86 (not arm64) fixes just
        enough columns for a second one, which starts without the first one's credit."""
        path = os.path.join("..", "..", "..", "benchmarks", "instances", "cflp_hard_1.mps")
        args = ["--threads", "1", "--deterministic", "--node-limit", "40", "--verbosity", "3"]
        small = {"MILP_ROOT_DIVE_MIN": "1", "MILP_ROOT_DIVE_VL_MIN": "1", "MILP_ROOT_DIVE_REL": "0.01",
                 "MILP_MAX_RESTARTS": "0", "MILP_TREE_RESTART": "0"}
        for value, gap, counts in ((1, 20000, (1, 1, 1)), (2, 20000, (1, 1, 1)), (3, 20000, (1, 0, 0)),
                                   (1, 0, (1, 1, 0))):
            with self.subTest(value=value, gap=gap):
                out = run(path, args, {**small, "MILP_LNS_ITER_GAP": str(gap), "MILP_INC_DIVE_PACE": str(value)})
                self.assertRegex(out, r"(?m)^  root (guided|vector-length) diving: failed at its limit, ")
                self.assertEqual(self.dive_pace(out, value)[1], counts)
                credit = re.findall(r"(?m)credit: node (\d+), (\d+) iterations \+ (\d+) \(MILP_INC_DIVE_PACE\)$", out)
                for node, iters, extra in credit:
                    self.assertGreaterEqual(int(node), 10)
                    self.assertLess(int(iters), gap)
                    self.assertGreaterEqual(int(iters) + int(extra), gap)
                    # Three times the dive's iterations, and the dive's own count in the search's once.
                    dive = re.search(r"(?m)^  root [a-z-]+ diving: .*, (\d+) iters \(budget", out)
                    self.assertEqual(int(extra), 3 * int(dive.group(1)))

    def test_oa_lp_backup(self):
        """T-1128 (MILP_OA_LP_BACKUP, off; tests/test_lp_backup.cpp has the rules and the enumerated optima): at a cone
        root without a point (no feasibility jump, MILP_NO_FJ) the LP sub-MIP is held back until the other root heuristics
        are joined. It does not run where one of them gave the incumbent, and runs once, after them, where their points
        are lost or refused (MILP_DEBUG_LP_BACKUP=1, 2). Off, unset and 0: the same solve, no line. A linear model: the
        same solve too, nothing held back. Every solve repeats itself."""
        held = "Root LP sub-MIP held back"
        total = (r"(?m)^LP sub-MIP held back at a cone root \(MILP_OA_LP_BACKUP; every search of the solve\): "
                 r"(\d+) held back, (\d+) run after the others, (\d+) of them accepted, (\d+) without budget$")
        model, bare = "t1128_selection.lp", {"MILP_NO_FJ": "1"}
        for threads in (1, 4):
            args = ["--threads", str(threads), "--deterministic", "--gap", "1e-9", "--verbosity", "3"]
            off = run(model, args, bare)
            self.assertNotIn("held back", off)
            self.assertEqual(answer(off)[0], "OPTIMAL")
            self.assertAlmostEqual(answer(off)[1], 6.900573946, places=6)
            self.assertRegex(off, r"(?m)^  root LP sub-MIP: ")
            zero = run(model, args, {**bare, "MILP_OA_LP_BACKUP": "0"})
            self.assertNotIn("held back", zero)
            self.assertEqual(self.counts(zero), self.counts(off))
            for debug in (0, 1, 2):
                with self.subTest(threads=threads, debug=debug):
                    switches = {**bare, "MILP_OA_LP_BACKUP": "1", "MILP_DEBUG_LP_BACKUP": str(debug)}
                    out = run(model, args, switches)
                    self.assertEqual(answer(out)[0], "OPTIMAL")
                    self.assertAlmostEqual(answer(out)[1], 6.900573946, places=6)
                    self.assertEqual(self.counts(run(model, args, switches)), self.counts(out))
                    behind = re.findall(r"(?m)^%s behind (\d+) other root heuristics \(MILP_OA_LP_BACKUP\)$" % held, out)
                    self.assertEqual(len(behind), 1)
                    ran = out.count(held + ": run, no other root heuristic gave an incumbent\n")
                    won = out.count(held + ": its point is the incumbent\n")
                    self.assertEqual(re.findall(total, out), [("1", str(ran), str(won), "0")])
                    self.assertLessEqual(won, ran)
                    self.assertEqual(len(re.findall(r"(?m)^  root LP sub-MIP: ", out)), ran)
                    if debug == 0:
                        self.assertEqual(ran, 0)
                        continue
                    self.assertEqual(ran, 1)
                    # The others end, then it starts, alone, and ends.
                    before, after = out.split(held + ": run, ")
                    tasks = r"(?m)^  root heuristic task \d+ of (\d+) done, "
                    self.assertEqual(re.findall(tasks, before), [behind[0]] * int(behind[0]))
                    self.assertEqual(re.findall(tasks, after), ["1"])
                    self.assertNotIn("  root LP sub-MIP: ", before)
                    self.assertEqual("root heuristic's point broken (MILP_DEBUG_LP_BACKUP)" in before, debug == 2)
        path = os.path.join("..", "..", "..", "benchmarks", "instances", "cflp_medium_1.mps")
        args = ["--threads", "1", "--deterministic", "--node-limit", "100", "--verbosity", "3"]
        off, on = (run(path, args, {**bare, "MILP_OA_LP_BACKUP": value}) for value in ("0", "1"))
        self.assertNotIn(held, on)
        self.assertEqual(re.findall(total, on), [("0", "0", "0", "0")])
        self.assertEqual(self.counts(on), self.counts(off))

    def test_oa_stall_conic_attempts(self):
        """T-1124 (MILP_OA_STALL, 1; tests/test_oa_stall.cpp has the count and the exact references): the tangent rounds
        at an integral point that stays, 3e-7 outside a cone and so within the LP's tolerance, end after three re-solves
        in place, but not while a conic solve of the fixed integers may still run: MILP_OA_INT_NLP_MAX of them, one a
        round from round MILP_OA_INT_NLP. Not set and 1: the same solve. 0: no line, and all 200 rounds. No line either
        where the rule ended no rounds (T-1143): the points inside the cone, and no cone at all."""
        text = ("min\n obj: t + 0.1 x + 0.2 y + 3 z\nst\n u_: u - 3 x - 4 y - 3 z = 0\n v_: v - 4 x - 3 y - 4 z = 0\n"
                " t_: t - 4.9999997 x - 4.9999997 y - 6 z = 0\n one: x + y + z = 1\n q: [ u^2 + v^2 - t^2 ] <= 0\n"
                "bounds\n 0 <= u <= 10\n 0 <= v <= 10\n 0 <= t <= 10\nbinary\n x y z\nend\n")
        line = (r"(?m)^Tangent rounds ended at an integral point that stays \(MILP_OA_STALL; every search of the solve\): "
                r"main search (\d+) nodes, at most (\d+) rounds avoided, (\d+) re-solves in place; "
                r"sub-MIPs (\d+) nodes, at most (\d+) rounds avoided, (\d+) re-solves in place$")

        def rounds(out):
            return len(re.findall(r"(?m)^  node 0 OA round \d+ \(integral point\): \d+ cuts, 0 LP iterations, optimal", out))

        def conic(out):
            return len(re.findall(r"(?m)^  conic subproblem: ", out))

        def counts(out):
            return re.findall(r"(?m)^(Work|Nodes|LP iterations): (\d+)", out)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "near_miss.lp")
            with open(path, "w") as f:
                f.write(text)
            for threads in (1, 4):
                args = ["--threads", str(threads), "--deterministic", "--verbosity", "3"]
                for conic_env, end, attempts in (({}, 6, 5), ({"MILP_OA_INT_NLP": "0"}, 3, 0),
                                                 ({"MILP_OA_INT_NLP_MAX": "0"}, 3, 0), ({"MILP_OA_INT_NLP_MAX": "1"}, 3, 1),
                                                 ({"MILP_OA_INT_NLP_MAX": "20"}, 21, 20), ({"MILP_OA_INT_NLP": "7"}, 12, 5)):
                    with self.subTest(threads=threads, conic=conic_env):
                        env = {"MILP_OA_DEBUG": "1", **conic_env}
                        off = run(path, args, {**env, "MILP_OA_STALL": "0"})
                        self.assertNotIn("MILP_OA_STALL", off)
                        self.assertEqual((rounds(off), conic(off)), (200, attempts))
                        on = run(path, args, env)
                        self.assertEqual(counts(run(path, args, {**env, "MILP_OA_STALL": "1"})), counts(on))
                        self.assertEqual((rounds(on), conic(on)), (end, attempts))
                        self.assertIn(f"  node 0: tangent rounds end at round {end}, the integral point stays (MILP_OA_STALL)", on)
                        self.assertEqual([tuple(map(int, m)) for m in re.findall(line, on)], [(1, 200 - end, end, 0, 0, 0)])
                        for out in (off, on):
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            self.assertAlmostEqual(objective, 5.0999997, delta=1e-8)
                inside = text.replace("4.9999997", "5.5")
                linear = "".join(row for row in inside.splitlines(True) if not row.startswith(" q: "))
                for name, other in (("inside", inside), ("linear", linear)):
                    with self.subTest(threads=threads, model=name):
                        idle = os.path.join(tmp, name + ".lp")
                        with open(idle, "w") as f:
                            f.write(other)
                        for env in ({}, {"MILP_OA_STALL": "1"}):
                            out = run(idle, args, env)
                            self.assertNotIn("Tangent rounds ended", out)
                            self.assertEqual(answer(out)[0], "OPTIMAL")
                            self.assertAlmostEqual(answer(out)[1], 5.6, places=6)

    def test_start_beats_near_convex(self):
        """T-1414 (MILP_START_BEATS, on since T-1422): six of T-0961's models, c (y - x) + q ((x - y)^2 - 2 d x y) over whole
        x and y in [0, R], not convex by d of 1e-12 to 1e-10. With MILP_NEAR_CONVEX=1 they are taken as convex, and the search
        ends OPTIMAL at a worse point than its own start, which is the optimum and holds (seen on arm64). With the switch the
        answer has that point, NUMERIC, and no bound above it. At the defaults (MILP_NEAR_CONVEX=2) it is the optimum."""
        # name, the linear terms, the three quadratic coefficients, R, the optimum
        models = (("near-003", "0.5 x - 0.5 y", "1.0", "2.0000000001", "1.0", 10000, -0.01000000082740371),
                  ("near-011", "0 x", "0.5", "1.000000000001", "0.5", 10000, -0.0001000088900582341),
                  ("near-031", "- 2.5 x + 2.5 y", "5.0", "10.0000000008", "5.0", 100000, -8.000000661922968),
                  ("near-047", "- 2.5 x + 2.5 y", "5.0", "10.00000000095", "5.0", 100000, -9.499991904249327),
                  ("near-059", "- 1.0 x + 1.0 y", "2.0", "4.00000000032", "2.0", 100000, -3.200000264769187),
                  ("near-079", "- 0.5 x + 0.5 y", "1.0", "2.00000000019", "1.0", 100000, -1.900000157206705))
        with tempfile.TemporaryDirectory() as tmp:
            for name, linear, xx, xy, yy, top, optimum in models:
                path = os.path.join(tmp, name + ".lp")
                with open(path, "w") as f:
                    f.write(f"Minimize\n cost: {linear} + [ {xx} x ^2 - {xy} x * y + {yy} y ^2 ]\nSubject To\n"
                            f" idle: x + y >= 0\nBounds\n 0 <= x <= {top}\n 0 <= y <= {top}\nGenerals\n x y\nEnd\n")
                for threads in ("1", "4"):
                    for mode in ([], ["--deterministic"]):
                        with self.subTest(model=name, threads=threads, mode=mode):
                            args = ["--threads", threads, *mode]
                            convex = {"MILP_NEAR_CONVEX": "1"}
                            self.assertNotIn("MILP_START_BEATS", run(path, args, {**convex, "MILP_START_BEATS": "0"}))
                            self.assertAlmostEqual(answer(run(path, args, {}))[1], optimum, delta=1e-6)
                            out = run(path, args, convex)
                            status, objective = answer(out)
                            self.assertIn(status, ("NUMERIC", "OPTIMAL"))
                            self.assertAlmostEqual(objective, optimum, delta=1e-6)
                            if status == "NUMERIC":
                                bound = re.search(r"(?m)^Bound: (\S+)", out)
                                if bound and bound.group(1) != "-":
                                    self.assertLessEqual(float(bound.group(1)), objective + 1e-9)

    def test_oa_honest_line(self):
        """T-1142 (MILP_OA_HONEST, 1; tests/test_oa_honest.cpp has the store and the exact references): the line of the
        points judged at the optimum of their integers is there where there were any, and never with the switch at 0. Not
        set and 1: the same solve. The model's best selection misses its cone by 3e-7 and has no optimum at 1e-9: solved
        for once, judged as with 0. Without the cone nothing is judged: no line (T-1182)."""
        text = ("min\n obj: t + 0.1 x + 0.2 y + 3 z\nst\n u_: u - 3 x - 4 y - 3 z = 0\n v_: v - 4 x - 3 y - 4 z = 0\n"
                " t_: t - 4.9999997 x - 4.9999997 y - 6 z = 0\n one: x + y + z = 1\n q: [ u^2 + v^2 - t^2 ] <= 0\n"
                "bounds\n 0 <= u <= 10\n 0 <= v <= 10\n 0 <= t <= 10\nbinary\n x y z\nend\n")
        of = r"(\d+) replaced, (\d+) assignments solved \((\d+) without an optimum\), (\d+) known, (\d+) node LPs with its tangents"
        line = (r"(?m)^Points judged at the optimum of their integers \(MILP_OA_HONEST; every search of the solve\): "
                rf"main search {of}; sub-MIPs {of}$")

        def counts(out):
            return re.findall(r"(?m)^(Work|Nodes|LP iterations): (\d+)", out)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "near_miss.lp")
            with open(path, "w") as f:
                f.write(text)
            for threads in (1, 4):
                with self.subTest(threads=threads):
                    args = ["--threads", str(threads), "--deterministic", "--verbosity", "3"]
                    off = run(path, args, {"MILP_OA_HONEST": "0"})
                    self.assertNotIn("MILP_OA_HONEST", off)
                    on = run(path, args, {})
                    self.assertEqual(counts(run(path, args, {"MILP_OA_HONEST": "1"})), counts(on))
                    found = [tuple(map(int, m)) for m in re.findall(line, on)]
                    self.assertEqual(len(found), 1)
                    replaced, solved, failed, known, nodes = found[0][:5]
                    self.assertEqual((replaced, nodes), (0, 0))
                    self.assertEqual(solved, failed)
                    self.assertGreaterEqual(failed, 1)
                    # T-1174: no optimum, so none with a proof, and no point at 1e-9 to prove.
                    proofs = re.findall(r"(?m)^Proofs of those optima \(MILP_OA_HONEST\): main search (\d+) by the LP's own point, "
                                        r"(\d+) by the conic method's, (\d+) after more tangents, (\d+) points without a proof; "
                                        r"sub-MIPs \d+, \d+, \d+, \d+$", on)
                    self.assertEqual(proofs, [("0", "0", "0", "0")])
                    self.assertGreaterEqual(known, 1)
                    self.assertIn("judged as it is (MILP_OA_HONEST)", on)
                    for out in (off, on):
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, 5.0999997, delta=1e-8)
                with self.subTest(threads=threads, model="linear"):
                    linear = os.path.join(tmp, "linear.lp")
                    with open(linear, "w") as f:
                        f.write("".join(row for row in text.splitlines(True) if not row.startswith(" q: ")))
                    out = run(linear, args, {})
                    self.assertNotIn("Points judged", out)
                    self.assertNotIn("Proofs of those optima", out)
                    self.assertNotIn("Leaves at a point", out)
                    self.assertEqual(answer(out)[0], "OPTIMAL")
                    self.assertAlmostEqual(answer(out)[1], 5.0999997, delta=1e-8)

    def test_oa_leaf_proof_line(self):
        """T-1175 (MILP_OA_LEAF_PROOF, on; tests/test_oa_leaf_proof.cpp has the two places and the fallback): the line of the
        leaves at a point of the conic method is there where a leaf met one, and never with the switch at 0. The model's leaf
        closed on such a point 5.8e-4 above its optimum. With MILP_OA_HONEST the point may be judged before that."""
        text = ("min\n obj: 1.801 x0 - 1.501 x1 + 1.501 x2 + 3.002 x3 + 1.201 x4 + 3.002 x5 - 1.083 w1 - 0.806 w4 - 1.864 w5"
                " + 0.607 w6 - 1.365 w7 + 0.799 w8 - 3.97e-10 y4 - 2.82e-09 y6\nst\n"
                " kn0: 7 x0 + x1 + 2 x2 + 6 x3 + x4 + 9 x5 <= 14\n kn1: x0 + 3 x1 + x2 + 4 x3 + x4 + 6 x5 >= 6\n"
                " tr1: 2 y4 + 2 y6 - 153900 x0 - 153900 x1 - 153900 x2 - 153900 x3 - 153900 x4 - 153900 x5 <= 866400\n"
                " rad: t - 0.48 x0 - 0.56 x1 - 0.15 x2 - 0.37 x3 - 0.55 x4 - 0.75 x5 = 1.73\n"
                " q: [ w1 ^ 2 + w4 ^ 2 + w5 ^ 2 + w6 ^ 2 + w7 ^ 2 + w8 ^ 2 - t ^ 2 ] <= 0\nbounds\n y4 <= 570000\n"
                " y6 <= 570000\n w1 free\n w4 free\n w5 free\n w6 free\n w7 free\n w8 free\nbinary\n x0 x1 x2 x3 x4 x5\nend\n")
        line = (r"(?m)^Leaves at a point of the conic method \(MILP_OA_LEAF_PROOF; every search of the solve\): main search asked "
                r"for a proof (\d+) times, (\d+) closed at a proven optimum, (\d+) by the bound alone, (\d+) given up; "
                r"sub-MIPs (\d+), \d+, \d+, \d+$")

        def counts(out):
            return re.findall(r"(?m)^(Work|Nodes|LP iterations): (\d+)", out)

        lines = 0
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "leaf.lp")
            with open(path, "w") as f:
                f.write(text)
            for threads in (1, 4):
                with self.subTest(threads=threads):
                    args = ["--threads", str(threads), "--deterministic", "--gap", "1e-6", "--abs-gap", "1e-9"]
                    self.assertNotIn("MILP_OA_LEAF_PROOF", run(path, args, {"MILP_OA_LEAF_PROOF": "0"}))
                    on = run(path, args, {})
                    self.assertEqual(counts(run(path, args, {"MILP_OA_LEAF_PROOF": "1"})), counts(on))
                    for out in (on, run(path, args, {"MILP_OA_HONEST": "0"})):
                        found = [tuple(map(int, m)) for m in re.findall(line, out)]
                        self.assertEqual(len(found), out.count("MILP_OA_LEAF_PROOF; every search"))
                        self.assertLessEqual(len(found), 1)
                        for asked, optimum, bound, given_up, asked_sub in found:
                            lines += 1
                            self.assertGreaterEqual(asked + asked_sub, 1)
                            self.assertGreaterEqual(asked, optimum + bound)
                            self.assertEqual(given_up, 0)
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, -7.55919394615, delta=1e-5)
        # Which search meets such a point is the platform's; one of them does, as in the unit test.
        self.assertGreaterEqual(lines, 1)

    def test_detector_line_of_group_lns(self):
        """T-0748 (MILP_GROUP_LNS, off; tests/test_group_lns.cpp has the scan and the step): the line of
        tools/regress_report.md is there whenever the switch is set, with counts that hold together, and the answer is
        the one without it. The first model is 14 items of three kinds, two places in the first of three stages and
        three later, an item staying where it is; in the second one item's first choice has lost its successor. Under a
        work limit shorter than RENS's allowance the step is left out. The report is a development tool that the public
        tree leaves out: there the test is skipped, as test_detector_line_of_pack_repair is."""
        sys.path[:0] = [os.path.join(SOURCE, "benchmarks"), os.path.join(SOURCE, "tools")]
        try:
            try:
                import regress_report
            except ImportError:
                self.skipTest("tools/regress_report.py is not in this tree (a development tool, left out of the "
                              "public one)")
            import run as bench
        finally:
            del sys.path[:2]

        def staged(broken):
            """The model as MPS: x<stage>_<place>_<item>, y<stage>_<place>_<kind>, z<stage>_<place>_<two kinds>."""
            items, kinds, places, demand = 14, 3, (2, 3, 3), (5, 11, 14)
            state = 748

            def draw(top):
                nonlocal state
                state = state * 48271 % 2147483647
                return 1 + state % top

            rows, cols, rhs, first = [], {}, [], []
            for t, d in enumerate(demand):
                last = t + 1 == len(demand)
                rows.append(("G", f"d{t}"))
                rhs.append((f"d{t}", d))
                for i in range(items):
                    rows.append(("E" if last else "L", f"i{t}_{i}"))
                    rhs.append((f"i{t}_{i}", 1))
                for p in range(places[t]):
                    for k in range(kinds):
                        cols[f"y{t}_{p}_{k}"] = []
                    for i in range(items):
                        x = f"x{t}_{p}_{i}"
                        rows.append(("L", f"g{t}_{p}_{i}"))
                        cols.setdefault(x, []).extend([("obj", draw(60)), (f"d{t}", 1), (f"i{t}_{i}", 1),
                                                       (f"g{t}_{p}_{i}", 1)])
                        cols[f"y{t}_{p}_{i % kinds}"].append((f"g{t}_{p}_{i}", -1))
                        if t == 0:
                            first.append(x)
                        if not last and not (broken and (t, p, i) == (0, 1, 3)):
                            rows.append(("L", f"c{t}_{p}_{i}"))
                            cols[x].append((f"c{t}_{p}_{i}", 1))
                            cols[f"x{t + 1}_{p}_{i}"] = [(f"c{t}_{p}_{i}", -1)]
                    for a in range(kinds):
                        for b in range(a + 1, kinds):
                            pair = f"p{t}_{p}_{a}{b}"
                            rows.append(("L", pair))
                            rhs.append((pair, 1))
                            cols[f"y{t}_{p}_{a}"].append((pair, 1))
                            cols[f"y{t}_{p}_{b}"].append((pair, 1))
                            cols[f"z{t}_{p}_{a}{b}"] = [("obj", draw(120)), (pair, -1)]
            return "\n".join(["NAME staged", "ROWS", " N obj", *(f" {s} {r}" for s, r in rows), "COLUMNS",
                              *(f" {c} {r} {v}" for c, e in cols.items() for r, v in e),
                              "RHS", *(f" rhs {r} {v}" for r, v in rhs), "BOUNDS",
                              *(f" {'BV bnd ' + c if c in first else 'UP bnd ' + c + ' 1'}" for c in cols if c[0] == "x"),
                              "ENDATA", ""])

        with tempfile.TemporaryDirectory() as tmp:
            for name, broken in (("staged", False), ("broken", True)):
                (pathlib.Path(tmp) / (name + ".mps")).write_text(staged(broken))
            model = os.path.join(tmp, "staged.mps")
            early = os.path.abspath(os.path.join(SOURCE, "benchmarks", "instances", "knapsack_tiny_1.mps"))
            args = ["--threads", "1", "--deterministic"]
            for path, recognized, first_pass in ((model, 1, 0), (os.path.join(tmp, "broken.mps"), 0, 0), (early, 0, 1)):
                with self.subTest(model=os.path.basename(path)):
                    off = run(path, args, {"MILP_GROUP_LNS": "0"})
                    self.assertNotIn("Detector MILP_GROUP_LNS", off)
                    self.assertNotIn("Group LNS", off)
                    out = run(path, args, {"MILP_GROUP_LNS": "1"})
                    self.assertEqual(answer(out)[0], "OPTIMAL")
                    self.assertEqual(answer(out), answer(off))
                    counts = regress_report.detector_lines(out)["MILP_GROUP_LNS"]
                    self.assertEqual(counts["attempts"], 1)
                    self.assertEqual(counts["recognized"], recognized)
                    self.assertEqual(counts["early_rejects"], first_pass)
                    self.assertEqual(regress_report.contract(counts), [])
                    if recognized:
                        self.assertRegex(out, r"Group LNS over the whole solve \(MILP_GROUP_LNS=1\): .* 1 solved: ")
                    log = pathlib.Path(tmp) / "log"
                    log.write_text(out)
                    self.assertEqual(bench.log_stats(log)["detectors"]["MILP_GROUP_LNS"], counts)
            out = run(model, [*args, "--work-limit", "500000000"], {"MILP_GROUP_LNS": "1"})
            self.assertRegex(out, r"Group LNS over the whole solve .* 1 without the budget, 0 solved: ")

    def test_concurrent_lp_after_root_restart(self):
        """T-1029 (MILP_CONCURRENT_RESTART=1, off): the first LP after a root restart is raced against the barrier too,
        by the first root's size rule. Knapsacks of 120 binaries whose root fixes a third or more of them and restarts
        (the thresholds lowered), the size rule and the delay set so that every root LP is raced: off, the first root
        alone; on, the restarted root too, but not the root after a restart inside the tree (seed 3 has one). Whether
        a run restarts depends on its timing, so each run is held against its own log and one of the three must
        restart. Deterministic mode never races. MILP_ROOT_TREE_EARLY=0: with its default (T-1255) the root goes on
        beside RENS, whose point fixes the columns, and the restart is one inside the tree instead."""
        every = {"MILP_RESTART_FRAC": "0.001", "MILP_RESTART_FRAC2": "0.001", "MILP_RESTART_MIN": "1",
                 "MILP_RESTART_MINRED": "0", "MILP_RESTART_WORK": "1e9", "MILP_CONCURRENT_MIP_NNZ": "1",
                 "MILP_CONCURRENT_DELAY": "0", "MILP_ROOT_TREE_EARLY": "0"}

        def knapsack(seed, n=120, m=3):
            rng = random.Random(seed)
            draw = lambda k: int(rng.random() * k)
            a = [[10 + draw(91) for _ in range(n)] for _ in range(m)]
            cost = [round(draw(41) + sum(row[j] for row in a) / m) for j in range(n)]
            terms = lambda v: " + ".join(f"{v[j]} x{j}" for j in range(n))
            return "\n".join(["Maximize", " obj: " + terms(cost), "Subject To",
                              *(f" c{i}: {terms(row)} <= {int(0.4 * sum(row))}" for i, row in enumerate(a)),
                              "Binary", " " + " ".join(f"x{j}" for j in range(n)), "End", ""])

        def races(out):
            """Races at the first root, after the root restarts, and after a restart inside the tree."""
            first, *rest = re.split(r"(?m)^Restart \d+: ", out)
            rest, *tree = re.split(r"(?m)^Restart: .* in the tree ", "".join(rest), maxsplit=1)
            return tuple(len(re.findall(r"(?m)^Concurrent LP: ", s)) for s in (first, rest, "".join(tree)))

        restarted = 0
        with tempfile.TemporaryDirectory() as tmp:
            for seed, best in ((3, 4172.0), (5, 4154.0), (8, 4268.0)):
                model = os.path.join(tmp, f"knapsack{seed}.lp")
                pathlib.Path(model).write_text(knapsack(seed))
                args = ["--threads", "2", "--gap", "0"]
                for switch in ("0", "1"):
                    with self.subTest(seed=seed, switch=switch):
                        out = run(model, args, {**every, "MILP_CONCURRENT_RESTART": switch})
                        self.assertEqual(answer(out), ("OPTIMAL", best))
                        first, after, in_tree = races(out)
                        self.assertEqual((first, in_tree), (1, 0))
                        if switch == "0":
                            self.assertEqual(after, 0)
                        elif re.search(r"(?m)^Restart 1: ", out):
                            restarted += 1
                            self.assertGreaterEqual(after, 1)
                out = run(model, [*args, "--deterministic"], {**every, "MILP_CONCURRENT_RESTART": "1"})
                self.assertEqual(answer(out), ("OPTIMAL", best))
                self.assertEqual(races(out), (0, 0, 0))
        self.assertGreaterEqual(restarted, 1)

    def test_lazy_harris(self):
        """T-1071 (MILP_LP_LAZY_HARRIS=1, off; tests/test_lp_lazy_harris.cpp): the switch from the environment, the signed
        Harris bound (MILP_LP_HARRIS_SIGNED=1, read once per process) that keeps every division, and the size of the
        first presolved problem that a root restart keeps though its own problem is smaller. Each pair has the same
        answer, nodes, LP iterations, work and ratio tests, and MILP_DEBUG_LP_LAZY=2 compares every one with the ordinary."""
        line = re.compile(r"(?m)^Ratio test divisions .*: (\d+) tests, \d+ row entries, (\d+) candidates; of the size (\d+)"
                          r" tests, \d+ candidates; exponents read in (\d+) tests for \d+ candidates, (\d+) divisions put"
                          r" off; .* (\d+) divisions made$")

        def cover(n, m=16, per_col=10):
            rng = random.Random(1071)
            draw = lambda k: int(rng.random() * k)
            rows = [[] for _ in range(m)]
            for j in range(n):
                for i in sorted(range(m), key=lambda _: rng.random())[:per_col]:
                    rows[i].append((1 + draw(4), j))
            cost = " + ".join(f"{8 + draw(1000)} x{j}" for j in range(n))
            return "\n".join(["Minimize", " obj: " + cost, "Subject To",
                              *(f" c{i}: " + " + ".join(f"{v} x{j}" for v, j in r) + f" >= {sum(v for v, _ in r) // 20}"
                                for i, r in enumerate(rows)),
                              "Binary", " " + " ".join(f"x{j}" for j in range(n)), "End", ""])

        def path(out):
            return [re.search(rf"(?m)^{key}: .*$", out).group(0)
                    for key in ("Status", "Objective", "Bound", "Nodes", "LP iterations", "Work")]

        with tempfile.TemporaryDirectory() as tmp:
            model = os.path.join(tmp, "cover.lp")
            pathlib.Path(model).write_text(cover(1200))
            # One thread: with two, an LP whose work is not charged runs or not by the threads' order (the switch off too).
            args = ["--threads", "1", "--deterministic", "--node-limit", "20", "--verbosity", "2"]
            for signed in ("0", "1"):
                with self.subTest(signed=signed):
                    off = run(model, args, {"MILP_LP_HARRIS_SIGNED": signed, "MILP_DEBUG_LP_LAZY": "1"})
                    on = run(model, args, {"MILP_LP_HARRIS_SIGNED": signed, "MILP_DEBUG_LP_LAZY": "2",
                                           "MILP_LP_LAZY_HARRIS": "1"})
                    self.assertEqual(path(on), path(off))
                    tests, candidates, sized, used, put_off, made = map(int, line.search(off).groups())
                    self.assertGreater(sized, 0)
                    self.assertEqual((used, put_off, made), (0, 0, candidates))
                    after = tuple(map(int, line.search(on).groups()))
                    self.assertEqual(after[:3], (tests, candidates, sized))
                    if signed == "1":
                        self.assertEqual(after[3:], (0, 0, candidates))
                    else:
                        self.assertGreater(after[4], 0)
                        self.assertLess(after[5], candidates)
            self.assertNotIn("Ratio test divisions", run(model, args, {"MILP_LP_LAZY_HARRIS": "1"}))
            # Without sub-MIPs and level solves every LP is the search's own: all of them have the size, those after the
            # restart too.
            restart = {"MILP_RESTART_FRAC": "0.001", "MILP_RESTART_FRAC2": "0.001", "MILP_RESTART_MIN": "1",
                       "MILP_RESTART_MINRED": "0", "MILP_RESTART_WORK": "1e9", "MILP_NO_SUBMIP": "1",
                       "MILP_LEVEL_CLIMB": "0"}
            out = run(model, args, {**restart, "MILP_DEBUG_LP_LAZY": "2", "MILP_LP_LAZY_HARRIS": "1"})
            cols = [int(c) for c in re.findall(r"(?m)^Presolve: .* -> \d+ rows, (\d+) cols, ", out)]
            self.assertGreaterEqual(cols[0], 1024)
            self.assertLess(cols[1], 1024)
            tests, _, sized, used, put_off, _ = map(int, line.search(out).groups())
            self.assertEqual(sized, tests)
            self.assertGreater(used, 0)
            self.assertGreater(put_off, 0)

    def test_pivot_mask(self):
        """T-1074 (MILP_LP_PIVOT_MASK=1, off; tests/test_lp_pivot_mask.cpp): the switch from the environment, and the size of
        the first presolved problem that a root restart keeps. Same answer, nodes, LP iterations, work and pivot rows, and
        MILP_DEBUG_LP_PIVOT_MASK=2 compares every row with the ordinary scatter."""
        line = re.compile(r"(?m)^Pivot row masks .*: (\d+) rows scattered, (\d+) entries, (\d+) basic; .* of the size (\d+)"
                          r" rows, .*; (\d+) rows with masks, \d+ words, .* (\d+) entries dropped, .* (\d+) updates made; .*,"
                          r" (\d+) rows over the memory cap, \d+ bytes$")

        def blocks(count, rows=8, cols=10):
            rng = random.Random(1074)
            draw = lambda k: int(rng.random() * k)
            names = [f"x{j}" for j in range(count * cols)]
            out = ["Minimize", " obj: " + " + ".join(f"{1 + draw(50)} {x}" for x in names), "Subject To"]
            for k in range(count):
                for i in range(rows):
                    r = [(1 + draw(7), k * cols + j) for j in range(cols) if draw(10) < 6]
                    if r:
                        out.append(f" c{k}_{i}: " + " + ".join(f"{v} x{j}" for v, j in r) + f" >= {sum(v for v, _ in r)}")
            for i in range(3):
                out.append(f" l{i}: " + " + ".join(f"x{k * cols + draw(cols)}" for k in range(count)) + f" >= {count}")
            return "\n".join([*out, "Bounds", *(f" {x} <= {1 + draw(3)}" for x in names), "General", " " + " ".join(names),
                              "End", ""])

        def path(out):
            return [re.search(rf"(?m)^{key}: .*$", out).group(0)
                    for key in ("Status", "Objective", "Bound", "Nodes", "LP iterations", "Work")]

        with tempfile.TemporaryDirectory() as tmp:
            model = os.path.join(tmp, "blocks.lp")
            pathlib.Path(model).write_text(blocks(100))
            args = ["--threads", "1", "--deterministic", "--node-limit", "5", "--verbosity", "2"]  # 1: test_lazy_harris
            off = run(model, args, {"MILP_DEBUG_LP_PIVOT_MASK": "1"})
            on = run(model, args, {"MILP_DEBUG_LP_PIVOT_MASK": "2", "MILP_LP_PIVOT_MASK": "1"})
            self.assertEqual(path(on), path(off))
            rows, entries, basic, sized, used, dropped, made, over = map(int, line.search(off).groups())
            self.assertGreater(sized, 0)
            self.assertEqual((used, dropped, made, over), (0, 0, entries, 0))
            after = tuple(map(int, line.search(on).groups()))
            self.assertEqual(after[:4], (rows, entries, basic, sized))
            self.assertEqual(after[4], sized)
            self.assertGreater(after[5], 0)
            self.assertEqual(after[5] + after[6], entries)
            self.assertEqual(after[7], 0)
            self.assertNotIn("Pivot row", run(model, args, {"MILP_LP_PIVOT_MASK": "1"}))

    def test_clique_merge_keeps_pair_rows(self):
        """T-1380 (tests/test_presolve.cpp): the clique merging removes a pair row without a clique row in its place, in
        whatever order it takes the rows. The presolved search's point is then refused and the model solved again without
        presolve. With MILP_CLIQUE_MERGE_KEEP (on since T-1422) the row stays: one solve. The other steps would take the rows
        first."""
        only = {"MILP_PRESOLVE_OFF": "bounds,coef,parallel,parallel_cols,dominated,dual,dual_agg,aggregation,cliqueext,"
                                     "substitution,probing,sparsify,implint,group_prop,int_div,merge_items,vi_agg,"
                                     "vi_binary_early,parity_fix"}
        args = ["--threads", "1", "--deterministic", "--verbosity", "2"]
        lost, again = "pair rows removed without a clique row that covers them", "re-solving without presolve"
        off = run("clique_merge_pair_row.lp", args, {**only, "MILP_CLIQUE_MERGE_KEEP": "0"})
        self.assertEqual(answer(off), ("OPTIMAL", 20.0))
        self.assertIn(f"Clique merging: 1 {lost}, 1 of them implied by no other set-packing row", off)
        self.assertIn(again, off)
        on = run("clique_merge_pair_row.lp", args, only)
        self.assertEqual(answer(on), ("OPTIMAL", 20.0))
        self.assertIn("Clique merging: 1 cliques not added, their one pair row kept", on)
        self.assertNotIn(lost, on)
        self.assertNotIn(again, on)

    def test_fold_split_early_clock(self):
        """T-1117 (MILP_FOLD_SPLIT_EARLY, 1; tests/test_int_fold.cpp): a deterministic solve whose answer on the integer
        fold cannot be split (MILP_DEBUG_FOLD_SPLIT) is the solve without the switch, at any speed of the clock and whatever
        the thread beside the search has split by then: with level 1 and this time limit nothing, with level 2 the answer
        itself or, with the fault 2, the first incumbent."""
        def groups(seed, kinds=10, bins=5):
            rng = random.Random(seed)
            draw = lambda lo, hi: lo + int(rng.random() * (hi - lo + 1))
            cost, rows, fill, n, total = [], [], [[] for _ in range(bins)], 0, 0
            for _ in range(kinds):
                price, size = [draw(10, 60) for _ in range(bins)], draw(5, 60)
                for _ in range(draw(3, 6)):
                    rows.append(" + ".join(f"x{n + b}" for b in range(bins)) + " = 1")
                    for b in range(bins):
                        cost.append(f"{price[b]} x{n + b}")
                        fill[b].append(f"{size} x{n + b}")
                    n, total = n + bins, total + size
            rows += [" + ".join(f) + f" <= {int(1.02 * total / bins) + 1}" for f in fill]
            return "\n".join(["Minimize", " obj: " + " + ".join(cost), "Subject To",
                              *(f" r{i}: {r}" for i, r in enumerate(rows)), "Binary",
                              " " + " ".join(f"x{j}" for j in range(n)), "End", ""])

        def path(out):
            return [re.search(rf"(?m)^{key}: .*$", out).group(0) for key in ("Status", "Objective", "Bound", "Nodes", "Work")]

        # MILP_MERGE_ITEMS would take these groups in presolve (T-0962).
        args = ["--threads", "1", "--deterministic", "--time-limit", "1000000"]
        held = 0
        with tempfile.TemporaryDirectory() as tmp:
            for seed in (2, 5):
                model = os.path.join(tmp, f"groups{seed}.lp")
                pathlib.Path(model).write_text(groups(seed))
                off = run(model, args, {"MILP_MERGE_ITEMS": "0", "MILP_FOLD_SPLIT_EARLY": "0", "MILP_DEBUG_FOLD_SPLIT": "1"})
                self.assertIn("could not be split", off)
                self.assertEqual(answer(off)[0], "OPTIMAL")
                for level, fault, scale in itertools.product("12", "12", ("1", "50", "200")):
                    with self.subTest(seed=seed, level=level, fault=fault, scale=scale):
                        early = {} if level == "1" else {"MILP_FOLD_SPLIT_EARLY": level}  # not set: 1
                        out = run(model, args, {"MILP_MERGE_ITEMS": "0", **early,
                                                "MILP_DEBUG_FOLD_SPLIT": fault, "MILP_DEBUG_CLOCK_SCALE": scale})
                        self.assertEqual(path(out), path(off))
                        self.assertIn("Integer fold: its bound", out)
                        held += "kept for the time limit" in out
        self.assertGreater(held, 0)  # of 12 solves with level 2

    def test_cds_prove(self):
        """T-1223 (MILP_CDS_PROVE, on by default): the clause learner's proof ends the solve with the status, the bound
        and the gap of a closed search, and the point comes through postsolve (the solution file, two columns of which
        presolve removes). Three equations over 20 binaries with rows in sevenths, which the learner searches as
        integral relaxations; with a hidden point (OPTIMAL) or a side of half the sum (INFEASIBLE). The answers are
        those of the search without it, in each mode. With one deterministic thread the learner's first piece is
        done before the tree is; beside more threads whether it is depends on the model (deterministic) or on time. A
        continuous column: refused, with a line at verbosity 2 that says so and none by default."""
        def splits(seed, hidden, continuous=False, n=20):
            g = random.Random(seed)
            x = [f"x{j}" for j in range(n)]
            cost = [g.randint(-5, 9) for _ in x]
            point = [g.randint(0, 1) for _ in x]
            text = ["minimize", " obj: " + " + ".join(f"{c} {v}" for c, v in zip(cost, x)) + " + 2 y + 3 z"
                    + (" + 1.7 w" if continuous else ""), "subject to"]
            for i in range(3):
                a = [g.randint(0, 99) for _ in x]
                side = sum(u * v for u, v in zip(a, point)) if hidden else sum(a) // 2
                text.append(f" r{i}: " + " + ".join(f"{u / 7!r} {v}" for u, v in zip(a, x)) + f" = {side / 7!r}")
            if continuous:
                text += [" soft1: 2.5 x1 + 1.5 x2 + x3 + w >= 3.1", " soft2: x4 + 2.2 x5 + 1.3 x6 + w >= 2.9"]
            text += [" twice: y + 2 x0 = 4", " fixed: z = 3", "bounds", " y <= 9", " z <= 9", "general", " y z",
                     "binary", " " + " ".join(x), "end"]
            return "\n".join(text) + "\n"

        proofs = {"OPTIMAL": 0, "INFEASIBLE": 0}
        with tempfile.TemporaryDirectory() as tmp:
            model, sol = os.path.join(tmp, "split.lp"), os.path.join(tmp, "split.sol")
            for hidden, seed in itertools.product((True, False), range(3)):
                pathlib.Path(model).write_text(splits(seed, hidden))
                off = run(model, ["--threads", "1", "--deterministic"], {"MILP_CDS_PROVE": "0"})
                self.assertNotIn("Clause learner", off)
                status, objective = answer(off)
                self.assertEqual(status, "OPTIMAL" if hidden else "INFEASIBLE")
                for args in (["--threads", "1", "--deterministic"], ["--threads", "4", "--deterministic"],
                             ["--threads", "1"], ["--threads", "4"]):
                    with self.subTest(hidden=hidden, seed=seed, args=args):
                        pathlib.Path(sol).unlink(missing_ok=True)
                        out = run(model, [*args, "--sol", sol], {})
                        self.assertEqual(answer(out), (status, objective))
                        self.assertRegex(out, r"(?m)^Clause learner: 3 rows relaxed to integral ones, ")
                        proved = re.search(r"(?m)^Clause learner \(MILP_CDS_PROVE\): no point .*exists, "
                                           r"(optimal|infeasible) \(", out)
                        if proved:
                            self.assertEqual(proved.group(1), status.lower())
                            proofs[status] += len(args) == 3 and args[1] == "1"
                        if hidden:
                            self.assertRegex(out, rf"(?m)^Bound: {re.escape(f'{objective:g}')}$")
                            self.assertRegex(out, r"(?m)^Gap: 0\.0000%$")
                            values = dict(re.findall(r"(?m)^(\w+)\s+(\S+)", pathlib.Path(sol).read_text()))
                            self.assertEqual(float(values["z"]), 3.0)
                            self.assertEqual(float(values["y"]) + 2 * float(values.get("x0", 0)), 4.0)
            # A deterministic tree without jobs beside it (MILP_DET_NO_JOBS) has no place for the pieces, and says so.
            pathlib.Path(model).write_text(splits(0, True))
            args = ["--threads", "4", "--deterministic"]
            out = run(model, args, {"MILP_DET_NO_JOBS": "1"})
            self.assertIn("Clause learner (MILP_CDS_PROVE): this tree runs no jobs beside it (MILP_DET_NO_JOBS), it ends", out)
            self.assertRegex(out, r"(?m)^Clause learner: 0 pieces, ")
            self.assertEqual(answer(out), answer(run(model, args, {"MILP_CDS_PROVE": "0", "MILP_DET_NO_JOBS": "1"})))
            # Memory: from 55% of the limit (what the process held when the tree began; the tree's own answer to it starts
            # at 60%, the stop is at 95%) the learner ends and the tree goes on. Limits a factor 1.3 apart meet that range.
            pathlib.Path(model).write_text(splits(0, True))
            status, objective = answer(run(model, ["--threads", "4"], {"MILP_CDS_PROVE": "0"}))
            limit, ended = 2, 0
            while limit < 4000:
                out = run(model, ["--threads", "4", "--mem-limit", str(limit)], {})
                gave_way = "Clause learner (MILP_CDS_PROVE): the memory is the tree's, it ends" in out
                ended += gave_way
                if answer(out)[0] != "MEMORY_LIMIT":
                    self.assertEqual(answer(out), (status, objective))
                    if not gave_way:
                        break
                limit = max(limit + 1, limit * 13 // 10)
            self.assertGreater(ended, 0)
            pathlib.Path(model).write_text(splits(0, True, continuous=True))
            self.assertNotIn("Clause learner", run(model, ["--threads", "1", "--deterministic", "--verbosity", "1"], {}))
            out = run(model, ["--threads", "1", "--deterministic"], {})
            self.assertRegex(out, r"(?m)^Clause learner as a prover \(MILP_CDS_PROVE\): not used, 1 of \d+ columns are "
                                  r"continuous$")
            self.assertEqual(answer(out)[0], "OPTIMAL")
        self.assertGreater(proofs["OPTIMAL"], 0)
        self.assertGreater(proofs["INFEASIBLE"], 0)

    def test_cds_prove_branch_first(self):
        """T-1223 beside T-1214 (MILP_CDS_PROVE with MILP_LNS_BRANCH_FIRST, both defaults): a worker that has left its
        node runs the sub-MIP it owes and then the learner's piece, perhaps after the tree has ended, which stops the
        sub-MIP (MILP_LNS_END_STOP) or not. Knapsacks with a tree and such calls: the answers are those without them."""
        def knapsacks(seed, cols=40, rows=5):
            g = random.Random(seed)
            a = [[g.randint(10, 1000) for _ in range(cols)] for _ in range(rows)]
            cost = [sum(r[j] for r in a) // rows + g.randint(0, 500) for j in range(cols)]

            def line(c):
                return " + ".join(f"{v} x{j}" for j, v in enumerate(c))
            return "\n".join(["maximize", " obj: " + line(cost), "subject to",
                              *(f" r{i}: {line(r)} <= {sum(r) // 2}" for i, r in enumerate(a)),
                              "binary", " " + " ".join(f"x{j}" for j in range(cols)), "end"]) + "\n"

        calls = pieces = 0
        with tempfile.TemporaryDirectory() as tmp:
            model = os.path.join(tmp, "knapsacks.lp")
            for seed in range(3):
                pathlib.Path(model).write_text(knapsacks(seed))
                expected = solve(model, ["--threads", "1", "--deterministic", "--gap", "0"], {"MILP_CDS_PROVE": "0"})
                self.assertEqual(expected[0], "OPTIMAL")
                for end_stop in ("1", "0"):
                    with self.subTest(seed=seed, end_stop=end_stop):
                        out = run(model, ["--threads", "4", "--gap", "0", "--verbosity", "2"],
                                  {"MILP_LNS_END_STOP": end_stop})
                        self.assertEqual(answer(out), expected)
                        m = re.search(r"(?m)^Tree sub-MIP calls after their node's branching .*: (\d+), ", out)
                        calls += int(m.group(1)) if m else 0
                        m = re.search(r"(?m)^Clause learner: (\d+) pieces, ", out)
                        pieces += int(m.group(1)) if m else 0
        self.assertGreater(calls, 0)
        self.assertGreater(pieces, 0)

    def test_cds_prove_follow(self):
        """T-1234 (MILP_CDS_PROVE_FOLLOW, off by default): in the deterministic tree, while the bound stands still, the
        learner's piece goes on past its own points and may be as large as the last round pays for. Clauses of three
        with a hidden point, costs 1 to 5 (the learner finds better points one by one): it does more work than without
        the switch, two runs agree in all counts, and the answers are those of the search without the learner, also
        where its proof comes after points of its own. With MILP_CDS_PROVE=0 the switch does nothing."""
        def clauses(seed, n):
            g = random.Random(seed)
            point = [g.randint(0, 1) for _ in range(n)]
            text = ["minimize", " obj: " + " + ".join(f"{g.randint(1, 5)} x{j}" for j in range(n)), "subject to"]
            rows = 0
            while rows < 21 * n // 5:
                c = [(j, g.randint(0, 1)) for j in g.sample(range(n), 3)]
                if any(point[j] == v for j, v in c):
                    text.append(f" r{rows}: " + " ".join(("+ " if v else "- ") + f"x{j}" for j, v in c)
                                + f" >= {1 - sum(1 - v for _, v in c)}")
                    rows += 1
            return "\n".join([*text, "binary", " " + " ".join(f"x{j}" for j in range(n)), "end"]) + "\n"

        def counts(out):
            learner = re.search(r"(?m)^Clause learner: (\d+) pieces, (\S+) work units in \S+ beside (\S+) of the tree, (\d+)", out)
            return (re.findall(r"(?m)^(?:Status|Objective|Bound|Nodes|Work): .*$", out), learner and learner.groups(),
                    re.findall(r"(?m)^DET   learner: .*$", out))

        work, past, proofs = {"0": 0.0, "1": 0.0}, 0, 0
        with tempfile.TemporaryDirectory() as tmp:
            model = os.path.join(tmp, "clauses.lp")
            for n, seed, limit in ((120, 1, []), (120, 4, []), (250, 2, ["--work-limit", "6000000000"])):
                pathlib.Path(model).write_text(clauses(seed, n))
                args = ["--threads", "4", "--deterministic", "--gap", "0", "--verbosity", "2", *limit]
                plain = run(model, args, {"MILP_CDS_PROVE": "0"})
                self.assertEqual(counts(run(model, args, {"MILP_CDS_PROVE": "0", "MILP_CDS_PROVE_FOLLOW": "1"})), counts(plain))
                for follow in ("0", "1"):
                    with self.subTest(n=n, seed=seed, follow=follow):
                        env = {"MILP_CDS_PROVE_FOLLOW": follow}
                        out = run(model, args, env)
                        self.assertEqual("its pieces follow the rounds" in out, follow == "1")
                        self.assertEqual(counts(run(model, args, env)), counts(out))
                        if not limit:
                            self.assertEqual(answer(plain)[0], "OPTIMAL")
                            self.assertEqual(answer(out), answer(plain))
                        work[follow] += float(counts(out)[1][1])
                        own = int(re.search(r"(?m)^DET   learner: .*; points it went on past (\d+)$", out).group(1))
                        if follow == "0":
                            self.assertEqual(own, 0)
                        past += own
                        proofs += own > 0 and "Clause learner (MILP_CDS_PROVE): no point better" in out
        self.assertGreater(work["1"], work["0"])
        self.assertGreater(past, 0)
        self.assertGreater(proofs, 0)

    def test_level_climb_switched_off(self):
        """T-1363 (MILP_LEVEL_CLIMB, on since T-1389; tests/test_level_climb.cpp): the machinery that a level's solve needs
        switches the climbs off with it. The fewest of the 27 points of AG(3, 3) that meet all its 117 lines: 18, the
        LP's bound 9. A climb with the switch at 1 and not set; none at 0, without presolve, without restarts
        (MILP_NO_RESTART is read once a process, so it is tested here) and in a race. With --symmetry off a level's
        solve, whose log is the solve's, has no symmetry handling either. Where the tree moves the bound off the root's
        level before the first poll nothing is asked: 2 to 4 of 40 seeds with one thread, another set on another
        platform. So the next seed then."""
        points = list(itertools.product(range(3), repeat=3))
        lines = {tuple(sorted((points.index(a), points.index(b),
                               points.index(tuple(-(x + y) % 3 for x, y in zip(a, b))))))
                 for a, b in itertools.combinations(points, 2)}
        text = ["minimize", " obj: " + " + ".join(f"x{j}" for j in range(27)), "subject to"]
        text += [f" r{i}: " + " + ".join(f"x{j}" for j in line) + " >= 1" for i, line in enumerate(sorted(lines))]
        text += ["binary", " " + " ".join(f"x{j}" for j in range(27)), "end"]
        early = {"MILP_LEVEL_DELAY": "0", "MILP_RESTART_FRAC": "0", "MILP_RESTART_MIN": "0", "MILP_MAX_RESTARTS": "0"}
        on = {**early, "MILP_LEVEL_CLIMB": "1"}
        cases = (("on", [], on, True), ("no symmetry", ["--symmetry", "off"], on, True),
                 ("not set", [], early, True), ("0", [], {**early, "MILP_LEVEL_CLIMB": "0"}, False),
                 ("no presolve", ["--no-presolve"], on, False), ("no restart", [], {**on, "MILP_NO_RESTART": "1"}, False),
                 ("race", ["--racing", "2"], on, False))
        self.assertEqual(len(lines), 117)
        with tempfile.TemporaryDirectory() as tmp:
            model = os.path.join(tmp, "lines.lp")
            pathlib.Path(model).write_text("\n".join(text) + "\n")
            for name, args, switches, climbs in cases:
                for mode in (["--deterministic"], []):
                    if name == "race" and mode:
                        continue
                    with self.subTest(case=name, mode=mode):
                        threads = "2" if name == "race" else "1"
                        for seed in range(1, 11 if climbs else 2):
                            out = run(model, ["--threads", threads, "--seed", str(seed), "--gap", "0", *mode, *args],
                                      switches)
                            self.assertEqual(answer(out), ("OPTIMAL", 18.0))
                            self.assertEqual("Level climb" in out, climbs)
                            asked = "Level climb: a point of objective" in out
                            if asked:
                                break
                        self.assertEqual(asked, climbs)
                        if name in ("on", "no symmetry"):
                            self.assertEqual(re.search(r"(?m)^\s*Symmetry: \d+ generators", out) is not None, name == "on")


if __name__ == "__main__":
    POPSO, SOURCE = sys.argv[1], sys.argv[2]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # gate_order.py; PYTHONSAFEPATH=1 leaves it out (T-0913)
    import gate_order
    unittest.main(argv=sys.argv[:1], **gate_order.options())
