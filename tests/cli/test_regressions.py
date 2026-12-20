"""Regressions that need switches read once per process: each case runs popso in a process of its own (ctest
"cli_regressions").

usage: python3 test_regressions.py <popso executable> <source dir>
"""
import os
import platform
import re
import subprocess
import sys
import unittest

POPSO = None
SOURCE = None


def run(model, args, switches):
    """The output of popso on tests/data/regression/<model>, the environment's MILP_* left out."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MILP_")}
    env.update(switches)
    r = subprocess.run([POPSO, os.path.join(SOURCE, "tests", "data", "regression", model), "--time-limit", "60",
                        "--mem-limit", "3000", *args], capture_output=True, text=True, timeout=120, env=env)
    return r.stdout


# MILP_ANSWER_EXACT=4's own part of the count line when its class is empty (a regular expression).
ANSWER_EXACT_4_NONE = r", 0 rows and 0 column bounds without a term of 2\^34 missed by more than 1e-6 plus 4 ulp"


def answer(out):
    """(status, objective) in popso's output; the objective is None without one ('Objective: -')."""
    status = re.search(r"^Status: (\S+)", out, re.M)
    objective = re.search(r"^Objective: (\S+)", out, re.M)
    if objective is None or objective.group(1) == "-":
        return status and status.group(1), None
    return status and status.group(1), float(objective.group(1))


def solve(model, args, switches):
    return answer(run(model, args, switches))


def search_answer(out):
    """answer(out) with the status that the search ended with, where the answer check (MILP_ANSWER_EXACT, on by default
    since T-0670) made it NUMERIC: for the tests of the search on models whose points miss a row of huge terms."""
    status, objective = answer(out)
    before = re.search(r"^Exact check of the returned point .*; status (\S+) -> NUMERIC;", out, re.M)
    return before.group(1) if before and status == "NUMERIC" else status, objective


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
        nothing set and with
        =1: the optima, and the line that counts the combinations not made."""
        cases = (("t0522_lift_round9856.mps", -8.071701489, 0.7431393074),
                 ("t0540_lift_round7305.mps", 6.362322925, 10.31787205),
                 ("t0362_lift_round6683.mps", 33.91797402, 58.74537853))
        arm64 = platform.machine() in ("arm64", "aarch64")
        for model, optimum, wrong in cases:
            for on in (None, "1", "0", "0, model 0"):
                switches = {"MILP_LMIP": "0"} | ({} if on is None else {"MILP_SPARSIFY_PARALLEL": on[0]})
                if on == "0, model 0":
                    switches["MILP_FARKAS_TOL_MODEL"] = "0"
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

    def test_farkas_tol_verify_conflict8193_6411(self):
        """T-0554 (MILP_FARKAS_TOL_VERIFY, off; T-0553): search fuzz conflict 4900005 #8193 and 4900006 #6411 (the
        planted points: the .sol files). Root strong branching's up child of y0 ends Infeasible on a ray whose margin
        is within the primal tolerance; MILP_FARKAS_TOL=2's re-solve on the widened LP ends Infeasible after 0 pivots
        on rays that do not verify (a free column's entry of 1.1e-15 is under the dual ratio test's floor), and the
        child, which holds the optimum within the tolerance, was closed. MILP_LMIP=0 leaves the search's own answer,
        which without the switch is -4 for -9 and -2 for -6 (arm64 and x86-64 alike, in both modes at 1 and 4
        threads; pinned on arm64 in deterministic mode). With the switch: the optima in every mode, and refused
        re-solves in deterministic mode. Only there: at 4 threads in default mode the root can find the optimum before
        the search reaches the child (#6411 on the Linux check of 7174e4a4: -6 at the root, 0 refused)."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for model, optimum, wrong in (("t0554_conflict8193.mps", -9.0, -4.0), ("t0554_conflict6411.mps", -6.0, -2.0)):
            for on in ("1", "0"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(model=model, switch=on, mode=mode, threads=threads):
                            out = run(model, ["--no-presolve", "--threads", threads, *mode],
                                      {"MILP_LMIP": "0", "MILP_FARKAS_TOL_VERIFY": on})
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

    def test_farkas_free_tol_conflict5626(self):
        """T-0555 (MILP_FARKAS_FREE_TOL, off; T-0553): search fuzz conflict 4900006 #5626 (the planted point: the .sol
        file; it misses kn0 by 3.85e-10 at f = -6.938e7, f free, kn0's entry in f -5.547e-18). Root strong branching's
        up child of y0 ends Infeasible on a ray of margin 2.462e-6 that took f at the implied side kn0's exact side
        gives (or, without MILP_LP_IMPLIED_RANGE, dropped r_f = -3.549e-14 as under the absolute floor although its
        error bound is 3e-29). The child holds the optimum within the tolerance. MILP_LMIP=0 leaves the search's own
        answer, -7.803835716 for -11.000000483 with MILP_FARKAS_TOL_VERIFY=1 alone (since v0.7.1 at least; pinned on
        arm64 in deterministic mode). With both switches the side is widened by kn0's tolerance, the ray falls within
        MILP_FARKAS_TOL's budget and its re-solve's ray does not verify: the optimum in every mode, and the line that
        counts such rays."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for on in ("1", "0"):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "4"):
                    with self.subTest(switch=on, mode=mode, threads=threads):
                        out = run("t0555_conflict5626.mps", ["--no-presolve", "--threads", threads, *mode],
                                  {"MILP_LMIP": "0", "MILP_FARKAS_TOL_VERIFY": "1", "MILP_FARKAS_FREE_TOL": on})
                        status, objective = answer(out)
                        self.assertEqual(status, "OPTIMAL")
                        if on == "1":
                            self.assertAlmostEqual(objective, -11.000000483, delta=1e-6)
                            if mode:
                                self.assertRegex(out, r"(?m)^Farkas rays at free columns \(MILP_FARKAS_FREE_TOL\): "
                                                      r"\d+ rays refused that the old rules prove, [1-9]\d* within")
                        else:
                            self.assertNotIn("MILP_FARKAS_FREE_TOL", out)
                            if arm64 and mode:
                                self.assertAlmostEqual(objective, -7.803835716, delta=1e-6)

    def test_lp_dual_floor_ratio_cases(self):
        """T-0697 (MILP_LP_DUAL_FLOOR_REL, off; T-0694's mechanism M1): three LPs of T-0693's family "ratio" whose
        optimum was lost because a reduced cost below about 1e-13 counts as noise whatever the column's range. With
        the switch the floor is the error measured at the basis: right at 1 and 4 threads and in deterministic mode,
        and the line that counts what only the new floor let in. Off: no such line."""
        cases = (("t0697_case154.mps", -0.0005111694267774941), ("t0697_case314.mps", -7.000011424232752),
                 ("t0697_case10516.mps", -14.250000000098225))
        for model, optimum in cases:
            for mode in (["--threads", "1"], ["--threads", "4"], ["--threads", "1", "--deterministic"]):
                with self.subTest(model=model, mode=mode):
                    out = run(model, mode, {"MILP_LP_DUAL_FLOOR_REL": "1"})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-6)
                    self.assertRegex(out, r"(?m)^LP noise floor of the reduced costs \(MILP_LP_DUAL_FLOOR_REL\): only "
                                          r"under it [1-9]\d* columns entered in a range repair, ")
                    self.assertNotIn("MILP_LP_DUAL_FLOOR_REL", run(model, mode, {"MILP_LP_DUAL_FLOOR_REL": "0"}))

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
        the error-free margin."""
        for model, optimum in (("t0554_conflict8193.mps", -9.0), ("t0554_conflict6411.mps", -6.0)):
            for exact in ("1", "2"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(model=model, exact=exact, mode=mode, threads=threads):
                            out = run(model, ["--no-presolve", "--threads", threads, *mode],
                                      {"MILP_LMIP": "0", "MILP_FARKAS_TOL_VERIFY": "1", "MILP_FARKAS_TOL_MODEL": "2",
                                       "MILP_FARKAS_TOL_VERIFY_EXACT": exact})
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
        all three are INFEASIBLE on arm64 (pinned there)."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for model, optimum in (("t0566_sparsify4462.mps", 0.5), ("t0566_substitution9779.mps", 5.0),
                               ("t0566_t0521_reduced.mps", 0.0)):
            for on in (None, "0"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(model=model, switch=on, mode=mode, threads=threads):
                            out = run(model, ["--threads", threads, *mode],
                                      {} if on is None else {"MILP_FARKAS_TOL_MODEL": on})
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
        since T-0659, that switch answers UNBOUNDED there instead of the old OPTIMAL: test_root_contradict)."""
        for switches in ({}, {"MILP_LP_OPEN_RAY": "1"}):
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
        off = {"MILP_LP_OPEN_RAY": "0", "MILP_ROOT_CONTRADICT": "0"}
        lp = run("t0588_random3723_lprelax.mps", ["--threads", "1"], off)
        self.assertEqual(answer(lp)[0], "OPTIMAL")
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
        old behaviour: MILP_ROOT_CONTRADICT=0 (on by default since T-0659)."""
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
        off = {"MILP_LP_OPEN_RAY": "0", **old}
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
        that improving_ray proves. #3723 with MILP_LP_OPEN_RAY=0 (bound beaten far): UNBOUNDED where the search ends
        on the contradiction with a ray between incumbents; deterministic without presolve (macOS; on Linux also with
        presolve) the ray test finds none and the re-solved root LP reads Optimal (the open-ray defect that switch
        brings back), so NUMERIC, not OPTIMAL. The default modes may answer UNBOUNDED there before any contradiction.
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
                out = run("t0588_random3723.mps", args, {"MILP_LP_OPEN_RAY": "0"})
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
        without MILP_LMIP=0; pinned there); at its default (2) the optimum. With the rounding alone the lift is refused
        and the row is not made: the optimum in every mode, and the line that counts where the switch acted."""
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
                                if arm64:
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
        """T-0705 (MILP_SINGLETON_OUT, off; T-0693's chain family, seed 7, reduced): a continuous column's bound from a
        singleton row, rounded to the nearest double, lies inside the exact quotient; dual fixing (the substitution in
        982) puts the column there and the optimum is cut off: OPTIMAL 1 (386: 0.3125) for the exact optimum 0 at
        default settings (arm64; v0.7.1 and later). With the switch the answer is the optimum at 1 and 4 threads, both
        modes, with the line that counts the bounds moved. 1640's optimum 326.25 (326.5199498 without the switch) hangs
        on one ulp of a row's side at 3e7, 0.4 in the objective: the answer lies between the optimum and that of its
        rows relaxed by 1e-6 (1e-6 / 2.086e-7 in X0 at 22.5 each: 107.9 below)."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for case, opt, below, wrong in ((144, 0.0, 0.0, 1.0), (386, 0.0, 0.0, 0.3125), (720, 0.0, 0.0, 1.0),
                                        (967, 0.0, 0.0, 1.0), (982, 0.0, 0.0, 1.0), (1021, 0.0, 0.0, 1.0),
                                        (1640, 326.25, 107.9, 326.5199498)):
            for on in (None, "0", "1"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        switches = {} if on is None else {"MILP_SINGLETON_OUT": on}
                        with self.subTest(case=case, switches=switches, mode=mode, threads=threads):
                            out = run(f"t0705_chain{case}.mps", ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            self.assertEqual(status, "OPTIMAL")
                            if on == "1":
                                self.assertLessEqual(objective, opt + 1e-6 * max(1.0, opt))
                                self.assertGreaterEqual(objective, opt - below - 1e-6)
                                self.assertRegex(out, r"(?m)^Singleton rows' bounds rounded outward "
                                                      r"\(MILP_SINGLETON_OUT; .*\): [1-9]\d*$")
                            else:
                                self.assertNotIn("MILP_SINGLETON_OUT", out)
                                if arm64:  # documents the case: a later cure elsewhere may drop it
                                    self.assertAlmostEqual(objective, wrong, delta=1e-6 * max(1.0, wrong))

    def test_forcing_exact_chain(self):
        """T-0706 (MILP_FORCING_EXACT, off; T-0693's chain family, seed 7, reduced): a row's slack is under the
        rounding of its own activity (a side of 7e8 to 9e9), the row reads as forcing and presolve fixes its columns
        where one of them has room: INFEASIBLE for the optimum 0 (911), OPTIMAL 1 for 0 (981) and -5901367.417 for
        -5901374.4169 (1742) at default settings (arm64; v0.7.1 and later). With the switch the answer is the optimum
        at 1 and 4 threads, both modes, with the line that counts the rows decided otherwise (benchmarks/run.py reads
        it as forcing_exact)."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for case, opt, wrong in ((911, 0.0, None), (981, 0.0, 1.0), (1742, -5901374.4169324, -5901367.4169324)):
            for on in (None, "0", "1"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        switches = {} if on is None else {"MILP_FORCING_EXACT": on}
                        with self.subTest(case=case, switches=switches, mode=mode, threads=threads):
                            out = run(f"t0706_chain{case}.mps", ["--threads", threads, *mode], switches)
                            status, objective = answer(out)
                            if on == "1":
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
        """T-0726 (MILP_ROW_INFEAS_ABS, off; T-0683's presolve fuzz, reduced, and a model built on it): a row missed by
        5 at a side of 6.3e6 passes propagation's infeasibility test (1e-6 of the side), reads as forcing and is
        removed. Presolve alone then gives no right verdict (MILP_PRESOLVE_ONLY); the full solve is INFEASIBLE all the
        same, for `ray` after a second solve without presolve. With the switch presolve finds the row infeasible: no
        second solve, and the line that counts the rows (benchmarks/run.py reads it as row_infeas_abs)."""
        second = "re-solving without presolve"
        for model in ("t0726_forced.mps", "t0726_ray.mps"):
            for on in (None, "0", "1"):
                switches = {} if on is None else {"MILP_ROW_INFEAS_ABS": on}
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(model=model, switches=switches, mode=mode, threads=threads):
                            out = run(model, ["--threads", threads, *mode], switches)
                            self.assertEqual(answer(out), ("INFEASIBLE", None))
                            if on == "1":
                                self.assertNotIn(second, out)
                                self.assertRegex(out, r"(?m)^Rows infeasible by the absolute tolerance only "
                                                      r"\(MILP_ROW_INFEAS_ABS; .*\): 1$")
                            else:
                                self.assertNotIn("MILP_ROW_INFEAS_ABS", out)
                                self.assertEqual(second in out, model == "t0726_ray.mps")
                alone = answer(run(model, ["--threads", "1"], {**switches, "MILP_PRESOLVE_ONLY": "1"}))[0]
                self.assertEqual(alone == "INFEASIBLE", on == "1", (model, on, alone))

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
                                if arm64:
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
        time limit, and a solve the clock stops does not repeat its Work."""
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
                off, two, three, four = (run(model, base, env) for env in (
                    {"MILP_ANSWER_EXACT": "0"}, {"MILP_ANSWER_EXACT": "2"}, {}, {"MILP_ANSWER_EXACT": "4"}))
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
        term (8.63e-6): with 4 NUMERIC, the objective 0 and the search unchanged, the row named."""
        model = "t0682_rounded_products.mps"
        for args in ([], ["--no-presolve"]):
            with self.subTest(args=args):
                base = ["--threads", "1", "--deterministic", *args]
                off, three, four = (run(model, base, env) for env in (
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
                    if arm64:
                        self.assertRegex(out, r"(?m)^Primal simplex cycles stopped \(MILP_PRIMAL_CYCLE_EXIT; .*\): "
                                              r"[1-9]\d*$")
        out = run(model, ["--threads", "1", "--deterministic", "--work-limit", "2e8"], {"MILP_PRIMAL_CYCLE_EXIT": "0"})
        self.assertNotIn("MILP_PRIMAL_CYCLE_EXIT", out)
        if arm64:  # the old behaviour: the LP cycles into the work limit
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


if __name__ == "__main__":
    POPSO, SOURCE = sys.argv[1], sys.argv[2]
    unittest.main(argv=sys.argv[:1])
