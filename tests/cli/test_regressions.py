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


def answer(out):
    """(status, objective) in popso's output; the objective is None without one ('Objective: -')."""
    status = re.search(r"^Status: (\S+)", out, re.M)
    objective = re.search(r"^Objective: (\S+)", out, re.M)
    if objective is None or objective.group(1) == "-":
        return status and status.group(1), None
    return status and status.group(1), float(objective.group(1))


def solve(model, args, switches):
    return answer(run(model, args, switches))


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
        give the optimum (1 thread, deterministic)."""
        for model, optimum, reached, more in (
                ("t0495_near_parallel4189_perturbed.mps", -17.2562254, False, {"MILP_PROP_ROBUST": "0"}),
                ("t0495_recheck_child.mps", -4.999991999, True, {})):
            for seed in ("0", "1", "2"):
                with self.subTest(model=model, seed=seed):
                    out = run(model, ["--no-presolve", "--threads", "1", "--deterministic", "--seed", seed],
                              {"MILP_FARKAS_STRICT": "1", "MILP_LP_SAFE_EXACT": "1", "MILP_SB_CONFLICT": "1", **more})
                    status, objective = answer(out)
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
        threads."""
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
                                self.assertNotRegex(out, r"\b[1-9]\d* within it only")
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
        incumbent, a limit after the event): tests/test_conf_global_empty.cpp."""
        cases = [(switches, mode, threads) for switches in ({}, {"MILP_CONF_GLOBAL_EMPTY": "1"})
                 for mode in ([], ["--deterministic"]) for threads in ("1", "4")]
        for switches, mode, threads in cases:
            with self.subTest(switches=switches, mode=mode, threads=threads):
                out = run("t0529_near_parallel10011.mps", ["--threads", threads, *mode], switches)
                status, objective = answer(out)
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
        self.assertEqual(answer(out)[0], "NODE_LIMIT")
        self.assertNotIn("MILP_CONF_GLOBAL_EMPTY", out)

    def test_lp_open_ray_random3723(self):
        """T-0588 (MILP_LP_OPEN_RAY, on by default since T-0599; T-0585): scaled_random 5680001 #3723 is unbounded
        (maximize; x5 open below at cost 0 with entries of 1.5e-4 and less, its reduced cost 8.5e-8 inside the dual
        tolerance only by them). Without the check its root LP and its LP relaxation are read as optimal, and
        deterministic mode answers OPTIMAL (since v0.7.1). With it (the default, and =1) the Optimal verdict's open
        column is tested as a ray, accepted on an error-free proof: the LP relaxation and the MILP UNBOUNDED in every
        mode (default 1 and 4 threads and without presolve, deterministic 1 and 4 threads and without presolve), with
        the count of rays accepted. =0: the old answers, no count line."""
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
        off = {"MILP_LP_OPEN_RAY": "0"}
        lp = run("t0588_random3723_lprelax.mps", ["--threads", "1"], off)
        self.assertEqual(answer(lp)[0], "OPTIMAL")
        out = run("t0588_random3723.mps", ["--threads", "1", "--deterministic"], off)
        self.assertEqual(answer(out)[0], "OPTIMAL")
        self.assertNotIn("MILP_LP_OPEN_RAY", out)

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

    def test_node_lp_cap_farkas_tol_resolve_conflict239(self):
        """T-0591 (search fuzz conflict 5910005 #239, the forced-cap arm: MILP_NODE_LP_CAP=1e-9,
        MILP_NODE_LP_CAP_MIN=2000, MILP_LMIP=0). Node 2's LP ended on a ray that proves infeasibility only within the
        tolerance; its widened re-solve (DualSimplex::farkas_tol_resolve) stopped at the node cap after 0 iterations,
        was taken as Infeasible, and the node holding the optimum -8.00000068061 was closed: OPTIMAL -4.933542991 at
        1 thread, seed 0, both modes (arm64). A re-solve stopped at the cap now stops the LP at the cap (requeued,
        then branched without it). Seed 0 reaches the capped paths (the count line); seed 1 may close at the root."""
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
                        if seed == "0":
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


if __name__ == "__main__":
    POPSO, SOURCE = sys.argv[1], sys.argv[2]
    unittest.main(argv=sys.argv[:1])
