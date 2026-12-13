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
        MILP_FARKAS_TOL_VERIFY 0 and 1, both modes, 1 and 4 threads."""
        arm64 = platform.machine() in ("arm64", "aarch64")
        for on in (None, "2", "1", "0"):
            for verify in ("0", "1"):
                for mode in ([], ["--deterministic"]):
                    for threads in ("1", "4"):
                        with self.subTest(switch=on, verify=verify, mode=mode, threads=threads):
                            switches = {"MILP_FARKAS_TOL_VERIFY": verify}
                            if on is not None:
                                switches["MILP_FARKAS_TOL_MODEL"] = on
                            out = run("t0561_sparsify3706.mps", ["--threads", threads, *mode], switches)
                            if on != "0":
                                status, objective = answer(out)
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


if __name__ == "__main__":
    POPSO, SOURCE = sys.argv[1], sys.argv[2]
    unittest.main(argv=sys.argv[:1])
