"""Regressions that need switches read once per process: each case runs popso in a process of its own (ctest
"cli_regressions").

usage: python3 test_regressions.py <popso executable> <source dir>
"""
import os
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
    """(status, objective) in popso's output."""
    status = re.search(r"^Status: (\S+)", out, re.M)
    objective = re.search(r"^Objective: (\S+)", out, re.M)
    return status and status.group(1), objective and float(objective.group(1))


def solve(model, args, switches):
    return answer(run(model, args, switches))


class Regressions(unittest.TestCase):
    def test_prop_robust_conflict4934(self):
        """T-0459 (tests/test_prop_robust.cpp): -3 without the switch on arm64, MILP_LMIP=0, in both modes."""
        for lmip in ({}, {"MILP_LMIP": "0"}):
            for mode in ([], ["--deterministic"]):
                for threads in ("1", "2"):
                    with self.subTest(lmip=lmip, mode=mode, threads=threads):
                        status, objective = solve("t0459_conflict4934.mps", ["--no-presolve", "--threads", threads, *mode],
                                                  {"MILP_PROP_ROBUST": "1", **lmip})
                        self.assertEqual(status, "OPTIMAL")
                        self.assertAlmostEqual(objective, -6.0, places=6)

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
        2: the safe bound alone), whose Farkas check accepts such a ray at once."""
        for model, optimum, reached in (("t0495_near_parallel4189_perturbed.mps", -17.2562254, False),
                                        ("t0495_recheck_child.mps", -4.999991999, True)):
            for seed in ("0", "1", "2"):
                with self.subTest(model=model, seed=seed):
                    out = run(model, ["--no-presolve", "--threads", "1", "--deterministic", "--seed", seed],
                              {"MILP_FARKAS_STRICT": "1", "MILP_LP_SAFE_EXACT": "1", "MILP_SB_CONFLICT": "1"})
                    status, objective = answer(out)
                    self.assertEqual(status, "OPTIMAL")
                    self.assertAlmostEqual(objective, optimum, delta=1e-4 if model.startswith("t0495_near") else 1e-7)
                    m = re.search(r"^Farkas rays that only the error-free check accepts .*: (\d+) not learned from",
                                  out, re.M)
                    if reached:
                        self.assertIsNotNone(m, "no ray that only the error-free check accepts: not reached")


if __name__ == "__main__":
    POPSO, SOURCE = sys.argv[1], sys.argv[2]
    unittest.main(argv=sys.argv[:1])
