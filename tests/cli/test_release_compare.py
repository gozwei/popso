"""Tests of benchmarks/tools/release_compare.py (ctest "release_compare"): the arithmetic of its tables, how it judges the
other solvers' answers, the order of the runs, the units of a queue job, and what it refuses. Standard library only; no
solver is run.

usage: python3 test_release_compare.py <source dir>
"""
import contextlib
import io
import json
import os
import shlex
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

SOURCE = None
rc = None  # benchmarks/tools/release_compare.py, imported in main()

OPTIONS = {"popso": "--threads 4", "highs": "threads=4, parallel=on", "scip": "limits/time=60.0"}
VERSIONS = {"popso": "0.27.0", "highs": "1.15.1", "scip": "10.0.2"}


def rec(model, copy, solver, time, cls="ok", start=0.0, **kw):
    status = {"ok": "optimal", "noref": "optimal", "WRONG": "optimal", "memlimit": "memlimit"}.get(cls, "timelimit")
    return {"model": model, "seed": copy, "solver": solver, "copy_sha256": f"{model}{copy}", "ref_status": "optimal",
            "ref_objective": 1.0, "status": status, "class": cls, "message": "", "objective": 1.0, "bound": 1.0,
            "point": 1.0, "sense": 1,
            "time": time, "version": VERSIONS[solver], "options": OPTIONS[solver], "started": start, "ended": start + time,
            "cpu": "a cpu", "system": "an OS", "cpu_count": 24, "judge": "rules", **kw}


def table_of(*recs):
    return {(r["model"], r["seed"], r["solver"]): r for r in recs}


def plan(models, solvers=("popso", "highs", "scip"), copies=1, ref_copies=1, **kw):
    return {"set": "toys", "models": sorted(models), "solvers": list(solvers), "copies": copies, "ref_copies": ref_copies,
            "time_limit": 60.0, "threads": 4, "mem_limit_mb": 8192, "gap": 1e-6, "abs_gap": 1e-9, "popso": "build/popso",
            "popso_commit": None, "references": ["solutions.json"], "jobs": {}, **kw}


def one_after_the_other(recs):
    t = 0.0
    for r in recs:
        r["started"], r["ended"] = t, t + r["time"]
        t = r["ended"] + 1
    return table_of(*recs)


class Arithmetic(unittest.TestCase):
    def test_counted_time(self):
        for r, want in ((rec("a", 1, "scip", 7.0), 7.0), (rec("a", 1, "scip", 7.0, "noref"), 7.0),
                        (rec("a", 1, "scip", 61.5), 60.0),  # solved a little over the limit
                        (rec("a", 1, "scip", 60.2, "unsolved"), 60.0), (rec("a", 1, "scip", 2.0, "WRONG"), 60.0),
                        (rec("a", 1, "scip", 3.0, "error"), 60.0), (rec("a", 1, "scip", 9.0, "memlimit"), 60.0)):
            with self.subTest(cls=r["class"], time=r["time"]):
                self.assertEqual(rc.counted_time(r, 60.0), want)

    def test_model_times(self):
        # the shifted geometric mean of 1 s and 7 s: sqrt(2 * 8) - 1 = 3
        runs = table_of(rec("a", 1, "popso", 1.0), rec("a", 2, "popso", 7.0), rec("b", 1, "popso", 5.0),
                        rec("a", 1, "scip", 50.0))
        t = rc.model_times(rc.by_model(runs, "popso"), 60.0)
        self.assertEqual(sorted(t), ["a", "b"])
        self.assertAlmostEqual(t["a"], 3.0)
        self.assertAlmostEqual(t["b"], 5.0)

    def test_pair(self):
        runs = table_of(
            rec("a", 1, "popso", 1.0), rec("a", 1, "highs", 3.0),  # both
            rec("b", 1, "popso", 3.0), rec("b", 1, "highs", 60.0, "unsolved"),  # popso alone
            rec("c", 1, "popso", 60.0, "unsolved"), rec("c", 1, "highs", 14.25),  # HiGHS alone: 61 / 15.25 = 4
            rec("d", 1, "popso", 60.0, "unsolved"), rec("d", 1, "highs", 2.0, "WRONG"),  # neither
            rec("e", 1, "popso", 1.0))  # HiGHS has no run: in no count
        d = rc.compare(runs, "popso", "highs", 60.0)
        self.assertEqual([d[k] for k in ("models", "runs", "both", "only_a", "only_b", "neither", "wrong_a", "wrong_b")],
                         [4, 4, 1, 1, 1, 1, 0, 1])
        # shifted: 2/4, 4/61, 61/15.25, 61/61; their geometric mean
        self.assertAlmostEqual(d["ratio"][0], (0.5 * (4 / 61) * 4 * 1) ** 0.25)
        self.assertLess(d["ratio"][1], d["ratio"][0])
        self.assertGreater(d["ratio"][2], d["ratio"][0])
        back = rc.compare(runs, "highs", "popso", 60.0)
        self.assertAlmostEqual(back["ratio"][0], 1 / d["ratio"][0])
        self.assertEqual((back["only_a"], back["only_b"], back["wrong_a"], back["wrong_b"]), (1, 1, 1, 0))

    def test_constant_ratio(self):
        # popso takes half the (shifted) time on every model: every resample says the same
        runs = table_of(*(rec(m, 1, "popso", (t + 1) / 2 - 1) for m, t in zip("abc", (3, 9, 49))),
                        *(rec(m, 1, "scip", float(t)) for m, t in zip("abc", (3, 9, 49))))
        for x in rc.compare(runs, "popso", "scip", 60.0)["ratio"]:
            self.assertAlmostEqual(x, 0.5)

    def test_more_copies_of_popso(self):
        # three copies against one: the counts are of copy 1, the time is of all three: cbrt(2 * 4 * 8) = 4 against 8
        runs = table_of(rec("a", 1, "popso", 1.0), rec("a", 2, "popso", 3.0), rec("a", 3, "popso", 7.0),
                        rec("a", 1, "highs", 7.0))
        d = rc.compare(runs, "popso", "highs", 60.0)
        self.assertEqual((d["models"], d["runs"], d["both"]), (1, 1, 1))
        self.assertAlmostEqual(d["ratio"][0], 0.5)
        # a copy that ends at the limit weighs with the limit
        runs["a", 3, "popso"].update(time=60.0, **{"class": "unsolved"})
        self.assertAlmostEqual(rc.compare(runs, "popso", "highs", 60.0)["ratio"][0], (2 * 4 * 61) ** (1 / 3) / 8)

    def test_nothing_in_common(self):
        d = rc.compare(table_of(rec("a", 1, "popso", 1.0), rec("b", 1, "scip", 1.0)), "popso", "scip", 60.0)
        self.assertEqual((d["models"], d["runs"], d["ratio"]), (0, 0, None))

    def test_beside(self):
        # popso runs 0..10; SCIP 0..5 and 5..10 beside it, HiGHS 8..12
        runs = table_of(rec("a", 1, "popso", 10.0), rec("a", 1, "scip", 5.0), rec("b", 1, "scip", 5.0, start=5.0),
                        rec("a", 1, "highs", 4.0, start=8.0))
        near = rc.beside(runs)
        self.assertAlmostEqual(near["popso"]["scip"], 1.0)
        self.assertAlmostEqual(near["popso"]["highs"], 0.2)
        self.assertAlmostEqual(near["scip"]["popso"], 1.0)
        self.assertAlmostEqual(near["scip"]["highs"], 0.2)
        self.assertAlmostEqual(near["highs"]["popso"], 0.5)
        self.assertNotIn("scip", near["scip"])


class Judge(unittest.TestCase):
    REF = {"status": "optimal", "objective": 10.0}

    def judge(self, status, z=None, ref=REF, sense=1, feasible=True, bound=None, band=None, **kw):
        res = {"status": status, "objective": z, "bound": bound, "time": 1.0, "raw_status": status, **kw}
        if z is not None:
            res["verify"] = {"feasible": feasible, "abs_viol": 0.0 if feasible else 0.5, "objective": z, "max_viol": 0.0,
                             "worst": "" if feasible else "row c1", "band": band}
        return rc.judge_reference(res, sense, ref, 1e-6)

    def test_right(self):
        cls, msg, d = self.judge("optimal", 10.0, bound=10.0)
        self.assertEqual((cls, msg, d["verdict"]), ("ok", "", "right"))
        self.assertEqual(self.judge("infeasible", ref={"status": "infeasible", "objective": None})[0], "ok")
        self.assertEqual(self.judge("optimal", 10.0, ref=None, bound=10.0)[0], "noref")

    def test_wrong(self):
        for what, got in (("worse", self.judge("optimal", 11.0, bound=11.0)), ("infeasible", self.judge("infeasible")),
                          ("worse, max", self.judge("optimal", 9.0, sense=-1, bound=9.0)),
                          ("point off", self.judge("optimal", 10.0, feasible=False)),
                          ("point off at the limit", self.judge("timelimit", 12.0, feasible=False)),
                          ("bound beyond", self.judge("timelimit", 12.0, bound=10.5)),
                          ("no point", self.judge("optimal")),
                          ("point of an infeasible model", self.judge("timelimit", 3.0, ref={"status": "infeasible",
                                                                                             "objective": None})),
                          ("beyond the band", self.judge("optimal", 9.0, bound=9.0, band={
                              "ok": True, "objective": 9.9, "why": ""}))):
            with self.subTest(what=what):
                self.assertEqual(got[0], "WRONG", got)

    def test_point(self):
        # the verified point, at a limit too; none where it does not hold or there is none
        for got, want in ((self.judge("optimal", 10.0, bound=10.0), 10.0), (self.judge("timelimit", 12.0), 12.0),
                          (self.judge("timelimit", 12.0, bound=10.5), 12.0),  # (the bound is wrong, the point holds)
                          (self.judge("optimal", 10.0, feasible=False), None), (self.judge("timelimit"), None),
                          (self.judge("error", error="x"), None)):
            self.assertEqual(rc.point_of(got[2]), want)

    def test_sense(self):
        with tempfile.TemporaryDirectory() as td:
            for head, want in (("NAME anon\nOBJSENSE\n    MAX\nROWS\n N  OBJ\n", -1), ("NAME anon\nROWS\n N  OBJ\n MAX\n", 1),
                               ("NAME anon\nOBJSENSE\n    MIN\nROWS\n", 1)):
                p = Path(td, "x.mps")
                p.write_text(head)
                self.assertEqual(rc.sense_of(p), want)

    def test_no_answer(self):
        self.assertEqual(self.judge("timelimit", 12.0, bound=9.0)[0], "unsolved")
        self.assertEqual(self.judge("timelimit", 12.0, sense=-1, ref={"status": "optimal", "objective": 13.0},
                                    bound=14.0)[0], "unsolved")
        self.assertEqual(self.judge("timelimit")[0], "unsolved")
        self.assertEqual(self.judge("memlimit", error="killed")[0], "memlimit")
        cls, msg, _ = self.judge("error", error="Traceback: no such file")
        self.assertEqual((cls, msg), ("error", "Traceback: no such file"))


class Order(unittest.TestCase):
    MODELS = [f"m{i:02d}" for i in range(43)]

    def test_complete(self):
        for copies, refs in ((1, 1), (3, 1), (2, 2)):
            kinds = [("popso", c) for c in range(1, copies + 1)] + [(s, c) for s in ("highs", "scip")
                                                                  for c in range(1, refs + 1)]
            for chunk in (1, 8):
                with self.subTest(copies=copies, refs=refs, chunk=chunk):
                    got = rc.order(self.MODELS, kinds, chunk)
                    self.assertEqual(Counter(got), Counter((m, k) for m in self.MODELS for k in kinds))
                    self.assertEqual(got, rc.order(self.MODELS[::-1], kinds, chunk))  # the set's order does not matter

    def test_mixed(self):
        # any 40 runs in a row (one chunk of 8 models) have about their share of each solver
        kinds = [("popso", 1), ("popso", 2), ("popso", 3), ("highs", 1), ("scip", 1)]
        got = [k[0] for _, k in rc.order(self.MODELS, kinds, 8)]
        for a in range(0, len(got) - 40, 40):
            self.assertEqual(Counter(got[a:a + 40]), {"popso": 24, "highs": 8, "scip": 8})
        # a model's later copies come later in the list, not beside the first one
        at = {mk: i for i, mk in enumerate(rc.order(self.MODELS, kinds, 8))}
        self.assertTrue(all(abs(at[m, ("popso", 1)] - at[m, ("popso", 2)]) >= 20 for m in self.MODELS))

    def test_local(self):
        # one after the other: a model's three solvers follow each other
        got = [m for m, _ in rc.order(self.MODELS, [("popso", 1), ("highs", 1), ("scip", 1)], 1)]
        for a in range(0, len(got), 3):
            self.assertEqual(len(set(got[a:a + 3])), 1)


class Report(unittest.TestCase):
    def good(self):
        recs = []
        for m in ("a", "b"):
            recs += [rec(m, 1, "popso", 1.0, binary="0123456789ab"), rec(m, 2, "popso", 3.0, binary="0123456789ab"),
                     rec(m, 1, "highs", 3.0), rec(m, 1, "scip", 7.0)]
        return recs

    def report(self, recs, **kw):
        lines, bad = rc.report(plan("ab", copies=2, **kw), one_after_the_other(recs))
        return "\n".join(lines), bad

    @staticmethod
    def row(text, first):
        """The cells of the table row whose first cell is `first`."""
        rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in text.splitlines() if ln.startswith("|")]
        row, = [r for r in rows if r[0] == first]
        return row

    def test_names_versions_and_options(self):
        text, bad = self.report(self.good())
        self.assertEqual(bad, 0, text)
        self.assertNotIn("WARNING", text)
        self.assertEqual(text.splitlines()[0], "popso 0.27.0 / HiGHS 1.15.1 / SCIP 10.0.2 on toys (2 models)")
        for want in ("popso 0.27.0 (binary 0123456789ab): --threads 4", "HiGHS 1.15.1: threads=4, parallel=on",
                     "SCIP 10.0.2: limits/time=60.0 (its search has one thread",
                     "60 s, 4 threads, 8192 MB, relative gap 1e-06, absolute gap 1e-09", "a cpu, 24 threads, an OS",
                     "popso 2, HiGHS 1, SCIP 1", "The runs went one at a time."):
            self.assertIn(want, text)
        self.assertIn("popso 0.27.0 (commit abc): --threads 4", self.report(self.good(), popso_commit="abc")[0])

    def test_rows(self):
        recs = self.good()
        recs[1].update(time=60.0, status="timelimit", cpu_time=210.0, **{"class": "unsolved"})  # popso, a, copy 2
        recs[7].update(time=60.0, status="timelimit", cpu_time=60.0, **{"class": "WRONG"})  # SCIP, b
        text, bad = self.report(recs)
        self.assertEqual(bad, 0, text)  # another solver's wrong answer is named, no failure of the comparison
        self.assertEqual(self.row(text, "popso 0.27.0")[1:5], ["2 / 1 of 2", "0", "0", "0"])
        self.assertEqual(self.row(text, "popso 0.27.0")[6], "3.50 (1 run)")
        self.assertEqual(self.row(text, "HiGHS 1.15.1")[1:], ["2 of 2", "0", "0", "0", "3.00 s", "-"])
        self.assertEqual(self.row(text, "SCIP 10.0.2")[1:5], ["1 of 2", "1 (1 at a limit)", "0", "0"])
        self.assertEqual(self.row(text, "popso 0.27.0 / SCIP 10.0.2")[1:8], ["2", "1", "1", "0", "0", "0", "1"])
        self.assertEqual(self.row(text, "HiGHS 1.15.1 / SCIP 10.0.2")[1:8], ["2", "1", "1", "0", "0", "0", "1"])
        # popso's a: sqrt(2 * 61), b: sqrt(2 * 4); HiGHS 4 and 4
        self.assertEqual(self.row(text, "popso 0.27.0 / HiGHS 1.15.1")[8], f"{(2 * 61 * 2 * 4) ** 0.25 / 4:.3f}")
        self.assertIn("WRONG: SCIP 10.0.2 on b, copy 1 (timelimit)", text)

    def test_failures_of_popso(self):
        for cls in ("WRONG", "error", "CRASH"):
            recs = self.good()
            recs[0].update(message="off by\n  a lot", **{"class": cls})
            text, bad = self.report(recs)
            self.assertEqual(bad, 1)
            self.assertIn("popso 0.27.0 on a, copy 1 (optimal): off by a lot", text)

    def test_runs_that_do_not_belong_together(self):
        def change(i, **kw):
            recs = self.good()
            recs[i].update(kw)
            return self.report(recs)
        for i, kw, want in ((2, {"copy_sha256": "x"}, "did not get the same file on 1 copies: a (copy 1)"),
                            (2, {"version": "1.16.1"}, "the runs of HiGHS are of 2 versions or options"),
                            (3, {"options": "x"}, "the runs of SCIP are of 2 versions or options"),
                            (0, {"binary": "f" * 12}, "the runs of popso are of 2 versions or options"),
                            (0, {"cpu": "another"}, "the runs are of 2 kinds of machine"),
                            (0, {"judge": "older"}, "the runs are of 2 versions of the judging rules")):
            with self.subTest(**kw):
                text, bad = change(i, **kw)
                self.assertEqual(bad, 1)
                self.assertIn("WARNING: ", text)
                self.assertIn(want, text)
        text, bad = self.report(self.good()[1:-1])
        self.assertEqual(bad, 1)
        self.assertIn("2 of 8 runs have no result: a-c1-popso, b-c1-scip", text)

    # model a's runs, by their place in good()
    POPSO1, POPSO2, HIGHS, SCIP = range(4)

    def unproven(self, changes, ref=(None, None), sense=1):
        """(the lines on contradictions, the report, bad) where a has the reference `ref` and every run the optimum 110,
        but for changes = {run: what differs}."""
        recs = self.good()
        for i, r in enumerate(recs[:4]):
            r.update({"ref_status": ref[0], "ref_objective": ref[1], "class": "noref", "objective": 110.0, "point": 110.0,
                      "bound": 110.0, "sense": sense, **changes.get(i, {})})
        text, bad = self.report(recs)
        lines = text.splitlines()
        at = [i for i, line in enumerate(lines) if line.startswith("CONTRADICTIONS")]
        return [line.strip() for line in lines[at[0] + 1:] if line.startswith("  a: ")] if at else [], text, bad

    @staticmethod
    def optimum(z):
        return {"objective": z, "point": z, "bound": z}

    def test_no_proven_reference(self):
        # whatever the reference lacks: solved runs that contradict each other are named (review of T-1340)
        for ref in ((None, None), ("best_known", 110.0), ("timelimit", 110.0), ("timelimit", None), ("unknown", None),
                    ("optimal", None)):
            with self.subTest(ref=ref):
                lines, text, bad = self.unproven({}, ref)
                self.assertEqual((lines, bad), ([], 0))
                self.assertIn("No proven reference for 1 of the 2 models (a): ", text)
                lines, text, bad = self.unproven({self.HIGHS: self.optimum(109.0)}, ref)
                self.assertEqual(lines, [f"a: {who} claims optimal 110.0, but HiGHS (copy 1) has a point of 109.0"
                                         for who in ("popso (copy 1)", "popso (copy 2)", "SCIP (copy 1)")])
                self.assertEqual(bad, 2)  # popso's two; the counts stay the judge's
                self.assertEqual(self.row(text, "popso 0.27.0")[1:3], ["2 / 2 of 2", "0"])
        # with a proven one the judge has settled it
        for ref in (("optimal", 110.0), ("infeasible", None), ("unbounded", None)):
            lines, text, bad = self.unproven({self.HIGHS: self.optimum(109.0)}, ref)
            self.assertEqual((lines, bad), ([], 0))
            self.assertNotIn("No proven reference", text)

    def test_contradictions(self):
        limit = {"status": "timelimit", "class": "unsolved"}
        nothing = {"objective": None, "point": None, "bound": None}
        better = "but HiGHS (copy 1) has a point of 111.0"
        for what, changes, sense, want, count in (
                ("within the tolerance", {self.HIGHS: self.optimum(110.00005)}, 1, [], 0),
                ("a maximization", {self.HIGHS: self.optimum(111.0)}, -1,
                 [f"popso (copy 1) claims optimal 110.0, {better}", f"popso (copy 2) claims optimal 110.0, {better}",
                  f"SCIP (copy 1) claims optimal 110.0, {better}"], 2),
                ("two copies of popso", {self.POPSO2: self.optimum(112.0)}, 1,
                 ["popso (copy 2) claims optimal 112.0, but popso (copy 1) has a point of 110.0"], 1),
                ("a point at the limit", {self.SCIP: {**limit, "objective": 100.0, "point": 100.0, "bound": 90.0},
                                          self.POPSO1: {**limit, **nothing}, self.POPSO2: {**limit, **nothing}}, 1,
                 ["HiGHS (copy 1) claims optimal 110.0, but SCIP (copy 1) has a point of 100.0"], 0),
                ("a bound at the limit", {self.HIGHS: {**limit, "objective": 130.0, "point": 130.0, "bound": 120.0}}, 1,
                 ["HiGHS (copy 1) says that nothing is better than 120.0 (timelimit), "
                  "but popso (copy 1) has a point of 110.0"], 1),
                ("a right bound", {self.HIGHS: {**limit, "objective": 130.0, "point": 130.0, "bound": 90.0}}, 1, [], 0),
                # run.py's class of this claim is "unsolved" where a reference exists that has no value
                ("infeasible", {self.POPSO1: {"status": "infeasible", "class": "unsolved", **nothing}}, 1,
                 ["popso (copy 1) claims infeasible, but popso (copy 2) has a point of 110.0"], 1),
                ("unbounded", {self.SCIP: {"status": "unbounded", **nothing}}, 1,
                 ["popso (copy 1) claims optimal, SCIP (copy 1) unbounded", "popso (copy 2) claims optimal, SCIP (copy 1) "
                  "unbounded", "HiGHS (copy 1) claims optimal, SCIP (copy 1) unbounded"], 2),
                ("counted as wrong already", {self.HIGHS: {**self.optimum(109.0), "class": "WRONG"}}, 1, [], 0)):
            with self.subTest(what=what):
                lines, _, bad = self.unproven(changes, sense=sense)
                self.assertEqual((sorted(lines), bad), (sorted(f"a: {w}" for w in want), count))
        no_point = {i: {"status": "infeasible", **nothing} for i in range(4)}
        no_point[self.SCIP] = {"status": "inf_or_unbd", **nothing}
        self.assertEqual(self.unproven(no_point)[0], [])  # these two agree


class Runs(unittest.TestCase):
    def args(self, *more):
        a = rc.build_parser().parse_args(["run", "--set", "x", "--out-dir", "d", *more])
        a.popso = shlex.join(shlex.split(a.popso) + ["--abs-gap", f"{a.abs_gap:g}"])
        return a

    def test_queue_units(self):
        a = self.args("-t", "120", "--mem-limit", "4096", "--solver", "build/popso --seed 3")
        model = Path(SOURCE, "benchmarks", "miplib", "toy model.mps.gz")
        units = rc.queue_units(a, [(model, 2, "popso"), (model, 1, "scip")], "a" * 12, "b" * 12)
        self.assertEqual([u["label"] for u in units], ["toy model-c2-popso", "toy model-c1-scip"])
        for u, solver, seed in zip(units, ("popso", "scip"), (2, 1)):
            self.assertEqual((u["sha"], u["needs"], u["threads"], u["hold"]), ("a" * 12, [("b" * 12, "build")], 4, 4096))
            self.assertGreaterEqual(u["mb"], 5120)
            self.assertGreater(u["timeout"], 2 * 120)
            # the command as the unit's shell reads it
            cmd = u["cmd"]
            for k, v in (("SRCROOT", "/src"), ("UNIT_TMP", "/scratch"), ("UNIT_OUT", "/out")):
                cmd = cmd.replace(f"$POPSO_{k}", v)
            words = shlex.split(cmd)
            self.assertEqual(words[:2], ["python3", "benchmarks/tools/release_compare.py"])
            b = rc.build_parser().parse_args(words[2:])
            self.assertEqual((b.what, b.unit, b.seed, b.time_limit, b.threads, b.mem_limit, b.gap, b.abs_gap),
                             ("one", solver, seed, 120.0, 4, 4096, 1e-6, 1e-9))
            self.assertEqual((b.model, b.tmp, b.out), ("benchmarks/miplib/toy model.mps.gz", "/scratch", "/out/run.json"))
            self.assertEqual(b.popso, f"/src/{'b' * 12}/build/popso --seed 3 --abs-gap 1e-09")
            self.assertEqual(rc.popso_options(b), "--seed 3 --abs-gap 1e-09 --time-limit 120 --threads 4 --gap 1e-06 "
                                                  "--mem-limit 4096")

    def test_refused_options(self):
        for bad in (["--copies", "0"], ["--threads", "x"], ["--solvers", "popso,other"], ["--solvers", ""],
                    ["--solvers", "scip,scip"], ["--gap", "-1"], ["--first", "0"]):
            with self.subTest(bad=bad), mock.patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.args(*bad)
        self.assertEqual(self.args("--solvers", "scip,popso").solvers, ["popso", "scip"])

    def test_run(self):
        # the whole of a local run with the solvers replaced: what is there is not run again, another plan is refused
        started, fails = [], []

        def unit(cmd, **_):
            a = rc.build_parser().parse_args(cmd[2:])
            started.append((a.unit, a.seed))
            name = rc.run.inst_name(Path(a.model))
            if (name, a.unit) in fails:
                return mock.Mock(returncode=1, stdout="why\n")
            Path(a.out).write_text(json.dumps(rec(name, a.seed, a.unit, 1.0, start=2.0 * len(started))))
            return mock.Mock(returncode=0, stdout="the runner's own words\nthe run's line\n")

        def go(*more, failing=()):
            started.clear()
            fails[:] = failing
            out = io.StringIO()
            with mock.patch.object(rc.subprocess, "run", unit), mock.patch.object(rc.localcap, "refuse"), \
                    mock.patch.object(rc.refsolvers, "available_solvers", return_value=["highs", "scip"]), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                code = rc.main(["run", "--set", str(td / "toys.txt"), "--copies", "2", "--ref-copies", "1", "--out-dir",
                                str(td / "out"), *more])
            return code, out.getvalue()

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            names = ["lpsanity_degenerate_0", "lpsanity_empty_col_0"]
            files = [Path(SOURCE, "benchmarks", "instances", f"{n}.mps") for n in names]
            self.assertTrue(all(f.exists() for f in files))
            (td / "toys.txt").write_text("".join(f"{f}\n" for f in files))
            code, out = go("--dry-run")
            self.assertEqual((code, started, (td / "out").exists()), (0, [], False))
            self.assertIn("2 models, 8 runs to do", out)
            code, out = go(failing=[(names[0], "scip")])
            self.assertEqual((code, len(started)), (1, 8))
            self.assertEqual((out.count("the run's line"), out.count("the runner's own words")), (7, 0))
            self.assertIn("1 of 8 runs have no result: lpsanity_degenerate_0-c1-scip", out)
            code, out = go()
            self.assertEqual((code, started), (0, [("scip", 1)]))
            self.assertIn("on toys (2 models)", out)
            code, out = go()
            self.assertEqual((code, started), (0, []))
            with self.assertRaisesRegex(SystemExit, "time_limit differ"):
                go("-t", "10")
            (td / "toys.txt").write_text(f"{files[0]}\n{td / 'gone.mps'}\n")
            with self.assertRaisesRegex(SystemExit, "1 of 2 models are not here"):
                go()

    def test_submit(self):
        # the plan is in the folder before the job is submitted, and then names the job; a refused job is not in it
        class QueueError(Exception):
            pass

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "toys.txt").write_text(f"{Path(SOURCE, 'benchmarks', 'instances', 'lpsanity_degenerate_0.mps')}\n")
            seen = []

            def submit(units, name, cls, prio, tags, info):
                seen.append((name, cls, prio, len(units), rc.read_plan(td / "out")["jobs"]))
                if name == "t1-refused":
                    raise QueueError("a job of this name exists")

            jobq = mock.Mock(submit=submit, QueueError=QueueError)
            with mock.patch.object(rc, "queue_commits", return_value=(jobq, "a" * 12, "b" * 12)), \
                    contextlib.redirect_stdout(io.StringIO()):
                go = ["run", "--set", str(td / "toys.txt"), "--out-dir", str(td / "out"), "--queue"]
                with self.assertRaisesRegex(SystemExit, "a job of this name exists"):
                    rc.main([*go, "t1-refused"])
                self.assertEqual(rc.read_plan(td / "out")["jobs"], {})
                self.assertEqual(rc.main([*go, "t1-x"]), 0)
            self.assertEqual(seen, [(n, "timed", "background", 3, {}) for n in ("t1-refused", "t1-x")])
            jobs = rc.read_plan(td / "out")["jobs"]
            self.assertEqual({k: sorted(v) for k, v in jobs.items()},
                             {"t1-x": [f"lpsanity_degenerate_0-c1-{s}" for s in ("highs", "popso", "scip")]})

    def test_fetch(self):
        # a queue job's finished units become the folder's records; one that has not ended is left alone
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for i in (0, 1):
                (td / f"u{i}").mkdir()
                (td / f"u{i}" / "run.json").write_text(f'{{"unit": {i}}}\n')
            jobq = mock.Mock(unit_result=lambda job, i: {"out": td / f"u{i}", "exit": [0, None, 1][i]})
            for ended, active in ((0, []), (1, ["t1-x"])):
                with mock.patch.object(rc.run, "_jobq", return_value=jobq), \
                        mock.patch.object(rc.subprocess, "run", return_value=mock.Mock(returncode=ended)):
                    self.assertEqual(rc.fetch(td, {"jobs": {"t1-x": ["a", "b", "c"]}}), active)
            self.assertEqual(json.loads((td / "a.json").read_text()), {"unit": 0})
            self.assertEqual([(td / f"{k}.json").exists() for k in "bc"], [False, False])
        self.assertEqual(rc.fetch(None, {"jobs": {}}), [])

    def test_processor_time(self):
        # run.py's record of popso's processor seconds: what the ended children took
        from lib import proc
        before = proc.children_cpu()
        if before is None:
            return  # Windows: not measured, the table has "-"
        burn = "import time\nwhile time.process_time() < 0.3: pass"
        with open(os.devnull, "w") as null:
            self.assertEqual(proc.run_capped([sys.executable, "-c", burn], 60, None, stdout=null)[:2], (0, None))
        self.assertGreaterEqual(proc.children_cpu() - before, 0.29)


def main():
    global SOURCE, rc
    SOURCE = os.path.abspath(sys.argv.pop(1))
    sys.path.insert(0, os.path.join(SOURCE, "benchmarks", "tools"))
    import release_compare
    rc = release_compare
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # gate_order.py; PYTHONSAFEPATH=1 leaves it out (T-0913)
    import gate_order
    unittest.main(**gate_order.options())


if __name__ == "__main__":
    main()
